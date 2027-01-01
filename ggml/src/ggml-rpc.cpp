#include "ggml-rpc.h"
#include "ggml.h"
#include "ggml-backend-impl.h"
#include "ggml-cpp.h"
#include "ggml-rpc-transport.h"
#include <cinttypes>
#include <string>
#include <vector>
#include <queue>
#include <condition_variable>
#include <future>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#ifdef _WIN32
#  define WIN32_LEAN_AND_MEAN
#  ifndef NOMINMAX
#     define NOMINMAX
#  endif
#  include <windows.h>
#  include <winsock2.h>
#else
#  include <arpa/inet.h>
#  include <sys/socket.h>
#  include <sys/types.h>
#  include <netinet/in.h>
#  include <netinet/tcp.h>
#  include <netdb.h>
#  include <unistd.h>
#endif
#include <string.h>
#include <fstream>
#include <filesystem>
#include <atomic>
#include <thread>

namespace fs = std::filesystem;


#define UNUSED GGML_UNUSED

#define GGML_DEBUG 0
#if (GGML_DEBUG >= 1)
#define GGML_PRINT_DEBUG(...) printf(__VA_ARGS__)
#else
#define LOG_DBG(...)
#endif
#define GGML_LOG_ERROR(...) printf( __VA_ARGS__)

#ifdef _WIN32
typedef SOCKET sockfd_t;
using ssize_t = __int64;
#else
typedef int sockfd_t;
#endif

// macro for nicer error messages on server crash
#define RPC_STATUS_ASSERT(x) if (!(x)) GGML_ABORT("Remote RPC server crashed or returned malformed response")

// Maximum size of a single RPC frame.
static constexpr uint64_t RPC_MAX_FRAME_SIZE = 4ull << 30;

static bool rpc_op_allowed(enum ggml_op op) {
    switch (op) {
        // these ops carry host function pointers in op_params
        case GGML_OP_MAP_UNARY:
        case GGML_OP_MAP_BINARY:
        case GGML_OP_MAP_CUSTOM1_F32:
        case GGML_OP_MAP_CUSTOM2_F32:
        case GGML_OP_MAP_CUSTOM3_F32:
        case GGML_OP_MAP_CUSTOM1:
        case GGML_OP_MAP_CUSTOM2:
        case GGML_OP_MAP_CUSTOM3:
            return false;
        default:
            return op >= 0 && op < GGML_OP_COUNT;
    }
}

// ggml_tensor is serialized into rpc_tensor
#pragma pack(push, 1)
struct rpc_tensor {
    uint64_t id;
    uint32_t type;
    uint64_t buffer;
    // 64-bit to match ggml_tensor (int64_t ne, size_t nb). A 32-bit nb silently
    // truncated any stride >= 4 GiB on the wire; the GLM-5.2 DSA indexer query's
    // per-token stride crosses that at ~26k tokens, corrupting the stride on the
    // remote server.
    uint64_t ne[GGML_MAX_DIMS];
    uint64_t nb[GGML_MAX_DIMS];
    uint32_t op;
    int32_t  op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t)];
    int32_t  flags;
    uint64_t src[GGML_MAX_SRC];
    uint64_t view_src;
    uint64_t view_offs;
    uint64_t data;
    char name[GGML_MAX_NAME];

    char padding[4];
};


static_assert(sizeof(rpc_tensor) % 8 == 0, "rpc_tensor size must be multiple of 8");
// RPC commands
enum rpc_cmd {
    RPC_CMD_ALLOC_BUFFER = 0,
    RPC_CMD_GET_ALIGNMENT,
    RPC_CMD_GET_MAX_SIZE,
    RPC_CMD_BUFFER_GET_BASE,
    RPC_CMD_FREE_BUFFER,
    RPC_CMD_BUFFER_CLEAR,
    RPC_CMD_SET_TENSOR,
    RPC_CMD_SET_TENSOR_HASH,
    RPC_CMD_GET_TENSOR,
    RPC_CMD_COPY_TENSOR,
    RPC_CMD_GRAPH_COMPUTE,
    RPC_CMD_GET_DEVICE_MEMORY,
    RPC_CMD_INIT_TENSOR,
    RPC_CMD_GET_ALLOC_SIZE,
    RPC_CMD_HELLO,
    RPC_CMD_DEVICE_COUNT,
    RPC_CMD_GRAPH_RECOMPUTE,
    RPC_CMD_MEMSET_TENSOR,
    RPC_CMD_NONE,
    RPC_CMD_COUNT,
};

// Try RPC_CMD_SET_TENSOR_HASH first when data size is larger than this threshold
const size_t HASH_THRESHOLD = 10 * 1024 * 1024;

struct rpc_msg_hello_rsp {
    uint8_t major;
    uint8_t minor;
    uint8_t patch;
};

struct rpc_msg_device_count_rsp {
    uint32_t device_count;
};

struct rpc_msg_get_alloc_size_req {
    uint32_t   device;
    rpc_tensor tensor;
    rpc_tensor srcs[GGML_MAX_SRC];
};

struct rpc_msg_get_alloc_size_rsp {
    uint64_t alloc_size;
};

struct rpc_msg_init_tensor_req {
    rpc_tensor tensor;
};

struct rpc_msg_alloc_buffer_req {
    uint32_t device;
    uint64_t size;
};

struct rpc_msg_alloc_buffer_rsp {
    uint64_t remote_ptr;
    uint64_t remote_size;
};

struct rpc_msg_get_alignment_req {
    uint32_t device;
};

struct rpc_msg_get_alignment_rsp {
    uint64_t alignment;
};

struct rpc_msg_get_max_size_req {
    uint32_t device;
};

struct rpc_msg_get_max_size_rsp {
    uint64_t max_size;
};

struct rpc_msg_buffer_get_base_req {
    uint64_t remote_ptr;
};

struct rpc_msg_buffer_get_base_rsp {
    uint64_t base_ptr;
};

struct rpc_msg_free_buffer_req {
    uint64_t remote_ptr;
};

struct rpc_msg_buffer_clear_req {
    uint64_t remote_ptr;
    uint8_t value;
};

struct rpc_msg_memset_tensor_req {
    rpc_tensor tensor;
    uint64_t offset;
    uint64_t size;
    uint8_t value;
};

struct rpc_msg_set_tensor_hash_req {
    rpc_tensor tensor;
    uint64_t offset;
    uint64_t hash;
};

struct rpc_msg_set_tensor_hash_rsp {
    uint8_t result;
};

struct rpc_msg_get_tensor_req {
    rpc_tensor tensor;
    uint64_t offset;
    uint64_t size;
};

struct rpc_msg_copy_tensor_req {
    rpc_tensor src;
    rpc_tensor dst;
};

struct rpc_msg_copy_tensor_rsp {
    uint8_t result;
};

struct rpc_msg_get_device_memory_req {
    uint32_t device;
};

struct rpc_msg_get_device_memory_rsp {
    uint64_t free_mem;
    uint64_t total_mem;
};

struct rpc_msg_graph_recompute_req {
    uint32_t device;
};

#pragma pack(pop)

// RPC data structures
static ggml_guid_t ggml_backend_rpc_guid() {
    static ggml_guid guid = {0x99, 0x68, 0x5b, 0x6c, 0xd2, 0x83, 0x3d, 0x24, 0x25, 0x36, 0x72, 0xe1, 0x5b, 0x0e, 0x14, 0x03};
    return &guid;
}

struct ggml_backend_rpc_buffer_type_context {
    std::string endpoint;
    uint32_t    device;
    std::string name;
    size_t      alignment;
    size_t      max_size;
};

class rpc_dispatcher;
struct ggml_backend_rpc_context {
    std::shared_ptr<rpc_dispatcher> dispatcher;
    std::string endpoint;
    uint32_t    device;
    std::string name;
    uint64_t    last_graph_uid;
};
typedef ggml_backend_rpc_context  ggml_backend_rpc_device_context;

static std::unordered_map<std::string, ggml_backend_rpc_buffer_type_context*> rpc_server_map;

struct ggml_backend_rpc_buffer_context {
    std::shared_ptr<rpc_dispatcher>   dispatcher;
    //std::unordered_map<ggml_backend_buffer_t, void *> base_cache;
    void* base_ptr;
    uint64_t remote_ptr;
    std::string name;
};

// RPC helper functions

// Computes FNV-1a hash of the data
static uint64_t fnv_hash(const uint8_t * data, size_t len, uint64_t hash = 0xcbf29ce484222325ULL) {
    const uint64_t fnv_prime = 0x100000001b3ULL;

    for (size_t i = 0; i < len; ++i) {
        hash ^= data[i];
        hash *= fnv_prime;
    }
    return hash;
}

static bool send_msg(socket_ptr sock, const void * msg, size_t msg_size) {
    if (!sock->send_data(&msg_size, sizeof(msg_size))) {
        return false;
    }
    return sock->send_data(msg, msg_size);
}

static bool recv_msg(socket_ptr sock, void* msg, size_t msg_size) {
    uint64_t size;
    if (!sock->recv_data(&size, sizeof(size))) {
        return false;
    }
    if (size != msg_size) {
        return false;
    }
    return sock->recv_data(msg, msg_size);
}

static bool recv_msg(socket_ptr sock, std::vector<uint8_t>& input) {
    uint64_t size;
    if (!sock->recv_data(&size, sizeof(size))) {
        return false;
    }
    if (size > RPC_MAX_FRAME_SIZE || size > SIZE_MAX) {
        fprintf(stderr, "RPC frame size %" PRIu64 " exceeds limit %" PRIu64 "\n", size, (uint64_t) RPC_MAX_FRAME_SIZE);
        return false;
    }
    try {
        input.resize((size_t) size);
    }
    catch (const std::exception& e) {
        fprintf(stderr, "Failed to allocate input buffer of size %" PRIu64 ": %s\n", size, e.what());
        return false;
    }
    return size == 0 || sock->recv_data(input.data(), (size_t) size);
}

static bool parse_endpoint(const std::string & endpoint, std::string & host, int & port) {
    size_t pos = endpoint.find(':');
    if (pos == std::string::npos) {
        return false;
    }
    host = endpoint.substr(0, pos);
    try {
        port = std::stoi(endpoint.substr(pos + 1));
    }
    catch (...) {
        return false;
    }
    return true;
}

// RPC request : | rpc_cmd (1 byte) | request_size (8 bytes) | request_data (request_size bytes) |
// No response
static bool send_rpc_cmd(socket_ptr sock, enum rpc_cmd cmd, const void * input, size_t input_size) {
    uint8_t cmd_byte = cmd;
    if (!sock->send_data(&cmd_byte, sizeof(cmd_byte))) {
        return false;
    }
    if (!sock->send_data(&input_size, sizeof(input_size))) {
        return false;
    }
    if (!sock->send_data(input, input_size)) {
        return false;
    }
    return true;
}


// RPC request : | rpc_cmd (1 byte) | request_size (8 bytes) | request_data (request_size bytes) |
// RPC response: | response_size (8 bytes) | response_data (response_size bytes) |
static bool send_rpc_cmd(socket_ptr sock, enum rpc_cmd cmd, const void * input, size_t input_size, void * output, size_t output_size) {
    if (!send_rpc_cmd(sock, cmd, input, input_size)) {
        return false;
    }
    uint64_t out_size;
    if (!sock->recv_data(&out_size, sizeof(out_size))) {
        return false;
    }
    if (out_size != output_size) {
        return false;
    }
    if (!sock->recv_data(output, output_size)) {
        return false;
    }
    return true;
}


// RPC client-side implementation
static bool negotiate_hello(socket_ptr sock) {
    rpc_msg_hello_rsp response;
    bool status = send_rpc_cmd(sock, RPC_CMD_HELLO, nullptr, 0, &response, sizeof(response));
    RPC_STATUS_ASSERT(status);
    if (response.major != RPC_PROTO_MAJOR_VERSION || response.minor > RPC_PROTO_MINOR_VERSION) {
        fprintf(stderr, "RPC server version mismatch: %d.%d.%d\n", response.major, response.minor, response.patch);
        return false;
    }
    if (response.minor != RPC_PROTO_MINOR_VERSION || response.patch != RPC_PROTO_PATCH_VERSION) {
        fprintf(stderr, "WARNING: RPC server version mismatch: %d.%d.%d\n", response.major, response.minor, response.patch);
    }
    return true;
}

template <typename T>
class message_queue {
public:
    message_queue() {}

    bool push(const T & value) {
        std::unique_lock<std::mutex> lock(mutex);
        if (interrupted) {
            return false;
        }
        queue.push(value);
        cvar.notify_all();
        return true;
    }

    bool pop(T * out) {
        std::unique_lock<std::mutex> lock(mutex);
        cvar.wait(lock, [this] { return !queue.empty() || interrupted; });
        if (interrupted) {
            return false;
        }
        *out = queue.front();
        queue.pop();
        return true;
    }

    void interrupt() {
        std::unique_lock<std::mutex> lock(mutex);
        interrupted = true;
        lock.unlock();
        cvar.notify_all();
    }

private:
    bool interrupted = false;
    std::queue<T> queue;
    std::mutex mutex;
    std::condition_variable cvar;
};

class rpc_dispatcher {
public:
    rpc_dispatcher() {
    }

    void send(enum rpc_cmd cmd, std::shared_ptr<const void> input, size_t input_size);
    void send(enum rpc_cmd cmd, std::shared_ptr<const void> input, size_t input_size, void * output, size_t output_size);
    void send_async(enum rpc_cmd cmd, std::shared_ptr<const void> input, size_t input_size);
    void send_async(enum rpc_cmd cmd, std::shared_ptr<const void> input, size_t input_size, void * output, size_t output_size);

    ggml_backend_event_t event_new(ggml_backend_t dev);
    void event_free(ggml_backend_event_t event);
    void event_synchronize(ggml_backend_event_t event);
    void event_record(ggml_backend_event_t event);
    void synchronize();

    void start(const std::string & endpoint);
    void work();

    ~rpc_dispatcher();

private:
    struct rpc_msg {
        rpc_cmd                       cmd;
        std::shared_ptr<const void>   input;
        size_t                        input_size;
        void * output;
        size_t                        output_size;
        std::promise<void>            completion;
    };
    using rpc_msg_ptr = std::shared_ptr<rpc_msg>;
    using rpc_msg_queue = message_queue<rpc_msg_ptr>;
    struct rpc_event {
        rpc_msg_ptr              msg;
        std::shared_future<void> sf;
    };
    rpc_msg_queue    queue;
    socket_ptr       sock;
    std::atomic_bool running;
    std::thread      thread;
};

static void rpc_dispatcher_trampoline(rpc_dispatcher * dispatcher)
{
    dispatcher->work();
}

void rpc_dispatcher::send(enum rpc_cmd cmd, std::shared_ptr<const void> input, size_t input_size) {
    auto msg = std::make_shared<rpc_msg>();
    msg->cmd = cmd;
    msg->input = input;
    msg->input_size = input_size;
    msg->output = nullptr;
    msg->output_size = 0;
    GGML_ASSERT(queue.push(msg));
    auto future = msg->completion.get_future();
    future.wait();
}

void rpc_dispatcher::send_async(enum rpc_cmd cmd, std::shared_ptr<const void> input, size_t input_size) {
    auto msg = std::make_shared<rpc_msg>();
    msg->cmd = cmd;
    msg->input = input;
    msg->input_size = input_size;
    msg->output = nullptr;
    msg->output_size = 0;
    GGML_ASSERT(queue.push(msg));
}

void rpc_dispatcher::send(enum rpc_cmd cmd, std::shared_ptr<const void> input, size_t input_size, void * output, size_t output_size) {
    auto msg = std::make_shared<rpc_msg>();
    msg->cmd = cmd;
    msg->input = input;
    msg->input_size = input_size;
    msg->output = output;
    msg->output_size = output_size;
    GGML_ASSERT(queue.push(msg));
    auto future = msg->completion.get_future();
    future.wait();
}

void rpc_dispatcher::send_async(enum rpc_cmd cmd, std::shared_ptr<const void> input, size_t input_size, void * output, size_t output_size) {
    auto msg = std::make_shared<rpc_msg>();
    msg->cmd = cmd;
    msg->input = input;
    msg->input_size = input_size;
    msg->output = output;
    msg->output_size = output_size;
    GGML_ASSERT(queue.push(msg));
}

ggml_backend_event_t rpc_dispatcher::event_new(ggml_backend_t dev) {
    rpc_event * ev = new rpc_event;
    ev->msg = std::make_shared<rpc_msg>();
    ev->msg->cmd = RPC_CMD_NONE;
    ev->sf = ev->msg->completion.get_future().share();
    GGML_ASSERT(queue.push(ev->msg));
    return new ggml_backend_event{
        /* .device  = */ dev,
        /* .context = */ ev,
    };
}

void rpc_dispatcher::event_free(ggml_backend_event_t event) {
    rpc_event * ev = (rpc_event *)event->context;
    delete ev;
}

void rpc_dispatcher::event_synchronize(ggml_backend_event_t event) {
    rpc_event * ev = (rpc_event *)event->context;
    ev->sf.wait();
}

void rpc_dispatcher::event_record(ggml_backend_event_t event) {
    rpc_event * ev = (rpc_event *)event->context;
    ev->msg = std::make_shared<rpc_msg>();
    ev->msg->cmd = RPC_CMD_NONE;
    ev->sf = ev->msg->completion.get_future().share();
    GGML_ASSERT(queue.push(ev->msg));
}

void rpc_dispatcher::synchronize() {
    // to ensure all messages are processed, submit dummy message and wait for it to complete
    auto msg = std::make_shared<rpc_msg>();
    msg->cmd = RPC_CMD_NONE;
    GGML_ASSERT(queue.push(msg));
    msg->completion.get_future().wait();
}

void rpc_dispatcher::start(const std::string & endpoint) {
    std::string host;
    int port;
    if (!parse_endpoint(endpoint, host, port)) {
        GGML_ABORT("Failed to parse endpoint: %s\n", endpoint.c_str());
    }
    if (!rpc_transport_init()) {
        GGML_ABORT("RPC transport initialization failed\n");
    }
    sock = socket_t::connect(host.c_str(), port);
    if (sock == nullptr) {
        GGML_ABORT("Failed to connect to %s\n", endpoint.c_str());
    }
    if (!negotiate_hello(sock)) {
        GGML_ABORT("RPC handshake failed for %s\n", endpoint.c_str());
    }
    LOG_DBG("[%s] connected to %s\n", __func__, endpoint.c_str());
    running = true;
    thread = std::thread(rpc_dispatcher_trampoline, this);
}


void rpc_dispatcher::work() {
    while (running) {
        rpc_msg_ptr msg_ptr;
        if (!queue.pop(&msg_ptr)) {
            break;
        }
        if (msg_ptr->cmd != RPC_CMD_NONE) {
            if (msg_ptr->output) {
                bool status = send_rpc_cmd(sock, msg_ptr->cmd, msg_ptr->input.get(), msg_ptr->input_size, msg_ptr->output, msg_ptr->output_size);
                RPC_STATUS_ASSERT(status);
            } else {
                bool status = send_rpc_cmd(sock, msg_ptr->cmd, msg_ptr->input.get(), msg_ptr->input_size);
                RPC_STATUS_ASSERT(status);
            }
        }
        msg_ptr->completion.set_value();
    }
}

rpc_dispatcher::~rpc_dispatcher() {
    running = false;
    queue.interrupt();
    sock = nullptr;
    if (thread.joinable()) {
        thread.join();
    }
}

static std::shared_ptr<rpc_dispatcher> get_dispatcher(const std::string & endpoint) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);
    static std::unordered_map<std::string, std::weak_ptr<rpc_dispatcher>> dispatchers;

    auto it = dispatchers.find(endpoint);
    if (it != dispatchers.end()) {
        if (auto dispatcher = it->second.lock()) {
            return dispatcher;
        }
    }

    auto dispatcher = std::make_shared<rpc_dispatcher>();
    dispatcher->start(endpoint);
    dispatchers[endpoint] = dispatcher;
    return dispatcher;
}

GGML_CALL static const char * ggml_backend_rpc_buffer_get_name(ggml_backend_buffer_t buffer) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    return ctx->name.c_str();
}


static void ggml_backend_rpc_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_rpc_buffer_context* ctx = (ggml_backend_rpc_buffer_context*)buffer->context;
    auto request = std::make_shared<rpc_msg_free_buffer_req>();
    request->remote_ptr = ctx->remote_ptr;
    ctx->dispatcher->send(RPC_CMD_FREE_BUFFER, request, sizeof(*request));
    delete ctx;
}

static void * ggml_backend_rpc_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    if (ctx->base_ptr != nullptr) {
        return ctx->base_ptr;
    }
    auto request = std::make_shared<rpc_msg_buffer_get_base_req>();
    request->remote_ptr = ctx->remote_ptr;
    rpc_msg_buffer_get_base_rsp response;
    ctx->dispatcher->send(RPC_CMD_BUFFER_GET_BASE, request, sizeof(*request), &response, sizeof(response));
    ctx->base_ptr = reinterpret_cast<void *>(response.base_ptr);
    return ctx->base_ptr;
}


static bool ggml_backend_buffer_is_rpc(ggml_backend_buffer_t buffer) {
    return buffer->iface.free_buffer == ggml_backend_rpc_buffer_free_buffer;
}


static rpc_tensor serialize_tensor(const ggml_tensor * tensor, const std::shared_ptr<rpc_dispatcher> & dispatcher = nullptr) {
    rpc_tensor result;
    if (!tensor) {
        memset(&result, 0, sizeof(result));
        return result;
    }

    result.id = reinterpret_cast<uint64_t>(tensor);
    result.type = tensor->type;
    if (tensor->buffer && ggml_backend_buffer_is_rpc(tensor->buffer)) {
        ggml_backend_buffer_t buffer = tensor->buffer;
        ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
        // ref: https://github.com/ggml-org/llama.cpp/pull/26500
        if (ctx != nullptr && (dispatcher == nullptr || ctx->dispatcher == dispatcher)) {
            result.buffer = ctx->remote_ptr;
            result.data = reinterpret_cast<uint64_t>(tensor->data);
        } else {
            result.buffer = 0;
            result.data = 0;
        }
    } else {
        result.buffer = 0;
        result.data = 0;
    }
    for (uint32_t i = 0; i < GGML_MAX_DIMS; i++) {
        result.ne[i] = tensor->ne[i];
        result.nb[i] = tensor->nb[i];
    }
    result.op = tensor->op;
    for (uint32_t i = 0; i < GGML_MAX_OP_PARAMS / sizeof(int32_t); i++) {
        result.op_params[i] = tensor->op_params[i];
    }
    result.flags = tensor->flags;
    for (uint32_t i = 0; i < GGML_MAX_SRC; i++) {
        result.src[i] = reinterpret_cast<uint64_t>(tensor->src[i]);
    }
    result.view_src = reinterpret_cast<uint64_t>(tensor->view_src);
    result.view_offs = tensor->view_offs;

    // Avoid sending uninitialized data over the wire
    memset(result.name, 0, sizeof(result.name));
    memset(result.padding, 0, sizeof(result.padding));

    snprintf(result.name, GGML_MAX_NAME, "%s", tensor->name);
    return result;
}


GGML_CALL static void ggml_backend_rpc_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;

    // CUDA backend on the server pads everything to 512 due to CUDA limitations.
    // Due to bandwidth constraints, we only call the server init tensor functions if necessary.
    // In particular, only quantized tensors need padding
    if (ggml_is_quantized(tensor->type) && (tensor->ne[0] % 512 != 0) && (tensor->view_src == nullptr)) {
        auto request = std::make_shared<rpc_msg_init_tensor_req>();
        request->tensor = serialize_tensor(tensor);
        ctx->dispatcher->send(RPC_CMD_INIT_TENSOR, request, sizeof(*request));
    }
}

static void ggml_backend_rpc_buffer_memset_tensor(
    ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    auto request = std::make_shared<rpc_msg_memset_tensor_req>();
    request->tensor = serialize_tensor(tensor);
    request->offset = offset;
    request->size = size;
    request->value = value;
    ctx->dispatcher->send(RPC_CMD_MEMSET_TENSOR, request, sizeof(*request));
}

// input serialization format: | rpc_tensor | cache_flag (1 byte) | offset (8 bytes) | data (size bytes)
static std::shared_ptr<uint8_t> serialize_set_tensor(const rpc_tensor & rpc_tensor, uint8_t cache_flag, uint64_t offset, const void * data, size_t size, size_t & input_size) {
    input_size = sizeof(rpc_tensor) + sizeof(cache_flag) + sizeof(offset) + size;
    uint8_t * input = new uint8_t[input_size]();
    uint8_t * p = input;
    memcpy(p, &rpc_tensor, sizeof(rpc_tensor)); p += sizeof(rpc_tensor);
    memcpy(p, &cache_flag, sizeof(cache_flag)); p += sizeof(cache_flag);
    memcpy(p, &offset, sizeof(offset));     p += sizeof(offset);
    memcpy(p, data, size);
    return std::shared_ptr<uint8_t>(input, std::default_delete<uint8_t[]>());
}

// the hash cache is meant for weights, so that a model reload can skip re-sending them.
// compute-buffer inputs (the activations ggml_backend_sched copies between backends) must not
// take this path, otherwise with `rpc-server -c` every ubatch above the threshold is written
// to the cache directory and later served from there.
static bool rpc_use_hash_cache(const ggml_tensor * tensor, size_t size) {
    return size > HASH_THRESHOLD && tensor->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}

static void ggml_backend_rpc_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    rpc_tensor rpc_tensor = serialize_tensor(tensor);
    uint8_t cache_flag = 0;
    if (rpc_use_hash_cache(tensor, size)) {
        auto request = std::make_shared<rpc_msg_set_tensor_hash_req>();
        request->tensor = rpc_tensor;
        request->offset = offset;
        request->hash = fnv_hash((const uint8_t *)data, size);
        rpc_msg_set_tensor_hash_rsp response;
        ctx->dispatcher->send(RPC_CMD_SET_TENSOR_HASH, request, sizeof(*request), &response, sizeof(response));
        if (response.result) {
            // the server has the same data, no need to send it
            return;
        }
        // the server has no cache entry for this tensor - ask it to save one
        cache_flag = 1;
    }
    size_t input_size;
    auto input = serialize_set_tensor(rpc_tensor, cache_flag, offset, data, size, input_size);
    ctx->dispatcher->send(RPC_CMD_SET_TENSOR, input, input_size);
}

static void ggml_backend_rpc_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    auto request = std::make_shared<rpc_msg_get_tensor_req>();
    request->tensor = serialize_tensor(tensor);
    request->offset = offset;
    request->size = size;
    ctx->dispatcher->send(RPC_CMD_GET_TENSOR, request, sizeof(*request), data, size);
}

static bool ggml_backend_rpc_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    if (ggml_backend_buffer_is_rpc(src->buffer)) {
        // check if src and dst are on the same server
        ggml_backend_buffer_t src_buffer = src->buffer;
        ggml_backend_rpc_buffer_context * src_ctx = (ggml_backend_rpc_buffer_context *)src_buffer->context;
        ggml_backend_buffer_t dst_buffer = dst->buffer;
        ggml_backend_rpc_buffer_context * dst_ctx = (ggml_backend_rpc_buffer_context *)dst_buffer->context;
        if (src_ctx->dispatcher != dst_ctx->dispatcher) {
            return false;
        }
        ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
        auto request = std::make_shared<rpc_msg_copy_tensor_req>();
        request->src = serialize_tensor(src);
        request->dst = serialize_tensor(dst);
        rpc_msg_copy_tensor_rsp response;
        ctx->dispatcher->send(RPC_CMD_COPY_TENSOR, request, sizeof(*request), &response, sizeof(response));
        return response.result;
    }
    return false;
}

static void ggml_backend_rpc_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    auto request = std::make_shared<rpc_msg_buffer_clear_req>();
    request->remote_ptr = ctx->remote_ptr;
    request->value = value;
    ctx->dispatcher->send(RPC_CMD_BUFFER_CLEAR, request, sizeof(*request));
}


static ggml_backend_buffer_i ggml_backend_rpc_buffer_interface = {
    /* .get_name        = */ ggml_backend_rpc_buffer_get_name,
    /* .free_buffer     = */ ggml_backend_rpc_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_rpc_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_rpc_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_rpc_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_rpc_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_rpc_buffer_get_tensor,
    /* .cpy_tensor      = */ ggml_backend_rpc_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_rpc_buffer_clear,
    /* .reset           = */ NULL,
};

GGML_CALL static const char * ggml_backend_rpc_buffer_type_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_rpc_buffer_type_context * buft_ctx = (ggml_backend_rpc_buffer_type_context *)buft->context;
    return buft_ctx->name.c_str();
}

static std::string create_rpc_name(std::string endpoint, uint32_t device) {
    std::string dev_name = "RPC" + std::to_string(device) + "[" + std::string(endpoint) + "]";
    return dev_name;
}

static ggml_backend_buffer_t ggml_backend_rpc_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_rpc_buffer_type_context* buft_ctx = (ggml_backend_rpc_buffer_type_context*)buft->context;
    auto request = std::make_shared<rpc_msg_alloc_buffer_req>();
    request->device = buft_ctx->device;
    request->size = size;

    rpc_msg_alloc_buffer_rsp response;
    auto dispatcher = get_dispatcher(buft_ctx->endpoint);
    std::string name = create_rpc_name(buft_ctx->endpoint, buft_ctx->device);//  "RPC[" + std::string(buft_ctx->endpoint) + "]";
    dispatcher->send(RPC_CMD_ALLOC_BUFFER, request, sizeof(*request), &response, sizeof(response));

    if (response.remote_ptr != 0) {
        ggml_backend_buffer_t buffer = ggml_backend_buffer_init(buft,
            ggml_backend_rpc_buffer_interface,
            new ggml_backend_rpc_buffer_context{ dispatcher, nullptr, response.remote_ptr, name },
            response.remote_size);
        return buffer;
    }
    else {
        return nullptr;
    }
}


static size_t get_alignment(const std::shared_ptr<rpc_dispatcher> & dispatcher, uint32_t device) {
    auto request = std::make_shared<rpc_msg_get_alignment_req>();
    request->device = device;
    rpc_msg_get_alignment_rsp response;
    dispatcher->send(RPC_CMD_GET_ALIGNMENT, request, sizeof(*request), &response, sizeof(response));
    return response.alignment;
}


GGML_CALL static size_t ggml_backend_rpc_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    ggml_backend_rpc_buffer_type_context * buft_ctx = (ggml_backend_rpc_buffer_type_context *)buft->context;
    return buft_ctx->alignment;
}

static size_t get_max_size(const std::shared_ptr<rpc_dispatcher> & dispatcher, uint32_t device) {
    auto request = std::make_shared<rpc_msg_get_max_size_req>();
    request->device = device;
    rpc_msg_get_max_size_rsp response;
    dispatcher->send(RPC_CMD_GET_MAX_SIZE, request, sizeof(*request), &response, sizeof(response));
    return response.max_size;
}

GGML_CALL static size_t ggml_backend_rpc_get_max_size(ggml_backend_buffer_type_t buft) {
    ggml_backend_rpc_buffer_type_context * buft_ctx = (ggml_backend_rpc_buffer_type_context *)buft->context;
    return buft_ctx->max_size;
}

GGML_CALL static size_t ggml_backend_rpc_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    // should we query the remote server for the actual size
    bool rpc_get = false;

    // See comments in init_tensor.
    rpc_get |= ggml_is_quantized(tensor->type) && (tensor->ne[0] % 512 != 0) && (tensor->view_src == nullptr);

    // ops that require additional memory for fleeting data on certain backends
    // ref: https://github.com/ggml-org/llama.cpp/pull/15966
    rpc_get |= tensor->op == GGML_OP_FLASH_ATTN_EXT;
    rpc_get |= tensor->op == GGML_OP_MUL_MAT_ID;

    if (rpc_get) {
        ggml_backend_rpc_buffer_type_context * buft_ctx = (ggml_backend_rpc_buffer_type_context *)buft->context;

        // Cache key for calls to read the alloc_size.
        // We deliberately exclude src tensor dimensions from the key because:
        // 1. For CPU backends, alloc_size = ggml_nbytes(output) regardless of src shapes
        // 2. For GPU backends, the reservation graph uses max dimensions, so the
        //    cached value from reservation is always >= any subsequent request
        // 3. Including src dims causes cache misses per-ubatch (e.g. growing KV cache)
        //    which blocks the main thread behind in-flight GRAPH_COMPUTE commands
        struct alloc_size_cache_key {
            uint32_t device;
            uint32_t type;
            uint32_t op;
            int32_t  op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t)];
            uint32_t ne[GGML_MAX_DIMS];
        };

        alloc_size_cache_key key = {};
        key.device = buft_ctx->device;
        key.type = tensor->type;
        key.op = tensor->op;
        memcpy(key.op_params, tensor->op_params, sizeof(key.op_params));
        for (int i = 0; i < GGML_MAX_DIMS; i++) {
            key.ne[i] = (uint32_t)tensor->ne[i];
        }

        uint64_t cache_hash = fnv_hash((const uint8_t *)&key, sizeof(key));
        cache_hash = fnv_hash((const uint8_t *)buft_ctx->endpoint.data(), buft_ctx->endpoint.size(), cache_hash);

        // alloc sizes are immutable for a given tensor configuration
        static std::mutex cache_mutex;
        static std::unordered_map<uint64_t, size_t> cache;

        {
            std::lock_guard<std::mutex> lock(cache_mutex);
            auto it = cache.find(cache_hash);
            if (it != cache.end()) {
                return it->second;
            }
        }

        auto request = std::make_shared<rpc_msg_get_alloc_size_req>();
        request->device = buft_ctx->device;
        request->tensor = serialize_tensor(tensor);

        // .get_alloc_size could be a function of the tensor's srcs, so we must serialize them as well
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            request->srcs[i] = serialize_tensor(tensor->src[i]);
        }

        rpc_msg_get_alloc_size_rsp response;
        auto dispatcher = get_dispatcher(buft_ctx->endpoint);
        dispatcher->send(RPC_CMD_GET_ALLOC_SIZE, request, sizeof(*request), &response, sizeof(response));

        {
            std::lock_guard<std::mutex> lock(cache_mutex);
            cache[cache_hash] = response.alloc_size;
        }

        return response.alloc_size;
    }

    return ggml_nbytes(tensor);
}



static ggml_backend_buffer_type_i ggml_backend_rpc_buffer_type_interface = {
    /* .get_name         = */ ggml_backend_rpc_buffer_type_name,
    /* .alloc_buffer     = */ ggml_backend_rpc_buffer_type_alloc_buffer,
    /* .get_alignment    = */ ggml_backend_rpc_buffer_type_get_alignment,
    /* .get_max_size     = */ ggml_backend_rpc_get_max_size,
    /* .get_alloc_size   = */ ggml_backend_rpc_buffer_type_get_alloc_size,
    /* .is_host          = */ NULL,
};

GGML_CALL static const char * ggml_backend_rpc_name(ggml_backend_t backend) {
    ggml_backend_rpc_context * rpc_ctx = (ggml_backend_rpc_context *)backend->context;

    return rpc_ctx->name.c_str();
}

GGML_CALL static void ggml_backend_rpc_free(ggml_backend_t backend) {
    ggml_backend_rpc_context * rpc_ctx = (ggml_backend_rpc_context *)backend->context;
    delete rpc_ctx;
    delete backend;
}

GGML_CALL static void ggml_backend_rpc_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_rpc_context * ctx = (ggml_backend_rpc_context *)backend->context;
    rpc_tensor rpc_tensor = serialize_tensor(tensor);
    uint8_t cache_flag = 0;
    if (rpc_use_hash_cache(tensor, size)) {
        auto request = std::make_shared<rpc_msg_set_tensor_hash_req>();
        request->tensor = rpc_tensor;
        request->offset = offset;
        request->hash = fnv_hash((const uint8_t *)data, size);
        rpc_msg_set_tensor_hash_rsp response;
        // TODO: make this async
        ctx->dispatcher->send(RPC_CMD_SET_TENSOR_HASH, request, sizeof(*request), &response, sizeof(response));
        if (response.result) {
            // the server has the same data, no need to send it
            return;
        }
        // the server has no cache entry for this tensor - ask it to save one
        cache_flag = 1;
    }
    size_t input_size;
    auto input = serialize_set_tensor(rpc_tensor, cache_flag, offset, data, size, input_size);
    ctx->dispatcher->send_async(RPC_CMD_SET_TENSOR, input, input_size);
}

GGML_CALL static void ggml_backend_rpc_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_rpc_context * ctx = (ggml_backend_rpc_context *)backend->context;
    auto request = std::make_shared<rpc_msg_get_tensor_req>();
    request->tensor = serialize_tensor(tensor);
    request->offset = offset;
    request->size = size;
    ctx->dispatcher->send_async(RPC_CMD_GET_TENSOR, request, sizeof(*request), data, size);
}

GGML_CALL static ggml_backend_buffer_type_t ggml_backend_rpc_get_default_buffer_type(ggml_backend_t backend) {
    ggml_backend_rpc_context * ctx = (ggml_backend_rpc_context *)backend->context;
    return ggml_backend_rpc_buffer_type(ctx->endpoint.c_str(), ctx->device);
}

GGML_CALL static void ggml_backend_rpc_synchronize(ggml_backend_t backend) {
    ggml_backend_rpc_context * rpc_ctx = (ggml_backend_rpc_context *)backend->context;
    rpc_ctx->dispatcher->synchronize();
}

static void add_tensor(ggml_tensor * tensor, const ggml_cgraph * cgraph, const std::shared_ptr<rpc_dispatcher> & dispatcher, std::vector<rpc_tensor> & tensors, std::unordered_set<ggml_tensor *> & visited) {
    if (tensor == nullptr) {
        return;
    }
    if (visited.find(tensor) != visited.end()) {
        return;
    }
    visited.insert(tensor);
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        add_tensor(tensor->src[i], cgraph, dispatcher, tensors, visited);
    }
    add_tensor(tensor->view_src, cgraph, dispatcher, tensors, visited);
    rpc_tensor result = serialize_tensor(tensor, dispatcher);
    tensors.push_back(result);
}

static uint8_t * serialize_graph(uint32_t device, const ggml_cgraph * cgraph, const std::shared_ptr<rpc_dispatcher> & dispatcher, size_t * output_size) {
    uint32_t n_nodes = cgraph->n_nodes;
    std::vector<rpc_tensor> tensors;
    std::unordered_set<ggml_tensor *> visited;
    for (uint32_t i = 0; i < n_nodes; i++) {
        add_tensor(cgraph->nodes[i], cgraph, dispatcher, tensors, visited);
    }
    // serialization format:
    // | device (4 bytes) | n_nodes (4 bytes) | nodes (n_nodes * sizeof(uint64_t) | n_tensors (4 bytes) | tensors (n_tensors * sizeof(rpc_tensor)) |
    uint32_t n_tensors = tensors.size();
    *output_size = 2 * sizeof(uint32_t) + n_nodes * sizeof(uint64_t) + sizeof(uint32_t) + n_tensors * sizeof(rpc_tensor);
    uint8_t * output = new uint8_t[*output_size]();
    uint8_t * dest = output;
    memcpy(dest, &device, sizeof(device));
    dest += sizeof(device);
    memcpy(dest, &n_nodes, sizeof(n_nodes));
    dest += sizeof(n_nodes);
    for (uint32_t i = 0; i < n_nodes; i++) {
        memcpy(dest + i * sizeof(uint64_t), &cgraph->nodes[i], sizeof(uint64_t));
    }
    dest += n_nodes * sizeof(uint64_t);
    memcpy(dest, &n_tensors, sizeof(n_tensors));
    dest += sizeof(n_tensors);
    rpc_tensor * out_tensors = (rpc_tensor *)dest;
    memcpy(out_tensors, tensors.data(), n_tensors * sizeof(rpc_tensor));
    //printf("Graph size: %zu\n", *output_size);
    return output;
}

static uint8_t * serialize_viewoff(uint32_t device, const ggml_cgraph * cgraph, size_t * output_size) {
    uint32_t n_nodes = cgraph->n_nodes;

    // count CPY nodes
    uint32_t n_view_offs = 0;
    for (uint32_t i = 0; i < n_nodes; i++) {
        if (cgraph->nodes[i]->op == GGML_OP_CPY) {
            n_view_offs++;
        }
    }

    // serialization format:
    // | device (4 bytes) | n_view_offs (4 bytes) | view_offs (n_view_offs * sizeof(size_t)) |
    *output_size = sizeof(uint32_t) + sizeof(uint32_t) + n_view_offs * sizeof(size_t);
    uint8_t * output = new uint8_t[*output_size]();
    uint8_t * dest = output;
    memcpy(dest, &device, sizeof(device));
    dest += sizeof(device);
    memcpy(dest, &n_view_offs, sizeof(n_view_offs));
    dest += sizeof(n_view_offs);
    for (uint32_t i = 0; i < n_nodes; i++) {
        if (cgraph->nodes[i]->op == GGML_OP_CPY) {
            size_t view_offs = cgraph->nodes[i]->view_offs;
            memcpy(dest, &view_offs, sizeof(view_offs));
            dest += sizeof(view_offs);
        }
    }
    //printf("View off size: %zu\n", *output_size);
    return output;
}

static enum ggml_status ggml_backend_rpc_graph_compute(ggml_backend_t backend, ggml_cgraph* cgraph) {
    ggml_backend_rpc_context* rpc_ctx = (ggml_backend_rpc_context*)backend->context;
    ggml_backend_rpc_device_context * rpc_dev_ctx = (ggml_backend_rpc_device_context *)backend->context;
    GGML_ASSERT(cgraph->n_nodes > 0);
    bool reuse = cgraph->uid != 0 && rpc_dev_ctx->last_graph_uid == cgraph->uid;
    if (reuse) {
        size_t input_size = 0;
        // For graph recompute, we need to send kv view again
        uint8_t * input = serialize_viewoff(rpc_ctx->device, cgraph, &input_size);
        std::shared_ptr<uint8_t> input_ptr(input, std::default_delete<uint8_t[]>());
        rpc_ctx->dispatcher->send_async(RPC_CMD_GRAPH_RECOMPUTE, input_ptr, input_size);
    } else {
        rpc_dev_ctx->last_graph_uid = cgraph->uid;
        size_t input_size = 0;
        uint8_t * input = serialize_graph(rpc_ctx->device, cgraph, rpc_ctx->dispatcher, &input_size);
        std::shared_ptr<uint8_t> input_ptr(input, std::default_delete<uint8_t[]>());
        rpc_ctx->dispatcher->send_async(RPC_CMD_GRAPH_COMPUTE, input_ptr, input_size);
    }
    return GGML_STATUS_SUCCESS;
}

GGML_CALL static void ggml_backend_rpc_event_record(ggml_backend_event_t event) {
    ggml_backend_rpc_context * rpc_ctx = (ggml_backend_rpc_context *)event->backend->context;
    rpc_ctx->dispatcher->event_record(event);
}

GGML_CALL static void ggml_backend_rpc_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    // this is noop for RPC as we have a single stream
    GGML_UNUSED(backend);
    GGML_UNUSED(event);
}

GGML_CALL static bool ggml_backend_rpc_supports_op(ggml_backend_t backend, const ggml_tensor * op) {
    UNUSED(backend);
    if (op->op == GGML_OP_FLASH_ATTN_EXT && op->src[6]) {
        return false;
    }
    //TODO: call the remote backend and cache the results
    return true;
}

GGML_CALL static bool ggml_backend_rpc_supports_buft(ggml_backend_t backend, ggml_backend_buffer_type_t buft) {
    if (!buft || buft->iface.get_name != ggml_backend_rpc_buffer_type_name) {
        return false;
    }
    ggml_backend_rpc_buffer_type_context * buft_ctx = (ggml_backend_rpc_buffer_type_context *)buft->context;
    ggml_backend_rpc_context * rpc_ctx = (ggml_backend_rpc_context *)backend->context;   
    return buft_ctx->name == rpc_ctx->name;
}

static ggml_backend_event_t ggml_backend_rpc_device_event_new(ggml_backend_t dev) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)dev->context;
    auto dispatcher = get_dispatcher(ctx->endpoint);
    return dispatcher->event_new(dev);
}

static void ggml_backend_rpc_device_event_free(ggml_backend_event_t event) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)event->backend->context;
    auto dispatcher = get_dispatcher(ctx->endpoint);
    dispatcher->event_free(event);
}

static void ggml_backend_rpc_device_event_synchronize(ggml_backend_event_t event) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)event->backend->context;
    auto dispatcher = get_dispatcher(ctx->endpoint);
    dispatcher->event_synchronize(event);
}


static ggml_backend_i ggml_backend_rpc_interface = {
    /* .get_name                = */ ggml_backend_rpc_name,
    /* .free                    = */ ggml_backend_rpc_free,
    /* .get_default_buffer_type = */ ggml_backend_rpc_get_default_buffer_type,
    /* .set_tensor_async        = */ ggml_backend_rpc_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_rpc_get_tensor_async,
    /* .cpy_tensor_async        = */ NULL,
    /* .synchronize             = */ ggml_backend_rpc_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_rpc_graph_compute,
    /* .supports_op             = */ ggml_backend_rpc_supports_op,
    /* .supports_buft           = */ ggml_backend_rpc_supports_buft,
    /* .offload_op              = */ NULL,
    /* .event_new               = */ ggml_backend_rpc_device_event_new,
    /* .event_free              = */ ggml_backend_rpc_device_event_free,
    /* .event_record            = */ ggml_backend_rpc_event_record,
    /* .event_wait              = */ ggml_backend_rpc_event_wait,
    /* .event_synchronize       = */ ggml_backend_rpc_device_event_synchronize,
    /* .cpy_all_inputs          = */ NULL,
};

GGML_API GGML_CALL ggml_backend_buffer_type_t ggml_backend_rpc_buffer_type(const char * endpoint, uint32_t device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);
    std::string dev_name = create_rpc_name(endpoint, device);
    // NOTE: buffer types are allocated and never freed; this is by design
    static std::unordered_map<std::string, ggml_backend_buffer_type_t> buft_map;
    auto it = buft_map.find(dev_name);
    if (it != buft_map.end()) {
        return it->second;
    }
    auto dispatcher = get_dispatcher(endpoint);
    size_t alignment = get_alignment(dispatcher, device);
    size_t max_size = get_max_size(dispatcher, device);
    ggml_backend_rpc_buffer_type_context * buft_ctx = new ggml_backend_rpc_buffer_type_context {
        /* .endpoint  = */ endpoint,
        /* .device    = */  device,
        /* .name      = */  dev_name ,
        /* .alignment = */ alignment,
        /* .max_size  = */ max_size
    };
    rpc_server_map[dev_name] = buft_ctx;
    ggml_backend_buffer_type_t buft = new ggml_backend_buffer_type {
        /* .iface   = */ ggml_backend_rpc_buffer_type_interface,
        /* .context = */ buft_ctx
    };
    buft_map[dev_name] = buft;
    return buft;
}

// backend registry
GGML_CALL static ggml_backend_t ggml_backend_reg_rpc_init(const char* params, void* user_data) {
    auto rpc_ctx = (ggml_backend_rpc_buffer_type_context *) user_data;
    ggml_backend_t cuda_backend = ggml_backend_rpc_init(rpc_ctx->endpoint.c_str(), rpc_ctx->device);
    return cuda_backend;

    GGML_UNUSED(params);
}


extern "C" GGML_CALL int ggml_backend_rpc_reg_devices();

GGML_CALL int ggml_backend_rpc_reg_devices() {
    //static std::unordered_map<std::string, ggml_backend_buffer_type_t> buft_map;
    int device_count = (int)rpc_server_map.size();
    int i = 0;
    for (auto& it : rpc_server_map)
    {     
        std::string name = it.second->name;
        std::string endpoint = std::string(it.second->endpoint);
        uint32_t device = it.second->device;
        ggml_backend_register(name.c_str(), ggml_backend_reg_rpc_init, ggml_backend_rpc_buffer_type(endpoint.c_str(), device), &(it.second));
        i++;
    }
    return device_count;
}

GGML_CALL ggml_backend_t ggml_backend_rpc_init(const char * endpoint, uint32_t device) {
    std::string dev_name = create_rpc_name(endpoint, device);
    auto dispatcher = get_dispatcher(endpoint);
    ggml_backend_rpc_context * ctx = new ggml_backend_rpc_context {
        /* .dispatcher            = */ dispatcher,
        /*.endpoint             =*/ endpoint,
        /* .device              = */ device,
        /* .name                = */ dev_name,
        /* .last_graph_uid = */ 0,
    };

    ggml_backend_t backend = new ggml_backend {
        /* .guid      = */ ggml_backend_rpc_guid(),
        /* .interface = */ ggml_backend_rpc_interface,
        /* .context   = */ ctx
    };
    return backend;
}

GGML_API GGML_CALL bool ggml_backend_is_rpc(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_rpc_guid());
}

void ggml_backend_rpc_get_device_memory(const char * endpoint, uint32_t device, size_t * free, size_t * total) {
    auto dispatcher = get_dispatcher(endpoint);
    auto request = std::make_shared<rpc_msg_get_device_memory_req>();
    request->device = device;
    rpc_msg_get_device_memory_rsp response;
    dispatcher->send(RPC_CMD_GET_DEVICE_MEMORY, request, sizeof(*request), &response, sizeof(response));
    *free = response.free_mem;
    *total = response.total_mem;
}


// RPC server-side implementation

class rpc_server {
public:
    rpc_server(std::vector<ggml_backend_t> all_backends, const char * cache_dir)
        : backends(std::move(all_backends)), cache_dir(cache_dir) {
        stored_graphs.resize(backends.size());
    }
    ~rpc_server();
    void hello(rpc_msg_hello_rsp & response);
    bool alloc_buffer(const rpc_msg_alloc_buffer_req & request, rpc_msg_alloc_buffer_rsp & response);
    bool get_alignment(const rpc_msg_get_alignment_req & request, rpc_msg_get_alignment_rsp & response);
    bool get_max_size(const rpc_msg_get_max_size_req & request, rpc_msg_get_max_size_rsp & response);
    bool buffer_get_base(const rpc_msg_buffer_get_base_req & request, rpc_msg_buffer_get_base_rsp & response);
    bool free_buffer(const rpc_msg_free_buffer_req & request);
    bool buffer_clear(const rpc_msg_buffer_clear_req & request);
    bool memset_tensor(const rpc_msg_memset_tensor_req & request);
    bool set_tensor(const std::vector<uint8_t> & input);
    bool set_tensor_hash(const rpc_msg_set_tensor_hash_req & request, rpc_msg_set_tensor_hash_rsp & response);
    bool get_tensor(const rpc_msg_get_tensor_req & request, std::vector<uint8_t> & response);
    bool copy_tensor(const rpc_msg_copy_tensor_req & request, rpc_msg_copy_tensor_rsp & response);
    bool graph_compute(const std::vector<uint8_t> & input);
    bool graph_recompute(const std::vector<uint8_t> & input);
    bool init_tensor(const rpc_msg_init_tensor_req & request);
    bool get_alloc_size(const rpc_msg_get_alloc_size_req & request, rpc_msg_get_alloc_size_rsp & response);
    bool get_device_memory(const rpc_msg_get_device_memory_req & request, rpc_msg_get_device_memory_rsp & response);

    struct stored_graph {
        std::vector<uint8_t>   buffer;
        ggml_cgraph          * graph;
    };

private:
    bool get_cached_file(uint64_t hash, std::vector<uint8_t>& data);
    ggml_tensor * deserialize_tensor(struct ggml_context * ctx, const rpc_tensor * tensor);
    bool create_graph_tensors(struct ggml_context * ctx,
                              const std::unordered_map<uint64_t, const rpc_tensor*> & tensor_ptrs,
                              std::unordered_map<uint64_t, struct ggml_tensor*> & tensor_map);


    std::vector<ggml_backend_t> backends;
    const char* cache_dir;
    std::unordered_set<ggml_backend_buffer_t> buffers;
    // store the last computed graph for each backend
    std::vector<stored_graph> stored_graphs;
};

void rpc_server::hello(rpc_msg_hello_rsp& response) {
    response.major = RPC_PROTO_MAJOR_VERSION;
    response.minor = RPC_PROTO_MINOR_VERSION;
    response.patch = RPC_PROTO_PATCH_VERSION;
    LOG_DBG("[%s] version: %d.%d.%d\n", __func__, response.major, response.minor, response.patch);
}

bool rpc_server::get_alloc_size(const rpc_msg_get_alloc_size_req& request, rpc_msg_get_alloc_size_rsp& response) {
    uint32_t dev_id = request.device;
    if (dev_id >= backends.size()) {
        return false;
    }
    ggml_backend_buffer_type_t buft;
    struct ggml_init_params params {
        /*.mem_size   =*/ ggml_tensor_overhead()*(1 + GGML_MAX_SRC),
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
    };

    ggml_context_ptr ctx_ptr{ ggml_init(params) };
    if (ctx_ptr == nullptr) {
        return false;
    }
    ggml_context * ctx = ctx_ptr.get();

    ggml_tensor * tensor = deserialize_tensor(ctx, &request.tensor);
    if (tensor == nullptr) {
        GGML_LOG_ERROR("[%s] invalid tensor passed to get_alloc_size\n", __func__);
        return false;
    }
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (request.srcs[i].id != 0) {
            tensor->src[i] = deserialize_tensor(ctx, &request.srcs[i]);
            if (tensor->src[i] == nullptr) {
                GGML_LOG_ERROR("[%s] invalid source tensor passed to get_alloc_size\n", __func__);
                return false;
            }
        }
    }

    LOG_DBG("[%s] device: %d, buffer: %p, data: %p\n", __func__, dev_id, (void*)tensor->buffer, tensor->data);
    if (tensor->buffer == nullptr) {
        //No buffer allocated.
        buft = ggml_backend_get_default_buffer_type(backends[dev_id]);
    }
    else {
        buft = tensor->buffer->buft;
    }
    LOG_DBG("[%s] device: %d, buffer: %p, data: %p\n", __func__, dev_id, (void*)tensor->buffer, tensor->data);
    response.alloc_size = ggml_backend_buft_get_alloc_size(buft, tensor);

    return true;
}

bool rpc_server::alloc_buffer(const rpc_msg_alloc_buffer_req& request, rpc_msg_alloc_buffer_rsp& response) {
    uint32_t dev_id = request.device;
    if (dev_id >= backends.size()) {
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backends[dev_id]);
    ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(buft, request.size);
    response.remote_ptr = 0;
    response.remote_size = 0;
    if (buffer != nullptr) {
        response.remote_ptr = reinterpret_cast<uint64_t>(buffer);
        response.remote_size = buffer->size;
        LOG_DBG("[%s] device: %d, size: %" PRIu64 " -> remote_ptr: %" PRIx64 ", remote_size: %" PRIu64 "\n",
            __func__, dev_id, request.size, response.remote_ptr, response.remote_size);
        buffers.insert(buffer);
    }
    else {
        LOG_DBG("[%s] device: %d, size: %" PRIu64 " -> failed\n", __func__, dev_id, request.size);
    }
    return true;
}

bool rpc_server::get_alignment(const rpc_msg_get_alignment_req& request, rpc_msg_get_alignment_rsp& response) {
    uint32_t dev_id = request.device;
    if (dev_id >= backends.size()) {
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backends[dev_id]);
    size_t alignment = ggml_backend_buft_get_alignment(buft);
    LOG_DBG("[%s] device: %d, alignment: %lu\n", __func__, dev_id, alignment);
    response.alignment = alignment;
    return true;
}

bool rpc_server::get_max_size(const rpc_msg_get_max_size_req& request, rpc_msg_get_max_size_rsp& response) {
    uint32_t dev_id = request.device;
    if (dev_id >= backends.size()) {
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backends[dev_id]);
    size_t max_size = ggml_backend_buft_get_max_size(buft);
    LOG_DBG("[%s] device: %d, max_size: %lu\n", __func__, dev_id, max_size);
    response.max_size = max_size;
    return true;
}

bool rpc_server::buffer_get_base(const rpc_msg_buffer_get_base_req& request, rpc_msg_buffer_get_base_rsp& response) {
    LOG_DBG("[%s] remote_ptr: %" PRIx64 "\n", __func__, request.remote_ptr);
    ggml_backend_buffer_t buffer = reinterpret_cast<ggml_backend_buffer_t>(request.remote_ptr);
    if (buffers.find(buffer) == buffers.end()) {
        GGML_LOG_ERROR("[%s] buffer not found\n", __func__);
        return false;
    }
    void* base = ggml_backend_buffer_get_base(buffer);
    response.base_ptr = reinterpret_cast<uint64_t>(base);
    return true;
}

bool rpc_server::free_buffer(const rpc_msg_free_buffer_req& request) {
    LOG_DBG("[%s] remote_ptr: %" PRIx64 "\n", __func__, request.remote_ptr);
    ggml_backend_buffer_t buffer = reinterpret_cast<ggml_backend_buffer_t>(request.remote_ptr);
    if (buffers.find(buffer) == buffers.end()) {
        GGML_LOG_ERROR("[%s] buffer not found\n", __func__);
        return false;
    }
    // Discard all cached graphs to avoid use-after-free in graph_recompute,
    // since their nodes may hold pointers to the buffer being freed.
    for (auto & sg : stored_graphs) {
        sg.graph = nullptr;
    }
    ggml_backend_buffer_free(buffer);
    buffers.erase(buffer);
    return true;
}

bool rpc_server::buffer_clear(const rpc_msg_buffer_clear_req& request) {
    LOG_DBG("[%s] remote_ptr: %" PRIx64 ", value: %u\n", __func__, request.remote_ptr, request.value);
    ggml_backend_buffer_t buffer = reinterpret_cast<ggml_backend_buffer_t>(request.remote_ptr);
    if (buffers.find(buffer) == buffers.end()) {
        GGML_LOG_ERROR("[%s] buffer not found\n", __func__);
        return false;
    }
    ggml_backend_buffer_clear(buffer, request.value);
    return true;
}

static void ggml_backend_tensor_memset(struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    if (size == 0) {
        return;
    }

    GGML_ASSERT(buf != NULL && "tensor buffer not set");
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");
    GGML_ASSERT(buf->iface.memset_tensor != NULL && "memset not implemented by backend buffer");

    buf->iface.memset_tensor(buf, tensor, value, offset, size);
}


bool rpc_server::memset_tensor(const rpc_msg_memset_tensor_req & request) {
    struct ggml_init_params params {
        /*.mem_size   =*/ ggml_tensor_overhead(),
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr{ ggml_init(params) };
    if (ctx_ptr == nullptr) {
        return false;
    }
    ggml_context * ctx = ctx_ptr.get();
    ggml_tensor * tensor = deserialize_tensor(ctx, &request.tensor);
    if (tensor == nullptr || tensor->buffer == nullptr) {
        GGML_LOG_ERROR("[%s] error deserializing tensor\n", __func__);
        return false;
    }

    const uint64_t tensor_size = ggml_nbytes(tensor);
    if (request.offset > tensor_size || request.size > tensor_size - request.offset) {
        GGML_LOG_ERROR("[%s] tensor region (offset=%" PRIu64 ", size=%" PRIu64 ") out of tensor bounds [0, %" PRIu64 ")\n",
            __func__, request.offset, request.size, tensor_size);
        return false;
    }

    const uint64_t buffer_start = (uint64_t)ggml_backend_buffer_get_base(tensor->buffer);
    const uint64_t buffer_size = ggml_backend_buffer_get_size(tensor->buffer);
    if (request.tensor.data < buffer_start) {
        GGML_LOG_ERROR("[%s] tensor data before buffer start\n", __func__);
        return false;
    }
    const uint64_t data_offset = request.tensor.data - buffer_start;
    if (data_offset > buffer_size ||
        request.offset > buffer_size - data_offset ||
        request.size > buffer_size - data_offset - request.offset) {
        GGML_LOG_ERROR("[%s] tensor region out of buffer bounds\n", __func__);
        return false;
    }
    if (tensor->buffer->iface.memset_tensor == nullptr) {
        GGML_LOG_ERROR("[%s] memset not implemented by backend buffer\n", __func__);
        return false;
    }

    LOG_DBG("[%s] buffer: %p, data: %p, offset: %" PRIu64 ", size: %" PRIu64 ", value: %u\n",
        __func__, (void *)tensor->buffer, tensor->data, request.offset, request.size, request.value);
    ggml_backend_tensor_memset(tensor, request.value, request.offset, request.size);
    return true;
}

ggml_tensor * rpc_server::deserialize_tensor(struct ggml_context * ctx, const rpc_tensor * tensor) {
    if (tensor->type >= GGML_TYPE_COUNT) {
        LOG_DBG("[%s] invalid tensor type received: %u\n", __func__, tensor->type);
        return nullptr;
    }

    const int64_t blck = ggml_blck_size((enum ggml_type)tensor->type);
    const ggml_type_traits_t traits = ggml_internal_get_type_traits((enum ggml_type) tensor->type);
    if (blck <= 0 || traits.type_size == 0) {
        GGML_LOG_ERROR("[%s] invalid tensor type received (blck_size is %" PRId64 "): %u\n", __func__, blck, tensor->type);
        return nullptr;
    }
    if (!rpc_op_allowed((enum ggml_op) tensor->op)) {
        GGML_LOG_ERROR("[%s] disallowed tensor operator: %u\n", __func__, tensor->op);
        return nullptr;
    }

    uint64_t n_elems = 1;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (tensor->ne[i] == 0 || tensor->ne[i] > (uint64_t) INT32_MAX) {
            GGML_LOG_ERROR("[%s] invalid tensor dimension %d: %" PRIu64 "\n", __func__, i, tensor->ne[i]);
            return nullptr;
        }
        if (tensor->ne[i] > UINT64_MAX / n_elems) {
            GGML_LOG_ERROR("[%s] tensor element count overflow\n", __func__);
            return nullptr;
        }
        n_elems *= tensor->ne[i];
    }
    if (tensor->ne[0] % (uint64_t) blck != 0) {
        GGML_LOG_ERROR("[%s] tensor row length is not a multiple of block size\n", __func__);
        return nullptr;
    }

    ggml_tensor * result = ggml_new_tensor_4d(ctx, (ggml_type) tensor->type,
        (int64_t) tensor->ne[0], (int64_t) tensor->ne[1], (int64_t) tensor->ne[2], (int64_t) tensor->ne[3]);

    if (result == nullptr) {
        GGML_LOG_ERROR("[%s] ggml_new_tensor_4d failed for type %u\n", __func__, tensor->type);
        return nullptr;
    }

    for (uint32_t i = 0; i < GGML_MAX_DIMS; i++) {
        if (tensor->nb[i] > SIZE_MAX || (tensor->ne[i] > 1 && tensor->nb[i] == 0)) {
            GGML_LOG_ERROR("[%s] invalid tensor stride\n", __func__);
            return nullptr;
        }
        result->nb[i] = (size_t) tensor->nb[i];
    }

    // compute ggml_nbytes() without overflow
    uint64_t span = 0;
    const int first_dim = blck == 1 ? 0 : 1;
    for (int i = first_dim; i < GGML_MAX_DIMS; ++i) {
        const uint64_t n = tensor->ne[i] - 1;
        if (n != 0 && result->nb[i] > (SIZE_MAX - span) / n) {
            GGML_LOG_ERROR("[%s] tensor stride span overflow\n", __func__);
            return nullptr;
        }
        span += n * result->nb[i];
    }
    uint64_t base_size;
    if (blck == 1) {
        if (traits.type_size > SIZE_MAX - (size_t) traits.row_meta_size) {
            GGML_LOG_ERROR("[%s] tensor byte size overflow\n", __func__);
            return nullptr;
        }
        base_size = traits.type_size + (size_t) traits.row_meta_size;
    } else {
        base_size = ggml_row_size((enum ggml_type) tensor->type, (int64_t) tensor->ne[0]);
    }
    if (base_size > SIZE_MAX - span) {
        GGML_LOG_ERROR("[%s] tensor byte size overflow\n", __func__);
        return nullptr;
    }
    const uint64_t tensor_size = base_size + span;

    if (tensor->buffer != 0) {
        result->buffer = reinterpret_cast<ggml_backend_buffer_t>(tensor->buffer);
        if (buffers.find(result->buffer) == buffers.end()) {
            GGML_LOG_ERROR("[%s] unknown buffer handle\n", __func__);
            return nullptr;
        }
        const uint64_t buffer_start = (uint64_t) ggml_backend_buffer_get_base(result->buffer);
        const uint64_t buffer_size = (uint64_t) ggml_backend_buffer_get_size(result->buffer);
        if (tensor->data < buffer_start) {
            GGML_LOG_ERROR("[%s] tensor data range is outside its backing buffer\n", __func__);
            return nullptr;
        }
        const uint64_t data_offs = tensor->data - buffer_start;
        if (data_offs > buffer_size || tensor_size > buffer_size - data_offs) {
            GGML_LOG_ERROR("[%s] tensor data range is outside its backing buffer\n", __func__);
            return nullptr;
        }
    }

    result->op = (ggml_op) tensor->op;
    for (uint32_t i = 0; i < GGML_MAX_OP_PARAMS / sizeof(int32_t); i++) {
        result->op_params[i] = tensor->op_params[i];
    }
    result->flags = tensor->flags;
    result->data = reinterpret_cast<void *>(tensor->data);
    ggml_set_name(result, tensor->name);
    return result;
}


bool rpc_server::set_tensor(const std::vector<uint8_t> & input) {
    // serialization format: | rpc_tensor | cache_flag (1 byte) | offset (8 bytes) | data (size bytes) |
    uint8_t  cache_flag;
    uint64_t offset;
    const size_t header_size = sizeof(rpc_tensor) + sizeof(cache_flag) + sizeof(offset);
    if (input.size() < header_size) {
        return false;
    }
    const rpc_tensor * in_tensor = (const rpc_tensor *)input.data();
    memcpy(&cache_flag, input.data() + sizeof(rpc_tensor), sizeof(cache_flag));
    memcpy(&offset, input.data() + sizeof(rpc_tensor) + sizeof(cache_flag), sizeof(offset));
    const size_t size = input.size() - header_size;

    struct ggml_init_params params {
        /*.mem_size   =*/ ggml_tensor_overhead(),
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr{ ggml_init(params) };
    if (ctx_ptr == nullptr) {
        return false;
    }
    ggml_context * ctx = ctx_ptr.get();
    ggml_tensor * tensor = deserialize_tensor(ctx, in_tensor);
    if (tensor == nullptr || tensor->buffer == nullptr) {
        GGML_LOG_ERROR("[%s] error deserializing tensor\n", __func__);
        return false;
    }
    LOG_DBG("[%s] buffer: %p, data: %p, offset: %" PRIu64 ", size: %zu\n", __func__, (void *)tensor->buffer, tensor->data, offset, size);

    const uint64_t tensor_size = ggml_nbytes(tensor);
    if (offset > tensor_size || size > tensor_size - offset) {
        GGML_LOG_ERROR("[%s] tensor data region (offset=%" PRIu64 ", size=%zu) out of tensor bounds [0, %" PRIu64 ")\n",
            __func__, offset, size, tensor_size);
        return false;
    }

    const void * data = input.data() + header_size;
    if (cache_dir && cache_flag) {
        uint64_t hash = fnv_hash((const uint8_t *)data, size);
        char hash_str[17];
        snprintf(hash_str, sizeof(hash_str), "%016" PRIx64, hash);
        // save to cache_dir/hash_str
        fs::path cache_file = fs::path(cache_dir) / hash_str;
        std::ofstream ofs(cache_file, std::ios::binary);
        ofs.write((const char *)data, size);
        printf("[%s] saved to '%s'\n", __func__, cache_file.string().c_str());
    }
    ggml_backend_tensor_set(tensor, data, offset, size);
    return true;
}


bool rpc_server::get_cached_file(uint64_t hash, std::vector<uint8_t>& data) {
    if (!cache_dir) {
        return false;
    }
    char hash_str[17];
    snprintf(hash_str, sizeof(hash_str), "%016" PRIx64, hash);
    fs::path cache_file = fs::path(cache_dir) / hash_str;
    if (!fs::exists(cache_file)) {
        return false;
    }
    std::ifstream ifs(cache_file, std::ios::binary);
    ifs.seekg(0, std::ios::end);
    size_t size = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    data.resize(size);
    ifs.read((char*)data.data(), size);
    return true;
}

bool rpc_server::set_tensor_hash(const rpc_msg_set_tensor_hash_req& request, rpc_msg_set_tensor_hash_rsp& response)
{
    std::vector<uint8_t> cached_file;
    if (!get_cached_file(request.hash, cached_file)) {
        response.result = 0;
        return true;
    }
    size_t size = cached_file.size();
    struct ggml_init_params params {
        /*.mem_size   =*/ ggml_tensor_overhead(),
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr{ ggml_init(params) };
    if (ctx_ptr == nullptr) {
        return false;
    }
    ggml_context* ctx = ctx_ptr.get();
    ggml_tensor* tensor = deserialize_tensor(ctx, &request.tensor);
    if (tensor == nullptr || tensor->buffer == nullptr) {
        GGML_LOG_ERROR("[%s] error deserializing tensor\n", __func__);
        return false;
    }
    LOG_DBG("[%s] buffer: %p, data: %p, offset: %" PRIu64 ", size: %zu, hash: %" PRIx64 "\n",
        __func__, (void*)tensor->buffer, tensor->data, request.offset, size, request.hash);

    const uint64_t tensor_size = ggml_nbytes(tensor);
    if (request.offset > tensor_size || size > tensor_size - request.offset) {
        GGML_LOG_ERROR("[%s] tensor data region (offset=%" PRIu64 ", size=%zu, hash=0x%" PRIx64 ") out of tensor bounds [0, %" PRIu64 ")\n",
            __func__, request.offset, size, request.hash, tensor_size);
        return false;
    }
    ggml_backend_tensor_set(tensor, cached_file.data(), request.offset, size);
    response.result = 1;
    return true;
}

bool rpc_server::init_tensor(const rpc_msg_init_tensor_req& request) {
    struct ggml_init_params params {
        /*.mem_size   =*/ ggml_tensor_overhead(),
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
    };

    ggml_context_ptr ctx_ptr{ ggml_init(params) };
    if (ctx_ptr == nullptr) {
        return false;
    }
    ggml_context* ctx = ctx_ptr.get();
    ggml_tensor* tensor = deserialize_tensor(ctx, &request.tensor);
    if (tensor == nullptr) {
        LOG_DBG("Null tensor pointer passed to server init_tensor function.\n");
        return false;
    }

    // Call the backend's buffer_init_tensor function
    ggml_backend_buffer_t buffer = tensor->buffer;
    if (buffer && buffer->iface.init_tensor) {
        buffer->iface.init_tensor(buffer, tensor);
    } else {
        if (!buffer) {
            GGML_LOG_ERROR("Tensor with null buffer passed to init_tensor function\n");
        }
    }
    if (tensor->extra != nullptr) {
        // This pointer can either be passed around client/server, or probably better stored server-side and kept track of.
        // Currently unimplemented.
        LOG_DBG("tensor->extra populated by the backend, this is currently unsupported.\n");
        return false;
    }

    return true;
}

bool rpc_server::get_tensor(const rpc_msg_get_tensor_req& request, std::vector<uint8_t>& response) {
    struct ggml_init_params params {
        /*.mem_size   =*/ ggml_tensor_overhead(),
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr{ ggml_init(params) };
    if (ctx_ptr == nullptr) {
        return false;
    }
    ggml_context* ctx = ctx_ptr.get();
    ggml_tensor* tensor = deserialize_tensor(ctx, &request.tensor);
    if (tensor == nullptr || tensor->buffer == nullptr) {
        GGML_LOG_ERROR("[%s] error deserializing tensor\n", __func__);
        return false;
    }
    LOG_DBG("[%s] buffer: %p, data: %p, offset: %" PRIu64 ", size: %" PRIu64 "\n", __func__, (void*)tensor->buffer, tensor->data, request.offset, request.size);

    const uint64_t tensor_size = ggml_nbytes(tensor);
    if (request.offset > tensor_size || request.size > tensor_size - request.offset) {
        GGML_LOG_ERROR("[%s] requested tensor region (offset=%" PRIu64 ", size=%" PRIu64 ") out of tensor bounds [0, %" PRIu64 ")\n",
            __func__, request.offset, request.size, tensor_size);
        return false;
    }

    response.resize(request.size, 0);
    ggml_backend_tensor_get(tensor, response.data(), request.offset, request.size);
    return true;
}
bool rpc_server::copy_tensor(const rpc_msg_copy_tensor_req& request, rpc_msg_copy_tensor_rsp& response) {
    struct ggml_init_params params {
        /*.mem_size   =*/ 2 * ggml_tensor_overhead(),
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr{ ggml_init(params) };
    if (ctx_ptr == nullptr) {
        return false;
    }
    ggml_context* ctx = ctx_ptr.get();
    ggml_tensor* src = deserialize_tensor(ctx, &request.src);
    ggml_tensor* dst = deserialize_tensor(ctx, &request.dst);
    if(src == nullptr || dst == nullptr || src->buffer == nullptr || dst->buffer == nullptr) {
        GGML_LOG_ERROR("[%s] error deserializing tensors\n", __func__);
        return false;
    }

    uint64_t src_size = (uint64_t)ggml_nbytes(src);
    uint64_t dst_data = (uint64_t)dst->data;
    uint64_t dst_base = (uint64_t)ggml_backend_buffer_get_base(dst->buffer);
    uint64_t dst_buf_sz = (uint64_t)ggml_backend_buffer_get_size(dst->buffer);

    if (src_size != (uint64_t)ggml_nbytes(dst) || dst_data < dst_base ||
            dst_data - dst_base > dst_buf_sz || src_size > dst_buf_sz - (dst_data - dst_base)) {
        LOG_DBG("[%s] out-of-bounds write in rpc_server::copy_tensor:\n"
            "    write range : [0x%" PRIx64 ", 0x%" PRIx64 "]\n"
            "    buffer base: [0x%" PRIx64 ", 0x%" PRIx64 "]\n",
            __func__,
            dst_data,
            dst_data + src_size,
            dst_base,
            dst_base + dst_buf_sz);
        return false;
    }

    LOG_DBG("[%s] src->buffer: %p, dst->buffer: %p\n",
        __func__, (void*)src->buffer, (void*)dst->buffer);

    response.result = ggml_backend_buffer_copy_tensor(src, dst);
    return true;
}

bool rpc_server::create_graph_tensors(
    struct ggml_context * ctx,
    const std::unordered_map<uint64_t, const rpc_tensor*> & tensor_ptrs,
    std::unordered_map<uint64_t, struct ggml_tensor*> & tensor_map) {
    tensor_map.reserve(tensor_ptrs.size());
    for (const auto & [id, tensor] : tensor_ptrs) {
        ggml_tensor * result = deserialize_tensor(ctx, tensor);
        if (result == nullptr) {
            return false;
        }
        if (result->buffer == nullptr && result->data != nullptr) {
            GGML_LOG_ERROR("[%s] invalid data ptr\n", __func__);
            return false;
        }
        if (tensor->view_offs > (uint64_t) SIZE_MAX) {
            GGML_LOG_ERROR("[%s] invalid view offset\n", __func__);
            return false;
        }
        result->view_offs = (size_t) tensor->view_offs;
        tensor_map.emplace(id, result);
    }

    for (const auto & [id, tensor] : tensor_ptrs) {
        ggml_tensor * result = tensor_map[id];
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            if (tensor->src[i] == 0) {
                continue;
            }
            if (tensor->src[i] == id) {
                // ggml_cast is a CPY node whose src[1] is itself
                if (tensor->op != GGML_OP_CPY || i != 1) {
                    GGML_LOG_ERROR("[%s] tensor self-reference in src[%d]\n", __func__, i);
                    return false;
                }
                result->src[i] = result;
                continue;
            }
            auto it = tensor_map.find(tensor->src[i]);
            if (it == tensor_map.end()) {
                GGML_LOG_ERROR("[%s] missing source tensor\n", __func__);
                return false;
            }
            result->src[i] = it->second;
        }
        if (tensor->view_src != 0) {
            if (tensor->view_src == id) {
                GGML_LOG_ERROR("[%s] tensor self-reference in view_src\n", __func__);
                return false;
            }
            auto it = tensor_map.find(tensor->view_src);
            if (it == tensor_map.end()) {
                GGML_LOG_ERROR("[%s] missing view source tensor\n", __func__);
                return false;
            }
            result->view_src = it->second;
        }
        if (result->view_src != nullptr) {
            const uint64_t base_size = ggml_nbytes(result->view_src);
            const uint64_t view_size = ggml_nbytes(result);
            if (result->view_offs > base_size || view_size > base_size - result->view_offs) {
                GGML_LOG_ERROR("[%s] tensor view exceeds its backing tensor\n", __func__);
                return false;
            }
        }
    }

    // reject cyclic tensor dependencies
    std::unordered_map<uint64_t, uint8_t> state;
    state.reserve(tensor_ptrs.size());
    struct frame {
        uint64_t id;
        int next;
    };
    std::vector<frame> stack;
    for (const auto & [start, tensor] : tensor_ptrs) {
        if (state[start] != 0) {
            continue;
        }
        state[start] = 1;
        stack.push_back({start, 0});
        while (!stack.empty()) {
            frame & f = stack.back();
            const rpc_tensor * t = tensor_ptrs.at(f.id);
            bool pushed = false;
            while (f.next < GGML_MAX_SRC + 1) {
                const int idx = f.next++;
                const uint64_t dep = idx < GGML_MAX_SRC ? t->src[idx] : t->view_src;
                if (dep == 0) {
                    continue;
                }
                if (dep == f.id) {
                    if (t->op == GGML_OP_CPY && idx == 1) {
                        continue;
                    }
                    GGML_LOG_ERROR("[%s] cyclic tensor dependency\n", __func__);
                    return false;
                }
                if (state[dep] == 1) {
                    GGML_LOG_ERROR("[%s] cyclic tensor dependency\n", __func__);
                    return false;
                }
                if (state[dep] == 2) {
                    continue;
                }
                state[dep] = 1;
                stack.push_back({dep, 0});
                pushed = true;
                break;
            }
            if (!pushed && f.next >= GGML_MAX_SRC + 1) {
                state[f.id] = 2;
                stack.pop_back();
            }
        }
    }
    return true;
}

bool rpc_server::graph_compute(const std::vector<uint8_t>& input) {
    // serialization format:
    // | device (4 bytes) | n_nodes (4 bytes) | nodes (n_nodes * sizeof(uint64_t)) | n_tensors (4 bytes) | tensors (n_tensors * sizeof(rpc_tensor)) |
    if (input.size() < 2 * sizeof(uint32_t) + sizeof(uint32_t)) {
        return false;
    }
    const uint8_t* src = input.data();
    uint32_t device;
    memcpy(&device, src, sizeof(device));
    src += sizeof(device);
    if (device >= backends.size()) {
        return false;
    }
    uint32_t n_nodes;
    memcpy(&n_nodes, src, sizeof(n_nodes));
    src += sizeof(n_nodes);
    if (n_nodes == 0 || n_nodes > (1u << 20)) {
        return false;
    }
    if ((size_t)(src - input.data()) + (size_t)n_nodes * sizeof(uint64_t) + sizeof(uint32_t) > input.size()) {
        return false;
    }
    std::vector<uint64_t> nodes(n_nodes);
    memcpy(nodes.data(), src, (size_t)n_nodes * sizeof(uint64_t));
    src += (size_t)n_nodes * sizeof(uint64_t);
    uint32_t n_tensors;
    memcpy(&n_tensors, src, sizeof(n_tensors));
    src += sizeof(n_tensors);
    if (n_tensors == 0 || n_tensors > (1u << 20)) {
        return false;
    }
    if ((size_t)(src - input.data()) + (size_t)n_tensors * sizeof(rpc_tensor) != input.size()) {
        return false;
    }
    std::vector<rpc_tensor> tensors(n_tensors);
    memcpy(tensors.data(), src, (size_t)n_tensors * sizeof(rpc_tensor));
    LOG_DBG("[%s] device: %u, n_nodes: %u, n_tensors: %u\n", __func__, device, n_nodes, n_tensors);

    const size_t buf_size = ggml_tensor_overhead() * ((size_t)n_nodes + n_tensors) + ggml_graph_overhead_custom(n_nodes, false);
    std::vector<uint8_t> new_buffer;
    try {
        new_buffer.resize(buf_size);
    } catch (const std::exception& e) {
        GGML_LOG_ERROR("[%s] failed to allocate graph buffer: %s\n", __func__, e.what());
        return false;
    }
    struct ggml_init_params params = {
        /*.mem_size   =*/ buf_size,
        /*.mem_buffer =*/ new_buffer.data(),
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr{ ggml_init(params) };
    if (ctx_ptr == nullptr) {
        return false;
    }
    ggml_context* ctx = ctx_ptr.get();
    struct ggml_cgraph* graph = ggml_new_graph_custom(ctx, n_nodes, false);
    if (graph == nullptr) {
        return false;
    }
    graph->n_nodes = n_nodes;
    std::unordered_map<uint64_t, const rpc_tensor*> tensor_ptrs;
    tensor_ptrs.reserve(n_tensors);
    for (uint32_t i = 0; i < n_tensors; i++) {
        if (!tensor_ptrs.emplace(tensors[i].id, &tensors[i]).second) {
            GGML_LOG_ERROR("[%s] duplicated tensor id %" PRIu64 "\n", __func__, tensors[i].id);
            return false;
        }
    }
    std::unordered_map<uint64_t, ggml_tensor*> tensor_map;
    if (!create_graph_tensors(ctx, tensor_ptrs, tensor_map)) {
        return false;
    }
    for (uint32_t i = 0; i < n_nodes; i++) {
        auto it = tensor_map.find(nodes[i]);
        if (it == tensor_map.end() || it->second == nullptr) {
            GGML_LOG_ERROR("[%s] failed to create graph node %d\n", __func__, i);
            return false;
        }
        graph->nodes[i] = it->second;
        if (!rpc_op_allowed(graph->nodes[i]->op)) {
            GGML_LOG_ERROR("[%s] disallowed graph node operator: %d\n", __func__, (int) graph->nodes[i]->op);
            return false;
        }
    }
    ggml_status status = ggml_backend_graph_compute(backends[device], graph);
    if (status != GGML_STATUS_SUCCESS) {
        GGML_LOG_ERROR("[%s] graph compute failed: %s\n", __func__, ggml_status_to_string(status));
        return false;
    }
    stored_graphs[device].graph = nullptr;
    stored_graphs[device].buffer = std::move(new_buffer);
    stored_graphs[device].graph = graph;
    return true;
}

bool rpc_server::graph_recompute(const std::vector<uint8_t> & input) {
    if (input.size() < 2 * sizeof(uint32_t)) {
        return false;
    }
    const uint8_t * src = input.data();
    uint32_t device;
    memcpy(&device, src, sizeof(device));
    src += sizeof(device);
    if (device >= backends.size()) {
        return false;
    }
    if (stored_graphs[device].graph == nullptr) {
        return false;
    }
    ggml_cgraph * graph = stored_graphs[device].graph;
    uint32_t n_view_offs;
    memcpy(&n_view_offs, src, sizeof(n_view_offs));
    src += sizeof(n_view_offs);
    const size_t remaining = input.size() - (size_t)(src - input.data());
    if (n_view_offs > remaining / sizeof(size_t) ||
            (size_t) n_view_offs * sizeof(size_t) != remaining) {
        return false;
    }
    const int n_nodes = graph->n_nodes;
    if (n_view_offs > (uint32_t) n_nodes) {
        return false;
    }
    std::vector<std::pair<ggml_tensor *, size_t>> updates;
    updates.reserve(n_view_offs);
    for (int i = 0; i < n_nodes; i++) {
        auto node = graph->nodes[i];
        if (node == nullptr) {
            continue;
        }
        if (node->op == GGML_OP_CPY) {
            if (updates.size() >= n_view_offs) {
                return false;
            }
            size_t view_offs;
            memcpy(&view_offs, src, sizeof(view_offs));
            src += sizeof(view_offs);
            if (node->view_src == nullptr) {
                // ggml_cast has no backing view
                if (view_offs != 0 || node->view_offs != 0) {
                    return false;
                }
                updates.emplace_back(node, 0);
                continue;
            }
            if (node->src[1] == nullptr || node->src[1] == node) {
                return false;
            }
            if (node->src[1] != node->view_src && node->src[1]->view_src != node->view_src) {
                return false;
            }
            if (node->src[1]->buffer != nullptr && node->src[1]->buffer != node->view_src->buffer) {
                return false;
            }
            if (node->view_src->buffer == nullptr || node->view_src->data == nullptr) {
                return false;
            }
            const uint64_t node_size = (uint64_t) ggml_nbytes(node->src[1]);
            const uint64_t backing_size = (uint64_t) ggml_nbytes(node->view_src);
            if (node_size != (uint64_t) ggml_nbytes(node) ||
                    view_offs > backing_size || node_size > backing_size - view_offs) {
                return false;
            }
            const uint64_t view_base = (uint64_t) node->view_src->data;
            if (view_offs > UINT64_MAX - view_base) {
                return false;
            }
            const uint64_t new_addr = view_base + view_offs;
            const uint64_t buffer_start = (uint64_t) ggml_backend_buffer_get_base(node->view_src->buffer);
            const uint64_t buffer_size = (uint64_t) ggml_backend_buffer_get_size(node->view_src->buffer);
            if (new_addr < buffer_start || new_addr - buffer_start > buffer_size ||
                    node_size > buffer_size - (new_addr - buffer_start)) {
                return false;
            }
            updates.emplace_back(node, view_offs);
        }
    }
    if (updates.size() != n_view_offs) {
        return false;
    }
    for (auto & [node, view_offs] : updates) {
        if (view_offs != node->view_offs) {
            node->view_offs = view_offs;
            node->src[1]->data = (char *)node->view_src->data + view_offs;
            node->data = node->src[1]->data;
        }
    }
    LOG_DBG("[%s] device: %u\n", __func__, device);
    ggml_status status = ggml_backend_graph_compute(backends[device], graph);
    if (status != GGML_STATUS_SUCCESS) {
        GGML_LOG_ERROR("[%s] graph compute failed: %s\n", __func__, ggml_status_to_string(status));
        return false;
    }
    return true;
}

rpc_server::~rpc_server() {
    for (auto buffer : buffers) {
        ggml_backend_buffer_free(buffer);
    }
}
static void rpc_serve_client(const std::vector<ggml_backend_t>& backends, const char* cache_dir,
    socket_ptr sock, const std::vector<size_t>& free_mem, const std::vector<size_t>& total_mem) {
    rpc_server server(backends, cache_dir);
    uint8_t cmd;
    if (!sock->recv_data(&cmd, 1)) {
        return;
    }
    // the first command sent by the client must be HELLO
    if (cmd != RPC_CMD_HELLO) {
        fprintf(stderr, "Expected HELLO command, update client\n");
        return;
    }
    if (!recv_msg(sock, nullptr, 0)) {
        return;
    }
    rpc_msg_hello_rsp response;
    server.hello(response);
    if (!send_msg(sock, &response, sizeof(response))) {
        return;
    }
    try {
    while (true) {
        if (!sock->recv_data(&cmd, 1)) {
            break;
        }
        if (cmd >= RPC_CMD_COUNT) {
            // fail fast if the command is invalid
            fprintf(stderr, "Unknown command: %d\n", cmd);
            break;
        }
        switch (cmd) {
        case RPC_CMD_HELLO: {
            // HELLO command is handled above
            return;
        }
        case RPC_CMD_DEVICE_COUNT: {
            if (!recv_msg(sock, nullptr, 0)) {
                return;
            }
            rpc_msg_device_count_rsp response;
            response.device_count = backends.size();
            if (!send_msg(sock, &response, sizeof(response))) {
                return;
            }
            break;
        }
        case RPC_CMD_ALLOC_BUFFER: {
            rpc_msg_alloc_buffer_req request;
            if (!recv_msg(sock, &request, sizeof(request))) {
                return;
            }
            rpc_msg_alloc_buffer_rsp response;
            if (!server.alloc_buffer(request, response)) {
                return;
            }
            if (!send_msg(sock, &response, sizeof(response))) {
                return;
            }
            break;
        }
        case RPC_CMD_GET_ALLOC_SIZE: {
            rpc_msg_get_alloc_size_req request;
            if (!recv_msg(sock, &request, sizeof(request))) {
                return;
            }
            rpc_msg_get_alloc_size_rsp response;
            if (!server.get_alloc_size(request, response)) {
                return;
            }
            if (!send_msg(sock, &response, sizeof(response))) {
                return;
            }
            break;
        }
        case RPC_CMD_GET_ALIGNMENT: {
            rpc_msg_get_alignment_req request;
            if (!recv_msg(sock, &request, sizeof(request))) {
                return;
            }
            rpc_msg_get_alignment_rsp response;
            if (!server.get_alignment(request, response)) {
                return;
            }
            if (!send_msg(sock, &response, sizeof(response))) {
                return;
            }
            break;
        }
        case RPC_CMD_GET_MAX_SIZE: {
            rpc_msg_get_max_size_req request;
            if (!recv_msg(sock, &request, sizeof(request))) {
                return;
            }
            rpc_msg_get_max_size_rsp response;
            if (!server.get_max_size(request, response)) {
                return;
            }
            if (!send_msg(sock, &response, sizeof(response))) {
                return;
            }
            break;
        }
        case RPC_CMD_BUFFER_GET_BASE: {
            rpc_msg_buffer_get_base_req request;
            if (!recv_msg(sock, &request, sizeof(request))) {
                return;
            }
            rpc_msg_buffer_get_base_rsp response;
            if (!server.buffer_get_base(request, response)) {
                return;
            }
            if (!send_msg(sock, &response, sizeof(response))) {
                return;
            }
            break;
        }
        case RPC_CMD_FREE_BUFFER: {
            rpc_msg_free_buffer_req request;
            if (!recv_msg(sock, &request, sizeof(request))) {
                return;
            }
            if (!server.free_buffer(request)) {
                return;
            }
            break;
        }
        case RPC_CMD_BUFFER_CLEAR: {
            rpc_msg_buffer_clear_req request;
            if (!recv_msg(sock, &request, sizeof(request))) {
                return;
            }
            if (!server.buffer_clear(request)) {
                return;
            }
            break;
        }
        case RPC_CMD_MEMSET_TENSOR: {
            rpc_msg_memset_tensor_req request;
            if (!recv_msg(sock, &request, sizeof(request))) {
                return;
            }
            if (!server.memset_tensor(request)) {
                return;
            }
            break;
        }
        case RPC_CMD_SET_TENSOR: {
            std::vector<uint8_t> input;
            if (!recv_msg(sock, input)) {
                return;
            }
            if (!server.set_tensor(input)) {
                return;
            }
            break;
        }
        case RPC_CMD_SET_TENSOR_HASH: {
            rpc_msg_set_tensor_hash_req request;
            if (!recv_msg(sock, &request, sizeof(request))) {
                return;
            }
            rpc_msg_set_tensor_hash_rsp response;
            if (!server.set_tensor_hash(request, response)) {
                return;
            }
            if (!send_msg(sock, &response, sizeof(response))) {
                return;
            }
            break;
        }
        case RPC_CMD_INIT_TENSOR: {
            rpc_msg_init_tensor_req request;
            if (!recv_msg(sock, &request, sizeof(request))) {
                return;
            }
            if (!server.init_tensor(request)) {
                return;
            }
            break;
        }
        case RPC_CMD_GET_TENSOR: {
            rpc_msg_get_tensor_req request;
            if (!recv_msg(sock, &request, sizeof(request))) {
                return;
            }
            std::vector<uint8_t> response;
            if (!server.get_tensor(request, response)) {
                return;
            }
            if (!send_msg(sock, response.data(), response.size())) {
                return;
            }
            break;
        }
        case RPC_CMD_COPY_TENSOR: {
            rpc_msg_copy_tensor_req request;
            if (!recv_msg(sock, &request, sizeof(request))) {
                return;
            }
            rpc_msg_copy_tensor_rsp response;
            if (!server.copy_tensor(request, response)) {
                return;
            }
            if (!send_msg(sock, &response, sizeof(response))) {
                return;
            }
            break;
        }
        case RPC_CMD_GRAPH_COMPUTE: {
            std::vector<uint8_t> input;
            if (!recv_msg(sock, input)) {
                return;
            }
            if (!server.graph_compute(input)) {
                return;
            }
            break;
        }
        case RPC_CMD_GRAPH_RECOMPUTE: {
            std::vector<uint8_t> input;
            if (!recv_msg(sock, input)) {
                return;
            }
            if (!server.graph_recompute(input)) {
                return;
            }
            break;
        }
        case RPC_CMD_GET_DEVICE_MEMORY: {
            rpc_msg_get_device_memory_req request;
            if (!recv_msg(sock, &request, sizeof(request))) {
                return;
            }
            auto dev_id = request.device;
            if (dev_id >= backends.size()) {
                return;
            }
            rpc_msg_get_device_memory_rsp response;
            response.free_mem = free_mem[dev_id];
            response.total_mem = total_mem[dev_id];
            LOG_DBG("[get_device_mem] device: %u, free_mem: %" PRIu64 ", total_mem: %" PRIu64 "\n", dev_id,
                response.free_mem, response.total_mem);
            if (!send_msg(sock, &response, sizeof(response))) {
                return;
            }
            break;
        }
        default: {
            fprintf(stderr, "Unknown command: %d\n", cmd);
            return;
        }
        }
    }
    } catch (const std::exception & e) {
        fprintf(stderr, "RPC client connection failed: %s\n", e.what());
    } catch (...) {
        fprintf(stderr, "RPC client connection failed: unknown error\n");
    }
}


GGML_API GGML_CALL void ggml_backend_rpc_start_server(const char* endpoint,
    const char* cache_dir,
    size_t n_devices, ggml_backend_t * devices,
    size_t * free_mem, size_t * total_mem) {

    if (n_devices == 0 || devices == nullptr || free_mem == nullptr || total_mem == nullptr) {
        fprintf(stderr, "Invalid arguments to ggml_backend_rpc_start_server\n");
        return;
    }
    std::vector<ggml_backend_t> backends;
    std::vector<size_t> free_mem_vec(free_mem, free_mem + n_devices);
    std::vector<size_t> total_mem_vec(total_mem, total_mem + n_devices);
    printf("Starting RPC server v%d.%d.%d\n",
        RPC_PROTO_MAJOR_VERSION,
        RPC_PROTO_MINOR_VERSION,
        RPC_PROTO_PATCH_VERSION);
    printf("  endpoint       : %s\n", endpoint);
    printf("  local cache    : %s\n", cache_dir ? cache_dir : "n/a");
    printf("Using devices:\n");
    for (size_t i = 0; i < n_devices; i++) {
        auto dev = devices[i];
        backends.push_back(dev);
        const char* name = ggml_backend_name(devices[i]);
        printf("  %8s:  %10zu MiB total, %10zu MiB free\n", name, 
            total_mem_vec[i] / 1024 / 1024, free_mem_vec[i] / 1024 / 1024);
    }
    std::string host;
    int port;
    if (!parse_endpoint(endpoint, host, port)) {
        return;
    }
    if (!rpc_transport_init()) {
        fprintf(stderr, "Failed to initialize RPC transport\n");
        return;
    }
    auto server_socket = socket_t::create_server(host.c_str(), port);
    if (server_socket == nullptr) {
        fprintf(stderr, "Failed to create server socket\n");
        return;
    }
    while (true) {
        auto client_socket = server_socket->accept();
        if (client_socket == nullptr) {
            fprintf(stderr, "Failed to accept client connection\n");
            return;
        }
        printf("Accepted client connection\n");
        fflush(stdout);
        rpc_serve_client(backends, cache_dir, client_socket, free_mem_vec, total_mem_vec);
        printf("Client connection closed\n");
        fflush(stdout);
    }
    rpc_transport_shutdown();
    for (auto backend : backends) {
        ggml_backend_free(backend);
    }
}

GGML_API GGML_CALL uint32_t ggml_backend_rpc_get_device_count(const char* endpoint) {
    auto dispatcher = get_dispatcher(endpoint);
    rpc_msg_device_count_rsp response;
    dispatcher->send(RPC_CMD_DEVICE_COUNT, nullptr, 0, &response, sizeof(response));
    return response.device_count;
}
