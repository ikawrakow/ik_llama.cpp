//
// Copyright (C) 2023-2025 The llama.cpp authors
// Copyright (C) 2024-2025 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//

#include "llama-impl.h"
#if defined(__linux__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#endif
#if defined(__APPLE__)
#include <mach/mach.h>
#endif
#include "llama-vocab.h"
#include "llama-grammar.h"
#include "llama-sampling.h"
#include "llama-arch.h"
#include "llama-mmap.h"
#include "llama-model-loader.h"
#include "llama-model.h"
#ifdef GGML_NUMA_SHARD
#include "llama-numa.h"
#endif
#include "llama-build-context.h"
#include "llama-cparams.h"
#include "llama-hparams.h"
#include "llama-context.h"
#include "llama-moe-cache.h"
#include "llama-moe-cache-policy.h"
#include "llama-spec-features.h"
#include "llama-dflash.h"
#include "llama-dsv4.h"
#include "llama-quantize.h"

#include "unicode.h"

#include "ggml.h"
#ifdef GGML_NUMA_SHARD
#include "ggml-numa.h"
#endif
#include "ggml-alloc.h"
#include "ggml-cpp.h"
#include "ggml-backend.h"

#include <cmath>

void llama_set_mtp_target_context(struct llama_context * ctx, struct llama_context * target_ctx);
void llama_set_mtp_step_idx(struct llama_context * ctx, int32_t mtp_step_idx);
void llama_set_mtp_n_heads(struct llama_context * ctx, int32_t mtp_n_heads);

// TODO: fix these includes
#include "iqk/iqk_quantize.h"
#include "iqk/iqk_cpu_ops.h"

#define IK_PRINT_TIMING 0

#ifdef GGML_USE_RPC
#  include "ggml-rpc.h"
#endif

#ifdef GGML_USE_CUDA
#  include "ggml-cuda.h"
#elif defined(GGML_USE_VULKAN)
#  include "ggml-vulkan.h"
#elif defined(GGML_USE_SYCL)
#  include "ggml-sycl.h"
#elif defined(GGML_USE_CANN)
#   include "ggml-cann.h"
#endif

#ifdef GGML_USE_METAL
#  include "ggml-metal.h"
#endif

#ifdef __has_include
    #if __has_include(<unistd.h>)
        #include <unistd.h>
        #if defined(_POSIX_MAPPED_FILES)
            #include <sys/mman.h>
            #include <fcntl.h>
        #endif
        #if defined(_POSIX_MEMLOCK_RANGE)
            #include <sys/resource.h>
        #endif
    #endif
#endif

#if defined(_WIN32)
    #define WIN32_LEAN_AND_MEAN
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
    #ifndef PATH_MAX
        #define PATH_MAX MAX_PATH
    #endif
    #include <io.h>
#endif

//#if __cplusplus >= 202000L
//    #define LU8(x) (const char*)(u8##x)
//#else
//    #define LU8(x) u8##x
//#endif
#define LU8(x) (const char*)(u8##x)
#include <algorithm>
#include <cassert>
#include <cctype>
#ifdef GGML_NUMA_SHARD
#include <cerrno>
#endif
#include <cfloat>
#include <cinttypes>
#include <climits>
#include <cmath>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <functional>
#include <future>
#include <initializer_list>
#include <locale>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <set>
#include <unordered_set>
#include <sstream>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <regex>
#include <tuple>

#if defined(_MSC_VER)
#pragma warning(disable: 4244 4267) // possible loss of data
#endif

//
// helpers
//


static bool is_utf8_whitespace(uint8_t c) {
    // Basic ASCII whitespace
    if (c <= 0x7F) return isspace(c);
    // Else: Not whitespace (or you'd need a full Unicode table)
    return false;
}

static std::string trim(const std::string & str) {
    size_t start = 0;
    size_t end = str.size();
    while (start < end && is_utf8_whitespace(str[start])) start++;
    while (end > start && is_utf8_whitespace(str[end - 1])) end--;
    return str.substr(start, end - start);
}

static bool stop_internal_decode = false;

void  llama_decode_reset() {
    stop_internal_decode = false;
}

void  llama_decode_stop() {
    stop_internal_decode = true;
}

static std::vector<std::string> string_split(const std::string& str, const std::string& delimiter) {
    std::vector<std::string> parts;
    size_t start = 0;
    size_t end = str.find(delimiter);
    while (end != std::string::npos) {
        parts.push_back(str.substr(start, end - start));
        start = end + delimiter.length();
        end = str.find(delimiter, start);
    }
    parts.push_back(str.substr(start));
    return parts;
}

static bool llama_env_flag_enabled(const char * name) {
    const char * env = std::getenv(name);
    return env != nullptr && *env != '\0' &&
            std::strcmp(env, "0") != 0 &&
            std::strcmp(env, "false") != 0 &&
            std::strcmp(env, "off") != 0;
}

// extract ip and port from RPC[ip:port] for rpc and keep other device names
static std::vector<rpc_device>  extract_device_from_rpc_device(const std::vector<std::string> & devices) {
    std::vector<rpc_device> rpc_servers;
    for (auto & device : devices) {
        rpc_device rpc;
        rpc.device = 0;
        rpc.endpoint = device;
        auto value = string_split(device, "|");
        if (value.size() == 2) {
            rpc.device = std::stoi(value[1]);
            rpc.endpoint = value[0];
        }
        rpc_servers.push_back(rpc);
    }
    return rpc_servers;
}


enum llm_chat_template {
    LLM_CHAT_TEMPLATE_CHATML,
    LLM_CHAT_TEMPLATE_LLAMA_2,
    LLM_CHAT_TEMPLATE_LLAMA_2_SYS,
    LLM_CHAT_TEMPLATE_LLAMA_2_SYS_BOS,
    LLM_CHAT_TEMPLATE_LLAMA_2_SYS_STRIP,
    LLM_CHAT_TEMPLATE_MISTRAL_V1,
    LLM_CHAT_TEMPLATE_MISTRAL_V3,
    LLM_CHAT_TEMPLATE_MISTRAL_V3_TEKKEN,
    LLM_CHAT_TEMPLATE_MISTRAL_V7,
    LLM_CHAT_TEMPLATE_PHI_3,
    LLM_CHAT_TEMPLATE_PHI_4,
    LLM_CHAT_TEMPLATE_FALCON_3,
    LLM_CHAT_TEMPLATE_FALCON_E,
    LLM_CHAT_TEMPLATE_ZEPHYR,
    LLM_CHAT_TEMPLATE_MONARCH,
    LLM_CHAT_TEMPLATE_GEMMA,
    LLM_CHAT_TEMPLATE_ORION,
    LLM_CHAT_TEMPLATE_OPENCHAT,
    LLM_CHAT_TEMPLATE_VICUNA,
    LLM_CHAT_TEMPLATE_VICUNA_ORCA,
    LLM_CHAT_TEMPLATE_DEEPSEEK,
    LLM_CHAT_TEMPLATE_DEEPSEEK_2,
    LLM_CHAT_TEMPLATE_DEEPSEEK_3,
    LLM_CHAT_TEMPLATE_COMMAND_R,
    LLM_CHAT_TEMPLATE_LLAMA_3,
    LLM_CHAT_TEMPLATE_CHATGLM_3,
    LLM_CHAT_TEMPLATE_CHATGLM_4,
    LLM_CHAT_TEMPLATE_GLMEDGE,
    LLM_CHAT_TEMPLATE_MINICPM,
    LLM_CHAT_TEMPLATE_EXAONE_3,
    LLM_CHAT_TEMPLATE_RWKV_WORLD,
    LLM_CHAT_TEMPLATE_GRANITE,
    LLM_CHAT_TEMPLATE_GIGACHAT,
    LLM_CHAT_TEMPLATE_MEGREZ,
    LLM_CHAT_TEMPLATE_YANDEX,
    LLM_CHAT_TEMPLATE_LLAMA4,
    LLM_CHAT_TEMPLATE_BITNET,
    LLM_CHAT_TEMPLATE_DOTS1,
    LLM_CHAT_TEMPLATE_HUNYUAN_MOE,
    LLM_CHAT_TEMPLATE_KIMI_K2,
    LLM_CHAT_TEMPLATE_OPENAI_MOE,
    LLM_CHAT_TEMPLATE_GROK_2,
    LLM_CHAT_TEMPLATE_BAILING,
    LLM_CHAT_TEMPLATE_BAILING_THINK,
    LLM_CHAT_TEMPLATE_BAILING2,
    LLM_CHAT_TEMPLATE_SEED_OSS,
    LLM_CHAT_TEMPLATE_UNKNOWN,
};

static const std::map<std::string, llm_chat_template> LLM_CHAT_TEMPLATES = {
    { "chatml",            LLM_CHAT_TEMPLATE_CHATML            },
    { "llama2",            LLM_CHAT_TEMPLATE_LLAMA_2           },
    { "llama2-sys",        LLM_CHAT_TEMPLATE_LLAMA_2_SYS       },
    { "llama2-sys-bos",    LLM_CHAT_TEMPLATE_LLAMA_2_SYS_BOS   },
    { "llama2-sys-strip",  LLM_CHAT_TEMPLATE_LLAMA_2_SYS_STRIP },
    { "mistral-v1",        LLM_CHAT_TEMPLATE_MISTRAL_V1        },
    { "mistral-v3",        LLM_CHAT_TEMPLATE_MISTRAL_V3        },
    { "mistral-v3-tekken", LLM_CHAT_TEMPLATE_MISTRAL_V3_TEKKEN },
    { "mistral-v7",        LLM_CHAT_TEMPLATE_MISTRAL_V7        },
    { "phi3",              LLM_CHAT_TEMPLATE_PHI_3             },
    { "phi4",              LLM_CHAT_TEMPLATE_PHI_4             },
    { "falcon3",           LLM_CHAT_TEMPLATE_FALCON_3          },
    { "falcon_e",          LLM_CHAT_TEMPLATE_FALCON_E          },
    { "zephyr",            LLM_CHAT_TEMPLATE_ZEPHYR            },
    { "monarch",           LLM_CHAT_TEMPLATE_MONARCH           },
    { "gemma",             LLM_CHAT_TEMPLATE_GEMMA             },
    { "orion",             LLM_CHAT_TEMPLATE_ORION             },
    { "openchat",          LLM_CHAT_TEMPLATE_OPENCHAT          },
    { "vicuna",            LLM_CHAT_TEMPLATE_VICUNA            },
    { "vicuna-orca",       LLM_CHAT_TEMPLATE_VICUNA_ORCA       },
    { "deepseek",          LLM_CHAT_TEMPLATE_DEEPSEEK          },
    { "deepseek2",         LLM_CHAT_TEMPLATE_DEEPSEEK_2        },
    { "deepseek3",         LLM_CHAT_TEMPLATE_DEEPSEEK_3        },
    { "deepseek4",         LLM_CHAT_TEMPLATE_DEEPSEEK_3        },
    { "command-r",         LLM_CHAT_TEMPLATE_COMMAND_R         },
    { "llama3",            LLM_CHAT_TEMPLATE_LLAMA_3           },
    { "chatglm3",          LLM_CHAT_TEMPLATE_CHATGLM_3         },
    { "chatglm4",          LLM_CHAT_TEMPLATE_CHATGLM_4         },
    { "glmedge",           LLM_CHAT_TEMPLATE_GLMEDGE           },
    { "minicpm",           LLM_CHAT_TEMPLATE_MINICPM           },
    { "exaone3",           LLM_CHAT_TEMPLATE_EXAONE_3          },
    { "rwkv-world",        LLM_CHAT_TEMPLATE_RWKV_WORLD        },
    { "granite",           LLM_CHAT_TEMPLATE_GRANITE           },
    { "gigachat",          LLM_CHAT_TEMPLATE_GIGACHAT          },
    { "megrez",            LLM_CHAT_TEMPLATE_MEGREZ            },
    { "yandex",            LLM_CHAT_TEMPLATE_YANDEX            },
    { "llama4",            LLM_CHAT_TEMPLATE_LLAMA4            },
    { "hunyuan-moe",       LLM_CHAT_TEMPLATE_HUNYUAN_MOE       },
    { "kimi-k2",           LLM_CHAT_TEMPLATE_KIMI_K2           },
    { "gpt-oss",           LLM_CHAT_TEMPLATE_OPENAI_MOE        },
    { "bitnet",            LLM_CHAT_TEMPLATE_BITNET            },
    { "grok-2",            LLM_CHAT_TEMPLATE_GROK_2            },
    { "bailing",           LLM_CHAT_TEMPLATE_BAILING           },
    { "bailing-think",     LLM_CHAT_TEMPLATE_BAILING_THINK     },
    { "bailing2",          LLM_CHAT_TEMPLATE_BAILING2          },
    { "seed_oss",          LLM_CHAT_TEMPLATE_SEED_OSS          },

};

//
// gguf helpers
//

static std::string gguf_data_to_str(enum gguf_type type, const void * data, int i) {
    switch (type) {
        case GGUF_TYPE_UINT8:   return std::to_string(((const uint8_t  *)data)[i]);
        case GGUF_TYPE_INT8:    return std::to_string(((const int8_t   *)data)[i]);
        case GGUF_TYPE_UINT16:  return std::to_string(((const uint16_t *)data)[i]);
        case GGUF_TYPE_INT16:   return std::to_string(((const int16_t  *)data)[i]);
        case GGUF_TYPE_UINT32:  return std::to_string(((const uint32_t *)data)[i]);
        case GGUF_TYPE_INT32:   return std::to_string(((const int32_t  *)data)[i]);
        case GGUF_TYPE_UINT64:  return std::to_string(((const uint64_t *)data)[i]);
        case GGUF_TYPE_INT64:   return std::to_string(((const int64_t  *)data)[i]);
        case GGUF_TYPE_FLOAT32: return std::to_string(((const float    *)data)[i]);
        case GGUF_TYPE_FLOAT64: return std::to_string(((const double   *)data)[i]);
        case GGUF_TYPE_BOOL:    return ((const bool *)data)[i] ? "true" : "false";
        default:                return format("unknown type %d", type);
    }
}

std::string gguf_kv_to_str(const gguf_context * ctx_gguf, int i) {
    const enum gguf_type type = gguf_get_kv_type(ctx_gguf, i);

    switch (type) {
        case GGUF_TYPE_STRING:
            return gguf_get_val_str(ctx_gguf, i);
        case GGUF_TYPE_ARRAY:
            {
                const enum gguf_type arr_type = gguf_get_arr_type(ctx_gguf, i);
                int arr_n = gguf_get_arr_n(ctx_gguf, i);
                const void * data = gguf_get_arr_data(ctx_gguf, i);
                std::stringstream ss;
                ss << "[";
                for (int j = 0; j < arr_n; j++) {
                    if (arr_type == GGUF_TYPE_STRING) {
                        std::string val = gguf_get_arr_str(ctx_gguf, i, j);
                        // escape quotes
                        replace_all(val, "\\", "\\\\");
                        replace_all(val, "\"", "\\\"");
                        ss << '"' << val << '"';
                    } else if (arr_type == GGUF_TYPE_ARRAY) {
                        ss << "???";
                    } else {
                        ss << gguf_data_to_str(arr_type, data, j);
                    }
                    if (j < arr_n - 1) {
                        ss << ", ";
                    }
                }
                ss << "]";
                return ss.str();
            }
        default:
            return gguf_data_to_str(type, gguf_get_val_data(ctx_gguf, i), 0);
    }
}

//
// llama helpers
//

ggml_backend_buffer_type_t llama_default_buffer_type_cpu(bool host_buffer) {
    ggml_backend_buffer_type_t buft = nullptr;

#if defined(GGML_USE_CUDA)
    // host buffers should only be used when data is expected to be copied to/from the GPU
    if (host_buffer) {
        buft = ggml_backend_cuda_host_buffer_type();
    }
#elif defined(GGML_USE_SYCL)
    if (host_buffer) {
        buft = ggml_backend_sycl_host_buffer_type();
    }
#elif defined(GGML_USE_CPU_HBM)
    buft = ggml_backend_cpu_hbm_buffer_type();
#elif defined(GGML_USE_VULKAN)
    if (host_buffer) {
        buft = ggml_backend_vk_host_buffer_type();
    }
#endif

    if (buft == nullptr) {
        buft = ggml_backend_cpu_buffer_type();
    }
    return buft;

    GGML_UNUSED(host_buffer);
}

//
// globals
//

struct llama_state {
    llama_state() {
#ifdef GGML_USE_METAL
        ggml_backend_metal_log_set_callback(log_callback, log_callback_user_data);
#elif defined(GGML_USE_CUDA)
        ggml_backend_cuda_log_set_callback(log_callback, log_callback_user_data);
#elif defined(GGML_USE_CANN)
        ggml_backend_cann_log_set_callback(log_callback, log_callback_user_data);
#endif
    }

    // We save the log callback globally
    ggml_log_callback log_callback = llama_log_callback_default;
    void * log_callback_user_data = nullptr;
};

static llama_state g_state;

static const size_t kiB = 1024;
static const size_t MiB = 1024*kiB;
static const size_t GiB = 1024*MiB;

static const char * llama_expert_gating_func_name(llm_expert_gating_func_type type) {
    switch (type) {
        case LLM_EXPERT_GATING_FUNC_SOFTMAX: return "softmax";
        case LLM_EXPERT_GATING_FUNC_SIGMOID: return "sigmoid";
        case LLM_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT: return "softmax_weight";
        case LLM_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS: return "sqrtsoftplus";
        default:                             return "unknown";
    }
}

llama_model::~llama_model() {
#ifdef GGML_NUMA_SHARD
    llama_numa_free_model_copies(*this);
#endif
    for (struct ggml_context * ctx : ctxs) {
        ggml_free(ctx);
    }
    for (ggml_backend_buffer_t buf : bufs) {
#ifdef GGML_USE_CUDA
        if (ggml_backend_buffer_get_type(buf) == ggml_backend_cpu_buffer_type()) {
            ggml_backend_cuda_unregister_host_buffer(ggml_backend_buffer_get_base(buf));
        }
#endif
        ggml_backend_buffer_free(buf);
    }
    while (!lora_adapters.empty()) {
        llama_lora_adapter_free(*lora_adapters.begin());
    }
}

static size_t llama_get_device_count(const llama_model & model, int initial_count = 1) {
    size_t count = initial_count;
#if defined(GGML_USE_CUDA)
    count = ggml_backend_cuda_get_device_count();
#elif defined(GGML_USE_SYCL)
    count = ggml_backend_sycl_get_device_count();
#elif defined(GGML_USE_VULKAN)
    count = ggml_backend_vk_get_device_count();
#elif defined(GGML_USE_CANN)
    return ggml_backend_cann_get_device_count();
#elif defined(GGML_USE_METAL)
    count = 1;
#endif
#if defined(GGML_USE_RPC)
    count += model.rpc_servers.size();
#endif
    return count;
    GGML_UNUSED(model);
}

static ggml_backend_buffer_type_t llama_default_buffer_type_offload(const llama_model & model, int gpu) {
    ggml_backend_buffer_type_t buft = nullptr;

#if defined(GGML_USE_RPC)
    int dev_count = (int)llama_get_device_count(model);
    int rpc_count = (int)model.rpc_servers.size();
    if (gpu >= dev_count - rpc_count) {
        int rpc_idx = gpu - dev_count + rpc_count;
        rpc_device rpc = model.rpc_servers[rpc_idx];
        const char * endpoint = rpc.endpoint.c_str();
        return ggml_backend_rpc_buffer_type(endpoint, rpc.device);
    }
#endif
#if defined(GGML_USE_METAL)
    buft = ggml_backend_metal_buffer_type();
#elif defined(GGML_USE_CUDA)
    buft = ggml_backend_cuda_buffer_type(gpu);
#elif defined(GGML_USE_VULKAN)
    buft = ggml_backend_vk_buffer_type(gpu);
#elif defined(GGML_USE_SYCL)
    buft = ggml_backend_sycl_buffer_type(gpu);
#elif defined(GGML_USE_CANN)
    buft = ggml_backend_cann_buffer_type(gpu);
#endif

    if (buft == nullptr) {
        buft = llama_default_buffer_type_cpu(true);
    }
    return buft;
    GGML_UNUSED(model);
    GGML_UNUSED(gpu);
}

static ggml_backend_buffer_type_t llama_default_buffer_type_split(const llama_model & model, int fallback_gpu) {
    ggml_backend_buffer_type_t buft = nullptr;

#ifdef GGML_USE_CUDA
    if (ggml_backend_cuda_get_device_count() > 1) {
        buft = ggml_backend_cuda_split_buffer_type(model.splits.data());
    }
#endif

#ifdef GGML_USE_SYCL
    if (ggml_backend_sycl_get_device_count() > 1) {
        buft = ggml_backend_sycl_split_buffer_type(model.splits.data());
    }
#endif

    if (buft == nullptr) {
        buft = llama_default_buffer_type_offload(model, fallback_gpu);
    }
    return buft;

}

int llama_model::device_count() const {
    return llama_get_device_count(*this);
}

ggml_backend_buffer_type_t llama_model::default_buffer_type_offload(int device) const {
    return llama_default_buffer_type_offload(*this, device);
}

static bool llama_get_device_memory_info(const llama_model & model, int device, size_t & free, size_t & total) {
    GGML_UNUSED(model);
#if defined(GGML_USE_RPC)
    int dev_count = (int)llama_get_device_count(model);
    int rpc_count = (int)model.rpc_servers.size();
    if (device >= dev_count - rpc_count) {
        rpc_device rpc = model.rpc_servers[device - dev_count + rpc_count];
        const char * endpoint = rpc.endpoint.c_str();
        ggml_backend_rpc_get_device_memory(endpoint, rpc.device, &free, &total);
        return true;
    }
#endif
#if defined(GGML_USE_CUDA)
    ggml_backend_cuda_get_device_memory(device, &free, &total);
    return true;
#elif defined(GGML_USE_SYCL)
    ggml_backend_sycl_get_device_memory(device, &free, &total);
    return true;
#elif defined(GGML_USE_VULKAN)
    ggml_backend_vk_get_device_memory(device, &free, &total);
    return true;
#elif defined(GGML_USE_CANN)
    ggml_backend_cann_get_device_memory(device, &free, &total);
    return true;
#elif defined(GGML_USE_METAL)
    ggml_backend_metal_get_device_memory(&free, &total);
    return true;
#else
    GGML_UNUSED(device);
    GGML_UNUSED(free);
    GGML_UNUSED(total);
    return false;
#endif
}

static size_t llama_get_device_memory(const llama_model & model, int device) {
    size_t free  = 0;
    size_t total = 0;
    if (llama_get_device_memory_info(model, device, free, total)) {
        return free;
    }
    // CPU-only build: report free host RAM instead of the 1-byte placeholder.
#if defined(_WIN32)
    MEMORYSTATUSEX st = {};
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st)) {
        return (size_t) st.ullAvailPhys;
    }
#elif defined(__linux__)
    const long avphys = sysconf(_SC_AVPHYS_PAGES);
    const long pagesz = sysconf(_SC_PAGESIZE);
    if (avphys > 0 && pagesz > 0) {
        return (size_t) avphys * (size_t) pagesz;
    }
#elif defined(__APPLE__)
    vm_statistics64_data_t vmstat;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    vm_size_t page_size = 0;
    if (host_page_size(mach_host_self(), &page_size) == KERN_SUCCESS &&
            host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &vmstat, &count) == KERN_SUCCESS) {
        return (size_t) vmstat.free_count * (size_t) page_size;
    }
#endif
    return 1;
    GGML_UNUSED(model);
    GGML_UNUSED(device);
}

struct llama_context::Prev {
    int all_seq_id;
    int n_outputs;
    int n_kv;
    int n_tokens;
    int save_per_step_ssm;
    int per_step_max_allocated;
    llama_mtp_op_type mtp_op_type;
    int32_t mtp_step_idx;
    int32_t mtp_n_heads;
    int64_t swa_w_view;
    int64_t swa_win_off;
    uint64_t seq_fingerprint;
    uint64_t model_state_hash;
    ggml_cgraph * graph;
};

static inline bool llama_graph_bakes_seq_state(const llm_arch & arch) {
    return llm_arch_is_hybrid(arch) || llm_arch_is_recurrent(arch);
}

static uint64_t llama_ubatch_seq_fingerprint(const llama_batch & b, const llm_arch & arch) {
    static const bool legacy_graph_reuse = getenv("IK_LEGACY_GRAPH_REUSE") != nullptr;
    if (!llama_graph_bakes_seq_state(arch) || legacy_graph_reuse) {
        return 0ull;
    }
    uint64_t h = 1469598103934665603ull;
    auto mix = [&h](uint64_t v) { h ^= v; h *= 1099511628211ull; };
    mix((uint64_t) (uint32_t) b.n_tokens);
    for (int32_t i = 0; i < b.n_tokens; ++i) {
        const int32_t ns = b.n_seq_id ? b.n_seq_id[i] : 0;
        mix((uint64_t) (uint32_t) ns);
        if (b.seq_id && b.seq_id[i]) {
            for (int32_t j = 0; j < ns; ++j) {
                mix((uint64_t) (uint32_t) b.seq_id[i][j]);
            }
        }
        mix(b.pos && b.pos[i] == 0 ? 1ull : 0ull);
    }
    return h;
}

static inline uint64_t model_state_hash(const llama_context & lctx) {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&h](uint64_t v) { h ^= v; h *= 1099511628211ull; };
    if (lctx.model.arch == LLM_ARCH_INKLING2_LOOP || lctx.model.arch == LLM_ARCH_LFM2) {
        const auto & ckpt = lctx.kv_self.ckpt;
        mix(lctx.dflash.capture != nullptr);
        mix((uint32_t) ckpt.conv_offset);
        if (ckpt.conv_offset >= 0) {
            mix(ckpt.conv_slot);
        }
        return h;
    }
    if (lctx.model.arch == LLM_ARCH_QWEN4EXP) {
        // the multi-sequence graph is sized by the block plan
        mix(lctx.qsa_multi_active);
        for (const auto & p : lctx.qsa_multi) {
            mix((uint64_t) p.n_blocks);
            mix(p.cellwise);
        }
        return h;
    }
    if (!llm_arch_is_dsv4(lctx.model.arch)) {
        return 0ull;
    }
    auto mix_plan = [&mix] (const llama_context::dsv4_runtime::comp_plan & plan) {
        mix(plan.state_pos.size());
        mix(plan.state_persist_src_idxs.size());
        mix(plan.state_persist_dst_idxs.size());
        mix(plan.state_read_idxs.size());
        mix(plan.state_write_idxs.size());
        mix(plan.state_write_pos.size());
        mix(plan.n_kv);
    };
    mix_plan(lctx.dsv4.csa_plan);
    mix_plan(lctx.dsv4.hca_plan);
    mix_plan(lctx.dsv4.lid_plan);
    mix(lctx.dsv4.raw.write_src_idxs.size());
    mix(lctx.dsv4.raw.write_dst_idxs.size());
    mix(lctx.dsv4.raw.read_dst_idxs.size());
    mix(lctx.dsv4.raw.plain_view_ok ? 1u : 0u);
    // graphs of per-step checkpointed batches keep the per-token compressor state rows (llama_dsv4_spec_ckpt_capture_rows)
    mix(llama_dsv4_per_step_capture_active(lctx, { LLAMA_CHECKPOINT_SPEC, 0, 0 }) ? 1 : 0);
    //mix(lctx.dsv4.lid_plan.n_kv > lctx.model.hparams.indexer_top_k);
    //for (auto n_vis : lctx.dsv4.hca_plan.n_visible) mix(n_vis > 0);
    return h;
}

void llama_context::reset_scheduler() {
    ggml_backend_sched_reset(sched);
    prev.reset();
    prev_mtp.reset();
}

static void why_not_reuse_previous(const llama_batch & u_batch, const llama_context & ctx, const llama_context::Prev * the_prev,
        uint64_t seq_fingerprint, uint64_t model_state_hash) {
    if (!ctx.cparams.graph_reuse) { printf("    graph_reuse is false\n"); return; }
    if (!the_prev) { printf("    previous is null\n"); return; }
    if (!the_prev->graph) { printf("    previous graph is null\n"); return; }
    if (u_batch.embd) { printf("    ubatch.embd is not null\n"); return; }
    if (seq_fingerprint != the_prev->seq_fingerprint) { printf("    fingerprint is not the same\n"); return; }
    if (model_state_hash != the_prev->model_state_hash) { printf("    model state hash is not the same\n"); return; }
    if (u_batch.all_seq_id != the_prev->all_seq_id) { printf("    all_seq_id is not the same\n"); return; }
    auto & kv_self_used = (ctx.model.arch == LLM_ARCH_GEMMA4_MTP || ctx.model.arch == LLM_ARCH_GEMMA4_ASSISTANT) &&
        ctx.mtp_target_ctx != nullptr ? ctx.mtp_target_ctx->kv_self : ctx.kv_self;
    if (the_prev->save_per_step_ssm != kv_self_used.save_per_step_ssm ||
        the_prev->per_step_max_allocated != kv_self_used.ckpt.per_step_max_allocated) { printf("    ssm not the same\n"); return; }
    if (kv_self_used.any_compacted()) {
        const auto view = llama_swa_calc_window_view_compact(
                (int64_t) kv_self_used.live_swa() + (&kv_self_used == &ctx.kv_self ? u_batch.n_tokens : 0), kv_self_used.sink_rows,
                u_batch.n_tokens, kv_self_used.window_swa,
                llama_kv_cache::get_padding(ctx.cparams.flash_attn));
        if (view.w_view != the_prev->swa_w_view || view.win_off != the_prev->swa_win_off) {
            printf("    SWA view is not the same\n"); return;
        }
    }
    if (kv_self_used.head == 0) { printf("    kv_self.head = 0\n"); return; }
    if (kv_self_used.n != the_prev->n_kv) { printf("    kv_self.n is not the same\n"); return; }
    if (ctx.n_outputs != the_prev->n_outputs) { printf("    n_outputs is not the same\n"); return; }
    if (u_batch.n_tokens != the_prev->n_tokens) { printf("    n_tokens is not the same\n"); return; }
    if (ctx.cparams.mtp_op_type != the_prev->mtp_op_type) { printf("    mtp_op_type is not the same\n"); return; }
    if (ctx.mtp_step_idx != the_prev->mtp_step_idx) { printf("    mtp_step_idx is not the same\n"); return; }
    if (ctx.mtp_n_heads != the_prev->mtp_n_heads) { printf("    mtp_n_heads is not the same\n"); return; }
    printf("    update_cache_copies() must have failed\n");
}

bool llama_context::can_reuse_graph(const llama_batch & u_batch, uint64_t seq_fingerprint, uint64_t model_state_hash) {
    if (!cparams.graph_reuse) return false;
    // encoder graphs and mean pooling depend on the sequence layout of the batch
    if (!model.hparams.causal_attn || (cparams.embeddings && cparams.pooling_type == LLAMA_POOLING_TYPE_MEAN)) return false;
    if (qsa_pooled_stale) return false; // the rebuild needs a graph with the full pooling window
    auto the_prev = cparams.mtp_op_type == MTP_OP_NONE ? prev.get() : prev_mtp.get();
    if (!the_prev || !the_prev->graph) return false;
    if (inp_kpool_win_pools != nullptr && inp_kpool_win_pools->ne[0] != kpool_n_win) {
        return false; // that graph pools another number of k-pools than this ubatch needs
    }
    if (u_batch.embd) return false;
    if (seq_fingerprint != the_prev->seq_fingerprint) return false;
    if (model_state_hash != the_prev->model_state_hash) return false;
    auto & kv_self_used = (model.arch == LLM_ARCH_GEMMA4_MTP || model.arch == LLM_ARCH_GEMMA4_ASSISTANT) &&
                          mtp_target_ctx != nullptr ? mtp_target_ctx->kv_self : kv_self;
    if (the_prev->save_per_step_ssm != kv_self_used.save_per_step_ssm ||
        the_prev->per_step_max_allocated != kv_self_used.ckpt.per_step_max_allocated) return false;
    if (kv_self_used.any_compacted()) {
        const auto view = llama_swa_calc_window_view_compact(
                (int64_t) kv_self_used.live_swa() + (&kv_self_used == &kv_self ? u_batch.n_tokens : 0), kv_self_used.sink_rows,
                u_batch.n_tokens, kv_self_used.window_swa,
                llama_kv_cache::get_padding(cparams.flash_attn));
        if (view.w_view != the_prev->swa_w_view || view.win_off != the_prev->swa_win_off) {
            return false;
        }
    }
    bool result = u_batch.all_seq_id == the_prev->all_seq_id &&
           kv_self_used.head > 0 &&
           kv_self_used.n == the_prev->n_kv &&
           n_outputs == the_prev->n_outputs &&
           u_batch.n_tokens == the_prev->n_tokens &&
           cparams.mtp_op_type == the_prev->mtp_op_type &&
           mtp_step_idx == the_prev->mtp_step_idx &&
           mtp_n_heads == the_prev->mtp_n_heads &&
           update_cache_copies();
    if (false && !result) {
        printf("%s(%d):", __func__, cparams.mtp_op_type);
        why_not_reuse_previous(u_batch, *this, the_prev, seq_fingerprint, model_state_hash);
    }
    return result;
}

bool llama_context::update_cache_copies() {
    if (model.arch == LLM_ARCH_GEMMA4_MTP || model.arch == LLM_ARCH_GEMMA4_ASSISTANT) return true;
    if (llm_arch_is_dsv4(model.arch)) return true;
    auto patch_dsa_cache_copies = [&]() -> bool {
        // DSA indexer-key cache: patch the kr_l write offset for reused graphs. Each
        // registered cpy writes this ubatch's index keys into kr_l at the kv_head slot;
        // like the K/V copies, its baked view_offs must be re-pointed to the current
        // kv_head or reused graphs keep writing to the first ubatch's slot.
        // step = kr_l->nb[1]. No-op when DSA is off or entries are null.
        for (size_t il = 0; il < dsa_cache_copies.size(); ++il) {
            auto & c = dsa_cache_copies[il];
            if (!c.cpy) continue;
            // The registered cpy must still be rooted at this layer's kr_l cache. If
            // the graph was rebuilt with a different shape, refuse reuse and rebuild.
            if (c.cpy->op != GGML_OP_CPY ||
                il >= kv_self.kr_l.size() || kv_self.kr_l[il] == nullptr ||
                c.cpy->view_src != kv_self.kr_l[il]) {
                return false;
            }
            c.cpy->view_offs    = kv_self.head * c.step;
            c.cpy->src[1]->data = (char *) kv_self.kr_l[il]->data + c.cpy->view_offs;
            c.cpy->data         = c.cpy->src[1]->data;
        }
        return true;
    };
    if (model.arch == LLM_ARCH_OPENPANGU) {
        auto & copies = cparams.mtp_op_type == MTP_OP_NONE ? openpangu_cache_copies : openpangu_cache_copies_mtp;
        GGML_ASSERT(copies.size() == model.hparams.n_layer);
        bool any = false;
        for (size_t idx = 0; idx < copies.size(); ++idx) {
            auto & c = copies[idx];
            if (!c.cpy) {
                continue;
            }
            any = true;
            if (c.cpy->op != GGML_OP_CPY || c.cpy->view_src == nullptr || c.cpy->src[1] == nullptr) {
                return false;
            }
            const uint32_t head = kv_self.is_compacted((int) idx) ? kv_self.head_swa : kv_self.head;
            c.cpy->view_offs = head*c.step;
            c.cpy->src[1]->data = (char *)c.cpy->view_src->data + c.cpy->view_offs;
            c.cpy->data = c.cpy->src[1]->data;
        }
        if (!patch_dsa_cache_copies()) {
            return false;
        }
        return any;
    }
    const int n_layer = model.mtp && cparams.mtp_op_type != MTP_OP_NONE ?
        model.hparams.n_layer : model.hparams.n_layer - model.hparams.nextn_predict_layers; //cache_copies.size()/2;
    auto layer_has_attention_kv = [&](int il) {
        // Dory alternates attention (even physical module) and MLP (odd); MLP modules have no KV
        if (model.arch == LLM_ARCH_DORY) {
            return model.hparams.phys_layer(il) % 2 == 0;
        }
        return !model.hparams.is_recurrent(il);
    };

    if ((int)kv_self.k_l.size() < n_layer) {
        printf("%s: kv_self.k_l.size() < n_layer\n", __func__);
        return false;
    }
    if (!kv_self.v_l.empty() && (int)kv_self.v_l.size() < n_layer) {
        printf("%s: !kv_self.v_l.empty() && (int)kv_self.v_l.size() < n_layer\n", __func__);
        return false;
    }
    for (int il = 0; il < n_layer; ++il) {
        const int slot = model.hparams.kv_slot(il);
        if (!layer_has_attention_kv(il) || kv_self.k_l[slot] == nullptr) {
            continue;
        }
        const int32_t cache_head = kv_self.is_compacted(il) ? (int32_t) kv_self.head_swa : (int32_t) kv_self.head;
        auto kl = (ggml_split_tensor_t *)kv_self.k_l[slot]->extra;
        if (kl) {
            GGML_ASSERT(model.split_mode == LLAMA_SPLIT_MODE_GRAPH);
            GGML_ASSERT(model.splits.size() > 1);
            auto vl = !kv_self.v_l.empty() && kv_self.v_l[il] ? (ggml_split_tensor_t *)kv_self.v_l[il]->extra : nullptr;
            GGML_ASSERT(kl && (kv_self.v_l.empty() || !kv_self.v_l[il] || vl));
            if (vl) {
                GGML_ASSERT(kl->n_device == vl->n_device);
            }
            for (int id = 0; id < kl->n_device; ++id) {
                if (!kl->splits[id]) continue;
                size_t idx = 2*model.splits.size()*il + 2*id + 0;
                auto& c = cache_copies[idx];
                if (!c.cpy || c.cpy->op != GGML_OP_CPY || c.cpy->view_src != kl->splits[id]) {
                    return false;
                }
                c.cpy->view_offs = cache_head*c.step;
                c.cpy->src[1]->data = (char *)kl->splits[id]->data + c.cpy->view_offs;
                c.cpy->data = c.cpy->src[1]->data;
            }
            if (!vl) continue;
            for (int id = 0; id < vl->n_device; ++id) {
                if (!vl->splits[id]) continue;
                auto& c = cache_copies[2*model.splits.size()*il + 2*id + 1];
                if (!c.cpy || c.cpy->op != GGML_OP_CPY || c.cpy->view_src != vl->splits[id]) {
                    return false;
                }
                c.cpy->view_offs = cache_head*c.step;
                c.cpy->src[1]->data = (char *)vl->splits[id]->data + c.cpy->view_offs;
                c.cpy->data = c.cpy->src[1]->data;
            }
        } else {
            auto& c = cache_copies[2*il+0];
            if (!c.cpy || c.cpy->op != GGML_OP_CPY || c.cpy->view_src != kv_self.k_l[slot]) {
                printf("%s: K has no copy or is not a copy in layer %d\n", __func__, il);
                return false;
            }
            c.cpy->view_offs = cache_head*c.step;
            c.cpy->src[1]->data = (char *)kv_self.k_l[slot]->data + c.cpy->view_offs;
            c.cpy->data = c.cpy->src[1]->data;
            if (!kv_self.v_l.empty() && kv_self.v_l[slot]) {
                auto& c = cache_copies[2*il+1];
                if (!c.cpy || c.cpy->op != GGML_OP_CPY || c.cpy->view_src != kv_self.v_l[slot]) {
                    printf("%s: V has no copy or is not a copy in layer %d\n", __func__, il);
                    return false;
                }
                c.cpy->view_offs = cache_head*c.step;
                c.cpy->src[1]->data = (char *)kv_self.v_l[slot]->data + c.cpy->view_offs;
                c.cpy->data = c.cpy->src[1]->data;
            }
        }
    }
    return patch_dsa_cache_copies();
}

static std::vector<llama_context *> & llama_all_contexts() {
    static std::vector<llama_context *> contexts;
    return contexts;
}

llama_context::llama_context(const llama_model & model)
    : model(model) , sampling(llama_n_vocab(&model)) , t_start_us(model.t_start_us) , t_load_us(model.t_load_us) {
    const auto & hparams = model.hparams;
    if (model.split_mode == LLAMA_SPLIT_MODE_GRAPH && model.splits.size() > 1) {
        cache_copies.resize(2*model.splits.size()*hparams.n_layer);
    } else {
        cache_copies.resize(2*hparams.n_layer);
    }
    // DSA indexer-key cache copy. Entries stay null for non-DSA models and non-indexer layers,
    // so update_cache_copies() is a no-op when DSA is off.
    dsa_cache_copies.resize(hparams.n_layer);
    openpangu_cache_copies.resize(hparams.n_layer);
    openpangu_cache_copies_mtp.resize(hparams.n_layer);
    llama_all_contexts().push_back(this);
}

void llama_context::set_mtp_op_type(llama_mtp_op_type value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    cparams.mtp_op_type = value;
}

void llama_context::set_mtp_step_idx(int32_t value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    mtp_step_idx = std::max<int32_t>(0, value);
}

void llama_context::set_mtp_n_heads(int32_t value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    mtp_n_heads = std::max<int32_t>(0, value);
}

llama_context::~llama_context() {
    if (dflash.kv.cache_sched != nullptr) {
        ggml_backend_sched_free(dflash.kv.cache_sched);
    }
    kv_self.ckpt.release();
    for (auto & it : kv_self.ckpt_rewind_pool) {
        it->release();
    }
    kv_self.ckpt_rewind_map.clear();
    free_dflash_kv_cache_tensors();
    free_dsv4_cache_tensors();
    ggml_backend_sched_free(sched);
    moe_cache.reset();

    for (ggml_backend_t backend : backends) {
        ggml_backend_free(backend);
    }

    ggml_backend_buffer_free(buf_output);

    auto & all_contexts = llama_all_contexts();
    for (auto it = all_contexts.begin(); it != all_contexts.end(); ++it) {
        if (*it == this) {
            all_contexts.erase(it);
            break;
        }
    }
}

bool llama_context::sched_copy_moe_cache(ggml_backend_t backend, const ggml_tensor * src,
        ggml_tensor * dst, ggml_cgraph * graph, ggml_backend_sched_copy_phase phase, void * user_data) {
    auto * ctx = static_cast<llama_context *>(user_data);
    return ctx->moe_cache && ctx->moe_cache->copy(backend, src, dst, graph, phase);
}

size_t llama_context::sched_copy_moe_cache_expert_range(ggml_backend_t backend, const ggml_tensor * src,
        ggml_tensor * dst, int32_t first_expert, size_t max_experts, int64_t n_tokens, void * user_data) {
    auto * ctx = static_cast<llama_context *>(user_data);
    return ctx->moe_cache ? ctx->moe_cache->copy_expert_range(backend, src, dst, first_expert, max_experts, n_tokens) : 0;
}

static int llama_openpangu_chunked_graph_nodes(const llama_model & model, const llama_cparams & cparams, int n_tokens, int n_kv);

int llama_context::max_nodes(int n_tokens, int n_kv) const {
    int max_nodes = model.max_nodes(n_tokens);
    if (model.arch == LLM_ARCH_INKLING2_LOOP && cparams.n_seq_max > 1) {
        max_nodes += 8 * model.hparams.n_layer * (cparams.n_seq_max - 1);
    }
    max_nodes += llama_openpangu_chunked_graph_nodes(model, cparams, n_tokens, n_kv);
    if (!model.hparams.causal_attn && cparams.flash_attn) {
        // build_bert: per-sequence attention adds about 10 nodes per sequence and layer
        max_nodes += 10 * model.hparams.n_layer * std::max<int>(1, std::min<int>(n_tokens, cparams.n_seq_max));
    }
    if (model.arch == LLM_ARCH_MINIMAX_M3 && !kv_self.kr_l.empty()) {
        // build_minimaxm3 scores each MINIMAXM3_MSA_SCORE_CHUNK query rows separately, 16 nodes per chunk and layer
        max_nodes += 16*model.hparams.n_layer*((n_tokens + MINIMAXM3_MSA_SCORE_CHUNK - 1)/MINIMAXM3_MSA_SCORE_CHUNK);
    }
    if (model.arch == LLM_ARCH_DEEPSEEK41 && n_tokens > 0 && n_kv > 0) {
        const llama_hparams & hp = model.hparams;
        int64_t n_unfused = 0;
        if (hp.dsv4_candidate_source_layer >= 0 && hp.dsv4_candidate_block_size > 0 &&
                hp.dsv4_candidate_topk_blocks > 0 &&
                (uint64_t) n_kv > (uint64_t) hp.dsv4_candidate_topk_blocks*hp.dsv4_candidate_block_size) {
            ++n_unfused;
        }
        if (!cparams.fused_idx_topk) {
            int64_t n_src = 0;
            for (uint32_t il = 0; il < hp.n_layer; ++il) {
                n_src += hp.dsv41_is_index_source(il) ? 1 : 0;
            }
            n_unfused = std::max(n_unfused, n_src);
        }
        max_nodes += (int) llama_dsv4_idx_chunk_nodes(n_tokens, (int64_t) n_kv + 512,
                std::max<int64_t>(1, hp.indexer_n_head), std::max<int64_t>(1, cparams.n_seq_max), n_unfused);
    }
    if (model.is_mla_model() &&
        cparams.mla_attn > 1 &&
        n_tokens >= 128 &&
        cparams.attn_max_batch > 0 &&
        model.split_mode != LLAMA_SPLIT_MODE_GRAPH &&
        model.layers[0].wkv_b) {
        // In this case we perform the attention computation iteratively, and this adds
        // 10 nodes per layer per iteration. Although in many cases the 65536 nodes we
        // estimate by default are enough to accommodate, to be safe we add the additional
        // number of nodes required for the iterative MLA evaluation.
        int n_head = model.hparams.n_head();
        auto wkv_b = model.layers[0].wkv_b;
        auto kv_f32_size = wkv_b->ne[1] * n_kv * sizeof(float) / (1024*1024);
        if (cparams.attn_max_batch < kv_f32_size) {
            int n_max_head = 1;
            for (int niter = 2; niter < n_head; ++niter) {
                if (n_head % niter == 0 && kv_f32_size/niter <= cparams.attn_max_batch) {
                    n_max_head = n_head/niter;
                    break;
                }
            }
            GGML_ASSERT(n_head % n_max_head == 0);
            int n_iter = n_head / n_max_head;
            max_nodes += (n_iter - 1) * 10 * model.hparams.n_layer;
        }
    }
    return max_nodes;
}

//
// kv cache helpers
//

static inline bool llama_is_recurrent_layer(const llama_hparams & hparams, uint32_t il) {
    return hparams.is_recurrent(il);
}

static inline uint32_t llama_kv_v_row_embd(
        const llama_model &   model,
        const llama_hparams & hparams,
        uint32_t              il) {
    // openPangu caches the 512-d compressed latent as its (transposed) V, not per-head values
    if (model.arch == LLM_ARCH_OPENPANGU) {
        return hparams.n_lora_kv;
    }
    if (model.arch == LLM_ARCH_KIMI_K3) {
        return hparams.n_lora_kv;
    }

    // qwen3next recurrent state is stored in a dedicated V-cache tail (per sequence),
    // so per-token V rows include only attention values.
    if (llm_arch_is_hybrid(model.arch)) {
        return hparams.n_embd_v_gqa(il);
    }

    return hparams.n_embd_v_gqa(il) + hparams.n_embd_v_s();
}

// per-token K-cache row width in elements: openPangu stores [ckv 512 | roped k_pe 64]
// latents instead of per-head keys
static inline uint32_t llama_kv_k_row_embd(
        const llama_model &   model,
        const llama_hparams & hparams,
        uint32_t              il) {
    if (model.arch == LLM_ARCH_OPENPANGU) {
        return hparams.n_lora_kv + hparams.n_rot;
    }
    // hybrid arches keep the recurrent state out of the per-token K rows: the conv window has its
    // own allocation in the k-side slot (see llama_kv_cache_init), so adding n_embd_k_s() here
    // would size every attention layer's K rows as if they held the whole recurrent state
    if (llm_arch_is_hybrid(model.arch)) {
        return hparams.n_embd_k_gqa(il);
    }
    return hparams.n_embd_k_gqa(il) + hparams.n_embd_k_s();
}

static int64_t llama_div_ceil_i64(int64_t num, int64_t denom) {
    GGML_ASSERT(num >= 0);
    GGML_ASSERT(denom > 0);
    return (num + denom - 1) / denom;
}

static int llama_openpangu_chunked_graph_nodes(const llama_model & model, const llama_cparams & cparams, int n_tokens, int n_kv) {
    const llama_hparams & hparams = model.hparams;
    if (model.arch != LLM_ARCH_OPENPANGU || n_tokens <= 14 || n_kv <= 0) {
        return 0;
    }

    // Keep these fixed constants in sync with build_openpangu.cpp. This budget
    // estimator mirrors that file's chunk loops, including dense-fallback attention
    // chunks when the DSA schedule/indexer is absent, plus a small fixed margin below
    // for graph-node bookkeeping drift.
    static constexpr int64_t OPENPANGU_IDX_SCORE_CHUNK = 256;
    static constexpr int64_t OPENPANGU_ATT_SCORE_CHUNK = 256;
    static constexpr int64_t OPENPANGU_ATT_FULL_KQ_MAX_MIB = 1024;
    static constexpr int64_t OPENPANGU_CUDA_GET_ROWS_GRID_Y_MAX = 65535;
    static constexpr int64_t OPENPANGU_DSA_GATHER_MIN_RATIO = 2;

    const int64_t idx_chunk   = OPENPANGU_IDX_SCORE_CHUNK;
    const int64_t att_chunk   = OPENPANGU_ATT_SCORE_CHUNK;
    const int64_t att_cap_mib = OPENPANGU_ATT_FULL_KQ_MAX_MIB;

    const int64_t topk = cparams.dsa_top_k > 0 ? cparams.dsa_top_k : hparams.indexer_top_k;
    const bool has_dsa_indexer = topk > 0 && hparams.indexer_head_size > 0 && hparams.n_swa > 0;

    const int64_t n_layer_base = hparams.n_layer > hparams.nextn_predict_layers ?
        hparams.n_layer - hparams.nextn_predict_layers : hparams.n_layer;
    const int64_t n_heads = hparams.n_head(0);
    const int64_t n_sinks = hparams.param_sink_number;
    const int64_t pad = llama_kv_cache::get_padding(cparams.flash_attn);
    const int64_t idx_chunks = idx_chunk > 0 && n_tokens > idx_chunk ? llama_div_ceil_i64(n_tokens, idx_chunk) : 0;

    int64_t extra_nodes = 0;
    for (int64_t il = 0; il < n_layer_base; ++il) {
        const bool is_swa_layer = hparams.n_swa > 0 && hparams.swa_layers[il];
        const bool is_dsa_layer = has_dsa_indexer && !hparams.swa_layers[il];
        const int64_t n_kv_eff = !is_swa_layer ? n_kv :
            llama_swa_calc_window_view(n_kv, n_tokens, hparams.n_swa, pad).w_view;
        const double full_kq_bytes =
            (double) (n_kv_eff + n_sinks) * (double) n_heads * (double) n_tokens * (double) sizeof(float);
        const bool att_chunks =
            att_chunk > 0 && att_cap_mib > 0 && n_tokens > att_chunk &&
            full_kq_bytes > (double) att_cap_mib * 1024.0 * 1024.0;

        if (!is_dsa_layer) {
            // SWA and dense-fallback layers only use the outer attention chunk loop when
            // the full score tensor would exceed the cap; there is no top-k gather subchunk loop.
            if (att_chunks) {
                extra_nodes += llama_div_ceil_i64(n_tokens, att_chunk) * 32;
            }
            continue;
        }

        // DSA layers build one top-k indexer chain per token chunk. In the deep prefill
        // path, attention then adds an outer attention chunk loop plus a CUDA-grid-safe
        // get_rows subchunk loop where topk * subchunk_tokens <= 65535.
        extra_nodes += idx_chunks * 24;
        if (att_chunks) {
            const bool can_prefill_gather =
                hparams.f_max_alibi_bias == 0.0f &&
                topk <= OPENPANGU_CUDA_GET_ROWS_GRID_Y_MAX;
            const int64_t gather_tokens = can_prefill_gather ?
                std::max<int64_t>(1, OPENPANGU_CUDA_GET_ROWS_GRID_Y_MAX / topk) : 1;

            for (int64_t c0 = 0; c0 < n_tokens; c0 += att_chunk) {
                const int64_t tc = std::min<int64_t>(att_chunk, n_tokens - c0);
                const bool prefill_gather =
                    can_prefill_gather &&
                    n_kv >= n_tokens &&
                    n_kv - n_tokens + c0 >= OPENPANGU_DSA_GATHER_MIN_RATIO*topk + pad;
                if (prefill_gather) {
                    extra_nodes += 32 + llama_div_ceil_i64(tc, gather_tokens) * 32;
                } else {
                    extra_nodes += 48;
                }
            }
        }
    }

    if (extra_nodes > 0) {
        extra_nodes += 64 + extra_nodes / 20;
    }

    return extra_nodes > (int64_t) INT_MAX ? INT_MAX : (int) extra_nodes;
}

static inline bool llama_openpangu_latent_k_cache_type_supported(ggml_type type) {
    return type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_Q8_0;
}

static inline bool llama_openpangu_latent_v_cache_type_supported(ggml_type type) {
    return type == GGML_TYPE_F32 || type == GGML_TYPE_F16;
}

static std::string llama_openpangu_latent_cache_type_error(ggml_type type_k, ggml_type type_v) {
    return format("OpenPangu latent K cache supports only f32, f16, and q8_0; latent V cache supports only f32 and f16 (requested %s/%s); use -ctk q8_0 -ctv f16",
            ggml_type_name(type_k), ggml_type_name(type_v));
}

static bool llama_openpangu_validate_latent_cache_types(
        ggml_type     type_k,
        ggml_type     type_v,
        std::string * error_msg) {
    if (!llama_openpangu_latent_k_cache_type_supported(type_k) ||
        !llama_openpangu_latent_v_cache_type_supported(type_v)) {
        if (error_msg) {
            *error_msg = llama_openpangu_latent_cache_type_error(type_k, type_v);
        }
        return false;
    }

    return true;
}

static inline bool llama_openpangu_indexer_cache_type_supported(ggml_type type) {
    return type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16 || type == GGML_TYPE_Q8_0;
}

static std::string llama_openpangu_indexer_cache_type_error(ggml_type type) {
    return format("OpenPangu indexer K cache supports only f32, f16, bf16, and q8_0 (requested %s); use -ictk q8_0",
            ggml_type_name(type));
}

static bool llama_openpangu_validate_indexer_cache_type(
        ggml_type     idx_type_k,
        std::string * error_msg) {
    if (!llama_openpangu_indexer_cache_type_supported(idx_type_k)) {
        if (error_msg) {
            *error_msg = llama_openpangu_indexer_cache_type_error(idx_type_k);
        }
        return false;
    }

    return true;
}

static inline uint32_t llama_qwen3next_state_slots(const llama_cparams & cparams, uint32_t kv_size) {
    return std::min<uint32_t>(std::max<uint32_t>(1, cparams.n_seq_max), kv_size);
}

static inline uint32_t llama_kv_qnext_state_slots(const llama_kv_cache & cache) {
    uint32_t n_slots = 0;

    for (const ggml_tensor * t : cache.s_l) {
        if (t == nullptr) {
            continue;
        }

        const uint32_t layer_slots = (uint32_t) t->ne[1];
        if (n_slots == 0) {
            n_slots = layer_slots;
        } else {
            GGML_ASSERT(n_slots == layer_slots);
        }
    }

    return n_slots;
}

static inline bool llama_kv_has_qnext_state_storage(const llama_kv_cache & cache) {
    if (cache.s_l_position_strict) {
        return false;
    }
    return llama_kv_qnext_state_slots(cache) > 0;
}

static inline bool llama_kv_has_openpangu_partial_state(
        const llama_kv_cache & cache,
                       llm_arch arch,
          llama_state_seq_flags flags) {
    return arch == LLM_ARCH_OPENPANGU &&
           (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != 0 &&
           cache.s_l_position_strict &&
           llama_kv_qnext_state_slots(cache) > 0;
}

static llama_pos llama_kv_openpangu_state_pos(const llama_kv_cache & cache, llama_seq_id seq_id) {
    // -1 rather than seq_pos_max's 0, so an empty sequence cannot match a checkpoint saved at position 0
    llama_pos result = -1;
    for (uint32_t i = 0; i < cache.size; ++i) {
        if (cache.cells[i].has_seq_id(seq_id)) {
            result = std::max(result, cache.cells[i].pos);
        }
    }
    return result;
}

static constexpr uint32_t LLAMA_OPENPANGU_PARTIAL_LAYOUT_MAGIC = 0x50414732u; // "PAG2"
static constexpr uint32_t LLAMA_OPENPANGU_PARTIAL_STATE_MAGIC  = 0x50414731u; // "PAG1"
static constexpr uint32_t LLAMA_SWA_COMPACT_LAYOUT_MAGIC       = 0x53574143u; // "SWAC"
static constexpr uint32_t LLAMA_STATE_PLE_MAGIC         = 0x504C4531u; // "PLE1"
static constexpr uint32_t LLAMA_STATE_PLE_VERSION       = 1u;

static inline bool llama_kv_qnext_seq_id_in_range(const llama_kv_cache & cache, llama_seq_id seq_id) {
    const uint32_t n_slots = llama_kv_qnext_state_slots(cache);
    return n_slots > 0 && seq_id >= 0 && (uint32_t) seq_id < n_slots;
}

static bool llama_mtp_tail_uses_layer_cache(const llama_model & model) {
    return model.hparams.nextn_predict_layers > 0 &&
        (model.arch == LLM_ARCH_GLM_DSA ||
         model.arch == LLM_ARCH_GLM5NEXT ||
         model.arch == LLM_ARCH_NEMOCHONK ||
         model.arch == LLM_ARCH_QWEN35MOE ||
         model.arch == LLM_ARCH_QWEN4EXP ||
         model.arch == LLM_ARCH_STEP35);
}

// GLM5NEXT pooled-key cache: kp_l row b no longer holds a valid key
static void llama_glm5next_kpool_forget(llama_kv_cache & kv, int64_t r, int32_t b) {
    int32_t * rec = kv.kp_cells.data() + (int64_t) b * r;
    for (int64_t j = 0; j < r; ++j) {
        if (rec[j] >= 0 && kv.kp_row_of[rec[j]] == b) {
            kv.kp_row_of[rec[j]] = -1;
        }
        rec[j] = -1;
    }
}

// kp_l row b now holds the key pooled from these r cells
static void llama_glm5next_kpool_record(llama_kv_cache & kv, int64_t r, int32_t b, const int32_t * cells) {
    llama_glm5next_kpool_forget(kv, r, b);
    int32_t * rec = kv.kp_cells.data() + (int64_t) b * r;
    for (int64_t j = 0; j < r; ++j) {
        // a cell backs one row at most
        if (kv.kp_row_of[cells[j]] >= 0 && kv.kp_row_of[cells[j]] != b) {
            llama_glm5next_kpool_forget(kv, r, kv.kp_row_of[cells[j]]);
        }
        kv.kp_row_of[cells[j]] = b;
        rec[j] = cells[j];
    }
}

static void llama_glm5next_kpool_forget_all(llama_kv_cache & kv) {
    std::fill(kv.kp_cells.begin(),  kv.kp_cells.end(),  -1);
    std::fill(kv.kp_row_of.begin(), kv.kp_row_of.end(), -1);
}

static bool llama_kv_cache_init(
             struct llama_kv_cache & cache,
               const llama_context * ctx,
                         ggml_type   type_k,
                         ggml_type   type_v,
                         ggml_type   idx_type_k,
                          uint32_t   kv_size,
                              bool   offload,
                          ggml_type  type_k_first,
                          ggml_type  type_k_last,
                          ggml_type  type_v_first,
                          ggml_type  type_v_last,
                          int32_t    n_k_first,
                          int32_t    n_k_last,
                          int32_t    n_v_first,
                          int32_t    n_v_last) {
    const llama_model & model = ctx->model;
    const llama_cparams & cparams = ctx->cparams;

    const struct llama_hparams & hparams = model.hparams;

    const int64_t  n_layer = model.mtp ? hparams.n_layer
                                       : hparams.n_layer - hparams.nextn_predict_layers;

    cache.has_shift = false;

    // TODO: find a nicer way to add other recurrent model architectures
    cache.recurrent = llm_arch_is_recurrent(model.arch);
    cache.hybrid = llm_arch_is_hybrid(model.arch);
    // qwen3next uses hybrid recurrent+attention cache semantics. Keep V rows in
    // standard layout to match the mainline hybrid path when flash attention is off.
    cache.v_trans   = !cache.recurrent && !cparams.flash_attn && !llm_arch_is_hybrid(model.arch);

    cache.head = 0;
    cache.size = kv_size;
    cache.used = 0;

    cache.row_count.clear();
    if (cparams.swa_compress && !model.supports_swa_compress()) {
        if (!llama_model_is_gemma4_mtp_assistant(&model)) {
            LLAMA_LOG_WARN("%s: --swa-compress is not implemented for this model; ignoring\n", __func__);
        }
    } else if (cparams.swa_compress && cparams.n_seq_max > 1) {
        LLAMA_LOG_WARN("%s: --swa-compress is single-sequence only; disabling compaction for n_seq_max = %u\n",
                __func__, cparams.n_seq_max);
    } else if (cparams.swa_compress) {
        std::vector<uint32_t> plan((size_t) hparams.n_layer, kv_size);
        bool any = false;
        for (int il = 0; il < (int) hparams.n_layer; ++il) {
            plan[il] = llama_kv_layer_rows(hparams, il, kv_size, true, cparams.n_ubatch,
                                           llama_kv_cache::get_padding(cparams.flash_attn));
            any = any || plan[il] < kv_size;
        }
        if (any) {
            cache.row_count = std::move(plan);
            uint32_t rows_compacted = 0;
            for (int il = 0; il < (int) hparams.n_layer; ++il) {
                if (cache.row_count[il] >= kv_size) {
                    continue;
                }
                GGML_ASSERT((rows_compacted == 0 || rows_compacted == cache.row_count[il]) &&
                        "compacted sliding-window layers must share one row count");
                rows_compacted = cache.row_count[il];
            }
            cache.size_swa     = rows_compacted;
            cache.sink_rows    = hparams.param_sink_number;
            cache.window_swa   = hparams.n_swa;
            cache.head_swa     = cache.sink_rows;
            cache.pos_base_swa = 0;
        } else {
            if (model.supports_dflash_swa_compress()) {
                LLAMA_LOG_INFO("%s: --swa-compress uses the DFlash custom cache, ordinary KV bookkeeping has no compactable layers\n", __func__);
            } else {
                LLAMA_LOG_WARN("%s: --swa-compress had no effect: no compactable sliding-window layers\n", __func__);
            }
        }
    }

    cache.type_k  = type_k;
    cache.type_v  = type_v;

    cache.cells.clear();
    cache.cells.resize(kv_size);

    if (cache.recurrent || llm_arch_is_hybrid(model.arch)) {
        // init state copy sources
        for (uint32_t i = 0; i < cache.size; ++i) {
            cache.cells[i].src = i;
        }
    }

    const bool is_dsv4_k_only = llm_arch_is_dsv4(model.arch);
    bool is_mla_attn = model.is_mla_model();

    bool split_cache   = false;
    bool replicate_mla = false;
    if (model.split_mode == LLAMA_SPLIT_MODE_GRAPH && !is_mla_attn && offload && !is_dsv4_k_only) {
        cache.split_k_l.reserve(n_layer);
        cache.split_v_l.reserve(n_layer);
        if (llama_model_has_recurrent(&model)) {
            cache.split_s_l.reserve(n_layer);
        }
        split_cache = true;
    }
    if (model.split_mode == LLAMA_SPLIT_MODE_GRAPH && is_mla_attn && offload) {
        cache.replicated_k_l.reserve(n_layer);
        if (llama_model_has_recurrent(&model)) {
            cache.split_s_l.reserve(n_layer);
        }
        replicate_mla = true;
    }

    if (cache.any_compacted() && ((split_cache && model.arch != LLM_ARCH_GEMMA4) || replicate_mla)) {
        LLAMA_LOG_ERROR("%s: --swa-compress is not supported with a replicated KV cache "
                        "(split mode graph/attn); run without --swa-compress or with a single device\n", __func__);
        return false;
    }

    // count used buffer types
    std::map<ggml_backend_buffer_type_t, int> buft_layer_count;
    if (offload) {
        const bool is_mtp = llama_mtp_tail_uses_layer_cache(model);
        const int64_t n_mtp_first = hparams.n_layer - hparams.nextn_predict_layers;
        for (int64_t i = 0; i < n_layer; ++i) {
            const bool is_mtp_tail = is_mtp && i >= n_mtp_first;
            if ((split_cache || replicate_mla) && !is_mtp_tail) {
                buft_layer_count[model.buft_layer[i].buft_matrix]++;
                if (model.buft_layer[i].buft != model.buft_layer[i].buft_matrix) {
                    buft_layer_count[model.buft_layer[i].buft]++;
                }
            } else {
                buft_layer_count[model.buft_layer[i].buft]++;
            }
        }
    } else {
        buft_layer_count[llama_default_buffer_type_cpu(true)] = n_layer;
    }

    // create a context for each buffer type
    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
    for (auto & it : buft_layer_count) {
        int n_layers = it.second;
        size_t ctx_mem_size = 8u*n_layers*ggml_tensor_overhead();
        if (split_cache || replicate_mla) ctx_mem_size += 4*model.splits.size()*n_layers*ggml_tensor_overhead();
        struct ggml_init_params params = {
            /*.mem_size   =*/ ctx_mem_size,
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
        };
        ggml_context * ctx = ggml_init(params);
        if (!ctx) {
            LLAMA_LOG_ERROR("%s: failed to allocate context for kv cache\n", __func__);
            return false;
        }
        ctx_map[it.first] = ctx;
        cache.ctxs.push_back(ctx);
    }

    if (is_mla_attn) {
        int n_have_wkv_b = 0;
        for (auto& l : model.layers) {
            if (l.wkv_b || l.wk_b_pp) {
                ++n_have_wkv_b;
            }
        }
        bool have_wkv_b = n_have_wkv_b > 0;
        if (!have_wkv_b) {
            if (cparams.mla_attn != 1) {
                LLAMA_LOG_WARN("=========================================================\n");
                LLAMA_LOG_WARN("%s: missing wkv_b tensor(s)\n", __func__);
                LLAMA_LOG_WARN("%s: changing MLA from %d to 1\n", __func__, cparams.mla_attn);
                if (cparams.mla_attn > 1) {
                    LLAMA_LOG_WARN("%s: ** Prompt processing performance will be crippled **\n", __func__);
                }
                LLAMA_LOG_WARN("=========================================================\n");
                // Sorry for the hack.
                auto& non_cparams = const_cast<llama_cparams&>(cparams);
                non_cparams.mla_attn = 1;
            }
        }
    }

    bool needs_v_cache = true;
    cache.k_l.reserve(n_layer);
    if (is_mla_attn && cparams.mla_attn) {
        needs_v_cache = cparams.mla_attn == 1 && !cparams.flash_attn;
    }
    if (needs_v_cache && !is_dsv4_k_only) cache.v_l.reserve(n_layer);
    cache.s_l.resize(n_layer, nullptr);

    // DSA indexer-key cache: one [indexer_head_size, kv_size] tensor per indexer layer.
    // Allocated below only when the model carries persistent DSA indexer tensors.
    // GLM-5.3-Flash (glm5next) uses the same DSA lightning k-pool indexer as GLM-5.2
    const bool has_glm_dsa_indexer =
            (model.arch == LLM_ARCH_GLM_DSA || model.arch == LLM_ARCH_GLM5NEXT) && hparams.indexer_head_size > 0;
    const bool has_openpangu_dsa_indexer =
        model.arch == LLM_ARCH_OPENPANGU && hparams.indexer_head_size > 0 && hparams.n_swa > 0;
    // qwen4exp scores whole blocks of compress_ratio tokens, so its cached indexer keys are raw:
    // pooling precedes the norm and the rotation that the other two arches fold in before caching.
    const bool has_qwen4exp_indexer =
        model.arch == LLM_ARCH_QWEN4EXP && hparams.indexer_head_size > 0;
    const bool has_minimax_m3_indexer =
        model.arch == LLM_ARCH_MINIMAX_M3 && cparams.dsa && hparams.indexer_block_size > 0;
    const bool has_nemochonk_indexer = model.arch == LLM_ARCH_NEMOCHONK && hparams.indexer_head_size > 0;
    if (has_glm_dsa_indexer || has_openpangu_dsa_indexer || has_qwen4exp_indexer || has_minimax_m3_indexer || has_nemochonk_indexer) {
        cache.kr_l.resize(n_layer, nullptr);
    }
    // GLM5NEXT keeps the pooled k-pool keys in kp_l, so that the graph pools only the pools that changed.
    // LLAMA_GLM5NEXT_KPOOL_CACHE=0 keeps the former graph, which pools every pool on each evaluation.
    static const bool glm5next_kpool_cache = []{ const char * e = getenv("LLAMA_GLM5NEXT_KPOOL_CACHE"); return !e || atoi(e) != 0; }();
    const bool has_glm5next_kpool_cache = glm5next_kpool_cache &&
        model.arch == LLM_ARCH_GLM5NEXT && hparams.indexer_head_size > 0 && hparams.indexer_block_size > 1 && cparams.dsa;
    if (has_qwen4exp_indexer || has_glm5next_kpool_cache) {
        cache.kp_l.resize(n_layer, nullptr);
    }
    cache.kp_cells.clear();
    cache.kp_row_of.clear();

    std::vector<size_t> mem_split(model.splits.size(), 0);

    if ((model.arch == LLM_ARCH_NEMOTRON_H || model.arch == LLM_ARCH_NEMOTRON_H_MOE) && cparams.n_seq_max > 1) {
        LLAMA_LOG_ERROR("%s: %s keeps one recurrent state per context, so it supports a single sequence "
                "(n_seq_max = %u). Use one context per sequence.\n",
                __func__, llama_model_arch_string(&model), cparams.n_seq_max);
        return false;
    }
    const uint32_t qnext_state_slots = llama_qwen3next_state_slots(cparams, kv_size);
    if (llm_arch_is_hybrid(model.arch) && qnext_state_slots < std::max<uint32_t>(1, cparams.n_seq_max)) {
        LLAMA_LOG_WARN("%s: reducing qwen3next state slots from %u to %u to fit KV cache size\n",
                __func__, std::max<uint32_t>(1, cparams.n_seq_max), qnext_state_slots);
    }

    int n_mla = 0;
    int n_kv_active_layers = 0;
    const int n_mtp_first_layer = hparams.n_layer - hparams.nextn_predict_layers;
    for (int i = 0; i < (int) n_layer; i++) {
        if ((model.arch == LLM_ARCH_DORY && i%2 != 0) ||
            (model.arch == LLM_ARCH_DORY2 && !hparams.is_recurrent(i) && (hparams.n_head_kv(i) == 0 || hparams.kv_slot(i) != (uint32_t) i))) {
            cache.k_l.push_back(nullptr);
            cache.v_l.push_back(nullptr);
            continue;
        }
        // For MTP-only context, skip KV allocation for non-MTP layers
        if (cparams.mtp_op_type != MTP_OP_NONE && i < n_mtp_first_layer) {
            cache.k_l.push_back(nullptr);
            if (!is_dsv4_k_only && model.arch != LLM_ARCH_OPENPANGU &&
                    (!is_mla_attn || !cparams.mla_attn || (cparams.mla_attn == 1 && !cparams.flash_attn))) {
                cache.v_l.push_back(nullptr);
            }
            continue;
        }
        n_kv_active_layers++;
        const bool qnext_recurrent = llama_is_recurrent_layer(hparams, i);
        const uint32_t n_embd_v_row = llama_kv_v_row_embd(model, hparams, i);
        const uint32_t n_head_kv    = hparams.n_head_kv(i);
        const uint32_t n_embd_head_k= hparams.n_embd_head_k(i);

        const bool is_mtp_tail_layer = llama_mtp_tail_uses_layer_cache(model) && i >= n_mtp_first_layer;
        //struct ggml_context * ctx = split_cache && !qnext_recurrent ? ctx_map.at(model.buft_layer[i].buft_matrix) : offload ? ctx_map.at(model.buft_layer[i].buft) : cache.ctxs.front();
        struct ggml_context * ctx = ((split_cache || replicate_mla) && !is_mtp_tail_layer) ? ctx_map.at(model.buft_layer[i].buft_matrix) : offload ? ctx_map.at(model.buft_layer[i].buft) : cache.ctxs.front();
        ggml_tensor * k = nullptr;
        ggml_tensor * v = nullptr;
        ggml_tensor * s = nullptr;
        // standard Mamba-2 layout: a rolling conv state exists (LFM2/LFM2MOE are recurrent
        // too, but their state is the shortconv tail, so they fall through below)
        if (qnext_recurrent && !hparams.use_qnext_state_layout && hparams.n_embd_k_s() > 0) {
            // standard Mamba-2 layout (Nemotron-H and friends): the rolling conv state
            // lives in the k-side slot, the recurrent SSM state in the s slot
            const uint32_t embd_r = hparams.n_embd_k_s();
            const uint32_t embd_s = hparams.n_embd_v_s();
            GGML_ASSERT(embd_r > 0 && embd_s > 0);

            ggml_tensor * kc = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, embd_r, qnext_state_slots);
            ggml_format_name(kc, "cache_k_l%d", i);
            cache.k_l.push_back(kc);
            cache.conv_state_position_strict = true;
            cache.conv_state_width = embd_r;

            s = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, embd_s, qnext_state_slots);
            ggml_format_name(s, "cache_s_l%d", i);
            cache.s_l[i] = s;

            if (needs_v_cache && !is_dsv4_k_only && model.arch != LLM_ARCH_OPENPANGU) {
                cache.v_l.push_back(nullptr);
            }
            LLAMA_LOG_DEBUG("=== Created recurrent cache (conv) %s [%ld x %ld], (ssm) %s [%ld x %ld]\n",
                    kc->name, kc->ne[0], kc->ne[1], s->name, s->ne[0], s->ne[1]);
            continue;
        }
        if (qnext_recurrent) {
            // a PLE layer keeps its convolution history in the tail of the same row, so the
            // delta-net slice it opens with keeps the offsets every other layer uses
            s = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,
                    hparams.n_embd_v_s() + hparams.n_embd_ple_conv(i), qnext_state_slots);
            auto s_name = std::string{"cache_s_l"} + std::to_string(i);
            ggml_set_name(s, s_name.c_str());
            cache.s_l[i] = s;
            cache.k_l.push_back(nullptr);
            if (needs_v_cache && !is_dsv4_k_only && model.arch != LLM_ARCH_OPENPANGU) {
                cache.v_l.push_back(nullptr);
            }
            LLAMA_LOG_DEBUG("=== Created recurrent cache %s as %ld x %ld x %ld x %ld\n", s->name, s->ne[0], s->ne[1], s->ne[2], s->ne[3]);
            if ((split_cache || replicate_mla) && model.arch != LLM_ARCH_LFM2 && model.arch != LLM_ARCH_LFM2MOE && model.arch != LLM_ARCH_LFM3 &&
                    model.layers[i].ssm_out != nullptr && model.layers[i].ssm_out->extra) {
                auto split_ssm_out = (const ggml_split_tensor_t *)model.layers[i].ssm_out->extra;
                GGML_ASSERT(split_ssm_out);
                int num_v_heads = hparams.ssm_dt_rank;
                int head_v_dim  = hparams.ssm_d_inner / num_v_heads;
                int n_device = split_ssm_out->n_device;
                auto & split_s_l = cache.split_s_l.emplace_back();
                split_s_l.tensor_splits.resize(n_device, nullptr);
                for (int is = 0; is < n_device; ++is) {
                    auto split = split_ssm_out->splits[is];
                    if (!split) continue;
                    GGML_ASSERT(split->ne[0] % head_v_dim == 0);
                    int nv = split->ne[0] / head_v_dim;
                    auto size = hparams.n_embd_v_s_id(nv);
                    split_s_l.tensor_splits[is] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, size, qnext_state_slots);
                    auto split_name = s_name + '.' + std::to_string(is);
                    ggml_set_name(split_s_l.tensor_splits[is], split_name.c_str());
                    mem_split[is] += ggml_nbytes(split_s_l.tensor_splits[is]);
                }
                split_s_l.ggml.n_device  = n_device;
                split_s_l.ggml.split_dim = 0;
                split_s_l.ggml.splits    = split_s_l.tensor_splits.data();
                cache.s_l[i]->extra = (void *)&split_s_l.ggml;
            }
            continue;
        }
        if (is_mla_attn && cparams.mla_attn) {
            // DeepSeek MLA
            const uint32_t n_embd_head_qk_rope = hparams.n_rot;
            const uint32_t kv_lora_rank = hparams.n_lora_kv;
            //LLAMA_LOG_INFO("%s: layer %d: n_embd_head_qk_rope = %d, kv_lora_rank = %d\n", __func__, i, n_embd_head_qk_rope, kv_lora_rank);
            ggml_type primary_kv_type = cparams.flash_attn ? cache.type_k
                                       : (cparams.mla_attn == 1 ? cache.type_k : cache.type_v);
            ggml_tensor * kv = ggml_new_tensor_2d(ctx, primary_kv_type, kv_lora_rank + n_embd_head_qk_rope, kv_size);
            ggml_format_name(kv, "cache_k_l%d", i);
            cache.k_l.push_back(kv);
            // DSA lightning-indexer key cache (MQA, single head). Store the Hadamard-rotated
            // indexer keys in F16 so a decoded token can score against ALL past keys.
            // GLM5NEXT's k-pool indexer packs [key; gate] per token (gate depends on the hidden
            // state and cannot be recomputed from the cache), so its row is 2*indexer_head_size.
            if (has_glm_dsa_indexer && model.layers[i].indexer_attn_k && hparams.indexer_is_full[i] &&
                    (!is_mtp_tail_layer || (model.arch == LLM_ARCH_GLM5NEXT && cparams.dsa))) {
                const uint32_t idx_row = (model.arch == LLM_ARCH_GLM5NEXT)
                    ? 2 * hparams.indexer_head_size : hparams.indexer_head_size;
                ggml_tensor * kr = ggml_new_tensor_2d(ctx, idx_type_k, idx_row, kv_size);
                ggml_format_name(kr, "cache_kr_l%d", i);
                cache.kr_l[i] = kr;
                // the NextN layer is evaluated by the MTP context only
                if (has_glm5next_kpool_cache && (!is_mtp_tail_layer || cparams.mtp_op_type != MTP_OP_NONE)) {
                    // F32 whatever the indexer cache type: a cached key must be the value the graph would pool again
                    ggml_tensor * kp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hparams.indexer_head_size,
                            kv_size/hparams.indexer_block_size);
                    ggml_format_name(kp, "cache_kp_l%d", i);
                    cache.kp_l[i] = kp;
                }
            }
            if (!cparams.flash_attn && cparams.mla_attn == 1) {
                ggml_tensor * kvt = ggml_new_tensor_1d(ctx, cache.type_v, kv_lora_rank*kv_size);
                ggml_format_name(kvt, "cache_v_l%d", i);
                cache.v_l.push_back(kvt);
            }
            // Per-device replicas of the compressed latent KV cache (n_device from wo's split).
            if (replicate_mla && !is_mtp_tail_layer && model.layers[i].wo && model.layers[i].wo->extra) {
                auto wo = model.layers[i].wo;
                auto extra_wo = (const ggml_split_tensor_t *)wo->extra;
                int n_device = extra_wo->n_device;
                auto & repl_k_l = cache.replicated_k_l.emplace_back();
                repl_k_l.tensor_splits.resize(n_device, nullptr);
                for (int is = 0; is < n_device; ++is) {
                    if (!extra_wo->splits[is]) continue;
                    ggml_tensor * rkv = ggml_new_tensor_2d(ctx, primary_kv_type,
                            kv_lora_rank + n_embd_head_qk_rope, kv_size);
                    auto split_name = std::string("cache_k_l") + std::to_string(i) + '.' + std::to_string(is);
                    ggml_set_name(rkv, split_name.c_str());
                    repl_k_l.tensor_splits[is] = rkv;
                    mem_split[is] += ggml_nbytes(rkv);
                }
                repl_k_l.ggml.n_device  = n_device;
                repl_k_l.ggml.split_dim = -1;
                repl_k_l.ggml.splits    = repl_k_l.tensor_splits.data();
                kv->extra = (void *)&repl_k_l.ggml;
            }
            n_mla++;
        }
        else {
            // Qwen 3 MTP layer always need KV cache in the MTP context
            const bool is_mtp_layer = (cparams.mtp_op_type != MTP_OP_NONE && i >= (int)n_mtp_first_layer);
            // Nemotron-H: only the attention layers have KV heads — plain FFN layers
            // must not get a (zero-width) standard cache
            const bool nemotron   = model.arch == LLM_ARCH_NEMOTRON_H || model.arch == LLM_ARCH_NEMOTRON_H_MOE;
            const bool layer_has_kv = hparams.has_kv(i) && (!nemotron || hparams.n_head_kv(i) != 0);
            if (!layer_has_kv && !is_mtp_layer) {
                cache.k_l.push_back(nullptr);
                if (!is_dsv4_k_only) {
                    cache.v_l.push_back(nullptr);
                }
                continue;
            }
            bool split_cache_i = split_cache;
            auto K = model.layers[i].wk;
            auto V = model.layers[i].wv;
            if (!V && model.arch == LLM_ARCH_GEMMA4) {
                V = K;
            }
            if (split_cache && (!K || !V || !K->extra || !V->extra)) {
                ctx = offload ? ctx_map.at(model.buft_layer[i].buft) : cache.ctxs.front();
                split_cache_i = false;
            }
            int n_embd_head_v = hparams.n_embd_head_v(i);
            auto this_type_k = type_k;
            if (model.arch != LLM_ARCH_OPENPANGU && type_k_first != type_k && n_k_first > 0 && i < n_k_first) {
                this_type_k = type_k_first;
            }
            if (model.arch != LLM_ARCH_OPENPANGU && type_k_last != type_k && n_k_last > 0 && i >= n_layer - n_k_last) {
                this_type_k = type_k_last;
            }
            if (this_type_k != type_k) {
                LLAMA_LOG_INFO("================= Setting K-cache type in layer %2d to %s\n", i, ggml_type_name(this_type_k));
            }
            int64_t v_ne = int64_t(n_embd_v_row)*cache.rows(i);
            auto this_type_v = type_v;
            if (model.arch != LLM_ARCH_OPENPANGU && type_v_first != type_v && n_v_first > 0 && i < n_v_first) {
                this_type_v = type_v_first;
            }
            if (model.arch != LLM_ARCH_OPENPANGU && type_v_last != type_v && n_v_last > 0 && i >= n_layer - n_v_last) {
                this_type_v = type_v_last;
            }
            if (this_type_v != type_v) {
                LLAMA_LOG_INFO("================= Setting V-cache type in layer %2d to %s\n", i, ggml_type_name(this_type_v));
            }

            if (model.arch == LLM_ARCH_OPENPANGU) {
                // MLA-latent cache: k_l holds [ckv_norm 512 | roped k_pe 64] per position.
                // The value-side latent is rederived from k_l per graph; no persistent V store.
                const int64_t n_lat = (int64_t) hparams.n_lora_kv + hparams.n_rot;   // 576
                k = ggml_new_tensor_2d(ctx, this_type_k, n_lat, cache.rows(i));
            } else if (is_dsv4_k_only) {
                k = ggml_new_tensor_2d(ctx, this_type_k, n_embd_head_k, n_head_kv*cache.rows(i));
            } else {
                k = ggml_new_tensor_2d(ctx, this_type_k, n_embd_head_k, n_head_kv*cache.rows(i));
                if (model.arch != LLM_ARCH_KIMI_K3) {
                    if (!cparams.flash_attn && ggml_is_quantized(this_type_v)) {
                        LLAMA_LOG_ERROR("%s: V cache quantization requires flash_attn (layer %d)\n", __func__, i);
                        return false;
                    }
                    v = ggml_new_tensor_1d(ctx, this_type_v, v_ne);
                }
            }

            if (model.arch == LLM_ARCH_INKLING2_LOOP) {
                const uint32_t state_width = hparams.inkling_state_width(i);
                s = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, state_width, qnext_state_slots);
                ggml_format_name(s, "cache_s_l%d", i);
                cache.s_l[i] = s;
                cache.s_l_direct_seq_cp = true;
            }

            // a PLE layer that is not recurrent has no state row to extend, so it gets one
            // holding nothing but the convolution history
            if (hparams.n_embd_ple_conv(i) > 0 && cache.s_l[i] == nullptr) {
                ggml_tensor * s_ple = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,
                        hparams.n_embd_ple_conv(i), qnext_state_slots);
                ggml_format_name(s_ple, "cache_s_l%d", i);
                cache.s_l[i] = s_ple;
            }

            const bool qsa = has_qwen4exp_indexer && hparams.is_qsa(i);
            if (qsa || (has_nemochonk_indexer && hparams.indexer_is_full[i])) {
                ggml_tensor * idxk = ggml_new_tensor_2d(ctx, idx_type_k, hparams.indexer_head_size, cache.rows(i));
                ggml_format_name(idxk, "cache_kr_l%d", i);
                cache.kr_l[i] = idxk;
            }
            if (qsa) {
                const uint32_t ratio = hparams.dsv4_compress_ratios[i];

                // Concurrent sequences may share cells but fork inside a block, so each
                // sequence needs its own pooled blocks. The single-sequence layout is unchanged.
                const uint32_t pool_rows = cparams.n_seq_max > 1
                        ? GGML_PAD((cache.rows(i)/ratio + 1)*cparams.n_seq_max, 32) : (cache.rows(i) + ratio - 1)/ratio;
                ggml_tensor * idxp = ggml_new_tensor_2d(ctx, idx_type_k, hparams.indexer_head_size, pool_rows);
                ggml_format_name(idxp, "cache_kp_l%d", i);
                cache.kp_l[i] = idxp;
            }

            if (has_minimax_m3_indexer && model.layers[i].indexer_k_proj) {
                ggml_tensor * idxk = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, hparams.indexer_head_size, kv_size);
                ggml_format_name(idxk, "cache_kr_l%d", i);
                cache.kr_l[i] = idxk;
            }

            auto k_name = std::string{"cache_k_l"} + std::to_string(i);
            auto v_name = std::string{"cache_v_l"} + std::to_string(i);
            ggml_set_name(k, k_name.c_str());
            if (v) {
                ggml_set_name(v, v_name.c_str());
            }

            if (model.arch == LLM_ARCH_OPENPANGU) {
                // MoME conv state for ggml_ssm_conv. Each qnext-style slot packs the three
                // conv sites as two tap-contiguous floats per channel:
                // [qa 2*n_lora_q | compresskv 2*n_lora_kv | o 2*n_head*v_dim].
                const int64_t conv_col_ne = hparams.n_lora_q + hparams.n_lora_kv
                                            + (int64_t) hparams.n_head(i)*hparams.n_embd_head_v(i);
                ggml_tensor * s_conv = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2*conv_col_ne, qnext_state_slots);
                ggml_format_name(s_conv, "cache_s_l%d", i);
                cache.s_l[i] = s_conv;
                cache.s_l_position_strict = true;

                // DSA layers (no window, indexer present) also cache the per-position
                // 128-d indexer key. Position-indexed like everything else in the cache, so
                // the same rollback invariant applies: committed columns never change.
                if (has_openpangu_dsa_indexer && i < n_mtp_first_layer && !hparams.swa_layers[i]) {
                    ggml_tensor * idxk = ggml_new_tensor_2d(ctx, idx_type_k, hparams.indexer_head_size, kv_size);
                    ggml_format_name(idxk, "cache_kr_l%d", i);
                    cache.kr_l[i] = idxk;
                }
            }

            if (split_cache_i) {
                bool use_V_for_K = model.layers[i].attn_k_norm && model.layers[i].attn_k_norm->ne[0] == K->ne[1] ? true : false;
                auto extra_K = (const ggml_split_tensor_t *)K->extra;
                auto extra_V = (const ggml_split_tensor_t *)V->extra;
                auto & split_k_l = cache.split_k_l.emplace_back();
                auto & split_v_l = cache.split_v_l.emplace_back();
                split_k_l.tensor_splits.resize(extra_K->n_device, nullptr);
                split_v_l.tensor_splits.resize(extra_V->n_device, nullptr);
                for (int is = 0; is < extra_K->n_device; ++is) {
                    auto split = use_V_for_K ? extra_V->splits[is] : extra_K->splits[is];
                    if (!split) continue;
                    int nhead_kv = use_V_for_K ? split->ne[1] / n_embd_head_v : split->ne[1]/n_embd_head_k;
                    if (use_V_for_K) {
                        LLAMA_LOG_DEBUG("K_cache(%d, %d): using %d instead of %ld heads\n",
                                i, is, nhead_kv, extra_K->splits[is]->ne[1]/n_embd_head_k);
                    }
                    split_k_l.tensor_splits[is] = ggml_new_tensor_2d(ctx, this_type_k, n_embd_head_k, nhead_kv * cache.rows(i));
                    auto split_name = k_name + '.' + std::to_string(is);
                    ggml_set_name(split_k_l.tensor_splits[is], split_name.c_str());
                    mem_split[is] += ggml_nbytes(split_k_l.tensor_splits[is]);
                }
                split_k_l.ggml.n_device  = extra_K->n_device;
                split_k_l.ggml.split_dim = 0;
                split_k_l.ggml.splits    = split_k_l.tensor_splits.data();
                for (int is = 0; is < extra_V->n_device; ++is) {
                    auto split = extra_V->splits[is];
                    if (!split) continue;
                    split_v_l.tensor_splits[is] = ggml_new_tensor_1d(ctx, this_type_v, split->ne[1] * cache.rows(i));
                    auto split_name = v_name + '.' + std::to_string(is);
                    ggml_set_name(split_v_l.tensor_splits[is], split_name.c_str());
                    mem_split[is] += ggml_nbytes(split_v_l.tensor_splits[is]);
                }
                split_v_l.ggml.n_device  = extra_V->n_device;
                split_v_l.ggml.split_dim = 0;
                split_v_l.ggml.splits    = split_v_l.tensor_splits.data();
                k->extra = (void *)&split_k_l.ggml;
                if (v) {
                    v->extra = (void *)&split_v_l.ggml;
                }
            }
            cache.k_l.push_back(k);
            if (v && !is_dsv4_k_only && model.arch != LLM_ARCH_OPENPANGU) {
                cache.v_l.push_back(v);
            }
        }
    }
    if (is_mla_attn && cparams.mla_attn && !llm_arch_is_hybrid(model.arch) && n_mla < n_kv_active_layers && n_mla > 0) {
        LLAMA_LOG_ERROR("%s: unexpected situation with %d out of %d active KV layers having MLA enabled\n", __func__, n_mla, n_kv_active_layers);
        LLAMA_LOG_ERROR("%s: bailing out\n", __func__);
        GGML_ABORT("fatal error");
    }

    if (has_glm5next_kpool_cache) {
        bool has_kp = false;
        for (auto kp : cache.kp_l) {
            has_kp = has_kp || kp != nullptr;
        }
        if (!has_kp) {
            cache.kp_l.clear(); // no layer of this context scores k-pools
        } else {
            cache.kp_cells.assign((size_t) hparams.indexer_block_size * (kv_size / hparams.indexer_block_size), -1);
            cache.kp_row_of.assign(kv_size, -1);
        }
    }

    // allocate tensors and initialize the buffers to avoid NaNs in the padding
    for (auto it : ctx_map) {
        ggml_backend_buffer_type_t buft = it.first;
        ggml_context * ctx = it.second;
        int ntensor = 0;
        for (auto t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            ++ntensor;
        }
        if (ntensor > 0) {
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
            if (!buf) {
                LLAMA_LOG_ERROR("%s: failed to allocate buffer for kv cache\n", __func__);
                return false;
            }
#ifdef GGML_NUMA_SHARD
            // --numa shard: node policy of the buffer and of the recurrent state's head ranges, before the clear
            try {
                llama_numa_preplace_kv(cache, hparams, buf);
            } catch (...) {
                ggml_backend_buffer_free(buf);   // not owned by cache.bufs yet
                throw;
            }
#endif
            ggml_backend_buffer_clear(buf, 0);
            LLAMA_LOG_INFO("%s: %10s KV buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
            cache.bufs.push_back(buf);
        }
    }
    if (split_cache || replicate_mla) {
        LLAMA_LOG_INFO("%s: KV cache size per device%s:\n", __func__,
                       replicate_mla ? " (MLA replicated)" : "");
        for (int i = 0; i < int(mem_split.size()); ++i) LLAMA_LOG_INFO("    Device %d:  %g MiB\n", i, mem_split[i]/1024./1024.);
    }

#if 0
    for (int il = 0; il < n_layer; ++il) {
        if (cache.k_l[il]->extra) {
            printf("Layer %2d, K-buffer: %p:", il, (void *)cache.k_l[il]->buffer);
            auto split_kl = (ggml_split_tensor_t *)cache.k_l[il]->extra;
            for (int id = 0; id < split_kl->n_device; ++id) {
                if (split_kl->splits[id]) printf(" %p,%p", (void *)split_kl->splits[id]->data, (void *)split_kl->splits[id]->buffer);
            }
            printf("\n");
        }
        if (cache.v_l.size() > (size_t) il && cache.v_l[il] && cache.v_l[il]->extra) {
            printf("Layer %2d, V-buffer: %p:", il, (void *)cache.v_l[il]->buffer);
            auto split_vl = (ggml_split_tensor_t *)cache.v_l[il]->extra;
            for (int id = 0; id < split_vl->n_device; ++id) {
                if (split_vl->splits[id]) printf(" %p,%p", (void *)split_vl->splits[id]->data, (void *)split_vl->splits[id]->buffer);
            }
            printf("\n");
        }
    }
#endif
#ifdef GGML_NUMA_SHARD

    // --numa shard: a copy of the KV cache per node (writes are replicated in the graph, reads are node-local)
    if (!llama_numa_copy_kv_cache(cache, hparams)) {
        return false;
    }
#endif

    return true;
}

// find an empty slot of size "n_tokens" in the cache
// updates the cache head
// Note: On success, it's important that cache.head points
// to the first cell of the slot.
static bool llama_kv_cache_find_slot(
           struct llama_kv_cache & cache,
        const struct llama_batch & batch) {
    const uint32_t n_tokens = batch.n_tokens;

    if (cache.recurrent) {
        // For recurrent state architectures (like Mamba),
        // each KV cache cell can store the state for a whole sequence.

        llama_seq_id min = cache.size - 1;
        llama_seq_id max = 0;

        for (uint32_t i = 0; i < n_tokens; ++i) {
            for (int32_t j = 0; j < batch.n_seq_id[i]; ++j) {
                llama_seq_id seq_id = batch.seq_id[i][j];
                // make sure it's a valid seq_id
                if ((uint32_t) seq_id < cache.size) {
                    if (seq_id > max) {
                        max = seq_id;
                    }
                    if (seq_id < min) {
                        min = seq_id;
                    }
                    // Assuming the tokens are in-order
                    if (batch.pos[i] != cache.cells[seq_id].pos + 1) {
                        // What should happen when the pos backtracks or skips a value?
                        // Clearing the state mid-batch would require special-casing which isn't done.
                        LLAMA_LOG_WARN("%s: non-consecutive token position %d after %d for sequence %d\n",
                            __func__, batch.pos[i], cache.cells[seq_id].pos, seq_id);
                    }
                    if (cache.cells[seq_id].pos < 0 && 0 <= batch.pos[i]) {
                        cache.used += 1;
                    }
                    cache.cells[seq_id].pos = batch.pos[i];
                    // NOTE: seq_ids are not inserted here; they are handled when the input tensors are set
                } else {
                    // too big seq_id
                    // TODO: would it be possible to resize the KV cache size instead?
                    LLAMA_LOG_ERROR("%s: seq_id=%d >= kv_size=%d Try using a bigger --parallel value\n", __func__, seq_id, cache.size);
                    return false;
                }
            }
        }

        // allow getting the range of used cells, from head to head + n
        cache.head = min;
        cache.n    = max - min + 1;
        if (max >= min) {
            cache.used_max = std::max(cache.used_max, (uint32_t) (max + 1));
        }

        // sanity check
        return max >= min;
    }
    // otherwise, one cell per token.

    const uint32_t size = cache.size - cache.n_reserved;

    if (n_tokens > size) {
        LLAMA_LOG_ERROR("%s: n_tokens=%d > usable cache.size=%d\n", __func__, n_tokens, size);
        return false;
    }

    if (cache.used == 0) {
        // an empty cache refills in append order, restoring index-order == position-order
        cache.cells_disordered = false;
    }

    uint32_t n_tested = 0;

    while (true) {
        if (cache.head + n_tokens > size) {
            n_tested += size - cache.head;
            cache.head = 0;
            continue;
        }

        bool found = true;
        for (uint32_t i = 0; i < n_tokens; i++) {
            if (cache.cells[cache.head + i].pos >= 0) {
                found = false;
                cache.head += i + 1;
                n_tested   += i + 1;
                break;
            }
        }

        if (found) {
            break;
        }

        if (n_tested >= size) {
            //LLAMA_LOG_ERROR("%s: failed to find a slot for %d tokens\n", __func__, n_tokens);
            return false;
        }
    }

    if (cache.used > 0 && cache.head + n_tokens < cache.used_max) {
        // the batch fills a hole below cells that are still in use: cell order no longer matches position order
        cache.cells_disordered = true;
    }

    for (uint32_t i = 0; i < n_tokens; i++) {
        cache.cells[cache.head + i].pos = batch.pos[i];
        cache.cells[cache.head + i].tok = batch.token ? batch.token[i] : -1;

        for (int32_t j = 0; j < batch.n_seq_id[i]; j++) {
            cache.cells[cache.head + i].seq_id.insert(batch.seq_id[i][j]);
        }
    }

    cache.used += n_tokens;
    cache.used_max = std::max(cache.used_max, cache.head + n_tokens);

    return true;
}

static void llama_kv_cache_compact_swa(struct llama_context & lctx, uint32_t n_tokens, uint32_t n_tokens_call) {
    llama_kv_cache & cache = lctx.kv_self;
    std::vector<uint8_t> & scratch = lctx.swa_compact_buf;
    if (!cache.any_compacted()) {
        return;
    }

    const uint32_t W = cache.window_swa;
    // the graph views the window at pad granularity, so only the pad-aligned part of the allocation is usable capacity
    const uint32_t pad = llama_kv_cache::get_padding(lctx.cparams.flash_attn);
    const uint32_t C = pad > 1 ? ((cache.size_swa - cache.sink_rows)/pad)*pad : cache.size_swa - cache.sink_rows;
    GGML_ASSERT(n_tokens <= C);
    // a roll between the ubatches of one call would lift the rewind floor above the call's first position
    if (n_tokens_call <= C - W) {
        n_tokens = std::max(n_tokens, n_tokens_call);
    }

    if (cache.live_swa() + n_tokens <= C) {
        return;
    }

    const uint32_t live = cache.live_swa();
    GGML_ASSERT(live >= W && "the retained window must lie inside the live region");

    // llama_graph_compute submits asynchronously and never waits
    ggml_backend_sched_synchronize(lctx.sched);

    const uint32_t src_row = cache.sink_rows + live - W;
    const uint32_t dst_row = cache.sink_rows;

    auto move_bytes = [&](ggml_tensor * tensor, size_t src_offset, size_t dst_offset, size_t nbytes) {
        // The nbytes % sizeof(float) condition is just laziness. It should be true for any cache type.
        if (!tensor->view_src && dst_offset < src_offset && nbytes % sizeof(float) == 0) {
            auto max_bytes = sizeof(float)*((src_offset - dst_offset)/sizeof(float));
            int nstep = max_bytes > 0 ? (nbytes + max_bytes - 1)/max_bytes : 0;
            if (nstep > 0 && nstep <= 4) {
                auto src = *tensor;
                src.type = GGML_TYPE_F32;
                src.ne[1] = src.ne[2] = src.ne[3] = 1;
                src.nb[0] = sizeof(float);
                for (int istep = 0; istep < nstep; ++istep) {
                    size_t nleft = std::min(max_bytes, nbytes);
                    src.ne[0] = nleft / sizeof(float);
                    src.nb[1] = src.nb[2] = src.nb[3] = src.ne[0]*sizeof(float);
                    src.data = (char *)tensor->data + src_offset;
                    auto dst = src;
                    dst.data = (char *)tensor->data + dst_offset;
                    ggml_backend_tensor_copy(&src, &dst);
                    src_offset += nleft;
                    dst_offset += nleft;
                    nbytes -= nleft;
                }
                return;
            }
        }
        if (scratch.size() < nbytes) {
            scratch.resize(nbytes);
        }
        ggml_backend_tensor_get(tensor, scratch.data(), src_offset, nbytes);
        ggml_backend_tensor_set(tensor, scratch.data(), dst_offset, nbytes);
    };
    auto copy_bytes = [&](ggml_tensor * tensor, size_t src_offset, size_t dst_offset, size_t nbytes) {
        move_bytes(tensor, src_offset, dst_offset, nbytes);
#ifdef GGML_NUMA_SHARD
        // the move writes node 0's copy only
        ggml_numa_tensor_resync_range(tensor, dst_offset, nbytes);
#endif
    };

    for (size_t il = 0; il < cache.k_l.size(); ++il) {
        if (!cache.is_compacted((int) il) || cache.k_l[il] == nullptr) {
            continue;
        }
        auto cache_rows = cache.rows(il);
        ggml_tensor * kl = cache.k_l[il];

        if (kl->extra) {
            // Handle cache split between 2 or more devices
            auto k_extra = (ggml_split_tensor_t *)kl->extra;
            auto vl = il < cache.v_l.size() ? cache.v_l[il] : nullptr;
            ggml_split_tensor_t * v_extra = nullptr;
            int32_t n_embd_v_row = 0;
            int64_t v_tot = 0;
            if (vl) {
                GGML_ASSERT(vl->extra);
                GGML_ASSERT(!cache.v_trans); // split mode graph only works with FA enabled
                n_embd_v_row = llama_kv_v_row_embd(lctx.model, lctx.model.hparams, il);
                v_extra = (ggml_split_tensor_t *)vl->extra;
                for (int is = 0; is < v_extra->n_device; ++is) {
                    if (v_extra->splits[is]) v_tot += v_extra->splits[is]->ne[0];
                }
            }
            for (int is = 0; is < k_extra->n_device; ++is) {
                auto k_split = k_extra->splits[is];
                if (k_split) {
                    const size_t rows_per_pos = (size_t) k_split->ne[1] / cache_rows;
                    const size_t stride = k_split->nb[1] * rows_per_pos;
                    copy_bytes(k_split, (size_t) src_row*stride, (size_t) dst_row*stride, (size_t) W*stride);
                }
                auto v_split = v_extra ? v_extra->splits[is] : nullptr;
                if (v_split) {
                    // It is really stupid that the V-cache is a 1d tensor and does not contain head size, etc.
                    const size_t v_tot_stride = ggml_row_size(v_split->type, n_embd_v_row);
                    // Can v_tot_stride * v_split->ne[0] overflow?
                    // Hopefully not as we are dealing with a SWA cache. Even if people use really large u-batches (say, 16k tokens)
                    // v_tot_stride & v_split->ne[0] should not become greater than 10^8, so we get 10^16, which is well within the
                    // range of a 64-bit integer.
                    const size_t v_aux = v_tot_stride * v_split->ne[0];
                    GGML_ASSERT(v_aux % v_tot == 0);
                    const size_t v_stride = v_aux / v_tot;
                    copy_bytes(v_split, (size_t) src_row*v_stride, (size_t) dst_row*v_stride, (size_t) W*v_stride);
                }
            }
            continue;
        }

        // kl rows are position-major: kl->ne[1]/rows(il) rows per position (n_head_kv)
        const size_t rows_per_pos = (size_t) kl->ne[1] / cache_rows;
        const size_t stride = kl->nb[1] * rows_per_pos;
        copy_bytes(kl, (size_t) src_row*stride, (size_t) dst_row*stride, (size_t) W*stride);

        // K-only layouts push nothing to v_l, so it is empty rather than null-filled
        ggml_tensor * vl = il < cache.v_l.size() ? cache.v_l[il] : nullptr;
        if (vl == nullptr) {
            continue;
        }

        const int32_t n_embd_v_row = llama_kv_v_row_embd(lctx.model, lctx.model.hparams, il);
        if (!cache.v_trans) {
            const size_t v_stride = ggml_row_size(vl->type, n_embd_v_row);
            copy_bytes(vl, (size_t) src_row*v_stride, (size_t) dst_row*v_stride, (size_t) W*v_stride);
        } else {
            // transposed V is position-minor, so one position is a column, not a row
            const size_t v_size_el = ggml_type_size(vl->type);
            const size_t v_rows    = cache_rows;
            const size_t nbytes    = ggml_nbytes(vl);
            if (scratch.size() < nbytes) {
                scratch.resize(nbytes);
            }
            ggml_backend_tensor_get(vl, scratch.data(), 0, nbytes);
            for (int32_t j = 0; j < n_embd_v_row; ++j) {
                uint8_t * row = scratch.data() + (size_t) j*v_rows*v_size_el;
                memmove(row + (size_t) dst_row*v_size_el, row + (size_t) src_row*v_size_el, (size_t) W*v_size_el);
            }
            ggml_backend_tensor_set(vl, scratch.data(), 0, nbytes);
#ifdef GGML_NUMA_SHARD
            ggml_numa_tensor_resync(vl);
#endif
        }
    }

    cache.pos_base_swa += (llama_pos) (live - W);
    cache.head_swa      = cache.sink_rows + W;
}

// find how many cells are currently in use
static uint32_t llama_kv_cache_cell_max(const struct llama_kv_cache & cache) {
    for (uint32_t i = cache.size; i > 0; --i) {
        const llama_kv_cell & cell = cache.cells[i - 1];

        if (cell.pos >= 0 && !cell.is_empty()) {
            return i;
        }
    }

    return 0;
}

static uint32_t llama_kv_cache_used_max(struct llama_kv_cache & cache) {
    for (uint32_t i = cache.used_max; i > 0; --i) {
        const llama_kv_cell & cell = cache.cells[i - 1];
        if (cell.pos >= 0 && !cell.is_empty()) {
            return cache.used_max = i;
        }
    }
    return cache.used_max = 0;
}

bool llama_kv_cache::checkpoint_supported() const {
    for (const auto * s : s_l) {
        if (s != nullptr) {
            return true;
        }
    }
    return false;
}

bool llama_kv_cache::checkpoint_alloc_shadows(llama_ckpt_data ckpt_type, bool conv_only_shadow) {
    auto & ckpt = llama_get_ckpt(ckpt_type);
    if (ckpt.allocated) {
        if (ckpt.shadow_conv_only != conv_only_shadow) {
            LLAMA_LOG_ERROR("%s: requested %s shadow buffers, but %s shadow buffers are already allocated\n",
                    __func__,
                    conv_only_shadow ? "conv-state-only" : "full-state",
                    ckpt.shadow_conv_only ? "conv-state-only" : "full-state");
            return false;
        }
        return true;
    }

    const uint32_t n_layer = (uint32_t)s_l.size();
    ckpt.s_l_shadow.resize(n_layer, nullptr);

    struct tensor_entry {
        ggml_tensor * primary;
        uint32_t      il;
        int           split_idx; // -1 for non-split
        bool          is_conv;   // k-side row (rolling conv window) instead of the SSM state
    };

    std::map<ggml_backend_buffer_type_t, std::vector<tensor_entry>> buft_entries;

    for (uint32_t il = 0; il < n_layer; ++il) {
        if (s_l[il] == nullptr) {
            continue;
        }

        auto * extra = s_l[il]->extra;
        if (extra != nullptr) {
            auto * split_info = (const ggml_split_tensor_t *)extra;
            for (int d = 0; d < split_info->n_device; ++d) {
                if (split_info->splits[d] == nullptr) continue;
                ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(split_info->splits[d]->buffer);
                buft_entries[buft].push_back({split_info->splits[d], il, d, false});
            }
        } else {
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(s_l[il]->buffer);
            buft_entries[buft].push_back({s_l[il], il, -1, false});
        }
    }

    // the standard Mamba-2 layout also keeps the rolling conv window in k_l
    ckpt.k_l_shadow.assign(n_layer, nullptr);
    if (!conv_state_position_strict) {
        // the conv window only lives in k_l in the standard Mamba-2 layout
        ckpt.k_l_shadow.clear();
    } else {
        for (uint32_t il = 0; il < n_layer && il < (uint32_t) k_l.size(); ++il) {
            // only the recurrent layers' slots hold the conv window; the attention layers' k_l rows
            // are their K cache and must not be duplicated (that would shadow the whole KV cache)
            if (k_l[il] == nullptr || k_l[il]->extra != nullptr || k_l[il]->ne[0] != (int64_t) conv_state_width) {
                continue;
            }
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(k_l[il]->buffer);
            buft_entries[buft].push_back({k_l[il], il, -1, true});
        }
    }

    // Allocate all shadows on the same backend type as the source tensor.
    for (auto & [buft, entries] : buft_entries) {
        ggml_init_params params = {
            /*.mem_size   =*/ entries.size() * ggml_tensor_overhead(),
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
        };
        ggml_context * ctx = ggml_init(params);
        if (!ctx) {
            LLAMA_LOG_ERROR("%s: failed to create ggml context for shadow tensors\n", __func__);
            return false;
        }

        for (auto & entry : entries) {
            ggml_tensor * shadow = nullptr;
            if (conv_only_shadow && entry.split_idx < 0) {
                shadow = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ckpt.per_step_conv_state_dim);
            } else {
                shadow = ggml_dup_tensor(ctx, entry.primary);
            }
            if (entry.is_conv) {
                ggml_format_name(shadow, "shadow_k_l%d", entry.il);
            } else if (entry.split_idx >= 0) {
                ggml_format_name(shadow, "shadow_s_l%d_d%d", entry.il, entry.split_idx);
            } else {
                ggml_format_name(shadow, "shadow_s_l%d", entry.il);
            }
            entry.primary = shadow;
        }

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (!buf) {
            LLAMA_LOG_ERROR("%s: failed to allocate buffer for shadow tensors\n", __func__);
            ggml_free(ctx);
            return false;
        }
        ggml_backend_buffer_clear(buf, 0);
        LLAMA_LOG_INFO("%s: %10s shadow buffer = %8.2f MiB%s\n", __func__,
                   ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf) / 1024.0 / 1024.0,
                   conv_only_shadow ? " (conv-state only)" : "");
        ckpt.shadow_ctxs.push_back(ctx);
        ckpt.shadow_bufs.push_back(buf);

        for (const auto & entry : entries) {
            if (entry.is_conv) {
                ckpt.k_l_shadow[entry.il] = entry.primary;
            } else if (entry.split_idx < 0) {
                ckpt.s_l_shadow[entry.il] = entry.primary;
            }
        }
    }

    // Build split shadow lookup
    ckpt.split_s_l_shadow.resize(n_layer);
    for (uint32_t il = 0; il < n_layer; ++il) {
        if (s_l[il] == nullptr || s_l[il]->extra == nullptr) {
            continue;
        }

        auto * split_info = (const ggml_split_tensor_t *)s_l[il]->extra;
        auto & shadow_split = ckpt.split_s_l_shadow[il];
        shadow_split.resize(split_info->n_device, nullptr);

        for (int d = 0; d < split_info->n_device; ++d) {
            if (split_info->splits[d] == nullptr) continue;
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(split_info->splits[d]->buffer);
            for (auto & entry : buft_entries[buft]) {
                if (entry.il == il && entry.split_idx == d) {
                    shadow_split[d] = entry.primary;
                    break;
                }
            }
        }
    }

    ckpt.shadow_conv_only = conv_only_shadow;
    ckpt.allocated = true;
    return true;
}

bool llama_kv_cache::checkpoint_save(ggml_backend_sched_t sched, llama_ckpt_data ckpt_type) {
    auto & ckpt = llama_get_ckpt(ckpt_type);

    if (!checkpoint_alloc_shadows(ckpt_type, false)) {
        return false;
    }

    GGML_ASSERT(!ckpt.shadow_conv_only);

    const uint32_t n_layer = (uint32_t)s_l.size();

    ckpt.cells_snapshot = cells;
    ckpt.head_snapshot  = head;
    ckpt.used_snapshot  = used;
    ckpt.used_max_snapshot = used_max;

    std::unordered_set<ggml_backend_t> backends_to_sync;
    // a row with no resolvable backend is copied generically, outside any stream;
    // drain queued work once so the copy cannot race an in-flight graph
    bool sched_synced = false;
    auto sync_sched_once = [&]() {
        if (!sched_synced) {
            ggml_backend_sched_synchronize(sched);
            sched_synced = true;
        }
    };

    for (uint32_t il = 0; il < n_layer; ++il) {
        if (s_l[il] == nullptr) {
            continue;
        }

        if (s_l[il]->extra != nullptr) {
            auto * split_info = (const ggml_split_tensor_t *)s_l[il]->extra;
            auto & shadow_split = ckpt.split_s_l_shadow[il];
            for (int d = 0; d < split_info->n_device; ++d) {
                if (split_info->splits[d] && shadow_split[d]) {
                    auto src_backend = ggml_backend_sched_get_tensor_backend(sched, split_info->splits[d]);
                    if (src_backend == nullptr) {
                        // a host-resident row (e.g. CUDA_Host) matches no backend's default
                        // buffer type between graphs; the generic copy handles it
                        sync_sched_once();
                        ggml_backend_tensor_copy(split_info->splits[d], shadow_split[d]);
                    } else {
                        ggml_backend_tensor_copy_async(src_backend, src_backend, split_info->splits[d], shadow_split[d]);
                        backends_to_sync.insert(src_backend);
                    }
                }
            }
        } else {
            GGML_ASSERT(ckpt.s_l_shadow[il] != nullptr);
            auto src_backend = ggml_backend_sched_get_tensor_backend(sched, s_l[il]);
            if (src_backend == nullptr) {
                sync_sched_once();
                ggml_backend_tensor_copy(s_l[il], ckpt.s_l_shadow[il]);
            } else {
                ggml_backend_tensor_copy_async(src_backend, src_backend, s_l[il], ckpt.s_l_shadow[il]);
                backends_to_sync.insert(src_backend);
            }
        }
    }

    // the rolling conv window (standard Mamba-2 layout) lives in k_l, so shadow it as well
    for (uint32_t il = 0; il < n_layer && il < (uint32_t) ckpt.k_l_shadow.size(); ++il) {
        if (ckpt.k_l_shadow[il] == nullptr || il >= (uint32_t) k_l.size() || k_l[il] == nullptr) {
            continue;
        }
        auto src_backend = ggml_backend_sched_get_tensor_backend(sched, k_l[il]);
        if (src_backend == nullptr) {
            sync_sched_once();
            ggml_backend_tensor_copy(k_l[il], ckpt.k_l_shadow[il]);
        } else {
            ggml_backend_tensor_copy_async(src_backend, src_backend, k_l[il], ckpt.k_l_shadow[il]);
            backends_to_sync.insert(src_backend);
        }
    }

    for (auto backend : backends_to_sync) {
        ggml_backend_synchronize(backend);
    }

    ckpt.saved = true;
    return true;
}

bool llama_kv_cache::checkpoint_restore(ggml_backend_sched_t sched, llama_ckpt_data ckpt_type) {
    auto & ckpt = llama_get_ckpt(ckpt_type);
    if (!ckpt.saved) {
        LLAMA_LOG_ERROR("%s: no checkpoint saved\n", __func__);
        return false;
    }

    GGML_ASSERT(!ckpt.shadow_conv_only);

    const uint32_t n_layer = (uint32_t)s_l.size();

    cells = ckpt.cells_snapshot;
    head  = ckpt.head_snapshot;
    used  = ckpt.used_snapshot;
    used_max = ckpt.used_max_snapshot;

    std::unordered_set<ggml_backend_t> backends_to_sync;
    // a row with no resolvable backend is copied generically, outside any stream;
    // drain queued work once so the copy cannot race an in-flight graph
    bool sched_synced = false;
    auto sync_sched_once = [&]() {
        if (!sched_synced) {
            ggml_backend_sched_synchronize(sched);
            sched_synced = true;
        }
    };

    for (uint32_t il = 0; il < n_layer; ++il) {
        if (s_l[il] == nullptr) {
            continue;
        }

        if (s_l[il]->extra != nullptr) {
            auto * split_info = (const ggml_split_tensor_t *)s_l[il]->extra;
            auto & shadow_split = ckpt.split_s_l_shadow[il];
            for (int d = 0; d < split_info->n_device; ++d) {
                if (split_info->splits[d] && shadow_split[d]) {
                    auto dst_backend = ggml_backend_sched_get_tensor_backend(sched, split_info->splits[d]);
                    if (dst_backend == nullptr) {
                        sync_sched_once();
                        ggml_backend_tensor_copy(shadow_split[d], split_info->splits[d]);
                    } else {
                        ggml_backend_tensor_copy_async(dst_backend, dst_backend, shadow_split[d], split_info->splits[d]);
                        backends_to_sync.insert(dst_backend);
                    }
                }
            }
        } else {
            GGML_ASSERT(ckpt.s_l_shadow[il] != nullptr);
            GGML_ASSERT(ggml_nbytes(ckpt.s_l_shadow[il]) == ggml_nbytes(s_l[il]));
            auto dst_backend = ggml_backend_sched_get_tensor_backend(sched, s_l[il]);
            if (dst_backend == nullptr) {
                sync_sched_once();
                ggml_backend_tensor_copy(ckpt.s_l_shadow[il], s_l[il]);
            } else {
                ggml_backend_tensor_copy_async(dst_backend, dst_backend, ckpt.s_l_shadow[il], s_l[il]);
                backends_to_sync.insert(dst_backend);
            }
        }
    }

    for (uint32_t il = 0; il < n_layer && il < (uint32_t) ckpt.k_l_shadow.size(); ++il) {
        if (ckpt.k_l_shadow[il] == nullptr || il >= (uint32_t) k_l.size() || k_l[il] == nullptr) {
            continue;
        }
        GGML_ASSERT(ggml_nbytes(ckpt.k_l_shadow[il]) == ggml_nbytes(k_l[il]));
        auto dst_backend = ggml_backend_sched_get_tensor_backend(sched, k_l[il]);
        if (dst_backend == nullptr) {
            sync_sched_once();
            ggml_backend_tensor_copy(ckpt.k_l_shadow[il], k_l[il]);
        } else {
            ggml_backend_tensor_copy_async(dst_backend, dst_backend, ckpt.k_l_shadow[il], k_l[il]);
            backends_to_sync.insert(dst_backend);
        }
    }

    for (auto backend : backends_to_sync) {
        ggml_backend_synchronize(backend);
    }

    return true;
}

void llama_kv_cache::checkpoint_delete(llama_ckpt_data ckpt_type) {
    auto & ckpt = llama_get_ckpt(ckpt_type);
    ckpt.saved = false;
}

llama_kv_cache::gpu_checkpoint & llama_kv_cache::llama_get_ckpt(llama_ckpt_data ckpt_type) {
    if (ckpt_type.type == LLAMA_CHECKPOINT_REWIND) {
        if (!ckpt_rewind_map.contains(ckpt_type.pos1)) {
            bool found = false;
            for (auto & saved_ckpt : ckpt_rewind_pool) {
                // reuse ckpt pool
                if (!saved_ckpt->saved && !saved_ckpt->dsv4_shadow_saved) {
                    ckpt_rewind_map[ckpt_type.pos1] = saved_ckpt.get();
                    found = true;
                    break;
                }
            }
            if (!found) {
                ckpt_rewind_pool.push_back(std::make_unique<gpu_checkpoint>());
                ckpt_rewind_map[ckpt_type.pos1] = ckpt_rewind_pool.back().get();
            }
        }
        return *ckpt_rewind_map[ckpt_type.pos1];
    }
    return ckpt;
}

bool  llama_kv_cache::llama_ckpt_mode_equal(llama_ckpt_data ckpt_type, int mode) const {
    if (ckpt_type.type == LLAMA_CHECKPOINT_REWIND) {
        if (!ckpt_rewind_map.contains(ckpt_type.pos1)) {
            return mode==LLAMA_SPEC_CKPT_NONE;
        }
        const auto * ckpt1 = ckpt_rewind_map.at(ckpt_type.pos1);
        return ckpt1->selected_spec_mode== mode;
    }
    return ckpt.selected_spec_mode == mode;
}

bool llama_kv_cache::per_step_alloc(const llama_model & model, ggml_backend_sched_t sched, int max_tokens, int n_threads) {
    GGML_UNUSED(n_threads); // used only by --numa shard placement
    if (ckpt.per_step_max_allocated >= max_tokens) {
#ifdef GGML_NUMA_SHARD
        // reused: place again if the batch thread count changed (the writer partition depends on it)
        if (n_threads > 0 && n_threads != ckpt.per_step_numa_threads) {
            llama_per_step_numa_report(llama_per_step_numa_bind(ckpt, model, ckpt.per_step_max_allocated, n_threads, "reuse"));
        }
#endif
        return true;
    }

    ckpt.release_per_step();

    if (model.hparams.ssm_n_group > 0) {
        const auto layout = model.hparams.recurrent_state_layout_for(0);
        ckpt.per_step_ssm_state_size = layout.ssm_width;
        ckpt.per_step_conv_state_dim = layout.conv_width;
        ckpt.per_step_conv_dim       = layout.conv_feature_width;
    } else {
        const int64_t nv       = model.hparams.ssm_dt_rank;
        const int64_t head_v   = nv > 0 ? model.hparams.ssm_d_inner / nv : 0;
        const int64_t key_dim  = model.hparams.ssm_d_state * model.hparams.ssm_n_group;
        const int64_t conv_dim = key_dim * 2 + model.hparams.ssm_d_inner;
        ckpt.per_step_ssm_state_size = head_v * head_v * nv;
        ckpt.per_step_conv_state_dim = (model.hparams.ssm_d_conv - 1) * conv_dim;
        ckpt.per_step_conv_dim       = conv_dim;
    }
    ckpt.per_step_d_conv = model.hparams.ssm_d_conv;

    const uint32_t n_layer = (uint32_t)s_l.size();
    ckpt.per_step_ssm.resize(n_layer);
    ckpt.per_step_conv.resize(n_layer);
    ckpt.per_step_ple.resize(n_layer);
    ckpt.per_step_ple_dim.resize(n_layer, 0);
    ckpt.per_step_ple_offset.resize(n_layer, 0);

    const int64_t ssm_state_dim  = ckpt.per_step_ssm_state_size;
    const int64_t conv_dim       = ckpt.per_step_conv_dim;
    const int64_t conv_state_dim = ckpt.per_step_conv_state_dim;
    int num_v_heads = model.hparams.ssm_dt_rank;
    int head_v_dim  = num_v_heads > 0 ? model.hparams.ssm_d_inner / num_v_heads : 0;
    int d_conv      = model.hparams.ssm_d_conv;
    if (ssm_state_dim <= 0 || conv_dim <= 0 || conv_state_dim <= 0 ||
            d_conv <= 1 || num_v_heads <= 0 || model.hparams.ssm_d_inner % num_v_heads != 0) {
        LLAMA_LOG_ERROR("%s: unsupported per-step dimensions (ssm=%lld, conv=%lld, conv_state=%lld, d_conv=%d)\n",
                __func__, (long long) ssm_state_dim, (long long) conv_dim,
                (long long) conv_state_dim, d_conv);
        return false;
    }

    std::map<ggml_backend_buffer_type_t, std::vector<std::pair<std::pair<uint32_t, int32_t>, ggml_backend_buffer_type_t>>> buft_layers;

    for (uint32_t il = 0; il < n_layer; ++il) {
        if (s_l[il] == nullptr) continue;

        if (s_l[il]->extra) {
            auto split_sl = (ggml_split_tensor_t *)s_l[il]->extra;
            for (int id = 0; id < split_sl->n_device; ++id) {
                if (!split_sl->splits[id]) continue;
                auto buft = ggml_backend_buffer_get_type(split_sl->splits[id]->buffer);
                GGML_ASSERT(buft != nullptr);
                buft_layers[buft].push_back({{il, id}, buft});
            }
        } else {
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(s_l[il]->buffer);
            // with -nkvo the state is in RAM, but the snapshots are written on the GPU and the scheduler does not copy a source back
            auto norm = model.layers[il].ssm_norm;
            if (norm && ggml_backend_buffer_is_host(s_l[il]->buffer) && !ggml_backend_buffer_is_host(norm->buffer)) {
                ggml_tensor op = {};
                op.op = GGML_OP_DELTA_NET;
                auto backend = ggml_backend_sched_get_backend_from_buffer(sched, norm->buffer);
                if (backend && ggml_backend_supports_op(backend, &op)) {
                    buft = ggml_backend_buffer_get_type(norm->buffer);
                }
            }
            buft_layers[buft].push_back({{il, -1}, buft});
        }
    }

    for (auto & [buft, layers] : buft_layers) {
        size_t n_tensors = 0;
        for (auto & [p, bt] : layers) {
            GGML_UNUSED(bt);
            const uint32_t il = p.first;
            if (model.arch != LLM_ARCH_QWEN4EXP || model.hparams.is_recurrent(il)) {
                n_tensors += 2;
            }
            if (model.arch == LLM_ARCH_QWEN4EXP && model.hparams.n_embd_ple_conv(il) > 0) {
                n_tensors += 1;
            }
        }

        // SSM state + qkv features, plus optional Qwen4Exp PLE rows.
        ggml_init_params params = {
            /*.mem_size   =*/ n_tensors * ggml_tensor_overhead(),
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
        };
        ggml_context * ctx = ggml_init(params);
        if (!ctx) {
            LLAMA_LOG_ERROR("%s: failed to create ggml context for per-step checkpoints\n", __func__);
            ckpt.release_per_step();
            return false;
        }

        for (auto & [p, bt] : layers) {
            auto [il, id] = p;
            const auto layout = model.hparams.recurrent_state_layout_for(il);
            if (model.arch == LLM_ARCH_QWEN4EXP && layout.has_ple && s_l[il]->extra != nullptr) {
                LLAMA_LOG_ERROR("%s: Qwen4Exp per-step checkpoints require an unsplit PLE state tensor (layer %u)\n",
                        __func__, il);
                ggml_free(ctx);
                ckpt.release_per_step();
                return false;
            }
            // SSM state: max_tokens * ssm_state_dim
            if (id < 0) {
                if (model.arch != LLM_ARCH_QWEN4EXP || model.hparams.is_recurrent(il)) {
                    if (max_tokens > 1) {
                        GGML_ASSERT(ckpt.per_step_ssm[il].empty());
                        GGML_ASSERT(ckpt.per_step_conv[il].empty());
                        ggml_tensor * t_ssm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t)(max_tokens - 1) * ssm_state_dim);
                        ggml_format_name(t_ssm, "per_step_ssm_l%d", il);
                        ckpt.per_step_ssm[il].push_back(t_ssm);
                    }

                    // Conv features (qkv_mixed): max_tokens * conv_dim
                    ggml_tensor * t_qkv = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t)max_tokens * conv_state_dim);
                    ggml_format_name(t_qkv, "per_step_qkv_l%d", il);
                    ckpt.per_step_conv[il].push_back(t_qkv);
                }
                if (model.arch == LLM_ARCH_QWEN4EXP && layout.has_ple) {
                    const int64_t ple_dim = layout.ple_width;
                    ckpt.per_step_ple_dim[il] = ple_dim;
                    ckpt.per_step_ple_offset[il] = layout.ple_offset;
                    auto t_rows = ggml_new_tensor_1d(ctx, GGML_TYPE_F32,
                            (int64_t)(max_tokens - 1) * ple_dim);
                    ggml_format_name(t_rows, "per_step_ple_l%d", il);
                    ckpt.per_step_ple[il].push_back(t_rows);
                }
            } else {
                auto split_sl = (ggml_split_tensor_t *)s_l[il]->extra;
                auto split_ssm_out = (const ggml_split_tensor_t *)model.layers[il].ssm_out->extra;
                GGML_ASSERT(split_ssm_out && split_ssm_out->splits[id]);
                auto split = split_ssm_out->splits[id];
                GGML_ASSERT(split->ne[0] % head_v_dim == 0);
                if (ckpt.per_step_ssm[il].empty()) {
                    ckpt.per_step_ssm [il].resize(split_sl->n_device, nullptr);
                    ckpt.per_step_conv[il].resize(split_sl->n_device, nullptr);
                } else {
                    GGML_ASSERT(int(ckpt.per_step_ssm[il].size()) == split_sl->n_device);
                    GGML_ASSERT(int(ckpt.per_step_conv[il].size()) == split_sl->n_device);
                    GGML_ASSERT(ckpt.per_step_ssm[il][id] == nullptr);
                    GGML_ASSERT(ckpt.per_step_conv[il][id] == nullptr);
                }
                int nv = split->ne[0] / head_v_dim; // number of heads handled by this device
                auto [this_conv_dim, this_ssm_dim] = model.hparams.n_embd_v_s_dims(nv);

                if (max_tokens > 1) {
                    auto t_ssm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t)(max_tokens - 1) * this_ssm_dim);
                    ggml_format_name(t_ssm, "per_step_ssm_l%d_%d", il, id);
                    ckpt.per_step_ssm[il][id] = t_ssm;
                }

                auto t_qkv = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t)max_tokens * this_conv_dim * (d_conv - 1));
                ggml_format_name(t_qkv, "per_step_qkv_l%d_%d", il, id);
                ckpt.per_step_conv[il][id] = t_qkv;
            }
        }

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (!buf) {
            LLAMA_LOG_ERROR("%s: failed to allocate buffer for per-step checkpoints\n", __func__);
            ggml_free(ctx);
            ckpt.release_per_step();
            return false;
        }
#ifndef GGML_NUMA_SHARD
        ggml_backend_buffer_clear(buf, 0);
#endif
        LLAMA_LOG_INFO("%s: %10s per-step buffer = %8.2f MiB (max_tokens=%d)\n", __func__,
                       ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf) / 1024.0 / 1024.0, max_tokens);
        ckpt.per_step_ctxs.push_back(ctx);
        ckpt.per_step_bufs.push_back(buf);
    }

    ckpt.per_step_max_allocated = max_tokens;
#ifdef GGML_NUMA_SHARD
    // bind before the first touch, then clear (the clear populates the pages on their node)
    const llama_ckpt_numa_plan numa_plan = llama_per_step_numa_bind(ckpt, model, max_tokens, n_threads, "alloc");
    for (ggml_backend_buffer_t b : ckpt.per_step_bufs) {
        ggml_backend_buffer_clear(b, 0);
    }
    llama_per_step_numa_report(numa_plan);
#endif
    return true;
}

static void restore_recurrent_cache_tensors(int step, uint32_t slot, ggml_backend_sched_t sched,
        size_t ssm_bytes, size_t conv_bytes,
        ggml_tensor * s_l, ggml_tensor * per_step_ssm, ggml_tensor * per_step_conv,
        std::unordered_set<ggml_backend_t> & backends_to_sync,
        std::vector<ggml_host_copy_range> * host_copies) {
    if (host_copies && s_l->buffer && per_step_ssm->buffer && per_step_conv->buffer &&
        ggml_backend_buffer_is_host(s_l->buffer) && ggml_backend_buffer_is_host(per_step_ssm->buffer) &&
        ggml_backend_buffer_is_host(per_step_conv->buffer)) {
        const size_t slot_off = slot * s_l->nb[1];
        host_copies->push_back({ (char *) s_l->data + slot_off + conv_bytes,
                                 (const char *) per_step_ssm->data + (size_t) step * ssm_bytes, ssm_bytes });
        host_copies->push_back({ (char *) s_l->data + slot_off,
                                 (const char *) per_step_conv->data + (size_t) step * conv_bytes, conv_bytes });
        return;
    }
    if (ggml_backend_buffer_is_host(s_l->buffer)) {
        auto backend = ggml_backend_sched_get_backend_from_buffer(sched, per_step_ssm->buffer);
        auto state = (char *)s_l->data + slot * s_l->nb[1];
        ggml_backend_tensor_get_async(backend, per_step_conv, state, step * conv_bytes, conv_bytes);
        ggml_backend_tensor_get_async(backend, per_step_ssm, state + conv_bytes, step * ssm_bytes, ssm_bytes);
        backends_to_sync.insert(backend);
        return;
    }
    auto dst_backend = ggml_backend_sched_get_tensor_backend(sched, s_l);
    auto dst = *s_l;
    const size_t slot_off = slot * dst.nb[1];
    dst.ne[0] = ssm_bytes/sizeof(float);
    dst.ne[1] = dst.ne[2] = dst.ne[3] = 1;
    dst.nb[1] = dst.nb[2] = dst.nb[3] = ssm_bytes + conv_bytes;
    dst.data  = (char *)s_l->data + slot_off + conv_bytes;
    auto src = dst;
    src.data = (char *)per_step_ssm->data + (size_t)step * ssm_bytes;
    ggml_backend_tensor_copy_async(dst_backend, dst_backend, &src, &dst);
    backends_to_sync.insert(dst_backend);

    dst.data  = (char *)s_l->data + slot_off;
    dst.ne[0] = conv_bytes/sizeof(float);
    src = dst;
    src.data = (char *)per_step_conv->data + (size_t)step * conv_bytes;
    ggml_backend_tensor_copy_async(dst_backend, dst_backend, &src, &dst);
}

bool llama_kv_cache::per_step_restore(ggml_backend_sched_t sched,llama_ckpt_data ckpt_type, int step, uint32_t slot) {
    auto & ckpt = llama_get_ckpt(ckpt_type);
    if (ckpt.per_step_ssm.empty() || ckpt.per_step_max_allocated <= 1 ||
            step < 0 || step >= ckpt.per_step_max_allocated - 1) {
        return false;
    }

    std::unordered_set<ggml_backend_t> backends_to_sync;
    // host-resident states are collected and copied at once, in parallel, after the loop
    std::vector<ggml_host_copy_range> host_copies;
    const uint32_t n_layer = (uint32_t) s_l.size();

    for (uint32_t il = 0; il < n_layer; ++il) {
        if (il >= ckpt.per_step_ple.size() || ckpt.per_step_ple[il].empty()) continue;

        ggml_tensor * state = s_l[il];
        ggml_tensor * snapshot = ckpt.per_step_ple[il].front();
        if (slot >= (uint32_t) state->ne[1]) return false;

        const int64_t ple_dim = ckpt.per_step_ple_dim[il];
        const size_t esz = ggml_element_size(state);
        const size_t slot_off = slot * state->nb[1] +
            (size_t) ckpt.per_step_ple_offset[il] * esz;
        ggml_tensor src = *snapshot;
        ggml_tensor dst = *state;
        src.data = (char *) snapshot->data +
            (size_t) step * ple_dim * esz;
        dst.data = (char *) state->data + slot_off;
        src.ne[0] = dst.ne[0] = ple_dim;
        src.ne[1] = dst.ne[1] = 1;
        src.ne[2] = dst.ne[2] = 1;
        src.ne[3] = dst.ne[3] = 1;
        src.nb[1] = src.nb[2] = src.nb[3] = (size_t) ple_dim * esz;
        dst.nb[1] = dst.nb[2] = dst.nb[3] = (size_t) ple_dim * esz;
        auto backend = ggml_backend_sched_get_tensor_backend(sched, state);
        if (backend == nullptr) {
            ggml_backend_tensor_copy(&src, &dst);
        } else {
            ggml_backend_tensor_copy_async(backend, backend, &src, &dst);
            backends_to_sync.insert(backend);
        }
    }

    for (uint32_t il = 0; il < n_layer; ++il) {
        if (s_l[il] == nullptr || il >= ckpt.per_step_ssm.size() ||
                ckpt.per_step_ssm[il].empty()) {
            continue;
        }

        auto & per_step_ssm = ckpt.per_step_ssm[il];
        auto & per_step_conv = ckpt.per_step_conv[il];
        if (!s_l[il]->extra) {
            if (slot >= (uint32_t) s_l[il]->ne[1]) return false;
            const size_t ssm_bytes = (size_t) per_step_ssm.front()->ne[0] /
                (size_t) (ckpt.per_step_max_allocated - 1) * sizeof(float);
            const size_t conv_bytes = (size_t) per_step_conv.front()->ne[0] /
                (size_t) ckpt.per_step_max_allocated * sizeof(float);
            restore_recurrent_cache_tensors(step, slot, sched, ssm_bytes, conv_bytes,
                s_l[il], per_step_ssm.front(), per_step_conv.front(),
                backends_to_sync, &host_copies);
        } else {
            auto split_sl = (const ggml_split_tensor_t *) s_l[il]->extra;
            for (int id = 0; id < split_sl->n_device; ++id) {
                if (!split_sl->splits[id]) continue;
                ggml_tensor * per_step_ssm_tensor = per_step_ssm[id];
                ggml_tensor * per_step_conv_tensor = per_step_conv[id];
                if (slot >= (uint32_t) split_sl->splits[id]->ne[1]) return false;
                const size_t ssm_bytes = (size_t) per_step_ssm_tensor->ne[0] /
                    (size_t) (ckpt.per_step_max_allocated - 1) * sizeof(float);
                const size_t conv_bytes = (size_t) per_step_conv_tensor->ne[0] /
                    (size_t) ckpt.per_step_max_allocated * sizeof(float);
                restore_recurrent_cache_tensors(step, slot, sched, ssm_bytes, conv_bytes,
                    split_sl->splits[id], (ggml_tensor *) per_step_ssm_tensor,
                    (ggml_tensor *) per_step_conv_tensor, backends_to_sync, nullptr);
            }
        }
    }

    // TODO: do we need to synchronize here?
    for (auto backend : backends_to_sync) {
        ggml_backend_synchronize(backend);
    }

    size_t host_bytes = 0;
    for (const auto & c : host_copies) host_bytes += c.bytes;
    if (host_bytes >= (1u << 20) && ggml_parallel_host_copy(host_copies.data(), (int) host_copies.size())) {
        host_copies.clear();
    }
    for (const auto & c : host_copies) {
        memcpy(c.dst, c.src, c.bytes);
    }

    return true;
}

static void llama_kv_cache_clear(struct llama_kv_cache & cache) {
    for (int32_t i = 0; i < (int32_t) cache.size; ++i) {
        cache.cells[i].pos = -1;
        cache.cells[i].tok = -1;
        cache.cells[i].src = i;
        cache.cells[i].seq_id.clear();
    }
    cache.head = 0;
    cache.used = 0;
    llama_kv_cache_used_max(cache);
    cache.cells_disordered = false;
    cache.head_swa     = cache.sink_rows;
    cache.pos_base_swa = 0;

    for (auto & buf : cache.bufs) {
        ggml_backend_buffer_clear(buf, 0);
    }
    llama_glm5next_kpool_forget_all(cache);
#ifdef GGML_NUMA_SHARD
    // the clear zeroes node 0's copy only
    llama_numa_resync_kv(cache, true);
#endif
}

static bool llama_kv_cache_seq_rm(
        struct llama_kv_cache & cache,
                 llama_seq_id   seq_id,
                    llama_pos   p0,
                    llama_pos   p1) {
    uint32_t new_head = cache.size;

    if (p0 < 0) p0 = 0;
    if (p1 < 0) p1 = std::numeric_limits<llama_pos>::max();

    // models like Mamba can't have a state partially erased
    if (cache.recurrent) {
        if (seq_id >= (int64_t) cache.size) {
            // could be fatal
            return false;
        }
        if (0 <= seq_id) {
            // partial intersection is invalid
            if ((0 < p0 && p0 <= cache.cells[seq_id].pos) || (0 < p1 && p1 <= cache.cells[seq_id].pos)) {
                return false;
            }
        } else {
            // seq_id is negative, then the range should include everything or nothing
            if (p0 != p1 && (p0 != 0 || p1 != std::numeric_limits<llama_pos>::max())) {
                return false;
            }
        }
    }

    // a compacted layer holds one contiguous range, so a refusal must leave the cache untouched
    bool      compact_apply = false;
    uint32_t  compact_head  = 0;
    llama_pos compact_base  = 0;
    // seq_id > 0 owns no compacted rows here (single-sequence arch), so it must not move the map
    if (cache.any_compacted() && seq_id <= 0 && p1 > p0) {
        const llama_pos cur_end = cache.pos_base_swa + (llama_pos) cache.live_swa();
        GGML_ASSERT((cache.live_swa() > 0 || cache.pos_base_swa == 0) &&
                "compacted window cannot be empty above position 0");
        if (p0 < cur_end && p1 > cache.pos_base_swa) {
            if (p1 < cur_end) {
                LLAMA_LOG_ERROR("%s: --swa-compress cannot remove the interior range [%d, %d): "
                        "compacted layers hold one contiguous range\n", __func__, p0, p1);
                return false;
            }
            if (p0 == 0) {
                compact_apply = true;
                compact_head  = cache.sink_rows;
                compact_base  = 0;
            } else if (cache.pos_base_swa == 0 ||
                       p0 >= cache.pos_base_swa + (llama_pos) cache.window_swa) {
                compact_apply = true;
                compact_head  = cache.sink_rows + (uint32_t) (p0 - cache.pos_base_swa);
                compact_base  = cache.pos_base_swa;
            } else {
                LLAMA_LOG_ERROR("%s: --swa-compress cannot rewind to position %d: the compacted "
                        "window starts at %d and would lose the %u positions before %d\n",
                        __func__, p0, cache.pos_base_swa, cache.window_swa, p0);
                return false;
            }
        }
    }

    const bool has_qnext_state = llama_kv_has_qnext_state_storage(cache);

    for (uint32_t i = 0; i < cache.used_max; ++i) {
        if (cache.cells[i].pos >= p0 && cache.cells[i].pos < p1) {
            if (seq_id < 0) {
                cache.cells[i].seq_id.clear();
            } else if (cache.cells[i].has_seq_id(seq_id)) {
                cache.cells[i].seq_id.erase(seq_id);
            } else {
                continue;
            }
            if (cache.cells[i].is_empty()) {
                // keep count of the number of used cells
                if (cache.cells[i].pos >= 0) cache.used--;

                cache.cells[i].pos = -1;
                if (has_qnext_state) {
                    cache.cells[i].src = i;
                }
                if (new_head == cache.size) new_head = i;
            }
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    if (new_head != cache.size && new_head < cache.head) cache.head = new_head;

    llama_kv_cache_used_max(cache);

    if (compact_apply) {
        cache.head_swa     = compact_head;
        cache.pos_base_swa = compact_base;
    }

    return true;
}

static void llama_kv_cache_seq_cp(
        struct llama_kv_cache & cache,
                 llama_seq_id   seq_id_src,
                 llama_seq_id   seq_id_dst,
                    llama_pos   p0,
                    llama_pos   p1) {
    if (p0 < 0) p0 = 0;
    if (p1 < 0) p1 = std::numeric_limits<llama_pos>::max();

    if (cache.recurrent) {
        if ((uint32_t) seq_id_dst < cache.size && (uint32_t) seq_id_src < cache.size) {
            seq_id_src = cache.cells[seq_id_src].src;
            GGML_ASSERT((uint32_t) seq_id_src < cache.size);
            // intent to "copy from"
            // supports copy chains thanks to taking the source of the source
            cache.cells[seq_id_dst].src = seq_id_src;

            // preserve the "keep or clear" status of the copied sequence
            if (cache.cells[seq_id_src].has_seq_id(seq_id_src)) {
                cache.cells[seq_id_dst].seq_id.insert(seq_id_dst);
            } else {
                cache.cells[seq_id_dst].seq_id.erase(seq_id_dst);
            }

            cache.do_copy = true;

            cache.cells[seq_id_dst].pos = cache.cells[seq_id_src].pos;
            cache.cells[seq_id_dst].tok = cache.cells[seq_id_src].tok;
        }
        return;
    }

    const bool has_qnext_state = llama_kv_has_qnext_state_storage(cache);
    if (has_qnext_state && !cache.s_l_direct_seq_cp &&
            llama_kv_qnext_seq_id_in_range(cache, seq_id_dst) &&
            llama_kv_qnext_seq_id_in_range(cache, seq_id_src) &&
            (uint32_t) seq_id_dst < cache.size &&
            (uint32_t) seq_id_src < cache.size) {
        seq_id_src = cache.cells[seq_id_src].src;
        GGML_ASSERT((uint32_t) seq_id_src < cache.size);

        cache.cells[seq_id_dst].src = seq_id_src;
        cache.do_copy = true;
    }

    // otherwise, this is the KV cache of a Transformer-like model

    cache.head = 0;

    for (uint32_t i = 0; i < cache.size; ++i) {
        if (cache.cells[i].has_seq_id(seq_id_src) && cache.cells[i].pos >= p0 && cache.cells[i].pos < p1) {
            cache.cells[i].seq_id.insert(seq_id_dst);
        }
    }
}

static void llama_kv_cache_seq_keep(struct llama_kv_cache & cache, llama_seq_id seq_id) {
    uint32_t new_head = cache.size;
    const bool has_qnext_state = llama_kv_has_qnext_state_storage(cache);

    for (uint32_t i = 0; i < cache.size; ++i) {
        if (!cache.cells[i].has_seq_id(seq_id)) {
            if (cache.cells[i].pos >= 0) cache.used--;
            cache.cells[i].pos = -1;
            if (has_qnext_state) {
                cache.cells[i].src = i;
            }
            cache.cells[i].seq_id.clear();
            if (new_head == cache.size) new_head = i;
        } else {
            cache.cells[i].seq_id.clear();
            cache.cells[i].seq_id.insert(seq_id);
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    if (new_head != cache.size && new_head < cache.head) cache.head = new_head;

    llama_kv_cache_used_max(cache);
}

static void llama_kv_cache_seq_add(
        struct llama_kv_cache & cache,
                 llama_seq_id   seq_id,
                    llama_pos   p0,
                    llama_pos   p1,
                    llama_pos   delta) {
    // position-strict caches (openPangu latent rows and indexer keys) cannot be
    // re-positioned: rope is baked into the cached k_pe rows and the side state is keyed
    // by absolute position. Fail loudly instead of corrupting.
    GGML_ASSERT(!cache.s_l_position_strict && "K-shift/context shift is not supported for this model's position-indexed KV cache");
    // a recurrent layer keeps an absolute-position history (conv window + SSM state) that a
    // cell shift cannot move; the common/server layers already refuse this, so only the raw C
    // API can get here
    GGML_ASSERT((!cache.conv_state_position_strict || cache.recurrent) &&
            "K-shift/context shift is not supported for the Mamba-2 recurrent state");
    // a compacted layer holds window rows rather than one row per context cell, so the cells this
    // would re-position do not describe it
    GGML_ASSERT(!cache.any_compacted() && "K-shift/context shift is not supported for a compacted KV cache (--swa-compress)");

    uint32_t new_head = cache.size;

    if (p0 < 0) p0 = 0;
    if (p1 < 0) p1 = std::numeric_limits<llama_pos>::max();
    // If there is no range then return early to avoid looping over the cache.
    if (p0 == p1) return;

    if (cache.recurrent) {
        // for Mamba-like models, only the pos needs to be shifted
        if (0 <= seq_id && seq_id < (int64_t) cache.size) {
            llama_kv_cell & cell = cache.cells[seq_id];
            if (cell.has_seq_id(seq_id) && p0 <= cell.pos && cell.pos < p1) {
                cell.pos += delta;
            }
        }
        return;
    }

    for (uint32_t i = 0; i < cache.size; ++i) {
        if (cache.cells[i].has_seq_id(seq_id) && cache.cells[i].pos >= p0 && cache.cells[i].pos < p1) {
            cache.has_shift = true;
            cache.cells_disordered = true;
            cache.cells[i].pos   += delta;
            cache.cells[i].delta += delta;

            if (cache.cells[i].pos < 0) {
                if (!cache.cells[i].is_empty()) {
                    cache.used--;
                }
                cache.cells[i].pos = -1;
                cache.cells[i].seq_id.clear();
                if (new_head == cache.size) {
                    new_head = i;
                }
            }
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    // Otherwise we just start the next search from the beginning.
    cache.head = new_head != cache.size ? new_head : 0;

    llama_kv_cache_used_max(cache);
}

static void llama_kv_cache_seq_div(
        struct llama_kv_cache & cache,
                 llama_seq_id   seq_id,
                    llama_pos   p0,
                    llama_pos   p1,
                          int   d) {
    // see llama_kv_cache_seq_add: position-strict caches cannot be re-positioned
    GGML_ASSERT(!cache.s_l_position_strict && "self-extend/position division is not supported for this model's position-indexed KV cache");
    GGML_ASSERT(!cache.any_compacted() && "self-extend/position division is not supported for a compacted KV cache (--swa-compress)");

    if (p0 < 0) p0 = 0;
    if (p1 < 0) p1 = std::numeric_limits<llama_pos>::max();
    // If there is no range then return early to avoid looping over the cache.
    if (p0 == p1) return;

    if (cache.recurrent) {
        // for Mamba-like models, only the pos needs to be changed
        if (0 <= seq_id && seq_id < (int64_t) cache.size) {
            llama_kv_cell & cell = cache.cells[seq_id];
            if (cell.has_seq_id(seq_id) && p0 <= cell.pos && cell.pos < p1) {
                cell.pos /= d;
            }
        }
        return;
    }

    for (uint32_t i = 0; i < cache.size; ++i) {
        if (cache.cells[i].has_seq_id(seq_id) && cache.cells[i].pos >= p0 && cache.cells[i].pos < p1) {
            cache.has_shift = true;

            {
                llama_pos p_old = cache.cells[i].pos;
                cache.cells[i].pos   /= d;
                cache.cells[i].delta += cache.cells[i].pos - p_old;
            }
        }
    }
}

static llama_pos llama_kv_cache_seq_pos_max(const struct llama_kv_cache & cache, llama_seq_id seq_id) {
    llama_pos result = 0;

    for (uint32_t i = 0; i < cache.used_max; ++i) {
        if (cache.cells[i].has_seq_id(seq_id)) {
            result = std::max(result, cache.cells[i].pos);
        }
    }

    return result;
}

static llama_pos llama_kv_cache_seq_pos_min(const struct llama_kv_cache & cache, llama_seq_id seq_id) {
    llama_pos result = -1;

    for (uint32_t i = 0; i < cache.size; ++i) {
        if (cache.cells[i].has_seq_id(seq_id)) {
            result = cache.cells[i].pos;
            break;
        }
    }

    return result;
}

static void llama_kv_cache_defrag(struct llama_kv_cache & cache) {
    if (cache.s_l_position_strict) {
        // defrag moves cells, which would break the cell-index == position mapping the
        // openPangu indexer cache relies on; skipping is safe (defrag is an optimization)
        LLAMA_LOG_WARN("%s: defrag is not supported for this model's position-indexed KV cache - skipping\n", __func__);
        return;
    }
    if (cache.any_compacted()) {
        // defrag moves rows by cell index; a compacted layer has no per-cell rows
        LLAMA_LOG_WARN("%s: defrag is not supported for a compacted KV cache (--swa-compress) - skipping\n", __func__);
        return;
    }
    cache.do_defrag = true;
}

//
// model loading and saving
//

//
// load LLaMA models
//

void llm_load_arch(llama_model_loader & ml, llama_model & model) {
    model.arch = ml.get_arch();
    if (model.arch == LLM_ARCH_UNKNOWN) {
        if (ml.get_arch_name() == "inkling2") {
            throw std::runtime_error("non-loop inkling2 is unsupported: missing inkling2.loop.core_start for Inkling 2 Mini");
        }
        throw std::runtime_error("unknown model architecture: '" + ml.get_arch_name() + "'");
    }
}

static void llm_load_print_meta(llama_model_loader & ml, llama_model & model) {
    const auto & hparams = model.hparams;
    const auto & vocab   = model.vocab;

    const char * rope_scaling_type = hparams.rope_scaling_type_name(hparams.rope_scaling_type_train);

    auto print_f = [](const std::function<uint32_t(uint32_t)> & f, uint32_t n) {
        bool is_var = false;

        std::vector<uint32_t> v;
        for (uint32_t i = 0; i < n; ++i) {
            v.push_back(f(i));
            if (v[i] != v[0]) {
                is_var = true;
            }
        }

        std::stringstream ss;

        if (is_var) {
            ss << "[";
            for (uint32_t i = 0; i < n; ++i) {
                ss << v[i];
                if (i < n - 1) {
                    ss << ", ";
                }
            }
            ss << "]";
        } else {
            ss << v[0];
        }

        return ss.str();
    };

    // hparams
    LLAMA_LOG_INFO("%s: format           = %s\n",     __func__, llama_file_version_name(ml.fver));
    LLAMA_LOG_INFO("%s: arch             = %s\n",     __func__, llama_model_arch_name(model.arch));

    if (!hparams.vocab_only) {
        LLAMA_LOG_INFO("%s: n_ctx_train      = %u\n",     __func__, hparams.n_ctx_train);
        LLAMA_LOG_INFO("%s: n_embd           = %u\n",     __func__, hparams.n_embd);
        LLAMA_LOG_INFO("%s: n_layer          = %u\n",     __func__, hparams.n_layer);
        LLAMA_LOG_INFO("%s: n_head           = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_head(il);    }, hparams.n_layer).c_str());
        LLAMA_LOG_INFO("%s: n_head_kv        = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_head_kv(il); }, hparams.n_layer).c_str());
        LLAMA_LOG_INFO("%s: n_rot            = %u\n",     __func__, hparams.n_rot);
        LLAMA_LOG_INFO("%s: n_swa            = %u\n",     __func__, hparams.n_swa);
        LLAMA_LOG_INFO("%s: n_swa_pattern    = %u\n",     __func__, hparams.n_swa_pattern);
        LLAMA_LOG_INFO("%s: n_embd_head_k    = %u\n",     __func__, hparams.n_embd_head_k(0));
        LLAMA_LOG_INFO("%s: n_embd_head_v    = %u\n",     __func__, hparams.n_embd_head_v(0));
        LLAMA_LOG_INFO("%s: n_gqa            = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_gqa(il);        }, hparams.n_layer).c_str());
        LLAMA_LOG_INFO("%s: n_embd_k_gqa     = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_embd_k_gqa(il); }, hparams.n_layer).c_str());
        LLAMA_LOG_INFO("%s: n_embd_v_gqa     = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_embd_v_gqa(il); }, hparams.n_layer).c_str());
        LLAMA_LOG_INFO("%s: f_norm_eps       = %.1e\n",   __func__, hparams.f_norm_eps);
        LLAMA_LOG_INFO("%s: f_norm_rms_eps   = %.1e\n",   __func__, hparams.f_norm_rms_eps);
        LLAMA_LOG_INFO("%s: f_clamp_kqv      = %.1e\n",   __func__, hparams.f_clamp_kqv);
        LLAMA_LOG_INFO("%s: f_max_alibi_bias = %.1e\n",   __func__, hparams.f_max_alibi_bias);
        LLAMA_LOG_INFO("%s: f_logit_scale    = %.1e\n",   __func__, hparams.f_logit_scale);
        LLAMA_LOG_INFO("%s: n_ff             = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_ff(il); }, hparams.n_layer).c_str());
        LLAMA_LOG_INFO("%s: n_expert         = %u\n",     __func__, hparams.n_expert);
        LLAMA_LOG_INFO("%s: n_expert_used    = %u\n",     __func__, hparams.n_expert_used);
        LLAMA_LOG_INFO("%s: causal attn      = %d\n",     __func__, hparams.causal_attn);
        LLAMA_LOG_INFO("%s: pooling type     = %d\n",     __func__, hparams.pooling_type);
        LLAMA_LOG_INFO("%s: rope type        = %d\n",     __func__, hparams.rope_type);
        LLAMA_LOG_INFO("%s: rope scaling     = %s\n",     __func__, rope_scaling_type);
        LLAMA_LOG_INFO("%s: freq_base_train  = %.1f\n",   __func__, hparams.rope_freq_base_train);
        LLAMA_LOG_INFO("%s: freq_scale_train = %g\n",     __func__, hparams.rope_freq_scale_train);
        LLAMA_LOG_INFO("%s: n_ctx_orig_yarn  = %u\n",     __func__, hparams.n_ctx_orig_yarn);
        LLAMA_LOG_INFO("%s: rope_finetuned   = %s\n",     __func__, hparams.rope_finetuned ? "yes" : "unknown");
        // MRoPE (Multi-axis Rotary Position Embedding) sections
        if (const auto & s = hparams.rope_sections; s[0] || s[1] || s[2] || s[3]) {
            LLAMA_LOG_INFO("%s: mrope sections   = [%d, %d, %d, %d]\n", __func__, s[0], s[1], s[2], s[3]);
        }
        LLAMA_LOG_INFO("%s: ssm_d_conv       = %u\n",     __func__, hparams.ssm_d_conv);
        LLAMA_LOG_INFO("%s: ssm_d_inner      = %u\n",     __func__, hparams.ssm_d_inner);
        LLAMA_LOG_INFO("%s: ssm_d_state      = %u\n",     __func__, hparams.ssm_d_state);
        LLAMA_LOG_INFO("%s: ssm_dt_rank      = %u\n",     __func__, hparams.ssm_dt_rank);
        LLAMA_LOG_INFO("%s: ssm_n_group      = %u\n",     __func__, hparams.ssm_n_group);
    }

    LLAMA_LOG_INFO("%s: model type       = %s\n",     __func__, llama_model_type_name(model.type));
    LLAMA_LOG_INFO("%s: model ftype      = %s\n",     __func__, llama_model_ftype_name(model.ftype).c_str());
    if (ml.n_elements >= 1e12) {
        LLAMA_LOG_INFO("%s: model params     = %.3f T\n", __func__, ml.n_elements*1e-12);
    } else if (ml.n_elements >= 1e9) {
        LLAMA_LOG_INFO("%s: model params     = %.3f B\n", __func__, ml.n_elements*1e-9);
    } else if (ml.n_elements >= 1e6) {
        LLAMA_LOG_INFO("%s: model params     = %.3f M\n", __func__, ml.n_elements*1e-6);
    } else {
        LLAMA_LOG_INFO("%s: model params     = %.3f K\n", __func__, ml.n_elements*1e-3);
    }
    if (ml.n_bytes < GiB) {
        LLAMA_LOG_INFO("%s: model size       = %.3f MiB (%.3f BPW) \n", __func__, ml.n_bytes/1024.0/1024.0,        ml.n_bytes*8.0/ml.n_elements);
    } else {
        LLAMA_LOG_INFO("%s: model size       = %.3f GiB (%.3f BPW) \n", __func__, ml.n_bytes/1024.0/1024.0/1024.0, ml.n_bytes*8.0/ml.n_elements);
    }
    {
        auto n_bytes = ml.n_bytes;
        auto n_elements = ml.n_elements;
        auto meta_tke = ml.get_tensor_meta("token_embd.weight");
        auto meta_out = ml.get_tensor_meta("output.weight");
        if (meta_tke && meta_out) {
            n_bytes -= ggml_nbytes(meta_tke);
            n_elements -= ggml_nelements(meta_tke);
            n_bytes -= ggml_nbytes(meta_out);
            n_elements -= ggml_nelements(meta_out);
            if (n_bytes < GiB) {
                LLAMA_LOG_INFO("%s: repeating layers = %.3f MiB (%.3f BPW", __func__, n_bytes/1024.0/1024.0,        n_bytes*8.0/n_elements);
            } else {
                LLAMA_LOG_INFO("%s: repeating layers = %.3f GiB (%.3f BPW", __func__, n_bytes/1024.0/1024.0/1024.0, n_bytes*8.0/n_elements);
            }
            if (ml.n_elements >= 1e9) {
                LLAMA_LOG_INFO(", %.3f B parameters)\n", n_elements*1e-9);
            } else {
                LLAMA_LOG_INFO(", %.3f M parameters)\n", n_elements*1e-6);
            }
        }
    }

    // general kv
    LLAMA_LOG_INFO("%s: general.name     = %s\n",    __func__, model.name.c_str());

    if (model.is_mla_model()) {
        LLAMA_LOG_INFO("%s: n_layer_dense_lead   = %d\n",     __func__, hparams.n_layer_dense_lead);
        LLAMA_LOG_INFO("%s: n_lora_q             = %d\n",     __func__, hparams.n_lora_q);
        LLAMA_LOG_INFO("%s: n_lora_kv            = %d\n",     __func__, hparams.n_lora_kv);
        LLAMA_LOG_INFO("%s: n_ff_exp             = %d\n",     __func__, hparams.n_ff_exp);
        LLAMA_LOG_INFO("%s: n_expert_shared      = %d\n",     __func__, hparams.n_expert_shared);
        LLAMA_LOG_INFO("%s: expert_weights_scale = %.1f\n",   __func__, hparams.expert_weights_scale);
        LLAMA_LOG_INFO("%s: expert_weights_norm  = %d\n",     __func__, hparams.expert_weights_norm);
        LLAMA_LOG_INFO("%s: expert_gating_func   = %s\n",     __func__, llama_expert_gating_func_name((enum llm_expert_gating_func_type) hparams.expert_gating_func));
        LLAMA_LOG_INFO("%s: rope_yarn_log_mul    = %.4f\n",   __func__, hparams.rope_yarn_log_mul);
    }

    if (model.arch == LLM_ARCH_QWEN2MOE || model.arch == LLM_ARCH_FLINT) {
        LLAMA_LOG_INFO("%s: n_layer_dense_lead = %d\n",   __func__, hparams.n_layer_dense_lead);
        LLAMA_LOG_INFO("%s: n_ff_exp         = %d\n",     __func__, hparams.n_ff_exp);
        LLAMA_LOG_INFO("%s: n_ff_shexp       = %d\n",     __func__, hparams.n_ff_shexp);
        LLAMA_LOG_INFO("%s: expert_weights_norm  = %d\n", __func__, hparams.expert_weights_norm);
        LLAMA_LOG_INFO("%s: expert_weights_scale = %.1f\n", __func__, hparams.expert_weights_scale);
    }

    if (model.arch == LLM_ARCH_QWEN3MOE || model.arch == LLM_ARCH_OPENAI_MOE || model.arch == LLM_ARCH_QWEN3VLMOE) {
        LLAMA_LOG_INFO("%s: n_ff_exp         = %d\n",     __func__, hparams.n_ff_exp);
    }

    if (model.arch == LLM_ARCH_LFM2 || model.arch == LLM_ARCH_LFM2MOE || model.arch == LLM_ARCH_LFM3) {
        LLAMA_LOG_INFO("%s: shortconv_l_cache    = %d\n",     __func__, hparams.n_shortconv_l_cache);
    }

    if (model.arch == LLM_ARCH_LFM2MOE) {
        LLAMA_LOG_INFO("%s: n_layer_dense_lead   = %d\n",     __func__, hparams.n_layer_dense_lead);
        LLAMA_LOG_INFO("%s: n_ff_exp             = %d\n",     __func__, hparams.n_ff_exp);
        LLAMA_LOG_INFO("%s: expert_weights_norm  = %d\n",     __func__, hparams.expert_weights_norm);
        LLAMA_LOG_INFO("%s: expert_weights_scale = %.1f\n",   __func__, hparams.expert_weights_scale);
        LLAMA_LOG_INFO("%s: expert_gating_func   = %s\n",     __func__, llama_expert_gating_func_name((enum llm_expert_gating_func_type) hparams.expert_gating_func));
    }

    if (model.arch == LLM_ARCH_GRANITE || model.arch == LLM_ARCH_GRANITE_MOE) {
        LLAMA_LOG_INFO("%s: f_embedding_scale = %f\n", __func__, hparams.f_embedding_scale);
        LLAMA_LOG_INFO("%s: f_residual_scale  = %f\n", __func__, hparams.f_residual_scale);
        LLAMA_LOG_INFO("%s: f_attention_scale = %f\n", __func__, hparams.f_attention_scale);
    }

    if (model.arch == LLM_ARCH_MINICPM5_MOE) {
        LLAMA_LOG_INFO("%s: n_layer_dense_lead   = %d\n",     __func__, hparams.n_layer_dense_lead);
        LLAMA_LOG_INFO("%s: n_ff_exp             = %d\n",     __func__, hparams.n_ff_exp);
        LLAMA_LOG_INFO("%s: n_ff_shexp           = %d\n",     __func__, hparams.n_ff_shexp);
        LLAMA_LOG_INFO("%s: n_expert_shared      = %d\n",     __func__, hparams.n_expert_shared);
        LLAMA_LOG_INFO("%s: expert_weights_scale = %.1f\n",   __func__, hparams.expert_weights_scale);
        LLAMA_LOG_INFO("%s: expert_weights_norm  = %d\n",     __func__, hparams.expert_weights_norm);
        LLAMA_LOG_INFO("%s: expert_gating_func   = %s\n",     __func__, llama_expert_gating_func_name((llm_expert_gating_func_type) hparams.expert_gating_func));
    }

    if (model.arch == LLM_ARCH_BAILINGMOE2 || model.arch == LLM_ARCH_BAILINGMOE3) {
        LLAMA_LOG_INFO("%s: n_layer_dense_lead   = %d\n",     __func__, hparams.n_layer_dense_lead);
        LLAMA_LOG_INFO("%s: n_ff_exp             = %d\n",     __func__, hparams.n_ff_exp);
        LLAMA_LOG_INFO("%s: n_ff_shexp           = %d\n",     __func__, hparams.n_ff_shexp);
        LLAMA_LOG_INFO("%s: n_expert_shared      = %d\n",     __func__, hparams.n_expert_shared);
        LLAMA_LOG_INFO("%s: n_expert_groups      = %d\n",     __func__, hparams.n_expert_groups);
        LLAMA_LOG_INFO("%s: n_group_used         = %d\n",     __func__, hparams.n_group_used);
        LLAMA_LOG_INFO("%s: expert_weights_scale = %.1f\n",   __func__, hparams.expert_weights_scale);
        LLAMA_LOG_INFO("%s: expert_weights_norm  = %d\n",     __func__, hparams.expert_weights_norm);
        LLAMA_LOG_INFO("%s: expert_gating_func   = %s\n",     __func__, llama_expert_gating_func_name((llm_expert_gating_func_type) hparams.expert_gating_func));
        LLAMA_LOG_INFO("%s: nextn_predict_layers = %d\n",     __func__, hparams.nextn_predict_layers);
    }

    if (model.arch == LLM_ARCH_GLM5NEXT) {
        LLAMA_LOG_INFO("%s: kda_gate_lower_bound   = %f\n", __func__, hparams.kda_gate_lower_bound);
        LLAMA_LOG_INFO("%s: hyper_connection.count = %u\n", __func__, hparams.dsv4_hc_mult);
        LLAMA_LOG_INFO("%s: sinkhorn_iterations    = %u\n", __func__, hparams.dsv4_hc_sinkhorn_iters);
        LLAMA_LOG_INFO("%s: indexer_n_head         = %u\n", __func__, hparams.indexer_n_head);
        LLAMA_LOG_INFO("%s: indexer_head_size      = %u\n", __func__, hparams.indexer_head_size);
        LLAMA_LOG_INFO("%s: indexer_top_k          = %u\n", __func__, hparams.indexer_top_k);
        LLAMA_LOG_INFO("%s: indexer_block_size     = %u\n", __func__, hparams.indexer_block_size);
        LLAMA_LOG_INFO("%s: nextn_predict_layers   = %d\n", __func__, hparams.nextn_predict_layers);
    }

    vocab.print_info();

}

static void llm_requantize_output_tensor(llama_model & model, ggml_type new_type) {
    if (new_type == GGML_TYPE_COUNT || !model.output) return;
    if (model.output_mtp && model.output_mtp != model.output) {
        LLAMA_LOG_WARN("%s: MTP output tensor is already present => not requantizing\n", __func__);
        return;
    }
    if (model.output->type == new_type) {
        LLAMA_LOG_WARN("%s: output tensor is already of type %s => not requantizing\n", __func__, ggml_type_name(new_type));
    }
    auto [other_type, n_interleaved] = interleaved_properties(new_type);
    if (model.output->ne[1] % n_interleaved != 0) {
        LLAMA_LOG_WARN("%s: number of rows %ld is not a multiple of %d row interleaving for %s\n", __func__,
                model.output->ne[1], n_interleaved, ggml_type_name(new_type));
        LLAMA_LOG_WARN("%s: using %s instead of %s\n", __func__, ggml_type_name(other_type), ggml_type_name(new_type));
        new_type = other_type;
        n_interleaved = 1;
    }
    auto nbytes_orig = ggml_nbytes(model.output);
    auto row_size    = ggml_row_size(new_type, model.output->ne[0]);
    auto nbytes_new  = row_size*ggml_nrows(model.output);
    if (nbytes_new >= nbytes_orig) {
        LLAMA_LOG_WARN("%s: if requantized to %s the output tensor size would be %zu, which is >= the current size %zu => not requantizing\n", __func__, ggml_type_name(new_type), nbytes_new, nbytes_orig);
        return;
    }

    LLAMA_LOG_INFO("====== Creating extra output tensor of type %s for MTP usage. Additional memory required is %.2f MiB\n",
            ggml_type_name(new_type), nbytes_new/1024./1024.);

    bool is_host = ggml_backend_buffer_is_host(model.output->buffer);

    auto tensor_data = model.output->data;
    std::vector<char> tensor_data_buf;
    if (!is_host) {
        tensor_data_buf.resize(nbytes_orig);
        ggml_backend_tensor_get(model.output, tensor_data_buf.data(), 0, nbytes_orig);
        tensor_data = tensor_data_buf.data();
    }

    auto tt_new  = ggml_internal_get_type_traits(new_type);
    auto new_output = std::make_unique<ggml_tensor>(*model.output);
    new_output->type = new_type;
    new_output->nb[0] = tt_new.type_size;
    new_output->nb[1] = row_size;
    new_output->nb[2] = new_output->nb[1] * new_output->ne[1];
    new_output->nb[3] = new_output->nb[2] * new_output->ne[2];
    GGML_ASSERT(ggml_nbytes(new_output.get()) == nbytes_new);
    new_output->buffer = ggml_backend_buft_alloc_buffer(ggml_backend_buffer_get_type(model.output->buffer), nbytes_new);
    if (new_output->buffer == nullptr) {
        LLAMA_LOG_WARN("%s: failed to allocate %zu bytes for the extra output tensor => not requantizing\n", __func__, nbytes_new);
        return;
    }
    model.bufs.push_back(new_output->buffer);
    new_output->data   = ggml_backend_buffer_get_base(new_output->buffer);
    new_output->op     = GGML_OP_NONE;
    for (int j = 0; j < GGML_MAX_SRC; ++j) new_output->src[j] = nullptr;
    ggml_set_name(new_output.get(), "output_extra.weight");
    ggml_backend_buffer_set_usage(new_output->buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::vector<char> new_data_buf;
    char * new_data = (char *)new_output->data;
    if (!is_host) {
        new_data_buf.resize(nbytes_new);
        new_data = new_data_buf.data();
    }

    int nthread = std::max<int>(1, std::thread::hardware_concurrency()/2);

    auto compute = [t = model.output, tensor_data, new_data, nthread, new_type, n_interleaved] (int ith) {
        std::vector<float> work(t->ne[0]*n_interleaved);
        auto tt_orig = ggml_internal_get_type_traits(t->type);
        auto tt_new  = ggml_internal_get_type_traits(new_type);
        iqk_quantize_any(int(t->type), int(new_type),
                t->ne[0], t->ne[1], t->ne[2], t->ne[3],
                t->nb[0], t->nb[1], t->nb[2], t->nb[3],
                tensor_data, new_data, work.data(), tt_orig.to_float, tt_new.from_float, n_interleaved, ith, nthread);
    };
    std::vector<std::thread> workers(nthread-1);
    for (int it = 0; it < nthread-1; ++it) workers[it] = std::thread(compute, it);
    compute(nthread-1);
    for (auto & w : workers) w.join();

    if (!is_host) {
        ggml_backend_tensor_set(new_output.get(), new_data, 0, nbytes_new);
    }

    model.output_mtp_ptr = std::move(new_output);
    model.output_mtp     = model.output_mtp_ptr.get();

}

// Compute the combined wkv_b tensor of one layer from the current wk_b/wv_b
// tensor data, on the CPU. Non-host source tensors are staged through
// wk_buffer/wv_buffer; intermediate and final results live in tmp_buffer, so
// the returned tensor (data pointing into tmp_buffer) is only valid until the
// buffers are reused, and only its type/shape/data may be used: its src chain
// and the populated graph reference stack locals of this function, so do not
// walk the srcs or recompute the graph — clear it with ggml_graph_clear before
// reuse. ctx/graph must be able to hold the ~8 nodes of the derivation.
// Returns null if the graph computation fails.
static ggml_tensor * llm_compute_wkv_b(ggml_context * ctx, ggml_cgraph * graph,
        const ggml_tensor * wk_b_src, const ggml_tensor * wv_b_src,
        std::vector<char> & wk_buffer, std::vector<char> & wv_buffer,
        std::vector<char> & tmp_buffer, std::vector<uint8_t> & work_data) {
    auto wk_b = *wk_b_src;
    auto wv_b = *wv_b_src;
    wk_b.extra = nullptr;
    wv_b.extra = nullptr;
    if (!ggml_backend_buffer_is_host(wk_b_src->buffer)) {
        auto nbytes = ggml_nbytes(wk_b_src);
        if (wk_buffer.size() < nbytes) wk_buffer.resize(nbytes);
        ggml_backend_tensor_get(wk_b_src, wk_buffer.data(), 0, nbytes);
        wk_b.data = wk_buffer.data();
    }
    if (!ggml_backend_buffer_is_host(wv_b_src->buffer)) {
        auto nbytes = ggml_nbytes(wv_b_src);
        if (wv_buffer.size() < nbytes) wv_buffer.resize(nbytes);
        ggml_backend_tensor_get(wv_b_src, wv_buffer.data(), 0, nbytes);
        wv_b.data = wv_buffer.data();
    }

    auto n_wk = ggml_nelements(&wk_b);
    auto n_wv = ggml_nelements(&wv_b);

    size_t tot_size = 0;
    if (wk_b.type != GGML_TYPE_F32) {
        tot_size += n_wk*sizeof(float);
    }
    tot_size += n_wk*sizeof(float); // ggml_cont(ctx, ggml_transpose(ctx, wk_b_used));
    if (wv_b.type != GGML_TYPE_F32) {
        tot_size += n_wv*sizeof(float);
    }
    tot_size += (n_wk + n_wv)*sizeof(float); // ggml_concat(ctx, wk_b_transposed, wv_b_used, 0);
    tot_size += (n_wk + n_wv)*sizeof(float); // ggml_cast(ctx, wkv_b_f32, new_type);

    if (tmp_buffer.size() < tot_size) tmp_buffer.resize(tot_size);

    auto ptr = tmp_buffer.data();

    auto wk_b_used = &wk_b;
    if (wk_b.type != GGML_TYPE_F32) {
        wk_b_used = ggml_cast(ctx, &wk_b, GGML_TYPE_F32);
        wk_b_used->data = ptr;
        ptr += ggml_nbytes(wk_b_used);
    }
    auto wk_b_transposed = ggml_cont(ctx, ggml_transpose(ctx, wk_b_used));
    wk_b_transposed->data = ptr;
    ptr += ggml_nbytes(wk_b_transposed);

    auto wv_b_used = &wv_b;
    if (wv_b.type != GGML_TYPE_F32) {
        wv_b_used = ggml_cast(ctx, &wv_b, GGML_TYPE_F32);
        wv_b_used->data = ptr;
        ptr += ggml_nbytes(wv_b_used);
    }

    auto wkv_b_f32_3d = ggml_concat(ctx, wk_b_transposed, wv_b_used, 1);
    wkv_b_f32_3d->data = ptr;
    ptr += ggml_nbytes(wkv_b_f32_3d);

    auto wkv_b_f32 = ggml_view_2d(ctx, wkv_b_f32_3d, wkv_b_f32_3d->ne[0], wkv_b_f32_3d->ne[1]*wkv_b_f32_3d->ne[2],
            wkv_b_f32_3d->nb[1], 0);

    auto new_type = wk_b.type == GGML_TYPE_BF16 && wv_b.type == GGML_TYPE_BF16 ? GGML_TYPE_BF16
                  : wk_b.type == GGML_TYPE_F16  && wv_b.type == GGML_TYPE_F16  ? GGML_TYPE_F16
                  : GGML_TYPE_Q8_0;

    auto wkv_b = ggml_cast(ctx, wkv_b_f32, new_type);
    wkv_b->data = ptr;
    ptr += ggml_nbytes(wkv_b);

    ggml_build_forward_expand(graph, wkv_b);

    auto plan = ggml_graph_plan(graph, std::thread::hardware_concurrency()/2);
    if (plan.work_size > work_data.size()) work_data.resize(plan.work_size);
    plan.work_data = work_data.data();

    auto status = ggml_graph_compute(graph, &plan);
    if (status != GGML_STATUS_SUCCESS) return nullptr;

    return wkv_b;
}

static void llm_prepare_mla(llama_model & model, int mla) {
    if (!model.is_mla_model()) return;
    const auto& hparams = model.hparams;
    const int n_layer = model.layers.size();
    int n_to_compute = 0;
    for (auto& l : model.layers) {
        // layers without attention weights (e.g. NextN/MTP heads whose tensors were
        // skipped at load) have nothing to derive from
        if (!l.wk_b && l.wkv_b) ++n_to_compute;
    }
    if (mla > 0 && n_to_compute > 0) {
        for (auto & l : model.layers) {
            if (!l.wk_b && l.wkv_b && model.nt_exact_cols(l.wkv_b)) {
                throw std::runtime_error(format("%s has NT exact columns; wk_b and wv_b cannot be derived from it (use -mla 0)", ggml_get_name(l.wkv_b)));
            }
        }
        // Prepare wk_b tensors to enable MLA usage also for model files that do not include
        // the wk_b tensors (because, e.g., they were converted using mainline llama.cpp)
        // We do it here because otherwise wkv_b may get run-time-repacked, which will make
        // preparation of wk_b impossible. It also has the benefit that wk_b will get automatically
        // run-time repacked if the rtr option is set. The downside is that we will prepare wk_b
        // even if it is not needed (because MLA is not being used). If we wanted to avoid
        // computing wk_b from wkv_b if not needed, we would need to propagate the context parameters
        // to the model loading function. On the other hand, in some hypothetical bright future,
        // where we are able to use the optimum settings for the computation, which for DeepSeekV3/R1/Lite
        // is no MLA + FA for prompt processing, and MLA + FA for token generation, it would be useful
        // to change the MLA setting on the fly, depending on context. In that case, having prepared
        // the MLA tensors here is the right ting to do^TM.
        const uint32_t n_embd_head_qk_nope = hparams.n_embd_head_k(0) - hparams.n_rot;
        const uint32_t kv_lora_rank = hparams.n_lora_kv;
        const int32_t n_embd_head_v = hparams.n_embd_head_v(0);
        const int32_t n_head        = hparams.n_head(0);
        std::vector<uint8_t> work_data;
        LLAMA_LOG_INFO("============ %s: need to compute %d wk_b/wv_b tensors\n", __func__, n_to_compute);
        for (int il = 1; il < n_layer; ++il) {
            // Somehow the number of heads is being defined as being per layer. Not sure why this is the
            // case, but for now we do not support strange models that have different numbers of heads
            // in different model layers.
            if ((int)hparams.n_head(il) != n_head) throw std::runtime_error("Unsupported configuration");
        }
        size_t max_wkv_size = 0;
        size_t max_wk_size = 0;
        for (auto& l : model.layers) {
            if (!l.wk_b && l.wkv_b) {
                auto new_type = ggml_is_quantized(l.wkv_b->type) ? GGML_TYPE_Q8_0 : l.wkv_b->type;
                auto size = ggml_row_size(new_type, n_embd_head_qk_nope)*kv_lora_rank*n_head;
                max_wk_size = std::max(max_wk_size, size);
                if (!ggml_backend_buffer_is_host(l.wkv_b->buffer)) {
                    max_wkv_size = std::max(max_wkv_size, ggml_nbytes(l.wkv_b));
                }
            }
        }
        // tensor_data layout: [wk_b_f32 | wk_b_f32_t | wk_b | wk_b_pp]. wk_b_pp slot is only
        // populated under -sm graph/attn (pp_opt-favoring layout); allocated unconditionally
        // for simplicity (one max_wk_size buffer).
        auto context_size = 2*max_wk_size + 2*n_embd_head_qk_nope*kv_lora_rank*n_head*sizeof(float);
        context_size *= 2; // just in case;
        std::vector<uint8_t> wkv_buffer;
        if (max_wkv_size > 0) wkv_buffer.resize(max_wkv_size);
        // So, transposing tensors and then making them contiguous as needed for wk_b may or may not
        // be supported on all backends. Hence, to be sure that the preparation of wk_b will
        // work correctly, we do it on the CPU backend. We then copy the resulting tensor data to
        // the bacikend where wkv_b is stored.
        ggml_init_params params{context_size, nullptr, true};
        auto ctx = ggml_init(params);
        auto graph = ggml_new_graph_custom(ctx, 8, false);
        std::vector<uint8_t> tensor_data(2*n_embd_head_qk_nope*kv_lora_rank*n_head*sizeof(float) + 2*max_wk_size);
        for (int il = 0; il < n_layer; ++il) {
            auto& l = model.layers[il];
            if (l.wk_b || !l.wkv_b) continue;
            auto wkv_b = *l.wkv_b;
            if (!ggml_backend_buffer_is_host(l.wkv_b->buffer)) {
                ggml_backend_tensor_get(l.wkv_b, wkv_buffer.data(), 0, ggml_nbytes(l.wkv_b));
                wkv_b.data = wkv_buffer.data();
            }
            auto wk_b_view = ggml_view_3d(ctx, &wkv_b, kv_lora_rank, n_embd_head_qk_nope, n_head,
                    l.wkv_b->nb[1], l.wkv_b->nb[1]*(n_embd_head_qk_nope + n_embd_head_v), 0);
            auto wk_b_f32 = ggml_cast(ctx, wk_b_view, GGML_TYPE_F32);
            wk_b_f32->data = tensor_data.data();
            auto wk_b_f32_tview = ggml_transpose(ctx, wk_b_f32);
            auto wk_b_f32_t = ggml_cont(ctx, wk_b_f32_tview);
            wk_b_f32_t->data = (char *)wk_b_f32->data + ggml_nbytes(wk_b_f32);

            auto new_type = ggml_is_quantized(wkv_b.type) ?
                wkv_b.type >= GGML_TYPE_Q4_0_R8 && wkv_b.type <= GGML_TYPE_Q8_K_R8 ? GGML_TYPE_Q8_0_R8 : GGML_TYPE_Q8_0 : wkv_b.type;
            auto wk_b = ggml_cast(ctx, wk_b_f32_t, new_type);
            wk_b->data = (char *)wk_b_f32_t->data + ggml_nbytes(wk_b_f32_t);

            ggml_build_forward_expand(graph, wk_b);

            auto plan = ggml_graph_plan(graph, std::thread::hardware_concurrency()/2);
            if (plan.work_size > work_data.size()) work_data.resize(plan.work_size);
            plan.work_data = work_data.data();

            auto status = ggml_graph_compute(graph, &plan);
            if (status != GGML_STATUS_SUCCESS) throw std::runtime_error("Failed to compute wk_b");

            auto name = std::string{"blk."} + std::to_string(il) + ".attn_k_b.weight";

            // Per-head split wk_b/wv_b under -sm graph/attn so each rank's batched matmul
            // reads only its share of heads (split_dim=2), mirroring prepare_split_tensors.
            const bool tp_replicate = model.split_mode == LLAMA_SPLIT_MODE_GRAPH && l.wo && l.wo->extra;

            auto materialize = [&](ggml_tensor * source,
                                   std::shared_ptr<ggml_tensor> & computed,
                                   std::vector<std::shared_ptr<ggml_tensor>> & replicas,
                                   llama_split_tensor & split,
                                   const std::string & tname) -> ggml_tensor * {
                if (tp_replicate) {
                    auto wo_split = (const ggml_split_tensor_t *)l.wo->extra;
                    const int n_device = wo_split->n_device;
                    const int64_t n_embd_head_v_full = hparams.n_embd_head_v_full;

                    std::vector<int> head_offsets(n_device + 1, 0);
                    for (int idx = 0; idx < n_device; ++idx) {
                        int n_h_id = 0;
                        if (wo_split->splits[idx]) {
                            n_h_id = (int)(wo_split->splits[idx]->ne[0] / n_embd_head_v_full);
                        }
                        head_offsets[idx + 1] = head_offsets[idx] + n_h_id;
                    }

                    computed = std::make_unique<ggml_tensor>(*source);
                    computed->buffer = nullptr;
                    computed->data   = nullptr;
                    computed->op = GGML_OP_NONE;
                    for (int j = 0; j < GGML_MAX_SRC; ++j) computed->src[j] = nullptr;
                    ggml_set_name(computed.get(), tname.c_str());

                    replicas.resize(n_device);
                    split.tensor_splits.assign(n_device, nullptr);

                    const size_t head_block_bytes = source->nb[2];

                    for (int id = 0; id < n_device; ++id) {
                        if (!wo_split->splits[id] || !wo_split->splits[id]->buffer) continue;
                        const int head_offset  = head_offsets[id];
                        const int n_head_local = head_offsets[id + 1] - head_offset;
                        if (n_head_local <= 0) continue;

                        const size_t slice_bytes = (size_t)n_head_local * head_block_bytes;
                        ggml_tensor rep_shape = *source; // padded size, as in the non-split branch below
                        rep_shape.ne[2] = n_head_local;
                        rep_shape.nb[3] = rep_shape.nb[2]*(size_t)n_head_local;
                        auto dev_buft = ggml_backend_buffer_get_type(wo_split->splits[id]->buffer);
                        auto dev_buf  = ggml_backend_buft_alloc_buffer(dev_buft, ggml_backend_buft_get_alloc_size(dev_buft, &rep_shape));
                        if (!dev_buf) {
                            throw std::runtime_error("Failed to allocate per-rank buffer for " + tname);
                        }
                        ggml_backend_buffer_set_usage(dev_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                        model.bufs.push_back(dev_buf);
                        // Intentionally not updating mem_used[id] here: llm_prepare_mla
                        // runs post-load, after distribute_mla_tensors has completed its
                        // allocation rounds, so no downstream allocator consults mem_used
                        // anymore.

                        replicas[id] = std::make_unique<ggml_tensor>(*source);
                        auto rep = replicas[id].get();
                        rep->ne[2] = n_head_local;
                        rep->nb[3] = rep->nb[2] * (size_t)rep->ne[2];
                        rep->buffer = dev_buf;
                        rep->data   = ggml_backend_buffer_get_base(dev_buf);
                        rep->op = GGML_OP_NONE;
                        for (int j = 0; j < GGML_MAX_SRC; ++j) rep->src[j] = nullptr;
                        rep->view_src = nullptr;
                        rep->view_offs = 0;
                        rep->extra = nullptr;
                        ggml_set_name(rep, (tname + "." + std::to_string(id)).c_str());

                        ggml_backend_buffer_init_tensor(rep->buffer, rep);

                        const uint8_t * src_bytes = (const uint8_t *)source->data + (size_t)head_offset * head_block_bytes;
                        ggml_backend_tensor_set(rep, src_bytes, 0, slice_bytes);
                        if (ggml_backend_buffer_is_host(rep->buffer)) {
                            iqk_modify_tensor(rep);
                        }
                        split.tensor_splits[id] = rep;
                    }

                    split.ggml.n_device  = n_device;
                    split.ggml.split_dim = 2;
                    split.ggml.splits    = split.tensor_splits.data();
                    computed->extra = (void *)&split.ggml;

                    LLAMA_LOG_INFO("Computed %s as %d x %d x %d of type %s, split across %d devices on dim=2\n",
                            tname.c_str(), (int)source->ne[0], (int)source->ne[1], (int)source->ne[2],
                            ggml_type_name(source->type), n_device);
                } else {
                    computed = std::make_unique<ggml_tensor>(*source);
                    // A quantized tensor needs the buffer type's padded size, not ggml_nbytes():
                    // MMQ consumes MMQ_ITER_K values per row and reads past the last row when
                    // ne[0] % MATRIX_ROW_PADDING != 0, as it is for attn_k_b (ne[0] = 128).
                    auto buft = ggml_backend_buffer_get_type(l.wkv_b->buffer);
                    computed->buffer = ggml_backend_buft_alloc_buffer(buft, ggml_backend_buft_get_alloc_size(buft, source));
                    computed->data   = ggml_backend_buffer_get_base(computed->buffer);
                    // GGML_OP_NONE so the backend doesn't try to find the (now-freed) parents of source.
                    computed->op = GGML_OP_NONE;
                    for (int j = 0; j < GGML_MAX_SRC; ++j) computed->src[j] = nullptr;
                    ggml_set_name(computed.get(), tname.c_str());
                    ggml_backend_buffer_set_usage(computed->buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                    ggml_backend_buffer_init_tensor(computed->buffer, computed.get()); // zeroes the padding
                    ggml_backend_tensor_set(computed.get(), source->data, 0, ggml_nbytes(source));
                    if (ggml_backend_buffer_is_host(computed->buffer)) {
                        iqk_modify_tensor(computed.get());
                    }

                    LLAMA_LOG_INFO("Computed %s as %d x %d x %d of type %s and stored in buffer %s\n",
                            tname.c_str(), (int)source->ne[0], (int)source->ne[1], (int)source->ne[2],
                            ggml_type_name(source->type), ggml_backend_buffer_name(computed->buffer));
                }
                model.tensors_by_name.push_back(std::make_pair(tname, computed.get()));
                return computed.get();
            };

            // pp_opt-favoring wk_b_pp = quantize(wk_b_f32) directly (absorb-favoring
            // wk_b above is its transpose). Not gated on mla — wk_b_pp shares wk_b_f32
            // with the wk_b synthesis above and skipping it breaks absorb on some
            // quant combinations. Second pass below gates the mla=1 saving for
            // GGUFs that ship wk_b directly.
            if (model.split_mode == LLAMA_SPLIT_MODE_GRAPH) {
                ggml_graph_clear(graph);
                auto wk_b_pp = ggml_cast(ctx, wk_b_f32, new_type);
                wk_b_pp->data = (char *)wk_b->data + ggml_nbytes(wk_b);
                // tensor_data layout is [wk_b_f32 | wk_b_f32_t | wk_b | wk_b_pp]. wk_b and
                // wk_b_pp are the same quant type and same shape, so wk_b_pp's slot is
                // exactly one wk_b-sized block past wk_b. The tensor_data vector was sized
                // 2*F32 + 2*max_wk_size, which covers both wk_b and wk_b_pp.
                GGML_ASSERT((char *)wk_b_pp->data + ggml_nbytes(wk_b_pp) <=
                            (char *)tensor_data.data() + tensor_data.size());
                ggml_build_forward_expand(graph, wk_b_pp);
                auto plan_pp = ggml_graph_plan(graph, std::thread::hardware_concurrency()/2);
                if (plan_pp.work_size > work_data.size()) work_data.resize(plan_pp.work_size);
                plan_pp.work_data = work_data.data();
                auto status_pp = ggml_graph_compute(graph, &plan_pp);
                if (status_pp != GGML_STATUS_SUCCESS) throw std::runtime_error("Failed to compute attn_kv_b");
                auto name_pp = std::string{"blk."} + std::to_string(il) + ".attn_kv_b.weight";
                l.wk_b_pp = materialize(wk_b_pp, l.computed_wk_b_pp, l.computed_wk_b_pp_replicas, l.split_wk_b_pp, name_pp);
                ggml_graph_clear(graph);
            }

            l.wk_b = materialize(wk_b, l.computed_wk_b, l.computed_wk_b_replicas, l.split_wk_b, name);

            ggml_graph_clear(graph);
            auto wv_b = ggml_cont(ctx, ggml_view_3d(ctx, &wkv_b, kv_lora_rank, n_embd_head_v, n_head,
                        l.wkv_b->nb[1], l.wkv_b->nb[1]*(n_embd_head_qk_nope + n_embd_head_v), l.wkv_b->nb[1]*n_embd_head_qk_nope));
            wv_b->data = tensor_data.data();
            ggml_build_forward_expand(graph, wv_b);
            plan = ggml_graph_plan(graph, std::thread::hardware_concurrency()/2);
            if (plan.work_size > work_data.size()) work_data.resize(plan.work_size);
            plan.work_data = work_data.data();
            status = ggml_graph_compute(graph, &plan);
            if (status != GGML_STATUS_SUCCESS) throw std::runtime_error("Failed to compute wv_b");

            name = std::string{"blk."} + std::to_string(il) + ".attn_v_b.weight";

            l.wv_b = materialize(wv_b, l.computed_wv_b, l.computed_wv_b_replicas, l.split_wv_b, name);

            ggml_graph_clear(graph);
        }
        ggml_free(ctx);
    }

    // Second pass: for layers where wk_b came from the GGUF directly, produce
    // wk_b_pp here. Only under -sm graph/attn AND mla > 1; mla=1 skips pp_opt.
    int n_computed = 0;
    if (model.split_mode == LLAMA_SPLIT_MODE_GRAPH && mla > 1) {
        int n_pp_to_compute = 0;
        for (auto & l : model.layers) {
            if (l.wk_b && !l.wk_b_pp) ++n_pp_to_compute;
        }
        if (n_pp_to_compute > 0) {
            const uint32_t n_embd_head_qk_nope_pp = hparams.n_embd_head_k(0) - hparams.n_rot;
            const uint32_t kv_lora_rank_pp = hparams.n_lora_kv;
            const int32_t  n_head_pp       = hparams.n_head(0);

            size_t max_wk_size_pp = 0;
            for (auto & l : model.layers) {
                if (l.wk_b && !l.wk_b_pp) {
                    max_wk_size_pp = std::max(max_wk_size_pp, ggml_nbytes(l.wk_b));
                }
            }
            auto context_size_pp = 4 * max_wk_size_pp +
                4 * (size_t)n_embd_head_qk_nope_pp * kv_lora_rank_pp * n_head_pp * sizeof(float);
            context_size_pp *= 2;

            std::vector<uint8_t> work_data_pp;
            // Hoist the full-wk_b assembly buffer outside the per-layer loop so we
            // don't re-allocate ~max_wk_size_pp bytes per layer.
            std::vector<uint8_t> full_wk_b_host_buf(max_wk_size_pp);
            // tensor_data_pp holds, in order: [wk_b_f32 | wk_b_pp_f32 | wk_b_pp_q].
            // F32 slots size by n_embd_head_qk_nope * kv_lora_rank * n_head * 4; the
            // requantized slot fits in max_wk_size_pp. After the N->1 graph compute
            // consolidation we no longer need a second wk_b-sized slot.
            std::vector<uint8_t> tensor_data_pp(
                2 * (size_t)n_embd_head_qk_nope_pp * kv_lora_rank_pp * n_head_pp * sizeof(float) +
                max_wk_size_pp);

            ggml_init_params params_pp{context_size_pp, nullptr, true};
            auto ctx_pp = ggml_init(params_pp);
            auto graph_pp = ggml_new_graph_custom(ctx_pp, 8, false);
            LLAMA_LOG_INFO("============ %s: need to compute %d attn_kv_b tensors\n", __func__, n_pp_to_compute);

            for (int il = 0; il < n_layer; ++il) {
                auto & l = model.layers[il];
                if (!l.wk_b || l.wk_b_pp) continue;

                // Under -sm graph/attn (the outer block's gate), distribute_mla_tensors
                // always populates l.wk_b->extra and l.wo->extra. If either is missing,
                // we're in a degenerate config and pp_opt falls back to the runtime
                // transpose in build_deepseek2.cpp; skip here.
                if (!l.wo || !l.wo->extra || !l.wk_b->extra) continue;

                ++n_computed;

                // Per-rank wk_b slices: each lives on a single device as a regular CUDA
                // tensor (not the split-buffer wrapper which lacks a get_tensor impl for
                // split_dim=2). Read each rank's slice independently.
                auto wk_b_split = (const ggml_split_tensor_t *)l.wk_b->extra;
                auto wo_split   = (const ggml_split_tensor_t *)l.wo->extra;
                const int n_device = wo_split->n_device;

                auto name = std::string{"blk."} + std::to_string(il) + ".attn_kv_b.weight";

                // Build a placeholder wk_b_pp_q on host with the full [kv_lora_rank, qk_nope, n_head]
                // shape (only used as a template for cloning per-rank metadata; no data filled).
                ggml_tensor wk_b_pp_template = *l.wk_b;
                wk_b_pp_template.ne[0] = (int64_t)kv_lora_rank_pp;
                wk_b_pp_template.ne[1] = (int64_t)n_embd_head_qk_nope_pp;
                wk_b_pp_template.ne[2] = (int64_t)n_head_pp;
                wk_b_pp_template.nb[0] = ggml_type_size(l.wk_b->type);
                wk_b_pp_template.nb[1] = wk_b_pp_template.nb[0] * (wk_b_pp_template.ne[0] / ggml_blck_size(l.wk_b->type));
                wk_b_pp_template.nb[2] = wk_b_pp_template.nb[1] * wk_b_pp_template.ne[1];
                wk_b_pp_template.nb[3] = wk_b_pp_template.nb[2] * wk_b_pp_template.ne[2];

                l.computed_wk_b_pp = std::make_unique<ggml_tensor>(wk_b_pp_template);
                l.computed_wk_b_pp->buffer = nullptr;
                l.computed_wk_b_pp->data   = nullptr;
                l.computed_wk_b_pp->op = GGML_OP_NONE;
                for (int j = 0; j < GGML_MAX_SRC; ++j) l.computed_wk_b_pp->src[j] = nullptr;
                ggml_set_name(l.computed_wk_b_pp.get(), name.c_str());

                l.computed_wk_b_pp_replicas.resize(n_device);
                l.split_wk_b_pp.tensor_splits.assign(n_device, nullptr);
                const size_t per_head_pp_bytes = wk_b_pp_template.nb[2];

                // Build head_offsets[] from per-rank ne[2]; matches the layout used by
                // prepare_split_tensors(split_dim=2) on wk_b so that head_offsets[id]
                // points to the start of rank id's head range in the full wk_b layout.
                std::vector<int> head_offsets(n_device + 1, 0);
                for (int id = 0; id < n_device; ++id) {
                    int n_h_id = 0;
                    if (wk_b_split->splits[id]) {
                        n_h_id = (int)wk_b_split->splits[id]->ne[2];
                    }
                    head_offsets[id + 1] = head_offsets[id] + n_h_id;
                }

                // Read all per-rank wk_b slices into the hoisted host buffer ordered
                // by head_offset. The data layout on disk is per-head contiguous, so
                // sequential rank reads at byte offset head_offsets[id] * per_head_in_bytes
                // reconstitute the original full wk_b on host.
                const size_t per_head_in_bytes = l.wk_b->nb[2];
                const size_t full_wk_b_nbytes  = (size_t)head_offsets[n_device] * per_head_in_bytes;
                GGML_ASSERT(full_wk_b_nbytes <= full_wk_b_host_buf.size());
                for (int id = 0; id < n_device; ++id) {
                    if (!wk_b_split->splits[id]) continue;
                    auto wk_b_rank = wk_b_split->splits[id];
                    const size_t rank_nbytes = ggml_nbytes(wk_b_rank);
                    const size_t byte_offset = (size_t)head_offsets[id] * per_head_in_bytes;
                    GGML_ASSERT(byte_offset + rank_nbytes <= full_wk_b_nbytes);
                    ggml_backend_tensor_get(wk_b_rank, full_wk_b_host_buf.data() + byte_offset, 0, rank_nbytes);
                }

                // ONE graph compute on the full assembled wk_b: dequant -> transpose ->
                // requant. Per-rank slicing happens on the resulting host buffer.
                ggml_tensor full_host = *l.wk_b;
                full_host.data = full_wk_b_host_buf.data();
                auto f_f32 = ggml_cast(ctx_pp, &full_host, GGML_TYPE_F32);
                f_f32->data = tensor_data_pp.data();
                auto f_view = ggml_transpose(ctx_pp, f_f32);
                auto f_cont = ggml_cont(ctx_pp, f_view);
                f_cont->data = (char *)f_f32->data + ggml_nbytes(f_f32);
                auto f_q    = ggml_cast(ctx_pp, f_cont, l.wk_b->type);
                f_q->data   = (char *)f_cont->data + ggml_nbytes(f_cont);
                ggml_build_forward_expand(graph_pp, f_q);
                auto plan = ggml_graph_plan(graph_pp, std::thread::hardware_concurrency()/2);
                if (plan.work_size > work_data_pp.size()) work_data_pp.resize(plan.work_size);
                plan.work_data = work_data_pp.data();
                auto status = ggml_graph_compute(graph_pp, &plan);
                if (status != GGML_STATUS_SUCCESS) throw std::runtime_error("Failed to compute attn_kv_b");
                ggml_graph_clear(graph_pp);

                // Per-rank upload: f_q is the full wk_b_pp in [kv_lora_rank, qk_nope,
                // n_head] order. Per-head stride matches per_head_pp_bytes by construction.
                for (int id = 0; id < n_device; ++id) {
                    if (!wo_split->splits[id] || !wo_split->splits[id]->buffer) continue;
                    if (!wk_b_split->splits[id]) continue;
                    const int n_head_local = (int)wk_b_split->splits[id]->ne[2];
                    if (n_head_local <= 0) continue;

                    const size_t slice_bytes = (size_t)n_head_local * per_head_pp_bytes;
                    auto dev_buft = ggml_backend_buffer_get_type(wo_split->splits[id]->buffer);
                    auto dev_buf  = ggml_backend_buft_alloc_buffer(dev_buft, slice_bytes);
                    if (!dev_buf) {
                        throw std::runtime_error("Failed to allocate per-rank buffer for " + name);
                    }
                    ggml_backend_buffer_set_usage(dev_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                    model.bufs.push_back(dev_buf);
                    // Same mem_used note as Path A: distribute_mla_tensors has already
                    // closed its books before llm_prepare_mla runs.

                    l.computed_wk_b_pp_replicas[id] = std::make_unique<ggml_tensor>(wk_b_pp_template);
                    auto rep = l.computed_wk_b_pp_replicas[id].get();
                    rep->ne[2] = n_head_local;
                    rep->nb[3] = rep->nb[2] * (size_t)rep->ne[2];
                    rep->buffer = dev_buf;
                    rep->data   = ggml_backend_buffer_get_base(dev_buf);
                    rep->op = GGML_OP_NONE;
                    for (int j = 0; j < GGML_MAX_SRC; ++j) rep->src[j] = nullptr;
                    rep->view_src = nullptr;
                    rep->view_offs = 0;
                    rep->extra = nullptr;
                    ggml_set_name(rep, (name + "." + std::to_string(id)).c_str());

                    const size_t byte_offset = (size_t)head_offsets[id] * per_head_pp_bytes;
                    ggml_backend_tensor_set(rep, (char *)f_q->data + byte_offset, 0, slice_bytes);
                    if (ggml_backend_buffer_is_host(rep->buffer)) {
                        iqk_modify_tensor(rep);
                    }
                    l.split_wk_b_pp.tensor_splits[id] = rep;
                }

                l.split_wk_b_pp.ggml.n_device  = n_device;
                l.split_wk_b_pp.ggml.split_dim = 2;
                l.split_wk_b_pp.ggml.splits    = l.split_wk_b_pp.tensor_splits.data();
                l.computed_wk_b_pp->extra = (void *)&l.split_wk_b_pp.ggml;
                model.tensors_by_name.push_back(std::make_pair(name, l.computed_wk_b_pp.get()));
                l.wk_b_pp = l.computed_wk_b_pp.get();

                LLAMA_LOG_INFO("Computed %s as %d x %d x %d of type %s, split across %d devices on dim=2\n",
                        name.c_str(),
                        (int)l.computed_wk_b_pp->ne[0],
                        (int)l.computed_wk_b_pp->ne[1],
                        (int)l.computed_wk_b_pp->ne[2],
                        ggml_type_name(l.computed_wk_b_pp->type), n_device);
            }
            ggml_free(ctx_pp);
        }
    }

    if (mla == 1 || (model.split_mode == LLAMA_SPLIT_MODE_GRAPH && n_computed == n_layer)) return;

    n_to_compute = 0;
    for (auto& l : model.layers) {
        if (l.wk_b && l.wv_b && !l.wkv_b) ++n_to_compute;
    }
    if (n_to_compute == 0) return;

    //
    // Prepare wkv_b tensors to enable MLA=2,3 usage also for model files that have been
    // crippled to the mainline llama.cpp MLA implementation (MLA=1 here).
    // We do it here because otherwise wk_b and wv_b may get run-time-repacked, which will make
    // preparation of wkv_b impossible. It also has the benefit that wkv_b will get automatically
    // run-time repacked if the rtr option is set.
    //
    std::vector<uint8_t> work_data;
    LLAMA_LOG_INFO("============ %s: need to compute %d wkv_b tensors\n", __func__, n_to_compute);
    // only require uniform head counts among the expanded layers
    int32_t n_head = -1;
    for (int il = 1; il < n_layer; ++il) {
        const auto & l = model.layers[il];
        if (l.wkv_b || !l.wk_b || !l.wv_b) continue;
        if (n_head < 0) {
            n_head = (int32_t) hparams.n_head(il);
        } else if ((int32_t) hparams.n_head(il) != n_head) {
            throw std::runtime_error("Unsupported configuration");
        }
    }

    size_t context_size = ggml_tensor_overhead()*16*n_layer;

    ggml_init_params params{context_size, nullptr, true};
    auto ctx = ggml_init(params);
    auto graph = ggml_new_graph_custom(ctx, 8, false);

    std::vector<char> wk_buffer, wv_buffer;
    std::vector<char> tmp_buffer;
    for (int il = 0; il < n_layer; ++il) {
        auto& l = model.layers[il];
        if (l.wkv_b || !l.wk_b || !l.wv_b || (l.wo && l.wo->extra)) continue;

        auto wkv_b = llm_compute_wkv_b(ctx, graph, l.wk_b, l.wv_b, wk_buffer, wv_buffer, tmp_buffer, work_data);
        if (!wkv_b) throw std::runtime_error("Failed to compute wkv_b");

        auto name = std::string{"blk."} + std::to_string(il) + ".attn_kv_b.weight";

        l.computed_wkv_b = std::make_unique<ggml_tensor>(*wkv_b);
        l.computed_wkv_b->buffer = ggml_backend_buft_alloc_buffer(ggml_backend_buffer_get_type(l.wk_b->buffer), ggml_nbytes(wkv_b));
        l.computed_wkv_b->data   = ggml_backend_buffer_get_base(l.computed_wkv_b->buffer);
        l.computed_wkv_b->op = GGML_OP_NONE; // we absolutely need to do this, else the backend will attempt to find the parents
                                             // of wkv_b, which no longer exist, and will therefore crash.
        for (int j = 0; j < GGML_MAX_SRC; ++j) l.computed_wkv_b->src[j] = nullptr;
        ggml_set_name(l.computed_wkv_b.get(), name.c_str());
        ggml_backend_buffer_set_usage(l.computed_wkv_b->buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(l.computed_wkv_b.get(), wkv_b->data, 0, ggml_nbytes(wkv_b));
        if (ggml_backend_buffer_is_host(l.computed_wkv_b->buffer)) {
            iqk_modify_tensor(l.computed_wkv_b.get());
        }

        l.wkv_b = l.computed_wkv_b.get();
        model.tensors_by_name.push_back(std::make_pair(name, l.wkv_b));

        LLAMA_LOG_INFO("Computed %s as %d x %d of type %s and stored in buffer %s\n", name.c_str(), (int)wkv_b->ne[0], (int)wkv_b->ne[1],
                    ggml_type_name(wkv_b->type), ggml_backend_buffer_name(l.computed_wkv_b->buffer));

        ggml_graph_clear(graph);
    }
    ggml_free(ctx);
}

// Recompute the load-time-derived combined wkv_b (computed_wkv_b) of one layer
// from the current wk_b/wv_b tensor data. Used by the hot-swap reload: the
// MLA>1 prompt-processing path consumes the derived wkv_b, so after attn_k_b /
// attn_v_b are reloaded from disk the derived tensor must be refreshed as well,
// or evaluations would keep using weights derived from the previously loaded
// data. Returns true when the layer has no derived wkv_b (nothing to do) or
// when the refresh succeeded.
bool llm_refresh_computed_wkv_b(llama_model & model, int il) {
    if (il < 0 || il >= (int) model.layers.size()) return false;
    auto & l = model.layers[il];
    if (!l.computed_wkv_b || l.wkv_b != l.computed_wkv_b.get()) return true; // wkv_b is not derived
    if (!l.wk_b || !l.wv_b) return false;
    if (l.wk_b->extra || l.wv_b->extra) return false; // per-device split tensors are not supported here

    ggml_init_params params{ggml_tensor_overhead()*32 + ggml_graph_overhead_custom(8, false), nullptr, true};
    auto ctx = ggml_init(params);
    if (!ctx) return false;
    auto graph = ggml_new_graph_custom(ctx, 8, false);

    std::vector<char> wk_buffer, wv_buffer, tmp_buffer;
    std::vector<uint8_t> work_data;
    auto wkv_b = llm_compute_wkv_b(ctx, graph, l.wk_b, l.wv_b, wk_buffer, wv_buffer, tmp_buffer, work_data);
    if (!wkv_b) {
        ggml_free(ctx);
        return false;
    }

    auto dst = l.computed_wkv_b.get();
    if (dst->type == wkv_b->type && ggml_nbytes(dst) == ggml_nbytes(wkv_b)) {
        ggml_backend_tensor_set(dst, wkv_b->data, 0, ggml_nbytes(wkv_b));
    } else {
        // The derived type/size changed (e.g. BF16 -> Q8_0 after a swap to a
        // quantized wk_b/wv_b, or the load-time in-place host repack changed
        // the type). Reallocate the destination buffer; the tensor object
        // itself must be preserved (it is registered in tensors_by_name and
        // referenced as l.wkv_b by the compute graph builder).
        auto buft = ggml_backend_buffer_get_type(dst->buffer);
        auto new_buf = ggml_backend_buft_alloc_buffer(buft, ggml_nbytes(wkv_b));
        if (!new_buf) {
            ggml_free(ctx);
            return false;
        }
        ggml_backend_buffer_set_usage(new_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_buffer_free(dst->buffer);
        dst->type = wkv_b->type;
        for (int i = 0; i < GGML_MAX_DIMS; ++i) {
            dst->ne[i] = wkv_b->ne[i];
            dst->nb[i] = wkv_b->nb[i];
        }
        dst->buffer = new_buf;
        dst->data   = ggml_backend_buffer_get_base(new_buf);
        ggml_backend_tensor_set(dst, wkv_b->data, 0, ggml_nbytes(wkv_b));
    }
    if (ggml_backend_buffer_is_host(dst->buffer)) {
        iqk_modify_tensor(dst);
    }
    ggml_free(ctx);
    return true;
}

static void llm_prepare_openpangu_param_sinks(llama_model & model) {
    if (model.arch != LLM_ARCH_OPENPANGU) return;

    const auto & hparams = model.hparams;
    const int n_layer = model.layers.size();
    const int64_t n_sink = hparams.param_sink_number;
    if (n_sink <= 0) return;

    int n_to_compute = 0;
    size_t max_kv_size = 0;
    size_t max_kpe_size = 0;
    size_t max_norm_size = 0;
    size_t max_tensor_data = 0;

    for (auto & l : model.layers) {
        if (l.param_sink_blk && l.param_sink_lat_t) continue;
        if (!l.param_sink_kv || !l.param_sink_k_pe || !l.attn_kv_a_norm) continue;

        ++n_to_compute;
        max_kv_size   = std::max(max_kv_size,   ggml_nbytes(l.param_sink_kv));
        max_kpe_size  = std::max(max_kpe_size,  ggml_nbytes(l.param_sink_k_pe));
        max_norm_size = std::max(max_norm_size, ggml_nbytes(l.attn_kv_a_norm));

        const int64_t n_kv = l.param_sink_kv->ne[0];
        const int64_t n_kpe = l.param_sink_k_pe->ne[0];
        const size_t s_ckv_size   = n_kv*n_sink*sizeof(float);
        const size_t s_kpe_size   = n_kpe*n_sink*sizeof(float);
        const size_t sink_blk_size = (n_kv + n_kpe)*n_sink*sizeof(float);
        const size_t s_lat_t_size  = n_kv*n_sink*sizeof(float);
        max_tensor_data = std::max(max_tensor_data, s_ckv_size + s_kpe_size + sink_blk_size + s_lat_t_size);
    }
    if (n_to_compute == 0) return;

    LLAMA_LOG_INFO("============ %s: need to compute %d openPangu param_sink tensors\n", __func__, 2*n_to_compute);

    const size_t context_size = ggml_tensor_overhead()*32*n_layer + 4*MiB;
    ggml_init_params params{context_size, nullptr, true};
    auto ctx = ggml_init(params);
    auto graph = ggml_new_graph_custom(ctx, 16, false);

    std::vector<uint8_t> work_data;
    std::vector<char> kv_buffer(max_kv_size);
    std::vector<char> kpe_buffer(max_kpe_size);
    std::vector<char> norm_buffer(max_norm_size);
    std::vector<char> tensor_data(max_tensor_data);

    auto make_host_tensor = [](ggml_tensor * source, std::vector<char> & buffer) {
        ggml_tensor result = *source;
        if (source->buffer && !ggml_backend_buffer_is_host(source->buffer)) {
            const size_t nbytes = ggml_nbytes(source);
            GGML_ASSERT(buffer.size() >= nbytes);
            ggml_backend_tensor_get(source, buffer.data(), 0, nbytes);
            result.data = buffer.data();
        }
        return result;
    };

    auto materialize = [&model](ggml_tensor * source,
                                std::shared_ptr<ggml_tensor> & computed,
                                ggml_backend_buffer_type_t buft,
                                const std::string & name) -> ggml_tensor * {
        computed = std::make_unique<ggml_tensor>(*source);
        computed->buffer = ggml_backend_buft_alloc_buffer(buft, ggml_nbytes(source));
        if (!computed->buffer) {
            throw std::runtime_error("Failed to allocate buffer for " + name);
        }
        model.bufs.push_back(computed->buffer);
        computed->data = ggml_backend_buffer_get_base(computed->buffer);
        computed->op = GGML_OP_NONE;
        for (int j = 0; j < GGML_MAX_SRC; ++j) computed->src[j] = nullptr;
        computed->view_src = nullptr;
        computed->view_offs = 0;
        computed->extra = nullptr;
        ggml_set_name(computed.get(), name.c_str());
        ggml_backend_buffer_set_usage(computed->buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(computed.get(), source->data, 0, ggml_nbytes(source));
        if (ggml_backend_buffer_is_host(computed->buffer)) {
            iqk_modify_tensor(computed.get());
        }
        model.tensors_by_name.push_back(std::make_pair(name, computed.get()));
        return computed.get();
    };

    for (int il = 0; il < n_layer; ++il) {
        auto & l = model.layers[il];
        if (l.param_sink_blk && l.param_sink_lat_t) continue;
        if (!l.param_sink_kv || !l.param_sink_k_pe || !l.attn_kv_a_norm) continue;

        GGML_ASSERT(l.param_sink_kv->ne[1] == n_sink);
        GGML_ASSERT(l.param_sink_k_pe->ne[1] == n_sink);
        GGML_ASSERT(l.attn_kv_a_norm->ne[0] == l.param_sink_kv->ne[0]);

        auto param_sink_kv = make_host_tensor(l.param_sink_kv, kv_buffer);
        auto param_sink_k_pe = make_host_tensor(l.param_sink_k_pe, kpe_buffer);
        auto attn_kv_a_norm = make_host_tensor(l.attn_kv_a_norm, norm_buffer);

        char * ptr = tensor_data.data();
        char * const end = tensor_data.data() + tensor_data.size();

        ggml_tensor * s_ckv = ggml_fused_rms_norm(ctx, &param_sink_kv, &attn_kv_a_norm, hparams.f_norm_rms_eps);
        s_ckv->data = ptr;
        ptr += ggml_nbytes(s_ckv);

        ggml_tensor * s_kpe = &param_sink_k_pe;
        if (param_sink_k_pe.type != GGML_TYPE_F32) {
            s_kpe = ggml_cast(ctx, &param_sink_k_pe, GGML_TYPE_F32);
            s_kpe->data = ptr;
            ptr += ggml_nbytes(s_kpe);
        }

        ggml_tensor * sink_blk = ggml_concat(ctx, s_ckv, s_kpe, 0);
        sink_blk->data = ptr;
        ptr += ggml_nbytes(sink_blk);

        ggml_tensor * s_lat_t = ggml_cont(ctx, ggml_transpose(ctx, s_ckv));
        s_lat_t->data = ptr;
        ptr += ggml_nbytes(s_lat_t);

        GGML_ASSERT(ptr <= end);

        ggml_build_forward_expand(graph, sink_blk);
        ggml_build_forward_expand(graph, s_lat_t);

        auto plan = ggml_graph_plan(graph, std::thread::hardware_concurrency()/2);
        if (plan.work_size > work_data.size()) work_data.resize(plan.work_size);
        plan.work_data = work_data.data();

        auto status = ggml_graph_compute(graph, &plan);
        if (status != GGML_STATUS_SUCCESS) throw std::runtime_error("Failed to compute openPangu param_sink tensors");

        auto buft = ggml_backend_buffer_get_type(l.param_sink_kv->buffer);
        auto sink_blk_name = std::string{"blk."} + std::to_string(il) + ".attn_param_sink_blk";
        auto s_lat_t_name  = std::string{"blk."} + std::to_string(il) + ".attn_param_sink_lat_t";

        l.param_sink_blk = materialize(sink_blk, l.computed_param_sink_blk, buft, sink_blk_name);
        l.param_sink_lat_t = materialize(s_lat_t, l.computed_param_sink_lat_t, buft, s_lat_t_name);

        LLAMA_LOG_INFO("Computed %s as %d x %d of type %s and stored in buffer %s\n",
                sink_blk_name.c_str(), (int)sink_blk->ne[0], (int)sink_blk->ne[1],
                ggml_type_name(sink_blk->type), ggml_backend_buffer_name(l.param_sink_blk->buffer));
        LLAMA_LOG_INFO("Computed %s as %d x %d of type %s and stored in buffer %s\n",
                s_lat_t_name.c_str(), (int)s_lat_t->ne[0], (int)s_lat_t->ne[1],
                ggml_type_name(s_lat_t->type), ggml_backend_buffer_name(l.param_sink_lat_t->buffer));

        ggml_graph_clear(graph);
    }

    ggml_free(ctx);
}

// Fold the 64-block Hadamard into wv_b/wk_b_pp at init; build_deepseek2.cpp then
// skips the runtime cache_nope un-Hadamard. Math identity by H^T H = I.
static void llm_apply_khad_pretransform(llama_model & model) {
    if (model.khad_pretransformed) return;
    if (!model.is_mla_model()) return;

    // High-enough bpw to survive one quant->F32->H->quant roundtrip within PPL noise.
    // Cliff is ~2.7 bpw: IQ3_XXS (3.06) sits at +0.05 noise edge; IQ2_XS (2.31) drifts +0.20.
    // Below-cliff and unmeasured types fall back to the runtime cache_nope path.
    auto castable = [](ggml_type t) {
        return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16 ||
               t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q4_1 ||
               t == GGML_TYPE_Q5_0 || t == GGML_TYPE_Q5_1 ||
               t == GGML_TYPE_Q6_0 || t == GGML_TYPE_Q8_0 ||
               t == GGML_TYPE_IQ4_NL ||
               t == GGML_TYPE_Q4_K  || t == GGML_TYPE_Q5_K  || t == GGML_TYPE_Q6_K ||
               t == GGML_TYPE_IQ4_K || t == GGML_TYPE_IQ5_K ||
               t == GGML_TYPE_IQ4_KS|| t == GGML_TYPE_IQ4_KSS|| t == GGML_TYPE_IQ4_NT || t == GGML_TYPE_IQ3_NT ||
               t == GGML_TYPE_IQ5_KS;
    };

    const auto & hparams = model.hparams;
    const int64_t kv_lora_rank = hparams.n_lora_kv;
    if (kv_lora_rank <= 0 || kv_lora_rank % 64 != 0) return;

    // All-or-nothing: a partially-folded model would consume H-applied cache
    // through un-folded weights and produce wrong values.
    bool all_eligible = true;
    int n_layers_with_pp = 0;
    for (auto & l : model.layers) {
        if (!l.wv_b || !l.wk_b_pp) continue;
        ++n_layers_with_pp;
        ggml_type tv = l.wv_b->type;
        ggml_type tk = l.wk_b_pp->type;
        if (!castable(tv) || !castable(tk)) {
            all_eligible = false;
            break;
        }
    }
    if (!all_eligible || n_layers_with_pp == 0) {
        LLAMA_LOG_INFO("============ %s: skipping (no eligible wv_b/wk_b_pp; n_pp=%d)\n",
                       __func__, n_layers_with_pp);
        return;
    }

    auto fold_tensor = [&](ggml_tensor * t) -> bool {
        if (!t) return true;
        if (t->ne[0] != kv_lora_rank) return false;

        const size_t nbytes = ggml_nbytes(t);
        std::vector<uint8_t> host_in(nbytes);
        ggml_backend_tensor_get(t, host_in.data(), 0, nbytes);

        ggml_init_params ip{ ggml_tensor_overhead()*32 + ggml_graph_overhead(), nullptr, true };
        auto ctx = ggml_init(ip);
        auto graph = ggml_new_graph(ctx);

        ggml_tensor src_host = *t;
        src_host.data = host_in.data();
        src_host.op = GGML_OP_NONE;
        for (int j = 0; j < GGML_MAX_SRC; ++j) src_host.src[j] = nullptr;
        src_host.buffer = nullptr;
        src_host.extra = nullptr;
        src_host.view_src = nullptr;
        src_host.view_offs = 0;

        const size_t n_f32_bytes = (size_t)ggml_nelements(t) * sizeof(float);
        std::vector<uint8_t> f32_buf_a(n_f32_bytes);
        std::vector<uint8_t> f32_buf_b(n_f32_bytes);
        std::vector<uint8_t> out_buf(nbytes);

        auto src_f32 = ggml_cast(ctx, &src_host, GGML_TYPE_F32);
        src_f32->data = f32_buf_a.data();
        auto had     = ggml_hadamard(ctx, src_f32, 64);
        had->data    = f32_buf_b.data();
        auto out_q   = ggml_cast(ctx, had, t->type);
        out_q->data  = out_buf.data();

        ggml_build_forward_expand(graph, out_q);

        std::vector<uint8_t> work_data;
        auto plan = ggml_graph_plan(graph, std::thread::hardware_concurrency()/2);
        if (plan.work_size > work_data.size()) work_data.resize(plan.work_size);
        plan.work_data = work_data.data();
        bool ok = (ggml_graph_compute(graph, &plan) == GGML_STATUS_SUCCESS);
        ggml_free(ctx);
        if (!ok) return false;

        ggml_backend_tensor_set(t, out_buf.data(), 0, nbytes);
        return true;
    };

    auto fold_split_or_single = [&](ggml_tensor * full) -> bool {
        if (!full) return true;
        if (full->extra) {
            auto split = (const ggml_split_tensor_t *)full->extra;
            for (int id = 0; id < split->n_device; ++id) {
                if (!split->splits[id]) continue;
                if (!fold_tensor(split->splits[id])) return false;
            }
            return true;
        }
        return fold_tensor(full);
    };

    int n_folded = 0;
    for (auto & l : model.layers) {
        if (!l.wv_b || !l.wk_b_pp) continue;
        if (!fold_split_or_single(l.wv_b))   { LLAMA_LOG_ERROR("%s: failed to fold wv_b\n",   __func__); return; }
        if (!fold_split_or_single(l.wk_b_pp)){ LLAMA_LOG_ERROR("%s: failed to fold wk_b_pp\n",__func__); return; }
        ++n_folded;
    }

    model.khad_pretransformed = (n_folded > 0);
    LLAMA_LOG_INFO("============ %s: folded H into wv_b/wk_b_pp on %d layers\n", __func__, n_folded);
}

static void llm_scale_gate_inp_s(llama_model & model, bool uses_mmap) {
    auto & hparams = model.hparams;
    LLAMA_LOG_INFO("%s: n_embd = %d\n", __func__, hparams.n_embd);
    std::vector<float> values(hparams.n_embd);
    float scale = 1.0f/sqrtf((float)hparams.n_embd);
    int n_host = 0;
    for (auto & l : model.layers) {
        auto gis = l.ffn_gate_inp_s;
        if (!gis) continue;
        bool is_host = ggml_backend_buffer_is_host(gis->buffer);
        if (is_host) {
            if (uses_mmap) {
                ++n_host;
            } else {
                auto val = (float *)gis->data;
                for (int j = 0; j < hparams.n_embd; ++j) val[j] *= scale;
            }
        } else {
            auto extra = (ggml_split_tensor_t *)gis->extra;
            if (extra) {
                ggml_backend_tensor_get(extra->splits[0], values.data(), 0, values.size()*sizeof(float));
            } else {
                ggml_backend_tensor_get(gis, values.data(), 0, values.size()*sizeof(float));
            }
            for (int j = 0; j < hparams.n_embd; ++j) values[j] *= scale;
            if (extra) {
                for (int id = 0; id < extra->n_device; ++id) {
                    ggml_backend_tensor_set(extra->splits[id], values.data(), 0, values.size()*sizeof(float));
                }
            } else {
                ggml_backend_tensor_set(gis, values.data(), 0, values.size()*sizeof(float));
            }
        }
    }
    if (n_host > 0) {
        model.aux_buffer.resize(n_host * hparams.n_embd * sizeof(float));
        auto ptr = model.aux_buffer.data();
        for (auto & l : model.layers) {
            auto gis = l.ffn_gate_inp_s;
            if (!gis) continue;
            if (ggml_backend_buffer_is_host(gis->buffer)) {
                auto val = (const float *)gis->data;
                for (int j = 0; j < hparams.n_embd; ++j) ptr[j] = val[j] * scale;
                gis->data = ptr;
                ptr += hparams.n_embd;
            }
        }
    }
}

// Dory (nGPT): fold the constant per-channel rescales into their vectors once at
// load instead of recomputing them on every graph pass (the looped stack visits
// each physical module n_loops times):
//   sqk'     = (attn_qk_scale   * sqrt(head_dim)/init_std)^2
//   s_gate'  = (attn_gate_scale * n_embd^0.25/init_std)^2
//   rate     = |residual_alpha  * alpha_init/init_std|
//   logit_s' = output_scale     / init_std
// Stored as F32 and computed with the same float ops the runtime ggml_scale /
// ggml_sqr / ggml_abs used, so logits are bit-identical. build_dory then just
// multiplies by the folded weight.
static void llm_fold_dory_scales(llama_model & model) {
    const auto & hparams = model.hparams;
    const float init_std     = hparams.f_norm_eps;
    // same constants build_dory used: the context scalar is n_embd_head_k(0)
    const float sqk_scale    = std::sqrt((float) hparams.n_embd_head_k(0)) / init_std;
    const float s_gate_scale = std::pow((float) hparams.n_embd, 0.25f) / init_std;
    const float lambda_scale = hparams.f_norm_rms_eps / init_std;
    const float logit_factor = 1.0f / init_std;

    // per-tensor transform: SQUARE = (x*c)^2, ABS_SCALE = |x*c|, SCALE = x*c
    enum fold_kind { SQUARE, ABS_SCALE, SCALE };
    struct fold_entry { ggml_tensor * t; float c; fold_kind kind; };

    // loop slots alias the physical tensors — fold each distinct tensor once
    std::unordered_set<const ggml_tensor *> seen;
    std::vector<fold_entry> todo;
    for (auto & l : model.layers) {
        for (const auto & tc : {fold_entry{l.attn_qk_scale,   sqk_scale,    SQUARE},
                                fold_entry{l.attn_gate_scale, s_gate_scale, SQUARE},
                                fold_entry{l.attn_resid_alpha, lambda_scale, ABS_SCALE},
                                fold_entry{l.ffn_resid_alpha,  lambda_scale, ABS_SCALE}}) {
            if (tc.t && !seen.count(tc.t)) {
                seen.insert(tc.t);
                todo.push_back(tc);
            }
        }
    }
    if (model.output_s && !seen.count(model.output_s)) {
        seen.insert(model.output_s);
        todo.push_back(fold_entry{model.output_s, logit_factor, SCALE});
    }
    if (todo.empty()) {
        return;
    }

    // folded F32 vectors live in aux_buffer: mmap pages are read-only and
    // BF16 -> F32 grows, so host tensors are never rewritten in place
    size_t n_floats = 0;
    for (const auto & tc : todo) {
        GGML_ASSERT(tc.t->extra == nullptr); // Dory does not support -sm graph splits
        n_floats += ggml_nelements(tc.t);
    }
    const size_t host_begin = model.aux_buffer.size();
    model.aux_buffer.resize(host_begin + n_floats);
    float * host_ptr = model.aux_buffer.data() + host_begin;

    for (const auto & tc : todo) {
        ggml_tensor * t = tc.t;
        const float c = tc.c;
        const int64_t n = ggml_nelements(t);
        const auto tt = ggml_internal_get_type_traits(t->type);

        std::vector<float> vals(n);
        const void * src = t->data;
        std::vector<uint8_t> raw;
        if (!ggml_backend_buffer_is_host(t->buffer)) {
            raw.resize(ggml_nbytes(t));
            ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
            src = raw.data();
        }
        if (t->type == GGML_TYPE_F32) {
            std::memcpy(vals.data(), src, n*sizeof(float)); // F32 has no to_float
        } else {
            GGML_ASSERT(tt.to_float != nullptr);
            tt.to_float(src, vals.data(), n);
        }
        for (int64_t i = 0; i < n; ++i) {
            vals[i] *= c;
            if (tc.kind == SQUARE)         vals[i] *= vals[i];
            else if (tc.kind == ABS_SCALE) vals[i] = std::fabs(vals[i]);
        }

        // Switch to F32 BEFORE any write: the device branch below calls
        // ggml_backend_tensor_set(), whose bounds check uses ggml_nbytes(t) --
        // still the original (e.g. BF16) size until type/nb are updated.
        t->type  = GGML_TYPE_F32;
        t->nb[0] = sizeof(float);
        for (int j = 1; j < GGML_MAX_DIMS; ++j) {
            t->nb[j] = t->nb[j-1]*t->ne[j-1];
        }

        if (ggml_backend_buffer_is_host(t->buffer)) {
            std::memcpy(host_ptr, vals.data(), n*sizeof(float));
            t->data = host_ptr;
            host_ptr += n;
        } else {
            // the old device buffer is sized for the original (possibly BF16)
            // type; allocate a fresh F32 one of the same buft, owned via model.bufs
            ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(
                    ggml_backend_buffer_get_type(t->buffer), n*sizeof(float));
            if (!buf) {
                throw std::runtime_error("dory: failed to allocate folded scale buffer");
            }
            ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            model.bufs.push_back(buf);
            t->buffer = buf;
            t->data   = ggml_backend_buffer_get_base(buf);
            ggml_backend_tensor_set(t, vals.data(), 0, n*sizeof(float));
        }
    }
    LLAMA_LOG_INFO("============ %s: folded constant nGPT rescales into %zu vectors (now F32)\n",
            __func__, todo.size());
}

// Dory 2.0: the loop conditioning depends only on the weights, the loop count and the loop index.
// The file keeps the convolution channels as v, k, q; delta_net::build_qkv() reads them as q, k, v.
static void llm_prepare_dory2(llama_model & model) {
    const auto & hparams = model.hparams;
    const int n_loops = hparams.n_loops;
    const bool no_data = !model.output_norm->buffer; // --dry-run
    const LLM_TN tn(model.arch);

    auto read = [&](llm_tensor id, const char * suffix, int il = -1) {
        const auto * t = llama_get_model_tensor(&model, tn(id, suffix, il).c_str());
        if (no_data) {
            return std::vector<float>(ggml_nelements(t));
        }
        std::vector<char> raw(ggml_nbytes(t));
        ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
        std::vector<float> values(ggml_nelements(t));
        if (t->type == GGML_TYPE_F32) {
            std::memcpy(values.data(), raw.data(), raw.size());
        } else {
            const auto to_float = ggml_internal_get_type_traits(t->type).to_float;
            for (int i = 0; i < ggml_nrows(t); ++i) {
                to_float(raw.data() + i*t->nb[1], values.data() + i*t->ne[0], t->ne[0]);
            }
        }
        return values;
    };
    auto head = [&](llm_tensor id, const std::vector<float> & x, float offset = 0.0f, int il = -1) {
        const auto m = read(id, "weight", il);
        auto y = read(id, "bias", il);
        for (int j = 0; j < (int) y.size(); ++j) {
            y[j] += offset + std::inner_product(x.begin(), x.end(), m.begin() + j*x.size(), 0.0f);
        }
        return y;
    };
    auto mul = [](std::vector<float> x, const std::vector<float> & y) {
        for (int i = 0; i < (int) x.size(); ++i) x[i] *= y[i];
        return x;
    };

    std::vector<std::vector<float>> cond(n_loops);
    const int n_freq = hparams.loop_cond_size / 2;
    const float budget = std::min(1.0f, float(n_loops) / hparams.loop_cond_max_loops);
    for (int t = 0; t < n_loops; ++t) {
        std::vector<float> emb;
        for (float value : { float(t + 1) / n_loops, budget }) {
            for (bool is_sin : { false, true }) {
                for (int i = 0; i < n_freq; ++i) {
                    const float arg = 100.0f * value * std::exp(-std::log(100.0f) * i / n_freq);
                    emb.push_back(is_sin ? std::sin(arg) : std::cos(arg));
                }
            }
        }
        auto h = head(LLM_TENSOR_LOOP_COND_UP, emb);
        for (auto & v : h) v /= 1.0f + std::exp(-v);
        cond[t] = head(LLM_TENSOR_LOOP_COND_DOWN, h);
    }

    struct vector_data { ggml_tensor ** dst; std::vector<float> values; };
    std::map<ggml_backend_buffer_type_t, std::vector<vector_data>> pending;

    int t = -1;
    for (int il = 0; il < (int) model.layers.size(); ++il) {
        auto & layer = model.layers[il];
        const int ip = hparams.phys_layer(il);
        auto & out = pending[no_data ? model.buft_layer[il].buft : ggml_backend_buffer_get_type(layer.attn_norm->buffer)];
        if (layer.ssm_conv1d) {
            auto conv = read(LLM_TENSOR_SSM_CONV1D, "weight", ip);
            const auto gdp = hparams.gdp_dims();
            std::rotate(conv.begin(), conv.begin() + hparams.ssm_d_conv*gdp.v_width, conv.end());
            std::rotate(conv.begin(), conv.begin() + hparams.ssm_d_conv*gdp.k_width, conv.begin() + hparams.ssm_d_conv*(gdp.k_width + gdp.q_width));
            out.push_back({ &layer.ssm_conv1d, std::move(conv) });
        }
        if (ip < (int) hparams.loop_start) {
            continue;
        }
        t += ip == (int) hparams.loop_start;
        const auto & c = cond[t];
        out.push_back({ &layer.attn_norm,          mul(read(LLM_TENSOR_ATTN_NORM, "weight", ip), head(LLM_TENSOR_LOOP_GAMMA, c, 1.0f, ip)) });
        out.push_back({ &layer.attn_norm_b,        head(LLM_TENSOR_LOOP_BETA, c, 0.0f, ip) });
        out.push_back({ &layer.loop_branch_scale,  head(LLM_TENSOR_LOOP_GATE, c, 1.0f, ip) });
        out.push_back({ &layer.loop_adapter_scale, head(LLM_TENSOR_LOOP_ADAPTER_GATE, c, 0.0f, ip) });
        if (ip == (int) hparams.loop_start) {
            auto rate = read(LLM_TENSOR_STATE_ALPHA, "weight");
            for (auto & v : rate) v = std::log1p(std::exp(v));
            out.push_back({ &layer.loop_state_rate, mul(rate, head(LLM_TENSOR_LOOP_EXIT_GATE, c, t == 0 ? 1.0f : 0.0f)) });
            if (t > 0) {
                out.push_back({ &layer.loop_entry_norm,   mul(read(LLM_TENSOR_LOOP_ENTRY_NORM, "weight"), head(LLM_TENSOR_LOOP_ENTRY_GAMMA, c, 1.0f)) });
                out.push_back({ &layer.loop_entry_norm_b, head(LLM_TENSOR_LOOP_ENTRY_BETA, c) });
                out.push_back({ &layer.loop_input_scale,  head(LLM_TENSOR_LOOP_INPUT_MIX,  c) });
            }
        }
    }

    for (auto & [buft, vectors] : pending) {
        auto ctx = ggml_init({ vectors.size()*ggml_tensor_overhead(), nullptr, true });
        model.ctxs.push_back(ctx);
        for (auto & v : vectors) {
            *v.dst = *v.dst ? ggml_new_tensor(ctx, GGML_TYPE_F32, GGML_MAX_DIMS, (*v.dst)->ne) : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, v.values.size());
        }
        if (no_data) {
            continue;
        }
        auto buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (!buf) {
            throw std::runtime_error("dory2: failed to allocate the loop conditioning vectors");
        }
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        model.bufs.push_back(buf);
        for (auto & v : vectors) {
            ggml_backend_tensor_set(*v.dst, v.values.data(), 0, ggml_nbytes(*v.dst));
        }
    }
}

static std::unique_ptr<llama_model> llm_make_dory2_loop_draft(const llama_model & model) {
    const auto & hp = model.hparams;
    auto draft = std::make_unique<llama_model>();

    draft->arch            = model.arch;
    draft->hparams         = hp;
    draft->vocab           = model.vocab;
    draft->tensors_by_name = model.tensors_by_name;
    draft->swa_compress    = model.swa_compress;
    draft->split_mode      = model.split_mode;
    draft->main_gpu        = model.main_gpu;
    draft->n_gpu_layers    = model.n_gpu_layers;
    draft->rpc_servers     = model.rpc_servers;
    draft->devices         = model.devices;
    draft->splits          = model.splits;
    draft->tensor_overrides     = model.tensor_overrides;
    draft->default_layer_device = model.default_layer_device;
    draft->buft_layer      = model.buft_layer;
    draft->layers          = model.layers;
    draft->tok_embd        = model.tok_embd;
    draft->output_norm     = model.output_norm;
    draft->output          = model.output;
    draft->state_update    = model.state_update;
    draft->state_update_b  = model.state_update_b;

    auto & dhp = draft->hparams;
    const uint32_t first = hp.loop_end;
    const uint32_t skip  = (hp.loop_end - hp.loop_start) * (hp.n_loops - 1);
    auto drop = [&](auto & v) { v.erase(v.begin() + first, v.begin() + first + skip); };
    drop(draft->layers);
    drop(draft->buft_layer);
    drop(draft->default_layer_device);
    for (uint32_t il = first; il + skip < hp.n_layer; ++il) {
        dhp.n_head_arr[il]          = hp.n_head_arr[il + skip];
        dhp.n_head_kv_arr[il]       = hp.n_head_kv_arr[il + skip];
        dhp.recurrent_layer_arr[il] = hp.recurrent_layer_arr[il + skip];
    }
    dhp.n_loops = 1;
    dhp.n_layer = dhp.n_layer_all = hp.n_layer - skip;

    llm_prepare_dory2(*draft);
    return draft;
}

// Mainline GGUFs store the MiniMax-M3 indexer projections as F32, although their values are usually exact in BF16.
static void llm_minimaxm3_indexer_to_bf16(llama_model & model, bool uses_mmap) {
    std::vector<ggml_tensor *> exact;
    size_t nbytes = 0;
    for (auto & l : model.layers) {
        for (auto t : { l.indexer_q_proj, l.indexer_k_proj }) {
            if (!t || t->type != GGML_TYPE_F32) continue;
            const uint32_t * u = (const uint32_t *)t->data;
            const int64_t n = ggml_nelements(t);
            int64_t i = 0;
            while (i < n && (u[i] & 0xffff) == 0) ++i;
            if (i < n) continue;
            exact.push_back(t);
            nbytes += n*sizeof(ggml_bf16_t);
        }
    }
    if (exact.empty()) return;

    char * dst = nullptr;
    if (uses_mmap) {
        model.aux_buffer.resize((nbytes + sizeof(float) - 1)/sizeof(float));
        dst = (char *)model.aux_buffer.data();
    }
    std::vector<ggml_bf16_t> tmp;
    for (auto t : exact) {
        const uint32_t * u = (const uint32_t *)t->data;
        const int64_t n = ggml_nelements(t);
        tmp.resize(n);
        // exact since the low half is zero; ggml_fp32_to_bf16_row would flush subnormals with AVX512_BF16
        for (int64_t i = 0; i < n; ++i) tmp[i].bits = u[i] >> 16;
        if (dst) {
            t->data = dst;
            dst += n*sizeof(ggml_bf16_t);
        }
        std::memcpy(t->data, tmp.data(), n*sizeof(ggml_bf16_t));
        t->type  = GGML_TYPE_BF16;
        t->nb[0] = sizeof(ggml_bf16_t);
        for (int j = 1; j < GGML_MAX_DIMS; ++j) t->nb[j] = t->nb[j-1]*t->ne[j-1];
    }
    LLAMA_LOG_INFO("%s: %d F32 indexer tensors are exact in BF16, converted (%.2f MiB)\n", __func__,
            (int) exact.size(), nbytes/1024./1024.);
}

// Backend (reg) enumeration
static bool striequals(const char* a, const char* b) {
    for (; *a && *b; a++, b++) {
        if (std::tolower(*a) != std::tolower(*b)) {
            return false;
        }
    }
    return *a == *b;
}

ggml_backend_t llama_context::ggml_backend_by_name(const char* name) {
    for (auto backend : backends) {
        const char* backend_name = ggml_backend_name(backend);
        if (striequals(backend_name, name)) {
            return backend;
        }
    }
    return nullptr;
}

static bool item_in_list(const std::vector<std::string>& devices, const char* name) {
    for (auto& device : devices) {
        if (striequals(device.c_str(), name)) {
            return true;
        }
    }
    return false;
}

static void ggml_backend_add_from_device(llama_context* ctx, ggml_backend_t backend) {
    const char* name = ggml_backend_name(backend);
    if (ctx->cparams.devices.size()) {
        if (item_in_list(ctx->cparams.devices, name)) {
            ctx->backends.push_back(backend);
        }
    } else {
        ctx->backends.push_back(backend);
    }
}

static bool is_model_split_supported(const llama_model & model) {
    static std::unordered_set<llm_arch> k_supported = {
        LLM_ARCH_LLAMA,
        LLM_ARCH_QWEN3MOE,
        LLM_ARCH_GLM4_MOE,
        LLM_ARCH_MISTRAL3,
        LLM_ARCH_COMMAND_R,
        LLM_ARCH_COHERE2,
        LLM_ARCH_COHERE2_MOE,
        LLM_ARCH_MIMO2,
        LLM_ARCH_QWEN3,
        LLM_ARCH_QWEN3VL,
        LLM_ARCH_HUNYUAN_MOE,
        LLM_ARCH_HY_V3,
        LLM_ARCH_OPENAI_MOE,
        LLM_ARCH_ERNIE4_5_MOE,
        LLM_ARCH_MINIMAX_M2,
        LLM_ARCH_MINIMAX_M3,
        LLM_ARCH_SEED_OSS,
        LLM_ARCH_STEP35,
        LLM_ARCH_LAGUNA,
        //LLM_ARCH_QWEN3NEXT,
        LLM_ARCH_QWEN35,
        LLM_ARCH_QWEN35MOE,
        LLM_ARCH_FLINT,
        LLM_ARCH_GEMMA4,
        LLM_ARCH_GEMMA4_MTP,
        LLM_ARCH_GEMMA4_ASSISTANT,
        LLM_ARCH_DEEPSEEK2,
        LLM_ARCH_GLM_DSA,
        LLM_ARCH_MISTRAL4,
        LLM_ARCH_MELLUM,
        LLM_ARCH_LAGUNA,
        LLM_ARCH_MUSE_GLIMMER,
        LLM_ARCH_MINICPM5_MOE,
    };
    auto it =  k_supported.find(model.arch);
    return it != k_supported.end();
}

// Prism models (ternary packs that declare prism.hadamard.*, e.g. Ternary Bonsai): their weights
// are stored Hadamard-folded and the activation-side rotations are not split-aware, so split
// mode 'graph' mis-computes them. Fall back to 'layer' like the other unsupported models.
static bool is_prism_model(llama_model_loader & ml) {
    uint32_t version = 0;
    return ml.get_key("prism.hadamard.version", version, false);
}

struct expert_tensors {
    ggml_tensor * up = nullptr;
    ggml_tensor * gate = nullptr;
    ggml_tensor * down = nullptr;
};

static uint32_t llama_qsa_spare(const llama_model & model, uint32_t n_ctx, int32_t dsa_top_k, int32_t n_seq_max) {
    const auto & hp = model.hparams;
    if (model.arch != LLM_ARCH_QWEN4EXP || hp.indexer_head_size == 0) {
        return 0;
    }
    const uint32_t budget = dsa_top_k > 0 ? dsa_top_k : hp.indexer_top_k;
    const uint32_t r = *std::max_element(hp.dsv4_compress_ratios.begin(), hp.dsv4_compress_ratios.begin() + hp.n_layer);
    return (n_ctx > budget || n_seq_max > 1) && r > 1 ? r - 1 : 0;
}

static std::pair<std::vector<double>, double> get_layer_sizes(const llama_model_loader & ml, const llama_model & model,
        ggml_type cache_type_k, ggml_type cache_type_v, ggml_type idx_type_k, uint32_t max_ctx_size, int mla_attn, int n_seq_max, int n_ubatch,
        int amb, int worst_case_tokens, bool flash_attn, bool swa_compress,
        std::vector<expert_tensors> & experts) {
    int n_layer = model.hparams.n_layer;
    // Exact per-layer visit counts for looped models.
    std::vector<int> loop_visits;
    if (model.hparams.n_layer_phys > 0 && model.hparams.n_layer_all > model.hparams.n_layer_phys) {
        loop_visits.assign(n_layer, 0);
        for (uint32_t il = 0; il < model.hparams.n_layer_all; ++il) {
            if (model.hparams.kv_slot(il) == il) {
                ++loop_visits[model.hparams.phys_layer(il)];
            }
        }
        if (model.use_loop_draft) {
            for (auto & n : loop_visits) ++n;
        }
    }
    std::vector<double> result(n_layer+1, 0);
    std::vector<double> compute(n_layer+1, 0);
    struct mla_tensors {
        ggml_tensor * wk_b  = nullptr;
        ggml_tensor * wv_b  = nullptr;
        ggml_tensor * wkv_b = nullptr;
    };
    std::vector<mla_tensors> mla_tensors;
    bool has_mla = model.is_mla_model();
    if (has_mla) {
        mla_tensors.resize(n_layer);
    }
    experts.resize(n_layer);
    std::vector<size_t> ffn_exps(n_layer, 0), ffn_shexp(n_layer, 0), ffn_dense(n_layer, 0);
    std::vector<size_t> attn(n_layer, 0);
    std::vector<bool> has_layer_norm(n_layer, false);
    size_t ow_size = 0;
    size_t embd_size = 0;
    size_t output_misc_size = 0;
    size_t mtp_size = 0;
    int gemma4_rope_layer = -1;

    if (model.arch == LLM_ARCH_GEMMA4) {
        for (int il = 0; il < n_layer; ++il) {
            if (!model.hparams.swa_layers[il]) {
                gemma4_rope_layer = il;
                break;
            }
        }
    }

    for (int i = 0; i < ml.n_tensors; ++i) {
        auto t = ml.get_weight(i)->tensor;
        std::string name(t->name);
        auto size = ggml_nbytes(t);
        if (name == "token_embd.weight") {
            embd_size = size;
            continue;
        }
        if (name == "output.weight") {
            ow_size += size;
            continue;
        }
        if (name == "output_norm.weight") {
            continue;
        }
        if (name == "token_embd_norm.weight" || name == "token_embd_norm.bias") {
            output_misc_size += size;
            continue;
        }
        if (name.find("output_hc_") == 0 || name.find("hc_head_") == 0) {
            ow_size += size;
            continue;
        }
        if ((model.arch == LLM_ARCH_DEEPSEEK41 || model.arch == LLM_ARCH_QWEN4EXP) && name == "per_layer_token_embd.weight") {
            // ple.* layout: the shared Engram table (qwen4exp: the PLE table), host-resident and read by get_rows like engram_embd
            continue;
        }
        if (model.arch == LLM_ARCH_DEEPSEEK41 && name.find(".engram_embd.weight") != std::string::npos) {
            // per-layer Engram tables (e.g. from the separate ngram GGUF) are created in the
            // input/host context and are not layer tensors; do not count them in fit sizing
            continue;
        }
        if (model.arch == LLM_ARCH_GEMMA4 || model.arch == LLM_ARCH_RAON1_NANO) {
            if (name == "per_layer_token_embd.weight" ||
                name == "per_layer_model_proj.weight" ||
                name == "per_layer_proj_norm.weight") {
                output_misc_size += size;
                continue;
            }
            if (name == "rope_freqs.weight") {
                if (gemma4_rope_layer >= 0) {
                    result[gemma4_rope_layer] += size;
                }
                continue;
            }
        }
        if (name == "mtp_pre_proj.weight"  || name == "mtp_post_proj.weight" ||
            name == "mtp_centroids.weight" || name == "mtp_token_ordering.weight" ||
            name == "nextn.post_projection.weight" || name == "nextn.pre_projection.weight" ||
            name == "rope_freqs.weight") {
            continue;
        }
        if (name == "dflash_fc.weight" || name == "dflash_hidden_norm.weight" ||
                (model.arch == LLM_ARCH_DFLASH2 &&
                (name == "fc.weight" || name == "output_norm.weight" ||
                 name == "selector_predecessor.weight" || name == "selector_successor.weight" ||
                 name == "selector_hidden.weight" || name == "enc.output_norm.weight")) ||
                (model.arch == LLM_ARCH_DFLASH &&
                (name == "fc.weight" || name == "enc.output_norm.weight")) ||
                name.rfind("dflash_aux_hidden_norm.", 0) == 0 ||
                name == "markov_w1.weight" || name == "markov_w2.weight" ||
                name == "conf_proj.weight" || name == "conf_proj.bias") {
            output_misc_size += size;
            continue;
        }
        if ((model.arch == LLM_ARCH_INKLING2_LOOP && (name == "output_res_query.weight" ||
                name == "loop_res_query.weight" || name == "loop_kv_res_query.weight")) ||
            (model.arch == LLM_ARCH_DORY2 && (name.rfind("loop_", 0) == 0 || name.rfind("state_", 0) == 0))) {
            output_misc_size += size;
            continue;
        }
        auto pos = name.find("blk.");
        if (pos != 0) {
            LLAMA_LOG_WARN("Oops: tensor with strange name %s\n", name.c_str());
            continue;
        }
        pos += 4;
        auto pos1 = name.find('.', pos);
        if (pos1 == std::string::npos) {
            LLAMA_LOG_WARN("Oops: tensor with strange name %s\n", name.c_str());
            continue;
        }
        auto layer_string = name.substr(pos, pos1-pos);
        std::istringstream str(layer_string);
        int il; str >> il;
        const int stored = il;
        if (str.fail()) {
            LLAMA_LOG_WARN("Oops: failed to read layer index from %s for tensor %s\n", layer_string.c_str(), name.c_str());
        }
        if (model.hparams.loop_tail_sparse) {
            if (il >= (int) model.hparams.n_layer_all) {
                // MTP block, accounted with the output layer
                if (model.mtp) {
                    mtp_size += size;
                }
                continue;
            }
            if (il >= (int) model.hparams.loop_end) {
                // sparse tail: map the stored block to its physical slot
                il -= (model.hparams.loop_end - model.hparams.loop_start) * (model.hparams.n_loops - 1);
            }
        }
        if (il < 0 || il >= model.hparams.n_layer) {
            LLAMA_LOG_WARN("Oops: strange layer index %d for tensor %s\n", il, name.c_str());
            continue;
        }
        if (!model.mtp && model.hparams.nextn_predict_layers > 0 && il >= n_layer - model.hparams.nextn_predict_layers) {
            continue;
        }
        result[il] += size;
        static const std::vector<std::string> ignored_tensors{".bias", ".scale", ".nt_cols", ".nt_vals"};
        bool ignore = false;
        for (auto & ignored : ignored_tensors) {
            if (auto pos = name.rfind(ignored); pos < name.size() && name.size() - pos == ignored.size()) {
                ignore = true; break;
            }
        }
        if (ignore) {
            continue;
        }
        bool is_mla = false;
        if (has_mla) {
            if (name.find("attn_k_b.weight") != std::string::npos) {
                mla_tensors[il].wk_b = t;
                is_mla = true;
            }
            else if (name.find("attn_v_b.weight") != std::string::npos) {
                mla_tensors[il].wv_b = t;
                is_mla = true;
            }
            else if (name.find("attn_kv_b.weight") != std::string::npos) {
                mla_tensors[il].wkv_b = t;
                is_mla = true;
            }
        }
        if (!is_mla) {
            auto ttype = llm_tensor_type(model.arch, name, stored);
            if (ttype == LLM_TENSOR_UNKNOWN) {
                if (model.arch != LLM_ARCH_INKLING2_LOOP || name.find(".loop_") == std::string::npos) {
                    LLAMA_LOG_WARN("Oops: got unknown for tensor %s\n", name.c_str());
                }
                continue;
            }
            if (ttype == LLM_TENSOR_FFN_GATE_UP_EXPS || ttype == LLM_TENSOR_FFN_GATE_EXPS || ttype == LLM_TENSOR_FFN_UP_EXPS || ttype == LLM_TENSOR_FFN_DOWN_EXPS) {
                auto size = t->ne[1] * n_ubatch * model.hparams.n_expert_used * sizeof(float);
                ffn_exps[il] += size;
                if (ttype == LLM_TENSOR_FFN_GATE_UP_EXPS || ttype == LLM_TENSOR_FFN_UP_EXPS) {
                    experts[il].up = t;
                }
                else if (ttype == LLM_TENSOR_FFN_GATE_EXPS) {
                    experts[il].gate = t;
                }
                else if (ttype == LLM_TENSOR_FFN_DOWN_EXPS) {
                    experts[il].down = t;
                }
            }
            else if (ttype == LLM_TENSOR_FFN_UP_SHEXP || ttype == LLM_TENSOR_FFN_GATE_SHEXP || ttype == LLM_TENSOR_FFN_DOWN_SHEXP) {
                ffn_shexp[il] += t->ne[1] * n_ubatch * sizeof(float);
            }
            else if (ttype == LLM_TENSOR_FFN_UP || ttype == LLM_TENSOR_FFN_GATE || ttype == LLM_TENSOR_FFN_DOWN) {
                ffn_dense[il] += t->ne[1] * n_ubatch * sizeof(float);
            }
            else if (ttype == LLM_TENSOR_ATTN_Q || ttype == LLM_TENSOR_ATTN_K || ttype == LLM_TENSOR_ATTN_V) {
                attn[il] += t->ne[1] * n_ubatch * sizeof(float);
            }
            else if (ttype == LLM_TENSOR_ATTN_OUT) {
                // This assume FA. With FA, we need to have at the same time Q, K, V and FA(Q, K, V).
                // FA(Q, K, V) has the dimension t->ne[0] x n_ubatch
                attn[il] += t->ne[0] * n_ubatch * sizeof(float);
            }
            else if (ttype == LLM_TENSOR_ATTN_NORM || ttype == LLM_TENSOR_ATTN_NORM_2 || ttype == LLM_TENSOR_ATTN_OUT_NORM || ttype == LLM_TENSOR_ATTN_POST_NORM ||
                     ttype == LLM_TENSOR_FFN_NORM  || ttype == LLM_TENSOR_FFN_POST_NORM || ttype == LLM_TENSOR_LAYER_OUT_NORM) {
                has_layer_norm[il] = true;
            }
            //else {
            //    printf("Unhandled tensor %s of type %d\n", name.c_str(), int(ttype));
            //}
        }
    }
    for (int il = 0; il < n_layer; ++il) {
        auto ffn = std::max(std::max(ffn_exps[il], ffn_shexp[il]), ffn_dense[il]);
        auto inp = model.hparams.n_embd * n_ubatch * sizeof(float);
        if (has_layer_norm[il]) inp *= 2;
        ffn += inp;
        compute[il] = std::max<double>(compute[il], ffn);
    }
    if (has_mla) {
        for (int il = 0; il < n_layer; ++il) {
            auto & mla = mla_tensors[il];
            if (mla.wk_b && mla.wv_b && !mla.wkv_b) {
                auto type = ggml_is_quantized(mla.wk_b->type) ? GGML_TYPE_Q8_0 : mla.wk_b->type;
                auto wkv_b_size = ggml_row_size(type, mla.wv_b->ne[0]) * (mla.wv_b->ne[1] + mla.wk_b->ne[1]) * mla.wv_b->ne[2] * 2;
                result[il] += wkv_b_size;
            }
            else if (mla.wkv_b) {
                if (!mla.wk_b) result[il] += ggml_nbytes(mla.wkv_b)/2;
                if (!mla.wv_b) result[il] += ggml_nbytes(mla.wkv_b)/2;
            }
            if (mla_attn == 3 && mla.wv_b) {
                auto kv_f32_size = (2 * mla.wv_b->ne[1] * mla.wv_b->ne[2] * max_ctx_size * sizeof(float))/(1024.*1024.);
                //printf("wv_b: %ld x %ld x %ld -> %g\n", mla.wv_b->ne[0], mla.wv_b->ne[1], mla.wv_b->ne[2], kv_f32_size);
                int n_head = mla.wv_b->ne[2];
                int n_max_head = n_head;
                if (amb > 0 && kv_f32_size > amb) {
                    n_max_head = 1;
                    for (int niter = 2; niter < n_head; ++niter) {
                        if (n_head % niter == 0 && kv_f32_size/niter <= amb) {
                            n_max_head = n_head/niter;
                            break;
                        }
                    }
                }
                kv_f32_size = 2. * mla.wv_b->ne[1] * n_max_head * max_ctx_size * sizeof(float);
                compute[il] = std::max(compute[il], kv_f32_size);
            }
        }
    }
    if (!ow_size) ow_size = embd_size;
    result[n_layer] = ow_size + output_misc_size + mtp_size;
    const uint32_t n_reserved = GGML_PAD(llama_qsa_spare(model, max_ctx_size, -1, n_seq_max), llama_kv_cache::get_padding(flash_attn));
    LLAMA_LOG_INFO("------------------- Layer sizes:\n");
    double tot_model = 0, tot_cache = 0, max_compute = 0;
    for (int il = 0; il < n_layer; ++il) {
        const double kv_visits = loop_visits.empty() ? 1.0 : loop_visits[il];
        auto kv_size = kv_visits * model.cache_size(il, cache_type_k, cache_type_v, idx_type_k, max_ctx_size + n_reserved, mla_attn, n_seq_max, flash_attn,
                                        swa_compress, (uint32_t) n_ubatch);
        if (model.arch == LLM_ARCH_NEMOCHONK && result[il] == 0) {
            kv_size = 0;
        }
        LLAMA_LOG_INFO("Layer %2d: %9.2f, %9.2f, %9.2f   %9.2f  MiB\n", il, result[il]/1024./1024., kv_size/1024./1024., (result[il] + kv_size)/1024./1024., compute[il]/1024./1024.);
        max_compute = std::max(max_compute, compute[il]);
        tot_model += result[il];
        tot_cache += kv_size;
        result[il] += kv_size;
    }
    const bool all_logits = llm_arch_requires_all_graph_output_rows(model.arch) ||
        (model.mtp && (model.arch == LLM_ARCH_GLM4 || model.arch == LLM_ARCH_GLM4_MOE || model.arch == LLM_ARCH_OPENPANGU));
    int n_output = worst_case_tokens > 0 && !all_logits ? worst_case_tokens : n_ubatch;
    size_t output_size = model.hparams.n_vocab * n_output * sizeof(float);
    if (output_size < max_compute) output_size = max_compute;
    output_size -= max_compute;
    LLAMA_LOG_INFO("Layer %2d: %9.2f, %9.2f, %9.2f MiB (output layer)\n", n_layer, result[n_layer]/1024./1024., output_size/1024./1024., (result[n_layer] + output_size)/1024./1024.);
    result[n_layer] += output_size;
    tot_cache += output_size;
    LLAMA_LOG_INFO("--------------------------------------------------------------------------\n");
    LLAMA_LOG_INFO("Total   : %9.2f, %9.2f, %9.2f MiB\n", tot_model/1024./1024., tot_cache/1024./1024., (tot_model + tot_cache)/1024./1024.);
    return std::make_pair(std::move(result), max_compute);
}

static const llama_mmap * llama_mapping_for_data(const llama_mmaps & mappings, const void * data) {
    const uintptr_t addr = (uintptr_t) data;
    for (const auto & mapping : mappings) {
        const uintptr_t base = (uintptr_t) mapping->addr();
        if (addr >= base && addr - base < mapping->size()) {
            return mapping.get();
        }
    }
    return nullptr;
}

// Kimi-K3 reads V from the latent MLA cache; MLA=0 and MLA=1 without flash
// attention would read a V cache that K3 never allocates.
static int llama_fix_mla_attn(const llama_model & model, int mla_attn, bool flash_attn) {
    if (model.arch == LLM_ARCH_KIMI_K3 && (mla_attn == 0 || (mla_attn == 1 && !flash_attn))) {
        LLAMA_LOG_WARN("Kimi-K3: mla_attn=%d without the latent V path is not supported, using 3\n", mla_attn);
        return 3;
    }
    return mla_attn;
}

static void llm_process_nt_dim0_tensors(const llama_model & model, const std::vector<ggml_tensor *> & nt_dim0_tensors) {
    if (nt_dim0_tensors.empty()) return;

    std::vector<int32_t> columns_all, columns;
    std::vector<char> values_all, values;
    for (auto t : nt_dim0_tensors) {
        if (!t->extra) {
            throw std::runtime_error("Found tensor in the list of exact column tensors that is not split between GPUs");
        }
        auto it = model.nt_exact_map.find(t);
        if (it == model.nt_exact_map.end()) {
            throw std::runtime_error("Found tensor in the list of exact column tensors that does not have an entry in the nt_tensors map");
        }
        auto extra = (ggml_split_tensor_t *)t->extra;
        auto cols  = it->second.cols;
        auto vals  = it->second.vals;
        if (!cols || !vals) {
            throw std::runtime_error("Found bad exact columns entry");
        }
        auto cols_extra = (ggml_split_tensor_t *)cols->extra;
        auto vals_extra = (ggml_split_tensor_t *)vals->extra;
        if (!cols_extra || !vals_extra) {
            throw std::runtime_error("Found bad exact columns entry");
        }
        if (extra->n_device != cols_extra->n_device || extra->n_device != vals_extra->n_device) {
            throw std::runtime_error("Found bad exact columns entry");
        }
        const int64_t n_cols    = cols->ne[0];
        const int64_t n_expert  = cols->ne[1];
        const size_t  vals_row  = ggml_row_size(vals->type, vals->ne[0]);
        if (cols->type != GGML_TYPE_I32 || vals->ne[1] != n_cols || vals->ne[2] != n_expert) {
            throw std::runtime_error("Found bad exact columns entry");
        }
        LLAMA_LOG_DEBUG("%s: processing exact columns for tensor %s with dim0 split\n", __func__, t->name);
        LLAMA_LOG_DEBUG("    cols: %s, %ld x %ld x %ld\n", cols->name, cols->ne[0], cols->ne[1], cols->ne[2]);
        LLAMA_LOG_DEBUG("    vals: %s, %ld x %ld x %ld\n", vals->name, vals->ne[0], vals->ne[1], vals->ne[2]);
        const size_t nbytes_cols = ggml_nbytes(cols);
        const size_t nbytes_vals = ggml_nbytes(vals);
        columns_all.resize(ggml_nelements(cols));
        values_all.resize(nbytes_vals);
        bool fetched = false;
        int64_t first_col = 0;
        for (int id = 0; id < extra->n_device; ++id) {
            if (!extra->splits[id]) {
                if (cols_extra->splits[id] || vals_extra->splits[id]) {
                    throw std::runtime_error("Found bad exact columns entry");
                }
                continue;
            }
            if (!cols_extra->splits[id] || !vals_extra->splits[id]) {
                throw std::runtime_error("Found bad exact columns entry");
            }
            if (ggml_backend_buffer_is_host(cols_extra->splits[id]->buffer) || ggml_backend_buffer_is_host(vals_extra->splits[id]->buffer)) {
                throw std::runtime_error("Found exact column data on the host in split mode graph");
            }
            if (!fetched) {
                ggml_backend_tensor_get(cols_extra->splits[id], columns_all.data(), 0, nbytes_cols);
                ggml_backend_tensor_get(vals_extra->splits[id], values_all.data(),  0, nbytes_vals);
                fetched = true;
            }
            columns = columns_all;
            values  = values_all;
            const int64_t last_col = first_col + extra->splits[id]->ne[0];
            LLAMA_LOG_DEBUG("id = %d, first_col = %ld, last_col = %ld\n", id, first_col, last_col);
            for (int64_t e = 0; e < n_expert; ++e) {
                for (int64_t i = 0; i < n_cols; ++i) {
                    auto & col = columns[e*n_cols + i];
                    if (col >= first_col && col < last_col) {
                        col -= first_col;
                    } else {
                        col = 0;
                        std::memset(values.data() + (e*n_cols + i)*vals_row, 0, vals_row);
                    }
                }
            }
            ggml_backend_tensor_set(cols_extra->splits[id], columns.data(), 0, nbytes_cols);
            ggml_backend_tensor_set(vals_extra->splits[id], values.data(),  0, nbytes_vals);
            first_col = last_col;
        }
    }
}

// Returns false if canceled by progress_callback
static bool llm_load_tensors(
        llama_model_loader & ml,
        llama_model & model,
        int n_gpu_layers,
        int & mla_attn,
        enum llama_split_mode split_mode,
        int main_gpu,
        int max_gpu,
        const float * tensor_split,
        ggml_type cache_type_k,
        ggml_type cache_type_v,
        ggml_type idx_type_k,
        ggml_type extra_output_type,
        uint32_t max_ctx_size,
        int n_seq_max,
        int n_ubatch,
        int amb,
        int fit_margin,
        const int * fit_margin_array,
        int worst_case_tokens,
        bool flash_attn,
        bool swa_compress,
        bool use_mlock,
        bool validate_quants,
        bool mtp,
        bool fit,
        bool dry_run,
        llama_progress_callback progress_callback,
        void * progress_callback_user_data) {
    model.t_start_us = ggml_time_us();

    constexpr size_t k_default_mem_margin = 1024 * 1024 * 1024;

    auto & hparams = model.hparams;

    mla_attn = llama_fix_mla_attn(model, mla_attn, flash_attn);

    if (model.arch == LLM_ARCH_GEMMA4_MTP || model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        auto & all_models = llama_all_loaded_models();
        llama_model * tgt_model = nullptr;
        for (auto model : all_models) {
            if (model->arch == LLM_ARCH_GEMMA4) {
                tgt_model = model;
            }
        }
        if (tgt_model) {
            split_mode = tgt_model->split_mode;
        }
    }

    if (split_mode == LLAMA_SPLIT_MODE_GRAPH) {
        const bool unsupported_gemma_split = model.arch == LLM_ARCH_GEMMA4 && hparams.n_embd_per_layer > 0;

        if (unsupported_gemma_split) {
            LLAMA_LOG_WARN("\n=========================================================\n");
            LLAMA_LOG_WARN("Split mode 'graph' is not supported for %s\n",
                    (model.arch == LLM_ARCH_GEMMA4_MTP || model.arch == LLM_ARCH_GEMMA4_ASSISTANT) ? "Gemma 4 MTP assistant"
                                                      : "this Gemma4 variant");
            LLAMA_LOG_WARN("  => changing split mode to 'layer'\n");
            LLAMA_LOG_WARN("===========================================================\n\n");
            split_mode = LLAMA_SPLIT_MODE_LAYER;
        } else if (is_prism_model(ml)) {
            LLAMA_LOG_WARN("\n=======================================================\n");
            LLAMA_LOG_WARN("Split mode 'graph' is not supported for Prism models\n");
            LLAMA_LOG_WARN("  => changing split mode to 'layer'\n");
            LLAMA_LOG_WARN("=======================================================\n\n");
            split_mode = LLAMA_SPLIT_MODE_LAYER;
        } else if (!is_model_split_supported(model)) {
            LLAMA_LOG_WARN("\n=======================================================\n");
            LLAMA_LOG_WARN("Split mode 'graph' is not supported for this model\n");
            LLAMA_LOG_WARN("  => changing split mode to 'layer'\n");
            LLAMA_LOG_WARN("=======================================================\n\n");
            split_mode = LLAMA_SPLIT_MODE_LAYER;
        } else {
            if (model.arch == LLM_ARCH_MIMO2 && model.devices.size() > 4 && (max_gpu == 0 || max_gpu > 4)) {
                LLAMA_LOG_WARN("\n================================================================\n");
                LLAMA_LOG_WARN("Split mode 'graph' for Mimo2 does not work with more than 4 GPUs\n");
                LLAMA_LOG_WARN("  => setting max_gpu to 4\n");
                LLAMA_LOG_WARN("================================================================\n\n");
                max_gpu = 4;
            }
        }
    }
    if (split_mode == LLAMA_SPLIT_MODE_GRAPH &&
        (model.arch == LLM_ARCH_GEMMA4_MTP || model.arch == LLM_ARCH_GEMMA4_ASSISTANT)) {
        auto & all_models = llama_all_loaded_models();
        bool has_target_gemma = false;
        for (auto model : all_models) {
            if (model->arch == LLM_ARCH_GEMMA4) {
                has_target_gemma = true;
                break;
            }
        }
        if (!has_target_gemma) {
            LLAMA_LOG_WARN("\n=======================================================\n");
            LLAMA_LOG_WARN("Split mode 'graph' requested for Gemma4-assistant model\n");
            LLAMA_LOG_WARN("but no loaded Gemma4 model found.\n");
            LLAMA_LOG_WARN("  => changing split mode to 'layer'\n");
            LLAMA_LOG_WARN("=======================================================\n\n");
            split_mode = LLAMA_SPLIT_MODE_LAYER;
        }
    }

    if (iqk_has_fancy_simd()) {
        LLAMA_LOG_INFO("======================================= HAVE_FANCY_SIMD is defined\n");
    } else {
        LLAMA_LOG_INFO("======================================= HAVE_FANCY_SIMD is NOT defined\n");
    }
    if (max_ctx_size == 0) {
        max_ctx_size = model.hparams.n_ctx_train;
    }

    if (fit) {
        if (ml.tensor_buft_overrides) {
            throw std::runtime_error("Manual tensor overrides cannot be used with --fit");
        }
        if (ml.ncmoe > 0) {
            throw std::runtime_error("-ncmoe | --n-cpu-moe cannot be used with --fit");
        }
        n_gpu_layers = 999;
    }

    model.split_mode   = split_mode;
    model.main_gpu     = main_gpu;
    model.max_gpu      = max_gpu;
    model.n_gpu_layers = n_gpu_layers;
    model.mtp          = mtp;
    model.swa_compress = swa_compress;
    model.fit          = fit;

    size_t mem_margin  = fit_margin > 0 ? size_t(fit_margin)*1024*1024 : k_default_mem_margin;
    auto get_mem_margin = [mem_margin, fit_margin_array, n_gpu = int(model.devices.size()), func = __func__] (int gpu) {
        size_t result = mem_margin;
        bool have_margin_override = false;
        if (fit_margin_array) {
            for (int i = 0; ; i += 2) {
                if (fit_margin_array[i] < 0) break;
                if (fit_margin_array[i] == gpu && fit_margin_array[i+1] >= 0) {
                    result = size_t(fit_margin_array[i+1])*1024*1024;
                    have_margin_override = true;
                }
            }
        }
        if (have_margin_override) {
            LLAMA_LOG_INFO("%s: using %0.2f MiB as fit margin for GPU %d\n", func, result/1024./1024., gpu);
        }
        return result;
    };

    const int n_layer     = hparams.n_layer;
    int i_gpu_start = std::max((int) hparams.n_layer - n_gpu_layers, (int) 0);
    bool use_mmap_buffer = true;

    // there is very little benefit to offloading the input layer, so always keep it on the CPU
    model.buft_input = llama_default_buffer_type_cpu(true);

    model.buft_layer.resize(n_layer);

    // assign cpu layers
    for (int i = 0; i < i_gpu_start; ++i) {
        model.buft_layer[i] = llama_default_buffer_type_cpu(true);
    }

    std::vector<size_t> device_mem(model.devices.size());
    for (int i = 0; i < int(device_mem.size()); ++i) {
        device_mem[i] = llama_get_device_memory(model, model.devices[i]);
        auto this_margin = get_mem_margin(i);
        if (device_mem[i] > this_margin) {
            device_mem[i] -= this_margin;
        } else {
            LLAMA_LOG_WARN("Free memory %zu MiB on device %d is less the %zu MiB safety margin\n", device_mem[i]/(1024*1024), model.devices[i], this_margin/(1024*1024));
            device_mem[i] = 0;
        }
    }

    if (int device_count = model.devices.size(); device_count > 1) {
        bool all_zero = tensor_split == nullptr || std::all_of(tensor_split, tensor_split + device_count, [](float x) { return x == 0.0f; });
        std::vector<float> splits(device_count);
        if (all_zero) {
            // default split, by free memory
            for (int i = 0; i < device_count; ++i) {
                splits[i] = device_mem[i];
            }
        } else {
            std::copy(tensor_split, tensor_split + device_count, splits.begin());
        }

        // sum and normalize the splits to get the split points
        float split_sum = 0.0f;
        for (int i = 0; i < device_count; ++i) {
            split_sum += splits[i];
            splits[i] = split_sum;
        }
        for (int i = 0; i < device_count; ++i) {
            splits[i] /= split_sum;
        }
        model.splits = std::move(splits);
    } else {
        model.splits = { 1.0f };
    }

    int device_count = model.splits.size();
    if (device_count < 2 && model.split_mode == LLAMA_SPLIT_MODE_GRAPH) {
        throw std::runtime_error("It is not possible to use split mode 'graph' with less than 2 devices");
    }
    if (fit && device_count > 1) {
        model.main_gpu = device_count - 1;
    }

    if (model.is_mla_model()) {
        if (model.n_gpu_layers > 0 && model.n_gpu_layers < model.hparams.n_layer && mla_attn != 3) {
            LLAMA_LOG_WARN("=============================================================================\n");
            LLAMA_LOG_WARN("MLA models with ngl < n_layer and split mode graph do not work with mla = %d\n", mla_attn);
            LLAMA_LOG_WARN("    => changing mla to 3\n");
            LLAMA_LOG_WARN("=============================================================================\n");
            mla_attn = 3;
        }
    }

    model.default_layer_device = std::vector<int32_t>(hparams.n_layer+1, device_count-1);
    std::vector<llama_model_tensor_buft_override> overrides;
    // device_count comes from model.splits (at least 1), but device_mem below is sized by
    // model.devices, which is empty on a CPU-only run of a CUDA build (no GPU present or
    // -ngl 0). This block indexes device_mem[id] for id < device_count, so it reads out of
    // bounds and crashes unless we also require a non-empty GPU device list. CPU-only
    // placement is already handled above, so skipping this block is safe.
    if (device_count > 0 && !model.devices.empty()) {
        std::vector<expert_tensors> experts;
        auto [layer_sizes, max_compute] = get_layer_sizes(ml, model, cache_type_k, cache_type_v, idx_type_k, max_ctx_size, mla_attn, n_seq_max, n_ubatch,
                amb, worst_case_tokens, flash_attn, swa_compress, experts);
        size_t required_mem = 0;
        for (int i = 0; i <= n_layer; ++i) {
            required_mem += layer_sizes[i];
        }
        bool has_experts = false;
        for (int il = 0; il < n_layer; ++il) {
            if (experts[il].down || experts[il].up || experts[il].gate) {
                has_experts = true;
                break;
            }
        }
        size_t available_mem = 0;
        for (int id = 0; id < device_count; ++id) {
            if (device_mem[id] > max_compute) {
                available_mem += device_mem[id] - max_compute;
            } else {
                LLAMA_LOG_WARN("Free memory %zu MiB on device %d is less the required compute buffer size %g MiB\n", device_mem[id]/(1024*1024), model.devices[id], max_compute/(1024*1024));
            }
        }
        LLAMA_LOG_INFO("Memory required for model tensors + cache: %.f MiB\n", required_mem/(1024.*1024.));
        LLAMA_LOG_INFO("Memory available on all devices - compute: %.f MiB\n", available_mem/(1024.*1024.));
        // Do not adjust the splits if the use has provided their own
        if (required_mem > available_mem && !tensor_split) {
            float sum = 0;
            for (int id = 0; id < device_count; ++id) {
                device_mem[id] = device_mem[id] > max_compute ? device_mem[id] - max_compute : 0;
                sum += device_mem[id];
                model.splits[id] = sum;
            }
            if (sum > 0) {
                for (int id = 0; id < device_count; ++id) {
                    model.splits[id] /= sum;
                }
            }
        }
        if (device_count > 1) {
            int n_last = n_layer;
            if (n_gpu_layers > n_layer) ++n_last;
            double sum = max_compute * device_count;
            for (int i = i_gpu_start; i < n_last; ++i) sum += layer_sizes[i];
            int last = i_gpu_start;
            float loaded_sum = 0;
            for (int id = 0; id < device_count; ++id) {
                loaded_sum += max_compute;
                float split_size = model.splits[id]*sum;
                int il = last;
                for (; il < n_last; ++il) {
                    if (loaded_sum + layer_sizes[il] <= split_size) {
                        model.default_layer_device[il] = id;
                        loaded_sum += layer_sizes[il];
                        if (required_mem <= available_mem) {
                            LLAMA_LOG_INFO("Setting default device in layer %2d to %d\n", il, id);
                        }
                    } else {
                        if (loaded_sum + layer_sizes[il] - split_size < split_size - loaded_sum) {
                            if (required_mem <= available_mem) {
                                LLAMA_LOG_INFO("Setting default device in layer %2d to %d\n", il, id);
                            }
                            model.default_layer_device[il] = id;
                            loaded_sum += layer_sizes[il++];
                        }
                        break;
                    }
                }
                last = il;
            }
        }
        if (fit && required_mem > available_mem) {
            auto buft = ggml_backend_cpu_buffer_type();
            if (has_experts) {
            if (model.split_mode == LLAMA_SPLIT_MODE_GRAPH) {
                auto cur_mem = required_mem;
                int n_override = 0;
                for (int il = 0; il < n_layer; ++il) {
                    bool has_experts = false;
                    if (experts[il].down) {
                        cur_mem -= ggml_nbytes(experts[il].down);
                        has_experts = true;
                    }
                    if (experts[il].up) {
                        cur_mem -= ggml_nbytes(experts[il].up);
                        has_experts = true;
                    }
                    if (experts[il].gate) {
                        cur_mem -= ggml_nbytes(experts[il].gate);
                        has_experts = true;
                    }
                    if (has_experts) {
                        LLAMA_LOG_INFO("Adding experts CPU overrides for layer %d\n", il);
                        std::string pattern = "blk\\." + std::to_string(il) + "\\.(ffn_(up|down|gate|gate_up)_exps\\.(weight|scale))";
                        auto & o = overrides.emplace_back();
                        o.pattern = strdup(pattern.c_str());
                        o.buft = buft;
                        ++n_override;
                    }
                    if (cur_mem <= available_mem - max_compute) {
                        LLAMA_LOG_INFO("Estimated memory use for split mode `graph' is %zu MiB after adding %d overrides, which is less than available memory of %zu MiB\n",
                                cur_mem/(1024*1024), n_override, size_t(available_mem - max_compute)/(1024*1024));
                        break;
                    }
                }
                if (cur_mem > available_mem) {
                    if (n_override > 0) {
                        LLAMA_LOG_ERROR("Required memory %zu MiB is still greater than available memory %zu MiB after overriding all MoE tensors to CPU\n",
                                cur_mem/(1024*1024), available_mem/(1024*1024));
                    } else {
                        LLAMA_LOG_ERROR("No MoE tensors in model and required memory %zu MiB greater than available memory %zu MiB.\n",
                                cur_mem/(1024*1024), available_mem/(1024*1024));
                        LLAMA_LOG_ERROR("Note: auto-fit currently only works for MoE models\n");
                    }
                    throw std::runtime_error("Unable to auto-fit model");
                }
                int id = model.default_layer_device[n_layer];
                if (device_mem[id] <= layer_sizes[n_layer]) {
                    LLAMA_LOG_ERROR("Not enough memory in device %d to offload the output layer\n", id);
                    throw std::runtime_error("Unable to auto-fit model");
                }
                device_mem[id] -= layer_sizes[n_layer];
                if (!tensor_split) {
                    float sum = 0;
                    for (int id = 0; id < int(model.splits.size()); ++id) {
                        sum += device_mem[id];
                        model.splits[id] = sum;
                    }
                    if (sum > 0) {
                        LLAMA_LOG_INFO("=== Adjusted device splits for split mode graph:\n");
                        float last_split = 0;
                        for (int id = 0; id < int(model.splits.size()); ++id) {
                            model.splits[id] /= sum;
                            LLAMA_LOG_INFO("Device %2d: %zu MiB -> split = %g\n", id, device_mem[id]/(1024*1024), model.splits[id] - last_split);
                            last_split = model.splits[id];
                        }
                    } else {
                        throw std::runtime_error("Unable to auto-fit model");
                    }
                }
            } else {
                for (int id = 0; id < device_count; ++id) {
                    size_t mem = 0;
                    for (int il = 0; il <= n_layer; ++il) {
                        if (model.default_layer_device[il] == id) {
                            mem += layer_sizes[il];
                        }
                    }
                    size_t cur_mem = mem;
                    int n_override = 0;
                    if (cur_mem > device_mem[id]) {
                        for (int il = n_layer-1; il >= 0; --il) {
                            if (model.default_layer_device[il] != id) continue;
                            bool has_experts = false;
                            if (experts[il].down) {
                                cur_mem -= ggml_nbytes(experts[il].down);
                                has_experts = true;
                            }
                            if (experts[il].up) {
                                cur_mem -= ggml_nbytes(experts[il].up);
                                has_experts = true;
                            }
                            if (experts[il].gate) {
                                cur_mem -= ggml_nbytes(experts[il].gate);
                                has_experts = true;
                            }
                            if (has_experts) {
                                LLAMA_LOG_INFO("Adding experts CPU overrides for layer %d in device %d\n", il, id);
                                std::string pattern = "blk\\." + std::to_string(il) + "\\.(ffn_(up|down|gate|gate_up)_exps\\.(weight|scale))";
                                auto & o = overrides.emplace_back();
                                o.pattern = strdup(pattern.c_str());
                                o.buft = buft;
                                ++n_override;
                            }
                            if (cur_mem <= device_mem[id]) {
                                LLAMA_LOG_INFO("Memory use in device %d is %zu MiB after adding %d overrides, which is less than available memory of %zu MiB\n",
                                        id, cur_mem/(1024*1024) ,n_override, device_mem[id]/(1024*1024));
                                break;
                            }
                        }
                    }
                    if (cur_mem > device_mem[id]) {
                        if (n_override > 0) {
                            LLAMA_LOG_ERROR("Required memory %zu MiB in device %d is still greater than available memory %zu MiB after overriding all MoE tensors to CPU\n",
                                    cur_mem/(1024*1024), id, device_mem[id]/(1024*1024));
                        } else {
                            LLAMA_LOG_ERROR("No MoE tensors in layers assigned to device %d, and required memory %zu MiB greater than available memory %zu MiB.\n",
                                    id, cur_mem/(1024*1024), available_mem/(1024*1024));
                        }
                        throw std::runtime_error("Unable to auto-fit model");
                    }
                }
            }
            } else {
                if (model.arch == LLM_ARCH_DORY2) {
                    // large batches copy the K/V cache of the layers on the CPU to the GPU, two layers at a time
                    size_t kv = 0;
                    for (int il = 0; il < n_layer; ++il) {
                        kv = std::max(kv, model.cache_size(il, cache_type_k, cache_type_v, idx_type_k, max_ctx_size, mla_attn,
                                    n_seq_max, flash_attn, swa_compress, n_ubatch));
                    }
                    size_t copies = 2*kv + sizeof(ggml_fp16_t)*max_ctx_size*n_ubatch;
                    if (model.use_loop_draft) copies *= 2;
                    for (auto & mem : device_mem) mem -= std::min(mem, copies);
                }
                int id = model.devices.size() - 1;
                for (int il = n_layer; il >= 0; --il) {
                    if (device_mem[id] >= layer_sizes[il]) {
                        device_mem[id] -= layer_sizes[il];
                        model.default_layer_device[il] = id;
                        LLAMA_LOG_INFO("Setting layer %d to device %d\n", il, id);
                    } else {
                        --id;
                        if (id >= 0) {
                            ++il;
                        } else {
                            i_gpu_start = il+1;
                            break;
                        }
                    }
                }
                for (int il = 0; il < i_gpu_start; ++il) {
                    model.default_layer_device[il] = -1;
                    if (il < n_layer) {
                        model.buft_layer[il] = llama_default_buffer_type_cpu(true);
                    }
                }
            }
        }
    }
    if ((model.arch == LLM_ARCH_GEMMA4_MTP || model.arch == LLM_ARCH_GEMMA4_ASSISTANT) && split_mode == LLAMA_SPLIT_MODE_LAYER && device_count > 0 && n_gpu_layers > 0) {
        const int mtp_device = device_count - 1; //std::clamp(main_gpu, 0, device_count - 1);

        LLAMA_LOG_INFO("%s: Gemma 4 MTP assistant forcing layer placement to GPU %d under layer split\n",
                __func__, mtp_device);

        for (int i = i_gpu_start; i < n_layer; ++i) {
            model.default_layer_device[i] = mtp_device;
        }
        if (n_gpu_layers > n_layer) {
            model.default_layer_device[n_layer] = mtp_device;
        }
    }

    // assign the repeating layers to the devices according to the splits
    if (split_mode == LLAMA_SPLIT_MODE_LAYER) {
        for (int i = i_gpu_start; i < n_layer; ++i) {
            model.buft_layer[i] = llama_default_buffer_type_offload(model, model.devices[model.default_layer_device[i]]);
        }
        // assign the output layer
        if (n_gpu_layers > n_layer) {
            model.buft_output = llama_default_buffer_type_offload(model, model.devices[model.default_layer_device[n_layer]]);
        } else {
            model.buft_output = llama_default_buffer_type_cpu(true);
        }
    } else {
        ggml_backend_buffer_type_t split_buft;
        if (split_mode == LLAMA_SPLIT_MODE_GRAPH && model.splits.size() > 1) {
            split_buft = llama_default_buffer_type_split(model, model.devices[main_gpu]);
            model.split_buft = split_buft;
        } else {
            // LLAMA_SPLIT_MODE_NONE or LLAMA_SPLIT_MODE_LAYER in backends where it is not supported
            split_buft = llama_default_buffer_type_offload(model, model.devices[main_gpu]);
        }
        // assign the repeating layers
        for (int i = i_gpu_start; i < n_layer; ++i) {
            auto buft_layer = llama_default_buffer_type_offload(model, model.devices[model.default_layer_device[i]]);
            model.buft_layer[i] = { split_buft, buft_layer };
        }
        // assign the output layer
        if (n_gpu_layers > n_layer) {
            model.buft_output = {
                split_buft,
                llama_default_buffer_type_offload(model, model.devices[model.default_layer_device[n_layer]])
            };
        } else if (n_gpu_layers > 0) {
            // Under partial -ngl with -sm graph, route output to the GPU buffer
            // to avoid synchronization issues between the GPU where the last
            // REDUCE op is performed and the CPU, where the fused RMS norm and
            // mul_mat with the output tensor would be performed if left on the CPU.
            int last_gpu_layer = (int)n_layer - 1;
            int dev = model.default_layer_device.empty() || last_gpu_layer < 0
                    ? 0 : std::max(0, model.default_layer_device[last_gpu_layer]);
            model.buft_output = llama_default_buffer_type_offload(model, dev);
        } else {
            model.buft_output = llama_default_buffer_type_cpu(true);
        }
    }

    if (!overrides.empty()) {
        auto & last = overrides.emplace_back();
        last.pattern = nullptr;
        ml.tensor_buft_overrides = overrides.data();
        model.tensor_overrides = true;
    }

    auto cth = create_tensors_helper_interface::instance(ml, model);

    auto ctx_size = cth->get_ctx_size();
    auto & ctx_map = cth->get_ctx_map();

    LLAMA_LOG_INFO("%s: ggml ctx size = %7.2f MiB\n", __func__, model.ctxs.size()*ctx_size/1024.0/1024.0);

    if (hparams.n_expert > 0 && hparams.n_expert_used == 0) {
        throw std::runtime_error("model has expert layers but no expert layers are used");
    }

    use_mmap_buffer = cth->create_tensors();

    // Keep file mappings for deferred tables when the mmap path is off; the loader
    // decides per tensor whether a weight is copied or aliased.
    bool keep_ple_mapping = false;
    const bool mmap_disabled = !ml.use_mmap; // --no-mmap / -rtr
    if (ml.defer_ple && !ml.ple_tensor_index.empty() && (!use_mmap_buffer || mmap_disabled)) {
        keep_ple_mapping = true;
        ml.use_mmap = true;
        ml.defer_copy_dense = !ml.repack_tensors;
        model.defer_ple_copies = !mmap_disabled;
        if (mmap_disabled && !ml.repack_tensors) {
            LLAMA_LOG_WARN("%s: mmap is disabled: file mappings are kept for %.2f GiB of deferred tables\n",
                    __func__, ml.ple_tensor_index.deferred_bytes / 1024.0 / 1024.0 / 1024.0);
        } else {
            LLAMA_LOG_INFO("%s: keeping file mappings for %.2f GiB of deferred tables although the mmap buffer path is off\n",
                    __func__, ml.ple_tensor_index.deferred_bytes / 1024.0 / 1024.0 / 1024.0);
        }
    }
    if (!use_mmap_buffer && !keep_ple_mapping) {
        ml.use_mmap = false;
    }

    bool defer_expert_mmap = ml.should_defer_expert_mmaps();
    if (defer_expert_mmap && use_mlock) {
        LLAMA_LOG_WARN("%s: deferred expert loading disabled because mlock keeps mmap ranges resident\n", __func__);
        defer_expert_mmap = false;
    }
    if (defer_expert_mmap && (ml.check_tensors || validate_quants)) {
        LLAMA_LOG_WARN("%s: deferred expert loading disabled because tensor validation would fault expert pages eagerly\n", __func__);
        defer_expert_mmap = false;
    }

    bool defer_ple_mmap = ml.should_defer_ple_mmaps();
    if (defer_ple_mmap && use_mlock) {
        // Dense weights are mlocked; deferred sparse tables stay file-backed and unlocked
        // so they can be shared through the page cache between instances.
        LLAMA_LOG_INFO("%s: deferred sparse tables stay file-backed and are not mlocked\n", __func__);
    }
    if (ml.defer_ple && !ml.use_mmap && !ml.ple_tensor_index.empty()) {
        LLAMA_LOG_WARN("%s: --defer-ple had no effect: creating the tensors disabled mmap\n", __func__);
    }

    ml.done_getting_tensors();

#if defined(_WIN32)
    // Device tensors stream from disk; bulk prefetch would only pollute RAM.
    bool win_skip_bulk_prefetch = false;
    for (auto & it : ctx_map) {
        if (it.first != llama_default_buffer_type_cpu(true) && it.first != ggml_backend_cpu_buffer_type()) {
            win_skip_bulk_prefetch = true;
            break;
        }
    }
#elif defined(GGML_USE_CUDA)
    for (int i = 0; i < ggml_backend_cuda_get_device_count(); ++i) {
        if (ggml_backend_cuda_is_integrated(i)) {
            ml.integrated_bufts.push_back(ggml_backend_cuda_buffer_type(i));
        }
    }
    bool igpu_skip_bulk_prefetch = false;
    for (auto & it : ctx_map) {
        if (ggml_get_first_tensor(it.second) != nullptr &&
            std::find(ml.integrated_bufts.begin(), ml.integrated_bufts.end(), it.first) != ml.integrated_bufts.end()) {
            igpu_skip_bulk_prefetch = true;
            break;
        }
    }
#endif

    // --dry-run skips MAP_POPULATE/WILLNEED — tensor data is never read.
    ml.init_mappings(!defer_expert_mmap && !dry_run
#if defined(_WIN32)
        && !win_skip_bulk_prefetch
#elif defined(GGML_USE_CUDA)
        && !igpu_skip_bulk_prefetch
#endif
        , use_mlock ? &model.mlock_mmaps : nullptr, ml.use_thp);

    // dropping a range discards an anonymous huge-page mapping, so test the mapping and not the -thp flag
    if (ml.has_anonymous_mapping()) {
        if (defer_expert_mmap) {
            LLAMA_LOG_WARN("%s: deferred expert loading disabled because the model is mapped on huge pages\n", __func__);
            defer_expert_mmap = false;
        }
        if (defer_ple_mmap) {
            LLAMA_LOG_WARN("%s: deferred per-layer token embedding disabled because the model is mapped on huge pages\n", __func__);
            defer_ple_mmap = false;
        }
    }
    // Deferred experts already decide where these bytes live; keep them aliased.
    if (defer_expert_mmap) {
        ml.defer_copy_dense = false;
    }
    if (defer_ple_mmap && !dry_run) {
        LLAMA_LOG_INFO("%s: deferring %.2f GiB of sparse tables to the file\n", __func__,
                ml.ple_tensor_index.deferred_bytes / 1024.0 / 1024.0 / 1024.0);
    }

    model.mappings.reserve(ml.mappings.size());

    // create the backend buffers
    std::vector<std::pair<ggml_context *, llama_buf_map>> ctx_bufs;
    ctx_bufs.reserve(ctx_map.size());

    // Ensure we have enough capacity for the maximum backend buffer we will potentially create
    size_t n_max_backend_buffer = ctx_map.size() * ml.files.size();
    model.bufs.reserve(n_max_backend_buffer);

    for (auto & it : ctx_map) {
        ggml_backend_buffer_type_t buft = it.first;
        ggml_context * ctx              = it.second;

        llama_buf_map bufs;
        bufs.reserve(n_max_backend_buffer);

        // only the mmap region containing the tensors in the model is mapped to the backend buffer
        // this is important for metal with apple silicon: if the entire model could be mapped to a metal buffer, then we could just use metal for all layers
        // this allows using partial offloading when the model size exceeds the metal buffer size, but not the RAM size
        if (ml.use_mmap && (use_mmap_buffer || keep_ple_mapping) && (buft == llama_default_buffer_type_cpu(true) || buft == ggml_backend_cpu_buffer_type())) {
            for (uint32_t idx = 0; idx < ml.files.size(); idx++) {
                void * addr = nullptr;
                size_t first, last;
                ml.get_mapping_range(&first, &last, &addr, idx, ctx);
                if (first >= last) {
                    continue;
                }
                ggml_backend_buffer_t buf = ggml_backend_cpu_buffer_from_ptr((char *) addr + first, last - first);
                if (buf == nullptr) {
                    throw std::runtime_error("unable to allocate backend CPU buffer");
                }
                model.bufs.push_back(buf);
                bufs.emplace(idx, buf);
#ifdef GGML_USE_CUDA
                // Pin only resident ranges: cudaHostRegister promises residency, which
                // cold file pages break; unpinned ranges transparently use copies.
                if (n_layer >= n_gpu_layers && !defer_ple_mmap && !ml.ple_range_overlaps(idx, first, last)) {
                    ggml_backend_cuda_register_host_buffer(
                        ggml_backend_buffer_get_base(buf),
                        ggml_backend_buffer_get_size(buf));
                } else if (n_layer >= n_gpu_layers) {
                    LLAMA_LOG_DEBUG("%s: skipped CUDA host pinning for file %u (defer-ple residency: unpinned ranges copy instead)\n",
                            __func__, idx);
                }
#endif
            }
        }
#ifdef GGML_USE_METAL
        else if (ml.use_mmap && use_mmap_buffer && buft == ggml_backend_metal_buffer_type()) {
            for (uint32_t idx = 0; idx < ml.files.size(); idx++) {
                const size_t max_size = ggml_get_max_tensor_size(ctx);
                void * addr = nullptr;
                size_t first, last;
                ml.get_mapping_range(&first, &last, &addr, idx, ctx);
                if (first >= last) {
                    continue;
                }
                ggml_backend_buffer_t buf = ggml_backend_metal_buffer_from_ptr((char *) addr + first, last - first, max_size);
                if (buf == nullptr) {
                    throw std::runtime_error("unable to allocate backend metal buffer");
                }
                model.bufs.push_back(buf);
                bufs.emplace(idx, buf);
            }
        }
#endif
        else {
            int ntensor = 0;
            for (auto t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
                ++ntensor;
            }
            if (ntensor > 0) {
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
                if (buf == nullptr) {
                    LLAMA_LOG_ERROR("Failed to allocate buffer type %s\n", ggml_backend_buft_name(buft));
                    throw std::runtime_error("unable to allocate backend buffer");
                }
                model.bufs.push_back(buf);
                if (use_mlock && ggml_backend_buffer_is_host(buf) && !ggml_backend_buffer_is_multi_buffer(buf)) {
                    model.mlock_bufs.emplace_back(new llama_mlock);
                    auto & mlock_buf = model.mlock_bufs.back();
                    mlock_buf->init   (ggml_backend_buffer_get_base(buf));
                    mlock_buf->grow_to(ggml_backend_buffer_get_size(buf));
                }
                for (uint32_t idx = 0; idx < ml.files.size(); idx++) {
                    bufs.emplace(idx, buf);
                }
            }
        }

        if (bufs.empty()) {
            LLAMA_LOG_WARN("No tensors in buffer type %s\n", ggml_backend_buft_name(buft));
            continue;
            //throw std::runtime_error("failed to allocate buffer (1)");
        }

        for (auto & buf : bufs) {
            // indicate that this buffer contains weights
            // this is used by ggml_backend_sched to improve op scheduling -> ops that use a weight are preferably scheduled to the backend that contains the weight
            ggml_backend_buffer_set_usage(buf.second, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        }

        ctx_bufs.emplace_back(ctx, bufs);
    }

    if (llama_supports_gpu_offload()) {
        const int n_gpu = std::min(n_gpu_layers, int(hparams.n_layer));

        LLAMA_LOG_INFO("%s: offloading %d repeating layers to GPU\n", __func__, n_gpu);
        if (n_gpu_layers > (int) hparams.n_layer) {
            LLAMA_LOG_INFO("%s: offloading non-repeating layers to GPU\n", __func__);
        }

        const int max_backend_supported_layers = hparams.n_layer + 1;
        const int max_offloadable_layers       = hparams.n_layer + 1;

        LLAMA_LOG_INFO("%s: offloaded %d/%d layers to GPU\n", __func__, std::min(n_gpu_layers, max_offloadable_layers), max_backend_supported_layers);
    }

    // print memory requirements
    // Split display: deferred bytes get their own line, the rest counts as resident.
    // Resident totals are grouped by backend name since is_host covers CUDA_Host too.
    auto buf_deferred_mib = [&](ggml_backend_buffer_t buf) -> double {
        if (!ggml_backend_buffer_is_host(buf) || ggml_backend_buffer_is_multi_buffer(buf)) {
            return 0.0;
        }
        const auto * base = (const uint8_t *) ggml_backend_buffer_get_base(buf);
        const size_t size = ggml_backend_buffer_get_size(buf);
        for (size_t mi = 0; mi < ml.mappings.size(); ++mi) {
            const auto & mapping = ml.mappings[mi];
            const auto * begin = (const uint8_t *) mapping->addr();
            if (size > 0 && base >= begin && base + size <= begin + mapping->size()) {
                // Only genuinely deferred ranges count; dense neighbors share the span.
                return defer_ple_mmap ? ml.ple_deferred_bytes_in((int) mi, base - begin, base - begin + size) / 1024.0 / 1024.0 : 0.0;
            }
        }
        return 0.0;
    };
    std::map<std::string, std::pair<double, int>> host_totals;
    for (ggml_backend_buffer_t buf : model.bufs) {
        if (!ggml_backend_buffer_is_host(buf)) {
            continue;
        }
        const double deferred_mib = buf_deferred_mib(buf);
        const double size_mib = ggml_backend_buffer_get_size(buf) / 1024.0 / 1024.0;
        if (deferred_mib > 0.0) {
            LLAMA_LOG_INFO("%s: %10s buffer size = %8.2f MiB (deferred, stays on file)\n", __func__, ggml_backend_buffer_name(buf), deferred_mib);
        }
        if (size_mib > deferred_mib) {
            auto & slot = host_totals[ggml_backend_buffer_name(buf)];
            slot.first += size_mib - deferred_mib;
            slot.second += 1;
        }
    }
    for (const auto & kv : host_totals) {
        LLAMA_LOG_INFO("%s: %10s buffer size = %8.2f MiB (total of %d resident buffers)\n", __func__, kv.first.c_str(), kv.second.first, kv.second.second);
    }
    for (ggml_backend_buffer_t buf : model.bufs) {
        if (ggml_backend_buffer_is_host(buf)) {
            continue;
        }
        LLAMA_LOG_INFO("%s: %10s buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf) / 1024.0 / 1024.0);
    }
#ifndef NDEBUG
    bool first_group = true;
    for (auto & it : ctx_bufs) {
        bool group_open = false;
        for (auto & kv : it.second) {
            ggml_backend_buffer_t buf = kv.second;
            if (!ggml_backend_buffer_is_host(buf)) {
                continue;
            }
            const double deferred_mib = buf_deferred_mib(buf);
            const double size_mib = ggml_backend_buffer_get_size(buf) / 1024.0 / 1024.0;
            if (size_mib == 0.0) {
                continue;
            }
            if (!group_open) {
                if (!first_group) {
                    LLAMA_LOG_DEBUG("\n");
                }
                group_open = true;
                first_group = false;
            }
            if (deferred_mib > 0.0) {
                LLAMA_LOG_DEBUG("%s: %10s buffer size = %8.2f MiB (deferred, stays on file)\n", __func__, ggml_backend_buffer_name(buf), deferred_mib);
            }
            if (size_mib > deferred_mib) {
                LLAMA_LOG_DEBUG("%s: %10s buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf), size_mib - deferred_mib);
            }
        }
    }
#endif

    // populate tensors_by_name
    for (ggml_context * ctx : model.ctxs) {
        for (auto * cur = ggml_get_first_tensor(ctx); cur != NULL; cur = ggml_get_next_tensor(ctx, cur)) {
            model.tensors_by_name.emplace_back(ggml_get_name(cur), cur);
        }
    }

#ifdef GGML_NUMA_SHARD
    // Plan plain CPU buffers together; other host backends retain their own placement.
    // Reading faults pages in, so shard must establish the policy before loading.
    if (!dry_run && ggml_numa_shard_active()) {
        if (!llama_numa_prepare_weight_load(model)) {
            throw std::runtime_error("NUMA shard: weight placement before loading failed");
        }
    }
#endif

    // load tensor data
    if (!dry_run) {
        for (auto & it : ctx_bufs) {
            ggml_context * ctx = it.first;
            auto & bufs = it.second;
            if (!ml.load_all_data(ctx, &model, bufs, use_mlock ? &model.mlock_mmaps : NULL, progress_callback, progress_callback_user_data)) {
                return false;
            }
        }

        if (defer_expert_mmap) {
            ml.drop_mmap_expert_pages();
        }

        if (defer_ple_mmap) {
            ml.apply_ple_mmap_policy();
        }
#if defined(_WIN32)
        // Without --defer-ple, fault sparse tables in synchronously (prefetch is best-effort).
        auto touch_host = [](struct ggml_tensor * t) {
            if (t && t->data && t->buffer && ggml_backend_buffer_is_host(t->buffer)) {
                volatile const char * p = (volatile const char *) t->data;
                volatile size_t acc = 0;
                for (size_t i = 0, n = ggml_nbytes(t); i < n; i += 4096) {
                    acc += p[i];
                }
                (void) acc;
            }
        };
        if (ml.use_mmap && use_mmap_buffer && !defer_ple_mmap) {
            touch_host(model.tok_embd_per_layer);
            for (auto & layer : model.layers) {
                touch_host(layer.engram_embd);
            }
        }
#endif
#if defined(_WIN32)
        // Bulk prefetch was skipped: warm file-aliased host ranges, deferred stay
        // cold, as does everything under explicit --no-mmap (fault on demand).
        if (ml.use_mmap && !use_mlock && (!mmap_disabled || ml.repack_tensors) && win_skip_bulk_prefetch) {
            struct host_range { uint32_t idx; size_t first; size_t last; };
            std::vector<host_range> host_ranges;
            for (auto & it : ctx_bufs) {
                ggml_context * ctx = it.first;
                for (auto * cur = ggml_get_first_tensor(ctx); cur != NULL; cur = ggml_get_next_tensor(ctx, cur)) {
                    if (cur->buffer == nullptr || !ggml_backend_buffer_is_host(cur->buffer) || cur->data == nullptr) {
                        continue;
                    }
                    const auto * weight = ml.get_weight(ggml_get_name(cur));
                    if (weight == nullptr) {
                        continue;
                    }
                    const size_t first = weight->offs;
                    const size_t last  = weight->offs + ggml_nbytes(cur);
                    if (defer_ple_mmap && ml.ple_range_overlaps(weight->idx, first, last)) {
                        continue;
                    }
                    // Owned/malloc'd copies are resident; warm file aliases only.
                    if (!llama_mapping_for_data(ml.mappings, cur->data)) {
                        continue;
                    }
                    host_ranges.push_back({ weight->idx, first, last });
                }
            }
            if (!host_ranges.empty()) {
                LLAMA_LOG_INFO("%s: warming %zu host ranges (device tensors streamed from disk)\n",
                        __func__, host_ranges.size());
                for (const auto & r : host_ranges) {
                    ml.mappings.at(r.idx)->prefetch_fragment(r.first, r.last);
                }
            }
        }
#endif
    }

    if (model.is_mla_model()) {
        // -sm graph/attn needs wk_b->extra populated; run prepare even under dry-run.
        const bool graph_mode = model.split_mode == LLAMA_SPLIT_MODE_GRAPH;
        if (!dry_run || graph_mode) {
            llm_prepare_mla(model, mla_attn);
        }
    }
    if (!dry_run && model.arch == LLM_ARCH_OPENPANGU) {
        llm_prepare_openpangu_param_sinks(model);
    }
    if (model.arch == LLM_ARCH_GEMMA4) {
        llm_scale_gate_inp_s(model, use_mmap_buffer || keep_ple_mapping);
    }
    if (!dry_run && model.arch == LLM_ARCH_DORY) {
        llm_fold_dory_scales(model);
    }
    if (model.arch == LLM_ARCH_DORY2) {
        llm_prepare_dory2(model);
        if (model.use_loop_draft) {
            model.loop_draft = llm_make_dory2_loop_draft(model);
        }
    }
    if (!dry_run && model.arch == LLM_ARCH_MINIMAX_M3 && model.dsa) {
        llm_minimaxm3_indexer_to_bf16(model, ml.use_mmap);
    }
    if ((model.arch == LLM_ARCH_QWEN35 || model.arch == LLM_ARCH_QWEN35MOE || model.arch == LLM_ARCH_QWEN4EXP ||
                llm_arch_is_dflash_family(model.arch)) && extra_output_type != GGML_TYPE_COUNT) {
        llm_requantize_output_tensor(model, extra_output_type);
    }
    if (const auto & nt_dim0_tensors = cth->get_nt_dim0_tensors(); !dry_run && !nt_dim0_tensors.empty()) {
        llm_process_nt_dim0_tensors(model, nt_dim0_tensors);
    }

    if (use_mmap_buffer || keep_ple_mapping) {
        for (auto & mapping : ml.mappings) {
            model.mappings.emplace_back(std::move(mapping));
        }
    }

    // Read-only check against model.mappings (ml.mappings was moved there above).
    auto tensor_is_file_aliased = [&](const struct ggml_tensor * t) -> bool {
        return keep_ple_mapping && llama_mapping_for_data(model.mappings, t->data);
    };

    if (!ml.use_mmap || keep_ple_mapping) {
        int n_modified = 0;
        for (auto& it : model.tensors_by_name) {
            if (ggml_backend_buffer_is_host(it.second->buffer)) {
                if (tensor_is_file_aliased(it.second)) {
                    continue;
                }
                if (iqk_modify_tensor(it.second)) ++n_modified;
            }
        }
        if (n_modified > 0) LLAMA_LOG_INFO("============ Modified %d tensors\n", n_modified);
    }

    if (validate_quants) {
        int nbad = 0;
        for (auto& it : model.tensors_by_name) {
            if (ggml_backend_buffer_is_host(it.second->buffer)) {
                if (!iqk_validate_tensor(it.second)) ++nbad;
            }
        }
        if (nbad > 0) {
            LLAMA_LOG_ERROR("Found %d bad tensors in model\n", nbad);
            throw std::runtime_error("Bad tensors in model");
        }
    }

    if (defer_expert_mmap && !dry_run) {
        LLAMA_LOG_INFO("%s: dense parameters loaded in %.2fs (%.2f GiB), expert parameters deferred (%.2f GiB)\n",
                __func__,
                (ggml_time_us() - model.t_start_us) / 1000000.0,
                ml.expert_tensor_index.dense_bytes / 1024.0 / 1024.0 / 1024.0,
                ml.expert_tensor_index.deferred_bytes / 1024.0 / 1024.0 / 1024.0);
    }

    // Skipped aliases inside; result always prints with -rtr to expose lost flags.
    if (ml.repack_tensors) {
        int n_repacked = 0;
        int n_skipped = 0;
        if (!ml.use_mmap || keep_ple_mapping) {
            // row views of a file weight keep the file type
            std::unordered_set<const ggml_tensor *> viewed_weights;
            for (auto& it : model.tensors_by_name) {
                if (it.second->view_src && ml.get_weight(ggml_get_name(it.second->view_src))) {
                    viewed_weights.insert(it.second->view_src);
                }
            }
            for (auto& it : model.tensors_by_name) {
                if (ggml_backend_buffer_is_host(it.second->buffer)) {
                    auto orig_type = it.second->type;
                    if (it.second->view_src || viewed_weights.count(it.second)) continue;
                    if (tensor_is_file_aliased(it.second)) {
                        if ((ggml_type) iqk_repacked_type(it.second) != it.second->type) {
                            ++n_skipped;
                        }
                        continue;
                    }
                    iqk_repack_tensor(it.second);
                    if (it.second->type != orig_type) ++n_repacked;
                }
            }
        }
        LLAMA_LOG_INFO("============ Repacked %d tensors (%d skipped file-aliased)\n", n_repacked, n_skipped);
    }

    if (model.arch == LLM_ARCH_BITNET) {
        auto set_scale = [] (ggml_tensor * w, ggml_tensor * s) {
            if (!s) {
                float one = 1;
                std::memcpy(w->op_params, &one, sizeof(one));
                return;
            }
            float scale = 1;
            if (ggml_backend_buffer_is_host(s->buffer)) {
                scale = *(const float *)s->data;
            } else {
                ggml_backend_tensor_get(s, &scale, 0, sizeof(float));
            }
            std::memcpy(w->op_params, &scale, sizeof(scale));
        };
        for (auto& l : model.layers) {
            set_scale(l.ffn_up, l.ffn_up_scale);
            set_scale(l.ffn_gate, l.ffn_gate_scale);
            set_scale(l.ffn_down, l.ffn_down_scale);
            set_scale(l.wq, l.wq_scale);
            set_scale(l.wk, l.wk_scale);
            set_scale(l.wv, l.wv_scale);
            set_scale(l.wo, l.wo_scale);
        }
    }

    if (!overrides.empty()) {
        for (auto & o : overrides) {
            if (o.pattern) free(const_cast<char*>(o.pattern));
        }
        ml.tensor_buft_overrides = nullptr;
    }

    // Prism ternary Hadamard rotations
    llm_load_hadamard(ml, model);

    // loading time will be recalculate after the first eval, so
    // we take page faults deferred by mmap() into consideration
    model.t_load_us = ggml_time_us() - model.t_start_us;
    return true;
}

// Returns 0 on success, -1 on error, and -2 on cancellation via llama_progress_callback
static int llama_model_load(const std::string & fname, llama_model & model, llama_model_params & params) {
    try {
#ifdef GGML_NUMA_SHARD
        // --numa shard copies the weights from owned (non-mmap) buffers after repacking
        if (params.use_mmap && ggml_numa_shard_active()) {
            LLAMA_LOG_INFO("%s: NUMA shard: using --no-mmap\n", __func__);
            params.use_mmap = false;
        }
        // the node copies that replace the sharded weights are not locked
        if (params.use_mlock && ggml_numa_shard_active()) {
            LLAMA_LOG_ERROR("%s: NUMA shard: --mlock is not supported\n", __func__);
            return -1;
        }
#endif
        llama_model_loader ml(fname, params.ncmoe, params.use_mmap, params.check_tensors,
                params.repack_tensors, params.use_thp, params.merge_qkv, params.merge_up_gate_exps,
                params.defer_experts,
                params.kv_overrides, params.tensor_buft_overrides,
                params.ngram_file ? params.ngram_file : "", params.nvfp4_precision, params.fp8_precision);

        model.hparams.vocab_only = params.vocab_only;

        model.mtp = params.mtp;
        model.use_loop_draft = params.loop_draft;
        // MiniMax-M3 sparse attention runs only without GPU devices (see llama_init_from_model), so do not load its indexer
        model.dsa = params.dsa && llama_get_device_count(model, 0) == 0;

        ml.defer_ple = params.defer_ple;

        try {
            llm_load_arch(ml, model);
        } catch(const std::exception & e) {
            throw std::runtime_error("error loading model architecture: " + std::string(e.what()));
        }
        try {
            llm_load_hparams(ml, model);
        } catch(const std::exception & e) {
            throw std::runtime_error("error loading model hyperparameters: " + std::string(e.what()));
        }
        if (model.arch == LLM_ARCH_OPENPANGU) {
            std::string error_msg;
            if (!llama_openpangu_validate_latent_cache_types(params.type_k, params.type_v, &error_msg)) {
                throw std::runtime_error(error_msg);
            }
            if (!llama_openpangu_validate_indexer_cache_type(params.idx_type_k, &error_msg)) {
                throw std::runtime_error(error_msg);
            }
        }
        if (params.defer_experts && params.use_mmap) {
#ifdef __linux__
            ml.build_expert_tensor_index(model.hparams);
#else
            LLAMA_LOG_WARN("%s: deferred expert loading is only supported on Linux; ignoring defer_experts\n", __func__);
#endif
        }
        if (params.defer_ple) {
#if defined(__linux__) || defined(_WIN32)
            ml.build_ple_tensor_index();
            if (ml.ple_tensor_index.empty()) {
                LLAMA_LOG_WARN("%s: --defer-ple had no effect: no per-layer token embedding or engram tables\n", __func__);
            } else if (!params.use_mmap) {
                // Mappings are kept for deferred tables; llm_load_tensors decides how dense weights load.
                LLAMA_LOG_INFO("%s: mmap is disabled, file mappings will be kept for the deferred tables\n", __func__);
            }
#else
            LLAMA_LOG_WARN("%s: deferred per-layer token embedding is only supported on Linux and Windows; ignoring defer_ple\n", __func__);
#endif
        }
        try {
            LLM_KV kv(model.arch);
            model.vocab.load(ml, kv);
        } catch(const std::exception & e) {
            throw std::runtime_error("error loading model vocabulary: " + std::string(e.what()));
        }

        llm_load_print_meta(ml, model);

        if (model.vocab.get_type() != LLAMA_VOCAB_TYPE_NONE &&
            model.hparams.n_vocab != model.vocab.n_tokens()) {
            throw std::runtime_error("vocab size mismatch");
        }

        if (params.vocab_only) {
            LLAMA_LOG_INFO("%s: vocab only - skipping tensors\n", __func__);
            return 0;
        }

        if (model.use_loop_draft && (model.arch != LLM_ARCH_DORY2 || model.hparams.n_loops < 2)) {
            throw std::runtime_error("the draft stage requires a draft model (-md), or a Dory 2.0 model with two or more loops");
        }

        if (!llm_load_tensors(
            ml, model, params.n_gpu_layers, params.mla, params.split_mode, params.main_gpu, params.max_gpu, params.tensor_split,
            params.type_k, params.type_v, params.idx_type_k, params.extra_output_type,
            params.max_ctx_size, params.n_seq_max, params.n_ubatch, params.amb, params.fit_margin, params.fit_margin_array,
            params.worst_graph_tokens, params.flash_attn, params.swa_compress,
            params.use_mlock, params.validate_quants, params.mtp, params.fit, params.dry_run,
            params.progress_callback, params.progress_callback_user_data
        )) {
            return -2;
        }

        const enum llama_mtp_package mtp_package = llama_model_mtp_package(&model);
        if (mtp_package == LLAMA_MTP_PACKAGE_INVALID) {
            throw std::runtime_error("invalid MTP package: missing target trunk and predictor tail tensors");
        }
        if (mtp_package == LLAMA_MTP_PACKAGE_COMPANION && !params.mtp) {
            throw std::runtime_error("MTP companion GGUF cannot be used as the target model, pass it with -md/--draft");
        }

        model.fp8_w8a8 = ml.fp8_w8a8;
        // ---- populate reload registry ONLY when hot-swap is requested ----
        if (std::getenv("LLAMA_HOTSWAP_ENABLED") != nullptr) {
            model.reload = std::make_unique<reload_info>(ml);
        }
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading model: %s\n", __func__, err.what());
        return -1;
    }

    return 0;
}

//
// llm_build
//

static void llama_set_k_shift(llama_context & lctx) {
    const int64_t kv_size = lctx.kv_self.size;

    assert(ggml_backend_buffer_is_host(lctx.inp_K_shift->buffer));

    int32_t * data = (int32_t *) lctx.inp_K_shift->data;

    for (int i = 0; i < kv_size; ++i) {
        data[i] = lctx.kv_self.cells[i].delta;
    }
}

static void llama_set_s_copy(llama_context & lctx) {
    const int64_t kv_size = lctx.kv_self.size;

    assert(ggml_backend_buffer_is_host(lctx.inp_s_copy->buffer));

    int32_t * data = (int32_t *) lctx.inp_s_copy->data;

    for (int i = 0; i < kv_size; ++i) {
        data[i] = lctx.kv_self.cells[i].src;
    }
}

static int32_t llama_relative_position_bucket(llama_pos x, llama_pos y, uint64_t n_buckets, bool bidirectional) {
    // TODO move to hparams if a T5 variant appears that uses a different value
    const int64_t max_distance = 128;

    if (bidirectional) {
        n_buckets >>= 1;
    }

    const int64_t max_exact = n_buckets >> 1;

    int32_t relative_position = x - y;
    int32_t relative_bucket = 0;
    if (bidirectional) {
        relative_bucket += (relative_position > 0) * n_buckets;
        relative_position = abs(relative_position);
    } else {
        relative_position = -std::min<int32_t>(relative_position, 0);
    }
    int32_t relative_position_if_large = floorf(max_exact + logf(1.0 * relative_position / max_exact) * (n_buckets - max_exact) / log(1.0 * max_distance / max_exact));
    relative_position_if_large = std::min<int32_t>(relative_position_if_large, n_buckets - 1);
    relative_bucket += (relative_position < max_exact ? relative_position : relative_position_if_large);
    return relative_bucket;
}

// For every token of the batch, the ids of the n tokens that precede it in its sequence,
// oldest first, -1 where the sequence starts. Predecessors inside this batch come from the
// batch itself; earlier ones from the KV cells, which llama_kv_cache_find_slot has already
// filled for this batch too. A token shared by several sequences has an ambiguous history
// and is rejected by the caller.
static void llama_kv_prev_tokens(const llama_kv_cache & kv, const llama_batch & batch, uint32_t n,
        std::vector<llama_token> & res) {
    const uint32_t n_tokens = batch.n_tokens;
    res.assign((size_t) n_tokens*n, -1);
    if (n == 0 || !batch.token) return;

    auto key = [](llama_seq_id s, llama_pos p) { return ((int64_t) s << 32) | (uint32_t) p; };
    auto seq_of = [&](uint32_t i) { return batch.seq_id ? batch.seq_id[i][0] : 0; };

    // (seq, pos) -> token for everything in this batch, then the (seq, pos) it still needs
    std::unordered_map<int64_t, llama_token> tokens;
    std::unordered_set<int64_t> missing;
    for (uint32_t i = 0; i < n_tokens; ++i) {
        tokens[key(seq_of(i), batch.pos[i])] = batch.token[i];
    }
    for (uint32_t i = 0; i < n_tokens; ++i) {
        for (uint32_t j = 0; j < n; ++j) {
            const llama_pos p = batch.pos[i] - (llama_pos) (n - j);
            if (p >= 0 && tokens.find(key(seq_of(i), p)) == tokens.end()) {
                missing.insert(key(seq_of(i), p));
            }
        }
    }
    // one pass over the cells fills the misses; a decode step misses at most n per sequence.
    // The predecessors of a decode step were usually written last, so walk down from used_max
    // (no cell at or above used_max is in use); a (seq, pos) pair lives in at most one cell,
    // so the scan direction does not change the result.
    if (!missing.empty()) {
        for (uint32_t c = std::min<uint32_t>(kv.size, std::max<uint32_t>(kv.used_max, kv.head)); c > 0; --c) {
            const auto & cell = kv.cells[c - 1];
            if (cell.pos < 0 || cell.tok < 0) continue;
            for (const llama_seq_id s : cell.seq_id) {
                const int64_t k = key(s, cell.pos);
                if (missing.erase(k)) {
                    tokens[k] = cell.tok;
                }
            }
            if (missing.empty()) break;
        }
    }
    for (uint32_t i = 0; i < n_tokens; ++i) {
        for (uint32_t j = 0; j < n; ++j) {
            const llama_pos p = batch.pos[i] - (llama_pos) (n - j);
            if (p < 0) continue;
            auto it = tokens.find(key(seq_of(i), p));
            if (it != tokens.end()) res[(size_t) i*n + j] = it->second;
        }
    }
}

static constexpr llama_token DSV41_IMAGE_TOKEN_ID = 129264;

static void llama_prefetch_rows(const llama_mmaps & mappings, const ggml_tensor * w, const int32_t * ids, int n) {
    if (!w || !w->data || !w->buffer || !ggml_backend_buffer_is_host(w->buffer)) {
        return;
    }
    if (const auto * mapping = llama_mapping_for_data(mappings, w->data)) {
        mapping->prefetch_rows(w->data, w->nb[1], w->ne[1], ids, n);
    }
}

// DeepSeek-V4.1 engram row indices for one engram layer: map every token through the
// compressed vocabulary, fold the n-gram with the per-layer multipliers into a rolling
// hash, and place each (n-gram size, head) bucket at offset + hash % prime.
static void llama_set_engram_rows(llama_context & lctx, const llama_batch & batch, int eg, ggml_tensor * rows,
        const std::vector<llama_token> & prev) {
    const auto & hp = lctx.model.hparams;
    const auto & model = lctx.model;
    const int64_t n_tokens = batch.n_tokens;
    const int64_t n_gram   = hp.engram_max_ngram_size;
    const int64_t n_heads  = hp.engram_n_head;
    const int64_t n_cols   = (n_gram - 1) * n_heads;
    const int64_t n_prev   = n_gram - 1;
    const uint64_t * mult   = model.engram_multipliers.data() + (size_t) eg*n_gram;
    const uint64_t * prime  = model.engram_primes.data()      + (size_t) eg*n_cols;
    const uint64_t * offset = model.engram_offsets.data()     + (size_t) eg*n_cols;
    const uint64_t pad = model.engram_pad_id;
    auto map_of = [&](llama_token t) -> uint64_t {
        if (t < 0 || (size_t) t >= model.engram_token_map.size()) return pad;
        return model.engram_token_map[t];
    };
    std::vector<int32_t> idx((size_t) n_cols * n_tokens);
    std::vector<uint64_t> ctx(n_gram);
    for (int64_t i = 0; i < n_tokens; ++i) {
        const bool cur_image = (batch.token == nullptr) || (batch.token[i] == DSV41_IMAGE_TOKEN_ID);
        ctx[0] = cur_image ? pad : map_of(batch.token[i]);
        bool blocked = false;
        for (int64_t s = 1; s < n_gram; ++s) {
            const llama_token t = blocked ? -1 : prev[(size_t) i*n_prev + (n_prev - s)];
            blocked = blocked || t < 0 || t == DSV41_IMAGE_TOKEN_ID;
            ctx[s] = blocked ? pad : map_of(t);
        }
        uint64_t rolling = ctx[0] * mult[0];
        for (int64_t s = 1; s < n_gram; ++s) {
            rolling ^= ctx[s] * mult[s];
            for (int64_t h = 0; h < n_heads; ++h) {
                const int64_t b = (s - 1)*n_heads + h;
                idx[(size_t) i*n_cols + b] = (int32_t) (rolling % prime[b] + offset[b]);
            }
        }
    }
    // the table is read lazily by get_rows, so an untouched row is a synchronous major fault
    // inside the graph; the ids are known here, before it runs, so start the reads now
    const uint32_t il = hp.engram_layer_ids[eg];
    llama_prefetch_rows(model.mappings, il < model.layers.size() ? model.layers[il].engram_embd : nullptr, idx.data(), (int) idx.size());
    ggml_backend_tensor_set(rows, idx.data(), 0, idx.size()*sizeof(int32_t));
}


// one plan per ubatch, before the graph is built, so the graph pools only live, unique blocks
static void llama_qsa_multi_plan(llama_context & lctx, const llama_batch & batch) {
    lctx.qsa_multi.clear();
    const auto & model = lctx.model;
    const auto & hp    = model.hparams;
    const auto & kv    = lctx.kv_self;
    if (model.arch != LLM_ARCH_QWEN4EXP || lctx.cparams.n_seq_max <= 1 || kv.kp_l.empty()) {
        return;
    }
    const int32_t n_kv = kv.n;
    // Keep the incremental pooling path for one contiguous, aligned sequence.
    {
        bool single = true;
        int32_t c0 = -1, c1 = -1;
        llama_seq_id s0 = -1;
        llama_pos prev = 0;
        for (int32_t c = 0; c < n_kv && single; ++c) {
            const auto & cell = kv.cells[c];
            if (cell.is_empty()) continue;
            if (cell.seq_id.size() != 1) { single = false; break; }
            const llama_seq_id s = *cell.seq_id.begin();
            if (c0 < 0) { c0 = c; s0 = s; prev = cell.pos; }
            else if (s != s0 || c != c1 + 1 || cell.pos < prev) { single = false; break; }
            c1 = c; prev = cell.pos;
        }
        for (int il = 0; single && il < (int) hp.n_layer; ++il) {
            if (il < (int) kv.kp_l.size() && kv.kp_l[il] && hp.is_qsa(il)) {
                single = c0 < 0 || c0 % hp.dsv4_compress_ratios[il] == 0;
            }
        }
        if (single) {
            const bool was = lctx.qsa_multi_active;
            lctx.qsa_multi_active = false;
            if (was) lctx.qsa_pooled_stale = true;
            return;
        }
    }
    std::map<llama_seq_id, std::vector<int32_t>> cells;
    for (int32_t c = 0; c < n_kv; ++c) {
        for (auto sid : kv.cells[c].seq_id) cells[sid].push_back(c);
    }
    for (auto & entry : cells) {
        auto & v = entry.second;
        std::sort(v.begin(), v.end(), [&](int32_t a, int32_t b) {
            return kv.cells[a].pos < kv.cells[b].pos || (kv.cells[a].pos == kv.cells[b].pos && a < b);
        });
    }
    const int32_t top_k_cells = lctx.cparams.dsa_top_k > 0 ? lctx.cparams.dsa_top_k : (int32_t) hp.indexer_top_k;
    std::vector<int32_t> ratios;
    for (int il = 0; il < (int) hp.n_layer; ++il) {
        if (il < (int) kv.kp_l.size() && kv.kp_l[il] && hp.is_qsa(il)) {
            const int32_t r = hp.dsv4_compress_ratios[il];
            if (std::find(ratios.begin(), ratios.end(), r) == ratios.end()) ratios.push_back(r);
        }
    }
    lctx.qsa_multi_active = true;
    bool cellwise = false;
    if (!lctx.cparams.fused_idx_topk) {
        for (int32_t i = 1; i < batch.n_tokens; ++i) {
            if (batch.pos[i] == batch.pos[i-1] && batch.seq_id[i][0] == batch.seq_id[i-1][0]) {
                cellwise = true;
                break;
            }
        }
    }
    int32_t empty = n_kv - 1;
    while (empty >= 0 && !kv.cells[empty].is_empty()) --empty;
    GGML_ASSERT(empty >= 0); // qsa_spare reserves masked cells beyond the usable context
    for (int32_t r : ratios) {
        llama_context::qsa_multi_plan p;
        p.ratio = r;
        p.empty = empty;
        p.cellwise = cellwise;
        std::vector<int32_t> head(n_kv, -1), next;
        for (const auto & entry : cells) {
            const auto & v = entry.second;
            auto & mine = p.blocks[entry.first];
            for (size_t first = 0; first + r <= v.size(); first += r) {
                int32_t found = -1;
                for (int32_t b = head[v[first]]; b >= 0; b = next[b]) {
                    if (std::equal(v.begin() + first, v.begin() + first + r, p.members.begin() + (size_t) b*r)) { found = b; break; }
                }
                if (found < 0) {
                    found = p.n_unique++;
                    p.members.insert(p.members.end(), v.begin() + first, v.begin() + first + r);
                    p.first_pos.push_back(kv.cells[v[first]].pos);
                    p.last_pos.push_back(kv.cells[v[first + r - 1]].pos);
                    next.push_back(head[v[first]]);
                    head[v[first]] = found;
                }
                mine.push_back(found);
            }
        }
        // filler rows (members are the empty cell): a query with fewer visible blocks than n_top fills from these
        const int32_t n_top = top_k_cells/r;
        // never above the PR's bound, which sizes the pooled cache and the reserve graph
        const int32_t bound = GGML_PAD((n_kv/r + 1)*(int32_t) lctx.cparams.n_seq_max, 32);
        p.n_blocks = std::min(bound, GGML_PAD(p.n_unique + n_top + 1, 32));
        p.cells = cells;
        lctx.qsa_multi.push_back(std::move(p));
    }
}

static const llama_context::qsa_multi_plan * llama_qsa_multi_find(const llama_context & lctx, int32_t r) {
    for (const auto & p : lctx.qsa_multi) if (p.ratio == r) return &p;
    return nullptr;
}

static void llama_set_qsa_multi(llama_context & lctx, const llama_batch & batch, llama_context::qsa_input & inp) {
    GGML_ASSERT(ggml_backend_buffer_is_host(inp.tail_cells->buffer));
    const auto & kv = lctx.kv_self;
    const int32_t r = inp.ratio;
    const int32_t n_blocks = inp.win_blocks->ne[0];
    const int32_t n_tokens = inp.tail_cells->ne[1];
    const auto * p = llama_qsa_multi_find(lctx, r);
    GGML_ASSERT(p && p->n_blocks == n_blocks);
    const int32_t empty = p->empty;
    auto members = (int32_t *) inp.win_cells->data;
    auto rows = (int32_t *) inp.win_blocks->data;
    auto pos = (int32_t *) inp.win_pos->data;
    auto mask = inp.pool_mask ? (ggml_half *) inp.pool_mask->data : nullptr;
    auto cell_bias = inp.cell_bias ? (ggml_half *) inp.cell_bias->data : nullptr;
    auto tail = (int32_t *) inp.tail_cells->data;
    std::copy(p->members.begin(), p->members.end(), members);
    std::fill(members + p->members.size(), members + (size_t) r*n_blocks, empty);
    for (int32_t b = 0; b < n_blocks; ++b) {
        rows[b] = b;
        const int32_t bp = b < p->n_unique ? p->first_pos[b] : 0;
        for (int32_t sec = 0; sec < GGML_MROPE_SECTIONS; ++sec) pos[(size_t) sec*n_blocks + b] = bp;
    }
    const auto neg_inf  = ggml_fp32_to_fp16(-INFINITY);
    const auto neg_fill = ggml_fp32_to_fp16(-65504.0f);
    const auto zero     = ggml_fp32_to_fp16(0.0f);
    for (int32_t i = 0; i < n_tokens; ++i) {
        const auto sid = batch.seq_id[i][0];
        const int32_t qc = kv.head + i;
        const auto & v = p->cells.at(sid);
        const auto end = std::lower_bound(v.begin(), v.end(), qc, [&](int32_t a, int32_t b) {
            return kv.cells[a].pos < kv.cells[b].pos || (kv.cells[a].pos == kv.cells[b].pos && a < b);
        });
        GGML_ASSERT(end != v.end() && *end == qc);
        const size_t n = end - v.begin() + 1, n_tail = n % r;
        const auto & blocks = p->blocks.at(sid);
        if (cell_bias) {
            // Plain single-sequence scoring can select individual cells from an image
            // block whose members share one position. Preserve that selection, while
            // keeping the query's tail separate and selecting empty filler before other sequences.
            auto row = cell_bias + (size_t) i*r*n_blocks;
            std::fill(row, row + (size_t) r*p->n_unique, neg_inf);
            std::fill(row + (size_t) r*p->n_unique, row + (size_t) r*n_blocks, neg_fill);
            for (size_t j = 0; j < blocks.size(); ++j) {
                const int32_t b = blocks[j];
                for (int32_t k = 0; k < r; ++k) {
                    const size_t ordinal = j*r + k;
                    if (kv.cells[p->members[(size_t) b*r + k]].pos <= batch.pos[i] &&
                            (ordinal < n - n_tail || ordinal >= n)) row[(size_t) b*r + k] = zero;
                }
            }
        } else {
            auto row = mask + (size_t) i*n_blocks;
            std::fill(row, row + p->n_unique, neg_inf);
            std::fill(row + p->n_unique, row + n_blocks, neg_fill);
            for (int32_t b : blocks) {
                if (p->last_pos[b] <= batch.pos[i]) row[b] = zero;
            }
        }
        auto * dst = tail + (size_t) i*(r-1);
        std::fill_n(dst, r-1, empty);
        for (size_t k = 0; k < n_tail; ++k) dst[k] = v[n - n_tail + k];
    }
    if (inp.head_w) {
        std::fill_n((float *) inp.head_w->data, ggml_nelements(inp.head_w), 1.0f);
    }
    lctx.qsa_pooled_stale = false;
}

// Pooled embeddings: the output row of every sequence of the batch, in order of first appearance.
// The sequence id itself cannot be the row, it can be larger than the number of tokens (a short text in a slot with a high id).
static std::unordered_map<llama_seq_id, int> llama_pooled_rows(const llama_batch & batch) {
    std::unordered_map<llama_seq_id, int> rows;
    for (int i = 0; i < batch.n_tokens; ++i) {
        rows.emplace(batch.seq_id[i][0], (int) rows.size());
    }
    return rows;
}

static void llama_set_inputs(llama_context & lctx, const llama_batch & batch) {
    //
    // set input data
    //

    const auto & hparams = lctx.model.hparams;
    const auto & cparams = lctx.cparams;
    const auto & kv_self = lctx.kv_self;

    if (lctx.inp_dsa_sink) {
        // Per-sequence attention-sink boost for the DSA lightning indexer top-k selection.
        // inp_dsa_sink {n_kv, n_tokens}: 1e20 iff key cell i is one of query j's sequence's FIRST
        // n_sink present tokens, else 0. Filled from kv_self.cells like the KQ_mask so it is correct
        // for multi-sequence ubatches (each sequence's OWN sink is force-included).
        //
        // SERVING FIX: anchor the sink on each sequence's FIRST PRESENT position, not absolute
        // pos < n_sink. After multi-turn seq_rm drops a sequence's early tokens, its earliest
        // surviving token has pos >= n_sink; an absolute "pos < n_sink" test would then protect
        // NOTHING for that sequence and let the (now-)sink token be masked out of top-k, collapsing
        // it. Anchoring on per-sequence min(pos) keeps the sink protection following the sequence's
        // actual first present cell. For a fresh sequence starting at pos 0, min(pos)==0 so the
        // boosted set is identical to the old behavior (n_seq==1 byte-identical).
        GGML_ASSERT(ggml_backend_buffer_is_host(lctx.inp_dsa_sink->buffer));
        static const int n_sink = []{ const char * e = getenv("DSA_SINK"); return e ? atoi(e) : 1; }();
        const int64_t n_kv      = lctx.inp_dsa_sink->ne[0];
        const int64_t n_tok_idx = lctx.inp_dsa_sink->ne[1];
        float * data = (float *) lctx.inp_dsa_sink->data;
        std::memset(data, 0, ggml_nbytes(lctx.inp_dsa_sink));

        // Per-sequence first present pos: min over present cells of that seq, restricted to the
        // n_kv key span the indexer scores. Cache across query rows in this ubatch.
        // ASSUMPTION (latent today): min(pos) over the whole [0,n_kv) span equals the sequence's
        // genuine first-present token only for a NON-SLIDING cache. GLM_DSA has no SWA, so the
        // oldest cell of a seq is its true sink; if SWA were ever added, the window could evict the
        // real sink and min(pos) would anchor on the wrong (window-floor) cell — revisit then.
        std::unordered_map<llama_seq_id, llama_pos> seq_min_pos;
        for (int64_t i = 0; i < n_kv; ++i) {
            const auto & cell = kv_self.cells[i];
            if (cell.pos < 0) continue;
            for (const llama_seq_id sid : cell.seq_id) {
                auto it = seq_min_pos.find(sid);
                if (it == seq_min_pos.end() || cell.pos < it->second) {
                    seq_min_pos[sid] = cell.pos;
                }
            }
        }

        for (int64_t j = 0; j < n_tok_idx && j < (int64_t) batch.n_tokens; ++j) {
            const llama_seq_id seq_id = batch.seq_id[j][0];
            auto it = seq_min_pos.find(seq_id);
            if (it == seq_min_pos.end()) continue;  // no present cell for this seq in the key span
            const llama_pos first_pos = it->second;
            for (int64_t i = 0; i < n_kv; ++i) {
                const auto & cell = kv_self.cells[i];
                if (cell.pos >= first_pos && cell.pos < first_pos + n_sink && cell.has_seq_id(seq_id)) {
                    data[j*n_kv + i] = 1e20f;
                }
            }
        }
    }

    // GLM5NEXT k-pool DSA indexer: fill the pool metadata inputs from kv_self.cells
    // (see inp_kpool_* in llama-context.h; upstream PR #27752 set_input_kpool)
    if (lctx.inp_kpool_cells) {
        GGML_ASSERT(ggml_backend_buffer_is_host(lctx.inp_kpool_cells->buffer));
        GGML_ASSERT(ggml_backend_buffer_is_host(lctx.inp_kpool_bias->buffer));
        GGML_ASSERT(ggml_backend_buffer_is_host(lctx.inp_kpool_ape_slots->buffer));

        const int64_t r      = lctx.inp_kpool_ape_slots->ne[0];   // kpool
        const int64_t n_kv   = lctx.kv_self.n;
        const int64_t n_pool = n_kv / r;
        const int64_t n_tok  = lctx.inp_kpool_bias->ne[1];

        int32_t * dst_pool_cells = (int32_t *) lctx.inp_kpool_cells->data;
        float   * dst_pool_bias  = (float   *) lctx.inp_kpool_bias->data;
        int32_t * dst_ape_slots  = (int32_t *) lctx.inp_kpool_ape_slots->data;

        // ape_slots = identity [0, 1, ..., r-1] (gathers the ape rows in member order)
        for (int64_t i = 0; i < r; ++i) {
            dst_ape_slots[i] = (int32_t) i;
        }

        // pool b covers token positions [b*r, (b+1)*r); cell j of pool b is the cache cell with
        // pos == b*r + (j mod r). Incomplete pools get all-zero cells (kept in gather range by
        // cell 0) and are masked out by pool_bias below.
        std::vector<int32_t> filled(n_pool, 0);
        std::fill(dst_pool_cells, dst_pool_cells + r * n_pool, 0);
        for (int64_t i = 0; i < n_kv; ++i) {
            const auto & cell = kv_self.cells[i];
            if (cell.pos < 0) continue;
            const int64_t b = cell.pos / r;
            if (b >= n_pool) continue;
            dst_pool_cells[b * r + (cell.pos % r)] = (int32_t) i;
            filled[b]++;
        }
        // zero out incomplete pools (cell 0 keeps the gather in range; bias masks them)
        for (int64_t b = 0; b < n_pool; ++b) {
            if (filled[b] < (int32_t) r) {
                std::fill(dst_pool_cells + b * r, dst_pool_cells + (b + 1) * r, 0);
            }
        }

        // pool_bias[b, j] = 0 iff pool b is complete AND its last member (pos (b+1)*r - 1) is
        // visible to query j (<= batch.pos[j]); else -inf (upstream pool_valid & pool_visible)
        for (int64_t j = 0; j < n_tok && j < (int64_t) batch.n_tokens; ++j) {
            const llama_pos q = batch.pos[j];
            float * cur_bias = dst_pool_bias + j * n_pool;
            for (int64_t b = 0; b < n_pool; ++b) {
                const bool ok = filled[b] == (int32_t) r && (llama_pos) ((b + 1) * r - 1) <= q;
                cur_bias[b] = ok ? 0.0f : -INFINITY;
            }
        }

        // tail_cells: the trailing incomplete pool [tail_start, q] for each query. A pickable
        // pool ends at or before tail_start-1, so the tail never overlaps a selected pool.
        if (lctx.inp_kpool_tail) {
            GGML_ASSERT(ggml_backend_buffer_is_host(lctx.inp_kpool_tail->buffer));
            int32_t * dst_tail = (int32_t *) lctx.inp_kpool_tail->data;
            const int64_t tail_w = r - 1;
            // build pos -> cell map for the single sequence
            llama_pos max_pos = -1;
            for (int64_t i = 0; i < n_kv; ++i) {
                if (!kv_self.cells[i].is_empty()) {
                    max_pos = std::max(max_pos, kv_self.cells[i].pos);
                }
            }
            std::vector<int32_t> cell_of_pos(max_pos + 1 >= 0 ? max_pos + 1 : 0, -1);
            for (int64_t i = 0; i < n_kv; ++i) {
                if (!kv_self.cells[i].is_empty()) {
                    if (kv_self.cells[i].pos >= 0 && kv_self.cells[i].pos < (int64_t) cell_of_pos.size()) {
                        cell_of_pos[kv_self.cells[i].pos] = (int32_t) i;
                    }
                }
            }
            std::fill(dst_tail, dst_tail + tail_w * n_tok, 0);
            for (int64_t j = 0; j < n_tok && j < (int64_t) batch.n_tokens; ++j) {
                const llama_pos q = batch.pos[j];
                const llama_pos tail_start = (q + 1) / (llama_pos) r * (llama_pos) r;
                for (int64_t t = 0; t < tail_w; ++t) {
                    const llama_pos p = tail_start + t;
                    if (p <= q && p < (int64_t) cell_of_pos.size() && cell_of_pos[p] >= 0) {
                        dst_tail[j * tail_w + t] = cell_of_pos[p];
                    }
                }
            }
        }

        // pooled-key window: the pools llama_glm5next_kpool_plan() found changed. A short window repeats
        // its last entry (pool 0 when nothing changed), so the scatter writes one value twice
        if (lctx.inp_kpool_win_cells) {
            GGML_ASSERT(ggml_backend_buffer_is_host(lctx.inp_kpool_win_cells->buffer));
            GGML_ASSERT(ggml_backend_buffer_is_host(lctx.inp_kpool_win_pools->buffer));

            auto & kv = lctx.kv_self;
            const int64_t n_win = lctx.inp_kpool_win_pools->ne[0];
            int32_t * dst_win_cells = (int32_t *) lctx.inp_kpool_win_cells->data;
            int32_t * dst_win_pools = (int32_t *) lctx.inp_kpool_win_pools->data;

            // a graph built without a plan has the full window and pools every pool in order
            const auto & touched = lctx.kpool_touched;
            const bool planned = lctx.kpool_n_win == n_win && (int64_t) lctx.kpool_clean.size() == n_pool &&
                    (int64_t) touched.size() <= n_win;
            GGML_ASSERT((planned || n_win == n_pool) && "k-pool window does not match the plan for this ubatch");

            for (int64_t w = 0; w < n_win; ++w) {
                const int32_t b = !planned ? (int32_t) w
                                : touched.empty() ? 0 : touched[std::min<size_t>(w, touched.size() - 1)];
                dst_win_pools[w] = b;
                std::copy_n(dst_pool_cells + (int64_t) b * r, r, dst_win_cells + w * r);
            }
            // remember the cells each row is pooled from: only for a pool without a duplicated or missing
            // position, and only when the graph writes every kp_l tensor of this context
            int32_t n_kp = 0;
            for (auto kp : kv.kp_l) {
                n_kp += kp != nullptr;
            }
            const bool record = planned && lctx.kpool_n_scatter == n_kp;
            for (int64_t w = 0; w < n_win; ++w) {
                const int32_t b = dst_win_pools[w];
                if (record && lctx.kpool_clean[b]) {
                    llama_glm5next_kpool_record(kv, r, b, dst_win_cells + w * r);
                } else {
                    llama_glm5next_kpool_forget(kv, r, b);
                }
            }
            lctx.kpool_n_win = 0;
        }
    }

    if (lctx.inp_msa_cells) {
        GGML_ASSERT(ggml_backend_buffer_is_host(lctx.inp_msa_cells->buffer));
        GGML_ASSERT(ggml_backend_buffer_is_host(lctx.inp_msa_bias->buffer));

        const int32_t n_kv     = lctx.inp_msa_cells->ne[0];
        const int32_t n_blocks = lctx.inp_msa_bias->ne[0];
        const int32_t n_tokens = lctx.inp_msa_bias->ne[2];

        int32_t * dst_cells = (int32_t *) lctx.inp_msa_cells->data;
        for (int32_t i = 0; i < n_kv; ++i) {
            dst_cells[i] = i;
        }

        // the ubatch sits in consecutive cells from kv_self.head, so query j belongs to the block of cell head + j
        float * dst_bias = (float *) lctx.inp_msa_bias->data;
        for (int32_t j = 0; j < n_tokens; ++j) {
            const int32_t own = (kv_self.head + j)/(n_kv/n_blocks);
            for (int32_t b = 0; b < n_blocks; ++b) {
                dst_bias[j*n_blocks + b] = b == own ? INFINITY : 0.0f;
            }
        }
    }

    for (auto & qsa : lctx.inp_qsa) {
        if (qsa.tail_cells) {
            llama_set_qsa_multi(lctx, batch, qsa);
            continue;
        }
        // one sequence owns every used cell here; more go through llama_set_qsa_multi() above
        GGML_ASSERT(ggml_backend_buffer_is_host(qsa.bias->buffer));

        const int32_t n_kv     = qsa.cell_blk->ne[0];
        const int32_t r        = qsa.ratio;
        const int32_t n_tokens = qsa.bias->ne[1];
        const int32_t n_win    = qsa.win_blocks->ne[0];
        const int32_t n_blocks = kv_self.kp_l.empty() ? 0 : (n_kv + r - 1)/r;

        int32_t * dst_cell_blk  = (int32_t *) qsa.cell_blk->data;
        int32_t * dst_win_blk   = (int32_t *) qsa.win_blocks->data;
        int32_t * dst_win_cells = (int32_t *) qsa.win_cells->data;
        int32_t * dst_win_pos   = (int32_t *) qsa.win_pos->data;
        ggml_half * dst_bias    = (ggml_half *) qsa.bias->data;

        // the fused indexer op takes a per-head weight; this architecture sums the heads plain
        if (qsa.head_w) {
            float * dst_w = (float *) qsa.head_w->data;
            std::fill(dst_w, dst_w + ggml_nelements(qsa.head_w), 1.0f);
        }

        const ggml_half h_boost = ggml_fp32_to_fp16(65504.f);
        const ggml_half h_inf   = ggml_fp32_to_fp16(-INFINITY);
        const ggml_half h_zero  = ggml_fp32_to_fp16(0.0f);

        if (cparams.n_seq_max == 1 && !lctx.kv_self.cells_disordered && !lctx.qsa_pooled_stale && n_tokens == 1) {
            const llama_pos q = batch.pos[0];
            auto blk_mask = qsa.blk_mask ? (uint32_t *)qsa.blk_mask->data : nullptr;
            int nbmask = (n_blocks + 31)/32;
            int nbstride = nbmask + r;
            if (qsa.blk_mask) {
                GGML_ASSERT(qsa.blk_mask->ne[0] == nbstride && qsa.blk_mask->ne[1] == n_tokens && qsa.blk_mask->type == GGML_TYPE_I32);
                GGML_ASSERT(qsa.blk_mask->buffer && ggml_backend_buffer_is_host(qsa.blk_mask->buffer));
                uint32_t u = 0, m = 1;
                int jj = 0;
                int nb = 0;
                for (int b = 0; b < n_blocks; ++b) {
                    int nvis = 0;
                    for (int k = 0; k < r; ++k) {
                        auto & cell = kv_self.cells[jj];
                        bool is_vis = !cell.is_empty() && cell.pos >= 0 && cell.pos <= q;
                        dst_bias[jj] = is_vis ? h_zero : h_inf;
                        dst_cell_blk[jj++] = is_vis ? b : 0;
                        if (is_vis) ++nvis;
                    }
                    if (nvis == 4) u |= m;
                    m <<= 1;
                    if (m == 0) {
                        blk_mask[nb++] = u; u = 0; m = 1;
                    }
                }
                if (nb < nbmask) blk_mask[nb] = u;
            } else {
                int jj = 0;
                for (int b = 0; b < n_blocks; ++b) {
                    for (int k = 0; k < r; ++k) {
                        auto & cell = kv_self.cells[jj];
                        bool is_vis = !cell.is_empty() && cell.pos >= 0 && cell.pos <= q;
                        dst_bias[jj] = is_vis ? h_zero : h_inf;
                        dst_cell_blk[jj++] = is_vis ? b : 0;
                    }
                }
            }
            int cur_block = (lctx.kv_self.head + 1)/r;
            int nboost = 0;
            for (int j = cur_block*r; j <= lctx.kv_self.head; ++j) {
                if (blk_mask) {
                    int b = j/r;
                    blk_mask[b >> 5] &= ~(1u << (b & 31));
                    blk_mask[nbmask++] = j;
                }
                dst_cell_blk[j] = 0;
                dst_bias[j] = h_boost; ++nboost;
            }
            for (int k = 0; k < r-1 && nboost < r-1; ++k, ++nboost) {
                dst_cell_blk[n_kv - 1 - k] = 0;
                dst_bias[n_kv - 1 - k] = h_boost;
                if (blk_mask) blk_mask[nbmask++] = n_kv - 1 - k;
            }
            //int jj = 0;
            //for (int b = 0; b < n_blocks; ++b) {
            //    for (int k = 0; k < r; ++k) {
            //        dst_cell_blk[jj] = dst_bias[jj] == h_zero ? b : 0;
            //        ++jj;
            //    }
            //}
            ////for (int j = 0; j < n_kv; ++j) dst_cell_blk[j] = dst_bias[j] == h_zero ? j/r : 0;

            int b_head = lctx.kv_self.head/r;
            for (int w = 0; w < n_win; ++w) {
                dst_win_blk[w] = b_head;
                for (int j = 0; j < r; ++j) dst_win_cells[w*r + j] = b_head*r + j <= lctx.kv_self.head ? b_head*r + j : 0;
            }
            for (int j = 0; j < n_win*GGML_MROPE_SECTIONS; ++j) dst_win_pos[j] = kv_self.cells[b_head*r].pos;

            continue;
        }

        const llama_pos p_none = std::numeric_limits<llama_pos>::max();
        std::vector<llama_pos> cell_pos(n_kv);
        std::vector<llama_pos> blk_min(n_blocks, p_none);
        std::vector<llama_pos> blk_max(n_blocks, p_none);
        for (int32_t b = 0; b < n_blocks; ++b) {
            const int32_t j0 = b*r;
            const int32_t j1 = std::min(j0 + r, n_kv);
            bool full = j1 - j0 == r;
            for (int32_t j = j0; j < j1; ++j) {
                full = full && !kv_self.cells[j].is_empty();
            }
            for (int32_t j = j0; j < j1; ++j) {
                cell_pos[j]     = full ? kv_self.cells[j].pos : p_none;
                dst_cell_blk[j] = full ? b : 0;
            }
            if (full) {
                const auto [lo, hi] = std::minmax_element(cell_pos.begin() + j0, cell_pos.begin() + j1);
                blk_min[b] = *lo;
                blk_max[b] = *hi;
            }
        }

        // only these blocks can have changed. A short window repeats its last entry, so the
        // scatter writes the same correct value twice rather than an unrelated block
        const int32_t b_first = lctx.qsa_pooled_stale ? 0            : kv_self.head/r;
        const int32_t b_last  = lctx.qsa_pooled_stale ? n_blocks - 1 : (kv_self.head + n_tokens - 1)/r;
        for (int32_t w = 0; w < n_win; ++w) {
            const int32_t b = std::min(b_first + w, b_last);
            llama_pos bp = p_none;
            for (int32_t k = 0; k < r; ++k) {
                const int32_t j = b*r + k;
                const bool used = j < n_kv && !kv_self.cells[j].is_empty();
                dst_win_cells[w*r + k] = used ? j : 0;
                if (used) bp = std::min(bp, kv_self.cells[j].pos);
            }
            dst_win_blk[w] = b;
            for (int32_t sec = 0; sec < GGML_MROPE_SECTIONS; ++sec) {
                dst_win_pos[sec*n_win + w] = bp == p_none ? 0 : bp;
            }
        }

        // the whole cut: -inf for a cell the query cannot see or an unpoolable block, a boost for the
        // incomplete block the query sits in and for the hidden cells that fill the top-k slots it leaves free
        auto fill_bias = [&](int32_t i0, int32_t i1) {
            std::vector<int32_t> extra;
            for (int32_t i = i0; i < i1; ++i) {
                ggml_half * cur_bias = dst_bias + (size_t) i * n_kv;

                const llama_pos q          = batch.pos[i];
                const int32_t   qc         = (int32_t) kv_self.head + i;
                const int32_t   tail_start = ((qc + 1) / r) * r;

                for (int32_t j = 0; j < n_kv; ++j) {
                    cur_bias[j] = cell_pos[j] > q ? h_inf : h_zero;
                }

                auto visible = [&](int32_t j) {
                    return !kv_self.cells[j].is_empty() && kv_self.cells[j].pos <= q;
                };
                extra.clear();
                for (int32_t j = tail_start; j <= qc; ++j) {
                    if (visible(j)) extra.push_back(j);
                }
                int32_t n_spare = (r - 1) - (qc + 1 - tail_start);
                for (int32_t j = n_kv - 1; j >= 0 && n_spare > 0; --j) {
                    if (!visible(j)) {
                        extra.push_back(j);
                        --n_spare;
                    }
                }
                for (int32_t j : extra) cur_bias[j] = h_boost;

                if (qsa.blk_mask) {
                    int nbmask = (n_blocks + 31)/32;
                    int nbstride = nbmask + r;
                    GGML_ASSERT(qsa.blk_mask->ne[0] == nbstride && qsa.blk_mask->ne[1] == n_tokens && qsa.blk_mask->type == GGML_TYPE_I32);
                    GGML_ASSERT(qsa.blk_mask->buffer && ggml_backend_buffer_is_host(qsa.blk_mask->buffer));
                    auto mask = (uint32_t *)qsa.blk_mask->data + size_t(i)*nbstride;
                    std::sort(extra.begin(), extra.end());
                    // Should not be needed, but just in case
                    for (int32_t last = n_kv - 1; (int32_t) extra.size() < r - 1; --last) extra.push_back(last);
                    std::copy(extra.begin(), extra.end(), mask + nbmask);
                    std::fill_n(mask, nbmask, 0u);
                    bool partial = false;
                    int n_ordinary = 0;
                    for (int b = 0; b < n_blocks; ++b) {
                        if (blk_min[b] > q) continue;
                        int n = r;
                        if (blk_max[b] > q || b*r == tail_start) {
                            n = std::count(cur_bias + b*r, cur_bias + (b + 1)*r, h_zero);
                        }
                        if (n > 0) mask[b >> 5] |= 1u << (b & 31);
                        partial |= n > 0 && n < r;
                        n_ordinary += n;
                    }
                    mask[nbstride - 1] = partial || n_ordinary < qsa.top_k_cells;
                }
            }
        };
        if (n_kv >= 1024 && n_tokens >= 32) {
            // the same threshold the KQ_mask fill below uses for the same iteration space
            const int n_thread = std::max(1, int(std::thread::hardware_concurrency()/2));
            const int32_t npt = (n_tokens + n_thread - 1)/n_thread;
            std::vector<std::thread> workers;
            for (int32_t i0 = npt; i0 < n_tokens; i0 += npt) {
                workers.emplace_back(fill_bias, i0, std::min(n_tokens, i0 + npt));
            }
            fill_bias(0, std::min(n_tokens, npt));
            for (auto & w : workers) w.join();
        } else {
            fill_bias(0, n_tokens);
        }

        // stays set while the window does not cover the stale blocks
        lctx.qsa_pooled_stale = b_last - b_first >= n_win;

    }

    if (batch.token && lctx.inp_tokens) {
#if IK_PRINT_TIMING == 2
        auto tim1 = ggml_time_us();
#endif
        const int64_t n_tokens = batch.n_tokens;

        ggml_backend_tensor_set(lctx.inp_tokens, batch.token, 0, n_tokens*ggml_element_size(lctx.inp_tokens));

        if (!lctx.inp_engram_rows.empty()) {
            const auto & hp = lctx.model.hparams;
            for (int64_t i = 0; i < n_tokens; ++i) {
                GGML_ASSERT((!batch.n_seq_id || batch.n_seq_id[i] == 1) &&
                        "engram n-gram lookups do not support tokens shared by multiple sequences");
            }
            for (ggml_tensor * ids : lctx.inp_engram_gate_ids) {
                std::vector<int32_t> v(ids->ne[0]);
                for (int32_t k = 0; k < (int32_t) v.size(); ++k) v[k] = k;
                ggml_backend_tensor_set(ids, v.data(), 0, v.size()*sizeof(int32_t));
            }
            std::vector<llama_token> prev;
            llama_kv_prev_tokens(lctx.kv_self, batch, hp.engram_max_ngram_size - 1, prev);
            for (size_t eg = 0; eg < lctx.inp_engram_rows.size(); ++eg) {
                if (lctx.inp_engram_rows[eg]) {
                    llama_set_engram_rows(lctx, batch, (int) eg, lctx.inp_engram_rows[eg], prev);
                }
            }
        }
        if (lctx.inp_engram_gate_mask) {
            std::vector<float> m(n_tokens, 1.0f);
            for (int64_t i = 0; i < n_tokens; ++i) {
                if (batch.token[i] == DSV41_IMAGE_TOKEN_ID) m[i] = 0.0f;
            }
            ggml_backend_tensor_set(lctx.inp_engram_gate_mask, m.data(), 0, m.size()*sizeof(float));
        }
#if IK_PRINT_TIMING == 2
        auto tim2 = ggml_time_us();
        printf("set_inputs(token): %d us\n", int(tim2-tim1));
#endif
    }

    if (batch.embd) {
#if IK_PRINT_TIMING == 2
        auto tim1 = ggml_time_us();
#endif
        const int64_t n_embd   = hparams.n_embd;
        const int64_t n_tokens = batch.n_tokens;

        ggml_backend_tensor_set(lctx.inp_embd, batch.embd, 0, n_tokens*n_embd*ggml_element_size(lctx.inp_embd));

        if (lctx.inp_engram_gate_mask) {
            std::vector<float> m(n_tokens, 0.0f);
            ggml_backend_tensor_set(lctx.inp_engram_gate_mask, m.data(), 0, m.size()*sizeof(float));
        }
        if (!lctx.inp_engram_rows.empty()) {
            for (int64_t i = 0; i < n_tokens; ++i) {
                GGML_ASSERT((!batch.n_seq_id || batch.n_seq_id[i] == 1) &&
                        "engram n-gram lookups do not support tokens shared by multiple sequences");
            }
            for (ggml_tensor * ids : lctx.inp_engram_gate_ids) {
                std::vector<int32_t> v(ids->ne[0]);
                for (int32_t k = 0; k < (int32_t) v.size(); ++k) v[k] = k;
                ggml_backend_tensor_set(ids, v.data(), 0, v.size()*sizeof(int32_t));
            }
            std::vector<llama_token> prev;
            llama_kv_prev_tokens(lctx.kv_self, batch, hparams.engram_max_ngram_size - 1, prev);
            for (size_t eg = 0; eg < lctx.inp_engram_rows.size(); ++eg) {
                if (lctx.inp_engram_rows[eg]) {
                    llama_set_engram_rows(lctx, batch, (int) eg, lctx.inp_engram_rows[eg], prev);
                }
            }
        }
#if IK_PRINT_TIMING == 2
        auto tim2 = ggml_time_us();
        printf("set_inputs(embd): %d us\n", int(tim2-tim1));
#endif
    }

    if (batch.pos && lctx.inp_pos) {
#if IK_PRINT_TIMING == 2
        auto tim1 = ggml_time_us();
#endif
        const int64_t n_tokens = batch.n_tokens;
        const int n_pos_per_embd =  hparams.rope_type == LLAMA_ROPE_TYPE_MROPE || hparams.rope_type == LLAMA_ROPE_TYPE_IMROPE ? 4 : 1;
        ggml_backend_tensor_set(lctx.inp_pos, batch.pos, 0, n_tokens*n_pos_per_embd*ggml_element_size(lctx.inp_pos));
#if IK_PRINT_TIMING == 2
        auto tim2 = ggml_time_us();
        printf("set_inputs(pos): %d us\n", int(tim2-tim1));
#endif
    }

    if (lctx.model.arch == LLM_ARCH_INKLING2_LOOP) {
        const auto & cache = lctx.kv_self;
        const int extent = hparams.inkling_relative_extent_max();
        if (cparams.flash_attn) {
            ggml_backend_tensor_set(lctx.inp_pos_q, batch.pos, 0, batch.n_tokens * sizeof(llama_pos));
        }
        auto fill_positions = [&](ggml_tensor * input, bool compact) {
            if (!input) {
                return;
            }
            const int width = input->ne[0];
            auto * data = (int32_t *) input->data;
            GGML_ASSERT(ggml_backend_buffer_is_host(input->buffer));
            auto key_position = [&](int row) {
                return compact ? cache.pos_base_swa + (llama_pos) lctx.swa_window_view.win_off + row - (llama_pos) cache.sink_rows
                               : cache.cells[row].pos;
            };
            if (cparams.flash_attn) {
                for (int c = 0; c < width; ++c) {
                    data[c] = key_position(c);
                }
            } else {
                for (int t = 0; t < batch.n_tokens; ++t) {
                    for (int c = 0; c < width; ++c) {
                        const llama_pos key_pos = key_position(c);
                        const int distance = key_pos >= 0 ? batch.pos[t] - key_pos : extent;
                        data[(size_t) t * width + c] = distance >= 0 && distance < extent ? distance : extent;
                    }
                }
            }
        };
        fill_positions(cparams.flash_attn ? lctx.inp_pos_k : lctx.inp_rel_pos, false);
        fill_positions(cparams.flash_attn ? lctx.inp_pos_k_swa : lctx.inp_rel_pos_swa, true);
        if (lctx.inp_scale) {
            lctx.scale_data.resize(batch.n_tokens);
            for (int t = 0; t < batch.n_tokens; ++t) {
                const float ratio = (batch.pos[t] + 1.0f) / hparams.n_log_scale_floor;
                lctx.scale_data[t] = 1.0f + hparams.f_log_scale_alpha * std::log(std::max(ratio, 1.0f));
            }
            ggml_backend_tensor_set(lctx.inp_scale, lctx.scale_data.data(), 0, batch.n_tokens * sizeof(float));
        }
    }

    if (lctx.inp_mtp_carry) {
        const size_t n_floats = (size_t) ggml_nelements(lctx.inp_mtp_carry);
        if (lctx.mtp_carry_pending) {
            // retire the async readback issued after the previous warmup/update before
            // touching the host buffer
            ggml_backend_sched_synchronize(lctx.sched);
            lctx.mtp_carry_pending = false;
        }
        if (lctx.cparams.mtp_op_type == MTP_OP_WARMUP && batch.pos && batch.pos[0] == 0) {
            // fresh prompt warmup: no committed history for the deeper heads yet
            lctx.mtp_carry.assign(n_floats, 0.0f);
        } else if (lctx.mtp_carry.size() < n_floats) {
            lctx.mtp_carry.resize(n_floats, 0.0f);
        }
        ggml_backend_tensor_set(lctx.inp_mtp_carry, lctx.mtp_carry.data(), 0, n_floats*sizeof(float));
    }

    if (lctx.inp_pos && lctx.inp_scale) {
#if IK_PRINT_TIMING == 2
        auto tim1 = ggml_time_us();
#endif
        int n_tokens = batch.n_tokens;
        GGML_ASSERT(ggml_nelements(lctx.inp_scale) >= n_tokens);
        if (int(lctx.scale_data.size()) < n_tokens) lctx.scale_data.resize(n_tokens);
        int n_pos_per_token = 1;
        for (int i = 0; i < n_tokens; ++i) {
            lctx.scale_data[i] = std::log(std::floor((batch.pos[i] + 1.0f) / hparams.n_attn_temp_floor_scale) + 1.0f) * hparams.f_attn_temp_scale + 1.0f;
        }
        ggml_backend_tensor_set(lctx.inp_scale, lctx.scale_data.data(), 0, n_tokens*n_pos_per_token*ggml_element_size(lctx.inp_scale));
#if IK_PRINT_TIMING == 2
        auto tim2 = ggml_time_us();
        printf("set_inputs(scale): %d us\n", int(tim2-tim1));
#endif
    }

    if (lctx.inp_reasoning_effort) {
        GGML_ASSERT(ggml_nelements(lctx.inp_reasoning_effort) >= batch.n_tokens);
        auto & data = lctx.reasoning_effort_data;
        data.resize(batch.n_tokens);

        for (int64_t j = 0; j < batch.n_tokens; ++j) {
            float alpha = lctx.model.reasoning_effort_default_alpha;
            if (batch.seq_id && batch.seq_id[j]) {
                auto it = lctx.reasoning_effort_by_seq.find(batch.seq_id[j][0]);
                if (it != lctx.reasoning_effort_by_seq.end()) {
                    alpha = it->second;
                }
            }
            data[j] = alpha;
        }
        ggml_backend_tensor_set(lctx.inp_reasoning_effort, data.data(), 0,
                data.size() * sizeof(float));
    }

    if (hparams.causal_attn || cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
#if IK_PRINT_TIMING == 2
        auto tim1 = ggml_time_us();
#endif
        const int64_t n_tokens = batch.n_tokens;
        if (n_tokens > 1 && !cparams.mtp && lctx.n_outputs < n_tokens &&
                !llm_arch_requires_all_graph_output_rows(lctx.model.arch)) {
            GGML_ASSERT(lctx.inp_out_ids && "every model that can must skip unused outputs");
        }

        if (lctx.inp_out_ids && lctx.inp_out_ids->buffer) {
        GGML_ASSERT(ggml_backend_buffer_is_host(lctx.inp_out_ids->buffer));
        int32_t * data = (int32_t *) lctx.inp_out_ids->data;

        if (lctx.n_outputs == n_tokens) {
            for (int i = 0; i < n_tokens; ++i) {
                data[i] = i;
            }
        } else if (batch.logits) {
            int32_t n_outputs = 0;
            for (int i = 0; i < n_tokens; ++i) {
                if (batch.logits[i]) {
                    data[n_outputs++] = i;
                }
            }
            // the graph needs to have been passed the correct number of outputs
            GGML_ASSERT(lctx.n_outputs == n_outputs);
        } else if (lctx.n_outputs == 1) {
            // only keep last output
            data[0] = n_tokens - 1;
        } else {
            GGML_ASSERT(lctx.n_outputs == 0);
        }
        }
#if IK_PRINT_TIMING == 2
        auto tim2 = ggml_time_us();
        printf("set_inputs(outputs): %d us\n", int(tim2-tim1));
#endif
    }

    GGML_ASSERT(
        // (!a || b) is a logical implication (a -> b)
        // !hparams.causal_attn -> !cparams.causal_attn
        (hparams.causal_attn || !cparams.causal_attn) &&
        "causal attention is not supported by this model"
    );

    if (lctx.inp_KQ_mask || lctx.inp_KQ_mask_swa || lctx.inp_KQ_mask_swa_win) {
#if IK_PRINT_TIMING == 2
        auto tim1 = ggml_time_us();
#endif
        // NOTE: hparams.causal_attn indicates the model is capable of generation and uses the kv cache.
        // mask_kv_self/n_kv are needed in both the causal branch and the non-causal flash-attn branch below.
        const llama_kv_cache & mask_kv_self =
            ((lctx.model.arch == LLM_ARCH_GEMMA4_MTP || lctx.model.arch == LLM_ARCH_GEMMA4_ASSISTANT) && lctx.mtp_target_ctx != nullptr)
                ? lctx.mtp_target_ctx->kv_self
                : kv_self;
        const int64_t n_kv = mask_kv_self.n;
        // openPangu: the NextN/MTP layers carry their own sliding window, and MTP graphs
        // run with mtp_op_type set, so the effective window is per-context.
        const uint32_t n_swa_eff = lctx.model.arch == LLM_ARCH_OPENPANGU &&
                cparams.mtp_op_type != MTP_OP_NONE && hparams.n_swa_mtp > 0
                ? hparams.n_swa_mtp : hparams.n_swa;
        if (cparams.causal_attn && !lctx.is_encoding) {
            const int64_t n_tokens = batch.n_tokens;


            float * data     = nullptr;
            float * data_swa = nullptr;
            float * data_swa_win = nullptr;
            ggml_half * data_f16     = nullptr;
            ggml_half * data_swa_f16 = nullptr;
            ggml_half * data_swa_win_f16 = nullptr;

            if (lctx.inp_KQ_mask) {
                GGML_ASSERT(ggml_backend_buffer_is_host(lctx.inp_KQ_mask->buffer));
                if (cparams.flash_attn) {
                    data_f16 = (ggml_half *)lctx.inp_KQ_mask->data;
                } else {
                    data = (float *) lctx.inp_KQ_mask->data;
                }
            }

            if (lctx.inp_KQ_mask_swa) {
                GGML_ASSERT(ggml_backend_buffer_is_host(lctx.inp_KQ_mask_swa->buffer));
                if (cparams.flash_attn) {
                    data_swa_f16 = (ggml_half *) lctx.inp_KQ_mask_swa->data;
                } else {
                    data_swa = (float *) lctx.inp_KQ_mask_swa->data;
                }
            }

            if (lctx.inp_KQ_mask_swa_win) {
                GGML_ASSERT(ggml_backend_buffer_is_host(lctx.inp_KQ_mask_swa_win->buffer));
                if (cparams.flash_attn) {
                    data_swa_win_f16 = (ggml_half *) lctx.inp_KQ_mask_swa_win->data;
                } else {
                    data_swa_win = (float *) lctx.inp_KQ_mask_swa_win->data;
                }
            }

            if (data_swa_win || data_swa_win_f16) {
                const auto & built = lctx.swa_window_view;
                const uint32_t pad = llama_kv_cache::get_padding(cparams.flash_attn);
                const int64_t n_stored = &mask_kv_self == &kv_self ? n_tokens : 0;
                const int64_t live = built.compacted
                    ? (int64_t) mask_kv_self.live_swa() + n_stored : 0;
                const llama_swa_window_view view = built.compacted
                    ? llama_swa_calc_window_view_compact(live, mask_kv_self.sink_rows,
                                                         n_tokens, built.window, pad)
                    : llama_swa_calc_window_view(n_kv, n_tokens, built.window, pad);
                GGML_ASSERT(built.active && view.engaged &&
                        "SWA window view must be engaged when KQ_mask_swa_win is present");
                GGML_ASSERT(built.n_kv == n_kv && built.n_tokens == n_tokens &&
                        built.pad == pad && built.w_view == view.w_view &&
                        built.win_off == view.win_off &&
                        "SWA window view reuse-key mismatch");

                const int64_t W_view  = built.w_view;
                const int64_t win_off = built.win_off;
                const bool      compacted    = built.compacted;
                const int64_t   row_base     = mask_kv_self.sink_rows;
                const int64_t   row_end      = mask_kv_self.head_swa + n_stored;
                const llama_pos pos_base     = mask_kv_self.pos_base_swa;
                for (int j = 0; j < n_tokens; ++j) {
                    const llama_pos    pos    = batch.pos[j];
                    const llama_seq_id seq_id = batch.seq_id[j][0];
                    for (int64_t c = 0; c < W_view; ++c) {
                        const int64_t i = win_off + c;
                        const llama_pos cell_pos = compacted
                            ? pos_base + (llama_pos) (i - row_base) : mask_kv_self.cells[i].pos;
                        const bool in_seq = compacted
                            ? cell_pos >= pos_base && i < row_end : mask_kv_self.cells[i].has_seq_id(seq_id);
                        float f;
                        if (!in_seq || cell_pos > pos) {
                            f = -INFINITY;
                        } else {
                            f = hparams.use_alibi ? -std::abs(cell_pos - pos) : 0.0f;
                        }

                        if (f > -INFINITY) {
                            if (hparams.n_attn_chunk) {
                                llama_pos pos_chunk_start = (pos / hparams.n_attn_chunk) * hparams.n_attn_chunk;
                                if (cell_pos < pos_chunk_start || pos < pos_chunk_start) {
                                    f = -INFINITY;
                                }
                            } else if (pos - cell_pos >= (int32_t) built.window) {
                                f = -INFINITY;
                            }
                        }

                        if (data_swa_win) {
                            data_swa_win[j*W_view + c] = f;
                        }
                        if (data_swa_win_f16) {
                            data_swa_win_f16[j*W_view + c] = ggml_fp32_to_fp16(f);
                        }
                    }
                }

                const int64_t n_tokens_padded = GGML_PAD(n_tokens, GGML_KQ_MASK_PAD);
                if (n_tokens_padded > n_tokens) {
                    if (data_swa_win) {
                        std::fill(data_swa_win + int64_t(n_tokens)*W_view, data_swa_win + n_tokens_padded*W_view, -INFINITY);
                    }
                    if (data_swa_win_f16) {
                        const ggml_half h_inf = ggml_fp32_to_fp16(-INFINITY);
                        std::fill(data_swa_win_f16 + int64_t(n_tokens)*W_view, data_swa_win_f16 + n_tokens_padded*W_view, h_inf);
                    }
                }
            }

            auto noalibi_f16 = [&mask_kv_self, &hparams, n_kv, n_swa_eff, data_f16, data_swa_f16]<bool is_single_sequence = false> (int j, llama_pos pos, llama_seq_id seq_id, int first, int last) {
                ggml_half h_inf  = ggml_fp32_to_fp16(-INFINITY);
                ggml_half h_zero = ggml_fp32_to_fp16(0.f);
                for (int i = first; i < last; ++i) {
                    ggml_half h;
                    if constexpr (is_single_sequence) {
                        h = mask_kv_self.cells[i].pos < 0 || mask_kv_self.cells[i].pos > pos ? h_inf : h_zero;
                    } else {
                        h = !mask_kv_self.cells[i].has_seq_id(seq_id) || mask_kv_self.cells[i].pos > pos ? h_inf : h_zero;
                    }
                    if (data_f16) data_f16[j*n_kv + i] = h;
                    if (data_swa_f16) {
                        if (h != h_inf) {
                            if (hparams.n_attn_chunk) {
                                llama_pos pos_chunk_start = (pos / hparams.n_attn_chunk) * hparams.n_attn_chunk;
                                if (mask_kv_self.cells[i].pos < pos_chunk_start || pos < pos_chunk_start) {
                                    h = h_inf;
                                }
                            } else {
                                if (pos - mask_kv_self.cells[i].pos >= (int32_t)n_swa_eff) {
                                    h = h_inf;
                                }
                            }
                        }
                        data_swa_f16[j*n_kv + i] = h;
                    }
                }
            };

            const bool need_full_mask = data || data_f16 || data_swa || data_swa_f16;
            if (need_full_mask && n_kv >= 1024 && n_tokens >= 32) {
                int n_thread = std::max(1, int(std::thread::hardware_concurrency()/2));
                int npt = 256*((n_kv/256 + n_thread - 1)/n_thread);
                auto compute = [&batch, &mask_kv_self, &hparams, &cparams, &noalibi_f16, n_tokens, n_kv, n_swa_eff, npt, data, data_swa, data_f16, data_swa_f16] (int ith) {
                    int first = ith * npt;
                    int last  = std::min(int(n_kv), first + npt);
                    if (last <= first) return;
                    for (int j = 0; j < n_tokens; ++j) {
                        const llama_pos    pos    = batch.pos[j];
                        const llama_seq_id seq_id = batch.seq_id[j][0];

                        if (!hparams.use_alibi && cparams.flash_attn) {
                            if (cparams.n_seq_max == 1) {
                                noalibi_f16.template operator()<true>(j, pos, seq_id, first, last);
                            } else {
                                noalibi_f16(j, pos, seq_id, first, last);
                            }
                            continue;
                        }

                        for (int i = first; i < last; ++i) {
                            float f;
                            if (!mask_kv_self.cells[i].has_seq_id(seq_id) || mask_kv_self.cells[i].pos > pos) {
                                f = -INFINITY;
                            } else {
                                if (hparams.use_alibi) {
                                    f = -std::abs(mask_kv_self.cells[i].pos - pos);
                                } else {
                                    f = 0.0f;
                                }
                            }

                            if (data) {
                                data[j*n_kv + i] = f;
                            }
                            if (data_f16) {
                                data_f16[j*n_kv + i] = ggml_fp32_to_fp16(f);
                            }

                            // may need to cut off old tokens for sliding window
                            if (data_swa || data_swa_f16) {
                                if (f > -INFINITY) {
                                    if (hparams.n_attn_chunk) {
                                        llama_pos pos_chunk_start = (pos / hparams.n_attn_chunk) * hparams.n_attn_chunk;
                                        if (mask_kv_self.cells[i].pos < pos_chunk_start || pos < pos_chunk_start) {
                                            f = -INFINITY;
                                        }
                                    } else {
                                        if (pos - mask_kv_self.cells[i].pos >= (int32_t)n_swa_eff) {
                                            f = -INFINITY;
                                        }
                                    }
                                }
                                if (data_swa) {
                                    data_swa[j*n_kv + i] = f;
                                }
                                if (data_swa_f16) {
                                    data_swa_f16[j*n_kv + i] = ggml_fp32_to_fp16(f);
                                }
                            }
                        }
                    }
                };
                std::vector<std::thread> workers(n_thread-1);
                auto run = [](std::vector<std::thread> & workers, auto && fn) {
                    int it = 0;
                    for (auto& w : workers) w = std::thread(fn, it++);
                    fn(it);
                    for (auto& w : workers) w.join();
                };
                if (!hparams.use_alibi && cparams.flash_attn && data_f16 && !data_swa_f16) {
                    std::vector<llama_seq_id> seqs;
                    std::vector<int32_t> tok_seq(n_tokens);
                    for (int j = 0; j < n_tokens; ++j) {
                        const llama_seq_id s = batch.seq_id[j][0];
                        auto f = std::find(seqs.begin(), seqs.end(), s);
                        tok_seq[j] = int32_t(f - seqs.begin());
                        if (f == seqs.end()) {
                            seqs.push_back(s);
                        }
                    }
                    const llama_pos p_none = std::numeric_limits<llama_pos>::max();
                    std::vector<llama_pos> vis(seqs.size()*n_kv);
                    auto fill_vis = [&](int ith) {
                        const int64_t first = int64_t(ith)*npt;
                        const int64_t last  = std::min(n_kv, first + npt);
                        for (size_t s = 0; s < seqs.size(); ++s) {
                            llama_pos * v = vis.data() + s*n_kv;
                            for (int64_t i = first; i < last; ++i) {
                                const auto & cell = mask_kv_self.cells[i];
                                v[i] = cell.has_seq_id(seqs[s]) ? cell.pos : p_none;
                            }
                        }
                    };
                    const int tpt = (n_tokens + n_thread - 1)/n_thread;
                    auto fill_rows = [&](int ith) {
                        const ggml_half h_inf  = ggml_fp32_to_fp16(-INFINITY);
                        const ggml_half h_zero = ggml_fp32_to_fp16(0.f);
                        const int j1 = std::min(int(n_tokens), (ith + 1)*tpt);
                        for (int j = ith*tpt; j < j1; ++j) {
                            const llama_pos pos = batch.pos[j];
                            const llama_pos * v = vis.data() + size_t(tok_seq[j])*n_kv;
                            ggml_half * dst = data_f16 + int64_t(j)*n_kv;
                            for (int64_t i = 0; i < n_kv; ++i) {
                                dst[i] = v[i] > pos ? h_inf : h_zero;
                            }
                        }
                    };
                    run(workers, fill_vis);
                    run(workers, fill_rows);
                } else {
                    run(workers, compute);
                }
                int64_t n_tokens_padded = GGML_PAD(n_tokens, GGML_KQ_MASK_PAD);
                if (n_tokens_padded > n_tokens) {
                    if (data) {
                        std::fill(data + int64_t(n_tokens)*n_kv, data + n_tokens_padded*n_kv, -INFINITY);
                    }
                    if (data_f16) {
                        ggml_half h_inf = ggml_fp32_to_fp16(-INFINITY);
                        std::fill(data_f16 + int64_t(n_tokens)*n_kv, data_f16 + n_tokens_padded*n_kv, h_inf);
                    }
                    if (data_swa) {
                        std::fill(data_swa + int64_t(n_tokens)*n_kv, data_swa + n_tokens_padded*n_kv, -INFINITY);
                    }
                    if (data_swa_f16) {
                        ggml_half h_inf = ggml_fp32_to_fp16(-INFINITY);
                        std::fill(data_swa_f16 + int64_t(n_tokens)*n_kv, data_swa_f16 + n_tokens_padded*n_kv, h_inf);
                    }
                }
            }
            else if (need_full_mask) {

            // For causal attention, use only the previous KV cells
            // of the correct sequence for each token of the batch.
            // It's assumed that if a token in the batch has multiple sequences, they are equivalent.
            for (int h = 0; h < 1; ++h) {
                for (int j = 0; j < n_tokens; ++j) {
                    const llama_pos    pos    = batch.pos[j];
                    const llama_seq_id seq_id = batch.seq_id[j][0];

                    if (!hparams.use_alibi && cparams.flash_attn) {
                        if (cparams.n_seq_max == 1) {
                            noalibi_f16.template operator()<true>(j, pos, seq_id, 0, n_kv);
                        } else {
                            noalibi_f16(j, pos, seq_id, 0, n_kv);
                        }
                        continue;
                    }

                    for (int i = 0; i < n_kv; ++i) {
                        float f;
                        if (!mask_kv_self.cells[i].has_seq_id(seq_id) || mask_kv_self.cells[i].pos > pos) {
                            f = -INFINITY;
                        } else {
                            if (hparams.use_alibi) {
                                f = -std::abs(mask_kv_self.cells[i].pos - pos);
                            } else {
                                f = 0.0f;
                            }
                        }

                        if (data) {
                            data[h*(n_kv*n_tokens) + j*n_kv + i] = f;
                        }
                        if (data_f16) {
                            data_f16[h*(n_kv*n_tokens) + j*n_kv + i] = ggml_fp32_to_fp16(f);
                        }

                        // may need to cut off old tokens for sliding window
                        if (data_swa || data_swa_f16) {
                            if (hparams.n_attn_chunk) {
                                llama_pos pos_chunk_start = (pos / hparams.n_attn_chunk) * hparams.n_attn_chunk;
                                if (mask_kv_self.cells[i].pos < pos_chunk_start || pos < pos_chunk_start) {
                                    f = -INFINITY;
                                }
                            } else {
                                if (pos - mask_kv_self.cells[i].pos >= (int32_t)n_swa_eff) {
                                    f = -INFINITY;
                                }
                            }
                            if (data_swa) {
                                data_swa[h*(n_kv*n_tokens) + j*n_kv + i] = f;
                            }
                            if (data_swa_f16) {
                                data_swa_f16[h*(n_kv*n_tokens) + j*n_kv + i] = ggml_fp32_to_fp16(f);
                            }
                        }
                    }
                }

                int64_t n_tokens_padded = GGML_PAD(n_tokens, GGML_KQ_MASK_PAD);
                if (n_tokens_padded > n_tokens) {
                    if (data) {
                        std::fill(data + int64_t(n_tokens)*n_kv, data + n_tokens_padded*n_kv, -INFINITY);
                    }
                    if (data_f16) {
                        ggml_half h_inf = ggml_fp32_to_fp16(-INFINITY);
                        std::fill(data_f16 + int64_t(n_tokens)*n_kv, data_f16 + n_tokens_padded*n_kv, h_inf);
                    }
                    if (data_swa) {
                        std::fill(data_swa + int64_t(n_tokens)*n_kv, data_swa + n_tokens_padded*n_kv, -INFINITY);
                    }
                    if (data_swa_f16) {
                        ggml_half h_inf = ggml_fp32_to_fp16(-INFINITY);
                        std::fill(data_swa_f16 + int64_t(n_tokens)*n_kv, data_swa_f16 + n_tokens_padded*n_kv, h_inf);
                    }
                }
            }
            }
#if IK_PRINT_TIMING == 2
            auto tim2 = ggml_time_us();
            printf("set_inputs(mask1): %d us\n", int(tim2-tim1));
#endif
        } else {
            // when using kv cache, the mask needs to match the kv cache size
            const int64_t n_tokens = batch.n_tokens;
            const int64_t n_stride = hparams.causal_attn && !lctx.is_encoding ? kv_self.n : n_tokens;

            float * data     = nullptr;
            float * data_swa = nullptr;
            float * data_swa_win = nullptr;
            ggml_half * data_f16     = nullptr;
            ggml_half * data_swa_f16 = nullptr;
            ggml_half * data_swa_win_f16 = nullptr;

            if (lctx.inp_KQ_mask) {
                GGML_ASSERT(ggml_backend_buffer_is_host(lctx.inp_KQ_mask->buffer));
                if (cparams.flash_attn) {
                    data_f16 = (ggml_half *)lctx.inp_KQ_mask->data;
                } else {
                    data = (float *) lctx.inp_KQ_mask->data;
                }
            }

            if (lctx.inp_KQ_mask_swa) {
                GGML_ASSERT(ggml_backend_buffer_is_host(lctx.inp_KQ_mask_swa->buffer));
                if (cparams.flash_attn) {
                    data_swa_f16 = (ggml_half *) lctx.inp_KQ_mask_swa->data;
                } else {
                    data_swa = (float *) lctx.inp_KQ_mask_swa->data;
                }
            }

            if (lctx.inp_KQ_mask_swa_win) {
                GGML_ASSERT(ggml_backend_buffer_is_host(lctx.inp_KQ_mask_swa_win->buffer));
                if (cparams.flash_attn) {
                    data_swa_win_f16 = (ggml_half *) lctx.inp_KQ_mask_swa_win->data;
                } else {
                    data_swa_win = (float *) lctx.inp_KQ_mask_swa_win->data;
                }
            }

            // For causal models running in non-causal mode (e.g., Gemma-4 image decode),
            // the flash-attn mask is allocated as [n_kv, n_tokens_pad] and must be filled
            // using KV cache cell metadata — not batch-token indices — because image tokens
            // occupy cells starting at n_past, not at cell 0.
            // non-causal image span: bidirectional; DSV4 keeps its own span handling
            const bool non_causal       = !cparams.causal_attn;
            const bool bidirectional    = non_causal && !hparams.swa_full_non_causal;
            const bool swa_skip_window  = non_causal && hparams.swa_full_non_causal;
            std::unordered_map<llama_seq_id, llama_pos> ubatch_span_min;
            if (swa_skip_window) {
                for (int j = 0; j < n_tokens; ++j) {
                    const llama_seq_id sid = batch.seq_id[j][0];
                    auto it = ubatch_span_min.find(sid);
                    if (it == ubatch_span_min.end() || batch.pos[j] < it->second) {
                        ubatch_span_min[sid] = batch.pos[j];
                    }
                }
            }
            // the compact-window mask needs the same in-span exemption in the non-causal path
            if (data_swa_win || data_swa_win_f16) {
                const auto & built = lctx.swa_window_view;
                const uint32_t pad = llama_kv_cache::get_padding(cparams.flash_attn);
                const int64_t live = built.compacted
                    ? (int64_t) mask_kv_self.live_swa() + n_tokens : 0;
                const llama_swa_window_view view = built.compacted
                    ? llama_swa_calc_window_view_compact(live, mask_kv_self.sink_rows,
                                                         n_tokens, built.window, pad)
                    : llama_swa_calc_window_view(n_kv, n_tokens, built.window, pad);
                GGML_ASSERT(built.active && view.engaged &&
                        "SWA window view must be engaged when KQ_mask_swa_win is present");
                GGML_ASSERT(built.n_kv == n_kv && built.n_tokens == n_tokens &&
                        built.pad == pad && built.w_view == view.w_view &&
                        built.win_off == view.win_off &&
                        "SWA window view reuse-key mismatch");

                const int64_t W_view  = built.w_view;
                const int64_t win_off = built.win_off;
                const bool      compacted    = built.compacted;
                const int64_t   row_base     = mask_kv_self.sink_rows;
                const int64_t   row_end      = mask_kv_self.head_swa +
                    (&mask_kv_self == &kv_self ? n_tokens : 0);
                const llama_pos pos_base     = mask_kv_self.pos_base_swa;
                for (int j = 0; j < n_tokens; ++j) {
                    const llama_pos    pos    = batch.pos[j];
                    const llama_seq_id seq_id = batch.seq_id[j][0];
                    const bool span_min_set = swa_skip_window && ubatch_span_min.find(seq_id) != ubatch_span_min.end();
                    const llama_pos span_min = span_min_set ? ubatch_span_min[seq_id] : 0;
                    for (int64_t c = 0; c < W_view; ++c) {
                        const int64_t i = win_off + c;
                        const llama_pos cell_pos = compacted
                            ? pos_base + (llama_pos) (i - row_base) : mask_kv_self.cells[i].pos;
                        const bool in_seq = compacted
                            ? cell_pos >= pos_base && i < row_end : mask_kv_self.cells[i].has_seq_id(seq_id);
                        float f;
                        if (!in_seq || (!bidirectional && cell_pos > pos)) {
                            f = -INFINITY;
                        } else {
                            f = hparams.use_alibi ? -std::abs(cell_pos - pos) : 0.0f;
                        }

                        if (f > -INFINITY) {
                            if (hparams.n_attn_chunk) {
                                llama_pos pos_chunk_start = (pos / hparams.n_attn_chunk) * hparams.n_attn_chunk;
                                if (cell_pos < pos_chunk_start || pos < pos_chunk_start) {
                                    f = -INFINITY;
                                }
                            } else if (pos - cell_pos >= (int32_t) built.window) {
                                if (!(span_min_set && cell_pos >= span_min)) {
                                    f = -INFINITY;
                                }
                            }
                        }

                        if (data_swa_win) {
                            data_swa_win[j*W_view + c] = f;
                        }
                        if (data_swa_win_f16) {
                            data_swa_win_f16[j*W_view + c] = ggml_fp32_to_fp16(f);
                        }
                    }
                }

                const int64_t n_tokens_padded = GGML_PAD(n_tokens, GGML_KQ_MASK_PAD);
                if (n_tokens_padded > n_tokens) {
                    if (data_swa_win) {
                        std::fill(data_swa_win + int64_t(n_tokens)*W_view, data_swa_win + n_tokens_padded*W_view, -INFINITY);
                    }
                    if (data_swa_win_f16) {
                        const ggml_half h_inf = ggml_fp32_to_fp16(-INFINITY);
                        std::fill(data_swa_win_f16 + int64_t(n_tokens)*W_view, data_swa_win_f16 + n_tokens_padded*W_view, h_inf);
                    }
                }
            }

            if (cparams.flash_attn && hparams.causal_attn && !lctx.is_encoding) {
                const ggml_half h_inf  = ggml_fp32_to_fp16(-INFINITY);
                const ggml_half h_zero = ggml_fp32_to_fp16(0.f);
                for (int j = 0; j < n_tokens; ++j) {
                    const llama_seq_id seq_id = batch.seq_id[j][0];
                    const llama_pos    pos    = batch.pos[j];
                    const bool span_min_set = swa_skip_window && ubatch_span_min.find(seq_id) != ubatch_span_min.end();
                    const llama_pos span_min = span_min_set ? ubatch_span_min[seq_id] : 0;
                    for (int i = 0; i < n_kv; ++i) {
                        const bool valid = mask_kv_self.cells[i].has_seq_id(seq_id);
                        if (data_f16) {
                            data_f16[j*n_kv + i] = valid ? h_zero : h_inf;
                        }
                        if (data_swa_f16) {
                            ggml_half h = valid ? h_zero : h_inf;
                            if (h == h_zero) {
                                if (hparams.n_attn_chunk) {
                                    const llama_pos pos_chunk_start = (pos / hparams.n_attn_chunk) * hparams.n_attn_chunk;
                                    if (mask_kv_self.cells[i].pos < pos_chunk_start || pos < pos_chunk_start) {
                                        h = h_inf;
                                    }
                                } else if (pos - mask_kv_self.cells[i].pos >= (int32_t)n_swa_eff) {
                                    // swa_full_non_causal: skip the window for in-span cells
                                    if (!(span_min_set && mask_kv_self.cells[i].pos >= span_min)) {
                                        h = h_inf;
                                    }
                                }
                            }
                            data_swa_f16[j*n_kv + i] = h;
                        }
                    }
                }
                const int64_t n_tokens_padded = GGML_PAD(n_tokens, GGML_KQ_MASK_PAD);
                if (n_tokens_padded > n_tokens) {
                    if (data_f16) {
                        std::fill(data_f16 + n_tokens*n_kv, data_f16 + n_tokens_padded*n_kv, h_inf);
                    }
                    if (data_swa_f16) {
                        std::fill(data_swa_f16 + n_tokens*n_kv, data_swa_f16 + n_tokens_padded*n_kv, h_inf);
                    }
                }
            } else {

            // an F16 mask can be wider than n_tokens (padded K/V for non-causal flash attention)
            const int64_t n_stride_f16 = data_f16 ? lctx.inp_KQ_mask->ne[0] : n_tokens;
            for (int h = 0; h < 1; ++h) {
                for (int j = 0; j < n_tokens; ++j) {
                    const llama_seq_id seq_id = batch.seq_id[j][0];

                    for (int i = 0; i < n_tokens; ++i) {
                        float f = -INFINITY;
                        for (int s = 0; s < batch.n_seq_id[i]; ++s) {
                            if (batch.seq_id[i][s] == seq_id) {
                                if (hparams.use_alibi) {
                                    f = -std::abs(batch.pos[i] - batch.pos[j]);
                                } else {
                                    f = 0.0f;
                                }
                                break;
                            }
                        }

                        if (data) {
                            data[h*(n_tokens*n_tokens) + j*n_stride + i] = f;
                        }
                        if (data_f16) {
                            data_f16[j*n_stride_f16 + i] = ggml_fp32_to_fp16(f);
                        }

                        if (data_swa || data_swa_f16) {
                            if (hparams.n_attn_chunk) {
                                llama_pos pos_chunk_start = (batch.pos[i] / hparams.n_attn_chunk) * hparams.n_attn_chunk;
                                if (lctx.kv_self.cells[i].pos < pos_chunk_start || batch.pos[i] < pos_chunk_start) {
                                    f = -INFINITY;
                                }
                            } else {
                                if (batch.pos[i] - kv_self.cells[i].pos >= (int32_t)hparams.n_swa) {
                                    f = -INFINITY;
                                }
                            }
                            if (data_swa) {
                                data_swa[h*(n_tokens*n_tokens) + j*n_tokens + i] = f;
                            }
                            if (data_swa_f16) {
                                data_swa_f16[h*(n_tokens*n_tokens) + j*n_tokens + i] = ggml_fp32_to_fp16(f);
                            }
                        }
                    }

                    if (data) {
                        for (int i = n_tokens; i < n_stride; ++i) {
                            data[h*(n_tokens*n_tokens) + j*n_stride + i] = -INFINITY;
                        }
                    }
                    if (data_f16) {
                        auto h_inf = ggml_fp32_to_fp16(-INFINITY);
                        for (int i = n_tokens; i < n_stride_f16; ++i) {
                            data_f16[j*n_stride_f16 + i] = h_inf;
                        }
                    }
                }
            }
            if (data_f16) {
                // the rows after n_tokens: some backends (Metal) read them
                std::fill(data_f16 + n_tokens*n_stride_f16, data_f16 + ggml_nelements(lctx.inp_KQ_mask), ggml_fp32_to_fp16(-INFINITY));
            }

            } // end else (non-flash or non-causal-model path)
#if IK_PRINT_TIMING == 2
            auto tim2 = ggml_time_us();
            printf("set_inputs(mask2): %d us\n", int(tim2-tim1));
#endif
        }
    }

    if (cparams.embeddings && cparams.pooling_type == LLAMA_POOLING_TYPE_MEAN) {
        const int64_t n_tokens = batch.n_tokens;

        GGML_ASSERT(lctx.inp_mean);
        GGML_ASSERT(ggml_backend_buffer_is_host(lctx.inp_mean->buffer));

        float * data = (float *) lctx.inp_mean->data;
        const int64_t n_rows = lctx.inp_mean->ne[1];
        memset(lctx.inp_mean->data, 0, ggml_nbytes(lctx.inp_mean));

        const auto rows = llama_pooled_rows(batch);
        GGML_ASSERT((int64_t) rows.size() <= n_rows);

        std::vector<uint64_t> sum(n_tokens, 0);
        for (int i = 0; i < n_tokens; ++i) {
            sum[rows.at(batch.seq_id[i][0])] += 1;
        }

        std::vector<float> div(n_tokens, 0.0f);
        for (int i = 0; i < n_tokens; ++i) {
            const uint64_t s = sum[i];
            if (s > 0) {
                div[i] = 1.0f/float(s);
            }
        }

        for (int i = 0; i < n_tokens; ++i) {
            const int row = rows.at(batch.seq_id[i][0]);
            data[row*n_tokens + i] = div[row];
        }
    }

    if (cparams.embeddings && cparams.pooling_type == LLAMA_POOLING_TYPE_CLS) {
        const int64_t n_tokens = batch.n_tokens;

        GGML_ASSERT(lctx.inp_cls);
        GGML_ASSERT(ggml_backend_buffer_is_host(lctx.inp_cls->buffer));

        uint32_t * data = (uint32_t *) lctx.inp_cls->data;
        memset(lctx.inp_cls->data, 0, n_tokens * ggml_element_size(lctx.inp_cls));
        const auto rows = llama_pooled_rows(batch);

        for (int i = 0; i < n_tokens; ++i) {
            const llama_pos pos = batch.pos[i];

            if (pos == 0) {
                data[rows.at(batch.seq_id[i][0])] = i;
            }
        }
    }

    if (cparams.embeddings && cparams.pooling_type == LLAMA_POOLING_TYPE_LAST) {
        const int64_t n_tokens = batch.n_tokens;

        GGML_ASSERT(lctx.inp_cls);
        GGML_ASSERT(ggml_backend_buffer_is_host(lctx.inp_cls->buffer));

        uint32_t * data = (uint32_t *) lctx.inp_cls->data;
        memset(lctx.inp_cls->data, 0, n_tokens * ggml_element_size(lctx.inp_cls));
        const auto rows = llama_pooled_rows(batch);

        std::vector<int> last_pos(n_tokens, -1);
        std::vector<int> last_row(n_tokens, -1);

        for (int i = 0; i < n_tokens; ++i) {
            const int       row = rows.at(batch.seq_id[i][0]);
            const llama_pos pos = batch.pos[i];

            if (pos >= last_pos[row]) {
                last_pos[row] = pos;
                last_row[row] = i;
            }
        }

        for (int i = 0; i < n_tokens; ++i) {
            if (last_row[i] >= 0) {
                data[i] = last_row[i];
            }
        }
    }

    if (kv_self.recurrent) {
        const int64_t n_kv = kv_self.n;

        if (lctx.inp_s_mask) {
            GGML_ASSERT(ggml_backend_buffer_is_host(lctx.inp_s_mask->buffer));
            float * data = (float *) lctx.inp_s_mask->data;

            // states which are not affected by the current batch are left untouched
            for (int i = 0; i < n_kv; ++i) {
                llama_seq_id    seq_id       = i + lctx.kv_self.head;
                llama_kv_cell & kv_cell      = lctx.kv_self.cells[seq_id];
                bool            has_self_seq = kv_cell.has_seq_id(seq_id);

                data[i] = (float) has_self_seq;

                // ensure current sequences will be kept
                if (!has_self_seq && kv_cell.pos >= 0) {
                    kv_cell.seq_id.insert(seq_id);
                }
            }
        }
        // For Mamba (and other recurrent architectures),
        // update the correct state(s)/sequence(s) for each token of the batch.
        // Like with the KQ_mask, if a token in the batch has multiple sequences,
        // they are assumed to be equivalent (not here, but in ggml_ssm_scan and ggml_ssm_conv).
        if (lctx.inp_s_seq) {
            const int64_t n_tokens = batch.n_tokens;

            GGML_ASSERT(ggml_backend_buffer_is_host(lctx.inp_s_seq->buffer));
            int32_t * data = (int32_t *) lctx.inp_s_seq->data;

            for (int j = 0; j < n_tokens; ++j) {
                const int32_t n_seq = batch.n_seq_id[j];
                GGML_ASSERT(0 < n_seq); // a token should be part of at least 1 sequence

                for (int i = 0; i < n_kv; ++i) {
                    if (i < n_seq) {
                        // for this type of model, the head is the minimum seq_id of the batch
                        data[j*n_kv + i] = batch.seq_id[j][i] - kv_self.head;
                    } else {
                        data[j*n_kv + i] = -1;
                    }
                }
            }
        }
    }

    if (lctx.inp_s_seq_qnext) {
        const int64_t n_tokens = batch.n_tokens;

        GGML_ASSERT(ggml_backend_buffer_is_host(lctx.inp_s_seq_qnext->buffer));
        int32_t * data = (int32_t *) lctx.inp_s_seq_qnext->data;

        if (lctx.inp_s_seq_qnext->ne[0] > 1) {
            float * mask = (float *) lctx.inp_s_mask->data;
            for (int j = 0; j < n_tokens; ++j) {
                data[j] = batch.seq_id[j][0];
                mask[j] = batch.pos && batch.pos[j] == 0 ? 0.0f : 1.0f;
            }
        } else {
            for (int64_t j = 0; j < n_tokens; ++j) {
                // qwen3next and openPangu use a single local recurrent state slot.
                data[j] = 0;
            }
        }
    }

    if (lctx.inp_ssm_ids) {
        // Mamba-2 / Nemotron-H: ids[i] is the source state slot of output sequence i.
        // The recurrent state cache has exactly one slot (single-sequence path).
        GGML_ASSERT(ggml_backend_buffer_is_host(lctx.inp_ssm_ids->buffer));
        int32_t * data = (int32_t *) lctx.inp_ssm_ids->data;
        const int64_t n_seqs = lctx.inp_ssm_ids->ne[0];

        for (int64_t s = 0; s < n_seqs; ++s) {
            data[s] = (int32_t) s;
        }
    }

    if (lctx.inp_ple_rows) {
        const auto & hp = lctx.model.hparams;

        const int32_t     n_tokens = batch.n_tokens;
        const int32_t     n_gram   = hp.ple_ngram_size;
        const int32_t     n_heads  = hp.ple_n_heads;
        const int32_t     per_gram = hp.ple_heads_per_ngram;
        const llama_token eos      = hp.ple_eos_token_id;

        GGML_ASSERT(ggml_backend_buffer_is_host(lctx.inp_ple_rows->buffer));
        int32_t * data = (int32_t *) lctx.inp_ple_rows->data;

        // an embedding ubatch has no token ids, and this feeds get_rows into a 320 M row table,
        // so every position still needs a defined row. The reference hashes the image placeholder
        // here; without that key EOS just makes the span a segment boundary
        const llama_token img_tok = hp.ple_image_token_id != 0
            ? (llama_token) hp.ple_image_token_id
            : eos;
        auto tok_of = [&](int32_t k) -> llama_token {
            return batch.token ? batch.token[k] : img_tok;
        };

        for (int32_t i = 0; i < n_tokens; ++i) {
            const llama_pos    pos = batch.pos[i];
            const llama_seq_id seq = batch.seq_id[i][0];

            auto & hist = lctx.ple_hist[seq];

            // predecessor s (1-based) of this token: from the ubatch when it is there, from the
            // sequence's own history when it is not, EOS past a segment boundary
            auto prev = [&](int32_t s) -> llama_token {
                const int32_t j = i - s;
                if (j >= 0 && batch.seq_id[j][0] == seq && batch.pos[j] == pos - s) {
                    return tok_of(j);
                }
                const llama_pos p = pos - s;
                if (p >= 0 && p < (llama_pos) hist.size()) {
                    return hist[p];
                }
                return eos;
            };

            std::vector<llama_token> ctx_toks(n_gram);
            ctx_toks[0] = tok_of(i);
            bool cut = false;
            for (int32_t s = 1; s < n_gram; ++s) {
                ctx_toks[s] = cut ? eos : prev(s);
                if (ctx_toks[s] == eos) {
                    cut = true;
                }
            }

            for (int32_t n = 2; n <= n_gram; ++n) {
                uint64_t mixed = (uint64_t) ctx_toks[0] * hp.ple_layer_multipliers[0];
                for (int32_t j = 1; j < n; ++j) {
                    mixed ^= (uint64_t) ctx_toks[j] * hp.ple_layer_multipliers[j];
                }
                const int32_t base = (n - 2) * per_gram;
                for (int32_t g = 0; g < per_gram; ++g) {
                    const int32_t h_i = base + g;
                    data[i * n_heads + h_i] =
                        (int32_t) (mixed % hp.ple_head_vocab_sizes[h_i] + hp.ple_head_offsets[h_i]);
                }
            }

            if ((llama_pos) hist.size() <= pos) {
                hist.resize(pos + 1, eos);
            }
            hist[pos] = tok_of(i);
        }

        llama_prefetch_rows(lctx.model.mappings, lctx.model.tok_embd_per_layer, data, n_tokens * n_heads);
    }

    if (lctx.inp_pos_bucket) {
        const int64_t n_tokens = batch.n_tokens;

        GGML_ASSERT(ggml_backend_buffer_is_host(lctx.inp_pos_bucket->buffer));

        int32_t * data = (int32_t *) lctx.inp_pos_bucket->data;

        if (!lctx.is_encoding) {
            const int64_t n_kv = kv_self.n;
            for (int h = 0; h < 1; ++h) {
                for (int j = 0; j < n_tokens; ++j) {
                    for (int i = 0; i < n_kv; ++i) {
                        data[h*(n_kv*n_tokens) + j*n_kv + i] = llama_relative_position_bucket(lctx.kv_self.cells[i].pos, batch.pos[j], hparams.n_rel_attn_bkts, lctx.is_encoding);
                    }
                }
            }
        } else {
            for (int h = 0; h < 1; ++h) {
                for (int j = 0; j < n_tokens; ++j) {
                    for (int i = 0; i < n_tokens; ++i) {
                        data[h*(n_tokens*n_tokens) + j*n_tokens + i] = llama_relative_position_bucket(batch.pos[i], batch.pos[j], hparams.n_rel_attn_bkts, lctx.is_encoding);
                    }
                }
            }
        }
    }

    if (!lctx.is_encoding && lctx.inp_embd_enc) {
        assert(lctx.inp_embd_enc->type == GGML_TYPE_F32);
        assert((size_t) ggml_nelements(lctx.inp_embd_enc) == lctx.embd_enc.size());

        ggml_backend_tensor_set(lctx.inp_embd_enc, lctx.embd_enc.data(), 0, ggml_nbytes(lctx.inp_embd_enc));
    }

    if (!lctx.is_encoding && lctx.inp_KQ_mask_cross) {
        const int64_t n_output_enc = lctx.embd_enc.size() / hparams.n_embd;
        const int64_t n_tokens = batch.n_tokens;

        GGML_ASSERT(ggml_backend_buffer_is_host(lctx.inp_KQ_mask_cross->buffer));

        float * data = (float *) lctx.inp_KQ_mask_cross->data;

        for (int h = 0; h < 1; ++h) {
            for (int j = 0; j < n_tokens; ++j) {
                for (int i = 0; i < n_output_enc; ++i) {
                    float f = -INFINITY;
                    for (int s = 0; s < batch.n_seq_id[j]; ++s) {
                        const llama_seq_id seq_id = batch.seq_id[j][s];
                        if (lctx.seq_ids_enc[i].find(seq_id) != lctx.seq_ids_enc[i].end()) {
                            f = 0.0f;
                        }
                    }
                    data[h*(n_output_enc*n_tokens) + j*n_output_enc + i] = f;
                }
            }

            for (int i = n_tokens; i < GGML_PAD(n_tokens, GGML_KQ_MASK_PAD); ++i) {
                for (int j = 0; j < n_output_enc; ++j) {
                    data[h*(n_output_enc*n_tokens) + i*n_output_enc + j] = -INFINITY;
                }
            }
        }
    }
}

// Make sure enough space is available for outputs.
// Returns max number of outputs for which space was reserved.
static uint32_t llama_output_embd_width(const llama_context & lctx) {
    return llama_mtp_state_n_embd(&lctx);
}

static bool llama_context_has_mtp_outputs(const llama_context & lctx) {
    return lctx.cparams.mtp && (
        lctx.model.hparams.nextn_predict_layers > 0 ||
        llama_model_mtp_package(&lctx.model) == LLAMA_MTP_PACKAGE_TARGET_ONLY ||
        lctx.model.arch == LLM_ARCH_GEMMA4 ||
        lctx.model.arch == LLM_ARCH_GEMMA4_MTP ||
        lctx.model.arch == LLM_ARCH_GEMMA4_ASSISTANT ||
        llm_arch_is_dsv4(lctx.model.arch));
}

static size_t llama_output_reserve(
        llama_context & lctx,
               size_t   n_outputs,
               size_t   n_outputs_logits,
               size_t   n_outputs_embd) {
    const auto & cparams = lctx.cparams;
    const auto & hparams = lctx.model.hparams;

    const size_t n_outputs_max        = std::max(n_outputs,        (size_t) cparams.n_seq_max);
    const size_t n_outputs_logits_max = std::max(n_outputs_logits, (size_t) cparams.n_seq_max);
    const size_t n_outputs_embd_max   = std::max(n_outputs_embd,   (size_t) cparams.n_seq_max);

    const auto n_batch = cparams.n_batch;
    const auto n_vocab = hparams.n_vocab;
    const auto n_embd  = llama_output_embd_width(lctx);

    // TODO: use a per-batch flag for logits presence instead
    const bool has_mtp = llama_context_has_mtp_outputs(lctx);
    const bool has_logits = !cparams.embeddings || has_mtp;
    const bool has_embd   = lctx.is_encoding || (cparams.embeddings && (cparams.pooling_type == LLAMA_POOLING_TYPE_NONE)) || has_mtp;

    const size_t logits_size = has_logits ? n_vocab*n_outputs_logits_max : 0;
    const size_t embd_size   = has_embd   ?  n_embd*n_outputs_embd_max   : 0;

    if (lctx.output_ids.empty()) {
        // init, never resized afterwards
        lctx.output_ids.resize(n_batch);
    }

    const size_t prev_size = lctx.buf_output ? ggml_backend_buffer_get_size(lctx.buf_output) : 0;
    const size_t new_size  = (logits_size + embd_size) * sizeof(float);

    // alloc only when more than the current capacity is required
    // TODO: also consider shrinking the buffer
    if (!lctx.buf_output || prev_size < new_size) {
        if (lctx.buf_output) {
#ifndef NDEBUG
            // This doesn't happen often, but may be annoying in some cases (like the HellaSwag benchmark)
            LLAMA_LOG_INFO("%s: reallocating output buffer from size %.02f MiB to %.02f MiB\n", __func__, prev_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
#endif
            ggml_backend_buffer_free(lctx.buf_output);
            lctx.buf_output = nullptr;
            lctx.logits = nullptr;
            lctx.embd = nullptr;
        }

        lctx.buf_output = ggml_backend_buft_alloc_buffer(llama_default_buffer_type_cpu(true), new_size);
        if (lctx.buf_output == nullptr) {
            LLAMA_LOG_ERROR("%s: failed to allocate output buffer of size %.2f MiB\n", __func__, new_size / (1024.0 * 1024.0));
            return 0;
        }
    }

    float * output_base = (float *) ggml_backend_buffer_get_base(lctx.buf_output);

    lctx.logits = has_logits ? output_base               : nullptr;
    lctx.embd   = has_embd   ? output_base + logits_size : nullptr;

    lctx.output_size = n_outputs_max;
    lctx.logits_size = logits_size;
    lctx.embd_size   = embd_size;

    // set all ids as invalid (negative)
    std::fill(lctx.output_ids.begin(), lctx.output_ids.end(), -1);

    if (false) {
        // What is the purpose of clearing the output buffer?
        // When we are getting embeddings for models with large vocabularies this
        // costs a non-negligible amount of time.
        // The output buffer will get populated with meaningful results in llama_decode
        // If it doesn't, the solution is not to just blindly zero the buffer
        // but to fix the bug that causes meaningless results.
        if (has_mtp) {
            // MTP uses a large output footprint, clear only the active region.
            const size_t clear_size = (logits_size + embd_size) * sizeof(float);
            if (clear_size > 0 && output_base) {
                memset(output_base, 0, clear_size);
            }
        } else {
            ggml_backend_buffer_clear(lctx.buf_output, 0);
        }
    }

    lctx.n_outputs = 0;

    return n_outputs_max;
}

static size_t llama_output_reserve(llama_context & lctx, size_t n_outputs) {
    return llama_output_reserve(lctx, n_outputs, n_outputs, n_outputs);
}

static void llama_graph_compute(
        llama_context & lctx,
          ggml_cgraph * gf,
                  int   n_threads,
                 bool   single_token_decode = false) {
#ifdef GGML_USE_METAL
    if (ggml_backend_is_metal(lctx.backend_metal)) {
        ggml_backend_metal_set_n_cb(lctx.backend_metal, n_threads);
    }
#endif

    if (lctx.backend_cpu != nullptr) {
        ggml_backend_cpu_set_n_threads(lctx.backend_cpu, n_threads);
        ggml_backend_cpu_set_abort_callback(lctx.backend_cpu, lctx.abort_callback, lctx.abort_callback_data);
        ggml_backend_cpu_set_moe_expert_prefetch(lctx.backend_cpu, lctx.cparams.prefetch_experts);
    }

    const bool periodic_tg_eligible = single_token_decode && !lctx.cparams.warmup && lctx.moe_cache;
    if (lctx.moe_cache) lctx.moe_cache->begin_compute(periodic_tg_eligible);
    const ggml_status status = ggml_backend_sched_graph_compute_async(lctx.sched, gf);
    lctx.periodic_tg_completion.arm(periodic_tg_eligible, status == GGML_STATUS_SUCCESS);

    // fprintf(stderr, "splits: %d\n", ggml_backend_sched_get_n_splits(lctx.sched));
}

static void llama_graph_compute_sched(
        llama_context & lctx,
        ggml_backend_sched_t sched,
          ggml_cgraph * gf,
                  int   n_threads) {
#ifdef GGML_USE_METAL
    if (ggml_backend_is_metal(lctx.backend_metal)) {
        ggml_backend_metal_set_n_cb(lctx.backend_metal, n_threads);
    }
#endif

    if (lctx.backend_cpu != nullptr) {
        ggml_backend_cpu_set_n_threads(lctx.backend_cpu, n_threads);
        ggml_backend_cpu_set_abort_callback(lctx.backend_cpu, lctx.abort_callback, lctx.abort_callback_data);
        ggml_backend_cpu_set_moe_expert_prefetch(lctx.backend_cpu, lctx.cparams.prefetch_experts);
    }

    if (lctx.moe_cache && sched == lctx.sched) lctx.moe_cache->begin_compute(false);
    ggml_backend_sched_graph_compute_async(sched, gf);
}

static bool prepare_mtp_graph_inputs(
        struct llama_context & lctx,
        uint32_t cur_token,
        uint32_t n_tokens,
        uint32_t n_tokens_all) {
    ggml_tensor * dst = lctx.inp_mtp_states;
    const size_t expected_floats = ggml_nbytes(dst) / sizeof(float);
    const size_t total_floats = lctx.draft_input_hidden_state_n_floats;
    const float * src = lctx.draft_input_hidden_state;

    if (!src) {
        LLAMA_LOG_ERROR("%s: Source hidden state is null\n", __func__);
        return false;
    }

    if (total_floats != expected_floats) {
        if (n_tokens_all == 0 || total_floats % n_tokens_all != 0) {
            LLAMA_LOG_ERROR("%s: Source hidden state size mismatch (have %zu floats, need %zu)\n",
                    __func__, total_floats, expected_floats);
            return false;
        }

        const size_t row_width = total_floats / n_tokens_all;
        const size_t slice_floats = row_width * n_tokens;
        const size_t slice_offset = (size_t) cur_token * row_width;

        if (slice_floats != expected_floats ||
                slice_offset > total_floats ||
                total_floats - slice_offset < expected_floats) {
            LLAMA_LOG_ERROR("%s: Source hidden state size mismatch (have %zu floats, need %zu)\n",
                    __func__, total_floats, expected_floats);
            return false;
        }

        src += slice_offset;
    }

    if (src == nullptr) {
        LLAMA_LOG_ERROR("%s: Source hidden state size mismatch (have %zu floats, need %zu)\n",
                __func__, total_floats, expected_floats);
        return false;
    }

    ggml_backend_tensor_set(dst, src, 0, ggml_nbytes(dst));
    return true;
}

// GLM5NEXT pooled-key cache: find the k-pools that have to be pooled again for this ubatch.
// kv_self.kp_l row b holds the pooled indexer key of the cells at positions [b*kpool, (b+1)*kpool).
// It is valid until the ubatch writes one of these cells or the pool is made of other cells
// (sequence edits, a shift, defrag), which kv_self.kp_cells shows; qsa_pooled_stale (restored
// state, defrag) drops all rows. Runs after find_slot and before can_reuse_graph().
static void llama_glm5next_kpool_plan(llama_context & lctx, const llama_batch & u_batch) {
    auto & kv = lctx.kv_self;
    lctx.kpool_n_win = 0;
    lctx.kpool_touched.clear();
    if (lctx.model.arch != LLM_ARCH_GLM5NEXT || kv.kp_l.empty()) {
        return;
    }
    const int64_t r      = lctx.model.hparams.indexer_block_size;
    const int64_t n_kv   = kv.n;
    const int64_t n_pool = n_kv / r;
    if (n_pool <= 0) {
        return;
    }

    if (lctx.qsa_pooled_stale) {
        llama_glm5next_kpool_forget_all(kv);
        lctx.qsa_pooled_stale = false;
    }
    // the graph overwrites the indexer rows of the cells [head, head + n_tokens)
    for (int64_t c = kv.head; c < (int64_t) kv.head + u_batch.n_tokens && c < (int64_t) kv.kp_row_of.size(); ++c) {
        if (kv.kp_row_of[c] >= 0) {
            llama_glm5next_kpool_forget(kv, r, kv.kp_row_of[c]);
        }
    }

    // the member cells of every pool, as llama_set_inputs() maps them for the graph
    auto & cells = lctx.kpool_scratch;
    cells.assign((size_t) (r * n_pool), -1);
    std::vector<int32_t> filled(n_pool, 0);
    for (int64_t i = 0; i < n_kv; ++i) {
        const llama_pos pos = kv.cells[i].pos;
        if (pos < 0) {
            continue;
        }
        const int64_t b = pos / r;
        if (b >= n_pool) {
            continue;
        }
        cells[b * r + pos % r] = (int32_t) i;
        filled[b]++;
    }

    // only a pool of exactly r cells is ranked. It keeps its row when the row was pooled from these
    // very cells; r cells that leave a position empty hold a duplicate, such a pool is pooled every time
    lctx.kpool_clean.assign(n_pool, 0);
    for (int64_t b = 0; b < n_pool; ++b) {
        if (filled[b] != (int32_t) r) {
            continue;
        }
        const int32_t * cur = cells.data() + b * r;
        const bool clean = std::find(cur, cur + r, -1) == cur + r;
        lctx.kpool_clean[b] = clean;
        if (!clean || !std::equal(cur, cur + r, kv.kp_cells.data() + b * r)) {
            lctx.kpool_touched.push_back((int32_t) b);
        }
    }

    // one sequence decoded in order touches (n_tokens + r - 1)/r + 1 pools at most, so graphs of equal
    // n_tokens keep one shape and can be reused. Anything beyond that takes the full window
    const int64_t n_std = std::min<int64_t>(n_pool, (u_batch.n_tokens + r - 1)/r + 1);
    lctx.kpool_n_win = (int32_t) ((int64_t) lctx.kpool_touched.size() <= n_std ? n_std : n_pool);
}

// decode a batch of tokens by evaluating the transformer
//
//   - lctx:      llama context
//   - batch:     batch to evaluate
//
// return 0 on success
// return positive int on warning
// return negative int on error
//
static int32_t llama_reserve_scheduler(llama_context & lctx);

static int llama_decode_internal(
         llama_context & lctx,
           llama_batch   batch_all) { // TODO: rename back to batch

    lctx.is_encoding = false;
    const uint32_t n_tokens_all = batch_all.n_tokens;

    if (n_tokens_all == 0) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0", __func__);
        return -1;
    }
#if IK_PRINT_TIMING > 2
    printf("===== %s: %ld\n", __func__, ggml_time_us());
#endif

    const auto & model   = lctx.model;
    const auto & hparams = model.hparams;
    const auto & cparams = lctx.cparams;

    llama_begin_dflash_capture_batch(&lctx, (int32_t) n_tokens_all, true);

    GGML_ASSERT((!batch_all.token && batch_all.embd) || (batch_all.token && !batch_all.embd)); // NOLINT

    GGML_ASSERT(n_tokens_all <= cparams.n_batch);

    GGML_ASSERT((cparams.causal_attn || cparams.n_ubatch >= n_tokens_all) && "non-causal attention requires n_ubatch >= n_tokens");

    if (lctx.t_compute_start_us == 0) {
        lctx.t_compute_start_us = ggml_time_us();
    }
    lctx.n_queued_tokens += n_tokens_all;

    auto & kv_self = lctx.kv_self;

    const int64_t n_embd  = hparams.n_embd;
    const int64_t n_vocab = hparams.n_vocab;

    uint32_t n_outputs = 0;
    uint32_t n_outputs_prev = 0;
    uint32_t n_outputs_embd = 0;
    uint32_t n_outputs_prev_embd = 0;

    uint32_t n_ubatch = cparams.n_ubatch;

    // TODO: simplify or deprecate
    std::vector<llama_pos> pos;
    std::vector<int32_t>                   n_seq_id;
    std::vector<llama_seq_id *>            seq_id_arr;
    std::vector<std::vector<llama_seq_id>> seq_id;

    // this indicates we are doing pooled embedding, so we ignore batch.logits and output all tokens
    const bool embd_pooled = cparams.embeddings && cparams.pooling_type != LLAMA_POOLING_TYPE_NONE;
    const bool has_mtp = llama_context_has_mtp_outputs(lctx);
    const uint32_t n_embd_output = llama_output_embd_width(lctx);

    // count outputs
    if (batch_all.logits && !embd_pooled) {
        for (uint32_t i = 0; i < n_tokens_all; ++i) {
            n_outputs += batch_all.logits[i] != 0;
        }
    } else if (lctx.logits_all || embd_pooled) {
        n_outputs = n_tokens_all;
    } else {
        // keep last output only
        n_outputs = 1;
    }

    // reserve output buffer
    n_outputs_embd = has_mtp && cparams.mtp_op_type == MTP_OP_NONE ? n_tokens_all : n_outputs;
    const size_t required_outputs = std::max<size_t>(n_outputs, n_outputs_embd);
    const bool is_dflash_decode = llm_arch_is_dflash_family(lctx.model.arch);
    const size_t reserved_outputs = llama_output_reserve(lctx, required_outputs, n_outputs, n_outputs_embd);
    if (reserved_outputs < required_outputs) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %zu outputs\n", __func__, required_outputs);
        return -2;
    };

    // set output mappings
    if (batch_all.logits) {
        int32_t i_logits = 0;
        for (uint32_t i = 0; i < n_tokens_all; ++i) {
            if (batch_all.logits[i]) {
                lctx.output_ids[i] = i_logits++;
            } else {
                lctx.output_ids[i] = -1;
            }
        }
    } else if (n_outputs == 1 && n_tokens_all > 0) {
        for (uint32_t i = 0; i < n_tokens_all; ++i) {
            lctx.output_ids[i] = -1;
        }
        lctx.output_ids[n_tokens_all - 1] = 0;
    } else {
        for (uint32_t i = 0; i < std::max<uint32_t>(n_outputs, n_outputs_embd); ++i) {
            lctx.output_ids[i] = i;
        }
    }

    auto & ckpt = kv_self.ckpt;
    bool capture_conv = ckpt.conv_slot >= 0 && ckpt.saved;
    if (capture_conv) {
        capture_conv = ckpt.per_step_n_tokens == 0 && n_tokens_all > 1 && batch_all.n_tokens <= ckpt.per_step_max_allocated;
        ckpt.per_step_n_tokens = capture_conv ? batch_all.n_tokens : -1;
    }

    // Hybrid (delta-net) archs need each sequence's tokens contiguous within a ubatch,
    // otherwise the per-ubatch check below has to fall back to single-token chunking.
    // Callers such as batched-bench and the server interleave sequences token by token,
    // so regroup by seq_id here, before the batch is sliced into ubatches.
    // The buffers live until the end of decode: batch_all points into them.
    std::vector<llama_token>    rg_token;
    std::vector<llama_pos>      rg_pos;
    std::vector<int32_t>        rg_nseq;
    std::vector<llama_seq_id *> rg_seq;
    std::vector<int8_t>         rg_logits;
    std::vector<int32_t>        rg_out;
    std::vector<int32_t>        rg_perm;

    if (model.arch == LLM_ARCH_QWEN4EXP && n_tokens_all > 1 &&
            batch_all.token && batch_all.pos && batch_all.n_seq_id && batch_all.seq_id) {
        bool already_grouped = true;
        for (uint32_t i = 1; i < n_tokens_all; ++i) {
            if (batch_all.n_seq_id[i] <= 0 || batch_all.n_seq_id[i-1] <= 0 ||
                    !batch_all.seq_id[i] || !batch_all.seq_id[i-1] ||
                    batch_all.seq_id[i][0] < batch_all.seq_id[i-1][0]) {
                already_grouped = false;
                break;
            }
        }

        if (!already_grouped) {
            std::vector<int32_t> perm(n_tokens_all);
            for (uint32_t i = 0; i < n_tokens_all; ++i) {
                perm[i] = (int32_t) i;
            }
            std::stable_sort(perm.begin(), perm.end(), [&batch_all](int32_t a, int32_t b) {
                return batch_all.seq_id[a][0] < batch_all.seq_id[b][0];
            });

            // Token batches expose one position per token. The ubatch loop expands
            // it to M-RoPE planes; reading four planes here would overrun the caller's array.
            const size_t n_planes = 1;

            rg_token .resize(n_tokens_all);
            rg_pos   .resize(n_tokens_all * n_planes);
            rg_nseq  .resize(n_tokens_all);
            rg_seq   .resize(n_tokens_all);
            rg_logits.resize(n_tokens_all);
            rg_out   .resize(n_tokens_all);
            rg_perm  .assign(perm.begin(), perm.end());

            // Output rows are numbered in the order the tokens are processed, so
            // recompute the mapping here. It is flipped back to the caller's order
            // once the loop finishes, which keeps llama_get_logits_ith(i) addressing
            // the token the caller passed at index i.
            int32_t j = 0;
            for (uint32_t i = 0; i < n_tokens_all; ++i) {
                const int32_t s = perm[i];
                rg_token [i] = batch_all.token[s];
                rg_nseq  [i] = batch_all.n_seq_id[s];
                rg_seq   [i] = batch_all.seq_id[s];
                rg_logits[i] = batch_all.logits ? batch_all.logits[s] : n_outputs == n_tokens_all || s == (int32_t) n_tokens_all - 1;
                rg_out   [i] = rg_logits[i] ? j++ : -1;
                for (size_t p = 0; p < n_planes; ++p) {
                    rg_pos[p*n_tokens_all + i] = batch_all.pos[p*n_tokens_all + s];
                }
            }

            batch_all.token    = rg_token.data();
            batch_all.pos      = rg_pos.data();
            batch_all.n_seq_id = rg_nseq.data();
            batch_all.seq_id   = rg_seq.data();
            batch_all.logits   = rg_logits.data();
            for (uint32_t i = 0; i < n_tokens_all; ++i) {
                lctx.output_ids[i] = rg_out[i];
            }

            LLAMA_LOG_INFO("%s: regrouped %u tokens by seq_id for hybrid attention\n",
                    __func__, n_tokens_all);
        }
    }

    bool warned_hybrid_mixed_repeat = false;
    bool replayed = false;
    for (uint32_t cur_token = 0; cur_token < n_tokens_all; ) {
#if IK_PRINT_TIMING
        auto tim1 = ggml_time_us();
#endif
        uint32_t n_tokens = std::min(n_ubatch, n_tokens_all - cur_token);
        if (model.arch == LLM_ARCH_INKLING2_LOOP && n_tokens > 1) {
            const int first_count = batch_all.n_seq_id ? batch_all.n_seq_id[cur_token] : 1;
            uint32_t grouped = 1;
            while (grouped < n_tokens) {
                const uint32_t i = cur_token + grouped;
                const llama_pos pos_i = batch_all.pos ? batch_all.pos[i] : batch_all.all_pos_0 + (llama_pos) i * batch_all.all_pos_1;
                if (pos_i == 0 || (batch_all.seq_id && (batch_all.n_seq_id[i] != first_count ||
                            !std::equal(batch_all.seq_id[cur_token], batch_all.seq_id[cur_token] + first_count, batch_all.seq_id[i])))) {
                    break;
                }
                ++grouped;
            }
            n_tokens = grouped;
        } else if (llm_arch_is_hybrid(model.arch) &&
                n_tokens > 1 &&
                batch_all.n_seq_id != nullptr &&
                batch_all.seq_id != nullptr) {
            // The delta-net builder takes its fast path only when every token in
            // the chunk shares one sequence; a chunk mixing sequences is handled
            // token by token and asserts unless each token carries a unique seq id.
            // After regrouping, sequence runs are contiguous, so a window that
            // straddles two sequences is the normal case. Clamp the chunk to the
            // current run so the fast path still applies, instead of collapsing
            // the whole ubatch to one token per graph.
            bool can_check = true;
            for (uint32_t i = 0; i < n_tokens; ++i) {
                const uint32_t idx = cur_token + i;
                if (batch_all.n_seq_id[idx] <= 0 || batch_all.seq_id[idx] == nullptr) {
                    can_check = false;
                    break;
                }
            }

            if (can_check) {
                if (llm_arch_is_dsv4(model.arch)) {
                    // The DSV4 graph handles a single sequence run, or a chunk of
                    // contiguous runs of equal length, one sequence each, with
                    // ascending consecutive seq ids. Anything else is cut at the
                    // end of its first run so the next ubatch is checked again.
                    auto same_owner = [&](uint32_t a, uint32_t b) {
                        if (batch_all.n_seq_id[a] != batch_all.n_seq_id[b]) {
                            return false;
                        }
                        for (int32_t j = 0; j < batch_all.n_seq_id[a]; ++j) {
                            if (batch_all.seq_id[a][j] != batch_all.seq_id[b][j]) {
                                return false;
                            }
                        }
                        return true;
                    };

                    uint32_t run_len = 1;
                    while (run_len < n_tokens && same_owner(cur_token, cur_token + run_len)) {
                        ++run_len;
                    }

                    bool uniform_runs = true;
                    uint32_t common_len = 0;
                    llama_seq_id prev_seq = -1;
                    uint32_t n_runs = 0;
                    for (uint32_t p = 0; p < n_tokens; ) {
                        const uint32_t idx = cur_token + p;
                        if (batch_all.n_seq_id[idx] != 1 || batch_all.seq_id[idx] == nullptr) {
                            uniform_runs = false;
                            break;
                        }
                        const llama_seq_id seq = batch_all.seq_id[idx][0];
                        uint32_t len = 1;
                        while (p + len < n_tokens) {
                            const uint32_t next = cur_token + p + len;
                            if (batch_all.n_seq_id[next] != 1 || batch_all.seq_id[next] == nullptr ||
                                    batch_all.seq_id[next][0] != seq) {
                                break;
                            }
                            ++len;
                        }
                        if (n_runs == 0) {
                            common_len = len;
                        } else if (len != common_len || seq != prev_seq + 1) {
                            uniform_runs = false;
                            break;
                        }
                        prev_seq = seq;
                        ++n_runs;
                        p += len;
                    }

                    if (!uniform_runs && run_len < n_tokens) {
                        n_tokens = run_len;
                    }
                } else {
                    const llama_seq_id run_seq_id = batch_all.seq_id[cur_token][0];
                    uint32_t run_len = 1;
                    bool all_same   = true;
                    bool all_unique = true;
                    std::unordered_set<llama_seq_id> seen_ids;
                    seen_ids.reserve(n_tokens);
                    seen_ids.insert(run_seq_id);

                    while (run_len < n_tokens && batch_all.seq_id[cur_token + run_len][0] == run_seq_id) {
                        ++run_len;
                    }

                    // The builder accepts a chunk when every token shares one sequence,
                    // or when every token carries a distinct one. Token generation with
                    // several slots is the second shape: one token per sequence, ids all
                    // unique, so it must be left alone. Only a chunk with repeated ids
                    // that is not a single run needs cutting.
                    for (uint32_t i = 1; i < n_tokens; ++i) {
                        const llama_seq_id s = batch_all.seq_id[cur_token + i][0];
                        if (s != run_seq_id) {
                            all_same = false;
                        }
                        if (!seen_ids.insert(s).second) {
                            all_unique = false;
                        }
                    }

                    if (!all_same && !all_unique && run_len < n_tokens) {
                        n_tokens = model.arch == LLM_ARCH_QWEN4EXP ? run_len : 1;
                        if (n_tokens == 1) {
                            // alternating singleton sequences, nothing to group
                            if (!warned_hybrid_mixed_repeat) {
                                LLAMA_LOG_WARN("%s: hybrid model batch interleaves sequence ids; falling back to single-token chunking\n", __func__);
                                warned_hybrid_mixed_repeat = true;
                            }
                        }
                    }
                }
            }
        }


        // Repack the rope buffer for the ubatch depending on whether the model uses mrope.
        // * standard rope:  (flat array)                         [t; n]
        // * mrope (token):  (section-major array of rope fields) [t; n][t; n][t; n][0;     n]
        // * mrope (embd):   (section-major array of rope fields) [t; n][h; n][w; n][extra; n]
        const uint8_t rope_params_per_token = (hparams.rope_type == LLAMA_ROPE_TYPE_MROPE ||
            hparams.rope_type == LLAMA_ROPE_TYPE_IMROPE) ? 4 : 1;

        llama_pos * u_batch_pos;
        if (!batch_all.pos) {
            u_batch_pos = nullptr;
        } else if (rope_params_per_token == 1) {
            u_batch_pos = batch_all.pos + cur_token;
        } else {
            pos.resize((size_t) n_tokens * rope_params_per_token);
            u_batch_pos = pos.data();
            for (uint32_t i = 0; i < n_tokens; ++i) {
                if (batch_all.token) {
                    pos[               i] = batch_all.pos[cur_token + i]; // t
                    pos[    n_tokens + i] = batch_all.pos[cur_token + i]; // t
                    pos[2 * n_tokens + i] = batch_all.pos[cur_token + i]; // t
                    pos[3 * n_tokens + i] = 0;
                } else { //embd
                    pos[               i] = batch_all.pos[                   cur_token + i]; // t
                    pos[    n_tokens + i] = batch_all.pos[    n_tokens_all + cur_token + i]; // h
                    pos[2 * n_tokens + i] = batch_all.pos[2 * n_tokens_all + cur_token + i]; // w
                    pos[3 * n_tokens + i] = batch_all.pos[3 * n_tokens_all + cur_token + i]; // extra (this field is supplied but unused)
                }
            }
        }

        llama_batch u_batch = {
            /* .n_tokens   = */ (int32_t) n_tokens,
            /* .token      = */ batch_all.token     ? batch_all.token    + cur_token        : nullptr,
            /* .embd       = */ batch_all.embd      ? batch_all.embd     + cur_token*n_embd : nullptr,
            /* .pos        = */ u_batch_pos,
            /* .n_seq_id   = */ batch_all.n_seq_id  ? batch_all.n_seq_id + cur_token        : nullptr,
            /* .seq_id     = */ batch_all.seq_id    ? batch_all.seq_id   + cur_token        : nullptr,
            /* .logits     = */ batch_all.logits    ? batch_all.logits   + cur_token        : nullptr,
            /* .all_pos_0  = */ batch_all.all_pos_0 + (llama_pos) cur_token*batch_all.all_pos_1,
            /* .all_pos_1  = */ batch_all.all_pos_1,
            /* .all_seq_id = */ batch_all.all_seq_id,
        };

        // count the outputs in this u_batch
        {
            int32_t n_outputs_new = 0;

            if (u_batch.logits && !embd_pooled) {
                for (uint32_t i = 0; i < n_tokens; i++) {
                    n_outputs_new += u_batch.logits[i] != 0;
                }
            } else if (n_outputs == n_tokens_all) {
                n_outputs_new = n_tokens;
            } else {
                // keep last output only
                if (cur_token + n_tokens >= n_tokens_all) {
                    n_outputs_new = 1;
                }
            }

            // needs to happen before the graph is built
            lctx.n_outputs = n_outputs_new;
        }

        int n_threads = n_tokens <= 8 ? cparams.n_threads : cparams.n_threads_batch;
        GGML_ASSERT(n_threads > 0);

        // helpers for smoother batch API transition
        // after deprecating the llama_eval calls, these will be removed
        if (u_batch.pos == nullptr) {
            // MROPE/IMROPE models (e.g. Qwen3.5) read 4 position sections per token; the RoPE op indexes
            // pos[i], pos[i+n], pos[i+2n], pos[i+3n]. Sizing this legacy fallback to only n_tokens (as for
            // standard rope) made llama_set_inputs copy n_tokens*4 out of a n_tokens-sized vector -> an
            // out-of-bounds read (UB) that fed garbage into the extra rope sections -> wrong, run-to-run
            // non-deterministic RoPE. Build the 4 sections like the explicit-pos path above (text: t,t,t,0).
            const int rope_pt = (hparams.rope_type == LLAMA_ROPE_TYPE_MROPE ||
                                 hparams.rope_type == LLAMA_ROPE_TYPE_IMROPE) ? 4 : 1;
            pos.resize((size_t) n_tokens * rope_pt);
            for (uint32_t i = 0; i < n_tokens; i++) {
                const int32_t p = u_batch.all_pos_0 + i*u_batch.all_pos_1;
                pos[i] = p;
                if (rope_pt == 4) {
                    pos[    n_tokens + i] = p;
                    pos[2 * n_tokens + i] = p;
                    pos[3 * n_tokens + i] = 0;
                }
            }

            u_batch.pos = pos.data();
        }

        if (u_batch.seq_id == nullptr) {
            n_seq_id.resize(n_tokens);
            seq_id.resize(n_tokens);
            seq_id_arr.resize(n_tokens);
            for (uint32_t i = 0; i < n_tokens; i++) {
                n_seq_id[i] = 1;
                seq_id[i].resize(1);
                seq_id[i][0] = u_batch.all_seq_id;
                seq_id_arr[i] = seq_id[i].data();
            }

            u_batch.n_seq_id = n_seq_id.data();
            u_batch.seq_id = seq_id_arr.data();
        }

        // non-causal masks do not use the KV cache
        uint32_t kv_head_before = kv_self.head;
        uint32_t kv_used_before = kv_self.used;
        uint32_t kv_used_max_before = kv_self.used_max;
        uint32_t kv_n_before = kv_self.n;
        bool kv_cells_disordered_before = kv_self.cells_disordered;
        uint32_t kv_head_after_find = kv_self.head;
        // Recurrent caches (Mamba) store one cell per sequence, not one per token.
        // Save the touched sequence cells so rollback does not clear unrelated cells.
        std::vector<std::pair<llama_seq_id, llama_pos>> kv_recurrent_before;
        if (kv_self.recurrent && u_batch.n_seq_id && u_batch.seq_id) {
            std::unordered_set<llama_seq_id> seen;
            for (uint32_t i = 0; i < n_tokens; ++i) {
                for (int32_t j = 0; j < u_batch.n_seq_id[i]; ++j) {
                    const llama_seq_id sid = u_batch.seq_id[i][j];
                    if ((uint32_t) sid < kv_self.size && seen.insert(sid).second) {
                        kv_recurrent_before.emplace_back(sid, kv_self.cells[sid].pos);
                    }
                }
            }
        }
        auto rollback_kv = [&]() {
            if (kv_self.recurrent) {
                for (const auto & [sid, pos] : kv_recurrent_before) {
                    kv_self.cells[sid].pos = pos;
                }
            } else {
                for (uint32_t i = 0; i < n_tokens; ++i) {
                    auto & cell = kv_self.cells[kv_head_after_find + i];
                    cell.pos = -1;
                    cell.tok = -1;
                    cell.seq_id.clear();
                }
            }
            kv_self.head = kv_head_before;
            kv_self.used = kv_used_before;
            kv_self.used_max = kv_used_max_before;
            kv_self.cells_disordered = kv_cells_disordered_before;
            // Do not undo SWA compaction here: llama_kv_cache_compact_swa already moved
            // the window rows in the cache, so restoring head_swa/pos_base_swa alone
            // would leave the row map inconsistent with the data. The compacted state
            // is valid for a retry of the same batch position.
            kv_self.n = kv_n_before;
        };
        auto halve_ubatch = [&]() -> bool {
            if (!cparams.oom_recovery) {
                return false;
            }
            uint32_t min_ubatch = 1;
            if (!cparams.causal_attn) {
                min_ubatch = std::max<uint32_t>(min_ubatch, n_tokens_all);
            }
            if (llm_arch_is_dflash_family(model.arch)) {
                const uint32_t qcap = cparams.dflash_query_capacity > 0
                        ? cparams.dflash_query_capacity
                        : std::max<uint32_t>(1, model.hparams.dflash_block_size);
                min_ubatch = std::max<uint32_t>(min_ubatch, qcap);
            }
            if (lctx.cparams.n_ubatch <= min_ubatch) {
                return false;
            }
            const uint32_t old_ubatch = lctx.cparams.n_ubatch;
            lctx.cparams.n_ubatch = std::max<uint32_t>(min_ubatch, lctx.cparams.n_ubatch / 2);
            n_ubatch = lctx.cparams.n_ubatch;
            LLAMA_LOG_WARN("%s: halving n_ubatch %u -> %u\n", __func__, old_ubatch, n_ubatch);
            return true;
        };
        if (hparams.causal_attn) {
            int32_t ret = llama_kv_cache_update(&lctx);
            if (ret != 0) {
                return ret;
            }

            // if we have enough unused cells before the current head ->
            //   better to start searching from the beginning of the cache, hoping to fill it
            if (kv_self.head > kv_self.used + 2*n_tokens) {
                kv_self.head = 0;
            }

            if (!llama_kv_cache_find_slot(kv_self, u_batch)) {
                kv_self.head = kv_head_before;
                return cur_token == 0 ? 1 : -1;
            }
            kv_head_after_find = kv_self.head;

            if (!kv_self.recurrent) {
                // a heuristic, to avoid attending the full cache if it is not yet utilized
                // after enough generations, the benefit from this heuristic disappears
                // if we start defragmenting the cache, the benefit from this will be more important
                const uint32_t pad = llama_kv_cache::get_padding(cparams.flash_attn);
                auto max_cell = llama_kv_cache_used_max(kv_self);
                kv_self.n = std::min(kv_self.size, std::max(pad, GGML_PAD(max_cell + kv_self.qsa_spare, pad)));
            }

            // must run before can_reuse_graph()
            llama_kv_cache_compact_swa(lctx, u_batch.n_tokens, cur_token == 0 ? n_tokens_all : 0);
            if (llm_arch_is_dsv4(lctx.model.arch) && !llama_prepare_dsv4_graph_inputs(lctx, u_batch, false, false)) {
                rollback_kv();
                return GGML_STATUS_FAILED;
            }
            llama_glm5next_kpool_plan(lctx, u_batch);
            llama_qsa_multi_plan(lctx, u_batch);
        }

#if IK_PRINT_TIMING
        auto tim2 = ggml_time_us();
        printf("prelude(...): %d us\n", int(tim2-tim1));
#endif
#if IK_PRINT_TIMING
        tim1 = ggml_time_us();
#endif
        auto & prev = cparams.mtp_op_type == MTP_OP_NONE ? lctx.prev : lctx.prev_mtp;
        ggml_cgraph * gf = nullptr;
        const uint64_t seq_fingerprint = llama_ubatch_seq_fingerprint(u_batch, lctx.model.arch);
        ckpt.conv_offset = capture_conv ? (int) cur_token : -1;
        const uint64_t state_hash      = model_state_hash(lctx);
        if (!lctx.can_reuse_graph(u_batch, seq_fingerprint, state_hash)) {
            lctx.reset_scheduler();
            ggml_backend_sched_set_eval_callback(lctx.sched, lctx.cparams.cb_eval, lctx.cparams.cb_eval_user_data);
#if IK_PRINT_TIMING
            tim2 = ggml_time_us();
            printf("sched_reset(...): %d us\n", int(tim2-tim1));
#endif

#if IK_PRINT_TIMING
            tim1 = ggml_time_us();
#endif

            gf = llm_build_context::llama_build_graph(lctx, u_batch, false);
            ckpt.conv_offset = -1;
            if (gf == nullptr) {
                return GGML_STATUS_FAILED;
            }
#if IK_PRINT_TIMING
            tim2 = ggml_time_us();
            printf("build_graph(...): %d us\n", int(tim2-tim1));
#endif

#if IK_PRINT_TIMING
            tim1 = ggml_time_us();
#endif
            if (!ggml_backend_sched_alloc_graph(lctx.sched, gf)) {
                LLAMA_LOG_ERROR("%s: failed to allocate graph\n", __func__);
                rollback_kv();
                // Retry this ubatch with a smaller n_ubatch. Earlier ubatches of this
                // call are already committed, so the caller must not replay the batch.
                // The next iteration rebuilds the graph and lets the scheduler reserve
                // for that graph instead of a worst-case one.
                if (halve_ubatch()) {
                    n_ubatch = lctx.cparams.n_ubatch;
                    continue;
                }
                return -1;
            }
#if IK_PRINT_TIMING
            tim2 = ggml_time_us();
            printf("sched_alloc_graph(...): %d us\n", int(tim2-tim1));
#endif
            if (u_batch.embd == nullptr && lctx.cparams.graph_reuse) {
                auto & kv_self_used = (model.arch == LLM_ARCH_GEMMA4_MTP || model.arch == LLM_ARCH_GEMMA4_ASSISTANT) &&
                                      lctx.mtp_target_ctx != nullptr ? lctx.mtp_target_ctx->kv_self : lctx.kv_self;
                prev = std::make_unique<llama_context::Prev>(llama_context::Prev{
                        (int)u_batch.all_seq_id, (int)lctx.n_outputs, (int)kv_self_used.n,
                        (int)u_batch.n_tokens,
                        kv_self_used.save_per_step_ssm, kv_self_used.ckpt.per_step_max_allocated,
                        cparams.mtp_op_type, lctx.mtp_step_idx, lctx.mtp_n_heads,
                        lctx.swa_window_view.w_view,
                        lctx.swa_window_view.win_off,
                        seq_fingerprint, state_hash, gf});
                // a graph that re-pools every QSA block must not be reused by the next tokens
                if (lctx.qsa_pooled_stale) {
                    prev.reset();
                }
            }
        } else {
            //printf("Reusing graph with type = %d, n_kv = %d, n_tokens = %d\n", cparams.mtp_op_type, (int)prev->n_kv, (int)prev->n_tokens);
            gf = prev->graph;
            ckpt.conv_offset = -1;
        }

        if (cparams.mtp_op_type != MTP_OP_NONE) {
            if (!prepare_mtp_graph_inputs(lctx, cur_token, n_tokens, n_tokens_all)) {
                return GGML_STATUS_FAILED;
            }
        }

        if (is_dflash_decode && !llama_prepare_dflash_graph_inputs(lctx, n_tokens)) {
            return GGML_STATUS_FAILED;
        }

        if (llm_arch_is_dsv4(lctx.model.arch) && !llama_prepare_dsv4_graph_inputs(lctx, u_batch, true, false)) {
            return GGML_STATUS_FAILED;
        }

        // the output is always the last tensor in the graph
        struct ggml_tensor * res  = gf->nodes[gf->n_nodes - 1];
        struct ggml_tensor * embd = nullptr;

        // DFlash GPU argmax draft_argmax node
        if (lctx.dflash.draft_tokens_tensor != nullptr &&
            strcmp(res->name, "result_output") != 0) {
            for (int i = gf->n_nodes - 2; i >= 0; --i) {
                if (strcmp(gf->nodes[i]->name, "result_output") == 0) {
                    res = gf->nodes[i];
                    break;
                }
            }
        }

        const bool needs_all_target_hidden = has_mtp && cparams.mtp_op_type == MTP_OP_NONE;
        const bool needs_embd = (lctx.n_outputs > 0 && (cparams.embeddings || has_mtp)) ||
                needs_all_target_hidden;
        if (needs_embd) {
            if (has_mtp) {
                for (int i = gf->n_nodes - 1; i >= 0; --i) {
                    if (strcmp(gf->nodes[i]->name, "result_mtp_embd") == 0) {
                        embd = gf->nodes[i];
                        break;
                    }
                }
            }
            if (!embd) {
                for (int i = gf->n_nodes - 1; i >= 0; --i) {
                    if (strcmp(gf->nodes[i]->name, "result_embd_pooled") == 0) {
                        embd = gf->nodes[i];
                        break;
                    }
                    if (strcmp(gf->nodes[i]->name, "result_norm") == 0) {
                        embd = gf->nodes[i];
                        break;
                    }
                }
            }
        }

        if (lctx.n_outputs == 0) {
            // Logit and hidden-state outputs are independent, embd may still be populated.
            res = nullptr;
        } else {
            if (cparams.embeddings && lctx.model.hparams.nextn_predict_layers == 0 && !has_mtp) {
                res = nullptr; // do not extract logits for embedding case
            } else {
                if (!embd) { // do not extract embeddings when not needed
                    GGML_ASSERT(strcmp(res->name, "result_output") == 0 && "missing result_output tensor");
                }
            }
        }
        // LLAMA_LOG_INFO("graph build time: %.3f ms (%d nodes, %d leafs)\n", (ggml_time_us() - t_start_us)/1000.0, gf->n_nodes, gf->n_leafs);
#if IK_PRINT_TIMING == 1
        tim1 = ggml_time_us();
#endif
        replayed = replayed || lctx.dsv41_replay.active;
        if (lctx.dflash.capture && replayed) {
            llama_begin_dflash_capture_batch(&lctx, lctx.dsv41_replay.active
                    ? (int32_t) lctx.dsv41_replay.keep : (int32_t) n_tokens, false);
        }
        //fprintf(stderr, "%s: setting inputs\n", __func__);
        llama_set_inputs(lctx, u_batch);
#if IK_PRINT_TIMING == 1
        tim2 = ggml_time_us();
        printf("set_inputs(...): %d us\n", int(tim2-tim1));
#endif
#if IK_PRINT_TIMING
        tim1 = ggml_time_us();
#endif
        //fprintf(stderr, "%s: invoking llama_graph_compute\n", __func__);
        try {
            llama_graph_compute(lctx, gf, n_threads, n_tokens_all == 1);
        } catch (const std::exception & e) {
            LLAMA_LOG_ERROR("%s: graph compute failed: %s\n", __func__, e.what());
            // A failure in the middle of the graph may have already updated
            // in-place state (recurrent SSM/conv state, partially written KV rows),
            // so do not retry the ubatch. Roll back the cell bookkeeping and report
            // an error to the caller.
            rollback_kv();
            return -1;
        }

        if (llm_arch_is_dsv4(lctx.model.arch) &&
            llama_dsv4_per_step_capture_active(lctx, { LLAMA_CHECKPOINT_SPEC, 0, 0 }) &&
            !llama_dsv4_spec_ckpt_capture_rows(&lctx, { LLAMA_CHECKPOINT_SPEC, 0, 0 })) {
            // the checkpoint cannot be trusted: drop it, so later decodes do not keep capturing into it
            llama_spec_ckpt_discard(&lctx, { LLAMA_CHECKPOINT_SPEC, 0, 0 });
            return GGML_STATUS_FAILED;
        }

#if IK_PRINT_TIMING
        llama_synchronize(&lctx);
        tim2 = ggml_time_us();
        printf("graph_compute(...): %d us\n", int(tim2-tim1));
#endif

        bool reset_previous = false;
        // update the kv ring buffer
        {
            if (llama_model_has_recurrent(&lctx.model) && kv_self.head == 0) {
                reset_previous = true;
            }
            kv_self.head += n_tokens;
            if (kv_self.any_compacted()) {
                kv_self.head_swa += n_tokens;
                GGML_ASSERT(kv_self.head_swa <= kv_self.size_swa);
            }

            // Ensure kv cache head points to a valid index.
            if (kv_self.head >= kv_self.size) {
                // only the generic head wraps; the compacted rows still hold the live window
                kv_self.head = 0;
            }
        }

        // plot the computation graph in dot format (for debugging purposes)
        //if (n_past%100 == 0) {
        //    ggml_graph_dump_dot(gf, NULL, "llama.dot");
        //}

        lctx.dflash.draft_tokens.clear();
        lctx.dflash.draft_lattice.clear();
        lctx.dflash.draft_lattice_ids.clear();
        if (lctx.dflash.draft_tokens_tensor != nullptr) {
            ggml_backend_t backend_argmax = ggml_backend_sched_get_tensor_backend(
                lctx.sched, lctx.dflash.draft_tokens_tensor);
            if (backend_argmax != nullptr) {
                const int64_t n_tokens_argmax = lctx.dflash.draft_tokens_tensor->ne[0];
                lctx.dflash.draft_tokens.resize((size_t) n_tokens_argmax);
                ggml_backend_tensor_get_async(backend_argmax,
                    lctx.dflash.draft_tokens_tensor,
                    lctx.dflash.draft_tokens.data(), 0,
                    (size_t) n_tokens_argmax * sizeof(int32_t));
            }
        }

        if (lctx.model.arch == LLM_ARCH_DFLASH2 && lctx.dflash.draft_lattice_tensor != nullptr &&
                lctx.dflash.draft_lattice_ids_tensor != nullptr) {
            ggml_backend_t backend_lattice = ggml_backend_sched_get_tensor_backend(
                    lctx.sched, lctx.dflash.draft_lattice_tensor);
            ggml_backend_t backend_lattice_ids = ggml_backend_sched_get_tensor_backend(
                    lctx.sched, lctx.dflash.draft_lattice_ids_tensor);
            if (backend_lattice != nullptr && backend_lattice_ids != nullptr) {
                const size_t n_values = (size_t) lctx.dflash.draft_lattice_tensor->ne[0] *
                        (size_t) lctx.dflash.draft_lattice_tensor->ne[1];
                lctx.dflash.draft_lattice.resize(n_values);
                const int32_t top_k = lctx.dflash.draft_lattice_top_k;
                const int32_t width = top_k * top_k;
                const int32_t n_positions = (int32_t) lctx.dflash.draft_lattice_tensor->ne[1];
                const size_t n_ids = (size_t) top_k * (size_t) n_positions;
                lctx.dflash.draft_lattice_ids.resize(n_ids);
                ggml_backend_tensor_get_async(backend_lattice,
                        lctx.dflash.draft_lattice_tensor,
                        lctx.dflash.draft_lattice.data(), 0,
                        n_values * sizeof(float));
                ggml_backend_tensor_get_async(backend_lattice_ids,
                        lctx.dflash.draft_lattice_ids_tensor,
                        lctx.dflash.draft_lattice_ids.data(), 0,
                        n_ids * sizeof(int32_t));
                llama_synchronize(&lctx);
                std::vector<llama_token> selected;
                selected.reserve(std::max(0, n_positions - 1));
                int32_t previous = 0;
                for (int32_t pos = 1; pos < n_positions; ++pos) {
                    const float * row = lctx.dflash.draft_lattice.data() + (size_t) pos * width;
                    int32_t best = 0;
                    float best_score = -INFINITY;
                    for (int32_t current = 0; current < top_k; ++current) {
                        const float score = row[current + top_k * previous];
                        if (score > best_score) {
                            best_score = score;
                            best = current;
                        }
                    }
                    selected.push_back((llama_token) lctx.dflash.draft_lattice_ids[(size_t) pos * top_k + best]);
                    previous = best;
                }
                if (!selected.empty()) {
                    lctx.dflash.draft_tokens = std::move(selected);
                }
            }
        }

        // extract logits
        {
            const bool dflash_skip_logits = (llm_arch_is_dflash_family(lctx.model.arch)
                && !lctx.dflash.draft_tokens.empty()
                && !lctx.dflash.want_dspark_logits);
            if (dflash_skip_logits) {
                res = nullptr;
            }
        }
        if (res) {
#if IK_PRINT_TIMING
            tim1 = ggml_time_us();
#endif
            // Do not process logits if MTP is only updating the KV cache.
            if (cparams.mtp_op_type != MTP_OP_WARMUP) { // && cparams.mtp_op_type != MTP_OP_UPDATE_ACCEPTED) {
                ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(lctx.sched, res);
                GGML_ASSERT(backend_res != nullptr);
                GGML_ASSERT(lctx.logits != nullptr);

                float * logits_out = lctx.logits + n_outputs_prev*n_vocab;
                const int32_t n_outputs_new = lctx.n_outputs;

                if (n_outputs_new) {
                    GGML_ASSERT( n_outputs_prev + n_outputs_new <= n_outputs);
                    GGML_ASSERT((n_outputs_prev + n_outputs_new)*n_vocab <= (int64_t) lctx.logits_size);

                    if (res->ne[1] == n_tokens && n_outputs_new < n_tokens) {
                        int32_t i_out = 0;
                        if (u_batch.logits && !embd_pooled) {
                            for (uint32_t i = 0; i < n_tokens; i++) {
                                if (u_batch.logits[i]) {
                                    ggml_backend_tensor_get_async(backend_res, res, logits_out + i_out*n_vocab, i*n_vocab*sizeof(float), n_vocab*sizeof(float));
                                    i_out++;
                                }
                            }
                        } else if (cur_token + n_tokens >= n_tokens_all) {
                            ggml_backend_tensor_get_async(backend_res, res, logits_out, (n_tokens - 1)*n_vocab*sizeof(float), n_vocab*sizeof(float));
                        }
                    } else {
                        ggml_backend_tensor_get_async(backend_res, res, logits_out, 0, n_outputs_new*n_vocab*sizeof(float));
                    }
                }
            }
#if IK_PRINT_TIMING
            tim2 = ggml_time_us();
            printf("get_result(...): %d us\n", int(tim2-tim1));
#endif
        }

        // extract embeddings
        //if (embd && (cparams.mtp_op_type == MTP_OP_NONE || cparams.mtp_op_type == MTP_OP_DRAFT_GEN)) {
        if (embd && cparams.mtp_op_type != MTP_OP_WARMUP) {
#if IK_PRINT_TIMING
            tim1 = ggml_time_us();
#endif
            ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(lctx.sched, embd);
            GGML_ASSERT(backend_embd != nullptr);

            switch (cparams.pooling_type) {
                case LLAMA_POOLING_TYPE_NONE:
                    {
                        // extract token embeddings
                        GGML_ASSERT(lctx.embd != nullptr);
                        float * embd_out = lctx.embd + n_outputs_prev_embd*n_embd_output;
                        const int32_t n_outputs_new_embd = has_mtp ? embd->ne[1] : lctx.n_outputs;

                        if (n_outputs_new_embd) {
                            GGML_ASSERT( n_outputs_prev_embd + n_outputs_new_embd <= n_outputs_embd);
                            GGML_ASSERT((n_outputs_prev_embd + n_outputs_new_embd)*n_embd_output <= (int64_t) lctx.embd_size);
                            ggml_backend_tensor_get_async(backend_embd, embd, embd_out, 0, n_outputs_new_embd*n_embd_output*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_MEAN:
                case LLAMA_POOLING_TYPE_CLS:
                case LLAMA_POOLING_TYPE_LAST:
                    {
                        // extract sequence embeddings
                        auto & embd_seq_out = lctx.embd_seq;
                        embd_seq_out.clear();

                        for (const auto & [seq_id, row] : llama_pooled_rows(u_batch)) {
                            embd_seq_out[seq_id].resize(n_embd);
                            ggml_backend_tensor_get_async(backend_embd, embd, embd_seq_out[seq_id].data(), (n_embd*row)*sizeof(float), n_embd*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_UNSPECIFIED:
                    {
                        GGML_ABORT("unknown pooling type");
                    }
            }
#if IK_PRINT_TIMING
            tim2 = ggml_time_us();
            printf("get_embedding(...): %d us\n", int(tim2-tim1));
#endif
        }
        // persist the multi-head MTP carries (each head's output at the last committed row)
        // for the next warmup/update graph; must happen per ubatch so a multi-ubatch prompt
        // warmup chains its heads across ubatch boundaries. The copy is issued async on the
        // backend stream (ordered before any later graph can overwrite the source buffer)
        // and synchronized lazily when the host buffer is next consumed, so the update
        // decode does not stall on a device readback.
        if (cparams.mtp_op_type == MTP_OP_WARMUP || cparams.mtp_op_type == MTP_OP_UPDATE_ACCEPTED) {
            if (ggml_tensor * carry_out = ggml_graph_get_tensor(gf, "mtp_carry_out"); carry_out != nullptr) {
                const size_t n_floats = (size_t) ggml_nelements(carry_out);
                if (lctx.mtp_carry_pending) {
                    ggml_backend_sched_synchronize(lctx.sched);
                    lctx.mtp_carry_pending = false;
                }
                if (lctx.mtp_carry.size() < n_floats) {
                    lctx.mtp_carry.resize(n_floats, 0.0f);
                }
                ggml_backend_t backend_carry = ggml_backend_sched_get_tensor_backend(lctx.sched, carry_out);
                GGML_ASSERT(backend_carry != nullptr);
                ggml_backend_tensor_get_async(backend_carry, carry_out, lctx.mtp_carry.data(), 0, n_floats*sizeof(float));
                lctx.mtp_carry_pending = true;
            }
        }

        n_outputs_prev += lctx.n_outputs;
        n_outputs_prev_embd += (has_mtp && embd) ? embd->ne[1] : lctx.n_outputs;
        cur_token += n_tokens;
        if (reset_previous) {
            // The graph was built with a position-zero state reset. Reusing it at later
            // positions would reset the recurrent state again, so discard the active slot.
            prev.reset();
        }
        if (stop_internal_decode) {
            return -3;
        }
    }

    // set to total number of outputs in the batch, for use in llama_get_logits_ith
    lctx.n_outputs = n_outputs;
    lctx.n_outputs_embd = n_outputs_embd;

    // put the output rows back into the caller's token order after a regroup
    if (!rg_perm.empty()) {
        for (uint32_t i = 0; i < (uint32_t) rg_perm.size(); ++i) {
            lctx.output_ids[rg_perm[i]] = rg_out[i];
        }
    }

    // wait for the computation to finish (automatically done when obtaining the model output)
    //llama_synchronize(&lctx);

    // decide if we need to defrag the kv cache
    if (cparams.causal_attn && cparams.defrag_thold >= 0.0f) {
        const float fragmentation = kv_self.n >= 128 ? 1.0f - float(kv_self.used)/float(kv_self.n) : 0.0f;

        // queue defragmentation for next llama_kv_cache_update
        if (fragmentation > cparams.defrag_thold) {
            LLAMA_LOG_INFO("fragmentation: %.2f\n", fragmentation);

            llama_kv_cache_defrag(kv_self);
        }
    }

    // Reset state for the next token before backend sync, to allow the CPU activities in the reset to
    // overlap with device computation.
#if IK_PRINT_TIMING
    auto tim1 = ggml_time_us();
#endif
    // Keep scheduler alive in case someone doesn't run graph reuse so
    // speculative checkpoint restoration can be completed
    const bool speculative_checkpoint_active =
        lctx.kv_self.ckpt.selected_spec_mode != LLAMA_SPEC_CKPT_NONE;
    if (lctx.cparams.mtp_op_type == MTP_OP_NONE && !lctx.prev && !speculative_checkpoint_active) {
        ggml_backend_sched_reset(lctx.sched);
    }
    else if (lctx.cparams.mtp_op_type != MTP_OP_NONE && !lctx.prev_mtp && !speculative_checkpoint_active) {
        ggml_backend_sched_reset(lctx.sched);
    }
#if IK_PRINT_TIMING
    auto tim2 = ggml_time_us();
    printf("sched_reset(...): %d us\n", int(tim2-tim1));
#endif

    return 0;
}

// encode a batch of tokens by evaluating the encoder part of the transformer
//
//   - lctx:      llama context
//   - batch:     batch to evaluate
//
// return 0 on success
// return positive int on warning
// return negative int on error
//
static int llama_encode_internal(
         llama_context & lctx,
           llama_batch   batch) {

    lctx.is_encoding = true;

    const uint32_t n_tokens = batch.n_tokens;

    if (n_tokens == 0) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0", __func__);
        return -1;
    }

    const auto & model   = lctx.model;
    const auto & hparams = model.hparams;
    const auto & cparams = lctx.cparams;

    GGML_ASSERT((!batch.token && batch.embd) || (batch.token && !batch.embd)); // NOLINT

    // micro-batching is not possible for non-causal encoding, so we process the batch in a single shot
    GGML_ASSERT(cparams.n_ubatch >= n_tokens && "encoder requires n_ubatch >= n_tokens");

    if (lctx.t_compute_start_us == 0) {
        lctx.t_compute_start_us = ggml_time_us();
    }

    lctx.n_queued_tokens += n_tokens;

    const int64_t n_embd = hparams.n_embd;

    // TODO: simplify or deprecate
    std::vector<llama_pos> pos;
    std::vector<int32_t>                   n_seq_id;
    std::vector<llama_seq_id *>            seq_id_arr;
    std::vector<std::vector<llama_seq_id>> seq_id;

    // reserve output buffer
    if (llama_output_reserve(lctx, n_tokens) < n_tokens) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %u outputs\n", __func__, n_tokens);
        return -2;
    };

    for (uint32_t i = 0; i < n_tokens; ++i) {
        lctx.output_ids[i] = i;
    }

    lctx.inp_embd_enc = NULL;
    lctx.n_outputs = n_tokens;

    const int n_threads = n_tokens <= 8 ? cparams.n_threads : cparams.n_threads_batch;
    GGML_ASSERT(n_threads > 0);

    // helpers for smoother batch API transition
    // after deprecating the llama_eval calls, these will be removed
    if (batch.pos == nullptr) {
        pos.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; i++) {
            pos[i] = batch.all_pos_0 + i*batch.all_pos_1;
        }

        batch.pos = pos.data();
    }

    if (batch.seq_id == nullptr) {
        n_seq_id.resize(n_tokens);
        seq_id.resize(n_tokens);
        seq_id_arr.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; i++) {
            n_seq_id[i] = 1;
            seq_id[i].resize(1);
            seq_id[i][0] = batch.all_seq_id;
            seq_id_arr[i] = seq_id[i].data();
        }

        batch.n_seq_id = n_seq_id.data();
        batch.seq_id = seq_id_arr.data();
    }

    lctx.reset_scheduler();
    ggml_backend_sched_set_eval_callback(lctx.sched, lctx.cparams.cb_eval, lctx.cparams.cb_eval_user_data);

    ggml_cgraph * gf = llm_build_context::llama_build_graph(lctx, batch, false);
    if (gf == nullptr) {
        return -1;
    }

    // the output embeddings after the final encoder normalization
    struct ggml_tensor * embd = nullptr;

    // there are two cases here
    if (llama_model_has_decoder(&lctx.model)) {
        // first case is an encoder-decoder T5 model where embeddings are passed to decoder
        embd = gf->nodes[gf->n_nodes - 1];
        GGML_ASSERT(strcmp(embd->name, "result_norm") == 0 && "missing result_output tensor");
    } else {
        // second case is an encoder-only T5 model
        if (cparams.embeddings) {
            // only output embeddings if required
            embd = gf->nodes[gf->n_nodes - 1];
            if (strcmp(embd->name, "result_embd_pooled") != 0) {
                embd = gf->nodes[gf->n_nodes - 2];
            }
            GGML_ASSERT(strcmp(embd->name, "result_embd_pooled") == 0 && "missing embeddings tensor");
        }
    }

    ggml_backend_sched_alloc_graph(lctx.sched, gf);

    llama_set_inputs(lctx, batch);

    llama_graph_compute(lctx, gf, n_threads);

    // extract embeddings
    if (embd) {
        if (cparams.mtp_op_type == MTP_OP_NONE) {
            ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(lctx.sched, embd);
            GGML_ASSERT(backend_embd != nullptr);

            if (llama_model_has_decoder(&lctx.model)) {
                lctx.embd_enc.resize(n_tokens*n_embd);
                float * embd_out = lctx.embd_enc.data();

                ggml_backend_tensor_get_async(backend_embd, embd, embd_out, 0, n_tokens*n_embd*sizeof(float));

                // remember the sequence ids used during the encoding - needed for cross attention later
                lctx.seq_ids_enc.resize(n_tokens);
                for (uint32_t i = 0; i < n_tokens; i++) {
                    for (int s = 0; s < batch.n_seq_id[i]; s++) {
                        llama_seq_id seq_id = batch.seq_id[i][s];
                        lctx.seq_ids_enc[i].insert(seq_id);
                    }
                }
            } else {
                GGML_ASSERT(lctx.embd != nullptr);

                switch (cparams.pooling_type) {
                    case LLAMA_POOLING_TYPE_NONE:
                        {
                            // extract token embeddings
                            GGML_ASSERT(lctx.embd != nullptr);
                            float * embd_out = lctx.embd;

                            GGML_ASSERT(n_tokens*n_embd <= (int64_t) lctx.embd_size);
                            ggml_backend_tensor_get_async(backend_embd, embd, embd_out, 0, n_tokens*n_embd*sizeof(float));
                        } break;
                    case LLAMA_POOLING_TYPE_MEAN:
                    case LLAMA_POOLING_TYPE_CLS:
                    case LLAMA_POOLING_TYPE_LAST:
                        {
                            // extract sequence embeddings
                            auto & embd_seq_out = lctx.embd_seq;
                            embd_seq_out.clear();

                            for (const auto & [seq_id, row] : llama_pooled_rows(batch)) {
                                embd_seq_out[seq_id].resize(n_embd);
                                ggml_backend_tensor_get_async(backend_embd, embd, embd_seq_out[seq_id].data(), (n_embd*row)*sizeof(float), n_embd*sizeof(float));
                            }
                        } break;
                    case LLAMA_POOLING_TYPE_UNSPECIFIED:
                        {
                            GGML_ABORT("unknown pooling type");
                        }
                }
            }
        }
    }

    // Reset state for the next token before backend sync, to allow the CPU activities in the reset to
    // overlap with device computation.
    lctx.reset_scheduler();

    return 0;
}

// find holes from the beginning of the KV cache and fill them by moving data from the end of the cache
static void llama_kv_cache_defrag_internal(struct llama_context & lctx) {
    auto & kv_self = lctx.kv_self;

    const auto & hparams = lctx.model.hparams;

    const uint32_t n_layer = hparams.n_layer;

    const uint32_t n_kv   = llama_kv_cache_cell_max(kv_self);
    const uint32_t n_used = kv_self.used;

    assert(n_used <= n_kv);

    //const int64_t t_start = ggml_time_us();

    // number of cells moved
    uint32_t n_moves = 0;

    // each move requires 6*n_layer tensors (see build_defrag)
    //   - source view, destination view, copy operation
    //   - x2 for keys and values
    //const uint32_t max_moves = model.max_nodes()/(6*n_layer);
    // TODO: tmp fix https://github.com/ggerganov/llama.cpp/issues/6685#issuecomment-2057579516
    // DSA: build_defrag additionally moves the indexer-key cache (kr_l), +3 tensors/layer/move
    // (src view, dst view, copy), so budget 9*n_layer per move when the indexer cache is present.
    // build_defrag moves kr_l for whichever layer holds one, so the budget follows the cache
    // rather than the architecture that allocated it.
    const bool has_dsa_indexer_defrag = !kv_self.kr_l.empty();
    const uint32_t tensors_per_move = has_dsa_indexer_defrag ? 9 : 6;
    const uint32_t max_moves = (lctx.model.max_nodes(1) - 2*n_layer)/(tensors_per_move*n_layer);

    // determine which KV cells to move where
    //
    //  cell i moves to ids[i]
    //
    //  if ids[i] == i || ids[i] == n_kv, then cell i is not moved
    //
    std::vector<uint32_t> ids(n_kv, n_kv);

    for (uint32_t i0 = 0; i0 < n_used; ++i0) {
        const auto & cell0 = kv_self.cells[i0];

        if (!cell0.is_empty()) {
            ids[i0] = i0;

            continue;
        }

        // found a hole - fill it with data from the end of the cache

        uint32_t nh = 1;

        // determine the size of the hole
        while (i0 + nh < n_used && kv_self.cells[i0 + nh].is_empty()) {
            nh++;
        }

        uint32_t nf = 0;
        uint32_t is = n_kv - 1;

        // starting from the end, find nh non-empty cells
        for (; is > i0; --is) {
            const auto & cell1 = kv_self.cells[is];

            if (cell1.is_empty() || ids[is] != n_kv) {
                continue;
            }

            // non-empty cell which is not yet moved
            nf++;

            if (nf == nh) {
                break;
            }
        }

        // this can only happen if `n_used` is not accurate, which would be a bug
        GGML_ASSERT(nf == nh && "KV defrag bug: nf != nh");

        nf = 0;

        uint32_t i1 = is;

        // are we moving a continuous block of memory?
        bool cont = false;

        // should we stop searching for the next move?
        bool stop = false;

        // go back and move the nf cells to the hole
        for (; i1 < n_kv; ++i1) {
            auto & cell1 = kv_self.cells[i1];

            if (cell1.is_empty() || ids[i1] != n_kv) {
                if (n_moves == max_moves) {
                    stop = true;
                    break;
                }

                cont = false;
                continue;
            }

            // this cell goes to (i0 + nf)
            ids[i1] = i0 + nf;

            // move the cell meta data
            kv_self.cells[i0 + nf] = cell1;

            // clear the old cell and move the head there
            cell1 = llama_kv_cell();
            kv_self.head = n_used;

            if (!cont) {
                n_moves++;
                cont = true;
            }

            nf++;

            if (nf == nh) {
                break;
            }
        }

        if (stop || n_moves == max_moves) {
            break;
        }

        //LLAMA_LOG_INFO("(tmp log) KV defrag: move [%u, %u) to [%u, %u)\n", is, i1 + 1, i0, i0 + nh);

        i0 += nh - 1;
    }

    if (n_moves == 0) {
        return;
    }

    // blocks are keyed by cell index, so moving cells changes every touched block's membership;
    // the pooled block keys must be rebuilt from the moved indexer keys
    lctx.qsa_pooled_stale = !kv_self.kp_l.empty();

    // defrag moves cells from the end of the cache into earlier holes
    kv_self.cells_disordered = true;

    //LLAMA_LOG_INFO("(tmp log) KV defrag cell moves: %u\n", n_moves);

    //LLAMA_LOG_INFO("expected gf nodes: %u\n", 6*n_moves*n_layer);

#if 0
    // CPU defrag
    //
    // TODO: optimizations are possible:
    //       - multiple threads
    //       - avoid copying to the host memory when already there
    //
    // likely not worth the effort, as we have ggml_graph based defrag
    //

    const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa();
    const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa();

    const uint32_t kv_size = kv_self.size;

    std::vector<uint8_t> buf_k;
    std::vector<uint8_t> buf_v;

    for (uint32_t il = 0; il < n_layer; ++il) {
        const size_t k_size_row = ggml_row_size(kv_self.k_l[il]->type, n_embd_k_gqa);
        const size_t k_size     = ggml_row_size(kv_self.k_l[il]->type, n_embd_k_gqa*kv_size);

        const size_t v_size_el = ggml_type_size(kv_self.v_l[il]->type);
        const size_t v_size    = ggml_row_size (kv_self.v_l[il]->type, n_embd_v_gqa*kv_size);

        buf_k.resize(k_size);
        buf_v.resize(v_size);

        ggml_backend_tensor_get(kv_self.k_l[il], buf_k.data(), 0, buf_k.size());
        ggml_backend_tensor_get(kv_self.v_l[il], buf_v.data(), 0, buf_v.size());

        // batch move [i, i+nm) to [id, id+nm)
        // note: cells can move only to a lower index
        for (uint32_t i = 0; i < n_kv; ++i) {
            const uint32_t id = ids[i];

            if (i == id || id == n_kv) {
                continue;
            }

            uint32_t nm = 1;

            while (i + nm < n_kv && ids[i + nm] == id + nm) {
                nm++;
            }

            // move keys
            {
                const int64_t os =  i*k_size_row;
                const int64_t od = id*k_size_row;

                memcpy(buf_k.data() + od, buf_k.data() + os, nm*k_size_row);
            }

            // move values (note: they are transposed)
            {
                const int64_t os =  i;
                const int64_t od = id;

                for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                    memcpy(buf_v.data() + (od + j*kv_size)*v_size_el, buf_v.data() + (os + j*kv_size)*v_size_el, nm*v_size_el);
                }
            }

            i += nm - 1;
        }

        ggml_backend_tensor_set(kv_self.k_l[il], buf_k.data(), 0, buf_k.size());
        ggml_backend_tensor_set(kv_self.v_l[il], buf_v.data(), 0, buf_v.size());
    }
#else
    // ggml_graph defrag

    lctx.reset_scheduler();

    ggml_cgraph * gf = llm_build_context::llama_build_graph_defrag(lctx, ids);

    llama_graph_compute(lctx, gf, lctx.cparams.n_threads);
#endif

    //const int64_t t_end = ggml_time_us();

    //LLAMA_LOG_INFO("(tmp log) KV defrag time: %.3f ms\n", (t_end - t_start)/1000.0);
}

static bool get_can_shift(const struct llama_context & lctx) {
    bool no_shift = !llama_model_supports_ctx_shift(&lctx.model);
    no_shift = no_shift || lctx.model.is_mla_model();
    no_shift = no_shift || lctx.model.hparams.rope_type == LLAMA_ROPE_TYPE_IMROPE;
    // build_k_shift views n_ctx rows per layer, but a compacted layer holds only its window rows
    no_shift = no_shift || lctx.kv_self.any_compacted();
    // position-strict recurrent caches cannot be re-positioned by a K-shift
    no_shift = no_shift || lctx.kv_self.conv_state_position_strict || lctx.kv_self.s_l_position_strict;
    return !no_shift;
}

static int32_t llama_reserve_scheduler(llama_context & lctx) {
    for (int attempt = 0; attempt < (lctx.cparams.oom_recovery ? 4 : 1); ++attempt) {
        int n_tokens = (int) std::min(lctx.cparams.n_ctx, lctx.cparams.n_ubatch);
        if (llm_arch_is_dflash_family(lctx.model.arch)) {
            n_tokens = std::min(n_tokens, (int) lctx.model.hparams.dflash_block_size);
        }
        if (lctx.cparams.mtp_op_type == MTP_OP_DRAFT_GEN) {
            n_tokens = 1;
        }
        int n_past = lctx.cparams.n_ctx - n_tokens;
        llama_token token = llama_token_bos(&lctx.model);
        llama_batch reserve_batch = llama_batch_get_one(&token, n_tokens, n_past, 0);
        if (llm_arch_is_dsv4(lctx.model.arch) && !llama_prepare_dsv4_graph_inputs(lctx, reserve_batch, false, true)) {
            return GGML_STATUS_FAILED;
        }
        ggml_cgraph * gf = llm_build_context::llama_build_graph(lctx, reserve_batch, true, lctx.cparams.worst_graph_tokens);
        if (gf == nullptr) {
            return GGML_STATUS_FAILED;
        }
        lctx.reset_scheduler();
        if (ggml_backend_sched_reserve(lctx.sched, gf)) {
            return 0;
        }
        if (!lctx.cparams.oom_recovery) {
            break;
        }
        LLAMA_LOG_WARN("%s: failed to allocate compute buffers with n_ubatch=%d, halving\n",
                __func__, (int) lctx.cparams.n_ubatch);
        if (lctx.cparams.n_ubatch <= 1) {
            break;
        }
        lctx.cparams.n_ubatch = std::max<uint32_t>(1, lctx.cparams.n_ubatch / 2);
    }
    lctx.reset_scheduler();
    return -1;
}

static int32_t llama_kv_cache_update_internal(struct llama_context & lctx) {
    bool need_reserve = false;

    // apply K-shift if needed
    if (lctx.model.hparams.rope_type != LLAMA_ROPE_TYPE_NONE && lctx.kv_self.has_shift) {
        if (!get_can_shift(lctx)) {
            if (llm_arch_is_dsv4(lctx.model.arch)) {
                LLAMA_LOG_WARN("%s: DeepSeek4 does not support context shifting; use --no-context-shift or increase context size\n",
                               __func__);
            }
            return 1;
        }

        {
            lctx.reset_scheduler();

            ggml_cgraph * gf = llm_build_context::llama_build_graph_k_shift(lctx);

            ggml_backend_sched_alloc_graph(lctx.sched, gf);

            llama_set_k_shift(lctx);

            llama_graph_compute(lctx, gf, lctx.cparams.n_threads);

#ifdef GGML_NUMA_SHARD
            // the K-shift rotates k_l in place, bypassing the graph copy replication: update the node copies
            llama_numa_resync_kv(lctx.kv_self, false);

#endif
            need_reserve = true;
        }

        {
            auto & kv_self = lctx.kv_self;

            kv_self.has_shift = false;

            for (uint32_t i = 0; i < kv_self.size; ++i) {
                kv_self.cells[i].delta = 0;
            }
        }
    }

    if ((lctx.kv_self.recurrent || llama_kv_has_qnext_state_storage(lctx.kv_self)) && lctx.kv_self.do_copy) {
        {
            lctx.reset_scheduler();

            ggml_cgraph * gf = llm_build_context::llama_build_graph_s_copy(lctx);

            ggml_backend_sched_alloc_graph(lctx.sched, gf);

            llama_set_s_copy(lctx);

            llama_graph_compute(lctx, gf, lctx.cparams.n_threads);

            need_reserve = true;
        }

        {
            auto & kv_self = lctx.kv_self;

            kv_self.do_copy = false;

            for (uint32_t i = 0; i < kv_self.size; ++i) {
                kv_self.cells[i].src = i;
            }
        }
    }

    // defragment the KV cache if needed
    if (lctx.kv_self.do_defrag) {
        llama_kv_cache_defrag_internal(lctx);

        need_reserve = true;

        lctx.kv_self.do_defrag = false;
    }

    // reserve a worst case graph again; halve n_ubatch and retry on failure
    if (need_reserve) {
        return llama_reserve_scheduler(lctx);
    }
    return 0;
}

int32_t llama_lora_adapter_set(
            struct llama_context * ctx,
            struct llama_lora_adapter * adapter,
            float scale) {
    ctx->lora_adapters[adapter] = scale;
    ctx->prev.reset();
    ctx->prev_mtp.reset();
    return 0;
}

int32_t llama_lora_adapter_remove(
            struct llama_context * ctx,
            struct llama_lora_adapter * adapter) {
    auto pos = ctx->lora_adapters.find(adapter);
    if (pos != ctx->lora_adapters.end()) {
        ctx->lora_adapters.erase(pos);
        ctx->prev.reset();
        ctx->prev_mtp.reset();
        return 0;
    }
    return -1;
}

void llama_lora_adapter_clear(struct llama_context * ctx) {
    ctx->lora_adapters.clear();
    ctx->prev.reset();
    ctx->prev_mtp.reset();
}

//
// interface implementation
//
struct llama_model_params llama_model_default_params() {
    struct llama_model_params result = {
        /*.devices                 =*/ nullptr,
        /*.n_gpu_layers                =*/ -1,
        /*.mla                         =*/ 0,
        /*.split_mode                  =*/ LLAMA_SPLIT_MODE_LAYER,
        /*.main_gpu                    =*/ 0,
        /*.max_gpu                     =*/ 0,
        /*.ncmoe                       =*/ 0,
        /*.type_k                      =*/ GGML_TYPE_F16,
        /*.type_v                      =*/ GGML_TYPE_F16,
        /*.idx_type_k                  =*/ GGML_TYPE_F16,
        /*.max_ctx_size                =*/ 0,
        /*.n_seq_max                   =*/ 1,
        /*.n_ubatch                    =*/ 512,
        /*.amb                         =*/ 256,
        /*.fit_margin                  =*/ 0,
        /*.fit                         =*/ false,
        /*.worst_graph_tokens          =*/ 0,
        /*.type_first_k                =*/ GGML_TYPE_F16,
        /*.type_last_k                 =*/ GGML_TYPE_F16,
        /*.type_first_v                =*/ GGML_TYPE_F16,
        /*.type_last_v                 =*/ GGML_TYPE_F16,
        /*.n_first_k                   =*/ -1,
        /*.n_last_k                    =*/ -1,
        /*.n_first_v                   =*/ -1,
        /*.n_last_v                    =*/ -1,
        /*.extra_output_type           =*/ GGML_TYPE_COUNT,
        /*.tensor_split                =*/ nullptr,
        /*.fit_margin_array            =*/ nullptr,
        /*.rpc_servers                 =*/ nullptr,
        /*.progress_callback           =*/ nullptr,
        /*.progress_callback_user_data =*/ nullptr,
        /*.kv_overrides                =*/ nullptr,
        /*.tensor_buft_overrides       =*/ nullptr,
        /*.ngram_file                  =*/ nullptr,
        /*.nvfp4_precision             =*/ LLAMA_NVFP4_PRECISION_AUTO,
        /*.fp8_precision               =*/ LLAMA_FP8_PRECISION_AUTO,
        /*.vocab_only                  =*/ false,
        /*.use_mmap                    =*/ true,
        /*.use_mlock                   =*/ false,
        /*.check_tensors               =*/ false,
        /*.repack_tensors              =*/ false,
        /*.use_thp                     =*/ false,
        /*.validate_quants             =*/ false,
        /*.merge_qkv                   =*/ false,
        /*.merge_up_gate_exps          =*/ false,
        /*.mtp                         =*/ false,
        /*.loop_draft                  =*/ false,
        /*.dsa                         =*/ false,
        /*.dry_run                     =*/ false,
        /*.flash_attn                  =*/ true,
        /*.defer_experts               =*/ false,
        /*.defer_ple                   =*/ false,
        /*.swa_compress                =*/ false,
    };

#ifdef GGML_USE_METAL
    // note: we usually have plenty of VRAM, so by default offload all layers to the GPU
    result.n_gpu_layers = 999;
#endif

    return result;
}

struct llama_context_params llama_context_default_params() {
    struct llama_context_params result = {
        /*.seed                        =*/ LLAMA_DEFAULT_SEED,
        /*.n_ctx                       =*/ 512,
        /*.n_batch                     =*/ 2048,
        /*.n_ubatch                    =*/ 512,
        /*.n_seq_max                   =*/ 1,
        /*.n_threads                   =*/ GGML_DEFAULT_N_THREADS, // TODO: better default
        /*.n_threads_batch             =*/ GGML_DEFAULT_N_THREADS,
        /*.max_extra_alloc             =*/ 256,
        /*.worst_case_tokens           =*/ 0,
        /*.rope_scaling_type           =*/ LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED,
        /*.pooling_type                =*/ LLAMA_POOLING_TYPE_UNSPECIFIED,
        /*.attention_type              =*/ LLAMA_ATTENTION_TYPE_UNSPECIFIED,
        /*.rope_freq_base              =*/ 0.0f,
        /*.rope_freq_scale             =*/ 0.0f,
        /*.yarn_ext_factor             =*/ -1.0f,
        /*.yarn_attn_factor            =*/ -1.0f,
        /*.yarn_beta_fast              =*/ -1.0f,
        /*.yarn_beta_slow              =*/ -1.0f,
        /*.yarn_orig_ctx               =*/ 0,
        /*.defrag_thold                =*/ -1.0f,
        /*.cb_eval                     =*/ nullptr,
        /*.cb_eval_user_data           =*/ nullptr,
        /*.type_k                      =*/ GGML_TYPE_F16,
        /*.type_v                      =*/ GGML_TYPE_F16,
        /*.moe_cache_size              =*/ 0,
        /*.moe_cache_policy            =*/ LLAMA_MOE_CACHE_POLICY_LRU,
        /*.moe_cache_cpu_share         =*/ 0.0f,
        /*.idx_type_k                  =*/ GGML_TYPE_F16,
        /*.type_reduce                 =*/ GGML_TYPE_F16,
        /*.type_graph_attn             =*/ GGML_TYPE_F16,
        /*.type_first_k                =*/ GGML_TYPE_F16,
        /*.type_last_k                 =*/ GGML_TYPE_F16,
        /*.type_first_v                =*/ GGML_TYPE_F16,
        /*.type_last_v                 =*/ GGML_TYPE_F16,
        /*.n_first_k                   =*/ -1,
        /*.n_last_k                    =*/ -1,
        /*.n_first_v                   =*/ -1,
        /*.n_last_v                    =*/ -1,
        /*.logits_all                  =*/ false,
        /*.embeddings                  =*/ false,
        /*.offload_kqv                 =*/ true,
        /*.flash_attn                  =*/ true,
        /*.mla_attn                    =*/ 3,
        /*.attn_max_batch              =*/ 256,
        /*.fused_moe_up_gate           =*/ true,
        /*.grouped_expert_routing      =*/ false,
        /*.fused_up_gate               =*/ true,
        /*.fused_mmad                  =*/ true,
        /*.rope_cache                  =*/ false,
        /*.graph_reuse                 =*/ true,
        /*.dsa                         =*/ false,
        /*.fused_idx_topk              =*/ true,
        /*.swa_compress                =*/ false,
        /*.force_experts_offload_device=*/ false,
        /*.dsv41_replay_keep           =*/ 256,
        /*.dsv4_legacy_state           =*/ false,
        /*.dsa_top_k                   =*/ -1,
        /*.min_experts                 =*/ -1,
        /*.thtesh_experts              =*/ 0.0f,
        /*.only_active_experts         =*/ false,
        /*.prefetch_experts            =*/ false,
        /*.prefetch_experts_threads    =*/ 0,
        /*.k_cache_hadamard            =*/ false,
        /*.v_cache_hadamard            =*/ false,
        /*.split_mode_graph_scheduling =*/ false,
        // /*.split_mode_f16           =*/ true,
        /*.scheduler_async             =*/ false,
        /*.mtp                         =*/ false,
        /*.mtp_op_type                 =*/ MTP_OP_NONE,
        /*.abort_callback              =*/ nullptr,
        /*.abort_callback_data         =*/ nullptr,
        /*.offload_policy              =*/ nullptr,
        /*.cuda_params                 =*/ nullptr,
        /*.dflash_query_capacity       =*/ 0,
        /*.cpu_affinity                =*/ nullptr,
        /*.n_cpu_affinity              =*/ 0,
    };

    return result;
}

struct llama_model_quantize_params llama_model_quantize_default_params() {
    struct llama_model_quantize_params result = {
        /*.nthread                        =*/ 0,
        /*.ftype                          =*/ LLAMA_FTYPE_MOSTLY_Q5_1,
        /*.output_tensor_type             =*/ GGML_TYPE_COUNT,
        /*.token_embedding_type           =*/ GGML_TYPE_COUNT,
        /*.per_layer_token_embedding_type =*/ GGML_TYPE_COUNT,
        /*.attn_q_type                    =*/ GGML_TYPE_COUNT,
        /*.attn_k_type                    =*/ GGML_TYPE_COUNT,
        /*.attn_v_type                    =*/ GGML_TYPE_COUNT,
        /*.attn_qkv_type                  =*/ GGML_TYPE_COUNT,
        /*.attn_output_type               =*/ GGML_TYPE_COUNT,
        /*.ffn_gate_type                  =*/ GGML_TYPE_COUNT,
        /*.ffn_down_type                  =*/ GGML_TYPE_COUNT,
        /*.ffn_up_type                    =*/ GGML_TYPE_COUNT,
        /*.ffn_gat_inp_type               =*/ GGML_TYPE_COUNT,
        /*.extra_output_type              =*/ GGML_TYPE_COUNT,
        /*.allow_requantize               =*/ false,
        /*.quantize_output_tensor         =*/ true,
        /*.only_copy                      =*/ false,
        /*.pure                           =*/ false,
        /*.keep_split                     =*/ false,
        /*.ignore_imatrix_rules           =*/ false,
        /*.only_repack                    =*/ false,
        /*.dry_run                        =*/ false,
        /*.partial_requant                =*/ false,
        /*.estimate_imatrix               =*/ false,
        /*.slab_size                      =*/ 1ull << 30,
        /*.cuda_quantize                  =*/ false,
        /*.cuda_quantize_device             =*/ 0,
        /*.cuda_quantize_n_devices          =*/ 0,
        /*.cuda_quantize_devices            =*/ {},
        /*.cuda_quantize_split              =*/ {},
        /*.imatrix                        =*/ nullptr,
        /*.kv_overrides                   =*/ nullptr,
        /*.custom_quants                  =*/ nullptr,
        /*.repack_pattern                 =*/ nullptr,
        /*.user_data                      =*/ nullptr,
    };

    return result;
}

size_t llama_max_devices(void) {
#if defined(GGML_USE_RPC)
    return GGML_RPC_MAX_SERVERS;
#elif defined(GGML_USE_METAL)
    return 1;
#elif defined(GGML_USE_CUDA)
    return GGML_CUDA_MAX_DEVICES;
#elif defined(GGML_USE_SYCL)
    return GGML_SYCL_MAX_DEVICES;
#elif defined(GGML_USE_VULKAN)
    return GGML_VK_MAX_DEVICES;
#elif defined(GGML_USE_CANN)
    return GGML_CANN_MAX_DEVICES;
#else
    return 1;
#endif
}

bool llama_supports_mmap(void) {
    return llama_mmap::SUPPORTED;
}

bool llama_supports_mlock(void) {
    return llama_mlock::SUPPORTED;
}

bool llama_supports_gpu_offload(void) {
#if defined(GGML_USE_CUDA) || defined(GGML_USE_METAL)   || defined(GGML_USE_VULKAN) || \
    defined(GGML_USE_SYCL) || defined(GGML_USE_RPC)
    // Defined when llama.cpp is compiled with support for offloading model layers to GPU.
    return true;
#else
    return false;
#endif
}

void llama_backend_init(void) {
    ggml_time_init();

    // needed to initialize f16 tables
    {
        struct ggml_init_params params = { 0, NULL, false };
        struct ggml_context * ctx = ggml_init(params);
        ggml_free(ctx);
    }
}

void llama_numa_init(enum ggml_numa_strategy numa) {
    if (numa != GGML_NUMA_STRATEGY_DISABLED) {
        ggml_numa_init(numa);
    }
}

void llama_backend_free(void) {
    ggml_quantize_free();
}

int64_t llama_time_us(void) {
    return ggml_time_us();
}

static std::string create_rpc_name(std::string endpoint, uint32_t device) {
    std::string dev_name = "RPC" + std::to_string(device) + "[" + std::string(endpoint) + "]";
    return dev_name;
}

struct llama_model * llama_model_load_from_file(
        const char * path_model,
        struct llama_model_params   params) {
    ggml_time_init();

    llama_model * model = new llama_model;

    bool has_rpc = params.rpc_servers != nullptr && params.rpc_servers[0] != '\0';
    if (has_rpc) {
        model->rpc_servers = extract_device_from_rpc_device(string_split(params.rpc_servers, ","));
    }

    auto n_gpu = llama_get_device_count(*model, 0);
    if (params.n_gpu_layers < 0) {
        params.n_gpu_layers = n_gpu > 0 ? 999 : 0;
    } else if (n_gpu == 0) {
        params.n_gpu_layers = 0;
    }
    if (params.n_gpu_layers == 0) {
        params.tensor_buft_overrides = nullptr;
        params.ncmoe = 0;
    }

    unsigned cur_percentage = 0;
    if (params.progress_callback == NULL) {
        params.progress_callback_user_data = &cur_percentage;
        params.progress_callback = [](float progress, void * ctx) {
            unsigned * cur_percentage_p = (unsigned *) ctx;
            unsigned percentage = (unsigned) (100 * progress);
            while (percentage > *cur_percentage_p) {
                *cur_percentage_p = percentage;
                LLAMA_LOG_INFO(".");
                if (percentage >= 100) {
                    LLAMA_LOG_INFO("\n");
                }
            }
            return true;
        };
    }
    model->set_tensor_overrides(params);
    // model->devices hold device indices that are used to offload
    // use model->devices to determine offload device
    // if no device is specified, all device are included
    // if device is specified, only those in the devices are included in the model->devices

    std::vector<std::string> params_devices;
    if (params.devices && !striequals(params.devices, "")) {
        params_devices = string_split(params.devices, ",");
    }

    std::map<std::string, int32_t> buffer_names;
    std::vector<std::string> gpu_names;
    int32_t idx = 0;
    int dev_count = (int)llama_get_device_count(*model);
    // list all buffer type names
    for (int i = 0; i < dev_count; i++) {
        ggml_backend_buffer_type_t buft = llama_default_buffer_type_offload(*model, idx);
        const char* name = ggml_backend_buft_name(buft);
        if (std::string(name).find("RPC") != -1) {
            continue;
        }
        buffer_names.insert({ std::string(name), idx });
        gpu_names.push_back(std::string(name));
        idx++;
    }
    if (has_rpc) {
        for (auto rpc : model->rpc_servers) {
            buffer_names.insert({ create_rpc_name(rpc.endpoint, rpc.device), idx});
            idx++;
        }
    }
    std::vector<std::string> device_names;
    if (params_devices.size()) {
        device_names = params_devices;
    } else {
        // add RPC servers at the front of the list to minimize the network transfers
        if (has_rpc) {
            for (auto& it : model->rpc_servers) {
                device_names.push_back(create_rpc_name(it.endpoint, it.device));
            }
        }
        device_names.insert(device_names.end(), gpu_names.begin(), gpu_names.end());
    }

    for (auto & device : device_names) {
        if (buffer_names.count(device)) {
            model->devices.push_back(buffer_names[device]);
        } else {
            LLAMA_LOG_ERROR("%s backend not available.\n", device.c_str());
        }
    }

    // no gpu used, so set layers offload to be 0
    if (!model->devices.size()) {
        params.n_gpu_layers = 0;
        LLAMA_LOG_INFO("CPU: using device CPU\n");
    } else {
        for (auto i : model->devices) {
            ggml_backend_buffer_type_t buft = llama_default_buffer_type_offload(*model, i);
            const char* name = ggml_backend_buft_name(buft);
            const char* description = name;
            size_t description_size = llama_get_device_memory(*model, i);
            LLAMA_LOG_INFO("%s: using device %s - %zu MiB free\n",
                name, description,
                description_size / 1024 / 1024);
        }
    }
    int status = llama_model_load(path_model, *model, params);
    GGML_ASSERT(status <= 0);
    if (status < 0) {
        if (status == -1) {
            LLAMA_LOG_ERROR("%s: failed to load model\n", __func__);
        } else if (status == -2) {
            LLAMA_LOG_INFO("%s: canceled model load\n", __func__);
        }
        delete model;
        return nullptr;
    }

    llama_all_loaded_models().push_back(model);

    return model;
}

struct llama_model * llama_model_get_loop_draft(const struct llama_model * model) {
    return model->loop_draft.get();
}

void llama_free_model(struct llama_model * model) {
    auto & all_models = llama_all_loaded_models();
    for (auto it = all_models.begin(); it != all_models.end(); ++it) {
        if (*it == model) {
            all_models.erase(it);
            break;
        }
    }
    delete model;
}

static void llama_repack_up_gate_exps(llama_context & lctx) {
    auto & model = const_cast<llama_model &>(lctx.model);
    if (model.up_gate_repacked) {
        return;
    }
    model.up_gate_repacked = true;
    bool needs_repack = false;
    for (auto & l : model.layers) {
        if (l.ffn_up_gate_exps && l.ffn_up_exps && l.ffn_gate_exps &&
           !l.ffn_up_gate_exps->extra) {
            needs_repack = true; break;
        }
    }
    if (!needs_repack) return;
#ifdef GGML_NUMA_SHARD
    if (ggml_numa_shard_active() && !model.numa_copy_bufs.empty()) {
        GGML_ABORT("--numa shard: up/gate expert repacking requested after the weights were sharded; "
                   "create a single context per model");
    }
#endif

    std::vector<char> aux_buffer_up, aux_buffer_gate, aux_buffer_up_gate;
    for (int il = 0; il < int(model.layers.size()); ++il) {
        auto & l = model.layers[il];
        if (l.ffn_up_gate_exps && l.ffn_up_exps && l.ffn_gate_exps &&
           !l.ffn_up_gate_exps->extra) {
            GGML_ASSERT(l.ffn_up_exps->type == l.ffn_gate_exps->type);
            if (l.ffn_up_gate_exps->type != l.ffn_up_exps->type) {
                auto [other_type, _] = interleaved_properties(l.ffn_up_gate_exps->type);
                GGML_ASSERT(other_type == l.ffn_up_exps->type);
            }
            GGML_ASSERT(l.ffn_up_gate_exps->ne[0] == l.ffn_up_exps->ne[0] && l.ffn_up_gate_exps->ne[0] == l.ffn_gate_exps->ne[0]);
            GGML_ASSERT(l.ffn_up_gate_exps->ne[2] == l.ffn_up_exps->ne[2] && l.ffn_up_gate_exps->ne[2] == l.ffn_gate_exps->ne[2]);
            GGML_ASSERT(l.ffn_up_gate_exps->ne[1] == l.ffn_up_exps->ne[1] + l.ffn_gate_exps->ne[1]);
            auto nbytes = ggml_nbytes(l.ffn_up_exps);
            GGML_ASSERT(nbytes == ggml_nbytes(l.ffn_gate_exps));
            if (nbytes > aux_buffer_up.size()) {
                aux_buffer_up.resize(nbytes);
            }
            if (nbytes > aux_buffer_gate.size()) {
                aux_buffer_gate.resize(nbytes);
            }
            LLAMA_LOG_INFO("%s: repacking up/gate experts weight in layer %d\n", __func__, il);
            ggml_backend_tensor_get(l.ffn_up_exps, aux_buffer_up.data(), 0, nbytes);
            ggml_backend_tensor_get(l.ffn_gate_exps, aux_buffer_gate.data(), 0, nbytes);
            if (aux_buffer_up_gate.size() < 2*nbytes) {
                aux_buffer_up_gate.resize(2*nbytes);
            }
            size_t offset_up_gate = 0;
            size_t offset_up = 0;
            auto expert_size = l.ffn_up_exps->ne[1]*l.ffn_up_exps->nb[1];
            for (int i2 = 0; i2 < (int)l.ffn_up_gate_exps->ne[2]; ++i2) {
                std::memcpy(aux_buffer_up_gate.data() + offset_up_gate, aux_buffer_gate.data() + offset_up, expert_size);
                offset_up_gate += expert_size;
                std::memcpy(aux_buffer_up_gate.data() + offset_up_gate, aux_buffer_up.data() + offset_up, expert_size);
                offset_up_gate += expert_size;
                offset_up      += expert_size;
            }
            ggml_backend_tensor_set(l.ffn_up_gate_exps, aux_buffer_up_gate.data(), 0, 2*expert_size*l.ffn_up_gate_exps->ne[2]);
            if (l.ffn_up_gate_exps_b && l.ffn_up_exps_b && l.ffn_gate_exps_b) {
                nbytes = ggml_nbytes(l.ffn_up_exps_b);
                GGML_ASSERT(nbytes == ggml_nbytes(l.ffn_gate_exps_b));
                if (nbytes > aux_buffer_up.size()) {
                    aux_buffer_up.resize(nbytes);
                }
                if (nbytes > aux_buffer_gate.size()) {
                    aux_buffer_gate.resize(nbytes);
                }
                LLAMA_LOG_INFO("%s: repacking up/gate experts bias in layer %d\n", __func__, il);
                ggml_backend_tensor_get(l.ffn_up_exps_b, aux_buffer_up.data(), 0, nbytes);
                ggml_backend_tensor_get(l.ffn_gate_exps_b, aux_buffer_gate.data(), 0, nbytes);
                if (aux_buffer_up_gate.size() < 2*nbytes) {
                    aux_buffer_up_gate.resize(2*nbytes);
                }
                offset_up_gate = 0;
                offset_up = 0;
                expert_size = l.ffn_up_exps_b->nb[1];
                for (int i1 = 0; i1 < (int)l.ffn_up_gate_exps_b->ne[1]; ++i1) {
                    std::memcpy(aux_buffer_up_gate.data() + offset_up_gate, aux_buffer_gate.data() + offset_up, expert_size);
                    offset_up_gate += expert_size;
                    std::memcpy(aux_buffer_up_gate.data() + offset_up_gate, aux_buffer_up.data() + offset_up, expert_size);
                    offset_up_gate += expert_size;
                    offset_up      += expert_size;
                }
                ggml_backend_tensor_set(l.ffn_up_gate_exps_b, aux_buffer_up_gate.data(), 0, 2*expert_size*l.ffn_up_gate_exps_b->ne[1]);
            }
        }
    }
}

static void llama_set_op_offload(llama_context & lctx, int op, bool on_or_off) {
    if (op < 0 || op >= int(GGML_OP_COUNT) || op == GGML_OP_MUL_MAT_ID) {
        lctx.offload_mul_mat_id = on_or_off;
    }
    ggml_backend_sched_set_op_offload(lctx.sched, ggml_op(op), on_or_off);
}

// Flash attention in the BERT encoders is only a gain when the backend of each layer has a kernel for the
// head size. Without one the scheduler moves the node to the CPU and copies K and V for every layer.
static bool llama_encoder_fa_supported(const llama_context & ctx) {
    const auto & hparams = ctx.model.hparams;

    ggml_init_params params = { 32*ggml_tensor_overhead(), nullptr, /*no_alloc=*/ true };
    ggml_context * ctx0 = ggml_init(params);

    const int64_t n_kv = GGML_PAD(ctx.cparams.n_ubatch, llama_kv_cache::get_padding(/*flash_attn=*/ true));

    bool supported = true;
    // the CUDA backend can choose another kernel for a few tokens
    for (const int64_t n_tokens : { int64_t(1), int64_t(ctx.cparams.n_ubatch) }) {
        // the same types and shapes as in build_bert()
        ggml_tensor * q    = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, hparams.n_embd_head_k(0), n_tokens, hparams.n_head());
        ggml_tensor * k    = ggml_new_tensor_3d(ctx0, GGML_TYPE_F16, hparams.n_embd_head_k(0), n_kv,     hparams.n_head_kv());
        ggml_tensor * v    = ggml_new_tensor_3d(ctx0, GGML_TYPE_F16, hparams.n_embd_head_v(0), n_kv,     hparams.n_head_kv());
        ggml_tensor * mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_kv, GGML_PAD(n_tokens, GGML_KQ_MASK_PAD));
        ggml_tensor * fa   = ggml_flash_attn_ext(ctx0, q, k, v, mask, 1.0f, hparams.f_max_alibi_bias, 0.0f);
        ggml_flash_attn_ext_set_prec(fa, GGML_PREC_F32);

        for (ggml_backend_t backend : ctx.backends) {
            if (backend == ctx.backend_cpu || ggml_backend_supports_op(backend, fa)) {
                continue;
            }
            for (const auto & layer : ctx.model.buft_layer) {
                if (ggml_backend_supports_buft(backend, layer.buft)) {
                    supported = false;
                }
            }
        }
    }
    ggml_free(ctx0);
    return supported;
}

struct llama_context * llama_init_from_model(
                 struct llama_model * model,
        struct llama_context_params   params) {

    if (!llama_moe_cache_policy_detail::valid(params.moe_cache_policy)) {
        LLAMA_LOG_ERROR("%s: invalid MoE cache policy value %d\n", __func__, (int) params.moe_cache_policy);
        return nullptr;
    }
    if (!std::isfinite(params.moe_cache_cpu_share) || params.moe_cache_cpu_share < 0.0f ||
            params.moe_cache_cpu_share > 1.0f) {
        LLAMA_LOG_ERROR("%s: invalid MoE cache CPU share %.9g (expected finite value in [0,1])\n",
                __func__, (double) params.moe_cache_cpu_share);
        return nullptr;
    }

    if (!model) {
        LLAMA_LOG_ERROR("%s: model cannot be NULL\n", __func__);
        return nullptr;
    }

    if (model->arch == LLM_ARCH_NEMOCHONK && params.mtp_op_type == MTP_OP_NONE &&
            llama_model_mtp_package(model) == LLAMA_MTP_PACKAGE_COMPANION) {
        LLAMA_LOG_ERROR("%s: the model holds only the MTP layer, load the trunk and pass this file with -md\n", __func__);
        return nullptr;
    }

    if (params.moe_cache_size > 0) {
        if (model->fit) {
            LLAMA_LOG_ERROR("%s: MoE cache cannot be combined with --fit because fit does not reserve context-time cache memory\n", __func__);
            return nullptr;
        }
        if (model->hparams.n_expert == 0 || model->hparams.n_expert_used == 0) {
            LLAMA_LOG_ERROR("%s: MoE cache requires a MoE model\n", __func__);
            return nullptr;
        }
        if (!model->rpc_servers.empty()) {
            LLAMA_LOG_ERROR("%s: MoE cache does not support RPC devices\n", __func__);
            return nullptr;
        }
    }

    if (params.n_batch == 0 && params.n_ubatch == 0) {
        LLAMA_LOG_ERROR("%s: n_batch and n_ubatch cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.n_ctx == 0 && model->hparams.n_ctx_train == 0) {
        LLAMA_LOG_ERROR("%s: n_ctx and model->hparams.n_ctx_train cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.flash_attn && model->arch == LLM_ARCH_GROK) {
        LLAMA_LOG_WARN("%s: flash_attn is not compatible with Grok - forcing off\n", __func__);
        params.flash_attn = false;
    }

    if (params.flash_attn && model->arch == LLM_ARCH_OPENPANGU) {
        // openPangu attention prepends 128 learned param_sink K/V entries, which the manual
        // (soft_max) attention path handles; the FA kernel has no way to include them.
        LLAMA_LOG_WARN("%s: flash_attn is not compatible with OpenPangu param_sink attention - forcing off\n", __func__);
        params.flash_attn = false;
    }

    if (params.flash_attn && model->hparams.f_max_alibi_bias > 0) {
        LLAMA_LOG_WARN("%s: flash_attn is not supported with Alibi bias - forcing off\n", __func__);
        params.flash_attn = false;
    }

    if (params.n_seq_max > 1 && model->arch == LLM_ARCH_OPENPANGU) {
        // The MoME conv slot and the DSA indexer cache are single-sequence (one position
        // stream); parallel sequences would silently share and corrupt them.
        LLAMA_LOG_ERROR("%s: OpenPangu supports a single sequence only (requested n_seq_max = %u); run with -np 1\n",
                __func__, params.n_seq_max);
        return nullptr;
    }

    if (params.n_seq_max > (uint32_t) llama_seq_set::max_seq) {
        LLAMA_LOG_ERROR("%s: n_seq_max = %u exceeds the maximum of %d sequences\n", __func__, params.n_seq_max, llama_seq_set::max_seq);
        return nullptr;
    }

    if (model->arch == LLM_ARCH_OPENPANGU) {
        std::string error_msg;
        if (!llama_openpangu_validate_latent_cache_types(params.type_k, params.type_v, &error_msg)) {
            LLAMA_LOG_ERROR("%s: %s\n", __func__, error_msg.c_str());
            return nullptr;
        }
        if (!llama_openpangu_validate_indexer_cache_type(params.idx_type_k, &error_msg)) {
            LLAMA_LOG_ERROR("%s: %s\n", __func__, error_msg.c_str());
            return nullptr;
        }
    }

    //if (params.flash_attn && model->hparams.n_embd_head_k != model->hparams.n_embd_head_v) {
    //    LLAMA_LOG_WARN("%s: flash_attn requires n_embd_head_k == n_embd_head_v - forcing off\n", __func__);
    //    params.flash_attn = false;
    //}

    if (llm_arch_is_dsv4(model->arch) && params.type_v != GGML_TYPE_F16) {
        LLAMA_LOG_WARN("%s: DeepSeek4 has no independent V-cache; ignoring requested V-cache type %s\n",
                __func__, ggml_type_name(params.type_v));
        params.type_v = GGML_TYPE_F16;
    }

    if (model->arch != LLM_ARCH_OPENPANGU &&
        params.type_v != GGML_TYPE_F16 && params.type_v != GGML_TYPE_BF16 && !params.flash_attn) {
        LLAMA_LOG_ERROR("%s: V cache quantization requires flash_attn\n", __func__);
        return nullptr;
    }

    if (llm_arch_is_dsv4(model->arch) && params.k_cache_hadamard && params.type_k != GGML_TYPE_F16 && params.type_k != GGML_TYPE_BF16) {
        LLAMA_LOG_ERROR("%s: DeepSeek4 K-cache Hadamard is not supported; use an untransformed K-cache\n",
                        __func__);
        return nullptr;
    }

    if (llm_arch_is_dsv4(model->arch) &&
            params.type_k != GGML_TYPE_F16 && params.type_k != GGML_TYPE_BF16 && params.type_k != GGML_TYPE_Q8_0) {
        LLAMA_LOG_ERROR("%s: DeepSeek4 K-cache supports only F16, BF16, and Q8_0 (requested %s)\n",
                        __func__, ggml_type_name(params.type_k));
        return nullptr;
    }

    if (llm_arch_is_dsv4(model->arch) && params.v_cache_hadamard) {
        LLAMA_LOG_WARN("%s: DeepSeek4 has no independent V-cache; ignoring -vhad\n", __func__);
        params.v_cache_hadamard = false;
    }

    if (params.k_cache_hadamard && !ggml_is_quantized(params.type_k)) {
        LLAMA_LOG_WARN("%s: there is no point in Hadamard transforms with not quantized K-cache. Turning K-cache Hadamard off\n", __func__);
        params.k_cache_hadamard = false;
    }
    if (params.k_cache_hadamard) {
        int nok = 0;
        for (int il = 0; il < model->hparams.n_layer; ++il) {
            if (model->hadamard_size_k(il) > 0) ++nok;
        }
        if (nok == 0) {
            LLAMA_LOG_WARN("%s: no layer allows a K-head Hadamard transform. Turning K-cache Hadamard off\n", __func__);
            params.k_cache_hadamard = false;
        }
    }

    if (params.v_cache_hadamard && !ggml_is_quantized(params.type_v)) {
        LLAMA_LOG_WARN("%s: there is no point in Hadamard transforms with not quantized V-cache. Turning V-cache Hadamard off\n", __func__);
        params.v_cache_hadamard = false;
    }
    if (params.v_cache_hadamard) {
        int nok = 0;
        for (int il = 0; il < model->hparams.n_layer; ++il) {
            if (model->hadamard_size_v(il) > 0) ++nok;
        }
        if (nok == 0) {
            LLAMA_LOG_WARN("%s: no layer allows a V-head Hadamard transform. Turning V-cache Hadamard off\n", __func__);
            params.v_cache_hadamard = false;
        }
    }

    llama_context * ctx = new llama_context(*model);

    // add devices to ctx->cparams from model
    for (int i : model->devices) {
        ggml_backend_buffer_type_t buft = llama_default_buffer_type_offload(*model, i);
        const char* name = ggml_backend_buft_name(buft);
        std::string device(name);
        ctx->cparams.devices.push_back(device);
    }

    const auto & hparams = model->hparams;
    auto       & cparams = ctx->cparams;


    cparams.n_seq_max        = std::max(1u, params.n_seq_max);
    cparams.n_threads        = params.n_threads;
    cparams.n_threads_batch  = params.n_threads_batch;
    cparams.yarn_ext_factor  = params.yarn_ext_factor >= 0.0f ? params.yarn_ext_factor : hparams.yarn_ext_factor;
    cparams.yarn_attn_factor = params.yarn_attn_factor >= 0.0f ? params.yarn_attn_factor : hparams.yarn_attn_factor;
    cparams.yarn_beta_fast   = params.yarn_beta_fast >= 0.0f ? params.yarn_beta_fast : hparams.yarn_beta_fast;
    cparams.yarn_beta_slow   = params.yarn_beta_slow >= 0.0f ? params.yarn_beta_slow : hparams.yarn_beta_slow;
    cparams.defrag_thold     = params.defrag_thold;
    cparams.embeddings       = params.embeddings;
    cparams.offload_kqv      = params.offload_kqv;
    cparams.flash_attn       = params.flash_attn;
    cparams.mla_attn         = params.mla_attn;
    cparams.attn_max_batch   = params.attn_max_batch;
    cparams.fused_moe_up_gate= params.fused_moe_up_gate;
    cparams.grouped_expert_routing = params.grouped_expert_routing;
    cparams.fused_up_gate    = params.fused_up_gate;
    cparams.fused_mmad       = params.fused_mmad;
    cparams.rope_cache       = params.rope_cache;
    cparams.graph_reuse      = params.graph_reuse;
    cparams.dsa              = params.dsa;
    cparams.fused_idx_topk   = params.fused_idx_topk;
    cparams.swa_compress     = params.swa_compress;
    cparams.force_experts_offload_device = params.force_experts_offload_device;
    cparams.dsv41_replay_keep = params.dsv41_replay_keep;
    if (cparams.dsv41_replay_keep > 0) {
        if (model->arch != LLM_ARCH_DEEPSEEK41) {
            //LLAMA_LOG_WARN("%s: --dsv41-replay-keep is only implemented for DeepSeek-V4.1; ignoring\n", __func__);
            cparams.dsv41_replay_keep = 0;
        } else if (!cparams.swa_compress) {
            LLAMA_LOG_WARN("%s: --dsv41-replay-keep requires --swa-compress; ignoring\n", __func__);
            cparams.dsv41_replay_keep = 0;
        } else if (cparams.dsv41_replay_keep < (int) hparams.n_swa + 6) {
            const int min_keep = (int) hparams.n_swa + 6;
            LLAMA_LOG_WARN("%s: --dsv41-replay-keep %d is below n_swa + 6 (%d); using %d\n", __func__,
                    cparams.dsv41_replay_keep, min_keep, min_keep);
            cparams.dsv41_replay_keep = min_keep;
        }
    }
    cparams.dsv4_legacy_state = params.dsv4_legacy_state;
    cparams.dsa_top_k        = params.dsa_top_k;

    if (cparams.swa_compress != model->swa_compress) {
        LLAMA_LOG_ERROR("%s: swa_compress differs between llama_model_params (%d) and llama_context_params (%d); "
                        "the cache-size fit would not match the allocation\n",
                        __func__, (int) model->swa_compress, (int) cparams.swa_compress);
        llama_free(ctx);
        return nullptr;
    }
    // The DSA lightning indexer is built only in the layer-mode (non-TP) attention path. Under
    // -sm graph / -sm attn the model runs the tensor-parallel attention path, which has no indexer,
    // so --dsa would silently run dense MLA. Warn instead of degrading silently.
    if (cparams.dsa && model->arch != LLM_ARCH_MINIMAX_M3 && model->split_mode == LLAMA_SPLIT_MODE_GRAPH) {
        LLAMA_LOG_WARN("%s: --dsa is not active under -sm graph/attn (tensor-parallel attention has no indexer); running dense MLA\n", __func__);
    }
    // The loop gate needs the full residual stream; TP split is unsupported.
    if (hparams.n_layer_phys > 0 && hparams.n_layer_all > hparams.n_layer_phys && model->split_mode == LLAMA_SPLIT_MODE_GRAPH) {
        LLAMA_LOG_ERROR("%s: looped models are not supported with split mode 'graph' yet; use split mode 'layer'\n", __func__);
        llama_free(ctx);
        return nullptr;
    }
    if (model->arch == LLM_ARCH_KIMI_K3 && model->split_mode == LLAMA_SPLIT_MODE_GRAPH) {
        LLAMA_LOG_ERROR("%s: Kimi-K3 does not support split mode 'graph'; use split mode 'layer'\n", __func__);
        llama_free(ctx);
        return nullptr;
    }
    cparams.prefetch_experts = params.prefetch_experts;
    cparams.k_cache_hadamard = params.k_cache_hadamard;
    cparams.v_cache_hadamard = params.v_cache_hadamard;
    // Folding H into wv_b/wk_b_pp permanently mutates the model; a later context
    // on the same model with khad=false would consume an H-applied weight against
    // an un-applied cache and produce wrong values. Force khad=true to keep math
    // consistent for the rest of the model's lifetime.
    if (model->khad_pretransformed && !cparams.k_cache_hadamard) {
        LLAMA_LOG_WARN("%s: model has Hadamard-folded wv_b/wk_b_pp; forcing k_cache_hadamard=true\n", __func__);
        cparams.k_cache_hadamard = true;
    }
    if (cparams.k_cache_hadamard) {
        llm_apply_khad_pretransform(*model);
    }
    cparams.split_mode_graph_scheduling = params.split_mode_graph_scheduling;
    //cparams.split_mode_f16   = params.split_mode_f16;
    cparams.scheduler_async  = params.scheduler_async;
    cparams.min_experts      = params.min_experts;
    cparams.thresh_experts   = params.thresh_experts;
    cparams.cuda_params      = params.cuda_params;
#ifdef GGML_USE_CUDA
    cparams.oom_recovery     = ggml_backend_cuda_oom_recovery_enabled(params.cuda_params);
#endif
    cparams.mtp              = params.mtp;
    cparams.moe_cache_size   = params.moe_cache_size;
    cparams.moe_cache_policy = params.moe_cache_policy;
    cparams.moe_cache_cpu_share = params.moe_cache_cpu_share;
    cparams.worst_graph_tokens = params.worst_case_tokens;
    cparams.dflash_query_capacity = params.dflash_query_capacity;

    cparams.reduce_type      = params.type_reduce;
    cparams.graph_attn_precision = params.type_graph_attn;
    cparams.idx_type_k       = params.idx_type_k;
    if (cparams.graph_attn_precision != GGML_TYPE_F16 && cparams.graph_attn_precision != GGML_TYPE_F32) {
        throw std::runtime_error(format("--graph-attn-precision must be f16 or f32, got %s",
                                        ggml_type_name(cparams.graph_attn_precision)));
    }
    cparams.pooling_type     = params.pooling_type;

    cparams.n_ctx            = params.n_ctx           == 0    ? hparams.n_ctx_train           : params.n_ctx;
    cparams.rope_freq_base   = params.rope_freq_base  == 0.0f ? hparams.rope_freq_base_train  : params.rope_freq_base;
    cparams.rope_freq_scale  = params.rope_freq_scale == 0.0f ? hparams.rope_freq_scale_train : params.rope_freq_scale;

    // this is necessary due to kv_self.n being padded later during inference
    cparams.n_ctx            = GGML_PAD(cparams.n_ctx, llama_kv_cache::get_padding(cparams.flash_attn));

    int32_t dflash_rows = 0;
    if (llm_arch_is_dflash_family(model->arch)) {
        const int32_t query_capacity = cparams.dflash_query_capacity > 0
                ? cparams.dflash_query_capacity
                : std::max<int32_t>(1, (int32_t) model->hparams.dflash_block_size);
        const int32_t logical_cross_ctx = std::max<int32_t>(1,
                (int32_t) cparams.n_ctx - query_capacity);
        const int32_t physical_cross_ctx = model->dflash_swa_compress_cross_ctx(
                logical_cross_ctx, cparams.swa_compress);
        ctx->dflash.visible_cross_ctx = physical_cross_ctx;
        dflash_rows = query_capacity;
        LLAMA_LOG_INFO("%s: DFlash context logical_cross_ctx=%d physical_cross_ctx=%d query_capacity=%d window=%u\n",
                __func__, logical_cross_ctx, physical_cross_ctx, query_capacity, model->hparams.n_swa);
    }

    // with causal attention, the batch size is limited by the context size
    cparams.n_batch          = hparams.causal_attn ? std::min(cparams.n_ctx, params.n_batch) : params.n_batch;

    // the batch has to be at least GGML_KQ_MASK_PAD because we will be padding the KQ_mask
    // this is required by GPU kernels in order to avoid out-of-bounds accesses (e.g. ggml_flash_attn_ext)
    // ref: https://github.com/ggerganov/llama.cpp/pull/5021
    if (cparams.n_batch < GGML_KQ_MASK_PAD) {
        LLAMA_LOG_WARN("%s: n_batch is less than GGML_KQ_MASK_PAD - increasing to %d\n", __func__, GGML_KQ_MASK_PAD);
        cparams.n_batch = GGML_KQ_MASK_PAD;
    }

    cparams.n_ubatch         = std::min(cparams.n_batch, params.n_ubatch == 0 ? params.n_batch : params.n_ubatch);
    if (cparams.n_ubatch < (uint32_t) dflash_rows) {
        cparams.n_ubatch = std::min(cparams.n_batch, (uint32_t) dflash_rows);
    }

    cparams.n_ctx_orig_yarn  = params.yarn_orig_ctx    != 0 ? params.yarn_orig_ctx    :
                               hparams.n_ctx_orig_yarn != 0 ? hparams.n_ctx_orig_yarn :
                                                              hparams.n_ctx_train;

    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;

    auto rope_scaling_type = params.rope_scaling_type;
    if (rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED) {
        rope_scaling_type = hparams.rope_scaling_type_train;
    }

    if (rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_NONE) {
        cparams.rope_freq_scale = 1.0f; // never scale if scaling type is none
    }

    if (cparams.yarn_ext_factor < 0.0f) { // negative indicates 'not set'
        cparams.yarn_ext_factor = rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN ? 1.0f : 0.0f;
    }
    cparams.yarn_attn_factor *= hparams.rope_attn_factor;

    if (cparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
        if (hparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
            cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
        } else {
            cparams.pooling_type = hparams.pooling_type;
        }
    }

    if (params.attention_type == LLAMA_ATTENTION_TYPE_UNSPECIFIED) {
        cparams.causal_attn = hparams.causal_attn;
    } else {
        cparams.causal_attn = params.attention_type == LLAMA_ATTENTION_TYPE_CAUSAL;
    }

    if (params.seed == LLAMA_DEFAULT_SEED) {
        params.seed = time(NULL);
    }

    cparams.mla_attn = llama_fix_mla_attn(*model, cparams.mla_attn, cparams.flash_attn);

    if (!model->is_mla_model() && cparams.mla_attn != 0) {
        cparams.mla_attn = 0;
    } else {
        if (model->n_gpu_layers > 0 && model->n_gpu_layers < model->hparams.n_layer && cparams.mla_attn != 3) {
            LLAMA_LOG_WARN("=============================================================================\n");
            LLAMA_LOG_WARN("MLA models with ngl < n_layer and split mode graph do not work with mla = %d\n", cparams.mla_attn);
            LLAMA_LOG_WARN("    => changing mla to 3\n");
            LLAMA_LOG_WARN("=============================================================================\n");
            cparams.mla_attn = 3;
        }
    }
    if (model->arch == LLM_ARCH_OPENAI_MOE && model->split_mode == LLAMA_SPLIT_MODE_GRAPH) {
        if (cparams.reduce_type == GGML_TYPE_F16) {
            LLAMA_LOG_WARN("=====================================================================\n");
            LLAMA_LOG_WARN("GPT-OSS with split mode graph requires f32 precision\n");
            LLAMA_LOG_WARN("    => changing cparams.reduce_type to f32\n");
            LLAMA_LOG_WARN("=====================================================================\n");
            cparams.reduce_type = GGML_TYPE_F32;
        }
    }
    if ((model->arch == LLM_ARCH_MELLUM || model->arch == LLM_ARCH_LAGUNA) && model->split_mode == LLAMA_SPLIT_MODE_GRAPH) {
        if (cparams.reduce_type == GGML_TYPE_F16) {
            const char * mname = model->arch == LLM_ARCH_MELLUM ? "Mellum" : "Laguna";
            LLAMA_LOG_WARN("=====================================================================\n");
            LLAMA_LOG_WARN("%s with split mode graph requires bf16 or f32 precision\n", mname);
            LLAMA_LOG_WARN("    => changing cparams.reduce_type to bf16\n");
            LLAMA_LOG_WARN("=====================================================================\n");
            cparams.reduce_type = GGML_TYPE_BF16;
        }
    }

    if (model->arch != LLM_ARCH_GLM4 && model->arch != LLM_ARCH_GLM4_MOE && model->arch != LLM_ARCH_QWEN35 &&
        model->arch != LLM_ARCH_SENSENOVA_LOOP &&
        model->arch != LLM_ARCH_QWEN35MOE && model->arch != LLM_ARCH_GEMMA4 &&
        model->arch != LLM_ARCH_GEMMA4_MTP && model->arch != LLM_ARCH_GLM_DSA &&
        model->arch != LLM_ARCH_GLM5NEXT &&
        model->arch != LLM_ARCH_NEMOCHONK &&
        !llm_arch_is_dsv4(model->arch) &&
        model->arch != LLM_ARCH_STEP35 &&
        model->arch != LLM_ARCH_GEMMA4_ASSISTANT &&
        model->arch != LLM_ARCH_OPENPANGU &&
        model->arch != LLM_ARCH_QWEN4EXP &&
        model->arch != LLM_ARCH_RAON1_NANO &&
        cparams.mtp != 0) {
        cparams.mtp = 0;
    }

    cparams.mtp_op_type = params.mtp_op_type;

    LLAMA_LOG_INFO("%s: n_ctx         = %u\n",     __func__, cparams.n_ctx);
    LLAMA_LOG_INFO("%s: n_batch       = %u\n",     __func__, cparams.n_batch);
    LLAMA_LOG_INFO("%s: n_ubatch      = %u\n",     __func__, cparams.n_ubatch);
    LLAMA_LOG_INFO("%s: flash_attn    = %d\n",     __func__, cparams.flash_attn);
    if (model->is_mla_model()) {
    LLAMA_LOG_INFO("%s: mla_attn      = %d\n",     __func__, cparams.mla_attn);
    }
    LLAMA_LOG_INFO("%s: attn_max_b    = %d\n",     __func__, cparams.attn_max_batch);
    LLAMA_LOG_INFO("%s: fused_moe     = %d\n",     __func__, cparams.fused_moe_up_gate);
    LLAMA_LOG_INFO("%s: grouped er    = %d\n",     __func__, cparams.grouped_expert_routing);
    LLAMA_LOG_INFO("%s: fused_up_gate = %d\n",     __func__, cparams.fused_up_gate);
    LLAMA_LOG_INFO("%s: fused_mmad    = %d\n",     __func__, cparams.fused_mmad);
    LLAMA_LOG_INFO("%s: rope_cache    = %d\n",     __func__, cparams.rope_cache);
    LLAMA_LOG_INFO("%s: graph_reuse   = %d\n",     __func__, cparams.graph_reuse);
    LLAMA_LOG_INFO("%s: feod          = %d\n",     __func__, cparams.force_experts_offload_device);
    if (model->arch == LLM_ARCH_GLM_DSA) {
        LLAMA_LOG_INFO("%s: dsa           = %d\n",     __func__, cparams.dsa);
        LLAMA_LOG_INFO("%s: dsa_idx_topk  = %d\n",     __func__, cparams.fused_idx_topk);
        if (cparams.dsa_top_k > 0) {
            LLAMA_LOG_INFO("%s: dsa_top_k     = %d\n",     __func__, cparams.dsa_top_k);
        }
    }
    if (model->arch == LLM_ARCH_OPENPANGU) {
        LLAMA_LOG_INFO("%s: dsa_idx_topk  = %d\n",     __func__, cparams.fused_idx_topk);
        if (cparams.dsa_top_k > 0) {
            LLAMA_LOG_INFO("%s: dsa_top_k     = %d\n",     __func__, cparams.dsa_top_k);
        }
    }
    LLAMA_LOG_INFO("%s: k_cache_hadam = %d\n",     __func__, cparams.k_cache_hadamard);
    LLAMA_LOG_INFO("%s: v_cache_hadam = %d\n",     __func__, cparams.v_cache_hadamard);
    LLAMA_LOG_INFO("%s: split_mode_graph_scheduling = %d\n",   __func__, cparams.split_mode_graph_scheduling);
    //LLAMA_LOG_INFO("%s: split_mode_f16= %d\n",     __func__, cparams.split_mode_f16);
    LLAMA_LOG_INFO("%s: reduce_type   = %s\n",     __func__, ggml_type_name(cparams.reduce_type));
    LLAMA_LOG_INFO("%s: sched_async   = %d\n",     __func__, cparams.scheduler_async);
    LLAMA_LOG_INFO("%s: ser           = %d, %g\n", __func__, cparams.min_experts, cparams.thresh_experts);
    LLAMA_LOG_INFO("%s: freq_base     = %.1f\n",   __func__, cparams.rope_freq_base);
    LLAMA_LOG_INFO("%s: freq_scale    = %g\n",     __func__, cparams.rope_freq_scale);
    if (cparams.cuda_params) {
        LLAMA_LOG_INFO("%s: cuda_params   = %s\n", __func__, (const char *)cparams.cuda_params);
    }

    ctx->abort_callback      = params.abort_callback;
    ctx->abort_callback_data = params.abort_callback_data;

    ctx->sampling.rng = std::mt19937(params.seed);
    ctx->logits_all   = params.logits_all;
    // build worst-case graph for encoder if a model contains encoder
    ctx->is_encoding  = llama_model_has_encoder(model);

    uint32_t kv_size = cparams.n_ctx;
    ggml_type type_k = params.type_k;
    ggml_type type_v = params.type_v;

    if (llm_arch_is_dflash_family(model->arch)) {
        const uint32_t pad = llama_kv_cache::get_padding(cparams.flash_attn);
        kv_size = GGML_PAD(std::max<uint32_t>(1u, hparams.dflash_block_size), pad);
        LLAMA_LOG_INFO("%s: DFlash ordinary KV bookkeeping capacity = %u (history owned by custom cache)\n",
                __func__, kv_size);
    }

    // Mamba only needs a constant number of KV cache cells per sequence
    if (model->arch == LLM_ARCH_MAMBA) {
        // Mamba needs at least as many KV cells as there are sequences kept at any time
        kv_size = std::max((uint32_t) 1, params.n_seq_max);
        // it's probably best to keep as much precision as possible for the states
        type_k = GGML_TYPE_F32; // required by ggml_ssm_conv for Mamba's conv_states
        type_v = GGML_TYPE_F32; // required by ggml_ssm_scan for Mamba's ssm_states
    }

    const uint32_t qsa_spare  = llama_qsa_spare(*model, kv_size, cparams.dsa_top_k, cparams.n_seq_max);
    const uint32_t n_reserved = GGML_PAD(qsa_spare, llama_kv_cache::get_padding(cparams.flash_attn));
    kv_size += n_reserved;

    GGML_ASSERT(hparams.n_embd_head_k(0) % ggml_blck_size(type_k) == 0);
    GGML_ASSERT(hparams.n_embd_head_v(0) % ggml_blck_size(type_v) == 0);
    if (!hparams.vocab_only) {
        // initialize backends
        // main_gpu is a local index into model->devices throughout the codebase
        // (auto-fit assigns device_count-1, MTP clamps to [0, device_count), buffer-type
        // setup wraps with model.devices[main_gpu]). Translate to a raw device id here.
        [[maybe_unused]] const int main_gpu_id = (model->main_gpu >= 0 && model->main_gpu < (int)model->devices.size())
            ? model->devices[model->main_gpu]
            : model->main_gpu;
#if defined(GGML_USE_METAL)
        if (model->n_gpu_layers > 0) {
            ctx->backend_metal = ggml_backend_metal_init();
            if (ctx->backend_metal == nullptr) {
                LLAMA_LOG_ERROR("%s: failed to initialize Metal backend\n", __func__);
                llama_free(ctx);
                return nullptr;
            }
            ggml_backend_add_from_device(ctx,  ctx->backend_metal);
        }
#elif defined(GGML_USE_CUDA)
        if (model->split_mode == LLAMA_SPLIT_MODE_NONE) {
            // with split_mode LLAMA_SPLIT_MODE_NONE or LLAMA_SPLIT_MODE_GRAPH, only the main GPU backend is used
            ggml_backend_t backend = ggml_backend_cuda_init(main_gpu_id, cparams.cuda_params, ctx);
            if (backend == nullptr) {
                LLAMA_LOG_ERROR("%s: failed to initialize CUDA%d backend\n", __func__, main_gpu_id);
                llama_free(ctx);
                return nullptr;
            }
            ggml_backend_add_from_device(ctx, backend);

        } else {
            // LLAMA_SPLIT_MODE_LAYER and LLAMA_SPLIT_MODE_GRAPH require a backend for each GPU
            auto params = cparams.cuda_params;
            std::string new_params;
            if (false && model->split_mode == LLAMA_SPLIT_MODE_GRAPH) {
                static const std::string extra_string{"graphs=0"};
                if (params) new_params = std::string{(const char *)params} + ',';
                new_params += extra_string;
                params = new_params.data();
            }
            for (int device = 0; device < ggml_backend_cuda_get_device_count(); ++device) {
                ggml_backend_t backend = ggml_backend_cuda_init(device, params, ctx);
                if (backend == nullptr) {
                    LLAMA_LOG_ERROR("%s: failed to initialize CUDA%d backend\n", __func__, device);
                    llama_free(ctx);
                    return nullptr;
                }
                ggml_backend_add_from_device(ctx, backend);
            }
        }
#elif defined(GGML_USE_VULKAN)
        if (model->split_mode == LLAMA_SPLIT_MODE_GRAPH) {
            LLAMA_LOG_ERROR("%s: split mode 'graph' or 'attn' not supported. Failed to initialize Vulkan backend\n", __func__);
            llama_free(ctx);
            return nullptr;
        }
        if (model->split_mode == LLAMA_SPLIT_MODE_NONE) {
            ggml_backend_t backend = ggml_backend_vk_init(main_gpu_id);
            if (backend == nullptr) {
                LLAMA_LOG_ERROR("%s: failed to initialize Vulkan backend\n", __func__);
                llama_free(ctx);
                return nullptr;
            }
            ggml_backend_add_from_device(ctx, backend);
        } else {
            for (int device = 0; device < ggml_backend_vk_get_device_count(); ++device) {
                ggml_backend_t backend = ggml_backend_vk_init(device);
                if (backend == nullptr) {
                    LLAMA_LOG_ERROR("%s: failed to initialize Vulkan%d backend\n", __func__, device);
                    llama_free(ctx);
                    return nullptr;
                }
                ggml_backend_add_from_device(ctx, backend);
            }
        }
#elif defined(GGML_USE_SYCL)
        // with split_mode LLAMA_SPLIT_MODE_NONE or LLAMA_SPLIT_MODE_GRAPH, only the main GPU backend is used
        if (model->split_mode == LLAMA_SPLIT_MODE_NONE || model->split_mode == LLAMA_SPLIT_MODE_GRAPH) {
            ggml_backend_t backend = ggml_backend_sycl_init(main_gpu_id);
            if (backend == nullptr) {
                LLAMA_LOG_ERROR("%s: failed to initialize SYCL%d backend\n", __func__, main_gpu_id);
                llama_free(ctx);
                return nullptr;
            }
            ctx->backends.push_back(backend);
        } else {
            // LLAMA_SPLIT_LAYER requires a backend for each GPU
            for (int i = 0; i < ggml_backend_sycl_get_device_count(); ++i) {
                ggml_backend_t backend = ggml_backend_sycl_init(i);
                if (backend == nullptr) {
                    LLAMA_LOG_ERROR("%s: failed to initialize SYCL%d for No.%d backend\n", __func__, i, i);
                    llama_free(ctx);
                    return nullptr;
                }
                ggml_backend_add_from_device(ctx, backend);
            }
        }
#elif defined(GGML_USE_CANN)
    // with split_mode LLAMA_SPLIT_MODE_NONE or LLAMA_SPLIT_MODE_GRAPH, only the main GPU backend is used
    // TODO: ggml_backend_cann is not support split tensor now, just leave code here.
    if (model->split_mode == LLAMA_SPLIT_MODE_NONE || model->split_mode == LLAMA_SPLIT_MODE_GRAPH) {
        ggml_backend_t backend = ggml_backend_cann_init(main_gpu_id);
        if (backend == nullptr) {
            LLAMA_LOG_ERROR("%s: failed to initialize CANN%d backend\n", __func__, main_gpu_id);
            llama_free(ctx);
            return nullptr;
        }
        ggml_backend_add_from_device(ctx, backend);
    } else {
        // LLAMA_SPLIT_MODE_LAYER requires a backend for each GPU
        // TODO: currently, CANN can't use multi-gpus, just leave code here for further cann version.
        for (int32_t device = 0; device < ggml_backend_cann_get_device_count(); ++device) {
            ggml_backend_t backend = ggml_backend_cann_init(device);
            if (backend == nullptr) {
                LLAMA_LOG_ERROR("%s: failed to initialize CANN%d backend\n", __func__, device);
                llama_free(ctx);
                return nullptr;
            }
            ggml_backend_add_from_device(ctx, backend);
        }
    }
#endif

#if defined(GGML_USE_RPC)
        if (model->n_gpu_layers > 0) {
            for (const auto & device : model->rpc_servers) {
                ggml_backend_t backend = ggml_backend_rpc_init(device.endpoint.c_str(), device.device);
                if (backend == nullptr) {
                    LLAMA_LOG_ERROR("%s: failed to initialize RPC%d to '%s'\n", __func__, device.device,
                        device.endpoint.c_str());
                    llama_free(ctx);
                    return nullptr;
                }
                ggml_backend_add_from_device(ctx, backend);
            }
        }
#endif
        if (ctx->cparams.devices.size()) {
            // reorder the backend from devices params
            std::vector<ggml_backend_t> backends = {};
            std::vector<const char*> device_list = {};
            for (auto device : ctx->cparams.devices) {
                ggml_backend_t backend = ctx->ggml_backend_by_name(device.c_str());
                if (backend) {
                    backends.push_back(backend);
                }
            }
            ctx->backends = std::move(backends);
        }

        ctx->backend_cpu = ggml_backend_cpu_init();
        if (ctx->backend_cpu == nullptr) {
            LLAMA_LOG_ERROR("%s: failed to initialize CPU backend\n", __func__);
            llama_free(ctx);
            return nullptr;
        }
        ctx->backends.push_back(ctx->backend_cpu);

        if (cparams.flash_attn &&
            (model->arch == LLM_ARCH_BERT || model->arch == LLM_ARCH_NOMIC_BERT || model->arch == LLM_ARCH_JINA_BERT_V2) &&
            !llama_encoder_fa_supported(*ctx)) {
            LLAMA_LOG_WARN("%s: the GPU backend has no flash attention kernel for this model, disabling flash attention\n", __func__);
            cparams.flash_attn = false;
        }

        if (params.cpu_affinity != NULL && params.n_cpu_affinity > 0) {
            llama_set_cpu_affinity(ctx, params.cpu_affinity, params.n_cpu_affinity);
        }

        // MiniMax-M3 sparse attention is implemented for the CPU backend only. A GPU backend can
        // take part even with -ngl 0, because it pulls large batches of CPU-resident ops to itself.
        if (cparams.dsa && model->arch == LLM_ARCH_MINIMAX_M3) {
            const char * reason =
                ctx->backends.size() > 1 ? "runs only when no GPU device is visible" :
                !cparams.flash_attn      ? "needs flash attention" :
                cparams.n_seq_max > 1    ? "supports a single sequence only" :
                std::none_of(model->layers.begin(), model->layers.end(),
                        [](const llama_layer & l) { return l.indexer_k_proj != nullptr; }) ? "found no indexer tensors" : nullptr;
            if (reason) {
                LLAMA_LOG_WARN("%s: MiniMax-M3 sparse attention %s; running dense attention\n", __func__, reason);
                cparams.dsa = false;
            }
        }

        if (!llama_kv_cache_init(ctx->kv_self, ctx, type_k, type_v, params.idx_type_k, kv_size, cparams.offload_kqv,
                    params.type_k_first, params.type_k_last, params.type_v_first, params.type_v_last,
                    params.n_k_first, params.n_k_last, params.n_v_first, params.n_v_last)) {
            LLAMA_LOG_ERROR("%s: llama_kv_cache_init() failed for self-attention cache\n", __func__);
            llama_free(ctx);
            return nullptr;
        }
        ctx->kv_self.qsa_spare  = qsa_spare;
        ctx->kv_self.n_reserved = n_reserved;

        if (params.n_seq_max > 1 && ctx->kv_self.any_compacted()) {
            LLAMA_LOG_ERROR("%s: --swa-compress supports a single sequence only (requested n_seq_max = %u); run with -np 1\n",
                    __func__, params.n_seq_max);
            llama_free(ctx);
            return nullptr;
        }

        {
            size_t memory_size_k = 0;
            size_t memory_size_v = 0;
            size_t memory_size_k_indexer = 0;
            ggml_type type_k_indexer = params.idx_type_k;

            for (auto & k : ctx->kv_self.k_l) {
                if (k) {
                    memory_size_k += ggml_nbytes(k);
                }
            }
            for (auto & k : ctx->kv_self.kr_l) {
                if (k) {
                    memory_size_k_indexer += ggml_nbytes(k);
                    type_k_indexer = k->type;
                }
            }
            for (auto & k : ctx->kv_self.kp_l) {
                if (k) {
                    memory_size_k_indexer += ggml_nbytes(k);
                }
            }
            for (auto & v : ctx->kv_self.v_l) {
                if (v) {
                    memory_size_v += ggml_nbytes(v);
                }
            }

            if (ctx->kv_self.any_compacted()) {
                const auto & kv = ctx->kv_self;
                uint32_t n_compacted = 0;
                uint64_t rows_compacted = 0, rows_dense_equiv = 0;
                uint32_t rows_min = UINT32_MAX, rows_max = 0;
                for (int il = 0; il < (int) kv.row_count.size(); ++il) {
                    if (!kv.is_compacted(il)) continue;
                    const uint32_t r = kv.rows(il);
                    n_compacted++;
                    rows_compacted   += r;
                    rows_dense_equiv += kv.size;
                    rows_min = std::min(rows_min, r);
                    rows_max = std::max(rows_max, r);
                }
                LLAMA_LOG_INFO("%s: SWA compress = %u of %d layers compacted, %u-%u rows each (dense %u), window %u, n_ubatch %u\n",
                        __func__, n_compacted, (int) kv.row_count.size(), rows_min, rows_max,
                        kv.size, hparams.n_swa, cparams.n_ubatch);
                LLAMA_LOG_INFO("%s: SWA compress = %.2fx fewer rows on compacted layers\n",
                        __func__, rows_compacted ? (double) rows_dense_equiv / (double) rows_compacted : 0.0);
            }

            if (memory_size_k + memory_size_v) {
                if (cparams.mla_attn != 0 && !cparams.flash_attn) {
                    LLAMA_LOG_INFO("%s: KV self size  = %7.2f MiB, c^KV (%s): %7.2f MiB, kv^T (%s): %7.2f MiB\n", __func__,
                            (float)(memory_size_k + memory_size_v) / (1024.0f * 1024.0f),
                            ggml_type_name(type_k), (float)memory_size_k / (1024.0f * 1024.0f),
                            ggml_type_name(type_v), (float)memory_size_v / (1024.0f * 1024.0f));
                } else if (cparams.mla_attn != 0 && cparams.flash_attn) {
                    LLAMA_LOG_INFO("%s: KV self size  = %7.2f MiB, c^KV (%s): %7.2f MiB, kv^T: not used\n", __func__,
                            (float)(memory_size_k + memory_size_v) / (1024.0f * 1024.0f),
                            ggml_type_name(type_k), (float)memory_size_k / (1024.0f * 1024.0f));
                } else if (llm_arch_is_dsv4(model->arch)) {
                    LLAMA_LOG_INFO("%s: KV self size = %7.2f MiB, K-only (%s): %7.2f MiB; independent V-cache: not used\n", __func__,
                            (float) memory_size_k / (1024.0f * 1024.0f),
                            ggml_type_name(type_k), (float) memory_size_k / (1024.0f * 1024.0f));
                } else {
                    LLAMA_LOG_INFO("%s: KV self size  = %7.2f MiB, K (%s): %7.2f MiB, V (%s): %7.2f MiB\n", __func__,
                            (float)(memory_size_k + memory_size_v) / (1024.0f * 1024.0f),
                            ggml_type_name(type_k), (float)memory_size_k / (1024.0f * 1024.0f),
                            ggml_type_name(type_v), (float)memory_size_v / (1024.0f * 1024.0f));
                }
            }
            if (memory_size_k_indexer > 0) {
                LLAMA_LOG_INFO("%s: KV self indexer size = %7.2f MiB (%s)\n", __func__, memory_size_k_indexer/1024./1024.,
                        ggml_type_name(type_k_indexer));
            }
        }

        if (ctx->kv_self.any_compacted() && cparams.mtp && !llm_arch_is_dsv4(model->arch) && model->arch != LLM_ARCH_GEMMA4) {
            LLAMA_LOG_ERROR("%s: --swa-compress is not supported together with MTP speculative decoding for this model\n", __func__);
            llama_free(ctx);
            return nullptr;
        }

        if (ctx->kv_self.any_compacted()) {
            LLAMA_LOG_INFO("%s: --swa-compress: %u rows per compacted layer "
                    "(%u sink + %u window, window %u)\n", __func__,
                    ctx->kv_self.size_swa, ctx->kv_self.sink_rows,
                    ctx->kv_self.size_swa - ctx->kv_self.sink_rows, ctx->kv_self.window_swa);
        }

        // graph outputs buffer
        {
            // resized during inference when a batch uses more outputs
            if (llama_output_reserve(*ctx, params.n_seq_max) < params.n_seq_max) {
                LLAMA_LOG_ERROR("%s: failed to reserve initial output buffer\n", __func__);
                llama_free(ctx);
                return nullptr;
            }

            LLAMA_LOG_INFO("%s: %10s  output buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buffer_name(ctx->buf_output),
                    ggml_backend_buffer_get_size(ctx->buf_output) / 1024.0 / 1024.0);
        }

        // scheduler and compute buffers
        {
            // buffer types used for the compute buffer of each backend
            std::vector<ggml_backend_buffer_type_t> backend_buft;
            for (auto * backend : ctx->backends) {
                if (ggml_backend_is_cpu(backend)) {
                    // use host buffers for the CPU backend compute buffer
                    backend_buft.push_back(llama_default_buffer_type_cpu(true));
                } else {
                    backend_buft.push_back(ggml_backend_get_default_buffer_type(backend));
                }
            }

            int n_tokens = (int)std::min(cparams.n_ctx, cparams.n_ubatch);
            if (llm_arch_is_dflash_family(model->arch)) {
                n_tokens = std::min(n_tokens, (int) model->hparams.dflash_block_size);
            }
            const size_t max_nodes = ctx->max_nodes(n_tokens, cparams.n_ctx);

            // buffer used to store the computation graph and the tensor meta data
            ctx->buf_compute_meta.resize(ggml_tensor_overhead()*max_nodes + ggml_graph_overhead_custom(max_nodes, false));

            // enabling pipeline parallelism in the scheduler increases memory usage, so it is only done when necessary
            bool pipeline_parallel =
                llama_get_device_count(*model) > 1 &&
                model->n_gpu_layers > (int)model->hparams.n_layer &&
                model->split_mode == LLAMA_SPLIT_MODE_LAYER &&
                params.offload_kqv && !model->has_tensor_overrides();
            pipeline_parallel = pipeline_parallel && params.moe_cache_size == 0;
#ifndef GGML_USE_CUDA
            // pipeline parallelism requires support for async compute and events
            // currently this is only implemented in the CUDA backend
            pipeline_parallel = false;
#endif
            ctx->sched = ggml_backend_sched_new(ctx->backends.data(), backend_buft.data(), ctx->backends.size(), max_nodes, pipeline_parallel);

            if (pipeline_parallel) {
                LLAMA_LOG_INFO("%s: pipeline parallelism enabled (n_copies=%d)\n", __func__, ggml_backend_sched_get_n_copies(ctx->sched));
            }

#ifdef GGML_NUMA_SHARD
            if (ggml_numa_shard_active() && (cparams.prefetch_experts || cparams.moe_cache_size > 0)) {
                LLAMA_LOG_ERROR("%s: --numa shard does not support expert prefetch or the MoE cache\n", __func__);
                llama_free(ctx);
                return nullptr;
            }

#endif
            llama_repack_up_gate_exps(*ctx);
#ifdef GGML_NUMA_SHARD

            // --numa shard: place the (now final) weights before building graphs
            if (!llama_numa_place_weights(ctx->model)) {
                LLAMA_LOG_ERROR("%s: NUMA shard placement of the model weights failed\n", __func__);
                llama_free(ctx);
                return nullptr;
            }
#endif

            if (cparams.moe_cache_size > 0) {
                try {
                    ctx->moe_cache = std::make_unique<llama_moe_cache>(*model, ctx->backends, backend_buft,
                            cparams.moe_cache_size, cparams.moe_cache_policy, cparams.moe_cache_cpu_share);
                    ggml_backend_sched_set_copy_callback(ctx->sched, llama_context::sched_copy_moe_cache, ctx);
                    ggml_backend_sched_set_expert_range_copy_callback(ctx->sched,
                            llama_context::sched_copy_moe_cache_expert_range,
                            ctx->moe_cache->copy_expert_range_min_tokens(), ctx);
                } catch (const std::exception & e) {
                    LLAMA_LOG_ERROR("%s: failed to initialize MoE cache: %s\n", __func__, e.what());
                    llama_free(ctx);
                    return nullptr;
                }
            }

            // build worst-case graph
            int n_past = cparams.n_ctx - n_tokens;
            llama_token token = llama_token_bos(&ctx->model); // not actually used by llama_build_graph, but required to choose between token and embedding inputs graph
            llama_batch reserve_batch = llama_batch_get_one(&token, n_tokens, n_past, 0);
            if (llm_arch_is_dsv4(ctx->model.arch) && !llama_prepare_dsv4_graph_inputs(*ctx, reserve_batch, false, true)) {
                llama_free(ctx);
                return nullptr;
            }
            ggml_cgraph * gf = llm_build_context::llama_build_graph(*ctx, reserve_batch, true, cparams.worst_graph_tokens);
            if (gf == nullptr) {
                llama_free(ctx);
                return nullptr;
            }

            // initialize scheduler with the worst-case graph
            bool gf_success = ggml_backend_sched_reserve(ctx->sched, gf);
            if (!gf_success)
            {
                if (pipeline_parallel) {
                    LLAMA_LOG_WARN("%s: compute buffer allocation failed, retrying without pipeline parallelism\n", __func__);
                    ctx->sched = ggml_backend_sched_new(ctx->backends.data(), backend_buft.data(), ctx->backends.size(), max_nodes, false);
                    if (ctx->moe_cache) {
                        ggml_backend_sched_set_copy_callback(ctx->sched, llama_context::sched_copy_moe_cache, ctx);
                        ggml_backend_sched_set_expert_range_copy_callback(ctx->sched,
                                llama_context::sched_copy_moe_cache_expert_range,
                                ctx->moe_cache->copy_expert_range_min_tokens(), ctx);
                    }
                    gf_success = ggml_backend_sched_reserve(ctx->sched, gf);
                }
                if (!gf_success) {
                    LLAMA_LOG_ERROR("%s: failed to allocate compute buffers\n", __func__);
                    llama_free(ctx);
                    return nullptr;
                }
            }

            if (model->hparams.nemochonk_gdp_householder_count > 0 && cparams.mtp_op_type == MTP_OP_NONE &&
                    cparams.n_seq_max > 1 && n_tokens > 1) {
                const int n_seqs = std::min(n_tokens, (int) cparams.n_seq_max);
                llama_batch batch = llama_batch_init(n_seqs, 0, 1);
                batch.n_tokens = n_seqs;
                for (int i = 0; i < n_seqs; ++i) {
                    batch.pos[i] = n_past;
                    batch.n_seq_id[i] = 1;
                    batch.seq_id[i][0] = i;
                }
                gf = llm_build_context::llama_build_graph(*ctx, batch, true, cparams.worst_graph_tokens);
                llama_batch_free(batch);
                if (!gf || !ggml_backend_sched_reserve(ctx->sched, gf)) {
                    LLAMA_LOG_ERROR("%s: failed to reserve the multi-sequence graph\n", __func__);
                    llama_free(ctx);
                    return nullptr;
                }
            }

            for (size_t i = 0; i < ctx->backends.size(); i++) {
                ggml_backend_t backend = ctx->backends[i];
                ggml_backend_buffer_type_t buft = backend_buft[i];
                size_t size = ggml_backend_sched_get_buffer_size(ctx->sched, backend);
                if (size > 1) {
                    LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                            ggml_backend_buft_name(buft),
                            size / 1024.0 / 1024.0);
                }
            }

            // note: the number of splits during measure is higher than during inference due to the kv shift
            int n_splits = ggml_backend_sched_get_n_splits(ctx->sched);
            LLAMA_LOG_INFO("%s: graph nodes  = %d\n", __func__, gf->n_nodes);
            LLAMA_LOG_INFO("%s: graph splits = %d\n", __func__, n_splits);
        }
    }

    if (params.offload_policy) {
        const std::vector<std::pair<int, int>>& policy = *(const std::vector<std::pair<int, int>>*)params.offload_policy;
        for (auto [op, on_off] : policy) {
            if (op < 0 || op >= int(GGML_OP_COUNT)) {
                LLAMA_LOG_INFO("XXXXXXXXXXXXXXXXXXXXX Setting offload policy for all ops to %s\n", on_off ? "ON" : "OFF");
            } else {
                LLAMA_LOG_INFO("XXXXXXXXXXXXXXXXXXXXX Setting offload policy for op %s to %s\n",
                        ggml_op_name(ggml_op(op)), on_off ? "ON" : "OFF");
            }
            llama_set_op_offload(*ctx, op, on_off);
        }
    }

    if (params.only_active_experts) {
        LLAMA_LOG_INFO("%s: enabling only_active_experts scheduling\n", __func__);
        ggml_backend_sched_set_only_active_experts(ctx->sched, true);
    }
    if (params.prefetch_experts) {
        LLAMA_LOG_INFO("%s: enabling MoE expert read-ahead (prefetch_experts), %s\n", __func__,
                ggml_backend_prefetch_init(params.prefetch_experts_threads) ? "threaded populate engine" : "madvise fallback");
        for (const auto & mapping : model->mappings) {
            ggml_backend_prefetch_register_mapping(mapping->addr(), mapping->size());
        }
    }
    if (model->split_mode == LLAMA_SPLIT_MODE_GRAPH && (!model->has_tensor_overrides() || cparams.split_mode_graph_scheduling)) {
        ggml_backend_sched_set_split_mode_graph(ctx->sched, true, cparams.scheduler_async);
        ggml_backend_sched_set_max_extra_alloc(ctx->sched, params.max_extra_alloc);
        if (model->has_tensor_overrides() && cparams.split_mode_graph_scheduling) {
            LLAMA_LOG_INFO("XXXXXXXX Split Mode Graph Scheduling is FORCED despite tensor overrides due to user choice.\n");
            LLAMA_LOG_INFO("XXXXXXXX It may or might NOT infer properly due to unsupported combinations between SMGS and every possible tensor overrides.\n");
        }
    }

    if (cparams.mtp && (hparams.nextn_predict_layers > 0 || llm_arch_is_dsv4(model->arch))) {
        const auto n_batch = cparams.n_batch;
        const auto n_vocab = hparams.n_vocab;
        const auto n_embd  = llama_output_embd_width(*ctx);

        // MTP prefill needs n_batch hidden-state rows. Start with enough logits rows
        // for the active sequences; llama_output_reserve() grows this on demand.
        const size_t logits_size = n_vocab*std::max<size_t>(cparams.n_seq_max, 1);
        const size_t embd_size   = n_embd*n_batch;

        if (ctx->output_ids.empty()) {
            // init, never resized afterwards
            ctx->output_ids.resize(n_batch);
        }

        const size_t prev_size = ctx->buf_output ? ggml_backend_buffer_get_size(ctx->buf_output) : 0;
        const size_t new_size  = (logits_size + embd_size) * sizeof(float);

        // alloc only when more than the current capacity is required
        if (!ctx->buf_output || prev_size < new_size) {
            if (ctx->buf_output) {
                ggml_backend_buffer_free(ctx->buf_output);
                ctx->buf_output = nullptr;
                ctx->logits = nullptr;
                ctx->embd = nullptr;
            }

            ctx->buf_output = ggml_backend_buft_alloc_buffer(llama_default_buffer_type_cpu(true), new_size);
            if (ctx->buf_output == nullptr) {
                LLAMA_LOG_ERROR("%s: failed to allocate output buffer of size %.2f MiB\n", __func__, new_size / (1024.0 * 1024.0));
            }
        }
    }

    return ctx;
}

void llama_free(struct llama_context * ctx) {
    delete ctx;
}

bool llama_supports_ctx_shift(const struct llama_context * ctx) {
    return ctx != nullptr && get_can_shift(*ctx);
}

const struct llama_vocab* llama_model_get_vocab(const struct llama_model* model) {
    return &model->vocab;
}

const struct llama_model * llama_get_model(const struct llama_context * ctx) {
    return &ctx->model;
}

struct llama_memory_rows {
    std::vector<llama_memory_row> rows;
    std::vector<ggml_backend_buffer_type_t> bufts;
    size_t i_host = 0;

    llama_memory_row & add(const char * name, ggml_backend_buffer_type_t buft, bool is_device) {
        llama_memory_row row = {};
        snprintf(row.name, sizeof(row.name), "%s", name);
        row.is_device = is_device;
        rows.push_back(row);
        bufts.push_back(buft);
        return rows.back();
    }

    std::vector<ggml_backend_buffer_t> seen;

    void add_model_buffer(ggml_backend_buffer_t buf) {
        if (!buf) {
            return;
        }
        for (size_t i = 0; i < seen.size(); ++i) {
            if (seen[i] == buf) {
                return;
            }
        }
        seen.push_back(buf);
        find(ggml_backend_buffer_get_type(buf)).model += ggml_backend_buffer_get_size(buf);
    }

    void add_context_buffer(ggml_backend_buffer_t buf) {
        if (buf) {
            find(ggml_backend_buffer_get_type(buf)).context += ggml_backend_buffer_get_size(buf);
        }
    }

    llama_memory_row & find(ggml_backend_buffer_type_t buft) {
        for (size_t i = 0; i < i_host; ++i) {
            if (bufts[i] == buft) {
                return rows[i];
            }
        }
        if (ggml_backend_buft_is_host(buft)) {
            return rows[i_host];
        }
        for (size_t i = i_host + 1; i < rows.size(); ++i) {
            if (bufts[i] == buft) {
                return rows[i];
            }
        }
        return add(ggml_backend_buft_name(buft), buft, false);
    }
};

static void llama_memory_add_checkpoint(llama_memory_rows & res, const llama_kv_cache::gpu_checkpoint & ckpt) {
    const std::vector<ggml_backend_buffer_t> * bufs[] = { &ckpt.shadow_bufs, &ckpt.per_step_bufs, &ckpt.dsv4_shadow_bufs, &ckpt.dsv4_per_step_shadow_bufs };
    for (const std::vector<ggml_backend_buffer_t> * list : bufs) {
        for (ggml_backend_buffer_t buf : *list) {
            res.add_context_buffer(buf);
        }
    }
}

static void llama_memory_add_context(llama_memory_rows & res, const llama_context * ctx) {
    const llama_model & model = ctx->model;
    const ggml_backend_buffer_type_t cpu_buft = llama_default_buffer_type_cpu(true);

    for (size_t i = 0; i < model.bufs.size(); ++i) {
        res.add_model_buffer(model.bufs[i]);
    }
    for (size_t i = 0; i < model.layers.size(); ++i) {
        const llama_layer & l = model.layers[i];
        const std::shared_ptr<ggml_tensor> * derived[] = { &l.computed_wk_b, &l.computed_wk_b_pp, &l.computed_wv_b, &l.computed_wkv_b };
        for (int j = 0; j < 4; ++j) {
            if (*derived[j]) {
                res.add_model_buffer((*derived[j])->buffer);
            }
        }
        // The MLA loader sizes these to the device count and leaves a null entry for a device with no split.
        const std::vector<std::shared_ptr<ggml_tensor>> * replicas[] = { &l.computed_wk_b_replicas, &l.computed_wk_b_pp_replicas, &l.computed_wv_b_replicas };
        for (int j = 0; j < 3; ++j) {
            for (const std::shared_ptr<ggml_tensor> & t : *replicas[j]) {
                if (t) {
                    res.add_model_buffer(t->buffer);
                }
            }
        }
    }
    for (size_t i = 0; i < ctx->kv_self.bufs.size(); ++i) {
        res.find(ggml_backend_buffer_get_type(ctx->kv_self.bufs[i])).context += ggml_backend_buffer_get_size(ctx->kv_self.bufs[i]);
    }
    if (ctx->buf_output) {
        res.find(ggml_backend_buffer_get_type(ctx->buf_output)).context += ggml_backend_buffer_get_size(ctx->buf_output);
    }
    for (ggml_backend_buffer_t buf : ctx->dsv4.cache.cache_bufs) {
        res.add_context_buffer(buf);
    }
    for (ggml_backend_buffer_t buf : ctx->dflash.kv.cache_bufs) {
        res.add_context_buffer(buf);
    }
    if (ctx->moe_cache) {
        for (const auto & [buft, size] : ctx->moe_cache->memory_breakdown()) {
            res.find(buft).context += size;
        }
    }
    llama_memory_add_checkpoint(res, ctx->kv_self.ckpt);
    for (const std::unique_ptr<llama_kv_cache::gpu_checkpoint> & ckpt : ctx->kv_self.ckpt_rewind_pool) {
        llama_memory_add_checkpoint(res, *ckpt);
    }
    const ggml_backend_sched_t scheds[] = { ctx->sched, ctx->dflash.kv.cache_sched };
    for (ggml_backend_sched_t sched : scheds) {
        if (!sched) {
            continue;
        }
        for (size_t i = 0; i < ctx->backends.size(); ++i) {
            ggml_backend_t backend = ctx->backends[i];
            ggml_backend_buffer_type_t buft = ggml_backend_is_cpu(backend) ? cpu_buft : ggml_backend_get_default_buffer_type(backend);
            const size_t size = ggml_backend_sched_get_buffer_size(sched, backend);
            if (size > 1) {
                res.find(buft).compute += size;
            }
        }
    }
}

int32_t llama_memory_breakdown(
        const struct llama_context * const * ctxs,
                               int32_t   n_ctxs,
        const struct llama_memory_buft * mmproj,
                               int32_t   n_mmproj,
              struct llama_memory_row * rows,
                               int32_t   n_rows) {
    std::vector<const llama_context *> unique;
    for (int32_t i = 0; i < n_ctxs; ++i) {
        if (ctxs[i] && std::find(unique.begin(), unique.end(), ctxs[i]) == unique.end()) {
            unique.push_back(ctxs[i]);
        }
    }

    llama_memory_rows res;
    const ggml_backend_buffer_type_t cpu_buft = llama_default_buffer_type_cpu(true);
    for (const llama_context * ctx : unique) {
        const llama_model & model = ctx->model;
        for (size_t i = 0; i < model.devices.size(); ++i) {
            ggml_backend_buffer_type_t buft = llama_default_buffer_type_offload(model, model.devices[i]);
            if (buft == cpu_buft || buft == ggml_backend_cpu_buffer_type() ||
                std::find(res.bufts.begin(), res.bufts.end(), buft) != res.bufts.end()) {
                continue;
            }
            llama_memory_row & row = res.add(ggml_backend_buft_name(buft), buft, true);
            llama_get_device_memory_info(model, model.devices[i], row.free, row.total);
        }
    }
    res.i_host = res.rows.size();
    res.add("Host", nullptr, false);

    for (const llama_context * ctx : unique) {
        llama_memory_add_context(res, ctx);
    }
    for (int32_t i = 0; i < n_mmproj; ++i) {
        if (mmproj[i].size > 0) {
            res.find(mmproj[i].buft).mmproj += mmproj[i].size;
        }
    }

    for (int32_t i = 0; i < n_rows && i < (int32_t) res.rows.size(); ++i) {
        rows[i] = res.rows[i];
    }
    return (int32_t) res.rows.size();
}

const struct llama_vocab * llama_get_vocab(const struct llama_context * ctx) {
    return &ctx->model.vocab;
}

uint32_t llama_n_ctx(const struct llama_context * ctx) {
    return ctx->cparams.n_ctx;
}

uint32_t llama_n_batch(const struct llama_context * ctx) {
    return ctx->cparams.n_batch;
}

uint32_t llama_n_ubatch(const struct llama_context * ctx) {
    return ctx->cparams.n_ubatch;
}

uint32_t llama_n_seq_max(const struct llama_context * ctx) {
    return ctx->kv_self.size;
}

enum llama_vocab_type llama_vocab_type(const struct llama_vocab * vocab) {
    return vocab->get_type();
}

const struct llama_vocab* llama_get_model_vocab(const struct llama_model* model) {
    return &model->vocab;
}

enum llama_rope_type llama_rope_type(const struct llama_model * model) {
    switch (model->arch) {
        // these models do not use RoPE
        case LLM_ARCH_NEMOCHONK:
        case LLM_ARCH_DORY2:
        case LLM_ARCH_GPT2:
        case LLM_ARCH_GPTJ:
        case LLM_ARCH_MPT:
        case LLM_ARCH_REFACT:
        case LLM_ARCH_BLOOM:
        case LLM_ARCH_MAMBA:
        case LLM_ARCH_NEMOTRON_H:
        case LLM_ARCH_NEMOTRON_H_MOE:
        case LLM_ARCH_JINA_BERT_V2:
        case LLM_ARCH_T5:
        case LLM_ARCH_T5ENCODER:
        case LLM_ARCH_JAIS:
        case LLM_ARCH_KIMI_K3:
        case LLM_ARCH_GLM5NEXT:
        case LLM_ARCH_GLM5NEXT_DASHED:
        case LLM_ARCH_RAON1_NANO:
        case LLM_ARCH_RAON1:
        case LLM_ARCH_INKLING2_LOOP:
            return LLAMA_ROPE_TYPE_NONE;

        // use what we call a normal RoPE, operating on pairs of consecutive head values
        case LLM_ARCH_LLAMA:
        case LLM_ARCH_NANBEIGE:
        case LLM_ARCH_DECI:
        case LLM_ARCH_LLAMA4:
        case LLM_ARCH_BAICHUAN:
        case LLM_ARCH_STARCODER:
        case LLM_ARCH_PLAMO:
        case LLM_ARCH_INTERNLM2:
        case LLM_ARCH_MINICPM:
        case LLM_ARCH_XVERSE:
        case LLM_ARCH_COMMAND_R:
        case LLM_ARCH_OLMO:
        case LLM_ARCH_ARCTIC:
        case LLM_ARCH_DEEPSEEK2:
        case LLM_ARCH_DEEPSEEK4:
        case LLM_ARCH_XING4_0:
        case LLM_ARCH_DEEPSEEK41:
        case LLM_ARCH_CHATGLM:
        case LLM_ARCH_GRANITE:
        case LLM_ARCH_GRANITE_MOE:
        case LLM_ARCH_COHERE2:
        case LLM_ARCH_COHERE2_MOE:
        case LLM_ARCH_ERNIE4_5:
        case LLM_ARCH_ERNIE4_5_MOE:
        case LLM_ARCH_SMOLLM3:
        case LLM_ARCH_MISTRAL3:
        case LLM_ARCH_GLM_DSA:
        case LLM_ARCH_MISTRAL4:
        case LLM_ARCH_MUSE_GLIMMER:
            return LLAMA_ROPE_TYPE_NORM;

        case LLM_ARCH_DFLASH:
            return model->hparams.dflash_dsv4 ? LLAMA_ROPE_TYPE_NORM : LLAMA_ROPE_TYPE_NEOX;

        case LLM_ARCH_GLM4:
        case LLM_ARCH_BAILINGMOE3:
            // VL files carry mrope sections; text-only files keep NORM rope
            return model->hparams.use_mrope() ? LLAMA_ROPE_TYPE_MROPE : LLAMA_ROPE_TYPE_NORM;

        // the pairs of head values are offset by n_rot/2
        case LLM_ARCH_OPENPANGU: // rope_interleave=false -> rotate_half (Infer: is_neox_style = not rope_interleave)
        case LLM_ARCH_FALCON:
        case LLM_ARCH_GROK:
        case LLM_ARCH_DBRX:
        case LLM_ARCH_BERT:
        case LLM_ARCH_NOMIC_BERT:
        case LLM_ARCH_STABLELM:
        case LLM_ARCH_GLM4_MOE:
        case LLM_ARCH_BITNET:
        case LLM_ARCH_BITNET_25:
        case LLM_ARCH_BITNET_B158:
        case LLM_ARCH_QWEN:
        case LLM_ARCH_QWEN2:
        case LLM_ARCH_QWEN2MOE:
        case LLM_ARCH_QWEN3:
        case LLM_ARCH_QWEN3MOE:
        case LLM_ARCH_RICURSIVE:
        case LLM_ARCH_FLINT:
        case LLM_ARCH_MELLUM:
        case LLM_ARCH_MAPLE:
        case LLM_ARCH_QWEN3NEXT:
        case LLM_ARCH_MINICPM5_MOE:   // NEOX (HF layout, no permutation)
        case LLM_ARCH_PHI2:
        case LLM_ARCH_PHI3:
        case LLM_ARCH_GEMMA:
        case LLM_ARCH_GEMMA2:
        case LLM_ARCH_GEMMA3:
        case LLM_ARCH_STARCODER2:
        case LLM_ARCH_OPENELM:
        case LLM_ARCH_GPTNEOX:
        case LLM_ARCH_CODESHELL:
        case LLM_ARCH_ORION:
        case LLM_ARCH_DOTS1:
        case LLM_ARCH_HUNYUAN_MOE:
        case LLM_ARCH_HY_V3:
        case LLM_ARCH_OPENAI_MOE:
        case LLM_ARCH_BAILINGMOE2:
        case LLM_ARCH_MINIMAX_M2:
        case LLM_ARCH_MINIMAX_M3:
        case LLM_ARCH_MIMO2:
        case LLM_ARCH_SEED_OSS:
        case LLM_ARCH_STEP5:
        case LLM_ARCH_STEP35:
        case LLM_ARCH_LAGUNA:
        case LLM_ARCH_GEMMA4:
        case LLM_ARCH_GEMMA4_MTP:
        case LLM_ARCH_DFLASH_DRAFT:
        case LLM_ARCH_DFLASH2:
        case LLM_ARCH_K2_HORIZON:   // NEOX, per the IFM fork that implements this arch
        case LLM_ARCH_GEMMA4_ASSISTANT:
        case LLM_ARCH_LFM2:
        case LLM_ARCH_LFM2MOE:
        case LLM_ARCH_LFM3:
        case LLM_ARCH_SPARK2_5:
        case LLM_ARCH_DORY:
            return LLAMA_ROPE_TYPE_NEOX;

        case LLM_ARCH_QWEN2VL:
            return LLAMA_ROPE_TYPE_MROPE;

        case LLM_ARCH_QWEN3VL:
        case LLM_ARCH_QWEN3VLMOE:
        case LLM_ARCH_QWEN35MOE:
        case LLM_ARCH_QWEN35:
        case LLM_ARCH_SENSENOVA_LOOP:
        case LLM_ARCH_QWEN4EXP:
            return LLAMA_ROPE_TYPE_IMROPE;

        // all model arches should be listed explicitly here
        case LLM_ARCH_UNKNOWN:
            GGML_ABORT("unknown architecture");
    }

    return LLAMA_ROPE_TYPE_NONE;
}

enum llama_pooling_type llama_pooling_type(const struct llama_context * ctx) {
    return ctx->cparams.pooling_type;
}

int32_t llama_n_vocab(const struct llama_model * model) {
    return model->hparams.n_vocab;
}

int32_t llama_n_ctx_train(const struct llama_model * model) {
    return model->hparams.n_ctx_train;
}

int32_t llama_model_n_embd(const struct llama_model * model) {
    return model->hparams.n_embd;
}

int32_t llama_model_n_embd_inp(const llama_model* model) {
    return model->hparams.n_embd_inp();
}

int32_t llama_n_layer(const struct llama_model * model) {
    return model->hparams.n_layer;
}

float llama_rope_freq_scale_train(const struct llama_model * model) {
    return model->hparams.rope_freq_scale_train;
}

bool llama_model_fp8_w8a8(const struct llama_model * model) {
    return model->fp8_w8a8;
}

int32_t llama_model_meta_val_str(const struct llama_model * model, const char * key, char * buf, size_t buf_size) {
    const auto & it = model->gguf_kv.find(key);
    if (it == model->gguf_kv.end()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    return snprintf(buf, buf_size, "%s", it->second.c_str());
}

int32_t llama_model_meta_count(const struct llama_model * model) {
    return (int)model->gguf_kv.size();
}

int32_t llama_model_meta_key_by_index(const struct llama_model * model, int i, char * buf, size_t buf_size) {
    if (i < 0 || i >= (int)model->gguf_kv.size()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    auto it = model->gguf_kv.begin();
    std::advance(it, i);
    return snprintf(buf, buf_size, "%s", it->first.c_str());
}

int32_t llama_model_meta_val_str_by_index(const struct llama_model * model, int32_t i, char * buf, size_t buf_size) {
    if (i < 0 || i >= (int)model->gguf_kv.size()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    auto it = model->gguf_kv.begin();
    std::advance(it, i);
    return snprintf(buf, buf_size, "%s", it->second.c_str());
}

int32_t llama_model_desc(const struct llama_model * model, char * buf, size_t buf_size) {
    return snprintf(buf, buf_size, "%s %s %s",
            llama_model_arch_name(model->arch),
            llama_model_type_name(model->type),
            llama_model_ftype_name(model->ftype).c_str());
}

uint64_t llama_model_size(const struct llama_model * model) {
    uint64_t size = 0;
    for (const auto & it : model->tensors_by_name) {
        if (it.second->view_src) continue;
        size += ggml_nbytes(it.second);
    }
    return size;
}

const char* llama_model_chat_template(const struct llama_model* model, const char* name) {
    const auto key = name ? LLM_KV(model->arch, name)(LLM_KV_TOKENIZER_CHAT_TEMPLATE)
        : LLM_KV(model->arch)(LLM_KV_TOKENIZER_CHAT_TEMPLATE);
    const auto& it = model->gguf_kv.find(key);
    if (it == model->gguf_kv.end()) {
        // one-off fix for very popular models (so we are not flooded with issues)
        // do not extend this list unless absolutely necessary
        // Mistral-Small-2503 does not have built-in chat template
        llama_vocab_pre_type pre_type = model->vocab.get_pre_type();
        if (!name && pre_type == LLAMA_VOCAB_PRE_TYPE_TEKKEN && model->layers.size() == 40) {
            return "mistral-v7-tekken";
        }

        return nullptr;
    }
    return it->second.c_str();
}

uint64_t llama_model_n_params(const struct llama_model * model) {
    uint64_t nparams = 0;
    for (const auto & it : model->tensors_by_name) {
        if (it.second->view_src) continue;
        nparams += ggml_nelements(it.second);
    }
    return nparams;
}

struct ggml_tensor * llama_get_model_tensor(struct llama_model * model, const char * name) {
    auto it = std::find_if(model->tensors_by_name.begin(), model->tensors_by_name.end(),
            [name](const std::pair<std::string, struct ggml_tensor *> & it) {
                return it.first == name;
            });
    if (it == model->tensors_by_name.end()) {
        return nullptr;
    }
    return it->second;
}

bool llama_model_has_encoder(const struct llama_model * model) {
    switch (model->arch) {
        case LLM_ARCH_T5:        return true;
        case LLM_ARCH_T5ENCODER: return true;
        default:                 return false;
    }
}

bool llama_model_has_decoder(const struct llama_model * model) {
    switch (model->arch) {
        case LLM_ARCH_T5ENCODER: return false;
        default:                 return true;
    }
}

llama_token llama_model_decoder_start_token(const struct llama_model * model) {
    return model->hparams.dec_start_token_id;
}

static bool llama_control_vector_init(struct llama_control_vector & cvec, const llama_model & model) {
    GGML_ASSERT(cvec.tensors.empty());
    GGML_ASSERT(cvec.ctxs.empty());
    GGML_ASSERT(cvec.bufs.empty());

    const int n_layer = model.hparams.n_layer;

    // split mode graph: one more copy of every layer on each device, so apply_to can
    // steer a device's partial before the reduce (see llama_control_vector::apply_to_reduce)
    std::vector<ggml_backend_buffer_type_t> dev_buft;
    if (model.split_mode == LLAMA_SPLIT_MODE_GRAPH && model.splits.size() > 1) {
        for (size_t id = 0; id < model.splits.size(); ++id) {
            dev_buft.push_back(llama_default_buffer_type_offload(model, model.devices[id]));
        }
    }

    // count tensors per buffer type
    std::map<ggml_backend_buffer_type_t, int> buft_tensor_count;
    for (int64_t i = 0; i < n_layer; i++) {
        buft_tensor_count[model.buft_layer[i].buft]++;
    }
    for (auto buft : dev_buft) {
        buft_tensor_count[buft] += n_layer;
    }

    // allocate contexts
    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
    for (auto & it : buft_tensor_count) {
        int n_tensors = it.second;
        struct ggml_init_params params = {
            /*.mem_size   =*/ n_tensors * ggml_tensor_overhead(),
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
        };
        ggml_context * ctx = ggml_init(params);
        if (!ctx) {
            LLAMA_LOG_ERROR("%s: failed to allocate context for control vector\n", __func__);
            return 1;
        }
        ctx_map[it.first] = ctx;
    }

    // make tensors
    cvec.tensors.reserve(n_layer);
    cvec.tensors.push_back(nullptr); // there's never a tensor for layer 0
    for (int il = 1; il < n_layer; il++) {
        struct ggml_context * ctx = ctx_map.at(model.buft_layer[il].buft);
        ggml_tensor * tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, model.hparams.n_embd);
        cvec.tensors.push_back(tensor);
    }
    if (!dev_buft.empty()) {
        cvec.dev_tensors.assign(n_layer, std::vector<ggml_tensor *>(dev_buft.size(), nullptr));
        for (int il = 1; il < n_layer; il++) {
            for (size_t id = 0; id < dev_buft.size(); ++id) {
                cvec.dev_tensors[il][id] = ggml_new_tensor_1d(ctx_map.at(dev_buft[id]), GGML_TYPE_F32, model.hparams.n_embd);
            }
        }
    }

    // allocate tensors / buffers and zero
    cvec.ctxs.reserve(ctx_map.size());
    cvec.bufs.reserve(ctx_map.size());
    for (auto it : ctx_map) {
        ggml_backend_buffer_type_t buft = it.first;
        ggml_context * ctx = it.second;
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (!buf) {
            LLAMA_LOG_ERROR("%s: failed to allocate buffer for control vector\n", __func__);
            return false;
        }
        ggml_backend_buffer_clear(buf, 0);
        cvec.ctxs.push_back(ctx);
        cvec.bufs.push_back(buf);
    }

    return true;
}

int32_t llama_control_vector_apply(struct llama_context * lctx, const float * data, size_t len, int32_t n_embd, int32_t il_start, int32_t il_end) {
    const llama_model & model = lctx->model;
    llama_control_vector & cvec = lctx->cvec;

    if (data == nullptr) {
        // disable the current control vector (but leave allocated for later)
        cvec.layer_start = -1;
        cvec.layer_end   = -1;
        return 0;
    }

    if (n_embd != (int) model.hparams.n_embd) {
        LLAMA_LOG_ERROR("%s: control vector n_embd does not match model\n", __func__);
        return 1;
    }

    if (cvec.tensors.empty()) {
        if (!llama_control_vector_init(cvec, model)) {
            return 1;
        }
    }

    cvec.layer_start = il_start;
    cvec.layer_end   = il_end;

    for (size_t il = 1; il < model.hparams.n_layer; il++) {
        assert(cvec.tensors[il] != nullptr);

        const size_t off = n_embd * (il - 1); // buffer doesn't have data for layer 0, since it's never present
        if (off + n_embd <= len) {
            ggml_backend_tensor_set(cvec.tensors[il], data + off, 0, n_embd * ggml_element_size(cvec.tensors[il]));
            if (il < cvec.dev_tensors.size()) {
                for (ggml_tensor * t : cvec.dev_tensors[il]) {
                    ggml_backend_tensor_set(t, data + off, 0, n_embd * ggml_element_size(t));
                }
            }
        }
    }

    return 0;
}

struct llama_kv_cache_view llama_kv_cache_view_init(const struct llama_context * ctx, int32_t n_seq_max) {
    struct llama_kv_cache_view result = {
        /*.n_cells            = */ 0,
        /*.n_seq_max          = */ n_seq_max,
        /*.token_count        = */ 0,
        /*.used_cells         = */ llama_get_kv_cache_used_cells(ctx),
        /*.max_contiguous     = */ 0,
        /*.max_contiguous_idx = */ -1,
        /*.cells              = */ nullptr,
        /*.cells_sequences    = */ nullptr,
    };
    return result;
}

void llama_kv_cache_view_free(struct llama_kv_cache_view * view) {
    if (view->cells != nullptr) {
        free(view->cells);
        view->cells = nullptr;
    }
    if (view->cells_sequences != nullptr) {
        free(view->cells_sequences);
        view->cells_sequences = nullptr;
    }
}

void llama_kv_cache_view_update(const struct llama_context * ctx, struct llama_kv_cache_view * view) {
    if (uint32_t(view->n_cells) < ctx->kv_self.size || view->cells == nullptr) {
        view->n_cells = int32_t(ctx->kv_self.size);
        void * p = realloc(view->cells, sizeof(struct llama_kv_cache_view_cell) * view->n_cells);
        GGML_ASSERT(p != nullptr && "Failed to alloc kv_cache_view cells");
        view->cells = (struct llama_kv_cache_view_cell *)p;
        p = realloc(view->cells_sequences, sizeof(llama_seq_id) * view->n_seq_max * view->n_cells);
        GGML_ASSERT(p != nullptr && "Failed to alloc kv_cache_view cells sequences");
        view->cells_sequences = (llama_seq_id *)p;
    }

    const std::vector<llama_kv_cell> & kv_cells = ctx->kv_self.cells;
    llama_kv_cache_view_cell * c_curr = view->cells;
    llama_seq_id * cs_curr = view->cells_sequences;
    int32_t used_cells = 0;
    int32_t token_count = 0;
    int32_t curr_contig_idx = -1;
    uint32_t max_contig = 0;
    int32_t max_contig_idx = -1;

    for (int32_t i = 0; i < int32_t(ctx->kv_self.size); i++, c_curr++, cs_curr += view->n_seq_max) {
        const size_t curr_size = kv_cells[i].seq_id.size();
        token_count += curr_size;
        c_curr->pos = kv_cells[i].pos + kv_cells[i].delta;

        if (curr_size > 0) {
            if (curr_contig_idx >= 0 && uint32_t(i - curr_contig_idx) > max_contig) {
                max_contig = i - curr_contig_idx;
                max_contig_idx = curr_contig_idx;
            }
            curr_contig_idx = -1;
        } else if (curr_contig_idx < 0) {
            curr_contig_idx = i;
        }

        int seq_idx = 0;
        for (const llama_seq_id it : kv_cells[i].seq_id) {
            if (seq_idx >= view->n_seq_max) {
                break;
            }
            cs_curr[seq_idx] = it;
            seq_idx++;
        }
        if (seq_idx != 0) {
            used_cells++;
        }
        for (; seq_idx < view->n_seq_max; seq_idx++) {
            cs_curr[seq_idx] = -1;
        }
    }
    if (curr_contig_idx >= 0 && kv_cells.size() - curr_contig_idx > max_contig) {
        max_contig_idx = curr_contig_idx;
        max_contig = kv_cells.size() - curr_contig_idx;
    }
    view->max_contiguous = max_contig;
    view->max_contiguous_idx = max_contig_idx;
    view->token_count = token_count;
    view->used_cells = used_cells;
    if (uint32_t(used_cells) != ctx->kv_self.used) {
        LLAMA_LOG_ERROR("%s: used cells mismatch. kv_cache says %d but we calculated %d\n",
            __func__, ctx->kv_self.used, used_cells);
    }
}

int32_t llama_get_kv_cache_token_count(const struct llama_context * ctx) {
    int result = 0;

    for (uint32_t i = 0; i < ctx->kv_self.size; i++) {
        result += ctx->kv_self.cells[i].seq_id.size();
    }

    return result;
}

int32_t llama_get_kv_cache_used_cells(const struct llama_context * ctx) {
    return ctx->kv_self.used;
}

void llama_kv_cache_clear(struct llama_context * ctx) {
    llama_kv_cache_clear(ctx->kv_self);
    llama_reset_dsv4_state(ctx);
}

// Unified speculative-checkpoint
static bool alloc_conv_windows(llama_kv_cache & kv, int history, int max_tokens) {
    auto & ckpt = kv.ckpt;
    std::map<ggml_backend_buffer_type_t, std::vector<int>> layers;
    for (int il = 0; il < (int) kv.s_l.size(); ++il) {
        if (auto state = kv.s_l[il]) {
            layers[ggml_backend_buffer_get_type(state->buffer)].push_back(il);
        }
    }

    ckpt.conv_windows.resize(kv.s_l.size());
    for (const auto & [buft, visits] : layers) {
        ggml_context_ptr ctx(ggml_init({visits.size() * ggml_tensor_overhead(), nullptr, true}));
        for (int il : visits) {
            auto state = kv.s_l[il];
            auto window = ggml_new_tensor_3d(ctx.get(), state->type, history + max_tokens, state->ne[0] / history, state->ne[1]);
            ggml_format_name(window, "conv_window_l%d", il);
            ckpt.conv_windows[il] = window;
        }
        auto buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft);
        if (!buf) {
            ckpt.release_per_step();
            return false;
        }
        ckpt.per_step_bufs.push_back(buf);
        ckpt.per_step_ctxs.push_back(ctx.release());
    }
    ckpt.per_step_max_allocated = max_tokens;
    return true;
}

static bool spec_ckpt_try_per_step(llama_kv_cache & kv, const llama_model & model, ggml_backend_sched_t sched, llama_ckpt_data ckpt_type, int max_tokens, int n_threads) {
    if (model.arch == LLM_ARCH_INKLING2_LOOP || model.arch == LLM_ARCH_LFM2) {
        return ckpt_type.type == LLAMA_CHECKPOINT_SPEC && kv.checkpoint_alloc_shadows(ckpt_type) &&
            alloc_conv_windows(kv, model.hparams.n_shortconv_l_cache - 1, max_tokens);
    }
    // openPangu carries only a conv state and LFM2MOE and LFM3 a short-conv state (no SSM
    // term); the per-step path would divide by zero (ssm_dt_rank == 0), decline
    if (model.arch == LLM_ARCH_OPENPANGU || model.arch == LLM_ARCH_LFM2MOE || model.arch == LLM_ARCH_LFM3) {
        kv.save_per_step_ssm = false;
        return false;
    }

    // The standard Mamba-2 layout (Nemotron-H) keeps the rolling conv window in the k-side cache,
    // not packed in front of the SSM state in s_l, which is the layout the per-step snapshots
    // assume: restoring one would write the conv block into the front of the SSM state and leave
    // the window itself untouched. Decline so the chain falls through to a state path that
    // handles the two caches separately.
    if (!model.hparams.use_qnext_state_layout && model.hparams.n_embd_k_s() > 0) {
        kv.save_per_step_ssm = false;
        return false;
    }


    // Split recurrent tensors are supported as long as each layer exposes
    // concrete backend buffers for the per-step tensors. CPU-only and mixed
    // CPU/GPU recurrent placement are also allowed.
    bool has_gpu = false;
    bool has_cpu = false;
    for (const auto * sl : kv.s_l) {
        if (!sl) continue;
        if (sl->extra) {
            has_gpu = true;
            continue;
        }
        if (sl->buffer && !ggml_backend_buffer_is_host(sl->buffer)) {
            has_gpu = true;
        } else if (sl->buffer) {
            has_cpu = true;
        }
    }
    if (!has_gpu && !has_cpu) {
        kv.save_per_step_ssm = false;
        return false;
    }


    if (!kv.per_step_alloc(model, sched, max_tokens, n_threads)) {
        kv.save_per_step_ssm = false;
        return false;
    }
    if (model.arch != LLM_ARCH_QWEN4EXP && !kv.checkpoint_alloc_shadows(ckpt_type, true)) {
        LLAMA_LOG_ERROR("%s: failed to allocate conv-state shadow buffers for per-step checkpoints\n", __func__);
        kv.save_per_step_ssm = false;
        return false;
    }

    return true;
}

static size_t llama_spec_ckpt_cpu_state_reserve(llama_context * ctx, llama_seq_id seq_id) {
    const auto & kv_self = ctx->kv_self;
    const auto & hparams = ctx->model.hparams;

    if (ctx->model.arch == LLM_ARCH_OPENPANGU) {
        return llama_state_seq_get_size(ctx, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    }

    size_t size = sizeof(uint32_t); // cell_count

    if (seq_id >= 0 && llama_kv_qnext_seq_id_in_range(kv_self, seq_id) && (uint32_t) seq_id < kv_self.size) {
        size += sizeof(llama_pos);
        size += sizeof(uint32_t); // n_seq_id = 0 for seq-specific saves
    }

    const uint32_t v_state = kv_self.v_l.empty() ? 2 : kv_self.v_trans ? 1 : 0;
    const uint32_t n_layer = kv_self.k_l.size();

    size += sizeof(v_state);
    size += sizeof(n_layer);
    size += (size_t) n_layer * (sizeof(int32_t) + sizeof(uint64_t));

    if (v_state == 0) {
        size += (size_t) n_layer * (sizeof(int32_t) + sizeof(uint64_t));
    } else if (v_state == 1) {
        size += (size_t) n_layer * (sizeof(int32_t) + sizeof(uint32_t) + sizeof(uint32_t));
    }

    const uint32_t qnext_state = llama_kv_has_qnext_state_storage(kv_self) ? 1 : 0;
    size += sizeof(qnext_state);
    if (qnext_state != 0) {
        // standard Mamba-2 layers serialise their rolling conv state (k_l) as one more block
        for (uint32_t il = 0; il < n_layer; ++il) {
            const bool has_conv = il < kv_self.k_l.size() && kv_self.k_l[il] != nullptr &&
                il < hparams.n_layer && hparams.is_recurrent(il) &&
                !hparams.use_qnext_state_layout && hparams.n_embd_k_s() > 0;
            size += sizeof(int32_t) + sizeof(uint64_t) + sizeof(uint32_t);
            if (has_conv) {
                size += ggml_nbytes(kv_self.k_l[il]);
            }
        }
    }

    if (qnext_state != 0) {
        for (uint32_t il = 0; il < n_layer; ++il) {
            const bool has_s_cache = il < kv_self.s_l.size() && kv_self.s_l[il] != nullptr;
            const uint64_t s_size_row = has_s_cache ? ggml_row_size(kv_self.s_l[il]->type, kv_self.s_l[il]->ne[0]) : 0;
            const uint32_t s_rows = has_s_cache && seq_id >= 0 && llama_kv_qnext_seq_id_in_range(kv_self, seq_id) && (uint32_t) seq_id < kv_self.size
                ? 1
                : 0;

            size += sizeof(int32_t);
            size += sizeof(uint64_t);
            size += sizeof(uint32_t);
            size += (size_t) s_rows * s_size_row;
        }
    }
    return size;
}

static const char * llama_spec_ckpt_mode_name(int mode) {
    switch (mode) {
        case LLAMA_SPEC_CKPT_PER_STEP:
            return "per-step";
        case LLAMA_SPEC_CKPT_GPU_FALLBACK:
            return "gpu-fallback";
        case LLAMA_SPEC_CKPT_CPU:
            return "cpu";
        case LLAMA_SPEC_CKPT_AUTO:
            return "auto";
        default:
            return "none";
    }
}

int llama_spec_ckpt_init(struct llama_context * ctx, llama_ckpt_data ckpt_type, int mode, int max_tokens) {
    auto & kv = ctx->kv_self;
    auto & ckpt = kv.llama_get_ckpt(ckpt_type);
    const bool is_dsv4 = llm_arch_is_dsv4(ctx->model.arch);

    kv.save_per_step_ssm     = false;
    ckpt.selected_spec_mode = LLAMA_SPEC_CKPT_NONE;

    if (!kv.checkpoint_supported() && !is_dsv4) {
        return (int)LLAMA_SPEC_CKPT_NONE;
    }

    if (ckpt.fixed_spec_mode != LLAMA_SPEC_CKPT_NONE) {
        if (ckpt.fixed_spec_mode == LLAMA_SPEC_CKPT_PER_STEP && max_tokens > ckpt.fixed_max_tokens) {
            LLAMA_LOG_WARN("%s: fixed per-step checkpoint capacity is %d tokens, but the current speculative batch requests %d; disabling checkpoint for this batch\n",
                    __func__, ckpt.fixed_max_tokens, max_tokens);
            return (int)LLAMA_SPEC_CKPT_NONE;
        }

        ckpt.selected_spec_mode = ckpt.fixed_spec_mode;
        return ckpt.selected_spec_mode;
    }

    if (is_dsv4 && mode != LLAMA_SPEC_CKPT_AUTO &&
        mode != LLAMA_SPEC_CKPT_PER_STEP && mode != LLAMA_SPEC_CKPT_GPU_FALLBACK &&
        mode != LLAMA_SPEC_CKPT_CPU) {
        LLAMA_LOG_ERROR("%s: unsupported DSV4 checkpoint mode %d\n", __func__, mode);
        return (int)LLAMA_SPEC_CKPT_NONE;
    }

    int requested = mode;
    int resolved = LLAMA_SPEC_CKPT_NONE;

    const auto prepare_per_step = [&]() {
        return is_dsv4
            ? llama_dsv4_spec_ckpt_prepare(ctx, ckpt_type, LLAMA_SPEC_CKPT_PER_STEP, max_tokens)
            : spec_ckpt_try_per_step(kv, ctx->model, ctx->sched, ckpt_type, max_tokens, (int) ctx->cparams.n_threads_batch);
    };
    const auto prepare_gpu_fallback = [&]() {
        // the standard Mamba-2 layout keeps the conv window in k_l; checkpoint_alloc_shadows
        // mirrors that row too when conv_state_position_strict is set
        return is_dsv4
            ? llama_dsv4_spec_ckpt_prepare(ctx, ckpt_type, LLAMA_SPEC_CKPT_GPU_FALLBACK, max_tokens)
            : kv.checkpoint_alloc_shadows(ckpt_type);
    };

    // prefer PER_STEP → GPU_FALLBACK → CPU
    if (requested == LLAMA_SPEC_CKPT_AUTO) {
        requested = LLAMA_SPEC_CKPT_PER_STEP;
    }

    if (requested == LLAMA_SPEC_CKPT_PER_STEP) {
        if (prepare_per_step()) {
            resolved = LLAMA_SPEC_CKPT_PER_STEP;
        } else if (mode == LLAMA_SPEC_CKPT_PER_STEP) {
            LLAMA_LOG_ERROR("%s: failed to preallocate per-step checkpoint buffers for max_tokens=%d; --spec-ckpt-mode=%s requires startup allocation\n",
                    __func__, max_tokens, llama_spec_ckpt_mode_name(mode));
            return (int)LLAMA_SPEC_CKPT_NONE;
        } else {
            LLAMA_LOG_WARN("%s: auto checkpoint mode could not preallocate per-step buffers for max_tokens=%d; falling back to gpu-fallback\n",
                    __func__, max_tokens);
            requested = LLAMA_SPEC_CKPT_GPU_FALLBACK;
        }
    }

    if (resolved == LLAMA_SPEC_CKPT_NONE && requested == LLAMA_SPEC_CKPT_GPU_FALLBACK) {
        if (prepare_gpu_fallback()) {
            resolved = LLAMA_SPEC_CKPT_GPU_FALLBACK;
        } else if (mode == LLAMA_SPEC_CKPT_GPU_FALLBACK) {
            if (ckpt_type.type == LLAMA_CHECKPOINT_REWIND) {
                LLAMA_LOG_ERROR("%s: request-time ban rewind checkpoint allocation failed\n", __func__);
            } else {
                LLAMA_LOG_ERROR("%s: failed to preallocate gpu-fallback checkpoint shadows at startup; --spec-ckpt-mode=%s requires startup allocation\n",
                        __func__, llama_spec_ckpt_mode_name(mode));
            }
            return (int)LLAMA_SPEC_CKPT_NONE;
        } else {
            LLAMA_LOG_WARN("%s: auto checkpoint mode could not preallocate gpu-fallback checkpoint shadows; falling back to cpu\n",
                    __func__);
            requested = LLAMA_SPEC_CKPT_CPU;
        }
    }

    if (resolved == LLAMA_SPEC_CKPT_NONE) {
        resolved = LLAMA_SPEC_CKPT_CPU;
    }

    if (resolved == LLAMA_SPEC_CKPT_CPU && !is_dsv4) {
        const size_t cpu_reserve = llama_spec_ckpt_cpu_state_reserve(ctx, 0);
        ckpt.cpu_state_data.clear();
        ckpt.cpu_state_data.reserve(cpu_reserve);
        LLAMA_LOG_INFO("%s: CPU serialized checkpoint reserve = %8.2f MiB (per seq)\n",
                __func__, cpu_reserve / 1024.0 / 1024.0);
    }

    ckpt.fixed_spec_mode = resolved;
    ckpt.fixed_max_tokens = resolved == LLAMA_SPEC_CKPT_PER_STEP ? max_tokens : 0;
    ckpt.selected_spec_mode = resolved;

    LLAMA_LOG_INFO("%s: fixed %s checkpoint mode = %s%s\n",
            __func__, is_dsv4 ? "DSV4" : "recurrent", llama_spec_ckpt_mode_name(resolved),
            resolved == LLAMA_SPEC_CKPT_PER_STEP ? (std::string(" (max_tokens=") + std::to_string(max_tokens) + ")").c_str() : "");

    return resolved;
}

bool llama_spec_ckpt_save(struct llama_context * ctx, llama_ckpt_data ckpt_type, llama_seq_id seq_id) {
    auto & kv = ctx->kv_self;
    auto & ckpt = kv.llama_get_ckpt(ckpt_type);

    switch (ckpt.selected_spec_mode) {
        case LLAMA_SPEC_CKPT_PER_STEP:
            if (llm_arch_is_dsv4(ctx->model.arch)) {
                return llama_dsv4_spec_ckpt_save(ctx, ckpt_type, true);
            }
            if (!ckpt.conv_windows.empty()) {
                ckpt.conv_slot = seq_id;
                ckpt.per_step_n_tokens = 0;
                return kv.checkpoint_save(ctx->sched, ckpt_type);
            }
            kv.save_per_step_ssm = true;
            return true;

        case LLAMA_SPEC_CKPT_GPU_FALLBACK:
            if (llm_arch_is_dsv4(ctx->model.arch)) {
                return llama_dsv4_spec_ckpt_save(ctx, ckpt_type, true);
            }
            return kv.checkpoint_save(ctx->sched, ckpt_type);

        case LLAMA_SPEC_CKPT_CPU: {
            if (llm_arch_is_dsv4(ctx->model.arch)) {
                return llama_dsv4_spec_ckpt_save(ctx, ckpt_type, false);
            }
            const size_t need = llama_state_seq_get_size(ctx, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            ckpt.cpu_state_data.resize(need);
            const size_t written = llama_state_seq_get_data(
                ctx, ckpt.cpu_state_data.data(), need, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            ckpt.cpu_state_data.resize(written);
            return written > 0;
        }

        default:
            return false;
    }
}

bool llama_rewind_ckpt_save(struct llama_context * ctx, llama_ckpt_data ckpt_type, llama_seq_id seq_id, int max_tokens) {
    llama_spec_ckpt_init(ctx, ckpt_type, LLAMA_SPEC_CKPT_GPU_FALLBACK, max_tokens);
    auto success = llama_spec_ckpt_save(ctx, ckpt_type, seq_id);
    if (!success) {
        llama_spec_ckpt_discard(ctx, ckpt_type);
        if (ckpt_type.type == LLAMA_CHECKPOINT_REWIND) {
            ctx->kv_self.ckpt_rewind_map.erase(ckpt_type.pos1);
        }
    }
    return success;
}

bool llama_rewind_ckpt_discard(struct llama_context * ctx, llama_ckpt_data ckpt_type, [[maybe_unused]] llama_seq_id seq_id) {
    auto & m = ctx->kv_self.ckpt_rewind_map;
    for (auto it = m.begin(); it != m.end(); ) {
        if ((it->first >= ckpt_type.pos1 && it->first < ckpt_type.pos2) ||(ckpt_type.pos2 < 0 && it->first >= ckpt_type.pos1)) {
            auto new_type = ckpt_type;
            new_type.pos1 = it->first;
            llama_spec_ckpt_discard(ctx, new_type);
            it = m.erase(it);
        } else {
            ++it;
        }
    }
    return true;
}

bool llama_rewind_ckpt_release(struct llama_context * ctx, llama_ckpt_data ckpt_type, [[maybe_unused]] llama_seq_id seq_id) {
    auto & m = ctx->kv_self.ckpt_rewind_map;
    for (auto it = m.begin(); it != m.end(); ) {
        if ((it->first >= ckpt_type.pos1 && it->first < ckpt_type.pos2) || (ckpt_type.pos2 < 0 && it->first >= ckpt_type.pos1)) {
            auto & ckpt = *it->second;
            ckpt.release();
            it = m.erase(it);
        } else {
            ++it;
        }
    }
    return true;
}

llama_pos llama_rewind_ckpt_pos(struct llama_context * ctx, llama_ckpt_data ckpt_type, [[maybe_unused]] llama_seq_id seq_id) {
    auto & m = ctx->kv_self.ckpt_rewind_map;
    llama_pos pos = -1;
    for (auto it = m.begin(); it != m.end(); ) {
        if (it->first > ckpt_type.pos1) {
            break;
        } else {
            if (llm_arch_is_dsv4(ctx->model.arch)) {
                const auto & ckpt = *it->second;
                if (!ckpt.dsv4_shadow_saved && !ckpt.dsv4_per_step_saved && ckpt.dsv4_state_data.empty()) {
                    ++it;
                    continue;
                }
            }
            pos = it->first;
            ++it;
        }
    }
    return pos;
}


static bool restore_conv_windows(llama_context & lctx, int step, llama_seq_id slot) {
    const auto & kv = lctx.kv_self;
    auto & ckpt = lctx.kv_self.ckpt;
    const auto key = std::make_pair(slot, step);
    auto it = ckpt.conv_restore_graphs.find(key);
    if (it == ckpt.conv_restore_graphs.end()) {
        std::map<ggml_backend_t, std::vector<int>> layers;
        for (int il = 0; il < (int) ckpt.conv_windows.size(); ++il) {
            if (auto window = ckpt.conv_windows[il]) {
                auto backend = ggml_backend_sched_get_backend_from_buffer(lctx.sched, window->buffer);
                if (!backend && ggml_backend_buffer_is_host(window->buffer)) {
                    backend = lctx.backend_cpu;
                }
                layers[backend].push_back(il);
            }
        }

        std::vector<std::pair<ggml_backend_t, ggml_cgraph *>> graphs;
        for (const auto & [backend, visits] : layers) {
            const size_t nodes = 3 * visits.size();
            auto ctx = ggml_init({nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(nodes, false), nullptr, true});
            ckpt.per_step_ctxs.push_back(ctx);
            auto graph = ggml_new_graph_custom(ctx, nodes, false);
            for (int il : visits) {
                auto window = ckpt.conv_windows[il];
                auto state = kv.s_l[il];
                const int history = window->ne[0] - ckpt.per_step_max_allocated;
                auto src = ggml_view_2d(ctx, window, history, window->ne[1],
                        window->nb[1], slot * window->nb[2] + (step + 1) * window->nb[0]);
                auto dst = ggml_view_2d(ctx, state, history, window->ne[1],
                        history * state->nb[0], slot * state->nb[1]);
                auto copy = ggml_cpy(ctx, src, dst);
                ggml_backend_view_init(src);
                ggml_backend_view_init(dst);
                ggml_backend_view_init(copy);
                ggml_build_forward_expand(graph, copy);
            }
            graphs.emplace_back(backend, graph);
        }
        it = ckpt.conv_restore_graphs.emplace(key, std::move(graphs)).first;
    }

    ggml_backend_sched_synchronize(lctx.sched);
    for (const auto & [backend, graph] : it->second) {
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
            return false;
        }
    }
    return true;
}

enum llama_spec_ckpt_restore_result llama_spec_ckpt_restore_ex(
        struct llama_context * ctx, llama_ckpt_data ckpt_type, llama_seq_id seq_id,
        llama_pos n_past, int accepted_step) {
    auto & kv = ctx->kv_self;
    auto & ckpt = kv.llama_get_ckpt(ckpt_type);

    switch (ckpt.selected_spec_mode) {
        case LLAMA_SPEC_CKPT_PER_STEP: {
            if (llm_arch_is_dsv4(ctx->model.arch)) {
                const llama_pos accepted_pos = n_past + accepted_step;
                llama_kv_cache_seq_rm(kv, seq_id, accepted_pos + 1, -1);
                return llama_dsv4_spec_ckpt_restore(ctx, ckpt_type, true, accepted_step);
            }
            if (!ckpt.conv_windows.empty()) {
                if (!ckpt.saved) {
                    LLAMA_LOG_ERROR("%s: no conv checkpoint for sequence %d\n", __func__, seq_id);
                    return LLAMA_SPEC_CKPT_RESTORE_FAILED;
                }
                ckpt.conv_slot = -1;
                if (accepted_step >= 0 && accepted_step < ckpt.per_step_n_tokens &&
                        llama_kv_cache_seq_rm(kv, seq_id, n_past + accepted_step + 1, -1) &&
                        restore_conv_windows(*ctx, accepted_step, seq_id)) {
                    return LLAMA_SPEC_CKPT_RESTORE_DIRECT;
                }
                if (!kv.checkpoint_restore(ctx->sched, ckpt_type) || !llama_kv_cache_seq_rm(kv, seq_id, n_past, -1)) {
                    LLAMA_LOG_ERROR("%s: cannot restore conv checkpoint at position %d for replay\n", __func__, n_past);
                    return LLAMA_SPEC_CKPT_RESTORE_FAILED;
                }
                return LLAMA_SPEC_CKPT_RESTORE_BASE_REPLAY_REQUIRED;
            }
            if (seq_id < 0 || !kv.per_step_restore(ctx->sched, ckpt_type, accepted_step, (uint32_t) seq_id)) {
                return LLAMA_SPEC_CKPT_RESTORE_FAILED;
            }
            const llama_pos accepted_pos = n_past + accepted_step;
            // only a recurrent cache keeps a sequence's state in cells[seq_id]; in a hybrid cache that
            // cell is an attention cell of some other position
            if (kv.recurrent && seq_id >= 0 && (uint32_t)seq_id < kv.size) {
                kv.cells[seq_id].pos = accepted_pos;
            }
            llama_kv_cache_seq_rm(kv, seq_id, accepted_pos + 1, -1);
            return LLAMA_SPEC_CKPT_RESTORE_DIRECT;
        }

        case LLAMA_SPEC_CKPT_GPU_FALLBACK:
            if (llm_arch_is_dsv4(ctx->model.arch)) {
                llama_kv_cache_seq_rm(kv, seq_id, n_past, -1);
                return llama_dsv4_spec_ckpt_restore(ctx, ckpt_type, true, 0);
            }
            if (!kv.checkpoint_restore(ctx->sched, ckpt_type)) {
                return LLAMA_SPEC_CKPT_RESTORE_FAILED;
            }
            llama_kv_cache_seq_rm(kv, seq_id, n_past, -1);
            return LLAMA_SPEC_CKPT_RESTORE_BASE_REPLAY_REQUIRED;

        case LLAMA_SPEC_CKPT_CPU: {
            if (llm_arch_is_dsv4(ctx->model.arch)) {
                llama_kv_cache_seq_rm(kv, seq_id, n_past, -1);
                return llama_dsv4_spec_ckpt_restore(ctx, ckpt_type, false, 0);
            }
            const bool is_openpangu = ctx->model.arch == LLM_ARCH_OPENPANGU;
            if (is_openpangu) {
                // conv state is position-strict, so the tail goes before it is written, with or without state
                llama_kv_cache_seq_rm(kv, seq_id, n_past, -1);
            }
            if (!ckpt.cpu_state_data.empty()) {
                const size_t restored = llama_state_seq_set_data(
                    ctx, ckpt.cpu_state_data.data(), ckpt.cpu_state_data.size(),
                    seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                if (is_openpangu && restored != ckpt.cpu_state_data.size()) {
                    return LLAMA_SPEC_CKPT_RESTORE_FAILED;
                }
            }
            if (!is_openpangu) {
                llama_kv_cache_seq_rm(kv, seq_id, n_past, -1);
            }
            return LLAMA_SPEC_CKPT_RESTORE_BASE_REPLAY_REQUIRED;
        }

        default:
            return LLAMA_SPEC_CKPT_RESTORE_FAILED;
    }
}

bool llama_spec_ckpt_restore(struct llama_context * ctx, llama_ckpt_data ckpt_type, llama_seq_id seq_id,
                              llama_pos n_past, int accepted_step) {
    return llama_spec_ckpt_restore_ex(ctx, ckpt_type, seq_id, n_past, accepted_step) != LLAMA_SPEC_CKPT_RESTORE_FAILED;
}

void llama_spec_ckpt_discard(struct llama_context * ctx, llama_ckpt_data ckpt_type) {
    auto & kv = ctx->kv_self;
    auto & ckpt = kv.llama_get_ckpt(ckpt_type);

    if (ckpt.selected_spec_mode == LLAMA_SPEC_CKPT_PER_STEP) {
        ckpt.conv_slot = -1;
        kv.save_per_step_ssm = false;
        kv.checkpoint_delete(ckpt_type);
    } else if (ckpt.selected_spec_mode == LLAMA_SPEC_CKPT_GPU_FALLBACK &&
               !llm_arch_is_dsv4(ctx->model.arch)) {
        kv.checkpoint_delete(ckpt_type);
    }

    ckpt.selected_spec_mode = LLAMA_SPEC_CKPT_NONE;
    ckpt.cpu_state_data.clear();
    llama_dsv4_spec_ckpt_discard(ctx, ckpt_type);
}

bool llama_kv_cache_seq_rm(struct llama_context * ctx, llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    const bool result = llama_kv_cache_seq_rm(ctx->kv_self, seq_id, p0, p1);
    if (result && llm_arch_is_dsv4(ctx->model.arch) && p0 <= 0 && p1 < 0) {
        llama_reset_dsv4_state(ctx, seq_id);
    }
    return result;
}

void llama_kv_cache_seq_cp(struct llama_context * ctx, llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    if (seq_id_src == seq_id_dst) {
        return;
    }
    auto & cache = ctx->kv_self;
    if (cache.s_l_direct_seq_cp &&
            llama_kv_qnext_seq_id_in_range(cache, seq_id_src) &&
            llama_kv_qnext_seq_id_in_range(cache, seq_id_dst)) {
        ggml_backend_sched_synchronize(ctx->sched);
        std::vector<uint8_t> row;
        for (auto * state : cache.s_l) {
            row.resize(state->nb[1]);
            ggml_backend_tensor_get(state, row.data(), seq_id_src * state->nb[1], row.size());
            ggml_backend_tensor_set(state, row.data(), seq_id_dst * state->nb[1], row.size());
        }
    }
    llama_kv_cache_seq_cp(cache, seq_id_src, seq_id_dst, p0, p1);
    if (auto it = ctx->ple_hist.find(seq_id_src); it != ctx->ple_hist.end()) {
        ctx->ple_hist[seq_id_dst] = it->second;
    }
}

void llama_kv_cache_seq_keep(struct llama_context * ctx, llama_seq_id seq_id) {
    llama_kv_cache_seq_keep(ctx->kv_self, seq_id);
}

void llama_kv_cache_seq_add(struct llama_context * ctx, llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos delta) {
    if (delta == 0) {
        return;
    }

    llama_kv_cache_seq_add(ctx->kv_self, seq_id, p0, p1, delta);
}

void llama_kv_cache_seq_div(struct llama_context * ctx, llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    if (d == 1) {
        return;
    }

    llama_kv_cache_seq_div(ctx->kv_self, seq_id, p0, p1, d);
}

bool llama_kv_cache_is_compacted(const struct llama_context * ctx) {
    return ctx && ctx->kv_self.any_compacted();
}

llama_pos llama_kv_cache_swa_rewind_floor(const struct llama_context * ctx) {
    if (!ctx || !ctx->kv_self.any_compacted() || ctx->kv_self.pos_base_swa == 0) {
        return 0;
    }
    return ctx->kv_self.pos_base_swa + (llama_pos) ctx->kv_self.window_swa;
}

llama_pos llama_kv_cache_n_swa(const struct llama_context * ctx) {
    if (!ctx || !ctx->kv_self.any_compacted()) {
        return 0;
    }
    // Recurrent/hybrid models cannot be rolled back because of
    // other compression ratios, so we return 0 for n_swa here
    if (llama_model_has_recurrent(&ctx->model)) {
        return 0;
    }
    return (llama_pos)ctx->kv_self.window_swa;
}

llama_pos llama_kv_cache_seq_pos_min(struct llama_context * ctx, llama_seq_id seq_id) {
    llama_pos pos_min;
    if (ctx->kv_self.hybrid || ctx->kv_self.recurrent) {
        pos_min = llama_kv_cache_seq_pos_max(ctx->kv_self, seq_id);
    } else {
        pos_min = llama_kv_cache_seq_pos_min(ctx->kv_self, seq_id);
    }
    if (llama_kv_cache_is_compacted(ctx)) {
        pos_min = std::max(pos_min, ctx->kv_self.pos_base_swa);
    }
    return pos_min;
}

llama_pos llama_kv_cache_seq_pos_max(struct llama_context * ctx, llama_seq_id seq_id) {
    return llama_kv_cache_seq_pos_max(ctx->kv_self, seq_id);
}

void llama_kv_cache_defrag(struct llama_context * ctx) {
    llama_kv_cache_defrag(ctx->kv_self);
}

int32_t llama_kv_cache_update(struct llama_context * ctx) {
    return llama_kv_cache_update_internal(*ctx);
}

// deprecated
size_t llama_get_state_size(struct llama_context * ctx) {
    return llama_state_get_size(ctx);
}

// deprecated
size_t llama_copy_state_data(struct llama_context * ctx, uint8_t * dst) {
    return llama_state_get_data(ctx, dst, -1);
}

// deprecated
size_t llama_set_state_data(struct llama_context * ctx, const uint8_t * src) {
    return llama_state_set_data(ctx, src, -1);
}

// deprecated
bool llama_load_session_file(struct llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    return llama_state_load_file(ctx, path_session, tokens_out, n_token_capacity, n_token_count_out);
}

// deprecated
bool llama_save_session_file(struct llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    return llama_state_save_file(ctx, path_session, tokens, n_token_count);
}

static inline ggml_tensor * get_kv_cache_split_tensor(const ggml_tensor * tensor, const llama_layer & l) {
    if (!l.wv) return l.wk;
    bool use_V_for_K = l.attn_k_norm && l.attn_k_norm->ne[0] == l.wk->ne[1] ? true : false;
    auto kv = tensor->ne[1] > 1 && !use_V_for_K ? l.wk : l.wv;
    return kv;
}

static constexpr uint32_t DSV4_STATE_MAGIC = 0x34565344u;
static constexpr uint32_t DSV4_STATE_VER = 4; // used-rows layout with compression ratios and shared-streams flag, then the cell tokens
static constexpr uint32_t DSV4_STATE_VER_SHARED = 5;
// the same layouts without the cell tokens; still read, the restored cells keep tok = -1
static constexpr uint32_t DSV4_STATE_VER_NO_TOK = 2;
static constexpr uint32_t DSV4_STATE_VER_SHARED_NO_TOK = 3;

static uint32_t dsv4_state_n_used_k_rows(llama_pos pos_max, uint32_t ratio, uint32_t kv_rows) {
    const uint64_t n_rows = ((uint64_t) std::max<llama_pos>(0, pos_max) + 1) / (ratio ? ratio : 1);
    return (uint32_t) std::min<uint64_t>(kv_rows, n_rows);
}

// rows per stream of the largest tensor: with shared streams the index-key owners do not all
// have the same number of rows, and each tensor saves min(its own rows, this count)
static uint32_t dsv4_cache_stream_rows(const std::vector<ggml_tensor *> & vec, uint32_t n_stream) {
    n_stream = std::max<uint32_t>(1, n_stream);
    uint32_t rows = 0;
    for (const auto * t : vec) {
        if (t != nullptr && t->ne[1] % n_stream == 0) {
            rows = std::max(rows, (uint32_t)(t->ne[1] / n_stream));
        }
    }
    return rows;
}

// Compute per-stream byte offset and size for a DSV4 cache tensor.
// stream_idx >= 0 gives that stream's portion; use -1 for the full tensor.
// Tensors are laid out as [ne0, ne1, ...] with ne1 = per_stream_rows * n_stream.
static bool dsv4_stream_offset_size(const struct ggml_tensor * tensor, uint32_t n_stream, int32_t stream_idx, size_t & out_offset, size_t & out_size) {
    if (stream_idx < 0 || (uint32_t)stream_idx >= n_stream || n_stream == 0 || tensor->ne[1] % n_stream != 0) {
        LLAMA_LOG_ERROR("%s: invalid stream_idx=%d n_stream=%u ne[1]=%lld\n", __func__, stream_idx, n_stream, (long long)tensor->ne[1]);
        out_offset = 0;
        out_size   = 0;
        return false;
    }
    const size_t row_size = ggml_row_size(tensor->type, tensor->ne[0]);
    const uint32_t rows_per_stream = (uint32_t)(tensor->ne[1] / n_stream);
    out_offset = (size_t)stream_idx * rows_per_stream * row_size;
    out_size   = (size_t)rows_per_stream * row_size;
    return true;
}

// TODO: replace all non-fatal assertions with returned errors or exceptions
struct llama_data_write {
    virtual void write(const void * src, size_t size) = 0;
    virtual void write_tensor_data(const struct ggml_tensor * tensor, size_t offset, size_t size, int il) = 0;
    virtual size_t get_size_written() = 0;
    virtual ~llama_data_write() = default;

    void write_string(const std::string & str) {
        uint32_t str_size = str.size();

        write(&str_size,  sizeof(str_size));
        write(str.data(), str_size);
    }

    void write_model_info(const struct llama_context * ctx) {
        std::string arch_str = llama_model_arch_name(ctx->model.arch);
        write_string(arch_str);
        // TODO: add more model-specific info which should prevent loading the session file if not identical
    }

    void write_rng(const std::mt19937 & rng) {
        std::ostringstream rng_ss;
        rng_ss << rng;

        const std::string & rng_str = rng_ss.str();

        write_string(rng_str);
    }

    void write_output_ids(const struct llama_context * ctx) {
        const uint32_t n_outputs = ctx->n_outputs;

        std::vector<int32_t> output_pos;

        const size_t    n_batch = ctx->cparams.n_batch;
        const auto & output_ids = ctx->output_ids;

        GGML_ASSERT(n_outputs <= ctx->output_size);

        output_pos.resize(n_outputs);

        // build a more compact representation of the output ids
        for (size_t i = 0; i < n_batch; ++i) {
            // map an output id to a position in the batch
            int32_t pos = output_ids[i];
            if (pos >= 0) {
                GGML_ASSERT((uint32_t) pos < n_outputs);
                output_pos[pos] = i;
            }
        }

        write(&n_outputs, sizeof(n_outputs));

        if (n_outputs) {
            write(output_pos.data(), n_outputs * sizeof(int32_t));
        }
    }

    void write_logits(const struct llama_context * ctx) {
        const uint64_t logits_size = std::min((uint64_t) ctx->logits_size, (uint64_t) ctx->n_outputs * ctx->model.hparams.n_vocab);

        write(&logits_size, sizeof(logits_size));

        if (logits_size) {
            write(ctx->logits, logits_size * sizeof(float));
        }
    }

    void write_embeddings(const struct llama_context * ctx) {
        const uint64_t row_width = llama_output_embd_width(*ctx);
        const uint64_t embeddings_size = std::min((uint64_t) ctx->embd_size, (uint64_t) ctx->n_outputs_embd * row_width);

        write(&embeddings_size, sizeof(embeddings_size));

        if (embeddings_size) {
            write(ctx->embd, embeddings_size * sizeof(float));
        }
    }

    void write_kv_cache_meta(const llama_kv_cache & kv_self, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges, llama_seq_id seq_id = -1) {

        for (const auto & range : cell_ranges) {
            for (uint32_t i = range.first; i < range.second; ++i) {
                const auto & cell = kv_self.cells[i];
                const llama_pos pos      = cell.pos;
                const uint32_t  n_seq_id = seq_id == -1 ? cell.seq_id.size() : 0;

                write(&pos,      sizeof(pos));
                write(&n_seq_id, sizeof(n_seq_id));

                if (n_seq_id) {
                    for (auto seq_id : cell.seq_id) {
                        write(&seq_id, sizeof(seq_id));
                    }
                }
            }
        }
    }

    void write_openpangu_state(
            const struct llama_context * ctx,
                         llama_seq_id seq_id,
                                  bool write_dsa_marker) {
        const struct llama_kv_cache & kv_self = ctx->kv_self;
        const uint32_t n_layer = kv_self.k_l.size();
        const uint32_t state_magic = LLAMA_OPENPANGU_PARTIAL_STATE_MAGIC;
        const llama_pos state_pos = llama_kv_openpangu_state_pos(kv_self, seq_id);
        write(&state_magic, sizeof(state_magic));
        write(&state_pos, sizeof(state_pos));

        for (uint32_t il = 0; il < n_layer; ++il) {
            const bool has_s_cache = il < kv_self.s_l.size() && kv_self.s_l[il] != nullptr;

            const int32_t s_type_i = has_s_cache ? (int32_t) kv_self.s_l[il]->type : -1;
            write(&s_type_i, sizeof(s_type_i));

            const uint64_t s_size_row = has_s_cache ? ggml_row_size(kv_self.s_l[il]->type, kv_self.s_l[il]->ne[0]) : 0;
            write(&s_size_row, sizeof(s_size_row));

            const uint32_t n_slots = has_s_cache ? (uint32_t) kv_self.s_l[il]->ne[1] : 0;
            const uint32_t s_rows = has_s_cache && seq_id >= 0 && (uint32_t) seq_id < n_slots ? 1 : 0;
            write(&s_rows, sizeof(s_rows));
        }

        if (write_dsa_marker) {
            const uint32_t dsa_indexer_state = !kv_self.kr_l.empty() ? 1 : 0;
            write(&dsa_indexer_state, sizeof(dsa_indexer_state));
        }

        // seq_id indexes the conv row; openPangu refuses n_seq_max > 1, so this is row 0 as the graph assumes
        for (uint32_t il = 0; il < n_layer; ++il) {
            const bool has_s_cache = il < kv_self.s_l.size() && kv_self.s_l[il] != nullptr;
            if (has_s_cache) {
                const uint32_t n_slots = (uint32_t) kv_self.s_l[il]->ne[1];
                if (seq_id >= 0 && (uint32_t) seq_id < n_slots) {
                    const size_t s_size_row = ggml_row_size(kv_self.s_l[il]->type, kv_self.s_l[il]->ne[0]);
                    write_tensor_data(kv_self.s_l[il], (size_t) seq_id * s_size_row, s_size_row, il);
                }
            }
        }
    }

    void write_kv_cache_data(const struct llama_context * ctx, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges, llama_seq_id seq_id = -1,
        llama_state_seq_flags flags = 0) {
        const struct llama_kv_cache & kv_self = ctx->kv_self;
        const struct llama_hparams & hparams = ctx->model.hparams;
        bool need_kv = (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0;
        // v_state: 0 -> not transposed V cache
        //          1 -> transposed V cache
        //          2 -> no V cache (as it may be the case with MLA)
        const uint32_t v_state = kv_self.v_l.empty() ? 2 : kv_self.v_trans ? 1 : 0;
        const uint32_t n_layer = kv_self.k_l.size();

        write(&v_state, sizeof(v_state));
        write(&n_layer, sizeof(n_layer));

        const bool openpangu_partial = llama_kv_has_openpangu_partial_state(kv_self, ctx->model.arch, flags);

        // Iterate and write all the keys first, each row is a cell
        // Get whole range at a time
        for (uint32_t il = 0; il < n_layer; ++il) {
            const uint32_t n_embd_k_gqa = llama_kv_k_row_embd(ctx->model, hparams, il);
            const uint32_t n_embd_head_qk_rope = hparams.n_rot;
            const uint32_t kv_lora_rank = hparams.n_lora_kv;
            // a compacted layer holds the only copy of its window, so partial state has to carry it.
            // the openPangu layout is excluded: it records no live_swa(), and seq_rm can move head_swa
            // between save and restore, so writer and reader would disagree on the row count.
            // a recurrent layer of the standard Mamba-2 layout keeps its rolling conv window in
            // k_l, so that slot is not a K cache; tie this to the layout, not to the arch
            const bool has_k_cache = kv_self.k_l[il] != nullptr &&
                !(hparams.is_recurrent((uint32_t) il) && !hparams.use_qnext_state_layout && hparams.n_embd_k_s() > 0) &&
                (need_kv || (!openpangu_partial && kv_self.is_compacted((int) il)));

            // Write key type
            const int32_t k_type_i = has_k_cache ? (int32_t) kv_self.k_l[il]->type : -1;
            write(&k_type_i, sizeof(k_type_i));

            // Write row size of key
            const uint64_t k_size_row = has_k_cache
                ? ((ctx->cparams.mla_attn == 0)
                    ? ggml_row_size(kv_self.k_l[il]->type, n_embd_k_gqa)
                    : ggml_row_size(kv_self.k_l[il]->type, kv_lora_rank + n_embd_head_qk_rope))
                : 0;
            write(&k_size_row, sizeof(k_size_row));

            if (!has_k_cache) {
                continue;
            }

            // compacted K and V hold the window at [sink_rows, sink_rows + live_swa())
            if (kv_self.is_compacted((int) il)) {
                const size_t live = kv_self.live_swa();
                if (live) {
                    write_tensor_data(kv_self.k_l[il], kv_self.sink_rows * k_size_row, live * k_size_row, il);
                }
                continue;
            }

            // Read each range of cells of k_size length each into tmp_buf and write out
            for (const auto & range : cell_ranges) {
                const size_t range_size = range.second - range.first;
                const size_t buf_size = range_size * k_size_row;
                write_tensor_data(kv_self.k_l[il], range.first * k_size_row, buf_size, il);
            }
        }

        if (v_state == 0) {
            for (uint32_t il = 0; il < n_layer; ++il) {
                const uint32_t n_embd_v_gqa = llama_kv_v_row_embd(ctx->model, hparams, il);
                const bool has_v_cache = kv_self.v_l[il] != nullptr && (need_kv || kv_self.is_compacted((int) il));

                // Write value type
                const int32_t v_type_i = has_v_cache ? (int32_t) kv_self.v_l[il]->type : -1;
                write(&v_type_i, sizeof(v_type_i));

                // Write row size of value
                const uint64_t v_size_row = has_v_cache ? ggml_row_size(kv_self.v_l[il]->type, n_embd_v_gqa) : 0;
                write(&v_size_row, sizeof(v_size_row));

                if (!has_v_cache) {
                    continue;
                }

                if (kv_self.is_compacted((int) il)) {
                    const size_t live = kv_self.live_swa();
                    if (live) {
                        write_tensor_data(kv_self.v_l[il], kv_self.sink_rows * v_size_row, live * v_size_row, il);
                    }
                    continue;
                }

                // Read each range of cells of v_size length each into tmp_buf and write out
                for (const auto & range : cell_ranges) {
                    const size_t range_size = range.second - range.first;
                    const size_t buf_size = range_size * v_size_row;
                    write_tensor_data(kv_self.v_l[il], range.first * v_size_row, buf_size, il);
                }
            }
        }
        else if (v_state == 1) {
            // When v is transposed, we also need the element size and get the element ranges from each row
            for (uint32_t il = 0; il < n_layer; ++il) {
                const uint32_t n_embd_v_gqa = llama_kv_v_row_embd(ctx->model, hparams, il);
                const bool has_v_cache = kv_self.v_l[il] != nullptr && (need_kv || kv_self.is_compacted((int) il));

                // Write value type
                const int32_t v_type_i = has_v_cache ? (int32_t) kv_self.v_l[il]->type : -1;
                write(&v_type_i, sizeof(v_type_i));

                // Write element size
                const uint32_t v_size_el = has_v_cache ? ggml_type_size(kv_self.v_l[il]->type) : 0;
                write(&v_size_el, sizeof(v_size_el));

                // Write GQA embedding size
                const uint32_t n_embd_v_gqa_write = has_v_cache ? n_embd_v_gqa : 0;
                write(&n_embd_v_gqa_write, sizeof(n_embd_v_gqa_write));

                if (!has_v_cache) {
                    continue;
                }

                const uint32_t kv_size = kv_self.rows((int) il);
                if (kv_self.is_compacted((int) il)) {
                    const size_t live = kv_self.live_swa();
                    if (live) {
                        for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                            const size_t src_offset = (kv_self.sink_rows + (size_t) j * kv_size) * v_size_el;
                            write_tensor_data(kv_self.v_l[il], src_offset, live * v_size_el, il);
                        }
                    }
                    continue;
                }

                // For each row, we get the element values of each cell
                for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                    // Read each range of cells of v_size_el length each into tmp_buf and write out
                    for (const auto & range : cell_ranges) {
                        const size_t range_size = range.second - range.first;
                        const size_t src_offset = (range.first + j * kv_size) * v_size_el;
                        const size_t buf_size = range_size * v_size_el;
                        write_tensor_data(kv_self.v_l[il], src_offset, buf_size, il);
                    }
                }
            }
        }

        const uint32_t qnext_state = (llama_kv_has_qnext_state_storage(kv_self) || openpangu_partial) ? 1 : 0;
        write(&qnext_state, sizeof(qnext_state));

        if (openpangu_partial) {
            write_openpangu_state(ctx, seq_id, true);
            return;
        }

        if (qnext_state != 0) {
            for (uint32_t il = 0; il < n_layer; ++il) {
                const bool has_s_cache = il < kv_self.s_l.size() && kv_self.s_l[il] != nullptr;

                const int32_t s_type_i = has_s_cache ? (int32_t) kv_self.s_l[il]->type : -1;
                write(&s_type_i, sizeof(s_type_i));

                const uint64_t s_size_row = has_s_cache ? ggml_row_size(kv_self.s_l[il]->type, kv_self.s_l[il]->ne[0]) : 0;
                write(&s_size_row, sizeof(s_size_row));

                uint32_t s_rows = 0;
                size_t s_offset = 0;
                if (has_s_cache) {
                    const uint32_t n_slots = (uint32_t) kv_self.s_l[il]->ne[1];
                    if (seq_id == -1) {
                        s_rows = n_slots;
                    } else if (llama_kv_qnext_seq_id_in_range(kv_self, seq_id) && (uint32_t) seq_id < kv_self.size) {
                        llama_seq_id src_seq_id = kv_self.s_l_direct_seq_cp ? seq_id : kv_self.cells[seq_id].src;
                        if (llama_kv_qnext_seq_id_in_range(kv_self, src_seq_id)) {
                            s_rows = 1;
                            s_offset = (size_t) src_seq_id * s_size_row;
                        }
                    }
                }

                write(&s_rows, sizeof(s_rows));

                if (has_s_cache && s_rows > 0) {
                    write_tensor_data(kv_self.s_l[il], s_offset, s_rows * s_size_row, il);
                }
            }
        }

        // standard-layout recurrent layers (Nemotron-H): the rolling conv state lives in k_l
        if (qnext_state != 0) {
            for (uint32_t il = 0; il < n_layer; ++il) {
                const bool has_conv_cache = il < kv_self.k_l.size() && kv_self.k_l[il] != nullptr &&
                    il < (uint32_t) hparams.n_layer && hparams.is_recurrent(il) &&
                    !hparams.use_qnext_state_layout && hparams.n_embd_k_s() > 0;

                const int32_t c_type_i = has_conv_cache ? (int32_t) kv_self.k_l[il]->type : -1;
                write(&c_type_i, sizeof(c_type_i));

                const uint64_t c_size_row = has_conv_cache ? ggml_row_size(kv_self.k_l[il]->type, kv_self.k_l[il]->ne[0]) : 0;
                write(&c_size_row, sizeof(c_size_row));

                uint32_t c_rows = 0;
                size_t c_offset = 0;
                if (has_conv_cache) {
                    const uint32_t n_slots = (uint32_t) kv_self.k_l[il]->ne[1];
                    if (seq_id == -1) {
                        c_rows = n_slots;
                    } else if (llama_kv_qnext_seq_id_in_range(kv_self, seq_id) && (uint32_t) seq_id < kv_self.size) {
                        llama_seq_id src_seq_id = kv_self.cells[seq_id].src;
                        if (llama_kv_qnext_seq_id_in_range(kv_self, src_seq_id)) {
                            c_rows = 1;
                            c_offset = (size_t) src_seq_id * c_size_row;
                        }
                    }
                }

                write(&c_rows, sizeof(c_rows));

                if (has_conv_cache && c_rows > 0) {
                    write_tensor_data(kv_self.k_l[il], c_offset, c_rows * c_size_row, il);
                }
            }
        }

        // DSA lightning-indexer key cache (kv_self.kr_l): one row per cell, like K/V.
        const uint32_t dsa_indexer_state = !kv_self.kr_l.empty() ? 1 : 0;
        write(&dsa_indexer_state, sizeof(dsa_indexer_state));

        if (dsa_indexer_state != 0) {
            for (uint32_t il = 0; il < n_layer; ++il) {
                const bool has_kr_cache = need_kv && il < kv_self.kr_l.size() && kv_self.kr_l[il] != nullptr;
                if (!has_kr_cache) continue;

                const int32_t kr_type_i = has_kr_cache ? (int32_t) kv_self.kr_l[il]->type : -1;
                write(&kr_type_i, sizeof(kr_type_i));

                const uint64_t kr_size_row = has_kr_cache ? ggml_row_size(kv_self.kr_l[il]->type, kv_self.kr_l[il]->ne[0]) : 0;
                write(&kr_size_row, sizeof(kr_size_row));

                for (const auto & range : cell_ranges) {
                    const size_t range_size = range.second - range.first;
                    const size_t buf_size   = range_size * kr_size_row;
                    write_tensor_data(kv_self.kr_l[il], range.first * kr_size_row, buf_size, il);
                }
            }
        }

        if (ctx->model.arch == LLM_ARCH_OPENPANGU) {
            write_openpangu_state(ctx, seq_id, false);
        }

        // DSV4 compressed indexer cache (only for DSV4 models — preserves
        // the old file layout for all other architectures)
        if (llm_arch_is_dsv4(ctx->model.arch) && ctx->dsv4.cache.cache_ctx != nullptr) {
            // --dsv4-legacy-state: emit the pre-PR full-slice layout (no MAGIC,
            // ratios or row counts), byte-identical to main and readable by old builds
            const bool dsv4_legacy_state = ctx->cparams.dsv4_legacy_state;
            const bool dsv4_shared        = ctx->model.hparams.dsv4_shared_streams;
            if (!dsv4_legacy_state) {
                const uint32_t dsv4_ver_out = dsv4_shared ? DSV4_STATE_VER_SHARED : DSV4_STATE_VER;
                write(&DSV4_STATE_MAGIC, sizeof(DSV4_STATE_MAGIC));
                write(&dsv4_ver_out, sizeof(dsv4_ver_out));
            }

            const uint32_t dsv4_n_layer = n_layer;
            write(&dsv4_n_layer, sizeof(dsv4_n_layer));

            // Per-sequence save: only the stream for this seq_id
            // Full save: all streams
            const uint32_t dsv4_single_stream = (seq_id != -1) ? 1 : 0;
            write(&dsv4_single_stream, sizeof(dsv4_single_stream));
            const int32_t dsv4_stream_idx = (seq_id != -1) ? seq_id : -1;
            write(&dsv4_stream_idx, sizeof(dsv4_stream_idx));
            write(&ctx->dsv4.cache.n_stream, sizeof(ctx->dsv4.cache.n_stream));

            const uint32_t dsv4_csa_ratio = ctx->model.hparams.dsv4_csa_ratio;
            const uint32_t dsv4_hca_ratio = ctx->model.hparams.dsv4_hca_ratio;
            if (!dsv4_legacy_state) {
                write(&dsv4_csa_ratio, sizeof(dsv4_csa_ratio));
                write(&dsv4_hca_ratio, sizeof(dsv4_hca_ratio));
            }

            if (!dsv4_legacy_state) {
                const uint32_t dsv4_shared_flag = dsv4_shared ? 1 : 0;
                write(&dsv4_shared_flag, sizeof(dsv4_shared_flag));
            }

            const uint32_t cap_csa_stream = dsv4_cache_stream_rows(ctx->dsv4.cache.csa_k, ctx->dsv4.cache.n_stream);
            const uint32_t cap_hca_stream = dsv4_cache_stream_rows(ctx->dsv4.cache.hca_k, ctx->dsv4.cache.n_stream);
            const uint32_t cap_lid_stream = dsv4_cache_stream_rows(ctx->dsv4.cache.lid_k, ctx->dsv4.cache.n_stream);
            const llama_pos dsv4_pos_max = (seq_id != -1) ? llama_kv_cache_seq_pos_max(ctx->kv_self, seq_id) : -1;
            auto dsv4_used_rows = [&](uint32_t ratio, uint32_t cap) -> uint32_t {
                if (dsv4_legacy_state) {
                    return cap;
                }
                return (seq_id != -1) ? dsv4_state_n_used_k_rows(dsv4_pos_max, ratio, cap) : cap;
            };
            const uint32_t dsv4_n_rows_csa = dsv4_used_rows(dsv4_csa_ratio, cap_csa_stream);
            const uint32_t dsv4_n_rows_hca = dsv4_used_rows(dsv4_hca_ratio, cap_hca_stream);
            const uint32_t dsv4_n_rows_lid = dsv4_shared
                ? dsv4_used_rows(std::min(dsv4_csa_ratio, dsv4_hca_ratio), cap_lid_stream)
                : dsv4_used_rows(dsv4_csa_ratio, cap_lid_stream);
            if (!dsv4_legacy_state) {
                write(&dsv4_n_rows_csa, sizeof(dsv4_n_rows_csa));
                write(&dsv4_n_rows_hca, sizeof(dsv4_n_rows_hca));
                write(&dsv4_n_rows_lid, sizeof(dsv4_n_rows_lid));
            }

            for (uint32_t il = 0; il < n_layer; ++il) {
                uint32_t layer_type = 0;
                if (dsv4_shared) {
                    if (dsv4_legacy_state) {
                        write(&layer_type, sizeof(layer_type));
                        continue;
                    }
                    if (ctx->model.hparams.dsv41_is_kv_source(il)) {
                        if (il < ctx->dsv4.cache.csa_k.size() && ctx->dsv4.cache.csa_k[il] != nullptr) {
                            layer_type |= 1u; // CSA K + CSA pooling state
                        } else if (il < ctx->dsv4.cache.hca_k.size() && ctx->dsv4.cache.hca_k[il] != nullptr) {
                            layer_type |= 2u; // HCA K + HCA pooling state
                        }
                    }
                    if (ctx->model.hparams.dsv41_owns_index_k(il) &&
                        il < ctx->dsv4.cache.lid_k.size() && ctx->dsv4.cache.lid_k[il] != nullptr) {
                        layer_type |= 4u; // index keys + LID pooling state
                    }
                    write(&layer_type, sizeof(layer_type));
                    if (layer_type != 0) {
                        write_dsv4_cache_shared(ctx, il, layer_type, dsv4_stream_idx, dsv4_n_rows_csa, dsv4_n_rows_hca, dsv4_n_rows_lid);
                    }
                    continue;
                }
                if (il < ctx->dsv4.cache.csa_k.size() && ctx->dsv4.cache.csa_k[il] != nullptr) {
                    layer_type = 1; // CSA+LID layer
                } else if (il < ctx->dsv4.cache.hca_k.size() && ctx->dsv4.cache.hca_k[il] != nullptr) {
                    layer_type = 2; // HCA layer
                }
                write(&layer_type, sizeof(layer_type));
                if (layer_type != 0) {
                    write_dsv4_cache(ctx, il, dsv4_stream_idx, dsv4_n_rows_csa, dsv4_n_rows_hca, dsv4_n_rows_lid);
                }
            }

            // the token of each saved cell: the DeepSeek-V4.1 engram reads the predecessors of a batch from the cells
            if (!dsv4_legacy_state) {
                for (const auto & range : cell_ranges) {
                    for (uint32_t i = range.first; i < range.second; ++i) {
                        write(&kv_self.cells[i].tok, sizeof(llama_token));
                    }
                }
            }
        }

        // PLE token history: per-sequence, needed for the n-gram rows of the next tokens.
        if (hparams.ple_ngram_size > 0) {
            const uint32_t n_entries = seq_id == -1 ? (uint32_t) ctx->ple_hist.size() : 1u;
            write(&LLAMA_STATE_PLE_MAGIC,   sizeof(uint32_t));
            write(&LLAMA_STATE_PLE_VERSION, sizeof(uint32_t));
            write(&n_entries, sizeof(n_entries));
            if (seq_id == -1) {
                for (const auto & kv : ctx->ple_hist) {
                    const llama_seq_id hist_seq = kv.first;
                    const uint32_t n_hist = (uint32_t) kv.second.size();
                    write(&hist_seq, sizeof(hist_seq));
                    write(&n_hist, sizeof(n_hist));
                    if (n_hist > 0) {
                        write(kv.second.data(), sizeof(llama_token) * n_hist);
                    }
                }
            } else {
                auto it = ctx->ple_hist.find(seq_id);
                const uint32_t n_hist = it == ctx->ple_hist.end() ? 0u : (uint32_t) it->second.size();
                const llama_seq_id hist_seq = seq_id;
                write(&hist_seq, sizeof(hist_seq));
                write(&n_hist, sizeof(n_hist));
                if (n_hist > 0) {
                    write(it->second.data(), sizeof(llama_token) * n_hist);
                }
            }
        }
    }

    void write_dsv4_cache(const struct llama_context * ctx, int il, int32_t stream_idx,
            uint32_t n_rows_csa, uint32_t n_rows_hca, uint32_t n_rows_lid) {
        const auto & cache = ctx->dsv4.cache;
        const uint32_t n_stream = std::max<uint32_t>(1, cache.n_stream);
        auto write_tensor_stream = [&](const struct ggml_tensor * tensor, int layer_il, uint32_t cap_rows = UINT32_MAX) {
            if (tensor == nullptr) {
                return;
            }
            if (stream_idx < 0) {
                write_tensor_data(tensor, 0, ggml_nbytes(tensor), layer_il);
                return;
            }
            size_t offset, size;
            GGML_ASSERT(dsv4_stream_offset_size(tensor, n_stream, stream_idx, offset, size));
            const size_t row_size = ggml_row_size(tensor->type, tensor->ne[0]);
            const uint32_t stream_rows = row_size ? (uint32_t)(size / row_size) : 0;
            const uint32_t wrows = std::min(stream_rows, cap_rows);
            if (wrows == 0) {
                return;
            }
            write_tensor_data(tensor, offset, (size_t) wrows * row_size, layer_il);
        };
        if (il < (int)cache.csa_k.size() && cache.csa_k[il] != nullptr) {
            write_tensor_stream(cache.csa_k[il], il, n_rows_csa);
            write_tensor_stream(cache.lid_k[il], il, n_rows_lid);
            write_tensor_stream(cache.csa_state_kv[il], il);
            write_tensor_stream(cache.csa_state_score[il], il);
            write_tensor_stream(cache.lid_state_kv[il], il);
            write_tensor_stream(cache.lid_state_score[il], il);
        } else if (il < (int)cache.hca_k.size() && cache.hca_k[il] != nullptr) {
            write_tensor_stream(cache.hca_k[il], il, n_rows_hca);
            write_tensor_stream(cache.hca_state_kv[il], il);
            write_tensor_stream(cache.hca_state_score[il], il);
        }
    }

    void write_dsv4_cache_shared(const struct llama_context * ctx, int il, uint32_t layer_type, int32_t stream_idx,
            uint32_t n_rows_csa, uint32_t n_rows_hca, uint32_t n_rows_lid) {
        const auto & cache = ctx->dsv4.cache;
        const uint32_t n_stream = std::max<uint32_t>(1, cache.n_stream);
        auto write_tensor_stream = [&](const struct ggml_tensor * tensor, uint32_t cap_rows = UINT32_MAX) {
            if (tensor == nullptr) {
                return;
            }
            if (stream_idx < 0) {
                write_tensor_data(tensor, 0, ggml_nbytes(tensor), il);
                return;
            }
            size_t offset, size;
            GGML_ASSERT(dsv4_stream_offset_size(tensor, n_stream, stream_idx, offset, size));
            const size_t row_size = ggml_row_size(tensor->type, tensor->ne[0]);
            const uint32_t stream_rows = row_size ? (uint32_t)(size / row_size) : 0;
            const uint32_t wrows = std::min(stream_rows, cap_rows);
            if (wrows == 0) {
                return;
            }
            write_tensor_data(tensor, offset, (size_t) wrows * row_size, il);
        };
        if (layer_type & 1u) {
            write_tensor_stream(cache.csa_k[il], n_rows_csa);
            write_tensor_stream(cache.csa_state_kv[il]);
            write_tensor_stream(cache.csa_state_score[il]);
        }
        if (layer_type & 2u) {
            write_tensor_stream(cache.hca_k[il], n_rows_hca);
            write_tensor_stream(cache.hca_state_kv[il]);
            write_tensor_stream(cache.hca_state_score[il]);
        }
        if (layer_type & 4u) {
            write_tensor_stream(cache.lid_k[il], n_rows_lid);
            write_tensor_stream(cache.lid_state_kv[il]);
            write_tensor_stream(cache.lid_state_score[il]);
        }
    }

    void write_kv_cache(const struct llama_context * ctx, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) {
        const struct llama_kv_cache & kv_self = ctx->kv_self;

        if (llama_kv_has_openpangu_partial_state(kv_self, ctx->model.arch, flags)) {
            write(&LLAMA_OPENPANGU_PARTIAL_LAYOUT_MAGIC, sizeof(LLAMA_OPENPANGU_PARTIAL_LAYOUT_MAGIC));
            const std::vector<std::pair<uint32_t, uint32_t>> no_ranges;
            write_kv_cache_data(ctx, no_ranges, seq_id, flags);
            return;
        }

        std::vector<std::pair<uint32_t, uint32_t>> cell_ranges; // ranges, from inclusive, to exclusive
        uint32_t cell_count = 0;

        // Count the number of cells with the specified seq_id
        // Find all the ranges of cells with this seq id (or all, when -1)
        uint32_t cell_range_begin = kv_self.size;
        for (uint32_t i = 0; i < kv_self.size; ++i) {
            const auto & cell = kv_self.cells[i];
            if ((seq_id == -1 && !cell.is_empty()) || cell.has_seq_id(seq_id)) {
                ++cell_count;
                if (cell_range_begin == kv_self.size) {
                    cell_range_begin = i;
                }
            } else {
                if (cell_range_begin != kv_self.size) {
                    cell_ranges.emplace_back(cell_range_begin, i);
                    cell_range_begin = kv_self.size;
                }
            }
        }
        if (cell_range_begin != kv_self.size) {
            cell_ranges.emplace_back(cell_range_begin, kv_self.size);
        }

        // DEBUG CHECK: Sum of cell counts in ranges should equal the total cell count
        uint32_t cell_count_check = 0;
        for (const auto & range : cell_ranges) {
            cell_count_check += range.second - range.first;
        }
        GGML_ASSERT(cell_count == cell_count_check);

        if (kv_self.any_compacted()) {
            const uint32_t live_rows = kv_self.live_swa();
            write(&LLAMA_SWA_COMPACT_LAYOUT_MAGIC, sizeof(LLAMA_SWA_COMPACT_LAYOUT_MAGIC));
            write(&kv_self.size_swa, sizeof(kv_self.size_swa));
            write(&live_rows, sizeof(live_rows));
            write(&kv_self.pos_base_swa, sizeof(kv_self.pos_base_swa));
            write(&kv_self.head_swa, sizeof(kv_self.head_swa));
        }

        write(&cell_count, sizeof(cell_count));

        write_kv_cache_meta(kv_self, cell_ranges, seq_id);
        write_kv_cache_data(ctx, cell_ranges, seq_id, flags);
    }
};

struct llama_data_read {
    virtual const uint8_t * read(size_t size) = 0;
    virtual void read_to(void * dst, size_t size) = 0;
    virtual size_t get_size_read() = 0;
    virtual ~llama_data_read() = default;

    std::vector<llama_pos> partial_keep_positions;

    void read_string(std::string & str) {
        uint32_t str_size;
        read_to(&str_size, sizeof(str_size));

        str.assign((const char *) read(str_size), str_size);
    }

    // validate model information
    void read_model_info(const struct llama_context * ctx) {
        std::string cur_arch_str = llama_model_arch_name(ctx->model.arch);
        std::string arch_str;
        read_string(arch_str);
        if (cur_arch_str != arch_str) {
            throw std::runtime_error(format("wrong model arch: '%s' instead of '%s'", arch_str.c_str(), cur_arch_str.c_str()));
        }
        // TODO: add more info which needs to be identical but which is not verified otherwise
    }

    void read_rng(std::mt19937 & rng) {
        std::string rng_str;
        read_string(rng_str);

        std::istringstream rng_ss(rng_str);
        rng_ss >> rng;

        if (rng_ss.fail()) {
            throw std::runtime_error("failed to load RNG state");
        }
    }

    void read_output_ids(struct llama_context * ctx) {
        std::vector<int32_t> output_pos;

        uint32_t n_outputs;
        read_to(&n_outputs, sizeof(n_outputs));

        if (n_outputs > llama_output_reserve(*ctx, n_outputs)) {
            throw std::runtime_error("could not reserve outputs");
        }

        if (n_outputs) {
            output_pos.resize(n_outputs);
            read_to(output_pos.data(), n_outputs * sizeof(int32_t));

            for (int32_t i = 0; i < (int32_t) output_pos.size(); ++i) {
                int32_t id = output_pos[i];
                if ((uint32_t) id >= ctx->cparams.n_batch) {
                    throw std::runtime_error(format("invalid output id, %d does not fit in batch size of %u", id, ctx->cparams.n_batch));
                }
                ctx->output_ids[id] = i;
            }

            ctx->n_outputs = n_outputs;
        }
    }

    void read_logits(struct llama_context * ctx) {
        uint64_t logits_size;
        read_to(&logits_size, sizeof(logits_size));

        if (ctx->logits_size < logits_size) {
            throw std::runtime_error("logits buffer too small");
        }

        if (logits_size) {
            read_to(ctx->logits, logits_size * sizeof(float));
        }
    }

    void read_embeddings(struct llama_context * ctx) {
        uint64_t embeddings_size;
        read_to(&embeddings_size, sizeof(embeddings_size));

        if (ctx->embd_size < embeddings_size) {
            throw std::runtime_error("embeddings buffer too small");
        }

        const uint64_t row_width = llama_output_embd_width(*ctx);
        if (row_width == 0 || (embeddings_size % row_width) != 0) {
            throw std::runtime_error("invalid embeddings payload size");
        }

        ctx->n_outputs_embd = embeddings_size / row_width;

        if (embeddings_size) {
            read_to(ctx->embd, embeddings_size * sizeof(float));
        }
    }

    // A partial restore carries no K/V, so keep the sequence's own cells instead of allocating new ones
    bool read_kv_cache_meta_partial_keep(struct llama_context * ctx, uint32_t cell_count, llama_seq_id dest_seq_id) {
        struct llama_kv_cache & kv_self = ctx->kv_self;
        if (cell_count > kv_self.size) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
            return false;
        }
        partial_keep_positions.clear();
        std::vector<llama_pos> saved(cell_count);
        for (uint32_t i = 0; i < cell_count; ++i) {
            uint32_t n_seq_id;
            read_to(&saved[i], sizeof(saved[i]));
            read_to(&n_seq_id, sizeof(n_seq_id));
            if (n_seq_id != 0) {
                LLAMA_LOG_ERROR("%s: invalid seq_id-agnostic kv cell\n", __func__);
                return false;
            }
        }
        partial_keep_positions = saved;
        if (cell_count == 0) {
            llama_kv_cache_seq_rm(kv_self, dest_seq_id, -1, -1);
            return true;
        }
        std::unordered_set<llama_pos> have;
        llama_pos max_saved = saved[0];
        for (uint32_t i = 0; i < kv_self.size; ++i) {
            if (kv_self.cells[i].has_seq_id(dest_seq_id)) {
                have.insert(kv_self.cells[i].pos);
            }
        }
        for (auto pos : saved) {
            max_saved = std::max(max_saved, pos);
            if (!have.count(pos)) {
                LLAMA_LOG_WARN("%s: seq %d has no cell at saved position %d; refusing partial restore\n", __func__, dest_seq_id, pos);
                return false;
            }
        }
        if (!llama_kv_cache_seq_rm(kv_self, dest_seq_id, max_saved + 1, -1)) {
            LLAMA_LOG_WARN("%s: could not drop seq %d cells past %d; refusing partial restore\n", __func__, dest_seq_id, max_saved);
            return false;
        }
        return true;
    }

    bool read_kv_cache_meta(struct llama_context * ctx, uint32_t cell_count, llama_seq_id dest_seq_id = -1) {
        struct llama_kv_cache & kv_self = ctx->kv_self;

        if (dest_seq_id != -1) {
            // single sequence

            if (cell_count == 0 && ctx->model.arch == LLM_ARCH_OPENPANGU) {
                LLAMA_LOG_ERROR("%s: openPangu sequence state carries no kv cells\n", __func__);
                return false;
            }

            if (cell_count > kv_self.size) {
                LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
                return false;
            }

            llama_kv_cache_seq_rm(kv_self, dest_seq_id, -1, -1);

            if (cell_count == 0) {
                // an empty sequence state only clears the destination seq;
                // the find_slot + cells asserts below index batch.pos[0], which
                // does not exist for an empty batch
                return true;
            }

            llama_batch batch = llama_batch_init(cell_count, 0, 1);
            batch.n_tokens = cell_count;
            bool disordered = false;
            for (uint32_t i = 0; i < cell_count; ++i) {
                llama_pos pos;
                uint32_t n_seq_id;

                read_to(&pos, sizeof(pos));
                read_to(&n_seq_id, sizeof(n_seq_id));

                if (n_seq_id != 0) {
                    llama_batch_free(batch);
                    LLAMA_LOG_ERROR("%s: invalid seq_id-agnostic kv cell\n", __func__);
                    return false;
                }

                if (i > 0 && pos < batch.pos[i - 1]) {
                    disordered = true;
                }
                batch.token[i] = -1;
                batch.pos[i] = pos;
                batch.n_seq_id[i] = 1;
                batch.seq_id[i][0] = dest_seq_id;
            }
            if (!llama_kv_cache_find_slot(kv_self, batch)) {
                llama_batch_free(batch);
                LLAMA_LOG_ERROR("%s: failed to find available cells in kv cache\n", __func__);
                return false;
            }
            if (kv_self.recurrent) {
                // llama_kv_cache_find_slot() leaves seq_id bookkeeping to llama_set_inputs(),
                // but restored state has no input batch to do that.
                kv_self.cells[dest_seq_id].seq_id.insert(dest_seq_id);
            }
            if (disordered) {
                kv_self.cells_disordered = true;
            }

            // DEBUG CHECK: kv_self.head should be our first cell, kv_self.head + cell_count - 1 should be our last cell (verify seq_id and pos values)
            // Assume that this is one contiguous block of cells
            GGML_ASSERT(kv_self.head + cell_count <= kv_self.size);
            GGML_ASSERT(kv_self.cells[kv_self.head].pos == batch.pos[0]);
            GGML_ASSERT(kv_self.cells[kv_self.head + cell_count - 1].pos == batch.pos[cell_count - 1]);
            GGML_ASSERT(kv_self.cells[kv_self.head].has_seq_id(dest_seq_id));
            GGML_ASSERT(kv_self.cells[kv_self.head + cell_count - 1].has_seq_id(dest_seq_id));
            GGML_ASSERT(ctx->model.arch != LLM_ARCH_OPENPANGU || kv_self.head == 0);

            // Cleanup
            llama_batch_free(batch);
        } else {
            // whole KV cache restore

            if (cell_count > kv_self.size - kv_self.n_reserved) {
                LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
                return false;
            }

            llama_kv_cache_clear(kv_self);

            llama_pos prev_pos = -1;

            for (uint32_t i = 0; i < cell_count; ++i) {
                llama_kv_cell & cell = kv_self.cells[i];

                llama_pos pos;
                uint32_t  n_seq_id;

                read_to(&pos,      sizeof(pos));
                read_to(&n_seq_id, sizeof(n_seq_id));

                cell.pos = pos;

                if (pos < prev_pos) {
                    kv_self.cells_disordered = true;
                }
                prev_pos = pos;

                for (uint32_t j = 0; j < n_seq_id; ++j) {
                    llama_seq_id seq_id;
                    read_to(&seq_id, sizeof(seq_id));

                    if (seq_id < 0 || (uint32_t) seq_id >= llama_n_seq_max(ctx)) {
                        LLAMA_LOG_ERROR("%s: invalid seq_id, %d is out of range [0, %u)\n", __func__, seq_id, llama_n_seq_max(ctx));
                        return false;
                    }

                    cell.seq_id.insert(seq_id);
                }
            }

            kv_self.head = 0;
            kv_self.used = cell_count;
            kv_self.used_max = cell_count;
        }

        return true;
    }

    void read_kv_cache_data_split(llama_context * ctx, ggml_tensor * tensor, const uint8_t * data, size_t head, size_t row_size, int nrows, int il) {
        GGML_ASSERT(il >= 0 && il < int(ctx->model.layers.size()));
        GGML_ASSERT(ggml_internal_get_type_traits(tensor->type).row_meta_size == 0);
        std::vector<uint8_t> aux;
        auto extra = (ggml_split_tensor_t *)tensor->extra;
        if (ctx->model.is_mla_model()) {
            GGML_ASSERT(extra);
            GGML_ASSERT(ctx->cparams.mla_attn == 3);
            for (int id = 0; id < extra->n_device; ++id) {
                auto split = extra->splits[id];
                if (!split) continue;
                GGML_ASSERT(split->type == tensor->type);
                ggml_backend_tensor_set(split, data, head*row_size, nrows*row_size);
            }
            return;
        }
        bool is_recurrent =  ctx->model.hparams.recurrent_layer_arr[il];
        auto kv = is_recurrent ? nullptr : get_kv_cache_split_tensor(tensor, ctx->model.layers[il]);
        auto kv_extra = kv ? (ggml_split_tensor_t *)kv->extra : nullptr;
        GGML_ASSERT(extra && (is_recurrent || kv_extra));
        auto ne = kv ? kv->ne[1] : tensor->ne[0];
        size_t sum_ne = 0;
        size_t sum_split_row_size = 0;
        GGML_ASSERT(row_size == ggml_row_size(tensor->type, ne));
        for (int id = 0; id < extra->n_device; ++id) {
            auto split = extra->splits[id];
            auto kv_split = kv_extra ? kv_extra->splits[id] : nullptr;
            GGML_ASSERT((split && (kv_split || is_recurrent)) || (!split && !kv_split));
            if (!split) continue;
            GGML_ASSERT(split->type == tensor->type);
            auto ne_split = kv_split ? kv_split->ne[1] : split->ne[0];
            auto split_row_size = ggml_row_size(tensor->type, ne_split);
            aux.resize(split_row_size*nrows);
            auto src = data + sum_split_row_size;
            auto dst = aux.data();
            for (int row = 0; row < nrows; ++row) {
                std::memcpy(dst, src, split_row_size);
                dst += split_row_size;
                src += row_size;
            }
            ggml_backend_tensor_set(split, aux.data(), head*split_row_size, nrows*split_row_size);
            sum_ne += ne_split;
            sum_split_row_size += split_row_size;
        }
        GGML_ASSERT(sum_ne == ne);
        GGML_ASSERT(sum_split_row_size == row_size);
    }

    bool read_openpangu_state(
            struct llama_context * ctx,
                 uint32_t n_layer,
             llama_seq_id seq_id,
                      bool read_dsa_marker) {
        struct llama_kv_cache & kv_self = ctx->kv_self;

        uint32_t state_magic_ref = 0;
        llama_pos state_pos_ref = -1;
        read_to(&state_magic_ref, sizeof(state_magic_ref));
        read_to(&state_pos_ref, sizeof(state_pos_ref));

        if (state_magic_ref != LLAMA_OPENPANGU_PARTIAL_STATE_MAGIC) {
            LLAMA_LOG_ERROR("%s: incompatible openPangu state geometry\n", __func__);
            return false;
        }

        const llama_pos state_pos = llama_kv_openpangu_state_pos(kv_self, seq_id);
        if (state_pos_ref != state_pos) {
            LLAMA_LOG_ERROR("%s: openPangu state position mismatch (saved at %d, restoring at %d)\n",
                    __func__, (int) state_pos_ref, (int) state_pos);
            return false;
        }

        std::vector<uint64_t> s_size_rows(n_layer, 0);
        std::vector<uint32_t> s_rows(n_layer, 0);

        for (uint32_t il = 0; il < n_layer; ++il) {
            const bool has_s_cache = il < kv_self.s_l.size() && kv_self.s_l[il] != nullptr;

            int32_t s_type_i_ref;
            uint64_t s_size_row_ref;
            uint32_t s_rows_ref;
            read_to(&s_type_i_ref, sizeof(s_type_i_ref));
            read_to(&s_size_row_ref, sizeof(s_size_row_ref));
            read_to(&s_rows_ref, sizeof(s_rows_ref));

            const int32_t s_type_i = has_s_cache ? (int32_t) kv_self.s_l[il]->type : -1;
            const uint64_t s_size_row = has_s_cache
                ? ggml_row_size(kv_self.s_l[il]->type, kv_self.s_l[il]->ne[0])
                : 0;
            const uint32_t n_slots = has_s_cache ? (uint32_t) kv_self.s_l[il]->ne[1] : 0;
            const uint32_t expected_rows = has_s_cache && seq_id >= 0 && (uint32_t) seq_id < n_slots ? 1 : 0;

            if (s_type_i_ref != s_type_i ||
                s_size_row_ref != s_size_row ||
                s_rows_ref != expected_rows) {
                LLAMA_LOG_ERROR("%s: incompatible openPangu state geometry at layer %u\n", __func__, il);
                return false;
            }

            s_size_rows[il] = s_size_row;
            s_rows[il] = expected_rows;
        }

        if (read_dsa_marker) {
            uint32_t dsa_indexer_state_ref = 0;
            read_to(&dsa_indexer_state_ref, sizeof(dsa_indexer_state_ref));
            const uint32_t dsa_indexer_state = !kv_self.kr_l.empty() ? 1 : 0;
            if (dsa_indexer_state_ref != dsa_indexer_state) {
                LLAMA_LOG_ERROR("%s: incompatible openPangu state geometry\n", __func__);
                return false;
            }
        }

        size_t payload_size = 0;
        for (uint32_t il = 0; il < n_layer; ++il) {
            if (s_rows[il] != 0) {
                payload_size += (size_t) s_size_rows[il];
            }
        }
        const uint8_t * payload = read(payload_size);

        size_t payload_offset = 0;
        for (uint32_t il = 0; il < n_layer; ++il) {
            if (s_rows[il] == 0) {
                continue;
            }

            const size_t s_size_row = (size_t) s_size_rows[il];
            const uint32_t s_dst_row = (uint32_t) seq_id;
            if (kv_self.s_l[il]->extra) {
                read_kv_cache_data_split(ctx, kv_self.s_l[il], payload + payload_offset, s_dst_row, s_size_row, 1, il);
            } else {
                ggml_backend_tensor_set(kv_self.s_l[il], payload + payload_offset, (size_t) s_dst_row * s_size_row, s_size_row);
            }
            payload_offset += s_size_row;
        }
        return true;
    }

    bool read_kv_cache_data(struct llama_context * ctx, uint32_t cell_count, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) {
        const struct llama_hparams & hparams = ctx->model.hparams;
        struct llama_kv_cache & kv_self = ctx->kv_self;
        bool need_kv = (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0;
        // v_state: 0 -> not transposed V cache
        //          1 -> transposed V cache
        //          2 -> no V cache (as it may be the case with MLA)
        uint32_t v_state;
        uint32_t n_layer;
        read_to(&v_state, sizeof(v_state));
        read_to(&n_layer, sizeof(n_layer));

        if (n_layer != kv_self.k_l.size()) {
            LLAMA_LOG_ERROR("%s: mismatched layer count (%u instead of %u)\n", __func__, n_layer, hparams.n_layer);
            return false;
        }
        if (cell_count > kv_self.size - kv_self.n_reserved) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache to restore state (%u > %u)\n", __func__, cell_count, kv_self.size - kv_self.n_reserved);
            return false;
        }

        // v_state == 2 means the writer had no V cache at all. Transposition is meaningless in that
        // case, and kv_self.v_trans is independent of whether v_l was ever allocated, so it says
        // nothing about compatibility here. V cache presence has to match in both directions;
        // transposition only has to match when there actually is a V cache on both sides.
        if (((v_state == 2) != kv_self.v_l.empty()) ||
            (v_state != 2 && kv_self.v_trans != (v_state == 1))) {
            LLAMA_LOG_ERROR("%s: incompatible V cache state (v_state = %u, v_l %s, v_trans = %d)\n",
                    __func__, v_state, kv_self.v_l.empty() ? "empty" : "present", (int) kv_self.v_trans);
            return false;
        }

        const bool openpangu_partial = llama_kv_has_openpangu_partial_state(kv_self, ctx->model.arch, flags);

        // For each layer, read the keys for each cell, one row is one cell, read as one contiguous block
        for (uint32_t il = 0; il < n_layer; ++il) {
            const uint32_t n_embd_k_gqa = llama_kv_k_row_embd(ctx->model, hparams, il);
            const uint32_t n_embd_head_qk_rope = hparams.n_rot;
            const uint32_t kv_lora_rank = hparams.n_lora_kv;
            // a recurrent layer of the standard Mamba-2 layout keeps its rolling conv window in
            // k_l, so that slot is not a K cache; tie this to the layout, not to the arch
            const bool has_k_cache = kv_self.k_l[il] != nullptr &&
                !(hparams.is_recurrent((uint32_t) il) && !hparams.use_qnext_state_layout && hparams.n_embd_k_s() > 0) &&
                (need_kv || (!openpangu_partial && kv_self.is_compacted((int) il)));


            // Read type of key
            int32_t k_type_i_ref;
            read_to(&k_type_i_ref, sizeof(k_type_i_ref));
            if (!has_k_cache) {
                if (k_type_i_ref != -1) {
                    LLAMA_LOG_ERROR("%s: missing key cache for layer %d\n", __func__, il);
                    return false;
                }
            } else {
                const int32_t k_type_i = (int32_t) kv_self.k_l[il]->type;
                if (k_type_i != k_type_i_ref) {
                    LLAMA_LOG_ERROR("%s: mismatched key type (%d != %d, layer %d)\n", __func__, k_type_i, k_type_i_ref, il);
                    return false;
                }
            }

            // Read row size of key
            uint64_t k_size_row_ref;
            read_to(&k_size_row_ref, sizeof(k_size_row_ref));
            if (!has_k_cache) {
                if (k_size_row_ref != 0) {
                    LLAMA_LOG_ERROR("%s: expected empty key row size for layer %d\n", __func__, il);
                    return false;
                }
                continue;
            }
            const size_t k_size_row = (ctx->cparams.mla_attn == 0) ? ggml_row_size(kv_self.k_l[il]->type, n_embd_k_gqa) : ggml_row_size(kv_self.k_l[il]->type, kv_lora_rank + n_embd_head_qk_rope);
            if (k_size_row != k_size_row_ref) {
                LLAMA_LOG_ERROR("%s: mismatched key row size (%zu != %zu, layer %d)\n", __func__, k_size_row, (size_t) k_size_row_ref, il);
                return false;
            }

            const bool     k_compact = kv_self.is_compacted((int) il);
            const uint32_t k_rows    = k_compact ? kv_self.live_swa() : cell_count;
            const uint32_t k_dst     = k_compact ? kv_self.sink_rows  : kv_self.head;

            if (k_rows) {
                // Read and set the keys for the whole cell range
                if (kv_self.k_l[il]->extra) {
                    read_kv_cache_data_split(ctx, kv_self.k_l[il], read(k_rows * k_size_row), k_dst, k_size_row, k_rows, il);
                } else {
                    ggml_backend_tensor_set(kv_self.k_l[il], read(k_rows * k_size_row), k_dst * k_size_row, k_rows * k_size_row);
                }
            }
        }

        if (v_state == 0) {
            for (uint32_t il = 0; il < n_layer; ++il) {
                const uint32_t n_embd_v_gqa = llama_kv_v_row_embd(ctx->model, hparams, il);
                const bool has_v_cache = kv_self.v_l[il] != nullptr && (need_kv || kv_self.is_compacted((int) il));

                // Read type of value
                int32_t v_type_i_ref;
                read_to(&v_type_i_ref, sizeof(v_type_i_ref));
                if (!has_v_cache) {
                    if (v_type_i_ref != -1) {
                        LLAMA_LOG_ERROR("%s: missing value cache for layer %d\n", __func__, il);
                        return false;
                    }
                } else {
                    const int32_t v_type_i = (int32_t) kv_self.v_l[il]->type;
                    if (v_type_i != v_type_i_ref) {
                        LLAMA_LOG_ERROR("%s: mismatched value type (%d != %d, layer %d)\n", __func__, v_type_i, v_type_i_ref, il);
                        return false;
                    }
                }

                // Read row size of value
                uint64_t v_size_row_ref;
                read_to(&v_size_row_ref, sizeof(v_size_row_ref));
                if (!has_v_cache) {
                    if (v_size_row_ref != 0) {
                        LLAMA_LOG_ERROR("%s: expected empty value row size for layer %d\n", __func__, il);
                        return false;
                    }
                    continue;
                }
                const size_t v_size_row = ggml_row_size(kv_self.v_l[il]->type, n_embd_v_gqa);
                if (v_size_row != v_size_row_ref) {
                    LLAMA_LOG_ERROR("%s: mismatched value row size (%zu != %zu, layer %d)\n", __func__, v_size_row, (size_t) v_size_row_ref, il);
                    return false;
                }

                const bool     v_compact = kv_self.is_compacted((int) il);
                const uint32_t v_rows    = v_compact ? kv_self.live_swa() : cell_count;
                const uint32_t v_dst     = v_compact ? kv_self.sink_rows  : kv_self.head;

                if (v_rows) {
                    // Read and set the values for the whole cell range
                    if (kv_self.v_l[il]->extra) {
                        read_kv_cache_data_split(ctx, kv_self.v_l[il], read(v_rows * v_size_row), v_dst, v_size_row, v_rows, il);
                    } else {
                        ggml_backend_tensor_set(kv_self.v_l[il], read(v_rows * v_size_row), v_dst * v_size_row, v_rows * v_size_row);
                    }
                }
            }
        }
        else if (v_state == 1) {
            // For each layer, read the values for each cell (transposed)
            for (uint32_t il = 0; il < n_layer; ++il) {
                const uint32_t n_embd_v_gqa = llama_kv_v_row_embd(ctx->model, hparams, il);
                const bool has_v_cache = kv_self.v_l[il] != nullptr && (need_kv || kv_self.is_compacted((int) il));

                // Read type of value
                int32_t v_type_i_ref;
                read_to(&v_type_i_ref, sizeof(v_type_i_ref));
                if (!has_v_cache) {
                    if (v_type_i_ref != -1) {
                        LLAMA_LOG_ERROR("%s: missing transposed value cache for layer %d\n", __func__, il);
                        return false;
                    }
                } else {
                    const int32_t v_type_i = (int32_t) kv_self.v_l[il]->type;
                    if (v_type_i != v_type_i_ref) {
                        LLAMA_LOG_ERROR("%s: mismatched value type (%d != %d, layer %d)\n", __func__, v_type_i, v_type_i_ref, il);
                        return false;
                    }
                }

                // Read element size of value
                uint32_t v_size_el_ref;
                read_to(&v_size_el_ref, sizeof(v_size_el_ref));
                if (!has_v_cache) {
                    if (v_size_el_ref != 0) {
                        LLAMA_LOG_ERROR("%s: expected empty transposed value element size for layer %d\n", __func__, il);
                        return false;
                    }
                } else {
                    const size_t v_size_el = ggml_type_size(kv_self.v_l[il]->type);
                    if (v_size_el != v_size_el_ref) {
                        LLAMA_LOG_ERROR("%s: mismatched value element size (%zu != %zu, layer %d)\n", __func__, v_size_el, (size_t) v_size_el_ref, il);
                        return false;
                    }
                }

                // Read GQA embedding size
                uint32_t n_embd_v_gqa_ref;
                read_to(&n_embd_v_gqa_ref, sizeof(n_embd_v_gqa_ref));
                if (!has_v_cache) {
                    if (n_embd_v_gqa_ref != 0) {
                        LLAMA_LOG_ERROR("%s: expected empty transposed value rows for layer %d\n", __func__, il);
                        return false;
                    }
                    continue;
                }
                if (n_embd_v_gqa != n_embd_v_gqa_ref) {
                    LLAMA_LOG_ERROR("%s: mismatched GQA embedding size (%u != %u, layer %d)\n", __func__, n_embd_v_gqa, n_embd_v_gqa_ref, il);
                    return false;
                }

                const bool     v_compact = kv_self.is_compacted((int) il);
                const uint32_t v_rows    = v_compact ? kv_self.live_swa() : cell_count;
                const uint32_t v_dst     = v_compact ? kv_self.sink_rows  : kv_self.head;

                if (v_rows) {
                    const size_t v_size_el = ggml_type_size(kv_self.v_l[il]->type);
                    if (kv_self.v_l[il]->extra) {
                        throw std::runtime_error("Transposed V cache is not sypported with split mode 'graph'");
                    }
                    // For each row in the transposed matrix, read the values for the whole cell range
                    const uint32_t kv_size = kv_self.rows((int) il);
                    for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                        const size_t dst_offset = (v_dst + (size_t) j * kv_size) * v_size_el;
                        ggml_backend_tensor_set(kv_self.v_l[il], read(v_rows * v_size_el), dst_offset, v_rows * v_size_el);
                    }
                }
            }
        }

        uint32_t qnext_state_ref = 0;
        read_to(&qnext_state_ref, sizeof(qnext_state_ref));

        const bool has_qnext_state = llama_kv_has_qnext_state_storage(kv_self) || openpangu_partial;
        if ((qnext_state_ref != 0) != has_qnext_state) {
            LLAMA_LOG_ERROR("%s: incompatible qwen3next state cache presence\n", __func__);
            return false;
        }

        if (openpangu_partial) {
            return read_openpangu_state(ctx, n_layer, seq_id, true);
        }

        if (qnext_state_ref != 0) {
            for (uint32_t il = 0; il < n_layer; ++il) {
                const bool has_s_cache = il < kv_self.s_l.size() && kv_self.s_l[il] != nullptr;

                int32_t s_type_i_ref;
                read_to(&s_type_i_ref, sizeof(s_type_i_ref));
                if (!has_s_cache) {
                    if (s_type_i_ref != -1) {
                        LLAMA_LOG_ERROR("%s: missing qwen3next state cache for layer %d\n", __func__, il);
                        return false;
                    }
                } else {
                    const int32_t s_type_i = (int32_t) kv_self.s_l[il]->type;
                    if (s_type_i != s_type_i_ref) {
                        LLAMA_LOG_ERROR("%s: mismatched qwen3next state type (%d != %d, layer %d)\n", __func__, s_type_i, s_type_i_ref, il);
                        return false;
                    }
                }

                uint64_t s_size_row_ref;
                read_to(&s_size_row_ref, sizeof(s_size_row_ref));

                const uint64_t s_size_row = has_s_cache ? ggml_row_size(kv_self.s_l[il]->type, kv_self.s_l[il]->ne[0]) : 0;
                if (s_size_row != s_size_row_ref) {
                    LLAMA_LOG_ERROR("%s: mismatched qwen3next state row size (%zu != %zu, layer %d)\n",
                            __func__, (size_t) s_size_row, (size_t) s_size_row_ref, il);
                    return false;
                }

                uint32_t s_rows_ref;
                read_to(&s_rows_ref, sizeof(s_rows_ref));

                uint32_t s_rows = 0;
                uint32_t s_dst_row = 0;
                if (has_s_cache) {
                    const uint32_t n_slots = (uint32_t) kv_self.s_l[il]->ne[1];
                    if (seq_id == -1) {
                        s_rows = n_slots;
                    } else if (llama_kv_qnext_seq_id_in_range(kv_self, seq_id)) {
                        s_rows = 1;
                        s_dst_row = (uint32_t) seq_id;
                    }
                }

                if (s_rows_ref != s_rows) {
                    LLAMA_LOG_ERROR("%s: mismatched qwen3next state row count (%u != %u, layer %d)\n", __func__, s_rows, s_rows_ref, il);
                    return false;
                }

                if (s_rows > 0) {
                    const size_t s_data_size = s_rows * s_size_row;
                    const size_t s_dst_offset = (size_t) s_dst_row * s_size_row;
                    if (kv_self.s_l[il]->extra) {
                        read_kv_cache_data_split(ctx, kv_self.s_l[il], read(s_data_size), s_dst_row, s_size_row, s_rows, il);
                    } else {
                        ggml_backend_tensor_set(kv_self.s_l[il], read(s_data_size), s_dst_offset, s_data_size);
                    }
                }
            }
        }

        // standard-layout recurrent layers (Nemotron-H): the rolling conv state lives in k_l
        if (qnext_state_ref != 0) {
            for (uint32_t il = 0; il < n_layer; ++il) {
                const bool has_conv_cache = il < kv_self.k_l.size() && kv_self.k_l[il] != nullptr &&
                    il < (uint32_t) hparams.n_layer && hparams.is_recurrent(il) &&
                    !hparams.use_qnext_state_layout && hparams.n_embd_k_s() > 0;

                int32_t c_type_i_ref = 0;
                read_to(&c_type_i_ref, sizeof(c_type_i_ref));
                if (!has_conv_cache) {
                    if (c_type_i_ref != -1) {
                        LLAMA_LOG_ERROR("%s: missing conv state cache for layer %d\n", __func__, il);
                        return false;
                    }
                } else {
                    const int32_t c_type_i = (int32_t) kv_self.k_l[il]->type;
                    if (c_type_i != c_type_i_ref) {
                        LLAMA_LOG_ERROR("%s: mismatched conv state type (%d != %d, layer %d)\n", __func__, c_type_i, c_type_i_ref, il);
                        return false;
                    }
                }

                uint64_t c_size_row_ref = 0;
                read_to(&c_size_row_ref, sizeof(c_size_row_ref));

                const uint64_t c_size_row = has_conv_cache ? ggml_row_size(kv_self.k_l[il]->type, kv_self.k_l[il]->ne[0]) : 0;
                if (c_size_row != c_size_row_ref) {
                    LLAMA_LOG_ERROR("%s: mismatched conv state row size (%zu != %zu, layer %d)\n",
                            __func__, (size_t) c_size_row, (size_t) c_size_row_ref, il);
                    return false;
                }

                uint32_t c_rows_ref = 0;
                read_to(&c_rows_ref, sizeof(c_rows_ref));

                uint32_t c_rows = 0;
                uint32_t c_dst_row = 0;
                if (has_conv_cache) {
                    const uint32_t n_slots = (uint32_t) kv_self.k_l[il]->ne[1];
                    if (seq_id == -1) {
                        c_rows = n_slots;
                    } else if (llama_kv_qnext_seq_id_in_range(kv_self, seq_id)) {
                        c_rows = 1;
                        c_dst_row = (uint32_t) seq_id;
                    }
                }

                if (c_rows_ref != c_rows) {
                    LLAMA_LOG_ERROR("%s: mismatched conv state row count (%u != %u, layer %d)\n", __func__, c_rows, c_rows_ref, il);
                    return false;
                }

                if (c_rows > 0) {
                    const size_t c_data_size = c_rows * c_size_row;
                    const size_t c_dst_offset = (size_t) c_dst_row * c_size_row;
                    ggml_backend_tensor_set(kv_self.k_l[il], read(c_data_size), c_dst_offset, c_data_size);
                }
            }
        }

        // DSA lightning-indexer key cache (kv_self.kr_l).
        uint32_t dsa_indexer_state_ref = 0;
        read_to(&dsa_indexer_state_ref, sizeof(dsa_indexer_state_ref));

        const bool has_dsa_indexer = !kv_self.kr_l.empty();
        if ((dsa_indexer_state_ref != 0) != has_dsa_indexer) {
            LLAMA_LOG_ERROR("%s: incompatible DSA indexer key cache presence (file=%u, model=%d)\n",
                    __func__, dsa_indexer_state_ref, has_dsa_indexer ? 1 : 0);
            return false;
        }

        if (dsa_indexer_state_ref != 0) {
            for (uint32_t il = 0; il < n_layer; ++il) {
                const bool has_kr_cache = need_kv && il < kv_self.kr_l.size() && kv_self.kr_l[il] != nullptr;
                if (!has_kr_cache) continue;

                int32_t kr_type_i_ref;
                read_to(&kr_type_i_ref, sizeof(kr_type_i_ref));
                const int32_t kr_type_i = (int32_t) kv_self.kr_l[il]->type;
                if (kr_type_i != kr_type_i_ref) {
                    LLAMA_LOG_ERROR("%s: mismatched DSA indexer key type (%d != %d, layer %d)\n", __func__, kr_type_i, kr_type_i_ref, il);
                    return false;
                }

                uint64_t kr_size_row_ref;
                read_to(&kr_size_row_ref, sizeof(kr_size_row_ref));
                const size_t kr_size_row = ggml_row_size(kv_self.kr_l[il]->type, kv_self.kr_l[il]->ne[0]);
                if (kr_size_row != kr_size_row_ref) {
                    LLAMA_LOG_ERROR("%s: mismatched DSA indexer key row size (%zu != %zu, layer %d)\n", __func__, kr_size_row, (size_t) kr_size_row_ref, il);
                    return false;
                }

                if (cell_count) {
                    if (kv_self.kr_l[il]->extra) {
                        read_kv_cache_data_split(ctx, kv_self.kr_l[il], read(cell_count * kr_size_row), kv_self.head, kr_size_row, cell_count, il);
                    } else {
                        ggml_backend_tensor_set(kv_self.kr_l[il], read(cell_count * kr_size_row), kv_self.head * kr_size_row, cell_count * kr_size_row);
                    }
                }
            }
        }

        // the pooled block keys are derived from the indexer keys restored just above, and the
        // builder rebuilds only the blocks an ubatch writes into, so the next graph must pool
        // every block once
        ctx->qsa_pooled_stale = !kv_self.kp_l.empty();

        if (ctx->model.arch == LLM_ARCH_OPENPANGU &&
            !read_openpangu_state(ctx, n_layer, seq_id, false)) {
            return false;
        }

        // DSV4 compressed indexer cache (only present for DSV4 models)
        if (llm_arch_is_dsv4(ctx->model.arch)) {

            auto & cache = ctx->dsv4.cache;
            if (cache.cache_ctx == nullptr) {
                LLAMA_LOG_ERROR("%s: DSV4 cache not initialized\n", __func__);
                return false;
            }

            uint32_t dsv4_magic_or_n_layer;
            read_to(&dsv4_magic_or_n_layer, sizeof(dsv4_magic_or_n_layer));
            const bool dsv4_ver2 = (dsv4_magic_or_n_layer == DSV4_STATE_MAGIC);
            uint32_t dsv4_ver = 1;
            uint32_t dsv4_n_layer = 0;
            if (dsv4_ver2) {
                read_to(&dsv4_ver, sizeof(dsv4_ver));
                if (dsv4_ver != DSV4_STATE_VER && dsv4_ver != DSV4_STATE_VER_SHARED &&
                    dsv4_ver != DSV4_STATE_VER_NO_TOK && dsv4_ver != DSV4_STATE_VER_SHARED_NO_TOK) {
                    LLAMA_LOG_ERROR("%s: DSV4 state version mismatch (%u)\n", __func__, dsv4_ver);
                    return false;
                }
                read_to(&dsv4_n_layer, sizeof(dsv4_n_layer));
            } else {
                dsv4_n_layer = dsv4_magic_or_n_layer;
            }
            if (dsv4_n_layer != n_layer) {
                LLAMA_LOG_ERROR("%s: DSV4 cache layer count mismatch (%u != %u)\n", __func__, dsv4_n_layer, n_layer);
                return false;
            }

            uint32_t dsv4_single_stream;
            read_to(&dsv4_single_stream, sizeof(dsv4_single_stream));

            int32_t dsv4_stream_idx;
            read_to(&dsv4_stream_idx, sizeof(dsv4_stream_idx));

            uint32_t dsv4_n_stream;
            read_to(&dsv4_n_stream, sizeof(dsv4_n_stream));
            if (dsv4_n_stream != cache.n_stream) {
                LLAMA_LOG_ERROR("%s: DSV4 cache stream count mismatch (%u != %u)\n", __func__, dsv4_n_stream, cache.n_stream);
                return false;
            }

            uint32_t dsv4_n_rows_csa = 0, dsv4_n_rows_hca = 0, dsv4_n_rows_lid = 0;
            if (dsv4_ver2) {
                uint32_t dsv4_csa_ratio, dsv4_hca_ratio;
                read_to(&dsv4_csa_ratio, sizeof(dsv4_csa_ratio));
                read_to(&dsv4_hca_ratio, sizeof(dsv4_hca_ratio));
                if (dsv4_csa_ratio != ctx->model.hparams.dsv4_csa_ratio ||
                    dsv4_hca_ratio != ctx->model.hparams.dsv4_hca_ratio) {
                    LLAMA_LOG_ERROR("%s: DSV4 compression ratio mismatch (csa %u != %u, hca %u != %u)\n",
                            __func__, dsv4_csa_ratio, ctx->model.hparams.dsv4_csa_ratio,
                            dsv4_hca_ratio, ctx->model.hparams.dsv4_hca_ratio);
                    return false;
                }
                uint32_t dsv4_shared_streams;
                read_to(&dsv4_shared_streams, sizeof(dsv4_shared_streams));
                if ((dsv4_shared_streams != 0) != ctx->model.hparams.dsv4_shared_streams) {
                    LLAMA_LOG_ERROR("%s: DSV4 shared-streams mismatch (file %u != model %u); refusing cross-restore between DeepSeek-V4 and V4.1 layouts\n",
                            __func__, dsv4_shared_streams, ctx->model.hparams.dsv4_shared_streams ? 1u : 0u);
                    return false;
                }
                read_to(&dsv4_n_rows_csa, sizeof(dsv4_n_rows_csa));
                read_to(&dsv4_n_rows_hca, sizeof(dsv4_n_rows_hca));
                read_to(&dsv4_n_rows_lid, sizeof(dsv4_n_rows_lid));
                if (dsv4_n_rows_csa > dsv4_cache_stream_rows(cache.csa_k, cache.n_stream) ||
                    dsv4_n_rows_hca > dsv4_cache_stream_rows(cache.hca_k, cache.n_stream) ||
                    dsv4_n_rows_lid > dsv4_cache_stream_rows(cache.lid_k, cache.n_stream)) {
                    LLAMA_LOG_ERROR("%s: DSV4 state row count exceeds cache (csa %u hca %u lid %u)\n",
                            __func__, dsv4_n_rows_csa, dsv4_n_rows_hca, dsv4_n_rows_lid);
                    return false;
                }
            }

            // Consistency check: per-stream data requires a destination seq_id
            if (dsv4_single_stream && seq_id == -1) {
                LLAMA_LOG_ERROR("%s: per-stream DSV4 cache cannot be restored to full KV cache\n", __func__);
                return false;
            }
            if (!dsv4_single_stream && seq_id != -1) {
                LLAMA_LOG_ERROR("%s: full-stream DSV4 cache cannot be restored to single sequence\n", __func__);
                return false;
            }

            // Destination stream: when restoring per-stream, write to seq_id's slot
            const int32_t dsv4_dst_stream = dsv4_single_stream ? (int32_t)seq_id : -1;

            const bool dsv4_shared_layout = dsv4_ver == DSV4_STATE_VER_SHARED || dsv4_ver == DSV4_STATE_VER_SHARED_NO_TOK;
            const bool dsv4_restores_streams = !ctx->model.hparams.dsv4_shared_streams || dsv4_shared_layout;
            if (dsv4_ver2 && dsv4_restores_streams) {
                llama_reset_dsv4_state(ctx, dsv4_dst_stream);
            }

            for (uint32_t il = 0; il < n_layer; ++il) {
                uint32_t layer_type;
                read_to(&layer_type, sizeof(layer_type));

                bool set_ok = true;
                auto set_tensor_stream = [&](struct ggml_tensor * tensor, uint32_t cap_rows = UINT32_MAX) {
                    if (!set_ok || tensor == nullptr) return;
                    if (dsv4_single_stream) {
                        size_t dst_offset, stream_size;
                        if (!dsv4_stream_offset_size(tensor, cache.n_stream, dsv4_dst_stream, dst_offset, stream_size)) {
                            set_ok = false;
                            return;
                        }
                        const size_t row_size = ggml_row_size(tensor->type, tensor->ne[0]);
                        const uint32_t stream_rows = row_size ? (uint32_t)(stream_size / row_size) : 0;
                        const uint32_t rrows = dsv4_ver2 ? std::min(stream_rows, cap_rows) : stream_rows;
                        if (rrows == 0) {
                            return;
                        }
                        ggml_backend_tensor_set(tensor, read((size_t) rrows * row_size), dst_offset, (size_t) rrows * row_size);
                    } else {
                        ggml_backend_tensor_set(tensor, read(ggml_nbytes(tensor)), 0, ggml_nbytes(tensor));
                    }
                };

                if (dsv4_shared_layout) {
                    if (layer_type & 1u) {
                        set_tensor_stream(cache.csa_k[il], dsv4_n_rows_csa);
                        set_tensor_stream(cache.csa_state_kv[il]);
                        set_tensor_stream(cache.csa_state_score[il]);
                    }
                    if (layer_type & 2u) {
                        set_tensor_stream(cache.hca_k[il], dsv4_n_rows_hca);
                        set_tensor_stream(cache.hca_state_kv[il]);
                        set_tensor_stream(cache.hca_state_score[il]);
                    }
                    if (layer_type & 4u) {
                        set_tensor_stream(cache.lid_k[il], dsv4_n_rows_lid);
                        set_tensor_stream(cache.lid_state_kv[il]);
                        set_tensor_stream(cache.lid_state_score[il]);
                    }
                } else if (layer_type == 1) {
                    set_tensor_stream(cache.csa_k[il], dsv4_n_rows_csa);
                    set_tensor_stream(cache.lid_k[il], dsv4_n_rows_lid);
                    set_tensor_stream(cache.csa_state_kv[il]);
                    set_tensor_stream(cache.csa_state_score[il]);
                    set_tensor_stream(cache.lid_state_kv[il]);
                    set_tensor_stream(cache.lid_state_score[il]);
                } else if (layer_type == 2) {
                    set_tensor_stream(cache.hca_k[il], dsv4_n_rows_hca);
                    set_tensor_stream(cache.hca_state_kv[il]);
                    set_tensor_stream(cache.hca_state_score[il]);
                }
                if (!set_ok) {
                    return false;
                }
            }

            if (dsv4_ver == DSV4_STATE_VER || dsv4_ver == DSV4_STATE_VER_SHARED) {
                const bool kept_cells = (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != 0 &&
                        seq_id != -1 && partial_keep_positions.size() == cell_count;
                std::unordered_map<llama_pos, uint32_t> pos_to_cell;
                if (kept_cells) {
                    for (uint32_t c = 0; c < kv_self.size; ++c) {
                        const llama_kv_cell & cell = kv_self.cells[c];
                        if (cell.pos >= 0 && cell.has_seq_id(seq_id)) {
                            pos_to_cell[cell.pos] = c;
                        }
                    }
                }
                for (uint32_t i = 0; i < cell_count; ++i) {
                    llama_token tok;
                    read_to(&tok, sizeof(tok));
                    if (kept_cells) {
                        const auto it = pos_to_cell.find(partial_keep_positions[i]);
                        if (it == pos_to_cell.end()) {
                            LLAMA_LOG_ERROR("%s: DSV4 partial restore missing cell for position %d\n",
                                    __func__, partial_keep_positions[i]);
                            return false;
                        }
                        kv_self.cells[it->second].tok = tok;
                    } else {
                        kv_self.cells[kv_self.head + i].tok = tok;
                    }
                }
            }
        }
        // PLE token history. A PLE model without this section is an incompatible state: refuse it
        // instead of computing the n-gram rows with eos placeholders.
        if (hparams.ple_ngram_size > 0) {
            uint32_t ple_magic = 0;
            uint32_t ple_version = 0;
            uint32_t n_entries = 0;
            read_to(&ple_magic,   sizeof(ple_magic));
            read_to(&ple_version, sizeof(ple_version));
            if (ple_magic != LLAMA_STATE_PLE_MAGIC || ple_version != LLAMA_STATE_PLE_VERSION) {
                LLAMA_LOG_ERROR("%s: sequence state has no PLE token history section (legacy state?)\n", __func__);
                return false;
            }
            read_to(&n_entries, sizeof(n_entries));
            if (seq_id >= 0 && n_entries != 1) {
                LLAMA_LOG_ERROR("%s: invalid PLE history entry count %u for single-sequence restore\n", __func__, n_entries);
                return false;
            }
            std::vector<std::pair<llama_seq_id, std::vector<llama_token>>> ple_entries;
            ple_entries.reserve(n_entries);
            for (uint32_t e = 0; e < n_entries; ++e) {
                llama_seq_id hist_seq = -1;
                uint32_t n_hist = 0;
                read_to(&hist_seq, sizeof(hist_seq));
                read_to(&n_hist, sizeof(n_hist));
                std::vector<llama_token> hist(n_hist);
                if (n_hist > 0) {
                    read_to(hist.data(), sizeof(llama_token) * n_hist);
                }
                // a single-sequence state is seq-id agnostic: re-home the history to the destination seq
                ple_entries.emplace_back(seq_id >= 0 ? seq_id : hist_seq, std::move(hist));
            }
            if (seq_id == -1) {
                ctx->ple_hist.clear();
            }
            for (auto & entry : ple_entries) {
                if (entry.second.empty()) {
                    ctx->ple_hist.erase(entry.first);
                } else {
                    ctx->ple_hist[entry.first] = std::move(entry.second);
                }
            }
        }

#ifdef GGML_NUMA_SHARD
        // the restore wrote node 0's KV copy directly: update the other nodes' copies
        llama_numa_resync_kv(kv_self, true);
#endif
        return true;
    }

    void read_kv_cache(struct llama_context * ctx, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) {
        uint32_t cell_count;
        read_to(&cell_count, sizeof(cell_count));

        const bool openpangu_partial = llama_kv_has_openpangu_partial_state(ctx->kv_self, ctx->model.arch, flags);
        const bool skip_meta_layout = cell_count == LLAMA_OPENPANGU_PARTIAL_LAYOUT_MAGIC;
        if (openpangu_partial != skip_meta_layout) {
            throw std::runtime_error("failed to restore kv cache: incompatible openPangu partial-state layout");
        }

        if (openpangu_partial) {
            if (!read_kv_cache_data(ctx, 0, seq_id, flags)) {
                throw std::runtime_error("failed to restore kv cache: openPangu partial state");
            }
            return;
        }

        struct llama_kv_cache & kv_self = ctx->kv_self;

        const bool compacted    = kv_self.any_compacted();
        const bool compact_blob = cell_count == LLAMA_SWA_COMPACT_LAYOUT_MAGIC;
        if (compacted != compact_blob) {
            throw std::runtime_error("failed to restore kv cache: incompatible compacted sliding-window layout");
        }

        uint32_t  restore_size_swa = 0;
        uint32_t  restore_live     = 0;
        llama_pos restore_pos_base = 0;
        uint32_t  restore_head_swa = 0;
        if (compact_blob) {
            read_to(&restore_size_swa, sizeof(restore_size_swa));
            read_to(&restore_live,     sizeof(restore_live));
            read_to(&restore_pos_base, sizeof(restore_pos_base));
            read_to(&restore_head_swa, sizeof(restore_head_swa));
            if (restore_size_swa != kv_self.size_swa) {
                throw std::runtime_error("failed to restore kv cache: compacted row count differs from this context");
            }
            if (restore_head_swa < kv_self.sink_rows || restore_head_swa > kv_self.size_swa ||
                restore_head_swa - kv_self.sink_rows != restore_live) {
                throw std::runtime_error("failed to restore kv cache: inconsistent compacted window state");
            }
            read_to(&cell_count, sizeof(cell_count));
            if (restore_pos_base < 0 ||
                (uint64_t) restore_pos_base + restore_live != (uint64_t) cell_count) {
                throw std::runtime_error("failed to restore kv cache: compacted window base inconsistent with cell count");
            }
        }

        // scalars before rows: they set the placement offset, and seq_rm inside meta resets head_swa
        partial_keep_positions.clear();
        const bool partial_keep = (ctx->model.arch == LLM_ARCH_QWEN4EXP || llm_arch_is_dsv4(ctx->model.arch)) &&
                (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != 0 && seq_id != -1 && !compact_blob;
        bool res = partial_keep ? read_kv_cache_meta_partial_keep(ctx, cell_count, seq_id)
                                : read_kv_cache_meta(ctx, cell_count, seq_id);
        if (res && compact_blob) {
            kv_self.pos_base_swa = restore_pos_base;
            kv_self.head_swa     = restore_head_swa;
        }
        res = res && read_kv_cache_data(ctx, cell_count, seq_id, flags);

        if (!res) {
            if (seq_id == -1) {
                llama_kv_cache_clear(ctx);
            } else {
                llama_kv_cache_seq_rm(ctx, seq_id, -1, -1);
            }
            throw std::runtime_error("failed to restore kv cache");
        }
    }
};

struct llama_data_write_dummy : llama_data_write {
    size_t size_written = 0;

    llama_data_write_dummy() {}

    void write(const void * /* src */, size_t size) override {
        size_written += size;
    }

    void write_tensor_data(const struct ggml_tensor * /* tensor */, size_t /* offset */, size_t size, int /* il */) override {
        size_written += size;
    }

    size_t get_size_written() override {
        return size_written;
    }
};

struct llama_data_write_buffer : llama_data_write {
    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    const llama_model & model;

    std::vector<uint8_t> aux_buffer;

    llama_data_write_buffer(uint8_t * p, size_t len, const llama_model & _model) : ptr(p), buf_size(len), model(_model) {}

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor_data(const struct ggml_tensor * tensor, size_t offset, size_t size, int il) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        if (tensor->extra) {
            get_tensor_data_split(tensor, offset, size, il);
        } else {
            ggml_backend_tensor_get(tensor, ptr, offset, size);
        }
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void get_tensor_data_split(const ggml_tensor * tensor, size_t offset, size_t size, int il) {
        auto tt = ggml_internal_get_type_traits(tensor->type);
        if (tt.row_meta_size > 0) {
            throw std::runtime_error(std::string{"Split cache for type "} + ggml_type_name(tensor->type) + " is not supported");
        }
        GGML_ASSERT(il >= 0 && il < int(model.layers.size()));
        if (model.is_mla_model()) {
            // For MLA models, the cache is replicated on all GPUs when using split mode graph, so it is
            // enough to get the data from the 1st device that has a copy
            auto extra = (const ggml_split_tensor_t *)tensor->extra;
            for (int id = 0; id < extra->n_device; ++id) {
                if (extra->splits[id]) {
                    ggml_backend_tensor_get(extra->splits[id], ptr, offset, size);
                    break;
                }
            }
        }
        else if (model.hparams.recurrent_layer_arr[il]) {
            get_tensor_data_split(ptr, tensor, aux_buffer, offset, size);
        } else {
            auto kv = get_kv_cache_split_tensor(tensor, model.layers[il]);
            get_tensor_data_split(ptr, tensor, kv, aux_buffer, offset, size);
        }
    }

    static void get_tensor_data_split(uint8_t * ptr, const ggml_tensor * tensor, const ggml_tensor * kv,
            std::vector<uint8_t> & aux_buffer, size_t offset, size_t size) {
        auto ne = kv->ne[1];
        auto full_row_size = ggml_row_size(tensor->type, ne);
        GGML_ASSERT(offset % full_row_size == 0);
        GGML_ASSERT(size   % full_row_size == 0);
        auto first_row = offset / full_row_size;
        auto num_rows  = size / full_row_size;
        auto extra = (const ggml_split_tensor_t *)tensor->extra;
        auto kv_extra = (const ggml_split_tensor_t *)kv->extra;
        GGML_ASSERT(extra && kv_extra);
        size_t split_offset = 0;
        size_t total_size   = 0;
        for (int id = 0; id < extra->n_device; ++id) {
            auto split = extra->splits[id];
            auto kv_split = kv_extra->splits[id];
            GGML_ASSERT((split && kv_split) || (!split && !kv_split));
            if (!split) continue;
            GGML_ASSERT(split->type == tensor->type);
            auto split_row_size = ggml_row_size(tensor->type, kv_split->ne[1]);
            auto split_size = split_row_size * num_rows;
            if (split_size > aux_buffer.size()) aux_buffer.resize(split_size);
            ggml_backend_tensor_get(split, aux_buffer.data(), first_row*split_row_size, split_size);
            auto dst = ptr + split_offset;
            auto src = aux_buffer.data();
            for (int row = 0; row < (int)num_rows; ++row) {
                std::memcpy(dst, src, split_row_size);
                dst += full_row_size;
                src += split_row_size;
            }
            split_offset += split_row_size;
            total_size   += split_row_size * num_rows;
        }
        GGML_ASSERT(total_size == size);
    }
    static void get_tensor_data_split(uint8_t * ptr, const ggml_tensor * tensor,
            std::vector<uint8_t> & aux_buffer, size_t offset, size_t size) {
        auto ne = tensor->ne[0];
        auto full_row_size = ggml_row_size(tensor->type, ne);
        GGML_ASSERT(offset % full_row_size == 0);
        GGML_ASSERT(size   % full_row_size == 0);
        auto first_row = offset / full_row_size;
        auto num_rows  = size / full_row_size;
        auto extra = (const ggml_split_tensor_t *)tensor->extra;
        GGML_ASSERT(extra);
        size_t split_offset = 0;
        size_t total_size   = 0;
        for (int id = 0; id < extra->n_device; ++id) {
            auto split = extra->splits[id];
            if (!split) continue;
            GGML_ASSERT(split->type == tensor->type);
            auto split_row_size = ggml_row_size(tensor->type, split->ne[0]);
            auto split_size = split_row_size * num_rows;
            if (split_size > aux_buffer.size()) aux_buffer.resize(split_size);
            ggml_backend_tensor_get(split, aux_buffer.data(), first_row*split_row_size, split_size);
            auto dst = ptr + split_offset;
            auto src = aux_buffer.data();
            for (int row = 0; row < (int)num_rows; ++row) {
                std::memcpy(dst, src, split_row_size);
                dst += full_row_size;
                src += split_row_size;
            }
            split_offset += split_row_size;
            total_size   += split_row_size * num_rows;
        }
        GGML_ASSERT(total_size == size);
    }

    size_t get_size_written() override {
        return size_written;
    }
};

struct llama_data_read_buffer : llama_data_read {
    const uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    llama_data_read_buffer(const uint8_t * p, size_t len) : ptr(p), buf_size(len) {}

    const uint8_t * read(size_t size) override {
        const uint8_t * base_ptr = ptr;
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        ptr += size;
        size_read += size;
        buf_size -= size;
        return base_ptr;
    }

    void read_to(void * dst, size_t size) override {
        memcpy(dst, read(size), size);
    }

    size_t get_size_read() override {
        return size_read;
    }
};

struct llama_data_write_file : llama_data_write {
    llama_file * file;
    size_t size_written = 0;
    std::vector<uint8_t> temp_buffer;
    std::vector<uint8_t> aux_buffer;

    const llama_model & model;

    llama_data_write_file(llama_file * f, const llama_model & _model) : file(f), model(_model) {}

    void write(const void * src, size_t size) override {
        file->write_raw(src, size);
        size_written += size;
    }

    void write_tensor_data(const struct ggml_tensor * tensor, size_t offset, size_t size, int il) override {
        temp_buffer.resize(size);
        if (tensor->extra) {
            get_tensor_data_split(tensor, offset, size, il);
        } else {
            ggml_backend_tensor_get(tensor, temp_buffer.data(), offset, size);
        }
        write(temp_buffer.data(), temp_buffer.size());
    }

    void get_tensor_data_split(const struct ggml_tensor * tensor, size_t offset, size_t size, int il) {
        GGML_ASSERT(il >= 0 && il < int(model.layers.size()));
        if (model.is_mla_model()) {
            // MLA models have the cache replicated on all devices. Hence, it is enough to get it
            // from the 1st device that has it.
            auto extra = (ggml_split_tensor_t *)tensor->extra;
            for (int id = 0; id < extra->n_device; ++id) {
                if (extra->splits[id]) {
                    ggml_backend_tensor_get(extra->splits[id], temp_buffer.data(), offset, size);
                    break;
                }
            }
            return;
        }
        auto kv = get_kv_cache_split_tensor(tensor, model.layers[il]);
        temp_buffer.resize(size);
        llama_data_write_buffer::get_tensor_data_split(temp_buffer.data(), tensor, kv, aux_buffer, offset, size);
    }

    size_t get_size_written() override {
        return size_written;
    }
};

struct llama_data_read_file : llama_data_read {
    llama_file * file;
    size_t size_read = 0;
    std::vector<uint8_t> temp_buffer;

    llama_data_read_file(llama_file * f) : file(f) {}

    void read_to(void * dst, size_t size) override {
        file->read_raw(dst, size);
        size_read += size;
    }

    const uint8_t * read(size_t size) override {
        temp_buffer.resize(size);
        read_to(temp_buffer.data(), size);
        return temp_buffer.data();
    }

    size_t get_size_read() override {
        return size_read;
    }
};

// Public state I/O excludes private DSV4 state, speculation uses an internal checkpoint;
// openPangu instead carries its private conv state in the per-sequence layouts admitted here.
static bool llama_state_io_supported(
        const struct llama_context * ctx,
                        const char * func,
             llama_state_seq_flags flags = 0,
                      llama_seq_id seq_id = -1) {
    if (ctx->model.arch == LLM_ARCH_OPENPANGU) {
        if (seq_id >= 0 &&
            llama_kv_qnext_seq_id_in_range(ctx->kv_self, seq_id) &&
            (flags == 0 ||
             llama_kv_has_openpangu_partial_state(ctx->kv_self, ctx->model.arch, flags))) {
            return true;
        }
        LLAMA_LOG_ERROR("%s: only per-sequence state save/restore is supported for openPangu (whole-context and file-session state are not)\n", func);
        return false;
    }
    if (ctx->kv_self.any_compacted() && seq_id < 0) {
        LLAMA_LOG_ERROR("%s: whole-context state save/restore is not supported with --swa-compress; use per-sequence state\n", func);
        return false;
    }
    return true;
}

/** copy state data into either a buffer or file depending on the passed in context
 *
 * file context:
 * llama_file file("/path", "wb");
 * llama_data_write_file data_ctx(&file);
 * llama_state_get_data_internal(ctx, data_ctx);
 *
 * buffer context:
 * std::vector<uint8_t> buf(max_size, 0);
 * llama_data_write_buffer data_ctx(buf.data(), max_size);
 * llama_state_get_data_internal(ctx, data_ctx);
 *
*/
static size_t llama_state_get_data_internal(struct llama_context * ctx, llama_data_write & data_ctx) {
    if (!llama_state_io_supported(ctx, __func__)) {
        return 0;
    }
    llama_synchronize(ctx);

    data_ctx.write_model_info(ctx);

    data_ctx.write_rng(ctx->sampling.rng);

    // copy outputs
    data_ctx.write_output_ids(ctx);
    data_ctx.write_logits(ctx);
    data_ctx.write_embeddings(ctx);

    data_ctx.write_kv_cache(ctx);

    return data_ctx.get_size_written();
}

size_t llama_state_get_data(struct llama_context * ctx, uint8_t * dst, size_t size) {
    llama_data_write_buffer data_ctx(dst, size, ctx->model);
    try {
        return llama_state_get_data_internal(ctx, data_ctx);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

// Returns the *actual* size of the state.
// Intended to be used when saving to state to a buffer.
size_t llama_state_get_size(struct llama_context * ctx) {
    llama_data_write_dummy data_ctx;
    try {
        return llama_state_get_data_internal(ctx, data_ctx);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

static size_t llama_state_set_data_internal(struct llama_context * ctx, llama_data_read & data_ctx) {
    if (!llama_state_io_supported(ctx, __func__)) {
        return SIZE_MAX;
    }
    llama_synchronize(ctx);

    data_ctx.read_model_info(ctx);

    // set rng
    data_ctx.read_rng(ctx->sampling.rng);

    // set outputs
    data_ctx.read_output_ids(ctx);
    data_ctx.read_logits(ctx);
    data_ctx.read_embeddings(ctx);

    data_ctx.read_kv_cache(ctx);

    return data_ctx.get_size_read();
}

// Sets the state reading from the specified source address
size_t llama_state_set_data(struct llama_context * ctx, const uint8_t * src, size_t size) {
    llama_data_read_buffer data_ctx(src, size);
    try {
        return llama_state_set_data_internal(ctx, data_ctx);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        return 0;
    }
}

static bool llama_state_load_file_internal(struct llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    if (!llama_state_io_supported(ctx, __func__)) {
        return false;
    }
    llama_file file(path_session, "rb");

    // sanity checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_SESSION_MAGIC || version != LLAMA_SESSION_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for session file: %08x, %08x\n", __func__, magic, version);
            return false;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in session file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return false;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t n_state_size_cur = file.size() - file.tell();

        llama_data_read_file data_ctx(&file);
        const size_t n_read = llama_state_set_data_internal(ctx, data_ctx);

        if (n_read != n_state_size_cur) {
            LLAMA_LOG_ERROR("%s: did not read all of the session file data! size %zu, got %zu\n", __func__, n_state_size_cur, n_read);
            return false;
        }
    }
    return true;
}

bool llama_state_load_file(struct llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    try {
        return llama_state_load_file_internal(ctx, path_session, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading session file: %s\n", __func__, err.what());
        return false;
    }
}

static bool llama_state_save_file_internal(struct llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    if (!llama_state_io_supported(ctx, __func__)) {
        return false;
    }
    llama_file file(path_session, "wb");

    file.write_u32(LLAMA_SESSION_MAGIC);
    file.write_u32(LLAMA_SESSION_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_data_write_file data_ctx(&file, ctx->model);
    if (llama_state_get_data_internal(ctx, data_ctx) == 0) {
        return false;
    }

    return true;
}

bool llama_state_save_file(struct llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    try {
        return llama_state_save_file_internal(ctx, path_session, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving session file: %s\n", __func__, err.what());
        return false;
    }
}

static size_t llama_state_seq_get_data_internal(struct llama_context * ctx, llama_data_write & data_ctx, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (!llama_state_io_supported(ctx, __func__, flags, seq_id)) {
        return 0;
    }
    if (ctx->model.arch == LLM_ARCH_OPENPANGU && flags == 0 &&
        llama_kv_openpangu_state_pos(ctx->kv_self, seq_id) < 0) {
        LLAMA_LOG_ERROR("%s: openPangu sequence %d has no kv cells to save\n", __func__, seq_id);
        return 0;
    }
    llama_synchronize(ctx);

    data_ctx.write_kv_cache(ctx, seq_id, flags);

    return data_ctx.get_size_written();
}

size_t llama_state_seq_get_size(struct llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags) {
    llama_data_write_dummy data_ctx;
    return llama_state_seq_get_data_internal(ctx, data_ctx, seq_id, flags);
}

size_t llama_state_seq_get_data(struct llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    llama_data_write_buffer data_ctx(dst, size, ctx->model);
    try {
        return llama_state_seq_get_data_internal(ctx, data_ctx, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving sequence state: %s\n", __func__, err.what());
        return 0;
    }
}

static size_t llama_state_seq_set_data_internal(struct llama_context * ctx, llama_data_read & data_ctx, llama_seq_id dest_seq_id, llama_state_seq_flags flags) {
    if (!llama_state_io_supported(ctx, __func__, flags, dest_seq_id)) {
        return SIZE_MAX;
    }
    llama_synchronize(ctx);

    data_ctx.read_kv_cache(ctx, dest_seq_id, flags);

    return data_ctx.get_size_read();
}

size_t llama_state_seq_set_data(struct llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id dest_seq_id, llama_state_seq_flags flags) {
    llama_data_read_buffer data_ctx(src, size);
    try {
        return llama_state_seq_set_data_internal(ctx, data_ctx, dest_seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading sequence state: %s\n", __func__, err.what());
        return 0;
    }
}

static size_t llama_state_seq_save_file_internal(struct llama_context * ctx, const char * filepath, llama_seq_id seq_id, const llama_token * tokens, size_t n_token_count) {
    if (!llama_state_io_supported(ctx, __func__, 0, seq_id)) {
        return 0;
    }
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_STATE_SEQ_MAGIC);
    file.write_u32(LLAMA_STATE_SEQ_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_data_write_file data_ctx(&file, ctx->model);
    if (llama_state_seq_get_data_internal(ctx, data_ctx, seq_id, 0) == 0) {
        return 0;
    }

    const size_t res = file.tell();
    GGML_ASSERT(res == sizeof(uint32_t) * 3 + sizeof(llama_token) * n_token_count + data_ctx.get_size_written());
    return res;
}

static size_t llama_state_seq_load_file_internal(struct llama_context * ctx, const char * filepath, llama_seq_id dest_seq_id, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    if (!llama_state_io_supported(ctx, __func__, 0, dest_seq_id)) {
        return 0;
    }
    llama_file file(filepath, "rb");

    // version checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_STATE_SEQ_MAGIC || version != LLAMA_STATE_SEQ_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for sequence state file: %08x, %08x\n", __func__, magic, version);
            return 0;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in sequence state file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return 0;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t state_size = file.size() - file.tell();
        llama_data_read_file data_ctx(&file);
        const size_t nread = llama_state_seq_set_data_internal(ctx, data_ctx, dest_seq_id, 0);
        if (!nread) {
            LLAMA_LOG_ERROR("%s: failed to restore sequence state\n", __func__);
            return 0;
        }
        if (nread != state_size) {
            LLAMA_LOG_ERROR("%s: did not read all of the sequence state file data! size %zu, got %zu\n", __func__, state_size, nread);
            if (dest_seq_id == -1) {
                llama_kv_cache_clear(ctx);
            } else {
                llama_kv_cache_seq_rm(ctx, dest_seq_id, -1, -1);
            }
            return 0;
        }
        GGML_ASSERT(nread + sizeof(uint32_t) * 3 + sizeof(llama_token) * *n_token_count_out == file.tell());
    }

    return file.tell();
}

size_t llama_state_seq_save_file(struct llama_context * ctx, const char * filepath, llama_seq_id seq_id, const llama_token * tokens, size_t n_token_count) {
    try {
        return llama_state_seq_save_file_internal(ctx, filepath, seq_id, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_state_seq_load_file(struct llama_context * ctx, const char * filepath, llama_seq_id dest_seq_id, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    try {
        return llama_state_seq_load_file_internal(ctx, filepath, dest_seq_id, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

void llama_set_n_threads(struct llama_context * ctx, uint32_t n_threads, uint32_t n_threads_batch) {
    ctx->cparams.n_threads       = n_threads;
    ctx->cparams.n_threads_batch = n_threads_batch;
}

void llama_set_cpu_affinity(struct llama_context * ctx, const int32_t * cpus, int n_cpus) {
    if (ctx->backend_cpu == nullptr) {
        return;
    }

    ggml_backend_cpu_set_cpu_affinity(ctx->backend_cpu, cpus, n_cpus);
}

uint32_t llama_n_threads(struct llama_context * ctx) {
    return ctx->cparams.n_threads;
}

uint32_t llama_n_threads_batch(struct llama_context * ctx) {
    return ctx->cparams.n_threads_batch;
}

void llama_set_abort_callback(struct llama_context * ctx, bool (*abort_callback)(void * data), void * abort_callback_data) {
    ctx->abort_callback      = abort_callback;
    ctx->abort_callback_data = abort_callback_data;
}

void llama_set_embeddings(struct llama_context * ctx, bool embeddings) {
    if (ctx->cparams.embeddings != embeddings) {
        // the graphs of the two modes end differently (pooling or the LM head): do not reuse the previous one
        ctx->prev.reset();
        ctx->prev_mtp.reset();
    }
    ctx->cparams.embeddings = embeddings;
}

bool llama_set_reasoning_effort(struct llama_context * ctx, llama_seq_id seq_id, const char * level) {
    const auto & model = ctx->model;
    if (!model.has_reasoning_effort_steering()) {
        return true; // model does not steer: nothing to do
    }

    float alpha = model.reasoning_effort_default_alpha;
    if (level != nullptr && level[0] != '\0' && strcmp(level, "default") != 0) {
        if (strcmp(level, "none") == 0) {
            alpha = 0.0f;
        } else {
            bool found = false;
            for (size_t i = 0; i < model.reasoning_effort_names.size(); ++i) {
                if (model.reasoning_effort_names[i] == level) {
                    alpha = model.reasoning_effort_alphas[i];
                    found = true;
                    break;
                }
            }
            if (!found) {
                return false;
            }
        }
    }

    ctx->reasoning_effort_by_seq[seq_id] = alpha;
    return true;
}

void llama_set_causal_attn(struct llama_context * ctx, bool causal_attn) {
    ctx->cparams.causal_attn = causal_attn;
}

void llama_set_warmup(struct llama_context * ctx, bool warmup) {
    ctx->cparams.warmup = warmup;
}

struct llama_batch llama_batch_get_one(
             llama_token * tokens,
                 int32_t   n_tokens,
               llama_pos   pos_0,
            llama_seq_id   seq_id) {
    return {
        /*n_tokens       =*/ n_tokens,
        /*tokens         =*/ tokens,
        /*embd           =*/ nullptr,
        /*pos            =*/ nullptr,
        /*n_seq_id       =*/ nullptr,
        /*seq_id         =*/ nullptr,
        /*logits         =*/ nullptr,
        /*all_pos_0      =*/ pos_0,
        /*all_pos_1      =*/ 1,
        /*all_seq_id     =*/ seq_id,
    };
}

struct llama_batch llama_batch_init(int32_t n_tokens_alloc, int32_t embd, int32_t n_seq_max) {
    llama_batch batch = { 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 0, };

    if (embd) {
        batch.embd = (float *) malloc(sizeof(float) * n_tokens_alloc * embd);
    } else {
        batch.token = (llama_token *) malloc(sizeof(llama_token) * n_tokens_alloc);
    }

    batch.pos      = (llama_pos *)     malloc(sizeof(llama_pos)      * n_tokens_alloc);
    batch.n_seq_id = (int32_t *)       malloc(sizeof(int32_t)        * n_tokens_alloc);
    batch.seq_id   = (llama_seq_id **) malloc(sizeof(llama_seq_id *) * (n_tokens_alloc + 1));
    for (int i = 0; i < n_tokens_alloc; ++i) {
        batch.seq_id[i] = (llama_seq_id *) malloc(sizeof(llama_seq_id) * n_seq_max);
    }
    batch.seq_id[n_tokens_alloc] = nullptr;

    batch.logits   = (int8_t *)        malloc(sizeof(int8_t)         * n_tokens_alloc);

    return batch;
}

void llama_batch_free(struct llama_batch batch) {
    if (batch.token)    free(batch.token);
    if (batch.embd)     free(batch.embd);
    if (batch.pos)      free(batch.pos);
    if (batch.n_seq_id) free(batch.n_seq_id);
    if (batch.seq_id) {
        for (int i = 0; batch.seq_id[i] != nullptr; ++i) {
            free(batch.seq_id[i]);
        }
        free(batch.seq_id);
    }
    if (batch.logits)   free(batch.logits);
}

int32_t llama_encode(
        struct llama_context * ctx,
          struct llama_batch   batch) {
    const int ret = llama_encode_internal(*ctx, batch);
    if (ret < 0) {
        LLAMA_LOG_ERROR("%s: failed to encode, ret = %d\n", __func__, ret);
    }

    return ret;
}

int32_t llama_decode(
        struct llama_context * ctx,
          struct llama_batch   batch) {
    const int ret = llama_decode_internal(*ctx, batch);
    if (ret < 0) {
        LLAMA_LOG_ERROR("%s: failed to decode, ret = %d\n", __func__, ret);
    }

    return ret;
}

void llama_set_mtp_op_type(llama_context * ctx, llama_mtp_op_type mtp_op_type) {
    ctx->set_mtp_op_type(mtp_op_type);
}

void llama_set_mtp_step_idx(llama_context * ctx, int32_t mtp_step_idx) {
    ctx->set_mtp_step_idx(mtp_step_idx);
}

void llama_set_mtp_n_heads(llama_context * ctx, int32_t mtp_n_heads) {
    ctx->set_mtp_n_heads(mtp_n_heads);
}

void llama_synchronize(struct llama_context * ctx) {
    ggml_backend_sched_synchronize(ctx->sched);

    const bool periodic_tg_sync_eligible = ctx->n_queued_tokens == 1 &&
            !ctx->cparams.warmup && ctx->moe_cache != nullptr;
    if (ctx->periodic_tg_completion.consume(periodic_tg_sync_eligible)) {
        ctx->moe_cache->periodic_tg_token_complete();
    }

    // FIXME: if multiple single tokens are evaluated without a synchronization,
    // the stats will be added to the prompt evaluation stats
    // this should only happen when using batch size 1 to evaluate a batch

    // add the evaluation to the stats
    if (ctx->n_queued_tokens == 1) {
        ctx->t_eval_us += ggml_time_us() - ctx->t_compute_start_us;
        ctx->n_eval++;
    } else if (ctx->n_queued_tokens > 1) {
        ctx->t_p_eval_us += ggml_time_us() - ctx->t_compute_start_us;
        ctx->n_p_eval += ctx->n_queued_tokens;
    }

    // get a more accurate load time, upon first eval
    if (ctx->n_queued_tokens > 0 && !ctx->has_evaluated_once) {
        ctx->t_load_us = ggml_time_us() - ctx->t_start_us;
        ctx->has_evaluated_once = true;
    }

    ctx->n_queued_tokens = 0;
    ctx->t_compute_start_us = 0;
}

float * llama_get_logits(struct llama_context * ctx) {
    llama_synchronize(ctx);

    return ctx->logits;
}

float * llama_get_logits_ith(struct llama_context * ctx, int32_t i) {
    int32_t j = -1;
    llama_synchronize(ctx);

    try {
        if (ctx->logits == nullptr) {
            throw std::runtime_error("no logits");
        }

        if (i < 0) {
            j = ctx->n_outputs + i;
            if (j < 0) {
                throw std::runtime_error(format("negative index out of range [0, %d)", ctx->n_outputs));
            }
        } else if ((size_t) i >= ctx->output_ids.size()) {
            throw std::runtime_error(format("out of range [0, %lu)", ctx->output_ids.size()));
        } else {
            j = ctx->output_ids[i];
        }

        if (j < 0) {
            throw std::runtime_error(format("batch.logits[%d] != true", i));
        }
        if (j >= ctx->n_outputs) {
            // This should not happen
            throw std::runtime_error(format("corrupt output buffer (j=%d, n_outputs=%d)", j, ctx->n_outputs));
        }

        return ctx->logits + (size_t) j*ctx->model.hparams.n_vocab;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid logits id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#endif
        return nullptr;
    }
}

void llama_set_dflash_want_logits(struct llama_context * ctx, bool want) {
    if (ctx == nullptr) {
        return;
    }
    ctx->dflash.want_dspark_logits = want;
}

llama_token llama_get_dflash_draft_token_ith(struct llama_context * ctx, int32_t i) {
    llama_synchronize(ctx);

    if ((size_t) i >= ctx->dflash.draft_tokens.size()) {
        return LLAMA_TOKEN_NULL;
    }
    return ctx->dflash.draft_tokens[(size_t) i];
}

int32_t llama_get_dflash_draft_lattice_top_k(struct llama_context * ctx) {
    if (ctx == nullptr) {
        return 0;
    }
    llama_synchronize(ctx);
    return ctx->dflash.draft_lattice_top_k;
}

int32_t llama_get_dflash_draft_lattice_n_positions(struct llama_context * ctx) {
    if (ctx == nullptr || ctx->dflash.draft_lattice_top_k <= 0) {
        return 0;
    }
    llama_synchronize(ctx);
    const size_t top_k = (size_t) ctx->dflash.draft_lattice_top_k;
    return (int32_t) (ctx->dflash.draft_lattice_ids.size() / top_k);
}

bool llama_copy_dflash_draft_lattice(
        struct llama_context * ctx,
        float * scores, size_t score_count,
        int32_t * ids, size_t id_count) {
    if (ctx == nullptr || scores == nullptr || ids == nullptr || ctx->dflash.draft_lattice_top_k <= 0) {
        return false;
    }
    llama_synchronize(ctx);
    const size_t top_k = (size_t) ctx->dflash.draft_lattice_top_k;
    const size_t n_positions = ctx->dflash.draft_lattice_ids.size() / top_k;
    const size_t n_scores = top_k * top_k * n_positions;
    const size_t n_ids = top_k * n_positions;
    if (ctx->dflash.draft_lattice.size() != n_scores || score_count < n_scores || id_count < n_ids) {
        return false;
    }
    const int32_t n_vocab = (int32_t) ctx->model.vocab.n_tokens();
    if (std::any_of(ctx->dflash.draft_lattice_ids.begin(),
                    ctx->dflash.draft_lattice_ids.begin() + n_ids,
                    [n_vocab](int32_t token) { return token < 0 || token >= n_vocab; })) {
        return false;
    }
    std::memcpy(scores, ctx->dflash.draft_lattice.data(), n_scores * sizeof(float));
    std::memcpy(ids, ctx->dflash.draft_lattice_ids.data(), n_ids * sizeof(int32_t));
    return true;
}

float * llama_get_embeddings(struct llama_context * ctx) {
    llama_synchronize(ctx);

    return ctx->embd;
}

float * llama_get_embeddings_ith(struct llama_context * ctx, int32_t i) {
    int32_t j = -1;

    llama_synchronize(ctx);

    try {
        if (ctx->embd == nullptr) {
            throw std::runtime_error("no embeddings");
        }

        if (i < 0) {
            j = ctx->n_outputs_embd + i;
            if (j < 0) {
                throw std::runtime_error(format("negative index out of range [0, %d)", ctx->n_outputs_embd));
            }
        } else if ((size_t) i >= ctx->output_ids.size()) {
            throw std::runtime_error(format("out of range [0, %lu)", ctx->output_ids.size()));
        } else {
            j = ctx->output_ids[i];
        }

        if (j < 0) {
            throw std::runtime_error(format("batch.logits[%d] != true", i));
        }
        if (j >= ctx->n_outputs_embd) {
            // This should not happen
            throw std::runtime_error(format("corrupt output buffer (j=%d, n_outputs_embd=%d)", j, ctx->n_outputs_embd));
        }

        return ctx->embd + (size_t) j * llama_output_embd_width(*ctx);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#endif
        return nullptr;
    }
}

float * llama_get_embeddings_seq(struct llama_context * ctx, llama_seq_id seq_id) {
    llama_synchronize(ctx);

    auto it = ctx->embd_seq.find(seq_id);
    if (it == ctx->embd_seq.end()) {
        return nullptr;
    }

    return it->second.data();
}

//
// vocab
//

const char * llama_token_get_text(const struct llama_model * model, llama_token token) {
    return model->vocab.token_get_text(token);
}

float llama_token_get_score(const struct llama_model * model, llama_token token) {
    return model->vocab.token_get_score(token);
}

enum llama_token_attr llama_token_get_attr(const struct llama_model * model, llama_token token) {
    return model->vocab.token_get_attr(token);
}

bool llama_token_is_eog(const struct llama_model * model, llama_token token) {
    return model->vocab.is_eog(token);
}

bool llama_token_is_control(const struct llama_model * model, llama_token token) {
    return model->vocab.is_control(token);
}

llama_token llama_token_bos(const struct llama_model * model) {
    return model->vocab.token_bos();
}

llama_token llama_token_eos(const struct llama_model * model) {
    return model->vocab.token_eos();
}

llama_token llama_token_sep(const struct llama_model * model) {
    return model->vocab.token_sep();
}

llama_token llama_token_nl (const struct llama_model * model) {
    return model->vocab.token_nl();
}

llama_token llama_token_pad(const struct llama_model * model) {
    return model->vocab.token_pad();
}

int32_t llama_add_bos_token(const struct llama_model * model) {
    return model->vocab.get_add_bos();
}

int32_t llama_add_eos_token(const struct llama_model * model) {
    return model->vocab.get_add_eos();
}

llama_token llama_token_prefix(const struct llama_model * model) {
    return model->vocab.token_prefix();
}

llama_token llama_token_middle(const struct llama_model * model) {
    return model->vocab.token_middle();
}

llama_token llama_token_suffix(const struct llama_model * model) {
    return model->vocab.token_suffix();
}

llama_token llama_token_eot(const struct llama_model * model) {
    return model->vocab.token_eot();
}

//
// tokenization
//

int32_t llama_tokenize(
    const struct llama_model * model,
                  const char * text,
                     int32_t   text_len,
                 llama_token * tokens,
                     int32_t   n_tokens_max,
                        bool   add_special,
                        bool   parse_special) {
    return model->vocab.tokenize(text, text_len, tokens, n_tokens_max, add_special, parse_special);
}

int32_t llama_token_to_piece(
    const struct llama_model * model,
                 llama_token   token,
                        char * buf,
                     int32_t   length,
                     int32_t   lstrip,
                        bool   special) {
    return model->vocab.token_to_piece(token, buf, length, lstrip, special);
}


int32_t llama_detokenize(
    const struct llama_vocab * vocab,
    const llama_token * tokens,
    int32_t   n_tokens,
    char * text,
    int32_t   text_len_max,
    bool   remove_special,
    bool   unparse_special) {
    return vocab->detokenize(tokens, n_tokens, text, text_len_max, remove_special, unparse_special);
}

//
// chat templates
//

static llm_chat_template llama_chat_detect_template(const std::string & tmpl) {
    if (auto it = LLM_CHAT_TEMPLATES.find(tmpl); it != LLM_CHAT_TEMPLATES.end()) {
        return it->second;
    }
    auto tmpl_contains = [&tmpl](const char * haystack) -> bool {
        return tmpl.find(haystack) != std::string::npos;
    };
    if (tmpl_contains("<|im_start|>")) {
        return tmpl_contains("<|im_sep|>") ? LLM_CHAT_TEMPLATE_PHI_4 : LLM_CHAT_TEMPLATE_CHATML;
    } else if (tmpl.find("mistral") == 0 || tmpl_contains("[INST]")) {
        if (tmpl_contains("[SYSTEM_PROMPT]")) {
            return LLM_CHAT_TEMPLATE_MISTRAL_V7;
        } else if (
            // catches official 'v1' template
            tmpl_contains("' [INST] ' + system_message")
            // catches official 'v3' and 'v3-tekken' templates
            || tmpl_contains("[AVAILABLE_TOOLS]")
        ) {
            // Official mistral 'v1', 'v3' and 'v3-tekken' templates
            // See: https://github.com/mistralai/cookbook/blob/main/concept-deep-dive/tokenization/chat_templates.md
            // See: https://github.com/mistralai/cookbook/blob/main/concept-deep-dive/tokenization/templates.md
            if (tmpl_contains(" [INST]")) {
                return LLM_CHAT_TEMPLATE_MISTRAL_V1;
            } else if (tmpl_contains("\"[INST]\"")) {
                return LLM_CHAT_TEMPLATE_MISTRAL_V3_TEKKEN;
            }
            return LLM_CHAT_TEMPLATE_MISTRAL_V3;
        } else {
            // llama2 template and its variants
            // [variant] support system message
            // See: https://huggingface.co/blog/llama2#how-to-prompt-llama-2
            bool support_system_message = tmpl_contains("<<SYS>>");
            bool add_bos_inside_history = tmpl_contains("bos_token + '[INST]");
            bool strip_message = tmpl_contains("content.strip()");
            if (strip_message) {
                return LLM_CHAT_TEMPLATE_LLAMA_2_SYS_STRIP;
            } else if (add_bos_inside_history) {
                return LLM_CHAT_TEMPLATE_LLAMA_2_SYS_BOS;
            } else if (support_system_message) {
                return LLM_CHAT_TEMPLATE_LLAMA_2_SYS;
            } else {
                return LLM_CHAT_TEMPLATE_LLAMA_2;
            }
        }
    } else if (tmpl_contains("[gMASK]sop")) {
        // chatglm3-6b
        return LLM_CHAT_TEMPLATE_CHATGLM_3;
    } else if (tmpl_contains("[gMASK]<sop>")) {
        return LLM_CHAT_TEMPLATE_CHATGLM_4;
    } else if (tmpl_contains("<|assistant|>") && tmpl_contains("<|end|>")) {
        return LLM_CHAT_TEMPLATE_PHI_3;
    } else if (tmpl_contains("<|assistant|>") && tmpl_contains("<|user|>")) {
        return tmpl_contains("</s>") ? LLM_CHAT_TEMPLATE_FALCON_3 : LLM_CHAT_TEMPLATE_GLMEDGE;
    } else if (tmpl == "falcon_e" && (tmpl_contains("assistant") && tmpl_contains("user"))) {
        return LLM_CHAT_TEMPLATE_FALCON_E;
    } else if (tmpl_contains("<|user|>") && tmpl_contains("<|endoftext|>")) {
        return LLM_CHAT_TEMPLATE_ZEPHYR;
    } else if (tmpl_contains("bos_token + message['role']")) {
        return LLM_CHAT_TEMPLATE_MONARCH;
    } else if (tmpl_contains("<start_of_turn>")) {
        return LLM_CHAT_TEMPLATE_GEMMA;
    } else if (tmpl_contains("'\\n\\nAssistant: ' + eos_token")) {
        // OrionStarAI/Orion-14B-Chat
        return LLM_CHAT_TEMPLATE_ORION;
    } else if (tmpl_contains("GPT4 Correct ")) {
        // openchat/openchat-3.5-0106
        return LLM_CHAT_TEMPLATE_OPENCHAT;
    } else if (tmpl_contains("USER: ") && tmpl_contains("ASSISTANT: ")) {
        // eachadea/vicuna-13b-1.1 (and Orca variant)
        if (tmpl_contains("SYSTEM: ")) {
            return LLM_CHAT_TEMPLATE_VICUNA_ORCA;
        }
        return LLM_CHAT_TEMPLATE_VICUNA;
    } else if (tmpl_contains("### Instruction:") && tmpl_contains("<|EOT|>")) {
        // deepseek-ai/deepseek-coder-33b-instruct
        return LLM_CHAT_TEMPLATE_DEEPSEEK;
    } else if (tmpl_contains("<|START_OF_TURN_TOKEN|>") && tmpl_contains("<|USER_TOKEN|>")) {
        // CohereForAI/c4ai-command-r-plus
        return LLM_CHAT_TEMPLATE_COMMAND_R;
    } else if (tmpl_contains("<|start_header_id|>") && tmpl_contains("<|end_header_id|>")) {
        return LLM_CHAT_TEMPLATE_LLAMA_3;
    } else if (tmpl_contains(LU8("<用户>"))) {
        // MiniCPM-3B-OpenHermes-2.5-v2-GGUF
        return LLM_CHAT_TEMPLATE_MINICPM;
    } else if (tmpl_contains("'Assistant: ' + message['content'] + eos_token")) {
        return LLM_CHAT_TEMPLATE_DEEPSEEK_2;
    } else if (tmpl_contains(LU8("<｜Assistant｜>")) && tmpl_contains(LU8("<｜User｜>")) && tmpl_contains(LU8("<｜end▁of▁sentence｜>"))) {
         // original: if (tmpl_contains(LU8("'<｜Assistant｜>' + message['content'] + '<｜end▁of▁sentence｜>'"))) {
        return LLM_CHAT_TEMPLATE_DEEPSEEK_3;
    } else if (tmpl_contains("[|system|]") && tmpl_contains("[|assistant|]") && tmpl_contains("[|endofturn|]")) {
        // ref: https://huggingface.co/LGAI-EXAONE/EXAONE-3.0-7.8B-Instruct/discussions/8#66bae61b1893d14ee8ed85bb
        // EXAONE-3.0-7.8B-Instruct
        return LLM_CHAT_TEMPLATE_EXAONE_3;
    } else if (tmpl_contains("rwkv-world")) {
        return LLM_CHAT_TEMPLATE_RWKV_WORLD;
    } else if (tmpl_contains("<|start_of_role|>")) {
        return LLM_CHAT_TEMPLATE_GRANITE;
    } else if (tmpl_contains("message['role'] + additional_special_tokens[0] + message['content'] + additional_special_tokens[1]")) {
        return LLM_CHAT_TEMPLATE_GIGACHAT;
    } else if (tmpl_contains("<|role_start|>")) {
        return LLM_CHAT_TEMPLATE_MEGREZ;
    } else if (tmpl_contains(" Ассистент:")) {
        return LLM_CHAT_TEMPLATE_YANDEX;
    } else if (tmpl_contains("<role>ASSISTANT</role>") && tmpl_contains("'HUMAN'")) {
        return LLM_CHAT_TEMPLATE_BAILING;
    } else if (tmpl_contains("<role>ASSISTANT</role>") && tmpl_contains("\"HUMAN\"") && tmpl_contains("<think>")) {
        return LLM_CHAT_TEMPLATE_BAILING_THINK;
    } else if (tmpl_contains("<role>ASSISTANT</role>") && tmpl_contains("<role>HUMAN</role>") && tmpl_contains("<|role_end|>")) {
        return LLM_CHAT_TEMPLATE_BAILING2;
    } else if (tmpl_contains("<|header_start|>") && tmpl_contains("<|header_end|>")) {
        return LLM_CHAT_TEMPLATE_LLAMA4;
    } else if (tmpl_contains("<|endofuserprompt|>")) {
        return LLM_CHAT_TEMPLATE_DOTS1;
    } else if (tmpl_contains("<|startoftext|>") && tmpl_contains("<|extra_4|>")) {
        return LLM_CHAT_TEMPLATE_HUNYUAN_MOE;
    } else if (tmpl_contains("<|im_middle|>") && tmpl_contains("<|im_end|>")) {
        return LLM_CHAT_TEMPLATE_KIMI_K2;
    } else if (tmpl_contains("'Assistant: '  + message['content'] + '<|separator|>")) {
        return LLM_CHAT_TEMPLATE_GROK_2;
    } else if (tmpl_contains("<|start|>") && tmpl_contains("<|channel|>")) {
        return LLM_CHAT_TEMPLATE_OPENAI_MOE;
    } else if (tmpl_contains("<seed:bos>")) {
        return LLM_CHAT_TEMPLATE_SEED_OSS;
    }
    return LLM_CHAT_TEMPLATE_UNKNOWN;
}

static int32_t llama_chat_apply_template_internal(
    const llm_chat_template tmpl,
    const std::vector<const llama_chat_message *> & chat,
    std::string & dest, bool add_ass) {
    // Taken from the research: https://github.com/ggerganov/llama.cpp/issues/5527
    std::stringstream ss;
    if (tmpl == LLM_CHAT_TEMPLATE_CHATML) {
        // chatml template
        for (auto message : chat) {
            ss << "<|im_start|>" << message->role << "\n" << message->content << "<|im_end|>\n";
        }
        if (add_ass) {
            ss << "<|im_start|>assistant\n";
        }
    } else if (tmpl == LLM_CHAT_TEMPLATE_MISTRAL_V7) {
        // Official mistral 'v7' template
        // See: https://huggingface.co/mistralai/Mistral-Large-Instruct-2411#basic-instruct-template-v7
        for (auto message : chat) {
            std::string role(message->role);
            std::string content(message->content);
            if (role == "system") {
                ss << "[SYSTEM_PROMPT] " << content << "[/SYSTEM_PROMPT]";
            } else if (role == "user") {
                ss << "[INST] " << content << "[/INST]";
            }
            else {
                ss << " " << content << "</s>";
            }
        }
    } else if (tmpl == LLM_CHAT_TEMPLATE_MISTRAL_V1
            || tmpl == LLM_CHAT_TEMPLATE_MISTRAL_V3
            || tmpl == LLM_CHAT_TEMPLATE_MISTRAL_V3_TEKKEN) {
        // See: https://github.com/mistralai/cookbook/blob/main/concept-deep-dive/tokenization/chat_templates.md
        // See: https://github.com/mistralai/cookbook/blob/main/concept-deep-dive/tokenization/templates.md
        std::string leading_space = tmpl == LLM_CHAT_TEMPLATE_MISTRAL_V1 ? " " : "";
        std::string trailing_space = tmpl == LLM_CHAT_TEMPLATE_MISTRAL_V3_TEKKEN ? "" : " ";
        bool trim_assistant_message = tmpl == LLM_CHAT_TEMPLATE_MISTRAL_V3;
        bool is_inside_turn = false;
        for (auto message : chat) {
            if (!is_inside_turn) {
                ss << leading_space << "[INST]" << trailing_space;
                is_inside_turn = true;
            }
            std::string role(message->role);
            std::string content(message->content);
            if (role == "system") {
                ss << content << "\n\n";
            } else if (role == "user") {
                ss << content << leading_space << "[/INST]";
            } else {
                ss << trailing_space << (trim_assistant_message ? trim(content) : content) << "</s>";
                is_inside_turn = false;
            }
        }
    } else if (
            tmpl == LLM_CHAT_TEMPLATE_LLAMA_2
            || tmpl == LLM_CHAT_TEMPLATE_LLAMA_2_SYS
            || tmpl == LLM_CHAT_TEMPLATE_LLAMA_2_SYS_BOS
            || tmpl == LLM_CHAT_TEMPLATE_LLAMA_2_SYS_STRIP) {
        // llama2 template and its variants
        // [variant] support system message
        // See: https://huggingface.co/blog/llama2#how-to-prompt-llama-2
        bool support_system_message = tmpl != LLM_CHAT_TEMPLATE_LLAMA_2;
        // [variant] add BOS inside history
        bool add_bos_inside_history = tmpl == LLM_CHAT_TEMPLATE_LLAMA_2_SYS_BOS;
        // [variant] trim spaces from the input message
        bool strip_message = tmpl == LLM_CHAT_TEMPLATE_LLAMA_2_SYS_STRIP;
        // construct the prompt
        bool is_inside_turn = true; // skip BOS at the beginning
        ss << "[INST] ";
        for (auto message : chat) {
            std::string content = strip_message ? trim(message->content) : message->content;
            std::string role(message->role);
            if (!is_inside_turn) {
                is_inside_turn = true;
                ss << (add_bos_inside_history ? "<s>[INST] " : "[INST] ");
            }
            if (role == "system") {
                if (support_system_message) {
                    ss << "<<SYS>>\n" << content << "\n<</SYS>>\n\n";
                } else {
                    // if the model does not support system message, we still include it in the first message, but without <<SYS>>
                    ss << content << "\n";
                }
            } else if (role == "user") {
                ss << content << " [/INST]";
            } else {
                ss << content << "</s>";
                is_inside_turn = false;
            }
        }
    } else if (tmpl == LLM_CHAT_TEMPLATE_PHI_3) {
        // Phi 3
        for (auto message : chat) {
            std::string role(message->role);
            ss << "<|" << role << "|>\n" << message->content << "<|end|>\n";
        }
        if (add_ass) {
            ss << "<|assistant|>\n";
        }
    } else if (tmpl == LLM_CHAT_TEMPLATE_PHI_4) {
        // Phi 4: like chatml, but with <|im_sep|> after the role and no newlines
        for (auto message : chat) {
            ss << "<|im_start|>" << message->role << "<|im_sep|>" << message->content << "<|im_end|>";
        }
        if (add_ass) {
            ss << "<|im_start|>assistant<|im_sep|>";
        }
    } else if (tmpl == LLM_CHAT_TEMPLATE_FALCON_3) {
        // Falcon 3
        for (auto message : chat) {
            std::string role(message->role);
            ss << "<|" << role << "|>\n" << message->content << "\n";
        }
        if (add_ass) {
            ss << "<|assistant|>\n";
        }
    } else if (tmpl == LLM_CHAT_TEMPLATE_FALCON_E) {
        // Falcon Edge
        for (auto message : chat) {
            std::string role(message->role);
            ss << role << message->content << "\n";
        }
        if (add_ass) {
            ss << "assistant\n";
        }
    } else if (tmpl == LLM_CHAT_TEMPLATE_ZEPHYR) {
        // zephyr template
        for (auto message : chat) {
            ss << "<|" << message->role << "|>" << "\n" << message->content << "<|endoftext|>\n";
        }
        if (add_ass) {
            ss << "<|assistant|>\n";
        }
    } else if (tmpl == LLM_CHAT_TEMPLATE_MONARCH) {
        // mlabonne/AlphaMonarch-7B template (the <s> is included inside history)
        for (auto message : chat) {
            std::string bos = (message == chat.front()) ? "" : "<s>"; // skip BOS for first message
            ss << bos << message->role << "\n" << message->content << "</s>\n";
        }
        if (add_ass) {
            ss << "<s>assistant\n";
        }
    } else if (tmpl == LLM_CHAT_TEMPLATE_GEMMA) {
        // google/gemma-7b-it
        std::string system_prompt = "";
        for (auto message : chat) {
            std::string role(message->role);
            if (role == "system") {
                // there is no system message for gemma, but we will merge it with user prompt, so nothing is broken
                system_prompt = trim(message->content);
                continue;
            }
            // in gemma, "assistant" is "model"
            role = role == "assistant" ? "model" : message->role;
            ss << "<start_of_turn>" << role << "\n";
            if (!system_prompt.empty() && role != "model") {
                ss << system_prompt << "\n\n";
                system_prompt = "";
            }
            ss << trim(message->content) << "<end_of_turn>\n";
        }
        if (add_ass) {
            ss << "<start_of_turn>model\n";
        }
    } else if (tmpl == LLM_CHAT_TEMPLATE_ORION) {
        // OrionStarAI/Orion-14B-Chat
        std::string system_prompt = "";
        for (auto message : chat) {
            std::string role(message->role);
            if (role == "system") {
                // there is no system message support, we will merge it with user prompt
                system_prompt = message->content;
                continue;
            } else if (role == "user") {
                ss << "Human: ";
                if (!system_prompt.empty()) {
                    ss << system_prompt << "\n\n";
                    system_prompt = "";
                }
                ss << message->content << "\n\nAssistant: </s>";
            } else {
                ss << message->content << "</s>";
            }
        }
    } else if (tmpl == LLM_CHAT_TEMPLATE_OPENCHAT) {
        // openchat/openchat-3.5-0106,
        for (auto message : chat) {
            std::string role(message->role);
            if (role == "system") {
                ss << message->content << "<|end_of_turn|>";
            } else {
                role[0] = toupper(role[0]);
                ss << "GPT4 Correct " << role << ": " << message->content << "<|end_of_turn|>";
            }
        }
        if (add_ass) {
            ss << "GPT4 Correct Assistant:";
        }
    } else if (tmpl == LLM_CHAT_TEMPLATE_VICUNA || tmpl == LLM_CHAT_TEMPLATE_VICUNA_ORCA) {
        // eachadea/vicuna-13b-1.1 (and Orca variant)
        for (auto message : chat) {
            std::string role(message->role);
            if (role == "system") {
                // Orca-Vicuna variant uses a system prefix
                if (tmpl == LLM_CHAT_TEMPLATE_VICUNA_ORCA) {
                    ss << "SYSTEM: " << message->content << "\n";
                } else {
                    ss << message->content << "\n\n";
                }
            } else if (role == "user") {
                ss << "USER: " << message->content << "\n";
            } else if (role == "assistant") {
                ss << "ASSISTANT: " << message->content << "</s>\n";
            }
        }
        if (add_ass) {
            ss << "ASSISTANT:";
        }
    } else if (tmpl == LLM_CHAT_TEMPLATE_DEEPSEEK) {
        // deepseek-ai/deepseek-coder-33b-instruct
        for (auto message : chat) {
            std::string role(message->role);
            if (role == "system") {
                ss << message->content;
            } else if (role == "user") {
                ss << "### Instruction:\n" << message->content << "\n";
            } else if (role == "assistant") {
                ss << "### Response:\n" << message->content << "\n<|EOT|>\n";
            }
        }
        if (add_ass) {
            ss << "### Response:\n";
        }
    } else if (tmpl == LLM_CHAT_TEMPLATE_COMMAND_R) {
        // CohereForAI/c4ai-command-r-plus
        for (auto message : chat) {
            std::string role(message->role);
            if (role == "system") {
                ss << "<|START_OF_TURN_TOKEN|><|SYSTEM_TOKEN|>" << trim(message->content) << "<|END_OF_TURN_TOKEN|>";
            } else if (role == "user") {
                ss << "<|START_OF_TURN_TOKEN|><|USER_TOKEN|>" << trim(message->content) << "<|END_OF_TURN_TOKEN|>";
            } else if (role == "assistant") {
                ss << "<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>" << trim(message->content) << "<|END_OF_TURN_TOKEN|>";
            }
        }
        if (add_ass) {
            ss << "<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>";
        }
    } else if (tmpl == LLM_CHAT_TEMPLATE_LLAMA_3) {
        // Llama 3
        for (auto message : chat) {
            std::string role(message->role);
            ss << "<|start_header_id|>" << role << "<|end_header_id|>\n\n" << trim(message->content) << "<|eot_id|>";
        }
        if (add_ass) {
            ss << "<|start_header_id|>assistant<|end_header_id|>\n\n";
        }
    } else if (tmpl == LLM_CHAT_TEMPLATE_CHATGLM_3) {
        // chatglm3-6b
        ss << "[gMASK]" << "sop";
        for (auto message : chat) {
            std::string role(message->role);
            ss << "<|" << role << "|>" << "\n " << message->content;
        }
        if (add_ass) {
            ss << "<|assistant|>";
        }
    } else if (tmpl == LLM_CHAT_TEMPLATE_CHATGLM_4) {
        ss << "[gMASK]" << "<sop>";
        for (auto message : chat) {
            std::string role(message->role);
            ss << "<|" << role << "|>" << "\n" << message->content;
        }
        if (add_ass) {
            ss << "<|assistant|>" << "\n";
        }
    } else if (tmpl == LLM_CHAT_TEMPLATE_GLMEDGE) {
        for (auto message : chat) {
            std::string role(message->role);
            ss << "<|" << role << "|>" << "\n" << message->content;
        }
        if (add_ass) {
            ss << "<|assistant|>";
        }
    } else if (tmpl == LLM_CHAT_TEMPLATE_MINICPM) {
        // MiniCPM-3B-OpenHermes-2.5-v2-GGUF
        for (auto message : chat) {
            std::string role(message->role);
            if (role == "user") {
                ss << LU8("<用户>");
                ss << trim(message->content);
                ss << "<AI>";
            } else {
                ss << trim(message->content);
            }
        }
    } else if (tmpl == LLM_CHAT_TEMPLATE_DEEPSEEK_2) {
        // DeepSeek-V2
        for (auto message : chat) {
            std::string role(message->role);
            if (role == "system") {
                ss << message->content << "\n\n";
            } else if (role == "user") {
                ss << "User: " << message->content << "\n\n";
            } else if (role == "assistant") {
                ss << "Assistant: " << message->content << LU8("<｜end▁of▁sentence｜>");
            }
        }
        if (add_ass) {
            ss << "Assistant:";
        }
    } else if (tmpl == LLM_CHAT_TEMPLATE_DEEPSEEK_3) {
        // DeepSeek-V3
        for (auto message : chat) {
            std::string role(message->role);
            if (role == "system") {
                ss << message->content << "\n\n";
            } else if (role == "user") {
                ss << LU8("<｜User｜>") << message->content;
            } else if (role == "assistant") {
                ss << LU8("<｜Assistant｜>") << message->content << LU8("<｜end▁of▁sentence｜>");
            }
        }
        if (add_ass) {
            ss << LU8("<｜Assistant｜>");
        }
    } else if (tmpl == LLM_CHAT_TEMPLATE_EXAONE_3) {
        // ref: https://huggingface.co/LGAI-EXAONE/EXAONE-3.0-7.8B-Instruct/discussions/8#66bae61b1893d14ee8ed85bb
        // EXAONE-3.0-7.8B-Instruct
        for (auto message : chat) {
            std::string role(message->role);
            if (role == "system") {
                ss << "[|system|]" << trim(message->content) << "[|endofturn|]\n";
            } else if (role == "user") {
                ss << "[|user|]" << trim(message->content) << "\n";
            } else if (role == "assistant") {
                ss << "[|assistant|]" << trim(message->content) << "[|endofturn|]\n";
            }
        }
        if (add_ass) {
            ss << "[|assistant|]";
        }
    } else if (tmpl == LLM_CHAT_TEMPLATE_RWKV_WORLD) {
        // this template requires the model to have "\n\n" as EOT token
        for (auto message : chat) {
            std::string role(message->role);
            if (role == "user") {
                ss << "User: " << message->content << "\n\nAssistant:";
            } else {
                ss << message->content << "\n\n";
            }
        }
    } else if (tmpl == LLM_CHAT_TEMPLATE_GRANITE) {
        // IBM Granite template
        for (const auto & message : chat) {
            std::string role(message->role);
            const bool tool_call = role == "assistant_tool_call";
            if (tool_call) {
                role = "assistant";
            }
            ss << "<|start_of_role|>" << role << "<|end_of_role|>";
            if (tool_call) {
                ss << "<|tool_call|>";
            }
            ss << message->content << "<|end_of_text|>\n";
        }
        if (add_ass) {
            ss << "<|start_of_role|>assistant<|end_of_role|>";
        }
    } else if (tmpl == LLM_CHAT_TEMPLATE_GIGACHAT) {
        // GigaChat template
        bool has_system = !chat.empty() && std::string(chat[0]->role) == "system";

        // Handle system message if present
        if (has_system) {
            ss << "<s>" << chat[0]->content << "<|message_sep|>";
        } else {
            ss << "<s>";
        }

        // Process remaining messages
        for (size_t i = has_system ? 1 : 0; i < chat.size(); i++) {
            std::string role(chat[i]->role);
            if (role == "user") {
                ss << "user<|role_sep|>" << chat[i]->content << "<|message_sep|>"
                << "available functions<|role_sep|>[]<|message_sep|>";
            } else if (role == "assistant") {
                ss << "assistant<|role_sep|>" << chat[i]->content << "<|message_sep|>";
            }
        }

        // Add generation prompt if needed
        if (add_ass) {
            ss << "assistant<|role_sep|>";
        }
    }  else if (tmpl == LLM_CHAT_TEMPLATE_MEGREZ) {
        // Megrez template
        for (auto message : chat) {
            std::string role(message->role);
            ss << "<|role_start|>" << role << "<|role_end|>" << message->content << "<|turn_end|>";
        }

        if (add_ass) {
            ss << "<|role_start|>assistant<|role_end|>";
        }
    } else if (tmpl == LLM_CHAT_TEMPLATE_YANDEX) {
        // Yandex template ("\n\n" is defined as EOT token)
        for (auto message : chat) {
            std::string role(message->role);
            if (role == "user") {
                ss << " Пользователь: " << message->content << "\n\n";
            } else if (role == "assistant") {
                ss << " Ассистент: " << message->content << "\n\n";
            }
        }
        if (add_ass) {
            ss << " Ассистент:[SEP]";
        }
    }  else if (tmpl == LLM_CHAT_TEMPLATE_BAILING || tmpl == LLM_CHAT_TEMPLATE_BAILING_THINK) {
        // Bailing (Ling/Ring) template
        for (auto message : chat) {
            std::string role(message->role);

            if (role == "user") {
                role = "HUMAN";
            } else {
                std::transform(role.begin(), role.end(), role.begin(), ::toupper);
            }

            ss << "<role>" << role << "</role>" << message->content;
        }

        if (add_ass) {
            ss << "<role>ASSISTANT</role>";

            if (tmpl == LLM_CHAT_TEMPLATE_BAILING_THINK) {
                ss << "<think>";
            }
        }
    }  else if (tmpl == LLM_CHAT_TEMPLATE_BAILING2) {
        // Bailing2 (Ling 2.0) template
        bool has_system = !chat.empty() && std::string(chat[0]->role) == "system";

        if (!has_system) {
            ss << "<role>SYSTEM</role>detailed thinking off<|role_end|>";
        }

        for (auto message : chat) {
            std::string role(message->role);

            if (role == "user") {
                role = "HUMAN";
            } else {
                std::transform(role.begin(), role.end(), role.begin(), ::toupper);
            }

            ss << "<role>" << role << "</role>" << message->content << "<|role_end|>";
        }
        if (add_ass) {
            ss << "<role>ASSISTANT</role>";
        }
    } else if (tmpl == LLM_CHAT_TEMPLATE_LLAMA4) {
        // Llama 4
        for (auto message : chat) {
            std::string role(message->role);
            ss << "<|header_start|>" << role << "<|header_end|>\n\n" << trim(message->content) << "<|eot|>";
        }
        if (add_ass) {
            ss << "<|header_start|>assistant<|header_end|>\n\n";
        }
    } else if (tmpl == LLM_CHAT_TEMPLATE_BITNET) {
        // bitnet-25
        std::string system_prompt = "";
        for (auto message : chat) {
            std::string role(message->role);
            if (role == "system") {
                ss << "System: ";
                ss << message->content;
            } else if (role == "user") {
                ss << "User: ";
                if (!system_prompt.empty()) {
                    ss << system_prompt;
                    system_prompt = "";
                }
                ss << message->content << "<|eot_id|>Assistant: ";
            } else {
                ss << message->content;
            }
        }
    } else if (tmpl == LLM_CHAT_TEMPLATE_DOTS1) {
        // dots.llm1.inst (DOTS1)
        for (auto message : chat) {
            std::string role(message->role);
            if (role == "system") {
                ss << "<|system|>" << message->content << "<|endofsystem|>";
            } else if (role == "user") {
                ss << "<|userprompt|>" << message->content << "<|endofuserprompt|>";
            } else {
                ss << "<|response|>" << message->content << "<|endofresponse|>";
            }
        }
        if (add_ass) {
            ss << "<|response|>";
        }
    } else if (tmpl == LLM_CHAT_TEMPLATE_HUNYUAN_MOE) {
        // tencent/Hunyuan-A13B-Instruct
        for (auto message : chat) {
            std::string role(message->role);
            if (role == "system") {
                ss << "<|startoftext|>" << message->content << "<|extra_4|>";
            } else if (role == "assistant") {
                ss << "<|startoftext|>" << message->content << "<|eos|>";
            } else {
                ss << "<|startoftext|>" << message->content << "<|extra_0|>";
            }
        }
    } else if (tmpl == LLM_CHAT_TEMPLATE_KIMI_K2) {
        // moonshotai/Kimi-K2-Instruct
        for (auto message : chat) {
            std::string role(message->role);
            if (role == "system") {
                ss << "<|im_system|>system<|im_middle|>" << message->content << "<|im_end|>";
            } else if (role == "assistant") {
                ss << "<|im_user|>user<|im_middle|>" << message->content << "<|im_end|>";
            } else {
                ss << "<|im_assistant|>assistant<|im_middle|>" << message->content << "<|im_end|>";
            }
        }
        if (add_ass) {
            ss << "<|im_assistant|>assistant<|im_middle|>";
        }
    } else if (tmpl == LLM_CHAT_TEMPLATE_OPENAI_MOE) {
        // OpenAI MoE (based on Harmony chat template)
        for (auto message : chat) {
            std::string role(message->role);
            ss << "<|start|>" << role << "<|message|>" << message->content;
            ss << (role == "assistant" ? "<|return|>" : "<|end|>");
        }
        if (add_ass) {
            ss << "<|start|>assistant";
        }
    } else if (tmpl == LLM_CHAT_TEMPLATE_GROK_2) {
        for (auto message : chat) {
            std::string role(message->role);
            if (role == "system") {
                ss << "System: " << trim(message->content) << "<|separator|>\n\n";
            }
            else if (role == "user") {
                ss << "Human: " << trim(message->content) << "<|separator|>\n\n";
            }
            else if (role == "assistant") {
                ss << "Assistant: " << message->content << "<|separator|>\n\n";
            }
        }
        if (add_ass) {
            ss << "Assistant:";
        }
    } else if (tmpl == LLM_CHAT_TEMPLATE_SEED_OSS) {
        for (auto message: chat) {
            std::string role(message->role);
            ss << "<seed:bos>" << role << "\n" << (role == "assistant" ? trim(message->content) : message->content) << "<seed:eos>";
        }
        if (add_ass) {
            ss << "<seed:bos>assistant\n";
        }
    } else {
        // template not supported
        return -1;
    }
    dest = ss.str();
    return dest.size();
}

int32_t llama_chat_apply_template(
                              const char * tmpl,
         const struct llama_chat_message * chat,
                                  size_t   n_msg,
                                    bool   add_ass,
                                    char * buf,
                                 int32_t   length) {
    std::string curr_tmpl(tmpl == nullptr ? "" : tmpl);
    //if (tmpl == nullptr) {
    //    GGML_ASSERT(model != nullptr);

    //    // load template from model, if available
    //    const auto & it = model->gguf_kv.find("tokenizer.chat_template");
    //    if (it != model->gguf_kv.end() && it->second.size() > 0) {
    //        curr_tmpl = it->second;
    //    }
    //    else {
    //        // worst case: there is no information about template, we will use chatml by default
    //        curr_tmpl = "chatml";  // see llama_chat_apply_template_internal
    //    }
    //}

    // format the chat to string
    std::vector<const llama_chat_message *> chat_vec;
    chat_vec.resize(n_msg);
    for (size_t i = 0; i < n_msg; i++) {
        chat_vec[i] = &chat[i];
    }

    std::string formatted_chat;
    llm_chat_template detected_tmpl = llama_chat_detect_template(curr_tmpl);
    if (detected_tmpl == LLM_CHAT_TEMPLATE_UNKNOWN) {
        return -1;
    }
    int32_t res = llama_chat_apply_template_internal(detected_tmpl, chat_vec, formatted_chat, add_ass);
    if (res < 0) {
        return res;
    }
    if (buf && length > 0) {
        strncpy(buf, formatted_chat.c_str(), length);
    }
    return res;
}

int32_t llama_chat_builtin_templates(const char ** output, size_t len) {
    auto it = LLM_CHAT_TEMPLATES.begin();
    for (size_t i = 0; i < std::min(len, LLM_CHAT_TEMPLATES.size()); i++) {
        output[i] = it->first.c_str();
        std::advance(it, 1);
    }
    return (int32_t) LLM_CHAT_TEMPLATES.size();
}
//
// grammar
//

void llama_grammar_free(struct llama_grammar * grammar) {
    llama_grammar_free_impl(grammar);
}


struct llama_grammar * llama_grammar_copy(const struct llama_grammar * grammar) {
    return llama_grammar_clone_impl(*grammar);
}

void llama_grammar_apply(
      const struct llama_grammar * grammar,
      const struct llama_context * ctx,
          llama_token_data_array * candidates) {
    llama_grammar_sample_impl(grammar, &ctx->model.vocab, &ctx->sampling, candidates);
}

void llama_sample_grammar(
            struct llama_context * ctx,
          llama_token_data_array * candidates,
      const struct llama_grammar * grammar) {
    llama_grammar_apply(grammar, ctx, candidates);
}

void llama_grammar_accept_token(
            struct llama_grammar * grammar,
            struct llama_context * ctx,
                     llama_token   token) {
    llama_grammar_accept_impl(*grammar, &ctx->model.vocab, &ctx->sampling, token);
}

//
// sampling
//

void llama_set_rng_seed(struct llama_context * ctx, uint32_t seed) {
    llama_set_rng_seed_impl(&ctx->sampling, seed);
}

void llama_sample_softmax(struct llama_context * ctx, llama_token_data_array * candidates) {
    llama_sample_softmax_impl(ctx ? &ctx->sampling : nullptr, candidates, /* normalize */ true);
}

void llama_sample_dist(struct llama_context * ctx, llama_token_data_array * candidates) {
    llama_sample_softmax_impl(ctx ? &ctx->sampling : nullptr, candidates,  /* normalize */ true, /* sort */ false);

}
void llama_sample_top_k(struct llama_context * ctx, llama_token_data_array * candidates, int32_t k, size_t min_keep) {
    llama_sample_top_k_impl(ctx ? &ctx->sampling : nullptr, candidates, k, min_keep);
}

void llama_sample_top_p(struct llama_context * ctx, llama_token_data_array * candidates, float p, size_t min_keep) {
    llama_sample_top_p_impl(ctx ? &ctx->sampling : nullptr, candidates, p, min_keep);
}

void llama_sample_min_p(struct llama_context * ctx, llama_token_data_array * candidates, float p, size_t min_keep) {
    llama_sample_min_p_impl(ctx ? &ctx->sampling : nullptr, candidates, p, min_keep);
}

void llama_sample_tail_free(struct llama_context * ctx, llama_token_data_array * candidates, float z, size_t min_keep) {
    llama_sample_tail_free_impl(ctx ? &ctx->sampling : nullptr, candidates, z, min_keep);
}

void llama_sample_typical(struct llama_context * ctx, llama_token_data_array * candidates, float p, size_t min_keep) {
    llama_sample_typical_impl(ctx ? &ctx->sampling : nullptr, candidates, p, min_keep);
}

void llama_sample_entropy(struct llama_context * ctx, llama_token_data_array * candidates_p, float min_temp, float max_temp, float exponent_val) {
    llama_sample_entropy_impl(ctx ? &ctx->sampling : nullptr, candidates_p, min_temp, max_temp, exponent_val);
}

void llama_sample_temp(struct llama_context * ctx, llama_token_data_array * candidates_p, float temp) {
    llama_sample_temp_impl(ctx ? &ctx->sampling : nullptr, candidates_p, temp);
}

void llama_sample_xtc(struct llama_context * ctx, llama_token_data_array * candidates_p,
                           float   probability, float threshold, size_t min_keep) {
    llama_sample_xtc_impl(ctx ? &ctx->sampling : nullptr, candidates_p, probability, threshold, min_keep);
}

void llama_sample_top_n_sigma(struct llama_context * ctx, llama_token_data_array * candidates_p, float top_n_sigma) {
    llama_sample_top_n_sigma_impl(ctx ? &ctx->sampling : nullptr, candidates_p, top_n_sigma);
}


void llama_sample_dry([[maybe_unused]] struct llama_context* ctx, struct llama_sampler_dry* smpl,  llama_token_data_array* candidates_p) {
    llama_sampler_dry_apply(smpl, candidates_p);
}

void llama_sample_adaptive_p(llama_context * ctx,
                   llama_token_data_array  * candidates,
                 llama_sampler_adaptive_p  * adapt_p_ctx) {
    llama_sample_adaptive_p_impl(&ctx->sampling, candidates, adapt_p_ctx);
}

void llama_prep_adaptive_p(struct llama_context * ctx, llama_token_data_array * candidates, struct llama_sampler_adaptive_p * adapt_p_ctx) {
    llama_prep_adaptive_p_impl(&ctx->sampling, candidates, adapt_p_ctx);
}


void llama_sample_repetition_penalties(
            struct llama_context * ctx,
          llama_token_data_array * candidates,
               const llama_token * last_tokens,
                          size_t   penalty_last_n,
                           float   penalty_repeat,
                           float   penalty_freq,
                           float   penalty_present) {
    llama_sample_repetition_penalties_impl(ctx ? &ctx->sampling : nullptr, candidates, last_tokens, penalty_last_n, penalty_repeat, penalty_freq, penalty_present);
}

void llama_sample_apply_guidance(
          struct llama_context * ctx,
                         float * logits,
                         float * logits_guidance,
                         float   scale) {
    llama_sample_apply_guidance_impl(&ctx->sampling, logits, logits_guidance, scale);
}

llama_token llama_sample_token_mirostat(struct llama_context * ctx, llama_token_data_array * candidates, float tau, float eta, int32_t m, float * mu) {
    return llama_sample_token_mirostat_impl(&ctx->sampling, candidates, tau, eta, m, mu);
}

llama_token llama_sample_token_mirostat_v2(struct llama_context * ctx, llama_token_data_array * candidates, float tau, float eta, float * mu) {
    return llama_sample_token_mirostat_v2_impl(ctx ? &ctx->sampling : nullptr, candidates, tau, eta, mu);
}

llama_token llama_sample_token_greedy(struct llama_context * ctx, llama_token_data_array * candidates) {
    return llama_sample_token_greedy_impl(ctx ? &ctx->sampling : nullptr, candidates);
}

llama_token llama_sample_token_greedy_logits(struct llama_context * ctx, const float * logits, int32_t n_logits) {
    return llama_sample_token_greedy_logits_impl(ctx ? &ctx->sampling : nullptr, logits, n_logits);
}

llama_token llama_sample_token_with_rng(struct llama_context * ctx, llama_token_data_array * candidates, std::mt19937 & rng) {
    return llama_sample_token_with_rng_impl(&ctx->sampling, candidates, rng);
}

llama_token llama_sample_token(struct llama_context * ctx, llama_token_data_array * candidates) {
    return llama_sample_token_with_rng_impl(&ctx->sampling, candidates, ctx->sampling.rng);
}

llama_token llama_sample_token_adaptive_p(
               struct llama_context * ctx,
             llama_token_data_array * candidates,
    struct llama_sampler_adaptive_p * adapt_p_ctx,
                       std::mt19937 & rng) {
    return llama_sample_token_adaptive_p_impl(&ctx->sampling, candidates, adapt_p_ctx, rng);
}

int llama_split_path(char * split_path, size_t maxlen, const char * path_prefix, int split_no, int split_count) {
    static const char * const SPLIT_PATH_FORMAT = "%s-%05d-of-%05d.gguf";
    if (snprintf(split_path, maxlen, SPLIT_PATH_FORMAT, path_prefix, split_no + 1, split_count)) {
        return strlen(split_path);
    }
    return 0;
}


struct llama_sampler_dry * llama_sampler_init_dry(const struct llama_vocab* vocab, float dry_multiplier, float dry_base, int32_t dry_allowed_length, int32_t dry_penalty_last_n, const char** seq_breakers, size_t num_breakers) {
    return llama_sampler_init_dry_impl(*vocab, vocab->n_tokens(), dry_multiplier, dry_base, dry_allowed_length, dry_penalty_last_n, seq_breakers, num_breakers);
}

void llama_sampler_dry_reset(struct llama_sampler_dry* smpl) {
    if (!smpl) {
        return;
    }
    smpl->last_tokens.clear();
    smpl->dry_repeat_count.clear();
    smpl->dry_max_token_repeat.clear();
}

void llama_sampler_dry_free(struct llama_sampler_dry* smpl) {
    delete smpl;
}

struct llama_sampler_dry* llama_sampler_dry_clone(struct llama_sampler_dry* smpl) {
    if (!smpl) {
        return nullptr;
    }
    return new llama_sampler_dry {
        /* .total_context_size     = */ smpl->total_context_size,
        /* .dry_multiplier         = */ smpl->dry_multiplier,
        /* .dry_base               = */ smpl->dry_base,
        /* .dry_allowed_length     = */ smpl->dry_allowed_length,
        /* .dry_penalty_last_n     = */ smpl->dry_penalty_last_n,
        /* .dry_processed_breakers = */ smpl->dry_processed_breakers,
        /* .dry_repeat_count       = */ smpl->dry_repeat_count,
        /* .dry_max_token_repeat   = */ smpl->dry_max_token_repeat,
        /* .last_tokens            = */ smpl->last_tokens,
    };
}

void llama_sampler_dry_accept(struct llama_sampler_dry* smpl, llama_token token) {
    if (!smpl) {
        return;
    }
    if (smpl->dry_multiplier == 0.0f || smpl->dry_base < 1.0f || smpl->dry_penalty_last_n == 0) {
        return;
    }
    smpl->last_tokens.push_back(token);
}


struct llama_sampler_adaptive_p * llama_init_adaptive_p(const float target, const float decay, const bool updt_w_cur, const uint32_t seed) {
    return llama_init_adaptive_p_impl(target, decay, updt_w_cur, seed);
}

struct llama_sampler_adaptive_p * llama_clone_adaptive_p(const struct llama_sampler_adaptive_p * adapt_p_ctx) {
    if (adapt_p_ctx == nullptr) {
        return nullptr;
    }

    return new llama_sampler_adaptive_p(*adapt_p_ctx);
}

void llama_free_adaptive_p(struct llama_sampler_adaptive_p * adapt_p_ctx) {
    delete adapt_p_ctx;
}

void llama_review_adaptive_p(struct llama_sampler_adaptive_p * adapt_p_ctx, const size_t n_unsent, const bool rewind_status) {
    llama_review_adaptive_p_impl(adapt_p_ctx, n_unsent, rewind_status);
}


int llama_split_prefix(char * dest, size_t maxlen, const char * split_path, int split_no, int split_count) {
    std::string str_split_path(split_path);
    char postfix[32];
    snprintf(postfix, 32, "-%05d-of-%05d.gguf", split_no + 1, split_count);
    std::string str_postfix(postfix);

    // check if dest ends with postfix
    int size_prefix = str_split_path.size() - str_postfix.size();
    if (size_prefix > 0 && str_split_path.find(str_postfix, size_prefix) != std::string::npos) {
        snprintf(dest, std::min((size_t) size_prefix + 1, maxlen), "%s", split_path);
        return size_prefix;
    }

    return 0;
}

struct llama_timings llama_get_timings(struct llama_context * ctx) {
    struct llama_timings result = {
        /*.t_start_ms  =*/ 1e-3 * ctx->t_start_us,
        /*.t_end_ms    =*/ 1.00 * ggml_time_ms(),
        /*.t_load_ms   =*/ 1e-3 * ctx->t_load_us,
        /*.t_sample_ms =*/ 1e-3 * ctx->sampling.t_sample_us,
        /*.t_p_eval_ms =*/ 1e-3 * ctx->t_p_eval_us,
        /*.t_eval_ms   =*/ 1e-3 * ctx->t_eval_us,

        /*.n_sample =*/ std::max(1, ctx->sampling.n_sample),
        /*.n_p_eval =*/ std::max(0, ctx->n_p_eval),
        /*.n_eval   =*/ std::max(1, ctx->n_eval),
    };

    return result;
}

void llama_print_timings(struct llama_context * ctx) {
    const llama_timings timings = llama_get_timings(ctx);

    LLAMA_LOG_INFO("\n");
    LLAMA_LOG_INFO("%s:        load time = %10.2f ms\n", __func__, timings.t_load_ms);
    LLAMA_LOG_INFO("%s:      sample time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, timings.t_sample_ms, timings.n_sample, timings.t_sample_ms / timings.n_sample, 1e3 / timings.t_sample_ms * timings.n_sample);
    LLAMA_LOG_INFO("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, timings.t_p_eval_ms, timings.n_p_eval, timings.t_p_eval_ms / timings.n_p_eval, 1e3 / timings.t_p_eval_ms * timings.n_p_eval);
    LLAMA_LOG_INFO("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, timings.t_eval_ms, timings.n_eval, timings.t_eval_ms / timings.n_eval, 1e3 / timings.t_eval_ms * timings.n_eval);
    LLAMA_LOG_INFO("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (timings.t_end_ms - timings.t_start_ms), (timings.n_p_eval + timings.n_eval));
}

void llama_reset_timings(struct llama_context * ctx) {
    ctx->t_start_us  = ggml_time_us();
    ctx->t_eval_us   = ctx->n_eval   = 0;
    ctx->t_p_eval_us = ctx->n_p_eval = 0;

    ctx->sampling.reset_timings();
}

const char * llama_print_system_info(void) {
    static std::string s;

    s  = "";
    s += "AVX = "         + std::to_string(ggml_cpu_has_avx())         + " | ";
    s += "AVX_VNNI = "    + std::to_string(ggml_cpu_has_avx_vnni())    + " | ";
    s += "AVX2 = "        + std::to_string(ggml_cpu_has_avx2())        + " | ";
    s += "AVX512 = "      + std::to_string(ggml_cpu_has_avx512())      + " | ";
    s += "AVX512_VBMI = " + std::to_string(ggml_cpu_has_avx512_vbmi()) + " | ";
    s += "AVX512_VNNI = " + std::to_string(ggml_cpu_has_avx512_vnni()) + " | ";
    s += "AVX512_BF16 = " + std::to_string(ggml_cpu_has_avx512_bf16()) + " | ";
    s += "FMA = "         + std::to_string(ggml_cpu_has_fma())         + " | ";
    s += "NEON = "        + std::to_string(ggml_cpu_has_neon())        + " | ";
    s += "SVE = "         + std::to_string(ggml_cpu_has_sve())         + " | ";
    s += "ARM_FMA = "     + std::to_string(ggml_cpu_has_arm_fma())     + " | ";
    s += "F16C = "        + std::to_string(ggml_cpu_has_f16c())        + " | ";
    s += "FP16_VA = "     + std::to_string(ggml_cpu_has_fp16_va())     + " | ";
    s += "WASM_SIMD = "   + std::to_string(ggml_cpu_has_wasm_simd())   + " | ";
    s += "SSE3 = "        + std::to_string(ggml_cpu_has_sse3())        + " | ";
    s += "SSSE3 = "       + std::to_string(ggml_cpu_has_ssse3())       + " | ";
    s += "VSX = "         + std::to_string(ggml_cpu_has_vsx())         + " | ";
    s += "MATMUL_INT8 = " + std::to_string(ggml_cpu_has_matmul_int8()) + " | ";

    return s.c_str();
}

void llama_dump_timing_info_yaml(FILE * stream, const llama_context * ctx) {
    fprintf(stream, "\n");
    fprintf(stream, "###########\n");
    fprintf(stream, "# Timings #\n");
    fprintf(stream, "###########\n");
    fprintf(stream, "\n");

    fprintf(stream, "mst_eval: %.2f  # ms / token during generation\n",
            1.0e-3 * ctx->t_eval_us / ctx->n_eval);
    fprintf(stream, "mst_p_eval: %.2f  # ms / token during prompt processing\n",
            1.0e-3 * ctx->t_p_eval_us / ctx->n_p_eval);
    fprintf(stream, "mst_sample: %.2f  # ms / token during sampling\n",
            1.0e-3 * ctx->sampling.t_sample_us / ctx->sampling.n_sample);
    fprintf(stream, "n_eval: %d  # number of tokens generated (excluding the first one)\n", ctx->n_eval);
    fprintf(stream, "n_p_eval: %d  # number of tokens processed in batches at the beginning\n", ctx->n_p_eval);
    fprintf(stream, "n_sample: %d  # number of sampled tokens\n", ctx->sampling.n_sample);
    fprintf(stream, "t_eval_us: %" PRId64 "  # total microseconds spent generating tokens\n", ctx->t_eval_us);
    fprintf(stream, "t_load_us: %" PRId64 "  # total microseconds spent loading the model\n", ctx->t_load_us);
    fprintf(stream, "t_p_eval_us: %" PRId64 "  # total microseconds spent prompt processing\n", ctx->t_p_eval_us);
    fprintf(stream, "t_sample_us: %" PRId64 "  # total microseconds spent sampling\n", ctx->sampling.t_sample_us);
    fprintf(stream, "ts_eval: %.2f  # tokens / second during generation\n",
            1.0e6 * ctx->n_eval / ctx->t_eval_us);
    fprintf(stream, "ts_p_eval: %.2f  # tokens / second during prompt processing\n",
            1.0e6 * ctx->n_p_eval / ctx->t_p_eval_us);
    fprintf(stream, "ts_sample: %.2f  # tokens / second during sampling\n",
            1.0e6 * ctx->sampling.n_sample / ctx->sampling.t_sample_us);
}

// For internal test use
const std::vector<std::pair<std::string, struct ggml_tensor *>> & llama_internal_get_tensor_map(
    struct llama_context * ctx
) {
    return ctx->model.tensors_by_name;
}

void llama_log_set(ggml_log_callback log_callback, void * user_data) {
    g_state.log_callback = log_callback ? log_callback : llama_log_callback_default;
    g_state.log_callback_user_data = user_data;
#ifdef GGML_USE_METAL
    ggml_backend_metal_log_set_callback(g_state.log_callback, g_state.log_callback_user_data);
#elif defined(GGML_USE_CUDA)
    ggml_backend_cuda_log_set_callback(g_state.log_callback, g_state.log_callback_user_data);
#elif defined(GGML_USE_CANN)
    ggml_backend_cann_log_set_callback(g_state.log_callback, g_state.log_callback_user_data);
#endif
}

static void llama_log_internal_v(ggml_log_level level, const char * format, va_list args) {
    va_list args_copy;
    va_copy(args_copy, args);
    char buffer[128];
    int len = vsnprintf(buffer, 128, format, args);
    if (len < 128) {
        g_state.log_callback(level, buffer, g_state.log_callback_user_data);
    } else {
        char* buffer2 = new char[len+1];
        vsnprintf(buffer2, len+1, format, args_copy);
        buffer2[len] = 0;
        g_state.log_callback(level, buffer2, g_state.log_callback_user_data);
        delete[] buffer2;
    }
    va_end(args_copy);
}

void llama_log_internal(ggml_log_level level, const char * format, ...) {
    va_list args;
    va_start(args, format);
    llama_log_internal_v(level, format, args);
    va_end(args);
}

void llama_log_callback_default(ggml_log_level level, const char * text, void * user_data) {
    (void) level;
    (void) user_data;
    fputs(text, stderr);
    fflush(stderr);
}

void llama_set_offload_policy(struct llama_context * lctx, int op, bool on_or_off) {
    if (!lctx || !lctx->sched) return;
    const char * op_name = op < 0 || op >= int(GGML_OP_COUNT) ? "all ops" : ggml_op_name(ggml_op(op));
    LLAMA_LOG_INFO("XXXXXXXXXXXXXXXXXXXXXXXXXXXX offload(%s) = %d\n", op_name, on_or_off);
    llama_set_op_offload(*lctx, op, on_or_off);
}

void llama_set_draft_input_hidden_state(struct llama_context * ctx, const float * hidden_state) {
    ctx->draft_input_hidden_state_owned.clear();
    ctx->draft_input_hidden_state = hidden_state;
    ctx->draft_input_hidden_state_n_floats = ctx->inp_mtp_states
        ? ggml_nbytes(ctx->inp_mtp_states) / sizeof(float)
        : llama_mtp_state_n_embd(ctx);
}

void llama_set_mtp_target_context(struct llama_context * ctx, struct llama_context * target_ctx) {
    ctx->mtp_target_ctx = target_ctx;
}

size_t llama_fill_from_utf8(void* utf8, void* cpts, void* scripts) {
    return unicode_fill_from_utf8((std::string*)utf8, (std::vector<uint32_t>*)cpts, (std::vector<std::string>*)scripts);
}


bool llama_reload_changed_tensors(struct llama_context * ctx) {
    if (!ctx) return false;
    llama_model & model = const_cast<llama_model &>(ctx->model);
    if (!model.reload) return false;
    bool result = model.reload->reload_changed_tensors(model);
    if (result) {
        // Reset cached compute graphs so they are rebuilt with new tensor pointers/sizes
        ctx->prev.reset();
        ctx->prev_mtp.reset();
    }
    return result;
}

std::vector<llama_model *> & llama_all_loaded_models() {
    static std::vector<llama_model *> models;
    return models;
}
