// --numa shard: graphs computed at the same time must not share the node-local barrier.
// Each graph chains transposes, so a thread released early reads rows that other threads
// have not written yet and the result is wrong; a mixed-up barrier can also hang (watchdog).
// Needs two or more NUMA nodes; skips otherwise.

#undef NDEBUG
#include "ggml.h"
#include "../ggml/src/ggml-numa-impl.h"

#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <future>
#include <mutex>
#include <thread>
#include <vector>

static constexpr int N     = 128; // square, so the transposes chain
static constexpr int STEPS = 64;  // even: the transposes cancel out
static constexpr int RUNS  = 200;

struct graph_case {
    ggml_context * ctx = nullptr;
    ggml_cgraph  * gf  = nullptr;
    ggml_tensor  * input = nullptr;
    ggml_tensor  * out = nullptr;
    std::vector<uint8_t> work;
    int n_threads = 0;
};

static void build(graph_case & c, int n_threads) {
    ggml_init_params ip = { /*.mem_size =*/ (size_t) 64 << 20, /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ false };
    c.ctx = ggml_init(ip);
    assert(c.ctx);
    ggml_tensor * x   = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, N, N);
    c.input = x;
    ggml_tensor * one = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, N, N);
    for (int i = 0; i < N*N; ++i) {
        ((float *) one->data)[i] = 1.0f;
    }
    ggml_tensor * cur = x;
    for (int s = 0; s < STEPS; ++s) {
        cur = ggml_add(c.ctx, ggml_cont(c.ctx, ggml_transpose(c.ctx, cur)), one);
    }
    c.gf = ggml_new_graph(c.ctx);
    ggml_build_forward_expand(c.gf, cur);
    c.out       = cur;
    c.n_threads = n_threads;
    c.work.resize(ggml_graph_plan(c.gf, n_threads).work_size);
}

static bool run(graph_case & c, int offset, ggml_abort_callback callback = nullptr, void * data = nullptr) {
    // Vary each run so that stale intermediate rows cannot pass the exactness check.
    for (int i = 0; i < N*N; ++i) {
        ((float *) c.input->data)[i] = (float) (i + offset);
    }
    ggml_cplan plan = ggml_graph_plan(c.gf, c.n_threads);
    plan.work_data = c.work.empty() ? nullptr : c.work.data();
    plan.abort_callback = callback;
    plan.abort_callback_data = data;
    if (ggml_graph_compute(c.gf, &plan) != GGML_STATUS_SUCCESS) {
        return false;
    }
    const float * o = (const float *) c.out->data;
    for (int i = 0; i < N*N; ++i) {
        if (o[i] != (float) (i + offset + STEPS)) {
            fprintf(stderr, "%d threads: out[%d] = %g, expected %d\n", c.n_threads, i, o[i], i + offset + STEPS);
            return false;
        }
    }
    return true;
}

static void check_available() {
    assert(ggml_numa_barrier_try_acquire(4, 1));
    ggml_numa_barrier_release();
}

struct overlap {
    std::promise<void> entered, resume;
    bool paused = false;
};

// Worker 0 calls this before the first end-of-op barrier. Other workers must
// wait for it, so the second graph must finish entirely on its own barrier.
static bool pause_owner(void * data) {
    auto & sync = *static_cast<overlap *>(data);
    if (!sync.paused) {
        sync.paused = true;
        assert(!ggml_numa_barrier_try_acquire(3, 1));
        sync.entered.set_value();
        sync.resume.get_future().wait();
        assert(!ggml_numa_barrier_try_acquire(3, 1));
    }
    return false;
}

int main() {
    // The first ggml_init initializes g_state, including its NUMA fields.
    ggml_free(ggml_init({0, nullptr, false}));
    ggml_numa_init(GGML_NUMA_STRATEGY_SHARD);
    if (!ggml_numa_shard_active()) {
        printf("test-numa-barrier: skipped, needs two or more NUMA nodes\n");
        return 77;
    }

    // a mixed-up barrier can spin forever: fail instead of hanging the test run
    std::mutex m;
    std::condition_variable cv;
    bool done = false;
    std::thread watchdog([&] {
        std::unique_lock<std::mutex> lock(m);
        if (!cv.wait_for(lock, std::chrono::seconds(120), [&] { return done; })) {
            fprintf(stderr, "test-numa-barrier: timed out\n");
            std::abort();
        }
    });

    graph_case a, b;
    const int n = ggml_numa_node_count();
    build(a, 2*n);
    build(b, 2*n - 1); // odd team: uneven split across the nodes
    assert(ggml_numa_shard_active());

    check_available();
    overlap sync;
    std::thread owner([&] { assert(run(a, 0, pause_owner, &sync)); });
    sync.entered.get_future().wait();
    assert(run(b, 1));
    sync.resume.set_value();
    owner.join();
    check_available();

    // The former fallback team must now acquire the barrier and release it even on abort.
    ggml_cplan plan = ggml_graph_plan(b.gf, b.n_threads);
    plan.work_data = b.work.empty() ? nullptr : b.work.data();
    plan.abort_callback = [](void *) {
        assert(!ggml_numa_barrier_try_acquire(4, 1));
        return true;
    };
    assert(ggml_graph_compute(b.gf, &plan) == GGML_STATUS_ABORTED);
    check_available();

    // Stress different interleavings without forcing which team acquires first.
    std::atomic<int> failures{0};
    auto loop = [&](graph_case & c) {
        for (int r = 0; r < RUNS; ++r) {
            if (!run(c, r + 2)) {
                failures++;
            }
        }
    };
    std::thread ta(loop, std::ref(a));
    std::thread tb(loop, std::ref(b));
    ta.join();
    tb.join();
    assert(failures == 0);

    check_available();
    assert(run(a, RUNS + 2));
    assert(run(b, RUNS + 3));

    {
        std::lock_guard<std::mutex> lock(m);
        done = true;
    }
    cv.notify_one();
    watchdog.join();

    ggml_free(a.ctx);
    ggml_free(b.ctx);
    printf("test-numa-barrier: OK\n");
    return 0;
}
