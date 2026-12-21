// ggml_backend_cpu_parallel_host_copy takes its team (thread count, CPU affinity) from the CPU backend it is
// given, not from whichever graph ran last in the process. Two backends with different teams compute graphs
// and copy at the same time; every copy must be complete and stay inside its range. Also covers a serialized
// nested OpenMP region, an aborted graph and the serial fallbacks. Skips without OpenMP.

#undef NDEBUG
#include "ggml.h"
#include "ggml-backend.h"

#include <omp.h>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

#ifdef TEST_WRAP_HOST_COPY
static thread_local int observed_threads;
static thread_local std::vector<int32_t> observed_cpus;

extern "C" bool __real_ggml_parallel_host_copy_n(const ggml_host_copy_range *, int, int, const int32_t *, int);
extern "C" bool __wrap_ggml_parallel_host_copy_n(const ggml_host_copy_range * items, int count,
                                                 int threads, const int32_t * cpus, int n_cpus) {
    observed_threads = threads;
    observed_cpus.clear();
    if (n_cpus > 0) observed_cpus.assign(cpus, cpus + n_cpus);
    return __real_ggml_parallel_host_copy_n(items, count, threads, cpus, n_cpus);
}
#endif

static constexpr size_t GUARD = 8;
static constexpr int    RUNS  = 100;

static bool copy_ok(ggml_backend_t backend, const std::vector<size_t> & lens, int salt) {
    std::vector<std::vector<uint8_t>> src(lens.size()), dst(lens.size());
    std::vector<ggml_host_copy_range> items;
    for (size_t k = 0; k < lens.size(); ++k) {
        src[k].resize(lens[k]);
        for (size_t i = 0; i < lens[k]; ++i) {
            src[k][i] = (uint8_t) (i*31 + k*7 + salt);
        }
        dst[k].assign(lens[k] + 2*GUARD, 0xAA);
        items.push_back({dst[k].data() + GUARD, src[k].data(), lens[k]});
    }
    if (!ggml_backend_cpu_parallel_host_copy(backend, items.data(), (int) items.size())) {
        fprintf(stderr, "test-host-copy: copy refused\n");
        return false;
    }
    for (size_t k = 0; k < lens.size(); ++k) {
        if (memcmp(dst[k].data() + GUARD, src[k].data(), lens[k]) != 0) {
            fprintf(stderr, "test-host-copy: range %zu (%zu bytes) incomplete\n", k, lens[k]);
            return false;
        }
        for (size_t i = 0; i < GUARD; ++i) {
            if (dst[k][i] != 0xAA || dst[k][GUARD + lens[k] + i] != 0xAA) {
                fprintf(stderr, "test-host-copy: range %zu: write outside the range\n", k);
                return false;
            }
        }
    }
    return true;
}

struct graph_case {
    ggml_context * ctx = nullptr;
    ggml_cgraph  * gf  = nullptr;
};

static graph_case make_graph() {
    graph_case g;
    g.ctx = ggml_init({(size_t) 4 << 20, nullptr, false});
    assert(g.ctx);
    ggml_tensor * a = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, 64, 64);
    memset(a->data, 0, ggml_nbytes(a));
    g.gf = ggml_new_graph(g.ctx);
    ggml_build_forward_expand(g.gf, ggml_scale(g.ctx, a, 2.0f));
    return g;
}

int main() {
    const std::vector<size_t> lens = { 1, 3, 4097, ((size_t) 1 << 20) + 5 };

    // serial fallbacks: these must refuse and copy nothing
    {
        int src = 1, dst = 0;
        const ggml_host_copy_range item = {&dst, &src, sizeof(src)};
        assert(!ggml_backend_cpu_parallel_host_copy(nullptr, &item, 1));
        assert(!ggml_parallel_host_copy(&item, 1));                       // no graph on this thread
        assert(!ggml_parallel_host_copy_n(&item, 1, 1, nullptr, 0));      // one thread
        assert(dst == 0);
        if (!ggml_parallel_host_copy_n(&item, 1, 2, nullptr, 0)) {
            printf("test-host-copy: skipped, no OpenMP\n");
            return 77;
        }
        assert(dst == 1);
    }

    ggml_backend_t b4 = ggml_backend_cpu_init();
    ggml_backend_t b3 = ggml_backend_cpu_init();
    assert(b4 && b3);
    ggml_backend_cpu_set_n_threads(b4, 4);
    ggml_backend_cpu_set_n_threads(b3, 3);   // odd team
    const int ncpu = std::max(1, (int) std::thread::hardware_concurrency());
    const int32_t aff4[] = { 0, ncpu > 1 ? 1 : 0 };
    const int32_t aff3[] = { ncpu - 1 };
    ggml_backend_cpu_set_cpu_affinity(b4, aff4, 2);
    ggml_backend_cpu_set_cpu_affinity(b3, aff3, 1);

    // a one-thread backend falls back to a serial copy
    {
        ggml_backend_t b1 = ggml_backend_cpu_init();
        ggml_backend_cpu_set_n_threads(b1, 1);
        int src = 1, dst = 0;
        const ggml_host_copy_range item = {&dst, &src, sizeof(src)};
        assert(!ggml_backend_cpu_parallel_host_copy(b1, &item, 1));
        assert(dst == 0);
        ggml_backend_free(b1);
    }

    // no graph has run on a backend yet: its own settings still apply
    assert(copy_ok(b4, lens, 1));
    assert(copy_ok(b3, lens, 2));

    // overlapping graphs and copies on two backends with different teams
    std::atomic<int> failures{0};
    auto loop = [&](ggml_backend_t backend, int salt) {
        graph_case g = make_graph();
        for (int r = 0; r < RUNS; ++r) {
#ifdef TEST_WRAP_HOST_COPY
            observed_threads = 0;
#endif
            if (ggml_backend_graph_compute(backend, g.gf) != GGML_STATUS_SUCCESS || !copy_ok(backend, lens, salt + r)) {
                failures++;
            }
#ifdef TEST_WRAP_HOST_COPY
            assert(observed_threads == (backend == b4 ? 4 : 3));
            const auto expected = backend == b4 ? std::vector<int32_t>(aff4, aff4 + 2)
                                                : std::vector<int32_t>(aff3, aff3 + 1);
            assert(observed_cpus == expected);
#endif
        }
        ggml_free(g.ctx);
    };
    std::thread ta(loop, b4, 10);
    std::thread tb(loop, b3, 20);
    ta.join();
    tb.join();
    assert(failures == 0);

    // an aborted graph leaves the backend usable for copies and for the next graph
    {
        graph_case g = make_graph();
        int src = 42, dst = 0;
        const ggml_host_copy_range item = {&dst, &src, sizeof(src)};
        // A serialized graph clears the caller's saved team. Explicit backend
        // copies still work when the runtime supplies just one worker.
        int workers = 0;
        #pragma omp parallel num_threads(4)
        {
            #pragma omp master
            workers = omp_get_num_threads();
        }
        assert(ggml_backend_graph_compute(b4, g.gf) == GGML_STATUS_SUCCESS);
        assert(ggml_parallel_host_copy(&item, 1) == (workers > 1));
        assert(dst == (workers > 1 ? src : 0));
        dst = 0;
        std::thread other([&] { assert(!ggml_parallel_host_copy(&item, 1) && dst == 0); });
        other.join();
        ggml_backend_cpu_set_abort_callback(b4, [](void *) { return true; }, nullptr);
        assert(ggml_backend_graph_compute(b4, g.gf) == GGML_STATUS_ABORTED);
        assert(!ggml_parallel_host_copy(&item, 1) && dst == 0);
        assert(copy_ok(b4, lens, 3));
        ggml_backend_cpu_set_abort_callback(b4, nullptr, nullptr);
        assert(ggml_backend_graph_compute(b4, g.gf) == GGML_STATUS_SUCCESS);
        assert(copy_ok(b4, lens, 4));
        ggml_free(g.ctx);
    }

    // one worker: a nested region is serialized when only one level may be active
    omp_set_max_active_levels(1);
    bool ok = false;
    #pragma omp parallel num_threads(2)
    {
        #pragma omp single
        {
            int inner = 0;
            #pragma omp parallel num_threads(2)
            {
                inner = omp_get_num_threads();
            }
            assert(inner == 1); // the case under test
            ok = copy_ok(b4, lens, 5);
        }
    }
    assert(ok);

    ggml_backend_free(b4);
    ggml_backend_free(b3);
    printf("test-host-copy: OK\n");
    return 0;
}
