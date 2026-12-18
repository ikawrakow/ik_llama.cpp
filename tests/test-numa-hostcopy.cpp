// --numa shard: ggml_parallel_host_copy splits every range between the nodes' threads. OpenMP can give
// a smaller team than asked, down to one worker in a serialized nested region; the copy must still be
// complete. Also checks odd teams, odd lengths and several ranges, and that nothing outside them is written.
// Needs two NUMA nodes; skips otherwise.

#undef NDEBUG
#include "ggml.h"
#include "ggml-numa.h"

#include <omp.h>

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static constexpr size_t GUARD = 8;

// ggml_parallel_host_copy reuses the team of the last ggml_graph_compute
static void run_graph(int n_threads) {
    ggml_context * ctx = ggml_init({(size_t) 4 << 20, nullptr, false});
    assert(ctx);
    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 64);
    memset(a->data, 0, ggml_nbytes(a));
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, ggml_scale(ctx, a, 2.0f));
    assert(ggml_graph_compute_with_ctx(ctx, gf, n_threads) == GGML_STATUS_SUCCESS);
    ggml_free(ctx);
}

static bool copy_ok(const std::vector<size_t> & lens) {
    std::vector<std::vector<uint8_t>> src(lens.size()), dst(lens.size());
    std::vector<ggml_host_copy_range> items;
    for (size_t k = 0; k < lens.size(); ++k) {
        src[k].resize(lens[k]);
        for (size_t i = 0; i < lens[k]; ++i) {
            src[k][i] = (uint8_t) (i*31 + k*7 + 1);
        }
        dst[k].assign(lens[k] + 2*GUARD, 0xAA);
        items.push_back({dst[k].data() + GUARD, src[k].data(), lens[k]});
    }
    if (!ggml_parallel_host_copy(items.data(), (int) items.size())) {
        fprintf(stderr, "test-numa-hostcopy: copy refused\n");
        return false;
    }
    for (size_t k = 0; k < lens.size(); ++k) {
        if (memcmp(dst[k].data() + GUARD, src[k].data(), lens[k]) != 0) {
            fprintf(stderr, "test-numa-hostcopy: range %zu (%zu bytes) incomplete\n", k, lens[k]);
            return false;
        }
        for (size_t i = 0; i < GUARD; ++i) {
            if (dst[k][i] != 0xAA || dst[k][GUARD + lens[k] + i] != 0xAA) {
                fprintf(stderr, "test-numa-hostcopy: range %zu: write outside the range\n", k);
                return false;
            }
        }
    }
    return true;
}

int main() {
    // The first ggml_init initializes g_state, including its NUMA fields.
    ggml_free(ggml_init({0, nullptr, false}));
    ggml_numa_init(GGML_NUMA_STRATEGY_SHARD);
    if (!ggml_numa_shard_active()) {
        printf("test-numa-hostcopy: skipped, needs two NUMA nodes\n");
        return 77;
    }

    const std::vector<size_t> lens = { 1, 3, 4097, ((size_t) 1 << 20) + 5 };

    if (omp_get_thread_limit() < 2) {
        printf("test-numa-hostcopy: skipped, needs at least two OpenMP workers\n");
        return 77;
    }

    // full teams, even and odd
    run_graph(4);
    assert(copy_ok(lens));
    run_graph(3);
    assert(copy_ok(lens));

    // one worker: a nested region is serialized when only one level may be active
    omp_set_max_active_levels(1);
    bool ok = false;
    #pragma omp parallel num_threads(2)
    {
        // Only the thread that ran run_graph() has its saved team.
        #pragma omp master
        {
            int inner = 0;
            #pragma omp parallel num_threads(2)
            {
                inner = omp_get_num_threads();
            }
            assert(inner == 1); // the case under test
            ok = copy_ok(lens);
        }
    }
    assert(ok);

    printf("test-numa-hostcopy: OK\n");
    return 0;
}
