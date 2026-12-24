// --numa shard: a write outside the graph (here an SWA compaction-style row move) changes node 0's copy
// of a KV tensor only. ggml_numa_tensor_resync_range must bring exactly that range to the other nodes.
// Needs two or more NUMA nodes; skips otherwise.

#undef NDEBUG
#include "ggml.h"
#include "ggml-numa.h"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <vector>

static constexpr int N_EMBD = 64;
static constexpr int N_ROWS = 32;

int main() {
    // The first ggml_init initializes g_state, including its NUMA fields.
    ggml_free(ggml_init({0, nullptr, false}));
    ggml_numa_init(GGML_NUMA_STRATEGY_SHARD);
    if (!ggml_numa_shard_active()) {
        printf("test-numa-resync: skipped, needs two or more NUMA nodes\n");
        return 77;
    }

    ggml_context * ctx = ggml_init({(size_t) 1 << 20, nullptr, false});
    assert(ctx);
    ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N_EMBD, N_ROWS);
    float * d0 = (float *) t->data;
    for (int i = 0; i < N_EMBD*N_ROWS; ++i) {
        d0[i] = (float) i;
    }
    // the other nodes' copies, in sync
    const int n = ggml_numa_node_count();
    std::vector<std::vector<float>> other(n - 1, std::vector<float>(d0, d0 + N_EMBD*N_ROWS));
    void * node_data[GGML_NUMA_MAX_NODES] = { t->data };
    for (int k = 1; k < n; ++k) {
        node_data[k] = other[k - 1].data();
    }
    ggml_numa_tensor_set_copies(t, node_data);

    const size_t row = t->nb[1];
    // rows [r0, r1) are the same in node 0's copy and every other copy
    auto same_rows = [&](int r0, int r1) {
        for (const auto & d : other) {
            if (memcmp((const char *) d0 + r0*row, (const char *) d.data() + r0*row, (size_t) (r1 - r0)*row) != 0) {
                return false;
            }
        }
        return true;
    };
    auto first_untouched = [&] {
        for (const auto & d : other) {
            if (d[0] != 0.0f) return false;
        }
        return true;
    };

    // compaction: move the retained window (rows 20..27) down behind 4 sink rows, node 0 only
    const int sink = 4, src = 20, W = 8;
    memmove((char *) d0 + sink*row, (const char *) d0 + src*row, W*row);
    assert(!same_rows(sink, sink + W));
    // a write outside the range must stay out of the other copies
    d0[0] = -1.0f;

    ggml_numa_tensor_resync_range(t, sink*row, W*row);
    assert(same_rows(sink, sink + W));
    assert(same_rows(1, N_ROWS));
    assert(first_untouched());

    // empty range: no-op
    ggml_numa_tensor_resync_range(t, 0, 0);
    assert(first_untouched());

    // the whole-tensor resync covers the rest
    ggml_numa_tensor_resync(t);
    assert(same_rows(0, N_ROWS));

    ggml_numa_tensor_clear_copies(t);
    ggml_free(ctx);
    printf("test-numa-resync: OK\n");
    return 0;
}
