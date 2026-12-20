// Run each strategy in a separate process: ggml_numa_init is process-wide.
#undef NDEBUG
#include "ggml.h"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <sched.h>
#include <unistd.h>

static cpu_set_t affinity() {
    cpu_set_t mask;
    assert(sched_getaffinity(0, sizeof(mask), &mask) == 0);
    return mask;
}

static void check_worker(ggml_tensor *, const ggml_tensor *, int ith, int nth, void * data) {
    const auto * expected = static_cast<const cpu_set_t *>(data);
    const cpu_set_t actual = affinity();
    assert(CPU_EQUAL(&actual, expected));
    GGML_UNUSED(ith);
    GGML_UNUSED(nth);
}

int main(int argc, char ** argv) {
    assert(argc == 2);
    ggml_context * ctx = ggml_init({4u << 20, nullptr, false});
    assert(ctx);
    const cpu_set_t original = affinity();

    // Restrict the launch mask to two CPUs on just one node. Distribute must
    // skip the other nodes, even when the only allowed node is not node 0.
    cpu_set_t allowed, caller;
    CPU_ZERO(&allowed);
    CPU_ZERO(&caller);
    for (int node = 7; node >= 0 && CPU_COUNT(&allowed) < 2; --node) {
        CPU_ZERO(&allowed);
        CPU_ZERO(&caller);
        for (int cpu = 0; cpu < 512 && CPU_COUNT(&allowed) < 2; ++cpu) {
            if (!CPU_ISSET(cpu, &original)) continue;
            char path[128];
            snprintf(path, sizeof(path), "/sys/devices/system/node/node%d/cpu%d", node, cpu);
            if (access(path, F_OK) != 0) continue;
            if (!CPU_COUNT(&allowed)) CPU_SET(cpu, &caller);
            CPU_SET(cpu, &allowed);
        }
    }
    if (CPU_COUNT(&allowed) < 2) {
        ggml_free(ctx);
        return 77;
    }
    assert(sched_setaffinity(0, sizeof(allowed), &allowed) == 0);
    const auto mode = strcmp(argv[1], "isolate") == 0 ? GGML_NUMA_STRATEGY_ISOLATE :
                      strcmp(argv[1], "numactl") == 0 ? GGML_NUMA_STRATEGY_NUMACTL :
                                                       GGML_NUMA_STRATEGY_DISTRIBUTE;
    ggml_numa_init(mode);
    if (!ggml_is_numa()) {
        ggml_free(ctx);
        return 77;
    }

    // The graph caller may have a narrower mask than the initializing thread.
    assert(sched_setaffinity(0, sizeof(caller), &caller) == 0);
    auto * graph = ggml_new_graph(ctx);
    auto * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    ggml_build_forward_expand(graph, ggml_map_custom1(ctx, a, check_worker, GGML_N_TASKS_MAX, &allowed));
    for (int nt = 1; nt <= 2; ++nt) {
        assert(ggml_graph_compute_with_ctx(ctx, graph, nt) == GGML_STATUS_SUCCESS);
        const cpu_set_t after = affinity();
        assert(CPU_EQUAL(&after, &caller));
    }
    ggml_free(ctx);
    return 0;
}
