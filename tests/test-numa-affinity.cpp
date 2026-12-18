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

struct placement {
    cpu_set_t allowed;
    int cpus[4]; // two per node for shard
    bool shard;
    bool explicit_pins;
};

static void check_worker(ggml_tensor *, const ggml_tensor *, int ith, int nth, void * data) {
    const auto & policy = *static_cast<const placement *>(data);
    const cpu_set_t actual = affinity();
    if (!policy.shard) {
        assert(CPU_EQUAL(&actual, &policy.allowed));
        return;
    }
    const int first_count = (nth + 1)/2;
    const bool second = ith >= first_count;
    const int rank = second ? ith - first_count : ith;
    const int size = second ? nth - first_count : first_count;
    const int * cpus = policy.cpus + (second ? 2 : 0);
    if (policy.explicit_pins) {
        assert(CPU_COUNT(&actual) == 1 && CPU_ISSET(policy.cpus[3 - ith], &actual));
    } else if (size <= 2) {
        assert(CPU_COUNT(&actual) == 1 && CPU_ISSET(cpus[rank], &actual));
    } else {
        // Oversubscribed group: do not stack workers on a single CPU.
        assert(CPU_COUNT(&actual) == 2 && CPU_ISSET(cpus[0], &actual) && CPU_ISSET(cpus[1], &actual));
    }
}

static bool pick_pair(const cpu_set_t & original, int node, int * cpus) {
    int count = 0;
    for (int cpu = 0; cpu < 512; ++cpu) {
        if (!CPU_ISSET(cpu, &original)) continue;
        char path[128];
        snprintf(path, sizeof(path), "/sys/devices/system/node/node%d/cpu%d", node, cpu);
        if (access(path, F_OK) != 0) continue;
        cpus[count++] = cpu;
        if (count == 2) return true;
    }
    return false;
}

int main(int argc, char ** argv) {
    assert(argc == 2);
    ggml_context * ctx = ggml_init({4u << 20, nullptr, false});
    assert(ctx);
    const cpu_set_t original = affinity();

    placement policy = {};
    policy.shard = strcmp(argv[1], "shard") == 0;
    if (policy.shard) {
        if (access("/sys/devices/system/node/node2", F_OK) == 0 ||
                !pick_pair(original, 0, policy.cpus) || !pick_pair(original, 1, policy.cpus + 2)) {
            ggml_free(ctx);
            return 77;
        }
    } else {
        // Make distribute skip inaccessible nodes, including node 0.
        int node = 7;
        while (node >= 0 && !pick_pair(original, node, policy.cpus)) --node;
        if (node < 0) {
            ggml_free(ctx);
            return 77;
        }
    }
    cpu_set_t caller;
    CPU_ZERO(&caller);
    CPU_SET(policy.cpus[0], &caller);
    for (int i = 0; i < (policy.shard ? 4 : 2); ++i) CPU_SET(policy.cpus[i], &policy.allowed);
    assert(sched_setaffinity(0, sizeof(policy.allowed), &policy.allowed) == 0);
    const auto mode = policy.shard ? GGML_NUMA_STRATEGY_SHARD :
                      strcmp(argv[1], "isolate") == 0 ? GGML_NUMA_STRATEGY_ISOLATE :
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
    ggml_build_forward_expand(graph, ggml_map_custom1(ctx, a, check_worker, GGML_N_TASKS_MAX, &policy));
    for (int nt = 1; nt <= (policy.shard ? 5 : 2); ++nt) {
        assert(ggml_graph_compute_with_ctx(ctx, graph, nt) == GGML_STATUS_SUCCESS);
        const cpu_set_t after = affinity();
        assert(CPU_EQUAL(&after, &caller));
    }
    if (policy.shard) {
        policy.explicit_pins = true;
        const int32_t pins[] = {policy.cpus[3], policy.cpus[2], policy.cpus[1], policy.cpus[0]};
        auto plan = ggml_graph_plan(graph, 4);
        assert(plan.work_size == 0);
        plan.cpu_affinity = pins;
        plan.n_cpu_affinity = 4;
        assert(ggml_graph_compute(graph, &plan) == GGML_STATUS_SUCCESS);
        const cpu_set_t after = affinity();
        assert(CPU_EQUAL(&after, &caller));
    }
    ggml_free(ctx);
    return 0;
}
