// --numa shard runs on the nodes this process may use: each shard node is a system node with allowed CPUs, each
// worker runs on the node whose rows it computes, and memory allocated or bound for shard node k lands on system
// node ggml_numa_node_id(k). Allowed CPUs are the process's, plus under OpenMP binding those of every OpenMP place.
// Needs two or more nodes with allowed CPUs; skips otherwise. Restrict it to some nodes to test fewer (e.g.
// numactl --cpunodebind=2,3).

#undef NDEBUG
#include "ggml.h"
#include "ggml-numa.h"

#include <sched.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include <cassert>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

// system node of each CPU, from sysfs (-1: unknown)
static std::vector<int> cpu_nodes() {
    std::vector<int> node_of(CPU_SETSIZE, -1);
    for (int n = 0; n < GGML_NUMA_MAX_NODES; ++n) {
        std::ifstream f("/sys/devices/system/node/node" + std::to_string(n) + "/cpulist");
        if (!f) break;
        std::string list;
        std::getline(f, list);
        for (size_t pos = 0; pos < list.size();) {
            const size_t comma = list.find(',', pos);
            const std::string part = list.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
            int a = 0, b = 0;
            const int got = sscanf(part.c_str(), "%d-%d", &a, &b);
            if (got == 1) b = a;
            for (int c = a; got >= 1 && c <= b; ++c) {
                if (c >= 0 && c < CPU_SETSIZE) node_of[c] = n;
            }
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
    }
    return node_of;
}

// system nodes with at least one CPU this process may run on: its affinity, and the CPUs of every OpenMP place
static std::vector<int> nodes_with_allowed_cpus(const std::vector<int> & node_of) {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    assert(sched_getaffinity(0, sizeof(mask), &mask) == 0);
#ifdef _OPENMP
    for (int p = 0; p < omp_get_num_places(); ++p) {
        std::vector<int> ids(omp_get_place_num_procs(p));
        omp_get_place_proc_ids(p, ids.data());
        for (int c : ids) {
            if (c >= 0 && c < CPU_SETSIZE) CPU_SET(c, &mask);
        }
    }
#endif
    std::vector<int> nodes;
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (CPU_ISSET(c, &mask) && node_of[c] >= 0) {
            bool seen = false;
            for (int n : nodes) seen |= n == node_of[c];
            if (!seen) nodes.push_back(node_of[c]);
        }
    }
    return nodes;
}

// the CPU each worker of a graph runs on
static void record_cpu(struct ggml_tensor * dst, const struct ggml_tensor * a, int ith, int nth, void * userdata) {
    (void) dst; (void) a; (void) nth;
    ((int *) userdata)[ith] = sched_getcpu();
}

// every probed page of [p, p + size) is on system node id
static bool pages_on(const char * p, size_t size, int id) {
    std::vector<void *> pages;
    for (size_t o = 0; o < size; o += (size_t) 1 << 20) {
        pages.push_back((void *) (p + o));
    }
    std::vector<int> status(pages.size(), -1);
    if (ggml_numa_query_pages(pages.data(), pages.size(), status.data()) < 0) {
        fprintf(stderr, "test-numa-nodes: page query failed: %s\n", strerror(errno));
        return false;
    }
    for (size_t i = 0; i < status.size(); ++i) {
        if (status[i] != id) {
            fprintf(stderr, "test-numa-nodes: page %zu on node %d, expected %d\n", i, status[i], id);
            return false;
        }
    }
    return true;
}

int main() {
    // The first ggml_init initializes g_state, including its NUMA fields.
    ggml_free(ggml_init({0, nullptr, false}));
    ggml_numa_init(GGML_NUMA_STRATEGY_SHARD);
    const std::vector<int> node_of = cpu_nodes();
    const std::vector<int> allowed = nodes_with_allowed_cpus(node_of);
    if (allowed.size() < 2) {
        printf("test-numa-nodes: skipped, needs two or more NUMA nodes with allowed CPUs (found %zu)\n", allowed.size());
        return 77;
    }
    if (!ggml_numa_shard_active()) {
        fprintf(stderr, "test-numa-nodes: %zu nodes with allowed CPUs, but shard found %d\n", allowed.size(),
                ggml_numa_node_count());
        return 1;
    }

    // shard nodes: allowed nodes, in ascending order of system node id
    const int n = ggml_numa_node_count();
    printf("test-numa-nodes: %d shard nodes, system nodes", n);
    for (int k = 0; k < n; ++k) {
        const int id = ggml_numa_node_id(k);
        printf(" %d", id);
        bool found = false;
        for (int a : allowed) found |= a == id;
        assert(found && (k == 0 || ggml_numa_node_id(k - 1) < id));
    }
    printf("\n");
    assert(n <= (int) allowed.size());

    // each worker of a graph runs on the system node of the rows it computes
    const int nth = 2*n;
    std::vector<int> cpu(nth, -1);
    struct ggml_context * ctx = ggml_init({(size_t) 1 << 20, nullptr, false});
    assert(ctx);
    struct ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    struct ggml_tensor * y = ggml_map_custom1(ctx, x, record_cpu, nth, cpu.data());
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    assert(ggml_graph_compute_with_ctx(ctx, gf, nth) == GGML_STATUS_SUCCESS);
    ggml_free(ctx);
    for (int ith = 0; ith < nth; ++ith) {
        const int want = ggml_numa_node_id(ggml_numa_node_for_thread(ith, nth));
        const int got  = cpu[ith] >= 0 ? node_of[cpu[ith]] : -1;
        if (got != want) {
            fprintf(stderr, "test-numa-nodes: worker %d of %d on CPU %d (node %d), expected node %d\n",
                    ith, nth, cpu[ith], got, want);
            return 1;
        }
    }

    const size_t size = (size_t) 8 << 20;
    for (int k = 0; k < n; ++k) {
        // allocated on shard node k
        char * p = (char *) ggml_numa_alloc(size, k);
        assert(p);
        memset(p, 1, size);
        assert(pages_on(p, size, ggml_numa_node_id(k)));
        // moved to the next shard node
        assert(ggml_numa_bind(p, size, (k + 1) % n));
        assert(pages_on(p, size, ggml_numa_node_id((k + 1) % n)));
        ggml_numa_free(p, size);
    }

    printf("test-numa-nodes: OK\n");
    return 0;
}
