// --numa shard runs on the nodes this process may use: each shard node is a system node with allowed CPUs, and
// memory allocated or bound for shard node k lands on system node ggml_numa_node_id(k). On a system with more
// nodes, run it restricted to two of them (e.g. numactl --cpunodebind=2,3). Needs two such nodes; skips otherwise.

#undef NDEBUG
#include "ggml.h"
#include "ggml-numa.h"

#include <sched.h>

#include <cassert>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

// system nodes with at least one CPU in this process's affinity
static std::vector<int> nodes_with_allowed_cpus() {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    assert(sched_getaffinity(0, sizeof(mask), &mask) == 0);
    std::vector<int> nodes;
    for (int n = 0; n < GGML_NUMA_MAX_NODES; ++n) {
        std::ifstream f("/sys/devices/system/node/node" + std::to_string(n) + "/cpulist");
        if (!f) break;
        std::string list;
        std::getline(f, list);
        bool allowed = false;
        for (size_t pos = 0; pos < list.size() && !allowed;) {
            const size_t comma = list.find(',', pos);
            const std::string part = list.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
            int a = 0, b = 0;
            const int got = sscanf(part.c_str(), "%d-%d", &a, &b);
            if (got == 1) b = a;
            for (int c = a; got >= 1 && c <= b && !allowed; ++c) {
                allowed = c >= 0 && c < CPU_SETSIZE && CPU_ISSET(c, &mask);
            }
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
        if (allowed) nodes.push_back(n);
    }
    return nodes;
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
    if (!ggml_numa_shard_active()) {
        printf("test-numa-nodes: skipped, needs two NUMA nodes with allowed CPUs (found %d)\n", ggml_numa_node_count());
        return 77;
    }

    const std::vector<int> allowed = nodes_with_allowed_cpus();
    const int id0 = ggml_numa_node_id(0);
    const int id1 = ggml_numa_node_id(1);
    printf("test-numa-nodes: shard nodes 0 and 1 are system nodes %d and %d\n", id0, id1);
    assert(ggml_numa_node_count() == 2 && id0 < id1);
    for (int id : {id0, id1}) {
        bool found = false;
        for (int n : allowed) found |= n == id;
        assert(found);
    }

    const size_t size = (size_t) 8 << 20;
    for (int k = 0; k < 2; ++k) {
        // allocated on shard node k
        char * p = (char *) ggml_numa_alloc(size, k);
        assert(p);
        memset(p, 1, size);
        assert(pages_on(p, size, ggml_numa_node_id(k)));
        // moved to the other shard node
        assert(ggml_numa_bind(p, size, 1 - k));
        assert(pages_on(p, size, ggml_numa_node_id(1 - k)));
        ggml_numa_free(p, size);
    }

    printf("test-numa-nodes: OK\n");
    return 0;
}
