// Exercise placement without requiring a NUMA machine or Linux sysfs.
#undef NDEBUG
#include "ggml-numa-impl.h"

#include <cassert>
#include <vector>

static void check(std::vector<ggml_numa_cpu> cpus, const std::vector<int> & expected) {
    assert(cpus.size() == expected.size());
    ggml_numa_order_cpus(cpus.data(), (int) cpus.size());
    for (size_t i = 0; i < cpus.size(); ++i) {
        assert(cpus[i].id == expected[i]);
    }
}

int main() {
    // With five workers, only node 0 exceeds its two allowed CPUs.
    for (int nth = 1; nth <= 6; ++nth) {
        const int split = (nth + 1) / 2;
        for (int ith = 0; ith < nth; ++ith) {
            const int node = ith >= split;
            const int size = node ? nth - split : split;
            const int expected = size > 2 ? -1 : (node ? ith - split : ith);
            assert(ggml_numa_shard_cpu_index(node, 2, ith, nth, 2) == expected);
        }
    }

    // Dual 28-core sockets, SMT siblings in the upper half of the CPU list.
    for (int node = 0; node < 2; ++node) {
        std::vector<ggml_numa_cpu> cpus;
        std::vector<int> expected;
        for (int smt = 0; smt < 2; ++smt) {
            for (int i = 0; i < 28; ++i) {
                const int core = node*28 + i;
                cpus.push_back({core + 56*smt, core, node, 0, 0});
                expected.push_back(core + 56*smt);
            }
        }
        check(cpus, expected);
    }

    // Eight L3 groups per socket, three permitted cores per group (#3171).
    std::vector<ggml_numa_cpu> allowed;
    std::vector<int> spread;
    for (int group = 0; group < 8; ++group) {
        for (int i = 0; i < 3; ++i) {
            const int cpu = 8*group + i;
            allowed.push_back({cpu, cpu, group, 0, 0});
        }
    }
    for (int i = 0; i < 3; ++i) {
        for (int group = 0; group < 8; ++group) spread.push_back(8*group + i);
    }
    check(allowed, spread);

    // Adjacent siblings, two L3 groups. Core 4's first CPU is outside the mask.
    check({{0, 0, 0, 0, 0}, {1, 0, 0, 0, 0}, {2, 2, 0, 0, 0},
           {5, 4, 4, 0, 0}, {6, 6, 4, 0, 0}, {7, 6, 4, 0, 0}},
          {0, 5, 2, 6, 1, 7});

    // Asymmetric groups and an SMT-only subset of one core.
    check({{1, 0, 0, 0, 0}, {3, 2, 0, 0, 0}, {9, 8, 8, 0, 0}},
          {1, 9, 3});
}
