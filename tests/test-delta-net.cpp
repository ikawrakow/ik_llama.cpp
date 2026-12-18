// Compare the single-worker recurrence with uneven and oversubscribed teams.
#undef NDEBUG
#include "ggml.h"
#include "iqk/iqk_mul_mat.h"

#include <cassert>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

static void check_delta_net(int dim, int heads, int seqs, int tokens, int repeat_type) {
    const size_t stride = size_t(dim) * dim * heads * seqs;
    const size_t output = size_t(dim) * tokens * heads * seqs;
    const size_t vnb1 = dim * heads + 3; // permuted V with padding between tokens
    const size_t vnb3 = vnb1 * tokens;
    std::mt19937 rng(1234);
    auto input = [&](size_t size) {
        std::vector<float> data(size);
        for (auto & x : data) x = std::uniform_real_distribution<float>(-0.2f, 0.2f)(rng);
        return data;
    };
    const auto q = input(output/2), k = input(output/2), v = input(vnb3 * seqs);
    const auto g = input(output/dim), beta = input(output/dim), initial = input(stride);

    auto run = [&](int nth, bool inplace, int workers, bool split_rows) {
        std::vector<float> result(output + tokens * stride);
        float * state = result.data() + output;
        if (inplace) std::memcpy(state, initial.data(), stride * sizeof(float));
        float * saved = tokens > 1 ? state + stride : nullptr;
        auto worker = [&](int ith) {
            const bool ok = iqk_fused_delta_net(dim, heads, 2, repeat_type, tokens, seqs,
                    vnb1, dim, vnb3, q.data(), k.data(), v.data(), g.data(), beta.data(),
                    inplace ? state : initial.data(), result.data(), state, saved, stride, split_rows, ith, nth);
            assert(ok);
        };
        std::vector<std::thread> threads;
        for (int i = 1; i < workers; ++i) threads.emplace_back(worker, i);
        worker(0);
        for (auto & thread : threads) thread.join();
        return result;
    };

    const auto reference = run(1, false, 1, false);
    for (bool split_rows : { false, true }) {
        if (heads == 32 && seqs == 1) {
            // The first 12 of 24 workers own 24 whole heads by default, or
            // exactly 16 heads with the AVX-512 shard schedule.
            size_t owned = 24 * dim * dim;
#if defined(GGML_NUMA_SHARD)
            if (split_rows && ggml_cpu_has_avx512()) owned = stride/2;
#endif
            const auto partial = run(24, false, 12, split_rows);
            for (size_t pos = output; pos < partial.size(); pos += stride) {
                assert(std::memcmp(partial.data() + pos, reference.data() + pos, owned * sizeof(float)) == 0);
                for (size_t i = owned; i < stride; ++i) assert(partial[pos + i] == 0.0f);
            }
        }
        for (int nth : { 3, 7, 16, 24 }) {
            for (bool inplace : { false, true }) {
                const auto result = run(nth, inplace, nth, split_rows);
                assert(std::memcmp(reference.data(), result.data(), result.size() * sizeof(float)) == 0);
            }
        }
    }
}

int main() {
    for (int dim : { 64, 128 }) {
        check_delta_net(dim, 32, 1, 1, 0);
        check_delta_net(dim, 32, 1, 3, 1);
        check_delta_net(dim,  2, 2, 3, 0);
    }
}
