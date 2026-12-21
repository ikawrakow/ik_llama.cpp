// Checks how the quantizers that keep the signs in separate bits and have no zero level
// (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ3_KT) write exact zeros of the source.
//
// Such a weight always comes back with a non-zero magnitude, on the side its sign bit picks.
// If every zero gets the same sign, a source with many exact zeros (an FP4 checkpoint holds
// about 12 %) gets the same offset on every row. Two cases:
//
//   - zeros all +0 (a source that does not keep the sign of its zeros): the zeros of every
//     row come back balanced between the two signs
//   - zeros half -0: every -0 comes back negative (IQ2_S, IQ3_S, IQ3_KT; the other three
//     may flip one weight of a group of 8 to meet their sign parity, so only the balance
//     is checked for them)

#include "ggml.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

constexpr int64_t kRows = 16;
constexpr int64_t kPerRow = 1024;

static void make_source(std::vector<float> & x, bool neg_zeros) {
    std::mt19937 rng(1234);
    std::normal_distribution<float> normal(0.0f, 0.02f);
    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
    x.resize(kRows*kPerRow);
    for (auto & v : x) {
        const float r = uniform(rng);
        const float w = normal(rng);
        if (r < 0.06f) {
            v = neg_zeros ? -0.0f : 0.0f;
        } else if (r < 0.12f) {
            v = 0.0f;
        } else {
            v = w;
        }
    }
}

static bool quantize_and_back(ggml_type type, const std::vector<float> & x, std::vector<float> & y) {
    const ggml_type_traits_t tr = ggml_internal_get_type_traits(type);
    const size_t row_size = ggml_row_size(type, kPerRow);
    std::vector<uint8_t> q(kRows*row_size);
    std::vector<float> imatrix(kPerRow, 1.0f);
    const size_t written = ggml_quantize_chunk(type, x.data(), q.data(), 0, kRows, kPerRow, imatrix.data(), nullptr);
    if (written != q.size()) {
        printf("%s: ggml_quantize_chunk wrote %zu bytes, expected %zu\n", tr.type_name, written, q.size());
        return false;
    }
    y.resize(x.size());
    for (int64_t row = 0; row < kRows; ++row) {
        tr.to_float(q.data() + row*row_size, y.data() + row*kPerRow, kPerRow);
    }
    return true;
}

static bool test_type(ggml_type type, bool parity) {
    const char * name = ggml_type_name(type);
    std::vector<float> x, y;

    // zeros all +0: balanced in every row (within one for the types without the parity flip)
    make_source(x, false);
    if (!quantize_and_back(type, x, y)) {
        return false;
    }
    int64_t pos = 0, neg = 0;
    for (int64_t row = 0; row < kRows; ++row) {
        int64_t row_pos = 0, row_neg = 0, row_zero = 0;
        for (int64_t j = 0; j < kPerRow; ++j) {
            const int64_t i = row*kPerRow + j;
            if (x[i] != 0.0f) {
                continue;
            }
            row_pos  += y[i] > 0.0f;
            row_neg  += y[i] < 0.0f;
            row_zero += y[i] == 0.0f;
        }
        // IQ3_KT has a few zero values in its codebook: a zero that comes back 0 has no sign
        if (!parity && std::abs(row_pos - row_neg) > 1 + row_zero) {
            printf("%s: row %d: zeros come back %d positive, %d negative\n", name, (int) row, (int) row_pos, (int) row_neg);
            return false;
        }
        pos += row_pos;
        neg += row_neg;
    }
    const double lean = double(pos - neg)/double(pos + neg);
    if (pos + neg == 0 || std::fabs(lean) > 0.1) {
        printf("%s: +0 zeros come back %d positive, %d negative\n", name, (int) pos, (int) neg);
        return false;
    }

    // zeros half -0: every -0 stays negative (without the parity flip), the zeros stay balanced
    make_source(x, true);
    if (!quantize_and_back(type, x, y)) {
        return false;
    }
    pos = neg = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        if (x[i] != 0.0f) {
            continue;
        }
        if (!parity && std::signbit(x[i]) && y[i] > 0.0f) {
            printf("%s: a -0 at %d comes back positive\n", name, (int) i);
            return false;
        }
        pos += y[i] > 0.0f;
        neg += y[i] < 0.0f;
    }
    const double lean_signed = double(pos - neg)/double(pos + neg);
    if (pos + neg == 0 || std::fabs(lean_signed) > 0.1) {
        printf("%s: +0/-0 zeros come back %d positive, %d negative\n", name, (int) pos, (int) neg);
        return false;
    }

    printf("%s: OK (+0 source: lean %.3f; +0/-0 source: lean %.3f)\n", name, lean, lean_signed);
    return true;
}

int main() {
    struct ggml_init_params params = {
        /* .mem_size   = */ 1*1024,
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    struct ggml_context * ctx = ggml_init(params);

    const struct { ggml_type type; bool parity; } cases[] = {
        { GGML_TYPE_IQ2_XXS, true  },
        { GGML_TYPE_IQ2_XS,  true  },
        { GGML_TYPE_IQ2_S,   false },
        { GGML_TYPE_IQ3_XXS, true  },
        { GGML_TYPE_IQ3_S,   false },
        { GGML_TYPE_IQ3_KT,  false },
    };

    int n_failed = 0;
    for (const auto & c : cases) {
        if (!test_type(c.type, c.parity)) {
            ++n_failed;
        }
    }

    ggml_quantize_free();
    ggml_free(ctx);

    if (n_failed > 0) {
        printf("%d of %d types failed\n", n_failed, (int) (sizeof(cases)/sizeof(cases[0])));
        return 1;
    }
    printf("all %d types OK\n", (int) (sizeof(cases)/sizeof(cases[0])));
    return 0;
}
