#pragma once

// Generic graph helpers for looped / replayed-depth transformers.
// The caller owns the loop schedule and adapter tensors.  LingLoop uses the full
// bank API; Inkling2 shares the row/norm/append/reader primitives but composes
// its bank differently.

#include "ggml.h"

#include <cmath>
#include <utility>
#include <vector>

namespace llama_loop {

// Rows are [n_embd, 1, n_tokens].
struct bank {
    std::vector<ggml_tensor *> rows;
    ggml_tensor * keys   = nullptr; // RMS-normalized reader keys
    ggml_tensor * values = nullptr; // raw states read back by the reader
};

inline ggml_tensor * norm(ggml_context * ctx, ggml_tensor * value) {
    return ggml_rms_norm(ctx, value, 1e-6f);
}

// Normalize one saved row.
inline ggml_tensor * norm_row(ggml_context * ctx, ggml_tensor * value) {
    return norm(ctx, ggml_reshape_3d(ctx, value, value->ne[0], 1, value->ne[1]));
}

inline ggml_tensor * append(ggml_context * ctx, ggml_tensor * keys, ggml_tensor * row) {
    return keys ? ggml_concat(ctx, keys, row, 1) : row;
}

inline ggml_tensor * scores(ggml_context * ctx, ggml_tensor * keys, ggml_tensor * query) {
    return ggml_mul_mat(ctx, query, keys);
}

// Weight values by the precomputed scores.
inline ggml_tensor * mix_values(ggml_context * ctx, ggml_tensor * values, ggml_tensor * scores) {
    return ggml_inkling2_mix(ctx, values, scores, 1.0f / std::sqrt(float(values->ne[0])));
}

inline void push(ggml_context * ctx, bank & b, ggml_tensor * value) {
    b.rows.push_back(ggml_reshape_3d(ctx, value, value->ne[0], 1, value->ne[1]));
}

// Build the bank once per pass.  A concat tree avoids O(n^2) copies; one RMS norm
// covers every row (the norm runs along ne[0]).
inline void finalize(ggml_context * ctx, bank & b) {
    if (b.rows.empty()) {
        b.keys = b.values = nullptr;
        return;
    }
    std::vector<ggml_tensor *> level = std::move(b.rows);
    while (level.size() > 1) {
        std::vector<ggml_tensor *> next;
        next.reserve((level.size() + 1) / 2);
        for (size_t i = 0; i < level.size(); i += 2) {
            next.push_back(i + 1 < level.size() ? append(ctx, level[i], level[i + 1]) : level[i]);
        }
        level = std::move(next);
    }
    b.values = level.front();
    b.keys   = norm(ctx, b.values);
    b.rows.clear();
}

// query: [n_embd, n_sites] -> [n_embd, n_sites, n_tokens].
inline ggml_tensor * mix(ggml_context * ctx, const bank & b, ggml_tensor * query) {
    GGML_ASSERT(query && b.keys && b.values);
    ggml_tensor * s = scores(ctx, b.keys, query);
    ggml_mul_mat_set_prec(s, GGML_PREC_F32);
    return mix_values(ctx, b.values, s);
}

inline ggml_tensor * row(ggml_context * ctx, ggml_tensor * mixed, int index) {
    ggml_tensor * view = ggml_view_2d(ctx, mixed, mixed->ne[0], mixed->ne[2], mixed->nb[2], index * mixed->nb[1]);
    return ggml_is_contiguous(view) ? view : ggml_cont(ctx, view);
}

// h' = h - tanh(W_f h) * h + tanh(W_g h) * m, both inputs RMS-normalized.
inline ggml_tensor * control(ggml_context * ctx, ggml_tensor * dest, ggml_tensor * message,
        ggml_tensor * down, ggml_tensor * forget, ggml_tensor * gain) {
    GGML_ASSERT(dest && message && down && forget && gain);
    // rms_norm runs along ne[0], so [n_embd, 2, n_tokens] normalizes both inputs
    // independently in one op; the reshape to [2*n_embd, n_tokens] is zero-copy.
    ggml_tensor * dm = ggml_concat(ctx,
            ggml_reshape_3d(ctx, dest,    dest->ne[0],    1, dest->ne[1]),
            ggml_reshape_3d(ctx, message, message->ne[0], 1, message->ne[1]), 1);
    dm = ggml_reshape_2d(ctx, ggml_rms_norm(ctx, dm, 1e-6f), 2 * dest->ne[0], dest->ne[1]);

    ggml_tensor * h = ggml_mul_mat(ctx, down, dm);
    ggml_mul_mat_set_prec(h, GGML_PREC_F32);
    ggml_tensor * f = ggml_mul_mat(ctx, forget, h);
    ggml_tensor * g = ggml_mul_mat(ctx, gain, h);
    ggml_mul_mat_set_prec(f, GGML_PREC_F32);
    ggml_mul_mat_set_prec(g, GGML_PREC_F32);

    ggml_tensor * keep = ggml_scale_bias(ctx, ggml_tanh(ctx, f), -1.0f, 1.0f);
    return ggml_add(ctx, ggml_mul(ctx, keep, dest), ggml_mul(ctx, ggml_tanh(ctx, g), message));
}

} // namespace llama_loop
