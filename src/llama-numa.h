//
// Copyright (C) 2023-2025 The llama.cpp authors
// Copyright (C) 2024-2025 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//

#pragma once

#ifdef GGML_NUMA_SHARD

#include "llama-context.h"

// Internal NUMA placement helpers. Public llama API remains in llama.h.
struct llama_hparams;

struct llama_ckpt_numa_plan {
    struct range { uintptr_t a0, a1; int node; };
    std::vector<range> ranges;
    int n_layers = 0, n_failed = 0, n_nodes = 1, n_threads = 0, steps = 0;
    uintptr_t pg = 4096;
    const char * when = "";
};

// with_v = false for K-shift, true for cache clear and state restore.
void llama_numa_resync_kv(llama_kv_cache & cache, bool with_v);
// Call before freeing the model's original contexts and buffers.
void llama_numa_free_model_copies(llama_model & model);

// Check the load/copy peak and bind plain CPU weight pages before loading or mlocking them.
// Other host backends retain their placement; the post-repack check still covers all host buffers.
bool llama_numa_prepare_weight_load(const llama_model & model);
llama_ckpt_numa_plan llama_per_step_numa_bind(llama_kv_cache::gpu_checkpoint & ckpt, const llama_model & model,
        int max_tokens, int n_threads, const char * when);
void llama_per_step_numa_report(const llama_ckpt_numa_plan & plan);
bool llama_numa_place_weights(const llama_model & model);
void llama_numa_preplace_kv(struct llama_kv_cache & cache, const llama_hparams & hparams, ggml_backend_buffer_t buf);
bool llama_numa_copy_kv_cache(struct llama_kv_cache & cache, const llama_hparams & hparams);

#endif // GGML_NUMA_SHARD
