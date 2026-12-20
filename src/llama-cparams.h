#pragma once

#include "llama-impl.h"

#include <cstdint>

struct llama_cparams {
    uint32_t n_ctx;           // context size used during inference
    uint32_t n_batch;
    uint32_t n_ubatch;
    uint32_t n_seq_max;
    uint32_t n_threads;       // number of threads to use for generation
    uint32_t n_threads_batch; // number of threads to use for batch processing

    std::vector<std::string> devices;
    std::vector<std::string> devices_draft;

    float rope_freq_base;
    float rope_freq_scale;

    uint32_t n_ctx_orig_yarn;
    // These hyperparameters are not exposed in GGUF, because all
    // existing YaRN models use the same values for them.
    float yarn_ext_factor;
    float yarn_attn_factor;
    float yarn_beta_fast;
    float yarn_beta_slow;
    float defrag_thold;

    bool embeddings;
    bool causal_attn;
    bool offload_kqv;
    bool flash_attn;
    int  mla_attn;
    int  attn_max_batch;
    bool fused_moe_up_gate;
    bool grouped_expert_routing;
    bool fused_up_gate;
    bool fused_mmad;
    bool rope_cache;
    bool graph_reuse;
    bool warmup = false;
    bool prefetch_experts;
    bool k_cache_hadamard;
    bool v_cache_hadamard;
    bool dsa_indexer_hadamard = true; // apply Walsh-Hadamard rotation to DSA indexer q/k (precision)
    bool dsa = false;                 // enable GLM DSA sparse attention (off by default; opt-in via --dsa)
    bool fused_idx_topk = false;      // enable the fused indexer topk op (set from llama_context_params, where it is on by default)
    bool swa_compress = false;
    bool force_experts_offload_device = false;
    int  dsv41_replay_keep = 256;     // DeepSeek-V4.1: run the decoder layers on the last N prompt tokens
    bool dsv4_legacy_state = false;   // write DeepSeek-V4 state in the legacy full-slice layout (no MAGIC)
    int  dsa_top_k = -1;              // DSA top-k override (<0 => use the model's configured indexer_top_k)
    bool split_mode_graph_scheduling;
    //bool split_mode_f16;
    bool scheduler_async;
    int  min_experts;
    float thresh_experts;
    size_t moe_cache_size = 0;
    enum llama_moe_cache_policy moe_cache_policy = LLAMA_MOE_CACHE_POLICY_LRU;
    float moe_cache_cpu_share = 0.0f;
    bool mtp;
    bool oom_recovery = false; // opt-in: halve n_ubatch/n_batch and retry on compute-buffer OOM (-cuda oom-recovery=1)
    int  worst_graph_tokens;
    int  dflash_query_capacity = 0; // internal DFlash query capacity override

    enum ggml_type reduce_type;
    enum ggml_type graph_attn_precision;
    enum ggml_type idx_type_k = GGML_TYPE_F16;
    enum llama_pooling_type pooling_type;
    enum llama_mtp_op_type mtp_op_type;

    ggml_backend_sched_eval_callback cb_eval;
    void * cb_eval_user_data;
    void * cuda_params;
};
