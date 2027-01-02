#pragma once

#include "llama-impl.h"
#include "llama-hparams.h"

#include <cstdint>
#include <cstdlib>
#include <functional>
#include <tuple>
#include <vector>

struct llama_model;
struct llama_context;
struct llama_cparams;
struct llama_batch;
struct llama_kv_cache;

struct ggml_cgraph;
struct ggml_tensor;

namespace llm_moe_cache_detail {
inline bool mark_share_lookup_boundary(ggml_tensor * lookup) {
    if (!lookup || lookup->op != GGML_OP_GET_ROWS) return false;
    lookup->op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t) - 1] = 0xff;
    return true;
}

// Marks a (non-null) graph op as the start of a new scheduler split.
inline void mark_share_split_start(ggml_tensor * t) {
    t->op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t) - 1] = 0xff;
}

// Independent GPU work (the shared expert) that a model builder hands to llm_build_moe_ffn. The overlap
// path expands it right after the cached GPU experts and clears it; every other path ignores it and the
// builder expands it as before. Graph building is single threaded per context.
inline ggml_tensor *& overlap_extra() {
    static thread_local ggml_tensor * t = nullptr;
    return t;
}

struct overlap_extra_scope {
    explicit overlap_extra_scope(ggml_tensor * t) { overlap_extra() = t; }
    ~overlap_extra_scope() { overlap_extra() = nullptr; }
    overlap_extra_scope(const overlap_extra_scope &) = delete;
    overlap_extra_scope & operator=(const overlap_extra_scope &) = delete;
};

inline bool share_ops_eligible(ggml_backend_t gpu_backend, ggml_backend_t cpu_backend,
        const std::vector<ggml_tensor *> & host_ops, const std::vector<ggml_tensor *> & cached_ops) {
    if (!gpu_backend || !cpu_backend) return false;
    for (const ggml_tensor * op : host_ops) {
        if (!op || !ggml_backend_supports_op(cpu_backend, op) || ggml_backend_offload_op(gpu_backend, op)) return false;
    }
    for (const ggml_tensor * op : cached_ops) {
        if (!op || !ggml_backend_supports_op(gpu_backend, op)) return false;
    }
    return !host_ops.empty() && !cached_ops.empty();
}
}

using llm_build_cb = std::function<void(struct ggml_tensor * cur, const char * name, int nl)>;

enum llm_ffn_op_type {
    LLM_FFN_SILU,
    LLM_FFN_SITU,
    LLM_FFN_GELU,
    LLM_FFN_RELU,
    LLM_FFN_RELU_SQR,
    LLM_FFN_SWIGLU,
    LLM_FFN_SWIGLU_OAI,
};

enum llm_ffn_gate_type {
    LLM_FFN_SEQ,
    LLM_FFN_PAR, // ffn_gate is parallel to ffn_up
};

enum llm_norm_type {
    LLM_NORM,
    LLM_NORM_RMS,
};

// query rows per MiniMax-M3 indexer-score chunk, bounds the F32 score of a prefill ubatch as in glm5next
constexpr int32_t MINIMAXM3_MSA_SCORE_CHUNK = 256;

struct post_norm_data {
    std::vector<ggml_tensor *> next_input;
    ggml_tensor * norm;
    float         f_rms_eps;
};

// MLA pp layout: cache rows are [n_extra (RoPE) | kv_lora_rank (latent)],
// and q uses the same channel order.
struct mla_pp_params {
    ggml_cgraph * gf = nullptr;
    int il = -1;
    ggml_tensor * q = nullptr;
    ggml_tensor * cache = nullptr;
    ggml_tensor * wkv_b = nullptr;
    ggml_tensor * mask = nullptr;
    ggml_tensor * dsa_last_full_sorted = nullptr;
    int64_t n_head = 0;
    int64_t n_embd_head_k = 0;
    int64_t n_embd_head_v = 0;
    int64_t n_extra = 0;
    int64_t kv_lora_rank = 0;
    float kq_scale = 0.0f;
    bool force_flash_f32 = false;
};

struct llm_build_context {
    const llama_model    & model;
          llama_context  & lctx;
    const llama_hparams  & hparams;
    const llama_cparams  & cparams;
    const llama_batch    & batch;
    const llama_kv_cache & kv_self;

    const int64_t n_embd;
    const int64_t n_layer;
    const int64_t n_rot;
    const int64_t n_ctx;       // user-specified context size (can be different from n_ctx_train)
    const int64_t n_head;
    const int64_t n_head_kv;
    const int64_t n_embd_head_k;
    const int64_t n_embd_k_gqa;
    const int64_t n_embd_head_v;
    const int64_t n_embd_v_gqa;
    const int64_t n_expert;
    const int64_t n_expert_used;

    const float freq_base;
    const float freq_scale;
    const float ext_factor;
    const float attn_factor;
    const float beta_fast;
    const float beta_slow;
    const float norm_eps;
    const float norm_rms_eps;

    const int32_t n_tokens;
    int32_t n_tokens_seg;   // token count of the segment being built (n_tokens unless replaying)
    const int32_t n_kv;     // size of KV cache to consider (n_kv <= kv_self.size)
    const int32_t n_outputs;
    const int32_t n_outputs_enc;
    const int32_t kv_head;  // index of where we store new KV data in the cache
    const int32_t swa_head; // same, for --swa-compress layers; equals kv_head otherwise
    const int32_t n_ctx_orig;

    const bool flash_attn;
    const int  mla_attn;
    const int  attn_max_batch;
    const bool fused_moe_up_gate;
    const bool grouped_expert_routing;
    const bool fused_up_gate;
    const bool fused_mmad;
    const bool rope_cache;
    const bool k_cache_hadamard;
    const bool split_mode_graph_scheduling;
    const int  min_experts;
    const float thresh_experts;

    const enum llama_pooling_type pooling_type;
    const enum llama_rope_type    rope_type;
    const bool clear_lctx_inputs;
    const bool worst_case;  // the graph only sizes buffers, so it must be at least as large as any real batch's

    const llm_build_cb & cb;

    std::vector<uint8_t> & buf_compute_meta;

    struct ggml_context * ctx0 = nullptr;

    // GLM-5.2 IndexShare: the most-recent "full" indexer layer's top-k selection (argsort indices).
    // "shared" layers reuse this instead of computing their own. Reset to nullptr at each graph build.
    struct ggml_tensor * dsa_last_full_sorted = nullptr;
    struct ggml_tensor * last_sparse_mask_fa  = nullptr;
    struct ggml_tensor * last_sparse_mask     = nullptr;
    struct ggml_tensor * dsa_tg_fast_mask     = nullptr;

    // TODO: consider making the entire interface noexcept
    llm_build_context(
        llama_context  & lctx,
    const llama_batch  & batch,
    const llm_build_cb & cb,
    bool   worst_case,
    bool   warmup,
    int    n_outputs = 0,
    bool   clear_lctx_inputs = true,
    std::vector<uint8_t> * buf_compute_meta_override = nullptr);

    void init();

    void free();

    bool supports_op(const ggml_tensor * op) const;

    ggml_cgraph * build_k_shift();

    ggml_cgraph * build_s_copy();

    ggml_cgraph * build_defrag(const std::vector<uint32_t> & ids);

    struct ggml_tensor * build_inp_embd_mtp(struct ggml_tensor * mtp_tok_embd);

    struct ggml_tensor * build_inp_mtp_states(int64_t n_hidden);

    struct ggml_tensor * build_mtp_input(
            const struct llama_layer & mtp_layer,
            struct ggml_tensor * hidden_state,
            struct ggml_tensor * token_embd,
            int il,
            const char * output_name = "mtp_eh_proj");

    ggml_tensor * build_inp_pos();

    ggml_tensor * build_input_scale(int n_tokens);

    ggml_tensor * build_rope_factors(int il);

    ggml_tensor * build_inp_out_ids();

    ggml_tensor * build_inp_KQ_mask(bool causal = true);

    ggml_tensor * build_inp_KQ_mask_swa(bool causal = true);

    ggml_tensor * build_inp_KQ_mask_swa_win(int64_t n_kv_win, bool causal = true);

    ggml_tensor * build_swa_mask_for_graph(uint32_t window, bool compacted, bool * windowed = nullptr,
            const llama_kv_cache * kv = nullptr);

    ggml_tensor * build_inp_mean();

    ggml_tensor * build_inp_cls();

    ggml_tensor * build_inp_s_copy();

    ggml_tensor * build_inp_s_mask();

    ggml_tensor * build_inp_s_seq();

    ggml_cgraph * append_pooling(struct ggml_cgraph * gf);

    ggml_tensor * llm_build_pos_bucket(bool causal);

    ggml_tensor * llm_build_pos_bias(struct ggml_tensor * pos_bucket, struct ggml_tensor * attn_rel_b);

    ggml_tensor * llm_build_inp_embd_enc();

    ggml_tensor * llm_build_inp_KQ_mask_cross();

    std::tuple<ggml_tensor*, ggml_tensor*, ggml_tensor*> llm_build_mul_mat_qkv(ggml_cgraph * gf, ggml_tensor * cur,
            ggml_tensor * wq, ggml_tensor * bq,
            ggml_tensor * wk, ggml_tensor * bk,
            ggml_tensor * wv, ggml_tensor * bv,
            float attention_scale, int il, bool add_graph_split = false, ggml_tensor * v_cur = nullptr) const;

    std::tuple<ggml_tensor*, ggml_tensor*, ggml_tensor*> llm_build_mul_mat_qkv(ggml_cgraph * gf, ggml_tensor * cur,
            ggml_tensor * wqkv, ggml_tensor * bqkv,
            ggml_tensor * wqk, ggml_tensor * bqk,
            ggml_tensor * wq, ggml_tensor * bq,
            ggml_tensor * wk, ggml_tensor * bk,
            ggml_tensor * wv, ggml_tensor * bv,
            ggml_tensor * q_norm, ggml_tensor * k_norm, float attention_scale, int il, bool add_graph_split = false,
            ggml_tensor * v_cur = nullptr) const;

    std::tuple<ggml_tensor*, ggml_tensor*, ggml_tensor*, ggml_tensor*> llm_build_mul_mat_qkv_gated(ggml_cgraph * gf, ggml_tensor * cur,
            ggml_tensor * wq, ggml_tensor * wk, ggml_tensor * wv, ggml_tensor * q_norm, ggml_tensor * k_norm, int il) const;

    ggml_cgraph * build_llama();

    ggml_cgraph * build_muse_glimmer();

    ggml_cgraph * build_ricursive();

    ggml_cgraph * build_mistral3();
    ggml_cgraph * build_nemochonk();

    ggml_cgraph * build_deci();

    ggml_cgraph * build_baichuan();

    ggml_cgraph * build_xverse();

    ggml_cgraph * build_falcon();

    ggml_cgraph * build_grok();

    ggml_cgraph * build_dbrx();

    ggml_cgraph * build_starcoder();

    ggml_cgraph * build_refact();

    ggml_cgraph * build_bert();

    ggml_cgraph * build_inkling2_loop();

    ggml_cgraph * build_dory();

    ggml_cgraph * build_bloom();

    ggml_cgraph * build_mpt();

    ggml_cgraph * build_stablelm();

    ggml_cgraph * build_qwen();

    ggml_cgraph * build_qwen2();

    ggml_cgraph * build_qwen2vl();

    ggml_cgraph * build_qwen2moe();

    ggml_cgraph * build_qwen3();

    ggml_cgraph * build_qwen3vl();

    ggml_cgraph * build_qwen3moe();

    ggml_cgraph * build_mellum();
    ggml_cgraph * build_maple();

    ggml_cgraph * build_qwen3vlmoe();

    ggml_cgraph * build_qwen3next();
    ggml_cgraph * build_qwen4exp();

    ggml_tensor * build_conv_window(ggml_cgraph * gf, ggml_tensor * past, ggml_tensor * x, int il, int channel_offset);
    ggml_tensor * build_lfm_shortconv(ggml_cgraph * gf, ggml_tensor * input, ggml_tensor * state_seq,
            uint32_t state_seq_id, bool reset_state, int il);

    ggml_cgraph * build_lfm2();
    ggml_cgraph * build_lfm3();

    ggml_cgraph * build_qwen35moe();

    ggml_cgraph * build_qwen35();

    ggml_cgraph * build_phi2();

    ggml_cgraph * build_phi3();

    ggml_cgraph * build_plamo();

    ggml_cgraph * build_gpt2();

    ggml_cgraph * build_codeshell();

    ggml_cgraph * build_orion();

    ggml_cgraph * build_internlm2();

    ggml_cgraph * build_minicpm();
    ggml_cgraph * build_minicpm5_moe();

    ggml_cgraph * build_gemma();

    ggml_cgraph * build_gemma2();

    ggml_cgraph * build_gemma3();

    ggml_cgraph * build_gemma4();

    ggml_cgraph * build_gemma4_mtp();

    ggml_cgraph * build_dflash();

    ggml_cgraph * build_dflash_dsv4();

    ggml_cgraph * build_dflash_kv_cache();

    ggml_cgraph * build_starcoder2();

    ggml_cgraph * build_mamba();

    ggml_cgraph * build_nemotron_h();

    ggml_tensor * build_nemotron_mamba2(ggml_cgraph * gf, ggml_tensor * cur, ggml_tensor * ssm_ids, int il);

    ggml_cgraph * build_command_r();

    ggml_cgraph * build_olmo();

    ggml_cgraph * build_openelm();

    ggml_cgraph * build_gptneox();

    ggml_cgraph * build_arctic();

    ggml_cgraph * build_deepseek2();
    ggml_cgraph * build_glm_loop();
    ggml_tensor * build_glm_loop_layer_attention(
            ggml_cgraph * gf, int il, ggml_tensor * inpL,
            ggml_tensor * KQ_mask, ggml_tensor * inp_pos,
            float kq_scale, float attn_factor_scaled, bool use_f32_attn_precision,
            ggml_tensor * prev_topk, int prefix_il, ggml_tensor * prefix_topk,
            ggml_tensor * window_mask, bool is_cycle1, ggml_tensor ** out_topk);
    ggml_cgraph * build_deepseek4();
    ggml_cgraph * build_deepseek41();
    ggml_cgraph * build_openpangu();

    // openPangu attention sublayer body (shared by base layers and the NextN/MTP head):
    // input is the already-input-normed hidden; returns the post-o_proj attention output.
    ggml_tensor * build_openpangu_attention(
        ggml_cgraph * gf,
        const struct llama_layer & layer,
        int il,
        ggml_tensor * x_normed,
        ggml_tensor * KQ_mask,
        ggml_tensor * inp_pos,
        ggml_tensor * conv_state,
        ggml_tensor * seq_qnext,
        float kq_scale,
        bool KQ_mask_swa_windowed = false);

    // openPangu NextN/MTP head (plain-residual block, no mHC): eh_proj stitching ->
    // attention -> MoE -> shared head. Returns the draft logits tensor.
    ggml_tensor * build_openpangu_mtp(
        const struct llama_layer & mtp_layer,
        ggml_tensor * prev_embeddings,
        ggml_cgraph * gf,
        int il,
        ggml_tensor * inp_pos,
        ggml_tensor * KQ_mask,
        ggml_tensor * inp_out_ids,
        ggml_tensor * inp_tokens,
        ggml_tensor * seq_qnext,
        ggml_tensor ** full_hidden_out = nullptr,
        bool select_outputs = true,
        bool build_logits = true,
        bool cache_writes_only = false,
        bool KQ_mask_swa_windowed = false);

    ggml_tensor * build_mhc_post(
        ggml_tensor * x,
        ggml_tensor * post,
        ggml_tensor * residual,
        ggml_tensor * comb,
        int64_t n_embd,
        int64_t n_stream,
        bool comb_output_dim0);

    ggml_tensor * build_mhc_weighted_sum(
        ggml_tensor * x,
        ggml_tensor * weights,
        int64_t n_embd,
        int64_t n_stream);

    // mHC weight+bias router: returns the branch input, post/comb go to build_mhc_post()
    ggml_tensor * build_mhc_pre_weight_bias(
        ggml_tensor * x,
        ggml_tensor * w,
        ggml_tensor * b,
        int64_t n_stream,
        int n_iters,
        ggml_tensor ** post_out,
        ggml_tensor ** comb_out,
        float input_scale = 1.0f);

    ggml_tensor * build_mhc_pre_projection(
        ggml_tensor * x,
        ggml_tensor * fn,
        ggml_tensor * gamma,
        int64_t n_embd,
        int64_t n_stream,
        float norm_rms_eps,
        bool force_contiguous);

    // Per-layer (PLE) input projection, shared with Gemma4. eps_scale scales the RMS eps.
    ggml_tensor * build_per_layer_inputs(
        ggml_tensor * inputs_embeds,
        ggml_tensor * inp_per_layer,
        int64_t n_embd_per_layer,
        int64_t n_layer,
        float eps_scale);

    ggml_tensor * build_deepseek2_tp_attention(
            ggml_cgraph * gf, int il,
            ggml_tensor * inpL,
            ggml_tensor * KQ_mask, ggml_tensor * inp_pos,
            ggml_tensor * rope_cache,
            float kq_scale, float attn_factor_scaled,
            bool use_f32_attn_precision,
            bool is_lite,
            bool pp_opt);

    ggml_tensor * build_deepseek2_layer_attention(
            ggml_cgraph * gf, int il,
            ggml_tensor * inpL,
            ggml_tensor * KQ_mask, ggml_tensor * inp_pos,
            ggml_tensor * rope_cache,
            float kq_scale, float attn_factor_scaled,
            bool use_f32_attn_precision,
            bool is_lite,
            bool pp_opt);

    // DSA lightning indexer (GLM-5.2 / DeepSeek-V3.2). Cache-backed (persistent indexer-key cache).
    // Returns the FULL descending argsort of the per-query indexer scores [n_kv, n_tokens] (I32).
    ggml_tensor * build_deepseek2_dsa_indexer(
            ggml_cgraph * gf,
            int il,
            ggml_tensor * qr,       // q_lora latent [q_lora_rank, n_tokens] (after attn_q_a_norm)
            ggml_tensor * cur,      // attn_norm output [n_embd, n_tokens]
            ggml_tensor * KQ_mask,  // F32 causal mask [n_kv, n_tokens_pad]
            ggml_tensor * inp_pos);

    static int dsa_n_top_k(const llama_context & lctx);

    ggml_tensor * build_dsa_top_k(ggml_cgraph * gf, int il, ggml_tensor * cur, ggml_tensor * indexer_q,
            ggml_tensor * indexer_k, ggml_tensor * KQ_mask, int n_top_k);

    // Build the additive sparse causal mask from the full score ranking + the base causal KQ_mask.
    ggml_tensor * build_deepseek2_dsa_sparse_mask(
            ggml_tensor * sorted,   // [n_kv, n_tokens] (I32) full descending argsort of scores
            ggml_tensor * KQ_mask,  // F32 causal mask [n_kv, n_tokens_pad]
            int n_top_k);

    // Adapt the (F32, unpadded) sparse mask to the shape/dtype ggml_flash_attn_ext requires on this
    // fork: F16, contiguous, ne[1] padded to GGML_KQ_MASK_PAD (== the dense KQ_mask's padded shape).
    ggml_tensor * build_deepseek2_dsa_fa_mask(
            ggml_tensor * sparse,   // [n_kv, n_tokens] (F32) additive sparse causal mask
            ggml_tensor * KQ_mask); // FA dense mask [n_kv, n_tokens_pad] (F16 when -fa 1)

    ggml_cgraph * build_glm4_moe();

    ggml_cgraph * build_bitnet();

    ggml_cgraph * build_bitnet_158();

    ggml_cgraph * build_cohere2();
    ggml_cgraph * build_cohere2_moe();

    ggml_cgraph * build_t5_encoder();

    ggml_cgraph * build_t5_decoder();

    ggml_cgraph * build_jais();

    ggml_cgraph * build_chatglm();

    ggml_cgraph * build_glm4();
    ggml_cgraph * build_glm4_with_mtp();

    ggml_cgraph * build_dots1();

    ggml_cgraph * build_ernie4_5();

    ggml_cgraph * build_ernie4_5_moe();

    ggml_cgraph * build_hunyuan_moe();

    ggml_cgraph * build_openai_moe();

    ggml_cgraph * build_bailingmoe2();
    ggml_cgraph * build_bailingmoe3();
    ggml_cgraph * build_kimi_k3();
    ggml_cgraph * build_glm5next();
    ggml_cgraph * build_raon1();
    ggml_cgraph * build_raon1nano();
    ggml_cgraph * build_raon1nano_mtp();
    ggml_cgraph * build_xing4();

    ggml_cgraph * build_glm5next_mtp();

    ggml_cgraph * build_minimaxm2();
    ggml_cgraph * build_minimaxm3();

    ggml_cgraph * build_smollm3();

    ggml_cgraph * build_spark2_5();

    ggml_cgraph * build_mimo2();

    ggml_cgraph * build_flint();

    ggml_cgraph * build_seedoss();

    ggml_cgraph * build_laguna();

    ggml_cgraph * build_step5();

    ggml_cgraph * build_step35();

    ggml_cgraph * build_k2horizon();

    ggml_tensor * build_step35_mtp(
            const llama_layer & mtp_layer,
            ggml_tensor * hidden_states_from_main_model,
            ggml_cgraph * gf,
            ggml_tensor * inp_pos,
            bool reduce_output = true,
            bool emit_logits = true,
            ggml_tensor ** hidden_out = nullptr);

    //
    static ggml_tensor * llm_build_lora_mm(llama_context & lctx, ggml_context * ctx0,
            ggml_tensor * w, ggml_tensor * cur, ggml_prec prec = GGML_PREC_DEFAULT);

    static ggml_tensor * llm_build_mm(const llama_model & model, ggml_context * ctx0,
            ggml_tensor * w, ggml_tensor * cur, ggml_tensor * ids = nullptr);

    ggml_tensor * build_mla_expanded_pp(const mla_pp_params & p);

    static ggml_tensor * build_mla_output_gate(llama_context & lctx, ggml_context * ctx0,
            ggml_tensor * output, ggml_tensor * input, ggml_tensor * gate_w,
            int64_t head_dim, int64_t n_head, int il, const llm_build_cb & cb);

    static ggml_tensor * llm_build_lora_mm_id(llama_context & lctx, ggml_context * ctx0,
          ggml_tensor * w, ggml_tensor * cur, ggml_tensor * ids,
          ggml_tensor * cache_w = nullptr, ggml_tensor * cache_ids = nullptr, bool fuse_signs = true);

    static ggml_tensor * llm_build_inp_embd(ggml_context * ctx, llama_context & lctx,
        const llama_hparams & hparams,
          const llama_batch & batch,
         struct ggml_tensor * tok_embd,
         const llm_build_cb & cb);

    static ggml_tensor * llm_build_norm(ggml_context * ctx, ggml_tensor * cur,
         const llama_hparams & hparams,
         ggml_tensor * mw,
         ggml_tensor * mb,
         llm_norm_type   type,
         const llm_build_cb & cb, int il, float scale_eps = 1);

    static void llm_build_kv_store(llama_context & lctx, ggml_context * ctx, const llama_hparams & hparams,
        const llama_cparams & cparams,
       const llama_kv_cache & kv,
         ggml_cgraph * graph,
         ggml_tensor * k_cur,
         ggml_tensor * v_cur,
         int32_t   n_tokens,
         int32_t   kv_head,
         const llm_build_cb & cb, int64_t il);

    static struct ggml_tensor * llm_build_kv(ggml_context * ctx, llama_context & lctx,
       const llama_kv_cache & kv,
         ggml_cgraph * graph,
         ggml_tensor * wo,
         ggml_tensor * wo_b,
         ggml_tensor * k_cur,
         ggml_tensor * v_cur,
         ggml_tensor * q_cur,
         ggml_tensor * kq_mask,
                    int32_t   n_tokens,
                    int32_t   kv_head,
                    int32_t   n_kv,
                    float     kq_scale,
         const llm_build_cb & cb, int il, ggml_tensor * sinks = nullptr, int n_swa = 0, int kv_il = -1,
         ggml_tensor ** k_cache_view = nullptr, ggml_tensor ** v_cache_view = nullptr,
                    int32_t   swa_head = -1, ggml_tensor * kv_idx = nullptr);

    static ggml_tensor * llm_build_ffn(ggml_context * ctx, llama_context & lctx, ggml_tensor * ffn_norm,
         ggml_tensor * cur,
         ggml_tensor * up,
         ggml_tensor * up_b,
         ggml_tensor * up_s,
         ggml_tensor * gate,
         ggml_tensor * gate_b,
         ggml_tensor * gate_s,
         ggml_tensor * down,
         ggml_tensor * down_b,
         ggml_tensor * down_s,
         ggml_tensor * act_scales,
            llm_ffn_op_type   type_op,
          llm_ffn_gate_type   type_gate,
         const llm_build_cb & cb, int il, ggml_cgraph * graph = nullptr, bool add_input = false,
         bool is_norm = false, ggml_tensor * add_extra = nullptr,
         ggml_tensor * post_norm = nullptr, float post_norm_eps = 0.0f,
         post_norm_data * pnd = nullptr);

    static ggml_tensor * build_dspark_logits(llm_build_context & llm,
            ggml_tensor * base_logits, ggml_tensor * input_tokens,
            ggml_tensor ** draft_tokens = nullptr);

    static ggml_tensor * llm_build_moe_ffn(ggml_context * ctx, llama_context & lctx,
         ggml_tensor * cur,
         ggml_tensor * gate_inp,   ggml_tensor * gate_inp_b,
         ggml_tensor * up_exps,    ggml_tensor * up_exps_b,
         ggml_tensor * gate_exps,  ggml_tensor * gate_exps_b,
         ggml_tensor * down_exps,  ggml_tensor * down_exps_b,
         ggml_tensor * exp_probs_b,
                    int64_t   n_expert,
                    int64_t   n_expert_used,
            llm_ffn_op_type   type_op,
                       bool   norm_w,
                       bool   scale_w,
                      float   w_scale,
llm_expert_gating_func_type   gating_op,
         const llm_build_cb & cb, int il, ggml_cgraph * graph = nullptr, bool add_input = false,
         ggml_tensor * up_gate_exps = nullptr, ggml_tensor * up_gate_exps_b = nullptr,
         ggml_tensor * input_logits = nullptr, ggml_tensor * down_exps_s = nullptr,
         ggml_tensor * selected_experts = nullptr);

    static ggml_tensor * llm_build_moe_ffn(ggml_context * ctx, llama_context & lctx,
         ggml_tensor * cur,
         ggml_tensor * gate_inp,
         ggml_tensor * up_exps,
         ggml_tensor * gate_exps,
         ggml_tensor * down_exps,
         ggml_tensor * exp_probs_b,
                    int64_t   n_expert,
                    int64_t   n_expert_used,
            llm_ffn_op_type   type_op,
                       bool   norm_w,
                       bool   scale_w,
                      float   w_scale,
llm_expert_gating_func_type   gating_op,
         const llm_build_cb & cb, int il, ggml_cgraph * graph = nullptr, bool add_input = false,
         ggml_tensor * up_gate_exps = nullptr, ggml_tensor * up_gate_exps_b = nullptr,
         ggml_tensor * input_logits = nullptr, ggml_tensor * down_exps_s = nullptr) {
        return llm_build_moe_ffn(ctx, lctx, cur,
                gate_inp,   nullptr,
                up_exps,    nullptr,
                gate_exps,  nullptr,
                down_exps,  nullptr,
                exp_probs_b,
                n_expert, n_expert_used,
                type_op, norm_w, scale_w, w_scale,
                gating_op, cb, il, graph, add_input, up_gate_exps, up_gate_exps_b,
                input_logits, down_exps_s, nullptr);
    }

    static ggml_tensor * llm_build_std_moe_ffn(ggml_context * ctx, llama_context & lctx,
         ggml_tensor * ffn_norm,
         ggml_tensor * input,
         ggml_tensor * gate_inp,   ggml_tensor * gate_inp_b,
         ggml_tensor * up_exps,    ggml_tensor * up_exps_b,
         ggml_tensor * gate_exps,  ggml_tensor * gate_exps_b,
         ggml_tensor * down_exps,  ggml_tensor * down_exps_b,
         ggml_tensor * exp_probs_b,
         ggml_tensor * up_shexp,   ggml_tensor * up_b_shexp,
         ggml_tensor * gate_shexp, ggml_tensor * gate_b_shexp,
         ggml_tensor * down_shexp, ggml_tensor * down_b_shexp,
                    int64_t   n_expert,
                    int64_t   n_expert_used,
            llm_ffn_op_type   type_op,
                       bool   norm_w,
                       bool   scale_w,
                      float   w_scale,
llm_expert_gating_func_type   gating_op,
            llm_ffn_op_type   type_op_shexp,
         const llm_build_cb & cb, int il, ggml_cgraph * graph, bool add_input = false,
         ggml_tensor * up_gate_exps = nullptr, ggml_tensor * up_gate_exps_b = nullptr,
         ggml_tensor * shexp_gate = nullptr, ggml_tensor * add_extra = nullptr);

    static ggml_cgraph * llama_build_graph_defrag(llama_context & lctx, const std::vector<uint32_t> & ids);

    static ggml_cgraph * llama_build_graph_k_shift(llama_context & lctx);

    static ggml_cgraph * llama_build_graph_s_copy(llama_context & lctx);

    static ggml_cgraph * llama_build_graph_dflash_kv_cache(llama_context & lctx);

    static ggml_cgraph * llama_build_graph(llama_context & lctx, const llama_batch & batch, bool worst_case, int n_outputs = 0);

    ggml_tensor * build_std_attention(ggml_cgraph * gf, ggml_tensor * attn_norm, ggml_tensor * cur,
            ggml_tensor * inp_pos, ggml_tensor * inp_out_ids, ggml_tensor * rope_factors,
            ggml_tensor * KQ_mask, ggml_tensor * sinks, ggml_tensor * inp_attn_scale, float KQ_scale, float f_attn_scale,
            int n_swa, int il, bool do_rope = true, bool add_graph_split = false, bool add_input = false, bool is_norm = false,
            bool is_multi = false, ggml_tensor * post_norm = nullptr, int kv_il = -1, float post_norm_eps = 0.0f,
            post_norm_data * pnd = nullptr, ggml_tensor ** k_view = nullptr, ggml_tensor ** v_view = nullptr,
            ggml_tensor * kv_idx = nullptr, ggml_tensor * v_res = nullptr);

    static ggml_tensor * build_output(llama_context & lctx, ggml_context * ctx, ggml_tensor * cur, ggml_tensor * output, const llm_build_cb & cb);

    static ggml_tensor * build_output(llama_context & lctx, ggml_context * ctx, ggml_tensor * cur,
            ggml_tensor * output, ggml_tensor * output_norm, const llm_build_cb & cb, bool add_normed_name = true);

    static ggml_tensor * do_split_norm(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * the_norm, const llama_hparams & hparams,
        const llm_build_cb & cb, int id, int il_cb, bool is_norm);

    static ggml_tensor * get_input_tensor_sm_graph(ggml_context * ctx, ggml_tensor * input, int id);

    static uint32_t llama_kv_qnext_state_slots(const llama_kv_cache & kv_self);

    struct ggml_tensor * build_glm4_moe_mtp(
        const struct llama_layer & mtp_layer,
        struct ggml_tensor * prev_embeddings,
        int64_t n_embd_head,
        struct ggml_cgraph * gf,
        struct ggml_tensor * inp_pos,
        struct ggml_tensor * rope_cache
    );

    struct ggml_tensor * build_deepseek2_mtp(
        const struct llama_layer & mtp_layer,
        struct ggml_tensor * prev_embeddings,
        struct ggml_cgraph * gf,
        struct ggml_tensor * inp_pos,
        struct ggml_tensor * rope_cache
    );

    struct ggml_tensor * build_qwen35_mtp(
        const struct llama_layer & mtp_layer,
        struct ggml_tensor * prev_embeddings,
        int64_t n_embd_head,
        struct ggml_cgraph * gf,
        struct ggml_tensor * inp_pos,
        bool emit_logits
    );

    struct ggml_tensor * build_qwen35moe_mtp(
        const struct llama_layer & mtp_layer,
        struct ggml_tensor * prev_embeddings,
        int64_t n_embd_head,
        struct ggml_cgraph * gf,
        struct ggml_tensor * inp_pos,
        bool emit_logits
    );

    ggml_cgraph * new_graph_custom();
};
