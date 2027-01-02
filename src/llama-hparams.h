#pragma once

#include "llama-impl.h"

#include <cstdint>
#include <array>
#include <cmath>

#define LLAMA_MAX_LAYERS  512
#define LLAMA_MAX_PLE_NGRAM 8
#define LLAMA_MAX_PLE_HEADS 64

enum llm_expert_gating_func_type {
    LLM_EXPERT_GATING_FUNC_TYPE_NONE             = 0,
    LLM_EXPERT_GATING_FUNC_SOFTMAX               = 1,
    LLM_EXPERT_GATING_FUNC_SIGMOID               = 2,
    LLM_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT = 3,
    LLM_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS  = 4,
};

struct llama_hparams {
    bool vocab_only;
    bool rope_finetuned;
    bool use_par_res;

    uint32_t n_vocab;
    uint32_t n_vocab_model = 0;
    uint32_t n_ctx_train; // context size the model was trained on
    uint32_t n_embd;
    uint32_t n_embd_out = 0;
    uint32_t n_layer;                   // layers executed by the graph / addressed by the KV cache
    uint32_t n_layer_main = 0;          // main layers excluding NextN/MTP; 0 => n_layer
    uint32_t n_layer_all = 0;           // unrolled layer count; 0 => no loops
    uint32_t n_layer_phys = 0;          // physical layer count for looped models; 0 => not looped
    uint32_t n_loops = 1;               // number of times the physical layers are repeated
    uint32_t loop_start = 0;
    uint32_t loop_end = 0;
    uint32_t loop_cond_size = 0;
    uint32_t loop_cond_max_loops = 0;
    uint32_t loop_adapter_rank = 0;
    bool loop_shared_kv = false;
    uint32_t loop_gate_rank = 0;
    bool     loop_varying = false;
    bool     loop_tail_sparse = false;  // tail layers keep their unrolled index in the file
    bool     skip_loop_final_norm = false; // if true, do not apply output_norm between loops
    // mHC (SenseNova-Loop); mhc_num_stream and dsv4_hc_sinkhorn_iters are shared
    uint32_t mhc_start = 0;             // first physical layer using mHC
    uint32_t mhc_end = 0;               // one past the last mHC physical layer
    float    mhc_pre_scale = 1.0f;      // scale applied to the branch output before the post gate
    bool     mhc_fixed_identity = false;
    int32_t n_layer_kv_from_start = -1; // if non-negative, the first n_layer_kv_from_start layers have KV cache
    uint32_t n_rot;
    uint32_t n_rot_swa;
    uint32_t n_swa = 0; // sliding window attention (SWA)
    uint32_t n_swa_pattern = 1; // by default, all layers use non-sliding-window attention
    bool     swa_full_non_causal = false; // DSV4 vision: in a non-causal (image) span, window only clips older tokens
    uint32_t n_embd_head_k_full; // dimension of keys (d_k). d_q is assumed to be the same, but there are n_head q heads, and only n_head_kv k-v heads
    uint32_t n_embd_head_v_full; // dimension of values (d_v) aka n_embd_head
    uint32_t n_embd_head_k_mla_impl = 0; // per-head MLA key width (Raon-1: 192)
    uint32_t n_embd_head_v_mla_impl = 0; // per-head MLA value width (Raon-1: 128)
    float    f_norm_rms_eps_latent = 0.0f;
    uint32_t n_embd_head_k_swa;
    uint32_t n_embd_head_v_swa;
    uint32_t n_expert = 0;
    uint32_t n_expert_used = 0;
    // per-layer expert settings for heterogeneous-MoE models (Nemotron "Puzzle");
    // 0 entries fall back to the scalars above
    std::array<uint32_t, LLAMA_MAX_LAYERS> n_expert_used_arr = {};
    std::array<uint32_t, LLAMA_MAX_LAYERS> n_ff_exp_arr      = {};
    uint32_t n_vocab_type = 0; // for BERT-style token types
    uint32_t n_rel_attn_bkts = 0;
    uint32_t n_relative = 0;
    uint32_t n_relative_extent = 0;
    uint32_t attn_res_block_size = 0;
    uint32_t n_log_scale_floor = 0;
    float    f_qk_clip = 0.0f;
    float    f_relative_clip = 0.0f;
    float    f_log_scale_alpha = 0.0f;

    std::array<uint32_t, LLAMA_MAX_LAYERS> n_head_arr;
    std::array<uint32_t, LLAMA_MAX_LAYERS> n_head_kv_arr;
    std::array<uint32_t, LLAMA_MAX_LAYERS> n_ff_arr;

    uint32_t n_layer_dense_lead = 0;
    uint32_t n_lora_q           = 0;
    uint32_t n_lora_kv          = 0;
    uint32_t n_ff_exp           = 0;
    uint32_t n_ff_shexp         = 0;
    uint32_t n_expert_shared    = 0;
    // K2 Horizon MoVA
    uint32_t n_value_expert      = 0;
    uint32_t n_value_expert_used = 0;

    uint32_t n_norm_groups      = 0;
    uint32_t n_expert_groups    = 0;
    uint32_t n_group_used       = 0;
    uint32_t n_group_experts    = 0;

    float    expert_group_scale   = 0.05f;
    float    expert_weights_scale = 0.0f;
    bool     expert_weights_norm  = false;
    uint32_t expert_gating_func   = LLM_EXPERT_GATING_FUNC_SOFTMAX;
    uint32_t moe_every_n_layers   = 0;
    uint32_t moe_latent_size      = 0; // latent MoE projection width (0 = none)
    uint32_t nextn_predict_layers = 0;

    float f_norm_eps;
    float f_norm_rms_eps;
    float f_norm_group_eps;

    float f_attn_logit_softcapping   = 50.0f;
    float f_router_logit_softcapping = 30.0f;
    float f_final_logit_softcapping  = 30.0f;

    float    rope_attn_factor = 1.0f;
    float    rope_freq_base_train;
    float    rope_freq_base_train_swa;
    float    rope_freq_scale_train;
    float    rope_freq_scale_train_swa;
    uint32_t rope_scaling_apply_mask = 0x1;
    bool     has_rope_freq_base_per_layer = false;
    uint32_t n_ctx_orig_yarn;
    float    rope_yarn_log_mul = 0.0f;

    float    yarn_ext_factor  = -1.0f;
    float    yarn_attn_factor =  1.0f;
    float    yarn_beta_fast   = 32.0f;
    float    yarn_beta_slow   =  1.0f;
    std::array<int, 4> rope_sections;
    std::array<float,    LLAMA_MAX_LAYERS> rope_freq_base_per_layer;
    std::array<uint32_t, LLAMA_MAX_LAYERS> rope_dim_per_layer;

    // for State Space Models
    // LFM2 short-convolution state length (including the current token).
    uint32_t n_shortconv_l_cache = 0;

    uint32_t ssm_d_conv  = 0;
    uint32_t ssm_d_inner = 0;
    uint32_t ssm_d_state = 0;
    uint32_t ssm_dt_rank = 0;
    uint32_t ssm_dt_rank_f = 0; // low-rank gate projection width (Raon-1: 128, while n_v_heads = 40)
    uint32_t ssm_n_group = 0;
    bool     ssm_output_gate_silu = false;
    bool     kda_safe_gate = false;
    float    kda_gate_lower_bound = 0.0f;
    float    situ_beta          = 4.0f;
    float    situ_linear_beta   = 25.0f;

    // for hybrid state-space models (e.g. qwen3next)
    std::array<bool, LLAMA_MAX_LAYERS> recurrent_layer_arr;

    float f_clamp_kqv      = 0.0f;
    float f_max_alibi_bias = 0.0f;
    float f_logit_scale    = 0.0f;

    // Additional scale factors (Granite/Granite MoE)
    float f_residual_scale  = 0.0f;
    float f_embedding_scale = 0.0f;
    float f_attention_scale = 0.0f;
    float f_attn_v_scale    = 1.0f;

    // grok-2
    float    f_attn_out_scale = 0.0f;
    uint32_t attn_temp_length = 0;

    bool causal_attn   = true;
    bool use_alibi     = false;
    bool attn_soft_cap = false;

    uint32_t n_moe_layer_step        = 0;
    bool     use_kq_norm             = true;
    uint32_t n_attn_chunk            = 0;
    // values below seems to be fixed on llama4
    uint32_t n_no_rope_layer_step    = 4;
    uint32_t n_attn_temp_floor_scale = 8192;
    float    f_attn_temp_scale       = 0.1;

    // DSA (deepseek sparse attention)
    uint32_t indexer_n_head     = 0;
    uint32_t indexer_head_size  = 0;
    uint32_t indexer_top_k      = 0;
    // k-pool indexer: tokens per compressed key cell (GGUF attention.indexer.kpool); 0 = plain per-token DSA (as in GLM-5.2)
    uint32_t indexer_block_size = 0;
    // GLM-5.2 IndexShare: per-layer full/shared indexer map. "full" layers compute their own lightning-
    // indexer top-k; "shared" layers reuse the previous full layer's top-k. Populated from GGUF
    // indexer_types metadata if present, else derived from the GLM-5.2 config rule at load time.
    std::array<bool, LLAMA_MAX_LAYERS> indexer_is_full = {};

    uint32_t nemochonk_gdp_householder_count = 0;
    float    nemochonk_squared_relu_tanh_clamp_scale = 0.0f;

    // openPangu-2.0 (mHC / Hyper-Connections + learned param sink)
    uint32_t mhc_num_stream    = 1;
    uint32_t mhc_recur_norm    = 0;
    uint32_t param_sink_number = 0;
    // window used by the NextN/MTP layers in place of n_swa
    uint32_t n_swa_mtp = 0;

    // DeepSeek-V4
    uint32_t dsv4_o_group_count     = 0;
    uint32_t dsv4_o_lora_rank       = 0;
    uint32_t dsv4_hc_mult           = 0;
    uint32_t dsv4_hc_sinkhorn_iters = 0;
    uint32_t dsv4_hash_layer_count  = 0;
    float    dsv4_compress_rope_base = 0.0f;
    float    dsv4_hc_eps             = 0.0f;
    float    hc_magnitude            = 0.0f;
    std::array<uint32_t, LLAMA_MAX_LAYERS> dsv4_compress_ratios = {};

    // The two compressed-stream plan slots. V4 hardcodes 4 (overlapping groups) and 128;
    // V4.1 takes both ratios from the file and pools disjoint groups in both.
    uint32_t dsv4_csa_ratio   = 4;
    uint32_t dsv4_hca_ratio   = 128;
    bool     dsv4_csa_overlap = true;
    bool     dsv4_hca_overlap = false;

    // DeepSeek-V4.1: only a few source layers compress, and the layers after each one read the
    // same rows. For every layer these hold the layer that published what it reads, or -1. A
    // layer whose entry is itself is a source. Index keys and the indexer top-k are shared the
    // same way on their own sets of layers.
    bool dsv4_shared_streams = false;
    // V4.1: the hyper-connection mix a sublayer computes is applied by the next one, and the
    // last FFN's mix collapses the output (no learned output head). V4 uses the same mix
    // twice and has a head.
    bool dsv4_hc_lag = false;
    // V4 re-normalizes every attention head after the up projection; V4.1 normalizes only the
    // low-rank query and the latent kv.
    bool dsv4_q_head_norm = true;
    std::array<int32_t, LLAMA_MAX_LAYERS> dsv41_kv_source        = {};
    std::array<int32_t, LLAMA_MAX_LAYERS> dsv41_index_key_source = {};
    std::array<int32_t, LLAMA_MAX_LAYERS> dsv41_topk_source      = {};

    int32_t dsv41_replay_boundary = -1;   // first decoder layer: first KV source whose ratio differs from the previous one, -1 if none

    int32_t  dsv4_candidate_source_layer = -1;
    uint32_t dsv4_candidate_block_size   = 0;
    uint32_t dsv4_candidate_topk_blocks  = 0;
    bool dsv41_is_kv_source   (uint32_t il) const { return dsv4_shared_streams && dsv41_kv_source[il]        == (int32_t) il; }
    bool dsv41_owns_index_k   (uint32_t il) const { return dsv4_shared_streams && dsv41_index_key_source[il] == (int32_t) il; }
    bool dsv41_is_index_source(uint32_t il) const { return dsv4_shared_streams && dsv41_topk_source[il]      == (int32_t) il; }
    bool dsv41_has_replay_segment() const { return dsv41_replay_boundary > 0 && dsv41_replay_boundary < (int32_t) n_layer; }

    // DeepSeek-V4.1 engram: n-gram keyed tables added into the stream at a few layers
    uint32_t engram_n_head         = 0;
    uint32_t engram_key_length     = 0;
    uint32_t engram_max_ngram_size = 0;
    uint32_t engram_n_layer        = 0;
    std::array<uint32_t, LLAMA_MAX_LAYERS> engram_layer_ids = {};

    // which engram table layer il carries, or -1
    int engram_index(uint32_t il) const {
        for (uint32_t e = 0; e < engram_n_layer; ++e) {
            if (engram_layer_ids[e] == il) return (int) e;
        }
        return -1;
    }

    // qwen4exp. hc_low_rank 0 means the full-rank hyper-connection form; the
    // ple_* group is inert unless the model carries an n-gram embedding layer.
    uint32_t hc_low_rank         = 0;
    uint32_t ple_ngram_size      = 0;
    uint32_t ple_heads_per_ngram = 0;
    uint32_t ple_conv_kernel     = 0;
    uint32_t ple_n_heads         = 0;   // (ngram_size - 1) * heads_per_ngram
    uint32_t ple_head_dim        = 0;
    uint32_t ple_eos_token_id    = 0;
    uint32_t ple_image_token_id  = 0;
    std::array<bool,     LLAMA_MAX_LAYERS> ple_layer_arr = {};
    std::array<uint64_t, LLAMA_MAX_PLE_NGRAM> ple_layer_multipliers = {};
    std::array<uint64_t, LLAMA_MAX_PLE_HEADS> ple_head_offsets      = {};
    std::array<uint64_t, LLAMA_MAX_PLE_HEADS> ple_head_vocab_sizes  = {};

    // qwen3vl deepstack
    uint32_t n_deepstack_layers = 0;

    // gemma4 per-layer embedding
    uint32_t n_embd_per_layer = 0;

    // gemma4 separate assistant MTP
    uint32_t mtp_backbone_n_embd = 0;
    bool     mtp_use_ordered_embeddings = false;
    uint32_t mtp_num_centroids = 0;
    uint32_t mtp_centroid_top_k = 0;

    // DFlash draft model metadata
    uint32_t dflash_block_size = 16;
    uint32_t dflash_mask_token_id = 0;
    uint32_t dflash_n_target_features = 0;
    uint32_t dflash_n_target_layers = 0;
    uint32_t dflash_target_layer_ids[8] = {};
    uint32_t dflash_conv_kernel_size = 0;
    uint32_t dflash_conv_group_size = 0;
    uint32_t dflash_selector_rank = 0;
    uint32_t dflash_selector_top_k = 0;
    float    dflash_backbone_rotary_base = 0.0f;
    bool     dflash_laguna = false;
    bool     dflash_softcap_after_correction = false;
    bool     dflash_target_attn_input = false;
    bool     dflash_dsv4 = false;
    bool     dflash_dsv41 = false;  // DSV4 draft with V4.1 rules: lagged hyper-connections, no output head
    // DSpark proposal blocks attend bidirectionally within the block and to one fixed window
    // of the last n_swa committed positions (reference get_dspark_topk_idxs); other drafts
    // keep the causal, per-row sliding mask
    bool     dflash_block_bidir = false;

    // needed by encoder-decoder models (e.g. T5, FLAN-T5)
    // ref: https://github.com/ggerganov/llama.cpp/pull/8141
    llama_token dec_start_token_id = -1;

    enum llama_pooling_type      pooling_type            = LLAMA_POOLING_TYPE_NONE;
    enum llama_rope_type         rope_type               = LLAMA_ROPE_TYPE_NONE;
    enum llama_rope_scaling_type rope_scaling_type_train = LLAMA_ROPE_SCALING_TYPE_NONE;

    std::array<uint32_t, LLAMA_MAX_LAYERS> swa_layers;
    std::array<uint32_t, LLAMA_MAX_LAYERS> rope_pattern;

    std::array<float, LLAMA_MAX_LAYERS> swiglu_limits;
    std::array<float, LLAMA_MAX_LAYERS> swiglu_limits_shared;

    bool operator!=(const llama_hparams & other) const {
        if (this->vocab_only    != other.vocab_only)    return true;
        if (this->n_vocab       != other.n_vocab)       return true;
        if (this->n_ctx_train   != other.n_ctx_train)   return true;
        if (this->n_embd        != other.n_embd)        return true;
        if (this->mtp_backbone_n_embd != other.mtp_backbone_n_embd) return true;
        if (this->dflash_block_size != other.dflash_block_size) return true;
        if (this->dflash_mask_token_id != other.dflash_mask_token_id) return true;
        if (this->dflash_n_target_features != other.dflash_n_target_features) return true;
        if (this->dflash_n_target_layers != other.dflash_n_target_layers) return true;
        if (this->dflash_conv_kernel_size != other.dflash_conv_kernel_size) return true;
        if (this->dflash_conv_group_size != other.dflash_conv_group_size) return true;
        if (this->dflash_selector_rank != other.dflash_selector_rank) return true;
        if (this->dflash_selector_top_k != other.dflash_selector_top_k) return true;
        if (this->dflash_laguna != other.dflash_laguna) return true;
        if (this->dflash_softcap_after_correction != other.dflash_softcap_after_correction) return true;
        if (this->dflash_target_attn_input != other.dflash_target_attn_input) return true;
        if (this->dflash_dsv4   != other.dflash_dsv4)   return true;
        if (this->dflash_dsv41  != other.dflash_dsv41)  return true;
        if (this->dflash_block_bidir != other.dflash_block_bidir) return true;
        if (this->n_layer       != other.n_layer)       return true;
        if (this->n_rot         != other.n_rot)         return true;
        if (this->n_swa         != other.n_swa)         return true;
        if (this->n_swa_pattern != other.n_swa_pattern) return false;
        if (this->n_embd_head_k_full != other.n_embd_head_k_full) return true;
        if (this->n_embd_head_v_full != other.n_embd_head_v_full) return true;
        if (this->n_embd_head_k_mla_impl != other.n_embd_head_k_mla_impl) return true;
        if (this->n_embd_head_v_mla_impl != other.n_embd_head_v_mla_impl) return true;
        if (!is_float_close(this->f_norm_rms_eps_latent, other.f_norm_rms_eps_latent, 1e-9f)) return true;
        if (this->n_expert      != other.n_expert)      return true;
        if (this->n_expert_used != other.n_expert_used) return true;

        if (this->n_head_arr    != other.n_head_arr)    return true;
        if (this->n_head_kv_arr != other.n_head_kv_arr) return true;
        if (this->n_ff_arr      != other.n_ff_arr)      return true;
        if (this->nemochonk_gdp_householder_count != other.nemochonk_gdp_householder_count) return true;

        if (this->n_rel_attn_bkts    != other.n_rel_attn_bkts)    return true;
        if (this->n_layer_dense_lead != other.n_layer_dense_lead) return true;
        if (this->n_lora_q           != other.n_lora_q)           return true;
        if (this->n_lora_kv          != other.n_lora_kv)          return true;
        if (this->n_ff_exp           != other.n_ff_exp)           return true;
        if (this->n_ff_shexp         != other.n_ff_shexp)         return true;
        if (this->n_expert_shared    != other.n_expert_shared)    return true;
        if (this->rope_pattern       != other.rope_pattern)       return true;
        if (this->swa_layers         != other.swa_layers)         return true;
        if (this->attn_res_block_size  != other.attn_res_block_size)  return true;
        if (this->n_value_expert      != other.n_value_expert)      return true;
        if (this->n_value_expert_used != other.n_value_expert_used) return true;

        if (this->rope_finetuned  != other.rope_finetuned)  return true;
        if (this->n_ctx_orig_yarn != other.n_ctx_orig_yarn) return true;

        if (this->n_shortconv_l_cache != other.n_shortconv_l_cache) return true;
        if (this->ssm_d_conv  != other.ssm_d_conv)  return true;
        if (this->ssm_d_inner != other.ssm_d_inner) return true;
        if (this->ssm_d_state != other.ssm_d_state) return true;
        if (this->ssm_dt_rank != other.ssm_dt_rank) return true;
        if (this->ssm_n_group != other.ssm_n_group) return true;
        if (this->use_qnext_state_layout != other.use_qnext_state_layout) return true;
        if (this->kda_safe_gate != other.kda_safe_gate) return true;
        if (this->recurrent_layer_arr != other.recurrent_layer_arr) return true;
        for (int i = 0; i < 8; ++i) {
            if (this->dflash_target_layer_ids[i] != other.dflash_target_layer_ids[i]) return true;
        }

        if (this->dec_start_token_id != other.dec_start_token_id) return true;

        const float EPSILON = 1e-9f;

        if (!is_float_close(this->f_norm_eps,            other.f_norm_eps,            EPSILON)) return true;
        if (!is_float_close(this->f_norm_rms_eps,        other.f_norm_rms_eps,        EPSILON)) return true;
        if (!is_float_close(this->kda_gate_lower_bound,  other.kda_gate_lower_bound,  EPSILON)) return true;
        if (!is_float_close(this->hc_magnitude,          other.hc_magnitude,          EPSILON)) return true;
        if (!is_float_close(this->situ_beta,             other.situ_beta,             EPSILON)) return true;
        if (!is_float_close(this->situ_linear_beta,      other.situ_linear_beta,      EPSILON)) return true;
        if (!is_float_close(this->rope_attn_factor,      other.rope_attn_factor,      EPSILON)) return true;
        if (!is_float_close(this->rope_freq_base_train,  other.rope_freq_base_train,  EPSILON)) return true;
        if (!is_float_close(this->rope_freq_scale_train, other.rope_freq_scale_train, EPSILON)) return true;
        if (!is_float_close(this->expert_weights_scale,  other.expert_weights_scale,  EPSILON)) return true;
        if (this->moe_latent_size != other.moe_latent_size) return true;
        if (!is_float_close(this->rope_yarn_log_mul,     other.rope_yarn_log_mul,     EPSILON)) return true;
        if (!is_float_close(this->f_residual_scale,      other.f_residual_scale,      EPSILON)) return true;
        if (!is_float_close(this->f_embedding_scale,     other.f_embedding_scale,     EPSILON)) return true;
        if (!is_float_close(this->f_attention_scale,     other.f_attention_scale,     EPSILON)) return true;
        if (!is_float_close(this->f_attn_v_scale,        other.f_attn_v_scale,        EPSILON)) return true;
        if (!is_float_close(this->nemochonk_squared_relu_tanh_clamp_scale, other.nemochonk_squared_relu_tanh_clamp_scale, EPSILON)) return true;

        return false;
    }

    // looped model: output_norm between passes (not after the last).
    bool needs_loop_final_norm(int il) const {
        return !skip_loop_final_norm && n_layer_phys > 0 &&
               il + 1 < (int) n_layer && (il + 1) % (int) n_layer_phys == 0;
    }

    bool has_kv(uint32_t il) const {
        return n_layer_kv_from_start > 0 ? il < n_layer_kv_from_start : true;
    }

    uint32_t phys_layer(uint32_t il) const {
        if (n_loops <= 1) {
            return il;
        }
        const uint32_t region = loop_end - loop_start;
        if (il < loop_start) {
            return il;
        }
        if (il < loop_start + region * n_loops) {
            return loop_start + (il - loop_start) % region;
        }
        return il - region * (n_loops - 1);
    }

    uint32_t kv_slot(uint32_t il) const {
        const uint32_t ip = phys_layer(il);
        const bool shared = loop_shared_kv && ip >= loop_start && ip < loop_end && !recurrent_layer_arr[ip];
        return shared ? ip + (loop_end - loop_start) * (n_loops - 1) : il;
    }

    uint32_t inkling_state_width(uint32_t il) const {
        return (n_shortconv_l_cache - 1) * (n_embd_k_gqa(il) + n_embd_v_gqa(il) + 2 * n_embd);
    }

    uint32_t inkling_relative_extent(uint32_t il) const {
        return swa_layers[il] ? n_swa : n_relative_extent;
    }

    uint32_t inkling_relative_extent_max() const {
        return n_relative_extent > n_swa ? n_relative_extent : n_swa;
    }

    // block index of a stored layer in a file that keeps the unrolled numbering
    uint32_t stored_layer(uint32_t il) const {
        if (!loop_tail_sparse || loop_end <= loop_start || n_loops <= 1) {
            return il;
        }
        return il >= loop_end ? il + (loop_end - loop_start) * (n_loops - 1) : il;
    }

    uint32_t n_head(uint32_t il = 0) const {
        if (il < n_layer) {
            return n_head_arr[il];
        }
        printf("%s: Oops, il = %d\n", __func__, il);
        GGML_ABORT("fatal error");
    }

    uint32_t n_head_kv(uint32_t il = 0) const {
        if (il < n_layer) {
            return n_head_kv_arr[il];
        }

        GGML_ABORT("fatal error");
    }

    uint32_t n_embd_inp() const {
        uint32_t n_embd_inp = n_embd;

        if (n_deepstack_layers > 0) {
            n_embd_inp += n_embd * n_deepstack_layers;
        }

        return n_embd_inp;
    }

    uint32_t n_ff(uint32_t il = 0) const {
        if (il < n_layer) {
            return n_ff_arr[il];
        }

        GGML_ABORT("fatal error");
    }

    uint32_t n_gqa(uint32_t il = 0) const {
        const uint32_t n_head    = this->n_head(il);
        const uint32_t n_head_kv = this->n_head_kv(il);

        if (n_head_kv == 0) {
            return 0;
        }

        return n_head/n_head_kv;
    }

    uint32_t n_embd_head_k(int il) const { return swa_layers[il] ? n_embd_head_k_swa : n_embd_head_k_full; }

    uint32_t n_embd_head_v(int il) const { return swa_layers[il] ? n_embd_head_v_swa : n_embd_head_v_full; }

    uint32_t n_embd_head_k_mla(int = 0) const { return n_embd_head_k_mla_impl; }

    uint32_t n_embd_head_v_mla(int = 0) const { return n_embd_head_v_mla_impl; }

    uint32_t n_embd_k_gqa(uint32_t il = 0) const { // dimension of key embeddings across all k-v heads
        return n_head_kv(il) * n_embd_head_k(il);
    }

    uint32_t n_embd_v_gqa(uint32_t il = 0) const { // dimension of value embeddings across all k-v heads
        return n_head_kv(il) * n_embd_head_v(il);
    }

    // Recurrent state layout discriminator: the qnext family (Qwen3.5 DeltaNet) packs all recurrent
    // state into the V-cache tail, while the standard Mamba family keeps the rolling conv state
    // separate and reports it through n_embd_k_s(). Nemotron-H has ssm_n_group > 0, so the old
    // 'ssm_n_group > 0' marker is ambiguous; this flag disambiguates. Set at the end of
    // llm_load_hparams, default false.
    bool use_qnext_state_layout = false;

    uint32_t n_embd_k_s() const { // dimension of the rolling state embeddings
        if (use_qnext_state_layout) {
            // qwen3next keeps all recurrent state in the V-cache tail
            return 0;
        }
        // corresponds to Mamba's conv_states size
        // TODO: maybe support other convolution strides than 1
        // NOTE: since the first column of the conv_state is shifted out each time, it's not actually needed
        //   Mamba-1 :  n_group = 0  =>  (d_conv - 1) * d_inner
        //   Mamba-2 / Nemotron-H:  (d_conv - 1) * (d_inner + 2*n_group*d_state)
        return (ssm_d_conv > 0 ? ssm_d_conv - 1 : 0) * (ssm_d_inner + 2 * ssm_n_group * ssm_d_state);
    }

    uint32_t n_embd_v_s() const { // dimension of the recurrent state embeddings
        if (n_shortconv_l_cache > 0) {
            return (n_shortconv_l_cache - 1) * n_embd;
        }
        if (use_qnext_state_layout) {
            if (nemochonk_gdp_householder_count > 0) {
                return n_embd_v_s_id(ssm_dt_rank);
            }
            // qwen3next recurrent state packs:
            // 1) conv state: (d_conv - 1) * (2 * key_dim + value_dim)
            // 2) delta-net state: head_v_dim * head_v_dim * num_v_heads
            const uint32_t key_dim        = ssm_d_state * ssm_n_group;
            const uint32_t value_dim      = ssm_d_inner;
            const uint32_t conv_dim       = 2 * key_dim + value_dim;
            const uint32_t conv_state_dim = (ssm_d_conv > 0 ? ssm_d_conv - 1 : 0) * conv_dim;
            const uint32_t head_v_dim     = ssm_dt_rank > 0 ? ssm_d_inner / ssm_dt_rank : 0;
            const uint32_t ssm_state_dim  = head_v_dim * head_v_dim * ssm_dt_rank;
            return conv_state_dim + ssm_state_dim;
        }
        // corresponds to Mamba's ssm_states size (Mamba-1/2, Nemotron-H)
        return ssm_d_state * ssm_d_inner;
    }

    struct gdp_layout {
        uint32_t q_width, k_width, v_width;
        uint32_t conv_feature_width, ssm_width;
    };

    gdp_layout gdp_dims() const {
        const uint32_t q = ssm_n_group * ssm_d_state;
        const uint32_t k = q * nemochonk_gdp_householder_count;
        const uint32_t v = ssm_d_inner * nemochonk_gdp_householder_count;
        return {q, k, v, q + k + v, ssm_d_inner * ssm_d_state};
    }

    std::pair<uint32_t, uint32_t> n_embd_v_s_dims(int nv) const {
        if (ssm_n_group <= 0 || nv < 1 || ssm_dt_rank < 1) return {0, 0};
        if (nemochonk_gdp_householder_count > 0) {
            const auto gdp = gdp_dims();
            return {gdp.conv_feature_width, gdp.ssm_width};
        }
        int num_v_heads = ssm_dt_rank;
        int num_k_heads = ssm_n_group;
        int gqa_ratio   = num_v_heads / num_k_heads;
        GGML_ASSERT(nv <= num_v_heads);
        GGML_ASSERT(nv % gqa_ratio == 0);
        int nk = nv / gqa_ratio;
        int head_k_dim  = ssm_d_state;
        int head_v_dim  = ssm_d_inner / num_v_heads;
        uint32_t conv_dim       = 2 * nk * head_k_dim + nv * head_v_dim;
        //uint32_t conv_state_dim = conv_dim * (ssm_d_conv - 1);
        //uint32_t ssm_state_dim  = head_v_dim * head_v_dim * nv;
        //return {conv_state_dim, ssm_state_dim};
        uint32_t ssm_state_dim  = head_v_dim * head_v_dim * nv;
        return {conv_dim, ssm_state_dim};
    }

    uint32_t n_embd_v_s_id(int nv) const {
        auto [conv_dim, ssm_state_dim] = n_embd_v_s_dims(nv);
        return (ssm_d_conv - 1) * conv_dim + ssm_state_dim;
    }

    bool is_recurrent(uint32_t il) const {
        return il < n_layer ? recurrent_layer_arr[il] : false;
    }

    // per-layer expert settings: prefer the array when present
    int32_t n_expert_used_layer(uint32_t il) const {
        return il < n_layer && n_expert_used_arr[il] > 0 ? (int32_t) n_expert_used_arr[il] : (int32_t) n_expert_used;
    }

    int32_t n_ff_exp_layer(uint32_t il) const {
        return il < n_layer && n_ff_exp_arr[il] > 0 ? (int32_t) n_ff_exp_arr[il] : (int32_t) n_ff_exp;
    }

    bool is_ple(uint32_t il) const {
        return il < n_layer ? ple_layer_arr[il] : false;
    }

    // the layer runs Qwen sparse attention over pooled blocks; deepseek4 fills the same
    // ratio array for its CSA/HCA layers and reads the ratio value directly instead
    bool is_qsa(uint32_t il) const {
        return il < n_layer ? dsv4_compress_ratios[il] > 0 : false;
    }

    // rows the PLE convolution history adds to a layer's recurrent state row: the taps reach
    // (kernel - 1) * ngram_size positions back, over every channel of the wide residual
    uint32_t n_embd_ple_conv(uint32_t il) const {
        return is_ple(il) ? ple_conv_state() * dsv4_hc_mult * n_embd : 0;
    }

    uint32_t ple_conv_state() const {
        return ple_conv_kernel > 0 ? (ple_conv_kernel - 1) * ple_ngram_size : 0;
    }

    struct recurrent_state_layout {
        uint32_t conv_width;
        uint32_t conv_feature_width;
        uint32_t ssm_width;
        uint32_t ple_offset;
        uint32_t ple_width;
        uint32_t row_width;
        bool has_ple;
    };

    recurrent_state_layout recurrent_state_layout_for(uint32_t il) const {
        const auto [conv_dim, ssm_width] = n_embd_v_s_dims(ssm_dt_rank);
        const uint32_t conv_width = (ssm_d_conv > 0 ? ssm_d_conv - 1 : 0) * conv_dim;
        const uint32_t ple_width = n_embd_ple_conv(il);
        return {
            conv_width,
            conv_dim,
            ssm_width,
            conv_width + ssm_width,
            ple_width,
            conv_width + ssm_width + ple_width,
            ple_width > 0,
        };
    }

    static bool is_float_close(float a, float b, float abs_tol) {
        // Check for non-negative tolerance
        if (abs_tol < 0.0) {
            throw std::invalid_argument("Tolerance must be non-negative");
        }

        // Exact equality check
        if (a == b) {
            return true;
        }

        // Check for infinities
        if (std::isinf(a) || std::isinf(b)) {
            return false;
        }

        // Regular comparison using the provided absolute tolerance
        return std::fabs(b - a) <= abs_tol;
    }

    bool has_rope(uint32_t il) const { return rope_pattern[il] > 0; }

    uint32_t rope_n_rot(uint32_t il) const {
        const uint32_t v = rope_dim_per_layer[il];
        return v ? v : swa_layers[il] ? n_rot_swa : n_rot;
    }

    bool use_mrope() const {
        return rope_sections[0] > 0 && rope_sections[1] > 0;
    }

    static bool is_v41_separate();

    static const char * rope_scaling_type_name(llama_rope_scaling_type);

};

static_assert(std::is_trivially_copyable<llama_hparams>::value, "llama_hparams must be trivially copyable");

// sinks + retained window + one u-batch, padded as one sum so the total is pad-aligned for any
// sink_rows; compaction then fires every C - W tokens, and the slack floor keeps a small u-batch from compacting every few tokens
static inline uint32_t llama_swa_compact_rows(uint32_t window, uint32_t pad, uint32_t n_ubatch,
                                              uint32_t sink_rows) {
    const uint32_t min_slack = 256;
    const uint32_t slack     = n_ubatch > min_slack ? n_ubatch : min_slack;
    const uint32_t unpadded  = sink_rows + window + slack;
    return pad > 1 ? ((unpadded + pad - 1)/pad)*pad : unpadded;
}

static inline uint32_t llama_kv_layer_rows(const llama_hparams & hparams, int il, uint32_t kv_size,
                                           bool swa_compress, uint32_t n_ubatch, uint32_t pad) {
    if (!swa_compress || il < 0 || il >= (int) hparams.n_layer) {
        return kv_size;
    }
    if (il >= (int) (hparams.n_layer - hparams.nextn_predict_layers)) {
        return kv_size;
    }
    if (!hparams.swa_layers[il]) {
        return kv_size;
    }
    const uint32_t rows = llama_swa_compact_rows(hparams.n_swa, pad, n_ubatch, hparams.param_sink_number);
    return rows < kv_size ? rows : kv_size;
}
