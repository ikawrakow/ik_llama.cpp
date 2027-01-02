#pragma once

#include "llama-impl.h"
#include "llama-arch.h"
#include "llama-mmap.h"
#include "llama-vocab.h"
#include "llama-hparams.h"

#include "ggml-backend.h"

#include <algorithm>
#include <array>
#include <vector>
#include <unordered_map>
#include <set>

#include "llama-reload-info.h"

// available llama models
enum e_model {
    MODEL_UNKNOWN,
    MODEL_14M,
    MODEL_17M,
    MODEL_22M,
    MODEL_33M,
    MODEL_60M,
    MODEL_70M,
    MODEL_80M,
    MODEL_109M,
    MODEL_137M,
    MODEL_140M,
    MODEL_160M,
    MODEL_190M,
    MODEL_220M,
    MODEL_250M,
    MODEL_256M,
    MODEL_270M,
    MODEL_335M,
    MODEL_350M,
    MODEL_360M,
    MODEL_410M,
    MODEL_450M,
    MODEL_475M,
    MODEL_558M,
    MODEL_700M,
    MODEL_770M,
    MODEL_780M,
    MODEL_950M,
    MODEL_0_3B,
    MODEL_0_5B,
    MODEL_0_6B,
    MODEL_0_8B,
    MODEL_1B,
    MODEL_1_2B,
    MODEL_1_3B,
    MODEL_1_4B,
    MODEL_1_5B,
    MODEL_1_6B,
    MODEL_1_7B,
    MODEL_1_8B,
    MODEL_2B,
    MODEL_2_6B,
    MODEL_2_8B,
    MODEL_2_9B,
    MODEL_3B,
    MODEL_4B,
    MODEL_6B,
    MODEL_6_9B,
    MODEL_7B,
    MODEL_8B,
    MODEL_9B,
    MODEL_11B,
    MODEL_12B,
    MODEL_13B,
    MODEL_14B,
    MODEL_15B,
    MODEL_15B_A2_5B, // MiniCPM5-15B-A2.5B
    MODEL_16B,
    MODEL_20B,
    MODEL_27B,
    MODEL_30B,
    MODEL_32B,
    MODEL_34B,
    MODEL_35B,
    MODEL_36B,
    MODEL_36B_A4B, // K2-Horizon MoVA
    MODEL_40B,
    MODEL_65B,
    MODEL_70B,
    MODEL_120B,
    MODEL_142B,
    MODEL_236B,
    MODEL_290B,
    MODEL_314B,
    MODEL_405B,
    MODEL_671B,
    MODEL_SMALL,
    MODEL_MEDIUM,
    MODEL_LARGE,
    MODEL_XL,
    MODEL_A1_7B,
    MODEL_A2_7B,
    MODEL_8x7B,
    MODEL_8x22B,
    MODEL_16x12B,
    MODEL_16x3_8B,
    MODEL_10B_128x3_66B,
    MODEL_57B_A14B,
    MODEL_17B_16E,
    MODEL_17B_128E,
    MODEL_A13B,
    MODEL_7B_A1B,
    MODEL_8B_A1B,
    MODEL_12B_A2_5B,
    MODEL_16B_A1B,
    MODEL_21B_A3B, // Ernie MoE small
    MODEL_24B_A2B, // LFM2-24B-A2B
    MODEL_30B_A3B,
    MODEL_33B_A3B,
    MODEL_35B_A3B,
    MODEL_80B_A3B, // Qwen3-Next
    MODEL_125B_A6B, // Qwen3.8-Flash-Next
    MODEL_80B_A13B,
    MODEL_100B_A6B,
    MODEL_106B_A12B,
    MODEL_119B_A6B,
    MODEL_122B_A10B,
    MODEL_230B_A10B, // Minimax M2
    MODEL_235B_A22B,
    MODEL_310B_A15B,
    MODEL_312B_A17B,
    MODEL_300B_A47B, // Ernie MoE big
    MODEL_355B_A32B,
    MODEL_397B_A17B, // Qwen-3.5-MoE
    MODEL_744B_A40B,
    MODEL_E2B,
    MODEL_E4B,
};


struct llama_layer_nextn {
    struct ggml_tensor * eh_proj          = nullptr;
    struct ggml_tensor * embed_tokens     = nullptr;
    struct ggml_tensor * enorm            = nullptr;
    struct ggml_tensor * hnorm            = nullptr;
    struct ggml_tensor * shared_head_head = nullptr;
    struct ggml_tensor * shared_head_norm = nullptr;

    // qwen4exp: the NextN head's final hyper-connection mixer. For merged
    // community files these are resolved to shared_head_norm + the trunk mixer.
    struct ggml_tensor * hc_head_norm      = nullptr;
    struct ggml_tensor * hc_head_down      = nullptr;
    struct ggml_tensor * hc_head_up        = nullptr;
};

// TODO: separate into "llama_layer_enc" and "llama_layer_dec"
struct llama_layer {
    // normalization
    struct ggml_tensor * attn_norm = nullptr;
    struct ggml_tensor * attn_norm_b = nullptr;
    struct ggml_tensor * attn_norm_2 = nullptr;
    struct ggml_tensor * attn_norm_2_b = nullptr;
    struct ggml_tensor * attn_q_norm = nullptr;
    struct ggml_tensor * attn_q_norm_b = nullptr;
    struct ggml_tensor * attn_k_norm = nullptr;
    struct ggml_tensor * attn_k_norm_b = nullptr;
    struct ggml_tensor * attn_out_norm = nullptr;
    struct ggml_tensor * attn_out_norm_b = nullptr;
    struct ggml_tensor * attn_q_a_norm = nullptr;
    struct ggml_tensor * attn_kv_a_norm = nullptr;
    struct ggml_tensor * attn_sub_norm = nullptr;
    struct ggml_tensor * attn_post_norm = nullptr;
    struct ggml_tensor * ffn_sub_norm = nullptr;
    struct ggml_tensor * attn_norm_cross = nullptr;
    struct ggml_tensor * attn_norm_enc = nullptr;
    struct ggml_tensor * wqkv_gate = nullptr;
    struct ggml_tensor * attn_vres_lambda = nullptr;
    struct ggml_tensor * ffn_post_norm_1 = nullptr; // gemma4
    struct ggml_tensor * ffn_post_norm_2 = nullptr; // gemma4
    struct ggml_tensor * ffn_pre_norm_2  = nullptr; // gemma4
    struct ggml_tensor * ffn_gate_inp_s  = nullptr; // gemma4


    // attention
    struct ggml_tensor * wq = nullptr;
    struct ggml_tensor * wk = nullptr;
    struct ggml_tensor * wv = nullptr;
    struct ggml_tensor * wo = nullptr;
    struct ggml_tensor * wqkv = nullptr;
    struct ggml_tensor * wqk  = nullptr;
    struct ggml_tensor * wkv  = nullptr;
    struct ggml_tensor * wq_a = nullptr;
    struct ggml_tensor * wq_b = nullptr;
    struct ggml_tensor * wkv_a_mqa = nullptr;
    struct ggml_tensor * wkq_a_mqa = nullptr;
    struct ggml_tensor * wkv_b = nullptr;
    struct ggml_tensor * wk_b = nullptr;
    // wk_b in pp_opt-favoring layout [kv_lora_rank, qk_nope, n_head], serialized
    // as "attn_kv_b.weight". Materialized under -sm graph + mla>1; mla=1 skips.
    struct ggml_tensor * wk_b_pp = nullptr;
    struct ggml_tensor * wv_b = nullptr;
    struct ggml_tensor * wkv_latent = nullptr;
    struct ggml_tensor * wo_a = nullptr;
    struct ggml_tensor * wo_b = nullptr;
    struct ggml_tensor * wq_cross = nullptr;
    struct ggml_tensor * wk_cross = nullptr;
    struct ggml_tensor * wv_cross = nullptr;
    struct ggml_tensor * wo_cross = nullptr;
    struct ggml_tensor * wq_enc = nullptr;
    struct ggml_tensor * wk_enc = nullptr;
    struct ggml_tensor * wv_enc = nullptr;
    struct ggml_tensor * wo_enc = nullptr;
    struct ggml_tensor * attn_sinks = nullptr;

    struct ggml_tensor * attn_rel = nullptr;
    struct ggml_tensor * attn_sink_proj = nullptr;
    struct ggml_tensor * attn_rel_bias = nullptr;
    struct ggml_tensor * attn_q_clip = nullptr;
    struct ggml_tensor * attn_rel_clip = nullptr;
    struct ggml_tensor * attn_k_conv = nullptr;
    struct ggml_tensor * attn_v_conv = nullptr;
    struct ggml_tensor * attn_k_conv_proj = nullptr;
    struct ggml_tensor * attn_v_conv_proj = nullptr;
    struct ggml_tensor * attn_post_conv = nullptr;
    struct ggml_tensor * attn_q_inp_norm = nullptr;
    struct ggml_tensor * attn_k_inp_norm = nullptr;
    struct ggml_tensor * attn_v_inp_norm = nullptr;
    struct ggml_tensor * attn_res_query = nullptr;

    // DFlash2 dynamic grouped-convolution parameters.
    struct ggml_tensor * dflash_attn_conv_base = nullptr;
    struct ggml_tensor * dflash_attn_conv_proj = nullptr;
    struct ggml_tensor * dflash_ffn_conv_base = nullptr;
    struct ggml_tensor * dflash_ffn_conv_proj = nullptr;

    // attention bias
    struct ggml_tensor * bq = nullptr;
    struct ggml_tensor * bk = nullptr;
    struct ggml_tensor * bv = nullptr;
    struct ggml_tensor * bo = nullptr;
    struct ggml_tensor * bqkv = nullptr;
    struct ggml_tensor * bqk  = nullptr;
    struct ggml_tensor * bkv  = nullptr;

    llama_split_tensor split_attn_norm;
    llama_split_tensor split_attn_post_norm;
    llama_split_tensor split_attn_sinks;
    llama_split_tensor split_wq;
    llama_split_tensor split_wk;
    llama_split_tensor split_wv;
    llama_split_tensor split_wo;
    llama_split_tensor split_wqkv;
    llama_split_tensor split_wqk;
    llama_split_tensor split_wkv;
    llama_split_tensor split_bq;
    llama_split_tensor split_bk;
    llama_split_tensor split_bv;
    llama_split_tensor split_bo;
    llama_split_tensor split_bqkv;
    llama_split_tensor split_bqk;
    llama_split_tensor split_bkv;
    llama_split_tensor split_q_norm;
    llama_split_tensor split_k_norm;
    llama_split_tensor split_sinks;
    llama_split_tensor split_wqkv_gate;

    // MLA per-device shards (-sm graph for DEEPSEEK2/DEEPSEEK4/GLM_DSA/MISTRAL4).
    llama_split_tensor split_wq_a;
    llama_split_tensor split_wq_b;
    llama_split_tensor split_wkv_a_mqa;
    llama_split_tensor split_wk_b;
    llama_split_tensor split_wk_b_pp;
    llama_split_tensor split_wv_b;
    llama_split_tensor split_attn_q_a_norm;
    llama_split_tensor split_attn_kv_a_norm;

    llama_split_tensor split_ssm_wqkv;
    llama_split_tensor split_ssm_wqkv_gate;
    llama_split_tensor split_ssm_in;
    llama_split_tensor split_ssm_conv1d;
    llama_split_tensor split_ssm_conv1d_q;
    llama_split_tensor split_ssm_conv1d_k;
    llama_split_tensor split_ssm_conv1d_v;
    llama_split_tensor split_ssm_dt;
    llama_split_tensor split_ssm_a;
    llama_split_tensor split_ssm_beta_alpha;
    llama_split_tensor split_ssm_beta;
    llama_split_tensor split_ssm_alpha;
    llama_split_tensor split_ssm_f_a;
    llama_split_tensor split_ssm_g_a;
    llama_split_tensor split_ssm_norm;
    llama_split_tensor split_ssm_out;

    // relative position bias
    struct ggml_tensor * attn_rel_b = nullptr;
    struct ggml_tensor * attn_rel_b_enc = nullptr;
    struct ggml_tensor * attn_rel_b_cross = nullptr;

    // normalization
    struct ggml_tensor * ffn_norm = nullptr;
    struct ggml_tensor * ffn_norm_b = nullptr;
    struct ggml_tensor * ffn_post_norm = nullptr;
    struct ggml_tensor * layer_out_norm = nullptr;
    struct ggml_tensor * layer_out_norm_b = nullptr;
    struct ggml_tensor * ffn_norm_exps = nullptr;
    struct ggml_tensor * ffn_norm_enc = nullptr;
    struct ggml_tensor * ffn_res_query = nullptr;
    struct ggml_tensor * ffn_post_conv = nullptr;

    // ff
    struct ggml_tensor * ffn_gate = nullptr; // w1
    struct ggml_tensor * ffn_down = nullptr; // w2
    struct ggml_tensor * ffn_up = nullptr;   // w3
    struct ggml_tensor * ffn_gate_enc = nullptr;
    struct ggml_tensor * ffn_down_enc = nullptr;
    struct ggml_tensor * ffn_up_enc = nullptr;

    llama_split_tensor split_ffn_up;
    llama_split_tensor split_ffn_gate;
    llama_split_tensor split_ffn_down;
    llama_split_tensor split_ffn_norm;
    llama_split_tensor split_ffn_up_gate;
    llama_split_tensor split_ffn_post_norm;
    llama_split_tensor split_ffn_post_norm_1;
    llama_split_tensor split_ffn_post_norm_2;
    llama_split_tensor split_ffn_pre_norm_2;

    // ff MoE
    struct ggml_tensor * ffn_gate_inp = nullptr;
    struct ggml_tensor * ffn_gate_exps = nullptr;
    struct ggml_tensor * ffn_down_exps = nullptr;
    struct ggml_tensor * ffn_up_exps  = nullptr;
    struct ggml_tensor * ffn_up_gate_exps  = nullptr;

    llama_split_tensor split_ffn_gate_inp;
    llama_split_tensor split_ffn_up_exps;
    llama_split_tensor split_ffn_gate_exps;
    llama_split_tensor split_ffn_down_exps;
    llama_split_tensor split_ffn_up_gate_exps;

    // ff MoE bias
    struct ggml_tensor * ffn_gate_inp_b = nullptr;
    struct ggml_tensor * ffn_gate_exps_b = nullptr;
    struct ggml_tensor * ffn_down_exps_b = nullptr;
    struct ggml_tensor * ffn_up_exps_b = nullptr;
    struct ggml_tensor * ffn_up_gate_exps_b = nullptr;
    struct ggml_tensor * ffn_gate_exps_b_dup = nullptr;
    struct ggml_tensor * ffn_down_exps_b_dup = nullptr;
    struct ggml_tensor * ffn_up_exps_b_dup = nullptr;
    struct ggml_tensor * ffn_down_exps_s = nullptr;

    // ff shared expert (shexp)
    struct ggml_tensor * ffn_gate_inp_shexp = nullptr;
    struct ggml_tensor * ffn_gate_shexp = nullptr;
    struct ggml_tensor * ffn_down_shexp = nullptr;
    struct ggml_tensor * ffn_up_shexp = nullptr;
    struct ggml_tensor * ffn_effort_steer = nullptr; // optional reasoning-effort steering vector
    struct ggml_tensor * ffn_latent_down = nullptr;
    struct ggml_tensor * ffn_latent_up = nullptr;

    // K2 Horizon MoVA
    struct ggml_tensor * attn_v_gate   = nullptr;
    struct ggml_tensor * attn_v_gate_b = nullptr;
    struct ggml_tensor * attn_v_exps   = nullptr;

    llama_split_tensor split_ffn_up_shexp;
    llama_split_tensor split_ffn_gate_shexp;
    llama_split_tensor split_ffn_down_shexp;
    llama_split_tensor split_ffn_gate_inp_shexp;

    llama_split_tensor split_ffn_gate_inp_b;
    llama_split_tensor split_ffn_gate_exps_b;
    llama_split_tensor split_ffn_down_exps_b;
    llama_split_tensor split_ffn_up_exps_b;
    llama_split_tensor split_ffn_up_gate_exps_b;
    llama_split_tensor split_ffn_down_exps_s;
    llama_split_tensor split_ffn_gate_inp_s;

    // ff bias
    struct ggml_tensor * ffn_gate_b = nullptr;
    struct ggml_tensor * ffn_down_b = nullptr; // b2
    struct ggml_tensor * ffn_up_b   = nullptr; // b3
    struct ggml_tensor * ffn_act = nullptr;
    struct ggml_tensor * ffn_exp_probs_b = nullptr;
    struct ggml_tensor * ffn_exp_probs_b_vl = nullptr;
    struct ggml_tensor * ffn_gate_tid2eid = nullptr;

    struct ggml_tensor * loop_msg_query = nullptr;
    // two-site cross-pass adapter: attention and FFN gates
    struct ggml_tensor * loop_attn_ctrl_down   = nullptr;
    struct ggml_tensor * loop_attn_ctrl_forget = nullptr;
    struct ggml_tensor * loop_attn_ctrl_gain   = nullptr;
    struct ggml_tensor * loop_ffn_ctrl_down    = nullptr;
    struct ggml_tensor * loop_ffn_ctrl_forget  = nullptr;
    struct ggml_tensor * loop_ffn_ctrl_gain    = nullptr;
    std::array<struct ggml_tensor *, 4> loop_ctrl_down = {};
    std::array<struct ggml_tensor *, 4> loop_ctrl_forget = {};
    std::array<struct ggml_tensor *, 4> loop_ctrl_gain = {};

    llama_split_tensor split_ffn_gate_b;
    llama_split_tensor split_ffn_down_b;
    llama_split_tensor split_ffn_up_b;
    llama_split_tensor split_ffn_act;
    llama_split_tensor split_ffn_exp_probs_b;

    // misc
    struct ggml_tensor * per_layer_inp_gate;
    struct ggml_tensor * per_layer_proj;
    struct ggml_tensor * per_layer_post_norm;

    // mamba proj
    struct ggml_tensor * ssm_in = nullptr;
    struct ggml_tensor * ssm_x = nullptr;
    struct ggml_tensor * ssm_dt = nullptr;
    struct ggml_tensor * ssm_out = nullptr;
    struct ggml_tensor * ssm_norm = nullptr;
    struct ggml_tensor * ssm_beta_alpha = nullptr;
    struct ggml_tensor * ssm_alpha = nullptr;
    struct ggml_tensor * ssm_beta = nullptr;
    struct ggml_tensor * ssm_rda = nullptr; // Raon-1: write gate offset
    struct ggml_tensor * ssm_f_a = nullptr;
    struct ggml_tensor * ssm_g = nullptr; // Raon-1: full-rank output gate
    struct ggml_tensor * ssm_g_a = nullptr;
    // GLM-5.3-Flash (kimi-k3) low-rank KDA parameterization: f = f_b(f_a(x)), g = g_b(g_a(x))
    struct ggml_tensor * ssm_f_b = nullptr;
    struct ggml_tensor * ssm_g_b = nullptr;

    // mamba
    struct ggml_tensor * ssm_conv1d = nullptr;
    struct ggml_tensor * ssm_conv1d_q = nullptr;
    struct ggml_tensor * ssm_conv1d_k = nullptr;
    struct ggml_tensor * ssm_conv1d_v = nullptr;
    struct ggml_tensor * ssm_a = nullptr;
    struct ggml_tensor * ssm_d = nullptr;

    // mamba bias
    struct ggml_tensor * ssm_conv1d_b = nullptr;
    struct ggml_tensor * ssm_dt_b = nullptr;

    struct ggml_tensor * ssm_o_norm      = nullptr;
    struct ggml_tensor * attn_res_score  = nullptr;
    struct ggml_tensor * ffn_res_score   = nullptr;
    struct ggml_tensor * ffn_routed_up   = nullptr;
    struct ggml_tensor * ffn_routed_down = nullptr;
    struct ggml_tensor * ffn_routed_norm = nullptr;

    struct ggml_tensor * hc_attn_read = nullptr;
    struct ggml_tensor * hc_attn_mix = nullptr;
    struct ggml_tensor * hc_attn_write = nullptr;
    struct ggml_tensor * hc_ffn_read = nullptr;
    struct ggml_tensor * hc_ffn_mix = nullptr;
    struct ggml_tensor * hc_ffn_write = nullptr;
    struct ggml_tensor * hc_moe_read = nullptr;
    struct ggml_tensor * ffn_pre_exp_norm = nullptr;

    // DSA (deepseek sparse attention)
    struct ggml_tensor * indexer_k_norm   = nullptr;
    struct ggml_tensor * indexer_k_norm_b = nullptr;
    struct ggml_tensor * indexer_proj     = nullptr;
    struct ggml_tensor * indexer_attn_k   = nullptr;
    struct ggml_tensor * indexer_attn_q_b = nullptr; // note: for lora a/b, not bias
    struct ggml_tensor * indexer_comp_wkv   = nullptr;
    struct ggml_tensor * indexer_comp_wgate = nullptr;
    struct ggml_tensor * indexer_comp_ape   = nullptr;
    struct ggml_tensor * indexer_comp_norm  = nullptr;
    struct ggml_tensor * attn_kv_norm       = nullptr;
    struct ggml_tensor * hc_attn_base     = nullptr;
    struct ggml_tensor * hc_attn_fn       = nullptr;
    struct ggml_tensor * hc_attn_scale    = nullptr;
    struct ggml_tensor * hc_attn_chart    = nullptr; // Raon-1 nano: folded mHC selector
    struct ggml_tensor * hc_ffn_base      = nullptr;
    struct ggml_tensor * hc_ffn_fn        = nullptr;
    struct ggml_tensor * hc_ffn_scale     = nullptr;
    struct ggml_tensor * hc_ffn_chart     = nullptr; // Raon-1 nano: folded mHC selector

    // qwen4exp low-rank hyper-connections
    struct ggml_tensor * hc_attn_norm     = nullptr;
    struct ggml_tensor * hc_attn_down     = nullptr;
    struct ggml_tensor * hc_attn_up       = nullptr;
    struct ggml_tensor * hc_attn_inject   = nullptr;
    struct ggml_tensor * hc_ffn_norm      = nullptr;
    struct ggml_tensor * hc_ffn_down      = nullptr;
    struct ggml_tensor * hc_ffn_up        = nullptr;
    struct ggml_tensor * hc_ffn_inject    = nullptr;

    // qwen4exp QSA indexer
    struct ggml_tensor * indexer_q_proj   = nullptr;
    struct ggml_tensor * indexer_k_proj   = nullptr;
    struct ggml_tensor * indexer_q_norm   = nullptr;
    struct ggml_tensor * indexer_q_norm_b = nullptr;

    // qwen4exp per-layer n-gram embedding (PLE); present on ple layers only
    struct ggml_tensor * ple_key          = nullptr;
    struct ggml_tensor * ple_value        = nullptr;
    struct ggml_tensor * ple_norm_key     = nullptr;
    struct ggml_tensor * ple_norm_query   = nullptr;
    struct ggml_tensor * ple_norm_conv    = nullptr;
    struct ggml_tensor * ple_conv1d       = nullptr;
    struct ggml_tensor * attn_comp_wkv     = nullptr;
    struct ggml_tensor * attn_comp_wgate   = nullptr;
    struct ggml_tensor * attn_comp_ape     = nullptr;
    struct ggml_tensor * attn_comp_norm    = nullptr;

    // n-gram keyed table, a few rows read per token. Only ever touched through get_rows,
    // so it must never be copied, repacked or offloaded.
    struct ggml_tensor * engram_embd = nullptr;
    struct ggml_tensor * engram_k    = nullptr;
    struct ggml_tensor * engram_q    = nullptr;
    struct ggml_tensor * engram_wkv  = nullptr;
    // engram_q * engram_k, where a file stores their elementwise product (unsloth's ple.* layout);
    // the score q.k only ever sees the product, so the graph applies it to the query side alone
    struct ggml_tensor * engram_gate = nullptr;

    // long rope factors
    struct ggml_tensor * rope_long  = nullptr;
    struct ggml_tensor * rope_short = nullptr;
    struct ggml_tensor * rope_freqs = nullptr;

    llama_split_tensor split_rope_freqs;

    // bitnet scale
    struct ggml_tensor * wq_scale = nullptr;
    struct ggml_tensor * wk_scale = nullptr;
    struct ggml_tensor * wv_scale = nullptr;
    struct ggml_tensor * wo_scale = nullptr;
    struct ggml_tensor * ffn_gate_scale = nullptr;
    struct ggml_tensor * ffn_up_scale = nullptr;
    struct ggml_tensor * ffn_down_scale = nullptr;
    struct ggml_tensor * out_scale = nullptr; // gemma4 layer output scale

    // Dory (looped nGPT): learned per-channel scales and residual interpolation rates;
    // attn_qk_scale / attn_gate_scale carry the folded constant nGPT rescale (F32) after load
    struct ggml_tensor * attn_qk_scale    = nullptr; // sqk' = (sqk * sqk_scale)^2
    struct ggml_tensor * attn_gate_scale  = nullptr; // s_gate' = (s_gate * s_gate_scale)^2
    struct ggml_tensor * attn_resid_alpha = nullptr;
    struct ggml_tensor * ffn_resid_alpha  = nullptr;

    // Dory 2.0: vectors computed for this layer slot; the last four belong to the first slot of a loop
    struct ggml_tensor * loop_adapter_down   = nullptr;
    struct ggml_tensor * loop_adapter_up     = nullptr;
    struct ggml_tensor * loop_branch_scale   = nullptr;
    struct ggml_tensor * loop_adapter_scale  = nullptr;
    struct ggml_tensor * loop_entry_norm     = nullptr;
    struct ggml_tensor * loop_entry_norm_b   = nullptr;
    struct ggml_tensor * loop_input_scale    = nullptr;
    struct ggml_tensor * loop_state_rate     = nullptr;

    llama_split_tensor split_out_scale;

    struct llama_layer_nextn nextn;

    // openPangu-2.0: MoME causal convs + learned static param sink + mHC + block post-norm
    struct ggml_tensor * qa_conv          = nullptr;
    struct ggml_tensor * kv_conv          = nullptr; // compresskv_conv
    struct ggml_tensor * o_conv           = nullptr;
    struct ggml_tensor * param_sink_kv    = nullptr;
    struct ggml_tensor * param_sink_k_pe  = nullptr;
    struct ggml_tensor * param_sink_blk   = nullptr;
    struct ggml_tensor * param_sink_lat_t = nullptr;
    struct ggml_tensor * block_post_norm  = nullptr;
    struct ggml_tensor * mhc_attn_phi     = nullptr;
    struct ggml_tensor * mhc_attn_alpha   = nullptr;
    struct ggml_tensor * mhc_attn_beta    = nullptr;
    struct ggml_tensor * mhc_attn_gamma   = nullptr;
    struct ggml_tensor * mhc_mlp_phi      = nullptr;
    struct ggml_tensor * mhc_mlp_alpha    = nullptr;
    struct ggml_tensor * mhc_mlp_beta     = nullptr;
    struct ggml_tensor * mhc_mlp_gamma    = nullptr;
    struct ggml_tensor * mhc_attn_w       = nullptr;
    struct ggml_tensor * mhc_attn_b       = nullptr;
    struct ggml_tensor * mhc_ffn_w        = nullptr;
    struct ggml_tensor * mhc_ffn_b        = nullptr;

    // shared_ptr so a looped model can alias the layers.
    std::shared_ptr<ggml_tensor> computed_wk_b;
    std::shared_ptr<ggml_tensor> computed_wk_b_pp;
    std::shared_ptr<ggml_tensor> computed_wv_b;
    std::shared_ptr<ggml_tensor> computed_wkv_b;
    std::shared_ptr<ggml_tensor> computed_param_sink_blk;
    std::shared_ptr<ggml_tensor> computed_param_sink_lat_t;

    // Per-device replicas of computed wk_b/wv_b (-sm graph). Buffers owned via model.bufs.
    std::vector<std::shared_ptr<ggml_tensor>> computed_wk_b_replicas;
    std::vector<std::shared_ptr<ggml_tensor>> computed_wk_b_pp_replicas;
    std::vector<std::shared_ptr<ggml_tensor>> computed_wv_b_replicas;
};

struct llama_lora_adapter;

struct rpc_device {
    std::string endpoint;
    uint32_t device;
};

struct llama_cparams;

// Prism ternary activation-side Hadamard transform
struct llama_hadamard_transform {
    struct ggml_tensor * signs = nullptr; // [ne0]
    int64_t block_size = 0;               // Hadamard block size, applied with ggml_hadamard
    int64_t perm_hd  = 1;                 // GDN v-grouped reshape (head dim)
    int64_t perm_nk  = 1;                 // GDN v-grouped reshape (n groups)
    int64_t perm_rep = 1;                 // GDN v-grouped reshape (repeat count)
    bool operator==(const llama_hadamard_transform & other) const {
        return block_size == other.block_size && perm_hd == other.perm_hd && perm_nk == other.perm_nk && perm_rep == other.perm_rep
            && signs == other.signs;
    }
};

struct llama_model {
    e_model     type  = MODEL_UNKNOWN;
    llm_arch    arch  = LLM_ARCH_UNKNOWN;
    llama_ftype ftype = LLAMA_FTYPE_ALL_F32;

    std::string name = "n/a";

    llama_hparams hparams = {};
    llama_vocab   vocab;

    struct nt_exact {
        ggml_tensor * cols = nullptr;
        ggml_tensor * vals = nullptr;
        llama_split_tensor split_cols;
        llama_split_tensor split_vals;
    };
    std::unordered_map<const struct ggml_tensor *, nt_exact> nt_exact_map;
    const nt_exact * nt_exact_cols(const struct ggml_tensor * t) const {
        if (!t || nt_exact_map.empty()) return nullptr;
        while (t->view_src && t->view_offs == 0 && ggml_are_same_shape(t, t->view_src)) t = t->view_src;
        auto it = nt_exact_map.find(t);
        return it == nt_exact_map.end() ? nullptr : &it->second;
    }

    // Prism ternary Hadamard rotations, keyed by GGUF weight name (empty for other models)
    std::unordered_map<std::string, llama_hadamard_transform> hadamard_map;
    const llama_hadamard_transform * hadamard_rotation(const struct ggml_tensor * t) const;

    struct ggml_tensor * tok_embd = nullptr;
    struct ggml_tensor * type_embd;
    struct ggml_tensor * pos_embd;
    struct ggml_tensor * tok_norm = nullptr;
    struct ggml_tensor * tok_norm_b;

    struct ggml_tensor * tok_embd_per_layer = nullptr;
    struct ggml_tensor * per_layer_model_proj = nullptr;
    struct ggml_tensor * per_layer_proj_norm = nullptr;

    struct ggml_tensor * mtp_pre_proj = nullptr;
    struct ggml_tensor * mtp_post_proj = nullptr;
    struct ggml_tensor * mtp_token_ordering = nullptr;
    struct ggml_tensor * mtp_centroids = nullptr;
    struct ggml_tensor * dflash_fc = nullptr;
    struct ggml_tensor * dflash_hidden_norm = nullptr;
    struct ggml_tensor * dflash_selector_prev = nullptr;
    struct ggml_tensor * dflash_selector_next = nullptr;
    struct ggml_tensor * dflash_selector_hidden = nullptr;
    std::vector<struct ggml_tensor *> dflash_aux_hidden_norms;
    struct ggml_tensor * dspark_markov_w1 = nullptr;
    struct ggml_tensor * dspark_markov_w2 = nullptr;
    struct ggml_tensor * dspark_conf_proj = nullptr;
    struct ggml_tensor * dspark_conf_proj_b = nullptr;

    struct ggml_tensor * output_norm;
    struct ggml_tensor * hc_head_read = nullptr;
    struct ggml_tensor * output_res_score;
    struct ggml_tensor * output_norm_b;
    struct ggml_tensor * output;
    struct ggml_tensor * output_b;
    struct ggml_tensor * output_s = nullptr; // Dory: raw per-vocab logit scale
    struct ggml_tensor * state_update = nullptr;
    struct ggml_tensor * state_update_b = nullptr;
    struct ggml_tensor * output_res_query = nullptr;
    struct ggml_tensor * loop_res_query = nullptr;
    struct ggml_tensor * loop_kv_res_query = nullptr;
    struct ggml_tensor * output_norm_enc;
    struct ggml_tensor * output_mtp = nullptr;
    struct ggml_tensor * hc_head_base = nullptr;
    struct ggml_tensor * hc_head_fn = nullptr;
    struct ggml_tensor * hc_head_scale = nullptr;

    // engram hash constants, indexed [engram layer][ngram] and [engram layer][(ngram-1)*n_head
    // + head]. They index straight into engram_embd, so the loader validates their counts.
    std::vector<uint64_t> engram_multipliers;
    std::vector<uint64_t> engram_primes;
    std::vector<uint64_t> engram_offsets;
    std::vector<uint32_t> engram_token_map;
    uint32_t              engram_pad_id = 0;
    // unsloth's DeepSeek-V4.1 GGUFs: ple.* metadata, one shared per_layer_token_embd table whose
    // bucket offsets run on across the engram layers, and a fused engram_gate per layer
    bool                  engram_ple_layout = false;

    // qwen4exp: final low-rank hyper-connection mix, plus the n-gram embedding table
    struct ggml_tensor * hc_head_norm = nullptr;
    struct ggml_tensor * hc_head_down = nullptr;
    struct ggml_tensor * hc_head_up   = nullptr;

    // openPangu-2.0: global mHC stream-merge module (non-block)
    struct ggml_tensor * mhc_merge_phi   = nullptr;
    struct ggml_tensor * mhc_merge_alpha = nullptr;
    struct ggml_tensor * mhc_merge_beta  = nullptr;
    struct ggml_tensor * mhc_merge_gamma = nullptr;

    std::unique_ptr<ggml_tensor> output_mtp_ptr;

    // Device-local DFlash IO copies for cross-buffer sharing.
    std::unique_ptr<ggml_tensor> dflash_tok_embd_ptr;
    std::unique_ptr<ggml_tensor> dflash_output_ptr;
    std::unique_ptr<ggml_tensor> dflash_output_mtp_ptr;

    std::unique_ptr<ggml_tensor> qwen4exp_tok_embd_ptr;
    std::unique_ptr<ggml_tensor> qwen4exp_output_ptr;

    llama_split_tensor split_output;
    llama_split_tensor split_output_norm;

    std::vector<llama_layer> layers;

    // Optional reasoning-effort steering levels (Raon-1 mini final).
    std::vector<int32_t>     reasoning_effort_layers;
    std::vector<std::string> reasoning_effort_names;
    std::vector<float>       reasoning_effort_alphas;
    std::string              reasoning_effort_default;
    float                    reasoning_effort_default_alpha = 0.0f;

    bool has_reasoning_effort_steering() const {
        return !reasoning_effort_layers.empty() && !reasoning_effort_names.empty() &&
               reasoning_effort_names.size() == reasoning_effort_alphas.size();
    }

    llama_split_mode split_mode;
    int main_gpu;
    int max_gpu = 0; // max. number of GPUs to use per layer for aplit mode "graph"
    int n_gpu_layers;

    bool mtp; // use mtp if is supported by the Model
    bool use_loop_draft = false;
    std::unique_ptr<llama_model> loop_draft; // drafts for this model with one loop, borrows its weights
    bool dsa = false; // load the MiniMax-M3 indexer
    bool swa_compress = false; // value the cache-size fit was computed with
    bool fit = false;

    std::vector<rpc_device> rpc_servers;
    std::vector<int32_t> devices;
    std::vector<int32_t> default_layer_device;
    std::vector<float>   aux_buffer;

    // gguf metadata
    std::unordered_map<std::string, std::string> gguf_kv;

    // layer -> buffer type mapping
    struct layer_buft {
        layer_buft() : buft_matrix(nullptr), buft(nullptr) {}
        layer_buft(ggml_backend_buffer_type_t matrix) : buft_matrix(matrix), buft(matrix) {}
        layer_buft(ggml_backend_buffer_type_t matrix, ggml_backend_buffer_type_t other) : buft_matrix(matrix), buft(other) {}

        ggml_backend_buffer_type_t buft_matrix; // matrices only - used by split buffers and backends that support only matrix multiplication
        ggml_backend_buffer_type_t buft;        // everything else
    };

    layer_buft buft_input;
    layer_buft buft_output;
    std::vector<layer_buft> buft_layer;

    // contexts where the model tensors metadata is stored
    std::vector<struct ggml_context *> ctxs;

    // the model memory buffers for the tensor data
    std::vector<ggml_backend_buffer_t> bufs;

#ifdef GGML_NUMA_SHARD
    // --numa shard: per-node copies of each host weight buffer. node_base[0] is the original buffer (tensors copied
    // in full), node_base[1] node 1's copy; shard0 is node 0's copy of its own rows of the sharded weights.
    struct numa_copy_buffer {
        ggml_backend_buffer_t buf;
        size_t size;
        std::vector<void *> node_base;
        void * shard0 = nullptr;
    };
    mutable std::vector<numa_copy_buffer> numa_copy_bufs;
    // --numa shard: released, inaccessible ranges of the original weight buffers (restored before freeing)
    mutable std::vector<std::pair<void *, size_t>> numa_shard_protected;

#endif
    // model memory mapped files
    llama_mmaps mappings;

    // objects representing data potentially being locked in memory
    llama_mlocks mlock_bufs;
    llama_mlocks mlock_mmaps;

    // for quantize-stats only
    std::vector<std::pair<std::string, struct ggml_tensor *>> tensors_by_name;

    int64_t t_load_us = 0;
    int64_t t_start_us = 0;

    // keep track of loaded lora adapters
    std::set<llama_lora_adapter *> lora_adapters;

    bool tensor_overrides;

    // Set by llm_apply_khad_pretransform once H is folded into wv_b/kv_b_pp.
    bool khad_pretransformed = false;
    bool defer_ple_copies = false;

    bool up_gate_repacked = false;

    ~llama_model();

    size_t max_nodes(int n_tokens) const {
        auto n_tensors = tensors_by_name.size();
        if (split_mode == LLAMA_SPLIT_MODE_GRAPH && !devices.empty()) n_tensors *= devices.size();
        if (arch == LLM_ARCH_KIMI_K3) {
            return std::max<size_t>(n_tokens * 160, 64u * n_tensors);
        }
        if (arch == LLM_ARCH_QWEN3NEXT || arch == LLM_ARCH_QWEN35MOE || arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_GLM5NEXT) {
            return std::max<size_t>(n_tokens * 40, 32u * n_tensors);
        }
        if (arch == LLM_ARCH_XING4_0 || arch == LLM_ARCH_RAON1 || arch == LLM_ARCH_RAON1_NANO) {
            // heavy 4-stream mHC + PLE graph
            return std::max<size_t>(n_tokens * 160, 64u * n_tensors);
        }
        //return std::max<size_t>(1024, 8*n_tensors);
        return 65536;
    }

    bool has_tensor_overrides() const {
        return tensor_overrides;
    }

    bool is_mla_model() const {
        switch (arch) {
            case LLM_ARCH_DEEPSEEK2:
            case LLM_ARCH_GLM_DSA:
            case LLM_ARCH_MISTRAL4:
            case LLM_ARCH_BAILINGMOE3:
            case LLM_ARCH_GLM5NEXT:
            case LLM_ARCH_RAON1:
            case LLM_ARCH_RAON1_NANO:
            case LLM_ARCH_XING4_0:
            case LLM_ARCH_KIMI_K3:
                return true;
            default:
                return false;
        }
    }

    float swiglu_limit(uint32_t il, bool shared) const {
        if (arch != LLM_ARCH_STEP35 && arch != LLM_ARCH_BAILINGMOE3 && !llm_arch_is_dsv4(arch) && arch != LLM_ARCH_GLM5NEXT && arch != LLM_ARCH_MAPLE && arch != LLM_ARCH_RICURSIVE && !hparams.dflash_dsv4) {
            return 0.0f;
        }
        return shared ? hparams.swiglu_limits_shared[il] : hparams.swiglu_limits[il];
    }

    // a compacted sliding-window cache needs the graph to build its KQ mask over the compacted
    // layout, and the compacted mask keys on position alone, so it requires a single sequence
    bool supports_dflash_swa_compress() const {
        if (!llm_arch_is_dflash_family(arch) || hparams.n_swa == 0 || hparams.n_layer == 0) {
            return false;
        }
        for (uint32_t il = 0; il < hparams.n_layer; ++il) {
            if (!hparams.swa_layers[il]) {
                return false;
            }
        }
        return true;
    }

    int32_t dflash_swa_compress_cross_ctx(int32_t logical_cross_ctx, bool enabled) const {
        const int32_t safe_cross_ctx = std::max<int32_t>(1, logical_cross_ctx);
        return enabled && supports_dflash_swa_compress()
                ? std::min<int32_t>(safe_cross_ctx, (int32_t) hparams.n_swa)
                : safe_cross_ctx;
    }

    bool supports_swa_compress() const {
        return arch == LLM_ARCH_OPENPANGU || llm_arch_is_dsv4(arch)
            || arch == LLM_ARCH_LAGUNA    || arch == LLM_ARCH_GEMMA4
            || arch == LLM_ARCH_MAPLE
            || arch == LLM_ARCH_SPARK2_5
            || arch == LLM_ARCH_LFM3
            || arch == LLM_ARCH_MAPLE     || arch == LLM_ARCH_FLINT
            || arch == LLM_ARCH_RICURSIVE
            || arch == LLM_ARCH_INKLING2_LOOP
            || arch == LLM_ARCH_DORY
            || arch == LLM_ARCH_MUSE_GLIMMER
            || supports_dflash_swa_compress() ;
    }

    static inline int hadamard_size(int head_size) {
        if ((head_size & ~(head_size - 1)) == head_size) return head_size;
        // Note: we do not include 32 as an option because the CUDA Hadamard implementation
        //       does not currently handle a block size of 32.
        for (int i = 512; i >= 64; i >>= 1) {
            if (head_size % i == 0) return i;
        }
        return 0;
    }

    inline int hadamard_size_k(int il) const {
        if (is_mla_model()) return 64;
        return hadamard_size(hparams.n_embd_head_k(il));
    }

    inline int hadamard_size_v(int il) const {
        if (is_mla_model()) return 64;
        return hadamard_size(hparams.n_embd_head_v(il));
    }

    size_t cache_size(int il, ggml_type type_k, ggml_type type_v, ggml_type idx_type_k, uint32_t kv_size, int mla_attn, int n_seq_max, bool flash_attn,
                      bool swa_compress = false, uint32_t n_ubatch = 0) const;

    void set_tensor_overrides(const llama_model_params& params);

    int device_count() const;
    ggml_backend_buffer_type_t default_buffer_type_offload(int device) const;

    std::vector<float> splits;
    ggml_backend_buffer_type_t split_buft = nullptr;

    std::unique_ptr<reload_info> reload;
    bool fp8_w8a8 = false;
};

// Recompute the load-time-derived combined wkv_b (computed_wkv_b) of layer il
// from the current wk_b/wv_b tensor data (hot-swap support). Defined in
// llama.cpp next to llm_prepare_mla.
bool llm_refresh_computed_wkv_b(llama_model & model, int il);

struct llama_lora_weight {
    struct ggml_tensor * a = nullptr;
    struct ggml_tensor * b = nullptr;
    llama_lora_weight() = default;
    llama_lora_weight(struct ggml_tensor * a, struct ggml_tensor * b): a(a), b(b) {}
};

struct llama_lora_adapter {
    llama_model * base_model;
    // map tensor name to lora_a_b
    std::unordered_map<std::string, struct llama_lora_weight> ab_map;
    std::vector<struct ggml_context *> ctxs;
    std::vector<ggml_backend_buffer_t> bufs;

    float alpha;

    llama_lora_adapter(struct llama_model * base_model): base_model(base_model) {
        base_model->lora_adapters.insert(this);
    }

    llama_lora_weight * get_weight(struct ggml_tensor * w) {
        std::string name(w->name);
        auto pos = ab_map.find(name);
        if (ab_map.find(name) != ab_map.end()) {
            return &pos->second;
        }
        return nullptr;
    }

    ~llama_lora_adapter() {
        for (struct ggml_context * ctx : ctxs) {
            ggml_free(ctx);
        }
        for (ggml_backend_buffer_t buf : bufs) {
            ggml_backend_buffer_free(buf);
        }
        auto pos = base_model->lora_adapters.find(this);
        if (pos != base_model->lora_adapters.end()) {
            base_model->lora_adapters.erase(pos);
        }
    }
};

// helper to handle gguf constants
// usage:
//
//   const auto tn = LLM_TN(LLM_ARCH_LLAMA);
//
//   std::string name = tn(LLM_TENSOR_OUTPUT);                     -> "output"
//   std::string name = tn(LLM_TENSOR_TOKEN_EMBD, "bias");         -> "token_embd.bias"
//   std::string name = tn(LLM_TENSOR_ATTN_NORM, "weight", 3);     -> "blk.3.attn_norm.weight"
//
struct LLM_TN {
    LLM_TN(llm_arch arch) : arch(arch) {}

    llm_arch arch;

    std::string operator()(llm_tensor tensor) const;

    std::string operator()(llm_tensor tensor, const std::string & suffix) const;

    std::string operator()(llm_tensor tensor, int bid) const;

    std::string operator()(llm_tensor tensor, const std::string & suffix, int bid) const;

    std::string operator()(llm_tensor tensor, const std::string & suffix, int bid, int xid) const;
};

std::string llama_model_ftype_name(llama_ftype ftype);

const char * llama_model_type_name(e_model type);
