#include "../llama-build-context.h"
#include "../llama-context.h"
#include "../llama-model.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

static ggml_tensor * glm_loop_mrope_deinterleave(ggml_context * ctx, ggml_tensor * x) {
    const int64_t n_rot = x->ne[0], n_head = x->ne[1], n_tokens = x->ne[2];
    x = ggml_cont(ctx, x);
    x = ggml_reshape_4d(ctx, x, 2, n_rot / 2, n_head, n_tokens);
    x = ggml_cont(ctx, ggml_permute(ctx, x, 1, 0, 2, 3));
    return ggml_reshape_3d(ctx, x, n_rot, n_head, n_tokens);
}

ggml_tensor * llm_build_context::build_glm_loop_layer_attention(
        ggml_cgraph * gf, int il, ggml_tensor * inpL,
        ggml_tensor * KQ_mask, ggml_tensor * inp_pos,
        float kq_scale, float attn_factor_scaled, bool use_f32_attn_precision,
        ggml_tensor * prev_topk, int prefix_il, ggml_tensor * prefix_topk,
        ggml_tensor * window_mask, bool is_cycle1, ggml_tensor ** out_topk) {
    const auto & layer = model.layers[il];
    const int64_t n_embd_head_qk_rope = hparams.n_rot;
    const int64_t kv_lora_rank = hparams.n_lora_kv;
    const int64_t n_embd_head_k = hparams.n_embd_head_k_mla_impl ? hparams.n_embd_head_k_mla() : hparams.n_embd_head_k(il);
    const int64_t n_embd_head_v = hparams.n_embd_head_v_mla_impl ? hparams.n_embd_head_v_mla() : hparams.n_embd_head_v(il);
    const int64_t n_embd_head_qk_nope = n_embd_head_k - hparams.n_rot;
    const int64_t n_head = hparams.n_head(il);
    const int n_top_k = dsa_n_top_k(lctx);

    ggml_tensor * cur = llm_build_norm(ctx0, inpL, hparams, layer.attn_norm, NULL, LLM_NORM_RMS, cb, il);
    cb(cur, "attn_norm", il);

    ggml_tensor * q = llm_build_mm(model, ctx0, layer.wq_a, cur);
    cb(q, "q", il);
    ggml_tensor * kv_rope_compressed = llm_build_mm(model, ctx0, layer.wkv_a_mqa, cur);
    cb(kv_rope_compressed, "kv_rope_compressed", il);
    ggml_build_forward_expand(gf, q);
    ggml_build_forward_expand(gf, kv_rope_compressed);
    q = llm_build_norm(ctx0, q, hparams, layer.attn_q_a_norm, NULL, LLM_NORM_RMS, cb, il);
    cb(q, "q", il);

    ggml_tensor * topk = prev_topk;
    if (!is_cycle1 && prefix_il < 0 && hparams.indexer_is_full[il]) {
        topk = build_deepseek2_dsa_indexer(gf, il, q, cur, KQ_mask, inp_pos);
    }
    if (out_topk) {
        *out_topk = topk;
    }

    q = llm_build_mm(model, ctx0, layer.wq_b, q);
    cb(q, "q", il);

    ggml_tensor * q_nope = ggml_view_3d(ctx0, q, n_embd_head_qk_nope, n_head, n_tokens,
            ggml_row_size(q->type, n_embd_head_k),
            ggml_row_size(q->type, n_embd_head_k * n_head), 0);
    ggml_tensor * q_rope = ggml_view_3d(ctx0, q, n_embd_head_qk_rope, n_head, n_tokens,
            ggml_row_size(q->type, n_embd_head_k),
            ggml_row_size(q->type, n_embd_head_k * n_head),
            ggml_row_size(q->type, n_embd_head_qk_nope));
    ggml_tensor * k_rope = ggml_view_3d(ctx0, kv_rope_compressed, n_embd_head_qk_rope, 1, n_tokens,
            kv_rope_compressed->nb[1], kv_rope_compressed->nb[1],
            ggml_row_size(kv_rope_compressed->type, kv_lora_rank));
    ggml_tensor * kv_compressed = ggml_view_2d(ctx0, kv_rope_compressed, kv_lora_rank, n_tokens,
            kv_rope_compressed->nb[1], 0);
    cb(q_nope, "q_nope", il);
    cb(q_rope, "q_rope", il);
    cb(k_rope, "k_rope", il);
    cb(kv_compressed, "kv_compressed", il);
    ggml_build_forward_expand(gf, q_rope);
    ggml_build_forward_expand(gf, k_rope);
    if (hparams.rope_type != LLAMA_ROPE_TYPE_NONE) {
        if (hparams.use_mrope()) {
            q_rope = glm_loop_mrope_deinterleave(ctx0, q_rope);
            k_rope = glm_loop_mrope_deinterleave(ctx0, k_rope);
            int sections[4];
            std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);
            q_rope = ggml_rope_multi(ctx0, q_rope, inp_pos, nullptr, n_embd_head_qk_rope, sections, rope_type,
                    n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor_scaled, beta_fast, beta_slow);
            k_rope = ggml_rope_multi(ctx0, k_rope, inp_pos, nullptr, n_embd_head_qk_rope, sections, rope_type,
                    n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor_scaled, beta_fast, beta_slow);
        } else {
            q_rope = ggml_rope_ext(ctx0, q_rope, inp_pos, nullptr, n_embd_head_qk_rope, rope_type,
                    n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor_scaled, beta_fast, beta_slow);
            k_rope = ggml_rope_ext(ctx0, k_rope, inp_pos, nullptr, n_embd_head_qk_rope, rope_type,
                    n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor_scaled, beta_fast, beta_slow);
        }
    }
    cb(q_rope, "q_rope", il);
    cb(k_rope, "k_rope", il);
    ggml_build_forward_expand(gf, q_rope);
    ggml_build_forward_expand(gf, k_rope);

    kv_compressed = llm_build_norm(ctx0, kv_compressed, hparams, layer.attn_kv_a_norm, NULL, LLM_NORM_RMS, cb, il);
    cb(kv_compressed, "kv_compressed", il);

    ggml_tensor * kvr = ggml_concat(ctx0, ggml_permute(ctx0, k_rope, 0, 2, 1, 3), kv_compressed, 0);
    cb(kvr, "kvr", il);
    const size_t row_size = ggml_row_size(kv_self.k_l[il]->type, kv_lora_rank + n_embd_head_qk_rope);
    ggml_tensor * kv_cache_view = ggml_view_2d(ctx0, kv_self.k_l[il], kv_self.k_l[il]->ne[0], n_tokens,
            row_size, row_size * kv_head);
    lctx.cache_copies[2*il+0].cpy  = ggml_cpy(ctx0, kvr, kv_cache_view);
    lctx.cache_copies[2*il+0].step = row_size;
    ggml_build_forward_expand(gf, lctx.cache_copies[2*il+0].cpy);

    ggml_tensor * kv_cache = ggml_view_2d(ctx0, kv_self.k_l[il],
            kv_lora_rank + n_embd_head_qk_rope, n_kv,
            ggml_row_size(kv_self.k_l[il]->type, kv_lora_rank + n_embd_head_qk_rope), 0);
    cb(kv_cache, "kv_cache", il);
    ggml_tensor * kv_cache_lora = ggml_view_2d(ctx0, kv_self.k_l[il],
            kv_lora_rank, n_kv,
            ggml_row_size(kv_self.k_l[il]->type, kv_lora_rank + n_embd_head_qk_rope),
            ggml_row_size(kv_self.k_l[il]->type, n_embd_head_qk_rope));
    cb(kv_cache_lora, "kv_cache_lora", il);

    ggml_tensor * k_attn = kv_cache;
    ggml_tensor * v_attn = kv_cache_lora;
    ggml_tensor * attn_mask = KQ_mask;
    int64_t n_kv_attn = n_kv;

    auto make_sparse_mask = [&](ggml_tensor * tk) -> ggml_tensor * {
        if (!tk) {
            return KQ_mask;
        }
        if (flash_attn) {
            return ggml_indexer_mask(ctx0, KQ_mask, tk);
        }
        return build_deepseek2_dsa_sparse_mask(tk, KQ_mask, n_top_k);
    };

    if (!is_cycle1) {
        attn_mask = make_sparse_mask(topk);
    } else {
        ggml_tensor * prefix_sparse = make_sparse_mask(prefix_topk);
        ggml_tensor * win = window_mask;
        if (!flash_attn) {
            win = ggml_view_2d(ctx0, win, n_kv, n_tokens, win->nb[1], 0);
        }
        ggml_tensor * combined = ggml_concat(ctx0, prefix_sparse, win, 0);
        cb(combined, "glm_loop_combined_mask", il);
        attn_mask = combined;
        ggml_tensor * k_pre = ggml_view_2d(ctx0, kv_self.k_l[prefix_il],
                kv_lora_rank + n_embd_head_qk_rope, n_kv,
                ggml_row_size(kv_self.k_l[prefix_il]->type, kv_lora_rank + n_embd_head_qk_rope), 0);
        ggml_tensor * v_pre = ggml_view_2d(ctx0, kv_self.k_l[prefix_il],
                kv_lora_rank, n_kv,
                ggml_row_size(kv_self.k_l[prefix_il]->type, kv_lora_rank + n_embd_head_qk_rope),
                ggml_row_size(kv_self.k_l[prefix_il]->type, n_embd_head_qk_rope));
        k_attn = ggml_concat(ctx0, k_pre, kv_cache, 1);
        v_attn = ggml_concat(ctx0, v_pre, kv_cache_lora, 1);
        cb(k_attn, "k_attn", il);
        cb(v_attn, "v_attn", il);
        n_kv_attn = 2 * n_kv;
    }

    ggml_tensor * wk_b = layer.wk_b;
    if (wk_b->ne[1] != kv_lora_rank) {
        wk_b = ggml_reshape_3d(ctx0, wk_b, n_embd_head_qk_nope, kv_lora_rank, n_head);
    }
    ggml_tensor * q_nope_p = ggml_permute(ctx0, q_nope, 0, 2, 1, 3);
    cb(q_nope_p, "q_nope_perm", il);
    ggml_tensor * q_nope2 = ggml_mul_mat(ctx0, wk_b, q_nope_p);
    cb(q_nope2, "q_nope2", il);
    ggml_tensor * q_rope_p = ggml_permute(ctx0, q_rope, 0, 2, 1, 3);
    cb(q_rope_p, "q_rope_perm", il);
    ggml_tensor * q_abs = ggml_concat(ctx0, q_rope_p, q_nope2, 0);
    cb(q_abs, "q_abs", il);

    ggml_tensor * kqv_compressed;
    if (flash_attn) {
        kqv_compressed = ggml_flash_attn_ext(ctx0, q_abs, k_attn, v_attn, attn_mask,
                kq_scale, hparams.f_max_alibi_bias, 0.f);
        cb(kqv_compressed, "kqv_compressed", il);
        if (use_f32_attn_precision) {
            ggml_flash_attn_ext_set_prec(kqv_compressed, GGML_PREC_F32);
        }
        kqv_compressed = ggml_permute(ctx0, kqv_compressed, 0, 2, 1, 3);
        cb(kqv_compressed, "kqv_compressed_perm", il);
    } else {
        ggml_tensor * kv_cache_trans = ggml_cont(ctx0, ggml_transpose(ctx0, v_attn));
        cb(kv_cache_trans, "kv_cache_trans", il);
        ggml_tensor * q_perm = ggml_permute(ctx0, q_abs, 0, 2, 1, 3);
        cb(q_perm, "q_perm", il);
        ggml_tensor * kq = ggml_mul_mat(ctx0, k_attn, q_perm);
        cb(kq, "kq", il);
        kq = ggml_cont(ctx0, ggml_permute(ctx0, kq, 0, 2, 1, 3));
        cb(kq, "kq_perm", il);
        kq = ggml_soft_max_ext(ctx0, kq, attn_mask, kq_scale, hparams.f_max_alibi_bias);
        cb(kq, "kq_soft_max_ext", il);
        kq = ggml_permute(ctx0, kq, 0, 2, 1, 3);
        cb(kq, "kq_soft_max_ext_perm", il);
        kqv_compressed = ggml_mul_mat(ctx0, kv_cache_trans, kq);
        cb(kqv_compressed, "kqv_compressed", il);
        kqv_compressed = ggml_permute(ctx0, kqv_compressed, 0, 2, 1, 3);
        cb(kqv_compressed, "kqv_compressed_perm", il);
    }

    ggml_tensor * wv_b = layer.wv_b;
    if (wv_b->ne[1] != n_embd_head_v) {
        wv_b = ggml_reshape_3d(ctx0, wv_b, kv_lora_rank, n_embd_head_v, n_head);
        cb(wv_b, "wv_b", il);
    }
    ggml_tensor * kqv = ggml_mul_mat(ctx0, wv_b, kqv_compressed);
    cb(kqv, "kqv", il);
    if (n_tokens > 1) {
        kqv = ggml_cont(ctx0, ggml_permute(ctx0, kqv, 0, 2, 1, 3));
        cb(kqv, "kqv_perm", il);
    }
    ggml_tensor * attn_out = ggml_reshape_2d(ctx0, kqv, n_embd_head_v * n_head, n_tokens);
    cb(attn_out, "kqv_2d", il);
    attn_out = llm_build_lora_mm(lctx, ctx0, layer.wo, attn_out);
    cb(attn_out, "kqv_out", il);
    return attn_out;
}

ggml_cgraph * llm_build_context::build_glm_loop() {
    ggml_cgraph * gf = new_graph_custom();

    const float mscale = attn_factor * (1.0f + hparams.rope_yarn_log_mul * logf(1.0f / freq_scale));
    const float kq_scale = 1.0f * mscale * mscale / sqrtf(float(hparams.n_embd_head_k_mla_impl ? hparams.n_embd_head_k_mla() : hparams.n_embd_head_k(0)));
    const float attn_factor_scaled = 1.0f / (1.0f + 0.1f * logf(1.0f / freq_scale));
    constexpr bool use_f32_attn_precision = false;

    ggml_tensor * inpL = llm_build_inp_embd(ctx0, lctx, hparams, batch, model.tok_embd, cb);
    ggml_tensor * inp_pos = build_inp_pos();
    ggml_tensor * KQ_mask = build_inp_KQ_mask();
    ggml_tensor * window_mask = build_inp_KQ_mask_swa();

    const int loop_start = hparams.loop_start;
    const int loop_end = hparams.loop_end;
    const int loop_len = loop_end - loop_start;
    const int n_loops = hparams.n_loops;

    auto build_layer = [&](int il, ggml_tensor * inp, ggml_tensor * prev_topk,
            int prefix_il, ggml_tensor * prefix_topk, ggml_tensor * win_mask,
            bool is_cycle1, ggml_tensor ** out_topk) -> ggml_tensor * {
        ggml_tensor * attn_out = build_glm_loop_layer_attention(gf, il, inp, KQ_mask, inp_pos,
                kq_scale, attn_factor_scaled, use_f32_attn_precision,
                prev_topk, prefix_il, prefix_topk, win_mask, is_cycle1, out_topk);
        if (il == n_layer - 1 && n_tokens > 1) {
            ggml_tensor * inp_out_ids = build_inp_out_ids();
            attn_out = ggml_get_rows(ctx0, attn_out, inp_out_ids);
            inp      = ggml_get_rows(ctx0, inp,      inp_out_ids);
            cb(attn_out, "last_attn", il);
            cb(inp, "last_ffn_inp", il);
        }
        ggml_tensor * ffn_inp = ggml_add(ctx0, attn_out, inp);
        cb(ffn_inp, "ffn_inp", il);
        ggml_tensor * cur = llm_build_norm(ctx0, ffn_inp, hparams, model.layers[il].ffn_norm, NULL, LLM_NORM_RMS, cb, il);
        cb(cur, "ffn_norm", il);
        if ((uint32_t) il < hparams.n_layer_dense_lead) {
            cur = llm_build_ffn(ctx0, lctx, nullptr, cur,
                    model.layers[il].ffn_up, NULL, NULL,
                    model.layers[il].ffn_gate, NULL, NULL,
                    model.layers[il].ffn_down, NULL, NULL,
                    NULL, LLM_FFN_SILU, LLM_FFN_PAR, cb, il, gf);
            cb(cur, "ffn_out", il);
        } else {
            ggml_tensor * moe_out = llm_build_moe_ffn(ctx0, lctx, cur,
                    model.layers[il].ffn_gate_inp,
                    model.layers[il].ffn_up_exps,
                    model.layers[il].ffn_gate_exps,
                    model.layers[il].ffn_down_exps,
                    model.layers[il].ffn_exp_probs_b,
                    n_expert, n_expert_used,
                    LLM_FFN_SILU, hparams.expert_weights_norm,
                    true, hparams.expert_weights_scale,
                    (enum llm_expert_gating_func_type) hparams.expert_gating_func,
                    cb, il, gf, false, model.layers[il].ffn_up_gate_exps);
            cb(moe_out, "ffn_moe_out", il);
            ggml_tensor * ffn_shexp = llm_build_ffn(ctx0, lctx, nullptr, cur,
                    model.layers[il].ffn_up_shexp, NULL, NULL,
                    model.layers[il].ffn_gate_shexp, NULL, NULL,
                    model.layers[il].ffn_down_shexp, NULL, NULL,
                    NULL, LLM_FFN_SILU, LLM_FFN_PAR, cb, il, gf);
            cb(ffn_shexp, "ffn_shexp", il);
            cur = ggml_add(ctx0, moe_out, ffn_shexp);
            cb(cur, "ffn_out", il);
        }
        cur = ggml_add(ctx0, cur, ffn_inp);
        cur = lctx.cvec.apply_to(ctx0, cur, il);
        cb(cur, "l_out", il);
        return cur;
    };

    ggml_tensor * topk_indices = nullptr;
    for (int il = 0; il < loop_start; ++il) {
        inpL = build_layer(il, inpL, topk_indices, -1, nullptr, nullptr, false, &topk_indices);
    }

    std::vector<ggml_tensor *> first_cycle_topk(loop_len, nullptr);
    for (int cycle = 0; cycle < n_loops; ++cycle) {
        ggml_tensor * cycle_input = inpL;
        ggml_tensor * gate_input = ggml_rms_norm(ctx0, cycle_input, std::numeric_limits<float>::epsilon());
        cb(gate_input, "loop_gate_input", -1);
        ggml_tensor * beta = llm_build_lora_mm(lctx, ctx0, model.loop_gate_w[cycle], gate_input);
        beta = ggml_add(ctx0, beta, model.loop_gate_b[cycle]);
        beta = ggml_sigmoid(ctx0, beta);
        cb(beta, "loop_beta", -1);
        for (int off = 0; off < loop_len; ++off) {
            const int il = loop_start + cycle * loop_len + off;
            ggml_tensor * prev_topk = (cycle == 0) ? topk_indices : first_cycle_topk[off];
            int prefix_il = -1;
            ggml_tensor * prefix_topk = nullptr;
            if (cycle > 0) {
                prefix_il = il - cycle * loop_len;
                prefix_topk = first_cycle_topk[off];
            }
            ggml_tensor * cur_topk = nullptr;
            inpL = build_layer(il, inpL, prev_topk, prefix_il, prefix_topk, window_mask, cycle > 0, &cur_topk);
            if (cycle == 0) {
                topk_indices = cur_topk;
                first_cycle_topk[off] = cur_topk;
            }
        }
        ggml_tensor * delta = ggml_sub(ctx0, inpL, cycle_input);
        inpL = ggml_add(ctx0, cycle_input, ggml_mul(ctx0, delta, beta));
        cb(inpL, "loop_damp", -1);
    }

    for (int il = loop_end + (n_loops - 1) * loop_len; il < n_layer; ++il) {
        inpL = build_layer(il, inpL, topk_indices, -1, nullptr, nullptr, false, &topk_indices);
    }

    ggml_tensor * cur = build_output(lctx, ctx0, inpL, model.output, model.output_norm, cb);
    cb(cur, "result_output", -1);
    ggml_build_forward_expand(gf, cur);
    return gf;
}
