#include "../llama-build-context.h"
#include "../llama-context.h"
#include "../llama-delta-net.h"
#include "../llama-model.h"
#include "../llama-loop.h"

#include <cmath>
#include <utility>

ggml_cgraph * llm_build_context::build_bailingmoe3() {
    const bool tp_mode = model.split_mode == LLAMA_SPLIT_MODE_GRAPH;
#ifdef GGML_USE_VULKAN
    const bool use_f32_attn_precision = true;
#else
    const bool use_f32_attn_precision = lctx.cparams.graph_attn_precision == GGML_TYPE_F32;
#endif

    ggml_cgraph * gf = new_graph_custom();
    delta_net delta(lctx, batch);

    auto inpL = llm_build_inp_embd(ctx0, lctx, hparams, batch, model.tok_embd, cb);
    auto inp_pos = build_inp_pos();
    auto inp_out_ids = build_inp_out_ids();
    auto KQ_mask = build_inp_KQ_mask();

    lctx.inp_s_seq_qnext = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, 1, n_tokens);
    cb(lctx.inp_s_seq_qnext, "inp_s_seq_qnext", -1);
    ggml_set_input(lctx.inp_s_seq_qnext);

    const float mscale = attn_factor * (1.0f + hparams.rope_yarn_log_mul * logf(1.0f / freq_scale));
    const float kq_scale = mscale * mscale / sqrtf(float(hparams.n_embd_head_k(0)));
    const float attn_factor_scaled = 1.0f / (1.0f + 0.1f * logf(1.0f / freq_scale));
    const bool pp_opt = n_tokens >= 128 && lctx.cparams.mla_attn > 1;
    auto rope_cache = cparams.rope_cache && (rope_type == LLAMA_ROPE_TYPE_NEOX || rope_type == LLAMA_ROPE_TYPE_NORM)
        ? ggml_rope_cache(ctx0, inp_pos, nullptr, n_rot, n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                ext_factor, attn_factor, beta_fast, beta_slow)
        : nullptr;

    const int n_logical_layers = hparams.n_layer_kv_from_start;
    const bool looped = hparams.n_layer_phys > 0 && hparams.n_layer_all > hparams.n_layer_phys && hparams.n_loops > 1;

    auto build_layer = [&](int il, ggml_tensor * layer_inp,
                           ggml_tensor * attn_msg, ggml_tensor * ffn_msg) -> ggml_tensor * {
        const bool last_layer = il == n_logical_layers - 1;
        const auto & layer = model.layers[il];

        // Gate the sublayer input only; keep the residual unchanged.
        ggml_tensor * attn_inp = layer_inp;
        if (attn_msg) {
            attn_inp = llama_loop::control(ctx0, layer_inp, attn_msg,
                    layer.loop_attn_ctrl_down, layer.loop_attn_ctrl_forget, layer.loop_attn_ctrl_gain);
        }

        ggml_tensor * cur = nullptr;
        if (hparams.is_recurrent(il)) {
            cur = delta.build_layer_attn_kda(ctx0, gf, attn_inp, last_layer ? inp_out_ids : nullptr,
                    il, cb, /*add_residual = */ attn_msg == nullptr);
            if (attn_msg) {
                // The KDA builder cropped its output; crop the residual too.
                ggml_tensor * residual = last_layer && inp_out_ids
                    ? ggml_get_rows(ctx0, layer_inp, inp_out_ids)
                    : layer_inp;
                cur = ggml_add(ctx0, cur, residual);
            }
        } else {
            auto inpSA = layer_inp;
            const bool is_tp_layer = tp_mode && model.layers[il].wo->extra;
            const bool direct_q = hparams.n_lora_q == 0;
            if (is_tp_layer) {
                cur = build_deepseek2_tp_attention(gf, il, attn_inp, KQ_mask, inp_pos, rope_cache,
                        kq_scale, attn_factor_scaled, use_f32_attn_precision, direct_q, pp_opt);
            } else {
                cur = build_deepseek2_layer_attention(gf, il, attn_inp, KQ_mask, inp_pos, rope_cache,
                        kq_scale, attn_factor_scaled, use_f32_attn_precision, direct_q, pp_opt);
            }
            if (last_layer && inp_out_ids) {
                cur = ggml_get_rows(ctx0, cur, inp_out_ids);
                if (!is_tp_layer) {
                    inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
                }
            }
            if (!is_tp_layer) {
                cur = ggml_add(ctx0, cur, inpSA);
            }
            cb(cur, "ffn_inp", il);
        }

        ggml_tensor * residual = cur;
        ggml_tensor * ffn_inp = cur;
        if (ffn_msg) {
            ffn_inp = llama_loop::control(ctx0, cur, ffn_msg,
                    layer.loop_ffn_ctrl_down, layer.loop_ffn_ctrl_forget, layer.loop_ffn_ctrl_gain);
        }

        if ((uint32_t) il < hparams.n_layer_dense_lead) {
            cur = llm_build_ffn(ctx0, lctx, layer.ffn_norm, ffn_inp,
                    layer.ffn_up,   nullptr, nullptr,
                    layer.ffn_gate, nullptr, nullptr,
                    layer.ffn_down, nullptr, nullptr,
                    nullptr,
                    LLM_FFN_SILU, LLM_FFN_PAR, cb, il, gf, /*add_input = */ ffn_msg == nullptr);
        } else {
            cur = llm_build_std_moe_ffn(ctx0, lctx, layer.ffn_norm, ffn_inp,
                    layer.ffn_gate_inp, nullptr,
                    layer.ffn_up_exps, nullptr,
                    layer.ffn_gate_exps, nullptr,
                    layer.ffn_down_exps, nullptr,
                    layer.ffn_exp_probs_b,
                    layer.ffn_up_shexp, nullptr,
                    layer.ffn_gate_shexp, nullptr,
                    layer.ffn_down_shexp, nullptr,
                    n_expert, n_expert_used,
                    LLM_FFN_SILU, hparams.expert_weights_norm,
                    true, hparams.expert_weights_scale,
                    (llm_expert_gating_func_type) hparams.expert_gating_func,
                    LLM_FFN_SILU, cb, il, gf, /*add_input = */ ffn_msg == nullptr,
                    layer.ffn_up_gate_exps);
        }
        if (ffn_msg) {
            cur = ggml_add(ctx0, cur, residual);
        }
        cb(cur, "ffn_out", il);

        cur = lctx.cvec.apply_to(ctx0, cur, il);
        cb(cur, "l_out", il);
        return cur;
    };

    ggml_tensor * cur = inpL;
    if (!looped) {
        for (int il = 0; il < n_logical_layers; ++il) {
            cur = build_layer(il, cur, nullptr, nullptr);
        }
    } else {
        const int core_start = (int) hparams.loop_start;
        const int core_end   = (int) hparams.loop_end;
        const int core_len   = core_end - core_start;

        for (int il = 0; il < core_start; ++il) {
            cur = build_layer(il, cur, nullptr, nullptr);
        }

        ggml_tensor * prelude = cur;
        llama_loop::bank prev_bank;

        for (uint32_t pass = 0; pass < hparams.n_loops; ++pass) {
            if (pass > 0) {
                cur = prelude;
            }
            llama_loop::bank next_bank;

            for (int i = 0; i < core_len; ++i) {
                // Slots follow phys_layer: replay before coda.
                const int il = core_start + (int) pass * core_len + i;

                ggml_tensor * attn_msg = nullptr;
                ggml_tensor * ffn_msg  = nullptr;
                if (pass > 0) {
                    const auto & adapter = model.layers[il];
                    ggml_tensor * messages = llama_loop::mix(ctx0, prev_bank, adapter.loop_msg_query);
                    attn_msg = llama_loop::row(ctx0, messages, 0);
                    ffn_msg  = llama_loop::row(ctx0, messages, 1);
                }

                cur = build_layer(il, cur, attn_msg, ffn_msg);
                if (pass + 1 < hparams.n_loops) {
                    llama_loop::push(ctx0, next_bank, cur);
                }
                cb(cur, "loop_core_out", il);
            }
            if (pass + 1 < hparams.n_loops) {
                llama_loop::finalize(ctx0, next_bank);
                prev_bank = std::move(next_bank);
            }
        }

        const int coda_start = core_start + (int) hparams.n_loops * core_len;
        for (int il = coda_start; il < n_logical_layers; ++il) {
            cur = build_layer(il, cur, nullptr, nullptr);
        }
    }

    cur = build_output(lctx, ctx0, cur, model.output, model.output_norm, cb);
    cb(cur, "result_output", -1);
    ggml_build_forward_expand(gf, cur);
    return gf;
}
