#include "../llama-build-context.h"
#include "../llama-context.h"
#include "../llama-delta-net.h"
#include "../llama-model.h"

ggml_cgraph * llm_build_context::build_dory2() {
    auto gf = new_graph_custom();

    delta_net delta(lctx, batch);
    delta.build_inputs(ctx0, cb);

    int il_out = n_layer - 1;
    while (!hparams.is_recurrent(il_out) && hparams.n_head_kv(il_out) == 0) {
        --il_out;
    }

    auto KQ_mask     = build_inp_KQ_mask();
    auto inp_out_ids = n_outputs < n_tokens ? build_inp_out_ids() : nullptr;

    auto cur = llm_build_inp_embd(ctx0, lctx, hparams, batch, model.tok_embd, cb);
    ggml_tensor * inp_hidden = nullptr;
    ggml_tensor * loop_inp   = nullptr;
    ggml_tensor * loop_state = nullptr;
    ggml_tensor * loop_rate  = nullptr;

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];
        const uint32_t ip = hparams.phys_layer(il);

        if (ip == hparams.loop_start) {
            if (!loop_state) {
                inp_hidden = loop_state = cur;
            }
            loop_rate = layer.loop_state_rate;
            cur = loop_inp = ggml_add(ctx0, loop_state, inp_hidden);
            cb(cur, "loop_inp", il);
            if (layer.loop_entry_norm) {
                cur = llm_build_norm(ctx0, cur, hparams, layer.loop_entry_norm, layer.loop_entry_norm_b, LLM_NORM_RMS, cb, il);
                cb(cur, "loop_entry_norm", il);
                cur = ggml_fma(ctx0, cur, inp_hidden, layer.loop_input_scale);
                cb(cur, "loop_entry", il);
            }
        }

        auto inp = cur;
        cur = llm_build_norm(ctx0, cur, hparams, layer.attn_norm, layer.attn_norm_b, LLM_NORM_RMS, cb, il);
        cb(cur, "attn_norm", il);

        if (layer.loop_adapter_down) {
            auto low = llm_build_lora_mm(lctx, ctx0, layer.loop_adapter_down, cur);
            cb(low, "loop_adapter_down", il);
            low = ggml_mul(ctx0, low, layer.loop_adapter_scale);
            cb(low, "loop_adapter_scaled", il);
            low = llm_build_lora_mm(lctx, ctx0, layer.loop_adapter_up, low);
            cb(low, "loop_adapter_up", il);
            cur = ggml_add(ctx0, cur, low);
            cb(cur, "loop_adapted", il);
        }

        if (hparams.is_recurrent(il)) {
            cur = delta.build_gdp(ctx0, gf, cur, il, cb);
        } else if (layer.wq) {
            const int slot = hparams.kv_slot(il);
            cur = build_std_attention(gf, nullptr, cur, nullptr, nullptr, nullptr, KQ_mask, nullptr, nullptr,
                    1.0f / sqrtf(float(n_embd_head_k)), 0.0f, 0, slot, false);
            // a reused graph has to move the write of every loop
            lctx.cache_copies[2*il + 0] = lctx.cache_copies[2*slot + 0];
            lctx.cache_copies[2*il + 1] = lctx.cache_copies[2*slot + 1];
        } else {
            cur = llm_build_ffn(ctx0, lctx, nullptr, cur,
                    layer.ffn_up, nullptr, nullptr, nullptr, nullptr, nullptr, layer.ffn_down, nullptr, nullptr, nullptr,
                    LLM_FFN_RELU_SQR, LLM_FFN_SEQ, cb, il, gf);
        }

        if (il == il_out && inp_out_ids) {
            inp = ggml_get_rows(ctx0, inp, inp_out_ids);
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
        }

        cur = layer.loop_branch_scale ? ggml_fma(ctx0, inp, cur, layer.loop_branch_scale) : ggml_add(ctx0, inp, cur);
        cur = lctx.cvec.apply_to(ctx0, cur, il);

        if (ip == hparams.loop_end - 1) {
            auto rate = llm_build_lora_mm(lctx, ctx0, model.state_update, loop_inp);
            cb(rate, "state_update", il);
            rate = ggml_sigmoid(ctx0, ggml_add(ctx0, rate, model.state_update_b));
            cb(rate, "state_gate", il);
            rate = ggml_mul(ctx0, rate, loop_rate);
            cb(rate, "state_rate", il);
            auto diff = ggml_sub(ctx0, cur, loop_state);
            cb(diff, "state_diff", il);
            cur = loop_state = ggml_fma(ctx0, loop_state, diff, rate);
        }

        cb(cur, "l_out", il);
    }

    cur = build_output(lctx, ctx0, cur, model.output, model.output_norm, cb);
    cb(cur, "result_output", -1);
    ggml_build_forward_expand(gf, cur);
    return gf;
}
