#include "../llama-build-context.h"
#include "../llama-context.h"
#include "../llama-delta-net.h"
#include "../llama-model.h"

ggml_cgraph * llm_build_context::build_nemochonk() {
    const int blocks = n_layer - hparams.nextn_predict_layers;
    auto gf = new_graph_custom();
    ggml_tensor * causal = nullptr;
    const int top_k = dsa_n_top_k(lctx);
    auto sparse_mqa = [&](ggml_tensor * x, int il, bool cache_only = false) -> ggml_tensor * {
        const auto & layer = model.layers[il];
        const bool store_only = cache_only && !layer.wqkv && !layer.wqk && !layer.wk->extra && !layer.wv->extra;
        if (!store_only && !causal) {
            causal = build_inp_KQ_mask();
        }
        ggml_tensor * q = nullptr;
        if (!cache_only && n_kv > top_k) {
            q = llm_build_norm(ctx0, x, hparams, layer.indexer_q_norm, layer.indexer_q_norm_b, LLM_NORM, cb, il);
            q = llm_build_lora_mm(lctx, ctx0, layer.indexer_q_proj, q);
            cb(q, "dsa_indexer_q", il);
            q = ggml_reshape_3d(ctx0, q, hparams.indexer_head_size, hparams.indexer_n_head, n_tokens);
            cb(q, "dsa_indexer_q", il);
        }
        auto k = llm_build_lora_mm(lctx, ctx0, layer.indexer_k_proj, x);
        cb(k, "dsa_indexer_k", il);
        k = llm_build_norm(ctx0, k, hparams, layer.indexer_k_norm, layer.indexer_k_norm_b, LLM_NORM, cb, il);
        cb(k, "dsa_indexer_k", il);
        auto ids = build_dsa_top_k(gf, il, x, q, k, causal, top_k);
        if (ids) cb(ids, "dsa_topk", il);
        if (store_only) {
            auto key = llm_build_lora_mm(lctx, ctx0, layer.wk, x);
            cb(key, "store_key", il);
            auto value = llm_build_lora_mm(lctx, ctx0, layer.wv, x);
            cb(value, "store_val", il);
            key = ggml_reshape_3d(ctx0, key, hparams.n_embd_head_k(il), hparams.n_head_kv(il), n_tokens);
            if (cparams.k_cache_hadamard) {
                if (int size = model.hadamard_size_k(il); size > 0) {
                    key = ggml_hadamard(ctx0, key, size);
                }
            }
            if (cparams.v_cache_hadamard) {
                if (int size = model.hadamard_size_v(il); size > 0) {
                    value = ggml_hadamard(ctx0, value, size);
                }
            }
            const int head = kv_self.is_compacted(il) ? swa_head : kv_head;
            llm_build_kv_store(lctx, ctx0, hparams, cparams, kv_self, gf, key, value, n_tokens, head, cb, il);
            return nullptr;
        }
        auto mask = causal;
        ggml_tensor * kv_idx = nullptr;
        if (ids && cparams.flash_attn && n_kv >= 4*top_k) {
            kv_idx = ggml_indexer_mask_to_index(ctx0, causal, ids, top_k);
            cb(kv_idx, "dsa_kv_idx", il);
            mask = nullptr;
        } else if (ids) {
            mask = cparams.flash_attn ? ggml_indexer_mask(ctx0, causal, ids) : build_deepseek2_dsa_sparse_mask(ids, causal, top_k);
            cb(mask, "dsa_sparse_mask", il);
        }
        return build_std_attention(gf, nullptr, x, nullptr, nullptr, nullptr, mask, nullptr, nullptr,
                1.0f / sqrtf(float(hparams.n_embd_head_k(il))), 0.0f, 0, il, false, false, false, false, false, nullptr, -1, 0.0f,
                nullptr, nullptr, nullptr, kv_idx);
    };

    auto routed_moe = [&](ggml_tensor * input, int il) {
        const auto & layer = model.layers[il];
        auto shortcut = llm_build_norm(ctx0, input, hparams,
                layer.ffn_pre_exp_norm, nullptr, LLM_NORM_RMS, cb, il);
        auto logits = llm_build_lora_mm(lctx, ctx0, layer.ffn_gate_inp, shortcut, GGML_PREC_F32);
        cb(logits, "ffn_logits", il);
        auto latent = llm_build_lora_mm(lctx, ctx0, layer.ffn_latent_down, shortcut);
        cb(latent, "ffn_moe_latent_down", il);
        ggml_build_forward_expand(gf, logits);
        ggml_build_forward_expand(gf, latent);
        auto routed = llm_build_moe_ffn(ctx0, lctx, latent, nullptr,
                layer.ffn_up_exps, nullptr, layer.ffn_down_exps, layer.ffn_exp_probs_b,
                n_expert, hparams.n_expert_used_arr[il], LLM_FFN_RELU_SQR,
                hparams.expert_weights_norm, true, hparams.expert_weights_scale,
                (llm_expert_gating_func_type) hparams.expert_gating_func,
                cb, il, gf, false, nullptr, nullptr, logits);
        routed = llm_build_norm(ctx0, routed, hparams, layer.ffn_routed_norm, nullptr, LLM_NORM_RMS, cb, il);
        cb(routed, "ffn_moe_normed", il);
        routed = llm_build_lora_mm(lctx, ctx0, layer.ffn_latent_up, routed);
        cb(routed, "ffn_moe_latent_up", il);
        return routed;
    };

    auto ffn = [&](ggml_tensor * input, ggml_tensor * routed, int il) {
        const auto & layer = model.layers[il];
        auto up = layer.ffn_up_shexp ? layer.ffn_up_shexp : layer.ffn_up;
        auto down = layer.ffn_down_shexp ? layer.ffn_down_shexp : layer.ffn_down;
        return llm_build_ffn(ctx0, lctx, layer.ffn_norm, input,
                up, nullptr, nullptr, nullptr, nullptr, nullptr, down, nullptr, nullptr, nullptr,
                LLM_FFN_RELU_SQR, LLM_FFN_SEQ, cb, il, gf, false, false, routed);
    };

    auto output = [&](ggml_tensor * cur, ggml_tensor * norm) {
        cur = llm_build_norm(ctx0, cur, hparams, norm, nullptr, LLM_NORM_RMS, cb, -1);
        cb(cur, "result_norm", -1);
        if (cparams.mtp) {
            ggml_set_output(cur);
        }
        if (n_outputs > 0) {
            if (n_outputs < cur->ne[1]) {
                cur = ggml_get_rows(ctx0, cur, build_inp_out_ids());
            }
            cur = build_output(lctx, ctx0, cur, model.output, cb);
            cb(cur, "result_output", -1);
        }
        ggml_build_forward_expand(gf, cur);
        return gf;
    };

    if (cparams.mtp_op_type != MTP_OP_NONE) {
        const int il = blocks;
        const auto & layer = model.layers[il];
        auto hidden = build_inp_mtp_states(n_embd);
        auto token = build_inp_embd_mtp(model.tok_embd);
        auto x = build_mtp_input(layer, hidden, token, il);
        auto norm = llm_build_norm(ctx0, x, hparams, layer.attn_norm, nullptr, LLM_NORM_RMS, cb, il);
        const bool cache_only = cparams.mtp_op_type == MTP_OP_WARMUP || n_outputs == 0;
        auto attn = sparse_mqa(norm, il, cache_only);
        if (cache_only) {
            if (attn) {
                ggml_build_forward_expand(gf, attn);
            }
            return gf;
        }

        if (n_outputs < n_tokens) {
            auto ids = build_inp_out_ids();
            x = ggml_get_rows(ctx0, x, ids);
            attn = ggml_get_rows(ctx0, attn, ids);
        }
        auto r = ggml_add(ctx0, x, attn);
        auto u = ffn(r, routed_moe(x, il), il);
        return output(ggml_add(ctx0, r, u), layer.nextn.shared_head_norm);
    }

    delta_net delta(lctx, batch);
    if (delta.batch_shares_one_seq()) {
        lctx.inp_s_seq_qnext = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, 1, n_tokens);
    } else {
        lctx.inp_s_seq_qnext = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        lctx.inp_s_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, n_tokens);
        cb(lctx.inp_s_mask, "inp_s_mask", -1);
        ggml_set_input(lctx.inp_s_mask);
    }
    cb(lctx.inp_s_seq_qnext, "inp_s_seq_qnext", -1);
    ggml_set_input(lctx.inp_s_seq_qnext);

    const int streams = hparams.dsv4_hc_mult;
    auto input = llm_build_inp_embd(ctx0, lctx, hparams, batch, model.tok_embd, cb);
    auto residual = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, input, n_embd, 1, n_tokens), n_embd, streams, n_tokens, 1);

    auto read = [&](ggml_tensor * coeff) {
        auto weights = residual->ne[2] == 1 ? coeff : ggml_repeat_4d(ctx0, coeff, streams, residual->ne[2], 1, 1);
        return build_mhc_weighted_sum(residual, weights, n_embd, streams);
    };
    auto write = [&](ggml_tensor * update, ggml_tensor * mix, ggml_tensor * gain) {
        if (mix->type != GGML_TYPE_F32 && mix->type != GGML_TYPE_F16 && mix->type != GGML_TYPE_BF16) {
            mix = ggml_cast(ctx0, mix, GGML_TYPE_F32);
        }
        auto keep = ggml_view_2d(ctx0, mix, 1, streams, mix->nb[0] + mix->nb[1], 0);
        auto retained = ggml_mul(ctx0, residual, keep);
        auto u = ggml_reshape_3d(ctx0, update, n_embd, 1, residual->ne[2]);
        residual = ggml_fma(ctx0, retained, u, ggml_reshape_2d(ctx0, gain, 1, streams));
    };

    for (int il = 0; il < blocks; ++il) {
        const auto & layer = model.layers[il];
        const bool sliced = il == blocks - 1 && !cparams.mtp && n_outputs > 0 && n_outputs < n_tokens;
        // routed experts read the residual before the mixer writes to it
        const bool overlap = layer.ffn_up_shexp && !sliced && !lctx.moe_cache &&
            ggml_backend_buffer_is_host(layer.ffn_up_exps->buffer) && !ggml_backend_buffer_is_host(layer.ffn_gate_inp->buffer);
        ggml_tensor * routed = nullptr;
        int first_routed = 0;
        if (overlap) {
            ggml_build_forward_expand(gf, residual);
            first_routed = gf->n_nodes;
            routed = routed_moe(read(layer.hc_moe_read), il);
            ggml_build_forward_expand(gf, routed);
        }
        const int first_mixer = gf->n_nodes;
        auto x = llm_build_norm(ctx0, read(layer.hc_attn_read), hparams, layer.attn_norm, nullptr, LLM_NORM_RMS, cb, il);
        auto mixer = hparams.is_recurrent(il) ? delta.build_gdp(ctx0, gf, x, il, cb) : sparse_mqa(x, il);
        if (sliced) {
            auto ids = build_inp_out_ids();
            auto flat = ggml_reshape_2d(ctx0, residual, n_embd * streams, n_tokens);
            residual = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, flat, ids), n_embd, streams, n_outputs);
            mixer = ggml_get_rows(ctx0, mixer, ids);
        }
        if (!overlap && layer.ffn_gate_inp) {
            routed = routed_moe(read(layer.hc_moe_read), il);
        }
        write(mixer, layer.hc_attn_mix, layer.hc_attn_write);

        auto update = routed;
        if (layer.ffn_up || layer.ffn_up_shexp) {
            update = ffn(read(layer.hc_ffn_read), overlap ? nullptr : routed, il);
        }
        if (overlap) {
            ggml_build_forward_expand(gf, update);
            auto nodes = gf->nodes;
            auto experts = std::find_if(nodes + first_routed, nodes + first_mixer, [](auto t) { return t->op == GGML_OP_MUL_MAT_ID; });
            auto start = std::find_if(nodes + first_mixer, nodes + gf->n_nodes, [](auto t) { return !ggml_is_noop(t); });
            llm_moe_cache_detail::mark_share_split_start(*start);
            llm_moe_cache_detail::mark_share_split_start(*experts);
            std::rotate(experts, nodes + first_mixer, nodes + gf->n_nodes);
            update = ggml_add(ctx0, update, routed);
            cb(update, "ffn_out_with_inp", il);
        }
        if (update) {
            write(update, layer.hc_ffn_mix, layer.hc_ffn_write);
        }
        residual = lctx.cvec.apply_to(ctx0, residual, il);
        cb(residual, "nemochonk_streams", il);
    }

    auto cur = read(model.hc_head_read);
    if (!cparams.mtp && n_outputs == 0) {
        cur = ggml_get_rows(ctx0, cur, build_inp_out_ids());
    }
    return output(cur, model.output_norm);
}
