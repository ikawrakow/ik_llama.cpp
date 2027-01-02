#include "llama-kda.h"
#include "llama-hparams.h"
#include "llama-cparams.h"
#include "llama-model.h"
#include "llama-context.h"

#include "ggml.h"

static std::pair<ggml_tensor *, ggml_tensor *> build_kda_qkvz(llama_context & lctx, ggml_context * ctx0,
        ggml_tensor * wqkv,
        ggml_tensor * wq, ggml_tensor * wk, ggml_tensor * wv, ggml_tensor * ssm_g_a, ggml_tensor * ssm_g_b,
        ggml_tensor * input, int il, const llm_build_cb & cb, ggml_cgraph * gf, ggml_tensor * ssm_g = nullptr) {
    ggml_tensor * qkv = nullptr;
    if (wqkv) {
        qkv = llm_build_context::llm_build_lora_mm(lctx, ctx0, wqkv, input);
    } else {
        auto q = llm_build_context::llm_build_lora_mm(lctx, ctx0, wq, input);
        auto k = llm_build_context::llm_build_lora_mm(lctx, ctx0, wk, input);
        auto v = llm_build_context::llm_build_lora_mm(lctx, ctx0, wv, input);
        // For some people the following results in TG performance drop when running CPU-only
        // Not so in my case, but still commenting out for now.
        // ggml_build_forward_expand(gf, q);
        // ggml_build_forward_expand(gf, k);
        // ggml_build_forward_expand(gf, v);
        cb(q, "q", il);
        cb(k, "k", il);
        cb(v, "v", il);
        qkv = ggml_concat(ctx0, q, k, 0);
        cb(qkv, "qk_mixed", il);
        qkv = ggml_concat(ctx0, qkv, v, 0);
    }
    cb(qkv, "qkv_mixed", il);

    auto z = ssm_g
        ? llm_build_context::llm_build_lora_mm(lctx, ctx0, ssm_g, input)
        : llm_build_context::llm_build_lora_mm(lctx, ctx0, ssm_g_a, input);
    cb(z, "z", il);
    if (ssm_g_b) {
        // GLM-5.3-Flash / kimi-k3 low-rank KDA: g = g_b(g_a(x)), two chained projections
        z = llm_build_context::llm_build_lora_mm(lctx, ctx0, ssm_g_b, z);
        cb(z, "zb", il);
    }

    ggml_build_forward_expand(gf, qkv);
    ggml_build_forward_expand(gf, z);
    return { qkv, z };
}

static std::pair<ggml_tensor *, ggml_tensor *> build_kda_beta_gate(llama_context & lctx, ggml_context * ctx0,
        ggml_tensor * ssm_beta, ggml_tensor * ssm_f_a, ggml_tensor * ssm_f_b, ggml_tensor * ssm_dt_b, ggml_tensor * ssm_a,
        ggml_tensor * input, int64_t head_dim, int64_t n_head, float lower_bound,
        int il, const llm_build_cb & cb, ggml_cgraph * gf) {
    const int64_t n_tok = input->ne[1];

    auto beta = llm_build_context::llm_build_lora_mm(lctx, ctx0, ssm_beta, input);
    cb(beta, "beta", il);
    beta = ggml_reshape_4d(ctx0, beta, n_head, 1, n_tok, 1);
    // Raw logits: ggml_delta_net applies sigmoid(beta); RDA needs them unmodified.

    auto raw = llm_build_context::llm_build_lora_mm(lctx, ctx0, ssm_f_a, input);
    cb(raw, "ssm_f_a", il);
    if (ssm_f_b) {
        // GLM-5.3-Flash / kimi-k3 low-rank KDA: f = f_b(f_a(x)), two chained projections
        raw = llm_build_context::llm_build_lora_mm(lctx, ctx0, ssm_f_b, raw);
        cb(raw, "ssm_f_b", il);
    }
    raw = ggml_reshape_4d(ctx0, raw, head_dim, n_head, n_tok, 1);
    cb(raw, "decay_raw", il);

    auto dt = ggml_reshape_4d(ctx0, ssm_dt_b, head_dim, n_head, 1, 1);
    auto a  = ggml_reshape_4d(ctx0, ssm_a, 1, n_head, 1, 1);
    auto log_decay = ggml_add(ctx0, raw, dt);
    log_decay = ggml_mul(ctx0, log_decay, a);
    if (ssm_f_b) {
        // GLM-5.3-Flash formula (upstream build_kda_layer): ssm_a holds -exp(A_log), so the
        // sigmoid is taken on -(ssm_a*(f + dt)) == exp(A_log)*(f + dt)
        log_decay = ggml_sigmoid(ctx0, ggml_scale(ctx0, log_decay, -1.0f));
    } else {
        log_decay = ggml_sigmoid(ctx0, log_decay);
    }
    log_decay = ggml_scale(ctx0, log_decay, lower_bound);
    cb(log_decay, "log_decay", il);

    ggml_build_forward_expand(gf, beta);
    ggml_build_forward_expand(gf, log_decay);
    return { beta, log_decay };
}

static ggml_tensor * build_kda_conv(ggml_context * ctx0,
        ggml_tensor * ssm_conv1d_q, ggml_tensor * ssm_conv1d_k, ggml_tensor * ssm_conv1d_v) {
    const int64_t d_conv = ssm_conv1d_q->ne[0];
    auto q = ggml_reshape_2d(ctx0, ssm_conv1d_q, d_conv, ggml_nrows(ssm_conv1d_q));
    auto k = ggml_reshape_2d(ctx0, ssm_conv1d_k, d_conv, ggml_nrows(ssm_conv1d_k));
    auto v = ggml_reshape_2d(ctx0, ssm_conv1d_v, d_conv, ggml_nrows(ssm_conv1d_v));
    auto qkv = ggml_concat(ctx0, q, k, 1);
    return ggml_concat(ctx0, qkv, v, 1);
}

static ggml_tensor * build_kda_gated_output(llama_context & lctx, ggml_context * ctx0, ggml_tensor * ssm_norm, ggml_tensor * ssm_out, ggml_tensor * output, ggml_tensor * z,
        int64_t head_v_dim, int64_t num_v_heads, int64_t n_tok, int il, const llm_build_cb & cb) {

    ggml_tensor * attn_out_2d = ggml_reshape_2d(ctx0, output, head_v_dim, num_v_heads * n_tok);
    ggml_tensor * z_2d        = ggml_reshape_2d(ctx0, z,      head_v_dim, num_v_heads * n_tok);

    ggml_tensor * attn_out_norm = llm_build_context::llm_build_norm(ctx0, attn_out_2d, lctx.model.hparams, ssm_norm, nullptr, LLM_NORM_RMS, cb, il);
    cb(attn_out_norm, "attn_rms_norm", il);
    attn_out_norm = ggml_mul(ctx0, ggml_sigmoid(ctx0, z_2d), attn_out_norm);
    cb(attn_out_norm, "attn_out_norm", il);

    ggml_tensor * final_output = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim*num_v_heads, n_tok);
    cb(final_output, "final_output", il);

    ggml_tensor * out = llm_build_context::llm_build_lora_mm(lctx, ctx0, ssm_out, final_output);
    cb(out, "linear_attn_out", il);

    return ggml_reshape_2d(ctx0, out, lctx.model.hparams.n_embd, n_tok);
}

ggml_tensor * delta_net::build_layer_attn_kda_core(ggml_context * ctx0, ggml_cgraph * gf,
        ggml_tensor * delta_input, ggml_tensor * inp_s_seq_qnext, ggml_tensor * inp_out_ids,
        uint32_t state_seq_id_local, bool reset_state_local, int il, const llm_build_cb & cb,
        bool add_residual) const {
    const int64_t n_tok = delta_input->ne[1];
    const int64_t head_dim = lctx.model.hparams.ssm_d_state;

    auto & model   = lctx.model;
    auto & hparams = model.hparams;
    auto & kv_self = lctx.kv_self;
    auto & layer   = model.layers[il];

    if (model.split_mode == LLAMA_SPLIT_MODE_GRAPH && kv_self.s_l[il]->extra) {
        auto split_s_l = (ggml_split_tensor_t *) kv_self.s_l[il]->extra;
        GGML_ASSERT(split_s_l && split_s_l->n_device > 1);

        std::vector<ggml_tensor *> results(split_s_l->n_device, nullptr);
        bool input_added = false;
        for (int id = 0; id < split_s_l->n_device; ++id) {
            if (!split_s_l->splits[id]) {
                continue;
            }

            auto split = [id](ggml_tensor * tensor) {
                auto data = (ggml_split_tensor_t *) tensor->extra;
                GGML_ASSERT(data && data->splits[id]);
                return data->splits[id];
            };

            const int il_cb = 1000 * il + id;
            auto input = llm_build_context::get_input_tensor_sm_graph(ctx0, delta_input, id);
            auto cur = llm_build_context::llm_build_norm(ctx0, input, hparams,
                    split(layer.attn_norm), nullptr, LLM_NORM_RMS, cb, il_cb);

            auto ssm_out = split(layer.ssm_out);
            const int64_t n_head = ssm_out->ne[0] / head_dim;
            auto split_opt = [&split](ggml_tensor * t) { return t ? split(t) : nullptr; };
            auto [qkv_mixed, z] = build_kda_qkvz(lctx, ctx0, nullptr,
                    split(layer.wq), split(layer.wk), split(layer.wv), split_opt(layer.ssm_g_a), split_opt(layer.ssm_g_b),
                    cur, il_cb, cb, gf, split_opt(layer.ssm_g));
            auto [beta, log_decay] = build_kda_beta_gate(lctx, ctx0,
                    split(layer.ssm_beta), split(layer.ssm_f_a), split_opt(layer.ssm_f_b), split(layer.ssm_dt_b), split(layer.ssm_a),
                    cur, head_dim, n_head, hparams.kda_gate_lower_bound, il_cb, cb, gf);
            auto conv = build_kda_conv(ctx0,
                    split(layer.ssm_conv1d_q), split(layer.ssm_conv1d_k), split(layer.ssm_conv1d_v));

            ggml_tensor * per_step_ckpt = nullptr;
            if (save_per_step_states && il < (int) kv_self.ckpt.per_step_ssm.size()) {
                per_step_ckpt = kv_self.ckpt.per_step_ssm[il][id];
            }
            auto per_step_conv = save_per_step_states && il < (int) kv_self.ckpt.per_step_conv.size() &&
                                 id < (int) kv_self.ckpt.per_step_conv[il].size()
                               ? kv_self.ckpt.per_step_conv[il][id] : nullptr;

            ggml_tensor * rda_delta = nullptr;
            if (layer.ssm_rda) {
                rda_delta = llm_build_context::llm_build_lora_mm(lctx, ctx0, split(layer.ssm_rda), cur);
                cb(rda_delta, "rda_delta", il);
                rda_delta = ggml_reshape_4d(ctx0, rda_delta, n_head, 1, n_tok, 1);
            }

            const uint32_t qnext_state_slots = split_s_l->splits[id]->ne[1];
            auto output = build_qkv(ctx0, split_s_l->splits[id], conv, qkv_mixed,
                    inp_s_seq_qnext, beta, log_decay,
                    head_dim, n_head, head_dim, n_head, hparams.ssm_d_conv,
                    state_seq_id_local, qnext_state_slots, reset_state_local,
                    hparams.f_norm_rms_eps, 1, il_cb, cb, gf, per_step_ckpt, per_step_conv, rda_delta);

            auto gated_output = build_kda_gated_output(lctx, ctx0, split(layer.ssm_norm), ssm_out, output, z,
                    head_dim, n_head, n_tok, il_cb, cb);
            if (inp_out_ids) {
                gated_output = ggml_get_rows(ctx0, gated_output, inp_out_ids);
            }
            if (!input_added) {
                if (inp_out_ids) {
                    input = ggml_get_rows(ctx0, input, inp_out_ids);
                }
                if (add_residual) {
                    gated_output = ggml_add(ctx0, gated_output, input);
                }
                input_added = true;
            }
            if (gated_output->ne[1] > 32 && lctx.cparams.reduce_type != GGML_TYPE_F32) {
                gated_output = ggml_cast(ctx0, gated_output, lctx.cparams.reduce_type);
            }
            ggml_build_forward_expand(gf, gated_output);
            results[id] = gated_output;
        }

        auto output = ggml_reduce(ctx0, results.data(), split_s_l->n_device, GGML_OP_ADD);
        ggml_build_forward_expand(gf, output);
        return output;
    }

    const uint32_t qnext_state_slots = llm_build_context::llama_kv_qnext_state_slots(kv_self);
    int idx = model.default_layer_device[il];
    auto input = delta_input;
    if (input->op == GGML_OP_REDUCE) {
        const int idx_s_l = ggml_backend_sched_get_backend_idx(lctx.sched, kv_self.s_l[il]->buffer);
        if (idx_s_l >= 0) {
            idx = idx_s_l;
        }
        if (input->src[idx]) {
            input->view_src = input->src[idx];
        }
    }

    auto norm = layer.attn_norm->extra
              ? ((ggml_split_tensor_t *) layer.attn_norm->extra)->splits[idx]
              : layer.attn_norm;
    auto cur = llm_build_context::llm_build_norm(ctx0, input, hparams, norm, nullptr, LLM_NORM_RMS, cb, il);

    const int64_t n_head = hparams.ssm_dt_rank;
    auto [qkv_mixed, z] = build_kda_qkvz(lctx, ctx0, layer.wqkv,
            layer.wq, layer.wk, layer.wv, layer.ssm_g_a, layer.ssm_g_b, cur, il, cb, gf, layer.ssm_g);
    auto [beta, log_decay] = build_kda_beta_gate(lctx, ctx0,
            layer.ssm_beta, layer.ssm_f_a, layer.ssm_f_b, layer.ssm_dt_b, layer.ssm_a,
            cur, head_dim, n_head, hparams.kda_gate_lower_bound, il, cb, gf);
    ggml_tensor * rda_delta = nullptr;
    if (layer.ssm_rda) {
        rda_delta = llm_build_context::llm_build_lora_mm(lctx, ctx0, layer.ssm_rda, cur);
        cb(rda_delta, "rda_delta", il);
        rda_delta = ggml_reshape_4d(ctx0, rda_delta, n_head, 1, n_tok, 1);
    }
    auto conv = build_kda_conv(ctx0, layer.ssm_conv1d_q, layer.ssm_conv1d_k, layer.ssm_conv1d_v);

    ggml_tensor * per_step_ckpt = nullptr;
    if (save_per_step_states && il < (int) kv_self.ckpt.per_step_ssm.size()) {
        per_step_ckpt = kv_self.ckpt.per_step_ssm[il].front();
    }
    auto per_step_conv = save_per_step_states && il < (int) kv_self.ckpt.per_step_conv.size() &&
                         !kv_self.ckpt.per_step_conv[il].empty()
                       ? kv_self.ckpt.per_step_conv[il].front() : nullptr;

    auto output = build_qkv(ctx0, kv_self.s_l[il], conv, qkv_mixed,
            inp_s_seq_qnext, beta, log_decay,
            head_dim, n_head, head_dim, n_head, hparams.ssm_d_conv,
            state_seq_id_local, qnext_state_slots, reset_state_local,
            hparams.f_norm_rms_eps, 1, il, cb, gf, per_step_ckpt, per_step_conv, rda_delta);
    auto gated_output = build_kda_gated_output(lctx, ctx0, layer.ssm_norm, layer.ssm_out, output, z,
            head_dim, n_head, n_tok, il, cb);

    if (inp_out_ids) {
        gated_output = ggml_get_rows(ctx0, gated_output, inp_out_ids);
        input = ggml_get_rows(ctx0, input, inp_out_ids);
    }
    output = add_residual ? ggml_add(ctx0, gated_output, input) : gated_output;
    cb(output, "ssm_output", il);
    return output;
}

ggml_tensor * delta_net::build_layer_attn_kda(ggml_context * ctx0, ggml_cgraph * gf,
        ggml_tensor * cur, ggml_tensor * inp_out_ids, int il, const llm_build_cb & cb,
        bool add_residual) const {
    GGML_ASSERT(lctx.inp_s_seq_qnext != nullptr);

    auto & layer = lctx.model.layers[il];
    GGML_ASSERT(lctx.model.hparams.is_recurrent(il));
    GGML_ASSERT(layer.wq && layer.wk && layer.wv);
    GGML_ASSERT(layer.ssm_conv1d_q && layer.ssm_conv1d_k && layer.ssm_conv1d_v);
    GGML_ASSERT(layer.ssm_f_a && (layer.ssm_g_a || layer.ssm_g) && layer.ssm_beta);
    GGML_ASSERT(layer.ssm_a && layer.ssm_dt_b && layer.ssm_norm && layer.ssm_out);

    if (all_same_seq) {
        const bool reset_state = batch.pos != nullptr && batch.pos[0] == 0;
        return build_layer_attn_kda_core(ctx0, gf, cur, lctx.inp_s_seq_qnext, inp_out_ids,
                token_seq_ids.front(), reset_state, il, cb, add_residual);
    }

    GGML_ASSERT(has_unique_seq_ids && "bailingmoe3 mixed-sequence batches require unique sequence IDs per token");

    ggml_tensor * out = nullptr;
    for (int64_t i = 0; i < batch.n_tokens; ++i) {
        auto cur_i = ggml_view_2d(ctx0, cur, cur->ne[0], 1, cur->nb[1], (size_t) i * cur->nb[1]);
        auto inp_s_seq_qnext_i = ggml_view_2d(ctx0, lctx.inp_s_seq_qnext, 1, 1,
                lctx.inp_s_seq_qnext->nb[1], (size_t) i * lctx.inp_s_seq_qnext->nb[1]);
        const bool reset_state = batch.pos != nullptr && batch.pos[i] == 0;
        auto out_i = build_layer_attn_kda_core(ctx0, gf, cur_i, inp_s_seq_qnext_i, inp_out_ids,
                (uint32_t) token_seq_ids[i], reset_state, il, cb, add_residual);
        out = out == nullptr ? out_i : ggml_concat(ctx0, out, out_i, 1);
    }
    return out;
}

ggml_tensor * delta_net::build_layer_attn_kda_nano(ggml_context * ctx0, ggml_cgraph * gf,
        ggml_tensor * cur, ggml_tensor * inp_out_ids, int il, const llm_build_cb & cb,
        bool add_residual) const {
    GGML_ASSERT(lctx.inp_s_seq_qnext != nullptr);

    if (all_same_seq) {
        const bool reset_state = batch.pos != nullptr && batch.pos[0] == 0;
        return build_layer_attn_kda_nano_core(ctx0, gf, cur, lctx.inp_s_seq_qnext, inp_out_ids,
                token_seq_ids.front(), reset_state, il, cb, add_residual);
    }

    GGML_ASSERT(has_unique_seq_ids && "raon1nano mixed-sequence batches require unique sequence IDs per token");

    ggml_tensor * out = nullptr;
    for (int64_t i = 0; i < batch.n_tokens; ++i) {
        auto cur_i = ggml_view_2d(ctx0, cur, cur->ne[0], 1, cur->nb[1], (size_t) i * cur->nb[1]);
        auto qnext_i = ggml_view_2d(ctx0, lctx.inp_s_seq_qnext, 1, 1,
                lctx.inp_s_seq_qnext->nb[1], (size_t) i * lctx.inp_s_seq_qnext->nb[1]);
        auto out_i = build_layer_attn_kda_nano_core(ctx0, gf, cur_i, qnext_i, inp_out_ids,
                (uint32_t) token_seq_ids[i], batch.pos != nullptr && batch.pos[i] == 0, il, cb, add_residual);
        out = out == nullptr ? out_i : ggml_concat(ctx0, out, out_i, 1);
    }
    return out;
}

ggml_tensor * delta_net::build_layer_attn_kda_nano_core(ggml_context * ctx0, ggml_cgraph * gf,
        ggml_tensor * cur, ggml_tensor * inp_s_seq_qnext, ggml_tensor * inp_out_ids,
        uint32_t state_seq_id_local, bool reset_state_local, int il, const llm_build_cb & cb,
        bool add_residual) const {
    auto & model   = lctx.model;
    auto & hparams = model.hparams;
    auto & layer   = model.layers[il];
    auto & kv_self = lctx.kv_self;

    const int64_t n_tok    = cur->ne[1];
    const int64_t head_dim = hparams.ssm_d_state;
    const int64_t n_head   = hparams.ssm_dt_rank;      // number of RDA heads
    const int64_t d_inner  = n_head * head_dim;
    const int64_t rank     = hparams.ssm_dt_rank_f;    // low-rank gate width

    cur = llm_build_context::llm_build_norm(ctx0, cur, hparams, layer.attn_norm, nullptr, LLM_NORM_RMS, cb, il);

    // single projection laid out as [q | k | v | z]
    ggml_tensor * qkvg = llm_build_context::llm_build_lora_mm(lctx, ctx0, layer.wqkv, cur);
    cb(qkvg, "rda_qkvg", il);
    ggml_tensor * qkv_mixed = ggml_view_2d(ctx0, qkvg, 3*d_inner, n_tok, qkvg->nb[1], 0);
    ggml_tensor * z         = ggml_cont(ctx0, ggml_view_2d(ctx0, qkvg, d_inner, n_tok, qkvg->nb[1], 3*d_inner*qkvg->nb[0]));
    cb(qkv_mixed, "rda_qkv", il);
    cb(z, "rda_z", il);

    // ssm_f_a rows: [f_a (decay rank) | beta | beta + rda_delta]
    ggml_tensor * fab = llm_build_context::llm_build_lora_mm(lctx, ctx0, layer.ssm_f_a, cur);
    cb(fab, "rda_fab", il);
    ggml_tensor * f_a = ggml_view_2d(ctx0, fab, rank,   n_tok, fab->nb[1], 0);
    ggml_tensor * beta  = ggml_view_2d(ctx0, fab, n_head, n_tok, fab->nb[1], rank*fab->nb[0]);
    ggml_tensor * write = ggml_view_2d(ctx0, fab, n_head, n_tok, fab->nb[1], (rank + n_head)*fab->nb[0]);
    cb(f_a, "rda_f_a", il);

    // raw beta logits; delta = write - beta
    ggml_tensor * rda_delta = ggml_sub(ctx0, write, beta);
    beta      = ggml_reshape_4d(ctx0, ggml_cont(ctx0, beta),      n_head, 1, n_tok, 1);
    rda_delta = ggml_reshape_4d(ctx0, ggml_cont(ctx0, rda_delta), n_head, 1, n_tok, 1);

    ggml_tensor * log_decay = llm_build_context::llm_build_lora_mm(lctx, ctx0, layer.ssm_f_b, f_a);
    cb(log_decay, "rda_log_decay", il);
    log_decay = ggml_add(ctx0, log_decay, layer.ssm_dt_b);
    log_decay = ggml_scale(ctx0, ggml_sigmoid(ctx0, log_decay), hparams.kda_gate_lower_bound);
    log_decay = ggml_reshape_4d(ctx0, log_decay, head_dim, n_head, n_tok, 1);
    cb(log_decay, "rda_log_decay", il);

    const uint32_t qnext_state_slots = llm_build_context::llama_kv_qnext_state_slots(kv_self);
    ggml_tensor * per_step_ckpt = nullptr;
    if (save_per_step_states && il < (int) kv_self.ckpt.per_step_ssm.size()) {
        per_step_ckpt = kv_self.ckpt.per_step_ssm[il].front();
    }
    ggml_tensor * per_step_conv = save_per_step_states && il < (int) kv_self.ckpt.per_step_conv.size() &&
            !kv_self.ckpt.per_step_conv[il].empty()
        ? kv_self.ckpt.per_step_conv[il].front() : nullptr;

    auto output = build_qkv(ctx0, kv_self.s_l[il], layer.ssm_conv1d, qkv_mixed, inp_s_seq_qnext,
            beta, log_decay,
            head_dim, n_head, head_dim, n_head, hparams.ssm_d_conv,
            state_seq_id_local, qnext_state_slots, reset_state_local,
            hparams.f_norm_rms_eps, 1, il, cb, gf, per_step_ckpt, per_step_conv, rda_delta);
    cb(output, "rda_output", il);

    // Raon-1 nano output gate is sigmoid
    ggml_tensor * gated_output = build_gated_output(lctx, ctx0, layer.ssm_norm, layer.wo,
            ggml_cont(ctx0, output), z, head_dim, n_head, n_tok, il, cb, GGML_UNARY_OP_SIGMOID);

    if (inp_out_ids) {
        gated_output = ggml_get_rows(ctx0, gated_output, inp_out_ids);
        cur          = ggml_get_rows(ctx0, cur,          inp_out_ids);
    }
    ggml_tensor * out = add_residual ? ggml_add(ctx0, gated_output, cur) : gated_output;
    cb(out, "ssm_output", il);
    return out;
}

void delta_net::build_inputs(ggml_context * ctx0, const llm_build_cb & cb) const {
    if (all_same_seq) {
        lctx.inp_s_seq_qnext = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, 1, batch.n_tokens);
    } else {
        lctx.inp_s_seq_qnext = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, batch.n_tokens);
        lctx.inp_s_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, batch.n_tokens);
        cb(lctx.inp_s_mask, "inp_s_mask", -1);
        ggml_set_input(lctx.inp_s_mask);
    }
    cb(lctx.inp_s_seq_qnext, "inp_s_seq_qnext", -1);
    ggml_set_input(lctx.inp_s_seq_qnext);
}

ggml_tensor * delta_net::build_gdp(ggml_context * ctx0, ggml_cgraph * gf, ggml_tensor * input,
        int il, const llm_build_cb & cb) const {
    const auto & hp = lctx.model.hparams;
    const auto & layer = lctx.model.layers[il];
    const auto & kv = lctx.kv_self;
    const int heads = hp.ssm_dt_rank;
    const int width = hp.ssm_d_inner / heads;
    const int count = batch.n_tokens;
    const int n_seqs = all_same_seq ? 1 : count;
    auto [qkv, z] = build_kda_qkvz(lctx, ctx0, layer.wqkv, layer.wq, layer.wk, layer.wv, layer.wqkv_gate, nullptr,
            input, il, cb, gf);
    auto [beta, decay] = build_beta_gate(lctx, ctx0, nullptr, layer.ssm_beta, layer.ssm_alpha,
            layer.ssm_dt, layer.ssm_a, hp.ssm_n_group, heads, n_seqs, input, il, cb, gf);
    if (!all_same_seq) {
        qkv = ggml_reshape_3d(ctx0, qkv, qkv->ne[0], 1, n_seqs);
    }

    const bool save = save_per_step_states && all_same_seq;
    auto y = build_qkv(ctx0, kv.s_l[il], layer.ssm_conv1d, qkv, lctx.inp_s_seq_qnext, beta, decay,
            hp.ssm_d_state, hp.ssm_n_group, width, heads, hp.ssm_d_conv,
            state_slot(0), llm_build_context::llama_kv_qnext_state_slots(kv),
            batch.pos && batch.pos[0] == 0, 1e-6f, 0, il, cb, gf,
            save ? kv.ckpt.per_step_ssm[il].front() : nullptr,
            save ? kv.ckpt.per_step_conv[il].front() : nullptr);

    y = ggml_fused_mul_unary(ctx0, z, y, GGML_UNARY_OP_SILU);
#if defined(GGML_USE_METAL) || defined(GGML_USE_VULKAN)
    y = ggml_rms_norm(ctx0, ggml_reshape_2d(ctx0, y, hp.ssm_d_inner / hp.ssm_n_group, hp.ssm_n_group * count), hp.f_norm_rms_eps);
    y = ggml_mul(ctx0, ggml_reshape_2d(ctx0, y, hp.ssm_d_inner, count), layer.ssm_norm);
#else
    y = ggml_fused_grouped_rms_norm(ctx0, y, layer.ssm_norm, hp.f_norm_rms_eps, hp.ssm_n_group);
#endif
    auto out = llm_build_context::llm_build_lora_mm(lctx, ctx0, layer.ssm_out, y);
    cb(out, "gdb_out", il);
    return out;
}
