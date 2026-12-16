#include "../llama-build-context.h"
#include "../llama-context.h"
#include "../llama-model.h"
#include "../llama-rma.h"

#include "ggml.h"

static void llama_rma_compute(
        ggml_tensor * dst,
        const ggml_tensor * query,
        const ggml_tensor * kv,
        const ggml_tensor * control,
        int ith, int nth, void * userdata) {
    auto & op = *static_cast<llama_rma_op *>(userdata);
    GGML_ASSERT(query->type   == GGML_TYPE_F32);
    GGML_ASSERT(kv->type      == GGML_TYPE_F32);
    GGML_ASSERT(control->type == GGML_TYPE_F32);
    const int32_t n_tasks = std::min<int32_t>(nth, op.heads);
    if (ith >= n_tasks) {
        return;
    }
    GGML_ASSERT(size_t(n_tasks) <= op.logits.size());
    GGML_ASSERT(size_t(op.heads) * op.dim <= op.other.size());

    const int64_t n_tokens = query->ne[1];
    float * logits = op.logits[ith].data();
    GGML_ASSERT(size_t(op.logits[ith].size()) >= size_t(op.capacity));

    for (int64_t t = 0; t < n_tokens; ++t) {
        const float * q = reinterpret_cast<const float *>(static_cast<const char *>(query->data)   + t * query->nb[1]);
        const float * k = reinterpret_cast<const float *>(static_cast<const char *>(kv->data)      + t * kv->nb[1]);
        const float * c = reinterpret_cast<const float *>(static_cast<const char *>(control->data) + t * control->nb[1]);
        float       * o = reinterpret_cast<      float *>(static_cast<      char *>(dst->data)     + t * dst->nb[1]);

        const int32_t position = int32_t(c[op.groups]);
        const int32_t count    = int32_t(c[op.groups + 1]);
        GGML_ASSERT(count >= 0 && op.groups + 2 + count <= control->ne[0]);

        if (count != 1) {
            op.barrier.wait(n_tasks);
            if (ith == 0) {
                if (count == 0) {
                    std::fill_n(o, size_t(op.heads) * op.dim, 0.0f);
                    op.error = false;
                } else try {
                    for (int32_t s = 0; s < count; ++s) {
                        const int32_t seq_id = int32_t(c[op.groups + 2 + s]);
                        auto & layers = op.cache->sequences[seq_id];
                        auto it = layers.find(op.layer);
                        if (it == layers.end()) {
                            it = layers.emplace(op.layer, llama_rma_state(
                                    op.groups, op.heads, op.dim, op.capacity, op.chunk)).first;
                        }
                        it->second.step(s == 0 ? o : op.other.data(), q, k, c, position, op.logits[0].data());
                    }
                    op.error = false;
                } catch (...) {
                    op.error = true;
                }
            }
            op.barrier.wait(n_tasks);
            if (op.error) {
                throw std::runtime_error("RMA position mismatch");
            }
            continue;
        }

        const int32_t seq_id = int32_t(c[op.groups + 2]);
        if (ith == 0) {
            auto & layers = op.cache->sequences[seq_id];
            auto it = layers.find(op.layer);
            if (it == layers.end()) {
                it = layers.emplace(op.layer, llama_rma_state(
                        op.groups, op.heads, op.dim, op.capacity, op.chunk)).first;
            }
            auto * st = &it->second;
            if (position == 0) {
                st->reset();
            }
            op.error = position != st->next_position;
            op.current = st;
        }
        op.barrier.wait(n_tasks);
        if (op.error) {
            throw std::runtime_error("RMA position mismatch");
        }

        llama_rma_state * st = op.current;
        st->read_heads(o, q, logits, ith, n_tasks);
        op.barrier.wait(n_tasks);

        if (ith == 0) {
            st->update(k, c, position);
        }
    }
}

static ggml_tensor * llama_rma_f32(ggml_context * ctx, ggml_tensor * t) {
    return t->type == GGML_TYPE_F32 ? t : ggml_cast(ctx, t, GGML_TYPE_F32);
}

ggml_cgraph * llm_build_context::build_edgerock() {
    return build_qwen35();
}

ggml_tensor * llm_build_context::build_rma_layer(
        ggml_tensor * residual,
        ggml_tensor * inp_pos,
        int il,
        ggml_tensor * metadata,
        ggml_tensor * out_ids) {
    const auto & layer = model.layers[il];
    const auto & w     = layer.rma;

    const int64_t dim     = hparams.n_embd_head_v(il);
    const int64_t heads   = hparams.n_head(il);
    const int64_t groups  = hparams.n_head_kv(il);

    GGML_ASSERT(w.input_norm && w.q_norm && w.k_norm && w.q_proj && w.k_proj && w.v_proj && w.o_proj &&
                w.write_gate_proj && w.write_up_proj && w.write_down_proj &&
                w.admission_down && w.admission_up && w.read_scale && w.read_gate_weight && w.read_gate_bias);
    GGML_ASSERT(il < int(kv_self.rma_ops.size()) && kv_self.rma_ops[il].cache != nullptr);

    auto * u = llm_build_norm(ctx0, residual, hparams, w.input_norm, nullptr, LLM_NORM_RMS, cb, il);
    cb(u, "rma_norm", il);

    // Query + gate from the pre-RoPE query.
    auto * q = ggml_reshape_3d(ctx0, llm_build_lora_mm(lctx, ctx0, w.q_proj, u), dim, heads, n_tokens);
    q = llm_build_norm(ctx0, q, hparams, w.q_norm, nullptr, LLM_NORM_RMS, cb, il);
    cb(q, "rma_q_normed", il);

    auto * gate = ggml_sum_rows(ctx0, ggml_mul(ctx0, q, w.read_gate_weight));
    gate = ggml_scale(ctx0, gate, 1.0f / sqrtf(float(dim)));
    gate = ggml_reshape_2d(ctx0, gate, heads, n_tokens);
    gate = ggml_sigmoid(ctx0, ggml_add(ctx0, gate, w.read_gate_bias));
    gate = ggml_mul(ctx0, gate, ggml_scale(ctx0, ggml_tanh(ctx0, w.read_scale), 2.0f));
    cb(gate, "rma_read_gate", il);

    int sections[4];
    std::copy(hparams.rope_sections.begin(), hparams.rope_sections.begin() + GGML_MROPE_SECTIONS, sections);
    q = ggml_rope_multi(ctx0, q, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);
    cb(q, "rma_q", il);

    // Writer.
    auto * writer = ggml_mul(ctx0,
            ggml_silu(ctx0, llm_build_lora_mm(lctx, ctx0, w.write_gate_proj, u)),
            llm_build_lora_mm(lctx, ctx0, w.write_up_proj, u));
    auto * z = ggml_add(ctx0, u, llm_build_lora_mm(lctx, ctx0, w.write_down_proj, writer));
    cb(z, "rma_writer", il);

    auto * k = ggml_reshape_3d(ctx0, llm_build_lora_mm(lctx, ctx0, w.k_proj, z), dim, groups, n_tokens);
    k = llm_build_norm(ctx0, k, hparams, w.k_norm, nullptr, LLM_NORM_RMS, cb, il);
    k = ggml_rope_multi(ctx0, k, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);
    cb(k, "rma_k", il);

    auto * v = llm_build_lora_mm(lctx, ctx0, w.v_proj, z);
    cb(v, "rma_v", il);

    auto * kv = ggml_concat(ctx0,
            ggml_reshape_2d(ctx0, k, dim * groups, n_tokens),
            v, 0);
    cb(kv, "rma_kv", il);

    // Admission scores + sequence metadata.
    auto * score = llm_build_lora_mm(lctx, ctx0, w.admission_up,
            ggml_silu(ctx0, llm_build_lora_mm(lctx, ctx0, w.admission_down, u)));
    auto * control = ggml_concat(ctx0, score, metadata, 0);
    cb(control, "rma_control", il);

    auto * q_flat = llama_rma_f32(ctx0, ggml_reshape_2d(ctx0, q, dim * heads, n_tokens));
    kv       = llama_rma_f32(ctx0, kv);
    control  = llama_rma_f32(ctx0, control);

    auto * op = const_cast<llama_rma_op *>(&kv_self.rma_ops[il]);
    const int n_rma_tasks = op->heads;
    auto * read = ggml_map_custom3(ctx0, q_flat, kv, control, llama_rma_compute, n_rma_tasks, op);
    cb(read, "rma_read", il);

    // Crop before gate multiply and o_proj.
    int64_t n_out = n_tokens;
    if (out_ids) {
        read = ggml_get_rows(ctx0, read, out_ids);
        gate = ggml_get_rows(ctx0, gate, out_ids);
        n_out = out_ids->ne[0];
        cb(read, "rma_read_selected", il);
    }
    read = ggml_reshape_3d(ctx0, read, dim, heads, n_out);
    read = ggml_mul(ctx0, read, ggml_reshape_3d(ctx0, gate, 1, heads, n_out));
    read = ggml_reshape_2d(ctx0, read, dim * heads, n_out);
    auto * out = llm_build_lora_mm(lctx, ctx0, w.o_proj, read);
    cb(out, "rma_out", il);
    return out;
}
