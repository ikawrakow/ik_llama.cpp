#include "llama-build-context.h"
#include "llama-hparams.h"
#include "llama-cparams.h"
#include "llama-model.h"
#include "llama-context.h"
#include "llama-moe-cache.h"
#include "llama-moe-cache-policy.h"
#include "llama-delta-net.h"

#include "ggml.h"

#include <unordered_set>
#include <algorithm>
#include <functional>

ggml_tensor * llm_build_context::build_conv_window(ggml_cgraph * gf, ggml_tensor * past, ggml_tensor * x,
        int il, int channel_offset) {
    auto window = ggml_concat(ctx0, past, ggml_transpose(ctx0, x), 0);
    const auto & ckpt = kv_self.ckpt;
    if (ckpt.conv_offset >= 0) {
        auto snapshot = ckpt.conv_windows[il];
        auto dest = ggml_view_2d(ctx0, snapshot, window->ne[0], window->ne[1], snapshot->nb[1],
                ckpt.conv_slot * snapshot->nb[2] + channel_offset * snapshot->nb[1] + ckpt.conv_offset * window->nb[0]);
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, window, dest));
    }
    return window;
}

uint32_t llm_build_context::llama_kv_qnext_state_slots(const llama_kv_cache & kv_self) {
    uint32_t n_slots = 0;

    for (const ggml_tensor * t : kv_self.s_l) {
        if (t == nullptr) {
            continue;
        }

        const uint32_t layer_slots = (uint32_t) t->ne[1];
        if (n_slots == 0) {
            n_slots = layer_slots;
        } else {
            GGML_ASSERT(n_slots == layer_slots);
        }
    }

    return n_slots;
}

llm_build_context::llm_build_context(
        llama_context  & lctx,
    const llama_batch  & batch,
    const llm_build_cb & cb,
    bool   worst_case,
    bool   warmup,
    int    n_outputs_,
    bool   clear_lctx_inputs,
    std::vector<uint8_t> * buf_compute_meta_override) :
        model            (lctx.model),
        lctx             (lctx),
        hparams          (model.hparams),
        cparams          (lctx.cparams),
        batch            (batch),
        kv_self          (lctx.kv_self),
        n_embd           (hparams.n_embd),
        n_layer          (hparams.n_layer),
        n_rot            (hparams.n_rot),
        n_ctx            (cparams.n_ctx),
        n_head           (hparams.n_head()),
        n_head_kv        (hparams.n_head_kv()),
        n_embd_head_k    (hparams.n_embd_head_k(0)),
        n_embd_k_gqa     (hparams.n_embd_k_gqa()),
        n_embd_head_v    (hparams.n_embd_head_v(0)),
        n_embd_v_gqa     (hparams.n_embd_v_gqa()),
        n_expert         (hparams.n_expert),
        n_expert_used    (warmup ? hparams.n_expert : hparams.n_expert_used),
        freq_base        (cparams.rope_freq_base),
        freq_scale       (cparams.rope_freq_scale),
        ext_factor       (cparams.yarn_ext_factor),
        attn_factor      (cparams.yarn_attn_factor),
        beta_fast        (cparams.yarn_beta_fast),
        beta_slow        (cparams.yarn_beta_slow),
        norm_eps         (hparams.f_norm_eps),
        norm_rms_eps     (hparams.f_norm_rms_eps),
        n_tokens         (batch.n_tokens),
        n_tokens_seg     (batch.n_tokens),
        n_kv             (worst_case ? kv_self.size : kv_self.n),
        n_outputs        (worst_case ? n_outputs_ > 0 ? n_outputs_ : n_tokens : lctx.n_outputs),
        n_outputs_enc    (worst_case ? n_tokens : lctx.embd_enc.size() / hparams.n_embd),
        kv_head          (worst_case ? (kv_self.recurrent ? 0 : kv_self.size - n_tokens) : kv_self.head),
        swa_head         (!kv_self.any_compacted() ? kv_head :
                          worst_case ? (int32_t) (kv_self.size_swa - n_tokens) : (int32_t) kv_self.head_swa),
        n_ctx_orig       (cparams.n_ctx_orig_yarn),
        flash_attn       (cparams.flash_attn),
        mla_attn         (cparams.mla_attn),
        attn_max_batch   (cparams.attn_max_batch),
        fused_moe_up_gate(cparams.fused_moe_up_gate),
        grouped_expert_routing(cparams.grouped_expert_routing),
        fused_up_gate    (cparams.fused_up_gate),
        fused_mmad       (cparams.fused_mmad),
        rope_cache       (cparams.rope_cache),
        k_cache_hadamard (cparams.k_cache_hadamard),
        split_mode_graph_scheduling (cparams.split_mode_graph_scheduling),
        min_experts      (cparams.min_experts),
        thresh_experts   (cparams.thresh_experts),
        pooling_type     (cparams.pooling_type),
        rope_type        (hparams.rope_type),
        clear_lctx_inputs(clear_lctx_inputs),
        worst_case       (worst_case),
        cb               (cb),
        buf_compute_meta (buf_compute_meta_override ? *buf_compute_meta_override : lctx.buf_compute_meta) {
            // all initializations should be done in init()
}

void llm_build_context::init() {
    // a new graph is being built: drop the previous graph's rotated-activation memo
    // (the cached tensors live in the previous graph's context)
    lctx.hadamard_memo.clear();

    struct ggml_init_params params = {
        /*.mem_size   =*/ buf_compute_meta.size(),
        /*.mem_buffer =*/ buf_compute_meta.data(),
        /*.no_alloc   =*/ true,
    };

    ctx0 = ggml_init(params);

    if (clear_lctx_inputs) {
        lctx.inp_tokens      = nullptr;
        lctx.inp_embd        = nullptr;
        lctx.inp_pos         = nullptr;
        lctx.inp_out_ids     = nullptr;
        lctx.inp_KQ_mask     = nullptr;
        lctx.inp_KQ_mask_swa = nullptr;
        lctx.inp_KQ_mask_swa_win = nullptr;
        lctx.swa_window_view = {};
        lctx.inp_K_shift     = nullptr;
        lctx.inp_mean        = nullptr;
        lctx.inp_cls         = nullptr;
        lctx.inp_s_copy      = nullptr;
        lctx.inp_s_mask      = nullptr;
        lctx.inp_s_seq       = nullptr;
        lctx.inp_s_seq_qnext = nullptr;
        lctx.inp_ssm_ids     = nullptr;
        lctx.inp_pos_bucket    = nullptr;
        lctx.inp_embd_enc      = nullptr;
        lctx.inp_KQ_mask_cross = nullptr;
        lctx.inp_dsa_sink      = nullptr;
        lctx.inp_kpool_cells     = nullptr;
        lctx.inp_kpool_bias      = nullptr;
        lctx.inp_kpool_tail      = nullptr;
        lctx.inp_kpool_ape_slots = nullptr;
        lctx.inp_kpool_win_cells = nullptr;
        lctx.inp_kpool_win_pools = nullptr;
        lctx.inp_msa_cells       = nullptr;
        lctx.inp_msa_bias        = nullptr;
        lctx.inp_mtp_carry     = nullptr;
        lctx.inp_qsa.clear();
        lctx.dflash.inputs.target_features = nullptr;
        lctx.dflash.inputs.pos_ctx = nullptr;
        lctx.dflash.inputs.kq_mask = nullptr;
        lctx.dsv4.inputs.raw_k_write_src_idxs = nullptr;
        lctx.dsv4.inputs.raw_k_write_idxs = nullptr;
        lctx.dsv4.inputs.raw_k_read_idxs = nullptr;
        lctx.dsv4.inputs.csa = {};
        lctx.dsv4.inputs.hca = {};
        lctx.dsv4.inputs.lid = {};
    }
}

void llm_build_context::free() {
    lctx.cvec.graph = nullptr;
    if (ctx0) {
        ggml_free(ctx0);
        ctx0 = nullptr;
    }
}

bool llm_build_context::supports_op(const ggml_tensor * op) const {
    for (ggml_backend_t backend : lctx.backends) {
        if (ggml_backend_supports_op(backend, op)) {
            return true;
        }
    }
    return false;
}

ggml_cgraph * llm_build_context::build_k_shift() {
    struct ggml_cgraph * gf = ggml_new_graph_custom(ctx0, model.max_nodes(n_tokens), false);

    GGML_ASSERT(kv_self.size == n_ctx);

    const auto & rope_type_shift = hparams.rope_type == LLAMA_ROPE_TYPE_MROPE || hparams.rope_type == LLAMA_ROPE_TYPE_IMROPE
        // @ngxson : this is a workaround
        // for M-RoPE, we want to rotate the whole vector when doing KV shift
        // a normal RoPE should work, we just need to use the correct ordering
        // ref: https://github.com/ggml-org/llama.cpp/pull/13870
        ? LLAMA_ROPE_TYPE_NEOX
        : hparams.rope_type;

    const float yarn_attn_factor_shift = model.arch == LLM_ARCH_DEEPSEEK2 || llm_arch_is_dsv4(model.arch) || model.arch == LLM_ARCH_MISTRAL4
        ? 1.0f / (1.0f + 0.1f * logf(1.0f / freq_scale))
        : cparams.yarn_attn_factor;

    lctx.inp_K_shift = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_ctx);
    cb(lctx.inp_K_shift, "K_shift", -1);
    ggml_set_input(lctx.inp_K_shift);

    const int n_kv_layers = model.mtp ? hparams.n_layer : hparams.n_layer - hparams.nextn_predict_layers;
    for (int il = 0; il < n_kv_layers; ++il) {
        if (llm_arch_is_hybrid(model.arch) && hparams.is_recurrent(il)) {
            continue;
        }
        if (kv_self.k_l[il] == nullptr) {
            continue;
        }
        // NoPE layer: no K rotation
        if (!hparams.has_rope(il)) {
            continue;
        }
        const int64_t n_head_kv = hparams.n_head_kv(il);
        const int64_t n_embd_head_k_l = hparams.n_embd_head_k(il);
        const int     n_rot_l = hparams.rope_n_rot(il);
        float freq_base_l  = hparams.swa_layers[il] ? hparams.rope_freq_base_train_swa  : freq_base;
        float freq_scale_l = hparams.swa_layers[il] ? hparams.rope_freq_scale_train_swa : freq_scale;
        if (hparams.has_rope_freq_base_per_layer) {
            freq_base_l = hparams.rope_freq_base_per_layer[il];
        }
        struct ggml_tensor * rope_factors = nullptr;
        const uint32_t apply_mask = hparams.rope_scaling_apply_mask;
        if ((hparams.swa_layers[il] && (apply_mask & 0x2)) || (!hparams.swa_layers[il] && (apply_mask & 0x1))) {
            rope_factors = build_rope_factors(il);
        }
        struct ggml_tensor * k =
            ggml_view_3d(ctx0, kv_self.k_l[il],
                    n_embd_head_k_l, n_head_kv, n_ctx,
                    ggml_row_size(kv_self.k_l[il]->type, n_embd_head_k_l),
                    n_head_kv*ggml_row_size(kv_self.k_l[il]->type, n_embd_head_k_l),
                    0);

        struct ggml_tensor * tmp;
        const int hadamard_size = k_cache_hadamard ? model.hadamard_size_k(il) : 0;
        if (ggml_is_quantized(k->type) || hadamard_size > 0) {
            // dequantize to f32 -> RoPE -> quantize back
            tmp = ggml_cast(ctx0, k, GGML_TYPE_F32);
            cb(tmp, "K_f32", il);
            for (auto * backend : lctx.backends) {
                // Figure out which backend KV cache belongs to
                if (ggml_backend_supports_buft(backend, lctx.model.buft_layer[il].buft)) {
                    ggml_backend_sched_set_tensor_backend(lctx.sched, tmp, backend);
                    break;
                }
            }
            if (hadamard_size > 0) tmp = ggml_hadamard(ctx0, tmp, hadamard_size);
            tmp = ggml_rope_ext_inplace(ctx0, tmp,
                    lctx.inp_K_shift, rope_factors, n_rot_l, rope_type_shift, n_ctx_orig, freq_base_l, freq_scale_l,
                    ext_factor, yarn_attn_factor_shift, beta_fast, beta_slow);
            if (hadamard_size > 0) tmp = ggml_hadamard(ctx0, tmp, hadamard_size);
            cb(tmp, "K_shifted_f32", il);
            tmp = ggml_cpy(ctx0, tmp, k);
        } else {
            // we rotate only the first n_rot dimensions
            tmp = ggml_rope_ext_inplace(ctx0, k,
                    lctx.inp_K_shift, rope_factors, n_rot_l, rope_type_shift, n_ctx_orig, freq_base_l, freq_scale_l,
                    ext_factor, yarn_attn_factor_shift, beta_fast, beta_slow);
        }
        cb(tmp, "K_shifted", il);
        ggml_build_forward_expand(gf, tmp);
    }

    // DSA lightning-indexer key cache (GLM-5.2 / DeepSeek-V3.2): the persistent indexer keys in
    // kv_self.kr_l[il] are RoPE-position-encoded at write time (build_deepseek2_dsa_indexer rotates
    // the first rope_dim dims with the cell's absolute pos), so a context-shift that re-RoPEs the
    // main K cache MUST apply the identical delta-rotation to the indexer keys, or query/key
    // rotations desync and the indexer top-k silently degrades. We mirror the main K-shift here.
    //
    // Subtlety: the cached key is H * concat(RoPE(k_pe,pos), k_nope), where H is the symmetric
    // orthonormal Walsh-Hadamard rotation applied AFTER RoPE (head-wide, mixing pe+nope dims). So we
    // cannot RoPE the cached key directly. We un-rotate by H (H==H^T, H*H==I), RoPE-delta the pe
    // sub-block, then re-rotate by H. This is exact because (a) for this model ext_factor==0 and
    // attn_factor==1 (no YaRN: GLM-DSA carries no rope-scaling metadata), so NEOX RoPE is a pure
    // rotation and composable: RoPE(x,pos+delta)==RoPE(RoPE(x,pos),delta); and (b) when the Hadamard
    // is disabled (DSA_HADAMARD_DISABLE) the un/re-rotate by H is simply absent (kr_had==false).
    //
    // NOTE (engine gate): build_k_shift only runs after get_can_shift() passes, which currently
    // returns FALSE for ALL MLA models (llama.cpp llama_kv_cache_update_internal -> get_can_shift:
    // is_mla_model() includes GLM_DSA). So on GLM-5.2 a RoPE context-shift is refused by the engine
    // (decode returns 1 == "failed to eval") BEFORE any kr_l graph is built, identically with or
    // without the indexer. This block is therefore correct-and-dormant: it never executes on the
    // current MLA path, but keeps the indexer keys consistent the instant MLA K-shift is ever enabled.
    // It is NOT a way for the indexer to desync — the shift simply does not happen for MLA.
    // MiniMax-M3 caches its indexer keys the same way, without the Hadamard, and is not MLA, so there it runs.
    if ((model.arch == LLM_ARCH_GLM_DSA || model.arch == LLM_ARCH_MINIMAX_M3) &&
            hparams.indexer_head_size > 0 && !kv_self.kr_l.empty()) {
        const int64_t head_size = hparams.indexer_head_size;
        const int64_t rope_dim  = n_rot;              // n_embd_head_qk_rope (indexer pe dims)
        const int64_t nope_dim  = head_size - rope_dim;

        // Hadamard size used by the forward indexer: largest power-of-2 divisor of head_size that
        // spans the full head row (else the forward path skips it). Rebuild the same matrix here so
        // we can un/re-rotate the cached key. Must match build_deepseek2_dsa_indexer exactly.
        bool do_hadamard = false;
        static const bool dsa_had_disable = getenv("DSA_HADAMARD_DISABLE") != nullptr;
        if (model.arch == LLM_ARCH_GLM_DSA && lctx.cparams.dsa_indexer_hadamard && !dsa_had_disable) {
            GGML_ASSERT((head_size & ~(head_size-1)) == head_size);
            do_hadamard = true;
        }
        int64_t nrot = 1;
        while ((nrot * 2) <= head_size && head_size % (nrot * 2) == 0) nrot *= 2;

        for (int il = 0; il < n_layer; ++il) {
            if ((size_t) il >= kv_self.kr_l.size() || kv_self.kr_l[il] == nullptr) {
                continue;
            }
            ggml_tensor * kr = kv_self.kr_l[il]; // {head_size, kv_size} F16
            // The indexer forward RoPE (build_deepseek2_dsa_indexer) passes rope_factors==nullptr;
            // mirror that exactly here so the delta-rotation matches the encoding.
            struct ggml_tensor * rope_factors = nullptr;

            // {head_size, kv_size} -> work in F32 for the rotation, write back F16.
            ggml_tensor * kr_f32 = ggml_cast(ctx0, kr, GGML_TYPE_F32);
            for (auto * backend : lctx.backends) {
                if (ggml_backend_supports_buft(backend, lctx.model.buft_layer[il].buft)) {
                    ggml_backend_sched_set_tensor_backend(lctx.sched, kr_f32, backend);
                    break;
                }
            }
            cb(kr_f32, "kr_f32", il);

            // un-Hadamard: H * kr  ==  concat(RoPE(k_pe,pos), k_nope)  (H symmetric/orthonormal).
            if (do_hadamard) {
                kr_f32 = ggml_hadamard(ctx0, kr_f32, head_size);
                cb(kr_f32, "kr_unhad", il);
            }

            // view the pe sub-block {rope_dim, 1, kv_size} and the nope sub-block {nope_dim,1,kv_size}.
            ggml_tensor * kr_pe = ggml_view_3d(ctx0, kr_f32, rope_dim, 1, n_ctx,
                    ggml_row_size(kr_f32->type, head_size),
                    ggml_row_size(kr_f32->type, head_size), 0);
            ggml_tensor * kr_nope = ggml_view_3d(ctx0, kr_f32, nope_dim, 1, n_ctx,
                    ggml_row_size(kr_f32->type, head_size),
                    ggml_row_size(kr_f32->type, head_size),
                    ggml_row_size(kr_f32->type, rope_dim));
            // RoPE the pe block by the per-cell delta (inp_K_shift holds cells[i].delta) into a NEW
            // tensor (non-in-place; ggml_cont copies the view first to avoid aliasing the source).
            // NEOX, identical params to the indexer forward RoPE.
            ggml_tensor * kr_pe_rot = ggml_rope_ext(ctx0, ggml_cont(ctx0, kr_pe),
                    lctx.inp_K_shift, rope_factors, n_rot, LLAMA_ROPE_TYPE_NEOX, n_ctx_orig,
                    freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
            cb(kr_pe_rot, "kr_pe_shifted", il);

            // reassemble {head_size, 1, kv_size} = concat(rotated pe, untouched nope) along dim0.
            ggml_tensor * kr_cat = ggml_concat(ctx0, kr_pe_rot, ggml_cont(ctx0, kr_nope), 0);
            kr_cat = ggml_reshape_2d(ctx0, kr_cat, head_size, n_ctx);
            cb(kr_cat, "kr_cat_shifted", il);

            // re-Hadamard: H * concat(RoPE(k_pe,pos+delta), k_nope) == the new cached key.
            ggml_tensor * kr_new = kr_cat;
            if (do_hadamard) {
                kr_new = ggml_hadamard(ctx0, kr_cat, head_size);
                cb(kr_new, "kr_rehad", il);
            }
            // write back into the F16 cache.
            ggml_tensor * kr_back = ggml_cpy(ctx0, kr_new, kr);
            cb(kr_back, "kr_shifted", il);
            ggml_build_forward_expand(gf, kr_back);
        }
    }

    return gf;
}

ggml_cgraph * llm_build_context::build_s_copy() {
    struct ggml_cgraph * gf = ggml_new_graph_custom(ctx0, model.max_nodes(n_tokens), false);

    const uint32_t qnext_state_slots = llama_kv_qnext_state_slots(kv_self);
    const bool has_qnext_state = qnext_state_slots > 0;
    GGML_ASSERT(kv_self.recurrent || has_qnext_state);

    struct ggml_tensor * state_copy = build_inp_s_copy();

    for (int il = 0; il < n_layer; ++il) {
        if (kv_self.recurrent) {
            // pure recurrent layers keep the rolling conv state in k_l; the SSM state is in s_l below
            struct ggml_tensor * conv_states = ggml_reshape_2d(ctx0, kv_self.k_l[il], hparams.n_embd_k_s(), kv_self.size);
            conv_states = ggml_get_rows(ctx0, conv_states, state_copy);
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, conv_states, kv_self.k_l[il]));
        }

        if (kv_self.s_l.size() > (size_t) il && kv_self.s_l[il] != nullptr) {
            // a layer holding a per-layer-embedding conv window does not have rows of n_embd_v_s()
            struct ggml_tensor * qnext_states_all = ggml_reshape_2d(ctx0, kv_self.s_l[il], kv_self.s_l[il]->ne[0], kv_self.s_l[il]->ne[1]);
            GGML_ASSERT((uint32_t) qnext_states_all->ne[1] == qnext_state_slots);
            struct ggml_tensor * qnext_state_copy = ggml_view_1d(ctx0, state_copy, qnext_state_slots, 0);
            struct ggml_tensor * qnext_states = ggml_get_rows(ctx0, qnext_states_all, qnext_state_copy);

            ggml_build_forward_expand(gf, ggml_cpy(ctx0, qnext_states, kv_self.s_l[il]));
        }
    }

    return gf;
}

ggml_cgraph * llm_build_context::build_defrag(const std::vector<uint32_t> & ids) {
    struct ggml_cgraph * gf = ggml_new_graph_custom(ctx0, model.max_nodes(n_tokens), false);

    const int n_kv_layers = kv_self.k_l.size();
    for (uint32_t i = 0; i < ids.size(); ++i) {
        const uint32_t id = ids[i];

        if (i == id || id == ids.size()) {
            continue;
        }

        uint32_t nm = 1;

        while (i + nm < ids.size() && ids[i + nm] == id + nm) {
            nm++;
        }

        for (int il = 0; il < n_kv_layers; ++il) {
            if (llm_arch_is_hybrid(model.arch) && hparams.is_recurrent(il)) {
                continue;
            }
            if (kv_self.k_l[il] == nullptr) {
                continue;
            }
            const int64_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);
            const int64_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            ggml_tensor * view_k_src = ggml_view_2d(ctx0, kv_self.k_l[il],
                    n_embd_k_gqa, nm,
                    ggml_row_size(kv_self.k_l[il]->type, n_embd_k_gqa),
                    ggml_row_size(kv_self.k_l[il]->type, n_embd_k_gqa*i));

            ggml_tensor * view_k_dst = ggml_view_2d(ctx0, kv_self.k_l[il],
                    n_embd_k_gqa, nm,
                    ggml_row_size(kv_self.k_l[il]->type, n_embd_k_gqa),
                    ggml_row_size(kv_self.k_l[il]->type, n_embd_k_gqa*id));

            ggml_tensor * view_v_src = nullptr;
            ggml_tensor * view_v_dst = nullptr;

            if (kv_self.v_l.size() > il && kv_self.v_l[il] != nullptr) {
                // Note: with MLA the V cache may not be present.
                if (flash_attn) {
                    // NOTE: the V cache is not transposed when using flash attention
                    view_v_src = ggml_view_2d(ctx0, kv_self.v_l[il],
                            n_embd_v_gqa, nm,
                            ggml_row_size(kv_self.v_l[il]->type, n_embd_v_gqa),
                            ggml_row_size(kv_self.v_l[il]->type, n_embd_v_gqa*i));

                    view_v_dst = ggml_view_2d(ctx0, kv_self.v_l[il],
                            n_embd_v_gqa, nm,
                            ggml_row_size(kv_self.v_l[il]->type, n_embd_v_gqa),
                            ggml_row_size(kv_self.v_l[il]->type, n_embd_v_gqa*id));
                } else {
                    view_v_src = ggml_view_2d(ctx0, kv_self.v_l[il],
                            nm, n_embd_v_gqa,
                            ggml_row_size(kv_self.v_l[il]->type, kv_self.size),
                            ggml_row_size(kv_self.v_l[il]->type, i));

                    view_v_dst = ggml_view_2d(ctx0, kv_self.v_l[il],
                            nm, n_embd_v_gqa,
                            ggml_row_size(kv_self.v_l[il]->type, kv_self.size),
                            ggml_row_size(kv_self.v_l[il]->type, id));
                }
            }

            ggml_build_forward_expand(gf, ggml_cpy(ctx0, view_k_src, view_k_dst));
            if (view_v_src && view_v_dst) {
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, view_v_src, view_v_dst));
            }

            // DSA lightning-indexer key cache: move the indexer keys alongside k_l. Each cell's
            // indexer key (kr_l row, one per cache cell) must follow its cell, or after defrag the
            // kr_l rows no longer match the cells the indexer scores by cell index. The indexer key
            // is RoPE-encoded at its (unchanged) absolute pos, and defrag does NOT change pos, so a
            // plain row move is correct (no re-RoPE needed; only seq_add/K-shift change pos).
            if ((size_t) il < kv_self.kr_l.size() && kv_self.kr_l[il] != nullptr) {
                const int64_t head_size = hparams.indexer_head_size;
                ggml_tensor * view_kr_src = ggml_view_2d(ctx0, kv_self.kr_l[il],
                        head_size, nm,
                        ggml_row_size(kv_self.kr_l[il]->type, head_size),
                        ggml_row_size(kv_self.kr_l[il]->type, head_size*i));
                ggml_tensor * view_kr_dst = ggml_view_2d(ctx0, kv_self.kr_l[il],
                        head_size, nm,
                        ggml_row_size(kv_self.kr_l[il]->type, head_size),
                        ggml_row_size(kv_self.kr_l[il]->type, head_size*id));
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, view_kr_src, view_kr_dst));
            }
        }

        i += nm - 1;
    }

    //LLAMA_LOG_INFO("gf->n_nodes = %d\n", gf->n_nodes);

    return gf;
}

// defined below; declared here for use in the MTP embedding path
static struct ggml_tensor * llm_build_hadamard_rotate(
        struct ggml_context * ctx0,
        struct ggml_tensor * cur,
        const llama_hadamard_transform & t,
        bool inverse, bool fuse_signs);

struct ggml_tensor * llm_build_context::build_inp_embd_mtp(struct ggml_tensor * mtp_tok_embd) {
    struct ggml_tensor * cur = nullptr;

    lctx.inp_engram_gate_mask = nullptr;
    lctx.inp_engram_rows.clear();
    lctx.inp_engram_gate_ids.clear();
    if (batch.token) {
        lctx.inp_tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, batch.n_tokens);

        cb(lctx.inp_tokens, "inp_tokens", -1);
        ggml_set_input(lctx.inp_tokens);

        cur = ggml_get_rows(ctx0, mtp_tok_embd, lctx.inp_tokens);

        // undo the Hadamard rotation of the embedding table (latent token embedding);
        // without this the draft head consumes embeddings in the rotated basis
        if (auto rot = lctx.model.hadamard_rotation(mtp_tok_embd); rot != nullptr) {
            cur = llm_build_hadamard_rotate(ctx0, cur, *rot, true, false);
        }
    } else {
        lctx.inp_embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd, batch.n_tokens);
        ggml_set_input(lctx.inp_embd);
        cur = lctx.inp_embd;
    }

    cb(cur, "inp_embd", -1);

    return cur;
}

struct ggml_tensor * llm_build_context::build_inp_mtp_states(int64_t n_hidden) {
    struct ggml_tensor * hidden_state = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_hidden, n_tokens);
    cb(hidden_state, "inp_mtp_states", -1);
    ggml_set_input(hidden_state);
    lctx.inp_mtp_states = hidden_state;
    return hidden_state;
}

struct ggml_tensor * llm_build_context::build_mtp_input(
        const struct llama_layer & mtp_layer,
        struct ggml_tensor * hidden_state,
        struct ggml_tensor * token_embd,
        int il,
    const char * output_name) {
    GGML_ASSERT(hidden_state->ne[0] == n_embd);
    GGML_ASSERT(ggml_are_same_shape(hidden_state, token_embd));

    struct ggml_tensor * hidden_state_norm = llm_build_norm(ctx0, hidden_state, hparams,
            mtp_layer.nextn.hnorm, nullptr, LLM_NORM_RMS, cb, il);
    struct ggml_tensor * token_emb_norm = llm_build_norm(ctx0, token_embd, hparams,
            mtp_layer.nextn.enorm, nullptr, LLM_NORM_RMS, cb, il);
    struct ggml_tensor * result;
    if (mtp_layer.nextn.eh_proj != nullptr) {
        struct ggml_tensor * combined = ggml_concat(ctx0, token_emb_norm, hidden_state_norm, 0);
        cb(combined, "mtp_concat", il);
        result = llm_build_lora_mm(lctx, ctx0, mtp_layer.nextn.eh_proj, combined);
    } else {
        result = ggml_add(ctx0, token_emb_norm, hidden_state_norm);
    }
    if (output_name != nullptr) {
        cb(result, output_name, il);
    }
    return result;
}

ggml_tensor * llm_build_context::build_inp_pos() {
    int n_pos_per_embd = hparams.rope_type == LLAMA_ROPE_TYPE_MROPE || hparams.rope_type == LLAMA_ROPE_TYPE_IMROPE ? 4 : 1;
    lctx.inp_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, int64_t(n_tokens)*n_pos_per_embd);
    cb(lctx.inp_pos, "inp_pos", -1);
    ggml_set_input(lctx.inp_pos);
    return lctx.inp_pos;
}

ggml_tensor * llm_build_context::build_input_scale(int n_tokens) {
    int n_pos_per_token = 1;
    lctx.inp_scale = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, 1, n_tokens*n_pos_per_token);
    cb(lctx.inp_scale, "inp_scale", -1);
    ggml_set_input(lctx.inp_scale);
    return lctx.inp_scale;
}

ggml_tensor * llm_build_context::build_rope_factors(int il) {
    // choose long/short freq factors based on the context size
    const auto n_ctx_pre_seq = cparams.n_ctx / cparams.n_seq_max;

    if (model.layers[il].rope_freqs != nullptr) {
        return model.layers[il].rope_freqs;
    }

    if (n_ctx_pre_seq > hparams.n_ctx_orig_yarn) {
        return model.layers[il].rope_long;
    }

    return model.layers[il].rope_short;
}

ggml_tensor * llm_build_context::build_inp_out_ids() {
    lctx.inp_out_ids = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_outputs);
    cb(lctx.inp_out_ids, "inp_out_ids", -1);
    ggml_set_input(lctx.inp_out_ids);
    return lctx.inp_out_ids;
}

ggml_tensor * llm_build_context::build_inp_KQ_mask(bool causal) {
    if (causal && flash_attn) {
        lctx.inp_KQ_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_kv, GGML_PAD(n_tokens, GGML_KQ_MASK_PAD));
        cb(lctx.inp_KQ_mask, "KQ_mask", -1);
        ggml_set_input(lctx.inp_KQ_mask);
        return lctx.inp_KQ_mask;
    }
    lctx.inp_KQ_mask = causal
        ? ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_kv,     GGML_PAD(n_tokens, GGML_KQ_MASK_PAD))
        : ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_tokens, GGML_PAD(n_tokens, GGML_KQ_MASK_PAD));
    cb(lctx.inp_KQ_mask, "KQ_mask", -1);
    ggml_set_input(lctx.inp_KQ_mask);

    return flash_attn ? ggml_cast(ctx0, lctx.inp_KQ_mask, GGML_TYPE_F16) : lctx.inp_KQ_mask;
}

// Number of keys per sequence that flash attention needs without a KV cache: the iqk kernels take
// a multiple of 32, the CUDA kernels need the padding of the KV cache. With any other backend in the
// context the node may run there, also when the layer itself is not offloaded.
uint32_t llm_build_context::fa_kv_padding() const {
    const bool cpu_only = lctx.backends.size() == 1 && lctx.backends.front() == lctx.backend_cpu;
    return cpu_only ? 32 : llama_kv_cache::get_padding(/*flash_attn=*/ true);
}

// Non-causal mask for flash attention in encoders (BERT): F16, n_kv padded for the FA kernels, see
// fa_kv_padding(). K/V must be padded to the same width; the padded columns are filled with -INF
// when the mask is set.
ggml_tensor * llm_build_context::build_inp_KQ_mask_enc_fa() {
    lctx.inp_KQ_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, GGML_PAD(n_tokens, fa_kv_padding()), GGML_PAD(n_tokens, GGML_KQ_MASK_PAD));
    cb(lctx.inp_KQ_mask, "KQ_mask", -1);
    ggml_set_input(lctx.inp_KQ_mask);
    return lctx.inp_KQ_mask;
}

ggml_tensor * llm_build_context::build_inp_KQ_mask_swa(bool causal) {
    GGML_ASSERT(hparams.n_swa > 0);
    if (causal && flash_attn) {
        lctx.inp_KQ_mask_swa = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_kv, GGML_PAD(n_tokens, GGML_KQ_MASK_PAD));
        cb(lctx.inp_KQ_mask_swa, "KQ_mask_swa", -1);
        ggml_set_input(lctx.inp_KQ_mask_swa);
        return lctx.inp_KQ_mask_swa;
    }

    lctx.inp_KQ_mask_swa = causal
        ? ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_kv,     GGML_PAD(n_tokens, GGML_KQ_MASK_PAD))
        : ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_tokens, GGML_PAD(n_tokens, GGML_KQ_MASK_PAD));
    cb(lctx.inp_KQ_mask_swa, "KQ_mask_swa", -1);
    ggml_set_input(lctx.inp_KQ_mask_swa);

    return flash_attn ? ggml_cast(ctx0, lctx.inp_KQ_mask_swa, GGML_TYPE_F16) : lctx.inp_KQ_mask_swa;
}

ggml_tensor * llm_build_context::build_inp_KQ_mask_swa_win(int64_t n_kv_win, bool causal) {
    GGML_ASSERT(hparams.n_swa > 0);
    GGML_ASSERT(n_kv_win > 0);
    if (causal && flash_attn) {
        lctx.inp_KQ_mask_swa_win = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_kv_win, GGML_PAD(n_tokens, GGML_KQ_MASK_PAD));
        cb(lctx.inp_KQ_mask_swa_win, "KQ_mask_swa_win", -1);
        ggml_set_input(lctx.inp_KQ_mask_swa_win);
        return lctx.inp_KQ_mask_swa_win;
    }

    lctx.inp_KQ_mask_swa_win = causal
        ? ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_kv_win,  GGML_PAD(n_tokens, GGML_KQ_MASK_PAD))
        : ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_tokens, GGML_PAD(n_tokens, GGML_KQ_MASK_PAD));
    cb(lctx.inp_KQ_mask_swa_win, "KQ_mask_swa_win", -1);
    ggml_set_input(lctx.inp_KQ_mask_swa_win);

    return flash_attn ? ggml_cast(ctx0, lctx.inp_KQ_mask_swa_win, GGML_TYPE_F16) : lctx.inp_KQ_mask_swa_win;
}

ggml_tensor * llm_build_context::build_swa_mask_for_graph(uint32_t window, bool compacted, bool * windowed,
        const llama_kv_cache * kv) {
    if (windowed) *windowed = false;
    lctx.swa_window_view = {};

    if (window == 0) {
        return nullptr;
    }

    // compacted cache: keep the bounded window view, made non-causal below
    if (!cparams.causal_attn && !hparams.swa_full_non_causal && !compacted) {
        return build_inp_KQ_mask_swa();
    }

    const llama_kv_cache & cache = kv ? *kv : kv_self;
    const int32_t cache_n_kv = kv ? (int32_t) kv->n : n_kv;

    const uint32_t pad = llama_kv_cache::get_padding(cparams.flash_attn);
    const int64_t live = !compacted ? 0 : kv ? (int64_t) kv->live_swa()
        : (int64_t) swa_head - (int64_t) kv_self.sink_rows + n_tokens;
    const llama_swa_window_view view = compacted
        ? llama_swa_calc_window_view_compact(live, cache.sink_rows, n_tokens, window, pad)
        : llama_swa_calc_window_view(cache_n_kv, n_tokens, window, pad);

    if (!view.engaged) {
        return build_inp_KQ_mask_swa();
    }

    lctx.swa_window_view = {
        true,
        compacted,
        cache_n_kv,
        n_tokens,
        window,
        pad,
        view.w_view,
        view.win_off,
    };
    if (windowed) *windowed = true;
    return build_inp_KQ_mask_swa_win(view.w_view);
}

//build_mhc_post: x = 4096 x 4096 x 1 x 1, post = 4 x 4096 x 1 x 1, residual = 4096 x 4 x 4096 x 1, comb = 4 x 4 x 4096 x 1
//build_mhc_post: x = 4096 x 1 x 1 x 1,    post = 4 x 1 x 1 x 1,    residual = 4096 x 4 x 1 x 1,    comb = 4 x 4 x 1 x 1
// x        = n_embd x n_tokens           <--- y in Pangu
// post     = 4 x n_tokens                <--- h_post in Pangu
// residual = n_embd x 4 x n_tokens       <--- Rin in Pangu
// comb     = 4 x 4 x n_tokens

ggml_tensor * llm_build_context::build_mhc_post(
        ggml_tensor * x,
        ggml_tensor * post,
        ggml_tensor * residual,
        ggml_tensor * comb,
        int64_t n_embd,
        int64_t n_stream,
        bool comb_output_dim0) {
    const int64_t n_tokens = x->ne[1];
    ggml_tensor * out = nullptr;

    //ggml_tensor * x3 = ggml_reshape_3d(ctx0, x, n_embd, 1, n_tokens);
    //ggml_tensor * post3 = ggml_reshape_3d(ctx0, post, 1, n_stream, n_tokens);
    //ggml_tensor repeater;
    //repeater.ne[0] = n_embd; repeater.ne[1] = n_stream; repeater.ne[2] = n_tokens; repeater.ne[3] = 1;
    //ggml_tensor * term1 = ggml_mul(ctx0, ggml_repeat(ctx0, x3, &repeater), post3);

    //ggml_tensor * term2 = nullptr;
    //for (int s = 0; s < n_stream; ++s) {
    //    ggml_tensor * m_s = ggml_cont(ctx0, ggml_view_2d(ctx0, comb, n_stream, n_tokens, comb->nb[2], s*comb->nb[1]));
    //    ggml_tensor * m_s3 = ggml_reshape_3d(ctx0, m_s, 1, n_stream, n_tokens);
    //    ggml_tensor * acc = ggml_mul(ctx0, residual, m_s3);
    //    ggml_tensor * summed = ggml_sum_rows_ext(ctx0, acc, 1);
    //    term2 = term2 ? ggml_concat(ctx0, term2, summed, 1) : summed;
    //}
    //return ggml_add(ctx0, term1, term2);
    //printf("%s: x = %ld x %ld x %ld x %ld, post = %ld x %ld x %ld x %ld, residual = %ld x %ld x %ld x %ld, comb = %ld x %ld x %ld x %ld\n",
    //        __func__, x->ne[0], x->ne[1], x->ne[2], x->ne[3], post->ne[0], post->ne[1], post->ne[2], post->ne[3],
    //        residual->ne[0], residual->ne[1], residual->ne[2], residual->ne[3],
    //        comb->ne[0], comb->ne[1], comb->ne[2], comb->ne[3]);

    return ggml_hc_post(ctx0, x, post, residual, comb);

    for (int64_t dst = 0; dst < n_stream; ++dst) {
        ggml_tensor * post_dst = ggml_cont(ctx0,
                ggml_view_2d(ctx0, post, 1, n_tokens, post->nb[1], dst*post->nb[0]));
        ggml_tensor * cur = ggml_mul(ctx0, x, post_dst);

        for (int64_t src = 0; src < n_stream; ++src) {
            ggml_tensor * res_src = ggml_cont(ctx0,
                    ggml_view_2d(ctx0, residual, n_embd, n_tokens,
                            residual->nb[2], src*residual->nb[1]));
            const size_t comb_offset = comb_output_dim0
                    ? dst*comb->nb[0] + src*comb->nb[1]
                    : src*comb->nb[0] + dst*comb->nb[1];
            ggml_tensor * comb_dst_src = ggml_cont(ctx0,
                    ggml_view_2d(ctx0, comb, 1, n_tokens, comb->nb[2], comb_offset));
            cur = ggml_add(ctx0, cur, ggml_mul(ctx0, res_src, comb_dst_src));
        }

        cur = ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens);
        if (out) {
            out = ggml_concat(ctx0, out, cur, 1);
            cb(out, "mhc_post", dst);
        } else {
            out = cur;
        }
        //out = out ? ggml_concat(ctx0, out, cur, 1) : cur;
    }

    return out;
}

ggml_tensor * llm_build_context::build_mhc_weighted_sum(
        ggml_tensor * x,
        ggml_tensor * weights,
        int64_t n_embd,
        int64_t n_stream) {
    const int64_t n_tokens = x->ne[2];
    ggml_tensor * out = nullptr;

    if (weights->ne[3] == 1 && x->ne[3] == 1) {
        auto w = ggml_reshape_4d(ctx0, weights, 1, weights->ne[0], weights->ne[1], weights->ne[2]);
        return ggml_mul_multi_add(ctx0, x, w);
    }
    for (int64_t stream = 0; stream < n_stream; ++stream) {
        ggml_tensor * x_stream = ggml_cont(ctx0,
                ggml_view_2d(ctx0, x, n_embd, n_tokens,
                        x->nb[2], stream*x->nb[1]));
        ggml_tensor * weight = ggml_cont(ctx0,
                ggml_view_2d(ctx0, weights, 1, n_tokens,
                        weights->nb[1], stream*weights->nb[0]));
        ggml_tensor * cur = ggml_mul(ctx0, x_stream, weight);
        out = out ? ggml_add(ctx0, out, cur) : cur;
    }

    return out;
}

ggml_tensor * llm_build_context::build_mhc_pre_projection(
        ggml_tensor * x,
        ggml_tensor * fn,
        ggml_tensor * gamma,
        int64_t n_embd,
        int64_t n_stream,
        float norm_rms_eps,
        bool force_contiguous) {
    if (force_contiguous && !ggml_is_contiguous(x)) {
        x = ggml_cont(ctx0, x);
    }

    ggml_tensor * flat = ggml_reshape_2d(ctx0, x, n_embd*n_stream, x->ne[2]);
    ggml_tensor * normed = gamma ? ggml_fused_rms_norm(ctx0, flat, gamma, hparams.f_norm_rms_eps) :
                                   ggml_rms_norm(ctx0, flat, norm_rms_eps);

    return llm_build_mm(model, ctx0, fn, normed);
}

ggml_tensor * llm_build_context::build_mhc_pre_weight_bias(
        ggml_tensor * x,
        ggml_tensor * w,
        ggml_tensor * b,
        int64_t n_stream,
        int n_iters,
        ggml_tensor ** post_out,
        ggml_tensor ** comb_out,
        float input_scale) {
    // logits = [pre | post | mix]
    ggml_tensor * logits = build_mhc_pre_projection(x, w, nullptr, n_embd, n_stream, 1e-6f, true);
    ggml_mul_mat_set_prec(logits, GGML_PREC_F32);
    const int64_t nt = logits->ne[1];

    logits = ggml_add(ctx0, logits, b);
    ggml_tensor * sigm = ggml_sigmoid(ctx0, logits);
    ggml_tensor * pre;
    if (nt > 1) {
        pre = ggml_cont(ctx0, ggml_view_2d(ctx0, sigm, n_stream, nt, sigm->nb[1], 0));
        ggml_tensor * tmp = ggml_cont(ctx0, ggml_view_2d(ctx0, sigm, n_stream, nt, sigm->nb[1], n_stream*sizeof(float)));
        *post_out = ggml_scale(ctx0, tmp, 2.0f);
    } else {
        pre = ggml_view_2d(ctx0, sigm, n_stream, nt, sigm->nb[1], 0);
        *post_out = ggml_scale(ctx0, ggml_view_2d(ctx0, sigm, n_stream, nt, sigm->nb[1], n_stream*sizeof(float)), 2.0f);
    }
    ggml_tensor * comb_logits = ggml_view_2d(ctx0, logits, n_stream*n_stream, nt, logits->nb[1], 2*n_stream*sizeof(float));
    *comb_out = ggml_sinkhorn(ctx0, ggml_cont(ctx0, comb_logits), (int) n_stream, n_iters, 0.0f, true);

    ggml_tensor * out = build_mhc_weighted_sum(x, pre, n_embd, n_stream);
    return input_scale == 1.0f ? out : ggml_scale(ctx0, out, input_scale);
}

ggml_tensor * llm_build_context::build_per_layer_inputs(
        ggml_tensor * inputs_embeds,
        ggml_tensor * inp_per_layer,
        int64_t n_embd_per_layer,
        int64_t n_layer,
        float eps_scale) {
    const int64_t n_tokens = inputs_embeds->ne[1];

    ggml_tensor * proj = llm_build_mm(model, ctx0, model.per_layer_model_proj, inputs_embeds);
    cb(proj, "per_layer_proj", -1);
    proj = ggml_reshape_3d(ctx0, proj, n_embd_per_layer, n_layer, n_tokens);
    proj = llm_build_norm(ctx0, proj, hparams, model.per_layer_proj_norm, nullptr,
            LLM_NORM_RMS, cb, -1, eps_scale);
    cb(proj, "per_layer_proj_normed", -1);

    ggml_tensor * out = ggml_add(ctx0, proj, inp_per_layer);
    out = ggml_scale(ctx0, out, 1.0f/sqrtf(2.0f));
    cb(out, "inp_per_layer", -1);

    // [n_embd_per_layer, n_tokens, n_layer] strided view
    return ggml_permute(ctx0, out, 0, 2, 1, 3);
}

ggml_tensor * llm_build_context::build_inp_mean() {
    // one row per sequence: the pooling matmul costs n_tokens*n_seq*n_embd, not n_tokens^2*n_embd
    int64_t n_rows = std::max<int64_t>(1, std::min<int64_t>(n_tokens, cparams.n_seq_max));
    if (batch.seq_id) {
        // a batch may have more sequences than n_seq_max (llama-embedding with several prompts)
        std::unordered_set<llama_seq_id> seqs;
        for (int i = 0; i < n_tokens; ++i) seqs.insert(batch.seq_id[i][0]);
        n_rows = std::max<int64_t>(n_rows, seqs.size());
    }
    lctx.inp_mean = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_tokens, n_rows);
    cb(lctx.inp_mean, "inp_mean", -1);
    ggml_set_input(lctx.inp_mean);
    return lctx.inp_mean;
}

ggml_tensor * llm_build_context::build_inp_cls() {
    lctx.inp_cls = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    cb(lctx.inp_cls, "inp_cls", -1);
    ggml_set_input(lctx.inp_cls);
    return lctx.inp_cls;
}

ggml_tensor * llm_build_context::build_inp_s_copy() {
    lctx.inp_s_copy = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, kv_self.size);
    cb(lctx.inp_s_copy, "inp_s_copy", -1);
    ggml_set_input(lctx.inp_s_copy);
    return lctx.inp_s_copy;
}

ggml_tensor * llm_build_context::build_inp_s_mask() {
    lctx.inp_s_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, n_kv);
    cb(lctx.inp_s_mask, "inp_s_mask", -1);
    ggml_set_input(lctx.inp_s_mask);
    return lctx.inp_s_mask;
}

ggml_tensor * llm_build_context::build_inp_s_seq() {
    lctx.inp_s_seq = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_kv, n_tokens);
    cb(lctx.inp_s_seq, "inp_s_seq", -1);
    ggml_set_input(lctx.inp_s_seq);
    return lctx.inp_s_seq;
}

ggml_cgraph * llm_build_context::append_pooling(struct ggml_cgraph * gf) {
    // find result_norm tensor for input
    struct ggml_tensor * inp = nullptr;
    if (lctx.cparams.mtp) {
        for (int i = gf->n_nodes - 1; i >= 0; --i) {
            if (strcmp(gf->nodes[i]->name, "result_mtp_embd") == 0) {
                inp = gf->nodes[i];
                break;
            }
        }
    }
    if (!inp) {
        for (int i = gf->n_nodes - 1; i >= 0; --i) {
            inp = gf->nodes[i];

            if (strcmp(inp->name, "result_norm") == 0 ||
                strcmp(inp->name, "result_embd") == 0 ||
                strcmp(inp->name, "output_normed") == 0) {
                break;
            }
            inp = nullptr;
        }
    }
    GGML_ASSERT(inp != nullptr && "missing result_norm/result_embd tensor");
    const bool is_mtp_hidden = strcmp(inp->name, "result_mtp_embd") == 0;

    // Embeddings do not need the LM head, with or without pooling. In a generative model built in
    // embedding mode the output projection comes after result_norm and costs n_vocab*n_embd per token
    // (43% of the time for Qwen3-Embedding-0.6B), so drop the nodes that follow it. Logits are not
    // extracted in this mode anyway (see llama_decode_internal).
    if (lctx.cparams.embeddings && !lctx.cparams.mtp && !is_mtp_hidden &&
        lctx.model.hparams.nextn_predict_layers == 0) {
        for (int i = gf->n_nodes - 1; i >= 0; --i) {
            if (gf->nodes[i] == inp) {
                gf->n_nodes = i + 1;
                break;
            }
        }
    }

    struct ggml_tensor * cur;

    switch (pooling_type) {
        case LLAMA_POOLING_TYPE_MEAN:
            {
                struct ggml_tensor * inp_mean = build_inp_mean();
                cur = ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, inp)), inp_mean);
            } break;
        case LLAMA_POOLING_TYPE_CLS:
        case LLAMA_POOLING_TYPE_LAST:
            {
                struct ggml_tensor * inp_cls = build_inp_cls();
                cur = ggml_get_rows(ctx0, inp, inp_cls);
            } break;
        case LLAMA_POOLING_TYPE_NONE:
            {
                cur = inp;
            } break;
        default:
            {
                GGML_ABORT("unknown pooling type");
            }
    }

    if (!is_mtp_hidden || pooling_type != LLAMA_POOLING_TYPE_NONE) {
        cb(cur, "result_embd_pooled", -1);
    }

    ggml_build_forward_expand(gf, cur);

    return gf;
}

ggml_tensor * llm_build_context::llm_build_pos_bucket(bool causal) {
    if (causal) {
        lctx.inp_pos_bucket = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_kv,     n_tokens);
    } else {
        lctx.inp_pos_bucket = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_tokens, n_tokens);
    }

    ggml_set_input(lctx.inp_pos_bucket);
    cb(lctx.inp_pos_bucket, "pos_bucket", -1);

    return lctx.inp_pos_bucket;
}

ggml_tensor * llm_build_context::llm_build_pos_bias(struct ggml_tensor * pos_bucket, struct ggml_tensor * attn_rel_b) {
    struct ggml_tensor * pos_bucket_1d = ggml_view_1d(ctx0, pos_bucket, pos_bucket->ne[0] * pos_bucket->ne[1], 0);
    cb(pos_bucket_1d, "pos_bucket_1d", -1);

    struct ggml_tensor * pos_bias = ggml_get_rows(ctx0, attn_rel_b, pos_bucket_1d);
    cb(pos_bias, "pos_bias", -1);

    pos_bias = ggml_view_3d(ctx0, pos_bias, pos_bias->ne[0], lctx.inp_pos_bucket->ne[0], lctx.inp_pos_bucket->ne[1], ggml_element_size(pos_bias) * pos_bias->ne[0], ggml_element_size(pos_bias) * pos_bias->ne[0] * lctx.inp_pos_bucket->ne[0],  0);
    cb(pos_bias, "pos_bias", -1);

    pos_bias = ggml_permute(ctx0, pos_bias, 2, 0, 1, 3);
    cb(pos_bias, "pos_bias", -1);

    pos_bias = ggml_cont(ctx0, pos_bias);
    cb(pos_bias, "pos_bias", -1);

    return pos_bias;
}

// Prism ternary Hadamard transform (forward: H(Dx), inverse: D(Hz))
static struct ggml_tensor * llm_build_hadamard_rotate(
        struct ggml_context * ctx0,
        struct ggml_tensor * cur,
        const llama_hadamard_transform & t,
        bool inverse, bool fuse_signs) {
    if (t.block_size == 0) {
        return cur;
    }
    struct ggml_tensor * res = cur;
    if (res->type != GGML_TYPE_F32) {
        res = ggml_cast(ctx0, res, GGML_TYPE_F32);
    }
    if (!inverse && t.perm_rep > 1) {
        // tiled [hd, nk, rep] -> grouped [hd, rep, nk] feature order (GDN v-grouped)
        struct ggml_tensor * x = ggml_is_contiguous(res) ? res : ggml_cont(ctx0, res);
        const int64_t ne1 = x->ne[1], ne2 = x->ne[2], ne3 = x->ne[3];
        x = ggml_reshape_4d(ctx0, x, t.perm_hd, t.perm_nk, t.perm_rep, ne1*ne2*ne3);
        x = ggml_cont(ctx0, ggml_permute(ctx0, x, 0, 2, 1, 3));
        res = ggml_reshape_4d(ctx0, x, t.perm_hd*t.perm_nk*t.perm_rep, ne1, ne2, ne3);
    }
    const bool signs_first = !inverse;
    if (t.signs && fuse_signs && ggml_is_contiguous(res) && ggml_is_contiguous(t.signs) && ggml_nrows(t.signs) == 1 &&
        res->ne[0] == t.signs->ne[0] && res->type == GGML_TYPE_F32 && t.signs->type == GGML_TYPE_F32) {
        return ggml_signed_hadamard(ctx0, res, t.signs, t.block_size, signs_first);
    }
    if (signs_first && t.signs) {
        res = ggml_mul(ctx0, res, t.signs);
    }
    const int64_t n = t.block_size;
    GGML_ASSERT(n > 0 && ggml_nelements(res) % n == 0);
    struct ggml_tensor * rot;
    if (!ggml_is_contiguous(res)) {
        rot = ggml_cont_2d(ctx0, res, n, ggml_nelements(res)/n);
    } else {
        rot = ggml_reshape_2d(ctx0, res, n, ggml_nelements(res)/n);
    }
    rot = ggml_hadamard(ctx0, rot, (int) n);
    struct ggml_tensor * out = ggml_reshape_4d(ctx0, rot, res->ne[0], res->ne[1], res->ne[2], res->ne[3]);
    if (!signs_first && t.signs) {
        out = ggml_mul(ctx0, out, t.signs);
    }
    return out;
}

ggml_tensor * llm_build_context::llm_build_inp_embd(
        struct ggml_context * ctx,
       struct llama_context & lctx,
        const llama_hparams & hparams,
          const llama_batch & batch,
         struct ggml_tensor * tok_embd,
         const llm_build_cb & cb) {
    const int64_t n_embd = hparams.n_embd;

    struct ggml_tensor * inpL;

    lctx.inp_engram_gate_mask = nullptr;
    lctx.inp_engram_rows.clear();
    lctx.inp_engram_gate_ids.clear();
    if (batch.token) {
        lctx.inp_tokens = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, batch.n_tokens);
        cb(lctx.inp_tokens, "inp_tokens", -1);
        ggml_set_input(lctx.inp_tokens);

        inpL = ggml_get_rows(ctx, tok_embd, lctx.inp_tokens);
        cb(inpL, "inp_embd", -1);

        // undo the Hadamard rotation of the embedding table
        if (auto rot = lctx.model.hadamard_rotation(tok_embd); rot != nullptr) {
            inpL = llm_build_hadamard_rotate(ctx, inpL, *rot, true, false);
        }
    } else {
       lctx.inp_embd = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, batch.n_tokens);
        inpL = lctx.inp_embd;
        ggml_set_input(lctx.inp_embd);
    }

    // For Granite architecture
    if (hparams.f_embedding_scale != 0.0f) {
        inpL = ggml_scale(ctx, inpL, hparams.f_embedding_scale);
    }

    cb(inpL, "inp_embd", -1);

    return inpL;
}

void llm_build_context::llm_build_kv_store(
       struct llama_context & lctx,
        struct ggml_context * ctx,
        const llama_hparams & hparams,
        const llama_cparams & cparams,
       const llama_kv_cache & kv,
         struct ggml_cgraph * graph,
         struct ggml_tensor * k_cur,
         struct ggml_tensor * v_cur,
                    int32_t   n_tokens,
                    int32_t   kv_head,
         const llm_build_cb & cb,
                    int64_t   il) {
    const int64_t n_ctx = cparams.n_ctx;
    const int32_t n_cache_rows = kv.rows(il);

    //const int64_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);
    const int64_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

    const int64_t n_head_kv     = hparams.n_head_kv(il);
    const int64_t n_embd_head_k = hparams.n_embd_head_k(il);

    GGML_ASSERT(kv.size - kv.n_reserved == n_ctx);

    //struct ggml_tensor * k_cache_view = ggml_view_1d(ctx, kv.k_l[il], n_tokens*n_embd_k_gqa,
    //        (ggml_row_size(kv.k_l[il]->type, n_embd_k_gqa))*kv_head);
    //cb(k_cache_view, "k_cache_view", il);

    if (k_cur) {
        GGML_ASSERT(2*il+1 < (int)lctx.cache_copies.size());
        auto k_row_size = ggml_row_size(kv.k_l[il]->type, n_embd_head_k);
        ggml_tensor * k_cache_view = ggml_view_2d(ctx, kv.k_l[il], n_embd_head_k, n_tokens*n_head_kv,
                k_row_size, k_row_size*n_head_kv*kv_head);

        lctx.cache_copies[2*il+0].cpy  = ggml_cpy(ctx, k_cur, k_cache_view);
        lctx.cache_copies[2*il+0].step = k_row_size*n_head_kv;

        // note: storing RoPE-ed version of K in the KV cache
        ggml_build_forward_expand(graph, lctx.cache_copies[2*il+0].cpy);
    }

    if (v_cur) {
        ggml_tensor * v_cache_view = nullptr;
        if (!kv.v_trans) {
            v_cache_view = ggml_view_1d(ctx, kv.v_l[il], n_tokens*n_embd_v_gqa,
                    (kv_head)*ggml_row_size(kv.v_l[il]->type, n_embd_v_gqa));
            lctx.cache_copies[2*il+1].step = ggml_row_size(kv.v_l[il]->type, n_embd_v_gqa);
        } else {
            // note: the V cache is transposed for legacy non-FA layouts
            v_cache_view = ggml_view_2d(ctx, kv.v_l[il], n_tokens, n_embd_v_gqa,
                    (n_cache_rows)*ggml_element_size(kv.v_l[il]),
                    (kv_head)*ggml_element_size(kv.v_l[il]));
            lctx.cache_copies[2*il+1].step = ggml_element_size(kv.v_l[il]);

            if (ggml_is_contiguous(v_cur)) {
                // V may arrive as {head_dim, n_head_kv, n_tokens} (e.g. Gemma-4)
                v_cur = ggml_reshape_2d(ctx, v_cur, n_embd_v_gqa, n_tokens);
            }
            v_cur = ggml_transpose(ctx, v_cur);
        }
        cb(v_cache_view, "v_cache_view", il);

        lctx.cache_copies[2*il+1].cpy  = ggml_cpy(ctx, v_cur, v_cache_view);
        ggml_build_forward_expand(graph, lctx.cache_copies[2*il+1].cpy);
    }
}

static llama_model::nt_exact llm_nt_exact_cols(ggml_context * ctx, const llama_model & model, const ggml_tensor * w) {
    auto ex = model.nt_exact_cols(w);
    if (!ex) return {};
    if (!w->view_src) return *ex;
    auto view = [ctx](ggml_tensor * t) {
        auto v = ggml_view_tensor(ctx, t);
        v->buffer = t->buffer;
        ggml_set_name(v, t->name);
        return v;
    };
    return { view(ex->cols), view(ex->vals), {}, {} };
}

ggml_tensor * llm_build_context::llm_build_mm(const llama_model & model, ggml_context * ctx0,
        ggml_tensor * w, ggml_tensor * cur, ggml_tensor * ids) {
    ggml_tensor * res = ids ? ggml_mul_mat_id(ctx0, w, cur, ids) : ggml_mul_mat(ctx0, w, cur);
    if (auto ex = llm_nt_exact_cols(ctx0, model, w); ex.cols) {
        res = ggml_add_exact_cols(ctx0, res, cur, ex.cols, ex.vals, ids);
    }
    return res;
}

ggml_tensor * llm_build_context::llm_build_lora_mm(
        struct llama_context & lctx,
         struct ggml_context * ctx0,
          struct ggml_tensor * w,
          struct ggml_tensor * cur,
                ggml_prec prec) {
    struct ggml_tensor * cur_mm = cur;
    if (auto rot = lctx.model.hadamard_rotation(w); rot != nullptr) {
        // several folded weights consume the same input activation; rotate it once per graph.
        // Key by content (signs tensor + transform params), not by the per-weight transform pointer
        const auto memo_key = std::make_tuple((const struct ggml_tensor *) cur, (const struct ggml_tensor *) rot->signs,
                                              rot->block_size, rot->perm_hd, rot->perm_nk, rot->perm_rep);
        const auto memo_it  = lctx.hadamard_memo.find(memo_key);
        if (memo_it != lctx.hadamard_memo.end()) {
            cur_mm = memo_it->second;
        } else {
            cur_mm = llm_build_hadamard_rotate(ctx0, cur, *rot, false, true); //false);
            lctx.hadamard_memo[memo_key] = cur_mm;
        }
    }
    struct ggml_tensor * res = ggml_mul_mat(ctx0, w, cur_mm);
    if (prec != GGML_PREC_DEFAULT) {
        ggml_mul_mat_set_prec(res, prec);
    }
    if (auto ex = llm_nt_exact_cols(ctx0, lctx.model, w); ex.cols) {
        res = ggml_add_exact_cols(ctx0, res, cur_mm, ex.cols, ex.vals, nullptr);
    }
    for (auto & it : lctx.lora_adapters) {
        struct llama_lora_weight * lora = it.first->get_weight(w);
        struct ggml_tensor * lora_b = lora ? lora->b : nullptr;
        if (lora == nullptr && w->view_src != nullptr && (lora = it.first->get_weight(w->view_src)) != nullptr) {
            // w is a named view of rows of a packed weight (QKV + gate, beta + alpha): use those rows of its pair
            lora_b = ggml_view_2d(ctx0, lora->b, lora->b->ne[0], w->ne[1], lora->b->nb[1],
                    w->view_offs / w->view_src->nb[1] * lora->b->nb[1]);
        }
        if (lora == nullptr) {
            continue;
        }
        const float alpha = it.first->alpha;
        const float rank  = (float) lora->b->ne[0];
        const float scale = alpha ? it.second * alpha / rank : it.second;
        struct ggml_tensor * ab_cur = ggml_mul_mat(
            ctx0, lora_b,
            ggml_mul_mat(ctx0, lora->a, cur)
        );
        ab_cur = ggml_scale(ctx0, ab_cur, scale);
        res = ggml_add(ctx0, res, ab_cur);
    }
    return res;
}

ggml_tensor * llm_build_context::build_mla_expanded_pp(const mla_pp_params & p) {
    GGML_ASSERT(p.q && p.cache && p.wkv_b);
    GGML_ASSERT(p.n_head > 0 && p.n_embd_head_k > 0 && p.n_embd_head_v > 0 && p.kv_lora_rank > 0);

    const int64_t n_tokens = this->n_tokens;
    const int64_t n_kv = this->n_kv;
    const int64_t n_extra = p.n_extra;
    const int64_t nope = p.n_embd_head_k - n_extra;
    const int64_t n_per_head = p.wkv_b->ne[1] / p.n_head;
    GGML_ASSERT(n_per_head == nope + p.n_embd_head_v);

    auto kv_cache_nope = ggml_view_2d(ctx0, p.cache, p.kv_lora_rank, n_kv,
            p.cache->nb[1], ggml_row_size(p.cache->type, n_extra));
    cb(kv_cache_nope, "kv_cache_nope", p.il);

    const int64_t kv_f32_size = p.wkv_b->ne[1] * n_kv * sizeof(float) / (1024 * 1024);
    int n_max_head = p.n_head;
    if (lctx.cparams.attn_max_batch > 0 && kv_f32_size > lctx.cparams.attn_max_batch) {
        n_max_head = 1;
        for (int niter = 2; niter < p.n_head; ++niter) {
            if (p.n_head % niter == 0 && kv_f32_size / niter <= lctx.cparams.attn_max_batch) {
                n_max_head = p.n_head / niter;
                break;
            }
        }
    }
    GGML_ASSERT(p.n_head % n_max_head == 0);

    auto kv_cache_rope = ggml_view_3d(ctx0, p.cache, n_extra, n_kv, 1,
            p.cache->nb[1], p.cache->nb[2], 0);
    cb(kv_cache_rope, "kv_cache_rope", p.il);

    auto kv_type = lctx.backends.size() == 1 && lctx.backends.front() == lctx.backend_cpu
        ? p.cache->type : GGML_TYPE_F16;

    ggml_tensor repeater = {};
    repeater.ne[0] = n_extra; repeater.ne[1] = n_kv; repeater.ne[2] = n_max_head; repeater.ne[3] = 1;
    ggml_tensor * k_rope;
    if (kv_cache_rope->type == kv_type) {
        k_rope = ggml_repeat(ctx0, kv_cache_rope, &repeater);
    } else {
        k_rope = ggml_repeat(ctx0, ggml_cast(ctx0, kv_cache_rope, GGML_TYPE_F16), &repeater);
    }
    cb(k_rope, "k_rope", p.il);

    ggml_tensor * cur = nullptr;
    for (int iter = 0; iter < p.n_head / n_max_head; ++iter) {
        auto wkv_b = ggml_view_2d(ctx0, p.wkv_b, p.wkv_b->ne[0], n_per_head * n_max_head,
                p.wkv_b->nb[1], p.wkv_b->nb[1] * n_per_head * n_max_head * iter);

        auto kv_f32 = llm_build_mm(model, ctx0, wkv_b, kv_cache_nope);
        cb(kv_f32, "kv_f32", p.il);

        auto v_f32 = ggml_view_3d(ctx0, kv_f32, p.n_embd_head_v, n_kv, n_max_head,
                ggml_row_size(kv_f32->type, n_max_head * n_per_head),
                ggml_row_size(kv_f32->type, n_per_head),
                ggml_row_size(kv_f32->type, nope));
        cb(v_f32, "v_f32", p.il);

        auto k_nope_f32 = ggml_view_3d(ctx0, kv_f32, nope, n_kv, n_max_head,
                ggml_row_size(kv_f32->type, n_max_head * n_per_head),
                ggml_row_size(kv_f32->type, n_per_head), 0);
        cb(k_nope_f32, "k_nope_f32", p.il);

        auto v = ggml_cast(ctx0, v_f32, kv_type);
        auto k_nope = ggml_cast(ctx0, k_nope_f32, kv_type);
        cb(v, "v", p.il);
        cb(k_nope, "k_nope", p.il);

        auto k = ggml_concat(ctx0, k_rope, k_nope, 0);
        cb(k, "k", p.il);
        if (p.gf) {
            ggml_build_forward_expand(p.gf, k);
        }

        auto q_iter = ggml_view_3d(ctx0, p.q, p.q->ne[0], p.q->ne[1], n_max_head,
                p.q->nb[1], p.q->nb[2], p.q->nb[2] * n_max_head * iter);

        auto kqv = ggml_flash_attn_ext(ctx0, q_iter, k, v, p.mask, p.kq_scale,
                hparams.f_max_alibi_bias, 0.f);
        if (p.force_flash_f32 || p.q->ne[1] <= 8) {
            ggml_flash_attn_ext_set_prec(kqv, GGML_PREC_F32);
        }
        if (p.dsa_last_full_sorted) {
            kqv->src[5] = p.dsa_last_full_sorted;
        }
        cb(kqv, "kqv", p.il);

        auto kqv_2d = ggml_reshape_2d(ctx0, kqv, p.n_embd_head_v * n_max_head, n_tokens);
        cur = cur ? ggml_concat(ctx0, cur, kqv_2d, 0) : kqv_2d;
        cb(cur, "kqv_expanded", p.il);
        if (p.gf) {
            ggml_build_forward_expand(p.gf, cur);
        }
    }
    return cur;
}

ggml_tensor * llm_build_context::build_mla_output_gate(
        llama_context & lctx,
        ggml_context * ctx0,
        ggml_tensor * output,
        ggml_tensor * input,
        ggml_tensor * gate_w,
        int64_t head_dim,
        int64_t n_head,
        int il,
        const llm_build_cb & cb) {
    auto gate = llm_build_lora_mm(lctx, ctx0, gate_w, input);
    cb(gate, "attn_gate", il);

    if (gate->ne[0] == n_head) {
        // one gate scalar per head
        gate = ggml_reshape_3d(ctx0, gate, 1, n_head, output->ne[1]);
        output = ggml_reshape_3d(ctx0, output, head_dim, n_head, output->ne[1]);
        output = ggml_fused_mul_unary(ctx0, gate, output, GGML_UNARY_OP_SIGMOID);
        output = ggml_reshape_2d(ctx0, output, head_dim * n_head, output->ne[2]);
    } else {
        // one gate scalar per attention output element (Kimi-K3)
        GGML_ASSERT(gate->ne[0] == head_dim * n_head);
        gate = ggml_sigmoid(ctx0, gate);
        output = ggml_mul(ctx0, output, gate);
    }
    cb(output, "attn_gated", il);
    return output;
}

static ggml_tensor * build_mm_id(llama_context & lctx, ggml_context * ctx0, ggml_tensor * w,
        ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * cache_w, ggml_tensor * cache_ids,
        ggml_tensor * rotation_src, bool fuse_signs) {
    struct ggml_tensor * cur_mm = cur;
    if (auto rot = lctx.model.hadamard_rotation(rotation_src); rot != nullptr) {
        // several folded weights consume the same input activation; rotate it once per graph.
        // Key by content (signs tensor + transform params), not by the per-weight transform pointer
        const auto memo_key = std::make_tuple((const struct ggml_tensor *) cur, (const struct ggml_tensor *) rot->signs,
                                              rot->block_size, rot->perm_hd, rot->perm_nk, rot->perm_rep);
        const auto memo_it  = lctx.hadamard_memo.find(memo_key);
        if (memo_it != lctx.hadamard_memo.end()) {
            cur_mm = memo_it->second;
        } else {
            cur_mm = llm_build_hadamard_rotate(ctx0, cur, *rot, false, fuse_signs);
            lctx.hadamard_memo[memo_key] = cur_mm;
        }
    }
    struct ggml_tensor * res = ggml_mul_mat_id(ctx0, cache_w ? cache_w : w, cur_mm, cache_ids ? cache_ids : ids);
    if (auto ex = llm_nt_exact_cols(ctx0, lctx.model, w); ex.cols) {
        if (cache_w) {
            GGML_ASSERT(lctx.moe_cache);
            ex.cols = lctx.moe_cache->get_experts(ex.cols);
            ex.vals = lctx.moe_cache->get_experts(ex.vals);
            GGML_ASSERT(ex.cols && ex.vals && "NT exact columns are missing from the expert cache");
        }
        res = ggml_add_exact_cols(ctx0, res, cur_mm, ex.cols, ex.vals, cache_ids ? cache_ids : ids);
    }
    return res;
}

static ggml_tensor * add_lora_mm_id(llama_context & lctx, ggml_context * ctx0, ggml_tensor * res,
        ggml_tensor * w, ggml_tensor * cur, ggml_tensor * ids, ggml_tensor ** delta = nullptr) {
    ggml_tensor * base = res;
    while (base->view_src || base->op == GGML_OP_ADD_ID || base->op == GGML_OP_ADD) {
        base = base->view_src ? base->view_src : base->src[0];
    }
    int n_match = -1;
    auto name = [w](ggml_tensor * t, const char * what) {
        ggml_format_name(t, "%s_%s", w->name, what);
        return t;
    };
    for (auto & it : lctx.lora_adapters) {
        struct llama_lora_weight * lora = it.first->get_weight(w);
        if (lora == nullptr) {
            continue;
        }
        const float alpha = it.first->alpha;
        const float rank  = (float) lora->b->ne[0];
        const float scale = alpha ? it.second * alpha / rank : it.second;
        const int S = ids->ne[0], T = ids->ne[1], E = lora->a->ne[2];
        const int K = lora->a->ne[0], r = lora->a->ne[1], M = lora->b->ne[1];
        // a: [K, r, E], b: [r, M, E], cur: [K, C, T] with C = 1 or S, ids: [S, T].
        const bool b_host = ggml_backend_buffer_is_host(lora->b->buffer);
        bool cpu_factors = false;
        for (auto * backend : lctx.backends) {
            if (backend == lctx.backend_cpu) continue;
            cpu_factors = ggml_backend_buffer_is_host(lora->a->buffer) &&
                !ggml_backend_supports_buft(backend, ggml_backend_buffer_get_type(lora->a->buffer));
            if (!cpu_factors) break;
        }
        ggml_tensor * ab_cur;
        if (!cpu_factors || !b_host || ggml_row_size(lora->a->type, K*r) != lora->a->nb[2] || ggml_row_size(lora->b->type, r*M) != lora->b->nb[2] ||
            2*sizeof(float)*S*T*ggml_blck_size(lora->a->type) >= E*ggml_type_size(lora->a->type)) {
            const bool scale_first = lora->b->type == GGML_TYPE_F32;
            ab_cur = name(ggml_mul_mat_id(ctx0, lora->a, cur, ids), "lora_a");
            ab_cur->op_params[10] = 1; // thin CUDA kernel
            // with stacked adapters a host B product between CPU-pinned A products runs on the CPU
            bool a_on_cpu = cpu_factors;
            if (a_on_cpu && b_host) {
                if (n_match < 0) {
                    n_match = 0;
                    for (auto & other : lctx.lora_adapters) n_match += other.first->get_weight(w) != nullptr;
                }
                a_on_cpu = n_match == 1;
            }
            if (a_on_cpu && lctx.offload_mul_mat_id) {
                for (auto * backend : lctx.backends) {
                    if (backend != lctx.backend_cpu && ggml_backend_supports_op(backend, base) && ggml_backend_offload_op(backend, base)) {
                        a_on_cpu = false;
                        break;
                    }
                }
            }
            if (a_on_cpu) ggml_backend_sched_set_tensor_backend(lctx.sched, ab_cur, lctx.backend_cpu);
            if (scale_first) {
                ab_cur = name(ggml_scale(ctx0, ab_cur, scale), "lora_a_scaled");
                if (a_on_cpu) ggml_backend_sched_set_tensor_backend(lctx.sched, ab_cur, lctx.backend_cpu);
            }
            ab_cur = name(ggml_mul_mat_id(ctx0, lora->b, ab_cur, ids), "lora_b");
            ab_cur->op_params[10] = 1;
            if (!scale_first) ab_cur = name(ggml_scale(ctx0, ab_cur, scale), "lora_b_scaled");
        } else {
            const int C = cur->ne[1];
            ggml_tensor * rows = ggml_reshape_1d(ctx0, ggml_is_contiguous(ids) ? ids : ggml_cont(ctx0, ids), S*T);
            ggml_tensor * a = ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, lora->a, K*r, E), rows);
            ggml_tensor * x = ggml_reshape_4d(ctx0, cur, K, 1, C, T);
            ggml_tensor * t = ggml_scale(ctx0, ggml_sum_rows(ctx0, ggml_mul(ctx0, ggml_reshape_4d(ctx0, a, K, r, S, T), x)), scale);
            ggml_tensor * b = ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, lora->b, r*M, lora->b->ne[2]), rows);
            ab_cur = ggml_sum_rows(ctx0, ggml_mul(ctx0, ggml_reshape_4d(ctx0, b, r, M, S, T),
                        ggml_reshape_4d(ctx0, t, r, 1, S, T)));
            ab_cur = ggml_reshape_3d(ctx0, ab_cur, M, S, T);
            ggml_backend_sched_set_tensor_backend(lctx.sched, a, lctx.backend_cpu);
            ggml_backend_sched_set_tensor_backend(lctx.sched, b, lctx.backend_cpu);
        }
        if (delta) {
            *delta = *delta ? name(ggml_add(ctx0, *delta, ab_cur), "lora_sum") : ab_cur;
        } else {
            res = name(ggml_add(ctx0, res, ab_cur), "lora_add");
        }
    }
    return res;
}

ggml_tensor * llm_build_context::llm_build_lora_mm_id(
        struct llama_context & lctx,
         struct ggml_context * ctx0,
          struct ggml_tensor * w,   // struct ggml_tensor * as
          struct ggml_tensor * cur, // struct ggml_tensor * b
          struct ggml_tensor * ids,
          struct ggml_tensor * cache_w,
          struct ggml_tensor * cache_ids,
          bool fuse_signs) {
    auto * res = build_mm_id(lctx, ctx0, w, cur, ids, cache_w, cache_ids, w, fuse_signs);
    return add_lora_mm_id(lctx, ctx0, res, w, cur, ids);
}

ggml_tensor * llm_build_context::llm_build_norm(
        ggml_context * ctx,
         ggml_tensor * cur,
        const llama_hparams & hparams,
         ggml_tensor * mw,
         ggml_tensor * mb,
              llm_norm_type   type,
         const llm_build_cb & cb, int il, float scale_eps) {

    if (type == LLM_NORM_RMS && mw) {
        cur = ggml_fused_rms_norm(ctx, cur, mw, scale_eps * hparams.f_norm_rms_eps);
        if (mb) {
            cb(cur, "fused_norm", il);
            cur = ggml_add(ctx, cur, mb);
        }
        return cur;
    }

    switch (type) {
        case LLM_NORM:     cur = ggml_norm    (ctx, cur, hparams.f_norm_eps);     break;
        case LLM_NORM_RMS: cur = ggml_rms_norm(ctx, cur, scale_eps * hparams.f_norm_rms_eps); break;
    }

    if (mw || mb) {
        cb(cur, "norm", il);
    }

    if (mw) {
        cur = ggml_mul(ctx, cur, mw);
        if (mb) {
            cb(cur, "norm_w", il);
        }
    }

    if (mb) {
        cur = ggml_add(ctx, cur, mb);
    }

    return cur;
}

ggml_tensor * llm_build_context::get_input_tensor_sm_graph(ggml_context * ctx, ggml_tensor * input, int id) {
    auto cur = input;
    if (input->op == GGML_OP_REDUCE) {
        auto view_src = input->view_src;
        GGML_ASSERT(view_src);
        cur = input->src[id];
        if (!cur) {
            GGML_ASSERT((input->op_params[4] & (1u << id)) == 0);
            cur = ggml_dup_tensor(ctx, input);
            input->src[id] = cur;
            input->op_params[4] |= (1u << id);
        }
        else if (cur == view_src) {
            cur = input;
        }
    }
    return cur;
}

ggml_tensor * llm_build_context::do_split_norm(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * the_norm, const llama_hparams & hparams,
        const llm_build_cb & cb, int id, int il_cb, bool is_norm) {
    if (the_norm && the_norm->extra) {
        auto norm = (ggml_split_tensor_t *)the_norm->extra;
        GGML_ASSERT(norm->splits[id]);
        if (is_norm) {
            cur = ggml_fused_norm(ctx, cur, norm->splits[id], hparams.f_norm_eps);
        } else {
            cur = llm_build_context::llm_build_norm(ctx, cur, hparams, norm->splits[id], NULL, LLM_NORM_RMS, cb, il_cb);
        }
        cb(cur, "inp_normed", il_cb);
    }
    if (cur->type != GGML_TYPE_F32) {
        cur = ggml_cast(ctx, cur, GGML_TYPE_F32);
    }
    return cur;
}

static ggml_tensor * llm_do_split_post_norm(ggml_context * ctx, ggml_tensor * cur, post_norm_data * pnd, int id, int n_device, const char * tag, int il_cb, const llm_build_cb & cb) {
    auto pn_extra = (ggml_split_tensor_t *)pnd->norm->extra;
    GGML_ASSERT(pn_extra && pn_extra->splits[id]);
    GGML_ASSERT((int)pnd->next_input.size() == n_device);
    cur = ggml_fused_rms_norm(ctx, cur, pn_extra->splits[id], pnd->f_rms_eps);
    cb(cur, tag, il_cb);
    auto add = pnd->next_input[id];
    if (!add) {
        for (int j = 0; j < n_device; ++j) {
            if (pnd->next_input[j]) {
                add = pnd->next_input[j];
                break;
            }
        }
        GGML_ASSERT(add);
    }
    cur = ggml_add(ctx, cur, add);
    cb(cur, "inp_added", il_cb);
    pnd->next_input[id] = cur;
    return cur;
}

#if defined(GGML_USE_METAL) || defined(GGML_USE_VULKAN) || defined(GGML_USE_SYCL) || defined(GGML_USE_CANN)
static constexpr bool fused_situ_on_gpu = false;
#else
static constexpr bool fused_situ_on_gpu = true;
#endif

namespace {
static ggml_tensor * build_situ_activation(
        ggml_context * ctx, ggml_tensor * gate, ggml_tensor * up,
        float beta, float linear_beta,
        const llm_build_cb & cb, int il,
        const std::function<void(ggml_tensor *)> & on_op) {
    ggml_tensor * gate_softcap = ggml_softcap(ctx, gate, 1.0f / beta, beta);
    cb(gate_softcap, "gate_softcap", il);
    on_op(gate_softcap);
    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);
    on_op(gate_sigmoid);
    ggml_tensor * situ_gate = ggml_mul(ctx, gate_softcap, gate_sigmoid);
    cb(situ_gate, "situ)_gate", il);
    on_op(situ_gate);
    ggml_tensor * situ_up = up;
    if (linear_beta > 0.0f) {
        situ_up = ggml_softcap(ctx, up, 1.0f / linear_beta, linear_beta);
        cb(situ_up, "situ_up", il);
        on_op(situ_up);
    }
    ggml_tensor * result = ggml_mul(ctx, situ_gate, situ_up);
    cb(result, "situ", il);
    on_op(result);
    return result;
}
}

// GLM4 and GLM4_MOE seem to have numerical issues with half-precision accumulators.
static inline ggml_prec llm_build_ffn_prec(const llama_model & model) {
    return model.arch == LLM_ARCH_GLM4 || model.arch == LLM_ARCH_GLM4_MOE ? GGML_PREC_F32 : GGML_PREC_DEFAULT;
}

static bool has_up_gate_lora(const llama_context & lctx, ggml_tensor * up, ggml_tensor * gate) {
    for (const auto & it : lctx.lora_adapters) {
        if ((up && it.first->get_weight(up)) || (gate && it.first->get_weight(gate))) return true;
    }
    return false;
}

static ggml_tensor * llm_build_relu_sqr_input(ggml_context * ctx, const llama_hparams & hp, ggml_tensor * x) {
    const float scale = hp.nemochonk_squared_relu_tanh_clamp_scale;
    if (!scale) {
        return x;
    }
    return ggml_softcap(ctx, x, 1.0f / scale, scale);
}

ggml_tensor * llm_build_context::llm_build_ffn(
        ggml_context * ctx,
       llama_context & lctx,
         ggml_tensor * ffn_norm,
         ggml_tensor * input,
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
         const llm_build_cb & cb, int il, ggml_cgraph * graph, bool add_input,
         bool is_norm, ggml_tensor * add_extra,
         ggml_tensor * post_norm, float post_norm_eps,
         post_norm_data * pnd) {

    auto can_fuse_up_gate = [type_op] (const ggml_tensor * u, const ggml_tensor * g) {
        if (u->type == GGML_TYPE_F8_E4M3_KS || u->type == GGML_TYPE_F8_E4M3_B128) return false;
        if (type_op != LLM_FFN_SWIGLU_OAI && type_op != LLM_FFN_SITU) return true;
        return ggml_is_quantized(u->type) && u->type == g->type;
    };

    if (!up_b && !up_s && !gate_b && !gate_s && !down_b && !down_s &&
        // gateless FFNs (relu^2(up)) have no gate tensor; this used to dereference it
        up->extra && gate && gate->extra && down->extra && type_gate == LLM_FFN_PAR &&
        (type_op == LLM_FFN_SILU || type_op == LLM_FFN_RELU || type_op == LLM_FFN_SWIGLU_OAI || (type_op == LLM_FFN_SITU && lctx.model.n_gpu_layers == 0) || (type_op == LLM_FFN_GELU && !act_scales))) {
        auto unary_op = type_op == LLM_FFN_SILU ? GGML_UNARY_OP_SILU :
                        type_op == LLM_FFN_RELU ? GGML_UNARY_OP_RELU :
                        type_op == LLM_FFN_GELU ? GGML_UNARY_OP_GELU :
                        type_op == LLM_FFN_SITU ? GGML_UNARY_OP_SITU_GLU : GGML_UNARY_OP_SWIGLU_OAI;
        auto u = (ggml_split_tensor_t *)up->extra;
        auto g = (ggml_split_tensor_t *)gate->extra;
        auto d = (ggml_split_tensor_t *)down->extra;
        GGML_ASSERT(u->n_device == g->n_device && u->n_device == d->n_device);
        std::vector<ggml_tensor *> ffn(u->n_device, nullptr);
        int id_last = -1;
        for (int id = 0; id < u->n_device; ++id) {
            int il_cb = 1000*(id+1) + il;
            auto split_u = u->splits[id];
            auto split_g = g->splits[id];
            auto split_d = d->splits[id];
            GGML_ASSERT((!split_u && !split_g && !split_d) || (split_u && split_g && split_d));
            if (!split_u) continue;
            auto cur = get_input_tensor_sm_graph(ctx, input, id);
            if (pnd) {
                cur = llm_do_split_post_norm(ctx, cur, pnd, id, u->n_device, "attn_post_norm", il_cb, cb);
            }
            cur = do_split_norm(ctx, cur, ffn_norm, lctx.model.hparams, cb, id, il_cb, is_norm);
            if (input->op != GGML_OP_REDUCE) {
                cur->op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t) - 1] = 0xff;
            }
            if (can_fuse_up_gate(split_u, split_g)) {
                if (lctx.model.nt_exact_cols(split_u) || lctx.model.nt_exact_cols(split_g)) {
                    auto up_cur   = llm_build_lora_mm(lctx, ctx, split_u, cur);
                    cb(up_cur, "ffn_up_nt", il);
                    auto gate_cur = llm_build_lora_mm(lctx, ctx, split_g, cur);
                    cb(gate_cur, "ffn_gate_nt", il);
                    cur = ggml_fused_mul_unary(ctx, gate_cur, up_cur, unary_op);
                    cb(cur, "ffn_unary_nt", il);
                } else {
                    cur = ggml_fused_up_gate(ctx, split_u, split_g, cur, unary_op);
                    cb(cur, "ffn_up_gate", il_cb);
                    *(float *)(cur->op_params + 1) = lctx.model.swiglu_limit(il, lctx.model.arch == LLM_ARCH_BAILINGMOE3);
                    *(float *)(cur->op_params + 2) = lctx.model.hparams.situ_beta;
                    *(float *)(cur->op_params + 3) = lctx.model.hparams.situ_linear_beta;
                }
            } else {
                auto up_cur   = llm_build_lora_mm(lctx, ctx, split_u, cur);
                cb(up_cur, "ffn_up", il);
                auto gate_cur = llm_build_lora_mm(lctx, ctx, split_g, cur);
                cb(gate_cur, "ffn_gate", il);
                cur = ggml_swiglu_oai(ctx, gate_cur, up_cur, 1.702f, 7.0f);
                cb(cur, "ffn_swiglu_oai", il_cb);
            }
            cur = llm_build_lora_mm(lctx, ctx, split_d, cur, llm_build_ffn_prec(lctx.model));
            cb(cur, "ffn_down", il_cb);
            if (cur->ne[1] > 32 && lctx.cparams.reduce_type != GGML_TYPE_F32) {
                cur = ggml_cast(ctx, cur, lctx.cparams.reduce_type);
            }
            if (add_extra && add_extra->op == GGML_OP_REDUCE && add_extra->op_params[3] == 1 && add_extra->src[id]) {
                // When the reduce op is turned off via op_params[3] == 1, we need to add each src
                // rtaher than add the reduced add_extra result to the ffn reduced ffn result.
                cur = ggml_add(ctx, cur, add_extra->src[id]);
                cb(cur, "ffn_with_extra", il_cb);
            }
            if (graph) {
                ggml_build_forward_expand(graph, cur);
            }
            ffn[id] = cur;
            id_last = id;
        }
        GGML_ASSERT(id_last >= 0);
        if (add_input) {
            ffn[id_last] = ggml_add(ctx, ffn[id_last], input);
            cb(ffn[id_last], "ffn_with_inp", il);
        }
        if (add_extra && !(add_extra->op == GGML_OP_REDUCE && add_extra->op_params[3] == 1)) {
            ffn[id_last] = ggml_add(ctx, ffn[id_last], add_extra);
            cb(ffn[id_last], "ffn_with_inp", il);
        }
        auto cur = ggml_reduce(ctx, ffn.data(), u->n_device, GGML_OP_ADD);
        cb(cur, "ffn_combined", il);
        ggml_build_forward_expand(graph, cur);
        return cur;
    }

    if (add_extra && add_extra->op == GGML_OP_REDUCE && add_extra->op_params[3] == 1) {
        add_extra->op_params[3] = 0;
    }
    auto cur = input;
    //if (input->op == GGML_OP_REDUCE) {
    //    if (input->src[lctx.model.main_gpu]) cur = input->src[lctx.model.main_gpu];
    //}
    if (ffn_norm) {
        auto the_ffn_norm = ffn_norm->extra ? ((ggml_split_tensor_t *)ffn_norm->extra)->splits[lctx.model.main_gpu] : ffn_norm;
        cur = llm_build_norm(ctx, cur, lctx.model.hparams, the_ffn_norm, NULL, is_norm ? LLM_NORM : LLM_NORM_RMS, cb, il);
        cb(input, "ffn_norm", il);
    }
    if (cur->type != GGML_TYPE_F32) {
        cur = ggml_cast(ctx, cur, GGML_TYPE_F32);
    }

    // the fused up/gate op consumes the activation as-is, so apply the Hadamard transform for
    // Hadamard-folded (Prism) up/gate weights before it
    if (lctx.cparams.fused_up_gate && !lctx.model.nt_exact_cols(up) && !lctx.model.nt_exact_cols(gate) &&
        up && gate && can_fuse_up_gate(up, gate) && up->type != GGML_TYPE_PQ2_0 && up->type != GGML_TYPE_PQ2_0_R8 &&
        up->type != GGML_TYPE_PTQ1_0 && up->type != GGML_TYPE_PTQ1_0_R8 &&
        !up_b && !up_s && !gate_b && !gate_s && type_gate == LLM_FFN_PAR &&
        !has_up_gate_lora(lctx, up, gate) &&
        (type_op == LLM_FFN_SILU || type_op == LLM_FFN_RELU || type_op == LLM_FFN_SWIGLU_OAI || (type_op == LLM_FFN_SITU && (fused_situ_on_gpu || lctx.model.n_gpu_layers == 0) && lctx.lora_adapters.empty()) || (type_op == LLM_FFN_GELU && !act_scales))) {

        auto hadamard_u = lctx.model.hadamard_rotation(up);
        auto hadamard_g = lctx.model.hadamard_rotation(gate);
        if (hadamard_u && hadamard_g && hadamard_u != hadamard_g) {
            printf("Oops: hadamard_u != hadamard_g?\n");
        }
        if ((!hadamard_u && !hadamard_g) || (hadamard_u == hadamard_g) || (hadamard_u && hadamard_g && *hadamard_u == *hadamard_g)) {
            if (hadamard_u) {
                cur = llm_build_hadamard_rotate(ctx, cur, *hadamard_u, false, true);
            }
            auto unary_op = type_op == LLM_FFN_SILU ? GGML_UNARY_OP_SILU :
                            type_op == LLM_FFN_RELU ? GGML_UNARY_OP_RELU :
                            type_op == LLM_FFN_GELU ? GGML_UNARY_OP_GELU :
                            type_op == LLM_FFN_SITU ? GGML_UNARY_OP_SITU_GLU : GGML_UNARY_OP_SWIGLU_OAI;
            cur = ggml_fused_up_gate(ctx, up, gate, cur, unary_op);
            cb(cur, "ffn_up_gate", il);
            *(float *)(cur->op_params + 1) = lctx.model.swiglu_limit(il, true);
            *(float *)(cur->op_params + 2) = lctx.model.hparams.situ_beta;
            *(float *)(cur->op_params + 3) = lctx.model.hparams.situ_linear_beta;
            if (down) {
                cur = llm_build_lora_mm(lctx, ctx, down, cur, llm_build_ffn_prec(lctx.model));
                cb(cur, "ffn_down", il);
            }
            if (down_b) {
                cur = ggml_add(ctx, cur, down_b);
                cb(cur, "ffn_down_b", il);
            }
            if (down_s) {
                cur = ggml_mul(ctx, cur, down_s);
                cb(cur, "ffn_down_s", il);
            }
            if (post_norm) {
                if (post_norm_eps > 0.0f) {
                    cur = ggml_fused_rms_norm(ctx, cur, post_norm, post_norm_eps);
                } else {
                    cur = llm_build_norm(ctx, cur, lctx.model.hparams, post_norm, NULL, LLM_NORM_RMS, cb, il);
                }
                cb(cur, "ffn_post_normed", il);
            }
            if (add_input) {
                cur = ggml_add(ctx, cur, input);
                cb(cur, "ffn_out_with_inp", il);
            }
            if (add_extra) {
                cur = ggml_add(ctx, cur, add_extra);
                cb(cur, "ffn_out_with_inp", il);
            }
        }
        return cur;
    }

    struct ggml_tensor * tmp = up ? llm_build_lora_mm(lctx, ctx, up, cur) : cur;
    cb(tmp, "ffn_up", il);

    if (up_b) {
        tmp = ggml_add(ctx, tmp, up_b);
        cb(tmp, "ffn_up_b", il);
    }

    if (up_s) {
        tmp = ggml_mul(ctx, tmp, up_s);
        cb(tmp, "ffn_up_s", il);
    }

    if (gate) {
        switch (type_gate) {
            case LLM_FFN_SEQ:
                {
                    cur = llm_build_lora_mm(lctx, ctx, gate, tmp);
                    cb(cur, "ffn_gate", il);
                } break;
            case LLM_FFN_PAR:
                {
                    cur = llm_build_lora_mm(lctx, ctx, gate, cur);
                    cb(cur, "ffn_gate", il);
                } break;
        }

        if (gate_b) {
            cur = ggml_add(ctx, cur, gate_b);
            cb(cur, "ffn_gate_b", il);
        }

        if (gate_s) {
            cur = ggml_mul(ctx, cur, gate_s);
            cb(cur, "ffn_gate_s", il);
        }

    } else {
        cur = tmp;
    }

    // Only fold the parallel gate when a gate weight is actually present.
    // Gateless FFNs (e.g. Nemotron-H relu^2(up)) arrive here with `cur` already
    // equal to `tmp`; folding unconditionally would compute op(up)*up instead of op(up).
    if (gate && type_gate == LLM_FFN_PAR &&
       (type_op == LLM_FFN_SILU || type_op == LLM_FFN_RELU || (type_op == LLM_FFN_GELU && !act_scales))) {
        cur = ggml_fused_mul_unary(ctx, cur, tmp, type_op == LLM_FFN_SILU ? GGML_UNARY_OP_SILU :
                                                  type_op == LLM_FFN_RELU ? GGML_UNARY_OP_RELU : GGML_UNARY_OP_GELU);
        *((float *)(cur->op_params + 1)) = lctx.model.swiglu_limit(il, true);
    }
    else {

    switch (type_op) {
        case LLM_FFN_SITU:
            {
                const auto & hp = lctx.model.hparams;
                auto situ_gate = [&](ggml_tensor * x, float beta) {
                    return ggml_mul(ctx, ggml_softcap(ctx, x, 1.0f/beta, beta), ggml_sigmoid(ctx, x));
                };
                auto situ_up = [&](ggml_tensor * x, float beta) {
                    return beta > 0.0f ? ggml_softcap(ctx, x, 1.0f/beta, beta) : x;
                };
                cur = ggml_mul(ctx, situ_gate(cur, hp.situ_beta), situ_up(tmp, hp.situ_linear_beta));
                type_gate = LLM_FFN_SEQ;
                cb(cur, "ffn_situ", il);
            } break;
        case LLM_FFN_SILU:
            {
                if (lctx.model.arch == LLM_ARCH_STEP35 || lctx.model.arch == LLM_ARCH_BAILINGMOE3) {
                    cur = ggml_fused_mul_unary(ctx, cur, up, GGML_UNARY_OP_SILU);
                    *(float *)(cur->op_params + 1) = lctx.model.swiglu_limit(il, true);
                    type_gate = LLM_FFN_SEQ;
                    break;
                }
                cur = ggml_silu(ctx, cur);
                cb(cur, "ffn_silu", il);
            } break;
        case LLM_FFN_GELU:
            {
                cur = ggml_gelu(ctx, cur);
                cb(cur, "ffn_gelu", il);
                if (act_scales != NULL) {
                    cur = ggml_div(ctx, cur, act_scales);
                    cb(cur, "ffn_act", il);
                }
            } break;
        case LLM_FFN_RELU:
            {
                cur = ggml_relu(ctx, cur);
                cb(cur, "ffn_relu", il);
            } break;
        case LLM_FFN_RELU_SQR:
            {
                // relu(x)*x == relu(x)^2, in one pass: upstream has a dedicated fused kernel for
                // exactly this, and two passes cost 2x the bandwidth on prefill
                cur = llm_build_relu_sqr_input(ctx, lctx.model.hparams, cur);
                cb(cur, "relu_inp_1", il);
                cur = ggml_fused_mul_unary_inplace(ctx, cur, cur, GGML_UNARY_OP_RELU);
                cb(cur, "ffn_relu_sqr", il);
            } break;
        case LLM_FFN_SWIGLU:
            {
                cur = ggml_swiglu(ctx, cur);
                cb(cur, "ffn_swiglu", il);
            } break;
        case LLM_FFN_SWIGLU_OAI:
            {
                constexpr float alpha = 1.702f;
                constexpr float limit = 7.0f;
                cur = ggml_swiglu_oai(ctx, cur, tmp, alpha, limit);
                cb(cur, "ffn_swiglu_oai", il);
                type_gate = LLM_FFN_SEQ;
            } break;
        default:
            GGML_ABORT("fatal error");
    }

    if (gate && type_gate == LLM_FFN_PAR) {
        cur = ggml_mul(ctx, cur, tmp);
        cb(cur, "ffn_gate_par", il);
    }
    }

    if (down) {
        cur = llm_build_lora_mm(lctx, ctx, down, cur, llm_build_ffn_prec(lctx.model));
        cb(cur, "ffn_down", il);
    }

    if (down_b) {
        cb(cur, "ffn_down", il);
    }

    if (down_b) {
        cur = ggml_add(ctx, cur, down_b);
    }

    if (down_s) {
        cur = ggml_mul(ctx, cur, down_s);
        cb(cur, "ffn_down_s", il);
    }

    if (post_norm) {
        if (post_norm_eps > 0.0f) {
            cur = ggml_fused_rms_norm(ctx, cur, post_norm, post_norm_eps);
        } else {
            cur = llm_build_norm(ctx, cur, lctx.model.hparams, post_norm, NULL, LLM_NORM_RMS, cb, il);
        }
        cb(cur, "ffn_post_normed", il);
    }

    if (add_input) {
        cur = ggml_add(ctx, cur, input);
        cb(cur, "ffn_out_with_inp", il);
    }
    if (add_extra) {
        cur = ggml_add(ctx, cur, add_extra);
        cb(cur, "ffn_out_with_inp", il);
    }

    return cur;
}


ggml_tensor * llm_build_context::llm_build_moe_ffn(
        ggml_context * ctx,
       llama_context & lctx,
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
         const llm_build_cb & cb, int il, ggml_cgraph * graph, bool add_input,
         ggml_tensor * up_gate_exps, ggml_tensor * up_gate_exps_b,
         ggml_tensor * input_logits, ggml_tensor * down_exps_s,
         ggml_tensor * selected_experts) {

    GGML_ASSERT(gate_inp || input_logits);

    auto input = cur;

    int64_t n_embd = cur->ne[0];
    int64_t n_tokens = cur->ne[1];
    bool weight_before_ffn = lctx.model.arch == LLM_ARCH_LLAMA4; // for llama4, we apply the sigmoid-ed weights before the FFN

    ggml_tensor * logits = gate_inp ? llm_build_lora_mm(lctx, ctx, gate_inp, cur) : input_logits; // [n_expert, n_tokens]
    cb(logits, "ffn_moe_logits", il);

    if (lctx.model.arch == LLM_ARCH_INKLING2_LOOP && logits->op == GGML_OP_MUL_MAT) {
        ggml_mul_mat_set_prec(logits, GGML_PREC_F32);
    }

    if (gate_inp_b) {
        logits = ggml_add(ctx, logits, gate_inp_b);
        cb(logits, "ffn_moe_logits_biased", il);
    }

    if (gating_op == LLM_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS) {
        ggml_mul_mat_set_prec(logits, GGML_PREC_F32);
    }

    //ggml_tensor * probs = ggml_soft_max(ctx, logits); // [n_expert, n_tokens]
    ggml_tensor * probs = nullptr;
    switch (gating_op) {
        case LLM_EXPERT_GATING_FUNC_SOFTMAX:
            {
                probs = ggml_soft_max(ctx, logits); // [n_expert, n_tokens]
            } break;
        case LLM_EXPERT_GATING_FUNC_SIGMOID:
            {
                probs = ggml_sigmoid(ctx, logits); // [n_expert, n_tokens]
            } break;
        case LLM_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT:
            {
                probs = logits; // [n_expert, n_tokens]
            } break;
        case LLM_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS:
            {
                //probs = ggml_sqrt(ctx, ggml_softplus(ctx, logits)); // [n_expert, n_tokens]
                probs = ggml_sqrt_softplus(ctx, logits); // [n_expert, n_tokens]
            } break;
        default:
            GGML_ABORT("fatal error");
    }
    cb(probs, "ffn_moe_probs", il);

    // add experts selection bias - introduced in DeepSeek V3
    // leave probs unbiased as it's later used to get expert weights
    ggml_tensor * selection_probs = probs;
    if (exp_probs_b != nullptr) {
        selection_probs = ggml_add(ctx, probs, exp_probs_b);
        cb(selection_probs, "ffn_moe_probs_biased", il);
    }

    // llama4 doesn't have exp_probs_b, and sigmoid is only used after top_k
    // see: https://github.com/meta-llama/llama-models/blob/699a02993512fb36936b1b0741e13c06790bcf98/models/llama4/moe.py#L183-L198
    if (lctx.model.arch == LLM_ARCH_LLAMA4) {
        selection_probs = logits;
    }

    // select experts
    if (selected_experts == nullptr) {
        const bool grouped_routing = lctx.cparams.grouped_expert_routing &&
                (lctx.model.arch == LLM_ARCH_BAILINGMOE2 || lctx.model.arch == LLM_ARCH_BAILINGMOE3);
        if (grouped_routing && n_tokens > 0) {
            auto& hparams = lctx.model.hparams;
            selected_experts = ggml_grouped_topk(ctx, selection_probs, hparams.n_expert_groups, hparams.n_group_used, 2, n_expert_used);
        } else {
            //selected_experts = ggml_top_k_thresh(ctx, selection_probs, n_expert_used,
            //        lctx.cparams.min_experts, lctx.cparams.thresh_experts); // [n_expert_used, n_tokens]
            selected_experts = ggml_top_k(ctx, selection_probs, n_expert_used); // [n_expert_used, n_tokens]
        }
    }

    cb(selected_experts, "ffn_moe_topk", il);
    n_expert_used = selected_experts->ne[0];
    ggml_tensor * weights = ggml_get_rows(ctx,
            ggml_reshape_3d(ctx, probs, 1, n_expert, n_tokens), selected_experts); // [1, n_expert_used, n_tokens]
    cb(weights, "ffn_moe_weights", il);

    if (gating_op == LLM_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT) {
        weights = ggml_reshape_2d(ctx, weights, n_expert_used, n_tokens);
        weights = ggml_soft_max_inplace(ctx, weights); // [n_expert_used, n_tokens]
        weights = ggml_reshape_3d(ctx, weights, 1, n_expert_used, n_tokens);
        cb(weights, "ffn_moe_weights_softmax", il);
    }

    if (norm_w) {
        weights = ggml_reshape_2d(ctx, weights, n_expert_used, n_tokens);

        ggml_tensor * weights_sum = ggml_sum_rows(ctx, weights); // [1, n_tokens]
        cb(weights_sum, "ffn_moe_weights_sum", il);

        if (lctx.model.arch == LLM_ARCH_INKLING2_LOOP) {
            weights_sum = ggml_scale_bias(ctx, weights_sum, 1.0f, 1e-20f);
        }

        if (lctx.model.arch == LLM_ARCH_LAGUNA) {
            weights_sum = ggml_clamp(ctx, weights_sum, 6.103515625e-5f, INFINITY);
            cb(weights_sum, "ffn_moe_weights_sum_clamped", il);
        } else if (lctx.model.arch == LLM_ARCH_BAILINGMOE2 || lctx.model.arch == LLM_ARCH_BAILINGMOE3 || lctx.model.arch == LLM_ARCH_STEP35) {
            weights_sum = ggml_scale_bias(ctx, weights_sum, 1.0, 1e-20);
            cb(weights_sum, "ffn_moe_weights_sum_biased", il);
        }

        weights = ggml_div(ctx, weights, weights_sum); // [n_expert_used, n_tokens]
        cb(weights, "ffn_moe_weights_norm", il);

        weights = ggml_reshape_3d(ctx, weights, 1, n_expert_used, n_tokens);
    }
    if (scale_w && std::abs(w_scale-1) > 1e-5f) {
        weights = ggml_scale(ctx, weights, w_scale);
        cb(weights, "ffn_moe_weights_scaled", il);
    }

    if (graph) {
        ggml_build_forward_expand(graph, weights);
    }

    auto cache_lookup = llama_moe_cache_graph_detail::lookup(ctx, lctx, cb, il, n_tokens,
            n_expert_used, selected_experts, up_gate_exps, up_exps, gate_exps, down_exps,
            /*allow_direct=*/ !(up_gate_exps_b || up_exps_b || gate_exps_b || down_exps_b));
    ggml_tensor * cache_ids = cache_lookup.cache_ids;
    ggml_tensor * cached_up_gate = cache_lookup.cached_up_gate;
    ggml_tensor * cached_up = cache_lookup.cached_up;
    ggml_tensor * cached_gate = cache_lookup.cached_gate;
    ggml_tensor * cached_down = cache_lookup.cached_down;
    ggml_tensor * share_gpu_ids = cache_lookup.share_gpu_ids;
    ggml_tensor * share_cpu_ids = cache_lookup.share_cpu_ids;
    ggml_tensor * share_gpu_bias_ids = cache_lookup.share_gpu_bias_ids;
    ggml_tensor * share_cpu_bias_ids = cache_lookup.share_cpu_bias_ids;
    bool share_ids_ready = cache_lookup.share_ids_ready;

    cur = ggml_reshape_3d(ctx, cur, n_embd, 1, n_tokens);

    if (weight_before_ffn) {
        // TODO: this is a workaround as we don't yet have a repeat op that takes custom dim (ggml_repeat_4d)
        ggml_tensor * repeated = ggml_new_tensor_3d(ctx, cur->type, n_embd, n_expert_used, n_tokens);
        repeated = ggml_repeat(ctx, cur, repeated); // [n_embd, n_expert_used, n_tokens]
        cur = ggml_mul(ctx, repeated, weights);
        cb(cur, "ffn_moe_weighted", il);
    }

    // For now we don't modify the fused up/gate op to include biases.
    // Hence, if we have biases, we cannot use fmoe.
    //
    //bool can_use_fmoe = !up_exps_b && !gate_exps_b && (type_op == LLM_FFN_SILU || type_op == LLM_FFN_GELU);
    const bool adapted_up_gate = has_up_gate_lora(lctx, up_exps, gate_exps) || has_up_gate_lora(lctx, up_gate_exps, nullptr);
    bool can_use_fmoe = !adapted_up_gate && (type_op == LLM_FFN_SILU || type_op == LLM_FFN_GELU ||
                         type_op == LLM_FFN_SWIGLU_OAI ||
                         (type_op == LLM_FFN_SITU && (fused_situ_on_gpu || lctx.model.n_gpu_layers == 0) &&
                          lctx.lora_adapters.empty() && lctx.cparams.fused_moe_up_gate));
    auto fused_up_gate_op = [&]() {
        return type_op == LLM_FFN_SILU ? GGML_UNARY_OP_SILU :
               type_op == LLM_FFN_GELU ? GGML_UNARY_OP_GELU :
               type_op == LLM_FFN_SITU ? GGML_UNARY_OP_SITU_GLU : GGML_UNARY_OP_SWIGLU_OAI;
    };
    auto set_fused_up_gate_params = [&](ggml_tensor * op) {
        *((float *)(op->op_params + 1)) = lctx.model.swiglu_limit(il, false);
        *((float *)(op->op_params + 2)) = lctx.model.hparams.situ_beta;
        *((float *)(op->op_params + 3)) = lctx.model.hparams.situ_linear_beta;
        if (lctx.cparams.force_experts_offload_device) {
            op->op_params[11] = lctx.model.default_layer_device[il] + 1;
        }
    };
    const bool nt_experts = lctx.model.nt_exact_cols(up_exps) || lctx.model.nt_exact_cols(gate_exps) || lctx.model.nt_exact_cols(up_gate_exps);
    if (nt_experts) {
        const bool nt_pair = up_gate_exps ? lctx.model.nt_exact_cols(up_gate_exps) != nullptr :
            up_exps && gate_exps && lctx.model.nt_exact_cols(up_exps) && lctx.model.nt_exact_cols(gate_exps) &&
            up_exps->type == gate_exps->type && ggml_are_same_shape(up_exps, gate_exps);
        can_use_fmoe = can_use_fmoe && nt_pair && type_op != LLM_FFN_SWIGLU_OAI && !share_ids_ready && lctx.lora_adapters.empty() &&
            !up_gate_exps_b && !up_exps_b && !gate_exps_b;
    }
    auto nt_attach_exact_cols = [&](ggml_tensor * op, bool cached) {
        if (!nt_experts) return;
        auto exact_cols = [&](ggml_tensor * w) {
            auto ex = llm_nt_exact_cols(ctx, lctx.model, w);
            if (cached) {
                ex.cols = lctx.moe_cache->get_experts(ex.cols);
                ex.vals = lctx.moe_cache->get_experts(ex.vals);
                GGML_ASSERT(ex.cols && ex.vals && "NT exact columns are missing from the expert cache");
            }
            return ex;
        };
        if (up_gate_exps) {
            auto ex = exact_cols(up_gate_exps);
            ggml_moe_up_gate_set_exact_cols(op, ex.cols, ex.vals, nullptr, nullptr);
        } else {
            auto exu = exact_cols(up_exps), exg = exact_cols(gate_exps);
            ggml_moe_up_gate_set_exact_cols(op, exu.cols, exu.vals, exg.cols, exg.vals);
        }
    };

    bool share_offload_eligible = false;
    bool share_situ_use_fused = false;
    if (share_ids_ready && n_tokens <= 32) {
        ggml_backend_t gpu_backend = lctx.moe_cache->backend(il);
        ggml_backend_t cpu_backend = lctx.backend_cpu;
        ggml_tensor * probe_input = ggml_reshape_3d(ctx, cur, n_embd, 1, n_tokens);
        const bool have_bias = up_gate_exps_b || up_exps_b || gate_exps_b;
        const bool use_fused = can_use_fmoe && !have_bias && (up_gate_exps ||
                (lctx.cparams.fused_moe_up_gate && up_exps->type == gate_exps->type));
        std::vector<ggml_tensor *> host_ops, cached_ops;
        auto host_matmul = [&](ggml_tensor * weight, ggml_tensor * input) {
            if (weight) host_ops.push_back(ggml_mul_mat_id(ctx, weight, input, selected_experts));
        };
        auto cached_matmul = [&](ggml_tensor * weight, ggml_tensor * input) {
            if (weight) cached_ops.push_back(ggml_mul_mat_id(ctx, weight, input, share_gpu_ids));
        };
        if (up_gate_exps) {
            host_matmul(up_gate_exps, probe_input);
        } else {
            host_matmul(up_exps, probe_input);
            host_matmul(gate_exps, probe_input);
        }
        ggml_tensor * down_input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, down_exps->ne[0], 1, n_tokens);
        host_matmul(down_exps, down_input);

        if (use_fused && up_gate_exps) {
            cached_ops.push_back(ggml_moe_up_gate_ext(ctx, cached_up_gate, nullptr, probe_input,
                    share_gpu_ids, nullptr, nullptr,
                    fused_up_gate_op()));
            set_fused_up_gate_params(cached_ops.back());
        } else if (use_fused) {
            cached_ops.push_back(ggml_moe_up_gate_ext(ctx, cached_up, cached_gate, probe_input,
                    share_gpu_ids, nullptr, nullptr,
                    fused_up_gate_op()));
            set_fused_up_gate_params(cached_ops.back());
        } else if (up_gate_exps) {
            cached_matmul(cached_up_gate, probe_input);
        } else {
            cached_matmul(cached_up, probe_input);
            cached_matmul(cached_gate, probe_input);
        }
        if (type_op == LLM_FFN_SITU) {
            ggml_tensor * probe_gate = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, down_exps->ne[0], 1, n_tokens);
            ggml_tensor * probe_up = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, down_exps->ne[0], 1, n_tokens);
            build_situ_activation(ctx, probe_gate, probe_up,
                    lctx.model.hparams.situ_beta, lctx.model.hparams.situ_linear_beta, cb, il,
                    [&](ggml_tensor * op) { host_ops.push_back(op); });
            if (use_fused) {
                cached_matmul(cached_down, down_input);
                share_situ_use_fused = llm_moe_cache_detail::share_ops_eligible(
                        gpu_backend, cpu_backend, host_ops, cached_ops);
                share_offload_eligible = share_situ_use_fused;
            }
            if (!share_offload_eligible) {
                cached_ops.clear();
                if (up_gate_exps) {
                    cached_matmul(cached_up_gate, probe_input);
                } else {
                    cached_matmul(cached_up, probe_input);
                    cached_matmul(cached_gate, probe_input);
                }
                ggml_tensor * gpu_probe_gate = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, down_exps->ne[0], 1, n_tokens);
                ggml_tensor * gpu_probe_up = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, down_exps->ne[0], 1, n_tokens);
                build_situ_activation(ctx, gpu_probe_gate, gpu_probe_up,
                        lctx.model.hparams.situ_beta, lctx.model.hparams.situ_linear_beta, cb, il,
                        [&](ggml_tensor * op) { cached_ops.push_back(op); });
                cached_matmul(cached_down, down_input);
                share_offload_eligible = llm_moe_cache_detail::share_ops_eligible(
                        gpu_backend, cpu_backend, host_ops, cached_ops);
            }
        } else {
            cached_matmul(cached_down, down_input);
            share_offload_eligible = llm_moe_cache_detail::share_ops_eligible(
                    gpu_backend, cpu_backend, host_ops, cached_ops);
        }
    }

    if (share_ids_ready && share_offload_eligible && (can_use_fmoe || type_op == LLM_FFN_SITU) && !weight_before_ffn && n_tokens <= 32 && lctx.model.hadamard_rotation(up_exps) == nullptr &&
            lctx.model.hadamard_rotation(gate_exps) == nullptr &&
            lctx.model.hadamard_rotation(up_gate_exps) == nullptr &&
            lctx.model.hadamard_rotation(down_exps) == nullptr) {
        ggml_backend_t gpu_backend = lctx.moe_cache->backend(il);
        ggml_backend_t cpu_backend = lctx.backend_cpu;
        ggml_tensor * share_cur = ggml_reshape_3d(ctx, cur, n_embd, 1, n_tokens);
        ggml_tensor * share_weights = weights;
        llama_moe_cache_graph_detail::placement placement{lctx.sched};
        auto & gpu_ops = placement.gpu_ops;
        auto & cpu_ops = placement.cpu_ops;
        auto padded_bias = [&](ggml_tensor * bias) {
            if (!bias) return (ggml_tensor *) nullptr;
            ggml_tensor * padded = ggml_pad(ctx, bias, 0, 1, 0, 0);
            ggml_backend_sched_set_tensor_backend(lctx.sched, padded, cpu_backend);
            cpu_ops.push_back(padded);
            return padded;
        };
        auto activate = [&](bool gpu, ggml_tensor * gate, ggml_tensor * up, std::vector<ggml_tensor *> & ops) {
            ggml_tensor * value = nullptr;
            if (type_op == LLM_FFN_SILU || type_op == LLM_FFN_GELU) {
                value = ggml_fused_mul_unary(ctx, gate, up,
                        type_op == LLM_FFN_SILU ? GGML_UNARY_OP_SILU : GGML_UNARY_OP_GELU);
                *((float *)(value->op_params + 1)) = lctx.model.swiglu_limit(il, false);
            } else if (type_op == LLM_FFN_SWIGLU_OAI) {
                value = ggml_swiglu_oai(ctx, gate, up, 1.702f, 7.0f);
            } else if (type_op == LLM_FFN_SITU) {
                const auto & hp = lctx.model.hparams;
                ggml_backend_t backend = gpu ? gpu_backend : cpu_backend;
                value = build_situ_activation(ctx, gate, up, hp.situ_beta, hp.situ_linear_beta, cb, il,
                        [&](ggml_tensor * op) { placement.force_op(backend, op, ops); });
            }
            if (value && type_op != LLM_FFN_SITU) ops.push_back(value);
            return value;
        };
        auto build_par = [&](bool gpu, std::vector<ggml_tensor *> & ops) {
            ggml_tensor * ids_w = gpu ? share_gpu_ids : share_cpu_ids;
            ggml_tensor * ids_b = gpu ? share_gpu_bias_ids : share_cpu_bias_ids;
            ggml_tensor * w_up_gate = gpu ? cached_up_gate : up_gate_exps;
            ggml_tensor * w_up = gpu ? cached_up : up_exps;
            ggml_tensor * w_gate = gpu ? cached_gate : gate_exps;
            const bool have_bias = up_gate_exps_b || up_exps_b || gate_exps_b;
            // The CPU side may use the fused up/gate op as well: the CPU kernels skip ids < 0,
            // which is exactly how the share map marks experts that run on the GPU.
            const bool use_fused = can_use_fmoe && !have_bias && (up_gate_exps ||
                    (lctx.cparams.fused_moe_up_gate && up_exps->type == gate_exps->type)) &&
                    (type_op != LLM_FFN_SITU || share_situ_use_fused);
            if (use_fused) {
                ggml_tensor * value;
                if (up_gate_exps) {
                    value = ggml_moe_up_gate_ext(ctx, w_up_gate, nullptr, share_cur, ids_w, nullptr, nullptr,
                            fused_up_gate_op());
                } else {
                    value = ggml_moe_up_gate_ext(ctx, w_up, w_gate, share_cur, ids_w, nullptr, nullptr,
                            fused_up_gate_op());
                }
                set_fused_up_gate_params(value);
                // CPU down ignores empty inputs, eval callbacks may still read them.
                if (!gpu && !lctx.cparams.cb_eval) {
                    ggml_moe_up_gate_set_no_write_empty(value);
                }
                ops.push_back(value);
                return value;
            }

            ggml_tensor * gate = nullptr;
            ggml_tensor * up = nullptr;
            if (up_gate_exps) {
                ggml_tensor * gate_up = llm_build_lora_mm_id(lctx, ctx, up_gate_exps, share_cur,
                        selected_experts, gpu ? cached_up_gate : nullptr, ids_w, true);
                cb(gate_up, "gate_up", il);
                placement.force_op(gpu ? gpu_backend : cpu_backend, gate_up, ops);
                if (up_gate_exps_b) {
                    ggml_tensor * bias = padded_bias(up_gate_exps_b);
                    gate_up = ggml_add_id(ctx, gate_up, bias, ids_b);
                    placement.force_op(gpu ? gpu_backend : cpu_backend, gate_up, ops);
                }
                const int64_t n_ff = gate_up->ne[0] / 2;
                gate = ggml_view_3d(ctx, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2],
                        gate_up->nb[1], gate_up->nb[2], 0);
                up = ggml_view_3d(ctx, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2],
                        gate_up->nb[1], gate_up->nb[2], n_ff * gate_up->nb[0]);
                if (!ggml_is_contiguous(gate)) {
                    gate = ggml_cont(ctx, gate);
                    placement.force_op(gpu ? gpu_backend : cpu_backend, gate, ops);
                    ops.push_back(gate);
                }
                if (!ggml_is_contiguous(up)) {
                    up = ggml_cont(ctx, up);
                    placement.force_op(gpu ? gpu_backend : cpu_backend, up, ops);
                    ops.push_back(up);
                }
                if (!up_gate_exps_b && (up_exps_b || gate_exps_b)) {
                    if (gate_exps_b) gate = ggml_add_id(ctx, gate, padded_bias(gate_exps_b), ids_b);
                    if (up_exps_b) up = ggml_add_id(ctx, up, padded_bias(up_exps_b), ids_b);
                    if (gate_exps_b) placement.force_op(gpu ? gpu_backend : cpu_backend, gate, ops);
                    if (up_exps_b) placement.force_op(gpu ? gpu_backend : cpu_backend, up, ops);
                }
            } else {
                up = llm_build_lora_mm_id(lctx, ctx, up_exps, share_cur, selected_experts,
                        gpu ? cached_up : nullptr, ids_w);
                cb(up, "ffn_up", il);
                gate = llm_build_lora_mm_id(lctx, ctx, gate_exps, share_cur, selected_experts,
                        gpu ? cached_gate : nullptr, ids_w);
                cb(gate, "ffn_gate", il);
                placement.force_op(gpu ? gpu_backend : cpu_backend, up, ops);
                placement.force_op(gpu ? gpu_backend : cpu_backend, gate, ops);
                if (up_exps_b) {
                    up = ggml_add_id(ctx, up, padded_bias(up_exps_b), ids_b);
                    placement.force_op(gpu ? gpu_backend : cpu_backend, up, ops);
                }
                if (gate_exps_b) {
                    gate = ggml_add_id(ctx, gate, padded_bias(gate_exps_b), ids_b);
                    placement.force_op(gpu ? gpu_backend : cpu_backend, gate, ops);
                }
            }
            return activate(gpu, gate, up, ops);
        };

        ggml_tensor * gpu_par = build_par(true, gpu_ops);
        ggml_tensor * cpu_par = build_par(false, cpu_ops);
        placement.force_op(gpu_backend, gpu_par, gpu_ops);
        placement.force_op(cpu_backend, cpu_par, cpu_ops);
        ggml_tensor * gpu_down = llm_build_lora_mm_id(lctx, ctx, down_exps, gpu_par,
                selected_experts, cached_down, share_gpu_ids);
        cb(gpu_down, "gpu_down", il);
        ggml_tensor * cpu_down = llm_build_lora_mm_id(lctx, ctx, down_exps, cpu_par,
                selected_experts, nullptr, share_cpu_ids);
        cb(cpu_down, "cpu_down", il);
        bool supported = placement.force_op(gpu_backend, gpu_down, gpu_ops) && placement.force_op(cpu_backend, cpu_down, cpu_ops);
        if (down_exps_b) {
            ggml_tensor * bias = padded_bias(down_exps_b);
            gpu_down = ggml_add_id(ctx, gpu_down, bias, share_gpu_bias_ids);
            cpu_down = ggml_add_id(ctx, cpu_down, bias, share_cpu_bias_ids);
            supported &= placement.force_op(gpu_backend, gpu_down, gpu_ops);
            supported &= placement.force_op(cpu_backend, cpu_down, cpu_ops);
        }
        // Visit CPU first so planning precedes GPU consumption of the paired map. With overlap the GPU
        // side is visited first instead and starts a new split; the lookups are expanded ahead of it
        // (below, once the mixed path is supported), so the scheduler can copy the CPU inputs early
        // and the CPU experts run while the GPU computes the cached ones.
        const bool overlap = cache_lookup.overlap && graph && !gpu_ops.empty();
        // Direct ids: the marked GPU lookup already opens the cached-expert split; marking its first op
        // would split it off again. The GPU side must come first in any case, since the CPU lookup reads a
        // host map that the GPU lookup's copy writes.
        const bool direct = cache_lookup.direct;
        if (overlap && !direct) llm_moe_cache_detail::mark_share_split_start(gpu_ops.front());
        ggml_tensor * experts = (overlap || direct) ? ggml_add(ctx, gpu_down, cpu_down) : ggml_add(ctx, cpu_down, gpu_down);
        supported &= placement.force_op(gpu_backend, experts, gpu_ops);

        if (down_exps_s && !lctx.cparams.fused_mmad) {
            GGML_ASSERT(!weight_before_ffn);
            auto scale = ggml_reshape_3d(ctx, down_exps_s, 1, n_expert, 1);
            scale = ggml_repeat_4d(ctx, scale, 1, n_expert, n_tokens, 1);
            supported &= placement.force_op(gpu_backend, scale, gpu_ops);
            scale = ggml_get_rows(ctx, scale, selected_experts);
            cb(scale, "lru_scale", il);
            supported &= placement.force_op(gpu_backend, scale, gpu_ops);
            auto w_reshaped = ggml_reshape_2d(ctx, share_weights, n_expert_used, n_tokens);
            auto s_reshaped = ggml_reshape_2d(ctx, scale, n_expert_used, n_tokens);
            w_reshaped = ggml_mul(ctx, w_reshaped, s_reshaped);
            supported &= placement.force_op(gpu_backend, w_reshaped, gpu_ops);
            share_weights = ggml_reshape_3d(ctx, w_reshaped, 1, n_expert_used, n_tokens);
        }

        ggml_tensor * result = nullptr;
        if (lctx.cparams.fused_mmad) {
            result = ggml_mul_multi_add(ctx, experts, share_weights);
            if (down_exps_s) {
                result->src[2] = down_exps_s;
                result->src[3] = selected_experts;
            }
            if (add_input) result = ggml_add(ctx, result, input);
        } else {
            experts = ggml_mul(ctx, experts, share_weights);
            result = ggml_multi_add(ctx, ggml_view_2d(ctx, experts, n_embd, n_tokens, experts->nb[2], 0), n_expert_used);
            if (add_input) result = ggml_add(ctx, result, input);
        }
        supported &= placement.force_op(gpu_backend, result, gpu_ops);
        supported &= placement.supports_all(gpu_backend, cpu_backend);
        if (supported) {
            if (overlap && !direct) {
                // CPU map first = split boundary
                ggml_build_forward_expand(graph, share_cpu_ids);
                ggml_build_forward_expand(graph, share_gpu_ids);
                // The bias-map lookups only feed ggml_add_id of expert biases. Without biases they are dead
                // work, but each one still costs its own split (map copy + stream sync + graph launch).
                const bool has_exp_bias = up_gate_exps_b || up_exps_b || gate_exps_b || down_exps_b;
                if (has_exp_bias) {
                    ggml_build_forward_expand(graph, share_cpu_bias_ids);
                    ggml_build_forward_expand(graph, share_gpu_bias_ids);
                }
            }
            cb(gpu_par, "ffn_moe_gate_par_gpu", il);
            cb(cpu_par, "ffn_moe_gate_par_cpu", il);
            cb(gpu_down, "ffn_moe_down_gpu", il);
            cb(cpu_down, "ffn_moe_down_cpu", il);
            cb(experts, "ffn_moe_down_merged", il);
            cb(result, "ffn_moe_cpu_share_out", il);
            if (overlap && llm_moe_cache_detail::overlap_extra()) {
                // Shared expert inside the overlap window: expand the cached GPU experts first (they open the
                // marked split), then the independent extra work, so both run on the GPU while the CPU
                // computes its experts. The merge still waits for the CPU result; the caller's add is unchanged.
                ggml_build_forward_expand(graph, gpu_down);
                ggml_build_forward_expand(graph, llm_moe_cache_detail::overlap_extra());
                llm_moe_cache_detail::overlap_extra() = nullptr;
            }
            return result;
        }
        if (!cache_ids) cached_up_gate = cached_up = cached_gate = cached_down = nullptr;
    }

    ggml_tensor * par;
    if (can_use_fmoe && up_gate_exps && (!cache_ids || !up_gate_exps_b)) {
        auto hadamard_u = lctx.model.hadamard_rotation(up_exps);
        auto hadamard_g = lctx.model.hadamard_rotation(gate_exps);
        GGML_ASSERT((!hadamard_u && !hadamard_g) || (hadamard_u == hadamard_g) ||
                (hadamard_u && hadamard_g && *hadamard_u == *hadamard_g));
        if (hadamard_u) {
            cur = llm_build_hadamard_rotate(ctx, cur, *hadamard_u, false, true);
        }
        ggml_tensor * weight = cached_up_gate ? cached_up_gate : up_gate_exps;
        ggml_tensor * expert_ids = cache_ids ? cache_ids : selected_experts;
        if (up_gate_exps_b || type_op == LLM_FFN_SWIGLU_OAI || type_op == LLM_FFN_SITU) {
            par = ggml_moe_up_gate_ext(ctx, weight, nullptr, cur, expert_ids, up_gate_exps_b, nullptr,
                    type_op == LLM_FFN_SILU ? GGML_UNARY_OP_SILU :
                    type_op == LLM_FFN_GELU ? GGML_UNARY_OP_GELU :
                    type_op == LLM_FFN_SITU ? GGML_UNARY_OP_SITU_GLU : GGML_UNARY_OP_SWIGLU_OAI);
        } else {
            GGML_ASSERT(type_op != LLM_FFN_SWIGLU_OAI);
            par = ggml_moe_up_gate(ctx, weight, nullptr, cur, expert_ids,
                    type_op == LLM_FFN_SILU ? GGML_UNARY_OP_SILU : GGML_UNARY_OP_GELU);
        }
        *((float *)(par->op_params + 1)) = lctx.model.swiglu_limit(il, false);
        *((float *)(par->op_params + 2)) = lctx.model.hparams.situ_beta;
        *((float *)(par->op_params + 3)) = lctx.model.hparams.situ_linear_beta;
        if (lctx.cparams.force_experts_offload_device) {
            par->op_params[11] = lctx.model.default_layer_device[il]+1;
        }
        nt_attach_exact_cols(par, cached_up_gate != nullptr);
    } else {
    if (up_gate_exps) {
        GGML_ASSERT(!cache_ids || cached_up_gate);
        ggml_tensor * gate_up = build_mm_id(lctx, ctx, up_gate_exps, cur, selected_experts, cached_up_gate, cache_ids,
                adapted_up_gate && up_exps ? up_exps : up_gate_exps, true);
        cb(gate_up, "gate_up", il);
        if (lctx.cparams.force_experts_offload_device) {
            gate_up->op_params[11] = lctx.model.default_layer_device[il] + 1;
        }
        gate_up = add_lora_mm_id(lctx, ctx, gate_up, up_gate_exps, cur, selected_experts);
        if (up_gate_exps_b) {
            gate_up = ggml_add_id(ctx, gate_up, up_gate_exps_b, selected_experts);
        }
        const int64_t n_ff = gate_up->ne[0] / 2;
        ggml_tensor * gate = ggml_view_3d(ctx, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2],
                gate_up->nb[1], gate_up->nb[2], 0);
        ggml_tensor * up = ggml_view_3d(ctx, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2],
                gate_up->nb[1], gate_up->nb[2], n_ff * gate_up->nb[0]);
        if (adapted_up_gate) {
            if (gate_exps) gate = add_lora_mm_id(lctx, ctx, gate, gate_exps, cur, selected_experts);
            if (up_exps)   up   = add_lora_mm_id(lctx, ctx, up,   up_exps,   cur, selected_experts);
            if (!ggml_is_contiguous(gate)) gate = ggml_cont(ctx, gate);
            if (!ggml_is_contiguous(up))   up   = ggml_cont(ctx, up);
        }
        if (type_op == LLM_FFN_SILU || type_op == LLM_FFN_GELU) {
            par = ggml_fused_mul_unary(ctx, gate, up,
                    type_op == LLM_FFN_SILU ? GGML_UNARY_OP_SILU : GGML_UNARY_OP_GELU);
            *((float *)(par->op_params + 1)) = lctx.model.swiglu_limit(il, false);
        } else if (type_op == LLM_FFN_SWIGLU_OAI) {
            par = ggml_swiglu_oai(ctx, gate, up, 1.702f, 7.0f);
        } else if (type_op == LLM_FFN_SITU) {
            const auto & hp = lctx.model.hparams;
            gate = ggml_cont(ctx, gate);
            up = ggml_cont(ctx, up);
            par = build_situ_activation(ctx, gate, up, hp.situ_beta, hp.situ_linear_beta, cb, il,
                    [](ggml_tensor *) {});
        } else {
            GGML_ABORT("fatal error");
        }
    } else {
    GGML_ASSERT(!up_gate_exps_b);

    bool up_gate_done = false;
    if (gate_exps == nullptr) {
        // gateless expert FFN (Nemotron-H and friends): the activation is applied
        // directly to the up projection, e.g. relu^2(up) without a gate weight
        ggml_tensor * up = llm_build_lora_mm_id(lctx, ctx, up_exps, cur, selected_experts, cached_up, cache_ids); // [n_ff, n_expert_used, n_tokens]
        cb(up, "ffn_moe_up", il);

        if (graph) {
            ggml_build_forward_expand(graph, up);
        }

        if (up_exps_b) {
            up = ggml_add_id(ctx, up, up_exps_b, selected_experts);
            cb(up, "ffn_moe_up_biased", il);
        }

        switch (type_op) {
            case LLM_FFN_RELU:
                par = ggml_relu(ctx, up);
                cb(par, "ffn_moe_relu", il);
                break;
            case LLM_FFN_RELU_SQR:
                up = llm_build_relu_sqr_input(ctx, lctx.model.hparams, up);
                cb(up, "relu_inp_2", il);
                par = ggml_fused_mul_unary_inplace(ctx, up, up, GGML_UNARY_OP_RELU);
                cb(par, "ffn_moe_relu_sqr", il);
                break;
            case LLM_FFN_SILU:
                par = ggml_silu(ctx, up);
                cb(par, "ffn_moe_silu", il);
                break;
            case LLM_FFN_GELU:
                par = ggml_gelu(ctx, up);
                cb(par, "ffn_moe_gelu", il);
                break;
            default:
                GGML_ABORT("gateless moe: unsupported activation");
        }
        up_gate_done = true;
    } else if (can_use_fmoe && lctx.cparams.fused_moe_up_gate && up_exps->type == gate_exps->type &&
            (!cache_ids || (!up_exps_b && !gate_exps_b))) {
        ggml_tensor * up_weight = cached_up ? cached_up : up_exps;
        ggml_tensor * gate_weight = cached_gate ? cached_gate : gate_exps;
        ggml_tensor * expert_ids = cache_ids ? cache_ids : selected_experts;
        auto hadamard_u = lctx.model.hadamard_rotation(up_weight);
        auto hadamard_g = lctx.model.hadamard_rotation(gate_weight);
        if ((!hadamard_u && !hadamard_g) || (hadamard_u == hadamard_g) || (hadamard_u && hadamard_g && *hadamard_u == *hadamard_g)) {
            if (hadamard_u) {
                cur = llm_build_hadamard_rotate(ctx, cur, *hadamard_u, false, true);
            }
            if (up_exps_b || gate_exps_b || type_op == LLM_FFN_SWIGLU_OAI || type_op == LLM_FFN_SITU) {
                par = ggml_moe_up_gate_ext(ctx, up_weight, gate_weight, cur, expert_ids, up_exps_b, gate_exps_b,
                        type_op == LLM_FFN_SILU ? GGML_UNARY_OP_SILU :
                        type_op == LLM_FFN_GELU ? GGML_UNARY_OP_GELU :
                        type_op == LLM_FFN_SITU ? GGML_UNARY_OP_SITU_GLU : GGML_UNARY_OP_SWIGLU_OAI);
            } else {
                GGML_ASSERT(type_op != LLM_FFN_SWIGLU_OAI);
                par = ggml_moe_up_gate(ctx, up_weight, gate_weight, cur, expert_ids,
                        type_op == LLM_FFN_SILU ? GGML_UNARY_OP_SILU : GGML_UNARY_OP_GELU);
            }
            *(float *)(par->op_params + 1) = lctx.model.swiglu_limit(il, false);
            *(float *)(par->op_params + 2) = lctx.model.hparams.situ_beta;
            *(float *)(par->op_params + 3) = lctx.model.hparams.situ_linear_beta;
            if (lctx.cparams.force_experts_offload_device) {
                par->op_params[11] = lctx.model.default_layer_device[il]+1;
            }
            nt_attach_exact_cols(par, cached_up != nullptr);
            up_gate_done = true;
        }
    }
    if (!up_gate_done) {
        // the gateless case above sets up_gate_done; reaching here without a gate would call
        // build_mm_id with a null weight and crash inside ggml_mul_mat_id
        GGML_ASSERT(gate_exps != nullptr);
        ggml_tensor * up = build_mm_id(lctx, ctx, up_exps, cur, selected_experts, cached_up, cache_ids, up_exps, true); // [n_ff, n_expert_used, n_tokens]
        cb(up, "ffn_up", il);
        if (lctx.cparams.force_experts_offload_device) {
            up->op_params[11] = lctx.model.default_layer_device[il] + 1;
        }
        up = add_lora_mm_id(lctx, ctx, up, up_exps, cur, selected_experts);
        cb(up, "ffn_moe_up", il);

        ggml_tensor * gate = build_mm_id(lctx, ctx, gate_exps, cur, selected_experts, cached_gate, cache_ids, gate_exps, true); // [n_ff, n_expert_used, n_tokens]
        cb(gate, "ffn_gate", il);
        if (lctx.cparams.force_experts_offload_device) {
            gate->op_params[11] = lctx.model.default_layer_device[il] + 1;
        }
        gate = add_lora_mm_id(lctx, ctx, gate, gate_exps, cur, selected_experts);
        cb(gate, "ffn_moe_gate", il);

        if (graph) {
            // So we can potentially fuse the up and gate mul_mat_id
            ggml_build_forward_expand(graph, up);
            ggml_build_forward_expand(graph, gate);
        }

        if (up_exps_b) {
            up = ggml_add_id(ctx, up, up_exps_b, selected_experts);
            cb(up, "ffn_moe_up_biased", il);
        }

        if (gate_exps_b) {
            gate = ggml_add_id(ctx, gate, gate_exps_b, selected_experts);
            cb(gate, "ffn_moe_gate_biased", il);
        }

        if (type_op == LLM_FFN_SILU || type_op == LLM_FFN_GELU) {
            par = ggml_fused_mul_unary(ctx, gate, up, type_op == LLM_FFN_SILU ? GGML_UNARY_OP_SILU : GGML_UNARY_OP_GELU);
            *((float *)(par->op_params + 1)) = lctx.model.swiglu_limit(il, false);
        } else if (type_op == LLM_FFN_SWIGLU_OAI) {
            constexpr float alpha = 1.702f;
            constexpr float limit = 7.0f;
            par = ggml_swiglu_oai(ctx, gate, up, alpha, limit);
        } else if (type_op == LLM_FFN_SITU) {
            const auto & hp = lctx.model.hparams;
            par = build_situ_activation(ctx, gate, up, hp.situ_beta, hp.situ_linear_beta, cb, il,
                    [](ggml_tensor *) {});
        }
        else {
            GGML_ABORT("fatal error");
        }

    }
    }
    }
    cb(par, "ffn_moe_gate_par", il);

    // expert weighting and sum are linear in the down result
    ggml_tensor * lora_delta = nullptr;
    ggml_tensor * experts = build_mm_id(lctx, ctx, down_exps, par, selected_experts, cached_down, cache_ids, down_exps, true); // [n_embd, n_expert_used, n_tokens]
    cb(experts, "ffn_moe_down", il);
    if (lctx.cparams.force_experts_offload_device) {
        experts->op_params[11] = lctx.model.default_layer_device[il] + 1;
    }
    if (graph) {
        ggml_build_forward_expand(graph, experts);
    }
    experts = add_lora_mm_id(lctx, ctx, experts, down_exps, par, selected_experts, &lora_delta);
    if (lora_delta) {
        cb(lora_delta, "ffn_moe_lora", il);
    }

    if (down_exps_b) {
        experts = ggml_add_id(ctx, experts, down_exps_b, selected_experts);
        cb(experts, "ffn_moe_down_biased", il);
    }

    if (down_exps_s && !lctx.cparams.fused_mmad) {
        GGML_ASSERT(!weight_before_ffn);
        auto s = ggml_reshape_3d(ctx, down_exps_s, 1, n_expert, 1);
        s = ggml_repeat_4d(ctx, s, 1, n_expert, n_tokens, 1);
        s = ggml_get_rows(ctx, s, selected_experts);
        auto w_reshaped = ggml_reshape_2d(ctx, weights, n_expert_used, n_tokens);
        auto s_reshaped = ggml_reshape_2d(ctx, s, n_expert_used, n_tokens);
        w_reshaped = ggml_mul(ctx, w_reshaped, s_reshaped);
        weights = ggml_reshape_3d(ctx, w_reshaped, 1, n_expert_used, n_tokens);
    }

    if (!weight_before_ffn) {
        if (lctx.cparams.fused_mmad) {
            auto weighted_sum = [&](ggml_tensor * t) {
                t = ggml_mul_multi_add(ctx, t, weights);
                if (down_exps_s) {
                    t->src[2] = down_exps_s;
                    t->src[3] = selected_experts;
                }
                return t;
            };
            experts = weighted_sum(experts);
            cb(experts, "ffn_moe_weighted", il);
            if (lora_delta) {
                lora_delta = weighted_sum(lora_delta);
                cb(lora_delta, "ffn_moe_lora_weighted", il);
                experts = ggml_add(ctx, experts, lora_delta);
                cb(experts, "ffn_moe_with_lora", il);
            }
            if (add_input) {
                experts = ggml_add(ctx, experts, input);
                cb(experts, "ffn_out_with_inp", il);
            }
            return experts;
        }
        experts = ggml_mul(ctx, experts, weights);
        cb(experts, "ffn_moe_weighted", il);
        if (lora_delta) {
            lora_delta = ggml_mul(ctx, lora_delta, weights);
            cb(lora_delta, "ffn_moe_lora_weighted", il);
        }
    }

    ggml_tensor * result;
    if (n_expert_used == 1) {
        result = ggml_cont(ctx, ggml_view_2d(ctx, experts, n_embd, n_tokens, experts->nb[2], 0));
    }
    if (n_expert_used == 2) {
        result = ggml_add(ctx, ggml_view_2d(ctx, experts, n_embd, n_tokens, experts->nb[2], 0),
                             ggml_view_2d(ctx, experts, n_embd, n_tokens, experts->nb[2], experts->nb[1]));
    }
    result = ggml_multi_add(ctx, ggml_view_2d(ctx, experts, n_embd, n_tokens, experts->nb[2], 0), n_expert_used);
    if (lora_delta) {
        lora_delta = ggml_multi_add(ctx, ggml_view_2d(ctx, lora_delta, n_embd, n_tokens, lora_delta->nb[2], 0), n_expert_used);
        cb(lora_delta, "ffn_moe_lora_sum", il);
        result = ggml_add(ctx, result, lora_delta);
        cb(result, "ffn_moe_with_lora", il);
    }
    if (add_input) {
        cb(result, "ffn_out", il);
        result = ggml_add(ctx, result, input);
    }
    return result;

}

ggml_tensor * llm_build_context::llm_build_std_moe_ffn(ggml_context * ctx, llama_context & lctx,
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
         const llm_build_cb & cb, int il, ggml_cgraph * graph, bool add_input,
         ggml_tensor * up_gate_exps, ggml_tensor * up_gate_exps_b,
         ggml_tensor * shexp_gate,
         ggml_tensor * add_extra) {

    auto split_up_exps    = up_exps ? (ggml_split_tensor_t *)up_exps->extra : nullptr;
    auto split_gate_exps  = gate_exps ? (ggml_split_tensor_t *)gate_exps->extra : nullptr;
    auto split_down_exps  = (ggml_split_tensor_t *)down_exps->extra;
    auto split_up_shexp   = up_shexp   ? (ggml_split_tensor_t *)up_shexp->extra   : nullptr;
    auto split_gate_shexp = gate_shexp ? (ggml_split_tensor_t *)gate_shexp->extra : nullptr;
    auto split_down_shexp = down_shexp ? (ggml_split_tensor_t *)down_shexp->extra : nullptr;
    auto split_up_b_shexp   = up_b_shexp   ? (ggml_split_tensor_t *)up_b_shexp   : nullptr;
    auto split_gate_b_shexp = gate_b_shexp ? (ggml_split_tensor_t *)gate_b_shexp : nullptr;
    auto split_down_b_shexp = down_b_shexp ? (ggml_split_tensor_t *)down_b_shexp : nullptr;
    auto split_up_gate_exps = up_gate_exps ? (ggml_split_tensor_t *)up_gate_exps->extra : nullptr;
    if (!split_up_exps && !split_gate_exps && !split_up_gate_exps && !split_down_exps) {
        auto cur = input;
        if (ffn_norm) {
            auto the_ffn_norm = ffn_norm->extra ? ((ggml_split_tensor_t *)ffn_norm->extra)->splits[lctx.model.main_gpu] : ffn_norm;
            GGML_ASSERT(the_ffn_norm);
            cur = llm_build_norm(ctx, cur, lctx.model.hparams, the_ffn_norm, nullptr, LLM_NORM_RMS, cb, il);
            cb(cur, "ffn_inp_normed", il);
        }
        if (cur->type != GGML_TYPE_F32) {
            cur = ggml_cast(ctx, cur, GGML_TYPE_F32);
        }
        auto the_gate_inp = gate_inp->extra ? ((ggml_split_tensor_t *)gate_inp->extra)->splits[lctx.model.main_gpu] : gate_inp;
        auto the_gate_inp_b = gate_inp_b ? gate_inp_b->extra ? ((ggml_split_tensor_t *)gate_inp_b->extra)->splits[lctx.model.main_gpu] : gate_inp_b : nullptr;
        auto the_exp_probs_b = exp_probs_b ? exp_probs_b->extra ? ((ggml_split_tensor_t *)exp_probs_b->extra)->splits[lctx.model.main_gpu] : exp_probs_b : nullptr;
        //int n_before = graph->n_nodes;
        auto routed_out = llm_build_moe_ffn(ctx, lctx, cur,
                    the_gate_inp, the_gate_inp_b,
                    up_exps,   up_exps_b,
                    gate_exps, gate_exps_b,
                    down_exps, down_exps_b,
                    the_exp_probs_b,
                    n_expert, n_expert_used,
                    type_op, norm_w, scale_w, w_scale,
                    gating_op, cb, il, graph, false, up_gate_exps, up_gate_exps_b);
        cb(routed_out, "routed_out", il);
        if (add_input) {
            routed_out = ggml_add(ctx, routed_out, input);
            cb(routed_out, "routed_out_with_inp", il);
        }
        ggml_build_forward_expand(graph, routed_out);

        bool handled_add_extra = false;
        if (up_shexp && gate_shexp && down_shexp) {
            if (split_up_shexp) {
                std::vector<ggml_tensor *> results(split_up_shexp->n_device, nullptr);
                GGML_ASSERT(!split_up_b_shexp   || split_up_b_shexp->n_device   == split_up_shexp->n_device);
                GGML_ASSERT(!split_gate_b_shexp || split_gate_b_shexp->n_device == split_up_shexp->n_device);
                GGML_ASSERT(!split_down_b_shexp || split_down_b_shexp->n_device == split_up_shexp->n_device);
                bool down_bias_added = false;
                int id_add_routed = -1;
                if (split_up_shexp->splits[lctx.model.main_gpu]) {
                    id_add_routed = lctx.model.main_gpu;
                } else {
                    for (int id = 0; id < split_up_shexp->n_device; ++id) {
                        if (split_up_shexp->splits[id]) {
                            id_add_routed = id;
                            break;
                        }
                    }
                }
                GGML_ASSERT(id_add_routed >= 0);
                for (int id = 0; id < split_up_shexp->n_device; ++id) {
                    int il_cb = 1000*id + il;
                    GGML_ASSERT((split_up_shexp->splits[id] && split_gate_shexp->splits[id] && split_down_shexp->splits[id]) ||
                                (!split_up_shexp->splits[id] && !split_gate_shexp->splits[id] && !split_down_shexp->splits[id]));
                    if (!split_up_shexp->splits[id]) continue;
                    auto the_ffn_norm = ffn_norm ? ffn_norm->extra ? ((ggml_split_tensor_t *)ffn_norm->extra)->splits[id] : ffn_norm : nullptr;
                    auto this_input = input;
                    if (the_ffn_norm) {
                        this_input = llm_build_norm(ctx, input, lctx.model.hparams, the_ffn_norm, nullptr, LLM_NORM_RMS, cb, il);
                    }
                    auto shared_out = llm_build_ffn(ctx, lctx, nullptr, this_input,
                            split_up_shexp->splits[id],   split_up_b_shexp   ? split_up_b_shexp->splits[id]   : nullptr, nullptr,
                            split_gate_shexp->splits[id], split_gate_b_shexp ? split_gate_b_shexp->splits[id] : nullptr, nullptr,
                            split_down_shexp->splits[id], !down_bias_added && split_down_b_shexp ? split_down_b_shexp->splits[id] : nullptr, nullptr,
                            nullptr, type_op_shexp, LLM_FFN_PAR, cb, il, graph, false, false, nullptr);
                    cb(shared_out, "ffn_shexp_out", il_cb);
                    if (shexp_gate) {
                        auto split_shexp_gate = (ggml_split_tensor_t *)shexp_gate->extra;
                        GGML_ASSERT(split_shexp_gate && split_shexp_gate->splits[id]);
                        auto gate = llm_build_lora_mm(lctx, ctx, split_shexp_gate->splits[id], this_input);
                        cb(gate, "shexp_gate", il);
                        if (gate->ne[1] == 1) {
                            shared_out = ggml_fused_mul_unary(ctx, gate, shared_out, GGML_UNARY_OP_SIGMOID);
                        } else {
                            gate = ggml_sigmoid(ctx, gate);
                            shared_out = ggml_mul(ctx, shared_out, gate);
                        }
                        cb(shared_out, "ffn_shexp_gated", il_cb);
                    }
                    if (id == id_add_routed) {
                        shared_out = ggml_add(ctx, shared_out, routed_out);
                        cb(shared_out, "ffn_shared_routed_added", il);
                    }
                    if (add_extra && add_extra->op == GGML_OP_REDUCE && add_extra->op_params[3] == 1) {
                        GGML_ASSERT(add_extra->src[id]); // TODO: fix this! It can be null if the splits of the attention and ffn tensors are different
                        shared_out = ggml_add(ctx, shared_out, add_extra->src[id]);
                        cb(shared_out, "ffn_shared_with_extra", il_cb);
                        handled_add_extra = true;
                    }
                    if (shared_out->ne[1] > 32 && lctx.cparams.reduce_type != GGML_TYPE_F32) {
                        shared_out = ggml_cast(ctx, shared_out, lctx.cparams.reduce_type);
                    }
                    ggml_build_forward_expand(graph, shared_out);
                    down_bias_added = true;
                    results[id] = shared_out;
                }
                GGML_ASSERT(!results.empty());
                cur = ggml_reduce(ctx, results.data(), split_up_shexp->n_device, GGML_OP_ADD);
                cb(cur, "ffn_out", il);
            } else {
                auto shared_out = llm_build_ffn(ctx, lctx, nullptr, cur,
                        up_shexp,   up_b_shexp,   nullptr,
                        gate_shexp, gate_b_shexp, nullptr,
                        down_shexp, down_b_shexp, nullptr,
                        nullptr, type_op_shexp, LLM_FFN_PAR, cb, il, graph);
                cb(shared_out, "ffn_shexp_out", il);
                if (shexp_gate) {
                    auto shared_gate = llm_build_lora_mm(lctx, ctx, shexp_gate, cur);
                    cb(shared_gate, "shared_expert_gate", il);
                    if (shared_gate->ne[1] == 1) {
                        shared_out = ggml_fused_mul_unary(ctx, shared_gate, shared_out, GGML_UNARY_OP_SIGMOID);
                    } else {
                        shared_gate = ggml_sigmoid(ctx, shared_gate);
                        cb(shared_gate, "shared_expert_gate_sigmoid", il);
                        shared_out = ggml_mul(ctx, shared_out, shared_gate);
                    }
                    cb(shared_out, "ffn_shexp_gated", il);
                }
                cur = ggml_add(ctx, routed_out, shared_out);
                cb(cur, "ffn_out", il);
            }
        } else {
            cur = routed_out;
        }
        if (add_extra && !handled_add_extra) {
            if (add_extra->op == GGML_OP_REDUCE && add_extra->op_params[3] == 1) {
                add_extra->op_params[3] = 0;
            }
            cur = ggml_add(ctx, cur, add_extra);
            cb(cur, "ffn_with_extra", il);
        }
        if (cur != routed_out) {
            ggml_build_forward_expand(graph, cur);
        }
        return cur;
    }
    GGML_ASSERT(((split_up_exps && split_gate_exps) || split_up_gate_exps) && split_down_exps);
    int n_device = split_down_exps->n_device;
    if (split_up_gate_exps) {
        GGML_ASSERT(split_up_gate_exps->n_device == n_device);
    } else {
        GGML_ASSERT(split_up_exps->n_device == n_device && split_gate_exps->n_device == n_device);
    }
    std::vector<ggml_tensor *> results(n_device, nullptr);
    GGML_ASSERT((!split_up_shexp && !split_gate_shexp && !split_down_shexp) ||
                ( split_up_shexp &&  split_gate_shexp &&  split_down_shexp));
    auto split_gate_inp = (ggml_split_tensor_t *)gate_inp->extra;
    GGML_ASSERT(split_gate_inp && split_gate_inp->n_device == n_device);
    auto split_exp_probs_b = exp_probs_b ? (ggml_split_tensor_t *)exp_probs_b->extra : nullptr;
    GGML_ASSERT(!split_exp_probs_b || split_exp_probs_b->n_device == n_device);

    auto split_gate_inp_b  = gate_inp_b  ? (ggml_split_tensor_t *)gate_inp_b->extra  : nullptr;
    auto split_exps_down_b = down_exps_b ? (ggml_split_tensor_t *)down_exps_b->extra : nullptr;
    auto split_exps_gate_b = gate_exps_b ? (ggml_split_tensor_t *)gate_exps_b->extra : nullptr;
    auto split_exps_up_b   = up_exps_b   ? (ggml_split_tensor_t *)up_exps_b->extra   : nullptr;
    auto split_exps_up_gate_b = up_gate_exps_b ? (ggml_split_tensor_t *)up_gate_exps_b->extra : nullptr;
    int last_id = -1;
    bool down_bias_added = false;
    for (int id = 0; id < n_device; ++id) {
        bool has_up_gate = split_up_gate_exps ? split_up_gate_exps->splits[id] != nullptr : split_up_exps->splits[id] != nullptr && split_gate_exps->splits[id]!= nullptr ;
        GGML_ASSERT((has_up_gate && split_down_exps->splits[id]) ||
                    (!has_up_gate && !split_down_exps->splits[id]));
        if (!has_up_gate) continue;
        int il_cb = 1000*(id + 1) + il;
        auto cur = get_input_tensor_sm_graph(ctx, input, id);
        cur = do_split_norm(ctx, cur, ffn_norm, lctx.model.hparams, cb, id, il_cb, false);
        if (cur->op != GGML_OP_REDUCE) {
            cur->op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t) - 1] = 0xff;
        }
        GGML_ASSERT(!split_gate_inp_b  || split_gate_inp_b->splits[id]);
        GGML_ASSERT(!split_exps_down_b || split_exps_down_b->splits[id]);
        GGML_ASSERT(!split_exps_gate_b || split_exps_gate_b->splits[id]);
        GGML_ASSERT(!split_exps_up_b   || split_exps_up_b->splits[id]);
        auto routed_out = llm_build_moe_ffn(ctx, lctx, cur,
                    split_gate_inp->splits[id],  split_gate_inp_b ? split_gate_inp_b->splits[id] : nullptr,
                    split_up_exps ? split_up_exps->splits[id] : nullptr, split_exps_up_b  ? split_exps_up_b->splits[id]  : nullptr,
                    split_gate_exps ? split_gate_exps->splits[id] : nullptr, split_exps_gate_b ? split_exps_gate_b->splits[id] : nullptr,
                    split_down_exps->splits[id], !down_bias_added && split_exps_down_b ? split_exps_down_b->splits[id] : nullptr,
                    split_exp_probs_b ? split_exp_probs_b->splits[id] : nullptr,
                    n_expert, n_expert_used,
                    type_op, norm_w, scale_w, w_scale,
                    gating_op, cb, il, graph, false,
                    split_up_gate_exps ? split_up_gate_exps->splits[id] : nullptr,
                    split_exps_up_gate_b ? split_exps_up_gate_b->splits[id] : nullptr);
        cb(routed_out, "routed_out", il_cb);

        if (split_up_shexp) {
            GGML_ASSERT(!split_up_b_shexp   || split_up_b_shexp->n_device   == n_device);
            GGML_ASSERT(!split_gate_b_shexp || split_gate_b_shexp->n_device == n_device);
            GGML_ASSERT(!split_down_b_shexp || split_down_b_shexp->n_device == n_device);
            auto shared_out = llm_build_ffn(ctx, lctx, nullptr, cur,
                    split_up_shexp->splits[id],   split_up_b_shexp   ? split_up_b_shexp->splits[id]   : nullptr, nullptr,
                    split_gate_shexp->splits[id], split_gate_b_shexp ? split_gate_b_shexp->splits[id] : nullptr, nullptr,
                    split_down_shexp->splits[id], !down_bias_added && split_down_b_shexp ? split_down_b_shexp->splits[id] : nullptr, nullptr,
                    nullptr, type_op_shexp, LLM_FFN_PAR, cb, il);
            cb(shared_out, "ffn_shexp_out", il_cb);
            if (shexp_gate) {
                auto split_shexp_gate = (ggml_split_tensor_t *)shexp_gate->extra;
                GGML_ASSERT(split_shexp_gate && split_shexp_gate->splits[id]);
                auto gate = llm_build_lora_mm(lctx, ctx, split_shexp_gate->splits[id], cur);
                cb(gate, "shared_gate", il);
                if (gate->ne[1] == 1) {
                    shared_out = ggml_fused_mul_unary(ctx, gate, shared_out, GGML_UNARY_OP_SIGMOID);
                } else {
                    gate = ggml_sigmoid(ctx, gate);
                    shared_out = ggml_mul(ctx, shared_out, gate);
                }
                cb(shared_out, "ffn_shexp_gated", il_cb);
            }

            cur = ggml_add(ctx, routed_out, shared_out);
            cb(cur, "ffn_out", il_cb);
        } else {
            cur = routed_out;
        }
        if (add_extra && add_extra->op == GGML_OP_REDUCE && add_extra->op_params[3] == 1 && add_extra->src[id]) {
            cur = ggml_add(ctx, cur, add_extra->src[id]);
            cb(cur, "ffn_with_extra", il_cb);
        }
        if (cur->ne[1] > 32 && lctx.cparams.reduce_type != GGML_TYPE_F32) {
            cur = ggml_cast(ctx, cur, lctx.cparams.reduce_type);
            cb(cur, "ffn_out_f16", il_cb);
        }
        ggml_build_forward_expand(graph, cur);
        results[id] = cur;
        last_id = id;
        down_bias_added = true;
    }
    GGML_ASSERT(last_id >= 0);
    if (add_input) {
        results[last_id] = ggml_add(ctx, results[last_id], input);
        cb(results[last_id], "ffn_inp_added", il);
    }
    if (add_extra && !(add_extra->op == GGML_OP_REDUCE && add_extra->op_params[3] == 1)) {
        results[last_id] = ggml_add(ctx, results[last_id], add_extra);
        cb(results[last_id], "ffn_with_inp", il);
    }
    if (add_extra && add_extra->op == GGML_OP_REDUCE && add_extra->op_params[3] == 1) {
        for (int id = 0; id < n_device; ++id) {
            if (!results[id]) results[id] = add_extra->src[id];
        }
    }

    auto cur = ggml_reduce(ctx, results.data(), n_device, GGML_OP_ADD);
    cb(cur, "moe_ffn_combined", il);
    ggml_build_forward_expand(graph, cur);

    return cur;
}

static ggml_tensor * llm_build_kqv(
        struct ggml_context * ctx,
       struct llama_context & lctx,
       const llama_kv_cache & kv,
         struct ggml_cgraph * graph,
         struct ggml_tensor * wo,
         struct ggml_tensor * wo_b,
         struct ggml_tensor * q_cur,
         struct ggml_tensor * kq_mask,
                    int32_t   n_tokens,
                    int32_t   n_kv,
                    float     kq_scale,
         const llm_build_cb & cb,
                    int       il,
                ggml_tensor * sinks = nullptr, int n_swa = 0, int kv_il = -1,
                ggml_tensor ** k_cache_view = nullptr, ggml_tensor ** v_cache_view = nullptr,
                    int32_t kv_view_offset = 0, ggml_tensor * kv_idx = nullptr) {
    const llama_model   & model   = lctx.model;
    const llama_hparams & hparams = lctx.model.hparams;
    const llama_cparams & cparams = lctx.cparams;

    const int     kv_layer      = kv_il >= 0 ? kv_il : il;
    const int64_t n_ctx         = kv.size;
    const int32_t n_cache_rows  = kv.rows(kv_layer);
    const int64_t n_head        = hparams.n_head(il);
    const int64_t n_head_kv     = hparams.n_head_kv(il);
    const int64_t n_embd_head_k = hparams.n_embd_head_k(il);
    //const int64_t n_embd_k_gqa  = hparams.n_embd_k_gqa(il);
    const int64_t n_embd_head_v = hparams.n_embd_head_v(il);
    const int64_t n_embd_v_gqa  = hparams.n_embd_v_gqa(il);

    struct ggml_tensor * q = ggml_permute(ctx, q_cur, 0, 2, 1, 3);
    cb(q, "q", il);

    auto k_cache = kv_il >= 0 ? kv.k_l[kv_layer]
                 : lctx.model.hparams.has_kv(il) ? kv.k_l[il]
                 : lctx.model.hparams.swa_layers[il] ? kv.k_l[hparams.n_layer_kv_from_start-2] : kv.k_l[hparams.n_layer_kv_from_start-1];
    auto v_cache = kv_il >= 0 ? kv.v_l[kv_layer]
                 : lctx.model.hparams.has_kv(il) ? kv.v_l[il]
                 : lctx.model.hparams.swa_layers[il] ? kv.v_l[hparams.n_layer_kv_from_start-2] : kv.v_l[hparams.n_layer_kv_from_start-1];

    GGML_ASSERT(k_cache != nullptr && "k_cache is null in llm_build_kqv");
    GGML_ASSERT(v_cache != nullptr && "v_cache is null in llm_build_kqv");

    struct ggml_tensor * k = k_cache_view ? *k_cache_view : nullptr;
    if (!k) {
        k = ggml_view_3d(ctx, k_cache,
                    n_embd_head_k, n_kv, n_head_kv,
                    ggml_row_size(k_cache->type, n_embd_head_k)*n_head_kv, //n_embd_k_gqa),
                    ggml_row_size(k_cache->type, n_embd_head_k),
                    (size_t) kv_view_offset*ggml_row_size(k_cache->type, n_embd_head_k)*n_head_kv);
        if (k_cache_view) {
            *k_cache_view = k;
        }
        cb(k, "k", il);
    }

#ifdef GGML_USE_VULKAN
    constexpr bool use_f32_precision = true;
#else
    constexpr bool use_f32_precision = false;
#endif

    bool should_use_f32_precision = use_f32_precision
                                  || model.arch == LLM_ARCH_PHI2
                                  || model.arch == LLM_ARCH_PHI3
                                  || model.arch == LLM_ARCH_GPTNEOX
                                  || model.arch == LLM_ARCH_QWEN2
                                  || model.arch == LLM_ARCH_COHERE2
                                  || model.arch == LLM_ARCH_COHERE2_MOE
                                  || model.arch == LLM_ARCH_COMMAND_R
                                  || model.arch == LLM_ARCH_GLM4
                                  || model.arch == LLM_ARCH_GLM4_MOE
                                  || model.arch == LLM_ARCH_LAGUNA
                                  || model.arch == LLM_ARCH_MIMO2
                                  || model.arch == LLM_ARCH_K2_HORIZON;
                               // || (model.arch == LLM_ARCH_DEEPSEEK2 && q->ne[1] <= 8);

    struct ggml_tensor * cur;

    if (cparams.flash_attn) {
        GGML_UNUSED(model);
        GGML_UNUSED(n_ctx);

        // split cached v into n_head heads (not transposed)
        struct ggml_tensor * v = v_cache_view ? *v_cache_view : nullptr;
        if (!v) {
            v = ggml_view_3d(ctx, v_cache,
                        n_embd_head_v, n_kv, n_head_kv,
                        ggml_row_size(v_cache->type, n_embd_v_gqa),
                        ggml_row_size(v_cache->type, n_embd_head_v),
                        (size_t) kv_view_offset*ggml_row_size(v_cache->type, n_embd_v_gqa));
            if (v_cache_view) {
                *v_cache_view = v;
            }
            cb(v, "v", il);
        }

        cur = ggml_flash_attn_ext(ctx, q, k, v, kq_mask, kq_scale, hparams.f_max_alibi_bias,
                hparams.attn_soft_cap ? hparams.f_attn_logit_softcapping : 0.0f);
        cb(cur, "fa", il);
        ggml_flash_attn_ext_add_sinks(cur, sinks);
        if (n_swa > 0 && !kv.cells_disordered && cparams.n_seq_max == 1) {
            ((int32_t *)cur->op_params)[4] = n_swa;
        }
        if (kv_idx) {
            cur->src[5] = kv_idx;
        }

        // Some models produced NaNs/gibberish when FA is computed with f16 precision on CUDA
        // For DeepSeek-2, it is perfectly fine with fp16 for PP, but I get gibberish when uding fp16 for TG.
        // Not sure if it is really a matter of insufficient precision, or I have made a mistake in the fattn-vec-f16 kernel.
        if (should_use_f32_precision) {
            ggml_flash_attn_ext_set_prec(cur, GGML_PREC_F32);
        }
        //ggml_flash_attn_ext_set_prec(cur, GGML_PREC_F32);

        if (cparams.v_cache_hadamard) {
            if (int block_size = lctx.model.hadamard_size_v(il); block_size > 0) {
                cur = ggml_hadamard(ctx, cur, block_size);
                cb(cur, "fa_h", il);
            }
        }
        cur = ggml_reshape_2d(ctx, cur, n_embd_head_v*n_head, n_tokens);
    } else {

            // split cached v into n_head heads
        struct ggml_tensor * v = v_cache_view ? *v_cache_view : nullptr;
        if (!v) {
            if (kv.v_trans) {
                v = ggml_view_3d(ctx, v_cache,
                        n_kv, n_embd_head_v, n_head_kv,
                        ggml_element_size(v_cache)*n_cache_rows,
                        ggml_element_size(v_cache)*n_cache_rows*n_embd_head_v,
                        (size_t) kv_view_offset*ggml_element_size(v_cache));
            } else {
                v = ggml_view_3d(ctx, v_cache,
                        n_embd_head_v, n_kv, n_head_kv,
                        ggml_row_size(v_cache->type, n_embd_v_gqa),
                        ggml_row_size(v_cache->type, n_embd_head_v),
                        (size_t) kv_view_offset*ggml_row_size(v_cache->type, n_embd_v_gqa));
                v = ggml_cont(ctx, ggml_transpose(ctx, v));
            }
            if (v_cache_view) {
                *v_cache_view = v;
            }
            cb(v, "v", il);
        }

        auto kq_size = k->ne[1]*q->ne[1]*q->ne[2]*sizeof(float)/(1024*1024);
        if (cparams.attn_max_batch == 0 || cparams.attn_max_batch >= kq_size || k->ne[2] != q->ne[2] || v->ne[2] != q->ne[2] || sinks) {
            struct ggml_tensor * kq = ggml_mul_mat(ctx, k, q);
            cb(kq, "kq", il);

            //ggml_mul_mat_set_prec(kq, GGML_PREC_F32);

            if (should_use_f32_precision) {
                // for this arch, we need to perform the KQ multiplication with F32 precision, otherwise we get NaNs
                // ref: https://github.com/ggerganov/llama.cpp/pull/4490#issuecomment-1859055847
                ggml_mul_mat_set_prec(kq, GGML_PREC_F32);
            }

            if (model.arch == LLM_ARCH_GROK) {
                // need to do the following:
                // multiply by attn_output_multiplier
                // and then :
                // kq = 30 * tanh(kq / 30)
                // before the softmax below

                //try from phi2
                //ggml_mul_mat_set_prec(kq, GGML_PREC_F32);

                //kq = ggml_tanh(ctx, ggml_scale(ctx, kq, 0.08838834764831845f/30.0f));
                //kq = ggml_scale(ctx, kq, 30);

                kq = ggml_softcap(ctx, kq, hparams.f_attn_out_scale / hparams.f_attn_logit_softcapping, hparams.f_attn_logit_softcapping);
            }

            if (hparams.attn_soft_cap) {
                //kq = ggml_softcap(ctx, kq, 1.0f / hparams.f_attn_logit_softcapping, hparams.f_attn_logit_softcapping);
                kq = ggml_softcap_max(ctx, kq, kq_mask, kq_scale, hparams.f_max_alibi_bias,
                        1.0f / hparams.f_attn_logit_softcapping, hparams.f_attn_logit_softcapping);
            } else {
                kq = ggml_soft_max_ext(ctx, kq, kq_mask, kq_scale, hparams.f_max_alibi_bias);
                ggml_soft_max_add_sinks(kq, sinks);
            }
            cb(kq, "kq_soft_max_ext", il);

            GGML_ASSERT(kv.size == n_ctx);

            struct ggml_tensor * kqv = ggml_mul_mat(ctx, v, kq);
            cb(kqv, "kqv", il);

            struct ggml_tensor * kqv_merged = ggml_permute(ctx, kqv, 0, 2, 1, 3);
            cb(kqv_merged, "kqv_merged", il);

            cur = ggml_cont_2d(ctx, kqv_merged, n_embd_head_v*n_head, n_tokens);
            cb(cur, "kqv_merged_cont", il);
        }
        else {
            // For now we will not support this option if k->ne[2] != q->ne[2] || v->ne[2] != q->ne[2];
            GGML_ASSERT(k->ne[2] == v->ne[2] && k->ne[2] == q->ne[2]);
            int n_step = (kq_size + cparams.attn_max_batch - 1)/cparams.attn_max_batch;
            n_step = std::min(n_step, int(k->ne[2]));
            int n_per_step = (q->ne[2] + n_step - 1)/n_step;
            auto r2k = q->ne[2] / k->ne[2];
            auto r2v = q->ne[2] / v->ne[2];
            n_step = q->ne[2];
            n_per_step = 1;
            ggml_tensor * kqv = nullptr;
            for (int i12 = 0; i12 < q->ne[2]; i12 += n_per_step) {
                int this_ne12 = i12 + n_per_step <= q->ne[2] ? n_per_step : q->ne[2] - i12;
                int i02 = i12/r2k;
                auto k_i = ggml_view_3d(ctx, k, k->ne[0], k->ne[1], this_ne12, k->nb[1], k->nb[2], k->nb[2]*i02);
                auto q_i = ggml_view_3d(ctx, q, q->ne[0], q->ne[1], this_ne12, q->nb[1], q->nb[2], q->nb[2]*i12);
                auto kq_i = ggml_mul_mat(ctx, k_i, q_i);
                if (model.arch == LLM_ARCH_PHI2 || model.arch == LLM_ARCH_PHI3 || model.arch == LLM_ARCH_GPTNEOX || model.arch == LLM_ARCH_QWEN2 ||
                    model.arch == LLM_ARCH_COHERE2 || model.arch == LLM_ARCH_COHERE2_MOE || model.arch == LLM_ARCH_COMMAND_R || model.arch == LLM_ARCH_GLM4 || model.arch == LLM_ARCH_GLM4_MOE) {
                    ggml_mul_mat_set_prec(kq_i, GGML_PREC_F32);
                }
                if (model.arch == LLM_ARCH_GROK) {
                    kq_i = ggml_softcap(ctx, kq_i, hparams.f_attn_out_scale / hparams.f_attn_logit_softcapping, hparams.f_attn_logit_softcapping);
                }
                if (hparams.attn_soft_cap) {
                    kq_i = ggml_softcap_max(ctx, kq_i, kq_mask, kq_scale, hparams.f_max_alibi_bias,
                            1.0f / hparams.f_attn_logit_softcapping, hparams.f_attn_logit_softcapping);
                } else {
                    kq_i = ggml_soft_max_ext(ctx, kq_i, kq_mask, kq_scale, hparams.f_max_alibi_bias);
                }
                i02 = i12 / r2v;
                auto v_i = ggml_view_3d(ctx, v, v->ne[0], v->ne[1], this_ne12, v->nb[1], v->nb[2], v->nb[2]*i02);
                auto kqv_i = ggml_mul_mat(ctx, v_i, kq_i);
                if (i12 == 0) {
                    kqv = kqv_i;
                } else {
                    kqv = ggml_concat(ctx, kqv, kqv_i, 2);
                }
            }
            ggml_tensor * kqv_merged = ggml_permute(ctx, kqv, 0, 2, 1, 3);
            cb(kqv_merged, "kqv_merged", il);
            cur = ggml_cont_2d(ctx, kqv_merged, n_embd_head_v*n_head, n_tokens);
            cb(cur, "kqv_merged_cont", il);
        }
    }

    ggml_build_forward_expand(graph, cur);

    if (wo) {
        cur = llm_build_context::llm_build_lora_mm(lctx, ctx, wo, cur, llm_build_ffn_prec(lctx.model));
    }

    if (wo_b) {
        cb(cur, "kqv_wo", il);
    }

    if (wo_b) {
        cur = ggml_add(ctx, cur, wo_b);
    }

    return cur;
}

ggml_tensor * llm_build_context::llm_build_kv(
        ggml_context * ctx,
       llama_context & lctx,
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
         const llm_build_cb & cb, int il, ggml_tensor * sinks, int n_swa, int kv_il,
         ggml_tensor ** k_cache_view, ggml_tensor ** v_cache_view,
                    int32_t   swa_head, ggml_tensor * kv_idx) {
    const llama_hparams & hparams = lctx.model.hparams;
    const llama_cparams & cparams = lctx.cparams;

    if (cparams.k_cache_hadamard) {
        if (int block_size = lctx.model.hadamard_size_k(il); block_size > 0) {
            q_cur = ggml_hadamard(ctx, q_cur, block_size);
            if (k_cur) {
                k_cur = ggml_hadamard(ctx, k_cur, block_size);
                cb(k_cur, "Kcur_hadamard", il);
            }
            cb(q_cur, "Qcur_hadamard", il);
        }
    }
    if (cparams.v_cache_hadamard && v_cur) {
        if (int block_size = lctx.model.hadamard_size_v(il); block_size > 0) {
            v_cur = ggml_hadamard(ctx, v_cur, block_size);
        }
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    ggml_build_forward_expand(graph, q_cur);
    if (k_cur) {
        ggml_build_forward_expand(graph, k_cur);
    }
    if (v_cur) {
        ggml_build_forward_expand(graph, v_cur);
    }

    const bool compacted = kv.is_compacted(kv_il >= 0 ? kv_il : il);
    const bool use_swa_window = compacted && lctx.swa_window_view.active;
    const int32_t store_head = compacted ? swa_head : kv_head;
    const int32_t n_kv_view = use_swa_window ? (int32_t) lctx.swa_window_view.w_view : n_kv;
    const int32_t kv_view_offset = use_swa_window ? (int32_t) lctx.swa_window_view.win_off : 0;

    if (k_cur || v_cur) {
        llm_build_kv_store(lctx, ctx, hparams, cparams, kv, graph, k_cur, v_cur, n_tokens, store_head, cb, il);
    }

    auto cur = llm_build_kqv(ctx, lctx, kv, graph, wo, wo_b, q_cur, kq_mask, n_tokens, n_kv_view, kq_scale, cb, il, sinks, n_swa, kv_il,
            k_cache_view, v_cache_view, kv_view_offset, kv_idx);
    cb(cur, "kqv_out", il);

    return cur;
}

ggml_tensor * llm_build_context::llm_build_inp_embd_enc() {
    const int64_t n_embd = hparams.n_embd;
    lctx.inp_embd_enc = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_outputs_enc);
    ggml_set_input(lctx.inp_embd_enc);
    cb(lctx.inp_embd_enc, "embd_enc", -1);
    return lctx.inp_embd_enc;
}

ggml_tensor * llm_build_context::llm_build_inp_KQ_mask_cross() {
    lctx.inp_KQ_mask_cross = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_outputs_enc, GGML_PAD(n_tokens, GGML_KQ_MASK_PAD));
    ggml_set_input(lctx.inp_KQ_mask_cross);
    cb(lctx.inp_KQ_mask_cross, "KQ_mask_cross", -1);
    return lctx.inp_KQ_mask_cross;
}

std::tuple<ggml_tensor*, ggml_tensor*, ggml_tensor*> llm_build_context::llm_build_mul_mat_qkv(ggml_cgraph * gf, ggml_tensor * cur,
            ggml_tensor * wq, ggml_tensor * bq,
            ggml_tensor * wk, ggml_tensor * bk,
            ggml_tensor * wv, ggml_tensor * bv,
            float attention_scale, int il, bool add_graph_split, ggml_tensor * v_cur) const {
    auto Qcur = llm_build_lora_mm(lctx, ctx0, wq, cur);
    cb(Qcur, "Qcur", il);
    if (add_graph_split) {
        Qcur->op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t) - 1] = 0xff;
    }
    auto Kcur = llm_build_lora_mm(lctx, ctx0, wk, cur);
    cb(Kcur, "Kcur", il);
    auto Vcur = llm_build_lora_mm(lctx, ctx0, wv, v_cur ? v_cur : cur);
    cb(Vcur, "Vcur", il);
    ggml_build_forward_expand(gf, Qcur);
    ggml_build_forward_expand(gf, Kcur);
    ggml_build_forward_expand(gf, Vcur);

    if (attention_scale != 0) {
        Qcur = ggml_scale(ctx0, Qcur, attention_scale);
        cb(Qcur, "Qcur", il);
    }
    if (bq) {
        Qcur = ggml_add(ctx0, Qcur, bq);
        cb(Qcur, "Qcur", il);
        ggml_build_forward_expand(gf, Qcur);
    }
    if (bk) {
        Kcur = ggml_add(ctx0, Kcur, bk);
        cb(Kcur, "Kcur", il);
        ggml_build_forward_expand(gf, Kcur);
    }
    if (bv) {
        Vcur = ggml_add(ctx0, Vcur, bv);
        cb(Vcur, "Vcur", il);
        ggml_build_forward_expand(gf, Vcur);
    }
    return {Qcur, Kcur, Vcur};
}

std::tuple<ggml_tensor*, ggml_tensor*, ggml_tensor*, ggml_tensor*> llm_build_context::llm_build_mul_mat_qkv_gated(ggml_cgraph * gf, ggml_tensor * cur,
            ggml_tensor * wq, ggml_tensor * wk, ggml_tensor * wv, ggml_tensor * q_norm, ggml_tensor * k_norm, int il) const {
    auto Qaux = llm_build_lora_mm(lctx, ctx0, wq, cur);
    cb(Qaux, "Qaux", il);
    auto Kcur = llm_build_lora_mm(lctx, ctx0, wk, cur);
    cb(Kcur, "Kcur", il);
    auto Vcur = llm_build_lora_mm(lctx, ctx0, wv, cur);
    cb(Vcur, "Vcur", il);
    ggml_build_forward_expand(gf, Qaux);
    ggml_build_forward_expand(gf, Kcur);
    ggml_build_forward_expand(gf, Vcur);
    auto row_size = ggml_row_size(Qaux->type, n_embd_head_k);
    // TODO: check why CUDA performance suffers so much if we don't make these two tensors contiguous
    auto Qcur = ggml_cont(ctx0, ggml_view_3d(ctx0, Qaux, n_embd_head_k, Qaux->ne[0]/(2*n_embd_head_k), n_tokens, 2*row_size, Qaux->nb[1], 0));
    cb(Qcur, "Qcur_cont", il);
    auto gate = ggml_cont_2d(ctx0, ggml_view_3d(ctx0, Qaux, n_embd_head_k, Qaux->ne[0]/(2*n_embd_head_k), n_tokens, 2*row_size, Qaux->nb[1], row_size), Qaux->ne[0]/2, n_tokens);
    cb(gate, "gate_cont", il);
    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head_k, Kcur->ne[0]/n_embd_head_k, n_tokens);
    if (q_norm) {
        Qcur = llm_build_norm(ctx0, Qcur, hparams, q_norm, NULL, LLM_NORM_RMS, cb, il);
        cb(Qcur, "Qcur_normed", il);
        ggml_build_forward_expand(gf, Qcur);
    }
    if (k_norm) {
        Kcur = llm_build_norm(ctx0, Kcur, hparams, k_norm, NULL, LLM_NORM_RMS, cb, il);
        cb(Kcur, "Kcur_normed", il);
        ggml_build_forward_expand(gf, Kcur);
    }
    //gate = ggml_sigmoid(ctx0, gate);
    //gate = ggml_reshape_2d(ctx0, gate, gate->ne[0]*gate->ne[1], gate->ne[2]);
    //cb(gate, "gate", il);
    return {Qcur, Kcur, Vcur, gate};
}

std::tuple<ggml_tensor*, ggml_tensor*, ggml_tensor*> llm_build_context::llm_build_mul_mat_qkv(ggml_cgraph * gf, ggml_tensor * cur,
            ggml_tensor * wqkv, ggml_tensor * bqkv,
            ggml_tensor * wqk, ggml_tensor * bqk,
            ggml_tensor * wq, ggml_tensor * bq,
            ggml_tensor * wk, ggml_tensor * bk,
            ggml_tensor * wv, ggml_tensor * bv,
            ggml_tensor * q_norm, ggml_tensor * k_norm, float attention_scale, int il, bool add_graph_split,
            ggml_tensor * v_cur) const {
    int n_head    = hparams.n_head(il);
    int n_head_kv = hparams.n_head_kv(il);
    const int64_t n_embd_head_k = hparams.n_embd_head_k(il);
    const int64_t n_embd_gqa  = hparams.n_embd_v_gqa(il);
    if (wqkv) {
        auto qkv = llm_build_lora_mm(lctx, ctx0, wqkv, cur);
        if (add_graph_split) {
            qkv->op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t) - 1] = 0xff;
        }
        cb(qkv, "qkv", il);
        if (bqkv) {
            qkv = ggml_add(ctx0, qkv, bqkv);
            cb(qkv, "qkv_b", il);
        }
        auto Qcur = ggml_view_3d(ctx0, qkv, n_embd_head_k, n_head,    n_tokens, n_embd_head_k*sizeof(float), qkv->nb[1], 0*sizeof(float)*(n_embd));
        auto Kcur = ggml_view_3d(ctx0, qkv, n_embd_head_k, n_head_kv, n_tokens, n_embd_head_k*sizeof(float), qkv->nb[1], 1*sizeof(float)*Qcur->ne[0]*Qcur->ne[1]);
        auto Vcur = ggml_view_2d(ctx0, qkv, n_embd_gqa, n_tokens, qkv->nb[1], 1*sizeof(float)*(Qcur->ne[0]*Qcur->ne[1] + Kcur->ne[0]*Kcur->ne[1]));
        cb(Qcur, "Qcur", il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);
        if (q_norm) {
            Qcur = llm_build_norm(ctx0, Qcur, hparams, q_norm, NULL, LLM_NORM_RMS, cb, il);
            cb(Qcur, "Qcur_normed", il);
            ggml_build_forward_expand(gf, Qcur);
        }
        if (k_norm) {
            Kcur = llm_build_norm(ctx0, Kcur, hparams, k_norm, NULL, LLM_NORM_RMS, cb, il);
            cb(Kcur, "Kcur_normed", il);
            ggml_build_forward_expand(gf, Kcur);
        }

        return {Qcur, Kcur, Vcur};

        //ggml_build_forward_expand(gf, Qcur);
        //ggml_build_forward_expand(gf, Kcur);
        //ggml_build_forward_expand(gf, Vcur);
    }

    if (wqk) {
        auto qk = llm_build_lora_mm(lctx, ctx0, wqk, cur);
        if (add_graph_split) {
            qk->op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t) - 1] = 0xff;
        }
        cb(qk, "qkv", il);
        if (bqk) {
            qk = ggml_add(ctx0, qk, bqk);
            cb(qk, "qkv_b", il);
        }
        auto Vcur = llm_build_lora_mm(lctx, ctx0, wv, cur);
        cb(Vcur, "Vcur", il);
        if (bv) {
            Vcur = ggml_add(ctx0, Vcur, bv);
            cb(Vcur, "Vcur", il);
        }
        ggml_build_forward_expand(gf, qk);
        ggml_build_forward_expand(gf, Vcur);
        auto Qcur = ggml_view_3d(ctx0, qk, n_embd_head_k, n_head,    n_tokens, n_embd_head_k*sizeof(float), qk->nb[1], 0*sizeof(float)*(n_embd));
        auto Kcur = ggml_view_3d(ctx0, qk, n_embd_head_k, n_head_kv, n_tokens, n_embd_head_k*sizeof(float), qk->nb[1], 1*sizeof(float)*Qcur->ne[0]*Qcur->ne[1]);
        cb(Qcur, "Qcur", il);
        cb(Kcur, "Kcur", il);
        if (q_norm) {
            Qcur = llm_build_norm(ctx0, Qcur, hparams, q_norm, NULL, LLM_NORM_RMS, cb, il);
            cb(Qcur, "Qcur_normed", il);
            ggml_build_forward_expand(gf, Qcur);
        }
        if (k_norm) {
            Kcur = llm_build_norm(ctx0, Kcur, hparams, k_norm, NULL, LLM_NORM_RMS, cb, il);
            cb(Kcur, "Kcur_normed", il);
            ggml_build_forward_expand(gf, Kcur);
        }

        return {Qcur, Kcur, Vcur};

    }

    auto [Q, K, V] = llm_build_mul_mat_qkv(gf, cur, wq, bq, wk, bk, wv, bv, attention_scale, il, add_graph_split, v_cur);
    auto Qcur = ggml_reshape_3d(ctx0, Q, n_embd_head_k, Q->ne[0]/n_embd_head_k, n_tokens);
    // Command-R/R+ uses LayerNorm (not RMSNorm) for per-head Q/K normalization
    const auto qk_norm_type = (model.arch == LLM_ARCH_COMMAND_R) ? LLM_NORM : LLM_NORM_RMS;
    if (q_norm) {
        Qcur = llm_build_norm(ctx0, Qcur, hparams, q_norm, NULL, qk_norm_type, cb, il);
        cb(Qcur, "Qcur_normed", il);
    }

    auto Kcur = ggml_reshape_3d(ctx0, K, n_embd_head_k, K->ne[0]/n_embd_head_k, n_tokens);
    if (k_norm) {
        Kcur = llm_build_norm(ctx0, Kcur, hparams, k_norm, NULL, qk_norm_type, cb, il);
        cb(Kcur, "Kcur_normed", il);
    }
    auto Vcur = V;
    return {Qcur, Kcur, Vcur};
}

ggml_tensor * llm_build_context::build_output(llama_context & lctx, ggml_context * ctx, ggml_tensor * cur,
        ggml_tensor * output, const llm_build_cb & cb) {
    // lm_head
    if (output->extra) {
        auto split_output = (ggml_split_tensor_t *)output->extra;
        std::vector<ggml_tensor *> o;
        o.reserve(split_output->n_device);
        for (int id = 0; id < split_output->n_device; ++id) {
            auto split = split_output->splits[id];
            if (!split) continue;
            o.push_back(llm_build_context::llm_build_lora_mm(lctx, ctx, split, cur));
            cb(o.back(), "output", id);
        }
        if (o.size() == 1) cur = o.front();
        cur = ggml_concat(ctx, o[0], o[1], 0);
        for (int id = 2; id < int(o.size()); ++id) {
            cur = ggml_concat(ctx, cur, o[id], 0);
        }
    } else {
        cur = llm_build_context::llm_build_lora_mm(lctx, ctx, output, cur);
    }
    return cur;
}

ggml_tensor * llm_build_context::build_output(llama_context & lctx, ggml_context * ctx, ggml_tensor * cur,
        ggml_tensor * output, ggml_tensor * output_norm, const llm_build_cb & cb, bool add_normed_name) {
    // lm_head
    if (output->extra) {
        auto split_output = (ggml_split_tensor_t *)output->extra;
        auto split_output_norm = output_norm && output_norm->extra ? (ggml_split_tensor_t *)output_norm->extra : nullptr;
        std::vector<ggml_tensor *> o;
        o.reserve(split_output->n_device);
        ggml_tensor * last_norm = nullptr;
        for (int id = 0; id < split_output->n_device; ++id) {
            auto split = split_output->splits[id];
            if (!split) continue;
            if (output_norm) {
                auto the_norm = split_output_norm ? split_output_norm->splits[id] : output_norm;
                auto cur_normed = llm_build_context::llm_build_norm(ctx, cur, lctx.model.hparams, the_norm, NULL, LLM_NORM_RMS, cb, -1);
                last_norm = cur_normed;
                cb(cur_normed, "result_norm", 1000*(id+1));
                o.push_back(llm_build_context::llm_build_lora_mm(lctx, ctx, split, cur_normed));
            } else {
                o.push_back(llm_build_context::llm_build_lora_mm(lctx, ctx, split, cur));
            }
            cb(o.back(), "output", id);
            if (add_normed_name && last_norm) {
                cb(last_norm, "result_norm", -1);
            }
        }
        GGML_ASSERT(!o.empty());
        if (o.size() == 1) {
            cur = o.front();
        }
        else {
            cur = ggml_concat(ctx, o[0], o[1], 0);
            for (int id = 2; id < int(o.size()); ++id) {
                cur = ggml_concat(ctx, cur, o[id], 0);
            }
        }
    } else {
        int idx = lctx.model.default_layer_device[lctx.model.hparams.n_layer];
        int idx_out = ggml_backend_sched_get_backend_idx(lctx.sched, lctx.model.output->buffer);
        if (idx_out >= 0) idx = idx_out;
        const bool is_qwen_mtp = (lctx.model.arch == LLM_ARCH_QWEN35 ||
                                  lctx.model.arch == LLM_ARCH_SENSENOVA_LOOP ||
                                  lctx.model.arch == LLM_ARCH_QWEN35MOE ||
                                  lctx.model.arch == LLM_ARCH_GLM4 ||
                                  lctx.model.arch == LLM_ARCH_GLM4_MOE) && lctx.cparams.mtp;
        if (cur->op == GGML_OP_REDUCE && cur->src[idx] && !is_qwen_mtp) {
            // avoid copy to main GPU
            cur->view_src = cur->src[idx];
        }
        if (output_norm) {
            cur = llm_build_context::llm_build_norm(ctx, cur, lctx.model.hparams, output_norm, NULL, LLM_NORM_RMS, cb, -1);
            if (add_normed_name) {
                cb(cur, "result_norm", -1);
            }
        }
        cur = llm_build_context::llm_build_lora_mm(lctx, ctx, output, cur);
    }
    return cur;
}

ggml_cgraph * llm_build_context::llama_build_graph_defrag(llama_context & lctx, const std::vector<uint32_t> & ids) {
    llama_batch dummy;
    dummy.n_tokens = 0;

    llm_build_cb cb = [&](struct ggml_tensor * , const char * , int ) { };

    struct llm_build_context llm(lctx, dummy, cb, false, false);

    llm.init();

    struct ggml_cgraph * result = llm.build_defrag(ids);

    llm.free();

    return result;
}

ggml_cgraph * llm_build_context::llama_build_graph_k_shift(llama_context & lctx) {
    llama_batch dummy;
    dummy.n_tokens = 0;

    llm_build_cb cb = [&](struct ggml_tensor * , const char * , int ) { };

    struct llm_build_context llm(lctx, dummy, cb, false, false);

    llm.init();

    struct ggml_cgraph * result = llm.build_k_shift();

    llm.free();

    return result;
}

struct ggml_cgraph * llm_build_context::llama_build_graph_s_copy(llama_context & lctx) {
    llama_batch dummy;
    dummy.n_tokens = 0;

    llm_build_cb cb = [&](struct ggml_tensor * , const char * , int ) { };

    struct llm_build_context llm(lctx, dummy, cb, false, false);

    llm.init();

    struct ggml_cgraph * result = llm.build_s_copy();

    llm.free();

    return result;
}

struct ggml_cgraph * llm_build_context::llama_build_graph_dflash_kv_cache(llama_context & lctx) {
    llama_batch dummy;
    dummy.n_tokens = 0;

    llm_build_cb cb = [&](struct ggml_tensor * cur, const char * name, int il) {
        if (il >= 0) {
            int j = 0;
            for (; j < GGML_MAX_NAME - 1; ++j) {
                cur->name[j] = name[j];
                if (!name[j]) {
                    break;
                }
            }
            if (j < GGML_MAX_NAME - 3) {
                cur->name[j++] = '-';
                auto sil = std::to_string(il);
                for (int k = 0; k < (int) sil.size() && j < GGML_MAX_NAME - 1; ++k) {
                    cur->name[j++] = sil[k];
                }
            }
            cur->name[j] = 0;
        } else {
            ggml_set_name(cur, name);
        }
    };

    struct llm_build_context llm(lctx, dummy, cb, false, false, 0, false, &lctx.dflash.kv.cache_compute_meta);

    llm.init();

    struct ggml_cgraph * result = llm.build_dflash_kv_cache();

    llm.free();

    return result;
}

static void llm_check_nt_exact_cols(const llama_model & model, const ggml_cgraph * gf) {
    if (model.nt_exact_map.empty()) return;
    std::unordered_set<const ggml_tensor *> corrected;
    for (int i = 0; i < gf->n_nodes; ++i) {
        if (gf->nodes[i]->op == GGML_OP_ADD_EXACT_COLS) corrected.insert(gf->nodes[i]->src[0]);
    }
    for (int i = 0; i < gf->n_nodes; ++i) {
        const ggml_tensor * node = gf->nodes[i];
        if (node->op == GGML_OP_VIEW || node->op == GGML_OP_RESHAPE || node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE) continue;
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            const ggml_tensor * src = node->src[j];
            if (!src) continue;
            const ggml_tensor * base = src;
            while (base->view_src) base = base->view_src;
            if (base->op != GGML_OP_NONE || !model.nt_exact_cols(base)) continue;
            const bool ok = model.nt_exact_cols(src) && ((j == 0 && (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && corrected.count(node)) ||
                    (j < 2 && node->op == GGML_OP_MOE_FUSED_UP_GATE && node->src[6]));
            if (!ok) {
                GGML_ABORT("%s: %s has NT exact columns, but %s (%s) uses it without them", __func__, ggml_get_name(base),
                        ggml_get_name(node), ggml_op_name(node->op));
            }
        }
    }
}

ggml_cgraph * llm_build_context::llama_build_graph(
         llama_context & lctx,
     const llama_batch & batch,
                  bool   worst_case,
                  int    n_outputs) {
    const auto & model = lctx.model;

#if IK_PRINT_TIMING
    auto tim1 = ggml_time_us();
#endif

    // this callback allows us to apply custom logic to each tensor (e.g. ggml-alloc, offloading, etc.)
    llm_build_cb cb = [&](struct ggml_tensor * cur, const char * name, int il) {
        if (il >= 0) {
            int j = 0;
            for (; j < GGML_MAX_NAME - 1; ++j) {
                cur->name[j] = name[j];
                if (!name[j]) break;
            }
            if (j < GGML_MAX_NAME - 3) {
                cur->name[j++] = '-';
                auto sil = std::to_string(il);
                for (int k = 0; k < (int)sil.size() && j < GGML_MAX_NAME - 1; ++k) {
                    cur->name[j++] = sil[k];
                }
            }
            cur->name[j] = 0;
            //ggml_format_name(cur, "%s-%d", name, il);
        } else {
            ggml_set_name(cur, name);
        }

        if (!lctx.cparams.offload_kqv) {
            if (strcmp(name, "kqv_merged_cont") == 0) {
                // all nodes between the KV store and the attention output are run on the CPU
                ggml_backend_sched_set_tensor_backend(lctx.sched, cur, lctx.backend_cpu);
            }
        }

        // norm may be automatically assigned to the backend of the previous layer, increasing data transfer between backends
        // FIXME: fix in ggml_backend_sched
        const bool full_offload = lctx.model.n_gpu_layers > (int)lctx.model.hparams.n_layer;
        if (batch.n_tokens < 32 || full_offload) {
            if (il != -1 && strcmp(name, "norm") == 0) {
                for (auto * backend : lctx.backends) {
                    if (ggml_backend_supports_buft(backend, lctx.model.buft_layer[il].buft) &&
                        (ggml_backend_supports_op(backend, cur) || ggml_backend_offload_op(backend, cur))) {
                        ggml_backend_sched_set_tensor_backend(lctx.sched, cur, backend);
                        break;
                    }
                }
            }
        }
    };

    struct ggml_cgraph * result = NULL;

    struct llm_build_context llm(lctx, batch, cb, worst_case, lctx.cparams.warmup, n_outputs);

    llm.init();

    lctx.cvec.graph = nullptr; // set by new_graph_custom; builders using their own graph get the plain add

    switch (model.arch) {
        case LLM_ARCH_LLAMA:
        case LLM_ARCH_NANBEIGE:
        case LLM_ARCH_LLAMA4:
        case LLM_ARCH_GRANITE:
        case LLM_ARCH_GRANITE_MOE:
            {
                result = llm.build_llama();
            } break;
        case LLM_ARCH_MUSE_GLIMMER:
            {
                result = llm.build_muse_glimmer();
            } break;
        case LLM_ARCH_RICURSIVE:
            {
                result = llm.build_ricursive();
            } break;
        case LLM_ARCH_DECI:
            {
                result = llm.build_deci();
            } break;
        case LLM_ARCH_BAICHUAN:
            {
                result = llm.build_baichuan();
            } break;
        case LLM_ARCH_FALCON:
            {
                result = llm.build_falcon();
            } break;
        case LLM_ARCH_GROK:
            {
                result = llm.build_grok();
            } break;
        case LLM_ARCH_STARCODER:
            {
                result = llm.build_starcoder();
            } break;
        case LLM_ARCH_REFACT:
            {
                result = llm.build_refact();
            } break;
        case LLM_ARCH_BERT:
        case LLM_ARCH_JINA_BERT_V2:
        case LLM_ARCH_NOMIC_BERT:
            {
                result = llm.build_bert();
            } break;
        case LLM_ARCH_INKLING2_LOOP:
            {
                result = llm.build_inkling2_loop();
            } break;
        case LLM_ARCH_DORY:
            {
                result = llm.build_dory();
            } break;
        case LLM_ARCH_DORY2:
            {
                result = llm.build_dory2();
            } break;
        case LLM_ARCH_BLOOM:
            {
                result = llm.build_bloom();
            } break;
        case LLM_ARCH_MPT:
            {
                result = llm.build_mpt();
            } break;
         case LLM_ARCH_STABLELM:
            {
                result = llm.build_stablelm();
            } break;
        case LLM_ARCH_QWEN:
            {
                result = llm.build_qwen();
            } break;
        case LLM_ARCH_QWEN2:
            {
                result = llm.build_qwen2();
            } break;
        case LLM_ARCH_QWEN2VL:
            {
                result = llm.build_qwen2vl();
            } break;
        case LLM_ARCH_QWEN2MOE:
            {
                result = llm.build_qwen2moe();
            } break;
        case LLM_ARCH_QWEN3:
            {
                result = llm.build_qwen3();
            } break;
        case LLM_ARCH_QWEN3MOE:
            {
                result = llm.build_qwen3moe();
            } break;
        case LLM_ARCH_FLINT:
            {
                result = llm.build_flint();
            } break;
        case LLM_ARCH_MELLUM:
            {
                result = llm.build_mellum();
            } break;
        case LLM_ARCH_MAPLE:
            {
                result = llm.build_maple();
            } break;
        case LLM_ARCH_LFM2:
        case LLM_ARCH_LFM2MOE:
            {
                result = llm.build_lfm2();
            } break;
        case LLM_ARCH_LFM3:
            {
                result = llm.build_lfm3();
            } break;
        case LLM_ARCH_QWEN4EXP:
            {
                result = llm.build_qwen4exp();
            } break;
        case LLM_ARCH_QWEN3NEXT:
            {
                result = llm.build_qwen3next();
            } break;
        case LLM_ARCH_QWEN35MOE:
            {
                result = llm.build_qwen35moe();
            } break;
        case LLM_ARCH_QWEN35:
        case LLM_ARCH_SENSENOVA_LOOP:
            {
                result = llm.build_qwen35();
            } break;
        case LLM_ARCH_QWEN3VL:
            {
                result = llm.build_qwen3vl();
            } break;
        case LLM_ARCH_QWEN3VLMOE:
            {
                result = llm.build_qwen3vlmoe();
            } break;
        case LLM_ARCH_PHI2:
            {
                result = llm.build_phi2();
            } break;
        case LLM_ARCH_PHI3:
            {
                result = llm.build_phi3();
            } break;
        case LLM_ARCH_PLAMO:
            {
                result = llm.build_plamo();
            } break;
        case LLM_ARCH_GPT2:
            {
                result = llm.build_gpt2();
            } break;
        case LLM_ARCH_CODESHELL:
            {
                result = llm.build_codeshell();
            } break;
        case LLM_ARCH_ORION:
            {
                result = llm.build_orion();
            } break;
        case LLM_ARCH_INTERNLM2:
            {
                result = llm.build_internlm2();
            } break;
        case LLM_ARCH_MINICPM:
            {
                result = llm.build_minicpm();
            } break;
        case LLM_ARCH_MINICPM5_MOE:
            {
                result = llm.build_minicpm5_moe();
            } break;
        case LLM_ARCH_GEMMA:
            {
                result = llm.build_gemma();
            } break;
        case LLM_ARCH_GEMMA2:
            {
                result = llm.build_gemma2();
            } break;
        case LLM_ARCH_GEMMA3:
            {
                result = llm.build_gemma3();
            } break;
        case LLM_ARCH_GEMMA4:
            {
                result = llm.build_gemma4();
            } break;
        case LLM_ARCH_GEMMA4_MTP:
        case LLM_ARCH_GEMMA4_ASSISTANT:
            {
                result = llm.build_gemma4_mtp();
            } break;
        case LLM_ARCH_DFLASH:
        case LLM_ARCH_DFLASH2:
        case LLM_ARCH_DFLASH_DRAFT:
            {
                result = llm.build_dflash();
            } break;
        case LLM_ARCH_STARCODER2:
            {
                result = llm.build_starcoder2();
            } break;
        case LLM_ARCH_MAMBA:
            {
                result = llm.build_mamba();
            } break;
        case LLM_ARCH_NEMOTRON_H:
        case LLM_ARCH_NEMOTRON_H_MOE:
            {
                result = llm.build_nemotron_h();
            } break;
        case LLM_ARCH_XVERSE:
            {
                result = llm.build_xverse();
            } break;
        case LLM_ARCH_COMMAND_R:
            {
                result = llm.build_command_r();
            } break;
        case LLM_ARCH_DBRX:
            {
                result = llm.build_dbrx();
            } break;
        case LLM_ARCH_OLMO:
            {
                result = llm.build_olmo();
            } break;
        case LLM_ARCH_OPENELM:
            {
                result = llm.build_openelm();
            } break;
        case LLM_ARCH_GPTNEOX:
            {
                result = llm.build_gptneox();
            } break;
        case LLM_ARCH_ARCTIC:
            {
                result = llm.build_arctic();
            } break;
        case LLM_ARCH_DEEPSEEK2:
        case LLM_ARCH_GLM_DSA:
        case LLM_ARCH_MISTRAL4:
            {
                result = llm.build_deepseek2();
            } break;
        case LLM_ARCH_DEEPSEEK4:
            {
                result = llm.build_deepseek4();
            } break;
        case LLM_ARCH_DEEPSEEK41:
            {
                static const bool v41_separate = llama_hparams::is_v41_separate();
                result = v41_separate ? llm.build_deepseek41() : llm.build_deepseek4();
            } break;
        case LLM_ARCH_OPENPANGU:
            {
                result = llm.build_openpangu();
            } break;
        case LLM_ARCH_CHATGLM:
            {
                result = llm.build_chatglm();
            } break;
        case LLM_ARCH_GLM4:
            {
                result = (llm.cparams.mtp || llm.cparams.mtp_op_type != MTP_OP_NONE) ? llm.build_glm4_with_mtp() : llm.build_glm4();
            } break;
        case LLM_ARCH_GLM4_MOE:
            {
                result = llm.build_glm4_moe();
            } break;
        case LLM_ARCH_BITNET:
            {
                result = llm.build_bitnet();
            } break;
        case LLM_ARCH_BITNET_B158:
        case LLM_ARCH_BITNET_25:
            {
                result = llm.build_bitnet_158();
            } break;
        case LLM_ARCH_COHERE2:
            {
                result = llm.build_cohere2();
            } break;
        case LLM_ARCH_COHERE2_MOE:
            {
                result = llm.build_cohere2_moe();
            } break;
        case LLM_ARCH_T5:
            {
                if (lctx.is_encoding) {
                    result = llm.build_t5_encoder();
                } else {
                    result = llm.build_t5_decoder();
                }
            } break;
        case LLM_ARCH_T5ENCODER:
            {
                result = llm.build_t5_encoder();
            } break;
        case LLM_ARCH_JAIS:
            {
                result = llm.build_jais();
            } break;
        case LLM_ARCH_DOTS1:
            {
                result = llm.build_dots1();
            } break;
        case LLM_ARCH_ERNIE4_5:
        {
            result = llm.build_ernie4_5();
        } break;
        case LLM_ARCH_ERNIE4_5_MOE:
        {
            result = llm.build_ernie4_5_moe();
        } break;
        case LLM_ARCH_HUNYUAN_MOE:
        case LLM_ARCH_HY_V3:
            {
                result = llm.build_hunyuan_moe();
            } break;
        case LLM_ARCH_OPENAI_MOE:
            {
                result = llm.build_openai_moe();
            } break;
        case LLM_ARCH_BAILINGMOE2:
            {
                result = llm.build_bailingmoe2();
            } break;
        case LLM_ARCH_BAILINGMOE3:
            {
                result = llm.build_bailingmoe3();
            } break;
        case LLM_ARCH_KIMI_K3:
            {
                result = llm.build_kimi_k3();
            } break;
        case LLM_ARCH_GLM5NEXT:
            {
                result = llm.build_glm5next();
            } break;
        case LLM_ARCH_RAON1:
            {
                result = llm.build_raon1();
            } break;
        case LLM_ARCH_RAON1_NANO:
            {
                result = llm.build_raon1nano();
            } break;
        case LLM_ARCH_XING4_0:
            {
                result = llm.build_xing4();
            } break;
        case LLM_ARCH_MINIMAX_M2:
            {
                result = llm.build_minimaxm2();
            } break;
        case LLM_ARCH_MINIMAX_M3:
            {
                result = llm.build_minimaxm3();
            } break;
        case LLM_ARCH_SMOLLM3:
            {
                result = llm.build_smollm3();
            } break;
        case LLM_ARCH_SPARK2_5:
            {
                result = llm.build_spark2_5();
            } break;
        case LLM_ARCH_MISTRAL3:
            {
                result = llm.build_mistral3();
            } break;
        case LLM_ARCH_NEMOCHONK:
            {
                result = llm.build_nemochonk();
            } break;
        case LLM_ARCH_MIMO2:
            {
                result = llm.build_mimo2();
            } break;
        case LLM_ARCH_SEED_OSS:
            {
                result = llm.build_seedoss();
            } break;
        case LLM_ARCH_STEP5:
            {
                result = llm.build_step5();
            } break;
        case LLM_ARCH_STEP35:
            {
                result = llm.build_step35();
            } break;
        case LLM_ARCH_LAGUNA:
            {
                result = llm.build_laguna();
            } break;
        case LLM_ARCH_K2_HORIZON:
            {
                result = llm.build_k2horizon();
            } break;
        default:
            GGML_ABORT("fatal error");
    }

    if (result == nullptr) {
        llm.free();
        return nullptr;
    }

    result->n_batch = llm.n_tokens;

    // add on pooling layer
    if (lctx.cparams.mtp_op_type == MTP_OP_NONE && (lctx.cparams.embeddings ||
        (lctx.model.hparams.nextn_predict_layers > 0 || lctx.model.mtp))) {
        result = llm.append_pooling(result);
    }

    llm_check_nt_exact_cols(lctx.model, result);

    llm.free();

#if IK_PRINT_TIMING
    auto tim2 = ggml_time_us();
    printf("%s(...): %d us\n", __func__, int(tim2-tim1));
#endif

    return result;
}

ggml_tensor * llm_build_context::build_std_attention(ggml_cgraph * gf, ggml_tensor * the_attn_norm,
        ggml_tensor * input, ggml_tensor * inp_pos, ggml_tensor * inp_out_ids, ggml_tensor * rope_factors_in,
        ggml_tensor * KQ_mask, ggml_tensor * sinks, ggml_tensor * inp_attn_scale, float KQ_scale, float f_attn_scale,
        int n_swa, int il, bool do_rope, bool add_graph_split, bool add_input, bool is_norm, bool is_multi,
        ggml_tensor * post_norm, int kv_il, float post_norm_eps, post_norm_data * pnd,
        ggml_tensor ** k_view, ggml_tensor ** v_view, ggml_tensor * kv_idx, ggml_tensor * v_res) {

    float freq_base_l  = n_swa > 0 ? hparams.rope_freq_base_train_swa : cparams.rope_freq_base;
    float freq_scale_l = n_swa > 0 ? hparams.rope_freq_scale_train_swa : hparams.rope_freq_scale_train;
    if (hparams.has_rope_freq_base_per_layer) {
        freq_base_l = hparams.rope_freq_base_per_layer[il];
    }
    int n_rot_l         = lctx.model.hparams.rope_n_rot(il);
    float ext_factor_l  = ext_factor;
    float attn_factor_l = attn_factor;
    float beta_fast_l   = beta_fast;
    float beta_slow_l   = beta_slow;
    if (model.arch == LLM_ARCH_LAGUNA && n_swa > 0) {
        ext_factor_l  = 0.0f;
        attn_factor_l = 1.0f;
        beta_fast_l   = 32.0f;
        beta_slow_l   = 1.0f;
    }
#ifdef GGML_USE_VULKAN
    constexpr bool use_f32_precision = true;
#else
    constexpr bool use_f32_precision = false;
#endif

    bool should_use_f32_precision = use_f32_precision
                                  ||  model.arch == LLM_ARCH_PHI2
                                  || model.arch == LLM_ARCH_PHI3
                                  || model.arch == LLM_ARCH_GPTNEOX
                                  || model.arch == LLM_ARCH_QWEN2
                                  || model.arch == LLM_ARCH_COHERE2
                                  || model.arch == LLM_ARCH_COHERE2_MOE
                                  || model.arch == LLM_ARCH_COMMAND_R
                                  || model.arch == LLM_ARCH_GLM4
                               //   || model.arch == LLM_ARCH_GLM4_MOE
                                  || model.arch == LLM_ARCH_MIMO2
                                  || model.arch == LLM_ARCH_K2_HORIZON;
                               // || (model.arch == LLM_ARCH_DEEPSEEK2 && q->ne[1] <= 8);

    if (!model.layers[il].wqkv && !model.layers[il].wqk && cparams.flash_attn &&
         model.layers[il].wq->extra && model.layers[il].wk->extra && model.layers[il].wv->extra && model.layers[il].wo->extra) {
        if (kv_self.k_l[il]->extra && kv_self.v_l[il]->extra) {

            const bool compacted = kv_self.is_compacted(il);
            const bool use_swa_window = compacted && lctx.swa_window_view.active;
            const int32_t store_head = compacted ? swa_head : kv_head;
            const int32_t n_kv_view = use_swa_window ? (int32_t) lctx.swa_window_view.w_view : n_kv;
            const int32_t kv_view_offset = use_swa_window ? (int32_t) lctx.swa_window_view.win_off : 0;

            auto wq = (ggml_split_tensor_t *)model.layers[il].wq->extra;
            auto wk = (ggml_split_tensor_t *)model.layers[il].wk->extra;
            auto wv = (ggml_split_tensor_t *)model.layers[il].wv->extra;
            auto wo = (ggml_split_tensor_t *)model.layers[il].wo->extra;
            GGML_ASSERT(wq->n_device == wk->n_device && wq->n_device == wv->n_device && wq->n_device == wo->n_device);
            auto kl = (ggml_split_tensor_t *)kv_self.k_l[il]->extra;
            auto vl = (ggml_split_tensor_t *)kv_self.v_l[il]->extra;
            GGML_ASSERT(wq->n_device == kl->n_device && wq->n_device == vl->n_device);
            ggml_split_tensor_t *bq = nullptr, *bo = nullptr, *bk = nullptr, *bv = nullptr;
            if (model.layers[il].bq && model.layers[il].bq->extra) {
                bq = (ggml_split_tensor_t *)model.layers[il].bq->extra;
                GGML_ASSERT(bq->n_device == wq->n_device);
            }
            if (model.layers[il].bo && model.layers[il].bo->extra) {
                bo = (ggml_split_tensor_t *)model.layers[il].bo->extra;
                GGML_ASSERT(bo->n_device == wq->n_device);
            }
            if (model.layers[il].bk && model.layers[il].bk->extra) {
                bk = (ggml_split_tensor_t *)model.layers[il].bk->extra;
                GGML_ASSERT(bk->n_device == wq->n_device);
            }
            if (model.layers[il].bv && model.layers[il].bv->extra) {
                bv = (ggml_split_tensor_t *)model.layers[il].bv->extra;
                GGML_ASSERT(bv->n_device == wq->n_device);
            }
            std::vector<ggml_tensor*> attn(wq->n_device, nullptr);
            bool output_bias_added = false;
            int last_id = -1;
            for (int id = 0; id < wq->n_device; ++id) {
                int il_cb = 1000*(id+1) + il;
                auto split_wq = wq->splits[id];
                auto split_wk = wk->splits[id];
                auto split_wv = wv->splits[id];
                auto split_wo = wo->splits[id];
                auto split_kl = kl->splits[id];
                auto split_vl = vl->splits[id];
                GGML_ASSERT((!split_wq && !split_wk && !split_wv && !split_wo && !split_kl && !split_vl) ||
                        (split_wq && split_wk && split_wv && split_wo && split_kl && split_vl));
                if (!split_wq) continue;
                auto cur = get_input_tensor_sm_graph(ctx0, input, id);
                if (pnd) {
                    cur = llm_do_split_post_norm(ctx0, cur, pnd, id, wq->n_device, "ffn_post_norm", il_cb, cb);
                }
                cur = do_split_norm(ctx0, cur, the_attn_norm, lctx.model.hparams, cb, id, il_cb, is_norm);
                auto input_normed = cur;
                auto the_q_norm = model.layers[il].attn_q_norm ? model.layers[il].attn_q_norm->extra ?
                    ((ggml_split_tensor_t *)model.layers[il].attn_q_norm->extra)->splits[id] : model.layers[il].attn_q_norm : nullptr;
                auto the_k_norm = model.layers[il].attn_k_norm ? model.layers[il].attn_k_norm->extra ?
                    ((ggml_split_tensor_t *)model.layers[il].attn_k_norm->extra)->splits[id] : model.layers[il].attn_k_norm : nullptr;
                ggml_tensor *Qcur, *Kcur, *Vcur, *gate = nullptr;
                if (model.arch == LLM_ARCH_QWEN3NEXT || model.arch == LLM_ARCH_QWEN35 || model.arch == LLM_ARCH_QWEN35MOE ||
                    model.arch == LLM_ARCH_QWEN4EXP || model.arch == LLM_ARCH_SENSENOVA_LOOP) {
                    auto [Q, K, V, G] = llm_build_mul_mat_qkv_gated(gf, cur, split_wq, split_wk, split_wv,
                            the_q_norm, the_k_norm, il);
                    Qcur = Q; Kcur = K; Vcur = V; gate = G;
                } else {
                    auto [Q, K, V] = llm_build_mul_mat_qkv(gf, cur, nullptr, nullptr, nullptr, nullptr,
                            split_wq, bq ? bq->splits[id] : nullptr,
                            split_wk, bk ? bk->splits[id] : nullptr,
                            split_wv, bv ? bv->splits[id] : nullptr,
                            the_q_norm, the_k_norm, f_attn_scale, il, add_graph_split);
                    Qcur = Q; Kcur = K; Vcur = V;
                    if (model.arch == LLM_ARCH_MIMO2 && std::abs(model.hparams.f_attn_v_scale - 1) > 1e-4f) {
                        Vcur = ggml_scale(ctx0, Vcur, model.hparams.f_attn_v_scale);
                        cb(Vcur, "Vcur_scales", il_cb);
                    }
                }
                ggml_build_forward_expand(gf, Qcur);
                ggml_build_forward_expand(gf, Kcur);
                auto rope_factors = rope_factors_in;
                if (rope_factors) {
                    GGML_ASSERT(rope_factors->extra);
                    rope_factors = ((ggml_split_tensor_t *)rope_factors->extra)->splits[id];
                    GGML_ASSERT(rope_factors);
                }
                else if (model.layers[il].rope_freqs && model.layers[il].rope_freqs->extra) {
                    auto extra = (ggml_split_tensor_t *)model.layers[il].rope_freqs->extra;
                    rope_factors = extra->splits[id];
                }
                if (do_rope) {
                    if (is_multi) {
                        int sections[4];
                        std::copy(hparams.rope_sections.begin(), hparams.rope_sections.begin() + GGML_MROPE_SECTIONS, sections);
                        Qcur = ggml_rope_multi(ctx0, Qcur, inp_pos, rope_factors,
                                n_rot_l, sections, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                                ext_factor_l, attn_factor_l, beta_fast_l, beta_slow_l);
                        Kcur = ggml_rope_multi(ctx0, Kcur, inp_pos, rope_factors,
                                n_rot_l, sections, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                                ext_factor_l, attn_factor_l, beta_fast_l, beta_slow_l);
                    } else {
                        Qcur = ggml_rope_ext(ctx0, Qcur, inp_pos, rope_factors, n_rot_l, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                                ext_factor_l, attn_factor_l, beta_fast_l, beta_slow_l);
                        Kcur = ggml_rope_ext(ctx0, Kcur, inp_pos, rope_factors, n_rot_l, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                                ext_factor_l, attn_factor_l, beta_fast_l, beta_slow_l);
                        ggml_build_forward_expand(gf, Qcur);
                        ggml_build_forward_expand(gf, Kcur);
                    }
                }
                cb(Qcur, "Qcur", il_cb);
                cb(Kcur, "Kcur", il_cb);
                if (inp_attn_scale) {
                    Qcur = ggml_mul(ctx0, Qcur, inp_attn_scale);
                    cb(Qcur, "Qcur_temp_scaled", il_cb);
                }
                if (cparams.k_cache_hadamard) {
                    if (int block_size = lctx.model.hadamard_size_k(il); block_size > 0) {
                        Qcur = ggml_hadamard(ctx0, Qcur, block_size);
                        Kcur = ggml_hadamard(ctx0, Kcur, block_size);
                        cb(Qcur, "Qcur_hadamard", il_cb);
                        cb(Kcur, "Kcur_hadamard", il_cb);
                    }
                }
                if (cparams.v_cache_hadamard) {
                    if (int block_size = lctx.model.hadamard_size_v(il); block_size > 0) {
                        Vcur = ggml_hadamard(ctx0, Vcur, block_size);
                        cb(Vcur, "Vcur_hadamard", il_cb);
                    }
                }
                ggml_build_forward_expand(gf, Qcur);
                ggml_build_forward_expand(gf, Kcur);
                ggml_build_forward_expand(gf, Vcur);

                const int64_t n_embd_head_k = hparams.n_embd_head_k(il);
                const int64_t n_head_kv     = split_wk->ne[1] / n_embd_head_k;

                GGML_ASSERT(kv_self.size - kv_self.n_reserved == cparams.n_ctx);

                auto idx = 2*wq->n_device*il + 2*id;
                GGML_ASSERT(idx+1 < (int)lctx.cache_copies.size());
                auto k_row_size = ggml_row_size(split_kl->type, n_embd_head_k);
                ggml_tensor * k_cache_view = ggml_view_2d(ctx0, split_kl, n_embd_head_k, n_tokens*n_head_kv,
                        k_row_size, k_row_size*n_head_kv*store_head);

                lctx.cache_copies[idx+0].cpy  = ggml_cpy(ctx0, Kcur, k_cache_view);
                lctx.cache_copies[idx+0].step = k_row_size*n_head_kv;

                // note: storing RoPE-ed version of K in the KV cache
                ggml_build_forward_expand(gf, lctx.cache_copies[idx+0].cpy);

                struct ggml_tensor * v_cache_view = nullptr;

                if (cparams.flash_attn) {
                    v_cache_view = ggml_view_1d(ctx0, split_vl, n_tokens*split_wv->ne[1],
                            store_head*ggml_row_size(split_vl->type, split_wv->ne[1]));
                    lctx.cache_copies[idx+1].step = ggml_row_size(split_vl->type, split_wv->ne[1]);
                } else {
                    // note: the V cache is transposed when not using flash attention
                    v_cache_view = ggml_view_2d(ctx0, split_vl, n_tokens, split_wv->ne[1],
                            (  n_ctx)*ggml_element_size(split_vl),
                            store_head*ggml_element_size(split_vl));
                    lctx.cache_copies[idx+1].step = ggml_element_size(split_vl);

                    Vcur = ggml_transpose(ctx0, Vcur);
                }
                cb(v_cache_view, "v_cache_view", il_cb);

                lctx.cache_copies[idx+1].cpy  = ggml_cpy(ctx0, Vcur, v_cache_view);
                ggml_build_forward_expand(gf, lctx.cache_copies[idx+1].cpy);

                auto q = ggml_permute(ctx0, Qcur, 0, 2, 1, 3);
                cb(q, "q", il_cb);

                auto knb1 = k_row_size*n_head_kv;
                auto k = ggml_view_3d(ctx0, split_kl, n_embd_head_k, n_kv_view, n_head_kv,
                             knb1, k_row_size, kv_view_offset*knb1);
                cb(k, "k", il_cb);

                auto v_row_size = ggml_row_size(split_vl->type, n_embd_head_v);
                auto vnb1 = ggml_row_size(split_vl->type, wv->splits[id]->ne[1]);
                auto v = ggml_view_3d(ctx0, split_vl, n_embd_head_v, n_kv_view, n_head_kv,
                             vnb1, v_row_size, kv_view_offset*vnb1);
                cb(v, "v", il_cb);

                cur = ggml_flash_attn_ext(ctx0, q, k, v, KQ_mask, KQ_scale, hparams.f_max_alibi_bias,
                        hparams.attn_soft_cap ? hparams.f_attn_logit_softcapping : 0.0f);
                cb(cur, "flash_attn", il_cb);
                if (model.layers[il].attn_sinks && model.layers[il].attn_sinks->extra) {
                    auto split = (ggml_split_tensor_t *)model.layers[il].attn_sinks->extra;
                    GGML_ASSERT(split->n_device == wq->n_device);
                    GGML_ASSERT(split->splits[id]);
                    ggml_flash_attn_ext_add_sinks(cur, split->splits[id]);
                } else {
                    ggml_flash_attn_ext_add_sinks(cur, sinks);
                }
                if (n_swa > 0 && !lctx.kv_self.cells_disordered && cparams.n_seq_max == 1) {
                    ((int32_t *)cur->op_params)[4] = n_swa;
                }
                // Some models produced NaNs/gibberish when FA is computed with f16 precision on CUDA
                if (should_use_f32_precision) {
                    ggml_flash_attn_ext_set_prec(cur, GGML_PREC_F32);
                }

                if (cparams.v_cache_hadamard) {
                    if (int block_size = lctx.model.hadamard_size_v(il); block_size > 0) {
                        cur = ggml_hadamard(ctx0, cur, block_size);
                        cb(cur, "flash_attn_h", il_cb);
                    }
                }

                if (model.layers[il].wqkv_gate) {
                    auto wqkv_gate = (ggml_split_tensor_t *)model.layers[il].wqkv_gate->extra;
                    GGML_ASSERT(wqkv_gate && wqkv_gate->splits[id]);
                    auto gate = llm_build_lora_mm(lctx, ctx0, wqkv_gate->splits[id], input_normed);
                    cb(gate, "attn_gate", il);
                    if (model.arch == LLM_ARCH_LAGUNA) {
                        gate = ggml_softplus(ctx0, gate);
                    }
                    cb(gate, "attn_gate", il_cb);
                    int nh = split_wo->ne[0]/n_embd_head_v;
                    auto attn_3d = ggml_reshape_3d(ctx0, cur, n_embd_head_v, nh, n_tokens);
                    if (model.arch == LLM_ARCH_LAGUNA) {
                        // Laguna uses a softplus gate. XS.2 stores one gate per head,
                        // while M.1 stores one gate per attention output element.
                        if (gate->ne[0] == nh) {
                            auto gate_3d = ggml_reshape_3d(ctx0, gate, 1, nh, n_tokens);
                            cur = ggml_mul(ctx0, attn_3d, gate_3d);
                        } else {
                            GGML_ASSERT(gate->ne[0] == split_wo->ne[0]);
                            cur = ggml_reshape_2d(ctx0, cur, split_wo->ne[0], n_tokens);
                            cur = ggml_mul(ctx0, cur, gate);
                        }
                    } else {
                        if (gate->ne[0] == n_embd_head_v * nh) {
                            cur = ggml_reshape_2d(ctx0, cur, gate->ne[0], gate->ne[1]);
                            cur = ggml_fused_mul_unary(ctx0, gate, cur, GGML_UNARY_OP_SIGMOID);
                        } else {
                            auto gate_3d = ggml_reshape_3d(ctx0, gate, 1, nh, n_tokens);
                            cur = ggml_fused_mul_unary(ctx0, gate_3d, attn_3d, GGML_UNARY_OP_SIGMOID);
                        }
                    }
                    cb(attn_3d, "attn_gated_3d", il_cb);
                }

                cur = ggml_reshape_2d(ctx0, cur, split_wo->ne[0], n_tokens);
                cb(cur, "flash_attn_reshaped", il_cb);
                if (gate) {
                    if (false && cur->ne[1] == 1) { // we need to add GGML_UNARY_OP_SIGMOID to the ops supported by ggml_fused_mul_unary
                        cur = ggml_fused_mul_unary(ctx0, cur, gate, GGML_UNARY_OP_SIGMOID);
                    } else {
                        gate = ggml_sigmoid(ctx0, gate);
                        cb(gate, "gate", il_cb);
                        cur = ggml_mul(ctx0, cur, gate);
                    }
                    cb(cur, "qkv_gated", il_cb);
                }

                if (inp_out_ids) {
                    cur = ggml_get_rows(ctx0, cur, inp_out_ids);
                    cb(cur, "fa_get_rows", il_cb);
                    if (pnd) {
                        pnd->next_input[id] = ggml_get_rows(ctx0, pnd->next_input[id], inp_out_ids);
                    }
                }

                cur = llm_build_lora_mm(lctx, ctx0, split_wo, cur, llm_build_ffn_prec(lctx.model));
                cb(cur, "kqv_wo", il_cb);
                if (!output_bias_added && bo) {
                    cur = ggml_add(ctx0, cur, bo->splits[id]);
                    cb(cur, "kqv_wo_biased", il_cb);
                    output_bias_added = true;
                }

                if (cur->ne[1] > 32 && lctx.cparams.reduce_type != GGML_TYPE_F32) {
                    cur = ggml_cast(ctx0, cur, lctx.cparams.reduce_type);
                }
                ggml_build_forward_expand(gf, cur);
                attn[id] = cur;
                last_id = id;
            }
            GGML_ASSERT(last_id >= 0);
            if (add_input) {
                if (inp_out_ids) {
                    input = ggml_get_rows(ctx0, input, inp_out_ids);
                    cb(input, "sainp_get_rows", il);
                }
                attn[last_id] = ggml_add(ctx0, attn[last_id], input);
                cb(attn[last_id], "attn_out_with_input", il);
            }

            auto cur = ggml_reduce(ctx0, attn.data(), wq->n_device, GGML_OP_ADD);
            ggml_build_forward_expand(gf, cur);
            cb(cur, "attn_combined", il);
            return cur;
        }
    }

    auto cur = input;
    if (the_attn_norm) {
        cur = llm_build_norm(ctx0, cur, hparams, the_attn_norm, NULL, is_norm ? LLM_NORM : LLM_NORM_RMS, cb, il);
        cb(cur, "attn_norm", il);
    }
    auto input_normed = cur;

    ggml_tensor * v_cur = nullptr;
    if (v_res) {
        auto blend = ggml_sigmoid(ctx0, model.layers[il].attn_vres_lambda);
        v_cur = ggml_add(ctx0, v_res, ggml_mul(ctx0, ggml_sub(ctx0, cur, v_res), blend));
        cb(v_cur, "v_input", il);
    }

    ggml_tensor *Qcur, *Kcur, *Vcur, *gate = nullptr;
    if (model.arch == LLM_ARCH_QWEN3NEXT || model.arch == LLM_ARCH_QWEN35 || model.arch == LLM_ARCH_QWEN35MOE ||
        model.arch == LLM_ARCH_QWEN4EXP || model.arch == LLM_ARCH_SENSENOVA_LOOP) {
        auto [Q, K, V, G] = llm_build_mul_mat_qkv_gated(gf, cur, model.layers[il].wq, model.layers[il].wk, model.layers[il].wv,
                model.layers[il].attn_q_norm, model.layers[il].attn_k_norm, il);
        Qcur = Q; Kcur = K; Vcur = V; gate = G;
    } else {
        auto [Q, K, V] = llm_build_mul_mat_qkv(gf, cur,
                model.layers[il].wqkv, model.layers[il].bqkv,
                model.layers[il].wqk,  model.layers[il].bqk,
                model.layers[il].wq,   model.layers[il].bq, model.layers[il].wk, model.layers[il].bk, model.layers[il].wv, model.layers[il].bv,
                model.layers[il].attn_q_norm, model.layers[il].attn_k_norm, f_attn_scale, il, false, v_cur);
        Qcur = Q; Kcur = K; Vcur = V;
        if (model.arch == LLM_ARCH_MIMO2 && std::abs(model.hparams.f_attn_v_scale - 1) > 1e-4f) {
            Vcur = ggml_scale(ctx0, Vcur, model.hparams.f_attn_v_scale);
            cb(Vcur, "Vcur_scales", il);
        }
        if (model.arch == LLM_ARCH_GEMMA4) {
            Vcur = ggml_reshape_3d(ctx0, Vcur, model.hparams.n_embd_head_v(il), model.hparams.n_head_kv(il), n_tokens);
            Vcur = ggml_rms_norm(ctx0, Vcur, model.hparams.f_norm_rms_eps);
        }
    }

    if (do_rope) {
        if (is_multi) {
            int sections[4];
            std::copy(hparams.rope_sections.begin(), hparams.rope_sections.begin() + GGML_MROPE_SECTIONS, sections);
            Qcur = ggml_rope_multi(ctx0, Qcur, inp_pos, rope_factors_in,
                    n_rot_l, sections, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                    ext_factor_l, attn_factor_l, beta_fast_l, beta_slow_l);
            Kcur = ggml_rope_multi(ctx0, Kcur, inp_pos, rope_factors_in,
                    n_rot_l, sections, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                    ext_factor_l, attn_factor_l, beta_fast_l, beta_slow_l);
        } else {
            Qcur = ggml_rope_ext(ctx0, Qcur, inp_pos, rope_factors_in, n_rot_l, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                    ext_factor_l, attn_factor_l, beta_fast_l, beta_slow_l);
            Kcur = ggml_rope_ext( ctx0, Kcur, inp_pos, rope_factors_in, n_rot_l, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                    ext_factor_l, attn_factor_l, beta_fast_l, beta_slow_l);
        }
    }
    cb(Qcur, "Qcur_roped", il);
    cb(Kcur, "Kcur_roped", il);

    if (inp_attn_scale) {
        Qcur = ggml_mul(ctx0, Qcur, inp_attn_scale);
        cb(Qcur, "Qcur_temp_scaled", il);
    }

    if (auto wqkv_gate = model.layers[il].wqkv_gate; wqkv_gate != nullptr) {
        cur = llm_build_kv(ctx0, lctx, kv_self, gf,
                nullptr, nullptr,
                Kcur, Vcur, Qcur, KQ_mask, n_tokens, kv_head, n_kv, KQ_scale, cb, il, sinks, n_swa, kv_il,
                k_view, v_view, swa_head);
        cb(cur, "wqkv", il);
        auto gate = llm_build_lora_mm(lctx, ctx0, wqkv_gate, input_normed);
        cb(gate, "attn_gate", il);
        if (model.arch == LLM_ARCH_LAGUNA) {
            gate = ggml_softplus(ctx0, gate);
            cb(gate, "attn_gate", il);
        }
        int n_head_l = hparams.n_head(il);
        auto attn_3d = ggml_reshape_3d(ctx0, cur, n_embd_head_v, n_head_l, n_tokens);
        if (model.arch == LLM_ARCH_LAGUNA) {
            // Laguna uses a softplus gate. XS.2 stores one gate per head,
            // while M.1 stores one gate per attention output element.
            if (gate->ne[0] == n_head_l) {
                auto gate_3d = ggml_reshape_3d(ctx0, gate, 1, n_head_l, n_tokens);
                cur = ggml_mul(ctx0, attn_3d, gate_3d);
            } else {
                GGML_ASSERT(gate->ne[0] == n_embd_head_v * n_head_l);
                cur = ggml_mul(ctx0, cur, gate);
            }
        } else {
            if (gate->ne[0] == n_head_l) {
                auto gate_3d = ggml_reshape_3d(ctx0, gate, 1, n_head_l, n_tokens);
                cur = ggml_fused_mul_unary(ctx0, gate_3d, attn_3d, GGML_UNARY_OP_SIGMOID);
            } else {
                GGML_ASSERT(gate->ne[0] == n_embd_head_v * n_head_l);
                cur = ggml_fused_mul_unary(ctx0, gate, cur, GGML_UNARY_OP_SIGMOID);
            }
        }
        cb(cur, "attn_gated_3d", il);
        cur = ggml_reshape_2d(ctx0, cur, n_embd_head_v * n_head_l, n_tokens);
        cb(cur, "attn_gated", il);
        cur = llm_build_lora_mm(lctx, ctx0, model.layers[il].wo, cur);
        cb(cur, "attn_out", il);
        if (model.layers[il].bo) {
            cur = ggml_add(ctx0, cur, model.layers[il].bo);
            cb(cur, "attn_out", il);
        }
    } else {
        if (gate) {
            cur = llm_build_kv(ctx0, lctx, kv_self, gf, nullptr, nullptr,
                    Kcur, Vcur, Qcur, KQ_mask, n_tokens, kv_head, n_kv, KQ_scale, cb, il, sinks, n_swa, kv_il,
                    k_view, v_view, swa_head);
            cur = ggml_fused_mul_unary(ctx0, gate, cur, GGML_UNARY_OP_SIGMOID);
            cb(cur, "qkv_gated", il);
            cur = llm_build_lora_mm(lctx, ctx0, model.layers[il].wo, cur);
            cb(cur, "attn_out", il);
            if (model.layers[il].bo) {
                cur = ggml_add(ctx0, cur, model.layers[il].bo);
                cb(cur, "attn_out", il);
            }
        } else {
            cur = llm_build_kv(ctx0, lctx, kv_self, gf,
                    model.layers[il].wo, model.layers[il].bo,
                    Kcur, Vcur, Qcur, KQ_mask, n_tokens, kv_head, n_kv, KQ_scale, cb, il, sinks, n_swa, kv_il,
                    k_view, v_view, swa_head, kv_idx);
        }
    }

    if (inp_out_ids) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
        cb(cur, "sa_get_rows", il);
        if (add_input) {
            input = ggml_get_rows(ctx0, input, inp_out_ids);
            cb(input, "sainp_get_rows", il);
        }
    }

    if (post_norm) {
        if (post_norm_eps > 0) {
            cur = ggml_fused_rms_norm(ctx0, cur, post_norm, post_norm_eps);
        } else {
            cur = llm_build_norm(ctx0, cur, hparams, post_norm, NULL, LLM_NORM_RMS, cb, il);
        }
        cb(cur, "sa_normed", il);
    }

    if (add_input) {
        cb(cur, "attn_out", il);
        cur = ggml_add(ctx0, cur, input);
    }

    return cur;
}

int32_t llama_model_n_nextn_layer(const llama_model * model) {
    return model ? model->hparams.nextn_predict_layers : 0;
}

ggml_cgraph * llm_build_context::new_graph_custom() {
    int max_nodes = lctx.max_nodes(n_tokens, n_kv);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx0, max_nodes, false);
    lctx.cvec.graph = gf;
    return gf;
}

// Split mode graph: add this device's copy of the direction (shared one as fallback),
// for builders that rebuild the residual per device.
ggml_tensor * llama_control_vector::apply_to_device(ggml_context * ctx, ggml_tensor * cur, int il, int id) const {
    ggml_tensor * layer_dir = tensor_for(il);
    if (layer_dir == nullptr) {
        return cur;
    }
    if ((size_t) il < dev_tensors.size() && id >= 0 && id < (int) dev_tensors[il].size() && dev_tensors[il][id]) {
        layer_dir = dev_tensors[il][id];
    }
    return ggml_add(ctx, cur, layer_dir);
}

// Reduce is a sum: adding the direction to one device's partial before it
// steers every device's result, avoiding a post-reduce cross-device copy.
ggml_tensor * llama_control_vector::apply_to_reduce(ggml_context * ctx, ggml_tensor * cur, int il) const {
    if (!graph || cur->op != GGML_OP_REDUCE || cur->op_params[3] == 1 || (size_t) il >= dev_tensors.size() ||
        graph->n_nodes == 0 || graph->nodes[graph->n_nodes - 1] != cur) {
        return nullptr;
    }
    const int n = cur->op_params[1];
    for (int k = 0; k < n; ++k) {
        ggml_tensor * src = cur->src[k];
        // skip the reduce's own storage, and devices that only receive a copy of the result
        if (!src || src == cur->view_src || (cur->op_params[4] & (1u << k)) ||
            k >= (int) dev_tensors[il].size() || !dev_tensors[il][k]) {
            continue;
        }
        if (src->type != GGML_TYPE_F32 && src->type != GGML_TYPE_F16 && src->type != GGML_TYPE_BF16) {
            return nullptr; // reduce type without CUDA add support for an f32 direction
        }
        ggml_tensor * steered = ggml_add(ctx, src, dev_tensors[il][k]);
        // the reduce is already the last graph node: put the add in front of it
        graph->n_nodes--;
        ggml_build_forward_expand(graph, steered);
        graph->nodes[graph->n_nodes++] = cur;
        cur->src[k] = steered;
        return cur;
    }
    return nullptr;
}
