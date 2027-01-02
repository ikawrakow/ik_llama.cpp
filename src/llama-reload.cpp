#include "llama-reload-info.h"
#include "llama-model.h"
#include "llama-model-loader.h"

#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif

#include <map>
#include <fstream>
#include <algorithm>
#include <vector>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <cctype>
#include <mutex>
#include <limits.h>
#include <dirent.h>

static std::mutex g_reload_mutex;
static thread_local bool t_in_reload_op = false;

struct reload_op_guard {
    reload_op_guard()  { t_in_reload_op = true;  }
    ~reload_op_guard() { t_in_reload_op = false; }
};



// ------------------------------------------------------------------
// Debug helpers
// ------------------------------------------------------------------
static void log_tensor_state(const char * ctx, struct ggml_tensor * t) {
#ifndef NDEBUG
    if (!t) {
        LLAMA_LOG_DEBUG("%s: tensor=NULL\n", ctx);
        return;
    }
    const char * buft_name = "null";
    if (t->buffer) {
        auto buft = ggml_backend_buffer_get_type(t->buffer);
        if (buft) buft_name = ggml_backend_buft_name(buft);
    }
    LLAMA_LOG_DEBUG("%s: tensor='%s' type=%s ne={%ld,%ld,%ld,%ld} nb={%zu,%zu,%zu,%zu} "
                    "buffer=%p data=%p extra=%p buft=%s\n",
        ctx, t->name, ggml_type_name(t->type),
        (long)t->ne[0], (long)t->ne[1], (long)t->ne[2], (long)t->ne[3],
        t->nb[0], t->nb[1], t->nb[2], t->nb[3],
        (void*)t->buffer, t->data, (void*)t->extra, buft_name);
#else
    (void)ctx;
    (void)t;
#endif
}

static void log_split_state(const char * ctx, struct ggml_tensor * t) {
#ifndef NDEBUG
    if (!t || !t->extra) {
        LLAMA_LOG_DEBUG("%s: no splits (extra=%p)\n", ctx, (void*)(t ? t->extra : nullptr));
        return;
    }
    auto extra = (ggml_split_tensor_t *)t->extra;
    LLAMA_LOG_DEBUG("%s: tensor='%s' n_device=%d split_dim=%d\n",
            ctx, t->name, extra->n_device, extra->split_dim);
    for (int i = 0; i < extra->n_device; ++i) {
        if (!extra->splits[i]) {
            LLAMA_LOG_DEBUG("%s:   split[%d]=NULL\n", ctx, i);
            continue;
        }
        const char * split_buft_name = "null";
        if (extra->splits[i]->buffer) {
            auto buft = ggml_backend_buffer_get_type(extra->splits[i]->buffer);
            if (buft) split_buft_name = ggml_backend_buft_name(buft);
        }
        LLAMA_LOG_DEBUG("%s:   split[%d] type=%s ne={%ld,%ld,%ld,%ld} nb={%zu,%zu,%zu,%zu} "
                        "buffer=%p data=%p buft=%s\n",
            ctx, i, ggml_type_name(extra->splits[i]->type),
            (long)extra->splits[i]->ne[0], (long)extra->splits[i]->ne[1],
            (long)extra->splits[i]->ne[2], (long)extra->splits[i]->ne[3],
            extra->splits[i]->nb[0], extra->splits[i]->nb[1],
            extra->splits[i]->nb[2], extra->splits[i]->nb[3],
            (void*)extra->splits[i]->buffer, extra->splits[i]->data, split_buft_name);
    }
#else
    (void)ctx;
    (void)t;
#endif
}

// ------------------------------------------------------------------
// GGUF header parser (reuses llama.cpp / ggml GGUF loader)
// ------------------------------------------------------------------
static bool gguf_find_tensor_meta(const char * path, const char * target_name,
                                  size_t & out_offset, size_t & out_nbytes,
                                  ggml_type & out_type,
                                  int64_t out_ne[GGML_MAX_DIMS])
{
    struct ggml_context * ctx = nullptr;
    struct gguf_init_params params = {
        /*.no_alloc = */ true,
        /*.ctx      = */ &ctx,
    };
    struct gguf_context * gguf = gguf_init_from_file(path, params);
    if (!gguf) {
        return false;
    }
    const int idx = gguf_find_tensor(gguf, target_name);
    if (idx < 0) {
        ggml_free(ctx);
        gguf_free(gguf);
        return false;
    }
    struct ggml_tensor * tensor = ggml_get_tensor(ctx, target_name);
    if (!tensor) {
        ggml_free(ctx);
        gguf_free(gguf);
        return false;
    }

    out_offset = gguf_get_data_offset(gguf) + gguf_get_tensor_offset(gguf, idx);
    out_nbytes = ggml_nbytes(tensor);
    out_type   = tensor->type;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        out_ne[i] = tensor->ne[i];
    }

    ggml_free(ctx);
    gguf_free(gguf);
    return true;
}

// ------------------------------------------------------------------
// Buffer census helper
// ------------------------------------------------------------------
static size_t count_buffer_users(
        const std::vector<std::pair<std::string, struct ggml_tensor *>> & tensors_by_name,
        ggml_backend_buffer_t buf)
{
    if (!buf) return 0;
    size_t n = 0;
    for (auto & p : tensors_by_name) {
        if (p.second->buffer == buf) ++n;
    }
    return n;
}

static bool is_original_snapshot_buffer(llama_model & model, ggml_backend_buffer_t buf) {
    if (!buf) return false;
    if (!model.reload) return false;
    for (const auto & kv : model.reload->tensor_reload_sources) {
        const auto & src = kv.second;
        if (buf == src.original_buffer) return true;
        for (const auto & os : src.original_splits) {
            if (buf == os.buffer) return true;
        }
    }
    return false;
}

// ------------------------------------------------------------------
// Guard: tensors that were transformed, merged or fused at load time cannot
// be hot-swapped by writing raw file bytes over them - the compute graph
// either consumes transformed data (so raw bytes would be WRONG) or consumes
// something else entirely (so the swap would be silently ineffective).
// Refuse loudly so external drivers can quarantine the attempt.
// ------------------------------------------------------------------
static const char * hotswap_unsupported_reason(const llama_model & model, const char * name, const struct ggml_tensor * tensor) {
    if (tensor->view_src) {
        // -mqkv / -muge merge wq/wk/wv (or ffn_gate/up_exps) into one parent
        // tensor consumed by the graph; the parent may additionally be
        // re-interleaved per expert at context creation, so writing raw bytes
        // through the view offset can corrupt the merged layout
        return "it is a view into a merged tensor (e.g. -mqkv / -muge)";
    }
    std::string n(name);
    if (model.khad_pretransformed &&
        (n.find(".attn_k_b.weight")  != std::string::npos ||
         n.find(".attn_v_b.weight")  != std::string::npos ||
         n.find(".attn_kv_b.weight") != std::string::npos)) {
        // llm_apply_khad_pretransform folded the 64-block Hadamard into
        // wv_b/wk_b_pp in place and the graph permanently skips the runtime
        // un-Hadamard; raw file bytes would produce garbage attention output
        return "the Hadamard transform was folded into the MLA weights at load time (khad)";
    }
    if (n.find(".ffn_gate_inp_s.") != std::string::npos) {
        // llm_scale_gate_inp_s scales this tensor in place at load time
        return "it was scaled in place at load time (llm_scale_gate_inp_s)";
    }
    if (model.arch == LLM_ARCH_DORY &&
        (n.find(".attn_qk_scale.")   != std::string::npos ||
         n.find(".attn_gate_scale.") != std::string::npos ||
         n.find(".residual_alpha.")  != std::string::npos ||
         n.find("output_scale.")     != std::string::npos)) {
        // llm_fold_dory_scales folded the constant nGPT rescales into these at
        // load time; raw file bytes would be unscaled and wrong
        return "the constant nGPT rescale was folded into it at load time (llm_fold_dory_scales)";
    }
    if (model.arch == LLM_ARCH_BITNET && n.size() > 6 && n.compare(n.size() - 6, 6, ".scale") == 0) {
        // the scalar was copied into the paired weight's op_params at load
        // time and the graph reads it from there
        return "its value was fused into the paired weight's op_params at load time (BitNet)";
    }
    if (model.arch == LLM_ARCH_OPENPANGU &&
        (n.find("param_sink") != std::string::npos || n.find(".attn_kv_a_norm.") != std::string::npos)) {
        // llm_prepare_openpangu_param_sinks derives sink tensors from these
        // at load time; the derived tensors would not be refreshed
        return "it feeds load-time-derived parameter sink tensors (OpenPangu)";
    }
    return nullptr;
}

// ------------------------------------------------------------------
// mmap guard: tensors whose data lives inside a (read-only) file mapping
// must not be written to in place
// ------------------------------------------------------------------
static bool tensor_data_in_mmap(const llama_model & model, const void * data) {
    if (!data) return false;
    for (const auto & mapping : model.mappings) {
        if (!mapping) continue;
        const char * base = (const char *) mapping->addr();
        if ((const char *) data >= base && (const char *) data < base + mapping->size()) {
            return true;
        }
    }
    return false;
}

// ------------------------------------------------------------------
// Final size estimator
// ------------------------------------------------------------------
static size_t llama_model_compute_final_nbytes(struct ggml_tensor * tensor, ggml_type new_type) {
    if (new_type == tensor->type) {
        return ggml_nbytes(tensor);
    }
    return ggml_row_size(new_type, tensor->ne[0]) * ggml_nrows(tensor);
}

// ------------------------------------------------------------------
// Fallback allocator
// ------------------------------------------------------------------
static ggml_backend_buffer_t alloc_buffer_fallback(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, size);
    if (buf) {
        LLAMA_LOG_DEBUG("%s: allocated %zu bytes on backend '%s'\n",
                __func__, size, ggml_backend_buft_name(buft));
        return buf;
    }

    auto cpu_buft = ggml_backend_cpu_buffer_type();
    if (buft == cpu_buft) {
        LLAMA_LOG_WARN("%s: CPU alloc failed (%zu bytes)\n", __func__, size);
        return nullptr;
    }

    LLAMA_LOG_WARN("%s: backend alloc failed (%zu bytes on '%s'), trying CPU fallback\n",
            __func__, size, ggml_backend_buft_name(buft));

    buf = ggml_backend_buft_alloc_buffer(cpu_buft, size);
    if (!buf) {
        LLAMA_LOG_WARN("%s: CPU fallback alloc failed (%zu bytes)\n", __func__, size);
        return nullptr;
    }
    LLAMA_LOG_DEBUG("%s: allocated %zu bytes on CPU fallback\n", __func__, size);
    return buf;
}

// ------------------------------------------------------------------
// MoE sibling resync
// ------------------------------------------------------------------
// MoE layers have three weight tensors per block: gate, up, down.
// The CUDA split backend distributes each tensor across GPUs by splitting
// one dimension (usually dim 0 or 1). Split boundaries must be multiples
// of the quantization block size (e.g. 256 for IQ1_KT). If the reference
// tensor changes quantization type, its block size changes, which changes
// the valid split boundaries. ALL siblings in the same layer MUST adopt
// the SAME per-device split dimensions, otherwise the backend dispatches
// rows to the wrong devices and corrupts inference.
//
// When the reference tensor is back on its original snapshot, siblings
// can simply be reattached to their original snapshots too -- no data
// movement or allocation is required.
// ------------------------------------------------------------------


// ------------------------------------------------------------------
// Sibling name registration
// ------------------------------------------------------------------
static void populate_moe_siblings(const char * name, tensor_reload_source & src) {
    LLAMA_LOG_DEBUG("%s: name='%s'\n", __func__, name);

    static const char * suffixes[] = {
        ".ffn_down_exps.weight",
        ".ffn_up_exps.weight",
        ".ffn_gate_exps.weight",
    };
    std::string n(name);
    for (const char * sfx : suffixes) {
        size_t pos = n.find(sfx);
        if (pos == std::string::npos) continue;
        std::string base = n.substr(0, pos);
        for (const char * other : suffixes) {
            if (strcmp(other, sfx) != 0) {
                src.sibling_names.push_back(base + other);
                LLAMA_LOG_DEBUG("%s: registered sibling '%s' for '%s'\n",
                        __func__, (base + other).c_str(), name);
            }
        }
        return;
    }
    LLAMA_LOG_DEBUG("%s: '%s' no MoE suffix matched\n", __func__, name);
}

// ------------------------------------------------------------------
// Snapshot helper
// ------------------------------------------------------------------
static void reload_fp8_input_scale(ggml_tensor * tensor, const tensor_reload_source & src, bool fp8_w8a8) {
    const bool is_fp8 = tensor->type == GGML_TYPE_F8_E4M3_KS || tensor->type == GGML_TYPE_F8_E4M3_B128;
    const bool restore = src.original_type == tensor->type && (is_fp8 || tensor->type == GGML_TYPE_NVFP4_KS);
    ggml_set_input_scale(tensor, restore ? src.original_input_scale : is_fp8 && fp8_w8a8 ? -1.0f : 0.0f);
}

static void snapshot_tensor_source(struct ggml_tensor * tensor,
                                   tensor_reload_source & src)
{
    if (!tensor || src.original_buffer != nullptr) return;

    src.original_buffer = tensor->buffer;
    src.original_data   = tensor->data;
    src.original_nbytes = ggml_nbytes(tensor);
    src.original_type   = tensor->type;
    src.original_input_scale = ggml_get_input_scale(tensor);
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        src.original_ne[i] = tensor->ne[i];
        src.original_nb[i] = tensor->nb[i];
    }
    auto extra = (ggml_split_tensor_t *)tensor->extra;
    if (extra) {
        src.original_extra = extra;
        src.original_splits.clear();
        for (int i = 0; i < extra->n_device; ++i) {
            tensor_reload_source::split_info si;
            if (extra->splits[i]) {
                for (int j = 0; j < GGML_MAX_DIMS; ++j) {
                    si.ne[j] = extra->splits[i]->ne[j];
                    si.nb[j] = extra->splits[i]->nb[j];
                }
                si.data   = extra->splits[i]->data;
                si.buffer = extra->splits[i]->buffer;
                si.tensor = extra->splits[i];
            }
            src.original_splits.push_back(si);
        }
    }
    populate_moe_siblings(ggml_get_name(tensor), src);
    src.state = tensor_reload_source::reload_state::ON_ORIGINAL;
    log_tensor_state("snapshot_tensor_source", tensor);
}

// ------------------------------------------------------------------
// Constructor
// ------------------------------------------------------------------
reload_info::reload_info(const llama_model_loader & ml) : fp8_w8a8(ml.fp8_w8a8) {
    if (ml.repack_tensors) {
        // -rtr repacks host tensors in place (type changes to the interleaved
        // _R4/_R8/_R16 variants); a later restore writes the plain file type,
        // which is mathematically equivalent for lossless repacks but cannot
        // reproduce the repacked state (and F16 -> BF16_R16 is lossy)
        LLAMA_LOG_WARN("hotswap: run-time repacking (-rtr) is enabled; restored tensors cannot reproduce the repacked state and results may be inconsistent\n");
    }
    for (const auto & w : ml.weights) {
        if (!w.tensor || w.idx >= (int)ml.files.size()) continue;

        struct stat st;
        if (stat(ml.files[w.idx]->get_path().c_str(), &st) != 0) continue;

        tensor_reload_source src;
        src.path          = ml.files[w.idx]->get_path();
        src.original_path = src.path;
        src.current_path  = src.path;
        src.data_offset = w.offs;
        src.nbytes      = ggml_nbytes(w.tensor);
        src.last_mtime  = st.st_mtime;
#ifdef __linux__
        src.last_mtime_ns = st.st_mtim.tv_nsec;
#endif
        tensor_reload_sources[ggml_get_name(w.tensor)] = std::move(src);
    }
}

// ------------------------------------------------------------------
// Eager snapshot
// ------------------------------------------------------------------
void reload_info::snapshot_all_reload_tensors(llama_model & model) {
    if (this->reload_snapshots_done.exchange(true)) return;

    LLAMA_LOG_INFO("%s: eager snapshot of all reload tensors + siblings\n", __func__);

    for (auto & kv : tensor_reload_sources) {
        struct ggml_tensor * tensor = nullptr;
        for (auto & p : model.tensors_by_name) {
            if (p.first == kv.first) { tensor = p.second; break; }
        }
        if (!tensor) continue;
        snapshot_tensor_source(tensor, kv.second);
    }

    for (auto & kv : tensor_reload_sources) {
        auto & src = kv.second;
        for (const auto & sib_name : src.sibling_names) {
            auto it = this->tensor_reload_sources.find(sib_name);
            if (it == this->tensor_reload_sources.end()) continue;
            if (it->second.original_buffer != nullptr) continue;

            struct ggml_tensor * sib = nullptr;
            for (auto & p : model.tensors_by_name) {
                if (p.first == sib_name) { sib = p.second; break; }
            }
            if (!sib) continue;
            snapshot_tensor_source(sib, it->second);
        }
    }
}

// ------------------------------------------------------------------
// Re-attachment helper
// ------------------------------------------------------------------
static bool reattach_split_tensor_to_shared(llama_model & model, const char * name) {
    auto it = model.reload->tensor_reload_sources.find(name);
    if (it == model.reload->tensor_reload_sources.end()) return false;
    auto & src = it->second;

    if (!src.original_buffer) return false;

    struct ggml_tensor * tensor = nullptr;
    for (auto & p : model.tensors_by_name) {
        if (p.first == name) { tensor = p.second; break; }
    }
    if (!tensor) return false;
    if (tensor->buffer == src.original_buffer) {
        log_tensor_state("reattach_split_tensor_to_shared", tensor);
        src.state = tensor_reload_source::reload_state::ON_ORIGINAL;
        return true;
    }

    if (tensor->buffer && src.state != tensor_reload_source::reload_state::ON_ORIGINAL) {
        ggml_backend_buffer_free(tensor->buffer);
    }
    tensor->buffer = nullptr;
    tensor->data   = nullptr;

    tensor->buffer = src.original_buffer;
    tensor->data   = src.original_data;
    tensor->type   = src.original_type;
    reload_fp8_input_scale(tensor, src, model.reload->fp8_w8a8);
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        tensor->ne[i] = src.original_ne[i];
        tensor->nb[i] = src.original_nb[i];
    }

    if (src.original_extra) {
        tensor->extra = src.original_extra;
        auto extra = (ggml_split_tensor_t *)tensor->extra;
        for (int i = 0; i < extra->n_device && i < (int)src.original_splits.size(); ++i) {
            auto & os = src.original_splits[i];
            if (!extra->splits[i] && os.tensor) {
                extra->splits[i] = os.tensor;
            }
            if (extra->splits[i]) {
                if (extra->splits[i]->buffer && extra->splits[i]->buffer != os.buffer &&
                    src.state != tensor_reload_source::reload_state::ON_ORIGINAL) {
                    ggml_backend_buffer_free(extra->splits[i]->buffer);
                }
                extra->splits[i]->data   = os.data;
                extra->splits[i]->buffer = os.buffer;
                extra->splits[i]->type   = src.original_type;
                reload_fp8_input_scale(extra->splits[i], src, model.reload->fp8_w8a8);
                for (int j = 0; j < GGML_MAX_DIMS; ++j) {
                    extra->splits[i]->ne[j] = os.ne[j];
                    extra->splits[i]->nb[j] = os.nb[j];
                }
            }
        }
    }

    src.state = tensor_reload_source::reload_state::ON_ORIGINAL;
    return true;
}

// ------------------------------------------------------------------
// MoE sibling resync
// ------------------------------------------------------------------
static void resync_moe_sibling_splits(
        llama_model & model,
        struct ggml_context * /*ctx_tmp*/,
        struct ggml_tensor * ref_tensor,
        const char * ref_name)
{
    std::string name_str(ref_name);
    std::string layer_prefix;
    std::vector<std::string> suffixes;

    if (name_str.find(".ffn_down_exps.weight") != std::string::npos) {
        layer_prefix = name_str.substr(0, name_str.find(".ffn_down_exps.weight"));
        suffixes = {".ffn_up_exps.weight", ".ffn_gate_exps.weight"};
    } else if (name_str.find(".ffn_up_exps.weight") != std::string::npos) {
        layer_prefix = name_str.substr(0, name_str.find(".ffn_up_exps.weight"));
        suffixes = {".ffn_down_exps.weight", ".ffn_gate_exps.weight"};
    } else if (name_str.find(".ffn_gate_exps.weight") != std::string::npos) {
        layer_prefix = name_str.substr(0, name_str.find(".ffn_gate_exps.weight"));
        suffixes = {".ffn_up_exps.weight", ".ffn_down_exps.weight"};
    } else {
        return;
    }

    auto ref_extra = (ggml_split_tensor_t *)ref_tensor->extra;
    if (!ref_extra) return;

    auto it_ref_src = model.reload->tensor_reload_sources.find(ref_name);
    if (it_ref_src != model.reload->tensor_reload_sources.end() && ref_tensor->buffer == it_ref_src->second.original_buffer) {
        for (const auto & suffix : suffixes) {
            reattach_split_tensor_to_shared(model, (layer_prefix + suffix).c_str());
        }
        return;
    }

    struct sibling_job {
        std::string name;
        struct ggml_tensor * tensor;
        ggml_split_tensor_t * extra;
        std::vector<char> host_buf;
        bool needs_resync = false;
    };
    std::vector<sibling_job> jobs;

    for (const auto & suffix : suffixes) {
        std::string sib_name = layer_prefix + suffix;
        struct ggml_tensor * sib = nullptr;
        for (auto & p : model.tensors_by_name) {
            if (p.first == sib_name) { sib = p.second; break; }
        }
        if (!sib || !sib->extra || sib == ref_tensor) continue;

        auto sib_extra = (ggml_split_tensor_t *)sib->extra;
        if (sib_extra->n_device != ref_extra->n_device) continue;

        int sib_dim = sib_extra->split_dim < 0 ? 0 : sib_extra->split_dim;
        int ref_dim = ref_extra->split_dim < 0 ? 0 : ref_extra->split_dim;

        bool need = false;
        for (int i = 0; i < ref_extra->n_device; ++i) {
            bool rh = ref_extra->splits[i] != nullptr;
            bool sh = sib_extra->splits[i] != nullptr;
            if (rh != sh) { need = true; break; }
            if (rh && sh && sib_extra->splits[i]->ne[sib_dim] != ref_extra->splits[i]->ne[ref_dim]) {
                need = true; break;
            }
        }
        if (!need) continue;

        size_t nbytes = ggml_nbytes(sib);
        std::vector<char> buf(nbytes);
        ggml_backend_tensor_get(sib, buf.data(), 0, nbytes);
        jobs.push_back({sib_name, sib, sib_extra, std::move(buf), true});
    }

    if (jobs.empty()) return;
    log_split_state("resync_moe_sibling_splits", ref_tensor);

    // Phase A: Detach / free old buffers, allocate new main handles
    for (auto & job : jobs) {
        auto sib = job.tensor;

        ggml_backend_buffer_type_t buft = sib->buffer
            ? ggml_backend_buffer_get_type(sib->buffer)
            : ggml_backend_cpu_buffer_type();

        auto it = model.reload->tensor_reload_sources.find(job.name);
        bool was_orig = (it != model.reload->tensor_reload_sources.end() && it->second.state == tensor_reload_source::reload_state::ON_ORIGINAL);

        if (sib->buffer) {
            if (!was_orig) ggml_backend_buffer_free(sib->buffer);
            sib->buffer = nullptr;
            sib->data   = nullptr;
        }

        size_t alloc_size = ggml_backend_buft_get_alloc_size(buft, sib);
        ggml_backend_buffer_t new_buf = alloc_buffer_fallback(buft, alloc_size);
        if (!new_buf) {
            job.needs_resync = false;
            continue;
        }
        sib->buffer = new_buf;
        sib->data   = (void*)0x1; // dummy; split backend uses extra->splits

        if (it != model.reload->tensor_reload_sources.end()) {
            it->second.state = tensor_reload_source::reload_state::DETACHED;
        }
    }

    // Phase B: Propagate dimensions & recompute strides
    for (auto & job : jobs) {
        if (!job.needs_resync) continue;
        auto sib = job.tensor;
        auto sib_extra = job.extra;

        for (int i = 0; i < ref_extra->n_device; ++i) {
            if (!ref_extra->splits[i]) {
                if (sib_extra->splits[i]) sib_extra->splits[i] = nullptr;
                continue;
            }
            if (!sib_extra->splits[i]) continue;
            sib_extra->splits[i]->ne[sib_extra->split_dim < 0 ? 0 : sib_extra->split_dim] =
                ref_extra->splits[i]->ne[ref_extra->split_dim < 0 ? 0 : ref_extra->split_dim];
        }

        int n_dims = 0;
        for (int i = GGML_MAX_DIMS - 1; i >= 0; --i) {
            if (sib->ne[i] != 1) { n_dims = i + 1; break; }
        }
        size_t ctx_size = ggml_tensor_overhead() * (sib_extra->n_device + 4);
        if (ctx_size < 16384) ctx_size = 16384;
        struct ggml_init_params p = { ctx_size, NULL, true };
        struct ggml_context * ctx = ggml_init(p);
        if (ctx) {
            for (int i = 0; i < sib_extra->n_device; ++i) {
                if (!sib_extra->splits[i]) continue;
                auto tmp = ggml_new_tensor(ctx, sib->type, n_dims, sib_extra->splits[i]->ne);
                if (tmp) {
                    for (int j = 0; j < GGML_MAX_DIMS; ++j) {
                        sib_extra->splits[i]->nb[j] = tmp->nb[j];
                    }
                }
            }
            ggml_free(ctx);
        }
    }

    // Phase C: Allocate GPU split buffers
    bool gpu_failed = false;
#ifdef GGML_USE_CUDA
    for (auto & job : jobs) {
        if (!job.needs_resync) continue;
        auto sib_extra = job.extra;

        for (int i = 0; i < sib_extra->n_device; ++i) {
            if (!sib_extra->splits[i]) continue;
            size_t need = ggml_nbytes(sib_extra->splits[i]);
            auto buft = ggml_backend_cuda_buffer_type(i);
            auto b = ggml_backend_buft_alloc_buffer(buft, need);
            if (!b) { gpu_failed = true; break; }
            sib_extra->splits[i]->buffer = b;
            sib_extra->splits[i]->data   = ggml_backend_buffer_get_base(b);
        }
        if (gpu_failed) break;
    }
#else
    // Without CUDA support, force CPU fallback for any resync jobs
    for (auto & job : jobs) {
        if (job.needs_resync) { gpu_failed = true; break; }
    }
#endif

    // Phase D: If any GPU alloc failed, move entire layer to CPU
    if (gpu_failed) {
        for (auto & job : jobs) {
            if (!job.needs_resync) continue;
            auto sib = job.tensor;
            auto sib_extra = job.extra;

            for (int i = 0; i < sib_extra->n_device; ++i) {
                if (sib_extra->splits[i] && sib_extra->splits[i]->buffer) {
                    auto it = model.reload->tensor_reload_sources.find(job.name);
                    bool is_orig = false;
                    if (it != model.reload->tensor_reload_sources.end() && i < (int)it->second.original_splits.size()) {
                        is_orig = (sib_extra->splits[i]->buffer == it->second.original_splits[i].buffer);
                    }
                    if (!is_orig) ggml_backend_buffer_free(sib_extra->splits[i]->buffer);
                    sib_extra->splits[i]->buffer = nullptr;
                    sib_extra->splits[i]->data   = nullptr;
                }
            }

            if (sib->buffer) {
                auto it = model.reload->tensor_reload_sources.find(job.name);
                bool is_orig = (it != model.reload->tensor_reload_sources.end() && it->second.state == tensor_reload_source::reload_state::ON_ORIGINAL);
                if (!is_orig) ggml_backend_buffer_free(sib->buffer);
                sib->buffer = nullptr;
                sib->data   = nullptr;
            }

            size_t need = ggml_nbytes(sib);
            auto cpu = alloc_buffer_fallback(ggml_backend_cpu_buffer_type(), need);
            if (cpu) {
                sib->buffer = cpu;
                sib->data   = ggml_backend_buffer_get_base(cpu);
                auto it = model.reload->tensor_reload_sources.find(job.name);
                if (it != model.reload->tensor_reload_sources.end()) it->second.state = tensor_reload_source::reload_state::FALLBACK_CPU;
            }
        }
    }

    // Phase E: Write data back
    for (auto & job : jobs) {
        if (!job.needs_resync) continue;
        ggml_backend_tensor_set(job.tensor, job.host_buf.data(), 0, job.host_buf.size());
    }
}

// ------------------------------------------------------------------
// reload_tensor_split_path
// ------------------------------------------------------------------
static bool reload_tensor_split_path(
        llama_model & model,
        struct ggml_tensor * tensor,
        tensor_reload_source & src,
        const std::vector<char> & host_buf,
        ggml_type curr_type,
        bool returning_to_original,
        ggml_backend_buffer_t old_buf)
{
    (void)curr_type;
    const char * name = ggml_get_name(tensor);

    if (returning_to_original) {
        if (old_buf && src.state != tensor_reload_source::reload_state::ON_ORIGINAL && old_buf != src.original_buffer) {
            ggml_backend_buffer_free(old_buf);
        }
        tensor->buffer = nullptr;
        tensor->data   = nullptr;

        if (!reattach_split_tensor_to_shared(model, name)) return false;
        for (const auto & sib : src.sibling_names) {
            reattach_split_tensor_to_shared(model, sib.c_str());
        }
        // Refresh the data from the current file bytes: the file changed on
        // disk even though its dtype matches the original snapshot. For a
        // restored original file this copies identical bytes; for a same-dtype
        // swap it loads the real new data instead of keeping stale weights.
        if (!host_buf.empty()) {
            if (tensor_data_in_mmap(model, tensor->data)) {
                LLAMA_LOG_WARN("%s: tensor '%s' is mmap-backed; skipping in-place data refresh\n", __func__, name);
            } else {
                ggml_backend_tensor_set(tensor, host_buf.data(), 0, host_buf.size());
            }
        }
        return true;
    }

    ggml_backend_buffer_type_t buft = old_buf
        ? ggml_backend_buffer_get_type(old_buf)
        : ggml_backend_cpu_buffer_type();

    if (old_buf && src.state != tensor_reload_source::reload_state::ON_ORIGINAL) {
        ggml_backend_buffer_free(old_buf);
    }
    tensor->buffer = nullptr;
    tensor->data   = nullptr;

    size_t alloc_size = ggml_backend_buft_get_alloc_size(buft, tensor);
    ggml_backend_buffer_t new_buf = alloc_buffer_fallback(buft, alloc_size);
    if (!new_buf) return false;

    ggml_backend_tensor_alloc(new_buf, tensor, ggml_backend_buffer_get_base(new_buf));
    //ggml_backend_buffer_init_tensor(tensor->buffer, tensor);

    ggml_backend_tensor_set(tensor, host_buf.data(), 0, host_buf.size());
    log_tensor_state("reload_tensor_split_path", tensor);
    if (tensor->extra) resync_moe_sibling_splits(model, nullptr, tensor, name);

    src.state = tensor_reload_source::reload_state::DETACHED;
    return true;
}

// ------------------------------------------------------------------
// reload_tensor_non_split_path
// ------------------------------------------------------------------
static bool reload_tensor_non_split_path(
        llama_model & model,
        struct ggml_tensor * tensor,
        tensor_reload_source & src,
        const std::vector<char> & host_buf,
        ggml_type curr_type,
        bool returning_to_original,
        ggml_backend_buffer_t old_buf)
{
    (void)curr_type;
#ifndef NDEBUG
    const char * name = ggml_get_name(tensor);
#endif

    if (returning_to_original) {
        if (old_buf && src.state != tensor_reload_source::reload_state::ON_ORIGINAL && old_buf != src.original_buffer) {
            ggml_backend_buffer_free(old_buf);
        }
        if (!src.original_buffer) {
            // The original snapshot buffer was freed (e.g. by an OOM swap);
            // reload the original data from the saved original file into a new
            // private buffer.
            ggml_backend_buffer_type_t buft = old_buf
                ? ggml_backend_buffer_get_type(old_buf)
                : ggml_backend_cpu_buffer_type();
            tensor->type = src.original_type;
            reload_fp8_input_scale(tensor, src, model.reload->fp8_w8a8);
            for (int i = 0; i < GGML_MAX_DIMS; ++i) {
                tensor->ne[i] = src.original_ne[i];
                tensor->nb[i] = src.original_nb[i];
            }
            size_t alloc_size = ggml_backend_buft_get_alloc_size(buft, tensor);
            ggml_backend_buffer_t new_buf = alloc_buffer_fallback(buft, alloc_size);
            if (!new_buf) return false;
            ggml_backend_tensor_alloc(new_buf, tensor, ggml_backend_buffer_get_base(new_buf));
            ggml_backend_buffer_set_usage(new_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            model.bufs.push_back(new_buf);
            if (!host_buf.empty()) {
                ggml_backend_tensor_set(tensor, host_buf.data(), 0, host_buf.size());
            }
            src.original_buffer = new_buf;
            src.original_data   = tensor->data;
            src.current_path    = src.path;
            src.state = tensor_reload_source::reload_state::DETACHED;
            return true;
        }
        tensor->buffer = src.original_buffer;
        tensor->data   = src.original_data;
        tensor->type   = src.original_type;
        reload_fp8_input_scale(tensor, src, model.reload->fp8_w8a8);
        for (int i = 0; i < GGML_MAX_DIMS; ++i) {
            tensor->ne[i] = src.original_ne[i];
            tensor->nb[i] = src.original_nb[i];
        }
        // Refresh the data from the current file bytes: the file changed on
        // disk even though its dtype matches the original snapshot. For a
        // restored original file this copies identical bytes; for a same-dtype
        // swap it loads the real new data instead of keeping stale weights.
        if (!host_buf.empty()) {
            if (tensor_data_in_mmap(model, tensor->data)) {
                LLAMA_LOG_WARN("%s: tensor '%s' is mmap-backed; skipping in-place data refresh\n", __func__, ggml_get_name(tensor));
            } else {
                ggml_backend_tensor_set(tensor, host_buf.data(), 0, host_buf.size());
            }
        }
        src.state = tensor_reload_source::reload_state::ON_ORIGINAL;
        return true;
    }

    ggml_backend_buffer_type_t buft = old_buf
        ? ggml_backend_buffer_get_type(old_buf)
        : ggml_backend_cpu_buffer_type();

    if (old_buf && src.state != tensor_reload_source::reload_state::ON_ORIGINAL) {
        ggml_backend_buffer_free(old_buf);
        if (old_buf == src.original_buffer) {
            src.original_buffer = nullptr;
            src.original_data   = nullptr;
        }
#ifndef NDEBUG
    } else if (old_buf) {
        LLAMA_LOG_DEBUG("detaching from original snapshot buffer %p for '%s'\n", (void*)old_buf, name);
#endif
    }
    tensor->buffer = nullptr;
    tensor->data   = nullptr;

    size_t alloc_size = ggml_backend_buft_get_alloc_size(buft, tensor);
    ggml_backend_buffer_t new_buf = alloc_buffer_fallback(buft, alloc_size);
    if (!new_buf) return false;

    ggml_backend_tensor_alloc(new_buf, tensor, ggml_backend_buffer_get_base(new_buf));
    ggml_backend_tensor_set(tensor, host_buf.data(), 0, host_buf.size());

    src.current_path = src.path;
    src.state = tensor_reload_source::reload_state::DETACHED;
    return true;
}

// ------------------------------------------------------------------
// apply_tensor_type_change
// ------------------------------------------------------------------
static bool apply_tensor_type_change(
        llama_model & model,
        struct ggml_tensor * tensor,
        tensor_reload_source & src,
        ggml_type curr_type)
{
#ifndef NDEBUG
    const char * name = ggml_get_name(tensor);
    (void)name;
#endif
    tensor->type = curr_type;
    reload_fp8_input_scale(tensor, src, model.reload->fp8_w8a8);

    int n_dims = 0;
    for (int i = GGML_MAX_DIMS - 1; i >= 0; --i) {
        if (tensor->ne[i] != 1) { n_dims = i + 1; break; }
    }

    size_t ctx_size = ggml_tensor_overhead() * (1 + (tensor->extra ? ((ggml_split_tensor_t*)tensor->extra)->n_device : 0))
                    + ggml_graph_overhead_custom(1, false);
    struct ggml_init_params p = { ctx_size, NULL, true };
    struct ggml_context * ctx = ggml_init(p);
    if (!ctx) return false;

    auto tmp = ggml_new_tensor(ctx, curr_type, n_dims, tensor->ne);
    if (!tmp) { ggml_free(ctx); return false; }
    for (int i = 0; i < GGML_MAX_DIMS; ++i) tensor->nb[i] = tmp->nb[i];

    if (tensor->extra) {
        auto extra = (ggml_split_tensor_t *)tensor->extra;
        auto tt = ggml_internal_get_type_traits(curr_type);

        if (tt.blck_size > 1 && extra->split_dim == 0) {
            int64_t bs = tt.blck_size;
            int n = extra->n_device;
            std::vector<int64_t> bounds(n, 0);
            int64_t acc = 0;
            for (int i = 0; i < n; ++i) {
                if (extra->splits[i]) acc += extra->splits[i]->ne[0];
                bounds[i] = acc;
            }
            for (int i = 0; i < n - 1; ++i) {
                if (bounds[i] > 0) {
                    bounds[i] = ((bounds[i] + bs - 1) / bs) * bs;
                }
            }
            bounds[n - 1] = tensor->ne[0];
            for (int i = 1; i < n; ++i) {
                if (bounds[i] < bounds[i - 1]) bounds[i] = bounds[i - 1];
            }
            int64_t prev = 0;
            for (int i = 0; i < n; ++i) {
                if (extra->splits[i]) {
                    int64_t ne0 = bounds[i] - prev;
                    if (ne0 <= 0) {
                        extra->splits[i] = nullptr;
                    } else {
                        extra->splits[i]->ne[0] = ne0;
                    }
                }
                prev = bounds[i];
            }
        }

        for (int i = 0; i < extra->n_device; ++i) {
            auto split = extra->splits[i];
            if (!split) continue;
            split->type = curr_type;
            reload_fp8_input_scale(split, src, model.reload->fp8_w8a8);
            auto t = ggml_new_tensor(ctx, curr_type, n_dims, split->ne);
            if (t) {
                for (int j = 0; j < GGML_MAX_DIMS; ++j) split->nb[j] = t->nb[j];
            }
        }

        int64_t sum = 0;
        for (int i = 0; i < extra->n_device; ++i) {
            if (extra->splits[i]) sum += extra->splits[i]->ne[0];
        }
        GGML_ASSERT(sum == tensor->ne[0]);
    }

    ggml_free(ctx);
    return true;
}

// ------------------------------------------------------------------
// reload_tensor
// ------------------------------------------------------------------
bool reload_info::reload_tensor(const char * name, llama_model & model) {
    auto it = tensor_reload_sources.find(name);
    if (it == tensor_reload_sources.end()) return false;
    auto & src = it->second;

    struct stat st;
    if (stat(src.path.c_str(), &st) != 0) return false;

    bool changed = (st.st_mtime != src.last_mtime);
#ifdef __linux__
    changed = changed || (st.st_mtim.tv_nsec != src.last_mtime_ns);
#endif
    if (!changed) return false;

    size_t off = 0, file_nbytes = 0;
    ggml_type curr_type = GGML_TYPE_COUNT;
    int64_t file_ne[GGML_MAX_DIMS];
    if (!gguf_find_tensor_meta(src.path.c_str(), name, off, file_nbytes, curr_type, file_ne)) return false;

    std::ifstream file(src.path, std::ios::binary);
    if (!file) return false;
    file.seekg((std::streamoff)off);
    if (!file) return false;

    struct ggml_tensor * tensor = nullptr;
    for (auto & p : model.tensors_by_name) {
        if (p.first == name) { tensor = p.second; break; }
    }
    if (!tensor || !src.original_buffer) return false;

    // Refuse to swap if the on-disk shape differs from the model tensor
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (tensor->ne[i] != file_ne[i]) {
            LLAMA_LOG_INFO("reload_tensor: dimension mismatch for '%s': model ne[%d]=%ld, file ne[%d]=%ld — refusing swap\n",
                           name, i, (long)tensor->ne[i], i, (long)file_ne[i]);
            return false;
        }
    }

    // Refuse tensors that were transformed/merged/fused at load time
    if (const char * reason = hotswap_unsupported_reason(model, name, tensor)) {
        LLAMA_LOG_WARN("hotswap: tensor '%s' cannot be hot-swapped: %s; skipping\n", name, reason);
        return false;
    }
    if (curr_type == GGML_TYPE_NVFP4) {
        LLAMA_LOG_WARN("hotswap: tensor '%s' cannot be hot-swapped: the file stores it as NVFP4 (type 40), which is converted only at load time; skipping\n", name);
        return false;
    }

    if (curr_type == GGML_TYPE_F8_E4M3) {
        LLAMA_LOG_WARN("hotswap: tensor '%s' cannot be hot-swapped: the file stores it as F8_E4M3 (type 43), which is converted only at load time; skipping\n", name);
        return false;
    }

    ggml_backend_buffer_t old_buf = tensor->buffer;
    bool returning = (curr_type == src.original_type);

    // Row views of a merged weight pair keep the storage and type of the original tensor
    if (!returning) {
        for (auto & p : model.tensors_by_name) {
            if (p.second->view_src == tensor) {
                LLAMA_LOG_WARN("hotswap: tensor '%s' cannot change type: view '%s' uses its storage; skipping\n", name, p.first.c_str());
                return false;
            }
        }
    }

    // A same-dtype swap reattaches the original buffer and refreshes its data;
    // that is impossible when the original data lives inside a read-only file
    // mapping, so refuse instead of silently keeping the old weights
    if (returning && tensor_data_in_mmap(model, src.original_data)) {
        LLAMA_LOG_WARN("hotswap: tensor '%s' cannot be hot-swapped: its original data is mmap-backed (read-only); skipping\n", name);
        return false;
    }
    if (returning && model.defer_ple_copies && ggml_backend_buffer_is_host(src.original_buffer)) {
        LLAMA_LOG_WARN("hotswap: tensor '%s' cannot be hot-swapped: --defer-ple copied it out of a file mapping; skipping\n", name);
        return false;
    }

    std::vector<char> host_buf;
    if (!returning) {
        if (curr_type != tensor->type) {
            if (!apply_tensor_type_change(model, tensor, src, curr_type)) return false;
        }
        size_t need = ggml_nbytes(tensor);
        if (file_nbytes < need) return false;
        host_buf.resize(need);
        file.read(host_buf.data(), (std::streamsize)need);
        if (!file || (size_t)file.gcount() != need) return false;
    } else {
        // The on-disk dtype matches the original snapshot, but the bytes may
        // still differ (the file did change on disk, e.g. a same-dtype tensor
        // quantized with a different imatrix). Read them so the returning path
        // can refresh the tensor data after reattaching the original buffers.
        size_t need = src.original_nbytes;
        if (file_nbytes < need) return false;
        host_buf.resize(need);
        file.read(host_buf.data(), (std::streamsize)need);
        if (!file || (size_t)file.gcount() != need) return false;
    }

    bool ok = false;
    if (tensor->extra) {
        ok = reload_tensor_split_path(model, tensor, src, host_buf, curr_type, returning, old_buf);
    } else {
        ok = reload_tensor_non_split_path(model, tensor, src, host_buf, curr_type, returning, old_buf);
    }

    if (ok) {
        // Some tensors are physically DUPLICATED at load time under the same
        // name (tied lm_head copy of token_embd, per-layer rope_freqs /
        // rope_factors copies, expert-bias *_dup copies): propagate the new
        // data to every other instance, or fail loudly when that is
        // impossible so external drivers can quarantine the result.
        for (auto & p : model.tensors_by_name) {
            if (p.second == tensor || p.first != name) continue;
            auto dup = p.second;
            bool same_meta = dup && dup->type == tensor->type;
            for (int i = 0; i < GGML_MAX_DIMS && same_meta; ++i) {
                same_meta = dup->ne[i] == tensor->ne[i];
            }
            if (same_meta && !dup->view_src && dup->buffer && !host_buf.empty() &&
                !tensor_data_in_mmap(model, dup->data)) {
                ggml_backend_tensor_set(dup, host_buf.data(), 0, host_buf.size());
                LLAMA_LOG_INFO("hotswap: propagated reloaded data to a duplicate instance of '%s'\n", name);
            } else {
                LLAMA_LOG_WARN("hotswap: failed to refresh derived tensor '%s' (duplicate instance); evaluation results would be stale\n", name);
            }
        }

        src.last_mtime = st.st_mtime;
#ifdef __linux__
        src.last_mtime_ns = st.st_mtim.tv_nsec;
#endif
    }
    return ok;
}

// ------------------------------------------------------------------
// reload_changed_tensors
// ------------------------------------------------------------------
bool reload_info::reload_changed_tensors(llama_model & model) {
    std::lock_guard<std::mutex> lock(g_reload_mutex);
    reload_op_guard op_guard;
    snapshot_all_reload_tensors(model);

    struct job { const char * name; bool returning; };
    std::vector<job> jobs;

    for (auto & kv : tensor_reload_sources) {
        auto & src = kv.second;
        struct stat st;
        if (stat(src.path.c_str(), &st) != 0) continue;

        bool changed = (st.st_mtime != src.last_mtime);
#ifdef __linux__
        changed = changed || (st.st_mtim.tv_nsec != src.last_mtime_ns);
#endif
        if (!changed) continue;

        size_t off = 0, nbytes = 0;
        ggml_type t = GGML_TYPE_COUNT;
        int64_t file_ne[GGML_MAX_DIMS];
        if (!gguf_find_tensor_meta(src.path.c_str(), kv.first.c_str(), off, nbytes, t, file_ne)) continue;

        struct ggml_tensor * tensor = nullptr;
        for (auto & p : model.tensors_by_name) {
            if (p.first == kv.first) { tensor = p.second; break; }
        }
        if (!tensor) continue;

        if (ggml_get_input_scale(tensor) > 0.0f) {
            LLAMA_LOG_ERROR("hotswap: tensor '%s' has a static input scale, which is set only at load time; no tensor is reloaded\n", kv.first.c_str());
            return false;
        }

        bool dims_ok = true;
        for (int i = 0; i < GGML_MAX_DIMS; ++i) {
            if (tensor->ne[i] != file_ne[i]) {
                LLAMA_LOG_INFO("reload_changed_tensors: dimension mismatch for '%s': model ne[%d]=%ld, file ne[%d]=%ld — skipping\n",
                               kv.first.c_str(), i, (long)tensor->ne[i], i, (long)file_ne[i]);
                dims_ok = false;
                break;
            }
        }
        if (!dims_ok) continue;

        bool returning = (t == src.original_type);
        jobs.push_back({kv.first.c_str(), returning});
    }

    std::sort(jobs.begin(), jobs.end(), [](const job & a, const job & b) {
        return a.returning > b.returning;
    });

    bool r = false;
    std::vector<int> mla_refresh_layers;
    for (auto & j : jobs) {
        if (reload_tensor(j.name, model)) {
            r = true;
            LLAMA_LOG_INFO("reloaded tensor '%s'\n", j.name);

            // MLA models may derive tensors at load time (llm_prepare_mla):
            // when the GGUF ships attn_k_b/attn_v_b, a combined attn_kv_b is
            // computed from them, and the mla>1 prompt-processing path consumes
            // the DERIVED tensor. It must be refreshed after a reload, or
            // evaluations would keep using weights derived from the old data.
            int il = -1;
            std::string n(j.name);
            if (sscanf(j.name, "blk.%d.", &il) == 1 && il >= 0 && il < (int) model.layers.size()) {
                if (n.find(".attn_k_b.weight") != std::string::npos ||
                    n.find(".attn_v_b.weight") != std::string::npos) {
                    if (model.layers[il].computed_wkv_b &&
                        std::find(mla_refresh_layers.begin(), mla_refresh_layers.end(), il) == mla_refresh_layers.end()) {
                        mla_refresh_layers.push_back(il);
                    }
                    // Under -sm graph/attn a pre-transposed wk_b_pp (and
                    // per-rank replicas) is derived from wk_b for the
                    // prompt-processing path; it cannot be refreshed here.
                    if (model.layers[il].wk_b_pp || model.layers[il].computed_wk_b_pp) {
                        LLAMA_LOG_WARN("hotswap: failed to refresh derived tensor 'blk.%d.attn_kv_b.weight' (pre-transposed wk_b_pp); evaluation results would be stale\n", il);
                    }
                } else if (n.find(".attn_kv_b.weight") != std::string::npos) {
                    // The reverse derivation (attn_k_b/attn_v_b computed from
                    // attn_kv_b, e.g. mainline-converted models) is not
                    // refreshable here; make the staleness loud so external
                    // drivers can quarantine the benchmark.
                    if (model.layers[il].computed_wk_b || model.layers[il].computed_wv_b) {
                        LLAMA_LOG_WARN("hotswap: failed to refresh derived tensor 'blk.%d.attn_k_b/attn_v_b.weight' after attn_kv_b reload; evaluation results would be stale\n", il);
                    }
                }
            }

            // The runtime-requantized MTP head (output_extra.weight) is
            // derived from output.weight at load time and is not refreshed
            if (n == "output.weight" && model.output_mtp && model.output_mtp != model.output) {
                LLAMA_LOG_WARN("hotswap: failed to refresh derived tensor 'output_extra.weight' (requantized MTP head); MTP evaluation results would be stale\n");
            }
        }
    }

    for (int il : mla_refresh_layers) {
        if (llm_refresh_computed_wkv_b(model, il)) {
            LLAMA_LOG_INFO("hotswap: refreshed derived tensor 'blk.%d.attn_kv_b.weight' from the reloaded attn_k_b/attn_v_b\n", il);
        } else {
            LLAMA_LOG_WARN("hotswap: failed to refresh derived tensor 'blk.%d.attn_kv_b.weight'; evaluation results would be stale\n", il);
        }
    }

    if (r) {
#ifdef GGML_USE_CUDA
        ggml_backend_cuda_invalidate_graphs(&model);
#endif
    }
    return r;
}


// ------------------------------------------------------------------
// OOM-triggered tensor downgrade
// ------------------------------------------------------------------
// Opt-in via LLAMA_OOM_SWAP_ENABLED=1.
//
// When a CUDA allocation fails with out-of-memory on a device, the hook
// below picks the largest routed-expert tensor resident on that device and
// replaces its storage with the next smaller quantization available in the
// per-tensor split directory (a sibling quant directory of the tensor's
// resolved source file, or LLAMA_OOM_SWAP_DIR). The old buffer is freed
// BEFORE the smaller one is allocated, so the VRAM is actually returned,
// and the CUDA allocator retries the failed allocation.
//
// Routed-expert tensors are given their own per-tensor buffer at load (see
// llama_oom_swap_preallocate_ctx) so that freeing one tensor returns memory;
// with a single shared per-device buffer nothing could be freed.
// ------------------------------------------------------------------

bool llama_cuda_standalone_tensors_enabled() {
    static const bool enabled = []() {
        if (llama_oom_swap_enabled()) return true;
        const char * v = std::getenv("LLAMA_CUDA_STANDALONE_TENSORS_ENABLED");
        return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
    }();
    return enabled;
}

static std::atomic<bool> g_oom_swap_restoring{false};

bool llama_oom_swap_enabled() {
    static const bool enabled = []() {
        const char * v = std::getenv("LLAMA_OOM_SWAP_ENABLED");
        return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
    }();
    return enabled;
}

#ifdef GGML_USE_CUDA
static bool oom_swap_is_routed_expert(const char * name) {
    if (strncmp(name, "blk.", 4) != 0) return false;
    const char * p = strchr(name + 4, '.');
    if (!p) return false;
    const char * rest = p + 1;
    return strcmp(rest, "ffn_down_exps.weight") == 0 ||
           strcmp(rest, "ffn_up_exps.weight") == 0 ||
           strcmp(rest, "ffn_gate_exps.weight") == 0;
}

static std::string oom_swap_rel_path(const char * name) {
    if (strncmp(name, "blk.", 4) == 0) {
        char * end = nullptr;
        long il = strtol(name + 4, &end, 10);
        if (end && end != name + 4 && *end == '.' && il >= 0) {
            return "blk/" + std::to_string(il) + "/" + (end + 1) + ".gguf";
        }
    }
    return std::string(name) + ".gguf";
}

static bool oom_swap_tensor_eligible(const llama_model & model, const char * name, const struct ggml_tensor * tensor) {
    if (!tensor) return false;
    if (tensor->view_src) return false;
    if (!tensor->buffer || !tensor->data) return false;
    if (!oom_swap_is_routed_expert(name)) return false;
    if (!ggml_is_quantized(tensor->type)) return false;
    if (ggml_get_input_scale(tensor) > 0.0f) return false;
    auto tt = ggml_internal_get_type_traits(tensor->type);
    if (!tt.to_float) return false;
    if (hotswap_unsupported_reason(model, name, tensor) != nullptr) return false;
    if (tensor->extra) {
        auto extra = (ggml_split_tensor_t *) tensor->extra;
        if (!extra || extra->n_device <= 0) return false;
        bool any = false;
        for (int i = 0; i < extra->n_device; ++i) {
            auto s = extra->splits[i];
            if (!s) continue;
            if (!s->buffer || !s->data || s->type != tensor->type) return false;
            any = true;
        }
        if (!any) return false;
    }
    int name_count = 0;
    for (const auto & p : model.tensors_by_name) {
        if (p.first == name) ++name_count;
        if (p.second && p.second->view_src == tensor) return false;
    }
    return name_count == 1;
}

static bool oom_swap_layout(ggml_type type, const int64_t ne[GGML_MAX_DIMS], size_t nb[GGML_MAX_DIMS]) {
    int n_dims = 0;
    for (int i = GGML_MAX_DIMS - 1; i >= 0; --i) {
        if (ne[i] != 1) { n_dims = i + 1; break; }
    }
    if (n_dims == 0) n_dims = 1;
    size_t ctx_size = ggml_tensor_overhead() * 2 + ggml_graph_overhead_custom(1, false);
    struct ggml_init_params p = { ctx_size, NULL, true };
    struct ggml_context * ctx = ggml_init(p);
    if (!ctx) return false;
    struct ggml_tensor * tmp = ggml_new_tensor(ctx, type, n_dims, ne);
    if (!tmp) { ggml_free(ctx); return false; }
    for (int i = 0; i < GGML_MAX_DIMS; ++i) nb[i] = tmp->nb[i];
    ggml_free(ctx);
    return true;
}

static bool oom_swap_read_file_data(const reload_info::oom_alt_file & alt, const char * name, std::vector<char> & data) {
    size_t off = 0, nbytes = 0;
    ggml_type type = GGML_TYPE_COUNT;
    int64_t ne[GGML_MAX_DIMS];
    if (!gguf_find_tensor_meta(alt.path.c_str(), name, off, nbytes, type, ne)) return false;
    if (nbytes < alt.nbytes || type != alt.type) return false;
    data.resize(alt.nbytes);
    std::ifstream file(alt.path, std::ios::binary);
    if (!file) return false;
    file.seekg((std::streamoff) off);
    if (!file) return false;
    file.read(data.data(), (std::streamsize) alt.nbytes);
    return file && (size_t) file.gcount() == alt.nbytes;
}

static const std::vector<reload_info::oom_alt_file> & oom_swap_get_alternatives(
        reload_info & info, const llama_model & model, const char * name,
        const std::string & src_path, const struct ggml_tensor * tensor) {
    auto it = info.oom_swap_alternatives.find(name);
    if (it != info.oom_swap_alternatives.end()) return it->second;

    auto & alts = info.oom_swap_alternatives[name];

    std::string resolved = src_path;
#ifdef __linux__
    char rp[PATH_MAX];
    if (realpath(src_path.c_str(), rp) != nullptr) resolved = rp;
#endif
    const std::string rel = oom_swap_rel_path(name);
    const std::string suffix = "/" + rel;

    std::string root;
    if (resolved.size() > suffix.size() &&
        resolved.compare(resolved.size() - suffix.size(), suffix.size(), suffix) == 0) {
        std::string quant_dir = resolved.substr(0, resolved.size() - suffix.size());
        const size_t slash = quant_dir.find_last_of('/');
        if (slash != std::string::npos && slash > 0) {
            root = quant_dir.substr(0, slash);
        }
    }
    if (root.empty()) {
        const char * env_root = std::getenv("LLAMA_OOM_SWAP_DIR");
        if (env_root && env_root[0]) root = env_root;
    }
    if (root.empty()) {
        LLAMA_LOG_WARN("oom-swap: cannot locate the quant split directory for '%s' (source '%s'); set LLAMA_OOM_SWAP_DIR\n", name, src_path.c_str());
        return alts;
    }

    DIR * dir = opendir(root.c_str());
    if (!dir) {
        LLAMA_LOG_WARN("oom-swap: cannot open directory '%s'\n", root.c_str());
        return alts;
    }

    struct dirent * ent;
    while ((ent = readdir(dir)) != nullptr) {
        if (ent->d_name[0] == '.') continue;
        const std::string cand = root + "/" + ent->d_name + "/" + rel;
        struct stat st;
        if (stat(cand.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) continue;
        size_t off = 0, nbytes = 0;
        ggml_type type = GGML_TYPE_COUNT;
        int64_t ne[GGML_MAX_DIMS];
        if (!gguf_find_tensor_meta(cand.c_str(), name, off, nbytes, type, ne)) continue;
        bool same_shape = true;
        for (int i = 0; i < GGML_MAX_DIMS; ++i) {
            if (ne[i] != tensor->ne[i]) { same_shape = false; break; }
        }
        if (!same_shape) continue;
        if (!ggml_is_quantized(type)) continue;
        auto tt = ggml_internal_get_type_traits(type);
        if (!tt.from_float) continue;
        alts.push_back({cand, type, nbytes});
    }
    closedir(dir);

    std::sort(alts.begin(), alts.end(), [](const auto & a, const auto & b) {
        return a.nbytes > b.nbytes;
    });
    return alts;
}

static bool oom_swap_token_matches(const std::string & token, const reload_info::oom_alt_file & alt) {
    if (token.empty()) return false;
    std::string a = token;
    std::string b = ggml_type_name(alt.type);
    for (auto & c : a) c = (char) tolower((unsigned char) c);
    for (auto & c : b) c = (char) tolower((unsigned char) c);
    if (a == b) return true;
    const std::string needle = "/" + token + "/";
    return alt.path.find(needle) != std::string::npos;
}

static const reload_info::oom_alt_file * oom_swap_pick(
        const std::vector<reload_info::oom_alt_file> & alts, size_t cur_nbytes) {
    const char * pref = std::getenv("LLAMA_OOM_SWAP_TYPES");
    if (pref && pref[0]) {
        std::string list(pref);
        size_t start = 0;
        while (start <= list.size()) {
            size_t end = list.find(',', start);
            if (end == std::string::npos) end = list.size();
            std::string token = list.substr(start, end - start);
            while (!token.empty() && (token.front() == ' ' || token.front() == '\t')) token.erase(token.begin());
            while (!token.empty() && (token.back() == ' ' || token.back() == '\t')) token.pop_back();
            if (!token.empty()) {
                for (const auto & alt : alts) {
                    if (alt.nbytes < cur_nbytes && oom_swap_token_matches(token, alt)) {
                        return &alt;
                    }
                }
            }
            if (end == list.size()) break;
            start = end + 1;
        }
        return nullptr;
    }
    // auto: largest quant that is still smaller than the current one
    for (const auto & alt : alts) {
        if (alt.nbytes < cur_nbytes) return &alt;
    }
    return nullptr;
}

static bool oom_swap_apply_non_split(
        llama_model & model, struct ggml_tensor * tensor, tensor_reload_source & src,
        const char * name, const reload_info::oom_alt_file & alt, bool allow_grow = false) {
    const size_t old_nbytes = ggml_nbytes(tensor);
    if (!allow_grow && alt.nbytes >= old_nbytes) return false;
    if (alt.nbytes == 0) return false;
    if (allow_grow && alt.nbytes == old_nbytes && alt.type == tensor->type) return false;

    ggml_backend_buffer_t old_buf = tensor->buffer;
    if (!old_buf) return false;
    if (count_buffer_users(model.tensors_by_name, old_buf) != 1) {
        LLAMA_LOG_DEBUG("oom-swap: buffer for '%s' is shared with other tensors; cannot free it\n", name);
        return false;
    }

    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(old_buf);
    if (ggml_backend_cuda_buft_get_device(buft) < 0) return false;

    std::vector<char> host_new;
    if (!oom_swap_read_file_data(alt, name, host_new)) return false;

    // keep the old bytes for rollback
    std::vector<char> host_old(old_nbytes);
    ggml_backend_tensor_get(tensor, host_old.data(), 0, old_nbytes);

    const ggml_type old_type = tensor->type;
    size_t old_nb[GGML_MAX_DIMS];
    for (int i = 0; i < GGML_MAX_DIMS; ++i) old_nb[i] = tensor->nb[i];
    const size_t old_alloc_size = ggml_backend_buffer_get_size(old_buf);

    size_t new_nb[GGML_MAX_DIMS];
    if (!oom_swap_layout(alt.type, tensor->ne, new_nb)) return false;

    // Free the old (private) buffer first: this is what returns the VRAM.
    model.bufs.erase(std::remove(model.bufs.begin(), model.bufs.end(), old_buf), model.bufs.end());
    ggml_backend_buffer_free(old_buf);
    tensor->buffer = nullptr;
    tensor->data   = nullptr;

    tensor->type = alt.type;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) tensor->nb[i] = new_nb[i];

    const size_t alloc_size = ggml_backend_buft_get_alloc_size(buft, tensor);
    ggml_backend_buffer_t new_buf = ggml_backend_buft_alloc_buffer(buft, alloc_size);
    if (!new_buf) {
        // Roll back to the previous type/buffer so the model stays usable.
        tensor->type = old_type;
        for (int i = 0; i < GGML_MAX_DIMS; ++i) tensor->nb[i] = old_nb[i];
        ggml_backend_buffer_t restore_buf = ggml_backend_buft_alloc_buffer(buft, old_alloc_size);
        if (!restore_buf) {
            LLAMA_LOG_ERROR("oom-swap: failed to restore buffer for '%s' after failed downgrade\n", name);
            return false;
        }
        ggml_backend_tensor_alloc(restore_buf, tensor, ggml_backend_buffer_get_base(restore_buf));
        ggml_backend_buffer_set_usage(restore_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(tensor, host_old.data(), 0, old_nbytes);
        model.bufs.push_back(restore_buf);
        src.original_buffer = restore_buf;
        src.original_data   = tensor->data;
        return false;
    }

    ggml_backend_tensor_alloc(new_buf, tensor, ggml_backend_buffer_get_base(new_buf));
    ggml_backend_buffer_set_usage(new_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    model.bufs.push_back(new_buf);
    ggml_backend_tensor_set(tensor, host_new.data(), 0, alt.nbytes);

    // Keep the hot-swap snapshot consistent with the new storage.
    src.original_buffer = new_buf;
    src.original_data   = tensor->data;
    src.original_type   = alt.type;
    src.original_nbytes = alt.nbytes;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        src.original_ne[i] = tensor->ne[i];
        src.original_nb[i] = tensor->nb[i];
    }
    src.state = tensor_reload_source::reload_state::DETACHED;
    // The tensor's current data comes from the smaller-quant file, but keep
    // src.path pointing at the original file so hot-swap tracking stays valid.
    src.current_path = alt.path;

    if (allow_grow) {
        LLAMA_LOG_WARN("oom-swap: restored '%s' on device %d: %s (%.1f MiB) -> %s (%.1f MiB), used +%.1f MiB\n",
                name, ggml_backend_cuda_buft_get_device(buft),
                ggml_type_name(old_type), old_nbytes / 1024.0 / 1024.0,
                ggml_type_name(alt.type), alt.nbytes / 1024.0 / 1024.0,
                (double) ((ssize_t) alt.nbytes - (ssize_t) old_nbytes) / 1024.0 / 1024.0);
    } else {
        LLAMA_LOG_WARN("oom-swap: downgraded '%s' on device %d: %s (%.1f MiB) -> %s (%.1f MiB), freed %.1f MiB\n",
                name, ggml_backend_cuda_buft_get_device(buft),
                ggml_type_name(old_type), old_nbytes / 1024.0 / 1024.0,
                ggml_type_name(alt.type), alt.nbytes / 1024.0 / 1024.0,
                (old_nbytes - alt.nbytes) / 1024.0 / 1024.0);
    }
    return true;
}

static bool oom_swap_apply_split(
        llama_model & model, struct ggml_tensor * tensor, tensor_reload_source & src,
        const char * name, const reload_info::oom_alt_file & alt, bool allow_grow = false) {
    (void) model;
    auto extra = (ggml_split_tensor_t *) tensor->extra;
    if (!extra || extra->n_device <= 0) return false;

    const size_t old_nbytes = ggml_nbytes(tensor);
    if (!allow_grow && alt.nbytes >= old_nbytes) return false;
    if (alt.nbytes == 0) return false;
    if (allow_grow && alt.nbytes == old_nbytes && alt.type == tensor->type) return false;

    auto tt_new = ggml_internal_get_type_traits(alt.type);
    if (!tt_new.from_float || tt_new.blck_size <= 0) return false;

    // The split boundaries were computed for the old block size; the new type
    // must divide every per-device slice cleanly (e.g. 32 vs 256).
    for (int i = 0; i < extra->n_device; ++i) {
        auto split = extra->splits[i];
        if (!split) continue;
        if (split->ne[0] % tt_new.blck_size != 0) return false;
    }

    std::vector<char> host_new;
    if (!oom_swap_read_file_data(alt, name, host_new)) return false;

    struct split_old {
        struct ggml_tensor * split = nullptr;
        ggml_type type = GGML_TYPE_COUNT;
        size_t nb[GGML_MAX_DIMS] = {};
        size_t alloc_size = 0;
        ggml_backend_buffer_type_t buft = nullptr;
        std::vector<char> data;
    };
    std::vector<split_old> olds(extra->n_device);

    const ggml_type old_type = tensor->type;
    size_t old_nb[GGML_MAX_DIMS];
    for (int i = 0; i < GGML_MAX_DIMS; ++i) old_nb[i] = tensor->nb[i];

    size_t new_tensor_nb[GGML_MAX_DIMS];
    if (!oom_swap_layout(alt.type, tensor->ne, new_tensor_nb)) return false;
    std::vector<std::array<size_t, GGML_MAX_DIMS>> new_split_nb(extra->n_device);
    for (int i = 0; i < extra->n_device; ++i) {
        auto split = extra->splits[i];
        if (!split) continue;
        if (!oom_swap_layout(alt.type, split->ne, new_split_nb[i].data())) return false;
    }

    // Save the old split data and buffers.
    for (int i = 0; i < extra->n_device; ++i) {
        auto split = extra->splits[i];
        if (!split) continue;
        auto & o = olds[i];
        o.split = split;
        o.type = split->type;
        for (int j = 0; j < GGML_MAX_DIMS; ++j) o.nb[j] = split->nb[j];
        o.buft = ggml_backend_buffer_get_type(split->buffer);
        o.alloc_size = ggml_backend_buffer_get_size(split->buffer);
        o.data.resize(ggml_nbytes(split));
        ggml_backend_tensor_get(split, o.data.data(), 0, o.data.size());
    }

    // Free the old split buffers first: this returns the VRAM on every device.
    for (int i = 0; i < extra->n_device; ++i) {
        auto split = extra->splits[i];
        if (!split) continue;
        ggml_backend_buffer_free(split->buffer);
        split->buffer = nullptr;
        split->data   = nullptr;
    }

    tensor->type = alt.type;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) tensor->nb[i] = new_tensor_nb[i];
    for (int i = 0; i < extra->n_device; ++i) {
        auto split = extra->splits[i];
        if (!split) continue;
        split->type = alt.type;
        for (int j = 0; j < GGML_MAX_DIMS; ++j) split->nb[j] = new_split_nb[i][j];
    }

    // Allocate the new smaller per-device split buffers.
    std::vector<ggml_backend_buffer_t> new_bufs(extra->n_device, nullptr);
    bool alloc_ok = true;
    for (int i = 0; i < extra->n_device; ++i) {
        auto split = extra->splits[i];
        if (!split) continue;
        const size_t size = ggml_backend_buft_get_alloc_size(olds[i].buft, split);
        ggml_backend_buffer_t b = ggml_backend_buft_alloc_buffer(olds[i].buft, size);
        if (!b) { alloc_ok = false; break; }
        ggml_backend_tensor_alloc(b, split, ggml_backend_buffer_get_base(b));
        ggml_backend_buffer_set_usage(b, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        new_bufs[i] = b;
    }

    if (!alloc_ok) {
        // Roll back to the previous type and split buffers.
        for (int i = 0; i < extra->n_device; ++i) {
            if (new_bufs[i]) ggml_backend_buffer_free(new_bufs[i]);
            auto split = extra->splits[i];
            if (!split) continue;
            split->buffer = nullptr;
            split->data   = nullptr;
            split->type   = olds[i].type;
            for (int j = 0; j < GGML_MAX_DIMS; ++j) split->nb[j] = olds[i].nb[j];
        }
        tensor->type = old_type;
        for (int i = 0; i < GGML_MAX_DIMS; ++i) tensor->nb[i] = old_nb[i];
        for (int i = 0; i < extra->n_device; ++i) {
            auto split = extra->splits[i];
            if (!split) continue;
            ggml_backend_buffer_t b = ggml_backend_buft_alloc_buffer(olds[i].buft, olds[i].alloc_size);
            if (!b) {
                LLAMA_LOG_ERROR("oom-swap: failed to restore split buffer for '%s'\n", name);
                continue;
            }
            ggml_backend_tensor_alloc(b, split, ggml_backend_buffer_get_base(b));
            ggml_backend_buffer_set_usage(b, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            ggml_backend_tensor_set(split, olds[i].data.data(), 0, olds[i].data.size());
        }
        return false;
    }

    // Distribute the new data through the split buffer's set_tensor.
    ggml_backend_tensor_set(tensor, host_new.data(), 0, alt.nbytes);

    // Update the hot-swap snapshot.
    src.original_type   = alt.type;
    src.original_nbytes = alt.nbytes;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        src.original_ne[i] = tensor->ne[i];
        src.original_nb[i] = tensor->nb[i];
    }
    src.original_extra = extra;
    src.original_splits.resize(extra->n_device);
    for (int i = 0; i < extra->n_device; ++i) {
        auto split = extra->splits[i];
        auto & si = src.original_splits[i];
        si.tensor = split;
        si.data   = split ? split->data   : nullptr;
        si.buffer = split ? split->buffer : nullptr;
        for (int j = 0; j < GGML_MAX_DIMS; ++j) {
            si.ne[j] = split ? split->ne[j] : 0;
            si.nb[j] = split ? split->nb[j] : 0;
        }
    }
    src.state = tensor_reload_source::reload_state::ON_ORIGINAL;
    // Keep src.path pointing at the original file for hot-swap tracking.
    src.current_path = alt.path;

    if (allow_grow) {
        LLAMA_LOG_WARN("oom-swap: restored split tensor '%s': %s (%.1f MiB) -> %s (%.1f MiB), used +%.1f MiB\n",
                name, ggml_type_name(old_type), old_nbytes / 1024.0 / 1024.0,
                ggml_type_name(alt.type), alt.nbytes / 1024.0 / 1024.0,
                (double) ((ssize_t) alt.nbytes - (ssize_t) old_nbytes) / 1024.0 / 1024.0);
    } else {
        LLAMA_LOG_WARN("oom-swap: downgraded split tensor '%s': %s (%.1f MiB) -> %s (%.1f MiB), freed %.1f MiB\n",
                name, ggml_type_name(old_type), old_nbytes / 1024.0 / 1024.0,
                ggml_type_name(alt.type), alt.nbytes / 1024.0 / 1024.0,
                (old_nbytes - alt.nbytes) / 1024.0 / 1024.0);
    }
    return true;
}

bool reload_info::oom_swap_tensor(llama_model & model, const char * name, const oom_alt_file & alt) {
    struct ggml_tensor * tensor = nullptr;
    for (auto & p : model.tensors_by_name) {
        if (p.first == name) { tensor = p.second; break; }
    }
    if (!tensor) return false;
    auto it = tensor_reload_sources.find(name);
    if (it == tensor_reload_sources.end()) return false;
    snapshot_all_reload_tensors(model);
    if (!it->second.original_buffer) return false;
    if (oom_swap_records.find(name) == oom_swap_records.end()) {
        oom_swap_record rec;
        rec.name            = name;
        rec.original_path   = it->second.path;
        rec.original_type   = it->second.original_type;
        rec.original_nbytes = it->second.original_nbytes;
        oom_swap_records[name] = std::move(rec);
    }
    if (tensor->extra) {
        return oom_swap_apply_split(model, tensor, it->second, name, alt);
    }
    return oom_swap_apply_non_split(model, tensor, it->second, name, alt);
}

int reload_info::oom_restore_all(llama_model & model) {
    if (oom_swap_records.empty()) return 0;
    std::lock_guard<std::mutex> lock(g_reload_mutex);
    reload_op_guard op_guard;
    g_oom_swap_restoring = true;
    int restored = 0;
    for (auto it = oom_swap_records.begin(); it != oom_swap_records.end(); ) {
        const oom_swap_record & rec = it->second;
        struct ggml_tensor * tensor = nullptr;
        for (auto & p : model.tensors_by_name) {
            if (p.first == rec.name) { tensor = p.second; break; }
        }
        auto sit = tensor_reload_sources.find(rec.name);
        if (!tensor || sit == tensor_reload_sources.end()) {
            ++it;
            continue;
        }
        if (tensor->type == rec.original_type && ggml_nbytes(tensor) == rec.original_nbytes) {
            // Hot-swap already restored this tensor to its original quant.
            it = oom_swap_records.erase(it);
            continue;
        }
        oom_alt_file alt;
        alt.path   = rec.original_path;
        alt.type   = rec.original_type;
        alt.nbytes = rec.original_nbytes;
        bool ok = tensor->extra
            ? oom_swap_apply_split(model, tensor, sit->second, rec.name.c_str(), alt, true)
            : oom_swap_apply_non_split(model, tensor, sit->second, rec.name.c_str(), alt, true);
        if (ok) {
            ++restored;
            it = oom_swap_records.erase(it);
        } else {
            ++it;
        }
    }
    g_oom_swap_restoring = false;
    if (restored > 0) {
        ggml_backend_cuda_invalidate_all_graphs();
    }
    return restored;
}

static bool oom_swap_find_and_swap(int device, size_t requested_size) {
    (void) requested_size;
    for (llama_model * model : llama_all_loaded_models()) {
        if (!model || !model->reload) continue;
        auto & info = *model->reload;

        struct ggml_tensor * best_tensor = nullptr;
        const reload_info::oom_alt_file * best_alt = nullptr;
        size_t best_bytes = 0;

        for (const auto & p : model->tensors_by_name) {
            const char * name = p.first.c_str();
            struct ggml_tensor * t = p.second;
            if (!oom_swap_tensor_eligible(*model, name, t)) continue;
            bool on_device = false;
            if (t->extra) {
                auto extra = (ggml_split_tensor_t *) t->extra;
                if (device >= 0 && device < extra->n_device && extra->splits[device]) {
                    auto sb = ggml_backend_buffer_get_type(extra->splits[device]->buffer);
                    on_device = ggml_backend_cuda_buft_get_device(sb) == device;
                }
            } else {
                auto buft = ggml_backend_buffer_get_type(t->buffer);
                on_device = ggml_backend_cuda_buft_get_device(buft) == device &&
                            count_buffer_users(model->tensors_by_name, t->buffer) == 1;
            }
            if (!on_device) continue;
            auto sit = info.tensor_reload_sources.find(name);
            if (sit == info.tensor_reload_sources.end()) continue;

            const size_t cur_bytes = ggml_nbytes(t);
            if (cur_bytes <= best_bytes) continue;

            const auto & alts = oom_swap_get_alternatives(info, *model, name, sit->second.path, t);
            const auto * alt = oom_swap_pick(alts, cur_bytes);
            if (!alt) continue;

            best_tensor = t;
            best_alt    = alt;
            best_bytes  = cur_bytes;
        }

        if (!best_tensor || !best_alt) continue;
        if (info.oom_swap_tensor(*model, ggml_get_name(best_tensor), *best_alt)) {
            return true;
        }
    }
    return false;
}

static size_t oom_swap_margin_bytes() {
    static const size_t margin = []() -> size_t {
        const char * v = std::getenv("LLAMA_OOM_SWAP_MARGIN_MB");
        long mb = v && v[0] ? std::atol(v) : 256;
        if (mb < 0) mb = 0;
        return (size_t) mb * 1024 * 1024;
    }();
    return margin;
}

static bool oom_swap_hook(int device, size_t size, void * user_data) {
    (void) user_data;
    if (g_oom_swap_restoring.load() || t_in_reload_op) return false;
    std::lock_guard<std::mutex> lock(g_reload_mutex);
    const size_t margin = oom_swap_margin_bytes();
    bool swapped = false;
    // Keep downgrading until the failed request plus a safety margin fits (or
    // no further candidate is available). The margin leaves headroom for the
    // allocator and for kernel launches that need a little device memory.
    for (int attempt = 0; attempt < 64; ++attempt) {
        if (!oom_swap_find_and_swap(device, size)) break;
        swapped = true;
        size_t free_mem = 0, total_mem = 0;
        ggml_backend_cuda_get_device_memory(device, &free_mem, &total_mem);
        const size_t need = (size <= total_mem ? size : 0) + margin;
        if (free_mem >= need) break;
    }
    if (swapped) {
        // Cached CUDA graphs captured the old weight pointer; drop them so the
        // next evaluation re-captures with the new tensor storage.
        ggml_backend_cuda_invalidate_all_graphs();
    }
    return swapped;
}
#endif // GGML_USE_CUDA

void llama_oom_swap_register_hook() {
#ifdef GGML_USE_CUDA
    static std::once_flag once;
    std::call_once(once, []() {
        ggml_backend_cuda_set_oom_hook(oom_swap_hook, nullptr);
    });
#endif
}

bool llama_oom_swap_preallocate_ctx(struct ggml_context * ctx, ggml_backend_buffer_type_t buft, llama_model & model) {
    if (!llama_cuda_standalone_tensors_enabled()) return true;
#ifdef GGML_USE_CUDA
    if (!ggml_backend_cuda_buft_is_cuda(buft)) return true;

    const size_t alignment = ggml_backend_buft_get_alignment(buft);
    for (struct ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        if (t->data != nullptr || t->view_src != nullptr) continue;
        const char * name = ggml_get_name(t);
        if (!oom_swap_is_routed_expert(name)) continue;
        if (!ggml_is_quantized(t->type)) continue;
        if (hotswap_unsupported_reason(model, name, t) != nullptr) continue;
        bool has_views = false;
        for (struct ggml_tensor * v = ggml_get_first_tensor(ctx); v != nullptr; v = ggml_get_next_tensor(ctx, v)) {
            if (v->view_src == t) { has_views = true; break; }
        }
        if (has_views) continue;

        const size_t size = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), alignment);
        ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, size);
        if (!buf) {
            LLAMA_LOG_WARN("oom-swap: failed to allocate a per-tensor buffer for '%s' (%zu bytes); leaving it in the shared buffer\n",
                    name, size);
            continue;
        }
        ggml_backend_tensor_alloc(buf, t, ggml_backend_buffer_get_base(buf));
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        model.bufs.push_back(buf);
        LLAMA_LOG_DEBUG("oom-swap: allocated per-tensor buffer for '%s' (%zu bytes)\n", name, size);
    }
    return true;
#else
    (void) ctx; (void) buft; (void) model;
    return true;
#endif
}

// ------------------------------------------------------------------
// OOM-swap info (for /oom-swap/info)
// ------------------------------------------------------------------
static std::string oom_json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if ((unsigned char) c < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", (unsigned char) c);
                    out += buf;
                } else {
                    out += c;
                }
        }
    }
    return out;
}

std::string reload_info::oom_swap_info_json(const llama_model & model, bool all_tensors) const {
    size_t n_downgraded = oom_swap_records.size();
    std::string tensors_json;
    tensors_json += "[";
    bool first = true;
    for (const auto & p : model.tensors_by_name) {
        const char * name = p.first.c_str();
        const struct ggml_tensor * t = p.second;
        if (!t) continue;
        auto rit = oom_swap_records.find(p.first);
        const bool downgraded = rit != oom_swap_records.end();
        if (!all_tensors && !downgraded) continue;
        if (!first) tensors_json += ",";
        first = false;

        const char * cur_type = ggml_type_name(t->type);
        const char * orig_type = cur_type;
        std::string orig_path;
        std::string src_path;
        auto sit = tensor_reload_sources.find(p.first);
        if (sit != tensor_reload_sources.end()) {
            src_path = sit->second.current_path.empty() ? sit->second.path : sit->second.current_path;
            orig_path = sit->second.original_path.empty() ? sit->second.path : sit->second.original_path;
        }
        if (downgraded) {
            orig_type = ggml_type_name(rit->second.original_type);
            orig_path = rit->second.original_path;
        }

        std::string devices = "[";
        if (t->extra) {
            const auto * extra = (const ggml_split_tensor_t *) t->extra;
            bool dfirst = true;
            for (int i = 0; i < extra->n_device; ++i) {
                if (!extra->splits[i] || !extra->splits[i]->buffer) continue;
                int dev = ggml_backend_cuda_buft_get_device(ggml_backend_buffer_get_type(extra->splits[i]->buffer));
                if (dev < 0) continue;
                if (!dfirst) devices += ",";
                dfirst = false;
                devices += std::to_string(dev);
            }
        } else if (t->buffer) {
            int dev = ggml_backend_cuda_buft_get_device(ggml_backend_buffer_get_type(t->buffer));
            if (dev >= 0) devices += std::to_string(dev);
        }
        devices += "]";

        tensors_json += "{\"name\":\"" + oom_json_escape(p.first) + "\"";
        tensors_json += ",\"type\":\"" + oom_json_escape(cur_type) + "\"";
        tensors_json += ",\"original_type\":\"" + oom_json_escape(orig_type) + "\"";
        tensors_json += ",\"nbytes\":" + std::to_string(ggml_nbytes(t));
        tensors_json += ",\"devices\":" + devices;
        {
            char buf[32];
            snprintf(buf, sizeof(buf), "%p", (void *) t->buffer);
            tensors_json += ",\"buffer\":\"" + std::string(buf) + "\"";
            snprintf(buf, sizeof(buf), "%p", (void *) t->data);
            tensors_json += ",\"data\":\"" + std::string(buf) + "\"";
        }
        tensors_json += ",\"downgraded\":" + std::string(downgraded ? "true" : "false");
        if (downgraded) {
            tensors_json += ",\"original_path\":\"" + oom_json_escape(orig_path) + "\"";
        }
        if (!src_path.empty()) {
            tensors_json += ",\"source_path\":\"" + oom_json_escape(src_path) + "\"";
        }
        tensors_json += "}";
    }
    tensors_json += "]";

    std::string out = "{";
    out += "\"oom_swap_enabled\":" + std::string(llama_oom_swap_enabled() ? "true" : "false");
    out += ",\"margin_mb\":" + std::to_string(oom_swap_margin_bytes() / (1024 * 1024));
    out += ",\"downgraded_count\":" + std::to_string(n_downgraded);
    out += ",\"tensors\":" + tensors_json;
    out += "}";
    return out;
}
