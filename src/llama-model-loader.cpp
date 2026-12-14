#include "llama-model-loader.h"
#include "llama-impl.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "ggml.h"
#include <memory>
#include "ggml-backend.h"
#include "ggml-quants.h"
#include "iqk/iqk_quantize.h"

#ifdef GGML_USE_CUDA
#  include "ggml-cuda.h"
#elif defined(GGML_USE_VULKAN)
#  include "ggml-vulkan.h"
#elif defined(GGML_USE_SYCL)
#  include "ggml-sycl.h"
#elif defined(GGML_USE_CANN)
#   include "ggml-cann.h"
#endif

#include <set>
#include <map>
#include <array>
#include <charconv>
#include <future>
#include <regex>
#include <algorithm>
#include <thread>
#include <atomic>
#include <mutex>
#include <cstring>
#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#include <cerrno>
#endif
#include <cmath>

#if defined(_WIN32)
    #define WIN32_LEAN_AND_MEAN
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
    #ifndef PATH_MAX
        #define PATH_MAX MAX_PATH
    #endif
    #include <io.h>
#endif

#define LLAMA_API_INTERNAL

namespace GGUFMeta {
    template <typename T, gguf_type gt_, T (*gfun)(const gguf_context *, const int)>
    struct GKV_Base_Type {
        static constexpr gguf_type gt = gt_;

        static T getter(const gguf_context * ctx, const int kid) {
            return gfun(ctx, kid);
        }
    };

    template<typename T> struct GKV_Base;

    template<> struct GKV_Base<bool        >: GKV_Base_Type<bool,         GGUF_TYPE_BOOL,    gguf_get_val_bool> {};
    template<> struct GKV_Base<uint8_t     >: GKV_Base_Type<uint8_t,      GGUF_TYPE_UINT8,   gguf_get_val_u8  > {};
    template<> struct GKV_Base<uint16_t    >: GKV_Base_Type<uint16_t,     GGUF_TYPE_UINT16,  gguf_get_val_u16 > {};
    template<> struct GKV_Base<uint32_t    >: GKV_Base_Type<uint32_t,     GGUF_TYPE_UINT32,  gguf_get_val_u32 > {};
    template<> struct GKV_Base<uint64_t    >: GKV_Base_Type<uint64_t,     GGUF_TYPE_UINT64,  gguf_get_val_u64 > {};
    template<> struct GKV_Base<int8_t      >: GKV_Base_Type<int8_t,       GGUF_TYPE_INT8,    gguf_get_val_i8  > {};
    template<> struct GKV_Base<int16_t     >: GKV_Base_Type<int16_t,      GGUF_TYPE_INT16,   gguf_get_val_i16 > {};
    template<> struct GKV_Base<int32_t     >: GKV_Base_Type<int32_t,      GGUF_TYPE_INT32,   gguf_get_val_i32 > {};
    template<> struct GKV_Base<int64_t     >: GKV_Base_Type<int64_t,      GGUF_TYPE_INT64,   gguf_get_val_i64 > {};
    template<> struct GKV_Base<float       >: GKV_Base_Type<float,        GGUF_TYPE_FLOAT32, gguf_get_val_f32 > {};
    template<> struct GKV_Base<double      >: GKV_Base_Type<double,       GGUF_TYPE_FLOAT64, gguf_get_val_f64 > {};
    template<> struct GKV_Base<const char *>: GKV_Base_Type<const char *, GGUF_TYPE_STRING,  gguf_get_val_str > {};

    template<> struct GKV_Base<std::string> {
        static constexpr gguf_type gt = GGUF_TYPE_STRING;

        static std::string getter(const gguf_context * ctx, const int kid) {
            return gguf_get_val_str(ctx, kid);
        }
    };

    struct ArrayInfo {
        const gguf_type gt;
        const size_t length;
        const void * data;
    };

    template<> struct GKV_Base<ArrayInfo> {
        public:
        static constexpr gguf_type gt = GGUF_TYPE_ARRAY;
        static ArrayInfo getter(const gguf_context *ctx, const int k) {
            return ArrayInfo {
                gguf_get_arr_type(ctx, k),
                size_t(gguf_get_arr_n(ctx, k)),
                gguf_get_arr_data(ctx, k),
            };
        }
    };

    template<typename T>
    class GKV : public GKV_Base<T> {
        GKV() = delete;

        public:
        static T get_kv(const gguf_context * ctx, const int k) {
            const enum gguf_type kt = gguf_get_kv_type(ctx, k);

            if (kt != GKV::gt) {
                throw std::runtime_error(format("key %s has wrong type %s but expected type %s",
                    gguf_get_key(ctx, k), gguf_type_name(kt), gguf_type_name(GKV::gt)));
            }
            return GKV::getter(ctx, k);
        }

        static const char * override_type_to_str(const llama_model_kv_override_type ty) {
            switch (ty) {
                case LLAMA_KV_OVERRIDE_TYPE_BOOL:  return "bool";
                case LLAMA_KV_OVERRIDE_TYPE_INT:   return "int";
                case LLAMA_KV_OVERRIDE_TYPE_FLOAT: return "float";
                case LLAMA_KV_OVERRIDE_TYPE_STR:   return "str";
            }
            return "unknown";
        }

        static bool validate_override(const llama_model_kv_override_type expected_type, const struct llama_model_kv_override * ovrd) {
            if (!ovrd) { return false; }
            if (ovrd->tag == expected_type) {
                LLAMA_LOG_INFO("%s: Using metadata override (%5s) '%s' = ",
                    __func__, override_type_to_str(ovrd->tag), ovrd->key);
                switch (ovrd->tag) {
                    case LLAMA_KV_OVERRIDE_TYPE_BOOL:  {
                        LLAMA_LOG_INFO("%s\n", ovrd->val_bool ? "true" : "false");
                    } break;
                    case LLAMA_KV_OVERRIDE_TYPE_INT:   {
                        LLAMA_LOG_INFO("%" PRId64 "\n", ovrd->val_i64);
                    } break;
                    case LLAMA_KV_OVERRIDE_TYPE_FLOAT: {
                        LLAMA_LOG_INFO("%.6f\n", ovrd->val_f64);
                    } break;
                    case LLAMA_KV_OVERRIDE_TYPE_STR: {
                        LLAMA_LOG_INFO("%s\n", ovrd->val_str);
                    } break;
                    default:
                        // Shouldn't be possible to end up here, but just in case...
                        throw std::runtime_error(
                            format("Unsupported attempt to override %s type for metadata key %s\n",
                                override_type_to_str(ovrd->tag), ovrd->key));
                }
                return true;
            }
            LLAMA_LOG_WARN("%s: Warning: Bad metadata override type for key '%s', expected %s but got %s\n",
                __func__, ovrd->key, override_type_to_str(expected_type), override_type_to_str(ovrd->tag));
            return false;
        }

        template<typename OT>
        static typename std::enable_if<std::is_same<OT, bool>::value, bool>::type
        try_override(OT & target, const struct llama_model_kv_override * ovrd) {
            if (validate_override(LLAMA_KV_OVERRIDE_TYPE_BOOL, ovrd)) {
                target = ovrd->val_bool;
                return true;
            }
            return false;
        }

        template<typename OT>
        static typename std::enable_if<!std::is_same<OT, bool>::value && std::is_integral<OT>::value, bool>::type
        try_override(OT & target, const struct llama_model_kv_override * ovrd) {
            if (validate_override(LLAMA_KV_OVERRIDE_TYPE_INT, ovrd)) {
                target = ovrd->val_i64;
                return true;
            }
            return false;
        }

        template<typename OT>
        static typename std::enable_if<std::is_floating_point<OT>::value, bool>::type
        try_override(T & target, const struct llama_model_kv_override * ovrd) {
            if (validate_override(LLAMA_KV_OVERRIDE_TYPE_FLOAT, ovrd)) {
                target = ovrd->val_f64;
                return true;
            }
            return false;
        }

        template<typename OT>
        static typename std::enable_if<std::is_same<OT, std::string>::value, bool>::type
        try_override(T & target, const struct llama_model_kv_override * ovrd) {
            if (validate_override(LLAMA_KV_OVERRIDE_TYPE_STR, ovrd)) {
                target = ovrd->val_str;
                return true;
            }
            return false;
        }

        static bool set(const gguf_context * ctx, const int k, T & target, const struct llama_model_kv_override * ovrd = nullptr) {
            if (try_override<T>(target, ovrd)) {
                return true;
            }
            if (k < 0) { return false; }
            target = get_kv(ctx, k);
            return true;
        }

        static bool set(const gguf_context * ctx, const char * key, T & target, const struct llama_model_kv_override * ovrd = nullptr) {
            return set(ctx, gguf_find_key(ctx, key), target, ovrd);
        }

        static bool set(const gguf_context * ctx, const std::string & key, T & target, const struct llama_model_kv_override * ovrd = nullptr) {
            return set(ctx, key.c_str(), target, ovrd);
        }
    };
}

static bool parse_tensor_layer_index(const std::string & name, uint32_t & layer) {
    if (name.rfind("blk.", 0) != 0) {
        return false;
    }

    const char * first = name.data() + 4;
    const char * last  = first;
    const char * end   = name.data() + name.size();

    while (last < end && *last != '.') {
        ++last;
    }

    if (last == first || last == end) {
        return false;
    }

    auto result = std::from_chars(first, last, layer);
    return result.ec == std::errc() && result.ptr == last;
}

static bool is_split_expert_tensor(const std::string & name, uint32_t & expert) {
    static const char * prefixes[] = { "ffn_gate.", "ffn_down.", "ffn_up." };

    const size_t layer_end = name.find('.', 4);
    if (layer_end == std::string::npos) {
        return false;
    }

    const size_t prefix_begin = layer_end + 1;

    for (const char * prefix : prefixes) {
        const size_t prefix_len = std::char_traits<char>::length(prefix);
        if (name.compare(prefix_begin, prefix_len, prefix) != 0) {
            continue;
        }

        const size_t expert_begin = prefix_begin + prefix_len;
        const size_t expert_end = name.find('.', expert_begin);
        if (expert_end == std::string::npos || expert_end == expert_begin) {
            continue;
        }

        auto result = std::from_chars(name.data() + expert_begin, name.data() + expert_end, expert);
        if (result.ec == std::errc() && result.ptr == name.data() + expert_end) {
            return true;
        }
    }

    return false;
}

static bool is_merged_expert_tensor(llm_tensor tensor_type) {
    switch (tensor_type) {
        case LLM_TENSOR_FFN_NORM_EXPS:
        case LLM_TENSOR_FFN_DOWN_EXPS:
        case LLM_TENSOR_FFN_GATE_EXPS:
        case LLM_TENSOR_FFN_UP_EXPS:
        case LLM_TENSOR_FFN_GATE_UP_EXPS:
        case LLM_TENSOR_FFN_EXP_PROBS_B:
            return true;
        default:
            return false;
    }
}

static void coalesce_ranges(std::vector<llama_file_range> & ranges) {
    ranges.erase(std::remove_if(ranges.begin(), ranges.end(), [](const llama_file_range & range) {
        return range.empty();
    }), ranges.end());

    std::sort(ranges.begin(), ranges.end(), [](const llama_file_range & lhs, const llama_file_range & rhs) {
        if (lhs.first != rhs.first) {
            return lhs.first < rhs.first;
        }
        return lhs.last < rhs.last;
    });

    std::vector<llama_file_range> merged;
    merged.reserve(ranges.size());

    for (const auto & range : ranges) {
        if (merged.empty() || range.first > merged.back().last) {
            merged.push_back(range);
            continue;
        }
        merged.back().last = std::max(merged.back().last, range.last);
    }

    ranges = std::move(merged);
}

llama_model_loader::llama_model_loader(const std::string & fname, int ncmoe, bool use_mmap, bool check_tensors,
        bool repack_tensors, bool use_thp, bool merge_qkv, bool merge_up_gate_exps, bool defer_experts,
        const llama_model_kv_override * param_overrides_p,
        const llama_model_tensor_buft_override * param_tensor_buft_overrides_p,
        const std::string & ngram_fname, llama_nvfp4_precision nvfp4_precision, llama_fp8_precision fp8_precision) {
    int trace = 0;
    if (getenv("LLAMA_TRACE")) {
        trace = atoi(getenv("LLAMA_TRACE"));
    }

#ifdef _WIN32
    // Only bump maxstdio if the user really wants large contexts:
#if defined(GGML_MAX_CONTEXTS) && (GGML_MAX_CONTEXTS > 512)
    // Cap at MSVC's hard limit of 8192 - https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/setmaxstdio?view=msvc-160
#if (GGML_MAX_CONTEXTS > 8192)
#define _GGML_STDIO_TARGET 8192
#else
#define _GGML_STDIO_TARGET GGML_MAX_CONTEXTS
#endif
    int _setmaxstdio_ret = _setmaxstdio(_GGML_STDIO_TARGET);
    if (_setmaxstdio_ret == -1) {
        LLAMA_LOG_INFO("%s: failed to set max stdio to %d. (setmaxstdio returned -1)\n", __func__, _GGML_STDIO_TARGET);
    } else {
        LLAMA_LOG_INFO("%s: max stdio successfully set to %d\n", __func__, _setmaxstdio_ret);
    }
#endif // GGML_MAX_CONTEXTS > 512
#endif // _WIN32

    if (param_overrides_p != nullptr) {
        for (const struct llama_model_kv_override * p = param_overrides_p; p->key[0] != 0; p++) {
            kv_overrides.insert({std::string(p->key), *p});
        }
    }

    tensor_buft_overrides = param_tensor_buft_overrides_p;

    struct ggml_context * ctx = NULL;
    struct gguf_init_params params = {
        /*.no_alloc = */ true,
        /*.ctx      = */ &ctx,
    };

    meta = gguf_init_from_file(fname.c_str(), params);
    if (!meta) {
        throw std::runtime_error(format("%s: failed to load model from %s\n", __func__, fname.c_str()));
    }

    get_key(llm_kv(LLM_KV_GENERAL_ARCHITECTURE), arch_name, false);
    llm_kv = LLM_KV(llm_arch_from_string(arch_name));
    if (arch_name == "inkling2" && gguf_find_key(meta, "inkling2.loop.core_start") >= 0) {
        llm_kv.arch = LLM_ARCH_INKLING2_LOOP;
        llm_kv.metadata_prefix = "inkling2";
    }
    // Loop variants share the base arch's tensors/graph; only the metadata prefix differs.
    if (arch_name == "bailingmoe3_loop") {
        llm_kv.arch = LLM_ARCH_BAILINGMOE3;
        llm_kv.metadata_prefix = "bailingmoe3_loop";
    }

    files.emplace_back(new llama_file(fname.c_str(), "rb"));
    contexts.emplace_back(ctx);

    auto add_weights = [&](ggml_context * tensor_ctx, gguf_context * gguf_ctx, uint16_t idx) {
        const int count = gguf_get_n_tensors(gguf_ctx);
        std::vector<size_t> tensor_ends;
        for (int i = 0; i < count; ++i) {
            if (gguf_get_tensor_type(gguf_ctx, i) != GGML_TYPE_F8_E4M3) continue;
            std::vector<std::pair<size_t, int>> offsets;
            offsets.reserve(count);
            for (int j = 0; j < count; ++j) {
                offsets.emplace_back(gguf_get_data_offset(gguf_ctx) + gguf_get_tensor_offset(gguf_ctx, j), j);
            }
            std::sort(offsets.begin(), offsets.end());
            tensor_ends.resize(count);
            size_t end = files.back()->size();
            for (int j = count; j > 0;) {
                const size_t offset = offsets[j-1].first;
                do {
                    --j;
                    tensor_ends[offsets[j].second] = end;
                } while (j > 0 && offsets[j-1].first == offset);
                end = std::min(end, offset);
            }
            break;
        }
        for (ggml_tensor * cur = ggml_get_first_tensor(tensor_ctx); cur; cur = ggml_get_next_tensor(tensor_ctx, cur)) {
            weights.emplace_back(files.back().get(), idx, cur->name, gguf_ctx, cur, tensor_ends);
        }
    };

    // Save tensors data offset of the main file.
    // For subsidiary files, `meta` tensor data offset must not be used,
    // so we build a unified tensors index for weights.
    add_weights(ctx, meta, 0);
    uint16_t n_split = 0;
    get_key(llm_kv(LLM_KV_SPLIT_COUNT), n_split, false);

    // A separate GGUF with the model's n-gram tables (per-layer token embedding, Engram).
    // If it is a shard of this split (same split.count), it is loaded as shard split.no
    // in place of the file next to the first one; otherwise it is added as one more file.
    struct ggml_context * ctx_ngram  = NULL;
    struct gguf_context * gguf_ngram = NULL;
    int ngram_split_no = -1;
    int ngram_file_idx = -1;
    if (!ngram_fname.empty()) {
        struct gguf_init_params ngram_params = {
            /*.no_alloc = */ true,
            /*.ctx      = */ &ctx_ngram,
        };
        gguf_ngram = gguf_init_from_file(ngram_fname.c_str(), ngram_params);
        if (!gguf_ngram) {
            throw std::runtime_error(format("%s: failed to load n-gram file %s\n", __func__, ngram_fname.c_str()));
        }
        const int kid_no    = gguf_find_key(gguf_ngram, llm_kv(LLM_KV_SPLIT_NO).c_str());
        const int kid_count = gguf_find_key(gguf_ngram, llm_kv(LLM_KV_SPLIT_COUNT).c_str());
        if (n_split > 1 && kid_no >= 0 && kid_count >= 0 && GGUFMeta::GKV<uint16_t>::get_kv(gguf_ngram, kid_count) == n_split) {
            ngram_split_no = GGUFMeta::GKV<uint16_t>::get_kv(gguf_ngram, kid_no);
        }
    }

    // Load additional GGML contexts
    if (n_split > 1) {
        uint16_t idx = 0;
        get_key(llm_kv(LLM_KV_SPLIT_NO), idx);
        if (idx != 0) {
            throw std::runtime_error(format("illegal split file: %d, model must be loaded with the first split", idx));
        }

        char split_prefix[PATH_MAX] = {0};
        if (!llama_split_prefix(split_prefix, sizeof(split_prefix), fname.c_str(), idx, n_split)) {
            throw std::runtime_error(format("invalid split file: %s", fname.c_str()));
        }

        if (trace > 0) {
            LLAMA_LOG_INFO("%s: loading additional %d GGUFs\n", __func__, n_split);
        }

        char split_path[PATH_MAX] = {0};
        for (idx = 1; idx < n_split; idx++) {
            llama_split_path(split_path, sizeof(split_path), split_prefix, idx, n_split);

            struct gguf_context * ctx_gguf = NULL;
            if (idx == ngram_split_no) {
                LLAMA_LOG_INFO("%s: n-gram file %s: %d tensors, loaded as split %d of %d\n", __func__,
                        ngram_fname.c_str(), gguf_get_n_tensors(gguf_ngram), idx + 1, n_split);
                ctx_gguf   = gguf_ngram;
                ctx        = ctx_ngram;
                gguf_ngram = NULL;
                ngram_file_idx = idx;
                files.emplace_back(new llama_file(ngram_fname.c_str(), "rb"));
            } else {
                struct gguf_init_params split_params = {
                    /*.no_alloc = */ true,
                    /*.ctx      = */ &ctx,
                };
                ctx_gguf = gguf_init_from_file(split_path, split_params);
                if (!ctx_gguf) {
                    throw std::runtime_error(format("%s: failed to load GGUF split from %s\n", __func__, split_path));
                }
                files.emplace_back(new llama_file(split_path, "rb"));
            }
            contexts.emplace_back(ctx);

            // Save tensors data offset info of the shard.
            add_weights(ctx, ctx_gguf, idx);

            gguf_free(ctx_gguf);
        }

        get_key(llm_kv(LLM_KV_SPLIT_TENSORS_COUNT), n_tensors);

        // sanity check
        {
            const int n_tensors_loaded = (int) weights.size();
            if (n_tensors != n_tensors_loaded) {
                throw std::runtime_error(format("corrupted model: %d tensors expected but %d found", n_tensors, n_tensors_loaded));
            }
        }

        LLAMA_LOG_INFO("%s: additional %d GGUFs metadata loaded.\n",  __func__, n_split - 1);
    }


    if (import_nvfp4(nvfp4_precision)) {
        use_mmap = false;
    }
    if (import_expert_scales()) {
        use_mmap = false;
    }
  
    if (gguf_ngram) {
        LLAMA_LOG_INFO("%s: n-gram file %s: %d tensors, added to the model\n", __func__,
                ngram_fname.c_str(), gguf_get_n_tensors(gguf_ngram));
        ngram_file_idx = (int) files.size();
        files.emplace_back(new llama_file(ngram_fname.c_str(), "rb"));
        contexts.emplace_back(ctx_ngram);
        add_weights(ctx_ngram, gguf_ngram, ngram_file_idx);
        gguf_free(gguf_ngram);
    }

    if (import_f8_e4m3()) use_mmap = false;
    {
        std::string scheme;
        const bool found = get_key("general.fp8.activations", scheme, false);
        const bool declared = scheme == "dynamic" || scheme == "static";
        const bool read_scales = fp8_precision == LLAMA_FP8_PRECISION_AUTO && (scheme == "static" || !found);
        int n_static = 0;
        std::set<const ggml_tensor *> consumed;
        std::vector<std::pair<ggml_tensor *, float>> fp8;
        for (auto & w : weights) {
            if (w.tensor->type == GGML_TYPE_F8_E4M3_KS || w.tensor->type == GGML_TYPE_F8_E4M3_B128) {
                float scale = 0.0f;
                const std::string name(w.tensor->name);
                if (const auto * is = get_weight((name.substr(0, name.rfind('.')) + ".input_scale").c_str())) {
                    if (read_scales && is->tensor->type == GGML_TYPE_F32 && ggml_nelements(is->tensor) == 1) read_scale(*is, &scale);
                    if (!std::isfinite(scale) || scale < 0.0f) scale = 0.0f;
                    consumed.insert(is->tensor);
                }
                n_static += scale > 0.0f;
                fp8.emplace_back(w.tensor, scale);
            }
        }
        const int n_fp8 = (int) fp8.size();
        const bool by_scale = !found && n_fp8 > 0 && n_static == n_fp8;
        if (!found && !by_scale) n_static = 0;
        fp8_w8a8 = fp8_precision == LLAMA_FP8_PRECISION_W8A8 || (fp8_precision == LLAMA_FP8_PRECISION_AUTO && (declared || by_scale));
        for (const auto & [tensor, scale] : fp8) {
            if (fp8_w8a8) ggml_set_input_scale(tensor, n_static && scale > 0.0f ? scale : -1.0f);
        }
        auto it = std::stable_partition(weights.begin(), weights.end(), [&consumed](const llama_tensor_weight & w) {
            return consumed.count(w.tensor) == 0;
        });
        scale_weights.insert(scale_weights.end(), it, weights.end());
        weights.erase(it, weights.end());
        if (n_fp8) {
            if (found && !declared && fp8_precision == LLAMA_FP8_PRECISION_AUTO) {
                LLAMA_LOG_WARN("%s: general.fp8.activations has the unknown value '%s'; --fp8-precision auto uses W8A16\n", __func__, scheme.c_str());
            }
            LLAMA_LOG_INFO("%s: FP8 precision %s: %s requested for %d tensors, %d with a static input scale%s\n", __func__,
                    fp8_precision == LLAMA_FP8_PRECISION_AUTO ? "auto" : fp8_w8a8 ? "w8a8" : "w8a16", fp8_w8a8 ? "W8A8" : "W8A16", n_fp8, n_static,
                    fp8_precision != LLAMA_FP8_PRECISION_AUTO ? "" : declared ? " (the file declares 8-bit activations)" :
                    by_scale ? " (each FP8 tensor of the file has an input scale)" : " (the file declares no 8-bit activations)");
        }
    }

    n_kv      = gguf_get_n_kv(meta);
    n_tensors = weights.size();

    fver = (enum llama_fver) gguf_get_version(meta);

    std::set<std::string> tensor_names;
    for (auto & w : weights) {
        n_elements += ggml_nelements(w.tensor);
        n_bytes    += ggml_nbytes(w.tensor);
        // make sure there is no duplicated tensor names
        const std::string name(w.tensor->name);
        auto found = tensor_names.find(name);
        if (found != tensor_names.end()) {
            if (w.idx == ngram_file_idx) {
                throw std::runtime_error(format("tensor '%s' is in both the model and the n-gram file %s", w.tensor->name, ngram_fname.c_str()));
            }
            throw std::runtime_error(format("invalid model: tensor '%s' is duplicated", w.tensor->name));
        }
        tensor_names.insert(name);
    }

    LLAMA_LOG_INFO("%s: loaded meta data with %d key-value pairs and %d tensors from %s (version %s)\n",
            __func__, n_kv, n_tensors, fname.c_str(), llama_file_version_name(fver));

    // determine file type based on the number of tensors for each quantization and print meta data
    // TODO: make optional
    {
        std::map<enum ggml_type, uint32_t> n_type;

        uint32_t n_type_max = 0;
        enum ggml_type type_max = GGML_TYPE_F32;

        for (int i = 0; i < n_tensors; i++) {
            const ggml_tensor * tensor = weights.at(i).tensor;
            enum ggml_type type = tensor->type;

            n_type[type]++;

            if (n_type_max < n_type[type]) {
                n_type_max = n_type[type];
                type_max   = type;
            }

            if (trace > 0) {
                const uint16_t sid = weights.at(i).idx;
                LLAMA_LOG_INFO("%s: - tensor %4d, split %2d: %32s %-8s [ %s ]\n", __func__, i, sid, ggml_get_name(tensor), ggml_type_name(type), llama_format_tensor_shape(tensor).c_str());
            }
        }

        switch (type_max) {
            case GGML_TYPE_F32:     ftype = LLAMA_FTYPE_ALL_F32;        break;
            case GGML_TYPE_F16:     ftype = LLAMA_FTYPE_MOSTLY_F16;     break;
            case GGML_TYPE_BF16:    ftype = LLAMA_FTYPE_MOSTLY_BF16;    break;
            case GGML_TYPE_F8_E4M3_KS: ftype = LLAMA_FTYPE_MOSTLY_F8_E4M3_KS; break;
            case GGML_TYPE_F8_E4M3_B128: ftype = LLAMA_FTYPE_MOSTLY_F8_E4M3_B128; break;
            case GGML_TYPE_BF16_R16:ftype = LLAMA_FTYPE_MOSTLY_BF16_R16;break;
            case GGML_TYPE_Q4_0:    ftype = LLAMA_FTYPE_MOSTLY_Q4_0;    break;
            case GGML_TYPE_Q4_1:    ftype = LLAMA_FTYPE_MOSTLY_Q4_1;    break;
            case GGML_TYPE_Q5_0:    ftype = LLAMA_FTYPE_MOSTLY_Q5_0;    break;
            case GGML_TYPE_Q5_1:    ftype = LLAMA_FTYPE_MOSTLY_Q5_1;    break;
            case GGML_TYPE_Q6_0:    ftype = LLAMA_FTYPE_MOSTLY_Q6_0;    break;
            case GGML_TYPE_Q8_0:    ftype = LLAMA_FTYPE_MOSTLY_Q8_0;    break;
            case GGML_TYPE_Q8_KV:   ftype = LLAMA_FTYPE_MOSTLY_Q8_KV;   break;
            case GGML_TYPE_Q2_K:    ftype = LLAMA_FTYPE_MOSTLY_Q2_K;    break;
            case GGML_TYPE_Q3_K:    ftype = LLAMA_FTYPE_MOSTLY_Q3_K_M;  break;
            case GGML_TYPE_Q3_K_R4: ftype = LLAMA_FTYPE_MOSTLY_Q3_K_R4; break;
            case GGML_TYPE_Q4_K:    ftype = LLAMA_FTYPE_MOSTLY_Q4_K_M;  break;
            case GGML_TYPE_Q4_K_R4: ftype = LLAMA_FTYPE_MOSTLY_Q4_K_R4; break;
            case GGML_TYPE_Q5_K:    ftype = LLAMA_FTYPE_MOSTLY_Q5_K_M;  break;
            case GGML_TYPE_Q5_K_R4: ftype = LLAMA_FTYPE_MOSTLY_Q5_K_R4; break;
            case GGML_TYPE_Q6_K:    ftype = LLAMA_FTYPE_MOSTLY_Q6_K;    break;
            case GGML_TYPE_Q6_K_R4: ftype = LLAMA_FTYPE_MOSTLY_Q6_K_R4; break;
            case GGML_TYPE_Q8_K_R8: ftype = LLAMA_FTYPE_MOSTLY_Q8_K_R8; break;
            case GGML_TYPE_Q8_K_R16:ftype = LLAMA_FTYPE_MOSTLY_Q8_K_R16;break;
            case GGML_TYPE_Q8_KV_R8: ftype = LLAMA_FTYPE_MOSTLY_Q8_KV_R8; break;
            case GGML_TYPE_IQ2_XXS: ftype = LLAMA_FTYPE_MOSTLY_IQ2_XXS; break;
            case GGML_TYPE_IQ2_XXS_R4:ftype = LLAMA_FTYPE_MOSTLY_IQ2_XXS_R4; break;
            case GGML_TYPE_IQ2_XS:  ftype = LLAMA_FTYPE_MOSTLY_IQ2_XS;  break;
            case GGML_TYPE_IQ2_XS_R4:ftype = LLAMA_FTYPE_MOSTLY_IQ2_XS_R4; break;
            case GGML_TYPE_IQ2_KS:  ftype = LLAMA_FTYPE_MOSTLY_IQ2_KS;  break;
            case GGML_TYPE_IQ2_S:   ftype = LLAMA_FTYPE_MOSTLY_IQ2_M;   break;
            case GGML_TYPE_IQ2_S_R4:ftype = LLAMA_FTYPE_MOSTLY_IQ2_M_R4;break;
            case GGML_TYPE_IQ3_XXS: ftype = LLAMA_FTYPE_MOSTLY_IQ3_XXS; break;
            case GGML_TYPE_IQ3_XXS_R4: ftype = LLAMA_FTYPE_MOSTLY_IQ3_XXS_R4; break;
            case GGML_TYPE_IQ1_KT:  ftype = LLAMA_FTYPE_MOSTLY_IQ1_KT;  break;
            case GGML_TYPE_PQ2_0:
            case GGML_TYPE_PQ2_0_R8: ftype = LLAMA_FTYPE_MOSTLY_PQ2_0; break;
            case GGML_TYPE_PTQ1_0:
            case GGML_TYPE_PTQ1_0_R8:ftype = LLAMA_FTYPE_MOSTLY_PTQ1_0;break;
            case GGML_TYPE_TQK6:     ftype = LLAMA_FTYPE_MOSTLY_TQK6;  break;
            case GGML_TYPE_TQK7:     ftype = LLAMA_FTYPE_MOSTLY_TQK7;  break;
            case GGML_TYPE_TQ2_T:    ftype = LLAMA_FTYPE_MOSTLY_TQ2_T; break;
            case GGML_TYPE_TQP5:     ftype = LLAMA_FTYPE_MOSTLY_TQP5;  break;
            case GGML_TYPE_TQP6:     ftype = LLAMA_FTYPE_MOSTLY_TQP6;  break;
            case GGML_TYPE_TQP7:     ftype = LLAMA_FTYPE_MOSTLY_TQP7;  break;
            case GGML_TYPE_IQ2_KT:  ftype = LLAMA_FTYPE_MOSTLY_IQ2_KT;  break;
            case GGML_TYPE_IQ3_KT:  ftype = LLAMA_FTYPE_MOSTLY_IQ3_KT;  break;
            case GGML_TYPE_IQ4_KT:  ftype = LLAMA_FTYPE_MOSTLY_IQ4_KT;  break;
            case GGML_TYPE_IQ1_S:   ftype = LLAMA_FTYPE_MOSTLY_IQ1_S;   break;
            case GGML_TYPE_IQ1_S_R4:ftype = LLAMA_FTYPE_MOSTLY_IQ1_S_R4;break;
            case GGML_TYPE_IQ1_M_R4:ftype = LLAMA_FTYPE_MOSTLY_IQ1_M_R4;break;
            case GGML_TYPE_IQ1_M:   ftype = LLAMA_FTYPE_MOSTLY_IQ1_M;   break;
            case GGML_TYPE_IQ1_BN:  ftype = LLAMA_FTYPE_MOSTLY_IQ1_BN;  break;
            case GGML_TYPE_IQ2_BN:  ftype = LLAMA_FTYPE_MOSTLY_IQ2_BN;  break;
            case GGML_TYPE_IQ2_BN_R4:ftype = LLAMA_FTYPE_MOSTLY_IQ2_BN_R4;break;
            case GGML_TYPE_IQ4_NL:  ftype = LLAMA_FTYPE_MOSTLY_IQ4_NL;  break;
            case GGML_TYPE_IQ4_NL_R4:ftype = LLAMA_FTYPE_MOSTLY_IQ4_NL_R4;break;
            case GGML_TYPE_IQ4_XS_R8:ftype = LLAMA_FTYPE_MOSTLY_IQ4_XS_R8;break;
            case GGML_TYPE_Q4_0_R8: ftype = LLAMA_FTYPE_MOSTLY_Q4_0_R8; break;
            case GGML_TYPE_Q2_0_R8: ftype = LLAMA_FTYPE_MOSTLY_Q2_0_R8; break;
            case GGML_TYPE_Q5_0_R4: ftype = LLAMA_FTYPE_MOSTLY_Q5_0_R4; break;
            case GGML_TYPE_Q6_0_R4: ftype = LLAMA_FTYPE_MOSTLY_Q6_0_R4; break;
            case GGML_TYPE_Q8_0_R8: ftype = LLAMA_FTYPE_MOSTLY_Q8_0_R8; break;
            case GGML_TYPE_MXFP4:   ftype = LLAMA_FTYPE_MOSTLY_MXFP4;   break;
            case GGML_TYPE_NVFP4:   ftype = LLAMA_FTYPE_MOSTLY_NVFP4;   break;
            case GGML_TYPE_NVFP4_KS:ftype = LLAMA_FTYPE_MOSTLY_NVFP4_KS;break;
            case GGML_TYPE_IQ4_XS:  ftype = LLAMA_FTYPE_MOSTLY_IQ4_XS;  break;
            case GGML_TYPE_IQ4_KS:  ftype = LLAMA_FTYPE_MOSTLY_IQ4_KS;  break;
            case GGML_TYPE_IQ4_KS_R4:ftype = LLAMA_FTYPE_MOSTLY_IQ4_KS_R4;  break;
            case GGML_TYPE_IQ5_KS_R4:ftype = LLAMA_FTYPE_MOSTLY_IQ5_KS_R4;  break;
            case GGML_TYPE_IQ3_KS_R16:ftype = LLAMA_FTYPE_MOSTLY_IQ3_KS_R16;break;
            case GGML_TYPE_IQ4_KS_R16:ftype = LLAMA_FTYPE_MOSTLY_IQ4_KS_R16;break;
            case GGML_TYPE_IQ5_KS_R16:ftype = LLAMA_FTYPE_MOSTLY_IQ5_KS_R16;break;
            case GGML_TYPE_IQ4_KSS: ftype = LLAMA_FTYPE_MOSTLY_IQ4_KSS; break;
            case GGML_TYPE_IQ4_NT:  ftype = LLAMA_FTYPE_MOSTLY_IQ4_NT;  break;
            case GGML_TYPE_IQ3_NT:  ftype = LLAMA_FTYPE_MOSTLY_IQ3_NT;  break;
            case GGML_TYPE_IQ5_KS:  ftype = LLAMA_FTYPE_MOSTLY_IQ5_KS;  break;
            case GGML_TYPE_IQ2_K:   ftype = LLAMA_FTYPE_MOSTLY_IQ2_K;   break;
            case GGML_TYPE_IQ2_K_R4:ftype = LLAMA_FTYPE_MOSTLY_IQ2_K_R4;break;
            case GGML_TYPE_IQ3_KS:  ftype = LLAMA_FTYPE_MOSTLY_IQ3_KS;  break;
            case GGML_TYPE_IQ2_KL:  ftype = LLAMA_FTYPE_MOSTLY_IQ2_KL;  break;
            case GGML_TYPE_IQ3_K:   ftype = LLAMA_FTYPE_MOSTLY_IQ3_K;   break;
            case GGML_TYPE_IQ3_K_R4:ftype = LLAMA_FTYPE_MOSTLY_IQ3_K_R4;break;
            case GGML_TYPE_IQ4_K:   ftype = LLAMA_FTYPE_MOSTLY_IQ4_K;   break;
            case GGML_TYPE_IQ4_K_R4:ftype = LLAMA_FTYPE_MOSTLY_IQ4_K_R4;break;
            case GGML_TYPE_IQ5_K:   ftype = LLAMA_FTYPE_MOSTLY_IQ5_K;   break;
            case GGML_TYPE_IQ5_K_R4:ftype = LLAMA_FTYPE_MOSTLY_IQ5_K_R4;break;
            case GGML_TYPE_IQ6_K:   ftype = LLAMA_FTYPE_MOSTLY_IQ6_K;   break;
            case GGML_TYPE_IQ3_S:   ftype = LLAMA_FTYPE_MOSTLY_IQ3_S;   break;
            case GGML_TYPE_IQ3_S_R4:ftype = LLAMA_FTYPE_MOSTLY_IQ3_S_R4;break;
            default:
                {
                     LLAMA_LOG_WARN("%s: unknown type %s\n", __func__, ggml_type_name(type_max));
                     ftype = LLAMA_FTYPE_ALL_F32;
                } break;
        }

        // this is a way to mark that we have "guessed" the file type
        ftype = (llama_ftype) (ftype | LLAMA_FTYPE_GUESSED);

        {
            const int kid = gguf_find_key(meta, "general.file_type"); // TODO: use LLM_KV
            if (kid >= 0) {
                const auto ftype_val = (llama_ftype) gguf_get_val_u32(meta, kid);
                if (llama_model_ftype_name(ftype_val) != "unknown, may not work") {
                    ftype = ftype_val;
                }
            }
        }

        LLAMA_LOG_INFO("%s: Dumping metadata keys/values. Note: KV overrides do not apply in this output.\n", __func__);

        for (int i = 0; i < n_kv; i++) {
            const char * name           = gguf_get_key(meta, i);
            const enum gguf_type type   = gguf_get_kv_type(meta, i);
            const std::string type_name =
                type == GGUF_TYPE_ARRAY
                ? format("%s[%s,%d]", gguf_type_name(type), gguf_type_name(gguf_get_arr_type(meta, i)), gguf_get_arr_n(meta, i))
                : gguf_type_name(type);

            std::string value          = gguf_kv_to_str(meta, i);
            const size_t MAX_VALUE_LEN = 40;
            if (value.size() > MAX_VALUE_LEN) {
                value = format("%s...", value.substr(0, MAX_VALUE_LEN - 3).c_str());
            }
            replace_all(value, "\n", "\\n");

            LLAMA_LOG_INFO("%s: - kv %3d: %42s %-16s = %s\n", __func__, i, name, type_name.c_str(), value.c_str());
        }

        // print type counts
        for (auto & kv : n_type) {
            if (kv.second == 0) {
                continue;
            }

            LLAMA_LOG_INFO("%s: - type %4s: %4d tensors\n", __func__, ggml_type_name(kv.first), kv.second);
        }
    }

    if (!llama_mmap::SUPPORTED) {
        LLAMA_LOG_WARN("%s: mmap is not supported on this platform\n", __func__);
        use_mmap = false;
    }
    if (repack_tensors) {
        use_mmap = false;
    }

    this->ncmoe = ncmoe;
    this->use_mmap = use_mmap;
    this->check_tensors = check_tensors;
    this->repack_tensors = repack_tensors;
    this->use_thp = use_thp;
    this->merge_qkv = merge_qkv;
    this->merge_up_gate_exps = merge_up_gate_exps;
    this->defer_experts = defer_experts;
}

llama_model_loader::~llama_model_loader() {
    if (meta) {
        gguf_free(meta);
    }
    for (auto * ctx : contexts) {
        ggml_free(ctx);
    }
}

void llama_model_loader::build_expert_tensor_index(const llama_hparams & hparams) {
    expert_tensor_index = {};

    if (hparams.n_expert == 0 || hparams.n_layer == 0) {
        return;
    }

    expert_tensor_index.file_ranges.resize(files.size());

    size_t deferred_bytes = 0;
    const llm_arch arch = get_arch();

    for (const auto & weight : weights) {
        const std::string name(weight.tensor->name);
        uint32_t layer = 0;
        if (!parse_tensor_layer_index(name, layer)) {
            continue;
        }

        if (layer >= hparams.n_layer) {
            throw std::runtime_error(format("expert tensor '%s' has invalid layer index %u", name.c_str(), layer));
        }

        // check for split expert tensors (blk.N.ffn_gate.E.weight) by name pattern,
        // since llm_tensor_type can't resolve these (two %d in the format string)
        uint32_t expert = 0;
        if (is_split_expert_tensor(name, expert)) {
            if (expert >= hparams.n_expert) {
                throw std::runtime_error(format("expert tensor '%s' has invalid expert index %u", name.c_str(), expert));
            }
        } else {
            const llm_tensor tensor_type = llm_tensor_type(arch, name, int(layer));
            if (!is_merged_expert_tensor(tensor_type)) {
                continue;
            }
        }

        const size_t tensor_bytes = ggml_nbytes(weight.tensor);
        deferred_bytes += tensor_bytes;
        expert_tensor_index.file_ranges.at(weight.idx).push_back({ weight.offs, weight.offs + tensor_bytes });
    }

    for (auto & ranges : expert_tensor_index.file_ranges) {
        coalesce_ranges(ranges);
    }

    expert_tensor_index.deferred_bytes = deferred_bytes;
    expert_tensor_index.dense_bytes = n_bytes > deferred_bytes ? n_bytes - deferred_bytes : 0;
}

bool llama_model_loader::should_defer_expert_mmaps() const {
    return defer_experts && use_mmap && !expert_tensor_index.empty();
}

bool llama_model_loader::has_anonymous_mapping() const {
    for (const auto & mapping : mappings) {
        if (mapping->is_anonymous()) {
            return true;
        }
    }
    return false;
}

void llama_model_loader::drop_mmap_expert_pages() const {
    if (!use_mmap || mappings.empty() || expert_tensor_index.file_ranges.empty()) {
        return;
    }

    const size_t n_range_sets = std::min(mappings.size(), expert_tensor_index.file_ranges.size());
    for (size_t idx = 0; idx < n_range_sets; ++idx) {
        const auto & ranges = expert_tensor_index.file_ranges[idx];
        for (const auto & range : ranges) {
            mappings[idx]->dontneed_fragment(range.first, range.last);
        }
    }
}

void llama_model_loader::build_ple_tensor_index() {
    ple_tensor_index = {};
    ple_tensor_index.file_ranges.resize(files.size());
    auto index_range = [&](uint16_t idx, size_t offs, size_t nbytes) {
        ple_tensor_index.file_ranges.at(idx).push_back({ offs, offs + nbytes });
        ple_tensor_index.deferred_bytes += nbytes;
    };

    const auto * weight = get_weight(LLM_TN(get_arch())(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight").c_str());
    if (weight != nullptr) {
        index_range(weight->idx, weight->offs, ggml_nbytes(weight->tensor));
    }

    // Engram tables are hash-indexed sparse lookups like PLE; the dense k/q/wkv stay prefetched.
    int n_engram = 0;
    for (int i = 0; i < n_tensors; ++i) {
        const std::string name = get_tensor_name(i);
        if (name.find("engram_embd.weight") == std::string::npos) {
            continue;
        }
        const auto * ew = get_weight(name.c_str());
        if (ew == nullptr) {
            continue;
        }
        index_range(ew->idx, ew->offs, ggml_nbytes(ew->tensor));
        ++n_engram;
    }
    if (n_engram > 0) {
        LLAMA_LOG_INFO("%s: indexed %d engram tables for deferred loading\n", __func__, n_engram);
    }
}

bool llama_model_loader::should_defer_ple_mmaps() const {
    return defer_ple && use_mmap && !ple_tensor_index.empty();
}

void llama_model_loader::apply_ple_mmap_policy() const {
    for (size_t idx = 0; idx < ple_tensor_index.file_ranges.size(); ++idx) {
        for (const auto & range : ple_tensor_index.file_ranges[idx]) {
            // sparse row lookups through get_rows: readahead would evict more than it fetches
            mappings[idx]->random_fragment(range.first, range.last);
            mappings[idx]->dontneed_fragment(range.first, range.last);
        }
    }
}

bool llama_model_loader::file_has_deferred_ple(int idx) const {
    if (idx < 0 || (size_t) idx >= ple_tensor_index.file_ranges.size()) {
        return false;
    }
    for (const auto & range : ple_tensor_index.file_ranges[(size_t) idx]) {
        if (!range.empty()) {
            return true;
        }
    }
    return false;
}

bool llama_model_loader::ple_range_overlaps(int idx, size_t first, size_t last) const {
    return ple_deferred_bytes_in(idx, first, last) > 0;
}

size_t llama_model_loader::ple_deferred_bytes_in(int idx, size_t first, size_t last) const {
    if (idx < 0 || (size_t) idx >= ple_tensor_index.file_ranges.size() || first >= last) {
        return 0;
    }
    size_t bytes = 0;
    for (const auto & range : ple_tensor_index.file_ranges[(size_t) idx]) {
        const size_t lo = std::max(first, range.first);
        const size_t hi = std::min(last, range.last);
        if (hi > lo) {
            bytes += hi - lo;
        }
    }
    return bytes;
}

template<typename T>
typename std::enable_if<std::is_integral<T>::value, bool>::type
llama_model_loader::get_arr_n(const std::string & key, T & result, const bool required) {
    const int kid = gguf_find_key(meta, key.c_str());

    if (kid < 0) {
        if (required) {
            throw std::runtime_error(format("key not found in model: %s", key.c_str()));
        }
        return false;
    }

    struct GGUFMeta::ArrayInfo arr_info =
        GGUFMeta::GKV<GGUFMeta::ArrayInfo>::get_kv(meta, kid);


    result = arr_info.length;
    return true;
}

template<typename T>
typename std::enable_if<std::is_integral<T>::value, bool>::type
llama_model_loader::get_arr_n(const enum llm_kv kid, T & result, const bool required) {
    return get_arr_n(llm_kv(kid), result, required);
}

template<typename T>
bool llama_model_loader::get_arr(const std::string & key, std::vector<T> & result, const bool required) {
    const int kid = gguf_find_key(meta, key.c_str());

    if (kid < 0 || gguf_get_kv_type(meta, kid) != GGUF_TYPE_ARRAY) {
        if (required) {
            throw std::runtime_error(format("array key not found in model: %s", key.c_str()));
        }
        return false;
    }

    struct GGUFMeta::ArrayInfo arr_info =
        GGUFMeta::GKV<GGUFMeta::ArrayInfo>::get_kv(meta, kid);

    switch (arr_info.gt) {
        case GGUF_TYPE_FLOAT32: GGML_ASSERT((std::is_same<T, float>::value)); break;
        case GGUF_TYPE_UINT32:
        case GGUF_TYPE_BOOL:
        case GGUF_TYPE_INT32:   GGML_ASSERT((std::is_same_v<T,  int32_t>) || (std::is_same_v<T, uint32_t>));  break;
        case GGUF_TYPE_UINT64:
        case GGUF_TYPE_INT64:   GGML_ASSERT((std::is_same_v<T,  int64_t>) || (std::is_same_v<T, uint64_t>));  break;
        default:
            throw std::runtime_error(format("%s is not a float32, int32, uint32, int64, uint64 or bool array", key.c_str()));
    }

    result.resize(arr_info.length);
    if (arr_info.gt == GGUF_TYPE_BOOL) {
        std::transform((const int8_t *)arr_info.data, (const int8_t *)arr_info.data + arr_info.length, result.begin(),
                [] (int8_t x) { return static_cast<T>(x != 0); });

    } else {
        result.assign((const T*)arr_info.data, (const T *)arr_info.data + arr_info.length);
    }

    return true;
}

bool llama_model_loader::get_arr(const std::string & key, std::vector<std::string> & result, const bool required) {
    const int kid = gguf_find_key(meta, key.c_str());

    if (kid < 0 || gguf_get_kv_type(meta, kid) != GGUF_TYPE_ARRAY) {
        if (required) {
            throw std::runtime_error(format("string array key not found in model: %s", key.c_str()));
        }
        return false;
    }
    if (gguf_get_arr_type(meta, kid) != GGUF_TYPE_STRING) {
        throw std::runtime_error(format("%s is not a string array", key.c_str()));
    }

    const size_t n = gguf_get_arr_n(meta, kid);
    result.clear();
    result.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        result.emplace_back(gguf_get_arr_str(meta, kid, i));
    }
    return true;
}

template<typename T, size_t N_MAX>
bool llama_model_loader::get_arr(const std::string & key, std::array<T, N_MAX> & result, const bool required) {
    const int kid = gguf_find_key(meta, key.c_str());

    if (kid < 0 || gguf_get_kv_type(meta, kid) != GGUF_TYPE_ARRAY) {
        if (required) {
            throw std::runtime_error(format("array key not found in model: %s", key.c_str()));
        }
        return false;
    }

    struct GGUFMeta::ArrayInfo arr_info =
        GGUFMeta::GKV<GGUFMeta::ArrayInfo>::get_kv(meta, kid);

    switch (arr_info.gt) {
        case GGUF_TYPE_FLOAT32: GGML_ASSERT((std::is_same_v<T, float>)); break;
        case GGUF_TYPE_UINT32:
        case GGUF_TYPE_BOOL:
        case GGUF_TYPE_INT32:   GGML_ASSERT((std::is_same_v<T,  int32_t>) || (std::is_same_v<T, uint32_t>));  break;
        default:
            throw std::runtime_error(format("%s is not a float32, int32 array", key.c_str()));
    }

    if (arr_info.length > N_MAX) {
        throw std::runtime_error(format("array length %u for key %s exceeds max %u", (uint32_t) arr_info.length, key.c_str(), (uint32_t) N_MAX));
    }

    if (arr_info.gt == GGUF_TYPE_BOOL) {
        std::transform((const int8_t *)arr_info.data, (const int8_t *)arr_info.data + arr_info.length, result.begin(),
                [] (int8_t x) { return static_cast<T>(x != 0); });
    } else {
        std::copy((const T*)arr_info.data, (const T *)arr_info.data + arr_info.length, result.begin());
    }

    return true;
}

template<typename T>
bool llama_model_loader::get_arr(const enum llm_kv kid, T & result, const bool required) {
    return get_arr(llm_kv(kid), result, required);
}

template<typename T>
bool llama_model_loader::get_key(const std::string & key, T & result, const bool required) {
    auto it = kv_overrides.find(key);

    const struct llama_model_kv_override * override =
        it != kv_overrides.end() ? &it->second : nullptr;

    const bool found = GGUFMeta::GKV<T>::set(meta, key, result, override);

    if (required && !found) {
        throw std::runtime_error(format("key not found in model: %s", key.c_str()));
    }

    return found;
}

template<typename T>
bool llama_model_loader::get_key(const enum llm_kv kid, T & result, const bool required) {
    return get_key(llm_kv(kid), result, required);
}

// get array of n <= N_MAX elements, or a single element repeated n times
template<typename T, size_t N_MAX>
bool llama_model_loader::get_key_or_arr(const std::string & key, std::array<T, N_MAX> & result, uint32_t n, const bool required) {
    const int kid = gguf_find_key(meta, key.c_str());

    if (kid < 0) {
        if (required) {
            throw std::runtime_error(format("key not found in model: %s", key.c_str()));
        }
        return false;
    }

    if (n > N_MAX) {
        throw std::runtime_error(format("n > N_MAX: %u > %u for key %s", (uint32_t) n, (uint32_t) N_MAX, key.c_str()));
    }

    if (gguf_get_kv_type(meta, kid) == GGUF_TYPE_ARRAY) {
        struct GGUFMeta::ArrayInfo arr_info =
            GGUFMeta::GKV<GGUFMeta::ArrayInfo>::get_kv(meta, kid);

        if (n != arr_info.length) {
            throw std::runtime_error(format("key %s has wrong array length; expected %u, got %u", key.c_str(), n, (uint32_t) arr_info.length));
        }

        return get_arr(key, result, required);
    } else {
        T value;

        bool ok = get_key(key, value, required);
        if (!ok) {
            return false;
        }

        for (uint32_t i = 0; i < n; i++) {
            result[i] = value;
        }

        return true;
    }
}

template<typename T>
bool llama_model_loader::get_key_or_arr(const enum llm_kv kid, T & result, uint32_t n, const bool required) {
    return get_key_or_arr(llm_kv(kid), result, n, required);
}

bool llama_model_loader::get_key_or_arr(enum llm_kv kid, uint32_t & result, bool required) {
    const std::string key = llm_kv(kid);

    const int id = gguf_find_key(meta, key.c_str());

    if (id < 0) {
        if (required) {
            throw std::runtime_error(format("key not found in model: %s", key.c_str()));
        }
        return false;
    }

    // throw and error if type is an array
    if (gguf_get_kv_type(meta, id) == GGUF_TYPE_ARRAY) {
        if (required) {
            throw std::runtime_error(format("expected scalar, found array for key: %s", key.c_str()));
        }
        return false;
    }

    return get_key(key, result, required);
}


const char * llama_model_loader::get_tensor_name(int i) const {
    return weights.at(i).tensor->name;
}

const llama_model_loader::llama_tensor_weight * llama_model_loader::get_weight(const char * name) const {
    for (const auto & weight : weights) {
        if (strcmp(name, weight.tensor->name) == 0) {
            return &weight;
        }
    }
    return nullptr;
}

const llama_model_loader::llama_tensor_weight & llama_model_loader::require_weight(const char * name) const {
    const llama_tensor_weight * weight = get_weight(name);
    if (!weight) {
        throw std::runtime_error(format("%s: tensor '%s' not found", __func__, name));
    }
    return *weight;
}

struct ggml_tensor * llama_model_loader::get_tensor_meta(const char * name) const {
    const auto * weight = get_weight(name);
    if (!weight) {
        return nullptr;
    }
    return weight->tensor;
}

struct ggml_tensor * llama_model_loader::require_tensor_meta(const char * name) const {
    struct ggml_tensor * tensor = get_tensor_meta(name);
    if (!tensor) {
        throw std::runtime_error(format("%s: tensor '%s' not found", __func__, name));
    }
    return tensor;
}

struct ggml_tensor * llama_model_loader::create_tensor_for(struct ggml_context * ctx, const struct ggml_tensor * cur, bool duplicated) {
    struct ggml_tensor * tensor = ggml_dup_tensor(ctx, cur);
    ggml_set_name(tensor, ggml_get_name(cur));

    if (duplicated) {
        size_data += ggml_nbytes(cur);
    } else {
        n_created++;
    }

    return tensor;
}

const struct ggml_tensor * llama_model_loader::check_tensor_dims(const std::string & name, const std::vector<int64_t> & ne, bool required) const {
    const struct ggml_tensor * cur = get_tensor_meta(name.c_str());

    if (cur == NULL) {
        if (!required) {
            return NULL;
        }
        throw std::runtime_error(format("%s: tensor '%s' not found", __func__, name.c_str()));
    }

    {
        bool is_ok = true;
        for (size_t i = 0; i < GGML_MAX_DIMS; ++i) {
            if ((i < ne.size() && ne[i] != cur->ne[i]) || (i >= ne.size() && cur->ne[i] != 1)) {
                is_ok = false;
                break;
            }
        }
        if (!is_ok) {
            throw std::runtime_error(
                    format("%s: tensor '%s' has wrong shape; expected %s, got %s",
                        __func__, name.c_str(),
                        llama_format_tensor_shape(ne).c_str(),
                        llama_format_tensor_shape(cur).c_str()));
        }
    }

    return cur;
}

struct ggml_tensor * llama_model_loader::create_tensor(struct ggml_context * ctx, const std::string & name,
        const std::vector<int64_t> & ne, int flags) {
    const struct ggml_tensor * cur = check_tensor_dims(name, ne, !(flags & TENSOR_NOT_REQUIRED));

    if (cur == NULL) {
        return NULL;
    }

    // skip unused tensors (per-tensor detail at debug level; one summary at
    // done_getting_tensors so ordinary loads are not flooded by an unused
    // NextN/MTP head)
    if (flags & TENSOR_SKIP) {
        const size_t nbytes = ggml_nbytes(cur);
        LLAMA_LOG_DEBUG("model has unused tensor %s (size = %zu bytes) -- ignoring\n", name.c_str(), nbytes);

        n_skipped++;
        size_skipped += nbytes;

        size_data -= nbytes;
        n_created++;

        return nullptr;
    }

    return create_tensor_for(ctx, cur, flags & TENSOR_DUPLICATED);
}

struct ggml_tensor * llama_model_loader::create_tensor_as_view(struct ggml_context * ctx, struct ggml_tensor * base,
        const std::string & name, const std::vector<int64_t> & ne, size_t offset, bool required) {
    const struct ggml_tensor * cur = check_tensor_dims(name, ne, required);

    if (cur == NULL) {
        return NULL;
    }

    if (cur->type != base->type) {
        throw std::runtime_error(format("%s: tensor '%s' has wrong type; expected %s, got %s", __func__, name.c_str(), ggml_type_name(base->type), ggml_type_name(cur->type)));
    }

    std::array<int64_t, GGML_MAX_DIMS> dims;
    for (size_t i = 0; i < GGML_MAX_DIMS; ++i) {
        dims[i] = i < ne.size() ? ne[i] : 1;
    }

    struct ggml_tensor * tensor = ggml_view_4d(ctx, base,
            dims[0], dims[1], dims[2], dims[3],
            cur->nb[1], cur->nb[2], cur->nb[3],
            offset);

    ggml_set_name(tensor, name.c_str());
    if (cur->type == GGML_TYPE_NVFP4_KS) {
        ggml_set_input_scale(tensor, ggml_get_input_scale(cur));
    }

    n_created++;

    return tensor;
}

void llama_model_loader::done_getting_tensors() const {
    if (n_skipped > 0) {
        LLAMA_LOG_WARN("%s: skipped %d unused tensors (%.1f MiB) -- e.g. a NextN/MTP head when MTP is not requested; per-tensor detail at debug log level\n",
                __func__, n_skipped, size_skipped / 1024.0 / 1024.0);
    }
    if (n_created != n_tensors) {
        throw std::runtime_error(format("%s: wrong number of tensors; expected %d, got %d", __func__, n_tensors, n_created));
    }
}

#if defined(__linux__)
// Decide (before the mappings exist) whether mmap-mode NUMA band placement
// will be armed later in llm_load_tensors(). If so, the whole-file
// MADV_POPULATE_READ / MAP_POPULATE must be skipped so that model pages stay
// unfaulted until each band is first-touched from its own node - file-backed
// pages ignore mbind policy at allocation time, so a bulk prefault would weld
// every page to whatever node the loader thread ran on.
// GGML_NUMA_MMAP_SPLIT=0 forces this off (restores the bulk prefault).
static bool llama_numa_mmap_split_planned(const llama_model_loader & ml) {
    const char * env = getenv("GGML_NUMA_MMAP_SPLIT");
    if (env != nullptr && env[0] == '0') {
        return false;
    }
    if (ggml_numa_mem_policy_explicit_bind()) {
        return false;
    }
    ggml_numa_ensure_topology();
    const int n_band = ggml_numa_band_count();
    if (n_band <= 1) {
        return false;
    }
    if (ml.should_defer_expert_mmaps() || ml.should_defer_ple_mmaps()) {
        // deferred tables keep file mappings around after loading; leave them alone
        return false;
    }
    static const char * k_exp_suffix[] = {
        "ffn_gate_exps.weight",
        "ffn_up_exps.weight",
        "ffn_down_exps.weight",
    };
    for (const auto & w : ml.weights) {
        ggml_tensor * t = w.tensor;
        if (t == nullptr || !w.f8_scale.empty() || !w.nvfp4_scale.empty() || w.mxfp4_repack) {
            continue; // repackables are copied, not aliased
        }
        const char * name = ggml_get_name(t);
        const size_t nl   = strlen(name);
        bool match = false;
        for (size_t s = 0; s < sizeof(k_exp_suffix)/sizeof(k_exp_suffix[0]); ++s) {
            const size_t sl = strlen(k_exp_suffix[s]);
            if (nl > sl && strcmp(name + nl - sl, k_exp_suffix[s]) == 0) {
                match = true;
                break;
            }
        }
        if (!match) {
            continue;
        }
        if (t->ne[2] < 2 || t->ne[1] < 2*n_band) continue;
        if (t->nb[1] != ggml_row_size(t->type, t->ne[0])) continue;
        if (t->nb[2] != t->ne[1]*t->nb[1]) continue;
        const size_t band_slab = (size_t)(t->ne[1]/n_band)*t->nb[1];
        if (band_slab*(size_t)t->ne[2] < (size_t)1*1024*1024 || band_slab < (size_t)64*1024) continue;
        return true;
    }
    return false;
}
#endif

void llama_model_loader::init_mappings(bool prefetch, llama_mlocks * mlock_mmaps, bool use_thp) {
    if (use_mmap) {
        mappings.reserve(files.size());
        mmaps_used.reserve(files.size());
        size_t n_deferred = 0;
#if defined(__linux__)
        numa_mmap_bandsplit = llama_numa_mmap_split_planned(*this);
        // with band placement pending, keep model pages unfaulted (see above)
        const bool numa_advice = ggml_is_numa() && !numa_mmap_bandsplit;
        const bool skip_prefetch = numa_mmap_bandsplit;
#else
        const bool numa_advice = ggml_is_numa();
        const bool skip_prefetch = false;
#endif
        if (numa_mmap_bandsplit) {
            LLAMA_LOG_INFO("%s: [numa] mmap band placement planned: skipping bulk prefault, bands will be first-touched node-local\n", __func__);
        }
        for (size_t fi = 0; fi < files.size(); ++fi) {
            const auto & file = files[fi];
            // Deferred sparse tables (PLE, engram) stay cold; faulting GBs upfront wastes IO.
            const bool deferred_file = file_has_deferred_ple((int) fi);
            if (deferred_file) {
                ++n_deferred;
            }
            const size_t file_prefetch = (prefetch && !deferred_file && !skip_prefetch) ? (size_t) -1 : 0;
            std::unique_ptr<llama_mmap> mapping(new llama_mmap(file.get(), file_prefetch, numa_advice, use_thp));
            mmaps_used.emplace_back(mapping->size(), 0);
            if (mlock_mmaps) {
                std::unique_ptr<llama_mlock> mlock_mmap(new llama_mlock());
                mlock_mmap->init(mapping->addr());
                mlock_mmaps->emplace_back(std::move(mlock_mmap));
            }
            mappings.emplace_back(std::move(mapping));
        }
        if (n_deferred > 0) {
            LLAMA_LOG_INFO("%s: %zu of %zu files hold deferred tables and skip bulk prefetch\n",
                    __func__, n_deferred, files.size());
        }
    }

    // compute the total size of all tensors for progress reporting
    for (auto & w : weights) {
        size_data += ggml_nbytes(w.tensor);
    }
}

void llama_model_loader::get_mapping_range(size_t * first, size_t * last, void ** addr, int idx, ggml_context * ctx) const {
    GGML_ASSERT(!mappings.empty());
    const auto & mapping = mappings.at(idx);

    *first = mapping->size();
    *last  = 0;
    *addr = mapping->addr();
    for (ggml_tensor * tensor = ggml_get_first_tensor(ctx); tensor; tensor = ggml_get_next_tensor(ctx, tensor)) {
        try {
            const auto * weight = get_weight(ggml_get_name(tensor));
            if (!weight) {
                continue;
            }
            if (weight->idx != idx) {
                continue;
            }
            *first = std::min(*first, weight->offs);
            *last  = std::max(*last,  weight->offs + ggml_nbytes(tensor));
        } catch(...) {
            // the tensor is not in the model
        }
    }
}

static bool valid_scale_shape(const ggml_tensor * scale, const ggml_tensor * weight) {
    return ggml_nelements(scale) == scale->ne[0] && (scale->ne[0] == 1 || scale->ne[0] == weight->ne[2]);
}

void llama_model_loader::read_scale(const llama_tensor_weight & scale, float * dst) {
    const auto to_float = ggml_internal_get_type_traits(scale.tensor->type).to_float;
    if (scale.tensor->type != GGML_TYPE_F32 && !to_float) {
        throw std::runtime_error(format("%s: tensor '%s' has type %s, which cannot be read as a scale", __func__, ggml_get_name(scale.tensor), ggml_type_name(scale.tensor->type)));
    }
    std::vector<uint8_t> raw(ggml_nbytes(scale.tensor));
    files.at(scale.idx)->seek(scale.offs, SEEK_SET);
    files.at(scale.idx)->read_raw(raw.data(), raw.size());
    if (to_float) {
        to_float(raw.data(), dst, ggml_nelements(scale.tensor));
    } else {
        memcpy(dst, raw.data(), raw.size());
    }
}

bool llama_model_loader::import_f8_e4m3() {
    int n_import = 0;
    for (const auto & w : weights) n_import += w.tensor->type == GGML_TYPE_F8_E4M3;
    if (!n_import) return false;
    auto * ctx = ggml_init({ size_t(n_import)*ggml_tensor_overhead(), nullptr, true });
    contexts.push_back(ctx);
    std::set<const ggml_tensor *> consumed;
    int n_scale = 0;
    for (auto & w : weights) {
        if (w.tensor->type != GGML_TYPE_F8_E4M3) continue;
        const std::string name(w.tensor->name);
        const std::string base = name.substr(0, name.rfind('.'));
        const auto * s = get_weight((base + ".scale").c_str());
        w.f8_scale = { 1.0f };
        if (s) {
            const int64_t n_values = ggml_nelements(s->tensor);
            if (!valid_scale_shape(s->tensor, w.tensor) && n_values != ggml_nrows(w.tensor)) {
                throw std::runtime_error(format("tensor '%s': F8_E4M3 scale '%s' must have shape [1] or [n_expert], or one value for each row", name.c_str(), s->tensor->name));
            }
            w.f8_scale.resize(n_values);
            read_scale(*s, w.f8_scale.data());
            for (float scale : w.f8_scale) {
                if (!std::isfinite(scale)) throw std::runtime_error(format("tensor '%s': F8_E4M3 scale is not finite", name.c_str()));
            }
            consumed.insert(s->tensor);
            ++n_scale;
        }
        auto * t = ggml_new_tensor(ctx, GGML_TYPE_F8_E4M3_KS, GGML_MAX_DIMS, w.tensor->ne);
        ggml_set_name(t, w.tensor->name);
        w.tensor = t;
    }
    weights.erase(std::remove_if(weights.begin(), weights.end(), [&consumed](const llama_tensor_weight & w) {
        return consumed.count(w.tensor) > 0;
    }), weights.end());
    LLAMA_LOG_INFO("%s: converted %d %s tensors to %s; consumed %d .scale tensors; mmap is off\n",
            __func__, n_import, ggml_type_name(GGML_TYPE_F8_E4M3), ggml_type_name(GGML_TYPE_F8_E4M3_KS), n_scale);
    return true;
}

bool llama_model_loader::import_expert_scales() {
    const std::string arch = get_arch_name();
    if (arch != "inkling2" && arch != "inkling2_loop") {
        return false;
    }

    // Exact block folding or requantize fallback; reject unsupported types.
    std::set<const ggml_tensor *> consumed;
    int n_fold = 0;
    for (auto & w : weights) {
        const std::string name(w.tensor->name);
        const auto * s = get_weight((name.substr(0, name.rfind('.')) + ".scale").c_str());
        if (!s || !valid_scale_shape(s->tensor, w.tensor)) {
            continue;
        }
        if (!ggml_type_can_scale_row(w.tensor->type)) {
            throw std::runtime_error(format("%s: tensor '%s' has a per-expert .scale but type %s cannot be scaled at load",
                        __func__, name.c_str(), ggml_type_name(w.tensor->type)));
        }
        const int n_scale = (int) s->tensor->ne[0];
        std::vector<float> scales(n_scale);
        read_scale(*s, scales.data());
        bool valid = true;
        for (float v : scales) {
            if (!(v > 0.0f) || !std::isfinite(v)) {
                valid = false;
                break;
            }
        }
        if (!valid) {
            LLAMA_LOG_WARN("%s: ignoring invalid per-expert scale for '%s'\n", __func__, name.c_str());
            continue;
        }
        w.expert_scale = std::move(scales);
        consumed.insert(s->tensor);
        ++n_fold;
    }

    auto it = std::stable_partition(weights.begin(), weights.end(), [&consumed](const llama_tensor_weight & w) {
        return consumed.count(w.tensor) == 0;
    });
    scale_weights.insert(scale_weights.end(), it, weights.end());
    weights.erase(it, weights.end());

    if (n_fold) {
        LLAMA_LOG_INFO("%s: folding per-expert scales into %d quantized tensors\n", __func__, n_fold);
    }
    return n_fold > 0;
}

bool llama_model_loader::import_nvfp4(llama_nvfp4_precision precision) {
    auto is_mxfp4 = [](const ggml_tensor * t) {
#ifdef GGML_USE_METAL
        GGML_UNUSED(t);
        return false;
#else
        return t->type == GGML_TYPE_MXFP4 && t->ne[0] % ggml_blck_size(GGML_TYPE_NVFP4_KS) == 0;
#endif
    };
    int n_import = 0;
    int n_native = 0;
    int n_mxfp4  = 0;
    for (const auto & w : weights) {
        n_import += w.tensor->type == GGML_TYPE_NVFP4;
        n_native += w.tensor->type == GGML_TYPE_NVFP4_KS;
        n_mxfp4  += is_mxfp4(w.tensor);
    }
    if (n_import + n_native + n_mxfp4 == 0) {
        return false;
    }
    ggml_context * ctx = nullptr;
    if (n_import + n_mxfp4) {
        ctx = ggml_init({ (n_import + n_mxfp4)*ggml_tensor_overhead(), nullptr, true });
        contexts.push_back(ctx);
    }

    constexpr char imatrix_prefix[] = "quantize.imatrix.";
    bool imatrix = false;
    for (int i = 0; i < gguf_get_n_kv(meta); ++i) {
        imatrix |= strncmp(gguf_get_key(meta, i), imatrix_prefix, sizeof(imatrix_prefix) - 1) == 0;
    }
    std::map<std::string, bool> prec_a4;
    const int names = gguf_find_key(meta, "general.tensor_extra.name");
    const int prec = gguf_find_key(meta, "general.tensor_extra.prec_a4");
    if (prec >= 0) {
        if (names < 0 || gguf_get_kv_type(meta, names) != GGUF_TYPE_ARRAY ||
                gguf_get_arr_type(meta, names) != GGUF_TYPE_STRING ||
                gguf_get_kv_type(meta, prec) != GGUF_TYPE_ARRAY || gguf_get_arr_type(meta, prec) != GGUF_TYPE_BOOL ||
                gguf_get_arr_n(meta, names) != gguf_get_arr_n(meta, prec)) {
            throw std::runtime_error("invalid general.tensor_extra.prec_a4 metadata");
        }
        std::vector<uint32_t> values;
        get_arr("general.tensor_extra.prec_a4", values);
        for (int i = 0; i < gguf_get_arr_n(meta, names); ++i) {
            prec_a4[gguf_get_arr_str(meta, names, i)] = values[i];
        }
    }

    std::set<const ggml_tensor *> consumed;
    int n_scale = 0;
    int n_input_scale = 0;
    int n_kept = 0;
    int n_repack = 0;
    for (auto & w : weights) {
        if (w.tensor->type != GGML_TYPE_NVFP4 && w.tensor->type != GGML_TYPE_NVFP4_KS && !is_mxfp4(w.tensor)) {
            continue;
        }
        const std::string name(w.tensor->name);
        const std::string base = name.substr(0, name.rfind('.'));
        float input_scale = 0.0f;
        const auto * is = get_weight((base + ".input_scale").c_str());
        const auto pa = prec_a4.find(name);
        if (precision == LLAMA_NVFP4_PRECISION_W4A4) {
            input_scale = -1.0f;
        } else if (precision == LLAMA_NVFP4_PRECISION_AUTO && is && !imatrix &&
                (pa == prec_a4.end() || pa->second)) {
            if (!valid_scale_shape(is->tensor, w.tensor)) {
                throw std::runtime_error(format("invalid input scale tensor for '%s'", name.c_str()));
            }
            const int n_scales = ggml_nelements(is->tensor);
            std::vector<float> scales(n_scales);
            read_scale(*is, scales.data());
            for (float scale : scales) {
                if (!(scale > 0.0f) || !std::isfinite(scale)) {
                    throw std::runtime_error(format("invalid input scale for '%s'", name.c_str()));
                }
                input_scale = std::max(input_scale, scale);
            }
            ++n_kept;
        }
        if (is) {
            consumed.insert(is->tensor);
            ++n_input_scale;
        }

        if (w.tensor->type == GGML_TYPE_MXFP4) {
            if (input_scale == 0.0f) {
                continue;
            }
            w.mxfp4_repack = true;
            ggml_tensor * t = ggml_new_tensor(ctx, GGML_TYPE_NVFP4_KS, GGML_MAX_DIMS, w.tensor->ne);
            ggml_set_name(t, w.tensor->name);
            w.tensor = t;
            ++n_repack;
        } else if (w.tensor->type == GGML_TYPE_NVFP4) {
            w.nvfp4_scale = { 1.0f };
            const auto * s = get_weight((base + ".scale").c_str());
            if (s && valid_scale_shape(s->tensor, w.tensor)) {
                w.nvfp4_scale.resize(s->tensor->ne[0]);
                read_scale(*s, w.nvfp4_scale.data());
                consumed.insert(s->tensor);
                ++n_scale;
            }
            ggml_tensor * t = ggml_new_tensor(ctx, GGML_TYPE_NVFP4_KS, GGML_MAX_DIMS, w.tensor->ne);
            ggml_set_name(t, w.tensor->name);
            w.tensor = t;
        }
        ggml_set_input_scale(w.tensor, input_scale);
    }

    for (auto & w : weights) {
        const std::string name(w.tensor->name);
        const auto pos = name.find(".ffn_up_exps.weight");
        if (pos == std::string::npos) continue;
        const auto * gate = get_weight((name.substr(0, pos) + ".ffn_gate_exps.weight").c_str());
        if (!gate) continue;
        const float up_scale = ggml_get_input_scale(w.tensor);
        const float gate_scale = ggml_get_input_scale(gate->tensor);
        if (up_scale > 0 && gate_scale > 0) {
            const float scale = std::max(up_scale, gate_scale);
            ggml_set_input_scale(w.tensor, scale);
            ggml_set_input_scale(gate->tensor, scale);
        }
    }

    for (const auto & w : weights) {
        const float input_scale = ggml_get_input_scale(w.tensor);
        if (input_scale != 0.0f) {
            LLAMA_LOG_INFO("%s: %s: NVFP4 precision %s, %s input scale %.9g\n",
                    __func__, w.tensor->name, precision == LLAMA_NVFP4_PRECISION_AUTO ? "auto" : "w4a4",
                    input_scale > 0 ? "static" : "dynamic", input_scale);
        }
    }

    auto it = std::stable_partition(weights.begin(), weights.end(), [&consumed](const llama_tensor_weight & w) {
        return consumed.count(w.tensor) == 0;
    });
    scale_weights.assign(it, weights.end());
    weights.erase(it, weights.end());

    if (n_import || n_input_scale) {
        LLAMA_LOG_INFO("%s: converted %d %s tensors to %s; consumed %d .scale tensors; kept %d of %d .input_scale values%s\n",
                __func__, n_import, ggml_type_name(GGML_TYPE_NVFP4), ggml_type_name(GGML_TYPE_NVFP4_KS), n_scale, n_kept, n_input_scale, n_import ? "; mmap is off" : "");
    }
    if (n_repack) {
        LLAMA_LOG_INFO("%s: repacking %d %s tensors to %s for W4A4; mmap is off\n",
                __func__, n_repack, ggml_type_name(GGML_TYPE_MXFP4), ggml_type_name(GGML_TYPE_NVFP4_KS));
    }
    return n_import + n_repack != 0;
}

static void fold_expert_scale(uint8_t * data, const ggml_tensor * cur, const std::vector<float> & scales) {
    const int64_t ne0 = cur->ne[0];
    const int64_t ne1 = cur->ne[1];
    const int64_t ne2 = cur->ne[2];
    const size_t row_size = ggml_row_size(cur->type, ne0);

    const int n_scale = (int) scales.size();
    GGML_ASSERT(n_scale == 1 || n_scale == ne2);
    for (int64_t e = 0; e < ne2; ++e) {
        const float s = scales[n_scale == 1 ? 0 : e];
        if (s == 1.0f) {
            continue;
        }
        uint8_t * pe = data + (size_t) e * ne1 * row_size;
        for (int64_t r = 0; r < ne1; ++r) {
            if (!ggml_scale_row_inplace(cur->type, pe + (size_t) r * row_size, ne0, s)) {
                throw std::runtime_error(format("cannot apply per-expert scale to '%s' rows of type %s",
                            ggml_get_name(cur), ggml_type_name(cur->type)));
            }
        }
    }
}

static void read_nvfp4_rows(const llama_model_loader::llama_tensor_weight & w, const llama_file & file, const ggml_tensor * cur, uint8_t * dst, int r0, int nrows) {
    const int    ne1     = cur->ne[1];
    const auto & scales = w.f8_scale.empty() ? w.nvfp4_scale : w.f8_scale;
    const int    n_scale = scales.size();
    const size_t row_in  = ggml_row_size(!w.f8_scale.empty() ? GGML_TYPE_F8_E4M3 : w.mxfp4_repack ? GGML_TYPE_MXFP4 : GGML_TYPE_NVFP4, cur->ne[0]);
    const size_t row_out = cur->nb[1];
    uint8_t * src = dst + nrows*(row_out - row_in);
    file.seek(w.offs + r0*row_in, SEEK_SET);
    file.read_raw(src, nrows*row_in);
    if (w.mxfp4_repack) {
        std::vector<uint8_t> row(row_in);
        int n_inexact = 0;
        for (int r = 0; r < nrows; ++r) {
            memcpy(row.data(), src + r*row_in, row_in);
            n_inexact += !ggml_mxfp4_to_nvfp4_ks(row.data(), dst + r*row_out, cur->ne[0]);
        }
        if (n_inexact) {
            LLAMA_LOG_WARN("%s: %s: %d of %d rows have block scales outside the UE4M3 range; those blocks were requantized\n",
                    __func__, ggml_get_name(cur), n_inexact, nrows);
        }
        return;
    }
    const size_t row_meta = ggml_internal_get_type_traits(cur->type).row_meta_size;
    for (int r = 0; r < nrows; ++r) {
        memmove(dst + r*row_out + row_meta, src + r*row_in, row_in);
        memset(dst + r*row_out + sizeof(float), 0, row_meta - sizeof(float));
        memcpy(dst + r*row_out, &scales[n_scale == ggml_nrows(cur) ? r0 + r : ((r0 + r)/ne1) % n_scale], sizeof(float));
    }
}

static void load_nvfp4_tensor(ggml_tensor * cur, size_t chunk_size, const llama_model_loader::llama_tensor_weight & w, const llama_file & file,
        std::vector<no_init<uint8_t>> & buf, llama_model * model, std::mutex & mutex, bool check_tensors) {
    if (cur->buffer == nullptr) {
        std::lock_guard<std::mutex> lock(mutex);
        ggml_tensor * owner = cur->view_src ? cur->view_src : cur;
        if (owner->buffer == nullptr) {
            ggml_backend_buffer_t owned = ggml_backend_buft_alloc_buffer(llama_default_buffer_type_cpu(true), ggml_nbytes(owner));
            if (owned == nullptr) {
                throw std::runtime_error(format("unable to allocate buffer for tensor '%s'", ggml_get_name(owner)));
            }
            ggml_backend_tensor_alloc(owned, owner, ggml_backend_buffer_get_base(owned));
            ggml_backend_buffer_set_usage(owned, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            model->bufs.push_back(owned);
        }
        if (cur->view_src) {
            ggml_backend_view_init(cur);
        }
    }
    const bool host  = ggml_backend_buffer_is_host(cur->buffer);
    const int  nrows = ggml_nrows(cur);
    const int  chunk = host || cur->extra ? nrows : std::max<int>(1, chunk_size/cur->nb[1]);
    for (int r0 = 0; r0 < nrows; r0 += chunk) {
        const int    nr   = std::min(chunk, nrows - r0);
        const size_t size = nr*cur->nb[1];
        if (!host) {
            buf.resize(size);
        }
        uint8_t * dst = host ? (uint8_t *) cur->data : (uint8_t *) buf.data();
        read_nvfp4_rows(w, file, cur, dst, r0, nr);
        if (check_tensors && !ggml_validate_row_data(cur->type, dst, size)) {
            throw std::runtime_error(format("tensor '%s' has invalid data", ggml_get_name(cur)));
        }
        if (!host) {
            std::lock_guard<std::mutex> lock(mutex);
            ggml_backend_tensor_set(cur, dst, r0*cur->nb[1], size);
        }
    }
}

// for backwards compatibility, does not support ggml-backend
void llama_model_loader::load_data_for(struct ggml_tensor * cur) const {
    const auto & w = require_weight(ggml_get_name(cur));

    if (!w.f8_scale.empty() || !w.nvfp4_scale.empty() || w.mxfp4_repack) {
        read_nvfp4_rows(w, *files.at(w.idx), cur, (uint8_t *) cur->data, 0, ggml_nrows(cur));
    } else if (use_mmap) {
        const auto & mapping = mappings.at(w.idx);
        if (cur->data == nullptr) {
            cur->data = (uint8_t *)mapping->addr() + w.offs;
        } else {
            memcpy(cur->data, (uint8_t *)mapping->addr() + w.offs, ggml_nbytes(cur));
        }
    } else {
        GGML_ASSERT(cur->data != nullptr);
        GGML_ASSERT(w.idx < files.size());
        const auto & file = files.at(w.idx);
        file->seek(w.offs, SEEK_SET);
        file->read_raw(cur->data, ggml_nbytes(cur));
    }

    if (!w.expert_scale.empty() && !folded_expert_scales.count(cur)) {
        GGML_ASSERT(!use_mmap);
        fold_expert_scale((uint8_t *) cur->data, cur, w.expert_scale);
        folded_expert_scales.insert(cur);
    }

    if (check_tensors && !ggml_validate_row_data(cur->type, cur->data, ggml_nbytes(cur))) {
        throw std::runtime_error(format("tensor '%s' has invalid data", ggml_get_name(cur)));
    }
}

// Returns false if canceled by progress_callback
bool llama_model_loader::load_all_data(
            struct ggml_context * ctx,
            [[maybe_unused]] llama_model * model,
            llama_buf_map & bufs_mmap,
            llama_mlocks * lmlocks,
            llama_progress_callback progress_callback,
            void * progress_callback_user_data) {
    GGML_ASSERT(size_data != 0 && "call init_mappings() first");

    std::vector<std::future<std::pair<ggml_tensor *, bool>>> validation_result;

    // Number of worker threads for cuda and host tensor loading.
    const int n_workers = getenv("LLAMA_LOAD_THREADS") ? std::max(1, atoi(getenv("LLAMA_LOAD_THREADS"))) : 8;

    std::vector<std::vector<no_init<uint8_t>>> read_bufs(n_workers);

    constexpr size_t buffer_size = 16 * 1024 * 1024; // 16MB

#if defined(GGML_USE_CUDA)
    // One pinned staging buffer per worker for async uploads

    std::vector<ggml_backend_buffer_t> host_buffers;
    std::vector<void*> host_ptrs;
    std::vector<ggml_backend_event_t> events;

#if !defined(_WIN32)
    std::vector<std::unique_ptr<llama_mmap>> split_mappings(files.size());
#endif

    ggml_backend_t cuda_backend = nullptr;
    if (!use_mmap && !check_tensors) {
        // When not using mmaped io use async uploads from pinned memory to GPU memory.
        // First determine if the CUDA backend is active, and if so, determine the device ID.
        ggml_backend_buffer_t buf = bufs_mmap.count(0) ? bufs_mmap.at(0) : nullptr;
        if (buf) {
            ggml_backend_buffer_type_t buffer_type = ggml_backend_buffer_get_type(buf);
            for (int i = 0; i < ggml_backend_cuda_get_device_count(); ++i) {
                auto * cuda_buffer_type = ggml_backend_cuda_buffer_type(i);
                if (buffer_type == cuda_buffer_type) {
                    cuda_backend = ggml_backend_cuda_init(i, nullptr, model);
                    break;
                }
            }
        }

        // If the cuda backend is active create pinned memory buffers and events for synchronization.
        if (cuda_backend) {
            for (size_t idx = 0; idx < (size_t)n_workers; ++idx) {
                host_buffers.emplace_back(ggml_backend_buft_alloc_buffer(llama_default_buffer_type_cpu(true), buffer_size));
                host_ptrs.emplace_back(ggml_backend_buffer_get_base(host_buffers[idx]));
                events.emplace_back(ggml_backend_event_new(cuda_backend));
            }
            // Force creation of the upload stream now
            ggml_backend_event_record(events[0]);
            ggml_backend_event_synchronize(events[0]);
        }
    }
#endif


#if defined(__linux__)
    // O_DIRECT path (see load_tensor). Opt-in: LLAMA_LOAD_DIRECT=1 turns it on. It bypasses the page
    // cache, so repeated loads of the same model always read from disk (bad for slow drives).
    const bool direct_io = getenv("LLAMA_LOAD_DIRECT") && atoi(getenv("LLAMA_LOAD_DIRECT")) != 0;
    std::atomic<size_t> n_direct_bytes{0};
    // Reads n_size bytes at file offset offs into dst through a 64 MiB bounce buffer (dst and offs rarely
    // share the 512-byte alignment O_DIRECT needs). Returns false if the file cannot be opened with
    // O_DIRECT (e.g. tmpfs), so the caller falls back to buffered reads; throws on read errors.
    auto direct_read = [&](int file_fd, uint8_t * dst, size_t offs, size_t n_size, const char * name) -> bool {
        constexpr size_t align = 4096;
        constexpr size_t chunk = 64u << 20;
        const std::string path = "/proc/self/fd/" + std::to_string(file_fd);
        const int fd = open(path.c_str(), O_RDONLY | O_DIRECT);
        if (fd < 0) {
            return false;
        }
        // Very large tensors (e.g. a 150 GiB per-layer embedding table) would otherwise be read by a
        // single worker at ~8 GB/s while the others are idle: split them into interleaved 64 MiB
        // chunks read by several threads (LLAMA_LOAD_DIRECT_SPLIT, default 8; 1 disables it).
        static const int n_split_max = getenv("LLAMA_LOAD_DIRECT_SPLIT") ? std::max(1, atoi(getenv("LLAMA_LOAD_DIRECT_SPLIT"))) : 8;
        const int n_split = n_size >= (size_t(16) << 30) ? n_split_max : 1;
        const size_t end   = offs + n_size;
        const size_t first = offs & ~(align - 1);
        const size_t n_chunks = (end - first + chunk - 1) / chunk;
        std::atomic<bool> ok{true};
        std::string err_msg;
        std::mutex err_mutex;
        auto read_chunks = [&](int ith) {
            std::unique_ptr<uint8_t, decltype(&std::free)> bounce((uint8_t *) std::aligned_alloc(align, chunk), &std::free);
            if (!bounce) {
                std::lock_guard<std::mutex> lock(err_mutex);
                ok = false; err_msg = "bounce buffer allocation failed";
                return;
            }
            for (size_t ic = ith; ic < n_chunks && ok; ic += n_split) {
                const size_t pos = first + ic*chunk;
                size_t done = 0;
                const size_t want = std::min(chunk, ((end - pos) + align - 1) & ~(align - 1));
                while (done < want) {
                    const ssize_t got = pread(fd, bounce.get() + done, want - done, (off_t) (pos + done));
                    if (got <= 0) {
                        const int err = errno;
                        std::lock_guard<std::mutex> lock(err_mutex);
                        ok = false; err_msg = got < 0 ? strerror(err) : "unexpected end of file";
                        return;
                    }
                    done += (size_t) got;
                    if (pos + done >= end) {
                        break;
                    }
                }
                const size_t lo = std::max(pos, offs), hi = std::min(pos + done, end);
                memcpy(dst + (lo - offs), bounce.get() + (lo - pos), hi - lo);
            }
        };
        if (n_split == 1) {
            read_chunks(0);
        } else {
            std::vector<std::thread> threads;
            for (int ith = 0; ith < n_split; ++ith) {
                threads.emplace_back(read_chunks, ith);
            }
            for (auto & t : threads) {
                t.join();
            }
        }
        close(fd);
        if (!ok) {
            throw std::runtime_error(format("direct read error in tensor '%s': %s", name, err_msg.c_str()));
        }
        n_direct_bytes.fetch_add(n_size, std::memory_order_relaxed);
        return true;
    };
    auto is_mmap_buffer = [&](ggml_backend_buffer_t buf) {
        for (const auto & it : bufs_mmap) {
            if (it.second == buf) {
                return true;
            }
        }
        return false;
    };
#endif

    // Tensors are loaded in a threadpool. A lot of the ops are serialized
    // and this is the mutex we use.
    std::mutex load_mutex;

    // Load model weights into a backing buffer:
    // * mmap:               host page cache        Serial
    // * host:               system ram             Parallel
    // * cuda:               GPU                    Parallel
    // * --split-mode graph: GPU                    Parallel
    // * rest:               All other backends,    Serial
    auto load_tensor = [&](ggml_tensor * cur, int thread_idx) -> size_t {
        const auto * weight = get_weight(ggml_get_name(cur));
        GGML_ASSERT(weight != nullptr);
        GGML_ASSERT(weight->idx < files.size());
        const size_t n_size = ggml_nbytes(cur);
        const auto file = files.at(weight->idx)->clone();

        if (!weight->f8_scale.empty() || !weight->nvfp4_scale.empty() || weight->mxfp4_repack) {
            load_nvfp4_tensor(cur, buffer_size, *weight, *file, read_bufs[thread_idx], model, load_mutex, check_tensors);
            return n_size;
        }

#if defined(__linux__)
        // Large tensors in their own host buffer (e.g. pinned CUDA_Host experts): read them with O_DIRECT
        // instead of buffered reads. When the weights fill most of RAM, buffered reads fill the page cache
        // with the remaining memory and the kernel then reclaims cache for every page copied, which caps
        // loading at ~9 GB/s; direct reads keep the RAID near its sequential rate (14 GB/s measured).
        if (direct_io && cur->buffer != nullptr && cur->data != nullptr && cur->view_src == nullptr &&
                ggml_backend_buffer_is_host(cur->buffer) && n_size >= (8u << 20) &&
                !(use_mmap && is_mmap_buffer(cur->buffer)) &&
                direct_read(files.at(weight->idx)->file_id(), (uint8_t *) cur->data, weight->offs, n_size, ggml_get_name(cur))) {
            if (check_tensors && !ggml_validate_row_data(cur->type, cur->data, n_size)) {
                throw std::runtime_error(format("tensor '%s' has invalid data", ggml_get_name(cur)));
            }
            return n_size;
        }
#endif

        // mmap. Serialized.
        if (use_mmap) {
            // Stream device tensors from disk: Windows has no per-range discard for READONLY views,
            // and on integrated GPUs the upload from the mapping is slow.
#if defined(_WIN32)
            const bool stream_from_file = cur->buffer != nullptr && !ggml_backend_buffer_is_host(cur->buffer);
            std::lock_guard<std::mutex> lock(load_mutex);
#else
            const bool stream_from_file = cur->buffer != nullptr &&
                std::find(integrated_bufts.begin(), integrated_bufts.end(), ggml_backend_buffer_get_type(cur->buffer)) != integrated_bufts.end();
            // Integrated GPU tensors load without the lock. Each worker has its own file and read buffer, and the copy uses cudaStreamPerThread.
            std::unique_lock<std::mutex> lock(load_mutex, std::defer_lock);
            if (!stream_from_file) {
                lock.lock();
            }
#endif
            // Owned buffers streamed from the file: repackables under -rtr, everything
            // not deferred under explicit --no-mmap; deferred tables stay aliased.
            if (defer_ple && !ple_tensor_index.empty() && lmlocks == nullptr &&
                    cur->buffer == nullptr && cur->view_src == nullptr && n_size > 0 &&
                    !ple_range_overlaps(weight->idx, weight->offs, weight->offs + n_size) &&
                    (defer_copy_dense || (repack_tensors && (ggml_type) iqk_repacked_type(cur) != cur->type))) {
                bool has_views = false;
                for (auto * v = ggml_get_first_tensor(ctx); v != NULL; v = ggml_get_next_tensor(ctx, v)) {
                    if (v->view_src == cur) {
                        has_views = true;
                        break;
                    }
                }
                if (!has_views) {
                    ggml_backend_buffer_t owned = ggml_backend_buft_alloc_buffer(llama_default_buffer_type_cpu(true), n_size);
                    if (owned == nullptr) {
                        throw std::runtime_error(format("unable to allocate repack buffer for tensor '%s'", ggml_get_name(cur)));
                    }
                    uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(owned);
                    file->seek(weight->offs, SEEK_SET);
                    file->read_raw(base, n_size);
                    if (check_tensors && !ggml_validate_row_data(cur->type, base, n_size)) {
                        throw std::runtime_error(format("tensor '%s' has invalid data", ggml_get_name(cur)));
                    }
                    ggml_backend_tensor_alloc(owned, cur, base);
                    ggml_backend_buffer_set_usage(owned, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                    model->bufs.push_back(owned);
                    return n_size;
                }
            }
            if (stream_from_file) {
                auto & read_buf = read_bufs[thread_idx];
                read_buf.resize(n_size);
                file->seek(weight->offs, SEEK_SET);
                file->read_raw(read_buf.data(), n_size);
                ggml_backend_tensor_set(cur, read_buf.data(), 0, n_size);
                if (check_tensors && !ggml_validate_row_data(cur->type, read_buf.data(), n_size)) {
                    throw std::runtime_error(format("tensor '%s' has invalid data", ggml_get_name(cur)));
                }
                return n_size;
            }
            const auto & mapping = mappings.at(weight->idx);
            ggml_backend_buffer_t buf_mmap = nullptr;
            if (bufs_mmap.count(weight->idx)) {
                buf_mmap = bufs_mmap.at(weight->idx);
            }
            uint8_t * data = (uint8_t *) mapping->addr() + weight->offs;

            if (check_tensors) {
                validation_result.emplace_back(std::async(std::launch::async, [cur, data, n_size] {
                            return std::make_pair(cur, ggml_validate_row_data(cur->type, data, n_size));
                            }));
            }

            // Merged views share no file range: malloc the base once if needed,
            // resolve the view, stream this slice without faulting the mapping on Windows.
            if (cur->view_src != NULL && cur->buffer == nullptr) {
                struct ggml_tensor * base = cur->view_src;
                if (base->buffer == nullptr) {
                    const size_t base_size = ggml_nbytes(base);
                    ggml_backend_buffer_t bbuf = ggml_backend_buft_alloc_buffer(llama_default_buffer_type_cpu(true), base_size);
                    if (bbuf == nullptr) {
                        throw std::runtime_error(format("unable to allocate merged base for tensor '%s'", ggml_get_name(cur)));
                    }
                    ggml_backend_tensor_alloc(bbuf, base, ggml_backend_buffer_get_base(bbuf));
                    ggml_backend_buffer_set_usage(bbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                    model->bufs.push_back(bbuf);
                    if (lmlocks) {
                        model->mlock_bufs.emplace_back(new llama_mlock);
                        auto & mlock_buf = model->mlock_bufs.back();
                        mlock_buf->init   (ggml_backend_buffer_get_base(bbuf));
                        mlock_buf->grow_to(ggml_backend_buffer_get_size(bbuf));
                    }
                }
                ggml_backend_view_init(cur);
#if defined(_WIN32)
                // File stream, not mapping: slice copies would pin tens of GB
                // of fused-expert file pages in the working set for no benefit.
                file->seek(weight->offs, SEEK_SET);
                file->read_raw(cur->data, n_size);
#else
                ggml_backend_tensor_set(cur, data, 0, n_size);
#endif
                return n_size;
            }

            GGML_ASSERT(buf_mmap || cur->data); // either we have a buffer to allocate the tensor in, or it is already allocated
            if (buf_mmap && cur->data == nullptr) {
                ggml_backend_tensor_alloc(buf_mmap, cur, data);
                if (lmlocks) {
                    const auto & lmlock = lmlocks->at(weight->idx);
                    lmlock->grow_to(weight->offs + n_size);
                }

                auto & mmap_used = mmaps_used[weight->idx];
                mmap_used.first  = std::min(mmap_used.first,  weight->offs);
                mmap_used.second = std::max(mmap_used.second, weight->offs + n_size);
            } else {
                ggml_backend_tensor_set(cur, data, 0, n_size);
            }
            return n_size;
        }

        // host. Parallel.
        if (ggml_backend_buffer_is_host(cur->buffer)) {
            file->seek(weight->offs, SEEK_SET);
            file->read_raw(cur->data, n_size);
            if (check_tensors) {
                std::lock_guard<std::mutex> lock(load_mutex);
                validation_result.emplace_back(std::async(std::launch::async, [cur, n_size] {
                            return std::make_pair(cur, ggml_validate_row_data(cur->type, cur->data, n_size));
                            }));
            }
            return n_size;
        }

        // cuda. Parallel
#if defined(GGML_USE_CUDA)
        // If cuda_backend is valid load the tensor in chunks to pinned memory and upload the buffers asynchronously to the GPU.
        if (cuda_backend) {
            file->seek(weight->offs, SEEK_SET);

            size_t bytes_read = 0;

            while (bytes_read < n_size) {
                size_t read_iteration = std::min<size_t>(buffer_size, n_size - bytes_read);

                ggml_backend_event_synchronize(events[thread_idx]);
                file->read_raw(host_ptrs[thread_idx], read_iteration);
                ggml_backend_tensor_set_async(cuda_backend, cur, host_ptrs[thread_idx], bytes_read, read_iteration);
                ggml_backend_event_record(events[thread_idx]);

                bytes_read += read_iteration;
            }
            return n_size;
        }

        // --split-mode graph. Parallel
        const char * buffer_name = ggml_backend_buffer_name(cur->buffer);
        const bool   is_probably_split_mode_graph = std::strncmp(buffer_name, GGML_CUDA_NAME, strlen(GGML_CUDA_NAME)) == 0;
        if (is_probably_split_mode_graph) {
#if !defined(_WIN32)
            llama_mmap * mapping;
            {
                std::lock_guard<std::mutex> lock(load_mutex);
                auto & m = split_mappings[weight->idx];
                if (!m) {
                    m.reset(new llama_mmap(files.at(weight->idx).get(), 0, ggml_is_numa()));
                }
                mapping = m.get();
            }
            uint8_t * data = (uint8_t *) mapping->addr() + weight->offs;
            ggml_backend_tensor_set(cur, data, 0, n_size);
            if (check_tensors && !ggml_validate_row_data(cur->type, data, n_size)) {
                throw std::runtime_error(format("tensor '%s' has invalid data", ggml_get_name(cur)));
            }
            mapping->dontneed_fragment(weight->offs, weight->offs + n_size);
            return n_size;
#else
            auto & read_buf = read_bufs[thread_idx];
            if (read_buf.capacity() > n_size) {
                read_buf = std::vector<no_init<uint8_t>>();
            }
            read_buf.resize(n_size);
            file->seek(weight->offs, SEEK_SET);
            file->read_raw(read_buf.data(), n_size);
            ggml_backend_tensor_set(cur, read_buf.data(), 0, n_size);
            if (check_tensors && !ggml_validate_row_data(cur->type, read_buf.data(), n_size)) {
                throw std::runtime_error(format("tensor '%s' has invalid data", ggml_get_name(cur)));
            }
            return n_size;
#endif
        }
#endif
        // rest. Serialized.
        {
            std::lock_guard<std::mutex> lock(load_mutex);
            auto & read_buf = read_bufs[thread_idx];
            read_buf.resize(n_size);
            file->seek(weight->offs, SEEK_SET);
            file->read_raw(read_buf.data(), n_size);
            ggml_backend_tensor_set(cur, read_buf.data(), 0, n_size);
            if (check_tensors && !ggml_validate_row_data(cur->type, read_buf.data(), n_size)) {
                throw std::runtime_error(format("tensor '%s' has invalid data", ggml_get_name(cur)));
            }
            return n_size;
        }
    };

    // An iterator that the threadpool shares to get the next tensor for loading.
    // Each thread loops over this function until there are no more tensors left to load.
    auto make_next_tensor = [&]() {
        auto cursor = std::make_shared<std::atomic<ggml_tensor *>>(ggml_get_first_tensor(ctx));
        auto next_tensor = [this, ctx, cursor]() -> ggml_tensor * {
            while (true) {
                ggml_tensor * cur = cursor->load();
                if (!cur) {
                    return nullptr;
                }
                if (!cursor->compare_exchange_weak(cur, ggml_get_next_tensor(ctx, cur))) {
                    continue;
                }

                // With split experts models get_weight can return nullptr.
                if (get_weight(ggml_get_name(cur))) {
                    return cur;
                }
            }
        };
        return next_tensor;
    };
    auto next_tensor = make_next_tensor();

    std::atomic<size_t>  loaded{size_done}; // bytes loaded so far, for the progress bar
    std::atomic<bool>    cancelled{false};
    std::atomic<bool>    failed{false};
    std::exception_ptr   first_exception;

    // threadpool worker.
    auto worker = [&](int thread_idx) {
        try {
            while (!cancelled.load() && !failed.load()) {
                if (progress_callback) {
                    const size_t done   = loaded.load(std::memory_order_relaxed);
                    std::lock_guard<std::mutex> lock(load_mutex);
                    if (!progress_callback((float) done / size_data, progress_callback_user_data)) {
                        cancelled.store(true);
                        break;
                    }
                }
                ggml_tensor * cur = next_tensor();
                if (!cur) {
                    break;
                }
                const size_t n_size = load_tensor(cur, thread_idx);
                loaded.fetch_add(n_size, std::memory_order_relaxed);
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(load_mutex);
            if (!failed.exchange(true)) {
                first_exception = std::current_exception();
            }
        }
    };

    std::vector<std::thread> pool;
    for (int thread_idx = 0; thread_idx < n_workers; ++thread_idx) {
        pool.emplace_back(worker, thread_idx);
    }
    for (auto & t : pool) {
        t.join();
    }

#if defined(__linux__)
    if (n_direct_bytes > 0) {
        LLAMA_LOG_INFO("%s: %.2f GiB read with O_DIRECT\n", __func__, n_direct_bytes.load() / 1073741824.0);
    }
#endif
    size_done = loaded.load();
    if (first_exception) {
        std::rethrow_exception(first_exception);
    }
    if (cancelled.load()) {
        return false;
    }

#if defined(GGML_USE_CUDA)
    // free temporary resources used for async cuda uploads
    if (cuda_backend) {
        for (size_t idx = 0; idx < (size_t)n_workers;++idx) {
            ggml_backend_event_synchronize(events[idx]);
            ggml_backend_event_free(events[idx]);
            ggml_backend_buffer_free(host_buffers[idx]);
        }
        ggml_backend_free(cuda_backend);
    }
#endif

    // check validation results
    bool validation_failed = false;
    for (auto & future : validation_result) {
        auto result = future.get();
        if (!result.second) {
            LLAMA_LOG_ERROR("%s: tensor '%s' has invalid data\n", __func__, ggml_get_name(result.first));
            validation_failed = true;
        }
    }
    if (validation_failed) {
        throw std::runtime_error("found tensors with invalid data");
    }

    // Fold per-expert scales into the fp16 block deltas after the data has
    // reached its final buffer. Guard against a second call for split experts.
    for (ggml_tensor * cur = ggml_get_first_tensor(ctx); cur; cur = ggml_get_next_tensor(ctx, cur)) {
        const auto * w = get_weight(ggml_get_name(cur));
        if (!w || w->expert_scale.empty() || folded_expert_scales.count(cur)) {
            continue;
        }
        if (!cur->buffer || ggml_backend_buffer_is_host(cur->buffer)) {
            GGML_ASSERT(cur->data);
            fold_expert_scale((uint8_t *) cur->data, cur, w->expert_scale);
        } else {
            std::vector<uint8_t> buf(ggml_nbytes(cur));
            ggml_backend_tensor_get(cur, buf.data(), 0, buf.size());
            fold_expert_scale(buf.data(), cur, w->expert_scale);
            ggml_backend_tensor_set(cur, buf.data(), 0, buf.size());
        }
        folded_expert_scales.insert(cur);
    }

    // check if this is the last call and do final cleanup
    if (size_done >= size_data) {
        // unmap offloaded tensors and metadata
        if (use_mmap) {
            for (uint32_t idx = 0; idx < mappings.size(); idx++) {
                const auto & mmap_used = mmaps_used.at(idx);
                auto & mapping = mappings.at(idx);
                mapping->unmap_fragment(0, mmap_used.first);
                if (mmap_used.second != 0) {
                    mapping->unmap_fragment(mmap_used.second, mapping->size());
                }
            }
        }
        if (progress_callback) {
            // Even though the model is done loading, we still honor
            // cancellation since we need to free allocations.
            return progress_callback(1.0f, progress_callback_user_data);
        }
    }

    return true;
}

template<>
bool llama_model_loader::get_key(const enum llm_kv kid, enum llama_pooling_type & result, const bool required) {
    uint32_t tmp;
    const bool found = get_key(kid, tmp, required);
    if (found) {
        result = (enum llama_pooling_type) tmp;
    } else {
        result = LLAMA_POOLING_TYPE_UNSPECIFIED;
    }
    return found;
}
template bool llama_model_loader::get_key<bool>       (enum llm_kv kid, bool & result,        bool required);
template bool llama_model_loader::get_key<float>      (enum llm_kv kid, float & result,       bool required);
template bool llama_model_loader::get_key<uint32_t>   (enum llm_kv kid, uint32_t & result,    bool required);
template bool llama_model_loader::get_key<std::string>(enum llm_kv kid, std::string & result, bool required);

template bool llama_model_loader::get_key<std::string>(const std::string & key, std::string & result, bool required);

template bool llama_model_loader::get_key_or_arr<std::array<int, 4>>(enum llm_kv kid, std::array<int, 4> & result, uint32_t n, bool required);
template bool llama_model_loader::get_key_or_arr<std::array<int32_t, 512>>(enum llm_kv kid, std::array<int32_t, 512> & result, uint32_t n, bool required);
template bool llama_model_loader::get_key_or_arr<std::array<uint32_t, 512>>(enum llm_kv kid, std::array<uint32_t, 512> & result, uint32_t n, bool required);
template bool llama_model_loader::get_key_or_arr<std::array<float, 512>>(enum llm_kv kid, std::array<float, 512> & result, uint32_t n, bool required);

template std::enable_if<std::is_integral<unsigned int>::value, bool>::type llama_model_loader::get_arr_n<unsigned int>(const std::string &, unsigned int &, bool);
template std::enable_if<std::is_integral<unsigned int>::value, bool>::type llama_model_loader::get_arr_n<unsigned int>(enum llm_kv, unsigned int&, bool);
template bool llama_model_loader::get_arr<uint32_t>(const std::string &, std::vector<uint32_t> &, bool);
template bool llama_model_loader::get_arr<int32_t>(const std::string &, std::vector<int32_t> &, bool);
template bool llama_model_loader::get_arr<float>(const std::string &, std::vector<float> &, bool);
template bool llama_model_loader::get_arr<uint64_t>(const std::string &, std::vector<uint64_t> &, bool);
template bool llama_model_loader::get_arr<std::vector<uint32_t>>(enum llm_kv, std::vector<uint32_t> &, bool);
template bool llama_model_loader::get_arr<std::vector<int32_t>>(enum llm_kv, std::vector<int32_t> &, bool);
template bool llama_model_loader::get_arr<std::vector<float>>(enum llm_kv, std::vector<float> &, bool);
template bool llama_model_loader::get_arr<std::vector<std::string>>(enum llm_kv, std::vector<std::string> &, bool);
template bool llama_model_loader::get_arr<int32_t, 8>(const std::string &, std::array<int32_t, 8> &, bool);
template bool llama_model_loader::get_arr<uint32_t, 8>(const std::string &, std::array<uint32_t, 8> &, bool);

// Prism ternary Hadamard rotations (weights are stored pre-rotated in the GGUF)
void llm_load_hadamard(llama_model_loader & ml, llama_model & model) {
    if (getenv("IK_HADAMARD_DISABLE")) {
        LLAMA_LOG_WARN("%s: disabled via IK_HADAMARD_DISABLE\n", __func__);
        return;
    }
    uint32_t version = 0;
    if (!ml.get_key("prism.hadamard.version", version, false)) {
        return;
    }
    if (version != 1 && version != 2) {
        LLAMA_LOG_WARN("%s: unsupported prism.hadamard.version %u, ignoring Hadamard rotations\n", __func__, version);
        return;
    }

    uint32_t block_size = 0;
    if (!ml.get_key("prism.hadamard.block_size", block_size, false) || block_size == 0 || (block_size & (block_size - 1)) != 0) {
        LLAMA_LOG_WARN("%s: invalid prism.hadamard.block_size, ignoring Hadamard rotations\n", __func__);
        return;
    }

    const auto get_str_arr = [&](const std::string & key) {
        std::vector<std::string> out;
        ml.get_arr(key, out, false);
        return out;
    };

    const std::vector<std::string> weight_names  = get_str_arr("prism.hadamard.weight_names");
    const std::vector<std::string> inverse_names = get_str_arr("prism.hadamard.inverse_weight_names");

    if (weight_names.empty() && inverse_names.empty()) {
        return;
    }

    std::vector<int32_t> sign_widths;
    std::vector<int32_t> sign_values;
    ml.get_arr("prism.hadamard.sign_widths", sign_widths, false);
    ml.get_arr("prism.hadamard.sign_values", sign_values, false);

    std::map<int64_t, std::vector<float>> signs_by_width;
    {
        size_t off = 0;
        for (const int32_t width : sign_widths) {
            if (width <= 0 || width % (int64_t) block_size != 0 || off + (size_t) width > sign_values.size()) {
                LLAMA_LOG_WARN("%s: invalid prism.hadamard sign width %d, ignoring Hadamard rotations\n", __func__, width);
                return;
            }
            std::vector<float> signs(width);
            for (int64_t j = 0; j < width; ++j) {
                const int32_t v = sign_values[off + j];
                if (v != 1 && v != -1) {
                    LLAMA_LOG_WARN("%s: prism.hadamard sign values must be +/-1, ignoring Hadamard rotations\n", __func__);
                    return;
                }
                signs[j] = (float) v;
            }
            signs_by_width[width] = std::move(signs);
            off += width;
        }
    }

    bool gdn_v_grouped = false;
    ml.get_key("prism.hadamard.gdn_v_grouped", gdn_v_grouped, false);

    std::set<std::string> rotated_names(weight_names.begin(), weight_names.end());
    rotated_names.insert(inverse_names.begin(), inverse_names.end());

    // Signs are created on the same buffer type (device) as the weight.
    std::map<std::string, ggml_backend_buffer_type_t> weight_buft;
    for (const auto & kv : model.tensors_by_name) {
        if (kv.second == nullptr || kv.second->buffer == nullptr || rotated_names.find(kv.first) == rotated_names.end()) {
            continue;
        }
        ggml_backend_buffer_type_t wb = ggml_backend_buffer_get_type(kv.second->buffer);
        weight_buft[kv.first] = ggml_backend_buft_is_host(wb) ? llama_default_buffer_type_cpu(true) : wb;
    }

    // One signs tensor per (width, device).
    std::map<std::pair<int64_t, ggml_backend_buffer_type_t>, ggml_tensor *> sign_tensors;

    const auto make_signs = [&](int64_t width, ggml_backend_buffer_type_t buft) -> ggml_tensor * {
        const auto key = std::make_pair(width, buft);
        const auto it = sign_tensors.find(key);
        if (it != sign_tensors.end()) {
            return it->second;
        }
        const auto sd = signs_by_width.find(width);
        if (sd == signs_by_width.end()) {
            return nullptr;
        }
        ggml_init_params params = { ggml_tensor_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(params);
        if (ctx == nullptr) {
            return nullptr;
        }
        ggml_tensor * signs = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, width);
        ggml_set_name(signs, ("prism.hadamard.signs." + std::to_string(width)).c_str());
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (buf == nullptr) {
            ggml_free(ctx);
            return nullptr;
        }
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(signs, sd->second.data(), 0, sd->second.size() * sizeof(float));

        model.ctxs.push_back(ctx);
        model.bufs.push_back(buf);
        sign_tensors[key] = signs;
        return signs;
    };

    const auto fill_transform = [&](const std::string & name) {
        llama_hadamard_transform & t = model.hadamard_map[name];
        const ggml_tensor * meta = ml.get_tensor_meta(name.c_str());
        if (meta == nullptr) {
            LLAMA_LOG_WARN("%s: prism.hadamard weight not found: %s\n", __func__, name.c_str());
            return;
        }
        const int64_t width = meta->ne[0];
        if (width <= 0 || width % (int64_t) block_size != 0) {
            LLAMA_LOG_WARN("%s: prism.hadamard weight %s has ne0=%lld, not a multiple of block %u\n",
                    __func__, name.c_str(), (long long) width, block_size);
            return;
        }
        t.block_size = block_size;
        if (!signs_by_width.empty()) {
            ggml_backend_buffer_type_t buft = llama_default_buffer_type_cpu(true);
            if (const auto wb = weight_buft.find(name); wb != weight_buft.end()) {
                buft = wb->second;
            }
            t.signs = make_signs(width, buft);
            if (t.signs == nullptr) {
                LLAMA_LOG_WARN("%s: prism.hadamard has no sign vector of width %lld for %s\n",
                        __func__, (long long) width, name.c_str());
                return;
            }
        }
        if (gdn_v_grouped && name.find(".ssm_out.") != std::string::npos) {
            const int64_t n_v = (int64_t) model.hparams.ssm_dt_rank;
            const int64_t n_k = (int64_t) model.hparams.ssm_n_group;
            if (n_v > 0 && n_k > 0 && width % n_v == 0 && n_v % n_k == 0) {
                t.perm_hd  = width / n_v;
                t.perm_nk  = n_k;
                t.perm_rep = n_v / n_k;
            }
        }
    };

    for (const auto & name : weight_names) {
        fill_transform(name);
    }
    for (const auto & name : inverse_names) {
        fill_transform(name);
    }

    LLAMA_LOG_INFO("%s: PrismML Hadamard enabled: %zu rotated weights, %u sign widths, %zu inverse rows, block %u\n",
            __func__, weight_names.size(), (uint32_t) signs_by_width.size(), inverse_names.size(), block_size);
}
