
#include "llama-hparams.h"
#include "llama-model-loader.h"
#include "llama-model.h"
#include "llama-spec-features-dflash.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <map>

#define LLAMA_MAX_EXPERTS 1024

static const std::map<llama_rope_scaling_type, const char *> LLAMA_ROPE_SCALING_TYPES = {
    { LLAMA_ROPE_SCALING_TYPE_NONE,   "none"   },
    { LLAMA_ROPE_SCALING_TYPE_LINEAR, "linear" },
    { LLAMA_ROPE_SCALING_TYPE_YARN,   "yarn"   },
};

static llama_rope_scaling_type llama_rope_scaling_type_from_string(const std::string & name) {
    for (const auto & kv : LLAMA_ROPE_SCALING_TYPES) {
        if (kv.second == name) {
            return (llama_rope_scaling_type) kv.first;
        }
    }

    return LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED;
}

const char * llama_hparams::rope_scaling_type_name(llama_rope_scaling_type type) {
    return LLAMA_ROPE_SCALING_TYPES.at(type);
}

static inline const char * llm_expert_gating_func_name(llm_expert_gating_func_type type) {
    switch (type) {
        case LLM_EXPERT_GATING_FUNC_SOFTMAX: return "softmax";
        case LLM_EXPERT_GATING_FUNC_SIGMOID: return "sigmoid";
        case LLM_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT: return "weight";
        case LLM_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS: return "sqrtsoftplus";
        default: return "none";
    }
}

static bool load_dflash_target_layer_ids(
        llama_model_loader & ml,
        const std::string & key,
        llama_hparams & hparams,
        bool required) {
    const int kid = gguf_find_key(ml.meta, key.c_str());
    if (kid < 0 || gguf_get_kv_type(ml.meta, kid) != GGUF_TYPE_ARRAY) {
        if (required) {
            throw std::runtime_error(format("array key not found in model: %s", key.c_str()));
        }
        return false;
    }

    const enum gguf_type type = gguf_get_arr_type(ml.meta, kid);
    if (type != GGUF_TYPE_UINT32 && type != GGUF_TYPE_INT32) {
        throw std::runtime_error(format("dflash: %s must be a uint32/int32 array", key.c_str()));
    }

    uint32_t n = 0;
    ml.get_arr_n(key, n, true);
    if (n == 0) {
        throw std::runtime_error(format("dflash: %s must not be empty", key.c_str()));
    }
    if (n > 8) {
        throw std::runtime_error(format("dflash: %s has %u entries, max is 8", key.c_str(), n));
    }

    hparams.dflash_n_target_layers = n;
    for (uint32_t & id : hparams.dflash_target_layer_ids) {
        id = 0;
    }

    if (type == GGUF_TYPE_INT32) {
        std::array<int32_t, 8> layer_ids = {};
        ml.get_arr(key, layer_ids, true);
        for (uint32_t i = 0; i < hparams.dflash_n_target_layers; ++i) {
            if (layer_ids[i] < 0) {
                throw std::runtime_error(format("dflash: %s contains negative layer id %d", key.c_str(), layer_ids[i]));
            }
            hparams.dflash_target_layer_ids[i] = (uint32_t) layer_ids[i];
        }
    } else {
        std::array<uint32_t, 8> layer_ids = {};
        ml.get_arr(key, layer_ids, true);
        for (uint32_t i = 0; i < hparams.dflash_n_target_layers; ++i) {
            hparams.dflash_target_layer_ids[i] = layer_ids[i];
        }
    }

    for (uint32_t i = 0; i < hparams.dflash_n_target_layers; ++i) {
        const uint32_t id = hparams.dflash_target_layer_ids[i];
        for (uint32_t j = 0; j < i; ++j) {
            if (hparams.dflash_target_layer_ids[j] == id) {
                throw std::runtime_error(format(
                    "dflash: %s contains duplicate layer id %u",
                    key.c_str(),
                    id));
            }
        }
    }

    return true;
}

static void llama_hparams_normalize_dflash_target_layer_ids(llama_hparams & hparams, [[maybe_unused]] const char * model_kind) {
    for (uint32_t i = 0; i < hparams.dflash_n_target_layers; ++i) {
        if (hparams.dflash_target_layer_ids[i] == 0) {
            // 0 marks the final output norm rather than an execution layer
            hparams.dflash_target_layer_ids[i] = (uint32_t) LLAMA_DFLASH_FINAL_LAYER_ID;
            continue;
        }
        --hparams.dflash_target_layer_ids[i];
    }
}

static void validate_dflash_hparams(llama_hparams & hparams, llm_arch arch) {
    if (hparams.dflash_block_size <= 1) {
        throw std::runtime_error(format("%s: dflash block_size must be > 1", llama_model_arch_name(arch)));
    }
    if (hparams.dflash_n_target_layers == 0) {
        throw std::runtime_error(format("%s: dflash target_layer_ids are required", llama_model_arch_name(arch)));
    }

    // DFlash feature width is target-model specific. Keep the serialized metadata intact here
    // and validate it against the live target model during DFlash init.

    if (hparams.dflash_n_target_features == 0) {
        throw std::runtime_error(format(
            "%s: dflash n_target_features must be > 0",
            llama_model_arch_name(arch)));
    }
    if (hparams.dflash_n_target_features % hparams.dflash_n_target_layers != 0) {
        throw std::runtime_error(format(
            "%s: dflash n_target_features=%u must be divisible by n_target_layers=%u",
            llama_model_arch_name(arch),
            hparams.dflash_n_target_features,
            hparams.dflash_n_target_layers));
    }
}


void llm_load_hparams(
        llama_model_loader & ml,
        llama_model & model, bool ignore_vocab) {
    auto & hparams = model.hparams;
    const gguf_context * ctx = ml.meta;

    // get metadata as string
    for (int i = 0; i < gguf_get_n_kv(ctx); i++) {
        enum gguf_type type = gguf_get_kv_type(ctx, i);
        if (type == GGUF_TYPE_ARRAY) {
            continue;
        }
        const char * name = gguf_get_key(ctx, i);
        const std::string value = gguf_kv_to_str(ctx, i);
        model.gguf_kv.emplace(name, value);
    }

    ml.get_key(LLM_KV_BLOCK_COUNT,       hparams.n_layer);

    // get general kv
    ml.get_key(LLM_KV_GENERAL_NAME, model.name, false);

    // get hparams kv
    ml.get_key(LLM_KV_VOCAB_SIZE, hparams.n_vocab, false) || ml.get_arr_n(LLM_KV_TOKENIZER_LIST, hparams.n_vocab, !ignore_vocab);

    if (model.arch == LLM_ARCH_INKLING2_LOOP && hparams.n_layer > LLAMA_MAX_LAYERS) {
        throw std::runtime_error("Inkling block count exceeds the supported layer count");
    }
    if (model.arch == LLM_ARCH_DFLASH2 || model.arch == LLM_ARCH_INKLING2_LOOP) {
        uint32_t valid_vocab;
        if (ml.get_key(LLM_KV_VOCAB_SIZE_UNPADDED, valid_vocab, model.arch == LLM_ARCH_INKLING2_LOOP)) {
            if (valid_vocab == 0 || valid_vocab > hparams.n_vocab) {
                throw std::runtime_error("invalid unpadded vocabulary size");
            }
            hparams.n_vocab_model = hparams.n_vocab;
            hparams.n_vocab = valid_vocab;
        }
    }

    // everything past this point is not vocab-related
    if (hparams.vocab_only) {
        return;
    }
    if (hparams.n_layer > LLAMA_MAX_LAYERS) {
        throw std::runtime_error("block count exceeds the supported layer count");
    }

    ml.get_key(LLM_KV_CONTEXT_LENGTH,    hparams.n_ctx_train);
    ml.get_key(LLM_KV_EMBEDDING_LENGTH,  hparams.n_embd);
    ml.get_key(LLM_KV_EMBEDDING_LENGTH_OUT, hparams.n_embd_out, false);
    if (hparams.n_embd_out == 0) {
        hparams.n_embd_out = hparams.n_embd;
    }
    ml.get_key(LLM_KV_EXPERT_COUNT,      hparams.n_expert,      false);
    // expert_used_count may be a scalar OR a per-layer array (Nemotron "Puzzle");
    // get_key() throws on a type mismatch, so read the array form directly
    ml.get_key_or_arr(LLM_KV_EXPERT_USED_COUNT, hparams.n_expert_used_arr, hparams.n_layer, false);
    for (uint32_t i = 0; i < hparams.n_layer; ++i) {
        if (hparams.n_expert_used_arr[i] > hparams.n_expert_used) {
            hparams.n_expert_used = hparams.n_expert_used_arr[i];
        }
    }

    GGML_ASSERT(hparams.n_expert <= LLAMA_MAX_EXPERTS);
    GGML_ASSERT(hparams.n_expert_used <= hparams.n_expert);
    if (hparams.n_expert > 0) {
        GGML_ASSERT(hparams.n_expert_used > 0);
    } else {
        GGML_ASSERT(hparams.n_expert_used == 0);
    }

    // zero-out the per-layer hparams
    std::fill(hparams.n_head_arr.begin(),    hparams.n_head_arr.end(),    0);
    std::fill(hparams.n_head_kv_arr.begin(), hparams.n_head_kv_arr.end(), 0);
    std::fill(hparams.n_ff_arr.begin(),      hparams.n_ff_arr.end(),      0);
    std::fill(hparams.swa_layers.begin(),    hparams.swa_layers.end(),    0);
    std::fill(hparams.rope_pattern.begin(),  hparams.rope_pattern.end(),  1);
    std::fill(hparams.recurrent_layer_arr.begin(), hparams.recurrent_layer_arr.end(), false);

    ml.get_key_or_arr(LLM_KV_FEED_FORWARD_LENGTH,  hparams.n_ff_arr,   hparams.n_layer, false);
    ml.get_key_or_arr(LLM_KV_ATTENTION_HEAD_COUNT, hparams.n_head_arr, hparams.n_layer, false);

    // n_head_kv is optional, default to n_head
    hparams.n_head_kv_arr = hparams.n_head_arr;

    ml.get_key_or_arr(LLM_KV_ATTENTION_HEAD_COUNT_KV, hparams.n_head_kv_arr, hparams.n_layer, false);

    bool rope_finetuned = false;
    ml.get_key(LLM_KV_ROPE_SCALING_FINETUNED, rope_finetuned, false);
    hparams.rope_finetuned = rope_finetuned;

    hparams.n_ctx_orig_yarn = hparams.n_ctx_train;
    ml.get_key(LLM_KV_ROPE_SCALING_ORIG_CTX_LEN, hparams.n_ctx_orig_yarn, false);

    // rope_freq_base (optional)
    hparams.rope_freq_base_train = 10000.0f;
    ml.get_key(LLM_KV_ROPE_FREQ_BASE, hparams.rope_freq_base_train, false);

    std::string rope_scaling("linear");
    ml.get_key(LLM_KV_ROPE_SCALING_TYPE, rope_scaling, false);
    hparams.rope_scaling_type_train = llama_rope_scaling_type_from_string(rope_scaling);
    GGML_ASSERT(hparams.rope_scaling_type_train != LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED);

    // rope_freq_scale (inverse of the kv) is optional
    float ropescale = 0.0f;
    if (!ml.get_key(LLM_KV_ROPE_SCALING_FACTOR, ropescale, false)) {
        // try the old key name
        ml.get_key(LLM_KV_ROPE_SCALE_LINEAR, ropescale, false);
    }
    hparams.rope_freq_scale_train = ropescale == 0.0f ? 1.0f : 1.0f/ropescale;

    // by default assume that the sliding-window layers use the same scaling type as the non-sliding-window layers
    hparams.rope_freq_base_train_swa  = hparams.rope_freq_base_train;
    hparams.rope_freq_scale_train_swa = hparams.rope_freq_scale_train;

    ml.get_key(LLM_KV_ROPE_SCALING_ATTN_FACTOR, hparams.rope_attn_factor, false);

    // non-transformer models do not have attention heads
    if (hparams.n_head() > 0) {
        // gpt-neox n_rot = rotary_pct * (n_embd / n_head)
        // gpt-j n_rot = rotary_dim

        hparams.n_embd_head_k_full = hparams.n_embd / hparams.n_head();
        ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH, hparams.n_embd_head_k_full, false);

        hparams.n_embd_head_v_full = hparams.n_embd / hparams.n_head();
        ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH, hparams.n_embd_head_v_full, false);

        // sanity check for n_rot (optional)
        hparams.n_rot = hparams.n_embd_head_k_full;

        ml.get_key(LLM_KV_ROPE_DIMENSION_COUNT, hparams.n_rot, false);

        if (model.arch == LLM_ARCH_LLAMA || model.arch == LLM_ARCH_FALCON || model.arch == LLM_ARCH_BITNET_25 || model.arch == LLM_ARCH_BITNET_B158 || model.arch == LLM_ARCH_DECI) {
            if (hparams.n_rot != hparams.n_embd_head_k_full) {
                throw std::runtime_error(format("invalid n_rot: %u, expected %u", hparams.n_rot, hparams.n_embd_head_k_full));
            }
        }
    } else {
        hparams.n_rot = 0;
        hparams.n_embd_head_k_full = 0;
        hparams.n_embd_head_v_full = 0;
    }

    {
        hparams.n_embd_head_k_swa = hparams.n_embd_head_k_full;
        hparams.n_embd_head_v_swa = hparams.n_embd_head_v_full;
        ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_SWA, hparams.n_embd_head_k_swa, false);
        ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_SWA, hparams.n_embd_head_v_swa, false);

        hparams.n_rot_swa = hparams.n_rot;
        ml.get_key(LLM_KV_ROPE_DIMENSION_COUNT_SWA, hparams.n_rot_swa, false);
    }

    // arch-specific KVs
    switch (model.arch) {
        case LLM_ARCH_K2_HORIZON:
            {
                // Common attention
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);

                // MoVA (Mixture-of-Values Attention) — optional for dense models
                ml.get_key(LLM_KV_ATTENTION_GROUPNORM_GROUPS,   hparams.n_norm_groups);
                ml.get_key(LLM_KV_ATTENTION_VALUE_EXPERT_COUNT,      hparams.n_value_expert, false);
                ml.get_key(LLM_KV_ATTENTION_VALUE_EXPERT_USED_COUNT, hparams.n_value_expert_used, false);
                if (hparams.n_value_expert > 0) {
                    hparams.f_norm_group_eps = hparams.f_norm_rms_eps;
                }

                // MoE expert FFN params
                ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,        hparams.n_ff_exp, false);
                ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,               hparams.n_expert_shared, false);
                ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
                ml.get_key(LLM_KV_EXPERT_GATING_FUNC,                hparams.expert_gating_func, false);
                ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,               hparams.expert_weights_norm, false);
                ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,              hparams.expert_weights_scale, false);

                // Dense/MoE layer split
                ml.get_key(LLM_KV_LEADING_DENSE_BLOCK_COUNT, hparams.n_layer_dense_lead, false);

                // Model type detection
                if (hparams.n_expert > 0) {
                    // MoE variant
                    switch (hparams.n_layer) {
                        case 48: model.type = e_model::MODEL_36B_A4B; break;
                        default: model.type = e_model::MODEL_UNKNOWN;
                    }
                } else {
                    // Dense variant
                    switch (hparams.n_layer) {
                        case 28: model.type = e_model::MODEL_1B; break;
                        case 36: model.type = hparams.n_embd == 2560 ? e_model::MODEL_4B : e_model::MODEL_7B; break;
                        default: model.type = e_model::MODEL_UNKNOWN;
                    }
                }
            } break;
        case LLM_ARCH_LLAMA:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);

                if (hparams.n_expert == 8) {
                    switch (hparams.n_layer) {
                        case 32: model.type = e_model::MODEL_8x7B; break;
                        case 56: model.type = e_model::MODEL_8x22B; break;
                        default: model.type = e_model::MODEL_UNKNOWN;
                    }
                } else {
                    switch (hparams.n_layer) {
                        case 22: model.type = e_model::MODEL_1B; break;
                        case 26: model.type = e_model::MODEL_3B; break;
                        // granite uses a vocab with len 49152
                        case 32: model.type = hparams.n_vocab == 49152 ? e_model::MODEL_3B : (hparams.n_vocab < 40000 ? e_model::MODEL_7B : e_model::MODEL_8B); break;
                        case 36: model.type = e_model::MODEL_8B; break; // granite
                        case 40: model.type = e_model::MODEL_13B; break;
                        case 48: model.type = e_model::MODEL_34B; break;
                        case 60: model.type = e_model::MODEL_30B; break;
                        case 80: model.type = hparams.n_head() == hparams.n_head_kv() ? e_model::MODEL_65B : e_model::MODEL_70B; break;
                        default: model.type = e_model::MODEL_UNKNOWN;
                    }
                }
            } break;
        case LLM_ARCH_NANBEIGE:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                ml.get_key(LLM_KV_NUM_LOOPS,            hparams.n_loops,              false);
                ml.get_key(LLM_KV_SKIP_LOOP_FINAL_NORM, hparams.skip_loop_final_norm, false);

                // n_layer is switched to n_layer_all once the tensors are created.
                GGML_ASSERT(hparams.n_loops >= 1);
                if (hparams.n_loops > 1) {
                    // size_t to avoid wrapping the product for a malformed file.
                    GGML_ASSERT((size_t) hparams.n_layer * (size_t) hparams.n_loops <= (size_t) LLAMA_MAX_LAYERS);
                    hparams.n_layer_phys = hparams.n_layer;
                    hparams.loop_start   = 0;
                    hparams.loop_end     = hparams.n_layer;
                    hparams.n_layer_all  = (uint32_t) ((size_t) hparams.n_layer * (size_t) hparams.n_loops);
                }

                switch (hparams.n_layer) {
                    case 22: model.type = e_model::MODEL_3B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_DORY:
            {
                // Dory is a looped nGPT stack: physical modules alternate attention (even) and
                // MLP (odd); the recurrent group shares weights across passes but owns a KV slot
                // per visit. It has no LayerNorm/RMSNorm, so the eps hparams carry the nGPT fold
                // constants init_std and alpha_init instead.
                ml.get_key("dory.init_std",   hparams.f_norm_eps);
                ml.get_key("dory.alpha_init", hparams.f_norm_rms_eps);
                if (!(hparams.f_norm_eps > 0.0f)) {
                    throw std::runtime_error("dory: init_std must be > 0");
                }

                uint32_t n_input = 0, n_recurrent = 0, n_output = 0;
                ml.get_key("dory.input_layer_count",     n_input);
                ml.get_key("dory.recurrent_layer_count", n_recurrent);
                ml.get_key("dory.output_layer_count",    n_output);
                ml.get_key("dory.num_loops",             hparams.n_loops);

                // sliding modules use freq_base_2; full-attention modules use freq_base
                ml.get_key("dory.rope.freq_base_2", hparams.rope_freq_base_train_swa, false);
                hparams.rope_freq_scale_train_swa = hparams.rope_freq_scale_train;
                ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW, hparams.n_swa);
                if (hparams.n_swa == 0) {
                    throw std::runtime_error("dory: sliding_window must be > 0");
                }

                const uint32_t n_phys = hparams.n_layer; // block_count counts physical modules
                if (hparams.n_loops < 1 || n_input == 0 || n_recurrent == 0 ||
                        n_input + n_recurrent + n_output != n_phys || n_phys % 2 != 0) {
                    throw std::runtime_error("dory: invalid input/recurrent/output module counts");
                }
                hparams.loop_start = n_input;
                hparams.loop_end   = n_input + n_recurrent;

                // layer_pattern: one char per attention module ('S' sliding, '*' full, '-' MLP),
                // mapped to even physical indices.
                std::string pattern;
                ml.get_key("dory.layer_pattern", pattern, false);
                const uint32_t n_attn = n_phys / 2;
                if (!pattern.empty()) {
                    std::vector<char> entries;
                    for (char c : pattern) {
                        if (c != '-') {
                            entries.push_back(c);
                        }
                    }
                    if (entries.size() != n_attn) {
                        throw std::runtime_error("dory: layer_pattern length mismatch");
                    }
                    for (uint32_t ia = 0; ia < n_attn; ++ia) {
                        if (entries[ia] != 'S' && entries[ia] != '*') {
                            throw std::runtime_error("dory: layer_pattern entries must be 'S' or '*'");
                        }
                        hparams.swa_layers[2*ia] = entries[ia] == 'S' ? 1 : 0;
                    }
                } else {
                    // default: full attention on every fourth attention module
                    for (uint32_t ia = 0; ia < n_attn; ++ia) {
                        hparams.swa_layers[2*ia] = ia % 4 == 3 ? 0 : 1;
                    }
                }
                bool any_swa = false;
                for (uint32_t i = 0; i < n_phys; ++i) {
                    any_swa |= hparams.swa_layers[i] != 0;
                }
                if (!any_swa) {
                    throw std::runtime_error("dory: no sliding-window module");
                }

                // expand loop passes into KV cache slots; weights remain shared
                const uint64_t slots = (uint64_t) n_phys + (uint64_t) (hparams.n_loops - 1) * n_recurrent;
                if (slots > LLAMA_MAX_LAYERS) {
                    throw std::runtime_error("dory: cache slots exceed LLAMA_MAX_LAYERS");
                }
                hparams.n_layer_phys = n_phys;
                hparams.n_layer_all  = (uint32_t) slots;
                hparams.skip_loop_final_norm = true; // Dory applies its own L2Norm between passes

                model.type = n_phys == 72 ? e_model::MODEL_4B : e_model::MODEL_UNKNOWN;
            } break;
        case LLM_ARCH_INKLING2_LOOP:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp);
                ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW, hparams.n_swa);
                ml.get_key_or_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.swa_layers, hparams.n_layer);
                ml.get_key(LLM_KV_SHORTCONV_L_CACHE, hparams.n_shortconv_l_cache);
                ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING, hparams.f_final_logit_softcapping);
                ml.get_key(LLM_KV_ATTN_RES_BLOCK_SIZE, hparams.attn_res_block_size);
                ml.get_key(LLM_KV_ATTENTION_RELATIVE_LENGTH, hparams.n_relative);
                ml.get_key(LLM_KV_ATTENTION_RELATIVE_EXTENT, hparams.n_relative_extent);
                ml.get_key(LLM_KV_ATTENTION_QK_CLIP, hparams.f_qk_clip);
                ml.get_key(LLM_KV_ATTENTION_RELATIVE_CLIP, hparams.f_relative_clip);
                ml.get_key(LLM_KV_ATTENTION_LOG_SCALE_FLOOR, hparams.n_log_scale_floor);
                ml.get_key(LLM_KV_ATTENTION_LOG_SCALE_ALPHA, hparams.f_log_scale_alpha);
                const bool unrolled = ml.get_arch_name() == "inkling2";
                if (unrolled) {
                    ml.get_key("inkling2.loop.core_start", hparams.loop_start);
                    ml.get_key("inkling2.loop.core_end", hparams.loop_end);
                } else {
                    ml.get_key(LLM_KV_LOOP_DOT_START, hparams.loop_start);
                    ml.get_key(LLM_KV_LOOP_DOT_END, hparams.loop_end);
                }
                ml.get_key(unrolled ? LLM_KV_NUM_LOOPS : LLM_KV_LOOP_COUNT, hparams.n_loops);
                ml.get_key(LLM_KV_LOOP_GATE_RANK, hparams.loop_gate_rank);
                ml.get_key(LLM_KV_LOOP_VARYING, hparams.loop_varying, !unrolled);

                ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE, hparams.expert_weights_scale);
                ml.get_key(LLM_KV_ACTIVATION_SITU_BETA, hparams.situ_beta);
                ml.get_key(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, hparams.situ_linear_beta);

                if (hparams.loop_varying || hparams.n_loops == 0 || hparams.loop_start >= hparams.loop_end ||
                        hparams.loop_end > hparams.n_layer) {
                    throw std::runtime_error("unsupported Inkling loop configuration");
                }
                const uint32_t core = hparams.loop_end - hparams.loop_start;
                const uint64_t repeats = uint64_t(hparams.n_loops - 1) * core;
                if (unrolled && repeats > hparams.n_layer - hparams.loop_end) {
                    throw std::runtime_error("Inkling block count does not cover the repeated core");
                }
                const uint64_t slots = unrolled ? hparams.n_layer : hparams.n_layer + repeats;
                if (slots > LLAMA_MAX_LAYERS || !hparams.attn_res_block_size || !hparams.n_log_scale_floor ||
                        !hparams.n_relative || !hparams.n_relative_extent || hparams.n_shortconv_l_cache < 2 ||
                        hparams.situ_beta <= 0 || hparams.f_final_logit_softcapping <= 0) {
                    throw std::runtime_error("invalid Inkling decoder dimensions or scales");
                }
                if (unrolled) {
                    auto fold = [&](auto & values, llm_kv key) {
                        for (uint32_t visit = hparams.loop_end; visit < slots; ++visit) {
                            const uint32_t phys = hparams.phys_layer(visit);
                            if (phys < hparams.loop_end && values[visit] != values[phys]) {
                                throw std::runtime_error(format("%s: visit %u disagrees with physical block %u",
                                            ml.llm_kv(key).c_str(), visit, phys));
                            }
                            values[phys] = values[visit];
                        }
                    };
                    fold(hparams.n_head_arr, LLM_KV_ATTENTION_HEAD_COUNT);
                    fold(hparams.n_head_kv_arr, LLM_KV_ATTENTION_HEAD_COUNT_KV);
                    fold(hparams.n_ff_arr, LLM_KV_FEED_FORWARD_LENGTH);
                    fold(hparams.n_expert_used_arr, LLM_KV_EXPERT_USED_COUNT);
                    fold(hparams.swa_layers, LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN);
                    hparams.n_layer -= repeats;
                }
                hparams.n_layer_phys = hparams.n_layer;
                hparams.n_layer_all = slots;
                hparams.expert_gating_func = LLM_EXPERT_GATING_FUNC_SIGMOID;
                hparams.expert_weights_norm = true;
            } break;
        case LLM_ARCH_LLAMA4:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,  hparams.n_ff_exp);
                ml.get_key(LLM_KV_INTERLEAVE_MOE_LAYER_STEP,   hparams.n_moe_layer_step);
                hparams.n_swa_pattern = 4;    // pattern: 3 chunked - 1 full
                hparams.n_attn_chunk  = 8192; // should this be a gguf kv? currently it's the same for Scout and Maverick
                hparams.n_swa = 1; // TODO @ngxson : this is added to trigger the SWA branch (we store the chunked attn mask in the SWA tensor), will need to clean this up later

                switch (hparams.n_expert) {
                    case 16:  model.type = MODEL_17B_16E; break;
                    case 128: model.type = MODEL_17B_128E; break;
                    default:  model.type = MODEL_UNKNOWN;
                }

                if (model.type == MODEL_17B_128E) {
                    hparams.use_kq_norm = false;
                }
            } break;
        case LLM_ARCH_DECI:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                switch (hparams.n_layer) {
                    case 32: model.type = e_model::MODEL_7B; break;
                    case 80: model.type = e_model::MODEL_70B; break;
                    case 162: model.type = e_model::MODEL_405B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_MINICPM:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);

                switch (hparams.n_layer) {
                    case 40: model.type = e_model::MODEL_2B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_MINICPM5_MOE:
            {
                if (hparams.n_embd_head_k_full != hparams.n_embd_head_v_full) {
                    throw std::runtime_error("minicpm5_moe: key and value head sizes must match");
                }
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                ml.get_key(LLM_KV_LEADING_DENSE_BLOCK_COUNT,   hparams.n_layer_dense_lead);
                // scalar or per-layer array
                ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer, false);
                for (uint32_t i = 0; i < hparams.n_layer; ++i) {
                    if (hparams.n_ff_exp_arr[i] > hparams.n_ff_exp) {
                        hparams.n_ff_exp = hparams.n_ff_exp_arr[i];
                    }
                }
                ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,         hparams.n_expert_shared);
                ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
                ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,        hparams.expert_weights_scale);
                ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,         hparams.expert_weights_norm, false);
                // default sigmoid (key omitted when it matches)
                hparams.expert_gating_func = LLM_EXPERT_GATING_FUNC_SIGMOID;
                ml.get_key(LLM_KV_EXPERT_GATING_FUNC,          hparams.expert_gating_func, false);

                if (hparams.expert_gating_func == LLM_EXPERT_GATING_FUNC_TYPE_NONE) {
                    hparams.expert_gating_func = LLM_EXPERT_GATING_FUNC_SIGMOID;
                }
                if (hparams.n_ff_shexp == 0 && hparams.n_expert_shared > 0) {
                    hparams.n_ff_shexp = hparams.n_ff_exp;
                }

                switch (hparams.n_layer) {
                    case 28: model.type = e_model::MODEL_15B_A2_5B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_GROK:
            {
                // defaults for old GGUFs
                hparams.yarn_beta_fast = 8.0f;
                hparams.f_logit_scale = 0.5773502691896257f;
                hparams.f_embedding_scale = 78.38367176906169f;
                hparams.f_attn_out_scale = 0.08838834764831845f;
                hparams.f_attn_logit_softcapping = 30.0f;
                hparams.f_router_logit_softcapping = 30.0f;
                // no final_logit_softcapping in grok-1
                hparams.f_final_logit_softcapping = 0.0f;

                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp, false);
                ml.get_key(LLM_KV_LOGIT_SCALE, hparams.f_logit_scale, false);
                ml.get_key(LLM_KV_EMBEDDING_SCALE, hparams.f_embedding_scale, false);
                ml.get_key(LLM_KV_ATTENTION_OUTPUT_SCALE, hparams.f_attn_out_scale, false);
                ml.get_key(LLM_KV_ATTN_LOGIT_SOFTCAPPING, hparams.f_attn_logit_softcapping, false);
                ml.get_key(LLM_KV_ROUTER_LOGIT_SOFTCAPPING, hparams.f_router_logit_softcapping, false);
                ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING, hparams.f_final_logit_softcapping, false);

                ml.get_key(LLM_KV_ATTENTION_TEMPERATURE_LENGTH, hparams.attn_temp_length, false);
                ml.get_key(LLM_KV_ROPE_SCALING_YARN_EXT_FACTOR, hparams.yarn_ext_factor, false);
                ml.get_key(LLM_KV_ROPE_SCALING_YARN_ATTN_FACTOR, hparams.yarn_attn_factor, false);
                ml.get_key(LLM_KV_ROPE_SCALING_YARN_BETA_FAST, hparams.yarn_beta_fast, false);
                ml.get_key(LLM_KV_ROPE_SCALING_YARN_BETA_SLOW, hparams.yarn_beta_slow, false);

                switch (hparams.n_layer) {
                    case 64: model.type = e_model::MODEL_314B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_FALCON:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS, hparams.f_norm_eps);

                switch (hparams.n_layer) {
                    case 32: model.type = e_model::MODEL_7B; break;
                    case 60: model.type = e_model::MODEL_40B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_BAICHUAN:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                switch (hparams.n_layer) {
                    case 32: model.type = e_model::MODEL_7B; break;
                    case 40: model.type = e_model::MODEL_13B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }

                if (model.type == e_model::MODEL_13B) {
                    // TODO: become GGUF KV parameter
                    hparams.f_max_alibi_bias = 8.0f;
                }
            } break;
        case LLM_ARCH_STARCODER:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS, hparams.f_norm_eps);
                switch (hparams.n_layer) {
                    case 24: model.type = e_model::MODEL_1B; break;
                    case 36: model.type = e_model::MODEL_3B; break;
                    case 42: model.type = e_model::MODEL_7B; break;
                    case 40: model.type = e_model::MODEL_15B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_REFACT:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                switch (hparams.n_layer) {
                    case 32: model.type = e_model::MODEL_1B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }

                // TODO: become GGUF KV parameter
                hparams.f_max_alibi_bias = 8.0f;
            } break;
        case LLM_ARCH_BERT:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS,    hparams.f_norm_eps);
                ml.get_key(LLM_KV_ATTENTION_CAUSAL,           hparams.causal_attn);
                ml.get_key(LLM_KV_TOKENIZER_TOKEN_TYPE_COUNT, hparams.n_vocab_type);
                ml.get_key(LLM_KV_POOLING_TYPE,               hparams.pooling_type, false);

                switch (hparams.n_layer) {
                    case 3:
                        model.type = e_model::MODEL_17M; break; // bge-micro
                    case 6:
                        model.type = e_model::MODEL_22M; break; // MiniLM-L6
                    case 12:
                        switch (hparams.n_embd) {
                            case 384: model.type = e_model::MODEL_33M; break; // MiniLM-L12, bge-small
                            case 768: model.type = e_model::MODEL_109M; break; // bge-base
                        } break;
                    case 24:
                        model.type = e_model::MODEL_335M; break; // bge-large
                }
            } break;
        case LLM_ARCH_JINA_BERT_V2:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS,    hparams.f_norm_eps);
                ml.get_key(LLM_KV_ATTENTION_CAUSAL,           hparams.causal_attn);
                ml.get_key(LLM_KV_TOKENIZER_TOKEN_TYPE_COUNT, hparams.n_vocab_type);
                ml.get_key(LLM_KV_POOLING_TYPE,               hparams.pooling_type);
                hparams.f_max_alibi_bias = 8.0f;

                switch (hparams.n_layer) {
                    case 4: model.type = e_model::MODEL_33M; break; // jina-embeddings-small
                    case 12: model.type = e_model::MODEL_137M; break; // jina-embeddings-base
                }
            } break;
        case LLM_ARCH_NOMIC_BERT:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS,    hparams.f_norm_eps);
                ml.get_key(LLM_KV_ATTENTION_CAUSAL,           hparams.causal_attn);
                ml.get_key(LLM_KV_TOKENIZER_TOKEN_TYPE_COUNT, hparams.n_vocab_type);
                ml.get_key(LLM_KV_POOLING_TYPE,               hparams.pooling_type);

                if (hparams.n_layer == 12 && hparams.n_embd == 768) {
                    model.type = e_model::MODEL_137M;
                }
            } break;
        case LLM_ARCH_BLOOM:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS, hparams.f_norm_eps);

                switch (hparams.n_layer) {
                    case 24: model.type = e_model::MODEL_1B; break;
                    case 30:
                        switch (hparams.n_embd) {
                            case 2560: model.type = e_model::MODEL_3B; break;
                            case 4096: model.type = e_model::MODEL_7B; break;
                        } break;
                }

                // TODO: become GGUF KV parameter
                hparams.f_max_alibi_bias = 8.0f;
            } break;
        case LLM_ARCH_MPT:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS,  hparams.f_norm_eps);
                ml.get_key(LLM_KV_ATTENTION_CLAMP_KQV,      hparams.f_clamp_kqv, false);
                ml.get_key(LLM_KV_ATTENTION_MAX_ALIBI_BIAS, hparams.f_max_alibi_bias);

                switch (hparams.n_layer) {
                    case 32: model.type = e_model::MODEL_7B; break;
                    case 48: model.type = e_model::MODEL_30B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_STABLELM:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS, hparams.f_norm_eps);

                switch (hparams.n_layer) {
                    case 24: model.type = e_model::MODEL_1B; break;
                    case 32: model.type = e_model::MODEL_3B; break;
                    case 40: model.type = e_model::MODEL_12B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
               }
            } break;
        case LLM_ARCH_QWEN:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);

                switch (hparams.n_layer) {
                    case 32: model.type = e_model::MODEL_7B; break;
                    case 40: model.type = e_model::MODEL_13B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_QWEN2VL:
            {
                ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS, hparams.rope_sections, 4, true);
            }
            // fall through
        case LLM_ARCH_QWEN2:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                switch (hparams.n_layer) {
                    case 24: model.type = hparams.n_embd == 1024 ? e_model::MODEL_0_5B : e_model::MODEL_1B; break;
                    case 32: model.type = e_model::MODEL_7B; break;
                    case 40: model.type = hparams.n_head() == 20 ? e_model::MODEL_4B : e_model::MODEL_13B; break;
                    case 80: model.type = e_model::MODEL_70B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_QWEN2MOE:
            {
                ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp, false);
                ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);

                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                switch (hparams.n_layer) {
                    case 24: model.type = e_model::MODEL_A2_7B; break;
                    case 28: model.type = e_model::MODEL_57B_A14B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;

        case LLM_ARCH_QWEN3:
            {
                ml.get_key(LLM_KV_POOLING_TYPE, hparams.pooling_type, false);
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                switch (hparams.n_layer) {
                    case 28: model.type = hparams.n_embd == 1024 ? e_model::MODEL_0_6B : e_model::MODEL_1_7B; break;
                    case 36: model.type = hparams.n_embd == 2560 ? e_model::MODEL_4B : e_model::MODEL_8B; break;
                    case 40: model.type = e_model::MODEL_14B; break;
                    case 64: model.type = e_model::MODEL_32B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_QWEN3VL:
            {
                ml.get_key(LLM_KV_NUM_DEEPSTACK_LAYERS, hparams.n_deepstack_layers, false);
                ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS, hparams.rope_sections, 4, true);
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                switch (hparams.n_layer) {
                    case 28: model.type = e_model::MODEL_1_7B; break;
                    case 36: model.type = hparams.n_embd == 2560 ? e_model::MODEL_4B : e_model::MODEL_8B; break;
                    case 64: model.type = e_model::MODEL_32B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
                // since vision model stacks deepstack features along feature dim
                // we also create a fake "n_embd" for text model to be the main embd + deepstack embds
                hparams.n_embd *= hparams.n_deepstack_layers + 1;
            } break;
        case LLM_ARCH_QWEN3MOE:
            {
                ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,        hparams.n_ff_exp, false);

                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                switch (hparams.n_layer) {
                    case 48: model.type = e_model::MODEL_30B_A3B; break;
                    case 94: model.type = e_model::MODEL_235B_A22B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_FLINT:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);
                ml.get_key(LLM_KV_LEADING_DENSE_BLOCK_COUNT,         hparams.n_layer_dense_lead);
                ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,        hparams.n_ff_exp);
                ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,               hparams.n_expert_shared);
                ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
                ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,              hparams.expert_weights_scale, false);
                ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,               hparams.expert_weights_norm);
                ml.get_key(LLM_KV_EXPERT_GATING_FUNC,                hparams.expert_gating_func, false);
                ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,          hparams.n_swa, false);

                // fall back to n_expert_shared routed-width experts when no shared FFN length is stored
                if (hparams.n_ff_shexp == 0 && hparams.n_expert_shared > 0) {
                    hparams.n_ff_shexp = hparams.n_ff_exp * hparams.n_expert_shared;
                }

                if (hparams.n_swa > 0) {
                    hparams.rope_freq_base_train_swa  = hparams.rope_freq_base_train;
                    hparams.rope_freq_scale_train_swa = 1; //hparams.rope_freq_scale_train;

                    ml.get_key_or_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.swa_layers, hparams.n_layer, false);
                    ml.get_key(LLM_KV_ROPE_FREQ_BASE_SWA, hparams.rope_freq_base_train_swa, false);
                }

                ml.get_key_or_arr(LLM_KV_ATTENTION_ROPE_PATTERN, hparams.rope_pattern, hparams.n_layer, false);

                model.type = e_model::MODEL_UNKNOWN;
            } break;
        case LLM_ARCH_MELLUM:
            {
                ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,  hparams.n_ff_exp);
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,    hparams.n_swa, false);

                if (hparams.n_swa > 0) {
                    hparams.rope_freq_base_train_swa  = hparams.rope_freq_base_train;
                    hparams.rope_freq_scale_train_swa = 1; //hparams.rope_freq_scale_train;

                    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.swa_layers, hparams.n_layer, false)) {
                        for (uint32_t i = 0; i < hparams.n_layer; ++i) {
                            hparams.swa_layers[i] = ((i + 1) % 4 != 0);
                        }
                    }

                    ml.get_key(LLM_KV_ROPE_FREQ_BASE_SWA, hparams.rope_freq_base_train_swa, false);
                }

                switch (hparams.n_layer) {
                    case 28: model.type = e_model::MODEL_12B_A2_5B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_MAPLE:
            {
                ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,  hparams.n_ff_exp);
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,    hparams.n_swa, false);

                if (hparams.n_swa > 0) {
                    hparams.rope_freq_base_train_swa  = hparams.rope_freq_base_train;
                    hparams.rope_freq_scale_train_swa = 1; //hparams.rope_freq_scale_train;

                    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.swa_layers, hparams.n_layer, false)) {
                        for (uint32_t i = 0; i < hparams.n_layer; ++i) {
                            hparams.swa_layers[i] = ((i + 1) % 4 != 0);
                        }
                    }

                    ml.get_key(LLM_KV_ROPE_FREQ_BASE_SWA, hparams.rope_freq_base_train_swa, false);
                }

                hparams.expert_gating_func = LLM_EXPERT_GATING_FUNC_SOFTMAX;
                ml.get_key(LLM_KV_EXPERT_GATING_FUNC,   hparams.expert_gating_func,   false);
                hparams.expert_weights_norm = true;
                ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,  hparams.expert_weights_norm,  false);
                ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE, hparams.expert_weights_scale, false);

                ml.get_key_or_arr(LLM_KV_SWIGLU_CLAMP_EXP, hparams.swiglu_limits, hparams.n_layer, false);

                model.type = e_model::MODEL_UNKNOWN;
            } break;
        case LLM_ARCH_LFM2:
        case LLM_ARCH_LFM2MOE:
            {
                const bool is_moe = model.arch == LLM_ARCH_LFM2MOE;

                ml.get_key(LLM_KV_SHORTCONV_L_CACHE,           hparams.n_shortconv_l_cache);
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                ml.get_key(LLM_KV_ATTENTION_CAUSAL,            hparams.causal_attn, false);
                ml.get_key(LLM_KV_POOLING_TYPE,                hparams.pooling_type, false);

                // a missing pooling key (reported as UNSPECIFIED) means a plain causal LLM
                if (hparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
                    hparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
                }

                if (!hparams.causal_attn || hparams.pooling_type != LLAMA_POOLING_TYPE_NONE) {
                    throw std::runtime_error(is_moe
                            ? "LFM2-MoE: only causal LLM models are supported (VL, ColBERT, embedding and audio variants are not supported)"
                            : "LFM2: only dense causal LLM models are supported (MoE, VL, ColBERT, embedding and audio variants are not supported)");
                }

                if (hparams.n_shortconv_l_cache <= 1) {
                    throw std::runtime_error("LFM2 shortconv.l_cache must be greater than 1");
                }

                // short-conv layers have n_head_kv == 0, GQA layers have n_head_kv > 0
                for (uint32_t i = 0; i < hparams.n_layer; ++i) {
                    hparams.recurrent_layer_arr[i] = hparams.n_head_kv(i) == 0;
                }

                if (is_moe) {
                    hparams.n_layer_dense_lead = 0;
                    ml.get_key(LLM_KV_LEADING_DENSE_BLOCK_COUNT,  hparams.n_layer_dense_lead, false);
                    ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp);
                    hparams.expert_gating_func = LLM_EXPERT_GATING_FUNC_SIGMOID;
                    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,         hparams.expert_gating_func, false);
                    hparams.expert_weights_norm = true;
                    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,  hparams.expert_weights_norm,  false);
                    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE, hparams.expert_weights_scale, false);

                    if (hparams.n_expert == 0 || hparams.n_expert_used == 0) {
                        throw std::runtime_error("LFM2-MoE requires a non-zero expert count");
                    }
                    if (hparams.n_layer_dense_lead > hparams.n_layer) {
                        throw std::runtime_error("LFM2-MoE leading_dense_block_count exceeds the block count");
                    }

                    switch (hparams.n_layer) {
                        case 24: model.type = e_model::MODEL_8B_A1B;  break;
                        case 40: model.type = e_model::MODEL_24B_A2B; break;
                        default: model.type = e_model::MODEL_UNKNOWN;
                    }
                } else {
                    hparams.n_layer_dense_lead = hparams.n_layer;

                    switch (hparams.n_ff()) {
                        case 2560: model.type = e_model::MODEL_220M; break;
                        case 4608: model.type = e_model::MODEL_350M; break;
                        case 6912: model.type = e_model::MODEL_700M; break;
                        case 8192: model.type = e_model::MODEL_1_2B; break;
                        case 10752: model.type = e_model::MODEL_2_6B; break;
                        default: model.type = e_model::MODEL_UNKNOWN;
                    }
                }

                ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW, hparams.n_swa, false);
                if (hparams.n_swa > 0) {
                    hparams.rope_freq_base_train_swa = hparams.rope_freq_base_train;
                    hparams.rope_freq_scale_train_swa = 1.0f;
                    for (uint32_t i = 0; i < hparams.n_layer; ++i) {
                        hparams.swa_layers[i] = hparams.recurrent_layer_arr[i] ? 0 : 1;
                    }
                }
            } break;
        case LLM_ARCH_LFM3:
            {
                ml.get_key(LLM_KV_SHORTCONV_L_CACHE,           hparams.n_shortconv_l_cache);
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                ml.get_key(LLM_KV_ATTENTION_CAUSAL,            hparams.causal_attn, false);
                ml.get_key(LLM_KV_POOLING_TYPE,                hparams.pooling_type, false);

                if (hparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
                    hparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
                }

                if (!hparams.causal_attn || hparams.pooling_type != LLAMA_POOLING_TYPE_NONE || hparams.n_expert > 0) {
                    throw std::runtime_error("LFM3: only dense causal LLM models are supported (MoE, embedding and audio variants are not supported)");
                }
                if (hparams.n_shortconv_l_cache <= 1) {
                    throw std::runtime_error("LFM3 shortconv.l_cache must be greater than 1");
                }

                for (uint32_t i = 0; i < hparams.n_layer; ++i) {
                    hparams.recurrent_layer_arr[i] = hparams.n_head_kv(i) == 0;
                }

                ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW, hparams.n_swa, false);
                if (hparams.n_swa > 0) {
                    hparams.rope_freq_base_train_swa = hparams.rope_freq_base_train;
                    ml.get_key(LLM_KV_ROPE_FREQ_BASE_SWA, hparams.rope_freq_base_train_swa, false);
                    hparams.rope_freq_scale_train_swa = 1.0f;

                    std::array<uint32_t, LLAMA_MAX_LAYERS> pattern{};
                    if (ml.get_key_or_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, pattern, hparams.n_layer, false)) {
                        for (uint32_t i = 0; i < hparams.n_layer; ++i) {
                            hparams.swa_layers[i] = hparams.recurrent_layer_arr[i] ? 0 : (pattern[i] != 0);
                        }
                    } else {
                        for (uint32_t i = 0; i < hparams.n_layer; ++i) {
                            hparams.swa_layers[i] = hparams.recurrent_layer_arr[i] ? 0 : 1;
                        }
                    }
                } else {
                    for (uint32_t i = 0; i < hparams.n_layer; ++i) {
                        hparams.swa_layers[i] = 0;
                    }
                }

                model.type = e_model::MODEL_UNKNOWN;
            } break;
        case LLM_ARCH_QWEN3NEXT:
            {
                ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,        hparams.n_ff_exp, false);
                ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);

                ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
                ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
                ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
                ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
                ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

                // Upstream convention: every 4th layer is full attention, others are recurrent.
                for (uint32_t i = 0; i < hparams.n_layer; ++i) {
                    hparams.recurrent_layer_arr[i] = ((i + 1) % 4 != 0);
                }

                switch (hparams.n_layer) {
                    case 48: model.type = e_model::MODEL_80B_A3B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_QWEN4EXP:
            {
                ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,        hparams.n_ff_exp, false);
                ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);

                ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

                ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
                ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
                ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
                ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
                ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

                ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
                ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
                ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);

                ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,    hparams.dsv4_hc_mult);
                ml.get_key(LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);

                // the MTP handover is the wide pre-mixer residual, so the width must not depend on an appended NextN block
                if (hparams.dsv4_hc_mult > 1) {
                    const uint32_t wide = hparams.n_embd * hparams.dsv4_hc_mult;
                    if (hparams.n_embd_out != hparams.n_embd && hparams.n_embd_out != wide) {
                        throw std::runtime_error("qwen4exp: embedding_length_out must equal n_embd * hyper-connection count");
                    }
                    hparams.n_embd_out = wide;
                }

                ml.get_key(LLM_KV_NEXTN_PREDICT_LAYERS, hparams.nextn_predict_layers, false);
                if (hparams.nextn_predict_layers >= hparams.n_layer) {
                    throw std::runtime_error("qwen4exp: nextn_predict_layers must be smaller than block_count");
                }

                ml.get_key(LLM_KV_SSM_OUTPUT_GATE_SILU, hparams.ssm_output_gate_silu, false);
                {
                    std::array<int32_t, LLAMA_MAX_LAYERS> recr{};
                    const bool has_recr = ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, recr, hparams.n_layer, false);
                    uint32_t full_attn_interval = 4;
                    if (!has_recr) {
                        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
                    }
                    for (uint32_t i = 0; i < hparams.n_layer; ++i) {
                        hparams.recurrent_layer_arr[i] = has_recr ? recr[i] != 0 : ((i + 1) % full_attn_interval != 0);
                    }
                    // the MTP tail is a full-attention (QSA) layer regardless of the layer pattern
                    for (uint32_t i = hparams.n_layer - hparams.nextn_predict_layers; i < hparams.n_layer; ++i) {
                        hparams.recurrent_layer_arr[i] = false;
                    }
                }

                {
                    // block_count includes the nextn tail, but the converter's ratio array covers
                    // only the main layers; the tail inherits the last main QSA layer's ratio
                    const uint32_t n_main = hparams.n_layer - hparams.nextn_predict_layers;
                    uint32_t n_ratios = 0;
                    if (ml.get_arr_n(LLM_KV_ATTENTION_COMPRESS_RATIOS, n_ratios, false) && n_ratios >= n_main) {
                        std::vector<uint32_t> ratios;
                        ml.get_arr(ml.llm_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS), ratios);
                        const uint32_t n_copy = std::min<uint32_t>(n_ratios, hparams.n_layer);
                        std::copy_n(ratios.begin(), n_copy, hparams.dsv4_compress_ratios.begin());
                        for (uint32_t i = n_copy; i < hparams.n_layer; ++i) {
                            hparams.dsv4_compress_ratios[i] = ratios[n_main - 1];
                        }
                    }
                }

                // ple.layers is absent when the model carries no n-gram table, which leaves
                // the module inert
                {
                    uint32_t n_ple_layers = 0;
                    if (ml.get_arr_n(LLM_KV_PLE_LAYERS, n_ple_layers, false) && n_ple_layers > 0) {
                        std::vector<uint32_t> ple_layers;
                        ml.get_arr(ml.llm_kv(LLM_KV_PLE_LAYERS), ple_layers);
                        for (uint32_t il : ple_layers) {
                            if (il >= hparams.n_layer) {
                                throw std::runtime_error(format("qwen4exp: PLE layer index %u is outside block count %u", il, hparams.n_layer));
                            }
                            hparams.ple_layer_arr[il] = true;
                        }
                        ml.get_key(LLM_KV_PLE_NGRAM_SIZE,      hparams.ple_ngram_size);
                        ml.get_key(LLM_KV_PLE_HEADS_PER_NGRAM, hparams.ple_heads_per_ngram);
                        ml.get_key(LLM_KV_PLE_CONV_KERNEL,     hparams.ple_conv_kernel);
                        ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, hparams.ple_head_dim);
                        ml.get_key(LLM_KV_PLE_EOS_TOKEN_ID,    hparams.ple_eos_token_id, false);
                        ml.get_key(LLM_KV_PLE_IMAGE_TOKEN_ID,  hparams.ple_image_token_id, false);

                        hparams.ple_n_heads = (hparams.ple_ngram_size - 1) * hparams.ple_heads_per_ngram;
                        if (hparams.ple_n_heads > LLAMA_MAX_PLE_HEADS || hparams.ple_ngram_size > LLAMA_MAX_PLE_NGRAM) {
                            throw std::runtime_error("qwen4exp: PLE geometry exceeds the supported bounds");
                        }

                        std::vector<uint64_t> mults, offs, vocabs;
                        ml.get_arr(ml.llm_kv(LLM_KV_PLE_LAYER_MULTIPLIERS), mults);
                        ml.get_arr(ml.llm_kv(LLM_KV_PLE_HEAD_OFFSETS),      offs);
                        ml.get_arr(ml.llm_kv(LLM_KV_PLE_HEAD_VOCAB_SIZES),  vocabs);
                        // the derived geometry indexes these arrays, and a short one would leave
                        // zeros that reach a modulo in the host fill
                        if (mults.size()  < hparams.ple_ngram_size ||
                            offs.size()   < hparams.ple_n_heads ||
                            vocabs.size() < hparams.ple_n_heads) {
                            throw std::runtime_error("qwen4exp: the PLE arrays are shorter than the declared geometry");
                        }
                        for (size_t i = 0; i < mults.size()  && i < LLAMA_MAX_PLE_NGRAM; ++i) hparams.ple_layer_multipliers[i] = mults[i];
                        for (size_t i = 0; i < offs.size()   && i < LLAMA_MAX_PLE_HEADS; ++i) hparams.ple_head_offsets[i]      = offs[i];
                        for (size_t i = 0; i < vocabs.size() && i < LLAMA_MAX_PLE_HEADS; ++i) hparams.ple_head_vocab_sizes[i]  = vocabs[i];
                        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
                            if (hparams.ple_head_vocab_sizes[h] == 0) {
                                throw std::runtime_error("qwen4exp: a PLE head declares a zero vocabulary size");
                            }
                        }
                    }
                }

                switch (hparams.n_layer - hparams.nextn_predict_layers) {
                    case 40: model.type = hparams.n_expert > 0 ? e_model::MODEL_35B_A3B : e_model::MODEL_UNKNOWN; break;
                    case 48: model.type = e_model::MODEL_125B_A6B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_XING4_0:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_MLA,    hparams.n_embd_head_k_mla_impl);
                ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_MLA,  hparams.n_embd_head_v_mla_impl);
                ml.get_key(LLM_KV_ATTENTION_Q_LORA_RANK,       hparams.n_lora_q);
                ml.get_key(LLM_KV_ATTENTION_KV_LORA_RANK,      hparams.n_lora_kv);
                ml.get_key(LLM_KV_ATTENTION_LATENT_NORM_RMS_EPS, hparams.f_norm_rms_eps_latent, false);
                ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,  hparams.n_ff_exp);
                ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,         hparams.n_expert_shared, false);
                ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,        hparams.expert_weights_scale, false);
                ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,         hparams.expert_weights_norm, false);
                ml.get_key(LLM_KV_EXPERT_GATING_FUNC,          hparams.expert_gating_func, false);
                if (hparams.expert_gating_func == LLM_EXPERT_GATING_FUNC_TYPE_NONE) {
                    hparams.expert_gating_func = LLM_EXPERT_GATING_FUNC_SOFTMAX;
                }
                ml.get_key(LLM_KV_LEADING_DENSE_BLOCK_COUNT,   hparams.n_layer_dense_lead, false);
                ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,      hparams.dsv4_hc_mult);
                ml.get_key(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, hparams.dsv4_hc_sinkhorn_iters, false);
                ml.get_key(LLM_KV_HYPER_CONNECTION_EPSILON,    hparams.dsv4_hc_eps, false);
                ml.get_key(LLM_KV_HYPER_CONNECTION_MAGNITUDE,  hparams.hc_magnitude, false);
                ml.get_key(LLM_KV_NEXTN_PREDICT_LAYERS,        hparams.nextn_predict_layers, false);
                if (hparams.f_norm_rms_eps_latent == 0.0f) {
                    hparams.f_norm_rms_eps_latent = hparams.f_norm_rms_eps;
                }
                if (hparams.dsv4_hc_sinkhorn_iters == 0) hparams.dsv4_hc_sinkhorn_iters = 20;
                if (hparams.dsv4_hc_eps == 0.0f) hparams.dsv4_hc_eps = 1e-6f;
                if (hparams.hc_magnitude == 0.0f) hparams.hc_magnitude = 2.0f;
                if (hparams.n_ff_shexp == 0) hparams.n_ff_shexp = hparams.n_ff_exp;
            } break;
        case LLM_ARCH_RAON1:
        case LLM_ARCH_RAON1_NANO:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_MLA,    hparams.n_embd_head_k_mla_impl);
                ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_MLA,  hparams.n_embd_head_v_mla_impl);
                ml.get_key(LLM_KV_ATTENTION_Q_LORA_RANK,       hparams.n_lora_q);
                ml.get_key(LLM_KV_ATTENTION_KV_LORA_RANK,      hparams.n_lora_kv);
                ml.get_key(LLM_KV_ATTENTION_LATENT_NORM_RMS_EPS, hparams.f_norm_rms_eps_latent);

                ml.get_key(LLM_KV_SSM_CONV_KERNEL,             hparams.ssm_d_conv);
                ml.get_key(LLM_KV_SSM_INNER_SIZE,              hparams.ssm_d_inner, false);
                ml.get_key(LLM_KV_SSM_STATE_SIZE,              hparams.ssm_d_state, false);
                ml.get_key(LLM_KV_SSM_TIME_STEP_RANK,          hparams.ssm_dt_rank_f, false);
                ml.get_key(LLM_KV_SSM_GROUP_COUNT,             hparams.ssm_n_group, false);
                ml.get_key(LLM_KV_KDA_HEAD_DIM,                hparams.ssm_d_state, false);
                ml.get_key(LLM_KV_KDA_GATE_LOWER_BOUND,        hparams.kda_gate_lower_bound, false);

                ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,        hparams.n_ff_exp, false);
                ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,               hparams.n_expert_shared, false);
                ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
                ml.get_key(LLM_KV_EXPERT_GATING_FUNC,                hparams.expert_gating_func, false);
                ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,               hparams.expert_weights_norm, false);
                ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,              hparams.expert_weights_scale, false);
                ml.get_key(LLM_KV_LEADING_DENSE_BLOCK_COUNT,         hparams.n_layer_dense_lead, false);

                ml.get_key(LLM_KV_ACTIVATION_SITU_BETA,        hparams.situ_beta, false);
                ml.get_key(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, hparams.situ_linear_beta, false);

                ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,      hparams.dsv4_hc_mult, false);
                ml.get_key(LLM_KV_HYPER_CONNECTION_EPSILON,    hparams.dsv4_hc_eps, false);
                ml.get_key(LLM_KV_HYPER_CONNECTION_MAGNITUDE,  hparams.hc_magnitude, false);

                // Optional reasoning-effort steering levels (absent from the preview).
                ml.get_arr(LLM_KV_REASONING_EFFORT_LAYERS, model.reasoning_effort_layers, false);
                ml.get_arr(LLM_KV_REASONING_EFFORT_NAMES,  model.reasoning_effort_names,  false);
                ml.get_arr(LLM_KV_REASONING_EFFORT_ALPHA,  model.reasoning_effort_alphas, false);
                ml.get_key(LLM_KV_REASONING_EFFORT_DEFAULT, model.reasoning_effort_default, false);
                if (model.reasoning_effort_names.size() != model.reasoning_effort_alphas.size()) {
                    LLAMA_LOG_WARN("%s: ignoring incomplete reasoning-effort metadata\n", __func__);
                    model.reasoning_effort_names.clear();
                    model.reasoning_effort_alphas.clear();
                }
                if (!model.reasoning_effort_names.empty()) {
                    if (model.reasoning_effort_default.empty()) {
                        model.reasoning_effort_default = "high";
                    }
                    for (size_t i = 0; i < model.reasoning_effort_names.size(); ++i) {
                        if (model.reasoning_effort_names[i] == model.reasoning_effort_default) {
                            model.reasoning_effort_default_alpha = model.reasoning_effort_alphas[i];
                            break;
                        }
                    }
                }

                if (hparams.ssm_d_state == 0) {
                    hparams.ssm_d_state = 128;
                }
                if (hparams.ssm_d_inner == 0) {
                    hparams.ssm_d_inner = hparams.n_head() * hparams.ssm_d_state;
                }
                if (hparams.ssm_n_group == 0) {
                    hparams.ssm_n_group = hparams.n_head();
                }
                hparams.ssm_dt_rank = hparams.n_head();
                if (hparams.ssm_dt_rank_f == 0) {
                    hparams.ssm_dt_rank_f = hparams.ssm_d_state;
                }
                if (hparams.n_ff_shexp == 0) {
                    hparams.n_ff_shexp = hparams.n_ff_exp;
                }
                for (uint32_t i = 0; i < hparams.n_layer; ++i) {
                    hparams.recurrent_layer_arr[i] = hparams.n_head_kv(i) == 0;
                }

                if (model.arch == LLM_ARCH_RAON1_NANO) {
                    // dense trunk + PLE + 1 MTP block
                    ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, hparams.n_embd_per_layer);
                    ml.get_key(LLM_KV_NEXTN_PREDICT_LAYERS,       hparams.nextn_predict_layers, false);
                    hparams.n_layer_kv_from_start = model.mtp
                        ? hparams.n_layer
                        : hparams.n_layer - hparams.nextn_predict_layers;
                    hparams.n_layer_dense_lead = hparams.n_layer;
                }

                model.type = e_model::MODEL_UNKNOWN;
            } break;
        case LLM_ARCH_QWEN35MOE:
            {
                ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,        hparams.n_ff_exp, false);
                ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);

                ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

                ml.get_key(LLM_KV_NEXTN_PREDICT_LAYERS, hparams.nextn_predict_layers, false);
                if (model.mtp) {
                    hparams.n_layer_kv_from_start = hparams.n_layer;
                } else {
                    hparams.n_layer_kv_from_start = hparams.n_layer - hparams.nextn_predict_layers;
                }

                // Load linear attention (gated delta net) parameters
                ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
                ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
                ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
                ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
                ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

                // Mark recurrent layers (linear attention layers)
                {
                    uint32_t full_attn_interval = 4;
                    ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
                    const uint32_t n_main_layers = hparams.n_layer - hparams.nextn_predict_layers;
                    for (uint32_t i = 0; i < hparams.n_layer; ++i) {
                        if (i < n_main_layers) {
                            hparams.recurrent_layer_arr[i] = ((i + 1) % full_attn_interval != 0);
                        } else {
                            hparams.recurrent_layer_arr[i] = false;
                        }
                    }
                }

                switch (hparams.n_layer) {
                    case 40:
                    case 41:
                        model.type = e_model::MODEL_35B_A3B; break;
                    case 48: model.type = e_model::MODEL_122B_A10B; break;
                    case 60: model.type = e_model::MODEL_397B_A17B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_QWEN35:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);
                ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

                // NextN/MTP parameters
                ml.get_key(LLM_KV_NEXTN_PREDICT_LAYERS, hparams.nextn_predict_layers, false);
                if (model.mtp) {
                    hparams.n_layer_kv_from_start = hparams.n_layer;
                } else {
                    hparams.n_layer_kv_from_start = hparams.n_layer - hparams.nextn_predict_layers;
                }

                // Load linear attention (gated delta net) parameters
                ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
                ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
                ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
                ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
                ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

                // Mark recurrent layers (linear attention layers)
                // MTP layers always use standard attention, not delta-net
                {
                    uint32_t full_attn_interval = 4;
                    ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
                    const uint32_t n_main_layers = hparams.n_layer - hparams.nextn_predict_layers;
                    for (uint32_t i = 0; i < hparams.n_layer; ++i) {
                        if (i < n_main_layers) {
                            hparams.recurrent_layer_arr[i] = ((i + 1) % full_attn_interval != 0);
                        } else {
                            hparams.recurrent_layer_arr[i] = false;
                        }
                    }
                }

                switch (hparams.n_layer) {
                    case 24: // without MTP layer
                    case 25: // with MTP layer (24 main + 1 MTP)
                        model.type = hparams.n_embd == 1024 ? e_model::MODEL_0_8B : e_model::MODEL_2B; break;
                    case 32: // without MTP layer
                    case 33: // with MTP layer (32 main + 1 MTP)
                        model.type = hparams.n_embd == 2560 ? e_model::MODEL_4B   : e_model::MODEL_9B; break;
                    case 64: // without MTP layer
                    case 65: // with MTP layer (64 main + 1 MTP)
                        model.type = e_model::MODEL_27B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }

                uint32_t loops = 1;
                ml.get_key(LLM_KV_NUM_LOOPS, loops, false);
                if (loops > 1) {
                    throw std::runtime_error("qwen35: looped GGUFs must use the sensenova_loop architecture");
                }
            } break;
        case LLM_ARCH_SENSENOVA_LOOP:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,    hparams.f_norm_rms_eps);
                ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS, hparams.rope_sections, 4, true);
                ml.get_key(LLM_KV_NEXTN_PREDICT_LAYERS, hparams.nextn_predict_layers, false);

                ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
                ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
                ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
                ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
                ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

                std::array<int32_t, LLAMA_MAX_LAYERS> kinds{};
                if (ml.get_key_or_arr(LLM_KV_MHC_LAYER_KINDS, kinds, hparams.n_layer, false)) {
                    throw std::runtime_error("SenseNova-Loop: preview-layout GGUF (mhc.layer_kinds); reconvert it with the updated converter");
                }
                ml.get_key(LLM_KV_LOOP_DOT_START, hparams.loop_start);
                ml.get_key(LLM_KV_LOOP_DOT_END,   hparams.loop_end);
                ml.get_key(LLM_KV_LOOP_COUNT,     hparams.n_loops);
                if (!ml.get_key(LLM_KV_MHC_START, hparams.mhc_start, false)) {
                    ml.get_key(LLM_KV_HYPER_CONNECTION_START, hparams.mhc_start);
                }
                if (!ml.get_key(LLM_KV_MHC_END, hparams.mhc_end, false)) {
                    ml.get_key(LLM_KV_HYPER_CONNECTION_END, hparams.mhc_end);
                }
                if (!ml.get_key(LLM_KV_MHC_STREAMS, hparams.mhc_num_stream, false)) {
                    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT, hparams.mhc_num_stream, false);
                }
                if (!ml.get_key(LLM_KV_MHC_ITERATIONS, hparams.dsv4_hc_sinkhorn_iters, false)) {
                    ml.get_key(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, hparams.dsv4_hc_sinkhorn_iters, false);
                }
                if (!ml.get_key(LLM_KV_MHC_FIXED_IDENTITY, hparams.mhc_fixed_identity, false)) {
                    ml.get_key(LLM_KV_HYPER_CONNECTION_FIXED_IDENTITY, hparams.mhc_fixed_identity, false);
                }
                if (!ml.get_key(LLM_KV_MHC_PRE_SCALE, hparams.mhc_pre_scale, false)) {
                    ml.get_key(LLM_KV_HYPER_CONNECTION_PRE_SCALE, hparams.mhc_pre_scale, false);
                }

                const uint32_t n_block = hparams.n_layer;
                const uint32_t nextn   = hparams.nextn_predict_layers;
                if (nextn > 1) {
                    throw std::runtime_error("SenseNova-Loop: at most one MTP layer is supported");
                }
                if (hparams.loop_start >= hparams.loop_end || hparams.loop_end > n_block ||
                        hparams.n_loops < 1 || nextn >= n_block) {
                    throw std::runtime_error("SenseNova-Loop: invalid loop range or count");
                }
                const uint32_t extra = (hparams.n_loops - 1) * (hparams.loop_end - hparams.loop_start);
                if (extra + nextn >= n_block) {
                    throw std::runtime_error("SenseNova-Loop: execution plan exceeds the block count");
                }
                const uint32_t n_phys = n_block - extra - nextn;
                if (hparams.mhc_start >= hparams.mhc_end || hparams.mhc_end > n_phys ||
                        hparams.mhc_fixed_identity || hparams.mhc_num_stream < 1 || hparams.mhc_num_stream > 8 ||
                        hparams.dsv4_hc_sinkhorn_iters < 1 ||
                        !std::isfinite(hparams.mhc_pre_scale) || hparams.mhc_pre_scale <= 0.0f) {
                    throw std::runtime_error("SenseNova-Loop: unsupported mHC configuration");
                }
                if (!(hparams.mhc_end <= hparams.loop_start ||
                      (hparams.mhc_start >= hparams.loop_start && hparams.mhc_end <= hparams.loop_end) ||
                      hparams.mhc_start >= hparams.loop_end)) {
                    throw std::runtime_error("SenseNova-Loop: mHC range crosses a loop boundary");
                }

                hparams.n_layer_phys = n_phys;
                hparams.n_layer_all  = n_block - nextn;
                hparams.n_layer      = n_phys;
                hparams.n_layer_kv_from_start = n_block - nextn;
                hparams.nextn_predict_layers = model.mtp ? nextn : 0;
                hparams.skip_loop_final_norm = true;
                hparams.loop_tail_sparse = true;

                std::array<int32_t, LLAMA_MAX_LAYERS> recr{};
                const bool has_recr = ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, recr, n_block, false);
                uint32_t full_attn_interval = 4;
                if (!has_recr) {
                    ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
                }
                for (uint32_t i = 0; i < n_phys; ++i) {
                    const uint32_t s = hparams.stored_layer(i);
                    hparams.recurrent_layer_arr[i] = has_recr ? recr[s] != 0
                                                              : ((s + 1) % full_attn_interval != 0);
                }
                if (has_recr) {
                    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
                        const uint32_t ip = hparams.phys_layer(il);
                        if ((recr[il] != 0) != (recr[ip] != 0)) {
                            throw std::runtime_error("SenseNova-Loop: visits have different attention types");
                        }
                    }
                    if (nextn > 0 && recr[hparams.n_layer_all] != 0) {
                        throw std::runtime_error("SenseNova-Loop: the MTP layer must be full attention");
                    }
                }
                model.type = n_phys == 32 ? e_model::MODEL_9B : e_model::MODEL_UNKNOWN;
            } break;
        case LLM_ARCH_QWEN3VLMOE:
            {
                ml.get_key(LLM_KV_NUM_DEEPSTACK_LAYERS, hparams.n_deepstack_layers, false);
                ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS, hparams.rope_sections, 4, true);
                ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp, false);
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                switch (hparams.n_layer) {
                    case 48: model.type = e_model::MODEL_30B_A3B; break;
                    case 94: model.type = e_model::MODEL_235B_A22B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
                // since vision model stacks deepstack features along feature dim
                // we also create a fake "n_embd" for text model to be the main embd + deepstack embds
                hparams.n_embd *= hparams.n_deepstack_layers + 1;
            } break;
        case LLM_ARCH_PHI2:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS, hparams.f_norm_eps);

                switch (hparams.n_layer) {
                    case 24: model.type = e_model::MODEL_1B; break;
                    case 32: model.type = e_model::MODEL_3B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_PHI3:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);

                switch (hparams.n_layer) {
                    case 24: model.type = e_model::MODEL_1B; break;
                    case 32: model.type = e_model::MODEL_3B; break;
                    case 40: model.type = e_model::MODEL_14B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }

                // for backward compatibility ; see: https://github.com/ggerganov/llama.cpp/pull/8931
                if ((hparams.n_layer == 32 || hparams.n_layer == 40) && hparams.n_ctx_train == 4096) {
                    // default value for Phi-3-mini-4k-instruct and Phi-3-medium-4k-instruct
                    hparams.n_swa = 2047;
                } else if (hparams.n_layer == 32 && hparams.n_head_kv(0) == 32 && hparams.n_ctx_train == 131072) {
                    // default value for Phi-3-mini-128k-instruct
                    hparams.n_swa = 262144;
                } else if (hparams.n_layer == 40 && hparams.n_ctx_train == 131072) {
                    // default value for Phi-3-medium-128k-instruct
                    hparams.n_swa = 131072;
                }
                bool found_swa = ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW, hparams.n_swa, false);
                if (!found_swa && hparams.n_swa == 0) {
                    throw std::runtime_error("invalid value for sliding_window");
                }
            } break;
        case LLM_ARCH_PLAMO:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);

                switch (hparams.n_layer) {
                    case 40: model.type = e_model::MODEL_13B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
               }
            } break;
        case LLM_ARCH_GPT2:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS, hparams.f_norm_eps);
                switch (hparams.n_layer) {
                    case 12: model.type = e_model::MODEL_SMALL; break;
                    case 24: model.type = e_model::MODEL_MEDIUM; break;
                    case 36: model.type = e_model::MODEL_LARGE; break;
                    case 48: model.type = e_model::MODEL_XL; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_CODESHELL:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS, hparams.f_norm_eps);
                switch (hparams.n_layer) {
                    case 42: model.type = e_model::MODEL_7B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_ORION:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS, hparams.f_norm_eps);

                switch (hparams.n_layer) {
                    case 40: model.type = e_model::MODEL_14B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_INTERNLM2:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                switch (hparams.n_layer) {
                    case 32: model.type = e_model::MODEL_7B; break;
                    case 48: model.type = e_model::MODEL_20B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_GEMMA:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);

                switch (hparams.n_layer) {
                    case 18: model.type = e_model::MODEL_2B; break;
                    case 28: model.type = e_model::MODEL_7B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
               }
            } break;
        case LLM_ARCH_GEMMA2:
            {
                hparams.n_swa = 4096; // default value of gemma 2
                ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW, hparams.n_swa, false);
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                ml.get_key(LLM_KV_ATTN_LOGIT_SOFTCAPPING, hparams.f_attn_logit_softcapping, false);
                ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING, hparams.f_final_logit_softcapping, false);
                hparams.attn_soft_cap = true;

                switch (hparams.n_layer) {
                    case 26: model.type = e_model::MODEL_2B; break;
                    case 42: model.type = e_model::MODEL_9B; break;
                    case 46: model.type = e_model::MODEL_27B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
               }
            } break;
        case LLM_ARCH_SPARK2_5:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,    hparams.n_swa);
                ml.get_key_or_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.swa_layers, hparams.n_layer);
                ml.get_key(LLM_KV_ROPE_FREQ_BASE_SWA,          hparams.rope_freq_base_train_swa, false);

                switch (hparams.n_layer) {
                    case 28: model.type = hparams.n_embd == 2048 ? e_model::MODEL_1_7B : e_model::MODEL_UNKNOWN; break;
                    case 36: model.type = hparams.n_embd == 2560 ? e_model::MODEL_4B   : e_model::MODEL_UNKNOWN; break;
                    default: model.type = e_model::MODEL_UNKNOWN; break;
                }
            } break;
        case LLM_ARCH_GEMMA3:
            {
                hparams.n_swa_pattern = 6;

                hparams.rope_freq_base_train_swa  = 10000.0f;
                hparams.rope_freq_scale_train_swa = 1.0f;

                ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,    hparams.n_swa);
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);

                switch (hparams.n_layer) {
                    case 26: model.type = e_model::MODEL_2B; break;
                    case 34: model.type = e_model::MODEL_4B; break;
                    case 48: model.type = e_model::MODEL_12B; break;
                    case 62: model.type = e_model::MODEL_27B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }

                hparams.f_attention_scale = model.type == e_model::MODEL_27B
                    ? 1.0f / std::sqrt(float(hparams.n_embd / hparams.n_head(0)))
                    : 1.0f / std::sqrt(float(hparams.n_embd_head_k_full));
            } break;
        case LLM_ARCH_GEMMA4:
            {
                //hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
                ml.get_key_or_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.swa_layers, hparams.n_layer);

                uint32_t n_kv_shared_layers = 0;
                ml.get_key(LLM_KV_ATTENTION_SHARED_KV_LAYERS, n_kv_shared_layers, false);

                hparams.n_layer_kv_from_start = hparams.n_layer - (int32_t)n_kv_shared_layers;
                hparams.f_attention_scale     = 1.0f; // Gemma4 uses self.scaling = 1.0 (no pre-attn scaling)
                hparams.f_final_logit_softcapping = 30.0f;

                ml.get_key(LLM_KV_ROPE_FREQ_BASE_SWA,          hparams.rope_freq_base_train_swa, false);
                ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,  hparams.n_ff_exp, false);
                ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,    hparams.n_swa);
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  hparams.n_embd_per_layer);
                ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_SWA,    hparams.n_embd_head_k_swa);
                ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_SWA,  hparams.n_embd_head_v_swa);
                ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING,     hparams.f_final_logit_softcapping, false);

                switch (hparams.n_layer) {
                    case 35: model.type = e_model::MODEL_2B; break;
                    case 42: model.type = e_model::MODEL_4B; break; // to confirm: E4B or E5B?
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_GEMMA4_MTP:
        case LLM_ARCH_GEMMA4_ASSISTANT:
            {
                if (model.arch == LLM_ARCH_GEMMA4_MTP) {
                    ml.get_key(LLM_KV_MTP_BACKBONE_EMBEDDING_LENGTH, hparams.mtp_backbone_n_embd);
                    ml.get_key(LLM_KV_MTP_CENTROID_COUNT,            hparams.mtp_num_centroids, false);
                    ml.get_key(LLM_KV_MTP_CENTROID_TOP_K,            hparams.mtp_centroid_top_k, false);
                } else {
                    ml.get_key("gemma4-assistant.embedding_length_out", hparams.mtp_backbone_n_embd);
                    ml.get_key("gemma4-assistant.n_centroids",     hparams.mtp_num_centroids, false);
                    ml.get_key("gemma4-assistant.centroid_top_k",  hparams.mtp_centroid_top_k, false);
                }
                ml.get_key(LLM_KV_MTP_USE_ORDERED_EMBEDDINGS,    hparams.mtp_use_ordered_embeddings, false);

                ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,       hparams.n_swa);
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,    hparams.f_norm_rms_eps);
                ml.get_key_or_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.swa_layers, hparams.n_layer);
                ml.get_key(LLM_KV_ROPE_FREQ_BASE_SWA,             hparams.rope_freq_base_train_swa, false);

                hparams.n_layer_kv_from_start = hparams.n_layer;
                hparams.f_attention_scale     = 1.0f;

                switch (hparams.mtp_backbone_n_embd) {
                    case 5376: model.type = e_model::MODEL_32B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_DFLASH_DRAFT:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                ml.get_key(LLM_KV_DFLASH_BLOCK_SIZE,              hparams.dflash_block_size, false);
                ml.get_key(LLM_KV_DFLASH_MASK_TOKEN_ID,           hparams.dflash_mask_token_id, false);
                ml.get_key(LLM_KV_DFLASH_N_TARGET_FEATURES,       hparams.dflash_n_target_features, false);
                ml.get_key(LLM_KV_DFLASH_BACKBONE_ROTARY_BASE,    hparams.dflash_backbone_rotary_base, false);
                load_dflash_target_layer_ids(ml, LLM_KV(model.arch)(LLM_KV_DFLASH_TARGET_LAYER_IDS), hparams, false);
                ml.get_key(LLM_KV_ATTENTION_VALUE_SCALE, hparams.f_attn_v_scale, false);
                ml.get_key(LLM_KV_DFLASH_LAGUNA, hparams.dflash_laguna, false);
                if (hparams.dflash_laguna) {
                    ml.get_key(LLM_KV_ATTENTION_CAUSAL, hparams.causal_attn);
                }
                // DFlash drafts may be trained with sliding-window attention (for long-context).
                // Read the window + per-layer pattern so the SWA mask path activates; absent keys
                // leave n_swa=0 / swa_layers all-zero (dense behavior, unchanged).
                ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW, hparams.n_swa, false);
                ml.get_key_or_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.swa_layers, hparams.n_layer, false);
                validate_dflash_hparams(hparams, model.arch);

                hparams.n_layer_kv_from_start = hparams.n_layer;
                model.type = e_model::MODEL_UNKNOWN;
            } break;

        case LLM_ARCH_STARCODER2:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS, hparams.f_norm_eps);
                switch (hparams.n_layer) {
                    case 30: model.type = e_model::MODEL_3B; break;
                    case 32: model.type = e_model::MODEL_7B; break;
                    case 40: model.type = e_model::MODEL_15B; break;
                    case 52: model.type = e_model::MODEL_20B; break; // granite
                    case 88: model.type = e_model::MODEL_34B; break; // granite
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_MAMBA:
            {
                ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
                ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
                ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
                ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);

                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);

                for (uint32_t i = 0; i < hparams.n_layer; ++i) {
                    hparams.recurrent_layer_arr[i] = true;
                }

                switch (hparams.n_layer) {
                    case 24:
                        switch (hparams.n_embd) {
                            case 768: model.type = e_model::MODEL_SMALL; break;
                            default: model.type = e_model::MODEL_UNKNOWN;
                        } break;
                    case 48:
                        switch (hparams.n_embd) {
                            case 1024: model.type = e_model::MODEL_MEDIUM; break;
                            case 1536: model.type = e_model::MODEL_LARGE; break;
                            case 2048: model.type = e_model::MODEL_XL; break;
                            default: model.type = e_model::MODEL_UNKNOWN;
                        } break;
                    case 64:
                        switch (hparams.n_embd) {
                            case 2560: model.type = e_model::MODEL_3B; break;
                            default: model.type = e_model::MODEL_UNKNOWN;
                        } break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_NEMOTRON_H:
        case LLM_ARCH_NEMOTRON_H_MOE:
            {
                // an appended NextN/MTP block is dense and would be built as an ordinary layer,
                // i.e. wrong logits with no error; refuse instead
                uint32_t n_nextn = 0;
                ml.get_key(LLM_KV_NEXTN_PREDICT_LAYERS, n_nextn, false);
                if (n_nextn > 0) {
                    throw std::runtime_error("nemotron_h: NextN/MTP blocks are not supported "
                            "(nextn_predict_layers = " + std::to_string(n_nextn) + ")");
                }

                ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
                ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
                ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
                ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
                ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);

                // the graph and the loader divide by these, so reject broken metadata with a
                // message instead of a SIGFPE or an assert deep inside a builder
                if (hparams.ssm_d_conv < 1 || hparams.ssm_n_group < 1 || hparams.ssm_dt_rank < 1 ||
                        hparams.ssm_d_inner < 1 || hparams.ssm_d_state < 1 ||
                        hparams.ssm_d_inner % hparams.ssm_n_group != 0 ||
                        hparams.ssm_d_inner % hparams.ssm_dt_rank != 0) {
                    throw std::runtime_error("nemotron_h: invalid SSM metadata (need "
                            "ssm.conv_kernel >= 1, ssm.group_count >= 1, ssm.time_step_rank >= 1, "
                            "ssm.inner_size and ssm.state_size >= 1, inner_size divisible by both)");
                }

                // expert_feed_forward_length may be scalar or per-layer array
                ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer, false);
                for (uint32_t i = 0; i < hparams.n_layer; ++i) {
                    if (hparams.n_ff_exp_arr[i] > hparams.n_ff_exp) {
                        hparams.n_ff_exp = hparams.n_ff_exp_arr[i];
                    }
                }
                ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp,           false);
                ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,               hparams.expert_weights_norm,  false);
                ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,              hparams.expert_weights_scale, false);
                ml.get_key(LLM_KV_MOE_LATENT_SIZE,                   hparams.moe_latent_size,      false);

                // A layer is recurrent (SSM) iff it has no KV heads and no FFN.
                // Attention layers: n_head_kv != 0, n_ff == 0. FFN layers: n_ff != 0.
                uint32_t n_recurrent = 0;
                for (uint32_t i = 0; i < hparams.n_layer; ++i) {
                    hparams.recurrent_layer_arr[i] = (hparams.n_head_kv(i) == 0 && hparams.n_ff(i) == 0);
                    n_recurrent += hparams.recurrent_layer_arr[i] ? 1 : 0;
                }
                if (n_recurrent == 0) {
                    // a scalar attention.head_count_kv is replicated to every layer by the loader,
                    // which would make every layer look like attention and fail much later with a
                    // generic "missing tensor" error
                    throw std::runtime_error("nemotron_h: no recurrent layers found - the GGUF must "
                            "provide per-layer attention.head_count_kv / feed_forward_length");
                }

                switch (hparams.n_layer) {
                    case 42: model.type = e_model::MODEL_4B;      break; // Nemotron 3 Nano 4B (dense)
                    case 52: model.type = e_model::MODEL_30B_A3B; break; // Nemotron 3 Nano 30B-A3B
                    case 56: model.type = e_model::MODEL_9B;      break; // Nemotron-H-9B
                    case 88: model.type = e_model::MODEL_70B;     break; // Nemotron 3 Super / 3.5 class
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_XVERSE:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                switch (hparams.n_layer) {
                    case 32: model.type = e_model::MODEL_7B; break;
                    case 40: model.type = e_model::MODEL_13B; break;
                    case 80: model.type = e_model::MODEL_65B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_COMMAND_R:
            {
                ml.get_key(LLM_KV_LOGIT_SCALE, hparams.f_logit_scale);
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS, hparams.f_norm_eps);
                switch (hparams.n_layer) {
                    case 40: model.type = e_model::MODEL_35B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_DBRX:
        {
            ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS,  hparams.f_norm_eps);
            ml.get_key(LLM_KV_ATTENTION_CLAMP_KQV,      hparams.f_clamp_kqv);

            switch (hparams.n_layer) {
                case 40: model.type = e_model::MODEL_16x12B; break;
                default: model.type = e_model::MODEL_UNKNOWN;
            }
        } break;
        case LLM_ARCH_OLMO:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS, hparams.f_norm_eps);
                ml.get_key(LLM_KV_ATTENTION_CLAMP_KQV,     hparams.f_clamp_kqv, false);

                switch (hparams.n_layer) {
                    case 22: model.type = e_model::MODEL_1B; break;
                    case 32: model.type = e_model::MODEL_7B; break;
                    case 80: model.type = e_model::MODEL_70B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_OPENELM:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);

                switch (hparams.n_layer) {
                case 16: model.type = e_model::MODEL_270M; break;
                case 20: model.type = e_model::MODEL_450M; break;
                case 28: model.type = e_model::MODEL_1B; break;
                case 36: model.type = e_model::MODEL_3B; break;
                default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_GPTNEOX:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS, hparams.f_norm_eps);
                ml.get_key(LLM_KV_USE_PARALLEL_RESIDUAL, hparams.use_par_res);
                switch (hparams.n_layer) {
                    case 6:
                        switch (hparams.n_ff()) {
                            case 512: model.type = e_model::MODEL_14M; break;
                            case 2048: model.type = e_model::MODEL_70M; break;
                            default: model.type = e_model::MODEL_UNKNOWN;
                        } break;
                    case 12:
                        switch (hparams.n_ff()) {
                            case 3072: model.type = e_model::MODEL_160M; break;
                            default: model.type = e_model::MODEL_UNKNOWN;
                        } break;
                    case 16:
                        switch (hparams.n_ff()) {
                            case 8192: model.type = e_model::MODEL_1B; break;
                            default: model.type = e_model::MODEL_UNKNOWN;
                        } break;
                    case 24:
                        switch (hparams.n_ff()) {
                            case 4096: model.type = e_model::MODEL_410M; break;
                            case 8192: model.type = e_model::MODEL_1_4B; break;
                            default: model.type = e_model::MODEL_UNKNOWN;
                        } break;
                    case 32:
                        switch (hparams.n_ff()) {
                            case 10240: model.type = e_model::MODEL_2_8B; break;
                            case 16384: model.type = e_model::MODEL_6_9B; break;
                            default: model.type = e_model::MODEL_UNKNOWN;
                        } break;
                    case 36:
                        switch (hparams.n_ff()) {
                            case 20480: model.type = e_model::MODEL_12B; break;
                            default: model.type = e_model::MODEL_UNKNOWN;
                        } break;
                    case 44:
                        switch (hparams.n_ff()) {
                            case 24576: model.type = e_model::MODEL_20B; break;
                            default: model.type = e_model::MODEL_UNKNOWN;
                        } break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_ARCTIC:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);

                if (hparams.n_expert == 128) {
                    switch (hparams.n_layer) {
                        case 35: model.type = e_model::MODEL_10B_128x3_66B; break;
                        default: model.type = e_model::MODEL_UNKNOWN;
                    }
                } else {
                    model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_NEMOCHONK:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                hparams.n_rot = hparams.n_rot_swa = 0;
                ml.get_key(LLM_KV_NEXTN_PREDICT_LAYERS, hparams.nextn_predict_layers, false);
                ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT, hparams.dsv4_hc_mult);
                ml.get_key(LLM_KV_SSM_CONV_KERNEL, hparams.ssm_d_conv);
                ml.get_key(LLM_KV_SSM_STATE_SIZE, hparams.ssm_d_state);
                ml.get_key(LLM_KV_SSM_INNER_SIZE, hparams.ssm_d_inner);
                ml.get_key(LLM_KV_SSM_GROUP_COUNT, hparams.ssm_n_group);
                ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
                hparams.nemochonk_gdp_householder_count = 3;
                hparams.nemochonk_squared_relu_tanh_clamp_scale = 16.0f;
                ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer);
                ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM, hparams.expert_weights_norm);
                ml.get_key(LLM_KV_EXPERT_GATING_FUNC, hparams.expert_gating_func);
                ml.get_key(LLM_KV_MOE_LATENT_SIZE, hparams.moe_latent_size);
                ml.get_key(LLM_KV_EXPERT_SHARED_COUNT, hparams.n_expert_shared);
                ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE, hparams.expert_weights_scale);
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS, hparams.f_norm_eps);
                ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
                ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
                ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K, hparams.indexer_top_k);
                for (uint32_t il = 0; il < hparams.n_layer; ++il) {
                    hparams.recurrent_layer_arr[il] = hparams.n_head_kv(il) == 0;
                    hparams.indexer_is_full[il] = !hparams.recurrent_layer_arr[il];
                    if (hparams.recurrent_layer_arr[il]) {
                        hparams.n_head_arr[il] = 0;
                    }
                    hparams.n_ff_exp = std::max(hparams.n_ff_exp, hparams.n_ff_exp_arr[il]);
                    if (!hparams.n_ff_exp_arr[il]) {
                        hparams.n_expert_used_arr[il] = 0;
                    }
                }
                hparams.n_layer_kv_from_start = model.mtp ? hparams.n_layer : hparams.n_layer - hparams.nextn_predict_layers;
                model.type = e_model::MODEL_UNKNOWN;
            } break;
        case LLM_ARCH_MISTRAL4:
        case LLM_ARCH_DEEPSEEK2:
            {
                int expected_head_size_k = model.arch == LLM_ARCH_DEEPSEEK2 ? 576 : 320;
                int expected_head_size_v = model.arch == LLM_ARCH_DEEPSEEK2 ? 512 : 256;
                if (hparams.n_head_kv() == 1) {
                    int n_nead_kv = hparams.n_gqa();
                    if (n_nead_kv%4 != 0 || hparams.n_embd_head_k(0) != expected_head_size_k || hparams.n_embd_head_v(0) != expected_head_size_v ||
                        hparams.n_rot != 64) {
                        LLAMA_LOG_ERROR("==========================================================================\n");
                        LLAMA_LOG_ERROR("Detected incompatible DeepSeek model without a known way to fix it.\n");
                        LLAMA_LOG_ERROR("Consider making your own ik_llama.cpp compatible model or\n");
                        LLAMA_LOG_ERROR("ask the model provider to make one for you,\n\n");
                        LLAMA_LOG_ERROR("Sorry, unknown model => cannot fix it => bailing out\n");
                        LLAMA_LOG_ERROR("==========================================================================\n");
                        GGML_ABORT("Fatal error");
                    }
                    LLAMA_LOG_INFO("================= Adjusted mainline llama.cpp MLA tensors to ik_llama.cpp\n");
                    for (auto& item : hparams.n_head_kv_arr) item = n_nead_kv;
                    hparams.n_embd_head_k_full = 192;
                    hparams.n_embd_head_v_full = 128;
                    ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_MLA,   hparams.n_embd_head_k_full);
                    ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_MLA, hparams.n_embd_head_v_full);
                }
                bool is_lite = (hparams.n_layer == 27 || hparams.n_layer == 26) || (hparams.n_layer == 48 && hparams.n_vocab == 128256);
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                ml.get_key(LLM_KV_LEADING_DENSE_BLOCK_COUNT, hparams.n_layer_dense_lead);
                if (!is_lite) {
                    ml.get_key(LLM_KV_ATTENTION_Q_LORA_RANK, hparams.n_lora_q);
                }
                ml.get_key(LLM_KV_ATTENTION_KV_LORA_RANK, hparams.n_lora_kv);
                ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp);
                ml.get_key(LLM_KV_EXPERT_SHARED_COUNT, hparams.n_expert_shared);
                ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE, hparams.expert_weights_scale);
                ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM, hparams.expert_weights_norm, false);
                hparams.expert_gating_func = LLM_EXPERT_GATING_FUNC_TYPE_NONE;
                ml.get_key(LLM_KV_EXPERT_GATING_FUNC, hparams.expert_gating_func, false);
                if (hparams.expert_gating_func == LLM_EXPERT_GATING_FUNC_TYPE_NONE) {
                    // Older DeepSeek models from the 2.0/2.5 series may not have the experts gating function recorded in the GGUF.
                    // Such models use SOFTMAX as the experts gating function.
                    // The new (new as of this commit) GLM-4.7-Flash may also be missing the experts gating function.
                    // GLM-4.7-Flash uses SIGMOID as the experts gating function.
                    // Hence, we make the LLM_KV_EXPERT_GATING_FUNC entry optional, and set here if missing.
                    // We distinguish between GLM-4.7-Flash and DeepSeek-2/2.5 models by the number of layers.
                    // GLM-4.7-Flash has 47 layers (or 48, if an MTP layer is included in the GGUF).
                    hparams.expert_gating_func = hparams.n_layer == 47 || hparams.n_layer == 48 ?
                        LLM_EXPERT_GATING_FUNC_SIGMOID : LLM_EXPERT_GATING_FUNC_SOFTMAX;
                    LLAMA_LOG_INFO("================= Missing experts gating function -> set to %s\n",
                            llm_expert_gating_func_name(llm_expert_gating_func_type(hparams.expert_gating_func)));
                }
                ml.get_key(LLM_KV_ROPE_SCALING_YARN_LOG_MUL, hparams.rope_yarn_log_mul, false);

                switch (hparams.n_layer) {
                    case 27: model.type = e_model::MODEL_16B; break;
                    case 36: model.type = e_model::MODEL_119B_A6B; break;
                    case 47: model.type = e_model::MODEL_30B_A3B; break; // GLM-4.7-Flash
                    case 60: model.type = e_model::MODEL_236B; break;
                    case 61: model.type = e_model::MODEL_671B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_OPENPANGU:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                ml.get_key(LLM_KV_LEADING_DENSE_BLOCK_COUNT,   hparams.n_layer_dense_lead);
                ml.get_key(LLM_KV_ATTENTION_Q_LORA_RANK,       hparams.n_lora_q);
                ml.get_key(LLM_KV_ATTENTION_KV_LORA_RANK,      hparams.n_lora_kv);
                ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,  hparams.n_ff_exp);
                ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,         hparams.n_expert_shared);
                ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,        hparams.expert_weights_scale);
                ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,         hparams.expert_weights_norm, false);

                // openPangu routes with a sigmoid gate + e_score_correction bias
                hparams.expert_gating_func = LLM_EXPERT_GATING_FUNC_TYPE_NONE;
                ml.get_key(LLM_KV_EXPERT_GATING_FUNC,          hparams.expert_gating_func, false);
                if (hparams.expert_gating_func == LLM_EXPERT_GATING_FUNC_TYPE_NONE) {
                    hparams.expert_gating_func = LLM_EXPERT_GATING_FUNC_SIGMOID;
                }

                // DSA lightning indexer
                ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head,    false);
                ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size, false);
                ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k,     false);

                // mHC / Hyper-Connections + learned param sink
                ml.get_key(LLM_KV_OPENPANGU_MHC_NUM_STREAM,    hparams.mhc_num_stream);
                ml.get_key(LLM_KV_OPENPANGU_MHC_RECUR_NORM,    hparams.mhc_recur_norm);
                ml.get_key(LLM_KV_OPENPANGU_PARAM_SINK_NUMBER, hparams.param_sink_number);

                // NextN / MTP layers are appended at the end and skipped for base generation
                ml.get_key(LLM_KV_NEXTN_PREDICT_LAYERS, hparams.nextn_predict_layers, false);
                if (hparams.nextn_predict_layers > 0 && hparams.nextn_predict_layers < hparams.n_layer) {
                    hparams.n_layer_kv_from_start = hparams.n_layer - hparams.nextn_predict_layers;
                }

                // DSA/SWA schedule: openpangu.swa_layers lists the sliding-window layer ids and
                // openpangu.sliding_window_list the per-entry window; the remaining base layers
                // are DSA (indexer + top-k, no window). The NextN/MTP layers appear in the SWA
                // list with their own (larger) window, used by the MTP graphs. Absent keys leave
                // swa_layers cleared = dense fallback (pre-DSA GGUFs keep working).
                {
                    std::vector<uint32_t> swa_ids, swa_windows;
                    const bool have_ids = ml.get_arr("openpangu.swa_layers",          swa_ids,     false);
                    const bool have_win = ml.get_arr("openpangu.sliding_window_list", swa_windows, false);
                    if (have_ids && have_win && swa_ids.size() == swa_windows.size()) {
                        const uint32_t n_base = hparams.n_layer > hparams.nextn_predict_layers
                                              ? hparams.n_layer - hparams.nextn_predict_layers : hparams.n_layer;
                        for (size_t i = 0; i < swa_ids.size(); ++i) {
                            const uint32_t il = swa_ids[i];
                            if (il >= hparams.n_layer) {
                                throw std::runtime_error(format("openpangu.swa_layers contains out-of-range layer %u", il));
                            }
                            hparams.swa_layers[il] = swa_windows[i] > 0 ? 1 : 0;
                            if (il < n_base) {
                                if (hparams.n_swa != 0 && hparams.n_swa != swa_windows[i]) {
                                    throw std::runtime_error("openpangu: non-uniform base sliding windows are not supported");
                                }
                                hparams.n_swa = swa_windows[i];
                            } else {
                                if (hparams.n_swa_mtp != 0 && hparams.n_swa_mtp != swa_windows[i]) {
                                    throw std::runtime_error("openpangu: non-uniform MTP sliding windows are not supported");
                                }
                                hparams.n_swa_mtp = swa_windows[i];
                            }
                        }
                    } else if (have_ids || have_win) {
                        LLAMA_LOG_WARN("%s: openpangu SWA schedule keys are inconsistent - keeping dense fallback\n", __func__);
                    }
                    // the graph derives head dims and the MoME conv slot width from layer 0
                    if (hparams.n_swa > 0 &&
                        (hparams.n_embd_head_k_swa != hparams.n_embd_head_k_full ||
                         hparams.n_embd_head_v_swa != hparams.n_embd_head_v_full ||
                         hparams.n_rot_swa         != hparams.n_rot)) {
                        throw std::runtime_error("openpangu: per-layer SWA head dimensions are not supported");
                    }
                }


                model.type = e_model::MODEL_UNKNOWN; // 92B-A6B (46 + 3 MTP layers)
            } break;
        case LLM_ARCH_CHATGLM:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                switch (hparams.n_layer) {
                    case 28: model.type = e_model::MODEL_6B; break;
                    case 40: model.type = e_model::MODEL_9B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_GLM4:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS, hparams.rope_sections, 4, false);
                ml.get_key(LLM_KV_NEXTN_PREDICT_LAYERS, hparams.nextn_predict_layers, false);
                if (hparams.nextn_predict_layers >= hparams.n_layer) {
                    throw std::runtime_error("GLM4: nextn_predict_layers must be < block_count");
                }
                hparams.n_layer_kv_from_start = model.mtp ? hparams.n_layer : hparams.n_layer - hparams.nextn_predict_layers;
                switch (hparams.n_layer) {
                    case 17: model.type = e_model::MODEL_1B; break; // GLM-OCR
                    case 40: model.type = e_model::MODEL_9B; break;
                    case 61: model.type = e_model::MODEL_32B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_GLM4_MOE:
            {
                ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,  hparams.n_ff_exp);
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);

                // MoE parameters
                ml.get_key(LLM_KV_EXPERT_COUNT,                hparams.n_expert);
                ml.get_key(LLM_KV_EXPERT_USED_COUNT,           hparams.n_expert_used);
                ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,         hparams.n_expert_shared);
                ml.get_key(LLM_KV_LEADING_DENSE_BLOCK_COUNT,   hparams.n_layer_dense_lead, false);
                ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,        hparams.expert_weights_scale);
                ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,         hparams.expert_weights_norm, false);

                // Expert gating function (GLM4_MOE uses sigmoid)
                ml.get_key(LLM_KV_EXPERT_GATING_FUNC,          hparams.expert_gating_func, false);
                if (hparams.expert_gating_func == 0) {
                    hparams.expert_gating_func = LLM_EXPERT_GATING_FUNC_SIGMOID;
                }

                // NextN/MTP parameters
                if (model.mtp) {
                    hparams.n_layer_kv_from_start = hparams.n_layer;
                }
                else {
                    hparams.n_layer_kv_from_start = hparams.n_layer - hparams.nextn_predict_layers;
                }
                ml.get_key(LLM_KV_NEXTN_PREDICT_LAYERS,        hparams.nextn_predict_layers, false);

                switch (hparams.n_layer) {
                    case 47: model.type = e_model::MODEL_106B_A12B; break; // GLM-4.5-Air (46 layers + 1 NextN layer)
                    case 93: model.type = e_model::MODEL_355B_A32B; break; // GLM-4.5 (92 layers + 1 NextN layer)
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_BITNET:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);

                switch (hparams.n_layer) {
                    case 26: model.type = e_model::MODEL_3B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_BITNET_B158:
        case LLM_ARCH_BITNET_25:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);

                switch (hparams.n_layer) {
                    case 30: model.type = e_model::MODEL_2B; break; // bitnet2b_2501
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_T5:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                ml.get_key(LLM_KV_ATTENTION_RELATIVE_BUCKETS_COUNT, hparams.n_rel_attn_bkts);

                uint32_t dec_start_token_id;
                if (ml.get_key(LLM_KV_DECODER_START_TOKEN_ID, dec_start_token_id, false)) {
                    hparams.dec_start_token_id = dec_start_token_id;
                }

                switch (hparams.n_layer) {
                    case 6:  model.type = e_model::MODEL_60M;  break; // t5-small
                    case 8:  model.type = e_model::MODEL_80M;  break; // flan-t5-small
                    case 12:
                        switch (hparams.n_ff()) {
                            case 3072: model.type = e_model::MODEL_220M; break; // t5-base
                            case 2048: model.type = e_model::MODEL_250M; break; // flan-t5-base
                            default: model.type = e_model::MODEL_UNKNOWN;
                        } break;
                    case 24:
                        switch (hparams.n_ff()) {
                            case 4096:  model.type = e_model::MODEL_770M; break; // t5-large
                            case 2816:  model.type = e_model::MODEL_780M; break; // flan-t5-large
                            case 16384: model.type = e_model::MODEL_3B;   break; // t5-3b
                            case 5120:  model.type = e_model::MODEL_3B;   break; // flan-t5-xl
                            case 65536: model.type = e_model::MODEL_11B;  break; // t5-11b
                            case 10240: model.type = e_model::MODEL_11B;  break; // flan-t5-xxl
                            default: model.type = e_model::MODEL_UNKNOWN;
                        } break;
                    default: model.type = e_model::MODEL_UNKNOWN;
               }
            } break;
        case LLM_ARCH_T5ENCODER:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                ml.get_key(LLM_KV_ATTENTION_RELATIVE_BUCKETS_COUNT, hparams.n_rel_attn_bkts);
                model.type = e_model::MODEL_UNKNOWN;
            } break;
        case LLM_ARCH_JAIS:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS, hparams.f_norm_eps);
                ml.get_key(LLM_KV_ATTENTION_MAX_ALIBI_BIAS, hparams.f_max_alibi_bias);

                switch (hparams.n_layer) {
                    case 24: model.type = e_model::MODEL_1_3B; break;
                    case 40: model.type = e_model::MODEL_13B; break;
                    /* TODO: add variants */
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_GRANITE:
        case LLM_ARCH_GRANITE_MOE:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                ml.get_key(LLM_KV_LOGIT_SCALE, hparams.f_logit_scale);
                ml.get_key(LLM_KV_RESIDUAL_SCALE, hparams.f_residual_scale);
                ml.get_key(LLM_KV_EMBEDDING_SCALE, hparams.f_embedding_scale);
                ml.get_key(LLM_KV_ATTENTION_SCALE, hparams.f_attention_scale);

                switch (hparams.n_layer) {
                    case 32: model.type = e_model::MODEL_3B; break;
                    case 40: model.type = e_model::MODEL_3B; break;
                    // Add additional layer/vocab/etc checks here for other model sizes
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_COHERE2:
            {
                hparams.n_swa_pattern = 4;
                ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW, hparams.n_swa);
                ml.get_key(LLM_KV_LOGIT_SCALE, hparams.f_logit_scale);
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS, hparams.f_norm_eps);
                switch (hparams.n_layer) {
                    case 32: model.type = e_model::MODEL_8B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_COHERE2_MOE:
            {
                ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,         hparams.n_swa);
                ml.get_key_or_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.swa_layers, hparams.n_layer);
                ml.get_key(LLM_KV_LOGIT_SCALE,                      hparams.f_logit_scale);
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,      hparams.f_norm_rms_eps);
                ml.get_key(LLM_KV_LEADING_DENSE_BLOCK_COUNT,        hparams.n_layer_dense_lead);
                ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,       hparams.n_ff_exp);
                ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,              hparams.expert_weights_norm, false);
                ml.get_key(LLM_KV_EXPERT_GATING_FUNC,               hparams.expert_gating_func, false);
                if (hparams.expert_gating_func == LLM_EXPERT_GATING_FUNC_TYPE_NONE) {
                    hparams.expert_gating_func = LLM_EXPERT_GATING_FUNC_SIGMOID;
                }
                switch (hparams.n_layer) {
                    case 49: model.type = e_model::MODEL_30B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_BAILINGMOE2:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);
                ml.get_key(LLM_KV_LEADING_DENSE_BLOCK_COUNT,         hparams.n_layer_dense_lead);
                ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,        hparams.n_ff_exp);
                ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp);
                ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,               hparams.n_expert_shared);
                ml.get_key(LLM_KV_EXPERT_GROUP_COUNT,                hparams.n_expert_groups);
                ml.get_key(LLM_KV_EXPERT_GROUP_USED_COUNT,           hparams.n_group_used);
                ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,              hparams.expert_weights_scale);
                ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,               hparams.expert_weights_norm, false);
                ml.get_key(LLM_KV_EXPERT_GATING_FUNC,                hparams.expert_gating_func);
                ml.get_key(LLM_KV_NEXTN_PREDICT_LAYERS,              hparams.nextn_predict_layers, false);

                // TODO: when MTP is implemented, this should probably be updated if needed
                hparams.n_layer_kv_from_start = static_cast<int32_t>(hparams.n_layer - hparams.nextn_predict_layers);

                switch (hparams.n_layer) {
                    case 20: model.type = MODEL_16B_A1B; break;
                    case 21: model.type = MODEL_16B_A1B; break;
                    case 32: model.type = MODEL_100B_A6B; break;
                    case 33: model.type = MODEL_100B_A6B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_BAILINGMOE3:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);
                ml.get_key(LLM_KV_LEADING_DENSE_BLOCK_COUNT,         hparams.n_layer_dense_lead);
                ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,        hparams.n_ff_exp);
                ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp);
                ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,               hparams.n_expert_shared);
                ml.get_key(LLM_KV_EXPERT_GROUP_COUNT,                hparams.n_expert_groups);
                ml.get_key(LLM_KV_EXPERT_GROUP_USED_COUNT,           hparams.n_group_used);
                ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,              hparams.expert_weights_scale);
                ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,               hparams.expert_weights_norm);
                ml.get_key(LLM_KV_EXPERT_GATING_FUNC,                hparams.expert_gating_func);
                // Ling-3.0-tiny ships no NextN block, and its converters omit the key
                ml.get_key(LLM_KV_NEXTN_PREDICT_LAYERS,              hparams.nextn_predict_layers, false);
                ml.get_key(LLM_KV_ATTENTION_KV_LORA_RANK,            hparams.n_lora_kv);
                // Ling-3.0-flash sets q_lora_rank null and projects Q directly; Ling-3.0-tiny factorizes it
                ml.get_key(LLM_KV_ATTENTION_Q_LORA_RANK,             hparams.n_lora_q, false);
                ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_MLA,           hparams.n_embd_head_k_full);
                ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_MLA,         hparams.n_embd_head_v_full);
                ml.get_key(LLM_KV_SSM_CONV_KERNEL,                    hparams.ssm_d_conv);
                ml.get_key(LLM_KV_KDA_HEAD_DIM,                       hparams.ssm_d_state);
                // absent key means true: only the safe-gate formula is implemented
                hparams.kda_safe_gate = true;
                ml.get_key(LLM_KV_KDA_SAFE_GATE,                      hparams.kda_safe_gate, false);
                if (!hparams.kda_safe_gate) {
                    throw std::runtime_error("bailingmoe3: kda.safe_gate = false is not supported");
                }
                ml.get_key(LLM_KV_KDA_GATE_LOWER_BOUND,               hparams.kda_gate_lower_bound);
                // VL files carry mrope sections ([t, h, w] + padding); text-only files omit the key
                ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,     hparams.rope_sections, 4, false);
                // Ling-3.0-tiny sets both limit lists null. 0 is the unclamped value where it is read.
                hparams.swiglu_limits.fill(0.0f);
                hparams.swiglu_limits_shared.fill(0.0f);
                ml.get_key_or_arr(LLM_KV_SWIGLU_CLAMP_EXP,            hparams.swiglu_limits,        hparams.n_layer, false);
                ml.get_key_or_arr(LLM_KV_SWIGLU_CLAMP_SHEXP,          hparams.swiglu_limits_shared, hparams.n_layer, false);

                // one converter writes the tensors but not the key, so the tensors decide.
                // the norm is 1-D and so cannot be transposed, unlike attn_q_a itself
                if (hparams.n_lora_q == 0) {
                    for (uint32_t il = 0; il < hparams.n_layer; ++il) {
                        const std::string probe = LLM_TN(LLM_ARCH_BAILINGMOE3)(LLM_TENSOR_ATTN_Q_A_NORM, "weight", il);
                        if (const auto * meta = ml.get_tensor_meta(probe.c_str())) {
                            hparams.n_lora_q = meta->ne[0];
                            break;
                        }
                    }
                }

                hparams.ssm_n_group = hparams.n_head();
                hparams.ssm_dt_rank = hparams.n_head();
                hparams.ssm_d_inner = hparams.ssm_d_state * hparams.ssm_dt_rank;
                // believe the tensors: a stale count hides the last real layer
                if (hparams.nextn_predict_layers > 0) {
                    const std::string probe = LLM_TN(LLM_ARCH_BAILINGMOE3)(LLM_TENSOR_NEXTN_EH_PROJ, "weight",
                            hparams.n_layer - hparams.nextn_predict_layers);
                    if (ml.get_tensor_meta(probe.c_str()) == nullptr) {
                        hparams.nextn_predict_layers = 0;
                    }
                }
                hparams.n_layer_kv_from_start = hparams.n_layer - hparams.nextn_predict_layers;

                for (uint32_t il = 0; il < hparams.n_layer; ++il) {
                    hparams.recurrent_layer_arr[il] = hparams.n_head_kv_arr[il] == 0;
                }

                // bailingmoe3_loop: same tensors/layout, metadata prefix differs.
                if (ml.get_arch_name() == "bailingmoe3_loop") {
                    ml.get_key(LLM_KV_LOOP_DOT_START, hparams.loop_start);
                    ml.get_key(LLM_KV_LOOP_DOT_END,   hparams.loop_end);
                    ml.get_key(LLM_KV_LOOP_COUNT,     hparams.n_loops);
                    ml.get_key(LLM_KV_LOOP_GATE_RANK, hparams.loop_gate_rank);

                    const uint64_t core = hparams.loop_end > hparams.loop_start
                        ? hparams.loop_end - hparams.loop_start : 0;
                    const uint64_t slots = hparams.n_layer + (hparams.n_loops > 1 ? hparams.n_loops - 1 : 0) * core;
                    if (hparams.n_loops < 2 || core == 0 || hparams.loop_end > hparams.n_layer ||
                            hparams.loop_gate_rank == 0 || slots > LLAMA_MAX_LAYERS) {
                        throw std::runtime_error(format(
                                "bailingmoe3_loop: invalid loop core [%u, %u) with %u passes and gate rank %u for %u layers",
                                hparams.loop_start, hparams.loop_end, hparams.n_loops,
                                hparams.loop_gate_rank, hparams.n_layer));
                    }
                    hparams.n_layer_phys = hparams.n_layer;
                    hparams.n_layer_all  = (uint32_t) slots;
                }

                model.type = e_model::MODEL_UNKNOWN;
            } break;
        case LLM_ARCH_DOTS1:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                ml.get_key(LLM_KV_LEADING_DENSE_BLOCK_COUNT,   hparams.n_layer_dense_lead);
                ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,  hparams.n_ff_exp);
                ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,         hparams.n_expert_shared);
                ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,        hparams.expert_weights_scale);
                ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,         hparams.expert_weights_norm, false);
                ml.get_key(LLM_KV_EXPERT_GATING_FUNC,          hparams.expert_gating_func, false);
                switch (hparams.n_layer) {
                    case 62: model.type = e_model::MODEL_142B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_ERNIE4_5:
        case LLM_ARCH_ERNIE4_5_MOE:
        {
            ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
            if (model.arch == LLM_ARCH_ERNIE4_5_MOE) {
                ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp);
                ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
                ml.get_key(LLM_KV_INTERLEAVE_MOE_LAYER_STEP, hparams.n_moe_layer_step);
                ml.get_key(LLM_KV_LEADING_DENSE_BLOCK_COUNT, hparams.n_layer_dense_lead);
            }

            switch (hparams.n_layer) {
            case 18: model.type = e_model::MODEL_0_3B; break;
            case 28: model.type = e_model::MODEL_21B_A3B; break;
            case 54: model.type = e_model::MODEL_300B_A47B; break;
            default: model.type = e_model::MODEL_UNKNOWN;
            }
        } break;
        case LLM_ARCH_HUNYUAN_MOE:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);
                ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,        hparams.n_ff_exp);
                ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp);

                switch (hparams.n_layer) {
                    case 32: model.type = e_model::MODEL_80B_A13B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_HY_V3:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);
                ml.get_key(LLM_KV_LEADING_DENSE_BLOCK_COUNT,         hparams.n_layer_dense_lead, false);
                ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,        hparams.n_ff_exp);
                ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
                ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,              hparams.expert_weights_scale, false);
                ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,               hparams.expert_weights_norm, false);
                ml.get_key(LLM_KV_EXPERT_GATING_FUNC,                hparams.expert_gating_func, false);
                if (hparams.expert_gating_func == LLM_EXPERT_GATING_FUNC_TYPE_NONE) {
                    hparams.expert_gating_func = LLM_EXPERT_GATING_FUNC_SIGMOID;
                }
                if (hparams.n_ff_shexp == 0) {
                    hparams.n_ff_shexp = hparams.n_ff_exp;
                }

                switch (hparams.n_layer) {
                    case 48: model.type = e_model::MODEL_30B_A3B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_OPENAI_MOE:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,  hparams.n_ff_exp);
                ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,    hparams.n_swa);

                //TODO OAI_MOE: SWA
                //hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
                //hparams.set_swa_pattern(2);

                // TODO: switch (hparams.n_layer)

            } break;
        case LLM_ARCH_MINIMAX_M2:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp);
                ml.get_key(LLM_KV_EXPERT_GATING_FUNC, hparams.expert_gating_func, false);

                switch (hparams.n_layer) {
                    case 62: model.type = e_model::MODEL_230B_A10B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_MINIMAX_M3:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                ml.get_key(LLM_KV_LEADING_DENSE_BLOCK_COUNT,   hparams.n_layer_dense_lead, false);
                ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,  hparams.n_ff_exp);
                ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,         hparams.n_expert_shared);
                ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,        hparams.expert_weights_scale, false);
                ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,         hparams.expert_weights_norm, false);
                ml.get_key(LLM_KV_EXPERT_GATING_FUNC,          hparams.expert_gating_func, false);
                ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head,    false);
                ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size, false);
                ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k,     false);
                ml.get_key(LLM_KV_ATTENTION_INDEXER_BLOCK_SIZE, hparams.indexer_block_size, false);
                // the GGUF counts blocks; --dsa-top-k and the other indexers count cells
                hparams.indexer_top_k *= hparams.indexer_block_size;

                model.type = e_model::MODEL_UNKNOWN;
            } break;
        case LLM_ARCH_SMOLLM3:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                hparams.n_no_rope_layer_step = 4;

                switch (hparams.n_layer) {
                    case 36: model.type = e_model::MODEL_3B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_MISTRAL3:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                ml.get_key(LLM_KV_ATTENTION_TEMPERATURE_SCALE, hparams.f_attn_temp_scale, false);

                ml.get_key(LLM_KV_ROPE_SCALING_YARN_BETA_FAST,   hparams.yarn_beta_fast, false);
                ml.get_key(LLM_KV_ROPE_SCALING_YARN_BETA_SLOW,   hparams.yarn_beta_slow, false);
                ml.get_key(LLM_KV_ROPE_SCALING_YARN_LOG_MUL,     hparams.rope_yarn_log_mul, false);

                if (hparams.f_attn_temp_scale != 0.0f) {
                    hparams.n_attn_temp_floor_scale = hparams.n_ctx_orig_yarn;
                    if (hparams.n_attn_temp_floor_scale == 0) {
                        throw std::runtime_error("invalid n_ctx_orig_yarn for attention temperature scaling");
                    }
                }

                // TODO: this seems to be correct with the case of mscale == mscale_all_dims == 1.0f
                //       but may need further verification with other values
                if (hparams.rope_yarn_log_mul != 0.0f) {
                    float factor = 1.0f / hparams.rope_freq_scale_train;
                    float mscale = 1.0f;
                    float mscale_all_dims = hparams.rope_yarn_log_mul;
                    static auto get_mscale = [](float scale, float mscale) {
                        return scale <= 1.0f ? 1.0f : (0.1f * mscale * logf(scale) + 1.0f);
                    };
                    hparams.yarn_attn_factor = get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dims);
                }

                switch (hparams.n_layer) {
                    case 26: model.type = e_model::MODEL_3B; break;
                    case 34: model.type = e_model::MODEL_8B; break;
                    case 40: model.type = e_model::MODEL_14B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_MIMO2:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);

                ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp);
                ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,   hparams.n_swa);
                ml.get_key(LLM_KV_ROPE_FREQ_BASE_SWA,         hparams.rope_freq_base_train_swa);
                ml.get_key(LLM_KV_ATTENTION_VALUE_SCALE,      hparams.f_attn_v_scale, false);
                //TODO
                //hparams.swa_type = LLAMA_SWA_TYPE_STANDARD; // which is the same as OpenAI
                ml.get_key_or_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.swa_layers, hparams.n_layer);
                ml.get_key(LLM_KV_NEXTN_PREDICT_LAYERS,              hparams.nextn_predict_layers, false);
                // TODO: when MTP is implemented, this should probably be updated if needed
                hparams.n_layer_kv_from_start = hparams.n_layer - hparams.nextn_predict_layers;

                switch (hparams.n_layer) {
                    case 48: model.type = e_model::MODEL_310B_A15B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }

            } break;
        case LLM_ARCH_SEED_OSS:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                switch (hparams.n_layer) {
                    case 64: model.type = e_model::MODEL_36B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_STEP5:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                ml.get_key(LLM_KV_NEXTN_PREDICT_LAYERS, hparams.nextn_predict_layers, false);
                if (hparams.nextn_predict_layers >= hparams.n_layer) {
                    throw std::runtime_error("step5: expected at least one text decoder layer");
                }
                hparams.n_layer_kv_from_start = hparams.n_layer - hparams.nextn_predict_layers;
                ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp);
                ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp);
                hparams.expert_gating_func = LLM_EXPERT_GATING_FUNC_SIGMOID;
                ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE, hparams.expert_weights_scale);
                ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM, hparams.expert_weights_norm);
                ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW, hparams.n_swa);
                ml.get_key_or_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.swa_layers, hparams.n_layer);
                if (!ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_COUNT_PER_LAYER,
                        hparams.rope_dim_per_layer, hparams.n_layer, false)) {
                    uint32_t n_rot_swa = hparams.n_embd_head_k(0);
                    ml.get_key(LLM_KV_ROPE_DIMENSION_COUNT_SWA, n_rot_swa, false);
                    for (uint32_t i = 0; i < hparams.n_layer; ++i) {
                        hparams.rope_dim_per_layer[i] = hparams.swa_layers[i] ? n_rot_swa : hparams.n_rot;
                    }
                }
                if (!ml.get_key_or_arr(LLM_KV_SWIGLU_LIMITS, hparams.swiglu_limits, hparams.n_layer, false)) {
                    ml.get_key_or_arr(LLM_KV_SWIGLU_CLAMP_EXP, hparams.swiglu_limits, hparams.n_layer);
                }
                if (!ml.get_key_or_arr(LLM_KV_SWIGLU_LIMITS_SHARED, hparams.swiglu_limits_shared, hparams.n_layer, false)) {
                    ml.get_key_or_arr(LLM_KV_SWIGLU_CLAMP_SHEXP, hparams.swiglu_limits_shared, hparams.n_layer);
                }
                ml.get_key(format("%s.rope.scaling.apply_mask", ml.get_arch_name().c_str()),
                        hparams.rope_scaling_apply_mask, false);
                hparams.has_rope_freq_base_per_layer = ml.get_key_or_arr(LLM_KV_ROPE_FREQ_BASE_PER_LAYER,
                        hparams.rope_freq_base_per_layer, hparams.n_layer, false);
                const bool have_swa_base = ml.get_key(LLM_KV_ROPE_FREQ_BASE_SWA, hparams.rope_freq_base_train_swa, false);
                if (!hparams.has_rope_freq_base_per_layer && !have_swa_base) {
                    throw std::runtime_error("step5: missing per-layer or sliding-window RoPE frequency base");
                }
            } break;
        case LLM_ARCH_STEP35:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                ml.get_key(LLM_KV_NEXTN_PREDICT_LAYERS, hparams.nextn_predict_layers, false);
                if (hparams.nextn_predict_layers > hparams.n_layer) {
                    throw std::runtime_error(format("step35.nextn_predict_layers (%u) exceeds block_count (%u)",
                            hparams.nextn_predict_layers, hparams.n_layer));
                }
                hparams.n_layer_kv_from_start = hparams.n_layer - hparams.nextn_predict_layers;
                //hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
                // MoE + SWA parameters
                ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,        hparams.n_ff_exp);
                ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
                ml.get_key(LLM_KV_EXPERT_GATING_FUNC,                hparams.expert_gating_func, false);
                ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,              hparams.expert_weights_scale, false);
                ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,               hparams.expert_weights_norm, false);
                // Step35 uses sigmoid gating by default (if not set in GGUF)
                if (hparams.expert_gating_func == LLM_EXPERT_GATING_FUNC_TYPE_NONE) {
                    hparams.expert_gating_func = LLM_EXPERT_GATING_FUNC_SIGMOID;
                }
                ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW, hparams.n_swa);
                bool have_rfb_train_swa = ml.get_key(LLM_KV_ROPE_FREQ_BASE_SWA, hparams.rope_freq_base_train_swa, false);
                ml.get_key_or_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.swa_layers, hparams.n_layer);
                if (!ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_COUNT_PER_LAYER, hparams.rope_dim_per_layer, hparams.n_layer, false)) {
                    for (int i = 0; i < hparams.n_layer; ++i) {
                        hparams.rope_dim_per_layer[i] = hparams.swa_layers[i] ? hparams.n_rot : hparams.n_rot/2;
                    }
                }
                // The following two parameters: one of the two versions must be present in the GGUF
                if (!ml.get_key_or_arr(LLM_KV_SWIGLU_LIMITS,        hparams.swiglu_limits,        hparams.n_layer, false)) {
                     ml.get_key_or_arr(LLM_KV_SWIGLU_CLAMP_EXP,     hparams.swiglu_limits, hparams.n_layer, true);
                }
                if (!ml.get_key_or_arr(LLM_KV_SWIGLU_LIMITS_SHARED, hparams.swiglu_limits_shared, hparams.n_layer, false)) {
                     ml.get_key_or_arr(LLM_KV_SWIGLU_CLAMP_SHEXP,   hparams.swiglu_limits_shared, hparams.n_layer, true);
                }
                // Optional: Step35-only gating for applying rope scaling (HF: yarn_only_types).
                // Default is 3 (apply on all layers) if the key is absent.
                //ml.get_key(format("%s.rope.scaling.apply_mask", ml.get_arch_name().c_str()),
                //    hparams.rope_scaling_apply_mask, false);
                //hparams.has_rope_freq_base_per_layer = ml.get_key_or_arr(
                //    format("%s.rope.freq_base_per_layer", ml.get_arch_name().c_str()),
                //    hparams.rope_freq_base_per_layer, hparams.n_layer, false);
                ml.get_key(format("%s.rope.scaling.apply_mask", ml.get_arch_name().c_str()),
                    hparams.rope_scaling_apply_mask, false);
                hparams.has_rope_freq_base_per_layer = ml.get_key_or_arr(LLM_KV_ROPE_FREQ_BASE_PER_LAYER,
                    hparams.rope_freq_base_per_layer, hparams.n_layer, false);
                GGML_ASSERT(hparams.has_rope_freq_base_per_layer || have_rfb_train_swa);
            } break;
        case LLM_ARCH_LAGUNA:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);

                ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,        hparams.n_ff_exp);
                ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
                hparams.expert_gating_func = LLM_EXPERT_GATING_FUNC_TYPE_NONE;
                ml.get_key(LLM_KV_EXPERT_GATING_FUNC,                hparams.expert_gating_func, false);
                ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,              hparams.expert_weights_scale, false);
                ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,               hparams.expert_weights_norm, false);
                ml.get_key(LLM_KV_LEADING_DENSE_BLOCK_COUNT,          hparams.n_layer_dense_lead, false);
                ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,                hparams.n_expert_shared, false);
                // Older Laguna GGUFs encode one shared expert through the shared FFN length.
                if (hparams.n_expert_shared == 0 && hparams.n_ff_shexp > 0) {
                    hparams.n_expert_shared = 1;
                }
                if (hparams.expert_gating_func == LLM_EXPERT_GATING_FUNC_TYPE_NONE) {
                    hparams.expert_gating_func = LLM_EXPERT_GATING_FUNC_SIGMOID;
                }

                ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW, hparams.n_swa);
                ml.get_key(LLM_KV_ROPE_FREQ_BASE_SWA, hparams.rope_freq_base_train_swa, false);
                hparams.rope_freq_scale_train_swa = 1.0f;
                if (!ml.get_key_or_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.swa_layers, hparams.n_layer, false)) {
                    // Laguna XS.2 alternates full-attention and SWA layers via per-layer head counts.
                    const uint32_t n_head_full = hparams.n_head(0);
                    for (uint32_t i = 0; i < hparams.n_layer; ++i) {
                        hparams.swa_layers[i] = hparams.n_head(i) != n_head_full;
                    }
                }

                const bool found_rope_dim     = ml.get_key(LLM_KV_ROPE_DIMENSION_COUNT,     hparams.n_rot,     false);
                const bool found_rope_dim_swa = ml.get_key(LLM_KV_ROPE_DIMENSION_COUNT_SWA, hparams.n_rot_swa, false);

                // Laguna GGUFs store the number of scalar Q/K dimensions that ggml_rope_ext
                // rotates. Correct files carry those values explicitly. Some early public
                // XS.2 GGUFs omitted both keys, so fall back to the HF XS.2 layout only for
                // missing metadata: full-attention layers rotate half the head, SWA layers
                // rotate the full head. Explicit but wrong halved metadata still needs repair.
                if (hparams.n_swa > 0) {
                    if (!found_rope_dim) {
                        hparams.n_rot = hparams.n_embd_head_k_full / 2;
                    }
                    if (!found_rope_dim_swa) {
                        hparams.n_rot_swa = hparams.n_embd_head_k_swa;
                    }
                }

                ml.get_key(LLM_KV_ROPE_SCALING_YARN_EXT_FACTOR, hparams.yarn_ext_factor, false);
                ml.get_key(LLM_KV_ROPE_SCALING_YARN_ATTN_FACTOR, hparams.yarn_attn_factor, false);
                ml.get_key(LLM_KV_ROPE_SCALING_YARN_BETA_FAST,   hparams.yarn_beta_fast,   false);
                ml.get_key(LLM_KV_ROPE_SCALING_YARN_BETA_SLOW,   hparams.yarn_beta_slow,   false);

                if (!ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_COUNT_PER_LAYER, hparams.rope_dim_per_layer, hparams.n_layer, false)) {
                    for (uint32_t i = 0; i < hparams.n_layer; ++i) {
                        hparams.rope_dim_per_layer[i] = hparams.swa_layers[i] ? hparams.n_rot_swa : hparams.n_rot;
                    }
                }

                switch (hparams.n_layer) {
                    case 40: model.type = e_model::MODEL_33B_A3B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_DFLASH2:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                ml.get_key(LLM_KV_LOGIT_SCALE,                 hparams.f_logit_scale, false);
                hparams.f_final_logit_softcapping = 0.0f;
                ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING,     hparams.f_final_logit_softcapping, false);
                ml.get_key(LLM_KV_EMBEDDING_SCALE,             hparams.f_embedding_scale, false);
                ml.get_key("dflash.block_size",       hparams.dflash_block_size);
                ml.get_key("dflash.conv_kernel_size", hparams.dflash_conv_kernel_size);
                ml.get_key("dflash.conv_group_size",  hparams.dflash_conv_group_size);
                ml.get_key("dflash.selector_rank",    hparams.dflash_selector_rank);
                ml.get_key("dflash.selector_top_k",   hparams.dflash_selector_top_k);
                std::string mode;
                if (ml.get_key("dflash.selector_softcap_mode", mode, false)) {
                    if (mode != "after_correction" && mode != "before_correction") {
                        throw std::runtime_error("invalid DFlash2 selector_softcap_mode: " + mode);
                    }
                    hparams.dflash_softcap_after_correction = mode == "after_correction";
                }
                std::string tap;
                if (ml.get_key("dflash.target_tap", tap, false)) {
                    if (tap != "attn_input" && tap != "output") {
                        throw std::runtime_error("invalid DFlash2 target_tap: " + tap);
                    }
                    hparams.dflash_target_attn_input = tap == "attn_input";
                }
                ml.get_key(LLM_KV_TOKENIZER_MASK_ID,       hparams.dflash_mask_token_id);
                ml.get_key(LLM_KV_ATTENTION_CAUSAL,        hparams.causal_attn, false);
                load_dflash_target_layer_ids(
                        ml,
                        LLM_KV(model.arch)(LLM_KV_DFLASH_TARGET_LAYERS),
                        hparams,
                        true);
                llama_hparams_normalize_dflash_target_layer_ids(hparams, "dflash2");
                uint32_t target_hidden_size = 0;
                ml.get_key("dflash.target_hidden_size", target_hidden_size, false);
                hparams.dflash_n_target_features = target_hidden_size > 0
                        ? target_hidden_size * hparams.dflash_n_target_layers
                        : hparams.n_embd * hparams.dflash_n_target_layers;
                if (hparams.dflash_selector_top_k == 0 ||
                        hparams.n_embd < hparams.dflash_selector_top_k * (hparams.dflash_selector_top_k + 1)) {
                    throw std::runtime_error("dflash2: hidden size is too small for selector top-k lattice");
                }
                ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW, hparams.n_swa, false);
                ml.get_key_or_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.swa_layers, hparams.n_layer, false);
                ml.get_key_or_arr(LLM_KV_ATTENTION_ROPE_PATTERN, hparams.rope_pattern, hparams.n_layer, false);
                hparams.n_layer_kv_from_start = hparams.n_layer;
                hparams.dflash_dsv4 = false;
                model.type = e_model::MODEL_UNKNOWN;
            } break;
        case LLM_ARCH_GLM_LOOP:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                hparams.f_norm_eps = 1e-6f;
                ml.get_key(LLM_KV_ATTENTION_Q_LORA_RANK, hparams.n_lora_q);
                ml.get_key(LLM_KV_ATTENTION_KV_LORA_RANK, hparams.n_lora_kv);
                ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_MLA, hparams.n_embd_head_k_mla_impl, false);
                ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_MLA, hparams.n_embd_head_v_mla_impl, false);
                ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp);
                ml.get_key(LLM_KV_EXPERT_SHARED_COUNT, hparams.n_expert_shared);
                ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
                ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
                ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K, hparams.indexer_top_k);
                ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE, hparams.expert_weights_scale);
                ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM, hparams.expert_weights_norm, false);
                ml.get_key(LLM_KV_LEADING_DENSE_BLOCK_COUNT, hparams.n_layer_dense_lead, false);
                ml.get_key(LLM_KV_EXPERT_GATING_FUNC, hparams.expert_gating_func, false);
                if (hparams.expert_gating_func == LLM_EXPERT_GATING_FUNC_TYPE_NONE) {
                    hparams.expert_gating_func = LLM_EXPERT_GATING_FUNC_SIGMOID;
                }
                ml.get_key(LLM_KV_LOOP_DOT_START, hparams.loop_start);
                ml.get_key(LLM_KV_LOOP_DOT_END, hparams.loop_end);
                ml.get_key(LLM_KV_LOOP_COUNT, hparams.n_loops);
                ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW, hparams.n_swa);
                ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS, hparams.rope_sections, 4, false);
                for (uint32_t i = 0; i < hparams.n_layer; ++i) {
                    hparams.indexer_is_full[i] = (i < 3) || (i % 4 == 2);
                }
                ml.get_key_or_arr(LLM_KV_ATTENTION_INDEXER_TYPES, hparams.indexer_is_full, hparams.n_layer, false);
                if (hparams.n_layer == 0 || hparams.loop_start >= hparams.loop_end ||
                        hparams.loop_end > hparams.n_layer || hparams.n_loops < 2) {
                    throw std::runtime_error("invalid GLM loop configuration");
                }
                const uint32_t n_phys = hparams.n_layer;
                const uint32_t n_all = n_phys + (hparams.n_loops - 1) * (hparams.loop_end - hparams.loop_start);
                if (n_all > LLAMA_MAX_LAYERS) {
                    throw std::runtime_error("GLM loop layer count exceeds LLAMA_MAX_LAYERS");
                }
                hparams.n_layer_phys = n_phys;
                hparams.n_layer_all = n_all;
                hparams.skip_loop_final_norm = true;
                hparams.n_layer_kv_from_start = n_all;
                ml.get_key(LLM_KV_NEXTN_PREDICT_LAYERS, hparams.nextn_predict_layers, false);
                if (hparams.nextn_predict_layers > 0) {
                    hparams.nextn_predict_layers = 0;
                }
                model.type = e_model::MODEL_UNKNOWN;
            } break;
        case LLM_ARCH_DFLASH:
        case LLM_ARCH_DEEPSEEK4:
        case LLM_ARCH_DEEPSEEK41:
        case LLM_ARCH_GLM_DSA:
            {
                if (model.arch == LLM_ARCH_DFLASH) {
                    const bool has_dense_signature =
                            ml.get_tensor_meta("blk.0.attn_q.weight") != nullptr;
                    const bool has_dsv4_signature =
                            ml.get_tensor_meta("blk.0.attn_q_a.weight") != nullptr ||
                            ml.get_tensor_meta("blk.0.hc_attn_base.weight") != nullptr;
                    if (has_dense_signature && has_dsv4_signature) {
                        throw std::runtime_error("dflash: ambiguous dense and DSV4 tensor signatures");
                    }
                    if (!has_dense_signature && !has_dsv4_signature) {
                        throw std::runtime_error("dflash: unrecognized or incomplete tensor signature");
                    }
                    hparams.dflash_dsv4 = has_dsv4_signature;
                }
                const bool dflash_dense = model.arch == LLM_ARCH_DFLASH && !hparams.dflash_dsv4;
                if (dflash_dense) {
                    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                    ml.get_key("dflash.block_size", hparams.dflash_block_size);
                    ml.get_key("dflash.conv_kernel_size", hparams.dflash_conv_kernel_size, false);
                    ml.get_key("dflash.conv_group_size",  hparams.dflash_conv_group_size, false);
                    ml.get_key("dflash.selector_rank",    hparams.dflash_selector_rank, false);
                    ml.get_key("dflash.selector_top_k",   hparams.dflash_selector_top_k, false);
                    uint32_t target_hidden_size = 0;
                    ml.get_key("dflash.target_hidden_size", target_hidden_size, false);
                    ml.get_key(LLM_KV_TOKENIZER_MASK_ID, hparams.dflash_mask_token_id);
                    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW, hparams.n_swa, false);
                    ml.get_key_or_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.swa_layers, hparams.n_layer, false);
                    load_dflash_target_layer_ids(ml, "dflash.target_layers", hparams, true);

                    const ggml_tensor * fc = ml.get_tensor_meta("fc.weight");
                    if (fc == nullptr || fc->ne[0] <= 0 || fc->ne[1] != hparams.n_embd) {
                        throw std::runtime_error("dflash: fc.weight must have shape [n_target_features, embedding_length]");
                    }
                    hparams.dflash_n_target_features = (uint32_t) fc->ne[0];
                    if (target_hidden_size > 0 &&
                            hparams.dflash_n_target_features != target_hidden_size * hparams.dflash_n_target_layers) {
                        throw std::runtime_error("dflash: target_hidden_size does not match fc.weight");
                    }
                    hparams.dflash_backbone_rotary_base = hparams.rope_freq_base_train;
                    hparams.dflash_laguna = false;

                    llama_hparams_normalize_dflash_target_layer_ids(hparams, "dflash");
                    validate_dflash_hparams(hparams, model.arch);

                    hparams.n_layer_kv_from_start = hparams.n_layer;
                    model.type = e_model::MODEL_UNKNOWN;
                    break;
                }
                const bool is_dsv4 = llm_arch_is_dsv4(model.arch) || hparams.dflash_dsv4;
                ml.get_key(LLM_KV_NEXTN_PREDICT_LAYERS, hparams.nextn_predict_layers, false);
                if (llm_arch_is_dsv4(model.arch) && hparams.n_layer == 43 && hparams.nextn_predict_layers > 0) {
                    LLAMA_LOG_WARN("===============================================================================================\n");
                    LLAMA_LOG_WARN("Unexpected number of layers (%d) and nextn_predict_layers (%d) for DeepSeek4-Flash\n",
                            hparams.n_layer, hparams.nextn_predict_layers);
                    LLAMA_LOG_WARN("   -> setting nextn_predict_layers to zero\n");
                    LLAMA_LOG_WARN("===============================================================================================\n");
                    hparams.nextn_predict_layers = 0;
                }
                // Probe the first appended predictor block, or n_layer - 1 for base GGUFs.
                const uint32_t dsv4_probe_offset = std::max<uint32_t>(1, hparams.nextn_predict_layers);
                const uint32_t dsv4_probe_layer = hparams.n_layer > dsv4_probe_offset
                    ? hparams.n_layer - dsv4_probe_offset
                    : 0;
                ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,     hparams.n_ff_exp);
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,    hparams.f_norm_rms_eps);
                // GLM-DSA lightning-indexer k_norm is a (non-RMS) LayerNorm built via LLM_NORM,
                // which uses hparams.f_norm_eps in ggml_norm(). The GGUF only carries the RMS eps,
                // so f_norm_eps stays 0 and CPU ggml_norm aborts (GGML_ASSERT(eps > 0)). On CUDA
                // the kernel does not assert (eps=0 is numerically tolerable), which is why the
                // CPU attention path was never exercised. Mirror the RMS eps so the indexer
                // LayerNorm gets a valid epsilon on all backends. (HF hardcodes 1e-6 for this
                // LayerNorm, but 1e-6 vs 1e-5 is within 4-chunk PPL noise here, so keep the mirror.)
                if (hparams.f_norm_eps <= 0.0f) hparams.f_norm_eps = hparams.f_norm_rms_eps;
                ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS, hparams.rope_sections, 4, false);

                // MoE parameters
                ml.get_key(LLM_KV_EXPERT_COUNT,                hparams.n_expert);
                ml.get_key(LLM_KV_EXPERT_USED_COUNT,           hparams.n_expert_used);
                ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,         hparams.n_expert_shared);
                ml.get_key(LLM_KV_LEADING_DENSE_BLOCK_COUNT,   hparams.n_layer_dense_lead, false);
                ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,        hparams.expert_weights_scale);
                ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,         hparams.expert_weights_norm, false);

                if (is_dsv4) {
                    ml.get_key_or_arr(LLM_KV_SWIGLU_CLAMP_EXP,     hparams.swiglu_limits,   hparams.n_layer);
                    if (!ml.get_key_or_arr(LLM_KV_SWIGLU_CLAMP_SHEXP,   hparams.swiglu_limits_shared, hparams.n_layer, 0)) {
                        hparams.swiglu_limits_shared = hparams.swiglu_limits;
                    }
                }

                // Shared latent-attention ranks used by common hparams and
                // cache helpers. DSV4 has its own CSA/HCA execution graph;
                // this does not select the DeepSeek V3 MLA path.
                ml.get_key(LLM_KV_ATTENTION_Q_LORA_RANK,      hparams.n_lora_q);
                ml.get_key(LLM_KV_ATTENTION_KV_LORA_RANK,     hparams.n_lora_kv, false);
                if (is_dsv4 && hparams.n_lora_kv == 0) {
                    const uint32_t probe_layer = dsv4_probe_layer;
                    if (auto * kv_norm = ml.get_tensor_meta(format("blk.%u.attn_kv_a_norm.weight", probe_layer).c_str())) {
                        hparams.n_lora_kv = (uint32_t) kv_norm->ne[0];
                    } else if (auto * kv = ml.get_tensor_meta(format("blk.%u.attn_kv.weight", probe_layer).c_str())) {
                        const int64_t kv_inner = kv->ne[0] == hparams.n_embd ? kv->ne[1] : kv->ne[0];
                        hparams.n_lora_kv = (uint32_t) kv_inner;
                    } else {
                        auto * kv_a = ml.get_tensor_meta(format("blk.%u.attn_kv_latent.weight", probe_layer).c_str());
                        bool subtract_rope = false;
                        if (kv_a == nullptr) {
                            kv_a = ml.require_tensor_meta(format("blk.%u.attn_kv_a_mqa.weight", probe_layer).c_str());
                            subtract_rope = true;
                        }

                        const int64_t kv_a_inner = kv_a->ne[0] == hparams.n_embd ? kv_a->ne[1] : kv_a->ne[0];
                        if (subtract_rope) {
                            if (kv_a_inner <= hparams.n_rot) {
                                throw std::runtime_error(format(
                                    "%s: unable to infer %s from blk.0.attn_kv_a_mqa.weight shape [%lld, %lld]",
                                    __func__,
                                    ml.llm_kv(LLM_KV_ATTENTION_KV_LORA_RANK).c_str(),
                                    (long long) kv_a->ne[0],
                                    (long long) kv_a->ne[1]));
                            }
                            hparams.n_lora_kv = (uint32_t) (kv_a_inner - hparams.n_rot);
                        } else {
                            hparams.n_lora_kv = (uint32_t) kv_a_inner;
                        }
                    }
                }
                //ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_MLA,   hparams.n_embd_head_k_mla_impl, false);
                //ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_MLA, hparams.n_embd_head_v_mla_impl, false);
                ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp);
                ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,        hparams.n_expert_shared);

                // DSA parameters
                ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
                ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
                ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);

                if (is_dsv4) {
                    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW, hparams.n_swa, false);
                    ml.get_key(LLM_KV_ROPE_FREQ_BASE_SWA, hparams.rope_freq_base_train_swa, false);
                    hparams.rope_freq_scale_train_swa = 1.0f;
                    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.swa_layers, hparams.n_layer, false) && hparams.n_swa > 0) {
                        std::fill(hparams.swa_layers.begin(), hparams.swa_layers.end(), true);
                    }
                    // DSV4 vision: in a non-causal (image) span the window only clips older tokens
                    hparams.swa_full_non_causal = true;

                    const auto * hc_head_base = ml.get_tensor_meta("hc_head_base");
                    const uint32_t probe_layer = dsv4_probe_layer;
                    const auto * wo_a_0 = ml.get_tensor_meta(format("blk.%u.attn_output_a.weight", probe_layer).c_str());
                    const auto * wo_b_0 = ml.get_tensor_meta(format("blk.%u.attn_output_b.weight", probe_layer).c_str());

                    if (!ml.get_key(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT, hparams.dsv4_o_group_count, false) && wo_a_0 != nullptr) {
                        GGML_ASSERT(wo_a_0->ne[0] > 0);
                        hparams.dsv4_o_group_count = (uint32_t) ((hparams.n_head() * hparams.n_embd_head_k(0)) / wo_a_0->ne[0]);
                    }
                    if (!ml.get_key(LLM_KV_ATTENTION_OUTPUT_LORA_RANK, hparams.dsv4_o_lora_rank, false) && wo_b_0 != nullptr) {
                        GGML_ASSERT(hparams.dsv4_o_group_count > 0);
                        hparams.dsv4_o_lora_rank = (uint32_t) (wo_b_0->ne[0] / hparams.dsv4_o_group_count);
                    }
                    if (!ml.get_key(LLM_KV_ATTENTION_COMPRESS_ROPE_FREQ_BASE, hparams.dsv4_compress_rope_base, false)) {
                        hparams.dsv4_compress_rope_base = hparams.rope_freq_base_train_swa != 0.0f
                            ? hparams.rope_freq_base_train_swa
                            : hparams.rope_freq_base_train;
                    }
                    if (!ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT, hparams.dsv4_hc_mult, false)) {
                        if (hc_head_base != nullptr) {
                            hparams.dsv4_hc_mult = (uint32_t) hc_head_base->ne[0];
                        } else if (wo_a_0 != nullptr) {
                            hparams.dsv4_hc_mult = (uint32_t) (wo_a_0->ne[1] / hparams.n_embd);
                        }
                    }
                    // Base GGUFs lack companion output width, derive it from target HC width.
                    if (hparams.n_embd_out == hparams.n_embd && hparams.dsv4_hc_mult > 1) {
                        hparams.n_embd_out = hparams.n_embd * hparams.dsv4_hc_mult;
                    }
                    if (!ml.get_key(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, hparams.dsv4_hc_sinkhorn_iters, false)) {
                        hparams.dsv4_hc_sinkhorn_iters = 3;
                    }
                    if (!ml.get_key(LLM_KV_HYPER_CONNECTION_EPSILON, hparams.dsv4_hc_eps, false)) {
                        hparams.dsv4_hc_eps = hparams.f_norm_rms_eps;
                    }
                    ml.get_key(LLM_KV_HASH_LAYER_COUNT, hparams.dsv4_hash_layer_count, false);

                    if (model.arch == LLM_ARCH_DEEPSEEK41) {
                        // Two layouts carry the same Engram values:
                        //  - engram.*: per-layer engram_embd/engram_q/engram_k, pad_id already a compressed id
                        //  - ple.* (unsloth's GGUFs): one shared per_layer_token_embd whose bucket offsets run on
                        //    across the engram layers, a fused engram_gate (= q*k) per layer, key length in
                        //    embedding_length_per_layer_input and engram.pad_token_id as a *token* id, which
                        //    upstream llama.cpp maps through engram.token_map before hashing
                        model.engram_ple_layout = !ml.get_arr_n(LLM_KV_ENGRAM_LAYER_IDS, hparams.engram_n_layer, false) &&
                                                   ml.get_arr_n(LLM_KV_PLE_LAYERS,       hparams.engram_n_layer, false);
                        const bool ple = model.engram_ple_layout;
                        const llm_kv kv_layers = ple ? LLM_KV_PLE_LAYERS : LLM_KV_ENGRAM_LAYER_IDS;
                        if (!ple) {
                            ml.get_arr_n(LLM_KV_ENGRAM_LAYER_IDS, hparams.engram_n_layer); // required: reports the missing key
                        }
                        if (hparams.engram_n_layer == 0 || hparams.engram_n_layer > LLAMA_MAX_LAYERS) {
                            throw std::runtime_error(format("DeepSeek-V4.1 engram layer count %u is out of range", hparams.engram_n_layer));
                        }
                        {
                            std::vector<uint32_t> ids;
                            ml.get_arr(ml.llm_kv(kv_layers), ids);
                            std::copy_n(ids.begin(), std::min<size_t>(ids.size(), LLAMA_MAX_LAYERS), hparams.engram_layer_ids.begin());
                        }
                        uint32_t pad_token_id = 0;
                        if (ple) {
                            ml.get_key(LLM_KV_PLE_HEADS_PER_NGRAM,        hparams.engram_n_head);
                            ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, hparams.engram_key_length);
                            ml.get_key(LLM_KV_PLE_NGRAM_SIZE,             hparams.engram_max_ngram_size);
                            ml.get_key(LLM_KV_ENGRAM_PAD_TOKEN_ID,        pad_token_id);
                            LLAMA_LOG_INFO("%s: DeepSeek-V4.1 engram: ple.* layout (shared table, fused gate)\n", __func__);
                        } else {
                            ml.get_key(LLM_KV_ENGRAM_HEAD_COUNT,     hparams.engram_n_head);
                            ml.get_key(LLM_KV_ENGRAM_KEY_LENGTH,     hparams.engram_key_length);
                            ml.get_key(LLM_KV_ENGRAM_MAX_NGRAM_SIZE, hparams.engram_max_ngram_size);
                            ml.get_key(LLM_KV_ENGRAM_PAD_ID,         model.engram_pad_id);
                        }
                        if (hparams.engram_n_head == 0 || hparams.engram_max_ngram_size < 2) {
                            throw std::runtime_error("DeepSeek-V4.1 engram needs at least one head and a 2-gram");
                        }
                        for (uint32_t e = 0; e < hparams.engram_n_layer; ++e) {
                            if (hparams.engram_layer_ids[e] >= hparams.n_layer) {
                                throw std::runtime_error(format("engram layer %u is out of range", hparams.engram_layer_ids[e]));
                            }
                        }
                        ml.get_arr(ml.llm_kv(ple ? LLM_KV_PLE_LAYER_MULTIPLIERS : LLM_KV_ENGRAM_MULTIPLIERS), model.engram_multipliers);
                        ml.get_arr(ml.llm_kv(ple ? LLM_KV_PLE_HEAD_VOCAB_SIZES  : LLM_KV_ENGRAM_PRIMES),      model.engram_primes);
                        ml.get_arr(ml.llm_kv(ple ? LLM_KV_PLE_HEAD_OFFSETS      : LLM_KV_ENGRAM_OFFSETS),     model.engram_offsets);
                        ml.get_arr(ml.llm_kv(LLM_KV_ENGRAM_TOKEN_MAP), model.engram_token_map);
                        if (ple) {
                            // the hash pads with a compressed id: map the pad token through the token map,
                            // as upstream llama.cpp does (pad = engram_token_map[engram_pad_id])
                            if (pad_token_id >= model.engram_token_map.size()) {
                                throw std::runtime_error(format("engram pad token %u is outside the token map", pad_token_id));
                            }
                            model.engram_pad_id = model.engram_token_map[pad_token_id];
                        }
                        const size_t n_bucket = (size_t) (hparams.engram_max_ngram_size - 1) * hparams.engram_n_head;
                        if (model.engram_multipliers.size() != (size_t) hparams.engram_n_layer * hparams.engram_max_ngram_size) {
                            throw std::runtime_error("engram multiplier count does not match layers * ngram size");
                        }
                        if (model.engram_primes.size() != (size_t) hparams.engram_n_layer * n_bucket ||
                            model.engram_offsets.size() != model.engram_primes.size()) {
                            throw std::runtime_error("engram prime or offset count does not match layers * buckets");
                        }
                        for (uint64_t p : model.engram_primes) {
                            if (p == 0) throw std::runtime_error("engram prime of zero would divide by zero in the hash");
                        }
                    }

                    uint32_t n_compress_ratios = 0;
                    if (ml.get_arr_n(LLM_KV_ATTENTION_COMPRESS_RATIOS, n_compress_ratios, false)) {
                        if (n_compress_ratios < hparams.n_layer) {
                            throw std::runtime_error("DeepSeek-V4 compress_ratios is shorter than block_count");
                        }
                        std::vector<uint32_t> compress_ratios;
                        ml.get_arr(ml.llm_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS), compress_ratios);
                        std::copy_n(compress_ratios.begin(), hparams.n_layer, hparams.dsv4_compress_ratios.begin());
                    } else {
                        for (uint32_t il = 0; il < hparams.n_layer; ++il) {
                            const bool has_attn_compress =
                                ml.get_tensor_meta(format("blk.%u.attn_compress_kv.weight",   il).c_str()) != nullptr ||
                                ml.get_tensor_meta(format("blk.%u.attn_compressor_kv.weight", il).c_str()) != nullptr;
                            const bool has_indexer =
                                ml.get_tensor_meta(format("blk.%u.indexer.attn_q_b.weight",       il).c_str()) != nullptr ||
                                ml.get_tensor_meta(format("blk.%u.indexer.compress_kv.weight",    il).c_str()) != nullptr ||
                                ml.get_tensor_meta(format("blk.%u.indexer_compressor_kv.weight",  il).c_str()) != nullptr;

                            if (has_indexer && !has_attn_compress) {
                                throw std::runtime_error(format("DeepSeek-V4 layer %u has indexer tensors without attention compressor tensors", il));
                            }

                            hparams.dsv4_compress_ratios[il] = has_indexer ? 4 : (has_attn_compress ? 128 : 0);
                        }
                    }

                    if (model.arch == LLM_ARCH_DEEPSEEK41) {
                        // a source carries a compressor, a key owner indexer.attn_k, an index source
                        // indexer.attn_q_b: walk the layers once and record who reads from whom
                        hparams.dsv4_shared_streams = true;
                        hparams.dsv41_kv_source.fill(-1);
                        hparams.dsv41_index_key_source.fill(-1);
                        hparams.dsv41_topk_source.fill(-1);
                        int32_t last_kv = -1, last_key = -1, last_idx = -1;
                        uint32_t csa_ratio = 0, hca_ratio = 0;
                        uint32_t last_kv_ratio = 0;
                        bool have_kv_source = false;
                        hparams.dsv41_replay_boundary = -1;
                        for (uint32_t il = 0; il < hparams.n_layer; ++il) {
                            const bool has_comp  = ml.get_tensor_meta(format("blk.%u.attn_compressor_kv.weight", il).c_str()) != nullptr;
                            const bool has_gate  = ml.get_tensor_meta(format("blk.%u.attn_compressor_gate.weight", il).c_str()) != nullptr;
                            const bool has_idx_k = ml.get_tensor_meta(format("blk.%u.indexer.attn_k.weight", il).c_str()) != nullptr;
                            const bool has_idx_q = ml.get_tensor_meta(format("blk.%u.indexer.attn_q_b.weight", il).c_str()) != nullptr;
                            if (has_comp)  last_kv  = (int32_t) il;
                            if (has_idx_k) last_key = (int32_t) il;
                            if (has_idx_q) last_idx = (int32_t) il;
                            const uint32_t r = hparams.dsv4_compress_ratios[il];
                            if (r == 0) continue;
                            if (has_comp && last_kv == (int32_t) il) {
                                if (have_kv_source && r != last_kv_ratio && hparams.dsv41_replay_boundary < 0) {
                                    hparams.dsv41_replay_boundary = (int32_t) il;
                                }
                                last_kv_ratio  = r;
                                have_kv_source = true;
                            }
                            if (last_kv < 0 || last_key < 0 || last_idx < 0) {
                                throw std::runtime_error(format("DeepSeek-V4.1 layer %u reads a compressed stream before any layer publishes one", il));
                            }
                            if (r != hparams.dsv4_compress_ratios[last_kv]) {
                                throw std::runtime_error(format("DeepSeek-V4.1 layer %u compresses at ratio %u but reads layer %d, compressed at %u",
                                            il, r, last_kv, hparams.dsv4_compress_ratios[last_kv]));
                            }
                            if (has_comp && !has_gate && r != 1) {
                                throw std::runtime_error(format("DeepSeek-V4.1 layer %u pools %u tokens per row but has no pooling gate", il, r));
                            }
                            hparams.dsv41_kv_source[il]        = last_kv;
                            hparams.dsv41_index_key_source[il] = last_key;
                            hparams.dsv41_topk_source[il]      = last_idx;
                            if (r == csa_ratio || r == hca_ratio) continue;
                            if      (csa_ratio == 0) csa_ratio = r;
                            else if (hca_ratio == 0) hca_ratio = r;
                            else throw std::runtime_error("DeepSeek-V4.1 supports at most two compression ratios");
                        }
                        // a file with no compressed layers is pure sliding window attention; the
                        // ratios only have to stay non-zero for the size arithmetic
                        if (csa_ratio == 0) csa_ratio = 1;
                        if (hca_ratio == 0) hca_ratio = csa_ratio;
                        // V4 splits the two streams by role -- the indexed one at CSA_RATIO, the
                        // other at HCA_RATIO. V4.1 does not: both of its streams carry index
                        // sources (indexer.attn_q_b on layers 2, 8, 14 at ratio 2 and on 20, 24,
                        // 28, 32, 36 at ratio 1 in the released Flash file), so these two hold the
                        // file's compression segments in layer order and nothing reads them as
                        // roles -- the cache arithmetic and the graph both go through the ratio.
                        hparams.dsv4_csa_ratio = csa_ratio;
                        hparams.dsv4_hca_ratio = hca_ratio;
                        hparams.dsv4_csa_overlap = false;
                        hparams.dsv4_hca_overlap = false;
                        hparams.dsv4_hc_lag = true;
                        hparams.dsv4_q_head_norm = false;
                        LLAMA_LOG_INFO("%s: DeepSeek-V4.1 compressed streams: csa ratio %u, hca ratio %u, shared from source layers\n", __func__, csa_ratio, hca_ratio);
                        if (hparams.dsv41_has_replay_segment()) {
                            LLAMA_LOG_INFO("%s: DeepSeek-V4.1 causal encoder-decoder: layers 0..%d encode, %d..%u decode\n",
                                    __func__, hparams.dsv41_replay_boundary - 1, hparams.dsv41_replay_boundary, hparams.n_layer - 1);
                        }
                    }
                    if (hparams.is_v41_separate()) {
                        {
                            uint32_t src = 0;
                            if (ml.get_key(LLM_KV_CANDIDATE_SOURCE_LAYER, src, false)) {
                                hparams.dsv4_candidate_source_layer = (int32_t) src;
                            }
                        }
                        ml.get_key(LLM_KV_CANDIDATE_BLOCK_SIZE,  hparams.dsv4_candidate_block_size,  false);
                        ml.get_key(LLM_KV_CANDIDATE_TOPK_BLOCKS, hparams.dsv4_candidate_topk_blocks, false);
                        if (hparams.dsv4_candidate_source_layer < 0) { hparams.dsv4_candidate_source_layer = 20; }
                        if (hparams.dsv4_candidate_block_size == 0)  { hparams.dsv4_candidate_block_size  = 8; }
                        if (hparams.dsv4_candidate_topk_blocks == 0) { hparams.dsv4_candidate_topk_blocks = 2048; }
                        LLAMA_LOG_INFO("%s: DSV4.1 hierarchical indexer: candidate source layer = %d, block size = %u, top-k blocks = %u\n",
                                __func__, hparams.dsv4_candidate_source_layer,
                                hparams.dsv4_candidate_block_size, hparams.dsv4_candidate_topk_blocks);
                    }
                    if (hparams.dsv4_hc_mult == 0) {
                        throw std::runtime_error("DeepSeek-V4 hyper_connection.count is missing and could not be inferred");
                    }
                    if (hparams.dsv4_o_group_count == 0 || hparams.dsv4_o_lora_rank == 0) {
                        throw std::runtime_error("DeepSeek-V4 output projection metadata is missing and could not be inferred");
                    }
                    if (wo_b_0 != nullptr && (int64_t) hparams.dsv4_o_group_count * hparams.dsv4_o_lora_rank != wo_b_0->ne[0]) {
                        throw std::runtime_error("DeepSeek-V4 inferred output_group_count/output_lora_rank does not match attn_output_b shape");
                    }
                    if (wo_a_0 != nullptr && (int64_t) hparams.dsv4_o_group_count * wo_a_0->ne[0] != (int64_t) hparams.n_head() * hparams.n_embd_head_k(0)) {
                        throw std::runtime_error("DeepSeek-V4 inferred output_group_count does not match attn_output_a shape");
                    }
                }

                for (uint32_t il = 0; il < hparams.n_layer; ++il) {
                    hparams.indexer_is_full[il] = (il <= 1) || (il % 4 == 2);
                }

                // Expert gating function (GLM-4.5 uses sigmoid)
                ml.get_key(LLM_KV_EXPERT_GATING_FUNC,          hparams.expert_gating_func, false);
                if (hparams.expert_gating_func == LLM_EXPERT_GATING_FUNC_TYPE_NONE) {
                    hparams.expert_gating_func = LLM_EXPERT_GATING_FUNC_SIGMOID;
                }

                if (is_dsv4 &&
                    hparams.expert_gating_func != LLM_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS) {
                    throw std::runtime_error("DeepSeek-V4 loader currently expects sqrtsoftplus MoE scoring");
                }

                if (is_dsv4) {
                    hparams.n_layer_kv_from_start = hparams.n_layer;
                } else {
                    ml.get_key(LLM_KV_NEXTN_PREDICT_LAYERS, hparams.nextn_predict_layers, false);
                    hparams.n_layer_kv_from_start = model.mtp
                        ? hparams.n_layer
                        : hparams.n_layer - hparams.nextn_predict_layers;
                }

                switch (hparams.n_layer) {
                    case 61: model.type = MODEL_290B; break;
                    case 79: model.type = MODEL_744B_A40B; break;
                    default: model.type = MODEL_UNKNOWN;
                }
                if (!is_dsv4 && hparams.n_head_kv() == 1) {
                    int n_nead_kv = hparams.n_gqa();
                    if (n_nead_kv%4 != 0 || hparams.n_embd_head_k_full != 576 || hparams.n_embd_head_v_full != 512 ||
                        hparams.n_rot != 64) {
                        LLAMA_LOG_ERROR("==========================================================================\n");
                        LLAMA_LOG_ERROR("Detected incompatible DeepSeek model without a known way to fix it.\n");
                        LLAMA_LOG_ERROR("Sorry, unknown model => cannot fix it => bailing out\n");
                        LLAMA_LOG_ERROR("==========================================================================\n");
                        GGML_ABORT("Fatal error");
                    }
                    LLAMA_LOG_INFO("================= Adjusted mainline llama.cpp MLA tensors to ik_llama.cpp\n");
                    for (auto& item : hparams.n_head_kv_arr) item = n_nead_kv;
                    hparams.n_embd_head_k_full = 192;
                    hparams.n_embd_head_v_full = 128;
                    ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_MLA,   hparams.n_embd_head_k_full);
                    ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_MLA, hparams.n_embd_head_v_full);
                }

                if (model.arch == LLM_ARCH_DFLASH) {
                    hparams.dflash_dsv4 = hparams.dsv4_hc_mult > 0;
                    if (!hparams.dflash_dsv4) {
                        throw std::runtime_error("dflash: hyper_connection.count is required for the official DSV4 schema");
                    }
                    // a V4.1 draft lags its hyper-connection mixes and collapses the output with the last
                    // FFN's mix, as the body does; the absence of output_hc_base.weight is the signature
                    hparams.dflash_dsv41 = ml.get_tensor_meta("output_hc_base.weight") == nullptr;
                    hparams.dflash_block_bidir = hparams.dflash_dsv41;
                    LLAMA_LOG_INFO("%s: DSV4 draft flavor = %s\n", __func__,
                            hparams.dflash_dsv41 ? "V4.1 (lagged hyper-connections, no output head)" : "V4");

                    ml.get_key("dflash.block_size", hparams.dflash_block_size, true);
                    ml.get_key(LLM_KV_TOKENIZER_MASK_ID, hparams.dflash_mask_token_id, true);
                    load_dflash_target_layer_ids(
                            ml,
                            LLM_KV(model.arch)(LLM_KV_DFLASH_TARGET_LAYERS),
                            hparams,
                            true);

                    for (uint32_t i = 0; i < hparams.dflash_n_target_layers; ++i) {
                        if (hparams.dflash_target_layer_ids[i] == 0) {
                            throw std::runtime_error("dflash: target_layers must use one-based IDs");
                        }
                        --hparams.dflash_target_layer_ids[i];
                    }

                    hparams.dflash_n_target_features = hparams.n_embd * hparams.dflash_n_target_layers;
                    hparams.dflash_laguna = false;
                    for (uint32_t i = 0; i < hparams.n_layer; ++i) {
                        if (hparams.dsv4_compress_ratios[i] != 0) {
                            throw std::runtime_error("dflash: DSV4 draft requires uncompressed stages");
                        }
                    }
                    validate_dflash_hparams(hparams, model.arch);
                }
            } break;
        case LLM_ARCH_KIMI_K3:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);
                ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_MLA,          hparams.n_embd_head_k_mla_impl);
                ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_MLA,        hparams.n_embd_head_v_mla_impl);
                ml.get_key(LLM_KV_ATTENTION_Q_LORA_RANK,             hparams.n_lora_q, false);
                ml.get_key(LLM_KV_ATTENTION_KV_LORA_RANK,            hparams.n_lora_kv);
                ml.get_key(LLM_KV_SSM_CONV_KERNEL,                   hparams.ssm_d_conv);
                ml.get_key(LLM_KV_KDA_HEAD_DIM,                      hparams.ssm_d_state);
                ml.get_key(LLM_KV_KDA_GATE_LOWER_BOUND,              hparams.kda_gate_lower_bound, false);
                if (hparams.kda_gate_lower_bound == 0.0f) {
                    hparams.kda_gate_lower_bound = -INFINITY;
                }

                uint32_t n_kda_head = 0;
                for (uint32_t il = 0; il < hparams.n_layer; ++il) {
                    hparams.recurrent_layer_arr[il] = hparams.n_head_kv_arr[il] == 0;
                    if (hparams.recurrent_layer_arr[il]) {
                        n_kda_head = hparams.n_head_arr[il];
                    }
                }

                ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner, false);
                ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank, false);

                if (hparams.ssm_dt_rank == 0) {
                    hparams.ssm_dt_rank = n_kda_head;
                }
                hparams.ssm_n_group = n_kda_head;
                if (hparams.ssm_d_inner == 0) {
                    hparams.ssm_d_inner = hparams.ssm_d_state * hparams.ssm_dt_rank;
                }
                GGML_ASSERT(hparams.ssm_d_state > 0 && hparams.ssm_d_conv > 0);
                GGML_ASSERT(hparams.ssm_d_inner % hparams.ssm_dt_rank == 0);

                ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,               hparams.n_ff_exp);
                ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,               hparams.n_expert_shared);
                ml.get_key(LLM_KV_LEADING_DENSE_BLOCK_COUNT,         hparams.n_layer_dense_lead, false);
                ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,              hparams.expert_weights_scale, false);
                ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,               hparams.expert_weights_norm, false);
                ml.get_key(LLM_KV_EXPERT_GATING_FUNC,                hparams.expert_gating_func);
                ml.get_key(LLM_KV_EXPERT_LATENT_LENGTH,              hparams.moe_latent_size, false);

                ml.get_key(LLM_KV_ATTN_RES_BLOCK_SIZE,               hparams.attn_res_block_size);
                ml.get_key(LLM_KV_ACTIVATION_SITU_BETA,              hparams.situ_beta);
                ml.get_key(LLM_KV_ACTIVATION_SITU_LINEAR_BETA,       hparams.situ_linear_beta);

                for (uint32_t il = 0; il < hparams.n_layer; ++il) {
                    if (!hparams.recurrent_layer_arr[il]) {
                        hparams.n_head_kv_arr[il] = 1;
                    }
                }

                model.type = e_model::MODEL_UNKNOWN;
            } break;
        case LLM_ARCH_GLM5NEXT:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                // The DSA lightning-indexer k_norm is a plain (non-RMS) LayerNorm built via
                // LLM_NORM, which uses hparams.f_norm_eps in ggml_norm(). The GGUF only carries
                // the RMS eps, so mirror it as the DEEPSEEK4/GLM_DSA blocks do.
                if (hparams.f_norm_eps <= 0.0f) {
                    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS, hparams.f_norm_eps, false);
                    if (hparams.f_norm_eps <= 0.0f) {
                        hparams.f_norm_eps = hparams.f_norm_rms_eps;
                    }
                }

                // The NextN/MTP block is appended after the trunk; trunk-only GGUFs still load
                ml.get_key(LLM_KV_NEXTN_PREDICT_LAYERS, hparams.nextn_predict_layers, false);
                // believe the tensors: a stale count hides the last real layer
                if (hparams.nextn_predict_layers > 0) {
                    const std::string probe = LLM_TN(LLM_ARCH_GLM5NEXT)(LLM_TENSOR_NEXTN_EH_PROJ, "weight",
                            hparams.n_layer - hparams.nextn_predict_layers);
                    if (ml.get_tensor_meta(probe.c_str()) == nullptr) {
                        hparams.nextn_predict_layers = 0;
                    }
                }

                // MLA. GLM-5.3-Flash is nope-only (rope.dimension_count == 0), so n_rot stays 0 and
                // the whole q head is the NoPE part
                ml.get_key(LLM_KV_ATTENTION_Q_LORA_RANK,      hparams.n_lora_q);
                ml.get_key(LLM_KV_ATTENTION_KV_LORA_RANK,     hparams.n_lora_kv);
                ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_MLA,   hparams.n_embd_head_k_full);
                ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_MLA, hparams.n_embd_head_v_full);

                // MoE with shared experts; GLM-5.3-Flash uses sigmoid gating
                ml.get_key(LLM_KV_EXPERT_COUNT,                hparams.n_expert);
                ml.get_key(LLM_KV_EXPERT_USED_COUNT,           hparams.n_expert_used);
                ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,         hparams.n_expert_shared, false);
                ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,        hparams.n_ff_exp);
                ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
                if (hparams.n_ff_shexp == 0 && hparams.n_expert_shared > 0) {
                    hparams.n_ff_shexp = hparams.n_ff_exp;
                }
                ml.get_key(LLM_KV_LEADING_DENSE_BLOCK_COUNT,   hparams.n_layer_dense_lead, false);
                ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,        hparams.expert_weights_scale, false);
                ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,         hparams.expert_weights_norm, false);
                ml.get_key(LLM_KV_EXPERT_GATING_FUNC,          hparams.expert_gating_func, false);
                if (hparams.expert_gating_func == LLM_EXPERT_GATING_FUNC_TYPE_NONE) {
                    hparams.expert_gating_func = LLM_EXPERT_GATING_FUNC_SIGMOID;
                }
                // clamped SwiGLU (gate clamped before the SiLU, deepseek4 semantics)
                ml.get_key_or_arr(LLM_KV_SWIGLU_CLAMP_EXP,     hparams.swiglu_limits,        hparams.n_layer, false);
                if (!ml.get_key_or_arr(LLM_KV_SWIGLU_CLAMP_SHEXP, hparams.swiglu_limits_shared, hparams.n_layer, false)) {
                    hparams.swiglu_limits_shared = hparams.swiglu_limits;
                }

                // DSA k-pool indexer. Absent in a GGUF without indexer weights, which then
                // runs dense MLA; indexer_block_size (kpool) is the tokens-per-compressed-key cell
                ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head,    false);
                ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size, false);
                ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k,     false);
                ml.get_key(LLM_KV_ATTENTION_INDEXER_KPOOL,      hparams.indexer_block_size, false);
                if (hparams.indexer_head_size > 0) {
                    GGML_ASSERT(hparams.indexer_n_head > 0 && "GLM5NEXT indexer key length without indexer head count");
                    if (hparams.indexer_block_size > 0 && hparams.indexer_top_k > 0 &&
                            hparams.indexer_top_k % hparams.indexer_block_size != 0) {
                        LLAMA_LOG_WARN("%s: indexer.top_k (%u) is not a multiple of indexer.kpool (%u); top-k will be clamped to whole pools\n",
                                __func__, hparams.indexer_top_k, hparams.indexer_block_size);
                    }
                }

                // hyper-connections (mHC) wrap every trunk attention/FFN block
                ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT, hparams.dsv4_hc_mult);
                ml.get_key(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, hparams.dsv4_hc_sinkhorn_iters);
                if (!ml.get_key(LLM_KV_HYPER_CONNECTION_EPSILON, hparams.dsv4_hc_eps, false)) {
                    hparams.dsv4_hc_eps = hparams.f_norm_rms_eps;
                }
                if (hparams.dsv4_hc_mult == 0) {
                    throw std::runtime_error("GLM5NEXT: hyper_connection.count is required");
                }
                if (hparams.dsv4_hc_sinkhorn_iters == 0) {
                    throw std::runtime_error("GLM5NEXT: hyper_connection.sinkhorn_iterations is required");
                }

                // KDA (kimi-k3 low-rank parameterization on the KDA layers)
                ml.get_key(LLM_KV_SSM_CONV_KERNEL, hparams.ssm_d_conv);
                ml.get_key(LLM_KV_KDA_HEAD_DIM, hparams.ssm_d_state, false);
                if (hparams.ssm_d_state == 0) {
                    // older converters store the KDA head dim as ssm.state_size
                    ml.get_key(LLM_KV_SSM_STATE_SIZE, hparams.ssm_d_state);
                }
                ml.get_key(LLM_KV_KDA_GATE_LOWER_BOUND, hparams.kda_gate_lower_bound, false);
                if (hparams.kda_gate_lower_bound == 0.0f) {
                    hparams.kda_gate_lower_bound = -5.0f;
                }
                GGML_ASSERT(hparams.kda_gate_lower_bound < 0.0f && "GLM5NEXT: only the bounded sigmoid gate is implemented");
                hparams.ssm_dt_rank = hparams.n_head();
                // no ssm.inner_size key in the GGUF: d_inner = head_dim * num_heads
                hparams.ssm_d_inner = hparams.ssm_d_state * hparams.ssm_dt_rank;
                // ssm_n_group (num KDA heads) is not in the GGUF; derive from n_head like bailingmoe3
                if (!ml.get_key(LLM_KV_SSM_GROUP_COUNT, hparams.ssm_n_group, false)) {
                    hparams.ssm_n_group = hparams.n_head();
                }

                // per-layer head_count_kv array: 0 marks the KDA (linear-attention) layers, 1 the MLA
                for (uint32_t il = 0; il < hparams.n_layer; ++il) {
                    hparams.recurrent_layer_arr[il] = hparams.n_head_kv_arr[il] == 0;
                }
                // unlike GLM-5.2 IndexShare, every MLA layer computes its own DSA top-k
                for (uint32_t il = 0; il < hparams.n_layer; ++il) {
                    hparams.indexer_is_full[il] = !hparams.recurrent_layer_arr[il];
                }

                hparams.n_layer_kv_from_start = hparams.n_layer - hparams.nextn_predict_layers;

                switch (hparams.n_layer - hparams.nextn_predict_layers) {
                    case 45: model.type = e_model::MODEL_312B_A17B; break; // GLM-5.3-Flash
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_RICURSIVE:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,    hparams.n_swa);
                ml.get_key(LLM_KV_EMBEDDING_SCALE,             hparams.f_embedding_scale, false);
                ml.get_key_or_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.swa_layers, hparams.n_layer);

                for (uint32_t il = 0; il < hparams.n_layer; ++il) {
                    hparams.rope_pattern[il] = hparams.swa_layers[il];
                }

                hparams.swiglu_limits.fill(0.0f);
                ml.get_key_or_arr(LLM_KV_SWIGLU_CLAMP, hparams.swiglu_limits, hparams.n_layer, false);
                hparams.swiglu_limits_shared = hparams.swiglu_limits;

                switch (hparams.n_layer) {
                    case 80: model.type = e_model::MODEL_65B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }
            } break;
        case LLM_ARCH_MUSE_GLIMMER:
            {
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,    hparams.n_swa);
                ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING,     hparams.f_final_logit_softcapping, false);
                ml.get_key(LLM_KV_LOGIT_SCALE,                 hparams.f_logit_scale);

                hparams.rope_freq_base_train_swa = hparams.rope_freq_base_train;
                ml.get_key(LLM_KV_ROPE_FREQ_BASE_SWA, hparams.rope_freq_base_train_swa, false);

                if (uint32_t swa_period; ml.get_key_or_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, swa_period, false) && swa_period > 0) {
                    for (int il = 0; il < hparams.n_layer; ++il) {
                        hparams.swa_layers[il] = (il % swa_period < swa_period - 1);
                    }
                } else if (!ml.get_key_or_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.swa_layers, hparams.n_layer)) {
                    LLAMA_LOG_WARN("================================ No attention.sliding_window_pattern key found! Assuming a period of 4\n");
                    for (int il = 0; il < hparams.n_layer; ++il) {
                        hparams.swa_layers[il] = (il % 4 < 3);
                    }
                }

                switch (hparams.n_layer - hparams.nextn_predict_layers) {
                    case 52: model.type = e_model::MODEL_30B; break;
                    default: model.type = e_model::MODEL_UNKNOWN;
                }

            } break;
        default: (void)0;
    }

    model.ftype = ml.ftype;

    if (hparams.f_max_alibi_bias > 0.0f) {
        hparams.use_alibi = true;
    }

    // qwen3next-family packed recurrent state layout, kept as an explicit flag:
    // Nemotron-H also has ssm_n_group > 0 but uses the standard Mamba-2 layout
    // (conv state in the k-side row, d_state * d_inner recurrent state).
    hparams.use_qnext_state_layout = llm_arch_uses_qnext_state_layout(model.arch);

    hparams.rope_type = llama_rope_type(&model);
}

bool llama_hparams::is_v41_separate() {
    static const bool is_separate = [] () -> bool {
        if (auto env = std::getenv("V41_SEPARATE"); env != nullptr && env[0] == '0') {
            return false;
        }
        return true;
    }();
    return is_separate;
}
