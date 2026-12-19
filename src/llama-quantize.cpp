#include "llama-impl.h"
#include "llama-model.h"
#include "llama-model-loader.h"
#include "llama-quantize.h"

#include "ggml.h"
#include "ggml-common.h"

#include "iqk/iqk_quantize.h"

#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif

#include <thread>
#include <atomic>
#include <regex>
#include <mutex>
#include <exception>
#include <numeric>
#include <fstream>
#include <filesystem>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#endif

//
// quantization
//

// TODO: replace with ggml API call
#define QK_K 256
#define QK_IQ1BN 64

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

static void zeros(std::ofstream & file, size_t n) {
    char zero = 0;
    for (size_t i = 0; i < n; ++i) {
        file.write(&zero, 1);
    }
}

static void ensure_output_directory(const std::string & filepath) {
    std::filesystem::path p(filepath);
    if (p.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(p.parent_path(), ec);
        if (ec) {
            fprintf(stderr, "Failed to create directory '%s': %s\n", p.parent_path().string().c_str(), ec.message().c_str());
            exit(EXIT_FAILURE);
        }
    }
}

struct quantize_state_internal {
    const llama_model                 & model;
    const llama_model_quantize_params * params;

    int n_attention_wv    = 0;
    int n_ffn_down        = 0;
    int n_ffn_gate        = 0;
    int n_ffn_up          = 0;
    int i_attention_wv    = 0;
    int i_ffn_down        = 0;
    int i_ffn_gate        = 0;
    int i_ffn_up          = 0;

    int n_k_quantized     = 0;
    int n_fallback        = 0;

    bool has_imatrix      = false;

    // used to figure out if a model shares tok_embd with the output weight
    bool has_output       = false;

    quantize_state_internal(const llama_model & model, const llama_model_quantize_params * params)
        : model(model)
        , params(params)
        {}
};

std::pair<ggml_type, int> interleaved_properties(ggml_type type) {
    static std::unordered_map<ggml_type, std::pair<ggml_type, int>> k_map = {
        { GGML_TYPE_Q4_0_R8,     { GGML_TYPE_Q4_0, 8} },
        { GGML_TYPE_Q5_0_R4,     { GGML_TYPE_Q5_0, 4} },
        { GGML_TYPE_Q6_0_R4,     { GGML_TYPE_Q6_0, 4} },
        { GGML_TYPE_Q8_0_R8,     { GGML_TYPE_Q8_0, 8} },
        { GGML_TYPE_Q2_K_R4,     { GGML_TYPE_Q2_K, 4} },
        { GGML_TYPE_Q3_K_R4,     { GGML_TYPE_Q3_K, 4} },
        { GGML_TYPE_Q4_K_R4,     { GGML_TYPE_Q4_K, 4} },
        { GGML_TYPE_Q5_K_R4,     { GGML_TYPE_Q5_K, 4} },
        { GGML_TYPE_Q6_K_R4,     { GGML_TYPE_Q6_K, 4} },
        { GGML_TYPE_IQ2_XXS_R4,  { GGML_TYPE_IQ2_XXS, 4} },
        { GGML_TYPE_IQ2_XS_R4,   { GGML_TYPE_IQ2_XS, 4} },
        { GGML_TYPE_IQ2_S_R4,    { GGML_TYPE_IQ2_S, 4} },
        { GGML_TYPE_IQ3_XXS_R4,  { GGML_TYPE_IQ3_XXS, 4} },
        { GGML_TYPE_IQ3_S_R4,    { GGML_TYPE_IQ3_S, 4} },
        { GGML_TYPE_IQ4_XS_R8,   { GGML_TYPE_IQ4_XS, 8} },
        { GGML_TYPE_IQ4_NL_R4,   { GGML_TYPE_IQ4_NL, 4} },
        { GGML_TYPE_IQ1_S_R4,    { GGML_TYPE_IQ1_S, 4} },
        { GGML_TYPE_IQ1_M_R4,    { GGML_TYPE_IQ1_M, 4} },
        { GGML_TYPE_IQ2_BN_R4,   { GGML_TYPE_IQ2_BN, 4} },
        { GGML_TYPE_IQ2_K_R4,    { GGML_TYPE_IQ2_K, 4} },
        { GGML_TYPE_IQ3_K_R4,    { GGML_TYPE_IQ3_K, 4} },
        { GGML_TYPE_IQ4_K_R4,    { GGML_TYPE_IQ4_K, 4} },
        { GGML_TYPE_IQ4_KS_R4,   { GGML_TYPE_IQ4_KS, 4} },
        { GGML_TYPE_IQ4_KS_R16,  { GGML_TYPE_IQ4_KS, 16} },
        { GGML_TYPE_IQ5_KS_R4,   { GGML_TYPE_IQ5_KS, 4} },
        { GGML_TYPE_IQ5_KS_R16,  { GGML_TYPE_IQ5_KS, 16} },
        { GGML_TYPE_IQ5_K_R4,    { GGML_TYPE_IQ5_K, 4} },
        { GGML_TYPE_MXFP4_R8,    { GGML_TYPE_MXFP4, 8} },
        { GGML_TYPE_PQ2_0_R8,    { GGML_TYPE_PQ2_0, 8} },
        { GGML_TYPE_PTQ1_0_R8,   { GGML_TYPE_PTQ1_0, 8} },
        { GGML_TYPE_Q8_KV_R8,    { GGML_TYPE_Q8_KV, 8} },
        { GGML_TYPE_Q2_0_R8,     { GGML_TYPE_Q2_0, 8} },
        { GGML_TYPE_Q8_K_R8,     { GGML_TYPE_Q8_0, 8} },
        { GGML_TYPE_Q8_K_R16,    { GGML_TYPE_Q8_0, 16} },
        { GGML_TYPE_BF16_R16,    { GGML_TYPE_BF16, 16} },
        { GGML_TYPE_IQ3_KS_R16,   { GGML_TYPE_IQ3_KT, 16} },
    };
    if (auto it = k_map.find(type); it != k_map.end()) return it->second;
    return {type, 1};
}

// The halves of a qwen4exp merged weight pair are loaded as row views, so they must not split an interleaved row group
static bool splits_merged_pair(const llama_model & model, const std::string & name, ggml_type type) {
    if (model.arch != LLM_ARCH_QWEN4EXP) return false;
    int64_t rows_b = 0;
    if      (name.find("_down_inject.weight")   != std::string::npos) rows_b = model.hparams.dsv4_hc_mult;
    else if (name.find("attn_qkv_gate.weight")  != std::string::npos) rows_b = model.hparams.ssm_d_inner;
    else if (name.find("ssm_beta_alpha.weight") != std::string::npos) rows_b = model.hparams.ssm_dt_rank;
    return rows_b % interleaved_properties(type).second != 0;
}

static void llama_tensor_dequantize_internal(
    struct ggml_tensor * tensor, std::vector<no_init<float>> & output, std::vector<std::thread> & workers,
    const size_t nelements, const int nthread
) {
    if (output.size() < nelements) {
        output.resize(nelements);
    }
    float * f32_output = (float *) output.data();

    ggml_type_traits_t qtype;
    if (ggml_is_quantized(tensor->type)) {
        qtype = ggml_internal_get_type_traits(tensor->type);
        if (qtype.to_float == NULL) {
            throw std::runtime_error(format("type %s unsupported for integer quantization: no dequantization available", ggml_type_name(tensor->type)));
        }
    } else if (tensor->type != GGML_TYPE_F16 &&
               tensor->type != GGML_TYPE_BF16) {
        throw std::runtime_error(format("cannot dequantize/convert tensor type %s", ggml_type_name(tensor->type)));
    }

    if (tensor->type == GGML_TYPE_I2_S) {
        // we need to dequantize the entire tensor for I2_S
        qtype.to_float(tensor->data, f32_output, nelements);
        return;
    }

    if (nthread < 2 || (ggml_is_quantized(tensor->type) && qtype.row_meta_size > 0)) {
        if (tensor->type == GGML_TYPE_F16) {
            ggml_fp16_to_fp32_row((ggml_fp16_t *)tensor->data, f32_output, nelements);
        } else if (tensor->type == GGML_TYPE_BF16) {
            ggml_bf16_to_fp32_row((ggml_bf16_t *)tensor->data, f32_output, nelements);
        } else if (ggml_is_quantized(tensor->type)) {
            auto row_size = ggml_row_size(tensor->type, tensor->ne[0]);
            int nrows = ggml_nrows(tensor);
            auto qsrc = (const char *)tensor->data;
            auto num_rows = interleaved_properties(tensor->type).second;
            for (int row = 0; row < nrows; row += num_rows) {
                qtype.to_float(qsrc, f32_output, num_rows*tensor->ne[0]);
                qsrc += num_rows*row_size;
                f32_output += num_rows*tensor->ne[0];
            }
        } else {
            GGML_ABORT("fatal error"); // unreachable
        }
        return;
    }

    auto num_rows = interleaved_properties(tensor->type).second;
    if (num_rows > 1) {
        int nrows = ggml_nrows(tensor);
        auto row_size = ggml_row_size(tensor->type, tensor->ne[0]);
        auto qsrc = (const char *)tensor->data;
        for (int row = 0; row < nrows; row += num_rows) {
            qtype.to_float(qsrc, f32_output, num_rows*tensor->ne[0]);
            qsrc += num_rows*row_size;
            f32_output += num_rows*tensor->ne[0];
        }
        return;
    }

    size_t block_size;
    if (tensor->type == GGML_TYPE_F16 ||
        tensor->type == GGML_TYPE_BF16) {
        block_size = 1;
    } else {
        block_size = (size_t)ggml_blck_size(tensor->type);
    }

    size_t block_size_bytes = ggml_type_size(tensor->type);

    GGML_ASSERT(nelements % block_size == 0);
    size_t nblocks = nelements / block_size;
    size_t blocks_per_thread = nblocks / nthread;
    size_t spare_blocks = nblocks - (blocks_per_thread * nthread); // if blocks aren't divisible by thread count

    size_t in_buff_offs = 0;
    size_t out_buff_offs = 0;

    for (int tnum = 0; tnum < nthread; tnum++) {
        size_t thr_blocks = blocks_per_thread + (tnum == nthread - 1 ? spare_blocks : 0); // num blocks for this thread
        size_t thr_elems = thr_blocks * block_size; // number of elements for this thread
        size_t thr_block_bytes = thr_blocks * block_size_bytes; // number of input bytes for this thread

        auto compute = [qtype] (ggml_type typ, uint8_t * inbuf, float * outbuf, int nels) {
            if (typ == GGML_TYPE_F16) {
                ggml_fp16_to_fp32_row((ggml_fp16_t *)inbuf, outbuf, nels);
            } else if (typ == GGML_TYPE_BF16) {
                ggml_bf16_to_fp32_row((ggml_bf16_t *)inbuf, outbuf, nels);
            } else {
                qtype.to_float(inbuf, outbuf, nels);
            }
        };
        workers.emplace_back(compute, tensor->type, (uint8_t *) tensor->data + in_buff_offs, f32_output + out_buff_offs, thr_elems);
        in_buff_offs += thr_block_bytes;
        out_buff_offs += thr_elems;
    }
    for (auto & w : workers) { w.join(); }
    workers.clear();
}

static ggml_type change_type_if_necessary(ggml_type new_type, int nx, int ny, bool repack_is_forbidden) {
    bool convert_incompatible_tensor = false;
    if (new_type == GGML_TYPE_Q2_K    || new_type == GGML_TYPE_Q3_K    || new_type == GGML_TYPE_Q4_K   ||
        new_type == GGML_TYPE_Q5_K    || new_type == GGML_TYPE_Q6_K    || new_type == GGML_TYPE_IQ4_XS ||
        new_type == GGML_TYPE_IQ2_XS  || new_type == GGML_TYPE_IQ2_XXS || new_type == GGML_TYPE_IQ2_S  ||
        new_type == GGML_TYPE_IQ3_XXS || new_type == GGML_TYPE_IQ1_S   || new_type == GGML_TYPE_IQ3_S  ||
        new_type == GGML_TYPE_IQ1_M   || new_type == GGML_TYPE_IQ4_K   || new_type == GGML_TYPE_IQ2_K  ||
        new_type == GGML_TYPE_IQ5_K   || new_type == GGML_TYPE_IQ3_K   || new_type == GGML_TYPE_Q4_K_R4 ||
        new_type == GGML_TYPE_IQ6_K   || new_type == GGML_TYPE_IQ4_KS  || new_type == GGML_TYPE_IQ4_XS_R8 ||
        new_type == GGML_TYPE_IQ2_KS  || new_type == GGML_TYPE_IQ4_KSS || new_type == GGML_TYPE_Q6_K_R4 ||
        new_type == GGML_TYPE_Q5_K_R4 || new_type == GGML_TYPE_Q3_K_R4 || new_type == GGML_TYPE_Q2_K_R4 ||
        new_type == GGML_TYPE_IQ4_K_R4|| new_type == GGML_TYPE_Q8_K_R8 || new_type == GGML_TYPE_IQ3_K_R4||
        new_type == GGML_TYPE_IQ2_K_R4|| new_type == GGML_TYPE_IQ5_K_R4|| new_type == GGML_TYPE_IQ4_KS_R4 ||
        new_type == GGML_TYPE_IQ3_XXS_R4 || new_type == GGML_TYPE_IQ2_XXS_R4 || new_type == GGML_TYPE_IQ2_XS_R4 ||
        new_type == GGML_TYPE_IQ2_S_R4|| new_type == GGML_TYPE_IQ3_S_R4|| new_type == GGML_TYPE_IQ3_KS ||
        new_type == GGML_TYPE_IQ2_KT  || new_type == GGML_TYPE_IQ3_KT  || new_type == GGML_TYPE_IQ4_KT ||
        new_type == GGML_TYPE_IQ5_KS || new_type == GGML_TYPE_IQ5_KS_R4|| new_type == GGML_TYPE_IQ2_KL ||
        new_type == GGML_TYPE_IQ1_KT  || new_type == GGML_TYPE_IQ1_S_R4 ||
        new_type == GGML_TYPE_IQ1_M_R4 || new_type == GGML_TYPE_NVFP4_KS || new_type == GGML_TYPE_IQ4_NT || new_type == GGML_TYPE_IQ3_NT) {
        const int blck = ggml_row_blck_size(new_type);
        if (nx % blck != 0) {
            LLAMA_LOG_WARN("\n\n%s : tensor cols %d x %d are not divisible by %d, required for %s", __func__, nx, ny, blck, ggml_type_name(new_type));
            convert_incompatible_tensor = true;
        }
    }
    if (new_type == GGML_TYPE_IQ1_BN || new_type == GGML_TYPE_IQ2_BN || new_type == GGML_TYPE_IQ2_BN_R4) {
        if (nx % QK_IQ1BN != 0) {
            convert_incompatible_tensor = true;
        }
    }
    if (new_type == GGML_TYPE_IQ3_KS_R16) {
        if (nx % 32 != 0 || ny % 16 != 0) {
            LLAMA_LOG_WARN("\n\n%s : tensor %d x %d is not compatible with %s (needs cols %% 32 == 0 and rows %% 16 == 0)", __func__, nx, ny, ggml_type_name(new_type));
            convert_incompatible_tensor = true;
        }
    }
    if (convert_incompatible_tensor) {
        switch (new_type) {
            case GGML_TYPE_IQ1_S:
            case GGML_TYPE_IQ1_M: new_type = GGML_TYPE_IQ1_KT; break;
            case GGML_TYPE_IQ2_XXS:
            case GGML_TYPE_IQ2_XXS_R4: new_type = GGML_TYPE_IQ2_KT; break;
            case GGML_TYPE_IQ2_XS:
            case GGML_TYPE_IQ2_XS_R4:
            case GGML_TYPE_IQ2_KS:
            case GGML_TYPE_IQ2_S:
            case GGML_TYPE_IQ2_S_R4:
            case GGML_TYPE_IQ3_XXS:
            case GGML_TYPE_IQ3_XXS_R4:
            case GGML_TYPE_IQ1_S_R4:
            case GGML_TYPE_IQ1_M_R4:
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q2_K_R4:
            case GGML_TYPE_IQ2_K:
            case GGML_TYPE_IQ2_K_R4:
            case GGML_TYPE_IQ2_KL:
            case GGML_TYPE_IQ1_KT:
            case GGML_TYPE_IQ2_KT: new_type = GGML_TYPE_IQ3_KT; break;
            case GGML_TYPE_IQ3_S:
            case GGML_TYPE_IQ3_S_R4:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q3_K_R4:
            case GGML_TYPE_IQ3_KS:
            case GGML_TYPE_IQ3_NT:
            case GGML_TYPE_IQ3_K:
            case GGML_TYPE_IQ3_KS_R16:
            case GGML_TYPE_IQ3_K_R4: new_type = GGML_TYPE_IQ4_KT; break;
            case GGML_TYPE_IQ4_KSS:
            case GGML_TYPE_IQ4_NT:
            case GGML_TYPE_IQ4_KS:
            case GGML_TYPE_IQ4_KS_R4:
            case GGML_TYPE_IQ4_KS_R16:
            case GGML_TYPE_IQ4_XS_R8:
            case GGML_TYPE_IQ3_KT:
            case GGML_TYPE_IQ4_KT:
            case GGML_TYPE_IQ4_XS: new_type = ny % 16 == 0 && !repack_is_forbidden ? GGML_TYPE_IQ4_KS_R16 : GGML_TYPE_IQ4_NL; break;
            case GGML_TYPE_IQ4_K:
            case GGML_TYPE_IQ4_K_R4:
            case GGML_TYPE_Q4_K_R4:
            case GGML_TYPE_IQ5_KS:
            case GGML_TYPE_IQ5_KS_R4:
            case GGML_TYPE_IQ5_KS_R16:
            case GGML_TYPE_Q4_K:   new_type = GGML_TYPE_Q5_0;   break;
            case GGML_TYPE_IQ5_K:
            case GGML_TYPE_IQ5_K_R4:
            case GGML_TYPE_Q5_K_R4:
            case GGML_TYPE_Q5_K:   new_type = GGML_TYPE_Q6_0;   break;
            case GGML_TYPE_IQ6_K:
            case GGML_TYPE_Q6_K_R4:
            case GGML_TYPE_Q8_K_R8:
            case GGML_TYPE_Q6_K:   new_type = GGML_TYPE_Q8_0;   break;
            case GGML_TYPE_NVFP4_KS: new_type = GGML_TYPE_MXFP4; break;
            default: throw std::runtime_error("\nUnsupported tensor size encountered\n");
        }
        if (nx % ggml_row_blck_size(new_type) != 0) {
            new_type = GGML_TYPE_F16;
        }
        LLAMA_LOG_WARN(" - using fallback quantization %s\n", ggml_type_name(new_type));
    }
    return new_type;
}

static bool is_repack_forbidden(const std::string& name) {
    static const std::vector<std::string> k_exact_matches = { {"token_embd.weight"}, {"per_layer_token_embd.weight"} };
    static const std::vector<std::string> k_patterns = { {"engram_k.weight"}, {"engram_q.weight"}, {"engram_embd.weight"} };
    for (auto & match : k_exact_matches) {
        if (name == match) return true;
    }
    for (auto & match : k_patterns) {
        if (auto pos = name.find(match); pos != std::string::npos) return true;
    }
    return false;
}
static bool is_repack_forbidden(const char * tensor_name) {
    std::string name{tensor_name};
    return is_repack_forbidden(name);
}

static ggml_type llama_tensor_get_type(quantize_state_internal & qs, ggml_type new_type, const ggml_tensor * tensor, llama_ftype ftype) {
    const std::string name = ggml_get_name(tensor);

    // TODO: avoid hardcoded tensor names - use the TN_* constants
    const llm_arch arch = qs.model.arch;

    // Reasoning-effort steering vectors stay F32 (they are added to the MoE output as-is).
    if (name.find("ffn_effort_steer.weight") != std::string::npos) {
        return GGML_TYPE_F32;
    }

    // Raon-1/Xing4.0: keep MLA latents at source precision for Q6_K/Q8_0.
    if ((arch == LLM_ARCH_RAON1 || arch == LLM_ARCH_RAON1_NANO || arch == LLM_ARCH_XING4_0) &&
            (ftype == LLAMA_FTYPE_MOSTLY_Q6_K || ftype == LLAMA_FTYPE_MOSTLY_Q8_0) &&
            (name.find("attn_kv_a_mqa.weight") != std::string::npos ||
             name.find("attn_k_b.weight")      != std::string::npos ||
             name.find("attn_v_b.weight")      != std::string::npos)) {
        return tensor->type;
    }
    // Raon-1 nano: keep hc_* and ssm_f_a/ssm_f_b at source precision.
    if (arch == LLM_ARCH_RAON1_NANO &&
            (name.find("hc_")            != std::string::npos ||
             name.find("ssm_f_a.weight") != std::string::npos ||
             name.find("ssm_f_b.weight") != std::string::npos)) {
        return tensor->type;
    }
    const auto       tn = LLM_TN(arch);

    auto use_more_bits = [](int i_layer, int n_layers) -> bool {
        return i_layer < n_layers/8 || i_layer >= 7*n_layers/8 || (i_layer - n_layers/8)%3 == 2;
    };

    auto custom_type = GGML_TYPE_COUNT;
    if (qs.params->custom_quants) {
        using CustomQ = std::pair<std::string, ggml_type>;
        auto& q_rules = *static_cast<const std::vector<CustomQ>*>(qs.params->custom_quants);
        for (auto& rule : q_rules) {
            std::regex pattern(rule.first);
            if (std::regex_search(name, pattern)) {
                custom_type = rule.second;
                break;
            }
        }
    }

    //auto get_layer = [] (const char * name) {
    //    int il;
    //    if (sscanf(name, "blk.%d.", &il) == 1) return il;
    //    return -1;
    //};
    //int il = get_layer(tensor->name);
    //int nl = qs.model.hparams.n_layer;
    //if (ftype == LLAMA_FTYPE_MOSTLY_IQ2_K && (il == 0 || il == nl-1)) {
    //    return GGML_TYPE_IQ3_K;
    //}

    const int n_expert = std::max(1, (int)qs.model.hparams.n_expert);
    auto layer_info = [n_expert] (int i_layer, int n_layer, const char * name) {
        if (n_expert > 1) {
            // Believe it or not, "experts" in the FFN of Mixtral-8x7B are not consecutive, but occasionally randomly
            // sprinkled in the model. Hence, simply dividing i_ffn_down by n_expert does not work
            // for getting the current layer as I initially thought, and we need to resort to parsing the
            // tensor name.
            if (sscanf(name, "blk.%d.", &i_layer) != 1) {
                throw std::runtime_error(format("Failed to determine layer for tensor %s", name));
            }
            if (i_layer < 0 || i_layer >= n_layer) {
                throw std::runtime_error(format("Bad layer %d for tensor %s. Must be in [0, %d)", i_layer, name, n_layer));
            }
        }
        return std::make_pair(i_layer, n_layer);
    };

    if (qs.params->attn_qkv_type < GGML_TYPE_COUNT && name.find("attn_qkv.weight") != std::string::npos) {
        new_type = qs.params->attn_qkv_type;
    }
    // for arches that share the same tensor between the token embeddings and the output, we quantize the token embeddings
    // with the quantization of the output tensor
    else if (name == tn(LLM_TENSOR_OUTPUT, "weight") || (!qs.has_output && name == tn(LLM_TENSOR_TOKEN_EMBD, "weight"))) {
        if (qs.params->output_tensor_type < GGML_TYPE_COUNT) {
            new_type = qs.params->output_tensor_type;
        } else {
            int nx = tensor->ne[0];
            if (arch == LLM_ARCH_FALCON || nx % QK_K != 0) {
                new_type = GGML_TYPE_Q8_0;
            }
            else if (ftype == LLAMA_FTYPE_MOSTLY_IQ2_XXS || ftype == LLAMA_FTYPE_MOSTLY_IQ2_XS || ftype == LLAMA_FTYPE_MOSTLY_IQ3_XXS ||
                     ftype == LLAMA_FTYPE_MOSTLY_IQ1_S   || ftype == LLAMA_FTYPE_MOSTLY_IQ2_S  || ftype == LLAMA_FTYPE_MOSTLY_IQ2_M   ||
                     ftype == LLAMA_FTYPE_MOSTLY_IQ1_M   || ftype == LLAMA_FTYPE_MOSTLY_IQ2_K  || ftype == LLAMA_FTYPE_MOSTLY_IQ3_K   ||
                     ftype == LLAMA_FTYPE_MOSTLY_IQ2_KS     || ftype == LLAMA_FTYPE_MOSTLY_IQ3_K_R4   || ftype == LLAMA_FTYPE_MOSTLY_IQ3_KS || ftype == LLAMA_FTYPE_MOSTLY_IQ3_NT ||
                     ftype == LLAMA_FTYPE_MOSTLY_IQ2_K_R4   || ftype == LLAMA_FTYPE_MOSTLY_IQ3_XXS_R4 || ftype == LLAMA_FTYPE_MOSTLY_IQ2_KL ||
                     ftype == LLAMA_FTYPE_MOSTLY_IQ3_XXS_R4 || ftype == LLAMA_FTYPE_MOSTLY_IQ2_M_R4   ||
                     ftype == LLAMA_FTYPE_MOSTLY_IQ1_S_R4   || ftype == LLAMA_FTYPE_MOSTLY_IQ1_M_R4   ||
                     ftype == LLAMA_FTYPE_MOSTLY_IQ2_KT || ftype == LLAMA_FTYPE_MOSTLY_IQ3_KT || ftype == LLAMA_FTYPE_MOSTLY_IQ1_KT) {
                new_type = !qs.has_output ? GGML_TYPE_IQ4_K : GGML_TYPE_Q5_K;
            }
            else if (ftype == LLAMA_FTYPE_MOSTLY_IQ2_XXS_R4 || ftype == LLAMA_FTYPE_MOSTLY_IQ2_XS_R4) {
                new_type = !qs.has_output ? GGML_TYPE_IQ4_K_R4 : GGML_TYPE_Q5_K_R4;
            }
            else if ((ftype == LLAMA_FTYPE_MOSTLY_IQ3_S || ftype == LLAMA_FTYPE_MOSTLY_IQ3_M || ftype == LLAMA_FTYPE_MOSTLY_IQ3_KL ||
                      ftype == LLAMA_FTYPE_MOSTLY_IQ4_XS || ftype == LLAMA_FTYPE_MOSTLY_IQ3_S_R4 ||
                      ftype == LLAMA_FTYPE_MOSTLY_IQ4_KS || ftype == LLAMA_FTYPE_MOSTLY_IQ4_KSS || ftype == LLAMA_FTYPE_MOSTLY_IQ4_NT || ftype == LLAMA_FTYPE_MOSTLY_IQ4_KS_R4) && !qs.has_output) {
                new_type = GGML_TYPE_IQ5_K;
            }
            else if (new_type != GGML_TYPE_Q8_0 && new_type != GGML_TYPE_Q8_0_R8 && new_type != GGML_TYPE_IQ6_K && new_type != GGML_TYPE_Q6_K_R4 &&
                     new_type != GGML_TYPE_Q8_K_R8 && new_type != GGML_TYPE_Q8_KV && new_type != GGML_TYPE_Q8_KV_R8 &&
                     new_type != GGML_TYPE_Q8_K_R16) {
                new_type = GGML_TYPE_Q6_K;
            }
        }
    } else if (name == "token_embd.weight") {
        if (qs.params->token_embedding_type < GGML_TYPE_COUNT) {
            new_type = qs.params->token_embedding_type;
        } else {
            if (ftype == LLAMA_FTYPE_MOSTLY_IQ2_XXS || ftype == LLAMA_FTYPE_MOSTLY_IQ2_XS ||
                ftype == LLAMA_FTYPE_MOSTLY_IQ1_S   || ftype == LLAMA_FTYPE_MOSTLY_IQ1_M  ||
                ftype == LLAMA_FTYPE_MOSTLY_IQ2_XXS_R4 || ftype == LLAMA_FTYPE_MOSTLY_IQ2_XS_R4 ||
                ftype == LLAMA_FTYPE_MOSTLY_IQ1_S_R4 || ftype == LLAMA_FTYPE_MOSTLY_IQ1_M_R4) {
                new_type = GGML_TYPE_Q2_K;
            }
            else if (ftype == LLAMA_FTYPE_MOSTLY_IQ2_S || ftype == LLAMA_FTYPE_MOSTLY_IQ2_M || ftype == LLAMA_FTYPE_MOSTLY_IQ2_M_R4) {
                new_type = GGML_TYPE_IQ3_S;
            }
            else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_XXS || ftype == LLAMA_FTYPE_MOSTLY_IQ3_KT) {
                new_type = GGML_TYPE_IQ3_S;
            }
            else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_XXS_R4) {
                new_type = GGML_TYPE_IQ3_K;
            }
            else if (ftype == LLAMA_FTYPE_MOSTLY_IQ1_BN || ftype == LLAMA_FTYPE_MOSTLY_IQ2_BN || ftype == LLAMA_FTYPE_MOSTLY_IQ2_BN_R4) {
                new_type = GGML_TYPE_IQ4_NL;
            }
            else if (ftype == LLAMA_FTYPE_MOSTLY_IQ4_NT) {
                new_type = GGML_TYPE_IQ4_KS;
            }
            else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_NT) {
                new_type = GGML_TYPE_IQ3_KS;
            }
        }
    } else if (name == "per_layer_token_embd.weight") {
        if (qs.params->per_layer_token_embedding_type < GGML_TYPE_COUNT) {
            new_type = qs.params->per_layer_token_embedding_type;
        } else {
            if (ftype == LLAMA_FTYPE_MOSTLY_IQ2_XXS || ftype == LLAMA_FTYPE_MOSTLY_IQ2_XS ||
                ftype == LLAMA_FTYPE_MOSTLY_IQ1_S   || ftype == LLAMA_FTYPE_MOSTLY_IQ1_M  ||
                ftype == LLAMA_FTYPE_MOSTLY_IQ2_XXS_R4 || ftype == LLAMA_FTYPE_MOSTLY_IQ2_XS_R4 ||
                ftype == LLAMA_FTYPE_MOSTLY_IQ1_S_R4 || ftype == LLAMA_FTYPE_MOSTLY_IQ1_M_R4) {
                new_type = GGML_TYPE_Q2_K;
            }
            else if (ftype == LLAMA_FTYPE_MOSTLY_IQ2_S || ftype == LLAMA_FTYPE_MOSTLY_IQ2_M || ftype == LLAMA_FTYPE_MOSTLY_IQ2_M_R4) {
                new_type = GGML_TYPE_IQ3_S;
            }
            else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_XXS || ftype == LLAMA_FTYPE_MOSTLY_IQ3_KT) {
                new_type = GGML_TYPE_IQ3_S;
            }
            else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_XXS_R4) {
                new_type = GGML_TYPE_IQ3_K;
            }
            else if (ftype == LLAMA_FTYPE_MOSTLY_IQ1_BN || ftype == LLAMA_FTYPE_MOSTLY_IQ2_BN || ftype == LLAMA_FTYPE_MOSTLY_IQ2_BN_R4) {
                new_type = GGML_TYPE_IQ4_NL;
            }
            else if (ftype == LLAMA_FTYPE_MOSTLY_IQ4_NT) {
                new_type = GGML_TYPE_IQ4_KS;
            }
            else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_NT) {
                new_type = GGML_TYPE_IQ3_KS;
            }
        }
    } else if (ftype == LLAMA_FTYPE_MOSTLY_IQ1_S_R4 || ftype == LLAMA_FTYPE_MOSTLY_IQ1_M_R4) {
        if (name.find("attn_v.weight") != std::string::npos) {
            if (qs.model.hparams.n_expert >= 4 || qs.model.hparams.n_gqa() >= 4) new_type = GGML_TYPE_IQ4_K_R4;
            else if (qs.model.hparams.n_gqa() >= 2) new_type = GGML_TYPE_IQ3_K_R4;
            else new_type = GGML_TYPE_Q2_K_R4;
            ++qs.i_attention_wv;
        }
        else if (qs.model.hparams.n_expert >= 8 && name.find("attn_k") != std::string::npos) {
            new_type = GGML_TYPE_Q4_K_R4;
        }
        else if (qs.model.hparams.n_expert >= 8 && (name.find("blk.0.ffn_down") != std::string::npos ||
                                                    name.find("blk.0.ffn_gate") != std::string::npos ||
                                                    name.find("blk.0.ffn_up") != std::string::npos)) {
            new_type = GGML_TYPE_IQ3_K_R4;
        }
        else if (qs.model.hparams.n_expert >= 8 && name.find("attn_q") != std::string::npos) {
            new_type = GGML_TYPE_Q4_K_R4;
        }
        else if (name.find("attn_qkv.weight") != std::string::npos) {
            new_type = GGML_TYPE_IQ2_K_R4;
        }
        else if (name.find("_shexp.weight") != std::string::npos) {
            new_type = GGML_TYPE_IQ4_K_R4;
        }
        else if (name.find("ffn_down") != std::string::npos) {
            auto [i_layer, n_layer] = layer_info(qs.i_ffn_down, qs.n_ffn_down, name.c_str());
            if (qs.params->ffn_down_type < GGML_TYPE_COUNT) new_type = qs.params->ffn_down_type;
            else if (i_layer < n_layer/8) {
                new_type = GGML_TYPE_Q2_K_R4;
            }
            ++qs.i_ffn_down;
        }
        else if (name.find("attn_output.weight") != std::string::npos) {
            new_type = qs.model.hparams.n_expert >= 4 ? GGML_TYPE_Q5_K_R4 : GGML_TYPE_IQ2_K_R4;
        }
    }
    else if (ftype == LLAMA_FTYPE_MOSTLY_IQ2_KT) {
        if (name.find("attn_v.weight") != std::string::npos) {
            if (qs.model.hparams.n_expert >= 4 || qs.model.hparams.n_gqa() >= 4) new_type = GGML_TYPE_IQ4_K;
            else if (qs.model.hparams.n_gqa() >= 2) new_type = GGML_TYPE_IQ3_K;
            else new_type = GGML_TYPE_Q2_K;
            ++qs.i_attention_wv;
        }
        else if (qs.model.hparams.n_expert >= 8 && name.find("attn_k") != std::string::npos) {
            new_type = GGML_TYPE_Q4_K;
        }
        else if (qs.model.hparams.n_expert >= 8 && (name.find("blk.0.ffn_down") != std::string::npos ||
                                                    name.find("blk.0.ffn_gate") != std::string::npos ||
                                                    name.find("blk.0.ffn_up") != std::string::npos)) {
            new_type = GGML_TYPE_IQ3_K;
        }
        else if (qs.model.hparams.n_expert >= 8 && name.find("attn_q") != std::string::npos) {
            new_type = GGML_TYPE_Q4_K;
        }
        else if (name.find("attn_qkv.weight") != std::string::npos) {
            new_type = GGML_TYPE_IQ3_K;
        }
        else if (name.find("_shexp.weight") != std::string::npos) {
            new_type = GGML_TYPE_IQ4_K;
        }
        else if (name.find("ffn_down") != std::string::npos) {
            auto [i_layer, n_layer] = layer_info(qs.i_ffn_down, qs.n_ffn_down, name.c_str());
            if (qs.params->ffn_down_type < GGML_TYPE_COUNT) new_type = qs.params->ffn_down_type;
            else if (i_layer < n_layer/8) {
                new_type = GGML_TYPE_IQ3_K;
            }
            ++qs.i_ffn_down;
        }
        else if (name.find("attn_output.weight") != std::string::npos) {
            new_type = qs.model.hparams.n_expert >= 4 ? GGML_TYPE_Q5_K : GGML_TYPE_IQ3_K;
        }
    } else if (ftype == LLAMA_FTYPE_MOSTLY_IQ2_XXS || ftype == LLAMA_FTYPE_MOSTLY_IQ2_XS || ftype == LLAMA_FTYPE_MOSTLY_IQ1_S ||
               ftype == LLAMA_FTYPE_MOSTLY_IQ2_S   || ftype == LLAMA_FTYPE_MOSTLY_IQ2_M  || ftype == LLAMA_FTYPE_MOSTLY_IQ1_M ||
               ftype == LLAMA_FTYPE_MOSTLY_IQ2_KS  || ftype == LLAMA_FTYPE_MOSTLY_IQ2_XXS_R4 || ftype == LLAMA_FTYPE_MOSTLY_IQ2_XS_R4 ||
               ftype == LLAMA_FTYPE_MOSTLY_IQ2_M_R4) {
        bool is_iq2_m = ftype == LLAMA_FTYPE_MOSTLY_IQ2_M || ftype == LLAMA_FTYPE_MOSTLY_IQ2_M_R4;
        if (name.find("attn_v.weight") != std::string::npos) {
            if      (qs.model.hparams.n_gqa() >= 4 || qs.model.hparams.n_expert >= 4) new_type = GGML_TYPE_IQ4_K;
            else if (qs.model.hparams.n_gqa() >= 2 || qs.model.hparams.n_expert >= 2) new_type = GGML_TYPE_IQ3_K;
            else new_type = ftype == LLAMA_FTYPE_MOSTLY_IQ2_S || is_iq2_m ? GGML_TYPE_IQ3_S : GGML_TYPE_Q2_K;
            ++qs.i_attention_wv;
        }
        else if (qs.model.hparams.n_expert >= 8 && name.find("attn_k") != std::string::npos) {
            new_type = GGML_TYPE_Q4_K;
        }
        else if (qs.model.hparams.n_expert >= 8 && name.find("attn_q") != std::string::npos) {
            new_type = GGML_TYPE_Q4_K;
        }
        else if (name.find("attn_qkv.weight") != std::string::npos) {
            new_type = ftype == LLAMA_FTYPE_MOSTLY_IQ2_S || is_iq2_m ? GGML_TYPE_IQ3_XXS : GGML_TYPE_IQ2_K;
        }
        else if (name.find("ffn_down") != std::string::npos) {
            if (qs.i_ffn_down < qs.n_ffn_down/8) {
                new_type = ftype == LLAMA_FTYPE_MOSTLY_IQ2_S || is_iq2_m ? GGML_TYPE_IQ3_S : GGML_TYPE_Q2_K;
            }
            ++qs.i_ffn_down;
        }
        else if (name.find("attn_output.weight") != std::string::npos) {
            if (qs.params->attn_output_type < GGML_TYPE_COUNT) new_type = qs.params->attn_output_type;
            else if (qs.model.hparams.n_expert >= 4) {
                new_type = GGML_TYPE_Q5_K;
            } else {
                if (ftype == LLAMA_FTYPE_MOSTLY_IQ1_S || ftype == LLAMA_FTYPE_MOSTLY_IQ1_M) new_type = GGML_TYPE_IQ2_K;
                else if (ftype == LLAMA_FTYPE_MOSTLY_IQ2_S || is_iq2_m) new_type = GGML_TYPE_IQ3_S;
            }
        }
    } else if (name.find("attn_v.weight") != std::string::npos) {
        if      (qs.params->attn_v_type < GGML_TYPE_COUNT) new_type = qs.params->attn_v_type;
        else if (qs.model.hparams.n_expert >= 4) {
            // for the 4-8-expert model, bumping this to Q8_0 trades just ~128MB
            // TODO: explore better strategies
            new_type = GGML_TYPE_Q8_0;
        }
        else if (qs.model.type == MODEL_70B) {
            // In the 70B model we have 8 heads sharing the same attn_v weights. As a result, the attn_v.weight tensor is
            // 8x smaller compared to attn_q.weight. Hence, we can get a nice boost in quantization accuracy with
            // nearly negligible increase in model size by quantizing this tensor with more bits:
            if (new_type == GGML_TYPE_Q3_K || new_type == GGML_TYPE_Q4_K) new_type = GGML_TYPE_Q5_K;
            if (new_type == GGML_TYPE_IQ3_K) new_type = GGML_TYPE_IQ5_K;
        }
        else if (ftype == LLAMA_FTYPE_MOSTLY_Q2_K) {
            new_type = qs.model.hparams.n_gqa() >= 4 ? GGML_TYPE_Q4_K : GGML_TYPE_Q3_K;
        }
        else if (ftype == LLAMA_FTYPE_MOSTLY_IQ2_K) {
            new_type = qs.model.hparams.n_gqa() >= 2 ? GGML_TYPE_IQ4_K : GGML_TYPE_IQ3_K;
        }
        else if (ftype == LLAMA_FTYPE_MOSTLY_IQ2_K_R4) {
            new_type = qs.model.hparams.n_gqa() >= 2 ? GGML_TYPE_IQ4_K_R4 : GGML_TYPE_IQ3_K_R4;
        }
        else if (ftype == LLAMA_FTYPE_MOSTLY_Q2_K_S && qs.model.hparams.n_gqa() >= 4) {
            new_type = GGML_TYPE_Q4_K;
        }
        else if (ftype == LLAMA_FTYPE_MOSTLY_Q2_K_R4 && qs.model.hparams.n_gqa() >= 4) {
            new_type = GGML_TYPE_Q4_K_R4;
        }
        else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_XXS) {
            new_type = qs.model.hparams.n_gqa() >= 4 ? GGML_TYPE_Q4_K : qs.model.hparams.n_gqa() >= 2 ? GGML_TYPE_IQ3_K
                     : !qs.has_imatrix ? GGML_TYPE_IQ3_S : GGML_TYPE_IQ3_XXS;
        }
        else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_KT) {
            //new_type = qs.model.hparams.n_gqa() >= 4 ? GGML_TYPE_IQ4_K : qs.model.hparams.n_gqa() >= 2 ? GGML_TYPE_IQ3_K
            //         : !qs.has_imatrix ? GGML_TYPE_IQ3_K : GGML_TYPE_IQ3_KT;
            new_type = qs.model.hparams.n_gqa() >= 4 ? GGML_TYPE_IQ4_K : GGML_TYPE_IQ3_K;
        }
        else if (ftype == LLAMA_FTYPE_MOSTLY_IQ4_KT) {
            //new_type = qs.model.hparams.n_gqa() >= 4 ? GGML_TYPE_IQ5_K : qs.model.hparams.n_gqa() >= 2 ? GGML_TYPE_IQ4_K
            //         : !qs.has_imatrix ? GGML_TYPE_IQ4_KS : GGML_TYPE_IQ4_KT;
            new_type = qs.model.hparams.n_gqa() >= 4 ? GGML_TYPE_IQ5_K : GGML_TYPE_IQ4_K;
        }
        else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_XXS_R4) {
            new_type = qs.model.hparams.n_gqa() >= 4 ? GGML_TYPE_Q4_K_R4 : qs.model.hparams.n_gqa() >= 2 ? GGML_TYPE_IQ3_K_R4
                     : !qs.has_imatrix ? GGML_TYPE_IQ3_K_R4 : GGML_TYPE_IQ3_XXS_R4;
        }
        else if ((ftype == LLAMA_FTYPE_MOSTLY_IQ3_XS || ftype == LLAMA_FTYPE_MOSTLY_IQ3_S) && qs.model.hparams.n_gqa() >= 2) {
            new_type = GGML_TYPE_IQ4_K;
        }
        else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_S_R4 && qs.model.hparams.n_gqa() >= 2) {
            new_type = GGML_TYPE_IQ4_K_R4;
        }
        else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_K && qs.model.hparams.n_gqa() >= 2) {
            new_type = GGML_TYPE_IQ4_K;
        }
        else if ((ftype == LLAMA_FTYPE_MOSTLY_IQ3_KS || ftype == LLAMA_FTYPE_MOSTLY_IQ3_NT) && qs.model.hparams.n_gqa() >= 2) {
            new_type = GGML_TYPE_IQ4_KS;
        }
        else if (ftype == LLAMA_FTYPE_MOSTLY_IQ2_KL && qs.model.hparams.n_gqa() >= 2) {
            new_type = GGML_TYPE_IQ4_KS;
        }
        else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_K_R4 && qs.model.hparams.n_gqa() >= 2) {
            new_type = GGML_TYPE_IQ4_K_R4;
        }
        else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_KL) {
            new_type = qs.model.hparams.n_gqa() >= 2 ? GGML_TYPE_IQ5_K : GGML_TYPE_IQ4_K;
        }
        else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_M) {
            new_type = qs.model.hparams.n_gqa() >= 2 ? GGML_TYPE_IQ5_K : GGML_TYPE_IQ4_K;
        }
        else if (ftype == LLAMA_FTYPE_MOSTLY_Q3_K_M) {
            new_type = qs.i_attention_wv < 2 ? GGML_TYPE_Q5_K : GGML_TYPE_Q4_K;
        }
        else if (ftype == LLAMA_FTYPE_MOSTLY_Q3_K_L) new_type = GGML_TYPE_Q5_K;
        else if ((ftype == LLAMA_FTYPE_MOSTLY_IQ4_NL || ftype == LLAMA_FTYPE_MOSTLY_IQ4_XS ||
                  ftype == LLAMA_FTYPE_MOSTLY_IQ4_NL_R4 || ftype == LLAMA_FTYPE_MOSTLY_IQ4_XS_R8 ||
                  ftype == LLAMA_FTYPE_MOSTLY_IQ4_KS || ftype == LLAMA_FTYPE_MOSTLY_IQ4_KSS || ftype == LLAMA_FTYPE_MOSTLY_IQ4_NT) && qs.model.hparams.n_gqa() >= 2) {
            new_type = GGML_TYPE_IQ5_K;
        }
        else if (ftype == LLAMA_FTYPE_MOSTLY_IQ4_KS_R4 && qs.model.hparams.n_gqa() >= 2) {
            new_type = GGML_TYPE_IQ5_K_R4;
        }
        else if (ftype == LLAMA_FTYPE_MOSTLY_IQ4_K && qs.model.hparams.n_gqa() >= 2) {
            new_type = GGML_TYPE_IQ5_K;
        }
        else if (ftype == LLAMA_FTYPE_MOSTLY_IQ4_K_R4 && qs.model.hparams.n_gqa() >= 2) {
            new_type = GGML_TYPE_IQ5_K;
        }
        else if ((ftype == LLAMA_FTYPE_MOSTLY_Q4_K_M || ftype == LLAMA_FTYPE_MOSTLY_Q5_K_M) &&
                use_more_bits(qs.i_attention_wv, qs.n_attention_wv)) new_type = GGML_TYPE_Q6_K;
        else if (ftype == LLAMA_FTYPE_MOSTLY_Q4_K_S && qs.i_attention_wv < 4) new_type = GGML_TYPE_Q5_K;
        else if (ftype == LLAMA_FTYPE_MOSTLY_Q4_K_R4 && qs.i_attention_wv < 4) new_type = GGML_TYPE_Q5_K;
        else if (ftype == LLAMA_FTYPE_MOSTLY_Q5_K_S) {
            if (qs.model.hparams.n_vocab >= 127999 && (qs.model.type == MODEL_8B || qs.model.type == MODEL_70B))
                new_type = GGML_TYPE_Q6_K;
        }
        else if (ftype == LLAMA_FTYPE_MOSTLY_IQ5_K || ftype == LLAMA_FTYPE_MOSTLY_IQ5_KS) {
            if (qs.model.hparams.n_vocab >= 127999 && (qs.model.type == MODEL_8B || qs.model.type == MODEL_70B))
                new_type = GGML_TYPE_IQ6_K;
        }
        else if (qs.model.hparams.n_gqa() >= 4 &&
                 !((arch == LLM_ARCH_DFLASH_DRAFT ||
                    (arch == LLM_ARCH_DFLASH && !qs.model.hparams.dflash_dsv4)) &&
                   (ftype == LLAMA_FTYPE_MOSTLY_Q4_K_M || ftype == LLAMA_FTYPE_MOSTLY_Q5_K_M))) {
            if      (new_type == GGML_TYPE_Q2_K || new_type == GGML_TYPE_IQ3_XXS) new_type = GGML_TYPE_IQ3_S;
            else if (new_type == GGML_TYPE_Q2_K_R4 || new_type == GGML_TYPE_IQ3_XXS_R4) new_type = GGML_TYPE_IQ3_K_R4;
            else if (new_type == GGML_TYPE_Q3_K || new_type == GGML_TYPE_IQ3_S) new_type = GGML_TYPE_Q4_K;
            else if (new_type == GGML_TYPE_IQ3_K) new_type = GGML_TYPE_IQ4_K;
            else if (new_type == GGML_TYPE_IQ3_KS || new_type == GGML_TYPE_IQ3_NT) new_type = GGML_TYPE_IQ4_KS;
            else if (new_type == GGML_TYPE_IQ2_KL) new_type = GGML_TYPE_IQ4_KS;
            else if (new_type == GGML_TYPE_IQ3_S_R4) new_type = GGML_TYPE_Q4_K_R4;
            else if (new_type == GGML_TYPE_Q3_K_R4) new_type = GGML_TYPE_Q4_K_R4;
            else if (new_type == GGML_TYPE_Q4_K || new_type == GGML_TYPE_IQ4_XS) new_type = GGML_TYPE_Q5_K;
            else if (new_type == GGML_TYPE_IQ4_NL) new_type = GGML_TYPE_Q5_K;
            else if (new_type == GGML_TYPE_IQ4_K || new_type == GGML_TYPE_IQ4_KS) new_type = GGML_TYPE_IQ5_K;
            else if (new_type == GGML_TYPE_IQ4_NL_R4) new_type = GGML_TYPE_Q5_K;
            else if (new_type == GGML_TYPE_IQ4_XS_R8) new_type = GGML_TYPE_Q5_K;
            else if (new_type == GGML_TYPE_Q5_K) new_type = GGML_TYPE_Q6_K;
            else if (new_type == GGML_TYPE_IQ5_K || new_type == GGML_TYPE_IQ5_KS) new_type = GGML_TYPE_IQ6_K;
        }
        ++qs.i_attention_wv;
    } else if (name.find("attn_k") != std::string::npos) {
        if (qs.params->attn_k_type < GGML_TYPE_COUNT) new_type = qs.params->attn_k_type;
        else if (qs.model.hparams.n_expert >= 4) {
            // for the 4-8-expert model, bumping this to Q8_0 trades just ~128MB
            // TODO: explore better strategies
            new_type = GGML_TYPE_Q8_0;
        }
        else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_XS) {
            new_type = GGML_TYPE_IQ3_XXS; // TODO: explore better strategies?
        }
        else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_XXS || ftype == LLAMA_FTYPE_MOSTLY_IQ3_XXS_R4) {
            new_type = GGML_TYPE_IQ2_S; // TODO: explore better strategies?
        }
    } else if (name.find("attn_q") != std::string::npos) {
        if (qs.params->attn_q_type < GGML_TYPE_COUNT) new_type = qs.params->attn_q_type;
        else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_XS) {
            new_type = GGML_TYPE_IQ3_XXS;
        }
        else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_XXS || ftype == LLAMA_FTYPE_MOSTLY_IQ3_XXS_R4) {
            new_type = GGML_TYPE_IQ2_S;
        }
        else if (ftype == LLAMA_FTYPE_MOSTLY_Q5_K_S) {
            if (qs.model.hparams.n_vocab >= 127999 && (qs.model.type == MODEL_8B || qs.model.type == MODEL_70B))
                new_type = GGML_TYPE_Q4_K;
        }
        else if (ftype == LLAMA_FTYPE_MOSTLY_IQ5_K) {
            if (qs.model.hparams.n_vocab >= 127999 && (qs.model.type == MODEL_8B || qs.model.type == MODEL_70B))
                new_type = GGML_TYPE_IQ4_K;
        }
        else if (ftype == LLAMA_FTYPE_MOSTLY_IQ5_KS) {
            if (qs.model.hparams.n_vocab >= 127999 && (qs.model.type == MODEL_8B || qs.model.type == MODEL_70B))
                new_type = GGML_TYPE_IQ4_KS;
        }
    } else if (name.find("ffn_down") != std::string::npos) {
        auto info = layer_info(qs.i_ffn_down, qs.n_ffn_down, name.c_str());
        int i_layer = info.first, n_layer = info.second;
        if (qs.params->ffn_down_type < GGML_TYPE_COUNT) new_type = qs.params->ffn_down_type;
        else if      (ftype == LLAMA_FTYPE_MOSTLY_Q2_K) new_type = GGML_TYPE_Q3_K;
        else if (ftype == LLAMA_FTYPE_MOSTLY_Q2_K_S) {
            if (i_layer < n_layer/8) new_type = GGML_TYPE_Q4_K;
        }
        else if (ftype == LLAMA_FTYPE_MOSTLY_Q2_K_R4) {
            if (i_layer < n_layer/8) new_type = GGML_TYPE_Q4_K_R4;
        }
        else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_XXS && !qs.has_imatrix) {
            new_type = i_layer < n_layer/8 ? GGML_TYPE_Q4_K : GGML_TYPE_Q3_K;
        }
        else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_KT && !qs.has_imatrix) {
            new_type = i_layer < n_layer/8 ? GGML_TYPE_IQ4_K : GGML_TYPE_IQ3_K;
        }
        else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_XXS_R4 && !qs.has_imatrix) {
            new_type = i_layer < n_layer/8 ? GGML_TYPE_Q4_K_R4 : GGML_TYPE_IQ3_K_R4;
        }
        else if (ftype == LLAMA_FTYPE_MOSTLY_Q3_K_M) {
            new_type = i_layer < n_layer/16 ? GGML_TYPE_Q5_K
                     : arch != LLM_ARCH_FALCON || use_more_bits(i_layer, n_layer) ? GGML_TYPE_Q4_K
                     : GGML_TYPE_Q3_K;
        }
        else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_M && (i_layer < n_layer/8 ||
                    (qs.model.hparams.n_expert >= 4 && use_more_bits(i_layer, n_layer)))) {
            new_type = GGML_TYPE_IQ4_K;
        }
        else if (ftype == LLAMA_FTYPE_MOSTLY_Q3_K_L) {
            new_type = arch == LLM_ARCH_FALCON ? GGML_TYPE_Q4_K : GGML_TYPE_Q5_K;
        }
        else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_KL) {
            new_type = use_more_bits(i_layer, n_layer) ? GGML_TYPE_IQ4_KS : GGML_TYPE_IQ3_K;
        }
        else if (ftype == LLAMA_FTYPE_MOSTLY_Q4_K_M) {
            if (arch == LLM_ARCH_FALCON) {
                new_type = i_layer < n_layer/16 ? GGML_TYPE_Q6_K :
                           use_more_bits(i_layer, n_layer) ? GGML_TYPE_Q5_K : GGML_TYPE_Q4_K;
            } else {
                if (use_more_bits(i_layer, n_layer)) new_type = GGML_TYPE_Q6_K;
            }
        }
        else if (i_layer < n_layer/8 && !qs.has_imatrix &&
                (ftype == LLAMA_FTYPE_MOSTLY_IQ4_NL || ftype == LLAMA_FTYPE_MOSTLY_IQ4_XS ||
                 ftype == LLAMA_FTYPE_MOSTLY_IQ4_KS || ftype == LLAMA_FTYPE_MOSTLY_IQ4_KSS || ftype == LLAMA_FTYPE_MOSTLY_IQ4_NT ||
                 ftype == LLAMA_FTYPE_MOSTLY_IQ4_NL_R4 || ftype == LLAMA_FTYPE_MOSTLY_IQ4_XS_R8)) {
            new_type = GGML_TYPE_Q5_K;
        }
        else if (ftype == LLAMA_FTYPE_MOSTLY_IQ4_KS_R4 && i_layer < n_layer/8 && !qs.has_imatrix) {
            new_type = GGML_TYPE_Q5_K_R4;
        }
        else if (ftype == LLAMA_FTYPE_MOSTLY_Q5_K_M && use_more_bits(i_layer, n_layer)) new_type = GGML_TYPE_Q6_K;
        else if (ftype == LLAMA_FTYPE_MOSTLY_Q4_K_S && arch != LLM_ARCH_FALCON && i_layer < n_layer/8) {
            new_type = GGML_TYPE_Q5_K;
        }
        else if (ftype == LLAMA_FTYPE_MOSTLY_Q4_K_R4 && arch != LLM_ARCH_FALCON && i_layer < n_layer/8) {
            new_type = GGML_TYPE_Q5_K;
        }
        else if ((ftype == LLAMA_FTYPE_MOSTLY_Q4_0 || ftype == LLAMA_FTYPE_MOSTLY_Q5_0)
                && qs.has_imatrix && i_layer < n_layer/8) {
            // Guard against craziness in the first few ffn_down layers that can happen even with imatrix for Q4_0/Q5_0.
            // We only do it when an imatrix is provided because a) we want to make sure that one can always get the
            // same quantization as before imatrix stuff, and b) Q4_1/Q5_1 do go crazy on ffn_down without an imatrix.
            new_type = ftype == LLAMA_FTYPE_MOSTLY_Q4_0 ? GGML_TYPE_Q4_1 : GGML_TYPE_Q5_1;
        }
        else if (ftype == LLAMA_FTYPE_MOSTLY_Q4_0_R8 && qs.has_imatrix && i_layer < n_layer/8) {
            new_type = GGML_TYPE_IQ4_NL_R4;
        }
        ++qs.i_ffn_down;
    } else if (name.find("attn_output.weight") != std::string::npos) {
        if (qs.params->attn_output_type < GGML_TYPE_COUNT) new_type = qs.params->attn_output_type;
        else if (arch != LLM_ARCH_FALCON) {
            if (qs.model.hparams.n_expert >= 4) {
                if (ftype == LLAMA_FTYPE_MOSTLY_Q2_K   || ftype == LLAMA_FTYPE_MOSTLY_IQ3_XS || ftype == LLAMA_FTYPE_MOSTLY_IQ3_XXS ||
                    ftype == LLAMA_FTYPE_MOSTLY_Q3_K_S || ftype == LLAMA_FTYPE_MOSTLY_Q3_K_M || ftype == LLAMA_FTYPE_MOSTLY_IQ4_NL  ||
                    ftype == LLAMA_FTYPE_MOSTLY_Q4_K_S || ftype == LLAMA_FTYPE_MOSTLY_Q4_K_M || ftype == LLAMA_FTYPE_MOSTLY_IQ3_S   ||
                    ftype == LLAMA_FTYPE_MOSTLY_IQ3_M  || ftype == LLAMA_FTYPE_MOSTLY_IQ4_XS || ftype == LLAMA_FTYPE_MOSTLY_IQ4_K   ||
                    ftype == LLAMA_FTYPE_MOSTLY_IQ4_KSS || ftype == LLAMA_FTYPE_MOSTLY_IQ4_NT || ftype == LLAMA_FTYPE_MOSTLY_IQ4_KS ||  ftype == LLAMA_FTYPE_MOSTLY_IQ4_KS_R4 ||
                    ftype == LLAMA_FTYPE_MOSTLY_IQ5_KS || ftype == LLAMA_FTYPE_MOSTLY_IQ5_KS_R4 ||
                    ftype == LLAMA_FTYPE_MOSTLY_IQ2_K  || ftype == LLAMA_FTYPE_MOSTLY_IQ3_K  || ftype == LLAMA_FTYPE_MOSTLY_IQ3_KL  ||
                    ftype == LLAMA_FTYPE_MOSTLY_Q4_K_R4 || ftype == LLAMA_FTYPE_MOSTLY_IQ4_NL_R4 || ftype == LLAMA_FTYPE_MOSTLY_IQ4_XS_R8 ||
                    ftype == LLAMA_FTYPE_MOSTLY_Q3_K_R4 || ftype == LLAMA_FTYPE_MOSTLY_IQ3_KT || ftype == LLAMA_FTYPE_MOSTLY_IQ3_KS || ftype == LLAMA_FTYPE_MOSTLY_IQ3_NT ||
                    ftype == LLAMA_FTYPE_MOSTLY_Q2_K_R4|| ftype == LLAMA_FTYPE_MOSTLY_IQ4_K_R4 || ftype == LLAMA_FTYPE_MOSTLY_IQ3_K_R4 ||
                    ftype == LLAMA_FTYPE_MOSTLY_IQ2_K_R4 || ftype == LLAMA_FTYPE_MOSTLY_IQ3_XXS_R4 || ftype == LLAMA_FTYPE_MOSTLY_IQ3_S_R4) {
                    new_type = GGML_TYPE_Q5_K; // should the IQ_K quants be applied here as the new type for the IQ_K ftypes ?
                    // also, this condition could be reproduced on attn_q, eventually with Q4_K instead of Q5_K.
                }
                else if (ftype == LLAMA_FTYPE_MOSTLY_IQ2_KL) {
                    new_type = GGML_TYPE_IQ4_KS;
                }
            } else {
                if      (ftype == LLAMA_FTYPE_MOSTLY_Q2_K   ) new_type = GGML_TYPE_Q3_K; // This list could be generalized and streamlined
                else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_XXS) new_type = GGML_TYPE_IQ3_S;
                else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_KT && qs.model.hparams.n_gqa() >= 4) new_type = GGML_TYPE_IQ3_K;
                else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_XXS_R4) new_type = GGML_TYPE_IQ3_K_R4;
                else if (ftype == LLAMA_FTYPE_MOSTLY_Q3_K_M ) new_type = GGML_TYPE_Q4_K;
                else if (ftype == LLAMA_FTYPE_MOSTLY_Q3_K_L ) new_type = GGML_TYPE_Q5_K;
                else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_M  ) new_type = GGML_TYPE_IQ4_K;
                else if (ftype == LLAMA_FTYPE_MOSTLY_IQ2_K  ) new_type = GGML_TYPE_IQ3_K;
                else if (ftype == LLAMA_FTYPE_MOSTLY_IQ2_K_R4) new_type = GGML_TYPE_IQ3_K_R4;
                else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_KL ) new_type = GGML_TYPE_IQ4_KS;
            }
        } else {
            if (ftype == LLAMA_FTYPE_MOSTLY_Q3_K_L) new_type = GGML_TYPE_Q4_K;
        }
    }
    else if (name.find("attn_qkv.weight") != std::string::npos) {
        if (qs.params->attn_qkv_type < GGML_TYPE_COUNT) new_type = qs.params->attn_qkv_type;
        else if (ftype == LLAMA_FTYPE_MOSTLY_Q3_K_M || ftype == LLAMA_FTYPE_MOSTLY_Q3_K_L) {
            new_type = GGML_TYPE_Q4_K; // That logic could either be generalized, either be ditched?
        }
        else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_M ) new_type = GGML_TYPE_IQ4_K;
        else if (ftype == LLAMA_FTYPE_MOSTLY_Q4_K_M) new_type = GGML_TYPE_Q5_K;
        else if (ftype == LLAMA_FTYPE_MOSTLY_Q5_K_M) new_type = GGML_TYPE_Q6_K;
    }
    else if (name.find("ffn_gate") != std::string::npos) {
        auto info = layer_info(qs.i_ffn_gate, qs.n_ffn_gate, name.c_str());
        int i_layer = info.first, n_layer = info.second;
        if (qs.params->ffn_gate_type < GGML_TYPE_COUNT) new_type = qs.params->ffn_gate_type;
        else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_XS && (i_layer >= n_layer/8 && i_layer < 7*n_layer/8)) {
            new_type = GGML_TYPE_IQ3_XXS;
        }
        else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_KL && use_more_bits(i_layer, n_layer)) {
            new_type = GGML_TYPE_IQ4_KS;
        }
        ++qs.i_ffn_gate;
    }
    else if (name.find("ffn_up") != std::string::npos) {
        auto info = layer_info(qs.i_ffn_up, qs.n_ffn_up, name.c_str());
        int i_layer = info.first, n_layer = info.second;
        if (qs.params->ffn_up_type < GGML_TYPE_COUNT) new_type = qs.params->ffn_up_type;
        else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_XS && (i_layer >= n_layer/8 && i_layer < 7*n_layer/8)) {
            new_type = GGML_TYPE_IQ3_XXS;
        }
        else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_KL && use_more_bits(i_layer, n_layer)) {
            new_type = GGML_TYPE_IQ4_KS;
        }
        ++qs.i_ffn_up;
    }

    if (custom_type < GGML_TYPE_COUNT) {
        new_type = custom_type;
        LLAMA_LOG_INFO("Using custom type %s for tensor %s\n", ggml_type_name(new_type), name.c_str());
    }

    auto tentative_new_type = new_type;

    auto working_type = change_type_if_necessary(new_type, tensor->ne[0], tensor->ne[1], false);
    if (working_type != new_type) {
        new_type = working_type;
    }

    if (is_repack_forbidden(name)) {
        auto working_type = interleaved_properties(new_type).first;
        if (working_type != new_type) {
            auto next_new_type = change_type_if_necessary(working_type, tensor->ne[0], tensor->ne[1], true);
            printf("\n============ %s tensors cannot be quantized with row-interleaved quants\n", name.c_str());
            printf("---> Changed %s to %s\n", ggml_type_name(new_type), ggml_type_name(next_new_type));
            new_type = next_new_type;
        }
    }

    if (new_type != tentative_new_type) {
        ++qs.n_fallback;
    }

    return new_type;
}

static size_t llama_tensor_quantize_internal(enum ggml_type new_type, const float * f32_data, void * new_data, const int64_t chunk_size, int64_t nrows, int64_t n_per_row,
        const float * imatrix, const quantize_user_data * user_data, std::vector<std::thread> & workers, const int nthread) {
    if (nthread < 2) {
        // single-thread
        size_t new_size = ggml_quantize_chunk(new_type, f32_data, new_data, 0, nrows, n_per_row, imatrix, user_data);
        if (!ggml_validate_row_data(new_type, new_data, new_size)) {
            throw std::runtime_error("quantized data validation failed");
        }
        return new_size;
    }

    std::mutex mutex;
    int64_t counter = 0;
    size_t new_size = 0;
    bool valid = true;
    auto compute = [&mutex, &counter, &new_size, &valid, new_type, f32_data, new_data, chunk_size,
            nrows, n_per_row, imatrix, user_data]() {
        const int64_t nrows_per_chunk = chunk_size / n_per_row;
        size_t local_size = 0;
        while (true) {
            std::unique_lock<std::mutex> lock(mutex);
            int64_t first_row = counter; counter += nrows_per_chunk;
            if (first_row >= nrows) {
                if (local_size > 0) {
                    new_size += local_size;
                }
                break;
            }
            lock.unlock();
            const int64_t this_nrow = std::min(nrows - first_row, nrows_per_chunk);
            size_t this_size = ggml_quantize_chunk(new_type, f32_data, new_data, first_row * n_per_row, this_nrow, n_per_row, imatrix, user_data);
            local_size += this_size;

            // validate the quantized data
            const size_t row_size  = ggml_row_size(new_type, n_per_row);
            void * this_data = (char *) new_data + first_row * row_size;
            if (!ggml_validate_row_data(new_type, this_data, this_size)) {
                std::unique_lock<std::mutex> lock(mutex);
                valid = false;
                break;
            }
        }
    };
    for (int it = 0; it < nthread - 1; ++it) {
        workers.emplace_back(compute);
    }
    compute();
    for (auto & w : workers) { w.join(); }
    workers.clear();
    if (!valid) {
        throw std::runtime_error("quantized data validation failed");
    }
    return new_size;
}

static llama_ftype repacked_ftype(llama_ftype ftype) {
    static std::unordered_map<llama_ftype, llama_ftype> k_map = {
        { LLAMA_FTYPE_MOSTLY_Q4_0,    LLAMA_FTYPE_MOSTLY_Q4_0_R8    },
        { LLAMA_FTYPE_MOSTLY_Q8_0,    LLAMA_FTYPE_MOSTLY_Q8_0_R8    },
        { LLAMA_FTYPE_MOSTLY_Q5_0,    LLAMA_FTYPE_MOSTLY_Q5_0_R4    },
        { LLAMA_FTYPE_MOSTLY_Q2_K,    LLAMA_FTYPE_MOSTLY_Q2_K_R4    },
        { LLAMA_FTYPE_MOSTLY_Q3_K_S,  LLAMA_FTYPE_MOSTLY_Q3_K_R4    },
        { LLAMA_FTYPE_MOSTLY_Q3_K_M,  LLAMA_FTYPE_MOSTLY_Q3_K_R4    },
        { LLAMA_FTYPE_MOSTLY_Q3_K_L,  LLAMA_FTYPE_MOSTLY_Q3_K_R4    },
        { LLAMA_FTYPE_MOSTLY_Q4_K_S,  LLAMA_FTYPE_MOSTLY_Q4_K_R4    },
        { LLAMA_FTYPE_MOSTLY_Q4_K_M,  LLAMA_FTYPE_MOSTLY_Q4_K_R4    },
        { LLAMA_FTYPE_MOSTLY_Q5_K_S,  LLAMA_FTYPE_MOSTLY_Q5_K_R4    },
        { LLAMA_FTYPE_MOSTLY_Q5_K_M,  LLAMA_FTYPE_MOSTLY_Q5_K_R4    },
        { LLAMA_FTYPE_MOSTLY_Q6_K,    LLAMA_FTYPE_MOSTLY_Q6_K_R4    },
        { LLAMA_FTYPE_MOSTLY_IQ2_XXS, LLAMA_FTYPE_MOSTLY_IQ2_XXS_R4 },
        { LLAMA_FTYPE_MOSTLY_IQ2_XS,  LLAMA_FTYPE_MOSTLY_IQ2_XS_R4  },
        { LLAMA_FTYPE_MOSTLY_IQ3_XXS, LLAMA_FTYPE_MOSTLY_IQ3_XXS_R4 },
        { LLAMA_FTYPE_MOSTLY_IQ1_S,   LLAMA_FTYPE_MOSTLY_IQ1_S_R4   },
        { LLAMA_FTYPE_MOSTLY_IQ4_NL,  LLAMA_FTYPE_MOSTLY_IQ4_NL_R4  },
        { LLAMA_FTYPE_MOSTLY_IQ3_S,   LLAMA_FTYPE_MOSTLY_IQ3_S_R4   },
        { LLAMA_FTYPE_MOSTLY_IQ2_M,   LLAMA_FTYPE_MOSTLY_IQ2_M_R4   },
        { LLAMA_FTYPE_MOSTLY_IQ4_XS,  LLAMA_FTYPE_MOSTLY_IQ4_XS_R8  },
        { LLAMA_FTYPE_MOSTLY_IQ1_M,   LLAMA_FTYPE_MOSTLY_IQ1_M_R4   },
        { LLAMA_FTYPE_MOSTLY_Q6_0,    LLAMA_FTYPE_MOSTLY_Q6_0_R4    },
        { LLAMA_FTYPE_MOSTLY_BF16,    LLAMA_FTYPE_MOSTLY_BF16_R16   },
        { LLAMA_FTYPE_MOSTLY_IQ2_BN,  LLAMA_FTYPE_MOSTLY_IQ2_BN_R4  },
        { LLAMA_FTYPE_MOSTLY_IQ2_K,   LLAMA_FTYPE_MOSTLY_IQ2_K_R4   },
        { LLAMA_FTYPE_MOSTLY_IQ3_K,   LLAMA_FTYPE_MOSTLY_IQ3_K_R4   },
        { LLAMA_FTYPE_MOSTLY_IQ4_K,   LLAMA_FTYPE_MOSTLY_IQ4_K_R4   },
        { LLAMA_FTYPE_MOSTLY_IQ5_K,   LLAMA_FTYPE_MOSTLY_IQ5_K_R4   },
        { LLAMA_FTYPE_MOSTLY_IQ4_KS,  LLAMA_FTYPE_MOSTLY_IQ4_KS_R4  },
        { LLAMA_FTYPE_MOSTLY_IQ5_KS,  LLAMA_FTYPE_MOSTLY_IQ5_KS_R4  },
        { LLAMA_FTYPE_MOSTLY_Q8_KV,   LLAMA_FTYPE_MOSTLY_Q8_KV_R8   },
    };
    if (auto it = k_map.find(ftype); it != k_map.end()) return it->second;
    return ftype;
}

#ifdef GGML_USE_CUDA
// Row-split shard: mono kernels, threaded CPU fallback on miss.
static size_t quantize_cuda_shard_rows(ggml_type new_type, const float * f32_data, char * new_data,
        const float * imatrix, int device, int64_t nrows, int64_t n_per_row, int64_t nslice,
        int64_t r0, int64_t nr, size_t row_size, int nthread, const llama_model_quantize_params * params) {
    size_t bytes = 0;
    for (int64_t s = 0; s < nslice; ++s) {
        const float * src_s = f32_data + (s*nrows + r0)*n_per_row;
        char *        dst_s = new_data + (s*nrows + r0)*row_size;
        const float * im_s  = imatrix ? imatrix + s*n_per_row : nullptr;
        size_t nb = ggml_cuda_quantize(device, new_type, src_s, dst_s, nr, n_per_row, 1, im_s);
        if (nb != (size_t)nr*row_size) {
            // Same chunk floor as do_quantize below.
            static const int64_t min_chunk_size = 32 * 512;
            const int64_t chunk_size = (n_per_row >= min_chunk_size
                                     ? n_per_row : n_per_row * ((min_chunk_size + n_per_row - 1)/n_per_row))
                                     * interleaved_properties(new_type).second;
            std::vector<std::thread> fallback_workers;
            nb = llama_tensor_quantize_internal(new_type, src_s, dst_s, chunk_size,
                    nr, n_per_row, im_s, params->user_data, fallback_workers, nthread);
        }
        bytes += nb;
    }
    return bytes;
}

// Largest remainder on group counts, ties low: shards stay multiples of group (repacked asserts).
static void split_rows_by_weight(int64_t nrows, const float * weights, int n_dev, int64_t * rows, int64_t group) {
    if (group < 1) {
        group = 1;
    }
    if (nrows % group != 0) {
        rows[0] = nrows; // not mono-safe: single shard, same as mono
        for (int i = 1; i < n_dev; ++i) {
            rows[i] = 0;
        }
        return;
    }
    const int64_t ngroups = nrows / group;
    double total = 0.0;
    for (int i = 0; i < n_dev; ++i) {
        total += (double) weights[i];
    }
    std::vector<double> frac(n_dev, 0.0);
    int64_t assigned = 0;
    for (int i = 0; i < n_dev; ++i) {
        const double exact = total > 0.0 ? (double) ngroups*(double) weights[i]/total : 0.0;
        const int64_t base = (int64_t) exact;
        rows[i] = base*group;
        frac[i] = exact - (double) base;
        assigned += base;
    }
    for (int64_t left = ngroups - assigned; left > 0; --left) {
        int best = 0;
        for (int i = 1; i < n_dev; ++i) {
            if (frac[i] > frac[best]) {
                best = i;
            }
        }
        rows[best] += group;
        frac[best] = -1.0;
    }
}

// Row-split over n_dev GPUs, one thread per shard.
static size_t do_quantize_cuda_quantize_split(const ggml_tensor * tensor, ggml_type new_type,
        const float * f32_data, char * new_data, const float * imatrix,
        const int * devices, const float * weights, int n_dev, int nthread,
        const llama_model_quantize_params * params) {
    if (n_dev <= 0 || n_dev > 16) {
        return 0;
    }
    const int64_t n_per_row = tensor->ne[0];
    const int64_t nrows     = tensor->ne[1];
    const int64_t nslice    = tensor->ne[2];
    const size_t  row_size  = ggml_row_size(new_type, n_per_row);

    std::vector<int64_t> rows(n_dev, 0);
    split_rows_by_weight(nrows, weights, n_dev, rows.data(), interleaved_properties(new_type).second);
    std::vector<int64_t> offs(n_dev + 1, 0);
    for (int i = 0; i < n_dev; ++i) {
        offs[i + 1] = offs[i] + rows[i];
    }
    // Fallback threads share the budget across shards.
    const int shard_nthread = nthread > 1 ? std::max(1, nthread / n_dev) : 1;

    std::vector<size_t>             bytes(n_dev, 0);
    std::vector<std::exception_ptr> eptrs(n_dev);

    auto run_shard = [&](int idx) {
        try {
            bytes[idx] = quantize_cuda_shard_rows(new_type, f32_data, new_data, imatrix,
                    devices[idx], nrows, n_per_row, nslice, offs[idx], rows[idx], row_size, shard_nthread, params);
        }
        catch (...) {
            eptrs[idx] = std::current_exception();
        }
    };

    std::vector<std::thread> threads;
    for (int i = 0; i < n_dev; ++i) {
        if (rows[i] == 0) {
            continue;
        }
        threads.emplace_back(run_shard, i);
    }
    for (auto & t : threads) {
        t.join();
    }
    for (int i = 0; i < n_dev; ++i) {
        if (eptrs[i]) {
            std::rethrow_exception(eptrs[i]);
        }
    }
    return std::accumulate(bytes.begin(), bytes.end(), size_t(0));
}
#endif

static void do_quantize(int nthread, const ggml_tensor * tensor, ggml_type new_type, const float * f32_data, char * new_data,
        const float * imatrix, std::vector<std::thread> & workers, size_t & new_size, int chunk_size_multiplier,
        const llama_model_quantize_params * params) {
#ifdef GGML_USE_CUDA
    if (params->cuda_quantize) {
        // ne[3] > 1 stays on CPU (unthreaded 4th dim).
        if (tensor->ne[3] <= 1) {
            if (params->cuda_quantize_n_devices > 0) {
                // 2+ devices: row-split (same hashes); missed shards fall back on shared threads.
                new_size = do_quantize_cuda_quantize_split(tensor, new_type, f32_data, new_data, imatrix,
                        params->cuda_quantize_devices, params->cuda_quantize_split, params->cuda_quantize_n_devices, nthread, params);
            } else {
                new_size = ggml_cuda_quantize(params->cuda_quantize_device, new_type, f32_data, new_data, tensor->ne[1], tensor->ne[0], tensor->ne[2], imatrix);
            }
            if (new_size > 0) {
                if (!ggml_validate_row_data(new_type, new_data, new_size)) {
                    throw std::runtime_error("quantized data validation failed");
                }
                return;
            }
        }
    }
#endif
    if (nthread > 1 && (tensor->ne[2] % nthread == 0 || tensor->ne[2] >= 2*nthread)) {
        std::mutex mutex;
        int counter = 0;
        bool valid = true;
        auto compute = [&mutex, &counter, &new_size, &valid, new_type, f32_data, new_data, tensor, imatrix, user_data = params->user_data] () {
            int ne2 = tensor->ne[2];
            auto row_size = ggml_row_size(new_type, tensor->ne[0]);
            auto matrix_size = row_size * tensor->ne[1];
            size_t local_size = 0;
            while (true) {
                std::unique_lock<std::mutex> lock(mutex);
                int i02 = counter++;
                if (i02 >= ne2) {
                    if (local_size > 0) {
                        new_size += local_size;
                    }
                    break;
                }
                lock.unlock();
                auto this_imatrix = imatrix ? imatrix + i02 * tensor->ne[0] : nullptr;
                auto this_data = (char *)new_data + i02*matrix_size;
                auto this_size = ggml_quantize_chunk(new_type, f32_data + i02*tensor->ne[0]*tensor->ne[1], this_data,
                        0, tensor->ne[1], tensor->ne[0], this_imatrix, user_data);
                local_size += this_size;

                // validate the quantized data
                if (!ggml_validate_row_data(new_type, this_data, matrix_size)) {
                    lock.lock();
                    valid = false;
                    break;
                }
            }
        };
        for (int it = 0; it < nthread; ++it) workers.emplace_back(std::thread(compute));
        for (auto & w : workers) w.join();
        workers.clear();
        if (!valid) {
            throw std::runtime_error("quantized data validation failed");
        }
    } else {
        static const int64_t min_chunk_size = 32 * 512;
        const int64_t n_per_row = tensor->ne[0];
        const int64_t nrows     = tensor->ne[1];
        const int64_t chunk_size = (n_per_row >= min_chunk_size
                                 ? n_per_row : n_per_row * ((min_chunk_size + n_per_row - 1)/n_per_row)) * chunk_size_multiplier;

        const int64_t nelements_matrix = tensor->ne[0] * tensor->ne[1];
        const int64_t nchunk = (nelements_matrix + chunk_size - 1)/chunk_size;
        const int64_t nthread_use = nthread > 1 ? std::max((int64_t)1, std::min((int64_t)nthread, nchunk)) : 1;

        // quantize each expert separately since they have different importance matrices
        new_size = 0;
        for (int64_t i03 = 0; i03 < tensor->ne[2]; ++i03) {
            const float * f32_data_03 = f32_data + i03 * nelements_matrix;
            void * new_data_03 = (char *)new_data + ggml_row_size(new_type, n_per_row) * i03 * nrows;
            const float * imatrix_03 = imatrix ? imatrix + i03 * n_per_row : nullptr;

            new_size += llama_tensor_quantize_internal(new_type, f32_data_03, new_data_03, chunk_size,
                    nrows, n_per_row, imatrix_03, params->user_data, workers, nthread_use);
        }
    }
}

static void do_quantize_slabbed(int nthread, const ggml_tensor * tensor, ggml_type new_type,
        std::vector<no_init<float>> & f32_buf, std::vector<no_init<uint8_t>> & work, std::ostream & fout,
        const float * imatrix, std::vector<std::thread> & workers, size_t & new_size, int chunk_size_multiplier,
        const llama_model_quantize_params * params) {
    const int64_t n_per_row = tensor->ne[0];
    const int64_t max_slab_elements = params->slab_size / sizeof(float);
    const int64_t nslices = tensor->ne[2]*tensor->ne[3];
    ggml_tensor slab = *tensor;
    new_size = 0;
    auto quantize_slab = [&](int64_t nelements, const float * slab_imatrix) {
        const float * f32_data = (const float *)slab.data;
        if (tensor->type != GGML_TYPE_F32) {
            llama_tensor_dequantize_internal(&slab, f32_buf, workers, nelements, nthread);
            f32_data = (const float *)f32_buf.data();
        }
        size_t slab_size = 0;
        do_quantize(nthread, &slab, new_type, f32_data, (char *)work.data(),
                slab_imatrix, workers, slab_size, chunk_size_multiplier, params);
        fout.write((const char *)work.data(), slab_size);
        new_size += slab_size;
    };
    if (nslices > 1) {
        // whole slices: do_quantize indexes the imatrix per slice
        const int64_t slice_elements  = n_per_row*tensor->ne[1];
        const size_t  slice_out_bytes = ggml_row_size(new_type, n_per_row)*tensor->ne[1];
        const int64_t slices_per_slab = std::max<int64_t>(1, max_slab_elements/slice_elements);
        if (work.size() < slices_per_slab*slice_out_bytes) work.resize(slices_per_slab*slice_out_bytes);
        for (int64_t first = 0; first < nslices; first += slices_per_slab) {
            const int64_t n = std::min(slices_per_slab, nslices - first);
            slab.ne[2] = n;
            slab.ne[3] = 1;
            slab.data  = (char *)tensor->data + first*tensor->nb[2];
            quantize_slab(n*slice_elements, imatrix ? imatrix + first*n_per_row : nullptr);
        }
    } else {
        const int64_t nrows         = ggml_nrows(tensor);
        const size_t  row_out_bytes = ggml_row_size(new_type, n_per_row);
        const int64_t group = std::lcm<int64_t>(interleaved_properties(tensor->type).second, chunk_size_multiplier);
        int64_t rows_per_slab = std::max<int64_t>(group, max_slab_elements/n_per_row);
        rows_per_slab -= rows_per_slab % group;
        if (work.size() < rows_per_slab*row_out_bytes) work.resize(rows_per_slab*row_out_bytes);
        for (int64_t first = 0; first < nrows; first += rows_per_slab) {
            const int64_t n = std::min(rows_per_slab, nrows - first);
            slab.ne[1] = n;
            slab.ne[2] = 1;
            slab.ne[3] = 1;
            slab.data  = (char *)tensor->data + first*tensor->nb[1];
            quantize_slab(n*n_per_row, imatrix);
        }
    }
}

static void estimate_imatrix_internal(const std::string & fname_inp,
        const llama_model_quantize_params * params, std::unordered_map<std::string, std::vector<float>> & new_imatrix);

static std::string nt_companion_name(const std::string & name, const char * suffix) {
    const std::string w = ".weight";
    const std::string base = name.size() > w.size() && name.compare(name.size() - w.size(), w.size(), w) == 0 ? name.substr(0, name.size() - w.size()) : name;
    return base + suffix;
}

static void nt_exact_values(ggml_type type, const ggml_tensor * tensor, const float * f32_data, const char * qdata, const float * imatrix, int nthread,
        std::vector<int32_t> & cols, std::vector<ggml_bf16_t> & vals) {
    GGML_ASSERT(imatrix && tensor->ne[3] == 1);
    const int64_t K = tensor->ne[0], nr = tensor->ne[1], nm = tensor->ne[2];
    int32_t probe[16];
    const int k = iqk_nt_exact_columns(imatrix, K, probe);
    GGML_ASSERT(k > 0 && k <= 16);
    cols.resize(k*nm);
    vals.resize(nr*k*nm);
    for (int64_t m = 0; m < nm; ++m) GGML_ASSERT(iqk_nt_exact_columns(imatrix + m*K, K, cols.data() + m*k) == k);
    GGML_ASSERT(type == GGML_TYPE_IQ4_NT || type == GGML_TYPE_IQ3_NT);
    const size_t rs = ggml_row_size(type, K);
    std::atomic<int64_t> next{0};
    auto work = [&]() {
        std::vector<float> y(K);
        for (int64_t g0 = next.fetch_add(64); g0 < nm*nr; g0 = next.fetch_add(64)) {
            for (int64_t g = g0; g < std::min(g0 + 64, nm*nr); ++g) {
                const int64_t m = g/nr, r = g%nr;
                if (type == GGML_TYPE_IQ3_NT) dequantize_row_iq3_nt(qdata + g*rs, y.data(), K);
                else dequantize_row_iq4_nt(qdata + g*rs, y.data(), K);
                for (int j = 0; j < k; ++j) {
                    const int c = cols[m*k + j];
                    vals[m*nr*k + j*nr + r] = ggml_fp32_to_bf16(f32_data[g*K + c] - y[c]);
                }
            }
        }
    };
    std::vector<std::thread> th;
    for (int t = 1; t < nthread; ++t) th.emplace_back(work);
    work();
    for (auto & t : th) t.join();
}

static std::vector<uint8_t> nt_read_tensor(llama_model_loader & ml, int i) {
    const auto * w = ml.get_weight(i);
    std::vector<uint8_t> data(ggml_nbytes(w->tensor));
    ml.files.at(w->idx)->seek(w->offs, SEEK_SET);
    ml.files.at(w->idx)->read_raw(data.data(), data.size());
    return data;
}

static void nt_restore_exact_values(llama_model_loader & ml, int i_cols, int i_vals, const ggml_tensor * tensor, float * f32_data) {
    const ggml_tensor * vt = ml.get_weight(i_vals)->tensor;
    const int64_t K = tensor->ne[0], nr = tensor->ne[1], nm = tensor->ne[2], k = vt->ne[1];
    const auto cols = nt_read_tensor(ml, i_cols);
    const auto vals = nt_read_tensor(ml, i_vals);
    const int32_t * c = (const int32_t *) cols.data();
    for (int64_t m = 0; m < nm; ++m) {
        for (int64_t j = 0; j < k; ++j) {
            const int32_t col = c[m*k + j];
            GGML_ASSERT(col >= 0 && col < K);
            for (int64_t r = 0; r < nr; ++r) {
                const int64_t iv = m*nr*k + j*nr + r;
                const float v = vt->type == GGML_TYPE_F32 ? ((const float *) vals.data())[iv] : ggml_bf16_to_fp32(((const ggml_bf16_t *) vals.data())[iv]);
                f32_data[(m*nr + r)*K + col] += v;
            }
        }
    }
}

static const float * find_imatrix_data(const std::string & name, size_t expected_size,
        const std::unordered_map<std::string, std::vector<float>> * imatrix_data) {
    const float * imatrix = nullptr;
    if (imatrix_data) {
        auto it = imatrix_data->find(name);
        if (it == imatrix_data->end()) {
            if (auto pos1 = name.find("ffn_up_exps.weight"), pos2 = name.find("ffn_gate_exps.weight"); pos1 != std::string::npos || pos2 != std::string::npos) {
                // Merged ffn_up/gate_exps hack
                auto pos = pos1 != std::string::npos ? pos1 : pos2;
                auto merged_name = name.substr(0, pos) + "ffn_gate_up_exps.weight";
                it = imatrix_data->find(merged_name);
                if (it == imatrix_data->end()) {
                    auto up_name = name.substr(0, pos) + "ffn_up_exps.weight";
                    it = imatrix_data->find(up_name);
                }
            } else if (auto pos = name.find("ffn_gate_up_exps.weight"); pos != std::string::npos) {
                auto not_merged_name = name.substr(0, pos) + "ffn_up_exps.weight";
                it = imatrix_data->find(not_merged_name);
            } else if (auto pos2 = name.find("ffn_gate.weight"); pos2 != std::string::npos) {
                auto up_name = name.substr(0, pos2) + "ffn_up.weight";
                it = imatrix_data->find(up_name);
            } else if (auto pos3 = name.find("_down_inject.weight"); pos3 != std::string::npos) {
                it = imatrix_data->find(name.substr(0, pos3) + "_down.weight");
            } else if (auto pos4 = name.find("attn_qkv_gate.weight"); pos4 != std::string::npos) {
                it = imatrix_data->find(name.substr(0, pos4) + "attn_qkv.weight");
            } else if (auto pos5 = name.find("ssm_beta_alpha.weight"); pos5 != std::string::npos) {
                it = imatrix_data->find(name.substr(0, pos5) + "ssm_beta.weight");
            } else {
                // MLA hack: most imatrix files floating around the Internet have been computed with standard attention.
                //           This means that the imatrix file does not contain data for the *.attn_k_b.weight and *.attn_v_b.weight
                //           required by MLA. But the *.attn_v_b.weight tensors "see" the exact same activations as the
                //           *.attn_kv_b.weight tensors used in standard attention. Hence, if we find imatrix data for
                //           *.attn_kv_b.weight we can use it for *.attn_v_b.weight and vice versa.
                static std::array<std::string, 2> alternatives{".attn_v_b.weight", ".attn_kv_b.weight"};
                for (int j = 0; j < int(alternatives.size()); ++j) {
                    if (auto pos = name.find(alternatives[j]); pos != std::string::npos) {
                        int j1 = (j + 1) % alternatives.size();
                        auto alternative_name = name.substr(0, pos) + alternatives[j1];
                        it = imatrix_data->find(alternative_name);
                        break;
                    }
                }
            }
        }
        if (it == imatrix_data->end()) {
            LLAMA_LOG_INFO("Did not find input imatrix data for %s\n", name.c_str());
        } else {
            if (it->second.size() == expected_size) {
                imatrix = it->second.data();
            } else {
                LLAMA_LOG_INFO("imatrix size %d is different from expected size %d for tensor %s -> ignoring\n",
                        int(it->second.size()), int(expected_size), name.c_str());
            }
        }
    }
    return imatrix;
}

static void llama_model_quantize_internal(const std::string & fname_inp, const std::string & fname_out, const llama_model_quantize_params * params) {
    ggml_type default_type;
    llama_ftype ftype = params->ftype;

    std::unordered_map<std::string, std::vector<float>> new_imatrix;
    auto the_imatrix = params->imatrix;
    if (params->estimate_imatrix) {
        estimate_imatrix_internal(fname_inp, params, new_imatrix);
        the_imatrix = &new_imatrix;
    }

    switch (ftype) {
        case LLAMA_FTYPE_MOSTLY_Q4_0: default_type = GGML_TYPE_Q4_0; break;
        case LLAMA_FTYPE_MOSTLY_Q4_1: default_type = GGML_TYPE_Q4_1; break;
        case LLAMA_FTYPE_MOSTLY_Q5_0: default_type = GGML_TYPE_Q5_0; break;
        case LLAMA_FTYPE_MOSTLY_Q5_1: default_type = GGML_TYPE_Q5_1; break;
        case LLAMA_FTYPE_MOSTLY_Q6_0: default_type = GGML_TYPE_Q6_0; break;
        case LLAMA_FTYPE_MOSTLY_Q8_0: default_type = GGML_TYPE_Q8_0; break;
        case LLAMA_FTYPE_MOSTLY_Q8_KV:default_type = GGML_TYPE_Q8_KV;break;
        case LLAMA_FTYPE_MOSTLY_F16:  default_type = GGML_TYPE_F16;  break;
        case LLAMA_FTYPE_MOSTLY_BF16: default_type = GGML_TYPE_BF16; break;
        case LLAMA_FTYPE_MOSTLY_BF16_R16: default_type = GGML_TYPE_BF16_R16; break;
        case LLAMA_FTYPE_ALL_F32:     default_type = GGML_TYPE_F32;  break;

        // K-quants
        case LLAMA_FTYPE_MOSTLY_Q2_K_S:
        case LLAMA_FTYPE_MOSTLY_Q2_K:    default_type = GGML_TYPE_Q2_K;    break;
        case LLAMA_FTYPE_MOSTLY_Q2_K_R4: default_type = GGML_TYPE_Q2_K_R4; break;
        case LLAMA_FTYPE_MOSTLY_IQ3_XS:  default_type = GGML_TYPE_IQ3_S;   break;
        case LLAMA_FTYPE_MOSTLY_Q3_K_S:
        case LLAMA_FTYPE_MOSTLY_Q3_K_M:
        case LLAMA_FTYPE_MOSTLY_Q3_K_L:  default_type = GGML_TYPE_Q3_K;    break;
        case LLAMA_FTYPE_MOSTLY_Q3_K_R4: default_type = GGML_TYPE_Q3_K_R4; break;
        case LLAMA_FTYPE_MOSTLY_Q4_K_S:
        case LLAMA_FTYPE_MOSTLY_Q4_K_M:  default_type = GGML_TYPE_Q4_K;    break;
        case LLAMA_FTYPE_MOSTLY_Q4_K_R4: default_type = GGML_TYPE_Q4_K_R4; break;
        case LLAMA_FTYPE_MOSTLY_Q5_K_S:
        case LLAMA_FTYPE_MOSTLY_Q5_K_M:  default_type = GGML_TYPE_Q5_K;    break;
        case LLAMA_FTYPE_MOSTLY_Q5_K_R4: default_type = GGML_TYPE_Q5_K_R4; break;
        case LLAMA_FTYPE_MOSTLY_Q6_K:    default_type = GGML_TYPE_Q6_K;    break;
        case LLAMA_FTYPE_MOSTLY_Q6_K_R4: default_type = GGML_TYPE_Q6_K_R4; break;
        case LLAMA_FTYPE_MOSTLY_Q8_K_R8: default_type = GGML_TYPE_Q8_K_R8; break;
        case LLAMA_FTYPE_MOSTLY_Q8_K_R16:default_type = GGML_TYPE_Q8_K_R16;break;
        case LLAMA_FTYPE_MOSTLY_Q8_KV_R8: default_type = GGML_TYPE_Q8_KV_R8; break;
        case LLAMA_FTYPE_MOSTLY_IQ2_XXS: default_type = GGML_TYPE_IQ2_XXS; break;
        case LLAMA_FTYPE_MOSTLY_IQ2_XXS_R4:default_type = GGML_TYPE_IQ2_XXS_R4; break;
        case LLAMA_FTYPE_MOSTLY_IQ2_XS:  default_type = GGML_TYPE_IQ2_XS;  break;
        case LLAMA_FTYPE_MOSTLY_IQ2_XS_R4:default_type = GGML_TYPE_IQ2_XS_R4;  break;
        case LLAMA_FTYPE_MOSTLY_IQ2_KS:  default_type = GGML_TYPE_IQ2_KS;  break;
        case LLAMA_FTYPE_MOSTLY_IQ1_KT:  default_type = GGML_TYPE_IQ1_KT;  break;
        case LLAMA_FTYPE_MOSTLY_PQ2_0:   default_type = GGML_TYPE_PQ2_0;   break;
        case LLAMA_FTYPE_MOSTLY_PTQ1_0:  default_type = GGML_TYPE_PTQ1_0;  break;
        case LLAMA_FTYPE_MOSTLY_PQ2_0_R8: default_type = GGML_TYPE_PQ2_0_R8;   break;
        case LLAMA_FTYPE_MOSTLY_PTQ1_0_R8:default_type = GGML_TYPE_PTQ1_0_R8;  break;
        case LLAMA_FTYPE_MOSTLY_IQ2_KT:  default_type = GGML_TYPE_IQ2_KT;  break;
        case LLAMA_FTYPE_MOSTLY_IQ2_S:   default_type = params->pure ? GGML_TYPE_IQ2_S  : GGML_TYPE_IQ2_XS;  break;
        case LLAMA_FTYPE_MOSTLY_IQ2_M:   default_type = GGML_TYPE_IQ2_S;   break;
        case LLAMA_FTYPE_MOSTLY_IQ2_M_R4:default_type = GGML_TYPE_IQ2_S_R4;break;
        case LLAMA_FTYPE_MOSTLY_IQ3_XXS: default_type = GGML_TYPE_IQ3_XXS; break;
        case LLAMA_FTYPE_MOSTLY_IQ3_KT:  default_type = GGML_TYPE_IQ3_KT;  break;
        case LLAMA_FTYPE_MOSTLY_IQ4_KT:  default_type = GGML_TYPE_IQ4_KT;  break;
        case LLAMA_FTYPE_MOSTLY_IQ3_XXS_R4: default_type = GGML_TYPE_IQ3_XXS_R4; break;
        case LLAMA_FTYPE_MOSTLY_IQ1_S:   default_type = GGML_TYPE_IQ1_S;   break;
        case LLAMA_FTYPE_MOSTLY_IQ1_S_R4:default_type = GGML_TYPE_IQ1_S_R4;break;
        case LLAMA_FTYPE_MOSTLY_IQ1_M_R4:default_type = GGML_TYPE_IQ1_M_R4;break;
        case LLAMA_FTYPE_MOSTLY_IQ1_M:   default_type = GGML_TYPE_IQ1_M;   break;
        case LLAMA_FTYPE_MOSTLY_IQ1_BN:  default_type = GGML_TYPE_IQ1_BN;  break;
        case LLAMA_FTYPE_MOSTLY_IQ2_BN:  default_type = GGML_TYPE_IQ2_BN;  break;
        case LLAMA_FTYPE_MOSTLY_IQ2_BN_R4:default_type = GGML_TYPE_IQ2_BN_R4;break;
        case LLAMA_FTYPE_MOSTLY_IQ4_NL:  default_type = GGML_TYPE_IQ4_NL;  break;
        case LLAMA_FTYPE_MOSTLY_IQ4_NL_R4:default_type = GGML_TYPE_IQ4_NL_R4;break;
        case LLAMA_FTYPE_MOSTLY_IQ4_XS_R8:default_type = GGML_TYPE_IQ4_XS_R8;break;
        case LLAMA_FTYPE_MOSTLY_Q4_0_R8: default_type = GGML_TYPE_Q4_0_R8; break;
        case LLAMA_FTYPE_MOSTLY_Q2_0_R8: default_type = GGML_TYPE_Q2_0_R8; break;
        case LLAMA_FTYPE_MOSTLY_Q5_0_R4: default_type = GGML_TYPE_Q5_0_R4; break;
        case LLAMA_FTYPE_MOSTLY_Q6_0_R4: default_type = GGML_TYPE_Q6_0_R4; break;
        case LLAMA_FTYPE_MOSTLY_Q8_0_R8: default_type = GGML_TYPE_Q8_0_R8; break;
        case LLAMA_FTYPE_MOSTLY_MXFP4:   default_type = GGML_TYPE_MXFP4;   break;
        case LLAMA_FTYPE_MOSTLY_MXFP4_R8:default_type = GGML_TYPE_MXFP4_R8;break;
        case LLAMA_FTYPE_MOSTLY_NVFP4_KS:default_type = GGML_TYPE_NVFP4_KS;break;
        case LLAMA_FTYPE_MOSTLY_Q1_0_G128: default_type = GGML_TYPE_Q1_0_G128; break;
        case LLAMA_FTYPE_MOSTLY_Q1_0_G128_R8: default_type = GGML_TYPE_Q1_0_G128_R8; break;
        case LLAMA_FTYPE_MOSTLY_IQ4_XS:  default_type = GGML_TYPE_IQ4_XS;  break;
        case LLAMA_FTYPE_MOSTLY_IQ4_KS:  default_type = GGML_TYPE_IQ4_KS;  break;
        case LLAMA_FTYPE_MOSTLY_IQ4_KS_R4:default_type = GGML_TYPE_IQ4_KS_R4;break;
        case LLAMA_FTYPE_MOSTLY_IQ5_KS_R4:default_type = GGML_TYPE_IQ5_KS_R4;break;
        case LLAMA_FTYPE_MOSTLY_IQ3_KS_R16:default_type = GGML_TYPE_IQ3_KS_R16; break;
        case LLAMA_FTYPE_MOSTLY_IQ4_KS_R16:default_type = GGML_TYPE_IQ4_KS_R16;break;
        case LLAMA_FTYPE_MOSTLY_IQ5_KS_R16:default_type = GGML_TYPE_IQ5_KS_R16;break;
        case LLAMA_FTYPE_MOSTLY_IQ4_KSS: default_type = GGML_TYPE_IQ4_KSS; break;
        case LLAMA_FTYPE_MOSTLY_IQ4_NT:  default_type = GGML_TYPE_IQ4_NT;  break;
        case LLAMA_FTYPE_MOSTLY_IQ3_NT:  default_type = GGML_TYPE_IQ3_NT;  break;
        case LLAMA_FTYPE_MOSTLY_IQ5_KS:  default_type = GGML_TYPE_IQ5_KS;  break;
        case LLAMA_FTYPE_MOSTLY_IQ2_K:   default_type = GGML_TYPE_IQ2_K;   break;
        case LLAMA_FTYPE_MOSTLY_IQ2_K_R4:default_type = GGML_TYPE_IQ2_K_R4;break;
        case LLAMA_FTYPE_MOSTLY_IQ3_KS:  default_type = GGML_TYPE_IQ3_KS;  break;
        case LLAMA_FTYPE_MOSTLY_IQ2_KL:  default_type = GGML_TYPE_IQ2_KL;  break;
        case LLAMA_FTYPE_MOSTLY_IQ3_K:   default_type = GGML_TYPE_IQ3_K;   break;
        case LLAMA_FTYPE_MOSTLY_IQ3_K_R4:default_type = GGML_TYPE_IQ3_K_R4;break;
        case LLAMA_FTYPE_MOSTLY_IQ3_KL:  default_type = GGML_TYPE_IQ3_K;   break;
        case LLAMA_FTYPE_MOSTLY_IQ4_K:   default_type = GGML_TYPE_IQ4_K;   break;
        case LLAMA_FTYPE_MOSTLY_IQ4_K_R4:default_type = GGML_TYPE_IQ4_K_R4;break;
        case LLAMA_FTYPE_MOSTLY_IQ5_K:   default_type = GGML_TYPE_IQ5_K;   break;
        case LLAMA_FTYPE_MOSTLY_IQ5_K_R4:default_type = GGML_TYPE_IQ5_K_R4;break;
        case LLAMA_FTYPE_MOSTLY_IQ6_K:   default_type = GGML_TYPE_IQ6_K;   break;
        case LLAMA_FTYPE_MOSTLY_IQ3_S:   default_type = GGML_TYPE_IQ3_S;   break;
        case LLAMA_FTYPE_MOSTLY_IQ3_S_R4:default_type = GGML_TYPE_IQ3_S_R4;break;
        case LLAMA_FTYPE_MOSTLY_IQ3_M:   default_type = GGML_TYPE_IQ3_S;   break;

        default: throw std::runtime_error(format("invalid output file type %d\n", ftype));
    }

    if (params->custom_quants && !ggml_is_quantized(default_type)) {
        LLAMA_LOG_WARN("%s: ignoring --custom-q rules because default type %s is not quantized\n",
                __func__, ggml_type_name(default_type));
    }

#ifndef GGML_USE_CUDA
    if (params->cuda_quantize) {
        LLAMA_LOG_WARN("%s: ignoring --cuda-quantize because this build has no CUDA backend\n", __func__);
    }
#endif

    int nthread = params->nthread;

    if (nthread <= 0) {
        nthread = std::thread::hardware_concurrency();
    }

    // mmap consistently increases speed Linux, and also increases speed on Windows with
    // hot cache. It may cause a slowdown on macOS, possibly related to free memory.
#if defined(__linux__) || defined(_WIN32)
    constexpr bool use_mmap = true;
#else
    constexpr bool use_mmap = false;
#endif

    llama_model_kv_override * kv_overrides = nullptr;
    if (params->kv_overrides) {
        auto v = (std::vector<llama_model_kv_override>*)params->kv_overrides;
        kv_overrides = v->data();
    }
    llama_model_loader ml(fname_inp, 0, use_mmap, /*check_tensors*/ true, /* repack_tensors */ false,
            /* use_thp */ false, /* merge_qkv */ false, /* merge_up_gate_exps */ false,
            /* defer_experts */ false, kv_overrides, nullptr);
    ml.init_mappings(false); // no prefetching

    llama_model model;
    try {
        llm_load_arch(ml, model);
    } catch(const std::exception & e) {
        LLAMA_LOG_WARN("XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX %s\n", e.what());
    }
    try {
        llm_load_hparams(ml, model, true);
    } catch(const std::exception & e) {
        LLAMA_LOG_WARN("XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX %s\n", e.what());
    }

    struct quantize_state_internal qs(model, params);

    if (params->only_copy) {
        ftype = model.ftype == LLAMA_FTYPE_MOSTLY_F8_E4M3 ? LLAMA_FTYPE_MOSTLY_F8_E4M3_KS : model.ftype;
    }
    const std::unordered_map<std::string, std::vector<float>> * imatrix_data = nullptr;
    if (!params->only_repack && the_imatrix) {
        imatrix_data = static_cast<const std::unordered_map<std::string, std::vector<float>>*>(the_imatrix);
        if (imatrix_data) {
            LLAMA_LOG_INFO("================================ Have weights data with %d entries\n",int(imatrix_data->size()));
            qs.has_imatrix = true;
            // check imatrix for nans or infs
            for (const auto & kv : *imatrix_data) {
                for (float f : kv.second) {
                    if (!std::isfinite(f)) {
                        throw std::runtime_error(format("imatrix contains non-finite value %f\n", f));
                    }
                }
            }
        }
    }

    const size_t align = GGUF_DEFAULT_ALIGNMENT;

    ensure_output_directory(fname_out);

    struct gguf_context * ctx_out = gguf_init_empty();

    // Early exit if partial_requant is enabled and output file already exists
    if (params->partial_requant && !params->keep_split) {
        std::ifstream test_file(fname_out);
        if (test_file) {
            LLAMA_LOG_INFO("%s: output file %s exists, skipping\n", __func__, fname_out.c_str());
            gguf_free(ctx_out);
            return;
        }
    }

    // copy the KV pairs from the input file
    gguf_set_kv     (ctx_out, ml.meta);
    gguf_set_val_u32(ctx_out, "general.quantization_version", GGML_QNT_VERSION); // TODO: use LLM_KV

    // Remove split metadata
    gguf_remove_key(ctx_out, ml.llm_kv(LLM_KV_SPLIT_NO).c_str());
    gguf_remove_key(ctx_out, ml.llm_kv(LLM_KV_SPLIT_COUNT).c_str());
    gguf_remove_key(ctx_out, ml.llm_kv(LLM_KV_SPLIT_TENSORS_COUNT).c_str());

    if (params->kv_overrides) {
        const std::vector<llama_model_kv_override> & overrides = *(const std::vector<llama_model_kv_override> *)params->kv_overrides;
        for (auto & o : overrides) {
            if (o.key[0] == 0) break;
            if (o.tag == LLAMA_KV_OVERRIDE_TYPE_FLOAT) {
                gguf_set_val_f32(ctx_out, o.key, o.val_f64);
            } else if (o.tag == LLAMA_KV_OVERRIDE_TYPE_INT) {
                gguf_set_val_i32(ctx_out, o.key, o.val_i64);
            } else if (o.tag == LLAMA_KV_OVERRIDE_TYPE_BOOL) {
                gguf_set_val_bool(ctx_out, o.key, o.val_bool);
            } else if (o.tag == LLAMA_KV_OVERRIDE_TYPE_STR) {
                gguf_set_val_str(ctx_out, o.key, o.val_str);
            } else {
                LLAMA_LOG_WARN("%s: unknown KV override type for key %s\n", __func__, o.key);
            }
        }
    }

    bool is_repacked = ml.ftype >= LLAMA_FTYPE_MOSTLY_Q4_0_R8 && ml.ftype <= LLAMA_FTYPE_MOSTLY_Q8_K_R8;
    int n_to_repack = 0, n_to_modify = 0;
    const std::vector<std::string> * repack_pattern = nullptr;
    if (params->repack_pattern) repack_pattern = (const std::vector<std::string> *)params->repack_pattern;

    for (int i = 0; i < ml.n_tensors; ++i) {
        const struct ggml_tensor * meta = ml.get_tensor_meta(i);

        const std::string name = ggml_get_name(meta);

        if (params->only_repack) {
            auto repacked_type = (ggml_type)iqk_repacked_type(meta);
            if (splits_merged_pair(model, name, repacked_type)) repacked_type = meta->type;
            bool repack = false, modify = false;
            if (repacked_type != meta->type) {
                repack = true;
            } else if (!is_repacked) {
                if (iqk_should_modify_tensor(meta)) {
                    modify = true;
                }
            }
            if ((repack || modify) && repack_pattern) {
                bool found = false;
                for (auto& r : *repack_pattern) {
                    std::regex pattern(r);
                    if (std::regex_search(name, pattern)) {
                        found = true;
                        break;
                    }
                }
                if (!found) repack = modify = false;
            }
            if (repack) ++n_to_repack;
            else if (modify) ++n_to_modify;
        }

        // TODO: avoid hardcoded tensor names - use the TN_* constants
        if (name.find("attn_v.weight")   != std::string::npos ||
            name.find("attn_qkv.weight") != std::string::npos) {
            ++qs.n_attention_wv;
        } else if (name == LLM_TN(model.arch)(LLM_TENSOR_OUTPUT, "weight")) {
            qs.has_output = true;
        }
    }

    if (params->only_repack) {
        if (n_to_repack == 0 && n_to_modify == 0) {
            printf("=========================== %s: nothing to do for only_repack option\n", __func__);
            return;
        }
        // Keep the requested ftype when the source has no known mapping.
        auto repacked = repacked_ftype(model.ftype);
        ftype = repacked != model.ftype ? repacked
              : params->ftype != LLAMA_FTYPE_ALL_F32 ? params->ftype
              : model.ftype;
        printf("===================== Model ftype: %s: Repacked ftype: %s\n", llama_model_ftype_name(model.ftype).c_str(),
                llama_model_ftype_name(ftype).c_str());
    }

    gguf_set_val_u32(ctx_out, "general.file_type", ftype); // TODO: use LLM_KV

    qs.n_ffn_down = qs.n_ffn_gate = qs.n_ffn_up = (int)model.hparams.n_layer;

    // sanity checks
    //
    //  - qs.n_attention_wv == 0                         for Mamba           models
    //  - qs.n_attention_wv == model.hparams.n_layer     for Transformer     models
    //  - qs.n_attention_wv == 3 * model.hparams.n_layer for Encoder-Decoder models
    //  - model.arch == LLM_ARCH_DECI                    for Deci-Nemotron   models
    //
    //GGML_ASSERT((qs.n_attention_wv == 0 ||
    //             qs.n_attention_wv == (int)model.hparams.n_layer ||
    //             qs.n_attention_wv == 3 * (int)model.hparams.n_layer ||
    //             model.arch == LLM_ARCH_DECI ||
    //             model.arch == LLM_ARCH_GEMMA4 ||
    //             model.arch == LLM_ARCH_UNKNOWN) && "n_attention_wv is unexpected");

    size_t total_size_org = 0;
    size_t total_size_new = 0;

    std::vector<std::thread> workers;
    workers.reserve(nthread);

    int idx = 0;

    std::vector<no_init<uint8_t>> read_data;
    std::vector<no_init<uint8_t>> work;
    std::vector<no_init<float>> f32_conv_buf;
    std::vector<float> estimated_imatrix;

    uint16_t n_split = 1;
    // Assume split index is continuous
    if (params->keep_split) {
        for (int i = 0; i < ml.n_tensors; ++i) {
            n_split = std::max(uint16_t(ml.get_weight(i)->idx+1), n_split);
        }
    }
    std::vector<gguf_context*> ctx_outs(n_split, NULL);
    ctx_outs[0] = ctx_out;

    ggml_tensor extra;
    ggml_tensor * output_meta = ml.get_tensor_meta("output.weight");
    if (!output_meta) {
        output_meta = ml.get_tensor_meta("token_embd.weight");
    }
    if (params->extra_output_type == GGML_TYPE_F8_E4M3 || params->extra_output_type == GGML_TYPE_F8_E4M3_KS || params->extra_output_type == GGML_TYPE_F8_E4M3_B128) {
        throw std::runtime_error("F8 types are not quantization targets; use COPY to repack type 43");
    }
    ggml_tensor * output_tensor = nullptr;
    if (params->extra_output_type != GGML_TYPE_COUNT) {
        auto meta = ml.get_tensor_meta("output.weight");
        if (!meta) {
            meta = ml.get_tensor_meta("token_embd.weight");
        }
        if (!meta) {
            LLAMA_LOG_WARN("Extra output tensor requested, but 'output.weight' or 'token_embd.weight' not found\n");
        } else {
            LLAMA_LOG_INFO("XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX Will duplicate %s as %s\n", meta->name,
                    ggml_type_name(params->extra_output_type));
            auto weights = ml.get_weight(meta->name);
            output_tensor = weights->tensor;
            extra = *output_tensor;
            auto new_type = params->extra_output_type;
            extra.type = new_type;
            auto tt = ggml_internal_get_type_traits(extra.type);
            extra.nb[0] = tt.type_size;
            extra.nb[1] = ggml_row_size(extra.type, extra.ne[0]);
            extra.nb[2] = extra.nb[3] = extra.nb[1]*extra.ne[1];
            extra.data  = nullptr;
            strcpy(extra.name, "output_extra.weight");
            auto orig_size = ggml_nbytes(output_tensor);
            auto new_size  = ggml_nbytes(&extra);
            if (new_size >= orig_size) {
                LLAMA_LOG_INFO("No, duplicating it makes no sense as the new size (%zu) is greater than the original size (%zu)\n",
                        new_size, orig_size);
                output_tensor = nullptr;
            }
        }
    }

    auto get_new_type = [&](quantize_state_internal & qs, ggml_tensor * tensor) {
        const std::string name = ggml_get_name(tensor);

        bool quantize = tensor->type != GGML_TYPE_I32 &&
                        tensor->type != GGML_TYPE_I64 &&
                        tensor->type != GGML_TYPE_I16 &&
                        tensor->type != GGML_TYPE_BF16_R16 &&
                        tensor->type != GGML_TYPE_I8; // i.e., do not quantize tensors holding int values

        // This used to be a regex, but <regex> has an extreme cost to compile times.
        quantize &= name.rfind("weight") == name.size() - 6; // ends with 'weight'?

        // quantize only 2D and 3D tensors (experts)
        quantize &= (ggml_n_dims(tensor) >= 2);

        // do not quantize norm tensors
        quantize &= name.find("_norm.weight") == std::string::npos;

        quantize &= params->quantize_output_tensor || name != "output.weight";
        quantize &= !params->only_copy;

        // do not quantize expert gating tensors
        // NOTE: can't use LLM_TN here because the layer number is not known
        if (name.find("ffn_gate_inp.weight") != std::string::npos) {
            if (params->ffn_gate_inp_type == GGML_TYPE_COUNT || params->ffn_gate_inp_type == tensor->type) {
                quantize = false;
            }
        }
        //quantize &= name.find("ffn_gate_inp.weight") == std::string::npos;

        // do not quantize positional embeddings and token types (BERT)
        quantize &= name != LLM_TN(model.arch)(LLM_TENSOR_POS_EMBD,    "weight");
        quantize &= name != LLM_TN(model.arch)(LLM_TENSOR_TOKEN_TYPES, "weight");

        // do not quantize Mamba's small yet 2D weights
        // NOTE: can't use LLM_TN here because the layer number is not known
        quantize &= name.find("ssm_conv1d")        == std::string::npos;
        quantize &= name.find("shortconv.conv")     == std::string::npos;
        quantize &= name.find("ple_conv1d")        == std::string::npos;
        quantize &= name.find("ssm_x.weight")      == std::string::npos;
        quantize &= name.find("ssm_dt.weight")     == std::string::npos;

        // do not quantize relative position bias (T5)
        quantize &= name.find("attn_rel_b.weight") == std::string::npos;

        // do not quantize the mHC projection weights
        if (model.arch == LLM_ARCH_XING4_0 || model.arch == LLM_ARCH_SENSENOVA_LOOP) {
            quantize &= name.find("hc_attn_fn.weight") == std::string::npos;
            quantize &= name.find("hc_ffn_fn.weight")  == std::string::npos;
        }
        if (model.arch == LLM_ARCH_NEMOCHONK) {
            quantize &= name.find("hc_") == std::string::npos;
        }

        if (model.arch == LLM_ARCH_INKLING2_LOOP) {
            quantize &= name.find("_conv.weight")  == std::string::npos;
            quantize &= name.find("_clip.weight")  == std::string::npos;
            quantize &= name.find("attn_rel_bias") == std::string::npos;
            quantize &= name.find("_res_query.weight") == std::string::npos;
            // loop_* is covered by the generic guard below
        }
        // Keep cross-pass adapters in FP32.
        if (model.hparams.n_layer_phys > 0 && model.hparams.n_layer_all > model.hparams.n_layer_phys) {
            quantize &= name.find(".loop_") == std::string::npos && name.rfind("loop_", 0) != 0;
        }
        quantize &= name.rfind("decision.", 0) != 0;

        // Dory: raw learned per-channel nGPT scales and residual rates must stay unquantized
        if (model.arch == LLM_ARCH_DORY) {
            quantize &= name.find("output_scale.weight")    == std::string::npos;
            quantize &= name.find("attn_qk_scale.weight")   == std::string::npos;
            quantize &= name.find("attn_gate_scale.weight") == std::string::npos;
            quantize &= name.find("ffn_gate_scale.weight")  == std::string::npos;
            quantize &= name.find("ffn_up_scale.weight")    == std::string::npos;
            quantize &= name.find("residual_alpha.weight")  == std::string::npos;
        }

        // quantize the extra output tensor
        quantize = tensor == output_tensor || quantize;

        enum ggml_type new_type = tensor->type;
        if (quantize) {

            new_type = default_type;

            // get more optimal quantization type based on the tensor shape, layer, etc.
            if (params->pure) {
                auto working_type = change_type_if_necessary(new_type, tensor->ne[0], tensor->ne[1], false);
                if (working_type != new_type) {
                    ++qs.n_fallback;
                    new_type = working_type;
                }
            }
            else if (ggml_is_quantized(default_type)) {
                new_type = llama_tensor_get_type(qs, new_type, tensor, ftype);
            }
            if (params->token_embedding_type < GGML_TYPE_COUNT && strcmp(tensor->name, "token_embd.weight") == 0) {
                new_type = params->token_embedding_type;
            }
            if (params->per_layer_token_embedding_type < GGML_TYPE_COUNT && strcmp(tensor->name, "per_layer_token_embd.weight") == 0) {
                new_type = params->per_layer_token_embedding_type;
            }
            if (params->output_tensor_type < GGML_TYPE_COUNT && strcmp(tensor->name, "output.weight") == 0) {
                new_type = params->output_tensor_type;
            }
            else if (params->only_copy && tensor == output_tensor) {
                new_type = tensor->type;
            }
            if (params->ffn_gate_inp_type < GGML_TYPE_COUNT && name.find("ffn_gate_inp.weight") != std::string::npos) {
                new_type = params->ffn_gate_inp_type;
            }
            if (params->attn_q_type < GGML_TYPE_COUNT && strcmp(tensor->name, "attn_q.weight") == 0) {
                new_type = params->attn_q_type;
            }
            if (params->attn_k_type < GGML_TYPE_COUNT && strcmp(tensor->name, "attn_k.weight") == 0) {
                new_type = params->attn_k_type;
            }
            if (params->attn_v_type < GGML_TYPE_COUNT && strcmp(tensor->name, "attn_v.weight") == 0) {
                new_type = params->attn_v_type;
            }
            if (params->attn_qkv_type < GGML_TYPE_COUNT && strcmp(tensor->name, "attn_qkv.weight") == 0) {
                new_type = params->attn_qkv_type;
            }
            if (params->attn_output_type < GGML_TYPE_COUNT && strcmp(tensor->name, "attn_output.weight") == 0) {
                new_type = params->attn_output_type;
            }
            if (params->ffn_gate_type < GGML_TYPE_COUNT && strcmp(tensor->name, "ffn_gate") == 0) {
                new_type = params->ffn_gate_type;
            }
            if (params->ffn_down_type < GGML_TYPE_COUNT && strcmp(tensor->name, "ffn_down") == 0) {
                new_type = params->ffn_down_type;
            }
            if (params->ffn_up_type < GGML_TYPE_COUNT && strcmp(tensor->name, "ffn_up") == 0) {
                new_type = params->ffn_up_type;
            }

            if (is_repack_forbidden(tensor->name)) {
                // token embeddings and engram tensors cannot be quantized with row-interleaved quants
                auto working_type = interleaved_properties(new_type).first;
                if (working_type != new_type) {
                    printf("\n============ %s tensors cannot be quantized with row-interleaved quants\n", tensor->name);
                    auto next_new_type = change_type_if_necessary(working_type, tensor->ne[0], tensor->ne[1], true);
                    printf("---> Changed %s to %s\n", ggml_type_name(new_type), ggml_type_name(next_new_type));
                    if (next_new_type != working_type) ++qs.n_fallback;
                    new_type = next_new_type;
                }
            }

            // If we've decided to quantize to the same type the tensor is already
            // in then there's nothing to do.
            if (tensor != output_tensor) {
                quantize &= tensor->type != new_type;
            }
        }

        return std::make_pair(quantize, new_type);
    };

    // decide every tensor before the header is written; an NVFP4_KS or FP8 weight written unchanged keeps its input scale
    struct tensor_plan {
        bool quantize = false;
        ggml_type new_type = GGML_TYPE_COUNT;
        const llama_model_loader::llama_tensor_weight * input_scale = nullptr;
        ggml_tensor * nt_cols = nullptr;
        ggml_tensor * nt_vals = nullptr;
        int old_cols = -1;
        int old_vals = -1;
        bool drop = false;
    };
    std::vector<tensor_plan> plan(ml.n_tensors);
    ggml_context * ctx_nt = nullptr;
    std::unordered_map<std::string, int> tensor_index;
    for (int i = 0; i < ml.n_tensors; ++i) tensor_index[ggml_get_name(ml.get_weight(i)->tensor)] = i;
    for (int i = 0; !params->only_repack && i < ml.n_tensors; ++i) {
        ggml_tensor * tensor = ml.get_weight(i)->tensor;
        std::tie(plan[i].quantize, plan[i].new_type) = get_new_type(qs, tensor);
        const bool keeps = tensor->type == GGML_TYPE_NVFP4_KS || tensor->type == GGML_TYPE_F8_E4M3_KS || tensor->type == GGML_TYPE_F8_E4M3_B128;
        if (plan[i].quantize && (plan[i].new_type == GGML_TYPE_IQ4_NT || plan[i].new_type == GGML_TYPE_IQ3_NT) && tensor->ne[0] % 128 == 0 && tensor->ne[3] == 1 &&
            find_imatrix_data(ggml_get_name(tensor), tensor->ne[0]*tensor->ne[2], imatrix_data)) {
            if (!ctx_nt) {
                ggml_init_params ip = { 2*ml.n_tensors*ggml_tensor_overhead(), nullptr, true };
                ctx_nt = ggml_init(ip);
            }
            int32_t probe[16];
            const int k = iqk_nt_exact_columns(find_imatrix_data(ggml_get_name(tensor), tensor->ne[0]*tensor->ne[2], imatrix_data),
                    tensor->ne[0], probe);
            plan[i].nt_cols = ggml_new_tensor_2d(ctx_nt, GGML_TYPE_I32, k, tensor->ne[2]);
            plan[i].nt_vals = ggml_new_tensor_3d(ctx_nt, GGML_TYPE_BF16, tensor->ne[1], k, tensor->ne[2]);
            ggml_set_name(plan[i].nt_cols, nt_companion_name(ggml_get_name(tensor), ".nt_cols").c_str());
            ggml_set_name(plan[i].nt_vals, nt_companion_name(ggml_get_name(tensor), ".nt_vals").c_str());
        }
        if (plan[i].quantize && (tensor->type == GGML_TYPE_IQ4_NT || tensor->type == GGML_TYPE_IQ3_NT)) {
            auto ic = tensor_index.find(nt_companion_name(ggml_get_name(tensor), ".nt_cols"));
            auto iv = tensor_index.find(nt_companion_name(ggml_get_name(tensor), ".nt_vals"));
            if (ic != tensor_index.end() && iv != tensor_index.end()) {
                const ggml_tensor * cm = ml.get_weight(ic->second)->tensor;
                const ggml_tensor * vm = ml.get_weight(iv->second)->tensor;
                if (cm->type != GGML_TYPE_I32 || (vm->type != GGML_TYPE_BF16 && vm->type != GGML_TYPE_F32) || vm->ne[0] != tensor->ne[1] ||
                    vm->ne[1] != cm->ne[0] || vm->ne[2] != cm->ne[1] || cm->ne[1] != tensor->ne[2]) {
                    throw std::runtime_error(format("NT companion tensors of %s have unexpected shapes", ggml_get_name(tensor)));
                }
                plan[i].old_cols = ic->second;
                plan[i].old_vals = iv->second;
                plan[ic->second].drop = plan[iv->second].drop = true;
            }
        }
        if (plan[i].quantize || !keeps || params->partial_requant) continue;
        const std::string name = ggml_get_name(tensor);
        const std::string is_name = name.substr(0, name.rfind('.')) + ".input_scale";
        for (const auto & w : ml.scale_weights) if (is_name == ggml_get_name(w.tensor)) plan[i].input_scale = &w;
    }

    // populate the original tensors so we get an initial meta data
    for (int i = 0; i < ml.n_tensors; ++i) {
        auto weight = ml.get_weight(i);
        uint16_t i_split = params->keep_split ? weight->idx : 0;
        struct ggml_tensor * tensor = weight->tensor;
        if (ctx_outs[i_split] == NULL) {
            ctx_outs[i_split] = gguf_init_empty();
        }
        if (plan[i].drop) continue;
        gguf_add_tensor(ctx_outs[i_split], tensor);
        if (plan[i].input_scale) {
            gguf_add_tensor(ctx_outs[i_split], plan[i].input_scale->tensor);
        }
        if (plan[i].nt_cols) {
            gguf_add_tensor(ctx_outs[i_split], plan[i].nt_cols);
            gguf_add_tensor(ctx_outs[i_split], plan[i].nt_vals);
        }
        if (tensor == output_tensor) {
            gguf_add_tensor(ctx_outs[i_split], &extra);
        }
    }

    // Set split info if needed
    if (n_split > 1) {
        int n_tensors_out = 0;
        for (auto * ctx : ctx_outs) n_tensors_out += gguf_get_n_tensors(ctx);
        for (size_t i = 0; i < ctx_outs.size(); ++i) {
            gguf_set_val_u16(ctx_outs[i], ml.llm_kv(LLM_KV_SPLIT_NO).c_str(), i);
            gguf_set_val_u16(ctx_outs[i], ml.llm_kv(LLM_KV_SPLIT_COUNT).c_str(), n_split);
            gguf_set_val_i32(ctx_outs[i], ml.llm_kv(LLM_KV_SPLIT_TENSORS_COUNT).c_str(), n_tensors_out);
        }
        // splits written by a run that kept input scales cannot be completed by --partial-requant, which keeps none
        for (int i = 0; params->partial_requant && i < n_split; ++i) {
            char split_path[PATH_MAX] = {0};
            llama_split_path(split_path, sizeof(split_path), fname_out.c_str(), i, n_split);
            if (!std::ifstream(split_path)) continue;
            gguf_context * ctx = gguf_init_from_file(split_path, { /*.no_alloc = */ true, /*.ctx = */ nullptr });
            const int kid = ctx ? gguf_find_key(ctx, ml.llm_kv(LLM_KV_SPLIT_TENSORS_COUNT).c_str()) : -1;
            const int n_existing = kid >= 0 ? gguf_get_val_i32(ctx, kid) : -1;
            if (ctx) gguf_free(ctx);
            if (n_existing != n_tensors_out) {
                throw std::runtime_error(format("%s has %d tensors in its split set, but this run writes %d; "
                        "remove the existing splits or run without --partial-requant", split_path, n_existing, n_tensors_out));
            }
        }
    }

    int cur_split = -1;
    std::ofstream fout;
    std::vector<bool> split_skipped(n_split, false);
    auto close_ofstream = [&]() {
        // Write metadata and close file handler
        if (fout.is_open()) {
            fout.seekp(0);
            std::vector<uint8_t> data(gguf_get_meta_size(ctx_outs[cur_split]));
            gguf_get_meta_data(ctx_outs[cur_split], data.data());
            fout.write((const char *) data.data(), data.size());
            fout.close();
        }
    };
    auto new_ofstream = [&](int index) {
        if (params->dry_run) {
            return;
        }
        cur_split = index;
        GGML_ASSERT(ctx_outs[cur_split] && "Find uninitialized gguf_context");
        std::string fname = fname_out;
        if (params->keep_split) {
            char split_path[PATH_MAX] = {0};
            llama_split_path(split_path, sizeof(split_path), fname_out.c_str(), cur_split, n_split);
            fname = std::string(split_path);
        }

        if (params->partial_requant) {
            std::ifstream test_file(fname);
            if (test_file) {
                LLAMA_LOG_INFO("%s: split file %s exists, skipping\n", __func__, fname.c_str());
                split_skipped[cur_split] = true;
                fout = std::ofstream();
                return;
            }
        }

        ensure_output_directory(fname);
        fout = std::ofstream(fname, std::ios::binary);
        fout.exceptions(std::ofstream::failbit); // fail fast on write errors
        const size_t meta_size = gguf_get_meta_size(ctx_outs[cur_split]);
        // placeholder for the meta data
        ::zeros(fout, meta_size);
    };

    std::vector<int32_t> nt_cols_buf;
    std::vector<ggml_bf16_t> nt_vals_buf;
    new_ofstream(0);
    for (int i = 0; i < ml.n_tensors; ++i) {
        if (plan[i].drop) continue;
        auto weight = ml.get_weight(i);
        struct ggml_tensor * tensor = weight->tensor;
        if (weight->idx != cur_split && params->keep_split) {
            close_ofstream();
            new_ofstream(weight->idx);
        }

        if (params->partial_requant && split_skipped[cur_split]) {
            const std::string name = ggml_get_name(tensor);
            gguf_set_tensor_type(ctx_outs[cur_split], name.c_str(), tensor->type);
            gguf_set_tensor_data(ctx_outs[cur_split], name.c_str(), tensor->data, ggml_nbytes(tensor));
            continue;
        }

        std::string name = ggml_get_name(tensor);

        if (!ml.use_mmap) {
            if (read_data.size() < ggml_nbytes(tensor)) {
                read_data.resize(ggml_nbytes(tensor));
            }
            tensor->data = read_data.data();
        }
        ml.load_data_for(tensor);

        LLAMA_LOG_INFO("[%4d/%4d] %36s - [%s], type = %6s, ",
               ++idx, ml.n_tensors,
               ggml_get_name(tensor),
               llama_format_tensor_shape(tensor).c_str(),
               ggml_type_name(tensor->type));

        enum ggml_type new_type;
        void * new_data = nullptr;
        size_t new_size = 0;
        bool written = false;
        bool nt_done = false;

        if (params->only_repack) {
            ggml_type repacked_type = (ggml_type)iqk_repacked_type(tensor);
            if (splits_merged_pair(model, name, repacked_type)) repacked_type = tensor->type;
            bool modify = !is_repacked && iqk_should_modify_tensor(tensor);
            if ((modify || repacked_type != tensor->type) && repack_pattern) {
                bool found = false;
                for (auto& r : *repack_pattern) {
                    std::regex pattern(r);
                    if (std::regex_search(tensor->name, pattern)) {
                        found = true; break;
                    }
                }
                if (!found) {
                    modify = false;
                    repacked_type = tensor->type;
                }
            }
            if (modify || repacked_type != tensor->type) {
                new_type = repacked_type;
                new_size = ggml_nbytes(tensor);
                if (!params->dry_run) {
                    if ((int)work.size() < new_size) work.resize(new_size);
                    new_data = work.data();

                    auto aux_tensor = *tensor;
                    aux_tensor.data = work.data();
                    std::memcpy(aux_tensor.data, tensor->data, new_size);

                    if (repacked_type != tensor->type) {
                        iqk_repack_tensor(&aux_tensor);
                        GGML_ASSERT(aux_tensor.type == repacked_type);
                    } else {
                        bool did_modify = iqk_modify_tensor(&aux_tensor);
                        GGML_ASSERT(did_modify);
                    }
                }
            }
            else {
                new_type = tensor->type;
                new_size = ggml_nbytes(tensor);
                new_data = tensor->data;
            }
            LLAMA_LOG_INFO("size = %8.3f MB, type = %s\n", new_size/1024.0/1024.0, ggml_type_name(new_type));
            goto QuantizationDone;
        }

        bool quantize;
        quantize = plan[i].quantize;
        new_type = plan[i].new_type;

        if (!quantize) {
            new_type = tensor->type;
            new_data = tensor->data;
            new_size = ggml_nbytes(tensor);
            LLAMA_LOG_INFO("size = %8.3f MB\n", ggml_nbytes(tensor)/1024.0/1024.0);
        } else {
            const int64_t nelements = ggml_nelements(tensor);

            auto imatrix = find_imatrix_data(name, tensor->ne[0]*tensor->ne[2], imatrix_data);
            if (!params->ignore_imatrix_rules && !imatrix) {
                bool is_very_low_bpw_quant = new_type == GGML_TYPE_IQ2_XXS    ||
                                             new_type == GGML_TYPE_IQ2_XXS_R4 ||
                                             new_type == GGML_TYPE_IQ2_XS     ||
                                             new_type == GGML_TYPE_IQ2_XS_R4  ||
                                             new_type == GGML_TYPE_IQ2_S      ||
                                             new_type == GGML_TYPE_IQ2_S_R4   ||
                                             new_type == GGML_TYPE_IQ1_S      ||
                                             new_type == GGML_TYPE_IQ1_S_R4   ||
                                             new_type == GGML_TYPE_IQ1_M      ||
                                             new_type == GGML_TYPE_IQ1_M_R4   ||
                                             new_type == GGML_TYPE_IQ1_KT     ||
                                             new_type == GGML_TYPE_IQ2_KT     ||
                                            (new_type == GGML_TYPE_Q2_K && ftype == LLAMA_FTYPE_MOSTLY_Q2_K_S);
                if (is_very_low_bpw_quant && strcmp(tensor->name, "token_embd.weight") && strcmp(tensor->name, "output.weight")) {
                    LLAMA_LOG_ERROR("\n\n============================================================\n");
                    LLAMA_LOG_ERROR("Missing importance matrix for tensor %s in a very low-bit quantization\n", tensor->name);
                    LLAMA_LOG_ERROR("The result will be garbage, so bailing out\n");
                    LLAMA_LOG_ERROR("============================================================\n\n");
                    throw std::runtime_error(format("Missing importance matrix for tensor %s in a very low-bit quantization", tensor->name));
                }
            }

            int chunk_size_multiplier = 1;
            bool irf = is_repack_forbidden(name);
            auto [working_type, num_rows] = interleaved_properties(new_type);
            if (tensor->ne[1] % num_rows != 0 || splits_merged_pair(model, name, new_type) || (num_rows > 1 && irf)) {
                new_type = change_type_if_necessary(working_type, tensor->ne[0], tensor->ne[1], irf);
                if (new_type != working_type) ++qs.n_fallback;
            } else {
                chunk_size_multiplier = num_rows;
            }

            if (new_type == GGML_TYPE_F8_E4M3 || new_type == GGML_TYPE_F8_E4M3_KS || new_type == GGML_TYPE_F8_E4M3_B128) {
                throw std::runtime_error("F8 types are not quantization targets; use COPY to repack type 43");
            }

            LLAMA_LOG_INFO("converting to %s .. ", ggml_type_name(new_type));
            fflush(stdout);

            if (params->dry_run) {
                new_size = tensor->ne[2] * tensor->ne[1] * ggml_row_size(new_type, tensor->ne[0]);
            } else {
                float * f32_data = nullptr;

                const bool is_extra_output = params->extra_output_type != GGML_TYPE_COUNT && tensor == output_tensor;
                const bool use_slabs = params->slab_size > 0 && !is_extra_output && tensor->type != GGML_TYPE_I2_S && !plan[i].nt_cols && plan[i].old_cols < 0 &&
                    new_type != GGML_TYPE_Q8_K_R16 && (size_t)nelements*sizeof(float) > params->slab_size;

                if (tensor->type == GGML_TYPE_F32) {
                    f32_data = (float *) tensor->data;
                } else if (ggml_is_quantized(tensor->type) && !params->allow_requantize) {
                    throw std::runtime_error(format("requantizing from type %s is disabled", ggml_type_name(tensor->type)));
                } else if (!use_slabs) {
                    llama_tensor_dequantize_internal(tensor, f32_conv_buf, workers, nelements, nthread);
                    f32_data = (float *) f32_conv_buf.data();
                    if (plan[i].old_cols >= 0) {
                        nt_restore_exact_values(ml, plan[i].old_cols, plan[i].old_vals, tensor, f32_data);
                    }
                }

                auto expected_size = ggml_row_size(new_type, tensor->ne[0])*tensor->ne[1]*tensor->ne[2]*tensor->ne[3];

                if (!use_slabs && work.size() < expected_size) { //(size_t)nelements * 4) {
                    //work.resize(nelements * 4); // upper bound on size
                    work.resize(expected_size); // upper bound on size
                }
                new_data = work.data();

                if (use_slabs) {
                    do_quantize_slabbed(nthread, tensor, new_type, f32_conv_buf, work, fout, imatrix, workers,
                            new_size, chunk_size_multiplier, params);
                    new_data = work.data();
                    written = true;
                } else if (is_extra_output) {
                    auto cur_size = ggml_nbytes(tensor);
                    if (new_type != tensor->type) {
                        do_quantize(nthread, tensor, new_type, f32_data, (char *)new_data, imatrix, workers,
                                new_size, chunk_size_multiplier, params);
                        gguf_set_tensor_type(ctx_outs[cur_split], name.c_str(), new_type);
                        gguf_set_tensor_data(ctx_outs[cur_split], name.c_str(), new_data, new_size);
                        fout.write((const char *) new_data, new_size);
                        zeros(fout, GGML_PAD(new_size, align) - new_size);
                        total_size_new += new_size;
                        LLAMA_LOG_INFO("size = %8.2f MiB -> %8.2f MiB\n", cur_size/1024.0/1024.0, new_size/1024.0/1024.0);
                    } else {
                        gguf_set_tensor_type(ctx_outs[cur_split], name.c_str(), tensor->type);
                        gguf_set_tensor_data(ctx_outs[cur_split], name.c_str(), tensor->data, cur_size);
                        fout.write((const char *) tensor->data, cur_size);
                        zeros(fout, GGML_PAD(cur_size, align) - cur_size);
                        total_size_new += cur_size;
                        LLAMA_LOG_INFO("size = %8.2f MiB -> %8.2f MiB\n", cur_size/1024.0/1024.0, cur_size/1024.0/1024.0);
                    }

                    LLAMA_LOG_INFO("[%4d/%4d] %36s - [%s], type = %6s, ",
                           ++idx, ml.n_tensors,
                           ggml_get_name(tensor),
                           llama_format_tensor_shape(tensor).c_str(),
                           ggml_type_name(tensor->type));

                    new_type = params->extra_output_type;
                    chunk_size_multiplier = 1;
                    auto [working_type, num_rows] = interleaved_properties(new_type);
                    if (tensor->ne[1] % num_rows != 0) {
                        new_type = working_type;
                    } else {
                        chunk_size_multiplier = num_rows;
                    }
                    LLAMA_LOG_INFO("converting to %s .. ", ggml_type_name(new_type));
                    fflush(stdout);

                    do_quantize(nthread, tensor, new_type, f32_data, (char *)new_data, imatrix, workers,
                        new_size, 1, params);

                    name = extra.name;
                } else {
                    do_quantize(nthread, tensor, new_type, f32_data, (char *)new_data, imatrix, workers,
                            new_size, chunk_size_multiplier, params);
                    if (plan[i].nt_cols) {
                        GGML_ASSERT(new_type == plan[i].new_type && "NT companion tensors planned, but the type changed");
                        nt_exact_values(new_type, tensor, f32_data, (const char *)new_data, imatrix, nthread, nt_cols_buf, nt_vals_buf);
                        nt_done = true;
                    }
                }

            }
            LLAMA_LOG_INFO("size = %8.2f MiB -> %8.2f MiB\n", ggml_nbytes(tensor)/1024.0/1024.0, new_size/1024.0/1024.0);
        }

QuantizationDone:;
        total_size_org += ggml_nbytes(tensor);
        total_size_new += new_size;

        if (!params->dry_run && !split_skipped[cur_split]) {
            // update the gguf meta data as we go
            gguf_set_tensor_type(ctx_outs[cur_split], name.c_str(), new_type);
            gguf_set_tensor_data(ctx_outs[cur_split], name.c_str(), new_data, new_size);

            // write tensor data + padding
            if (!written) fout.write((const char *) new_data, new_size);
            zeros(fout, GGML_PAD(new_size, align) - new_size);
            if (const auto * is = plan[i].input_scale) {
                std::vector<uint8_t> data(ggml_nbytes(is->tensor));
                ml.files.at(is->idx)->seek(is->offs, SEEK_SET);
                ml.files.at(is->idx)->read_raw(data.data(), data.size());
                fout.write((const char *) data.data(), data.size());
                zeros(fout, GGML_PAD(data.size(), align) - data.size());
            }
            if (plan[i].nt_cols) {
                GGML_ASSERT(nt_done && nt_cols_buf.size()*sizeof(int32_t) == ggml_nbytes(plan[i].nt_cols) &&
                            nt_vals_buf.size()*sizeof(ggml_bf16_t) == ggml_nbytes(plan[i].nt_vals));
                fout.write((const char *) nt_cols_buf.data(), ggml_nbytes(plan[i].nt_cols));
                zeros(fout, GGML_PAD(ggml_nbytes(plan[i].nt_cols), align) - ggml_nbytes(plan[i].nt_cols));
                fout.write((const char *) nt_vals_buf.data(), ggml_nbytes(plan[i].nt_vals));
                zeros(fout, GGML_PAD(ggml_nbytes(plan[i].nt_vals), align) - ggml_nbytes(plan[i].nt_vals));
            }
            if (ml.use_mmap) {
                ml.mappings.at(weight->idx)->unmap_fragment(weight->offs, weight->offs + ggml_nbytes(tensor));
            }
        }
    }
    close_ofstream();
    for (auto & c:ctx_outs) {
        gguf_free(c);
    }
    if (ctx_nt) ggml_free(ctx_nt);

    LLAMA_LOG_INFO("%s: model size  = %8.2f MB\n", __func__, total_size_org/1024.0/1024.0);
    LLAMA_LOG_INFO("%s: quant size  = %8.2f MB\n", __func__, total_size_new/1024.0/1024.0);

    if (qs.n_fallback > 0) {
        LLAMA_LOG_WARN("%s: WARNING: %d of %d tensor(s) required fallback quantization\n",
                __func__, qs.n_fallback, qs.n_k_quantized + qs.n_fallback);
    }
}

uint32_t llama_model_quantize(
        const char * fname_inp,
        const char * fname_out,
        const llama_model_quantize_params * params) {
    try {
        llama_model_quantize_internal(fname_inp, fname_out, params);
        return 0;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to quantize: %s\n", __func__, err.what());
        return 1;
    }
}

// ==================================================================================
// Weight-only covariance sketch addon for the estimated importance matrix.
//
// Purely tensor-shape / file-order driven (no tensor-name semantics).  From shapes
// inside one layer group it derives: residual width K (most common 1D tensor
// length), FFN width F (largest ne0 of 2D [X -> K], X > K), multi-stream residual
// [hc*K, 2*hc + (hc-1)^2] (disables the hidden ratio), the input embedding (non-
// layer 2D [K -> V] with the largest V, earliest in file order), per-channel scales
// (1D [K] tensors all positive; the last one before a block in file order), and the
// FFN block ([F -> K] down paired with [K -> F] up/gate, or fused [K -> 2*F] with
// the gate first; two [K -> F] tensors have the gate first in file order).
//
// A covariance sketch of the residual stream (k-means directions + diagonal
// residual) is then propagated through the FFN writes, and ratios against the
// residual-only diagonal are applied to the estimated values:
//   - hidden tensors ([K -> X]):  diag(H_sketch) / diag(residual)
//   - ffn_down:                   1 + (c^2/(a*b)) * (m4/m2 - 1),  a = u^T H u,
//                                 b = g^T H g, c = u^T H g
//
// IK_EST_SKETCH=0 disables the addon (default: enabled; bit 0 = ffn_down ratio,
// bit 1 = hidden ratio).
// ==================================================================================
static double env_d(const char *k, double d) { const char *v = getenv(k); return v && *v ? double(atof(v)) : d; }

static void estimate_imatrix_sketch_addon(
        const std::string & fname_inp,
        const llama_model & model,
        llama_model_loader & ml,
        int nthread,
        std::vector<std::thread> & workers,
        std::unordered_map<std::string, std::vector<float>> & new_imatrix) {
#ifdef _WIN32
    (void)fname_inp; (void)model; (void)ml; (void)nthread; (void)workers; (void)new_imatrix;
    LLAMA_LOG_WARN("%s: weight-only covariance sketch addon is not supported on Windows\n", __func__);
#else
    (void)model; (void)workers;
    const auto t_addon0 = std::chrono::steady_clock::now();
    // bit 0: ffn_down coupling ratio
    // bit 1: hidden diagonal / residual ratio
    int sk_mode = 3;   // default: hidden ratio + FFN down ratio
    if (const char * e = std::getenv("IK_EST_SKETCH")) { if (*e) sk_mode = std::atoi(e); }
    if (sk_mode <= 0) return;
    bool use_down = (sk_mode & 1) != 0;
    bool use_hid  = (sk_mode & 2) != 0;
    int k_sk = 64;
    if (const char * e = std::getenv("IK_EST_K")) { if (*e) k_sk = std::max(16, std::min(256, std::atoi(e))); }
    const int nthreads = std::max(1, std::min(nthread, 64));

    auto lower = [](std::string s) { for (auto & c : s) c = (char)std::tolower((unsigned char)c); return s; };

    // "prefix.<digits>.rest" -> prefix, idx, rest (digits up to 6 chars, delimited by '.')
    auto split_name = [](const std::string & n, std::string & prefix, int & idx, std::string & rest) {
        prefix.clear(); idx = -1; rest = n;
        size_t b = 0;
        while (b < n.size()) {
            size_t e = n.find('.', b);
            if (e == std::string::npos) e = n.size();
            if (e > b && e - b <= 6) {
                bool digits = true;
                for (size_t k = b; k < e; ++k) if (n[k] < '0' || n[k] > '9') { digits = false; break; }
                if (digits) {
                    prefix = (b >= 1) ? n.substr(0, b - 1) : std::string();
                    idx = std::atoi(n.substr(b, e - b).c_str());
                    rest = (e + 1 <= n.size()) ? n.substr(e + 1) : std::string();
                    return;
                }
            }
            if (e == n.size()) break;
            b = e + 1;
        }
    };

    auto parallel_for = [&](int64_t n, auto && body) {
        if (n <= 0) return;
        const int nt = (int)std::min<int64_t>(nthreads, n);
        if (nt <= 1) { body(int64_t(0), n); return; }
        std::vector<std::thread> th;
        th.reserve(nt - 1);
        for (int t = 1; t < nt; ++t) {
            const int64_t i0 = n * t / nt, i1 = n * (t + 1) / nt;
            th.emplace_back([&, i0, i1]() { body(i0, i1); });
        }
        body(int64_t(0), n / nt);
        for (auto & x : th) x.join();
    };
    auto parallel_for_t = [&](int64_t n, auto && body) {
        if (n <= 0) return;
        const int nt = (int)std::min<int64_t>(nthreads, n);
        if (nt <= 1) { body(0, int64_t(0), n); return; }
        std::vector<std::thread> th;
        th.reserve(nt - 1);
        for (int t = 1; t < nt; ++t) {
            const int64_t i0 = n * t / nt, i1 = n * (t + 1) / nt;
            th.emplace_back([&, t, i0, i1]() { body(t, i0, i1); });
        }
        body(0, int64_t(0), n / nt);
        for (auto & x : th) x.join();
    };

    // Gauss-Hermite 16 point quadrature for E[f(N)], N ~ N(0,1)
    static const float gh_x[16] = {
        -4.68873894f, -3.86944790f, -3.17699916f, -2.54620216f,
        -1.95178799f, -1.38025854f, -0.822951449f, -0.273481046f,
         0.273481046f, 0.822951449f, 1.38025854f, 1.95178799f,
         2.54620216f, 3.17699916f, 3.86944790f, 4.68873894f };
    static const float gh_w[16] = {
        2.65480747e-10f, 2.32098084e-07f, 2.71186009e-05f, 0.000932284009f,
        0.0128803115f, 0.0838100414f, 0.280647459f, 0.507929479f,
        0.507929479f, 0.280647459f, 0.0838100414f, 0.0128803115f,
        0.000932284009f, 2.71186009e-05f, 2.32098084e-07f, 2.65480747e-10f };
    const float sqrt2 = 1.4142135623730951f;
    const float inv_sqrt_pi = 0.5641895835477563f;
    auto silu_moments = [&](float s, float & phi2, float & psi4) {
        double p2 = 0, p4 = 0;
        for (int i = 0; i < 16; ++i) {
            double z = double(s) * double(sqrt2) * double(gh_x[i]);
            double sig = 1.0 / (1.0 + std::exp(-z));
            double sl = z * sig;
            p2 += double(gh_w[i]) * sl*sl;
            p4 += double(gh_w[i]) * z*z * sl*sl;
        }
        phi2 = float(p2 * inv_sqrt_pi);
        psi4 = float(p4 * inv_sqrt_pi);
    };

    // ---------- tensor inventory ----------
    struct TRec {
        const llama_model_loader::llama_tensor_weight * w;
        std::string name, prefix, rest, lrest;
        int idx, nd;
        int64_t ne[4];
    };
    std::vector<TRec> recs;
    recs.reserve(size_t(ml.n_tensors));
    for (int i = 0; i < ml.n_tensors; ++i) {
        auto w = ml.get_weight(i);
        if (!w || !w->tensor) continue;
        auto * t = w->tensor;
        TRec r;
        r.w = w;
        r.name = ggml_get_name(t);
        split_name(r.name, r.prefix, r.idx, r.rest);
        r.lrest = lower(r.rest);
        r.nd = ggml_n_dims(t);
        for (int d = 0; d < 4; ++d) r.ne[d] = t->ne[d];
        recs.push_back(std::move(r));
    }

    // layer group = prefix with the most distinct numeric indices
    std::map<std::string, std::set<int>> pidx;
    for (auto & r : recs) if (r.idx >= 0) pidx[r.prefix].insert(r.idx);
    std::string lprefix; int n_layer = 0;
    for (auto & kv : pidx) if ((int)kv.second.size() > n_layer) { n_layer = (int)kv.second.size(); lprefix = kv.first; }
    if (n_layer <= 0 || lprefix.empty()) {
        LLAMA_LOG_WARN("%s: no layered tensors found, sketch addon skipped\n", __func__);
        return;
    }
    std::vector<int> layer_ids(pidx[lprefix].begin(), pidx[lprefix].end());

    // residual width K = most common 1D tensor length inside layers (shape only; ties -> larger)
    int64_t K = 0;
    {
        std::map<int64_t, int> cnt;
        for (auto & r : recs)
            if (r.prefix == lprefix && r.nd == 1) cnt[r.ne[0]]++;
        int best = 0;
        for (auto & kv : cnt) if (kv.second > best || (kv.second == best && kv.first > K)) { best = kv.second; K = kv.first; }
    }
    if (K <= 0) {
        LLAMA_LOG_WARN("%s: residual width not found, sketch addon skipped\n", __func__);
        return;
    }

    // multi-stream residual (hyper-connections): [hc*K, 2*hc + (hc-1)^2]
    int hc_mult = 0;
    for (auto & r : recs) {
        if (r.prefix != lprefix || r.nd != 2 || r.ne[0] <= K || r.ne[0] % K != 0) continue;
        const int64_t q = r.ne[0] / K;
        if (q >= 2 && q <= 8 && r.ne[1] == 2*q + (q-1)*(q-1)) { hc_mult = int(q); break; }
    }
    if (hc_mult > 0) use_hid = false;

    // FFN width F = largest ne0 of 2D [X -> K] with X > K
    int64_t F = 0;
    for (auto & r : recs)
        if (r.prefix == lprefix && r.nd == 2 && r.ne[1] == K && r.ne[0] > K) F = std::max(F, r.ne[0]);

    // ---------- file mapping + dequant helper ----------
    int    sk_fd  = ::open(fname_inp.c_str(), O_RDONLY);
    void * sk_map = nullptr;
    size_t sk_map_size = 0;
    if (sk_fd >= 0) {
        struct stat sk_st;
        if (::fstat(sk_fd, &sk_st) == 0 && sk_st.st_size > 0) {
            sk_map = ::mmap(nullptr, size_t(sk_st.st_size), PROT_READ, MAP_PRIVATE, sk_fd, 0);
            if (sk_map == MAP_FAILED) sk_map = nullptr;
            else sk_map_size = size_t(sk_st.st_size);
        }
    }
    if (!sk_map) {
        LLAMA_LOG_WARN("%s: cannot map %s, sketch addon skipped\n", __func__, fname_inp.c_str());
        return;
    }
    std::vector<no_init<float>> f32sk;
    auto fetch_f32 = [&](const std::string & tname, std::vector<float> & out) -> bool {
        const llama_model_loader::llama_tensor_weight * w = nullptr;
        for (int i = 0; i < ml.n_tensors; ++i) {
            auto wi = ml.get_weight(i);
            if (wi && tname == ggml_get_name(wi->tensor)) { w = wi; break; }
        }
        if (!w || w->idx != 0) return false;
        auto * t = w->tensor;
        const size_t n = ggml_nelements(t);
        const size_t nb = ggml_nbytes(t);
        if (w->offs + nb > sk_map_size) return false;
        std::vector<float> res(n);
        auto * saved = t->data;
        t->data = (uint8_t *)sk_map + w->offs;
        bool ok = true;
        if (t->type == GGML_TYPE_F32) {
            std::memcpy(res.data(), t->data, n*sizeof(float));
        } else if (t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_BF16 || ggml_is_quantized(t->type)) {
            llama_tensor_dequantize_internal(t, f32sk, workers, n, nthread);
            std::memcpy(res.data(), f32sk.data(), n*sizeof(float));
        } else {
            ok = false;
        }
        t->data = saved;
        if (ok) out = std::move(res);
        return ok;
    };

    // ---------- weighted k-means compression of covariance -> (dirs, weights, residual diag) ----------
    auto compress = [&](const std::vector<std::vector<float>> & vecs,
                        const std::vector<float> & wts,
                        int k, int iters,
                        const std::vector<std::vector<float>> & init,
                        std::vector<std::vector<float>> & cdir,
                        std::vector<float> & cw,
                        std::vector<float> & scatter) {
        const int n = (int)vecs.size();
        k = std::min(k, n);
        cdir.assign(k, std::vector<float>(K, 0.f));
        cw.assign(k, 0.f);
        scatter.assign(K, 0.f);
        if (n == 0) return;
        for (int r = 0; r < k; ++r) cdir[r] = (r < (int)init.size()) ? init[r] : vecs[r];
        std::vector<int> assign(n, 0);
        std::vector<std::vector<double>> sum(k, std::vector<double>(K, 0.0));
        std::vector<double> mass(k, 0.0);
        auto assign_all = [&](std::vector<int> & asg) {
            std::vector<float> cT(size_t(K)*k);
            parallel_for(K, [&](int64_t j0, int64_t j1) {
                for (int64_t j = j0; j < j1; ++j) {
                    float * dst = &cT[size_t(j)*k];
                    for (int r = 0; r < k; ++r) dst[r] = cdir[r][j];
                }
            });
            std::vector<float> cn2(k, 0.f);
            for (int r = 0; r < k; ++r) {
                double s = 0; for (int64_t j = 0; j < K; ++j) s += double(cdir[r][j])*cdir[r][j];
                cn2[r] = float(s);
            }
            const int B = 32;
            const int nb_blk = (n + B - 1) / B;
            parallel_for(nb_blk, [&](int64_t b0, int64_t b1) {
                std::vector<float> acc(size_t(B)*k);
                std::vector<float> xn2(B);
                for (int blk = (int)b0; blk < (int)b1; ++blk) {
                    const int ib = blk*B, nb = std::min(B, n - ib);
                    std::fill(acc.begin(), acc.begin() + size_t(nb)*k, 0.f);
                    std::fill(xn2.begin(), xn2.begin() + nb, 0.f);
                    for (int64_t j = 0; j < K; ++j) {
                        const float * cj = &cT[size_t(j)*k];
                        for (int t = 0; t < nb; ++t) {
                            const float x = vecs[ib+t][j];
                            xn2[t] += x*x;
                            float * a = &acc[size_t(t)*k];
                            for (int r = 0; r < k; ++r) a[r] += x * cj[r];
                        }
                    }
                    for (int t = 0; t < nb; ++t) {
                        double best = 1e300; int br = 0;
                        const float * a = &acc[size_t(t)*k];
                        for (int r = 0; r < k; ++r) {
                            const double d = double(xn2[t]) + double(cn2[r]) - 2.0*double(a[r]);
                            if (d < best) { best = d; br = r; }
                        }
                        asg[ib+t] = br;
                    }
                }
            });
        };
        for (int it = 0; it < iters; ++it) {
            for (int r = 0; r < k; ++r) { std::fill(sum[r].begin(), sum[r].end(), 0.0); mass[r] = 0.0; }
            assign_all(assign);
            for (int i = 0; i < n; ++i) {
                const int r = assign[i];
                mass[r] += double(wts[i]);
                const float * xi = vecs[i].data();
                double * sr = sum[r].data();
                const double wi = double(wts[i]);
                for (int64_t j = 0; j < K; ++j) sr[j] += wi * double(xi[j]);
            }
            for (int r = 0; r < k; ++r) {
                if (mass[r] > 0) {
                    const double inv = 1.0 / mass[r];
                    for (int64_t j = 0; j < K; ++j) cdir[r][j] = float(sum[r][j] * inv);
                }
            }
        }
        assign_all(assign);
        std::vector<std::vector<double>> asc(nthreads, std::vector<double>(K, 0.0));
        parallel_for_t(n, [&](int t, int64_t i0, int64_t i1) {
            std::vector<double> & loc = asc[size_t(t)];
            for (int64_t i = i0; i < i1; ++i) {
                const float * xi = vecs[i].data();
                const float * cr = cdir[assign[i]].data();
                const double wi = double(wts[i]);
                for (int64_t j = 0; j < K; ++j) { const double d = double(xi[j]) - double(cr[j]); loc[j] += wi*d*d; }
            }
        });
        for (int64_t j = 0; j < K; ++j) {
            double ssum = 0;
            for (int t = 0; t < nthreads; ++t) ssum += asc[size_t(t)][j];
            scatter[j] = float(ssum);
        }
        for (int r = 0; r < k; ++r) {
            double nrm2 = 0;
            for (int64_t j = 0; j < K; ++j) nrm2 += double(cdir[r][j])*cdir[r][j];
            const double nrm = std::sqrt(nrm2);
            if (nrm > 0) for (int64_t j = 0; j < K; ++j) cdir[r][j] = float(cdir[r][j] / nrm);
            double wsum = 0;
            for (int i = 0; i < n; ++i) if (assign[i] == r) wsum += double(wts[i]);
            cw[r] = float(wsum * nrm2);
        }
    };

    // ---------- initial sketch: embedding-like weights ----------
    std::vector<std::vector<float>> sdir;
    std::vector<float> sw;
    std::vector<float> sres(K, 0.f);
    {
        std::vector<std::vector<float>> vv; std::vector<float> ww; double total = 0;
        auto add_vec = [&](const float * p, int64_t stride) {
            double n2 = 0; for (int64_t j = 0; j < K; ++j) n2 += double(p[j*stride])*double(p[j*stride]);
            if (n2 <= 0) return;
            std::vector<float> u(K);
            const float inv = float(1.0/std::sqrt(n2));
            for (int64_t j = 0; j < K; ++j) u[j] = float(p[j*stride]*inv);
            vv.push_back(std::move(u)); ww.push_back(float(n2)); total += n2;
        };
        // non-layer 2D [K -> V] with the largest V (shape only); earliest in file order = input embedding
        int64_t Vmax = 0;
        for (auto & r : recs) if (r.prefix != lprefix && r.nd == 2 && r.ne[0] == K) Vmax = std::max(Vmax, r.ne[1]);
        for (auto & r : recs) {
            if (r.prefix == lprefix) continue;                // layer tensors: not an input embedding
            if (r.nd != 2 || r.ne[0] != K || r.ne[1] != Vmax) continue;
            std::vector<float> w;
            if (!fetch_f32(r.name, w)) continue;
            if (r.nd == 2 && r.ne[0] == K) {
                const int64_t V = r.ne[1];
                const int64_t stride_v = std::max<int64_t>(1, V / 8192);
                for (int64_t v = 0; v < V; v += stride_v) add_vec(&w[size_t(v)*K], 1);
            } else {
                if (r.ne[r.nd-1] != K) continue;
                int64_t ncol = 1; for (int d = 0; d + 1 < r.nd; ++d) ncol *= r.ne[d];
                const int64_t stride_v = std::max<int64_t>(1, ncol / 8192);
                for (int64_t c = 0; c < ncol; c += stride_v) {
                    double n2 = 0; for (int64_t j = 0; j < K; ++j) { double v = w[size_t(c + j*ncol)]; n2 += v*v; }
                    if (n2 <= 0) continue;
                    std::vector<float> u(K);
                    const float inv = float(1.0/std::sqrt(n2));
                    for (int64_t j = 0; j < K; ++j) u[j] = float(w[size_t(c + j*ncol)]*inv);
                    vv.push_back(std::move(u)); ww.push_back(float(n2)); total += n2;
                }
            }
            if (total > 0) break;
        }
        if (total > 0 && !vv.empty()) {
            for (auto & x : ww) x = float(double(x)/total);
            std::vector<std::vector<float>> ndir; std::vector<float> nw, scat;
            compress(vv, ww, k_sk, 3, {}, ndir, nw, scat);
            sdir = std::move(ndir); sw = std::move(nw); sres = scat;
        } else {
            for (int64_t j = 0; j < K; ++j) sres[j] = 1.f;
        }
    }

    std::vector<std::vector<float>> ratio_hid(n_layer), ratio_down(n_layer);
    int n_gam = 0;
    auto diag_of = [&](std::vector<float> & d, double & dmean) {
        d.assign(K, 0.f);
        double sum = 0;
        for (int64_t j = 0; j < K; ++j) {
            double s = sres[j];
            for (size_t r = 0; r < sdir.size(); ++r) s += double(sw[r])*double(sdir[r][j])*double(sdir[r][j]);
            d[j] = float(s); sum += s;
        }
        dmean = sum / double(K);
    };
    std::vector<float> dcur; double dmcur = 0;
    diag_of(dcur, dmcur);

    auto row_stats = [&](const float * W, int64_t nrow, const std::vector<float> & gamma, double invdm,
                         std::vector<float> * T, std::vector<float> & q) {
        const int R = (int)sdir.size();
        q.assign(size_t(nrow), 0.f);
        if (T) T->assign(size_t(nrow)*R, 0.f);
        std::vector<float> G(size_t(R)*K);
        for (int r = 0; r < R; ++r) {
            const float s = std::sqrt(std::max(0.f, sw[r]));
            for (int64_t k = 0; k < K; ++k) G[size_t(r)*K + k] = s * gamma[k] * sdir[r][k];
        }
        parallel_for(nrow, [&](int64_t i0, int64_t i1) {
            for (int64_t i = i0; i < i1; ++i) {
                const float * w = W + size_t(i)*K;
                double qv = 0, sd = 0;
                float * t = T ? &(*T)[size_t(i)*R] : nullptr;
                for (int r = 0; r < R; ++r) {
                    const float * g = &G[size_t(r)*K];
                    double s = 0;
                    for (int64_t k = 0; k < K; ++k) s += double(w[k])*double(g[k]);
                    if (t) t[r] = float(s);
                    qv += s*s;
                }
                for (int64_t k = 0; k < K; ++k) {
                    const double wg = double(w[k])*double(gamma[k]);
                    sd += wg*wg*double(sres[k]);
                }
                q[i] = float((qv + sd) * invdm);
            }
        });
    };

    // ---------- per-layer analysis ----------
    for (int li = 0; li < n_layer; ++li) {
        const int lix = layer_ids[li];
        if (dmcur <= 1e-30) break;
        const int logstep = std::max(1, n_layer / 10);
        if (li % logstep == 0 || li == n_layer - 1) {
            const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_addon0).count();
            LLAMA_LOG_INFO("%s: layer %d/%d (%.0f%%), %.1f s\n", __func__, li, n_layer, 100.0*li/std::max(1, n_layer), el);
        }

        std::vector<const TRec *> ts;
        for (auto & r : recs) if (r.prefix == lprefix && r.idx == lix) ts.push_back(&r);
        if (ts.empty()) continue;

        // ---- per-channel scales: 1D [K] tensors all-positive, in file order (shape/data only) ----
        std::vector<std::pair<const TRec *, std::vector<float>>> gams;
        for (auto * t : ts) {
            if (t->nd != 1 || t->ne[0] != K) continue;
            std::vector<float> g;
            if (!fetch_f32(t->name, g) || (int64_t)g.size() != K) continue;
            bool pos = true; double m = 0;
            for (int64_t j = 0; j < K; ++j) { if (!(g[size_t(j)] > 0.f)) { pos = false; break; } m += g[size_t(j)]; }
            m /= double(K);
            if (pos && m > 0.05 && m < 20.0) gams.emplace_back(t, std::move(g));
        }
        n_gam += (int)gams.size();
        const std::vector<float> gamma_one(K, 1.f);

        // ---- hidden ratio: diag(sketch) / diag(residual only) ----
        if (use_hid) {
            ratio_hid[li].assign(K, 1.f);
            for (int64_t j = 0; j < K; ++j) {
                const double r0 = double(sres[j]);
                const double rr = r0 > 1e-30 ? double(dcur[j]) / r0 : 1.0;
                const double rmax = env_d("IK_EST_RMAX", 16.0), rmin = env_d("IK_EST_RMIN", 0.5);
                ratio_hid[li][j] = float(std::max(rmin, std::min(rmax, rr)));
            }
        }

        // ---- FFN: shape only: [F -> K] down paired with [K -> F] (or fused [K -> 2F]) up/gate ----
        {
            std::vector<const TRec *> downs, ups;
            for (auto * t : ts) {
                if (t->nd != 2) continue;
                if (F > 0 && t->ne[0] == F && t->ne[1] == K) downs.push_back(t);
                else if (F > 0 && t->ne[0] == K && (t->ne[1] == F || t->ne[1] == 2*F)) ups.push_back(t);
            }
            for (auto * d : downs) {
                const std::vector<float> * gptr = nullptr;
                for (auto & gm : gams) if (gm.first < d) gptr = &gm.second;   // last 1D [K] scale before the block
                if (!gptr && !gams.empty()) gptr = &gams.back().second;
                const std::vector<float> & gamma_p = gptr ? *gptr : gamma_one;
                std::vector<const TRec *> fl, gl;
                for (auto * u : ups) { if (u->ne[1] == 2*F) fl.push_back(u); else gl.push_back(u); }
                const TRec * up_t = nullptr, * gate_t = nullptr; bool fused = false, gated = true;
                if (gl.size() == 1) { up_t = gl[0]; gate_t = nullptr; gated = false; }
                else if (gl.size() >= 2) { gate_t = gl[0]; up_t = gl[1]; }     // file order: gate before up
                else if (!fl.empty()) { up_t = fl[0]; gate_t = fl[0]; fused = true; gated = true; }
                else continue;

                std::vector<float> wdown;
                if (!fetch_f32(d->name, wdown)) continue;
                int64_t Fn = d->ne[0];
                std::vector<float> wup, wgate;
                if (fused) {
                    std::vector<float> wfull;
                    if (!fetch_f32(up_t->name, wfull) || int64_t(wfull.size()) != 2*Fn*K) continue;
                    wgate.assign(wfull.begin(), wfull.begin() + size_t(Fn)*K);
                    wup.assign(wfull.begin() + size_t(Fn)*K, wfull.end());
                } else {
                    if (!fetch_f32(up_t->name, wup) || int64_t(wup.size()) != Fn*K) continue;
                    if (gated && gate_t) { if (!fetch_f32(gate_t->name, wgate) || int64_t(wgate.size()) != Fn*K) continue; }
                }
                const double invdm = 1.0 / dmcur;
                std::vector<float> vsk(size_t(Fn), 0.f);
                ratio_down[li].assign(size_t(Fn), 1.f);
                std::vector<float> du, dg, qu, qg;
                row_stats(wup.data(), Fn, gamma_p, invdm, &du, qu);
                if (gated) row_stats(wgate.data(), Fn, gamma_p, invdm, &dg, qg);
                else qg = qu;
                parallel_for(Fn, [&](int64_t j0, int64_t j1) {
                    const int R = (int)sdir.size();
                    for (int64_t j = j0; j < j1; ++j) {
                        const double a = double(qu[size_t(j)]);
                        double b, c;
                        if (gated) {
                            b = double(qg[size_t(j)]);
                            double cc = 0;
                            for (int r = 0; r < R; ++r) cc += double(du[size_t(j)*R + r])*double(dg[size_t(j)*R + r]);
                            double sd = 0;
                            const float * u = &wup[size_t(j)*K];
                            const float * g = &wgate[size_t(j)*K];
                            for (int64_t k = 0; k < K; ++k) {
                                const double gk = double(gamma_p[k]);
                                sd += double(u[k])*double(g[k])*gk*gk*double(sres[k]);
                            }
                            c = (cc + sd) * invdm;
                        } else { b = a; c = a; }
                        double rr = 1.0, phi2 = 0.5;
                        if (a > 1e-30 && b > 1e-30) {
                            float p2 = 0.f, psi4 = 0.f;
                            silu_moments(float(std::sqrt(b)), p2, psi4);
                            phi2 = p2;
                            const double r42 = p2 > 1e-30f ? double(psi4)/(b*double(p2)) - 1.0 : 0.0;
                            double q = c*c/(a*b);
                            if (q > 1.0) q = 1.0;
                            rr = 1.0 + q*r42;
                        }
                        vsk[size_t(j)] = gated ? float(a*phi2*rr) : float(phi2);
                        ratio_down[li][size_t(j)] = float(std::max(env_d("IK_EST_DMIN",0.5), std::min(env_d("IK_EST_DMAX",8.0), rr)));
                    }
                });
                if (d->ne[1] == K && use_hid) {
                    const int nprev = (int)sdir.size();
                    std::vector<float> n2v(size_t(Fn), 0.f);
                    parallel_for(Fn, [&](int64_t f0, int64_t f1) {
                        for (int64_t f = f0; f < f1; ++f) {
                            double n2 = 0;
                            for (int64_t m = 0; m < K; ++m) { const double v = wdown[size_t(m)*size_t(Fn) + f]; n2 += v*v; }
                            n2v[size_t(f)] = float(n2);
                        }
                    });
                    std::vector<int> valid;
                    for (int64_t f = 0; f < Fn; ++f) if (n2v[size_t(f)] > 0 && vsk[size_t(f)] > 0) valid.push_back(int(f));
                    std::vector<std::vector<float>> vv(size_t(nprev) + valid.size());
                    std::vector<float> ww(size_t(nprev) + valid.size());
                    for (int r = 0; r < nprev; ++r) { vv[r] = sdir[r]; ww[r] = sw[r]; }
                    parallel_for((int64_t)valid.size(), [&](int64_t k0, int64_t k1) {
                        for (int64_t k = k0; k < k1; ++k) {
                            const int f = valid[size_t(k)];
                            const int dst = nprev + (int)k;
                            vv[dst].resize(K);
                            const float inv = float(1.0/std::sqrt(double(n2v[size_t(f)])));
                            for (int64_t m = 0; m < K; ++m) vv[dst][size_t(m)] = float(double(wdown[size_t(m)*size_t(Fn) + f])*inv);
                            ww[dst] = float(double(vsk[size_t(f)])*double(n2v[size_t(f)]));
                        }
                    });
                    std::vector<std::vector<float>> ndir; std::vector<float> nw, scat;
                    compress(vv, ww, k_sk, 2, sdir, ndir, nw, scat);
                    sdir = std::move(ndir); sw = std::move(nw);
                    for (int64_t j = 0; j < K; ++j) sres[j] += scat[j];
                    diag_of(dcur, dmcur);
                }
            }
        }
    }

    // ---------- apply ratios to the imatrix entries ----------
    for (int li = 0; li < n_layer; ++li) {
        const int lix = layer_ids[li];
        if (use_hid && !ratio_hid[li].empty()) {
            for (auto & r : recs) {
                if (r.prefix != lprefix || r.idx != lix || r.nd != 2 || r.ne[0] != K) continue;
                auto it = new_imatrix.find(r.name);
                if (it != new_imatrix.end() && (int64_t)it->second.size() == K) {
                    for (int64_t j = 0; j < K; ++j) it->second[size_t(j)] *= ratio_hid[li][size_t(j)];
                }
            }
        }
        if (use_down && !ratio_down[li].empty()) {
            for (auto & r : recs) {
                if (r.prefix != lprefix || r.idx != lix || r.nd != 2 || r.ne[0] != F || r.ne[1] != K) continue;
                auto it = new_imatrix.find(r.name);
                if (it != new_imatrix.end() && it->second.size() == ratio_down[li].size()) {
                    for (size_t j = 0; j < it->second.size(); ++j) it->second[j] *= ratio_down[li][j];
                }
            }
        }
    }

    ::munmap(sk_map, sk_map_size);
    ::close(sk_fd);
    const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_addon0).count();
    LLAMA_LOG_INFO("%s: applied (mode %d) in %.2f s, K=%d, layers=%d, F=%d, hc=%d, hid=%d, gammas=%d\n",
        __func__, sk_mode, el, int(K), n_layer, int(F), hc_mult, int(use_hid), n_gam);
#endif
}

// ==================================================================================
static void estimate_imatrix_internal(const std::string & fname_inp,
        const llama_model_quantize_params * params, std::unordered_map<std::string, std::vector<float>> & new_imatrix) {

    int nthread = params->nthread;

    if (nthread <= 0) {
        nthread = std::thread::hardware_concurrency();
    }

    // mmap consistently increases speed Linux, and also increases speed on Windows with
    // hot cache. It may cause a slowdown on macOS, possibly related to free memory.
#if defined(__linux__) || defined(_WIN32)
    constexpr bool use_mmap = true;
#else
    constexpr bool use_mmap = false;
#endif

    llama_model_loader ml(fname_inp, 0, use_mmap, /*check_tensors*/ true, /* repack_tensors */ false,
            /* use_thp */ false, /* merge_qkv */ false, /* merge_up_gate_exps */ false,
            /* defer_experts */ false, nullptr, nullptr);
    ml.init_mappings(false); // no prefetching

    llama_model model;
    try {
        llm_load_arch(ml, model);
    } catch(const std::exception & e) {
        LLAMA_LOG_WARN("XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX %s\n", e.what());
    }
    try {
        llm_load_hparams(ml, model, true);
    } catch(const std::exception & e) {
        LLAMA_LOG_WARN("XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX %s\n", e.what());
    }

    auto imatrix_data = static_cast<const std::unordered_map<std::string, std::vector<float>>*>(params->imatrix);
    if (imatrix_data) {
        LLAMA_LOG_INFO("================================ Have weights data with %d entries\n",int(imatrix_data->size()));
        // check imatrix for nans or infs
        for (const auto & kv : *imatrix_data) {
            for (float f : kv.second) {
                if (!std::isfinite(f)) {
                    throw std::runtime_error(format("imatrix contains non-finite value %f\n", f));
                }
            }
        }
    }

    std::vector<std::thread> workers;
    workers.reserve(nthread);

    std::vector<no_init<uint8_t>> read_data;
    std::vector<no_init<uint8_t>> work;
    std::vector<no_init<float>> f32_conv_buf;

    uint16_t n_split = 1;
    // Assume split index is continuous
    if (params->keep_split) {
        for (int i = 0; i < ml.n_tensors; ++i) {
            n_split = std::max(uint16_t(ml.get_weight(i)->idx+1), n_split);
        }
    }

    struct tensor_sums {
        std::vector<float> sum_c;
        std::vector<float> sum_r;
    };

    std::unordered_map<std::string, tensor_sums> sum_map;

    for (int i = 0; i < ml.n_tensors; ++i) {
        auto weight = ml.get_weight(i);
        struct ggml_tensor * tensor = weight->tensor;

        std::string name = ggml_get_name(tensor);

        if (is_repack_forbidden(name)) {
            // We do not want to spend time estimating an imatrix for token embeddings,
            // per layer embeddings, engrams, etc.
            continue;
        }

        if (!ml.use_mmap) {
            if (read_data.size() < ggml_nbytes(tensor)) {
                read_data.resize(ggml_nbytes(tensor));
            }
            tensor->data = read_data.data();
        }
        ml.load_data_for(tensor);

        bool quantize = tensor->type != GGML_TYPE_I32 &&
                        tensor->type != GGML_TYPE_I64 &&
                        tensor->type != GGML_TYPE_I16 &&
                        tensor->type != GGML_TYPE_BF16_R16 &&
                        tensor->type != GGML_TYPE_I8; // i.e., do not quantize tensors holding int values

        // This used to be a regex, but <regex> has an extreme cost to compile times.
        quantize &= name.rfind("weight") == name.size() - 6; // ends with 'weight'?

        // quantize only 2D and 3D tensors (experts)
        quantize &= (ggml_n_dims(tensor) >= 2);

        // do not quantize norm tensors
        quantize &= name.find("_norm.weight") == std::string::npos;

        // do not quantize expert gating tensors
        // NOTE: can't use LLM_TN here because the layer number is not known
        if (name.find("ffn_gate_inp.weight") != std::string::npos) {
            if (params->ffn_gate_inp_type == GGML_TYPE_COUNT || params->ffn_gate_inp_type == tensor->type) {
                quantize = false;
            }
        }

        // do not quantize positional embeddings and token types (BERT)
        quantize &= name != LLM_TN(model.arch)(LLM_TENSOR_POS_EMBD,    "weight");
        quantize &= name != LLM_TN(model.arch)(LLM_TENSOR_TOKEN_TYPES, "weight");

        // do not quantize Mamba's small yet 2D weights
        // NOTE: can't use LLM_TN here because the layer number is not known
        quantize &= name.find("ssm_conv1d")        == std::string::npos;
        quantize &= name.find("shortconv.conv")     == std::string::npos;
        quantize &= name.find("ple_conv1d")        == std::string::npos;
        quantize &= name.find("ssm_x.weight")      == std::string::npos;
        quantize &= name.find("ssm_dt.weight")     == std::string::npos;

        // do not quantize relative position bias (T5)
        quantize &= name.find("attn_rel_b.weight") == std::string::npos;

        // do not quantize the mHC projection weights
        if (model.arch == LLM_ARCH_XING4_0 || model.arch == LLM_ARCH_SENSENOVA_LOOP) {
            quantize &= name.find("hc_attn_fn.weight") == std::string::npos;
            quantize &= name.find("hc_ffn_fn.weight")  == std::string::npos;
        }
        if (model.arch == LLM_ARCH_NEMOCHONK) {
            quantize &= name.find("hc_") == std::string::npos;
        }

        if (model.arch == LLM_ARCH_INKLING2_LOOP) {
            quantize &= name.find("_conv.weight")  == std::string::npos;
            quantize &= name.find("_clip.weight")  == std::string::npos;
            quantize &= name.find("attn_rel_bias") == std::string::npos;
            quantize &= name.find("_res_query.weight") == std::string::npos;
            // loop_* is covered by the generic guard below
        }
        // Keep cross-pass adapters in FP32.
        if (model.hparams.n_layer_phys > 0 && model.hparams.n_layer_all > model.hparams.n_layer_phys) {
            quantize &= name.find(".loop_") == std::string::npos && name.rfind("loop_", 0) != 0;
        }
        quantize &= name.rfind("decision.", 0) != 0;

        // Dory: raw learned per-channel nGPT scales and residual rates must stay unquantized
        if (model.arch == LLM_ARCH_DORY) {
            quantize &= name.find("output_scale.weight")    == std::string::npos;
            quantize &= name.find("attn_qk_scale.weight")   == std::string::npos;
            quantize &= name.find("attn_gate_scale.weight") == std::string::npos;
            quantize &= name.find("ffn_gate_scale.weight")  == std::string::npos;
            quantize &= name.find("ffn_up_scale.weight")    == std::string::npos;
            quantize &= name.find("residual_alpha.weight")  == std::string::npos;
        }

        if (quantize) {
            LLAMA_LOG_INFO("Working on %s\n", name.c_str());

            const int64_t nelements = ggml_nelements(tensor);

            float * f32_data = nullptr;

            if (tensor->type == GGML_TYPE_F32) {
                f32_data = (float *) tensor->data;
            } else if (ggml_is_quantized(tensor->type) && !params->allow_requantize) {
                throw std::runtime_error(format("requantizing from type %s is disabled", ggml_type_name(tensor->type)));
            } else {
                llama_tensor_dequantize_internal(tensor, f32_conv_buf, workers, nelements, nthread);
                f32_data = (float *) f32_conv_buf.data();
            }

            std::vector<float> sum_c(tensor->ne[0]*tensor->ne[2], 0), sum_r(tensor->ne[1]*tensor->ne[2]);
            std::memset(sum_c.data(), 0, tensor->ne[0]*tensor->ne[2]*sizeof(float));
            auto result_c = sum_c.data();
            auto result_r = sum_r.data();
            for (int i02 = 0; i02 < int(tensor->ne[2]); ++i02) {
                auto values = f32_data + i02*tensor->ne[0]*tensor->ne[1];
                for (int row = 0; row < int(tensor->ne[1]); ++row) {
                    float sum = 0;
                    for (int j = 0; j < int(tensor->ne[0]); ++j) {
                        float v2 = values[j]*values[j];
                        result_c[j] += values[j]*values[j];
                        sum += v2;
                    }
                    result_r[row] = sum;
                    values += tensor->ne[0];
                }
                double sum_c = 0, sum_r = 0;
                for (int j = 0; j < int(tensor->ne[0]); ++j) sum_c += double(result_c[j]);
                for (int j = 0; j < int(tensor->ne[1]); ++j) sum_r += double(result_r[j]);
                sum_c /= tensor->ne[0];
                sum_r /= tensor->ne[1];
                if (sum_c > 0) {
                    float norm = float(1./sum_c);
                    for (int j = 0; j < int(tensor->ne[0]); ++j) result_c[j] = 2.0f + result_c[j]*norm;
                }
                if (sum_r > 0) {
                    float norm = float(1./sum_r);
                    for (int j = 0; j < int(tensor->ne[1]); ++j) result_r[j] *= norm;
                }
                result_c += tensor->ne[0];
                result_r += tensor->ne[1];
            }
            auto & entry = sum_map[std::move(name)];
            entry.sum_c = std::move(sum_c);
            entry.sum_r = std::move(sum_r);
        }

        if (ml.use_mmap) {
            ml.mappings.at(weight->idx)->unmap_fragment(weight->offs, weight->offs + ggml_nbytes(tensor));
        }
    }

    LLAMA_LOG_INFO("============== Have %d entries in sum map\n", int(sum_map.size()));

    auto check_up_gate = [&sum_map] (const std::string & name, std::vector<float> & values,
            const std::string & name_part, const std::string & other_name_part) {
        if (auto pos = name.find(name_part); pos != std::string::npos) {
            auto other_name = name.substr(0, pos) + other_name_part;
            if (auto it = sum_map.find(other_name); it != sum_map.end()) {
                LLAMA_LOG_INFO("Combining %s and %s\n", name.c_str(), other_name.c_str());
                GGML_ASSERT(values.size() == it->second.sum_c.size());
                for (int j = 0; j < int(values.size()); ++j) values[j] *= it->second.sum_c[j];
                return true;
            }
        }
        return false;
    };
    auto check_ugd = [&sum_map] (const std::string & name, std::vector<float> & values,
            const std::string & name_part, const std::string & other_name_part_ug, const std::string & other_name_part_d) {
        if (auto pos = name.find(name_part); pos != std::string::npos) {
            auto other_name_ug = name.substr(0, pos) + other_name_part_ug;
            auto other_name_d  = name.substr(0, pos) + other_name_part_d;
            if (auto it = sum_map.find(other_name_ug), it_d = sum_map.find(other_name_d); it != sum_map.end() && it_d != sum_map.end()) {
                LLAMA_LOG_INFO("Combining %s and %s and %s\n", name.c_str(), other_name_ug.c_str(), other_name_d.c_str());
                GGML_ASSERT(values.size() == it->second.sum_c.size());
                GGML_ASSERT(values.size() == it_d->second.sum_r.size());
                for (int j = 0; j < int(values.size()); ++j) values[j] *= it->second.sum_c[j] * (2.0f + it_d->second.sum_r[j]);
                return true;
            }
        }
        return false;
    };
    auto check_down = [&sum_map] (const std::string & name, std::vector<float> & values, const std::string & name_part,
            const std::string & other_name_part1, const std::string & other_name_part2) {
        if (auto pos = name.find(name_part); pos != std::string::npos) {
            auto other_name_u = name.substr(0, pos) + other_name_part1;
            auto other_name_g = name.substr(0, pos) + other_name_part2;
            if (auto itu = sum_map.find(other_name_u), itg = sum_map.find(other_name_g); itu != sum_map.end() && itg != sum_map.end()) {
                GGML_ASSERT(values.size() == itu->second.sum_r.size());
                GGML_ASSERT(values.size() == itg->second.sum_r.size());
                LLAMA_LOG_INFO("Combining %s and %s, %s\n", name.c_str(), other_name_u.c_str(), other_name_g.c_str());
                for (int j = 0; j < int(values.size()); ++j) {
                    values[j] *= (8.0f * itu->second.sum_r[j] * itg->second.sum_r[j] + 1.0f);
                }
                return true;
            }
        }
        return false;
    };

    for (auto & [name, sums] : sum_map) {
        auto & values = new_imatrix[name];
        values = sums.sum_c;
        auto imatrix = find_imatrix_data(name, values.size(), imatrix_data);
        bool check = true;
        // It looks like for dense FFN it is better to not fully couple the impartance
        check = check && !check_up_gate(name, values, "ffn_up.weight", "ffn_gate.weight");
        check = check && !check_up_gate(name, values, "ffn_gate.weight", "ffn_up.weight");
        //check = check && !check_ugd (name, values, "ffn_up.weight", "ffn_gate.weight", "ffn_down.weight");
        //check = check && !check_ugd (name, values, "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight");
        check = check && !check_down(name, values, "ffn_down.weight", "ffn_up.weight", "ffn_gate.weight");

        // It looks like for MoE FFN it is better to fully couple the impartance
        //check = check && !check_up_gate(name, values, "ffn_up_exps.weight", "ffn_gate_exps.weight");
        //check = check && !check_up_gate(name, values, "ffn_gate_exps.weight", "ffn_up_exps.weight");
        check = check && !check_ugd (name, values, "ffn_up_exps.weight", "ffn_gate_exps.weight", "ffn_down_exps.weight");
        check = check && !check_ugd (name, values, "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight");
        check = check && !check_down(name, values, "ffn_down_exps.weight", "ffn_up_exps.weight", "ffn_gate_exps.weight");

        check = check && !check_up_gate(name, values, "attn_k.weight", "attn_q.weight");
        check = check && !check_up_gate(name, values, "attn_q.weight", "attn_k.weight");

        if (auto pos = name.find(".attn_v.weight"); pos != std::string::npos) {
            check = false;
            auto other_name_k = name.substr(0, pos) + ".attn_k.weight";
            auto other_name_q = name.substr(0, pos) + ".attn_q.weight";
            if (auto itk = sum_map.find(other_name_k), itq = sum_map.find(other_name_q); itk != sum_map.end() && itq != sum_map.end()) {
                LLAMA_LOG_INFO("Combining %s and %s, %s\n", name.c_str(), other_name_k.c_str(), other_name_q.c_str());
                if (values.size() == itk->second.sum_c.size()) {
                    for (int j = 0; j < int(values.size()); ++j) values[j] *= itk->second.sum_c[j];
                }
                if (values.size() == itq->second.sum_c.size()) {
                    for (int j = 0; j < int(values.size()); ++j) values[j] *= itq->second.sum_c[j];
                }
            }
        }

        if (auto pos = name.find(".ssm_out.weight"); pos != std::string::npos) {
            check = false;
            if (!imatrix) {
                auto other_name = name.substr(0, pos) + ".attn_qkv.weight";
                if (auto it = sum_map.find(other_name); it != sum_map.end() && values.size() <= it->second.sum_r.size()) {
                    LLAMA_LOG_INFO("Combining %s and %s\n", name.c_str(), other_name.c_str());
                    for (int j = 0; j < int(values.size()); ++j) values[j] *= (2.0f + it->second.sum_r[j]);
                }
            }
        }

        if (imatrix) {
            double sum1 = 0, sum2 = 0;
            for (int j = 0; j < int(values.size()); ++j) sum1 += (double)imatrix[j];
            for (int j = 0; j < int(values.size()); ++j) sum2 += (double)values[j];
            if (sum1 > 0 && sum2 > 0) {
                float norm = float(0.125*sum1/sum2);
                for (int j = 0; j < int(values.size()); ++j) values[j] = imatrix[j] + norm*values[j];
            }
        }
    }

    estimate_imatrix_sketch_addon(fname_inp, model, ml, nthread, workers, new_imatrix);
}

uint32_t llama_compute_analytical_imatrix(
            const char * fname_inp,
            const char * fname_out,
            const llama_model_quantize_params * params) {

    ensure_output_directory(fname_out);

    std::unordered_map<std::string, std::vector<float>> new_imatrix;
    try {
        estimate_imatrix_internal(fname_inp, params, new_imatrix);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to quantize: %s\n", __func__, err.what());
        return 1;
    }

    int ncall = 1;
    std::ofstream out(fname_out, std::ios::binary);
    int n_entries = new_imatrix.size();
    out.write((const char *) &n_entries, sizeof(n_entries));
    for (const auto & [name, values] : new_imatrix) {
        printf("Writing data for %s: %d elements\n", name.c_str(), int(values.size()));
        int len = name.size();
        out.write((const char *) &len, sizeof(len));
        out.write(name.c_str(), len);
        out.write((const char *) &ncall, sizeof(ncall));
        int nval = values.size();
        out.write((const char *) &nval, sizeof(nval));
        if (nval > 0) {
            out.write((const char*)values.data(), nval*sizeof(float));
        }
    }

    out.write((const char *) &ncall, sizeof(ncall));
    std::string dum{"analytic"};
    int len = dum.size();
    out.write((const char *) &len, sizeof(len));
    out.write(dum.c_str(), len);

    LLAMA_LOG_INFO("\n\nWrote imatrix data with %d entries to %s\n\n", int(new_imatrix.size()), fname_out);

    return 0;
}

