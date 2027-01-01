#define LLAMA_API_INTERNAL
#include "sampling.h"
#include "llama-vocab.h"
#include "common.h"
#include "speculative.h"
#include "reasoning-budget.cpp"

#include <limits>
#include <random>
#include <unordered_map>

// Keep dflash randomness independent from target
static constexpr uint32_t COMMON_SPECULATIVE_VERIFIER_SEED_XOR = 0x9e3779b9U;
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>
#endif
#include <nlohmann/json.hpp>
using json = nlohmann::ordered_json;

struct llama_sampler_adaptive_p * llama_clone_adaptive_p(const struct llama_sampler_adaptive_p * adapt_p_ctx);
void llama_free_adaptive_p(struct llama_sampler_adaptive_p * adapt_p_ctx);

struct common_sampler * common_sampler_init(const struct llama_model * model, const struct common_params_sampling & params) {
    const llama_vocab * vocab = llama_model_get_vocab(model);

    struct common_sampler * result = new common_sampler();

    result->params  = params;
    result->grammar = nullptr;
    result->rbudget = nullptr;

    struct llama_grammar* grmr = nullptr;
    const std::string & grammar_str = common_grammar_value(params.grammar);
    if (grammar_str.compare(0, 11, "%llguidance") == 0) {
#ifdef LLAMA_USE_LLGUIDANCE
        grmr = llama_sampler_init_llg(vocab, "lark", params.grammar.c_str());
        result->grammar = grmr;
#else
        LOG_ERR("%s: llguidance (cmake -DLLAMA_LLGUIDANCE=ON) is not enabled\n", __func__);
        delete result;
        return nullptr;
#endif // LLAMA_USE_LLGUIDANCE
    }
    else {
        std::vector<std::string> trigger_patterns;
        std::vector<llama_token> trigger_tokens;
        for (const auto & trigger : params.grammar_triggers) {
            switch (trigger.type) {
            case COMMON_GRAMMAR_TRIGGER_TYPE_WORD:
            {
                const auto & word = trigger.value;
                trigger_patterns.push_back(regex_escape(word));
                break;
            }
            case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN:
            {
                trigger_patterns.push_back(trigger.value);
                break;
            }
            case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL:
            {
                const auto & pattern = trigger.value;
                std::string anchored = "^$";
                if (!pattern.empty()) {
                    anchored = (pattern.front() != '^' ? "^" : "")
                        + pattern
                        + (pattern.back() != '$' ? "$" : "");
                }
                trigger_patterns.push_back(anchored);
                break;
            }
            case COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN:
            {
                const auto token = trigger.token;
                trigger_tokens.push_back(token);
                break;
            }
            default:
                GGML_ASSERT(false && "unknown trigger type");
            }
        }

        std::vector<const char *> trigger_patterns_c;
        trigger_patterns_c.reserve(trigger_patterns.size());
        for (const auto & regex : trigger_patterns) {
            trigger_patterns_c.push_back(regex.c_str());
        }

        if (!grammar_str.empty()) {
            grmr = params.grammar_lazy
                ? llama_sampler_init_grammar_lazy_patterns(vocab, grammar_str.c_str(), "root",
                    trigger_patterns_c.data(), trigger_patterns_c.size(),
                    trigger_tokens.data(), trigger_tokens.size())
                : llama_sampler_init_grammar(vocab, grammar_str.c_str(), "root");
            if (!grmr) {
                delete result;
                return nullptr;
            }
            result->grammar = grmr;
        }
        result->n_valid = 0;
        result->grammar_str = grammar_str;
        result->grammar_root = "root";
    }

    // Compute prefill tokens from the generation prompt
    std::vector<llama_token> prefill_tokens;
    if (!params.generation_prompt.empty()) {
        GGML_ASSERT(vocab != nullptr);
        auto tokens = common_tokenize(vocab, params.generation_prompt, false, true);
        for (size_t i = 0; i < tokens.size(); i++) {
            std::string piece = common_token_to_piece(vocab, tokens[i], true);
            if (i == 0 && std::isspace(piece[0]) && !std::isspace(params.generation_prompt[0])) {
                // Some tokenizers will add a space before the first special token, need to exclude
                continue;
            }
            LOG_DBG("%s: prefill token: %d = %s\n", __func__, tokens[i], piece.c_str());
            prefill_tokens.push_back(tokens[i]);
        }
    }

    // Feed generation prompt tokens to the grammar sampler so it advances past
    // tokens the template already placed in the prompt.
    // Only applies to output-format and tool-call grammars; user-supplied grammars must not be prefilled.
    if (grmr && !params.grammar_lazy && common_grammar_needs_prefill(params.grammar)) {
        try {
            for (const auto & token : prefill_tokens) {
                llama_grammar_accept_impl(*grmr, vocab, nullptr, token);
                LOG_DBG("%s: grammar accepted prefill token (%d)\n", __func__, token);
            }
        }
        catch (std::exception & e) {
            LOG_ERR("%s: error initializing grammar sampler for grammar:\n%s\n\nGeneration prompt:\n'%s'\n", __func__,
                common_grammar_value(params.grammar).c_str(), params.generation_prompt.c_str());
            throw e;
        }
    }

    // reasoning budget sampler (skip when budget is unlimited unless a lazy grammar is active, which needs rbudget for thinking-block suppression)
    if (!params.reasoning_budget_start.empty() && !params.reasoning_budget_end.empty() && (params.grammar_lazy || params.reasoning_budget_tokens >= 0)) {
        result->rbudget = common_reasoning_budget_init(
            vocab,
            params.reasoning_budget_start,
            params.reasoning_budget_end,
            params.reasoning_budget_forced,
            params.reasoning_budget_tokens < 0 ? INT_MAX : params.reasoning_budget_tokens);

        for (const auto & token : prefill_tokens) {
            common_reasoning_budget_accept(result->rbudget, token);
            LOG_DBG("%s: reasoning-budget accepted prefill token (%d)\n", __func__, token);
        }
    }

    llama_sampling_set_rng_seed(result, params.seed);
    if (params.adaptive_target >= 0.0f) {
        result->adapt_p_ctx = llama_init_adaptive_p(params.adaptive_target, params.adaptive_decay, params.adaptive_updt_w_cur, result->rng());
    }
    for (const auto& cnstr : params.samplers_sequence)
    {
        switch (cnstr)
        {
            case llama_sampler_type::DRY:
            {
                std::vector<const char*> c_breakers;
                c_breakers.reserve(params.dry_sequence_breakers.size());
                for (const auto& str : params.dry_sequence_breakers)
                {
                    c_breakers.push_back(str.c_str());
                }
                result->smpl=llama_sampler_init_dry(vocab, params.dry_multiplier, params.dry_base, params.dry_allowed_length, params.dry_penalty_last_n, c_breakers.data(), c_breakers.size());

                break;
            }
            default:
                break;
        }
    }

    result->is_decoding = false;

    result->n_rewind = 0;

    result->elb_idx = 0;
    result->elb_search_pos = 0;

    return result;
}

void common_sampler_free(struct common_sampler * ctx) {
    if (!ctx) {
        return;
    }
    if (ctx->grammar) {
        llama_grammar_free(ctx->grammar);
    }
    if (ctx->smpl)
        llama_sampler_dry_free(ctx->smpl);
    if (ctx->adapt_p_ctx)
        llama_free_adaptive_p(ctx->adapt_p_ctx);
    if (ctx->rbudget)
        common_reasoning_budget_free(ctx->rbudget);
    delete ctx;
}

static void llama_grammar_reset(common_sampler * ctx) {
    if (!ctx->grammar) {
        return;
    }
    std::vector<const char*>  trigger_patterns_c;
    trigger_patterns_c.reserve(ctx->grammar->trigger_patterns.size());
    for (auto& trigger_pattern : ctx->grammar->trigger_patterns) {
        trigger_patterns_c.push_back(trigger_pattern.pattern.c_str());
    }

    auto* grammar_new = llama_grammar_init_impl(ctx->grammar->vocab, ctx->grammar_str.c_str(), ctx->grammar_root.c_str(),
        ctx->grammar->lazy, trigger_patterns_c.data(), trigger_patterns_c.size(),
        ctx->grammar->trigger_tokens.data(), ctx->grammar->trigger_tokens.size());

    llama_grammar_free_impl(ctx->grammar);
    ctx->grammar = grammar_new;
}

void common_sampler_reset(common_sampler * ctx) {
    // llama_grammar_reset(ctx);
    ctx->is_decoding = false;
    ctx->prev.clear();
    llama_sampler_dry_reset(ctx->smpl);

    llama_free_adaptive_p(ctx->adapt_p_ctx);
    ctx->adapt_p_ctx = ctx->params.adaptive_target >= 0.0f
        ? llama_init_adaptive_p(ctx->params.adaptive_target, ctx->params.adaptive_decay, ctx->params.adaptive_updt_w_cur, ctx->rng())
        : nullptr;
    ctx->speculative_rng.seed(ctx->speculative_seed);
}

void common_sampler_review(common_sampler * ctx, const size_t n_unsent, const bool rewind_status) {
    // add stateful samplers here
    if (ctx->adapt_p_ctx != nullptr) {
        llama_review_adaptive_p(ctx->adapt_p_ctx, n_unsent, rewind_status);
    }

    if (ctx->n_rewind > 0) {
        common_expiring_logit_bias_rewind(ctx);
    }
}

void llama_sampling_set_rng_seed(struct common_sampler * ctx, uint32_t seed) {
    if (seed == LLAMA_DEFAULT_SEED) {
        seed = std::random_device{}();
    }
    ctx->rng.seed(seed);
    ctx->speculative_seed = seed ^ COMMON_SPECULATIVE_VERIFIER_SEED_XOR;
    ctx->speculative_rng.seed(ctx->speculative_seed);
}

void common_sampler_clone(common_sampler * src, common_sampler * dst) {
    dst->params = src->params;
    dst->mirostat_mu = src->mirostat_mu;
    dst->n_valid = src->n_valid;
    dst->rng = src->rng;
    dst->speculative_seed = src->speculative_seed;
    dst->speculative_rng = src->speculative_rng;
    dst->server_biases = src->server_biases;

    if (dst->grammar) {
        llama_grammar_free(dst->grammar);
        dst->grammar = nullptr;
    }

    if (src->grammar) {
        dst->grammar_root = src->grammar_root;
        dst->grammar_str = src->grammar_str;
        dst->grammar = llama_grammar_copy(src->grammar);
    }

    dst->prev = src->prev;
    if (dst->smpl) {
        llama_sampler_dry_free(dst->smpl);
        dst->smpl = nullptr;
    }
    if (src->smpl) {
        dst->smpl = llama_sampler_dry_clone(src->smpl);
    }

    if (dst->adapt_p_ctx) {
        llama_free_adaptive_p(dst->adapt_p_ctx);
        dst->adapt_p_ctx = nullptr;
    }
    if (src->adapt_p_ctx) {
        dst->adapt_p_ctx = llama_clone_adaptive_p(src->adapt_p_ctx);
    }

    if (dst->rbudget) {
        common_reasoning_budget_free(dst->rbudget);
        dst->rbudget = nullptr;
    }
    if (src->rbudget) {
        dst->rbudget = common_reasoning_budget_clone(src->rbudget);
    }
}

llama_token llama_sampling_last(common_sampler * ctx) {
    return ctx->prev.back();
}

std::string llama_sampling_prev_str(common_sampler * ctx_sampling, llama_context * ctx_main, int n) {
    const int size = ctx_sampling->prev.size();

    n = std::min(n, size);

    std::string result;

    for (int i = size - n; i < size; i++) {
        result += common_token_to_piece(ctx_main, ctx_sampling->prev[i]);
    }

    return result;
}

std::string llama_sampling_print(const common_params_sampling & params) {
    char result[1024];

    snprintf(result, sizeof(result),
            "\trepeat_last_n = %d, repeat_penalty = %.3f, frequency_penalty = %.3f, presence_penalty = %.3f\n"
            "\ttop_k = %d, tfs_z = %.3f, top_p = %.3f, min_p = %.3f, typical_p = %.3f, temp = %.3f\n"
            "\tmirostat = %d, mirostat_lr = %.3f, mirostat_ent = %.3f\n"
            "\txtc_probability = %.3f, xtc_threshold = %.3f, top_n_sigma = %.3f\n"
            "\tadaptive_target = %.2f, adaptive_decay = %.2f",
            params.penalty_last_n, params.penalty_repeat, params.penalty_freq, params.penalty_present,
            params.top_k, params.tfs_z, params.top_p, params.min_p, params.typical_p, params.temp,
            params.mirostat, params.mirostat_eta, params.mirostat_tau,
            params.xtc_probability, params.xtc_threshold, params.top_n_sigma,
            params.adaptive_target, params.adaptive_decay);

    return std::string(result);
}

std::string llama_sampling_order_print(const common_params_sampling & params) {
    std::string result = "CFG -> Penalties ";
    if (params.mirostat == 0) {
        for (auto sampler_type : params.samplers_sequence) {
            const auto sampler_type_name = llama_sampling_type_to_str(sampler_type);
            if (!sampler_type_name.empty()) {
                result += "-> " + sampler_type_name + " ";
            }
        }
    } else {
        result += "-> mirostat ";
    }

    return result;
}

std::string llama_sampling_type_to_str(llama_sampler_type sampler_type) {
    switch (sampler_type) {
        case llama_sampler_type::DRY:         return "dry";
        case llama_sampler_type::TOP_K:       return "top_k";
        case llama_sampler_type::TFS_Z:       return "tfs_z";
        case llama_sampler_type::TYPICAL_P:   return "typical_p";
        case llama_sampler_type::TOP_P:       return "top_p";
        case llama_sampler_type::MIN_P:       return "min_p";
        case llama_sampler_type::TEMPERATURE: return "temperature";
        case llama_sampler_type::XTC        : return "xtc";
        case llama_sampler_type::TOP_N_SIGMA: return "top_n_sigma";
        case llama_sampler_type::ADAPTIVE_P : return "adaptive_p";
        default : return "";
    }
}

std::vector<llama_sampler_type> llama_sampling_types_from_names(const std::vector<std::string> & names, bool allow_alt_names) {
    std::unordered_map<std::string, llama_sampler_type> sampler_canonical_name_map {
        {"dry",         llama_sampler_type::DRY},
        {"top_k",       llama_sampler_type::TOP_K},
        {"top_p",       llama_sampler_type::TOP_P},
        {"typical_p",   llama_sampler_type::TYPICAL_P},
        {"min_p",       llama_sampler_type::MIN_P},
        {"tfs_z",       llama_sampler_type::TFS_Z},
        {"xtc",         llama_sampler_type::XTC},
        {"top_n_sigma", llama_sampler_type::TOP_N_SIGMA},
        {"temperature", llama_sampler_type::TEMPERATURE},
        {"adaptive_p",  llama_sampler_type::ADAPTIVE_P},
    };

    // since samplers names are written multiple ways
    // make it ready for both system names and input names
    std::unordered_map<std::string, llama_sampler_type> sampler_alt_name_map {
        {"dry",         llama_sampler_type::DRY},
        {"top-k",       llama_sampler_type::TOP_K},
        {"top-p",       llama_sampler_type::TOP_P},
        {"nucleus",     llama_sampler_type::TOP_P},
        {"typical-p",   llama_sampler_type::TYPICAL_P},
        {"typical",     llama_sampler_type::TYPICAL_P},
        {"min-p",       llama_sampler_type::MIN_P},
        {"tfs-z",       llama_sampler_type::TFS_Z},
        {"tfs",         llama_sampler_type::TFS_Z},
        {"xtc",         llama_sampler_type::XTC},
        {"top-n-sigma", llama_sampler_type::TOP_N_SIGMA},
        {"temp",        llama_sampler_type::TEMPERATURE},
        {"adaptive-p",  llama_sampler_type::ADAPTIVE_P},
    };

    std::vector<llama_sampler_type> sampler_types;
    sampler_types.reserve(names.size());
    for (const auto & name : names)
    {
        auto sampler_item = sampler_canonical_name_map.find(name);
        if (sampler_item != sampler_canonical_name_map.end())
        {
            sampler_types.push_back(sampler_item->second);
        } else {
            if (allow_alt_names)
            {
                sampler_item = sampler_alt_name_map.find(name);
                if (sampler_item != sampler_alt_name_map.end())
                {
                    sampler_types.push_back(sampler_item->second);
                }
            }
        }
    }
    return sampler_types;
}

std::vector<llama_sampler_type> llama_sampling_types_from_chars(const std::string & names_string) {
    std::unordered_map<char, llama_sampler_type> sampler_name_map {
        {'d', llama_sampler_type::DRY},
        {'k', llama_sampler_type::TOP_K},
        {'p', llama_sampler_type::TOP_P},
        {'y', llama_sampler_type::TYPICAL_P},
        {'m', llama_sampler_type::MIN_P},
        {'f', llama_sampler_type::TFS_Z},
        {'x', llama_sampler_type::XTC},
        {'n', llama_sampler_type::TOP_N_SIGMA},
        {'t', llama_sampler_type::TEMPERATURE},
        {'w', llama_sampler_type::ADAPTIVE_P},
    };

    std::vector<llama_sampler_type> sampler_types;
    sampler_types.reserve(names_string.size());
    for (const auto & c : names_string) {
        const auto sampler_item = sampler_name_map.find(c);
        if (sampler_item != sampler_name_map.end()) {
            sampler_types.push_back(sampler_item->second);
        }
    }
    return sampler_types;
}

// no reasons to expose this function in header
static void sampler_queue(
    struct llama_context* ctx_main,
    const common_params_sampling& params,
    common_sampler * ctx_sampling,
    llama_token_data_array& cur_p,
    size_t   min_keep) {
    const float         temp = params.temp;
    const float         dynatemp_range = params.dynatemp_range;
    const float         dynatemp_exponent = params.dynatemp_exponent;
    const int32_t       top_k = params.top_k;
    const float         top_p = params.top_p;
    const float         min_p = params.min_p;
    const float         tfs_z = params.tfs_z;
    const float         typical_p = params.typical_p;
    const float         xtc_probability = params.xtc_probability;
    const float         xtc_threshold = params.xtc_threshold;
    const float         top_n_sigma = params.top_n_sigma;

    const std::vector<llama_sampler_type> & samplers_sequence = params.samplers_sequence;
    for (auto sampler_type : samplers_sequence) {
        switch (sampler_type) {
            case llama_sampler_type::DRY        : llama_sample_dry      (ctx_main, ctx_sampling->smpl, &cur_p); break;
            case llama_sampler_type::TOP_K      : llama_sample_top_k    (ctx_main, &cur_p, top_k,     min_keep); break;
            case llama_sampler_type::TFS_Z      : llama_sample_tail_free(ctx_main, &cur_p, tfs_z,     min_keep); break;
            case llama_sampler_type::TYPICAL_P  : llama_sample_typical  (ctx_main, &cur_p, typical_p, min_keep); break;
            case llama_sampler_type::TOP_P      : llama_sample_top_p    (ctx_main, &cur_p, top_p,     min_keep); break;
            case llama_sampler_type::MIN_P      : llama_sample_min_p    (ctx_main, &cur_p, min_p,     min_keep); break;
            case llama_sampler_type::XTC        : llama_sample_xtc      (ctx_main, &cur_p, xtc_probability, xtc_threshold, min_keep); break;
            case llama_sampler_type::TOP_N_SIGMA: llama_sample_top_n_sigma(ctx_main, &cur_p, top_n_sigma); break;
            case llama_sampler_type::DIST       : llama_sample_dist  (ctx_main, &cur_p); break;
            case llama_sampler_type::TEMPERATURE:
                if (dynatemp_range > 0) {
                    float dynatemp_min = std::max(0.0f, temp - dynatemp_range);
                    float dynatemp_max = std::max(0.0f, temp + dynatemp_range);
                    llama_sample_entropy(ctx_main, &cur_p, dynatemp_min, dynatemp_max, dynatemp_exponent);
                } else {
                    llama_sample_temp(ctx_main, &cur_p, temp);
                }
                break;
            default : break;
        }

    }
    if (ctx_sampling->adapt_p_ctx != nullptr) {
        // adaptive p should be put to the last, so we ignore the order in the sampler
        llama_sample_adaptive_p(ctx_main, &cur_p, ctx_sampling->adapt_p_ctx);
    }
}

static bool grammar_should_apply(struct common_sampler * gsmpl) {
    if (!gsmpl->grammar) {
        return false;
    }
    if (!gsmpl->rbudget) {
        return true;
    }
    if (gsmpl->params.grammar_lazy) {
        // if grammar is lazy, only apply when reasoning budget is not active
        const auto state = common_reasoning_budget_get_state(gsmpl->rbudget);
        return state == REASONING_BUDGET_IDLE || state == REASONING_BUDGET_DONE;
    }
    return true;
}

// the number of tokens at the end of the penalty tokens (the history or params.penalty_prompt_tokens) that are penalized
static int sampling_penalty_window_size(const struct common_sampler * ctx_sampling) {
    const common_params_sampling & params = ctx_sampling->params;
    const int32_t penalty_last_n = params.penalty_last_n < 0 ? params.n_prev : params.penalty_last_n;
    const auto  & tokens         = params.use_penalty_prompt_tokens ? params.penalty_prompt_tokens : ctx_sampling->prev;
    return std::min((int) tokens.size(), penalty_last_n);
}

static bool sampling_has_penalties(const common_params_sampling & params) {
    return params.penalty_repeat != 1.0f || params.penalty_freq != 0.0f || params.penalty_present != 0.0f;
}

// A temp == 0 pick is the argmax of the logit row, with the penalties applied to the tokens in their
// window, unless one of the steps below is active. They are all the steps of llama_sampling_prepare_impl()
// and llama_sampling_sample_impl() that, on such a call, change the logit row (params.logit_bias and the
// penalties apart) or the candidates, or leave the candidates to the caller. A new step of that kind has
// to be added here.
static bool llama_sampling_greedy_from_logits(
                  const struct common_sampler * ctx_sampling,
                  const struct llama_context * ctx_cfg,
                  int n_vocab,
                  bool grammar_first) {
    const common_params_sampling & params = ctx_sampling->params;

    if (params.temp != 0.0f) {
        return false; // temp < 0 returns the probabilities, temp > 0 runs mirostat or the sampler queue
    }
    if (ctx_cfg != nullptr) {
        return false; // guidance
    }
    if (ctx_sampling->elb_states.size() > ctx_sampling->elb_idx) {
        return false; // expiring biases (they also change params)
    }
    if (ctx_sampling->server_biases != nullptr) {
        return false; // server biases, added to the candidates
    }
    if (sampling_has_penalties(params) && sampling_penalty_window_size(ctx_sampling) >= n_vocab) {
        return false; // for a window that is not shorter than the vocabulary the candidates cost less than copies of its tokens
    }
    if (ctx_sampling->grammar != nullptr) {
        return false; // the grammar masks the candidates, or checks the pick and resamples
    }
    if (ctx_sampling->rbudget != nullptr &&
        common_reasoning_budget_get_state(ctx_sampling->rbudget) == REASONING_BUDGET_FORCING) {
        return false; // the reasoning budget masks the candidates while it forces its message
    }
    // the callers that read the candidates after the call: the token probabilities, and the
    // speculative paths that ask for the grammar first
    return params.n_probs == 0 && !grammar_first;
}

// k of the top_k that llama_sampling_sample_impl() applies first, or 0 if another step reads the candidates before it
static int32_t sampling_leading_top_k(const struct common_sampler * ctx_sampling) {
    const common_params_sampling & params = ctx_sampling->params;
    if (params.temp <= 0.0f || params.mirostat != 0 ||
        (params.adaptive_target >= 0.0f && ctx_sampling->adapt_p_ctx != nullptr)) {
        return 0;
    }
    if (ctx_sampling->elb_states.size() > ctx_sampling->elb_idx) {
        return 0; // an expiring bias can change dry_multiplier in params but not in the DRY sampler
    }
    if (common_reasoning_budget_get_state(ctx_sampling->rbudget) == REASONING_BUDGET_FORCING) {
        return 0;
    }
    for (const auto type : params.samplers_sequence) {
        if (type == llama_sampler_type::DRY && params.dry_multiplier == 0.0f) {
            continue;
        }
        if (type == llama_sampler_type::TOP_K && params.top_k > 0) {
            return std::max(params.top_k, params.min_keep);
        }
        return 0;
    }
    return 0;
}

// grammar check in logit order until the k best valid candidates are known; all of them on a tie
static void sampling_grammar_apply_top_k(
                  struct common_sampler * ctx_sampling,
                  struct llama_context * ctx_main,
                  llama_token_data_array & cur_p,
                  int32_t k) {
    const int32_t n = cur_p.size;
    std::vector<std::pair<float, int32_t>> order(n);
    for (int32_t i = 0; i < n; ++i) {
        order[i] = { cur_p.data[i].logit, i };
    }
    const auto greater = [](const std::pair<float, int32_t> & a, const std::pair<float, int32_t> & b) {
        return a.first > b.first;
    };

    std::vector<llama_token_data> chunk;
    std::vector<float> valid;
    int32_t n_done = 0;
    int32_t n_step = std::max(4*k, 64);
    while (n_done < n) {
        const int32_t end = std::min(n, n_done + n_step);
        std::nth_element(order.begin() + n_done, order.begin() + end, order.end(), greater);
        chunk.resize(end - n_done);
        for (int32_t j = n_done; j < end; ++j) {
            chunk[j - n_done] = cur_p.data[order[j].second];
        }
        llama_token_data_array chunk_p = { chunk.data(), chunk.size(), false };
        llama_grammar_apply(ctx_sampling->grammar, ctx_main, &chunk_p);
        for (int32_t j = n_done; j < end; ++j) {
            const float logit = chunk[j - n_done].logit;
            cur_p.data[order[j].second].logit = logit;
            if (logit != -INFINITY) {
                valid.push_back(logit);
            }
        }
        n_done = end;
        n_step *= 4;
        if (n_done == n || (int32_t) valid.size() < k) {
            continue;
        }
        const auto kth = valid.begin() + (k - 1);
        std::nth_element(valid.begin(), kth, valid.end(), [](float a, float b) { return a > b; });
        std::sort(valid.begin(), kth, [](float a, float b) { return a > b; });
        bool unique = *kth > order[n_done].first;
        for (auto it = valid.begin(); unique && it != kth; ++it) {
            unique = *it > *(it + 1);
        }
        for (auto it = kth + 1; unique && it != valid.end(); ++it) {
            unique = *it < *kth;
        }
        if (unique) {
            return;
        }
        n_step = n;
    }
}

// temp == 0 with repetition penalties, or temp > 0 with a leading top_k: the logit row is enough
static bool llama_sampling_from_logits(
                  const struct common_sampler * ctx_sampling,
                  const struct llama_context * ctx_cfg,
                  bool grammar_first,
                  int n_vocab,
                  int32_t & top_k) {
    const common_params_sampling & params = ctx_sampling->params;
    if (ctx_cfg != nullptr || ctx_sampling->server_biases != nullptr || ctx_sampling->grammar != nullptr ||
        params.n_probs != 0 || grammar_first) {
        return false;
    }
    if (params.temp == 0.0f) {
        top_k = 0;
        return ctx_sampling->elb_states.size() <= ctx_sampling->elb_idx &&
            common_reasoning_budget_get_state(ctx_sampling->rbudget) != REASONING_BUDGET_FORCING;
    }
    top_k = sampling_leading_top_k(ctx_sampling);
    return top_k > 0 && top_k <= 1024 && top_k < n_vocab;
}

#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
__attribute__((target("avx2")))
static int sampling_gt_mask_avx2(const float * x, float thr) {
    return _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(x), _mm256_set1_ps(thr), _CMP_GT_OQ));
}
__attribute__((target("avx2")))
static int sampling_count_ge_avx2(const float * x, int n, float thr) {
    const __m256 t = _mm256_set1_ps(thr);
    int c = 0, i = 0;
    for (; i + 8 <= n; i += 8) {
        c += __builtin_popcount(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(x + i), t, _CMP_GE_OQ)));
    }
    for (; i < n; ++i) {
        c += x[i] >= thr;
    }
    return c;
}
static const bool sampling_has_avx2 = __builtin_cpu_supports("avx2");
#else
static int sampling_gt_mask_avx2(const float *, float) { return 0; }
static int sampling_count_ge_avx2(const float *, int, float) { return 0; }
static const bool sampling_has_avx2 = false;
#endif

// The k largest logits in descending order; false if equal values make the set or its order ambiguous
static bool sampling_top_k_from_logits(const float * x, int n, int k, std::vector<std::pair<float, int>> & heap) {
    heap.clear();
    if (k <= 0 || k >= n) {
        return false;
    }
    auto cmp = [](const std::pair<float, int> & a, const std::pair<float, int> & b) { return a.first > b.first; };
    for (int i = 0; i < k; ++i) {
        heap.push_back({ x[i], i });
    }
    std::make_heap(heap.begin(), heap.end(), cmp);
    float thr = heap.front().first;
    auto offer = [&](int i) {
        if (x[i] > thr) {
            std::pop_heap(heap.begin(), heap.end(), cmp);
            heap.back() = { x[i], i };
            std::push_heap(heap.begin(), heap.end(), cmp);
            thr = heap.front().first;
        }
    };
    int i = k;
    if (sampling_has_avx2) {
        for (; i < n && (i & 7); ++i) {
            offer(i);
        }
        for (; i + 8 <= n; i += 8) {
            for (int m = sampling_gt_mask_avx2(x + i, thr); m; m &= m - 1) {
                offer(i + __builtin_ctz(m));
            }
        }
    }
    for (; i < n; ++i) {
        offer(i);
    }
    std::sort(heap.begin(), heap.end(), cmp);
    for (int j = 1; j < k; ++j) {
        if (!(heap[j - 1].first > heap[j].first)) {
            return false;
        }
    }
    const float kth = heap[k - 1].first;
    if (!std::isfinite(kth)) {
        return false;
    }
    int cnt = 0;
    if (sampling_has_avx2) {
        cnt = sampling_count_ge_avx2(x, n, kth);
    } else {
        for (int j = 0; j < n; ++j) {
            cnt += x[j] >= kth;
        }
    }
    return cnt == k;
}

// Penalizes the window tokens in the logit row; `saved` gets the original values, to restore in reverse order
static void sampling_penalize_logits(struct common_sampler * ctx_sampling, struct llama_context * ctx_main,
        float * logits, int n_vocab, std::vector<std::pair<llama_token, float>> & saved) {
    const common_params_sampling & params = ctx_sampling->params;
    if (params.penalty_repeat == 1.0f && params.penalty_freq == 0.0f && params.penalty_present == 0.0f) {
        return;
    }
    const auto & penalty_tokens = params.use_penalty_prompt_tokens ? params.penalty_prompt_tokens : ctx_sampling->prev;
    const int32_t penalty_last_n = params.penalty_last_n < 0 ? params.n_prev : params.penalty_last_n;
    const int n_used = std::min((int) penalty_tokens.size(), penalty_last_n);
    if (n_used <= 0) {
        return;
    }
    const llama_token * last_tokens = penalty_tokens.data() + penalty_tokens.size() - n_used;
    auto & pen = ctx_sampling->fast_pen;
    pen.clear();
    for (int i = 0; i < n_used; ++i) {
        if (last_tokens[i] >= 0 && last_tokens[i] < n_vocab) {
            pen.push_back(llama_token_data{ last_tokens[i], logits[last_tokens[i]], 0.0f });
        }
    }
    llama_token_data_array pen_p = { pen.data(), pen.size(), false };
    llama_sample_repetition_penalties(ctx_main, &pen_p, last_tokens, n_used,
            params.penalty_repeat, params.penalty_freq, params.penalty_present);
    const llama_token nl_token = params.penalize_nl ? LLAMA_TOKEN_NULL : llama_token_nl(llama_get_model(ctx_main));
    for (const auto & td : pen) {
        if (td.id != nl_token) {
            saved.push_back({ td.id, logits[td.id] });
            logits[td.id] = td.logit;
        }
    }
}

// Returns false, with the logit row as it was, if the full path has to run
static bool llama_sampling_sample_from_logits(
                  struct common_sampler * ctx_sampling,
                  struct llama_context * ctx_main,
                  const int idx,
                  int32_t top_k,
                  llama_token & id) {
    const common_params_sampling & params = ctx_sampling->params;
    const int n_vocab = llama_n_vocab(llama_get_model(ctx_main));
    float * logits = llama_get_logits_ith(ctx_main, idx);

    // the logit bias stays in the row, as in llama_sampling_prepare_impl()
    auto & saved = ctx_sampling->fast_saved;
    saved.clear();
    for (auto it = params.logit_bias.begin(); it != params.logit_bias.end(); it++) {
        saved.push_back({ it->first, logits[it->first] });
        logits[it->first] += it->second;
    }
    const size_t n_bias = saved.size();
    sampling_penalize_logits(ctx_sampling, ctx_main, logits, n_vocab, saved);
    auto restore = [&](size_t keep) {
        for (size_t j = saved.size(); j-- > keep; ) {
            logits[saved[j].first] = saved[j].second;
        }
        saved.resize(keep);
    };

    auto & cur = ctx_sampling->cur;
    if (top_k == 0) {
        id = llama_sample_token_greedy_logits(ctx_main, logits, n_vocab);
        cur.assign(1, llama_token_data{ id, logits[id], 0.0f });
        restore(n_bias);
        ctx_sampling->cur_p = { cur.data(), cur.size(), false };
        ctx_sampling->n_valid = 0;
        return true;
    }

    auto & top = ctx_sampling->fast_top;
    if (!sampling_top_k_from_logits(logits, n_vocab, top_k, top)) {
        restore(0);
        return false;
    }
    cur.resize(top.size());
    for (size_t j = 0; j < top.size(); ++j) {
        cur[j] = llama_token_data{ top[j].second, top[j].first, 0.0f };
    }
    restore(n_bias);
    ctx_sampling->cur_p = { cur.data(), cur.size(), false };
    llama_token_data_array & cur_p = ctx_sampling->cur_p;
    sampler_queue(ctx_main, params, ctx_sampling, cur_p, std::max(1, params.min_keep));
    id = llama_sample_token_with_rng(ctx_main, &cur_p, ctx_sampling->rng);
    ctx_sampling->n_valid = cur_p.size;
    return true;
}

static llama_token_data_array llama_sampling_prepare_impl(
                  struct common_sampler * ctx_sampling,
                  struct llama_context * ctx_main,
                  struct llama_context * ctx_cfg,
                  const int idx,
                  bool grammar_first,
                  std::vector<float> * original_logits,
                  bool for_sampling);

// the tokens in the penalty window (one entry for each occurrence) with their logits after the penalties
static std::vector<llama_token_data> sampling_penalty_window(
                  const struct common_sampler * ctx_sampling,
                  struct llama_context * ctx_main,
                  const float * logits) {
    const common_params_sampling & params = ctx_sampling->params;

    std::vector<llama_token_data> window;
    const int n_tokens = sampling_has_penalties(params) ? sampling_penalty_window_size(ctx_sampling) : 0;
    if (n_tokens <= 0) {
        return window;
    }

    const int32_t n_vocab = llama_n_vocab(llama_get_model(ctx_main));
    const auto  & tokens  = params.use_penalty_prompt_tokens ? params.penalty_prompt_tokens : ctx_sampling->prev;

    const llama_token * last_tokens = tokens.data() + tokens.size() - n_tokens;
    window.reserve(n_tokens);
    for (int i = 0; i < n_tokens; ++i) {
        const llama_token id = last_tokens[i];
        if (id >= 0 && id < n_vocab) {
            window.push_back(llama_token_data{id, logits[id], 0.0f});
        }
    }
    llama_token_data_array window_p = { window.data(), window.size(), false };
    llama_sample_repetition_penalties(ctx_main, &window_p, last_tokens, n_tokens,
            params.penalty_repeat, params.penalty_freq, params.penalty_present);

    if (!params.penalize_nl) {
        const llama_token nl_token = llama_token_nl(llama_get_model(ctx_main));
        for (auto & td : window) {
            if (td.id == nl_token) {
                td.logit = logits[nl_token];
            }
        }
    }
    return window;
}

static llama_token llama_sampling_sample_impl(
                  struct common_sampler * ctx_sampling,
                  struct llama_context * ctx_main,
                  struct llama_context * ctx_cfg,
                  const int idx,
                  bool grammar_first) {
    const common_params_sampling & params = ctx_sampling->params;

    const int n_vocab = llama_n_vocab(llama_get_model(ctx_main));
    if (llama_sampling_greedy_from_logits(ctx_sampling, ctx_cfg, n_vocab, grammar_first)) {
        // the logit bias is added in place, as llama_sampling_prepare_impl() does it; the
        // n_vocab candidates are not built
        float * logits = llama_get_logits_ith(ctx_main, idx);
        for (auto it = params.logit_bias.begin(); it != params.logit_bias.end(); it++) {
            logits[it->first] += it->second;
        }

        // the penalties change only the logits of the tokens in their window: put them in the row for the pick
        const std::vector<llama_token_data> window = sampling_penalty_window(ctx_sampling, ctx_main, logits);
        std::vector<float> saved(window.size());
        for (size_t i = 0; i < window.size(); ++i) {
            saved[i] = logits[window[i].id];
        }
        for (const auto & td : window) {
            logits[td.id] = td.logit;
        }
        const llama_token id = llama_sample_token_greedy_logits(ctx_main, logits, n_vocab);

        // leave the pick as the only candidate, not the candidates of an earlier call
        ctx_sampling->cur.assign(1, llama_token_data{id, logits[id], 0.0f});
        ctx_sampling->cur_p = { ctx_sampling->cur.data(), ctx_sampling->cur.size(), false };
        ctx_sampling->n_valid = 0; // no probabilities, as on the path below

        // the row is read again when the token is sampled again or its probabilities are requested
        for (size_t i = 0; i < window.size(); ++i) {
            logits[window[i].id] = saved[i];
        }

        return id;
    }

    int32_t top_k = 0;
    if (llama_sampling_from_logits(ctx_sampling, ctx_cfg, grammar_first, llama_n_vocab(llama_get_model(ctx_main)), top_k)) {
        llama_token id = 0;
        if (llama_sampling_sample_from_logits(ctx_sampling, ctx_main, idx, top_k, id)) {
            return id;
        }
    }

    std::vector<float> original_logits;
    llama_sampling_prepare_impl(ctx_sampling, ctx_main, ctx_cfg, idx, grammar_first, &original_logits, /* for_sampling= */ true);

    // read after llama_sampling_prepare_impl(): an expiring sampling-parameter bias changes params there, and
    // sampler_queue() reads params after it too
    const float   temp            = params.temp;
    const int     mirostat        = params.mirostat;
    const float   mirostat_tau    = params.mirostat_tau;
    const float   mirostat_eta    = params.mirostat_eta;
    const float   adaptive_target = params.adaptive_target;
    llama_token_data_array & cur_p = ctx_sampling->cur_p;
    if (ctx_sampling->grammar != NULL && !grammar_first) {
        GGML_ASSERT(!original_logits.empty());
    }
    auto & rbudget = ctx_sampling->rbudget;

    llama_token id = 0;
    float * logits = llama_get_logits_ith(ctx_main, idx);
    // apply reasoning budget first
    common_reasoning_budget_apply(rbudget, &cur_p);

    // llama_sampler_apply
    if (temp < 0.0) {
        // greedy sampling, with probs
        llama_sample_softmax(ctx_main, &cur_p);
        id = cur_p.data[0].id;
    } else if (temp == 0.0) {
        // greedy sampling, no probs
        id = llama_sample_token_greedy(ctx_main, &cur_p);
    } else {
        if (mirostat == 1) {
            const int mirostat_m = 100;
            llama_sample_temp(ctx_main, &cur_p, temp);
            id = llama_sample_token_mirostat(ctx_main, &cur_p, mirostat_tau, mirostat_eta, mirostat_m, &ctx_sampling->mirostat_mu);
        } else if (mirostat == 2) {
            llama_sample_temp(ctx_main, &cur_p, temp);
            id = llama_sample_token_mirostat_v2(ctx_main, &cur_p, mirostat_tau, mirostat_eta, &ctx_sampling->mirostat_mu);
        } else if (adaptive_target >= 0.0f && ctx_sampling->adapt_p_ctx!=nullptr) {
            // adaptive p sampling
            llama_prep_adaptive_p(ctx_main, &cur_p, ctx_sampling->adapt_p_ctx);
            sampler_queue(ctx_main, params, ctx_sampling, cur_p, std::max(1, params.min_keep));
            id = llama_sample_token_adaptive_p(ctx_main, &cur_p, ctx_sampling->adapt_p_ctx, ctx_sampling->rng);
        } else {
            // temperature sampling
            size_t min_keep = std::max(1, params.min_keep);

            sampler_queue(ctx_main, params,ctx_sampling, cur_p, min_keep);
            id = llama_sample_token_with_rng(ctx_main, &cur_p, ctx_sampling->rng);

        }
    }

    ctx_sampling->n_valid = temp == 0.0f ? 0 : cur_p.size;

    if (grammar_first || !grammar_should_apply(ctx_sampling)) {
        return id;
    }

    if (ctx_sampling->grammar != NULL && !grammar_first && grammar_should_apply(ctx_sampling)) {
        // Get a pointer to the logits
        float * logits = llama_get_logits_ith(ctx_main, idx);

        // Create an array with a single token data element for the sampled id
        llama_token_data single_token_data = {id, logits[id], 0.0f};
        llama_token_data_array single_token_data_array = { &single_token_data, 1, false };

        // Apply grammar constraints to the single token
        llama_grammar_apply(ctx_sampling->grammar, ctx_main, &single_token_data_array);

        // Check if the token is valid according to the grammar by seeing if its logit has been set to -INFINITY
        bool is_valid = single_token_data_array.data[0].logit != -INFINITY;

        // If the token is not valid according to the grammar, perform resampling
        if (!is_valid) {
            LOG("Resampling because token %d: '%s' does not meet grammar rules\n", id, common_token_to_piece(ctx_main, id).c_str());

            // Restore logits from the copy
            std::copy(original_logits.begin(), original_logits.end(), logits);

            return llama_sampling_sample_impl(ctx_sampling, ctx_main, ctx_cfg, idx, /* is_resampling= */ true);
        }
    }

    return id;
}

static llama_token_data_array llama_sampling_prepare_impl(
                  struct common_sampler * ctx_sampling,
                  struct llama_context * ctx_main,
                  struct llama_context * ctx_cfg,
                  const int idx,
                  bool grammar_first,
                  std::vector<float> * original_logits,
                  bool for_sampling) {
    const common_params_sampling & params = ctx_sampling->params;

    const int n_vocab = llama_n_vocab(llama_get_model(ctx_main));

    const float   penalty_repeat  = params.penalty_repeat;
    const float   penalty_freq    = params.penalty_freq;
    const float   penalty_present = params.penalty_present;

    const bool    penalize_nl     = params.penalize_nl;

    // an expiring bias can change the penalties in params below: that takes effect from the next token on
    const bool    no_penalty               = !sampling_has_penalties(params);
    const int     penalty_tokens_used_size = sampling_penalty_window_size(ctx_sampling);

    auto & prev = ctx_sampling->prev;
    auto & cur  = ctx_sampling->cur;

    // Get a pointer to the logits
    float * logits = llama_get_logits_ith(ctx_main, idx);

    if (ctx_sampling->grammar != NULL && !grammar_first) {
        GGML_ASSERT(original_logits != NULL);
        // Only make a copy of the original logits if we are not applying grammar checks, not sure if I actually have to do this.
        *original_logits = {logits, logits + n_vocab};
    }

    // apply params.logit_bias map
    for (auto it = params.logit_bias.begin(); it != params.logit_bias.end(); it++) {
        logits[it->first] += it->second;
    }

    if (ctx_cfg) {
        float * logits_guidance = llama_get_logits_ith(ctx_cfg, idx);
        llama_sample_apply_guidance(ctx_main, logits, logits_guidance, params.cfg_scale);
    }

    if (ctx_sampling->elb_states.size() > ctx_sampling->elb_idx) {
        common_expiring_logit_bias_apply(ctx_sampling, logits);
    }

    cur.resize(n_vocab);

    if ((ctx_sampling->server_biases != nullptr) && (ctx_sampling->server_biases->size() == n_vocab)) {
        for (llama_token token_id = 0; token_id < n_vocab; token_id++) {
            cur[token_id] = llama_token_data{token_id, logits[token_id] + ctx_sampling->server_biases->at(token_id), 0.0f};
        }
    } else {
        for (llama_token token_id = 0; token_id < n_vocab; token_id++) {
            cur[token_id] = llama_token_data{token_id, logits[token_id], 0.0f};
        }
    }

    ctx_sampling->cur_p = { cur.data(), cur.size(), false };

    llama_token_data_array & cur_p = ctx_sampling->cur_p;

    // apply penalties
    const auto& penalty_tokens = params.use_penalty_prompt_tokens ? params.penalty_prompt_tokens : prev;
    if (penalty_tokens_used_size) {
        // llama_token_nl() can legitimately return LLAMA_TOKEN_NULL (-1). Some vocabs (e.g. Falcon3's
        // BPE tokenizer) tokenize "\n" to zero tokens, and the loader's fallback
        // (llama-vocab.cpp, linefeed_id = special_pad_id) runs before LLM_KV_TOKENIZER_PAD_ID is read
        // from the GGUF, so it copies the BPE default, which is itself LLAMA_TOKEN_NULL. Reading
        // logits[-1] is then an out-of-bounds access one float before the current position's logit
        // row, which segfaults when that address happens to be unmapped.
        const llama_token nl_token = llama_token_nl(llama_get_model(ctx_main));
        const float nl_logit = nl_token != LLAMA_TOKEN_NULL ? logits[nl_token] : 0.0f;

        // cur_p holds token i at index i, and only the tokens in the window can be penalized:
        // penalize copies of their entries and write them back, instead of looking up every
        // token of the vocabulary. With neutral penalties (the call returns at once) or a window
        // that is not shorter than the vocabulary, the plain call does no more work than that.
        const llama_token * last_tokens = penalty_tokens.data() + penalty_tokens.size() - penalty_tokens_used_size;
        if (no_penalty || penalty_tokens_used_size >= n_vocab) {
            llama_sample_repetition_penalties(ctx_main, &cur_p, last_tokens, penalty_tokens_used_size,
                    penalty_repeat, penalty_freq, penalty_present);
        } else {
            std::vector<llama_token_data> pen;
            pen.reserve(penalty_tokens_used_size);
            for (int i = 0; i < penalty_tokens_used_size; ++i) {
                if (last_tokens[i] >= 0 && last_tokens[i] < n_vocab) {
                    pen.push_back(cur_p.data[last_tokens[i]]);
                }
            }
            llama_token_data_array pen_p = { pen.data(), pen.size(), false };
            llama_sample_repetition_penalties(ctx_main, &pen_p, last_tokens, penalty_tokens_used_size,
                    penalty_repeat, penalty_freq, penalty_present);
            for (const auto & td : pen) {
                cur_p.data[td.id] = td;
            }
        }

        if (!penalize_nl && nl_token != LLAMA_TOKEN_NULL) {
            for (size_t idx = 0; idx < cur_p.size; idx++) {
                if (cur_p.data[idx].id == nl_token) {
                    cur_p.data[idx].logit = nl_logit;
                    break;
                }
            }
        }
    }

    // apply grammar checks before sampling logic
    if (grammar_first && ctx_sampling->grammar != NULL) {
        const int32_t k = for_sampling && !ctx_sampling->grammar->awaiting_trigger ? sampling_leading_top_k(ctx_sampling) : 0;
        if (k > 0 && k < (int32_t) cur_p.size) {
            sampling_grammar_apply_top_k(ctx_sampling, ctx_main, cur_p, k);
        } else {
            llama_grammar_apply(ctx_sampling->grammar, ctx_main, &cur_p);
        }
    }

    return cur_p;
}

llama_token common_sampler_sample_legacy(
                  struct common_sampler * ctx_sampling,
                  struct llama_context * ctx_main,
                  struct llama_context * ctx_cfg,
                  const int idx) {
    // Call the implementation function with is_resampling set to false by default
    return llama_sampling_sample_impl(ctx_sampling, ctx_main, ctx_cfg, idx, /* is_resampling= */ false);
}

llama_token common_sampler_sample(
    struct common_sampler * ctx_sampling,
    struct llama_context * ctx_main,
    const int idx,
    bool grammar_first) {
    // Call the implementation function with is_resampling set to false by default
    return llama_sampling_sample_impl(ctx_sampling, ctx_main, nullptr, idx, /* is_resampling= */ grammar_first);
}

llama_token_data_array llama_sampling_prepare(
                  struct common_sampler * ctx_sampling,
                  struct llama_context * ctx_main,
                  struct llama_context * ctx_cfg,
                  const int idx,
                  bool grammar_first,
                  std::vector<float> * original_logits) {
    return llama_sampling_prepare_impl(ctx_sampling,ctx_main, ctx_cfg, idx, grammar_first, original_logits, /* for_sampling= */ false);
}

void common_sampler_accept(
        struct common_sampler * ctx_sampling,
        struct llama_context * ctx_main,
        llama_token token,
        bool is_generated) {
    if (ctx_sampling->params.n_prev > 0) {
        if (ctx_sampling->prev.size() >= static_cast<size_t>(ctx_sampling->params.n_prev)) {
            ctx_sampling->prev.erase(ctx_sampling->prev.begin());
        }
        ctx_sampling->prev.push_back(token);
    }

    // grammar_should_apply() checks the reasoning budget state, so calculate this before we accept
    const auto accept_grammar = is_generated && grammar_should_apply(ctx_sampling);
    if (ctx_sampling->rbudget && is_generated) {
        common_reasoning_budget_accept(ctx_sampling->rbudget, token);
    }

    if (ctx_sampling->grammar && accept_grammar) {
        llama_grammar_accept_token(ctx_sampling->grammar, ctx_main, token);
    }
    if (ctx_sampling->smpl) {
        llama_sampler_dry_accept(ctx_sampling->smpl, token);
    }

    if (ctx_sampling->is_decoding) {
        ctx_sampling->playing_text += common_token_to_piece(ctx_main, token, true);

        common_expiring_logit_bias_accept(ctx_sampling, ctx_main);
    }
}

llama_token_data_array * common_sampler_get_candidates(struct common_sampler * gsmpl, bool do_sort) {
    auto * res = &gsmpl->cur_p;

    if (do_sort && !res->sorted) {
        // remember the selected token before sorting
        const llama_token id = res->data[res->selected].id;

        std::sort(res->data, res->data + res->size, [](const llama_token_data & a, const llama_token_data & b) {
            return a.p > b.p || (a.p == b.p && a.logit > b.logit);
            });

        // restore the selected token after sorting
        for (size_t i = 0; i < res->size; ++i) {
            if (res->data[i].id == id) {
                res->selected = i;
                break;
            }
        }

        res->sorted = true;
    }

    return res;
}

std::vector<llama_token> llama_sampling_sample_and_accept_n(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<llama_token> & draft) {
    std::vector<int> idxs(draft.size() + 1);
    for (size_t i = 0; i < idxs.size(); ++i) {
        idxs[i] = i;
    }

    return common_sampler_sample_and_accept_n(gsmpl, ctx, idxs, draft);
}

inline void update_logit_bias(struct common_sampler * gsmpl, positional_ban_set * positional_ban, size_t i) {
    if (!positional_ban) {
        return;
    }
    auto & logit_bias = positional_ban->tokens;
    auto it = logit_bias.find(i);
    if (it != logit_bias.end()) {
        for (llama_token tok : it->second) {
            gsmpl->params.logit_bias[tok] += positional_ban->bias;
        }
    }
}

std::vector<llama_token> common_sampler_sample_and_accept_n(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const std::vector<llama_token> & draft, bool grammar_first, positional_ban_set * positional_ban) {
    GGML_ASSERT(idxs.size() == draft.size() + 1 && "idxs.size() must be draft.size() + 1");

    std::vector<llama_token> result;
    result.reserve(idxs.size());
    auto old_bias = gsmpl->params.logit_bias;
    size_t i = 0;
    for (; i < draft.size(); i++) {
        update_logit_bias(gsmpl, positional_ban, i);
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);
        common_sampler_accept(gsmpl, ctx, id, true);
        if (positional_ban) {
            gsmpl->params.logit_bias = old_bias;
        }
        result.push_back(id);

        if (draft[i] != id) {
            break;
        }
    }

    if (i == draft.size()) {
        update_logit_bias(gsmpl, positional_ban, i);
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        common_sampler_accept(gsmpl, ctx, id, true);
        if (positional_ban) {
            gsmpl->params.logit_bias = old_bias;
        }
        result.push_back(id);
    }

    return result;

}

// same distribution as plain decode: the grammar goes first only when the token sampled without it is invalid
static llama_token sampling_sample_verify_row(struct common_sampler * gsmpl, struct llama_context * ctx, int idx) {
    if (!grammar_should_apply(gsmpl)) {
        return common_sampler_sample(gsmpl, ctx, idx, false);
    }

    float * logits = llama_get_logits_ith(ctx, idx);
    const std::vector<float> original_logits(logits, logits + llama_n_vocab(llama_get_model(ctx)));

    llama_grammar * grammar = gsmpl->grammar;
    gsmpl->grammar = nullptr;
    const llama_token id = common_sampler_sample(gsmpl, ctx, idx, false);
    gsmpl->grammar = grammar;

    auto & cur_p = gsmpl->cur_p;
    std::vector<llama_token_data> checked(cur_p.data, cur_p.data + cur_p.size);
    llama_token_data_array checked_p = { checked.data(), checked.size(), false };
    llama_grammar_apply(grammar, ctx, &checked_p);

    bool id_valid = false;
    float p_valid = 0.0f;
    int32_t n_valid = 0;
    for (int32_t j = 0; j < (int32_t) cur_p.size; ++j) {
        if (checked[j].logit == -INFINITY) {
            continue;
        }
        id_valid = id_valid || cur_p.data[j].id == id;
        p_valid += cur_p.data[j].p;
        cur_p.data[n_valid++] = cur_p.data[j];
    }
    if (!id_valid) {
        std::copy(original_logits.begin(), original_logits.end(), logits);
        return common_sampler_sample(gsmpl, ctx, idx, true);
    }

    cur_p.size = n_valid;
    for (int32_t j = 0; j < n_valid; ++j) {
        cur_p.data[j].p /= p_valid;
    }
    return id;
}

std::vector<llama_token> common_sampler_sample_and_accept_n(
        struct common_sampler * gsmpl,
        struct llama_context * ctx,
        const std::vector<int> & idxs,
        const std::vector<llama_token> & draft,
        const std::vector<common_speculative_token_dist> & dists,
        bool grammar_first, positional_ban_set * positional_ban) {
    GGML_ASSERT(idxs.size() == draft.size() + 1);
    GGML_ASSERT(dists.size() == draft.size());

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
    const auto emit = [&](llama_token id) {
        gsmpl->playing_text += common_token_to_piece(ctx, id, true);
        common_sampler_accept(gsmpl, ctx, id, true);
        result.push_back(id);
    };
    auto old_bias = gsmpl->params.logit_bias;
    size_t i = 0;
    for (; i < draft.size(); ++i) {
        update_logit_bias(gsmpl, positional_ban, i);
        const llama_token fallback = sampling_sample_verify_row(gsmpl, ctx, idxs[i]);
        const auto & q = dists[i];
        GGML_ASSERT(q.ids.size() == q.probs.size());

        std::unordered_map<llama_token, float> q_probs;
        q_probs.reserve(q.ids.size());
        for (size_t j = 0; j < q.ids.size(); ++j) {
            q_probs[q.ids[j]] += q.probs[j];
        }
        const auto q_prob = [&q_probs](llama_token id) {
            const auto it = q_probs.find(id);
            return it == q_probs.end() ? 0.0f : it->second;
        };

        const auto * p = common_sampler_get_candidates(gsmpl, false);
        if (positional_ban) {
            gsmpl->params.logit_bias = old_bias;
        }
        float p_draft = 0.0f;
        for (size_t j = 0; j < p->size; ++j) {
            if (p->data[j].id == draft[i]) {
                p_draft = p->data[j].p;
                break;
            }
        }

        const float q_draft = q_prob(draft[i]);
        if (q_draft > 0.0f && uniform(gsmpl->speculative_rng) * q_draft <= p_draft) {
            emit(draft[i]);
            continue;
        }

        std::vector<float> residual(p->size);
        float residual_sum = 0.0f;
        for (size_t j = 0; j < p->size; ++j) {
            residual[j] = std::max(0.0f, p->data[j].p - q_prob(p->data[j].id));
            residual_sum += residual[j];
        }

        llama_token id = fallback;
        if (residual_sum > 0.0f) {
            std::discrete_distribution<size_t> sample(residual.begin(), residual.end());
            id = p->data[sample(gsmpl->speculative_rng)].id;
        }
        emit(id);
        break;
    }

    if (i == draft.size()) {
        update_logit_bias(gsmpl, positional_ban, i);
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);
        if (positional_ban) {
            gsmpl->params.logit_bias = old_bias;
        }
        emit(id);
    }

    return result;
}

static void elb_print(common_params_sampling& sparams, const common_params_sampling::elb_param::elb_entry& entry) {
    #undef X
    #define X(T, MEMBER, DV, PRECAST) #MEMBER,
    static const std::vector<std::string> names = { X_COMMON_PARAMS_SAMPLING };
    #undef X
    #define X(T, MEMBER, DV, PRECAST) if (std::abs(entry.addsubs[SPARAMS_ ## MEMBER ## _ENUM]) > 0.0f) \
    { LLAMA_LOG_DEBUG("%s: %s = %f\n", __func__, names[SPARAMS_ ## MEMBER ## _ENUM].c_str(), float(A_DOT_B(sparams, MEMBER))); }
    X_COMMON_PARAMS_SAMPLING
}

static void elb_add(common_params_sampling& sparams, const common_params_sampling::elb_param::elb_entry& entry) {
    #undef X
    #define X(T, MEMBER, _, PRECAST) A_DOT_B(sparams, MEMBER) += static_cast<T>(PRECAST(entry.addsubs[SPARAMS_ ## MEMBER ## _ENUM]));
    X_COMMON_PARAMS_SAMPLING
}

static void elb_sub(common_params_sampling& sparams, const common_params_sampling::elb_param::elb_entry& entry) {
    #undef X
    #define X(T, MEMBER, _, PRECAST) A_DOT_B(sparams, MEMBER) -= static_cast<T>(PRECAST(entry.addsubs[SPARAMS_ ## MEMBER ## _ENUM]));
    X_COMMON_PARAMS_SAMPLING
}

void common_expiring_logit_bias_apply(struct common_sampler* ctx_sampling, float* logits) {
    const auto& elb = ctx_sampling->elb_states[ctx_sampling->elb_idx];

    auto index_first_inactive = [&elb](auto& tokens) {
        return std::distance(
            tokens.begin(),
            std::upper_bound(tokens.begin(), tokens.end(), NULL, [&elb](const auto& _, const auto& token) {
                return elb.countup > token.duration;
            })
        );
    };

    auto& search_window = ctx_sampling->scratch;
    string_assign_append(search_window,
        ctx_sampling->generated_text,
        ctx_sampling->playing_text,
        std::max(0, SSIZE(ctx_sampling->generated_text) + SSIZE(ctx_sampling->playing_text) - elb.max_cond_len));

    if (!search_window.empty() && !elb.other_tokens.empty() && (elb.other_tokens.front().duration > elb.countup)) {
        const auto ifi = index_first_inactive(elb.other_tokens);
        for (size_t j = 0; j < ifi; ++j) {
            const auto& [id, bias, _, cond] = elb.other_tokens[j];
            if (string_ends_with(search_window, cond)) {
                // LLAMA_LOG_DEBUG("%s[%d]: %d\n", __func__, __LINE__, id);
                logits[id] += bias;
            }
        }
    }

    if (!elb.first_tokens.empty() && (elb.first_tokens.front().duration > elb.countup)) {
        const auto ifi = index_first_inactive(elb.first_tokens);
        if (search_window.empty()) {
            // empty case here
            for (size_t j = 0; j < ifi; ++j) {
                // LLAMA_LOG_DEBUG("%s[%d]: %d\n", __func__, __LINE__, elb.first_tokens[j].id);
                logits[elb.first_tokens[j].id] += elb.first_tokens[j].bias;
            }
        } else {
            for (size_t j = 0; j < ifi; ++j) {
                const auto& [id, bias, _, cond] = elb.first_tokens[j];
                // no bias if seen (probably too late)
                if (!string_ends_with(search_window, cond)) {
                    // LLAMA_LOG_DEBUG("%s[%d]: %d\n", __func__, __LINE__, id);
                    logits[id] += bias;
                }
            }
        }
    }

    // expiring sparam bias
    for (auto& entry: ctx_sampling->params.elb_params[ctx_sampling->elb_idx].entries) {
        if (!entry.biases.empty()) {
            continue;   // next entry
        }

        const auto& keywords = entry.phrases;
        for (size_t j = 0; j < keywords.size(); ++j) {
            const auto& phrase = keywords[j];
            if (phrase.empty()) {
                // duration bound only
                if (elb.countup == 0) {
                    LLAMA_LOG_DEBUG("%s: before add\n", __func__);
                    elb_print(ctx_sampling->params, entry);

                    elb_add(ctx_sampling->params, entry);
                    entry.addflags[j] = true;

                    LLAMA_LOG_DEBUG("%s: after add\n", __func__);
                    elb_print(ctx_sampling->params, entry);
                } else if (elb.countup == entry.duration) {
                    LLAMA_LOG_DEBUG("%s: before sub\n", __func__);
                    elb_print(ctx_sampling->params, entry);

                    elb_sub(ctx_sampling->params, entry);
                    entry.addflags[j] = false;

                    LLAMA_LOG_DEBUG("%s: after sub\n", __func__);
                    elb_print(ctx_sampling->params, entry);
                }
                continue;   // next entry
            }

            string_assign_append(search_window, ctx_sampling->generated_text, ctx_sampling->playing_text, entry.search_posi[j]);

            size_t count = 0;
            auto pos = search_window.find(phrase);
            while (pos != std::string::npos) {
                LLAMA_LOG_DEBUG("%s: found %s @ %zu\n", __func__, phrase.c_str(), pos);
                ++count;
                pos = search_window.find(phrase, pos + phrase.length());
            }
            entry.search_posi[j] = std::max(0, SSIZE(ctx_sampling->generated_text) + SSIZE(ctx_sampling->playing_text) - SSIZE(phrase) + 1);
            if (count % 2 == 1) {
                // even = no match or cancelled
                LLAMA_LOG_DEBUG("%s: before\n", __func__);
                elb_print(ctx_sampling->params, entry);

                (entry.addflags[j] ? elb_sub : elb_add)(ctx_sampling->params, entry);
                entry.addflags[j] = !entry.addflags[j];

                LLAMA_LOG_DEBUG("%s: after\n", __func__);
                elb_print(ctx_sampling->params, entry);
            }
        }
    }
}

void common_expiring_logit_bias_accept(struct common_sampler* ctx_sampling, struct llama_context * ctx_main) {
    const auto idx = ctx_sampling->elb_idx;
    if (idx >= ctx_sampling->elb_states.size()) {
        ctx_sampling->elb_idx++;
        return;
    }

    auto& elb = ctx_sampling->elb_states[idx];
    if ((elb.delay > ++(elb.countup)) || (elb.search_word_len == 0)) {
        return;
    }

    auto& search_pos = ctx_sampling->elb_search_pos;
    auto& search_window = ctx_sampling->scratch;
    string_assign_append(search_window, ctx_sampling->generated_text, ctx_sampling->playing_text, search_pos);

    size_t pos = 0;
    if (string_is_found(search_window, elb.jumpword, pos)) {
        LLAMA_LOG_DEBUG("%s: found %s in %s @ %zu\n", __func__, string_unescape(elb.jumpword).c_str(), string_unescape(search_window).c_str(), search_pos + pos);
        ctx_sampling->elb_idx = elb.jump_idx;
        search_pos += pos + elb.jumpword.length();
    } else if (string_is_found(search_window, elb.exitword, pos)) {
        LLAMA_LOG_DEBUG("%s: found %s in %s @ %zu\n", __func__, string_unescape(elb.exitword).c_str(), string_unescape(search_window).c_str(), search_pos + pos);
        ctx_sampling->elb_idx++;
        search_pos += pos + elb.exitword.length();
    } else {
        search_pos += std::max(0, SSIZE(search_window) - elb.search_word_len + 1);
        return;
    }

    // undo current sparam bias
    for (auto& entry: ctx_sampling->params.elb_params[idx].entries) {
        for (const auto addflag: entry.addflags) {
            if (addflag) {
                LLAMA_LOG_DEBUG("%s: before\n", __func__);
                elb_print(ctx_sampling->params, entry);

                elb_sub(ctx_sampling->params, entry);

                LLAMA_LOG_DEBUG("%s: after\n", __func__);
                elb_print(ctx_sampling->params, entry);
            }
        }
    }

    // initialize next stage
    ctx_sampling->elb_states[ctx_sampling->elb_idx].init_pos = search_pos;
    for (auto& entry: ctx_sampling->params.elb_params[ctx_sampling->elb_idx].entries) {
        entry.search_posi.assign(entry.search_posi.size(), search_pos);
    }
}

void common_expiring_logit_bias_rewind(struct common_sampler* ctx_sampling) {
    auto& idx = ctx_sampling->elb_idx;
    auto n_rewind = ctx_sampling->n_rewind;

    // LLAMA_LOG_DEBUG("%s[%d]: idx = %d, n_rewind = %d\n", __func__, __LINE__, idx, n_rewind);

    if (idx >= ctx_sampling->elb_states.size()) {
        // entirely expired
        n_rewind -= 1 + idx - ctx_sampling->elb_states.size();
        idx = ctx_sampling->elb_states.size() - 1;
        if (n_rewind <= 0) {
            // not enough rewind to reanimate
            idx -= n_rewind;
            return;
        }
    }

    // LLAMA_LOG_DEBUG("%s[%d]: idx = %d, n_rewind = %d\n", __func__, __LINE__, idx, n_rewind);

    if (n_rewind > ctx_sampling->elb_states[idx].countup) {
        // leaving current state so cleanup
        for (auto& entry: ctx_sampling->params.elb_params[idx].entries) {
            for (const auto addflag: entry.addflags) {
                if (addflag) {
                    LLAMA_LOG_DEBUG("%s: before\n", __func__);
                    elb_print(ctx_sampling->params, entry);

                    elb_sub(ctx_sampling->params, entry);

                    LLAMA_LOG_DEBUG("%s: after\n", __func__);
                    elb_print(ctx_sampling->params, entry);
                }
            }
        }
    }

    // consume n_rewind
    while (n_rewind > 0) {
        while (ctx_sampling->elb_states[idx].countup == 0) {
            --idx;
        }
        auto& countup = ctx_sampling->elb_states[idx].countup;
        LLAMA_LOG_DEBUG("%s[%d]: idx = %d, countup = %zu, n_rewind = %d\n", __func__, __LINE__, idx, countup, n_rewind);
        if (countup > n_rewind) {
            countup -= n_rewind;
            n_rewind = 0;
        } else {
            n_rewind -= countup;
            countup = 0;
        }
        LLAMA_LOG_DEBUG("%s[%d]: idx = %d, countup = %zu, n_rewind = %d\n", __func__, __LINE__, idx, countup, n_rewind);
    }
    LLAMA_LOG_DEBUG("%s[%d]: idx = %d, n_rewind = %d\n", __func__, __LINE__, idx, n_rewind);

    const int32_t net_text_len = SSIZE(ctx_sampling->generated_text) + SSIZE(ctx_sampling->playing_text) - SSIZE(ctx_sampling->rewinded_text);

    auto& elb = ctx_sampling->elb_states[idx];
    auto& window = ctx_sampling->scratch;
    for (auto& entry: ctx_sampling->params.elb_params[idx].entries) {
        if (!entry.biases.empty()) {
            // no need to rewind logit biases
            continue;
        }
        const auto& keywords = entry.phrases;

        const int32_t min_window_pos = net_text_len - entry.max_keyword_len + 1;
        string_assign_append(window, ctx_sampling->generated_text, ctx_sampling->playing_text, min_window_pos);

        for (size_t j = 0; j < keywords.size(); ++j) {
            const auto& keyword = keywords[j];
            if (keyword.empty() && (elb.countup < entry.duration) && !entry.addflags[j]) {
                // redo duration-based bias
                elb_add(ctx_sampling->params, entry);
                entry.addflags[j] = true;
                continue;
            }

            // keyword match within rewound text?
            size_t count = 0;
            auto pos = window.find(keyword, entry.max_keyword_len - SSIZE(keyword) + std::max(0, elb.init_pos - min_window_pos));
            while (pos != std::string::npos) {
                ++count;
                pos = window.find(keyword, pos + 1);
            }
            if (count % 2 == 1) {
                (entry.addflags[j] ? elb_sub : elb_add)(ctx_sampling->params, entry);
                entry.addflags[j] = !entry.addflags[j];
            }
        }
    }

    // reinitialize
    ctx_sampling->elb_search_pos = std::max(elb.init_pos, net_text_len - elb.search_word_len + 1);
    for (auto& entry: ctx_sampling->params.elb_params[idx].entries) {
        entry.search_posi.assign(entry.search_posi.size(), elb.init_pos);
    }
}


template <>
json common_grammar_trigger::to_json() const {
    json out{
        {"type", (int)type},
        {"value", value},
    };
    if (type == COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN) {
        out["token"] = (int)token;
    }
    return out;
}

template <>
common_grammar_trigger common_grammar_trigger::from_json(const json& in) {
    common_grammar_trigger out;
    out.type = (common_grammar_trigger_type)in.at("type").get<int>();
    out.value = in.at("value").get<std::string>();
    if (out.type == COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN) {
        out.token = (llama_token)in.at("token").get<int>();
    }
    return out;
}

#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
__attribute__((target("avx2")))
static bool common_sampler_speculative_top1_avx2(const float * logits, const int n_vocab, int & best_id, float & max_val) {
    if (n_vocab < 16) {
        return false;
    }

    __m256 max_v1 = _mm256_loadu_ps(logits);
    __m256 max_v2 = _mm256_loadu_ps(logits + 8);
    __m256i id_v1 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    __m256i id_v2 = _mm256_add_epi32(id_v1, _mm256_set1_epi32(8));
    const __m256i step = _mm256_set1_epi32(16);
    __m256i cur_id1 = _mm256_add_epi32(id_v1, step);
    __m256i cur_id2 = _mm256_add_epi32(id_v2, step);

    int i = 16;
    for (; i + 15 < n_vocab; i += 16) {
        const __m256 x1 = _mm256_loadu_ps(logits + i);
        const __m256 x2 = _mm256_loadu_ps(logits + i + 8);
        const __m256 gt_max1 = _mm256_cmp_ps(x1, max_v1, _CMP_GT_OQ);
        const __m256 gt_max2 = _mm256_cmp_ps(x2, max_v2, _CMP_GT_OQ);

        max_v1 = _mm256_blendv_ps(max_v1, x1, gt_max1);
        max_v2 = _mm256_blendv_ps(max_v2, x2, gt_max2);
        id_v1  = _mm256_blendv_epi8(id_v1, cur_id1, _mm256_castps_si256(gt_max1));
        id_v2  = _mm256_blendv_epi8(id_v2, cur_id2, _mm256_castps_si256(gt_max2));
        cur_id1 = _mm256_add_epi32(cur_id1, step);
        cur_id2 = _mm256_add_epi32(cur_id2, step);
    }

    auto gt_max = _mm256_cmp_ps(max_v2, max_v1, _CMP_GT_OQ);
    auto max_v = _mm256_blendv_ps(max_v1, max_v2, gt_max);
    auto id_v  = _mm256_blendv_epi8(id_v1, id_v2, _mm256_castps_si256(gt_max));

    alignas(32) float max_buf[8];
    alignas(32) int id_buf[8];
    _mm256_store_ps(max_buf, max_v);
    _mm256_store_si256((__m256i *) id_buf, id_v);

    best_id = id_buf[0];
    max_val = max_buf[0];

    for (int j = 1; j < 8; ++j) {
        if (max_buf[j] > max_val) {
            max_val = max_buf[j];
            best_id = id_buf[j];
        } else if (max_buf[j] == max_val) {
            best_id = std::min(best_id, id_buf[j]);
        }
    }
    for (; i < n_vocab; ++i) {
        if (logits[i] > max_val) {
            max_val = logits[i];
            best_id = i;
        }
    }
    return true;
}
__attribute__((target("avx2,fma")))
static inline __m256 v_expf(__m256 x) {
  const __m256 r = _mm256_set1_ps(0x1.8p23f);
  const __m256 z = _mm256_fmadd_ps(x, _mm256_set1_ps(0x1.715476p+0f), r);
  const __m256 n = _mm256_sub_ps(z, r);
  const __m256 b = _mm256_fnmadd_ps(n, _mm256_set1_ps(0x1.7f7d1cp-20f),
                                    _mm256_fnmadd_ps(n, _mm256_set1_ps(0x1.62e4p-1f), x));
  const __m256i e = _mm256_slli_epi32(_mm256_castps_si256(z), 23);
  const __m256 k = _mm256_castsi256_ps(
      _mm256_add_epi32(e, _mm256_castps_si256(_mm256_set1_ps(1))));
  const __m256i c = _mm256_castps_si256(
      _mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.f), n),
                    _mm256_set1_ps(126), _CMP_GT_OQ));
  const __m256 u = _mm256_mul_ps(b, b);
  const __m256 j = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_set1_ps(0x1.0e4020p-7f), b,
                                                                   _mm256_set1_ps(0x1.573e2ep-5f)), u,
                                                   _mm256_fmadd_ps(_mm256_set1_ps(0x1.555e66p-3f), b,
                                                                   _mm256_set1_ps(0x1.fffdb6p-2f))),
                                   u, _mm256_mul_ps(_mm256_set1_ps(0x1.ffffecp-1f), b));
  if (!_mm256_movemask_ps(_mm256_castsi256_ps(c)))
    return _mm256_fmadd_ps(j, k, k);
  const __m256i g = _mm256_and_si256(
      _mm256_castps_si256(_mm256_cmp_ps(n, _mm256_setzero_ps(), _CMP_LE_OQ)),
      _mm256_set1_epi32(0x82000000u));
  const __m256 s1 =
      _mm256_castsi256_ps(_mm256_add_epi32(g, _mm256_set1_epi32(0x7f000000u)));
  const __m256 s2 = _mm256_castsi256_ps(_mm256_sub_epi32(e, g));
  const __m256i d = _mm256_castps_si256(
      _mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.f), n),
                    _mm256_set1_ps(192), _CMP_GT_OQ));
  return _mm256_or_ps(
      _mm256_and_ps(_mm256_castsi256_ps(d), _mm256_mul_ps(s1, s1)),
      _mm256_andnot_ps(
          _mm256_castsi256_ps(d),
          _mm256_or_ps(
              _mm256_and_ps(_mm256_castsi256_ps(c),
                            _mm256_mul_ps(_mm256_fmadd_ps(s2, j, s2), s1)),
              _mm256_andnot_ps(_mm256_castsi256_ps(c), _mm256_fmadd_ps(k, j, k)))));
}
__attribute__((target("avx2")))
static inline float hsum_float_4(__m128 x) {
    x = _mm_add_ps(x, _mm_movehl_ps(x, x));
    x = _mm_add_ss(x, _mm_movehdup_ps(x));
    return _mm_cvtss_f32(x);
}
__attribute__((target("avx2")))
static inline float hsum_float_8(__m256 x) {
    return hsum_float_4(_mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1)));
}
__attribute__((target("avx2,fma")))
static float prob_avx2(int n, const float * logits, float max_val) {
    float sumf = 0;
    int i = 0;
    if (n >= 8) {
        auto sum_v = _mm256_setzero_ps();
        auto max_v = _mm256_set1_ps(max_val);
        for (; i < n - 7; i += 8) {
            auto x = _mm256_loadu_ps(logits + i);
            auto exp_x = v_expf(_mm256_sub_ps(x, max_v));
            sum_v = _mm256_add_ps(sum_v, exp_x);
        }
        sumf = hsum_float_8(sum_v);
    }
    for (; i < n; ++i) {
        sumf += expf(logits[i] - max_val);
    }
    return 1.0f/sumf;
}
#endif
static float prob_scalar(int n, const float * logits, float max_val) {
    double sum_exp = 0.0;
    for (int i = 0; i < n; ++i) {
        sum_exp += exp((double)(logits[i] - max_val));
    }
    return (float)(1./sum_exp);
}

llama_token common_sampler_sample_speculative(struct common_sampler * gsmpl, struct llama_context * ctx, int idx, float * out_prob) {
    GGML_UNUSED(gsmpl);

    float * logits = llama_get_logits_ith(ctx, idx);
    const int n_vocab = llama_n_vocab(llama_get_model(ctx));

    int best_id = 0;
    float max_val = logits[0];
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
    static const bool has_avx2 = __builtin_cpu_supports("avx2");
    if (has_avx2 && common_sampler_speculative_top1_avx2(logits, n_vocab, best_id, max_val)) {
        if (out_prob) {
            static const bool has_fma = __builtin_cpu_supports("fma");
            if (has_fma) {
                *out_prob = prob_avx2(n_vocab, logits, max_val);
            } else {
                *out_prob = prob_scalar(n_vocab, logits, max_val);
            }
        }
        return best_id;
    }
#endif
    for (int i = 1; i < n_vocab; ++i) {
        if (logits[i] > max_val) {
            max_val = logits[i];
            best_id = i;
        }
    }

    if (out_prob) {
        *out_prob = prob_scalar(n_vocab, logits, max_val);
    }

    return best_id;
}
