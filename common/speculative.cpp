#include "speculative.h"

#include "common.h"
#include "ggml.h"
#include "llama.h"
#include "llama-spec-features-dflash.h"
#include "log.h"
#include "ngram-cache.h"
#include "ngram-map.h"
#include "ngram-mod.h"
#include "sampling.h"
#include "suffix-tree.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <limits>
#include <map>
#include <sstream>
#include <unordered_map>

#define SPEC_VOCAB_MAX_SIZE_DIFFERENCE  128
#define SPEC_VOCAB_CHECK_START_TOKEN_ID 5

void llama_set_mtp_target_context(struct llama_context * ctx, struct llama_context * target_ctx);
void llama_set_mtp_step_idx(struct llama_context * ctx, int32_t mtp_step_idx);
void llama_set_mtp_n_heads(struct llama_context * ctx, int32_t mtp_n_heads);

const std::vector<enum common_speculative_type> common_speculative_types = {
    COMMON_SPECULATIVE_TYPE_NONE,
    COMMON_SPECULATIVE_TYPE_DRAFT,
    COMMON_SPECULATIVE_TYPE_DFLASH,
    COMMON_SPECULATIVE_TYPE_DSPARK,
    COMMON_SPECULATIVE_TYPE_MTP,
    COMMON_SPECULATIVE_TYPE_EAGLE3,
    COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE,
    COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K,
    COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V,
    COMMON_SPECULATIVE_TYPE_NGRAM_MOD,
    COMMON_SPECULATIVE_TYPE_NGRAM_CACHE,
    COMMON_SPECULATIVE_TYPE_SUFFIX
};

const std::map<std::string, enum common_speculative_type> common_speculative_type_from_name_map = {
    {"none",          COMMON_SPECULATIVE_TYPE_NONE},
    {"draft",         COMMON_SPECULATIVE_TYPE_DRAFT},
    {"dflash",        COMMON_SPECULATIVE_TYPE_DFLASH},
    {"dspark",        COMMON_SPECULATIVE_TYPE_DSPARK},
    {"mtp",           COMMON_SPECULATIVE_TYPE_MTP},
    {"eagle3",        COMMON_SPECULATIVE_TYPE_EAGLE3},
    {"ngram_simple",  COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE},
    {"ngram_map_k",   COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K},
    {"ngram_map_k4v", COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V},
    {"ngram_mod",     COMMON_SPECULATIVE_TYPE_NGRAM_MOD},
    {"ngram_cache",   COMMON_SPECULATIVE_TYPE_NGRAM_CACHE},
    {"suffix",        COMMON_SPECULATIVE_TYPE_SUFFIX}
};

const llama_ckpt_data spec_ckpt = { LLAMA_CHECKPOINT_SPEC, 0, 0 };

bool common_speculative_needs_checkpoint(const llama_model * model) {
    return model != nullptr &&
        llama_model_has_recurrent(model);
}

void common_speculative_checkpoint::clear() {
    valid = false;
    mode = LLAMA_SPEC_CKPT_NONE;
    n_past = 0;
    sampled = LLAMA_TOKEN_NULL;
}

struct common_speculative_config {
    common_speculative_stage_params stage;
    common_speculative_type type;
    common_params_speculative params;

    common_speculative_config(
            const common_speculative_stage_params & s,
            const common_params_speculative & p = common_params_speculative{})
        : stage(s), type(s.type), params(p) {}
};

static bool common_speculative_are_compatible(
    const llama_model * model_tgt,
    const llama_model * model_dft) {
    const llama_vocab * vocab_tgt = llama_model_get_vocab(model_tgt);
    const llama_vocab * vocab_dft = llama_model_get_vocab(model_dft);

    const auto vocab_type_tgt = llama_vocab_type(vocab_tgt);
    LOG_DBG("%s: vocab_type tgt: %d\n", __func__, vocab_type_tgt);

    const auto vocab_type_dft = llama_vocab_type(vocab_dft);
    LOG_DBG("%s: vocab_type dft: %d\n", __func__, vocab_type_dft);

    if (vocab_type_tgt != vocab_type_dft) {
        LOG_WRN("%s: draft model vocab type must match target model to use speculation but ", __func__);
        LOG_WRN("vocab_type_dft = %d while vocab_type_tgt = %d\n", vocab_type_dft, vocab_type_tgt);
        return false;
    }

    if (!llama_model_is_gemma4_mtp_assistant(model_dft) &&
        llama_model_mtp_package(model_dft) != LLAMA_MTP_PACKAGE_COMPANION &&
       (llama_vocab_get_add_bos(vocab_tgt) != llama_vocab_get_add_bos(vocab_dft) ||
        llama_vocab_get_add_eos(vocab_tgt) != llama_vocab_get_add_eos(vocab_dft) ||
        llama_vocab_bos(vocab_tgt) != llama_vocab_bos(vocab_dft) ||
        llama_vocab_eos(vocab_tgt) != llama_vocab_eos(vocab_dft))) {
        LOG_WRN("%s: draft model special tokens must match target model to use speculation\n", __func__);
        return false;
    }

    {
        const int n_vocab_tgt = llama_vocab_n_tokens(vocab_tgt);
        const int n_vocab_dft = llama_vocab_n_tokens(vocab_dft);
        const int vocab_diff  = n_vocab_tgt > n_vocab_dft
            ? n_vocab_tgt - n_vocab_dft
            : n_vocab_dft - n_vocab_tgt;

        if (vocab_diff > SPEC_VOCAB_MAX_SIZE_DIFFERENCE) {
            LOG_WRN("%s: draft model vocab must closely match target model to use speculation but ", __func__);
            LOG_WRN("target vocab size %d does not match draft vocab size %d - difference %d, max allowed %d\n",
                    n_vocab_tgt, llama_vocab_n_tokens(vocab_dft), vocab_diff, SPEC_VOCAB_MAX_SIZE_DIFFERENCE);
            return false;
        }

        for (int i = SPEC_VOCAB_CHECK_START_TOKEN_ID; i < std::min(n_vocab_tgt, n_vocab_dft); ++i) {
            const char * token_text_tgt = llama_vocab_get_text(vocab_tgt, i);
            const char * token_text_dft = llama_vocab_get_text(vocab_dft, i);

            if (std::strcmp(token_text_tgt, token_text_dft) != 0) {
                LOG_WRN("%s: draft model vocab must match target model to use speculation but ", __func__);
                LOG_WRN("token %d content differs - target '%s', draft '%s'\n", i,
                        common_token_to_piece(vocab_tgt, i).c_str(),
                        common_token_to_piece(vocab_dft, i).c_str());
                return false;
            }
        }
    }

    return true;
}

static bool common_speculative_target_has_appended_mtp_contract(const llama_model * model) {
    return llama_model_is_step35(model) || llama_model_is_deepseek4(model) ||
           llama_model_is_qwen35_family(model) || llama_model_is_qwen4exp(model) ||
           std::strcmp(llama_model_arch_string(model), "nemochonk") == 0;
}

static bool common_speculative_has_recognized_mtp_companion(
        const llama_model * target,
        const llama_model * companion) {
    if (target == nullptr || companion == nullptr) {
        return false;
    }
    if (llama_model_is_gemma4_mtp_assistant(companion)) {
        return llama_model_arch_string(target) != nullptr &&
               std::strcmp(llama_model_arch_string(target), "gemma4") == 0;
    }
    if (llama_model_mtp_package(companion) != LLAMA_MTP_PACKAGE_COMPANION) {
        return false;
    }
    if (llama_model_is_qwen4exp(target) || llama_model_is_qwen4exp(companion)) {
        return llama_model_is_qwen4exp(target) && llama_model_is_qwen4exp(companion);
    }
    return common_speculative_target_has_appended_mtp_contract(target);
}

// state of an implementation of speculative decoding
//
// each implementation has a unique type and a state that is implementation-specific
// in a subclass of common_speculative_state
struct common_speculative_state {
    const enum common_speculative_type type;

    size_t n_call_begin  = 0; // number of times this implementation was called for refresh.
    size_t n_call_draft  = 0; // number of times this implementation was called for generation.
    size_t n_call_accept = 0; // number of times this implementation was called for accumulation.

    size_t n_gen_drafts = 0; // number of times a draft or part was generated by this implementation.
    size_t n_acc_drafts = 0; // number of times a draft or part was accepted by the target model.
    size_t n_gen_tokens = 0; // number of tokens generated by this implementation.
    size_t n_acc_tokens = 0; // number of tokens accepted by the target model.

    // Position zero represents speculative position 1.
    std::vector<uint64_t> drafted_by_position;
    std::vector<uint64_t> accepted_by_position;

    // TODO: track performance of most recent calls
    const bool gen_perf = true; // whether to generate performance stats.

    int64_t t_begin_us  = 0; // total time spent in refresh of this implementation in microseconds.
    int64_t t_draft_us  = 0; // total time spent in generating drafts in this implementation in microseconds.
    int64_t t_accept_us = 0; // total time spent in accumulation of this implementation in microseconds.

    common_speculative_state(enum common_speculative_type type) : type(type) {}

    virtual ~common_speculative_state() = default;

    virtual void begin(const llama_tokens & prompt) = 0;

    virtual void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_tokens & result) = 0;

    virtual void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_pos draft_base_pos,
            llama_seq_id draft_seq_id,
            llama_tokens & result) {
        GGML_UNUSED(draft_base_pos);
        GGML_UNUSED(draft_seq_id);
        draft(params, prompt_tgt, id_last, result);
    }

    virtual void accept(uint16_t n_accepted) = 0;
};

struct common_speculative_state_mtp;
struct common_speculative_state_dflash;

static common_speculative_state_mtp * common_speculative_get_mtp_state(common_speculative * spec);
static const common_speculative_state_mtp * common_speculative_get_mtp_state(const common_speculative * spec);
static common_speculative_state_dflash * common_speculative_get_dflash_state(common_speculative * spec);
static const common_speculative_state_dflash * common_speculative_get_dflash_state(const common_speculative * spec);
static int32_t common_speculative_feature_width(const common_speculative * spec);
static void mtp_invalidate_cached_drafts(common_speculative_state_mtp & state);
static bool common_speculative_checkpoint_save(
    common_speculative_checkpoint & ckpt,
    llama_context * ctx,
    llama_seq_id seq_id,
    llama_pos n_past,
    llama_token sampled,
    int max_tokens,
    int ckpt_mode);

static std::vector<llama_token> mtp_speculative_gen_draft(
    common_speculative_state_mtp & state,
    struct common_sampler * smpl,
    struct llama_context * ctx,
    int n_draft,
    float p_min,
    int32_t mtp_heads,
    llama_token id_last,
    llama_pos n_past,
    llama_seq_id seq_id,
    bool constant_draft_positions = false);

static int32_t mtp_update_kv_cache(struct llama_context * ctx, const llama_batch & batch, bool is_prompt_warmup, int32_t mtp_heads);

struct mtp_last_embd {
    std::vector<float> embd;
    float prob = 0.0f;
    int   last_id = -1;
    int   logits_idx = -1;
};

struct common_speculative_state_mtp : public common_speculative_state {
    llama_context * ctx_tgt;
    llama_context * ctx_mtp = nullptr;
    int32_t mtp_heads_active = 0;
    // number of NextN heads the model carries, and the minimum head count the committed
    // context has been warmed with since position 0 (deeper heads' caches only hold valid
    // rows for spans warmed with them; a request drafting with MORE heads than the cached
    // prefix was warmed with must reprocess from scratch). Single-sequence by design, like
    // the rest of the openPangu MTP state.
    int32_t n_heads_model = 1;
    int32_t mtp_warmed_heads = 0;
    common_sampler * smpl;

    int32_t resolved_heads() const {
        return mtp_heads_active > 0 ? std::min(mtp_heads_active, n_heads_model) : n_heads_model;
    }
    // For Gemma 4 external MTP assistant: draft positions are held constant
    bool constant_draft_positions = false;
    int n_embd = 0;
    std::unordered_map<llama_seq_id, std::vector<float>> target_hidden_by_seq;
    std::unordered_map<llama_seq_id, mtp_last_embd> draft_cache_by_seq;

    void sample_pending(llama_seq_id seq_id = -1, bool need_prob = true) {
        for (auto & [id, last] : draft_cache_by_seq) {
            if (last.logits_idx >= 0) {
                last.last_id = common_sampler_sample_speculative(nullptr, ctx_mtp, last.logits_idx,
                        id != seq_id || need_prob ? &last.prob : nullptr);
                last.logits_idx = -1;
            }
        }
    }

    common_speculative_state_mtp(
            enum common_speculative_type type,
            llama_context * ctx_tgt,
            llama_context * ctx_mtp,
            bool constant_draft_positions = false)
        : common_speculative_state(type)
        , ctx_tgt(ctx_tgt)
        , ctx_mtp(ctx_mtp)
        , constant_draft_positions(constant_draft_positions)
    {
        common_params_sampling sparams = { .samplers_sequence = { llama_sampler_type::DIST } };
        smpl = common_sampler_init(llama_get_model(ctx_mtp), sparams);
        llama_set_mtp_target_context(ctx_mtp, ctx_tgt);
        n_embd = llama_mtp_state_n_embd(ctx_mtp);
        n_heads_model = std::max(1, llama_model_n_nextn_layer(llama_get_model(ctx_mtp)));

        LOG_INF("%s: MTP context ready (n_ctx=%d, constant_draft_positions=%s)\n", __func__,
                llama_n_ctx(ctx_mtp), constant_draft_positions ? "true" : "false");
        if (n_heads_model > 1) {
            LOG_INF("%s: model carries %d NextN/MTP heads; heads=1 is the default, while "
                    "heads>1 and heads=0 (all model heads) are experimental\n",
                    __func__, n_heads_model);
        }
    }

    ~common_speculative_state_mtp() override {
        common_sampler_free(smpl);
        if (ctx_mtp) {
            llama_free(ctx_mtp);
        }
    }

    void begin(const llama_tokens & prompt) override {
        GGML_UNUSED(prompt);
        target_hidden_by_seq.clear();
        draft_cache_by_seq.clear();
    }

    void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_tokens & result) override {
        draft(params, prompt_tgt, id_last, -1, 0, result);
    }

    void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_pos draft_base_pos,
            llama_seq_id seq_id,
            llama_tokens & result) override {

        const llama_pos mtp_pos_max = llama_kv_cache_seq_pos_max(ctx_mtp, seq_id);
        const bool has_draft_base_pos = draft_base_pos >= 0;
        // Prefer the target slot position when the caller has it. Gemma4 external MTP reads
        // the target KV cache directly, so ctx_mtp's own KV position is not authoritative.
        const llama_pos n_past = has_draft_base_pos
            ? draft_base_pos
            : (mtp_pos_max >= 0 ? mtp_pos_max + 1 : (llama_pos) prompt_tgt.size());

        if (!has_draft_base_pos && !prompt_tgt.empty() && mtp_pos_max < (llama_pos)prompt_tgt.size() - 1) {
            LOG_WRN("%s: MTP context not fully warmed up: pos_max = %d, expected = %d\n",
                    __func__, (int)mtp_pos_max, (int)prompt_tgt.size() - 1);
        }
        if (has_draft_base_pos && !constant_draft_positions && mtp_pos_max < n_past - 1) {
            LOG_WRN("%s: MTP context not fully warmed up: pos_max = %d, expected >= %d\n",
                    __func__, (int)mtp_pos_max, (int)n_past - 1);
        }

        llama_context * ctx = ctx_mtp;
        mtp_heads_active = std::max<int32_t>(0, params.mtp_heads);

        const auto hidden_it = target_hidden_by_seq.find(seq_id);
        if (hidden_it == target_hidden_by_seq.end() || (int) hidden_it->second.size() != n_embd) {
            LOG_WRN("%s: missing target hidden state for seq_id %d\n", __func__, (int) seq_id);
            result.clear();
            return;
        }

        if (!llama_set_draft_input_hidden_state_copy(ctx, hidden_it->second.data(), hidden_it->second.size())) {
            result.clear();
            return;
        }

        result = mtp_speculative_gen_draft(
            *this,
            smpl,
            ctx,
            params.n_max,
            params.p_min,
            params.mtp_heads,
            id_last,
            n_past,
            seq_id,
            constant_draft_positions
        );
    }

    void accept(uint16_t n_accepted) override {
        GGML_UNUSED(n_accepted);
    }
};

#include "speculative-dflash-impl.h"

struct common_speculative_state_draft : public common_speculative_state {
    llama_context * ctx_tgt; // only used for retokenizing from ctx_dft
    llama_context * ctx_dft;

    common_sampler * smpl;

    llama_batch  batch;
    llama_tokens prompt_dft;

    // a recurrent state cannot drop its last tokens: go back to the one saved before the drafted tokens,
    // or to the one saved near the end of a prompt: the next turn of a chat often drops what was generated
    const bool has_recurrent;
    const llama_ckpt_data prompt_ckpt = { LLAMA_CHECKPOINT_REWIND, 0, 0 };
    int n_ckpt = 0;
    int n_prompt_ckpt = 0;

    bool vocab_cmpt = true; // whether retokenization is needed
    std::unordered_map<std::string, std::string> vocab_map;

    common_speculative_state_draft(
            enum common_speculative_type type,
            llama_context * ctx_tgt,
            llama_context * ctx_dft,
            const std::vector<std::pair<std::string, std::string>> & replacements)
        : common_speculative_state(type)
        , ctx_tgt(ctx_tgt)
        , ctx_dft(ctx_dft)
        , has_recurrent(common_speculative_needs_checkpoint(llama_get_model(ctx_dft)))
    {
        if (has_recurrent) {
            llama_spec_ckpt_init(ctx_dft, spec_ckpt, LLAMA_SPEC_CKPT_GPU_FALLBACK, 0);
            llama_spec_ckpt_init(ctx_dft, prompt_ckpt, LLAMA_SPEC_CKPT_GPU_FALLBACK, 0);
        }
        batch = llama_batch_init(llama_n_batch(ctx_dft), 0, 1);
        smpl = nullptr;
        {
            common_params_sampling params = {
                .top_k = 10,
                .samplers_sequence = {
                    llama_sampler_type::TOP_K,
                    llama_sampler_type::DIST, // needed to get probabilities
                },
            };
            smpl = common_sampler_init(llama_get_model(ctx_dft), params);
        }

        vocab_cmpt = common_speculative_are_compatible(llama_get_model(ctx_tgt), llama_get_model(ctx_dft));
        LOG_DBG("vocab_cmpt = %d\n", vocab_cmpt);

        if (!vocab_cmpt) {
            LOG_WRN("the target and draft vocabs are not compatible - tokens will be translated between the two\n");

            for (const auto & pair : replacements) {
                vocab_map[pair.first] = pair.second;
            }
        }
    }

    ~common_speculative_state_draft() override {
        llama_free(ctx_dft);

        common_sampler_free(smpl);

        llama_batch_free(batch);
    }

    void begin(const llama_tokens & prompt) override {
        GGML_UNUSED(prompt);
    }

    void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_tokens & result) override {
        auto * spec = this;

        auto & batch      = spec->batch;
        auto & ctx_tgt    = spec->ctx_tgt;
        auto & ctx_dft    = spec->ctx_dft;
        auto & smpl       = spec->smpl;
        auto & prompt_dft = spec->prompt_dft;

        int reuse_i = 0;
        int reuse_n = 0;

        const int n_ctx = llama_n_ctx(ctx_dft) - params.n_max;

        llama_tokens prompt_cnv;
        if (!spec->vocab_cmpt) {
            // convert id_last to draft vocab. llama_detokenize is called directly to avoid an allocation
            const auto * model_tgt = llama_get_model(ctx_tgt);
            const auto * vocab_tgt = llama_model_get_vocab(model_tgt);

            std::string text;

            text = common_detokenize(ctx_tgt, prompt_tgt, true);
            text = replace_to_dft(text);

            LOG_DBG("%s: main->draft detokenized string: '%s'\n", __func__, text.c_str());

            prompt_cnv = common_tokenize(ctx_dft, text, false, true);



            int32_t n_chars = llama_detokenize(vocab_tgt, &id_last, 1, nullptr, 0, false, false);
            GGML_ASSERT(n_chars < 0 && "failed to detokenize id_last");

            text.resize(-n_chars);
            llama_detokenize(vocab_tgt, &id_last, 1, text.data(), text.size(), false, false);
            text = replace_to_dft(text);

            LOG_DBG("main->draft detokenized id_last(%d): '%s'\n", id_last, text.c_str());
            id_last = common_tokenize(ctx_dft, text, false, true)[0];
        }

        const llama_tokens & prompt_cur = spec->vocab_cmpt ? prompt_tgt : prompt_cnv;

        const int i_start = std::max<int>(0, (int) prompt_cur.size() - n_ctx);
        if (has_recurrent && i_start > 0) {
            return; // the state cannot drop the oldest tokens
        }

        // reuse as much as possible from the old draft context
        // ideally, the draft context should be as big as the target context and we will always reuse the entire prompt
        for (int i = 0; i < (has_recurrent ? 1 : (int) prompt_dft.size()); ++i) {
            int cur = 0;
            while (i_start + cur < (int) prompt_cur.size() &&
                    i       + cur < (int) prompt_dft.size() &&
                    prompt_cur[i_start + cur] == prompt_dft[i + cur]) {
                cur++;
            }

            if ((cur >= 256 || n_ctx >= (int) prompt_cur.size()) && cur > reuse_n) {
                reuse_i = i;
                reuse_n = cur;
            }
        }

        LOG_DBG("%s: reuse_i = %d, reuse_n = %d, prompt = %d\n", __func__, reuse_i, reuse_n, (int) prompt_dft.size());

        result.clear();
        result.reserve(params.n_max);

        if (reuse_n == 0) {
            llama_kv_cache_clear(ctx_dft);
            prompt_dft.clear();
            n_prompt_ckpt = 0;
        } else {
            // this happens when a previous draft has been discarded (for example, due to being too small), but the
            // target model agreed with it. in this case, we simply pass back the previous results to save compute
            if (reuse_i + reuse_n < (int) prompt_dft.size() && prompt_dft[reuse_i + reuse_n] == id_last) {
                for (int i = reuse_i + reuse_n + 1; i < (int) prompt_dft.size(); ++i) {
                    result.push_back(prompt_dft[i]);

                    if (params.n_max <= (int) result.size()) {
                        break;
                    }
                }

                return;
            }

            if (has_recurrent && reuse_n < (int) prompt_dft.size()) {
                if (n_ckpt > 0 && reuse_n >= n_ckpt && llama_spec_ckpt_restore(ctx_dft, spec_ckpt, 0, n_ckpt, 0)) {
                    reuse_n = n_ckpt;
                } else if (n_prompt_ckpt > 0 && reuse_n >= n_prompt_ckpt && llama_spec_ckpt_restore(ctx_dft, prompt_ckpt, 0, n_prompt_ckpt, 0)) {
                    reuse_n = n_prompt_ckpt;
                } else {
                    llama_kv_cache_clear(ctx_dft);
                    prompt_dft.clear();
                    reuse_n = n_prompt_ckpt = 0;
                }
            }

            if (reuse_i > 0) {
                llama_kv_cache_seq_rm (ctx_dft, 0, 0, reuse_i);
                llama_kv_cache_seq_add(ctx_dft, 0, reuse_i, -1, -reuse_i);

                prompt_dft.erase(prompt_dft.begin(), prompt_dft.begin() + reuse_i);
            }

            if (reuse_n < (int) prompt_dft.size()) {
                llama_kv_cache_seq_rm (ctx_dft, 0, reuse_n, -1);
                prompt_dft.erase(prompt_dft.begin() + reuse_n, prompt_dft.end());
            }
        }

        // prepare a batch to evaluate any new tokens in the prompt
        common_batch_clear(batch);

        // the last tokens of the prompt can differ in the history. a prompt that only grows, as with tool results, keeps the older state
        const int n_save = has_recurrent && reuse_n <= n_prompt_ckpt ? (int) prompt_cur.size() - 5 : 0;

        for (size_t i = i_start + reuse_n; i <= prompt_cur.size(); ++i) {
            //LOG_DBG("i = %d, i_start = %d, reuse_n = %d, i - i_start = %d, id = %6d\n", i, i_start, reuse_n, i - i_start, prompt_cur[i]);
            const bool is_save = n_save > 0 && (int) i == n_save;
            if (batch.n_tokens == (int) llama_n_batch(ctx_dft) || (is_save && batch.n_tokens > 0)) {
                //LOG_DBG("%s: draft prompt batch: %s\n", __func__, string_from(ctx, batch).c_str());

                llama_decode(ctx_dft, batch);
                common_batch_clear(batch);
            }
            if (is_save) {
                n_prompt_ckpt = llama_spec_ckpt_save(ctx_dft, prompt_ckpt, 0) ? n_save : 0;
            }
            const bool is_last = i == prompt_cur.size();
            prompt_dft.push_back(is_last ? id_last : prompt_cur[i]);
            common_batch_add(batch, prompt_dft.back(), i - i_start, { 0 }, is_last);
        }

        const llama_pos n_past = prompt_dft.size() - 1;

        LOG_DBG("%s: n_past = %d\n", __func__, n_past);

        //LOG_DBG("%s: draft prompt: %s\n", __func__, string_from(ctx_dft, prompt_dft).c_str());

        llama_decode(ctx_dft, batch);

        if (has_recurrent) {
            n_ckpt = llama_spec_ckpt_save(ctx_dft, spec_ckpt, 0) ? prompt_dft.size() : 0;
        }

        common_sampler_reset(smpl);

        // sample n_draft tokens from the draft model
        for (int i = 0; i < params.n_max; ++i) {
            common_batch_clear(batch);

            common_sampler_sample(smpl, ctx_dft, -1, true);

            const auto * cur_p = common_sampler_get_candidates(smpl, true);

            for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                LOG_DBG(" - draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                        k, i, cur_p->data[k].id, cur_p->data[k].p, common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
            }

            // add drafted token for each sequence
            const llama_token id = cur_p->data[0].id;

            common_sampler_accept(smpl, nullptr, id, true);

            // only collect very high-confidence draft tokens
            if (cur_p->data[0].p < params.p_min) {
                if (i == 0) {
                    result.push_back(id);
                }
                break;
            }

            result.push_back(id);

            if (params.n_max <= (int) result.size()) {
                break;
            }


            common_batch_add(batch, id, n_past + i + 1, { 0 }, true);

            // evaluate the drafted tokens on the draft model
            llama_decode(ctx_dft, batch);

            prompt_dft.push_back(id);
        }

        if (!spec->vocab_cmpt) {
            std::string detokenized = common_detokenize(ctx_dft, result, true);
            detokenized = replace_to_tgt(detokenized);
            LOG_DBG("draft->main detokenized string: '%s'\n", detokenized.c_str());
            result = common_tokenize(ctx_tgt, detokenized, false, true);
            if (result.size() > (size_t)params.n_max) {
                result.resize(params.n_max);
            }
        }
    }

    void accept(uint16_t n_accepted) override {
        // noop
        GGML_UNUSED(n_accepted);
    }

    std::string replace_to_dft(const std::string & input) const {
        std::string result = input;

        for (const auto & pair : this->vocab_map) {
            size_t pos = result.find(pair.first);
            while (pos != std::string::npos) {
                result.replace(pos, pair.first.length(), pair.second);
                pos = result.find(pair.first, pos + pair.second.length());
            }
        }

        return result;
    }

    std::string replace_to_tgt(const std::string & input) const {
        std::string result = input;

        for (const auto & pair : this->vocab_map) {
            size_t pos = result.find(pair.second);
            while (pos != std::string::npos) {
                result.replace(pos, pair.second.length(), pair.first);
                pos = result.find(pair.second, pos + pair.first.length());
            }
        }

        return result;
    }
};

struct common_speculative_state_eagle3 : public common_speculative_state {
    common_speculative_state_eagle3(enum common_speculative_type type) : common_speculative_state(type) {}

    void begin(const llama_tokens & prompt) override {
        GGML_UNUSED(prompt);
    }

    void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_tokens & draft_tokens) override {
        // TODO: implement
        GGML_UNUSED(params);
        GGML_UNUSED(prompt_tgt);
        GGML_UNUSED(id_last);
        GGML_UNUSED(draft_tokens);
    }

    void accept(uint16_t n_accepted) override {
        // noop
        GGML_UNUSED(n_accepted);
    }
};

// state of self-speculation (simple implementation, not ngram-map)
struct common_speculative_state_ngram_simple : public common_speculative_state {
    common_ngram_simple_config config;

    common_speculative_state_ngram_simple(
            enum common_speculative_type type,
            common_ngram_simple_config config)
        : common_speculative_state(type), config(config) {}

    void begin(const llama_tokens & prompt) override {
        GGML_UNUSED(prompt);
    }

    void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_tokens & result) override {

        result = common_ngram_simple_draft(config, prompt_tgt, id_last);
        GGML_UNUSED(params);
    }

    void accept(uint16_t n_accepted) override {
        // noop
        GGML_UNUSED(n_accepted);
    }
};

struct common_speculative_state_ngram_map_k : public common_speculative_state {
    // draft ngram map for speculative decoding without draft model
    common_ngram_map map;

    common_speculative_state_ngram_map_k(
            enum common_speculative_type type,
            common_ngram_map map)
        : common_speculative_state(type), map(std::move(map)) {}

    void begin(const llama_tokens & prompt) override {
        common_ngram_map_begin(map, prompt);
    }

    void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_tokens & result) override {
        common_ngram_map_draft(map, prompt_tgt, id_last, result);
        GGML_UNUSED(params);
    }

    void accept(uint16_t n_accepted) override {
        common_ngram_map_accept(map, n_accepted);
    }
};

struct common_speculative_state_ngram_mod : public common_speculative_state {
    common_ngram_mod & mod;

    // the last position in the prompt that was added to the ngram container
    size_t i_last = 0;

    // length of the last drafted n‑gram (number of tokens returned by draft)
    size_t n_draft_last = 0;

    // consecutive accept rounds with low acceptance fraction (< 0.5)
    int n_low = 0;

    // enable trace logging if LLAMA_TRACE is set
    const bool verbose;

    common_speculative_state_ngram_mod(enum common_speculative_type type, common_ngram_mod & mod)
        : common_speculative_state(type), mod(mod), verbose(std::getenv("LLAMA_TRACE") != nullptr) {
        static_assert(sizeof(llama_token) == sizeof(common_ngram_mod::entry_t));
    }

    void begin(const llama_tokens & prompt) override {
        i_last = 0;

        n_draft_last = 0;
        n_low = 0;

        const size_t n = mod.get_n();

        if (prompt.size() < n) {
            return;
        }

        for (size_t i = 0; i < prompt.size() - n; ++i) {
            mod.add(prompt.data() + i);
        }

        i_last = prompt.size() - n;

        const double f = (double)mod.get_used() / (double)mod.size();
        LOG_INF("%s: ngram_mod occupancy = %zu/%zu (%.2f)\n", __func__, mod.get_used(), mod.size(), f);

        constexpr double f_thold = 0.25;
        if (f > f_thold) {
            LOG_WRN("%s: ngram_mod occupancy %.2f exceeds threshold (%.2f) - resetting\n", __func__, f, f_thold);

            mod.reset();
        }
    }

    void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_tokens & result) override {
        GGML_UNUSED(params);

        n_draft_last = 0;

        const size_t cur_len = prompt_tgt.size();
        if (cur_len < mod.get_n()) {
            return;
        }

        const size_t n = mod.get_n();

        // add new ngrams in chunks
        if (i_last + 32 < cur_len) {
            for (size_t i = i_last; i < cur_len - n; ++i) {
                mod.add(prompt_tgt.data() + i);
            }

            i_last = cur_len - n;
        }

        result.resize(n + params.n_max);
        for (size_t i = 0; i < n - 1; ++i) {
            result[i] = prompt_tgt[cur_len - n + 1 + i];
        }
        result[n - 1] = id_last;

        for (int i = 0; i < params.n_max; ++i) {
            const llama_token token = mod.get(result.data() + i);
            if (token == common_ngram_mod::EMPTY) {
                if (i < params.n_min) {
                    result.clear();
                    return;
                }

                result.resize(n + i);
                break;
            }
            result[n + i] = token;
        }

        // only return the m tokens that were drafted
        for (size_t i = 0; n + i < result.size(); ++i) {
            result[i] = result[n + i];
        }
        result.resize(result.size() - n);

        // store length of drafted n‑gram for later acceptance analysis
        n_draft_last = result.size();
    }

    void accept(uint16_t n_accepted) override {
        if (verbose) {
            LOG_INF("%s: accepted %d tokens from %zu drafted tokens\n", __func__, n_accepted, n_draft_last);
        }

        // compute acceptance fraction if we have a recorded draft length
        if (n_draft_last > 0) {
            const double f_acc = (double)n_accepted / (double)n_draft_last;
            if (f_acc < 0.5) {
                n_low++;
                if (n_low >= 3) {
                    LOG_WRN("%s: low acceptance streak (%d) – resetting ngram_mod\n", __func__, n_low);

                    mod.reset();
                    n_low = 0;
                    i_last = 0;
                }
            } else {
                n_low = 0;
            }
        }
    }
};

struct common_speculative_state_ngram_cache : public common_speculative_state {
    bool save_dynamic;
    bool save_static;

    common_ngram_cache ngram_cache_context;
    common_ngram_cache ngram_cache_dynamic;
    common_ngram_cache ngram_cache_static;

    llama_tokens context_tokens;

    common_speculative_state_ngram_cache(
            const enum common_speculative_type type,
            const std::string & path_static,
            const std::string & path_dynamic,
            bool                save_dynamic,
            bool                save_static)
        : common_speculative_state(type)
        , save_dynamic(save_dynamic)
        , save_static(save_static)
    {
        if (!path_static.empty()) {
            try {
                ngram_cache_static = common_ngram_cache_load(path_static);
            } catch (...) {
                LOG_ERR("failed to open static lookup cache: %s", path_static.c_str());
                GGML_ABORT("Couldn't read static lookup cache");
            }
        }

        if (!path_dynamic.empty()) {
            try {
                ngram_cache_dynamic = common_ngram_cache_load(path_dynamic);
            } catch (...) {
                LOG_ERR("failed to open dynamic lookup cache: %s", path_dynamic.c_str());
                GGML_ABORT("Couldn't read dynamic lookup cache");
            }
        }
    }

    void begin(const llama_tokens & prompt) override {
        GGML_UNUSED(prompt);
        ngram_cache_context.clear();
        context_tokens.clear();
    }

    void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_tokens & result) override {
        llama_tokens inp;
        inp.reserve(prompt_tgt.size() + 1);
        for (size_t j = 0; j < prompt_tgt.size(); ++j) {
            inp.push_back(prompt_tgt[j]);
        }
        inp.push_back(id_last);

        // Keep the full sequence for cross-boundary n-grams, rebuild after shrink/shift/rewrite.
        const bool extends_context = inp.size() >= context_tokens.size() &&
            std::equal(context_tokens.begin(), context_tokens.end(), inp.begin());
        if (!extends_context) {
            ngram_cache_context.clear();
            context_tokens.clear();
        }

        const size_t nnew = inp.size() - context_tokens.size();
        if (nnew > 0) {
            common_ngram_cache_update(ngram_cache_context, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                    inp, static_cast<int>(nnew), false);
            context_tokens = inp;
        }

        result.push_back(id_last);

        common_ngram_cache_draft(inp, result, params.n_max, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                ngram_cache_context,
                ngram_cache_dynamic,
                ngram_cache_static);

        if (result.size() > 0) {
            // delete first token in result (which is the id_last token)
            result.erase(result.begin());
        }
    }

    void accept(uint16_t n_accepted) override {
        // TODO: noop
        GGML_UNUSED(n_accepted);
    }
};

struct common_speculative_state_suffix : public common_speculative_state {
    static constexpr size_t MAX_TREE_SIZE = 32u * 1024u * 1024u;

    common_suffix_tree tree;
    common_suffix_tree corpus_tree;
    bool has_corpus = false;
    size_t cache_size   = 0;

    // Acceptance feedback
    size_t n_draft_last  = 0;
    bool   had_accept    = false;
    int    n_low         = 0;
    float  base_p_min    = 0.1f;
    float  eff_p_min     = 0.1f;

    common_speculative_state_suffix(
            enum common_speculative_type type,
            int max_depth,
            const std::string & corpus_path,
            const llama_model * model)
        : common_speculative_state(type)
        , tree(max_depth)
        , corpus_tree(max_depth)
    {
        if (!corpus_path.empty()) {
            std::function<std::vector<llama_token>(const std::string &)> tokenize_fn;
            if (model) {
                tokenize_fn = [model](const std::string & text) -> std::vector<llama_token> {
                    return common_tokenize(model, text, false, true);
                };
            }
            has_corpus = corpus_tree.load_corpus(corpus_path, tokenize_fn);
        }
    }

    void begin(const llama_tokens & prompt) override {
        cache_size   = 0;
        n_draft_last = 0;
        had_accept   = false;
        n_low        = 0;
        GGML_UNUSED(prompt);

        if (tree.node_count() > MAX_TREE_SIZE || (size_t) tree.token_count() > MAX_TREE_SIZE) {
            LOG_INF("%s: clearing suffix tree (%zu nodes, %d tokens)\n", __func__, tree.node_count(), tree.token_count());
            tree.clear();
        }
    }

    void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_tokens & result) override {

        base_p_min = params.p_min;
        if (n_draft_last > 0 && !had_accept) {
            if (++n_low >= 3) {
                eff_p_min = std::min(eff_p_min + 0.1f, 0.5f);
                n_low     = 0;
            }
        }
        had_accept = false;

        if (cache_size < prompt_tgt.size() + 1) {
            llama_tokens tokens_new;
            tokens_new.reserve(prompt_tgt.size() + 1 - cache_size);
            for (size_t j = cache_size; j < prompt_tgt.size(); ++j) {
                tokens_new.push_back(prompt_tgt[j]);
            }
            tokens_new.push_back(id_last);

            tree.extend(tokens_new.data(), (int)tokens_new.size());
            cache_size = prompt_tgt.size() + 1;
        }

        const int ctx_len = std::min((int)(prompt_tgt.size() + 1), tree.max_depth());
        llama_tokens context;
        context.reserve(ctx_len);
        const int ctx_start = (int)prompt_tgt.size() + 1 - ctx_len;
        for (int j = ctx_start; j < (int)prompt_tgt.size(); ++j) {
            context.push_back(prompt_tgt[j]);
        }
        context.push_back(id_last);
        const int min_match_len = std::max(1, params.suffix_min_match_len);

        result = tree.speculate(
            context.data(), (int)context.size(),
            params.n_max,
            eff_p_min,
            1,
            min_match_len);

        if (has_corpus) {
            auto corpus_result = corpus_tree.speculate(
                context.data(), (int)context.size(),
                params.n_max,
                eff_p_min,
                1,
                min_match_len);
            if (corpus_result.size() > result.size()) {
                result = std::move(corpus_result);
            }
        }

        n_draft_last = result.size();
    }

    void accept(uint16_t n_accepted) override {
        if (n_draft_last == 0) {
            return;
        }
        had_accept = true;
        const double f_acc = (double)n_accepted / (double)n_draft_last;
        if (f_acc < 0.5) {
            if (++n_low >= 3) {
                eff_p_min = std::min(eff_p_min + 0.1f, 0.5f);
                n_low     = 0;
            }
        } else {
            n_low = 0;
            if (eff_p_min > base_p_min) {
                eff_p_min = std::max(eff_p_min - 0.05f, base_p_min);
            }
        }
    }
};

// p_min=auto: the draft length comes from measured times, with a budget for the time lost against steps without a draft.
// Each step adds tokens * t0 * (1 + max_loss) - its time to a credit. The drafter runs while the credit pays its call.
struct common_speculative_pmin_auto {
    float   w = 0.0f, sx = 0.0f, sy = 0.0f, sxx = 0.0f, sxy = 0.0f; // fit of step time = a + c * rows
    float   n_bin[10] = {}, a_bin[10] = {}; // rows tested and accepted, by confidence
    float   t_sum = 0.0f, n_sum = 0.0f;
    float   credit_us   = std::numeric_limits<float>::infinity();
    float   t0_us       = 0.0f; // a step without a draft call
    float   t_call_us   = 0.0f; // usual time of a draft call; t_draft_us is the call of this step
    int64_t t_start_us  = 0;
    float   t_draft_us  = 0.0f;
    int     n_rows      = 0;
    int     n_tokens    = 0;
    std::vector<float> conf;
    int     n_calls     = 0;
    int     n_since_t0  = 0;
    int     n_rows_prev = -1;
    static constexpr float clip = 3.0f; // a time counts up to this multiple of its usual value
};

static float common_speculative_pmin_auto_accept_prob(const common_speculative_pmin_auto & a, float q) {
    const int i = std::min(9, (int) (q * 10.0f));
    return (a.a_bin[i] + 4.0f * q) / (a.n_bin[i] + 4.0f);
}

// time for each row; 8% of the step time until the steps have different lengths
static float common_speculative_pmin_auto_row_time(const common_speculative_pmin_auto & a) {
    const float mx = a.w > 0.0f ? a.sx / a.w : 0.0f;
    const float my = a.w > 0.0f ? a.sy / a.w : 0.0f;
    return std::max(0.0f, (a.sxy - a.w * mx * my + 10.0f * 0.08f * my) / (a.sxx - a.w * mx * mx + 10.0f));
}

static float common_speculative_pmin_auto_step_time(const common_speculative_pmin_auto & a, int n_rows) {
    return a.w > 0.0f ? a.sy / a.w + common_speculative_pmin_auto_row_time(a) * (n_rows - a.sx / a.w) : 0.0f;
}

static bool common_speculative_pmin_auto_begin_step(common_speculative_pmin_auto & a, float max_loss, int64_t t_now_us) {
    const int cap_steps = 8;

    if (a.t_start_us > 0) {
        float     t = (float) (t_now_us - a.t_start_us);
        const int n = std::max(1, a.n_tokens);
        float     t_charged;
        if (a.n_rows > 0 && a.n_tokens > 0) {
            const float t_usual = common_speculative_pmin_auto_step_time(a, a.n_rows);
            if (t_usual > 0.0f) {
                t = std::min(t, a.clip * t_usual);
            }
            t_charged = t;
            for (float * v : { &a.w, &a.sx, &a.sy, &a.sxx, &a.sxy }) {
                *v *= 0.98f;
            }
            a.w   += 1.0f;
            a.sx  += a.n_rows;
            a.sy  += t;
            a.sxx += a.n_rows * a.n_rows;
            a.sxy += a.n_rows * t;
            // n - 1 rows were accepted and row n was rejected; the rows after it were not tested
            for (int i = 0; i < (int) a.conf.size() && i < n; ++i) {
                const int k = std::min(9, (int) (a.conf[i] * 10.0f));
                a.n_bin[k] = 0.998f * a.n_bin[k] + 1.0f;
                a.a_bin[k] = 0.998f * a.a_bin[k] + (i < n - 1 ? 1.0f : 0.0f);
            }
        } else {
            const float t_call  = std::min(a.t_draft_us, a.clip * a.t_call_us);
            const float t_plain = a.t0_us > 0.0f ? std::min(t - a.t_draft_us, a.clip * a.t0_us) : t - a.t_draft_us;
            // the first step of a request and the step after a step with rows are slower than plain decode
            if (a.n_rows_prev == 0) {
                a.t0_us = a.t0_us > 0.0f ? 0.8f * a.t0_us + 0.2f * t_plain : t_plain;
                a.n_since_t0 = 0;
            }
            t         = t_plain + t_call;
            t_charged = (a.n_rows_prev > 0 ? t_plain : n * a.t0_us) + t_call;
        }
        a.n_rows_prev = a.n_rows > 0 && a.n_tokens > 0 ? a.n_rows : 0;
        a.t_sum = 0.95f * a.t_sum + t;
        a.n_sum = 0.95f * a.n_sum + n;
        if (a.t0_us > 0.0f) {
            a.credit_us = std::clamp(a.credit_us + n * a.t0_us * (1.0f + max_loss) - t_charged, -cap_steps * a.t0_us, cap_steps * a.t0_us);
        }
    }

    const float t_price = std::min(a.t_call_us, cap_steps * a.t0_us);
    if (a.t_start_us == 0) {
        // a request can pay one draft call, whatever credit the request before it left
        a.credit_us = std::max(a.credit_us, t_price);
    }

    a.t_start_us = t_now_us;
    a.t_draft_us = 0.0f;
    a.n_rows     = 0;
    a.n_tokens   = 0;
    a.conf.clear();
    // the first 8 draft calls start the fit; after 64 steps, steps without a draft call measure t0 again
    return a.t0_us > 0.0f && ++a.n_since_t0 < 64 && (a.n_calls < 8 || a.credit_us >= t_price);
}

static int common_speculative_pmin_auto_keep_rows(common_speculative_pmin_auto & a, const std::vector<float> & conf, int n_draft, int n_min, float t_draft_us) {
    a.t_draft_us = t_draft_us;
    a.t_call_us  = ++a.n_calls == 1 ? t_draft_us : a.n_calls == 2 ? std::min(a.t_call_us, t_draft_us) : 0.9f * a.t_call_us + 0.1f * std::min(t_draft_us, a.clip * a.t_call_us);
    a.n_rows     = n_draft;
    if (conf.empty() || n_draft <= 0) {
        return n_draft;
    }

    const float tau = a.t_sum / a.n_sum;
    const float c   = common_speculative_pmin_auto_row_time(a);

    int   n_keep = 0;
    float p_all  = 1.0f;
    float n_exp  = 0.0f;
    for (; n_keep < n_draft && n_keep < (int) conf.size(); ++n_keep) {
        const float p = common_speculative_pmin_auto_accept_prob(a, conf[n_keep]);
        if (n_keep >= std::max(1, n_min) && p_all * p * tau < c) {
            break;
        }
        p_all *= p;
        n_exp += p_all;
    }

    // rows that are not expected to pay are still verified while the credit covers them: they keep the fit and the bins current
    const float t_step = common_speculative_pmin_auto_step_time(a, n_keep);
    if (a.n_calls > 8 && n_exp * tau < t_step - a.t_call_us - a.t0_us && a.credit_us < t_step - a.t0_us) {
        n_keep = 0;
    }
    a.n_rows = n_keep;
    a.conf.assign(conf.begin(), conf.begin() + n_keep);
    return n_keep;
}

struct common_speculative {
    std::vector<common_speculative_config> configs; // resolved stage config for each implementation
    std::vector<std::unique_ptr<common_speculative_state>> impls; // list of implementations to use and their states
    common_speculative_checkpoint checkpoint;
    common_speculative_state * curr_impl = nullptr; // current implementation in use (for stats)
    std::unique_ptr<spec_tuner> tuner;
    int last_n_drafted = 0;
    int64_t t_step_start_us = 0;
    bool last_step_target_only = false;
    common_speculative_pmin_auto pmin_auto;
    float draft_temperature = 0.0f;
    uint32_t draft_seed = LLAMA_DEFAULT_SEED;
};

static bool common_speculative_stage_chain_matches(
        const std::vector<common_speculative_stage_params> & stages,
        const std::vector<common_speculative_config> & configs) {
    if (stages.size() != configs.size()) {
        return false;
    }

    for (size_t i = 0; i < stages.size(); ++i) {
        if (stages[i].type != configs[i].type) {
            return false;
        }
    }

    return true;
}

static common_params_speculative common_speculative_get_runtime_params(
        const common_speculative_config & config,
        const common_params_speculative & params,
        const common_speculative_stage_params & stage) {
    common_params_speculative result = config.params;

    result.type = config.type;
    result.n_max = stage.has_n_max_override() ? stage.n_max : params.n_max;
    result.n_min = stage.has_n_min_override() ? stage.n_min : params.n_min;
    result.p_min = stage.has_p_min_override() ? stage.p_min : params.p_min;
    result.p_min_auto = stage.has_p_min_auto();
    result.mtp_heads = stage.has_mtp_heads_override() ? stage.mtp_heads : params.mtp_heads;
    result.draft_temperature = params.draft_temperature;
    result.draft_seed = params.draft_seed;

    if (config.type == COMMON_SPECULATIVE_TYPE_SUFFIX) {
        result.suffix_min_match_len = stage.has_suffix_min_match_len_override()
            ? stage.suffix_min_match_len
            : params.suffix_min_match_len;
    }

    result.n_max = std::max(result.n_max, 0);
    result.n_min = std::max(0, std::min(result.n_min, result.n_max));
    result.mtp_heads = std::max(result.mtp_heads, 0);
    result.stages.clear();

    return result;
}

bool common_speculative_mtp_requires_fresh_warmup(const common_speculative * spec) {
    const auto * mtp_state = common_speculative_get_mtp_state(spec);
    if (mtp_state == nullptr || mtp_state->n_heads_model <= 1) {
        return false;
    }

    // drafting with more heads than the cached prefix was warmed with would read
    // never-written deeper-head cache rows; the caller must reprocess from position 0
    return mtp_state->resolved_heads() > mtp_state->mtp_warmed_heads && mtp_state->mtp_warmed_heads > 0;
}

void common_speculative_prepare_request(common_speculative * spec, common_params_speculative & params) {
    if (spec == nullptr) {
        return;
    }

    const auto runtime_stages = params.get_resolved_stages();
    const bool use_runtime_stage_overrides = common_speculative_stage_chain_matches(runtime_stages, spec->configs);

    for (size_t i = 0; i < spec->impls.size(); ++i) {
        auto * mtp_state = dynamic_cast<common_speculative_state_mtp *>(spec->impls[i].get());
        if (mtp_state == nullptr) {
            continue;
        }

        const auto & runtime_stage = use_runtime_stage_overrides ? runtime_stages[i] : spec->configs[i].stage;
        common_params_speculative impl_params = common_speculative_get_runtime_params(spec->configs[i], params, runtime_stage);
        impl_params.draft_temperature = spec->draft_temperature;
        impl_params.draft_seed = spec->draft_seed;
        mtp_state->mtp_heads_active = std::max<int32_t>(0, impl_params.mtp_heads);
    }
}

static common_ngram_map get_common_ngram_map(const common_speculative_config & config) {
    uint16_t size_key   = config.params.ngram_size_n;
    uint16_t size_value = config.params.ngram_size_m;
    bool     key_only   = (config.type == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K);
    uint16_t min_hits   = config.params.ngram_min_hits;

    return common_ngram_map(size_key, size_value, key_only, min_hits);
}

static common_speculative_state_ngram_cache create_state_ngram_cache(
        const std::string & path_static, const std::string & path_dynamic,
        const common_speculative_config & config) {
    // TODO bool param in common/common.h to set save_static/save_dynamic?
    bool save_static = false;
    bool save_dynamic = false;

    common_speculative_state_ngram_cache state(config.type, path_static, path_dynamic, save_dynamic, save_static);

    return state;
}

std::string common_speculative_type_name_str() {
    std::string result;
    for (size_t i = 0; i < common_speculative_types.size(); i++) {
        if (i > 0) {
            result += ", ";
        }
        result += common_speculative_type_to_str(common_speculative_types[i]);
    }
    return result;
}

std::string common_speculative_type_to_str(enum common_speculative_type type) {
    switch (type) {
        case COMMON_SPECULATIVE_TYPE_NONE:          return "none";
        case COMMON_SPECULATIVE_TYPE_DRAFT:         return "draft";
        case COMMON_SPECULATIVE_TYPE_DFLASH:        return "dflash";
        case COMMON_SPECULATIVE_TYPE_DSPARK:        return "dspark";
        case COMMON_SPECULATIVE_TYPE_MTP:           return "mtp";
        case COMMON_SPECULATIVE_TYPE_EAGLE3:        return "eagle3";
        case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:  return "ngram_simple";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:   return "ngram_map_k";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: return "ngram_map_k4v";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:     return "ngram_mod";
        case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:   return "ngram_cache";
        case COMMON_SPECULATIVE_TYPE_SUFFIX:        return "suffix";
        default:                                    return "unknown";
    }
}

enum common_speculative_type common_speculative_type_from_name(const std::string & name) {
    std::string normalized = name;
    std::replace(normalized.begin(), normalized.end(), '-', '_');

    const auto it = common_speculative_type_from_name_map.find(normalized);
    if (it == common_speculative_type_from_name_map.end()) {
        return COMMON_SPECULATIVE_TYPE_COUNT;
    }
    return it->second;
}

bool common_speculative_is_compat(llama_context * ctx_tgt) {
    bool res = true;

    const llama_model * model = llama_get_model(ctx_tgt);
    if (model != nullptr) {
        const std::string arch = llama_model_arch_string(model);
        if (arch == "lfm2moe") {
            LOG_WRN("%s: LFM2-MoE spec is lossless but the n-gram drafter accepts little here; usually not a win\n", __func__);
        }
    }

    llama_kv_cache_clear(ctx_tgt);

    // eval 2 tokens to check if the context is compatible
    std::vector<llama_token> tmp;
    tmp.push_back(0);
    tmp.push_back(0);

    int ret = llama_decode(ctx_tgt, llama_batch_get_one(tmp.data(), tmp.size(), 0, 0));
    if (ret != 0) {
        LOG_ERR("%s: llama_decode() failed: %d\n", __func__, ret);
        res = false;
        goto done;
    }

    // try to remove the last tokens
    if (!llama_kv_cache_seq_rm(ctx_tgt, 0, 1, -1)) {
        LOG_WRN("%s: the target context does not support partial sequence removal\n", __func__);
        res = false;
        goto done;
    }

done:
    llama_kv_cache_clear(ctx_tgt);
    llama_synchronize(ctx_tgt);

    return res;
}

bool common_speculative_needs_all_target_hidden(const common_speculative * spec) {
    const auto * mtp_state = common_speculative_get_mtp_state(spec);
    // gemma4-assistant: stateless, only the last target hidden row is needed
    if (mtp_state != nullptr && mtp_state->constant_draft_positions) {
        return false;
    }
    return true;
}

// initialization of the speculative decoding system
//
common_speculative * common_speculative_init(
        common_params_speculative & params,
        llama_context             * ctx_tgt) {
    std::string chain_error;
    if (!common_speculative_validate_chain(params, &chain_error)) {
        LOG_ERR("%s: invalid speculative stage chain: %s\n", __func__, chain_error.c_str());
        return nullptr;
    }

    const auto stages = params.get_resolved_stages();
    const llama_model * target_model = llama_get_model(ctx_tgt);
    const bool is_dsv4_target = llama_model_is_deepseek4(target_model);
    int32_t dsv4_dspark_query_capacity = 0;
    for (const auto & stage : stages) {
        if (stage.type != COMMON_SPECULATIVE_TYPE_DSPARK || !is_dsv4_target) {
            continue;
        }

        const int32_t stage_n_max = params.with_stage_overrides(stage).n_max;
        dsv4_dspark_query_capacity = std::max(dsv4_dspark_query_capacity, std::max(1, stage_n_max));
    }
    if (params.model_dft && llama_model_is_gemma4_mtp_assistant(params.model_dft)) {
        const bool has_draft_stage = std::any_of(stages.begin(), stages.end(), [](const common_speculative_stage_params & stage) {
            return stage.type == COMMON_SPECULATIVE_TYPE_DRAFT;
        });

        if (has_draft_stage) {
            LOG_ERR("%s: Gemma4 assistant models only support MTP stages; omit -md for self-spec-only runs or use -mtp/--spec-stage mtp for assistant-backed MTP\n", __func__);
            return nullptr;
        }
    }

    const bool has_dflash_stage = std::any_of(stages.begin(), stages.end(), [](const common_speculative_stage_params & stage) {
        return common_speculative_type_is_dflash_family(stage.type);
    });

    const bool needs_draft_ctx = std::any_of(stages.begin(), stages.end(), [&params](const common_speculative_stage_params & stage) {
        return stage.type == COMMON_SPECULATIVE_TYPE_DRAFT ||
               common_speculative_type_is_dflash_family(stage.type) ||
               (stage.type == COMMON_SPECULATIVE_TYPE_MTP && params.model_dft != nullptr);
    });

    llama_context * ctx_dft = nullptr;
    int32_t dflash_cross_ctx = 0;

    if (needs_draft_ctx) {
        if (!params.model_dft) {
            LOG_ERR("%s: draft speculative stage requires a loaded draft model\n", __func__);
            return nullptr;
        }

        llama_context_params cparams_dft = params.cparams_dft;

        if (has_dflash_stage) {
            if (!llama_model_share_dflash_io_tensors(params.model_dft, llama_get_model(ctx_tgt))) {
                LOG_ERR("%s: failed to share target IO tensors with DFlash draft model\n", __func__);
                return nullptr;
            }

            const int32_t block_size = llama_model_dflash_block_size(params.model_dft);
            if (block_size <= 0) {
                LOG_ERR("%s: invalid DFlash draft block size\n", __func__);
                return nullptr;
            }

            const int32_t query_capacity = std::max(block_size, dsv4_dspark_query_capacity);
            const int32_t target_ctx = std::max<int32_t>(1, llama_n_ctx(ctx_tgt));
            const int32_t requested_draft_ctx = cparams_dft.n_ctx > 0
                    ? (int32_t) cparams_dft.n_ctx : target_ctx;
            const int32_t effective_draft_ctx = std::min(target_ctx, requested_draft_ctx);
            if (requested_draft_ctx > target_ctx) {
                LOG_INF("%s: DFlash draft context %d exceeds target context %d, clamping to target capacity\n",
                        __func__, requested_draft_ctx, target_ctx);
            }
            const int32_t logical_cross_ctx = effective_draft_ctx - query_capacity;
            if (logical_cross_ctx <= 0) {
                LOG_ERR("%s: invalid DFlash draft context size draft=%d target=%d query_capacity=%d, draft context must exceed the query block\n",
                        __func__, requested_draft_ctx, target_ctx, query_capacity);
                return nullptr;
            }

            if (common_speculative_is_dflash2(params.model_dft)) {
                params.p_min = 0.5f;
            }

            cparams_dft.n_ctx = (uint32_t) effective_draft_ctx;
            cparams_dft.dflash_query_capacity = query_capacity;
        }

        if (!has_dflash_stage && !llama_model_share_qwen4exp_mtp_tensors(
                    params.model_dft, llama_get_model(ctx_tgt))) {
            LOG_ERR("%s: failed to share target IO tensors with the qwen4exp shared MTP companion\n", __func__);
            return nullptr;
        }

        ctx_dft = llama_init_from_model(params.model_dft, cparams_dft);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s", "failed to create draft context\n");
            return nullptr;
        }
        if (has_dflash_stage) {
            dflash_cross_ctx = llama_get_dflash_visible_cross_ctx(ctx_dft);
            if (dflash_cross_ctx <= 0) {
                LOG_ERR("%s: DFlash context did not expose a valid resolved physical cross-context\n", __func__);
                llama_free(ctx_dft);
                return nullptr;
            }
        }
    }

    // Compute the implementations to use based on the resolved stage chain.
    std::vector<common_speculative_config> configs = {};
    configs.reserve(stages.size());

    for (const auto & stage : stages) {
        common_params_speculative stage_params = params.with_stage_overrides(stage);

        if (stage.type == COMMON_SPECULATIVE_TYPE_NGRAM_MOD && !stage_params.ngram_mod) {
            stage_params.ngram_mod = std::make_shared<common_ngram_mod>(stage_params.ngram_size_n, 4*1024*1024);

            LOG_INF("%s: initialized ngram_mod with n=%d, size=%zu (%.3f MB)\n", __func__,
                    stage_params.ngram_size_n, stage_params.ngram_mod->size(),
                    (float)(stage_params.ngram_mod->size_bytes())/1024/1024);

            if (stage_params.ngram_size_n < 16) {
                LOG_WRN("%s: ngram_mod n=%d is too small - poor quality is possible, see: https://github.com/ggml-org/llama.cpp/pull/19164\n", __func__, stage_params.ngram_size_n);
            }
        }

        configs.push_back(common_speculative_config(stage, stage_params));
    }

    if (!configs.empty() && common_speculative_needs_checkpoint(target_model)) {
        const int ckpt_tokens = std::max(1, params.get_max_stage_n_max() + 1);
        const int actual_mode = llama_spec_ckpt_init(ctx_tgt, spec_ckpt, params.spec_ckpt_mode, ckpt_tokens);
        if (actual_mode == LLAMA_SPEC_CKPT_NONE) {
            LOG_ERR("%s: failed to prepare speculative checkpoint mode '%s' during speculative init (max_tokens=%d)\n",
                    __func__,
                    params.spec_ckpt_mode == LLAMA_SPEC_CKPT_PER_STEP ? "per-step" :
                    params.spec_ckpt_mode == LLAMA_SPEC_CKPT_GPU_FALLBACK ? "gpu-fallback" :
                    params.spec_ckpt_mode == LLAMA_SPEC_CKPT_CPU ? "cpu" : "auto",
                    ckpt_tokens);
            if (ctx_dft != nullptr) {
                llama_free(ctx_dft);
            }
            return nullptr;
        }
        llama_spec_ckpt_discard(ctx_tgt, spec_ckpt);
        params.spec_ckpt_mode = actual_mode;
    }

    std::vector<std::unique_ptr<common_speculative_state>> impls = {};

    for (const common_speculative_config & config : configs) {
        LOG_DBG("%s: adding implementation %s\n", __func__, common_speculative_type_to_str(config.type).c_str());
        switch (config.type) {
            case COMMON_SPECULATIVE_TYPE_NONE:
                break;
            case COMMON_SPECULATIVE_TYPE_DRAFT: {
                impls.push_back(std::make_unique<common_speculative_state_draft>(config.type,
                    /* .ctx_tgt      = */ ctx_tgt,
                    /* .ctx_dft      = */ ctx_dft,
                    /* .replacements = */ config.params.replacements
                ));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DSPARK: {
                const int32_t query_capacity = config.type == COMMON_SPECULATIVE_TYPE_DSPARK && is_dsv4_target
                    ? std::max(1, dsv4_dspark_query_capacity)
                    : 0;
                auto state = std::make_unique<common_speculative_state_dflash>(
                    config.type,
                    ctx_tgt,
                    ctx_dft,
                    dflash_cross_ctx,
                    query_capacity,
                    config.params.n_max);
                if (!state->ready) {
                    LOG_ERR("%s: failed to initialize %s speculative state\n", __func__,
                            common_speculative_type_to_str(config.type).c_str());
                    return nullptr;
                }
                if (config.stage.has_p_min_auto() && !state->is_dflash2) {
                    LOG_ERR("%s: p_min=auto needs a DFlash2 drafter\n", __func__);
                    return nullptr;
                }
                impls.push_back(std::move(state));
                ctx_dft = nullptr;
                break;
            }
            case COMMON_SPECULATIVE_TYPE_MTP: {
                llama_context * ctx_mtp = ctx_dft;
                if (!ctx_mtp) {
                    const llama_model * model = llama_get_model(ctx_tgt);
                    ctx_mtp = llama_init_from_model(const_cast<llama_model *>(model), config.params.cparams_dft);
                    if (!ctx_mtp) {
                        LOG_ERR("%s: failed to create MTP context\n", __func__);
                        return nullptr;
                    }
                }
                ctx_dft = nullptr;

                const bool use_constant_draft_positions = llama_model_is_gemma4_mtp_assistant(llama_get_model(ctx_mtp));
                impls.push_back(std::make_unique<common_speculative_state_mtp>(
                    config.type, ctx_tgt, ctx_mtp, use_constant_draft_positions));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_EAGLE3: {
                impls.push_back(std::make_unique<common_speculative_state_eagle3>(config.type));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE: {
                common_ngram_map ngram_map = get_common_ngram_map(config);

                uint16_t ngram_size_key   = ngram_map.size_key;
                uint16_t mgram_size_value = ngram_map.size_value;

                auto config_simple = common_ngram_simple_config {
                    /* .size_ngram      = */ ngram_size_key,
                    /* .size_mgram      = */ mgram_size_value
                };
                auto state = std::make_unique<common_speculative_state_ngram_simple>(
                    /* .type            = */ config.type,
                    /* .state           = */ config_simple
                );
                impls.push_back(std::move(state));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: {
                impls.push_back(std::make_unique<common_speculative_state_ngram_map_k>(
                    (config.type),
                    get_common_ngram_map(config)
                ));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD: {
                GGML_ASSERT(config.params.ngram_mod);
                impls.push_back(std::make_unique<common_speculative_state_ngram_mod>(config.type, *config.params.ngram_mod));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE: {
                auto state = create_state_ngram_cache(
                        config.params.lookup_cache_static, config.params.lookup_cache_dynamic, config);
                impls.push_back(std::make_unique<common_speculative_state_ngram_cache>(state));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_SUFFIX: {
                int depth = config.params.suffix_max_depth > 0 ? config.params.suffix_max_depth : 64;
                const llama_model * model = llama_get_model(ctx_tgt);
                impls.push_back(std::make_unique<common_speculative_state_suffix>(
                    config.type, depth, config.params.suffix_corpus, model));
                break;
            }
            default:
                break;
        }
    }

    if (impls.empty()) {
        LOG_WRN("%s", "no implementations specified for speculative decoding\n");
        return nullptr;
    }

    auto * result = new common_speculative {
        /* .configs = */ std::move(configs),
        /* .impls = */ std::move(impls)
    };
    common_speculative_prepare_request(result, params);

    // initialize autotune if requested
    if (params.autotune && params.has_composite_stage_chain()) {
        LOG_WRN("Autotune disabled — explicit speculative stage chains are not supported yet\n");
    } else if (params.autotune && result->configs[0].stage.has_p_min_auto()) {
        LOG_WRN("Autotune disabled — p_min=auto sets the draft length\n");
        params.autotune = false;
    } else if (params.autotune && !result->impls.empty()) {
        auto actual_type = result->impls[0]->type;
        if (actual_type != COMMON_SPECULATIVE_TYPE_NONE &&
            actual_type != COMMON_SPECULATIVE_TYPE_EAGLE3 &&
            actual_type != COMMON_SPECULATIVE_TYPE_DSPARK) {
            result->tuner = std::make_unique<spec_tuner>();
            result->tuner->init(actual_type, result->configs[0].params, llama_get_model(ctx_tgt));
            LOG_DBG("Autotune initialized for %s, tuning %zu parameters\n",
                    common_speculative_type_to_str(actual_type).c_str(),
                    result->tuner->coords.size());
        } else {
            LOG_WRN("Autotune disabled — speculative type %s is not supported for autotuning\n",
                    common_speculative_type_to_str(actual_type).c_str());
        }
    }

    return result;
}

void common_speculative_free(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    spec->checkpoint.clear();
    delete spec;
}

void common_speculative_begin(common_speculative * spec, const llama_tokens & prompt) {
    if (spec == nullptr) {
        return;
    }

    spec->pmin_auto.t_start_us = 0;
    spec->pmin_auto.n_rows_prev = -1;

    for (auto & impl : spec->impls) {
        common_time_meas tm(impl->t_begin_us, !impl->gen_perf);
        impl->begin(prompt);
        impl->n_call_begin++;
    }
}

void common_speculative_prepare_dflash_prefill(
        common_speculative * spec,
        const common_params_speculative & params,
        int32_t n_draft_max) {
    if (spec == nullptr || n_draft_max <= 0 || params.autotune ||
            (spec->tuner != nullptr && spec->tuner->enabled) ||
            spec->configs.size() != 1 ||
            !common_speculative_type_is_dflash_family(spec->configs[0].type)) {
        return;
    }

    const auto runtime_stages = params.get_resolved_stages();
    if (runtime_stages.size() != 1 || spec->impls.size() != 1 ||
            !common_speculative_stage_chain_matches(runtime_stages, spec->configs)) {
        return;
    }

    const common_params_speculative impl_params =
            common_speculative_get_runtime_params(spec->configs[0], params, runtime_stages[0]);
    if (impl_params.n_max <= 0) {
        return;
    }

    auto * dflash_state = dynamic_cast<common_speculative_state_dflash *>(spec->impls[0].get());
    if (dflash_state == nullptr) {
        return;
    }

    dflash_state->prepare_prefill();
}

llama_tokens common_speculative_draft(
        common_speculative * spec,
        common_params_speculative & params,
        const llama_tokens & prompt_tgt, // specified in target model vocab
        llama_token id_last,
        llama_pos draft_base_pos,
        llama_seq_id draft_seq_id) {
    llama_tokens result;

    spec->t_step_start_us = ggml_time_us();
    spec->last_step_target_only = false;

    const auto runtime_stages = params.get_resolved_stages();
    const bool use_runtime_stage_overrides = common_speculative_stage_chain_matches(runtime_stages, spec->configs);

    bool p_min_auto = false;
    for (size_t i = 0; i < spec->impls.size(); ++i) {
        p_min_auto |= spec->impls[i]->type == COMMON_SPECULATIVE_TYPE_DFLASH && (use_runtime_stage_overrides ? runtime_stages[i] : spec->configs[i].stage).has_p_min_auto();
    }
    const bool draft_allowed = !p_min_auto || common_speculative_pmin_auto_begin_step(spec->pmin_auto, params.max_loss, spec->t_step_start_us);

    // apply autotune proposal if enabled
    if (spec->tuner && spec->tuner->enabled && !p_min_auto) {
        spec->tuner->propose(params);
    }

    spec->curr_impl = nullptr; // reset current implementation

    for (size_t i = 0; i < spec->impls.size(); ++i) {
        auto & impl = spec->impls[i];
        const auto & runtime_stage = use_runtime_stage_overrides ? runtime_stages[i] : spec->configs[i].stage;
        common_params_speculative impl_params = common_speculative_get_runtime_params(spec->configs[i], params, runtime_stage);
        impl_params.draft_temperature = spec->draft_temperature;
        impl_params.draft_seed = spec->draft_seed;
        if (spec->tuner && spec->tuner->enabled && !p_min_auto && impl->type == COMMON_SPECULATIVE_TYPE_DFLASH) {
            impl_params.n_max = params.n_max;
        }
        result.clear();

        if (impl->type == COMMON_SPECULATIVE_TYPE_DFLASH &&
                (!draft_allowed || (spec->tuner && spec->tuner->has_dflash_target_only_arm() && impl_params.n_max == 0))) {
            spec->curr_impl = impl.get();
            spec->last_step_target_only = true;
            LOG_DBG("%s: selected DFlash target-only arm\n", __func__);
            break;
        }

        {
            common_time_meas tm(impl->t_draft_us, !impl->gen_perf);
            impl->draft(impl_params, prompt_tgt, id_last, draft_base_pos, draft_seq_id, result);
            impl->n_call_draft++;
        }

        if (impl_params.p_min_auto && impl->type == COMMON_SPECULATIVE_TYPE_DFLASH) {
            const auto & conf    = static_cast<common_speculative_state_dflash *>(impl.get())->draft_conf;
            const bool   drafted = !result.empty();
            result.resize(common_speculative_pmin_auto_keep_rows(spec->pmin_auto, conf, (int) result.size(), impl_params.n_min, (float) (ggml_time_us() - spec->t_step_start_us)));
            if (drafted && result.empty()) {
                spec->curr_impl = impl.get();
                spec->last_step_target_only = true;
                break;
            }
        }

        if (result.empty()) {
            continue;
        }

        if (common_speculative_type_is_self_spec(impl->type) && impl_params.n_min > 0 && (int)result.size() < impl_params.n_min) {
            LOG_DBG("%s: impl %s drafted %zu tokens, below fallback threshold %d - trying next implementation\n",
                    __func__, common_speculative_type_to_str(impl->type).c_str(), result.size(), impl_params.n_min);
            result.clear();
            continue;
        }
        LOG_DBG("%s: called impl %s, hist size = %zu, call_count = %zu, gen = %zu\n", __func__,
                common_speculative_type_to_str(impl.get()->type).c_str(), prompt_tgt.size(),
                impl.get()->n_call_draft, result.size());

        spec->curr_impl = impl.get();
        impl->n_gen_drafts++;
        impl->n_gen_tokens += result.size();
        impl->drafted_by_position.resize(std::max(impl->drafted_by_position.size(), result.size()));
        impl->accepted_by_position.resize(impl->drafted_by_position.size());
        for (size_t i = 0; i < result.size(); ++i) {
            impl->drafted_by_position[i]++;
        }

        break; // We have a draft, so break out of the loop and return it.
    }

    // store draft count for tuner feedback
    if (spec->tuner && spec->tuner->enabled) {
        spec->last_n_drafted = (int)result.size();
    }
    if (p_min_auto) {
        spec->t_step_start_us = 0; // not a step of the tuner
    }

    return result;
}

void common_speculative_accept(common_speculative * spec, uint16_t n_accepted) {
    if (spec->tuner && spec->tuner->enabled && spec->t_step_start_us > 0) {
        int64_t step_time_us = ggml_time_us() - spec->t_step_start_us;
        double step_tps = (step_time_us > 100)
            ? (n_accepted + 1.0) * 1e6 / (double)step_time_us
            : 0.0;
        spec->tuner->accept_feedback(n_accepted, spec->last_n_drafted, step_tps);
        spec->t_step_start_us = 0;
    }

    common_speculative_state * impl = spec->curr_impl;

    if (!impl) {
        return;
    }

    {
        common_time_meas tm(impl->t_accept_us, !impl->gen_perf);
        if (n_accepted > 0) {
            impl->n_acc_drafts++;
            impl->n_acc_tokens += n_accepted;

            const size_t n_accepted_positions = std::min<size_t>(n_accepted, impl->drafted_by_position.size());
            impl->accepted_by_position.resize(std::max(impl->accepted_by_position.size(), n_accepted_positions));
            for (size_t i = 0; i < n_accepted_positions; ++i) {
                impl->accepted_by_position[i]++;
            }
        }

        impl->accept(n_accepted);
        impl->n_call_accept++;
    }

    if (impl->type != COMMON_SPECULATIVE_TYPE_MTP) {
        if (auto * mtp_state = common_speculative_get_mtp_state(spec); mtp_state != nullptr) {
            mtp_invalidate_cached_drafts(*mtp_state);
        }
    }
}

static bool common_speculative_has_type(const common_speculative * spec, common_speculative_type type) {
    if (spec == nullptr) {
        return false;
    }

    return std::any_of(spec->configs.begin(), spec->configs.end(), [type](const common_speculative_config & config) {
        return config.type == type;
    });
}

bool common_speculative_has_dflash2(const common_speculative * spec) {
    const auto * dflash_state = common_speculative_get_dflash_state(spec);
    return dflash_state != nullptr && dflash_state->is_dflash2;
}

static bool common_speculative_has_dflash_family(const common_speculative * spec) {
    if (spec == nullptr) {
        return false;
    }

    return std::any_of(spec->configs.begin(), spec->configs.end(), [](const common_speculative_config & config) {
        return common_speculative_type_is_dflash_family(config.type);
    });
}

static int common_speculative_ctx_mtp_n_embd(llama_context * ctx) {
    return ctx ? (int) llama_mtp_state_n_embd(ctx) : 0;
}

static bool common_speculative_batch_token_has_seq_id(
        const llama_batch & batch,
        int token_index,
        llama_seq_id seq_id) {
    if (batch.n_seq_id == nullptr || batch.seq_id == nullptr || batch.n_seq_id[token_index] <= 0 || batch.seq_id[token_index] == nullptr) {
        return false;
    }

    for (int i = 0; i < batch.n_seq_id[token_index]; ++i) {
        if (batch.seq_id[token_index][i] == seq_id) {
            return true;
        }
    }

    return false;
}

static bool common_speculative_batch_is_exact_single_seq(
        const llama_batch & batch,
        llama_seq_id seq_id) {
    if (batch.n_tokens <= 0 || batch.n_seq_id == nullptr || batch.seq_id == nullptr) {
        return false;
    }

    for (int i = 0; i < batch.n_tokens; ++i) {
        if (batch.n_seq_id[i] != 1 || batch.seq_id[i] == nullptr || batch.seq_id[i][0] != seq_id) {
            return false;
        }
    }

    return true;
}

static int common_speculative_copy_seq_batch(
        const llama_batch & batch,
        llama_seq_id seq_id,
        llama_batch & seq_batch) {
    if (batch.token == nullptr || batch.pos == nullptr) {
        return -1;
    }

    if (batch.n_tokens < 1) {
        return 0;
    }

    std::vector<int> token_indices;
    token_indices.reserve(batch.n_tokens);
    for (int i = 0; i < batch.n_tokens; ++i) {
        if (common_speculative_batch_token_has_seq_id(batch, i, seq_id)) {
            token_indices.push_back(i);
        }
    }

    if (token_indices.empty()) {
        return 0;
    }

    seq_batch = llama_batch_init((int) token_indices.size(), 0, 1);
    for (const int i : token_indices) {
        common_batch_add(seq_batch, batch.token[i], batch.pos[i], { seq_id }, batch.logits != nullptr && batch.logits[i]);
    }

    return (int) token_indices.size();
}

static bool common_speculative_feature_view_copy_batch_rows(
        const common_speculative_feature_view & view,
        const llama_batch & batch,
        llama_seq_id seq_id,
        std::vector<float> * hidden_rows) {
    if (hidden_rows == nullptr || view.kind != COMMON_SPECULATIVE_FEATURE_HIDDEN_STATE || view.width <= 0 || batch.n_tokens <= 0 || batch.pos == nullptr) {
        return false;
    }

    std::unordered_map<llama_pos, const float *> rows_by_pos;
    rows_by_pos.reserve(view.rows.size());
    for (const auto & row : view.rows) {
        if (row.seq_id == seq_id && row.data != nullptr) {
            rows_by_pos[row.pos] = row.data;
        }
    }

    hidden_rows->clear();
    hidden_rows->reserve((size_t) batch.n_tokens * view.width);
    for (int i = 0; i < batch.n_tokens; ++i) {
        auto it = rows_by_pos.find(batch.pos[i]);
        if (it == rows_by_pos.end()) {
            hidden_rows->clear();
            return false;
        }

        hidden_rows->insert(hidden_rows->end(), it->second, it->second + view.width);
    }

    return hidden_rows->size() == (size_t) batch.n_tokens * view.width;
}

static bool common_speculative_capture_target_features(
        common_speculative * spec,
        const common_speculative_feature_view & features);

static bool common_speculative_feature_view_from_hidden_rows(
        const std::vector<float> & hidden_rows,
        int32_t width,
        llama_seq_id seq_id,
        llama_pos pos_base,
        common_speculative_feature_view & view) {
    view = {};
    view.kind = COMMON_SPECULATIVE_FEATURE_HIDDEN_STATE;
    view.width = width;

    if (width <= 0 || hidden_rows.empty() || hidden_rows.size() % (size_t) width != 0) {
        return false;
    }

    const size_t n_rows = hidden_rows.size() / (size_t) width;
    view.packed_data = hidden_rows.data();
    view.rows.reserve(n_rows);
    for (size_t i = 0; i < n_rows; ++i) {
        view.rows.push_back({
            /* .seq_id = */ seq_id,
            /* .pos    = */ pos_base + (llama_pos) i,
            /* .data   = */ hidden_rows.data() + i * (size_t) width,
        });
    }

    return true;
}

static bool common_speculative_collect_target_batch_features(
        const common_speculative * spec,
        llama_context * ctx,
        const llama_batch & batch,
        common_speculative_feature_view & features) {
    features = {};
    if (common_speculative_has_dflash_family(spec)) {
        return llama_spec_get_dflash_feature_view(ctx, batch, features);
    }

    if (!common_speculative_has_type(spec, COMMON_SPECULATIVE_TYPE_MTP)) {
        return true;
    }

    if (!llama_spec_get_hidden_feature_view(ctx, batch, features)) {
        return false;
    }

    return true;
}

static bool common_speculative_collect_target_seq_batch_features(
        const common_speculative * spec,
        llama_context * ctx,
        const llama_batch & batch,
        llama_seq_id seq_id,
        common_speculative_feature_view & features) {
    features = {};
    if (common_speculative_has_dflash_family(spec)) {
        return llama_spec_get_dflash_feature_view_for_seq(ctx, batch, seq_id, features);
    }

    if (!common_speculative_has_type(spec, COMMON_SPECULATIVE_TYPE_MTP)) {
        return true;
    }

    if (!llama_spec_get_hidden_feature_view_for_seq(ctx, batch, seq_id, features)) {
        return false;
    }

    return true;
}

bool common_speculative_capture_output_hidden(
        common_speculative * spec,
        llama_context * ctx,
        int32_t output_index,
        llama_seq_id seq_id,
        llama_pos pos) {
    if (!common_speculative_has_type(spec, COMMON_SPECULATIVE_TYPE_MTP)) {
        return true;
    }

    common_speculative_feature_view features;
    if (!llama_spec_get_hidden_feature_view_from_output_index(ctx, output_index, seq_id, pos, features)) {
        return false;
    }

    return common_speculative_capture_target_features(spec, features);
}

bool common_speculative_ensure_sequence_hidden(
        common_speculative * spec,
        llama_context * ctx,
        llama_seq_id seq_id,
        llama_pos pos) {
    if (!common_speculative_has_type(spec, COMMON_SPECULATIVE_TYPE_MTP) || common_speculative_has_sequence_hidden(spec, seq_id)) {
        return true;
    }

    return common_speculative_capture_output_hidden(spec, ctx, -1, seq_id, pos);
}

common_speculative_draft_result common_speculative_draft_ex(
        common_speculative * spec,
        llama_context * ctx,
        common_params_speculative & params,
        const llama_tokens & prompt_tgt,
        llama_token id_last,
        llama_pos draft_base_pos,
        llama_seq_id draft_seq_id,
        const common_params_sampling * sampling) {
    common_speculative_draft_result result = {};

    if (spec != nullptr) {
        spec->draft_temperature = sampling != nullptr ? sampling->temp : 0.0f;
        spec->draft_seed = sampling != nullptr ? sampling->seed : LLAMA_DEFAULT_SEED;
    }

    if (common_speculative_has_type(spec, COMMON_SPECULATIVE_TYPE_MTP)) {
        if (!common_speculative_ensure_sequence_hidden(spec, ctx, draft_seq_id, draft_base_pos - 1)) {
            LOG_ERR("%s: seq_id=%d MTP hidden state is empty during speculation\n",
                    __func__, (int) draft_seq_id);
            return result;
        }
    }

    result.tokens = common_speculative_draft(
        spec,
        params,
        prompt_tgt,
        id_last,
        draft_base_pos,
        draft_seq_id);
    result.type = spec != nullptr && spec->curr_impl != nullptr
        ? spec->curr_impl->type
        : COMMON_SPECULATIVE_TYPE_NONE;
    result.target_only = spec != nullptr && spec->last_step_target_only;

    if (spec != nullptr && spec->curr_impl != nullptr && !result.target_only &&
            spec->curr_impl->type == COMMON_SPECULATIVE_TYPE_DFLASH) {
        if (auto * dflash_state = common_speculative_get_dflash_state(spec); dflash_state != nullptr) {
            result.proposal_dists = dflash_state->proposal_dists;
            result.proposal_dists.resize(std::min(result.proposal_dists.size(), result.tokens.size()));
        }
    }

    return result;
}

int common_speculative_get_configured_n_max(const common_speculative * spec) {
    if (spec == nullptr || spec->tuner == nullptr || !spec->tuner->has_dflash_target_only_arm()) {
        return 0;
    }
    return spec->tuner->configured_n_max;
}

static bool common_speculative_has_target_features(const common_speculative * spec) {
    if (spec == nullptr) {
        return false;
    }

    return std::any_of(spec->configs.begin(), spec->configs.end(), [](const common_speculative_config & config) {
        return common_speculative_type_uses_target_features(config.type);
    });
}

// parse --draft-params into draft model/context parameters
static bool common_speculative_parse_params(const std::string & args, gpt_params & out, bool print_usage) {
    auto [argc, argv] = parse_command_line("llama " + args);
    const bool ok = gpt_params_parse(argc, argv, out);
    if (!ok && print_usage) {
        gpt_params_print_usage(argc, argv, out);
    }
    free_command_line(argc, argv);
    return ok;
}

void common_speculative_reset_draft_offload_defaults(gpt_params & params) {
    params.ncmoe = 0;
    params.tensor_buft_overrides.clear();
    params.offload_policy.clear();
    params.moe_cache_size = 0;
    params.ngram_file.clear();
}

// apply -td/--threads-draft to a draft params copy
void common_speculative_apply_draft_threads(const common_params_speculative & spec, gpt_params & out) {
    if (spec.n_threads > 0) {
        out.n_threads = spec.n_threads;
        if (spec.n_threads_batch <= 0) {
            out.n_threads_batch = spec.n_threads; // follow -td
        }
    }
    if (spec.n_threads_batch > 0) {
        out.n_threads_batch = spec.n_threads_batch;
    }
}

// store the draft affinity from parsed --draft-params
static void common_speculative_apply_draft_affinity(const gpt_params & parsed, common_params_speculative & params) {
    if (!parsed.cpu_affinity_configured) {
        return;
    }
    // --cpu-affinity = hybrid E-cores
    params.cpu_affinity = parsed.cpu_affinity_auto
        ? cpu_affinity_resolve_draft({}, true)
        : cpu_affinity_resolve_draft(parsed.cpu_affinity, false);
    params.cpu_affinity_configured = true;
    if (params.cpu_affinity.empty()) {
        if (parsed.cpu_affinity_auto) {
            LOG_WRN("%s: no efficiency cores available for the draft affinity\n", __func__);
        }
    } else {
        std::string cpus;
        for (size_t i = 0; i < params.cpu_affinity.size(); ++i) {
            cpus += (i == 0 ? "" : ",") + std::to_string(params.cpu_affinity[i]);
        }
        LOG_INF("%s: draft CPU affinity: %s\n", __func__, cpus.c_str());
    }
    const int n_dft_threads = parsed.n_threads > 0 ? parsed.n_threads : (int) params.cpu_affinity.size();
    if (!params.cpu_affinity.empty() && n_dft_threads > (int) params.cpu_affinity.size()) {
        LOG_WRN("%s: draft uses %d threads on %zu pinned CPUs; consider -t %zu in --draft-params\n",
                __func__, n_dft_threads, params.cpu_affinity.size(), params.cpu_affinity.size());
    }
}

bool common_speculative_load_draft_model(
        common_params_speculative & params,
        const gpt_params         & params_base,
        const llama_model        * model) {
    // without -md, a looped model drafts for itself with one loop
    const bool self_draft = !params.has_dft();

    // never inherit the target affinity flags into the draft copy
    params.cpu_affinity.clear();
    params.cpu_affinity_configured = false;

    gpt_params params_dft = params_base;
    common_speculative_reset_draft_offload_defaults(params_dft);
    params_dft.cpu_affinity.clear();
    params_dft.cpu_affinity_auto = false;
    params_dft.cpu_affinity_configured = false;
    if (params.has_stage_type(COMMON_SPECULATIVE_TYPE_MTP)) {
        params_dft.has_mtp = true;
    }
    params_dft.devices          = params.devices.empty() ? params_base.devices : params.devices;
    params_dft.model            = params.model;
    params_dft.n_gpu_layers     = params.n_gpu_layers;
    params_dft.cache_type_k     = params.cache_type_k.empty() ? params_base.cache_type_k : params.cache_type_k;
    params_dft.cache_type_v     = params.cache_type_v.empty() ? params_base.cache_type_v : params.cache_type_v;


    LOG_INF("%s: draft uses isolated CPU-MoE/tensor/offload defaults\n", __func__);

    if (!params.params.empty()) {
        while (!params_dft.kv_overrides.empty() && params_dft.kv_overrides.back().key[0] == 0) {
            params_dft.kv_overrides.pop_back();
        }
        while (!params_dft.tensor_buft_overrides.empty() && params_dft.tensor_buft_overrides.back().pattern == nullptr) {
            params_dft.tensor_buft_overrides.pop_back();
        }
        while (params_dft.fit_margin_array.size() >= 2 &&
                params_dft.fit_margin_array[params_dft.fit_margin_array.size()-2] == -1 &&
                params_dft.fit_margin_array.back() == 0) {
            params_dft.fit_margin_array.pop_back();
            params_dft.fit_margin_array.pop_back();
        }
        if (!common_speculative_parse_params(params.params, params_dft, true)) {
            return false;
        }
    }
    common_speculative_apply_draft_threads(params, params_dft);
    common_speculative_apply_draft_affinity(params_dft, params);

    if (!self_draft) {
        LOG_INF("%s: loading draft model '%s'\n", __func__, params_dft.model.c_str());
    }

    if (params.has_dflash_family_stage() && params.n_ctx > 0) {
        params_dft.n_ctx = params.n_ctx;
    }
    if (params.has_dflash_family_stage() && params_dft.n_gpu_layers < 0) {
        params_dft.n_gpu_layers = params_base.n_gpu_layers;
    }
    if (params_dft.n_ctx == 0) {
        params_dft.n_ctx = params.n_ctx > 0 ? params.n_ctx : params_base.n_ctx / params_base.n_parallel;
    }
    params_dft.n_parallel = 1;

    params.mparams_dft.path = params_dft.model;

    llama_model * loaded_model = nullptr;
    if (self_draft) {
        loaded_model = llama_model_get_loop_draft(model);
    } else {
        llama_model_params mparams_dft = common_model_params_to_llama(params_dft);
        loaded_model = llama_model_load_from_file(params_dft.model.c_str(), mparams_dft);
        if (loaded_model == nullptr) {
            LOG_ERR("%s: failed to load draft model '%s'\n", __func__, params.model.c_str());
            return false;
        }
    }

    params.model_dft = loaded_model;
    params.cparams_dft = common_context_params_to_llama(params_dft);
    params.cparams_dft.moe_cache_size = 0;
    params.cuda_params = params_dft.cuda_params;
    params.offload_policy = params_dft.offload_policy;
    params.cparams_dft.cuda_params    = params.cuda_params.empty()    ? nullptr : (void *) params.cuda_params.data();
    params.cparams_dft.offload_policy = params.offload_policy.empty() ? nullptr : (void *) &params.offload_policy;
    // draft affinity; inherits the target one when not requested
    const std::vector<int32_t> & cpu_affinity_dft = params.cpu_affinity_configured
        ? params.cpu_affinity
        : params_base.cpu_affinity;
    params.cparams_dft.cpu_affinity   = cpu_affinity_dft.empty() ? nullptr : cpu_affinity_dft.data();
    params.cparams_dft.n_cpu_affinity = (int32_t) cpu_affinity_dft.size();
    return true;
}

bool common_speculative_prepare_mtp_runtime(
        common_params_speculative & params,
        const gpt_params         & params_base,
        const llama_model        * model,
        bool                       has_external_mtp) {
    if (!params.has_stage_type(COMMON_SPECULATIVE_TYPE_MTP)) {
        return false;
    }

    const enum llama_mtp_package target_package = llama_model_mtp_package(model);
    const bool has_embedded_mtp = target_package == LLAMA_MTP_PACKAGE_EMBEDDED;
    if (target_package == LLAMA_MTP_PACKAGE_COMPANION ||
        target_package == LLAMA_MTP_PACKAGE_INVALID) {
        LOG_ERR("%s: the target GGUF is an MTP companion or invalid package, load a complete target model instead\n",
                __func__);
        return false;
    }
    if (target_package == LLAMA_MTP_PACKAGE_TARGET_ONLY && !has_external_mtp) {
        LOG_ERR("%s: target GGUF contains no MTP tail, provide a matching predictor-only companion with -md\n",
                __func__);
        return false;
    }

    if (llama_model_is_step35(model) && has_embedded_mtp &&
        !llama_model_step35_has_nextn_weights(model)) {
        LOG_ERR("%s: Step target is missing one or more complete MTP heads\n", __func__);
        return false;
    }
    if (!has_external_mtp && !has_embedded_mtp) {
        LOG_ERR("%s: MTP speculative stage requested, but the target package is not a complete embedded MTP model\n",
                __func__);
        return false;
    }

    if (!has_external_mtp) {
        gpt_params params_mtp = params_base;
        params_mtp.pooling_type = LLAMA_POOLING_TYPE_NONE;
        common_speculative_apply_draft_threads(params, params_mtp);
        params.cparams_dft = common_context_params_to_llama(params_mtp);
        params.cparams_dft.moe_cache_size = 0;
        params.cuda_params = params_mtp.cuda_params;
        params.offload_policy = params_mtp.offload_policy;
        params.cparams_dft.cuda_params    = params.cuda_params.empty()    ? nullptr : (void *) params.cuda_params.data();
        params.cparams_dft.offload_policy = params.offload_policy.empty() ? nullptr : (void *) &params.offload_policy;
        // same draft affinity as the external draft path
        const std::vector<int32_t> & cpu_affinity_dft = params.cpu_affinity_configured
            ? params.cpu_affinity
            : params_base.cpu_affinity;
        params.cparams_dft.cpu_affinity   = cpu_affinity_dft.empty() ? nullptr : cpu_affinity_dft.data();
        params.cparams_dft.n_cpu_affinity = (int32_t) cpu_affinity_dft.size();
    }

    params.cparams_dft.mtp         = true;
    params.cparams_dft.mtp_op_type = MTP_OP_WARMUP;
    params.cparams_dft.embeddings  = true;

    return true;
}

common_speculative_init_status common_speculative_try_init(
        common_params_speculative & params,
        llama_context             * ctx_tgt,
        common_speculative      ** out_spec) {
    if (out_spec != nullptr) {
        *out_spec = nullptr;
    }

    if (!params.has_stage_chain()) {
        return COMMON_SPECULATIVE_INIT_SKIPPED;
    }

    common_speculative * spec = common_speculative_init(params, ctx_tgt);
    if (spec != nullptr) {
        if (out_spec != nullptr) {
            *out_spec = spec;
        }
        return COMMON_SPECULATIVE_INIT_READY;
    }

    const llama_model * model = ctx_tgt != nullptr ? llama_get_model(ctx_tgt) : nullptr;
    if (model != nullptr && llama_model_has_recurrent(model)) {
        return COMMON_SPECULATIVE_INIT_ERR_RECURRENT;
    }
    if (params.has_stage_type(COMMON_SPECULATIVE_TYPE_MTP)) {
        return COMMON_SPECULATIVE_INIT_ERR_MTP;
    }
    return COMMON_SPECULATIVE_INIT_ERR_GENERIC;
}

bool common_speculative_prepare_startup(
        gpt_params & params_base,
        bool         allow_parallel_mtp) {
    auto & params = params_base.speculative;

    // resolve draft affinity for embedded stages (external: on load)
    params.cpu_affinity.clear();
    params.cpu_affinity_configured = false;
    if (!params.has_dft() && !params.params.empty()) {
        gpt_params params_dft = params_base;
        common_speculative_reset_draft_offload_defaults(params_dft);
        params_dft.cpu_affinity.clear();
        params_dft.cpu_affinity_auto = false;
        params_dft.cpu_affinity_configured = false;
        if (!common_speculative_parse_params(params.params, params_dft, false)) {
            return false; // invalid --draft-params must abort startup
        }
        common_speculative_apply_draft_threads(params, params_dft);
        common_speculative_apply_draft_affinity(params_dft, params);
    }

    if (!allow_parallel_mtp && params_base.n_parallel > 1 && params.has_stage_type(COMMON_SPECULATIVE_TYPE_MTP)) {
        LOG_WRN("%s: MTP is not supported with parallel slots yet, removing the MTP stage to avoid cross-slot corruption. n_parallel=%d, stage_chain=%s\n",
                __func__, params_base.n_parallel, common_speculative_stage_chain_to_str(params).c_str());
        params.remove_stage_type(COMMON_SPECULATIVE_TYPE_MTP);
    }

    if (!params.needs_dft_model()) {
        params.clear_dft();
    }

    params_base.has_mtp = params.has_stage_type(COMMON_SPECULATIVE_TYPE_MTP);

    return true;
}

bool common_speculative_finalize_startup(
        gpt_params        & params_base,
        const llama_model * model) {
    auto & params = params_base.speculative;

    if (params.has_stage_type(COMMON_SPECULATIVE_TYPE_MTP) &&
        model != nullptr &&
        llama_model_is_deepseek4(model) &&
        llama_model_n_nextn_layer(model) > 1) {
        LOG_ERR("%s: DeepSeek-V4 MTP supports exactly one NextN predictor layer, got %d.\n",
                __func__, llama_model_n_nextn_layer(model));
        return false;
    }

    if (!params.needs_dft_model()) {
        params.clear_dft();
    }

    if (params.has_dft() && model != nullptr && llama_model_is_openpangu(model)) {
        LOG_ERR("%s: openPangu does not support an external draft model; it has its own MTP heads\n", __func__);
        return false;
    }

    if (params.has_dft() || params.has_stage_type(COMMON_SPECULATIVE_TYPE_DRAFT)) {
        LLAMA_LOG_INFO("\n\n==================================loading DRAFT model==================================\n\n");
        if (!common_speculative_load_draft_model(params, params_base, model)) {
            return false;
        }

        const bool mtp_requested = params.has_stage_type(COMMON_SPECULATIVE_TYPE_MTP);
        if (mtp_requested && model != nullptr && params.model_dft != nullptr) {
            const llama_model * companion = params.model_dft;
            const bool appended_contract = common_speculative_target_has_appended_mtp_contract(model);

            if (appended_contract &&
                llama_model_mtp_package(companion) != LLAMA_MTP_PACKAGE_COMPANION) {
                LOG_ERR("%s: -md for an MTP stage must be a predictor-only companion GGUF\n", __func__);
                return false;
            }

            if ((std::strcmp(llama_model_arch_string(model), "nemochonk") == 0) !=
                    (std::strcmp(llama_model_arch_string(companion), "nemochonk") == 0)) {
                LOG_ERR("%s: Mistral 5 Nano MTP needs a Nano target and a Nano companion\n", __func__);
                return false;
            }

            if (llama_model_is_step35(model)) {
                if (!llama_model_is_step35(companion)) {
                    LOG_ERR("%s: Step MTP requires a Step companion\n", __func__);
                    return false;
                }

                const int32_t n_heads = llama_model_n_nextn_layer(companion);
                if (n_heads != 3) {
                    LOG_ERR("%s: Step MTP companion requires exactly three predictor heads, got %d\n",
                            __func__, n_heads);
                    return false;
                }

                if (!llama_model_step35_has_nextn_weights(companion)) {
                    LOG_ERR("%s: Step MTP companion is missing required predictor tensors\n", __func__);
                    return false;
                }
            } else if (llama_model_is_deepseek4(model)) {
                if (!llama_model_is_deepseek4(companion)) {
                    LOG_ERR("%s: DeepSeek-V4 MTP requires a DeepSeek-V4 companion\n", __func__);
                    return false;
                }

                const int32_t n_heads = llama_model_n_nextn_layer(companion);
                if (n_heads != 1) {
                    LOG_ERR("%s: DeepSeek-V4 MTP companion requires exactly one predictor layer, got %d\n",
                            __func__, n_heads);
                    return false;
                }
            } else if (llama_model_is_qwen35_family(model)) {
                // dense and MoE are separate architectures, so compare the arch itself
                if (std::strcmp(llama_model_arch_string(model), llama_model_arch_string(companion)) != 0) {
                    LOG_ERR("%s: Qwen3.5 MTP requires a companion of the same architecture, target is %s and companion is %s\n",
                            __func__, llama_model_arch_string(model), llama_model_arch_string(companion));
                    return false;
                }

                const int32_t n_heads = llama_model_n_nextn_layer(companion);
                if (n_heads != 1) {
                    LOG_ERR("%s: Qwen3.5 MTP companion requires exactly one predictor layer, got %d\n",
                            __func__, n_heads);
                    return false;
                }
            } else if (llama_model_is_qwen4exp(model)) {
                if (!llama_model_is_qwen4exp(companion)) {
                    LOG_ERR("%s: Qwen4Exp MTP requires a Qwen4Exp companion\n", __func__);
                    return false;
                }

                const int32_t n_heads = llama_model_n_nextn_layer(companion);
                if (n_heads != 1) {
                    LOG_ERR("%s: Qwen4Exp MTP companion requires exactly one predictor layer, got %d\n",
                            __func__, n_heads);
                    return false;
                }
            } else if (std::strcmp(llama_model_arch_string(model), "nemochonk") == 0) {
                const int32_t n_heads = llama_model_n_nextn_layer(companion);
                if (n_heads != 1) {
                    LOG_ERR("%s: Mistral 5 Nano MTP companion requires exactly one predictor layer, got %d\n",
                            __func__, n_heads);
                    return false;
                }
            }

            if (common_speculative_has_recognized_mtp_companion(model, companion)) {
                if (!common_speculative_are_compatible(model, companion)) {
                    LOG_ERR("%s: MTP target and companion vocabularies are incompatible\n", __func__);
                    return false;
                }

                const uint32_t target_width = llama_model_mtp_feature_width(model);
                const uint32_t companion_width = llama_model_mtp_feature_width(companion);

                if (target_width != companion_width) {
                    LOG_ERR("%s: MTP feature-width mismatch: target=%u companion=%u\n",
                            __func__, target_width, companion_width);
                    return false;
                }
            }
        }
    }

    params_base.has_mtp = params.has_stage_type(COMMON_SPECULATIVE_TYPE_MTP);
    const bool has_external_mtp = params_base.has_mtp && params.model_dft &&
        common_speculative_has_recognized_mtp_companion(model, params.model_dft);

    params_base.has_mtp = common_speculative_prepare_mtp_runtime(
        params,
        params_base,
        model,
        has_external_mtp);
    if (params.has_stage_type(COMMON_SPECULATIVE_TYPE_MTP) && !params_base.has_mtp) {
        return false;
    }
    if (params_base.has_mtp) {
        params_base.pooling_type = LLAMA_POOLING_TYPE_NONE;
    }

    return true;
}

bool common_speculative_before_draft(
        common_speculative * spec,
        llama_context * ctx,
        llama_seq_id seq_id,
        llama_pos n_past,
        llama_token sampled,
        int max_tokens,
        int ckpt_mode) {
    if (spec == nullptr) {
        return false;
    }

    return common_speculative_checkpoint_save(
        spec->checkpoint,
        ctx,
        seq_id,
        n_past,
        sampled,
        max_tokens,
        ckpt_mode);
}

int32_t common_speculative_on_target_seq_batch(
        common_speculative * spec,
        llama_context * ctx_tgt,
        const llama_batch & batch,
        llama_seq_id seq_id,
        bool is_prompt_warmup) {
    if (ctx_tgt == nullptr || batch.n_tokens <= 0) {
        return 0;
    }

    // Self-speculative stages do not consume target hidden-state features.
    if (!common_speculative_has_target_features(spec)) {
        return 0;
    }

    if (common_speculative_has_type(spec, COMMON_SPECULATIVE_TYPE_MTP)) {
        llama_context * ctx_mtp = common_speculative_get_companion_ctx(spec);
        ctx_mtp = ctx_mtp ? ctx_mtp : ctx_tgt;
        if (ctx_mtp == nullptr) {
            return 0;
        }

        const int n_embd_src = common_speculative_ctx_mtp_n_embd(ctx_tgt);
        const int n_embd_dst = common_speculative_ctx_mtp_n_embd(ctx_mtp);
        if (n_embd_src <= 0 || n_embd_dst <= 0) {
            return -1;
        }

        if (n_embd_src != n_embd_dst) {
            LOG_ERR("MTP warmup hidden state width mismatch: n_embd_src = %d, n_embd_dst = %d\n", n_embd_src, n_embd_dst);
            return -1;
        }
    }

    common_speculative_feature_view feature_view;
    const llama_batch * batch_for_spec = &batch;
    llama_batch seq_batch = {};
    const bool needs_seq_split = is_prompt_warmup && !common_speculative_batch_is_exact_single_seq(batch, seq_id);

    if (needs_seq_split) {
        const int n_seq_tokens = common_speculative_copy_seq_batch(batch, seq_id, seq_batch);
        if (n_seq_tokens <= 0) {
            return n_seq_tokens < 0 ? -1 : 0;
        }

        if (!common_speculative_collect_target_seq_batch_features(spec, ctx_tgt, batch, seq_id, feature_view)) {
            llama_batch_free(seq_batch);
            return -1;
        }

        batch_for_spec = &seq_batch;
    } else {
        if (!common_speculative_collect_target_batch_features(spec, ctx_tgt, batch, feature_view)) {
            return -1;
        }
    }

    const int32_t ret = common_speculative_on_target_batch(spec, *batch_for_spec, feature_view, is_prompt_warmup);
    if (needs_seq_split) {
        llama_batch_free(seq_batch);
    }

    return ret;
}

bool common_speculative_copy_output_hidden_rows(
        const common_speculative * spec,
        llama_context * ctx,
        const std::vector<int32_t> & output_indices,
        std::vector<float> & hidden_rows) {
    hidden_rows.clear();
    if (common_speculative_has_dflash_family(spec)) {
        return llama_spec_copy_dflash_rows_from_output_indices(ctx, output_indices, hidden_rows);
    }

    if (!common_speculative_has_type(spec, COMMON_SPECULATIVE_TYPE_MTP)) {
        return true;
    }

    return llama_spec_copy_hidden_rows_from_output_indices(ctx, output_indices, hidden_rows);
}

static bool common_speculative_build_commit_tokens(
        common_speculative_type spec_type_used,
        llama_token sampled_before,
        const std::vector<llama_token> & ids,
        std::vector<llama_token> & commit_tokens) {
    commit_tokens.clear();
    if (ids.empty()) {
        return true;
    }

    if (spec_type_used == COMMON_SPECULATIVE_TYPE_MTP) {
        commit_tokens = ids;
        return true;
    }

    commit_tokens.reserve(ids.size());
    commit_tokens.push_back(sampled_before);
    if (ids.size() > 1) {
        commit_tokens.insert(commit_tokens.end(), ids.begin(), ids.end() - 1);
    }

    return commit_tokens.size() == ids.size();
}

static bool common_speculative_apply_hidden_rows(
        common_speculative * spec,
        llama_seq_id seq_id,
        llama_pos pos_base,
        const std::vector<llama_token> & ids,
        const std::vector<float> & hidden_rows) {
    const int32_t feature_width = common_speculative_feature_width(spec);
    if (feature_width <= 0 || ids.empty()) {
        return true;
    }

    const size_t expected_floats = ids.size() * (size_t) feature_width;
    if (hidden_rows.size() != expected_floats) {
        return false;
    }

    llama_batch accepted_batch = llama_batch_init(ids.size(), 0, 1);
    for (size_t i = 0; i < ids.size(); ++i) {
        common_batch_add(accepted_batch, ids[i], pos_base + (llama_pos) i, { seq_id }, true);
    }

    common_speculative_feature_view feature_view;
    const bool have_feature_view = common_speculative_feature_view_from_hidden_rows(
        hidden_rows, feature_width, seq_id, pos_base, feature_view);
    const int32_t ret = have_feature_view
        ? common_speculative_on_target_batch(spec, accepted_batch, feature_view, false)
        : -1;

    llama_batch_free(accepted_batch);
    return ret == 0;
}

bool common_speculative_commit_accepted_hidden_rows(
        common_speculative * spec,
        common_speculative_type spec_type_used,
        llama_seq_id seq_id,
        llama_pos pos_base,
        llama_token sampled_before,
        const std::vector<llama_token> & ids,
        const std::vector<float> & hidden_rows) {
    if (common_speculative_feature_width(spec) <= 0 || ids.empty()) {
        return true;
    }

    std::vector<llama_token> commit_tokens;
    if (!common_speculative_build_commit_tokens(spec_type_used, sampled_before, ids, commit_tokens)) {
        return false;
    }

    return common_speculative_apply_hidden_rows(spec, seq_id, pos_base, commit_tokens, hidden_rows);
}

bool common_speculative_commit_accepted_output(
        common_speculative * spec,
        llama_context * ctx,
        common_speculative_type spec_type_used,
        llama_seq_id seq_id,
        llama_pos pos_base,
        llama_token sampled_before,
        const std::vector<llama_token> & ids,
        const std::vector<int32_t> & output_indices) {
    if (common_speculative_feature_width(spec) <= 0 || ids.empty()) {
        return true;
    }

    std::vector<float> hidden_rows;
    if (!common_speculative_copy_output_hidden_rows(spec, ctx, output_indices, hidden_rows)) {
        return false;
    }

    return common_speculative_commit_accepted_hidden_rows(
        spec,
        spec_type_used,
        seq_id,
        pos_base,
        sampled_before,
        ids,
        hidden_rows);
}

static bool common_speculative_checkpoint_save(
        common_speculative_checkpoint & ckpt,
        llama_context * ctx,
        llama_seq_id seq_id,
        llama_pos n_past,
        llama_token sampled,
        int max_tokens,
        int ckpt_mode) {
    ckpt.clear();
    ckpt.n_past = n_past;
    ckpt.sampled = sampled;

    const int actual_mode = llama_spec_ckpt_init(ctx, spec_ckpt, ckpt_mode, max_tokens);
    if (actual_mode == LLAMA_SPEC_CKPT_NONE) {
        return false;
    }
    ckpt.mode = actual_mode;

    ckpt.valid = llama_spec_ckpt_save(ctx, spec_ckpt, seq_id);
    if (!ckpt.valid) {
        llama_spec_ckpt_discard(ctx, spec_ckpt);
        return false;
    }

    return true;
}

const common_speculative_checkpoint * common_speculative_get_checkpoint(const common_speculative * spec) {
    return spec != nullptr ? &spec->checkpoint : nullptr;
}

void common_speculative_checkpoint_discard(
        common_speculative_checkpoint & ckpt,
        llama_context * ctx) {
    ckpt.clear();
    llama_spec_ckpt_discard(ctx, spec_ckpt);
}

bool common_speculative_checkpoint_restore(
        common_speculative_checkpoint & ckpt,
        common_speculative * spec,
        llama_context * ctx,
        llama_seq_id seq_id,
        common_speculative_type spec_type_used,
        llama_token sampled_before,
        const std::vector<llama_token> & ids,
        int n_draft,
        const std::vector<float> & mtp_hidden_state_pre,
        int32_t mtp_n_past_base) {
    if (!ckpt.valid) {
        return true;
    }

    const int step = (int) ids.size() - 1;
    const enum llama_spec_ckpt_restore_result restore_result = llama_spec_ckpt_restore_ex(
            ctx, spec_ckpt, seq_id, ckpt.n_past, ckpt.mode == LLAMA_SPEC_CKPT_PER_STEP ? step : 0);
    if (restore_result == LLAMA_SPEC_CKPT_RESTORE_FAILED) {
        LOG_ERR("%s: seq_id=%d speculative checkpoint restore failed\n", __func__, (int) seq_id);
        common_speculative_checkpoint_discard(ckpt, ctx);
        return false;
    }

    if (restore_result == LLAMA_SPEC_CKPT_RESTORE_DIRECT) {
        if (common_speculative_has_target_features(spec) && !mtp_hidden_state_pre.empty()) {
            if (!common_speculative_commit_accepted_hidden_rows(
                    spec,
                    spec_type_used,
                    seq_id,
                    mtp_n_past_base,
                    sampled_before,
                    ids,
                    mtp_hidden_state_pre)) {
                common_speculative_clear_sequence_hidden(spec, seq_id);
            } else if (spec_type_used != COMMON_SPECULATIVE_TYPE_MTP) {
                LOG_DBG("%s: seq_id=%d synced MTP target hidden state from accepted-prefix rows after per-step restore\n",
                        __func__, (int) seq_id);
            }
        }

        LOG_DBG("%s: seq_id=%d per-step restore: step=%d (rejected %d drafts)\n",
                __func__, (int) seq_id, step, (int) (n_draft - (ids.size() - 1)));
    } else {
        if (!ids.empty()) {
            const int n_re = (int) ids.size();
            std::vector<float> redecoded_hidden;
            llama_batch re_batch = llama_batch_init(n_re, 0, 1);
            common_batch_add(re_batch, ckpt.sampled, ckpt.n_past, { seq_id }, n_re == 1);
            for (int j = 0; j < n_re - 1; ++j) {
                common_batch_add(re_batch, ids[j], ckpt.n_past + 1 + j, { seq_id }, j == n_re - 2);
            }

            if (common_speculative_has_type(spec, COMMON_SPECULATIVE_TYPE_MTP)) {
                for (int j = 0; j < re_batch.n_tokens; ++j) {
                    re_batch.logits[j] = true;
                }
                llama_set_embeddings(ctx, true);
            }

            const int ret = llama_decode(ctx, re_batch);
            if (ret != 0) {
                LOG_ERR("%s: seq_id=%d failed to re-decode accepted tokens after checkpoint restore: %d\n",
                        __func__, (int) seq_id, ret);
                llama_batch_free(re_batch);
                common_speculative_checkpoint_discard(ckpt, ctx);
                return false;
            }

            if (common_speculative_has_target_features(spec)) {
                std::vector<int32_t> redecoded_indices(n_re);
                for (int j = 0; j < n_re; ++j) {
                    redecoded_indices[j] = j;
                }

                if (!common_speculative_commit_accepted_output(
                        spec,
                        ctx,
                        spec_type_used,
                        seq_id,
                        ckpt.n_past,
                        sampled_before,
                        ids,
                        redecoded_indices)) {
                    common_speculative_clear_sequence_hidden(spec, seq_id);
                }
            }
            llama_batch_free(re_batch);

            LOG_DBG("%s: seq_id=%d spec checkpoint restored: re-decoded %d tokens (rejected %d drafts)\n",
                    __func__, (int) seq_id, n_re, (int) (n_draft - (ids.size() - 1)));
        }
    }

    common_speculative_checkpoint_discard(ckpt, ctx);
    return true;
}

bool common_speculative_commit(
        common_speculative * spec,
        llama_context * ctx,
        llama_seq_id seq_id,
        llama_token sampled_before,
        const std::vector<llama_token> & ids,
        int n_draft,
        llama_pos pos_base,
        const std::vector<int32_t> & accepted_output_indices) {
    GGML_ASSERT(spec != nullptr);
    GGML_ASSERT(!ids.empty());

    common_speculative_checkpoint & ckpt = spec->checkpoint;
    const common_speculative_type spec_type_used = spec->curr_impl != nullptr
        ? spec->curr_impl->type
        : COMMON_SPECULATIVE_TYPE_NONE;

    const int n_accepted = (int) ids.size() - 1;
    const bool any_rejected = n_accepted < n_draft;
    std::vector<float> mtp_hidden_state_pre;

    common_speculative_accept(spec, n_accepted);
    spec->pmin_auto.n_tokens = (int) ids.size();
    if (n_draft < spec->pmin_auto.n_rows) { // the caller cut the draft
        spec->pmin_auto.n_rows = n_draft;
        spec->pmin_auto.conf.resize(n_draft);
    }

    if (common_speculative_has_target_features(spec) &&
            any_rejected &&
            ckpt.valid &&
            !accepted_output_indices.empty()) {
        if (!common_speculative_copy_output_hidden_rows(spec, ctx, accepted_output_indices, mtp_hidden_state_pre)) {
            mtp_hidden_state_pre.clear();
        }
    }

    const llama_pos feature_pos_base = common_speculative_has_dflash_family(spec) ? pos_base - 1 : pos_base;

    if (any_rejected && ckpt.valid) {
        const bool restored = common_speculative_checkpoint_restore(
            ckpt,
            spec,
            ctx,
            seq_id,
            spec_type_used,
            sampled_before,
            ids,
            n_draft,
            mtp_hidden_state_pre,
            feature_pos_base);
        return restored;
    }

    if (common_speculative_has_target_features(spec) && !accepted_output_indices.empty()) {
        if (!common_speculative_commit_accepted_output(
                spec,
                ctx,
                spec_type_used,
                seq_id,
                feature_pos_base,
                sampled_before,
                ids,
                accepted_output_indices)) {
            common_speculative_clear_sequence_hidden(spec, seq_id);
        } else if (spec_type_used != COMMON_SPECULATIVE_TYPE_MTP) {
            LOG_DBG("%s: seq_id=%d synced MTP target hidden state from accepted-prefix rows\n",
                    __func__, (int) seq_id);
        }
    }

    llama_kv_cache_seq_rm(ctx, seq_id, pos_base + (llama_pos) (ids.size() - 1), -1);
    common_speculative_checkpoint_discard(ckpt, ctx);
    return true;
}

void common_speculative_print_stats(const common_speculative * spec, double slot_tps, int n_decoded, int n_past, common_params_speculative * active_params) {
    if (spec == nullptr) {
        return;
    }

    for (const auto & impl : spec->impls) {
        std::string str_perf;
        if (impl->gen_perf) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(3) << impl->t_begin_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_draft_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_accept_us / 1000.0;
            str_perf = ", dur(b,g,a) = " + oss.str() + " ms";
        } else {
            str_perf = "";
        }

        LOG_INF("statistics %s: #calls(b,g,a) = %zu %zu %zu, #gen drafts = %zu, #acc drafts = %zu, #gen tokens = %zu, #acc tokens = %zu%s\n",
                common_speculative_type_to_str(impl->type).c_str(),
                impl->n_call_begin, impl->n_call_draft, impl->n_call_accept,
                impl->n_gen_drafts,
                impl->n_acc_drafts,
                impl->n_gen_tokens,
                impl->n_acc_tokens,
                str_perf.c_str());

    }

    if (spec->tuner && spec->tuner->enabled && slot_tps > 0.0 && n_decoded > 0) {
        auto * mutable_spec = const_cast<common_speculative *>(spec);
        if (active_params) {
            mutable_spec->tuner->end_of_request(slot_tps, n_past, *active_params);
        } else {
            common_params_speculative tmp_params;
            mutable_spec->tuner->end_of_request(slot_tps, n_past, tmp_params);
        }
    }
}

// ----------------------------------------------------------------------------
// MTP
// ----------------------------------------------------------------------------

static common_speculative_state_mtp * common_speculative_get_mtp_state(common_speculative * spec) {
    if (!spec) {
        return nullptr;
    }

    for (auto & impl : spec->impls) {
        if (impl->type != COMMON_SPECULATIVE_TYPE_MTP) {
            continue;
        }

        if (auto * mtp_state = dynamic_cast<common_speculative_state_mtp *>(impl.get())) {
            return mtp_state;
        }
    }

    return nullptr;
}

static const common_speculative_state_mtp * common_speculative_get_mtp_state(const common_speculative * spec) {
    return common_speculative_get_mtp_state(const_cast<common_speculative *>(spec));
}

static common_speculative_state_dflash * common_speculative_get_dflash_state(common_speculative * spec) {
    if (!spec) {
        return nullptr;
    }

    for (auto & impl : spec->impls) {
        if (!common_speculative_type_is_dflash_family(impl->type)) {
            continue;
        }

        if (auto * dflash_state = dynamic_cast<common_speculative_state_dflash *>(impl.get())) {
            return dflash_state;
        }
    }

    return nullptr;
}

static const common_speculative_state_dflash * common_speculative_get_dflash_state(const common_speculative * spec) {
    return common_speculative_get_dflash_state(const_cast<common_speculative *>(spec));
}

static int32_t common_speculative_feature_width(const common_speculative * spec) {
    if (const auto * dflash_state = common_speculative_get_dflash_state(spec); dflash_state != nullptr) {
        return dflash_state->n_target_features;
    }

    if (const auto * mtp_state = common_speculative_get_mtp_state(spec); mtp_state != nullptr) {
        return mtp_state->n_embd;
    }

    return 0;
}

static mtp_last_embd & mtp_get_last_embd(common_speculative_state_mtp & state, llama_seq_id seq_id) {
    auto & last = state.draft_cache_by_seq[seq_id];
    if ((int) last.embd.size() != state.n_embd) {
        last.embd.resize(state.n_embd);
    }
    return last;
}

static void mtp_invalidate_cached_draft(common_speculative_state_mtp & state, llama_seq_id seq_id) {
    auto it = state.draft_cache_by_seq.find(seq_id);
    if (it == state.draft_cache_by_seq.end()) {
        return;
    }

    it->second.last_id = -1;
    it->second.logits_idx = -1;
}

static void mtp_invalidate_cached_drafts(common_speculative_state_mtp & state) {
    for (auto & entry : state.draft_cache_by_seq) {
        entry.second.last_id = -1;
        entry.second.logits_idx = -1;
    }
}

static void mtp_store_target_hidden(
        common_speculative_state_mtp & state,
        llama_seq_id seq_id,
        const float * hidden,
        int32_t width) {
    if (hidden == nullptr || width <= 0) {
        return;
    }

    auto & stored = state.target_hidden_by_seq[seq_id];
    stored.assign(hidden, hidden + width);
}

static bool mtp_model_uses_recurrent_conditioning(const common_speculative_state_mtp & state) {
    if (state.ctx_mtp == nullptr) {
        return false;
    }
    return true;

    const llama_model * model = llama_get_model(state.ctx_mtp);
    if (!llama_model_has_recurrent(model)) {
        return false;
    }

    std::string arch{llama_model_arch_string(model)};
    return arch == "qwen35" || arch == "qwen35moe";
}

static void mtp_clear_target_hidden(common_speculative_state_mtp & state, llama_seq_id seq_id) {
    state.target_hidden_by_seq.erase(seq_id);
    state.draft_cache_by_seq.erase(seq_id);
}

static bool common_speculative_capture_target_features(common_speculative * spec, const common_speculative_feature_view & features) {
    auto * mtp_state = common_speculative_get_mtp_state(spec);
    if (mtp_state == nullptr || features.kind != COMMON_SPECULATIVE_FEATURE_HIDDEN_STATE || features.width <= 0) {
        return false;
    }

    bool captured = false;
    for (const auto & row : features.rows) {
        if (row.data == nullptr) {
            continue;
        }

        mtp_store_target_hidden(*mtp_state, row.seq_id, row.data, features.width);
        mtp_invalidate_cached_draft(*mtp_state, row.seq_id);
        captured = true;
    }

    return captured;
}

bool common_speculative_has_sequence_hidden(const common_speculative * spec, llama_seq_id seq_id) {
    const auto * mtp_state = common_speculative_get_mtp_state(spec);
    if (mtp_state == nullptr) {
        return false;
    }

    auto it = mtp_state->target_hidden_by_seq.find(seq_id);
    return it != mtp_state->target_hidden_by_seq.end() && !it->second.empty();
}

void common_speculative_clear_sequence_hidden(common_speculative * spec, llama_seq_id seq_id) {
    auto * mtp_state = common_speculative_get_mtp_state(spec);
    if (mtp_state != nullptr) {
        mtp_clear_target_hidden(*mtp_state, seq_id);
    }

    if (auto * dflash_state = common_speculative_get_dflash_state(spec); dflash_state != nullptr) {
        dflash_clear_target_features(*dflash_state);
    }
}

void common_speculative_clear_sequence(
        common_speculative * spec,
        llama_seq_id seq_id,
        bool clear_companion_ctx,
        bool keep_dflash_window) {
    if (spec != nullptr) {
        spec->checkpoint.clear();
        spec->curr_impl = nullptr;
        spec->last_n_drafted = 0;
        spec->t_step_start_us = 0;
        spec->last_step_target_only = false;
    }

    if (!keep_dflash_window || common_speculative_get_dflash_state(spec) == nullptr) {
        common_speculative_clear_sequence_hidden(spec, seq_id);
    }

    if (clear_companion_ctx) {
        if (auto * ctx_mtp = common_speculative_get_companion_ctx(spec); ctx_mtp != nullptr) {
            llama_kv_cache_clear(ctx_mtp);
        }
    }
}

void common_speculative_trim_dflash_window(common_speculative * spec, llama_pos pos_begin) {
    if (auto * dflash_state = common_speculative_get_dflash_state(spec); dflash_state != nullptr) {
        dflash_trim_target_window(*dflash_state, pos_begin);
    }
}

bool common_speculative_trim_sequence(
        common_speculative * spec,
        llama_context * ctx,
        llama_seq_id seq_id,
        llama_pos pos_begin) {
    common_speculative_trim_dflash_window(spec, pos_begin);
    const bool target_trimmed = llama_kv_cache_seq_rm(ctx, seq_id, pos_begin, -1);
    if (auto * ctx_mtp = common_speculative_get_companion_ctx(spec); ctx_mtp != nullptr) {
        return target_trimmed && llama_kv_cache_seq_rm(ctx_mtp, seq_id, pos_begin, -1);
    }

    return target_trimmed;
}

void common_speculative_clear_sequence_kv(
        common_speculative * spec,
        llama_context * ctx,
        llama_seq_id seq_id) {
    common_speculative_clear_sequence(spec, seq_id);
    llama_kv_cache_seq_rm(ctx, seq_id, -1, -1);
    if (auto * ctx_mtp = common_speculative_get_companion_ctx(spec); ctx_mtp != nullptr) {
        llama_kv_cache_seq_rm(ctx_mtp, seq_id, -1, -1);
    }
}

llama_context * common_speculative_get_companion_ctx(common_speculative * spec) {
    if (auto * mtp_state = common_speculative_get_mtp_state(spec); mtp_state != nullptr) {
        return mtp_state->ctx_mtp;
    }

    if (auto * dflash_state = common_speculative_get_dflash_state(spec); dflash_state != nullptr) {
        return dflash_state->ctx_dft;
    }

    return nullptr;
}

std::vector<const llama_context *> common_speculative_get_draft_contexts(const common_speculative * spec) {
    std::vector<const llama_context *> result;
    if (spec == nullptr) {
        return result;
    }

    for (const auto & impl : spec->impls) {
        const llama_context * ctx = nullptr;
        if (const auto * state = dynamic_cast<const common_speculative_state_draft *>(impl.get())) {
            ctx = state->ctx_dft;
        } else if (const auto * state = dynamic_cast<const common_speculative_state_mtp *>(impl.get())) {
            ctx = state->ctx_mtp;
        } else if (const auto * state = dynamic_cast<const common_speculative_state_dflash *>(impl.get())) {
            ctx = state->ctx_dft;
        }
        if (ctx != nullptr) {
            result.push_back(ctx);
        }
    }
    return result;
}

static int32_t mtp_accept_batch(
        common_speculative_state_mtp & state,
        const llama_batch & accepted_batch,
        llama_seq_id seq_id,
        const float * hidden_rows) {
    if (accepted_batch.n_tokens == 0 || hidden_rows == nullptr) {
        return 0;
    }

    const size_t hidden_rows_floats = (size_t) accepted_batch.n_tokens * state.n_embd;
    if (!llama_set_draft_input_hidden_state_copy(state.ctx_mtp, hidden_rows, hidden_rows_floats)) {
        return -1;
    }
    state.sample_pending();
    if (mtp_update_kv_cache(state.ctx_mtp, accepted_batch, false, state.mtp_heads_active) != 0) {
        return -1;
    }

    if (llama_model_is_openpangu(llama_get_model(state.ctx_mtp))) {
        // The one-token draft shortcut re-seeded below would skip re-decoding the last
        // sampled token next round, leaving a hole at its position. openPangu's KV cache
        // is position-addressed append-only (cell == position), so draft decodes must be
        // position-contiguous; decline the shortcut and let the next round decode the
        // sampled token normally.
        mtp_invalidate_cached_draft(state, seq_id);
        return 0;
    }

    auto & last = mtp_get_last_embd(state, seq_id);
    const float * embd = llama_get_embeddings_ith(state.ctx_mtp, accepted_batch.n_tokens - 1);
    if (embd != nullptr) {
        std::memcpy(last.embd.data(), embd, last.embd.size() * sizeof(float));
        if (!llama_set_draft_input_hidden_state_copy(state.ctx_mtp, last.embd.data(), last.embd.size())) {
            return -1;
        }
        last.logits_idx = accepted_batch.n_tokens - 1;
    }

    return 0;
}

int32_t common_speculative_on_target_batch(
        common_speculative * spec,
        const llama_batch & batch,
        const common_speculative_feature_view & features,
    bool is_prompt_warmup) {
    if (auto * dflash_state = common_speculative_get_dflash_state(spec); dflash_state != nullptr) {
        if (features.kind != COMMON_SPECULATIVE_FEATURE_HIDDEN_STATE || batch.n_tokens <= 0) {
            return 0;
        }

        if (features.width != dflash_state->n_target_features) {
            LOG_ERR("%s: DFlash feature width mismatch: got %d expected %d\n",
                    __func__, features.width, dflash_state->n_target_features);
            return -1;
        }

        if (batch.n_seq_id == nullptr || batch.seq_id == nullptr || batch.n_seq_id[0] <= 0 || batch.seq_id[0] == nullptr) {
            return -1;
        }

        const llama_seq_id seq_id = batch.seq_id[0][0];
        for (int i = 0; i < batch.n_tokens; ++i) {
            if (batch.n_seq_id[i] != 1 || batch.seq_id[i] == nullptr || batch.seq_id[i][0] != seq_id) {
                return -1;
            }
        }

        if (!dflash_append_target_features(*dflash_state, features, seq_id)) {
            return -1;
        }
        return 0;
    }

    auto * mtp_state = common_speculative_get_mtp_state(spec);
    if (mtp_state == nullptr) {
        return 0;
    }

    if (features.kind != COMMON_SPECULATIVE_FEATURE_HIDDEN_STATE || features.width <= 0 || batch.n_tokens <= 0) {
        return 0;
    }

    if (features.width != mtp_state->n_embd) {
        LOG_ERR("%s: MTP feature width mismatch: got %d expected %d\n",
                __func__, features.width, mtp_state->n_embd);
        return -1;
    }

    if (batch.n_seq_id == nullptr || batch.seq_id == nullptr || batch.n_seq_id[0] <= 0 || batch.seq_id[0] == nullptr) {
        return -1;
    }

    const llama_seq_id seq_id = batch.seq_id[0][0];
    for (int i = 0; i < batch.n_tokens; ++i) {
        if (batch.n_seq_id[i] != 1 || batch.seq_id[i] == nullptr || batch.seq_id[i][0] != seq_id) {
            return -1;
        }
    }

    std::vector<float> hidden_rows_storage;
    if (!common_speculative_feature_view_copy_batch_rows(features, batch, seq_id, &hidden_rows_storage)) {
        return -1;
    }

    // snapshot the previous call's last hidden before the store below overwrites it (row-0 conditioning needs it)
    std::vector<float> prev_call_last_hidden;
    {
        const auto prev_it = mtp_state->target_hidden_by_seq.find(seq_id);
        if (prev_it != mtp_state->target_hidden_by_seq.end()) {
            prev_call_last_hidden = prev_it->second;
        }
    }

    const float * last_hidden = hidden_rows_storage.data() + (size_t) (batch.n_tokens - 1) * features.width;
    mtp_store_target_hidden(*mtp_state, seq_id, last_hidden, features.width);

    // track the minimum head count the committed context has been warmed with: a fresh
    // position-0 warmup resets it, everything after can only narrow it
    {
        const int32_t resolved = mtp_state->resolved_heads();
        if (is_prompt_warmup && batch.pos != nullptr && batch.n_tokens > 0 && batch.pos[0] == 0) {
            mtp_state->mtp_warmed_heads = resolved;
        } else {
            mtp_state->mtp_warmed_heads = mtp_state->mtp_warmed_heads > 0
                ? std::min(mtp_state->mtp_warmed_heads, resolved) : resolved;
        }
    }

    if (mtp_state->constant_draft_positions) {
        mtp_invalidate_cached_draft(*mtp_state, seq_id);
        return 0;
    }

    if (!is_prompt_warmup) {
        return mtp_accept_batch(*mtp_state, batch, seq_id, hidden_rows_storage.data());
    }

    const bool uses_shifted_hidden_rows = mtp_model_uses_recurrent_conditioning(*mtp_state);
    std::vector<float> previous_hidden_storage;
    if (uses_shifted_hidden_rows) {
        if ((int32_t) prev_call_last_hidden.size() == features.width) {
            previous_hidden_storage = std::move(prev_call_last_hidden);
        } else {
            previous_hidden_storage.assign(features.width, 0.0f);
        }
    }

    const float * conditioned_hidden_rows = hidden_rows_storage.data();
    std::vector<float> conditioned_hidden_storage;
    if (uses_shifted_hidden_rows) {
        conditioned_hidden_storage.resize(hidden_rows_storage.size());
        std::copy(previous_hidden_storage.begin(), previous_hidden_storage.end(), conditioned_hidden_storage.begin());
        if (batch.n_tokens > 1) {
            std::copy(
                hidden_rows_storage.begin(),
                hidden_rows_storage.begin() + (size_t) (batch.n_tokens - 1) * features.width,
                conditioned_hidden_storage.begin() + features.width);
        }
        conditioned_hidden_rows = conditioned_hidden_storage.data();
    }

    if (!llama_set_draft_input_hidden_state_copy(mtp_state->ctx_mtp, conditioned_hidden_rows, hidden_rows_storage.size())) {
        return -1;
    }
    mtp_state->sample_pending();
    const int32_t ret = mtp_update_kv_cache(mtp_state->ctx_mtp, batch, true, mtp_state->mtp_heads_active);
    mtp_invalidate_cached_draft(*mtp_state, seq_id);
    return ret;
}

common_speculative_type common_speculative_current_type(const common_speculative * spec) {
    if (spec == nullptr || spec->curr_impl == nullptr) {
        return COMMON_SPECULATIVE_TYPE_NONE;
    }

    return spec->curr_impl->type;
}

common_speculative_metrics_snapshot common_speculative_get_metrics_snapshot(const common_speculative * spec) {
    common_speculative_metrics_snapshot snapshot;
    if (spec == nullptr) {
        return snapshot;
    }

    snapshot.stages.reserve(spec->impls.size());
    for (const auto & impl : spec->impls) {
        common_speculative_metrics_stage_snapshot stage;
        stage.type = impl->type;
        stage.n_call_begin = impl->n_call_begin;
        stage.n_call_draft = impl->n_call_draft;
        stage.n_call_accept = impl->n_call_accept;
        stage.n_gen_drafts = impl->n_gen_drafts;
        stage.n_acc_drafts = impl->n_acc_drafts;
        stage.n_gen_tokens = impl->n_gen_tokens;
        stage.n_acc_tokens = impl->n_acc_tokens;
        stage.drafted_by_position = impl->drafted_by_position;
        stage.accepted_by_position = impl->accepted_by_position;
        stage.t_begin_us = impl->t_begin_us;
        stage.t_draft_us = impl->t_draft_us;
        stage.t_accept_us = impl->t_accept_us;
        snapshot.stages.push_back(std::move(stage));
    }

    return snapshot;
}

void common_speculative_context_shift(
        common_speculative * spec,
        llama_seq_id         seq_id,
        llama_pos            kv_keep,
        llama_pos            kv_discard,
        llama_pos            kv_past) {
    if (spec != nullptr) {
        spec->last_step_target_only = false;
        spec->t_step_start_us = 0;
    }
    auto * dflash_state = common_speculative_get_dflash_state(spec);
    if (dflash_state == nullptr) {
        auto * ctx_mtp = common_speculative_get_companion_ctx(spec);
        if (ctx_mtp == nullptr) {
            return;
        }
        llama_kv_cache_seq_rm (ctx_mtp, seq_id, kv_keep, kv_keep + kv_discard);
        llama_kv_cache_seq_add(ctx_mtp, seq_id, kv_keep + kv_discard, kv_past, -kv_discard);
    }

    if (dflash_state != nullptr) {
        dflash_context_shift(*dflash_state, kv_keep, kv_discard, kv_past);
    }
}

std::vector<llama_token> mtp_speculative_gen_draft(
    common_speculative_state_mtp & state,
    struct common_sampler * smpl,
    struct llama_context * ctx,
    int n_draft,
    float p_min,
    int32_t mtp_heads,
    llama_token id_last,
    llama_pos n_past,
    llama_seq_id seq_id,
    bool constant_draft_positions) {

    llama_tokens drafts;
    drafts.reserve(n_draft);

    if (!smpl) return drafts;

    if (n_draft <= 0) {
        mtp_invalidate_cached_draft(state, seq_id);
        return drafts;
    }

    common_sampler_reset(smpl);

    if (llama_model_is_openpangu(llama_get_model(ctx)) &&
        llama_kv_cache_seq_pos_max(ctx, seq_id) >= n_past) {
        // Position-addressed cache: drafting restarts at n_past, so any rows at or beyond
        // it (the accepted-update writes one row past the accepted prefix) must be dropped
        // first to keep the draft decode position-contiguous with the cache head.
        llama_kv_cache_seq_rm(ctx, seq_id, n_past, -1);
    }

    const int n_embd = llama_mtp_state_n_embd(ctx);
    const int n_mtp_heads_model = std::max(1, llama_model_n_nextn_layer(llama_get_model(ctx)));
    const int n_mtp_heads = mtp_heads > 0
        ? std::max(1, std::min((int) mtp_heads, n_mtp_heads_model))
        : n_mtp_heads_model;

    llama_batch mtp_batch = llama_batch_init(1, 0, 1);
    llama_set_mtp_n_heads(ctx, n_mtp_heads);
    llama_set_mtp_op_type(ctx, MTP_OP_DRAFT_GEN);

    float prob;
    auto prob_ptr = n_draft > 1 && p_min > 0 ? &prob : nullptr;

    llama_token current_input_id = id_last;
    llama_pos current_n_past = n_past;

    auto & last = mtp_get_last_embd(state, seq_id);
    state.sample_pending(seq_id, prob_ptr != nullptr);
    int i0 = 0;
    if (last.last_id >= 0) {
        if (prob_ptr && last.prob < p_min) {
            n_draft = 1;
        }
        current_input_id = last.last_id;
        last.last_id = -1;
        drafts.push_back(current_input_id);
        current_n_past++;
        if (!llama_set_draft_input_hidden_state_copy(ctx, last.embd.data(), last.embd.size())) {
            llama_batch_free(mtp_batch);
            llama_set_mtp_step_idx(ctx, 0);
            llama_set_mtp_n_heads(ctx, 0);
            llama_set_mtp_op_type(ctx, MTP_OP_NONE);
            return drafts;
        }
        i0 = 1;
    }

    int n_decode = 0;
    for (int i = i0; i < n_draft; ++i) {
        mtp_batch.n_tokens = 0;
        const llama_pos draft_pos = constant_draft_positions ? n_past : current_n_past;
        common_batch_add(mtp_batch, current_input_id, draft_pos, {seq_id}, true);
        llama_set_mtp_step_idx(ctx, std::min(i, n_mtp_heads - 1));

        ++n_decode;
        if (llama_decode(ctx, mtp_batch) != 0) {
            break;
        }

        llama_token id_next = common_sampler_sample_speculative(smpl, ctx, 0, prob_ptr);

        if (i > 0 && prob_ptr && prob < p_min) {
            break;
        }

        drafts.push_back(id_next);

        const float * emb = llama_get_embeddings_ith(ctx, 0);
        if (!emb) {
            break;
        }

        // Keep a stable copy because later decode steps reuse ctx->embd storage.
        memcpy(last.embd.data(), emb, n_embd * sizeof(float));
        if (!llama_set_draft_input_hidden_state_copy(ctx, last.embd.data(), last.embd.size())) {
            break;
        }

        current_input_id = id_next;
        current_n_past++;

        if (prob_ptr && prob < p_min) {
            break;
        }
    }
    llama_batch_free(mtp_batch);
    llama_set_mtp_step_idx(ctx, 0);
    llama_set_mtp_n_heads(ctx, 0);
    llama_set_mtp_op_type(ctx, MTP_OP_NONE);

    // Purge the metadata for the draft tokens.
    // This prevents cache state corruption where two cells map to the same logical position.
    // If the state contained in `last` had a valid token id and probability, it means that we
    // have previously run an "accept" batch, where the token sampled from the main model was included.
    // Even in that case, the token at `n_past` is already committed and must remain in the KV cache,
    // so we only discard the speculative tail starting at `n_past + 1`.
    if (n_decode > 0) {
        llama_kv_cache_seq_rm(ctx, seq_id, n_past + 1, n_past + n_decode + 2);
    }

    return drafts;
}


int32_t mtp_update_kv_cache(struct llama_context * ctx, const llama_batch& batch, bool is_prompt_warmup, int32_t mtp_heads) {
    if (batch.n_tokens == 0) {
        return 0;
    }

    llama_seq_id seq_id    = batch.seq_id[0][0];
    llama_pos    start_pos = batch.pos[0];

    if (llama_kv_cache_seq_pos_max(ctx, seq_id) >= start_pos) {
        llama_kv_cache_seq_rm(ctx, seq_id, start_pos, -1);
    }

    LOG_DBG("[MTP-UPDATE|%s] Updating %d tokens for seq_id %d from pos %d...\n",
            is_prompt_warmup ? "PROMPT_WARMUP" : "GEN_ACCEPTED", batch.n_tokens, seq_id, (int)start_pos);

    // Warmup only updates MTP state and does not need logits.
    // Accepted-token updates need only the final logit for the next draft.
    llama_batch mtp_batch = batch;
    for (int i = 0; i < mtp_batch.n_tokens; ++i) {
        mtp_batch.logits[i] = false;
    }
    if (!is_prompt_warmup) {
        mtp_batch.logits[mtp_batch.n_tokens-1] = true;
    }
    if (is_prompt_warmup) {
        llama_set_mtp_n_heads(ctx, mtp_heads);
        llama_set_mtp_step_idx(ctx, 0);
        llama_set_mtp_op_type(ctx, MTP_OP_WARMUP);
    } else {
        llama_set_mtp_n_heads(ctx, mtp_heads);
        llama_set_mtp_step_idx(ctx, 0);
        llama_set_mtp_op_type(ctx, MTP_OP_UPDATE_ACCEPTED);
    }

    const int32_t ret = llama_decode(ctx, mtp_batch);
    llama_set_mtp_step_idx(ctx, 0);
    llama_set_mtp_n_heads(ctx, 0);
    llama_set_mtp_op_type(ctx, MTP_OP_NONE);
    return ret;
}

common_speculative_round_result common_speculative_run_round(
        common_speculative * spec,
        llama_model * model,
        llama_context * ctx,
        common_sampler * sampler,
        llama_context * ctx_guidance,
        common_params_speculative params,
        const common_params_sampling & sparams,
        llama_seq_id seq_id,
        llama_pos n_past,
        int n_predict_budget,
        bool have_carry,
        const llama_tokens & draft_history,
        llama_token carry_token) {
    common_speculative_round_result result;

    if (spec == nullptr || n_predict_budget == 1) {
        return result;
    }

    const int n_ctx = llama_n_ctx(ctx);
    const int n_batch = llama_n_batch(ctx);
    int max_usable_draft = params.get_max_stage_n_max();
    if (max_usable_draft <= 0) {
        max_usable_draft = params.n_max;
    }
    const int configured_n_max = common_speculative_get_configured_n_max(spec);
    if (configured_n_max > 0) {
        max_usable_draft = std::min(max_usable_draft, configured_n_max);
    }
    if (n_predict_budget >= 0) {
        max_usable_draft = std::min(max_usable_draft, n_predict_budget - 2);
    }
    max_usable_draft = std::min(max_usable_draft, n_ctx - (int) n_past - 2);
    max_usable_draft = std::min(max_usable_draft, n_batch - 1);

    // A normal speculative round needs room for the sampled token, at least one
    // draft position, and the verification carry.
    if (max_usable_draft <= 0) {
        return result;
    }

    params.n_max = std::max(0, max_usable_draft);
    params.n_min = std::min(std::max(0, params.n_min), params.n_max);
    for (auto & stage : params.stages) {
        if (stage.has_n_max_override()) {
            stage.n_max = std::min(stage.n_max, params.n_max);
        }
        if (stage.has_n_min_override()) {
            const int stage_max = stage.has_n_max_override() ? stage.n_max : params.n_max;
            stage.n_min = std::min(stage.n_min, stage_max);
        }
    }

    result.attempted = true;
    result.sampled_before_from_carry = have_carry;
    if (have_carry) {
        result.sampled_before = carry_token;
    } else {
        result.sampled_before = common_sampler_sample_legacy(sampler, ctx, ctx_guidance);
        common_sampler_accept(sampler, ctx, result.sampled_before, true);
    }
    result.sampled_before_ready = true;

    auto draft_result = common_speculative_draft_ex(
        spec,
        ctx,
        params,
        draft_history,
        result.sampled_before,
        n_past,
        seq_id,
        &sparams);
    auto & draft = draft_result.tokens;
    auto & proposal_dists = draft_result.proposal_dists;
    const int min_usable_draft = params.get_min_usable_stage_n_min();
    if (((int) draft.size() < min_usable_draft && (params.autotune || !draft_result.target_only)) || (draft.empty() && !draft_result.target_only)) {
        return result;
    }

    if (!proposal_dists.empty() && proposal_dists.size() != draft.size()) {
        result.failed = true;
        result.error = "DFlash2 proposal distribution count does not match draft";
        return result;
    }

    if (common_speculative_needs_checkpoint(model)) {
        if (!common_speculative_before_draft(
                spec,
                ctx,
                seq_id,
                n_past,
                result.sampled_before,
                (int) draft.size() + 1,
                params.spec_ckpt_mode)) {
            draft.clear();
        }
    }

    if (draft.empty() && !draft_result.target_only) {
        return result;
    }

    llama_batch verify_batch = llama_batch_init((int) draft.size() + 1, 0, 1);
    std::vector<int> verify_indices;
    verify_indices.reserve(draft.size() + 1);

    common_batch_add(verify_batch, result.sampled_before, n_past, { seq_id }, true);
    verify_indices.push_back(0);
    for (size_t i = 0; i < draft.size(); ++i) {
        common_batch_add(verify_batch, draft[i], n_past + 1 + (llama_pos) i, { seq_id }, true);
        verify_indices.push_back((int) i + 1);
    }

    if (llama_decode(ctx, verify_batch) != 0) {
        llama_batch_free(verify_batch);
        result.failed = true;
        result.error = "speculative verify decode failed";
        return result;
    }
    std::vector<llama_token> ids;
    try {
        ids = proposal_dists.empty()
            ? common_sampler_sample_and_accept_n(sampler, ctx, verify_indices, draft)
            : common_sampler_sample_and_accept_n(sampler, ctx, verify_indices, draft, proposal_dists);
    } catch (const std::exception & e) {
        llama_batch_free(verify_batch);
        result.failed = true;
        result.error = e.what();
        return result;
    }

    std::vector<int32_t> accepted_output_indices;
    if (!ids.empty()) {
        accepted_output_indices.assign(verify_indices.begin(), verify_indices.begin() + ids.size());
    }

    if (!ids.empty()) {
        if (!common_speculative_commit(
            spec,
            ctx,
            seq_id,
            result.sampled_before,
            ids,
            (int) draft.size(),
            n_past + 1,
            accepted_output_indices)) {
            llama_batch_free(verify_batch);
            result.failed = true;
            result.error = "speculative checkpoint commit failed";
            return result;
        }
        result.ids = std::move(ids);
        result.used_speculative = true;
    }

    llama_batch_free(verify_batch);
    return result;
}
