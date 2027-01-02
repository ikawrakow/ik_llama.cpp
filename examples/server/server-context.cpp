#include "server-context.h"
#include "server-chat.h"
#include "server-common.h"
#include "server-task.h"
#include "server-queue.h"

#include "common.h"
#include "llama.h"
#include "llama-spec-features.h"
#include "log.h"
#include "sampling.h"
#include "speculative.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <optional>
#include <filesystem>
#include <regex>
#include <exception>
#include <unordered_map>

// scratch buffer for the text history without media positions (the main loop is single-threaded)
static std::vector<llama_token> spec_text_scratch;

// DFlash/DSpark (draft model family) and MTP stages work with multimodal
static bool server_speculative_multimodal_supported(const common_params_speculative & params) {
    const auto stages = params.get_resolved_stages();
    if (stages.empty()) {
        return true;
    }
    for (const auto & stage : stages) {
        // self-speculation (ngram-*/suffix) only works on text tokens -> allowed with mtmd,
        // the history is passed without media positions (server_tokens::get_text_tokens_for_spec)
        if (stage.type != COMMON_SPECULATIVE_TYPE_MTP &&
                !common_speculative_type_is_dflash_family(stage.type) &&
                stage.type != COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE &&
                stage.type != COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K &&
                stage.type != COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V &&
                stage.type != COMMON_SPECULATIVE_TYPE_NGRAM_MOD &&
                stage.type != COMMON_SPECULATIVE_TYPE_NGRAM_CACHE &&
                stage.type != COMMON_SPECULATIVE_TYPE_SUFFIX) {
            return false;
        }
    }
    return true;
}

// ---- context-checkpoint disk spill (NVMe offload for checkpoint RAM) ----
// A spilled entry keeps positions + spill_path with empty data; restore
// reloads from disk (slot-checkpoint file format), failures fall back to
// full reprocessing (status quo). Spill victims are picked by
// select_checkpoint_victim; cap eviction under lcp uses its own score.
// Slots and the prompt cache can share a file, it is removed with its last entry.
#include <cstdio>
#include <filesystem>
#include <set>
#include <chrono>
#include <sys/stat.h>

static std::list<server_prompt_checkpoint>::iterator drop_checkpoint_entry(
        std::list<server_prompt_checkpoint> & ckpts,
        std::list<server_prompt_checkpoint>::iterator it) {
    return ckpts.erase(it);
}

static void clear_checkpoints_and_spill(std::list<server_prompt_checkpoint> & ckpts) {
    ckpts.clear();
}

static void server_prompt_checkpoint_update(server_prompt_checkpoint & ckpt, llama_context * ctx, int id, int64_t n_tokens, llama_pos pos_min, llama_pos pos_max) {
    ckpt.pos_min = pos_min;
    ckpt.pos_max = pos_max;
    ckpt.n_tokens = n_tokens;

    const size_t checkpoint_size = llama_state_seq_get_size(ctx, id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    ckpt.data.resize(checkpoint_size);

    const size_t n = llama_state_seq_get_data(ctx, ckpt.data.data(), ckpt.data.size(), id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    if (n != checkpoint_size) {
        GGML_ABORT("checkpoint size mismatch: expected %zu, got %zu\n", checkpoint_size, n);
    }
}

static void log_text(const gpt_params & params_base, const std::string & text) {
    if (params_base.minilog) {
        LOG_TEE("%s\n", text.c_str());
    }
}

static bool server_slot_prompt_batch_overlaps(
        const server_slot & slot,
        int32_t batch_i0,
        int32_t batch_i1) {
    if (slot.prompt_batch_i0 < 0 || slot.prompt_batch_i1 <= slot.prompt_batch_i0) {
        return false;
    }

    return slot.prompt_batch_i0 < batch_i1 && batch_i0 < slot.prompt_batch_i1;
}
struct server_mtp_warmup {
    llama_context * ctx_tgt;
    server_slot   * slot;
};

static int32_t server_mtp_media_warmup_callback(void * user_data, const llama_batch * batch) {
    auto * data = static_cast<server_mtp_warmup *>(user_data);
    if (data == nullptr || data->slot == nullptr) {
        return 0;
    }

    return batch != nullptr
        ? common_speculative_on_target_seq_batch(data->slot->spec, data->ctx_tgt, *batch, data->slot->id, true)
        : 0;
}

static bool server_response_needs_chat_parse(oaicompat_type oaicompat) {
    return oaicompat == OAICOMPAT_TYPE_CHAT ||
        oaicompat == OAICOMPAT_TYPE_ANTHROPIC ||
        oaicompat == OAICOMPAT_TYPE_RESP;
}

static bool server_speculative_uses_target_features(const common_params_speculative & spec) {
    return spec.uses_target_features();
}

static bool server_speculative_requires_single_slot(const common_params_speculative & spec) {
    return spec.has_stage_chain();
}

static bool server_speculative_same_stage_types(
        const common_params_speculative & lhs,
        const common_params_speculative & rhs) {
    const auto lhs_stages = lhs.get_resolved_stages();
    const auto rhs_stages = rhs.get_resolved_stages();

    if (lhs_stages.size() != rhs_stages.size()) {
        return false;
    }

    for (size_t i = 0; i < lhs_stages.size(); ++i) {
        if (lhs_stages[i].type != rhs_stages[i].type) {
            return false;
        }
    }

    return true;
}

static void server_reject_dead_speculative_request_overrides(const json & data) {
    if (json_value_ptr(data, "speculative.type") != nullptr) {
        throw std::runtime_error("Error: speculative.type request override is not supported; keep the startup stage types and use speculative.stages or speculative.n_max/n_min/p_min");
    }

    if (json_value_ptr(data, "speculative.ngram_size_n") != nullptr ||
        json_value_ptr(data, "speculative.ngram_size_m") != nullptr ||
        json_value_ptr(data, "speculative.ngram_min_hits") != nullptr ||
        json_value_ptr(data, "speculative.suffix_min_match_len") != nullptr ||
        json_value_ptr(data, "speculative.suffix_max_depth") != nullptr ||
        json_value_ptr(data, "speculative.suffix_corpus") != nullptr) {
        throw std::runtime_error("Error: structural speculative overrides are startup-only; per-request overrides only support speculative.n_max, speculative.n_min, speculative.p_min, and speculative.stages");
    }
}

static common_speculative_stage_params server_parse_speculative_stage_json(const json & stage_json) {
    if (!stage_json.is_object()) {
        throw std::runtime_error("Error: speculative.stages entries must be objects");
    }
    if (!stage_json.contains("type") || !stage_json["type"].is_string()) {
        throw std::runtime_error("Error: speculative.stages entries must include a string 'type'");
    }

    common_speculative_stage_params stage;
    stage.type = common_speculative_type_from_name(stage_json["type"].get<std::string>());
    if (stage.type == COMMON_SPECULATIVE_TYPE_COUNT) {
        throw std::runtime_error("Error: unknown speculative stage type in speculative.stages");
    }

    for (const auto & item : stage_json.items()) {
        if (item.key() == "type") {
            continue;
        }

        if (item.key() == "n_max") {
            stage.n_max = item.value().get<int32_t>();
            if (stage.n_max < 0) {
                throw std::runtime_error("Error: speculative.stages[].n_max must be >= 0");
            }
            continue;
        }

        if (item.key() == "n_min") {
            stage.n_min = item.value().get<int32_t>();
            if (stage.n_min < 0) {
                throw std::runtime_error("Error: speculative.stages[].n_min must be >= 0");
            }
            continue;
        }

        if (item.key() == "p_min") {
            stage.p_min_auto = item.value() == "auto";
            if (stage.p_min_auto && stage.type != COMMON_SPECULATIVE_TYPE_DFLASH) {
                throw std::runtime_error("Error: speculative.stages[].p_min \"auto\" is supported for DFlash2 only (stage type dflash)");
            }
            stage.p_min = stage.p_min_auto ? 0.0f : item.value().get<float>();
            if (stage.p_min < 0.0f) {
                throw std::runtime_error("Error: speculative.stages[].p_min must be >= 0");
            }
            continue;
        }

        if (item.key() == "heads" || item.key() == "mtp_heads") {
            stage.mtp_heads = item.value().get<int32_t>();
            if (stage.mtp_heads < 0) {
                throw std::runtime_error("Error: speculative.stages[].heads must be >= 0");
            }
            continue;
        }

        throw std::runtime_error("Error: per-request speculative.stages only support type, n_max, n_min, p_min, and heads; structural stage overrides are startup-only");
    }

    return stage;
}

server_context::~server_context() {
    // Speculative state may reference the live target context during teardown.
    for (server_slot& slot : slots) {
        if (slot.ctx_sampling != nullptr) {
            common_sampler_free(slot.ctx_sampling);
        }
        common_speculative_free(slot.spec);
        slot.spec = nullptr;
    }

    if (ctx) {
        llama_free(ctx);
        ctx = nullptr;
    }

    if (model) {
        llama_free_model(model);
        model = nullptr;
    }
    // Free multimodal
    mtmd_free(mctx);
    params_base.speculative.clear_dft();
    llama_batch_free(batch);
}

// very large scales overflow and leave NaNs in the KV cache that break all later requests
static bool lora_scale_valid(double scale) {
    return std::fabs(scale) <= 1000.0;
}

bool server_context::load_model(const gpt_params& params_) {
    params_base = params_;

    // without embeddings, only the last prompt token or the draft of a slot needs logits
    if (params_base.worst_graph_tokens == 0 && !params_base.embedding && !params_base.logits_all) {
        const int32_t n_draft = params_base.speculative.has_stage_chain() ? params_base.speculative.get_max_stage_n_max() : 0;
        params_base.worst_graph_tokens = std::min(params_base.n_ubatch == 0 ? params_base.n_batch : params_base.n_ubatch, params_base.n_parallel*(1 + n_draft));
    }

    llama_init_result llama_init = llama_init_from_gpt_params(params_base);

    model = llama_init.model;
    ctx = llama_init.context;
    lora_adapters = llama_init.lora_adapters;

    if (model == nullptr) {
        LOG_ERROR("unable to load model", { {"model", params_base.model} });
        return false;
    }

    if (params_base.lora_init_without_apply) {
        for (auto & la : lora_adapters) {
            la.scale = 0.0f;
        }
    }
    lora_applied = default_lora();

    if (!parse_lora_aliases()) {
        return false;
    }

    try {
        decision.init(model);
    } catch (const std::exception & e) {
        SRV_ERR("failed to init decision model: %s\n", e.what());
        return false;
    }

    n_ctx = llama_n_ctx(ctx);

    add_bos_token = llama_should_add_bos_token(model);
    has_eos_token = llama_add_eos_token(model) != 1;

    if (!common_speculative_prepare_startup(params_base, false)) {
        return false;
    }

    if (server_speculative_requires_single_slot(params_base.speculative) && params_base.n_parallel > 1) {
        LOG_ERROR("Speculative decoding is currently limited to a single server slot: restart with -np 1, or drop the --spec-type stage(s) to keep parallel slots.\n", {
            {"n_parallel", params_base.n_parallel},
            {"stage_chain", common_speculative_stage_chain_to_str(params_base.speculative)},
        });
        return false;
    }
    const bool has_draft_model = params_base.speculative.has_dft();
    std::string & mmproj_path = params_base.mmproj.path;
    if (!mmproj_path.empty()) {
        mtmd_context_params mparams = mtmd_context_params_default();
        mparams.use_gpu = params_base.mmproj_use_gpu;
        mparams.flash_attn_type = params_base.mtmd_flash_attn;
        mparams.print_timings = false;
        mparams.n_threads = params_base.n_threads_mtmd != -1 ? params_base.n_threads_mtmd
                             : params_base.n_threads_batch != -1 ? params_base.n_threads_batch
                                                                 : params_base.n_threads;
        mparams.verbosity = params_base.verbosity > 0 ? GGML_LOG_LEVEL_DEBUG : GGML_LOG_LEVEL_INFO;
        mparams.image_min_tokens = params_base.image_min_tokens;
        mparams.image_max_tokens = params_base.image_max_tokens;
        mparams.media_marker = get_media_marker();
        mctx = mtmd_init_from_file(mmproj_path.c_str(), model, mparams);
        if (mctx == nullptr) {
            LOG_ERROR("failed to load multimodal model, %s\n", mmproj_path.c_str());
            return false;
        }

        // non-causal: whole image must fit in one ubatch
        if (mtmd_decode_use_non_causal(mctx) && mtmd_get_image_max_tokens(mctx) > params_base.n_ubatch) {
            SRV_WRN("%s\n", "capping image tokens to n_ubatch for non-causal projector");
            mtmd_set_image_max_tokens(mctx, params_base.n_ubatch);
        }
        LOG_INFO("loaded multimodal model, %s\n", mmproj_path.c_str());

        //if (params.n_cache_reuse) {
        //    params_base.n_cache_reuse = 0;
        //    SRV_WRN("%s\n", "cache_reuse is not supported by multimodal, it will be disabled");
        //}

        if (has_draft_model) {
            SRV_WRN("%s\n", "draft-model speculative decode requested with multimodal; validated below");
        }

        if (!server_speculative_multimodal_supported(params_base.speculative)) {
            params_base.speculative.type = COMMON_SPECULATIVE_TYPE_NONE;
            params_base.speculative.stages.clear();
            params_base.has_mtp = false;
            SRV_WRN("%s\n", "speculative decoding is not supported by multimodal, it will be disabled");
        }
    }

    if (!common_speculative_finalize_startup(params_base, model)) {
        return false;
    }

    return true;
}

void server_context::init() {
    const int32_t n_ctx_slot = n_ctx / params_base.n_parallel;

    const char * model_arch = llama_model_arch_string(model);
    if (!params_base.use_jinja && model_arch != nullptr &&
            (std::string(model_arch) == "lfm2" || std::string(model_arch) == "lfm2moe")) {
        params_base.use_jinja = true;
        SRV_WRN("%s\n", "LFM2 model detected: enabling Jinja chat templates automatically");
    }

    if (!system_prompt.empty() && llama_model_has_recurrent(model)) {
        throw std::runtime_error("server system prompts are unsupported for recurrent and hybrid models because their state cannot be rewound to the end of the system prompt");
    }

    LOG_INFO("initializing slots", { {"n_slots", params_base.n_parallel} });

    if (params_base.has_mtp) {
        SRV_INF("%s\n", "MTP needs embeddings on decode, enabling");
        llama_set_embeddings(ctx, true);
    }

    const bool requested_spec = params_base.speculative.has_stage_chain();
    bool can_spec = true;
    if (!params_base.dry_run) {
        can_spec = common_speculative_is_compat(ctx);
    }
    if (!can_spec && requested_spec) {
        SRV_WRN("%s", "speculative decoding not supported by this context\n");
    }

    for (int i = 0; i < params_base.n_parallel; i++) {
        server_slot slot;

        slot.id = i;
        slot.ctx = ctx;
        slot.n_ctx = n_ctx_slot;
        slot.n_predict = params_base.n_predict;
        slot.mctx = mctx;
        slot.cache_tokens.has_mtmd = mctx != nullptr;
        slot.params.think_tokens = params_base.think_tokens;
        if (params_base.think_tokens.exclude) {
            SRV_WRN("Exclude reasoning tokens when selecting slot based on similarity: start: %s, end: %s\nuse `--reasoning-tokens none` to disable.\n", params_base.think_tokens.begin.c_str(), params_base.think_tokens.end.c_str() );
        }
        else {
            SRV_WRN("%s", "Include reasoning tokens when selecting slot based on similarity\nuse `--reasoning-tokens auto` to exclude reasoning tokens.\n");
        }
        LOG_INFO("new slot", {
            {"id_slot",    slot.id},
            {"n_ctx_slot", slot.n_ctx}
            });

        int ga_n = params_base.grp_attn_n;
        int ga_w = params_base.grp_attn_w;

        if (ga_n != 1 && !llama_supports_ctx_shift(slot.ctx)) {
            // self-extend re-positions cached rows, which a compacted layer cannot represent
            LOG_WARNING("%s\n", "self-extend is not supported by this context's KV cache, it will be disabled");
            ga_n = 1;
            ga_w = 512;
        }

        if (ga_n != 1) {
            GGML_ASSERT(ga_n > 0 && "ga_n must be positive");                       // NOLINT
            GGML_ASSERT(ga_w % ga_n == 0 && "ga_w must be a multiple of ga_n");             // NOLINT
            //GGML_ASSERT(n_ctx_train % ga_w == 0     && "n_ctx_train must be a multiple of ga_w");    // NOLINT
            //GGML_ASSERT(n_ctx >= n_ctx_train * ga_n && "n_ctx must be at least n_ctx_train * ga_n"); // NOLINT

            LOG_INFO("slot self-extend", {
                {"id_slot", slot.id},
                {"ga_n",    ga_n},
                {"ga_w",    ga_w}
                });
        }

        slot.ga_i = 0;
        slot.ga_n = ga_n;
        slot.ga_w = ga_w;

        slot.params.speculative = params_base.speculative;
        slot.sparams = params_base.sparams;
        // try speculative decoding
        if (can_spec && requested_spec) {
            switch (common_speculative_try_init(params_base.speculative, slot.ctx, &slot.spec)) {
            case COMMON_SPECULATIVE_INIT_READY:
                if (mctx && !server_speculative_multimodal_supported(slot.params.speculative)) {
                    SRV_ERR("%s\n", "speculative decoding is not supported with multimodal");
                    return;
                }
                SLT_INF(slot, "%s", "speculative decoding context initialized\n");
                break;
            case COMMON_SPECULATIVE_INIT_ERR_RECURRENT:
                SRV_ERR("%s", "failed to initialize recurrent speculative context\n");
                throw std::runtime_error("recurrent speculative context initialization failed");
            case COMMON_SPECULATIVE_INIT_ERR_MTP:
                SRV_ERR("%s", "failed to initialize MTP speculative context\n");
                throw std::runtime_error("MTP speculative context initialization failed");
            case COMMON_SPECULATIVE_INIT_ERR_GENERIC:
                SRV_ERR("%s", "failed to initialize speculative decoding context\n");
                throw std::runtime_error("speculative decoding context initialization failed");
            case COMMON_SPECULATIVE_INIT_SKIPPED:
                break;
            }
        }

        slot.reset();
        slot.lora = lora_applied;

        slots.push_back(std::move(slot));
    }

    default_generation_settings_for_props = get_formatted_generation(slots.front());
    default_generation_settings_for_props["seed"] = -1;

    // the update_slots() logic will always submit a maximum of n_batch or n_parallel tokens
    // note that n_batch can be > n_ctx (e.g. for non-causal attention models such as BERT where the KV cache is not used)
    {
        const int32_t n_batch = llama_n_batch(ctx);

        // only a single seq_id per token is needed
        batch = llama_batch_init(std::max(n_batch, params_base.n_parallel), 0, 1);
    }

    metrics.init();

    bool reuse_forced_off = false;
    if (llama_model_is_openpangu(model) && params_base.has_mtp &&
        (params_base.ctx_checkpoints_n > 0 || params_base.cache_ram_mib != 0)) {
        LLAMA_LOG_WARN("context checkpoints and prompt cache are disabled for openPangu while MTP is enabled: the MTP companion keeps its own conv slot, which no saved target state carries\n");
        params_base.ctx_checkpoints_n = 0;
        params_base.cache_ram_mib    = 0;
        reuse_forced_off = true;
    }
    if (params_base.ctx_checkpoints_n < 2 && params_base.ctx_checkpoint_eviction == COMMON_CHECKPOINT_EVICTION_LCP) {
        // lcp needs a root and a prompt-end checkpoint
        params_base.ctx_checkpoint_eviction = COMMON_CHECKPOINT_EVICTION_VARIANCE;
    }

    if (params_base.cache_ram_mib != 0 && llama_model_supports_partial_kv_reuse(model)) {
        if (params_base.cache_ram_mib < 0) {
            LLAMA_LOG_INFO("prompt cache is enabled, size limit: %s\n", "no limit");
        }
        else {
            LLAMA_LOG_INFO("prompt cache is enabled, size limit: %d MiB\n", params_base.cache_ram_mib);
        }
        LLAMA_LOG_INFO("%s", "use `--cache-ram 0` to disable the prompt cache\n");
        // only apply ram size limit. No token limit for now.
        prompt_cache = std::make_unique<server_prompt_cache>(ctx, params_base.cache_ram_mib, 0);
    }
    else {
        if (params_base.cache_ram_mib != 0) {
            LLAMA_LOG_WARN("prompt cache is disabled because this model has private state outside the generic KV cache\n");
        } else if (!reuse_forced_off) {
            LLAMA_LOG_INFO("%s", "prompt cache is disabled - use `--cache-ram N` to enable it\n");
        }
    }

    if (!params_base.ctx_checkpoint_spill_dir.empty()) {
        // checkpoint spill: fresh session owns the dir; drop stale files
        // from crashed runs so orphans can never accumulate
        fs_create_directory_with_parents(params_base.ctx_checkpoint_spill_dir);
        int wiped = 0;
        for (const auto & entry : std::filesystem::directory_iterator(params_base.ctx_checkpoint_spill_dir)) {
            if (entry.path().filename().string().rfind("ckpt-s", 0) == 0 && std::filesystem::remove(entry.path())) {
                wiped++;
            }
        }
        LLAMA_LOG_INFO("checkpoint spill dir %s ready (%d stale files wiped)\n",
            params_base.ctx_checkpoint_spill_dir.c_str(), wiped);
    }

    // populate chat template params
    {
        common_chat_templates_ptr chat_templates;

        try {
            chat_templates = common_chat_templates_init(model, params_base.chat_template);

            LOG_INF("%s: chat template, example_format: '%s'\n", __func__,
                common_chat_format_example(chat_templates.get(), params_base.use_jinja, params_base.default_template_kwargs).c_str());

        }
        catch (const std::exception & e) {
            SRV_ERR("%s: chat template parsing error: %s\n", __func__, e.what());
            SRV_ERR("%s: please consider enabling jinja via --jinja, or use a custom chat template via --chat-template\n", __func__);
            SRV_ERR("%s: for example:  --chat-template chatml\n", __func__);
        }

        // thinking is enabled if:
            // 1. It's not explicitly disabled via --reasoning off
            // 2. The chat template supports it
        const bool template_supports_thinking = params_base.use_jinja && common_chat_templates_support_enable_thinking(chat_templates.get());
        const bool enable_thinking = params_base.enable_reasoning != 0 && template_supports_thinking;

        chat_params = {
            /* use_jinja             */ params_base.use_jinja,
            /* prefill_assistant     */ params_base.prefill_assistant,
            /* reasoning_format      */ params_base.reasoning_format,
            /* chat_template_kwargs  */ params_base.default_template_kwargs,
            /* tmpls                 */ std::move(chat_templates),
            /* allow_image           */ mctx ? mtmd_support_vision(mctx) : false,
            /* allow_audio           */ mctx ? mtmd_support_audio(mctx) : false,
            /* enable_thinking       */ enable_thinking,
            /* parallel_tool_calls  */ params_base.parallel_tool_calls,
            /* reasoning_budget      */ params_base.reasoning_budget,
            /* reasoning_budget_msg  */ params_base.reasoning_budget_message,
            /* force_pure_content    */ params_base.force_pure_content_parser
           // /* media_path            */ params_base.media_path,
        };
    }

}


void server_slot::prompt_save(server_prompt_cache& prompt_cache) const {
    assert(server_cached_prompt.data.size() == 0);

    const size_t cur_size = llama_state_seq_get_size(ctx, id, 0);

    LLAMA_LOG_INFO(" - saving prompt with length %d, total state size = %.3f MiB\n",
        (int)server_cached_prompt.tokens.size(), cur_size / (1024.0 * 1024.0));

    auto* cur = prompt_cache.alloc(server_cached_prompt, cur_size);
    if (cur == nullptr) {
        return;
    }

    llama_state_seq_get_data(ctx, cur->data.data(), cur_size, id, 0);
}

void server_slot::prompt_load(server_prompt_cache& prompt_cache, const server_tokens& tokens, float min_reusable_fraction, bool use_lcp) {
    bool res = prompt_cache.load(server_cached_prompt, tokens, ctx, id, min_reusable_fraction, use_lcp);
    if (!res) {
        LLAMA_LOG_INFO("failed to load prompt from cache\n");
    }
}

void server_slot::reset() {
    n_prompt_tokens = 0;
    last_gentxt_len = 0;
    generated_text = "";
    truncated = false;
    stopped_eos = false;
    stopped_word = false;
    stopped_limit = false;
    stopping_word = "";
    n_past = 0;
    n_past_prompt = 0;
    n_past_lcp = -1;
    n_past_msg = -1;
    n_discarded_prompt = 0;
    n_kept_prompt = 0;
    prompt_batch_i0 = -1;
    prompt_batch_i1 = -1;
    n_sent_text = 0;
    drafted.clear();
    draft_proposal_dists.clear();
    spec_target_only = false;
    i_batch_dft.clear();
    spec_prompt_warmup_failed = false;
    n_sent_token_probs = 0;
    infill = false;
    ga_i = 0;
    n_past_se = 0;
    chat_format = COMMON_CHAT_FORMAT_CONTENT_ONLY;
    llama_rewind_ckpt_release(ctx, {LLAMA_CHECKPOINT_REWIND, -1, -1}, id);
    logit_bias.clear();
    token_buffer.clear();
    rewind_count = 0;
    n_buffer = 0;
    rewind_status = false;

    generated_token_probs.clear();
    generated_tokens.clear();
    checkpoint_pos = -1;
    image_just_processed = false;
    do_checkpoint = false;
    do_checkpoint_lcp = false;
    do_rewind_chekpoint = false;
    if (spec != nullptr) {
        common_speculative_clear_sequence(spec, id, false, true);
    }
    positional_bans.clear();
    ban_phrases.clear();
    ban_regex.clear();
    ban_regex_ci.clear();

    allow_rules.clear();
    allow_pieces.clear();
    allow_kws.clear();
    allow_kw_delay = 0;
    allow_idx = 0;

    // Reset speculative decoding stats
    n_draft_total = 0;
    n_draft_accepted = 0;
    n_draft_by_depth.clear();
    n_draft_accepted_by_depth.clear();
    chat_msg = {};
    json_schema = json();
    generated_tool_call_ids.clear();

    anthropic_thinking_block_started = false;
    anthropic_text_block_started = false;

    oai_resp_thinking_block_started = false;
    oai_resp_text_block_started = false;
    oai_resp_id.clear();
    oai_resp_reasoning_id.clear();
    oai_resp_message_id.clear();
    oai_resp_fc_id.clear();

    task.reset();
}

bool server_slot::need_embd() const {
    return embedding;
}

bool server_slot::uses_mtp() const {
    return params.speculative.has_stage_type(COMMON_SPECULATIVE_TYPE_MTP);
}

bool server_slot::has_budget(gpt_params& global_params) {
    n_remaining = -1;
    if (params.n_predict == -1 && global_params.n_predict == -1) {
        return true; // limitless
    }

    if (params.n_predict != -1) {
        n_remaining = params.n_predict - n_decoded;
    }
    else if (global_params.n_predict != -1) {
        n_remaining = global_params.n_predict - n_decoded;
    }

    return n_remaining > 0; // no budget
}

bool server_slot::available() const {
    return state == SLOT_STATE_IDLE && command == SLOT_COMMAND_NONE;
}

bool server_slot::is_processing() const {
    return (state == SLOT_STATE_IDLE && command == SLOT_COMMAND_LOAD_PROMPT) || state == SLOT_STATE_PROCESSING;
}

void server_slot::add_token_string(const completion_token_output& token) {
    if (command == SLOT_COMMAND_RELEASE) {
        return;
    }
    generated_token_probs.push_back(token);
}

bool server_slot::can_speculate() const {
    return !spec_prompt_warmup_failed && (!!spec || uses_mtp());
}

int server_slot::get_n_draft_max() const {
    if (!can_speculate()) {
        return 0;
    }

    // determine the max draft that fits the current slot state
    int n_draft_max = params.speculative.get_max_stage_n_max();
    const int configured_dflash_n_max = common_speculative_get_configured_n_max(spec);
    if (configured_dflash_n_max > 0) {
        n_draft_max = configured_dflash_n_max;
    }

    // note: slot.prompt is not yet expanded with the `id` token sampled above
    //       also, need to leave space for 1 extra token to allow context shifts
    n_draft_max = std::min(n_draft_max, n_ctx - n_past - 2);

    if (n_remaining > 0) {
        n_draft_max = std::min(n_draft_max, n_remaining - 1);
    }

    SLT_DBG(*this, "max possible draft: %d\n", n_draft_max);

    const int min_usable_draft = params.speculative.get_min_usable_stage_n_min();
    if (n_draft_max < min_usable_draft) {
        SLT_DBG(*this, "the max possible draft is too small: %d < %d - skipping speculative decoding\n", n_draft_max, min_usable_draft);
        n_draft_max = 0;
    }
    return n_draft_max;
}

void server_slot::release() {
    // Also release slots with a pending prompt (IDLE + LOAD_PROMPT), e.g. after
    // a rejected request, so they cannot keep the slot busy until the KV is full.
    if (is_processing()) {
        if (state == SLOT_STATE_PROCESSING) {
            t_token_generation = (ggml_time_us() - t_start_generation) / 1e3;
        }
        command = SLOT_COMMAND_RELEASE;
        state = SLOT_STATE_IDLE;
        task.reset();
    }
    spec_target_only = false;
    llama_decode_reset();
}


json server_slot::get_formatted_timings() const {
    json timings = json{
        {"prompt_n",               n_prompt_tokens_processed},
        {"prompt_ms",              t_prompt_processing},
        {"prompt_per_token_ms",    t_prompt_processing / n_prompt_tokens_processed},
        {"prompt_per_second",      1e3 / t_prompt_processing * n_prompt_tokens_processed},

        {"predicted_n",            n_decoded},
        {"predicted_ms",           t_token_generation},
        {"predicted_per_token_ms", t_token_generation / n_decoded},
        {"predicted_per_second",   1e3 / t_token_generation * n_decoded},

        {"n_ctx",           n_ctx},
        {"n_past",           n_past},
    };
    if (n_draft_total > 0) {
        timings["draft_n"]          = n_draft_total;
        timings["draft_n_accepted"] = n_draft_accepted;
        json by_depth = json::array();
        for (size_t i = 0; i < n_draft_by_depth.size(); ++i) {
            if (n_draft_by_depth[i] <= 0) {
                continue;
            }
            const int32_t accepted = i < n_draft_accepted_by_depth.size()
                ? n_draft_accepted_by_depth[i] : 0;
            by_depth.push_back({
                {"depth",            (int32_t) i + 1},
                {"draft_n",          n_draft_by_depth[i]},
                {"draft_n_accepted", accepted},
            });
        }
        if (!by_depth.empty()) {
            timings["draft_by_depth"] = by_depth;
        }
    }
    return timings;
}

result_timings server_slot::get_timings() const {
    result_timings timings;
    timings.prompt_n = n_prompt_tokens_processed;
    timings.prompt_ms = t_prompt_processing;
    timings.prompt_per_token_ms = t_prompt_processing / n_prompt_tokens_processed;
    timings.prompt_per_second = 1e3 / t_prompt_processing * n_prompt_tokens_processed;

    timings.predicted_n = n_decoded;
    timings.predicted_ms = t_token_generation;
    timings.predicted_per_token_ms = t_token_generation / n_decoded;
    timings.predicted_per_second = 1e3 / t_token_generation * n_decoded;

    timings.n_ctx = n_ctx;
    timings.n_past = n_past;


    // Add speculative metrics
    if (n_draft_total > 0) {
        timings.draft_n = n_draft_total;
        timings.draft_n_accepted = n_draft_accepted;
        timings.draft_n_by_depth = n_draft_by_depth;
        timings.draft_n_accepted_by_depth = n_draft_accepted_by_depth;
    }

    return timings;
}

const common_chat_msg& server_slot::update_chat_msg(bool is_partial, std::vector<common_chat_msg_diff>& diffs,
    bool filter_tool_calls) {
    const bool muse = params.chat_parser_params.format == COMMON_CHAT_FORMAT_PEG_MUSE_GLIMMER;
    auto msg_prv_copy = chat_msg;
    common_chat_msg new_msg;
    try {
        // text held back as a possible stop string is parsed only after the stop check releases it
        new_msg = common_chat_parse(
            is_partial ? generated_text.substr(0, n_sent_text) : generated_text,
            /* is_partial= */ is_partial,
            params.chat_parser_params);
    } catch (const std::exception & e) {
        // An output the chat parser rejects must not kill the server. Surface it as content so
        // the request still completes with what the model generated.
        LOG_ERROR("chat parse failed, returning raw text", {
            {"id_slot", id},
            {"error",   e.what()},
        });
        new_msg.role    = "assistant";
        new_msg.content = generated_text;
    }
    if (!new_msg.empty() || (muse && !is_partial)) {
        //new_msg.ensure_tool_call_ids_set(generated_tool_call_ids, gen_tool_call_id);
        new_msg.set_tool_call_ids(generated_tool_call_ids, gen_tool_call_id);
        chat_msg = new_msg;
        std::vector<common_chat_msg_diff> all_diffs;
        try {
            all_diffs = common_chat_msg_diff::compute_diffs(msg_prv_copy, chat_msg, !muse);
        } catch (const std::exception & e) {
            // compute_diffs() rejects non-append-only messages; don't terminate the server.
            LOG_WRN("%s: failed to compute chat message diffs: %s\n", __func__, e.what());
        }

        if (!filter_tool_calls) {
            diffs = std::move(all_diffs);
        } else {
            for (auto & d : all_diffs) {
                // If this is a new type of delta, flush all currently pending tool call names
                for (size_t i = 0; i < chat_msg.tool_calls.size(); ++i) {
                    if (sent_tool_call_names.count(i) || chat_msg.tool_calls[i].name.empty()) {
                        continue;
                    }
                    if (d.tool_call_index != i || !d.tool_call_delta.arguments.empty()) {
                        common_chat_msg_diff header;
                        header.tool_call_index = i;
                        header.tool_call_delta.id = chat_msg.tool_calls[i].id;
                        header.tool_call_delta.name = chat_msg.tool_calls[i].name;
                        diffs.push_back(std::move(header));
                        sent_tool_call_names.insert(i);
                    }
                }

                if (d.tool_call_index == std::string::npos) {
                    diffs.push_back(std::move(d));
                } else {
                    size_t i = d.tool_call_index;
                    if (sent_tool_call_names.count(i)) {
                        if (!d.tool_call_delta.arguments.empty()) {
                            d.tool_call_delta.name = "";
                            d.tool_call_delta.id = "";
                            diffs.push_back(std::move(d));
                        }
                    } else {
                        // Not sent yet.
                        if (!d.tool_call_delta.arguments.empty() || !is_partial) {
                            d.tool_call_delta.name = chat_msg.tool_calls[i].name;
                            d.tool_call_delta.id = chat_msg.tool_calls[i].id;
                            diffs.push_back(std::move(d));
                            sent_tool_call_names.insert(i);
                        } else {
                            // Suppress
                        }
                    }
                }
            }
            // Final check at EOF
            if (!is_partial) {
                for (size_t i = 0; i < chat_msg.tool_calls.size(); ++i) {
                    if (!sent_tool_call_names.count(i) && !chat_msg.tool_calls[i].name.empty()) {
                        common_chat_msg_diff header;
                        header.tool_call_index = i;
                        header.tool_call_delta.id = chat_msg.tool_calls[i].id;
                        header.tool_call_delta.name = chat_msg.tool_calls[i].name;
                        diffs.push_back(std::move(header));
                        sent_tool_call_names.insert(i);
                    }
                }
            }
        }
    }
    return chat_msg;
}


size_t server_slot::find_stopping_strings(const std::string& text, const size_t last_token_size, bool is_full_stop) {
    size_t stop_pos = std::string::npos;

    for (const std::string& word : params.antiprompt) {
        size_t pos;

        if (is_full_stop) {
            const size_t tmp = word.size() + last_token_size;
            const size_t from_pos = text.size() > tmp ? text.size() - tmp : 0;

            pos = text.find(word, from_pos);
        }
        else {
            pos = string_find_partial_stop(text, word);
        }

        if (pos != std::string::npos && (stop_pos == std::string::npos || pos < stop_pos)) {
            if (is_full_stop) {
                stopped_word = true;
                stopping_word = word;
                has_next_token = false;
            }
            stop_pos = pos;
        }
    }

    return stop_pos;
}

void server_slot::print_timings() const {
    char buffer[512];
    double t_prompt = t_prompt_processing / n_prompt_tokens_processed;
    double n_prompt_second = 1e3 / t_prompt_processing * n_prompt_tokens_processed;

    double t_gen = t_token_generation / n_decoded;
    double n_gen_second = 1e3 / t_token_generation * n_decoded;

    SLT_INF(*this,
        "\n"
        "prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n"
        "       eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n"
        "      total time = %10.2f ms / %5d tokens\n",
        t_prompt_processing, n_prompt_tokens_processed, t_prompt, n_prompt_second,
        t_token_generation, n_decoded, t_gen, n_gen_second,
        t_prompt_processing + t_token_generation, n_prompt_tokens_processed + n_decoded);

    if (n_draft_total > 0) {
        const float draft_ratio = (float)n_draft_accepted / n_draft_total;
        SLT_CNT(*this,
            "draft acceptance rate = %0.5f (%5d accepted / %5d generated)\n",
            draft_ratio, n_draft_accepted, n_draft_total
        );
    }
    common_speculative_print_stats(spec, n_gen_second, n_decoded, n_past,
        const_cast<common_params_speculative *>(&params.speculative));
}

void server_metrics::init() {
    t_start = ggml_time_us();
}

void server_metrics::on_prompt_eval(const server_slot& slot) {
    n_prompt_tokens_processed_total += slot.n_prompt_tokens_processed;
    n_prompt_tokens_processed += slot.n_prompt_tokens_processed;
    t_prompt_processing += slot.t_prompt_processing;
    t_prompt_processing_total += slot.t_prompt_processing;
}

void server_metrics::on_prediction(const server_slot& slot) {
    n_tokens_predicted_total += slot.n_decoded;
    n_tokens_predicted += slot.n_decoded;
    t_tokens_generation += slot.t_token_generation;
    t_tokens_generation_total += slot.t_token_generation;
}

void server_metrics::reset_bucket() {
    n_prompt_tokens_processed = 0;
    t_prompt_processing = 0;
    n_tokens_predicted = 0;
    t_tokens_generation = 0;
}

std::vector<llama_token> server_context::tokenize(const json& json_prompt, bool add_special) const {
    // TODO: currently, we tokenize using special tokens by default
    //       this is not always correct (see https://github.com/ggerganov/llama.cpp/pull/4160#issuecomment-1824826216)
    //       but it's better compared to completely ignoring ChatML and other chat templates
    const bool TMP_FORCE_SPECIAL = true;

    // If `add_bos` is true, we only add BOS, when json_prompt is a string,
    // or the first element of the json_prompt array is a string.
    std::vector<llama_token> prompt_tokens;

    if (json_prompt.is_array()) {
        bool first = true;
        for (const auto& p : json_prompt) {
            if (p.is_string()) {
                auto s = p.template get<std::string>();

                std::vector<llama_token> p;
                if (first) {
                    p = ::common_tokenize(ctx, s, add_special, TMP_FORCE_SPECIAL);
                    first = false;
                }
                else {
                    p = ::common_tokenize(ctx, s, false, TMP_FORCE_SPECIAL);
                }

                prompt_tokens.insert(prompt_tokens.end(), p.begin(), p.end());
            }
            else {
                if (first) {
                    first = false;
                }

                prompt_tokens.push_back(p.template get<llama_token>());
            }
        }
    }
    else {
        auto s = json_prompt.template get<std::string>();
        prompt_tokens = ::common_tokenize(ctx, s, add_special, TMP_FORCE_SPECIAL);
    }

    return prompt_tokens;
}

server_slot* server_context::get_slot_by_id(int id) {
    for (server_slot& slot : slots) {
        if (slot.id == id) {
            return &slot;
        }
    }

    return nullptr;
}

float server_context::calculate_slot_f_keep(const server_slot & slot, llama_context * ctx,const server_tokens & a, const server_tokens & b) {
    float f_keep = 0.0f;
    if (!a.empty()) {
        if (slot.ga_n == 1 && slot.n_discarded_prompt > 0 && b.size() >= slot.n_ctx) {
            f_keep = a.get_cached_tokens_similarity(slot.ctx, b, slot.params.n_keep + add_bos_token, slot.n_discarded_prompt);
        }
        else {
            f_keep = a.get_cached_tokens_similarity(slot.ctx, b, 0, 0);
        }
    }
    return f_keep;
}

std::pair<common_prefix, float> server_context::calculate_slot_similarity(const server_slot& slot, llama_context* ctx, const server_tokens& a, const server_tokens& b) {
    std::pair<common_prefix, float> sim;
    // length of the Longest Common Prefix between the current slot's prompt and the input prompt
    common_prefix lcp_len = a.get_common_prefix(slot.ctx, b);
    // fraction of the Longest Common Prefix length with respect to the input prompt and cached prompt length
    float sim_cur = a.get_tokens_similarity(slot.ctx, b, 0, 0);
    // handle context shift
    if (slot.ga_n == 1 && slot.n_discarded_prompt > 0 && b.size() >= slot.n_ctx) {
        float sim_cur_ctx_shift = a.get_tokens_similarity(slot.ctx, b, slot.n_kept_prompt, slot.n_discarded_prompt);
        if (sim_cur_ctx_shift > sim_cur) {
            sim_cur = sim_cur_ctx_shift;
        }
    }
    sim.first = lcp_len;
    sim.second = sim_cur;
    return sim;
}

void server_context::copy_data_to_cached_prompt(const server_tokens & tokens, server_slot & slot) {
    slot.server_cached_prompt.tokens = tokens.clone(); // copy cache tokens
    slot.server_cached_prompt.n_discarded_prompt = slot.n_discarded_prompt;
    slot.server_cached_prompt.n_kept_prompt = slot.n_kept_prompt;
    slot.server_cached_prompt.think_tokens = slot.params.think_tokens;
    slot.server_cached_prompt.lora = slot.lora;
}

server_slot* server_context::get_available_slot(const server_task& task) {
    server_slot* ret = nullptr;
    bool update_cache = false;

    // find the slot that has at least n% prompt similarity
    if (ret == nullptr && slot_prompt_similarity != 0.0f) {
        int max_lcp_len = 0;
        float sim_best = 0;

        for (server_slot& slot : slots) {
            // skip the slot if it is not available
            if (!slot.available()) {
                continue;
            }
            auto& cache_tokens = slot.cache_tokens;
            // skip the slot if it does not contains prompt
            if (cache_tokens.empty()) {
                continue;
            }
            if (slot.lora != task.lora) {
                continue;
            }
            std::pair<common_prefix, float> sim;
            if (slot.params.think_tokens.exclude) {
                server_tokens cache_tokens_exclude_think = slot.cache_tokens.get_tokens_exclude_think(slot.ctx, slot.params.think_tokens);
                server_tokens prompt_tokens_exclude_think = task.tokens.get_tokens_exclude_think(slot.ctx, slot.params.think_tokens);
                sim = calculate_slot_similarity(slot, ctx, cache_tokens_exclude_think, prompt_tokens_exclude_think);
            }
            else {
                sim = calculate_slot_similarity(slot, ctx, cache_tokens, task.tokens);
            }
            common_prefix lcp_len = sim.first;
            float sim_cur = sim.second;

            // select the current slot if the criteria match
            if (sim_cur > sim_best && sim_cur > slot_prompt_similarity) {
                sim_best = sim_cur;
                max_lcp_len = lcp_len.first;
                ret = &slot;
            }
        }
        if (ret != nullptr) {
            LOG_VERBOSE("selected slot by lcp similarity", {
                {"id_slot", ret->id},
                {"max_lcp_len", max_lcp_len},
                {"similarity", sim_best},
                });
        }
    }

    // find the slot that has been least recently used
    if (ret == nullptr) {
        int64_t t_last = ggml_time_us();
        for (server_slot& slot : slots) {
            // skip the slot if it is not available
            if (!slot.available()) {
                continue;
            }
            // select the current slot if the criteria match
            if (slot.t_last_used < t_last) {
                t_last = slot.t_last_used;
                ret = &slot;
            }
        }

        if (ret != nullptr) {
            LOG_VERBOSE("selected slot by lru", {
                {"id_slot", ret->id},
                {"t_last", t_last},
                });
        }
    }
    if (ret) {
        auto& tokens = ret->cache_tokens;
        float f_keep = 0;
        size_t cache_token_size = tokens.size();
        if (!tokens.empty()) {
            if (ret->params.think_tokens.exclude) {
                server_tokens cache_exclude_think = tokens.get_tokens_exclude_think(ret->ctx, ret->params.think_tokens);
                server_tokens prompt_exclude_think = task.tokens.get_tokens_exclude_think(ret->ctx, ret->params.think_tokens);

                cache_token_size = cache_exclude_think.size();
                f_keep = calculate_slot_f_keep(*ret, ret->ctx, cache_exclude_think, prompt_exclude_think);
            }
            else {
                f_keep = calculate_slot_f_keep(*ret, ret->ctx, tokens, task.tokens);
            }
            // if we are about to lose a large portion of the existing context - save it in the prompt cache
            if (f_keep < cache_ram_similarity) {
                update_cache = true;
            }
            if (ret->lora != task.lora) {
                update_cache = true;
            }
        }

        update_cache = update_cache && prompt_cache;
        // cache prompts only for completion tasks
        update_cache = update_cache && task.type == SERVER_TASK_TYPE_COMPLETION;

        // don't update the cache if the slot's context is above cache_ram_n_min
        update_cache = update_cache && cache_token_size >= cache_ram_n_min;

        LLAMA_LOG_INFO("======== Prompt cache: cache size: %d, n_keep: %d, n_discarded_prompt: %d, cache_ram_n_min: %d, f_keep: %.2f, cache_ram_similarity: %.2f\n",
            (int)tokens.size(), ret->n_kept_prompt, ret->n_discarded_prompt, cache_ram_n_min, f_keep, cache_ram_similarity);
        if (update_cache) {
            const int64_t t_start = ggml_time_us();
            LLAMA_LOG_INFO("updating prompt cache\n");
            // copy cache tokens
            copy_data_to_cached_prompt(tokens, *ret);

            ret->prompt_save(*prompt_cache);
            LLAMA_LOG_INFO("prompt cache save took %.2f ms\n", (ggml_time_us() - t_start) / 1000.0);
        }
        slot_set_lora(*ret, task.lora);
        // has prompts saved earlier to load
        if (prompt_cache && !prompt_cache->states.empty()) {
            const int64_t t_start = ggml_time_us();
            copy_data_to_cached_prompt(tokens, *ret);

            ret->prompt_load(*prompt_cache, task.tokens, cache_ram_similarity, params_base.ctx_checkpoint_eviction == COMMON_CHECKPOINT_EVICTION_LCP);
            prompt_cache->update();

            // a loaded state replaces the KV cells that the DFlash window belongs to
            if (tokens.empty() || tokens.get_common_prefix_exact(ret->server_cached_prompt.tokens) < tokens.size()) {
                common_speculative_clear_sequence_hidden(ret->spec, ret->id);
            }
            ret->cache_tokens = ret->server_cached_prompt.tokens.clone(); // recover cache tokens
            ret->n_discarded_prompt = ret->server_cached_prompt.n_discarded_prompt;
            ret->n_kept_prompt = ret->server_cached_prompt.n_kept_prompt;

            LLAMA_LOG_INFO("prompt cache load took %.2f ms\n", (ggml_time_us() - t_start) / 1000.0);
        }
    }
    return ret;
}

int32_t server_context::populate_vocab_pieces() {
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    if (vocab_pieces.size() == n_vocab) {
        return n_vocab;
    }
    vocab_pieces.clear();
    vocab_pieces.reserve(n_vocab);
    for (int32_t id = 0; id < n_vocab; ++id) {
        auto piece = common_token_to_piece(ctx, id, true);
        max_piece_len = std::max(piece.length(), max_piece_len);
        vocab_pieces.push_back(std::move(piece));
    }
    return n_vocab;
}

bool server_context::launch_slot_with_task(server_slot& slot, server_task& task) {
    slot_params defaults;
    defaults.speculative = params_base.speculative;

    // Sampling parameter defaults are loaded from the global server context (but individual requests can still override them)
    common_params_sampling default_sparams = params_base.sparams;
    // start each request from the defaults so per-request state that is only
    // conditionally overwritten below (logit_bias, elb_params,
    // dry_sequence_breakers, preserved_tokens, ...) cannot leak in from a
    // previous request served on this slot
    slot.sparams = default_sparams;
    auto& data = task.data;
    const llama_vocab* vocab = llama_model_get_vocab(model);

    // request field, then chat_template_kwargs, then server default
    auto effort_from_json = [](const json & obj) -> std::string {
        if (!obj.is_object()) {
            return {};
        }
        const auto it = obj.find("reasoning_effort");
        return it != obj.end() && it->is_string() ? it->get<std::string>() : std::string();
    };
    std::string reasoning_effort = json_value(data, "reasoning_effort", std::string());
    if (reasoning_effort.empty()) {
        const auto it = data.find("chat_template_kwargs");
        if (it != data.end()) {
            reasoning_effort = effort_from_json(*it);
        }
    }
    if (reasoning_effort.empty()) {
        const auto it = params_base.default_template_kwargs.find("reasoning_effort");
        if (it != params_base.default_template_kwargs.end()) {
            try {
                reasoning_effort = json::parse(it->second).get<std::string>();
            } catch (const std::exception &) {
                // not a string; the template parser will report it if it matters
            }
        }
    }
    if (reasoning_effort.empty()) {
        reasoning_effort = params_base.reasoning_effort;
    }
    if (!llama_set_reasoning_effort(ctx, slot.id, reasoning_effort.empty() ? nullptr : reasoning_effort.c_str())) {
        send_error(task, "Error: invalid reasoning_effort: '" + reasoning_effort + "'", ERROR_TYPE_INVALID_REQUEST);
        return false;
    }
    if (data.count("__oaicompat") != 0) {
        slot.oaicompat = true;
        slot.oaicompat_model = task.params.oaicompat_model;
    }
    else {
        slot.oaicompat = false;
        slot.oaicompat_model = "";
    }
    slot.params.oaicompat = task.params.oaicompat;
    slot.params.oaicompat_cmpl_id =task.params.oaicompat_cmpl_id;

    slot.oai_resp_thinking_block_started = false;
    slot.oai_resp_text_block_started = false;
    slot.oai_resp_id = "resp_" + random_string();
    slot.oai_resp_reasoning_id = "rs_" + random_string();
    slot.oai_resp_message_id = "msg_" + random_string();
    slot.oai_resp_fc_id.clear();
    slot.params.timings_per_token = json_value(data, "timings_per_token", false);
    slot.params.return_tokens = json_value(data, "return_tokens", false);
    slot.params.n_last_content = json_value(data, "n_last_content", 0);
    slot.params.stream = json_value(data, "stream", false);
    auto stream_opt = json_value(data, "stream_options", json::object());
    slot.params.include_usage = json_value(stream_opt, "include_usage", false);
    slot.params.cache_prompt = json_value(data, "cache_prompt", true);
    slot.params.n_predict = json_value(data, "n_predict", json_value(data, "max_tokens", json_value(data, "max_completion_tokens", defaults.n_predict)));
    slot.saturate_predict = json_value(data, "saturate_predict", false);
    slot.sparams.top_k = json_value(data, "top_k", default_sparams.top_k);
    slot.sparams.top_p = json_value(data, "top_p", default_sparams.top_p);
    slot.sparams.min_p = json_value(data, "min_p", default_sparams.min_p);
    slot.sparams.tfs_z = json_value(data, "tfs_z", default_sparams.tfs_z);
    slot.sparams.typical_p = json_value(data, "typical_p", default_sparams.typical_p);
    slot.sparams.temp = json_value(data, "temperature", default_sparams.temp);
    slot.sparams.dynatemp_range = json_value(data, "dynatemp_range", default_sparams.dynatemp_range);
    slot.sparams.dynatemp_exponent = json_value(data, "dynatemp_exponent", default_sparams.dynatemp_exponent);
    slot.sparams.xtc_probability = json_value(data, "xtc_probability", default_sparams.xtc_probability);
    slot.sparams.xtc_threshold = json_value(data, "xtc_threshold", default_sparams.xtc_threshold);
    slot.sparams.top_n_sigma = json_value(data, "top_n_sigma", default_sparams.top_n_sigma);
    slot.sparams.penalty_last_n = json_value(data, "repeat_last_n", default_sparams.penalty_last_n);
    slot.sparams.penalty_repeat = json_value(data, "repeat_penalty", default_sparams.penalty_repeat);
    slot.sparams.penalty_freq = json_value(data, "frequency_penalty", default_sparams.penalty_freq);
    slot.sparams.penalty_present = json_value(data, "presence_penalty", default_sparams.penalty_present);
    slot.sparams.dry_multiplier = json_value(data, "dry_multiplier", default_sparams.dry_multiplier);
    slot.sparams.dry_base = json_value(data, "dry_base", default_sparams.dry_base);
    slot.sparams.dry_allowed_length = json_value(data, "dry_allowed_length", default_sparams.dry_allowed_length);
    slot.sparams.dry_penalty_last_n = json_value(data, "dry_penalty_last_n", default_sparams.dry_penalty_last_n);
    slot.sparams.mirostat = json_value(data, "mirostat", default_sparams.mirostat);
    slot.sparams.mirostat_tau = json_value(data, "mirostat_tau", default_sparams.mirostat_tau);
    slot.sparams.mirostat_eta = json_value(data, "mirostat_eta", default_sparams.mirostat_eta);
    slot.sparams.adaptive_target = json_value(data, "adaptive_target", default_sparams.adaptive_target);
    slot.sparams.adaptive_decay = json_value(data, "adaptive_decay", default_sparams.adaptive_decay);
    slot.sparams.adaptive_updt_w_cur = json_value(data, "adaptive_updt_w_cur", default_sparams.adaptive_updt_w_cur);
    slot.sparams.penalize_nl = json_value(data, "penalize_nl", default_sparams.penalize_nl);
    slot.params.n_keep = json_value(data, "n_keep", slot.params.n_keep);
    slot.params.n_discard = json_value(data, "n_discard", defaults.n_discard);
    slot.sparams.seed = json_value(data, "seed", default_sparams.seed);
    slot.sparams.n_probs = json_value(data, "n_probs", default_sparams.n_probs);
    slot.sparams.min_keep = json_value(data, "min_keep", default_sparams.min_keep);

    slot.params.post_sampling_probs = json_value(data, "post_sampling_probs", defaults.post_sampling_probs);

    // speculative decoding parameters
    try {
        slot.params.speculative = defaults.speculative;
        const bool has_flat_n_max = json_value_ptr(data, "speculative.n_max") != nullptr;
        const bool has_flat_n_min = json_value_ptr(data, "speculative.n_min") != nullptr;
        const json * flat_p_min = json_value_ptr(data, "speculative.p_min");
        const bool has_flat_p_min = flat_p_min != nullptr;
        const bool flat_p_min_auto = has_flat_p_min && *flat_p_min == "auto";

        slot.params.speculative.n_max = json_value(data, "speculative.n_max", params_base.speculative.n_max);
        slot.params.speculative.n_min = json_value(data, "speculative.n_min", params_base.speculative.n_min);
        slot.params.speculative.p_min = flat_p_min_auto ? params_base.speculative.p_min : json_value(data, "speculative.p_min", params_base.speculative.p_min);
        slot.params.speculative.max_loss = json_value(data, "speculative.max_loss", params_base.speculative.max_loss);

        server_reject_dead_speculative_request_overrides(data);

        const json stages = json_value(data, "speculative.stages", json());
        if (stages.is_null() && !slot.params.speculative.stages.empty()) {
            for (auto & stage : slot.params.speculative.stages) {
                if (has_flat_n_max) {
                    stage.n_max = -1;
                }
                if (has_flat_n_min) {
                    stage.n_min = -1;
                }
                if (has_flat_p_min && (!flat_p_min_auto || stage.type == COMMON_SPECULATIVE_TYPE_DFLASH)) {
                    stage.p_min = flat_p_min_auto ? 0.0f : -1.0f;
                    stage.p_min_auto = flat_p_min_auto;
                }
            }
        }

        if (!stages.is_null()) {
            if (!stages.is_array()) {
                throw std::runtime_error("Error: speculative.stages must be an array");
            }

            const auto default_stages = defaults.speculative.get_resolved_stages();
            if (stages.size() != default_stages.size()) {
                throw std::runtime_error("Error: speculative.stages must provide the same number of stages configured at server startup");
            }

            slot.params.speculative.stages = default_stages;
            for (size_t i = 0; i < stages.size(); ++i) {
                const auto stage_override = server_parse_speculative_stage_json(stages[i]);
                if (stage_override.type != default_stages[i].type) {
                    throw std::runtime_error("Error: speculative.stages must preserve the stage types configured at server startup");
                }

                if (stage_override.has_n_max_override()) {
                    slot.params.speculative.stages[i].n_max = stage_override.n_max;
                }
                if (stage_override.has_n_min_override()) {
                    slot.params.speculative.stages[i].n_min = stage_override.n_min;
                }
                if (stage_override.has_p_min_override()) {
                    slot.params.speculative.stages[i].p_min = stage_override.p_min;
                    slot.params.speculative.stages[i].p_min_auto = stage_override.p_min_auto;
                }
                if (stage_override.has_mtp_heads_override()) {
                    slot.params.speculative.stages[i].mtp_heads = stage_override.mtp_heads;
                }
            }

            const auto resolved = slot.params.speculative.get_resolved_stages();
            slot.params.speculative.type = resolved.empty() ? COMMON_SPECULATIVE_TYPE_NONE : resolved.front().type;
        }

        {
            const auto resolved = slot.params.speculative.get_resolved_stages();
            const bool any_auto = std::any_of(resolved.begin(), resolved.end(), [](const common_speculative_stage_params & stage) { return stage.has_p_min_auto(); });
            if ((flat_p_min_auto || any_auto) && !(any_auto && common_speculative_has_dflash2(slot.spec))) {
                throw std::runtime_error("Error: speculative p_min \"auto\" needs a DFlash2 stage; with speculative.stages, set it in the stage");
            }
        }

        slot.params.speculative.n_min = std::min(slot.params.speculative.n_max, slot.params.speculative.n_min);
        slot.params.speculative.n_min = std::max(slot.params.speculative.n_min, 0);
        slot.params.speculative.n_max = std::max(slot.params.speculative.n_max, 0);

        if (slot.can_speculate() &&
            llama_model_has_recurrent(model) &&
            slot.params.speculative.get_max_stage_n_max() > params_base.speculative.get_max_stage_n_max()) {
            send_error(task,
                "Error: speculative n_max=" + std::to_string(slot.params.speculative.get_max_stage_n_max()) +
                " exceeds the recurrent speculative startup limit of " + std::to_string(params_base.speculative.get_max_stage_n_max()) +
                "; restart the server with a higher n_max inside the configured --spec-type stages to reserve checkpoint capacity",
                    ERROR_TYPE_INVALID_REQUEST);
            return false;
        }

        if (!server_speculative_same_stage_types(slot.params.speculative, defaults.speculative)) {
            throw std::runtime_error("Error: per-request speculative stages must match the server startup stage types; only stage parameter overrides are supported");
        }

        if (slot.params.speculative.has_stage_type(COMMON_SPECULATIVE_TYPE_MTP) && !params_base.has_mtp) {
            throw std::runtime_error("Error: MTP speculative stage requested, but the server was not started with MTP support");
        }

        if (slot.params.speculative.has_stage_type(COMMON_SPECULATIVE_TYPE_DRAFT) && !params_base.speculative.has_dft()) {
            throw std::runtime_error("Error: draft speculative stage requested, but no draft model is loaded");
        }

        std::string spec_error;
        if (!common_speculative_validate_chain(slot.params.speculative, &spec_error)) {
            throw std::runtime_error("Error: invalid speculative request configuration: " + spec_error);
        }
        common_speculative_prepare_request(slot.spec, slot.params.speculative);
    } catch (const std::exception & e) {
        send_error(task, e.what(), ERROR_TYPE_INVALID_REQUEST);
        return false;
    }


    if (slot.sparams.penalty_last_n < -1) {
        throw std::runtime_error("Error: repeat_last_n must be >= -1");
    }

    if (slot.sparams.dry_penalty_last_n < -1) {
        throw std::runtime_error("Error: dry_penalty_last_n must be >= -1");
    }

    if (slot.sparams.penalty_last_n == -1) {
        // note: should be the slot's context and not the full context, but it's ok
        slot.sparams.penalty_last_n = llama_n_ctx(ctx);
    }

    if (slot.sparams.dry_penalty_last_n == -1) {
        slot.sparams.dry_penalty_last_n = llama_n_ctx(ctx);

    }
    if (slot.sparams.dry_base < 1.0f)
    {
        slot.sparams.dry_base = default_sparams.dry_base;
    }

    // sequence breakers for DRY
    {
        // Currently, this is not compatible with TextGen WebUI, Koboldcpp and SillyTavern format
        // Ref: https://github.com/oobabooga/text-generation-webui/blob/d1af7a41ade7bd3c3a463bfa640725edb818ebaf/extensions/openai/typing.py#L39

        if (data.contains("dry_sequence_breakers")) {
            slot.sparams.dry_sequence_breakers = json_value(data, "dry_sequence_breakers", std::vector<std::string>());
            if (slot.sparams.dry_sequence_breakers.empty()) {
                send_error(task, "Error: dry_sequence_breakers must be a non-empty array of strings", ERROR_TYPE_INVALID_REQUEST);
                return false;
            }
        }
    }

    // process "json_schema" and "grammar"
    if (data.contains("json_schema") && !data.contains("grammar")) {
        try {
            auto schema = json_value(data, "json_schema", json::object());
            LLAMA_LOG_DEBUG("JSON schema: %s\n", schema.dump(2).c_str());
            std::string grammar_str = json_schema_to_grammar(schema);
            SRV_DBG("Converted grammar: %s\n", grammar_str.c_str());
            slot.sparams.grammar = { COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT, std::move(grammar_str) };
        }
        catch (const std::exception& e) {
            throw std::runtime_error(std::string("\"json_schema\": ") + e.what());
        }
    }
    else {
        slot.sparams.grammar = default_sparams.grammar;
        std::string grammar_str = json_value(data, "grammar", std::string());
        if (!grammar_str.empty()) {
            // grammar_type key is set by the server when converting chat template grammars
            std::string grammar_type = json_value(data, "grammar_type", std::string());
            if (grammar_type == "tool_calls") {
                slot.sparams.grammar = { COMMON_GRAMMAR_TYPE_TOOL_CALLS, std::move(grammar_str) };
            } else {
                // explicit grammar from the user (API field "grammar")
                slot.sparams.grammar = { COMMON_GRAMMAR_TYPE_USER, std::move(grammar_str) };
            }
            LLAMA_LOG_DEBUG("Grammar (%s): %s\n", grammar_type.c_str(), common_grammar_value(slot.sparams.grammar).c_str());
        }
        slot.sparams.grammar_lazy = json_value(data, "grammar_lazy", default_sparams.grammar_lazy);
        LLAMA_LOG_DEBUG("Grammar lazy: %s\n", slot.sparams.grammar_lazy ? "true" : "false");
    }

    if (slot.params.cache_prompt && slot.ga_n != 1) {
        LOG_WARNING("cache_prompt is not supported with group-attention", {});
        slot.params.cache_prompt = false;
    }

    if (slot.n_predict > 0 && slot.params.n_predict > slot.n_predict) {
        // Might be better to reject the request with a 400 ?
        LOG_WARNING("Max tokens to predict exceeds server configuration", {
            {"params.n_predict", slot.params.n_predict},
            {"slot.n_predict",   slot.n_predict},
            });
        slot.params.n_predict = slot.n_predict;
    }

    // infill
    slot.params.input_prefix = json_value(data, "input_prefix", defaults.input_prefix);
    slot.params.input_suffix = json_value(data, "input_suffix", defaults.input_suffix);

    // get prompt
    if (!task.infill) {
        slot.prompt_tokens = std::move(task.tokens);

        const auto & prompt = data.find("prompt");
        if (prompt != data.end()) {
            if (prompt->is_string() ||
                (prompt->is_array() && !prompt->empty() && prompt->at(0).is_number_integer())) {
                slot.prompt = *prompt;
            } else if (prompt->is_array() && prompt->size() == 1 && prompt->at(0).is_string()) {
                slot.prompt = *prompt;
            } else if (prompt->is_array() && prompt->size() == 1 && prompt->at(0).is_array()) {
                slot.prompt = prompt->at(0);
            }
        }
    }

    // penalize user-provided tokens
    {
        slot.sparams.penalty_prompt_tokens.clear();
        slot.sparams.use_penalty_prompt_tokens = false;

        const auto& penalty_prompt = data.find("penalty_prompt");

        if (penalty_prompt != data.end()) {
            if (penalty_prompt->is_string()) {
                const auto penalty_prompt_string = penalty_prompt->get<std::string>();
                slot.sparams.penalty_prompt_tokens = common_tokenize(model, penalty_prompt_string, false);

                if (slot.params.n_predict > 0) {
                    slot.sparams.penalty_prompt_tokens.reserve(slot.sparams.penalty_prompt_tokens.size() + slot.params.n_predict);
                }
                slot.sparams.use_penalty_prompt_tokens = true;

                LOG_VERBOSE("penalty_prompt_tokens", {
                    {"id_slot", slot.id},
                    {"tokens",  slot.sparams.penalty_prompt_tokens},
                    });
            }
            else if (penalty_prompt->is_array()) {
                const auto n_tokens = penalty_prompt->size();
                slot.sparams.penalty_prompt_tokens.clear();
                slot.sparams.penalty_prompt_tokens.reserve(n_tokens + std::max(0, slot.params.n_predict));

                const int n_vocab = llama_n_vocab(model);
                for (const auto& penalty_token : *penalty_prompt) {
                    if (penalty_token.is_number_integer()) {
                        const auto tok = penalty_token.get<llama_token>();
                        if (tok >= 0 && tok < n_vocab) {
                            slot.sparams.penalty_prompt_tokens.push_back(tok);
                        }
                    }
                }
                slot.sparams.use_penalty_prompt_tokens = true;

                LOG_VERBOSE("penalty_prompt_tokens", {
                    {"id_slot", slot.id},
                    {"tokens",  slot.sparams.penalty_prompt_tokens},
                    });
            }
        }
    }
    {
        auto it = data.find("chat_format");
        if (it != data.end()) {
            // type and range checked by server_validate_completion_params()
            slot.params.chat_parser_params.format = static_cast<common_chat_format>(it->get<int>());
            LLAMA_LOG_DEBUG("Chat format: %s\n", common_chat_format_name(slot.params.chat_parser_params.format));
        }
        else {
            slot.params.chat_parser_params.format = defaults.chat_parser_params.format;
        }
        common_reasoning_format reasoning_format = params_base.reasoning_format;
        if (data.contains("reasoning_format")) {
            reasoning_format = common_reasoning_format_from_name(data.at("reasoning_format").get<std::string>());
        }
        slot.params.chat_parser_params.reasoning_format = reasoning_format;
        slot.params.chat_parser_params.reasoning_in_content = slot.params.stream && (reasoning_format == COMMON_REASONING_FORMAT_DEEPSEEK_LEGACY);
        slot.params.chat_parser_params.generation_prompt = json_value(data, "generation_prompt", std::string());
        slot.sparams.generation_prompt = slot.params.chat_parser_params.generation_prompt;
        LLAMA_LOG_DEBUG("Generation prompt: '%s'\n", slot.params.chat_parser_params.generation_prompt.c_str());
        slot.params.chat_parser_params.parse_tool_calls = json_value(data, "parse_tool_calls", false);
        if (data.contains("chat_parser")) {
            slot.params.chat_parser_params.parser.load(data.at("chat_parser").get<std::string>());
        } else {
            // Reset to default; otherwise a reused slot would apply the previous chat's PEG parser to non-chat outputs (e.g., /v1/completions).
            slot.params.chat_parser_params.parser = defaults.chat_parser_params.parser;
        }
    }
    {

        const auto preserved_tokens = data.find("preserved_tokens");
        if (preserved_tokens != data.end()) {
            slot.sparams.preserved_tokens.clear();
            for (const auto& t : *preserved_tokens) {
                auto ids = common_tokenize(model, t.get<std::string>(), /* add_special= */ false, /* parse_special= */ true);
                if (ids.size() == 1) {
                    LOG("Preserved token: %d\n", ids[0]);
                    slot.sparams.preserved_tokens.insert(ids[0]);
                }
                else {
                    // This may happen when using a tool call style meant for a model with special tokens to preserve on a model without said tokens.
                    LOG("Not preserved because more than 1 token: %s\n", t.get<std::string>().c_str());
                }
            }
        }
        const auto grammar_triggers = data.find("grammar_triggers");
        if (grammar_triggers != data.end()) {
            slot.sparams.grammar_triggers.clear();
            for (const auto& t : *grammar_triggers) {
                server_grammar_trigger ct(t);
                if (ct.value.type == COMMON_GRAMMAR_TRIGGER_TYPE_WORD) {
                    const auto& word = ct.value.value;
                    auto ids = common_tokenize(model, word, /* add_special= */ false, /* parse_special= */ true);
                    if (ids.size() == 1) {
                        auto token = ids[0];
                        if (std::find(slot.sparams.preserved_tokens.begin(), slot.sparams.preserved_tokens.end(), (llama_token)token) == slot.sparams.preserved_tokens.end()) {
                            throw std::runtime_error("Grammar trigger word should be marked as preserved token: " + word);
                        }
                        LOG("Grammar trigger token: %d (`%s`)\n", token, word.c_str());
                        common_grammar_trigger trigger;
                        trigger.type = COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN;
                        trigger.value = word;
                        trigger.token = token;
                        slot.sparams.grammar_triggers.push_back(std::move(trigger));
                    }
                    else {
                        LOG("Grammar trigger word: `%s`\n", word.c_str());
                        slot.sparams.grammar_triggers.push_back({ COMMON_GRAMMAR_TRIGGER_TYPE_WORD, word });
                    }
                }
                else {
                    //slot.sparams.grammar_triggers.push_back(ct);
                    if (ct.value.type == COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN) {
                        LLAMA_LOG_DEBUG("Grammar trigger pattern: `%s`\n", ct.value.value.c_str());
                    }
                    else if (ct.value.type == COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL) {
                        LLAMA_LOG_DEBUG("Grammar trigger pattern full: `%s`\n", ct.value.value.c_str());
                    }
                    else {
                        throw std::runtime_error("Unknown grammar trigger type");
                    }
                    slot.sparams.grammar_triggers.emplace_back(std::move(ct.value));
                }
            }
        }

        if (slot.sparams.grammar_lazy && slot.sparams.grammar_triggers.empty()) {
            throw std::runtime_error("Error: no triggers set for lazy grammar!");
        }
    }

    // Parse reasoning budget sampler parameters
    {
        const int32_t budget = json_value(data, "reasoning_budget_tokens", (int32_t)-1);
        const auto start_tag = json_value(data, "reasoning_budget_start_tag", std::string());
        const auto end_tag = json_value(data, "reasoning_budget_end_tag", std::string());
        const auto message = json_value(data, "reasoning_budget_message", std::string());
        slot.sparams.reasoning_budget_tokens = budget;

        if (!start_tag.empty()) {
            slot.sparams.reasoning_budget_start = common_tokenize(vocab, start_tag, false, true);
        }
        if (!end_tag.empty()) {
            slot.sparams.reasoning_budget_end = common_tokenize(vocab, end_tag, false, true);
            slot.sparams.reasoning_budget_forced = common_tokenize(vocab, message + end_tag, false, true);

            SRV_DBG("reasoning budget: tokens=%d, generation_prompt='%s', start=%zu toks, end=%zu toks, forced=%zu toks\n",
                budget, slot.sparams.generation_prompt.c_str(),
                slot.sparams.reasoning_budget_start.size(),
                slot.sparams.reasoning_budget_end.size(),
                slot.sparams.reasoning_budget_forced.size());
        }
    }

    {  // apply logit bias
        const auto& logit_bias = data.find("logit_bias");
        if (logit_bias != data.end() && (logit_bias->is_object() || logit_bias->is_array())) {
            slot.sparams.logit_bias.clear(); // only clear if user sets it
        }
        if (logit_bias != data.end() && logit_bias->is_array()) {
            const int n_vocab = llama_n_vocab(model);
            for (const auto& el : *logit_bias) {
                // TODO: we may want to throw errors here, in case "el" is incorrect
                if (el.is_array() && el.size() == 2) {
                    float bias;
                    if (el[1].is_number()) {
                        bias = el[1].get<float>();
                    }
                    else if (el[1].is_boolean() && !el[1].get<bool>()) {
                        bias = -INFINITY;
                    }
                    else {
                        continue;
                    }

                    if (el[0].is_number_integer()) {
                        llama_token tok = el[0].get<llama_token>();
                        if (tok >= 0 && tok < n_vocab) {
                            slot.sparams.logit_bias[tok] = bias;
                        }
                    }
                    else if (el[0].is_string()) {
                        auto toks = common_tokenize(model, el[0].get<std::string>(), false);
                        for (auto tok : toks) {
                            slot.sparams.logit_bias[tok] = bias;
                        }
                    }
                }
            }
        }
        else if (logit_bias != data.end() && logit_bias->is_object()) {
            const int n_vocab = llama_vocab_n_tokens(vocab);
            for (const auto& el : logit_bias->items()) {
                float bias;
                const auto& key = el.key();
                const auto& value = el.value();
                if (value.is_number()) {
                    bias = value.get<float>();
                }
                else if (value.is_boolean() && !value.get<bool>()) {
                    bias = -INFINITY;
                }
                else {
                    continue;
                }

                char* end;
                llama_token tok = strtol(key.c_str(), &end, 10);
                if (*end == 0) {
                    if (tok >= 0 && tok < n_vocab) {
                        slot.sparams.logit_bias[tok] = bias;
                    }
                }
                else {
                    auto toks = common_tokenize(model, key, false);
                    for (auto tok : toks) {
                        slot.sparams.logit_bias[tok] = bias;
                    }
                }
            }
        }
        if (json_value(data, "ignore_eos", false) && has_eos_token) {
            slot.sparams.logit_bias[llama_token_eos(model)] = -INFINITY;
        }

    }

    {
        // ban string
        int32_t banbuffer_size = json_value(data, "banbuffer_size", 0);
        slot.n_buffer = 0; // Ensure buffer calculation starts fresh for this slot
        slot.rewind_count_max = json_value(data, "rewind_count_max", -1);

        const auto& banned_strings = data.find("banned_strings");
        if (banned_strings != data.end() && banned_strings->is_array()) {
            slot.ban_phrases.clear();
            for (const auto& val : data["banned_strings"]) {
                if (val.is_string()) {
                    std::string s = val.get<std::string>();
                    if (!s.empty()) {
                        s = string_lower(s);
                        // Use string length instead of token count
                        if (s.length() > slot.n_buffer) {
                            slot.n_buffer = s.length();
                        }
                        slot.ban_phrases.push_back(s);
                    }
                }
            }
            std::sort(slot.ban_phrases.begin(), slot.ban_phrases.end(), [](const std::string& a, const std::string& b) {
                return a.length() > b.length();
                });
        } else if (params_base.ban_phrases.size() > 0) {
            if (params_base.n_buffer == 0) {
                slot.ban_phrases.clear();
                std::sort(params_base.ban_phrases.begin(), params_base.ban_phrases.end(), [](const std::string & a, const std::string & b) {
                    return a.length() > b.length();
                    });
                for (auto & val : params_base.ban_phrases) {
                    if (!val.empty()) {
                        val = string_lower(val);
                        // Use string length instead of token count
                        if (val.length() > slot.n_buffer) {
                            slot.n_buffer = val.length();
                        }
                        slot.ban_phrases.push_back(val);
                    }
                }
                params_base.n_buffer = slot.n_buffer;
            } else {
                slot.ban_phrases = params_base.ban_phrases;
                slot.n_buffer = params_base.n_buffer;
            }
        }

        // ban regex
        slot.ban_regex.clear();
        const auto& banned_regex = data.find("banned_regex");
        if (banned_regex != data.end() && banned_regex->is_array()) {
            for (const auto& val : data["banned_regex"]) {
                if (val.is_string()) {
                    std::string s = val.get<std::string>();
                    if (!s.empty()) {
                        try {
                            std::regex re(s);
                            slot.ban_regex.push_back(s);
                            if (s.length() > slot.n_buffer) {
                                slot.n_buffer = s.length();
                            }
                        } catch (const std::regex_error& e) {
                            send_error(task, "Invalid regex in banned_regex: " + s, ERROR_TYPE_INVALID_REQUEST);
                            return false;
                        }
                    }
                }
            }
        }

        // ban regex case insensitive
        slot.ban_regex_ci.clear();
        const auto& banned_regex_ci = data.find("banned_regex_case_insensitive");
        if (banned_regex_ci != data.end() && banned_regex_ci->is_array()) {
            for (const auto& val : data["banned_regex_case_insensitive"]) {
                if (val.is_string()) {
                    std::string s = val.get<std::string>();
                    if (!s.empty()) {
                        try {
                            std::regex re(s, std::regex_constants::icase);
                            slot.ban_regex_ci.push_back(s);
                            if (s.length() > slot.n_buffer) {
                                slot.n_buffer = s.length();
                            }
                        } catch (const std::regex_error& e) {
                            send_error(task, "Invalid regex in banned_regex_case_insensitive: " + s, ERROR_TYPE_INVALID_REQUEST);
                            return false;
                        }
                    }
                }
            }
        }
        const bool has_effective_bans = !slot.ban_regex_ci.empty() || !slot.ban_regex.empty() || !slot.ban_phrases.empty();
        if (has_effective_bans && params_base.can_ban_phrases &&
                llama_model_has_recurrent(model) && params_base.n_parallel > 1) {
            send_error(task, "recurrent ban rewind requires --parallel 1", ERROR_TYPE_INVALID_REQUEST);
            return false;
        }
        if (has_effective_bans) {
            if (banbuffer_size > 0) {
                slot.n_buffer = banbuffer_size;
            } else {
                slot.n_buffer = slot.n_buffer + 1; // buffer is longest string/regex + 1
            }
        }
        slot.logit_bias = slot.sparams.logit_bias; // keep a copy to restore
        slot.ban_phrases_bias = json_value(data, "banned_bias", params_base.ban_phrases_bias);
        slot.banned_n = json_value(data, "banned_n", params_base.banned_n);
    }

    do  // populate allowlist biases
    {
        // TODO: JSON parsing for rules and keywords
        slot.allow_rules = params_base.allow_rules;
        if (slot.allow_rules.size() == 0) {
            slot.allow_biasess.clear();
            break;
        }
        slot.allow_kws = params_base.allow_kws;

        slot.allow_pieces = params_base.allow_pieces;
        const auto& allowlist_piece_array = data.find("allowlist_piece_array");
        if (allowlist_piece_array != data.end() && allowlist_piece_array->is_array()) {
            slot.allow_pieces.clear();
            for (const auto& piece: *allowlist_piece_array) {
                if (piece.is_string()) {
                    slot.allow_pieces.push_back(piece.get<std::string>());
                }
            }
        }

        slot.allow_kw_delay = json_value(data, "allowlist_keyword_delay", params_base.allow_kw_delay);
        // end of allowlist criteria update

        const int32_t n_vocab = populate_vocab_pieces();

        std::unordered_set<llama_token> allow_settoken;
        for (const auto& piece: slot.allow_pieces) {
            for (const auto token: common_tokenize(model, piece, false, true)) {
                allow_settoken.insert(token);
            }
        }

        auto n_rules = slot.allow_rules.size();
        if (n_rules > slot.allow_kws.size() + 1) {
            // one more rules than keyword, last rules do not expire
            n_rules = slot.allow_kws.size() + 1;
            slot.allow_rules.resize(n_rules);
        } else if (n_rules < slot.allow_kws.size()) {
            // every rules expire
            slot.allow_kws.resize(n_rules);
        }
        slot.allow_biasess.resize(n_rules);

        for (size_t i = 0; i < n_rules; ++i) {
            const auto& rules = slot.allow_rules[i];
            if ((i < slot.allow_rules_prev.size()) && (rules == slot.allow_rules_prev[i])) {
                continue;
            }
            LLAMA_LOG_DEBUG("%s: allowlist %zu is new\n", __func__, i);

            auto& biases = slot.allow_biasess[i];
            biases.resize(n_vocab);

            std::vector<uint32_t> cpts;
            std::vector<std::string> scripts;
            for (size_t id = 0; id < n_vocab; ++id) {
                const size_t n_cpt = llama_fill_from_utf8(&vocab_pieces[id], &cpts, &scripts);
                float bias = -INFINITY;

                // each codepoint must be found in
                for (size_t j = 0; j < n_cpt; ++j) {
                    bool in_rule = false;

                    // at least one rule
                    for (const auto& rule: rules) {
                        const bool in_range = (std::get<0>(rule) <= cpts[j]) && (cpts[j] <= std::get<1>(rule));
                        in_rule = in_range && ((std::get<2>(rule) == "*") || std::get<2>(rule) == scripts[j]);
                        if (in_rule) {
                            // earlier rule has higher priority
                            bias = std::max(bias, std::get<3>(rule));
                            break;
                        }
                    }
                    if (!in_rule) {
                        if ((scripts[j] == "common") || (scripts[j] == "inherited")) {
                            // for common or inherited codepoints (e.g. whitespace), defer to other codepoints in the token
                            continue;
                        }

                        // to shadow realm
                        bias = -INFINITY;
                        break;
                    }
                }
                biases[id] = bias;
            }

            float max_bias = -INFINITY;
            for (const auto& rule: rules) {
                max_bias = std::max(max_bias, std::get<3>(rule));
            }
            for (const auto token: allow_settoken) {
                biases[token] = max_bias;
            }
        }
    } while (false);
    slot.allow_rules_prev = slot.allow_rules;

    bool do_checkpoint = params_base.ctx_checkpoints_n > 0;
    // make checkpoints only for completion tasks
    do_checkpoint = do_checkpoint && task.type == SERVER_TASK_TYPE_COMPLETION;
    // make a checkpoint of the parts of the memory that cannot be rolled back.
    // checkpoints are created only if:
    // - the model architecture is marked as recurrent or hybrid, or has private per-position state (DSV4)
    params_base.do_checkpoint = do_checkpoint &&
        (llama_model_has_recurrent(llama_get_model(slot.ctx)) ||
         llama_kv_cache_is_compacted(slot.ctx));

    if (llama_model_has_recurrent(llama_get_model(slot.ctx))) {
        if (params_base.ctx_shift) {
            params_base.ctx_shift = false;
            LOG_WARNING("%s\n", "ctx_shift is not supported by recurrent model, it will be disabled");
        }
    }
    if (llama_model_is_split_mode_graph(llama_get_model(slot.ctx))) {
        if (params_base.ctx_shift) {
            params_base.ctx_shift = false;
            LOG_WARNING("%s\n", "ctx_shift is not implemented for split mode graph, it will be disabled");
        }
    }
    if (!llama_supports_ctx_shift(slot.ctx)) {
        if (params_base.ctx_shift) {
            params_base.ctx_shift = false;
            LOG_WARNING("%s\n", "ctx_shift is not supported by this context's KV cache, it will be disabled");
        }
    }
    {
        slot.params.antiprompt.clear();
        const auto& stop = data.find("stop");
        if (stop != data.end() && stop->is_array()) {
            for (const auto& word : *stop) {
                if (!word.empty()) {
                    slot.params.antiprompt.push_back(word);
                }
            }
        }
    }

    {
        const auto samplers = data.find("samplers");
        if (samplers != data.end()) {
            if (samplers->is_array()) {
                slot.sparams.samplers_sequence = llama_sampling_types_from_names(*samplers, false);
            }
            else if (samplers->is_string()) {
                slot.sparams.samplers_sequence = llama_sampling_types_from_chars(samplers->get<std::string>());
            }
            else {
                slot.sparams.samplers_sequence = default_sparams.samplers_sequence;
            }
        }
    }

    // the request's expiring logit bias goes into slot.sparams before the sampler copies them:
    // the states built below index the sampler's own elb_params
    {
        const auto& expiring_logit_bias = data.find("expiring_logit_bias");
        if (expiring_logit_bias != data.end() && expiring_logit_bias->is_array()) {
            // has new params from api
            std::string content;
            for (const auto& line: data["expiring_logit_bias"]) {
                if (line.is_string()) {
                    content += line.get<std::string>() + "\n";
                }
            }
            try {
                argparse_expiring_logit_bias(content, slot.sparams);
            } catch (const std::invalid_argument& e) {
                std::cerr << e.what() << '\n';
            } catch (const std::out_of_range& e) {
                std::cerr << e.what() << '\n';
            }
        }
    }

    {
        try
        {
            if (slot.ctx_sampling != nullptr) {
                common_sampler_free(slot.ctx_sampling);
                slot.ctx_sampling = nullptr;
            }
            slot.ctx_sampling = common_sampler_init(model, slot.sparams);
        }
        catch (std::exception & e) {
            std::string err_msg = std::string("Failed to initialize samplers: ") + e.what();
            send_error(task, err_msg, ERROR_TYPE_INVALID_REQUEST);
            return false;
        }
        if (slot.ctx_sampling == nullptr) {
            // for now, the only error that may happen here is invalid grammar
            send_error(task, "Failed to parse grammar", ERROR_TYPE_INVALID_REQUEST);
            return false;
        }
    }

    do  // populate expiring logit bias
    {
        const auto& elb_params = slot.sparams.elb_params;
        if (elb_params.empty()) {
            slot.ctx_sampling->elb_states.clear();
            break;
        }

        if (!slot.prev_elb_states.empty() && (elb_params == default_sparams.elb_params)) {
            // no params from the request: reset and reuse the previous states
            slot.ctx_sampling->elb_states = slot.prev_elb_states;
            for (auto& elb_state: slot.ctx_sampling->elb_states) {
                elb_state.countup = 0;
            }
            break;
        }

        const auto n_elb_param = elb_params.size();

        slot.ctx_sampling->elb_states.clear();
        slot.ctx_sampling->elb_states.reserve(n_elb_param);

        // 1 state <-> 1 exitword <-> 1+ entries
        for (int32_t i = 0; i < elb_params.size(); ++i) {
            const auto& [entries, exitword, op] = elb_params[i];

            if (op == ">>") {
                for (auto& elb_state: slot.ctx_sampling->elb_states) {
                    if (elb_state.jumpword.empty()) {
                        elb_state.jumpword = exitword;
                        elb_state.jump_idx = i + 1;
                        elb_state.search_word_len = std::max(elb_state.exitword.length(), elb_state.jumpword.length());
                    }
                }
            }

            slot.ctx_sampling->elb_states.push_back({ { }, { }, exitword, 0, 0, 0, "", 0, SSIZE(exitword), 0 });

            auto& first_tokens = slot.ctx_sampling->elb_states.back().first_tokens;
            auto& other_tokens = slot.ctx_sampling->elb_states.back().other_tokens;
            auto& delay = slot.ctx_sampling->elb_states.back().delay;
            auto& max_cond_len = slot.ctx_sampling->elb_states.back().max_cond_len;

            // 1 entry <-> 1 phrase <-> 1+ biases
            for (auto& entry: entries) {
                auto biases = entry.biases;
                if (biases.empty()) {
                    // expiring sampler bias
                    continue;
                }

                // expiring logit bias
                for (const auto& phrase: entry.phrases) {
                    auto duration = entry.duration;

                    const auto ids = common_tokenize(model, phrase, false, true);
                    if (!entry.is_range) {
                        // extrapolate
                        biases.resize(ids.size(), biases.back());
                    } else if (ids.size() == 1) {
                        biases[0] = biases.back();
                        biases.resize(1);
                    } else {
                        // interpolate
                        float bb = biases.back();
                        const float inc = (bb - biases.front()) / (ids.size() - 1);
                        biases.resize(ids.size());
                        for (int32_t j = ids.size() - 1; j >= 0; --j) {
                            biases[j] = bb;
                            bb -= inc;
                        }
                    }

                    if (biases[0] != 0.0f) {
                        // cond is piece for first_tokens (no match to bias)
                        first_tokens.push_back({ ids[0], biases[0], size_t(duration), common_token_to_piece(ctx, ids[0], true) });
                    }

                    int32_t m = 1;
                    if (duration < 0) {
                        // -1 is smallest infinite duration
                        duration ^= 0x7FFFFFFF;
                        m = -1;
                    }

                    std::string cond;
                    for (int32_t j = 1; j < ids.size(); ++j) {
                        // cond collects preceding string for other_tokens (match to bias)
                        cond += common_token_to_piece(ctx, ids[j - 1], true);
                        if (biases[j] == 0.0f) {
                            continue;
                        } else if (biases[j] > 0.0f) {
                            delay = std::max(size_t(duration + m * j), delay);
                        }
                        other_tokens.push_back({ ids[j], biases[j], size_t(duration + m * j), cond });
                    }
                    max_cond_len = std::max(SSIZE(cond), max_cond_len);
                }
            }
        }

        // sort by duration in descending order
        for (auto& elb_state: slot.ctx_sampling->elb_states) {
            std::sort(elb_state.first_tokens.begin(), elb_state.first_tokens.end(), [](const auto& a, const auto& b) {
                return a.duration > b.duration;
            });
            std::sort(elb_state.other_tokens.begin(), elb_state.other_tokens.end(), [](const auto& a, const auto& b) {
                return a.duration > b.duration;
            });
        }
    } while (false);
    slot.prev_elb_states = slot.ctx_sampling->elb_states;

    slot_set_lora(slot, task.lora);

    slot.command = SLOT_COMMAND_LOAD_PROMPT;
    // slot.prompt_tokens.clear();

    LOG_INFO("slot is processing task", {
        {"id_slot", slot.id},
        {"id_task", slot.id_task},
        });
    slot.task = std::make_unique<const server_task>(std::move(task));
    return true;
}

std::vector<float> server_context::default_lora() const {
    std::vector<float> scales;
    for (const auto & la : lora_adapters) {
        scales.push_back(la.scale);
    }
    return scales;
}

// --lora-alias NAME=ID[:SCALE][,ID[:SCALE]...]
bool server_context::parse_lora_aliases() {
    lora_aliases.clear();
    for (const auto & alias : params_base.lora_aliases) {
        const std::string & name = alias.first;
        const std::string & spec = alias.second;
        std::vector<float> scales(lora_adapters.size(), 0.0f);
        size_t pos = 0;
        while (pos < spec.size()) {
            size_t end = spec.find(',', pos);
            if (end == std::string::npos) {
                end = spec.size();
            }
            const std::string item = spec.substr(pos, end - pos);
            pos = end + 1;
            if (item.empty()) {
                continue;
            }
            const size_t colon = item.find(':');
            int id = -1;
            float scale = 1.0f;
            try {
                size_t n = 0;
                id = std::stoi(item.substr(0, colon), &n);
                if (n != (colon == std::string::npos ? item.size() : colon)) {
                    id = -1;
                }
                if (colon != std::string::npos) {
                    const std::string str = item.substr(colon + 1);
                    scale = std::stof(str, &n);
                    if (n != str.size() || !lora_scale_valid(scale)) {
                        id = -1;
                    }
                }
            } catch (const std::exception &) {
                id = -1;
            }
            if (id < 0 || id >= (int) scales.size()) {
                LOG_ERROR("invalid --lora-alias: bad adapter id or scale", { {"alias", name}, {"spec", spec}, {"n_adapters", scales.size()} });
                return false;
            }
            scales[id] = scale;
        }
        lora_aliases[name] = scales;
        LOG_INFO("LoRA alias", { {"model", name}, {"scales", scales} });
    }
    return true;
}

bool server_context::parse_lora_scales(const json& data, std::vector<float>& scales, std::string& error) const {
    if (!data.is_array()) {
        error = "\"lora\" must be an array of {\"id\": int, \"scale\": float}";
        return false;
    }
    scales.assign(lora_adapters.size(), 0.0f);
    for (const auto & entry : data) {
        if (!entry.is_object() || !entry.contains("id") || !entry.at("id").is_number_integer() ||
            !entry.contains("scale") || !entry.at("scale").is_number()) {
            error = "invalid \"lora\" entry, expected {\"id\": int, \"scale\": float}";
            return false;
        }
        const int64_t id = entry.at("id").get<int64_t>();
        if (id < 0 || id >= (int64_t) scales.size()) {
            error = "invalid adapter id " + std::to_string(id) + " in \"lora\" (" + std::to_string(scales.size()) + " adapters loaded)";
            return false;
        }
        const double scale = entry.at("scale").get<double>();
        if (!lora_scale_valid(scale)) {
            error = "invalid \"scale\" in \"lora\", must be between -1000 and 1000";
            return false;
        }
        scales[id] = (float) scale;
    }
    return true;
}

bool server_context::parse_lora_request(const json& data, std::vector<float>& scales, std::string& error) const {
    scales = default_lora();
    const auto it = data.find("lora");
    if (it != data.end() && !it->is_null()) {
        if (!parse_lora_scales(*it, scales, error)) {
            return false;
        }
    } else {
        const auto it_model = data.find("model");
        if (it_model != data.end() && it_model->is_string()) {
            const auto alias = lora_aliases.find(it_model->get<std::string>());
            if (alias != lora_aliases.end()) {
                scales = alias->second;
            }
        }
    }
    const std::string sys_prompt = data.contains("system_prompt")
        ? json_value(data, "system_prompt", std::string())
        : system_prompt;
    if (!sys_prompt.empty() && scales != default_lora()) {
        error = "system_prompt is computed with the default LoRA adapters and cannot be used with other \"lora\" scales";
        return false;
    }
    return true;
}

void server_context::apply_lora(const std::vector<float>& scales) {
    if (scales == lora_applied) {
        return;
    }
    llama_lora_adapter_clear(ctx);
    for (size_t i = 0; i < lora_adapters.size() && i < scales.size(); ++i) {
        if (scales[i] != 0.0f) {
            llama_lora_adapter_set(ctx, lora_adapters[i].adapter, scales[i]);
        }
    }
    lora_applied = scales;
}

void server_context::select_batch_lora() {
    auto is_pending = [](const server_slot & slot) {
        return slot.state == SLOT_STATE_PROCESSING ||
              (slot.state == SLOT_STATE_IDLE && slot.command == SLOT_COMMAND_LOAD_PROMPT);
    };
    // switch to the scales of the slot that has waited longest: after max_wait iterations of
    // generation, or after every iteration while a prompt is being processed
    const server_slot * oldest = nullptr;
    bool any_applied = false;
    bool applied_prompt = false;
    for (const auto & slot : slots) {
        if (!is_pending(slot)) {
            continue;
        }
        if (slot.lora == lora_applied) {
            any_applied = true;
            if (slot.state == SLOT_STATE_IDLE && slot.command == SLOT_COMMAND_LOAD_PROMPT) {
                applied_prompt = true;
            }
        } else if (oldest == nullptr || slot.lora_n_wait > oldest->lora_n_wait) {
            oldest = &slot;
        }
    }
    constexpr int32_t max_wait = 16;
    if (oldest != nullptr && (!any_applied || applied_prompt || lora_n_held >= max_wait)) {
        lora_batch = oldest->lora;
        lora_n_held = 1;
    } else {
        lora_batch = lora_applied;
        lora_n_held = std::min(lora_n_held + 1, max_wait);
    }
    for (auto & slot : slots) {
        if (!is_pending(slot) || slot.lora == lora_batch) {
            slot.lora_n_wait = 0;
        } else {
            slot.lora_n_wait++;
        }
    }
    apply_lora(lora_batch);
}

void server_context::slot_set_lora(server_slot& slot, const std::vector<float>& lora) {
    // the KV cache of the slot is only valid for the LoRA scales it was computed with
    if (slot.lora != lora) {
        if (!slot.cache_tokens.empty()) {
            SLT_INF(slot, "LoRA scales changed, dropping %d cached tokens\n", (int) slot.cache_tokens.size());
            slot_clear_cache(slot);
        }
        slot.lora = lora;
    }
}

void server_context::slot_clear_cache(server_slot& slot) {
    // keep the system prompt part of the sequence
    const llama_pos p0 = (llama_pos) system_tokens.size();
    if (!common_speculative_trim_sequence(slot.spec, ctx, slot.id, p0)) {
        common_speculative_clear_sequence_kv(slot.spec, ctx, slot.id);
        if (p0 != 0) {
            llama_kv_cache_seq_cp(ctx, 0, slot.id, -1, -1);
        }
    }
    if (slot.spec != nullptr) {
        common_speculative_clear_sequence(slot.spec, slot.id, false);
    }
    slot.cache_tokens.clear();
    slot.n_past = 0;
    slot.n_past_prompt = 0;
    slot.n_discarded_prompt = 0;
    slot.n_kept_prompt = 0;
    slot.n_prompt_tokens_cache = 0;
    clear_checkpoints_and_spill(slot.server_cached_prompt.checkpoints);
    slot.server_cached_prompt.tokens.clear();
    slot.server_cached_prompt.data.clear();
    slot.checkpoint_pos = -1;
    slot.do_checkpoint = false;
    slot.do_rewind_chekpoint = false;
}

void server_context::kv_cache_clear() {
    LOG_VERBOSE("clearing KV cache", {});

    // clear the entire KV cache
    llama_kv_cache_clear(ctx);
    for (auto & slot : slots) {
        if (slot.spec == nullptr) {
            continue;
        }

        common_speculative_clear_sequence(slot.spec, slot.id, true);
    }
    clean_kv_cache = false;
}

void server_context::clear_caches_after_reload() {
    // Everything below was computed with the previous weights; drop it so it
    // cannot be reused after a hot-swap tensor reload.
    kv_cache_clear();

    for (server_slot & slot : slots) {
        slot.cache_tokens.clear();
        slot.n_past = 0;
        slot.n_past_prompt = 0;
        slot.n_discarded_prompt = 0;
        slot.n_kept_prompt = 0;
        slot.n_prompt_tokens_cache = 0;
        clear_checkpoints_and_spill(slot.server_cached_prompt.checkpoints);
        slot.server_cached_prompt.tokens.clear();
        slot.server_cached_prompt.data.clear();
        slot.checkpoint_pos = -1;
        slot.do_checkpoint = false;
        slot.do_rewind_chekpoint = false;
        if (slot.ctx_sampling != nullptr) {
            common_sampler_reset(slot.ctx_sampling);
        }
    }

    if (prompt_cache) {
        for (auto & state : prompt_cache->states) {
            clear_checkpoints_and_spill(state.checkpoints);
        }
        prompt_cache->states.clear();
    }

    // The system prompt KV was cleared with the rest of the KV cache; re-evaluate
    // it on the next update_slots() if one is configured.
    if (!system_prompt.empty()) {
        system_need_update = true;
    }
}

static inline int server_decode(llama_context * ctx, const llama_batch & batch) {
#if 0
    static int64_t tot_time = 0;
    static int64_t ncalls   = 0;
    auto tim1 = ggml_time_us();
    int ret = llama_decode(ctx, batch);
    llama_synchronize(ctx);
    auto tim2 = ggml_time_us();
    tot_time += tim2 - tim1;
    ++ncalls;
    LOG_INF("%s: %ld calls, %g ms, %g us/call\n", __func__, ncalls, 1e-3*tot_time, 1.*tot_time/ncalls);
    return ret;
#else
    return llama_decode(ctx, batch);
#endif
}

bool server_context::system_prompt_update() {
    LOG_VERBOSE("system prompt update", {
        {"system_prompt", system_prompt},
        });

    kv_cache_clear();
    system_tokens.clear();

    if (!system_prompt.empty()) {
        system_tokens = ::common_tokenize(ctx, system_prompt, true);

        // the shared system prompt KV is computed with the default LoRA scales
        apply_lora(default_lora());

        const int32_t n_batch = llama_n_batch(ctx);
        const int32_t n_tokens_prompt = system_tokens.size();

        for (int32_t i = 0; i < n_tokens_prompt; i += n_batch) {
            const int32_t n_tokens = std::min(n_batch, n_tokens_prompt - i);

            common_batch_clear(batch);

            for (int32_t j = 0; j < n_tokens; ++j) {
                common_batch_add(batch, system_tokens[i + j], i + j, { 0 }, false);
            }

            if (server_decode(ctx, batch) != 0) {
                LOG_ERROR("llama_decode() failed", {});
                return false;
            }
        }

        // assign the system KV cache to the sequences of the other slots (slot i uses sequence i)
        for (int32_t i = 1; i < params_base.n_parallel; ++i) {
            llama_kv_cache_seq_cp(ctx, 0, i, -1, -1);
        }
        for (auto & slot : slots) {
            slot.lora = lora_applied;
        }
    }

    system_need_update = false;
    return true;
}

bool server_context::system_prompt_supported(const std::string& sys_prompt) const {
    return sys_prompt.empty() || model == nullptr || !llama_model_has_recurrent(model);
}

bool server_context::system_prompt_set(const std::string& sys_prompt, const server_slot * keep) {
    if (!system_prompt_supported(sys_prompt)) {
        LOG_ERROR("server system prompts are unsupported for recurrent and hybrid models because their state cannot be rewound to the end of the system prompt", {});
        return false;
    }

    system_prompt = sys_prompt;

    LOG_VERBOSE("system prompt process", {
        {"system_prompt",  system_prompt},
        });

    // release all slots, except the one that has just been launched with the
    // request that sets this system prompt (it has not processed anything yet)
    for (server_slot& slot : slots) {
        if (&slot != keep) {
            slot.release();
        }
        slot.cache_tokens.clear();
        slot.n_past = 0;
        slot.n_past_prompt = 0;
        slot.n_discarded_prompt = 0;
        slot.n_kept_prompt = 0;
        slot.n_prompt_tokens_cache = 0;
        clear_checkpoints_and_spill(slot.server_cached_prompt.checkpoints);
        slot.checkpoint_pos = -1;
        slot.do_checkpoint = false;
        slot.do_checkpoint_lcp = false;
        slot.do_rewind_chekpoint = false;
        if (slot.ctx_sampling != nullptr && &slot != keep) {
            common_sampler_reset(slot.ctx_sampling);
        }
    }
    if (prompt_cache) {
        prompt_cache->states.clear();
    }

    system_need_update = true;
    return true;
}

// keep in sync with process_token(completion_token_output& result, server_slot& slot)
bool server_context::has_next_token(const completion_token_output& result,  server_slot& slot) {
    bool next = true;
    //std::string generate_text = slot.generated_text + result.text_to_send;
    //bool incomplete = validate_utf8(generate_text) < generate_text.size();
    //if (incomplete) {
    //    next = true;
    //}
    if (slot.n_decoded > 0 && !slot.has_budget(params_base)) {
        next = false;
    }
    if (llama_token_is_eog(model, result.tok)) {
        next = false;
    }
    auto n_ctx_train = llama_n_ctx_train(model);
    if (slot.params.n_predict < 1 && slot.n_predict < 1 && slot.ga_n == 1
        && slot.n_prompt_tokens + slot.n_decoded >= n_ctx_train) {
        next = false;
    }
    return next;
}


bool server_context::process_token(completion_token_output& result, server_slot& slot, bool last) {
    // remember which tokens were sampled - used for repetition penalties during sampling
    const bool is_eog = llama_token_is_eog(model, result.tok);
    // EOG is a control token, not content; keep it out even with --special.
    const std::string token_str = is_eog ? "" : result.text_to_send;
    slot.sampled = result.tok;
    if (slot.params.return_tokens) {
        slot.generated_tokens.push_back(result.tok);
    }

    // search stop word and delete it
    slot.last_gentxt_len = slot.generated_text.size();
    const std::string piece = slot.generated_text.substr(validate_utf8(slot.generated_text)) + token_str;
    slot.generated_text += token_str;
    slot.has_next_token = true;

    if (slot.ctx_sampling->params.use_penalty_prompt_tokens && result.tok != -1) {
        // we can change penalty_prompt_tokens because it is always created from scratch each request
        slot.ctx_sampling->params.penalty_prompt_tokens.push_back(result.tok);
    }

    // check if there is incomplete UTF-8 character at the end
    const size_t n_valid = validate_utf8(slot.generated_text);
    bool incomplete = n_valid < slot.generated_text.size();

    if (!incomplete) {
        size_t pos = std::min(slot.n_sent_text, slot.generated_text.size());

        const std::string str_test = slot.generated_text.substr(pos);
        bool send_text = true;

        size_t stop_pos = slot.find_stopping_strings(str_test, token_str.size(), true);
        if (stop_pos != std::string::npos) {
            slot.generated_text.erase(
                slot.generated_text.begin() + pos + stop_pos,
                slot.generated_text.end());
            pos = std::min(slot.n_sent_text, slot.generated_text.size());
        }
        else if (slot.has_next_token && !is_eog) {
            stop_pos = slot.find_stopping_strings(str_test, token_str.size(), false);
            send_text = stop_pos == std::string::npos;
        }

        // check if there is any token to predict
        if (send_text) {
            // no send the stop word in the response
            result.text_to_send = slot.generated_text.substr(pos, std::string::npos);
            slot.n_sent_text += result.text_to_send.size();
            // add the token to slot queue and cache
        }
        else {
            result.text_to_send = "";
        }

        completion_token_output sampled = result;
        sampled.text_to_send = piece;
        slot.add_token_string(sampled);
    }

    if (incomplete) {
        slot.has_next_token = true;
    }

    // check the limits
    if (slot.n_decoded > 0 && slot.has_next_token && !slot.has_budget(params_base)) {
        slot.stopped_limit = true;
        slot.has_next_token = false;

        LOG_VERBOSE("stopped by limit", {
            {"id_slot",   slot.id},
            {"id_task",   slot.id_task},
            {"n_decoded", slot.n_decoded},
            {"n_predict", slot.params.n_predict},
            });
    }

    if (is_eog) {
        slot.stopped_eos = true;
        slot.has_next_token = false;
        result.text_to_send.clear();

        LOG_VERBOSE("eos token found", {});
    }

    auto n_ctx_train = llama_n_ctx_train(model);
    if (slot.params.n_predict < 1 && slot.n_predict < 1 && slot.ga_n == 1
        && slot.n_prompt_tokens + slot.n_decoded >= n_ctx_train) {
        LOG_WARNING("n_predict is not set and self-context extend is disabled."
            " Limiting generated tokens to n_ctx_train to avoid EOS-less generation infinite loop", {
        { "id_slot",              slot.id },
        { "params.n_predict",     slot.params.n_predict },
        { "slot.n_prompt_tokens", slot.n_prompt_tokens },
        { "slot.n_decoded",       slot.n_decoded },
        { "slot.n_predict",       slot.n_predict },
        { "n_slots",              params_base.n_parallel },
        { "slot.n_ctx",           slot.n_ctx },
        { "n_ctx",                n_ctx },
        { "n_ctx_train",          n_ctx_train },
        { "ga_n",                 slot.ga_n },
            });
        slot.truncated = true;
        slot.stopped_limit = true;
        slot.has_next_token = false; // stop prediction
    }
    log_text(params_base, "token:"+result.text_to_send);
    size_t n_end = incomplete ? n_valid : slot.generated_text.size();
    if (incomplete && last && !slot.has_next_token) {
        // the complete text before the incomplete character has not been checked for a stop string
        const std::string str_test = slot.generated_text.substr(slot.n_sent_text, n_end - slot.n_sent_text);
        const size_t stop_pos = slot.find_stopping_strings(str_test, str_test.size(), true);
        if (stop_pos != std::string::npos) {
            n_end = slot.n_sent_text + stop_pos;
            slot.generated_text.erase(n_end);
        }
    }
    const bool release = last && !slot.has_next_token && slot.n_sent_text < n_end;
    if (slot.params.stream && (!incomplete || release)) {
        if (incomplete) {
            result.text_to_send.clear();
        }
        if (release) {
            // the generation ended without completing the stop string: send the text held back for it
            result.text_to_send += slot.generated_text.substr(slot.n_sent_text, n_end - slot.n_sent_text);
            slot.n_sent_text = n_end;
        }
        send_partial_response(slot, result);
    }

    LOG_VERBOSE("next token", {
        {"id_slot",        slot.id},
        {"id_task",        slot.id_task},
        {"token",          result.tok},
        {"token_text",     tokens_to_output_formatted_string(ctx, result.tok)},
        {"has_next_token", slot.has_next_token},
        {"n_remain",       slot.n_remaining},
        {"n_decoded",      slot.n_decoded},
        {"stopped_eos",    slot.stopped_eos},
        {"stopped_word",   slot.stopped_word},
        {"stopped_limit",  slot.stopped_limit},
        {"stopping_word",  slot.stopping_word},
        });

    return slot.has_next_token; // continue
}

void server_context::populate_token_probs(const server_slot& slot, completion_token_output& result, bool post_sampling, bool special, int idx) {
    size_t n_probs = slot.sparams.n_probs;
    size_t n_vocab = llama_n_vocab(llama_get_model(ctx));

    if (post_sampling) {
        const auto* cur_p = common_sampler_get_candidates(slot.ctx_sampling, slot.ctx_sampling->n_valid > 0);
        const size_t max_probs = cur_p->size;

        // set probability for sampled token
        for (size_t i = 0; i < max_probs; i++) {
            if (cur_p->data[i].id == result.tok) {
                result.prob = cur_p->data[i].p;
                break;
            }
        }

        // set probability for top n_probs tokens
        result.probs.reserve(max_probs);
        for (size_t i = 0; i < std::min(max_probs, n_probs); i++) {
            result.probs.push_back({
                cur_p->data[i].id,
                common_token_to_piece(ctx, cur_p->data[i].id, special),
                cur_p->data[i].p
                });
        }
    }
    else {
        auto&& [sampled_token_p, cur] = get_token_probabilities(ctx, idx, result.tok, n_probs);

        // set probability for sampled token
        result.prob = sampled_token_p;

        // set probability for top n_probs tokens
        result.probs.reserve(n_probs);
        for (size_t i = 0; i < std::min(n_vocab, n_probs); i++) {
            result.probs.push_back({
                cur[i].id,
                common_token_to_piece(ctx, cur[i].id, special),
                cur[i].p
                });
        }
    }
}

json server_context::get_memory_data() const {
    std::vector<llama_memory_buft> mmproj;
    if (mctx) {
        mmproj.resize(mtmd_get_memory_usage(mctx, nullptr, 0));
        mtmd_get_memory_usage(mctx, mmproj.data(), (int32_t) mmproj.size());
    }

    // the target context, then the draft contexts of every slot
    std::vector<const llama_context *> ctxs = { ctx };
    for (const server_slot & slot : slots) {
        for (const llama_context * ctx_dft : common_speculative_get_draft_contexts(slot.spec)) {
            ctxs.push_back(ctx_dft);
        }
    }

    std::vector<llama_memory_row> rows(llama_memory_breakdown(ctxs.data(), (int32_t) ctxs.size(), mmproj.data(), (int32_t) mmproj.size(), nullptr, 0));
    llama_memory_breakdown(ctxs.data(), (int32_t) ctxs.size(), mmproj.data(), (int32_t) mmproj.size(), rows.data(), (int32_t) rows.size());

    json memory_data = json::array();
    for (size_t i = 0; i < rows.size(); ++i) {
        json entry = {
            { "name",    rows[i].name    },
            { "model",   rows[i].model   },
            { "context", rows[i].context },
            { "compute", rows[i].compute },
        };
        if (mctx) {
            entry["mmproj"] = rows[i].mmproj;
        }
        if (rows[i].is_device) {
            entry["total"] = rows[i].total;
            entry["free"]  = rows[i].free;
        }
        memory_data.push_back(entry);
    }
    return memory_data;
}

json server_context::get_formatted_generation(const server_slot& slot) const {
    const auto eos_bias = slot.sparams.logit_bias.find(llama_token_eos(model));
    const bool ignore_eos = eos_bias != slot.sparams.logit_bias.end() && eos_bias->second < 0.0f && std::isinf(eos_bias->second);

    std::vector<std::string> samplers_sequence;
    samplers_sequence.reserve(slot.sparams.samplers_sequence.size());
    for (const auto& sampler_type : slot.sparams.samplers_sequence) {
        samplers_sequence.emplace_back(llama_sampling_type_to_str(sampler_type));
    }

    json lora = json::array();
    for (size_t i = 0; i < slot.lora.size(); ++i) {
        lora.push_back({ {"id", i}, {"scale", slot.lora[i]} });
    }

    auto grammar_triggers = json::array();
    for (const auto& trigger : slot.sparams.grammar_triggers) {
        grammar_triggers.push_back(trigger.to_json<json>());
    }

    return json{
        {"n_ctx",                     slot.n_ctx},
        {"n_predict",                 slot.n_predict},     // Server configured n_predict
        {"model",                     params_base.model_alias},
        {"seed",                      slot.sparams.seed},
        {"temperature",               slot.sparams.temp},
        {"dynatemp_range",            slot.sparams.dynatemp_range},
        {"dynatemp_exponent",         slot.sparams.dynatemp_exponent},
        {"top_k",                     slot.sparams.top_k},
        {"top_p",                     slot.sparams.top_p},
        {"min_p",                     slot.sparams.min_p},
        {"tfs_z",                     slot.sparams.tfs_z},
        {"typical_p",                 slot.sparams.typical_p},
        {"repeat_last_n",             slot.sparams.penalty_last_n},
        {"repeat_penalty",            slot.sparams.penalty_repeat},
        {"presence_penalty",          slot.sparams.penalty_present},
        {"frequency_penalty",         slot.sparams.penalty_freq},
        {"penalty_prompt_tokens",     slot.sparams.penalty_prompt_tokens},
        {"use_penalty_prompt_tokens", slot.sparams.use_penalty_prompt_tokens},
        {"dry_multiplier",            slot.sparams.dry_multiplier},
        {"dry_base",                  slot.sparams.dry_base},
        {"dry_allowed_length",        slot.sparams.dry_allowed_length},
        {"dry_penalty_last_n",        slot.sparams.dry_penalty_last_n},
        {"dry_sequence_breakers",     slot.sparams.dry_sequence_breakers},
        {"mirostat",                  slot.sparams.mirostat},
        {"mirostat_tau",              slot.sparams.mirostat_tau},
        {"mirostat_eta",              slot.sparams.mirostat_eta},
        {"adaptive_target",           slot.sparams.adaptive_target},
        {"adaptive_decay",            slot.sparams.adaptive_decay},
        {"adaptive_updt_w_cur",       slot.sparams.adaptive_updt_w_cur},
        {"penalize_nl",               slot.sparams.penalize_nl},
        {"stop",                      slot.params.antiprompt},
        {"max_tokens",                slot.params.n_predict}, // User configured n_predict
        {"n_keep",                    slot.params.n_keep},
        {"n_discard",                 slot.params.n_discard},
        {"ignore_eos",                ignore_eos},
        {"stream",                    slot.params.stream},
        {"logit_bias",                slot.sparams.logit_bias},
        {"n_probs",                   slot.sparams.n_probs},
        {"min_keep",                  slot.sparams.min_keep},
        {"grammar",                   slot.sparams.grammar.grammar},
        {"grammar_triggers",          grammar_triggers},
        {"preserved_tokens",          slot.sparams.preserved_tokens},
        {"chat_format",               common_chat_format_name(slot.params.chat_parser_params.format)},
        {"reasoning_format",          common_reasoning_format_name(slot.params.chat_parser_params.reasoning_format)},
        {"reasoning_in_content",      slot.params.chat_parser_params.reasoning_in_content},
        {"samplers",                  samplers_sequence},
        {"lora",                      lora}
    };
}

void server_context::send_error(const server_task& task, const std::string& error, const enum error_type type) {
    send_error(task.id, task.id_multi, error, type);
}

void server_context::send_error(const server_slot& slot, const std::string& error, const enum error_type type) {
    send_error(slot.id_task, slot.id_multi, error, type, slot.n_prompt_tokens, slot.n_ctx);
}

void server_context::send_error(const int id_task, const int id_multi, const std::string& error, const enum error_type type, const int32_t n_prompt_tokens, const int32_t n_ctx) {
    LOG_ERROR("task error", {
        {"id_multi", id_multi},
        {"id_task", id_task},
        {"error", error},
        });

    auto res = std::make_unique<server_task_result_error>();
    res->id = id_task;
    res->id_multi = id_multi;
    res->error = true;
    res->err_type = type;
    res->err_msg = error;
    res->n_prompt_tokens = n_prompt_tokens;
    res->n_ctx = n_ctx;
    queue_results.send(std::move(res));
}

// if multimodal is enabled, send an error and return false
bool server_context::check_no_mtmd(const int id_task) {
    if (mctx) {
        int id_multi = 0;
        send_error(id_task, id_multi, "This feature is not supported by multimodal", ERROR_TYPE_NOT_SUPPORTED);
        return false;
    }
    return true;
}

void server_context::send_partial_response(server_slot& slot, completion_token_output tkn) {
    if (slot.task == nullptr) {
        return;
    }
    auto res = std::make_unique<server_task_result_cmpl_partial>();
    res->final_result = false;
    res->id = slot.id_task;
    res->id_multi = slot.id_multi;
    res->index = slot.task->index;
    res->error = false;
    res->stream = slot.params.stream;
    res->content = tkn.text_to_send;
    res->post_sampling_probs = slot.params.post_sampling_probs;
    res->oaicompat = slot.params.oaicompat;
    res->oaicompat_model = slot.task->params.oaicompat_model;
    res->oaicompat_cmpl_id = slot.params.oaicompat_cmpl_id;
    res->oai_resp_id = slot.oai_resp_id;
    res->oai_resp_reasoning_id = slot.oai_resp_reasoning_id;
    res->oai_resp_message_id = slot.oai_resp_message_id;
    res->oai_resp_fc_id = slot.oai_resp_fc_id;
    res->n_decoded = slot.n_decoded;
    res->n_prompt_tokens = slot.n_prompt_tokens;
    res->data = json{
        {"content",    tkn.text_to_send},
        {"stop",       false},
        {"id_slot",    slot.id},
        {"multimodal", false}
    };
    if (server_response_needs_chat_parse(slot.params.oaicompat)) {
        slot.update_chat_msg(true, res->oaicompat_msg_diffs);

        res->anthropic_has_reasoning = !slot.chat_msg.reasoning_content.empty();

        res->anthropic_thinking_block_started = slot.anthropic_thinking_block_started;
        res->anthropic_text_block_started = slot.anthropic_text_block_started;

        res->oai_resp_thinking_block_started = slot.oai_resp_thinking_block_started;
        res->oai_resp_text_block_started = slot.oai_resp_text_block_started;

        for (const auto& diff : res->oaicompat_msg_diffs) {
            if (!diff.reasoning_content_delta.empty() && !slot.anthropic_thinking_block_started) {
                slot.anthropic_thinking_block_started = true;
            }
            if (!diff.content_delta.empty() && !slot.anthropic_text_block_started) {
                slot.anthropic_text_block_started = true;
            }
            if (!diff.reasoning_content_delta.empty() && !slot.oai_resp_thinking_block_started) {
                slot.oai_resp_thinking_block_started = true;
            }
            if (!diff.content_delta.empty() && !slot.oai_resp_text_block_started) {
                slot.oai_resp_text_block_started = true;
            }
            if (!diff.tool_call_delta.name.empty()) {
                slot.oai_resp_fc_id = diff.tool_call_delta.id;
            }
        }
    }

    // populate res->probs_output
    if (slot.sparams.n_probs > 0) {
        if (!server_response_needs_chat_parse(slot.params.oaicompat) || !res->oaicompat_msg_diffs.empty() || slot.n_decoded == 1) {
            res->probs_output.assign(slot.generated_token_probs.begin() + slot.n_sent_token_probs, slot.generated_token_probs.end());
            slot.n_sent_token_probs = slot.generated_token_probs.size();
        }
        res->data["completion_probabilities"] = probs_vector_to_json(ctx, res->probs_output);
    }

    if (slot.oaicompat) {
        res->data["oaicompat_token_ctr"] = slot.n_decoded;
        res->data["model"] = slot.oaicompat_model;
    }

    // populate timings if this is final response or timings_per_token is enabled
    if (slot.params.timings_per_token) {
        res->timings = slot.get_timings();
    }
    queue_results.send(std::move(res));
}

void server_context::send_final_response(server_slot& slot) {
    auto res = std::make_unique<server_task_result_cmpl_final>();
    res->final_result = true;
    res->id = slot.id_task;
    res->id_multi = slot.id_multi;
    res->index = slot.task->index;
    res->error = false;
    res->stop = slot.stopped_word  ? STOP_TYPE_WORD
              : slot.stopped_eos   ? STOP_TYPE_EOS
              : slot.stopped_limit ? STOP_TYPE_LIMIT
                                   : STOP_TYPE_EOS;
    res->stream = slot.params.stream;
    res->include_usage = slot.params.include_usage;
    res->content = slot.generated_text;
    res->timings = slot.get_timings();
    res->post_sampling_probs = slot.params.post_sampling_probs;
    res->oaicompat = slot.params.oaicompat;
    res->oaicompat_cmpl_id = slot.params.oaicompat_cmpl_id;
    if (server_response_needs_chat_parse(slot.params.oaicompat)) {
        res->oaicompat_chat_format = slot.params.chat_parser_params.format;
        res->oaicompat_msg = slot.update_chat_msg(false, res->oaicompat_msg_diffs);
    }
    res->oai_resp_id = slot.oai_resp_id;
    res->oai_resp_reasoning_id = slot.oai_resp_reasoning_id;
    res->oai_resp_message_id = slot.oai_resp_message_id;
    res->n_decoded = slot.n_decoded;
    res->n_prompt_tokens_cache = slot.n_prompt_tokens_cache;
    res->anthropic_thinking_block_started = slot.anthropic_thinking_block_started;
    res->anthropic_text_block_started = slot.anthropic_text_block_started;
    res->n_prompt_tokens = slot.n_prompt_tokens;
    res->oaicompat_model = slot.task->params.oaicompat_model;
    res->data = json{
        {"content",             !slot.params.stream ? slot.generated_text : ""},
        {"generated_text",      slot.generated_text},  // Always include full text for finish_reason logic
        {"id_slot",             slot.id},
        {"stop",                true},
        {"model",               params_base.model_alias},
        {"tokens_predicted",    slot.n_decoded},
        {"tokens_evaluated",    slot.n_prompt_tokens},
        {"generation_settings", get_formatted_generation(slot)},
        {"prompt",              slot.prompt},
        {"truncated",           slot.truncated},
        {"stopped_eos",         slot.stopped_eos},
        {"stopped_word",        slot.stopped_word},
        {"stopped_limit",       slot.stopped_limit},
        {"stopping_word",       slot.stopping_word},
        {"tokens_cached",       slot.n_past},
        {"timings",             slot.get_formatted_timings()},
        //{"oaicompat_chat_format",  slot.params.oaicompat_chat_format},
    };

    // populate res->probs_output
    if (slot.sparams.n_probs > 0) {
        res->probs_output = std::vector<completion_token_output>(
            slot.generated_token_probs.begin(),
            slot.generated_token_probs.end());
        res->data["completion_probabilities"] = probs_vector_to_json(ctx, res->probs_output);
    }

    if (slot.params.return_tokens) {
        res->data["tokens"] = slot.generated_tokens;
    }

    if (slot.oaicompat) {
        res->data["oaicompat_token_ctr"] = slot.n_decoded;
        res->data["model"] = slot.oaicompat_model;
    }

    queue_results.send(std::move(res));
}

void server_context::send_embedding(const server_slot& slot, const llama_batch& batch) {
    auto res = std::make_unique<server_task_result_embd>();
    res->id = slot.task->id;
    res->index = slot.task->index;
    res->server_task_result::index = slot.task->index;
    res->n_tokens = slot.prompt_tokens.size();
    res->oaicompat = slot.task->params.oaicompat;

    const int n_embd = llama_model_n_embd(model);

    std::vector<float> embd_res(n_embd, 0.0f);

    for (int i = 0; i < batch.n_tokens; ++i) {
        if (!batch.logits[i] || batch.seq_id[i][0] != slot.id) {
            continue;
        }

        const float* embd = nullptr;
        if (llama_pooling_type(slot.ctx) == LLAMA_POOLING_TYPE_NONE) {
            embd = llama_get_embeddings_ith(ctx, i);
        }
        else {
            embd = llama_get_embeddings_seq(ctx, batch.seq_id[i][0]);
        }

        if (embd == nullptr) {
            SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.token[i], batch.seq_id[i][0]);

            res->embedding.push_back(std::vector<float>(n_embd, 0.0f));
            continue;
        }

        // normalize only when there is pooling
        if (llama_pooling_type(slot.ctx) != LLAMA_POOLING_TYPE_NONE) {
            common_embd_normalize(embd, embd_res.data(), n_embd, slot.task->params.embd_normalize);
            res->embedding.push_back(embd_res);
            break;
        }

        res->embedding.emplace_back(embd, embd + n_embd);
    }
    queue_results.send(std::move(res));
}

void server_context::send_decision(const server_slot& slot, int32_t i_batch) {
    auto res = std::make_unique<server_task_result_decision>();
    res->id = slot.task->id;
    res->index = slot.task->index;
    res->n_tokens = slot.n_prompt_tokens;

    const float * logits = llama_get_logits_ith(ctx, i_batch);
    if (logits == nullptr) {
        send_error(slot, "failed to get logits", ERROR_TYPE_SERVER);
        return;
    }
    const int32_t n_vocab = llama_n_vocab(model);
    for (const llama_token label : slot.task->decision.labels) {
        GGML_ASSERT(label >= 0 && label < n_vocab);
        res->scores.push_back(logits[label]);
    }
    queue_results.send(std::move(res));
}

void server_context::apply_server_biases(server_slot& slot) {
    auto& server_biases = slot.ctx_sampling->server_biases;

    if (slot.allow_idx < slot.allow_biasess.size()) {
        server_biases = &slot.allow_biasess[slot.allow_idx];
    } else {
        server_biases = nullptr;
    }
}

void server_context::request_completion(int id_task, int id_multi, json data, bool infill, bool embedding, server_tokens & inputs) {
    server_task task;
    task.id = id_task;
    task.id_multi = id_multi;
    task.id_target = 0;
    task.data = std::move(data);
    task.infill = infill;
    task.embedding = embedding;
    task.type = SERVER_TASK_TYPE_COMPLETION;
    task.tokens = inputs.clone();
    // when a completion task's prompt array is not a singleton, we split it into multiple requests
    // otherwise, it's a single-prompt task, we actually queue it
    // if there's numbers in the prompt array it will be treated as an array of tokens
    if (task.data.count("prompt") != 0 && task.data.at("prompt").size() > 1) {
        bool numbers = false;
        for (const auto& e : task.data.at("prompt")) {
            if (e.is_number()) {
                numbers = true;
                break;
            }
        }

        // NOTE: split_multiprompt_task() does not handle a mix of strings and numbers,
        // it will completely stall the server. I don't know where the bug for this is.
        //
        // if there are numbers, it needs to be treated like a single prompt,
        // queue_tasks handles a mix of strings and numbers just fine.
        if (numbers) {
            queue_tasks.post(std::move(task));
        }
        else {
            split_multiprompt_task(id_task, task);
        }
    }
    else {
        queue_tasks.post(std::move(task));
    }
}

void server_context::request_cancel(int id_task) {
    server_task task;
    task.type = SERVER_TASK_TYPE_CANCEL;
    task.id_target = id_task;

    queue_tasks.post(std::move(task));
}

void server_context::split_multiprompt_task(int id_multi, server_task& multiprompt_task) {
    auto prompts = multiprompt_task.data.at("prompt");
    const int prompt_count = prompts.size();
    if (prompt_count <= 1) {
        send_error(multiprompt_task, "error while handling multiple prompts");
        return;
    }

    // generate all the ID for subtask
    std::vector<int> subtask_ids(prompt_count);
    for (int i = 0; i < prompt_count; i++) {
        subtask_ids[i] = queue_tasks.get_new_id();
    }

    // queue up the multitask so we can track its subtask progression
    queue_tasks.add_multitask(id_multi, subtask_ids);

    // add subtasks
    for (int i = 0; i < prompt_count; i++) {
        json subtask_data = multiprompt_task.data;
        subtask_data["prompt"] = prompts[i];

        // subtasks inherit everything else (infill mode, embedding mode, etc.)
        request_completion(subtask_ids[i], id_multi, subtask_data, multiprompt_task.infill, multiprompt_task.embedding,
            multiprompt_task.tokens);
    }
}



static size_t save_checkpoints_to_file(const std::string & filename, const std::list<server_prompt_checkpoint> & checkpoints) {
    if (checkpoints.size() == 0) {
        return 0;
    }
    std::ofstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        return 0;
    }
    uint32_t magic = LLAMA_STATE_SEQ_MAGIC;
    file.write(reinterpret_cast<const char *>(&magic), sizeof(magic));
    uint32_t version = LLAMA_STATE_SEQ_VERSION;
    file.write(reinterpret_cast<const char *>(&version), sizeof(version));
    size_t count = checkpoints.size();
    file.write(reinterpret_cast<const char *>(&count), sizeof(count));

    for (const auto & checkpoint : checkpoints) {
        file.write(reinterpret_cast<const char *>(&checkpoint.pos_min), sizeof(checkpoint.pos_min));
        file.write(reinterpret_cast<const char *>(&checkpoint.pos_max), sizeof(checkpoint.pos_max));
        file.write(reinterpret_cast<const char *>(&checkpoint.n_tokens), sizeof(checkpoint.n_tokens));
        size_t data_len = checkpoint.data.size();
        file.write(reinterpret_cast<const char *>(&data_len), sizeof(data_len));
        if (data_len > 0) {
            file.write(reinterpret_cast<const char *>(checkpoint.data.data()), data_len * sizeof(uint8_t));
        }
    }
    auto pos = file.tellp();
    file.close();
    return file.fail() || pos <= 0 ? 0 : (size_t) pos;
}

static size_t load_checkpoints_from_file(const std::string & filename, std::list<server_prompt_checkpoint> & checkpoints) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        return 0;
    }
    clear_checkpoints_and_spill(checkpoints);
    // version checks
    {
        uint32_t magic;
        file.read(reinterpret_cast<char *>(&magic), sizeof(magic));
        uint32_t version;
        file.read(reinterpret_cast<char *>(&version), sizeof(version));

        if (magic != LLAMA_STATE_SEQ_MAGIC || version != LLAMA_STATE_SEQ_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for checkpoint file: %08x, %08x\n", __func__, magic, version);
            return 0;
        }
    }
    // load the checkpoints
    {
        size_t count;
        file.read(reinterpret_cast<char *>(&count), sizeof(count));

        for (size_t i = 0; i < count; i++) {
            server_prompt_checkpoint checkpoint;
            file.read(reinterpret_cast<char *>(&checkpoint.pos_min), sizeof(checkpoint.pos_min));
            file.read(reinterpret_cast<char *>(&checkpoint.pos_max), sizeof(checkpoint.pos_max));
            // n_tokens occupies the same 8-byte slot as the old-format legacy
            // pos_min_prompt/pos_max_prompt pair; files saved before this change
            // read back n_tokens = 0
            file.read(reinterpret_cast<char *>(&checkpoint.n_tokens), sizeof(checkpoint.n_tokens));

            size_t data_len;
            file.read(reinterpret_cast<char *>(&data_len), sizeof(data_len));
            if (data_len > 0) {
                checkpoint.data.resize(data_len);
                file.read(reinterpret_cast<char *>(checkpoint.data.data()), data_len * sizeof(uint8_t));
            }
            checkpoints.push_back(checkpoint);
        }
    }
    size_t pos = file.tellg();
    file.close();
    return pos;
}

// spill one checkpoint's blob to disk as a single-checkpoint slot-file;
// the entry keeps positions and an empty data vector afterwards.
static std::shared_ptr<const std::string> make_spill_file(int slot_id, const std::string & dir) {
    static int64_t n_files = 0;
    const std::string path = dir + "/ckpt-s" + std::to_string(slot_id) + "-" + std::to_string(n_files++) + ".bin";
    return std::shared_ptr<const std::string>(new std::string(path), [](const std::string * p) {
        std::remove(p->c_str());
        delete p;
    });
}

static bool spill_checkpoint(int slot_id, server_prompt_checkpoint & ckpt, const std::string & dir) {
    if (ckpt.data.empty() || dir.empty()) {
        return !ckpt.data.empty();
    }
    const auto path = make_spill_file(slot_id, dir);
    std::list<server_prompt_checkpoint> out;
    out.push_back(std::move(ckpt)); // data moves into the record, positions stay
    save_checkpoints_to_file(*path, out);
    // read back with the shared loader (validates magic/version/records);
    // a corrupt blob falls back to full reprocessing right away, not on restore
    std::list<server_prompt_checkpoint> loaded;
    load_checkpoints_from_file(*path, loaded);
    bool ok = loaded.size() == 1 && !loaded.front().data.empty()
        && loaded.front().pos_min == ckpt.pos_min && loaded.front().pos_max == ckpt.pos_max;
    if (!ok) {
        return false;
    }
    ckpt.spill_path = path;
    return true;
}

static bool load_spilled_checkpoint(server_prompt_checkpoint & ckpt) {
    if (!ckpt.data.empty()) {
        return true;
    }
    if (!ckpt.spill_path) {
        return false;
    }
    std::list<server_prompt_checkpoint> loaded;
    load_checkpoints_from_file(*ckpt.spill_path, loaded);
    if (loaded.size() != 1) {
        return false;
    }
    const auto & e = loaded.front();
    if (e.pos_min != ckpt.pos_min || e.pos_max != ckpt.pos_max || e.data.empty()) {
        ckpt.spill_path.reset(); // stale or corrupt blob
        return false;
    }
    ckpt.data = std::move(e.data); // n_tokens/positions stay from the in-memory entry
    return true;
}

static size_t save_server_tokens_to_file(const std::string & filename, const server_tokens & tokens, const std::vector<float> & lora,
                                         const std::vector<llama_token> & system_tokens) {
    std::ofstream file(filename, std::ios::binary);
    json token_json = tokens.to_json();
    token_json["magic"] = LLAMA_SERVER_MAGIC;
    token_json["version"] = LLAMA_SERVER_VERSION;
    token_json["lora"] = lora;
    // the saved KV cache of the slot starts with the system prompt
    token_json["system_tokens"] = system_tokens;
    if (!file.is_open()) {
        return 0;
    }
    file << token_json;
    auto pos = file.tellp();
    file.close();
    return file.fail() || pos <= 0 ? 0 : (size_t) pos;
}

// returns 0 if the file does not exist, -1 if it cannot be used, otherwise the number of bytes read;
// system_tokens is set only if the file records the system prompt
static int64_t load_server_tokens_from_file(const std::string & filename,  server_tokens & tokens, std::vector<float> & lora,
                                            std::optional<std::vector<llama_token>> & system_tokens) {
    lora.clear();
    system_tokens.reset();
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        return 0;
    }
    try {
        json token_json;
        file >> token_json;
        const int64_t pos = file.tellg();
        file.close();
        uint32_t magic = token_json.value<uint32_t>("magic", 0);
        uint32_t version = token_json.value<uint32_t>("version", 0);
        if (magic != LLAMA_SERVER_MAGIC || version != LLAMA_SERVER_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for token file: %08x, %08x\n", __func__, magic, version);
            return -1;
        }
        tokens.from_json(token_json);
        if (token_json.contains("lora") && token_json.at("lora").is_array()) {
            lora = token_json.at("lora").get<std::vector<float>>();
        }
        if (token_json.contains("system_tokens")) {
            system_tokens = token_json.at("system_tokens").get<std::vector<llama_token>>();
        }
        return pos > 0 ? pos : 1;
    } catch (const std::exception & e) {
        LLAMA_LOG_ERROR("%s: invalid token file %s: %s\n", __func__, filename.c_str(), e.what());
        tokens.clear();
        lora.clear();
        system_tokens.reset();
        return -1;
    }
}

// ---------------------------------------------------------------------------------------------
// Prompt-cache persistence (LLAMA_PROMPT_PERSIST_DIR). On shutdown every idle slot is first moved
// into the prompt cache the same way a normal cache update does it, then every cache entry is
// written to <dir>/<key>/ (state blob, tokens, checkpoints, meta). Entries are named by a hash of
// their tokens, so an entry that is already on disk is not written again. On startup the entries
// are read back into the prompt cache (oldest first) and a matching request restores them through
// the regular prompt_load() path. <key> covers model path/size, context, KV types, slots and build,
// so a state is never offered to a different configuration. Files older than
// LLAMA_PROMPT_PERSIST_MAX_AGE_H (default 48) hours are deleted. Files are created 0600.
// ---------------------------------------------------------------------------------------------
static std::string persist_hex(uint64_t v) {
    char b[17]; snprintf(b, sizeof(b), "%016llx", (unsigned long long) v); return b;
}

static double persist_max_age_s() {
    const char * e = getenv("LLAMA_PROMPT_PERSIST_MAX_AGE_H");
    return 3600.0 * (e ? atof(e) : 48.0);
}

std::string server_context::persist_dir() const {
    const char * base = getenv("LLAMA_PROMPT_PERSIST_DIR");
    if (base == nullptr || *base == 0 || !prompt_cache) {
        return "";
    }
    std::error_code ec;
    const auto msize = std::filesystem::file_size(params_base.model, ec);
    const std::string id = params_base.model + "|" + std::to_string(ec ? 0 : msize) + "|" + std::to_string(params_base.n_ctx) + "|" +
        params_base.cache_type_k + "|" + params_base.cache_type_v + "|" + std::to_string(params_base.n_parallel) + "|" +
        params_base.mmproj.path + "|" + LLAMA_COMMIT;
    std::string name = std::filesystem::path(params_base.model).stem().string();
    if (name.size() > 48) name = name.substr(0, 48);
    return std::string(base) + "/" + name + "-" + persist_hex(std::hash<std::string>{}(id));
}

void server_context::persist_save() {
    const std::string dir = persist_dir();
    if (dir.empty()) {
        return;
    }
    const int64_t t0 = ggml_time_us();
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    std::filesystem::permissions(dir, std::filesystem::perms::owner_all, std::filesystem::perm_options::replace, ec);
    const mode_t old_mask = umask(077);

    // 1. idle slots -> prompt cache (same steps as the regular cache update in get_available_slot)
    for (server_slot & slot : slots) {
        if (slot.state != SLOT_STATE_IDLE || slot.cache_tokens.size() < (size_t) std::max(1, cache_ram_n_min)) {
            continue;
        }
        if (slot.server_cached_prompt.data.size() != 0) {
            continue;
        }
        copy_data_to_cached_prompt(slot.cache_tokens, slot);
        slot.prompt_save(*prompt_cache);
    }
    prompt_cache->update();

    // 2. cache entries -> files (skip the ones already on disk)
    std::set<std::string> keep;
    size_t n_new = 0, n_old = 0, bytes = 0;
    for (auto & st : prompt_cache->states) {
        if (st.data.empty()) {
            continue;
        }
        const std::string tj = st.tokens.to_json().dump();
        const std::string h = persist_hex(std::hash<std::string>{}(tj + "|" + std::to_string(st.n_kept_prompt) + "|" +
                                                                    std::to_string(st.n_discarded_prompt) + "|" + std::to_string(st.data.size())));
        keep.insert(h);
        const std::string p = dir + "/" + h;
        if (std::filesystem::exists(p + ".meta.json")) {
            std::filesystem::last_write_time(p + ".meta.json", std::filesystem::file_time_type::clock::now(), ec);
            n_old++;
            continue;
        }
        for (auto & ck : st.checkpoints) {
            load_spilled_checkpoint(ck);
        }
        const std::string tmp = p + ".tmp";
        {
            std::ofstream f(tmp + ".state", std::ios::binary);
            f.write((const char *) st.data.data(), st.data.size());
            if (!f) { LLAMA_LOG_ERROR("%s: write failed: %s\n", __func__, (tmp + ".state").c_str()); continue; }
        }
        save_server_tokens_to_file(tmp + ".tokens.json", st.tokens);
        save_checkpoints_to_file(tmp + ".ckpt", st.checkpoints);
        json meta = {
            {"n_kept_prompt", st.n_kept_prompt}, {"n_discarded_prompt", st.n_discarded_prompt},
            {"think_exclude", st.think_tokens.exclude}, {"think_begin", st.think_tokens.begin}, {"think_end", st.think_tokens.end},
            {"state_size", st.data.size()}, {"n_tokens", st.tokens.size()},
        };
        { std::ofstream f(tmp + ".meta.json"); f << meta.dump(); }
        // publish: the meta file goes last, so a half-written entry is never loaded
        std::filesystem::rename(tmp + ".state", p + ".state", ec);
        std::filesystem::rename(tmp + ".tokens.json", p + ".tokens.json", ec);
        if (std::filesystem::exists(tmp + ".ckpt")) std::filesystem::rename(tmp + ".ckpt", p + ".ckpt", ec);
        std::filesystem::rename(tmp + ".meta.json", p + ".meta.json", ec);
        n_new++;
        bytes += st.data.size();
    }
    umask(old_mask);

    // 3. remove entries that left the cache (evicted/consumed) and leftovers of interrupted saves
    size_t n_del = 0;
    for (const auto & e : std::filesystem::directory_iterator(dir, ec)) {
        const std::string fn = e.path().filename().string();
        const std::string h = fn.substr(0, fn.find('.'));
        if (keep.count(h) == 0) {
            std::filesystem::remove(e.path(), ec);
            n_del++;
        }
    }
    LLAMA_LOG_INFO("%s: %zu new entries (%.1f MiB), %zu already on disk, %zu stale files removed, %.2f s -> %s\n", __func__,
                   n_new, bytes / 1048576.0, n_old, n_del, (ggml_time_us() - t0) / 1e6, dir.c_str());
}

void server_context::persist_load() {
    const std::string dir = persist_dir();
    if (dir.empty()) {
        return;
    }
    const int64_t t0 = ggml_time_us();
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec)) {
        LLAMA_LOG_INFO("%s: nothing saved yet for this configuration (%s)\n", __func__, dir.c_str());
        return;
    }
    const auto now = std::filesystem::file_time_type::clock::now();
    std::vector<std::pair<std::filesystem::file_time_type, std::string>> metas;
    for (const auto & e : std::filesystem::directory_iterator(dir, ec)) {
        const std::string fn = e.path().filename().string();
        if (fn.size() < 10 || fn.compare(fn.size() - 10, 10, ".meta.json") != 0 || fn.find(".tmp.") != std::string::npos) {
            continue;
        }
        const auto mt = std::filesystem::last_write_time(e.path(), ec);
        const double age = std::chrono::duration<double>(now - mt).count();
        const std::string h = e.path().string().substr(0, e.path().string().size() - 10);
        if (age > persist_max_age_s()) {
            for (const char * ext : {".meta.json", ".state", ".tokens.json", ".ckpt"}) std::filesystem::remove(h + ext, ec);
            continue;
        }
        metas.emplace_back(mt, h);
    }
    std::sort(metas.begin(), metas.end());  // oldest first: the cache evicts from the front
    size_t n = 0, bytes = 0;
    for (const auto & [mt, h] : metas) {
        try {
            json meta;
            { std::ifstream f(h + ".meta.json"); f >> meta; }
            server_prompt p;
            if (load_server_tokens_from_file(h + ".tokens.json", p.tokens) == 0 || p.tokens.size() != meta.at("n_tokens").get<size_t>()) {
                LLAMA_LOG_WARN("%s: skipping %s (tokens)\n", __func__, h.c_str());
                continue;
            }
            p.n_kept_prompt      = meta.at("n_kept_prompt");
            p.n_discarded_prompt = meta.at("n_discarded_prompt");
            p.think_tokens.exclude = meta.at("think_exclude");
            p.think_tokens.begin   = meta.at("think_begin");
            p.think_tokens.end     = meta.at("think_end");
            const size_t sz = meta.at("state_size");
            p.data.resize(sz);
            { std::ifstream f(h + ".state", std::ios::binary); f.read((char *) p.data.data(), sz); if ((size_t) f.gcount() != sz) { LLAMA_LOG_WARN("%s: skipping %s (state)\n", __func__, h.c_str()); continue; } }
            load_checkpoints_from_file(h + ".ckpt", p.checkpoints);
            bytes += sz;
            prompt_cache->states.push_back(std::move(p));
            n++;
        } catch (const std::exception & e) {
            LLAMA_LOG_WARN("%s: skipping %s: %s\n", __func__, h.c_str(), e.what());
        }
    }
    prompt_cache->update();
    LLAMA_LOG_INFO("%s: %zu prompt-cache entries restored (%.1f MiB) in %.2f s from %s\n", __func__, n, bytes / 1048576.0,
                   (ggml_time_us() - t0) / 1e6, dir.c_str());
}

void server_context::process_single_task(server_task&& task) {
    switch (task.type) {
    case SERVER_TASK_TYPE_COMPLETION:
    case SERVER_TASK_TYPE_INFILL:
    case SERVER_TASK_TYPE_EMBEDDING:
    case SERVER_TASK_TYPE_RERANK:
    case SERVER_TASK_TYPE_DECISION:
    {
        const int id_slot = json_value(task.data, "id_slot", -1);

        if (lora_pending_id != -1) {
            queue_tasks.defer(std::move(task));
            break;
        }

        {
            std::string error;
            if (!parse_lora_request(task.data, task.lora, error)) {
                send_error(task, error, ERROR_TYPE_INVALID_REQUEST);
                break;
            }
        }
        if (!task.tokens.validate(ctx)) {
            send_error(task, "the prompt has a token id outside the vocabulary", ERROR_TYPE_INVALID_REQUEST);
            break;
        }

        server_slot* slot;

        if (id_slot != -1) {
            // note: allow id_slot to be out of bounds (wrap around)
            if (id_slot < 0 || id_slot >= (int) slots.size()) {
                static bool warned = false;
                if (!warned) {
                    warned = true;
                    LOG_WARNING("id_slot is out of range, wrapping around (logged once)", {
                        {"id_slot", id_slot},
                        {"n_slots", slots.size()},
                    });
                }
            }
            slot = get_slot_by_id(id_slot % slots.size());
        }
        else {
            slot = get_available_slot(task);
        }

        if (slot == nullptr) {
            // if no slot is available, we defer this task for processing later
            LOG_VERBOSE("no slot is available", { {"id_task", task.id} });
            queue_tasks.defer(std::move(task));
            break;
        }
        if (!slot->available()) {
            // if requested slot is unavailable, we defer this task for processing later
            LOG_VERBOSE("requested slot is unavailable", { {"id_task", task.id} });
            queue_tasks.defer(std::move(task));
            break;
        }

        // a new system prompt clears every slot and the prompt cache: apply it
        // only once the request has been accepted, so that a rejected request
        // (bad field, invalid grammar, ...) leaves the server state untouched
        const bool has_sys_prompt = task.data.contains("system_prompt");
        const std::string sys_prompt = has_sys_prompt ? json_value(task.data, "system_prompt", std::string()) : std::string();
        if (has_sys_prompt && !system_prompt_supported(sys_prompt)) {
            send_error(task, "server system prompts are unsupported for recurrent and hybrid models", ERROR_TYPE_INVALID_REQUEST);
            break;
        }

        slot->reset();

        slot->id_task = task.id;
        slot->id_multi = task.id_multi;
        slot->infill = task.infill;
        slot->embedding = task.embedding;

        bool launched = false;
        try {
            launched = launch_slot_with_task(*slot, task);
        } catch (const std::exception & e) {
            // a malformed request field (wrong JSON type, out-of-range value, bad
            // chat parser, ...) must fail this request only, not terminate the
            // whole process: the slot has not been marked busy yet
            // (command is still SLOT_COMMAND_NONE), so it stays available
            send_error(task, e.what(), ERROR_TYPE_INVALID_REQUEST);
        }
        if (!launched) {
            LOG_ERROR("error while launching slot", {
                {"id_slot", slot->id},
                {"id_task", task.id},
                });
            LOG_VERBOSE("error while launching slot", task.data);
            break;
        }

        if (has_sys_prompt) {
            // the prompt-too-long check of update_slots() comes after the system
            // prompt has been applied: do it here as well, before the state changes
            if (!slot->embedding && !slot->infill && slot->ga_n == 1 && !params_base.ctx_shift &&
                    (int) slot->prompt_tokens.size() >= slot->n_ctx) {
                // the slot overload reports n_prompt_tokens and n_ctx, as update_slots() does
                slot->n_prompt_tokens = slot->prompt_tokens.size();
                send_error(*slot,
                        string_format("request (%d tokens) exceeds the available context size (%d tokens), try increasing it",
                            slot->n_prompt_tokens, slot->n_ctx),
                        ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                slot->release();
                break;
            }

            system_prompt_set(sys_prompt, slot);

            for (server_slot& slot : slots) {
                slot.n_past = 0;
                slot.n_past_se = 0;
            }
        }
    } break;
    case SERVER_TASK_TYPE_CANCEL:
    {
        // release slot linked with the task id
        for (auto& slot : slots) {
            if (slot.id_task == task.id_target) {
                slot.release();
                break;
            }
        }
    } break;
    case SERVER_TASK_TYPE_NEXT_RESPONSE:
    {
        // do nothing
    } break;
    case SERVER_TASK_TYPE_METRICS:
    {
        json slots_data = json::array();

        int n_idle_slots = 0;
        int n_processing_slots = 0;

        for (server_slot& slot : slots) {
            json slot_data = get_formatted_generation(slot);
            slot_data["id"] = slot.id;
            slot_data["id_task"] = slot.id_task;
            slot_data["state"] = slot.state;
            slot_data["prompt"] = slot.prompt;
            slot_data["next_token"] = {
                {"has_next_token", slot.has_next_token},
                {"n_remain",       slot.n_remaining},
                {"n_decoded",      slot.n_decoded},
                {"stopped_eos",    slot.stopped_eos},
                {"stopped_word",   slot.stopped_word},
                {"stopped_limit",  slot.stopped_limit},
                {"stopping_word",  slot.stopping_word},
            };

            if (slot_data["state"] == SLOT_STATE_IDLE) {
                n_idle_slots++;
            }
            else {
                n_processing_slots++;
            }

            slots_data.push_back(slot_data);
        }
        LOG_INFO("slot data", {
            {"id_task",            task.id},
            {"n_idle_slots",       n_idle_slots},
            {"n_processing_slots", n_processing_slots}
            });

        LOG_VERBOSE("slot data", {
            {"id_task",            task.id},
            {"n_idle_slots",       n_idle_slots},
            {"n_processing_slots", n_processing_slots},
            {"slots",              slots_data}
            });

        server_task_result res;
        res.id = task.id;
        res.id_multi = task.id_multi;
        res.error = false;
        res.data = {
            { "idle",                            n_idle_slots       },
            { "processing",                      n_processing_slots },
            { "deferred",                        queue_tasks.queue_tasks_deferred.size() },
            { "t_start",                         metrics.t_start},

            { "n_prompt_tokens_processed_total", metrics.n_prompt_tokens_processed_total},
            { "t_tokens_generation_total",       metrics.t_tokens_generation_total},
            { "n_tokens_predicted_total",        metrics.n_tokens_predicted_total},
            { "t_prompt_processing_total",       metrics.t_prompt_processing_total},

            { "n_prompt_tokens_processed",       metrics.n_prompt_tokens_processed},
            { "t_prompt_processing",             metrics.t_prompt_processing},
            { "n_tokens_predicted",              metrics.n_tokens_predicted},
            { "t_tokens_generation",             metrics.t_tokens_generation},

            { "kv_cache_tokens_count",           llama_get_kv_cache_token_count(ctx)},
            { "kv_cache_used_cells",             llama_get_kv_cache_used_cells(ctx)},

            { "slots",                           slots_data },
        };

        if (task.metrics_memory) {
            res.data["n_layer"] = llama_n_layer(model);
            res.data["memory"]  = get_memory_data();
        }

        if (json_value(task.data, "reset_bucket", false)) {
            metrics.reset_bucket();
        }
        queue_results.send(res);
    } break;
    case SERVER_TASK_TYPE_SLOT_SAVE:
    {
        int id_slot = task.data.at("id_slot");
        server_slot* slot = get_slot_by_id(id_slot);
        if (slot == nullptr) {
            send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
            break;
        }
        if (!slot->available()) {
            // if requested slot is unavailable, we defer this task for processing later
            LOG_VERBOSE("requested slot is unavailable", { {"id_task", task.id} });
            queue_tasks.defer(std::move(task));
            break;
        }
        if (system_need_update && !system_prompt_update()) {
            send_error(task, "failed to compute the system prompt", ERROR_TYPE_SERVER);
            break;
        }

        const size_t token_count = slot->cache_tokens.size();
        const int64_t t_start = ggml_time_us();

        std::string filename = task.data.at("filename");
        std::string filepath = task.data.at("filepath");
        // write all files under temporary names first, so that a failed write leaves
        // the previous save, if any, untouched and never mixes the KV cache of one save
        // with the tokens of another
        const std::string tmp = ".tmp";
        const std::string files[] = { filepath + ".tokens.json", filepath + ".checkpoints", filepath };
        create_checkpoint(*slot);
        const bool has_checkpoints = !slot->server_cached_prompt.checkpoints.empty();
        size_t saved  = 0;
        size_t nwrite = 0;
        bool ok = save_server_tokens_to_file(files[0] + tmp, slot->cache_tokens, slot->lora, system_tokens) > 0;
        if (ok && has_checkpoints) {
            saved = save_checkpoints_to_file(files[1] + tmp, slot->server_cached_prompt.checkpoints);
            ok = saved > 0;
        }
        if (ok) {
            nwrite = llama_state_seq_save_file(ctx, (files[2] + tmp).c_str(), slot->id, slot->cache_tokens.data(), token_count);
            ok = nwrite > 0;
        }
        std::error_code ec;
        if (ok) {
            for (const auto & f : files) {
                if (&f == &files[1] && !has_checkpoints) {
                    std::filesystem::remove(f, ec); // checkpoints of a previous save
                    ec.clear();
                    continue;
                }
                std::filesystem::rename(f + tmp, f, ec);
                if (ec) {
                    ok = false;
                    break;
                }
            }
        }
        if (!ok) {
            for (const auto & f : files) {
                std::filesystem::remove(f + tmp, ec);
            }
            send_error(task, "Unable to save slot, failed to write the slot files", ERROR_TYPE_SERVER);
            break;
        }

        const int64_t t_end = ggml_time_us();
        const double t_save_ms = (t_end - t_start) / 1000.0;

        server_task_result result;
        result.id = task.id;
        result.error = false;
        result.data = json{
            { "id_slot",   id_slot },
            { "filename",  filename },
            { "n_saved",   token_count }, // tokens saved
            { "n_written", nwrite + saved },      // bytes written
            { "timings", {
                { "save_ms", t_save_ms }
            } }
        };
        queue_results.send(result);
    } break;
    case SERVER_TASK_TYPE_SLOT_RESTORE:
    {
        int id_slot = task.data.at("id_slot");
        server_slot* slot = get_slot_by_id(id_slot);
        if (slot == nullptr) {
            send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
            break;
        }
        if (!slot->available()) {
            // if requested slot is unavailable, we defer this task for processing later
            LOG_VERBOSE("requested slot is unavailable", { {"id_task", task.id} });
            queue_tasks.defer(std::move(task));
            break;
        }
        if (system_need_update && !system_prompt_update()) {
            send_error(task, "failed to compute the system prompt", ERROR_TYPE_SERVER);
            break;
        }
        const int64_t t_start = ggml_time_us();

        std::string filename = task.data.at("filename");
        std::string filepath = task.data.at("filepath");

        server_tokens tokens;
        std::vector<float> lora;
        std::optional<std::vector<llama_token>> saved_system_tokens;
        const int64_t n_tokens_read = load_server_tokens_from_file(filepath+".tokens.json", tokens, lora, saved_system_tokens);
        if (n_tokens_read < 0) {
            send_error(task, "Unable to restore slot, invalid slot token file", ERROR_TYPE_INVALID_REQUEST);
            break;
        }
        const bool has_tokens = n_tokens_read > 0;
        // the saved KV includes the system prompt, which must match the current one;
        // files without this record (saved by older versions) can only be used without a system prompt
        if (saved_system_tokens.value_or(std::vector<llama_token>()) != system_tokens) {
            send_error(task, saved_system_tokens
                ? "Unable to restore slot, the file was saved with a different system prompt"
                : "Unable to restore slot, the file does not record its system prompt; save it again with the current system prompt",
                ERROR_TYPE_INVALID_REQUEST);
            break;
        }
        // the system prompt KV must also have been computed with the default scales
        if (!system_prompt.empty() && lora != default_lora()) {
            send_error(task, "Unable to restore slot, the file was not saved with the LoRA scales of the current system prompt", ERROR_TYPE_INVALID_REQUEST);
            break;
        }

        // keep the current slot state, so that a failed restore leaves the slot as it was
        std::vector<uint8_t> state_backup(llama_state_seq_get_size(ctx, slot->id, 0));
        state_backup.resize(llama_state_seq_get_data(ctx, state_backup.data(), state_backup.size(), slot->id, 0));
        server_tokens tokens_backup = slot->cache_tokens.clone();
        const auto restore_backup = [&]() {
            llama_kv_cache_seq_rm(ctx, slot->id, -1, -1);
            if (!state_backup.empty() && llama_state_seq_set_data(ctx, state_backup.data(), state_backup.size(), slot->id, 0) > 0) {
                slot->cache_tokens = std::move(tokens_backup);
            } else {
                slot->cache_tokens.clear();
            }
        };

        slot->cache_tokens.resize(slot->n_ctx);
        size_t token_count = 0;
        size_t nread = llama_state_seq_load_file(ctx, filepath.c_str(), slot->id, slot->cache_tokens.data(), slot->cache_tokens.size(), &token_count);
        if (nread == 0) {
            restore_backup();
            send_error(task, "Unable to restore slot, no available space in KV cache or invalid slot save file", ERROR_TYPE_INVALID_REQUEST);
            break;
        }
        if (has_tokens) {
            slot->cache_tokens = std::move(tokens);
        } else {
            slot->cache_tokens.resize(token_count);
        }
        // without a recorded system prompt (only allowed when there is none), check at least
        // that the restored KV cache does not start with one
        if (!saved_system_tokens &&
            llama_kv_cache_seq_pos_max(ctx, slot->id) != (llama_pos) slot->cache_tokens.pos_next() - 1) {
            restore_backup();
            send_error(task, "Unable to restore slot, the file was saved with a system prompt; save it again with the current system prompt", ERROR_TYPE_INVALID_REQUEST);
            break;
        }
        slot->lora = lora;
        common_speculative_clear_sequence_hidden(slot->spec, slot->id);
        size_t loaded = load_checkpoints_from_file(filepath + ".checkpoints", slot->server_cached_prompt.checkpoints);

        const int64_t t_end = ggml_time_us();
        const double t_restore_ms = (t_end - t_start) / 1000.0;

        server_task_result result;
        result.id = task.id;
        result.error = false;
        result.data = json{
            { "id_slot",    id_slot },
            { "filename",   filename },
            { "n_restored", token_count }, // tokens restored
            { "n_read",     nread },       // bytes read
            { "timings", {
                { "restore_ms", t_restore_ms }
            } }
        };
        queue_results.send(result);
    } break;
    case SERVER_TASK_TYPE_SLOT_ERASE:
    {
        int id_slot = task.data.at("id_slot");
        server_slot* slot = get_slot_by_id(id_slot);
        if (slot == nullptr) {
            send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
            break;
        }
        if (!slot->available()) {
            // if requested slot is unavailable, we defer this task for processing later
            LOG_VERBOSE("requested slot is unavailable", { {"id_task", task.id} });
            queue_tasks.defer(std::move(task));
            break;
        }
        // Erase token cache, keeping the system prompt
        const size_t n_erased = slot->cache_tokens.size();
        llama_kv_cache_seq_rm(ctx, slot->id, (llama_pos) system_tokens.size(), -1);
        slot->cache_tokens.keep_first(0);
        //slot->cache_tokens.clear();
        clear_checkpoints_and_spill(slot->server_cached_prompt.checkpoints);
        slot->server_cached_prompt.data.clear();
        server_task_result result;
        result.id = task.id;
        result.error = false;
        result.data = json{
            { "id_slot",  id_slot },
            { "n_erased", n_erased }
        };
        queue_results.send(result);
    } break;
    case SERVER_TASK_TYPE_SET_LORA:
    {
        std::vector<float> scales;
        std::string error;
        if (!parse_lora_scales(task.data.at("lora"), scales, error)) {
            send_error(task, error, ERROR_TYPE_INVALID_REQUEST);
            break;
        }
        if (lora_pending_id != -1 && lora_pending_id != task.id) {
            queue_tasks.defer(std::move(task));
            break;
        }
        // the system prompt KV depends on the default scales, recompute it when all slots are idle
        const bool update_system = !system_prompt.empty() && scales != default_lora();
        if (update_system) {
            bool busy = false;
            for (const auto & slot : slots) {
                if (slot.state != SLOT_STATE_IDLE || slot.command != SLOT_COMMAND_NONE) {
                    busy = true;
                    break;
                }
            }
            if (busy) {
                // hold back new requests, otherwise the slots may never be idle at the same time
                lora_pending_id = task.id;
                queue_tasks.defer(std::move(task));
                break;
            }
        }
        if (lora_pending_id != -1) {
            lora_pending_id = -1;
            queue_tasks.notify_slot_changed();
        }
        const std::vector<float> scales_old = default_lora();
        for (size_t i = 0; i < lora_adapters.size(); ++i) {
            lora_adapters[i].scale = scales[i];
        }
        if (update_system) {
            system_prompt_set(system_prompt);
            if (!system_prompt_update()) {
                for (size_t i = 0; i < lora_adapters.size(); ++i) {
                    lora_adapters[i].scale = scales_old[i];
                }
                // if this fails too, system_need_update stays set and the next use of the slots retries it
                system_prompt_update();
                send_error(task, "failed to recompute the system prompt, the LoRA scales are unchanged", ERROR_TYPE_SERVER);
                break;
            }
        }
        server_task_result result;
        result.id = task.id;
        result.error = false;
        result.data = json{ { "success", true } };
        queue_results.send(result);
    } break;
    case SERVER_TASK_TYPE_LOAD_CONTROL_VECTOR:
    {
        // Load control vector from file
        std::string path = task.data.at("path");
        float scale = task.data.value("scale", 1.0f);
        int32_t layer_start = task.data.value("layer_start", 1);
        int32_t layer_end = task.data.value("layer_end", llama_n_layer(model));

        // Check if already loaded
        int cv_id = -1;
        for (size_t i = 0; i < control_vectors.size(); i++) {
            if (control_vectors[i].path == path) {
                control_vectors[i].scale = scale;
                control_vectors[i].layer_start = layer_start;
                control_vectors[i].layer_end = layer_end;
                cv_id = i;
                break;
            }
        }

        if (cv_id == -1) {
            control_vector_container new_cv;
            new_cv.path = path;
            new_cv.scale = scale;
            new_cv.layer_start = layer_start;
            new_cv.layer_end = layer_end;
            new_cv.applied = false;

            // Load the control vector data
            llama_control_vector_load_info load_info;
            load_info.fname = path;
            load_info.strength = 1.0f;  // Don't pre-scale here, we'll scale when applying

            std::vector<llama_control_vector_load_info> load_infos = { load_info };
            new_cv.data = llama_control_vector_load(load_infos);

            if (new_cv.data.n_embd == -1) {
                server_task_result result;
                result.id = task.id;
                result.error = true;
                result.data = json{{ "success", false }, { "error", "Failed to load control vector from " + path }};
                queue_results.send(result);
                break;
            }

            // Validate dimension to prevent heap corruption
            if (new_cv.data.n_embd != llama_model_n_embd(model)) {
                server_task_result result;
                result.id = task.id;
                result.error = true;
                result.data = json{{ "success", false },
                                   { "error", "Vector dimension mismatch" }};
                queue_results.send(result);
                break;
            }

            control_vectors.push_back(new_cv);

            cv_id = control_vectors.size() - 1;
        }

        // Auto-apply control vectors after loading
        if (!apply_control_vectors_internal()) {
            server_task_result result;
            result.id = task.id;
            result.error = true;
            result.data = json{{ "success", false }, { "error", "Failed to apply control vectors" }};
            queue_results.send(result);
            break;
        }

        server_task_result result;
        result.id = task.id;
        result.error = false;
        result.data = json{{ "success", true }, { "id", cv_id }};
        queue_results.send(result);
    } break;
    case SERVER_TASK_TYPE_UNLOAD_CONTROL_VECTOR:
    {
        // Validate that "id" field exists and is a number
        if (!task.data.contains("id") || task.data["id"].is_null() || !task.data["id"].is_number()) {
            server_task_result result;
            result.id = task.id;
            result.error = true;
            result.data = json{{ "success", false }, { "error", "Missing or invalid 'id' field" }};
            queue_results.send(result);
            break;
        }

        int id = task.data.at("id");

        if (id < 0 || id >= (int)control_vectors.size()) {
            server_task_result result;
            result.id = task.id;
            result.error = true;
            result.data = json{{ "success", false }, { "error", "Invalid control vector ID" }};
            queue_results.send(result);
            break;
        }

        // Remove the control vector from the list
        control_vectors.erase(control_vectors.begin() + id);

        // Reapply remaining control vectors
        if (!apply_control_vectors_internal()) {
            server_task_result result;
            result.id = task.id;
            result.error = true;
            result.data = json{{ "success", false }, { "error", "Failed to apply control vectors" }};
            queue_results.send(result);
            break;
        }

        server_task_result result;
        result.id = task.id;
        result.error = false;
        result.data = json{{ "success", true }};
        queue_results.send(result);
    } break;
    case SERVER_TASK_TYPE_SET_CONTROL_VECTOR:
    {
        if (!apply_control_vectors_internal()) {
            server_task_result result;
            result.id = task.id;
            result.error = true;
            result.data = json{{ "success", false }, { "error", "Failed to apply control vectors" }};
            queue_results.send(result);
            break;
        }

        server_task_result result;
        result.id = task.id;
        result.error = false;
        result.data = json{{ "success", true }};
        queue_results.send(result);
    } break;
    }
}

bool server_context::apply_control_vectors_internal() {
    llama_control_vector_data combined_cv = { -1, {} };

    // Check if we have anything to apply
    bool any_active = false;
    for (const auto& cv : control_vectors) {
        if (cv.scale != 0.0f) {
            any_active = true;
            break;
        }
    }

    if (!any_active) {
        // Clear control vectors if nothing is active
        llama_control_vector_apply(ctx, nullptr, 0, 0, 0, 0);
        return true;
    }

    // Aggregate control vectors with scaling
    for (auto& cv : control_vectors) {
        if (cv.scale == 0.0f) {
            cv.applied = false;
            continue;
        }

        if (combined_cv.n_embd == -1) {
            combined_cv.n_embd = cv.data.n_embd;
            combined_cv.data.resize(cv.data.data.size(), 0.0f);
        }

        for (size_t i = 0; i < cv.data.data.size(); i++) {
            combined_cv.data[i] += cv.data.data[i] * cv.scale;
        }
        cv.applied = true;
    }

    // Apply combined control vector
    if (combined_cv.n_embd != -1 && !combined_cv.data.empty()) {
        int32_t min_layer_start = INT32_MAX;
        int32_t max_layer_end = 0;

        for (const auto& cv : control_vectors) {
            if (cv.scale != 0.0f) {
                min_layer_start = std::min(min_layer_start, cv.layer_start);
                max_layer_end = std::max(max_layer_end, cv.layer_end);
            }
        }

        int err = llama_control_vector_apply(ctx,
                                            combined_cv.data.data(),
                                            combined_cv.data.size(),
                                            combined_cv.n_embd,
                                            min_layer_start,
                                            max_layer_end);
        return (err == 0);
    }

    return true;
}

void server_context::on_finish_multitask(const server_task_multi& multitask) {
    // all subtasks done == multitask is done
    server_task_result result;
    result.id = multitask.id;
    result.error = false;

    // collect json results into one json result
    std::vector<json> result_jsons;
    for (const auto& subres : multitask.results) {
        result_jsons.push_back(subres.data);
        result.error = result.error && subres.error;
    }
    result.data = json{
        { "results", result_jsons }
    };

    queue_results.send(result);
}

void server_context::print_tokens(const server_tokens& prompt, const server_tokens& cache, size_t start1, size_t start2, size_t length) {
    if (!server_verbose) {
        return;
    }
    if (cache.size() > start2) {
        LLAMA_LOG_INFO("cache : %s\n", cache.detokenize(ctx, true, start2, length).c_str());
    }
    if (prompt.size() > start1) {
        LLAMA_LOG_INFO("prompt: %s\n", prompt.detokenize(ctx, true, start1, length).c_str());
    }

}

void server_context::discard_n_kv_and_cache_tokens(llama_context* ctx, server_slot& slot, int32_t n_keep, int32_t n_discard) {
    auto kv_keep = slot.cache_tokens.pos_next(n_keep);
    auto kv_discard = slot.cache_tokens.pos_next(n_keep + n_discard) - kv_keep;
    auto kv_past = slot.cache_tokens.pos_next(slot.n_past);
    int32_t pos_min = llama_kv_cache_seq_pos_min(slot.ctx, slot.id);
    const auto pos_max = llama_kv_cache_seq_pos_max(slot.ctx, slot.id);
    llama_kv_cache_seq_rm(ctx, slot.id, slot.cache_tokens.pos_next(kv_keep), slot.cache_tokens.pos_next(kv_keep + kv_discard));
    llama_kv_cache_seq_add(ctx, slot.id, kv_keep + kv_discard, kv_past, -kv_discard);
    if (slot.spec) {
        common_speculative_context_shift(slot.spec, slot.id, kv_keep, kv_discard, kv_past);
    }
    slot.cache_tokens.discard_n_tokens(n_keep, n_discard);
}


inline static bool tokens_support_context_shift(const server_tokens & tokens, int32_t n_keep,
    int32_t n_discard) {
    bool can_shift = !tokens.has_mtmd;
    if (tokens.has_mtmd) {
        can_shift = true;
        if (n_keep > 0 && n_keep<= tokens.n_tokens()) {
            can_shift = tokens[n_keep - 1] != LLAMA_TOKEN_NULL;
        }
        if (n_discard + n_keep > 0 && n_discard + n_keep <= tokens.n_tokens()) {
            can_shift = can_shift && tokens[n_discard + n_keep - 1] != LLAMA_TOKEN_NULL;
        }
    }
    return can_shift;
}

inline static void adjust_n_to_support_context_shift(const server_tokens & tokens, int32_t & n_keep,
    int32_t & n_discard) {
    if (!tokens.has_mtmd) {
        return;
    }
    if (n_keep > 0 && n_keep <= tokens.n_tokens()) {
        while (tokens[n_keep - 1] == LLAMA_TOKEN_NULL) {
            n_keep--;
            if (n_keep<1 || n_keep>tokens.size()) {
                break;
            }
        }
    }
    if (n_discard + n_keep > 0 && n_discard + n_keep <= tokens.n_tokens()) {
        while (tokens[n_discard + n_keep - 1] == LLAMA_TOKEN_NULL) {
            n_discard++;
            if (n_discard + n_keep<1 || n_discard + n_keep>tokens.size()) {
                break;
            }
        }
    }

}


// convert keep first few and discard next tokens in a to b
void server_context::context_shift_find_n_tokens(llama_context* ctx, const server_tokens& a, const server_tokens& b, int32_t n_keep,
    int32_t n_discard, int32_t& n_kept, int32_t& n_discarded, bool exact) {

    common_prefix ctx_keep_prefix = a.get_common_prefix_first_n(ctx, b, n_keep, exact);
    common_prefix ctx_total_discard_prefix = a.get_common_prefix_first_n(ctx, b, n_discard + n_keep, exact);
    // only if there is enough common token
    int32_t discard_offset = ctx_total_discard_prefix.first - (n_discard + n_keep);
    int32_t keep_offset = ctx_keep_prefix.first - n_keep;
    n_kept = ctx_keep_prefix.second - keep_offset;
    n_discarded = ctx_total_discard_prefix.second - ctx_keep_prefix.second - discard_offset;
    if (n_kept < 0) {
        n_kept = n_keep;
    }
    if (n_discarded < 0) {
        n_discarded = n_discard;
    }
}

void server_context::context_shift_prompt(llama_context* ctx, server_slot& slot, bool exact) {
    int n_keep = std::max(0, slot.params.n_keep + add_bos_token);
    const int n_left = slot.n_ctx - n_keep;
    int n_discard = slot.params.n_discard ? slot.params.n_discard : (n_left / 2);
    adjust_n_to_support_context_shift(slot.prompt_tokens, n_keep, n_discard);
    if (n_discard<=0 || !tokens_support_context_shift(slot.prompt_tokens, n_keep, n_discard)) {
        return;
    }
    int n_discard_prompt = 0;
    // we still need to truncate input since we have not discarded enough tokens
    while (slot.n_prompt_tokens - slot.n_discarded_prompt >= slot.n_ctx) {
        slot.n_discarded_prompt = slot.n_discarded_prompt + n_discard;
        n_discard_prompt = n_discard_prompt + n_discard;
    }

    // Handle mistokenization between prompt and cache during context shift
    //
    int32_t n_discard_cache = n_discard_prompt;
    int32_t n_kept = n_keep;
    slot.prompt_tokens.discard_n_tokens(n_keep, slot.n_discarded_prompt - n_discard_prompt);
    if (n_discard_prompt > 0) {
        context_shift_find_n_tokens(ctx, slot.prompt_tokens, slot.cache_tokens, n_keep,
            n_discard, n_kept, n_discard_cache, exact);
    }

    int n_discard_cache_max = std::max((int32_t)slot.cache_tokens.size() - n_kept, 0);
    n_discard_cache = std::min(n_discard_cache, n_discard_cache_max);
    // discard matching tokens from cache and kv cache to avoid reprocessing the prompt
    if (n_discard_cache > 0) {
        discard_n_kv_and_cache_tokens(ctx, slot, n_kept, n_discard_cache);
    }
    // discard extra tokens from prompts
    slot.n_kept_prompt = n_keep;
    slot.prompt_tokens.discard_n_tokens(n_keep, n_discard_prompt);
    slot.n_prompt_tokens = slot.prompt_tokens.size();
}

void server_context::release_slots()
{
    for (auto& slot : slots) {
        if (slot.command == SLOT_COMMAND_RELEASE) {
            slot.state = SLOT_STATE_IDLE;
            slot.command = SLOT_COMMAND_NONE;
            slot.t_last_used = ggml_time_us();

            LOG_INFO("slot released", {
                {"id_slot",         slot.id},
                {"id_task",         slot.id_task},
                {"n_ctx",           n_ctx},
                {"n_past",          slot.n_past},
                {"n_system_tokens", system_tokens.size()},
                {"n_cache_tokens",  slot.cache_tokens.size()},
                {"truncated",       slot.truncated}
                });

            queue_tasks.notify_slot_changed();
        }
    }
}

bool server_context::slots_idle(){
        bool all_idle = true;
        for (auto& slot : slots) {
            if (slot.state != SLOT_STATE_IDLE || slot.command != SLOT_COMMAND_NONE) {
                all_idle = false;
                break;
            }
        }

        if (all_idle) {
            LOG_INFO("all slots are idle", {});
            if (system_prompt.empty() && clean_kv_cache) {
                kv_cache_clear();
            }
            all_idle = true;
        }
        return all_idle;
}

void server_context::context_shift() {
    for (server_slot& slot : slots) {
        if (slot.ga_n == 1) {
            if (slot.is_processing() && (int)system_tokens.size() + slot.n_past >= slot.n_ctx - 1) {
                if (!params_base.ctx_shift) {
                    // The context is full and cannot be shifted. Finish the request as a
                    // length stop so already generated text is kept and streaming clients
                    // receive a final response (finish_reason) followed by [DONE].
                    // Flush tokens held back by the banned_strings buffer before finishing.
                    if (!slot.token_buffer.empty()) {
                        send_token_results(slot.token_buffer, slot);
                        if (!slot.is_processing()) {
                            continue;
                        }
                    }
                    slot.truncated = true;
                    slot.stopped_limit = true;
                    slot.has_next_token = false;
                    // Release text held back as a possible stop string, like the limit stop in process_token().
                    size_t n_end = validate_utf8(slot.generated_text);
                    if (n_end < slot.generated_text.size() && slot.n_sent_text < n_end) {
                        const std::string str_test = slot.generated_text.substr(slot.n_sent_text, n_end - slot.n_sent_text);
                        const size_t stop_pos = slot.find_stopping_strings(str_test, str_test.size(), true);
                        if (stop_pos != std::string::npos) {
                            n_end = slot.n_sent_text + stop_pos;
                            slot.generated_text.erase(n_end);
                        }
                    }
                    if (slot.params.stream && slot.n_sent_text < n_end) {
                        completion_token_output tkn{};
                        tkn.tok = -1;
                        tkn.text_to_send = slot.generated_text.substr(slot.n_sent_text, n_end - slot.n_sent_text);
                        slot.n_sent_text = n_end;
                        send_partial_response(slot, tkn);
                    }
                    send_final_response(slot);
                    release_slot_after_final_response(slot);
                    continue;
                }
                // Shift context
                int n_keep = slot.params.n_keep < 0 ? slot.prompt_tokens.size() : slot.params.n_keep;
                if (add_bos_token) {
                    n_keep += 1;
                }
                n_keep = std::min(slot.n_ctx - 4, n_keep);

                const int32_t n_left = (int)system_tokens.size() + slot.n_past - n_keep;
                int32_t n_discard = slot.params.n_discard ? slot.params.n_discard : (n_left / 2);
                int32_t n_kept;
                int32_t n_discard_cache;
                adjust_n_to_support_context_shift(slot.cache_tokens, n_keep, n_discard);
                if (n_discard > 0 && tokens_support_context_shift(slot.cache_tokens, n_keep, n_discard)) {
                    context_shift_find_n_tokens(ctx, slot.prompt_tokens, slot.cache_tokens, n_keep,
                        n_discard, n_kept, n_discard_cache);
                    LOG_INFO("slot context shift", {
                                         {"id_slot",         slot.id},
                                         {"id_task",         slot.id_task},
                                         {"n_keep",          n_keep},
                                         {"n_left",          n_left},
                                         {"n_discard",       n_discard},
                                         {"n_ctx",           n_ctx},
                                         {"n_past",          slot.n_past},
                                         {"n_system_tokens", system_tokens.size()},
                                         {"n_cache_tokens",  slot.cache_tokens.size()}
                        });
                    slot.n_discarded_prompt = slot.n_discarded_prompt + n_discard;
                    slot.n_kept_prompt = n_keep;
                    discard_n_kv_and_cache_tokens(ctx, slot, n_kept, n_discard_cache);
                    slot.n_past -= n_discard_cache;
                    slot.truncated = true;
                }

            }
        }
    }
}

void server_context::add_sampled_tokens() {
    for (auto& slot : slots) {
        slot.released = false;
        if (slot.state == SLOT_STATE_IDLE) {
            continue;
        }
        if (slot.lora != lora_batch) {
            continue;
        }
        slot.spec_target_only = false;

        // generate draft tokens in speculative decoding mode
        // TODO: rework to have a single draft llama_context shared across all slots [TAG_SERVER_SPEC_REWORK]
        //       perform the speculative drafting for all sequences at the same time in a single batch
        const int n_draft_max_pre = slot.get_n_draft_max();
        if (n_draft_max_pre > 0) {
            if (mctx && !server_speculative_multimodal_supported(slot.params.speculative)) {
                GGML_ABORT("not supported by multimodal");
            }

            static const llama_tokens empty_prompt;
            // DFlash/DSpark drafts ignore the text stream, so skip it when mtmd is loaded
            const llama_tokens & cached_text_tokens = slot.params.speculative.has_dflash_family_stage()
                ? empty_prompt
                : slot.uses_mtp() && !slot.params.speculative.has_composite_stage_chain()
                    ? empty_prompt
                    : slot.cache_tokens.get_text_tokens_for_spec(spec_text_scratch);

            auto & params_spec = slot.params.speculative;
            const llama_pos draft_base_pos = slot.uses_mtp() ? (llama_pos)system_tokens.size() + slot.cache_tokens.pos_next() : -1;
            common_speculative_draft_result draft_result = common_speculative_draft_ex(
                slot.spec,
                ctx,
                params_spec,
                cached_text_tokens,
                slot.sampled,
                draft_base_pos,
                slot.id,
                &slot.sparams);
            llama_tokens & draft = draft_result.tokens;
            auto & proposal_dists = draft_result.proposal_dists;
            slot.spec_target_only = draft_result.target_only;

            const int n_draft_max = slot.get_n_draft_max();

            if (draft.size() > (size_t)n_draft_max) {
                if (slot.params.speculative.autotune) {
                    // expected near end-of-response when autotune shrinks n_max
                    SLT_DBG(slot, "draft size %d exceeds max %d, truncating\n", (int)draft.size(), n_draft_max);
                } else {
                    SLT_WRN(slot, "draft size %d exceeds max %d, truncating\n", (int)draft.size(), n_draft_max);
                }
                draft.resize(n_draft_max);
                if (!proposal_dists.empty()) {
                    proposal_dists.resize(n_draft_max);
                }
            }

            if (!proposal_dists.empty() && proposal_dists.size() != draft.size()) {
                SLT_WRN(slot, "discarding mismatched DFlash2 proposal distributions (%d != %d)\n",
                        (int) proposal_dists.size(), (int) draft.size());
                proposal_dists.clear();
            }

            // add the sampled token to the batch
            slot.i_batch_dft.push_back(batch.n_tokens);
            common_batch_add(batch, slot.sampled, (llama_pos)system_tokens.size() + slot.cache_tokens.pos_next(), { slot.id }, true);
            slot.cache_tokens.push_back(slot.sampled);

            const int min_usable_draft = slot.params.speculative.get_min_usable_stage_n_min();
            if (!slot.spec_target_only && min_usable_draft > (int)draft.size()) {
                SLT_DBG(slot, "ignoring small draft: %d < %d\n", (int)draft.size(), min_usable_draft);
                // fallback to normal decoding
                slot.i_batch = slot.i_batch_dft[0];
                slot.drafted.clear();
                slot.draft_proposal_dists.clear();
                slot.i_batch_dft.clear();
            } else {
                if (slot.spec_target_only) {
                    SLT_DBG(slot, "%s\n", "selected DFlash target-only arm: root-only target batch");
                }
                // keep track of total number of drafted tokens tested
                slot.n_draft_total += draft.size();
                if (slot.n_draft_by_depth.size() < draft.size()) {
                    slot.n_draft_by_depth.resize(draft.size(), 0);
                }
                for (size_t i = 0; i < draft.size(); ++i) {
                    slot.n_draft_by_depth[i]++;
                }

                // add all drafted tokens to the batch
                for (size_t i = 0; i < draft.size(); i++) {
                    slot.i_batch_dft.push_back(batch.n_tokens);
                    common_batch_add(batch, draft[i], (llama_pos)system_tokens.size() + slot.cache_tokens.pos_next(), { slot.id }, true);
                    slot.cache_tokens.push_back(draft[i]);
                }
                slot.drafted = std::move(draft);
                slot.draft_proposal_dists = std::move(proposal_dists);
            }
        }
        else {
            // no speculative decoding
            slot.i_batch = batch.n_tokens;

            common_batch_add(batch, slot.sampled, (llama_pos)system_tokens.size() + slot.cache_tokens.pos_next(), { slot.id }, true);

            slot.cache_tokens.push_back(slot.sampled);

            SLT_DBG(slot, "slot decode token, n_ctx = %d, n_tokens = %d, truncated = %d\n",
                (int)slot.n_ctx, (int)slot.cache_tokens.size(), (int)slot.truncated);
        }
        slot.n_past = slot.cache_tokens.n_tokens();
    }
}

// Verifies that a restored checkpoint reaches the expected cache position.
// Logs via SLT_ERR with an optional label prefix (e.g. "DSV4 ").
// Returns true if the position matches.
static bool verify_restored_checkpoint(
    const server_prompt_checkpoint & ckpt,
    server_slot & slot,
    const char * label)
{
    const llama_pos check_pos = llama_kv_cache_seq_pos_max(slot.ctx, slot.id);
    if (check_pos != ckpt.pos_max) {
        SLT_ERR(slot, "%srestore position mismatch: cache pos_max=%d != checkpoint pos_max=%d — state corrupted\n",
            label, check_pos, ckpt.pos_max);
        return false;
    }
    return true;
}

void server_context::create_checkpoint_at_interval(server_slot & slot) {
    if (!this->params_base.do_checkpoint) {
        return;
    }
    if (this->params_base.ctx_checkpoints_interval <= 0) {
        return;
    }
    // a token is given the next position of cache_tokens when it is cached (after the system prompt's,
    // if there is one), so the cache holds no position past pos_last: while pos_last is short of the
    // next checkpoint none can be due, and the scan of the cache is skipped
    const llama_pos pos_last = (llama_pos)system_tokens.size() + slot.cache_tokens.pos_next() - 1;
    if (pos_last < slot.checkpoint_pos + this->params_base.ctx_checkpoints_interval) {
        return;
    }
    auto pos = llama_kv_cache_seq_pos_max(slot.ctx, slot.id);
    if (slot.checkpoint_pos + this->params_base.ctx_checkpoints_interval <= pos) {
        create_checkpoint(slot);
    }
}

void server_context::apply_checkpoint(server_slot & slot) {
    // absolute KV vs relative cache_tokens positions
    const llama_pos pos_base = (llama_pos) system_tokens.size();
    llama_pos pos_next = pos_base + slot.cache_tokens.pos_next(slot.n_past);
    const bool has_new_tokens = (slot.n_past < slot.prompt_tokens.size());
    const auto pos_min_thold = std::max(0, pos_next - (has_new_tokens ? 0 : 1) - llama_kv_cache_n_swa(ctx));
    const bool is_openpangu = llama_model_is_openpangu(model);
    if (slot.n_past > 0 && slot.n_past < slot.cache_tokens.n_tokens()) {
        int32_t pos_min = llama_kv_cache_seq_pos_min(slot.ctx, slot.id);
        if (pos_min >= pos_min_thold) {
            SLT_WRN(slot, "n_past = %d, slot.prompt.tokens.size() = %d, seq_id = %d, pos_min = %d\n", slot.n_past, (int)slot.cache_tokens.size(), slot.id, pos_min);
            // drop checkpoints containing the rewritten token
            for (auto ck = slot.server_cached_prompt.checkpoints.begin(); ck != slot.server_cached_prompt.checkpoints.end();) {
                bool drop = ck->pos_max >= pos_next || !(ck->pos_min < pos_min_thold || ck->pos_min == 0);
                if (!drop && llama_model_has_recurrent(model)) {
                    // Recurrent state cannot be rewound: keep checkpoints that match
                    // the reused prefix, ignoring whitespace-only differences.
                    const llama_pos pos_c = std::min(pos_next, std::max(ck->pos_min + 1, ck->pos_max + 1));
                    const int32_t n_c = slot.cache_tokens.size_up_to_pos(std::max<llama_pos>(0, pos_c - pos_base));
                    const auto pfx = slot.cache_tokens.get_common_prefix_first_n(ctx, slot.prompt_tokens, n_c, false);
                    drop = (int32_t) pfx.first != n_c;
                }
                if (drop) {
                    SLT_WRN(slot, "dropping invalid context checkpoint (pos_min = %d, pos_max = %d)\n", ck->pos_min, ck->pos_max);
                    ck = drop_checkpoint_entry(slot.server_cached_prompt.checkpoints, ck);
                } else {
                    ++ck;
                }
            }

            const auto it = std::find_if(
                slot.server_cached_prompt.checkpoints.rbegin(),
                slot.server_cached_prompt.checkpoints.rend(),
                [&](const auto & cur) {
                    // keep the last cell inside the common prefix
                    return cur.pos_max < pos_next && (cur.pos_min < pos_min_thold || cur.pos_min == 0);
                }
            );

            bool do_reset = it == slot.server_cached_prompt.checkpoints.rend();

            if (!do_reset && it->data.empty()) {
                // spilled entry: reload from disk, else fall back to full reprocessing
                const int64_t t_load = ggml_time_us();
                if (!load_spilled_checkpoint(*it)) {
                    do_reset = true;
                } else {
                    SLT_WRN(slot, "restored context checkpoint from spill disk took %.2f ms (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ")\n",
                        (ggml_time_us() - t_load) / 1000.0, it->pos_min, it->pos_max, it->n_tokens);
                }
            }

            if (!do_reset) {
                // OpenPangu needs the rewind; other caches replace the sequence
                const int64_t t_start = ggml_time_us();
                const size_t checkpoint_size = it->data.size();
                const bool rewound = !is_openpangu ||
                    llama_kv_cache_seq_rm(slot.ctx, slot.id, it->pos_max + 1, -1);
                const size_t n = rewound
                    ? llama_state_seq_set_data(ctx, it->data.data(), checkpoint_size, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)
                    : 0;

                if (!rewound) {
                    SLT_ERR(slot, "checkpoint rewind to %d was refused; reprocessing from scratch\n", it->pos_max + 1);
                    do_reset = true;
                } else if (n != checkpoint_size) {
                    SLT_ERR(slot, "failed to restore context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n", it->pos_min, it->pos_max, it->n_tokens, (float)checkpoint_size / 1024 / 1024);
                    do_reset = true;
                    //printf("[DEBUG] `do_reset` was set to `true` after failing to restore a checkpoint");
                } else if (!verify_restored_checkpoint(*it, slot, "")) {
                    do_reset = true;
                }

                if (!do_reset) {
                    // continue after the last checkpoint token
                    pos_next = std::min(pos_next, it->pos_max + 1);
                    slot.n_past = slot.cache_tokens.size_up_to_pos(std::max<llama_pos>(0, pos_next - pos_base));
                    const bool exact_prefix = !llama_model_has_recurrent(model);
                    auto prefix = slot.cache_tokens.get_common_prefix_first_n(ctx, slot.prompt_tokens, slot.n_past, exact_prefix);
                    slot.n_past_prompt = prefix.second;

                    if ((int32_t) prefix.first != slot.n_past) {
                        if (llama_model_has_recurrent(model)) {
                            SLT_ERR(slot, "checkpoint boundary mismatch (n_past = %d, matched = %d); reprocessing from scratch\n",
                                slot.n_past, (int) prefix.first);
                            do_reset = true;
                        } else {
                            SLT_WRN(slot, "checkpoint boundary mismatch, rewinding n_past from %d to %d\n",
                                slot.n_past, (int) prefix.first);
                            slot.n_past = (int32_t) prefix.first;
                            pos_next = pos_base + slot.cache_tokens.pos_next(slot.n_past);
                            // last cached position
                            slot.checkpoint_pos = pos_next > 0 ? pos_next - 1 : -1;
                        }
                    } else {
                        slot.checkpoint_pos = it->pos_max;
                        pos_next = pos_base + slot.cache_tokens.pos_next(slot.n_past);

                        SLT_WRN(slot, "restored context checkpoint took  %.2f ms (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", n_past = %d, size = %.3f MiB)\n", (ggml_time_us() - t_start) / 1000.0, it->pos_min, it->pos_max, it->n_tokens, slot.n_past, (float)checkpoint_size / 1024 / 1024);
                    }
                }
            }

            if (do_reset) {
                if (is_openpangu) {
                    common_speculative_clear_sequence_kv(slot.spec, ctx, slot.id);
                }
                clear_checkpoints_and_spill(slot.server_cached_prompt.checkpoints);
                slot.checkpoint_pos = -1;
                SLT_WRN(slot, "forcing full prompt re-processing due to lack of cache data.%s\n","");
                slot.n_past = 0;
                slot.n_past_prompt = 0;
                slot.n_past_se = 0;
                slot.ga_i = 0;
                slot.cache_tokens.keep_first(0);
                pos_next = 0;
                common_sampler_reset(slot.ctx_sampling);
            }
        }
    }

    {
        // Never spill invalidated checkpoints.
        for (auto it = slot.server_cached_prompt.checkpoints.begin(); it != slot.server_cached_prompt.checkpoints.end();) {
            if (it->pos_max >= pos_next) {
                SLT_WRN(slot, "dropping invalidated context checkpoint (pos_min = %d, pos_max = %d)\n", it->pos_min, it->pos_max);
                it = drop_checkpoint_entry(slot.server_cached_prompt.checkpoints, it);
            } else {
                ++it;
            }
        }
    }
}

static std::vector<std::list<server_prompt_checkpoint>::iterator> eviction_candidates(
        std::list<server_prompt_checkpoint> & ckpts, bool resident_only, bool keep_prompt_end) {
    std::vector<std::list<server_prompt_checkpoint>::iterator> candidates;
    candidates.reserve(ckpts.size());
    for (auto it = ckpts.begin(); it != ckpts.end(); ++it) {
        if (resident_only && it->data.empty()) {
            continue;
        }
        if (keep_prompt_end && (it->prompt_end || it->is_lcp_root)) {
            continue;
        }
        candidates.push_back(it);
    }
    return candidates;
}

static std::list<server_prompt_checkpoint>::iterator evict_checkpoint_by_variance(
        std::list<server_prompt_checkpoint> & ckpts, bool resident_only, bool keep_prompt_end) {
    auto candidates = eviction_candidates(ckpts, resident_only, keep_prompt_end);
    if (candidates.empty()) {
        return ckpts.end();
    }
    if (candidates.size() < 3) {
        return candidates.front();
    } else if (candidates.size() == 3) {
        return candidates[1];
    }
    std::vector<int64_t> tokens;
    tokens.reserve(candidates.size());
    size_t pinned = candidates.size();
    for (size_t i = 0; i < candidates.size(); ++i) {
        if (candidates[i]->prompt_end) {
            pinned = i;
        }
        tokens.push_back(int64_t(candidates[i]->pos_max));
    }
    // Remove the checkpoint that makes the distribution most even after removal.
    // For each interior checkpoint, compute the variance of gaps that would result
    // if it were removed. Pick the one with the lowest variance (most uniform spacing).
    size_t best_idx = 1;
    const size_t n = tokens.size();
    const size_t start = 1;     // never remove the first
    const size_t end = n - 1; // never remove the last
    double max_pos =  tokens[n - 1];
    // To avoid doing double for loop to calculate variance,
    // We only need to find the one with the min product of two consecutive gaps.
    // Why:
    // Gap between checkpoints: x1, x2, .., x_n-1.
    // The average is constant because first and last checkpoint is never removed
    // Variance of the gap after removing i_th checkpoint is:
    // x1^2+..+(x_n-1)^2+2*x_i*x_(i+1) - average^2
    // Find the minimum variance is finding min { x_i*x_(i+1) }
    double best_variance = INFINITY;
    for (size_t i = start; i < end; i++) {
        if (i == pinned) {
            continue;
        }
        double diff = tokens[i] - tokens[i - 1];
        double diff2 = tokens[i + 1] - tokens[i];
        double variance = diff  * (diff2 / max_pos);
        if (variance < best_variance) {
            best_variance = variance;
            best_idx = i;
        }
    }
    return candidates[best_idx];
}

// avoid evicting prompt-end if possible
static std::list<server_prompt_checkpoint>::iterator select_checkpoint_victim(
        std::list<server_prompt_checkpoint> & ckpts, bool use_variance, bool resident_only) {
    auto pick = [&](bool keep_prompt_end) {
        if (use_variance) {
            return evict_checkpoint_by_variance(ckpts, resident_only, keep_prompt_end);
        }
        for (auto it = ckpts.begin(); it != ckpts.end(); ++it) {
            if (resident_only && it->data.empty()) {
                continue;
            }
            if (keep_prompt_end && (it->prompt_end || it->is_lcp_root)) {
                continue;
            }
            return it;
        }
        // Fallback when all checkpoints are protected: evict the newest non-root entry
        // or newest secondary root, preserving the primary root at ckpts.begin()
        if (!keep_prompt_end) {
            for (auto it = ckpts.rbegin(); it != ckpts.rend(); ++it) {
                if (resident_only && it->data.empty()) {
                    continue;
                }
                if (!it->is_lcp_root) {
                    return std::prev(it.base());
                }
            }
            for (auto it = ckpts.rbegin(); it != ckpts.rend(); ++it) {
                if (resident_only && it->data.empty()) {
                    continue;
                }
                return std::prev(it.base());
            }
        }
        return ckpts.end();
    };
    auto it = pick(true);
    return it == ckpts.end() ? pick(false) : it;
}

static size_t count_resident_ckpts(const std::list<server_prompt_checkpoint> & ckpts) {
    size_t n = 0;
    for (const auto & c : ckpts) {
        if (!c.data.empty()) {
            n++;
        }
    }
    return n;
}

// spill residents only; keep disk entries until total cap
static void enforce_checkpoint_memory(server_slot & slot, int cap_total, int ram_live,
        const std::string & dir, common_checkpoint_eviction eviction) {
    auto & ckpts = slot.server_cached_prompt.checkpoints;
    const bool is_lcp = eviction == COMMON_CHECKPOINT_EVICTION_LCP;
    const bool use_variance = eviction == COMMON_CHECKPOINT_EVICTION_VARIANCE ||
                              (is_lcp && cap_total >= 4);
    if (!dir.empty() && ram_live >= 0) {
        while ((int) count_resident_ckpts(ckpts) > ram_live) {
            auto it = select_checkpoint_victim(ckpts, use_variance, true);
            if (it == ckpts.end()) {
                break; // every entry is already on disk
            }
            spill_checkpoint(slot.id, *it, dir);
            if (!it->data.empty()) {
                break; // spill write failed; do not loop on the same entry
            }
        }
    }
    while ((int) ckpts.size() > cap_total && cap_total >= 0 && !ckpts.empty()) {
        auto it = select_checkpoint_victim(ckpts, use_variance, false);
        if (it == ckpts.end()) {
            break;
        }
        drop_checkpoint_entry(ckpts, it);
    }
}

bool server_context::create_checkpoint(server_slot & slot, bool prompt_end) {
    bool do_checkpoint = !slot.image_just_processed;
    int32_t pos_min = llama_kv_cache_seq_pos_min(slot.ctx, slot.id);
    const auto pos_max = llama_kv_cache_seq_pos_max(slot.ctx, slot.id);

    // no need for empty or small checkpoints
    do_checkpoint = do_checkpoint && (pos_min >= 0 && slot.cache_tokens.n_tokens() >= 64);

    // no need to create checkpoints that are too close together
    do_checkpoint = do_checkpoint && (slot.server_cached_prompt.checkpoints.empty() || slot.cache_tokens.n_tokens() > slot.server_cached_prompt.checkpoints.back().n_tokens);

    if (do_checkpoint) {
        const int64_t t_start = ggml_time_us();
        const bool is_lcp = params_base.ctx_checkpoint_eviction == COMMON_CHECKPOINT_EVICTION_LCP;
        const bool mark_lcp_root = is_lcp && slot.do_checkpoint_lcp;
        const size_t effective_cap = (size_t)params_base.ctx_checkpoints_n;
        // with 2 checkpoints a root and a prompt end fill the list
        if (is_lcp && !prompt_end && slot.server_cached_prompt.checkpoints.size() >= effective_cap &&
            slot.server_cached_prompt.checkpoints.back().prompt_end &&
            (effective_cap == 2 || slot.cache_tokens.n_tokens() - slot.server_cached_prompt.checkpoints.back().n_tokens < params_base.ctx_checkpoints_interval)) {
            slot.checkpoint_pos = pos_max;
            return false;
        }
        if (prompt_end) {
            // Under lcp with cap >= 4, keep the previous prompt_end (pre-<reasoning>) alongside the new one
            // so stripping <reasoning> blocks on the next turn still hits a valid checkpoint.
            size_t keep_prev = (is_lcp && effective_cap >= 4) ? 1 : 0;
            for (auto rit = slot.server_cached_prompt.checkpoints.rbegin(); rit != slot.server_cached_prompt.checkpoints.rend(); ++rit) {
                if (rit->prompt_end) {
                    if (keep_prev > 0) {
                        keep_prev--;
                    } else {
                        rit->prompt_end = false;
                    }
                }
            }
        }
        while (slot.server_cached_prompt.checkpoints.size() >= effective_cap) {
            auto & ckpts = slot.server_cached_prompt.checkpoints;
            auto it = ckpts.end();
            if (is_lcp) {
                // an unprotected entry first; a gap may grow with its distance from the end of the cache
                auto it_root = ckpts.begin();
                float score_min = INFINITY;
                llama_pos d_min = INT32_MAX;
                llama_pos pos_prev = -1;
                for (auto cur = ckpts.begin(); cur != ckpts.end(); pos_prev = cur->pos_max, ++cur) {
                    const llama_pos d = cur->pos_max - pos_prev;
                    if (cur->is_lcp_root && d < d_min) {
                        d_min = d;
                        it_root = cur;
                    }
                    if (cur->prompt_end || cur->is_lcp_root) {
                        continue;
                    }
                    const auto next = std::next(cur);
                    const llama_pos pos_after = next == ckpts.end() ? pos_max : next->pos_max;
                    const float score = d * std::log((float)std::max(2, pos_max - cur->pos_max) / std::max(1, pos_max - pos_after));
                    if (score < score_min) {
                        score_min = score;
                        it = cur;
                    }
                }
                if (it == ckpts.end()) {
                    it = it_root;
                }
            } else {
                it = select_checkpoint_victim(ckpts, params_base.ctx_checkpoint_eviction == COMMON_CHECKPOINT_EVICTION_VARIANCE, false);
            }
            if (it == slot.server_cached_prompt.checkpoints.end()) {
                break;
            }
            const auto & cur = *it;
            SLT_WRN(slot, "erasing old context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                cur.pos_min, cur.pos_max, cur.n_tokens, (float)cur.data.size() / 1024 / 1024);
            drop_checkpoint_entry(slot.server_cached_prompt.checkpoints, it);
        }

        auto & cur = slot.server_cached_prompt.checkpoints.emplace_back();
        server_prompt_checkpoint_update(cur, ctx, slot.id, slot.cache_tokens.n_tokens(), pos_min, pos_max);
        cur.prompt_end = prompt_end;
        cur.is_lcp_root = mark_lcp_root;
        slot.checkpoint_pos = pos_max;

        SLT_WRN(slot, "created context checkpoint %d of %d (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB, took %.2f ms)\n",
            (int)slot.server_cached_prompt.checkpoints.size(), (int)effective_cap, cur.pos_min, cur.pos_max, cur.n_tokens, (float)cur.data.size() / 1024 / 1024,
            (ggml_time_us() - t_start) / 1000.0);
        enforce_checkpoint_memory(slot, (int)effective_cap,
            params_base.ctx_checkpoint_ram_live, params_base.ctx_checkpoint_spill_dir,
            params_base.ctx_checkpoint_eviction);
    }
    return do_checkpoint;
}

// a message with another role leaves the prompt in the role header, before the content
static const int32_t n_role_header = 8;

static int32_t last_message_start(const server_slot & slot) {
    int32_t n_bytes = slot.params.n_last_content;
    for (int32_t i = slot.n_prompt_tokens - 1; n_bytes > 0 && i >= 64; --i) {
        if (slot.prompt_tokens[i] == LLAMA_TOKEN_NULL) {
            break;
        }
        n_bytes -= (int32_t)common_token_to_piece(slot.ctx, slot.prompt_tokens[i], true).size();
        if (n_bytes <= 0) {
            for (int32_t k = 0; k < n_role_header && i > 64 && slot.prompt_tokens[i - 2] != LLAMA_TOKEN_NULL; ++k) {
                --i;
            }
            return i;
        }
    }
    return -1;
}

void server_context::batch_pending_prompt(const int32_t n_ubatch, const int32_t n_batch,  int32_t & batch_type) {
    if (params_base.cont_batching || batch.n_tokens == 0) {
        for (auto& slot : slots) {
            slot.prompt_batch_i0 = -1;
            slot.prompt_batch_i1 = -1;

            // this slot still has a prompt to be processed
            if (slot.state == SLOT_STATE_IDLE && slot.command == SLOT_COMMAND_LOAD_PROMPT && slot.lora == lora_batch) {
                auto& prompt_tokens = slot.prompt_tokens;

                // Pooled embeddings are computed per ubatch, so a prompt must not be split between two of them:
                // if it does not fit in what is left of the current one, it waits for the next batch.
                if (slot.embedding && batch.n_tokens > 0 && batch.n_tokens + (int32_t) prompt_tokens.size() > n_ubatch) {
                    continue;
                }

                // we haven't tokenized the prompt yet - do it now:
                if (prompt_tokens.empty() || slot.n_prompt_tokens == 0) {
                    LOG_VERBOSE("tokenizing prompt", {
                        {"id_slot", slot.id},
                        {"id_task", slot.id_task}
                        });

                    slot.t_start_process_prompt = ggml_time_us();
                    slot.t_start_generation = 0;

                    if (slot.infill) {
                        const bool add_bos = llama_should_add_bos_token(model);
                        bool suff_rm_leading_spc = true;
                        if (params_base.input_suffix.find_first_of(' ') == 0 && params_base.input_suffix.size() > 1) {
                            params_base.input_suffix.erase(0, 1);
                            suff_rm_leading_spc = false;
                        }

                        auto prefix_tokens = tokenize(slot.params.input_prefix, false);
                        auto suffix_tokens = tokenize(slot.params.input_suffix, false);

                        const int space_token = 29871; // TODO: this should not be hardcoded
                        if (suff_rm_leading_spc && !suffix_tokens.empty() && suffix_tokens[0] == space_token) {
                            suffix_tokens.erase(suffix_tokens.begin());
                        }

                        prefix_tokens.insert(prefix_tokens.begin(), llama_token_prefix(model));
                        suffix_tokens.insert(suffix_tokens.begin(), llama_token_suffix(model));

                        auto embd_inp = params_base.spm_infill ? suffix_tokens : prefix_tokens;
                        auto embd_end = params_base.spm_infill ? prefix_tokens : suffix_tokens;
                        if (add_bos) {
                            embd_inp.insert(embd_inp.begin(), llama_token_bos(model));
                        }
                        embd_inp.insert(embd_inp.end(), embd_end.begin(), embd_end.end());

                        const llama_token middle_token = llama_token_middle(model);
                        if (middle_token >= 0) {
                            embd_inp.push_back(middle_token);
                        }

                        prompt_tokens = server_tokens(embd_inp, false);
                    }
                    else {
                        // prompt_tokens = tokenize(slot.prompt, system_prompt.empty()); // add BOS if there isn't system prompt
                    }

                    slot.n_past = 0;
                    slot.n_prompt_tokens = prompt_tokens.size();

                    LOG_VERBOSE("prompt tokenized", {
                        {"id_slot",         slot.id},
                        {"id_task",         slot.id_task},
                        {"n_ctx",           slot.n_ctx},
                        {"n_keep",          slot.params.n_keep},
                        {"n_prompt_tokens", slot.n_prompt_tokens},
                        {"prompt_tokens", prompt_tokens.detokenize(ctx, true)},
                        });

                    if (params_base.verbose_prompt && !server_verbose) {
                        LOG_INFO("prompt", {
                            {"id_slot",         slot.id},
                            {"id_task",         slot.id_task},
                            {"n_prompt_tokens", slot.n_prompt_tokens},
                            {"prompt_tokens", prompt_tokens.detokenize(ctx, true)},
                            });
                    }

                    // empty prompt passed -> release the slot and send empty response
                    if (prompt_tokens.empty()) {
                        LOG_INFO("empty prompt - releasing slot", {
                            {"id_slot", slot.id},
                            {"id_task", slot.id_task}
                            });

                        send_final_response(slot);
                        slot.release();
                        slot.print_timings();
                        continue;
                    }

                    if (slot.embedding) {
                        // this prompt is too large to process - discard it
                        if (slot.n_prompt_tokens > n_ubatch) {
                            slot.release();
                            send_error(slot, "input is too large to process. increase the physical batch size", ERROR_TYPE_SERVER);
                            continue;
                        }
                    }
                    else {
                        // if input prompt is too big, truncate it (if group attention self-extend is disabled)
                        // context shift for prompt processing
                        if (slot.ga_n == 1 && slot.n_prompt_tokens >= slot.n_ctx) {
                            if (!params_base.ctx_shift) {
                                send_error(slot,
                                        string_format("request (%d tokens) exceeds the available context size (%d tokens), try increasing it",
                                            slot.n_prompt_tokens, slot.n_ctx),
                                        ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                                slot.release();
                                continue;
                            }
                            context_shift_prompt(ctx, slot);
                            slot.truncated = true;
                            LOG_VERBOSE("input truncated", {
                                {"id_slot",         slot.id},
                                {"id_task",         slot.id_task},
                                {"n_ctx",           slot.n_ctx},
                                {"n_keep",          slot.params.n_keep},
                                {"n_left",          slot.n_ctx - slot.params.n_keep},
                                {"n_prompt_tokens", slot.n_prompt_tokens},
                                {"prompt_tokens",   prompt_tokens.detokenize(ctx, true)},
                                });

                            GGML_ASSERT(slot.n_prompt_tokens < slot.n_ctx);

#ifndef NDEBUG
                            // debug
                            common_prefix prefix = slot.cache_tokens.get_common_prefix(ctx, prompt_tokens, false);
                            int32_t back = 1;
                            if (slot.cache_tokens.size() && slot.cache_tokens.size() > prefix.first + 20
                                && prefix.second >= back && prefix.first >= back) {
                                LLAMA_LOG_INFO("After context shift :\n");
                                print_tokens(slot.prompt_tokens, slot.cache_tokens, prefix.second - back, prefix.first - back, 50);
                            }
#endif
                        }
                        else {
                            slot.n_discarded_prompt = 0;
                        }
                        common_sampler_reset(slot.ctx_sampling);

                        if (!slot.params.cache_prompt) {
                            slot.n_past_se = 0;
                            slot.ga_i = 0;
                        }
                        else {
                            GGML_ASSERT(slot.ga_n == 1);

                            // reuse any previously computed tokens that are common with the new prompt
                            common_prefix prefix = slot.cache_tokens.get_common_prefix(ctx, prompt_tokens);
                            LLAMA_LOG_INFO("======== Cache: cache_size = %d, n_past =  %d, n_past_prompt = %d\n", (int32_t)slot.cache_tokens.size(),  (int32_t)prefix.first, (int32_t)prefix.second);
                            int32_t size_threshold = 20;
                            slot.n_past = prefix.first;
                            slot.n_past_prompt = prefix.second;
                            slot.n_past_lcp = (params_base.ctx_checkpoint_eviction == COMMON_CHECKPOINT_EVICTION_LCP &&
                                               slot.n_past_prompt >= 64 && slot.n_past_prompt < slot.n_prompt_tokens)
                                ? slot.n_past_prompt : -1;
                            if (!llama_model_supports_partial_kv_reuse(model) &&
                                slot.n_past < (int32_t) slot.cache_tokens.size()) {
                                // the cache diverges from the new prompt mid-sequence; this
                                // model can only extend or reset a cached sequence (per-position
                                // side state past the divergence point is already lost)
                                LLAMA_LOG_INFO("%s: cached sequence diverges at %d/%d and this model does not support partial KV reuse - reprocessing from scratch\n",
                                        __func__, (int) slot.n_past, (int) slot.cache_tokens.size());
                                slot.n_past = 0;
                                slot.n_past_prompt = 0;
                            }

                            if (slot.n_past > 0 && slot.spec != nullptr &&
                                common_speculative_mtp_requires_fresh_warmup(slot.spec)) {
                                // the request drafts with more MTP heads than the cached
                                // prefix was warmed with; deeper-head cache rows for the
                                // reused span were never written
                                LLAMA_LOG_INFO("%s: request drafts with more MTP heads than the cached prefix was warmed with - reprocessing from scratch\n",
                                        __func__);
                                slot.n_past = 0;
                                slot.n_past_prompt = 0;
                            }

                            if ((slot.n_past + size_threshold < slot.cache_tokens.size()))
                            {
                                int32_t back = 4;
                                if (prefix.second >= back && prefix.first >= back) {
                                    print_tokens(slot.prompt_tokens, slot.cache_tokens, prefix.second - back, prefix.first - back, 30);
                                }
                            }

                            // push the prompt into the sampling context (do not apply grammar)
                            for (int i = 0; i < slot.n_past; ++i) {
                                common_sampler_accept(slot.ctx_sampling, ctx, slot.cache_tokens[i], false);
                            }
                        }
                    }
                    if (slot.n_past_prompt == slot.n_prompt_tokens && slot.n_past_prompt > 0) {
                        // we have to evaluate at least 1 token to generate logits.
                        LOG_INFO("we have to evaluate at least 1 token to generate logits", {
                            { "id_slot", slot.id },
                            { "id_task", slot.id_task }
                            });

                        slot.n_past_prompt--;
                        slot.n_past--;
                        if (slot.n_buffer != 0 && params_base.can_ban_phrases && llama_model_has_recurrent(llama_get_model(slot.ctx))) {
                            //banned strings need to evaluate at p-2 and save checkpoint at p-1
                            if (slot.n_past_prompt > 0 && slot.n_past > 0) {
                                slot.n_past_prompt--;
                                slot.n_past--;
                            }
                        }
                        if (slot.ga_i > 0) {
                            slot.n_past_se--;
                        }
                    }
                    apply_checkpoint(slot);
                    const auto & ckpts = slot.server_cached_prompt.checkpoints;
                    if (!ckpts.empty() && ckpts.back().is_lcp_root && ckpts.back().n_tokens == slot.n_past &&
                        slot.n_past_lcp - slot.n_past_prompt <= n_role_header) {
                        slot.n_past_lcp = -1;
                    }
                    if (params_base.ctx_checkpoint_eviction == COMMON_CHECKPOINT_EVICTION_LCP && params_base.do_checkpoint &&
                        slot.params.cache_prompt && slot.n_past_prompt == 0) {
                        slot.n_past_msg = last_message_start(slot);
                    }
                    slot.n_prompt_tokens_cache = slot.n_past_prompt;
                    slot.n_prompt_tokens_processed = 0;
                }

                if (slot.embedding) {
                    // cannot fit the prompt in the current batch - will try next iter
                    if (batch.n_tokens + slot.n_prompt_tokens > n_batch) {
                        continue;
                    }
                }

                // check that we are in the right batch_type, if not defer the slot
                bool slot_type = slot.embedding ? 1 : 0;
                if (batch_type == -1) {
                    batch_type = slot_type;
                }
                else if (batch_type != slot_type) {
                    continue;
                }

                // keep only the common part
                // remove the non-common part from the cache
                if (slot.n_past < 0)
                {
                    slot.n_past = 0;
                }
                slot.cache_tokens.keep_first(slot.n_past);
                int p0 = (int)system_tokens.size() + slot.n_past;
                p0 = system_tokens.size() + slot.cache_tokens.pos_next();
                const bool trimmed = common_speculative_trim_sequence(slot.spec, ctx, slot.id, p0);
                if (!trimmed) {
                    // could not partially delete (likely using a non-Transformer model)
                    common_speculative_clear_sequence_kv(slot.spec, ctx, slot.id);

                    p0 = (int)system_tokens.size();
                    if (p0 != 0) {
                        // copy over the system prompt when there is one
                        llama_kv_cache_seq_cp(ctx, 0, slot.id, -1, -1);
                    }

                    // there is no common part left (except for the system prompt)
                    slot.cache_tokens.clear();
                    slot.n_past = 0;
                    slot.n_past_prompt = 0;
                    slot.n_discarded_prompt = 0;
                    slot.n_kept_prompt = 0;
                    slot.n_past_se = 0;
                    slot.n_prompt_tokens_cache = 0;
                    slot.ga_i = 0;
                    clear_checkpoints_and_spill(slot.server_cached_prompt.checkpoints);
                    // TODO: is the system prompt ever in the sampling context?
                    common_sampler_reset(slot.ctx_sampling);
                }

                LOG_INFO("kv cache rm [p0, end)", {
                    { "id_slot", slot.id },
                    { "id_task", slot.id_task },
                    { "p0",      p0 }
                    });

                // check if we should process the image
                if (slot.n_past_prompt < slot.n_prompt_tokens
                    && slot.prompt_tokens[slot.n_past_prompt] == LLAMA_TOKEN_NULL) {
                    // process the image
                    size_t n_tokens_out = 0;
                    llama_pos p1 = (llama_pos)system_tokens.size() + slot.cache_tokens.pos_next();
                    server_mtp_warmup mtp_media_warmup {
                        ctx,
                        slot.uses_mtp() && slot.spec &&
                        common_speculative_needs_all_target_hidden(slot.spec) ? &slot : nullptr,
                    };
                    mtmd_helper_eval_batch_callback mtp_media_callback =
                        mtp_media_warmup.slot ? server_mtp_media_warmup_callback : nullptr;
                    int32_t res = slot.prompt_tokens.process_chunk(
                            ctx, mctx, slot.n_past_prompt, p1, slot.id, n_tokens_out,
                            mtp_media_callback, &mtp_media_warmup);
                    if (res != 0) {
                        LLAMA_LOG_ERROR("failed to process image, res = %d\n", res);
                        slot.release();
                        send_error(slot, "failed to process image", ERROR_TYPE_SERVER);
                        continue;
                    }

                    // add the image chunk to cache
                    {
                        slot.prompt_tokens.free_raw_media_data(slot.n_past_prompt);
                        const auto& chunk = slot.prompt_tokens.find_chunk(slot.n_past_prompt);
                        slot.cache_tokens.push_back(chunk.get()); // copy
                    }

                    slot.n_past += n_tokens_out;
                    slot.n_past_prompt += n_tokens_out;
                    slot.n_prompt_tokens_processed += n_tokens_out;
                    slot.image_just_processed = true; // do not checkpoint right after an image chunk
                }



                int32_t slot_npast = slot.n_past_se > 0 ? slot.n_past_se : slot.n_past;

                int32_t ga_i = slot.ga_i;
                int32_t ga_n = slot.ga_n;
                int32_t ga_w = slot.ga_w;
                const int32_t prompt_batch_i0 = batch.n_tokens;

                // add prompt tokens for processing in the current batch
                // TODO: the self-extend stuff here is a mess - simplify and/or abstract it somehow
                while (slot.n_past_prompt < slot.n_prompt_tokens && batch.n_tokens < n_batch) {
                    // get next token to process
                    llama_token cur_tok = slot.prompt_tokens[slot.n_past_prompt];
                    if (cur_tok == LLAMA_TOKEN_NULL) {
                        break; // end of text chunk
                    }
                    if (slot.ga_n != 1) {
                        while (slot_npast >= ga_i + ga_w) {
                            const int bd = (ga_w / ga_n) * (ga_n - 1);
                            slot_npast -= bd;
                            ga_i += ga_w / ga_n;
                        }
                    }

                    int p0 = system_tokens.size() + slot.cache_tokens.pos_next();
                    common_batch_add(batch, cur_tok, p0, { slot.id }, slot.need_embd());

                    slot.cache_tokens.push_back(cur_tok);


                    slot.n_prompt_tokens_processed++;
                    slot_npast++;
                    slot.n_past_prompt++;
                    slot.n_past++;
                    slot.image_just_processed = false;
                    if (params_base.do_checkpoint && slot.n_past_lcp > 0 && slot.n_past_prompt == slot.n_past_lcp) {
                        slot.do_checkpoint = true;
                        slot.do_checkpoint_lcp = true;
                        slot.n_past_lcp = -1;
                    }
                    if (slot.n_past_prompt == slot.n_past_msg) {
                        slot.do_checkpoint = true;
                        slot.do_checkpoint_lcp = true;
                    }
                    if (params_base.do_checkpoint && slot.n_prompt_tokens - slot.n_past_prompt == params_base.ctx_checkpoints_tolerance) {
                        slot.do_checkpoint = true;
                    }
                    if (slot.n_prompt_tokens - slot.n_past_prompt == 1) {
                        if (slot.n_buffer != 0 && params_base.can_ban_phrases && llama_model_has_recurrent(llama_get_model(slot.ctx))) {
                            slot.do_rewind_chekpoint = true;
                        }
                    }
                    if (slot.do_checkpoint || slot.do_rewind_chekpoint) {
                        break;
                    }
                }
                slot.prompt_batch_i0 = prompt_batch_i0;
                slot.prompt_batch_i1 = batch.n_tokens;

                LOG_VERBOSE("prompt processing progress", {
                    {"id_slot",  slot.id},
                    {"n_past",   slot.n_past},
                    {"n_ctx",    n_ctx},
                    {"n_tokens", batch.n_tokens},
                    {"progress", (float)slot.n_prompt_tokens_processed / slot.n_prompt_tokens},
                    });

                // entire prompt has been processed - start decoding new tokens
                if (slot.n_past_prompt == slot.n_prompt_tokens) {
                    slot.state = SLOT_STATE_PROCESSING;
                    slot.command = SLOT_COMMAND_NONE;
                    GGML_ASSERT(batch.n_tokens > 0);
                    GGML_ASSERT((size_t)slot.n_prompt_tokens == slot.prompt_tokens.size());
                    common_sampler_reset(slot.ctx_sampling);
                    for (int i = 0; i < slot.n_prompt_tokens; ++i) {
                        llama_token id = slot.prompt_tokens[i];
                        if (id != LLAMA_TOKEN_NULL) {
                            common_sampler_accept(slot.ctx_sampling, ctx, id, false);
                        }
                    }
                    slot.ctx_sampling->is_decoding = true;

                    // extract the logits only for the last token
                    batch.logits[batch.n_tokens - 1] = true;

                    slot.n_decoded = 0;
                    slot.i_batch = batch.n_tokens - 1;

                    LOG_VERBOSE("prompt done", {
                        {"id_slot",  slot.id},
                        {"n_past",   slot.n_past},
                        {"n_ctx",    n_ctx},
                        {"n_tokens", batch.n_tokens},
                        });
                }
            }

            if (batch.n_tokens >= n_batch) {
                break;
            }
        }
    }
}

void server_context::extend_context(const int32_t n_tokens) {
    for (auto& slot : slots) {
        if (slot.ga_n != 1) {
            // context extension via Self-Extend
            // TODO: simplify and/or abstract this
            while (slot.n_past_se >= slot.ga_i + slot.ga_w) {
                const int ib = (slot.ga_n * slot.ga_i) / slot.ga_w;
                const int bd = (slot.ga_w / slot.ga_n) * (slot.ga_n - 1);
                const int dd = (slot.ga_w / slot.ga_n) - ib * bd - slot.ga_w;

                LOG_TEE("\n");
                LOG_TEE("shift: [%6d, %6d] + %6d -> [%6d, %6d]\n", slot.ga_i, slot.n_past_se, ib * bd, slot.ga_i + ib * bd, slot.n_past_se + ib * bd);
                LOG_TEE("div:   [%6d, %6d] / %6d -> [%6d, %6d]\n", slot.ga_i + ib * bd, slot.ga_i + ib * bd + slot.ga_w, slot.ga_n, (slot.ga_i + ib * bd) / slot.ga_n, (slot.ga_i + ib * bd + slot.ga_w) / slot.ga_n);
                LOG_TEE("shift: [%6d, %6d] + %6d -> [%6d, %6d]\n", slot.ga_i + ib * bd + slot.ga_w, slot.n_past_se + ib * bd, dd, slot.ga_i + ib * bd + slot.ga_w + dd, slot.n_past_se + ib * bd + dd);

                llama_kv_cache_seq_add(ctx, slot.id, slot.ga_i, slot.n_past_se, ib * bd);
                llama_kv_cache_seq_div(ctx, slot.id, slot.ga_i + ib * bd, slot.ga_i + ib * bd + slot.ga_w, slot.ga_n);
                llama_kv_cache_seq_add(ctx, slot.id, slot.ga_i + ib * bd + slot.ga_w, slot.n_past_se + ib * bd, dd);

                slot.n_past_se -= bd;

                slot.ga_i += slot.ga_w / slot.ga_n;

                LOG_TEE("\nn_past_old = %d, n_past = %d, ga_i = %d\n\n", slot.n_past_se + bd, slot.n_past_se, slot.ga_i);
            }

            slot.n_past_se += n_tokens;
        }
    }
}

static inline void create_rewind_checkpoint(server_slot & slot) {
    if (llama_model_has_recurrent(llama_get_model(slot.ctx))) {
        int32_t max_pos = llama_kv_cache_seq_pos_max(slot.ctx, slot.id);
        if (!llama_rewind_ckpt_save(slot.ctx, { LLAMA_CHECKPOINT_REWIND, max_pos, 0 }, slot.id, slot.n_buffer)) {
            LOG_ERROR("request-time ban rewind checkpoint save failed", {
                {"id_slot", slot.id},
                {"id_task", slot.id_task},
                {"pos", max_pos},
                {"buffer", slot.n_buffer},
            });
        }
    }
}

void server_context::speculative_decoding_accept() {
    for (auto& slot : slots) {
        if (slot.state != SLOT_STATE_PROCESSING || slot.i_batch_dft.empty()) {
            continue;
        }

        const llama_token sampled_before = slot.sampled;
        size_t n_draft = slot.drafted.size();

        apply_server_biases(slot);

        slot.ctx_sampling->generated_text = slot.generated_text;
        slot.ctx_sampling->playing_text.clear();
        for (const auto& token: slot.token_buffer) {
            slot.ctx_sampling->playing_text.append(token.text_to_send);
        }

        // the accepted tokens from the speculation
        std::vector<llama_token> ids;
        // RESTORE AND APPLY POSITIONAL BANS
        std::unordered_map<int32_t, std::set<llama_token>> sampling_logit_bias;
        positional_ban_set *  ban_set_ptr = nullptr;
        positional_ban_set  ban_set;

        bool ban_phrases = slot.n_buffer != 0 && params_base.can_ban_phrases;
        if (ban_phrases) {
            for (const auto & [key, value] : slot.positional_bans) {
                auto offset = key - slot.n_past + (int32_t)n_draft;
                if (offset >= 0) {
                    sampling_logit_bias[offset] = value;  // copies the set
                }
            }
            ban_set = {sampling_logit_bias, slot.ban_phrases_bias};
            ban_set_ptr = &ban_set;
        }

        try {
            ids = slot.draft_proposal_dists.empty()
                ? common_sampler_sample_and_accept_n(slot.ctx_sampling, ctx, slot.i_batch_dft, slot.drafted, false, ban_set_ptr)
                : common_sampler_sample_and_accept_n(slot.ctx_sampling, ctx, slot.i_batch_dft, slot.drafted, slot.draft_proposal_dists, false, ban_set_ptr);
        } catch (const std::exception & e) {
            LOG_ERROR("speculative sampling failed, releasing slot", {
                {"id_slot", slot.id},
                {"id_task", slot.id_task},
                {"error", e.what()},
            });
            send_error(slot, std::string("sampling error: ") + e.what(), ERROR_TYPE_SERVER);
            slot.release();
            slot.i_batch = -1;
            slot.i_batch_dft.clear();
            slot.drafted.clear();
            slot.draft_proposal_dists.clear();
            continue;
        }

        std::vector<int32_t> accepted_output_indices;
        if (server_speculative_uses_target_features(slot.params.speculative)) {
            if (!ids.empty()) {
                accepted_output_indices.assign(slot.i_batch_dft.begin(), slot.i_batch_dft.begin() + ids.size());
            }
        }

        // a restore after a rejected draft can decode again and replace the logits
        std::vector<completion_token_output> results(ids.size());
        for (int i = 0; i < (int) ids.size(); ++i) {
            results[i].tok = ids[i];
            results[i].prob = 1.0f;
            if (slot.sparams.n_probs > 0) {
                populate_token_probs(slot, results[i], slot.params.post_sampling_probs, params_base.special, slot.i_batch_dft[i]);
            }
        }

        slot.i_batch_dft.clear();
        slot.drafted.clear();
        slot.draft_proposal_dists.clear();
        slot.n_past += ids.size();
        const int64_t t_current = ggml_time_us();
        slot.t_token_generation = std::max<int64_t>(1, t_current - slot.t_start_generation) / 1e3;

        // update how many tokens out of those tested were accepted
        const size_t n_draft_accepted = ids.size() - 1;
        slot.n_draft_accepted += n_draft_accepted;
        if (slot.n_draft_accepted_by_depth.size() < n_draft_accepted) {
            slot.n_draft_accepted_by_depth.resize(n_draft_accepted, 0);
        }
        for (size_t i = 0; i < n_draft_accepted; ++i) {
            slot.n_draft_accepted_by_depth[i]++;
        }

        // rollback to the state before sampling the draft tokens
        slot.cache_tokens.keep_first(slot.cache_tokens.n_tokens() - n_draft);
        const llama_pos spec_pos_base = (llama_pos)system_tokens.size() + slot.cache_tokens.pos_next();
        slot.n_past = slot.cache_tokens.n_tokens();

        if (!common_speculative_commit(
            slot.spec,
            ctx,
            slot.id,
            sampled_before,
            ids,
            n_draft,
            spec_pos_base,
            accepted_output_indices)) {
            LOG_ERROR("speculative checkpoint restore/commit failed, releasing slot", {
                {"id_slot", slot.id},
                {"id_task", slot.id_task},
            });
            send_error(slot, "speculative checkpoint restore failed", ERROR_TYPE_SERVER);
            slot.release();
            slot.i_batch = -1;
            slot.i_batch_dft.clear();
            slot.drafted.clear();
            slot.draft_proposal_dists.clear();
            continue;
        }
        slot.spec_target_only = false;

        bool rewind_failed = false;
        size_t i = 0;
        for (; i < ids.size(); ++i) {
            completion_token_output & result = results[i];

            slot.n_decoded += 1;

            result.text_to_send = common_token_to_piece(ctx, result.tok, accept_special_token(slot, result.tok));
            if (i > 0) {
                // buffer_and_check_string_ban needs to have cache_tokens and n_past updated as more token is processed
                // does not work if they are added all at once
                slot.cache_tokens.push_back(ids[i - 1]);
                slot.n_past++;
            }

            slot.ctx_sampling->n_rewind = 0;
            slot.ctx_sampling->rewinded_text.clear();

            if (slot.n_buffer == 0 || !params_base.can_ban_phrases) {
                if (!process_token(result, slot)) {
                    // release slot because of stop condition
                    send_final_response(slot);
                    release_slot_after_final_response(slot);
                    break;
                }
            } else {
                if (!buffer_and_check_string_ban(slot, result)) {
                    rewind_failed = true;
                    break;
                }
                if (slot.task == nullptr) {
                    break;
                }
            }

            common_sampler_review(slot.ctx_sampling, slot.token_buffer.size(), slot.rewind_status);

            update_allowlist_state(slot);

            if (slot.ctx_sampling->n_rewind > 0) {
                break;
            }

        }
        if (rewind_failed) {
            continue;
        }
        if (slot.task == nullptr) {
            // the state already holds every accepted token
            for (++i; i < ids.size(); ++i) {
                slot.cache_tokens.push_back(ids[i - 1]);
                slot.n_past++;
            }
        }
        SLT_DBG(slot, "accepted %d/%d draft tokens, new n_tokens = %d\n", (int)ids.size() - 1, (int)slot.drafted.size(), slot.n_past);
        LOG_VERBOSE("speculative decoding result", {
            {"id_slot", slot.id},
            {"accepted", (int)ids.size() - 1},
            {"total", (int)slot.drafted.size()},
            {"new_n_past", slot.n_past}
            });
    }
}


bool server_context::accept_special_token(const server_slot& slot, const  llama_token token) {
    return params_base.special || slot.sparams.preserved_tokens.find(token) != slot.sparams.preserved_tokens.end();
}

void server_context::release_slot_after_final_response(server_slot & slot) {
    slot.print_timings();
    if (params_base.do_checkpoint) {
        create_checkpoint(slot);
    }
    slot.release();
    slot.released = true;
    metrics.on_prediction(slot);
}

void server_context::send_token_results(completion_token_outputs& results, server_slot& slot, int32_t n) {
    int count = 0;
    bool released = false;

    int32_t start_pos = slot.n_past - (int32_t)slot.token_buffer.size() + 1;

    for (auto& it : results) {
        bool has_next = process_token(it, slot, &it == &results.back());

        // Clean up positional bans for the token we just confirmed/sent
        slot.positional_bans.erase(start_pos + count);

        count++;
        if (!has_next) {
            if (slot.stopped_limit && !slot.stopped_eos && !slot.stopped_word) {
                continue;
            }
            send_final_response(slot);
            release_slot_after_final_response(slot);
            released = true;
            break;
        }
        if (n > 0 && count >= n) {
            break;
        }
    }

    if (!released && slot.stopped_limit && !slot.stopped_eos && !slot.stopped_word) {
        send_final_response(slot);
        release_slot_after_final_response(slot);
    }

    if (count > 0) {
        slot.sampled = results[results.size()-1].tok;
        results.erase(results.begin(), results.begin() + count);
    }

}

inline int32_t check_ban_phrase(server_slot& slot) {
    if (slot.token_buffer.empty()) return -1;

    std::string string_buffer;
    std::vector<size_t> token_offsets;

    for (const auto& it : slot.token_buffer) {
        token_offsets.push_back(string_buffer.size());
        string_buffer += it.text_to_send;
    }

    size_t best_start = std::string::npos;
    bool found = false;
    std::string string_buffer_lower = string_lower(string_buffer);

    // 1. Check strings
    for (const auto& phrase : slot.ban_phrases) {
        size_t start = string_buffer_lower.find(phrase);
        if (start != std::string::npos) {
            if (start < best_start) {
                best_start = start;
            found = true;
        }
    }
    }

    // 2. Check regex
    for (const auto& pattern : slot.ban_regex) {
        try {
            std::regex re(pattern);
            std::smatch match;
            if (std::regex_search(string_buffer, match, re)) {
                if (match.position() < best_start) {
                    best_start = match.position();
                    found = true;
                }
            }
        } catch (...) { continue; }
    }

    // 3. Check regex case insensitive
    for (const auto& pattern : slot.ban_regex_ci) {
        try {
            std::regex re(pattern, std::regex_constants::icase);
            std::smatch match;
            if (std::regex_search(string_buffer, match, re)) {
                if (match.position() < best_start) {
                    best_start = match.position();
                    found = true;
                }
            }
        } catch (...) { continue; }
    }

    if (found) {
        int32_t token_idx = -1;
        for (size_t i = 0; i < token_offsets.size(); ++i) {
            size_t len = (i == token_offsets.size() - 1)
                ? string_buffer.size() - token_offsets[i]
                : token_offsets[i+1] - token_offsets[i];

            if (best_start >= token_offsets[i] && best_start < token_offsets[i] + len) {
                token_idx = (int32_t)i;
                break;
    }
}

        if (token_idx != -1) {
            int32_t abs_pos = slot.n_past - (int32_t)slot.token_buffer.size() + 1 + token_idx;
            return abs_pos;
        }
    }

    return -1;
}


bool server_context::rewind_context(server_slot& slot, int32_t ban_pos) {
    int32_t buffer_start_pos = slot.n_past - (int32_t)slot.token_buffer.size() + 1;
    int32_t n_keep_buffer = ban_pos - buffer_start_pos;
    if (n_keep_buffer < 0) n_keep_buffer = 0;

    int32_t n_rewind_total = (slot.n_past + 1) - ban_pos;

    size_t n_keep_cache = 0;
    if (ban_pos > 0) {
        n_keep_cache = (size_t)(ban_pos - 1);
    }

    if (n_keep_cache > slot.cache_tokens.size()) {
        n_keep_cache = slot.cache_tokens.size();
    }
    const bool recurrent = llama_model_has_recurrent(llama_get_model(slot.ctx));
    const auto reset_failed_rewind = [&]() {
        llama_kv_cache_seq_rm(slot.ctx, slot.id, 0, -1);
        llama_rewind_ckpt_release(slot.ctx, { LLAMA_CHECKPOINT_REWIND, -1, -1 }, slot.id);
        if (slot.spec != nullptr) {
            common_speculative_clear_sequence(slot.spec, slot.id);
        }
    };
    if (recurrent) {
        const llama_pos expected_ckpt_pos = slot.cache_tokens.pos_next(n_keep_cache) - 1;
        const llama_pos pos = llama_rewind_ckpt_pos(
                slot.ctx, { LLAMA_CHECKPOINT_REWIND, expected_ckpt_pos, 0 }, slot.id);
        if (pos < 0 || pos != expected_ckpt_pos) {
            LOG_ERROR("request-time ban rewind failed: exact checkpoint missing", {
                {"id_slot", slot.id},
                {"id_task", slot.id_task},
                {"ban_pos", ban_pos},
                {"expected_checkpoint_pos", expected_ckpt_pos},
                {"found_checkpoint_pos", pos},
            });
            reset_failed_rewind();
            return false;
        }
        const llama_pos n_past = slot.cache_tokens.pos_next(n_keep_cache);
        if (!llama_spec_ckpt_restore(
                slot.ctx, { LLAMA_CHECKPOINT_REWIND, expected_ckpt_pos, 0 }, slot.id, n_past, 0)) {
            LOG_ERROR("request-time ban rewind failed: checkpoint restore failed", {
                {"id_slot", slot.id},
                {"id_task", slot.id_task},
                {"ban_pos", ban_pos},
                {"checkpoint_pos", n_past - 1},
            });
            reset_failed_rewind();
            return false;
        }
        llama_rewind_ckpt_discard(slot.ctx, { LLAMA_CHECKPOINT_REWIND, n_past, -1 }, slot.id);
    }

    slot.rewind_count++;
    slot.ctx_sampling->n_rewind += slot.token_buffer.size() - n_keep_buffer;
    LLAMA_LOG_DEBUG("%s[%d]: n_rewind = %d\n", __func__, __LINE__, slot.ctx_sampling->n_rewind);
    for (int32_t j = n_keep_buffer; j < slot.token_buffer.size(); ++j) {
        slot.ctx_sampling->rewinded_text.append(slot.token_buffer[j].text_to_send);
    }
    if (slot.banned_n != 0) {
        int32_t n = 0;
        for (auto result = slot.token_buffer.begin() + n_keep_buffer; result != slot.token_buffer.end(); result++) {
            llama_token banned_tok = result->tok;
            if (n == 0) {
                LLAMA_LOG_DEBUG("Banned pattern detected at pos %d. Banning token %d ('%s') and rewinding.\n",
                    ban_pos, banned_tok, result->text_to_send.c_str());
            }
            slot.positional_bans[ban_pos].insert(banned_tok);
            n++;
            if (slot.banned_n > 0 && n == slot.banned_n) {
                break;
            }
        }
    }
    if (n_keep_cache < slot.cache_tokens.size()) {
        slot.sampled = slot.cache_tokens[n_keep_cache];
    } else {
        slot.sampled = 0;
    }

    // Truncate cache
    slot.cache_tokens.keep_first(n_keep_cache);
    slot.n_past = slot.cache_tokens.n_tokens();

    if (!recurrent) {
        // Remove from KV cache
        llama_kv_cache_seq_rm(slot.ctx, slot.id, slot.cache_tokens.pos_next(slot.n_past), -1);
    }
    common_speculative_trim_dflash_window(slot.spec, slot.cache_tokens.pos_next(slot.n_past));

    // Truncate buffer
    slot.token_buffer.resize(n_keep_buffer);

    // Adjust decoded count
    if (slot.saturate_predict) {
        slot.n_decoded -= n_rewind_total;
        if (slot.n_decoded < 0) slot.n_decoded = 0;
    }
    return true;
}

bool server_context::buffer_and_check_string_ban(server_slot & slot, completion_token_output & result) {
    slot.token_buffer.push_back(result);

    bool next_token = has_next_token(result, slot);
    // If buffer full or generation stopped, we might send tokens
    bool buffer_full = slot.token_buffer.size() >= slot.n_buffer;

    int32_t ban_pos = -1;
    bool sent_results = false;

    // Always reset logit bias to base before checking bans
    slot.ctx_sampling->params.logit_bias = slot.logit_bias;

    if (slot.ban_phrases.size() > 0 || slot.ban_regex.size() > 0 || slot.ban_regex_ci.size() > 0) {
        ban_pos = check_ban_phrase(slot);
    }

    bool allow_rewind = true;
    if (ban_pos >= 0) {
        if (slot.rewind_count_max == -1) {
            // Automatic / Heuristic logic
            // Account for strings + regex + regex_ci
            size_t total_bans = slot.ban_phrases.size() + slot.ban_regex.size() + slot.ban_regex_ci.size();

            // Heuristic: Allow if under 20 OR under 2 * total_bans
            // Conversely: Stop if >= 20 AND > 2 * total_bans
            if (slot.rewind_count >= 20 && slot.rewind_count > 2 * total_bans) {
                allow_rewind = false;
            }
        }
        else if (slot.rewind_count_max > 0) {
            // Strict limit logic
            if (slot.rewind_count >= slot.rewind_count_max) {
                allow_rewind = false;
            }
        }
        // If slot.rewind_count_max == 0, allow_rewind remains true (Infinite)
    }
    if (ban_pos >= 0 && allow_rewind) {
        if (!rewind_context(slot, ban_pos)) {
            send_error(slot, "request-time ban rewind failed, request aborted", ERROR_TYPE_SERVER);
            slot.cache_tokens.clear();
            slot.n_past = 0;
            slot.n_past_prompt = 0;
            slot.n_prompt_tokens_cache = 0;
            slot.n_prompt_tokens_processed = 0;
            clear_checkpoints_and_spill(slot.server_cached_prompt.checkpoints);
            slot.server_cached_prompt.tokens.clear();
            slot.server_cached_prompt.data.clear();
            slot.token_buffer.clear();
            slot.positional_bans.clear();
            slot.n_buffer = 0;
            slot.rewind_count = 0;
            slot.rewind_status = false;
            if (slot.ctx_sampling != nullptr) {
                slot.ctx_sampling->n_rewind = 0;
                slot.ctx_sampling->rewinded_text.clear();
            }
            slot.release();
            slot.i_batch = -1;
            slot.i_batch_dft.clear();
            slot.drafted.clear();
            slot.draft_proposal_dists.clear();
            return false;
        }
        slot.rewind_status = true;
    }
    else if (buffer_full || !next_token) {
        slot.rewind_status = false;
        slot.rewind_count = 0;

        if (!next_token) {
            // send all remaining tokens
            send_token_results(slot.token_buffer, slot);
        }
        else {
            // send 1 token from the front (FIFO)
            send_token_results(slot.token_buffer, slot, 1);
        }
    }
    else {
        // buffer the result, wait for more tokens to validate string
        slot.sampled = result.tok;
    }
    return true;
}

void server_context::update_allowlist_state(server_slot& slot) {
    const auto& kws = slot.allow_kws;
    auto& idx = slot.allow_idx;
    if ((slot.allow_kw_delay > slot.n_decoded) || (idx >= kws.size())) {
        return;
    }

    // search for keyword
    auto kw = kws[idx];
    auto pos = slot.generated_text.find(kw, std::max(0, slot.last_gentxt_len - (int32_t)kw.length() + 1));
    while (pos != std::string::npos) {
        if (++idx >= kws.size()) {
            break;
        }
        kw = kws[idx];
        pos = slot.generated_text.find(kw, pos + 1);
    }
}


void server_context::process_batch_tokens(int32_t & n_batch) {
    for (int32_t i = 0; i < batch.n_tokens; i += n_batch) {
        const int32_t n_tokens = std::min(n_batch, batch.n_tokens - i);
        bool finish_prompt_warmup_batch = false;
        extend_context(n_tokens);

        llama_batch batch_view = {
            n_tokens,
            batch.token + i,
            nullptr,
            batch.pos + i,
            batch.n_seq_id + i,
            batch.seq_id + i,
            batch.logits + i,
            0, 0, 0, // unused
        };

        // token index -> output-row index (differs once non-output rows are pruned)
        auto batch_out_index = [&](int32_t tok) -> int32_t {
            if (batch.logits == nullptr) {
                return tok - i;
            }
            int32_t n = 0;
            for (int32_t t = i; t < tok; ++t) {
                n += batch.logits[t] != 0;
            }
            return n;
        };

        const int ret = server_decode(ctx, batch_view);
        if (ret != 0) {
            if (n_batch == 1 || ret < 0) {
                int user_cancel = -3;
                if (ret == user_cancel) {
                    LLAMA_LOG_INFO("Decode process is canceled by user.\n");
                }
                else {
                    // if you get here, it means the KV cache is full - try increasing it via the context size
                    LOG_ERROR("failed to decode the batch: KV cache is full - try increasing it via the context size", {
                        {"i",   i},
                        {"n_batch",  ret},
                        {"ret",   ret},
                        });
                }

                for (auto& slot : slots) {
                    slot.state = SLOT_STATE_PROCESSING;
                    slot.command = SLOT_COMMAND_NONE;
                    if (ret == user_cancel) {
                        llama_pos cur_pos = llama_kv_cache_seq_pos_max(slot.ctx, slot.id);
                        slot.n_past = slot.cache_tokens.size_up_to_pos(cur_pos + 1);
                        slot.cache_tokens.keep_first(slot.n_past);
                        slot.release();
                    }
                    else {
                        // The failed ubatch was rolled back, but earlier ubatches of
                        // this prompt may still be in the KV cache. Drop the slot's
                        // KV cells and cached prompt so a retry of the same request
                        // does not think the prompt is already cached. The system prompt is kept.
                        llama_kv_cache_seq_rm(slot.ctx, slot.id, (llama_pos) system_tokens.size(), -1);
                        slot.cache_tokens.clear();
                        slot.n_past = 0;
                        slot.n_past_prompt = 0;
                        slot.n_prompt_tokens_cache = 0;
                        slot.n_prompt_tokens_processed = 0;
                        clear_checkpoints_and_spill(slot.server_cached_prompt.checkpoints);
                        slot.server_cached_prompt.tokens.clear();
                        slot.server_cached_prompt.data.clear();
                        slot.token_buffer.clear();
                        slot.release();
                        LLAMA_LOG_INFO("n_past = %d\n", (int)slot.cache_tokens.size());
                        send_error(slot, "Input prompt is too big compared to KV size. Please try increasing KV size.");
                    }
                }
                break; // break loop of n_batch
            }
            // retry with half the batch size to try to find a free slot in the KV cache
            n_batch /= 2;
            i -= n_batch;

            LOG_WARNING("failed to find free space in the KV cache, retrying with smaller batch size - try increasing it via the context size or enable defragmentation", {
                {"i",   i},
                {"n_batch",  n_batch},
                {"ret",   ret},
                });

            continue; // continue loop of n_batch
        }

    if (server_speculative_uses_target_features(params_base.speculative)) {
        for (auto & slot : slots) {
            if (!slot.spec || !server_speculative_uses_target_features(slot.params.speculative)) {
                continue;
            }

            if (slot.spec_prompt_warmup_failed) {
                continue;
            }

            // stateless MTP: hidden is captured from the output index at sampling time
            if (!common_speculative_needs_all_target_hidden(slot.spec)) {
                continue;
            }

            if (!server_slot_prompt_batch_overlaps(slot, i, i + n_tokens)) {
                continue;
            }

            if (common_speculative_on_target_seq_batch(slot.spec, ctx, batch_view, slot.id, true) != 0) {
                common_speculative_clear_sequence_hidden(slot.spec, slot.id);
                slot.spec_prompt_warmup_failed = true;
                LOG_ERROR("failed to warm up speculative target-feature state from prompt batch for slot %d\n", slot.id);
            } else {
                finish_prompt_warmup_batch = true;
            }
        }
    }

        for (auto& slot : slots) {
            bool is_active_slot = (slot.state == SLOT_STATE_PROCESSING);

            if (!is_active_slot || slot.i_batch < (int)i || slot.i_batch >= (int)(i + n_tokens)) {
                // save checkpoint during prompt processing
                if (slot.command == SLOT_COMMAND_LOAD_PROMPT) {
                    if (slot.do_checkpoint) {
                        create_checkpoint(slot, true);
                        slot.do_checkpoint = false;
                        slot.do_checkpoint_lcp = false;
                    } else {
                        create_checkpoint_at_interval(slot);
                    }
                    if (slot.do_rewind_chekpoint) {
                        create_rewind_checkpoint(slot);
                        slot.do_rewind_chekpoint = false;
                    }
                }
                continue; // continue loop of slots
            }

            // prompt evaluated for embedding
            if (slot.embedding) {
                send_embedding(slot, batch_view);
                slot.release();
                slot.i_batch = -1;
                continue; // continue loop of slots
            }

            if (slot.task->type == SERVER_TASK_TYPE_DECISION) {
                send_decision(slot, slot.i_batch - i);
                slot.release();
                slot.i_batch = -1;
                continue; // continue loop of slots
            }

            if (slot.n_decoded == 0 && slot.can_speculate()) {
                static const llama_tokens empty_prompt;
                // DFlash/DSpark drafts ignore the text stream, so skip it when mtmd is loaded
                const llama_tokens & spec_prompt = slot.params.speculative.has_dflash_family_stage()
                    ? empty_prompt
                    : slot.uses_mtp() && !slot.params.speculative.has_composite_stage_chain()
                        ? empty_prompt
                        : slot.cache_tokens.get_text_tokens_for_spec(spec_text_scratch);
                common_speculative_begin(slot.spec, spec_prompt);
            }

            if (slot.i_batch_dft.size() > 0) {
                continue; // sample using speculative decoding
            }

            // RESTORE AND APPLY POSITIONAL BANS
            slot.ctx_sampling->params.logit_bias = slot.logit_bias;
            auto ban_it = slot.positional_bans.find(slot.n_past);
            if (ban_it != slot.positional_bans.end()) {
                for (llama_token tok : ban_it->second) {
                    slot.ctx_sampling->params.logit_bias[tok] += slot.ban_phrases_bias;
                }
            }

            completion_token_output result;
            // a head that needs all hidden rows gets one per token, else one per output
            const int tok_idx = slot.i_batch - i;

            if (slot.uses_mtp() && slot.n_decoded == 0) {
                const int out_idx = common_speculative_needs_all_target_hidden(slot.spec) ? tok_idx : batch_out_index(slot.i_batch);
                (void) common_speculative_capture_output_hidden(slot.spec, ctx, out_idx, slot.id, slot.n_past);
            }

            apply_server_biases(slot);

            slot.ctx_sampling->generated_text = slot.generated_text;
            slot.ctx_sampling->playing_text.clear();
            for (const auto& token: slot.token_buffer) {
                slot.ctx_sampling->playing_text.append(token.text_to_send);
            }

            llama_token id;
            try {
                id = common_sampler_sample(slot.ctx_sampling, ctx, tok_idx);
                common_sampler_accept(slot.ctx_sampling, ctx, id, true);
            } catch (const std::exception & e) {
                LOG_ERROR("sampling failed, releasing slot", {
                    {"id_slot", slot.id},
                    {"id_task", slot.id_task},
                    {"error", e.what()},
                });
                send_error(slot, std::string("sampling error: ") + e.what(), ERROR_TYPE_SERVER);
                slot.release();
                slot.i_batch = -1;
                continue;
            }

            slot.n_decoded += 1;
            result.tok = id;
            if (slot.n_decoded == 1 && slot.can_speculate() && has_next_token(result, slot)) {
                const int32_t n_draft_max = slot.get_n_draft_max();
                if (n_draft_max > 0) {
                    common_speculative_prepare_dflash_prefill(
                            slot.spec, slot.params.speculative, n_draft_max);
                }
            }

            const int64_t t_current = ggml_time_us();

            if (slot.n_decoded == 1) {
                slot.t_start_generation = ggml_time_us();
                slot.t_prompt_processing = (slot.t_start_generation - slot.t_start_process_prompt) / 1e3;
                metrics.on_prompt_eval(slot);
                // create checkpoint after prompt processing ends
                if (params_base.ctx_checkpoints_tolerance<=0 && params_base.do_checkpoint) {
                    create_checkpoint(slot, true);
                }
                if (slot.n_buffer != 0 && params_base.can_ban_phrases) {
                    create_rewind_checkpoint(slot);
                }
            }

            // create checkpoint during generation
            if (slot.n_decoded > 1) {
                create_checkpoint_at_interval(slot);
                if (slot.n_buffer != 0 && params_base.can_ban_phrases) {
                    if (llama_model_has_recurrent(llama_get_model(slot.ctx))) {
                        int32_t n = slot.n_past - 1 * (int32_t)slot.n_buffer - 3;
                        llama_rewind_ckpt_discard(slot.ctx, { LLAMA_CHECKPOINT_REWIND, 0,   n<0?0:n}, slot.id);
                    }
                    create_rewind_checkpoint(slot);
                }
            }

            slot.t_token_generation = std::max<int64_t>(1, t_current - slot.t_start_generation) / 1e3;

            result.prob = 1.0f; // TODO: set it here instead of doing inside populate_token_probs
            result.text_to_send = common_token_to_piece(ctx, result.tok, accept_special_token(slot, result.tok));
            if (slot.sparams.n_probs > 0) {
                populate_token_probs(slot, result, slot.params.post_sampling_probs, params_base.special, tok_idx);
            }

            slot.ctx_sampling->n_rewind = 0;
            slot.ctx_sampling->rewinded_text.clear();

            // no ban string for recurrent/hybrid model
            if (slot.n_buffer == 0 || !params_base.can_ban_phrases) {
                slot.token_buffer = { result };
                send_token_results(slot.token_buffer, slot);
            } else {
                // buffer the result and check string ban.
                // if ban, we need to go back, apply logit bias and regenerate
                if (!buffer_and_check_string_ban(slot, result)) {
                    continue;
                }
            }

            common_sampler_review(slot.ctx_sampling, slot.token_buffer.size(), slot.rewind_status);

            update_allowlist_state(slot);

            slot.i_batch = -1;
        }
        // speculative decoding - main model sample and accept
        speculative_decoding_accept();

        if (finish_prompt_warmup_batch) {
            llama_finish_dflash_capture_batch(ctx, true);
        }
    }
}

void server_context::update_slots() {
    if (system_need_update && !system_prompt_update()) {
        for (auto & slot : slots) {
            if (slot.is_processing()) {
                send_error(slot, "failed to compute the system prompt", ERROR_TYPE_SERVER);
                slot.release();
            }
        }
    }
    // release slots
    release_slots();

    // check if all slots are idle
    if (slots_idle()) {
        return;
    }

    {
        LOG_VERBOSE("posting NEXT_RESPONSE", {});
        server_task task;
        task.type = SERVER_TASK_TYPE_NEXT_RESPONSE;
        task.id_target = -1;

        queue_tasks.post(std::move(task));
    }

    // apply context-shift if needed
    // TODO: simplify and improve
    context_shift();

    select_batch_lora();

    // start populating the batch for this iteration
    common_batch_clear(batch);

    for (auto & slot : slots) {
        slot.prompt_batch_i0 = -1;
        slot.prompt_batch_i1 = -1;
    }

    // first, add sampled tokens from any ongoing sequences
    add_sampled_tokens(); // Prepare batch for inference

    // process in chunks of params.n_batch
    int32_t n_batch = llama_n_batch(ctx);
    int32_t n_ubatch = llama_n_ubatch(ctx);

    // track if this is an embedding or non-embedding batch
    // if we've added sampled tokens above, we are in non-embedding mode
    // -1: none, 0: non-embedding, 1: embedding
    int32_t batch_type = batch.n_tokens > 0 ? 0 : -1;

    // next, batch any pending prompts without exceeding n_batch
    batch_pending_prompt(n_ubatch, n_batch, batch_type); // Prepare batch for prompt process

    if (batch.n_tokens == 0) {
        LOG_VERBOSE("no tokens to decode", {});
        return;
    }

    LOG_VERBOSE("decoding batch", {
        {"n_tokens", batch.n_tokens},
        });

    // make sure we're in the right embedding mode
    llama_set_embeddings(ctx, batch_type == 1);

    if (common_speculative_needs_checkpoint(model)) {
        const int ckpt_mode = params_base.speculative.spec_ckpt_mode;

        // Remove draft rows if checkpoint setup fails, otherwise rejection is unsafe.
        auto make_root_only = [&](server_slot & slot) {
            if (slot.i_batch_dft.empty()) {
                return;
            }

            const int32_t root_index = slot.i_batch_dft.front();
            const int32_t old_n_tokens = batch.n_tokens;
            std::vector<uint8_t> remove(old_n_tokens, 0);
            for (size_t i = 1; i < slot.i_batch_dft.size(); ++i) {
                const int32_t index = slot.i_batch_dft[i];
                if (index >= 0 && index < old_n_tokens) {
                    remove[index] = 1;
                }
            }

            std::vector<int32_t> remap(old_n_tokens, -1);
            int32_t write = 0;
            for (int32_t read = 0; read < old_n_tokens; ++read) {
                if (remove[read]) {
                    continue;
                }
                if (write != read) {
                    batch.token[write] = batch.token[read];
                    batch.pos[write] = batch.pos[read];
                    batch.n_seq_id[write] = batch.n_seq_id[read];
                    for (size_t seq = 0; seq < batch.n_seq_id[read]; ++seq) {
                        batch.seq_id[write][seq] = batch.seq_id[read][seq];
                    }
                    batch.logits[write] = batch.logits[read];
                }
                remap[read] = write++;
            }
            batch.n_tokens = write;

            if (root_index >= 0 && root_index < old_n_tokens) {
                slot.i_batch = remap[root_index];
            }
            slot.cache_tokens.keep_first(slot.cache_tokens.n_tokens() - (int32_t) slot.drafted.size());
            slot.drafted.clear();
            slot.draft_proposal_dists.clear();
            slot.i_batch_dft.clear();
            slot.n_past = slot.cache_tokens.n_tokens();
            slot.spec_target_only = false;
            SLT_WRN(slot, "%s", "spec checkpoint unavailable; removed draft rows and continuing root-only\n");
        };

        for (auto & slot : slots) {
            if (slot.state != SLOT_STATE_PROCESSING || slot.i_batch_dft.empty()) {
                continue;
            }
            const int32_t n_pre_spec_tokens = slot.cache_tokens.n_tokens() - (int32_t) (slot.drafted.size() + 1);
            const llama_pos n_past_pre_spec = slot.cache_tokens.pos_next(n_pre_spec_tokens);
            const int max_tokens = (int) slot.drafted.size() + 1;
            if (slot.n_buffer != 0 && params_base.can_ban_phrases && llama_model_has_recurrent(llama_get_model(slot.ctx))) {
                int32_t n = n_past_pre_spec - 1 * (int32_t)slot.n_buffer - 3;
                llama_rewind_ckpt_discard(slot.ctx, { LLAMA_CHECKPOINT_REWIND, 0,  n <0 ? 0 : n  }, slot.id);
                create_rewind_checkpoint(slot); // snapshot before speculative decoding
            }
            if (common_speculative_before_draft(
                    slot.spec,
                    ctx,
                    slot.id,
                    n_past_pre_spec,
                    slot.sampled,
                    max_tokens,
                    ckpt_mode)) {
                const common_speculative_checkpoint * ckpt = common_speculative_get_checkpoint(slot.spec);
                GGML_ASSERT(ckpt != nullptr);
                const char * mode_name = ckpt->mode == LLAMA_SPEC_CKPT_PER_STEP ? "per-step" :
                    ckpt->mode == LLAMA_SPEC_CKPT_GPU_FALLBACK ? "gpu-fallback" : "cpu";
                SLT_DBG(slot, "spec checkpoint saved (mode=%s), n_past_pre_spec=%d\n",
                    mode_name, ckpt->n_past);
            } else {
                SLT_WRN(slot, "%s", "failed to save spec checkpoint\n");
                make_root_only(slot);
            }
        }
    }

    // process the created batch of tokens
    process_batch_tokens(n_batch); // Decode with batch

    LOG_VERBOSE("run slots completed", {});
}

json server_context::model_meta() const {
    return json{
        {"vocab_type",  llama_vocab_type(llama_model_get_vocab(model))},
        {"n_vocab",     llama_n_vocab(model)},
        {"n_ctx_train", llama_n_ctx_train(model)},
        {"n_embd",      llama_model_n_embd(model)},
        {"n_params",    llama_model_n_params(model)},
        {"size",        llama_model_size(model)},
    };
}
