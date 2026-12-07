#pragma once

#include "ggml-backend.h"
#include "llama.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <vector>

struct llama_model;
struct llama_context;
struct ggml_context;
struct ggml_tensor;
struct ggml_cgraph;
struct ggml_backend;
struct ggml_backend_buffer_type;

namespace llama_moe_cache_graph_detail {

struct lookup_result {
    ggml_tensor * cache_ids = nullptr;
    ggml_tensor * cached_up_gate = nullptr;
    ggml_tensor * cached_up = nullptr;
    ggml_tensor * cached_gate = nullptr;
    ggml_tensor * cached_down = nullptr;
    ggml_tensor * share_gpu_ids = nullptr;
    ggml_tensor * share_cpu_ids = nullptr;
    ggml_tensor * share_gpu_bias_ids = nullptr;
    ggml_tensor * share_cpu_bias_ids = nullptr;
    bool share_ids_ready = false;
    // The cached GPU experts of this share-split layer may run concurrently with the CPU experts
    // (whenever the share ids are ready).
    bool overlap = false;
    // Direct ids: the GPU map lookup opens the cached-expert split itself (no separate lookup
    // splits) and the CPU map lookup runs on the CPU inside the CPU expert split. Only with overlap and
    // without expert biases; the bias ids are then placeholders and must not be used.
    bool direct = false;
};

lookup_result lookup(
        ggml_context * ctx, llama_context & lctx,
        const std::function<void(ggml_tensor *, const char *, int)> & cb, int il,
        int64_t n_tokens, int64_t n_expert_used, ggml_tensor * selected_experts,
        ggml_tensor * up_gate_exps, ggml_tensor * up_exps, ggml_tensor * gate_exps,
        ggml_tensor * down_exps, bool allow_direct = false);

struct placement {
    ggml_backend_sched_t sched;
    std::vector<ggml_tensor *> gpu_ops;
    std::vector<ggml_tensor *> cpu_ops;

    explicit placement(ggml_backend_sched_t sched);

    bool force_op(ggml_backend_t backend, ggml_tensor * op, std::vector<ggml_tensor *> & ops);
    bool supports_all(ggml_backend_t gpu_backend, ggml_backend_t cpu_backend) const;
};

} // namespace llama_moe_cache_graph_detail

class llama_moe_cache {
public:
    struct cpu_share_maps {
        ggml_tensor * gpu = nullptr;
        ggml_tensor * cpu = nullptr;
        ggml_tensor * gpu_bias = nullptr;
        ggml_tensor * cpu_bias = nullptr;
    };

    llama_moe_cache(const llama_model & model,
            const std::vector<ggml_backend *> & backends,
            const std::vector<ggml_backend_buffer_type *> & bufts,
            size_t size,
            enum llama_moe_cache_policy policy,
            float cpu_share,
            int lazy_max_fills = 0);
    ~llama_moe_cache();

    ggml_backend * backend(int32_t il) const;
    bool requires_token_geometry_maps() const;
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used) const;
    cpu_share_maps get_cpu_share_maps(int32_t il, int64_t n_tokens, int64_t n_expert_used) const;
    void begin_compute(bool track_single_token_decode);
    void periodic_tg_token_complete();
    ggml_tensor * get_experts(const ggml_tensor * tensor) const;
    // sched: the calling scheduler (lazy promotion checks its actual topology)
    bool copy(ggml_backend * backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph,
            ggml_backend_sched_copy_phase phase, ggml_backend_sched_t sched = nullptr);
    size_t copy_expert_range(ggml_backend * backend, const ggml_tensor * src, ggml_tensor * dst,
            int32_t first_expert, size_t max_experts, int64_t n_tokens);
    int64_t copy_expert_range_min_tokens() const;
    std::map<ggml_backend_buffer_type *, size_t> memory_breakdown() const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};
