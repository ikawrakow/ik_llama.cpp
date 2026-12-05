#include "llama-moe-cache.h"

#include <random>

#include "llama-build-context.h"
#include "llama-hparams.h"
#include "llama-cparams.h"
#include "llama-model.h"
#include "llama-context.h"
#include "llama-moe-cache-share.h"
#include "llama-moe-cache-policy.h"

#include "ggml-cpp.h"
#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>

// ggml-backend.cpp, experimental and therefore not in ggml-backend.h (LLAMA_MOE_LAZY, DMA mode "phase")
GGML_API int ggml_backend_sched_cpu_busy(void);
GGML_API int64_t ggml_backend_sched_cpu_busy_us(void);

namespace {

static std::vector<ggml_tensor *> layer_experts(const llama_layer & layer) {
    std::vector<ggml_tensor *> res;
    if (layer.ffn_up_gate_exps) {
        res.push_back(layer.ffn_up_gate_exps);
    } else {
        for (ggml_tensor * t : { layer.ffn_gate_exps, layer.ffn_up_exps }) {
            if (t) res.push_back(t);
        }
    }
    if (layer.ffn_down_exps) {
        res.push_back(layer.ffn_down_exps);
    }
    return res;
}

static bool is_host_weight(const ggml_tensor * t) {
    return t && t->buffer && ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

static bool same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) return false;
    }
    return true;
}

// The weight t reads: itself, or the whole view it aliases.
static const ggml_tensor * weight_of(const ggml_tensor * t) {
    while (t->view_src && t->view_offs == 0 && t->view_src->type == t->type &&
            ggml_are_same_shape(t, t->view_src) && ggml_are_same_stride(t, t->view_src)) {
        t = t->view_src;
    }
    return t;
}

} // namespace

namespace llama_moe_cache_graph_detail {

lookup_result lookup(
        ggml_context * ctx, llama_context & lctx,
        const std::function<void(ggml_tensor *, const char *, int)> & cb, int il,
        int64_t n_tokens, int64_t n_expert_used, ggml_tensor * selected_experts,
        ggml_tensor * up_gate_exps, ggml_tensor * up_exps, ggml_tensor * gate_exps,
        ggml_tensor * down_exps, bool allow_direct) {
    lookup_result result;
    if (!lctx.moe_cache || !lctx.lora_adapters.empty()) {
        return result;
    }

    result.cached_up_gate = lctx.moe_cache->get_experts(up_gate_exps);
    result.cached_up = lctx.moe_cache->get_experts(up_exps);
    result.cached_gate = lctx.moe_cache->get_experts(gate_exps);
    result.cached_down = lctx.moe_cache->get_experts(down_exps);
    const bool complete = (up_gate_exps ? result.cached_up_gate != nullptr :
            (up_exps ? result.cached_up != nullptr : true) && (gate_exps ? result.cached_gate != nullptr : true)) &&
            (down_exps ? result.cached_down != nullptr : true);
    const ggml_backend_t cache_backend = lctx.moe_cache->backend(il);
    const auto share_maps = lctx.moe_cache->get_cpu_share_maps(il, n_tokens, selected_experts->ne[0]);
    if (complete && cache_backend && share_maps.gpu && share_maps.cpu &&
            share_maps.gpu_bias && share_maps.cpu_bias) {
        const bool direct = allow_direct && llm_moe_cache_detail::overlap_enabled() &&
                llm_moe_cache_detail::direct_ids_enabled();
        ggml_tensor * direct_lookup_ids = nullptr;
        auto lookup_ids_for = [&]() {
            if (direct && direct_lookup_ids) return direct_lookup_ids;
            ggml_tensor * lookup_ids = ggml_is_contiguous(selected_experts) ? selected_experts :
                    ggml_cont(ctx, selected_experts);
            // Direct: a cont must stay with the router split, not land in the cached-expert split
            // (the CPU split reads it and is only pre-copied when its inputs come from earlier splits).
            if (direct && lookup_ids != selected_experts) {
                ggml_backend_sched_set_tensor_backend(lctx.sched, lookup_ids, cache_backend);
            }
            if (n_tokens > 1) lookup_ids = ggml_reshape_1d(ctx, lookup_ids, ggml_nelements(lookup_ids));
            if (direct) direct_lookup_ids = lookup_ids;
            return lookup_ids;
        };
        auto lookup = [&](ggml_tensor * map, ggml_backend_t backend, bool mark) {
            ggml_tensor * ids = ggml_get_rows(ctx, map, lookup_ids_for());
            llama_moe_cache_policy_detail::set_lookup_geometry(ids, n_expert_used);
            cb(ids, "lru_ids", il);
            const bool supported = ggml_backend_supports_op(backend, ids);
            if (supported) {
                if (mark) {
                    llm_moe_cache_detail::mark_share_lookup_boundary(ids);
                }
                ggml_backend_sched_set_tensor_backend(lctx.sched, ids, backend);
                return ggml_reshape_2d(ctx, ids, n_expert_used, n_tokens);
            }
            return (ggml_tensor *) nullptr;
        };
        ggml_backend_t cpu_backend = lctx.backend_cpu;
        if (cpu_backend && direct) {
            // The GPU lookup is marked: it opens the cached-expert split, and its map copy (copy callback)
            // plans the layer and writes all maps before that split is queued. The CPU lookup reads the host
            // map directly in the CPU split, which the scheduler runs after the cached-expert split.
            result.share_gpu_ids = lookup(share_maps.gpu, cache_backend, true);
            result.share_cpu_ids = lookup(share_maps.cpu, cpu_backend, false);
            result.share_gpu_bias_ids = result.share_gpu_ids;
            result.share_cpu_bias_ids = result.share_cpu_ids;
            result.share_ids_ready = result.share_gpu_ids && result.share_cpu_ids;
            result.overlap = result.share_ids_ready;
            result.direct = result.share_ids_ready;
        } else if (cpu_backend) {
            result.share_gpu_ids = lookup(share_maps.gpu, cache_backend, false);
            // Keep map lookups on the cache backend so CPU work waits for planning.
            result.share_cpu_ids = lookup(share_maps.cpu, cache_backend, true);
            result.share_gpu_bias_ids = lookup(share_maps.gpu_bias, cache_backend, false);
            result.share_cpu_bias_ids = lookup(share_maps.cpu_bias, cache_backend, false);
            result.share_ids_ready = result.share_gpu_ids && result.share_cpu_ids &&
                    result.share_gpu_bias_ids && result.share_cpu_bias_ids;
            result.overlap = result.share_ids_ready && llm_moe_cache_detail::overlap_enabled();
        }
    }
    ggml_tensor * slot_map = lctx.moe_cache->get_slot_map(il, n_tokens, n_expert_used);
    if (slot_map && complete) {
        ggml_tensor * cache_slot_ids = nullptr;
        if (lctx.moe_cache->requires_token_geometry_maps()) {
            ggml_tensor * lookup_ids = ggml_is_contiguous(selected_experts) ? selected_experts :
                    ggml_cont(ctx, selected_experts);
            if (n_tokens > 1) lookup_ids = ggml_reshape_1d(ctx, lookup_ids, ggml_nelements(lookup_ids));
            cache_slot_ids = ggml_get_rows(ctx, slot_map, lookup_ids);
            llama_moe_cache_policy_detail::set_lookup_geometry(cache_slot_ids, n_expert_used);
            cb(cache_slot_ids, "lru_cache_slot_ids", il);
        } else {
            ggml_tensor * cache_lookup_ids = ggml_is_contiguous(selected_experts) ? selected_experts :
                    ggml_cont(ctx, selected_experts);
            cache_lookup_ids = ggml_reshape_1d(ctx, cache_lookup_ids, ggml_nelements(cache_lookup_ids));
            cache_slot_ids = ggml_get_rows(ctx, slot_map, cache_lookup_ids);
            cb(cache_slot_ids, "lru_cache_slot_ids", il);
        }
        if (cache_slot_ids && ggml_backend_supports_op(cache_backend, cache_slot_ids)) {
            ggml_backend_sched_set_tensor_backend(lctx.sched, cache_slot_ids, cache_backend);
            result.cache_ids = ggml_reshape_2d(ctx, cache_slot_ids, n_expert_used, n_tokens);
        }
    }
    if (!result.share_ids_ready && !result.cache_ids) {
        result.cached_up_gate = result.cached_up = result.cached_gate = result.cached_down = nullptr;
    }
    return result;
}

placement::placement(ggml_backend_sched_t sched) : sched(sched) {}

bool placement::force_op(ggml_backend_t backend, ggml_tensor * op, std::vector<ggml_tensor *> & ops) {
    if (!op) return false;
    if (op->op != GGML_OP_NONE) {
        ggml_backend_sched_set_tensor_backend(sched, op, backend);
        ops.push_back(op);
    }
    return ggml_backend_supports_op(backend, op);
}

bool placement::supports_all(ggml_backend_t gpu_backend, ggml_backend_t cpu_backend) const {
    bool supported = true;
    for (ggml_tensor * op : gpu_ops) supported &= ggml_backend_supports_op(gpu_backend, op);
    for (ggml_tensor * op : cpu_ops) supported &= ggml_backend_supports_op(cpu_backend, op);
    return supported;
}

} // namespace llama_moe_cache_graph_detail

struct llama_moe_cache::impl {
    struct device {
        ggml_backend * backend = nullptr;
        ggml_backend_buffer_type * buft = nullptr;
        int32_t model_device = -1;
        double split = 0.0;
        size_t host_bytes = 0; // distinct host expert bytes
        bool shared = false;   // some layer shares another layer's experts
        size_t buffer_size = 0;
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buffer;
    };
    struct group {
        int32_t device = -1;
        std::vector<ggml_tensor *> ref;
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks;
        size_t host_bytes = 0;
        int32_t n_owners = 0; // distinct expert sets in the group
        int32_t n_slots = 0;
        int32_t zero_slots = 0;
        bool cpu_share_enabled = false;
        llama_moe_cache_policy_detail::state cache;
    };
    struct layer {
        int32_t group = -1;
        int32_t owner = -1; // layer whose cache entries this visit uses
        ggml_tensor * slot_map = nullptr;
        ggml_tensor * gpu_map = nullptr;
        ggml_tensor * cpu_map = nullptr;
        ggml_tensor * gpu_bias_map = nullptr;
        ggml_tensor * cpu_bias_map = nullptr;
        llama_moe_cache_policy_detail::state::cpu_share_plan share_plan;
        bool share_planned = false;
        std::vector<ggml_tensor *> experts;
        uint64_t periodic_generation = 0;
        std::vector<int32_t> periodic_selected;
    };
    struct binding {
        int32_t layer;
        int32_t part;
        ggml_tensor * cached;
    };
    struct stats {
        size_t hits = 0;
        size_t gpu_fills = 0;
        size_t cpu_serviced_unique_misses = 0;
        size_t evictions = 0;
        size_t logical_uploaded_bytes = 0;
    };
    struct periodic_candidate {
        int32_t group = -1;
        int32_t layer = -1;
        int32_t expert = -1;
        int32_t slot = -1;
        int32_t victim_key = -1;
        float margin = 0.0f;
        size_t bytes = 0;
    };
    static constexpr int64_t max_batch = llama_moe_cache_policy_detail::state::max_batch;

    int32_t n_expert_used;
    int32_t n_expert;
    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    std::unordered_map<const ggml_tensor *, binding> bindings;
    std::unordered_map<const ggml_tensor *, int32_t> layer_of;
    std::unordered_map<const ggml_tensor *, int32_t> share_map_of;
    std::vector<int32_t> ids;
    std::vector<llama_moe_cache_policy_detail::state::fill> fills;
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;
    stats stats_small, stats_large;
    size_t requested_size;
    uint32_t cpu_share_q16 = 0;
    double cpu_share = 0.0;
    bool token_geometry_maps = false;
    mutable size_t large_batch_skips = 0;
    mutable size_t incompatible_layer_skips = 0;
    bool periodic_enabled = false;
    bool periodic_track_cpu = false;
    uint64_t periodic_graph_generation = 0;
    uint64_t periodic_tg_tokens = 0;
    std::vector<uint8_t> periodic_observed_cpu;

    impl(const llama_model & model, const std::vector<ggml_backend *> & backends,
            const std::vector<ggml_backend_buffer_type *> & bufts, size_t size,
            enum llama_moe_cache_policy policy, float share)
            : n_expert_used(model.hparams.n_expert_used), n_expert(model.hparams.n_expert),
              layers(model.layers.size()), requested_size(size), cpu_share(share) {
        if (!llama_moe_cache_policy_detail::cpu_share_q16(share, cpu_share_q16)) {
            throw std::invalid_argument("MoE cache CPU share must be finite and in [0,1]");
        }
        if (cpu_share_q16 == 0) cpu_share = 0.0;
        token_geometry_maps = policy == LLAMA_MOE_CACHE_POLICY_CLASSLRU || cpu_share_q16 != 0;
        if (model.hparams.n_expert == 0 || n_expert_used <= 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }
        if (!model.rpc_servers.empty()) throw std::runtime_error("MoE cache does not support RPC devices");
        if (backends.size() != bufts.size()) throw std::runtime_error("MoE cache backend metadata is inconsistent");

        for (size_t i = 0; i < backends.size(); ++i) {
            if (!ggml_backend_is_cpu(backends[i])) {
                device d;
                d.backend = backends[i];
                d.buft = bufts[i];
                devices.push_back(std::move(d));
            }
        }
        if (devices.empty()) throw std::runtime_error("MoE cache requires a GPU backend");

        for (size_t il = 0; il < model.layers.size(); ++il) {
            auto experts = layer_experts(model.layers[il]);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), is_host_weight)) continue;
            if (!std::all_of(experts.begin(), experts.end(), [&](const ggml_tensor * t) {
                    return t->ne[2] == experts[0]->ne[2];
                })) continue;
            if (il >= model.default_layer_device.size()) continue;
            const int32_t model_device = model.default_layer_device[il];
            if (model_device < 0 || (size_t) model_device >= model.devices.size()) continue;
            const auto * layer_buft = model.default_buffer_type_offload(model_device);
            auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return d.buft == layer_buft; });
            if (it_dev == devices.end()) continue;
            const int32_t id = (int32_t) (it_dev - devices.begin());
            it_dev->model_device = model_device;
            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) { return g.device == id && same_layout(g.ref, experts); });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->device = id;
                it->ref = experts;
            }
            // A looped layer shares the cache entries of the matching earlier layer.
            int32_t owner = (int32_t) il;
            for (size_t j = 0; j < it->layers.size() && owner == (int32_t) il; ++j) {
                const int32_t jl = it->layers[j];
                if (layers[jl].owner != jl) continue;
                const auto ref = layer_experts(model.layers[jl]);
                const bool same = ref.size() == experts.size() &&
                        std::equal(ref.begin(), ref.end(), experts.begin(), [](const ggml_tensor * a, const ggml_tensor * b) {
                            return weight_of(a) == weight_of(b);
                        });
                if (same) owner = jl;
            }
            layers[il].owner = owner;
            it->layers.push_back((int32_t) il);
            if (owner == (int32_t) il) {
                ++it->n_owners;
                for (ggml_tensor * t : experts) {
                    it->host_bytes += ggml_nbytes(t);
                    devices[id].host_bytes += ggml_nbytes(t);
                }
            } else {
                devices[id].shared = true;
            }
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no complete host-resident expert layer is eligible. MoE cache is inactive\n", __func__);
            return;
        }
        periodic_enabled = cpu_share == 1.0;
        if (periodic_enabled) periodic_observed_cpu.assign(layers.size() * (size_t) n_expert, 0);

        std::vector<bool> eligible(model.splits.size(), false);
        for (const device & d : devices) {
            if (d.host_bytes && d.model_device >= 0 && (size_t) d.model_device < eligible.size()) {
                eligible[d.model_device] = true;
            }
        }
        const std::vector<double> shares = llama_moe_cache_detail::device_shares(model.splits, eligible);
        for (device & d : devices) {
            d.split = d.model_device >= 0 && (size_t) d.model_device < shares.size() ? shares[d.model_device] : 0.0;
        }

        double split_sum = 0.0;
        for (const device & d : devices) if (d.host_bytes) split_sum += d.split;
        if (split_sum <= 0.0) {
            for (device & d : devices) if (d.host_bytes) d.split = 1.0;
            split_sum = std::count_if(devices.begin(), devices.end(), [](const device & d) { return d.host_bytes != 0; });
        }
        auto alloc_size = [&](const group & g, int32_t slots, int32_t zeros) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.device].buft);
            size_t total = 0;
            for (const ggml_tensor * t : g.ref) {
                const size_t rows = (size_t) slots + (size_t) zeros + 1;
                if (rows > SIZE_MAX / t->nb[2]) return SIZE_MAX;
                const size_t bytes = t->nb[2] * rows;
                if (bytes > SIZE_MAX - alignment) return SIZE_MAX;
                const size_t padded = GGML_PAD(bytes, alignment);
                if (padded > SIZE_MAX - total) return SIZE_MAX;
                total += padded;
            }
            return total;
        };

        size_t host_layer_count = 0;
        std::vector<size_t> device_tensor_counts(devices.size(), 0);
        for (group & g : groups) {
            const device & d = devices[g.device];
            const size_t budget = (size_t) ((double) size * d.split / split_sum * g.host_bytes / d.host_bytes);
            const int32_t n_expert = (int32_t) g.ref[0]->ne[2];
            const int32_t max_slots = (int32_t) std::min<size_t>(INT32_MAX, g.n_owners * (size_t) n_expert);
            if (cpu_share_q16 != 0 && n_expert_used <= llama_moe_cache_policy_detail::state::max_zero_slots) {
                g.zero_slots = n_expert_used;
                while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1, g.zero_slots) <= budget) ++g.n_slots;
                g.cpu_share_enabled = g.n_slots >= n_expert_used;
            }
            if (!g.cpu_share_enabled) {
                g.zero_slots = 0;
                g.n_slots = 0;
                while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1, 0) <= budget) ++g.n_slots;
            }
            if (g.n_slots < n_expert_used) {
                LLAMA_LOG_WARN("%s: cache budget leaves %zu expert layers uncached because they cannot hold one token\n", __func__, g.layers.size());
                g.n_slots = 0;
                continue;
            }
            g.cache.init((int32_t) layers.size(), n_expert, g.n_slots,
                    policy == LLAMA_MOE_CACHE_POLICY_CLASSLRU ? llama_moe_cache_policy_detail::kind::classlru : llama_moe_cache_policy_detail::kind::lru);
            device_tensor_counts[g.device] += g.ref.size() * (1 + g.n_owners);
            host_layer_count += g.layers.size() * (g.cpu_share_enabled ? 5 : 1);
        }
        if (host_layer_count == 0) throw std::runtime_error("MoE cache budget is too small to hold one token");

        auto make_ctx = [](size_t n_tensors) {
            ggml_init_params params = { n_tensors * ggml_tensor_overhead(), nullptr, true };
            ggml_context_ptr ctx(ggml_init(params));
            if (!ctx) throw std::runtime_error("failed to create MoE cache tensor metadata");
            return ctx;
        };
        for (size_t id = 0; id < devices.size(); ++id) if (device_tensor_counts[id]) devices[id].ctx = make_ctx(device_tensor_counts[id]);
        ctx_host = make_ctx(host_layer_count);
        const auto buft_host = ggml_backend_cpu_buffer_type();
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        for (group & g : groups) {
            if (g.n_slots == 0) continue;
            auto & d = devices[g.device];
            for (ggml_tensor * t : g.ref) {
                ggml_tensor * bank = ggml_new_tensor_3d(d.ctx.get(), t->type, t->ne[0], t->ne[1],
                        g.n_slots + g.zero_slots + 1);
                if (bank->nb[2] != t->nb[2]) throw std::runtime_error("MoE cache expert layout is not contiguous by expert");
                ggml_format_name(bank, "moe_cache.%s", t->name);
                g.banks.push_back(bank);
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.group = (int32_t) (&g - groups.data());
                l.experts = layer_experts(model.layers[il]);
                if (l.owner != il) {
                    // Owner comes first in g.layers; reuse its cached views.
                    const layer & o = layers[l.owner];
                    for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                        auto it_binding = bindings.find(o.experts[ip]);
                        GGML_ASSERT(it_binding != bindings.end());
                        bindings[l.experts[ip]] = it_binding->second;
                    }
                } else {
                    for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                        ggml_tensor * bank = g.banks[ip];
                        ggml_tensor * cached = ggml_view_3d(d.ctx.get(), bank, bank->ne[0], bank->ne[1],
                                g.n_slots + g.zero_slots,
                                bank->nb[1], bank->nb[2], 0);
                        if (cached->type == GGML_TYPE_NVFP4_KS || cached->type == GGML_TYPE_F8_E4M3_KS || cached->type == GGML_TYPE_F8_E4M3_B128) {
                            ggml_set_input_scale(cached, ggml_get_input_scale(l.experts[ip]));
                        }
                        ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                        bindings[l.experts[ip]] = { il, (int32_t) ip, cached };
                    }
                }
                if (l.owner != il) {
                    ggml_tensor * owner_map = layers[l.owner].slot_map;
                    l.slot_map = ggml_view_2d(ctx_host.get(), owner_map, owner_map->ne[0], owner_map->ne[1],
                            owner_map->nb[1], 0);
                } else {
                    l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
                }
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                layer_of[l.slot_map] = il;
                if (g.cpu_share_enabled) {
                    l.gpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    l.cpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    l.gpu_bias_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    l.cpu_bias_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.gpu_map, "moe_cache.gpu_map-%d", il);
                    ggml_format_name(l.cpu_map, "moe_cache.cpu_map-%d", il);
                    ggml_format_name(l.gpu_bias_map, "moe_cache.gpu_bias_map-%d", il);
                    ggml_format_name(l.cpu_bias_map, "moe_cache.cpu_bias_map-%d", il);
                    share_map_of[l.gpu_map] = il;
                    share_map_of[l.cpu_map] = il;
                    share_map_of[l.gpu_bias_map] = il;
                    share_map_of[l.cpu_bias_map] = il;
                    for (ggml_tensor * map : {l.gpu_map, l.cpu_map, l.gpu_bias_map, l.cpu_bias_map}) {
                        buf_host_size += GGML_PAD(ggml_nbytes(map), alignment_host);
                    }
                }
            }
            d.buffer_size += alloc_size(g, g.n_slots, g.zero_slots);
        }

        for (device & d : devices) {
            if (!d.ctx) continue;
            d.buffer.reset(ggml_backend_alloc_ctx_tensors_from_buft(d.ctx.get(), d.buft));
            if (!d.buffer) throw std::runtime_error("failed to allocate MoE cache buffers");
            ggml_backend_buffer_clear(d.buffer.get(), 0);
            d.buffer_size = ggml_backend_buffer_get_size(d.buffer.get());
        }
        buf_host.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_host.get(), buft_host));
        if (!buf_host) throw std::runtime_error("failed to allocate MoE cache slot maps");
        ggml_backend_buffer_clear(buf_host.get(), 0xff);
        buf_host_size = ggml_backend_buffer_get_size(buf_host.get());
        // Non-owner views alias their owner's map, so every index is valid.
        for (group & g : groups) for (int32_t il : g.layers) {
            g.cache.slot_map[il] = (int32_t *) layers[il].slot_map->data;
        }
        for (layer & l : layers) if (l.gpu_bias_map) {
            const int32_t n_expert = (int32_t) l.gpu_bias_map->ne[1];
            std::fill((int32_t *) l.gpu_bias_map->data, (int32_t *) l.gpu_bias_map->data + n_expert, n_expert);
            std::fill((int32_t *) l.cpu_bias_map->data, (int32_t *) l.cpu_bias_map->data + n_expert, n_expert);
        }
        for (device & d : devices) if (d.buffer) ggml_backend_buffer_set_usage(d.buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        if (buf_host) ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (size_t i = 0; i < devices.size(); ++i) {
            const device & d = devices[i];
            if (!d.host_bytes || !d.buffer_size) continue;
            LLAMA_LOG_INFO("%s: %s MoE cache uses %.2f MiB for %.2f MiB of host experts\n", __func__,
                    ggml_backend_buft_name(d.buft), d.buffer_size / 1048576.0, d.host_bytes / 1048576.0);
            size_t n_visits = 0;
            size_t n_owners = 0;
            for (const group & g : groups) if (g.device == (int32_t) i && g.n_slots) {
                LLAMA_LOG_INFO("%s: %d layer(s), %d expert slots (%.1f%% coverage)\n", __func__,
                        g.n_owners, g.n_slots, 100.0*g.n_slots/(g.n_owners*g.ref[0]->ne[2]));
                n_visits += g.layers.size();
                n_owners += g.n_owners;
                if (g.cpu_share_enabled) {
                    LLAMA_LOG_INFO("%s: CPU-share bank rows per layer: real=%d zero=%d guard=1; requested effective share=%.6f\n",
                            __func__, g.n_slots, g.zero_slots, cpu_share_q16 / 65536.0);
                }
            }
            if (d.shared) {
                LLAMA_LOG_INFO("%s: %zu layer visits read the experts of %zu layers, one cache entry per expert\n",
                        __func__, n_visits, n_owners);
            }
        }
        LLAMA_LOG_INFO("%s: active MoE cache policy: %s\n", __func__,
                policy == LLAMA_MOE_CACHE_POLICY_CLASSLRU ? "classlru" : "lru");
    }

    ~impl() { lazy_shutdown(); log_stats(); }

    ggml_backend * backend(int32_t il) const {
        if (il < 0 || (size_t) il >= layers.size() || layers[il].group < 0) return nullptr;
        return devices[groups[layers[il].group].device].backend;
    }

    bool requires_token_geometry_maps() const { return token_geometry_maps; }

    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used) const {
        if (il < 0 || (size_t) il >= layers.size() || layers[il].group < 0) {
            ++incompatible_layer_skips;
            return nullptr;
        }
        const layer & l = layers[il];
        const group & g = groups[l.group];
        if (n_tokens <= 0 || n_tokens > max_batch) {
            ++large_batch_skips;
            return nullptr;
        }
        if (!llama_moe_cache_policy_detail::slot_map_eligible(n_tokens, n_expert_used,
                l.slot_map->ne[1], g.n_slots, max_batch)) {
            ++incompatible_layer_skips;
            return nullptr;
        }
        return l.slot_map;
    }

    llama_moe_cache::cpu_share_maps get_cpu_share_maps(int32_t il, int64_t n_tokens,
            int64_t n_expert_used) const {
        if (cpu_share_q16 == 0 || il < 0 || (size_t) il >= layers.size()) return {};
        const layer & l = layers[il];
        if (!l.gpu_map || l.group < 0) return {};
        const group & g = groups[l.group];
        if (!g.cpu_share_enabled || n_tokens <= 0 || n_tokens > max_batch ||
                n_expert_used > g.zero_slots ||
                !llama_moe_cache_policy_detail::slot_map_eligible(n_tokens, n_expert_used,
                    l.slot_map->ne[1], g.n_slots, max_batch)) return {};
        return {l.gpu_map, l.cpu_map, l.gpu_bias_map, l.cpu_bias_map};
    }

    bool periodic_candidate_parts_compatible(const group & g, const layer & l,
            int32_t expert, int32_t slot, size_t & bytes) const {
        bytes = 0;
        if (l.experts.empty() || l.experts.size() != g.banks.size() ||
                !same_layout(l.experts, g.ref) || expert < 0 || slot < 0 || slot >= g.n_slots ||
                expert >= g.cache.n_expert) return false;
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * src = l.experts[ip];
            const ggml_tensor * bank = g.banks[ip];
            if (!is_host_weight(src) || !src->data || !bank || expert >= src->ne[2]) return false;
            const size_t stride = src->nb[2];
            if (stride == 0 || bytes > SIZE_MAX - stride) return false;
            bytes += stride;
        }
        return true;
    }

    // Called after the normal scheduler synchronization at a completed T=1 eval.
    void periodic_refresh() {
        if (!periodic_enabled) return;

        std::vector<periodic_candidate> best_by_group(groups.size());
        std::vector<int32_t> protected_keys;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.cache.n_slots <= 0 || g.cache.filled_real_slots != (size_t) g.n_slots || g.cache.crf.empty()) continue;
            protected_keys.clear();
            for (int32_t il : g.layers) {
                const layer & l = layers[il];
                if (l.periodic_generation != periodic_graph_generation) continue;
                for (int32_t expert : l.periodic_selected) {
                    protected_keys.push_back(g.cache.make_key(l.owner, expert));
                }
            }
            std::sort(protected_keys.begin(), protected_keys.end());
            const int32_t victim_slot = g.cache.try_protected_victim(protected_keys);
            if (victim_slot < 0) continue;
            const int32_t victim_key = g.cache.key_of[victim_slot];
            if (victim_key < 0) continue;
            const float victim_score = g.cache.decayed_crf(g.cache.key_layer(victim_key), victim_key);

            for (int32_t il : g.layers) {
                const layer & l = layers[il];
                if (l.owner != il) continue;
                for (int32_t expert = 0; expert < g.cache.n_expert; ++expert) {
                    const size_t observed = (size_t) il*g.cache.n_expert + expert;
                    if (!periodic_observed_cpu[observed] || g.cache.slot_map[il][expert] >= 0) continue;
                    const int32_t key = g.cache.make_key(il, expert);
                    const float score = g.cache.decayed_crf(il, key);
                    if (!std::isfinite(score) || score < 1.0f) continue;

                    const float margin = score - victim_score;
                    if (!(margin > 0.0f)) continue;

                    size_t bytes = 0;
                    if (!periodic_candidate_parts_compatible(g, l, expert, victim_slot, bytes)) continue;
                    const periodic_candidate candidate{(int32_t) ig, il, expert,
                            victim_slot, victim_key, margin, bytes};
                    auto & current = best_by_group[ig];
                    if (current.group < 0 || candidate.margin > current.margin ||
                            (candidate.margin == current.margin &&
                             std::tie(candidate.layer, candidate.expert) < std::tie(current.layer, current.expert))) {
                        current = candidate;
                    }
                }
            }
        }

        std::vector<periodic_candidate> admitted;
        for (const periodic_candidate & candidate : best_by_group) {
            if (candidate.group >= 0) admitted.push_back(candidate);
        }
        std::sort(admitted.begin(), admitted.end(), [this](const periodic_candidate & a, const periodic_candidate & b) {
            if (a.margin != b.margin) return a.margin > b.margin;
            return std::tie(groups[a.group].device, a.group, a.layer, a.expert) <
                    std::tie(groups[b.group].device, b.group, b.layer, b.expert);
        });

        std::vector<size_t> remaining(devices.size(), 40u*1024u*1024u);
        std::vector<periodic_candidate> selected;
        for (const periodic_candidate & candidate : admitted) {
            const int32_t device = groups[candidate.group].device;
            if (device < 0 || (size_t) device >= remaining.size() ||
                    candidate.bytes > remaining[device]) continue;
            remaining[device] -= candidate.bytes;
            selected.push_back(candidate);
        }
        if (selected.empty()) return;

        std::vector<bool> device_written(devices.size(), false);
        for (const periodic_candidate & candidate : selected) {
            const group & g = groups[candidate.group];
            const layer & l = layers[candidate.layer];
            const int32_t device = g.device;
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const ggml_tensor * src = l.experts[ip];
                ggml_tensor * bank = g.banks[ip];
                const size_t stride = src->nb[2];
                ggml_backend_tensor_set_async(devices[device].backend, bank,
                        (const uint8_t *) src->data + (size_t) candidate.expert*stride,
                        (size_t) candidate.slot*stride, stride);
            }
            device_written[device] = true;
        }
        for (size_t id = 0; id < devices.size(); ++id) {
            if (device_written[id]) ggml_backend_synchronize(devices[id].backend);
        }

        for (const periodic_candidate & candidate : selected) {
            group & g = groups[candidate.group];
            auto & cache = g.cache;
            const int32_t old_key = cache.key_of[candidate.slot];
            if (old_key != candidate.victim_key || old_key < 0 ||
                    cache.slot_map[cache.key_layer(old_key)][cache.key_expert(old_key)] != candidate.slot ||
                    cache.slot_map[candidate.layer][candidate.expert] >= 0) {
                GGML_ABORT("periodic MoE maintenance owner state changed before publication");
            }
            cache.slot_map[cache.key_layer(old_key)][cache.key_expert(old_key)] = -1;
            const int32_t key = cache.make_key(candidate.layer, candidate.expert);
            cache.key_of[candidate.slot] = key;
            cache.slot_map[candidate.layer][candidate.expert] = candidate.slot;
            cache.replacement_published(candidate.slot);
        }
    }

    void periodic_tg_token_complete() {
        if (!periodic_track_cpu) return;
        if (++periodic_tg_tokens % 2 == 0) periodic_refresh();
    }

    // ---- LLAMA_MOE_LAZY (L2-lite): fills of a single-token decode step run on the CPU in that step; the upload goes
    // to a separate copy stream outside the graph and the slot becomes usable at the next token boundary. ----
    struct lazy_part { ggml_tensor * bank; const uint8_t * src; size_t dst_off; size_t size; };
    struct lazy_job {
        std::vector<lazy_part> parts;
        ggml_backend_event_t ev_compute = nullptr; // compute stream position at planning: last possible reader of the old slot
        ggml_backend_event_t ev_done = nullptr;    // recorded after the last chunk of all parts (never published partially)
        int32_t group = -1, slot = -1;
        size_t bytes = 0;
        size_t parts_done = 0;                     // worker: parts whose chunks are all queued
        bool issued = false;                       // worker has queued all chunks and recorded ev_done
    };
    enum lazy_mode { LAZY_PHASE = 0, LAZY_FIXED = 1, LAZY_UNPACED = 2 };
    struct lazy_counters {
        uint64_t fills = 0, bytes = 0, pending_hits = 0, extra_cpu = 0, fallbacks = 0;
        uint64_t drains = 0, deadline_waits = 0; double wait_us = 0, wait_max_us = 0;
        double bytes_cpu = 0, time_cpu_us = 0, bytes_gpu = 0, time_gpu_us = 0; uint64_t chunks = 0;
    };
    ggml_backend_sched_t cur_sched = nullptr; // set for the duration of one copy() call
    bool lazy_debug = false;                  // LLAMA_MOE_LAZY_DEBUG=1: invariant checks (abort on violation)
    int lazy_budget_overshoot_max = 0;        // MAX_FILLS is a soft budget: largest step total above it
    bool lazy_on = false;
    int lazy_dev = -1;
    ggml_backend_t lazy_backend = nullptr;
    int lazy_mode_ = LAZY_PHASE;
    double lazy_cpu_gbps = 0.0, lazy_fixed_gbps = 10.0;
    size_t lazy_chunk = 2u << 20;
    size_t lazy_cpu_chunk = 256u << 10;  // chunk size inside CPU phases (rate-limited mode)
    double lazy_credit = 0.0;            // token bucket of the CPU-phase rate (worker thread only)
    int64_t lazy_cpu_busy_us0 = 0;       // scheduler CPU-phase wall time when lazy started
    int lazy_max_fills = 0;              // LLAMA_MOE_LAZY_MAX_FILLS: lazy fills per step, 0 = unlimited
    int lazy_step_fills = 0;             // lazy fills planned in the current step
    uint64_t lazy_steps = 0, lazy_steps_budget_hit = 0; int lazy_step_fills_max = 0;
    uint64_t lazy_wait_hist[4] = {};      // drains > 5 us: < 100 us, < 1 ms, < 5 ms, >= 5 ms
    uint64_t lazy_wait_after_multi = 0; double lazy_wait_after_multi_us = 0;
    bool lazy_step_multi = false, lazy_step_cold = false; bool lazy_budget_hit_this_step = false;
    std::thread lazy_thread;
    std::mutex lazy_mu;
    std::condition_variable lazy_cv, lazy_cv_done;
    std::deque<std::shared_ptr<lazy_job>> lazy_queue;
    bool lazy_stop = false;
    std::vector<std::shared_ptr<lazy_job>> lazy_pending;                // not yet published (this token)
    std::unordered_map<int64_t, std::shared_ptr<lazy_job>> lazy_pending_slot; // (group << 32 | slot) -> latest job
    std::vector<ggml_backend_event_t> lazy_free_ev_compute, lazy_free_ev_done;
    lazy_counters lazy_cnt;          // main thread
    lazy_counters lazy_cnt_worker;   // worker thread (bytes/time per phase, chunks), read after join / under lock

    static int64_t lazy_key(int32_t group, int32_t slot) { return ((int64_t) group << 32) | (uint32_t) slot; }

    // Decides once (first share plan) whether lazy promotion is possible: env on, exactly one CUDA device with a
    // cache, no periodic maintenance. Creates the copy backend (own stream) and the worker.
    void lazy_init() {
        if (lazy_backend || lazy_dev == -2) return;
        lazy_dev = -2;
#ifdef GGML_USE_CUDA
        const char * e = getenv("LLAMA_MOE_LAZY");
        if (!e || atoi(e) == 0 || periodic_enabled) return;
        int dev = -1, n_dev = 0;
        for (const device & dv : devices) {
            if (!dv.buffer) continue;
            ++n_dev;
            for (int i = 0; i < ggml_backend_cuda_get_device_count(); ++i) {
                if (ggml_backend_cuda_buffer_type(i) == dv.buft) dev = i;
            }
        }
        if (n_dev != 1 || dev < 0) {
            LLAMA_LOG_WARN("%s: LLAMA_MOE_LAZY needs exactly one CUDA device with a MoE cache (found %d), off\n", __func__, n_dev);
            return;
        }
        // own key in the CUDA context registry (per cache instance, i.e. per llama_context), not the model's
        lazy_backend = ggml_backend_cuda_init(dev, nullptr, this);
        if (!lazy_backend) { LLAMA_LOG_WARN("%s: LLAMA_MOE_LAZY: no copy backend, off\n", __func__); return; }
        lazy_dev = dev;
        if (const char * m = getenv("LLAMA_MOE_LAZY_DMA")) {
            const std::string ms = m;
            lazy_mode_ = ms == "fixed" ? LAZY_FIXED : ms == "unpaced" ? LAZY_UNPACED : LAZY_PHASE;
        }
        if (const char * v = getenv("LLAMA_MOE_LAZY_CPU_GBPS")) lazy_cpu_gbps = std::max(0.0, atof(v));
        if (const char * v = getenv("LLAMA_MOE_LAZY_GBPS"))     lazy_fixed_gbps = std::max(0.1, atof(v));
        if (const char * v = getenv("LLAMA_MOE_LAZY_CHUNK_KIB")) lazy_chunk = (size_t) std::max(64, atoi(v)) << 10;
        if (const char * v = getenv("LLAMA_MOE_LAZY_CPU_CHUNK_KIB")) lazy_cpu_chunk = (size_t) std::max(64, atoi(v)) << 10;
        if (const char * v = getenv("LLAMA_MOE_LAZY_MAX_FILLS")) lazy_max_fills = std::max(0, atoi(v));
        lazy_cpu_busy_us0 = ggml_backend_sched_cpu_busy_us();
        if (const char * v = getenv("LLAMA_MOE_LAZY_DEBUG")) lazy_debug = atoi(v) != 0;
        lazy_on = true;
        lazy_thread = std::thread([this] { lazy_worker(); });
        LLAMA_LOG_INFO("%s: LLAMA_MOE_LAZY on (device %d, dma=%s, cpu-phase %.1f GB/s in %zu KiB pieces, fixed %.1f GB/s, chunk %zu KiB, max fills/step %d)\n", __func__,
                dev, lazy_mode_ == LAZY_PHASE ? "phase" : lazy_mode_ == LAZY_FIXED ? "fixed" : "unpaced",
                lazy_cpu_gbps, lazy_cpu_chunk >> 10, lazy_fixed_gbps, lazy_chunk >> 10, lazy_max_fills);
#endif
    }

    void lazy_worker() {
        using clk = std::chrono::steady_clock;
        lazy_counters c;
        for (;;) {
            std::shared_ptr<lazy_job> job;
            {
                std::unique_lock<std::mutex> lk(lazy_mu);
                lazy_cv.wait(lk, [&] { return lazy_stop || !lazy_queue.empty(); });
                if (lazy_queue.empty()) break;
                job = lazy_queue.front();
                lazy_queue.pop_front();
            }
            // write-after-read: everything queued on the compute stream before the plan may still read the old slot
            ggml_backend_event_wait(lazy_backend, job->ev_compute);
            for (const lazy_part & p : job->parts) {
                for (size_t off = 0; off < p.size;) {
                    if (lazy_mode_ == LAZY_UNPACED) {
                        const size_t n = std::min(lazy_chunk, p.size - off);
                        ggml_backend_tensor_set_async(lazy_backend, p.bank, p.src + off, p.dst_off + off, n);
                        c.bytes_gpu += (double) n; ++c.chunks;
                        off += n;
                        continue;
                    }
                    bool cpu_phase = false;
                    size_t n = std::min(lazy_chunk, p.size - off);
                    if (lazy_mode_ == LAZY_PHASE && ggml_backend_sched_cpu_busy()) {
                        if (lazy_cpu_gbps <= 0.0) {
                            // pause while a CPU split computes (not during a drain: then the CPU is idle)
                            while (ggml_backend_sched_cpu_busy()) std::this_thread::sleep_for(std::chrono::microseconds(5));
                        } else {
                            // token bucket: credit accrues at the CPU-phase rate only while a CPU split runs, capped at
                            // one small chunk, so the average over CPU-phase time stays <= rate and bursts stay short
                            const size_t piece = std::min(lazy_cpu_chunk, p.size - off);
                            auto last = clk::now();
                            while (ggml_backend_sched_cpu_busy() && lazy_credit < (double) piece) {
                                std::this_thread::sleep_for(std::chrono::microseconds(5));
                                const auto now = clk::now();
                                lazy_credit = std::min((double) piece, lazy_credit +
                                        std::chrono::duration<double>(now - last).count() * lazy_cpu_gbps * 1e9);
                                last = now;
                            }
                            if (ggml_backend_sched_cpu_busy()) { cpu_phase = true; n = piece; lazy_credit -= (double) piece; }
                        }
                    }
                    const auto t0 = clk::now();
                    ggml_backend_tensor_set_async(lazy_backend, p.bank, p.src + off, p.dst_off + off, n);
                    ggml_backend_synchronize(lazy_backend);
                    const double us = std::chrono::duration<double, std::micro>(clk::now() - t0).count();
                    (cpu_phase ? c.bytes_cpu : c.bytes_gpu) += (double) n;
                    (cpu_phase ? c.time_cpu_us : c.time_gpu_us) += us;
                    ++c.chunks;
                    off += n;
                    if (lazy_mode_ == LAZY_FIXED) {
                        const auto due = t0 + std::chrono::duration<double>(n / (lazy_fixed_gbps * 1e9));
                        std::this_thread::sleep_until(std::chrono::time_point_cast<clk::duration>(due));
                    }
                }
                ++job->parts_done;
            }
            if (job->parts_done != job->parts.size())
                GGML_ABORT("lazy: job for slot %d finished %zu of %zu parts", job->slot, job->parts_done, job->parts.size());
            ggml_backend_event_record(job->ev_done);
            {
                std::lock_guard<std::mutex> lk(lazy_mu);
                job->issued = true;
                lazy_cnt_worker = c;
            }
            lazy_cv_done.notify_all();
        }
        std::lock_guard<std::mutex> lk(lazy_mu);
        lazy_cnt_worker = c;
    }

    // Token boundary (strict, deterministic): every upload of the previous step is complete before any plan of the
    // next graph can use its slot. Also called before teardown.
    void lazy_drain() {
        if (lazy_pending.empty()) return;
        using clk = std::chrono::steady_clock;
        const auto t0 = clk::now();
        {
            std::unique_lock<std::mutex> lk(lazy_mu);
            lazy_cv_done.wait(lk, [&] {
                for (const auto & j : lazy_pending) if (!j->issued) return false;
                return true;
            });
        }
        for (const auto & j : lazy_pending) {
            if (!j->issued || j->parts_done != j->parts.size())
                GGML_ABORT("lazy: publishing slot %d before all parts were queued", j->slot);
            ggml_backend_event_synchronize(j->ev_done);
        }
        const double us = std::chrono::duration<double, std::micro>(clk::now() - t0).count();
        ++lazy_cnt.drains;
        if (us > 5.0) {
            ++lazy_cnt.deadline_waits; lazy_cnt.wait_us += us; lazy_cnt.wait_max_us = std::max(lazy_cnt.wait_max_us, us);
            ++lazy_wait_hist[us < 100.0 ? 0 : us < 1000.0 ? 1 : us < 5000.0 ? 2 : 3];
            // uploads of the first single-token step after a prefill/verify step (cold cache for the new context)
            if (lazy_step_cold) { ++lazy_wait_after_multi; lazy_wait_after_multi_us += us; }
        }
        for (const auto & j : lazy_pending) {
            lazy_free_ev_compute.push_back(j->ev_compute);
            lazy_free_ev_done.push_back(j->ev_done);
        }
        lazy_pending.clear();
        lazy_pending_slot.clear();
    }

    void lazy_shutdown() {
        // keyed on the backend/worker, not lazy_on: the topology guard may have switched lazy off at runtime
        if (!lazy_backend) return;
        lazy_drain();
        {
            std::lock_guard<std::mutex> lk(lazy_mu);
            lazy_stop = true;
        }
        lazy_cv.notify_all();
        if (lazy_thread.joinable()) lazy_thread.join();
        for (auto ev : lazy_free_ev_compute) ggml_backend_event_free(ev);
        for (auto ev : lazy_free_ev_done) ggml_backend_event_free(ev);
        lazy_free_ev_compute.clear(); lazy_free_ev_done.clear();
        ggml_backend_free(lazy_backend);
        lazy_backend = nullptr;
        lazy_on = false;
    }

    // Capability guard against the actual scheduler topology (more than one GPU backend in use, or the parallel
    // -sm graph split loops): lazy turns itself off for good, after publishing what is pending.
    bool lazy_topology_ok() {
        if (!lazy_on) return false;
        if (!cur_sched || ggml_backend_sched_single_gpu_sequential(cur_sched)) return true;
        lazy_drain();
        lazy_on = false;
        LLAMA_LOG_WARN("%s: LLAMA_MOE_LAZY inactive from now on: scheduler uses more than one GPU backend or parallel split loops\n", __func__);
        return false;
    }

    // LLAMA_MOE_LAZY_DEBUG: after the plan of a step, every selected expert contributes exactly once (CPU with a zero
    // GPU slot, or GPU with a valid slot that is not pending), and a lazily filled slot is referenced by no other key.
    void lazy_check_plan(const layer & l, const group & g, const int32_t * sel, size_t n_sel) const {
        const auto & plan = l.share_plan;
        for (size_t i = 0; i < n_sel; ++i) {
            const int32_t e = sel[i];
            const bool on_cpu = plan.cpu_map[e] >= 0;
            const int32_t s = plan.gpu_map[e];
            if (on_cpu) {
                if (s < g.n_slots || s >= g.n_slots + g.zero_slots)
                    GGML_ABORT("lazy debug: expert %d runs on the CPU but its GPU slot %d is not a zero slot (double contribution)", e, s);
            } else {
                if (s < 0 || s >= g.n_slots)
                    GGML_ABORT("lazy debug: expert %d has neither a CPU assignment nor a real GPU slot (%d)", e, s);
                if (lazy_pending_slot.count(lazy_key(l.group, s)))
                    GGML_ABORT("lazy debug: expert %d reads slot %d whose upload is still pending", e, s);
            }
        }
    }

    void lazy_check_slot_owner(const group & g, int32_t gi, int32_t slot, int32_t owner, int32_t expert) const {
        if (g.cache.key_of[slot] != g.cache.make_key(owner, expert))
            GGML_ABORT("lazy debug: slot %d of group %d not owned by the filled expert", slot, gi);
        for (int32_t il : g.layers) {
            const int32_t * sm = g.cache.slot_map[layers[il].owner];
            if (!sm) continue;
            for (int32_t e = 0; e < g.cache.n_expert; ++e) {
                if (sm[e] == slot && !(layers[il].owner == owner && e == expert))
                    GGML_ABORT("lazy debug: slot %d still mapped by layer %d expert %d before the overwrite", slot, layers[il].owner, e);
            }
        }
    }

    // Moves expert e of this step from its GPU slot to the CPU path (zero slot on the GPU side), like a CPU-share miss.
    static bool lazy_to_cpu(llama_moe_cache_policy_detail::state::cpu_share_plan & plan, int32_t e,
            int32_t n_slots, int32_t zero_slots) {
        uint64_t used = 0;
        for (const auto & c : plan.cpu) {
            const int32_t z = c.slot - n_slots;
            if (z >= 0 && z < 64) used |= UINT64_C(1) << z;
        }
        int32_t z = 0;
        while (z < zero_slots && z < 64 && (used & (UINT64_C(1) << z))) ++z;
        if (z >= zero_slots || z >= 64) return false;
        plan.cpu.push_back({e, n_slots + z});
        plan.cpu_map[e] = e;
        plan.gpu_map[e] = n_slots + z;
        plan.cpu_bias_map[e] = e;
        plan.gpu_bias_map[e] = (int32_t) plan.gpu_bias_map.size();
        return true;
    }

    // After the share plan of a single-token step: fills -> CPU + queued upload; hits on slots still pending -> CPU.
    void lazy_apply(layer & l, group & g, const device & d) {
        auto & plan = l.share_plan;
        // hits on a slot whose upload of this step has not been published yet
        for (size_t e = 0; e < plan.gpu_map.size(); ++e) {
            const int32_t s = plan.gpu_map[e];
            if (s < 0 || s >= g.n_slots || plan.cpu_map[e] >= 0) continue;
            if (!lazy_pending_slot.count(lazy_key(l.group, s))) continue;
            bool is_fill = false;
            for (const auto & f : plan.fills) is_fill |= f.expert == (int32_t) e;
            if (is_fill) continue;
            if (lazy_to_cpu(plan, (int32_t) e, g.n_slots, g.zero_slots)) {
                ++lazy_cnt.pending_hits; ++lazy_cnt.extra_cpu;
                if (plan.n_hit) --plan.n_hit;
            } else {
                // no zero slot left: wait for the pending upload instead (strict, keeps the GPU slot valid)
                ++lazy_cnt.fallbacks;
                lazy_drain();
            }
        }
        std::vector<llama_moe_cache_policy_detail::state::fill> keep;
        for (const auto & f : plan.fills) {
            if (lazy_free_ev_compute.empty()) {
                if (ggml_backend_event_t ev = ggml_backend_event_new(d.backend)) lazy_free_ev_compute.push_back(ev);
            }
            if (lazy_free_ev_done.empty()) {
                if (ggml_backend_event_t ev = ggml_backend_event_new(lazy_backend)) lazy_free_ev_done.push_back(ev);
            }
            if (lazy_free_ev_compute.empty() || lazy_free_ev_done.empty()) {
                // no events: synchronous old path for this fill (never publish without a completion event)
                if (lazy_pending_slot.count(lazy_key(l.group, f.slot))) lazy_drain();
                keep.push_back(f); ++lazy_cnt.fallbacks; continue;
            }
            if (!lazy_to_cpu(plan, f.expert, g.n_slots, g.zero_slots)) {
                // old path for this fill (compute stream); a pending upload into the same slot must land first
                if (lazy_pending_slot.count(lazy_key(l.group, f.slot))) lazy_drain();
                keep.push_back(f); ++lazy_cnt.fallbacks; continue;
            }
            auto job = std::make_shared<lazy_job>();
            job->group = l.group; job->slot = f.slot;
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const ggml_tensor * w = l.experts[ip];
                const size_t es = w->nb[2];
                job->parts.push_back({ g.banks[ip], (const uint8_t *) w->data + (size_t) f.expert*es, (size_t) f.slot*es, es });
                job->bytes += es;
            }
            if (lazy_debug) lazy_check_slot_owner(g, l.group, f.slot, l.owner, f.expert);
            job->ev_compute = lazy_free_ev_compute.back(); lazy_free_ev_compute.pop_back();
            job->ev_done = lazy_free_ev_done.back(); lazy_free_ev_done.pop_back();
            ggml_backend_event_record(job->ev_compute);
            lazy_pending.push_back(job);
            lazy_pending_slot[lazy_key(l.group, f.slot)] = job;
            {
                std::lock_guard<std::mutex> lk(lazy_mu);
                lazy_queue.push_back(job);
            }
            lazy_cv.notify_one();
            ++lazy_cnt.fills; ++lazy_cnt.extra_cpu; lazy_cnt.bytes += job->bytes;
            ++lazy_step_fills;
        }
        plan.fills = std::move(keep);
    }

    void lazy_log() const {
        if (!lazy_backend && !lazy_cnt.fills) return;
        const lazy_counters & w = lazy_cnt_worker;
        LLAMA_LOG_INFO("llama_moe_cache: lazy fills=%llu (%.1f MiB) extra CPU experts=%llu (pending hits %llu) fallbacks=%llu\n",
                (unsigned long long) lazy_cnt.fills, lazy_cnt.bytes / 1048576.0, (unsigned long long) lazy_cnt.extra_cpu,
                (unsigned long long) lazy_cnt.pending_hits, (unsigned long long) lazy_cnt.fallbacks);
        LLAMA_LOG_INFO("llama_moe_cache: lazy token-boundary drains=%llu deadline waits=%llu (%.2f ms total, max %.0f us)\n",
                (unsigned long long) lazy_cnt.drains, (unsigned long long) lazy_cnt.deadline_waits,
                lazy_cnt.wait_us / 1e3, lazy_cnt.wait_max_us);
        const double cpu_wall_us = (double) (ggml_backend_sched_cpu_busy_us() - lazy_cpu_busy_us0);
        LLAMA_LOG_INFO("llama_moe_cache: lazy upload chunks=%llu, CPU phase %.1f MiB (avg %.2f GB/s over %.0f ms CPU-phase wall time, chunk speed %.1f GB/s), GPU phase %.1f MiB (chunk speed %.1f GB/s)%s\n",
                (unsigned long long) w.chunks,
                w.bytes_cpu / 1048576.0, cpu_wall_us > 0 ? w.bytes_cpu / cpu_wall_us / 1e3 : 0.0, cpu_wall_us / 1e3,
                w.time_cpu_us > 0 ? w.bytes_cpu / w.time_cpu_us / 1e3 : 0.0,
                w.bytes_gpu / 1048576.0, w.time_gpu_us > 0 ? w.bytes_gpu / w.time_gpu_us / 1e3 : 0.0,
                lazy_mode_ == LAZY_UNPACED ? " (unpaced: no per-chunk timing)" : "");
        if (lazy_max_fills > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: lazy MAX_FILLS=%d is a soft per-step budget: largest overshoot %d fills (one layer's fills complete the step)\n",
                    lazy_max_fills, lazy_budget_overshoot_max);
        }
        LLAMA_LOG_INFO("llama_moe_cache: lazy steps with fills=%llu, max fills/step=%d, steps at fill budget=%llu; waits <100us/<1ms/<5ms/>=5ms = %llu/%llu/%llu/%llu, after prefill/verify %llu (%.2f ms)\n",
                (unsigned long long) lazy_steps, lazy_step_fills_max, (unsigned long long) lazy_steps_budget_hit,
                (unsigned long long) lazy_wait_hist[0], (unsigned long long) lazy_wait_hist[1],
                (unsigned long long) lazy_wait_hist[2], (unsigned long long) lazy_wait_hist[3],
                (unsigned long long) lazy_wait_after_multi, lazy_wait_after_multi_us / 1e3);
    }

    void begin_compute(bool track_single_token_decode) {
        lazy_drain(); // LLAMA_MOE_LAZY: previous step's uploads become visible only here, complete
        if (lazy_on) {
            if (lazy_step_fills) { ++lazy_steps; lazy_step_fills_max = std::max(lazy_step_fills_max, lazy_step_fills); }
            if (lazy_max_fills > 0 && lazy_step_fills > lazy_max_fills)
                lazy_budget_overshoot_max = std::max(lazy_budget_overshoot_max, lazy_step_fills - lazy_max_fills);
            if (lazy_budget_hit_this_step) ++lazy_steps_budget_hit;
            lazy_step_cold = lazy_step_multi;
            lazy_step_multi = false; lazy_budget_hit_this_step = false;
            lazy_step_fills = 0;
        }
        if (periodic_enabled && ++periodic_graph_generation == 0) ++periodic_graph_generation;
        periodic_track_cpu = periodic_enabled && track_single_token_decode;
        for (layer & l : layers) l.share_planned = false;
    }

    ggml_tensor * get_experts(const ggml_tensor * t) const {
        auto it = bindings.find(t ? weight_of(t) : t);
        return it == bindings.end() ? nullptr : it->second.cached;
    }

    size_t copy_expert_range(ggml_backend * backend, const ggml_tensor * src, ggml_tensor * dst,
            int32_t first_expert, size_t max_experts, int64_t n_tokens) {
#ifdef GGML_USE_CUDA
        if (!backend || !src || !dst || !src->buffer || !dst->buffer ||
                !ggml_backend_is_cuda(backend) || n_tokens <= max_batch) return 0;
        auto it_binding = bindings.find(weight_of(src));
        if (it_binding == bindings.end()) return 0;
        const binding & b = it_binding->second;
        if (b.layer < 0 || (size_t) b.layer >= layers.size()) return 0;
        const layer & l = layers[b.layer];
        if (l.group < 0 || (size_t) l.group >= groups.size() || b.part < 0 ||
                (size_t) b.part >= l.experts.size() || weight_of(l.experts[b.part]) != weight_of(src)) return 0;
        const group & g = groups[l.group];
        if (g.device < 0 || (size_t) g.device >= devices.size() || (size_t) b.part >= g.banks.size()) return 0;
        const device & d = devices[g.device];
        if (backend != d.backend || d.model_device < 0 ||
                d.buft != ggml_backend_cuda_buffer_type(d.model_device) ||
                ggml_backend_get_default_buffer_type(backend) != d.buft ||
                ggml_backend_buffer_get_type(dst->buffer) != d.buft) return 0;
        ggml_tensor * bank = g.banks[b.part];
        if (!bank || !bank->buffer || ggml_backend_buffer_get_type(bank->buffer) != d.buft ||
                !ggml_backend_buffer_is_host(src->buffer) ||
                ggml_backend_buffer_get_usage(src->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) return 0;
        if (src->ne[2] != g.cache.n_expert || src->ne[3] != 1 ||
                first_expert < 0 || first_expert >= g.cache.n_expert || max_experts == 0) return 0;
        const size_t available = (size_t) (g.cache.n_expert - first_expert);
        max_experts = std::min(max_experts, available);

        if (src->type != dst->type || src->ne[0] != dst->ne[0] || src->ne[1] != dst->ne[1] ||
                src->ne[2] != dst->ne[2] || src->ne[3] != dst->ne[3]) return 0;
        for (int i = 0; i < GGML_MAX_DIMS; ++i) {
            if (src->nb[i] != dst->nb[i]) return 0;
        }
        const size_t row_bytes = ggml_row_size(src->type, src->ne[0]);
        const size_t type_bytes = ggml_type_size(src->type);
        const int64_t block = ggml_blck_size(src->type);
        if (row_bytes == 0 || type_bytes == 0 || block <= 0 || src->ne[0] % block != 0 ||
                src->ne[1] <= 0 || src->ne[2] <= 0 || bank->ne[2] <= 0 ||
                src->nb[0] != type_bytes || src->nb[1] != row_bytes) return 0;
        const size_t expert_size = src->nb[2];
        const size_t bank_extent = ggml_nbytes(bank);
        const size_t dst_extent = ggml_nbytes(dst);
        if (expert_size == 0 || bank->type != src->type ||
                bank->ne[0] != src->ne[0] || bank->ne[1] != src->ne[1] ||
                bank->ne[2] < (int64_t) ((size_t) g.cache.n_slots + (size_t) g.zero_slots + 1) || bank->ne[3] != 1 ||
                bank->nb[0] != src->nb[0] || bank->nb[1] != src->nb[1] || bank->nb[2] != expert_size) return 0;
        if (!src->data || !dst->data || !bank->data || !g.cache.slot_map[b.layer]) return 0;

        const int32_t * slots = g.cache.slot_map[b.layer];
        const int32_t first_slot = slots[first_expert];
        if (first_slot < 0 || first_slot >= g.cache.n_slots) return 0;
        size_t n = 1;
        while (n < max_experts && (int64_t) slots[first_expert + (int32_t) n] == (int64_t) first_slot + n) ++n;
        if ((size_t) first_slot + n > (size_t) g.cache.n_slots) return 0;
        const size_t src_offset = (size_t) first_slot * expert_size;
        const size_t dst_offset = (size_t) first_expert * expert_size;
        const size_t copy_size = n * expert_size;
        if (src_offset > bank_extent || copy_size > bank_extent - src_offset ||
                dst_offset > dst_extent || copy_size > dst_extent - dst_offset ||
                copy_size > (size_t) INT64_MAX) return 0;

        ggml_tensor src_bytes = *bank;
        ggml_tensor dst_bytes = *dst;
        auto set_byte_view = [](ggml_tensor & view, const ggml_tensor & parent, size_t offset, size_t bytes) {
            view = parent;
            view.type = GGML_TYPE_I8;
            view.ne[0] = (int64_t) bytes;
            view.ne[1] = view.ne[2] = view.ne[3] = 1;
            view.nb[0] = 1;
            view.nb[1] = view.nb[2] = view.nb[3] = bytes;
            view.data = (uint8_t *) parent.data + offset;
            view.view_src = nullptr;
        };
        set_byte_view(src_bytes, *bank, src_offset, copy_size);
        set_byte_view(dst_bytes, *dst, dst_offset, copy_size);
        ggml_backend_tensor_copy_async(backend, backend, &src_bytes, &dst_bytes);
        return n;
#else
        GGML_UNUSED(backend);
        GGML_UNUSED(src);
        GGML_UNUSED(dst);
        GGML_UNUSED(first_expert);
        GGML_UNUSED(max_experts);
        GGML_UNUSED(n_tokens);
        return 0;
#endif
    }


    bool copy(ggml_backend * backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph,
            ggml_backend_sched_copy_phase phase) {
        auto it_share = share_map_of.find(src);
        if (it_share != share_map_of.end()) {
            if (phase == GGML_BACKEND_SCHED_COPY_PHASE_QUERY) return true;
            const int32_t il = it_share->second;
            layer & l = layers[il];
            group & g = groups[l.group];
            const device & d = devices[g.device];
            if (!l.share_planned) {
                if (backend != d.backend) {
                    GGML_ABORT("CPU-share map callback ran outside its cache backend for layer %d", il);
                }
                const ggml_tensor * lookup = nullptr;
                const ggml_tensor * repeated_map = nullptr;
                for (int i = 0; i < ggml_graph_n_nodes(graph) && !lookup; ++i) {
                    const ggml_tensor * node = ggml_graph_node(graph, i);
                    if (node->op == GGML_OP_REPEAT && node->src[0] == dst) repeated_map = node;
                    if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) lookup = node;
                    if (node->op == GGML_OP_GET_ROWS && repeated_map && node->src[0] == repeated_map) lookup = node;
                }
                GGML_ASSERT(lookup && "MoE CPU-share map must feed GET_ROWS");
                const ggml_tensor * selected = lookup->src[1];
                auto view_root = [](const ggml_tensor * tensor) {
                    while (tensor && tensor->view_src) tensor = tensor->view_src;
                    return tensor;
                };
                const ggml_tensor * selected_root = view_root(selected);
                for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
                    const ggml_tensor * node = ggml_graph_node(graph, i);
                    const bool produces_selected = node == selected_root && node->op != GGML_OP_NONE;
                    const bool is_view = node->op == GGML_OP_VIEW || node->op == GGML_OP_RESHAPE ||
                            node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE;
                    const bool writes_selected = node != selected_root && !is_view &&
                            view_root(node) == selected_root;
                    if (produces_selected || writes_selected) {
                        GGML_ABORT("MoE experts for layer %d are selected in the same scheduler split as the cache lookup", il);
                    }
                }
                int64_t n_tokens = 0;
                int64_t selected_per_token = 0;
                if (!llama_moe_cache_policy_detail::recover_selected_geometry(lookup,
                        g.cache.n_expert, selected_per_token, n_tokens) || n_tokens > max_batch) {
                    GGML_ABORT("Unable to recover MoE CPU-share token geometry for layer %d", il);
                }
                const ggml_tensor * selected_storage = selected->view_src ? selected->view_src : selected;
                if (!selected_storage->buffer) GGML_ABORT("CPU-share selected IDs have no backing buffer for layer %d", il);
                ids.resize(ggml_nelements(selected));
                const auto * selected_buft = ggml_backend_buffer_get_type(selected_storage->buffer);
                if (selected_buft == d.buft) {
                    ggml_backend_tensor_get_async(d.backend, selected, ids.data(), 0, ggml_nbytes(selected));
                    ggml_backend_synchronize(d.backend);
                } else if (ggml_backend_buffer_is_host(selected_storage->buffer)) {
                    ggml_backend_tensor_get(selected, ids.data(), 0, ggml_nbytes(selected));
                } else {
                    GGML_ABORT("CPU-share selected IDs use unsupported buffer type for layer %d", il);
                }
                lazy_init();
                // LLAMA_MOE_LAZY_MAX_FILLS: once this step's upload budget is used, plan the remaining layers of
                // the step with share 1.0 (all misses on the CPU, no new fills). Depends only on the IDs.
                double plan_share = cpu_share;
                if (lazy_on && n_tokens == 1 && lazy_max_fills > 0 && lazy_step_fills >= lazy_max_fills) {
                    plan_share = 1.0;
                    lazy_budget_hit_this_step = true;
                }
                if (lazy_on && n_tokens > 1) lazy_step_multi = true;
                if (!g.cache.plan_with_cpu_share(l.owner, ids.data(), ids.size(), n_tokens, selected_per_token,
                        plan_share, g.zero_slots, l.share_plan, l.owner == il)) {
                    GGML_ABORT("Unable to plan MoE CPU-share assignments for layer %d", il);
                }
                if (periodic_track_cpu && n_tokens == 1) {
                    l.periodic_generation = periodic_graph_generation;
                    l.periodic_selected = g.cache.uniq;
                    for (const auto & miss : l.share_plan.cpu) {
                        periodic_observed_cpu[(size_t) l.owner*g.cache.n_expert + miss.expert] = 1;
                    }
                }
                const size_t n_fills_planned = l.share_plan.fills.size();
                if (lazy_on && n_tokens == 1 && lazy_topology_ok()) {
                    lazy_apply(l, g, d);
                    if (lazy_debug) lazy_check_plan(l, g, ids.data(), ids.size());
                } else if (lazy_on && !lazy_pending.empty()) {
                    lazy_drain(); // multi-token step (verify/PP): old path, nothing may stay pending
                }
                auto store_map = [&](ggml_tensor * tensor, const std::vector<int32_t> & values) {
                    GGML_ASSERT(tensor && values.size() == (size_t) tensor->ne[1]);
                    std::memcpy(tensor->data, values.data(), ggml_nbytes(tensor));
                };
                store_map(l.gpu_map, l.share_plan.gpu_map);
                store_map(l.cpu_map, l.share_plan.cpu_map);
                store_map(l.gpu_bias_map, l.share_plan.gpu_bias_map);
                store_map(l.cpu_bias_map, l.share_plan.cpu_bias_map);
                l.share_planned = true;

                size_t bytes = 0;
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const ggml_tensor * w = l.experts[ip];
                    ggml_tensor * bank = g.banks[ip];
                    const size_t expert_size = w->nb[2];
                    for (size_t i = 0; i < l.share_plan.fills.size();) {
                        size_t n = 1;
                        while (i+n < l.share_plan.fills.size() &&
                                l.share_plan.fills[i+n].expert == l.share_plan.fills[i].expert + (int32_t) n &&
                                l.share_plan.fills[i+n].slot == l.share_plan.fills[i].slot + (int32_t) n) ++n;
                        ggml_backend_tensor_set_async(d.backend, bank,
                                (const uint8_t *) w->data + l.share_plan.fills[i].expert*expert_size,
                                l.share_plan.fills[i].slot*expert_size, n*expert_size);
                        bytes += n*expert_size;
                        i += n;
                    }
                }
                stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
                st.hits += l.share_plan.n_hit;
                st.gpu_fills += n_fills_planned;
                st.cpu_serviced_unique_misses += l.share_plan.cpu.size();
                st.evictions += l.share_plan.n_eviction;
                st.logical_uploaded_bytes += bytes;
            }
            const ggml_tensor * map = src;
            GGML_ASSERT(ggml_nbytes(map) == ggml_nbytes(dst));
            if (dst != map) ggml_backend_tensor_set_async(backend, dst, map->data, 0, ggml_nbytes(map));
            return true;
        }
        auto it = layer_of.find(src);
        if (it == layer_of.end()) return false;
        if (phase == GGML_BACKEND_SCHED_COPY_PHASE_QUERY) return true;
        const int32_t il = it->second;
        layer & l = layers[il];
        group & g = groups[l.group];
        const device & d = devices[g.device];
        GGML_ASSERT(backend == d.backend);
        const ggml_tensor * lookup = nullptr;
        const ggml_tensor * repeated_map = nullptr;
        for (int i = 0; i < ggml_graph_n_nodes(graph) && !lookup; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_REPEAT && node->src[0] == dst) repeated_map = node;
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) lookup = node;
            if (node->op == GGML_OP_GET_ROWS && repeated_map && node->src[0] == repeated_map) lookup = node;
        }
        GGML_ASSERT(lookup && "MoE cache slot map must feed GET_ROWS");
        const ggml_tensor * selected = lookup->src[1];
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == selected || node == selected->view_src) {
                GGML_ABORT("MoE experts for layer %d are selected in the same scheduler split as the cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(selected));
        int64_t n_tokens = 1;
        int64_t selected_per_token = 0;
        if (g.cache.policy == llama_moe_cache_policy_detail::kind::classlru &&
                (!llama_moe_cache_policy_detail::recover_selected_geometry(lookup,
                    g.cache.n_expert, selected_per_token, n_tokens) || n_tokens > max_batch)) {
            GGML_ABORT("Unable to recover MoE cache token geometry for layer %d", il);
        }
        ids.resize(ggml_nelements(selected));
        ggml_backend_tensor_get_async(backend, selected, ids.data(), 0, ggml_nbytes(selected));
        ggml_backend_synchronize(backend);
        size_t n_hit = 0;
        size_t n_eviction = 0;
        // LLAMA_MOE_LAZY: this plan may hit or evict a slot whose upload is still pending; publish first
        if (lazy_on && !lazy_pending.empty()) lazy_drain();
        if (!g.cache.plan(l.owner, ids.data(), ids.size(), n_tokens, fills, n_hit, n_eviction, l.owner == il)) {
            GGML_ABORT("MoE cache slot count is smaller than the routed expert set");
        }
        if (periodic_track_cpu && n_tokens == 1) {
            l.periodic_generation = periodic_graph_generation;
            l.periodic_selected = g.cache.uniq;
        }
        size_t bytes = 0;
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w = l.experts[ip];
            ggml_tensor * bank = g.banks[ip];
            const size_t expert_size = w->nb[2];
            for (size_t i = 0; i < fills.size();) {
                size_t n = 1;
                while (i+n < fills.size() && fills[i+n].expert == fills[i].expert + (int32_t)n &&
                        fills[i+n].slot == fills[i].slot + (int32_t)n) ++n;
                ggml_backend_tensor_set_async(backend, bank, (const uint8_t *) w->data + fills[i].expert*expert_size,
                        fills[i].slot*expert_size, n*expert_size);
                bytes += n*expert_size;
                i += n;
            }
        }
        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits += n_hit;
        st.gpu_fills += fills.size();
        st.evictions += n_eviction;
        st.logical_uploaded_bytes += bytes;
        // Upload the owner's map into this visit's slot map tensor.
        ggml_backend_tensor_set_async(backend, dst, g.cache.slot_map[l.owner], 0, ggml_nbytes(src));
        return true;
    }

    std::map<ggml_backend_buffer_type *, size_t> memory_breakdown() const {
        std::map<ggml_backend_buffer_type *, size_t> res;
        for (const device & d : devices) {
            if (d.buffer) res[d.buft] += ggml_backend_buffer_get_size(d.buffer.get());
        }
        if (buf_host) res[ggml_backend_buffer_get_type(buf_host.get())] += ggml_backend_buffer_get_size(buf_host.get());
        return res;
    }

    void log_stats() const {
        lazy_log();
        auto log = [](const char * name, const stats & s) {
            const size_t unique_keys = s.hits + s.gpu_fills + s.cpu_serviced_unique_misses;
            if (unique_keys) LLAMA_LOG_INFO("llama_moe_cache: %s hits=%zu gpu_fills=%zu cpu_serviced_unique_misses=%zu unique_keys=%zu unique_key_hit_rate=%.2f%% logical_uploaded_bytes=%zu\n",
                    name, s.hits, s.gpu_fills, s.cpu_serviced_unique_misses, unique_keys,
                    100.0*s.hits/unique_keys, s.logical_uploaded_bytes);
        };
        size_t actual_size = buf_host_size;
        for (const device & d : devices) actual_size += d.buffer_size;
        LLAMA_LOG_INFO("llama_moe_cache: requested %.2f MiB, allocated %.2f MiB\n",
                requested_size / 1048576.0, actual_size / 1048576.0);
        log("ubatch <= 8", stats_small);
        log("ubatch 9-32", stats_large);
        if (large_batch_skips || incompatible_layer_skips) {
            LLAMA_LOG_INFO("llama_moe_cache: skipped %zu large-batch and %zu ineligible layer accesses\n",
                    large_batch_skips, incompatible_layer_skips);
        }
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model,
        const std::vector<ggml_backend *> & backends,
        const std::vector<ggml_backend_buffer_type *> & bufts, size_t size,
        enum llama_moe_cache_policy policy, float cpu_share)
        : pimpl(new impl(model, backends, bufts, size, policy, cpu_share)) {}

llama_moe_cache::~llama_moe_cache() = default;
ggml_backend * llama_moe_cache::backend(int32_t il) const { return pimpl->backend(il); }
bool llama_moe_cache::requires_token_geometry_maps() const { return pimpl->requires_token_geometry_maps(); }
ggml_tensor * llama_moe_cache::get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used) const { return pimpl->get_slot_map(il, n_tokens, n_expert_used); }
llama_moe_cache::cpu_share_maps llama_moe_cache::get_cpu_share_maps(int32_t il, int64_t n_tokens, int64_t n_expert_used) const { return pimpl->get_cpu_share_maps(il, n_tokens, n_expert_used); }
void llama_moe_cache::begin_compute(bool track_single_token_decode) { pimpl->begin_compute(track_single_token_decode); }
void llama_moe_cache::periodic_tg_token_complete() { pimpl->periodic_tg_token_complete(); }
ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * t) const { return pimpl->get_experts(t); }
bool llama_moe_cache::copy(ggml_backend * backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph,
        ggml_backend_sched_copy_phase phase, ggml_backend_sched_t sched) {
    pimpl->cur_sched = sched;
    const bool res = pimpl->copy(backend, src, dst, graph, phase);
    pimpl->cur_sched = nullptr;
    return res;
}
size_t llama_moe_cache::copy_expert_range(ggml_backend * backend, const ggml_tensor * src, ggml_tensor * dst,
        int32_t first_expert, size_t max_experts, int64_t n_tokens) {
    return pimpl->copy_expert_range(backend, src, dst, first_expert, max_experts, n_tokens);
}
int64_t llama_moe_cache::copy_expert_range_min_tokens() const {
    return llama_moe_cache_policy_detail::state::max_batch + 1;
}
std::map<ggml_backend_buffer_type *, size_t> llama_moe_cache::memory_breakdown() const { return pimpl->memory_breakdown(); }
