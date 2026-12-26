//
// Copyright (C) 2023-2025 The llama.cpp authors
// Copyright (C) 2024-2025 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//


#ifdef GGML_NUMA_SHARD
#include "llama-numa.h"
#include "llama-impl.h"
#include "llama-model.h"
#include "llama-hparams.h"
#include "ggml.h"
#include "ggml-numa.h"
#include "ggml-backend-impl.h"
#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#include <pthread.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

// Resynchronize node copies after a write outside graph copy replication.
// K-shift changes only K; cache clear and state restore change both K and V.
void llama_numa_resync_kv(llama_kv_cache & cache, bool with_v) {
    if (cache.numa_copy_bufs.empty()) {
        return;
    }
    for (auto * t : cache.k_l) ggml_numa_tensor_resync(t);
    if (with_v) {
        for (auto * t : cache.v_l) ggml_numa_tensor_resync(t);
    }
}

// Clear tensor copy tables before freeing the node buffers they reference.
// Also handles partially initialized copies during allocation failure or exception unwinding.
void llama_numa_free_kv_copies(llama_kv_cache & cache) {
    for (struct ggml_context * ctx : cache.ctxs) {
        for (struct ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
            ggml_numa_tensor_clear_copies(t);
        }
    }
    for (auto & mb : cache.numa_copy_bufs) {
        for (size_t n = 1; n < mb.node_base.size(); ++n) { // node 0 aliases the original buffer
            ggml_numa_free(mb.node_base[n], mb.size);
        }
    }
    cache.numa_copy_bufs.clear();
}

// Must run before the model's original contexts and buffers are freed.
void llama_numa_free_model_copies(llama_model & model) {
    for (struct ggml_context * ctx : model.ctxs) {
        for (struct ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
            ggml_numa_tensor_clear_copies(t);
        }
    }
    // the requantized output head (-mtprot) is created outside model.ctxs
    if (model.output_mtp_ptr) {
        ggml_numa_tensor_clear_copies(model.output_mtp_ptr.get());
    }
    ggml_numa_free(model.numa_weight_copy, model.numa_weight_copy_size);
    model.numa_weight_copy = nullptr;
    model.numa_weight_copy_size = 0;
    model.numa_weights_placed = false;
}

// --numa shard: placement of the per-step delta-net checkpoints. The fused delta-net op writes each step's state
// from the threads that own each head range; the restore copies node k's 1/n_nodes byte share with node k's
// threads, and the active state is placed by equal head ranges. When the writer partition of node k's threads is
// exactly the k-th equal head range, those pages of every step are bound to node k; otherwise they are left where
// they are. On allocation the bind comes before the clear, so pages fault on their node; on reuse the bind
// migrates them with their contents (best effort). n_threads = batch threads (per-step saves run in batches).
llama_ckpt_numa_plan llama_per_step_numa_bind(llama_kv_cache::gpu_checkpoint & ckpt, const llama_model & model,
        int max_tokens, int n_threads, const char * when) {
    llama_ckpt_numa_plan plan;
    plan.when = when;
    plan.n_threads = n_threads;
    plan.steps = max_tokens - 1;
    const int n_nodes = ggml_numa_shard_active() ? ggml_numa_node_count() : 1;
    plan.n_nodes = n_nodes;
    if (n_nodes <= 1 || max_tokens <= 1) {
        return plan;
    }
    ckpt.per_step_numa_threads = n_threads;
    const int num_v_heads = model.hparams.ssm_dt_rank;
    const int head_v_dim  = num_v_heads > 0 ? (int) (model.hparams.ssm_d_inner / num_v_heads) : 0;
    const char * skip = nullptr;
    if (num_v_heads <= 0 || head_v_dim <= 0) {
        skip = "no delta-net heads";
    } else if (n_threads <= 0) {
        skip = "thread count unknown";
    } else if (num_v_heads % n_nodes != 0) {
        skip = "head count not divisible by the node count";
    }
    // Match the single-sequence checkpoint writer selected in ggml and IQK.
    // Query ggml since llama may be compiled with different CPU flags.
    const bool split_rows = llm_arch_uses_gated_delta_net(model.arch) &&
            (head_v_dim == 64 || head_v_dim == 128) && ggml_cpu_has_avx512() && ggml_cpu_has_avx2();
    for (int n = 0; n < n_nodes && !skip; ++n) {
        int first = -1, cnt = 0;
        for (int t = 0; t < n_threads; ++t) {
            if (ggml_numa_node_for_thread(t, n_threads) == n) { if (first < 0) first = t; ++cnt; }
        }
        if (cnt == 0) {
            skip = "node has no writer threads";
            break;
        }
        if (split_rows) {
            // Proportional row blocks put each node boundary exactly between
            // heads when both heads and workers divide evenly across nodes.
            if (cnt * n_nodes != n_threads) {
                skip = "unequal numbers of writer threads per node";
            }
            continue;
        }
        // KDA, other ISAs and the ggml fallbacks save whole heads. The AVX2
        // row-split path runs only when no checkpoint steps are saved.
        const int heads_per_thread = (num_v_heads + n_threads - 1) / n_threads;
        const int h0 = std::min(first * heads_per_thread, num_v_heads);
        const int h1 = std::min((first + cnt) * heads_per_thread, num_v_heads);
        if (h0 != num_v_heads * n / n_nodes || h1 != num_v_heads * (n + 1) / n_nodes) {
            skip = "writer head ranges differ from the equal split used by restore";
        }
    }
    if (skip) {
        LLAMA_LOG_INFO("%s: NUMA shard (%s): per-step checkpoints not bound%s: %s (%d threads)\n", __func__, when,
                ckpt.per_step_numa_bound ? ", earlier placement kept" : "", skip, n_threads);
        return plan;
    }

    const uintptr_t pg = (uintptr_t) ggml_numa_page_size();
    plan.pg = pg;
    auto rd = [pg](uintptr_t a) { return a & ~(pg - 1); };
    auto ru = [pg](uintptr_t a) { return (a + pg - 1) & ~(pg - 1); };
    const size_t head_bytes = model.hparams.nemochonk_gdp_householder_count > 0
        ? ckpt.per_step_ssm_state_size / num_v_heads * sizeof(float)
        : (size_t) head_v_dim * head_v_dim * sizeof(float);
    const size_t step_bytes = (size_t) num_v_heads * head_bytes;
    for (const auto & per_layer : ckpt.per_step_ssm) {
        // unsplit host tensors only (split recurrent state lives on other backends)
        if (per_layer.size() != 1) continue;
        const ggml_tensor * t = per_layer.front();
        if (!t || !t->data || !t->buffer || !ggml_backend_buffer_is_host(t->buffer) ||
                ggml_nbytes(t) != (size_t) (max_tokens - 1) * step_bytes) {
            continue;
        }
        for (int st = 0; st < max_tokens - 1; ++st) {
            const uintptr_t base = (uintptr_t) t->data + (size_t) st * step_bytes;
            for (int n = 0; n < n_nodes; ++n) {
                const uintptr_t s0 = base + (size_t) (num_v_heads * n / n_nodes) * head_bytes;
                const uintptr_t s1 = base + (size_t) (num_v_heads * (n + 1) / n_nodes) * head_bytes;
                // a page across an internal boundary goes to the earlier node (as for the state); pages shared
                // with the neighbouring step or tensor are left alone
                const uintptr_t a0 = ru(s0);
                const uintptr_t a1 = n + 1 == n_nodes ? rd(s1) : ru(s1);
                if (a1 > a0) plan.ranges.push_back({ a0, a1, n });
            }
        }
        ++plan.n_layers;
    }
    for (const auto & r : plan.ranges) {
        if (!ggml_numa_bind((void *) r.a0, (size_t) (r.a1 - r.a0), r.node)) {
            if (plan.n_failed++ == 0) {
                LLAMA_LOG_WARN("%s: NUMA shard: binding checkpoint range %p + %zu to node %d failed: %s\n",
                        __func__, (void *) r.a0, (size_t) (r.a1 - r.a0), r.node, strerror(errno));
            }
        }
    }
    if (!plan.ranges.empty()) {
        ckpt.per_step_numa_bound = plan.n_failed < (int) plan.ranges.size();
    }
    return plan;
}

void llama_per_step_numa_report(const llama_ckpt_numa_plan & plan) {
    if (plan.ranges.empty()) {
        return;
    }
    LLAMA_LOG_INFO("%s: NUMA shard (%s): per-step checkpoints of %d layers x %d steps bound by head range across %d nodes "
                   "(%d threads): %zu ranges, %d binds failed\n", __func__, plan.when, plan.n_layers, plan.steps,
                   plan.n_nodes, plan.n_threads, plan.ranges.size(), plan.n_failed);
}

#if defined(__linux__)
static size_t llama_get_available_ram_bytes() {
    FILE * f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    size_t kb = 0;
    while (fgets(line, sizeof(line), f)) {
        if (sscanf(line, "MemAvailable: %zu kB", &kb) == 1) break;
    }
    fclose(f);
    return kb * 1024;
}
#else
static size_t llama_get_available_ram_bytes() { return 0; }
#endif

// CPUs of a NUMA node that this process may run on (empty if unknown)
static std::vector<int> llama_numa_node_cpus(int node) {
    std::vector<int> cpus;
#if defined(__linux__)
    std::ifstream f("/sys/devices/system/node/node" + std::to_string(ggml_numa_node_id(node)) + "/cpulist");
    std::string line;
    if (!std::getline(f, line)) {
        return cpus;
    }
    size_t pos = 0;
    while (pos < line.size()) {
        size_t comma = line.find(',', pos);
        std::string part = line.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        int a = 0, b = 0;
        if (sscanf(part.c_str(), "%d-%d", &a, &b) == 2) {
            for (int c = a; c <= b; ++c) cpus.push_back(c);
        } else if (sscanf(part.c_str(), "%d", &a) == 1) {
            cpus.push_back(a);
        }
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
        std::vector<int> ok;
        for (int c : cpus) {
            if (c >= 0 && c < CPU_SETSIZE && CPU_ISSET(c, &allowed)) ok.push_back(c);
        }
        cpus.swap(ok);
    }
#else
    GGML_UNUSED(node);
#endif
    return cpus;
}

// Run fn(begin, end) over [0, size) split into 2 MiB-aligned chunks, on threads pinned to the CPUs of `node` (one
// per CPU, at most 16): copying, zeroing or migrating gigabytes on one thread is page-fault bound.
static void llama_numa_parallel_range(int node, size_t size, const std::function<void(size_t, size_t)> & fn) {
    const size_t align = 2u << 20;
    std::vector<int> cpus = llama_numa_node_cpus(node);
    size_t nt = cpus.empty() ? 8 : cpus.size();
    nt = std::min<size_t>(nt, 16);
    nt = std::max<size_t>(1, std::min<size_t>(nt, size / align));
    if (nt == 1) {
        fn(0, size);
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve(nt);
    try {
        for (size_t t = 0; t < nt; ++t) {
            const size_t b = t == 0      ? 0    : ((size * t) / nt) & ~(align - 1);
            const size_t e = t + 1 == nt ? size : ((size * (t + 1)) / nt) & ~(align - 1);
            if (e <= b) continue;
            const int cpu = cpus.empty() ? -1 : cpus[t % cpus.size()];
            workers.emplace_back([&fn, b, e, cpu]() {
#if defined(__linux__)
                if (cpu >= 0) {
                    cpu_set_t m;
                    CPU_ZERO(&m);
                    CPU_SET(cpu, &m);
                    pthread_setaffinity_np(pthread_self(), sizeof(m), &m);
                }
#else
                GGML_UNUSED(cpu);
#endif
                fn(b, e);
            });
        }
    } catch (...) {
        // a thread may fail to start after others did: join them before unwinding
        for (auto & w : workers) if (w.joinable()) w.join();
        throw;
    }
    for (auto & w : workers) w.join();
}

// Outcome of the best-effort moves of one buffer, per destination node.
struct llama_numa_move_report {
    size_t requested[2]    = { 0, 0 };   // bytes asked to move
    size_t failed[2]       = { 0, 0 };   // bytes of the requests that failed
    int    failed_calls[2] = { 0, 0 };
    int    first_err[2]    = { 0, 0 };
};

// Migrate [ptr, ptr + size) onto `node` in parallel (best effort) and add the outcome to `rep`.
static void llama_numa_bind_parallel(void * ptr, size_t size, int node, llama_numa_move_report & rep) {
    GGML_ASSERT(node == 0 || node == 1);
    std::atomic<size_t> failed{0};
    std::atomic<int>    calls{0};
    std::atomic<int>    first_err{0};
    llama_numa_parallel_range(node, size, [&failed, &calls, &first_err, ptr, node](size_t b, size_t e) {
        if (!ggml_numa_bind((char *) ptr + b, e - b, node)) {
            int expected = 0;
            first_err.compare_exchange_strong(expected, errno ? errno : EIO);
            failed += e - b;
            calls++;
        }
    });
    rep.requested[node]    += size;
    rep.failed[node]       += failed;
    rep.failed_calls[node] += calls;
    if (rep.first_err[node] == 0) {
        rep.first_err[node] = first_err;
    }
}

// At most one warning per buffer and node. This reports failed requests, not page residency: a failed request may
// leave pages behind, and a successful one without MPOL_MF_STRICT does not prove that every page moved either.
static void llama_numa_report_moves(const char * func, const char * what, const llama_numa_move_report & rep) {
    for (int n = 0; n < 2; ++n) {
        if (rep.failed_calls[n] == 0) {
            continue;
        }
        LLAMA_LOG_WARN("%s: NUMA shard: moving %s to node %d: %d request(s) for %.1f of %.1f MiB failed (first error: %s); "
                "those pages may be read across sockets\n", func, what, n, rep.failed_calls[n],
                rep.failed[n]/1048576.0, rep.requested[n]/1048576.0, strerror(rep.first_err[n]));
    }
}

// ---------------------------------------------------------------------------------------------------------
// Bind sharded rows in the original buffer before loading. Only weights read in full
// on both nodes need a second copy, made after repacking.
#if defined(__linux__)
using llama_byte_range = std::pair<size_t, size_t>;   // [first, second)

static void llama_byte_ranges_merge(std::vector<llama_byte_range> & v) {
    std::sort(v.begin(), v.end());
    size_t k = 0;
    for (size_t i = 0; i < v.size(); ++i) {
        const llama_byte_range r = v[i];
        if (r.first >= r.second) continue;
        if (k > 0 && r.first <= v[k-1].second) {
            v[k-1].second = std::max(v[k-1].second, r.second);
        } else {
            v[k++] = r;
        }
    }
    v.resize(k);
}

static bool llama_name_ends_with(const char * name, const char * suffix) {
    const size_t n = strlen(name), k = strlen(suffix);
    return n >= k && strcmp(name + n - k, suffix) == 0;
}

// Token-indexed embeddings and expert-routing tables stay complete in one original buffer,
// with their two halves placed on the two nodes. A tied output head is copied to both nodes instead.
static bool llama_numa_is_lookup_table(const ggml_tensor * t) {
    for (const char * suffix : {
            "token_embd.weight",
            "ffn_gate_tid2eid.weight",
            "selector_predecessor.weight",
            "selector_successor.weight",
            "markov_w1.weight",
    }) {
        if (llama_name_ends_with(t->name, suffix)) return true;
    }
    return false;
}

// rows of one ownership unit when `t` (a non-view weight) is sharded, else 0. `views` are all views of t.
static int64_t llama_numa_shard_unit(const ggml_tensor * t, const std::vector<const ggml_tensor *> * views) {
    // Integer index tables are not matmul weights.
    if (t->type == GGML_TYPE_I8 || t->type == GGML_TYPE_I16 ||
        t->type == GGML_TYPE_I32 || t->type == GGML_TYPE_I64) return 0;
    if (!ggml_is_contiguous(t) || t->ne[3] != 1) return 0;
    if (llama_numa_is_lookup_table(t) || strstr(t->name, "token_embd") || strncmp(t->name, "output.", 7) == 0) return 0;
    if (strstr(t->name, ".nt_")) return 0;   // NT exact-column companions: read whole by the matmul correction
    // DeepSeek-V4 reshapes this weight to one matrix per output group; a 2D row split does not match the groups.
    if (llama_name_ends_with(t->name, ".attn_output_a.weight")) return 0;
    const bool experts = strstr(t->name, "_exps") != nullptr && t->ne[2] > 1;
    if (!experts) {
        // dense: the rule is per addressed tensor, so a parent with views (merged QKV) is not sharded
        if (t->ne[2] != 1 || t->ne[1] < 768 || t->ne[1] % 32 != 0 || ggml_nbytes(t) < (1u << 20)) return 0;
        return views && !views->empty() ? 0 : t->ne[1];
    }
    const bool merged = strstr(t->name, "gate_up_exps") != nullptr || strstr(t->name, "up_gate_exps") != nullptr;
    if (merged && t->ne[1] % 2 != 0) return 0;
    const int64_t unit = merged ? t->ne[1] / 2 : t->ne[1];
    if (unit < 64 || unit % 32 != 0) return 0;
    // views must be whole units (the gate/up halves) of every expert, so their rule equals the parent's
    for (const ggml_tensor * v : views ? *views : std::vector<const ggml_tensor *>{}) {
        const size_t vo = (size_t) ((const char *) v->data - (const char *) t->data);
        const bool ok = v->type == t->type && v->ne[0] == t->ne[0] && v->ne[1] == unit && v->ne[2] == t->ne[2] &&
                        v->ne[3] == 1 && v->nb[1] == t->nb[1] && v->nb[2] == t->nb[2] &&
                        (vo == 0 || (merged && vo == (size_t) unit * t->nb[1]));
        if (!ok) return 0;
    }
    return unit;
}

// Byte ranges of the rows owned by each node, per expert and per gate/up half.
static void llama_numa_shard_owned(const ggml_tensor * t, size_t off, int64_t unit, int node,
                                   std::vector<llama_byte_range> & out) {
    const int64_t B  = ggml_numa_owner_boundary(unit);
    const int64_t r0 = node == 0 ? 0 : B;
    const int64_t r1 = node == 0 ? B : unit;
    for (int64_t s = 0; s < t->ne[2]; ++s) {
        for (int64_t h = 0; h < t->ne[1] / unit; ++h) {
            const size_t slab = off + (size_t) s * t->nb[2];
            out.push_back({slab + (size_t) (h*unit + r0) * t->nb[1], slab + (size_t) (h*unit + r1) * t->nb[1]});
        }
    }
}

static size_t llama_read_size_file(const char * path) {
    FILE * f = fopen(path, "r");
    if (!f) return 0;
    size_t v = 0;
    if (fscanf(f, "%zu", &v) != 1) v = 0;
    fclose(f);
    return v;
}

static size_t llama_count_maps() {
    FILE * f = fopen("/proc/self/maps", "r");
    if (!f) return 0;
    size_t n = 0;
    for (int c; (c = fgetc(f)) != EOF; ) n += c == '\n';
    fclose(f);
    return n;
}

// MemFree + reclaimable file pages of a node (host-wide sysfs view), 0 if unreadable
static size_t llama_numa_node_available(int node) {
    char path[96];
    snprintf(path, sizeof(path), "/sys/devices/system/node/node%d/meminfo", ggml_numa_node_id(node));
    FILE * f = fopen(path, "r");
    if (!f) return 0;
    size_t free_kb = 0, file_kb = 0, shmem_kb = 0;
    char line[256];
    while (fgets(line, sizeof(line), f)) {
        int nd; char key[64]; size_t v;
        if (sscanf(line, "Node %d %63[^:]: %zu", &nd, key, &v) != 3) continue;
        if (strcmp(key, "MemFree") == 0) free_kb = v;
        else if (strcmp(key, "FilePages") == 0) file_kb = v;
        else if (strcmp(key, "Shmem") == 0) shmem_kb = v;
    }
    fclose(f);
    return (free_kb + (file_kb > shmem_kb ? file_kb - shmem_kb : 0)) * 1024;
}

namespace {
struct llama_numa_weight_plan {
    struct shard_tensor { ggml_tensor * t; size_t off; int64_t unit; };
    std::vector<shard_tensor> tensors;       // off is the offset in the replica for unit == 0
    std::vector<llama_byte_range> bind[2];  // absolute, whole pages only
    size_t total_host = 0, replica_bytes = 0;
    size_t bound[2] = { 0, 0 };

    bool build(const llama_model & model, bool before_load);
    bool check_memory(bool before_load) const;
    bool bind_sources() const;
    bool place(const llama_model & model) const;
};

// Build a fresh plan after repacking, since the tensors and their layouts can change.
bool llama_numa_weight_plan::build(const llama_model & model, bool before_load) {
    if (ggml_numa_node_count() != 2) {
        LLAMA_LOG_ERROR("%s: --numa shard supports exactly 2 NUMA nodes\n", __func__);
        return false;
    }
    if (before_load && (ggml_numa_node_id(0) != 0 || ggml_numa_node_id(1) != 1)) {
        LLAMA_LOG_INFO("%s: NUMA shard: shard nodes 0 and 1 are system nodes %d and %d\n", __func__,
                ggml_numa_node_id(0), ggml_numa_node_id(1));
    }

    // all views, by their root (non-view) tensor
    std::map<const ggml_tensor *, std::vector<const ggml_tensor *>> views;
    for (struct ggml_context * ctx : model.ctxs) {
        for (struct ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
            if (!t->view_src) continue;
            const ggml_tensor * root = t;
            while (root->view_src) root = root->view_src;
            views[root].push_back(t);
        }
    }

    // -muge loads two contiguous views, then llama_repack_up_gate_exps interleaves
    // them per expert. Plan for the final layout in both passes.
    for (const auto & l : model.layers) {
        const auto * ug = l.ffn_up_gate_exps;
        if (ug && !ug->extra && l.ffn_gate_exps && l.ffn_up_exps &&
                l.ffn_gate_exps->view_src == ug && l.ffn_up_exps->view_src == ug &&
                views[ug].size() == 2) {
            views.erase(ug);
        }
    }

    // a tied output head (output == token_embd, or a view of it): compare roots and data ranges
    auto root_of = [](const ggml_tensor * t) { while (t && t->view_src) t = t->view_src; return t; };
    auto shares_output = [&](const ggml_tensor * t) {
        for (const ggml_tensor * o : { (const ggml_tensor *) model.output, (const ggml_tensor *) model.output_mtp }) {
            if (!o || !o->data) continue;
            const ggml_tensor * r = root_of(o);
            if (r == t) return true;
            const char * a0 = (const char *) t->data, * a1 = a0 + ggml_nbytes(t);
            const char * b0 = (const char *) o->data, * b1 = b0 + ggml_nbytes(o);
            if (a0 < b1 && b0 < a1) return true;
        }
        return false;
    };

    auto add_tensor = [&](ggml_tensor * t, int64_t unit) {
        if (!before_load) tensors.push_back({t, replica_bytes, unit});
        if (!unit) replica_bytes += GGML_PAD(ggml_nbytes(t), 64);
    };

    for (auto buf : model.bufs) {
        if (!buf || !ggml_backend_buffer_is_host(buf)) continue;
        if (model.output_mtp_ptr && buf == model.output_mtp_ptr->buffer) continue;
        if (ggml_backend_buffer_is_multi_buffer(buf)) {
            LLAMA_LOG_ERROR("%s: NUMA shard: multi-buffer host weights are unsupported\n", __func__);
            return false;
        }
        bool bindable = buf->buft == ggml_backend_cpu_buffer_type();
#ifdef GGML_USE_CUDA
        bindable |= buf->buft == ggml_backend_cuda_host_buffer_type_deferred();
#endif
        if (before_load && !bindable) {
            LLAMA_LOG_WARN("%s: NUMA shard: keeping backend placement for %s\n", __func__, ggml_backend_buffer_name(buf));
            continue;
        }
        // CPU buffers wrapping file mappings borrow their storage (ggml_backend_cpu_buffer_from_ptr).
        if (before_load && !buf->iface.free_buffer) continue;
        const size_t base = (size_t) ggml_backend_buffer_get_base(buf);
        const size_t size = ggml_backend_buffer_get_size(buf);
        if (!size) continue;
        if (!base || size > SIZE_MAX - base || size > SIZE_MAX - total_host) {
            LLAMA_LOG_ERROR("%s: NUMA shard: invalid host weight buffer\n", __func__);
            return false;
        }
        total_host += size;
        for (struct ggml_context * ctx : model.ctxs) {
            for (struct ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
                if (!t->data || t->view_src || t->buffer != buf) continue;
                const size_t addr = (size_t) t->data;
                const size_t len = ggml_nbytes(t);
                if (addr < base || addr > base + size || len > base + size - addr) {
                    LLAMA_LOG_ERROR("%s: NUMA shard: %s outside its buffer\n", __func__, t->name);
                    return false;
                }
                if (llama_numa_is_lookup_table(t) && !shares_output(t)) {
                    if (before_load) {
                        bind[0].push_back({addr, addr + len/2});
                        bind[1].push_back({addr + len/2, addr + len});
                    }
                    continue;
                }
                auto vit = views.find(t);
                const int64_t unit = llama_numa_shard_unit(t, vit == views.end() ? nullptr : &vit->second);
                if (before_load) {
                    if (unit) {
                        for (int n = 0; n < 2; ++n) llama_numa_shard_owned(t, addr, unit, n, bind[n]);
                    } else {
                        bind[0].push_back({addr, addr + len});
                    }
                }
                add_tensor(t, unit);
            }
        }
    }

    if (!before_load) {
        // The requantized output head (-mtprot) lives outside model.ctxs.
        ggml_tensor * extra_out = model.output_mtp_ptr.get();
        if (extra_out && extra_out->data && extra_out->buffer && ggml_backend_buffer_is_host(extra_out->buffer)) {
            add_tensor(extra_out, 0);
        }
        return true;
    }

    // Bind only whole pages inside the weights. Merge before rounding so
    // adjacent tensors with the same owner can share a page.
    const size_t page = ggml_numa_page_size();
    for (int n = 0; n < 2; ++n) {
        llama_byte_ranges_merge(bind[n]);
        size_t k = 0;
        for (const auto & r : bind[n]) {
            const size_t a = GGML_PAD(r.first, page);
            const size_t b = r.second / page * page;
            if (a >= b) continue;
            bind[n][k++] = {a, b};
            bound[n] += b - a;
        }
        bind[n].resize(k);
    }
    return true;
}

bool llama_numa_weight_plan::check_memory(bool before_load) const {
    const size_t replica = GGML_PAD(replica_bytes, (size_t) 2 << 20);
    const size_t required = (before_load ? total_host : 0) + replica;
    if (!required) return true;
    const size_t margin = 2ull << 30;
    const size_t avail = llama_get_available_ram_bytes();
    if (avail && required + margin > avail) {
        LLAMA_LOG_ERROR("%s: NUMA shard: need %.2f GiB + 2 GiB margin, %.2f GiB available\n",
                __func__, required/1073741824.0, avail/1073741824.0);
        return false;
    }
    // Shared pages may fault on either node. After loading only the replica is new.
    for (int n = 0; n < 2; ++n) {
        const size_t need = (before_load ? total_host - bound[1-n] : 0) + (n == 1 ? replica : 0);
        if (!need) continue;
        const size_t node_avail = llama_numa_node_available(n);
        if (!node_avail && !before_load) continue;
        if (need + margin > node_avail) {
            LLAMA_LOG_ERROR("%s: NUMA shard: node %d needs %.2f GiB + 2 GiB margin, %.2f GiB available\n",
                    __func__, n, need/1073741824.0, node_avail/1073741824.0);
            return false;
        }
    }
    return true;
}

bool llama_numa_weight_plan::bind_sources() const {
    // A change of policy at either end of a range can split a mapping.
    const size_t max_maps = llama_read_size_file("/proc/sys/vm/max_map_count");
    size_t est_maps = 0;
    for (const auto & ranges : bind) est_maps += 2*ranges.size();
    if (max_maps && llama_count_maps() + est_maps + 4096 > max_maps) {
        LLAMA_LOG_ERROR("%s: NUMA shard: need up to %zu more mappings (vm.max_map_count = %zu)\n",
                __func__, est_maps, max_maps);
        return false;
    }
    for (int n = 0; n < 2; ++n) {
        for (const auto & r : bind[n]) {
            if (!ggml_numa_bind_load((void *) r.first, r.second - r.first, n)) {
                LLAMA_LOG_ERROR("%s: NUMA shard: binding weight pages to node %d failed: %s\n", __func__, n, strerror(errno));
                return false;
            }
        }
    }
    LLAMA_LOG_INFO("%s: NUMA shard: bound %.2f GiB on node 0, %.2f GiB on node 1, estimated replica %.2f GiB\n",
            __func__, bound[0]/1073741824.0, bound[1]/1073741824.0, replica_bytes/1073741824.0);
    return true;
}

bool llama_numa_weight_plan::place(const llama_model & model) const {
    // The extra MTP head was allocated after the pre-load binding pass.
    ggml_tensor * extra_out = model.output_mtp_ptr.get();
    if (extra_out && extra_out->buffer && ggml_backend_buffer_get_type(extra_out->buffer) == ggml_backend_cpu_buffer_type()) {
        llama_numa_move_report moves;
        llama_numa_bind_parallel(extra_out->data, ggml_nbytes(extra_out), 0, moves);
        llama_numa_report_moves(__func__, "the output head", moves);
    }

    char * copy = nullptr;
    if (replica_bytes) {
        copy = (char *) ggml_numa_alloc(replica_bytes, 1);
        if (!copy) {
            LLAMA_LOG_ERROR("%s: NUMA shard: failed to allocate %.2f GiB on node 1\n", __func__, replica_bytes/1073741824.0);
            return false;
        }
        try {
            llama_numa_parallel_range(1, replica_bytes, [&](size_t b, size_t e) {
                for (const auto & s : tensors) {
                    if (s.unit) continue;
                    const size_t lo = std::max(b, s.off);
                    const size_t hi = std::min(e, s.off + ggml_nbytes(s.t));
                    if (lo < hi) memcpy(copy + lo, (const char *) s.t->data + (lo - s.off), hi - lo);
                }
            });
        } catch (...) {
            ggml_numa_free(copy, replica_bytes);
            throw;
        }
    }
    model.numa_weight_copy = copy;
    model.numa_weight_copy_size = replica_bytes;
    for (const auto & s : tensors) {
        void * node_data[GGML_NUMA_MAX_NODES] = { s.t->data, s.unit ? s.t->data : copy + s.off };
        ggml_numa_tensor_set_copies(s.t, node_data);
        if (s.unit) ggml_numa_tensor_set_shard_unit(s.t, s.unit);
    }
    model.numa_weights_placed = true;
    return true;
}
} // namespace

static bool llama_numa_shard_model_weights(const llama_model & model, bool before_load = false) {
    llama_numa_weight_plan plan;
    if (!plan.build(model, before_load) || !plan.check_memory(before_load)) return false;
    if (!before_load) return plan.place(model);
    if (!plan.bind_sources()) return false;
#ifdef GGML_USE_CUDA
    for (auto buf : model.bufs) {
        if (buf && buf->buft == ggml_backend_cuda_host_buffer_type_deferred()) {
            ggml_backend_cuda_register_deferred_buffer(buf);
        }
    }
#endif
    return true;
}
#else
static bool llama_numa_shard_model_weights(const llama_model & model, bool before_load = false) {
    GGML_UNUSED(model);
    GGML_UNUSED(before_load);
    LLAMA_LOG_ERROR("%s: --numa shard is only supported on Linux\n", __func__);
    return false;
}
#endif

bool llama_numa_prepare_weight_load(const llama_model & model) {
    if (!ggml_numa_shard_active()) return true;
    return llama_numa_shard_model_weights(model, true);
}

// --numa shard: place the weights (see llama_numa_shard_model_weights). Runs after all weight repacking (load time
// and the context-time up/gate merge), once per model.
bool llama_numa_place_weights(const llama_model & model) {
    if (!ggml_numa_shard_active() || model.numa_weights_placed) {
        return true;
    }
    return llama_numa_shard_model_weights(model);
}

// Recurrent state (the s_l tensors in the KV cache): each row is one slot,
// [conv state | delta-net state, head-major (+ optional tail)]. Place equal head ranges on successive nodes.
// AVX-512 delta-net can split a head between workers within a node. Actual writer ranges depend on the
// kernel and worker count. Calls fn(a0, a1, k) with the whole pages of
// node k's range in every slot row (a page shared by two nodes' ranges goes to the earlier node; pages before
// the delta-net state or past its end are never included), for the tensors in `buf` (all host ones if null).
// Returns the number of state tensors visited; *n_rows (if set) gets the number of slot rows.
static int llama_numa_state_ranges(const llama_kv_cache & cache, const llama_hparams & hparams, int n_nodes,
                                   ggml_backend_buffer_t buf, const std::function<void(uintptr_t, uintptr_t, int)> & fn,
                                   int * n_rows) {
    if (n_rows) *n_rows = 0;
    if (!hparams.use_qnext_state_layout || hparams.ssm_dt_rank <= 0 || hparams.ssm_d_inner <= 0 || n_nodes < 2) {
        return 0;
    }
    const size_t n_heads = hparams.ssm_dt_rank;
    size_t conv_state_dim, ssm_state_dim;
    if (hparams.nemochonk_gdp_householder_count > 0) {
        const auto layout = hparams.recurrent_state_layout_for(0);
        conv_state_dim = layout.conv_width;
        ssm_state_dim  = layout.ssm_width;
    } else {
        const size_t key_dim = (size_t) hparams.ssm_d_state * hparams.ssm_n_group;
        const size_t conv_dim = 2*key_dim + hparams.ssm_d_inner;
        const size_t head_v_dim = hparams.ssm_d_inner / n_heads;
        conv_state_dim = (hparams.ssm_d_conv > 0 ? hparams.ssm_d_conv - 1 : 0) * conv_dim;
        ssm_state_dim  = n_heads*head_v_dim*head_v_dim;
    }
    const size_t head_bytes = ssm_state_dim / n_heads * sizeof(float);
    const uintptr_t pg = (uintptr_t) ggml_numa_page_size();
    auto rd = [pg](uintptr_t a) { return a & ~(pg - 1); };
    auto ru = [pg](uintptr_t a) { return (a + pg - 1) & ~(pg - 1); };
    int n_tensors = 0;
    for (auto * t : cache.s_l) {
        if (!t || !t->data || !t->buffer || !ggml_backend_buffer_is_host(t->buffer) || t->type != GGML_TYPE_F32) {
            continue;
        }
        if (buf && t->buffer != buf) {
            continue;
        }
        if ((size_t) t->ne[0] < conv_state_dim + ssm_state_dim) {
            continue;
        }
        for (int64_t r = 0; r < t->ne[1]; ++r) {
            const uintptr_t ssm = (uintptr_t) t->data + r*t->nb[1] + conv_state_dim*sizeof(float);
            for (int n = 0; n < n_nodes; ++n) {
                const uintptr_t s0 = ssm + (n_heads*n/n_nodes)*head_bytes;
                const uintptr_t s1 = ssm + (n_heads*(n + 1)/n_nodes)*head_bytes;
                const uintptr_t a0 = ru(s0);
                const uintptr_t a1 = n + 1 == n_nodes ? rd(s1) : ru(s1);
                if (a1 > a0) {
                    fn(a0, a1, n);
                }
            }
            if (n_rows) ++*n_rows;
        }
        ++n_tensors;
    }
    return n_tensors;
}

// --numa shard: set the node policy of a host KV buffer before its initial clear: the whole buffer on node 0, whose
// copy it is, and each node's head range of the recurrent state on that node. The pages are then allocated on
// their node at first touch, at a size the policy allows (a 2 MiB block holding two nodes' ranges gets 4 KiB pages).
// Migrating them after the clear instead can require splitting populated huge pages, which can fail silently.
void llama_numa_preplace_kv(struct llama_kv_cache & cache, const llama_hparams & hparams, ggml_backend_buffer_t buf) {
    if (!buf || !ggml_backend_buffer_is_host(buf) || !ggml_numa_shard_active()) {
        return;
    }
    const int n_nodes = ggml_numa_node_count();
    if (!ggml_numa_bind(ggml_backend_buffer_get_base(buf), ggml_backend_buffer_get_size(buf), 0)) {
        LLAMA_LOG_WARN("%s: NUMA shard: could not set node 0 policy on a KV buffer (%s); it will be migrated after the clear\n",
                __func__, strerror(errno));
        return;
    }
    size_t failed = 0;
    int n_rows = 0;
    const int n_tensors = llama_numa_state_ranges(cache, hparams, n_nodes, buf, [&](uintptr_t a0, uintptr_t a1, int n) {
        if (!ggml_numa_bind((void *) a0, (size_t) (a1 - a0), n)) ++failed;
    }, &n_rows);
    if (failed > 0) {
        LLAMA_LOG_WARN("%s: NUMA shard: %zu recurrent state ranges could not be bound before the clear; they will be migrated after it\n",
                __func__, failed);
    }
    cache.numa_preplaced_bufs.push_back(buf);
    LLAMA_LOG_INFO("%s: NUMA shard: KV buffer %.2f MiB node 0 policy set before clear%s\n", __func__,
            ggml_backend_buffer_get_size(buf)/1048576.0,
            n_tensors > 0 ? (", recurrent state of " + std::to_string(n_tensors) + " tensors (" + std::to_string(n_rows) +
                             " slots) by head range").c_str() : "");
}

// --numa shard: a copy of each host KV buffer per node, each K/V tensor pointed at its copies. The copies start
// zeroed (as the cleared cache); writes are replicated by ggml_numa_replicate_kv_write, reads are node-local.
bool llama_numa_copy_kv_cache(struct llama_kv_cache & cache, const llama_hparams & hparams) {
    if (!ggml_numa_shard_active() || !cache.numa_copy_bufs.empty()) {
        return true;
    }
    const int n_nodes = ggml_numa_node_count();
    if (n_nodes < 2) {
        return true;
    }

    size_t total = 0;
    for (auto buf : cache.bufs) {
        if (buf && ggml_backend_buffer_is_host(buf)) {
            total += ggml_backend_buffer_get_size(buf);
        }
    }
    if (total == 0) {
        return true;
    }

    // Recurrent state (s_l): every reader uses the primary copy (tensor->data), placed by head range below, so it is
    // not copied: its whole pages in the node copies stay PROT_NONE.
    std::set<const ggml_tensor *> state;
    size_t state_bytes = 0;
    for (const ggml_tensor * t : cache.s_l) {
        if (t && t->data && !t->view_src && t->buffer && ggml_backend_buffer_is_host(t->buffer) && state.insert(t).second) {
            state_bytes += ggml_nbytes(t);
        }
    }

    const size_t extra = (total - std::min(total, state_bytes)) * (size_t) (n_nodes - 1);
    const size_t avail = llama_get_available_ram_bytes();
    LLAMA_LOG_INFO("%s: NUMA shard: KV cache %.2f GiB; +%.2f GiB for the node copies (%.2f GiB available)%s\n",
            __func__, total/1073741824.0, extra/1073741824.0, avail/1073741824.0,
            state_bytes ? (", recurrent state " + std::to_string((int) (state_bytes >> 20)) + " MiB not copied").c_str() : "");
    if (avail > 0 && extra + (2ull << 30) > avail) {
        LLAMA_LOG_ERROR("%s: NUMA shard: insufficient RAM for the KV copies (need +%.2f GiB, %.2f GiB available)\n",
                __func__, extra/1073741824.0, avail/1073741824.0);
        return false;
    }

    try {
        for (auto buf : cache.bufs) {
            if (!buf || !ggml_backend_buffer_is_host(buf)) {
                continue;
            }
            // Allocate the pointer vector and register ownership before allocating any node buffers.
            // A later exception can then release all copies through llama_numa_free_kv_copies.
            cache.numa_copy_bufs.push_back({ buf, ggml_backend_buffer_get_size(buf),
                                            std::vector<void *>(n_nodes, nullptr) });
            auto & mb = cache.numa_copy_bufs.back();
            void * base = ggml_backend_buffer_get_base(buf);
            mb.node_base[0] = base;            // node 0's copy is the original (cleared) buffer
            if (std::find(cache.numa_preplaced_bufs.begin(), cache.numa_preplaced_bufs.end(), buf) == cache.numa_preplaced_bufs.end()) {
                llama_numa_move_report moves;
                llama_numa_bind_parallel(base, mb.size, 0, moves);
                llama_numa_report_moves(__func__, "a KV buffer", moves);
            }
            // whole pages inside the recurrent-state tensors of this buffer: never writable or populated in the copies
            std::vector<std::pair<size_t, size_t>> holes;
            {
                const size_t pg = (size_t) ggml_numa_page_size();
                for (const ggml_tensor * t : state) {
                    if (t->buffer != buf) continue;
                    const size_t a = (size_t) ((const char *) t->data - (const char *) base), b = a + ggml_nbytes(t);
                    const size_t ha = (a + pg - 1) / pg * pg, hb = b / pg * pg;
                    if (ha < hb) holes.push_back({ ha, hb });
                }
                std::sort(holes.begin(), holes.end());
            }
            bool ok = true;
            for (int n = 1; n < n_nodes; ++n) {
                // mmap(ANON) is zero-filled, matching the cleared buffer. With state holes the copy is reserved PROT_NONE
                // and only the pages around the holes are made writable, so the holes are never charged or populated
                // (a huge page cannot span the writable and PROT_NONE parts).
                // Keep each allocation in the registered slot from the moment it is created.
                void *& p = mb.node_base[n];
#if defined(__gnu_linux__)
                if (!holes.empty()) {
                    p = ggml_numa_reserve(mb.size, n);
                    size_t at = 0;
                    for (size_t i = 0; p && i <= holes.size(); ++i) {
                        const size_t end = i < holes.size() ? holes[i].first : mb.size;
                        if (at < end && mprotect((char *) p + at, end - at, PROT_READ | PROT_WRITE) != 0) {
                            LLAMA_LOG_WARN("%s: NUMA shard: making the node %d KV copy writable failed: %s\n",
                                    __func__, n, strerror(errno));
                            ggml_numa_free(p, mb.size);
                            p = nullptr;
                        }
                        if (i < holes.size()) at = holes[i].second;
                    }
                } else
#endif
                p = ggml_numa_alloc(mb.size, n);
                if (!p) { ok = false; break; }
                // populate now, on the node, so the memory is taken here and not by a later fault (state holes skipped)
                llama_numa_parallel_range(n, mb.size, [p, &holes](size_t b, size_t e) {
                    for (const auto & h : holes) {
                        if (h.second <= b) continue;
                        if (h.first >= e) break;
                        if (h.first > b) memset((char *) p + b, 0, h.first - b);
                        b = std::max(b, h.second);
                    }
                    if (b < e) memset((char *) p + b, 0, e - b);
                });
            }
            if (!ok) {
                llama_numa_free_kv_copies(cache);
                LLAMA_LOG_ERROR("%s: NUMA shard: allocation of the KV copies failed\n", __func__);
                return false;
            }
        }

        int n_copied = 0;
        for (struct ggml_context * ctx : cache.ctxs) {
            for (struct ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
                if (!t->data || t->view_src || !t->buffer || !ggml_backend_buffer_is_host(t->buffer)) {
                    continue;
                }
                const llama_kv_cache::numa_copy_buffer * mb = nullptr;
                for (auto & cand : cache.numa_copy_bufs) {
                    if (cand.buf == t->buffer) { mb = &cand; break; }
                }
                if (!mb || state.count(t)) {
                    continue;
                }
                const size_t off = (const char *) t->data - (const char *) mb->node_base[0];
                void * node_data[GGML_NUMA_MAX_NODES];
                for (int n = 0; n < n_nodes; ++n) {
                    node_data[n] = (char *) mb->node_base[n] + off;
                }
                ggml_numa_tensor_set_copies(t, node_data);
                ++n_copied;
            }
        }
        LLAMA_LOG_INFO("%s: NUMA shard: %d KV tensors copied to %d nodes\n", __func__, n_copied, n_nodes);

        // recurrent state: node k processes the k-th 1/n_nodes range of heads of the active slot (see
        // llama_numa_state_ranges), so those pages of every slot go to node k. For buffers placed before their clear
        // this re-asserts the policy; otherwise it migrates the populated pages (best effort).
        int n_state_rows = 0;
        size_t n_state_failed = 0;
        const int n_state_bound = llama_numa_state_ranges(cache, hparams, n_nodes, nullptr,
            [&](uintptr_t a0, uintptr_t a1, int n) {
                if (!ggml_numa_bind((void *) a0, (size_t) (a1 - a0), n)) ++n_state_failed;
            }, &n_state_rows);
        if (n_state_failed > 0) {
            LLAMA_LOG_WARN("%s: NUMA shard: %zu recurrent state ranges could not be bound\n", __func__, n_state_failed);
        }
        if (n_state_bound > 0) {
            LLAMA_LOG_INFO("%s: NUMA shard: recurrent state of %d tensors (%d slots) placed by head range\n",
                    __func__, n_state_bound, n_state_rows);
        }
        return true;
    } catch (...) {
        llama_numa_free_kv_copies(cache);
        throw;
    }
}

#endif // GGML_NUMA_SHARD
