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
#include "ggml-backend.h"

#include <algorithm>
#include <array>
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
#include <unordered_map>
#include <unordered_set>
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
    // --numa shard: per-tensor copy tables and the node copies of the weights
    for (struct ggml_context * ctx : model.ctxs) {
        for (struct ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
            ggml_numa_tensor_clear_copies(t);
        }
    }
    // the requantized output head (-mtprot) is created outside model.ctxs
    if (model.output_mtp_ptr) {
        ggml_numa_tensor_clear_copies(model.output_mtp_ptr.get());
    }
    for (auto & mb : model.numa_copy_bufs) {
        for (size_t n = 1; n < mb.node_base.size(); ++n) { // node_base[0] is the original buffer
            ggml_numa_free(mb.node_base[n], mb.size);
        }
        ggml_numa_free(mb.shard0, mb.size);
    }
    model.numa_copy_bufs.clear();
#if defined(__linux__)
    // the released ranges of the (malloc'ed) original buffers are made accessible again before they are freed
    for (auto & r : model.numa_shard_protected) {
        if (mprotect(r.first, r.second, PROT_READ | PROT_WRITE) != 0) {
            GGML_ABORT("NUMA shard: restoring original buffer permissions before free failed: %s", strerror(errno));
        }
    }
#endif
    model.numa_shard_protected.clear();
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

// Allocate a node-bound copy of [src, src + size) on `node`, filled in parallel by that node's threads
static void * llama_numa_copy_to_node(const void * src, size_t size, int node) {
    void * p = ggml_numa_alloc(size, node);
    if (!p) return nullptr;
    try {
        llama_numa_parallel_range(node, size, [p, src](size_t b, size_t e) {
            memcpy((char *) p + b, (const char *) src + b, e - b);
        });
    } catch (...) {
        ggml_numa_free(p, size);
        throw;
    }
    return p;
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
// --numa shard: each node's copy of a weight holds only the rows that node computes (ggml_numa_owner_boundary:
// node 0 rows [0, B), node 1 [B, rows), per half of a merged gate/up expert tensor). Sharded: large 2D weights
// without views (>= 768 rows, rows % 32 == 0, >= 1 MiB) and MoE expert stacks (rows per unit >= 64, % 32 == 0),
// except token_embd and output. Token lookup tables are kept as one copy, split between the nodes. Everything
// else is copied to both nodes in full.
//
// Every node copy keeps the buffer's layout (same offsets as the original). The owned rows, rounded out to whole
// pages, are populated; every other page of a copy stays PROT_NONE, so a read outside the plan faults instead of
// returning zeros. Node 0 reads its sharded rows from its own copy and everything else from the original buffer;
// the sharded extents of the original are released. The copies are filled window by window and each window's
// sharded extents of the original are released right after, which bounds the setup peak. The copies are reserved
// PROT_NONE and only their owned pages are made writable, so the commit charge follows the populated pages.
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

// [lo, hi) minus the sorted, merged ranges in `keep`
static std::vector<llama_byte_range> llama_byte_ranges_complement(const std::vector<llama_byte_range> & keep,
                                                                  size_t lo, size_t hi) {
    std::vector<llama_byte_range> out;
    size_t cur = lo;
    for (const auto & r : keep) {
        if (r.second <= cur) continue;
        if (r.first >= hi) break;
        if (r.first > cur) out.push_back({cur, r.first});
        cur = std::max(cur, r.second);
    }
    if (cur < hi) out.push_back({cur, hi});
    return out;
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

// byte ranges (buffer offsets) of the rows `node` owns in sharded tensor t at buffer offset `off`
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

// copy the parts of the `keep` ranges (sorted, merged) inside the window [lo, hi), clamped to `size`,
// from src into dst on `node`'s threads (same offsets on both sides)
static void llama_numa_copy_ranges(char * dst, const char * src, size_t size,
                                   const std::vector<llama_byte_range> & keep, size_t lo, size_t hi, int node) {
    hi = std::min(hi, size);
    if (keep.empty() || lo >= hi) return;
    llama_numa_parallel_range(node, hi - lo, [&](size_t b0, size_t e0) {
        const size_t b = lo + b0, e = lo + e0;
        auto it = std::partition_point(keep.begin(), keep.end(), [b](const llama_byte_range & r) { return r.second <= b; });
        for (; it != keep.end() && it->first < e; ++it) {
            const size_t lo = std::max(it->first, b);
            const size_t hi = std::min(std::min(it->second, e), size);
            if (lo < hi) memcpy(dst + lo, src + lo, hi - lo);
        }
    });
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

// buffer offset o rounded up / down to a whole huge page of the absolute address base + o
static size_t llama_numa_huge_up(const char * base, size_t o, size_t huge) {
    const uintptr_t b = (uintptr_t) base;
    return (size_t) (((b + o + huge - 1) & ~(uintptr_t) (huge - 1)) - b);
}
static size_t llama_numa_huge_dn(const char * base, size_t o, size_t huge) {
    const uintptr_t b = (uintptr_t) base;
    const uintptr_t end = (b + o) & ~(uintptr_t) (huge - 1);
    return end > b ? (size_t) (end - b) : 0;   // no whole huge page before o: 0, never below base
}

static bool llama_numa_shard_model_weights(const llama_model & model, bool before_load = false) {
    if (ggml_numa_node_count() != 2) {
        LLAMA_LOG_ERROR("%s: --numa shard supports exactly 2 NUMA nodes\n", __func__);
        return false;
    }
    if (ggml_numa_node_id(0) != 0 || ggml_numa_node_id(1) != 1) {
        LLAMA_LOG_INFO("%s: NUMA shard: shard nodes 0 and 1 are system nodes %d and %d\n", __func__,
                ggml_numa_node_id(0), ggml_numa_node_id(1));
    }
    const size_t page = ggml_numa_page_size();
    const size_t huge = 2u << 20;
    auto pg_up = [page](size_t x) { return (x + page - 1) / page * page; };
    auto pg_dn = [page](size_t x) { return x / page * page; };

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

    struct shard_tensor { ggml_tensor * t; size_t off; int64_t unit; };
    struct shard_plan {
        ggml_backend_buffer_t buf;
        char * base;
        size_t size;
        size_t alloc;                          // reservation length of a node copy (ggml_numa_alloc rounding)
        std::vector<shard_tensor> st;
        std::vector<llama_byte_range> ext;     // extents of the sharded tensors (offsets)
        std::vector<llama_byte_range> single;  // extents of the single-copy lookup tables (offsets)
        std::vector<llama_byte_range> load1;   // whole source pages bound to node 1 before loading
        std::vector<llama_byte_range> keep[2]; // populated pages of each node copy (offsets)
        size_t populated[2] = { 0, 0 };
        void * copy[2] = { nullptr, nullptr };
        llama_model::numa_copy_buffer registration; // pointer storage prepared before any original pages are released
    };
    std::vector<shard_plan> plans;
    size_t load_sharded[2] = { 0, 0 };  // balance source tensors across all plain CPU buffers
    size_t skipped_host = 0;
    std::map<const ggml_tensor *, int64_t> unit_of;
    size_t total_host = 0, sharded_bytes = 0, est_maps = 0, single_bytes = 0;
    int n_dense = 0, n_experts = 0, n_single = 0;
    std::set<const ggml_tensor *> single_set;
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

    for (auto buf : model.bufs) {
        if (!buf || !ggml_backend_buffer_is_host(buf)) continue;
        // the requantized output head (-mtprot) has no tensor in model.ctxs: it is copied on its own below
        if (model.output_mtp_ptr && buf == model.output_mtp_ptr->buffer) continue;
        if (before_load && ggml_backend_buffer_get_type(buf) != ggml_backend_cpu_buffer_type()) {
            skipped_host += ggml_backend_buffer_get_size(buf);
            LLAMA_LOG_WARN("%s: NUMA shard: skipping pre-load binding for %s (%.2f GiB); "
                    "only plain CPU buffers are bound here. Existing backend placement is retained; "
                    "all host buffers are checked after repacking\n", __func__, ggml_backend_buffer_name(buf),
                    ggml_backend_buffer_get_size(buf)/1073741824.0);
            continue;
        }
        if (ggml_backend_buffer_is_multi_buffer(buf)) {
            LLAMA_LOG_ERROR("%s: NUMA shard: multi-buffer host weights are unsupported\n", __func__);
            return false;
        }
        shard_plan p;
        p.buf   = buf;
        p.base  = (char *) ggml_backend_buffer_get_base(buf);
        p.size  = ggml_backend_buffer_get_size(buf);
        if (p.size == 0) continue;
        if (!p.base || p.size > SIZE_MAX - huge || total_host > SIZE_MAX - p.size) {
            LLAMA_LOG_ERROR("%s: NUMA shard: invalid host weight buffer\n", __func__);
            return false;
        }
        p.alloc = (p.size + huge - 1) & ~(huge - 1);
        total_host += p.size;
        for (struct ggml_context * ctx : model.ctxs) {
            for (struct ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
                if (!t->data || t->view_src || t->buffer != buf) continue;
                auto vit = views.find(t);
                const int64_t unit = llama_numa_shard_unit(t, vit == views.end() ? nullptr : &vit->second);
                if (!unit) {
                    if (llama_numa_is_lookup_table(t) && !shares_output(t)) {
                        const size_t off = (size_t) ((char *) t->data - p.base);
                        p.single.push_back({off, off + ggml_nbytes(t)});
                        single_set.insert(t);
                        single_bytes += ggml_nbytes(t);
                        ++n_single;
                    }
                    continue;
                }
                const size_t off = (size_t) ((char *) t->data - p.base);
                p.st.push_back({t, off, unit});
                p.ext.push_back({off, off + ggml_nbytes(t)});
                unit_of[t] = unit;
                sharded_bytes += ggml_nbytes(t);
                (t->ne[2] > 1 ? n_experts : n_dense)++;
            }
        }
        llama_byte_ranges_merge(p.ext);
        llama_byte_ranges_merge(p.single);
        // node 0 copy: its own rows only (everything else is read from the original buffer);
        // node 1 copy: everything outside the sharded extents and the single-copy tables, plus its own rows
        for (const auto & s : p.st) llama_numa_shard_owned(s.t, s.off, s.unit, 0, p.keep[0]);
        {
            std::vector<llama_byte_range> excl = p.ext;
            excl.insert(excl.end(), p.single.begin(), p.single.end());
            llama_byte_ranges_merge(excl);
            p.keep[1] = llama_byte_ranges_complement(excl, 0, p.size);
        }
        for (const auto & s : p.st) llama_numa_shard_owned(s.t, s.off, s.unit, 1, p.keep[1]);
        for (int n = 0; n < 2; ++n) {
            for (auto & r : p.keep[n]) r = { pg_dn(r.first), pg_up(r.second) };   // whole pages, real data
            llama_byte_ranges_merge(p.keep[n]);
            for (const auto & r : p.keep[n]) p.populated[n] += std::min(r.second, pg_up(p.size)) - r.first;
            est_maps += 2*p.keep[n].size() + 2*p.ext.size() + 4;   // populated/hole alternation, huge-page advice
        }
        est_maps += 2*p.ext.size() + 2;                            // released ranges of the original
        if (before_load) {
            // Sharded originals are copied then released: bind whole tensors, balanced by size.
            // The post-repack check uses actual page locations.
            for (const auto & st : p.st) {
                const uintptr_t lo = ((uintptr_t) (p.base + st.off) + page - 1) & ~(uintptr_t) (page - 1);
                const uintptr_t hi = (uintptr_t) (p.base + st.off + ggml_nbytes(st.t)) & ~(uintptr_t) (page - 1);
                if (lo >= hi) continue;
                const int node = load_sharded[0] <= load_sharded[1] ? 0 : 1;
                load_sharded[node] += hi - lo;
                if (node == 1) p.load1.push_back({lo - (uintptr_t) p.base, hi - (uintptr_t) p.base});
            }
            // Match the final lookup-table split, including its huge-page boundaries and tied-head exclusion.
            for (const auto & r : p.single) {
                const size_t mid = std::min(llama_numa_huge_up(p.base, r.first + (r.second - r.first) / 2, huge), r.second);
                const size_t hi = llama_numa_huge_dn(p.base, r.second, huge);
                if (mid < hi) p.load1.push_back({mid, hi});
            }
            llama_byte_ranges_merge(p.load1);
            est_maps += 2*p.load1.size() + 2;
        }
        plans.push_back(std::move(p));
    }
    if (before_load && skipped_host) {
        LLAMA_LOG_WARN("%s: NUMA shard: pre-load peak estimates cover plain CPU weights only; "
                "%.2f GiB of other host buffers retain backend-managed placement. "
                "The full post-repack placement check remains enabled\n", __func__, skipped_host/1073741824.0);
    }
    if (plans.empty()) return true;

    size_t populated_total = 0, populated_node[2] = { 0, 0 }, release_est = 0;
    for (const auto & p : plans) {
        for (int n = 0; n < 2; ++n) { populated_node[n] += p.populated[n]; populated_total += p.populated[n]; }
        for (const auto & r : p.ext) {
            const uintptr_t lo = ((uintptr_t) (p.base + r.first) + page - 1) & ~(uintptr_t) (page - 1);
            const uintptr_t hi =  (uintptr_t) (p.base + r.second)            & ~(uintptr_t) (page - 1);
            if (lo < hi) release_est += hi - lo;
        }
    }
    const size_t window_cap = (size_t) 512 << 20;   // copy/release window: bounds the copy overlap during setup
    // logical working-set estimate, not an RSS or cgroup bound (page rounding, huge pages and file cache add to it)
    const size_t retained_growth = populated_total > release_est ? populated_total - release_est : 0;
    if (window_cap > SIZE_MAX - retained_growth) {
        LLAMA_LOG_ERROR("%s: NUMA shard: window size overflows the setup-memory estimate\n", __func__);
        return false;
    }
    const size_t peak_growth = retained_growth + window_cap;
    if (before_load && total_host > SIZE_MAX - peak_growth) {
        LLAMA_LOG_ERROR("%s: NUMA shard: weight-load memory estimate overflows\n", __func__);
        return false;
    }
    const size_t required = peak_growth + (before_load ? total_host : 0);
    const size_t avail = llama_get_available_ram_bytes();
    LLAMA_LOG_INFO("%s: NUMA shard: %s: host weights %.2f GiB, sharded %.2f GiB (%d dense, %d expert tensors); "
            "copies %.2f GiB (node 0 %.2f, node 1 %.2f), original to release %.2f GiB; estimated setup growth %.2f GiB "
            "(windows of %zu MiB; %.2f GiB available)\n", __func__,
            before_load ? "pre-load estimate" : "post-repack placement",
            total_host/1073741824.0, sharded_bytes/1073741824.0, n_dense, n_experts, populated_total/1073741824.0,
            populated_node[0]/1073741824.0, populated_node[1]/1073741824.0, release_est/1073741824.0,
            peak_growth/1073741824.0, window_cap >> 20, avail/1073741824.0);

    // every populated run and every hole is its own mapping: check the process map limit up front
    const size_t max_maps = llama_read_size_file("/proc/sys/vm/max_map_count");
    const size_t cur_maps = llama_count_maps();
    if (max_maps > 0 && cur_maps + est_maps + 4096 > max_maps) {
        LLAMA_LOG_ERROR("%s: NUMA shard: needs about %zu more memory mappings (%zu in use, vm.max_map_count = %zu). "
                "Raise vm.max_map_count (e.g. sysctl -w vm.max_map_count=1048576).\n",
                __func__, est_maps, cur_maps, max_maps);
        return false;
    }
    if (avail > 0 && (required > avail || (2ull << 30) > avail - required)) {
        LLAMA_LOG_ERROR("%s: NUMA shard: insufficient RAM for %s (need %.2f GiB + 2 GiB margin, %.2f GiB available)\n",
                __func__, before_load ? "weight loading and node copies" : "node copies", required/1073741824.0, avail/1073741824.0);
        return false;
    }

    // Per-node check: each copy is bound to its node, so one node can run out while the total fits (the kernel then
    // kills the process). The placement is replayed in its real order: buffer by buffer, window by window, each
    // window adds both nodes' copy pages, then releases the original's sharded pages it has finished; after each
    // buffer, its remaining original moves (to node 0, the second halves of the single-copy tables to node 1).
    // Before loading, use the planned source ranges and include all plain CPU originals in the peak. After repacking,
    // sample actual locations per 2 MiB chunk (16 pages with alternating parity, also covering older interleaved
    // buffers). The additional peak plus 2 GiB must fit each node's free memory plus file pages less shmem.
    // These are optimistic estimates, not reservations or cgroup bounds.
    {
        const size_t chunk = 2u << 20;
        double cur[2] = { 0.0, 0.0 }, peak[2] = { 0.0, 0.0 };
        auto bump = [&](int n, double d) { cur[n] += d; peak[n] = std::max(peak[n], cur[n]); };
        // bytes of the sorted, merged ranges inside [lo, hi)
        auto overlap = [](const std::vector<llama_byte_range> & v, size_t lo, size_t hi) {
            size_t sum = 0;
            auto it = std::partition_point(v.begin(), v.end(), [lo](const llama_byte_range & r) { return r.second <= lo; });
            for (; it != v.end() && it->first < hi; ++it) sum += std::min(it->second, hi) - std::max(it->first, lo);
            return sum;
        };
        if (before_load) {
            for (const auto & p : plans) {
                size_t on1 = 0;
                for (const auto & r : p.load1) on1 += r.second - r.first;
                bump(0, (double) (p.size - on1));
                bump(1, (double) on1);
                // The allocator may share the first/last page with its metadata. We only bind
                // whole buffer pages and budget those boundary pages on either node.
                for (int n = 0; n < 2; ++n) bump(n, (double) (2*page));
            }
        }
        bool sampled_any = before_load;
        double unknown = 0.0;   // bytes in chunks whose node could not be read
        const int k_samples = 16;
        for (const auto & p : plans) {
            const size_t n_chunks = (p.size + chunk - 1) / chunk;
            // frac[c][0 / 1 / 2] = share of chunk c on node 0 / node 1 / unknown
            std::vector<std::array<double, 3>> frac(n_chunks, std::array<double, 3>{ 0.0, 0.0, 1.0 });
            if (!before_load) {
                std::vector<void *> addrs;
                std::vector<int> status;
                addrs.reserve(n_chunks * k_samples);
                const size_t pages_per_chunk = chunk / page;
                const size_t step = pages_per_chunk / k_samples;   // even (32 pages with 4 KiB pages)
                for (size_t c = 0; c < n_chunks; ++c) {
                    const size_t c0 = c * chunk, c1 = std::min(c0 + chunk, p.size);
                    for (int k = 0; k < k_samples; ++k) {
                        const size_t off = c0 + ((size_t) k * step + (size_t) (k & 1)) * page;
                        addrs.push_back(off < c1 ? (void *) (p.base + (off & ~(page - 1))) : nullptr);
                    }
                }
                status.assign(addrs.size(), -EINVAL);
                const size_t batch = 4096;
                for (size_t i0 = 0; i0 < addrs.size(); i0 += batch) {
                    // pack the valid addresses of this batch (samples past a short last chunk are skipped)
                    std::vector<void *> a; std::vector<size_t> idx;
                    for (size_t i = i0; i < std::min(i0 + batch, addrs.size()); ++i) if (addrs[i]) { a.push_back(addrs[i]); idx.push_back(i); }
                    if (a.empty()) continue;
                    std::vector<int> st(a.size(), -EINVAL);
                    if (ggml_numa_query_pages(a.data(), a.size(), st.data()) < 0) continue;   // stays unknown
                    for (size_t j = 0; j < a.size(); ++j) status[idx[j]] = st[j];
                }
                const int id0 = ggml_numa_node_id(0), id1 = ggml_numa_node_id(1);
                for (size_t c = 0; c < n_chunks; ++c) {
                    int n0 = 0, n1 = 0, nv = 0;
                    for (int k = 0; k < k_samples; ++k) {
                        const size_t i = c * k_samples + k;
                        if (!addrs[i]) continue;
                        ++nv;
                        if (status[i] == id0) ++n0; else if (status[i] == id1) ++n1;
                    }
                    if (nv == 0) continue;
                    frac[c] = { (double) n0 / nv, (double) n1 / nv, (double) (nv - n0 - n1) / nv };
                    if (n0 + n1 > 0) sampled_any = true;
                }
            }
            // released bytes per chunk: whole pages inside the sharded extents
            std::vector<llama_byte_range> rel;
            for (const auto & r : p.ext) {
                // Originals need absolute-address alignment; copy offsets are relative to a page-aligned mmap.
                const uintptr_t lo = ((uintptr_t) (p.base + r.first) + page - 1) & ~(uintptr_t) (page - 1);
                const uintptr_t hi = (uintptr_t) (p.base + r.second) & ~(uintptr_t) (page - 1);
                if (lo < hi) rel.push_back({lo - (uintptr_t) p.base, hi - (uintptr_t) p.base});
            }
            std::vector<llama_byte_range> rel1;
            if (before_load) {
                // Intersect releasable source pages with the exact node-1 load ranges. A chunk
                // average is insufficient here: a row boundary can correlate with a release boundary.
                size_t j = 0;
                for (const auto & r : rel) {
                    while (j < p.load1.size() && p.load1[j].second <= r.first) ++j;
                    for (size_t k = j; k < p.load1.size() && p.load1[k].first < r.second; ++k) {
                        const size_t lo = std::max(r.first, p.load1[k].first);
                        const size_t hi = std::min(r.second, p.load1[k].second);
                        if (lo < hi) rel1.push_back({lo, hi});
                    }
                }
            }
            size_t next_chunk = 0;   // first chunk whose release is not yet counted
            for (size_t lo = 0; lo < p.size; ) {
                const size_t hi = lo + std::min(window_cap, p.size - lo);
                for (int n = 0; n < 2; ++n) bump(n, (double) overlap(p.keep[n], pg_dn(lo), std::min(pg_up(hi), p.alloc)));
                for (; next_chunk < n_chunks && std::min((next_chunk + 1) * chunk, p.size) <= hi; ++next_chunk) {
                    // released pages free memory on the node they are on; the unknown share frees nothing
                    const size_t c0 = next_chunk * chunk, c1 = std::min(c0 + chunk, p.size);
                    const double r = (double) overlap(rel, c0, c1);
                    if (before_load) {
                        const double r1 = (double) overlap(rel1, c0, c1);
                        bump(0, -(r - r1));
                        bump(1, -r1);
                    } else {
                        for (int n = 0; n < 2; ++n) if (frac[next_chunk][n] > 0) bump(n, -r * frac[next_chunk][n]);
                    }
                }
                lo = hi;
            }
            // The early plan already puts retained originals on their final node. The actual
            // post-repack replay below still accounts for any necessary migrations.
            if (before_load) continue;
            // remaining original: retained bytes per chunk, then the moves (node 0 ranges first, then to node 1)
            std::vector<llama_byte_range> to1;
            for (const auto & r : p.single) {
                const size_t mid = std::min(llama_numa_huge_up(p.base, r.first + (r.second - r.first) / 2, huge), r.second);
                const size_t hi  = llama_numa_huge_dn(p.base, r.second, huge);
                if (mid < hi) to1.push_back({mid, hi});
            }
            // a chunk of unknown placement is taken at its worst: released pages free nothing, retained pages
            // land on their destination without freeing anything
            double move[2][2] = { { 0, 0 }, { 0, 0 } };   // [from][to]
            double unk_to[2] = { 0, 0 };
            for (size_t c = 0; c < n_chunks; ++c) {
                const size_t c0 = c * chunk, c1 = std::min(c0 + chunk, p.size);
                const double kept = (double) (c1 - c0) - (double) overlap(rel, c0, c1);
                const double to_1 = (double) overlap(to1, c0, c1);
                const double fu = frac[c][2];
                unknown   += (double) (c1 - c0) * fu;
                unk_to[0] += (kept - to_1) * fu;
                unk_to[1] += to_1 * fu;
                for (int n = 0; n < 2; ++n) {
                    move[n][0] += (kept - to_1) * frac[c][n];
                    move[n][1] += to_1 * frac[c][n];
                }
            }
            bump(0, move[1][0] + unk_to[0]); bump(1, -move[1][0]);   // node 0 phase: node 1's part comes over
            bump(1, move[0][1] + unk_to[1]); bump(0, -move[0][1]);   // node 1 phase: second halves of single-copy tables
        }
        if (!sampled_any) {
            LLAMA_LOG_WARN("%s: NUMA shard: page placement not readable, per-node check inconclusive and skipped\n",
                    __func__);
        } else if (unknown > 0) {
            LLAMA_LOG_INFO("%s: NUMA shard: placement of %.2f GiB of the original not readable; counted at worst case\n",
                    __func__, unknown/1073741824.0);
        }
        for (int n = 0; n < 2 && sampled_any; ++n) {
            const size_t node_avail = llama_numa_node_available(n);
            if (node_avail == 0 && before_load) {
                LLAMA_LOG_ERROR("%s: NUMA shard: cannot check node %d memory before binding weight pages\n", __func__, n);
                return false;
            }
            if (node_avail == 0) {
                LLAMA_LOG_WARN("%s: NUMA shard: node %d memory not readable, per-node check skipped\n", __func__, n);
                continue;
            }
            LLAMA_LOG_INFO("%s: NUMA shard: node %d: estimated %s %.2f GiB; %.2f GiB free + "
                    "reclaimable file pages (optimistic)\n", __func__, n,
                    before_load ? "load/copy peak" : "placement peak growth", peak[n]/1073741824.0, node_avail/1073741824.0);
            if (peak[n] + (double) (2ull << 30) > (double) node_avail) {
                LLAMA_LOG_ERROR("%s: NUMA shard: insufficient RAM on node %d (%s "
                        "%.2f GiB + 2 GiB margin, %.2f GiB free + reclaimable)\n", __func__, n,
                        before_load ? "load/copy peak" : "placement peak growth", peak[n]/1073741824.0,
                        node_avail/1073741824.0);
                return false;
            }
        }
    }

    if (before_load) {
        for (const auto & p : plans) {
            size_t on1 = 0;
            auto bind_range = [&](size_t lo, size_t hi, int node) {
                const uintptr_t a = ((uintptr_t) p.base + lo + page - 1) & ~(uintptr_t) (page - 1);
                const uintptr_t b = ((uintptr_t) p.base + hi) & ~(uintptr_t) (page - 1);
                if (a >= b) return true;
                if (ggml_numa_bind_load((void *) a, b - a, node)) return true;
                LLAMA_LOG_ERROR("%s: NUMA shard: binding weight-load pages to node %d failed: %s; "
                        "loading stopped before reading weights\n", __func__, node, strerror(errno));
                return false;
            };
            for (const auto & r : llama_byte_ranges_complement(p.load1, 0, p.size)) {
                if (!bind_range(r.first, r.second, 0)) return false;
            }
            for (const auto & r : p.load1) {
                if (!bind_range(r.first, r.second, 1)) return false;
                on1 += r.second - r.first;
            }
            LLAMA_LOG_INFO("%s: NUMA shard: weight-load pages bound before first touch: "
                    "node 0 %.2f GiB, node 1 %.2f GiB\n", __func__,
                    (p.size - on1)/1073741824.0, on1/1073741824.0);
        }
        return true;
    }

    // reserve the bookkeeping while the original is intact: no allocation failure between release and registration
    size_t protected_capacity = model.numa_shard_protected.size();
    for (const auto & p : plans) protected_capacity += p.ext.size();
    model.numa_shard_protected.reserve(protected_capacity);
    model.numa_copy_bufs.reserve(model.numa_copy_bufs.size() + plans.size() + 1);
    for (auto & p : plans) {
        p.registration.node_base.resize(ggml_numa_node_count(), nullptr);
    }
    ggml_tensor * extra_out = model.output_mtp_ptr.get();
    const bool copy_extra_out = extra_out && extra_out->data && extra_out->buffer && ggml_backend_buffer_is_host(extra_out->buffer);
    llama_model::numa_copy_buffer extra_registration;
    if (copy_extra_out) {
        extra_registration.node_base.resize(ggml_numa_node_count(), nullptr);
    }

    const int64_t t_start = ggml_time_us();
    auto free_copies = [&plans]() {
        for (auto & p : plans) {
            for (int n = 0; n < 2; ++n) { ggml_numa_free(p.copy[n], p.size); p.copy[n] = nullptr; }
        }
    };

    // phase 1: reserve the node copies (PROT_NONE, no commit charge) and set their page policy. Nothing is populated
    // and the originals are untouched, so a failure here rolls back fully.
    try {
        for (auto & p : plans) {
            for (int n = 0; n < 2; ++n) {
                char * c = (char *) ggml_numa_reserve(p.size, n);
                if (!c) {
                    LLAMA_LOG_ERROR("%s: NUMA shard: reserving the node %d copy failed\n", __func__, n);
                    free_copies();
                    return false;
                }
                p.copy[n] = c;
                // 4 KiB pages in the sparse extents (before anything is populated): a huge page would back the holes
                for (const auto & r : p.ext) {
                    const size_t lo = pg_dn(r.first), hi = std::min(pg_up(r.second), p.alloc);
                    if (lo < hi && madvise(c + lo, hi - lo, MADV_NOHUGEPAGE) != 0) {
                        LLAMA_LOG_ERROR("%s: NUMA shard: madvise(MADV_NOHUGEPAGE) failed: %s\n", __func__, strerror(errno));
                        free_copies();
                        return false;
                    }
                }
            }
        }
    } catch (const std::exception & e) {
        free_copies();
        LLAMA_LOG_ERROR("%s: NUMA shard: reserving sparse copies failed: %s\n", __func__, e.what());
        return false;
    } catch (...) {
        free_copies();
        throw;
    }

    // phase 2: populate the copies window by window. Each window makes the copies' owned pages inside it writable
    // and fills them; then the original's whole pages inside sharded extents that end in the window are released
    // (a page across the window's end goes with the next window), so no window reads a released page. Then what
    // remains of the original is bound to node 0. After the first release there is no rollback: failures abort.
    size_t released = 0, max_window = 0;
    int n_windows = 0;
    const size_t mb_start = model.numa_copy_bufs.size();   // nothing registered yet while this holds
    // make the owned pages of node n's copy inside the window writable (charges their commit)
    auto enable_window = [&](const shard_plan & p, int n, size_t lo, size_t hi) {
        char * c = (char *) p.copy[n];
        const size_t wlo = pg_dn(lo), whi = std::min(pg_up(hi), p.alloc);
        for (const auto & r : p.keep[n]) {
            const size_t a = std::max(r.first, wlo), b = std::min(std::min(r.second, p.alloc), whi);
            if (a < b && mprotect(c + a, b - a, PROT_READ | PROT_WRITE) != 0) return false;
        }
        return true;
    };
    try {
    for (auto & p : plans) {
        std::vector<std::pair<void *, size_t>> rel;
        rel.reserve(p.ext.size());
        size_t k = 0;   // first extent not yet fully released
        for (size_t lo = 0; lo < p.size; ) {
            const size_t hi = lo + std::min(window_cap, p.size - lo);
            for (int n = 0; n < 2; ++n) {
                if (!enable_window(p, n, lo, hi)) {
                    const int err = errno;
                    if (released == 0 && model.numa_copy_bufs.size() == mb_start) {
                        // nothing released or registered yet: the originals are intact, roll back
                        LLAMA_LOG_ERROR("%s: NUMA shard: making the node %d copy's owned pages writable failed: %s "
                                "(commit limit, vm.overcommit_memory=2?)\n", __func__, n, strerror(err));
                        free_copies();
                        return false;
                    }
                    GGML_ABORT("NUMA shard: making the node %d copy's owned pages writable failed after original pages "
                               "were released (%s; commit limit, vm.overcommit_memory=2?)", n, strerror(err));
                }
                llama_numa_copy_ranges((char *) p.copy[n], p.base, p.size, p.keep[n], lo, hi, n);
            }
            const uintptr_t done = ((uintptr_t) (p.base + hi)) & ~(uintptr_t) (page - 1);   // pages ending <= hi
            for (; k < p.ext.size(); ++k) {
                const uintptr_t elo = ((uintptr_t) (p.base + p.ext[k].first) + page - 1) & ~(uintptr_t) (page - 1);
                const uintptr_t ehi =  (uintptr_t) (p.base + p.ext[k].second)            & ~(uintptr_t) (page - 1);
                if (elo >= done) break;                                   // starts in a later window
                uintptr_t rlo = elo;
                if (!rel.empty() && (uintptr_t) rel.back().first + rel.back().second > rlo &&
                                    (uintptr_t) rel.back().first < ehi) {
                    rlo = (uintptr_t) rel.back().first + rel.back().second;  // part released by the last window
                }
                const uintptr_t rhi = std::min(ehi, done);
                if (rlo < rhi) {
                    // a fresh PROT_NONE mapping frees the pages, keeps the range reserved, faults on access and
                    // drops the commit charge (mprotect(PROT_NONE) would keep it)
                    if (mmap((void *) rlo, rhi - rlo, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED,
                             -1, 0) == MAP_FAILED) {
                        GGML_ABORT("NUMA shard: discarding original weight pages failed (%s); cannot complete storage sharding",
                                   strerror(errno));
                    }
                    released += rhi - rlo;
                    if (!rel.empty() && (uintptr_t) rel.back().first + rel.back().second == rlo) {
                        rel.back().second += rhi - rlo;                    // same extent, continued
                    } else {
                        rel.push_back({(void *) rlo, rhi - rlo});
                    }
                }
                if (ehi > done) break;                                    // rest of this extent: next window
            }
            max_window = std::max(max_window, hi - lo);
            ++n_windows;
            lo = hi;
        }
        // what remains of the original goes to node 0, except the second half of each single-copy table (node 1),
        // node 0 first (that also frees node 1). Node 1's half is taken in whole 2 MiB pages: mbind may move a huge
        // page as a whole, which would also move the tensors that share it.
        llama_numa_move_report moves;
        if (p.single.empty()) {
            llama_numa_bind_parallel(p.base, p.size, 0, moves);
        } else {
            std::vector<llama_byte_range> to1;
            for (const auto & r : p.single) {
                const size_t mid = std::min(llama_numa_huge_up(p.base, r.first + (r.second - r.first) / 2, huge), r.second);
                const size_t hi  = llama_numa_huge_dn(p.base, r.second, huge);
                if (mid < hi) to1.push_back({mid, hi});
            }
            for (const auto & r : llama_byte_ranges_complement(to1, 0, p.size)) {
                llama_numa_bind_parallel(p.base + r.first, r.second - r.first, 0, moves);
            }
            for (const auto & r : to1) {
                llama_numa_bind_parallel(p.base + r.first, r.second - r.first, 1, moves);
            }
        }
        llama_numa_report_moves(__func__, "a weight buffer", moves);
        for (const auto & r : rel) {
            model.numa_shard_protected.push_back(r);
        }

        auto & mb = p.registration;
        mb.buf  = p.buf;
        mb.size = p.size;
        mb.node_base[0] = p.base;      // fully copied tensors on node 0: the original buffer
        mb.node_base[1] = p.copy[1];
        mb.shard0       = p.copy[0];   // sharded tensors on node 0: its sparse copy
        model.numa_copy_bufs.push_back(std::move(mb));
    }
    } catch (const std::exception & e) {
        GGML_ABORT("NUMA shard: failure while populating copies / releasing original weight pages: %s", e.what());
    }

    // point every (non-view) host weight tensor at its per-node data and mark the sharded ones
    int n_copied = 0;
    for (struct ggml_context * ctx : model.ctxs) {
        for (struct ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
            if (!t->data || t->view_src || !t->buffer || !ggml_backend_buffer_is_host(t->buffer)) continue;
            const llama_model::numa_copy_buffer * mb = nullptr;
            for (auto & cand : model.numa_copy_bufs) {
                if (cand.buf == t->buffer) { mb = &cand; break; }
            }
            if (!mb) continue;
            if (single_set.count(t)) continue;   // one copy: every node reads tensor->data (the original)
            const size_t off  = (size_t) ((const char *) t->data - (const char *) mb->node_base[0]);
            const auto   uit  = unit_of.find(t);
            void * node_data[GGML_NUMA_MAX_NODES] = { nullptr };
            node_data[0] = (char *) (uit != unit_of.end() ? mb->shard0 : mb->node_base[0]) + off;
            node_data[1] = (char *) mb->node_base[1] + off;
            ggml_numa_tensor_set_copies(t, node_data);
            if (uit != unit_of.end()) ggml_numa_tensor_set_shard_unit(t, uit->second);
            ++n_copied;
        }
    }

    // the requantized output head (-mtprot) has its own buffer: copied to both nodes
    if (copy_extra_out) {
        auto & mb = extra_registration;
        mb.buf  = extra_out->buffer;
        mb.size = ggml_backend_buffer_get_size(extra_out->buffer);
        void * base = ggml_backend_buffer_get_base(extra_out->buffer);
        mb.node_base[0] = base;
        llama_numa_move_report moves;
        llama_numa_bind_parallel(base, mb.size, 0, moves);
        llama_numa_report_moves(__func__, "the output head", moves);
        void * p1 = llama_numa_copy_to_node(base, mb.size, 1);
        if (p1) {
            mb.node_base[1] = p1;
            const size_t off = (size_t) ((const char *) extra_out->data - (const char *) base);
            void * node_data[GGML_NUMA_MAX_NODES] = { nullptr };
            node_data[0] = (char *) base + off;
            node_data[1] = (char *) p1 + off;
            ggml_numa_tensor_set_copies(extra_out, node_data);
            model.numa_copy_bufs.push_back(std::move(mb));
            ++n_copied;
        } else {
            LLAMA_LOG_WARN("%s: NUMA shard: could not copy %s to node 1\n", __func__, extra_out->name);
        }
    }

    if (n_single > 0) {
        LLAMA_LOG_INFO("%s: NUMA shard: %d lookup tables (%.2f GiB) kept as one copy, split between the nodes\n",
                __func__, n_single, single_bytes/1073741824.0);
    }
    size_t reserved = 0;
    for (const auto & p : plans) reserved += p.alloc;
    LLAMA_LOG_INFO("%s: NUMA shard: %d weight tensors placed in %.1f s (%d windows, largest %.0f MiB); per node copy: "
            "reserved %.2f GiB, populated node 0 %.2f GiB (sharded rows only), node 1 %.2f GiB; original released %.2f GiB\n",
            __func__, n_copied, (ggml_time_us() - t_start)*1e-6, n_windows, max_window/1048576.0, reserved/1073741824.0,
            populated_node[0]/1073741824.0, populated_node[1]/1073741824.0, released/1073741824.0);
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
    if (!ggml_numa_shard_active() || !model.numa_copy_bufs.empty()) {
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
