//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//

#ifdef GGML_NUMA_SHARD
#include "ggml-numa-impl.h"
#include "ggml-impl.h"

#include <errno.h>
#include <stdio.h>

#if GGML_USE_IQK_MULMAT
#include "iqk/iqk_mul_mat.h"
#endif

#if defined(__gnu_linux__)
#include <stdatomic.h>
#include <syscall.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#define UNUSED GGML_UNUSED

//
// NUMA shard
//

// rows of one ownership unit of a sharded weight, resolved through views (0 = not sharded)
int64_t ggml_numa_tensor_shard_unit(const struct ggml_tensor * t) {
    for (const struct ggml_tensor * a = t; a; a = a->view_src) {
        if (a->data_numa) {
            return ((const struct ggml_numa_copies *) a->data_numa)->shard_unit;
        }
    }
    return 0;
}

// Row ownership: one boundary per weight, independent of the op and the thread count. B = rows/2 rounded down
// to a multiple of 16 (fits 4-, 8- and 16-row interleaved layouts); node 0 owns rows [0, B), node 1 the rest.
int64_t ggml_numa_owner_boundary(int64_t rows) {
    return (rows / 2) / 16 * 16;
}

// large 2D weight with per-node copies
static bool ggml_numa_owner_eligible(const struct ggml_tensor * w) {
    return ggml_n_dims(w) == 2 && w->ne[1] >= 768 && ggml_nbytes(w) >= (1u << 20) &&
           ggml_numa_tensor_data(w, 0) != ggml_numa_tensor_data(w, 1);
}

// Dense matmul: rows are split at B first, then among the threads of each node, so each node reads only its own
// rows. Applies to every batch size and batch count (a 2D weight is broadcast over the batches). Returns false
// when the split does not apply; else the thread's owned row range, its index and the thread count in its node.
bool ggml_numa_owner_range(const struct ggml_tensor * w, int ith, int nth,
                                  int64_t * row0, int64_t * row1, int * ith_n, int * nth_n) {
    if (nth < 2 || !ggml_numa_shard_active()) return false;
    if (!ggml_numa_owner_eligible(w) || w->ne[1] % 32 != 0) return false;
    const int node = ggml_numa_node_for_thread(ith, nth);
    int t0 = -1, t1 = 0;
    for (int t = 0; t < nth; ++t) {
        if (ggml_numa_node_for_thread(t, nth) == node) { if (t0 < 0) t0 = t; t1 = t + 1; }
    }
    if (t0 < 0 || t1 - t0 == nth) return false;   // the whole team is on one node
    const int64_t B = ggml_numa_owner_boundary(w->ne[1]);
    *row0  = node == 0 ? 0 : B;
    *row1  = node == 0 ? B : w->ne[1];
    *ith_n = ith - t0;
    *nth_n = t1 - t0;
    return true;
}

// MoE experts: every expert's rows are split at B (per half for merged gate/up: the caller passes the half's
// row count). Each node's threads take chunks of their node's rows of the active experts from a per-node
// counter. Returns false when the split does not apply; else the thread's node, its index and the thread
// count in its node, and the thread count of each node.
bool ggml_numa_owner_experts(const struct ggml_tensor * w, int64_t rows, int ith, int nth,
                                    int * node, int * ith_n, int * nth_n, int nth_node[2]) {
    if (nth < 2 || !ggml_numa_shard_active()) return false;
    if (rows < 64 || rows % 32 != 0 || ggml_numa_tensor_data(w, 0) == ggml_numa_tensor_data(w, 1)) return false;
    nth_node[0] = nth_node[1] = 0;
    int t0 = -1;
    const int my = ggml_numa_node_for_thread(ith, nth);
    for (int t = 0; t < nth; ++t) {
        const int k = ggml_numa_node_for_thread(t, nth);
        if (k < 0 || k > 1) return false;
        nth_node[k]++;
        if (k == my && t0 < 0) t0 = t;
    }
    if (!nth_node[0] || !nth_node[1]) return false;
    *node = my; *ith_n = ith - t0; *nth_n = nth_node[my];
    return true;
}

// A sharded weight (or a view of one) must be read through an owned path whose ownership unit is the tensor's
// own: anything else would read the holes of a node's copy. Stop with a message instead of a fault in a kernel.
void ggml_numa_shard_require(const struct ggml_tensor * w, int64_t rows, bool owned, const char * op) {
    if (!w) return;
    const int64_t unit = ggml_numa_tensor_shard_unit(w);
    if (unit == 0 || (owned && rows == unit)) return;
    GGML_ABORT("NUMA shard: %s cannot read sharded weight %s through its owned rows "
               "(rule rows %lld, ownership unit %lld, owned path %d)",
               op, w->name, (long long) rows, (long long) unit, (int) owned);
}

// Called only after the IQK path is unavailable. Only sharded weights are unsafe in the generic kernels (their
// released rows are PROT_NONE in the original); every other tensor's original is complete.
// This checks storage safety only: a node-owned expert path must still abort on IQK failure, even for
// complete weights, because other workers may already have returned and cannot join a team-wide fallback.
void ggml_numa_no_fallback(const struct ggml_tensor * dst, const char * reason) {
    if (!ggml_numa_shard_active()) {
        return;
    }
    // weight operands: src[0], and src[1] for the fused up/gate ops
    const struct ggml_tensor * src = NULL;
    for (int i = 0; i < 2 && !src; ++i) {
        if (dst->src[i] && ggml_numa_tensor_shard_unit(dst->src[i])) {
            src = dst->src[i];
        }
    }
    if (!src) {
        return;
    }
    GGML_ABORT("NUMA shard: %s (%s): %s; weight %s, type %s, shape [%lld, %lld, %lld, %lld]. "
               "Generic ggml fallback is not supported with --numa shard; use a supported IQK path "
               "or another NUMA strategy",
               ggml_op_desc(dst), dst->name, reason, src->name, ggml_type_name(src->type),
               (long long) src->ne[0], (long long) src->ne[1], (long long) src->ne[2], (long long) src->ne[3]);
}

#if defined(__gnu_linux__)
#ifndef MPOL_BIND
#define MPOL_BIND 2
#endif
#ifndef MPOL_MF_MOVE
#define MPOL_MF_MOVE (1 << 1)
#endif
#ifndef MPOL_MF_STRICT
#define MPOL_MF_STRICT (1 << 0)
#endif

static long ggml_sys_mbind(void * addr, unsigned long len, int mode,
                           const unsigned long * nodemask, unsigned long maxnode, unsigned flags) {
#if defined(SYS_mbind)
    return syscall(SYS_mbind, addr, len, mode, nodemask, maxnode, flags);
#else
    UNUSED(addr); UNUSED(len); UNUSED(mode); UNUSED(nodemask); UNUSED(maxnode); UNUSED(flags);
    errno = ENOSYS;
    return -1;
#endif
}
#endif

#define GGML_NUMA_HUGE_ALIGN ((size_t) (2u << 20)) // 2 MiB

#if defined(__gnu_linux__)
static void * ggml_numa_map(size_t size, int node, bool reserve_only) {
    size_t aligned = (size + GGML_NUMA_HUGE_ALIGN - 1) & ~(GGML_NUMA_HUGE_ALIGN - 1);
    // a private writable mapping is charged to the commit limit in full at mmap time, populated or not; a
    // PROT_NONE one is not, and a later mprotect(PROT_WRITE) charges only the pages it makes writable
    void * p = reserve_only
        ? mmap(NULL, aligned, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0)
        : mmap(NULL, aligned, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) {
        return NULL;
    }
    // bind the pages to the node (strict); this also exempts them from automatic NUMA balancing. Without the
    // binding the pages would land wherever they are first touched, so a failure fails the allocation.
    if (node >= 0 && node < (int) ggml_numa_detected_node_count()) {
        const size_t bits = 8 * sizeof(unsigned long);
        unsigned long nodemask[(GGML_NUMA_MAX_NODES + 8 * sizeof(unsigned long) - 1) / (8 * sizeof(unsigned long))];
        memset(nodemask, 0, sizeof(nodemask));
        nodemask[node / bits] |= 1UL << (node % bits);
        if (ggml_sys_mbind(p, aligned, MPOL_BIND, nodemask, GGML_NUMA_MAX_NODES + 1, 0) != 0) {
            const int err = errno;
            fprintf(stderr, "%s: binding %zu bytes to NUMA node %d failed: %s\n", __func__, aligned, node, strerror(err));
            munmap(p, aligned);
            errno = err;
            return NULL;
        }
    }
#if defined(MADV_HUGEPAGE)
    // huge pages for the node copies (THP "madvise" mode would otherwise give them 4 KiB pages); the caller
    // refuses them on ranges that must stay sparse before anything there is populated
    madvise(p, aligned, MADV_HUGEPAGE);
#endif
    return p;
}
#endif

void * ggml_numa_alloc(size_t size, int node) {
#if defined(__gnu_linux__)
    return ggml_numa_map(size, node, false);
#else
    UNUSED(node);
    return malloc(size);
#endif
}

void * ggml_numa_reserve(size_t size, int node) {
#if defined(__gnu_linux__)
    return ggml_numa_map(size, node, true);
#else
    UNUSED(size); UNUSED(node);
    return NULL;
#endif
}

void ggml_numa_free(void * ptr, size_t size) {
    if (!ptr) {
        return;
    }
#if defined(__gnu_linux__)
    size_t aligned = (size + GGML_NUMA_HUGE_ALIGN - 1) & ~(GGML_NUMA_HUGE_ALIGN - 1);
    munmap(ptr, aligned);
#else
    UNUSED(size);
    free(ptr);
#endif
}

void ggml_numa_advise_huge_pages(void * ptr, size_t size, bool huge) {
#if defined(__gnu_linux__) && defined(MADV_HUGEPAGE) && defined(MADV_NOHUGEPAGE)
    if (!ptr || !ggml_numa_shard_active()) {
        return;
    }
    const uintptr_t unit = huge ? (uintptr_t) GGML_NUMA_HUGE_ALIGN : (uintptr_t) ggml_numa_page_size();
    const uintptr_t lo = ((uintptr_t) ptr + unit - 1) & ~(unit - 1);
    const uintptr_t hi = ((uintptr_t) ptr + size) & ~(unit - 1);
    if (hi > lo) {
        madvise((void *) lo, hi - lo, huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
    }
#else
    UNUSED(ptr); UNUSED(size); UNUSED(huge);
#endif
}

// best-effort migration of an already-populated range (e.g. the original weight buffer) onto a
// given node. Used to make node 0's "copy" (which aliases the original buffer) node-0-local.
bool ggml_numa_bind(void * ptr, size_t size, int node) {
#if defined(__gnu_linux__)
    if (!ptr || node < 0 || node >= (int) ggml_numa_detected_node_count()) {
        errno = EINVAL;
        return false;
    }
    const uintptr_t pg = (uintptr_t) ggml_numa_page_size();
    uintptr_t start = (uintptr_t) ptr;
    uintptr_t aligned_start = start & ~(pg - 1);
    size_t len = size + (size_t) (start - aligned_start);
    const size_t bits = 8 * sizeof(unsigned long);
    unsigned long nodemask[(GGML_NUMA_MAX_NODES + 8 * sizeof(unsigned long) - 1) / (8 * sizeof(unsigned long))];
    memset(nodemask, 0, sizeof(nodemask));
    nodemask[node / bits] |= 1UL << (node % bits);
    return ggml_sys_mbind((void *) aligned_start, len, MPOL_BIND, nodemask, GGML_NUMA_MAX_NODES + 1, MPOL_MF_MOVE) == 0;
#else
    UNUSED(ptr); UNUSED(size); UNUSED(node);
    errno = ENOSYS;
    return false;
#endif
}

bool ggml_numa_bind_load(void * ptr, size_t size, int node) {
#if defined(__gnu_linux__)
    const size_t pg = ggml_numa_page_size();
    if (!ptr || !size || (uintptr_t) ptr % pg || size % pg ||
        node < 0 || node >= GGML_NUMA_MAX_NODES || node >= (int) ggml_numa_detected_node_count()) {
        errno = EINVAL;
        return false;
    }
    const size_t bits = 8 * sizeof(unsigned long);
    unsigned long nodemask[(GGML_NUMA_MAX_NODES + 8 * sizeof(unsigned long) - 1) / (8 * sizeof(unsigned long))];
    memset(nodemask, 0, sizeof(nodemask));
    nodemask[node / bits] |= 1UL << (node % bits);
    // Absent pages must fault on this node, even under page-cache pressure. Present pages must
    // migrate too: silently accepting an unmovable (e.g. pinned) page would defeat the load plan.
    return ggml_sys_mbind(ptr, size, MPOL_BIND, nodemask, GGML_NUMA_MAX_NODES + 1,
                         MPOL_MF_MOVE | MPOL_MF_STRICT) == 0;
#else
    UNUSED(ptr); UNUSED(size); UNUSED(node);
    errno = ENOSYS;
    return false;
#endif
}

size_t ggml_numa_page_size(void) {
#if defined(__gnu_linux__)
    const long pg = sysconf(_SC_PAGESIZE);
    return pg > 0 ? (size_t) pg : 4096;
#else
    return 4096;
#endif
}

int ggml_numa_query_pages(void * const * pages, size_t n, int * status) {
#if defined(__gnu_linux__) && defined(SYS_get_mempolicy)
    if (n == 0) return 0;
#if defined(SYS_move_pages)
    static atomic_int move_pages_refused = 0;
    if (!atomic_load(&move_pages_refused)) {
        if (syscall(SYS_move_pages, 0, (unsigned long) n, (void **) (uintptr_t) pages, NULL, status, 0) == 0) return 0;
        if (errno != EPERM && errno != ENOSYS) return -1;
        atomic_store(&move_pages_refused, 1);
    }
#endif
    // best-effort fallback: mincore does not fault pages in, and get_mempolicy is asked only about pages mincore
    // saw resident. Not strictly non-faulting: a page that leaves memory between the two calls (reclaim, swap) is
    // faulted back in by get_mempolicy. move_pages above is the only strictly non-faulting query.
    const uintptr_t pg = (uintptr_t) ggml_numa_page_size();
    for (size_t i = 0; i < n; ++i) {
        void * a = (void *) ((uintptr_t) pages[i] & ~(pg - 1));
        unsigned char vec = 0;
        if (mincore(a, pg, &vec) != 0) { status[i] = -(errno == ENOMEM ? EFAULT : errno); continue; }
        if (!(vec & 1))                { status[i] = -ENOENT; continue; }
        int node = -1;
        status[i] = syscall(SYS_get_mempolicy, &node, NULL, 0, a, 1 | 2) == 0 ? node : -errno;
    }
    return 1;
#else
    UNUSED(pages);
    UNUSED(n);
    UNUSED(status);
    errno = ENOSYS;
    return -1;
#endif
}

bool ggml_delta_net_thread_heads(int head_dim, int n_heads, int ith0, int ith1, int nth, int * h0, int * h1) {
#if GGML_USE_IQK_MULMAT
    return iqk_fused_delta_net_thread_heads(head_dim, n_heads, ith0, ith1, nth, h0, h1);
#else
    // ggml_compute_forward_delta_net_f32 fallback: whole-head split
    UNUSED(head_dim);
    if (nth <= 0 || ith0 < 0 || ith1 < ith0 || ith1 > nth || n_heads <= 0 || !h0 || !h1) {
        return false;
    }
    const int hpt = (n_heads + nth - 1) / nth;
    *h0 = MIN(ith0 * hpt, n_heads);
    *h1 = MIN(ith1 * hpt, n_heads);
    return true;
#endif
}

void ggml_numa_tensor_set_copies(struct ggml_tensor * tensor, void * const * node_data) {
    int n = ggml_numa_node_count();
    struct ggml_numa_copies * m = (struct ggml_numa_copies *) tensor->data_numa;
    if (!m) {
        m = (struct ggml_numa_copies *) malloc(sizeof(struct ggml_numa_copies));
        GGML_ASSERT(m);
        for (int i = 0; i < GGML_NUMA_MAX_NODES; ++i) {
            m->data[i] = NULL;
        }
        m->shard_unit = 0;
        tensor->data_numa = m;
    }
    for (int i = 0; i < n && i < GGML_NUMA_MAX_NODES; ++i) {
        m->data[i] = node_data[i];
    }
}

void * ggml_numa_tensor_node_data(const struct ggml_tensor * tensor, int node) {
    GGML_ASSERT(tensor && node >= 0 && node < GGML_NUMA_MAX_NODES);
    return ggml_numa_tensor_data(tensor, node);
}

void ggml_numa_tensor_set_shard_unit(struct ggml_tensor * tensor, int64_t unit) {
    GGML_ASSERT(tensor && !tensor->view_src && tensor->data_numa && unit >= 0);
    ((struct ggml_numa_copies *) tensor->data_numa)->shard_unit = unit;
}

void ggml_numa_tensor_clear_copies(struct ggml_tensor * tensor) {
    if (tensor->data_numa) {
        free(tensor->data_numa);
        tensor->data_numa = NULL;
    }
}

// Copy node 0's data to the other nodes' copies of a fully copied tensor after a write that bypassed the graph
// copy replication (state restore, K-shift, cache clear). No-op for a tensor without copies.
void ggml_numa_tensor_resync(struct ggml_tensor * tensor) {
    if (!tensor || !tensor->data_numa) {
        return;
    }
    struct ggml_numa_copies * m = (struct ggml_numa_copies *) tensor->data_numa;
    if (m->shard_unit) GGML_ABORT("NUMA shard: resync of sharded weight %s", tensor->name);   // whole-tensor copy
    const int    nodes  = ggml_numa_node_count();
    const size_t nbytes = ggml_nbytes(tensor);
    for (int n = 1; n < nodes; ++n) { // node 0 aliases tensor->data
        if (m->data[n] && m->data[n] != tensor->data) {
            memcpy(m->data[n], tensor->data, nbytes);
        }
    }
}

// Resolve copies on the tensor itself or on the base of a view.
static const struct ggml_numa_copies * ggml_numa_kv_copies(const struct ggml_tensor * tensor) {
    for (const struct ggml_tensor * t = tensor; t; t = t->view_src) {
        if (t->data_numa) {
            return (const struct ggml_numa_copies *) t->data_numa;
        }
    }
    return NULL;
}

bool ggml_numa_needs_kv_replication(const struct ggml_tensor * dst) {
    return ggml_numa_kv_copies(dst) != NULL && ggml_numa_node_count() >= 2;
}

// After a cpy/dup wrote node 0's copy of a KV tensor view, write the same rows to the other nodes' copies, so
// each node reads valid K/V locally. The caller synchronizes the workers before replication.
void ggml_numa_replicate_kv_write(struct ggml_tensor * dst, int ith, int nth) {
    const struct ggml_numa_copies * m = ggml_numa_kv_copies(dst);
    if (!m) {
        return;
    }
    const int nodes = ggml_numa_node_count();
    if (nodes < 2) {
        return;
    }

    const size_t  run   = ggml_row_size(dst->type, dst->ne[0]); // contiguous bytes per dim-0 row
    const int64_t n1    = dst->ne[1], n2 = dst->ne[2], n3 = dst->ne[3];
    const int64_t nrows = n1*n2*n3;
    const char *  base0 = (const char *) m->data[0]; // node 0 aliases the root tensor's data
    // Split the copy by bytes, not by rows: a recurrent-state write is often a single large row,
    // and striding by rows would leave thread 0 copying all of it while the others wait at the
    // next barrier. Each thread copies one contiguous slice of the (nrows x run) byte range.
    const size_t total = (size_t) nrows * run;
    const size_t chunk = 64; // keep slice boundaries cache-line aligned
    const size_t per   = ((total + nth - 1) / nth + chunk - 1) / chunk * chunk;
    size_t       b     = MIN(total, (size_t) ith * per);
    const size_t b_end = MIN(total, b + per);
    while (b < b_end) {
        const int64_t r   = (int64_t) (b / run);
        const size_t  in  = b % run;
        const size_t  len = MIN(run - in, b_end - b);
        const int64_t i1  = r % n1;
        const int64_t i2  = (r / n1) % n2;
        const int64_t i3  = r / (n1*n2);
        char * row0 = (char *) dst->data + i1*dst->nb[1] + i2*dst->nb[2] + i3*dst->nb[3];
        const size_t off = (size_t) (row0 - base0) + in;
        for (int n = 1; n < nodes; ++n) {
            memcpy((char *) m->data[n] + off, row0 + in, len);
        }
        b += len;
    }
}

// --numa shard: only ops with an owned path may read a sharded weight, and only as their weight operand (shape
// and team conditions are checked in those kernels). Single-threaded, before the workers start.
void ggml_numa_shard_check_graph(const struct ggml_cgraph * cgraph) {
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const struct ggml_tensor * node = cgraph->nodes[i];
        const enum ggml_op op = node->op;
        if (op == GGML_OP_NONE || op == GGML_OP_RESHAPE || op == GGML_OP_VIEW ||
            op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE) {
            continue;   // no data access
        }
        if (ggml_numa_tensor_shard_unit(node)) {
            GGML_ABORT("NUMA shard: op %s writes sharded weight storage through %s; weights must stay read-only",
                       ggml_op_desc(node), node->name);
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            const struct ggml_tensor * src = node->src[j];
            if (!src || !ggml_numa_tensor_shard_unit(src)) continue;
            const bool ok = ((op == GGML_OP_MUL_MAT || op == GGML_OP_MUL_MAT_ID) && j == 0) ||
                            ((op == GGML_OP_MOE_FUSED_UP_GATE || op == GGML_OP_FUSED_UP_GATE) && (j == 0 || j == 1));
            if (!ok) {
                GGML_ABORT("NUMA shard: op %s (%s) reads sharded weight %s as operand %d",
                           ggml_op_desc(node), node->name, src->name, j);
            }
        }
    }
}

#endif // GGML_NUMA_SHARD
