//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//

#ifdef GGML_NUMA_SHARD
#include "ggml-numa-impl.h"
#include "ggml-impl.h"
#include "ggml-backend.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef GGML_USE_OPENMP
#include <omp.h>
#endif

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

// Prefer one thread per physical core, then the next SMT sibling. Within each
// pass take one CPU from each L3 group before taking a second from any group.
static int compare_cpus(const void * a, const void * b) {
    const struct ggml_numa_cpu * x = a;
    const struct ggml_numa_cpu * y = b;
    if (x->sibling != y->sibling) return x->sibling - y->sibling;
    if (x->rank != y->rank) return x->rank - y->rank;
    return x->id - y->id;
}

void ggml_numa_order_cpus(struct ggml_numa_cpu * cpus, int count) {
    for (int i = 0; i < count; ++i) {
        struct ggml_numa_cpu * cpu = &cpus[i];
        cpu->sibling = 0;
        cpu->rank = 0;
        for (int j = 0; j < i; ++j) {
            cpu->sibling += cpus[j].core == cpu->core;
        }
        for (int j = 0; j < i; ++j) {
            cpu->rank += cpus[j].l3 == cpu->l3 && cpus[j].sibling == cpu->sibling;
        }
    }
    qsort(cpus, count, sizeof(*cpus), compare_cpus);
}

#if defined(__gnu_linux__)
// Inverse boundary of ggml_numa_node_for_thread(), including odd teams.
static int ggml_numa_first_thread(int node, int nth, int n_nodes) {
    return (node * nth + n_nodes - 1) / n_nodes;
}

// The first CPU in a sysfs list identifies the whole group, even when that
// CPU itself is outside the inherited mask. Never use it as a pin target.
static int read_cpu_id(int cpu, const char * file) {
    char path[160];
    snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/%s", cpu, file);
    FILE * f = fopen(path, "r");
    if (!f) return -1;
    int id;
    const int rv = fscanf(f, "%d", &id);
    fclose(f);
    return rv == 1 ? id : -1;
}

// Initialized once with the NUMA masks. A zero count keeps the node-wide
// fallback when sibling topology is unavailable.
static struct ggml_numa_placement {
    int ids[GGML_NUMA_MAX_CPUS];
    int count;
    bool pin_partial;
} g_placement[GGML_NUMA_MAX_NODES];

static void init_node_placement(int node, const cpu_set_t * allowed) {
    struct ggml_numa_cpu cpus[GGML_NUMA_MAX_CPUS];
    int count = 0;
    for (int cpu = 0; cpu < GGML_NUMA_MAX_CPUS; ++cpu) {
        if (CPU_ISSET(cpu, allowed)) cpus[count++].id = cpu;
    }
    if (count == 0) {
        GGML_ABORT("--numa shard needs at least one allowed CPU on node %d", ggml_numa_node_id(node));
    }

    // Cache indices are not necessarily cache levels. L3 sharing is optional.
    char cache[64];
    bool have_l3 = false;
    for (int i = 0; i < 16; ++i) {
        snprintf(cache, sizeof(cache), "cache/index%d/level", i);
        const int level = read_cpu_id(cpus[0].id, cache);
        if (level < 0) break;
        if (level == 3) {
            snprintf(cache, sizeof(cache), "cache/index%d/shared_cpu_list", i);
            have_l3 = true;
            break;
        }
    }

    for (int i = 0; i < count; ++i) {
        cpus[i].core = read_cpu_id(cpus[i].id, "topology/thread_siblings_list");
        if (cpus[i].core < 0) return;
        cpus[i].l3 = have_l3 ? read_cpu_id(cpus[i].id, cache) : -1;
        if (cpus[i].l3 < 0) have_l3 = false;
    }
    if (!have_l3) {
        for (int i = 0; i < count; ++i) cpus[i].l3 = 0;
    }
    ggml_numa_order_cpus(cpus, count);
    struct ggml_numa_placement * p = &g_placement[node];
    p->count = count;
    p->pin_partial = have_l3;
    for (int i = 0; i < count; ++i) {
        p->ids[i] = cpus[i].id;
        if (cpus[i].sibling > 0) p->pin_partial = true;
    }
}

void ggml_numa_shard_omp_cpuset(cpu_set_t * cpuset) {
#if defined(GGML_USE_OPENMP) && _OPENMP >= 201511
    cpu_set_t places;
    CPU_ZERO(&places);
    int ids[GGML_NUMA_MAX_CPUS];
    for (int p = 0; p < omp_get_num_places(); ++p) {
        const int n = omp_get_place_num_procs(p);
        if (n <= 0 || n > GGML_NUMA_MAX_CPUS) continue;
        omp_get_place_proc_ids(p, ids);
        for (int i = 0; i < n; ++i) {
            if (ids[i] >= 0 && ids[i] < CPU_SETSIZE) CPU_SET(ids[i], &places);
        }
    }
    if (CPU_COUNT(&places)) {
        *cpuset = places;
    }
#else
    UNUSED(cpuset);
#endif
}

#define GGML_MPOL_F_MEMS_ALLOWED (1 << 2) // get_mempolicy: return the cpuset's memory nodes

void ggml_numa_shard_init_placement(const cpu_set_t * allowed, uint32_t n_nodes, int * shard_nodes, uint32_t * n_shard_nodes) {
    // when the cpuset's memory nodes are unreadable, every node with allowed CPUs counts
    const size_t bits = 8 * sizeof(unsigned long);
    unsigned long mems[1024 / (8 * sizeof(unsigned long))];
    memset(mems, 0, sizeof(mems));
    const bool have_mems = syscall(SYS_get_mempolicy, NULL, mems, (unsigned long) (sizeof(mems) * 8), NULL,
                                   GGML_MPOL_F_MEMS_ALLOWED) == 0;
    *n_shard_nodes = 0;
    for (uint32_t node = 0; node < n_nodes; ++node) {
        if (CPU_COUNT(&allowed[node]) && (!have_mems || (mems[node / bits] >> (node % bits)) & 1)) {
            shard_nodes[(*n_shard_nodes)++] = (int) node;
        }
    }

    if (!ggml_numa_shard_active()) return;
    const int n = ggml_numa_node_count();
    for (int node = 0; node < n; ++node) {
        init_node_placement(node, &allowed[ggml_numa_node_id(node)]);
    }
}

int ggml_numa_shard_cpu(int node, int ith, int nth) {
    const struct ggml_numa_placement * p = &g_placement[node];
    const int n = ggml_numa_node_count();
    const int first = ggml_numa_first_thread(node, nth, n);
    const int workers = ggml_numa_first_thread(node + 1, nth, n) - first;
    // Without L3 information or SMT siblings to avoid, a prefix of CPU IDs
    // can concentrate a partial team on just a few hidden cache domains.
    if (workers > p->count || (workers < p->count && !p->pin_partial)) {
        return -1;
    }
    return p->ids[ith - first];
}
#endif

// rows of one ownership unit of a sharded weight, resolved through views (0 = not sharded)
int64_t ggml_numa_tensor_shard_unit(const struct ggml_tensor * t) {
    for (const struct ggml_tensor * a = t; a; a = a->view_src) {
        if (a->data_numa) {
            return ((const struct ggml_numa_copies *) a->data_numa)->shard_unit;
        }
    }
    return 0;
}

// Row ownership: fixed per weight and node count, independent of the op and the thread count.
void ggml_numa_owner_rows(int64_t rows, int node, int n_nodes, int64_t * r0, int64_t * r1) {
    *r0 = node <= 0 ? 0 : (node * rows / n_nodes) / 16 * 16;
    *r1 = node >= n_nodes - 1 ? rows : ((node + 1) * rows / n_nodes) / 16 * 16;
}

int64_t ggml_numa_owner_boundary(int64_t rows) {
    int64_t r0, r1;
    ggml_numa_owner_rows(rows, 0, 2, &r0, &r1);
    return r1;
}

// Directly placed weights share one pointer. Full replicas have distinct pointers.
static bool ggml_numa_has_owners(const struct ggml_tensor * w) {
    return ggml_numa_tensor_shard_unit(w) > 0 || ggml_numa_tensor_data(w, 0) != ggml_numa_tensor_data(w, 1);
}

static bool ggml_numa_owner_eligible(const struct ggml_tensor * w) {
    return ggml_n_dims(w) == 2 && w->ne[1] >= 768 && ggml_nbytes(w) >= (1u << 20) &&
           ggml_numa_has_owners(w);
}

// Dense matmul: rows are split between the nodes first (ggml_numa_owner_rows), then among the threads of each
// node, so each node reads only its own rows. Applies to every batch size and batch count (a 2D weight is
// broadcast over the batches). Every node needs a thread: a team smaller than the node count does not split.
// Returns false when the split does not apply; else the thread's owned row range, its index and the thread
// count in its node.
bool ggml_numa_owner_range(const struct ggml_tensor * w, int ith, int nth,
                                  int64_t * row0, int64_t * row1, int * ith_n, int * nth_n) {
    if (!ggml_numa_shard_active() || nth < ggml_numa_node_count()) return false;
    if (!ggml_numa_owner_eligible(w) || w->ne[1] % 32 != 0) return false;
    const int node = ggml_numa_node_for_thread(ith, nth);
    int t0 = -1, t1 = 0;
    for (int t = 0; t < nth; ++t) {
        if (ggml_numa_node_for_thread(t, nth) == node) { if (t0 < 0) t0 = t; t1 = t + 1; }
    }
    if (t0 < 0 || t1 - t0 == nth) return false;   // the whole team is on one node
    ggml_numa_owner_rows(w->ne[1], node, ggml_numa_node_count(), row0, row1);
    *ith_n = ith - t0;
    *nth_n = t1 - t0;
    return true;
}

// MoE experts: every expert's rows are split between the nodes (ggml_numa_owner_rows; per half for merged
// gate/up: the caller passes the half's row count). Each node's threads take chunks of their node's rows of the
// active experts from a per-node counter. Returns false when the split does not apply; else the thread's node,
// its index and the thread count in its node, and the thread count of each node.
bool ggml_numa_owner_experts(const struct ggml_tensor * w, int64_t rows, int ith, int nth,
                                    int * node, int * ith_n, int * nth_n, int nth_node[GGML_NUMA_MAX_NODES]) {
    const int n = ggml_numa_node_count();
    if (!ggml_numa_shard_active() || nth < n) return false;
    if (rows < 64 || rows % 32 != 0 || !ggml_numa_has_owners(w)) return false;
    for (int k = 0; k < n; ++k) nth_node[k] = 0;
    int t0 = -1;
    const int my = ggml_numa_node_for_thread(ith, nth);
    for (int t = 0; t < nth; ++t) {
        const int k = ggml_numa_node_for_thread(t, nth);
        if (k < 0 || k >= n) return false;
        nth_node[k]++;
        if (k == my && t0 < 0) t0 = t;
    }
    for (int k = 0; k < n; ++k) {
        if (!nth_node[k]) return false;
    }
    *node = my; *ith_n = ith - t0; *nth_n = nth_node[my];
    return true;
}

// The kernel and the loader must agree on the ownership unit, including through views.
void ggml_numa_shard_require(const struct ggml_tensor * w, int64_t rows, bool owned, const char * op) {
    if (!w) return;
    const int64_t unit = ggml_numa_tensor_shard_unit(w);
    if (unit == 0 || (owned && rows == unit)) return;
    GGML_ABORT("NUMA shard: %s cannot read sharded weight %s through its owned rows "
               "(rule rows %lld, ownership unit %lld, owned path %d)",
               op, w->name, (long long) rows, (long long) unit, (int) owned);
}

// Workers may have already returned from an owned path and cannot join a team-wide fallback.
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
    const int id = ggml_numa_node_id(node);
    if (id >= 0 && id < (int) ggml_numa_detected_node_count()) {
        const size_t bits = 8 * sizeof(unsigned long);
        unsigned long nodemask[(GGML_NUMA_MAX_NODES + 8 * sizeof(unsigned long) - 1) / (8 * sizeof(unsigned long))];
        memset(nodemask, 0, sizeof(nodemask));
        nodemask[id / bits] |= 1UL << (id % bits);
        if (ggml_sys_mbind(p, aligned, MPOL_BIND, nodemask, GGML_NUMA_MAX_NODES + 1, 0) != 0) {
            const int err = errno;
            fprintf(stderr, "%s: binding %zu bytes to NUMA node %d failed: %s\n", __func__, aligned, id, strerror(err));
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
    const int id = ggml_numa_node_id(node);
    if (!ptr || id < 0 || id >= (int) ggml_numa_detected_node_count()) {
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
    nodemask[id / bits] |= 1UL << (id % bits);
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
    const int id = ggml_numa_node_id(node);
    if (!ptr || !size || (uintptr_t) ptr % pg || size % pg ||
        id < 0 || id >= GGML_NUMA_MAX_NODES || id >= (int) ggml_numa_detected_node_count()) {
        errno = EINVAL;
        return false;
    }
    const size_t bits = 8 * sizeof(unsigned long);
    unsigned long nodemask[(GGML_NUMA_MAX_NODES + 8 * sizeof(unsigned long) - 1) / (8 * sizeof(unsigned long))];
    memset(nodemask, 0, sizeof(nodemask));
    nodemask[id / bits] |= 1UL << (id % bits);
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

void ggml_numa_tensor_set_shard_unit(struct ggml_tensor * tensor, int64_t unit) {
    GGML_ASSERT(tensor && !tensor->view_src && tensor->data_numa && unit >= 0);
    ((struct ggml_numa_copies *) tensor->data_numa)->shard_unit = unit;
}

bool ggml_numa_any_sharded(struct ggml_tensor * const * tensors, int n) {
    for (int i = 0; i < n; ++i) {
        if (ggml_numa_tensor_shard_unit(tensors[i])) {
            return true;
        }
    }
    return false;
}

// The expert kernels copy a full nb[2] per expert, including the last one.
// Strided gate/up views and separate node copies need the clipped upload below.
bool ggml_numa_can_copy_experts(const struct ggml_tensor * node, struct ggml_tensor * const * inputs,
        struct ggml_tensor * const * copies, int n, ggml_backend_buffer_type_t host_type) {
    if (!node || (node->op != GGML_OP_MUL_MAT_ID && node->op != GGML_OP_MOE_FUSED_UP_GATE)) return false;
    const struct ggml_tensor * up = node->src[0];
    const struct ggml_tensor * gate = node->op == GGML_OP_MOE_FUSED_UP_GATE ? node->src[1] : NULL;
    if (!up || up == gate || (gate && gate->ne[2] != up->ne[2])) return false;

    // CUDA decode clears 512 bytes after a selected expert, even the last one.
    const size_t padding = node->ne[2] == 1 ? 512 : 0;
    const int nodes = MAX(2, ggml_numa_node_count());
    bool have_up = false, have_gate = !gate;
    for (int j = 0; j < n; ++j) {
        const struct ggml_tensor * src = inputs[j], * dst = copies[j];
        if (!src || !dst) return false;
        if (dst != up && dst != gate) {
            if (ggml_numa_tensor_shard_unit(src)) return false;
            continue;
        }
        if ((dst == up && have_up) || (dst == gate && have_gate)) return false;
        if (!src->buffer || !dst->buffer || ggml_backend_buffer_get_type(src->buffer) != host_type ||
                ggml_backend_buffer_get_usage(src->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) return false;
        const struct ggml_numa_copies * owners = (const struct ggml_numa_copies *) src->data_numa;
        if (!owners || !owners->shard_unit || !src->data || !dst->data || src->view_src || dst->view_src ||
                src->view_offs || dst->view_offs || src->ne[2] <= 1 || src->ne[3] != 1 || !ggml_is_contiguous(src) ||
                src->type != dst->type || !ggml_are_same_shape(src, dst) || !ggml_are_same_stride(src, dst)) return false;

        const size_t bytes = ggml_nbytes(src);
        if (!src->nb[2] || src->nb[2] > bytes/(size_t) src->ne[2] || bytes > SIZE_MAX - padding) return false;
        if (padding && (dst->nb[2] < padding ||
                ggml_backend_buffer_get_alloc_size(dst->buffer, dst) < bytes + padding)) return false;
        const struct ggml_tensor * pair[] = { src, dst };
        for (int i = 0; i < 2; ++i) {
            const struct ggml_tensor * t = pair[i];
            if (ggml_backend_buffer_is_multi_buffer(t->buffer)) return false;
            const size_t offset = (uintptr_t) t->data - (uintptr_t) ggml_backend_buffer_get_base(t->buffer);
            const size_t size = ggml_backend_buffer_get_size(t->buffer);
            if (offset > size || bytes + (t == dst ? padding : 0) > size - offset) return false;
        }
        for (int k = 0; k < GGML_NUMA_MAX_NODES; ++k) {
            if ((k < nodes || owners->data[k]) && owners->data[k] != src->data) return false;
        }
        have_up |= dst == up;
        have_gate |= dst == gate;
    }
    return have_up && have_gate;
}

// Upload by owner, using the parent's ownership units even for strided gate/up views.
bool ggml_numa_upload_sharded(struct ggml_backend * backend, struct ggml_tensor * dst,
        const struct ggml_tensor * src, size_t offset, size_t size) {
    const struct ggml_tensor * base = src;
    size_t view = 0;
    while (!base->data_numa && base->view_src) {
        view += base->view_offs;
        base = base->view_src;
    }
    const struct ggml_numa_copies * copies = (const struct ggml_numa_copies *) base->data_numa;
    if (!copies || !copies->shard_unit) {
        return false;
    }
    // the node copies are the leading non-null entries
    int n = 0;
    while (n < GGML_NUMA_MAX_NODES && copies->data[n]) ++n;
    GGML_ASSERT(n >= 2);
    const size_t unit = (size_t) copies->shard_unit * base->nb[1];
    // The final expert stride can extend beyond the end of a gate/up view.
    const size_t bytes = ggml_nbytes(src);
    GGML_ASSERT(offset <= bytes);
    size = MIN(size, bytes - offset);
    while (size) {
        const size_t pos = (view + offset) % unit;
        // the owner of the row at pos, and the end of its rows
        int node = 0;
        int64_t r0 = 0, r1 = 0;
        for (; node < n; ++node) {
            ggml_numa_owner_rows(copies->shard_unit, node, n, &r0, &r1);
            if (pos < (size_t) r1 * base->nb[1]) break;
        }
        const size_t chunk = MIN(size, (size_t) r1 * base->nb[1] - pos);
        const char * data = (const char *) copies->data[node] + view + offset;
        ggml_backend_tensor_set_async(backend, dst, data, offset, chunk);
        offset += chunk;
        size -= chunk;
    }
    return true;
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
    if (!tensor) {
        return;
    }
    ggml_numa_tensor_resync_range(tensor, 0, ggml_nbytes(tensor));
}

void ggml_numa_tensor_resync_range(struct ggml_tensor * tensor, size_t offset, size_t size) {
    if (!tensor || !tensor->data_numa || size == 0) {
        return;
    }
    struct ggml_numa_copies * m = (struct ggml_numa_copies *) tensor->data_numa;
    if (m->shard_unit) GGML_ABORT("NUMA shard: resync of sharded weight %s", tensor->name);   // whole-tensor copy
    const size_t nbytes = ggml_nbytes(tensor);
    GGML_ASSERT(offset <= nbytes && size <= nbytes - offset);
    const int nodes = ggml_numa_node_count();
    for (int n = 1; n < nodes; ++n) { // node 0 aliases tensor->data
        if (m->data[n] && m->data[n] != tensor->data) {
            memcpy((char *) m->data[n] + offset, (const char *) tensor->data + offset, size);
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
    if (!ggml_numa_shard_active()) {
        return;
    }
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


#if GGML_USE_IQK_MULMAT

// -1 delegates to the ordinary IQK call; 0/1 is the node-local kernel's result.
int ggml_numa_mul_mat(struct ggml_tensor * dst, enum ggml_type input_type, const void * input,
        size_t input_nb1, size_t input_nb2, size_t input_nb3, int ith, int nth,
        const struct iqk_exact_cols * exact_cols) {
    if (!ggml_numa_shard_active()) {
        return -1;
    }
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    GGML_TENSOR_BINARY_OP_LOCALS
    int64_t row0 = 0, row1 = ne01;
    int local_ith = ith, local_nth = nth;
    const bool owned = ggml_numa_owner_range(src0, ith, nth, &row0, &row1, &local_ith, &local_nth);
    ggml_numa_shard_require(src0, ne01, owned, "mul_mat");
    const char * data = ggml_numa_tensor_data(src0, ggml_numa_node_for_thread(ith, nth));
    struct iqk_exact_cols local_cols;
    if (exact_cols) {
        local_cols = *exact_cols;
        local_cols.vals = (const char *) local_cols.vals + row0*(local_cols.bf16 ? sizeof(ggml_bf16_t) : sizeof(float));
        exact_cols = &local_cols;
    }
    return iqk_mul_mat_4d(row1 - row0, ne11, ne00,
            ne02, ne03, ne12, ne13, nb02, nb03, input_nb2, input_nb3,
            nb2/sizeof(float), nb3/sizeof(float), src0->type, data + row0*nb01, nb01,
            input_type, input, input_nb1, (float *) dst->data + row0,
            nb1/sizeof(float), local_ith, local_nth, exact_cols);
}

int ggml_numa_dense_up_gate(struct ggml_tensor * dst, enum ggml_type vec_dot_type,
        const void * wdata, int ith, int nth) {
    if (!ggml_numa_shard_active()) {
        return -1;
    }
    const struct ggml_tensor * src0_1 = dst->src[0];
    const struct ggml_tensor * src0_2 = dst->src[1];
    const struct ggml_tensor * src0 = src0_1;
    const struct ggml_tensor * src1 = dst->src[2];
    GGML_TENSOR_BINARY_OP_LOCALS
    const int numa_node = ggml_numa_node_for_thread(ith, nth);
    const void * const src0_1_data = ggml_numa_tensor_data(src0_1, numa_node);
    const void * const src0_2_data = ggml_numa_tensor_data(src0_2, numa_node);
    // --numa shard: up and gate (same shape) are split at the same B; each node computes its rows with its own
    // threads and writes the matching output rows
    int64_t own_r0 = 0, own_r1 = ne01;
    int own_ith = ith, own_nth = nth;
    const bool own = ggml_numa_owner_range(src0_1, ith, nth, &own_r0, &own_r1, &own_ith, &own_nth) &&
                     ggml_numa_has_owners(src0_2);
    if (!own) { own_r0 = 0; own_r1 = ne01; own_ith = ith; own_nth = nth; }
    ggml_numa_shard_require(src0_1, ne01, own, "fused_up_gate");
    ggml_numa_shard_require(src0_2, ne01, own, "fused_up_gate");

    const enum ggml_type type = src0->type;
    const float limit = *(const float *)(dst->op_params + 1);
    const float situ_beta = *(const float *)(dst->op_params + 2);
    const float situ_beta_linear = *(const float *)(dst->op_params + 3);
    const size_t row_size = ggml_row_size(vec_dot_type, ne10);
    if (!iqk_moe_fused_up_gate(own_r1 - own_r0, ne11, ne00, ne11, dst->op_params[0],
                         type, (const char *) src0_1_data + own_r0*nb01, (const char *) src0_2_data + own_r0*nb01, nb01,
                         vec_dot_type, (const char *)wdata, row_size,
                         NULL, NULL,
                         (float *)dst->data + own_r0, nb1, nb2,
                         NULL, limit, situ_beta, situ_beta_linear, own_ith, own_nth, NULL, NULL)) {
        ggml_numa_no_fallback(dst, "IQK rejected a fused up/gate kernel");
        GGML_ABORT("fatal error");
    }
    return 1;
}

#else
int ggml_numa_mul_mat(struct ggml_tensor * dst, enum ggml_type type, const void * data,
        size_t nb1, size_t nb2, size_t nb3, int ith, int nth, const struct iqk_exact_cols * cols) {
    GGML_UNUSED(dst); GGML_UNUSED(type); GGML_UNUSED(data); GGML_UNUSED(nb1); GGML_UNUSED(nb2); GGML_UNUSED(nb3);
    GGML_UNUSED(ith); GGML_UNUSED(nth); GGML_UNUSED(cols); return -1;
}
int ggml_numa_dense_up_gate(struct ggml_tensor * dst, enum ggml_type type, const void * data, int ith, int nth) {
    GGML_UNUSED(dst); GGML_UNUSED(type); GGML_UNUSED(data); GGML_UNUSED(ith); GGML_UNUSED(nth); return -1;
}
#endif

//
// hierarchical barrier
//

#if defined(__gnu_linux__)

// ---------------------------------------------------------------------------
// NUMA-aware hierarchical barrier (--numa shard, small batches)
//
// Threads are pinned per node. Each node first syncs on a node-local cache line; the last thread to arrive
// on a node then syncs with the other nodes' last threads on a shared line and releases its node. This keeps
// the cross-socket traffic per barrier to one line touched by one thread per node.
// ---------------------------------------------------------------------------
#define GGML_NUMA_BARRIER_LINE 64
struct ggml_numa_barrier_node {
    atomic_int arrive;
    char pad0[GGML_NUMA_BARRIER_LINE - sizeof(atomic_int)];
    atomic_int release;
    char pad1[GGML_NUMA_BARRIER_LINE - sizeof(atomic_int)];
};

static struct {
    struct ggml_numa_barrier_node * node[GGML_NUMA_MAX_NODES]; // node[k] lives in node-k memory
    atomic_int global_arrive;
    char pad[GGML_NUMA_BARRIER_LINE];
    atomic_int global_release;
    int node_nth[GGML_NUMA_MAX_NODES];
    int n_leaders;
} g_numa_barrier;

static atomic_flag g_numa_barrier_in_use = ATOMIC_FLAG_INIT;
static __thread int tl_numa_node = 0; // this thread's NUMA node (ggml_numa_set_thread_node)

static inline void ggml_numa_spin_pause(void) {
#if defined(__SSE3__)
    _mm_pause();
#elif defined __ARM_NEON
    __asm__ __volatile__("isb\n");
#endif
}

void ggml_numa_barrier_wait(void) {
    const int node     = tl_numa_node;
    const int node_nth = g_numa_barrier.node_nth[node];

    // node level: the last thread to arrive on this node continues as the node's leader
    if (node_nth > 1) {
        struct ggml_numa_barrier_node * nb = g_numa_barrier.node[node];
        const int rel_old = atomic_load(&nb->release);
        if (atomic_fetch_add(&nb->arrive, 1) != node_nth - 1) {
            while (atomic_load(&nb->release) == rel_old) {
                ggml_numa_spin_pause();
            }
            return;
        }
        atomic_store(&nb->arrive, 0);
    }

    // cross-node level: one leader per node
    const int n_leaders = g_numa_barrier.n_leaders;
    if (n_leaders > 1) {
        const int g_old = atomic_load(&g_numa_barrier.global_release);
        if (atomic_fetch_add(&g_numa_barrier.global_arrive, 1) == n_leaders - 1) {
            atomic_store(&g_numa_barrier.global_arrive, 0);
            atomic_fetch_add(&g_numa_barrier.global_release, 1);
        } else {
            while (atomic_load(&g_numa_barrier.global_release) == g_old) {
                ggml_numa_spin_pause();
            }
        }
    }

    if (node_nth > 1) {
        atomic_fetch_add(&g_numa_barrier.node[node]->release, 1);
    }
}

void ggml_numa_set_thread_node(int node) {
    tl_numa_node = node;
}

void ggml_numa_barrier_release(void) {
    atomic_flag_clear_explicit(&g_numa_barrier_in_use, memory_order_release);
}

bool ggml_numa_barrier_try_acquire(int n_threads, int n_batch) {
    if (n_threads <= 1 || n_batch > 32 || !ggml_numa_shard_active()) {
        return false;
    }
    // Reuse the node-local allocations exclusively. Overlapping graphs use their own flat barrier.
    if (atomic_flag_test_and_set_explicit(&g_numa_barrier_in_use, memory_order_acquire)) {
        return false;
    }
    const int n = ggml_numa_node_count();
    if (g_numa_barrier.node[0] == NULL) {
        for (int k = 0; k < n; ++k) {
            g_numa_barrier.node[k] = (struct ggml_numa_barrier_node *)
                ggml_numa_alloc(sizeof(struct ggml_numa_barrier_node), k);
            if (g_numa_barrier.node[k] == NULL) {
                // fall back to the flat barrier
                for (int j = 0; j < k; ++j) {
                    ggml_numa_free(g_numa_barrier.node[j], sizeof(struct ggml_numa_barrier_node));
                    g_numa_barrier.node[j] = NULL;
                }
                ggml_numa_barrier_release();
                return false;
            }
        }
        atomic_store(&g_numa_barrier.global_arrive, 0);
        atomic_store(&g_numa_barrier.global_release, 0);
    }
    int leaders = 0;
    for (int k = 0; k < n; ++k) {
        // contiguous block split, identical to ggml_numa_node_for_thread(ith,nth) = (ith*n)/nth
        const int first_k  = ggml_numa_first_thread(k,     n_threads, n);
        const int first_k1 = ggml_numa_first_thread(k + 1, n_threads, n);
        g_numa_barrier.node_nth[k] = first_k1 - first_k;
        if (g_numa_barrier.node_nth[k] > 0) {
            ++leaders;
        }
    }
    g_numa_barrier.n_leaders = leaders;
    return true;
}

#else

bool ggml_numa_barrier_try_acquire(int n_threads, int n_batch) { UNUSED(n_threads); UNUSED(n_batch); return false; }
void ggml_numa_barrier_wait(void) {}
void ggml_numa_barrier_release(void) {}
void ggml_numa_set_thread_node(int node) { UNUSED(node); }

#endif // __gnu_linux__

#endif // GGML_NUMA_SHARD
