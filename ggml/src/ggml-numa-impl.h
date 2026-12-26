//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//
#pragma once

#if defined(__gnu_linux__)
#include <sched.h>
#endif

#define GGML_NUMA_MAX_CPUS 512

#ifdef GGML_NUMA_SHARD

#include "ggml-numa.h"

// Internal NUMA implementation details. Not part of the installed API.
#ifdef __cplusplus
extern "C" {
#endif

// Order the allowed CPUs of one node, independently of the graph's team size.
struct ggml_numa_cpu {
    int id, core, l3;
    int sibling, rank;
};
void ggml_numa_order_cpus(struct ggml_numa_cpu * cpus, int count);
#if defined(__gnu_linux__)
// The CPUs of every OpenMP place replace *cpuset; no change when the places hold no CPU.
void ggml_numa_shard_omp_cpuset(cpu_set_t * cpuset);
// allowed[] is indexed by system node id. Selects the shard nodes, the nodes with allowed CPUs and memory
// in the cpuset, and orders each shard node's CPUs.
void ggml_numa_shard_init_placement(const cpu_set_t * allowed, uint32_t n_nodes, int * shard_nodes, uint32_t * n_shard_nodes);
// Logical CPU for this worker, or -1 to use its node's allowed mask.
int ggml_numa_shard_cpu(int node, int ith, int nth);
#endif

// Directly placed weights share the original storage across nodes.
struct ggml_numa_copies {
    void *  data[GGML_NUMA_MAX_NODES];
    int64_t shard_unit; // rows of one ownership unit of a sharded weight; 0 = full copy on every node
};

// Both nodes use the same view offset. Compare the effective bases before adding it.
static inline bool ggml_numa_has_owners(const struct ggml_tensor * w) {
    for (const struct ggml_tensor * a = w; a; a = a->view_src) {
        const struct ggml_numa_copies * copies = (const struct ggml_numa_copies *) a->data_numa;
        if (copies) {
            return copies->shard_unit > 0 ||
                   (copies->data[0] ? copies->data[0] : a->data) !=
                   (copies->data[1] ? copies->data[1] : a->data);
        }
    }
    return false;
}

// Resolve node-local data through views, falling back to the original tensor data.
static inline void * ggml_numa_tensor_data(const struct ggml_tensor * t, int node) {
    for (const struct ggml_tensor * a = t; a; a = a->view_src) {
        if (a->data_numa) {
            void * base = ((const struct ggml_numa_copies *) a->data_numa)->data[node];
            return base ? (char *) base + ((const char *) t->data - (const char *) a->data) : t->data;
        }
    }
    return t->data;
}

// --numa shard huge-page policy for CPU buffers: huge = true asks for huge pages on the whole 2 MiB blocks of
// [ptr, ptr + size) (MADV_HUGEPAGE), false refuses them on its whole pages (MADV_NOHUGEPAGE). Call before the
// range is populated. No-op without --numa shard or outside Linux.
void ggml_numa_advise_huge_pages(void * ptr, size_t size, bool huge);
// Rows per ownership unit, inherited through views. Zero for unsharded tensors.
int64_t ggml_numa_tensor_shard_unit(const struct ggml_tensor * tensor);

// Raw topology count (zero before initialization); unlike the extension API count, no fallback to one.
int ggml_numa_detected_node_count(void);
bool ggml_numa_owner_range(const struct ggml_tensor * w, int ith, int nth, int64_t * row0, int64_t * row1, int * ith_n, int * nth_n);
bool ggml_numa_owner_experts(const struct ggml_tensor * w, int64_t rows, int ith, int nth, int * node, int * ith_n, int * nth_n, int nth_node[GGML_NUMA_MAX_NODES]);
void ggml_numa_shard_require(const struct ggml_tensor * w, int64_t rows, bool owned, const char * op);
void ggml_numa_shard_check_graph(const struct ggml_cgraph * cgraph);
// Reject an unavailable IQK path only when a weight operand is sharded (including views).
// No-op for complete originals and for other NUMA strategies.
void ggml_numa_no_fallback(const struct ggml_tensor * dst, const char * reason);

// Includes copies inherited through views; all workers must use the same decision before synchronizing.
bool ggml_numa_needs_kv_replication(const struct ggml_tensor * dst);
// Workers must synchronize after writing node 0's copy and before calling this function.
void ggml_numa_replicate_kv_write(struct ggml_tensor * dst, int ith, int nth);

struct iqk_exact_cols;
// Node-local versions of IQK calls. Return -1 when --numa shard is not active (the caller makes its ordinary
// IQK call), otherwise the result of the node-local call: 1 done, 0 IQK rejected the input.
int ggml_numa_mul_mat(struct ggml_tensor * dst, enum ggml_type type, const void * data,
        size_t nb1, size_t nb2, size_t nb3, int ith, int nth, const struct iqk_exact_cols * cols);
int ggml_numa_dense_up_gate(struct ggml_tensor * dst, enum ggml_type type, const void * data, int ith, int nth);
// Rows [*row0, *row0 + *nrows) of each expert that this thread's node computes for MUL_MAT_ID /
// MOE_FUSED_UP_GATE: the node's rows (ggml_numa_owner_rows); all rows when not owned.
static inline void ggml_numa_expert_rows(bool owned, int node, int64_t rows, int64_t * row0, int64_t * nrows) {
    if (!owned) { *row0 = 0; *nrows = rows; return; }
    int64_t r1;
    ggml_numa_owner_rows(rows, node, ggml_numa_node_count(), row0, &r1);
    *nrows = r1 - *row0;
}

// Acquire once for the actual graph team. Only the owner may wait or release,
// and release must follow the last worker's exit.
bool ggml_numa_barrier_try_acquire(int n_threads, int n_batch);
void ggml_numa_barrier_wait(void);
void ggml_numa_barrier_release(void);
void ggml_numa_set_thread_node(int node);

struct ggml_backend;
// True when any tensor (or the parent of a view) is a sharded weight.
bool ggml_numa_any_sharded(struct ggml_tensor * const * tensors, int n);
struct ggml_backend_buffer_type;
// Check the whole split before a backend reads expert weights directly.
bool ggml_numa_can_copy_experts(const struct ggml_tensor * node, struct ggml_tensor * const * inputs,
        struct ggml_tensor * const * copies, int n, struct ggml_backend_buffer_type * host_type);
// Upload a weight range from its owners. Return false for ordinary sources.
bool ggml_numa_upload_sharded(struct ggml_backend * backend, struct ggml_tensor * dst,
        const struct ggml_tensor * src, size_t offset, size_t size);

#ifdef __cplusplus
}
#endif

#else // !GGML_NUMA_SHARD

// Built without shard support: each helper gives the plain single-copy answer, so the callers in ggml.c
// need no conditional compilation and retain the ordinary single-copy paths.
#include "ggml.h"
#include <stdbool.h>
#include <stdint.h>

#define GGML_NUMA_MAX_NODES 8

#if defined(__gnu_linux__)
static inline void ggml_numa_shard_omp_cpuset(cpu_set_t * cpuset) {
    (void) cpuset;
}
static inline void ggml_numa_shard_init_placement(const cpu_set_t * allowed, uint32_t n_nodes, int * shard_nodes,
        uint32_t * n_shard_nodes) {
    (void) allowed; (void) n_nodes; (void) shard_nodes; (void) n_shard_nodes;
}
static inline int ggml_numa_shard_cpu(int node, int ith, int nth) {
    (void) node; (void) ith; (void) nth; return -1;
}
#endif

struct iqk_exact_cols;
static inline int ggml_numa_mul_mat(struct ggml_tensor * dst, enum ggml_type type, const void * data,
        size_t nb1, size_t nb2, size_t nb3, int ith, int nth, const struct iqk_exact_cols * cols) {
    GGML_UNUSED(dst); GGML_UNUSED(type); GGML_UNUSED(data); GGML_UNUSED(nb1); GGML_UNUSED(nb2); GGML_UNUSED(nb3);
    GGML_UNUSED(ith); GGML_UNUSED(nth); GGML_UNUSED(cols); return -1;
}
static inline int ggml_numa_dense_up_gate(struct ggml_tensor * dst, enum ggml_type type, const void * data, int ith, int nth) {
    GGML_UNUSED(dst); GGML_UNUSED(type); GGML_UNUSED(data); GGML_UNUSED(ith); GGML_UNUSED(nth); return -1;
}

static inline void ggml_numa_expert_rows(bool owned, int node, int64_t rows, int64_t * row0, int64_t * nrows) {
    (void) owned; (void) node; *row0 = 0; *nrows = rows;
}

static inline void * ggml_numa_tensor_data(const struct ggml_tensor * t, int node) { (void) node; return t->data; }
static inline int  ggml_numa_node_for_thread(int ith, int nth) { (void) ith; (void) nth; return 0; }
static inline int64_t ggml_numa_owner_boundary(int64_t rows) { return rows; }
static inline bool ggml_numa_owner_range(const struct ggml_tensor * w, int ith, int nth, int64_t * row0, int64_t * row1, int * ith_n, int * nth_n) {
    (void) w; (void) ith; (void) nth; (void) row0; (void) row1; (void) ith_n; (void) nth_n; return false;
}
static inline bool ggml_numa_owner_experts(const struct ggml_tensor * w, int64_t rows, int ith, int nth, int * node, int * ith_n, int * nth_n, int nth_node[GGML_NUMA_MAX_NODES]) {
    (void) w; (void) rows; (void) ith; (void) nth; (void) node; (void) ith_n; (void) nth_n; (void) nth_node; return false;
}
static inline void ggml_numa_shard_require(const struct ggml_tensor * w, int64_t rows, bool owned, const char * op) { (void) w; (void) rows; (void) owned; (void) op; }
static inline void ggml_numa_shard_check_graph(const struct ggml_cgraph * cgraph) { (void) cgraph; }
static inline void ggml_numa_no_fallback(const struct ggml_tensor * dst, const char * reason) { (void) dst; (void) reason; }
static inline bool ggml_numa_needs_kv_replication(const struct ggml_tensor * dst) { (void) dst; return false; }
static inline void ggml_numa_replicate_kv_write(struct ggml_tensor * dst, int ith, int nth) { (void) dst; (void) ith; (void) nth; }
static inline bool ggml_numa_barrier_try_acquire(int n_threads, int n_batch) { (void) n_threads; (void) n_batch; return false; }
static inline void ggml_numa_barrier_release(void) {}
static inline void ggml_numa_set_thread_node(int node) { (void) node; }
static inline bool ggml_numa_shard_active(void) { return false; }
static inline int  ggml_numa_node_count(void) { return 1; }
static inline int  ggml_numa_node_id(int node) { return node; }

#endif // GGML_NUMA_SHARD
