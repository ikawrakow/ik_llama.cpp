//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//
#pragma once

#ifdef GGML_NUMA_SHARD

#include "ggml-numa.h"

// Implementation details shared by ggml.c and ggml-numa.c. Not part of the installed API.
#ifdef __cplusplus
extern "C" {
#endif

// Per-node tensor storage; sharded copies contain only the rows their node owns.
struct ggml_numa_copies {
    void *  data[GGML_NUMA_MAX_NODES];
    int64_t shard_unit; // rows of one ownership unit of a sharded weight; 0 = full copy on every node
};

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

// Raw topology count (zero before initialization); unlike the extension API count, no fallback to one.
int ggml_numa_detected_node_count(void);
bool ggml_numa_owner_range(const struct ggml_tensor * w, int ith, int nth, int64_t * row0, int64_t * row1, int * ith_n, int * nth_n);
bool ggml_numa_owner_experts(const struct ggml_tensor * w, int64_t rows, int ith, int nth, int * node, int * ith_n, int * nth_n, int nth_node[2]);
void ggml_numa_shard_require(const struct ggml_tensor * w, int64_t rows, bool owned, const char * op);
void ggml_numa_shard_check_graph(const struct ggml_cgraph * cgraph);
// Reject an unavailable IQK path only when a weight operand is sharded (including views).
// No-op for complete originals and for other NUMA strategies.
void ggml_numa_no_fallback(const struct ggml_tensor * dst, const char * reason);

// Includes copies inherited through views; all workers must use the same decision before synchronizing.
bool ggml_numa_needs_kv_replication(const struct ggml_tensor * dst);
// Workers must synchronize after writing node 0's copy and before calling this function.
void ggml_numa_replicate_kv_write(struct ggml_tensor * dst, int ith, int nth);

#ifdef __cplusplus
}
#endif

#endif // GGML_NUMA_SHARD
