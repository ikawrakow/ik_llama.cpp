//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//

#pragma once

#ifdef GGML_NUMA_SHARD

#include "ggml.h"

// NUMA shard extension API. Include this header directly where needed.
#define GGML_NUMA_MAX_NODES 8

#ifdef __cplusplus
extern "C" {
#endif

// NUMA shard (GGML_NUMA_STRATEGY_SHARD, Linux, two or more nodes): large weights are split by rows between the nodes.
// Shard nodes are the nodes this process may both run on (CPU affinity; under OpenMP binding, the CPUs of all
// OpenMP places) and allocate from (cpuset memory nodes). Each worker runs on the node whose rows it computes.
// Node arguments and per-node arrays use shard node indices; ggml_numa_node_id() maps one to its system node id.
GGML_API int      ggml_numa_node_count(void);                  // SHARD: shard nodes; other strategies: nodes detected (>= 1)
GGML_API bool     ggml_numa_shard_active(void);                // strategy SHARD on two or more shard nodes
GGML_API int      ggml_numa_node_id(int node);                 // system node id of a shard node (identity outside SHARD)
GGML_API int      ggml_numa_node_for_thread(int ith, int nth); // block split of threads across nodes

// memory bound to a NUMA node (mmap + mbind)
GGML_API void *   ggml_numa_alloc(size_t size, int node);
// address space only: the whole range is PROT_NONE (no commit charge); the caller makes the parts it
// populates writable with mprotect. Free with ggml_numa_free. Linux only (NULL elsewhere).
GGML_API void *   ggml_numa_reserve(size_t size, int node);
GGML_API void     ggml_numa_free(void * ptr, size_t size);
// best-effort migration of a populated range to a node (mbind + MPOL_MF_MOVE); false (errno set) on failure
GGML_API bool     ggml_numa_bind(void * ptr, size_t size, int node);
// Bind whole pages to one node before loading. Also migrate and verify pages already present;
// false (errno set) if the policy or migration cannot be established. Does not fault absent pages in.
GGML_API bool     ggml_numa_bind_load(void * ptr, size_t size, int node);
GGML_API size_t   ggml_numa_page_size(void);                   // base page size (4096 if unknown)
// node of each page: status[i] = system node id, or -errno (-ENOENT: not present, -EFAULT: not mapped or not accessible).
// Returns 0 when answered by move_pages, which never faults pages in. Where move_pages is refused (EPERM, e.g.
// Docker's default seccomp profile; ENOSYS), falls back to mincore and get_mempolicy for resident pages and
// returns 1 (best effort: a page reclaimed between the two calls is faulted back in). -1 (errno set) on failure.
GGML_API int      ggml_numa_query_pages(void * const * pages, size_t n, int * status);
// attach/detach per-node copies of a tensor's data; node_data has ggml_numa_node_count() entries
GGML_API void     ggml_numa_tensor_set_copies(struct ggml_tensor * tensor, void * const * node_data);
GGML_API void     ggml_numa_tensor_clear_copies(struct ggml_tensor * tensor);
// mark a weight with copies as sharded: unit = rows of one ownership unit (the tensor's rows, or one half of a
// merged gate/up expert tensor); its views inherit it. 0 = not sharded.
GGML_API void     ggml_numa_tensor_set_shard_unit(struct ggml_tensor * tensor, int64_t unit);
// rows [*r0, *r1) of a sharded weight that shard node `node` owns among n_nodes: boundary k is k*rows/n_nodes
// rounded down to a multiple of 16 (fits 4-, 8- and 16-row interleaved layouts); the last node owns the rest
GGML_API void     ggml_numa_owner_rows(int64_t rows, int node, int n_nodes, int64_t * r0, int64_t * r1);
// two nodes: node 0 owns rows [0, B) of a sharded weight, node 1 the rest: B = rows/2 rounded down to 16
GGML_API int64_t  ggml_numa_owner_boundary(int64_t rows);
// copy node 0's data to the other nodes' copies after a write outside the graph (state restore, K-shift, clear)
GGML_API void     ggml_numa_tensor_resync(struct ggml_tensor * tensor);
// the same for bytes [offset, offset + size) only (SWA compaction)
GGML_API void     ggml_numa_tensor_resync_range(struct ggml_tensor * tensor, size_t offset, size_t size);

#ifdef __cplusplus
}
#endif

#endif // GGML_NUMA_SHARD
