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

// NUMA shard (GGML_NUMA_STRATEGY_SHARD, Linux, two nodes): large weights are split by rows between the nodes
GGML_API int      ggml_numa_node_count(void);                  // number of NUMA nodes detected (>= 1)
GGML_API bool     ggml_numa_shard_active(void);                // strategy SHARD on two nodes
GGML_API int      ggml_numa_node_for_thread(int ith, int nth); // block split of threads across nodes

// --numa shard huge-page policy for CPU buffers: huge = true asks for huge pages on the whole 2 MiB blocks of
// [ptr, ptr + size) (MADV_HUGEPAGE), false refuses them on its whole pages (MADV_NOHUGEPAGE). Call before the
// range is populated. No-op without --numa shard or outside Linux.
GGML_API void     ggml_numa_advise_huge_pages(void * ptr, size_t size, bool huge);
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
// node of each page: status[i] = node, or -errno (-ENOENT: not present, -EFAULT: not mapped or not accessible).
// Returns 0 when answered by move_pages, which never faults pages in. Where move_pages is refused (EPERM, e.g.
// Docker's default seccomp profile; ENOSYS), falls back to mincore and get_mempolicy for resident pages and
// returns 1 (best effort: a page reclaimed between the two calls is faulted back in). -1 (errno set) on failure.
GGML_API int      ggml_numa_query_pages(void * const * pages, size_t n, int * status);
// heads whose state the fused delta-net op writes from threads [ith0, ith1) of nth (one sequence);
// false when that range does not start and end on head boundaries or the split is not known
GGML_API bool     ggml_delta_net_thread_heads(int head_dim, int n_heads, int ith0, int ith1, int nth, int * h0, int * h1);
// attach/detach per-node copies of a tensor's data; node_data has ggml_numa_node_count() entries
GGML_API void     ggml_numa_tensor_set_copies(struct ggml_tensor * tensor, void * const * node_data);
GGML_API void     ggml_numa_tensor_clear_copies(struct ggml_tensor * tensor);
// a node's copy of a (possibly view) tensor's data, or tensor->data when it has none
GGML_API void *   ggml_numa_tensor_node_data(const struct ggml_tensor * tensor, int node);
// mark a weight with copies as sharded: unit = rows of one ownership unit (the tensor's rows, or one half of a
// merged gate/up expert tensor); its views inherit it. 0 = not sharded.
GGML_API void     ggml_numa_tensor_set_shard_unit(struct ggml_tensor * tensor, int64_t unit);
GGML_API int64_t  ggml_numa_tensor_shard_unit(const struct ggml_tensor * tensor);
// node 0 owns rows [0, B) of a sharded weight, node 1 the rest: B = rows/2 rounded down to 16
GGML_API int64_t  ggml_numa_owner_boundary(int64_t rows);
// copy node 0's data to the other nodes' copies after a write outside the graph (state restore, K-shift, clear)
GGML_API void     ggml_numa_tensor_resync(struct ggml_tensor * tensor);

#ifdef __cplusplus
}
#endif

#endif // GGML_NUMA_SHARD
