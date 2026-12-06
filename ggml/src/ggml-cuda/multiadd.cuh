//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//

#include "common.cuh"

#define CUDA_MULTI_ADD_BLOCK_SIZE 256

void ggml_cuda_op_multi_add(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_mul_multi_add(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_multi_add_unary(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// ADD -> MUL_MULTI_ADD [-> ADD] in one kernel (on by default, GGML_CUDA_FUSE_MOE_MERGE=0 disables).
// add2 may be nullptr. Returns false without launching anything if the pattern is not covered.
bool ggml_cuda_fuse_moe_merge_enabled();
bool ggml_cuda_op_sk_moe_merge(ggml_backend_cuda_context & ctx, ggml_tensor * add1, ggml_tensor * mmadd, ggml_tensor * add2);
