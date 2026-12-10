#pragma once
#include "common.cuh"
#include "unary.cuh"

void ggml_cuda_op_add_exact_cols(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

int ggml_cuda_aec_multi(ggml_backend_cuda_context & ctx, const ggml_tensor * const * aec, int n, const ggml_tensor * fold);

void ggml_cuda_moe_aec_act(ggml_backend_cuda_context & ctx, const ggml_tensor * node, const float * gate, const float * up,
        int64_t gu_nb1, int64_t gu_nb2);
