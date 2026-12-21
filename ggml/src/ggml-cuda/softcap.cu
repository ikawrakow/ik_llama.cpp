//
// Copyright (C) 2024 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//

#include "softcap.cuh"

static __global__ void softcap_f32(const float * x, float * dst, float s_before, float s_after, const int k) {
    const int i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    float xi = s_before*x[i];
    dst[i] = s_after * tanh(xi);
}

static __global__ void softcap_relu_sqr_f32(const float * x, float * dst, float s_before, float s_after, const int k) {
    const int i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    float xi = s_before*x[i];
    float yi = s_after * tanh(xi);
    dst[i] = yi > 0 ? yi*yi : 0.0f;
}

static void softcap_f32_cuda(const float * x, float * dst, float s_before, float s_after, const int k, cudaStream_t stream) {
    const int num_blocks = (k + CUDA_SOFTCAP_BLOCK_SIZE - 1) / CUDA_SOFTCAP_BLOCK_SIZE;
    softcap_f32<<<num_blocks, CUDA_SOFTCAP_BLOCK_SIZE, 0, stream>>>(x, dst, s_before, s_after, k);
}

void ggml_cuda_op_softcap(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    float scales[2];
    memcpy(scales, dst->op_params, sizeof(scales));

    softcap_f32_cuda(src0_d, dst_d, scales[0], scales[1], ggml_nelements(src0), stream);
}

void ggml_cuda_op_softcap_relu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(dst->op == GGML_OP_FUSED_MUL_UNARY);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    auto unary_op = ggml_unary_op(dst->op_params[0]);
    GGML_ASSERT(unary_op == GGML_UNARY_OP_RELU);
    auto src0 = dst->src[0];
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->src[1] == src0);
    GGML_ASSERT(src0->op == GGML_OP_SOFTCAP);
    auto src = src0->src[0];
    GGML_ASSERT(src->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(src));
    GGML_ASSERT(ggml_is_contiguous(dst));
    auto nelem = ggml_nelements(dst);
    GGML_ASSERT(ggml_nelements(src) == nelem);

    float scales[2];
    memcpy(scales, src0->op_params, sizeof(scales));

    int num_blocks = (nelem + CUDA_SOFTCAP_BLOCK_SIZE - 1) / CUDA_SOFTCAP_BLOCK_SIZE;
    softcap_relu_sqr_f32<<<num_blocks, CUDA_SOFTCAP_BLOCK_SIZE, 0, ctx.stream()>>>((const float *)src->data, (float *)dst->data, scales[0], scales[1], nelem);
}
