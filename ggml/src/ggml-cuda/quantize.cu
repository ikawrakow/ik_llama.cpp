//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//

#include "quantize.cuh"
#include "mmq.cuh"
#include "norm.cuh"

#include <cstdint>

static __global__ void quantize_q8_1(const float * __restrict__ x, void * __restrict__ vy, const int64_t kx, const int64_t kx0_padded) {
    const int64_t ix0 = (int64_t)blockDim.x*blockIdx.x + threadIdx.x;

    if (ix0 >= kx0_padded) {
        return;
    }

    const int64_t ix1 = blockIdx.y;

    const int64_t i_padded = ix1*kx0_padded + ix0;

    block_q8_1 * y = (block_q8_1 *) vy;

    const int64_t ib = i_padded / QK8_1; // block index
    const int64_t iqs = i_padded % QK8_1; // quant index

    const float xi = ix0 < kx ? x[ix1*kx + ix0] : 0.0f;
    float amax = fabsf(xi);

    amax = warp_reduce_max(amax);

    const float d = amax / 127;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
    const float sum = d*warp_reduce_sum(float(q));

    y[ib].qs[iqs] = q;

    if (iqs > 0) {
        return;
    }

    reinterpret_cast<half&>(y[ib].ds.x) = d;
    reinterpret_cast<half&>(y[ib].ds.y) = sum;
}

static __global__ void quantize_q8_1_relu_softcap(const float * __restrict__ x, void * __restrict__ vy, const int64_t kx, const int64_t kx0_padded, float s_before, float s_after) {
    const int64_t ix0 = (int64_t)blockDim.x*blockIdx.x + threadIdx.x;

    if (ix0 >= kx0_padded) {
        return;
    }

    const int64_t ix1 = blockIdx.y;

    const int64_t i_padded = ix1*kx0_padded + ix0;

    block_q8_1 * y = (block_q8_1 *) vy;

    const int64_t ib = i_padded / QK8_1; // block index
    const int64_t iqs = i_padded % QK8_1; // quant index

    float xi = ix0 < kx ? x[ix1*kx + ix0] : 0.0f;
    xi = s_before*xi;
    xi = s_after * tanh(xi);
    xi = xi > 0.0f ? xi*xi : 0.0f;

    float amax = warp_reduce_max(xi);

    const float d = amax / 127;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
    const float sum = d*warp_reduce_sum(float(q));

    y[ib].qs[iqs] = q;

    if (iqs > 0) {
        return;
    }

    y[ib].ds = make_half2(d, sum);

    //reinterpret_cast<half&>(y[ib].ds.x) = d;
    //reinterpret_cast<half&>(y[ib].ds.y) = sum;
}

static __global__ void quantize_q8_1(const float * __restrict__ x, void * __restrict__ vy, const int64_t kx, const int64_t kx0_padded, const uint64_t stride) {
    const int64_t ix0 = (int64_t)blockDim.x*blockIdx.x + threadIdx.x;

    if (ix0 >= kx0_padded) {
        return;
    }

    const int64_t ix1 = blockIdx.y;

    const int64_t i_padded = ix1*kx0_padded + ix0;

    block_q8_1 * y = (block_q8_1 *) vy;

    const int64_t ib = i_padded / QK8_1; // block index
    const int64_t iqs = i_padded % QK8_1; // quant index

    const float xi = ix0 < kx ? x[ix1*stride + ix0] : 0.0f;
    float amax = fabsf(xi);

    amax = warp_reduce_max(amax);

    const float d = amax / 127;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
    const float sum = d*warp_reduce_sum(float(q));

    y[ib].qs[iqs] = q;

    if (iqs > 0) {
        return;
    }

    reinterpret_cast<half&>(y[ib].ds.x) = d;
    reinterpret_cast<half&>(y[ib].ds.y) = sum;
}

template <mmq_q8_1_ds_layout ds_layout>
static __device__ __forceinline__ void quantize_mmq_q8_1_store(
        float4 xi, block_q8_1_mmq * y, int64_t ix0, int64_t kx1, int64_t i1) {
    const int64_t ib  = (ix0 / (4*QK8_1))*kx1 + i1;                                 // block index in channel
    const int64_t iqs = ix0 % (4*QK8_1);                                            // quant index in block
    constexpr int vals_per_scale = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 64 : 32;
    constexpr int vals_per_sum   = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 16 : 32;

    float amax = fabsf(xi.x);
    amax = fmaxf(amax, fabsf(xi.y));
    amax = fmaxf(amax, fabsf(xi.z));
    amax = fmaxf(amax, fabsf(xi.w));

    // Exchange max. abs. value between vals_per_scale/4 threads.
#pragma unroll
    for (int mask = vals_per_scale/8; mask > 0; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, mask, WARP_SIZE));
    }

    float d = amax/127.f;
    const float d_inv = d > 0 ? 1/d : 0.f;
    char4 q;
    q.x = roundf(xi.x*d_inv);
    q.y = roundf(xi.y*d_inv);
    q.z = roundf(xi.z*d_inv);
    q.w = roundf(xi.w*d_inv);

    float sum = 0.0f;
    if (ds_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
        int sum_q = int(q.x) + int(q.y) + int(q.z) + int(q.w);

        // Calculate sum across vals_per_sum/4 threads.
#pragma unroll
        for (int mask = vals_per_sum/8; mask > 0; mask >>= 1) {
            sum_q += __shfl_xor_sync(0xFFFFFFFF, sum_q, mask, WARP_SIZE);
        }

        sum = d*sum_q;
    }

    // Write back 4 int8 values as a single 32 bit value for better memory bandwidth:
    char4 * yqs4 = (char4 *) y[ib].qs;
    yqs4[iqs/4] = q;

    if (ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6) {
        if (iqs % 16 != 0 || iqs >= 96) {
            return;
        }

        y[ib].d2s6[2 + iqs/16] = sum;

        if (iqs % 64 != 0) {
            return;
        }

        y[ib].d2s6[iqs/64] = d;

        return;
    }

    if (iqs % 32 != 0) {
        return;
    }

    if (ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4) {
        d = max(-65504.0f, min(65504.f, d));
        sum = max(-65504.0f, min(65504.f, sum));
        y[ib].ds4[iqs/32] = make_half2(d, sum);
    } else {
        y[ib].d4[iqs/32]  = d;
    }
}

template <mmq_q8_1_ds_layout ds_layout>
static __device__ __forceinline__ void quantize_mmq_q8_1_row(
    const float * __restrict__ x, void * __restrict__ vy, const int64_t kx0, const int64_t kx1, const int64_t kx0_padded, const int64_t i1) {

    const int64_t ix0 = ((int64_t)blockDim.x*blockIdx.x + threadIdx.x)*4;

    if (ix0 >= kx0_padded) {
        return;
    }

    const float4 * x4 = (const float4 *) x;

    const int64_t ix1 = kx1*blockIdx.z + i1;

    block_q8_1_mmq * y = (block_q8_1_mmq *) vy;

    const int64_t ib0 = blockIdx.z*(kx1*gridDim.x*blockDim.x/QK8_1);                // first block of channel
    // Load 4 floats per thread and calculate max. abs. value between them:
    const float4 xi = ix0 < kx0 ? x4[(ix1*kx0 + ix0)/4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    quantize_mmq_q8_1_store<ds_layout>(xi, y + ib0, ix0, kx1, i1);
}

template <mmq_q8_1_ds_layout ds_layout>
static __global__ void __launch_bounds__(1024) hc_fma_rms_q8_1(
        const float * residual, const float * update, const float * gate, float * dst,
        const float * weight, float * scales, block_q8_1_mmq * q, int ncols, int ngroups, int nt, float eps) {
    const int row = blockIdx.x;
    const int token = row / ngroups;
    const int group = row % ngroups;
    const int tid = threadIdx.x;
    const int offset = row*ncols;
    float x[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int col = tid + j*1024;
        x[j] = residual[offset + col] + update[token*ncols + col] * gate[row];
        dst[offset + col] = x[j];
    }
    // Match the grouped RMS loop: round the first square before accumulating the second.
    const float tmp = __fmul_rn(x[0], x[0]) + x[1]*x[1];
    const float scale = grouped_rms_scale<1024>(tmp, ncols, eps);
    if (tid == 0) scales[row] = scale;

    __shared__ float4 xn[2048/4];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int col = tid + j*1024;
        ((float *)xn)[col] = scale * weight[group*ncols + col] * x[j];
    }
    __syncthreads();
    if (tid < ncols/4) {
        const int ix0 = group*ncols + 4*tid;
        quantize_mmq_q8_1_store<ds_layout>(xn[tid], q, ix0, nt, token);
    }
}

void ggml_cuda_hc_fma_rms_q8_1(const ggml_tensor * norm, ggml_type type_x, float * scales, void * q, cudaStream_t stream) {
    const ggml_tensor * fma = norm->src[0]->src[0];
    float eps;
    memcpy(&eps, norm->op_params, sizeof(eps));
    auto launch = [&](auto kernel) {
        kernel<<<fma->ne[1]*fma->ne[2], 1024, 0, stream>>>(
                (const float *)fma->src[0]->data, (const float *)fma->src[1]->data, (const float *)fma->src[2]->data,
                (float *)fma->data, (const float *)norm->src[1]->data, scales, (block_q8_1_mmq *)q,
                fma->ne[0], fma->ne[1], fma->ne[2], eps);
    };
    switch (mmq_get_q8_1_ds_layout(type_x)) {
        case MMQ_Q8_1_DS_LAYOUT_D4:   launch(hc_fma_rms_q8_1<MMQ_Q8_1_DS_LAYOUT_D4>);   break;
        case MMQ_Q8_1_DS_LAYOUT_DS4:  launch(hc_fma_rms_q8_1<MMQ_Q8_1_DS_LAYOUT_DS4>);  break;
        case MMQ_Q8_1_DS_LAYOUT_D2S6: launch(hc_fma_rms_q8_1<MMQ_Q8_1_DS_LAYOUT_D2S6>); break;
        default: GGML_ABORT("fatal error");
    }
}

template <mmq_q8_1_ds_layout ds_layout>
static __global__ void quantize_mmq_q8_1(
    const float * __restrict__ x, void * __restrict__ vy, const int64_t kx0, const int64_t kx1, const int64_t kx0_padded) {
    for (int64_t i1 = blockIdx.y; i1 < kx1; i1 += gridDim.y) {
        quantize_mmq_q8_1_row<ds_layout>(x, vy, kx0, kx1, kx0_padded, i1);
    }
}

struct mmid_row_mapping {
    int32_t i1;
    int32_t i2;
};

template <mmq_q8_1_ds_layout ds_layout>
static __global__ void quantize_mmq_q8_1_id(
    const float * __restrict__ x, void * __restrict__ vy, const char * row_mapping, const int64_t kx0, const int64_t kx1, const int64_t kx0_padded) {

    constexpr int vals_per_scale = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 64 : 32;
    constexpr int vals_per_sum   = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 16 : 32;

    const int64_t ix0 = ((int64_t)blockDim.x*blockIdx.x + threadIdx.x)*4;

    if (ix0 >= kx0_padded) {
        return;
    }

    const float4 * x4 = (const float4 *) x;

    const mmid_row_mapping * mapping = (const mmid_row_mapping *)row_mapping;
    const int64_t ii = mapping[blockIdx.y].i2;

    block_q8_1_mmq * y = (block_q8_1_mmq *) vy;

    const int64_t ib0 = blockIdx.z*((int64_t)gridDim.y*gridDim.x*blockDim.x/QK8_1); // first block of channel
    const int64_t ib  = ib0 + (ix0 / (4*QK8_1))*kx1 + blockIdx.y;                   // block index in channel
    const int64_t iqs = ix0 % (4*QK8_1);                                            // quant index in block

    // Load 4 floats per thread and calculate max. abs. value between them:
    const float4 xi = ix0 < kx0 ? x4[(ii*kx0 + ix0)/4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float amax = fabsf(xi.x);
    amax = fmaxf(amax, fabsf(xi.y));
    amax = fmaxf(amax, fabsf(xi.z));
    amax = fmaxf(amax, fabsf(xi.w));

    // Exchange max. abs. value between vals_per_scale/4 threads.
#pragma unroll
    for (int mask = vals_per_scale/8; mask > 0; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, mask, WARP_SIZE));
    }

    const float d = amax/127.f;
    const float d_inv = d > 0 ? 1/d : 0.f;
    char4 q;
    q.x = roundf(xi.x*d_inv);
    q.y = roundf(xi.y*d_inv);
    q.z = roundf(xi.z*d_inv);
    q.w = roundf(xi.w*d_inv);

    float sum = 0.0f;
    if (ds_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
        int sum_q = int(q.x) + int(q.y) + int(q.z) + int(q.w);

        // Calculate sum across vals_per_sum/4 threads.
#pragma unroll
        for (int mask = vals_per_sum/8; mask > 0; mask >>= 1) {
            sum_q += __shfl_xor_sync(0xFFFFFFFF, sum_q, mask, WARP_SIZE);
        }

        sum = d*sum_q;
    }

    // Write back 4 int8 values as a single 32 bit value for better memory bandwidth:
    char4 * yqs4 = (char4 *) y[ib].qs;
    yqs4[iqs/4] = q;

    if (ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6) {
        if (iqs % 16 != 0 || iqs >= 96) {
            return;
        }

        y[ib].d2s6[2 + iqs/16] = sum;

        if (iqs % 64 != 0) {
            return;
        }

        y[ib].d2s6[iqs/64] = d;

        return;
    }

    if (iqs % 32 != 0) {
        return;
    }

    if (ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4) {
        y[ib].ds4[iqs/32] = make_half2(d, sum);
    } else {
        y[ib].d4[iqs/32]  = d;
    }
}

static __global__ void quantize_q8_1_nt(const float * __restrict__ x, void * __restrict__ vy, const int64_t kx, const int64_t kx0_padded) {
    const int64_t ix0 = (int64_t)blockDim.x*blockIdx.x + threadIdx.x;
    if (ix0 >= kx0_padded) {
        return;
    }
    const int64_t ix1 = blockIdx.y;
    char * col = (char *) vy + ix1*(kx0_padded/QK8_1)*sizeof(block_q8_1);
    const int64_t ib = ix0 / QK8_1, iqs = ix0 % QK8_1;

    const float xi = ix0 < kx ? x[ix1*kx + ix0] : 0.0f;
    float amax = fabsf(xi);
    amax = warp_reduce_max(amax);
    const float d = amax / 127;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);

    ((int8_t *) col)[ix0] = q;
    if (iqs > 0) {
        return;
    }
    ((half *) (col + kx0_padded))[ib] = d;
}

void quantize_row_q8_1_cuda(
    const float * x, void * vy, const int64_t kx0, const int64_t kx1, const int64_t channels,
    const int64_t kx0_padded, const ggml_type type_x, cudaStream_t stream) {

    GGML_ASSERT(kx0_padded % QK8_1 == 0);

    const int64_t block_num_x = (kx0_padded + CUDA_QUANTIZE_BLOCK_SIZE - 1) / CUDA_QUANTIZE_BLOCK_SIZE;
    const dim3 num_blocks(block_num_x, kx1*channels, 1);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE, 1, 1);
    if ((type_x == GGML_TYPE_IQ4_NT || type_x == GGML_TYPE_IQ3_NT) && kx1 > 1) {
        GGML_ASSERT(kx0_padded % 256 == 0);
        quantize_q8_1_nt<<<num_blocks, block_size, 0, stream>>>(x, vy, kx0, kx0_padded);
        return;
    }
    quantize_q8_1<<<num_blocks, block_size, 0, stream>>>(x, vy, kx0, kx0_padded);
}

void quantize_row_q8_1_relu_softcap_cuda(
    const float * x, void * vy, const int64_t kx0, const int64_t kx1, const int64_t channels,
    const int64_t kx0_padded, const ggml_type type_x, cudaStream_t stream, float s_before, float s_after) {

    GGML_ASSERT(kx0_padded % QK8_1 == 0);

    const int64_t block_num_x = (kx0_padded + CUDA_QUANTIZE_BLOCK_SIZE - 1) / CUDA_QUANTIZE_BLOCK_SIZE;
    const dim3 num_blocks(block_num_x, kx1*channels, 1);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE, 1, 1);
    if ((type_x == GGML_TYPE_IQ4_NT || type_x == GGML_TYPE_IQ3_NT) && kx1 > 1) {
        GGML_ASSERT(kx0_padded % 256 == 0);
        quantize_q8_1_nt<<<num_blocks, block_size, 0, stream>>>(x, vy, kx0, kx0_padded);
        return;
    }
    quantize_q8_1_relu_softcap<<<num_blocks, block_size, 0, stream>>>(x, vy, kx0, kx0_padded, s_before, s_after);
}

void quantize_mmq_q8_1_cuda(
    const float * x, void * vy, const int64_t kx0, const int64_t kx1, const int64_t channels,
    const int64_t kx0_padded, const ggml_type type_x, cudaStream_t stream) {

    GGML_ASSERT(kx0_padded % (4*QK8_1) == 0);

    const int64_t block_num_x = (kx0_padded + 4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ);
    const dim3 num_blocks(block_num_x, std::min<int64_t>(kx1, 65535), channels);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
    switch (mmq_get_q8_1_ds_layout(type_x)) {
        case MMQ_Q8_1_DS_LAYOUT_D4:
            quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_D4>
                <<<num_blocks, block_size, 0, stream>>>(x, vy, kx0, kx1, kx0_padded);
            break;
        case MMQ_Q8_1_DS_LAYOUT_DS4:
            quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_DS4>
                <<<num_blocks, block_size, 0, stream>>>(x, vy, kx0, kx1, kx0_padded);
            break;
        case MMQ_Q8_1_DS_LAYOUT_D2S6:
            quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_D2S6>
                <<<num_blocks, block_size, 0, stream>>>(x, vy, kx0, kx1, kx0_padded);
            break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
}

void quantize_mmq_q8_1_id_cuda(
    const float * x, void * vy, const char * row_mapping, const int64_t kx0, const int64_t kx1, const int64_t kx0_padded,
    const ggml_type type_x, cudaStream_t stream) {

    GGML_ASSERT(kx0_padded % (4*QK8_1) == 0);

    const int64_t block_num_x = (kx0_padded + 4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ);
    const dim3 num_blocks(block_num_x, kx1, 1);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
    switch (mmq_get_q8_1_ds_layout(type_x)) {
        case MMQ_Q8_1_DS_LAYOUT_D4:
            quantize_mmq_q8_1_id<MMQ_Q8_1_DS_LAYOUT_D4>
                <<<num_blocks, block_size, 0, stream>>>(x, vy, row_mapping, kx0, kx1, kx0_padded);
            break;
        case MMQ_Q8_1_DS_LAYOUT_DS4:
            quantize_mmq_q8_1_id<MMQ_Q8_1_DS_LAYOUT_DS4>
                <<<num_blocks, block_size, 0, stream>>>(x, vy, row_mapping, kx0, kx1, kx0_padded);
            break;
        case MMQ_Q8_1_DS_LAYOUT_D2S6:
            quantize_mmq_q8_1_id<MMQ_Q8_1_DS_LAYOUT_D2S6>
                <<<num_blocks, block_size, 0, stream>>>(x, vy, row_mapping, kx0, kx1, kx0_padded);
            break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
}


void quantize_tensor_q8_1_cuda(const struct ggml_tensor * src, void * vy, const enum ggml_type type, cudaStream_t stream) {
    GGML_ASSERT(src->ne[1] == 1 && src->ne[3] == 1);
    GGML_ASSERT(src->type == GGML_TYPE_F32);
    const int64_t src_padded_col_size = GGML_PAD(src->ne[0], MATRIX_ROW_PADDING);
    GGML_ASSERT(src_padded_col_size % QK8_1 == 0);
    if (src->ne[2] == 1 || ggml_is_contiguous(src)) {
        quantize_row_q8_1_cuda((const float *)src->data, vy, src->ne[0], 1, 1, src_padded_col_size, type, stream);
        return;
    }
    const int64_t block_num_x = (src_padded_col_size + CUDA_QUANTIZE_BLOCK_SIZE - 1) / CUDA_QUANTIZE_BLOCK_SIZE;
    const dim3 num_blocks(block_num_x, src->ne[2]*src->ne[3], 1);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE, 1, 1);
    const uint64_t stride = src->nb[2]/sizeof(float);
    quantize_q8_1<<<num_blocks, block_size, 0, stream>>>((const float *)src->data, vy, src->ne[0], src_padded_col_size, stride);
}
