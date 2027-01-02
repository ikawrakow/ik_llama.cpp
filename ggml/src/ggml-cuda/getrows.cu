//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//

#include "getrows.cuh"
#include "f8.cuh"
#include "dequantize.cuh"

template<int qk, int qr, dequantize_kernel_t dequantize_kernel, typename dst_t>
static __global__ void k_get_rows(
            const void * src0, const int32_t * src1, dst_t * dst,
            int64_t ne00, int64_t ne01, /*int64_t ne02, int64_t ne03,*/
            /*int64_t ne10, int64_t ne11,*/ int64_t ne12, /*int64_t ne13,*/
            /*size_t s0,*/ size_t s1, size_t s2, size_t s3,
            /*size_t nb00,*/ size_t nb01, size_t nb02, size_t nb03,
            size_t s10, size_t s11, size_t s12/*, size_t s13*/) {

    const int i00 = (blockIdx.y*blockDim.x + threadIdx.x)*2;
    const int i10 =  blockIdx.x*blockDim.y + threadIdx.y;
    const int i11 = (blockIdx.z*blockDim.z + threadIdx.z)/ne12;
    const int i12 = (blockIdx.z*blockDim.z + threadIdx.z)%ne12;

    if (i00 >= ne00) {
        return;
    }

    const int i01 = src1[i10*s10 + i11*s11 + i12*s12];

    dst_t * dst_row = dst + i10*s1 + i11*s2 + i12*s3;
    const void * src0_row = (const char *)src0 + i01*nb01 + i11*nb02 + i12*nb03;

    const int ib = i00/qk; // block index
    const int iqs = (i00%qk)/qr; // quant index
    const int iybs = i00 - i00%qk; // dst block start index
    const int y_offset = qr == 1 ? 1 : qk/2;

    // dequantize
    dfloat2 v;
    if (i01 >= 0 && i01 < ne01) {
        dequantize_kernel(src0_row, ib, iqs, v);
    } else {
        v.x = v.y = 0;
    }

    dst_row[iybs + iqs + 0]        = v.x;
    dst_row[iybs + iqs + y_offset] = v.y;
}

template<typename src0_t, typename dst_t>
static __global__ void k_get_rows_float(
            const src0_t * src0, const int32_t * src1, dst_t * dst,
            int64_t ne00, int64_t ne01, /*int64_t ne02, int64_t ne03,*/
            /*int64_t ne10, int64_t ne11,*/ int64_t ne12, /*int64_t ne13,*/
            /*size_t s0,*/ size_t s1, size_t s2, size_t s3,
            /*size_t nb00,*/ size_t nb01, size_t nb02, size_t nb03,
            size_t s10, size_t s11, size_t s12/*, size_t s13*/) {

    const int i00 =  blockIdx.y*blockDim.x + threadIdx.x;
    const int i10 =  blockIdx.x*blockDim.y + threadIdx.y;
    const int i11 = (blockIdx.z*blockDim.z + threadIdx.z)/ne12;
    const int i12 = (blockIdx.z*blockDim.z + threadIdx.z)%ne12;

    if (i00 >= ne00) {
        return;
    }

    const int i01 = src1[i10*s10 + i11*s11 + i12*s12];
    dst_t * dst_row = dst + i10*s1 + i11*s2 + i12*s3;
    const src0_t * src0_row = (const src0_t *)((const char *)src0 + i01*nb01 + i11*nb02 + i12*nb03);

    if constexpr (std::is_same_v<src0_t, ggml_fp8_e4m3_t>) {
        dst_row[i00] = i01 >= 0 && i01 < ne01 ? dst_t(ggml_cuda_f8_value<ggml_cuda_f8_row>(src0_row, i00)) : dst_t(0);
    } else if constexpr (std::is_same_v<src0_t, ggml_cuda_f8_block>) {
        dst_row[i00] = i01 >= 0 && i01 < ne01 ? dst_t(ggml_cuda_f8_value<ggml_cuda_f8_block>(src0_row, i00)) : dst_t(0);
    } else {
        dst_row[i00] = i01 >= 0 && i01 < ne01 ? dst_t(src0_row[i00]) : dst_t(0);
    }
}

template<int qk, int qr, dequantize_kernel_t dq>
static void get_rows_cuda(const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
                            const void * src0_dd, const int32_t * src1_dd, float * dst_dd, cudaStream_t stream) {

    GGML_TENSOR_BINARY_OP_LOCALS

    const dim3 block_dims(CUDA_GET_ROWS_BLOCK_SIZE, 1, 1);
    const int block_num_x = (ne00 + 2*CUDA_GET_ROWS_BLOCK_SIZE - 1) / (2*CUDA_GET_ROWS_BLOCK_SIZE);
    GGML_ASSERT(ne11*ne12 < 65536);
    const dim3 block_nums(ne10, block_num_x, ne11*ne12);

    // strides in elements
    //const size_t s0 = nb0 / ggml_element_size(dst);
    const size_t s1 = nb1 / ggml_element_size(dst);
    const size_t s2 = nb2 / ggml_element_size(dst);
    const size_t s3 = nb3 / ggml_element_size(dst);

    const size_t s10 = nb10 / ggml_element_size(src1);
    const size_t s11 = nb11 / ggml_element_size(src1);
    const size_t s12 = nb12 / ggml_element_size(src1);
    //const size_t s13 = nb13 / ggml_element_size(src1);

    GGML_ASSERT(ne00 % 2 == 0);

    k_get_rows<qk, qr, dq><<<block_nums, block_dims, 0, stream>>>(
            src0_dd, src1_dd, dst_dd,
            ne00, ne01, /*ne02, ne03,*/
            /*ne10, ne11,*/ ne12, /*ne13,*/
            /* s0,*/ s1, s2, s3,
            /* nb00,*/ nb01, nb02, nb03,
            s10, s11, s12/*, s13*/);

    GGML_UNUSED(dst);
}

template<typename src0_t>
static void get_rows_cuda_float(const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
                                const src0_t * src0_dd, const int32_t * src1_dd, float * dst_dd, cudaStream_t stream) {

    GGML_TENSOR_BINARY_OP_LOCALS

    const dim3 block_dims(CUDA_GET_ROWS_BLOCK_SIZE, 1, 1);
    const int block_num_x = (ne00 + CUDA_GET_ROWS_BLOCK_SIZE - 1) / CUDA_GET_ROWS_BLOCK_SIZE;
    GGML_ASSERT(ne11*ne12 < 65536);
    const dim3 block_nums(ne10, block_num_x, ne11*ne12);

    // strides in elements
    //const size_t s0 = nb0 / ggml_element_size(dst);
    const size_t s1 = nb1 / ggml_element_size(dst);
    const size_t s2 = nb2 / ggml_element_size(dst);
    const size_t s3 = nb3 / ggml_element_size(dst);

    const size_t s10 = nb10 / ggml_element_size(src1);
    const size_t s11 = nb11 / ggml_element_size(src1);
    const size_t s12 = nb12 / ggml_element_size(src1);
    //const size_t s13 = nb13 / ggml_element_size(src1);

    k_get_rows_float<<<block_nums, block_dims, 0, stream>>>(
            src0_dd, src1_dd, dst_dd,
            ne00, ne01, /*ne02, ne03,*/
            /*ne10, ne11,*/ ne12, /*ne13,*/
            /* s0,*/ s1, s2, s3,
            /* nb00,*/ nb01, nb02, nb03,
            s10, s11, s12/*, s13*/);

    GGML_UNUSED(dst);
}

template <typename data_t>
static __global__ void k_get_rows_dim0(int n,
        size_t nb01, size_t nb02, size_t nb03, size_t nb11, size_t nb12, size_t nb13, size_t nb1, size_t nb2, size_t nb3,
        const data_t * __restrict__ src, const int * __restrict__ idx, data_t * __restrict__ dst) {
    int i1 = blockIdx.x;
    int i2 = blockIdx.y;
    int i3 = blockIdx.z;
    src += nb01*i1 + nb02*i2 + nb03*i3;
    idx += nb11*i1 + nb12*i2 + nb13*i3;
    dst +=  nb1*i1 +  nb2*i2 +  nb3*i3;

    for (int j = threadIdx.x; j < n; j += blockDim.x) dst[j] = src[idx[j]];
}

template <typename data_t>
static __global__ void k_get_rows_dim1(int n,
        size_t nb01, size_t nb02, size_t nb03, size_t nb11, size_t nb12, size_t nb1, size_t nb2, size_t nb3,
        const data_t * __restrict__ src, const int * __restrict__ idx, data_t * __restrict__ dst) {
    int i1 = blockIdx.x;
    int i2 = blockIdx.y;
    int i3 = blockIdx.z;
    idx += nb11*i2 + nb12*i3;
    src += nb01*idx[i1] + nb02*i2 + nb03*i3;
    dst +=  nb1*i1 +  nb2*i2 +  nb3*i3;

    for (int j = threadIdx.x; j < n; j += blockDim.x) dst[j] = src[j];
}

void ggml_cuda_op_get_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const float * src0_d = (const float *)src0->data;
    const float * src1_d = (const float *)src1->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src1->type == GGML_TYPE_I32);

    if (dst->type != GGML_TYPE_F32 || dst->op_params[0] == 1) {
        constexpr int k_block_size = 512;
        GGML_ASSERT(src0->type == dst->type);
        if (dst->op_params[0] == 1) {
            //printf("%s(%s, %s) - dim0\n", __func__, src0->name, ggml_type_name(src0->type));
            GGML_ASSERT(src0->ne[1] == src1->ne[1] && src0->ne[2] == src1->ne[2] && src0->ne[3] == src1->ne[3]);
            GGML_ASSERT(src0->ne[0] >= src1->ne[0]);
            GGML_ASSERT(dst->ne[0] == src1->ne[0]);
            auto type_size = ggml_type_size(dst->type);
            GGML_ASSERT(type_size == 2 || type_size == 4);
            // the kernel steps through the indices as ints, whatever the size of the data is
            constexpr size_t idx_size = sizeof(int);
            dim3 grid(dst->ne[1], dst->ne[2], dst->ne[3]);
            if (type_size == 2) {
                k_get_rows_dim0<<<grid, k_block_size, 0, ctx.stream()>>>(dst->ne[0],
                        src0->nb[1]/type_size, src0->nb[2]/type_size, src0->nb[3]/type_size,
                        src1->nb[1]/idx_size,  src1->nb[2]/idx_size,  src1->nb[3]/idx_size,
                         dst->nb[1]/type_size,  dst->nb[2]/type_size, dst->nb[3]/type_size,
                        (const uint16_t *)src0->data, (const int *)src1->data, (uint16_t *)dst->data);
            } else {
                k_get_rows_dim0<<<grid, k_block_size, 0, ctx.stream()>>>(dst->ne[0],
                        src0->nb[1]/type_size, src0->nb[2]/type_size, src0->nb[3]/type_size,
                        src1->nb[1]/idx_size,  src1->nb[2]/idx_size,  src1->nb[3]/idx_size,
                         dst->nb[1]/type_size,  dst->nb[2]/type_size,  dst->nb[3]/type_size,
                        (const uint32_t *)src0->data, (const int *)src1->data, (uint32_t *)dst->data);
            }
        } else {
            //printf("%s(%s, %s) - dim1\n", __func__, src0->name, ggml_type_name(src0->type));
            GGML_ASSERT(src0->ne[2] == src1->ne[1]);
            GGML_ASSERT(src0->ne[3] == src1->ne[2]);
            GGML_ASSERT(src0->ne[3] == 1);
            GGML_ASSERT(dst->ne[0] == src0->ne[0] && dst->ne[1] == src1->ne[0] && dst->ne[2] == src1->ne[1] && dst->ne[2]);

            auto row_size = ggml_row_size(dst->type, dst->ne[0]);
            GGML_ASSERT(row_size % 2 == 0);
            auto type_size = row_size % 4 == 0 ? 4 : 2;
            constexpr size_t idx_size = sizeof(int);
            dim3 grid(dst->ne[1], dst->ne[2], dst->ne[3]);
            if (type_size == 2) {
                k_get_rows_dim1<<<grid, k_block_size, 0, ctx.stream()>>>(row_size/type_size,
                        src0->nb[1]/type_size, src0->nb[2]/type_size, src0->nb[3]/type_size,
                        src1->nb[1]/idx_size,  src1->nb[2]/idx_size,
                         dst->nb[1]/type_size,  dst->nb[2]/type_size, dst->nb[3]/type_size,
                        (const uint16_t *)src0->data, (const int *)src1->data, (uint16_t *)dst->data);
            } else {
                k_get_rows_dim1<<<grid, k_block_size, 0, ctx.stream()>>>(row_size/type_size,
                        src0->nb[1]/type_size, src0->nb[2]/type_size, src0->nb[3]/type_size,
                        src1->nb[1]/idx_size,  src1->nb[2]/idx_size,
                         dst->nb[1]/type_size,  dst->nb[2]/type_size,  dst->nb[3]/type_size,
                        (const uint32_t *)src0->data, (const int *)src1->data, (uint32_t *)dst->data);
            }
        }
        return;
    }

    GGML_ASSERT(dst->type == GGML_TYPE_F32 || (src0->type == GGML_TYPE_I32 && dst->type == GGML_TYPE_I32));

    GGML_ASSERT(src0->nb[0] == ggml_type_size(src0->type));
    GGML_ASSERT(src1->nb[0] == ggml_type_size(src1->type));
    GGML_ASSERT(dst->nb[0] == ggml_type_size(dst->type));

    const int32_t * src1_i32 = (const int32_t *) src1_d;

    switch (src0->type) {
        case GGML_TYPE_F16:
            get_rows_cuda_float(src0, src1, dst, (const half *)src0_d, src1_i32, dst_d, stream);
            break;
        case GGML_TYPE_F32:
        case GGML_TYPE_I32:
            get_rows_cuda_float(src0, src1, dst, src0_d, src1_i32, dst_d, stream);
            break;
        case GGML_TYPE_BF16:
            get_rows_cuda_float(src0, src1, dst, (const nv_bfloat16 *)src0_d, src1_i32, dst_d, stream);
            break;
        case GGML_TYPE_Q4_0:
            get_rows_cuda<QK4_0, QR4_0, dequantize_q4_0>(src0, src1, dst, src0_d, src1_i32, dst_d, stream);
            break;
        case GGML_TYPE_Q4_1:
            get_rows_cuda<QK4_1, QR4_1, dequantize_q4_1>(src0, src1, dst, src0_d, src1_i32, dst_d, stream);
            break;
        case GGML_TYPE_Q5_0:
            get_rows_cuda<QK5_0, QR5_0, dequantize_q5_0>(src0, src1, dst, src0_d, src1_i32, dst_d, stream);
            break;
        case GGML_TYPE_Q5_1:
            get_rows_cuda<QK5_1, QR5_1, dequantize_q5_1>(src0, src1, dst, src0_d, src1_i32, dst_d, stream);
            break;
        case GGML_TYPE_Q8_0:
            get_rows_cuda<QK8_0, QR8_0, dequantize_q8_0>(src0, src1, dst, src0_d, src1_i32, dst_d, stream);
            break;
        case GGML_TYPE_NVFP4_KS:
            get_rows_cuda<QK_NVFP4/4, QR_NVFP4, dequantize_nvfp4_ks>(src0, src1, dst, src0_d, src1_i32, dst_d, stream);
            break;
        case GGML_TYPE_F8_E4M3_KS:
            get_rows_cuda_float(src0, src1, dst, (const ggml_fp8_e4m3_t *)src0_d, src1_i32, dst_d, stream);
            break;
        case GGML_TYPE_F8_E4M3_B128:
            get_rows_cuda_float(src0, src1, dst, (const ggml_cuda_f8_block *)src0_d, src1_i32, dst_d, stream);
            break;
        default:
            // TODO: k-quants
            GGML_ABORT("%s: unsupported type: %s\n", __func__, ggml_type_name(src0->type));
            break;
    }
}
