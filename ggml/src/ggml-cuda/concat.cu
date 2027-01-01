//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//

#include "concat.cuh"

// contiguous kernels
static __global__ void concat_f32_dim0(const float * x, const float * y, float * dst, const int64_t ne0, const int64_t ne00) {
    int nidx = threadIdx.x + blockIdx.x * blockDim.x;
    if (nidx >= ne0) {
        return;
    }

    int offset_dst =
        nidx +
        blockIdx.y * ne0 +
        blockIdx.z * ne0 * gridDim.y;

    if (nidx < ne00) { // src0
        int offset_src =
            nidx +
            blockIdx.y * ne00 +
            blockIdx.z * ne00 * gridDim.y;
        dst[offset_dst] = x[offset_src];
    } else {
        int offset_src =
            (nidx - ne00) +
            blockIdx.y * (ne0 - ne00) +
            blockIdx.z * (ne0 - ne00) * gridDim.y;
        dst[offset_dst] = y[offset_src];
    }
}

// contiguous kernels
static __global__ void concat_f32_dim0(const float * x, const float * y, float * dst, const int64_t ne0, const int64_t ne00,
        int64_t nb02, int64_t nb12, int64_t nb2) {
    int nidx = threadIdx.x + blockIdx.x * blockDim.x;
    if (nidx >= ne0) {
        return;
    }

    int offset_dst =
        nidx +
        blockIdx.y * ne0 +
        blockIdx.z * nb2;

    if (nidx < ne00) { // src0
        int offset_src =
            nidx +
            blockIdx.y * ne00 +
            blockIdx.z * nb02;
        dst[offset_dst] = x[offset_src];
    } else {
        int offset_src =
            (nidx - ne00) +
            blockIdx.y * (ne0 - ne00) +
            blockIdx.z * nb12;
        dst[offset_dst] = y[offset_src];
    }
}

static __global__ void concat_f32_dim1(const float * x, const float * y, float * dst, const int64_t ne0, const int64_t ne01) {
    int nidx = threadIdx.x + blockIdx.x * blockDim.x;
    if (nidx >= ne0) {
        return;
    }

    int offset_dst =
        nidx +
        blockIdx.y * ne0 +
        blockIdx.z * ne0 * gridDim.y;

    if (blockIdx.y < ne01) { // src0
        int offset_src =
            nidx +
            blockIdx.y * ne0 +
            blockIdx.z * ne0 * ne01;
        dst[offset_dst] = x[offset_src];
    } else {
        int offset_src =
            nidx +
            (blockIdx.y - ne01) * ne0 +
            blockIdx.z * ne0 * (gridDim.y - ne01);
        dst[offset_dst] = y[offset_src];
    }
}

static __global__ void concat_f32_dim2(const float * x, const float * y, float * dst, const int64_t ne0, const int64_t ne02) {
    int nidx = threadIdx.x + blockIdx.x * blockDim.x;
    if (nidx >= ne0) {
        return;
    }

    int offset_dst =
        nidx +
        blockIdx.y * ne0 +
        blockIdx.z * ne0 * gridDim.y;

    if (blockIdx.z < ne02) { // src0
        int offset_src =
            nidx +
            blockIdx.y * ne0 +
            blockIdx.z * ne0 * gridDim.y;
        dst[offset_dst] = x[offset_src];
    } else {
        int offset_src =
            nidx +
            blockIdx.y * ne0 +
            (blockIdx.z - ne02) * ne0 *  gridDim.y;
        dst[offset_dst] = y[offset_src];
    }
}

static void concat_f32_cuda(const float * x, const float * y, float * dst, int ne00, int ne01, int ne02, int ne0, int ne1, int ne2, int dim, cudaStream_t stream) {
    int num_blocks = (ne0 + CUDA_CONCAT_BLOCK_SIZE - 1) / CUDA_CONCAT_BLOCK_SIZE;
    if (dim == 0 && ne1 >= 65536) {
        int64_t nstep = (ne1 + 32767)/32768;
        for (int64_t istep = 0; istep < nstep; ++istep) {
            int64_t i1 = 32768*istep;
            int64_t n1 = i1 + 32768 <= ne1 ? 32768 : ne1 - i1;
            dim3 gridDim(num_blocks, n1, ne2);
            const float * xi = x + i1*ne00;
            const float * yi = y + i1*(ne0 - ne00);
            float * dst_i = dst + i1*ne0;
            concat_f32_dim0<<<gridDim, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(xi, yi, dst_i, ne0, ne00, ne00*ne01, (ne0-ne00)*ne01, ne0*ne1);
        }
        return;
    }
    dim3 gridDim(num_blocks, ne1, ne2);
    if (dim == 0) {
        concat_f32_dim0<<<gridDim, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(x, y, dst, ne0, ne00);
        //concat_f32_dim0<<<gridDim, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(x, y, dst, ne0, ne00, ne00*ne01, (ne0-ne00)*ne01, ne0*ne1);
        return;
    }
    if (dim == 1) {
        concat_f32_dim1<<<gridDim, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(x, y, dst, ne0, ne01);
        return;
    }
    concat_f32_dim2<<<gridDim, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(x, y, dst, ne0, ne02);
}

// non-contiguous kernel (slow)
static __global__ void concat_f32_non_cont(
        const char * src0,
        const char * src1,
              char * dst,
           int64_t   ne00,
           int64_t   ne01,
           int64_t   ne02,
           int64_t   ne03,
          uint64_t   nb00,
          uint64_t   nb01,
          uint64_t   nb02,
          uint64_t   nb03,
           int64_t /*ne10*/,
           int64_t /*ne11*/,
           int64_t /*ne12*/,
           int64_t /*ne13*/,
          uint64_t   nb10,
          uint64_t   nb11,
          uint64_t   nb12,
          uint64_t   nb13,
           int64_t   ne0,
           int64_t /*ne1*/,
           int64_t /*ne2*/,
           int64_t /*ne3*/,
          uint64_t   nb0,
          uint64_t   nb1,
          uint64_t   nb2,
          uint64_t   nb3,
          int32_t   dim) {
    const int64_t i3 = blockIdx.z;
    const int64_t i2 = blockIdx.y;
    const int64_t i1 = blockIdx.x;

    int64_t o[4] = {0, 0, 0, 0};
    o[dim] = dim == 0 ? ne00 : (dim == 1 ? ne01 : (dim == 2 ? ne02 : ne03));

    const float * x;

    for (int i0 = threadIdx.x; i0 < ne0; i0 += blockDim.x) {
        if (i0 < ne00 && i1 < ne01 && i2 < ne02 && i3 < ne03) {
            x = (const float *)(src0 + (i3       )*nb03 + (i2       )*nb02 + (i1       )*nb01 + (i0       )*nb00);
        } else {
            x = (const float *)(src1 + (i3 - o[3])*nb13 + (i2 - o[2])*nb12 + (i1 - o[1])*nb11 + (i0 - o[0])*nb10);
        }

        float * y = (float *)(dst + i3*nb3 + i2*nb2 + i1*nb1 + i0*nb0);

        *y = *x;
    }
}


// Generic non-contiguous concat for element types (blck_size == 1), any dim.
static __global__ void concat_non_cont_bytes(
        const char * src0,
        const char * src1,
              char * dst,
           int64_t   ne00,
           int64_t   ne01,
           int64_t   ne02,
           int64_t   ne03,
          uint64_t   nb00,
          uint64_t   nb01,
          uint64_t   nb02,
          uint64_t   nb03,
          uint64_t   nb10,
          uint64_t   nb11,
          uint64_t   nb12,
          uint64_t   nb13,
           int64_t   ne0,
           int64_t   ne1,
          uint64_t   nb0,
          uint64_t   nb1,
          uint64_t   nb2,
          uint64_t   nb3,
          int32_t    dim,
          int64_t    elem_size) {
    const int64_t i3 = blockIdx.y;
    const int64_t i2 = blockIdx.x / ne1;
    const int64_t i1 = blockIdx.x % ne1;

    int64_t o[4] = {0, 0, 0, 0};
    o[dim] = dim == 0 ? ne00 : (dim == 1 ? ne01 : (dim == 2 ? ne02 : ne03));

    for (int64_t i0 = threadIdx.x; i0 < ne0; i0 += blockDim.x) {
        const char * x;
        if (i0 < ne00 && i1 < ne01 && i2 < ne02 && i3 < ne03) {
            x = src0 + (i3       )*nb03 + (i2       )*nb02 + (i1       )*nb01 + (i0       )*nb00;
        } else {
            x = src1 + (i3 - o[3])*nb13 + (i2 - o[2])*nb12 + (i1 - o[1])*nb11 + (i0 - o[0])*nb10;
        }
        char * y = dst + i3*nb3 + i2*nb2 + i1*nb1 + i0*nb0;
        for (int64_t b = 0; b < elem_size; ++b) {
            y[b] = x[b];
        }
    }
}

// dim-0 concat whose second source is transposed (one element per row, a whole row per column).
// The generic kernel walks the threads along dim 0, so with such a source every 4-byte read pulls a
// full 32-byte sector - 8x the traffic. The mamba-2 conv input (xBC is {channels, tokens}, the conv
// wants {tokens, channels}) hits exactly this and pays ~3x the time. Transposing through a
// shared-memory tile keeps both the reads and the writes coalesced.
static __global__ void concat_f32_dim0_transposed(
        const char * src0,
        const char * src1,
              char * dst,
        const int64_t ne00,   // rows taken from src0
        const int64_t n_t,    // rows taken from src1 (dst->ne[0] - ne00)
        const int64_t ne1,
        const int64_t nb00, const int64_t nb01,
        const int64_t nb10, const int64_t nb11,
        const int64_t dn0,  const int64_t dn1) {
    __shared__ float tile[32][33];

    const int64_t c0 = (int64_t) blockIdx.x * 32;
    const int64_t j0 = (int64_t) blockIdx.y * 32;

    // the leading rows come straight out of src0 (the rolling conv state): few elements, so whatever
    // this access pattern costs is noise next to the transposed block below
    if (blockIdx.y == 0 && threadIdx.y == 0) {
        const int64_t c = c0 + threadIdx.x;
        if (c < ne1) {
            for (int64_t i0 = 0; i0 < ne00; ++i0) {
                *(float *) (dst + c*dn1 + i0*dn0) = *(const float *) (src0 + c*nb01 + i0*nb00);
            }
        }
    }

    for (int k = 0; k < 32; k += blockDim.y) {
        const int64_t j = j0 + k + threadIdx.y;
        const int64_t c = c0 + threadIdx.x;
        if (j < n_t && c < ne1) {
            tile[k + threadIdx.y][threadIdx.x] = *(const float *) (src1 + j*nb10 + c*nb11);
        }
    }
    __syncthreads();

    for (int k = 0; k < 32; k += blockDim.y) {
        const int64_t c = c0 + k + threadIdx.y;
        const int64_t j = j0 + threadIdx.x;
        if (j < n_t && c < ne1) {
            *(float *) (dst + (ne00 + j)*dn0 + c*dn1) = tile[threadIdx.x][k + threadIdx.y];
        }
    }
}

static __global__ void k_concat_transposed_1(int nelem, int ne0, int ne00, size_t nb01,
        const float * __restrict__ x0, const float * __restrict__ x1, float * __restrict__ y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nelem) {
        return;
    }
    int i1 = i / ne0;
    int i0 = i % ne0;
    y[i] = i0 < ne00 ? x0[i0 + i1*nb01] : x1[i1];
}

static __global__ void k_concat_simple(int nelem, int ne0, int ne00, int ne10,
        const float * __restrict__ x0, const float * __restrict__ x1, float * __restrict__ y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nelem) {
        return;
    }
    int i1 = i / ne0;
    int i0 = i % ne0;
    y[i] = i0 < ne00 ? x0[i0 + i1*ne00] : x1[i0 - ne00 + i1*ne10];
}

static __global__ void k_concat_very_simple(int nelem, int ne00,
        const float * __restrict__ x0, const float * __restrict__ x1, float * __restrict__ y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nelem) {
        return;
    }
    y[i] = i < ne00 ? x0[i] : x1[i - ne00];
}

void ggml_cuda_op_concat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    if (src0->type != src1->type) {
        printf("%s: %s is type %s, %s is type %s\n", __func__, src0->name, ggml_type_name(src0->type),
                src1->name, ggml_type_name(src1->type));
    }
    GGML_ASSERT(src0->type == src1->type && src0->type == dst->type);

    cudaStream_t stream = ctx.stream();

    const int32_t dim = ((int32_t *) dst->op_params)[0];

    if (ggml_is_contiguous(src0) && ggml_is_contiguous(src1) &&
        (dim == 3 || (dim == 2 && dst->ne[3] == 1) || (dim == 1 && dst->ne[2]*dst->ne[3] == 1))) {
        constexpr int k_block_size = 256;
        const size_t size0 = ggml_nbytes(src0);
        const size_t size1 = ggml_nbytes(src1);
        if (size0 % sizeof(float) == 0 && size1 % sizeof(float) == 0) {
            int nelem = (size0 + size1)/sizeof(float);
            int nb = (nelem + k_block_size - 1)/k_block_size;
            k_concat_very_simple<<<nb, k_block_size, 0, ctx.stream()>>>(nelem, size0/sizeof(float),
                    (const float *)src0->data, (const float *)src1->data, (float *)dst->data);
        } else {
            CUDA_CHECK(cudaMemcpyAsync((char *)dst->data,         src0->data, size0, cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync((char *)dst->data + size0, src1->data, size1, cudaMemcpyDeviceToDevice, stream));
        }
        return;
    }

    if (ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst) &&
        dim == 2 && dst->ne[3] > 1) {
        /* Multi-stream dim-2 concat: each stream is a contiguous slab; copy the
         * two source slabs per stream byte-wise. Works for any element type. */
        const size_t s0 = ggml_nbytes(src0) / (size_t) src0->ne[3];
        const size_t s1 = ggml_nbytes(src1) / (size_t) src1->ne[3];
        for (int64_t i3 = 0; i3 < dst->ne[3]; ++i3) {
            char *       d  = (char *)       dst->data  + i3 * dst->nb[3];
            const char * p0 = (const char *) src0->data + i3 * src0->nb[3];
            const char * p1 = (const char *) src1->data + i3 * src1->nb[3];
            CUDA_CHECK(cudaMemcpyAsync(d,      p0, s0, cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d + s0, p1, s1, cudaMemcpyDeviceToDevice, stream));
        }
        return;
    }

    if (dim == 0 && dst->type == GGML_TYPE_F32 && dst->ne[2] == 1 && dst->ne[3] == 1 && ggml_is_contiguous(dst) &&
        ggml_is_transposed(src1) && src1->ne[0] == 1 && src0->nb[0] == sizeof(float)) {
        constexpr int k_block_size = 256;
        auto nelem = ggml_nelements(dst);
        int nb = (nelem + k_block_size - 1)/k_block_size;
        k_concat_transposed_1<<<nb, k_block_size, 0, ctx.stream()>>>(nelem, dst->ne[0], src0->ne[0], src0->nb[1]/sizeof(float),
                (const float *)src0->data, (const float *)src1->data, (float *)dst->data);
        return;
    }

    if (dim == 0 && dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst) &&
            ggml_is_contiguous(src0) && ggml_is_contiguous(src1)) {
        constexpr int k_block_size = 256;
        auto nelem = ggml_nelements(dst);
        int nb = (nelem + k_block_size - 1)/k_block_size;
        if (ggml_nrows(dst) == 1) {
            k_concat_very_simple<<<nb, k_block_size, 0, ctx.stream()>>>(nelem, src0->ne[0],
                    (const float *)src0->data, (const float *)src1->data, (float *)dst->data);
        } else {
            k_concat_simple<<<nb, k_block_size, 0, ctx.stream()>>>(nelem, dst->ne[0], src0->ne[0], src1->ne[0],
                    (const float *)src0->data, (const float *)src1->data, (float *)dst->data);
        }
        return;
    }

    if (dim == 0 && dst->type == GGML_TYPE_F32 && dst->ne[2] == 1 && dst->ne[3] == 1 &&
        ggml_is_contiguous(dst) &&
        src0->nb[0] == sizeof(float) && src0->ne[2] == 1 && src0->ne[3] == 1 &&
        src1->nb[1] == sizeof(float) && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        src1->nb[0] >= 32 * sizeof(float)) {
        const int64_t n_t = dst->ne[0] - src0->ne[0];
        const dim3 block(32, 8);
        const dim3 grid((unsigned) ((dst->ne[1] + 31) / 32), (unsigned) ((n_t + 31) / 32));
        concat_f32_dim0_transposed<<<grid, block, 0, stream>>>(
                (const char *) src0->data, (const char *) src1->data, (char *) dst->data,
                src0->ne[0], n_t, dst->ne[1],
                src0->nb[0], src0->nb[1], src1->nb[0], src1->nb[1], dst->nb[0], dst->nb[1]);
        return;
    }

    if (dim == 0 && src0->nb[0] == ggml_type_size(src0->type) && src1->nb[0] == ggml_type_size(src1->type) &&
            src0->nb[1] % sizeof(float) == 0 && src1->nb[1] % sizeof(float) == 0) {
        auto bs = ggml_blck_size(dst->type);
        auto ts = ggml_type_size(dst->type);
        auto ne00_eff = (src0->ne[0]/bs)*ts/sizeof(float);
        auto ne0_eff  = (dst->ne[0]/bs)*ts/sizeof(float);
        if (ggml_is_contiguous(src0) && ggml_is_contiguous(src1)) {
            const float * src0_d = (const float *)src0->data;
            const float * src1_d = (const float *)src1->data;
            float * dst_d = (float *)dst->data;
            for (int i3 = 0; i3 < dst->ne[3]; i3++) {
                concat_f32_cuda(
                        src0_d + i3 * (src0->nb[3] / 4),
                        src1_d + i3 * (src1->nb[3] / 4),
                        dst_d + i3 * ( dst->nb[3] / 4),
                        ne00_eff, src0->ne[1], src0->ne[2],
                        ne0_eff, dst->ne[1], dst->ne[2], dim, stream);
                        //src0->nb[1]/sizeof(float), src0->ne[1], src0->ne[2],
                        //dst->nb[1]/sizeof(float), dst->ne[1], dst->ne[2], dim, stream);
                        //src0->ne[0]*src0->nb[0]/sizeof(float), src0->ne[1], src0->ne[2],
                        //dst->ne[0]*dst->nb[0]/sizeof(float),  dst->ne[1],  dst->ne[2], dim, stream);
            }
        } else {
            auto ne10_eff = (src1->ne[0]/bs)*ts/sizeof(float);
            dim3 grid_dim(dst->ne[1], dst->ne[2], dst->ne[3]);
            concat_f32_non_cont<<<grid_dim, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(
                    (const char *)src0->data,
                    (const char *)src1->data,
                    (      char *)dst->data,
                    ne00_eff, src0->ne[1], src0->ne[2], src0->ne[3],
                    //src0->ne[0]*src0->nb[0]/sizeof(float), src0->ne[1], src0->ne[2], src0->ne[3],
                    sizeof(float), src0->nb[1], src0->nb[2], src0->nb[3],
                    ne10_eff, src1->ne[1], src1->ne[2], src1->ne[3],
                    //src1->ne[0]*src1->nb[0]/sizeof(float), src1->ne[1], src1->ne[2], src1->ne[3],
                    sizeof(float), src1->nb[1], src1->nb[2], src1->nb[3],
                    ne0_eff,  dst->ne[1],  dst->ne[2],  dst->ne[3],
                    //dst->ne[0]*dst->nb[0]/sizeof(float),  dst->ne[1],  dst->ne[2],  dst->ne[3],
                    sizeof(float),  dst->nb[1],  dst->nb[2],  dst->nb[3], dim);
        }
        return;
    }

    if (dst->type != GGML_TYPE_F32 && ggml_blck_size(dst->type) == 1) {
        const size_t es = ggml_type_size(dst->type);
        const int64_t ne1 = dst->ne[1];
        dim3 grid_dim((unsigned) (ne1 * dst->ne[2]), (unsigned) dst->ne[3]);
        concat_non_cont_bytes<<<grid_dim, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(
                (const char *)src0->data,
                (const char *)src1->data,
                (      char *)dst->data,
                src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
                src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
                src1->nb[0], src1->nb[1], src1->nb[2], src1->nb[3],
                dst->ne[0], ne1,
                dst->nb[0],  dst->nb[1],  dst->nb[2],  dst->nb[3], dim, (int64_t) es);
        return;
    }

    // Generic dim-1 concat for quantized/block types: rows along dim 1 are
    // whole rows of bytes (the block size is along dim 0, which is unchanged
    // by concat), so copy the rows with cudaMemcpy2DAsync.  The row pitch may
    // be larger than the row bytes for views (e.g. kv_cache_lora).
    if (ggml_is_quantized(dst->type) && dim == 1 &&
        dst->ne[0] == src0->ne[0] && dst->ne[0] == src1->ne[0] &&
        dst->ne[2] == src0->ne[2] && dst->ne[3] == src0->ne[3]) {
        const size_t row_bytes = ggml_row_size(dst->type, dst->ne[0]);
        for (int64_t i3 = 0; i3 < dst->ne[3]; ++i3) {
            for (int64_t i2 = 0; i2 < dst->ne[2]; ++i2) {
                char       * d  = (char *)       dst->data  + i3 * dst->nb[3]  + i2 * dst->nb[2];
                const char * p0 = (const char *) src0->data + i3 * src0->nb[3] + i2 * src0->nb[2];
                const char * p1 = (const char *) src1->data + i3 * src1->nb[3] + i2 * src1->nb[2];
                CUDA_CHECK(cudaMemcpy2DAsync(d, dst->nb[1], p0, src0->nb[1], row_bytes, (size_t) src0->ne[1], cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpy2DAsync(d + (size_t) src0->ne[1] * dst->nb[1], dst->nb[1], p1, src1->nb[1], row_bytes, (size_t) src1->ne[1], cudaMemcpyDeviceToDevice, stream));
            }
        }
        return;
    }

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    if (ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst) && dim == 2 && dst->ne[3] > 1 && src1->ne[2] == 1) {
        float * dst_d  = (float *)dst->data;
        float * src0_d = (float *)src0->data;
        float * src1_d = (float *)src1->data;
        concat_f32_cuda(src0_d, src1_d, dst_d, src0->ne[0]*src0->ne[1]*src0->ne[2], src0->ne[3], 1, dst->ne[0]*dst->ne[1]*dst->ne[2], dst->ne[3], 1, 0, stream);
        return;
    }

    if (ggml_is_contiguous(src0) && ggml_is_contiguous(src1)) {
        const float * src0_d = (const float *)src0->data;
        const float * src1_d = (const float *)src1->data;

        float * dst_d = (float *)dst->data;

        for (int i3 = 0; i3 < dst->ne[3]; i3++) {
            concat_f32_cuda(
                    src0_d + i3 * (src0->nb[3] / 4),
                    src1_d + i3 * (src1->nb[3] / 4),
                    dst_d + i3 * ( dst->nb[3] / 4),
                    src0->ne[0], src0->ne[1], src0->ne[2],
                    dst->ne[0],  dst->ne[1],  dst->ne[2], dim, stream);
        }
    } else {
        dim3 grid_dim(dst->ne[1], dst->ne[2], dst->ne[3]);
        concat_f32_non_cont<<<grid_dim, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(
                (const char *)src0->data,
                (const char *)src1->data,
                (      char *)dst->data,
                src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
                src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
                src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
                src1->nb[0], src1->nb[1], src1->nb[2], src1->nb[3],
                dst->ne[0],  dst->ne[1],  dst->ne[2],  dst->ne[3],
                dst->nb[0],  dst->nb[1],  dst->nb[2],  dst->nb[3], dim);
    }
}
