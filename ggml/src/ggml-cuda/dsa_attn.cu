#include "dsa_attn.cuh"
#include "cp-async.cuh"

static inline bool v_is_k_view(const ggml_tensor * K, const ggml_tensor * V) {
    if (!V || !V->data) return false;
    auto k_data = (const char *)K->data;
    auto v_data = (const char *)V->data;
    auto k_row_size = ggml_row_size(K->type, K->ne[0]);
    auto v_row_size = ggml_row_size(V->type, V->ne[0]);
    return v_data >= k_data && v_data + v_row_size <= k_data + k_row_size;
}

static __global__ void k_prepare_mask(int nidx, const int * __restrict__ idx, const half * __restrict__ m_in,
        half * __restrict__ m_out, size_t stride_idx, size_t stride_m) {
    int row = blockIdx.x;
    int col = blockIdx.y*blockDim.x + threadIdx.x;
    idx += row*stride_idx;
    int ii = idx[col];
    m_out[row*nidx + col] = ii >= 0 ? m_in[row*stride_m + ii] : __float2half(-INFINITY);
}

static __global__ void k_prepare_one_batch_kv(int nk, int ncol, const int * idx, const char * k_in,
        half * k_out, size_t stride_k, size_t stride_idx) {
    int row = blockIdx.y;
    int col = blockIdx.x;
    int i = idx[row*stride_idx + col];
    if (i < 0) {
        i = 0;
    }
    auto k_row = (const half *)(k_in + stride_k * i);
    k_out += (row*ncol + col)*nk;
    for (int j = threadIdx.x; j < nk; j += blockDim.x) {
        k_out[j] = k_row[j];
    }
}

static __global__ void k_prepare_one_batch_kv_q8_0(int nk, int ncol, const int * idx, const char * k_in,
        half * k_out, size_t stride_k, size_t stride_idx) {
    int row = blockIdx.y;
    int col = blockIdx.x;
    int i = idx[row*stride_idx + col];
    if (i < 0) {
        i = 0;
    }
    auto k_row = (const block_q8_0 *)(k_in + stride_k * i);
    k_out += (row*ncol + col)*nk;
    for (int j = threadIdx.x; j < nk; j += blockDim.x) {
        k_out[j] = k_row[j/32].d * (half)k_row[j/32].qs[j%32];
    }
}

static __global__ void k_prepare_one_batch_q(int ne0, int ne1, size_t nb1, size_t nb2,
        const float * q_in, half * q_out) {
    int i0 = blockIdx.x*blockDim.x + threadIdx.x;
    if (i0 >= ne0) {
        return;
    }
    int i1 = blockIdx.y;
    int i2 = blockIdx.z;
    q_out[i0 + (i2 + i1*ne1)*ne0] = __float2half(q_in[i0 + i1*nb1 + i2*nb2]);
}

static __global__ void k_copy_dst(int nelem, int ncols, const float * kqv32, const float * inv_sum, float * dst) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nelem) {
        return;
    }
    dst[i] = kqv32[i] * inv_sum[i / ncols];
}

template <int ncols_template, int block_size_template>
static __global__ void soft_max_f16_simple(half * x, const half * mask, const float * sinks, const int ncols_par, const int nrows_y,
        const float scale, float * store_inv_sum) {
    const int ncols = ncols_template == 0 ? ncols_par : ncols_template;

    const int tid  = threadIdx.x;
    const int rowx = blockIdx.x;
    const int rowy = rowx / nrows_y;

    const int block_size = block_size_template == 0 ? blockDim.x : block_size_template;

    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;

    extern __shared__ float data_soft_max_f32[];
    float * buf_iw = data_soft_max_f32; // shared memory buffer for inter-warp communication
    // shared memory buffer to cache values between iterations:
    float * vals = buf_iw + WARP_SIZE;

    float max_val = sinks ? sinks[rowx % nrows_y] : -INFINITY;

#pragma unroll
    for (int col0 = 0; col0 < ncols; col0 += block_size) {
        const int col = col0 + tid;

        if (ncols_template == 0 && col >= ncols) {
            break;
        }

        const int64_t ix = (int64_t)rowx*ncols + col;
        const int64_t iy = (int64_t)rowy*ncols + col;

        const float val = scale*__half2float(x[ix]) + __half2float(mask[iy]);

        vals[col] = val;
        max_val = max(max_val, val);
    }

    // find the max value in the block
    max_val = warp_reduce_max(max_val);
    if (block_size > WARP_SIZE) {
        if (warp_id == 0) {
            buf_iw[lane_id] = -INFINITY;
        }
        __syncthreads();

        if (lane_id == 0) {
            buf_iw[warp_id] = max_val;
        }
        __syncthreads();

        max_val = buf_iw[lane_id];
        max_val = warp_reduce_max(max_val);
    }

    float tmp = 0.0f; // partial sum

    if (store_inv_sum) {
#pragma unroll
        for (int col0 = 0; col0 < ncols; col0 += block_size) {
            const int col = col0 + tid;

            if (ncols_template == 0 && col >= ncols) {
                break;
            }

            const float val = expf(vals[col] - max_val);
            tmp += val;
            const int64_t ix = (int64_t)rowx*ncols + col;
            x[ix] = __float2half(val);
        }
    } else {
#pragma unroll
        for (int col0 = 0; col0 < ncols; col0 += block_size) {
            const int col = col0 + tid;

            if (ncols_template == 0 && col >= ncols) {
                break;
            }

            const float val = expf(vals[col] - max_val);
            tmp += val;
            vals[col] = val;
        }
    }

    // find the sum of exps in the block
    tmp = warp_reduce_sum(tmp);
    if (block_size > WARP_SIZE) {
        __syncthreads();
        if (warp_id == 0) {
            buf_iw[lane_id] = 0.0f;
        }
        __syncthreads();

        if (lane_id == 0) {
            buf_iw[warp_id] = tmp;
        }
        __syncthreads();

        tmp = buf_iw[lane_id];
        tmp = warp_reduce_sum(tmp);
    }

    if (sinks) {
        tmp += expf(sinks[rowx % nrows_y] - max_val);
    }

    const float inv_sum = 1.0f / tmp;

    if (store_inv_sum) {
        if (tid == 0) {
            store_inv_sum[rowx] = inv_sum;
        }
        return;
    }

#pragma unroll
    for (int col0 = 0; col0 < ncols; col0 += block_size) {
        const int col = col0 + tid;

        if (ncols_template == 0 && col >= ncols) {
            return;
        }

        const int64_t ix = (int64_t)rowx*ncols + col;
        x[ix] = __float2half(vals[col] * inv_sum);
    }
}

#define CUDA_SOFT_MAX_BLOCK_SIZE 1024

// nrows_y is Q->ne[2]
// nrows_x is Q->ne[2] * nrows
static void soft_max_f16_cuda_simple(half * x, const half * mask, const float * sinks, const int ncols_x, const int nrows_x,
        const int nrows_y, const float scale, float * store_inv_sum, cudaStream_t stream) {
    int nth = WARP_SIZE;
    while (nth < ncols_x && nth < CUDA_SOFT_MAX_BLOCK_SIZE) nth *= 2;
    const dim3 block_dims(nth,     1, 1);
    const dim3 block_nums(nrows_x, 1, 1);
    const size_t shmem = (GGML_PAD(ncols_x, WARP_SIZE) + WARP_SIZE)*sizeof(float);
    static_assert(CUDA_SOFT_MAX_BLOCK_SIZE == 1024, "These values need to be adjusted.");

    GGML_ASSERT(shmem < ggml_cuda_info().devices[ggml_cuda_get_device()].smpb);

    switch (ncols_x) {
        case 32:
            soft_max_f16_simple<32, 32><<<block_nums, block_dims, shmem, stream>>>(x, mask, sinks, ncols_x, nrows_y, scale, store_inv_sum);
            break;
        case 64:
            soft_max_f16_simple<64, 64><<<block_nums, block_dims, shmem, stream>>>(x, mask, sinks, ncols_x, nrows_y, scale, store_inv_sum);
            break;
        case 128:
            soft_max_f16_simple<128, 128><<<block_nums, block_dims, shmem, stream>>>(x, mask, sinks, ncols_x, nrows_y, scale, store_inv_sum);
            break;
        case 256:
            soft_max_f16_simple<256, 256><<<block_nums, block_dims, shmem, stream>>>(x, mask, sinks, ncols_x, nrows_y, scale, store_inv_sum);
            break;
        case 512:
            soft_max_f16_simple<512, 512><<<block_nums, block_dims, shmem, stream>>>(x, mask, sinks, ncols_x, nrows_y, scale, store_inv_sum);
            break;
        case 1024:
            soft_max_f16_simple<1024, 1024><<<block_nums, block_dims, shmem, stream>>>(x, mask, sinks, ncols_x, nrows_y, scale, store_inv_sum);
            break;
        case 2048:
            soft_max_f16_simple<2048, 1024><<<block_nums, block_dims, shmem, stream>>>(x, mask, sinks, ncols_x, nrows_y, scale, store_inv_sum);
            break;
        case 4096:
            soft_max_f16_simple<4096, 1024><<<block_nums, block_dims, shmem, stream>>>(x, mask, sinks, ncols_x, nrows_y, scale, store_inv_sum);
            break;
        default:
            soft_max_f16_simple<0, 0><<<block_nums, block_dims, shmem, stream>>>(x, mask, sinks, ncols_x, nrows_y, scale, store_inv_sum);
            break;
    }
}

//
// Fused sparse (DSA) decode attention for Q <= 16 tokens.
//
// Replaces k_prepare_mask + gather/dequant + Q convert + KQ GEMM + soft_max + PV GEMM + copy by two kernels:
//   k_dsa_fused_partial: one CTA per (32 selected rows, 16 heads, token). Gathers the 32 rows by index (q8_0 is
//                        dequantized to f16 in shared memory), S = Q*K^T with mma.sync m16n8k16, partial softmax
//                        (max, sum) over the 32 rows, O = P*V with mma.sync (V == K). Writes unnormalized O and (max, sum).
//   k_dsa_fused_combine: merges the partial results of all chunks of a (head, token) together with the sink.
// On by default where supported (dsa_fused_supported). GGML_CUDA_DSA_FUSED=0 uses the original path,
// GGML_CUDA_DSA_FUSED=2 runs both and prints the difference (debug, disable CUDA graphs).
//
static int dsa_fused_mode() {
    static const int mode = [] {
        const char * e = getenv("GGML_CUDA_DSA_FUSED");
        return e ? atoi(e) : 1;
    }();
    return mode;
}

namespace dsa_fused {
constexpr int D     = 512;     // head size (K == V)
constexpr int NH    = 16;      // query heads per CTA (mma M)
constexpr int NR    = 32;      // selected KV rows per CTA
constexpr int NW    = 8;       // warps per CTA
constexpr int NT    = NW*WARP_SIZE;
constexpr int DPAD  = D + 8;   // row stride of Q/K tiles in halves (bank-conflict free fragment loads)
constexpr int RPAD  = NR + 8;  // row stride of the P tile in halves
constexpr int QROW  = 34*QK8_0/2 + 16; // q8_0 raw row stride in bytes: 544 + 16 (16-byte aligned, conflict free)
constexpr int QRAW  = D/QK8_0*sizeof(block_q8_0); // 544 bytes of a q8_0 row
constexpr size_t off_Ks   = size_t(NH*DPAD)*sizeof(half);
constexpr size_t off_Ps   = off_Ks + size_t(NR*DPAD)*sizeof(half);
constexpr size_t off_Ss   = off_Ps + size_t(NH*RPAD)*sizeof(half);
constexpr size_t off_mrow = off_Ss + size_t(2*NH*NR)*sizeof(float);
constexpr size_t off_raw  = off_mrow + size_t(NR)*sizeof(float);
constexpr size_t smem_f16  = off_raw;
constexpr size_t smem_q8_0 = off_raw + size_t(NR*QROW);
constexpr int COMBINE_CG = 4;  // chunk groups per combine block
static_assert(QRAW == 544 && QROW % 16 == 0 && off_raw % 16 == 0, "layout");
static_assert(NR == 4*8 && NW == 8, "KQ: 4 row tiles x 2 halves of D, PV: 8 warps x D/8");
static_assert(NH == 16, "mma M is 16");
}

static __device__ __forceinline__ void dsa_mma_16816(float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= CC_AMPERE
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    GGML_UNUSED(c); GGML_UNUSED(a); GGML_UNUSED(b);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ uint32_t dsa_pack_half2(const half lo, const half hi) {
    half2 h = __halves2half2(lo, hi);
    return *(const uint32_t *)&h;
}

// grid: (n_idx/NR, n_head/NH, n_tokens), block: NT
// Q: f32, element (d, token, head) at Q[d + token*sq1 + head*sq2]
// K: f16 or q8_0 rows of D elements, row stride nbk1 bytes (16-byte aligned); V is the same tensor
// O_part: [token][head][chunk][D] (unnormalized), ML_part: [token][head][chunk] = (max, sum)
// All global loads of a CTA are issued up front (index, Q into registers, K rows via cp.async), so the
// CTA waits for about two memory round trips (index -> K rows) instead of one per loop iteration.
template <bool k_q8_0>
static __global__ void __launch_bounds__(dsa_fused::NT) k_dsa_fused_partial(
        const float * __restrict__ Q, const char * __restrict__ K, const half * __restrict__ mask, const int * __restrict__ idx,
        float * __restrict__ O_part, float2 * __restrict__ ML_part,
        const int n_head, const size_t sq1, const size_t sq2, const size_t nbk1, const size_t sm1, const size_t si1, const float scale) {
    using namespace dsa_fused;
#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= CC_AMPERE
    extern __shared__ __align__(16) char dsa_smem[];
    half  * Qs   = (half  *)(dsa_smem);           // [NH][DPAD]
    half  * Ks   = (half  *)(dsa_smem + off_Ks);  // [NR][DPAD]
    half  * Ps   = (half  *)(dsa_smem + off_Ps);  // [NH][RPAD]
    float * Ss   = (float *)(dsa_smem + off_Ss);  // [2][NH][NR], one per half of D
    float * mrow = (float *)(dsa_smem + off_mrow);// [NR]
    char  * raw  = dsa_smem + off_raw;            // [NR][QROW] q8_0 rows as stored

    const int chunk   = blockIdx.x;
    const int n_chunk = gridDim.x;
    const int h0      = blockIdx.y*NH;
    const int tok     = blockIdx.z;
    const int tid     = threadIdx.x;
    const int lane    = tid % WARP_SIZE;
    const int warp    = tid / WARP_SIZE;
    const int g       = lane >> 2;
    const int t       = lane & 3;

    const int * idx_c = idx + tok*si1 + chunk*NR;

    // 16-byte pieces per K row and per thread
    constexpr int CPR = k_q8_0 ? QRAW/16 : D*int(sizeof(half))/16;
    constexpr int NCP = (NR*CPR + NT - 1)/NT;
    int kr[NCP];
#pragma unroll
    for (int j = 0; j < NCP; ++j) {
        const int u = tid + j*NT;
        kr[j] = u < NR*CPR ? idx_c[u / CPR] : 0;
    }

    constexpr int NQ = NH*D/4/NT;
    static_assert(NQ*NT == NH*D/4, "Q tile");
    float4 qv[NQ];
#pragma unroll
    for (int j = 0; j < NQ; ++j) {
        const int i  = tid + j*NT;
        const int h  = i / (D/4);
        const int d4 = i % (D/4);
        qv[j] = *(const float4 *)(Q + tok*sq1 + (h0 + h)*sq2 + 4*d4);
    }

#pragma unroll
    for (int j = 0; j < NCP; ++j) {
        const int u = tid + j*NT;
        if (u < NR*CPR) {
            const int r = u / CPR;
            const int c = u % CPR;
            const char * src = K + size_t(max(kr[j], 0))*nbk1 + 16*c;
            char * dstp = k_q8_0 ? raw + r*QROW + 16*c : (char *)(Ks + r*DPAD) + 16*c;
            cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(dstp), src);
        }
    }

    if (tid < NR) {
        const int ii = idx_c[tid];
        mrow[tid] = ii >= 0 ? __half2float(mask[tok*sm1 + ii]) : -INFINITY;
    }

#pragma unroll
    for (int j = 0; j < NQ; ++j) {
        const int i  = tid + j*NT;
        const int h  = i / (D/4);
        const int d4 = i % (D/4);
        half2 * qd = (half2 *)(Qs + h*DPAD + 4*d4);
        qd[0] = __floats2half2_rn(qv[j].x, qv[j].y);
        qd[1] = __floats2half2_rn(qv[j].z, qv[j].w);
    }

    cp_async_wait_all();
    __syncthreads();

    if constexpr (k_q8_0) {
        constexpr int nblk = D/QK8_0;
        static_assert((NR*nblk*4) % NT == 0, "dequant units");
#pragma unroll
        for (int j = 0; j < NR*nblk*4/NT; ++j) {
            const int u = tid + j*NT;
            const int q = u % 4;
            const int b = (u / 4) % nblk;
            const int r = u / (4*nblk);
            const char * blk = raw + r*QROW + b*int(sizeof(block_q8_0));
            const float d = __half2float(*(const half *)blk);
            const uint16_t * qs = (const uint16_t *)(blk + sizeof(half) + 8*q);
            uint32_t out[4];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint16_t w = qs[l];
                half2 hv = __floats2half2_rn(d*(float)(int8_t)(w & 0xff), d*(float)(int8_t)(w >> 8));
                out[l] = *(const uint32_t *)&hv;
            }
            *(uint4 *)(Ks + r*DPAD + QK8_0*b + 8*q) = make_uint4(out[0], out[1], out[2], out[3]);
        }
        __syncthreads();
    }

    // S = Q*K^T: warp w computes row tile w%4 (8 rows) over half w/4 of D, for all NH heads
    {
        const int tile  = warp & 3;
        const int dhalf = warp >> 2;
        float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const half * kb = Ks + (8*tile + g)*DPAD + dhalf*(D/2) + 2*t;
        const half * qa = Qs + g*DPAD + dhalf*(D/2) + 2*t;
#pragma unroll 8
        for (int k0 = 0; k0 < D/2; k0 += 16) {
            uint32_t a[4], b[2];
            a[0] = *(const uint32_t *)(qa + k0);
            a[1] = *(const uint32_t *)(qa + 8*DPAD + k0);
            a[2] = *(const uint32_t *)(qa + k0 + 8);
            a[3] = *(const uint32_t *)(qa + 8*DPAD + k0 + 8);
            b[0] = *(const uint32_t *)(kb + k0);
            b[1] = *(const uint32_t *)(kb + k0 + 8);
            dsa_mma_16816(c, a, b);
        }
        float * S = Ss + dhalf*NH*NR;
        const int r0 = 8*tile + 2*t;
        S[ g     *NR + r0    ] = c[0];
        S[ g     *NR + r0 + 1] = c[1];
        S[(g + 8)*NR + r0    ] = c[2];
        S[(g + 8)*NR + r0 + 1] = c[3];
    }
    __syncthreads();

    // partial softmax over the NR rows of this chunk: warp w handles heads w*NH/NW.., lane = row
#pragma unroll
    for (int hh = 0; hh < NH/NW; ++hh) {
        const int h = warp*(NH/NW) + hh;
        const float s = (Ss[h*NR + lane] + Ss[NH*NR + h*NR + lane])*scale + mrow[lane];
        const float m = warp_reduce_max(s);
        const float p = s == -INFINITY ? 0.0f : expf(s - m);
        const float l = warp_reduce_sum(p);
        Ps[h*RPAD + lane] = __float2half(p);
        if (lane == 0) {
            ML_part[(size_t(tok)*n_head + h0 + h)*n_chunk + chunk] = make_float2(m, l);
        }
    }
    __syncthreads();

    // O = P*V (V == K): warp w computes d in [w*D/NW, (w+1)*D/NW)
    {
        constexpr int ntile = D/NW/8;
        float acc[ntile][4];
#pragma unroll
        for (int j = 0; j < ntile; ++j) {
            acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
        }
#pragma unroll
        for (int k0 = 0; k0 < NR; k0 += 16) {
            uint32_t a[4];
            const half * pa = Ps + g*RPAD + k0 + 2*t;
            a[0] = *(const uint32_t *)(pa);
            a[1] = *(const uint32_t *)(pa + 8*RPAD);
            a[2] = *(const uint32_t *)(pa + 8);
            a[3] = *(const uint32_t *)(pa + 8*RPAD + 8);
            const half * vb = Ks + (k0 + 2*t)*DPAD + warp*(D/NW) + g;
#pragma unroll
            for (int j = 0; j < ntile; ++j) {
                uint32_t b[2];
                b[0] = dsa_pack_half2(vb[8*j], vb[8*j +     DPAD]);
                b[1] = dsa_pack_half2(vb[8*j + 8*DPAD], vb[8*j + 9*DPAD]);
                dsa_mma_16816(acc[j], a, b);
            }
        }
        float * o0 = O_part + ((size_t(tok)*n_head + h0 + g    )*n_chunk + chunk)*D + warp*(D/NW) + 2*t;
        float * o1 = O_part + ((size_t(tok)*n_head + h0 + g + 8)*n_chunk + chunk)*D + warp*(D/NW) + 2*t;
#pragma unroll
        for (int j = 0; j < ntile; ++j) {
            *(float2 *)(o0 + 8*j) = make_float2(acc[j][0], acc[j][1]);
            *(float2 *)(o1 + 8*j) = make_float2(acc[j][2], acc[j][3]);
        }
    }
#else
    GGML_UNUSED(Q); GGML_UNUSED(K); GGML_UNUSED(mask); GGML_UNUSED(idx); GGML_UNUSED(O_part); GGML_UNUSED(ML_part);
    GGML_UNUSED(n_head); GGML_UNUSED(sq1); GGML_UNUSED(sq2); GGML_UNUSED(nbk1); GGML_UNUSED(sm1); GGML_UNUSED(si1); GGML_UNUSED(scale);
    NO_DEVICE_CODE;
#endif
}

// grid: (n_head, n_tokens), block: D/4 x COMBINE_CG threads, dynamic shared memory: n_chunk float2
// Thread (dl, cg) sums the chunks cg, cg + COMBINE_CG, ... for d = 4*dl..4*dl+3; the loads of up to 8 chunks are in flight at once.
static __global__ void __launch_bounds__(dsa_fused::D/4*dsa_fused::COMBINE_CG) k_dsa_fused_combine(
        const float * __restrict__ O_part, const float2 * __restrict__ ML_part,
        const float * __restrict__ sinks, float * __restrict__ dst, const int n_head, const int n_chunk,
        const size_t sd1, const size_t sd2) {
    constexpr int D  = dsa_fused::D;
    constexpr int CG = dsa_fused::COMBINE_CG;
    constexpr int ND = D/4;
    constexpr int U  = 8;
    extern __shared__ float2 s_ml[];
    __shared__ float4 s_acc[CG][ND];
    __shared__ float  s_L[CG];

    const int h   = blockIdx.x;
    const int tok = blockIdx.y;
    const int dl  = threadIdx.x % ND;
    const int cg  = threadIdx.x / ND;

    const float2 * ml = ML_part + (size_t(tok)*n_head + h)*n_chunk;
    for (int c = threadIdx.x; c < n_chunk; c += blockDim.x) {
        s_ml[c] = ml[c];
    }
    const float * op = O_part + (size_t(tok)*n_head + h)*n_chunk*D + 4*dl;
    float4 o[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const int c = cg + u*CG;
        o[u] = c < n_chunk ? *(const float4 *)(op + size_t(c)*D) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    __syncthreads();

    float M = sinks ? sinks[h] : -INFINITY;
    for (int c = 0; c < n_chunk; ++c) {
        M = fmaxf(M, s_ml[c].x);
    }

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float L = 0.0f;
    for (int c0 = cg; c0 < n_chunk; c0 += CG*U) {
        if (c0 != cg) {
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int c = c0 + u*CG;
                o[u] = c < n_chunk ? *(const float4 *)(op + size_t(c)*D) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int c = c0 + u*CG;
            if (c < n_chunk) {
                const float2 v = s_ml[c];
                const float f = v.x == -INFINITY ? 0.0f : expf(v.x - M);
                L += f*v.y;
                acc.x += f*o[u].x; acc.y += f*o[u].y; acc.z += f*o[u].z; acc.w += f*o[u].w;
            }
        }
    }
    s_acc[cg][dl] = acc;
    if (dl == 0) s_L[cg] = L;
    __syncthreads();
    if (cg == 0) {
        L = s_L[0];
#pragma unroll
        for (int j = 1; j < CG; ++j) {
            const float4 a = s_acc[j][dl];
            acc.x += a.x; acc.y += a.y; acc.z += a.z; acc.w += a.w;
            L += s_L[j];
        }
        if (sinks && M > -INFINITY) L += expf(sinks[h] - M);
        const float inv = L > 0.0f ? 1.0f/L : 0.0f;
        *(float4 *)(dst + tok*sd2 + h*sd1 + 4*dl) = make_float4(acc.x*inv, acc.y*inv, acc.z*inv, acc.w*inv);
    }
}

// debug (GGML_CUDA_DSA_FUSED=2): compare the fused result with the original one
static __device__ unsigned int dsa_fused_check_calls = 0;
static __device__ unsigned int dsa_fused_check_bad   = 0;
static __global__ void k_dsa_fused_compare(const float * __restrict__ a, const float * __restrict__ b, const int n) {
    __shared__ float s_diff[32], s_ref[32];
    float diff = 0.0f, ref = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float d = fabsf(a[i] - b[i]);
        diff = d == d ? fmaxf(diff, d) : INFINITY;
        ref  = fmaxf(ref, fabsf(b[i]));
    }
    diff = warp_reduce_max(diff);
    ref  = warp_reduce_max(ref);
    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    if (lane == 0) { s_diff[warp] = diff; s_ref[warp] = ref; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < int(blockDim.x/WARP_SIZE); ++w) { diff = fmaxf(diff, s_diff[w]); ref = fmaxf(ref, s_ref[w]); }
        const unsigned int call = atomicAdd(&dsa_fused_check_calls, 1u);
        const bool bad = !(diff <= 2e-2f*fmaxf(ref, 1e-3f));
        if (bad) {
            const unsigned int nbad = atomicAdd(&dsa_fused_check_bad, 1u);
            if (nbad < 50) printf("GGML_CUDA_DSA_FUSED=2 MISMATCH call %u: max|diff| = %g, max|ref| = %g, n = %d\n", call, diff, ref, n);
        } else if (call < 4 || call % 4096 == 0) {
            printf("GGML_CUDA_DSA_FUSED=2 ok call %u: max|diff| = %g, max|ref| = %g, n = %d\n", call, diff, ref, n);
        }
    }
}

static bool dsa_fused_supported(const ggml_tensor * Q, const ggml_tensor * K, const ggml_tensor * V, const ggml_tensor * mask,
        const ggml_tensor * indexer, const ggml_tensor * dst) {
    using namespace dsa_fused;
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!cp_async_available(cc)) return false; // mma.sync m16n8k16 needs Ampere or newer
    if (Q->ne[1] > 16 || Q->ne[0] != D || K->ne[0] != D || V->ne[0] != D) return false;
    if (V->data != K->data || V->type != K->type || V->nb[1] != K->nb[1]) return false;
    if (K->type != GGML_TYPE_F16 && K->type != GGML_TYPE_Q8_0) return false;
    if (Q->ne[2] % NH != 0 || indexer->ne[0] % NR != 0 || indexer->type != GGML_TYPE_I32) return false;
    if (Q->nb[0] != sizeof(float) || Q->nb[1] % 16 != 0 || Q->nb[2] % 16 != 0 || (uintptr_t)Q->data % 16 != 0) return false;
    if (K->nb[1] % 16 != 0 || (uintptr_t)K->data % 16 != 0) return false; // cp.async of 16-byte pieces
    if (mask->nb[0] != sizeof(half) || mask->ne[1] < Q->ne[1]) return false;
    if (dst->type != GGML_TYPE_F32 || dst->ne[0] != D || dst->ne[1] != Q->ne[2] || dst->ne[2] != Q->ne[1]) return false;
    if (dst->nb[0] != sizeof(float) || dst->nb[1] % 16 != 0 || dst->nb[2] % 16 != 0 || (uintptr_t)dst->data % 16 != 0) return false;
    return true;
}

static void dsa_fused_launch(ggml_backend_cuda_context & ctx, const ggml_tensor * Q, const ggml_tensor * K, const ggml_tensor * mask,
        const ggml_tensor * sink, const ggml_tensor * indexer, const ggml_tensor * dst, float * out, const float scale) {
    using namespace dsa_fused;
    const int n_tok   = Q->ne[1];
    const int n_head  = Q->ne[2];
    const int n_chunk = indexer->ne[0]/NR;
    ggml_cuda_pool_alloc<float>  O_part(ctx.pool(), size_t(n_tok)*n_head*n_chunk*D);
    ggml_cuda_pool_alloc<float2> ML_part(ctx.pool(), size_t(n_tok)*n_head*n_chunk);

    const dim3 grid(n_chunk, n_head/NH, n_tok);
    const dim3 block(NT, 1, 1);
    const size_t sq1 = Q->nb[1]/sizeof(float), sq2 = Q->nb[2]/sizeof(float);
    const size_t sm1 = mask->nb[1]/sizeof(half), si1 = indexer->nb[1]/sizeof(int);
    if (K->type == GGML_TYPE_Q8_0) {
        CUDA_SET_SHARED_MEMORY_LIMIT((k_dsa_fused_partial<true>), smem_q8_0);
        k_dsa_fused_partial<true><<<grid, block, smem_q8_0, ctx.stream()>>>((const float *)Q->data, (const char *)K->data,
                (const half *)mask->data, (const int *)indexer->data, O_part.get(), ML_part.get(), n_head, sq1, sq2, K->nb[1], sm1, si1, scale);
    } else {
        CUDA_SET_SHARED_MEMORY_LIMIT((k_dsa_fused_partial<false>), smem_f16);
        k_dsa_fused_partial<false><<<grid, block, smem_f16, ctx.stream()>>>((const float *)Q->data, (const char *)K->data,
                (const half *)mask->data, (const int *)indexer->data, O_part.get(), ML_part.get(), n_head, sq1, sq2, K->nb[1], sm1, si1, scale);
    }
    CUDA_CHECK(cudaGetLastError());

    k_dsa_fused_combine<<<dim3(n_head, n_tok, 1), D/4*COMBINE_CG, n_chunk*sizeof(float2), ctx.stream()>>>(O_part.get(), ML_part.get(),
            sink ? (const float *)sink->data : nullptr, out, n_head, n_chunk, dst->nb[1]/sizeof(float), dst->nb[2]/sizeof(float));
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_dsa_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!dst) return false;

    constexpr int k_max_rows = 32;

    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * sink = dst->src[4];
    const ggml_tensor * indexer = dst->src[5];

    if (!Q || !K || !V || !mask || !indexer) return false;

    if (indexer->ne[0] % 256 != 0) return false; // laziness to add checks and handle tails in case of not multiple of 256
                                                 // But are there DSA variants where top_k is not a multiple of 256?
    //if (K->ne[1] < 4*indexer->ne[0]) return false; // for efficiency
    if (Q->ne[1] <= 16) {
        if (indexer->ne[0] >= K->ne[1]) return false;
    } else {
        if (K->ne[1] < 4*indexer->ne[0]) return false; // for efficiency
    }
    if (K->ne[2] > 1 || K->ne[3] > 1 || mask->ne[2] > 1 || mask->ne[3] > 1 || Q->ne[3] > 1) return false;
    if ((K->type != GGML_TYPE_F16 && K->type != GGML_TYPE_Q8_0) ||
        (V->type != GGML_TYPE_F16 && V->type != GGML_TYPE_Q8_0) || mask->type != GGML_TYPE_F16 || Q->type != GGML_TYPE_F32) return false;
    if (K->ne[0] != Q->ne[0]) return false;

    //printf("%s(%s)\n", __func__, dst->name);

    float scale;
    memcpy(&scale, dst->op_params, sizeof(float));

    ggml_cuda_pool_alloc<float> fused_check(ctx.pool());
    if (dsa_fused_mode() > 0 && dsa_fused_supported(Q, K, V, mask, indexer, dst)) {
        if (dsa_fused_mode() != 2) {
            dsa_fused_launch(ctx, Q, K, mask, sink, indexer, dst, (float *)dst->data, scale);
            return true;
        }
        // debug: the fused result goes to a scratch buffer with the strides of dst, the original path to dst
        fused_check.alloc(ggml_nbytes(dst)/sizeof(float));
        dsa_fused_launch(ctx, Q, K, mask, sink, indexer, dst, fused_check.get(), scale);
    }

    const half alpha = 1.0f;
    const half beta  = 0.0f;
    float alpha_32 = 1.0f, beta_32 = 0.0f;

    int max_rows = std::min<int>(Q->ne[1], k_max_rows);
    bool is_k_view = v_is_k_view(K, V);
    auto mask_size = indexer->ne[0]*Q->ne[1]; // mask is relatively small, so we can do it once for the whole calculation
    auto k_cache_size = indexer->ne[0]*K->ne[0]*max_rows;
    auto v_cache_size = indexer->ne[0]*V->ne[0]*max_rows;
    auto q_size = Q->ne[0]*Q->ne[2]*max_rows;
    auto kq_size = indexer->ne[0]*Q->ne[2]*max_rows;
    auto kqv_size = V->ne[0]*Q->ne[2]*max_rows;
    ggml_cuda_pool_alloc<half> q16(ctx.pool(), q_size);
    ggml_cuda_pool_alloc<half> kq16(ctx.pool(), kq_size);
    ggml_cuda_pool_alloc<float> kqv32(ctx.pool(), kqv_size);
    ggml_cuda_pool_alloc<half> mask16(ctx.pool(), mask_size);
    ggml_cuda_pool_alloc<half> k16(ctx.pool(), k_cache_size);
    ggml_cuda_pool_alloc<float> inv_sum(ctx.pool(), max_rows*Q->ne[2]);
    ggml_cuda_pool_alloc<half> v16(ctx.pool());
    size_t v_offset = 0;
    if (is_k_view) {
        // Using /sizeof(half) is only correct for f16 K/V, for a quantized cache(i.e. q8_0) it yields the wrong column
        const size_t v_byte_off = (const char *)V->data - (const char *)K->data;
        v_offset = v_byte_off / ggml_type_size(K->type) * ggml_blck_size(K->type);
    } else {
        v16.alloc(v_cache_size);
    }
    auto stride_idx = indexer->nb[1]/sizeof(int);
    {
        dim3 grid(Q->ne[1], indexer->ne[0]/256, 1);
        k_prepare_mask<<<grid, 256, 0, ctx.stream()>>>(indexer->ne[0], (const int * )indexer->data,
                (const half *)mask->data, mask16.get(), stride_idx, mask->nb[1]/sizeof(half));
    }

    int nstep = (Q->ne[1] + max_rows - 1)/max_rows;

    for (int istep = 0; istep < nstep; ++istep) {
        int first = istep*max_rows;
        int last  = std::min<int>(first + max_rows, Q->ne[1]);
        int nrows = last - first;
        {
            dim3 grid(indexer->ne[0], nrows, 1);
            if (K->type == GGML_TYPE_F16) {
                k_prepare_one_batch_kv<<<grid, 256, 0, ctx.stream()>>>(K->ne[0], indexer->ne[0],
                        (const int *)indexer->data + stride_idx*first,
                        (const char *)K->data, k16.get(), K->nb[1], stride_idx);
            } else {
                k_prepare_one_batch_kv_q8_0<<<grid, 256, 0, ctx.stream()>>>(K->ne[0], indexer->ne[0],
                        (const int *)indexer->data + stride_idx*first,
                        (const char *)K->data, k16.get(), K->nb[1], stride_idx);
            }
            if (!is_k_view) {
                if (V->type == GGML_TYPE_F16) {
                    k_prepare_one_batch_kv<<<grid, 256, 0, ctx.stream()>>>(V->ne[0], indexer->ne[0],
                            (const int *)indexer->data + stride_idx*first,
                            (const char *)V->data, v16.get(), V->nb[1], stride_idx);
                } else {
                    k_prepare_one_batch_kv_q8_0<<<grid, 256, 0, ctx.stream()>>>(V->ne[0], indexer->ne[0],
                            (const int *)indexer->data + stride_idx*first,
                            (const char *)V->data, v16.get(), V->nb[1], stride_idx);
                }
            }
        }
        {
            int nblock = (Q->ne[0] + 255)/256;
            dim3 grid(nblock, nrows, Q->ne[2]);
            k_prepare_one_batch_q<<<grid, 256, 0, ctx.stream()>>>(Q->ne[0], Q->ne[2],
                    Q->nb[1]/sizeof(float), Q->nb[2]/sizeof(float),
                    (const float *)((const char *)Q->data + first*Q->nb[1]), q16.get());
        }

        ctx.cublas_handle(ctx.device, ctx.stream());
        CUBLAS_CHECK(cublasHgemmStridedBatched(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N,
                    indexer->ne[0], Q->ne[2], Q->ne[0],
                    &alpha, k16.get(), K->ne[0], K->ne[0]*indexer->ne[0],
                    q16.get(), Q->ne[0], Q->ne[0]*Q->ne[2],
                    &beta, kq16.get(), indexer->ne[0], indexer->ne[0]*Q->ne[2], nrows));

        soft_max_f16_cuda_simple(kq16.get(), mask16.get() + first*indexer->ne[0],
                sink ? (const float *)sink->data : nullptr,
                indexer->ne[0], Q->ne[2]*nrows,
                Q->ne[2], scale, inv_sum.get(), ctx.stream());
        CUDA_CHECK(cudaGetLastError());

        if (is_k_view) {
            CUBLAS_CHECK(cublasGemmStridedBatchedEx(ctx.cublas_handle(), CUBLAS_OP_N, CUBLAS_OP_N,
                        V->ne[0], Q->ne[2], indexer->ne[0],
                        &alpha_32, k16.get() + v_offset, CUDA_R_16F, K->ne[0], K->ne[0]*indexer->ne[0],
                        kq16.get(),                      CUDA_R_16F, indexer->ne[0], indexer->ne[0]*Q->ne[2],
                        &beta_32, kqv32.get(),           CUDA_R_32F, V->ne[0], V->ne[0]*Q->ne[2], nrows,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        } else {
            CUBLAS_CHECK(cublasGemmStridedBatchedEx(ctx.cublas_handle(), CUBLAS_OP_N, CUBLAS_OP_N,
                        V->ne[0], Q->ne[2], indexer->ne[0],
                        &alpha_32, v16.get(),  CUDA_R_16F, V->ne[0], V->ne[0]*indexer->ne[0],
                        kq16.get(),            CUDA_R_16F, indexer->ne[0], indexer->ne[0]*Q->ne[2],
                        &beta_32, kqv32.get(), CUDA_R_32F, V->ne[0], V->ne[0]*Q->ne[2], nrows,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }

        {
            int nelem = V->ne[0]*Q->ne[2]*nrows;
            int nblock = (nelem + 255)/256;
            k_copy_dst<<<nblock, 256, 0, ctx.stream()>>>(nelem, dst->ne[0], kqv32.get(), inv_sum.get(),
                    (float *)((char *)dst->data + dst->nb[2]*first));

        }

    }

    if (fused_check.get()) {
        k_dsa_fused_compare<<<1, 1024, 0, ctx.stream()>>>(fused_check.get(), (const float *)dst->data, int(ggml_nbytes(dst)/sizeof(float)));
        CUDA_CHECK(cudaGetLastError());
    }

    return true;
}
