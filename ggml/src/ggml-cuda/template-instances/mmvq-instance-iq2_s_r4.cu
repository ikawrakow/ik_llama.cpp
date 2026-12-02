#include "../iqk_mmvq_templates.cuh"

// IQ2_S_R4 (see repack_iq2_s): per block of 32 (ib) and row r
//   qs[16*ib + 4*r + i], signs[16*ib + 4*r + i] (grid i = 8 values), qh[4*ib + r] (2 bits per grid), scales[4*ib + r]
__device__ __forceinline__ void vec_dot_iq2_s_r4_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs, float * result) {

    const block_iq2_s_r4 * bq2 = (const block_iq2_s_r4 *)vbq + kbx;

    const int ib16 = iqs/2;
    const int ib32 = ib16/2;
    const int h    = ib16%2;    // grids 2*h, 2*h+1

    const float d8 = __low2float(bq8_1[ib32].ds);
    const int * q8 = (const int *)bq8_1[ib32].qs + 4*h;

    const uint32_t * qs32 = (const uint32_t *)bq2->qs    + 4*ib32;
    const uint32_t * sg32 = (const uint32_t *)bq2->signs + 4*ib32;
    const uint32_t   qh32 = ((const uint32_t *)bq2->qh)[ib32];
    const uint32_t   sc32 = ((const uint32_t *)bq2->scales)[ib32];

#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const uint32_t q  = qs32[r] >> 16*h;
        const uint32_t s  = sg32[r] >> 16*h;
        const uint32_t qh = (qh32 >> 8*r) >> 4*h;
        int sumi = 0;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int * grid = (const int *)(iq2s_grid + (((q >> 8*k) & 0xff) | (((qh >> 2*k) & 3) << 8)));
            const uint32_t sb = (s >> 8*k) & 0xff;
            const int s0 = __vcmpne4((((sb >> 0) & 0xf) * 0x00204081) & 0x01010101, 0x00000000);
            const int s1 = __vcmpne4((((sb >> 4) & 0xf) * 0x00204081) & 0x01010101, 0x00000000);
            sumi = ggml_cuda_dp4a(__vsub4(grid[0] ^ s0, s0), q8[2*k+0], sumi);
            sumi = ggml_cuda_dp4a(__vsub4(grid[1] ^ s1, s1), q8[2*k+1], sumi);
        }
        const int ls = 2*((sc32 >> (8*r + 4*h)) & 0xf) + 1;
        result[r] += 0.125f * __half2float(bq2->d[r]) * d8 * ls * sumi;
    }
}

void mul_mat_vec_iq2_s_r4_q8_1_cuda(const mmvq_args & args, cudaStream_t stream) {
    iqk_mul_mat_vec_q_cuda<GGML_TYPE_IQ2_S_R4, 2, vec_dot_iq2_s_r4_q8_1, 4>(args, stream);
}
