#include "../iqk_mmvq_templates.cuh"

// IQ3_S_R4: 4 rows interleaved per super-block (see repack_iq3_s in iqk_quantize.cpp)
//   qs   : grid index n (0..7) of block ib32, row r  -> qs[32*ib32 + 8*(n%4) + 4*(n/4) + r]
//   qh   : qh[4*ib32 + r], bit n = high bit of grid index n
//   signs: signs[16*ib32 + 4*r + j], bit n = sign of value 4*n + j
//   scales: nibble of scales[l%16] >> 4*(l/16), l = 4*ib32 + r
__device__ __forceinline__ void vec_dot_iq3_s_r4_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs, float * result) {

    const block_iq3_s_r4 * bq3 = (const block_iq3_s_r4 *)vbq + kbx;

    const int ib16 = iqs/2;     // 0...15
    const int ib32 = ib16/2;    // 0...7
    const int h    = ib16%2;    // 16-column half -> grid points 4*h...4*h+3

    const float d8 = __low2float(bq8_1[ib32].ds);
    const int * q8 = (const int *)bq8_1[ib32].qs + 4*h;

    const uint32_t * qs32 = (const uint32_t *)bq3->qs + 8*ib32 + h;
    const uint32_t   qh32 = ((const uint32_t *)bq3->qh)[ib32] >> 4*h;
    const uint32_t * sg32 = (const uint32_t *)bq3->signs + 4*ib32;
    const uint32_t   sc32 = (((const uint32_t *)bq3->scales)[ib32%4] >> 4*(ib32/4)) & 0x0f0f0f0f;

    uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = qs32[2*i];

#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const uint32_t qh = qh32 >> 8*r;
        const uint32_t sg = sg32[r] >> 4*h;
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int grid  = iq3s_grid[((w[i] >> 8*r) & 0xff) | (((qh >> i) & 1) << 8)];
            const int signs = __vcmpne4((sg >> i) & 0x01010101, 0x00000000);
            sumi = ggml_cuda_dp4a(__vsub4(grid ^ signs, signs), q8[i], sumi);
        }
        const int ls = 1 + 2*((sc32 >> 8*r) & 0xf);
        result[r] += __half2float(bq3->d[r]) * d8 * ls * sumi;
    }
}

void mul_mat_vec_iq3_s_r4_q8_1_cuda(const mmvq_args & args, cudaStream_t stream) {
    iqk_mul_mat_vec_q_cuda<GGML_TYPE_IQ3_S_R4, 2, vec_dot_iq3_s_r4_q8_1, 4>(args, stream);
}
