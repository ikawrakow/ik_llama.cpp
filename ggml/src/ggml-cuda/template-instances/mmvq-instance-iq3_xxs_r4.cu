#include "../iqk_mmvq_templates.cuh"

// IQ3_XXS_R4 (see repack_iq3_xxs): per block of 32 (ib) and row r
//   qs[32*ib + 8*r + i] grid index i (4 values), sas word 4*ib + r: bytes = (sign code << 1) | scale bit
__device__ __forceinline__ void vec_dot_iq3_xxs_r4_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs, float * result) {

    const block_iq3_xxs_r4 * bq3 = (const block_iq3_xxs_r4 *)vbq + kbx;

    const int ib16 = iqs/2;
    const int ib32 = ib16/2;
    const int h    = ib16%2;    // grids 4*h ... 4*h+3

    const float d8 = __low2float(bq8_1[ib32].ds);
    const int * q8 = (const int *)bq8_1[ib32].qs + 4*h;

    const uint32_t * qs32  = (const uint32_t *)bq3->qs  + 8*ib32 + h;
    const uint32_t * sas32 = (const uint32_t *)bq3->sas + 4*ib32;

#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const uint32_t q   = qs32[2*r];
        const uint32_t sas = sas32[r];
        const uint32_t a   = sas & 0xfefefefe;
        const uint32_t sg  = (a ^ (a >> 1)) >> 16*h;
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int grid  = iq3xxs_grid[(q >> 8*i) & 0xff];
            const int signs = __vcmpne4((((sg >> 4*i) & 0xf) * 0x00204081) & 0x01010101, 0x00000000);
            sumi = ggml_cuda_dp4a(__vsub4(grid ^ signs, signs), q8[i], sumi);
        }
        const int ls = (sas & 1) | ((sas >> 7) & 2) | ((sas >> 14) & 4) | ((sas >> 21) & 8);
        result[r] += 0.25f * __half2float(bq3->d[r]) * d8 * (2*ls + 1) * sumi;
    }
}

void mul_mat_vec_iq3_xxs_r4_q8_1_cuda(const mmvq_args & args, cudaStream_t stream) {
    iqk_mul_mat_vec_q_cuda<GGML_TYPE_IQ3_XXS_R4, 2, vec_dot_iq3_xxs_r4_q8_1, 4>(args, stream);
}
