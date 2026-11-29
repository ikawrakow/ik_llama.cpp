#include "../iqk_mmvq_templates.cuh"

static __device__ __forceinline__ int q5_k_r4_nibble(const block_q5_k_r4 * bxi, int ir, int col) {
    const int ib = col >> 5;
    const int u  = col & 15;        // position within the repeating 16-element pattern
    const int q2 = u >> 2;          // 0...3 sub-segment
    // cumulative segment offsets: 0, +28, -8, +20, plus 16 for the second half
    const int pos = 64*ib + 4*ir + u + (col & 16) + 28*(q2 >= 1) - 36*(q2 >= 2) + 28*(q2 >= 3);
    const int g   = (col & 31) >> 2;
    // bit = [0,2,1,3,4,6,5,7][g] as pure bit math: 4*(g&4) + swap of the low two bits
    const int bit = (g & 4) + ((g & 1) << 1) + ((g >> 1) & 1);
    const int lo  = (bxi->qs[pos] >> (4*((col >> 3) & 1))) & 0x0F;
    const int hi  = (bxi->qh[16*ib + 4*ir + (col & 3)] >> bit) & 0x01;
    return lo | (hi << 4);
}

__device__ __forceinline__ void vec_dot_q5_k_r4_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs, float * result) {

    const block_q5_k_r4 * bq5 = (const block_q5_k_r4 *)vbq + kbx;

    const int ib16 = iqs/2;
    const int ib32 = ib16/2;
    const int is   = ib16%2;

    const float d8 = __low2float(bq8_1[ib32].ds);
    const int * q8 = (const int *)bq8_1[ib32].qs + 4*is;

    // sum of the 16 window q8 values is invariant over the k loop - compute it once
    const int sum8 = ggml_cuda_dp4a(0x01010101, q8[0],
            ggml_cuda_dp4a(0x01010101, q8[1], ggml_cuda_dp4a(0x01010101, q8[2], ggml_cuda_dp4a(0x01010101, q8[3], 0))));

    for (int k = 0; k < 4; ++k) {
        const int is_scale = 4*ib32 + k;
        const int sc = ((bq5->scales_l[is_scale] & 0x0F) | ((bq5->scales_h[is_scale%16] >> 4*(is_scale/16)) & 0x03) << 4);
        const int mn = ((bq5->scales_l[is_scale] >>   4) | ((bq5->scales_h[is_scale%16] >> 4*(is_scale/16)) & 0x0C) << 2);

        int sumi = 0;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            int v = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = 32*ib32 + 16*is + 4*m + j;
                v |= q5_k_r4_nibble(bq5, k, col) << (8*j);
            }
            sumi = ggml_cuda_dp4a(v, q8[m], sumi);
        }

        result[k] += __half2float(bq5->d[k]) * d8 * sc * sumi
                   - __half2float(bq5->d[k+4]) * d8 * mn * float(sum8);
    }
}

void mul_mat_vec_q5_k_r4_q8_1_cuda(const mmvq_args & args, cudaStream_t stream) {
    iqk_mul_mat_vec_q_cuda<GGML_TYPE_Q5_K_R4, 2, vec_dot_q5_k_r4_q8_1, 4>(args, stream);
}