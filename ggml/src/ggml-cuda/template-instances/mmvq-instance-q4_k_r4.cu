#include "../iqk_mmvq_templates.cuh"

static __device__ __forceinline__ int q4_k_r4_nibble(const block_q4_k_r4 * bxi, int ir, int col) {
    const int ib = col >> 5;
    const int u  = col & 15;        // position within the repeating 16-element pattern
    const int q2 = u >> 2;          // 0...3 sub-segment
    // cumulative segment offsets: 0, +28, -8, +20, plus 16 for the second half
    const int pos = 64*ib + 4*ir + u + (col & 16) + 28*(q2 >= 1) - 36*(q2 >= 2) + 28*(q2 >= 3);
    return (bxi->qs[pos] >> (4*((col >> 3) & 1))) & 0x0F;
}

__device__ __forceinline__ void vec_dot_q4_k_r4_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs, float * result) {

    const block_q4_k_r4 * bq4 = (const block_q4_k_r4 *)vbq + kbx;

    // iqs is 0...30 in steps of 2 -> ib16 = iqs/2 is 0...15
    const int ib16 = iqs/2;
    const int ib32 = ib16/2;   // 0...7  -> 32-column block
    const int is   = ib16%2;   // 0...1  -> 16-column half

    const float d8 = __low2float(bq8_1[ib32].ds);
    const int * q8 = (const int *)bq8_1[ib32].qs + 4*is;

    // sum of the 16 window q8 values is invariant over the k loop - compute it once
    const int sum8 = ggml_cuda_dp4a(0x01010101, q8[0],
            ggml_cuda_dp4a(0x01010101, q8[1], ggml_cuda_dp4a(0x01010101, q8[2], ggml_cuda_dp4a(0x01010101, q8[3], 0))));

    for (int k = 0; k < 4; ++k) {
        const int is_scale = 4*ib32 + k;
        const int sc = ((bq4->scales_l[is_scale] & 0x0F) | ((bq4->scales_h[is_scale%16] >> 4*(is_scale/16)) & 0x03) << 4);
        const int mn = ((bq4->scales_l[is_scale] >>   4) | ((bq4->scales_h[is_scale%16] >> 4*(is_scale/16)) & 0x0C) << 2);

        int sumi = 0;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            int v = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = 32*ib32 + 16*is + 4*m + j;
                v |= q4_k_r4_nibble(bq4, k, col) << (8*j);
            }
            sumi = ggml_cuda_dp4a(v, q8[m], sumi);
        }

        result[k] += __half2float(bq4->d[k]) * d8 * sc * sumi
                   - __half2float(bq4->d[k+4]) * d8 * mn * float(sum8);
    }
}

void mul_mat_vec_q4_k_r4_q8_1_cuda(const mmvq_args & args, cudaStream_t stream) {
    iqk_mul_mat_vec_q_cuda<GGML_TYPE_Q4_K_R4, 2, vec_dot_q4_k_r4_q8_1, 4>(args, stream);
}