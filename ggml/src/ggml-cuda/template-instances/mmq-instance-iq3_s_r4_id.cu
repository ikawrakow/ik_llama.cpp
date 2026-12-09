#include "../mmq_id_common.cuh"

template <int mmq_y, bool need_check> static __device__ __forceinline__ void load_tiles_iq3_s_r4(
    const char * __restrict__ x, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride, [[maybe_unused]] int blocks_per_ne00) {
    constexpr int nwarps = mmq_get_nwarps_device();
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE)
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);
#else
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_IQ3_S_R4, mmq_y);
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + txs.qs);
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE)

    constexpr int threads_per_row = (MMQ_ITER_K / (4 * QR3_S)) / 2;
    constexpr int nrows = warp_size / threads_per_row;
    static_assert(nrows % 4 == 0, "iq3_s_r4 needs groups of 4 rows per warp");
    const int kqsx = threadIdx.x % threads_per_row;

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps * nrows) {
        int i = i0 + threadIdx.y*nrows + threadIdx.x/threads_per_row;

        if (need_check) {
            i = min(i, i_max);
        }

        const int i4 = i/4;
        const int ir = i%4;

        const block_iq3_s_r4 * bxi = (const block_iq3_s_r4 *)(x + 4*i4*stride) + kbx0;

        int q[8];
#pragma unroll
        for (int m = 0; m < 8; ++m) q[m] = get_int_b4(bxi->qs, 8*kqsx + m);

        const int qh    = bxi->qh[4*kqsx + ir];
        const int signs = get_int_b4(bxi->signs, 4*kqsx + ir);

#pragma unroll
        for (int l = 0; l < 4; ++l) {
            // grid points n = 2*l and 2*l+1 -> repacked qs word 2*(n%4) + n/4, byte ir
            const int n0 = 2*l, n1 = 2*l+1;
            const int idx0 = ((q[2*(n0%4) + n0/4] >> 8*ir) & 0xff) | (((qh >> n0) & 1) << 8);
            const int idx1 = ((q[2*(n1%4) + n1/4] >> 8*ir) & 0xff) | (((qh >> n1) & 1) << 8);
            const int signs0 = __vcmpne4((signs >> n0) & 0x01010101, 0x00000000);
            const int signs1 = __vcmpne4((signs >> n1) & 0x01010101, 0x00000000);
            const int grid_l = __vsub4(iq3s_grid[idx0] ^ signs0, signs0);
            const int grid_h = __vsub4(iq3s_grid[idx1] ^ signs1, signs1);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE)
            x_qs[i*MMQ_MMA_TILE_X_K_Q8_0 + 8*kqsx + (2*l+0)] = grid_l;
            x_qs[i*MMQ_MMA_TILE_X_K_Q8_0 + 8*kqsx + (2*l+1)] = grid_h;
#else
            x_qs[i*(2*MMQ_TILE_NE_K + 1) + 8*kqsx + (2*l+0)] = grid_l;
            x_qs[i*(2*MMQ_TILE_NE_K + 1) + 8*kqsx + (2*l+1)] = grid_h;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE)
        }

        const int is = 4*kqsx + ir;
        const int ls = 1 + 2*((bxi->scales[is%16] >> 4*(is/16)) & 0x0F);
        const float d = __half2float(bxi->d[ir]);
#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE)
        x_df[i*MMQ_MMA_TILE_X_K_Q8_0     + kqsx] = ls*d;
#else
        x_df[i*(MMQ_TILE_NE_K/4) + i/4   + kqsx] = ls*d;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE)
    }
}

template <int mmq_x, int mmq_y, bool need_check>
struct mmq_type_traits_id<mmq_x, mmq_y, need_check, GGML_TYPE_IQ3_S_R4> {
    static constexpr load_tiles_mmq_t load_tiles   = load_tiles_iq3_s_r4<mmq_y, need_check>;
    static constexpr vec_dot_mmq_t    vec_dot_mma  = vec_dot_q8_0_q8_1_mma<mmq_x, mmq_y, MMQ_Q8_1_DS_LAYOUT_D4>;
    static constexpr vec_dot_mmq_t    vec_dot_dp4a = vec_dot_q8_0_q8_1_dp4a<mmq_x, mmq_y>;
};

DECL_MMQ_CASE(GGML_TYPE_IQ3_S_R4);
