#include "../mmq_id_common.cuh"

template <int mmq_y, bool need_check> static __device__ __forceinline__ void load_tiles_pq2_0(
    const char * __restrict__ x, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride, [[maybe_unused]] int blocks_per_ne0) {

    constexpr int nwarps = mmq_get_nwarps_device();


#ifdef INT8_MMA_AVAILABLE
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + WARP_SIZE*2);
#else
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_PQ2_0, mmq_y);
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + txs.qs);
#endif // INT8_MMA_AVAILABLE

    // 8 elements per thread: two payload bytes (a 128-element block = 16 threads, 2 blocks per row tile);
    // the tile is packed linearly (element E -> int slot E/4, byte E%4), paired with the y side
    constexpr int QI = 16;
    const int kbx  = threadIdx.x / QI;
    const int kqsx = threadIdx.x % QI;

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps) {
        int i = i0 + threadIdx.y;

        if (need_check) {
            i = min(i, i_max);
        }

        const block_pq2_0 * bxi = (const block_pq2_0 *)(x + i*stride) + kbx0 + kbx;

        const int b0 = bxi->qs[2*kqsx + 0];
        const int b1 = bxi->qs[2*kqsx + 1];
        const int q0 = ((b0 & 0x03) << 0) | (((b0 >> 2) & 0x03) << 8) | (((b0 >> 4) & 0x03) << 16) | (((b0 >> 6) & 0x03) << 24);
        const int q1 = ((b1 & 0x03) << 0) | (((b1 >> 2) & 0x03) << 8) | (((b1 >> 4) & 0x03) << 16) | (((b1 >> 6) & 0x03) << 24);
        const int v0 = __vsubss4(q0, 0x01010101); // {0,1,2,3} -> {-1,0,1,2}
        const int v1 = __vsubss4(q1, 0x01010101);

        const int k0 = 32*kbx + 2*kqsx;
#ifdef INT8_MMA_AVAILABLE
        x_qs[i*MMQ_MMA_TILE_X_K_Q8_0 + k0 + 0] = v0;
        x_qs[i*MMQ_MMA_TILE_X_K_Q8_0 + k0 + 1] = v1;
#else
        x_qs[i*(2*WARP_SIZE + 1)     + k0 + 0] = v0;
        x_qs[i*(2*WARP_SIZE + 1)     + k0 + 1] = v1;
#endif // INT8_MMA_AVAILABLE
    }

    constexpr int entries_per_row = 8; // one per 32-element quad: each 128 block feeds four identical entries
    constexpr int rows_per_warp  = entries_per_row/2;
    const int kbxd = threadIdx.x % entries_per_row;

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps * rows_per_warp) {
        int i = i0 + threadIdx.y * rows_per_warp + threadIdx.x / entries_per_row;

        if (need_check) {
            i = min(i, i_max);
        }

        const block_pq2_0 * bxi = (const block_pq2_0 *)(x + i*stride) + kbx0 + kbxd/4;

#ifdef INT8_MMA_AVAILABLE
        x_df[i*MMQ_MMA_TILE_X_K_Q8_0 + kbxd] = __half2float(bxi->d);
#else
        x_df[i*(WARP_SIZE/4) + i/4   + kbxd] = __half2float(bxi->d);
#endif // INT8_MMA_AVAILABLE
    }
}

template <int mmq_x, int mmq_y, bool need_check>
struct mmq_type_traits_id<mmq_x, mmq_y, need_check, GGML_TYPE_PQ2_0> {
    static constexpr load_tiles_mmq_t load_tiles   = load_tiles_pq2_0<mmq_y, need_check>;
    static constexpr vec_dot_mmq_t    vec_dot_mma  = vec_dot_q8_0_q8_1_mma<mmq_x, mmq_y, MMQ_Q8_1_DS_LAYOUT_D4>;
    static constexpr vec_dot_mmq_t    vec_dot_dp4a = vec_dot_q8_0_q8_1_dp4a<mmq_x, mmq_y>;
};

DECL_MMQ_CASE(GGML_TYPE_PQ2_0);
