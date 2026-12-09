#pragma once
#include "nt4-common.cuh"

static __device__ __constant__ uint32_t nt3_tab[4][2] = {
    { 0x192e2712, 0x1e013f22 },
    { 0x1e012719, 0x3f2e1222 },
    { 0x1e272e22, 0x3f191201 },
    { 0x3f2e271e, 0x12192201 },
};

static __device__ __forceinline__ uint32_t nt3_spread(uint32_t h) {
    h = (h | (h << 12)) & 0x000F000Fu;
    h = (h | (h <<  6)) & 0x03030303u;
    h = (h | (h <<  3)) & 0x11111111u;
    return h;
}

static __device__ __forceinline__ uint32_t nt3_sym0(uint32_t w, uint32_t h0) { return (w & 0x33333333u) | (nt3_spread(h0 & 0xff) << 2); }
static __device__ __forceinline__ uint32_t nt3_sym1(uint32_t w, uint32_t h1) { return ((w >> 2) & 0x33333333u) | (nt3_spread(h1 & 0xff) << 2); }

static __device__ __forceinline__ uint32_t nt3_add(uint32_t x, uint32_t y) { return (x + y) & 0x77777777u; }

static __device__ __forceinline__ void nt3_lab8(uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3, uint32_t s4, uint32_t & lo, uint32_t & hi) {
    const uint32_t a = nt3_add(s0, s4);
    const uint32_t i1 = nt3_add(a, s3), i2 = nt3_add(i1, s1), i3 = nt3_add(i2, s2), i0 = nt3_add(nt3_add(a, s1), s2);
    lo = (__byte_perm(nt3_tab[0][0], nt3_tab[0][1], i0) + __byte_perm(nt3_tab[1][0], nt3_tab[1][1], i1)
        + __byte_perm(nt3_tab[2][0], nt3_tab[2][1], i2) + __byte_perm(nt3_tab[3][0], nt3_tab[3][1], i3)) ^ 0x80808080u;
    hi = (__byte_perm(nt3_tab[0][0], nt3_tab[0][1], i0 >> 16) + __byte_perm(nt3_tab[1][0], nt3_tab[1][1], i1 >> 16)
        + __byte_perm(nt3_tab[2][0], nt3_tab[2][1], i2 >> 16) + __byte_perm(nt3_tab[3][0], nt3_tab[3][1], i3 >> 16)) ^ 0x80808080u;
}

template <int NW>
static __device__ __forceinline__ void nt3_labels_w(const char * __restrict__ cx, int ncols, int kbx, int w0, uint32_t (&a)[2*NW], uint32_t (&b)[2*NW]) {
    const uint32_t * lo32 = (const uint32_t *)(cx + nt4_hdr(ncols));
    const uint8_t  * hb   = (const uint8_t *)(cx + nt4_hdr(ncols) + ncols/4);
    const uint8_t  * m0   = hb + 16*kbx, * m1 = m0 + 8;
    const int wb = 8*kbx + w0;
    uint32_t hp0 = 0, hp1 = 0;
    if (w0) { hp0 = m0[w0 - 1]; hp1 = m1[w0 - 1]; }
    else if (kbx) { hp0 = m0[-9]; hp1 = m0[-1]; }
    const uint32_t wp = lo32[wb - 1];
    uint32_t p0 = nt3_sym0(wp, hp0), p1 = nt3_sym1(wp, hp1);
#pragma unroll
    for (int m = 0; m < NW; ++m) {
        const uint32_t w = lo32[wb + m];
        const uint32_t s0 = nt3_sym0(w, m0[w0 + m]), s1 = nt3_sym1(w, m1[w0 + m]);
        const uint32_t q0 = __funnelshift_r(p0, s0, 28), r0 = __funnelshift_r(p0, s0, 24);
        const uint32_t q1 = __funnelshift_r(p1, s1, 28), r1 = __funnelshift_r(p1, s1, 24);
        nt3_lab8(s0, q1, q0, r1, r0, a[2*m], a[2*m + 1]);
        nt3_lab8(s1, s0, q1, q0, r1, b[2*m], b[2*m + 1]);
        p0 = s0; p1 = s1;
    }
}

static __device__ __forceinline__ void nt3_labels64(const char * __restrict__ cx, int ncols, int kbx, int t4, uint32_t (&a)[8], uint32_t (&b)[8]) {
    nt3_labels_w<4>(cx, ncols, kbx, 4*t4, a, b);
}

template <typename dst_t>
static __global__ void nt3_dequantize_block(const void * __restrict__ vx, dst_t * __restrict__ yy, int64_t n_per_row, int64_t row_size, int64_t nunits) {
    const int64_t g = (int64_t)blockIdx.x*32 + threadIdx.x;
    if (g >= nunits) return;
    const int64_t nu = n_per_row/64;
    const int64_t row = g / nu, u = g - row*nu;
    const int kbx = (int)(u/2), t4 = (int)(u%2);
    const char * cx = (const char *)vx + row*row_size;
    const float s = nt4_block_scale(*(const float *)cx, ((const uint8_t *)cx)[4 + kbx]);
    uint32_t a[8], b[8];
    nt3_labels64(cx, (int)n_per_row, kbx, t4, a, b);
    dst_t * y = yy + row*n_per_row + 128*kbx + 32*t4;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float va = __fmul_rn(s, (float)(int8_t)(a[m] >> 8*k)), vb = __fmul_rn(s, (float)(int8_t)(b[m] >> 8*k));
            if constexpr (std::is_same_v<dst_t, nv_bfloat16>) {
                y[4*m + k] = __float2bfloat16(va); y[64 + 4*m + k] = __float2bfloat16(vb);
            } else if constexpr (std::is_same_v<dst_t, half>) {
                y[4*m + k] = __float2half(va); y[64 + 4*m + k] = __float2half(vb);
            } else {
                y[4*m + k] = va; y[64 + 4*m + k] = vb;
            }
        }
    }
}

template <int ncols_y, int rows, typename block_q8_1_t>
static __device__ __forceinline__ void nt3_vec_dot_q8_1_multi(const void * __restrict__ vbq, const block_q8_1_t * __restrict__ y0, int stride_y,
        int kbx, int iqs, int ncols, float (&tmp)[ncols_y][rows], int i) {
    const char * cx = (const char *)vbq;
    const nt4_part p(iqs);
    uint32_t lo[8], hi[8];
    nt3_labels64(cx, ncols, kbx, p.ia, lo, hi);
    const float s = nt4_block_scale(*(const float *)cx, ((const uint8_t *)cx)[4 + kbx]);
#pragma unroll
    for (int j = 0; j < ncols_y; ++j) {
        const block_q8_1_t * bq = y0 + j*stride_y;
        const int * qa = (const int *)bq[p.ia].qs, * qb = (const int *)bq[p.ib].qs;
        int sa = 0, sb = 0;
#pragma unroll
        for (int m = 0; m < 8; ++m) { sa = __dp4a((int)lo[m], qa[m], sa); sb = __dp4a((int)hi[m], qb[m], sb); }
        tmp[j][i] += s * (__low2float(bq[p.ia].ds) * sa + __low2float(bq[p.ib].ds) * sb);
    }
}

template <typename block_q8_1_t>
static __device__ __forceinline__ void nt3_vec_dot_q8_1(const void * __restrict__ vbq, const block_q8_1_t * __restrict__ bq8_1,
        int kbx, int iqs, int ncols, float * result) {
    const char * cx = (const char *)vbq;
    const nt4_part p(iqs);
    uint32_t lo[8], hi[8];
    nt3_labels64(cx, ncols, kbx, p.ia, lo, hi);
    const int * qa = (const int *)bq8_1[p.ia].qs, * qb = (const int *)bq8_1[p.ib].qs;
    int sa = 0, sb = 0;
#pragma unroll
    for (int m = 0; m < 8; ++m) { sa = __dp4a((int)lo[m], qa[m], sa); sb = __dp4a((int)hi[m], qb[m], sb); }
    const float s = nt4_block_scale(*(const float *)cx, ((const uint8_t *)cx)[4 + kbx]);
    *result += s * (__low2float(bq8_1[p.ia].ds) * sa + __low2float(bq8_1[p.ib].ds) * sb);
}
