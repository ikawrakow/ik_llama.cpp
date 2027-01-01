#include "iqk_gemm_floats.h"

#ifdef IQK_IMPLEMENT

#include "ggml-impl.h"
#include <cmath>

#define GGML_COMMON_IMPL_C
#include "ggml-common.h"

#ifdef __x86_64__

namespace {

// float matrices - we handle f16, bf16 (if native bf16 support is available) and f32, but only to f32 result

struct QFBase {
#ifdef __AVX512F__
    constexpr static int k_step = 16;
    using Data = __m512;
    using Acc  = __m512;
    static inline Data load(const ggml_half * x) { return _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)x)); }
    static inline Data load(const float * x) { return _mm512_loadu_ps(x); }
    static inline Data load(const ggml_bf16_t * x) {
        return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)x)), 16));
    }
    static inline Acc acc(Acc prev, const Data& y, const Data& x) {
        return _mm512_fmadd_ps(y, x, prev);
    }
    static inline Acc acc_first(const Data& y, const Data& x) {
        return _mm512_mul_ps(y, x);
    }
    static inline Acc add(Acc x, Acc y) { return _mm512_add_ps(x, y); }
    static inline float hsum(Acc acc) {
        return _mm512_reduce_add_ps(acc);
    }
    template <typename Float>
    static inline Data load4Floats(const Float * x) {
        return _mm512_insertf32x4(_mm512_setzero_ps(), load128(x), 0);
    }
    static inline Acc acc_r4(Acc acc, const Data * xv, const Data& yv) {
        acc = _mm512_fmadd_ps(xv[0], _mm512_shuffle_ps(yv, yv, 0x00), acc);
        acc = _mm512_fmadd_ps(xv[1], _mm512_shuffle_ps(yv, yv, 0x55), acc);
        acc = _mm512_fmadd_ps(xv[2], _mm512_shuffle_ps(yv, yv, 0xaa), acc);
        acc = _mm512_fmadd_ps(xv[3], _mm512_shuffle_ps(yv, yv, 0xff), acc);
        return acc;
    }
    static inline Acc acc_r4_first(const Data * xv, const Data& yv) {
        auto acc = _mm512_mul_ps(xv[0], _mm512_shuffle_ps(yv, yv, 0x00));
        acc = _mm512_fmadd_ps(xv[1], _mm512_shuffle_ps(yv, yv, 0x55), acc);
        acc = _mm512_fmadd_ps(xv[2], _mm512_shuffle_ps(yv, yv, 0xaa), acc);
        acc = _mm512_fmadd_ps(xv[3], _mm512_shuffle_ps(yv, yv, 0xff), acc);
        return acc;
    }
    static inline __m128 hsum_r4(Acc acc) {
        auto sum1 = _mm_add_ps(_mm512_extractf32x4_ps(acc, 0), _mm512_extractf32x4_ps(acc, 1));
        auto sum2 = _mm_add_ps(_mm512_extractf32x4_ps(acc, 2), _mm512_extractf32x4_ps(acc, 3));
        return _mm_add_ps(sum1, sum2);
    }
#else
    constexpr static int k_step = 8;
    using Data = __m256;
    using Acc  = __m256;
    static inline Data load(const ggml_half * x) { return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)x)); }
    static inline Data load(const float * x) { return _mm256_loadu_ps(x); }
    static inline Data load(const ggml_bf16_t * x) {
        return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)x)), 16));
    }
    static inline Acc acc(Acc prev, const Data& y, const Data& x) {
        return _mm256_fmadd_ps(y, x, prev);
    }
    static inline Acc add(Acc x, Acc y) { return _mm256_add_ps(x, y); }
    static inline Acc acc_r4(Acc acc, const Data * xv, const Data& yv) {
        acc = _mm256_fmadd_ps(xv[0], _mm256_shuffle_ps(yv, yv, 0x00), acc);
        acc = _mm256_fmadd_ps(xv[1], _mm256_shuffle_ps(yv, yv, 0x55), acc);
        acc = _mm256_fmadd_ps(xv[2], _mm256_shuffle_ps(yv, yv, 0xaa), acc);
        acc = _mm256_fmadd_ps(xv[3], _mm256_shuffle_ps(yv, yv, 0xff), acc);
        return acc;
    }
    static inline Acc acc_r4_first(const Data * xv, const Data& yv) {
        auto acc = _mm256_mul_ps(xv[0], _mm256_shuffle_ps(yv, yv, 0x00));
        acc = _mm256_fmadd_ps(xv[1], _mm256_shuffle_ps(yv, yv, 0x55), acc);
        acc = _mm256_fmadd_ps(xv[2], _mm256_shuffle_ps(yv, yv, 0xaa), acc);
        acc = _mm256_fmadd_ps(xv[3], _mm256_shuffle_ps(yv, yv, 0xff), acc);
        return acc;
    }
    static inline Acc acc_first(const Data& y, const Data& x) {
        return _mm256_mul_ps(y, x);
    }
    static inline float hsum(Acc acc) {
        return hsum_float_8(acc);
    }
    static inline __m128 hsum_r4(Acc acc) {
        return _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    }
    template <typename Float>
    static inline Data load4Floats(const Float * x) {
        return _mm256_insertf128_ps(_mm256_setzero_ps(), load128(x), 0);
    }
#endif
    static inline __m128 load128(const ggml_half * x) { return _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)x)); }
    static inline __m128 load128(const float * x) { return _mm_loadu_ps(x); }
    static inline __m128 load128(const ggml_bf16_t * x) {
        return _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i*)x)), 16));
    }
};

template <typename Float, int nrc_in> struct QFT final : public QFBase {
    constexpr static int nrc = nrc_in;
    QFT(const DataInfo& info) {
        for (int iy = 0; iy < nrc; ++iy) y[iy] = (const Float *)info.src1_row(iy);
    }
    QFT(const char * cx, size_t bx) {
        for (int iy = 0; iy < nrc; ++iy) y[iy] = (const Float *)(cx + iy*bx);
    }
    IQK_ALWAYS_INLINE Data load1(int iy, int i) const { return load(y[iy] + k_step*i); }
    IQK_ALWAYS_INLINE Data load_tail(int iy, int i) const { return load4Floats(y[iy] + 4*i); }
    IQK_ALWAYS_INLINE void load_r4(int ix, int i, Data * xv) const {
        xv[0] = load1(ix+0, i);
        xv[1] = load1(ix+1, i);
        xv[2] = load1(ix+2, i);
        xv[3] = load1(ix+3, i);
#ifdef __AVX512F__
        auto t0 = _mm512_unpacklo_ps(xv[0], xv[1]);
        auto t1 = _mm512_unpacklo_ps(xv[2], xv[3]);
        auto t2 = _mm512_unpackhi_ps(xv[0], xv[1]);
        auto t3 = _mm512_unpackhi_ps(xv[2], xv[3]);
        xv[0] = _mm512_castpd_ps(_mm512_unpacklo_pd(_mm512_castps_pd(t0), _mm512_castps_pd(t1)));
        xv[1] = _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(t0), _mm512_castps_pd(t1)));
        xv[2] = _mm512_castpd_ps(_mm512_unpacklo_pd(_mm512_castps_pd(t2), _mm512_castps_pd(t3)));
        xv[3] = _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(t2), _mm512_castps_pd(t3)));
#else
        auto t0 = _mm256_unpacklo_ps(xv[0], xv[1]);
        auto t1 = _mm256_unpacklo_ps(xv[2], xv[3]);
        auto t2 = _mm256_unpackhi_ps(xv[0], xv[1]);
        auto t3 = _mm256_unpackhi_ps(xv[2], xv[3]);
        xv[0] = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(t0), _mm256_castps_pd(t1)));
        xv[1] = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(t0), _mm256_castps_pd(t1)));
        xv[2] = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(t2), _mm256_castps_pd(t3)));
        xv[3] = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(t2), _mm256_castps_pd(t3)));
#endif
    }
    const Float * y[nrc];
};

// TBD if we want this
//template <typename Qy, typename Qx>
//IQK_NOINLINE void mul_mat_Qx_Qy_Mx1(int n, const char * cx, size_t bx, int ix0, const DataInfo& info) {
//    static_assert(Qy::nrc == 1);
//    int nb = n/QFBase::k_step;
//    int nb4 = n/4;
//    Qy y(info);
//    Qx x(cx + ix0*bx, bx);
//    QFBase::Data xv[2*Qx::nrc];
//    QFBase::Acc  acc[2*Qx::nrc];
//    auto yv1 = y.load1(0, 0);
//    auto yv2 = y.load1(0, 1);
//    for (int ix = 0; ix < Qx::nrc; ++ix) {
//        xv[2*ix+0] = x.load1(ix, 0);
//        xv[2*ix+1] = x.load1(ix, 1);
//        acc[2*ix+0] = QFBase::acc_first(yv1, xv[2*ix+0]);
//        acc[2*ix+1] = QFBase::acc_first(yv2, xv[2*ix+1]);
//    }
//    for (int i = 1; i < nb/2; ++i) {
//        yv1 = y.load1(0, 2*i+0);
//        yv2 = y.load1(0, 2*i+1);
//        for (int ix = 0; ix < Qx::nrc; ++ix) {
//            xv[2*ix+0] = x.load1(ix, 2*i+0);
//            xv[2*ix+1] = x.load1(ix, 2*i+1);
//            acc[2*ix+0] = QFBase::acc(acc[2*ix+0], yv1, xv[2*ix+0]);
//            acc[2*ix+1] = QFBase::acc(acc[2*ix+1], yv2, xv[2*ix+1]);
//        }
//    }
//    for (int i = (QFBase::k_step/4)*nb; i < nb4; ++i) {
//        yv1 = y.load_tail(0, i);
//        for (int ix = 0; ix < Qx::nrc; ++ix) {
//            xv[ix] = x.load_tail(ix, i);
//            acc[2*ix+0] = QFBase::acc(acc[2*ix+0], yv1, xv[ix]);
//        }
//    }
//    for (int ix = 0; ix < Qx::nrc; ++ix) info.store(ix0+ix, 0, QFBase::hsum(QFBase::add(acc[2*ix+0], acc[2*ix+1])));
//}

template <typename Qy, typename Qx>
IQK_NOINLINE void mul_mat_Qx_Qy_MxN(int n, const char * cx, size_t bx, int ix0, const DataInfo& info) {
    int nb = n/QFBase::k_step;
    int nb4 = n/4;
    Qy y(info);
    Qx x(cx + ix0*bx, bx);
    QFBase::Data xv[Qx::nrc];
    QFBase::Acc  acc[Qx::nrc*Qy::nrc];
    auto yv = y.load1(0, 0);
    for (int ix = 0; ix < Qx::nrc; ++ix) {
        xv[ix] = x.load1(ix, 0);
        acc[ix] = QFBase::acc_first(yv, xv[ix]);
    }
    for (int iy = 1; iy < Qy::nrc; ++iy) {
        yv = y.load1(iy, 0);
        for (int ix = 0; ix < Qx::nrc; ++ix) acc[Qx::nrc*iy + ix] = QFBase::acc_first(yv, xv[ix]);
    }
    for (int i = 1; i < nb; ++i) {
        yv = y.load1(0, i);
        for (int ix = 0; ix < Qx::nrc; ++ix) {
            xv[ix] = x.load1(ix, i);
            acc[ix] = QFBase::acc(acc[ix], yv, xv[ix]);
        }
        for (int iy = 1; iy < Qy::nrc; ++iy) {
            yv = y.load1(iy, i);
            for (int ix = 0; ix < Qx::nrc; ++ix) acc[Qx::nrc*iy + ix] = QFBase::acc(acc[Qx::nrc*iy + ix], yv, xv[ix]);
        }
    }
    for (int i = (QFBase::k_step/4)*nb; i < nb4; ++i) {
        yv = y.load_tail(0, i);
        for (int ix = 0; ix < Qx::nrc; ++ix) {
            xv[ix] = x.load_tail(ix, i);
            acc[ix] = QFBase::acc(acc[ix], yv, xv[ix]);
        }
        for (int iy = 1; iy < Qy::nrc; ++iy) {
            yv = y.load_tail(iy, i);
            for (int ix = 0; ix < Qx::nrc; ++ix) acc[Qx::nrc*iy + ix] = QFBase::acc(acc[Qx::nrc*iy + ix], yv, xv[ix]);
        }
    }
    for (int iy = 0; iy < Qy::nrc; ++iy) for (int ix = 0; ix < Qx::nrc; ++ix) info.store(ix0+ix, iy, QFBase::hsum(acc[Qx::nrc*iy+ix]));
}

template <typename Qy, typename Qx>
inline void mul_mat_Qx_Qy_MxN_fa(int n, const char * cx, size_t bx, int ix0, const DataInfo& info) {
    int nb = n/QFBase::k_step;
    Qy y(info);
    Qx x(cx + ix0*bx, bx);
    QFBase::Data xv[Qx::nrc];
    QFBase::Acc  acc[Qx::nrc*Qy::nrc];
    auto yv = y.load1(0, 0);
    for (int ix = 0; ix < Qx::nrc; ++ix) {
        xv[ix] = x.load1(ix, 0);
        acc[ix] = QFBase::acc_first(yv, xv[ix]);
    }
    for (int iy = 1; iy < Qy::nrc; ++iy) {
        yv = y.load1(iy, 0);
        for (int ix = 0; ix < Qx::nrc; ++ix) acc[Qx::nrc*iy + ix] = QFBase::acc_first(yv, xv[ix]);
    }
    for (int i = 1; i < nb; ++i) {
        yv = y.load1(0, i);
        for (int ix = 0; ix < Qx::nrc; ++ix) {
            xv[ix] = x.load1(ix, i);
            acc[ix] = QFBase::acc(acc[ix], yv, xv[ix]);
        }
        for (int iy = 1; iy < Qy::nrc; ++iy) {
            yv = y.load1(iy, i);
            for (int ix = 0; ix < Qx::nrc; ++ix) acc[Qx::nrc*iy + ix] = QFBase::acc(acc[Qx::nrc*iy + ix], yv, xv[ix]);
        }
    }
    for (int iy = 0; iy < Qy::nrc; ++iy) for (int ix = 0; ix < Qx::nrc; ++ix) info.store(ix0+ix, iy, QFBase::hsum(acc[Qx::nrc*iy+ix]));
}

template <typename Qy, typename Qx>
inline void mul_mat_Qx_Qy_MxN_fa4(int D, const char * cx, size_t bx, int ix0, const DataInfo& info) {
    static_assert(Qx::nrc%4 == 0);
    int nb = D/QFBase::k_step;
    Qy y(info);
    Qx x(cx + ix0*bx, bx);
    QFBase::Data xv[Qx::nrc];
    QFBase::Acc  acc[Qx::nrc*Qy::nrc/4] = {};
    for (int i = 0; i < nb; ++i) {
        for (int ix = 0; ix < Qx::nrc/4; ++ix) x.load_r4(4*ix, i, xv + 4*ix);
        for (int iy = 0; iy < Qy::nrc; ++iy) {
            auto yv = y.load1(iy, i);
            for (int ix = 0; ix < Qx::nrc/4; ++ix) acc[ix*Qy::nrc + iy] = QFBase::acc_r4(acc[ix*Qy::nrc + iy], xv + 4*ix, yv);
        }
    }
    for (int iy = 0; iy < Qy::nrc; ++iy) {
        for (int ix = 0; ix < Qx::nrc/4; ++ix) info.store(ix0+4*ix, iy, QFBase::hsum_r4(acc[ix*Qy::nrc + iy]));
    }
}

// This will handle any of f16 x f32, f32 x f16, f16 x f16, f32 x f32, with computations done
// in f32 (i.e., f16 is first converted to f32). It is easy to extend to computations done in
// f16, but I don't have a CPU capable of f16 vector arithmetic, so not doing it for now.
template <int nrc_y, typename FloatX, typename FloatY>
void mul_mat_fX_fY_T(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    const char * cx = (const char *)vx;
    // TBD if we want this
    //if constexpr (nrc_y == 1) {
    //    constexpr int k_nx = 2;
    //    for (int ix = 0; ix < nrc_x/k_nx; ++ix) {
    //        mul_mat_Qx_Qy_Mx1<QFT<FloatY, nrc_y>, QFT<FloatX, k_nx>>(n, cx, bx, ix*k_nx, info);
    //    }
    //    if (int lastx = k_nx*(nrc_x/k_nx); lastx < nrc_x) {
    //        int nx = nrc_x - lastx;
    //        switch (nx) {
    //            case 1: mul_mat_Qx_Qy_Mx1<QFT<FloatY, nrc_y>, QFT<FloatX, 1>>(n, cx, bx, lastx, info); break;
    //            case 2: mul_mat_Qx_Qy_Mx1<QFT<FloatY, nrc_y>, QFT<FloatX, 2>>(n, cx, bx, lastx, info); break;
    //            case 3: mul_mat_Qx_Qy_Mx1<QFT<FloatY, nrc_y>, QFT<FloatX, 3>>(n, cx, bx, lastx, info); break;
    //        }
    //        //mul_mat_Qx_Qy_Mx1<QFT<FloatY, nrc_y>, QFT<FloatX, 1>>(n, cx, bx, lastx, info);
    //    }
    //    return;
    //}
#ifdef __AVX512F__
    constexpr int k_nx = 5;
#else
    constexpr int k_nx = nrc_y == 1 ? 4 : 2;
#endif
    for (int ix = 0; ix < nrc_x/k_nx; ++ix) {
        mul_mat_Qx_Qy_MxN<QFT<FloatY, nrc_y>, QFT<FloatX, k_nx>>(n, cx, bx, ix*k_nx, info);
    }
    int last_x = k_nx*(nrc_x/k_nx);
    if (last_x == nrc_x) return;
    int nx = nrc_x - last_x;
#ifdef __AVX512F__
    switch (nx) {
        case 1: mul_mat_Qx_Qy_MxN<QFT<FloatY, nrc_y>, QFT<FloatX, 1>>(n, cx, bx, last_x, info); break;
        case 2: mul_mat_Qx_Qy_MxN<QFT<FloatY, nrc_y>, QFT<FloatX, 2>>(n, cx, bx, last_x, info); break;
        case 3: mul_mat_Qx_Qy_MxN<QFT<FloatY, nrc_y>, QFT<FloatX, 3>>(n, cx, bx, last_x, info); break;
        case 4: mul_mat_Qx_Qy_MxN<QFT<FloatY, nrc_y>, QFT<FloatX, 4>>(n, cx, bx, last_x, info); break;
    }
#else
    if constexpr (nrc_y == 1) {
        switch (nx) {
            case 1: mul_mat_Qx_Qy_MxN<QFT<FloatY, nrc_y>, QFT<FloatX, 1>>(n, cx, bx, last_x, info); break;
            case 2: mul_mat_Qx_Qy_MxN<QFT<FloatY, nrc_y>, QFT<FloatX, 2>>(n, cx, bx, last_x, info); break;
            case 3: mul_mat_Qx_Qy_MxN<QFT<FloatY, nrc_y>, QFT<FloatX, 3>>(n, cx, bx, last_x, info); break;
        }
    } else {
        switch (nx) {
            case 1: mul_mat_Qx_Qy_MxN<QFT<FloatY, nrc_y>, QFT<FloatX, 1>>(n, cx, bx, last_x, info); break;
        }
    }
#endif
}

#ifdef __AVX512BF16__
template <int nrc_y>
static void mul_mat_bf16_r16_bf16(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%16 == 0);
    const ggml_bf16_t * y[nrc_y];
    static_for<nrc_y>([&](const int iy) { y[iy] = (const ggml_bf16_t *)info.src1_row(iy); });

    for (int ix = 0; ix < nrc_x/32; ++ix) {
        __m512  acc[2*nrc_y] = {};
        __m512bh qx[8];
        const ggml_bf16_t * b8_1 = (const ggml_bf16_t *)((const char *)vx + (32*ix+ 0)*bx);
        const ggml_bf16_t * b8_2 = (const ggml_bf16_t *)((const char *)vx + (32*ix+16)*bx);
        for (int ib = 0; ib < n/8; ++ib) {
            qx[0] = (__m512bh)_mm512_loadu_si512((const __m512i *)b8_1+4*ib+0);
            qx[1] = (__m512bh)_mm512_loadu_si512((const __m512i *)b8_1+4*ib+1);
            qx[2] = (__m512bh)_mm512_loadu_si512((const __m512i *)b8_1+4*ib+2);
            qx[3] = (__m512bh)_mm512_loadu_si512((const __m512i *)b8_1+4*ib+3);
            qx[4] = (__m512bh)_mm512_loadu_si512((const __m512i *)b8_2+4*ib+0);
            qx[5] = (__m512bh)_mm512_loadu_si512((const __m512i *)b8_2+4*ib+1);
            qx[6] = (__m512bh)_mm512_loadu_si512((const __m512i *)b8_2+4*ib+2);
            qx[7] = (__m512bh)_mm512_loadu_si512((const __m512i *)b8_2+4*ib+3);
            static_for<nrc_y>([&](const int iy) {
                auto y32 = (const int32_t *)y[iy] + 4*ib;
                acc[2*iy+0] = _mm512_dpbf16_ps(acc[2*iy+0], qx[0], (__m512bh)_mm512_set1_epi32(y32[0]));
                acc[2*iy+0] = _mm512_dpbf16_ps(acc[2*iy+0], qx[1], (__m512bh)_mm512_set1_epi32(y32[1]));
                acc[2*iy+0] = _mm512_dpbf16_ps(acc[2*iy+0], qx[2], (__m512bh)_mm512_set1_epi32(y32[2]));
                acc[2*iy+0] = _mm512_dpbf16_ps(acc[2*iy+0], qx[3], (__m512bh)_mm512_set1_epi32(y32[3]));
                acc[2*iy+1] = _mm512_dpbf16_ps(acc[2*iy+1], qx[4], (__m512bh)_mm512_set1_epi32(y32[0]));
                acc[2*iy+1] = _mm512_dpbf16_ps(acc[2*iy+1], qx[5], (__m512bh)_mm512_set1_epi32(y32[1]));
                acc[2*iy+1] = _mm512_dpbf16_ps(acc[2*iy+1], qx[6], (__m512bh)_mm512_set1_epi32(y32[2]));
                acc[2*iy+1] = _mm512_dpbf16_ps(acc[2*iy+1], qx[7], (__m512bh)_mm512_set1_epi32(y32[3]));
            });
        }
        static_for<nrc_y>([&](const int iy) {
            info.store(32*ix+ 0, iy, acc[2*iy+0]);
            info.store(32*ix+16, iy, acc[2*iy+1]);
        });
    }
    for (int ix = 32*(nrc_x/32); ix < nrc_x; ix += 16) {
        __m512  acc[nrc_y] = {};
        __m512bh qx[4];
        const ggml_bf16_t * b8 = (const ggml_bf16_t *)((const char *)vx + (ix+0)*bx);
        for (int ib = 0; ib < n/8; ++ib) {
            qx[0] = (__m512bh)_mm512_loadu_si512((const __m512i *)b8+4*ib+0);
            qx[1] = (__m512bh)_mm512_loadu_si512((const __m512i *)b8+4*ib+1);
            qx[2] = (__m512bh)_mm512_loadu_si512((const __m512i *)b8+4*ib+2);
            qx[3] = (__m512bh)_mm512_loadu_si512((const __m512i *)b8+4*ib+3);
            static_for<nrc_y>([&](const int iy) {
                auto y32 = (const int32_t *)y[iy] + 4*ib;
                acc[iy] = _mm512_dpbf16_ps(acc[iy], qx[0], (__m512bh)_mm512_set1_epi32(y32[0]));
                acc[iy] = _mm512_dpbf16_ps(acc[iy], qx[1], (__m512bh)_mm512_set1_epi32(y32[1]));
                acc[iy] = _mm512_dpbf16_ps(acc[iy], qx[2], (__m512bh)_mm512_set1_epi32(y32[2]));
                acc[iy] = _mm512_dpbf16_ps(acc[iy], qx[3], (__m512bh)_mm512_set1_epi32(y32[3]));
            });
        }
        static_for<nrc_y>([&](const int iy) {
            info.store(ix, iy, acc[iy]);
        });
    }
}

struct QFBaseBF16 {
    constexpr static int k_step = 32;
    using Data = __m512bh;
    using Acc  = __m512;
    static inline Data load(const ggml_bf16_t * x) { return __m512bh(_mm512_loadu_si512((const __m512i *)x)); }
    static inline Acc acc(Acc prev, Data y, Data x) {
        return _mm512_dpbf16_ps(prev, y, x);
    }
    static inline Acc acc_first(const Data& y, const Data& x) {
        return _mm512_dpbf16_ps(_mm512_setzero_ps(), y, x);
    }
    static inline float hsum(Acc acc) {
        return _mm512_reduce_add_ps(acc);
    }
};
template <int nrc_in> struct QFTBF16 final : public QFBaseBF16 {
    constexpr static int nrc = nrc_in;
    QFTBF16(const DataInfo& info) {
        for (int iy = 0; iy < nrc; ++iy) y[iy] = (const ggml_bf16_t *)info.src1_row(iy);
    }
    QFTBF16(const char * cx, size_t bx) {
        for (int iy = 0; iy < nrc; ++iy) y[iy] = (const ggml_bf16_t *)(cx + iy*bx);
    }
    IQK_ALWAYS_INLINE Data load1(int iy, int i) const { return load(y[iy] + k_step*i); }
    const ggml_bf16_t * y[nrc];
};
struct QFBaseBF16x8 {
    constexpr static int k_step = 16;
    using Data = __m256bh;
    using Acc  = __m256;
    static inline Data load(const ggml_bf16_t * x) { return __m256bh(_mm256_loadu_si256((const __m256i *)x)); }
    static inline Acc acc(Acc prev, Data y, Data x) {
        return _mm256_dpbf16_ps(prev, y, x);
    }
    static inline Acc acc_first(const Data& y, const Data& x) {
        return _mm256_dpbf16_ps(_mm256_setzero_ps(), y, x);
    }
    static inline float hsum(Acc acc) {
        return hsum_float_8(acc);
    }
};
template <int nrc_in> struct QFTBF16x8 final : public QFBaseBF16x8 {
    constexpr static int nrc = nrc_in;
    QFTBF16x8(const DataInfo& info) {
        for (int iy = 0; iy < nrc; ++iy) y[iy] = (const ggml_bf16_t *)info.src1_row(iy);
    }
    QFTBF16x8(const char * cx, size_t bx) {
        for (int iy = 0; iy < nrc; ++iy) y[iy] = (const ggml_bf16_t *)(cx + iy*bx);
    }
    IQK_ALWAYS_INLINE Data load1(int iy, int i) const { return load(y[iy] + k_step*i); }
    const ggml_bf16_t * y[nrc];
};

template <int nrc_y, int nrc_x>
IQK_NOINLINE void mul_mat_Qx_Qy_MxN(int n, const char * cx, size_t bx, int ix0, const DataInfo& info) {
    int nb = n/QFBaseBF16::k_step;
    QFTBF16<nrc_y> y(info);
    QFTBF16<nrc_x> x(cx + ix0*bx, bx);
    QFBaseBF16::Data xv[nrc_x];
    QFBaseBF16::Acc  acc[nrc_x*nrc_y];
    auto yv = y.load1(0, 0);
    for (int ix = 0; ix < nrc_x; ++ix) {
        xv[ix] = x.load1(ix, 0);
        acc[ix] = QFBaseBF16::acc_first(yv, xv[ix]);
    }
    for (int iy = 1; iy < nrc_y; ++iy) {
        yv = y.load1(iy, 0);
        for (int ix = 0; ix < nrc_x; ++ix) acc[nrc_x*iy + ix] = QFBaseBF16::acc_first(yv, xv[ix]);
    }
    for (int i = 1; i < nb; ++i) {
        yv = y.load1(0, i);
        for (int ix = 0; ix < nrc_x; ++ix) {
            xv[ix] = x.load1(ix, i);
            acc[ix] = QFBaseBF16::acc(acc[ix], yv, xv[ix]);
        }
        for (int iy = 1; iy < nrc_y; ++iy) {
            yv = y.load1(iy, i);
            for (int ix = 0; ix < nrc_x; ++ix) acc[nrc_x*iy + ix] = QFBaseBF16::acc(acc[nrc_x*iy + ix], yv, xv[ix]);
        }
    }
    for (int iy = 0; iy < nrc_y; ++iy) for (int ix = 0; ix < nrc_x; ++ix) info.store(ix0+ix, iy, QFBaseBF16::hsum(acc[nrc_x*iy+ix]));
}

template <int nrc_y>
void mul_mat_fX_fY_T(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    constexpr int k_nx = nrc_y <= 2 ? 8 : 5;
    const char * cx = (const char *)vx;
    for (int ix = 0; ix < nrc_x/k_nx; ++ix) {
        mul_mat_Qx_Qy_MxN<nrc_y, k_nx>(n, cx, bx, ix*k_nx, info);
    }
    int last_x = k_nx*(nrc_x/k_nx);
    if (last_x == nrc_x) return;
    int nx = nrc_x - last_x;
    if constexpr (nrc_y <= 2) {
        if (nx >= 4) {
            mul_mat_Qx_Qy_MxN<nrc_y, 4>(n, cx, bx, last_x, info);
            last_x += 4;
            if (last_x == nrc_x) return;
            nx = nrc_x - last_x;
        }
    }
    switch (nx) {
        case 1: mul_mat_Qx_Qy_MxN<nrc_y, 1>(n, cx, bx, last_x, info); break;
        case 2: mul_mat_Qx_Qy_MxN<nrc_y, 2>(n, cx, bx, last_x, info); break;
        case 3: mul_mat_Qx_Qy_MxN<nrc_y, 3>(n, cx, bx, last_x, info); break;
        case 4: mul_mat_Qx_Qy_MxN<nrc_y, 4>(n, cx, bx, last_x, info); break;
    }
}
template <int nrc_y, int nrc_x>
IQK_NOINLINE void mul_mat_Qx_Qy_MxNx8(int n, const char * cx, size_t bx, int ix0, const DataInfo& info) {
    int nb = n/QFBaseBF16x8::k_step;
    QFTBF16x8<nrc_y> y(info);
    QFTBF16x8<nrc_x> x(cx + ix0*bx, bx);
    QFBaseBF16x8::Data xv[nrc_x];
    QFBaseBF16x8::Acc  acc[nrc_x*nrc_y];
    auto yv = y.load1(0, 0);
    for (int ix = 0; ix < nrc_x; ++ix) {
        xv[ix] = x.load1(ix, 0);
        acc[ix] = QFBaseBF16x8::acc_first(yv, xv[ix]);
    }
    for (int iy = 1; iy < nrc_y; ++iy) {
        yv = y.load1(iy, 0);
        for (int ix = 0; ix < nrc_x; ++ix) acc[nrc_x*iy + ix] = QFBaseBF16x8::acc_first(yv, xv[ix]);
    }
    for (int i = 1; i < nb; ++i) {
        yv = y.load1(0, i);
        for (int ix = 0; ix < nrc_x; ++ix) {
            xv[ix] = x.load1(ix, i);
            acc[ix] = QFBaseBF16x8::acc(acc[ix], yv, xv[ix]);
        }
        for (int iy = 1; iy < nrc_y; ++iy) {
            yv = y.load1(iy, i);
            for (int ix = 0; ix < nrc_x; ++ix) acc[nrc_x*iy + ix] = QFBaseBF16x8::acc(acc[nrc_x*iy + ix], yv, xv[ix]);
        }
    }
    for (int iy = 0; iy < nrc_y; ++iy) for (int ix = 0; ix < nrc_x; ++ix) info.store(ix0+ix, iy, QFBaseBF16x8::hsum(acc[nrc_x*iy+ix]));
}

template <int nrc_y>
void mul_mat_fX_fY_Tx8(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    constexpr int k_nx = nrc_y <= 2 ? 8 : 5;
    const char * cx = (const char *)vx;
    for (int ix = 0; ix < nrc_x/k_nx; ++ix) {
        mul_mat_Qx_Qy_MxNx8<nrc_y, k_nx>(n, cx, bx, ix*k_nx, info);
    }
    int last_x = k_nx*(nrc_x/k_nx);
    if (last_x == nrc_x) return;
    int nx = nrc_x - last_x;
    if constexpr (nrc_y <= 2) {
        if (nx >= 4) {
            mul_mat_Qx_Qy_MxNx8<nrc_y, 4>(n, cx, bx, last_x, info);
            last_x += 4;
            if (last_x == nrc_x) return;
            nx = nrc_x - last_x;
        }
    }
    switch (nx) {
        case 1: mul_mat_Qx_Qy_MxNx8<nrc_y, 1>(n, cx, bx, last_x, info); break;
        case 2: mul_mat_Qx_Qy_MxNx8<nrc_y, 2>(n, cx, bx, last_x, info); break;
        case 3: mul_mat_Qx_Qy_MxNx8<nrc_y, 3>(n, cx, bx, last_x, info); break;
        case 4: mul_mat_Qx_Qy_MxNx8<nrc_y, 4>(n, cx, bx, last_x, info); break;
    }
}
#endif


#if defined __AVX512F__ && !defined __AVX512BF16__
template <int nrc_y, int np>
static void mul_mat_bf16_r16_f32_T(int n, const char * cx, size_t bx, int ix0, const DataInfo& info) {
    const __m512i odd = _mm512_set1_epi32(0xffff0000);
    const float * y[nrc_y];
    static_for<nrc_y>([&](const int iy) { y[iy] = (const float *)info.src1_row(iy); });
    const ggml_bf16_t * x[np];
    static_for<np>([&](const int ip) { x[ip] = (const ggml_bf16_t *)(cx + (ix0 + 16*ip)*bx); });
    __m512 acc[np*nrc_y] = {};
    __m512 x0[np], x1[np];
    for (int i = 0; i < n; i += 2) {
        static_for<np>([&](const int ip) {
            auto v = _mm512_loadu_si512((const __m512i *)(x[ip] + 16*i));
            x0[ip] = _mm512_castsi512_ps(_mm512_slli_epi32(v, 16));
            x1[ip] = _mm512_castsi512_ps(_mm512_and_si512(v, odd));
        });
        static_for<nrc_y>([&](const int iy) {
            auto vy = _mm512_set1_ps(y[iy][i]);
            static_for<np>([&](const int ip) { acc[np*iy + ip] = _mm512_fmadd_ps(vy, x0[ip], acc[np*iy + ip]); });
        });
        static_for<nrc_y>([&](const int iy) {
            auto vy = _mm512_set1_ps(y[iy][i+1]);
            static_for<np>([&](const int ip) { acc[np*iy + ip] = _mm512_fmadd_ps(vy, x1[ip], acc[np*iy + ip]); });
        });
    }
    static_for<nrc_y>([&](const int iy) {
        static_for<np>([&](const int ip) { info.store(ix0 + 16*ip, iy, acc[np*iy + ip]); });
    });
}

template <int nrc_y>
static void mul_mat_bf16_r16_f32(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%16 == 0);
    int ix = 0;
    for (; ix + 32 <= nrc_x; ix += 32) mul_mat_bf16_r16_f32_T<nrc_y, 2>(n, (const char *)vx, bx, ix, info);
    if (ix < nrc_x) mul_mat_bf16_r16_f32_T<nrc_y, 1>(n, (const char *)vx, bx, ix, info);
}

void set_mul_mat_bf16_r16_f32(std::array<mul_mat_t, IQK_MAX_NY>& funcs) {
    funcs[0] = mul_mat_bf16_r16_f32<1>;
    funcs[1] = mul_mat_bf16_r16_f32<2>;
    funcs[2] = mul_mat_bf16_r16_f32<3>;
    funcs[3] = mul_mat_bf16_r16_f32<4>;
    funcs[4] = mul_mat_bf16_r16_f32<5>;
    funcs[5] = mul_mat_bf16_r16_f32<6>;
    funcs[6] = mul_mat_bf16_r16_f32<7>;
    funcs[7] = mul_mat_bf16_r16_f32<8>;
}
#endif

template <typename FloatX, typename FloatY>
void set_mul_mat_f(std::array<mul_mat_t, IQK_MAX_NY>& funcs) {
    for (auto& f : funcs) f = nullptr;
    funcs[0] = mul_mat_fX_fY_T<1, FloatX, FloatY>;
    funcs[1] = mul_mat_fX_fY_T<2, FloatX, FloatY>;
    funcs[2] = mul_mat_fX_fY_T<3, FloatX, FloatY>;
    funcs[3] = mul_mat_fX_fY_T<4, FloatX, FloatY>;
    funcs[4] = mul_mat_fX_fY_T<5, FloatX, FloatY>;
#ifndef __AVX512F__
    funcs[5] = mul_mat_fX_fY_T<6, FloatX, FloatY>;
#endif
}

#ifdef __AVX512BF16__
void set_mul_mat_bf16(std::array<mul_mat_t, IQK_MAX_NY>& funcs) {
    for (auto& f : funcs) f = nullptr;
    funcs[0] = mul_mat_fX_fY_T<1>;
    funcs[1] = mul_mat_fX_fY_T<2>;
    funcs[2] = mul_mat_fX_fY_T<3>;
    funcs[3] = mul_mat_fX_fY_T<4>;
    funcs[4] = mul_mat_fX_fY_T<5>;
}
void set_mul_mat_bf16x8(std::array<mul_mat_t, IQK_MAX_NY>& funcs) {
    for (auto& f : funcs) f = nullptr;
    funcs[0] = mul_mat_fX_fY_Tx8<1>;
    funcs[1] = mul_mat_fX_fY_Tx8<2>;
    funcs[2] = mul_mat_fX_fY_Tx8<3>;
    funcs[3] = mul_mat_fX_fY_Tx8<4>;
    funcs[4] = mul_mat_fX_fY_Tx8<5>;
}
void set_mul_mat_bf16_r16(std::array<mul_mat_t, IQK_MAX_NY>& funcs) {
    for (auto& f : funcs) f = nullptr;
    funcs[0] = mul_mat_bf16_r16_bf16<1>;
    funcs[1] = mul_mat_bf16_r16_bf16<2>;
    funcs[2] = mul_mat_bf16_r16_bf16<3>;
    funcs[3] = mul_mat_bf16_r16_bf16<4>;
    funcs[4] = mul_mat_bf16_r16_bf16<5>;
    funcs[5] = mul_mat_bf16_r16_bf16<6>;
    funcs[6] = mul_mat_bf16_r16_bf16<7>;
    funcs[7] = mul_mat_bf16_r16_bf16<8>;
}
#endif

} // namespace

#ifdef __AVX512F__
bool iqk_convert_bf16_r16(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    if (n%16 || nrc_x%16) return false;
    __m512i * y = (__m512i *)vy;
    __m512i a[16], b[16];
    for (int ix = 0; ix < nrc_x; ix += 16) {
        const char * cx = (const char *)vx + ix*bx;
        for (int i = 0; i < n; i += 32) {
            const bool full = i + 32 <= n;
            for (int k = 0; k < 16; ++k) {
                a[k] = _mm512_maskz_loadu_epi32(full ? 0xffff : 0x00ff, (const ggml_bf16_t *)(cx + k*bx) + i);
            }
            for (int k = 0; k < 16; k += 2) {
                b[k+0] = _mm512_unpacklo_epi32(a[k], a[k+1]);
                b[k+1] = _mm512_unpackhi_epi32(a[k], a[k+1]);
            }
            for (int k = 0; k < 16; k += 4) {
                a[k+0] = _mm512_unpacklo_epi64(b[k+0], b[k+2]);
                a[k+1] = _mm512_unpackhi_epi64(b[k+0], b[k+2]);
                a[k+2] = _mm512_unpacklo_epi64(b[k+1], b[k+3]);
                a[k+3] = _mm512_unpackhi_epi64(b[k+1], b[k+3]);
            }
            for (int k = 0; k < 4; ++k) {
                auto t0 = _mm512_shuffle_i32x4(a[k+0], a[k+ 4], 0x88);
                auto t1 = _mm512_shuffle_i32x4(a[k+0], a[k+ 4], 0xdd);
                auto t2 = _mm512_shuffle_i32x4(a[k+8], a[k+12], 0x88);
                auto t3 = _mm512_shuffle_i32x4(a[k+8], a[k+12], 0xdd);
                _mm512_storeu_si512(y + k + 0, _mm512_shuffle_i32x4(t0, t2, 0x88));
                _mm512_storeu_si512(y + k + 4, _mm512_shuffle_i32x4(t1, t3, 0x88));
                if (full) {
                    _mm512_storeu_si512(y + k +  8, _mm512_shuffle_i32x4(t0, t2, 0xdd));
                    _mm512_storeu_si512(y + k + 12, _mm512_shuffle_i32x4(t1, t3, 0xdd));
                }
            }
            y += full ? 16 : 8;
        }
    }
    return true;
}
#endif

template <int nrc_y>
void mul_mat_f16_r8_f32(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    constexpr int k_step = 8;
    GGML_ASSERT(nrc_x % 16 == 0);
    GGML_ASSERT(n % k_step == 0);
    int nb = n/k_step;
    QFT<float, nrc_y> y(info);

    QFBase::Acc acc[2*nrc_y] = {};

    for (int ix = 0; ix < nrc_x; ix += 16) {
        auto cx1 = (const char *)vx + (ix + 0)*bx;
        auto cx2 = (const char *)vx + (ix + 8)*bx;
        for (int i = 0; i < nb; ++i) {
            _Pragma("GCC unroll 8")
            for (int k = 0; k < 8; ++k) {
                auto val1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)cx1 + 8*i + k));
                auto val2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)cx2 + 8*i + k));
                _Pragma("GCC unroll 8")
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto fy = _mm256_broadcast_ss(y.y[iy] + 8*i + k);
                    acc[2*iy+0] = _mm256_fmadd_ps(val1, fy, acc[2*iy+0]);
                    acc[2*iy+1] = _mm256_fmadd_ps(val2, fy, acc[2*iy+1]);
                }
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix+0, iy, acc[2*iy+0]);
            info.store(ix+8, iy, acc[2*iy+1]);
            acc[2*iy] = acc[2*iy+1] = _mm256_setzero_ps();
        }
    }
}

bool iqk_set_kernels_float(int ne00, int typeA, int typeB, std::array<mul_mat_t, IQK_MAX_NY>& kernels) {

    if (typeA == GGML_TYPE_F16_R8) {
        if (typeB == GGML_TYPE_F32 && ne00 % 8 == 0) {
            kernels[0] = mul_mat_f16_r8_f32<1>;
            kernels[1] = mul_mat_f16_r8_f32<2>;
            kernels[2] = mul_mat_f16_r8_f32<3>;
            kernels[3] = mul_mat_f16_r8_f32<4>;
            kernels[4] = mul_mat_f16_r8_f32<5>;
            kernels[5] = mul_mat_f16_r8_f32<6>;
            kernels[6] = kernels[7] = nullptr;
            return true;
        }
        return false;
    }
    if (typeA == GGML_TYPE_BF16) {
        if (ne00 % 8 || ne00 < QFBase::k_step) return false;
        switch (typeB) {
#ifdef __AVX512BF16__
            case GGML_TYPE_BF16: {
                if (ne00 % 16 == 0) {
                    set_mul_mat_bf16(kernels);
                } else {
                    set_mul_mat_bf16x8(kernels);
                }
            } break;
#else
            case GGML_TYPE_BF16: set_mul_mat_f<ggml_bf16_t, ggml_bf16_t>(kernels); break;
            case GGML_TYPE_F32:  set_mul_mat_f<ggml_bf16_t, float>(kernels);       break;
#endif
            default: return false;
        }
        return true;
    }

    if (typeA == GGML_TYPE_BF16_R16) {
        if (ne00 % 16) return false;
        switch (typeB) {
#ifdef __AVX512BF16__
            case GGML_TYPE_BF16: set_mul_mat_bf16_r16(kernels); break;
#elif defined __AVX512F__
            case GGML_TYPE_F32: set_mul_mat_bf16_r16_f32(kernels); break;
#endif
            default: return false;
        }
        return true;
    }

    if (typeA == GGML_TYPE_F16 || typeA == GGML_TYPE_F32) {
        if (ne00 % 4 || ne00 < QFBase::k_step) return false;
    }
    if (typeA == GGML_TYPE_F16) {
        switch (typeB) {
            case GGML_TYPE_F16: set_mul_mat_f<ggml_half, ggml_half>(kernels); break;
            case GGML_TYPE_F32: set_mul_mat_f<ggml_half, float>(kernels);     break;
            default: return false;
        }
        return true;
    }
    if (typeA == GGML_TYPE_F32) {
        switch (typeB) {
            case GGML_TYPE_F16: set_mul_mat_f<float, ggml_half>(kernels); break;
            case GGML_TYPE_F32: set_mul_mat_f<float, float>(kernels);     break;
            default: return false;
        }
        return true;
    }

    return false;

}

void iqk_gemm_default_floats(int D, int nq, const char * cx, size_t bx, DataInfo& info, int k_step) {
    using q_float = float;
#ifdef HAVE_FANCY_SIMD
    constexpr int nrc_q = 8;
    constexpr int nrc_k = 8;
#else
    // somewhat surprisingly, nrc_q = 4, nrc_k = 8 is better than nrc_q = 8, nrc_k = 4
    constexpr int nrc_q = 4;
    constexpr int nrc_k = 8;
#endif
    GGML_ASSERT(k_step%nrc_k == 0);
    int qrem = nq - nrc_q*(nq/nrc_q);
    for (int iq = 0; iq < nq/nrc_q; ++iq) {
        for (int ik = 0; ik < k_step/nrc_k; ++ik) {
            mul_mat_Qx_Qy_MxN_fa4<QFT<float, nrc_q>, QFT<ggml_half, nrc_k>>(D, cx, bx, ik*nrc_k, info);
        }
        info.cur_y += nrc_q;
    }
    if (qrem > 0) {
        switch (qrem) {
            case 1: {
                for (int ik = 0; ik < k_step/nrc_k; ++ik) {
                    mul_mat_Qx_Qy_MxN_fa4<QFT<q_float, 1>, QFT<ggml_half, nrc_k>>(D, cx, bx, ik*nrc_k, info);
                }
            } break;
            case 2: {
                for (int ik = 0; ik < k_step/nrc_k; ++ik) {
                    mul_mat_Qx_Qy_MxN_fa4<QFT<q_float, 2>, QFT<ggml_half, nrc_k>>(D, cx, bx, ik*nrc_k, info);
                }
            } break;
            case 3: {
                for (int ik = 0; ik < k_step/nrc_k; ++ik) {
                    mul_mat_Qx_Qy_MxN_fa4<QFT<q_float, 3>, QFT<ggml_half, nrc_k>>(D, cx, bx, ik*nrc_k, info);
                }
            } break;
#ifdef HAVE_FANCY_SIMD
            case 4: {
                for (int ik = 0; ik < k_step/nrc_k; ++ik) {
                    mul_mat_Qx_Qy_MxN_fa4<QFT<q_float, 4>, QFT<ggml_half, nrc_k>>(D, cx, bx, ik*nrc_k, info);
                }
            } break;
            case 5: {
                for (int ik = 0; ik < k_step/nrc_k; ++ik) {
                    mul_mat_Qx_Qy_MxN_fa4<QFT<q_float, 5>, QFT<ggml_half, nrc_k>>(D, cx, bx, ik*nrc_k, info);
                }
            } break;
            case 6: {
                for (int ik = 0; ik < k_step/nrc_k; ++ik) {
                    mul_mat_Qx_Qy_MxN_fa4<QFT<q_float, 6>, QFT<ggml_half, nrc_k>>(D, cx, bx, ik*nrc_k, info);
                }
            } break;
            case 7: {
                for (int ik = 0; ik < k_step/nrc_k; ++ik) {
                    mul_mat_Qx_Qy_MxN_fa4<QFT<q_float, 7>, QFT<ggml_half, nrc_k>>(D, cx, bx, ik*nrc_k, info);
                }
            } break;
#endif
        }
    }
}

#else
// ----------------------------------- __aarch64__ -----------------------------------------------

namespace {

struct QF16Base {
    constexpr static int k_step = 8;
    using Data = float16x8_t;
    using Acc  = float16x8_t;
    static inline Data load(const __fp16 * x) { return vld1q_f16(x); }
    static inline Data load4(const __fp16 * x) { return vcombine_f16(vld1_f16(x), vdup_n_f16(0)); }
    static inline Acc acc(Acc prev, const Data& y, const Data& x) {
        return vfmaq_f16(prev, y, x);
    }
    static inline Acc acc_first(const Data& y, const Data& x) {
        return vmulq_f16(y, x);
    }
    //constexpr static int k_step = 16;
    //using Data = float16x8x2_t;
    //static inline Data load(const __fp16 * x) { return vld1q_f16_x2(x); }
    //static inline Acc acc(Acc prev, const Data& y, const Data& x) {
    //    return vfmaq_f16(vfmaq_f16(prev, y.val[0], x.val[0]), y.val[1], x.val[1]);
    //}
    //static inline Acc acc_first(const Data& y, const Data& x) {
    //    return vfmaq_f16(vmulq_f16(y.val[0], x.val[0]), y.val[1], x.val[1]);
    //}
    static inline float hsum(Acc acc) {
        float32x4_t sum = vcvt_f32_f16(vadd_f16(vget_low_f16(acc), vget_high_f16(acc)));
        return vaddvq_f32(sum);
    }
};
template <int nrc> struct QF16 final : public QF16Base {
    using Base = QF16Base;
    constexpr static int nrc_y = nrc;
    QF16(const DataInfo& info) {
        for (int iy = 0; iy < nrc_y; ++iy) y[iy] = (const __fp16 *)info.src1_row(iy);
    }
    QF16(const char * cx, size_t bx) {
        for (int iy = 0; iy < nrc_y; ++iy) y[iy] = (const __fp16 *)(cx + iy*bx);
    }
    IQK_ALWAYS_INLINE Data load1(int iy, int i) const { return load(y[iy] + k_step*i); }
    IQK_ALWAYS_INLINE Data load_tail(int iy, int i) const { return load4(y[iy] + 4*i); }
    IQK_ALWAYS_INLINE float16x8x4_t loadx(int iy, int i) const { return vld1q_f16_x4(y[iy] + 4*k_step*i); }
    const __fp16 * y[nrc_y];
};

struct QBF16Base {
    constexpr static int k_step = 4;
    using Data = float32x4_t;
    using Acc  = float32x4_t;
    static inline Data load(const uint16_t * x) { return vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vld1_u16(x)), 16)); }
    static inline Data load4(const uint16_t * x) { return load(x); }
    static inline Acc acc(Acc prev, const Data& y, const Data& x) {
        return vfmaq_f32(prev, y, x);
    }
    static inline Acc acc_first(const Data& y, const Data& x) {
        return vmulq_f32(y, x);
    }
    static inline float hsum(Acc acc) { return vaddvq_f32(acc); }
};
template <int nrc> struct QBF16 final : public QBF16Base {
    using Base = QBF16Base;
    constexpr static int nrc_y = nrc;
    QBF16(const DataInfo& info) {
        for (int iy = 0; iy < nrc_y; ++iy) y[iy] = (const uint16_t *)info.src1_row(iy);
    }
    QBF16(const char * cx, size_t bx) {
        for (int iy = 0; iy < nrc_y; ++iy) y[iy] = (const uint16_t *)(cx + iy*bx);
    }
    IQK_ALWAYS_INLINE Data load1(int iy, int i) const { return load(y[iy] + k_step*i); }
    IQK_ALWAYS_INLINE Data load_tail(int iy, int i) const { return load(y[iy] + 4*i); }
    const uint16_t * y[nrc_y];
};

#if defined(__ARM_FEATURE_BF16)
struct QBF16DotBase {
    constexpr static int k_step = 8;
    using Data = bfloat16x8_t;
    using Acc = float32x4_t;
    static inline Data load(const uint16_t * x) { return vreinterpretq_bf16_u16(vld1q_u16(x)); }
    static inline Acc acc(Acc prev, const Data& y, const Data& x) { return vbfdotq_f32(prev, y, x); }
    static inline Acc acc_first(const Data& y, const Data& x) { return acc(vdupq_n_f32(0), y, x); }
    static inline float hsum(Acc acc) { return vaddvq_f32(acc); }
};
template <int nrc> struct QBF16Dot final : public QBF16DotBase {
    using Base = QBF16DotBase;
    constexpr static int nrc_y = nrc;
    QBF16Dot(const DataInfo& info) {
        for (int iy = 0; iy < nrc_y; ++iy) y[iy] = (const uint16_t *)info.src1_row(iy);
    }
    QBF16Dot(const char * cx, size_t bx) {
        for (int iy = 0; iy < nrc_y; ++iy) y[iy] = (const uint16_t *)(cx + iy*bx);
    }
    IQK_ALWAYS_INLINE Data load1(int iy, int i) const { return load(y[iy] + k_step*i); }
    IQK_ALWAYS_INLINE Data load_tail(int iy, int i) const {
        return vreinterpretq_bf16_u16(vcombine_u16(vld1_u16(y[iy] + 4*i), vdup_n_u16(0)));
    }
    const uint16_t * y[nrc_y];
};
#endif

struct QF32Base {
    constexpr static int k_step = 4;
    using Data = float32x4_t;
    using Acc  = float32x4_t;
    static inline Data load(const float * x) { return vld1q_f32(x); }
    static inline Data load4(const float * x) { return load(x); }
    static inline Acc acc(Acc prev, const Data& y, const Data& x) { return vfmaq_f32(prev, y, x); }
    static inline Acc acc_first(const Data& y, const Data& x) { return vmulq_f32(y, x); }
    static inline float hsum(Acc acc) { return vaddvq_f32(acc); }
};
template <int nrc> struct QF32 final : public QF32Base {
    using Base = QF32Base;
    constexpr static int nrc_y = nrc;
    QF32(const DataInfo& info) {
        for (int iy = 0; iy < nrc_y; ++iy) y[iy] = (const float *)info.src1_row(iy);
    }
    QF32(const char * cx, size_t bx) {
        for (int iy = 0; iy < nrc_y; ++iy) y[iy] = (const float *)(cx + iy*bx);
    }
    IQK_ALWAYS_INLINE Data load1(int iy, int i) const { return load(y[iy] + k_step*i); }
    IQK_ALWAYS_INLINE Data load_tail(int iy, int i) const { return load(y[iy] + 4*i); }
    const float * y[nrc_y];
};

template <typename Qy, typename Qx, bool is_multiple_of_k_step>
IQK_NOINLINE void mul_mat_Qx_Qy_NxN(int n, const char * cx, size_t bx, int ix0, const DataInfo& info) {
    GGML_ASSERT(Qx::Base::k_step == Qy::Base::k_step);
    int nb = n/Qx::Base::k_step;
    Qy y(info);
    Qx x(cx + ix0*bx, bx);
    typename Qx::Base::Data xv[Qx::nrc_y];
    typename Qx::Base::Acc  acc[Qx::nrc_y*Qy::nrc_y];
    auto yv = y.load1(0, 0);
    for (int ix = 0; ix < Qx::nrc_y; ++ix) {
        xv[ix] = x.load1(ix, 0);
        acc[ix] = Qx::Base::acc_first(yv, xv[ix]);
    }
    for (int iy = 1; iy < Qy::nrc_y; ++iy) {
        yv = y.load1(iy, 0);
        for (int ix = 0; ix < Qx::nrc_y; ++ix) acc[Qx::nrc_y*iy + ix] = Qx::Base::acc_first(yv, xv[ix]);
    }
    for (int i = 1; i < nb; ++i) {
        yv = y.load1(0, i);
        for (int ix = 0; ix < Qx::nrc_y; ++ix) {
            xv[ix] = x.load1(ix, i);
            acc[ix] = Qx::Base::acc(acc[ix], yv, xv[ix]);
        }
        for (int iy = 1; iy < Qy::nrc_y; ++iy) {
            yv = y.load1(iy, i);
            for (int ix = 0; ix < Qx::nrc_y; ++ix) acc[Qx::nrc_y*iy + ix] = Qx::Base::acc(acc[Qx::nrc_y*iy + ix], yv, xv[ix]);
        }
    }
    if constexpr (Qx::Base::k_step > 4 && !is_multiple_of_k_step) {
        int nb4 = n/4;
        for (int i = (Qx::Base::k_step/4)*nb; i < nb4; ++i) {
            yv = y.load_tail(0, i);
            for (int ix = 0; ix < Qx::nrc_y; ++ix) {
                xv[ix] = x.load_tail(ix, i);
                acc[ix] = Qx::Base::acc(acc[ix], yv, xv[ix]);
            }
            for (int iy = 1; iy < Qy::nrc_y; ++iy) {
                yv = y.load_tail(iy, i);
                for (int ix = 0; ix < Qx::nrc_y; ++ix) acc[Qx::nrc_y*iy + ix] = Qx::Base::acc(acc[Qx::nrc_y*iy + ix], yv, xv[ix]);
            }
        }
    }
    for (int iy = 0; iy < Qy::nrc_y; ++iy) for (int ix = 0; ix < Qx::nrc_y; ++ix) info.store(ix0+ix, iy, Qx::Base::hsum(acc[Qx::nrc_y*iy+ix]));
}

template <int nrc_y, int nrc_x, bool is_multiple_of_k_step>
IQK_NOINLINE void mul_mat_f16_f16_NxN(int n, const char * cx, size_t bx, int ix0, const DataInfo& info) {
    assert(!is_multiple_of_k_step || n%QF16Base::k_step == 0);
    int nb = n/QF16Base::k_step;
    QF16<nrc_y> y(info);
    QF16<nrc_x> x(cx + ix0*bx, bx);
    QF16Base::Data xv[nrc_x];
    QF16Base::Acc  acc[nrc_x*nrc_y];
    QF16Base::Data yv;
    if constexpr (is_multiple_of_k_step) {
        auto yv = y.load1(0, 0);
        for (int ix = 0; ix < nrc_x; ++ix) {
            xv[ix] = x.load1(ix, 0);
            acc[ix] = QF16Base::acc_first(yv, xv[ix]);
        }
        for (int iy = 1; iy < nrc_y; ++iy) {
            yv = y.load1(iy, 0);
            for (int ix = 0; ix < nrc_x; ++ix) acc[nrc_x*iy + ix] = QF16Base::acc_first(yv, xv[ix]);
        }
        for (int i = 1; i < nb; ++i) {
            yv = y.load1(0, i);
            for (int ix = 0; ix < nrc_x; ++ix) {
                xv[ix] = x.load1(ix, i);
                acc[ix] = QF16Base::acc(acc[ix], yv, xv[ix]);
            }
            for (int iy = 1; iy < nrc_y; ++iy) {
                yv = y.load1(iy, i);
                for (int ix = 0; ix < nrc_x; ++ix) acc[nrc_x*iy + ix] = QF16Base::acc(acc[nrc_x*iy + ix], yv, xv[ix]);
            }
        }
    } else {
        if (nb == 0) {
            for (int i = 0; i < nrc_x*nrc_y; ++i) acc[i] = vdupq_n_f16(0);
        } else {
            yv = y.load1(0, 0);
            for (int ix = 0; ix < nrc_x; ++ix) {
                xv[ix] = x.load1(ix, 0);
                acc[ix] = QF16Base::acc_first(yv, xv[ix]);
            }
            for (int iy = 1; iy < nrc_y; ++iy) {
                yv = y.load1(iy, 0);
                for (int ix = 0; ix < nrc_x; ++ix) acc[nrc_x*iy + ix] = QF16Base::acc_first(yv, xv[ix]);
            }
        }
        for (int i = 1; i < nb; ++i) {
            yv = y.load1(0, i);
            for (int ix = 0; ix < nrc_x; ++ix) {
                xv[ix] = x.load1(ix, i);
                acc[ix] = QF16Base::acc(acc[ix], yv, xv[ix]);
            }
            for (int iy = 1; iy < nrc_y; ++iy) {
                yv = y.load1(iy, i);
                for (int ix = 0; ix < nrc_x; ++ix) acc[nrc_x*iy + ix] = QF16Base::acc(acc[nrc_x*iy + ix], yv, xv[ix]);
            }
        }
        int nb4 = n/4;
        for (int i = (QF16Base::k_step/4)*nb; i < nb4; ++i) {
            yv = y.load_tail(0, i);
            for (int ix = 0; ix < nrc_x; ++ix) {
                xv[ix] = x.load_tail(ix, i);
                acc[ix] = QF16Base::acc(acc[ix], yv, xv[ix]);
            }
            for (int iy = 1; iy < nrc_y; ++iy) {
                yv = y.load_tail(iy, i);
                for (int ix = 0; ix < nrc_x; ++ix) acc[nrc_x*iy + ix] = QF16Base::acc(acc[nrc_x*iy + ix], yv, xv[ix]);
            }
        }
    }
    for (int iy = 0; iy < nrc_y; ++iy) for (int ix = 0; ix < nrc_x; ++ix) info.store(ix0+ix, iy, QF16Base::hsum(acc[nrc_x*iy+ix]));
}

template <typename Qy, template<int> typename Qx>
void mul_mat_Qx_Qy_T(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(n%4 == 0);
    constexpr int k_nx = 5;
    const char * cx = (const char *)vx;
    if (n%Qx<k_nx>::Base::k_step == 0) {
        for (int ix = 0; ix < nrc_x/k_nx; ++ix) {
            mul_mat_Qx_Qy_NxN<Qy, Qx<k_nx>, true>(n, cx, bx, ix*k_nx, info);
        }
        int last_x = k_nx*(nrc_x/k_nx);
        if (last_x == nrc_x) return;
        int nx = nrc_x - last_x;
        switch (nx) {
            case 1: mul_mat_Qx_Qy_NxN<Qy, Qx<1>, true>(n, cx, bx, last_x, info); break;
            case 2: mul_mat_Qx_Qy_NxN<Qy, Qx<2>, true>(n, cx, bx, last_x, info); break;
            case 3: mul_mat_Qx_Qy_NxN<Qy, Qx<3>, true>(n, cx, bx, last_x, info); break;
            case 4: mul_mat_Qx_Qy_NxN<Qy, Qx<4>, true>(n, cx, bx, last_x, info); break;
        }
    } else {
        for (int ix = 0; ix < nrc_x/k_nx; ++ix) {
            mul_mat_Qx_Qy_NxN<Qy, Qx<k_nx>, false>(n, cx, bx, ix*k_nx, info);
        }
        int last_x = k_nx*(nrc_x/k_nx);
        if (last_x == nrc_x) return;
        int nx = nrc_x - last_x;
        switch (nx) {
            case 1: mul_mat_Qx_Qy_NxN<Qy, Qx<1>, false>(n, cx, bx, last_x, info); break;
            case 2: mul_mat_Qx_Qy_NxN<Qy, Qx<2>, false>(n, cx, bx, last_x, info); break;
            case 3: mul_mat_Qx_Qy_NxN<Qy, Qx<3>, false>(n, cx, bx, last_x, info); break;
            case 4: mul_mat_Qx_Qy_NxN<Qy, Qx<4>, false>(n, cx, bx, last_x, info); break;
        }
    }
}

template <int nrc_y>
void mul_mat_f16_f16_T(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(n%4 == 0);
    constexpr int k_nx = 5;
    const char * cx = (const char *)vx;
    if (n%QF16Base::k_step == 0) {
        for (int ix = 0; ix < nrc_x/k_nx; ++ix) {
            mul_mat_f16_f16_NxN<nrc_y, k_nx, true>(n, cx, bx, ix*k_nx, info);
        }
        int last_x = k_nx*(nrc_x/k_nx);
        if (last_x == nrc_x) return;
        int nx = nrc_x - last_x;
        switch (nx) {
            case 1: mul_mat_f16_f16_NxN<nrc_y, 1, true>(n, cx, bx, last_x, info); break;
            case 2: mul_mat_f16_f16_NxN<nrc_y, 2, true>(n, cx, bx, last_x, info); break;
            case 3: mul_mat_f16_f16_NxN<nrc_y, 3, true>(n, cx, bx, last_x, info); break;
            case 4: mul_mat_f16_f16_NxN<nrc_y, 4, true>(n, cx, bx, last_x, info); break;
        }
    } else {
        for (int ix = 0; ix < nrc_x/k_nx; ++ix) {
            mul_mat_f16_f16_NxN<nrc_y, k_nx, false>(n, cx, bx, ix*k_nx, info);
        }
        int last_x = k_nx*(nrc_x/k_nx);
        if (last_x == nrc_x) return;
        int nx = nrc_x - last_x;
        switch (nx) {
            case 1: mul_mat_f16_f16_NxN<nrc_y, 1, false>(n, cx, bx, last_x, info); break;
            case 2: mul_mat_f16_f16_NxN<nrc_y, 2, false>(n, cx, bx, last_x, info); break;
            case 3: mul_mat_f16_f16_NxN<nrc_y, 3, false>(n, cx, bx, last_x, info); break;
            case 4: mul_mat_f16_f16_NxN<nrc_y, 4, false>(n, cx, bx, last_x, info); break;
        }
    }
}

template <int nrc_x, bool is_multiple_of_k_step>
IQK_NOINLINE void mul_mat_f16_f16_Nx1(int n, const char * cx, size_t bx, int ix0, const DataInfo& info) {
    assert(!is_multiple_of_k_step || n%QF16Base::k_step == 0);
    int nb = n/QF16Base::k_step;
    QF16<1> y(info);
    QF16<nrc_x> x(cx + ix0*bx, bx);
    QF16Base::Acc  acc[4*nrc_x];
    if (nb < 4) {
        for (int i = 0; i < 4*nrc_x; ++i) acc[i] = vdupq_n_f16(0);
    } else {
        auto yv = y.loadx(0, 0);
        for (int ix = 0; ix < nrc_x; ++ix) {
            for (int k = 0; k < 4; ++k) {
                auto xv = x.load1(ix, k);
                acc[4*ix+k] = QF16Base::acc_first(yv.val[k], xv);
            }
        }
    }
    for (int i = 1; i < nb/4; ++i) {
        auto yv = y.loadx(0, i);
        for (int ix = 0; ix < nrc_x; ++ix) {
            for (int k = 0; k < 4; ++k) {
                auto xv = x.load1(ix, 4*i+k);
                acc[4*ix+k] = QF16Base::acc(acc[4*ix+k], yv.val[k], xv);
            }
        }
    }
    for (int i = 4*(nb/4); i < nb; ++i) {
        auto yv1 = y.load1(0, i);
        for (int ix = 0; ix < nrc_x; ++ix) {
            auto xv1 = x.load1(ix, i);
            acc[4*ix] = QF16Base::acc(acc[4*ix], yv1, xv1);
        }
    }
    if constexpr (!is_multiple_of_k_step) {
        int nb4 = n/4;
        for (int i = (QF16Base::k_step/4)*nb; i < nb4; ++i) {
            auto yv1 = y.load_tail(0, i);
            for (int ix = 0; ix < nrc_x; ++ix) {
                auto xv1 = x.load_tail(ix, i);
                acc[4*ix] = QF16Base::acc(acc[4*ix], yv1, xv1);
            }
        }
    }
    for (int ix = 0; ix < nrc_x; ++ix) {
        auto v1 = vaddq_f16(acc[4*ix+0], acc[4*ix+1]);
        auto v2 = vaddq_f16(acc[4*ix+2], acc[4*ix+3]);
        info.store(ix0+ix, 0, QF16Base::hsum(vaddq_f16(v1, v2)));
    }
}

// At least on my M2-Max the version below, which does the multiplication row-by-row, is faster.
// But let's keep this version commented out for now.
//void mul_mat_f16_f16_1(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
//    GGML_ASSERT(n%4 == 0);
//    constexpr int k_nx = 2;
//    const char * cx = (const char *)vx;
//    if (n%QF16Base::k_step == 0) {
//        for (int ix = 0; ix < nrc_x/k_nx; ++ix) {
//            mul_mat_f16_f16_Nx1<k_nx, true>(n, cx, bx, ix*k_nx, info);
//        }
//        int last_x = k_nx*(nrc_x/k_nx);
//        if (last_x == nrc_x) return;
//        int nx = nrc_x - last_x;
//        switch (nx) {
//            case 1: mul_mat_f16_f16_Nx1<1, true>(n, cx, bx, last_x, info); break;
//            //case 2: mul_mat_f16_f16_Nx1<2, true>(n, cx, bx, last_x, info); break;
//            //case 3: mul_mat_f16_f16_Nx1<3, true>(n, cx, bx, last_x, info); break;
//        }
//    } else {
//        for (int ix = 0; ix < nrc_x/k_nx; ++ix) {
//            mul_mat_f16_f16_Nx1<k_nx, false>(n, cx, bx, ix*k_nx, info);
//        }
//        int last_x = k_nx*(nrc_x/k_nx);
//        if (last_x == nrc_x) return;
//        int nx = nrc_x - last_x;
//        switch (nx) {
//            case 1: mul_mat_f16_f16_Nx1<1, false>(n, cx, bx, last_x, info); break;
//            //case 2: mul_mat_f16_f16_Nx1<2, false>(n, cx, bx, last_x, info); break;
//            //case 3: mul_mat_f16_f16_Nx1<3, false>(n, cx, bx, last_x, info); break;
//        }
//    }
//}

void mul_mat_f16_f16_1(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(n%4 == 0);
    const char * cx = (const char *)vx;
    if (n%QF16Base::k_step == 0) {
        for (int ix = 0; ix < nrc_x; ++ix) {
            mul_mat_f16_f16_Nx1<1, true>(n, cx, bx, ix, info);
        }
    } else {
        for (int ix = 0; ix < nrc_x; ++ix) {
            mul_mat_f16_f16_Nx1<1, false>(n, cx, bx, ix, info);
        }
    }
}

template <int nrc_y>
void mul_mat_f16_r8_f16(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    constexpr int k_step = 8;
    GGML_ASSERT(nrc_x % 16 == 0);
    GGML_ASSERT(n % k_step == 0);
    int nb = n/k_step;

    const float16_t * y[nrc_y];
    for (int j = 0; j < nrc_y; ++j) y[j] = (const float16_t *)info.src1_row(j);

    float16x8_t acc[2*nrc_y] = {};

    for (int ix = 0; ix < nrc_x; ix += 16) {
        auto cx1 = (const float16_t *)((const char *)vx + (ix + 0)*bx);
        auto cx2 = (const float16_t *)((const char *)vx + (ix + 8)*bx);
        for (int i = 0; i < nb; ++i) {
            //auto qx1 = vld1q_f16_x4(cx1 + 64*i);
            //auto qx2 = vld1q_f16_x4(cx1 + 64*i + 32);
            //auto qx3 = vld1q_f16_x4(cx2 + 64*i);
            //auto qx4 = vld1q_f16_x4(cx2 + 64*i + 32);
            //_Pragma("GCC unroll 8")
            //for (int iy = 0; iy < nrc_y; ++iy) {
            //    auto fy = vld1q_f16(y[iy] + 8*i);
            //    acc[2*iy+0] = vfmaq_laneq_f16(acc[2*iy+0], qx1.val[0], fy, 0);
            //    acc[2*iy+1] = vfmaq_laneq_f16(acc[2*iy+1], qx3.val[0], fy, 0);
            //    acc[2*iy+0] = vfmaq_laneq_f16(acc[2*iy+0], qx1.val[1], fy, 1);
            //    acc[2*iy+1] = vfmaq_laneq_f16(acc[2*iy+1], qx3.val[1], fy, 1);
            //    acc[2*iy+0] = vfmaq_laneq_f16(acc[2*iy+0], qx1.val[2], fy, 2);
            //    acc[2*iy+1] = vfmaq_laneq_f16(acc[2*iy+1], qx3.val[2], fy, 2);
            //    acc[2*iy+0] = vfmaq_laneq_f16(acc[2*iy+0], qx1.val[3], fy, 3);
            //    acc[2*iy+1] = vfmaq_laneq_f16(acc[2*iy+1], qx3.val[3], fy, 3);
            //    acc[2*iy+0] = vfmaq_laneq_f16(acc[2*iy+0], qx2.val[0], fy, 4);
            //    acc[2*iy+1] = vfmaq_laneq_f16(acc[2*iy+1], qx4.val[0], fy, 4);
            //    acc[2*iy+0] = vfmaq_laneq_f16(acc[2*iy+0], qx2.val[1], fy, 5);
            //    acc[2*iy+1] = vfmaq_laneq_f16(acc[2*iy+1], qx4.val[1], fy, 5);
            //    acc[2*iy+0] = vfmaq_laneq_f16(acc[2*iy+0], qx2.val[2], fy, 6);
            //    acc[2*iy+1] = vfmaq_laneq_f16(acc[2*iy+1], qx4.val[2], fy, 6);
            //    acc[2*iy+0] = vfmaq_laneq_f16(acc[2*iy+0], qx2.val[3], fy, 7);
            //    acc[2*iy+1] = vfmaq_laneq_f16(acc[2*iy+1], qx4.val[3], fy, 7);
            //}
            auto qx1 = vld1q_f16_x4(cx1 + 64*i);
            auto qx3 = vld1q_f16_x4(cx2 + 64*i);
            _Pragma("GCC unroll 8")
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto fy = vld1q_f16(y[iy] + 8*i);
                acc[2*iy+0] = vfmaq_laneq_f16(acc[2*iy+0], qx1.val[0], fy, 0);
                acc[2*iy+1] = vfmaq_laneq_f16(acc[2*iy+1], qx3.val[0], fy, 0);
                acc[2*iy+0] = vfmaq_laneq_f16(acc[2*iy+0], qx1.val[1], fy, 1);
                acc[2*iy+1] = vfmaq_laneq_f16(acc[2*iy+1], qx3.val[1], fy, 1);
                acc[2*iy+0] = vfmaq_laneq_f16(acc[2*iy+0], qx1.val[2], fy, 2);
                acc[2*iy+1] = vfmaq_laneq_f16(acc[2*iy+1], qx3.val[2], fy, 2);
                acc[2*iy+0] = vfmaq_laneq_f16(acc[2*iy+0], qx1.val[3], fy, 3);
                acc[2*iy+1] = vfmaq_laneq_f16(acc[2*iy+1], qx3.val[3], fy, 3);
            }
            qx1 = vld1q_f16_x4(cx1 + 64*i + 32);
            qx3 = vld1q_f16_x4(cx2 + 64*i + 32);
            _Pragma("GCC unroll 8")
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto fy = vld1q_f16(y[iy] + 8*i);
                acc[2*iy+0] = vfmaq_laneq_f16(acc[2*iy+0], qx1.val[0], fy, 4);
                acc[2*iy+1] = vfmaq_laneq_f16(acc[2*iy+1], qx3.val[0], fy, 4);
                acc[2*iy+0] = vfmaq_laneq_f16(acc[2*iy+0], qx1.val[1], fy, 5);
                acc[2*iy+1] = vfmaq_laneq_f16(acc[2*iy+1], qx3.val[1], fy, 5);
                acc[2*iy+0] = vfmaq_laneq_f16(acc[2*iy+0], qx1.val[2], fy, 6);
                acc[2*iy+1] = vfmaq_laneq_f16(acc[2*iy+1], qx3.val[2], fy, 6);
                acc[2*iy+0] = vfmaq_laneq_f16(acc[2*iy+0], qx1.val[3], fy, 7);
                acc[2*iy+1] = vfmaq_laneq_f16(acc[2*iy+1], qx3.val[3], fy, 7);
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix+ 0, iy, vcvt_f32_f16(vget_low_f16(acc[2*iy])));
            info.store(ix+ 4, iy, vcvt_f32_f16(vget_high_f16(acc[2*iy])));
            info.store(ix+ 8, iy, vcvt_f32_f16(vget_low_f16(acc[2*iy+1])));
            info.store(ix+12, iy, vcvt_f32_f16(vget_high_f16(acc[2*iy+1])));
            acc[2*iy] = acc[2*iy+1] = vdupq_n_f16(0);
        }
    }
}

}

bool iqk_set_kernels_float(int ne00, int typeA, int typeB, std::array<mul_mat_t, IQK_MAX_NY>& kernels) {

    if (typeA == GGML_TYPE_F16_R8) {
        if (typeB == GGML_TYPE_F16 && ne00 % 8 == 0) {
            kernels[0] = mul_mat_f16_r8_f16<1>;
            kernels[1] = mul_mat_f16_r8_f16<2>;
            kernels[2] = mul_mat_f16_r8_f16<3>;
            kernels[3] = mul_mat_f16_r8_f16<4>;
            kernels[4] = mul_mat_f16_r8_f16<5>;
            kernels[5] = mul_mat_f16_r8_f16<6>;
            kernels[6] = mul_mat_f16_r8_f16<7>;
            kernels[7] = mul_mat_f16_r8_f16<8>;
            return true;
        }
        return false;
    }

    if (ne00%4 == 0) {

        if (typeA == GGML_TYPE_F16 && typeB == GGML_TYPE_F16) {
            for (auto& f : kernels) f = nullptr;
            kernels[0] = mul_mat_f16_f16_1;
            kernels[1] = mul_mat_f16_f16_T<2>;
            kernels[2] = mul_mat_f16_f16_T<3>;
            kernels[3] = mul_mat_f16_f16_T<4>;
            kernels[4] = mul_mat_f16_f16_T<5>;
            return true;
        }
#if defined(__ARM_FEATURE_BF16)
        else if (typeA == GGML_TYPE_BF16 && typeB == GGML_TYPE_BF16 && ne00 >= QBF16DotBase::k_step) {
            for (auto& f : kernels) f = nullptr;
            kernels[0] = mul_mat_Qx_Qy_T<QBF16Dot<1>, QBF16Dot>;
            kernels[1] = mul_mat_Qx_Qy_T<QBF16Dot<2>, QBF16Dot>;
            kernels[2] = mul_mat_Qx_Qy_T<QBF16Dot<3>, QBF16Dot>;
            kernels[3] = mul_mat_Qx_Qy_T<QBF16Dot<4>, QBF16Dot>;
            kernels[4] = mul_mat_Qx_Qy_T<QBF16Dot<5>, QBF16Dot>;
            return true;
        }
#endif
        else if (typeA == GGML_TYPE_BF16 && typeB == GGML_TYPE_F32) {
            for (auto& f : kernels) f = nullptr;
            kernels[0] = mul_mat_Qx_Qy_T<QF32<1>, QBF16>;
            kernels[1] = mul_mat_Qx_Qy_T<QF32<2>, QBF16>;
            kernels[2] = mul_mat_Qx_Qy_T<QF32<3>, QBF16>;
            kernels[3] = mul_mat_Qx_Qy_T<QF32<4>, QBF16>;
            kernels[4] = mul_mat_Qx_Qy_T<QF32<5>, QBF16>;
            return true;
        }

    }

    return false;

}

namespace {
template <int nrc_q>
inline void mm_helper(int D, int nq, const char * cx, size_t bx, DataInfo& info, int k_step) {
    constexpr int nrc_k = 6;
    int krem = k_step - nrc_k*(k_step/nrc_k);
    for (int iq = 0; iq < nq/nrc_q; ++iq) {
        for (int ik = 0; ik < k_step/nrc_k; ++ik) {
            mul_mat_f16_f16_NxN<nrc_q, nrc_k, true>(D, cx, bx, ik*nrc_k, info);
        }
        if (krem > 0) {
            switch (krem) {
                case  1: mul_mat_f16_f16_NxN<nrc_q, 1, true>(D, cx, bx, k_step - krem, info); break;
                case  2: mul_mat_f16_f16_NxN<nrc_q, 2, true>(D, cx, bx, k_step - krem, info); break;
                case  3: mul_mat_f16_f16_NxN<nrc_q, 3, true>(D, cx, bx, k_step - krem, info); break;
                case  4: mul_mat_f16_f16_NxN<nrc_q, 4, true>(D, cx, bx, k_step - krem, info); break;
                default: mul_mat_f16_f16_NxN<nrc_q, 5, true>(D, cx, bx, k_step - krem, info); break;
            }
        }
        info.cur_y += nrc_q;
    }
}
}

#if defined(__ARM_FEATURE_BF16)
void iqk_gemm_bf16_fa(int D, int nq, const char * cx, size_t bx, DataInfo& info, int k_step) {
    for (; nq >= 4; nq -= 4) {
        mul_mat_Qx_Qy_T<QBF16Dot<4>, QBF16Dot>(D, cx, bx, info, k_step);
        info.cur_y += 4;
    }
    switch (nq) {
        case 1: mul_mat_Qx_Qy_T<QBF16Dot<1>, QBF16Dot>(D, cx, bx, info, k_step); break;
        case 2: mul_mat_Qx_Qy_T<QBF16Dot<2>, QBF16Dot>(D, cx, bx, info, k_step); break;
        case 3: mul_mat_Qx_Qy_T<QBF16Dot<3>, QBF16Dot>(D, cx, bx, info, k_step); break;
    }
}
#endif

void iqk_gemm_default_floats(int D, int nq, const char * cx, size_t bx, DataInfo& info, int k_step) {
    constexpr int nrc_q = 4;
    mm_helper<nrc_q>(D, nq, cx, bx, info, k_step);
    if (int qrem = nq - nrc_q*(nq/nrc_q); qrem > 0) {
        switch (qrem) {
            case  1: mm_helper<1>(D, nq, cx, bx, info, k_step); break;
            case  2: mm_helper<2>(D, nq, cx, bx, info, k_step); break;
            default: mm_helper<3>(D, nq, cx, bx, info, k_step);
        }
    }
}

#endif

namespace {

#ifdef __x86_64__
using F8Base = QFBase;
#else
struct F8Base {
    constexpr static int k_step = 16;
    using Data = float32x4x4_t;
    static inline Data load(const float * x) {
        return {{vld1q_f32(x), vld1q_f32(x + 4), vld1q_f32(x + 8), vld1q_f32(x + 12)}};
    }
    static inline Data acc(Data a, const Data& x, const Data& y) {
        for (int i = 0; i < 4; ++i) a.val[i] = vfmaq_f32(a.val[i], x.val[i], y.val[i]);
        return a;
    }
    static inline float hsum(const Data& a) {
        return vaddvq_f32(vaddq_f32(vaddq_f32(a.val[0], a.val[1]), vaddq_f32(a.val[2], a.val[3])));
    }
};
#endif

struct F8 : F8Base {
    using Y = float;
    static inline float value(float y) { return y; }
    static inline float decode(uint8_t x) {
        const uint32_t mag = x & 127;
        float value = mag * (1.0f/512);
        uint32_t bits;
        memcpy(&bits, &value, sizeof(bits));
        if (mag >= 8) bits = (mag << 20) + (120u << 23);
        if (mag == 127) bits = 0x7fc00000;
        bits |= uint32_t(x & 128) << 24;
        memcpy(&value, &bits, sizeof(value));
        return value;
    }

#if defined __AVX512F__
    static inline Data zero() { return _mm512_setzero_ps(); }
    static inline Data decode(const uint8_t * x) {
        const auto q = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)x));
        const auto mag = _mm512_and_si512(q, _mm512_set1_epi32(127));
        const auto sign = _mm512_slli_epi32(_mm512_and_si512(q, _mm512_set1_epi32(128)), 24);
        auto v = _mm512_castsi512_ps(_mm512_add_epi32(_mm512_slli_epi32(mag, 20), _mm512_set1_epi32(120 << 23)));
        const auto sub = _mm512_mul_ps(_mm512_cvtepi32_ps(mag), _mm512_set1_ps(1.0f/512));
        v = _mm512_mask_mov_ps(v, _mm512_cmplt_epi32_mask(mag, _mm512_set1_epi32(8)), sub);
        v = _mm512_mask_mov_ps(v, _mm512_cmpeq_epi32_mask(mag, _mm512_set1_epi32(127)),
                _mm512_castsi512_ps(_mm512_set1_epi32(0x7fc00000)));
        return _mm512_castsi512_ps(_mm512_or_si512(_mm512_castps_si512(v), sign));
    }
    static inline void decode_bf16(const uint8_t * x, uint16_t * y) {
        _mm256_storeu_si256((__m256i *)y, _mm512_cvtepi32_epi16(_mm512_srli_epi32(_mm512_castps_si512(decode(x)), 16)));
    }
    static inline Data add(Data a, Data b) { return _mm512_add_ps(a, b); }
#elif defined __AVX2__
    static inline Data zero() { return _mm256_setzero_ps(); }
    static inline Data decode(const uint8_t * x) {
        const auto q = _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)x));
        auto bits = _mm_and_si128(_mm_slli_epi16(q, 7), _mm_set1_epi16(-16385));
        const auto nan = _mm_cmpeq_epi16(_mm_and_si128(bits, _mm_set1_epi16(0x7fff)), _mm_set1_epi16(0x3f80));
        bits = _mm_or_si128(bits, _mm_and_si128(nan, _mm_set1_epi16(0x7c00)));
        return _mm256_mul_ps(_mm256_cvtph_ps(bits), _mm256_set1_ps(256));
    }
    static inline void decode_bf16(const uint8_t * x, uint16_t * y) {
        const auto v = _mm256_srli_epi32(_mm256_castps_si256(decode(x)), 16);
        _mm_storeu_si128((__m128i *)y, _mm_packus_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1)));
    }
    static inline Data add(Data a, Data b) { return _mm256_add_ps(a, b); }
#else
    static inline Data zero() {
        const auto z = vdupq_n_f32(0);
        return {{z, z, z, z}};
    }
    static inline uint16x8x2_t decode_bf16(const uint8_t * x) {
        const uint8x16_t hi_fix = {0, 0, 0, 0, 0, 0, 0, 0x3c, 0x3c, 7, 7, 7, 0, 0, 0, 0};
        const uint8x16_t lo_fix = {0, 0, 0, 0, 0, 0, 0, 0x30, 0, 0x10, 0xa0, 0xf0, 0x40, 0x70, 0x20, 0x10};
        const auto q = vld1q_u8(x);
        const uint8x16_t hi_base = {0x3c, 0x3d, 0x3e, 0x3f, 0x40, 0x41, 0x42, 0x43, 0xbc, 0xbd, 0xbe, 0xbf, 0xc0, 0xc1, 0xc2, 0xc3};
        const auto index = vandq_u8(vaddq_u8(q, vdupq_n_u8(8)), vdupq_n_u8(127));
        const auto hi = veorq_u8(vqtbl1q_u8(hi_base, vshrq_n_u8(q, 4)), vqtbl1q_u8(hi_fix, index));
        const auto lo = veorq_u8(vshlq_n_u8(q, 4), vqtbl1q_u8(lo_fix, index));
        return {{vreinterpretq_u16_u8(vzip1q_u8(lo, hi)), vreinterpretq_u16_u8(vzip2q_u8(lo, hi))}};
    }
    static inline void decode_bf16(const uint8_t * x, uint16_t * y) {
        const auto b = decode_bf16(x);
        vst1q_u16(y, b.val[0]);
        vst1q_u16(y + 8, b.val[1]);
    }
    static inline Data decode(const uint8_t * x) {
        const auto b = decode_bf16(x);
        return {{vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b.val[0]), 16)),
                 vreinterpretq_f32_u32(vshll_high_n_u16(b.val[0], 16)),
                 vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b.val[1]), 16)),
                 vreinterpretq_f32_u32(vshll_high_n_u16(b.val[1], 16))}};
    }
#endif
};

#if defined(__ARM_FEATURE_BF16)
struct F8BF16 {
    constexpr static int k_step = 16;
    using Y = uint16_t;
    using Data = float32x4x2_t;
    static inline float value(uint16_t y) { return GGML_BF16_TO_FP32(ggml_bf16_t{y}); }
    static inline Data zero() { return {{vdupq_n_f32(0), vdupq_n_f32(0)}}; }
    static inline uint16x8x2_t decode(const uint8_t * x) { return F8::decode_bf16(x); }
    static inline uint16x8x2_t load(const uint16_t * y) { return {{vld1q_u16(y), vld1q_u16(y + 8)}}; }
    static inline Data acc(Data a, const uint16x8x2_t& x, const uint16x8x2_t& y) {
        for (int i = 0; i < 2; ++i) a.val[i] = vbfdotq_f32(a.val[i], vreinterpretq_bf16_u16(x.val[i]), vreinterpretq_bf16_u16(y.val[i]));
        return a;
    }
    static inline float hsum(const Data& a) { return vaddvq_f32(vaddq_f32(a.val[0], a.val[1])); }
};
#endif

#ifndef __x86_64__

template <int nrc> struct F8QF32 : QF32Base {
    using Base = QF32Base;
    constexpr static int nrc_y = nrc;
    const float * const * y;
    F8QF32(const DataInfo& info) : y((const float * const *)info.cy) {}
    Data load1(int iy, int i) const { return load(y[iy] + k_step*i); }
    Data load_tail(int iy, int i) const { return load(y[iy] + 4*i); }
};

void mul_mat_f8_b128_bf16(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    constexpr int tile = 5, nrc_y = 8;
    for (int ix = 0; ix < nrc_x; ix += tile) {
        const int nx = std::min(tile, nrc_x - ix);
        uint16_t weights[tile][128];
        float sum[tile*nrc_y] = {}, partial[tile*nrc_y];
        alignas(32) float scale[tile];
        const float * y[nrc_y];
        for (int iy = 0; iy < nrc_y; ++iy) y[iy] = (const float *)info.src1_row(iy);
        const DataInfo local{partial, (const char *)y, tile, 0, 0, 1, nullptr, 0};
        for (int ib = 0; ib < n/128; ++ib) {
            for (int row = 0; row < nx; ++row) {
                const auto * x = (const uint8_t *)vx + (ix + row)*bx + ib*132;
                memcpy(scale + row, x, sizeof(float));
                for (int i = 0; i < 128; i += 16) F8::decode_bf16(x + 4 + i, weights[row] + i);
            }
            mul_mat_Qx_Qy_T<F8QF32<4>, QBF16>(128, weights, sizeof(weights[0]), local, nx);
            const DataInfo next{partial + 4*tile, (const char *)(y + 4), tile, 0, 0, 1, nullptr, 0};
            mul_mat_Qx_Qy_T<F8QF32<4>, QBF16>(128, weights, sizeof(weights[0]), next, nx);
            for (int iy = 0; iy < nrc_y; ++iy) {
                for (int row = 0; row < nx; ++row) sum[iy*tile + row] += partial[iy*tile + row]*scale[row];
                y[iy] += 128;
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            for (int row = 0; row < nx; ++row) info.store(ix + row, iy, sum[iy*tile + row]);
        }
    }
}

#endif

struct F8Layout { int block_size, meta; };
inline F8Layout f8_layout(bool block_scaled, int n) {
    return {block_scaled ? 128 : n, block_scaled ? (int)sizeof(float) : (int)ggml_internal_get_type_traits(GGML_TYPE_F8_E4M3_KS).row_meta_size};
}

template <bool block_scaled, int nrc_y, typename F = F8>
void mul_mat_f8(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
#ifndef __x86_64__
    if constexpr (block_scaled && nrc_y == 8 && std::is_same_v<F, F8>) {
        mul_mat_f8_b128_bf16(n, vx, bx, info, nrc_x);
        return;
    }
#endif
    const typename F::Y * y[nrc_y];
    for (int iy = 0; iy < nrc_y; ++iy) y[iy] = (const typename F::Y *)info.src1_row(iy);
    const auto [block_size, meta] = f8_layout(block_scaled, n);
    for (int ix = 0; ix < nrc_x; ++ix) {
        const auto * x = (const uint8_t *)vx + ix*bx;
        float sum[nrc_y] = {};
        for (int ib = 0; ib < n; ib += block_size) {
            float scale;
            memcpy(&scale, x, sizeof(scale));
            x += meta;
            typename F::Data acc[nrc_y][2];
            for (int iy = 0; iy < nrc_y; ++iy) acc[iy][0] = acc[iy][1] = F::zero();
            int i = 0;
#ifdef __x86_64__
            for (; i + 2*F::k_step <= block_size; i += 2*F::k_step) {
                const auto x0 = F::decode(x + i);
                const auto x1 = F::decode(x + i + F::k_step);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    acc[iy][0] = F::acc(acc[iy][0], x0, F::load(y[iy] + ib + i));
                    acc[iy][1] = F::acc(acc[iy][1], x1, F::load(y[iy] + ib + i + F::k_step));
                }
            }
#endif
            for (; i + F::k_step <= block_size; i += F::k_step) {
                const auto xv = F::decode(x + i);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    acc[iy][0] = F::acc(acc[iy][0], xv, F::load(y[iy] + ib + i));
                }
            }
            for (int iy = 0; iy < nrc_y; ++iy) {
#ifdef __x86_64__
                float partial = F::hsum(F::add(acc[iy][0], acc[iy][1]));
#else
                float partial = F::hsum(acc[iy][0]);
#endif
                for (int j = i; j < block_size; ++j) partial += F8::decode(x[j]) * F::value(y[iy][ib + j]);
                sum[iy] += partial * scale;
            }
            x += block_size;
        }
        for (int iy = 0; iy < nrc_y; ++iy) info.store(ix, iy, sum[iy]);
    }
}

}

bool iqk_set_kernels_f8(int typeA, int typeB, std::array<mul_mat_t, IQK_MAX_NY>& kernels) {
#if defined(__ARM_FEATURE_BF16)
    if (typeB == GGML_TYPE_BF16) {
        if (typeA == GGML_TYPE_F8_E4M3_KS) {
            IQK_SET_MUL_MAT_FUNCTIONS_T2(mul_mat_f8, false, F8BF16, kernels);
        } else {
            IQK_SET_MUL_MAT_FUNCTIONS_T2(mul_mat_f8, true, F8BF16, kernels);
        }
        return true;
    }
#endif
    if (typeB != GGML_TYPE_F32) return false;
    if (typeA == GGML_TYPE_F8_E4M3_KS) {
        IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_f8, false, kernels);
        return true;
    }
    if (typeA == GGML_TYPE_F8_E4M3_B128) {
        IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_f8, true, kernels);
        return true;
    }
    return false;
}

bool iqk_convert_f8(int typeA, int n, const void * vx, size_t bx, void * vy, size_t stride_y, int nrc_x) {
    if (typeA == GGML_TYPE_F8_E4M3_KS) {
        const int meta = ggml_internal_get_type_traits(GGML_TYPE_F8_E4M3_KS).row_meta_size;
        for (int row = 0; row < nrc_x; ++row) {
            const auto * x = (const uint8_t *)vx + row*bx + meta;
            auto * y = (uint16_t *)vy + row*stride_y;
            int i = 0;
            for (; i + F8::k_step <= n; i += F8::k_step) F8::decode_bf16(x + i, y + i);
            for (; i < n; ++i) {
                const float value = F8::decode(x[i]);
                uint32_t bits;
                memcpy(&bits, &value, sizeof(bits));
                y[i] = bits >> 16;
            }
        }
        return true;
    }
#if defined __AVX2__ && !defined __AVX512F__
    if (typeA == GGML_TYPE_F8_E4M3_B128) {
        for (int row = 0; row < nrc_x; ++row) {
            const auto * x = (const uint8_t *)vx + row*bx;
            auto * y = (float *)vy + row*stride_y;
            for (int ib = 0; ib < n/128; ++ib, x += 132, y += 128) {
                const auto scale = _mm256_broadcast_ss((const float *)x);
                for (int i = 0; i < 128; i += 8) _mm256_storeu_ps(y + i, _mm256_mul_ps(F8::decode(x + 4 + i), scale));
            }
        }
        return true;
    }
#endif
    return false;
}

namespace {

struct F8Q80 {
    int8_t q[128][128] = {};
    F8Q80() {
        for (int m = 1; m < 127; ++m) for (int c = 0; c <= m; ++c) {
            q[m][c] = (int8_t)std::lround(127.0*F8::decode(uint8_t(c))/F8::decode(uint8_t(m)));
        }
    }
};

inline void f8_to_q80(const int8_t (*table)[128], const uint8_t * x, float scale, block_q8_0 * y) {
#if defined __AVX2__
    const auto c = _mm256_loadu_si256((const __m256i *)x);
    const auto mag = _mm256_and_si256(c, _mm256_set1_epi8(127));
    const auto m8 = _mm_max_epu8(_mm256_castsi256_si128(mag), _mm256_extracti128_si256(mag, 1));
    const int m = 255 - _mm_extract_epi16(_mm_minpos_epu16(_mm_cvtepu8_epi16(_mm_xor_si128(_mm_max_epu8(m8, _mm_srli_si128(m8, 8)), _mm_set1_epi8(-1)))), 0);
#if defined HAVE_FANCY_SIMD && defined __AVX512VBMI__
    const auto q = _mm512_castsi512_si256(_mm512_permutex2var_epi8(_mm512_loadu_si512(table[m]), _mm512_castsi256_si512(mag),
                _mm512_loadu_si512(table[m] + 64)));
#else
    const auto hi = _mm256_and_si256(_mm256_srli_epi16(mag, 4), _mm256_set1_epi8(7));
    auto q = _mm256_setzero_si256();
    for (int k = 0; k <= m >> 4; ++k) {
        const auto t = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(table[m] + 16*k)));
        q = _mm256_or_si256(q, _mm256_and_si256(_mm256_shuffle_epi8(t, mag), _mm256_cmpeq_epi8(hi, _mm256_set1_epi8(k))));
    }
#endif
    _mm256_storeu_si256((__m256i *)y->qs, _mm256_sign_epi8(q, _mm256_or_si256(c, _mm256_set1_epi8(1))));
#else
    const uint8x16_t c[2] = {vld1q_u8(x), vld1q_u8(x + 16)};
    const uint8x16_t mag[2] = {vandq_u8(c[0], vdupq_n_u8(127)), vandq_u8(c[1], vdupq_n_u8(127))};
    const int m = vmaxvq_u8(vmaxq_u8(mag[0], mag[1]));
    const auto lo = vld1q_u8_x4((const uint8_t *)table[m]), hi = vld1q_u8_x4((const uint8_t *)table[m] + 64);
    for (int i = 0; i < 2; ++i) {
        const auto q = vreinterpretq_s8_u8(vqtbx4q_u8(vqtbl4q_u8(lo, mag[i]), hi, vsubq_u8(mag[i], vdupq_n_u8(64))));
        const auto s = vshrq_n_s8(vreinterpretq_s8_u8(c[i]), 7);
        vst1q_s8(y->qs + 16*i, vsubq_s8(veorq_s8(q, s), s));
    }
#endif
    y->d = GGML_FP32_TO_FP16(scale*F8::decode(uint8_t(m))*(1.0f/127));
}

}

void iqk_convert_f8_q80(int typeA, int n, const void * vx, size_t bx, void * vy, size_t stride_y, int nrc_x) {
    static const F8Q80 table;
    const bool block_scaled = typeA == GGML_TYPE_F8_E4M3_B128;
    const auto [block_size, meta] = f8_layout(block_scaled, n);
    for (int ix = 0; ix < nrc_x; ++ix) {
        const auto * x = (const uint8_t *)vx + ix*bx;
        auto * y = (block_q8_0 *)((char *)vy + ix*stride_y);
        for (int ib = 0; ib < n; ib += block_size, x += meta + block_size) {
            float scale;
            memcpy(&scale, x, sizeof(scale));
            for (int i = 0; i < block_size; i += 32) f8_to_q80(table.q, x + meta + i, scale, y++);
        }
    }
}

extern "C" IQK_API void iqk_vec_dot_f8_e4m3_ks(int n, float * s, size_t, const void * x, size_t bx,
        const void * y, size_t by, int) {
    const DataInfo info{s, (const char *)y, 0, by, 0, 1, nullptr, 0};
    mul_mat_f8<false, 1>(n, x, bx, info, 1);
}

extern "C" IQK_API void iqk_vec_dot_f8_e4m3_b128(int n, float * s, size_t, const void * x, size_t bx,
        const void * y, size_t by, int) {
    const DataInfo info{s, (const char *)y, 0, by, 0, 1, nullptr, 0};
    mul_mat_f8<true, 1>(n, x, bx, info, 1);
}

#endif
