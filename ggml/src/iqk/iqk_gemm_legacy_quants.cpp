#include "iqk_gemm_legacy_quants.h"

#include <type_traits>
#include <algorithm>
#include <numeric>

#ifdef IQK_IMPLEMENT

#include "ggml-impl.h"
#include "iqk_utils.h"

#define GGML_COMMON_IMPL_C
#include "ggml-common.h"

namespace {
struct NVFP4RequantTables {
    uint8_t q[128*128];
    uint8_t m[16];
    NVFP4RequantTables() {
        for (int i = 0; i < 16; ++i) m[i] = i ? 127/i : 0;
        for (int bd = 0; bd < 128; ++bd) for (int bo = 0; bo < 128; ++bo) {
            const int md = (bd & 7) | (bd & 0x78 ? 8 : 0), pd = std::max(bd >> 3, 1);
            const int mo = (bo & 7) | (bo & 0x78 ? 8 : 0), po = std::max(bo >> 3, 1);
            const int A = md << std::max(pd - po, 0), B = mo << std::max(po - pd, 0);
            q[128*bd + bo] = A ? std::min(A/std::gcd(A, B), 128) : 128;
        }
    }
};
const NVFP4RequantTables k_nvfp4_requant;

inline float nvfp4_requant_scale(const uint8_t * sb, float s1, float s2, int a1, int a2, float * c) {
    const float max1 = s1*a1, max2 = s2*a2;
    if (!max1 && !max2) {
        c[0] = c[1] = 0.f;
        return 0.f;
    }
    const int j = max2 > max1 ? 1 : 0;
    const int n = std::min(k_nvfp4_requant.q[128*(sb[j] & 0x7f) + (sb[1-j] & 0x7f)], k_nvfp4_requant.m[j ? a2 : a1]);
    const float sd = j ? s2 : s1;
    const float id = n/sd;
    c[0] = s1*id; c[1] = s2*id;
    return sd/n;
}
}

//
// ============================== Legacy quants
//

#ifdef __x86_64__

namespace {

struct DotHelper {
    const __m256i m1 = _mm256_set1_epi16(1);
#ifdef HAVE_VNNI256
    inline __m256i dot(__m256i x, __m256i y) const {
        return ggml_mm256_dpbusd_epi32(_mm256_setzero_si256(), x, y);
    }
#else
    inline __m256i dot(__m256i x, __m256i y) const {
        return _mm256_madd_epi16(m1, _mm256_maddubs_epi16(x, y));
    }
#endif
};

struct SignedDot {
    DotHelper helper;
    inline __m256i compute(__m256i x, __m256i y) const {
        return helper.dot(_mm256_sign_epi8(x, x), _mm256_sign_epi8(y, x));
    }
};
struct UnsignedDot {
    DotHelper helper;
    inline __m256i compute(__m256i x, __m256i y) const {
        return helper.dot(x, y);
    }
};

template <typename Q8, typename Q8x4, typename Dot, bool can_pack = true> struct Sum4 {
    Dot dot;
    inline __m256i compute(const __m256i * qx, const Q8 * y) const {
        const Q8x4 * y4 = (const Q8x4 *)y;
        const __m256i p0 = dot.compute(qx[0], _mm256_loadu_si256((const __m256i *)y4->qs+0)); // 8x block 0
        const __m256i p1 = dot.compute(qx[1], _mm256_loadu_si256((const __m256i *)y4->qs+1)); // 8x block 1
        const __m256i p2 = dot.compute(qx[2], _mm256_loadu_si256((const __m256i *)y4->qs+2)); // 8x block 2
        const __m256i p3 = dot.compute(qx[3], _mm256_loadu_si256((const __m256i *)y4->qs+3)); // 8x block 3
        if constexpr (can_pack) {
            const __m256i p01 = _mm256_madd_epi16(dot.helper.m1, _mm256_packs_epi32(p0, p1));    // 0,0, 1,1, 0,0, 1,1
            const __m256i p23 = _mm256_madd_epi16(dot.helper.m1, _mm256_packs_epi32(p2, p3));    // 2,2, 3,3, 2,2, 3,3
            return _mm256_madd_epi16(dot.helper.m1, _mm256_packs_epi32(p01, p23)); // 0,1,2,3, 0,1,2,3
        } else {
            // Note to myself: this is much faster than using _mm256_hadd_epi32()
            auto p01 = _mm256_add_epi32(_mm256_unpacklo_epi32(p0, p1), _mm256_unpackhi_epi32(p0, p1)); // 0,1, 0,1, 0,1, 0,1
            auto p23 = _mm256_add_epi32(_mm256_unpacklo_epi32(p2, p3), _mm256_unpackhi_epi32(p2, p3)); // 2,3, 2,3, 2,3, 2,3
            return _mm256_add_epi32(_mm256_unpacklo_epi64(p01, p23), _mm256_unpackhi_epi64(p01, p23)); // 0,1,2,3, 0,1,2,3
        }
    }
    inline __m256i compute(__m256i x, __m256i y) const { return dot.compute(x, y); }
};

template <typename Q8, typename Q8x4> struct Sum4q4 {
    inline __m256i compute(const __m256i * qx, const Q8 * y) const {
        const Q8x4 * y4 = (const Q8x4 *)y;
        auto p0 = _mm256_maddubs_epi16(qx[0], _mm256_loadu_si256((const __m256i *)y4->qs+0)); // 16x block 0
        auto p1 = _mm256_maddubs_epi16(qx[1], _mm256_loadu_si256((const __m256i *)y4->qs+1)); // 16x block 1
        auto p2 = _mm256_maddubs_epi16(qx[2], _mm256_loadu_si256((const __m256i *)y4->qs+2)); // 16x block 2
        auto p3 = _mm256_maddubs_epi16(qx[3], _mm256_loadu_si256((const __m256i *)y4->qs+3)); // 16x block 3
        auto p01 = _mm256_add_epi16(_mm256_unpacklo_epi32(p0, p1), _mm256_unpackhi_epi32(p0, p1)); // 0,0, 1,1, 0,0, 1,1, 0,0, 1,1, 0,0, 1,1
        auto p23 = _mm256_add_epi16(_mm256_unpacklo_epi32(p2, p3), _mm256_unpackhi_epi32(p2, p3)); // 2,2, 3,3, 2,2, 3,3, 2,2, 3,3, 2,2, 3,3
        auto p0123 = _mm256_add_epi16(_mm256_unpacklo_epi64(p01, p23), _mm256_unpackhi_epi64(p01, p23)); // 0,0, 1,1, 2,2, 3,3, 0,0, 1,1, 2,2, 3,3
        return _mm256_madd_epi16(_mm256_set1_epi16(1), p0123);
    }
    inline __m256i compute(__m256i x, __m256i y) const { return _mm256_madd_epi16(_mm256_set1_epi16(1), _mm256_maddubs_epi16(x, y)); }
};

inline __m256 convert_scales(const uint16_t * scales) {
    auto aux_d = _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)scales)), 16));
    auto aux_m = _mm_cvtepi32_ps(_mm_cvtepi16_epi32(_mm_loadl_epi64((const __m128i *)(scales+4))));
    return _mm256_set_m128(_mm_mul_ps(aux_d, aux_m), aux_d);
}

inline __m128 convert_scales_s(const uint16_t * scales) {
    return _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)scales)), 16));
}

struct ScaleHelperQ8_0 {
    inline __m128 prepare4(const block_q8_0 * y) {
        const block_q8_0_x4 * y4 = (const block_q8_0_x4 *)y;
        return _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)y4->d));
    }
    inline __m128 prepare4(__m128 other_scales, const block_q8_0 * y) {
        return _mm_mul_ps(other_scales, prepare4(y));
    }
    template <typename Q> inline float prepare1(const Q * y) const { return GGML_FP16_TO_FP32(y->d); }
    template <typename Q> inline float prepare1(float d, const Q * y) const { return d*prepare1(y); }
};

struct ScaleHelperQ_0 {
    ggml_half scales8[4];
    template <typename Q>
    inline __m128 prepare4(const Q * y) {
        for (int j = 0; j < 4; ++j) scales8[j] = y[j].d;
        return _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)scales8));
    }
    template <typename Q>
    inline __m128 prepare4(__m128 other_scales, const Q * y) {
        return _mm_mul_ps(other_scales, prepare4<Q>(y));
    }
    template <typename Q> inline float prepare1(const Q * y) const { return GGML_FP16_TO_FP32(y->d); }
    template <typename Q> inline float prepare1(float d, const Q * y) const { return d*prepare1(y); }
};

struct ScaleHelperQ8_2S {
    template <typename Q>
    inline __m128 prepare4(const Q * y) {
        const block_q8_2_x4 * y4 = (const block_q8_2_x4 *)y;
        return convert_scales_s((const uint16_t *)y4->d);
    }
    template <typename Q>
    inline __m128 prepare4(__m128 other_scales, const Q * y) {
        return _mm_mul_ps(other_scales, prepare4<Q>(y));
    }
    template <typename Q> static inline float prepare1(const Q * y) { return GGML_BF16_TO_FP32(ggml_bf16_t{y->d}); }
    template <typename Q> static inline float prepare1(float d, const Q * y) { return d*prepare1(y); }
};

struct ScaleHelperQ_0_MXFP4 {
    float scales[4];
    template <typename Q>
    inline __m128 prepare4(const Q * y) {
        for (int j = 0; j < 4; ++j) scales[j] = GGML_E8M0_TO_FP32_HALF(y[j].e);
        return _mm_loadu_ps(scales);
    }
    template <typename Q>
    inline __m128 prepare4(__m128 other_scales, const Q * y) {
        return _mm_mul_ps(other_scales, prepare4<Q>(y));
    }
    template <typename Q> inline float prepare1(const Q * y) const { return GGML_E8M0_TO_FP32_HALF(y->e); }
    template <typename Q> inline float prepare1(float d, const Q * y) const { return d*prepare1(y); }
};

template <int min_value>
struct ScaleHelperQ_0_1 {
    ggml_half scales8[4];
    template <typename Q>
    inline __m256 prepare4(const Q * y) {
        for (int j = 0; j < 4; ++j) scales8[j] = y[j].d;
        auto s4 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)scales8));
        return _mm256_set_m128(_mm_mul_ps(s4, min), s4);
    }
    template <typename Q>
    inline __m256 prepare4(__m256 other_scales, const Q * y) {
        return _mm_mul256_ps(other_scales, prepare4<Q>(y));
    }
    template <typename Q> inline std::pair<float, float> prepare1(const Q * y) const {
        float d = GGML_FP16_TO_FP32(y->d);
        return std::make_pair(d, -d*float(min_value));
    }
    std::pair<float, float> inline prepare1(const std::pair<float, float>& dm, const block_q8_1 * y) const {
        return std::make_pair(dm.first*GGML_FP16_TO_FP32(y->d), dm.second*GGML_FP16_TO_FP32(y->s));
    }
    const __m128 min = _mm_set1_ps(float(-min_value));
};

template <int min_value>
struct ScaleHelperQ_0_1_MXFP4 {
    template <typename Q>
    inline __m256 prepare4(const Q * y) {
        const uint32_t packed = (uint32_t)y[0].e        | ((uint32_t)y[1].e <<  8)
                              | ((uint32_t)y[2].e << 16) | ((uint32_t)y[3].e << 24);
        const auto e32  = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(packed));
        const auto ones = _mm_set1_epi32(1);
        auto r = _mm_slli_epi32(_mm_sub_epi32(e32, ones), 23);
        r = _mm_blendv_epi8(r, _mm_set1_epi32(0x00200000), _mm_cmpeq_epi32(e32, _mm_setzero_si128()));
        r = _mm_blendv_epi8(r, _mm_set1_epi32(0x00400000), _mm_cmpeq_epi32(e32, ones));
        const auto s4 = _mm_castsi128_ps(r);
        return _mm256_set_m128(_mm_mul_ps(s4, min), s4);
    }
    template <typename Q>
    inline __m256 prepare4(__m256 other_scales, const Q * y) {
        return _mm_mul256_ps(other_scales, prepare4<Q>(y));
    }
    template <typename Q> inline std::pair<float, float> prepare1(const Q * y) const {
        float d = GGML_E8M0_TO_FP32_HALF(y->e);
        return std::make_pair(d, -d*float(min_value));
    }
    std::pair<float, float> inline prepare1(const std::pair<float, float>& dm, const block_q8_1 * y) const {
        return std::make_pair(dm.first*GGML_FP16_TO_FP32(y->d), dm.second*GGML_FP16_TO_FP32(y->s));
    }
    const __m128 min = _mm_set1_ps(float(-min_value));
};

struct ScaleHelperQ8_1 {
    template <typename Q>
    inline __m256 prepare4(const Q * y) {
        const block_q8_1_x4 * y4 = (const block_q8_1_x4 *)y;
        return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)y4->d));
    }
    template <typename Q>
    inline __m256 prepare4(__m256 other_scales, const Q * y) {
        return _mm256_mul_ps(other_scales, prepare4<Q>(y));
    }
    template <typename Q> inline std::pair<float, float> prepare1(const Q * y) const {
        return std::make_pair(GGML_FP16_TO_FP32(y->d), GGML_FP16_TO_FP32(y->m));
    }
    template <typename Q> inline std::pair<float, float> prepare1(const std::pair<float, float>& dm, const Q * y) const {
        return std::make_pair(dm.first*GGML_FP16_TO_FP32(y->d), dm.second*GGML_FP16_TO_FP32(y->m));
    }
    std::pair<float, float> inline prepare1(const std::pair<float, float>& dm, const block_q8_1 * y) const {
        return std::make_pair(dm.first*GGML_FP16_TO_FP32(y->d), dm.second*GGML_FP16_TO_FP32(y->s));
    }
};

struct ScaleHelperQ8_2 {
    template <typename Q>
    inline __m256 prepare4(const Q * y) {
        const block_q8_2_x4 * y4 = (const block_q8_2_x4 *)y;
        return convert_scales((const uint16_t *)y4->d);
    }
    template <typename Q>
    inline __m256 prepare4(__m256 other_scales, const Q * y) {
        return _mm256_mul_ps(other_scales, prepare4<Q>(y));
    }
    template <typename Q> static inline std::pair<float, float> prepare1(const Q * y) {
        float   d = GGML_BF16_TO_FP32(ggml_bf16_t{y->d});
        int16_t m = *(const int16_t *)&y->s;
        return std::make_pair(d, d*m);
    }
    static inline std::pair<float, float> prepare1(const std::pair<float, float>& dm, const block_q8_2 * y) {
        auto d = prepare1(y);
        return std::make_pair(dm.first*d.first, dm.second*d.second);
    }
};

struct ScaleHelperQ_1 {
    uint32_t scales8[4];
    const __m128i shuffle = _mm_set_epi16(0x0f0e, 0x0b0a, 0x0706, 0x0302, 0x0d0c, 0x0908, 0x0504, 0x0100);

    template <typename Q>
    inline __m256 prepare4(const Q * y) {
        for (int j = 0; j < 4; ++j) {
            // it is slightly faster to directly dereference (const uint32 *)&y[j].d, but some compilers
            // complain that this breaks strict-aliasing rules.
            memcpy(scales8 + j, &y[j].d, sizeof(uint32_t));
        }
        return _mm256_cvtph_ps(_mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)scales8), shuffle));
    }

    template <typename Q>
    inline __m256 prepare4(__m256 other_scales, const Q * y) {
        return _mm256_mul_ps(other_scales, prepare4<Q>(y));
    }

    template <typename Q> inline std::pair<float, float> prepare1(const Q * y) const {
        return std::make_pair(GGML_FP16_TO_FP32(y->d), GGML_FP16_TO_FP32(y->m));
    }
    template <typename Q> inline std::pair<float, float> prepare1(const std::pair<float, float>& dm, const Q * y) const {
        return std::make_pair(dm.first*GGML_FP16_TO_FP32(y->d), dm.second*GGML_FP16_TO_FP32(y->m));
    }
    std::pair<float, float> inline prepare1(const std::pair<float, float>& dm, const block_q8_1 * y) const {
        return std::make_pair(dm.first*GGML_FP16_TO_FP32(y->d), dm.second*GGML_FP16_TO_FP32(y->s));
    }
};

struct MinusType0 {
    inline __m256 compute(__m128 d, int) const { return _mm256_set_m128(d, d); }
    inline float compute(float d, int) const { return d; }
    inline float result(__m256 acc, int) const { return hsum_float_8(acc); }
    inline __m256 vresult(__m256 acc, int) const { return acc; }
};

template <int nrc_y> struct MinusType1 {
    __m128 accm[nrc_y];
    MinusType1() { for (int iy = 0; iy < nrc_y; ++iy) accm[iy] = _mm_setzero_ps(); }
    inline __m256 compute(__m256 dm, int iy) {
        const __m128 d = _mm256_castps256_ps128(dm);
        const __m128 m = _mm256_extractf128_ps(dm, 1);
        accm[iy] = _mm_add_ps(accm[iy], m);
        return _mm256_set_m128(d, d);
    }
    inline float compute(const std::pair<float, float>& dm, int iy) {
        accm[iy] = _mm_add_ps(accm[iy], _mm_set1_ps(dm.second*0.25f));
        return dm.first;
    }
    inline float result(__m256 acc, int iy) const {
        const __m128 sum = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        return hsum_float_4(_mm_add_ps(sum, accm[iy]));
    }
    inline __m256 vresult(__m256 acc, int iy) const {
        return _mm256_add_ps(acc, _mm256_insertf128_ps(_mm256_setzero_ps(), accm[iy], 0));
    }
};

template <typename Minus, int nrc_y, bool is_multiple_of_4> struct AccumT {
    __m256 acc[nrc_y];
    Minus accm;
    AccumT() {  for (int iy = 0; iy < nrc_y; ++iy) acc[iy] = _mm256_setzero_ps(); }
    template <typename Unpacker, typename Scales, typename Sum, typename Q8>
    inline void compute(int nb, Unpacker& unp, Scales& scales, Sum& sum, const Q8 ** y, const DataInfo& info, int ix) {
        auto qx = unp.quants();
        __m256 dall[nrc_y];
        for (int i = 0; i < nb/4; ++i) {
            auto other_scales = unp.set_block_4(i);
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto s12 = scales.prepare4(other_scales, y[iy] + 4*i);
                dall[iy] = accm.compute(s12, iy);
            }
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto pall = sum.compute(qx, y[iy] + 4*i);
                acc[iy] = _mm256_fmadd_ps(dall[iy], _mm256_cvtepi32_ps(pall), acc[iy]);
            }
        }
        if (!is_multiple_of_4) {
            for (int i = 4*(nb/4); i < nb; ++i) {
                auto other_scales = unp.set_block(i);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto s12 = scales.prepare1(other_scales, y[iy] + i);
                    auto d = accm.compute(s12, iy);
                    const __m256i p0 = sum.compute(qx[0], _mm256_loadu_si256((const __m256i *)y[iy][i].qs));
                    acc[iy] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(p0), acc[iy]);
                }
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix, iy, accm.result(acc[iy], iy));
        }
    }
    template <typename Unpacker, typename Scales, typename Sum, typename Q8>
    inline void compute(int nb, Unpacker& unp, Scales& scales, Sum& sum, const Q8 ** y, __m256 * result) {
        auto qx = unp.quants();
        __m256 dall[nrc_y];
        for (int i = 0; i < nb/4; ++i) {
            auto other_scales = unp.set_block_4(i);
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto s12 = scales.prepare4(other_scales, y[iy] + 4*i);
                dall[iy] = accm.compute(s12, iy);
            }
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto pall = sum.compute(qx, y[iy] + 4*i);
                acc[iy] = _mm256_fmadd_ps(dall[iy], _mm256_cvtepi32_ps(pall), acc[iy]);
            }
        }
        if (!is_multiple_of_4) {
            for (int i = 4*(nb/4); i < nb; ++i) {
                auto other_scales = unp.set_block(i);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto s12 = scales.prepare1(other_scales, y[iy] + i);
                    auto d = accm.compute(s12, iy);
                    const __m256i p0 = sum.compute(qx[0], _mm256_loadu_si256((const __m256i *)y[iy][i].qs));
                    acc[iy] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(p0), acc[iy]);
                }
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            result[iy] = accm.vresult(acc[iy], iy);
        }
    }
};

template <int nrc_y, bool is_multiple_of_4>
using AccumType0 = AccumT<MinusType0, nrc_y, is_multiple_of_4>;

template <int nrc_y, bool is_multiple_of_4>
using AccumType1 = AccumT<MinusType1<nrc_y>, nrc_y, is_multiple_of_4>;

using Sum4TypeQ80 = Sum4<block_q8_0, block_q8_0_x4, SignedDot, false>;
using Sum4TypeQ82 = Sum4<block_q8_2, block_q8_2_x4, UnsignedDot, false>;
using Sum4TypeQ82S = Sum4<block_q8_2, block_q8_2_x4, SignedDot, false>;

template <typename Unpacker, typename AccumType, typename Scales, typename Q8, int nrc_y>
void mul_mat_qX_q8_Helper(int nb, const void * vx, size_t bx, const DataInfo& info, const Q8 ** y, int nrc_x) {
    Unpacker unp(vx, bx);
    typename Unpacker::Sum4T sum4;
    Scales scales;
    for (int ix = 0; ix < nrc_x; ++ix) {
        unp.set_row(ix);
        AccumType accum;
        accum.compute(nb, unp, scales, sum4, y, info, ix);
    }
}

template <typename Unpacker, typename AccumType, typename Scales, typename Q8, int nrc_y>
void mul_mat_qX_q8_Helper_x2(int nb, const void * vx, size_t bx, const DataInfo& info, const Q8 ** y, int nrc_x) {
    GGML_ASSERT(nrc_x%2 == 0);
    Unpacker unp(vx, bx);
    typename Unpacker::Sum4T sum4;
    Scales scales;
    for (int ix = 0; ix < nrc_x; ix += 2) {
        unp.set_row(ix);
        AccumType accum;
        accum.compute(nb, unp, scales, sum4, y, info, ix);
    }
}

template <typename Unpacker, int nrc_y, typename Block = block_q8_0>
void mul_mat_qX_0_q8_0_T(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    assert(n%Unpacker::block_size() == 0);
    Q8<nrc_y, Block> q8(info);
    int nb = n/Unpacker::block_size();
    if constexpr (std::is_same_v<Block, block_q8_2>) {
        if (nb%4 == 0) {
            mul_mat_qX_q8_Helper<Unpacker, AccumType0<nrc_y, true>, ScaleHelperQ8_2S, Block, nrc_y>(
                    nb, vx, bx, info, q8.y, nrc_x);
        } else {
            mul_mat_qX_q8_Helper<Unpacker, AccumType0<nrc_y, false>, ScaleHelperQ8_2S, Block, nrc_y>(
                    nb, vx, bx, info, q8.y, nrc_x);
        }
    }
    else {
        if (nb%4 == 0) {
            mul_mat_qX_q8_Helper<Unpacker, AccumType0<nrc_y, true>, ScaleHelperQ8_0, Block, nrc_y>(
                    nb, vx, bx, info, q8.y, nrc_x);
        } else {
            mul_mat_qX_q8_Helper<Unpacker, AccumType0<nrc_y, false>, ScaleHelperQ8_0, Block, nrc_y>(
                    nb, vx, bx, info, q8.y, nrc_x);
        }
    }
}

template <typename Unpacker, int nrc_y>
void mul_mat_qX_0_q8_2_T(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    assert(n%Unpacker::block_size() == 0);
    Q8<nrc_y, block_q8_2> q8(info);
    int nb = n/Unpacker::block_size();
    if (nb%4 == 0) {
        mul_mat_qX_q8_Helper<Unpacker, AccumType0<nrc_y, true>, ScaleHelperQ8_0, block_q8_0, nrc_y>(
                nb, vx, bx, info, q8.y, nrc_x
        );
    } else {
        mul_mat_qX_q8_Helper<Unpacker, AccumType0<nrc_y, false>, ScaleHelperQ8_0, block_q8_0, nrc_y>(
                nb, vx, bx, info, q8.y, nrc_x
        );
    }
}

template <typename Unpacker, int nrc_y, int nrc_x>
void mul_mat_qX_0_q8_0_Tx(int n, const void * vx, size_t bx, const DataInfo& info, int) {
    static_assert(8%nrc_y == 0);
    Q8<nrc_y, block_q8_2> q8(info);
    int nb = n/Unpacker::block_size();
    Unpacker unp(vx, bx);
    typename Unpacker::Sum4T sum4;
    ScaleHelperQ8_2S scales;
    __m256 result[8];
    auto store = [&info, &result] (int ix0) {
        if constexpr (nrc_y == 1) {
            info.store(ix0, 0, hsum_float_8x8(result));
        }
        else if constexpr (nrc_y == 2) {
            auto value = hsum_float_8x8(result);
            auto value1 = _mm256_extractf128_ps(value, 1);
            info.store(ix0, 0, _mm_shuffle_ps(_mm256_castps256_ps128(value), value1, 0x88));
            info.store(ix0, 1, _mm_shuffle_ps(_mm256_castps256_ps128(value), value1, 0xdd));
        }
        else {
            float val[8];
            _mm256_storeu_ps(val, hsum_float_8x8(result));
            for (int iy = 0; iy < nrc_y; ++iy) for (int ix = 0; ix < 8/nrc_y; ++ix) info.store(ix0+ix, iy, val[nrc_y*ix+iy]);
        }
    };
    if (nb%4 == 0) {
        for (int ix0 = 0; ix0 < nrc_x; ix0 += 8/nrc_y) {
            for (int ix = 0; ix < 8/nrc_y; ++ix) {
                unp.set_row(ix0 + ix);
                AccumType0<nrc_y, true> accum;
                accum.compute(nb, unp, scales, sum4, q8.y, result + nrc_y*ix);
            }
            store(ix0);
        }
    } else {
        for (int ix0 = 0; ix0 < nrc_x; ix0 += 8/nrc_y) {
            for (int ix = 0; ix < 8/nrc_y; ++ix) {
                unp.set_row(ix0 + ix);
                AccumType0<nrc_y, false> accum;
                accum.compute(nb, unp, scales, sum4, q8.y, result + nrc_y*ix);
            }
            store(ix0);
        }
    }
}

template <typename Unpacker, int nrc_y>
void mul_mat_qX_1_q8_1_T(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    assert(n%Unpacker::block_size() == 0);
    Q8<nrc_y, block_q8_1> q8(info);
    int nb = n/Unpacker::block_size();
    if (nb%4 == 0) {
        mul_mat_qX_q8_Helper<Unpacker, AccumType1<nrc_y, true>, ScaleHelperQ8_1, block_q8_1, nrc_y>(
                nb, vx, bx, info, q8.y, nrc_x
        );
    } else {
        mul_mat_qX_q8_Helper<Unpacker, AccumType1<nrc_y, false>, ScaleHelperQ8_1, block_q8_1, nrc_y>(
                nb, vx, bx, info, q8.y, nrc_x
        );
    }
}

template <typename Unpacker, int nrc_y>
void mul_mat_qX_1_q8_2_T(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    assert(n%Unpacker::block_size() == 0);
    Q8<nrc_y, block_q8_2> q8(info);
    int nb = n/Unpacker::block_size();
    if (nb%4 == 0) {
        mul_mat_qX_q8_Helper<Unpacker, AccumType1<nrc_y, true>, ScaleHelperQ8_2, block_q8_2, nrc_y>(
                nb, vx, bx, info, q8.y, nrc_x
        );
    } else {
        mul_mat_qX_q8_Helper<Unpacker, AccumType1<nrc_y, false>, ScaleHelperQ8_2, block_q8_2, nrc_y>(
                nb, vx, bx, info, q8.y, nrc_x
        );
    }
}

template <typename Unpacker, int nrc_y, int nrc_x>
void mul_mat_qX_0_q8_2_Tx(int n, const void * vx, size_t bx, const DataInfo& info, int) {
    static_assert(8%nrc_y == 0);
    Q8<nrc_y, block_q8_2> q8(info);
    int nb = n/Unpacker::block_size();
    Unpacker unp(vx, bx);
    typename Unpacker::Sum4T sum4;
    ScaleHelperQ8_2 scales;
    __m256 result[8];
    auto store = [&info, &result] (int ix0) {
        if constexpr (nrc_y == 1) {
            info.store(ix0, 0, hsum_float_8x8(result));
        }
        else if constexpr (nrc_y == 2) {
            auto value = hsum_float_8x8(result);
            auto value1 = _mm256_extractf128_ps(value, 1);
            info.store(ix0, 0, _mm_shuffle_ps(_mm256_castps256_ps128(value), value1, 0x88));
            info.store(ix0, 1, _mm_shuffle_ps(_mm256_castps256_ps128(value), value1, 0xdd));
        }
        else {
            float val[8];
            _mm256_storeu_ps(val, hsum_float_8x8(result));
            for (int iy = 0; iy < nrc_y; ++iy) for (int ix = 0; ix < 8/nrc_y; ++ix) info.store(ix0+ix, iy, val[nrc_y*ix+iy]);
        }
    };
    if (nb%4 == 0) {
        for (int ix0 = 0; ix0 < nrc_x; ix0 += 8/nrc_y) {
            for (int ix = 0; ix < 8/nrc_y; ++ix) {
                unp.set_row(ix0 + ix);
                AccumType1<nrc_y, true> accum;
                accum.compute(nb, unp, scales, sum4, q8.y, result + nrc_y*ix);
            }
            store(ix0);
        }
    } else {
        for (int ix0 = 0; ix0 < nrc_x; ix0 += 8/nrc_y) {
            for (int ix = 0; ix < 8/nrc_y; ++ix) {
                unp.set_row(ix0 + ix);
                AccumType1<nrc_y, false> accum;
                accum.compute(nb, unp, scales, sum4, q8.y, result + nrc_y*ix);
            }
            store(ix0);
        }
    }
}

struct Dequantizer4bit {
    const __m256i m4 = _mm256_set1_epi8(0xf);
    inline __m256i dequant(const uint8_t * qs) const {
        const __m128i aux128 = _mm_loadu_si128((const __m128i *)qs);
        return _mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(aux128, 4), aux128), m4);
    }
};

struct Q8_0_Dequantizer {
    inline __m256i dequant(const block_q8_0 * x) const {
        return _mm256_loadu_si256((const __m256i *)x->qs);
    }
};

struct Q8_0_1_Dequantizer {
    inline __m256i dequant(const block_q8_0 * x) const {
        return _mm256_add_epi8(_mm256_set1_epi8(127), _mm256_loadu_si256((const __m256i *)x->qs));
    }
};

struct Q4_0_Dequantizer {
    Dequantizer4bit b4;
    const __m256i m8 = _mm256_set1_epi8(-8);
    inline __m256i dequant(const block_q4_0 * x) const {
        return _mm256_add_epi8(b4.dequant(x->qs), m8);
    }
};

struct Q4_0_1_Dequantizer {
    Dequantizer4bit b4;
    inline __m256i dequant(const block_q4_0 * x) const {
        return b4.dequant(x->qs);
    }
};

struct IQ4_NL_DequantizerU {
    Dequantizer4bit b4;
    const __m256i values = load_iq4nl_values_256();
    inline __m256i dequant(const block_iq4_nl * x) const {
        return _mm256_shuffle_epi8(values, b4.dequant(x->qs));
    }
};

struct IQ4_NL_DequantizerS {
    Dequantizer4bit b4;
    const __m256i values = load_iq4k_values_256();
    inline __m256i dequant(const block_iq4_nl * x) const {
        return _mm256_shuffle_epi8(values, b4.dequant(x->qs));
    }
};

//=============================
static inline __m128i load_unsigned_mxfp4_values_128() {
    static const uint8_t kvalues_mxfp4_unsigned[16] = {12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0};
    return _mm_loadu_si128((const __m128i *)kvalues_mxfp4_unsigned);
}

static inline __m256i load_unsigned_mxfp4_values_256() {
    auto val128 = load_unsigned_mxfp4_values_128();
    return MM256_SET1_M128I(val128);
}

#ifdef HAVE_FANCY_SIMD
static inline __m512i load_unsigned_mxfp4_values_512() {
    auto val256 = load_unsigned_mxfp4_values_256();
    return _mm512_inserti32x8(_mm512_castsi256_si512(val256), val256, 1);
}
#endif

static inline __m128i load_mxfp4_values_128() {
    return _mm_loadu_si128((const __m128i *)kvalues_mxfp4);
}

static inline __m256i load_mxfp4_values_256() {
    auto val128 = load_mxfp4_values_128();
    return MM256_SET1_M128I(val128);
}

struct MXFP4_Dequantizer {
    Dequantizer4bit b4;
    const __m256i values = load_unsigned_mxfp4_values_256();
    inline __m256i dequant(const block_mxfp4 * x) const {
        return _mm256_shuffle_epi8(values, b4.dequant(x->qs));
    }
};

struct MXFP40_Dequantizer {
    Dequantizer4bit b4;
    const __m256i values = load_mxfp4_values_256();
    inline __m256i dequant(const block_mxfp4 * x) const {
        return _mm256_shuffle_epi8(values, b4.dequant(x->qs));
    }
};

struct NVFP4_Dequantizer {
    const __m256i values = load_mxfp4_values_256();
    const __m256i m4     = _mm256_set1_epi8(0xf);
    const __m256i m7     = _mm256_set1_epi8(0x7);
    const __m256i amax_shuff = _mm256_setr_epi8(0, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                                                -1, -1, 0, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i shuff  = _mm_setr_epi8(0, -1, 2, -1, 4, -1, 6, -1, 1, -1, 3, -1, 5, -1, 7, -1);
    inline void dequant(const block_nvfp4& x, __m256i * v) const {
        auto bits = _mm256_loadu_si256((const __m256i *)x.qs);
        auto lo = _mm256_and_si256(bits, m4);
        auto hi = _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4);
        auto a  = _mm256_unpacklo_epi64(lo, hi);
        auto b  = _mm256_unpackhi_epi64(lo, hi);
        v[0] = _mm256_shuffle_epi8(values, _mm256_permute2x128_si256(a, b, 0x20));
        v[1] = _mm256_shuffle_epi8(values, _mm256_permute2x128_si256(a, b, 0x31));
    }
    inline __m128 scales(const block_nvfp4& x) const {
        uint32_t aux32; std::memcpy(&aux32, x.d, 4);
        return _mm_cvtph_ps(_mm_slli_epi16(_mm_cvtepu8_epi16(_mm_cvtsi32_si128(aux32)), 7));
    }
    inline __m256 scales(const block_nvfp4& x1, const block_nvfp4& x2) const {
        uint32_t aux32[2]; std::memcpy(aux32+0, x1.d, 4); std::memcpy(aux32+1, x2.d, 4);
        return _mm256_cvtph_ps(_mm_slli_epi16(_mm_shuffle_epi8(_mm_loadl_epi64((const __m128i *)aux32), shuff), 7));
    }
    inline uint32_t amax(const block_nvfp4& x) const {
        auto bits = _mm256_loadu_si256((const __m256i *)x.qs);
        auto t = _mm256_max_epu8(_mm256_and_si256(bits, m7), _mm256_and_si256(_mm256_srli_epi16(bits, 4), m7));
        t = _mm256_max_epu8(t, _mm256_srli_epi64(t, 32));
        t = _mm256_max_epu8(t, _mm256_srli_epi64(t, 16));
        t = _mm256_max_epu8(t, _mm256_srli_epi64(t,  8));
        t = _mm256_shuffle_epi8(t, amax_shuff);
        return _mm_cvtsi128_si32(_mm_or_si128(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1)));
    }
    inline __m256i requant(__m256i v, const float * c) const {
        auto v128 = _mm256_castsi256_si128(v);
        auto v0 = _mm256_mul_ps(_mm256_set1_ps(c[0]), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v128)));
        auto v1 = _mm256_mul_ps(_mm256_set1_ps(c[0]), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v128, 8))));
        v128 = _mm256_extracti128_si256(v, 1);
        auto v2 = _mm256_mul_ps(_mm256_set1_ps(c[1]), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v128)));
        auto v3 = _mm256_mul_ps(_mm256_set1_ps(c[1]), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v128, 8))));
        auto i0 = _mm256_cvtps_epi32(v0);
        auto i1 = _mm256_cvtps_epi32(v1);
        auto i2 = _mm256_cvtps_epi32(v2);
        auto i3 = _mm256_cvtps_epi32(v3);
        i0 = _mm256_packs_epi16(_mm256_packs_epi32(i0, i1), _mm256_packs_epi32(i2, i3));
        return _mm256_permutevar8x32_epi32(i0, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
    }
};

struct Q4_1_Dequantizer {
    Dequantizer4bit b4;
    inline __m256i dequant(const block_q4_1 * x) const {
        return b4.dequant(x->qs);
    }
};

struct HBitDequantizer {
    const __m256i shuffle = _mm256_set_epi64x(0x0303030303030303, 0x0202020202020202, 0x0101010101010101, 0x0000000000000000);
    const __m256i mask = _mm256_set1_epi64x(0x7fbfdfeff7fbfdfe);
    const __m256i minus1 = _mm256_set1_epi64x(-1);
    inline __m256i to_bytes(const uint8_t * bits) const {
        // Note: Data in all ggml quants is at least 2-byte aligned.
        // => we can cast to uint16_t and use or on two consecutive entries
        // which is faster than memcpy
        const uint16_t * aux16 = (const uint16_t *)bits;
        const uint32_t aux32 = aux16[0] | (aux16[1] << 16);
        //uint32_t aux32; memcpy(&aux32, bits, sizeof(uint32_t));
        __m256i bytes = _mm256_shuffle_epi8(_mm256_set1_epi32(aux32), shuffle);
        bytes = _mm256_or_si256(bytes, mask);
        return _mm256_cmpeq_epi8(bytes, minus1);
    }
};

struct Q5_0_Dequantizer {
    Dequantizer4bit b4;
    HBitDequantizer hbit;
    const __m256i mh = _mm256_set1_epi8((char)0xF0);
    inline __m256i dequant(const block_q5_0 * x) const {
        const __m256i vqh = _mm256_andnot_si256(hbit.to_bytes(x->qh), mh);
        return _mm256_or_si256(b4.dequant(x->qs), vqh);
    }
};

template <typename Q5>
struct Q5_1_Dequantizer {
    Dequantizer4bit b4;
    HBitDequantizer hbit;
    const __m256i mh = _mm256_set1_epi8(0x10);
    inline __m256i dequant(const Q5 * x) const {
        const __m256i vqh = _mm256_and_si256(hbit.to_bytes(x->qh), mh);
        return _mm256_or_si256(b4.dequant(x->qs), vqh);
    }
};
struct Q6_0_1_Dequantizer {
    Dequantizer4bit b4;
    const __m256i mh = _mm256_set1_epi8(0x30);
    const __m256i shift1 = _mm256_set_epi64x(0, 2, 0, 4);
    const __m256i shift2 = _mm256_set_epi64x(2, 0, 0, 0);
    inline __m256i dequant(const block_q6_0 * x) const {
        uint64_t aux64; std::memcpy(&aux64, x->qh, 8);
        auto h256 = _mm256_sllv_epi64(_mm256_set1_epi64x(aux64), shift1);
        return _mm256_or_si256(b4.dequant(x->qs), _mm256_and_si256(_mm256_srlv_epi64(h256, shift2), mh));
    }
};
struct Q6_0_Dequantizer {
    Q6_0_1_Dequantizer deq;
    inline __m256i dequant(const block_q6_0 * x) const {
        return _mm256_add_epi8(deq.dequant(x), _mm256_set1_epi8(-32));
    }
};

template <typename Q, typename Scales, typename Dequantizer>
struct Q_Unpacker {
    Q_Unpacker(const void * vx, size_t bx) : cx_0((const char *)vx), x((const Q*)cx_0), bx(bx) {}

    const char * cx_0;
    const Q    * x;
    size_t       bx;

    Scales scales;
    Dequantizer deq;

    __m256i qx[4];

    inline const __m256i* quants() const { return qx; }

    inline void set_row(int ix) { x = (const Q*)(cx_0 + ix*bx); }

    inline auto set_block_4(int i) {
        for (int j = 0; j < 4; ++j) {
            qx[j] = deq.dequant(x + 4*i + j);
        }
        return scales.prepare4(x + 4*i);
    }
    inline auto set_block(int i) {
        qx[0] = deq.dequant(x + i);
        return scales.prepare1(x + i);
    }
};

struct Q8_0_Unpacker final : public Q_Unpacker<block_q8_0, ScaleHelperQ_0, Q8_0_Dequantizer> {
    Q8_0_Unpacker(const void * vx, size_t bx) : Q_Unpacker(vx, bx) {}
    using Sum4T = Sum4TypeQ82S;
    inline static int block_size() { return QK8_0; }
};
struct Q8_0_1_Unpacker final : public Q_Unpacker<block_q8_0, ScaleHelperQ_0_1<127>, Q8_0_1_Dequantizer> {
    Q8_0_1_Unpacker(const void * vx, size_t bx) : Q_Unpacker(vx, bx) {}
    using Sum4T = Sum4TypeQ82;
    inline static int block_size() { return QK8_0; }
};
struct Q8_0_2_Unpacker final : public Q_Unpacker<block_q8_0, ScaleHelperQ_0, Q8_0_Dequantizer> {
    Q8_0_2_Unpacker(const void * vx, size_t bx) : Q_Unpacker(vx, bx) {}
    using Sum4T = Sum4TypeQ82;
    inline static int block_size() { return QK8_0; }
};
struct Q4_0_Unpacker final : public Q_Unpacker<block_q4_0, ScaleHelperQ_0, Q4_0_Dequantizer> {
    Q4_0_Unpacker(const void * vx, size_t bx) : Q_Unpacker(vx, bx) {}
    using Sum4T = Sum4TypeQ80;
    inline static int block_size() { return QK4_0; }
};
struct Q4_0_1_Unpacker final : public Q_Unpacker<block_q4_0, ScaleHelperQ_0_1<8>, Q4_0_1_Dequantizer> {
    Q4_0_1_Unpacker(const void * vx, size_t bx) : Q_Unpacker(vx, bx) {}
    //using Sum4T = Sum4TypeQ82;
    using Sum4T = Sum4q4<block_q8_2, block_q8_2_x4>;
    inline static int block_size() { return QK4_0; }
};
struct MXFP4_Unpacker final : public Q_Unpacker<block_mxfp4, ScaleHelperQ_0_1_MXFP4<12>, MXFP4_Dequantizer> {
    MXFP4_Unpacker(const void * vx, size_t bx) : Q_Unpacker(vx, bx) {}
    using Sum4T = Sum4TypeQ82;
    inline static int block_size() { return QK4_NL; }
};
struct IQ4_NL_UnpackerU final : public Q_Unpacker<block_iq4_nl, ScaleHelperQ_0_1<128>, IQ4_NL_DequantizerU> {
    IQ4_NL_UnpackerU(const void * vx, size_t bx) : Q_Unpacker(vx, bx) {}
    using Sum4T = Sum4TypeQ82;
    inline static int block_size() { return QK4_NL; }
};
struct IQ4_NL_UnpackerS final : public Q_Unpacker<block_iq4_nl, ScaleHelperQ_0, IQ4_NL_DequantizerS> {
    IQ4_NL_UnpackerS(const void * vx, size_t bx) : Q_Unpacker(vx, bx) {}
    using Sum4T = Sum4TypeQ82S;
    inline static int block_size() { return QK4_NL; }
};
struct Q5_0_Unpacker final : public Q_Unpacker<block_q5_0, ScaleHelperQ_0, Q5_0_Dequantizer> {
    Q5_0_Unpacker(const void * vx, size_t bx) : Q_Unpacker(vx, bx) {}
    using Sum4T = Sum4TypeQ80;
    inline static int block_size() { return QK5_0; }
};
struct Q5_0_1_Unpacker final : public Q_Unpacker<block_q5_0, ScaleHelperQ_0_1<16>, Q5_1_Dequantizer<block_q5_0>> {
    Q5_0_1_Unpacker(const void * vx, size_t bx) : Q_Unpacker(vx, bx) {}
    using Sum4T = Sum4TypeQ82;
    inline static int block_size() { return QK5_0; }
};
struct Q4_1_Unpacker final : public Q_Unpacker<block_q4_1, ScaleHelperQ_1, Q4_1_Dequantizer> {
    Q4_1_Unpacker(const void * vx, size_t bx) : Q_Unpacker(vx, bx) {}
    using Sum4T = Sum4TypeQ82;
    inline static int block_size() { return QK4_1; }
};
struct Q5_1_Unpacker final : public Q_Unpacker<block_q5_1, ScaleHelperQ_1, Q5_1_Dequantizer<block_q5_1>> {
    Q5_1_Unpacker(const void * vx, size_t bx) : Q_Unpacker(vx, bx) {}
    using Sum4T = Sum4TypeQ82;
    inline static int block_size() { return QK5_1; }
};
struct Q6_0_1_Unpacker final : public Q_Unpacker<block_q6_0, ScaleHelperQ_0_1<32>, Q6_0_1_Dequantizer> {
    Q6_0_1_Unpacker(const void * vx, size_t bx) : Q_Unpacker(vx, bx) {}
    using Sum4T = Sum4TypeQ82;
    inline static int block_size() { return QK6_0; }
};

#ifdef HAVE_FANCY_SIMD
template <int nrc_y>
static void mul_mat_iq4_nl_r4_q8_2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%8 == 0);
    Q8<nrc_y, block_q8_2_x4> q8(info);
    auto m4 = _mm512_set1_epi8(0xf);
    auto values = load_iq4nl_values_512();
    int nb = n / QK4_NL;
    __m512  acc[2*nrc_y] = {};
    __m512i qx[4];
    float d8[8*nrc_y];
    auto prepare = [&qx, &m4, &values] (const block_iq4_nl_r4& iq4l, const block_iq4_nl_r4& iq4h) {
        auto scales128 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)iq4l.d));
        auto scales1 = _mm256_set_m128(scales128, scales128);
        scales128 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)iq4h.d));
        auto scales2 = _mm256_set_m128(scales128, scales128);
        auto scales = _mm512_insertf32x8(_mm512_castps256_ps512(scales1), scales2, 1);
        auto bits1 = _mm512_inserti32x8(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)iq4l.qs+0)),
                                                               _mm256_loadu_si256((const __m256i *)iq4h.qs+0), 1);
        auto bits2 = _mm512_inserti32x8(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)iq4l.qs+1)),
                                                               _mm256_loadu_si256((const __m256i *)iq4h.qs+1), 1);
        qx[0] = _mm512_shuffle_epi8(values, _mm512_and_si512(bits1, m4));
        qx[1] = _mm512_shuffle_epi8(values, _mm512_and_si512(bits2, m4));
        qx[2] = _mm512_shuffle_epi8(values, _mm512_and_si512(_mm512_srli_epi16(bits1, 4), m4));
        qx[3] = _mm512_shuffle_epi8(values, _mm512_and_si512(_mm512_srli_epi16(bits2, 4), m4));
        return scales;
    };
    auto dot = [&qx] (__m256i y8) {
        auto y = _mm512_inserti32x8(_mm512_castsi256_si512(y8), y8, 1);
        auto sumi = _mm512_setzero_si512();
        sumi = _mm512_dpbusd_epi32(sumi, qx[0], _mm512_shuffle_epi32(y, _MM_PERM_ENUM(0x00)));
        sumi = _mm512_dpbusd_epi32(sumi, qx[1], _mm512_shuffle_epi32(y, _MM_PERM_ENUM(0x55)));
        sumi = _mm512_dpbusd_epi32(sumi, qx[2], _mm512_shuffle_epi32(y, _MM_PERM_ENUM(0xaa)));
        sumi = _mm512_dpbusd_epi32(sumi, qx[3], _mm512_shuffle_epi32(y, _MM_PERM_ENUM(0xff)));
        return sumi;
    };
    for (int ix = 0; ix < nrc_x; ix += 8) {
        const block_iq4_nl_r4 * iq4l = (const block_iq4_nl_r4 *)((const char *)vx + (ix+0)*bx);
        const block_iq4_nl_r4 * iq4h = (const block_iq4_nl_r4 *)((const char *)vx + (ix+4)*bx);
        for (int ib4 = 0; ib4 < nb/4; ++ib4) {
            for (int iy = 0; iy < nrc_y; ++iy) {
                _mm256_storeu_ps(d8+8*iy, convert_scales((const uint16_t *)q8.y[iy][ib4].d));
            }
            for (int k = 0; k < 4; ++k) {
                auto scales = prepare(iq4l[4*ib4+k], iq4h[4*ib4+k]);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto sumi = dot(_mm256_loadu_si256((const __m256i*)q8.y[iy][ib4].qs+k));
                    auto dy = _mm512_set1_ps(d8[8*iy+k]);
                    acc[2*iy+0] = _mm512_fmadd_ps(_mm512_mul_ps(scales, dy), _mm512_cvtepi32_ps(sumi), acc[2*iy+0]);
                    acc[2*iy+1] = _mm512_fmadd_ps(scales, _mm512_set1_ps(d8[8*iy+k+4]), acc[2*iy+1]);
                }
            }
        }
        for (int ib = 4*(nb/4); ib < nb; ++ib) {
            auto scales = prepare(iq4l[ib], iq4h[ib]);
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto qy = (const block_q8_2 *)q8.y[iy];
                auto sumi = dot(_mm256_loadu_si256((const __m256i*)qy[ib].qs));
                float   d = GGML_BF16_TO_FP32(ggml_bf16_t{qy[ib].d});
                int16_t m = *(const int16_t *)&qy[ib].s;
                auto dy = _mm512_set1_ps(d);
                acc[2*iy+0] = _mm512_fmadd_ps(_mm512_mul_ps(scales, dy), _mm512_cvtepi32_ps(sumi), acc[2*iy+0]);
                acc[2*iy+1] = _mm512_fmadd_ps(scales, _mm512_set1_ps(d*m), acc[2*iy+1]);
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            auto sum512 = _mm512_fmadd_ps(_mm512_set1_ps(-64.f), acc[2*iy+1], acc[2*iy+0]);
            acc[2*iy+0] = acc[2*iy+1] = _mm512_setzero_ps();
            auto sum1 = _mm_add_ps(_mm512_extractf32x4_ps(sum512, 0), _mm512_extractf32x4_ps(sum512, 1));
            auto sum2 = _mm_add_ps(_mm512_extractf32x4_ps(sum512, 2), _mm512_extractf32x4_ps(sum512, 3));
            info.store(ix+0, iy, sum1);
            info.store(ix+4, iy, sum2);
        }
    }
}
#else
template <int nrc_y>
static void mul_mat_iq4_nl_r4_q8_2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%4 == 0);
    Q8<nrc_y, block_q8_2_x4> q8(info);
    auto m4 = _mm256_set1_epi8(0xf);
#ifndef HAVE_VNNI256
    auto m1 = _mm256_set1_epi16(1);
#endif
    auto values128 = _mm_loadu_si128((const __m128i *)iq4k_values);
    auto values = MM256_SET1_M128I(values128);
    int nb = n / QK4_NL;
    __m256 acc[nrc_y] = {};
    __m256i qs[4];
    float d8[4*nrc_y];
    auto prepare = [&qs, &values, &m4] (const block_iq4_nl_r4& iq4) {
        auto scales128 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)iq4.d));
        auto scales = _mm256_set_m128(scales128, scales128);
        auto bits1 = _mm256_loadu_si256((const __m256i *)iq4.qs+0);
        auto bits2 = _mm256_loadu_si256((const __m256i *)iq4.qs+1);
        qs[0] = _mm256_shuffle_epi8(values, _mm256_and_si256(bits1, m4));
        qs[1] = _mm256_shuffle_epi8(values, _mm256_and_si256(bits2, m4));
        qs[2] = _mm256_shuffle_epi8(values, _mm256_and_si256(_mm256_srli_epi16(bits1, 4), m4));
        qs[3] = _mm256_shuffle_epi8(values, _mm256_and_si256(_mm256_srli_epi16(bits2, 4), m4));
        return scales;
    };
#ifdef HAVE_VNNI256
    auto dot = [&qs] (__m256i y) {
        auto sumi = _mm256_setzero_si256();
        sumi = ggml_mm256_dpbusd_epi32(sumi, _mm256_sign_epi8(qs[0], qs[0]), _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0x00), qs[0]));
        sumi = ggml_mm256_dpbusd_epi32(sumi, _mm256_sign_epi8(qs[1], qs[1]), _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0x55), qs[1]));
        sumi = ggml_mm256_dpbusd_epi32(sumi, _mm256_sign_epi8(qs[2], qs[2]), _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0xaa), qs[2]));
        sumi = ggml_mm256_dpbusd_epi32(sumi, _mm256_sign_epi8(qs[3], qs[3]), _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0xff), qs[3]));
        return sumi;
    };
#else
    auto dot = [&qs, &m1] (__m256i y) {
        auto u1 = _mm256_sign_epi8(qs[0], qs[0]);
        auto u2 = _mm256_sign_epi8(qs[1], qs[1]);
        auto sumi1 = _mm256_add_epi32(
                _mm256_madd_epi16(m1, _mm256_maddubs_epi16(u1, _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0x00), qs[0]))),
                _mm256_madd_epi16(m1, _mm256_maddubs_epi16(u2, _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0x55), qs[1]))));
        u1 = _mm256_sign_epi8(qs[2], qs[2]);
        u2 = _mm256_sign_epi8(qs[3], qs[3]);
        auto sumi2 = _mm256_add_epi32(
                _mm256_madd_epi16(m1, _mm256_maddubs_epi16(u1, _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0xaa), qs[2]))),
                _mm256_madd_epi16(m1, _mm256_maddubs_epi16(u2, _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0xff), qs[3]))));
        return _mm256_add_epi32(sumi1, sumi2);
    };
#endif
    for (int ix = 0; ix < nrc_x; ix += 4) {
        const block_iq4_nl_r4 * iq4 = (const block_iq4_nl_r4 *)((const char *)vx + ix*bx);
        for (int ib4 = 0; ib4 < nb/4; ++ib4) {
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto aux = _mm_slli_epi32(_mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)q8.y[iy][ib4].d)), 16);
                _mm_storeu_ps(d8+4*iy, _mm_castsi128_ps(aux));
            }
            for (int k = 0; k < 4; ++k) {
                auto scales = prepare(iq4[4*ib4+k]);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto sumi = dot(_mm256_loadu_si256((const __m256i*)q8.y[iy][ib4].qs+k));
                    auto d4d8 = _mm256_mul_ps(scales, _mm256_set1_ps(d8[4*iy+k]));
                    acc[iy] = _mm256_fmadd_ps(d4d8, _mm256_cvtepi32_ps(sumi), acc[iy]);
                }
            }
        }
        for (int ib = 4*(nb/4); ib < nb; ++ib) {
            auto scales = prepare(iq4[ib]);
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto qy = (const block_q8_1 *)q8.y[iy];
                auto sumi = dot(_mm256_loadu_si256((const __m256i*)qy[ib].qs));
                ggml_bf16_t d{qy[ib].d};
                auto d4d8 = _mm256_mul_ps(scales, _mm256_set1_ps(GGML_BF16_TO_FP32(d)));
                acc[iy] = _mm256_fmadd_ps(d4d8, _mm256_cvtepi32_ps(sumi), acc[iy]);
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            auto sum = _mm_add_ps(_mm256_castps256_ps128(acc[iy]), _mm256_extractf128_ps(acc[iy], 1));
            info.store(ix, iy, sum);
            acc[iy] = _mm256_setzero_ps();
        }
    }
}
#endif

inline void prepare_q4_0_quants_avx2(const uint8_t * qs, __m256i * v, const __m256i& m4) {
    auto bits1 = _mm256_loadu_si256((const __m256i *)qs+0);
    auto bits2 = _mm256_loadu_si256((const __m256i *)qs+1);
    auto bits3 = _mm256_loadu_si256((const __m256i *)qs+2);
    auto bits4 = _mm256_loadu_si256((const __m256i *)qs+3);
    v[0] = _mm256_and_si256(bits1, m4);
    v[1] = _mm256_and_si256(bits2, m4);
    v[2] = _mm256_and_si256(bits3, m4);
    v[3] = _mm256_and_si256(bits4, m4);
    v[4] = _mm256_and_si256(_mm256_srli_epi16(bits1, 4), m4);
    v[5] = _mm256_and_si256(_mm256_srli_epi16(bits2, 4), m4);
    v[6] = _mm256_and_si256(_mm256_srli_epi16(bits3, 4), m4);
    v[7] = _mm256_and_si256(_mm256_srli_epi16(bits4, 4), m4);
}

inline __m256i accum_q4_0_quants(const __m256i * v, const int8_t * qs) {
#ifdef HAVE_VNNI256
    auto y4l = _mm_loadu_si128((const __m128i*)qs+0);
    auto y4h = _mm_loadu_si128((const __m128i*)qs+1);
    auto yl  = MM256_SET1_M128I(y4l);
    auto yh  = MM256_SET1_M128I(y4h);
    auto sumi = _mm256_setzero_si256();
    sumi = ggml_mm256_dpbusd_epi32(sumi, v[0], _mm256_shuffle_epi32(yl, 0x00));
    sumi = ggml_mm256_dpbusd_epi32(sumi, v[1], _mm256_shuffle_epi32(yl, 0x55));
    sumi = ggml_mm256_dpbusd_epi32(sumi, v[2], _mm256_shuffle_epi32(yl, 0xaa));
    sumi = ggml_mm256_dpbusd_epi32(sumi, v[3], _mm256_shuffle_epi32(yl, 0xff));
    sumi = ggml_mm256_dpbusd_epi32(sumi, v[4], _mm256_shuffle_epi32(yh, 0x00));
    sumi = ggml_mm256_dpbusd_epi32(sumi, v[5], _mm256_shuffle_epi32(yh, 0x55));
    sumi = ggml_mm256_dpbusd_epi32(sumi, v[6], _mm256_shuffle_epi32(yh, 0xaa));
    sumi = ggml_mm256_dpbusd_epi32(sumi, v[7], _mm256_shuffle_epi32(yh, 0xff));
#else
    auto sumi1 = _mm256_add_epi16(_mm256_maddubs_epi16(v[0], _mm256_set1_epi32(*((const int32_t *)(qs +  0)))),
                                  _mm256_maddubs_epi16(v[1], _mm256_set1_epi32(*((const int32_t *)(qs +  4)))));
    auto sumi2 = _mm256_add_epi16(_mm256_maddubs_epi16(v[2], _mm256_set1_epi32(*((const int32_t *)(qs +  8)))),
                                  _mm256_maddubs_epi16(v[3], _mm256_set1_epi32(*((const int32_t *)(qs + 12)))));
    auto sumi3 = _mm256_add_epi16(_mm256_maddubs_epi16(v[4], _mm256_set1_epi32(*((const int32_t *)(qs + 16)))),
                                  _mm256_maddubs_epi16(v[5], _mm256_set1_epi32(*((const int32_t *)(qs + 20)))));
    auto sumi4 = _mm256_add_epi16(_mm256_maddubs_epi16(v[6], _mm256_set1_epi32(*((const int32_t *)(qs + 24)))),
                                  _mm256_maddubs_epi16(v[7], _mm256_set1_epi32(*((const int32_t *)(qs + 28)))));
    auto sumi = _mm256_madd_epi16(_mm256_set1_epi16(1), _mm256_add_epi16(_mm256_add_epi16(sumi1, sumi2), _mm256_add_epi16(sumi3, sumi4)));
#endif
    return sumi;
}

template <int nrc_y>
static void mul_mat_q4_0_r8_q8_2_avx2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%8 == 0);
    Q8<nrc_y, block_q8_2_x4> q8(info);
    auto m4 = _mm256_set1_epi8(0xf);
    int nb = n / QK4_NL;
    __m256i v[8];
    if constexpr (nrc_y == 1) {
        union { __m256 vec; float val[8]; } helper;
        for (int ix = 0; ix < nrc_x; ix += 8) {
            const block_iq4_nl_r8 * iq4 = (const block_iq4_nl_r8 *)((const char *)vx + ix*bx);
            auto acc1 = _mm256_setzero_ps();
            auto acc2 = _mm256_setzero_ps();
            for (int ib4 = 0; ib4 < nb/4; ++ib4) {
                helper.vec = convert_scales((const uint16_t *)q8.y[0][ib4].d);
                for (int k = 0; k < 4; ++k) {
                    auto scales = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)iq4[4*ib4+k].d));
                    prepare_q4_0_quants_avx2(iq4[4*ib4+k].qs, v, m4);
                    auto sumi = accum_q4_0_quants(v, q8.y[0][ib4].qs+32*k);
                    auto d4d8 = _mm256_mul_ps(scales, _mm256_set1_ps(helper.val[k]));
                    acc1 = _mm256_fmadd_ps(d4d8, _mm256_cvtepi32_ps(sumi), acc1);
                    acc2 = _mm256_fmadd_ps(scales, _mm256_set1_ps(helper.val[k+4]), acc2);
                }
            }
            for (int ib = 4*(nb/4); ib < nb; ++ib) {
                auto qy = (const block_q8_2 *)q8.y[0];
                auto scales = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)iq4[ib].d));
                prepare_q4_0_quants_avx2(iq4[ib].qs, v, m4);
                auto sumi = accum_q4_0_quants(v, qy[ib].qs);
                auto [d8, m8] = ScaleHelperQ8_2::prepare1(qy + ib);
                auto d4d8 = _mm256_mul_ps(scales, _mm256_set1_ps(d8));
                acc1 = _mm256_fmadd_ps(d4d8, _mm256_cvtepi32_ps(sumi), acc1);
                acc2 = _mm256_fmadd_ps(scales, _mm256_set1_ps(m8), acc2);
            }
            acc1 = _mm256_fmadd_ps(acc2, _mm256_set1_ps(-8.f), acc1);
            info.store(ix, 0, acc1);
        }
    }
    else {
    __m256 acc[nrc_y] = {};
    float d8[8*nrc_y];
    for (int ix = 0; ix < nrc_x; ix += 8) {
        const block_iq4_nl_r8 * iq4 = (const block_iq4_nl_r8 *)((const char *)vx + ix*bx);
        for (int ib4 = 0; ib4 < nb/4; ++ib4) {
            {
                __m256 d4[4];
                for (int k = 0; k < 4; ++k) {
                    d4[k] = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)iq4[4*ib4+k].d));
                }
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto scales = convert_scales((const uint16_t *)q8.y[iy][ib4].d);
                    _mm256_storeu_ps(d8 + 8*iy, scales);
                    auto m4 = _mm256_extractf128_ps(scales, 1);
                    auto m8 = _mm256_set_m128(m4, m4);
                    auto sumf = _mm256_mul_ps(d4[0], _mm256_shuffle_ps(m8, m8, 0x00));
                    sumf = _mm256_fmadd_ps(d4[1], _mm256_shuffle_ps(m8, m8, 0x55), sumf);
                    sumf = _mm256_fmadd_ps(d4[2], _mm256_shuffle_ps(m8, m8, 0xaa), sumf);
                    sumf = _mm256_fmadd_ps(d4[3], _mm256_shuffle_ps(m8, m8, 0xff), sumf);
                    acc[iy] = _mm256_fmadd_ps(sumf, _mm256_set1_ps(-8.f), acc[iy]);
                }
            }
            for (int k = 0; k < 4; ++k) {
                auto scales = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)iq4[4*ib4+k].d));
                prepare_q4_0_quants_avx2(iq4[4*ib4+k].qs, v, m4);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto sumi = accum_q4_0_quants(v, q8.y[iy][ib4].qs+32*k);
                    auto d4d8 = _mm256_mul_ps(scales, _mm256_set1_ps(d8[8*iy+k]));
                    acc[iy] = _mm256_fmadd_ps(d4d8, _mm256_cvtepi32_ps(sumi), acc[iy]);
                }
            }
        }
        for (int ib = 4*(nb/4); ib < nb; ++ib) {
            auto scales = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)iq4[ib].d));
            auto scales_m = _mm256_mul_ps(scales, _mm256_set1_ps(-8.f));
            prepare_q4_0_quants_avx2(iq4[ib].qs, v, m4);
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto qy = (const block_q8_2 *)q8.y[iy];
                auto sumi = accum_q4_0_quants(v, qy[ib].qs);
                auto [d8, m8] = ScaleHelperQ8_2::prepare1(qy + ib);
                auto d4d8 = _mm256_mul_ps(scales, _mm256_set1_ps(d8));
                acc[iy] = _mm256_fmadd_ps(d4d8, _mm256_cvtepi32_ps(sumi), acc[iy]);
                acc[iy] = _mm256_fmadd_ps(scales_m, _mm256_set1_ps(m8), acc[iy]);
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix, iy, acc[iy]);
            acc[iy] = _mm256_setzero_ps();
        }
    }
    }
}

inline void prepare_q2_0_r8(const uint8_t * qs, __m256i * v) {
    const __m256i m2 = _mm256_set1_epi8(0x03);
    auto bits1 = _mm256_loadu_si256((const __m256i *)(qs +  0));
    auto bits2 = _mm256_loadu_si256((const __m256i *)(qs + 32));
    v[0] = _mm256_and_si256(bits1, m2);
    v[1] = _mm256_and_si256(_mm256_srli_epi16(bits1, 2), m2);
    v[2] = _mm256_and_si256(_mm256_srli_epi16(bits1, 4), m2);
    v[3] = _mm256_and_si256(_mm256_srli_epi16(bits1, 6), m2);
    v[4] = _mm256_and_si256(bits2, m2);
    v[5] = _mm256_and_si256(_mm256_srli_epi16(bits2, 2), m2);
    v[6] = _mm256_and_si256(_mm256_srli_epi16(bits2, 4), m2);
    v[7] = _mm256_and_si256(_mm256_srli_epi16(bits2, 6), m2);
}

inline __m256i accum_q2_0_r8(const __m256i * v, const int8_t * y) {
#ifdef HAVE_VNNI256
    __m256i sumi = _mm256_setzero_si256();
    for (int j = 0; j < 8; ++j) {
        sumi = ggml_mm256_dpbusd_epi32(sumi, v[j], _mm256_set1_epi32(*(const int32_t *)(y + 4*j)));
    }
    return sumi;
#else
    auto sum16 = _mm256_setzero_si256();
    for (int j = 0; j < 8; ++j) {
        sum16 = _mm256_add_epi16(sum16, _mm256_maddubs_epi16(v[j], _mm256_set1_epi32(*(const int32_t *)(y + 4*j))));
    }
    return _mm256_madd_epi16(_mm256_set1_epi16(1), sum16);
#endif
}

template <int nrc_y>
static void mul_mat_q2_0_r8_q8_2_avx2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%8 == 0);
    Q8<nrc_y, block_q8_2_x4> q8(info);
    int nb = n / QK2_0;
    __m256i v[8];
    if constexpr (nrc_y == 1) {
        union { __m256 vec; float val[8]; } helper;
        for (int ix = 0; ix < nrc_x; ix += 8) {
            const block_q2_0_r8 * iq2 = (const block_q2_0_r8 *)((const char *)vx + ix*bx);
            auto acc1 = _mm256_setzero_ps();
            auto acc2 = _mm256_setzero_ps();
            for (int ib4 = 0; ib4 < nb/2; ++ib4) {
                helper.vec = convert_scales((const uint16_t *)q8.y[0][ib4].d);
                for (int k = 0; k < 4; ++k) {
                    int ib = 2*ib4 + (k>>1);
                    auto scales = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)iq2[ib].d));
                    prepare_q2_0_r8(iq2[ib].qs + 64*(k&1), v);
                    auto sumi = accum_q2_0_r8(v, q8.y[0][ib4].qs + 32*k);
                    auto d2d8 = _mm256_mul_ps(scales, _mm256_set1_ps(helper.val[k]));
                    acc1 = _mm256_fmadd_ps(d2d8, _mm256_cvtepi32_ps(sumi), acc1);
                    acc2 = _mm256_fmadd_ps(scales, _mm256_set1_ps(helper.val[k+4]), acc2);
                }
            }
            for (int ib = 2*(nb/2); ib < nb; ++ib) {
                auto qy = (const block_q8_2 *)q8.y[0];
                auto scales = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)iq2[ib].d));
                for (int sub = 0; sub < 2; ++sub) {
                    prepare_q2_0_r8(iq2[ib].qs + 64*sub, v);
                    auto sumi = accum_q2_0_r8(v, qy[2*ib+sub].qs);
                    auto [d8, m8] = ScaleHelperQ8_2::prepare1(qy + 2*ib + sub);
                    auto d2d8 = _mm256_mul_ps(scales, _mm256_set1_ps(d8));
                    acc1 = _mm256_fmadd_ps(d2d8, _mm256_cvtepi32_ps(sumi), acc1);
                    acc2 = _mm256_fmadd_ps(scales, _mm256_set1_ps(m8), acc2);
                }
            }
            acc1 = _mm256_fmadd_ps(acc2, _mm256_set1_ps(-1.f), acc1);
            info.store(ix, 0, acc1);
        }
    }
    else {
        __m256 acc[nrc_y] = {};
        float d8[8*nrc_y];
        for (int ix = 0; ix < nrc_x; ix += 8) {
            const block_q2_0_r8 * iq2 = (const block_q2_0_r8 *)((const char *)vx + ix*bx);
            for (int ib4 = 0; ib4 < nb/2; ++ib4) {
                __m256 d2[2];
                for (int b = 0; b < 2; ++b) {
                    d2[b] = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)iq2[2*ib4+b].d));
                }
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto scales = convert_scales((const uint16_t *)q8.y[iy][ib4].d);
                    _mm256_storeu_ps(d8 + 8*iy, scales);
                    auto m4 = _mm256_extractf128_ps(scales, 1);
                    auto m8 = _mm256_set_m128(m4, m4);
                    auto mlo = _mm256_add_ps(_mm256_shuffle_ps(m8, m8, 0x00), _mm256_shuffle_ps(m8, m8, 0x55));
                    auto mhi = _mm256_add_ps(_mm256_shuffle_ps(m8, m8, 0xaa), _mm256_shuffle_ps(m8, m8, 0xff));
                    auto sumf = _mm256_mul_ps(d2[0], mlo);
                    sumf = _mm256_fmadd_ps(d2[1], mhi, sumf);
                    acc[iy] = _mm256_fmadd_ps(sumf, _mm256_set1_ps(-1.f), acc[iy]);
                }
                for (int k = 0; k < 4; ++k) {
                    int b = k>>1;
                    auto scales = d2[b];
                    prepare_q2_0_r8(iq2[2*ib4+b].qs + 64*(k&1), v);
                    for (int iy = 0; iy < nrc_y; ++iy) {
                        auto sumi = accum_q2_0_r8(v, q8.y[iy][ib4].qs + 32*k);
                        auto d2d8 = _mm256_mul_ps(scales, _mm256_set1_ps(d8[8*iy+k]));
                        acc[iy] = _mm256_fmadd_ps(d2d8, _mm256_cvtepi32_ps(sumi), acc[iy]);
                    }
                }
            }
            for (int ib = 2*(nb/2); ib < nb; ++ib) {
                auto scales = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)iq2[ib].d));
                auto scales_m = _mm256_mul_ps(scales, _mm256_set1_ps(-1.f));
                for (int sub = 0; sub < 2; ++sub) {
                    prepare_q2_0_r8(iq2[ib].qs + 64*sub, v);
                    for (int iy = 0; iy < nrc_y; ++iy) {
                        auto qy = (const block_q8_2 *)q8.y[iy];
                        auto sumi = accum_q2_0_r8(v, qy[2*ib+sub].qs);
                        auto [d8v, m8v] = ScaleHelperQ8_2::prepare1(qy + 2*ib + sub);
                        auto d2d8 = _mm256_mul_ps(scales, _mm256_set1_ps(d8v));
                        acc[iy] = _mm256_fmadd_ps(d2d8, _mm256_cvtepi32_ps(sumi), acc[iy]);
                        acc[iy] = _mm256_fmadd_ps(scales_m, _mm256_set1_ps(m8v), acc[iy]);
                    }
                }
            }
            for (int iy = 0; iy < nrc_y; ++iy) {
                info.store(ix, iy, acc[iy]);
                acc[iy] = _mm256_setzero_ps();
            }
        }
    }
}

template <int nrc_y>
static void mul_mat_q2_0_r8_q8_2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    mul_mat_q2_0_r8_q8_2_avx2<nrc_y>(n, vx, bx, info, nrc_x);
}

#ifdef HAVE_FANCY_SIMD
template <int nrc_y>
static void mul_mat_q4_0_r8_q8_2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    if constexpr (nrc_y == 1) {
        mul_mat_q4_0_r8_q8_2_avx2<1>(n, vx, bx, info, nrc_x);
        return;
    }
    GGML_ASSERT(nrc_x%16 == 0);
    Q8<nrc_y, block_q8_2_x4> q8(info);
    auto m4 = _mm512_set1_epi8(0xf);
    int nb = n / QK4_NL;
    __m512  acc[2*nrc_y] = {};
    __m512i qx[8];
    auto prepare = [&qx, &m4] (const block_iq4_nl_r8& iq4l, const block_iq4_nl_r8& iq4h) {
        auto scales1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)iq4l.d));
        auto scales2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)iq4h.d));
        auto scales = _mm512_insertf32x8(_mm512_castps256_ps512(scales1), scales2, 1);
        for (int j = 0; j < 4; ++j) {
            auto bits = _mm512_inserti32x8(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)iq4l.qs+j)),
                    _mm256_loadu_si256((const __m256i *)iq4h.qs+j), 1);
            qx[j+0] = _mm512_and_si512(bits, m4);
            qx[j+4] = _mm512_and_si512(_mm512_srli_epi16(bits, 4), m4);
        }
        return scales;
    };
    auto dot = [&qx] (const int8_t * qy) {
        auto sumi1 = _mm512_setzero_si512();
        auto sumi2 = _mm512_setzero_si512();
        sumi1 = _mm512_dpbusd_epi32(sumi1, qx[0], _mm512_set1_epi32(*(const int32_t *)(qy +  0)));
        sumi2 = _mm512_dpbusd_epi32(sumi2, qx[1], _mm512_set1_epi32(*(const int32_t *)(qy +  4)));
        sumi1 = _mm512_dpbusd_epi32(sumi1, qx[2], _mm512_set1_epi32(*(const int32_t *)(qy +  8)));
        sumi2 = _mm512_dpbusd_epi32(sumi2, qx[3], _mm512_set1_epi32(*(const int32_t *)(qy + 12)));
        sumi1 = _mm512_dpbusd_epi32(sumi1, qx[4], _mm512_set1_epi32(*(const int32_t *)(qy + 16)));
        sumi2 = _mm512_dpbusd_epi32(sumi2, qx[5], _mm512_set1_epi32(*(const int32_t *)(qy + 20)));
        sumi1 = _mm512_dpbusd_epi32(sumi1, qx[6], _mm512_set1_epi32(*(const int32_t *)(qy + 24)));
        sumi2 = _mm512_dpbusd_epi32(sumi2, qx[7], _mm512_set1_epi32(*(const int32_t *)(qy + 28)));
        return _mm512_add_epi32(sumi1, sumi2);
        //auto y4l = _mm_loadu_si128((const __m128i*)qy+0);
        //auto y4h = _mm_loadu_si128((const __m128i*)qy+1);
        //auto y8l = MM256_SET1_M128I(y4l);
        //auto y8h = MM256_SET1_M128I(y4h);
        //auto yl = _mm512_inserti32x8(_mm512_castsi256_si512(y8l), y8l, 1);
        //auto yh = _mm512_inserti32x8(_mm512_castsi256_si512(y8h), y8h, 1);
        //auto sumi = _mm512_setzero_si512();
        //sumi = _mm512_dpbusd_epi32(sumi, qx[0], _mm512_shuffle_epi32(yl, _MM_PERM_ENUM(0x00)));
        //sumi = _mm512_dpbusd_epi32(sumi, qx[1], _mm512_shuffle_epi32(yl, _MM_PERM_ENUM(0x55)));
        //sumi = _mm512_dpbusd_epi32(sumi, qx[2], _mm512_shuffle_epi32(yl, _MM_PERM_ENUM(0xaa)));
        //sumi = _mm512_dpbusd_epi32(sumi, qx[3], _mm512_shuffle_epi32(yl, _MM_PERM_ENUM(0xff)));
        //sumi = _mm512_dpbusd_epi32(sumi, qx[4], _mm512_shuffle_epi32(yh, _MM_PERM_ENUM(0x00)));
        //sumi = _mm512_dpbusd_epi32(sumi, qx[5], _mm512_shuffle_epi32(yh, _MM_PERM_ENUM(0x55)));
        //sumi = _mm512_dpbusd_epi32(sumi, qx[6], _mm512_shuffle_epi32(yh, _MM_PERM_ENUM(0xaa)));
        //sumi = _mm512_dpbusd_epi32(sumi, qx[7], _mm512_shuffle_epi32(yh, _MM_PERM_ENUM(0xff)));
        //return sumi;
    };
    float d8[8*nrc_y];
    for (int ix = 0; ix < nrc_x; ix += 16) {
        const block_iq4_nl_r8 * iq4l = (const block_iq4_nl_r8 *)((const char *)vx + (ix+0)*bx);
        const block_iq4_nl_r8 * iq4h = (const block_iq4_nl_r8 *)((const char *)vx + (ix+8)*bx);
        for (int ib4 = 0; ib4 < nb/4; ++ib4) {
            for (int iy = 0; iy < nrc_y; ++iy) {
                _mm256_storeu_ps(d8+8*iy, convert_scales((const uint16_t *)q8.y[iy][ib4].d));
            }
            for (int k = 0; k < 4; ++k) {
                auto scales = prepare(iq4l[4*ib4+k], iq4h[4*ib4+k]);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto sumi = dot(q8.y[iy][ib4].qs+32*k);
                    auto dy = _mm512_set1_ps(d8[8*iy+k]);
                    acc[2*iy+0] = _mm512_fmadd_ps(_mm512_mul_ps(scales, dy), _mm512_cvtepi32_ps(sumi), acc[2*iy+0]);
                    acc[2*iy+1] = _mm512_fmadd_ps(scales, _mm512_set1_ps(d8[8*iy+k+4]), acc[2*iy+1]);
                }
            }
        }
        for (int ib = 4*(nb/4); ib < nb; ++ib) {
            auto scales = prepare(iq4l[ib], iq4h[ib]);
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto qy = (const block_q8_1 *)q8.y[iy];
                auto sumi = dot(qy[ib].qs);
                auto [d8, m8] = ScaleHelperQ8_2::prepare1(qy + ib);
                auto dy = _mm512_set1_ps(d8);
                acc[2*iy+0] = _mm512_fmadd_ps(_mm512_mul_ps(scales, dy), _mm512_cvtepi32_ps(sumi), acc[2*iy+0]);
                acc[2*iy+1] = _mm512_fmadd_ps(scales, _mm512_set1_ps(m8), acc[2*iy+1]);
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            auto sum = _mm512_fmadd_ps(_mm512_set1_ps(-8.f), acc[2*iy+1], acc[2*iy+0]);
            acc[2*iy+0] = acc[2*iy+1] = _mm512_setzero_ps();
            info.store(ix, iy, sum);
        }
    }
}
#else
template <int nrc_y>
static void mul_mat_q4_0_r8_q8_2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    mul_mat_q4_0_r8_q8_2_avx2<nrc_y>(n, vx, bx, info, nrc_x);
}
#endif

inline void prepare_mxfp4_quants_avx2(const uint8_t * qs, __m256i * v, const __m256i& m4, const __m256i & table) {
    auto bits1 = _mm256_loadu_si256((const __m256i *)qs+0);
    auto bits2 = _mm256_loadu_si256((const __m256i *)qs+1);
    auto bits3 = _mm256_loadu_si256((const __m256i *)qs+2);
    auto bits4 = _mm256_loadu_si256((const __m256i *)qs+3);
    v[0] = _mm256_shuffle_epi8(table, _mm256_and_si256(bits1, m4));
    v[1] = _mm256_shuffle_epi8(table, _mm256_and_si256(bits2, m4));
    v[2] = _mm256_shuffle_epi8(table, _mm256_and_si256(bits3, m4));
    v[3] = _mm256_shuffle_epi8(table, _mm256_and_si256(bits4, m4));
    v[4] = _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_srli_epi16(bits1, 4), m4));
    v[5] = _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_srli_epi16(bits2, 4), m4));
    v[6] = _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_srli_epi16(bits3, 4), m4));
    v[7] = _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_srli_epi16(bits4, 4), m4));
}

inline __m256i accum_mxfp4_quants(const __m256i * v, const int8_t * qs) {
#ifdef HAVE_VNNI256
    auto sumi = _mm256_setzero_si256();
    sumi = ggml_mm256_dpbusd_epi32(sumi, v[0], _mm256_set1_epi32(*((const int32_t *)(qs +  0))));
    sumi = ggml_mm256_dpbusd_epi32(sumi, v[1], _mm256_set1_epi32(*((const int32_t *)(qs +  4))));
    sumi = ggml_mm256_dpbusd_epi32(sumi, v[2], _mm256_set1_epi32(*((const int32_t *)(qs +  8))));
    sumi = ggml_mm256_dpbusd_epi32(sumi, v[3], _mm256_set1_epi32(*((const int32_t *)(qs + 12))));
    sumi = ggml_mm256_dpbusd_epi32(sumi, v[4], _mm256_set1_epi32(*((const int32_t *)(qs + 16))));
    sumi = ggml_mm256_dpbusd_epi32(sumi, v[5], _mm256_set1_epi32(*((const int32_t *)(qs + 20))));
    sumi = ggml_mm256_dpbusd_epi32(sumi, v[6], _mm256_set1_epi32(*((const int32_t *)(qs + 24))));
    sumi = ggml_mm256_dpbusd_epi32(sumi, v[7], _mm256_set1_epi32(*((const int32_t *)(qs + 28))));
#else
    auto load_y = [] (const int8_t * qs) {
        return _mm256_castps_si256(_mm256_broadcast_ss((const float *)qs));
    };
    auto sumi1 = _mm256_add_epi16(_mm256_maddubs_epi16(v[0], load_y(qs +  0)), _mm256_maddubs_epi16(v[1], load_y(qs +  4)));
    auto sumi2 = _mm256_add_epi16(_mm256_maddubs_epi16(v[2], load_y(qs +  8)), _mm256_maddubs_epi16(v[3], load_y(qs + 12)));
    auto sumi3 = _mm256_add_epi16(_mm256_maddubs_epi16(v[4], load_y(qs + 16)), _mm256_maddubs_epi16(v[5], load_y(qs + 20)));
    auto sumi4 = _mm256_add_epi16(_mm256_maddubs_epi16(v[6], load_y(qs + 24)), _mm256_maddubs_epi16(v[7], load_y(qs + 28)));
    //auto sumi1 = _mm256_add_epi16(_mm256_maddubs_epi16(v[0], _mm256_set1_epi32(*((const int32_t *)(qs +  0)))),
    //                              _mm256_maddubs_epi16(v[1], _mm256_set1_epi32(*((const int32_t *)(qs +  4)))));
    //auto sumi2 = _mm256_add_epi16(_mm256_maddubs_epi16(v[2], _mm256_set1_epi32(*((const int32_t *)(qs +  8)))),
    //                              _mm256_maddubs_epi16(v[3], _mm256_set1_epi32(*((const int32_t *)(qs + 12)))));
    //auto sumi3 = _mm256_add_epi16(_mm256_maddubs_epi16(v[4], _mm256_set1_epi32(*((const int32_t *)(qs + 16)))),
    //                              _mm256_maddubs_epi16(v[5], _mm256_set1_epi32(*((const int32_t *)(qs + 20)))));
    //auto sumi4 = _mm256_add_epi16(_mm256_maddubs_epi16(v[6], _mm256_set1_epi32(*((const int32_t *)(qs + 24)))),
    //                              _mm256_maddubs_epi16(v[7], _mm256_set1_epi32(*((const int32_t *)(qs + 28)))));
    auto m1 = _mm256_set1_epi16(1);
    auto sumi12 = _mm256_add_epi16(sumi1, sumi2);
    auto sumi34 = _mm256_add_epi16(sumi3, sumi4);
    auto sumi = _mm256_add_epi32(_mm256_madd_epi16(m1, sumi12), _mm256_madd_epi16(m1, sumi34));
#endif
    return sumi;
}

inline __m256 convert_mxfp4_scales(const uint8_t * e) {
    auto aux  = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)e));
    auto mask = _mm256_cmpgt_epi32(aux, _mm256_set1_epi32(1));
    auto d1   = _mm256_slli_epi32(_mm256_sub_epi32(aux, _mm256_set1_epi32(1)), 23);
    auto d2   = _mm256_slli_epi32(_mm256_add_epi32(aux, _mm256_set1_epi32(1)), 21);
    return _mm256_castsi256_ps(_mm256_blendv_epi8(d2, d1, mask));
    //return _mm256_castsi256_ps(_mm256_or_si256(_mm256_and_si256(mask, d1), _mm256_andnot_si256(mask, d2)));
}

#ifndef HAVE_VNNI256
template <int nrc_y>
static inline void mxfp4_r8_q8_2_block_avx2(
        const uint8_t * __restrict__ qs,
        const uint8_t * __restrict__ e,
        const char * const * __restrict__ yc,
        int y_off,
        const float * __restrict__ dy,
        const int32_t * __restrict__ my,
        int k,
        const __m256i m4,
        const __m256i table,
        const __m256i m1,
        float * __restrict__ acc_buf) {
    alignas(32) int32_t lo32[8 * nrc_y];
    {
        const __m256i v0 = _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_loadu_si256((const __m256i *)qs + 0), m4));
        const __m256i v1 = _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_loadu_si256((const __m256i *)qs + 1), m4));
        const __m256i v2 = _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_loadu_si256((const __m256i *)qs + 2), m4));
        const __m256i v3 = _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_loadu_si256((const __m256i *)qs + 3), m4));
        for (int iy = 0; iy < nrc_y; ++iy) {
            const __m256i y = MM256_SET1_M128I(_mm_loadu_si128((const __m128i *)(yc[iy] + y_off)));
            const __m256i s0 = _mm256_add_epi16(
                _mm256_maddubs_epi16(v0, _mm256_shuffle_epi32(y, 0x00)),
                _mm256_maddubs_epi16(v1, _mm256_shuffle_epi32(y, 0x55)));
            const __m256i s1 = _mm256_add_epi16(
                _mm256_maddubs_epi16(v2, _mm256_shuffle_epi32(y, 0xaa)),
                _mm256_maddubs_epi16(v3, _mm256_shuffle_epi32(y, 0xff)));
            const __m256i sum32 = _mm256_add_epi32(_mm256_madd_epi16(m1, _mm256_add_epi16(s0, s1)), _mm256_set1_epi32(my[4*iy + k]));
            _mm256_store_si256((__m256i *)(lo32 + 8*iy), sum32);
        }
    }
    {
        const __m256i v4 = _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_srli_epi16(_mm256_loadu_si256((const __m256i *)qs + 0), 4), m4));
        const __m256i v5 = _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_srli_epi16(_mm256_loadu_si256((const __m256i *)qs + 1), 4), m4));
        const __m256i v6 = _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_srli_epi16(_mm256_loadu_si256((const __m256i *)qs + 2), 4), m4));
        const __m256i v7 = _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_srli_epi16(_mm256_loadu_si256((const __m256i *)qs + 3), 4), m4));
        const __m256 dx = convert_mxfp4_scales(e);
        for (int iy = 0; iy < nrc_y; ++iy) {
            const __m256i y = MM256_SET1_M128I(_mm_loadu_si128((const __m128i *)(yc[iy] + y_off + 16)));
            const __m256i s0 = _mm256_add_epi16(
                _mm256_maddubs_epi16(v4, _mm256_shuffle_epi32(y, 0x00)),
                _mm256_maddubs_epi16(v5, _mm256_shuffle_epi32(y, 0x55)));
            const __m256i s1 = _mm256_add_epi16(
                _mm256_maddubs_epi16(v6, _mm256_shuffle_epi32(y, 0xaa)),
                _mm256_maddubs_epi16(v7, _mm256_shuffle_epi32(y, 0xff)));
            const __m256i sum32 = _mm256_add_epi32(_mm256_load_si256((const __m256i *)(lo32 + 8*iy)), _mm256_madd_epi16(m1, _mm256_add_epi16(s0, s1)));
            const __m256 a = _mm256_load_ps(acc_buf + 8*iy);
            _mm256_store_ps(acc_buf + 8*iy, _mm256_fmadd_ps(_mm256_mul_ps(dx, _mm256_set1_ps(dy[4*iy + k])), _mm256_cvtepi32_ps(sum32), a));
        }
    }
}

template <int nr, int nrc_y>
static inline void mxfp4_r8_q8_2_small_avx2(
        int nb, int nb4, const void * vx, size_t bx, const DataInfo& info, int first_x, int last_x) {
    const __m256i m4 = _mm256_set1_epi8(0xf);
    const __m256i table = _mm256_add_epi8(MM256_SET1_M128I(_mm_loadu_si128((const __m128i *)kvalues_mxfp4)), _mm256_set1_epi8(12));
    const __m256i m1 = _mm256_set1_epi16(1);
    const __m128i voff = _mm_set1_epi32(-12 & 0xffff);
    const char * yc[nrc_y];
    for (int iy = 0; iy < nrc_y; ++iy) yc[iy] = info.src1_row(iy);
    float dy[4*nrc_y];
    int32_t my[4*nrc_y];
    const block_mxfp4_r8 * x[nr];

    for (int ix = first_x; ix < last_x; ix += 8*nr) {
        for (int r = 0; r < nr; ++r) x[r] = (const block_mxfp4_r8 *)((const char *)vx + (ix + 8*r)*bx);
        __m256 acc[nr*nrc_y];
        for (int i = 0; i < nr*nrc_y; ++i) acc[i] = _mm256_setzero_ps();
        for (int ib = 0, nk; ib < nb; ib += nk) {
            int off;
            if (ib < nb4) {
                nk = 4;
                off = 36*ib + 16;
                for (int iy = 0; iy < nrc_y; ++iy) {
                    const __m128i v = _mm_loadu_si128((const __m128i *)(yc[iy] + 36*ib));
                    _mm_storeu_ps(dy + 4*iy, _mm_castsi128_ps(_mm_unpacklo_epi16(_mm_setzero_si128(), v)));
                    _mm_storeu_si128((__m128i *)(my + 4*iy), _mm_madd_epi16(_mm_unpackhi_epi16(v, _mm_setzero_si128()), voff));
                }
            } else {
                nk = 1;
                off = 36*ib + 4;
                for (int iy = 0; iy < nrc_y; ++iy) {
                    const auto * y = (const block_q8_2 *)yc[iy] + ib;
                    _mm_store_ss(dy + 4*iy, _mm_castsi128_ps(_mm_cvtsi32_si128((int32_t)y->d << 16)));
                    my[4*iy] = -12*(int32_t)*(const int16_t *)&y->s;
                }
            }
            for (int k = 0; k < nk; ++k) {
                __m256i slo[nr*nrc_y], shi[nr*nrc_y];
                for (int i = 0; i < nr*nrc_y; ++i) {
                    slo[i] = _mm256_setzero_si256();
                    shi[i] = _mm256_setzero_si256();
                }
                for (int j = 0; j < 4; ++j) {
                    __m256i vlo[nr], vhi[nr];
                    for (int r = 0; r < nr; ++r) {
                        const __m256i bits = _mm256_loadu_si256((const __m256i *)x[r][ib + k].qs + j);
                        vlo[r] = _mm256_shuffle_epi8(table, _mm256_and_si256(bits, m4));
                        vhi[r] = _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4));
                    }
                    for (int iy = 0; iy < nrc_y; ++iy) {
                        const __m256i y0 = _mm256_set1_epi32(*(const int32_t *)(yc[iy] + off + 32*k + 4*j));
                        for (int r = 0; r < nr; ++r) slo[nr*iy + r] = _mm256_add_epi16(slo[nr*iy + r], _mm256_maddubs_epi16(vlo[r], y0));
                        const __m256i y1 = _mm256_set1_epi32(*(const int32_t *)(yc[iy] + off + 32*k + 4*j + 16));
                        for (int r = 0; r < nr; ++r) shi[nr*iy + r] = _mm256_add_epi16(shi[nr*iy + r], _mm256_maddubs_epi16(vhi[r], y1));
                    }
                }
                __m256 dx[nr];
                for (int r = 0; r < nr; ++r) dx[r] = convert_mxfp4_scales(x[r][ib + k].e);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    const __m256 d = _mm256_set1_ps(dy[4*iy + k]);
                    const __m256i m = _mm256_set1_epi32(my[4*iy + k]);
                    for (int r = 0; r < nr; ++r) {
                        const __m256i sumi = _mm256_add_epi32(m, _mm256_add_epi32(_mm256_madd_epi16(m1, slo[nr*iy + r]), _mm256_madd_epi16(m1, shi[nr*iy + r])));
                        acc[nr*iy + r] = _mm256_fmadd_ps(_mm256_mul_ps(dx[r], d), _mm256_cvtepi32_ps(sumi), acc[nr*iy + r]);
                    }
                }
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            for (int r = 0; r < nr; ++r) info.store(ix + 8*r, iy, acc[nr*iy + r]);
        }
    }
}
#endif

template <int nrc_y>
static void mul_mat_mxfp4_r8_q8_2_avx2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%8 == 0);
#ifndef HAVE_VNNI256
    const int nb = n / QK_MXFP4;
    const int nb4 = 4*(nb/4);
    if constexpr (nrc_y <= 2) {
        const int first_x = 16*(nrc_x/16);
        if (first_x > 0) mxfp4_r8_q8_2_small_avx2<2, nrc_y>(nb, nb4, vx, bx, info, 0, first_x);
        if (first_x < nrc_x) mxfp4_r8_q8_2_small_avx2<1, nrc_y>(nb, nb4, vx, bx, info, first_x, nrc_x);
        return;
    } else {
        const __m256i m4 = _mm256_set1_epi8(0xf);
        const __m256i table = _mm256_add_epi8(MM256_SET1_M128I(_mm_loadu_si128((const __m128i *)kvalues_mxfp4)), _mm256_set1_epi8(12));
        const __m256i m1 = _mm256_set1_epi16(1);
        const __m128i voff = _mm_set1_epi32(-12 & 0xffff);
        const char * yc[nrc_y];
        for (int iy = 0; iy < nrc_y; ++iy) yc[iy] = info.src1_row(iy);
        float dy[4*nrc_y];
        int32_t my[4*nrc_y];
        for (int ix = 0; ix < nrc_x; ix += 8) {
            const auto * iq4 = (const block_mxfp4_r8 *)((const char *)vx + ix*bx);
            alignas(32) float acc_buf[8*nrc_y] = {};
            for (int ib = 0, nk; ib < nb; ib += nk) {
                int off;
                if (ib < nb4) {
                    nk = 4;
                    off = 36*ib + 16;
                    for (int iy = 0; iy < nrc_y; ++iy) {
                        const __m128i v = _mm_loadu_si128((const __m128i *)(yc[iy] + 36*ib));
                        _mm_storeu_ps(dy + 4*iy, _mm_castsi128_ps(_mm_unpacklo_epi16(_mm_setzero_si128(), v)));
                        _mm_storeu_si128((__m128i *)(my + 4*iy), _mm_madd_epi16(_mm_unpackhi_epi16(v, _mm_setzero_si128()), voff));
                    }
                } else {
                    nk = 1;
                    off = 36*ib + 4;
                    for (int iy = 0; iy < nrc_y; ++iy) {
                        const auto * y = (const block_q8_2 *)yc[iy] + ib;
                        _mm_store_ss(dy + 4*iy, _mm_castsi128_ps(_mm_cvtsi32_si128((int32_t)y->d << 16)));
                        my[4*iy] = -12*(int32_t)*(const int16_t *)&y->s;
                    }
                }
                for (int k = 0; k < nk; ++k) {
                    mxfp4_r8_q8_2_block_avx2<nrc_y>(iq4[ib + k].qs, iq4[ib + k].e, yc, off + 32*k, dy, my, k, m4, table, m1, acc_buf);
                }
            }
            for (int iy = 0; iy < nrc_y; ++iy) {
                info.store(ix, iy, _mm256_load_ps(acc_buf + 8*iy));
            }
        }
        return;
    }
#else
    Q8<nrc_y, block_q8_2_x4> q8(info);
    auto m4 = _mm256_set1_epi8(0xf);
    int nb = n / QK_MXFP4;
    auto table128 = _mm_loadu_si128((const __m128i *)kvalues_mxfp4);
    auto table = MM256_SET1_M128I(table128);
    table = _mm256_add_epi8(table, _mm256_set1_epi8(12));
    __m256i v[8];
    if constexpr (nrc_y == 1) {
        union { __m256 vec; float val[8]; } helper;
        for (int ix = 0; ix < nrc_x; ix += 8) {
            auto * iq4 = (const block_mxfp4_r8 *)((const char *)vx + ix*bx);
            auto acc1 = _mm256_setzero_ps();
            auto acc2 = _mm256_setzero_ps();
            for (int ib4 = 0; ib4 < nb/4; ++ib4) {
                helper.vec = convert_scales((const uint16_t *)q8.y[0][ib4].d);
                for (int k = 0; k < 4; ++k) {
                    auto scales = convert_mxfp4_scales(iq4[4*ib4+k].e);
                    prepare_mxfp4_quants_avx2(iq4[4*ib4+k].qs, v, m4, table);
                    auto sumi = accum_mxfp4_quants(v, q8.y[0][ib4].qs+32*k);
                    auto d4d8 = _mm256_mul_ps(scales, _mm256_set1_ps(helper.val[k]));
                    acc1 = _mm256_fmadd_ps(d4d8, _mm256_cvtepi32_ps(sumi), acc1);
                    acc2 = _mm256_fmadd_ps(scales, _mm256_set1_ps(helper.val[k+4]), acc2);
                }
            }
            for (int ib = 4*(nb/4); ib < nb; ++ib) {
                auto qy = (const block_q8_2 *)q8.y[0];
                auto scales = convert_mxfp4_scales(iq4[ib].e);
                prepare_mxfp4_quants_avx2(iq4[ib].qs, v, m4, table);
                auto sumi = accum_mxfp4_quants(v, qy[ib].qs);
                auto [d8, m8] = ScaleHelperQ8_2::prepare1(qy + ib);
                auto d4d8 = _mm256_mul_ps(scales, _mm256_set1_ps(d8));
                acc1 = _mm256_fmadd_ps(d4d8, _mm256_cvtepi32_ps(sumi), acc1);
                acc2 = _mm256_fmadd_ps(scales, _mm256_set1_ps(m8), acc2);
            }
            acc1 = _mm256_fmadd_ps(acc2, _mm256_set1_ps(-12.f), acc1);
            info.store(ix, 0, acc1);
        }
    }
    else {
        __m256 acc[nrc_y] = {};
        float d8[8*nrc_y];
        for (int ix = 0; ix < nrc_x; ix += 8) {
            auto * iq4 = (const block_mxfp4_r8 *)((const char *)vx + ix*bx);
            for (int ib4 = 0; ib4 < nb/4; ++ib4) {
                __m256 d4[4];
                {
                    for (int k = 0; k < 4; ++k) {
                        d4[k] = convert_mxfp4_scales(iq4[4*ib4+k].e);
                    }
                    _Pragma("GCC unroll 8")
                    for (int iy = 0; iy < nrc_y; ++iy) {
                        auto scales = convert_scales((const uint16_t *)q8.y[iy][ib4].d);
                        _mm256_storeu_ps(d8 + 8*iy, scales);
                        auto sumf1 = _mm256_mul_ps(d4[0], _mm256_broadcast_ss(d8 + 8*iy + 4));
                        auto sumf2 = _mm256_mul_ps(d4[1], _mm256_broadcast_ss(d8 + 8*iy + 5));
                        sumf1 = _mm256_fmadd_ps(d4[2], _mm256_broadcast_ss(d8 + 8*iy + 6), sumf1);
                        sumf2 = _mm256_fmadd_ps(d4[3], _mm256_broadcast_ss(d8 + 8*iy + 7), sumf2);
                        acc[iy] = _mm256_fmadd_ps(_mm256_add_ps(sumf1, sumf2), _mm256_set1_ps(-12.f), acc[iy]);
                    }
                }
                for (int k = 0; k < 4; ++k) {
                    prepare_mxfp4_quants_avx2(iq4[4*ib4+k].qs, v, m4, table);
                    _Pragma("GCC unroll 8")
                    for (int iy = 0; iy < nrc_y; ++iy) {
                        auto sumi = accum_mxfp4_quants(v, q8.y[iy][ib4].qs+32*k);
                        auto d4d8 = _mm256_mul_ps(d4[k], _mm256_set1_ps(d8[8*iy+k]));
                        acc[iy] = _mm256_fmadd_ps(d4d8, _mm256_cvtepi32_ps(sumi), acc[iy]);
                    }
                }
            }
            for (int ib = 4*(nb/4); ib < nb; ++ib) {
                auto scales = convert_mxfp4_scales(iq4[ib].e);
                auto scales_m = _mm256_mul_ps(scales, _mm256_set1_ps(-12.f));
                prepare_mxfp4_quants_avx2(iq4[ib].qs, v, m4, table);
                _Pragma("GCC unroll 8")
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto qy = (const block_q8_2 *)q8.y[iy];
                    auto sumi = accum_mxfp4_quants(v, qy[ib].qs);
                    auto [d8, m8] = ScaleHelperQ8_2::prepare1(qy + ib);
                    auto d4d8 = _mm256_mul_ps(scales, _mm256_set1_ps(d8));
                    acc[iy] = _mm256_fmadd_ps(d4d8, _mm256_cvtepi32_ps(sumi), acc[iy]);
                    acc[iy] = _mm256_fmadd_ps(scales_m, _mm256_set1_ps(m8), acc[iy]);
                }
            }
            for (int iy = 0; iy < nrc_y; ++iy) {
                info.store(ix, iy, acc[iy]);
                acc[iy] = _mm256_setzero_ps();
            }
        }
    }
#endif
}
#ifdef HAVE_FANCY_SIMD
#ifdef __GNUC__
typedef int dpbusd_acc_t __attribute__((vector_size(64)));
#else
typedef __m512i dpbusd_acc_t;
#endif
inline __m512 convert_mxfp4_scales(const uint8_t * el, const uint8_t * eh) {
    auto aux  = _mm512_cvtepu8_epi32(_mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)el), _mm_loadl_epi64((const __m128i *)eh)));
    auto mask = _mm512_cmpgt_epi32_mask(aux, _mm512_set1_epi32(1));
    auto d1   = _mm512_slli_epi32(_mm512_sub_epi32(aux, _mm512_set1_epi32(1)), 23);
    auto d2   = _mm512_slli_epi32(_mm512_add_epi32(aux, _mm512_set1_epi32(1)), 21);
    return _mm512_castsi512_ps(_mm512_mask_blend_epi32(mask, d2, d1));
}
template <int nr, int nrc_y>
static IQK_NOINLINE void mxfp4_r8_main(int nb, int nb4, const void * vx, size_t bx, const DataInfo& info, int first_x, int last_x) {
    const auto m4    = _mm512_set1_epi8(0xf);
    const auto table = _mm512_add_epi8(_mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)kvalues_mxfp4)), _mm512_set1_epi8(12));
    const auto voff  = _mm_set1_epi32(-12 & 0xffff);
    const char * yc[nrc_y];
    for (int iy = 0; iy < nrc_y; ++iy) yc[iy] = info.src1_row(iy);
    float   dy[4*nrc_y];
    int32_t my[4*nrc_y];
    const block_mxfp4_r8 * xl[nr];
    const block_mxfp4_r8 * xh[nr];
    __m512       acc[nr*nrc_y];
    dpbusd_acc_t sumi[nr*nrc_y];
    __m512i      lo[nr], hi[nr];
    __m512       dx[nr];
    for (int ix = first_x; ix < last_x; ix += 16*nr) {
        for (int r = 0; r < nr; ++r) {
            xl[r] = (const block_mxfp4_r8 *)((const char *)vx + (ix + 16*r + 0)*bx);
            xh[r] = (const block_mxfp4_r8 *)((const char *)vx + (ix + 16*r + 8)*bx);
        }
        for (int iy = 0; iy < nr*nrc_y; ++iy) acc[iy] = _mm512_setzero_ps();
        for (int ib = 0, nk; ib < nb; ib += nk) {
            int off;
            if (ib < nb4) {
                nk  = 4;
                off = 36*ib + 16;
                _Pragma("GCC unroll 8")
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto v = _mm_loadu_si128((const __m128i *)(yc[iy] + 36*ib));
                    _mm_storeu_ps(dy + 4*iy, _mm_castsi128_ps(_mm_unpacklo_epi16(_mm_setzero_si128(), v)));
                    _mm_storeu_si128((__m128i *)(my + 4*iy), _mm_madd_epi16(_mm_unpackhi_epi16(v, _mm_setzero_si128()), voff));
                }
            } else {
                nk  = 1;
                off = 36*ib + 4;
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto y = (const block_q8_2 *)yc[iy] + ib;
                    _mm_store_ss(dy + 4*iy, _mm_castsi128_ps(_mm_cvtsi32_si128((int32_t)y->d << 16)));
                    my[4*iy] = -12*(int32_t)*(const int16_t *)&y->s;
                }
            }
            for (int k = 0; k < nk; ++k) {
                _Pragma("GCC unroll 8")
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto m = _mm512_set1_epi32(my[4*iy+k]);
                    _Pragma("GCC unroll 2")
                    for (int r = 0; r < nr; ++r) sumi[nr*iy+r] = (dpbusd_acc_t)m;
                }
                _Pragma("GCC unroll 4")
                for (int j = 0; j < 4; ++j) {
                    _Pragma("GCC unroll 2")
                    for (int r = 0; r < nr; ++r) {
                        auto bits = _mm512_inserti32x8(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)xl[r][ib+k].qs+j)),
                                _mm256_loadu_si256((const __m256i *)xh[r][ib+k].qs+j), 1);
                        lo[r] = _mm512_shuffle_epi8(table, _mm512_and_si512(bits, m4));
                        hi[r] = _mm512_shuffle_epi8(table, _mm512_and_si512(_mm512_srli_epi16(bits, 4), m4));
                    }
                    _Pragma("GCC unroll 8")
                    for (int iy = 0; iy < nrc_y; ++iy) {
                        auto y0 = _mm512_set1_epi32(*(const int32_t *)(yc[iy] + off + 32*k + 4*j));
                        _Pragma("GCC unroll 2")
                        for (int r = 0; r < nr; ++r) sumi[nr*iy+r] = (dpbusd_acc_t)_mm512_dpbusd_epi32((__m512i)sumi[nr*iy+r], lo[r], y0);
                        auto y1 = _mm512_set1_epi32(*(const int32_t *)(yc[iy] + off + 32*k + 4*j + 16));
                        _Pragma("GCC unroll 2")
                        for (int r = 0; r < nr; ++r) sumi[nr*iy+r] = (dpbusd_acc_t)_mm512_dpbusd_epi32((__m512i)sumi[nr*iy+r], hi[r], y1);
                    }
                }
                _Pragma("GCC unroll 2")
                for (int r = 0; r < nr; ++r) dx[r] = convert_mxfp4_scales(xl[r][ib+k].e, xh[r][ib+k].e);
                _Pragma("GCC unroll 8")
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto d = _mm512_set1_ps(dy[4*iy+k]);
                    _Pragma("GCC unroll 2")
                    for (int r = 0; r < nr; ++r) {
                        acc[nr*iy+r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps((__m512i)sumi[nr*iy+r]), _mm512_mul_ps(dx[r], d), acc[nr*iy+r]);
                    }
                }
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            for (int r = 0; r < nr; ++r) info.store(ix + 16*r, iy, acc[nr*iy+r]);
        }
    }
}
template <int nrc_y>
static void mul_mat_mxfp4_r8_q8_2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    if constexpr (nrc_y == 1) {
        mul_mat_mxfp4_r8_q8_2_avx2<1>(n, vx, bx, info, nrc_x);
    } else {
        GGML_ASSERT(nrc_x%16 == 0);
        const int nb  = n / QK_MXFP4;
        const int nb4 = 4*(nb/4);
        int first_x = 0;
#ifndef GGML_CPU_INTEL_CLIENT
        first_x = 32*(nrc_x/32);
        if (first_x > 0) mxfp4_r8_main<2, nrc_y>(nb, nb4, vx, bx, info, 0, first_x);
#endif
        if (first_x < nrc_x) mxfp4_r8_main<1, nrc_y>(nb, nb4, vx, bx, info, first_x, nrc_x);
    }
}
#else
template <int nrc_y>
static void mul_mat_mxfp4_r8_q8_2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    mul_mat_mxfp4_r8_q8_2_avx2<nrc_y>(n, vx, bx, info, nrc_x);
}
#endif

template <int nrc_y>
static void mul_mat_q5_0_r4_q8_2_avx2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%4 == 0);
    Q8<nrc_y, block_q8_2_x4> q8(info);
    auto m4 = _mm256_set1_epi8(0xf);
    auto m5 = _mm256_set1_epi8(0x10);
#ifndef HAVE_VNNI256
    auto m1 = _mm256_set1_epi16(1);
#endif
    auto mscale = _mm256_set_m128(_mm_set1_ps(-8.f), _mm_set1_ps(1.f));
    int nb = n / QK5_0;
    __m256 acc[nrc_y] = {};
    __m256i qx[4];
    float d8[8*nrc_y];
    auto prepare = [&qx, &m4, &m5] (const block_q5_0_r4& iq5) {
        auto scales128 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)iq5.d));
        auto scales = _mm256_set_m128(scales128, scales128);
        auto bits1 = _mm256_loadu_si256((const __m256i *)iq5.qs+0);
        auto bits2 = _mm256_loadu_si256((const __m256i *)iq5.qs+1);
        auto hbits = _mm_loadu_si128((const __m128i *)iq5.qh);
        auto hb = MM256_SET_M128I(_mm_srli_epi16(hbits, 1), hbits);
        qx[0] = _mm256_or_si256(_mm256_and_si256(bits1, m4), _mm256_and_si256(_mm256_slli_epi16(hb, 4), m5));
        qx[1] = _mm256_or_si256(_mm256_and_si256(bits2, m4), _mm256_and_si256(_mm256_slli_epi16(hb, 2), m5));
        qx[2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(bits1, 4), m4), _mm256_and_si256(hb, m5));
        qx[3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(bits2, 4), m4), _mm256_and_si256(_mm256_srli_epi16(hb, 2), m5));;
        return scales;
    };
#ifdef HAVE_VNNI256
    auto dot = [&qx] (__m256i y) {
        auto sumi = _mm256_setzero_si256();
        sumi = ggml_mm256_dpbusd_epi32(sumi, qx[0], _mm256_shuffle_epi32(y, 0x00));
        sumi = ggml_mm256_dpbusd_epi32(sumi, qx[1], _mm256_shuffle_epi32(y, 0x55));
        sumi = ggml_mm256_dpbusd_epi32(sumi, qx[2], _mm256_shuffle_epi32(y, 0xaa));
        sumi = ggml_mm256_dpbusd_epi32(sumi, qx[3], _mm256_shuffle_epi32(y, 0xff));
        return sumi;
    };
#else
    auto dot = [&qx, &m1] (__m256i y) {
        auto sumi1 = _mm256_add_epi16(_mm256_maddubs_epi16(qx[0], _mm256_shuffle_epi32(y, 0x00)),
                                      _mm256_maddubs_epi16(qx[1], _mm256_shuffle_epi32(y, 0x55)));
        auto sumi2 = _mm256_add_epi16(_mm256_maddubs_epi16(qx[2], _mm256_shuffle_epi32(y, 0xaa)),
                                      _mm256_maddubs_epi16(qx[3], _mm256_shuffle_epi32(y, 0xff)));
        auto sumi = _mm256_madd_epi16(m1, _mm256_add_epi16(sumi1, sumi2));
        return sumi;
    };
#endif
    for (int ix = 0; ix < nrc_x; ix += 4) {
        const block_q5_0_r4 * iq5 = (const block_q5_0_r4 *)((const char *)vx + ix*bx);
        for (int ib4 = 0; ib4 < nb/4; ++ib4) {
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto scales = convert_scales((const uint16_t *)q8.y[iy][ib4].d);
                _mm256_storeu_ps(d8 + 8*iy, _mm256_mul_ps(mscale, scales));
            }
            for (int k = 0; k < 4; ++k) {
                auto scales = prepare(iq5[4*ib4+k]);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto sumi = dot(_mm256_loadu_si256((const __m256i*)q8.y[iy][ib4].qs+k));
                    auto d4d8 = _mm256_mul_ps(scales, _mm256_set1_ps(d8[8*iy+k]));
                    acc[iy] = _mm256_fmadd_ps(d4d8, _mm256_cvtepi32_ps(sumi), acc[iy]);
                    acc[iy] = _mm256_fmadd_ps(scales, _mm256_set1_ps(d8[8*iy+k+4]), acc[iy]);
                }
            }
        }
        for (int ib = 4*(nb/4); ib < nb; ++ib) {
            auto scales = prepare(iq5[ib]);
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto qy = (const block_q8_2 *)q8.y[iy];
                auto sumi = dot(_mm256_loadu_si256((const __m256i*)qy[ib].qs));
                auto [d8, m8] = ScaleHelperQ8_2::prepare1(qy + ib);
                auto d4d8 = _mm256_mul_ps(scales, _mm256_set1_ps(d8));
                acc[iy] = _mm256_fmadd_ps(d4d8, _mm256_cvtepi32_ps(sumi), acc[iy]);
                acc[iy] = _mm256_fmadd_ps(scales, _mm256_set1_ps(-8.f*m8), acc[iy]);
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            auto sum = _mm_add_ps(_mm256_castps256_ps128(acc[iy]), _mm256_extractf128_ps(acc[iy], 1));
            info.store(ix, iy, sum);
            acc[iy] = _mm256_setzero_ps();
        }
    }
}

#ifdef HAVE_FANCY_SIMD
template <int nrc_y>
static void mul_mat_q5_0_r4_q8_2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    if constexpr (nrc_y == 1) {
        mul_mat_q5_0_r4_q8_2_avx2<1>(n, vx, bx, info, nrc_x);
    } else {
    GGML_ASSERT(nrc_x%8 == 0);
    Q8<nrc_y, block_q8_2_x4> q8(info);
    auto m4 = _mm512_set1_epi8(0xf);
    auto m5 = _mm512_set1_epi8(0x10);
    int nb = n / QK5_0;
    __m512  acc[2*nrc_y] = {};
    __m512i qx[4];
    float d8[8*nrc_y];
    auto prepare = [&qx, &m4, &m5] (const block_q5_0_r4& iq5l, const block_q5_0_r4& iq5h) {
        auto scales128 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)iq5l.d));
        auto scales1 = _mm256_set_m128(scales128, scales128);
        scales128 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)iq5h.d));
        auto scales2 = _mm256_set_m128(scales128, scales128);
        auto scales = _mm512_insertf32x8(_mm512_castps256_ps512(scales1), scales2, 1);
        auto bits1 = _mm512_inserti32x8(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)iq5l.qs+0)),
                _mm256_loadu_si256((const __m256i *)iq5h.qs+0), 1);
        auto bits2 = _mm512_inserti32x8(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)iq5l.qs+1)),
                _mm256_loadu_si256((const __m256i *)iq5h.qs+1), 1);
        auto hbits1 = _mm_loadu_si128((const __m128i *)iq5l.qh);
        auto hbits2 = _mm_loadu_si128((const __m128i *)iq5h.qh);
        auto hb1 = MM256_SET_M128I(_mm_srli_epi16(hbits1, 1), hbits1);
        auto hb2 = MM256_SET_M128I(_mm_srli_epi16(hbits2, 1), hbits2);
        auto hb = _mm512_inserti32x8(_mm512_castsi256_si512(hb1), hb2, 1);
        qx[0] = _mm512_or_si512(_mm512_and_si512(bits1, m4), _mm512_and_si512(_mm512_slli_epi16(hb, 4), m5));
        qx[1] = _mm512_or_si512(_mm512_and_si512(bits2, m4), _mm512_and_si512(_mm512_slli_epi16(hb, 2), m5));
        qx[2] = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(bits1, 4), m4), _mm512_and_si512(hb, m5));
        qx[3] = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(bits2, 4), m4), _mm512_and_si512(_mm512_srli_epi16(hb, 2), m5));
        return scales;
    };
    auto dot = [&qx] (__m256i y8) {
        auto y = _mm512_inserti32x8(_mm512_castsi256_si512(y8), y8, 1);
        auto sumi = _mm512_setzero_si512();
        sumi = _mm512_dpbusd_epi32(sumi, qx[0], _mm512_shuffle_epi32(y, _MM_PERM_ENUM(0x00)));
        sumi = _mm512_dpbusd_epi32(sumi, qx[1], _mm512_shuffle_epi32(y, _MM_PERM_ENUM(0x55)));
        sumi = _mm512_dpbusd_epi32(sumi, qx[2], _mm512_shuffle_epi32(y, _MM_PERM_ENUM(0xaa)));
        sumi = _mm512_dpbusd_epi32(sumi, qx[3], _mm512_shuffle_epi32(y, _MM_PERM_ENUM(0xff)));
        return sumi;
    };
    for (int ix = 0; ix < nrc_x; ix += 8) {
        const block_q5_0_r4 * iq5l = (const block_q5_0_r4 *)((const char *)vx + (ix+0)*bx);
        const block_q5_0_r4 * iq5h = (const block_q5_0_r4 *)((const char *)vx + (ix+4)*bx);
        for (int ib4 = 0; ib4 < nb/4; ++ib4) {
            for (int iy = 0; iy < nrc_y; ++iy) {
                _mm256_storeu_ps(d8+8*iy, convert_scales((const uint16_t *)q8.y[iy][ib4].d));
            }
            for (int k = 0; k < 4; ++k) {
                auto scales = prepare(iq5l[4*ib4+k], iq5h[4*ib4+k]);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto sumi = dot(_mm256_loadu_si256((const __m256i*)q8.y[iy][ib4].qs+k));
                    auto dy = _mm512_set1_ps(d8[8*iy+k]);
                    acc[2*iy+0] = _mm512_fmadd_ps(_mm512_mul_ps(scales, dy), _mm512_cvtepi32_ps(sumi), acc[2*iy+0]);
                    acc[2*iy+1] = _mm512_fmadd_ps(scales, _mm512_set1_ps(d8[8*iy+k+4]), acc[2*iy+1]);
                }
            }
        }
        for (int ib = 4*(nb/4); ib < nb; ++ib) {
            auto scales = prepare(iq5l[ib], iq5h[ib]);
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto qy = (const block_q8_2 *)q8.y[iy];
                auto sumi = dot(_mm256_loadu_si256((const __m256i*)qy[ib].qs));
                auto [d8, m8] = ScaleHelperQ8_2::prepare1(qy + ib);
                auto dy = _mm512_set1_ps(d8);
                acc[2*iy+0] = _mm512_fmadd_ps(_mm512_mul_ps(scales, dy), _mm512_cvtepi32_ps(sumi), acc[2*iy+0]);
                acc[2*iy+1] = _mm512_fmadd_ps(scales, _mm512_set1_ps(m8), acc[2*iy+1]);
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            auto sum512 = _mm512_fmadd_ps(_mm512_set1_ps(-8.f), acc[2*iy+1], acc[2*iy+0]);
            acc[2*iy+0] = acc[2*iy+1] = _mm512_setzero_ps();
            auto sum1 = _mm_add_ps(_mm512_extractf32x4_ps(sum512, 0), _mm512_extractf32x4_ps(sum512, 1));
            auto sum2 = _mm_add_ps(_mm512_extractf32x4_ps(sum512, 2), _mm512_extractf32x4_ps(sum512, 3));
            info.store(ix+0, iy, sum1);
            info.store(ix+4, iy, sum2);
        }
    }
    }
}
#else
template <int nrc_y>
static void mul_mat_q5_0_r4_q8_2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    mul_mat_q5_0_r4_q8_2_avx2<nrc_y>(n, vx, bx, info, nrc_x);
}
#endif

template <int nrc_y>
static void mul_mat_q6_0_r4_q8_2_avx2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%4 == 0);
    Q8<nrc_y, block_q8_2_x4> q8(info);
    auto m4 = _mm256_set1_epi8(0xf);
    auto m6 = _mm256_set1_epi8(0x30);
    auto mscale = _mm256_set_m128(_mm_set1_ps(-16.f), _mm_set1_ps(1.f));
#ifndef HAVE_VNNI256
    auto m1 = _mm256_set1_epi16(1);
#endif
    int nb = n / QK6_0;
    __m256 acc[nrc_y] = {};
    float d8[8*nrc_y];
    __m256i qx[4];
    auto prepare = [&qx, &m4, &m6] (const block_q6_0_r4& iq6) {
        auto scales128 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)iq6.d));
        auto scales = _mm256_set_m128(scales128, scales128);
        auto bits1 = _mm256_loadu_si256((const __m256i *)iq6.qs+0);
        auto bits2 = _mm256_loadu_si256((const __m256i *)iq6.qs+1);
        auto hbits = _mm256_loadu_si256((const __m256i *)iq6.qh);
        qx[0] = _mm256_or_si256(_mm256_and_si256(bits1, m4), _mm256_and_si256(_mm256_slli_epi16(hbits, 4), m6));
        qx[1] = _mm256_or_si256(_mm256_and_si256(bits2, m4), _mm256_and_si256(_mm256_slli_epi16(hbits, 2), m6));
        qx[2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(bits1, 4), m4), _mm256_and_si256(hbits, m6));
        qx[3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(bits2, 4), m4), _mm256_and_si256(_mm256_srli_epi16(hbits, 2), m6));
        return scales;
    };
#ifdef HAVE_VNNI256
    auto dot = [&qx] (__m256i y) {
        auto sumi = ggml_mm256_dpbusd_epi32(_mm256_setzero_si256(), qx[0], _mm256_shuffle_epi32(y, 0x00));
        sumi = ggml_mm256_dpbusd_epi32(sumi, qx[1], _mm256_shuffle_epi32(y, 0x55));
        sumi = ggml_mm256_dpbusd_epi32(sumi, qx[2], _mm256_shuffle_epi32(y, 0xaa));
        sumi = ggml_mm256_dpbusd_epi32(sumi, qx[3], _mm256_shuffle_epi32(y, 0xff));
        return sumi;
    };
#else
    auto dot = [&qx, &m1] (__m256i y) {
        auto sumi1 = _mm256_add_epi16(_mm256_maddubs_epi16(qx[0], _mm256_shuffle_epi32(y, 0x00)),
                                      _mm256_maddubs_epi16(qx[1], _mm256_shuffle_epi32(y, 0x55)));
        auto sumi2 = _mm256_add_epi16(_mm256_maddubs_epi16(qx[2], _mm256_shuffle_epi32(y, 0xaa)),
                                      _mm256_maddubs_epi16(qx[3], _mm256_shuffle_epi32(y, 0xff)));
        auto sumi = _mm256_add_epi32(_mm256_madd_epi16(m1, sumi1), _mm256_madd_epi16(m1, sumi2));
        return sumi;
    };
#endif
    for (int ix = 0; ix < nrc_x; ix += 4) {
        const block_q6_0_r4 * iq6 = (const block_q6_0_r4 *)((const char *)vx + ix*bx);
        for (int ib4 = 0; ib4 < nb/4; ++ib4) {
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto scales = convert_scales((const uint16_t *)q8.y[iy][ib4].d);
                _mm256_storeu_ps(d8 + 8*iy,  _mm256_mul_ps(scales, mscale));
            }
            for (int k = 0; k < 4; ++k) {
                auto scales = prepare(iq6[4*ib4+k]);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto sumi = dot(_mm256_loadu_si256((const __m256i*)q8.y[iy][ib4].qs+k));
                    auto d4d8 = _mm256_mul_ps(scales, _mm256_set1_ps(d8[8*iy+k]));
                    acc[iy] = _mm256_fmadd_ps(d4d8, _mm256_cvtepi32_ps(sumi), acc[iy]);
                    acc[iy] = _mm256_fmadd_ps(scales, _mm256_set1_ps(d8[8*iy+k+4]), acc[iy]);
                }
            }
        }
        for (int ib = 4*(nb/4); ib < nb; ++ib) {
            auto scales = prepare(iq6[ib]);
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto qy = (const block_q8_2 *)q8.y[iy];
                auto sumi = dot(_mm256_loadu_si256((const __m256i*)qy[ib].qs));
                auto [d8, m8] = ScaleHelperQ8_2::prepare1(qy + ib);
                auto d4d8 = _mm256_mul_ps(scales, _mm256_set1_ps(d8));
                acc[iy] = _mm256_fmadd_ps(d4d8, _mm256_cvtepi32_ps(sumi), acc[iy]);
                acc[iy] = _mm256_fmadd_ps(scales, _mm256_set1_ps(-16.f*m8), acc[iy]);
            }
        }

        for (int iy = 0; iy < nrc_y; ++iy) {
            auto sum = _mm_add_ps(_mm256_castps256_ps128(acc[iy]), _mm256_extractf128_ps(acc[iy], 1));
            info.store(ix, iy, sum);
            acc[iy] = _mm256_setzero_ps();
        }
    }
}

#ifdef HAVE_FANCY_SIMD
template <int nrc_y>
static void mul_mat_q6_0_r4_q8_2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    if constexpr (nrc_y == 1) {
        mul_mat_q6_0_r4_q8_2_avx2<1>(n, vx, bx, info, nrc_x);
    } else {
    GGML_ASSERT(nrc_x%8 == 0);
    Q8<nrc_y, block_q8_2_x4> q8(info);
    auto m4 = _mm512_set1_epi8(0xf);
    auto m6 = _mm512_set1_epi8(0x30);
    int nb = n / QK6_0;
    __m512  acc[2*nrc_y] = {};
    __m512i qx[4];
    float d8[8*nrc_y];
    auto prepare = [&qx, &m4, &m6] (const block_q6_0_r4& iq6l, const block_q6_0_r4& iq6h) {
        auto scales128 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)iq6l.d));
        auto scales1 = _mm256_set_m128(scales128, scales128);
        scales128 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)iq6h.d));
        auto scales2 = _mm256_set_m128(scales128, scales128);
        auto scales = _mm512_insertf32x8(_mm512_castps256_ps512(scales1), scales2, 1);
        auto bits1 = _mm512_inserti32x8(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)iq6l.qs+0)),
                                                               _mm256_loadu_si256((const __m256i *)iq6h.qs+0), 1);
        auto bits2 = _mm512_inserti32x8(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)iq6l.qs+1)),
                                                               _mm256_loadu_si256((const __m256i *)iq6h.qs+1), 1);
        auto hbits1 = _mm256_loadu_si256((const __m256i *)iq6l.qh);
        auto hbits2 = _mm256_loadu_si256((const __m256i *)iq6h.qh);
        auto hb = _mm512_inserti32x8(_mm512_castsi256_si512(hbits1), hbits2, 1);
        qx[0] = _mm512_and_si512(bits1, m4) | _mm512_and_si512(_mm512_slli_epi16(hb, 4), m6);
        qx[1] = _mm512_and_si512(bits2, m4) | _mm512_and_si512(_mm512_slli_epi16(hb, 2), m6);;
        qx[2] = _mm512_and_si512(_mm512_srli_epi16(bits1, 4), m4) | _mm512_and_si512(hb, m6);
        qx[3] = _mm512_and_si512(_mm512_srli_epi16(bits2, 4), m4) | _mm512_and_si512(_mm512_srli_epi16(hb, 2), m6);
        return scales;
    };
    auto dot = [&qx] (__m256i y8) {
        auto y = _mm512_inserti32x8(_mm512_castsi256_si512(y8), y8, 1);
        auto sumi = _mm512_setzero_si512();
        sumi = _mm512_dpbusd_epi32(sumi, qx[0], _mm512_shuffle_epi32(y, _MM_PERM_ENUM(0x00)));
        sumi = _mm512_dpbusd_epi32(sumi, qx[1], _mm512_shuffle_epi32(y, _MM_PERM_ENUM(0x55)));
        sumi = _mm512_dpbusd_epi32(sumi, qx[2], _mm512_shuffle_epi32(y, _MM_PERM_ENUM(0xaa)));
        sumi = _mm512_dpbusd_epi32(sumi, qx[3], _mm512_shuffle_epi32(y, _MM_PERM_ENUM(0xff)));
        return sumi;
    };
    for (int ix = 0; ix < nrc_x; ix += 8) {
        const block_q6_0_r4 * iq6l = (const block_q6_0_r4 *)((const char *)vx + (ix+0)*bx);
        const block_q6_0_r4 * iq6h = (const block_q6_0_r4 *)((const char *)vx + (ix+4)*bx);
        for (int ib4 = 0; ib4 < nb/4; ++ib4) {
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto scales = convert_scales((const uint16_t *)q8.y[iy][ib4].d);
                _mm256_storeu_ps(d8 + 8*iy, scales);
            }
            for (int k = 0; k < 4; ++k) {
                auto scales = prepare(iq6l[4*ib4+k], iq6h[4*ib4+k]);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto sumi = dot(_mm256_loadu_si256((const __m256i*)q8.y[iy][ib4].qs+k));
                    auto dy = _mm512_set1_ps(d8[8*iy+k]);
                    acc[2*iy+0] = _mm512_fmadd_ps(_mm512_mul_ps(scales, dy), _mm512_cvtepi32_ps(sumi), acc[2*iy+0]);
                    acc[2*iy+1] = _mm512_fmadd_ps(scales, _mm512_set1_ps(d8[8*iy+k+4]), acc[2*iy+1]);
                }
            }
        }
        for (int ib = 4*(nb/4); ib < nb; ++ib) {
            auto scales = prepare(iq6l[ib], iq6h[ib]);
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto qy = (const block_q8_2 *)q8.y[iy];
                auto sumi = dot(_mm256_loadu_si256((const __m256i*)qy[ib].qs));
                auto [d8, m8] = ScaleHelperQ8_2::prepare1(qy + ib);
                auto dy = _mm512_set1_ps(d8);
                acc[2*iy+0] = _mm512_fmadd_ps(_mm512_mul_ps(scales, dy), _mm512_cvtepi32_ps(sumi), acc[2*iy+0]);
                acc[2*iy+1] = _mm512_fmadd_ps(scales, _mm512_set1_ps(m8), acc[2*iy+1]);
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            auto sum512 = _mm512_fmadd_ps(_mm512_set1_ps(-16.f), acc[2*iy+1], acc[2*iy+0]);
            acc[2*iy+0] = acc[2*iy+1] = _mm512_setzero_ps();
            auto sum1 = _mm_add_ps(_mm512_extractf32x4_ps(sum512, 0), _mm512_extractf32x4_ps(sum512, 1));
            auto sum2 = _mm_add_ps(_mm512_extractf32x4_ps(sum512, 2), _mm512_extractf32x4_ps(sum512, 3));
            info.store(ix+0, iy, sum1);
            info.store(ix+4, iy, sum2);
        }
    }
    }
}
#else
template <int nrc_y>
static void mul_mat_q6_0_r4_q8_2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    mul_mat_q6_0_r4_q8_2_avx2<nrc_y>(n, vx, bx, info, nrc_x);
}
#endif

template <int nrc_y>
static inline void mul_mat_q8_0_r8_q8_2_avx2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%8 == 0);
    Q8<nrc_y, block_q8_2_x4> q8(info);
    int nb = n / QK8_0;
    __m256 acc[nrc_y] = {};
    float d8[4*nrc_y];
    __m256i qx[4], sx[4];
#ifdef HAVE_VNNI256
    auto dot = [&qx, &sx] (const int8_t * qy) {
        auto y128 = _mm_loadu_si128((const __m128i*)qy);
        auto y = MM256_SET1_M128I(y128);
        auto sumi = _mm256_setzero_si256();
        sumi = ggml_mm256_dpbusd_epi32(sumi, sx[0], _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0x00), qx[0]));
        sumi = ggml_mm256_dpbusd_epi32(sumi, sx[1], _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0x55), qx[1]));
        sumi = ggml_mm256_dpbusd_epi32(sumi, sx[2], _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0xaa), qx[2]));
        sumi = ggml_mm256_dpbusd_epi32(sumi, sx[3], _mm256_sign_epi8(_mm256_shuffle_epi32(y, 0xff), qx[3]));
        return sumi;
     };
#else
    auto m1 = _mm256_set1_epi16(1);
    auto load_y = [] (const int8_t * qy) { return _mm256_castps_si256(_mm256_broadcast_ss((const float *)qy)); };
    auto dot = [&qx, &sx, &m1, &load_y] (const int8_t * qy) {
        auto sumi1 = _mm256_add_epi32(
                _mm256_madd_epi16(m1, _mm256_maddubs_epi16(sx[0], _mm256_sign_epi8(load_y(qy +  0), qx[0]))),
                _mm256_madd_epi16(m1, _mm256_maddubs_epi16(sx[1], _mm256_sign_epi8(load_y(qy +  4), qx[1])))
        );
        auto sumi2 = _mm256_add_epi32(
                _mm256_madd_epi16(m1, _mm256_maddubs_epi16(sx[2], _mm256_sign_epi8(load_y(qy +  8), qx[2]))),
                _mm256_madd_epi16(m1, _mm256_maddubs_epi16(sx[3], _mm256_sign_epi8(load_y(qy + 12), qx[3])))
        );
        return _mm256_add_epi32(sumi1, sumi2);
    };
#endif
    for (int ix = 0; ix < nrc_x; ix += 8) {
        const block_q8_0_r8 * iq8 = (const block_q8_0_r8 *)((const char *)vx + ix*bx);
        for (int ib4 = 0; ib4 < nb/4; ++ib4) {
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto scales = _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)q8.y[iy][ib4].d)), 16));
                _mm_storeu_ps(d8 + 4*iy, scales);
            }
            for (int k = 0; k < 4; ++k) {
                auto scales = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)iq8[4*ib4+k].d));
                __m256i sumi_first[nrc_y];
                for (int j = 0; j < 4; ++j) {
                    qx[j] = _mm256_loadu_si256((const __m256i *)iq8[4*ib4+k].qs+j);
                    sx[j] = _mm256_sign_epi8(qx[j], qx[j]);
                }
                _Pragma("GCC unroll 8")
                for (int iy = 0; iy < nrc_y; ++iy) {
                    sumi_first[iy] = dot(q8.y[iy][ib4].qs+32*k);
                }
                for (int j = 0; j < 4; ++j) {
                    qx[j] = _mm256_loadu_si256((const __m256i *)iq8[4*ib4+k].qs+4+j);
                    sx[j] = _mm256_sign_epi8(qx[j], qx[j]);
                }
                _Pragma("GCC unroll 8")
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto sumi = _mm256_add_epi32(sumi_first[iy], dot(q8.y[iy][ib4].qs+32*k+16));
                    auto d4d8 = _mm256_mul_ps(scales, _mm256_set1_ps(d8[4*iy+k]));
                    acc[iy] = _mm256_fmadd_ps(d4d8, _mm256_cvtepi32_ps(sumi), acc[iy]);
                }
            }
        }
        for (int ib = 4*(nb/4); ib < nb; ++ib) {
            auto scales = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)iq8[ib].d));
            __m256i sumi_first[nrc_y];
            for (int j = 0; j < 4; ++j) {
                qx[j] = _mm256_loadu_si256((const __m256i *)iq8[ib].qs+j);
                sx[j] = _mm256_sign_epi8(qx[j], qx[j]);
            }
            _Pragma("GCC unroll 8")
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto qy = (const block_q8_2 *)q8.y[iy];
                sumi_first[iy] = dot(qy[ib].qs);
            }
            for (int j = 0; j < 4; ++j) {
                qx[j] = _mm256_loadu_si256((const __m256i *)iq8[ib].qs+4+j);
                sx[j] = _mm256_sign_epi8(qx[j], qx[j]);
            }
            _Pragma("GCC unroll 8")
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto qy = (const block_q8_2 *)q8.y[iy];
                auto sumi = _mm256_add_epi32(sumi_first[iy], dot(qy[ib].qs+16));
                auto d4d8 = _mm256_mul_ps(scales, _mm256_set1_ps(GGML_BF16_TO_FP32(ggml_bf16_t{qy[ib].d})));
                acc[iy] = _mm256_fmadd_ps(d4d8, _mm256_cvtepi32_ps(sumi), acc[iy]);
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix, iy, acc[iy]);
            acc[iy] = _mm256_setzero_ps();
        }
    }
}

#ifdef HAVE_FANCY_SIMD
inline __m512i qx_r8_q8_dot_product(const __m512i * qx, const int8_t * y) {
    auto s0 = _mm512_setzero_si512();
    auto s1 = _mm512_setzero_si512();
    s0 = _mm512_dpbusd_epi32(s0, qx[0], _mm512_set1_epi32(*(const int32_t *)(y +  0)));
    s1 = _mm512_dpbusd_epi32(s1, qx[1], _mm512_set1_epi32(*(const int32_t *)(y +  4)));
    s0 = _mm512_dpbusd_epi32(s0, qx[2], _mm512_set1_epi32(*(const int32_t *)(y +  8)));
    s1 = _mm512_dpbusd_epi32(s1, qx[3], _mm512_set1_epi32(*(const int32_t *)(y + 12)));
    s0 = _mm512_dpbusd_epi32(s0, qx[4], _mm512_set1_epi32(*(const int32_t *)(y + 16)));
    s1 = _mm512_dpbusd_epi32(s1, qx[5], _mm512_set1_epi32(*(const int32_t *)(y + 20)));
    s0 = _mm512_dpbusd_epi32(s0, qx[6], _mm512_set1_epi32(*(const int32_t *)(y + 24)));
    s1 = _mm512_dpbusd_epi32(s1, qx[7], _mm512_set1_epi32(*(const int32_t *)(y + 28)));
    return _mm512_add_epi32(s0, s1);
}
inline __m256i qx_r8_q8_dot_product(const __m256i * qx, const int8_t * y) {
    auto y4l = _mm_loadu_si128((const __m128i*)y+0);
    auto y4h = _mm_loadu_si128((const __m128i*)y+1);
    auto yl  = MM256_SET1_M128I(y4l);
    auto yh  = MM256_SET1_M128I(y4h);
    auto sumi = _mm256_setzero_si256();
    sumi = _mm256_dpbusd_epi32(sumi, qx[0], _mm256_shuffle_epi32(yl, 0x00));
    sumi = _mm256_dpbusd_epi32(sumi, qx[1], _mm256_shuffle_epi32(yl, 0x55));
    sumi = _mm256_dpbusd_epi32(sumi, qx[2], _mm256_shuffle_epi32(yl, 0xaa));
    sumi = _mm256_dpbusd_epi32(sumi, qx[3], _mm256_shuffle_epi32(yl, 0xff));
    sumi = _mm256_dpbusd_epi32(sumi, qx[4], _mm256_shuffle_epi32(yh, 0x00));
    sumi = _mm256_dpbusd_epi32(sumi, qx[5], _mm256_shuffle_epi32(yh, 0x55));
    sumi = _mm256_dpbusd_epi32(sumi, qx[6], _mm256_shuffle_epi32(yh, 0xaa));
    sumi = _mm256_dpbusd_epi32(sumi, qx[7], _mm256_shuffle_epi32(yh, 0xff));
    return sumi;
}
inline __m256i q8_0_r8_dot_product(const uint8_t * x, const int8_t * y, __m256i * qx) {
    for (int i = 0; i < 8; ++i) {
        qx[i] = _mm256_add_epi8(_mm256_loadu_si256((const __m256i *)x+i), _mm256_set1_epi8(127));
    }
    return qx_r8_q8_dot_product(qx, y);
}
template <int nrc_y>
static void mul_mat_q8_0_r8_q8_2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    if (nrc_x%16 != 0) {
        mul_mat_q8_0_r8_q8_2_avx2<nrc_y>(n, vx, bx, info, nrc_x);
        return;
    }
    Q8<nrc_y, block_q8_2_x4> q8(info);
    int nb = n / QK8_0;
    if constexpr (nrc_y == 1) {
        __m256 acc[2] = {};
        __m256i qx[8];
        float d8[8];
        for (int ix = 0; ix < nrc_x; ix += 8) {
            const block_q8_0_r8 * iq8 = (const block_q8_0_r8 *)((const char *)vx + ix*bx);
            for (int ib4 = 0; ib4 < nb/4; ++ib4) {
                _mm256_storeu_ps(d8, convert_scales((const uint16_t *)q8.y[0][ib4].d));
                for (int k = 0; k < 4; ++k) {
                    auto scales = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)iq8[4*ib4+k].d));
                    auto sumi = q8_0_r8_dot_product((const uint8_t *)iq8[4*ib4+k].qs, q8.y[0][ib4].qs+32*k, qx);
                    auto d4d8 = _mm256_mul_ps(scales, _mm256_set1_ps(d8[k]));
                    acc[0] = _mm256_fmadd_ps(d4d8, _mm256_cvtepi32_ps(sumi), acc[0]);
                    acc[1] = _mm256_fmadd_ps(scales, _mm256_set1_ps(d8[k+4]), acc[1]);
                }
            }
            if (4*(nb/4) < nb) {
                auto qy = (const block_q8_2 *)q8.y[0];
                for (int ib = 4*(nb/4); ib < nb; ++ib) {
                    auto scales = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)iq8[ib].d));
                    auto sumi = q8_0_r8_dot_product((const uint8_t *)iq8[ib].qs, qy[ib].qs, qx);
                    auto [d8, m8] = ScaleHelperQ8_2::prepare1(qy + ib);
                    auto d4d8 = _mm256_mul_ps(scales, _mm256_set1_ps(d8));
                    acc[0] = _mm256_fmadd_ps(d4d8, _mm256_cvtepi32_ps(sumi), acc[0]);
                    acc[1] = _mm256_fmadd_ps(scales, _mm256_set1_ps(m8), acc[1]);
                }
            }
            info.store(ix, 0, _mm256_fmadd_ps(_mm256_set1_ps(-127.f), acc[1], acc[0]));
            acc[0] = acc[1] = _mm256_setzero_ps();
        }
    } else {
        __m512  acc[2*nrc_y] = {};
        __m512i qx[8];
        float d8[8*nrc_y];
        for (int ix = 0; ix < nrc_x; ix += 16) {
            const block_q8_0_r8 * q8l = (const block_q8_0_r8 *)((const char *)vx + (ix+0)*bx);
            const block_q8_0_r8 * q8h = (const block_q8_0_r8 *)((const char *)vx + (ix+8)*bx);
            for (int ib4 = 0; ib4 < nb/4; ++ib4) {
                for (int iy = 0; iy < nrc_y; ++iy) {
                    _mm256_storeu_ps(d8+8*iy, convert_scales((const uint16_t *)q8.y[iy][ib4].d));
                }
                for (int k = 0; k < 4; ++k) {
                    auto scales1  = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)q8l[4*ib4+k].d));
                    auto scales2  = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)q8h[4*ib4+k].d));
                    auto scales   = _mm512_insertf32x8(_mm512_castps256_ps512(scales1), scales2, 1);
                    for (int j = 0; j < 8; ++j) {
                        qx[j] = _mm512_inserti32x8(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)q8l[4*ib4+k].qs+j)),
                                                                          _mm256_loadu_si256((const __m256i *)q8h[4*ib4+k].qs+j), 1);
                        qx[j] = _mm512_add_epi8(qx[j], _mm512_set1_epi8(127));
                    }
                    _Pragma("GCC unroll 8")
                    for (int iy = 0; iy < nrc_y; ++iy) {
                        auto sumi = qx_r8_q8_dot_product(qx, q8.y[iy][ib4].qs+32*k);
                        auto dy = _mm512_set1_ps(d8[8*iy+k]);
                        acc[2*iy+0] = _mm512_fmadd_ps(_mm512_mul_ps(scales, dy), _mm512_cvtepi32_ps(sumi), acc[2*iy+0]);
                        acc[2*iy+1] = _mm512_fmadd_ps(scales, _mm512_set1_ps(d8[8*iy+k+4]), acc[2*iy+1]);
                    }
                }
            }
            for (int ib = 4*(nb/4); ib < nb; ++ib) {
                auto scales1  = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)q8l[ib].d));
                auto scales2  = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)q8h[ib].d));
                auto scales   = _mm512_insertf32x8(_mm512_castps256_ps512(scales1), scales2, 1);
                for (int j = 0; j < 8; ++j) {
                    qx[j] = _mm512_inserti32x8(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)q8l[ib].qs+j)),
                                                                      _mm256_loadu_si256((const __m256i *)q8h[ib].qs+j), 1);
                    qx[j] = _mm512_add_epi8(qx[j], _mm512_set1_epi8(127));
                }
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto qy = (const block_q8_2 *)q8.y[iy];
                    auto sumi = qx_r8_q8_dot_product(qx, qy[ib].qs);
                    auto [d8, m8] = ScaleHelperQ8_2::prepare1(qy + ib);
                    auto dy = _mm512_set1_ps(d8);
                    acc[2*iy+0] = _mm512_fmadd_ps(_mm512_mul_ps(scales, dy), _mm512_cvtepi32_ps(sumi), acc[2*iy+0]);
                    acc[2*iy+1] = _mm512_fmadd_ps(scales, _mm512_set1_ps(m8), acc[2*iy+1]);
                }
            }
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto sum512 = _mm512_fmadd_ps(_mm512_set1_ps(-127.f), acc[2*iy+1], acc[2*iy+0]);
                info.store(ix, iy, sum512);
                acc[2*iy+0] = acc[2*iy+1] = _mm512_setzero_ps();
            }
        }
    }
}
#ifdef __GNUC__
typedef int dpbusd_acc_t __attribute__((vector_size(64)));
#else
typedef __m512i dpbusd_acc_t;
#endif
template <int nr, int nrc_y>
static IQK_NOINLINE void q8_0_r16_main(int nb, int nb4, const void * vx, size_t bx, const DataInfo& info, int first_x, int last_x) {
    const auto voff = _mm_set1_epi32(-128 & 0xffff);
    const char * yc[nrc_y];
    for (int iy = 0; iy < nrc_y; ++iy) yc[iy] = info.src1_row(iy);
    const char * yn = info.row_mapping ? yc[0] : yc[0] + nrc_y*info.by;
    const block_q8_0_r16 * xb[nr];
    float   dy[4*nrc_y];
    int32_t my[4*nrc_y];
    __m512       acc[nr*nrc_y];
    dpbusd_acc_t sumi[nr*nrc_y];
    __m512i      qx[nr];
    __m512       dx[nr];
    for (int ix = first_x; ix < last_x; ix += 16*nr) {
        for (int r = 0; r < nr; ++r) xb[r] = (const block_q8_0_r16 *)((const char *)vx + (ix + 16*r)*bx);
        const char * pf = yn + (nr == 1 ? 144*nb*((ix >> 4) & 1) : 0);
        _Pragma("GCC unroll 16")
        for (int iy = 0; iy < nr*nrc_y; ++iy) acc[iy] = _mm512_setzero_ps();
        for (int ib = 0, nk; ib < nb; ib += nk) {
            int off;
            if (ib < nb4) {
                nk  = 4;
                off = 36*ib + 16;
                _Pragma("GCC unroll 8")
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto v = _mm_loadu_si128((const __m128i *)(yc[iy] + 36*ib));
                    _mm_storeu_ps(dy + 4*iy, _mm_castsi128_ps(_mm_unpacklo_epi16(_mm_setzero_si128(), v)));
                    _mm_storeu_si128((__m128i *)(my + 4*iy), _mm_madd_epi16(_mm_unpackhi_epi16(v, _mm_setzero_si128()), voff));
                }
            } else {
                nk  = 1;
                off = 36*ib + 4;
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto y = (const block_q8_2 *)yc[iy] + ib;
                    _mm_store_ss(dy + 4*iy, _mm_castsi128_ps(_mm_cvtsi32_si128((int32_t)y->d << 16)));
                    my[4*iy] = -128*(int32_t)*(const int16_t *)&y->s;
                }
            }
            for (int k = 0; k < nk; ++k) {
                if constexpr (nrc_y == 8) {
                    _mm_prefetch(pf + 144*(ib + k), _MM_HINT_T1);
                    if constexpr (nr == 2) _mm_prefetch(pf + 144*(nb + ib + k), _MM_HINT_T1);
                }
                _Pragma("GCC unroll 8")
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto m = _mm512_set1_epi32(my[4*iy+k]);
                    _Pragma("GCC unroll 2")
                    for (int r = 0; r < nr; ++r) sumi[nr*iy+r] = (dpbusd_acc_t)m;
                }
                _Pragma("GCC unroll 8")
                for (int j = 0; j < 8; ++j) {
                    _Pragma("GCC unroll 2")
                    for (int r = 0; r < nr; ++r) qx[r] = _mm512_loadu_si512((const __m512i *)xb[r][ib+k].qs + j);
                    _Pragma("GCC unroll 8")
                    for (int iy = 0; iy < nrc_y; ++iy) {
                        auto y = _mm512_set1_epi32(*(const int32_t *)(yc[iy] + off + 32*k + 4*j));
                        _Pragma("GCC unroll 2")
                        for (int r = 0; r < nr; ++r) sumi[nr*iy+r] = (dpbusd_acc_t)_mm512_dpbusd_epi32((__m512i)sumi[nr*iy+r], qx[r], y);
                    }
                }
                _Pragma("GCC unroll 2")
                for (int r = 0; r < nr; ++r) dx[r] = _mm512_loadu_ps(xb[r][ib+k].d);
                _Pragma("GCC unroll 8")
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto d = _mm512_set1_ps(dy[4*iy+k]);
                    _Pragma("GCC unroll 2")
                    for (int r = 0; r < nr; ++r) {
                        acc[nr*iy+r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps((__m512i)sumi[nr*iy+r]), _mm512_mul_ps(dx[r], d), acc[nr*iy+r]);
                    }
                }
            }
        }
        _Pragma("GCC unroll 8")
        for (int iy = 0; iy < nrc_y; ++iy) {
            _Pragma("GCC unroll 2")
            for (int r = 0; r < nr; ++r) info.store(ix + 16*r, iy, acc[nr*iy+r]);
        }
    }
}
template <int nrc_y>
static void mul_mat_q8_0_r16_q8_2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%16 == 0);
    const int nb  = n / QK8_0;
    const int nb4 = 4*(nb/4);
    int first_x = 0;
#ifndef GGML_CPU_INTEL_CLIENT
    first_x = 32*(nrc_x/32);
    if (first_x > 0) q8_0_r16_main<2, nrc_y>(nb, nb4, vx, bx, info, 0, first_x);
#endif
    if (first_x < nrc_x) q8_0_r16_main<1, nrc_y>(nb, nb4, vx, bx, info, first_x, nrc_x);
}

#else
template <int nrc_y>
static void mul_mat_q8_0_r8_q8_2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    mul_mat_q8_0_r8_q8_2_avx2<nrc_y>(n, vx, bx, info, nrc_x);
}
#endif

#ifdef HAVE_FANCY_SIMD
template <typename Dequant, int nrc_y>
static void mul_mat_iqX_ks_r16_q8_K(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x % 16 == 0);
    Q8<nrc_y> q8(info);
    int nb = n / QK8_0;
    __m512i qx[8];
    Dequant deq;
    __m512 acc[nrc_y] = {};
    __m512i sumi[nrc_y] = {};
    for (int ix = 0; ix < nrc_x; ix += 16) {
        auto dptr = (const float *)((const char *)vx + ix*bx);
        auto d4   = _mm512_loadu_ps(dptr);
        auto iq   = (const typename Dequant::type *)(dptr + 16);
        __m512i iscales, imins;
        for (int ibl = 0; ibl < nb/8; ++ibl) {
            for (int k = 0; k < 8; ++k) {
                deq.prepare_block(iq[8*ibl+k], iscales, imins, qx);
                _Pragma("GCC unroll 8")
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto & by = q8.y[iy][ibl];
                    auto isum = qx_r8_q8_dot_product(qx, by.qs+32*k);
                    isum = _mm512_dpwssd_epi32(isum, imins, _mm512_set1_epi16(by.bsums[2*k]+by.bsums[2*k+1]));
                    sumi[iy] = _mm512_add_epi32(sumi[iy], _mm512_mullo_epi32(isum, iscales));
                }
            }
            _Pragma("GCC unroll 8")
            for (int iy = 0; iy < nrc_y; ++iy) {
                acc[iy] = _mm512_fmadd_ps(_mm512_mul_ps(d4, _mm512_set1_ps(q8.scale(iy, ibl))), _mm512_cvtepi32_ps(sumi[iy]), acc[iy]);
                sumi[iy] = _mm512_setzero_si512();
            }
        }
        if (int nb0 = 8*(nb/8); nb0 < nb) {
            int nbtail = nb - nb0;
            for (int k = 0; k < nbtail; ++k) {
                deq.prepare_block(iq[nb0+k], iscales, imins, qx);
                _Pragma("GCC unroll 8")
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto & by = q8.y[iy][nb/8];
                    auto isum = qx_r8_q8_dot_product(qx, by.qs+32*k);
                    auto bsums = (const int16_t *)(by.qs + 32*nbtail);
                    isum = _mm512_dpwssd_epi32(isum, imins, _mm512_set1_epi16(bsums[2*k]+bsums[2*k+1]));
                    sumi[iy] = _mm512_add_epi32(sumi[iy], _mm512_mullo_epi32(isum, iscales));
                }
            }
            _Pragma("GCC unroll 8")
            for (int iy = 0; iy < nrc_y; ++iy) {
                acc[iy] = _mm512_fmadd_ps(_mm512_mul_ps(d4, _mm512_set1_ps(q8.scale(iy, nb/8))), _mm512_cvtepi32_ps(sumi[iy]), acc[iy]);
                sumi[iy] = _mm512_setzero_si512();
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix, iy, acc[iy]);
            acc[iy] = _mm512_setzero_ps();
        }
    }
}

struct DequantIQ4KS {
    using type = block_iq4_ks_r16;
    const __m512i m4 = _mm512_set1_epi8(0xf);
    const __m512i table = load_iq4nl_values_512();
    inline void prepare_block(const type & b, __m512i & iscales, __m512i & imins, __m512i * qx) {
        auto sas = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)b.scales));
        auto shi = _mm512_slli_epi32(_mm512_and_si512(sas, _mm512_set1_epi32(1)), 1);
        imins = _mm512_add_epi16(_mm512_set1_epi16(-64), _mm512_or_si512(shi, _mm512_slli_epi32(shi, 16)));
        iscales = _mm512_sub_epi32(_mm512_and_si512(sas, _mm512_set1_epi32(254)), _mm512_set1_epi32(127));
        for (int j = 0; j < 4; ++j) {
            auto bits = _mm512_loadu_si512(b.qs + 64*j);
            qx[j+0] = _mm512_shuffle_epi8(table, _mm512_and_si512(bits, m4));
            qx[j+4] = _mm512_shuffle_epi8(table, _mm512_and_si512(_mm512_srli_epi16(bits, 4), m4));
        }
    }
};

struct DequantIQ5KS {
    using type = block_iq5_ks_r16;
    DequantIQ5KS() {
        for (int i = 0; i < 2; ++i) {
            auto val = _mm_loadu_si128((const __m128i *)iq5nl_values + i);
            val = _mm_xor_si128(val, _mm_set1_epi8(-128));
            table[i] = _mm512_broadcast_i32x4(val);
        }
    }
    inline void prepare_block(const type & b, __m512i & iscales, __m512i & imins, __m512i * qx) {
        auto sas = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)b.scales));
        auto shi = _mm512_and_si512(sas, _mm512_set1_epi32(1));
        imins = _mm512_add_epi16(_mm512_set1_epi16(-64), _mm512_or_si512(shi, _mm512_slli_epi32(shi, 16)));
        iscales = _mm512_sub_epi32(_mm512_and_si512(sas, _mm512_set1_epi32(254)), _mm512_set1_epi32(127));
        auto hbits = _mm512_loadu_si512(b.qh);
        for (int j = 0; j < 4; ++j) {
            auto bits = _mm512_loadu_si512(b.qs + 64*j);
            qx[j+0] = _mm512_and_si512(bits, m4);
            qx[j+4] = _mm512_and_si512(_mm512_srli_epi16(bits, 4), m4);
            auto v1 = _mm512_shuffle_epi8(table[0], qx[j+0]);
            auto v2 = _mm512_shuffle_epi8(table[1], qx[j+0]);
            qx[j+0] = _mm512_mask_blend_epi8(_mm512_cmpeq_epi8_mask(_mm512_and_si512(hbits, hmask1), hmask1), v1, v2);
            v1 = _mm512_shuffle_epi8(table[0], qx[j+4]);
            v2 = _mm512_shuffle_epi8(table[1], qx[j+4]);
            qx[j+4] = _mm512_mask_blend_epi8(_mm512_cmpeq_epi8_mask(_mm512_and_si512(hbits, hmask2), hmask2), v1, v2);
            hbits = _mm512_srli_epi16(hbits, 1);
        }
    }
    __m512i table[2];
    const __m512i m4     = _mm512_set1_epi8(0x0f);
    const __m512i hmask1 = _mm512_set1_epi8(0x01);
    const __m512i hmask2 = _mm512_set1_epi8(0x10);
};

template <int nrc_y>
static void mul_mat_iq4_ks_r16_q8_2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    mul_mat_iqX_ks_r16_q8_K<DequantIQ4KS, nrc_y>(n, vx, bx, info, nrc_x);
}

template <int nrc_y>
static void mul_mat_iq5_ks_r16_q8_2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    mul_mat_iqX_ks_r16_q8_K<DequantIQ5KS, nrc_y>(n, vx, bx, info, nrc_x);
}

template <typename Dequant>
void iqk_convert_iqX_ks_r16_q8_k_r8(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    constexpr int k_nr = 16;
    using block_q8_k_r = block_q8_k_r16;
    GGML_ASSERT(nrc_x%k_nr == 0);

    int nb = n/QK_K;
    int nb32 = n/32;
    int nbtail = nb32 - (QK_K/32)*nb;

    block_q8_k_r * y = (block_q8_k_r *)vy;

    Dequant deq;

    auto vxor  = _mm_set1_epi8(-128);

    static const int k_shuff[64] = {0,0,0,0,  1,1,1,1,  2,2,2,2,  3,3,3,3,  4,4,4,4,  5,5,5,5,  6,6,6,6,  7,7,7,7,  8,8,8,8,  9,9,9,9,
                                    10,10,10,10, 11,11,11,11, 12,12,12,12, 13,13,13,13, 14,14,14,14, 15,15,15,15};
    __m512i s_shuffs[4];
    for (int i = 0; i < 4; ++i) s_shuffs[i] = _mm512_loadu_si512(k_shuff + 16*i);

    __m512  fscales[4];

    auto rescale_and_store = [&fscales, &vxor] (__m512i v, int8_t * qs) {
        auto v_0 = _mm512_mul_ps(fscales[0], _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_castsi512_si128(v))));
        auto v_1 = _mm512_mul_ps(fscales[1], _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(v, 1))));
        auto v_2 = _mm512_mul_ps(fscales[2], _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(v, 2))));
        auto v_3 = _mm512_mul_ps(fscales[3], _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(v, 3))));
        auto i0  = _mm512_cvt_roundps_epi32(v_0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        auto i1  = _mm512_cvt_roundps_epi32(v_1, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        auto i2  = _mm512_cvt_roundps_epi32(v_2, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        auto i3  = _mm512_cvt_roundps_epi32(v_3, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128((__m128i *)(qs +  0), _mm_xor_si128(_mm512_cvtsepi32_epi8(i0), vxor));
        _mm_storeu_si128((__m128i *)(qs + 16), _mm_xor_si128(_mm512_cvtsepi32_epi8(i1), vxor));
        _mm_storeu_si128((__m128i *)(qs + 32), _mm_xor_si128(_mm512_cvtsepi32_epi8(i2), vxor));
        _mm_storeu_si128((__m128i *)(qs + 48), _mm_xor_si128(_mm512_cvtsepi32_epi8(i3), vxor));
    };
    auto adjust_scales = [] (const typename Dequant::type * iq, __m512 d4, int nk, float * stored) {
        auto qmax = _mm256_setzero_si256();
        for (int k = 0; k < nk; ++k) {
            auto sas = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)iq[k].scales));
            auto scales = _mm256_sub_epi16(_mm256_and_si256(sas, _mm256_set1_epi16(254)), _mm256_set1_epi16(127));
            qmax = _mm256_max_epi16(qmax, _mm256_abs_epi16(scales));
        }
        auto qmax32 = _mm512_cvtepi16_epi32(qmax);
        int32_t max = std::max(1, _mm512_reduce_max_epi32(qmax32));
        auto fmax = _mm512_set1_ps(max);
        _mm512_storeu_ps(stored, _mm512_mul_ps(fmax, d4));
        return _mm512_div_ps(_mm512_set1_ps(1.0f), fmax);
    };
    auto process_block = [&fscales, &s_shuffs, &rescale_and_store, &deq] (const typename Dequant::type & iq, int8_t * qs, __m512 fs0) {
        auto iscales = deq.dequant(iq);
        auto fs = _mm512_mul_ps(fs0, _mm512_cvtepi32_ps(iscales));
        for (int i = 0; i < 4; ++i) fscales[i] = _mm512_permutexvar_ps(s_shuffs[i], fs);
        for (int j = 0; j < 8; ++j) {
            rescale_and_store(deq.qx[j], qs + 64*j);
        }
    };
    for (int ix = 0; ix < nrc_x; ix += k_nr) {
        auto dptr = (const float *)((const char *)vx + ix*bx);
        auto d4 = _mm512_loadu_ps(dptr);
        auto iq = (const typename Dequant::type *)(dptr + 16);
        for (int ibl = 0; ibl < nb; ++ibl) {
            auto fs0 = adjust_scales(iq + 8*ibl, d4, QK_K/32, y[ibl].d);
            for (int k = 0; k < QK_K/32; ++k) {
                process_block(iq[8*ibl + k], y[ibl].qs + 512*k, fs0);
            }
        }
        y += nb;
        if (nbtail > 0) {
            auto fs0 = adjust_scales(iq + 8*nb, d4, nbtail, y->d);
            for (int k = 0; k < nbtail; ++k) {
                process_block(iq[8*nb + k], y->qs + 512*k, fs0);
            }
            y = (block_q8_k_r16 *)((char *)y + k_nr*sizeof(float) + 32*k_nr*nbtail);
        }
    }
}

struct ConvertIQ4KS {
    using type = block_iq4_ks_r16;
    const __m512i  table =  _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)iq4k_values));
    const __m256i  m1    = _mm256_set1_epi16(1);
    const __m512i  m4    = _mm512_set1_epi8(0xf);
    const __m512i  s4    = _mm512_set1_epi32(0x04040404);
    __m512i qx[8];
    inline __m512i dequant(const type & iq4) {
        auto sas = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)iq4.scales));
        auto mask = _mm256_cmpeq_epi16_mask(_mm256_and_si256(sas, m1), m1);
        auto shift = _mm512_mask_blend_epi32(mask, _mm512_setzero_si512(), s4);
        auto iscales = _mm512_cvtepi16_epi32(_mm256_sub_epi16(_mm256_and_si256(sas, _mm256_set1_epi16(254)), _mm256_set1_epi16(127)));
        for (int j = 0; j < 4; ++j) {
            auto bits = _mm512_loadu_si512(iq4.qs + 64*j);
            auto v1 = _mm512_shuffle_epi8(table, _mm512_and_si512(bits, m4));
            auto v2 = _mm512_shuffle_epi8(table, _mm512_and_si512(_mm512_srli_epi16(bits, 4), m4));
            qx[j+0] = _mm512_add_epi8(v1, shift);
            qx[j+4] = _mm512_add_epi8(v2, shift);
        }
        return iscales;
    }
};

void iqk_convert_iq4_ks_r16_q8_k_r8(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    iqk_convert_iqX_ks_r16_q8_k_r8<ConvertIQ4KS>(n, vx, bx, vy, nrc_x);
}

struct ConvertIQ5KS {
    using type = block_iq5_ks_r16;

    __m512i table[2];
    const __m256i m1 = _mm256_set1_epi16(1);
    const __m512i m4 = _mm512_set1_epi8(0xf);
    const __m512i s4 = _mm512_set1_epi32(0x02020202);
    const __m512i hmask1 = _mm512_set1_epi8(0x01);
    const __m512i hmask2 = _mm512_set1_epi8(0x10);
    __m512i qx[8];
    ConvertIQ5KS() {
        for (int i = 0; i < 2; ++i) {
            auto val = _mm_loadu_si128((const __m128i *)iq5nl_values + i);
            table[i] = _mm512_broadcast_i32x4(val);
        }
    }
    inline __m512i dequant(const type & iq5) {
        auto sas = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)iq5.scales));
        auto mask = _mm256_cmpeq_epi16_mask(_mm256_and_si256(sas, m1), m1);
        auto shift = _mm512_mask_blend_epi32(mask, _mm512_setzero_si512(), s4);
        auto iscales = _mm512_cvtepi16_epi32(_mm256_sub_epi16(_mm256_and_si256(sas, _mm256_set1_epi16(254)), _mm256_set1_epi16(127)));
        auto hbits = _mm512_loadu_si512(iq5.qh);
        for (int j = 0; j < 4; ++j) {
            auto bits = _mm512_loadu_si512(iq5.qs + 64*j);
            auto v1 = _mm512_and_si512(bits, m4);
            auto v2 = _mm512_and_si512(_mm512_srli_epi16(bits, 4), m4);
            auto v1a = _mm512_shuffle_epi8(table[0], v1);
            auto v1b = _mm512_shuffle_epi8(table[1], v1);
            v1 = _mm512_mask_blend_epi8(_mm512_cmpeq_epi8_mask(_mm512_and_si512(hbits, hmask1), hmask1), v1a, v1b);
            auto v2a = _mm512_shuffle_epi8(table[0], v2);
            auto v2b = _mm512_shuffle_epi8(table[1], v2);
            v2 = _mm512_mask_blend_epi8(_mm512_cmpeq_epi8_mask(_mm512_and_si512(hbits, hmask2), hmask2), v2a, v2b);
            qx[j+0] = _mm512_add_epi8(v1, shift);
            qx[j+4] = _mm512_add_epi8(v2, shift);
            hbits = _mm512_srli_epi16(hbits, 1);
        }
        return iscales;
    }
};

void iqk_convert_iq5_ks_r16_q8_k_r8(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    iqk_convert_iqX_ks_r16_q8_k_r8<ConvertIQ5KS>(n, vx, bx, vy, nrc_x);
}

#else
template <typename Dequant, int nrc_y>
static void mul_mat_iqX_ks_r16_q8_2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x % 16 == 0);
    Q8<nrc_y, block_q8_2_x4> q8(info);
    int nb = n / QK8_0;
    Dequant deq;
    __m256i qx[8];
    __m256i m1 = _mm256_set1_epi16(1);
    __m256  d4, scales, shifts;
    auto dot = [&m1, &qx] (const int8_t * y) {
        auto s0 = _mm256_maddubs_epi16(_mm256_sign_epi8(qx[0], qx[0]), _mm256_sign_epi8(_mm256_set1_epi32(*((const int32_t *)(y +  0))), qx[0]));
        auto s1 = _mm256_maddubs_epi16(_mm256_sign_epi8(qx[1], qx[1]), _mm256_sign_epi8(_mm256_set1_epi32(*((const int32_t *)(y +  4))), qx[1]));
        auto sumi1 = _mm256_add_epi32(_mm256_madd_epi16(m1, s0), _mm256_madd_epi16(m1, s1));
        s0 = _mm256_maddubs_epi16(_mm256_sign_epi8(qx[2], qx[2]), _mm256_sign_epi8(_mm256_set1_epi32(*((const int32_t *)(y +  8))), qx[2]));
        s1 = _mm256_maddubs_epi16(_mm256_sign_epi8(qx[3], qx[3]), _mm256_sign_epi8(_mm256_set1_epi32(*((const int32_t *)(y + 12))), qx[3]));
        auto sumi2 = _mm256_add_epi32(_mm256_madd_epi16(m1, s0), _mm256_madd_epi16(m1, s1));
        s0 = _mm256_maddubs_epi16(_mm256_sign_epi8(qx[4], qx[4]), _mm256_sign_epi8(_mm256_set1_epi32(*((const int32_t *)(y + 16))), qx[4]));
        s1 = _mm256_maddubs_epi16(_mm256_sign_epi8(qx[5], qx[5]), _mm256_sign_epi8(_mm256_set1_epi32(*((const int32_t *)(y + 20))), qx[5]));
        auto sumi3 = _mm256_add_epi32(_mm256_madd_epi16(m1, s0), _mm256_madd_epi16(m1, s1));
        s0 = _mm256_maddubs_epi16(_mm256_sign_epi8(qx[6], qx[6]), _mm256_sign_epi8(_mm256_set1_epi32(*((const int32_t *)(y + 24))), qx[6]));
        s1 = _mm256_maddubs_epi16(_mm256_sign_epi8(qx[7], qx[7]), _mm256_sign_epi8(_mm256_set1_epi32(*((const int32_t *)(y + 28))), qx[7]));
        auto sumi4 = _mm256_add_epi32(_mm256_madd_epi16(m1, s0), _mm256_madd_epi16(m1, s1));
        sumi1 = _mm256_add_epi32(sumi1, sumi2);
        sumi3 = _mm256_add_epi32(sumi3, sumi4);
        return _mm256_add_epi32(sumi1, sumi3);
    };
    __m256 acc[nrc_y] = {};
    float d8[8*nrc_y];
    for (int ix = 0; ix < nrc_x; ix += 16) {
        auto dptr = (const float *)((const char *)vx + ix*bx);
        auto iq = (const typename Dequant::type *)(dptr + 16);
        for (int ip = 0; ip < 2; ++ip) {
            d4 = _mm256_loadu_ps(dptr+8*ip);
            for (int ib4 = 0; ib4 < nb/4; ++ib4) {
                for (int iy = 0; iy < nrc_y; ++iy) {
                    _mm256_storeu_ps(d8+8*iy, convert_scales((const uint16_t *)q8.y[iy][ib4].d));
                }
                for (int k = 0; k < 4; ++k) {
                    deq.prepare_block(iq[4*ib4+k], ip, d4, scales, shifts, qx);
                    _Pragma("GCC unroll 8")
                    for (int iy = 0; iy < nrc_y; ++iy) {
                        auto sumi = dot(q8.y[iy][ib4].qs+32*k);
                        auto dy = _mm256_set1_ps(d8[8*iy+k]);
                        acc[iy] = _mm256_fmadd_ps(_mm256_mul_ps(scales, dy), _mm256_cvtepi32_ps(sumi), acc[iy]);
                        acc[iy] = _mm256_fmadd_ps(shifts, _mm256_set1_ps(d8[8*iy+k+4]), acc[iy]);
                    }
                }
            }
            for (int ib = 4*(nb/4); ib < nb; ++ib) {
                deq.prepare_block(iq[ib], ip, d4, scales, shifts, qx);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto qy = (const block_q8_2 *)q8.y[iy];
                    auto sumi = dot(qy[ib].qs);
                    auto [d8, m8] = ScaleHelperQ8_2::prepare1(qy + ib);
                    auto dy = _mm256_set1_ps(d8);
                    acc[iy] = _mm256_fmadd_ps(_mm256_mul_ps(scales, dy), _mm256_cvtepi32_ps(sumi), acc[iy]);
                    acc[iy] = _mm256_fmadd_ps(shifts, _mm256_set1_ps(m8), acc[iy]);
                }
            }
            for (int iy = 0; iy < nrc_y; ++iy) {
                info.store(ix + 8*ip, iy, acc[iy]);
                acc[iy] = _mm256_setzero_ps();
            }
        }
    }
}

struct DequantIQ4KS {
    using type = block_iq4_ks_r16;
    const __m256i table = MM256_SET1_M128I(_mm_loadu_si128((const __m128i *)iq4k_values));
    const __m256i m4    = _mm256_set1_epi8(0xf);
    inline void prepare_block(const type & b, int ip, const __m256 & d4, __m256 & scales, __m256 & shifts, __m256i * qx) {
        auto iscales = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(b.scales+8*ip)));
        auto ishifts = _mm256_slli_epi32(_mm256_and_si256(iscales, _mm256_set1_epi32(1)), 2);
        scales = _mm256_mul_ps(d4, _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_and_si256(iscales, _mm256_set1_epi32(254)), _mm256_set1_epi32(-127))));
        shifts = _mm256_mul_ps(scales, _mm256_cvtepi32_ps(ishifts));
        for (int j = 0; j < 4; ++j) {
            auto bits = _mm256_loadu_si256((const __m256i *)(b.qs + 64*j + 32*ip));
            qx[j+0] = _mm256_shuffle_epi8(table, _mm256_and_si256(bits, m4));
            qx[j+4] = _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4));
        }
    }
};

struct DequantIQ5KS {
    using type = block_iq5_ks_r16;
    __m256i table[2];
    const __m256i m4 = _mm256_set1_epi8(0xf);
    const __m256i hmask1 = _mm256_set1_epi8(0x01);
    const __m256i hmask2 = _mm256_set1_epi8(0x10);
    DequantIQ5KS() {
        table[0] = MM256_SET1_M128I(_mm_loadu_si128((const __m128i *)iq5nl_values+0));
        table[1] = MM256_SET1_M128I(_mm_loadu_si128((const __m128i *)iq5nl_values+1));
    }
    inline void prepare_block(const type & b, int ip, const __m256 & d4, __m256 & scales, __m256 & shifts, __m256i * qx) {
        auto iscales = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(b.scales+8*ip)));
        auto ishifts = _mm256_slli_epi32(_mm256_and_si256(iscales, _mm256_set1_epi32(1)), 1);
        scales = _mm256_mul_ps(d4, _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_and_si256(iscales, _mm256_set1_epi32(254)), _mm256_set1_epi32(-127))));
        shifts = _mm256_mul_ps(scales, _mm256_cvtepi32_ps(ishifts));
        auto hbits = _mm256_loadu_si256((const __m256i *)b.qh + ip);
        for (int j = 0; j < 4; ++j) {
            auto bits = _mm256_loadu_si256((const __m256i *)(b.qs + 64*j + 32*ip));
            qx[j+0] = _mm256_and_si256(bits, m4);
            qx[j+4] = _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4);
            auto v1 = _mm256_shuffle_epi8(table[0], qx[j+0]);
            auto v2 = _mm256_shuffle_epi8(table[1], qx[j+0]);
            auto mask = _mm256_cmpeq_epi8(_mm256_and_si256(hbits, hmask1), hmask1);
            qx[j+0] = _mm256_or_si256(_mm256_and_si256(mask, v2), _mm256_andnot_si256(mask, v1));
            v1 = _mm256_shuffle_epi8(table[0], qx[j+4]);
            v2 = _mm256_shuffle_epi8(table[1], qx[j+4]);
            mask = _mm256_cmpeq_epi8(_mm256_and_si256(hbits, hmask2), hmask2);
            qx[j+4] = _mm256_or_si256(_mm256_and_si256(mask, v2), _mm256_andnot_si256(mask, v1));
            hbits = _mm256_srli_epi16(hbits, 1);
        }
    }
};

template <int nrc_y>
static void mul_mat_iq4_ks_r16_q8_2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    mul_mat_iqX_ks_r16_q8_2<DequantIQ4KS, nrc_y>(n, vx, bx, info, nrc_x);
}

template <int nrc_y>
static void mul_mat_iq5_ks_r16_q8_2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    mul_mat_iqX_ks_r16_q8_2<DequantIQ5KS, nrc_y>(n, vx, bx, info, nrc_x);
}
#endif

typedef struct {
    ggml_half d[16];
    uint8_t   qs[256];
} block_q8_1_r8;

#ifdef HAVE_FANCY_SIMD
template <int nrc_y>
static void mul_mat_q8_1_r8_q8_2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%16 == 0);
    Q8<nrc_y, block_q8_2_x4> q8(info);
    int nb = n / QK8_0;
    if constexpr (nrc_y == 1) {
        __m256 acc[1] = {};
        float d8[4];
        __m256i qx[4];
        auto dot = [&qx] (const int8_t * qy) {
            auto y128 = _mm_loadu_si128((const __m128i*)qy);
            auto y = MM256_SET1_M128I(y128);
            auto sumi = _mm256_setzero_si256();
            sumi = _mm256_dpbusd_epi32(sumi, qx[0], _mm256_shuffle_epi32(y, 0x00));
            sumi = _mm256_dpbusd_epi32(sumi, qx[1], _mm256_shuffle_epi32(y, 0x55));
            sumi = _mm256_dpbusd_epi32(sumi, qx[2], _mm256_shuffle_epi32(y, 0xaa));
            sumi = _mm256_dpbusd_epi32(sumi, qx[3], _mm256_shuffle_epi32(y, 0xff));
            return sumi;
        };
        for (int ix = 0; ix < nrc_x; ix += 8) {
            const block_q8_1_r8 * iq8 = (const block_q8_1_r8 *)((const char *)vx + ix*bx);
            for (int i4 = 0; i4 < nb/4; ++i4) {
                {
                    __m256 mx[4];
                    for (int ib32 = 0; ib32 < 4; ++ib32) mx[ib32] = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)iq8[4*i4+ib32].d+1));
                    auto scales = _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)q8.y[0][i4].d)), 16));
                    _mm_storeu_ps(d8, scales);
                    auto bsums4 = _mm_cvtepi32_ps(_mm_cvtepi16_epi32(_mm_loadl_epi64((const __m128i *)(q8.y[0][i4].d+4))));
                    bsums4 = _mm_mul_ps(bsums4, scales);
                    auto bsums  = _mm256_set_m128(bsums4, bsums4);
                    acc[0] = _mm256_fmadd_ps(mx[0], _mm256_shuffle_ps(bsums, bsums, 0x00), acc[0]);
                    acc[0] = _mm256_fmadd_ps(mx[1], _mm256_shuffle_ps(bsums, bsums, 0x55), acc[0]);
                    acc[0] = _mm256_fmadd_ps(mx[2], _mm256_shuffle_ps(bsums, bsums, 0xaa), acc[0]);
                    acc[0] = _mm256_fmadd_ps(mx[3], _mm256_shuffle_ps(bsums, bsums, 0xff), acc[0]);
                }
                for (int ib32 = 0; ib32 < 4; ++ib32) {
                    auto scales = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)iq8[4*i4+ib32].d));
                    for (int j = 0; j < 4; ++j) {
                        qx[j] = _mm256_loadu_si256((const __m256i *)iq8[4*i4+ib32].qs+j);
                    }
                    auto sumi = dot(q8.y[0][i4].qs+32*ib32);
                    auto d4d8 = _mm256_mul_ps(scales, _mm256_set1_ps(d8[ib32]));
                    acc[0] = _mm256_fmadd_ps(d4d8, _mm256_cvtepi32_ps(sumi), acc[0]);
                    for (int j = 0; j < 4; ++j) {
                        qx[j] = _mm256_loadu_si256((const __m256i *)iq8[4*i4+ib32].qs+4+j);
                    }
                    sumi = dot(q8.y[0][i4].qs+32*ib32+16);
                    d4d8 = _mm256_mul_ps(scales, _mm256_set1_ps(d8[ib32]));
                    acc[0] = _mm256_fmadd_ps(d4d8, _mm256_cvtepi32_ps(sumi), acc[0]);
                }
            }
            info.store(ix, 0, acc[0]);
            acc[0] = _mm256_setzero_ps();
        }
    } else {
        __m512  acc[nrc_y] = {};
        __m512i qx[8];
        float d8[4*nrc_y];
        for (int ix = 0; ix < nrc_x; ix += 16) {
            const block_q8_1_r8 * q8l = (const block_q8_1_r8 *)((const char *)vx + (ix+0)*bx);
            const block_q8_1_r8 * q8h = (const block_q8_1_r8 *)((const char *)vx + (ix+8)*bx);
            for (int i4 = 0; i4 < nb/4; ++i4) {
                {
                    __m512 mx[4];
                    for (int ib32 = 0; ib32 < 4; ++ib32) {
                        auto mx_l = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)q8l[4*i4+ib32].d+1));
                        auto mx_h = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)q8h[4*i4+ib32].d+1));
                        mx[ib32] = _mm512_insertf32x8(_mm512_castps256_ps512(mx_l), mx_h, 1);
                    }
                    for (int iy = 0; iy < nrc_y; ++iy) {
                        auto scales128 = _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)q8.y[iy][i4].d)), 16));
                        _mm_storeu_ps(d8 + 4*iy, scales128);
                        auto bsums4 = _mm_cvtepi32_ps(_mm_cvtepi16_epi32(_mm_loadl_epi64((const __m128i *)(q8.y[iy][i4].d+4))));
                        bsums4 = _mm_mul_ps(bsums4, scales128);
                        auto bsums256 = _mm256_set_m128(bsums4, bsums4);
                        auto bsums = _mm512_insertf32x8(_mm512_castps256_ps512(bsums256), bsums256, 1);
                        acc[iy] = _mm512_fmadd_ps(mx[0], _mm512_shuffle_ps(bsums, bsums, 0x00), acc[iy]);
                        acc[iy] = _mm512_fmadd_ps(mx[1], _mm512_shuffle_ps(bsums, bsums, 0x55), acc[iy]);
                        acc[iy] = _mm512_fmadd_ps(mx[2], _mm512_shuffle_ps(bsums, bsums, 0xaa), acc[iy]);
                        acc[iy] = _mm512_fmadd_ps(mx[3], _mm512_shuffle_ps(bsums, bsums, 0xff), acc[iy]);
                    }
                }
                for (int ib32 = 0; ib32 < 4; ++ib32) {
                    auto scales_l = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)q8l[4*i4+ib32].d));
                    auto scales_h = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)q8h[4*i4+ib32].d));
                    auto scales   = _mm512_insertf32x8(_mm512_castps256_ps512(scales_l), scales_h, 1);
                    for (int j = 0; j < 8; ++j) {
                        qx[j] = _mm512_inserti32x8(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)q8l[4*i4+ib32].qs+j)),
                                                                          _mm256_loadu_si256((const __m256i *)q8h[4*i4+ib32].qs+j), 1);
                    }
                    for (int iy = 0; iy < nrc_y; ++iy) {
                        auto sumi = qx_r8_q8_dot_product(qx, q8.y[iy][i4].qs+32*ib32);
                        auto dy = _mm512_set1_ps(d8[4*iy+ib32]);
                        acc[iy] = _mm512_fmadd_ps(_mm512_mul_ps(scales, dy), _mm512_cvtepi32_ps(sumi), acc[iy]);
                    }
                }
            }
            for (int iy = 0; iy < nrc_y; ++iy) {
                info.store(ix, iy, acc[iy]);
                acc[iy] = _mm512_setzero_ps();
            }
        }
    }
}
#else
template <int nrc_y>
static void mul_mat_q8_1_r8_q8_2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%8 == 0);
    Q8<nrc_y, block_q8_2_x4> q8(info);
    int nb = n / QK8_0;
    __m256 acc[nrc_y] = {};
    float d8[4*nrc_y];
    __m256i qx[4];
    auto dot = [&qx] (const int8_t * qy) {
#ifdef HAVE_VNNI256
        auto y128 = _mm_loadu_si128((const __m128i*)qy);
        auto y = MM256_SET1_M128I(y128);
        auto sumi = _mm256_setzero_si256();
        sumi = ggml_mm256_dpbusd_epi32(sumi, qx[0], _mm256_shuffle_epi32(y, 0x00));
        sumi = ggml_mm256_dpbusd_epi32(sumi, qx[1], _mm256_shuffle_epi32(y, 0x55));
        sumi = ggml_mm256_dpbusd_epi32(sumi, qx[2], _mm256_shuffle_epi32(y, 0xaa));
        sumi = ggml_mm256_dpbusd_epi32(sumi, qx[3], _mm256_shuffle_epi32(y, 0xff));
        return sumi;
#else
        auto sumi1 = _mm256_add_epi16(_mm256_maddubs_epi16(qx[0], _mm256_set1_epi32(*(const int32_t *)(qy +  0))),
                                      _mm256_maddubs_epi16(qx[1], _mm256_set1_epi32(*(const int32_t *)(qy +  4))));
        auto sumi2 = _mm256_add_epi16(_mm256_maddubs_epi16(qx[2], _mm256_set1_epi32(*(const int32_t *)(qy +  8))),
                                      _mm256_maddubs_epi16(qx[3], _mm256_set1_epi32(*(const int32_t *)(qy + 12))));
        ////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
        //////////////////////Remember: this only works up to Q5 (max. unsigned values of 32).
        //////////////////////          If we ever decide to use this for Q6_0, we need the commented out version below
        return _mm256_madd_epi16(_mm256_set1_epi16(1), _mm256_add_epi16(sumi1, sumi2));
        //return _mm256_add_epi32(_mm256_madd_epi16(_mm256_set1_epi16(1), sumi1), _mm256_madd_epi16(_mm256_set1_epi16(1), sumi2));
        /////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
#endif
    };
    for (int ix = 0; ix < nrc_x; ix += 8) {
        const block_q8_1_r8 * iq8 = (const block_q8_1_r8 *)((const char *)vx + ix*bx);
        for (int i4 = 0; i4 < nb/4; ++i4) {
            {
                __m256 mx[4];
                for (int ib32 = 0; ib32 < 4; ++ib32) mx[ib32] = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)iq8[4*i4+ib32].d+1));
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto scales = _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)q8.y[iy][i4].d)), 16));
                    _mm_storeu_ps(d8 + 4*iy + 0, scales);
                    auto bsums4 = _mm_cvtepi32_ps(_mm_cvtepi16_epi32(_mm_loadl_epi64((const __m128i *)(q8.y[iy][i4].d+4))));
                    bsums4 = _mm_mul_ps(bsums4, scales);
                    auto bsums  = _mm256_set_m128(bsums4, bsums4);
                    acc[iy] = _mm256_fmadd_ps(mx[0], _mm256_shuffle_ps(bsums, bsums, 0x00), acc[iy]);
                    acc[iy] = _mm256_fmadd_ps(mx[1], _mm256_shuffle_ps(bsums, bsums, 0x55), acc[iy]);
                    acc[iy] = _mm256_fmadd_ps(mx[2], _mm256_shuffle_ps(bsums, bsums, 0xaa), acc[iy]);
                    acc[iy] = _mm256_fmadd_ps(mx[3], _mm256_shuffle_ps(bsums, bsums, 0xff), acc[iy]);
                }
            }
            for (int ib32 = 0; ib32 < 4; ++ib32) {
                auto scales = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)iq8[4*i4+ib32].d));
                __m256i sumi_first[nrc_y];
                for (int j = 0; j < 4; ++j) {
                    qx[j] = _mm256_loadu_si256((const __m256i *)iq8[4*i4+ib32].qs+j);
                }
                for (int iy = 0; iy < nrc_y; ++iy) {
                    sumi_first[iy] = dot(q8.y[iy][i4].qs+32*ib32);
                }
                for (int j = 0; j < 4; ++j) {
                    qx[j] = _mm256_loadu_si256((const __m256i *)iq8[4*i4+ib32].qs+4+j);
                }
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto sumi = _mm256_add_epi32(sumi_first[iy], dot(q8.y[iy][i4].qs+32*ib32+16));
                    auto d4d8 = _mm256_mul_ps(scales, _mm256_set1_ps(d8[4*iy+ib32]));
                    acc[iy] = _mm256_fmadd_ps(d4d8, _mm256_cvtepi32_ps(sumi), acc[iy]);
                }
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix, iy, acc[iy]);
            acc[iy] = _mm256_setzero_ps();
        }
    }
}
#endif

void iqk_convert_q80_q80_r8(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    static_assert(QK4_0 == QK8_0);
    GGML_ASSERT(n%QK4_0 == 0);
    GGML_ASSERT(nrc_x%8 == 0);

    const int nb = n/QK4_0;

    block_q8_0_r8 * y = (block_q8_0_r8 *)vy;

    const block_q8_0 * x8[8];

    uint32_t block[8];

    for (int ix = 0; ix < nrc_x; ix += 8) {

        for (int k = 0; k < 8; ++k) x8[k] = (const block_q8_0 *)((const char *)vx + (ix + k)*bx);

        for (int i = 0; i < nb; ++i) {
            for (int k = 0; k < 8; ++k) {
                y[i].d[k] = x8[k][i].d;
                _mm256_storeu_si256((__m256i *)block, _mm256_loadu_si256((const __m256i *)x8[k][i].qs));
                auto qs = (uint32_t *)y[i].qs;
                for (int l = 0; l < 4; ++l) {
                    qs[8*l + k +  0] = block[l + 0];
                    qs[8*l + k + 32] = block[l + 4];
                }
            }
        }
        y += nb;
    }
}


void iqk_convert_q40_r8_q80_r8(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    GGML_ASSERT(n%QK4_0 == 0);
    GGML_ASSERT(nrc_x%8 == 0);

    const int nb = n/QK4_0;

    block_q8_0_r8 * y = (block_q8_0_r8 *)vy;

    const auto m4 = _mm256_set1_epi8(0xf);
    const auto m8 = _mm256_set1_epi8(-8);

    for (int ix = 0; ix < nrc_x; ix += 8) {
        auto x = (const block_iq4_nl_r8 *)((const char *)vx + ix*bx);
        for (int i = 0; i < nb; ++i) {
            std::memcpy(y[i].d, x[i].d, 8*sizeof(ggml_half));
            for (int j = 0; j < 4; ++j) {
                auto bits = _mm256_loadu_si256((const __m256i *)x[i].qs + j);
                _mm256_storeu_si256((__m256i *)y[i].qs + j + 0,
                        _mm256_add_epi8(_mm256_and_si256(bits, m4), m8));
                _mm256_storeu_si256((__m256i *)y[i].qs + j + 4,
                        _mm256_add_epi8(_mm256_and_si256(_mm256_srli_epi16(bits, 4), m4), m8));
            }
        }
        y += nb;
    }
}

#ifdef HAVE_FANCY_SIMD
static void iqk_convert_q40_r8_q80_r16(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    GGML_ASSERT(n%QK4_0 == 0);
    GGML_ASSERT(nrc_x%16 == 0);

    const int nb = n/QK4_0;

    block_q8_0_r16 * y = (block_q8_0_r16 *)vy;

    const auto m4   = _mm256_set1_epi8(0xf);
    const auto m120 = _mm256_set1_epi8(120);

    for (int ix = 0; ix < nrc_x; ix += 16) {
        const block_iq4_nl_r8 * x8[2] = { (const block_iq4_nl_r8 *)((const char *)vx + (ix + 0)*bx),
                                          (const block_iq4_nl_r8 *)((const char *)vx + (ix + 8)*bx) };
        for (int i = 0; i < nb; ++i) {
            for (int h = 0; h < 2; ++h) {
                for (int k = 0; k < 8; ++k) y[i].d[8*h + k] = GGML_FP16_TO_FP32(x8[h][i].d[k]);
                for (int j = 0; j < 4; ++j) {
                    auto bits = _mm256_loadu_si256((const __m256i *)x8[h][i].qs + j);
                    _mm256_storeu_si256((__m256i *)y[i].qs + 2*j + h,
                            _mm256_add_epi8(_mm256_and_si256(bits, m4), m120));
                    _mm256_storeu_si256((__m256i *)y[i].qs + 2*(j + 4) + h,
                            _mm256_add_epi8(_mm256_and_si256(_mm256_srli_epi16(bits, 4), m4), m120));
                }
            }
        }
        y += nb;
    }
}
#endif

void iqk_convert_mxfp4_r8_q80_r8(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    GGML_ASSERT(n%QK_MXFP4 == 0);
    GGML_ASSERT(nrc_x%8 == 0);
    const int nb = n/QK_MXFP4;
    block_q8_0_r8 * y = (block_q8_0_r8 *)vy;
    const auto m4     = _mm256_set1_epi8(0xf);
    const auto values = load_mxfp4_values_256();
    for (int ix = 0; ix < nrc_x; ix += 8) {
        auto x = (const block_mxfp4_r8 *)((const char *)vx + ix*bx);
        for (int i = 0; i < nb; ++i) {
            for (int k = 0; k < 8; ++k) {
                y[i].d[k] = GGML_FP32_TO_FP16(GGML_E8M0_TO_FP32_HALF(x[i].e[k]));
            }
            for (int j = 0; j < 4; ++j) {
                auto v  = _mm256_loadu_si256((const __m256i *)x[i].qs + j);
                auto lo = _mm256_and_si256(v, m4);
                auto hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m4);
                _mm256_storeu_si256((__m256i *)y[i].qs + j + 0, _mm256_shuffle_epi8(values, lo));
                _mm256_storeu_si256((__m256i *)y[i].qs + j + 4, _mm256_shuffle_epi8(values, hi));
            }
        }
        y += nb;
    }
}

static const int kR4TgtLo[4] = {  0, 128,  32, 160 };
static const int kR4TgtHi[4] = { 64, 192,  96, 224 };

static inline __m256i r4_pair(const uint8_t * qsA, const uint8_t * qsB, int l) {
    return MM256_SET_M128I(_mm_loadu_si128((const __m128i *)(qsB + 16*l)),
                           _mm_loadu_si128((const __m128i *)(qsA + 16*l)));
}

void iqk_convert_iq4_nl_r4_q80_r8(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    GGML_ASSERT(n%QK4_NL == 0);
    GGML_ASSERT(nrc_x%8 == 0);
    const int nb = n/QK4_NL;
    block_q8_0_r8 * y = (block_q8_0_r8 *)vy;
    const auto m4     = _mm256_set1_epi8(0xf);
    const auto values = load_iq4k_values_256();
    for (int ix = 0; ix < nrc_x; ix += 8) {
        auto xA = (const block_iq4_nl_r4 *)((const char *)vx + (ix + 0)*bx);
        auto xB = (const block_iq4_nl_r4 *)((const char *)vx + (ix + 4)*bx);
        for (int i = 0; i < nb; ++i) {
            for (int k = 0; k < 4; ++k) { y[i].d[k] = xA[i].d[k]; y[i].d[k+4] = xB[i].d[k]; }
            for (int l = 0; l < 4; ++l) {
                auto v  = r4_pair(xA[i].qs, xB[i].qs, l);
                auto lo = _mm256_and_si256(v, m4);
                auto hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m4);
                _mm256_storeu_si256((__m256i *)(y[i].qs + kR4TgtLo[l]), _mm256_shuffle_epi8(values, lo));
                _mm256_storeu_si256((__m256i *)(y[i].qs + kR4TgtHi[l]), _mm256_shuffle_epi8(values, hi));
            }
        }
        y += nb;
    }
}

void iqk_convert_q5_0_r4_q80_r8(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    GGML_ASSERT(n%QK5_0 == 0);
    GGML_ASSERT(nrc_x%8 == 0);
    const int nb = n/QK5_0;
    block_q8_0_r8 * y = (block_q8_0_r8 *)vy;
    const auto m4  = _mm256_set1_epi8(0xf);
    const auto m1  = _mm256_set1_epi8(1);
    const auto m16 = _mm256_set1_epi8(-16);
    for (int ix = 0; ix < nrc_x; ix += 8) {
        auto xA = (const block_q5_0_r4 *)((const char *)vx + (ix + 0)*bx);
        auto xB = (const block_q5_0_r4 *)((const char *)vx + (ix + 4)*bx);
        for (int i = 0; i < nb; ++i) {
            for (int k = 0; k < 4; ++k) { y[i].d[k] = xA[i].d[k]; y[i].d[k+4] = xB[i].d[k]; }
            auto qh = MM256_SET_M128I(_mm_loadu_si128((const __m128i *)xB[i].qh),
                                      _mm_loadu_si128((const __m128i *)xA[i].qh));
            for (int l = 0; l < 4; ++l) {
                auto v  = r4_pair(xA[i].qs, xB[i].qs, l);
                auto bl = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, l),   m1), 4);
                auto bh = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, l+4), m1), 4);
                auto lo = _mm256_or_si256(_mm256_and_si256(v, m4), bl);
                auto hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(v, 4), m4), bh);
                _mm256_storeu_si256((__m256i *)(y[i].qs + kR4TgtLo[l]), _mm256_add_epi8(lo, m16));
                _mm256_storeu_si256((__m256i *)(y[i].qs + kR4TgtHi[l]), _mm256_add_epi8(hi, m16));
            }
        }
        y += nb;
    }
}

void iqk_convert_q6_0_r4_q80_r8(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    GGML_ASSERT(n%QK6_0 == 0);
    GGML_ASSERT(nrc_x%8 == 0);
    const int nb = n/QK6_0;
    block_q8_0_r8 * y = (block_q8_0_r8 *)vy;
    const auto m4  = _mm256_set1_epi8(0xf);
    const auto m3  = _mm256_set1_epi8(3);
    const auto m32 = _mm256_set1_epi8(-32);
    for (int ix = 0; ix < nrc_x; ix += 8) {
        auto xA = (const block_q6_0_r4 *)((const char *)vx + (ix + 0)*bx);
        auto xB = (const block_q6_0_r4 *)((const char *)vx + (ix + 4)*bx);
        for (int i = 0; i < nb; ++i) {
            for (int k = 0; k < 4; ++k) { y[i].d[k] = xA[i].d[k]; y[i].d[k+4] = xB[i].d[k]; }
            for (int l = 0; l < 4; ++l) {
                auto v  = r4_pair(xA[i].qs, xB[i].qs, l);
                auto qh = MM256_SET_M128I(_mm_loadu_si128((const __m128i *)(xB[i].qh + 16*(l%2))),
                                          _mm_loadu_si128((const __m128i *)(xA[i].qh + 16*(l%2))));
                int sl = 2*(l/2);
                auto bl = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, sl),   m3), 4);
                auto bh = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, sl+4), m3), 4);
                auto lo = _mm256_or_si256(_mm256_and_si256(v, m4), bl);
                auto hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(v, 4), m4), bh);
                _mm256_storeu_si256((__m256i *)(y[i].qs + kR4TgtLo[l]), _mm256_add_epi8(lo, m32));
                _mm256_storeu_si256((__m256i *)(y[i].qs + kR4TgtHi[l]), _mm256_add_epi8(hi, m32));
            }
        }
        y += nb;
    }
}

#ifdef HAVE_FANCY_SIMD
static void iqk_convert_mxfp4_r8_q80_r16(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    GGML_ASSERT(n%QK_MXFP4 == 0);
    GGML_ASSERT(nrc_x%16 == 0);
    const int nb = n/QK_MXFP4;
    block_q8_0_r16 * y = (block_q8_0_r16 *)vy;
    const auto m4     = _mm256_set1_epi8(0xf);
    const auto values = _mm256_xor_si256(load_mxfp4_values_256(), _mm256_set1_epi8(-128));
    for (int ix = 0; ix < nrc_x; ix += 16) {
        const block_mxfp4_r8 * x8[2] = { (const block_mxfp4_r8 *)((const char *)vx + (ix + 0)*bx),
                                         (const block_mxfp4_r8 *)((const char *)vx + (ix + 8)*bx) };
        for (int i = 0; i < nb; ++i) {
            for (int h = 0; h < 2; ++h) {
                for (int k = 0; k < 8; ++k) y[i].d[8*h + k] = GGML_E8M0_TO_FP32_HALF(x8[h][i].e[k]);
                for (int j = 0; j < 4; ++j) {
                    auto v  = _mm256_loadu_si256((const __m256i *)x8[h][i].qs + j);
                    auto lo = _mm256_and_si256(v, m4);
                    auto hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m4);
                    _mm256_storeu_si256((__m256i *)y[i].qs + 2*j + h,       _mm256_shuffle_epi8(values, lo));
                    _mm256_storeu_si256((__m256i *)y[i].qs + 2*(j + 4) + h, _mm256_shuffle_epi8(values, hi));
                }
            }
        }
        y += nb;
    }
}

static void iqk_convert_iq4_nl_r4_q80_r16(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    GGML_ASSERT(n%QK4_NL == 0);
    GGML_ASSERT(nrc_x%16 == 0);
    const int nb = n/QK4_NL;
    block_q8_0_r16 * y = (block_q8_0_r16 *)vy;
    const auto m4     = _mm256_set1_epi8(0xf);
    const auto values = _mm256_xor_si256(load_iq4k_values_256(), _mm256_set1_epi8(-128));
    for (int ix = 0; ix < nrc_x; ix += 16) {
        for (int h = 0; h < 2; ++h) {
            auto xA = (const block_iq4_nl_r4 *)((const char *)vx + (ix + 8*h + 0)*bx);
            auto xB = (const block_iq4_nl_r4 *)((const char *)vx + (ix + 8*h + 4)*bx);
            for (int i = 0; i < nb; ++i) {
                for (int k = 0; k < 4; ++k) {
                    y[i].d[8*h + k + 0] = GGML_FP16_TO_FP32(xA[i].d[k]);
                    y[i].d[8*h + k + 4] = GGML_FP16_TO_FP32(xB[i].d[k]);
                }
                for (int l = 0; l < 4; ++l) {
                    auto v  = r4_pair(xA[i].qs, xB[i].qs, l);
                    auto lo = _mm256_and_si256(v, m4);
                    auto hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m4);
                    _mm256_storeu_si256((__m256i *)(y[i].qs + 2*kR4TgtLo[l] + 32*h), _mm256_shuffle_epi8(values, lo));
                    _mm256_storeu_si256((__m256i *)(y[i].qs + 2*kR4TgtHi[l] + 32*h), _mm256_shuffle_epi8(values, hi));
                }
            }
        }
        y += nb;
    }
}

static void iqk_convert_q5_0_r4_q80_r16(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    GGML_ASSERT(n%QK5_0 == 0);
    GGML_ASSERT(nrc_x%16 == 0);
    const int nb = n/QK5_0;
    block_q8_0_r16 * y = (block_q8_0_r16 *)vy;
    const auto m4   = _mm256_set1_epi8(0xf);
    const auto m1   = _mm256_set1_epi8(1);
    const auto m112 = _mm256_set1_epi8(112);
    for (int ix = 0; ix < nrc_x; ix += 16) {
        for (int h = 0; h < 2; ++h) {
            auto xA = (const block_q5_0_r4 *)((const char *)vx + (ix + 8*h + 0)*bx);
            auto xB = (const block_q5_0_r4 *)((const char *)vx + (ix + 8*h + 4)*bx);
            for (int i = 0; i < nb; ++i) {
                for (int k = 0; k < 4; ++k) {
                    y[i].d[8*h + k + 0] = GGML_FP16_TO_FP32(xA[i].d[k]);
                    y[i].d[8*h + k + 4] = GGML_FP16_TO_FP32(xB[i].d[k]);
                }
                auto qh = MM256_SET_M128I(_mm_loadu_si128((const __m128i *)xB[i].qh),
                                          _mm_loadu_si128((const __m128i *)xA[i].qh));
                for (int l = 0; l < 4; ++l) {
                    auto v  = r4_pair(xA[i].qs, xB[i].qs, l);
                    auto bl = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, l),   m1), 4);
                    auto bh = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, l+4), m1), 4);
                    auto lo = _mm256_or_si256(_mm256_and_si256(v, m4), bl);
                    auto hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(v, 4), m4), bh);
                    _mm256_storeu_si256((__m256i *)(y[i].qs + 2*kR4TgtLo[l] + 32*h), _mm256_add_epi8(lo, m112));
                    _mm256_storeu_si256((__m256i *)(y[i].qs + 2*kR4TgtHi[l] + 32*h), _mm256_add_epi8(hi, m112));
                }
            }
        }
        y += nb;
    }
}

static void iqk_convert_q6_0_r4_q80_r16(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    GGML_ASSERT(n%QK6_0 == 0);
    GGML_ASSERT(nrc_x%16 == 0);
    const int nb = n/QK6_0;
    block_q8_0_r16 * y = (block_q8_0_r16 *)vy;
    const auto m4  = _mm256_set1_epi8(0xf);
    const auto m3  = _mm256_set1_epi8(3);
    const auto m96 = _mm256_set1_epi8(96);
    for (int ix = 0; ix < nrc_x; ix += 16) {
        for (int h = 0; h < 2; ++h) {
            auto xA = (const block_q6_0_r4 *)((const char *)vx + (ix + 8*h + 0)*bx);
            auto xB = (const block_q6_0_r4 *)((const char *)vx + (ix + 8*h + 4)*bx);
            for (int i = 0; i < nb; ++i) {
                for (int k = 0; k < 4; ++k) {
                    y[i].d[8*h + k + 0] = GGML_FP16_TO_FP32(xA[i].d[k]);
                    y[i].d[8*h + k + 4] = GGML_FP16_TO_FP32(xB[i].d[k]);
                }
                for (int l = 0; l < 4; ++l) {
                    auto v  = r4_pair(xA[i].qs, xB[i].qs, l);
                    auto qh = MM256_SET_M128I(_mm_loadu_si128((const __m128i *)(xB[i].qh + 16*(l%2))),
                                              _mm_loadu_si128((const __m128i *)(xA[i].qh + 16*(l%2))));
                    int sl = 2*(l/2);
                    auto bl = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, sl),   m3), 4);
                    auto bh = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, sl+4), m3), 4);
                    auto lo = _mm256_or_si256(_mm256_and_si256(v, m4), bl);
                    auto hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(v, 4), m4), bh);
                    _mm256_storeu_si256((__m256i *)(y[i].qs + 2*kR4TgtLo[l] + 32*h), _mm256_add_epi8(lo, m96));
                    _mm256_storeu_si256((__m256i *)(y[i].qs + 2*kR4TgtHi[l] + 32*h), _mm256_add_epi8(hi, m96));
                }
            }
        }
        y += nb;
    }
}
#endif

template <typename Block, typename Dequantizer>
void iqk_convert_qX_q80_r8(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    GGML_ASSERT(n%QK4_0 == 0);
    GGML_ASSERT(nrc_x%8 == 0);

    const int nb = n/QK8_0;

    block_q8_0_r8 * y = (block_q8_0_r8 *)vy;

    const Block * x8[8];

    uint32_t block[8];

    Dequantizer deq;

    for (int ix = 0; ix < nrc_x; ix += 8) {

        for (int k = 0; k < 8; ++k) x8[k] = (const Block *)((const char *)vx + (ix + k)*bx);

        for (int i = 0; i < nb; ++i) {
            for (int k = 0; k < 8; ++k) {
                if constexpr (std::is_same_v<Dequantizer, MXFP40_Dequantizer>) {
                    y[i].d[k] = GGML_FP32_TO_FP16(GGML_E8M0_TO_FP32_HALF(x8[k][i].e));
                } else {
                    y[i].d[k] = x8[k][i].d;
                }
                _mm256_storeu_si256((__m256i *)block, deq.dequant(x8[k] + i));
                auto qs = (uint32_t *)y[i].qs;
                for (int l = 0; l < 4; ++l) {
                    qs[8*l + k +  0] = block[l + 0];
                    qs[8*l + k + 32] = block[l + 4];
                }
            }
        }
        y += nb;
    }
}

#ifdef HAVE_FANCY_SIMD
template <typename Block, typename Dequantizer>
static void iqk_convert_qX_q80_r16(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    GGML_ASSERT(n%QK8_0 == 0);
    GGML_ASSERT(nrc_x%16 == 0);

    const int nb = n/QK8_0;

    block_q8_0_r16 * y = (block_q8_0_r16 *)vy;

    const Block * x16[16];

    uint32_t block[8];

    Dequantizer deq;

    for (int ix = 0; ix < nrc_x; ix += 16) {

        for (int k = 0; k < 16; ++k) x16[k] = (const Block *)((const char *)vx + (ix + k)*bx);

        for (int i = 0; i < nb; ++i) {
            auto qs = (uint32_t *)y[i].qs;
            for (int k = 0; k < 16; ++k) {
                if constexpr (std::is_same_v<Dequantizer, MXFP40_Dequantizer>) {
                    y[i].d[k] = GGML_E8M0_TO_FP32_HALF(x16[k][i].e);
                } else {
                    y[i].d[k] = GGML_FP16_TO_FP32(x16[k][i].d);
                }
                _mm256_storeu_si256((__m256i *)block, _mm256_xor_si256(deq.dequant(x16[k] + i), _mm256_set1_epi8(-128)));
                for (int l = 0; l < 8; ++l) qs[16*l + k] = block[l];
            }
        }
        y += nb;
    }
}
#endif

template <int nr>
void iqk_convert_nvfp4_ks_q80_rX(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    using block_q8_0_r = std::conditional_t<nr == 16, block_q8_0_r16, block_q8_0_r8>;

    const int nb = n/QK_NVFP4;

    block_q8_0_r * y = (block_q8_0_r *)vy;

    const block_nvfp4 * xr[nr];
    float d[nr];

    NVFP4_Dequantizer deq;

    __m256i  v[2];
    uint32_t block[8];
    float    s[4];
    float    c[nr][4];
    float    dq[nr][2];

    for (int ix = 0; ix < nrc_x; ix += nr) {
        for (int k = 0; k < nr; ++k) {
            const float * dptr = (const float *)((const char *)vx + (ix + k)*bx);
            d[k]  = 128*dptr[0];
            xr[k] = (const block_nvfp4 *)(dptr + 1);
        }
        for (int ib = 0; ib < nb; ++ib) {
            for (int k = 0; k < nr; ++k) {
                _mm_storeu_ps(s, deq.scales(xr[k][ib]));
                uint32_t amax = deq.amax(xr[k][ib]);
                for (int j = 0; j < 2; ++j) {
                    dq[k][j] = d[k]*nvfp4_requant_scale(xr[k][ib].d + 2*j, s[2*j+0], s[2*j+1],
                            kvalues_mxfp4[(amax >> 16*j) & 0xff], kvalues_mxfp4[(amax >> (16*j+8)) & 0xff], c[k] + 2*j);
                }
            }
            for (int k = 0; k < nr; ++k) {
                deq.dequant(xr[k][ib], v);
                for (int j = 0; j < 2; ++j) {
                    auto q  = deq.requant(v[j], c[k] + 2*j);
                    auto qs = (uint32_t *)y[2*ib+j].qs;
                    if constexpr (nr == 16) {
                        y[2*ib+j].d[k] = dq[k][j];
                        _mm256_storeu_si256((__m256i *)block, _mm256_xor_si256(q, _mm256_set1_epi8(-128)));
                        for (int l = 0; l < 8; ++l) qs[16*l + k] = block[l];
                    } else {
                        y[2*ib+j].d[k] = GGML_FP32_TO_FP16(dq[k][j]);
                        _mm256_storeu_si256((__m256i *)block, q);
                        for (int l = 0; l < 4; ++l) {
                            qs[8*l + k +  0] = block[l + 0];
                            qs[8*l + k + 32] = block[l + 4];
                        }
                    }
                }
            }
        }
        y += 2*nb;
    }
}

template <typename Block, typename Dequantizer>
void iqk_convert_qX_1_q8_1_r8(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    GGML_ASSERT(n%QK8_0 == 0);
    GGML_ASSERT(nrc_x%8 == 0);

    int nb = n/QK8_0;

    const Block * x8[8];

    block_q8_1_r8 * y = (block_q8_1_r8 *)vy;

    uint32_t block[8];
    struct Empty {};
    using Temp = std::conditional_t<std::is_same_v<Block, block_mxfp4>, float[8], Empty>;
    Temp tmp_d;
    //[[maybe_unused]] float tmp_d[8];

    Dequantizer deq;

    for (int ix = 0; ix < nrc_x; ix += 8) {
        for (int k = 0; k < 8; ++k) x8[k] = (const Block *)((const char *)vx + (ix + k)*bx);
        for (int i = 0; i < nb; ++i) {
            for (int k = 0; k < 8; ++k) {
                if constexpr (std::is_same_v<Block, block_mxfp4>) {
                    tmp_d[k] = GGML_E8M0_TO_FP32_HALF(x8[k][i].e);
                } else {
                    y[i].d[k+0] = x8[k][i].d;
                    y[i].d[k+8] = x8[k][i].m;
                }
                _mm256_storeu_si256((__m256i *)block, deq.dequant(x8[k]+i));
                auto qs = (uint32_t *)y[i].qs;
                for (int l = 0; l < 4; ++l) {
                    qs[8*l + k +  0] = block[l + 0];
                    qs[8*l + k + 32] = block[l + 4];
                }
            }
            if constexpr (std::is_same_v<Block, block_mxfp4>) {
                auto d = _mm256_loadu_ps(tmp_d);
                auto m = _mm256_mul_ps(d, _mm256_set1_ps(-12.0f));
                _mm_storeu_si128((__m128i *)y[i].d + 0, _mm256_cvtps_ph(d, _MM_FROUND_TO_NEAREST_INT));
                _mm_storeu_si128((__m128i *)y[i].d + 1, _mm256_cvtps_ph(m, _MM_FROUND_TO_NEAREST_INT));
            }
        }
        y += nb;
    }
}

// ========================================= iq3ks_r16
//
template <int nrc_y>
static void mul_mat_iq3ks_r16_q8_0_x4_scalar(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%16 == 0);
    GGML_ASSERT(n%32 == 0);
    Q8<nrc_y, block_q8_0_x4> q8(info);
    const int nbl = n/32;
    for (int ix = 0; ix < nrc_x; ix += 16) {
        const float * dptr = (const float *)((const char *)vx + ix*bx);
        const block_iq3_ks_r16 * blocks = (const block_iq3_ks_r16 *)(dptr + 16);
        float acc[16][nrc_y];
        for (int k = 0; k < 16; ++k)
            for (int iy = 0; iy < nrc_y; ++iy) acc[k][iy] = 0.f;
        for (int ib = 0; ib < nbl; ++ib) {
            const block_iq3_ks_r16 * b = blocks + ib;
            for (int iy = 0; iy < nrc_y; ++iy) {
                const block_q8_0_x4 * y4 = (const block_q8_0_x4 *)q8.y[iy] + ib/4;
                const int g = ib & 3;
                const int8_t * qy8 = y4->qs + 32*g;
                const float yd = GGML_FP16_TO_FP32(y4->d[g]);
                for (int k = 0; k < 16; ++k) {
                    const int ul = ((b->scales[k & 7] >> (4*(k >> 3))) & 0xf) | (((b->extra >> k) & 1) << 4);
                    const float dl = dptr[k] * (ul - 16);
                    const int8_t * values = iq3nl_values + (((b->extra >> (16 + k)) & 1) << 3);
                    int sumi = 0;
                    for (int c = 0; c < 32; ++c) {
                        const int byte = k*4 + (c & 3) + (c >= 16 ? 64 : 0);
                        const int pair = (c >> 2) & 3;
                        const int qhbyte = k*4 + (c & 3);
                        const int idx = ((b->qs[byte] >> (2*pair)) & 3) | (((b->qh[qhbyte] >> (c >> 2)) & 1) << 2);
                        sumi += (int)values[idx] * (int)qy8[c];
                    }
                    acc[k][iy] += dl * yd * (float)sumi;
                }
            }
        }
        for (int k = 0; k < 16; ++k)
            for (int iy = 0; iy < nrc_y; ++iy)
                info.store(ix + k, iy, acc[k][iy]);
    }
}

#ifdef __AVX2__
template <int nrc_y>
static void mul_mat_iq3ks_r16_q8_0_x4_avx2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%16 == 0);
    GGML_ASSERT(n%32 == 0);
    Q8<nrc_y, block_q8_0_x4> q8(info);
    const int nbl = n/32;
    const int nb4 = nbl/4;

    const __m256i values = MM256_SET1_M128I(_mm_loadu_si128((const __m128i *)iq3nl_values));
    const __m256i m1i  = _mm256_set1_epi16(1);
    const __m256i m3   = _mm256_set1_epi32(0x03030303);
    const __m256i m4h  = _mm256_set1_epi32(0x04040404);
    const __m256i one  = _mm256_set1_epi32(1);
    const __m256i sixteen = _mm256_set1_epi32(16);
    const __m256i pgmask  = _mm256_set1_epi32(0x08080808);
    // extra bit positions per row (low/high 8 rows): scale bit4 and page
    const __m256i cnt_s0 = _mm256_set_epi32(7,6,5,4, 3,2,1,0);
    const __m256i cnt_s1 = _mm256_set_epi32(15,14,13,12, 11,10,9,8);
    const __m256i cnt_p0 = _mm256_set_epi32(23,22,21,20, 19,18,17,16);
    const __m256i cnt_p1 = _mm256_set_epi32(31,30,29,28, 27,26,25,24);

    float d8[4*nrc_y];
    for (int ix = 0; ix < nrc_x; ix += 16) {
        const float * dptr = (const float *)((const char *)vx + ix*bx);
        auto iq3 = (const block_iq3_ks_r16 *)(dptr + 16);
        for (int half = 0; half < 2; ++half) {
            __m256 acc[nrc_y];
            for (int iy = 0; iy < nrc_y; ++iy) acc[iy] = _mm256_setzero_ps();
            const float * dh = dptr + 8*half;
            for (int ib4 = 0; ib4 < nb4; ++ib4) {
                for (int iy = 0; iy < nrc_y; ++iy) {
                    _mm_storeu_ps(d8 + 4*iy, _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)q8.y[iy][ib4].d)));
                }
                for (int k = 0; k < 4; ++k) {
                    const int ib = 4*ib4 + k;
                    uint32_t extra = iq3[ib].extra;
                    const __m128i sc = _mm_loadl_epi64((const __m128i *)iq3[ib].scales);
                    const __m128i nib = half == 0 ? _mm_and_si128(sc, _mm_set1_epi8(0x0f))
                                                  : _mm_and_si128(_mm_srli_epi16(sc, 4), _mm_set1_epi8(0x0f));
                    const __m256i e   = _mm256_set1_epi32((int)extra);
                    const __m256i ul  = _mm256_or_si256(_mm256_cvtepu8_epi32(nib),
                        _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(e, half == 0 ? cnt_s0 : cnt_s1), one), 4));
                    const __m256i pg  = _mm256_and_si256(
                        _mm256_sub_epi32(_mm256_setzero_si256(),
                            _mm256_and_si256(_mm256_srlv_epi32(e, half == 0 ? cnt_p0 : cnt_p1), one)), pgmask);
                    const __m256 dl = _mm256_mul_ps(_mm256_loadu_ps(dh),
                        _mm256_cvtepi32_ps(_mm256_sub_epi32(ul, sixteen)));

                    const __m256i qA = _mm256_loadu_si256((const __m256i *)(iq3[ib].qs + 32*half));
                    const __m256i qB = _mm256_loadu_si256((const __m256i *)(iq3[ib].qs + 32*half + 64));
                    const __m256i hA = _mm256_loadu_si256((const __m256i *)(iq3[ib].qh + 32*half));
                    const __m256i hA4 = _mm256_slli_epi32(hA, 2);
                    const __m256i hB4 = _mm256_slli_epi32(_mm256_srli_epi32(hA, 4), 2);

                    __m256i vA[4], vB[4];
                    for (int p = 0; p < 4; ++p) {
                        const __m256i iA = _mm256_or_si256(pg, _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi32(qA, 2*p), m3),
                            _mm256_and_si256(_mm256_srli_epi32(hA4, p), m4h)));
                        const __m256i iB = _mm256_or_si256(pg, _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi32(qB, 2*p), m3),
                            _mm256_and_si256(_mm256_srli_epi32(hB4, p), m4h)));
                        vA[p] = _mm256_shuffle_epi8(values, iA);
                        vB[p] = _mm256_shuffle_epi8(values, iB);
                    }
                    for (int iy = 0; iy < nrc_y; ++iy) {
                        const int8_t * yqs = q8.y[iy][ib4].qs + 32*k;
                        const float yd = d8[4*iy + k];
                        __m256i sum = _mm256_setzero_si256();
                        for (int p = 0; p < 4; ++p) {
                            const __m256i yS = _mm256_set1_epi32(*(const int32_t *)(yqs + 4*p));
                            const __m256i yT = _mm256_set1_epi32(*(const int32_t *)(yqs + 16 + 4*p));
                            const __m256i yUA = _mm256_abs_epi8(yS);
                            const __m256i yUB = _mm256_abs_epi8(yT);
                            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(m1i,
                                _mm256_add_epi16(_mm256_maddubs_epi16(yUA, _mm256_sign_epi8(vA[p], yS)),
                                                 _mm256_maddubs_epi16(yUB, _mm256_sign_epi8(vB[p], yT)))));
                        }
                        acc[iy] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum), _mm256_mul_ps(dl, _mm256_set1_ps(yd)), acc[iy]);
                    }
                }
            }
            // tail: nbl % 4 != 0 (n % 128 != 0)
            for (int ib = 4*nb4; ib < nbl; ++ib) {
                //const uint8_t * blk = band + 64 + (size_t)ib*204;
                uint32_t extra = iq3[ib].extra;
                const __m128i sc = _mm_loadl_epi64((const __m128i *)iq3[ib].scales);
                const __m128i nib = half == 0 ? _mm_and_si128(sc, _mm_set1_epi8(0x0f))
                                              : _mm_and_si128(_mm_srli_epi16(sc, 4), _mm_set1_epi8(0x0f));
                const __m256i e   = _mm256_set1_epi32((int)extra);
                const __m256i ul  = _mm256_or_si256(_mm256_cvtepu8_epi32(nib),
                    _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(e, half == 0 ? cnt_s0 : cnt_s1), one), 4));
                const __m256i pg  = _mm256_and_si256(
                    _mm256_sub_epi32(_mm256_setzero_si256(),
                        _mm256_and_si256(_mm256_srlv_epi32(e, half == 0 ? cnt_p0 : cnt_p1), one)), pgmask);
                const __m256 dl = _mm256_mul_ps(_mm256_loadu_ps(dh),
                    _mm256_cvtepi32_ps(_mm256_sub_epi32(ul, sixteen)));

                const __m256i qA = _mm256_loadu_si256((const __m256i *)(iq3[ib].qs + 32*half));
                const __m256i qB = _mm256_loadu_si256((const __m256i *)(iq3[ib].qs + 32*half + 64));
                const __m256i hA = _mm256_loadu_si256((const __m256i *)(iq3[ib].qh + 32*half));
                const __m256i hA4 = _mm256_slli_epi32(hA, 2);
                const __m256i hB4 = _mm256_slli_epi32(_mm256_srli_epi32(hA, 4), 2);

                __m256i vA[4], vB[4];
                for (int p = 0; p < 4; ++p) {
                    const __m256i iA = _mm256_or_si256(pg, _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi32(qA, 2*p), m3),
                        _mm256_and_si256(_mm256_srli_epi32(hA4, p), m4h)));
                    const __m256i iB = _mm256_or_si256(pg, _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi32(qB, 2*p), m3),
                        _mm256_and_si256(_mm256_srli_epi32(hB4, p), m4h)));
                    vA[p] = _mm256_shuffle_epi8(values, iA);
                    vB[p] = _mm256_shuffle_epi8(values, iB);
                }
                for (int iy = 0; iy < nrc_y; ++iy) {
                    const block_q8_0 * y = (const block_q8_0 *)q8.y[iy];
                    const int8_t * yqs = y[ib].qs;
                    const float yd = GGML_FP16_TO_FP32(y[ib].d);
                    __m256i sum = _mm256_setzero_si256();
                    for (int p = 0; p < 4; ++p) {
                        const __m256i yS = _mm256_set1_epi32(*(const int32_t *)(yqs + 4*p));
                        const __m256i yT = _mm256_set1_epi32(*(const int32_t *)(yqs + 16 + 4*p));
                        const __m256i yUA = _mm256_abs_epi8(yS);
                        const __m256i yUB = _mm256_abs_epi8(yT);
                        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(m1i,
                            _mm256_add_epi16(_mm256_maddubs_epi16(yUA, _mm256_sign_epi8(vA[p], yS)),
                                             _mm256_maddubs_epi16(yUB, _mm256_sign_epi8(vB[p], yT)))));
                    }
                    acc[iy] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum), _mm256_mul_ps(dl, _mm256_set1_ps(yd)), acc[iy]);
                }
            }
            for (int iy = 0; iy < nrc_y; ++iy) info.store(ix + 8*half, iy, acc[iy]);
        }
    }
}
#endif

#ifdef HAVE_FANCY_SIMD
template <int nrc_y>
static void mul_mat_iq3ks_r16_q8_2_x4_avx512(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%16 == 0);
    GGML_ASSERT(n%32 == 0);
    Q8<nrc_y, block_q8_2_x4> q8(info);
    const int nbl = n/32;

    const __m512i values = _mm512_add_epi8(_mm512_set1_epi8(64), _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)iq3nl_values)));
    const __m512i m3   = _mm512_set1_epi32(0x03030303);
    const __m512i m4   = _mm512_set1_epi32(0x04040404);

    __m512 acc[2*nrc_y] = {};
    __m512i qx[8];

    float d8[8*nrc_y];

    auto prepare = [&m3, &m4, &values, &qx] (const block_iq3_ks_r16 & iq3, __m512 vd, __m512 & scales, __m512 & mins, const int8_t * y) {
        auto e16 = (const __mmask16 *)&iq3.extra;
        auto scl8 = _mm_loadl_epi64((const __m128i *)iq3.scales);
        scl8 = _mm_and_si128(_mm_unpacklo_epi64(scl8, _mm_srli_epi16(scl8, 4)), _mm_set1_epi8(0xf));
        auto sci32 = _mm512_cvtepu8_epi32(scl8);
        sci32 = _mm512_mask_add_epi32(sci32, e16[0], sci32, _mm512_set1_epi32(16));
        sci32 = _mm512_sub_epi32(sci32, _mm512_set1_epi32(16));
        scales      = _mm512_mul_ps(vd, _mm512_cvtepi32_ps(sci32));
        auto imins  = _mm512_set1_epi32(-64);
        imins       = _mm512_mask_add_epi32(imins, e16[1], imins, _mm512_set1_epi32(4));
        mins        = _mm512_mul_ps(scales, _mm512_cvtepi32_ps(imins));
        auto lbits1 = _mm512_loadu_si512((const __m512i *)iq3.qs + 0);
        auto lbits2 = _mm512_loadu_si512((const __m512i *)iq3.qs + 1);
        auto hbits  = _mm512_loadu_si512((const __m512i *)iq3.qh);
        auto sumi1 = _mm512_setzero_si512();
        auto sumi2 = _mm512_setzero_si512();
        qx[0] = _mm512_shuffle_epi8(values, _mm512_or_si512(_mm512_and_si512(_mm512_slli_epi16(lbits1, 0), m3), _mm512_and_si512(_mm512_slli_epi16(hbits, 2), m4)));
        qx[1] = _mm512_shuffle_epi8(values, _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(lbits1, 2), m3), _mm512_and_si512(_mm512_slli_epi16(hbits, 1), m4)));
        sumi1 = _mm512_dpbusd_epi32(sumi1, qx[0], _mm512_set1_epi32(*(const int32_t *)(y +  0)));
        sumi2 = _mm512_dpbusd_epi32(sumi2, qx[1], _mm512_set1_epi32(*(const int32_t *)(y +  4)));
        qx[2] = _mm512_shuffle_epi8(values, _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(lbits1, 4), m3), _mm512_and_si512(_mm512_slli_epi16(hbits, 0), m4)));
        qx[3] = _mm512_shuffle_epi8(values, _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(lbits1, 6), m3), _mm512_and_si512(_mm512_srli_epi16(hbits, 1), m4)));
        sumi1 = _mm512_dpbusd_epi32(sumi1, qx[2], _mm512_set1_epi32(*(const int32_t *)(y +  8)));
        sumi2 = _mm512_dpbusd_epi32(sumi2, qx[3], _mm512_set1_epi32(*(const int32_t *)(y + 12)));
        qx[4] = _mm512_shuffle_epi8(values, _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(lbits2, 0), m3), _mm512_and_si512(_mm512_srli_epi16(hbits, 2), m4)));
        qx[5] = _mm512_shuffle_epi8(values, _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(lbits2, 2), m3), _mm512_and_si512(_mm512_srli_epi16(hbits, 3), m4)));
        sumi1 = _mm512_dpbusd_epi32(sumi1, qx[4], _mm512_set1_epi32(*(const int32_t *)(y + 16)));
        sumi2 = _mm512_dpbusd_epi32(sumi2, qx[5], _mm512_set1_epi32(*(const int32_t *)(y + 20)));
        qx[6] = _mm512_shuffle_epi8(values, _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(lbits2, 4), m3), _mm512_and_si512(_mm512_srli_epi16(hbits, 4), m4)));
        qx[7] = _mm512_shuffle_epi8(values, _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(lbits2, 6), m3), _mm512_and_si512(_mm512_srli_epi16(hbits, 5), m4)));
        sumi1 = _mm512_dpbusd_epi32(sumi1, qx[6], _mm512_set1_epi32(*(const int32_t *)(y + 24)));
        sumi2 = _mm512_dpbusd_epi32(sumi2, qx[7], _mm512_set1_epi32(*(const int32_t *)(y + 28)));
        return _mm512_add_epi32(sumi1, sumi2);
    };

    for (int ix = 0; ix < nrc_x; ix += 16) {
        const float   * dptr = (const float *)((const char *)vx + ix*bx);
        auto vd = _mm512_loadu_ps(dptr);
        auto iq3 = (const block_iq3_ks_r16 *)(dptr + 16);
        for (int ib4 = 0; ib4 < nbl/4; ++ib4) {
            for (int iy = 0; iy < nrc_y; ++iy) {
                _mm256_storeu_ps(d8+8*iy, convert_scales((const uint16_t *)q8.y[iy][ib4].d));
            }
            for (int k = 0; k < 4; ++k) {
                int ib = 4*ib4 + k;
                __m512 scales, mins;
                auto sumi = prepare(iq3[ib], vd, scales, mins, q8.y[0][ib4].qs+32*k);
                auto dy = _mm512_set1_ps(d8[k]);
                acc[0] = _mm512_fmadd_ps(_mm512_mul_ps(scales, dy), _mm512_cvtepi32_ps(sumi), acc[0]);
                acc[1] = _mm512_fmadd_ps(mins, _mm512_set1_ps(d8[k+4]), acc[1]);
                for (int iy = 1; iy < nrc_y; ++iy) {
                    auto sumi = qx_r8_q8_dot_product(qx, q8.y[iy][ib4].qs+32*k);
                    auto dy = _mm512_set1_ps(d8[8*iy+k]);
                    acc[2*iy+0] = _mm512_fmadd_ps(_mm512_mul_ps(scales, dy), _mm512_cvtepi32_ps(sumi), acc[2*iy+0]);
                    acc[2*iy+1] = _mm512_fmadd_ps(mins, _mm512_set1_ps(d8[8*iy+k+4]), acc[2*iy+1]);
                }
            }
        }
        for (int ib = 4*(nbl/4); ib < nbl; ++ib) {
            __m512 scales, mins;
            auto yb = (const block_q8_2 *)q8.y[0];
            auto sumi = prepare(iq3[ib], vd, scales, mins, yb[ib].qs);
            float d = GGML_BF16_TO_FP32(ggml_bf16_t{yb[ib].d});
            auto dy = _mm512_set1_ps(d);
            acc[0] = _mm512_fmadd_ps(_mm512_mul_ps(scales, dy), _mm512_cvtepi32_ps(sumi), acc[0]);
            int16_t m = *(const int16_t *)&yb[ib].s;
            acc[1] = _mm512_fmadd_ps(mins, _mm512_set1_ps(d*m), acc[1]);
            for (int iy = 1; iy < nrc_y; ++iy) {
                yb = (const block_q8_2 *)q8.y[iy];
                auto sumi = qx_r8_q8_dot_product(qx, yb[ib].qs);
                float d = GGML_BF16_TO_FP32(ggml_bf16_t{yb[ib].d});
                auto dy = _mm512_set1_ps(d);
                acc[2*iy+0] = _mm512_fmadd_ps(_mm512_mul_ps(scales, dy), _mm512_cvtepi32_ps(sumi), acc[2*iy+0]);
                int16_t m = *(const int16_t *)&yb[ib].s;
                acc[2*iy+1] = _mm512_fmadd_ps(mins, _mm512_set1_ps(d*m), acc[2*iy+1]);
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix, iy, _mm512_add_ps(acc[2*iy], acc[2*iy+1]));
            acc[2*iy] = acc[2*iy+1] = _mm512_setzero_ps();
        }
    }
}
#endif

// dispatcher: AVX512 when available, AVX2 next, portable scalar otherwise.
template <int nrc_y>
static void mul_mat_iq3ks_r16_q8_0_x4(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
#ifdef HAVE_FANCY_SIMD
    mul_mat_iq3ks_r16_q8_2_x4_avx512<nrc_y>(n, vx, bx, info, nrc_x);
#elif defined(__AVX2__)
    mul_mat_iq3ks_r16_q8_0_x4_avx2<nrc_y>(n, vx, bx, info, nrc_x);
#else
    mul_mat_iq3ks_r16_q8_0_x4_scalar<nrc_y>(n, vx, bx, info, nrc_x);
#endif
}

template <int nrc_y>
static void mul_mat_q2_0_q8_2_x4(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    Q8<nrc_y, block_q8_2_x4> q8(info);
    const int nb = n/64;

    const __m256i mask   = _mm256_set1_epi8(0x3);
    const __m256i m1     = _mm256_set1_epi16(1);

    __m256i qx[4];

    float d8[8*nrc_y];
    //float extra[nrc_y];

    __m256 acc[nrc_y] = {};

    for (int ix = 0; ix < nrc_x; ++ix) {
        auto q2 = (const block_q2_0 *)((const char *)vx + ix*bx);
        for (int ib = 0; ib < nb/2; ++ib) {
            for (int iy = 0; iy < nrc_y; ++iy) {
                _mm256_storeu_ps(d8+8*iy, convert_scales((const uint16_t *)q8.y[iy][ib].d));
            }
            float dx1 = GGML_FP16_TO_FP32(q2[2*ib+0].d);
            float dx2 = GGML_FP16_TO_FP32(q2[2*ib+1].d);
            auto aux  = _mm_setr_ps(dx1, dx1, dx2, dx2);
            auto vd   = _mm256_set_m128(aux, aux);
            auto bits1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(q2[2*ib+0].qs+0)));
            auto bits2 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(q2[2*ib+0].qs+8)));
            qx[0] = _mm256_and_si256(_mm256_or_si256(_mm256_or_si256(bits1, _mm256_slli_epi32(bits1, 6)),
                                     _mm256_or_si256(_mm256_slli_epi32(bits1, 12), _mm256_slli_epi32(bits1, 18))), mask);
            qx[1] = _mm256_and_si256(_mm256_or_si256(_mm256_or_si256(bits2, _mm256_slli_epi32(bits2, 6)),
                                     _mm256_or_si256(_mm256_slli_epi32(bits2, 12), _mm256_slli_epi32(bits2, 18))), mask);
            bits1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(q2[2*ib+1].qs+0)));
            bits2 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(q2[2*ib+1].qs+8)));
            qx[2] = _mm256_and_si256(_mm256_or_si256(_mm256_or_si256(bits1, _mm256_slli_epi32(bits1, 6)),
                                     _mm256_or_si256(_mm256_slli_epi32(bits1, 12), _mm256_slli_epi32(bits1, 18))), mask);
            qx[3] = _mm256_and_si256(_mm256_or_si256(_mm256_or_si256(bits2, _mm256_slli_epi32(bits2, 6)),
                                     _mm256_or_si256(_mm256_slli_epi32(bits2, 12), _mm256_slli_epi32(bits2, 18))), mask);
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto yd = _mm_loadu_ps(d8 + 8*iy);
                auto ys = _mm_loadu_ps(d8 + 8*iy + 4);
                auto d  = _mm256_mul_ps(vd, _mm256_set_m128(yd, yd));
                auto s  = _mm256_mul_ps(vd, _mm256_set_m128(ys, ys));
                auto p0 = _mm256_maddubs_epi16(qx[0], _mm256_loadu_si256((const __m256i *)q8.y[iy][ib].qs + 0));
                auto p1 = _mm256_maddubs_epi16(qx[1], _mm256_loadu_si256((const __m256i *)q8.y[iy][ib].qs + 1));
                auto p2 = _mm256_maddubs_epi16(qx[2], _mm256_loadu_si256((const __m256i *)q8.y[iy][ib].qs + 2));
                auto p3 = _mm256_maddubs_epi16(qx[3], _mm256_loadu_si256((const __m256i *)q8.y[iy][ib].qs + 3));
                // 0,0, 1,1, 0,0, 1,1, 0,0, 1,1, 0,0, 1,1
                auto p01 = _mm256_add_epi16(_mm256_unpacklo_epi32(p0, p1), _mm256_unpackhi_epi32(p0, p1));
                // 2,2, 3,3, 2,2, 3,3, 2,2, 3,3, 2,2, 3,3
                auto p23 = _mm256_add_epi16(_mm256_unpacklo_epi32(p2, p3), _mm256_unpackhi_epi32(p2, p3));
                // 0,0, 1,1, 2,2, 3,3, 0,0, 1,1, 2,2, 3,3
                auto pal = _mm256_add_epi16(_mm256_unpacklo_epi64(p01, p23), _mm256_unpackhi_epi64(p01, p23));
                // 0, 1, 2, 3, 0, 1, 2, 3
                auto sum = _mm256_madd_epi16(m1, pal);
                acc[iy]  = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(sum), acc[iy]);
                acc[iy]  = _mm256_fmadd_ps(s, _mm256_set1_ps(-0.5f), acc[iy]);
            }
        }
        for (int ib = 2*(nb/2); ib < nb; ++ib) {
            float dx = GGML_FP16_TO_FP32(q2[ib].d);
            auto bits1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(q2[ib].qs+0)));
            auto bits2 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(q2[ib].qs+8)));
            qx[0] = _mm256_and_si256(_mm256_or_si256(_mm256_or_si256(bits1, _mm256_slli_epi32(bits1, 6)),
                                     _mm256_or_si256(_mm256_slli_epi32(bits1, 12), _mm256_slli_epi32(bits1, 18))), mask);
            qx[1] = _mm256_and_si256(_mm256_or_si256(_mm256_or_si256(bits2, _mm256_slli_epi32(bits2, 6)),
                                     _mm256_or_si256(_mm256_slli_epi32(bits2, 12), _mm256_slli_epi32(bits2, 18))), mask);
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto yb = (const block_q8_2 *)(q8.y[iy] + nb/2);
                auto p0 = _mm256_madd_epi16(m1, _mm256_maddubs_epi16(qx[0], _mm256_loadu_si256((const __m256i *)yb[0].qs)));
                auto p1 = _mm256_madd_epi16(m1, _mm256_maddubs_epi16(qx[1], _mm256_loadu_si256((const __m256i *)yb[1].qs)));
                auto d1 = dx * GGML_BF16_TO_FP32(ggml_bf16_t{yb[0].d});
                auto d2 = dx * GGML_BF16_TO_FP32(ggml_bf16_t{yb[1].d});
                auto dxd1 = _mm256_set1_ps(d1);
                auto dxd2 = _mm256_set1_ps(d2);
                acc[iy] = _mm256_fmadd_ps(dxd1, _mm256_cvtepi32_ps(p0), acc[iy]);
                acc[iy] = _mm256_fmadd_ps(dxd2, _mm256_cvtepi32_ps(p1), acc[iy]);
                acc[iy] = _mm256_fmadd_ps(dxd1, _mm256_set1_ps(-0.125f * *(const int16_t *)&yb[0].s), acc[iy]);
                acc[iy] = _mm256_fmadd_ps(dxd2, _mm256_set1_ps(-0.125f * *(const int16_t *)&yb[1].s), acc[iy]);
            }

        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            float sum = hsum_float_8(acc[iy]);
            //if (2*(nb/2) < nb) sum -= extra[iy];
            info.store(ix, iy, sum);
            acc[iy] = _mm256_setzero_ps();
        }
    }
}

template <int nrc_y>
static void mul_mat_nvfp4_ks_q8_2_x4(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    Q8<nrc_y, block_q8_2> q8(info);
    const int nb = n/QK_NVFP4;
    NVFP4_Dequantizer deq;
    Sum4TypeQ82S sum4;
    __m256i qx[4];
    __m256  acc[nrc_y];
    float   s[4];
    for (int ix = 0; ix < nrc_x; ++ix) {
        const float * dptr = (const float *)((const char *)vx + ix*bx);
        const block_nvfp4 * x = (const block_nvfp4 *)(dptr + 1);
        const float d = 128*dptr[0];
        for (int iy = 0; iy < nrc_y; ++iy) acc[iy] = _mm256_setzero_ps();
        for (int ib = 0; ib < nb/2; ++ib) {
            auto scales = _mm256_mul_ps(_mm256_set1_ps(d), deq.scales(x[2*ib+0], x[2*ib+1]));
            deq.dequant(x[2*ib+0], qx+0);
            deq.dequant(x[2*ib+1], qx+2);
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto y  = q8.y[iy] + 4*ib;
                auto dy = convert_scales_s(((const block_q8_2_x4 *)y)->d);
                auto sumi = sum4.compute(qx, y);
                acc[iy] = _mm256_fmadd_ps(_mm256_mul_ps(scales, _mm256_set_m128(dy, dy)), _mm256_cvtepi32_ps(sumi), acc[iy]);
            }
        }
        if (nb%2) {
            const int ib = nb - 1;
            _mm_storeu_ps(s, _mm_mul_ps(_mm_set1_ps(d), deq.scales(x[ib])));
            deq.dequant(x[ib], qx);
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto y = q8.y[iy] + 2*ib;
                for (int k = 0; k < 2; ++k) {
                    float dy = GGML_BF16_TO_FP32(ggml_bf16_t{y[k].d});
                    auto sumi = sum4.compute(qx[k], _mm256_loadu_si256((const __m256i *)y[k].qs));
                    auto dk = _mm256_set_m128(_mm_set1_ps(dy*s[2*k+1]), _mm_set1_ps(dy*s[2*k+0]));
                    acc[iy] = _mm256_fmadd_ps(dk, _mm256_cvtepi32_ps(sumi), acc[iy]);
                }
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix, iy, hsum_float_8(acc[iy]));
        }
    }
}

template <typename Dequantizer> void set_functions(std::array<mul_mat_t, IQK_MAX_NY>& funcs) {
    if constexpr (std::is_same_v<Dequantizer, Q4_0_Unpacker> || std::is_same_v<Dequantizer, Q5_0_Unpacker>) {
        IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qX_0_q8_0_T, Dequantizer, funcs)
    }
    else if constexpr (std::is_same_v<Dequantizer, Q8_0_Unpacker>) {
        IQK_SET_MUL_MAT_FUNCTIONS_T2(mul_mat_qX_0_q8_0_T, Dequantizer, block_q8_2, funcs)
    }
    else if constexpr (std::is_same_v<Dequantizer, Q4_1_Unpacker> || std::is_same_v<Dequantizer, Q5_1_Unpacker>) {
        IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qX_1_q8_2_T, Dequantizer, funcs)
    }
    else if constexpr (std::is_same_v<Dequantizer, IQ4_NL_UnpackerU>) {
        IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qX_1_q8_2_T, Dequantizer, funcs)
    }
    else if constexpr (std::is_same_v<Dequantizer, IQ4_NL_UnpackerS>) {
        IQK_SET_MUL_MAT_FUNCTIONS_T2(mul_mat_qX_0_q8_0_T, Dequantizer, block_q8_2, funcs)
    }
    else if constexpr (std::is_same_v<Dequantizer, Q8_0_1_Unpacker> || std::is_same_v<Dequantizer, Q4_0_1_Unpacker> ||
                       std::is_same_v<Dequantizer, Q5_0_1_Unpacker> || std::is_same_v<Dequantizer, Q6_0_1_Unpacker> ||
                       std::is_same_v<Dequantizer, MXFP4_Unpacker>) {
        IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qX_1_q8_2_T, Dequantizer, funcs)
    }
}

} // namespace

#ifdef HAVE_FANCY_SIMD
static void iqk_convert_q80_q80_r16(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    GGML_ASSERT(n%QK8_0 == 0);
    GGML_ASSERT(nrc_x%16 == 0);

    const int nb = n/QK8_0;

    block_q8_0_r16 * y = (block_q8_0_r16 *)vy;

    const block_q8_0 * x16[16];

    uint32_t block[8];

    for (int ix = 0; ix < nrc_x; ix += 16) {

        for (int k = 0; k < 16; ++k) x16[k] = (const block_q8_0 *)((const char *)vx + (ix + k)*bx);

        for (int i = 0; i < nb; ++i) {
            auto qs = (uint32_t *)y[i].qs;
            for (int k = 0; k < 16; ++k) {
                y[i].d[k] = GGML_FP16_TO_FP32(x16[k][i].d);
                _mm256_storeu_si256((__m256i *)block, _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)x16[k][i].qs), _mm256_set1_epi8(-128)));
                for (int l = 0; l < 8; ++l) qs[16*l + k] = block[l];
            }
        }
        y += nb;
    }
}

static void iqk_convert_q80_r8_q80_r16(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    GGML_ASSERT(n%QK8_0 == 0);
    GGML_ASSERT(nrc_x%16 == 0);

    const int nb = n/QK8_0;

    block_q8_0_r16 * y = (block_q8_0_r16 *)vy;

    const auto m128 = _mm256_set1_epi8(-128);

    for (int ix = 0; ix < nrc_x; ix += 16) {
        const block_q8_0_r8 * x8[2] = { (const block_q8_0_r8 *)((const char *)vx + (ix + 0)*bx),
                                        (const block_q8_0_r8 *)((const char *)vx + (ix + 8)*bx) };
        for (int i = 0; i < nb; ++i) {
            for (int h = 0; h < 2; ++h) {
                for (int k = 0; k < 8; ++k) y[i].d[8*h + k] = GGML_FP16_TO_FP32(x8[h][i].d[k]);
                for (int l = 0; l < 8; ++l) {
                    auto v = _mm256_loadu_si256((const __m256i *)x8[h][i].qs + l);
                    _mm256_storeu_si256((__m256i *)y[i].qs + 2*l + h, _mm256_xor_si256(v, m128));
                }
            }
        }
        y += nb;
    }
}
#endif

#ifndef HAVE_FANCY_SIMD
static void iqk_convert_q20_q80_r8(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    static_assert(QK2_0 == 2 * QK8_0);
    GGML_ASSERT(n % QK2_0 == 0);
    GGML_ASSERT(nrc_x % 8 == 0);
    const int nb2 = n / QK2_0;
    const int nb8 = 2 * nb2;
    block_q8_0_r8 * y = (block_q8_0_r8 *)vy;
    const block_q2_0 * x8[8];
    const auto mask = _mm256_set1_epi8(0x3);
    const auto one  = _mm256_set1_epi8(1);
    uint32_t blk[8];
    for (int ix = 0; ix < nrc_x; ix += 8) {
        for (int k = 0; k < 8; ++k) x8[k] = (const block_q2_0 *)((const char *)vx + (ix + k) * bx);
        for (int i = 0; i < nb2; ++i) {
            for (int k = 0; k < 8; ++k) {
                y[2*i + 0].d[k] = x8[k][i].d;
                y[2*i + 1].d[k] = x8[k][i].d;
                for (int h = 0; h < 2; ++h) {
                    auto b = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(x8[k][i].qs + 8*h)));
                    auto q = _mm256_and_si256(
                        _mm256_or_si256(_mm256_or_si256(b, _mm256_slli_epi32(b, 6)),
                                        _mm256_or_si256(_mm256_slli_epi32(b, 12), _mm256_slli_epi32(b, 18))),
                        mask);
                    q = _mm256_sub_epi8(q, one);
                    _mm256_storeu_si256((__m256i *)blk, q);
                    auto qs = (uint32_t *)y[2*i + h].qs;
                    for (int l = 0; l < 4; ++l) {
                        qs[8*l + k +  0] = blk[l + 0];
                        qs[8*l + k + 32] = blk[l + 4];
                    }
                }
            }
        }
        y += nb8;
    }
}
#endif

bool iqk_convert_legacy_quants_q8_r8(int type, int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    switch (type) {
        case GGML_TYPE_Q4_1  : iqk_convert_qX_1_q8_1_r8<block_q4_1, Q4_1_Dequantizer>(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_Q5_1  : iqk_convert_qX_1_q8_1_r8<block_q5_1, Q5_1_Dequantizer<block_q5_1>>(n, vx, bx, vy, nrc_x); break;
#ifdef HAVE_FANCY_SIMD
        case GGML_TYPE_Q4_0  : iqk_convert_qX_q80_r16<block_q4_0, Q4_0_Dequantizer>(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_Q5_0  : iqk_convert_qX_q80_r16<block_q5_0, Q5_0_Dequantizer>(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_Q6_0  : iqk_convert_qX_q80_r16<block_q6_0, Q6_0_Dequantizer>(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_IQ4_NL: iqk_convert_qX_q80_r16<block_iq4_nl, IQ4_NL_DequantizerS>(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_MXFP4 : iqk_convert_qX_q80_r16<block_mxfp4, MXFP40_Dequantizer>(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_NVFP4_KS: iqk_convert_nvfp4_ks_q80_rX<16>(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_Q8_0  : iqk_convert_q80_q80_r16(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_Q4_0_R8: iqk_convert_q40_r8_q80_r16(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_Q8_0_R8: iqk_convert_q80_r8_q80_r16(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_MXFP4_R8: iqk_convert_mxfp4_r8_q80_r16(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_IQ4_NL_R4: iqk_convert_iq4_nl_r4_q80_r16(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_Q5_0_R4  : iqk_convert_q5_0_r4_q80_r16(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_Q6_0_R4  : iqk_convert_q6_0_r4_q80_r16(n, vx, bx, vy, nrc_x); break;
#else
        case GGML_TYPE_Q4_0  : iqk_convert_qX_q80_r8<block_q4_0, Q4_0_Dequantizer>(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_Q5_0  : iqk_convert_qX_q80_r8<block_q5_0, Q5_0_Dequantizer>(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_Q6_0  : iqk_convert_qX_q80_r8<block_q6_0, Q6_0_Dequantizer>(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_IQ4_NL: iqk_convert_qX_q80_r8<block_iq4_nl, IQ4_NL_DequantizerS>(n, vx, bx, vy, nrc_x); break;
        //case GGML_TYPE_MXFP4 : iqk_convert_qX_q80_r8<block_mxfp4, MXFP40_Dequantizer>(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_MXFP4  : iqk_convert_qX_1_q8_1_r8<block_mxfp4, MXFP4_Dequantizer>(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_NVFP4_KS: iqk_convert_nvfp4_ks_q80_rX<8>(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_Q8_0  : iqk_convert_q80_q80_r8(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_Q4_0_R8: iqk_convert_q40_r8_q80_r8(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_MXFP4_R8: iqk_convert_mxfp4_r8_q80_r8(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_IQ4_NL_R4: iqk_convert_iq4_nl_r4_q80_r8(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_Q5_0_R4  : iqk_convert_q5_0_r4_q80_r8(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_Q6_0_R4  : iqk_convert_q6_0_r4_q80_r8(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_Q2_0     : iqk_convert_q20_q80_r8(n, vx, bx, vy, nrc_x); break;
#endif
#ifdef HAVE_FANCY_SIMD
        case GGML_TYPE_IQ4_KS_R16: iqk_convert_iq4_ks_r16_q8_k_r8(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_IQ5_KS_R16: iqk_convert_iq5_ks_r16_q8_k_r8(n, vx, bx, vy, nrc_x); break;
#endif
        default: return false;
    }
    return true;
}

bool iqk_set_kernels_legacy_quants(int ne00, int typeA, int typeB, std::array<mul_mat_t, IQK_MAX_NY>& kernels, mul_mat_t& func16) {

    if (ne00%QK8_0 != 0) return false;

    auto expected_typeB = GGML_TYPE_Q8_2_X4;

    func16 = nullptr;

    switch (typeA) {
        case GGML_TYPE_Q2_0:
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_q2_0_q8_2_x4, kernels);
            break;
        case GGML_TYPE_Q4_0:
            set_functions<Q4_0_1_Unpacker>(kernels);
            break;
        case GGML_TYPE_Q4_1:
            set_functions<Q4_1_Unpacker>(kernels);
            break;
        case GGML_TYPE_Q5_0:
            set_functions<Q5_0_1_Unpacker>(kernels);
            break;
        case GGML_TYPE_Q5_1:
            set_functions<Q5_1_Unpacker>(kernels);
            break;
        case GGML_TYPE_Q6_0:
            set_functions<Q6_0_1_Unpacker>(kernels);
            break;
        case GGML_TYPE_Q8_0:
#ifdef HAVE_FANCY_SIMD
            set_functions<Q8_0_1_Unpacker>(kernels);
#else
            set_functions<Q8_0_Unpacker>(kernels);
#endif
            break;
        case GGML_TYPE_IQ4_NL:
#ifdef HAVE_FANCY_SIMD
            set_functions<IQ4_NL_UnpackerU>(kernels);
#else
            set_functions<IQ4_NL_UnpackerS>(kernels);
#endif
            break;
        case GGML_TYPE_MXFP4:
            set_functions<MXFP4_Unpacker>(kernels);
            break;
        case GGML_TYPE_NVFP4_KS:
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_nvfp4_ks_q8_2_x4, kernels);
            break;
        case GGML_TYPE_IQ3_KS_R16:
#ifdef HAVE_FANCY_SIMD
            expected_typeB = GGML_TYPE_Q8_2_X4;
#else
            expected_typeB = GGML_TYPE_Q8_0_X4;
#endif
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_iq3ks_r16_q8_0_x4, kernels)
            break;
        case GGML_TYPE_Q4_0_R8:
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_q4_0_r8_q8_2, kernels)
#ifdef HAVE_FANCY_SIMD
            func16 = mul_mat_q4_0_r8_q8_2<16>;
#endif
            break;
        case GGML_TYPE_Q2_0_R8:
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_q2_0_r8_q8_2, kernels)
            break;
        case GGML_TYPE_MXFP4_R8:
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_mxfp4_r8_q8_2, kernels)
            break;
        case GGML_TYPE_Q5_0_R4:
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_q5_0_r4_q8_2, kernels)
            break;
        case GGML_TYPE_Q6_0_R4:
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_q6_0_r4_q8_2, kernels)
            break;
        case GGML_TYPE_Q8_0_R8:
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_q8_0_r8_q8_2, kernels)
            break;
#ifdef HAVE_FANCY_SIMD
        case GGML_TYPE_Q8_0_R16:
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_q8_0_r16_q8_2, kernels)
            break;
#endif
        case GGML_TYPE_IQ4_NL_R4:
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_iq4_nl_r4_q8_2, kernels)
            break;
        case GGML_TYPE_Q8_1: // Note: we are misusing the Q8_1 type for Q8_1_R8
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_q8_1_r8_q8_2, kernels)
            break;
        case GGML_TYPE_IQ4_KS_R16:
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_iq4_ks_r16_q8_2, kernels)
#ifdef HAVE_FANCY_SIMD
            expected_typeB = GGML_TYPE_Q8_K;
#endif
            break;
        case GGML_TYPE_IQ5_KS_R16:
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_iq5_ks_r16_q8_2, kernels)
#ifdef HAVE_FANCY_SIMD
            expected_typeB = GGML_TYPE_Q8_K;
#endif
            break;
        default:
            return false;
    }

    return ggml_type(typeB) == expected_typeB;
}

#else
// ---------------------------- __aarch64__ ----------------------------------------------

namespace {

template <typename Block>
inline float16x4_t load_scales_q0(const Block * x, ggml_half * aux) {
    for (int k = 0; k < 4; ++k) aux[k] = x[k].d;
    return vld1_f16((const float16_t *)aux);
}

template <typename Block>
inline float16x8_t load_scales_q1(const Block * x, ggml_half * aux) {
    if constexpr (std::is_same_v<Block, block_q8_1>) {
        for (int k = 0; k < 4; ++k) { aux[k] = x[k].d; aux[k+4] = x[k].s; }
    } else {
        for (int k = 0; k < 4; ++k) { aux[k] = x[k].d; aux[k+4] = x[k].m; }
    }
    return vld1q_f16((const float16_t *)aux);
}

struct Q4LegacyBits {
    template <typename Block>
    inline void prepare(const Block * x) {
        for (int i = 0; i < 4; ++i) {
            auto q4bits = vld1q_u8(x[i].qs);
            b[2*i+0] = vreinterpretq_s8_u8(vandq_u8(q4bits, m4b));
            b[2*i+1] = vreinterpretq_s8_u8(vshrq_n_u8(q4bits, 4));
        }
    }
    inline void prepare1(const uint8_t * qs, int8x16_t * q) const {
        auto q4bits = vld1q_u8(qs);
        q[0] = vreinterpretq_s8_u8(vandq_u8(q4bits, m4b));
        q[1] = vreinterpretq_s8_u8(vshrq_n_u8(q4bits, 4));
    }
    inline void prepare1(const uint8_t * qs) {
        prepare1(qs, b);
    }
    const uint8x16_t m4b = vdupq_n_u8(0xf);
    int8x16_t b[8];
};

// One would think this commented out version would do better than the one below
// because it offers more opportunities to execute instructions in parallel.
// Instead, it runs significantly slower. Why? If the compiler is running out of vector registers
// cannot it just do the sequential version below on its own?
//inline int32x4_t sum_4_blocks(const int8x16_t * b, const int8_t * qs) {
//    const auto q8b_1 = vld1q_s8_x2(qs + 0);
//    auto p12 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), b[0], q8b_1.val[0]), b[1], q8b_1.val[1]);
//    const auto q8b_2 = vld1q_s8_x2(qs + 32);
//    auto p34 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), b[2], q8b_2.val[0]), b[3], q8b_2.val[1]);
//    auto p1234 = vpaddq_s32(p12, p34);
//    const auto q8b_3 = vld1q_s8_x2(qs + 64);
//    auto p56 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), b[4], q8b_3.val[0]), b[5], q8b_3.val[1]);
//    const auto q8b_4 = vld1q_s8_x2(qs + 96);
//    auto p78 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), b[6], q8b_4.val[0]), b[7], q8b_4.val[1]);
//    return vpaddq_s32(p1234, vpaddq_s32(p56, p78));
//}

inline int32x4_t sum_4_blocks(const int8x16_t * b, const int8_t * qs) {
    auto q8b = vld1q_s8_x2(qs + 0);
    auto p12 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), b[0], q8b.val[0]), b[1], q8b.val[1]);
    q8b = vld1q_s8_x2(qs + 32);
    auto p34 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), b[2], q8b.val[0]), b[3], q8b.val[1]);
    auto p1234 = vpaddq_s32(p12, p34);
    q8b = vld1q_s8_x2(qs + 64);
    auto p56 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), b[4], q8b.val[0]), b[5], q8b.val[1]);
    q8b = vld1q_s8_x2(qs + 96);
    auto p78 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), b[6], q8b.val[0]), b[7], q8b.val[1]);
    return vpaddq_s32(p1234, vpaddq_s32(p56, p78));
}

inline int32x4x2_t sum_4_blocks(const int8x16_t * b1, const int8x16_t * b2, const int8_t * qs) {
    auto q8b = vld1q_s8_x2(qs + 0);
    auto p12_1 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), b1[0], q8b.val[0]), b1[1], q8b.val[1]);
    auto p12_2 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), b2[0], q8b.val[0]), b2[1], q8b.val[1]);
    q8b = vld1q_s8_x2(qs + 32);
    auto p34_1 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), b1[2], q8b.val[0]), b1[3], q8b.val[1]);
    auto p34_2 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), b2[2], q8b.val[0]), b2[3], q8b.val[1]);
    auto p1234_1 = vpaddq_s32(p12_1, p34_1);
    auto p1234_2 = vpaddq_s32(p12_2, p34_2);
    q8b = vld1q_s8_x2(qs + 64);
    auto p56_1 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), b1[4], q8b.val[0]), b1[5], q8b.val[1]);
    auto p56_2 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), b2[4], q8b.val[0]), b2[5], q8b.val[1]);
    q8b = vld1q_s8_x2(qs + 96);
    auto p78_1 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), b1[6], q8b.val[0]), b1[7], q8b.val[1]);
    auto p78_2 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), b2[6], q8b.val[0]), b2[7], q8b.val[1]);
    auto p5678_1 = vpaddq_s32(p56_1, p78_1);
    auto p5678_2 = vpaddq_s32(p56_2, p78_2);
    return { vpaddq_s32(p1234_1, p5678_1), vpaddq_s32(p1234_2, p5678_2)};
}

template <int nrc> struct Q80 {

    constexpr static int nrc_y = nrc;

    Q80(const DataInfo& info) {
        for (int iy = 0; iy < nrc_y; ++iy) y[iy] = (const block_q8_0 *)info.src1_row(iy);
    }

    inline const int8_t * quant_data(int iy, int i) const {
        const block_q8_0_x4 * y4 = (const block_q8_0_x4 *)y[iy] + i;
        return y4->qs;
    }

    inline float16x4_t load_scales(int iy, int i) const {
        const block_q8_0_x4 * y4 = (const block_q8_0_x4 *)y[iy] + i;
        return vld1_f16((const float16_t *)y4->d);
    }

    template <typename Dequantizer>
    inline void process_scales(int i, Dequantizer& deq, float32x4_t * sc16, float32x4_t * /*acc*/) const {
        auto qx_scales = deq.new_block(i);
        for (int iy = 0; iy < nrc; ++iy) {
            auto q8_scales = load_scales(iy, i);
            sc16[iy] = vmulq_f32(vcvt_f32_f16(qx_scales), vcvt_f32_f16(q8_scales));
        }
    }

    template <typename Dequantizer>
    inline void process_scales(int i, Dequantizer& deq1, Dequantizer& deq2, float32x4_t * sc16, float32x4_t * /*acc*/) const {
        auto qx_scales_1 = deq1.new_block(i);
        auto qx_scales_2 = deq2.new_block(i);
        for (int iy = 0; iy < nrc; ++iy) {
            auto q8_scales = load_scales(iy, i);
            sc16[iy      ] = vmulq_f32(vcvt_f32_f16(qx_scales_1), vcvt_f32_f16(q8_scales));
            sc16[iy+nrc_y] = vmulq_f32(vcvt_f32_f16(qx_scales_2), vcvt_f32_f16(q8_scales));
        }
    }

    template <typename Dequantizer>
    inline void process_1_block(int i, Dequantizer& deq, float32x4_t * acc) const {
        deq.prepare1(i);
        float d = deq.block_scale(i);
        for (int iy = 0; iy < nrc; ++iy) {
            auto q8b = vld1q_s8_x2(y[iy][i].qs);
            auto p = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), deq.bits.b[0], q8b.val[0]), deq.bits.b[1], q8b.val[1]);
            acc[iy] = vmlaq_f32(acc[iy], vdupq_n_f32(d*GGML_FP16_TO_FP32(y[iy][i].d)), vcvtq_f32_s32(p));
        }
    }

    const block_q8_0 * y[nrc_y];
};

template <int nrc> struct Q82 {

    constexpr static int nrc_y = nrc;

    Q82(const DataInfo& info) {
        for (int iy = 0; iy < nrc_y; ++iy) y[iy] = (const block_q8_2 *)info.src1_row(iy);
    }

    inline const int8_t * quant_data(int iy, int i) const {
        const block_q8_2_x4 * y4 = (const block_q8_2_x4 *)y[iy] + i;
        return y4->qs;
    }

    inline float32x4x2_t load_scales(int iy, int i) const {
        const block_q8_2_x4 * y4 = (const block_q8_2_x4 *)y[iy] + i;
        return load_scales_and_sums(y4->d);
    }

    template <typename Dequantizer>
    inline void process_scales(int i, Dequantizer& deq, float32x4_t * sc16, float32x4_t * acc) const {
        auto qx_scales = deq.new_block(i);
        for (int iy = 0; iy < nrc; ++iy) {
            auto q8_scales = load_scales(iy, i);
            auto q8_m = vmulq_f32(q8_scales.val[0], q8_scales.val[1]);
            auto m = vmulq_f32(vcvt_f32_f16(vget_high_f16(qx_scales)), q8_m);
            acc[iy] = vaddq_f32(acc[iy], m);
            sc16[iy] = vmulq_f32(vcvt_f32_f16(vget_low_f16(qx_scales)), q8_scales.val[0]);
        }
    }

    template <typename Dequantizer>
    inline void process_scales(int i, Dequantizer& deq1, Dequantizer& deq2, float32x4_t * sc16, float32x4_t * acc) const {
        auto qx_scales_1 = deq1.new_block(i);
        auto qx_scales_2 = deq2.new_block(i);
        for (int iy = 0; iy < nrc; ++iy) {
            auto q8_scales = load_scales(iy, i);
            auto q8_m = vmulq_f32(q8_scales.val[0], q8_scales.val[1]);
            auto m1 = vmulq_f32(vcvt_f32_f16(vget_high_f16(qx_scales_1)), q8_m);
            auto m2 = vmulq_f32(vcvt_f32_f16(vget_high_f16(qx_scales_2)), q8_m);
            acc[iy       ] = vaddq_f32(acc[iy      ], m1);
            acc[iy+nrc_y ] = vaddq_f32(acc[iy+nrc_y], m2);
            sc16[iy      ] = vmulq_f32(vcvt_f32_f16(vget_low_f16(qx_scales_1)), q8_scales.val[0]);
            sc16[iy+nrc_y] = vmulq_f32(vcvt_f32_f16(vget_low_f16(qx_scales_2)), q8_scales.val[0]);
        }
    }

    template <typename Dequantizer>
    inline void process_1_block(int i, Dequantizer& deq, float32x4_t * acc) const {
        deq.prepare1(i);
        float d = GGML_FP16_TO_FP32(deq.x[i].d), m = 0.25f*GGML_FP16_TO_FP32(deq.x[i].m);
        for (int iy = 0; iy < nrc; ++iy) {
            auto q8b = vld1q_s8_x2(y[iy][i].qs);
            auto p = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), deq.bits.b[0], q8b.val[0]), deq.bits.b[1], q8b.val[1]);
            float dy = GGML_BF16_TO_FP32(ggml_bf16_t{y[iy][i].d});
            acc[iy] = vmlaq_f32(acc[iy], vdupq_n_f32(d*dy), vcvtq_f32_s32(p));
            acc[iy] = vaddq_f32(acc[iy], vdupq_n_f32(m*dy*(int16_t)y[iy][i].s));
        }
    }

    const block_q8_2 * y[nrc_y];
};

template <typename block_q>
struct BaseLegacyDequantizer {

    BaseLegacyDequantizer(const void * vx, size_t bx) : vx(vx), x(nullptr), bx(bx) {}

    inline void new_row(int ix) { x = (const block_q *)((const char *)vx + bx*ix); }

    Q4LegacyBits bits;

    const void * vx;
    const block_q * x;
    size_t bx;
};

struct DequantizerQ40 final : public BaseLegacyDequantizer<block_q4_0> {

    DequantizerQ40(const void * vx, size_t bx) : BaseLegacyDequantizer(vx, bx) {}

    inline void prepare1(int i, int8x16_t * q) const {
        bits.prepare1(x[i].qs, q);
        q[0] = vaddq_s8(q[0], m8);
        q[1] = vaddq_s8(q[1], m8);
    }
    inline void prepare1(int i) {
        prepare1(i, bits.b);
    }

    inline float16x4_t new_block(int i) {
        ggml_half aux[4];
        for (int k = 0; k < 4; ++k) {
            aux[k] = x[4*i+k].d;
            prepare1(4*i+k, bits.b + 2*k);
        }
        return vld1_f16((const float16_t *)aux);
    }

    inline float block_scale(int i) const { return GGML_FP16_TO_FP32(x[i].d); }

    const int8x16_t m8 = vdupq_n_s8(-8);
    //ggml_half aux[4];
};

struct DequantizerQ60 final : public BaseLegacyDequantizer<block_q6_0> {

    DequantizerQ60(const void * vx, size_t bx) : BaseLegacyDequantizer(vx, bx) {}

    inline void prepare1(int i, int8x16_t * q) const {
        bits.prepare1(x[i].qs, q);
        auto qh8 = vld1_u8(x[i].qh);
        auto qh  = vcombine_u8(vshl_n_u8(qh8, 4), qh8);
        q[0] = vaddq_s8(vorrq_u8(q[0], vandq_u8(qh, hmask)), m32);
        q[1] = vaddq_s8(vorrq_u8(q[1], vandq_u8(vshrq_n_u8(qh, 2), hmask)), m32);
    }
    inline void prepare1(int i) {
        prepare1(i, bits.b);
    }

    inline float16x4_t new_block(int i) {
        ggml_half aux[4];
        for (int k = 0; k < 4; ++k) {
            aux[k] = x[4*i+k].d;
            prepare1(4*i+k, bits.b + 2*k);
        }
        return vld1_f16((const float16_t *)aux);
    }
    inline float block_scale(int i) const { return GGML_FP16_TO_FP32(x[i].d); }

    const int8x16_t m32 = vdupq_n_s8(-32);
    const uint8x16_t hmask = vdupq_n_u8(0x30);
};

struct DequantizerIQ4NL final : public BaseLegacyDequantizer<block_iq4_nl> {

    DequantizerIQ4NL(const void * vx, size_t bx) : BaseLegacyDequantizer(vx, bx) {}

    inline void prepare1(int i, int8x16_t * q) const {
        bits.prepare1(x[i].qs, q);
        q[0] = vqtbl1q_s8(values, q[0]);
        q[1] = vqtbl1q_s8(values, q[1]);
    }
    inline void prepare1(int i) {
        prepare1(i, bits.b);
    }

    inline float16x4_t new_block(int i) {
        ggml_half aux[4];
        for (int k = 0; k < 4; ++k) {
            aux[k] = x[4*i+k].d;
            prepare1(4*i+k, bits.b + 2*k);
        }
        return vld1_f16((const float16_t *)aux);
    }
    static int8x16_t load_values() {
        static const int8_t iq4nl_values[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        return vld1q_s8(iq4nl_values);
    }
    inline float block_scale(int i) const { return GGML_FP16_TO_FP32(x[i].d); }

    const int8x16_t values = load_values();
};

struct DequantizerMXFP4 final : public BaseLegacyDequantizer<block_mxfp4> {

    DequantizerMXFP4(const void * vx, size_t bx) : BaseLegacyDequantizer(vx, bx) {}

    inline void prepare1(int i, int8x16_t * q) const {
        bits.prepare1(x[i].qs, q);
        q[0] = vqtbl1q_s8(values, q[0]);
        q[1] = vqtbl1q_s8(values, q[1]);
    }
    inline void prepare1(int i) {
        prepare1(i, bits.b);
    }

    inline float16x4_t new_block(int i) {
        float aux[4];
        for (int k = 0; k < 4; ++k) {
            aux[k] = GGML_E8M0_TO_FP32_HALF(x[4*i+k].e);
            prepare1(4*i+k, bits.b + 2*k);
        }
        return vcvt_f16_f32(vld1q_f32(aux));
    }
    static int8x16_t load_values() {
        return vld1q_s8(kvalues_mxfp4);
    }
    inline float block_scale(int i) const { return GGML_E8M0_TO_FP32_HALF(x[i].e); }

    const int8x16_t values = load_values();
};

struct DequantizerQ41 : public BaseLegacyDequantizer<block_q4_1> {

    DequantizerQ41(const void * vx, size_t bx) : BaseLegacyDequantizer(vx, bx) {}

    inline void prepare1(int i) {
        bits.prepare1(x[i].qs);
    }

    inline float16x8_t new_block(int i) {
        uint32_t aux32[4];
        const uint32_t * s32 = (const uint32_t *)&x[4*i].d;
        for (int k = 0; k < 4; ++k) {
            aux32[k] = *s32; s32 += sizeof(block_q4_1)/4;
            bits.prepare1(x[4*i+k].qs, bits.b + 2*k);
        }
        return vreinterpretq_f16_u8(vqtbl1q_u8(vld1q_u8((const uint8_t *)aux32), vreinterpretq_u8_u64(shuffle)));
    }
    // Leaving this commented out attempt to be reminded that I already tried this.
    // It has basically the same performance as the version above.
    //inline float16x8_t new_block(int i) {
    //    uint32x4_t scales = {};
    //    const block_q4_1 * xi = x + 4*i;
    //    const uint32_t * s32 = (const uint32_t *)&xi->d;
    //    scales = vsetq_lane_u32(*s32, scales, 0); s32 += sizeof(block_q4_1)/4;
    //    bits.prepare1(xi[0].qs, bits.b + 0);
    //    scales = vsetq_lane_u32(*s32, scales, 1); s32 += sizeof(block_q4_1)/4;
    //    bits.prepare1(xi[1].qs, bits.b + 2);
    //    scales = vsetq_lane_u32(*s32, scales, 2); s32 += sizeof(block_q4_1)/4;
    //    bits.prepare1(xi[2].qs, bits.b + 4);
    //    scales = vsetq_lane_u32(*s32, scales, 3);
    //    bits.prepare1(xi[3].qs, bits.b + 6);
    //    return vreinterpretq_f16_u8(vqtbl1q_u8(vreinterpretq_u8_u32(scales), vreinterpretq_u8_u64(shuffle)));
    //}

    const uint64x2_t shuffle = {0x0d0c090805040100, 0x0f0e0b0a07060302};
};

struct HighBit5Legacy {
    inline uint8x16_t to_bytes(const uint8_t * qh) const {
        uint8x16_t h = vqtbl1q_u8(vreinterpretq_u8_u16(vdupq_n_u16(*(const uint16_t *)qh)), shuffle);
        return vceqq_u8(vandq_u8(h, vreinterpretq_u8_u64(mask)), vreinterpretq_u8_u64(mask));
    }
    inline uint8x16_t to_negated_bytes(const uint8_t * qh) const {
        uint8x16_t h = vqtbl1q_u8(vreinterpretq_u8_u16(vdupq_n_u16(*(const uint16_t *)qh)), shuffle);
        return vceqq_u8(vandq_u8(h, vreinterpretq_u8_u64(mask)), vdupq_n_u8(0));
    }
    const uint64x2_t mask = vdupq_n_u64(0x8040201008040201);
    const uint8x16_t shuffle = vcombine_u8(vdup_n_u8(0), vdup_n_u8(1));
};

struct DequantizerQ50 final : public BaseLegacyDequantizer<block_q5_0> {

    DequantizerQ50(const void * vx, size_t bx) : BaseLegacyDequantizer(vx, bx) {}

    inline void prepare1(int i, int8x16_t * q) const {
        bits.prepare1(x[i].qs, q);
        auto qh = x[i].qh;
        q[0] = vreinterpretq_s8_u8(vorrq_u8(vreinterpretq_u8_s8(q[0]), vandq_u8(mh, hbits.to_negated_bytes(qh+0))));
        q[1] = vreinterpretq_s8_u8(vorrq_u8(vreinterpretq_u8_s8(q[1]), vandq_u8(mh, hbits.to_negated_bytes(qh+2))));
    }
    inline void prepare1(int i) {
        prepare1(i, bits.b);
    }

    inline float16x4_t new_block(int i) {
        ggml_half aux[4];
        for (int k = 0; k < 4; ++k) {
            aux[k] = x[4*i+k].d;
            prepare1(4*i+k, bits.b + 2*k);
        }
        return vld1_f16((const float16_t *)aux);
    }
    inline float block_scale(int i) const { return GGML_FP16_TO_FP32(x[i].d); }

    HighBit5Legacy hbits;

    const uint8x16_t mh = vdupq_n_u8(0xf0);

};

struct DequantizerQ80 final : public BaseLegacyDequantizer<block_q8_0> {

    DequantizerQ80(const void * vx, size_t bx) : BaseLegacyDequantizer(vx, bx) {}

    inline void prepare1(int i) {
        bits.b[0] = vld1q_s8(x[i].qs);
        bits.b[1] = vld1q_s8(x[i].qs+16);
    }

    inline float16x4_t new_block(int i) {
        ggml_half aux[4];
        for (int k = 0; k < 4; ++k) {
            aux[k] = x[4*i+k].d;
            bits.b[2*k+0] = vld1q_s8(x[4*i+k].qs);
            bits.b[2*k+1] = vld1q_s8(x[4*i+k].qs+16);
        }
        return vld1_f16((const float16_t *)aux);
    }
    inline float block_scale(int i) const { return GGML_FP16_TO_FP32(x[i].d); }

};

// TODO: handle case where row size is not a multiple of 128
struct DequantizerQ80_x4 final : public BaseLegacyDequantizer<block_q8_0_x4> {

    DequantizerQ80_x4(const void * vx, size_t bx) : BaseLegacyDequantizer(vx, bx) {}

    inline void prepare1(int i) {
        bits.b[0] = vld1q_s8(x[i].qs);
        bits.b[1] = vld1q_s8(x[i].qs+16);
    }

    inline float16x4_t new_block(int i) {
        auto scale = vld1_f16((const float16_t *)x[i].d);
        for (int k = 0; k < 4; ++k) {
            bits.b[2*k+0] = vld1q_s8(x[i].qs+32*k);
            bits.b[2*k+1] = vld1q_s8(x[i].qs+32*k+16);
        }
        return scale;
    }

};

struct DequantizerQ51 final : public BaseLegacyDequantizer<block_q5_1> {

    DequantizerQ51(const void * vx, size_t bx) : BaseLegacyDequantizer(vx, bx) {}

    inline void prepare1(int i, int8x16_t * q) const {
        bits.prepare1(x[i].qs, q);
        auto qh = x[i].qh;
        q[0] = vreinterpretq_s8_u8(vorrq_u8(vreinterpretq_u8_s8(q[0]), vandq_u8(mh, hbits.to_bytes(qh+0))));
        q[1] = vreinterpretq_s8_u8(vorrq_u8(vreinterpretq_u8_s8(q[1]), vandq_u8(mh, hbits.to_bytes(qh+2))));
    }
    inline void prepare1(int i) {
        prepare1(i, bits.b);
    }

    inline float16x8_t new_block(int i) {
        uint32_t aux32[4];
        const uint32_t * s32 = (const uint32_t *)&x[4*i].d;
        for (int k = 0; k < 4; ++k) {
            aux32[k] = *s32; s32 += sizeof(block_q5_1)/4;
            prepare1(4*i+k, bits.b + 2*k);
        }
        return vreinterpretq_f16_u8(vqtbl1q_u8(vld1q_u8((const uint8_t *)aux32), vreinterpretq_u8_u64(shuffle)));
    }

    HighBit5Legacy hbits;

    const uint8x16_t mh = vdupq_n_u8(0x10);
    const uint64x2_t shuffle = {0x0d0c090805040100, 0x0f0e0b0a07060302};

};

template <typename Dequantizer, typename Q8>
inline void sum_4(int i, Dequantizer& deq, const Q8& q8, const float32x4_t * sc16, float32x4_t * acc) {
    for (int iy = 0; iy < Q8::nrc_y; ++iy) {
        auto pall = sum_4_blocks(deq.bits.b, q8.quant_data(iy, i));
        auto scale = sc16[iy];
        acc[iy] = vmlaq_f32(acc[iy], scale, vcvtq_f32_s32(pall));
    }
}

template <typename Dequantizer, typename Q8>
inline void sum_4(int i, Dequantizer& deq1, Dequantizer& deq2, const Q8& q8, const float32x4_t * sc16, float32x4_t * acc) {
    for (int iy = 0; iy < Q8::nrc_y; ++iy) {
        auto pall = sum_4_blocks(deq1.bits.b, deq2.bits.b, q8.quant_data(iy, i));
        auto scale1 = sc16[iy];
        auto scale2 = sc16[iy+Q8::nrc_y];
        acc[iy] = vmlaq_f32(acc[iy], scale1, vcvtq_f32_s32(pall.val[0]));
        acc[iy+Q8::nrc_y] = vmlaq_f32(acc[iy+Q8::nrc_y], scale2, vcvtq_f32_s32(pall.val[1]));
    }
}

template <typename Dequantizer, typename Q8>
inline void mul_mat_qX_Y_q8_Y(int n, Dequantizer& deq, Q8& q8, const DataInfo& info, int nrc_x) {
    const int nb = n / QK4_1;

    float32x4_t sc16[Q8::nrc_y];

    for (int ix = 0; ix < nrc_x; ++ix) {

        deq.new_row(ix);

        float32x4_t acc[Q8::nrc_y];
        for (int iy = 0; iy < Q8::nrc_y; ++iy) acc[iy] = vdupq_n_f32(0.f);

        for (int i = 0; i < nb/4; ++i) {
            q8.process_scales(i, deq, sc16, acc);
            sum_4(i, deq, q8, sc16, acc);
        }
        for (int i = 4*(nb/4); i < nb; ++i) {
            q8.process_1_block(i, deq, acc);
        }

        for (int iy = 0; iy < Q8::nrc_y; ++iy) {
            info.store(ix, iy, vaddvq_f32(acc[iy]));
        }
    }
}

template <typename Dequantizer, typename Q8>
inline void mul_mat_qX_Y_q8_Y_IK(int n, Dequantizer& deq1, Dequantizer& deq2, Q8& q8, const DataInfo& info, int nrc_x) {
    const int nb = n / QK4_1;

    float32x4_t sc16[2*Q8::nrc_y];
    float32x4_t acc[2*Q8::nrc_y];

    for (int ix = 0; ix < nrc_x; ix += 2) {

        deq1.new_row(ix+0);
        deq2.new_row(ix+1);

        for (int iy = 0; iy < 2*Q8::nrc_y; ++iy) acc[iy] = vdupq_n_f32(0.f);

        for (int i = 0; i < nb/4; ++i) {
            q8.process_scales(i, deq1, deq2, sc16, acc);
            sum_4(i, deq1, deq2, q8, sc16, acc);
        }
        //for (int i = 4*(nb/4); i < nb; ++i) {
        //    q8.process_1_block(i, deq, acc);
        //}

        for (int iy = 0; iy < Q8::nrc_y; ++iy) {
            info.store(ix+0, iy, vaddvq_f32(acc[iy]));
            info.store(ix+1, iy, vaddvq_f32(acc[iy+Q8::nrc_y]));
        }
    }
}

template <typename Dequantizer, typename Q8>
inline void mul_mat_qX_Y_q8_Y_1(int n, Dequantizer& deq1, Dequantizer& deq2, Q8& q8, const DataInfo& info, int nrc_x) {
    const int nb = n / QK4_1;

    float32x4_t sc16[2];

    for (int ix = 0; ix < nrc_x; ++ix) {

        deq1.new_row(ix);
        deq2.new_row(ix);

        float32x4_t acc[2] = { vdupq_n_f32(0.f), vdupq_n_f32(0.f) };

        for (int i = 0; i < nb/8; ++i) {
            q8.process_scales(2*i+0, deq1, sc16+0, acc+0);
            q8.process_scales(2*i+1, deq2, sc16+1, acc+1);
            sum_4(2*i+0, deq1, q8, sc16+0, acc+0);
            sum_4(2*i+1, deq2, q8, sc16+1, acc+1);
        }
        for (int i = 2*(nb/8); i < nb/4; ++i) {
            q8.process_scales(i, deq1, sc16, acc);
            sum_4(i, deq1, q8, sc16, acc);
        }
        for (int i = 4*(nb/4); i < nb; ++i) {
            q8.process_1_block(i, deq1, acc);
        }

        info.store(ix, 0, vaddvq_f32(vaddq_f32(acc[0], acc[1])));
    }
}

template <typename Dequantizer, int nrc_y>
static void mul_mat_qX_1_q8_2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    Q82<nrc_y> q8(info);
    if constexpr (nrc_y == 1) {
        Dequantizer deq1(vx, bx), deq2(vx, bx);
        mul_mat_qX_Y_q8_Y_1(n, deq1, deq2, q8, info, nrc_x);
    } else {
        if (nrc_x%2 == 0 && n%128 == 0) {
            Dequantizer deq1(vx, bx), deq2(vx, bx);
            mul_mat_qX_Y_q8_Y_IK(n, deq1, deq2, q8, info, nrc_x);
        } else {
            Dequantizer deq(vx, bx);
            mul_mat_qX_Y_q8_Y(n, deq, q8, info, nrc_x);
        }
    }
}

template <typename Dequantizer, int nrc_y>
static void mul_mat_qX_0_q8_0(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    Q80<nrc_y> q8(info);
    if constexpr (nrc_y == 1) {
        Dequantizer deq1(vx, bx), deq2(vx, bx);
        mul_mat_qX_Y_q8_Y_1(n, deq1, deq2, q8, info, nrc_x);
    } else {
        if (nrc_x%2 == 0 && n%128 == 0) {
            Dequantizer deq1(vx, bx), deq2(vx, bx);
            mul_mat_qX_Y_q8_Y_IK(n, deq1, deq2, q8, info, nrc_x);
        } else {
            Dequantizer deq(vx, bx);
            mul_mat_qX_Y_q8_Y(n, deq, q8, info, nrc_x);
        }
    }
}

template <typename Dequantizer>
static void mul_mat_qX_0_q8_0_1(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    Dequantizer deq1(vx, bx), deq2(vx, bx);
    Q80<1> q8(info);
    mul_mat_qX_Y_q8_Y(n, deq1, deq2, q8, info, nrc_x);
}

template <typename Dequantizer, int nrc_y>
void mul_mat_qx_r4_q8_0(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%4 == 0);
    Q8<nrc_y, block_q8_0_x4> q8(info);
    Dequantizer deq(vx, bx);
    int nb = n / QK4_NL;
    int8x16_t qx[8];
    float d8[4*nrc_y];
    float32x4_t acc[nrc_y] = {};
    for (int ix = 0; ix < nrc_x; ix += 4) {
        deq.new_row(ix);
        for (int ib4 = 0; ib4 < nb/4; ++ib4) {
            for (int iy = 0; iy < nrc_y; ++iy) {
                vst1q_f32(d8+4*iy, vcvt_f32_f16(vld1_f16((const float16_t *)q8.y[iy][ib4].d)));
            }
            for (int k = 0; k < 4; ++k) {
                auto scales = deq.prepare(4*ib4+k, qx);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto y = vld1q_s8_x2(q8.y[iy][ib4].qs+32*k);
                    auto sumi = interleaved_dotq(qx, y);
                    auto d4d8 = vmulq_f32(scales, vdupq_n_f32(d8[4*iy+k]));
                    acc[iy] = vfmaq_f32(acc[iy], d4d8, vcvtq_f32_s32(sumi));
                }
            }
        }
        for (int ib = 4*(nb/4); ib < nb; ++ib) {
            auto scales = deq.prepare(ib, qx);
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto qy = (const block_q8_0 *)q8.y[iy];
                auto y = vld1q_s8_x2(qy[ib].qs);
                auto sumi = interleaved_dotq(qx, y);
                auto d4d8 = vmulq_f32(scales, vdupq_n_f32(GGML_FP16_TO_FP32(qy[ib].d)));
                acc[iy] = vfmaq_f32(acc[iy], d4d8, vcvtq_f32_s32(sumi));
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix, iy, deq.result(acc[iy]));
            acc[iy] = vdupq_n_f32(0.f);
        }
    }
}

template <typename Dequantizer, int nrc_y>
void mul_mat_qx_r8_q8_0(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%8 == 0);
    Q8<nrc_y, block_q8_0_x4> q8(info);
    Dequantizer deq(vx, bx);
    int nb = n / QK4_NL;
    int8x16_t qx[16];
    float d8[4*nrc_y];
    float32x4_t acc[2*nrc_y] = {};
    for (int ix = 0; ix < nrc_x; ix += 8) {
        deq.new_row(ix);
        for (int ib4 = 0; ib4 < nb/4; ++ib4) {
            for (int iy = 0; iy < nrc_y; ++iy) {
                vst1q_f32(d8+4*iy, vcvt_f32_f16(vld1_f16((const float16_t *)q8.y[iy][ib4].d)));
            }
            for (int k = 0; k < 4; ++k) {
                auto scales = deq.prepare(ib4, k, qx);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    auto y = vld1q_s8_x2(q8.y[iy][ib4].qs+32*k);
                    auto sumi1 = interleaved_dotq(qx+0, y);
                    auto sumi2 = interleaved_dotq(qx+8, y);
                    auto dy = vdupq_n_f32(d8[4*iy+k]);
                    acc[2*iy+0] = vfmaq_f32(acc[2*iy+0], vmulq_f32(scales.val[0], dy), vcvtq_f32_s32(sumi1));
                    acc[2*iy+1] = vfmaq_f32(acc[2*iy+1], vmulq_f32(scales.val[1], dy), vcvtq_f32_s32(sumi2));
                }
            }
        }
        for (int ib = 4*(nb/4); ib < nb; ++ib) {
            auto scales = deq.prepare(ib/4, ib%4, qx);
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto qy = (const block_q8_0 *)q8.y[iy];
                auto y = vld1q_s8_x2(qy[ib].qs);
                auto sumi1 = interleaved_dotq(qx+0, y);
                auto sumi2 = interleaved_dotq(qx+8, y);
                auto dy = vdupq_n_f32(GGML_FP16_TO_FP32(qy[ib].d));
                acc[2*iy+0] = vfmaq_f32(acc[2*iy+0], vmulq_f32(scales.val[0], dy), vcvtq_f32_s32(sumi1));
                acc[2*iy+1] = vfmaq_f32(acc[2*iy+1], vmulq_f32(scales.val[1], dy), vcvtq_f32_s32(sumi2));
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix+0, iy, deq.result(acc[2*iy+0]));
            info.store(ix+4, iy, deq.result(acc[2*iy+1]));
            acc[2*iy] = acc[2*iy+1] = vdupq_n_f32(0.f);
        }
    }
}

struct IQ4_NL_R4_Dequantizer {
    IQ4_NL_R4_Dequantizer(const void * vx, size_t bx) : cx((const char *)vx), bx(bx), values(vld1q_s8(iq4k_values)) {}
    inline void new_row(int ix) { iq4 = (const block_iq4_nl_r4 *)(cx + ix*bx); }
    inline float32x4_t prepare(int ib, int8x16_t * qx) const {
        auto scales = vcvt_f32_f16(vld1_f16((const float16_t *)iq4[ib].d));
        auto bits   = vld1q_u8_x4(iq4[ib].qs);
        prepare_iq4_nl_quants(values, m4, bits, qx);
        return scales;
    }
    inline float32x4_t result(float32x4_t acc) const {
        return acc;
    }

    const char * cx;
    const size_t bx;
    const block_iq4_nl_r4 * iq4;
    const uint8x16_t m4 = vdupq_n_u8(0x0f);
    const int8x16_t values;
};

struct Q4_0_R8_Dequantizer {
    Q4_0_R8_Dequantizer(const void * vx, size_t bx) : cx((const char *)vx), bx(bx) {}
    inline void new_row(int ix) { iq4 = (const block_iq4_nl_r8 *)(cx + ix*bx); }
    inline float32x4x2_t prepare(int ib4, int k, int8x16_t * qx) const {
        auto scales16 = vld1q_f16((const float16_t *)iq4[4*ib4+k].d);
        float32x4x2_t scales = { vcvt_f32_f16(vget_low_f16(scales16)), vcvt_f32_f16(vget_high_f16(scales16)) };
        for (int j = 0; j < 4; ++j) {
            auto bits = vld1q_u8_x2(iq4[4*ib4+k].qs + 32*j);
            bits.val[0] = veorq_u8(m88, bits.val[0]);
            bits.val[1] = veorq_u8(m88, bits.val[1]);
            qx[2*j+0] = vshlq_n_u8(bits.val[0], 4);
            qx[2*j+1] = vandq_u8(bits.val[0], m4);
            qx[2*j+8] = vshlq_n_u8(bits.val[1], 4);
            qx[2*j+9] = vandq_u8(bits.val[1], m4);
        }
        return scales;
    }
    inline float32x4_t result(float32x4_t acc) const {
        return vmulq_f32(norm, acc);
    }

    const char * cx;
    const size_t bx;
    const block_iq4_nl_r8 * iq4;
    const uint8x16_t m4 = vdupq_n_u8(0xf0);
    const uint8x16_t m88 = vdupq_n_u8(0x88);
    const float32x4_t norm = vdupq_n_f32(1.f/16);
};

struct Q2_0_R8_Dequantizer {
    Q2_0_R8_Dequantizer(const void * vx, size_t bx) : cx((const char *)vx), bx(bx) {}
    inline void new_row(int ix) { iq2 = (const block_q2_0_r8 *)(cx + ix*bx); }
    inline int8x16_t unpack(uint8x16_t bits) const {
        return vsubq_s8(vreinterpretq_s8_u8(vandq_u8(bits, m3)), one);
    }
    inline float32x4x2_t prepare(int ib4, int k, int8x16_t * qx) const {
        int ib = 4*ib4 + k;
        const auto& x = iq2[ib/2];
        const uint8_t * qs = x.qs + 64*(ib%2);
        auto scales16 = vld1q_f16((const float16_t *)x.d);
        float32x4x2_t scales = { vcvt_f32_f16(vget_low_f16(scales16)), vcvt_f32_f16(vget_high_f16(scales16)) };
        for (int j = 0; j < 2; ++j) {
            auto lo = vld1q_u8(qs + 16*j);
            auto hi = vld1q_u8(qs + 16*j + 32);
            qx[8*j+0] = unpack(lo);
            qx[8*j+1] = unpack(hi);
            qx[8*j+2] = unpack(vshrq_n_u8(lo, 2));
            qx[8*j+3] = unpack(vshrq_n_u8(hi, 2));
            qx[8*j+4] = unpack(vshrq_n_u8(lo, 4));
            qx[8*j+5] = unpack(vshrq_n_u8(hi, 4));
            qx[8*j+6] = unpack(vshrq_n_u8(lo, 6));
            qx[8*j+7] = unpack(vshrq_n_u8(hi, 6));
        }
        return scales;
    }
    inline float32x4_t result(float32x4_t acc) const {
        return acc;
    }

    const char * cx;
    const size_t bx;
    const block_q2_0_r8 * iq2;
    const uint8x16_t m3 = vdupq_n_u8(0x03);
    const int8x16_t one = vdupq_n_s8(1);
};

struct MXFP4_R8_Dequantizer {
    MXFP4_R8_Dequantizer(const void * vx, size_t bx) : cx((const char *)vx), bx(bx), values(vld1q_s8(kvalues_mxfp4)) {}
    inline void new_row(int ix) { iq4 = (const block_mxfp4_r8 *)(cx + ix*bx); }
    inline float32x4x2_t prepare(int ib4, int k, int8x16_t * qx) const {
        const auto& x = iq4[4*ib4+k];
        float aux[8];
        for (int j = 0; j < 8; ++j) aux[j] = GGML_E8M0_TO_FP32_HALF(x.e[j]);
        float32x4x2_t scales = { vld1q_f32(aux), vld1q_f32(aux+4) };
        for (int j = 0; j < 4; ++j) {
            auto bits = vld1q_u8_x2(x.qs + 32*j);
            qx[2*j+0] = vqtbl1q_s8(values, vandq_u8(bits.val[0], m4));
            qx[2*j+1] = vqtbl1q_s8(values, vshrq_n_u8(bits.val[0], 4));
            qx[2*j+8] = vqtbl1q_s8(values, vandq_u8(bits.val[1], m4));
            qx[2*j+9] = vqtbl1q_s8(values, vshrq_n_u8(bits.val[1], 4));
        }
        return scales;
    }
    inline float32x4_t result(float32x4_t acc) const {
        return acc;
    }

    const char * cx;
    const size_t bx;
    const block_mxfp4_r8 * iq4;
    const uint8x16_t m4 = vdupq_n_u8(0x0f);
    const int8x16_t values;
};

struct Q5_0_R4_Dequantizer {
    Q5_0_R4_Dequantizer(const void * vx, size_t bx) : cx((const char *)vx), bx(bx) {}
    inline void new_row(int ix) { iq5 = (const block_q5_0_r4 *)(cx + ix*bx); }
    inline float32x4_t prepare(int ib, int8x16_t * qx) const {
        auto scales = vcvt_f32_f16(vld1_f16((const float16_t *)iq5[ib].d));
        auto lbits   = vld1q_u8_x4(iq5[ib].qs);
        auto hbits   = vld1q_u8(iq5[ib].qh);
        qx[0] = vaddq_s8(vandq_u8(lbits.val[0], m4) | vandq_u8(vshlq_n_u8(hbits, 4), m5), m16); //  0...3
        qx[1] = vaddq_s8(vandq_u8(lbits.val[1], m4) | vandq_u8(vshlq_n_u8(hbits, 3), m5), m16); // 16..19
        qx[2] = vaddq_s8(vandq_u8(lbits.val[2], m4) | vandq_u8(vshlq_n_u8(hbits, 2), m5), m16); //  4...7
        qx[3] = vaddq_s8(vandq_u8(lbits.val[3], m4) | vandq_u8(vshlq_n_u8(hbits, 1), m5), m16); // 20..23
        qx[4] = vaddq_s8(vshrq_n_u8(lbits.val[0], 4)| vandq_u8(hbits, m5), m16);                //  8..11
        qx[5] = vaddq_s8(vshrq_n_u8(lbits.val[1], 4)| vandq_u8(vshrq_n_u8(hbits, 1), m5), m16); // 24..27
        qx[6] = vaddq_s8(vshrq_n_u8(lbits.val[2], 4)| vandq_u8(vshrq_n_u8(hbits, 2), m5), m16); // 12..15
        qx[7] = vaddq_s8(vshrq_n_u8(lbits.val[3], 4)| vandq_u8(vshrq_n_u8(hbits, 3), m5), m16); // 28..31
        return scales;
    }
    inline float32x4_t result(float32x4_t acc) const {
        return acc;
    }

    const char * cx;
    const size_t bx;
    const block_q5_0_r4 * iq5;
    const uint8x16_t m4 = vdupq_n_u8(0x0f);
    const uint8x16_t m5 = vdupq_n_u8(0x10);
    const int8x16_t m16 = vdupq_n_s8(-16);
};

struct Q6_0_R4_Dequantizer {
    Q6_0_R4_Dequantizer(const void * vx, size_t bx) : cx((const char *)vx), bx(bx) {}
    inline void new_row(int ix) { iq6 = (const block_q6_0_r4 *)(cx + ix*bx); }
    inline float32x4_t prepare(int ib, int8x16_t * qx) const {
        auto scales = vcvt_f32_f16(vld1_f16((const float16_t *)iq6[ib].d));
        auto lbits   = vld1q_u8_x4(iq6[ib].qs);
        auto hbits   = vld1q_u8_x2(iq6[ib].qh);
        qx[0] = vaddq_s8(vandq_u8(lbits.val[0], m4) | vandq_u8(vshlq_n_u8(hbits.val[0], 4), m6), m32); //  0...3
        qx[1] = vaddq_s8(vandq_u8(lbits.val[1], m4) | vandq_u8(vshlq_n_u8(hbits.val[1], 4), m6), m32); // 16..19
        qx[2] = vaddq_s8(vandq_u8(lbits.val[2], m4) | vandq_u8(vshlq_n_u8(hbits.val[0], 2), m6), m32); //  4...7
        qx[3] = vaddq_s8(vandq_u8(lbits.val[3], m4) | vandq_u8(vshlq_n_u8(hbits.val[1], 2), m6), m32); // 20..23
        qx[4] = vaddq_s8(vshrq_n_u8(lbits.val[0], 4)| vandq_u8(hbits.val[0], m6), m32);                //  8..11
        qx[5] = vaddq_s8(vshrq_n_u8(lbits.val[1], 4)| vandq_u8(hbits.val[1], m6), m32);                // 24..27
        qx[6] = vaddq_s8(vshrq_n_u8(lbits.val[2], 4)| vandq_u8(vshrq_n_u8(hbits.val[0], 2), m6), m32); // 12..15
        qx[7] = vaddq_s8(vshrq_n_u8(lbits.val[3], 4)| vandq_u8(vshrq_n_u8(hbits.val[1], 2), m6), m32); // 28..31
        return scales;
    }
    inline float32x4_t result(float32x4_t acc) const {
        return acc;
    }

    const char * cx;
    const size_t bx;
    const block_q6_0_r4 * iq6;
    const uint8x16_t m4 = vdupq_n_u8(0x0f);
    const uint8x16_t m6 = vdupq_n_u8(0x30);
    const int8x16_t m32 = vdupq_n_s8(-32);
};

inline void qx_0_q8_0_dot(const int8x16_t * qx, const int8_t * qy, int32x4_t& sumi1, int32x4_t& sumi2) {
    auto y = vld1q_s8_x2(qy);
    sumi1 = sumi2 = vdupq_n_s32(0);
    sumi1 = vdotq_laneq_s32(sumi1, qx[0], y.val[0], 0);
    sumi2 = vdotq_laneq_s32(sumi2, qx[1], y.val[0], 0);
    sumi1 = vdotq_laneq_s32(sumi1, qx[2], y.val[0], 1);
    sumi2 = vdotq_laneq_s32(sumi2, qx[3], y.val[0], 1);
    sumi1 = vdotq_laneq_s32(sumi1, qx[4], y.val[0], 2);
    sumi2 = vdotq_laneq_s32(sumi2, qx[5], y.val[0], 2);
    sumi1 = vdotq_laneq_s32(sumi1, qx[6], y.val[0], 3);
    sumi2 = vdotq_laneq_s32(sumi2, qx[7], y.val[0], 3);
    sumi1 = vdotq_laneq_s32(sumi1, qx[8+0], y.val[1], 0);
    sumi2 = vdotq_laneq_s32(sumi2, qx[8+1], y.val[1], 0);
    sumi1 = vdotq_laneq_s32(sumi1, qx[8+2], y.val[1], 1);
    sumi2 = vdotq_laneq_s32(sumi2, qx[8+3], y.val[1], 1);
    sumi1 = vdotq_laneq_s32(sumi1, qx[8+4], y.val[1], 2);
    sumi2 = vdotq_laneq_s32(sumi2, qx[8+5], y.val[1], 2);
    sumi1 = vdotq_laneq_s32(sumi1, qx[8+6], y.val[1], 3);
    sumi2 = vdotq_laneq_s32(sumi2, qx[8+7], y.val[1], 3);
}

template <int nrc_y>
void mul_mat_q8_0_r8_q8_0(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%8 == 0);
    Q8<nrc_y, block_q8_0_x4> q8(info);
    int nb = n / QK8_0;
    float32x4_t acc[2*nrc_y] = {};
    int8x16_t qx[16];
    float d8[4*nrc_y];
    for (int ix = 0; ix < nrc_x; ix += 8) {
        const block_q8_0_r8 * iq8 = (const block_q8_0_r8 *)((const char *)vx + ix*bx);
        for (int ib4 = 0; ib4 < nb/4; ++ib4) {
            for (int iy = 0; iy < nrc_y; ++iy) {
                vst1q_f32(d8+4*iy, vcvt_f32_f16(vld1_f16((const float16_t *)q8.y[iy][ib4].d)));
            }
            for (int k = 0; k < 4; ++k) {
                auto scales16 = vld1q_f16((const float16_t *)iq8[4*ib4+k].d);
                auto scales1 = vcvt_f32_f16(vget_low_f16 (scales16));
                auto scales2 = vcvt_f32_f16(vget_high_f16(scales16));
                for (int j = 0; j < 16; ++j) qx[j] = vld1q_s8(iq8[4*ib4+k].qs + 16*j);
                int32x4_t sumi1, sumi2;
                for (int iy = 0; iy < nrc_y; ++iy) {
                    qx_0_q8_0_dot(qx, q8.y[iy][ib4].qs+32*k, sumi1, sumi2);
                    auto dy = vdupq_n_f32(d8[4*iy+k]);
                    acc[2*iy+0] = vfmaq_f32(acc[2*iy+0], vmulq_f32(scales1, dy), vcvtq_f32_s32(sumi1));
                    acc[2*iy+1] = vfmaq_f32(acc[2*iy+1], vmulq_f32(scales2, dy), vcvtq_f32_s32(sumi2));
                }
            }
        }
        for (int ib = 4*(nb/4); ib < nb; ++ib) {
            auto scales16 = vld1q_f16((const float16_t *)iq8[ib].d);
            auto scales1 = vcvt_f32_f16(vget_low_f16 (scales16));
            auto scales2 = vcvt_f32_f16(vget_high_f16(scales16));
            for (int j = 0; j < 16; ++j) qx[j] = vld1q_s8(iq8[ib].qs + 16*j);
            int32x4_t sumi1, sumi2;
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto qy = (const block_q8_0 *)q8.y[iy];
                qx_0_q8_0_dot(qx, qy[ib].qs, sumi1, sumi2);
                auto dy = vdupq_n_f32(GGML_FP16_TO_FP32(qy[ib].d));
                acc[2*iy+0] = vfmaq_f32(acc[2*iy+0], vmulq_f32(scales1, dy), vcvtq_f32_s32(sumi1));
                acc[2*iy+1] = vfmaq_f32(acc[2*iy+1], vmulq_f32(scales2, dy), vcvtq_f32_s32(sumi2));
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix+0, iy, acc[2*iy+0]);
            info.store(ix+4, iy, acc[2*iy+1]);
            acc[2*iy] = acc[2*iy+1] = vdupq_n_f32(0.f);
        }
    }
}

template <int nrc_y>
void mul_mat_iq3_ks_r16_q8_0(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%16 == 0);
    Q8<nrc_y, block_q8_0_x4> q8(info);
    auto table = vld1q_s8(iq3nl_values);
    static const int8_t k_shifts[8] = {4, 3, 2, 1, 0, -1, -2, -3};
    static const int8_t k_t_shifts[16] = { 3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0};
    auto shifts = vld1_s8(k_shifts);
    auto t_shifts = vld1q_s8(k_t_shifts);
    auto m3 = vdupq_n_u8(0x3);
    auto m4 = vdupq_n_u8(0x4);
    int nb = n / QK8_0;
    float32x4_t acc[2*nrc_y] = {};
    int8x16_t qx[16];
    float d8[4*nrc_y];
    auto make_scales = [&shifts] (const block_iq3_ks_r16 & iq3, const float32x4x2_t & d4, int ip) {
        auto sl8 = vld1_u8(iq3.scales);
        sl8 = ip == 0 ? vand_u8(sl8, vdup_n_u8(0xf)) : vshr_n_u8(sl8, 4);
        auto eptr = (const uint8_t *)&iq3.extra;
        auto sh8 = vdup_n_u8(eptr[ip]);
        sh8 = vand_u8(vshl_u8(sh8, shifts), vdup_n_u8(0x10));
        auto scales16 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vorr_u8(sl8, sh8))), vdupq_n_s16(16));
        float32x4x2_t scales = { vmulq_f32(d4.val[0], vcvtq_f32_s32(vmovl_s16(vget_low_s16(scales16)))),
                                 vmulq_f32(d4.val[1], vcvtq_f32_s32(vmovl_s16(vget_high_s16(scales16)))) };
        return scales;
    };
    auto make_quants = [&qx, &t_shifts, &table, &m3, &m4] (const block_iq3_ks_r16 & iq3, int ip) {
        auto eptr = (const uint8_t *)&iq3.extra;
        auto shbits = vdupq_n_u8(eptr[ip+2]);
        auto qshl = vandq_u8(vshlq_u8(shbits, t_shifts), vdupq_n_u8(8));
        auto qshh = vandq_u8(vshlq_u8(vshrq_n_u8(shbits, 4), t_shifts), vdupq_n_u8(8));
        auto hbits = vld1q_u8_x2(iq3.qh + 32*ip);
        for (int j = 0; j < 2; ++j) {
            auto lbits = vld1q_u8_x2(iq3.qs + 32*ip + 64*j);
            qx[8*j+0] = vqtbl1q_s8(table, vaddq_u8(vorrq_u8(vandq_u8(           lbits.val[0],     m3), vandq_u8(vshlq_n_u8(hbits.val[0], 2), m4)), qshl));
            qx[8*j+2] = vqtbl1q_s8(table, vaddq_u8(vorrq_u8(vandq_u8(vshrq_n_u8(lbits.val[0], 2), m3), vandq_u8(vshlq_n_u8(hbits.val[0], 1), m4)), qshl));
            qx[8*j+4] = vqtbl1q_s8(table, vaddq_u8(vorrq_u8(vandq_u8(vshrq_n_u8(lbits.val[0], 4), m3), vandq_u8(           hbits.val[0],     m4)), qshl));
            qx[8*j+6] = vqtbl1q_s8(table, vaddq_u8(vorrq_u8(vandq_u8(vshrq_n_u8(lbits.val[0], 6), m3), vandq_u8(vshrq_n_u8(hbits.val[0], 1), m4)), qshl));
            qx[8*j+1] = vqtbl1q_s8(table, vaddq_u8(vorrq_u8(vandq_u8(           lbits.val[1],     m3), vandq_u8(vshlq_n_u8(hbits.val[1], 2), m4)), qshh));
            qx[8*j+3] = vqtbl1q_s8(table, vaddq_u8(vorrq_u8(vandq_u8(vshrq_n_u8(lbits.val[1], 2), m3), vandq_u8(vshlq_n_u8(hbits.val[1], 1), m4)), qshh));
            qx[8*j+5] = vqtbl1q_s8(table, vaddq_u8(vorrq_u8(vandq_u8(vshrq_n_u8(lbits.val[1], 4), m3), vandq_u8(           hbits.val[1],     m4)), qshh));
            qx[8*j+7] = vqtbl1q_s8(table, vaddq_u8(vorrq_u8(vandq_u8(vshrq_n_u8(lbits.val[1], 6), m3), vandq_u8(vshrq_n_u8(hbits.val[1], 1), m4)), qshh));
            hbits.val[0] = vshrq_n_u8(hbits.val[0], 4);
            hbits.val[1] = vshrq_n_u8(hbits.val[1], 4);
        }
    };
    for (int ix = 0; ix < nrc_x; ix += 16) {
        auto dptr = (const float *)((const char *)vx + ix*bx);
        auto iq3 = (const block_iq3_ks_r16 *)(dptr + 16);
        for (int ip = 0; ip < 2; ++ip) {
        auto d4 = vld1q_f32_x2(dptr + 8*ip);
        for (int ib4 = 0; ib4 < nb/4; ++ib4) {
            for (int iy = 0; iy < nrc_y; ++iy) {
                vst1q_f32(d8+4*iy, vcvt_f32_f16(vld1_f16((const float16_t *)q8.y[iy][ib4].d)));
            }
            for (int k = 0; k < 4; ++k) {
                auto scales = make_scales(iq3[4*ib4+k], d4, ip);
                make_quants(iq3[4*ib4+k], ip);
                int32x4_t sumi1, sumi2;
                for (int iy = 0; iy < nrc_y; ++iy) {
                    qx_0_q8_0_dot(qx, q8.y[iy][ib4].qs+32*k, sumi1, sumi2);
                    auto dy = vdupq_n_f32(d8[4*iy+k]);
                    acc[2*iy+0] = vfmaq_f32(acc[2*iy+0], vmulq_f32(scales.val[0], dy), vcvtq_f32_s32(sumi1));
                    acc[2*iy+1] = vfmaq_f32(acc[2*iy+1], vmulq_f32(scales.val[1], dy), vcvtq_f32_s32(sumi2));
                }
            }
        }
        for (int ib = 4*(nb/4); ib < nb; ++ib) {
            auto scales = make_scales(iq3[ib], d4, ip);
            make_quants(iq3[ib], ip);
            int32x4_t sumi1, sumi2;
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto qy = (const block_q8_0 *)q8.y[iy];
                qx_0_q8_0_dot(qx, qy[ib].qs, sumi1, sumi2);
                auto dy = vdupq_n_f32(GGML_FP16_TO_FP32(qy[ib].d));
                acc[2*iy+0] = vfmaq_f32(acc[2*iy+0], vmulq_f32(scales.val[0], dy), vcvtq_f32_s32(sumi1));
                acc[2*iy+1] = vfmaq_f32(acc[2*iy+1], vmulq_f32(scales.val[1], dy), vcvtq_f32_s32(sumi2));
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix+0+8*ip, iy, acc[2*iy+0]);
            info.store(ix+4+8*ip, iy, acc[2*iy+1]);
            acc[2*iy] = acc[2*iy+1] = vdupq_n_f32(0.f);
        }
        }
    }
}

template <typename Dequant, int nrc_y>
inline void mul_mat_iqX_ks_r16_q8_0(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%16 == 0);
    Q8<nrc_y, block_q8_0_x4> q8(info);
    Dequant deq;
    int nb = n / QK8_0;
    float32x4_t acc[2*nrc_y] = {};
    int8x16_t qx[16];
    float d8[4*nrc_y];
    for (int ix = 0; ix < nrc_x; ix += 16) {
        auto dptr = (const float *)((const char *)vx + ix*bx);
        auto iq = (const typename Dequant::type *)(dptr + 16);
        for (int ip = 0; ip < 2; ++ip) {
        auto d4 = vld1q_f32_x2(dptr + 8*ip);
        for (int ib4 = 0; ib4 < nb/4; ++ib4) {
            for (int iy = 0; iy < nrc_y; ++iy) {
                vst1q_f32(d8+4*iy, vcvt_f32_f16(vld1_f16((const float16_t *)q8.y[iy][ib4].d)));
            }
            for (int k = 0; k < 4; ++k) {
                float32x4_t scalesl, scalesh;
                deq.prepare(iq[4*ib4+k], ip, d4, scalesl, scalesh, qx);
                int32x4_t sumi1, sumi2;
                for (int iy = 0; iy < nrc_y; ++iy) {
                    qx_0_q8_0_dot(qx, q8.y[iy][ib4].qs+32*k, sumi1, sumi2);
                    auto dy = vdupq_n_f32(d8[4*iy+k]);
                    acc[2*iy+0] = vfmaq_f32(acc[2*iy+0], vmulq_f32(scalesl, dy), vcvtq_f32_s32(sumi1));
                    acc[2*iy+1] = vfmaq_f32(acc[2*iy+1], vmulq_f32(scalesh, dy), vcvtq_f32_s32(sumi2));
                }
            }
        }
        for (int ib = 4*(nb/4); ib < nb; ++ib) {
            float32x4_t scalesl, scalesh;
            deq.prepare(iq[ib], ip, d4, scalesl, scalesh, qx);
            int32x4_t sumi1, sumi2;
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto yb = (const block_q8_0 *)q8.y[iy];
                qx_0_q8_0_dot(qx, yb[ib].qs, sumi1, sumi2);
                auto dy = vdupq_n_f32(GGML_FP16_TO_FP32(yb[ib].d));
                acc[2*iy+0] = vfmaq_f32(acc[2*iy+0], vmulq_f32(scalesl, dy), vcvtq_f32_s32(sumi1));
                acc[2*iy+1] = vfmaq_f32(acc[2*iy+1], vmulq_f32(scalesh, dy), vcvtq_f32_s32(sumi2));
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix+0+8*ip, iy, acc[2*iy+0]);
            info.store(ix+4+8*ip, iy, acc[2*iy+1]);
            acc[2*iy] = acc[2*iy+1] = vdupq_n_f32(0.f);
        }
        }
    }
}

struct DequantIQ4KS {
    using type = block_iq4_ks_r16;
    const int8x16_t table = load_table();
    const uint8x16_t   m4 = vdupq_n_u8(0xf);
    static int8x16_t load_table() { return vld1q_s8(iq4k_values); }
    inline void prepare(const type & iq, int ip, const float32x4x2_t & d4, float32x4_t & scalesl, float32x4_t & scalesh,
            int8x16_t * qx) const {
        auto sas16 = vmovl_u8(vld1_u8(iq.scales + 8*ip));
        auto sas32l = vmovl_u16(vget_low_u16(sas16));
        auto sas32h = vmovl_u16(vget_high_u16(sas16));
        auto one = vdupq_n_u32(1);
        auto shiftl = vceqq_u32(vandq_u32(sas32l, one), one);
        auto shifth = vceqq_u32(vandq_u32(sas32h, one), one);
        auto addl = vreinterpretq_s8_u8(vandq_u8(vdupq_n_u8(4), vreinterpretq_u8_u32(shiftl)));
        auto addh = vreinterpretq_s8_u8(vandq_u8(vdupq_n_u8(4), vreinterpretq_u8_u32(shifth)));
        sas32l = vandq_u32(sas32l, vdupq_n_u32(254));
        sas32h = vandq_u32(sas32h, vdupq_n_u32(254));
        scalesl = vmulq_f32(d4.val[0], vcvtq_f32_s32(vsubq_s32(vreinterpretq_s32_u32(sas32l), vdupq_n_s32(127))));
        scalesh = vmulq_f32(d4.val[1], vcvtq_f32_s32(vsubq_s32(vreinterpretq_s32_u32(sas32h), vdupq_n_s32(127))));
        for (int j = 0; j < 4; ++j) {
            auto bits = vld1q_u8_x2(iq.qs + 32*ip + 64*j);
            qx[2*j+0] = vaddq_s8(vqtbl1q_s8(table, vandq_u8 (bits.val[0], m4)), addl);
            qx[2*j+8] = vaddq_s8(vqtbl1q_s8(table, vshrq_n_u8(bits.val[0], 4)), addl);
            qx[2*j+1] = vaddq_s8(vqtbl1q_s8(table, vandq_u8 (bits.val[1], m4)), addh);
            qx[2*j+9] = vaddq_s8(vqtbl1q_s8(table, vshrq_n_u8(bits.val[1], 4)), addh);
        }
    }
};

struct DequantIQ5KS {
    using type = block_iq5_ks_r16;
    const int8x16x2_t table = load_table();
    const uint8x16_t     m4 = vdupq_n_u8(0xf);
    const uint8x16_t hmask  = vdupq_n_u8(0x10);
    static int8x16x2_t load_table() { return vld1q_s8_x2(iq5nl_values); }
    inline void prepare(const type & iq, int ip, const float32x4x2_t & d4, float32x4_t & scalesl, float32x4_t & scalesh,
            int8x16_t * qx) const {
        auto sas16 = vmovl_u8(vld1_u8(iq.scales + 8*ip));
        auto sas32l = vmovl_u16(vget_low_u16(sas16));
        auto sas32h = vmovl_u16(vget_high_u16(sas16));
        auto one = vdupq_n_u32(1);
        auto shiftl = vceqq_u32(vandq_u32(sas32l, one), one);
        auto shifth = vceqq_u32(vandq_u32(sas32h, one), one);
        auto addl = vreinterpretq_s8_u8(vandq_u8(vdupq_n_u8(2), vreinterpretq_u8_u32(shiftl)));
        auto addh = vreinterpretq_s8_u8(vandq_u8(vdupq_n_u8(2), vreinterpretq_u8_u32(shifth)));
        sas32l = vandq_u32(sas32l, vdupq_n_u32(254));
        sas32h = vandq_u32(sas32h, vdupq_n_u32(254));
        scalesl = vmulq_f32(d4.val[0], vcvtq_f32_s32(vsubq_s32(vreinterpretq_s32_u32(sas32l), vdupq_n_s32(127))));
        scalesh = vmulq_f32(d4.val[1], vcvtq_f32_s32(vsubq_s32(vreinterpretq_s32_u32(sas32h), vdupq_n_s32(127))));
        auto hbits = vld1q_u8_x2(iq.qh + 32*ip);
        for (int j = 0; j < 4; ++j) {
            auto bits = vld1q_u8_x2(iq.qs + 32*ip + 64*j);
            qx[2*j+0] = vandq_u8 (bits.val[0], m4);
            qx[2*j+1] = vandq_u8 (bits.val[1], m4);
            qx[2*j+8] = vshrq_n_u8(bits.val[0], 4);
            qx[2*j+9] = vshrq_n_u8(bits.val[1], 4);
            qx[2*j+0] = vorrq_u8(qx[2*j+0], vandq_u8(hmask, vshlq_n_u8(hbits.val[0], 4)));
            qx[2*j+1] = vorrq_u8(qx[2*j+1], vandq_u8(hmask, vshlq_n_u8(hbits.val[1], 4)));
            qx[2*j+8] = vorrq_u8(qx[2*j+8], vandq_u8(hmask, hbits.val[0]));
            qx[2*j+9] = vorrq_u8(qx[2*j+9], vandq_u8(hmask, hbits.val[1]));
            qx[2*j+0] = vaddq_s8(vqtbl2q_s8(table, qx[2*j+0]), addl);
            qx[2*j+1] = vaddq_s8(vqtbl2q_s8(table, qx[2*j+1]), addh);
            qx[2*j+8] = vaddq_s8(vqtbl2q_s8(table, qx[2*j+8]), addl);
            qx[2*j+9] = vaddq_s8(vqtbl2q_s8(table, qx[2*j+9]), addh);
            hbits.val[0] = vshrq_n_u8(hbits.val[0], 1);
            hbits.val[1] = vshrq_n_u8(hbits.val[1], 1);
        }
    }
};

template <int nrc_y>
void mul_mat_iq4_ks_r16_q8_0(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    mul_mat_iqX_ks_r16_q8_0<DequantIQ4KS, nrc_y>(n, vx, bx, info, nrc_x);
}

template <int nrc_y>
void mul_mat_iq5_ks_r16_q8_0(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    mul_mat_iqX_ks_r16_q8_0<DequantIQ5KS, nrc_y>(n, vx, bx, info, nrc_x);
}

typedef struct {
    ggml_half d[16];
    int8_t    qs[256];
} block_q8_1_r8;

template <int nrc_y>
void mul_mat_q8_1_r8_q8_2(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%8 == 0);
    Q8<nrc_y, block_q8_2_x4> q8(info);
    int nb = n / QK8_0;
    float32x4_t acc[2*nrc_y] = {};
    int8x16_t qx[16];
    float d8[8*nrc_y];
    for (int ix = 0; ix < nrc_x; ix += 8) {
        const block_q8_1_r8 * iq8 = (const block_q8_1_r8 *)((const char *)vx + ix*bx);
        for (int ib4 = 0; ib4 < nb/4; ++ib4) {
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto ds = load_scales_and_sums(q8.y[iy][ib4].d);
                vst1q_f32(d8+8*iy+0, ds.val[0]);
                vst1q_f32(d8+8*iy+4, ds.val[1]);
            }
            for (int k = 0; k < 4; ++k) {
                auto scales16 = vld1q_f16((const float16_t *)iq8[4*ib4+k].d);
                auto scales1 = vcvt_f32_f16(vget_low_f16 (scales16));
                auto scales2 = vcvt_f32_f16(vget_high_f16(scales16));
                auto m16 = vld1q_f16((const float16_t *)iq8[4*ib4+k].d+8);
                auto m1 = vcvt_f32_f16(vget_low_f16 (m16));
                auto m2 = vcvt_f32_f16(vget_high_f16(m16));
                for (int j = 0; j < 16; ++j) qx[j] = vld1q_s8(iq8[4*ib4+k].qs + 16*j);
                int32x4_t sumi1, sumi2;
                _Pragma("GCC unroll 8")
                for (int iy = 0; iy < nrc_y; ++iy) {
                    qx_0_q8_0_dot(qx, q8.y[iy][ib4].qs+32*k, sumi1, sumi2);
                    auto dy = vdupq_n_f32(d8[8*iy+k]);
                    auto sy = vdupq_n_f32(d8[8*iy+k+4]);
                    acc[2*iy+0] = vfmaq_f32(acc[2*iy+0], dy, vfmaq_f32(vmulq_f32(m1, sy), scales1, vcvtq_f32_s32(sumi1)));
                    acc[2*iy+1] = vfmaq_f32(acc[2*iy+1], dy, vfmaq_f32(vmulq_f32(m2, sy), scales2, vcvtq_f32_s32(sumi2)));
                }
            }
        }
        for (int ib = 4*(nb/4); ib < nb; ++ib) {
            auto scales16 = vld1q_f16((const float16_t *)iq8[ib].d);
            auto scales1 = vcvt_f32_f16(vget_low_f16 (scales16));
            auto scales2 = vcvt_f32_f16(vget_high_f16(scales16));
            auto m16 = vld1q_f16((const float16_t *)iq8[ib].d+8);
            auto m1 = vcvt_f32_f16(vget_low_f16 (m16));
            auto m2 = vcvt_f32_f16(vget_high_f16(m16));
            for (int j = 0; j < 16; ++j) qx[j] = vld1q_s8(iq8[ib].qs + 16*j);
            int32x4_t sumi1, sumi2;
            _Pragma("GCC unroll 8")
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto qy = (const block_q8_2 *)q8.y[iy];
                qx_0_q8_0_dot(qx, qy[ib].qs, sumi1, sumi2);
                float d = GGML_BF16_TO_FP32(ggml_bf16_t{qy[ib].d});
                auto dy = vdupq_n_f32(d);
                acc[2*iy+0] = vfmaq_f32(acc[2*iy+0], vmulq_f32(scales1, dy), vcvtq_f32_s32(sumi1));
                acc[2*iy+1] = vfmaq_f32(acc[2*iy+1], vmulq_f32(scales2, dy), vcvtq_f32_s32(sumi2));
                auto my = vdupq_n_f32(d*(int16_t)qy[ib].s);
                acc[2*iy+0] = vfmaq_f32(acc[2*iy+0], m1, my);
                acc[2*iy+1] = vfmaq_f32(acc[2*iy+1], m2, my);
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix+0, iy, acc[2*iy+0]);
            info.store(ix+4, iy, acc[2*iy+1]);
            acc[2*iy] = acc[2*iy+1] = vdupq_n_f32(0.f);
        }
    }
}

struct DeqQ40 {
    const int8x16_t m8  = vdupq_n_s8(-8);
    const uint8x16_t ml = vdupq_n_s8(0xf);
    inline int8x16x2_t dequant(const block_q4_0& x) const {
        auto bits = vld1q_u8(x.qs);
        return { vaddq_s8(vreinterpretq_s8_u8(vandq_u8(bits, ml)), m8), vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(bits, 4)), m8) };
    }
};

struct DeqQ41 {
    const uint8x16_t ml = vdupq_n_s8(0xf);
    inline int8x16x2_t dequant(const block_q4_1& x) const {
        auto bits = vld1q_u8(x.qs);
        return { vreinterpretq_s8_u8(vandq_u8(bits, ml)), vreinterpretq_s8_u8(vshrq_n_u8(bits, 4)) };
    }
};

struct DeqIQ4NL {
    const int8x16_t mt  = load_values();
    const uint8x16_t ml = vdupq_n_s8(0xf);
    inline int8x16x2_t dequant(const block_iq4_nl& x) const {
        auto bits = vld1q_u8(x.qs);
        return { vqtbl1q_s8(mt, vandq_u8(bits, ml)), vqtbl1q_s8(mt, vshrq_n_u8(bits, 4)) };
    }
    static inline int8x16_t load_values() { return vld1q_s8(iq4k_values); }
};

struct DeqMXFP4 {
    const int8x16_t mt  = load_values();
    const uint8x16_t ml = vdupq_n_s8(0xf);
    inline int8x16x2_t dequant(const block_mxfp4& x) const {
        auto bits = vld1q_u8(x.qs);
        return { vqtbl1q_s8(mt, vandq_u8(bits, ml)), vqtbl1q_s8(mt, vshrq_n_u8(bits, 4)) };
    }
    static inline int8x16_t load_values() { return vld1q_s8(kvalues_mxfp4); }
};

struct DeqQ50 {

    inline int8x16x2_t dequant(const block_q5_0& x) const {
        int8x16x2_t r;
        bits.prepare1(x.qs, r.val);
        auto qh = x.qh;
        r.val[0] = vreinterpretq_s8_u8(vorrq_u8(vreinterpretq_u8_s8(r.val[0]), vandq_u8(mh, hbits.to_negated_bytes(qh+0))));
        r.val[1] = vreinterpretq_s8_u8(vorrq_u8(vreinterpretq_u8_s8(r.val[1]), vandq_u8(mh, hbits.to_negated_bytes(qh+2))));
        return r;
    }

    Q4LegacyBits bits;
    HighBit5Legacy hbits;
    const uint8x16_t mh = vdupq_n_u8(0xf0);
};

struct DeqQ51 {

    inline int8x16x2_t dequant(const block_q5_1& x) const {
        int8x16x2_t r;
        bits.prepare1(x.qs, r.val);
        auto qh = x.qh;
        r.val[0] = vreinterpretq_s8_u8(vorrq_u8(vreinterpretq_u8_s8(r.val[0]), vandq_u8(mh, hbits.to_bytes(qh+0))));
        r.val[1] = vreinterpretq_s8_u8(vorrq_u8(vreinterpretq_u8_s8(r.val[1]), vandq_u8(mh, hbits.to_bytes(qh+2))));
        return r;
    }

    Q4LegacyBits bits;
    HighBit5Legacy hbits;
    const uint8x16_t mh = vdupq_n_u8(0x10);
};

struct DeqQ60 {

    inline int8x16x2_t dequant(const block_q6_0& x) const {
        int8x16x2_t r;
        bits.prepare1(x.qs, r.val);
        auto qh8 = vld1_u8(x.qh);
        auto qh  = vcombine_u8(vshl_n_u8(qh8, 4), qh8);
        r.val[0] = vaddq_s8(vorrq_u8(r.val[0], vandq_u8(qh, hmask)), m32);
        r.val[1] = vaddq_s8(vorrq_u8(r.val[1], vandq_u8(vshrq_n_u8(qh, 2), hmask)), m32);
        return r;
    }

    Q4LegacyBits bits;
    const int8x16_t m32 = vdupq_n_s8(-32);
    const uint8x16_t hmask = vdupq_n_u8(0x30);
};

struct DeqQ80 {
    inline int8x16x2_t dequant(const block_q8_0& x) const {
        return vld1q_s8_x2(x.qs);
    }
};

template <typename Block, typename Dequantizer>
void iqk_convert_qX_q80_r8(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    GGML_ASSERT(n%QK4_0 == 0);
    GGML_ASSERT(nrc_x%8 == 0);

    const int nb = n/QK8_0;

    block_q8_0_r8 * y = (block_q8_0_r8 *)vy;

    const Block * x8[8];

    uint32_t block[8];

    Dequantizer deq;

    for (int ix = 0; ix < nrc_x; ix += 8) {

        for (int k = 0; k < 8; ++k) x8[k] = (const Block *)((const char *)vx + (ix + k)*bx);

        for (int i = 0; i < nb; ++i) {
            for (int k = 0; k < 8; ++k) {
                if constexpr (std::is_same_v<Dequantizer, DeqMXFP4>) {
                    y[i].d[k] = GGML_FP32_TO_FP16(GGML_E8M0_TO_FP32_HALF(x8[k][i].e));
                } else {
                    y[i].d[k] = x8[k][i].d;
                }
                vst1q_s8_x2((int8_t *)block, deq.dequant(x8[k][i]));
                auto qs = (uint32_t *)y[i].qs;
                for (int l = 0; l < 4; ++l) {
                    qs[8*l + k +  0] = block[l + 0];
                    qs[8*l + k + 32] = block[l + 4];
                }
            }
        }
        y += nb;
    }
}

template <typename Block, typename Dequantizer>
void iqk_convert_qX_1_q8_1_r8(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    GGML_ASSERT(n%QK4_0 == 0);
    GGML_ASSERT(nrc_x%8 == 0);

    const int nb = n/QK8_0;

    block_q8_1_r8 * y = (block_q8_1_r8 *)vy;

    const Block * x8[8];

    uint32_t block[8];

    Dequantizer deq;

    for (int ix = 0; ix < nrc_x; ix += 8) {

        for (int k = 0; k < 8; ++k) x8[k] = (const Block *)((const char *)vx + (ix + k)*bx);

        for (int i = 0; i < nb; ++i) {
            for (int k = 0; k < 8; ++k) {
                y[i].d[k+0] = x8[k][i].d;
                y[i].d[k+8] = x8[k][i].m;
                vst1q_s8_x2((int8_t *)block, deq.dequant(x8[k][i]));
                auto qs = (uint32_t *)y[i].qs;
                for (int l = 0; l < 4; ++l) {
                    qs[8*l + k +  0] = block[l + 0];
                    qs[8*l + k + 32] = block[l + 4];
                }
            }
        }
        y += nb;
    }
}

template <int nrc_y>
static void mul_mat_q2_0_q8_0_x4(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    Q8<nrc_y, block_q8_0_x4> q8(info);
    const int nb = n/64;

    const int8_t k_shifts[16] = {0, -2, -4, -6, 0, -2, -4, -6, 0, -2, -4, -6, 0, -2, -4, -6};
    const uint8_t k_shuff[64] = {0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3, 4,4,4,4, 5,5,5,5, 6,6,6,6, 7,7,7,7,
                                 8,8,8,8, 9,9,9,9, 10,10,10,10, 11,11,11,11, 12,12,12,12, 13,13,13,13, 14,14,14,14, 15,15,15,15};
    const auto mask   = vdupq_n_u8(0x3);
    const auto one    = vdupq_n_s8(1);
    const auto shifts = vld1q_s8(k_shifts);
    const auto shuff  = vld1q_u8_x4(k_shuff);

    int8x16_t qx[8];

    float32x4_t acc[nrc_y] = {};

    for (int ix = 0; ix < nrc_x; ++ix) {
        auto q2 = (const block_q2_0 *)((const char *)vx + ix*bx);
        for (int ib = 0; ib < nb/2; ++ib) {
            float dx1 = GGML_FP16_TO_FP32(q2[2*ib+0].d);
            float dx2 = GGML_FP16_TO_FP32(q2[2*ib+1].d);
            float32x4_t dx = {dx1, dx1, dx2, dx2};

            auto bits = vld1q_u8(q2[2*ib+0].qs);
            qx[0] = vqtbl1q_u8(bits, shuff.val[0]);
            qx[1] = vqtbl1q_u8(bits, shuff.val[1]);
            qx[2] = vqtbl1q_u8(bits, shuff.val[2]);
            qx[3] = vqtbl1q_u8(bits, shuff.val[3]);

            bits = vld1q_u8(q2[2*ib+1].qs);
            qx[4] = vqtbl1q_u8(bits, shuff.val[0]);
            qx[5] = vqtbl1q_u8(bits, shuff.val[1]);
            qx[6] = vqtbl1q_u8(bits, shuff.val[2]);
            qx[7] = vqtbl1q_u8(bits, shuff.val[3]);

            for (int k = 0; k < 8; ++k) qx[k] = vsubq_s8(vandq_u8(vshlq_u8(qx[k], shifts), mask), one);

            //auto bits1 = vmovl_u8(vld1_u8(q2[2*ib+0].qs+0));
            //auto bits2 = vmovl_u8(vld1_u8(q2[2*ib+0].qs+8));
            //qx[0] = vmovl_u16(vget_low_u16(bits1));
            //qx[1] = vmovl_u16(vget_high_u16(bits1));
            //qx[2] = vmovl_u16(vget_low_u16(bits2));
            //qx[3] = vmovl_u16(vget_high_u16(bits2));

            //bits1 = vmovl_u8(vld1_u8(q2[2*ib+1].qs+0));
            //bits2 = vmovl_u8(vld1_u8(q2[2*ib+1].qs+8));
            //qx[4] = vmovl_u16(vget_low_u16(bits1));
            //qx[5] = vmovl_u16(vget_high_u16(bits1));
            //qx[6] = vmovl_u16(vget_low_u16(bits2));
            //qx[7] = vmovl_u16(vget_high_u16(bits2));
            //for (int k = 0; k < 8; ++k) qx[k] = vsubq_s8(vandq_u8(vshlq_u8(qx[k], shifts), mask), one);

            for (int iy = 0; iy < nrc_y; ++iy) {
                //auto sum = sum_4_blocks(qx, q8.y[iy][ib].qs);
                auto y0 = vld1q_s8_x2(q8.y[iy][ib].qs +  0);
                auto p0 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), qx[0], y0.val[0]), qx[1], y0.val[1]);
                auto y1 = vld1q_s8_x2(q8.y[iy][ib].qs + 32);
                auto p1 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), qx[2], y1.val[0]), qx[3], y1.val[1]);
                auto y2 = vld1q_s8_x2(q8.y[iy][ib].qs + 64);
                auto p2 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), qx[4], y2.val[0]), qx[5], y2.val[1]);
                auto y3 = vld1q_s8_x2(q8.y[iy][ib].qs + 96);
                auto p3 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), qx[6], y3.val[0]), qx[7], y3.val[1]);
                auto p01 = vpaddq_s32(p0, p1); // 0,0, 1,1
                auto p23 = vpaddq_s32(p2, p3); // 2,2, 3,3
                auto sum = vpaddq_s32(p01, p23); // 0,1,2,3
                acc[iy]  = vfmaq_f32(acc[iy], vmulq_f32(dx, vcvt_f32_f16(vld1_f16((const float16_t *)q8.y[iy][ib].d))), vcvtq_f32_s32(sum));
            }
        }
        for (int ib = 2*(nb/2); ib < nb; ++ib) {
            float dx = GGML_FP16_TO_FP32(q2[ib].d);
            auto bits = vld1q_u8(q2[ib].qs);
            qx[0] = vqtbl1q_u8(bits, shuff.val[0]);
            qx[1] = vqtbl1q_u8(bits, shuff.val[1]);
            qx[2] = vqtbl1q_u8(bits, shuff.val[2]);
            qx[3] = vqtbl1q_u8(bits, shuff.val[3]);
            for (int k = 0; k < 4; ++k) qx[k] = vsubq_s8(vandq_u8(vshlq_u8(qx[k], shifts), mask), one);
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto yb = (const block_q8_0 *)(q8.y[iy] + nb/2);
                auto y0 = vld1q_s8_x2(yb[0].qs);
                auto p0 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), qx[0], y0.val[0]), qx[1], y0.val[1]);
                auto y1 = vld1q_s8_x2(yb[1].qs);
                auto p1 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), qx[2], y1.val[0]), qx[3], y1.val[1]);
                auto d1 = dx*GGML_FP16_TO_FP32(yb[0].d);
                auto d2 = dx*GGML_FP16_TO_FP32(yb[1].d);
                auto p01 = vpaddq_s32(p0, p1); // 0, 0, 1, 1
                acc[iy]  = vfmaq_f32(acc[iy], float32x4_t{d1, d1, d2, d2}, vcvtq_f32_s32(p01));
            }

        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix, iy, vaddvq_f32(acc[iy]));
            acc[iy] = vdupq_n_f32(0.0f);
        }
    }
}

struct DeqNVFP4 {
    static inline int8x16_t load_values() { return vld1q_s8(kvalues_mxfp4); }
    const int8x16_t  values = load_values();
    const uint8x16_t m4     = vdupq_n_u8(0xf);
    inline void dequant(const block_nvfp4& x, int8x16_t * q) const {
        for (int k = 0; k < 2; ++k) {
            auto bits = vld1q_u8(x.qs + 16*k);
            auto lo = vreinterpretq_u64_u8(vandq_u8(bits, m4));
            auto hi = vreinterpretq_u64_u8(vshrq_n_u8(bits, 4));
            q[2*k+0] = vqtbl1q_s8(values, vreinterpretq_u8_u64(vzip1q_u64(lo, hi)));
            q[2*k+1] = vqtbl1q_s8(values, vreinterpretq_u8_u64(vzip2q_u64(lo, hi)));
        }
    }
    inline float32x4_t scales(const block_nvfp4& x) const {
        uint32_t aux32; std::memcpy(&aux32, x.d, 4);
        return vcvt_f32_f16(vreinterpret_f16_u16(vshl_n_u16(vget_low_u16(vmovl_u8(vcreate_u8(aux32))), 7)));
    }
    inline float scale(const int8x16_t * q, const uint8_t * sb, float s1, float s2, float * c) const {
        return nvfp4_requant_scale(sb, s1, s2, vmaxvq_u8(vreinterpretq_u8_s8(vabsq_s8(q[0]))), vmaxvq_u8(vreinterpretq_u8_s8(vabsq_s8(q[1]))), c);
    }
    inline void requant(const int8x16_t * q, const float * cs, int8_t * out) const {
        for (int h = 0; h < 2; ++h) {
            auto c = vdupq_n_f32(cs[h]);
            auto q16_l = vmovl_s8(vget_low_s8(q[h]));
            auto q16_h = vmovl_high_s8(q[h]);
            auto i0 = vcvtnq_s32_f32(vmulq_f32(c, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16_l)))));
            auto i1 = vcvtnq_s32_f32(vmulq_f32(c, vcvtq_f32_s32(vmovl_high_s16(q16_l))));
            auto i2 = vcvtnq_s32_f32(vmulq_f32(c, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16_h)))));
            auto i3 = vcvtnq_s32_f32(vmulq_f32(c, vcvtq_f32_s32(vmovl_high_s16(q16_h))));
            vst1q_s8(out + 16*h, vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1))), vqmovn_s16(vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3)))));
        }
    }
};

template <int nrc_y>
static void mul_mat_nvfp4_ks_q8_0_x4(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    Q8<nrc_y, block_q8_0_x4> q8(info);
    const int nb = n/QK_NVFP4;
    DeqNVFP4 deq;
    int8x16_t   qx[8];
    float32x4_t acc[nrc_y];
    for (int ix = 0; ix < nrc_x; ++ix) {
        const float * dptr = (const float *)((const char *)vx + ix*bx);
        const block_nvfp4 * x = (const block_nvfp4 *)(dptr + 1);
        const float d = 128*dptr[0];
        for (int iy = 0; iy < nrc_y; ++iy) acc[iy] = vdupq_n_f32(0.f);
        for (int ib = 0; ib < nb/2; ++ib) {
            auto sc1 = vmulq_n_f32(deq.scales(x[2*ib+0]), d);
            auto sc2 = vmulq_n_f32(deq.scales(x[2*ib+1]), d);
            deq.dequant(x[2*ib+0], qx+0);
            deq.dequant(x[2*ib+1], qx+4);
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto dy = vcvt_f32_f16(vld1_f16((const float16_t *)q8.y[iy][ib].d));
                auto y  = vld1q_s8_x4(q8.y[iy][ib].qs);
                auto p0 = ggml_vdotq_s32(vdupq_n_s32(0), qx[0], y.val[0]);
                auto p1 = ggml_vdotq_s32(vdupq_n_s32(0), qx[1], y.val[1]);
                auto p2 = ggml_vdotq_s32(vdupq_n_s32(0), qx[2], y.val[2]);
                auto p3 = ggml_vdotq_s32(vdupq_n_s32(0), qx[3], y.val[3]);
                auto s1 = vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3));
                y  = vld1q_s8_x4(q8.y[iy][ib].qs + 64);
                p0 = ggml_vdotq_s32(vdupq_n_s32(0), qx[4], y.val[0]);
                p1 = ggml_vdotq_s32(vdupq_n_s32(0), qx[5], y.val[1]);
                p2 = ggml_vdotq_s32(vdupq_n_s32(0), qx[6], y.val[2]);
                p3 = ggml_vdotq_s32(vdupq_n_s32(0), qx[7], y.val[3]);
                auto s2 = vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3));
                acc[iy] = vfmaq_f32(acc[iy], vmulq_f32(sc1, vzip1q_f32(dy, dy)), vcvtq_f32_s32(s1));
                acc[iy] = vfmaq_f32(acc[iy], vmulq_f32(sc2, vzip2q_f32(dy, dy)), vcvtq_f32_s32(s2));
            }
        }
        if (nb%2) {
            const int ib = nb - 1;
            auto sc = vmulq_n_f32(deq.scales(x[ib]), d);
            deq.dequant(x[ib], qx);
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto y  = (const block_q8_0 *)q8.y[iy] + 2*ib;
                auto y0 = vld1q_s8_x2(y[0].qs);
                auto y1 = vld1q_s8_x2(y[1].qs);
                auto p0 = ggml_vdotq_s32(vdupq_n_s32(0), qx[0], y0.val[0]);
                auto p1 = ggml_vdotq_s32(vdupq_n_s32(0), qx[1], y0.val[1]);
                auto p2 = ggml_vdotq_s32(vdupq_n_s32(0), qx[2], y1.val[0]);
                auto p3 = ggml_vdotq_s32(vdupq_n_s32(0), qx[3], y1.val[1]);
                auto s  = vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3));
                float d0 = GGML_FP16_TO_FP32(y[0].d), d1 = GGML_FP16_TO_FP32(y[1].d);
                acc[iy] = vfmaq_f32(acc[iy], vmulq_f32(sc, float32x4_t{d0, d0, d1, d1}), vcvtq_f32_s32(s));
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix, iy, vaddvq_f32(acc[iy]));
        }
    }
}

void iqk_convert_nvfp4_ks_q80_r8(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    const int nb = n/QK_NVFP4;

    block_q8_0_r8 * y = (block_q8_0_r8 *)vy;

    const block_nvfp4 * x8[8];
    float d[8];

    DeqNVFP4 deq;

    int8x16_t qx[8][4];
    uint32_t  block[8];
    float     s[4];
    float     c[8][4];
    float     dq[8][2];

    for (int ix = 0; ix < nrc_x; ix += 8) {
        for (int k = 0; k < 8; ++k) {
            const float * dptr = (const float *)((const char *)vx + (ix + k)*bx);
            d[k]  = 128*dptr[0];
            x8[k] = (const block_nvfp4 *)(dptr + 1);
        }
        for (int ib = 0; ib < nb; ++ib) {
            for (int k = 0; k < 8; ++k) {
                vst1q_f32(s, deq.scales(x8[k][ib]));
                deq.dequant(x8[k][ib], qx[k]);
                for (int j = 0; j < 2; ++j) {
                    dq[k][j] = d[k]*deq.scale(qx[k] + 2*j, x8[k][ib].d + 2*j, s[2*j+0], s[2*j+1], c[k] + 2*j);
                }
            }
            for (int k = 0; k < 8; ++k) {
                for (int j = 0; j < 2; ++j) {
                    deq.requant(qx[k] + 2*j, c[k] + 2*j, (int8_t *)block);
                    y[2*ib+j].d[k] = GGML_FP32_TO_FP16(dq[k][j]);
                    auto qs = (uint32_t *)y[2*ib+j].qs;
                    for (int l = 0; l < 4; ++l) {
                        qs[8*l + k +  0] = block[l + 0];
                        qs[8*l + k + 32] = block[l + 4];
                    }
                }
            }
        }
        y += 2*nb;
    }
}

void iqk_convert_mxfp4_r8_q80_r8(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    const int nb = n/QK_MXFP4;
    block_q8_0_r8 * y = (block_q8_0_r8 *)vy;
    const auto m4     = vdupq_n_u8(0xf);
    const auto values = vld1q_s8(kvalues_mxfp4);
    for (int ix = 0; ix < nrc_x; ix += 8) {
        auto x = (const block_mxfp4_r8 *)((const char *)vx + ix*bx);
        for (int i = 0; i < nb; ++i) {
            for (int k = 0; k < 8; ++k) {
                y[i].d[k] = GGML_FP32_TO_FP16(GGML_E8M0_TO_FP32_HALF(x[i].e[k]));
            }
            for (int j = 0; j < 8; ++j) {
                auto v = vld1q_u8(x[i].qs + 16*j);
                vst1q_s8(y[i].qs + 16*j,       vqtbl1q_s8(values, vandq_u8(v, m4)));
                vst1q_s8(y[i].qs + 16*j + 128, vqtbl1q_s8(values, vshrq_n_u8(v, 4)));
            }
        }
        y += nb;
    }
}

}

bool iqk_convert_legacy_quants_q8_r8(int type, int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    switch (type) {
        case GGML_TYPE_Q4_0  : iqk_convert_qX_q80_r8<block_q4_0, DeqQ40>(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_Q4_1  : iqk_convert_qX_1_q8_1_r8<block_q4_1, DeqQ41>(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_Q5_0  : iqk_convert_qX_q80_r8<block_q5_0, DeqQ50>(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_Q5_1  : iqk_convert_qX_1_q8_1_r8<block_q5_1, DeqQ51>(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_Q6_0  : iqk_convert_qX_q80_r8<block_q6_0, DeqQ60>(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_IQ4_NL: iqk_convert_qX_q80_r8<block_iq4_nl, DeqIQ4NL>(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_MXFP4 : iqk_convert_qX_q80_r8<block_mxfp4, DeqMXFP4>(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_MXFP4_R8: iqk_convert_mxfp4_r8_q80_r8(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_NVFP4_KS: iqk_convert_nvfp4_ks_q80_r8(n, vx, bx, vy, nrc_x); break;
        case GGML_TYPE_Q8_0  : iqk_convert_qX_q80_r8<block_q8_0, DeqQ80>(n, vx, bx, vy, nrc_x); break;
        default: return false;
    }
    return true;
}

bool iqk_set_kernels_legacy_quants(int ne00, int typeA, int typeB, std::array<mul_mat_t, IQK_MAX_NY>& kernels, mul_mat_t& func16) {

    if (ne00%QK8_0 != 0) return false;

    auto etypeA = ggml_type(typeA);
    auto expected_typeB = etypeA == GGML_TYPE_Q4_1 || etypeA == GGML_TYPE_Q5_1 || etypeA == GGML_TYPE_Q8_1 ? GGML_TYPE_Q8_2_X4 : GGML_TYPE_Q8_0_X4;
    if (ggml_type(typeB) != expected_typeB) return false;

    func16 = nullptr;

    switch (typeA) {
        case GGML_TYPE_Q2_0:
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_q2_0_q8_0_x4, kernels);
            break;
        case GGML_TYPE_Q4_0:
            IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qX_0_q8_0, DequantizerQ40, kernels);
            break;
        case GGML_TYPE_Q4_1:
            IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qX_1_q8_2, DequantizerQ41, kernels);
            break;
        case GGML_TYPE_Q5_0:
            IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qX_0_q8_0, DequantizerQ50, kernels);
            break;
        case GGML_TYPE_Q5_1:
            IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qX_1_q8_2, DequantizerQ51, kernels);
            break;
        case GGML_TYPE_Q6_0:
            IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qX_0_q8_0, DequantizerQ60, kernels);
            break;
        case GGML_TYPE_Q8_0:
            IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qX_0_q8_0, DequantizerQ80, kernels);
            break;
        case GGML_TYPE_IQ4_NL:
            IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qX_0_q8_0, DequantizerIQ4NL, kernels);
            break;
        case GGML_TYPE_MXFP4:
            IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qX_0_q8_0, DequantizerMXFP4, kernels);
            break;
        case GGML_TYPE_NVFP4_KS:
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_nvfp4_ks_q8_0_x4, kernels);
            break;
        case GGML_TYPE_Q4_0_R8:
            IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qx_r8_q8_0, Q4_0_R8_Dequantizer, kernels);
            break;
        case GGML_TYPE_MXFP4_R8:
            IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qx_r8_q8_0, MXFP4_R8_Dequantizer, kernels);
            break;
        case GGML_TYPE_Q2_0_R8:
            IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qx_r8_q8_0, Q2_0_R8_Dequantizer, kernels);
            break;
        case GGML_TYPE_Q5_0_R4:
            IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qx_r4_q8_0, Q5_0_R4_Dequantizer, kernels);
            break;
        case GGML_TYPE_Q6_0_R4:
            IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qx_r4_q8_0, Q6_0_R4_Dequantizer, kernels);
            break;
        case GGML_TYPE_Q8_0_R8:
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_q8_0_r8_q8_0, kernels);
            break;
        case GGML_TYPE_Q8_1:
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_q8_1_r8_q8_2, kernels);
            break;
        case GGML_TYPE_IQ4_NL_R4:
            IQK_SET_MUL_MAT_FUNCTIONS_T(mul_mat_qx_r4_q8_0, IQ4_NL_R4_Dequantizer, kernels);
            break;
        case GGML_TYPE_IQ3_KS_R16:
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_iq3_ks_r16_q8_0, kernels);
            break;
        case GGML_TYPE_IQ4_KS_R16:
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_iq4_ks_r16_q8_0, kernels);
            break;
        case GGML_TYPE_IQ5_KS_R16:
            IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_iq5_ks_r16_q8_0, kernels);
            break;
        default:
            return false;
    }

    return true;
}

#endif

namespace {
template <int k_step>
inline std::pair<mul_mat_t, int> mul_mat_kernel(int int_typeA, int nq) {
    auto typeA = ggml_type(int_typeA);
    constexpr int kMaxQ = 8;
#define MAKE_FUNCS(mul_mat, n) \
    if (n >= kMaxQ) return std::make_pair(mul_mat, kMaxQ>, kMaxQ);\
    else {\
        switch (n) {\
            case 1: return std::make_pair(mul_mat, 1>, 1);\
            case 2: return std::make_pair(mul_mat, 2>, 2);\
            case 3: return std::make_pair(mul_mat, 3>, 3);\
            case 4: return std::make_pair(mul_mat, 4>, 4);\
            case 5: return std::make_pair(mul_mat, 5>, 5);\
            case 6: return std::make_pair(mul_mat, 6>, 6);\
            case 7: return std::make_pair(mul_mat, 7>, 7);\
        }\
    }
#define MAKE_FUNCS2(mul_mat, block, n) \
    if (n >= kMaxQ) return std::make_pair(mul_mat, kMaxQ, block>, kMaxQ);\
    else {\
        switch (n) {\
            case 1: return std::make_pair(mul_mat, 1, block>, 1);\
            case 2: return std::make_pair(mul_mat, 2, block>, 2);\
            case 3: return std::make_pair(mul_mat, 3, block>, 3);\
            case 4: return std::make_pair(mul_mat, 4, block>, 4);\
            case 5: return std::make_pair(mul_mat, 5, block>, 5);\
            case 6: return std::make_pair(mul_mat, 6, block>, 6);\
            case 7: return std::make_pair(mul_mat, 7, block>, 7);\
        }\
    }
#define MAKE_FUNCS_ONLY_NRC(mul_mat, n) \
    if (n >= kMaxQ) return std::make_pair(mul_mat<kMaxQ>, kMaxQ);\
    else {\
        switch (n) {\
            case 1: return std::make_pair(mul_mat<1>, 1);\
            case 2: return std::make_pair(mul_mat<2>, 2);\
            case 3: return std::make_pair(mul_mat<3>, 3);\
            case 4: return std::make_pair(mul_mat<4>, 4);\
            case 5: return std::make_pair(mul_mat<5>, 5);\
            case 6: return std::make_pair(mul_mat<6>, 6);\
            case 7: return std::make_pair(mul_mat<7>, 7);\
        }\
    }
    if (typeA == GGML_TYPE_Q8_0) {
#ifdef __aarch64__
        MAKE_FUNCS(mul_mat_qX_0_q8_0<DequantizerQ80, nq);
#else
#ifdef HAVE_FANCY_SIMD
        if (nq == 1) return std::make_pair(mul_mat_qX_0_q8_2_Tx<Q8_0_1_Unpacker, 1, k_step>, 1);
        if (nq == 2) return std::make_pair(mul_mat_qX_0_q8_2_Tx<Q8_0_1_Unpacker, 2, k_step>, 2);
        if (nq == 4) return std::make_pair(mul_mat_qX_0_q8_2_Tx<Q8_0_1_Unpacker, 4, k_step>, 4);
        MAKE_FUNCS(mul_mat_qX_1_q8_2_T<Q8_0_1_Unpacker, nq);
#else
        //if (nq == 1) return std::make_pair(mul_mat_qX_0_q8_0_Tx<Q8_0_Unpacker, 1, k_step>, 1);
        //if (nq == 2) return std::make_pair(mul_mat_qX_0_q8_0_Tx<Q8_0_Unpacker, 2, k_step>, 2);
        //if (nq == 4) return std::make_pair(mul_mat_qX_0_q8_0_Tx<Q8_0_Unpacker, 4, k_step>, 4);
        if (nq == 1) return std::make_pair(mul_mat_qX_0_q8_0_T<Q8_0_Unpacker, 1, block_q8_2>, 1);
        if (nq == 2) return std::make_pair(mul_mat_qX_0_q8_0_T<Q8_0_Unpacker, 2, block_q8_2>, 2);
        if (nq == 4) return std::make_pair(mul_mat_qX_0_q8_0_T<Q8_0_Unpacker, 4, block_q8_2>, 4);
        if (nq == 3) return std::make_pair(mul_mat_qX_0_q8_0_T<Q8_0_Unpacker, 3, block_q8_2>, 3);
        if (nq == 5) return std::make_pair(mul_mat_qX_0_q8_0_T<Q8_0_Unpacker, 5, block_q8_2>, 5);
        if (nq == 6) return std::make_pair(mul_mat_qX_0_q8_0_T<Q8_0_Unpacker, 6, block_q8_2>, 6);
        if (nq == 7) return std::make_pair(mul_mat_qX_0_q8_0_T<Q8_0_Unpacker, 7, block_q8_2>, 7);
        return std::make_pair(mul_mat_qX_0_q8_0_T<Q8_0_Unpacker, kMaxQ, block_q8_2>, kMaxQ);
#endif
#endif
    }
    else if (typeA == GGML_TYPE_Q8_0_R8) {
#ifdef __aarch64__
        MAKE_FUNCS_ONLY_NRC(mul_mat_q8_0_r8_q8_0, nq);
#else
        MAKE_FUNCS_ONLY_NRC(mul_mat_q8_0_r8_q8_2, nq);
#endif
    }
    else if (typeA == GGML_TYPE_Q6_0) {
#ifdef __aarch64__
        MAKE_FUNCS(mul_mat_qX_0_q8_0<DequantizerQ60, nq);
#else
        if (nq == 1) return std::make_pair(mul_mat_qX_0_q8_2_Tx<Q6_0_1_Unpacker, 1, k_step>, 1);
        if (nq == 2) return std::make_pair(mul_mat_qX_0_q8_2_Tx<Q6_0_1_Unpacker, 2, k_step>, 2);
        if (nq == 4) return std::make_pair(mul_mat_qX_0_q8_2_Tx<Q6_0_1_Unpacker, 4, k_step>, 4);
        MAKE_FUNCS(mul_mat_qX_1_q8_2_T<Q6_0_1_Unpacker, nq);
#endif
    }
    else if (typeA == GGML_TYPE_Q4_0) {
#ifdef __aarch64__
        MAKE_FUNCS(mul_mat_qX_0_q8_0<DequantizerQ40, nq);
#else
        if (nq == 1) return std::make_pair(mul_mat_qX_0_q8_2_Tx<Q4_0_1_Unpacker, 1, k_step>, 1);
        if (nq == 2) return std::make_pair(mul_mat_qX_0_q8_2_Tx<Q4_0_1_Unpacker, 2, k_step>, 2);
        if (nq == 4) return std::make_pair(mul_mat_qX_0_q8_2_Tx<Q4_0_1_Unpacker, 4, k_step>, 4);
        MAKE_FUNCS(mul_mat_qX_1_q8_2_T<Q4_0_1_Unpacker, nq);
#endif
    }
#if GGML_IQK_FA_ALL_QUANTS
    else if (typeA == GGML_TYPE_Q4_1) {
#ifdef __aarch64__
        MAKE_FUNCS(mul_mat_qX_1_q8_2<DequantizerQ41, nq);
#else
        MAKE_FUNCS(mul_mat_qX_1_q8_2_T<Q4_1_Unpacker, nq);
#endif
    }
    else if (typeA == GGML_TYPE_IQ4_NL) {
#ifdef __aarch64__
       MAKE_FUNCS(mul_mat_qX_0_q8_0<DequantizerIQ4NL, nq);
#else
#ifdef HAVE_FANCY_SIMD
       MAKE_FUNCS(mul_mat_qX_1_q8_2_T<IQ4_NL_UnpackerU, nq);
#else
       MAKE_FUNCS2(mul_mat_qX_0_q8_0_T<IQ4_NL_UnpackerS, block_q8_2, nq);
#endif
#endif
    }
#endif
    else {
        GGML_ASSERT(false);
    }
    return std::make_pair<mul_mat_t, int>(nullptr, 0);
}

inline std::pair<mul_mat_t, int> mul_mat_kernel(int int_typeA, int nq, int k_step) {
    switch (k_step) {
        case  32: return mul_mat_kernel< 32>(int_typeA, nq);
        case  64: return mul_mat_kernel< 64>(int_typeA, nq);
        case 128: return mul_mat_kernel<128>(int_typeA, nq);
        default: GGML_ABORT("Fatal error");
    }
}
}

void iqk_gemm_legacy_fa(int D, int nq, int type_k, const char * k, size_t stride_k, DataInfo& info, int k_step) {
    auto [mul_mat, nrc_q] = mul_mat_kernel(type_k, nq, k_step);
    for (int iq = 0; iq < nq/nrc_q; ++iq) {
        mul_mat(D, k, stride_k, info, k_step);
        info.cur_y += nrc_q;
    }
    int iq = nrc_q*(nq/nrc_q);
    if (iq < nq) {
        auto [mul_mat1, nrc_q1] = mul_mat_kernel(type_k, nq - iq, k_step);
        GGML_ASSERT(nrc_q1 == nq - iq);
        mul_mat1(D, k, stride_k, info, k_step);
    }
}

#endif
