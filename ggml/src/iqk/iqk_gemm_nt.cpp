#include "iqk_common.h"
#include "iqk_gemm_nt.h"
#include "ggml.h"

#ifdef IQK_IMPLEMENT

#include "ggml-impl.h"

#define GGML_COMMON_IMPL_C
#include "ggml-common.h"

#include "iqk_nt4_codec.h"
#include "iqk_nt3_codec.h"

#include "iqk_mul_mat.h"


namespace {

inline float nt_aec_v(const iqk_exact_cols & a, int k, int row) {
    const char * v = (const char *)a.vals + k*a.vals_nb1;
    return a.bf16 ? GGML_BF16_TO_FP32(((const ggml_bf16_t *)v)[row]) : ((const float *)v)[row];
}
inline const float * nt_aec_xrow(const DataInfo & info, const iqk_exact_cols & a, int iy) {
    if (info.row_mapping) {
        const mmid_row_mapping & m = info.row_mapping[info.cur_y + iy];
        return (const float *)((const char *)a.x + (size_t)m.i2*a.x_nb2 + (size_t)(m.i1 % info.ne11)*a.x_nb1);
    }
    return (const float *)((const char *)a.x + (size_t)(info.col0 + info.cur_y + iy)*a.x_nb1);
}
inline void nt_store(const DataInfo & info, int ix, int iy, float r) {
    if (info.aec) {
        const iqk_exact_cols & a = *info.aec;
        const int row = info.row0 + ix;
        const float * xr = nt_aec_xrow(info, a, iy);
        float s = 0.0f;
        for (int k = 0; k < a.k; ++k) s += nt_aec_v(a, k, row)*xr[a.cols[k]];
        r += s;
    }
    info.store(ix, iy, r);
}
#ifdef __AVX2__
inline void nt_store(const DataInfo & info, int ix, int iy, __m256 r) {
    if (info.aec) {
        const iqk_exact_cols & a = *info.aec;
        const int row = info.row0 + ix;
        const float * xr = nt_aec_xrow(info, a, iy);
        __m256 s = _mm256_setzero_ps();
        for (int k = 0; k < a.k; ++k) {
            const char * v = (const char *)a.vals + k*a.vals_nb1;
            const __m256 vk = a.bf16 ? _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)((const uint16_t *)v + row))), 16))
                                     : _mm256_loadu_ps((const float *)v + row);
            s = _mm256_fmadd_ps(vk, _mm256_set1_ps(xr[a.cols[k]]), s);
        }
        r = _mm256_add_ps(r, s);
    }
    info.store(ix, iy, r);
}
#endif
#ifdef __AVX512F__
inline void nt_store(const DataInfo & info, int ix, int iy, __m512 r) {
    if (info.aec) {
        const iqk_exact_cols & a = *info.aec;
        const int row = info.row0 + ix;
        const float * xr = nt_aec_xrow(info, a, iy);
        __m512 s = _mm512_setzero_ps();
        for (int k = 0; k < a.k; ++k) {
            const char * v = (const char *)a.vals + k*a.vals_nb1;
            const __m512 vk = a.bf16 ? _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)((const uint16_t *)v + row))), 16))
                                     : _mm512_loadu_ps((const float *)v + row);
            s = _mm512_fmadd_ps(vk, _mm512_set1_ps(xr[a.cols[k]]), s);
        }
        r = _mm512_add_ps(r, s);
    }
    info.store(ix, iy, r);
}
#endif

}

#include <vector>

#ifdef HAVE_FANCY_SIMD

namespace {

template <int nrc_y>
void mul_mat_iq4_nt_q8_k128(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(n%iqk_nt4::kBlock == 0);
    constexpr int kOff = iqk_nt4::kTableMax;
    const int nb = n/iqk_nt4::kBlock;
    const int nb16 = (nb + 15) & ~15;

    const block_q8_K128 * y[nrc_y];
    for (int iy = 0; iy < nrc_y; ++iy) y[iy] = (const block_q8_K128 *)info.src1_row(iy);

    thread_local std::vector<float> buffer;
    thread_local std::vector<int32_t> bbuf;
    if ((int)buffer.size() < 2*nrc_y*nb16) buffer.resize(2*nrc_y*nb16);
    if ((int)bbuf.size() < nrc_y*nb) bbuf.resize(nrc_y*nb);
    float * dy = buffer.data(), * fy = dy + nrc_y*nb16;
    int32_t * bias = bbuf.data();
    for (int iy = 0; iy < nrc_y; ++iy) {
        for (int ib = 0; ib < nb; ++ib) {
            dy[iy*nb16 + ib] = y[iy][ib].d;
            bias[iy*nb + ib] = -(4*kOff)*y[iy][ib].s;
        }
    }

    const iqk_nt4::LabelsAvx512 L(kOff);

    constexpr int kPf = 16;
    for (int ix = 0; ix < nrc_x; ++ix) {
        const auto r = iqk_nt4::row_view((const char *)vx + ix*bx, n);
        if (ix + 1 < nrc_x) {
            const auto rn = iqk_nt4::row_view((const char *)vx + (ix + 1)*bx, n);
            _mm_prefetch((const char *)rn.q, _MM_HINT_T0);
            for (int k = 0; k < 64*kPf; k += 64) _mm_prefetch((const char *)rn.qs + k, _MM_HINT_T0);
        }

        const __m512 vd = _mm512_set1_ps(r.d*(1.f/255));
        for (int ib = 0; ib < nb; ib += 16) {
            const __mmask16 km = nb - ib >= 16 ? (__mmask16)0xffff : (__mmask16)((1u << (nb - ib)) - 1);
            const __m512 sb = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_maskz_loadu_epi8(km, r.q + ib))), vd);
            for (int iy = 0; iy < nrc_y; ++iy) _mm512_storeu_ps(fy + iy*nb16 + ib, _mm512_mul_ps(sb, _mm512_loadu_ps(dy + iy*nb16 + ib)));
        }

        __m512 accf[nrc_y];
        for (int iy = 0; iy < nrc_y; ++iy) accf[iy] = _mm512_setzero_ps();
        const uint8_t * qs = r.qs;
        for (int ib = 0; ib < nb; ++ib) {
            if (ib + kPf < nb) _mm_prefetch((const char *)(qs + 64*kPf), _MM_HINT_T0);
            __m512i ve, vo;
            L.labels(qs, ve, vo); qs += 64;
            for (int iy = 0; iy < nrc_y; ++iy) {
                const int8_t * yq = y[iy][ib].qs;
                __m512i acc = _mm512_dpbusd_epi32(_mm512_zextsi128_si512(_mm_loadu_si32(bias + iy*nb + ib)), ve, _mm512_loadu_si512((const __m512i *)yq));
                acc = _mm512_dpbusd_epi32(acc, vo, _mm512_loadu_si512((const __m512i *)(yq + 64)));
                accf[iy] = _mm512_fmadd_ps(_mm512_set1_ps(fy[iy*nb16 + ib]), _mm512_cvtepi32_ps(acc), accf[iy]);
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) nt_store(info, ix, iy, _mm512_reduce_add_ps(accf[iy]));
    }
}


template <int nrc_y>
void mul_mat_iq3_nt_q8_k128(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(n%iqk_nt3::kBlock == 0);
    constexpr int kOff = iqk_nt3::kTableMax;
    const int nb = n/iqk_nt3::kBlock;
    const int nb16 = (nb + 15) & ~15;

    const block_q8_K128 * y[nrc_y];
    for (int iy = 0; iy < nrc_y; ++iy) y[iy] = (const block_q8_K128 *)info.src1_row(iy);

    thread_local std::vector<float> buffer;
    thread_local std::vector<int32_t> bbuf;
    if ((int)buffer.size() < 2*nrc_y*nb16) buffer.resize(2*nrc_y*nb16);
    if ((int)bbuf.size() < nrc_y*nb) bbuf.resize(nrc_y*nb);
    float * dy = buffer.data(), * fy = dy + nrc_y*nb16;
    int32_t * bias = bbuf.data();
    for (int iy = 0; iy < nrc_y; ++iy) {
        for (int ib = 0; ib < nb; ++ib) {
            dy[iy*nb16 + ib] = y[iy][ib].d;
            bias[iy*nb + ib] = -(iqk_nt3::kLookups*kOff)*y[iy][ib].s;
        }
    }

    const iqk_nt3::LabelsAvx512 L(kOff);

    constexpr int kPf = 16;
    for (int ix = 0; ix < nrc_x; ++ix) {
        const auto r = iqk_nt3::row_view((const char *)vx + ix*bx, n);
        if (ix + 1 < nrc_x) {
            const auto rn = iqk_nt3::row_view((const char *)vx + (ix + 1)*bx, n);
            _mm_prefetch((const char *)rn.q, _MM_HINT_T0);
            for (int k = 0; k < 32*kPf; k += 64) _mm_prefetch((const char *)rn.lo + k, _MM_HINT_T0);
            for (int k = 0; k < 16*kPf; k += 64) _mm_prefetch((const char *)rn.hi + k, _MM_HINT_T0);
        }

        const __m512 vd = _mm512_set1_ps(r.d*(1.f/255));
        for (int ib = 0; ib < nb; ib += 16) {
            const __mmask16 km = nb - ib >= 16 ? (__mmask16)0xffff : (__mmask16)((1u << (nb - ib)) - 1);
            const __m512 sb = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_maskz_loadu_epi8(km, r.q + ib))), vd);
            for (int iy = 0; iy < nrc_y; ++iy) _mm512_storeu_ps(fy + iy*nb16 + ib, _mm512_mul_ps(sb, _mm512_loadu_ps(dy + iy*nb16 + ib)));
        }

        __m512 accf[nrc_y];
        for (int iy = 0; iy < nrc_y; ++iy) accf[iy] = _mm512_setzero_ps();
        __m512i S[2] = { _mm512_setzero_si512(), _mm512_setzero_si512() };
        for (int ib = 0; ib < nb; ++ib) {
            if (ib + kPf < nb) {
                _mm_prefetch((const char *)(r.lo + 32*(ib + kPf)), _MM_HINT_T0);
                _mm_prefetch((const char *)(r.hi + 16*(ib + kPf)), _MM_HINT_T0);
            }
            __m512i v[2];
            L.labels(r.lo, r.hi, ib, S, v);
            for (int iy = 0; iy < nrc_y; ++iy) {
                const int8_t * yq = y[iy][ib].qs;
                __m512i acc = _mm512_dpbusd_epi32(_mm512_zextsi128_si512(_mm_loadu_si32(bias + iy*nb + ib)), v[0], _mm512_loadu_si512((const __m512i *)yq));
                acc = _mm512_dpbusd_epi32(acc, v[1], _mm512_loadu_si512((const __m512i *)(yq + 64)));
                accf[iy] = _mm512_fmadd_ps(_mm512_set1_ps(fy[iy*nb16 + ib]), _mm512_cvtepi32_ps(acc), accf[iy]);
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) nt_store(info, ix, iy, _mm512_reduce_add_ps(accf[iy]));
    }
}

inline void transpose_xor128(const __m256i * stage, int8_t * qs) {
    const auto ia0 = _mm512_setr_epi32(0, 16, 2, 18, 4, 20, 6, 22, 8, 24, 10, 26, 12, 28, 14, 30);
    const auto ia1 = _mm512_setr_epi32(1, 17, 3, 19, 5, 21, 7, 23, 9, 25, 11, 27, 13, 29, 15, 31);
    const auto ib0 = _mm512_setr_epi32(0, 1, 16, 17, 4, 5, 20, 21, 8, 9, 24, 25, 12, 13, 28, 29);
    const auto ib1 = _mm512_setr_epi32(2, 3, 18, 19, 6, 7, 22, 23, 10, 11, 26, 27, 14, 15, 30, 31);
    const auto ic0 = _mm512_setr_epi32(0, 8, 1, 9, 2, 10, 3, 11, 16, 24, 17, 25, 18, 26, 19, 27);
    const auto ic1 = _mm512_setr_epi32(4, 12, 5, 13, 6, 14, 7, 15, 20, 28, 21, 29, 22, 30, 23, 31);
    const auto flip = _mm512_set1_epi8(-128);
    for (int ib32 = 0; ib32 < 4; ++ib32) {
        auto in = (const __m512i *)(stage + 16*ib32);
        __m512i z[8];
        for (int j = 0; j < 8; ++j) z[j] = _mm512_loadu_si512(in + j);
        __m512i a[8];
        a[0] = _mm512_permutex2var_epi32(z[0], ia0, z[1]);
        a[1] = _mm512_permutex2var_epi32(z[0], ia1, z[1]);
        a[2] = _mm512_permutex2var_epi32(z[2], ia0, z[3]);
        a[3] = _mm512_permutex2var_epi32(z[2], ia1, z[3]);
        a[4] = _mm512_permutex2var_epi32(z[4], ia0, z[5]);
        a[5] = _mm512_permutex2var_epi32(z[4], ia1, z[5]);
        a[6] = _mm512_permutex2var_epi32(z[6], ia0, z[7]);
        a[7] = _mm512_permutex2var_epi32(z[6], ia1, z[7]);
        __m512i b[8];
        b[0] = _mm512_permutex2var_epi32(a[0], ib0, a[2]);
        b[1] = _mm512_permutex2var_epi32(a[1], ib0, a[3]);
        b[2] = _mm512_permutex2var_epi32(a[0], ib1, a[2]);
        b[3] = _mm512_permutex2var_epi32(a[1], ib1, a[3]);
        b[4] = _mm512_permutex2var_epi32(a[4], ib0, a[6]);
        b[5] = _mm512_permutex2var_epi32(a[5], ib0, a[7]);
        b[6] = _mm512_permutex2var_epi32(a[4], ib1, a[6]);
        b[7] = _mm512_permutex2var_epi32(a[5], ib1, a[7]);
        auto out = (__m512i *)qs + 8*ib32;
        _mm512_storeu_si512(out + 0, _mm512_xor_si512(_mm512_permutex2var_epi32(b[0], ic0, b[4]), flip));
        _mm512_storeu_si512(out + 1, _mm512_xor_si512(_mm512_permutex2var_epi32(b[2], ic0, b[6]), flip));
        _mm512_storeu_si512(out + 2, _mm512_xor_si512(_mm512_permutex2var_epi32(b[0], ic1, b[4]), flip));
        _mm512_storeu_si512(out + 3, _mm512_xor_si512(_mm512_permutex2var_epi32(b[2], ic1, b[6]), flip));
        _mm512_storeu_si512(out + 4, _mm512_xor_si512(_mm512_permutex2var_epi32(b[1], ic0, b[5]), flip));
        _mm512_storeu_si512(out + 5, _mm512_xor_si512(_mm512_permutex2var_epi32(b[3], ic0, b[7]), flip));
        _mm512_storeu_si512(out + 6, _mm512_xor_si512(_mm512_permutex2var_epi32(b[1], ic1, b[5]), flip));
        _mm512_storeu_si512(out + 7, _mm512_xor_si512(_mm512_permutex2var_epi32(b[3], ic1, b[7]), flip));
    }
}

#ifdef __GNUC__
typedef int nt_acc_t __attribute__((vector_size(64)));
#else
typedef __m512i nt_acc_t;
#endif

template <int nrc_y>
void mul_mat_q8_k128_r16_q8_k128(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%16 == 0);
    GGML_ASSERT(n%128 == 0);
    const block_q8_K128 * y[nrc_y];
    for (int iy = 0; iy < nrc_y; ++iy) y[iy] = (const block_q8_K128 *)info.src1_row(iy);
    const int nbl = n/128;
    int ix = 0;
    for (; ix + 32 <= nrc_x; ix += 32) {
        const block_q8_k128_r16 * iqa = (const block_q8_k128_r16 *)((const char *)vx + (ix +  0)*bx);
        const block_q8_k128_r16 * iqb = (const block_q8_k128_r16 *)((const char *)vx + (ix + 16)*bx);
        __m512  acca[nrc_y] = {};
        __m512  accb[nrc_y] = {};
        nt_acc_t suma[nrc_y], sumb[nrc_y];
        __m512i qa[4], qb[4];
        for (int ibl = 0; ibl < nbl; ++ibl) {
            for (int iy = 0; iy < nrc_y; ++iy) suma[iy] = sumb[iy] = (nt_acc_t)_mm512_set1_epi32(-128*y[iy][ibl].s);
            _Pragma("GCC unroll 2")
            for (int ib = 0; ib < 8; ++ib) {
                for (int k = 0; k < 4; ++k) {
                    qa[k] = _mm512_loadu_si512((const __m512i *)iqa[ibl].qs + 4*ib + k);
                    qb[k] = _mm512_loadu_si512((const __m512i *)iqb[ibl].qs + 4*ib + k);
                }
                _Pragma("GCC unroll 8")
                for (int iy = 0; iy < nrc_y; ++iy) {
                    const int8_t * yb = y[iy][ibl].qs + 16*ib;
                    for (int k = 0; k < 4; ++k) {
                        auto v = _mm512_set1_epi32(*(const int32_t *)(yb + 4*k));
                        suma[iy] = (nt_acc_t)_mm512_dpbusd_epi32((__m512i)suma[iy], qa[k], v);
                        sumb[iy] = (nt_acc_t)_mm512_dpbusd_epi32((__m512i)sumb[iy], qb[k], v);
                    }
                }
            }
            auto da = _mm512_loadu_ps(iqa[ibl].d);
            auto db = _mm512_loadu_ps(iqb[ibl].d);
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto dy = _mm512_set1_ps(y[iy][ibl].d);
                acca[iy] = _mm512_fmadd_ps(_mm512_mul_ps(da, dy), _mm512_cvtepi32_ps((__m512i)suma[iy]), acca[iy]);
                accb[iy] = _mm512_fmadd_ps(_mm512_mul_ps(db, dy), _mm512_cvtepi32_ps((__m512i)sumb[iy]), accb[iy]);
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            nt_store(info, ix +  0, iy, acca[iy]);
            nt_store(info, ix + 16, iy, accb[iy]);
        }
    }
    for (; ix < nrc_x; ix += 16) {
        const block_q8_k128_r16 * iq = (const block_q8_k128_r16 *)((const char *)vx + ix*bx);
        __m512  acc[nrc_y] = {};
        nt_acc_t sum[nrc_y];
        __m512i qx[4];
        for (int ibl = 0; ibl < nbl; ++ibl) {
            for (int iy = 0; iy < nrc_y; ++iy) sum[iy] = (nt_acc_t)_mm512_set1_epi32(-128*y[iy][ibl].s);
            _Pragma("GCC unroll 2")
            for (int ib = 0; ib < 8; ++ib) {
                for (int k = 0; k < 4; ++k) qx[k] = _mm512_loadu_si512((const __m512i *)iq[ibl].qs + 4*ib + k);
                _Pragma("GCC unroll 8")
                for (int iy = 0; iy < nrc_y; ++iy) {
                    const int8_t * yb = y[iy][ibl].qs + 16*ib;
                    for (int k = 0; k < 4; ++k) sum[iy] = (nt_acc_t)_mm512_dpbusd_epi32((__m512i)sum[iy], qx[k], _mm512_set1_epi32(*(const int32_t *)(yb + 4*k)));
                }
            }
            auto d = _mm512_loadu_ps(iq[ibl].d);
            for (int iy = 0; iy < nrc_y; ++iy) {
                acc[iy] = _mm512_fmadd_ps(_mm512_mul_ps(d, _mm512_set1_ps(y[iy][ibl].d)), _mm512_cvtepi32_ps((__m512i)sum[iy]), acc[iy]);
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) nt_store(info, ix, iy, acc[iy]);
    }
}

}

bool iqk_set_kernels_nt(int ne00, int typeA, int typeB, std::array<mul_mat_t, IQK_MAX_NY>& kernels, mul_mat_t& func16) {
    func16 = nullptr;
    if (ne00%iqk_nt4::kBlock != 0 || ggml_type(typeB) != GGML_TYPE_Q8_K128) return false;
    if (ggml_type(typeA) == GGML_TYPE_IQ4_NT) {
        IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_iq4_nt_q8_k128, kernels);
        return true;
    }
    if (ggml_type(typeA) == GGML_TYPE_IQ3_NT) {
        IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_iq3_nt_q8_k128, kernels);
        return true;
    }
    if (ggml_type(typeA) == GGML_TYPE_Q8_K128_R16) {
        IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_q8_k128_r16_q8_k128, kernels);
        return true;
    }
    return false;
}

bool iqk_convert_nt3_q8_k128_r16(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    GGML_ASSERT(n%iqk_nt3::kBlock == 0);
    GGML_ASSERT(nrc_x%16 == 0);
    const int nb = n/iqk_nt3::kBlock;
    block_q8_k128_r16 * y = (block_q8_k128_r16 *)vy;
    const iqk_nt3::LabelsAvx512 L(0);
    __m256i stage[64];
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    iqk_nt3::RowView r[16];
    __m512i S[16][2];
    for (int ix = 0; ix < nrc_x; ix += 16) {
        for (int k = 0; k < 16; ++k) {
            r[k] = iqk_nt3::row_view((const char *)vx + (ix + k)*bx, n);
            S[k][0] = S[k][1] = _mm512_setzero_si512();
        }
        for (int i = 0; i < nb; ++i) {
            for (int k = 0; k < 16; ++k) {
                __m512i v[2];
                L.labels(r[k].lo, r[k].hi, i, S[k], v);
                stage[16*0 + k] = _mm256_permutevar8x32_epi32(_mm512_castsi512_si256(v[0]), perm);
                stage[16*1 + k] = _mm256_permutevar8x32_epi32(_mm512_extracti64x4_epi64(v[0], 1), perm);
                stage[16*2 + k] = _mm256_permutevar8x32_epi32(_mm512_castsi512_si256(v[1]), perm);
                stage[16*3 + k] = _mm256_permutevar8x32_epi32(_mm512_extracti64x4_epi64(v[1], 1), perm);
                y[i].d[k] = iqk_nt3::block_scale(r[k].d, r[k].q[i]);
            }
            transpose_xor128(stage, y[i].qs);
        }
        y += nb;
    }
    return true;
}

bool iqk_convert_nt4_q8_k128_r16(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    GGML_ASSERT(n%iqk_nt4::kBlock == 0);
    GGML_ASSERT(nrc_x%16 == 0);
    const int nb = n/iqk_nt4::kBlock;
    block_q8_k128_r16 * y = (block_q8_k128_r16 *)vy;
    const iqk_nt4::LabelsAvx512 L(0);
    __m256i stage[64];
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    iqk_nt4::RowView r[16];
    for (int ix = 0; ix < nrc_x; ix += 16) {
        for (int k = 0; k < 16; ++k) r[k] = iqk_nt4::row_view((const char *)vx + (ix + k)*bx, n);
        for (int i = 0; i < nb; ++i) {
            for (int k = 0; k < 16; ++k) {
                __m512i ve, vo;
                L.labels(r[k].qs + 64*i, ve, vo);
                stage[16*0 + k] = _mm256_permutevar8x32_epi32(_mm512_castsi512_si256(ve), perm);
                stage[16*1 + k] = _mm256_permutevar8x32_epi32(_mm512_extracti64x4_epi64(ve, 1), perm);
                stage[16*2 + k] = _mm256_permutevar8x32_epi32(_mm512_castsi512_si256(vo), perm);
                stage[16*3 + k] = _mm256_permutevar8x32_epi32(_mm512_extracti64x4_epi64(vo, 1), perm);
                y[i].d[k] = iqk_nt4::block_scale(r[k].d, r[k].q[i]);
            }
            transpose_xor128(stage, y[i].qs);
        }
        y += nb;
    }
    return true;
}

#elif defined __AVX2__

namespace {

template <int nrc_y>
void mul_mat_iq4_nt_q8_k128(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(n%iqk_nt4::kBlock == 0);
    const int nb = n/iqk_nt4::kBlock;

    const block_q8_K128 * y[nrc_y];
    for (int iy = 0; iy < nrc_y; ++iy) y[iy] = (const block_q8_K128 *)info.src1_row(iy);

    thread_local std::vector<float> buffer;
    if ((int)buffer.size() < 2*nrc_y*nb) buffer.resize(2*nrc_y*nb);
    float * dy = buffer.data(), * fy = dy + nrc_y*nb;
    for (int iy = 0; iy < nrc_y; ++iy) for (int ib = 0; ib < nb; ++ib) dy[iy*nb + ib] = y[iy][ib].d;

#ifdef HAVE_VNNI256
    constexpr int kOff = iqk_nt4::kTableMax;
    const iqk_nt4::LabelsAvx2 L(kOff);
    thread_local std::vector<int32_t> bbuf;
    if ((int)bbuf.size() < nrc_y*nb) bbuf.resize(nrc_y*nb);
    int32_t * bias = bbuf.data();
    for (int iy = 0; iy < nrc_y; ++iy) for (int ib = 0; ib < nb; ++ib) bias[iy*nb + ib] = -(4*kOff)*y[iy][ib].s;
#else
    const iqk_nt4::LabelsAvx2 L(0);
    const __m256i ones = _mm256_set1_epi16(1);
#endif

    for (int ix = 0; ix < nrc_x; ++ix) {
        const auto r = iqk_nt4::row_view((const char *)vx + ix*bx, n);
        const float dr = r.d*(1.f/255);
        {
            const __m256 vdr = _mm256_set1_ps(dr);
            int ib = 0;
            for (; ib + 8 <= nb; ib += 8) {
                uint64_t q8; std::memcpy(&q8, r.q + ib, 8);
                const __m256 sb = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)q8))), vdr);
                for (int iy = 0; iy < nrc_y; ++iy) _mm256_storeu_ps(fy + iy*nb + ib, _mm256_mul_ps(sb, _mm256_loadu_ps(dy + iy*nb + ib)));
            }
            for (; ib < nb; ++ib) {
                const float sb = (float)r.q[ib]*dr;
                for (int iy = 0; iy < nrc_y; ++iy) fy[iy*nb + ib] = sb*dy[iy*nb + ib];
            }
        }
        __m256 accf[nrc_y];
        for (int iy = 0; iy < nrc_y; ++iy) accf[iy] = _mm256_setzero_ps();
        const uint8_t * qs = r.qs;
        for (int ib = 0; ib < nb; ++ib) {
            __m256i v[4];
            L.labels(qs, v); qs += 64;
#ifndef HAVE_VNNI256
            __m256i a[4];
            for (int k = 0; k < 4; ++k) a[k] = _mm256_abs_epi8(v[k]);
#endif
            for (int iy = 0; iy < nrc_y; ++iy) {
                const int8_t * yq = y[iy][ib].qs;
#ifdef HAVE_VNNI256
                __m256i sum = _mm256_zextsi128_si256(_mm_cvtsi32_si128(bias[iy*nb + ib]));
                for (int k = 0; k < 4; ++k) {
                    sum = ggml_mm256_dpbusd_epi32(sum, v[k], _mm256_loadu_si256((const __m256i *)(yq + 32*k)));
                }
#else
                __m256i sum = _mm256_setzero_si256();
                for (int k = 0; k < 4; ++k) {
                    const __m256i yk = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(yq + 32*k)), v[k]);
                    sum = _mm256_add_epi32(sum, _mm256_madd_epi16(ones, _mm256_maddubs_epi16(a[k], yk)));
                }
#endif
                accf[iy] = _mm256_fmadd_ps(_mm256_set1_ps(fy[iy*nb + ib]), _mm256_cvtepi32_ps(sum), accf[iy]);
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) nt_store(info, ix, iy, hsum_float_8(accf[iy]));
    }
}

template <int nrc_y>
void mul_mat_iq3_nt_q8_k128(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(n%iqk_nt3::kBlock == 0);
    const int nb = n/iqk_nt3::kBlock;

    const block_q8_K128 * y[nrc_y];
    for (int iy = 0; iy < nrc_y; ++iy) y[iy] = (const block_q8_K128 *)info.src1_row(iy);

    thread_local std::vector<float> buffer;
    if ((int)buffer.size() < 2*nrc_y*nb) buffer.resize(2*nrc_y*nb);
    float * dy = buffer.data(), * fy = dy + nrc_y*nb;
    for (int iy = 0; iy < nrc_y; ++iy) for (int ib = 0; ib < nb; ++ib) dy[iy*nb + ib] = y[iy][ib].d;

#ifdef HAVE_VNNI256
    constexpr int kOff = iqk_nt3::kTableMax;
    const iqk_nt3::LabelsAvx2 L(kOff);
    thread_local std::vector<int32_t> bbuf;
    if ((int)bbuf.size() < nrc_y*nb) bbuf.resize(nrc_y*nb);
    int32_t * bias = bbuf.data();
    for (int iy = 0; iy < nrc_y; ++iy) for (int ib = 0; ib < nb; ++ib) bias[iy*nb + ib] = -(iqk_nt3::kLookups*kOff)*y[iy][ib].s;
#else
    const iqk_nt3::LabelsAvx2 L(0);
    const __m256i ones = _mm256_set1_epi16(1);
#endif

    constexpr int kPf = 16;
    for (int ix = 0; ix < nrc_x; ++ix) {
        const auto r = iqk_nt3::row_view((const char *)vx + ix*bx, n);
        if (ix + 1 < nrc_x) {
            const auto rn = iqk_nt3::row_view((const char *)vx + (ix + 1)*bx, n);
            _mm_prefetch((const char *)rn.q, _MM_HINT_T0);
            for (int k = 0; k < 32*kPf; k += 64) _mm_prefetch((const char *)rn.lo + k, _MM_HINT_T0);
            for (int k = 0; k < 16*kPf; k += 64) _mm_prefetch((const char *)rn.hi + k, _MM_HINT_T0);
        }
        const float dr = r.d*(1.f/255);
        {
            const __m256 vdr = _mm256_set1_ps(dr);
            int ib = 0;
            for (; ib + 8 <= nb; ib += 8) {
                uint64_t q8; std::memcpy(&q8, r.q + ib, 8);
                const __m256 sb = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)q8))), vdr);
                for (int iy = 0; iy < nrc_y; ++iy) _mm256_storeu_ps(fy + iy*nb + ib, _mm256_mul_ps(sb, _mm256_loadu_ps(dy + iy*nb + ib)));
            }
            for (; ib < nb; ++ib) {
                const float sb = (float)r.q[ib]*dr;
                for (int iy = 0; iy < nrc_y; ++iy) fy[iy*nb + ib] = sb*dy[iy*nb + ib];
            }
        }
        __m256 accf[nrc_y];
        for (int iy = 0; iy < nrc_y; ++iy) accf[iy] = _mm256_setzero_ps();
        __m256i S[4] = { _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256() };
        for (int ib = 0; ib < nb; ++ib) {
            if (ib + kPf < nb) {
                _mm_prefetch((const char *)(r.lo + 32*(ib + kPf)), _MM_HINT_T0);
                _mm_prefetch((const char *)(r.hi + 16*(ib + kPf)), _MM_HINT_T0);
            }
            __m256i v[4];
            L.labels(r.lo, r.hi, ib, S, v);
#ifndef HAVE_VNNI256
            __m256i a[4];
            for (int k = 0; k < 4; ++k) a[k] = _mm256_abs_epi8(v[k]);
#endif
            for (int iy = 0; iy < nrc_y; ++iy) {
                const int8_t * yq = y[iy][ib].qs;
#ifdef HAVE_VNNI256
                __m256i sum = _mm256_zextsi128_si256(_mm_cvtsi32_si128(bias[iy*nb + ib]));
                for (int k = 0; k < 4; ++k) {
                    sum = ggml_mm256_dpbusd_epi32(sum, v[k], _mm256_loadu_si256((const __m256i *)(yq + 32*k)));
                }
#else
                __m256i sum = _mm256_setzero_si256();
                for (int k = 0; k < 4; ++k) {
                    const __m256i yk = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(yq + 32*k)), v[k]);
                    sum = _mm256_add_epi32(sum, _mm256_madd_epi16(ones, _mm256_maddubs_epi16(a[k], yk)));
                }
#endif
                accf[iy] = _mm256_fmadd_ps(_mm256_set1_ps(fy[iy*nb + ib]), _mm256_cvtepi32_ps(sum), accf[iy]);
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) nt_store(info, ix, iy, hsum_float_8(accf[iy]));
    }
}

template <int nrc_y, int h>
inline void nt_r16_accumulate(const block_q8_k128_r16 * iq, const block_q8_K128 * const * y,
                              int ibl0, int ibl1, __m256 (&acc)[nrc_y]) {
    constexpr int kStride = 32*h;
#ifndef HAVE_VNNI256
    const __m256i flip = _mm256_set1_epi8(-128);
    const __m256i ones = _mm256_set1_epi16(1);
#endif
    for (int ibl = ibl0; ibl < ibl1; ++ibl) {
        const int8_t * qs = iq[ibl].qs + kStride;
        __m256i sum[nrc_y];
#ifdef HAVE_VNNI256
        for (int iy = 0; iy < nrc_y; ++iy) sum[iy] = _mm256_set1_epi32(-128*y[iy][ibl].s);
#else
        for (int iy = 0; iy < nrc_y; ++iy) sum[iy] = _mm256_setzero_si256();
#endif
        for (int j = 0; j < 32; ++j) {
#ifdef HAVE_VNNI256
            // r16 stores q ^ 0x80, i.e. unsigned q + 128: feed VNNI directly.
            const __m256i q = _mm256_loadu_si256((const __m256i *)(qs + 64*j));
            for (int iy = 0; iy < nrc_y; ++iy) {
                const __m256i yj = _mm256_set1_epi32(*(const int32_t *)(y[iy][ibl].qs + 4*j));
                sum[iy] = ggml_mm256_dpbusd_epi32(sum[iy], q, yj);
            }
#else
            const __m256i q = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(qs + 64*j)), flip);
            const __m256i a = _mm256_abs_epi8(q);
            for (int iy = 0; iy < nrc_y; ++iy) {
                const __m256i yj = _mm256_set1_epi32(*(const int32_t *)(y[iy][ibl].qs + 4*j));
                sum[iy] = _mm256_add_epi32(sum[iy], _mm256_madd_epi16(ones, _mm256_maddubs_epi16(a, _mm256_sign_epi8(yj, q))));
            }
#endif
        }
        const __m256 d = _mm256_loadu_ps(iq[ibl].d + 8*h);
        for (int iy = 0; iy < nrc_y; ++iy) {
            acc[iy] = _mm256_fmadd_ps(_mm256_mul_ps(d, _mm256_set1_ps(y[iy][ibl].d)), _mm256_cvtepi32_ps(sum[iy]), acc[iy]);
        }
    }
}

template <int nrc_y>
void mul_mat_q8_k128_r16_q8_k128(int n, const void * vx, size_t bx, const DataInfo& info, int nrc_x) {
    GGML_ASSERT(nrc_x%16 == 0);
    GGML_ASSERT(n%128 == 0);
    const block_q8_K128 * y[nrc_y];
    for (int iy = 0; iy < nrc_y; ++iy) y[iy] = (const block_q8_K128 *)info.src1_row(iy);
    const int nbl = n/128;
    // Consume h = 0 and h = 1 on the same blocks while they are in L1D.
    constexpr int kTile = 8;
    for (int ix = 0; ix < nrc_x; ix += 16) {
        const block_q8_k128_r16 * iq = (const block_q8_k128_r16 *)((const char *)vx + ix*bx);
        __m256 acc0[nrc_y], acc1[nrc_y];
        for (int iy = 0; iy < nrc_y; ++iy) acc0[iy] = acc1[iy] = _mm256_setzero_ps();
        for (int ibl0 = 0; ibl0 < nbl; ibl0 += kTile) {
            const int ibl1 = ibl0 + kTile < nbl ? ibl0 + kTile : nbl;
            nt_r16_accumulate<nrc_y, 0>(iq, y, ibl0, ibl1, acc0);
            nt_r16_accumulate<nrc_y, 1>(iq, y, ibl0, ibl1, acc1);
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            nt_store(info, ix + 0, iy, acc0[iy]);
            nt_store(info, ix + 8, iy, acc1[iy]);
        }
    }
}

inline void transpose_8x8_xor128(const __m256i * r, int8_t * out) {
    const __m256i flip = _mm256_set1_epi8(-128);
    __m256i t[8], u[8];
    for (int k = 0; k < 4; ++k) {
        t[2*k+0] = _mm256_unpacklo_epi32(r[2*k], r[2*k+1]);
        t[2*k+1] = _mm256_unpackhi_epi32(r[2*k], r[2*k+1]);
    }
    for (int k = 0; k < 2; ++k) {
        u[4*k+0] = _mm256_unpacklo_epi64(t[4*k+0], t[4*k+2]);
        u[4*k+1] = _mm256_unpackhi_epi64(t[4*k+0], t[4*k+2]);
        u[4*k+2] = _mm256_unpacklo_epi64(t[4*k+1], t[4*k+3]);
        u[4*k+3] = _mm256_unpackhi_epi64(t[4*k+1], t[4*k+3]);
    }
    for (int m = 0; m < 4; ++m) {
        _mm256_storeu_si256((__m256i *)(out + 64*(m + 0)), _mm256_xor_si256(_mm256_permute2x128_si256(u[m], u[m+4], 0x20), flip));
        _mm256_storeu_si256((__m256i *)(out + 64*(m + 4)), _mm256_xor_si256(_mm256_permute2x128_si256(u[m], u[m+4], 0x31), flip));
    }
}

}

bool iqk_set_kernels_nt(int ne00, int typeA, int typeB, std::array<mul_mat_t, IQK_MAX_NY>& kernels, mul_mat_t& func16) {
    func16 = nullptr;
    if (ne00%iqk_nt4::kBlock != 0 || ggml_type(typeB) != GGML_TYPE_Q8_K128) return false;
    if (ggml_type(typeA) == GGML_TYPE_IQ4_NT) {
        IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_iq4_nt_q8_k128, kernels);
        return true;
    }
    if (ggml_type(typeA) == GGML_TYPE_IQ3_NT) {
        IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_iq3_nt_q8_k128, kernels);
        return true;
    }
    if (ggml_type(typeA) == GGML_TYPE_Q8_K128_R16) {
        IQK_SET_MUL_MAT_FUNCTIONS(mul_mat_q8_k128_r16_q8_k128, kernels);
        return true;
    }
    return false;
}

bool iqk_convert_nt4_q8_k128_r16(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    GGML_ASSERT(n%iqk_nt4::kBlock == 0);
    GGML_ASSERT(nrc_x%16 == 0);
    const int nb = n/iqk_nt4::kBlock;
    block_q8_k128_r16 * y = (block_q8_k128_r16 *)vy;
    const iqk_nt4::LabelsAvx2 L(0);
    __m256i v[16][4], r[8];
    iqk_nt4::RowView rv[16];
    for (int ix = 0; ix < nrc_x; ix += 16) {
        for (int k = 0; k < 16; ++k) rv[k] = iqk_nt4::row_view((const char *)vx + (ix + k)*bx, n);
        for (int i = 0; i < nb; ++i) {
            for (int k = 0; k < 16; ++k) {
                L.labels(rv[k].qs + 64*i, v[k]);
                y[i].d[k] = iqk_nt4::block_scale(rv[k].d, rv[k].q[i]);
            }
            for (int h = 0; h < 2; ++h) {
                for (int c = 0; c < 4; ++c) {
                    for (int k = 0; k < 8; ++k) r[k] = v[8*h + k][c];
                    transpose_8x8_xor128(r, y[i].qs + 64*8*c + 32*h);
                }
            }
        }
        y += nb;
    }
    return true;
}

bool iqk_convert_nt3_q8_k128_r16(int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    GGML_ASSERT(n%iqk_nt3::kBlock == 0);
    GGML_ASSERT(nrc_x%16 == 0);
    const int nb = n/iqk_nt3::kBlock;
    block_q8_k128_r16 * y = (block_q8_k128_r16 *)vy;
    const iqk_nt3::LabelsAvx2 L(0);
    __m256i v[16][4], S[16][4], r[8];
    iqk_nt3::RowView rv[16];
    for (int ix = 0; ix < nrc_x; ix += 16) {
        for (int k = 0; k < 16; ++k) {
            rv[k] = iqk_nt3::row_view((const char *)vx + (ix + k)*bx, n);
            for (int j = 0; j < 4; ++j) S[k][j] = _mm256_setzero_si256();
        }
        for (int i = 0; i < nb; ++i) {
            for (int k = 0; k < 16; ++k) {
                L.labels(rv[k].lo, rv[k].hi, i, S[k], v[k]);
                y[i].d[k] = iqk_nt3::block_scale(rv[k].d, rv[k].q[i]);
            }
            for (int h = 0; h < 2; ++h) {
                for (int c = 0; c < 4; ++c) {
                    for (int k = 0; k < 8; ++k) r[k] = v[8*h + k][c];
                    transpose_8x8_xor128(r, y[i].qs + 64*8*c + 32*h);
                }
            }
        }
        y += nb;
    }
    return true;
}

#endif
#if !defined(HAVE_FANCY_SIMD) && !defined(__AVX2__)

bool iqk_set_kernels_nt(int, int, int, std::array<mul_mat_t, IQK_MAX_NY>&, mul_mat_t& func16) {
    func16 = nullptr;
    return false;
}

bool iqk_convert_nt4_q8_k128_r16(int, const void *, size_t, void *, int) {
    return false;
}

bool iqk_convert_nt3_q8_k128_r16(int, const void *, size_t, void *, int) {
    return false;
}


#endif

#endif
