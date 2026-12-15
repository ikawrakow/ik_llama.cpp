#pragma once

#include "iqk_nt4_codec.h"

namespace iqk_nt3 {

constexpr int kNx    = iqk_nt4::kNx;
constexpr int kBlock = 128;
constexpr int kChunk = 128;
constexpr size_t kStates = 4096;
static_assert(kBlock == iqk_nt4::kBlock, "IQ3_NT shares IQ4_NT's row header");

static const int8_t kTables[4][8] = {
    { -14,   7,  14,  -7,   2,  31, -31,  -2 },
    {  -7,   7, -31,  -2,   2, -14,  14,  31 },
    {   2,  14,   7,  -2, -31, -14,  -7,  31 },
    {  -2,   7,  14,  31, -31,   2,  -7, -14 },
};
constexpr int kTableMax = 31;
constexpr int kLookups  = 4;

static inline int label(int s0, int s1, int s2, int s3, int s4) {
    return kTables[0][(s0 + s1 + s2 + s4) & 7] + kTables[1][(s0 + s3 + s4) & 7] + kTables[2][(s0 + s1 + s3 + s4) & 7] + kTables[3][(s0 + s1 + s2 + s3 + s4) & 7];
}

static inline size_t header_size(int64_t K) { return iqk_nt4::header_size(K); }
static inline size_t row_size(int64_t K)    { return header_size(K) + 3*K/8; }

static inline int stream_column(int t) { return (t/kChunk)*kChunk + 64*(t%2) + (t%kChunk)/2; }

struct RowView {
    float d;
    const uint8_t * q;
    const uint8_t * lo;
    const uint8_t * hi;
};
static inline RowView row_view(const void * row, int64_t K) {
    const uint8_t * p = (const uint8_t *)row;
    RowView r; std::memcpy(&r.d, p, 4);
    r.q = p + 4; r.lo = p + header_size(K); r.hi = r.lo + K/4;
    return r;
}
static inline int symbol(const RowView & r, int t) {
    const int c = t/kChunk, p = (t%kChunk)/2, f = t%2;
    const int lo = ((r.lo[32*c + p/2] >> 4*(p & 1)) >> 2*f) & 3;
    const int hi = (r.hi[16*c + 8*f + p/8] >> (p%8)) & 1;
    return lo | (hi << 2);
}
static inline void pack_symbols(const uint8_t * sym, int64_t K, uint8_t * planes) {
    uint8_t * lo = planes, * hi = planes + K/4;
    for (int64_t t = 0; t < K; ++t) {
        const int c = (int)(t/kChunk), p = (int)((t%kChunk)/2), f = (int)(t%2);
        lo[32*c + p/2] |= (uint8_t)(((sym[t] & 3) << 2*f) << 4*(p & 1));
        hi[16*c + 8*f + p/8] |= (uint8_t)((sym[t] >> 2) << (p%8));
    }
}

static inline float block_scale(float d, int q) { return iqk_nt4::block_scale(d, q); }

static inline void decode_row(const void * row, float * y, int64_t K) {
    const RowView r = row_view(row, K);
    int s1 = 0, s2 = 0, s3 = 0, s4 = 0;
    for (int64_t t = 0; t < K; ++t) {
        const int s0 = symbol(r, (int)t);
        y[stream_column((int)t)] = block_scale(r.d, r.q[t/kBlock])*(float)label(s0, s1, s2, s3, s4);
        s4 = s3; s3 = s2; s2 = s1; s1 = s0;
    }
}

#if defined(__AVX512F__) && defined(__AVX512BW__)
struct LabelsAvx512 {
    __m512i t[4], m3, four, m0f;
    explicit LabelsAvx512(int off) {
        for (int k = 0; k < 4; ++k) {
            int8_t tb[16];
            for (int i = 0; i < 16; ++i) tb[i] = (int8_t)(kTables[k][i & 7] + off);
            t[k] = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)tb));
        }
        m3 = _mm512_set1_epi8(3); four = _mm512_set1_epi8(4); m0f = _mm512_set1_epi16(0x0f0f);
    }
    inline __m512i lab(__m512i s0, __m512i s1, __m512i s2, __m512i s3, __m512i s4) const {
        const __m512i a = _mm512_add_epi8(s0, s4), b = _mm512_add_epi8(s1, s2);
        const __m512i i1 = _mm512_add_epi8(a, s3), i0 = _mm512_add_epi8(a, b);
        const __m512i i2 = _mm512_add_epi8(i1, s1), i3 = _mm512_add_epi8(i1, b);
        return _mm512_add_epi8(_mm512_add_epi8(_mm512_shuffle_epi8(t[0], i0), _mm512_shuffle_epi8(t[1], i1)),
                               _mm512_add_epi8(_mm512_shuffle_epi8(t[2], i2), _mm512_shuffle_epi8(t[3], i3)));
    }
    inline void labels(const uint8_t * lo, const uint8_t * hi, int c, __m512i * S, __m512i * v) const {
        const __m512i xw = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)(lo + 32*c)));
        const __m512i E  = _mm512_ternarylogic_epi32(xw, _mm512_slli_epi16(xw, 4), m0f, 0xa8);
        const __m512i l0 = _mm512_and_si512(E, m3), l1 = _mm512_and_si512(_mm512_srli_epi16(E, 2), m3);
        const __m512i S0 = _mm512_mask_add_epi8(l0, _load_mask64(const_cast<__mmask64 *>((const __mmask64 *)(hi + 16*c))), l0, four);
        const __m512i S1 = _mm512_mask_add_epi8(l1, _load_mask64(const_cast<__mmask64 *>((const __mmask64 *)(hi + 16*c + 8))), l1, four);
        const __m512i X0 = _mm512_alignr_epi32(S0, S[0], 12), X1 = _mm512_alignr_epi32(S1, S[1], 12);
        const __m512i Q0 = _mm512_alignr_epi8(S0, X0, 15), R0 = _mm512_alignr_epi8(S0, X0, 14);
        const __m512i Q1 = _mm512_alignr_epi8(S1, X1, 15), R1 = _mm512_alignr_epi8(S1, X1, 14);
        S[0] = S0; S[1] = S1;
        v[0] = lab(S0, Q1, Q0, R1, R0);
        v[1] = lab(S1, S0, Q1, Q0, R1);
    }
};
#endif

#ifdef __AVX2__
struct LabelsAvx2 {
    __m256i t[4], m3, four, m0f, bsel, bshuf;
    explicit LabelsAvx2(int off) {
        for (int k = 0; k < 4; ++k) {
            int8_t tb[16];
            for (int i = 0; i < 16; ++i) tb[i] = (int8_t)(kTables[k][i & 7] + off);
            t[k] = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)tb));
        }
        m3 = _mm256_set1_epi8(3); four = _mm256_set1_epi8(4); m0f = _mm256_set1_epi16(0x0f0f);
        bsel  = _mm256_set1_epi64x((long long)0x8040201008040201ULL);
        bshuf = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    }
    inline __m256i lab(__m256i s0, __m256i s1, __m256i s2, __m256i s3, __m256i s4) const {
        const __m256i a = _mm256_add_epi8(s0, s4), b = _mm256_add_epi8(s1, s2);
        const __m256i i1 = _mm256_add_epi8(a, s3), i0 = _mm256_add_epi8(a, b);
        const __m256i i2 = _mm256_add_epi8(i1, s1), i3 = _mm256_add_epi8(i1, b);
        return _mm256_add_epi8(_mm256_add_epi8(_mm256_shuffle_epi8(t[0], i0), _mm256_shuffle_epi8(t[1], i1)),
                               _mm256_add_epi8(_mm256_shuffle_epi8(t[2], i2), _mm256_shuffle_epi8(t[3], i3)));
    }
    inline __m256i hi4(uint32_t m) const {
        const __m256i b = _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int)m), bshuf), bsel);
        return _mm256_and_si256(_mm256_cmpeq_epi8(b, bsel), four);
    }
    inline void labels(const uint8_t * lo, const uint8_t * hi, int c, __m256i * S, __m256i * v) const {
        uint64_t h[2]; std::memcpy(h, hi + 16*c, 16);
        __m256i N[4];
        for (int k = 0; k < 2; ++k) {
            const __m256i xw = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(lo + 32*c + 16*k)));
            const __m256i E  = _mm256_and_si256(_mm256_or_si256(xw, _mm256_slli_epi16(xw, 4)), m0f);
            N[k]     = _mm256_add_epi8(_mm256_and_si256(E, m3), hi4((uint32_t)(h[0] >> 32*k)));
            N[2 + k] = _mm256_add_epi8(_mm256_and_si256(_mm256_srli_epi16(E, 2), m3), hi4((uint32_t)(h[1] >> 32*k)));
        }
        __m256i Q[4], R[4];
        for (int f = 0; f < 2; ++f) {
            const __m256i XA = _mm256_permute2x128_si256(N[2*f], S[2*f + 1], 0x03), XB = _mm256_permute2x128_si256(N[2*f + 1], N[2*f], 0x03);
            Q[2*f]     = _mm256_alignr_epi8(N[2*f], XA, 15);     R[2*f]     = _mm256_alignr_epi8(N[2*f], XA, 14);
            Q[2*f + 1] = _mm256_alignr_epi8(N[2*f + 1], XB, 15); R[2*f + 1] = _mm256_alignr_epi8(N[2*f + 1], XB, 14);
        }
        for (int k = 0; k < 2; ++k) {
            v[k]     = lab(N[k], Q[2 + k], Q[k], R[2 + k], R[k]);
            v[2 + k] = lab(N[2 + k], N[k], Q[2 + k], Q[k], R[2 + k]);
        }
        for (int k = 0; k < 4; ++k) S[k] = N[k];
    }
};
#endif

struct Labels {
    std::vector<float> nat, vit;
    float sig = 1;
    Labels() {
        nat.resize(32768); vit.resize(32768);
        for (int i = 0; i < 32768; ++i) nat[i] = (float)label(i >> 12, (i >> 9) & 7, (i >> 6) & 7, (i >> 3) & 7, i & 7);
        for (size_t i = 0; i < 32768; ++i) { const size_t hi = i >> 6, y = (i >> 3) & 7, z = i & 7; vit[(hi << 6) | (z << 3) | y] = nat[i]; }
        double s2 = 0; for (float v : nat) s2 += double(v)*v;
        sig = float(std::sqrt(s2/32768));
    }
};
static inline const Labels & labels() { static const Labels L; return L; }

using Work = iqk_nt4::Work;

#ifdef __AVX512F__
static inline void transpose8(const float * in, float * out) {
    __m256 r[8], t[8];
    for (int i = 0; i < 8; ++i) r[i] = _mm256_loadu_ps(in + 8*i);
    t[0] = _mm256_unpacklo_ps(r[0], r[1]); t[1] = _mm256_unpackhi_ps(r[0], r[1]);
    t[2] = _mm256_unpacklo_ps(r[2], r[3]); t[3] = _mm256_unpackhi_ps(r[2], r[3]);
    t[4] = _mm256_unpacklo_ps(r[4], r[5]); t[5] = _mm256_unpackhi_ps(r[4], r[5]);
    t[6] = _mm256_unpacklo_ps(r[6], r[7]); t[7] = _mm256_unpackhi_ps(r[6], r[7]);
    r[0] = _mm256_shuffle_ps(t[0], t[2], 0x44); r[1] = _mm256_shuffle_ps(t[0], t[2], 0xEE);
    r[2] = _mm256_shuffle_ps(t[1], t[3], 0x44); r[3] = _mm256_shuffle_ps(t[1], t[3], 0xEE);
    r[4] = _mm256_shuffle_ps(t[4], t[6], 0x44); r[5] = _mm256_shuffle_ps(t[4], t[6], 0xEE);
    r[6] = _mm256_shuffle_ps(t[5], t[7], 0x44); r[7] = _mm256_shuffle_ps(t[5], t[7], 0xEE);
    for (int i = 0; i < 4; ++i) {
        _mm256_storeu_ps(out + 8*i,     _mm256_permute2f128_ps(r[i], r[i+4], 0x20));
        _mm256_storeu_ps(out + 8*(i+4), _mm256_permute2f128_ps(r[i], r[i+4], 0x31));
    }
}
static inline void viterbi(const Labels & L, const float * xn, const float * ww, int n, uint8_t * sym, Work & wk) {
    constexpr size_t S = kStates, P = S/8, Q = S/64;
    wk.N.resize(S); wk.T.resize(S); wk.bp.resize(size_t(n)*S);
    float * N = wk.N.data(), * T = wk.T.data();
    std::fill(N, N + S, 1e30f); N[0] = 0;
    for (size_t b = 0; b < Q; ++b) transpose8(N + 64*b, T + 64*b);
    __m256i zi[8]; for (int z = 0; z < 8; ++z) zi[z] = _mm256_set1_epi32(z);
    const float * Lv = L.vit.data();
    for (int t = 0; t < n; ++t) {
        const __m256 xv = _mm256_set1_ps(xn[t]), wv = _mm256_set1_ps(ww[t]);
        uint8_t * bp = wk.bp.data() + size_t(t)*S;
        for (size_t p = 0; p < P; ++p) {
            const float * cT = T + (p % Q)*64, * lv = Lv + p*64;
            __m256 best = _mm256_set1_ps(3e38f); __m256i arg = _mm256_setzero_si256();
            for (int z = 0; z < 8; ++z) {
                const __m256 d = _mm256_sub_ps(xv, _mm256_loadu_ps(lv + 8*z));
                const __m256 e = _mm256_fmadd_ps(_mm256_mul_ps(d, d), wv, _mm256_loadu_ps(cT + 8*z));
                const __mmask8 m = _mm256_cmp_ps_mask(e, best, _CMP_LT_OQ);
                best = _mm256_mask_mov_ps(best, m, e);
                arg  = _mm256_mask_mov_epi32(arg, m, zi[z]);
            }
            _mm256_storeu_ps(N + 8*p, best);
            _mm_storel_epi64((__m128i *)(bp + 8*p), _mm256_cvtepi32_epi8(arg));
        }
        if ((t & 31) == 31) {
            float m = N[0]; for (size_t i = 1; i < S; ++i) m = std::min(m, N[i]);
            for (size_t i = 0; i < S; ++i) N[i] -= m;
        }
        for (size_t b = 0; b < Q; ++b) transpose8(N + 64*b, T + 64*b);
    }
    size_t s = 0; float mn = N[0];
    for (size_t i = 1; i < S; ++i) if (N[i] < mn) { mn = N[i]; s = i; }
    for (int t = n - 1; t >= 0; --t) { const uint8_t z = wk.bp[size_t(t)*S + s]; sym[t] = uint8_t(s >> 9); s = (s % P)*8 + z; }
}
#else
static inline void viterbi(const Labels & L, const float * xn, const float * ww, int n, uint8_t * sym, Work & wk) {
    constexpr size_t S = kStates, P = S/8;
    wk.N.assign(S, 1e30f); wk.T.resize(S); wk.bp.resize(size_t(n)*S);
    float * cost = wk.N.data(), * nw = wk.T.data(); cost[0] = 0;
    for (int t = 0; t < n; ++t) {
        uint8_t * bp = wk.bp.data() + size_t(t)*S;
        for (size_t sp = 0; sp < S; ++sp) {
            const size_t h = sp % P; float best = 3e38f; int arg = 0;
            for (int z = 0; z < 8; ++z) {
                const float d = xn[t] - L.nat[sp*8 + z];
                const float e = d*d*ww[t] + cost[h*8 + z];
                if (e < best) { best = e; arg = z; }
            }
            nw[sp] = best; bp[sp] = uint8_t(arg);
        }
        std::swap(cost, nw);
        if ((t & 31) == 31) {
            float m = cost[0]; for (size_t i = 1; i < S; ++i) m = std::min(m, cost[i]);
            for (size_t i = 0; i < S; ++i) cost[i] -= m;
        }
    }
    size_t s = 0; for (size_t i = 1; i < S; ++i) if (cost[i] < cost[s]) s = i;
    for (int t = n - 1; t >= 0; --t) { const uint8_t z = wk.bp[size_t(t)*S + s]; sym[t] = uint8_t(s >> 9); s = (s % P)*8 + z; }
}
#endif

static inline void decode_stream(const Labels & L, const uint8_t * sym, int n, float * v) {
    size_t win = 0;
    for (int t = 0; t < n; ++t) { win = (win >> 3) | (size_t(sym[t]) << 12); v[t] = L.nat[win]; }
}

struct EncState {
    std::vector<float>   s;
    std::vector<float>   q;
    std::vector<double>  vnum, vden;
    std::vector<uint8_t> qs8;
    std::vector<uint8_t> sym_best, q_best;
    float  d_best = 0;
    double best = -1;
};

static inline void enc_init(const Labels & L, const float * x, const float * w, int n, EncState & st) {
    const int sb = kBlock, nb = n/sb;
    st.s.resize(nb); st.q.resize(n); st.vnum.resize(nb); st.vden.resize(nb); st.qs8.resize(nb); st.q_best.resize(nb); st.sym_best.resize(n);
    st.best = -1; st.d_best = 0;
    for (int b = 0; b < nb; ++b) {
        double sw = 0, sx = 0;
        for (int j = b*sb; j < (b+1)*sb; ++j) { sw += w[j]; sx += double(w[j])*x[j]*x[j]; }
        st.s[b] = (sw > 0 && sx > 0) ? float(std::sqrt(sx/sw)/L.sig) : 1e-12f;
    }
}

static inline void enc_targets(const EncState & st, const float * x, const float * w, int n, float * xn, float * ww) {
    for (int j = 0; j < n; ++j) {
        const float sc = st.s[j/kBlock];
        if (sc > 0) { xn[j] = x[j]/sc; ww[j] = w[j]*sc*sc; } else { xn[j] = 0; ww[j] = 0; }
    }
}

static inline void enc_finish(const Labels & L, const float * x, const float * w, int n, const uint8_t * sym, EncState & st) {
    const int sb = kBlock, nb = n/sb;
    decode_stream(L, sym, n, st.q.data());
    for (int b = 0; b < nb; ++b) {
        double num = 0, den = 0;
        const int j0 = b*sb, j1 = (b+1)*sb;
        for (int j = j0; j < j1; ++j) { num += double(w[j])*x[j]*st.q[j]; den += double(w[j])*st.q[j]*st.q[j]; }
        if (den > 0 && num != 0) st.s[b] = float(num/den);
        st.vnum[b] = num; st.vden[b] = den;
    }
    float d; iqk_nt4::quantize_scales(st.s.data(), st.vnum.data(), st.vden.data(), nb, d, st.qs8.data());
    double E = 0;
    for (int b = 0; b < nb; ++b) {
        const int j0 = b*sb, j1 = (b+1)*sb;
        for (int j = j0; j < j1; ++j) { const double e = x[j] - double(st.s[b])*st.q[j]; E += w[j]*e*e; }
    }
    if (st.best < 0 || E < st.best) {
        st.best = E; st.d_best = d;
        std::memcpy(st.q_best.data(), st.qs8.data(), nb);
        std::memcpy(st.sym_best.data(), sym, n);
    }
}

static inline double encode_stream(const Labels & L, const float * x, const float * w, int n, int passes,
                                   uint8_t * sym, float & d_out, uint8_t * q_out, Work & wk) {
    EncState st;
    enc_init(L, x, w, n, st);
    wk.xn.resize(n); wk.ww.resize(n);
    std::vector<uint8_t> s3(n);
    for (int pass = 0; pass < passes; ++pass) {
        enc_targets(st, x, w, n, wk.xn.data(), wk.ww.data());
        viterbi(L, wk.xn.data(), wk.ww.data(), n, s3.data(), wk);
        enc_finish(L, x, w, n, s3.data(), st);
    }
    d_out = st.d_best;
    std::memcpy(q_out, st.q_best.data(), n/kBlock);
    std::memcpy(sym, st.sym_best.data(), n);
    return st.best;
}

}
