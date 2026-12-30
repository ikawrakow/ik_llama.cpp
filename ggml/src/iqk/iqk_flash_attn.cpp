//
// Copyright (C) 2024-2025 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//

#include "iqk_config.h"
#include "iqk_mul_mat.h"
#include "iqk_flash_impl.h"
#include "ggml.h"
#ifdef GGML_NUMA_SHARD
#include "ggml-numa.h"
#endif

#if defined IQK_IMPLEMENT && defined GGML_IQK_FLASH_ATTENTION

#include <algorithm>
#include <cstdio>
#include <vector>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <unordered_set>
#include <atomic>

namespace {
inline uint32_t simple_gcd(uint32_t a, uint32_t b) {
    while (a != b) {
        if (a > b) a -= b;
        else b -= a;
    }
    return a;
}
inline void accumulate_qkv(int Dv, float& M, float& S, float Mj, float Sj, float * Racc, const float * R) {
    if (Mj == -INFINITY) return;
    if (Mj > M) {
        if (M == -INFINITY) {
            std::memcpy(Racc, R, Dv*sizeof(float));
            S = Sj;
        } else {
            float c = exp(M - Mj);
            S = c*S + Sj;
            for (int i = 0; i < Dv; ++i) Racc[i] = c*Racc[i] + R[i];
        }
        M = Mj;
    } else {
        float c = exp(Mj - M);
        S += c*Sj;
        for (int i = 0; i < Dv; ++i) Racc[i] += c*R[i];
    }
}
// Decode, one index list per KV head (indexer {nkv, nek2}). The lists are whole blocks of 128 cells,
// so every 32-entry chunk names 32 consecutive cells and is read in place.
bool iqk_fa_indexed_kv_heads(int int_type_k, int int_type_v, int Dk, int Dv, int neq2, int nek2, int nkv,
        long nbq2, long nbk2, long nbv2, long nb1, int stride_k, int stride_v,
        const char * q, const char * k, const char * v, const ggml_fp16_t * mask, const char * idx, size_t idx_stride,
        const float * sinks, float scale, float softcap, float * qkv, char * work,
        barrier_t barrier, void * barrier_data, int ith, int nth) {
    const int rk2    = neq2/nek2;
    const int nchunk = nkv/32;
    const int nunit  = nek2*nchunk;
    const int upt    = (nunit + nth - 1)/nth;
    const int u_first = std::min(ith*upt, nunit);
    const int u_last  = std::min(u_first + upt, nunit);
    const size_t size_part = (Dv + 2)*rk2*sizeof(float);
    auto part = [&](int t, int g) { return (float *)(work + (size_t(t)*nek2 + g)*size_part); };
    auto tmp  = (float *)(work + size_t(nth)*nek2*size_part + ith*size_part);

    for (int g = 0; g < nek2; ++g) {
        auto PM = part(ith, g) + rk2*Dv;
        for (int j = 0; j < rk2; ++j) PM[j] = -INFINITY;
    }
    bool ok = true;
    for (int u = u_first; u < u_last; ) {
        const int g = u/nchunk;
        const int * ig = (const int *)(idx + g*idx_stride);
        const int c = u - g*nchunk;
        const int c_end = std::min(u_last - g*nchunk, nchunk);
        const int c0 = ig[32*c];
        int e = c + 1;
        while (e < c_end && ig[32*e] == c0 + 32*(e - c)) ++e;
        auto Mt = tmp + rk2*Dv, St = Mt + rk2;
        if (!iqk_flash_attn_impl(int_type_k, int_type_v, Dk, Dv, rk2, 32*(e - c), nbq2, stride_k, stride_v, 0, Dv,
                (const float *)(q + g*rk2*nbq2), k + g*nbk2 + size_t(c0)*stride_k, v + g*nbv2 + size_t(c0)*stride_v,
                mask + c0, nullptr, 0, scale, softcap, tmp, Mt, St)) {
            ok = false;
            break;
        }
        auto P = part(ith, g);
        auto PM = P + rk2*Dv, PS = PM + rk2;
        for (int j = 0; j < rk2; ++j) accumulate_qkv(Dv, PM[j], PS[j], Mt[j], St[j], P + j*Dv, tmp + j*Dv);
        u = g*nchunk + e;
    }

    barrier(barrier_data);
    if (!ok) return false;

    for (int h = ith; h < neq2; h += nth) {
        const int g = h/rk2, j = h - g*rk2;
        auto Racc = qkv + h*nb1/sizeof(float);
        float M = -INFINITY, S = 0;
        for (int t = 0; t < nth; ++t) {
            auto P = part(t, g);
            accumulate_qkv(Dv, M, S, P[rk2*Dv + j], P[rk2*Dv + rk2 + j], Racc, P + j*Dv);
        }
        if (sinks) {
            float s = sinks[h];
            if (s > M) {
                float m = expf(M - s);
                for (int i = 0; i < Dv; ++i) Racc[i] *= m;
                S = S*m + 1;
            } else {
                S += expf(s - M);
            }
        }
        float norm = 1/S;
        for (int i = 0; i < Dv; ++i) Racc[i] *= norm;
    }
    return true;
}
// Prefill, one index list per query row and KV head (indexer {nkv, nek2, neq1}), gathered as the nek2 == 1 path does per row.
bool iqk_fa_indexed_kv_heads_rows(int int_type_k, int int_type_v, int Dk, int Dv, int neq1, int neq2, int nek2, int nkv,
        long nbq2, long nbk2, long nbv2, long nb1, int ne1, int stride_q, int stride_k, int stride_v, int stride_m,
        size_t row_size_k, size_t row_size_v, const char * q, const char * k, const char * v, const ggml_fp16_t * mask,
        const char * idx, size_t idx_nb1, size_t idx_nb2, const float * sinks, float scale, float softcap, float * qkv,
        char * work, int ith, int nth) {
    const int rk2     = neq2/nek2;
    const int nunit   = neq1*nek2;
    const int upt     = (nunit + nth - 1)/nth;
    const int u_first = std::min(ith*upt, nunit);
    const int u_last  = std::min(u_first + upt, nunit);
    auto work_k = work + size_t(ith)*(row_size_k + row_size_v + 64)*nkv;
    auto work_v = work_k + row_size_k*nkv;
    auto work_m = (ggml_fp16_t *)(work_v + row_size_v*nkv);

    for (int u = u_first; u < u_last; ++u) {
        const int iq = u/nek2, g = u - iq*nek2;
        auto ig = (const int *)(idx + iq*idx_nb2 + g*idx_nb1);
        auto M  = (const ggml_fp16_t *)((const char *)mask + size_t(iq)*stride_m);
        for (int j = 0; j < nkv; ++j) {
            std::memcpy(work_k + row_size_k*j, k + g*nbk2 + size_t(ig[j])*stride_k, row_size_k);
            std::memcpy(work_v + row_size_v*j, v + g*nbv2 + size_t(ig[j])*stride_v, row_size_v);
            work_m[j] = M[ig[j]];
        }
        if (!iqk_flash_attn_impl(int_type_k, int_type_v, Dk, Dv, rk2, nkv, nbq2, row_size_k, row_size_v, 0, Dv,
                 (const float *)(q + iq*stride_q + g*rk2*nbq2), work_k, work_v, work_m, sinks ? sinks + g*rk2 : nullptr, 1,
                 scale, softcap, qkv + (size_t(iq)*ne1 + g*rk2)*nb1/sizeof(float), nullptr, nullptr)) return false;
    }
    return true;
}
}

// Split-K for GQA: the KV cache of every KV head is cut into chunks of nk rows (multiple of 32),
// chunk istep_k is processed by thread istep_k % nth.
// The multi-token path re-reads every chunk once per query token, so the K+V bytes of a chunk
// should stay inside L2.
static constexpr size_t kChunkL2Budget = 512*1024;
static constexpr int kMultiTokenGqaSplitKMaxNq = 16;
static constexpr int kMultiTokenGqaSplitKMinNk = 4096;

static inline int iqk_fa_swa_effective_nek1(int nek1, int neq1, int n_swa, bool has_mask) {
    if (n_swa > 0 && has_mask) {
        constexpr int kMinBatch = 256;
        int ntokens = std::max(kMinBatch, neq1 + kMinBatch - 2);
        int nblock  = (ntokens + n_swa + kMinBatch - 1)/kMinBatch;
        int first   = nek1 - nblock*kMinBatch;
        if (first > 0) return nek1 - first;
    }
    return nek1;
}

static inline bool iqk_fa_use_multi_token_gqa_split_k(
        bool has_rel_bias, int neq1, int neq2, int neq3, int rk2, int rv2, int nek1, int nek2, int nth) {
    if (has_rel_bias || neq3 != 1 || rk2 <= 1 || rk2 != rv2 || nek2 <= 1 || nek1/32 <= 1 || nth < 1) {
        return false;
    }
    if (neq1 >= 2 && neq1 <= 7) {
        return true;
    }
    if (neq1 >= 8 && neq1 <= kMultiTokenGqaSplitKMaxNq && nek1 >= kMultiTokenGqaSplitKMinNk) {
        int ntg   = nth/simple_gcd(neq2*neq3, nth);
        int neq1g = (neq1 + ntg - 1)/ntg;
        return neq1g <= rk2;
    }
    return false;
}

static inline int iqk_fa_split_k_max_nk(size_t kv_row_bytes) {
    if (kv_row_bytes == 0) return 0;
    int m = int(kChunkL2Budget/kv_row_bytes)/32*32;
    return std::max(32, m);
}

static inline int iqk_fa_split_k_max_steps(int nek1, int nek2, int nth, int max_nk = 0) {
    // upper bound of nek2*nkk for any nek1' <= nek1, used to size the work buffer
    int nstep_k = nek2*((nek1 + 31)/32);
    int bound = 4*nth + nek2;
    if (max_nk > 0) bound = std::max(bound, nek2*((nek1 + max_nk - 1)/max_nk) + nek2);
    if (nstep_k > bound) nstep_k = bound;
    return nstep_k;
}

static int iqk_fa_split_k_chunk_simple(int nek1, int nek2, int nth) {
    int gcd = simple_gcd(nek2, nth);
    int nth_k  = nth/gcd;
    int nek2_k = nek2/gcd;
    int nchunk = nek2_k*nek1/32;
    int npt = (nchunk + nth_k - 1)/nth_k;
    if (npt*nth_k == nchunk) {
        return 32 * (nek2*nek1/(32*nth));
    }
    int nm = 1;
    while (nm*4 < npt) nm *= 2;
    return 32*nm;
}

// Picks the chunk count per KV head with the lowest maximum per-thread load (rows plus a fixed
// per-chunk overhead) within the work buffer bound. With max_nk > 0, larger chunks are used only
// if nothing within the bound fits.
static int iqk_fa_split_k_chunk(int nek1, int nek2, int nth, int max_nk = 0) {
    if (nek2 <= 1) return iqk_fa_split_k_chunk_simple(nek1, nek2, nth);
    thread_local int c_nek1 = -1, c_nek2 = -1, c_nth = -1, c_max = -1, c_nk = 0;
    if (nek1 == c_nek1 && nek2 == c_nek2 && nth == c_nth && max_nk == c_max) return c_nk;
    constexpr int kOverheadRows = 32;
    const int nblk      = (nek1 + 31)/32;
    const int max_steps = iqk_fa_split_k_max_steps(nek1, nek2, nth, max_nk);
    const int max_nkk   = std::max(1, std::min(nblk, max_steps/std::max(1, nek2)));
    std::vector<int64_t> load(nth);
    int best_nk = 0, smallest_nk = 32*nblk;
    int64_t best_cost = INT64_MAX;
    int best_steps = INT32_MAX;
    for (int want = 1; want <= max_nkk; ++want) {
        const int nk  = 32*((nblk + want - 1)/want);
        const int nkk = (nek1 + nk - 1)/nk;
        const int nstep_k = nek2*nkk;
        if (nstep_k > max_steps) continue;
        smallest_nk = std::min(smallest_nk, nk);
        if (max_nk > 0 && nk > max_nk) continue;
        std::fill(load.begin(), load.end(), 0);
        for (int istep_k = 0; istep_k < nstep_k; ++istep_k) {
            const int ik01    = nk*(istep_k % nkk);
            const int this_nk = ik01 + nk <= nek1 ? nk : nek1 - ik01;
            load[istep_k % nth] += this_nk + kOverheadRows;
        }
        const int64_t cost = *std::max_element(load.begin(), load.end());
        if (cost < best_cost || (cost == best_cost && nstep_k < best_steps)) {
            best_cost = cost; best_steps = nstep_k; best_nk = nk;
        }
    }
    if (best_nk == 0) best_nk = smallest_nk;
    c_nek1 = nek1; c_nek2 = nek2; c_nth = nth; c_max = max_nk; c_nk = best_nk;
    return best_nk;
}

size_t iqk_fa_work_buffer_size(const struct ggml_tensor * dst, int nth) {
    auto Q = dst->src[0];
    auto K = dst->src[1];
    auto V = dst->src[2];
    if (dst->src[6] && (Q->ne[0] != 128 || V->ne[0] != 128)) return 0;
    auto indexer = dst->src[5];
    // must match the sparse entry in iqk_flash_attn_noalibi (an unsupported K/V type enters it there, then aborts)
    if (indexer && indexer->type == GGML_TYPE_I32 && indexer->ne[0] < K->ne[1] && indexer->ne[0] % 32 == 0 && dst->src[3] &&
        Q->ne[3] == 1 && K->ne[3] == 1 && V->ne[3] == 1 &&
        K->ne[2] > 1 && indexer->ne[1] == K->ne[2] && indexer->ne[2] == Q->ne[1] && Q->ne[2] % K->ne[2] == 0) {
        auto row_size_k = ggml_row_size(K->type, K->ne[0]);
        auto row_size_v = ggml_row_size(V->type, V->ne[0]);
        if (Q->ne[1] > 1) {
            // iqk_fa_indexed_kv_heads_rows
            return nth*(row_size_k + row_size_v + 64)*indexer->ne[0];
        }
        // iqk_fa_indexed_kv_heads
        size_t size_part = (V->ne[0] + 2)*(Q->ne[2]/K->ne[2])*sizeof(float);
        return nth*(K->ne[2] + 1)*size_part;
    }
    if (indexer && indexer->type == GGML_TYPE_I32 && indexer->ne[0] < K->ne[1] &&
        Q->ne[3] == 1 && K->ne[3] == 1 && V->ne[3] == 1 && (K->ne[2] == 1 || (Q->ne[1] > 1 &&
        K->nb[2] == ggml_row_size(K->type, K->ne[0]) && V->nb[2] == ggml_row_size(V->type, V->ne[0])))) {
        auto local_dst = *dst;
        local_dst.src[5] = local_dst.src[6] = local_dst.src[7] = local_dst.src[8] = local_dst.src[9] = nullptr;
        auto row_size_k = ggml_row_size(K->type, K->ne[0])*K->ne[2];
        auto row_size_v = ggml_row_size(V->type, V->ne[0])*K->ne[2];
        auto work_size  = (row_size_k + row_size_v + 64) * indexer->ne[0];
        work_size += indexer->ne[0]*sizeof(uint16_t);
        size_t result = work_size * nth;
        if (Q->ne[1] == 1) result += 512*sizeof(float);
        return result + iqk_fa_work_buffer_size(&local_dst, nth);
        //return work_size * nth;
    }
    int rk2 = Q->ne[2]/K->ne[2];
    const int eff_nek1 = iqk_fa_swa_effective_nek1(K->ne[1], Q->ne[1], dst->op_params[4], dst->src[3] != nullptr);
    // multi-token GQA split-K (2..16 query tokens), must match iqk_flash_attn_noalibi
    if (iqk_fa_use_multi_token_gqa_split_k(dst->src[6] != nullptr, Q->ne[1], Q->ne[2], Q->ne[3], rk2, Q->ne[2]/V->ne[2], eff_nek1, K->ne[2], nth)) {
        const int max_nk = iqk_fa_split_k_max_nk(ggml_row_size(K->type, K->ne[0]) + ggml_row_size(V->type, V->ne[0]));
        int nstep_k = iqk_fa_split_k_max_steps(eff_nek1, K->ne[2], nth, max_nk);
        size_t result_size = (V->ne[0] + 16)*rk2*sizeof(float)*Q->ne[1];
        return nstep_k*result_size;
    }
    size_t size = 0;
    if (Q->ne[1] >= 8 && K->type == GGML_TYPE_Q8_0) {
        size = ggml_row_size(GGML_TYPE_Q8_0, K->ne[0]) * K->ne[1]*K->ne[2]*K->ne[3];
    }
    if (Q->ne[1] == 1 && Q->ne[3] == 1 && Q->ne[2]/K->ne[2] > 1 && nth >= 1 && (K->ne[1]/32 > 1 || dst->src[6])) {
        if (K->ne[2] > 1) {
            // Cover any nek1 that iqk_flash_attn_noalibi narrows to at run time.
            int nstep_k = iqk_fa_split_k_max_steps(K->ne[1], K->ne[2], nth);
            size_t result_size = (V->ne[0] + 16)*Q->ne[2]/K->ne[2]*sizeof(float);
            size += nstep_k*result_size;
            return size;
        }
        // With nth >= rk2 the consumer can fall through to the chunked loop, which uses up to 4*nth slots.
        int nstep_k = nth;
        if (nth >= rk2 || (dst->src[6] && dst->src[4])) {
            nstep_k = (K->ne[1] + 31)/32;
            if (nstep_k > 4*nth) nstep_k = 4*nth;
            if (nstep_k < nth) nstep_k = nth;
        }
        size_t result_size = (V->ne[0] + 16)*rk2*sizeof(float);
        size += nstep_k*result_size;
        return size;
    }
    return size;
}

static inline const std::unordered_set<ggml_type> & supported_kv_types() {
#ifdef GGML_IQK_FA_ALL_QUANTS
    static std::unordered_set<ggml_type> k_supported = {
        GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q8_KV, GGML_TYPE_Q6_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_IQ4_NL
    };
#else
    static std::unordered_set<ggml_type> k_supported = {
        GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q8_KV, GGML_TYPE_Q6_0,
    };
#endif
    return k_supported;
}

static inline bool are_kv_types_supported(ggml_type type_k, ggml_type type_v, [[maybe_unused]] bool rel_bias = false) {
    if (type_k == GGML_TYPE_BF16) {
        if (type_v != type_k) {
            return false;
        }
#if defined(__AVX512BF16__) || defined(__ARM_FEATURE_BF16)
        return true;
#else
        return false;
#endif
    }
#if !GGML_IQK_FA_ALL_QUANTS
    if (rel_bias && type_k == GGML_TYPE_Q8_KV) return false;
#endif
    auto & supported = supported_kv_types();
    auto it_k = supported.find(type_k);
    auto it_v = supported.find(type_v);
    return it_k != supported.end() && it_v != supported.end();
}

// TODO: get the ggml_type enum here without pollution
//
extern "C" IQK_API bool iqk_flash_attn_noalibi(int type_q, int type_mask, float max_bias,
                            int neq3, int neq2, long nbq3, long nbq2,
                            int nek3, int nek2, long nbk3, long nbk2,
                            int nev3, int nev2, long nbv3, long nbv2,
                            int ne2,  int ne1,  long nb1,
                            int int_type_k_in,      // type of k
                            int int_type_v,         // type of v
                            int Dk,                 // K head size
                            int Dv,                 // V head size
                            int neq1,               // number of columns in q
                            int nek1,               // number of rows in k
                            int stride_q,           // distance between q columns in bytes
                            int stride_k,           // distance between k rows in bytes
                            int stride_v,           // distance between v rows in bytes
                            int stride_m,           // distance between mask rows (in bytes
                            const void  * q,        // q matrix.
                            const void  * k,        // k matrix. Assumed to be fp16, nq x nk elements
                            const void  * v,        // v matrix. Assumed to be fp16, nq x nk elements
                            const void  * mask,     // mask. If not null, assumed to be fp16. nq x nk elements
                            const void  * sinks,    // mask. If not null, assumed to be fp16. nq x nk elements
                            float         scale,    // scale applied before softmax
                            float         softcap,  // if > 0, a "soft-cap" operation is applied before softmax
                            float       * qkv,      // v*softmax(scale*(k*q))
                            [[maybe_unused]] void * work_buffer_in, [[maybe_unused]] barrier_t barrier, [[maybe_unused]] void * barrier_data,
                            int ith, int nth, int n_swa, [[maybe_unused]] const ggml_tensor * dst,
                            [[maybe_unused]] void * shared_counter) {

    if (type_q != 0 || type_mask != 1 || max_bias > 0) return false;

    auto indexer = dst ? dst->src[5] : nullptr;
    auto rs = dst ? dst->src[6] : nullptr;
    auto pos_q = dst ? dst->src[7] : nullptr;
    auto pos_k = dst ? dst->src[8] : nullptr;
    auto w = dst ? dst->src[9] : nullptr;
    if (rs && (Dk != 128 || Dv != 128)) return false;

    if (indexer && indexer->type == GGML_TYPE_I32) {
        // an unsupported K/V type must reach the abort below, as without the indexer, not the generic indexer path
        if (indexer->ne[0] < nek1 && neq3 == 1 && nek3 == 1 && nev3 == 1 && nek2 > 1 && indexer->ne[1] == nek2 &&
            indexer->ne[2] == neq1 && neq2 % nek2 == 0 && indexer->ne[0] % 32 == 0 && mask) {
            if (are_kv_types_supported(ggml_type(int_type_k_in), ggml_type(int_type_v))) {
                if (neq1 == 1) {
                    return iqk_fa_indexed_kv_heads(int_type_k_in, int_type_v, Dk, Dv, neq2, nek2, indexer->ne[0],
                            nbq2, nbk2, nbv2, nb1, stride_k, stride_v,
                            (const char *)q, (const char *)k, (const char *)v, (const ggml_fp16_t *)mask,
                            (const char *)indexer->data, indexer->nb[1], (const float *)sinks, scale, softcap, qkv,
                            (char *)work_buffer_in, barrier, barrier_data, ith, nth);
                }
                auto row_size_k = ggml_row_size(ggml_type(int_type_k_in), Dk);
                auto row_size_v = ggml_row_size(ggml_type(int_type_v   ), Dv);
                return iqk_fa_indexed_kv_heads_rows(int_type_k_in, int_type_v, Dk, Dv, neq1, neq2, nek2, indexer->ne[0],
                        nbq2, nbk2, nbv2, nb1, ne1, stride_q, stride_k, stride_v, stride_m, row_size_k, row_size_v,
                        (const char *)q, (const char *)k, (const char *)v, (const ggml_fp16_t *)mask,
                        (const char *)indexer->data, indexer->nb[1], indexer->nb[2], (const float *)sinks, scale, softcap, qkv,
                        (char *)work_buffer_in, ith, nth);
            }
        } else if (indexer->ne[0] < nek1 && neq3 == 1 && nek3 == 1 && nev3 == 1 && (nek2 == 1 || (neq1 > 1 &&
            nbk2 == (long)ggml_row_size(ggml_type(int_type_k_in), Dk) && nbv2 == (long)ggml_row_size(ggml_type(int_type_v), Dv)))) {
            // Workbuffer: we need
            // * indexer->ne[0] * sizeof(ggml_half) to extract the mask for a row
            // * indexer->ne[0] * ggml_row_size(int_type_k_in, Dk) to extract the selected K cache entries
            // * indexer->ne[0] * ggml_row_size(int_type_v, Dv) to extract the selected V cache entries
            auto row_size_k = ggml_row_size(ggml_type(int_type_k_in), Dk)*nek2;
            auto row_size_v = ggml_row_size(ggml_type(int_type_v   ), Dv)*nek2;
            auto work_size  = (row_size_k + row_size_v + 64) * indexer->ne[0];
            ggml_fp16_t h_inf = ggml_fp32_to_fp16(-INFINITY);
            ggml_fp16_t h_zero = ggml_fp32_to_fp16(0.0f);
            int  nkv = indexer->ne[0];
            if (neq1 == 1) {
                //if (ith == 0) printf("------------------------- single token case with indexer\n");
                GGML_ASSERT(neq2 <= 256);
                auto idx = (const int *)indexer->data;
                auto M = (const ggml_fp16_t *)mask;
                auto work_k = (char *)work_buffer_in;
                auto work_v = work_k + row_size_k*indexer->ne[0];
                auto work_m0 = (ggml_fp16_t *)(work_v + row_size_v*indexer->ne[0]);
                auto work_m = work_m0 + indexer->ne[0]*ith;
                for (int j = 0; j < nkv; ++j) {
                    if (idx[j] >= 0) {
                        work_m[j] = M ? M[idx[j]] : h_zero;
                        if (j % nth == ith) {
                            std::memcpy(work_k + row_size_k*j, ((const char *)k + idx[j]*stride_k), row_size_k);
                            if (k != v) {
                                std::memcpy(work_v + row_size_v*j, ((const char *)v + idx[j]*stride_v), row_size_v);
                            }
                        }
                    } else {
                        work_m[j] = h_inf;
                        if (j % nth == ith) {
                            std::memset(work_k + row_size_k*j, 0, row_size_k);
                            if (k != v) {
                                std::memset(work_v + row_size_v*j, 0, row_size_v);
                            }
                        }
                    }
                }
                barrier(barrier_data);
                return iqk_flash_attn_noalibi(type_q, type_mask, 0.0f,
                            neq3, neq2, nbq3, nbq2,
                            nek3, nek2, row_size_k*nek2, row_size_k*nek2,
                            nev3, nev2, row_size_v*nek2, row_size_v*nek2,
                            ne2,  ne1,  nb1,
                            int_type_k_in, int_type_v, Dk, Dv,
                            neq1, nkv, stride_q, row_size_k, row_size_v, nkv*sizeof(uint16_t),
                            q, work_k, k == v ? work_k : work_v, work_m, sinks, scale, softcap, qkv,
                            work_m0 + nkv*nth, barrier, barrier_data, ith, nth, 0, nullptr, shared_counter);
            }
            auto work_k = (char *)work_buffer_in + ith*work_size;
#ifdef GGML_NUMA_SHARD
            // Shared-list QSA verification. Give each (query, KV head) its own worker
            // and keep the original private scratch slot. Each head still visits the
            // same selected cells in order, with no cross-worker softmax reduction.
            if (neq1 >= 2 && neq1 <= 7 && nek2 > 1 && nek2 == nev2 && neq2 % nek2 == 0 && nek2 <= nth/neq1 &&
                    !mask && !sinks && !rs && k != v && ggml_numa_shard_active()) {
                // Spread jobs over the full team so both sockets use their local K/V.
                const int jobs = neq1 * nek2;
                const int job = int(int64_t(ith) * jobs / nth);
                if (job == int64_t(ith + 1) * jobs / nth) return true;
                const int head = job % nek2;
                row_size_k /= nek2;
                row_size_v /= nek2;
                neq2 /= nek2;
                k = (const char *)k + head*nbk2;
                v = (const char *)v + head*nbv2;
                q = (const char *)q + head*neq2*nbq2;
                qkv += head*neq2*nb1/sizeof(float);
                ith = job / nek2;
                nek2 = 1;
            }
#endif
            int npt = (neq1 + nth - 1)/nth;
            int ith_mid = nth;
            int neq1_this_thread = npt;
            int first = ith*npt;
            if (npt*nth > neq1) {
                ith_mid = neq1 - nth*(npt - 1);
                if (ith >= ith_mid) {
                    --neq1_this_thread;
                    if (neq1_this_thread < 1) return true;
                    first = ith_mid*npt + (ith - ith_mid)*neq1_this_thread;
                }
            }
            auto work_v = work_k + row_size_k*indexer->ne[0];
            auto work_m = (ggml_fp16_t *)(work_v + row_size_v*indexer->ne[0]);
            thread_local std::vector<int> last_idx;
            if (int(last_idx.size()) < nkv) last_idx.resize(nkv);
            for (int j = 0; j < nkv; ++j) last_idx[j] = -2;
            for (int iq = first; iq < first + neq1_this_thread; ++iq) {
                auto idx = (const int *)((const char *)indexer->data + iq*indexer->nb[1]);
                auto M = mask ? (const ggml_fp16_t *)((const char *)mask + iq*size_t(stride_m)) : nullptr;
                int non = 0;
                for (int j = 0; j < nkv; ++j) {
                    if (idx[j] >= 0 && (!M || M[idx[j]] == h_zero)) {
                        work_m[non] = h_zero;
                        if (idx[j] != last_idx[non]) {
                            std::memcpy(work_k + row_size_k*non, ((const char *)k + idx[j]*stride_k), row_size_k);
                            if (k != v) {
                                std::memcpy(work_v + row_size_v*non, ((const char *)v + idx[j]*stride_v), row_size_v);
                            }
                            last_idx[non] = idx[j];
                        }
                        ++non;
                    }
                }
                if (non == 0) continue;
                int this_nkv = 32*((non + 31)/32);
                if (this_nkv > non) {
                    for (int j = non; j < nkv; ++j) {
                        work_m[j] = h_inf;
                        if (last_idx[j] != -1) {
                            last_idx[j] = -1;
                            std::memset(work_k + row_size_k*j, 0, row_size_k);
                            if (k != v) {
                                std::memset(work_v + row_size_v*j, 0, row_size_v);
                            }
                        }
                    }
                }
                auto this_q = (const char *)q + iq*stride_q;
                auto this_qkv = qkv + iq*ne1*nb1/sizeof(float);
                for (int ik2 = 0; ik2 < nek2; ++ik2) {
                    if (!iqk_flash_attn_impl(int_type_k_in, int_type_v,
                                Dk, Dv, neq2/nek2, this_nkv, nbq2, row_size_k, row_size_v, 0, Dv,
                                (const float *)(this_q + ik2*(neq2/nek2)*nbq2),
                                work_k + ik2*row_size_k/nek2,
                                k == v ? work_k + ik2*row_size_k/nek2 : work_v + ik2*row_size_v/nek2,
                                work_m, (const float *)sinks, 1, scale, softcap,
                                this_qkv + ik2*(neq2/nek2)*nb1/sizeof(float), nullptr, nullptr)) return false;
                }
            }
            return true;
        }
    }

    if (auto type_k = ggml_type(int_type_k_in), type_v = ggml_type(int_type_v); !are_kv_types_supported(type_k, type_v, rs != nullptr)) {
        if (rs) return false;
        if (ith == 0) {
            fprintf(stderr, "\n==================== K cache %s coupled with V cache %s is not a supported combination on the CPU backend.\n",
                    ggml_type_name(type_k), ggml_type_name(type_v));
            auto & supported = supported_kv_types();
            fprintf(stderr, "Supported types are:\n");
            for (auto type : supported) {
                fprintf(stderr, "    %s\n", ggml_type_name(type));
            }
            fprintf(stderr, "    Warning: ik_llama.cpp does not support Q5_0 or Q5_1 KV cache on the CPU.\n");
#if defined(__AVX512BF16__) || defined(__ARM_FEATURE_BF16)
            fprintf(stderr, "    %s, but only if K and V are both %s\n", ggml_type_name(GGML_TYPE_BF16), ggml_type_name(GGML_TYPE_BF16));
#endif
#ifndef GGML_IQK_FA_ALL_QUANTS
            fprintf(stderr, "    To enable q4_0, q4_1, and iq4_nl KV cache types, recompile with -DGGML_IQK_FA_ALL_QUANTS=ON\n");
#endif
        }
        barrier(barrier_data);
        GGML_ABORT("Fatal error");
    }

    auto key_positions = pos_k ? (const int32_t *)pos_k->data : nullptr;
    if (n_swa > 0 && mask) {
        constexpr int kMinBatch = 256;
        int ntokens = std::max(kMinBatch, neq1 + kMinBatch - 2);
        int nblock  = (ntokens + n_swa + kMinBatch - 1)/kMinBatch;
        int first   = nek1 - nblock*kMinBatch;
        if (first > 0) {
            k = (const char *)k + int64_t(first)*stride_k;
            v = (const char *)v + int64_t(first)*stride_v;
            mask = (const uint16_t *)mask + first;
            if (key_positions) key_positions += first;
            nek1 -= first;
        }
    }

    // not for the GQA split-K path below: its chunk size depends on nek1,
    // and not where the per-chunk mask scan further below takes over
    if (neq1 > 1 && mask && nek1 > 256 && (neq1 >= 8 || nek2 == 1) &&
        !(shared_counter && nek1 >= 2048 && neq2*neq3*((neq1 + 63)/64) >= 4*nth)) {
        // skip the K/V rows that are masked out for all queries
        constexpr uint16_t h_inf = 0xfc00;
        const int max_keep = 3*nek1/4;
        int lo = nek1, hi = 0;
        auto scan_row = [&](int j) {
            auto row = (const uint16_t *)((const char *)mask + size_t(j)*stride_m);
            for (int i = 0; i < lo; ++i) if (row[i] != h_inf) { lo = i; break; }
            for (int i = nek1; i > hi; --i) if (row[i-1] != h_inf) { hi = i; break; }
        };
        scan_row(0);
        scan_row(neq1 - 1);
        for (int j = 1; j < neq1 - 1 && hi - lo <= max_keep; ++j) {
            scan_row(j);
        }
        if (lo < hi) {
            // keep the 256-cell grid of the cache, so the kernel picks the same K step and blocks
            lo &= ~255;
            hi = std::min(nek1, (hi + 255) & ~255);
            if (hi - lo <= max_keep) {
                k = (const char *)k + int64_t(lo)*stride_k;
                v = (const char *)v + int64_t(lo)*stride_v;
                mask = (const uint16_t *)mask + lo;
                if (key_positions) key_positions += lo;
                nek1 = hi - lo;
            }
        }
    }

    int rk2 = neq2/nek2;
    int rv2 = neq2/nev2;
    int rk3 = neq3/nek3;
    int rv3 = neq3/nev3;

    int first_k = 0, last_k = nek1;
    if (neq3 == 1 && rk2 > 1 && neq1 == 1 && (nek1 > 256 || rs) && mask) {
        // This is a quick hack for SWA models.
        // Given that the mask is the same for all layers, ideally we should determine the
        // cache bounds once, and reuse for the whole graph. But even with this simple hack
        // we get non-negligible performance gains for SWA models and long context.
        auto umask = (const uint16_t *)mask;
        for (; first_k < last_k; ++first_k) {
            if (umask[first_k] == 0) break;
        }
        if (first_k == last_k) {
            fprintf(stderr, "============================== %s: found empty attention mask: nek1 = %d, first_k = %d\n", __func__, nek1, first_k);
            GGML_ABORT("Fatal error");
        }
        for (; last_k > first_k; --last_k) {
            if (umask[last_k-1] == 0) break;
        }
        int non = 32*((last_k - first_k + 31)/32);
        first_k = std::max(0, last_k - non);
        last_k = std::min(first_k + non, nek1);
        //printf("nek1 = %d, first = %d, last = %d\n", nek1, first, last);
        if (last_k - first_k <= 3*nek1/4 && (last_k - first_k)%32 == 0) {
            //printf("Reducing from %d to %d\n", nek1, last_k - first_k);
            k = (const void *)((const char *)k + first_k*stride_k);
            v = (const void *)((const char *)v + first_k*stride_v);
            mask = (const void *)((const uint16_t *)mask + first_k);
            if (key_positions) key_positions += first_k;
            nek1 = last_k - first_k;
        }
    }

    auto bias_for = [&](int row, int head, int key, bool packed_heads) -> IQKRelBias {
        if (!rs) return {};
        auto data = (const char *)rs->data + row*rs->nb[2] + head*rs->nb[1];
        return {(const float *)data, (const float *)w->data, (const int32_t *)pos_q->data + row, key_positions + key,
                rs->nb[packed_heads ? 1 : 2]/sizeof(float), packed_heads ? 0 : 1, int(rs->ne[0]), uint32_t(w->ne[1] - 1)};
    };

    int int_type_k = int_type_k_in;
    auto work_buffer = work_buffer_in;
    const bool use_mt_gqa_split_k = iqk_fa_use_multi_token_gqa_split_k(rs != nullptr, neq1, neq2, neq3, rk2, rv2, nek1, nek2, nth);
    // The no-mask padding path needs row-addressable K.
    if (!use_mt_gqa_split_k && neq1 >= 8 && (mask || nek1%32 == 0)) {
        uint64_t row_size = 0;
        work_buffer = iqk_repack_k(int_type_k, Dk, nek1, nek2, nek3, stride_k, nbk2, nbk3, k, work_buffer_in, ith, nth, int_type_k, row_size);
        if (int_type_k != int_type_k_in) {
            stride_k = row_size;
            nbk2 = stride_k*nek1;
            nbk3 = nbk2*nek2;
            k = work_buffer_in;
            barrier(barrier_data);
        }
    }
    //uint64_t row_size = 0;
    //auto work_buffer = iqk_repack_k(int_type_k, Dk, nek1, nek2, nek3, stride_k, nbk2, nbk3, k, work_buffer_in, ith, nth, int_type_k, row_size);
    //if (int_type_k != int_type_k_in) {
    //    stride_k = row_size;
    //    nbk2 = stride_k*nek1;
    //    nbk3 = nbk2*nek2;
    //    k = work_buffer_in;
    //    barrier(barrier_data);
    //}

    // Getting confused all the time about where to load data from and store the results to
    // (especially when combining the results from the threads).
    // So, for now, making it work just for MLA (nek2 = 1).
    // I think it would also speed up things for GQA, but I'm leaving this for another day.
    if (neq3 == 1 && rk2 > 1 && neq1 == 1 && nth >= 1 && nek1/32 > 1 && nek2 == 1 && !(rs && sinks)) {
        int nstep_k = nek1/32;
        if (nstep_k >= 4*nth) {
            int nstep_k_per_thread = (nstep_k + nth - 1)/nth;
            int ith_mid = nth;
            int nstep_k_this_thread = nstep_k_per_thread;
            if (nstep_k_per_thread*nth > nstep_k) {
                ith_mid = nstep_k - nth*(nstep_k_per_thread - 1);
                if (ith >= ith_mid) --nstep_k_this_thread;
            }
            //if (ith == 0) fprintf(stderr, "nstep_k = %d, nstep_k_per_thread = %d, ith_mid = %d\n", nstep_k, nstep_k_per_thread, ith_mid);
            nstep_k_per_thread *= 32;
            nstep_k_this_thread *= 32;

            auto kv_offset = ith <= ith_mid ? ith*nstep_k_per_thread
                                           : ith_mid*nstep_k_per_thread + (ith - ith_mid)*nstep_k_this_thread;
            auto kth = (const char *)k + kv_offset*stride_k;
            auto vth = (const char *)v + kv_offset*stride_v;
            auto qth = (const char *)q;
            auto mth = mask ? (const char *)mask + kv_offset*sizeof(uint16_t) : nullptr; // we don't have ggml_half available here

            auto work = (char *)work_buffer;
            auto size_thread = (Dv + 16)*rk2*sizeof(float);
            auto result_buffer = work;
            auto work_this_thread = (float *)(result_buffer + ith*size_thread);
            auto rel_bias = bias_for(0, 0, kv_offset, true);
            if (!iqk_flash_attn_impl(int_type_k, int_type_v,
                     Dk, Dv, rk2, nstep_k_this_thread, nbq2, stride_k, stride_v, 0, Dv, //Dk*sizeof(uint16_t), Dv,
                     (const float *)qth, (const void *)kth, (const void *)vth, (const void *)mth, nullptr, 0,
                     scale, softcap,
                     work_this_thread, work_this_thread + (Dv+0)*rk2, work_this_thread + (Dv+1)*rk2,
                     &rel_bias)) return false;

            barrier(barrier_data);

            for (int j = ith; j < rk2; j += nth) {
                auto Racc = qkv + j*nb1/sizeof(float);
                float M = -INFINITY, S = 0;
                for (int jth = 0; jth < nth; ++jth) {
                    auto R = (const float *)(result_buffer + jth*size_thread);
                    auto Mj = R + Dv*rk2;
                    auto Sj = Mj + rk2;
                    R += j*Dv;
                    accumulate_qkv(Dv, M, S, Mj[j], Sj[j], Racc, R);
                }
                if (sinks) {
                    float s = ((const float *)sinks)[j];
                    if (s > M) {
                        float m = expf(M - s);
                        for (int i = 0; i < Dv; ++i) Racc[i] *= m;
                        S = S*m + 1;
                    } else {
                        S += expf(s - M);
                    }
                }
                float norm = S > 0 ? 1/S : 1;
                for (int i = 0; i < Dv; ++i) Racc[i] *= norm;
            }
            return true;
        }
        int gcd_k   = simple_gcd(nstep_k, nth);
        //if (ith == 0) printf("I'm here: neq1 = %d, neq2 = %d, nek1 = %d, nek2 = %d, nstep_k = %d, gcd_k = %d\n", neq1, neq2, nek1, nek2, nstep_k, gcd_k);
        if (gcd_k >= 1) {
            int nth_k = nth/gcd_k;
            int ith_k = ith%gcd_k;
            int ith_q = ith/gcd_k;
            int nq_per_thread = (rk2 + nth_k - 1)/nth_k;
            if (nq_per_thread > 1) {
                int ith_mid = nth_k;
                int nq_this_thread = nq_per_thread;
                if (nq_per_thread*nth_k > rk2) {
                    ith_mid = rk2 - nth_k*(nq_per_thread - 1);
                    if (ith_q >= ith_mid) --nq_this_thread;
                }
                int j_mid = ith_mid*nq_per_thread;
                auto work = (char *)work_buffer;
                auto size_thread = (Dv + 16)*nq_per_thread*sizeof(float);
                auto result_buffer = work;

                int kv_offset = ith_k*(nek1/gcd_k);
                auto kth = (const char *)k + kv_offset*stride_k;
                auto vth = (const char *)v + kv_offset*stride_v;
                int head = ith_q < ith_mid ? ith_q*nq_per_thread : ith_mid*nq_per_thread + (ith_q - ith_mid)*nq_this_thread;
                auto qth = (const char *)q + head*nbq2;
                auto mth = mask ? (const char *)mask + kv_offset*sizeof(uint16_t) : nullptr; // we don't have ggml_half available here

                // Each thread will produce a result of size Dv*nq_this_thread*sizeof(float)
                // In addition, we need M, S for the nq_this_thread rows the thread is processing
                // => (Dv + 2)*nq_per_thread*sizeof(float). We use (Dv + 16) instead to make sure threads are not
                // writing onto the same cache line.
                auto work_this_thread = (float *)(result_buffer + ith*size_thread);
                auto rel_bias = bias_for(0, head, kv_offset, true);
                if (!iqk_flash_attn_impl(int_type_k, int_type_v,
                            Dk, Dv, nq_this_thread, nek1/gcd_k, nbq2, stride_k, stride_v, 0, Dv, //Dk*sizeof(uint16_t), Dv,
                            (const float *)qth, (const void *)kth, (const void *)vth, (const void *)mth, nullptr, 0,
                            scale, softcap,
                            work_this_thread, work_this_thread + (Dv+0)*nq_this_thread, work_this_thread + (Dv+1)*nq_this_thread,
                            &rel_bias)) return false;

                barrier(barrier_data);

                // There are nek1/gcd_k contributions for each j that we need to sum up
                // Thread i computed k/v (i%gcd_k)*(nek1/gcd_k) for j (i/gcd_k)*(rk2/nth_k)...((i/gcd_k)+1)*(rk2/nth_k) and results at offset i*size_thread

                // TODO: simdify this
                // TODO: if nth > rk2, have threads process portions of the rows instead of entire rows as it is now
                for (int j = ith; j < rk2; j += nth) {
                    auto Racc = qkv + j*nb1/sizeof(float);
                    float M = -INFINITY, S = 0;
                    int jth_first, jj, nq_this_j;
                    if (j < j_mid) {
                        jth_first = j/nq_per_thread;
                        jj = j%nq_per_thread;
                        nq_this_j = nq_per_thread;
                    } else {
                        jth_first = ith_mid + (j - j_mid)/(nq_per_thread-1);
                        jj = (j - j_mid)%(nq_per_thread-1);
                        nq_this_j = nq_per_thread - 1;
                    }
                    jth_first *= gcd_k;
                    for (int jth = jth_first; jth < jth_first + gcd_k; ++jth) {
                        auto R = (const float *)(result_buffer + jth*size_thread);
                        auto Mj = R + Dv*nq_this_j;
                        auto Sj = Mj + nq_this_j;
                        R += jj*Dv;
                        accumulate_qkv(Dv, M, S, Mj[jj], Sj[jj], Racc, R);
                    }
                    if (sinks) {
                        float s = ((const float *)sinks)[j];
                        if (s > M) {
                            float m = expf(M - s);
                            for (int i = 0; i < Dv; ++i) Racc[i] *= m;
                            S = S*m + 1;
                        } else {
                            S += expf(s - M);
                        }
                    }
                    float norm = S > 0 ? 1/S : 1;
                    for (int i = 0; i < Dv; ++i) Racc[i] *= norm;
                }
                return true;
            }
        }
    }

    // GQA split-K for 2..16 query tokens (e.g. speculative decoding): same scheme as the
    // single-token path below, each chunk is processed for every query token.
    // Must match the multi-token branch of iqk_fa_work_buffer_size.
    if (use_mt_gqa_split_k) {
        const size_t result_size_tok = (Dv + 16)*rk2*sizeof(float);
        const size_t result_size     = result_size_tok*neq1;
        const int max_nk = iqk_fa_split_k_max_nk(ggml_row_size(ggml_type(int_type_k_in), Dk) + ggml_row_size(ggml_type(int_type_v), Dv));
        const int nk  = iqk_fa_split_k_chunk(nek1, nek2, nth, max_nk);
        int nkk = (nek1 + nk - 1)/nk;
        int nstep_k = nek2*nkk;
        for (int istep_k = ith; istep_k < nstep_k; istep_k += nth) {
            int ik02 = istep_k/nkk;
            int ik01 = nk*(istep_k - ik02*nkk);
            int this_nk = ik01 + nk <= nek1 ? nk : nek1 - ik01;
            if (this_nk <= 0) break;
            auto this_k = (const char *)k + ik01*stride_k + ik02*nbk2;
            auto this_v = (const char *)v + ik01*stride_v + ik02*nbv2;
            for (int iq1 = 0; iq1 < neq1; ++iq1) {
                auto this_result = (float *)((char *)work_buffer + istep_k*result_size + iq1*result_size_tok);
                auto this_q = (const float *)((const char *)q + iq1*stride_q + ik02*rk2*nbq2);
                auto this_m = mask ? (const char *)mask + size_t(iq1)*stride_m + ik01*sizeof(uint16_t) : nullptr;
                if (!iqk_flash_attn_impl(int_type_k, int_type_v,
                         Dk, Dv, rk2, this_nk, nbq2, stride_k, stride_v, 0, Dv,
                         this_q, (const void *)this_k, (const void *)this_v, (const void *)this_m, nullptr, 0,
                         scale, softcap, this_result, this_result + (Dv+0)*rk2, this_result + (Dv+1)*rk2)) return false;
            }
        }

        barrier(barrier_data);

        // combine the nkk partial results of every (token, head) row
        for (int row = ith; row < neq1*neq2; row += nth) {
            int iq1 = row/neq2;
            int iq2 = row - iq1*neq2;
            int ik02 = iq2/rk2;
            int il = iq2 - ik02*rk2;
            auto Racc = (float *)((char *)qkv + (size_t(iq2) + size_t(iq1)*ne1)*nb1);
            float M = -INFINITY, S = 0;
            for (int ikk = 0; ikk < nkk; ++ikk) {
                int istep_k = ik02*nkk + ikk;
                auto this_result = (const float *)((const char *)work_buffer + istep_k*result_size + iq1*result_size_tok);
                const float * R  = this_result + il*Dv;
                const float * Mj = this_result + Dv*rk2;
                const float * Sj = Mj + rk2;
                accumulate_qkv(Dv, M, S, Mj[il], Sj[il], Racc, R);
            }
            if (sinks) {
                float s = ((const float *)sinks)[iq2];
                if (s > M) {
                    float m = expf(M - s);
                    for (int i = 0; i < Dv; ++i) Racc[i] *= m;
                    S = S*m + 1;
                } else {
                    S += expf(s - M);
                }
            }
            float norm = S > 0 ? 1/S : 1;
            for (int i = 0; i < Dv; ++i) Racc[i] *= norm;
        }
        return true;
    }

                                                                       // not sure why I wanted this to be true
                                                                       // but it does not seem useful
    if (neq3 == 1 && rk2 > 1 && rk2 == rv2 && neq1 == 1 && nth >= 1) { // && nek2*nek1 >= 32*nth) {
        auto result_size = (Dv + 16)*rk2*sizeof(float);
        const int nk  = iqk_fa_split_k_chunk(nek1, nek2, nth);
        int nkk = (nek1 + nk - 1)/nk;
        int nstep_k = nek2*nkk;
        //if (ith == 0) {
        //    static int last_nek1 = 0;
        //    if (last_nek1 != nek1) {
        //        printf("rk2 = %d, nek1 = %d, nek2 = %d, nk = %d, nkk = %d, nstep_k = %d\n", (int)rk2, (int)nek1, (int)nek2, nk, nkk, nstep_k);
        //        last_nek1 = nek1;
        //    }
        //}
        for (int istep_k = ith; istep_k < nstep_k; istep_k += nth) {
            int ik02 = istep_k/nkk;
            int ik01 = nk*(istep_k - ik02*nkk);
            int this_nk = ik01 + nk <= nek1 ? nk : nek1 - ik01;
            if (this_nk <= 0) break;
            auto this_result = (float *)((char *)work_buffer + istep_k*result_size);
            auto this_q = (const float *)((const char *)q + ik02*rk2*nbq2);
            auto this_k = (const char *)k + ik01*stride_k + ik02*nbk2;
            auto this_v = (const char *)v + ik01*stride_v + ik02*nbv2;
            auto this_m = mask ? (const char *)mask + ik01*sizeof(uint16_t) : nullptr; // we don't have ggml_half available here
            auto rel_bias = bias_for(0, ik02*rk2, ik01, true);
            if (!iqk_flash_attn_impl(int_type_k, int_type_v,
                     Dk, Dv, rk2, this_nk, nbq2, stride_k, stride_v, 0, Dv,
                     this_q, (const void *)this_k, (const void *)this_v, (const void *)this_m, nullptr, 0,
                     scale, softcap, this_result, this_result + (Dv+0)*rk2, this_result + (Dv+1)*rk2,
                     &rel_bias)) return false;
        }

        barrier(barrier_data);

        // We have nkk results for each head
        for (int iq2 = ith; iq2 < neq2; iq2 += nth) {
            // ik02*rk2 + il = iq2 (il = 0...rk2-1) => ik02 = iq2/rk2, il = iq2%rk2;
            int ik02 = iq2/rk2;
            int il = iq2 - ik02*rk2;
            auto Racc = qkv + iq2*nb1/sizeof(float);
            //std::memset(Racc, 0, Dv*sizeof(float));
            float M = -INFINITY, S = 0;
            for (int ikk = 0; ikk < nkk; ++ikk) {
                int istep_k = ik02*nkk + ikk;
                auto this_result = (float *)((char *)work_buffer + istep_k*result_size);
                const float * R  = this_result + il*Dv;
                const float * Mj = this_result + Dv*rk2;
                const float * Sj = Mj + rk2;
                accumulate_qkv(Dv, M, S, Mj[il], Sj[il], Racc, R);
            }
            if (sinks) {
                float s = ((const float *)sinks)[iq2];
                if (s > M) {
                    float m = expf(M - s);
                    for (int i = 0; i < Dv; ++i) Racc[i] *= m;
                    S = S*m + 1;
                } else {
                    S += expf(s - M);
                }
            }
            float norm = S > 0 ? 1/S : 1;
            for (int i = 0; i < Dv; ++i) Racc[i] *= norm;
        }
        return true;
    }

    if (int nchunk = neq2*neq3*((neq1 + 63)/64); nchunk >= 4*nth && shared_counter && nek1 >= 2048) {
        int neq1_64 = (neq1 + 63)/64;
        auto the_counter = static_cast<std::atomic<int>*>(shared_counter);
        if (ith == 0) {
            the_counter->store(nth);
        }
        barrier(barrier_data);
        auto scan_row = [mask, stride_m, nek1](int j, int & lo, int & hi) {
            constexpr uint16_t h_inf = 0xfc00;
            auto row = (const uint16_t *)((const char *)mask + size_t(j)*stride_m);
            for (int i = 0; i < lo; ++i) if (row[i] != h_inf) { lo = i; break; }
            int last = std::max(lo, hi);
            for (int i = nek1; i > last; --i) if (row[i-1] != h_inf) { hi = i; break; }
        };
        int ichunk = ith;
        while (ichunk < nchunk) {
            int iq3 = ichunk/(neq2*neq1_64);
            int iq2 = (ichunk - iq3*neq2*neq1_64)/neq1_64;
            int iq1_first = 64*(ichunk - iq3*neq2*neq1_64 - iq2*neq1_64);
            int iq1_last  = std::min(iq1_first + 64, neq1);
            if (iq1_first < iq1_last) {
                int lo = nek1, hi = 0;
                scan_row(iq1_first,   lo, hi);
                scan_row(iq1_last-1,  lo, hi);
                for (int j = iq1_first+1; j < iq1_last-1; ++j) scan_row(j, lo, hi);
                lo &= ~31;
                hi = std::min(nek1, (hi + 31) & ~31);
                auto rel_bias = bias_for(iq1_first, iq2, 0, false);
                auto M = mask ? (const void *)((const char *)mask + size_t(iq1_first)*stride_m + lo*sizeof(uint16_t)) : nullptr;
                auto sinksf = sinks ? (const float *)sinks + iq2 : nullptr;
                if (!iqk_flash_attn_impl(int_type_k, int_type_v,
                            Dk, Dv, iq1_last - iq1_first, hi - lo, stride_q, stride_k, stride_v, stride_m, ne1*nb1/sizeof(float),
                            (const float *)((const char *)q + iq2*nbq2 + iq3*nbq3 + iq1_first*stride_q),
                            (const void  *)((const char *)k + iq2/rk2*nbk2 + iq3/rk3*nbk3 + lo*stride_k),
                            (const void  *)((const char *)v + iq2/rv2*nbv2 + iq3/rv3*nbv3 + lo*stride_v),
                            M, sinksf, 0,
                            scale, softcap,
                            (float *)((char *)qkv + (iq3*ne2*ne1 + iq2 + iq1_first*ne1)*nb1), nullptr, nullptr,
                            &rel_bias)) return false;
            }
            ichunk = the_counter->fetch_add(1, std::memory_order_relaxed);
        }
        return true;
    }

    // I keep changing my mind what is the best strategy to split the threads when processing
    // multiple heads. This is my current thinking, the commented out code below was the previous.
    int ntg = nth/simple_gcd(neq2*neq3, nth);
    int neq1g = (neq1 + ntg - 1)/ntg;
    //int64_t work_per_slice = D*nek1*neq1;
    //int ntg = 1;
    //
    // When neq1 is large, it is better to have more than one thread process one (iq2,iq3) matrix
    // But we also want each thread to process the same amount of rows, so neq1 must be a multiple of
    // the number of threads processing the (iq2, iq3) matrix.
    //
    //if (neq1 >= 8*nth) {
    //    if      (nth%8 == 0 && neq1%8 == 0 && work_per_slice >= (1 << 23)) ntg = 8;
    //    else if (nth%4 == 0 && neq1%4 == 0 && work_per_slice >= (1 << 21)) ntg = 4;
    //    else if (nth%2 == 0 && neq1%2 == 0 && work_per_slice >= (1 << 19)) ntg = 2;
    //}
    int counter = 0;
    for (int64_t iq3 = 0; iq3 < neq3; iq3++) {
        for (int64_t iq2 = 0; iq2 < neq2; iq2++) {
            auto sinksf = sinks ? (const float *)sinks + iq2 : nullptr;
            if (counter++ % (nth/ntg) == ith/ntg) {
                int iq1 = (ith%ntg)*neq1g;
                int this_neq1 = std::min(neq1g, neq1-iq1);
                if (this_neq1 > 0) {
                    auto rel_bias = bias_for(iq1, iq2, 0, false);
                    if (!iqk_flash_attn_impl(int_type_k, int_type_v,
                                Dk, Dv, this_neq1, nek1, stride_q, stride_k, stride_v, stride_m, ne1*nb1/sizeof(float),
                                (const float *)((const char *)q + iq2*nbq2 + iq3*nbq3 + iq1*stride_q),
                                (const void  *)((const char *)k + iq2/rk2*nbk2 + iq3/rk3*nbk3),
                                (const void  *)((const char *)v + iq2/rv2*nbv2 + iq3/rv3*nbv3),
                                mask ? (const void  *)((const char *)mask + size_t(iq1)*stride_m) : nullptr, sinksf, 0,
                                scale, softcap,
                                (float *)((char *)qkv + (iq3*ne2*ne1 + iq2 + iq1*ne1)*nb1), nullptr, nullptr,
                                &rel_bias)) return false;
                }
            }
        }
    }

    return true;
}

#else

bool iqk_flash_attn_noalibi([[maybe_unused]] int type_q, [[maybe_unused]] int type_mask, [[maybe_unused]] float max_bias,
                            [[maybe_unused]] int neq3, [[maybe_unused]] int neq2, [[maybe_unused]] long nbq3, [[maybe_unused]] long nbq2,
                            [[maybe_unused]] int nek3, [[maybe_unused]] int nek2, [[maybe_unused]] long nbk3, [[maybe_unused]] long nbk2,
                            [[maybe_unused]] int nev3, [[maybe_unused]] int nev2, [[maybe_unused]] long nbv3, [[maybe_unused]] long nbv2,
                            [[maybe_unused]] int ne2,  [[maybe_unused]] int ne1,  [[maybe_unused]] long nb1,
                            [[maybe_unused]] int type_k,             // type of k
                            [[maybe_unused]] int type_v,             // type of v
                            [[maybe_unused]] int Dk,                 // K head size
                            [[maybe_unused]] int Dv,                 // V head size
                            [[maybe_unused]] int nq,                 // number of columns in q
                            [[maybe_unused]] int nk,                 // number of rows in k
                            [[maybe_unused]] int stride_q,           // distance between q columns in bytes
                            [[maybe_unused]] int stride_k,           // distance between k rows in bytes
                            [[maybe_unused]] int stride_v,           // distance between v rows in bytes
                            [[maybe_unused]] int stride_m,           // distance between mask rows (in bytes
                            [[maybe_unused]] const void  * q,        // q matrix.
                            [[maybe_unused]] const void  * k,        // k matrix. Assumed to be fp16, nq x nk elements
                            [[maybe_unused]] const void  * v,        // v matrix. Assumed to be fp16, nq x nk elements
                            [[maybe_unused]] const void  * mask,     // mask. If not null, assumed to be fp16. nq x nk elements
                            [[maybe_unused]] float         scale,    // scale applied before softmax
                            [[maybe_unused]] float         softcap,  // if > 0, a "soft-cap" operation is applied before softmax
                            [[maybe_unused]] float       * qkv,      // v*softmax(scale*(k*q))
                            [[maybe_unused]] void * work_buffer, [[maybe_unused]] barrier_t barrier, [[maybe_unused]] void * barrier_data,
                            [[maybe_unused]] int ith, [[maybe_unused]] int nth, [[maybe_unused]] int n_swa, [[maybe_unused]] const ggml_tensor * dst,
                            [[maybe_unused]] void * shared_counter) {
    return false;
}

#endif

