// -*- mode:c++;indent-tabs-mode:nil;c-basic-offset:4;coding:utf-8 -*-
// vi: set et ft=cpp fenc=utf-8 :vi
//
//
// Copyright (C) 2024 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//

#include "iqk_config.h"

#if defined IQK_IMPLEMENT

#include <cstring>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <vector>
#include <new>
#include <algorithm>
#include <numeric>

#include "ggml-impl.h"
#include "ggml-quants.h"
#include "iqk_mul_mat.h"
#include "iqk_quantize.h"
#include "iqk_flash_impl.h"
#include "iqk_gemm_floats.h"
#include "iqk_gemm_kquants.h"
#include "iqk_gemm_ktquants.h"
#include "iqk_gemm_nt.h"
#include "iqk_gemm_iquants.h"
#include "iqk_gemm_iqk_quants.h"
#include "iqk_gemm_1bit.h"
#include "iqk_gemm_legacy_quants.h"
#include "iqk_utils.h"

#define GGML_COMMON_IMPL_C
#include "ggml-common.h"

// clang-format off

// This matrix - vector and matrix - matrix multiplication implementation
// for k-quants, i-quants, and legacy quants, makes prompt processing
// 150-350% faster (depending on quantization type) compared to mainline llama.cpp.
// It is AVX2 and ARM_NEON only for now.
// There are also implementations for fp16/32 x fp16/32 matrix multiplications
// on AVX2 and fp16 x fp16 on ARM_NEON.
//
// Main idea is that unpacking the quants and the block scales to
// be ready for dot products with the corresponding Q8_X quants
// takes time. Hence, if we are performing a QX x Q8_X matrix-matrix
// multiplication (as needed for prompt processing), we can get
// a significant speedup by reusing the unpacked QX quants and scales
// for multiplication with several Q8_X columns.
//
// For fp16/fp32 matri multiplications tiling is used to improve
// performance.

namespace {

struct MulMat {
    std::array<mul_mat_t, IQK_MAX_NY> funcs = {};
    mul_mat_t func16 = nullptr;
    inline void mul_mat_NxM(int n, const void * vx, size_t bx, DataInfo& info, int nrc_x, int nrc_y) {
#ifdef __aarch64__
        constexpr int k_x_step = 64; //8192; // Tiling does not seem to help on my M2 Max (but difference to tiling is small)
#else
        constexpr int k_x_step = 64; // This works best on my Ryzen-7950X (but differences to other tile size are small)
#endif
        if (func16 && nrc_y >= 16) {
            int n_step = (nrc_y - info.cur_y)/16;
            for (int ix = 0; ix < nrc_x; ix += k_x_step) {
                auto this_info = info;
                this_info.s += ix;
                this_info.row0 += ix;
                int this_nrc_x = ix + k_x_step <= nrc_x ? k_x_step : nrc_x - ix;
                for (int iy = 0; iy < n_step; ++iy) {
                    func16(n, (const void *)((const char *)vx + ix*bx), bx, this_info, this_nrc_x);
                    this_info.cur_y += 16;
                }
            }
            info.cur_y += 16 * n_step;
            if (info.cur_y == nrc_y) return;
        }
        int ny = funcs.size();
        while (!funcs[ny-1] && ny > 0) --ny;
        int n_left = nrc_y - info.cur_y;
        int n_step = n_left/ny;
        if (n_step > 0) {
            if (n_step*ny != n_left) {
                ++n_step;
                int ny1 = n_left/n_step;
                int ny2 = ny1 + 1;
                int my1 = n_step*ny2 - n_left;
                int my2 = n_step - my1;
                for (int ix = 0; ix < nrc_x; ix += k_x_step) {
                    auto this_info = info;
                    this_info.s += ix;
                    this_info.row0 += ix;
                    int this_nrc_x = ix + k_x_step <= nrc_x ? k_x_step : nrc_x - ix;
                    for (int iy = 0; iy < my1; ++iy) {
                        funcs[ny1-1](n, (const void *)((const char *)vx + ix*bx), bx, this_info, this_nrc_x);
                        this_info.cur_y += ny1;
                    }
                    for (int iy = 0; iy < my2; ++iy) {
                        funcs[ny2-1](n, (const void *)((const char *)vx + ix*bx), bx, this_info, this_nrc_x);
                        this_info.cur_y += ny2;
                    }
                }
                info.cur_y += n_left;
            }
            else {
                for (int ix = 0; ix < nrc_x; ix += k_x_step) {
                    auto this_info = info;
                    this_info.s += ix;
                    this_info.row0 += ix;
                    int this_nrc_x = ix + k_x_step <= nrc_x ? k_x_step : nrc_x - ix;
                    for (int iy = 0; iy < n_step; ++iy) {
                        funcs[ny-1](n, (const void *)((const char *)vx + ix*bx), bx, this_info, this_nrc_x);
                        this_info.cur_y += ny;
                    }
                }
                info.cur_y += ny * n_step;
            }
        }
        n_left = nrc_y - info.cur_y;
        if (n_left > 0) {
            funcs[n_left-1](n, vx, bx, info, nrc_x);
        }
    }
    inline static void gelu(int n, const float * src, float * dst);
    inline static void relu(int n, const float * src, float * dst);
    inline static void silu(int n, const float * src, float * dst);
    inline static void situ(int n, const float * src, float * dst, float beta);
    inline static void situ_up(int n, const float * src, float * dst, float beta);
    inline static void swiglu_oai(int n, const float * src, float * dst);
    inline static void clamp_oai(int n, float *x);
    inline static void activate(ggml_unary_op op, int n, const float * src, float * dst) {
        if      (op == GGML_UNARY_OP_GELU) gelu(n, src, dst);
        else if (op == GGML_UNARY_OP_RELU) relu(n, src, dst);
        else if (op == GGML_UNARY_OP_SILU) silu(n, src, dst);
        else if (op == GGML_UNARY_OP_SWIGLU_OAI) swiglu_oai(n, src, dst);
        else GGML_ABORT("fatal error");
    }
    inline void mul_mat_up_gate_NxM(int n, const void * vx_up, const void * vx_gate, size_t bx,
            const float * up_b, const float * gate_b,
            DataInfo& info, int nrc_x, int nrc_y, int unary_op, float limit,
            float situ_beta, float situ_beta_linear,
            const iqk_exact_cols * aec_up = nullptr, const iqk_exact_cols * aec_gate = nullptr, int row_base = 0) {
#ifdef __aarch64__
        constexpr int k_x_step = 64; //8192; // Tiling does not seem to help on my M2 Max (but difference to tiling is small)
#else
        constexpr int k_x_step = 64; // This works best on my Ryzen-7950X (but differences to other tile size are small)
#endif
        auto op = ggml_unary_op(unary_op);
        float tmp[k_x_step*16];
        auto with_aec = [row_base] (const DataInfo & info, const iqk_exact_cols * aec, int ix) {
            DataInfo r = info; if (aec) { r.aec = aec; r.row0 = row_base + ix; } return r;
        };
        auto process = [&tmp, &with_aec, n, op, vx_gate, vx_up, gate_b, up_b, bx, xstep = k_x_step, limit, situ_beta, situ_beta_linear, aec_up, aec_gate] (mul_mat_t func, const DataInfo& this_info, int ix, int this_nrc_x, int ny) {
            func(n, (const void *)((const char *)vx_gate + ix*bx), bx, with_aec(this_info, aec_gate, ix), this_nrc_x);
            for (int ky = 0; ky < ny; ++ky) {
                if (gate_b) {
                    auto b = gate_b + ix;
                    auto x = this_info.dst_row(ky);
                    for (int j = 0; j < this_nrc_x; ++j) x[j] += b[j];
                }
                if (op == GGML_UNARY_OP_SITU_GLU) {
                    situ(this_nrc_x, this_info.dst_row(ky), tmp + ky*xstep, situ_beta);
                } else {
                    activate(op, this_nrc_x, this_info.dst_row(ky), tmp + ky*xstep);
                }
                if (op != GGML_UNARY_OP_SITU_GLU && limit > 1e-6f) {
                    for (int j = 0; j < this_nrc_x; ++j) tmp[ky*xstep + j] = std::min(tmp[ky*xstep + j], limit);
                }
            }
            func(n, (const void *)((const char *)vx_up + ix*bx), bx, with_aec(this_info, aec_up, ix), this_nrc_x);
            for (int ky = 0; ky < ny; ++ky) {
                auto result = this_info.dst_row(ky);
                if (up_b) {
                    auto b = up_b + ix;
                    for (int j = 0; j < this_nrc_x; ++j) result[j] += b[j];
                }
                if (op == GGML_UNARY_OP_SITU_GLU) {
                    if (situ_beta_linear > 0.0f) {
                        situ_up(this_nrc_x, result, result, situ_beta_linear);
                    }
                } else if (op == GGML_UNARY_OP_SWIGLU_OAI) {
                    clamp_oai(this_nrc_x, result);
                } else if (limit > 1e-6f) {
                    for (int j = 0; j < this_nrc_x; ++j) result[j] = std::max(-limit, std::min(limit, result[j]));
                }
                for (int j = 0; j < this_nrc_x; ++j) result[j] *= tmp[ky*xstep + j];
            }
        };
        if (func16 && nrc_y >= 16) {
            int n_step = (nrc_y - info.cur_y)/16;
            for (int ix = 0; ix < nrc_x; ix += k_x_step) {
                auto this_info = info;
                this_info.s += ix;
                int this_nrc_x = ix + k_x_step <= nrc_x ? k_x_step : nrc_x - ix;
                for (int iy = 0; iy < n_step; ++iy) {
                    process(func16, this_info, ix, this_nrc_x, 16);
                    this_info.cur_y += 16;
                }
            }
            info.cur_y += 16 * n_step;
            if (info.cur_y == nrc_y) return;
        }
        int ny = funcs.size();
        while (!funcs[ny-1] && ny > 0) --ny;
        int n_left = nrc_y - info.cur_y;
        int n_step = n_left/ny;
        if (n_step > 0) {
            if (n_step*ny != n_left) {
                ++n_step;
                int ny1 = n_left/n_step;
                int ny2 = ny1 + 1;
                int my1 = n_step*ny2 - n_left;
                int my2 = n_step - my1;
                for (int ix = 0; ix < nrc_x; ix += k_x_step) {
                    auto this_info = info;
                    this_info.s += ix;
                    int this_nrc_x = ix + k_x_step <= nrc_x ? k_x_step : nrc_x - ix;
                    for (int iy = 0; iy < my1; ++iy) {
                        process(funcs[ny1-1], this_info, ix, this_nrc_x, ny1);
                        this_info.cur_y += ny1;
                    }
                    for (int iy = 0; iy < my2; ++iy) {
                        process(funcs[ny2-1], this_info, ix, this_nrc_x, ny2);
                        this_info.cur_y += ny2;
                    }
                }
                info.cur_y += n_left;
            }
            else {
                for (int ix = 0; ix < nrc_x; ix += k_x_step) {
                    auto this_info = info;
                    this_info.s += ix;
                    int this_nrc_x = ix + k_x_step <= nrc_x ? k_x_step : nrc_x - ix;
                    for (int iy = 0; iy < n_step; ++iy) {
                        process(funcs[ny-1], this_info, ix, this_nrc_x, ny);
                        this_info.cur_y += ny;
                    }
                }
                info.cur_y += ny * n_step;
            }
        }
        n_left = nrc_y - info.cur_y;
        if (n_left > 0) {
            for (int ix = 0; ix < nrc_x; ix += k_x_step) {
                auto this_info = info;
                this_info.s += ix;
                int this_nrc_x = ix + k_x_step <= nrc_x ? k_x_step : nrc_x - ix;
                process(funcs[n_left-1], this_info, ix, this_nrc_x, n_left);
            }
        }
    }
    static bool prepare(int typeA, int typeB, int ne00, MulMat& mm, int Ny);
    static inline ggml_type is_dequant_better(ggml_type type, int nrc_y) {
        if (type == GGML_TYPE_F8_E4M3_KS) return nrc_y >= 32 ? GGML_TYPE_BF16 : type;
#if defined __AVX2__ && !defined __AVX512F__
        if (type == GGML_TYPE_F8_E4M3_B128) return nrc_y >= 32 ? GGML_TYPE_F32 : type;
#endif
#ifdef __AVX2__
#ifdef HAVE_FANCY_SIMD
        auto q8_k_type = GGML_TYPE_Q8_K_R16;
        constexpr int k_min_nrc_y = 16;
#else
        auto q8_k_type = GGML_TYPE_Q8_K_R8;
        constexpr int k_min_nrc_y = 32;
#endif
        switch (type) {
            case GGML_TYPE_IQ2_XXS: return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_IQ2_XXS_R4: return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_IQ2_XS : return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_IQ2_XS_R4: return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_IQ2_S  : return nrc_y >= 16 ? q8_k_type : type;
            case GGML_TYPE_IQ2_S_R4: return nrc_y >= 16 ? q8_k_type : type;
            case GGML_TYPE_IQ3_XXS: return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_IQ3_XXS_R4: return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_IQ4_XS : return nrc_y >= k_min_nrc_y ? q8_k_type : type;
            case GGML_TYPE_IQ4_XS_R8: return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_IQ3_S  : return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_IQ3_S_R4: return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_IQ1_S  : return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_IQ1_M  : return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_Q2_K   : return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_Q2_K_R4: return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_Q3_K   : return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_Q3_K_R4: return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_Q4_K   : return nrc_y >= 32 ? GGML_TYPE_Q8_1    : type;
            case GGML_TYPE_Q4_K_R4: return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_Q5_K   : return nrc_y >= 32 ? GGML_TYPE_Q8_1    : type;
            case GGML_TYPE_Q5_K_R4: return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_Q6_K   : return nrc_y >= 64 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_Q6_K_R4: return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_IQ2_KS : return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_IQ2_K  : return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_IQ2_K_R4: return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_IQ2_KL : return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_IQ3_KS : return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_IQ3_K  : return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_IQ3_K_R4: return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_IQ4_KS : return nrc_y >= k_min_nrc_y ? q8_k_type : type;
            case GGML_TYPE_IQ4_KS_R4: return nrc_y >= 32 ? q8_k_type : type;
#ifdef HAVE_FANCY_SIMD
            case GGML_TYPE_IQ4_KS_R16: return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_IQ5_KS_R16: return nrc_y >= 32 ? q8_k_type : type;
#endif
#ifdef __AVX512F__
            case GGML_TYPE_BF16   : return nrc_y >= 32 ? GGML_TYPE_BF16_R16 : type;
#endif
            case GGML_TYPE_IQ4_NT : return nrc_y >= k_min_nrc_y ? GGML_TYPE_Q8_K128_R16 : type;
            case GGML_TYPE_IQ3_NT : return nrc_y >= k_min_nrc_y ? GGML_TYPE_Q8_K128_R16 : type;
            case GGML_TYPE_IQ4_KSS: return nrc_y >= k_min_nrc_y ? q8_k_type : type;
            case GGML_TYPE_IQ4_K  : return nrc_y >= k_min_nrc_y ? q8_k_type : type;
            case GGML_TYPE_IQ4_K_R4: return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_IQ5_KS : return nrc_y >= k_min_nrc_y ? q8_k_type : type;
            case GGML_TYPE_IQ5_KS_R4: return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_IQ5_K  : return nrc_y >= k_min_nrc_y ? q8_k_type : type;
            case GGML_TYPE_IQ5_K_R4: return nrc_y >= 32 ? q8_k_type : type;
            case GGML_TYPE_IQ6_K  : return nrc_y >= k_min_nrc_y ? q8_k_type : type;
            case GGML_TYPE_Q4_1   : return nrc_y >= 32 ? GGML_TYPE_Q8_1    : type;
            case GGML_TYPE_Q5_1   : return nrc_y >= 32 ? GGML_TYPE_Q8_1    : type;
#ifdef HAVE_FANCY_SIMD
            case GGML_TYPE_Q4_0   : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R16 : type;
            case GGML_TYPE_Q4_0_R8 : return nrc_y >= 128 ? GGML_TYPE_Q8_0_R16 : type;
            case GGML_TYPE_MXFP4_R8: return nrc_y >= 128 ? GGML_TYPE_Q8_0_R16 : type;
            case GGML_TYPE_IQ4_NL_R4: return nrc_y >= 32 ? GGML_TYPE_Q8_0_R16 : type;
            case GGML_TYPE_Q5_0_R4: return nrc_y >= 32 ? GGML_TYPE_Q8_0_R16 : type;
            case GGML_TYPE_Q6_0_R4: return nrc_y >= 32 ? GGML_TYPE_Q8_0_R16 : type;
            case GGML_TYPE_Q5_0   : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R16 : type;
            case GGML_TYPE_Q6_0   : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R16 : type;
            case GGML_TYPE_IQ4_NL : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R16 : type;
            case GGML_TYPE_MXFP4  : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R16 : type;
            case GGML_TYPE_NVFP4_KS: return nrc_y >= 32 ? GGML_TYPE_Q8_0_R16 : type;
#else
            case GGML_TYPE_Q4_0   : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_IQ4_NL_R4: return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_Q5_0_R4: return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_Q6_0_R4: return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_Q5_0   : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_Q6_0   : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_IQ4_NL : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            //case GGML_TYPE_MXFP4  : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_MXFP4  : return nrc_y >= 32 ? GGML_TYPE_Q8_1    : type;
            case GGML_TYPE_NVFP4_KS: return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
#endif
#ifdef HAVE_FANCY_SIMD
            case GGML_TYPE_Q8_0   : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R16 : type;
            case GGML_TYPE_Q8_0_R8: return nrc_y >= 32 ? GGML_TYPE_Q8_0_R16 : type;
#else
            case GGML_TYPE_Q8_0   : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_Q2_0   : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
#endif
#ifdef HAVE_FANCY_SIMD
            case GGML_TYPE_IQ1_KT : return nrc_y >= 16 ? q8_k_type : type;
            case GGML_TYPE_IQ2_KT : return nrc_y >= 16 ? q8_k_type : type;
            case GGML_TYPE_IQ3_KT : return nrc_y >= 16 ? q8_k_type : type;
            case GGML_TYPE_IQ4_KT : return nrc_y >= 16 ? q8_k_type : type;
#else
            case GGML_TYPE_IQ1_KT : return nrc_y >= 16 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_IQ2_KT : return nrc_y >= 16 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_IQ3_KT : return nrc_y >= 16 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_IQ4_KT : return nrc_y >= 24 ? GGML_TYPE_Q8_0_R8 : type;
#endif
            case GGML_TYPE_TQ2_T  : return nrc_y >= 16 ? GGML_TYPE_Q8_0_R8 : type;
            default: break;
        }
#else
        switch (type) {
            case GGML_TYPE_Q2_K   : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_Q3_K   : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_Q4_K   : return nrc_y >= 32 ? GGML_TYPE_Q8_1    : type;
            case GGML_TYPE_Q5_K   : return nrc_y >= 32 ? GGML_TYPE_Q8_1    : type;
            case GGML_TYPE_Q6_K   : return nrc_y >= 64 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_IQ1_S  : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ1_M  : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ2_XXS: return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ2_XS : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ2_S  : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ3_XXS: return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ3_S  : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ4_XS : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_Q4_0   : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_Q4_1   : return nrc_y >= 32 ? GGML_TYPE_Q8_1    : type;
            case GGML_TYPE_Q5_0   : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_Q5_1   : return nrc_y >= 32 ? GGML_TYPE_Q8_1    : type;
            case GGML_TYPE_Q6_0   : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_Q8_0   : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_IQ4_NL : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_MXFP4  : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_MXFP4_R8: return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_NVFP4_KS: return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_IQ1_KT : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_IQ2_KT : return nrc_y >= 16 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_IQ3_KT : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_IQ4_KT : return nrc_y >= 32 ? GGML_TYPE_Q8_0_R8 : type;
            case GGML_TYPE_IQ2_KS : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ2_KL : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ3_KS : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ4_KSS: return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ4_KS : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ5_KS : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ2_K  : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ3_K  : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ4_K  : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ5_K  : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            case GGML_TYPE_IQ6_K  : return nrc_y >= 32 ? GGML_TYPE_Q8_K_R8 : type;
            default: break;
        }
#endif
        return type;
    }
    static inline int num_rows([[maybe_unused]] ggml_type type) {
#ifdef HAVE_FANCY_SIMD
        switch (type) {
            case GGML_TYPE_Q2_K_R4:
            case GGML_TYPE_Q3_K_R4:
            case GGML_TYPE_Q6_K_R4:
            case GGML_TYPE_IQ2_K_R4:
            case GGML_TYPE_IQ3_K_R4:
            case GGML_TYPE_IQ4_K_R4:
            case GGML_TYPE_IQ5_K_R4:
            case GGML_TYPE_IQ4_KS_R4:
            case GGML_TYPE_IQ5_KS_R4:
            case GGML_TYPE_IQ2_XXS_R4:
            case GGML_TYPE_IQ2_XS_R4:
            case GGML_TYPE_IQ2_S_R4:
            case GGML_TYPE_IQ3_XXS_R4:
            case GGML_TYPE_IQ1_S_R4:
            case GGML_TYPE_IQ1_M_R4:
            case GGML_TYPE_IQ3_S_R4: return 4;
            case GGML_TYPE_IQ4_NL_R4:
            case GGML_TYPE_Q5_0_R4:
            case GGML_TYPE_Q6_0_R4:
            case GGML_TYPE_IQ2_BN_R4:
            case GGML_TYPE_IQ4_XS_R8:
            case GGML_TYPE_Q4_K_R4:
            case GGML_TYPE_Q5_K_R4:
            case GGML_TYPE_Q8_KV:
            case GGML_TYPE_Q8_KV_R8:
            case GGML_TYPE_Q8_K_R8:
            case GGML_TYPE_Q2_0_R8: return 8;
            case GGML_TYPE_Q4_0_R8:
            case GGML_TYPE_Q8_0_R8:
            case GGML_TYPE_Q8_1:
            case GGML_TYPE_Q8_0_R16:
            case GGML_TYPE_Q8_K_R16:
            case GGML_TYPE_Q8_K128_R16:
            case GGML_TYPE_MXFP4_R8:
            case GGML_TYPE_IQ4_KS_R16:
            case GGML_TYPE_IQ5_KS_R16:
            case GGML_TYPE_IQ3_KS_R16:
            case GGML_TYPE_Q1_0_G128_R8:
            case GGML_TYPE_PQ2_0_R8:
            case GGML_TYPE_PTQ1_0_R8:
            case GGML_TYPE_BF16_R16: return 16;
            default: return 1;
        }
#else
        switch (type) {
            case GGML_TYPE_Q2_K_R4:
            case GGML_TYPE_Q3_K_R4:
            case GGML_TYPE_Q4_K_R4:
            case GGML_TYPE_Q5_K_R4:
            case GGML_TYPE_Q6_K_R4:
            case GGML_TYPE_Q5_0_R4:
            case GGML_TYPE_Q6_0_R4:
            case GGML_TYPE_IQ4_NL_R4:
            case GGML_TYPE_IQ2_K_R4:
            case GGML_TYPE_IQ3_K_R4:
            case GGML_TYPE_IQ4_K_R4:
            case GGML_TYPE_IQ5_K_R4:
            case GGML_TYPE_IQ4_KS_R4:
            case GGML_TYPE_IQ5_KS_R4:
            case GGML_TYPE_IQ2_XXS_R4:
            case GGML_TYPE_IQ2_XS_R4:
            case GGML_TYPE_IQ2_S_R4:
            case GGML_TYPE_IQ3_XXS_R4:
            case GGML_TYPE_IQ3_S_R4:
            case GGML_TYPE_IQ1_S_R4:
            case GGML_TYPE_IQ1_M_R4:
            case GGML_TYPE_IQ2_BN_R4: return 4;
            case GGML_TYPE_IQ4_XS_R8:
            case GGML_TYPE_Q4_0_R8:
            case GGML_TYPE_Q8_0_R8:
            case GGML_TYPE_Q8_KV:
            case GGML_TYPE_Q8_KV_R8:
            case GGML_TYPE_Q8_1:
            case GGML_TYPE_MXFP4_R8:
            case GGML_TYPE_Q8_K_R8:
            case GGML_TYPE_Q1_0_G128_R8:
            case GGML_TYPE_PQ2_0_R8:
            case GGML_TYPE_PTQ1_0_R8:
            case GGML_TYPE_Q2_0_R8: return 8;
            case GGML_TYPE_Q8_K_R16:
            case GGML_TYPE_IQ4_KS_R16:
            case GGML_TYPE_IQ5_KS_R16:
            case GGML_TYPE_IQ3_KS_R16:
            case GGML_TYPE_Q8_K128_R16:
            case GGML_TYPE_BF16_R16: return 16;
            default: return 1;
        }
#endif
    }
};

template <class T>
struct CacheLineAllocator {
    using value_type = T;
    static constexpr std::align_val_t align{GGML_Q8_K_R16_ALIGN};
    CacheLineAllocator() = default;
    template <class U> CacheLineAllocator(const CacheLineAllocator<U>&) noexcept {}
    T *  allocate  (size_t n)               { return static_cast<T *>(::operator new(n*sizeof(T), align)); }
    void deallocate(T * p, size_t) noexcept { ::operator delete(p, align); }
    template <class U> bool operator==(const CacheLineAllocator<U>&) const noexcept { return true; }
    template <class U> bool operator!=(const CacheLineAllocator<U>&) const noexcept { return false; }
};

using work_buffer_t = std::vector<char, CacheLineAllocator<char>>;

static work_buffer_t & thread_local_work_buffer() {
    thread_local work_buffer_t f;
    return f;
}

bool iqk_convert_repack(int typeA, int n, const void * vx, size_t bx, void * vy, size_t stride_y, int nrc_x) {
    if (typeA == GGML_TYPE_F8_E4M3_KS || typeA == GGML_TYPE_F8_E4M3_B128) {
        return iqk_convert_f8(typeA, n, vx, bx, vy, stride_y, nrc_x);
    }


    switch (typeA) {
        case GGML_TYPE_IQ4_NT:
            return iqk_convert_nt4_q8_k128_r16(n, vx, bx, vy, nrc_x);
        case GGML_TYPE_IQ3_NT:
            return iqk_convert_nt3_q8_k128_r16(n, vx, bx, vy, nrc_x);
        //case GGML_TYPE_F16:
        //case GGML_TYPE_F32:
#ifdef __AVX512F__
        case GGML_TYPE_BF16:
            return iqk_convert_bf16_r16(n, vx, bx, vy, nrc_x);
#endif
        //case GGML_TYPE_BF16_R16:
        //    return iqk_set_kernels_float(ne00, typeA, typeB, mm.funcs);
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_Q2_K_R4:
        case GGML_TYPE_Q3_K_R4:
        case GGML_TYPE_Q4_K_R4:
        case GGML_TYPE_Q5_K_R4:
        case GGML_TYPE_Q6_K_R4:
        case GGML_TYPE_IQ4_XS_R8:
        //case GGML_TYPE_Q8_K_R8:
        //case GGML_TYPE_Q8_KV:
        //case GGML_TYPE_Q8_KV_R8:
            return iqk_convert_kquants_q8X_r8(typeA, n, vx, bx, vy, nrc_x);
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_XXS_R4:
        case GGML_TYPE_IQ2_XS_R4:
        case GGML_TYPE_IQ2_S_R4:
        case GGML_TYPE_IQ3_XXS_R4:
        case GGML_TYPE_IQ3_S_R4:
            return iqk_convert_iquants_q80_r8(typeA, n, vx, bx, vy, nrc_x);
        case GGML_TYPE_IQ2_KS:
        case GGML_TYPE_IQ2_K:
        case GGML_TYPE_IQ2_KL:
        case GGML_TYPE_IQ3_KS:
        case GGML_TYPE_IQ3_K:
        case GGML_TYPE_IQ4_KSS:
        case GGML_TYPE_IQ4_KS:
        case GGML_TYPE_IQ4_K:
        case GGML_TYPE_IQ5_KS:
        case GGML_TYPE_IQ5_K:
        case GGML_TYPE_IQ6_K:
        case GGML_TYPE_IQ2_K_R4:
        case GGML_TYPE_IQ3_K_R4:
        case GGML_TYPE_IQ4_K_R4:
        case GGML_TYPE_IQ5_K_R4:
        case GGML_TYPE_IQ4_KS_R4:
        case GGML_TYPE_IQ5_KS_R4:
            return iqk_convert_iqk_quants_q80_r8(typeA, n, vx, bx, vy, nrc_x);
        case GGML_TYPE_IQ1_KT:
        case GGML_TYPE_IQ2_KT:
        case GGML_TYPE_IQ3_KT:
        case GGML_TYPE_IQ4_KT:
        case GGML_TYPE_TQ2_T:
        //case GGML_TYPE_TQK6:
        //case GGML_TYPE_TQK7:
        //case GGML_TYPE_TQP5:
        //case GGML_TYPE_TQP6:
        //case GGML_TYPE_TQP7:
            return iqk_dequantize_ktquants(typeA, n, vx, bx, vy, stride_y, nrc_x);
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q6_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4_KS:
        case GGML_TYPE_Q4_0_R8:
        case GGML_TYPE_MXFP4_R8:
        case GGML_TYPE_Q5_0_R4:
        case GGML_TYPE_Q6_0_R4:
        case GGML_TYPE_Q8_0_R8:
        case GGML_TYPE_IQ4_NL_R4:
        case GGML_TYPE_IQ4_KS_R16:
        case GGML_TYPE_IQ5_KS_R16:
            return iqk_convert_legacy_quants_q8_r8(typeA, n, vx, bx, vy, nrc_x);
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        //case GGML_TYPE_IQ1_S_R4:
        //case GGML_TYPE_IQ1_M_R4:
        //case GGML_TYPE_IQ1_BN:
        //case GGML_TYPE_IQ2_BN:
        //case GGML_TYPE_IQ2_BN_R4:
            return iqk_convert_1bit_q80_r8(typeA, n, vx, bx, vy, nrc_x);

        default:
            break;
    }

    return false;
}

}

extern "C" IQK_API int iqk_dequant_type(int type, int Ny) {
    return MulMat::is_dequant_better(ggml_type(type), Ny);
}

template <typename Work>
static void split_units_and_columns(int nunit, int nrow, int Ny, int max_units, bool split_y, int ith, int nth, const Work& work) {
    constexpr int k_y_blk = 8;
    const int64_t nyb   = split_y ? (Ny + k_y_blk - 1)/k_y_blk : 1;
    const int64_t nwork = nunit*nyb;
    const int64_t w_end = nwork*(ith + 1)/nth;
    for (int64_t w = nwork*ith/nth; w < w_end; ) {
        const int u = w/nyb;
        const int b = w - u*nyb;
        if (b == 0 && w + nyb <= w_end) {
            const int n = std::min<int64_t>(max_units, (w_end - w)/nyb);
            work(u*nrow, n*nrow, 0, Ny);
            w += n*nyb;
        } else {
            const int b1 = std::min<int64_t>(nyb, b + (w_end - w));
            work(u*nrow, nrow, b*k_y_blk, std::min<int>(Ny, b1*k_y_blk));
            w += b1 - b;
        }
    }
}

static void mul_mat_f8_ks_repacked(MulMat& mm, int n, const void * vx, size_t bx,
        const void * scales, size_t scale_stride, DataInfo info, int nrc_x, int last_y) {
    const DataInfo out = info;
    mm.mul_mat_NxM(n, vx, bx, info, nrc_x, last_y);
    for (int iy = 0; iy < last_y - out.cur_y; ++iy) {
        float * dst = out.dst_row(iy);
        for (int ix = 0; ix < nrc_x; ++ix) {
            float scale;
            memcpy(&scale, (const char *)scales + ix*scale_stride, sizeof(scale));
            dst[ix] *= scale;
        }
    }
}

static inline bool is_f8_q80(int typeA, int typeB) {
    return (typeA == GGML_TYPE_F8_E4M3_KS || typeA == GGML_TYPE_F8_E4M3_B128) && typeB != GGML_TYPE_F32 && typeB != GGML_TYPE_BF16;
}

static inline ggml_type f8_q80_type(long Nx, int Ny) {
    const auto type = MulMat::is_dequant_better(GGML_TYPE_Q8_0, Ny);
    return Nx%MulMat::num_rows(type) ? GGML_TYPE_Q8_0 : type;
}

static void convert_f8_q80(ggml_type type, int typeA, int n, const void * vx, size_t bx, void * vy, int nrc_x) {
    const size_t row_size = ggml_row_size(GGML_TYPE_Q8_0, n);
    if (type == GGML_TYPE_Q8_0) {
        iqk_convert_f8_q80(typeA, n, vx, bx, vy, row_size, nrc_x);
        return;
    }
    thread_local work_buffer_t q8;
    if (q8.size() < row_size*nrc_x) q8.resize(row_size*nrc_x);
    iqk_convert_f8_q80(typeA, n, vx, bx, q8.data(), row_size, nrc_x);
    if (!iqk_convert_repack(GGML_TYPE_Q8_0, n, q8.data(), row_size, vy, n, nrc_x)) {
        GGML_ABORT("Fatal error");
    }
}

static bool iqk_mul_mat_aec(long Nx, long Ny, long ne00,
        int typeA, const void * A, long strideA,
        int typeB, const void * B, long strideB,
        float * C, long stride_C, int ith, int nth, const iqk_exact_cols * aec) {

    auto with_aec = [aec] (DataInfo info, int row0, int col0) { info.aec = aec; info.row0 = row0; info.col0 = col0; return info; };

    constexpr int k_min_step = 32;

    MulMat mm;

    size_t row_size_qx = strideA; //*ggml_type_size(ggml_type(typeA));
    size_t row_size_qy = strideB; //*ggml_type_size(ggml_type(typeB));

    const bool f8_q80 = is_f8_q80(typeA, typeB);
    if (Nx/nth < k_min_step && !f8_q80) {
        if (auto dequant_type = MulMat::is_dequant_better(ggml_type(typeA), Ny); Ny >= 64 && dequant_type != ggml_type(typeA) &&
                Nx%MulMat::num_rows(dequant_type) == 0 && (typeA != GGML_TYPE_BF16 || (Nx/16)*((Ny + 63)/64) >= nth) &&
                MulMat::prepare(dequant_type, typeB, ne00, mm, Ny)) {
            constexpr int k_y_step = 64;
            const int x_step  = std::max(16, MulMat::num_rows(dequant_type));
            const int ntile_x = (Nx + x_step - 1)/x_step;
            const int ntile_y = (Ny + k_y_step - 1)/k_y_step;
            const int ntile   = ntile_x*ntile_y;
            const int npt     = (ntile + nth - 1)/nth;
            const int first   = ith*npt;
            const int last    = std::min(ntile, first + npt);
            size_t row_size_dq = ggml_row_size(dequant_type, ne00);
            auto& f = thread_local_work_buffer();
            int converted_ix = -1;
            for (int itile = first; itile < last; ++itile) {
                int ix = (itile / ntile_y) * x_step;
                int iy = (itile % ntile_y) * k_y_step;
                int nrc_x = std::min<int>(x_step, Nx - ix);
                int nrc_y = std::min<int>(k_y_step, Ny - iy);
                if (ix != converted_ix) {
                    if (f.size() < row_size_dq*nrc_x) f.resize(row_size_dq*nrc_x);
                    if (!iqk_convert_repack(typeA, ne00, (const char *)A + ix*strideA, strideA, f.data(), ne00, nrc_x)) {
                        GGML_ABORT("Fatal error");
                    }
                    converted_ix = ix;
                }
                DataInfo info = with_aec(DataInfo{C + ix, (const char *)B, (size_t)stride_C, row_size_qy, iy, 1, nullptr, 0}, ix, 0);
                if (typeA == GGML_TYPE_F8_E4M3_KS) {
                    mul_mat_f8_ks_repacked(mm, ne00, f.data(), row_size_dq,
                            (const char *)A + ix*strideA, strideA, info, nrc_x, iy + nrc_y);
                } else {
                    mm.mul_mat_NxM(ne00, f.data(), row_size_dq, info, nrc_x, iy + nrc_y);
                }
            }
            return true;
        }
        if (!MulMat::prepare(typeA, typeB, ne00, mm, Ny)) {
            return false;
        }
        const bool is_float = !mm.func16 && (typeA == GGML_TYPE_F32 || typeA == GGML_TYPE_F16 || typeA == GGML_TYPE_BF16);
        if (int num_rows = is_float ? 1 : MulMat::num_rows(ggml_type(typeA)); Ny <= 16 && (is_float || (num_rows >= 4 && Nx%num_rows == 0))) {
            int nunit = Nx/num_rows;
            int nper  = (nunit + nth - 1)/nth;
            int first = ith*nper;
            if (first < nunit) {
                int nrc_x = num_rows*std::min(nper, nunit - first);
                first *= num_rows;
                DataInfo info = with_aec(DataInfo{C + first, (const char *)B, (size_t)stride_C, row_size_qy, 0, 1, nullptr, 0}, first, 0);
                mm.mul_mat_NxM(ne00, (const char *)A + first*row_size_qx, row_size_qx, info, nrc_x, Ny);
            }
            return true;
        }
        if (is_float) {
            constexpr int k_tile_x = 16;
            int ntile_x = (Nx + k_tile_x - 1)/k_tile_x;
            int ntile_y = std::max(1, std::min<int>(nth/std::gcd(ntile_x, nth), Ny/8));
            int ntile = ntile_x*ntile_y;
            for (int itile = ith; itile < ntile; itile += nth) {
                int ix = (itile % ntile_x)*k_tile_x;
                int nrc_x = std::min<int>(k_tile_x, Nx - ix);
                int jy = itile / ntile_x;
                int iy0 = (int)((int64_t)jy*Ny/ntile_y);
                int iy1 = (int)((int64_t)(jy + 1)*Ny/ntile_y);
                DataInfo info{C + ix, (const char *)B, (size_t)stride_C, row_size_qy, iy0, 1, nullptr, 0};
                mm.mul_mat_NxM(ne00, (const char *)A + ix*row_size_qx, row_size_qx, info, nrc_x, iy1);
            }
            return true;
        }
        const int min_step = Ny <= 16 ? 16 : 32;
        int ntile_x = (Nx + min_step - 1)/min_step;
        int ntile_y = (Ny + min_step - 1)/min_step;
        int ntile   = ntile_x * ntile_y;
        for (int itile = ith; itile < ntile; itile += nth) {
            int iy = (itile / ntile_x) * min_step;
            int ix = (itile % ntile_x) * min_step;
            int nrc_x = std::min<int>(min_step, Nx - ix);
            int nrc_y = std::min<int>(min_step, Ny - iy);
            DataInfo info = with_aec(DataInfo{C + ix, (const char *)B, (size_t)stride_C, row_size_qy, iy, 1, nullptr, 0}, ix, 0);
            mm.mul_mat_NxM(ne00, (const char *)A + ix*row_size_qx, row_size_qx, info, nrc_x, iy + nrc_y);
        }
        return true;
    }

    int npt = (Nx + nth - 1)/nth;

    auto etypeA = ggml_type(typeA);
    if (auto dequant_type = f8_q80 ? f8_q80_type(Nx, Ny) : MulMat::is_dequant_better(etypeA, Ny); (npt >= 16 || f8_q80) &&
             dequant_type != etypeA && MulMat::prepare(dequant_type, typeB, ne00, mm, Ny) &&
             Nx%MulMat::num_rows(ggml_type(dequant_type)) == 0) {

        constexpr int k_x_step = 32;

        auto num_rows = MulMat::num_rows(ggml_type(dequant_type));
        GGML_ASSERT(Nx%num_rows == 0);
        size_t row_size_qx = ggml_row_size(dequant_type, ne00);
        size_t row_size_qy = strideB;

        auto& f = thread_local_work_buffer();

        split_units_and_columns(Nx/num_rows, num_rows, Ny, std::max(1, k_x_step/num_rows), true, ith, nth,
                [&](int ix, int nrc_x, int first_y, int last_y) {
            if (f.size() < row_size_qx*nrc_x) f.resize(row_size_qx*nrc_x);
            if (f8_q80) {
                convert_f8_q80(dequant_type, typeA, ne00, (const char *)A + ix*strideA, strideA, f.data(), nrc_x);
            } else if (!iqk_convert_repack(typeA, ne00, (const char *)A + ix*strideA, strideA, f.data(), ne00, nrc_x)) {
                GGML_ABORT("Fatal error");
            }
            DataInfo info = with_aec(DataInfo{C + ix, (const char *)B, (size_t)stride_C, row_size_qy, first_y, 1, nullptr, 0}, ix, 0);
            if (typeA == GGML_TYPE_F8_E4M3_KS && !f8_q80) {
                mul_mat_f8_ks_repacked(mm, ne00, f.data(), row_size_qx,
                        (const char *)A + ix*strideA, strideA, info, nrc_x, last_y);
            } else {
                mm.mul_mat_NxM(ne00, f.data(), row_size_qx, info, nrc_x, last_y);
            }
        });

        return true;

    }

    if (!MulMat::prepare(typeA, typeB, ne00, mm, Ny)) {
        return false;
    }

    auto num_rows = MulMat::num_rows(ggml_type(typeA));
    if (Nx%num_rows) {
        fprintf(stderr, "%s: Nx = %d, Ny = %d, ne00 = %d, num_rows = %d, types = %s, %s\n", __func__, (int)Nx, (int)Ny,
                (int)ne00, num_rows, ggml_type_name(ggml_type(typeA)), ggml_type_name(ggml_type(typeB)));
        GGML_ASSERT(false);
    }
    GGML_ASSERT(Nx%num_rows == 0);

    if (npt <= 16 && nth%2 == 0 && Ny >= 16 && Ny%2 == 0) {
        int nth_new = nth/2;
        auto nrc_x = num_rows*((Nx/num_rows + nth_new - 1)/nth_new);
        if (ith < nth_new) {
            auto first_x = ith*nrc_x;
            nrc_x = std::min(nrc_x, Nx - first_x);
            DataInfo info = with_aec(DataInfo{C + first_x, (const char *)B, (size_t)stride_C, row_size_qy, 0, 1, nullptr, 0}, first_x, 0);
            mm.mul_mat_NxM(ne00, (const char *)A + row_size_qx*first_x, row_size_qx, info, nrc_x, Ny/2);
        } else {
            ith -= nth_new;
            auto first_x = ith*nrc_x;
            nrc_x = std::min(nrc_x, Nx - first_x);
            DataInfo info = with_aec(DataInfo{C + first_x + (Ny/2)*stride_C, (const char *)B + (Ny/2)*row_size_qy, (size_t)stride_C, row_size_qy, 0, 1, nullptr, 0}, first_x, Ny/2);
            mm.mul_mat_NxM(ne00, (const char *)A + row_size_qx*first_x, row_size_qx, info, nrc_x, Ny/2);
        }
        return true;
    }

    auto nrc_x = (Nx/num_rows + nth - 1)/nth;
    auto first_x = ith*nrc_x;
    if (first_x + nrc_x > Nx/num_rows) nrc_x = Nx/num_rows - first_x;

    DataInfo info = with_aec(DataInfo{C + first_x*num_rows, (const char *)B, (size_t)stride_C, row_size_qy, 0, 1, nullptr, 0}, first_x*num_rows, 0);

    mm.mul_mat_NxM(ne00, (const char *)A + row_size_qx*first_x*num_rows, row_size_qx, info, nrc_x*num_rows, Ny);

    return true;
}

namespace {
inline uint32_t simple_gcd(uint32_t a, uint32_t b) {
    while (a != b) {
        if (a > b) a -= b;
        else b -= a;
    }
    return a;
}
}

extern "C" IQK_API bool iqk_mul_mat(long Nx, long Ny, long ne00,
        int typeA, const void * A, long strideA,
        int typeB, const void * B, long strideB,
        float * C, long stride_C, int ith, int nth) {
    return iqk_mul_mat_aec(Nx, Ny, ne00, typeA, A, strideA, typeB, B, strideB, C, stride_C, ith, nth, nullptr);
}

extern "C" IQK_API bool iqk_mul_mat_4d(long Nx, long Ny, long ne00,
        long ne02, long ne03, long ne12, long ne13,
        long nb02, long nb03, long nb12, long nb13, long nb2, long nb3,
        int typeA, const void * A, long strideA,
        int typeB, const void * B, long strideB,
        float * C, long stride_C, int ith, int nth, const iqk_exact_cols * aec) {

    auto r2 = ne12 / ne02;
    auto r3 = ne13 / ne03;

    if (ne13 == 1 && Ny == 1 && r2 > 1) {
        if (Nx >= 256 && Nx%32 == 0) {
            int nx32 = Nx/32;
            int nchunk = nx32*ne02;
            if (r2 <= IQK_MAX_NY) {
                MulMat mm;
                if (!MulMat::prepare(typeA, typeB, ne00, mm, r2)) return false;
                int ny = mm.funcs.size();
                while (ny > 0 && !mm.funcs[ny-1]) --ny;
                if (ny >= r2) {
                    nchunk = nx32*ne02;
                    for (int ichunk = ith; ichunk < nchunk; ichunk += nth) {
                        int i02 = ichunk/nx32;
                        int ix = 32*(ichunk - i02*nx32);
                        DataInfo info{C + ix + r2*i02*nb2, (const char *)B + r2*i02*nb12, (size_t)nb2, (size_t)nb12, 0, 1, nullptr, 0};
                        mm.funcs[r2-1](ne00, (const void *)((const char *)A + ix*strideA + i02*nb02), strideA, info, 32);
                    }
                    return true;
                }
            }
            for (int ichunk = ith; ichunk < nchunk; ichunk += nth) {
                int i02 = ichunk/nx32;
                int ix = ichunk - i02*nx32;
                if (!iqk_mul_mat_aec(32, r2, ne00,
                            typeA, (const char *)A + 32*ix*strideA + i02*nb02, strideA,
                            typeB, (const char *)B + i02*r2*nb12, nb12,
                            C + 32*ix + r2*i02*nb2, nb2, 0, 1, aec)) return false;

            }
            return true;
        }
        int gcd = simple_gcd(ne02, nth);
        int counter = 0;
        for (int64_t i12 = 0; i12 < ne02; i12++) {
            if ((counter++ % gcd) == (ith%gcd)) {
                if (!iqk_mul_mat_aec(Nx, r2, ne00,
                            typeA, (const char *)A + i12*nb02, strideA,
                            typeB, (const char *)B + i12*r2*nb12, nb12,
                            C + r2*i12*nb2, nb2,
                            ith/gcd, nth/gcd, aec)) return false;
            }
        }
        return true;
    }

    if (ne13 == 1 && ne12 > 1 && ne12 == ne02 && Ny == 1 && nb02 < strideA) {
        MulMat mm;
        if (!MulMat::prepare(typeA, typeB, ne00, mm, Ny)) {
            return false;
        }
        int n_per_thread = (Nx + nth - 1)/nth;
        int first = ith*n_per_thread;
        if (first >= Nx) return true;
        int last = first + n_per_thread <= Nx ? first + n_per_thread : Nx;
        for (int ix = first; ix < last; ++ix) {
            for (int i02 = 0; i02 < ne02; ++i02) {
                DataInfo info{C + ix + i02*nb2, (const char *)B + i02*nb12, (size_t)nb2, (size_t)nb12, 0, 1, nullptr, 0};
                mm.funcs[0](ne00, (const void *)((const char *)A + ix*strideA + i02*nb02), nb02, info, 1);
            }
        }
        return true;
    }

    int gcd = simple_gcd(ne12*ne13, nth);
    int counter = 0;
    for (int64_t i13 = 0; i13 < ne13; i13++) {
        for (int64_t i12 = 0; i12 < ne12; i12++) {
            if ((counter++ % gcd) == (ith%gcd)) {
                if (!iqk_mul_mat_aec(Nx, Ny, ne00,
                            typeA, (const char *)A + i12/r2*nb02 + i13/r3*nb03, strideA,
                            typeB, (const char *)B + i12*nb12 + i13*nb13, strideB,
                            C + i12*nb2 + i13*nb3, stride_C,
                            ith/gcd, nth/gcd, aec)) return false;
            }
        }
    }
    return true;
}

extern "C" IQK_API bool iqk_mul_mat_moe(long Nx, long Ny, long ne00, int ne11,
        int typeA, const void * A, long strideA,
        int typeB, const void * B, long strideB,
        float * C, long nb1, long nb2, const void * vrow_mapping, int ith, int nth) {
    const mmid_row_mapping * row_mapping = (const mmid_row_mapping *)vrow_mapping;
    assert(row_mapping != nullptr);

    MulMat mm;

    auto etypeA = ggml_type(typeA);
    //auto etypeB = ggml_type(typeB);
    const bool f8_q80 = is_f8_q80(typeA, typeB);
    auto dequant_type = f8_q80 ? f8_q80_type(Nx, Ny) : MulMat::is_dequant_better(etypeA, Ny);
    //if (etypeB != GGML_TYPE_F32) {
    //    if (ith == 0) printf("%s: typeA = %s, typeB = %s, dequant_type = %s\n", __func__, ggml_type_name(etypeA), ggml_type_name(etypeB), ggml_type_name(dequant_type));
    //}
    if (dequant_type != etypeA && Nx%MulMat::num_rows(dequant_type) == 0 &&
        MulMat::prepare(dequant_type, typeB, ne00, mm, Ny)) {

        constexpr int k_x_step = 32;

        auto num_rows = MulMat::num_rows(ggml_type(dequant_type));
        GGML_ASSERT(Nx%num_rows == 0);
        auto nrc_x = (Nx/num_rows + nth - 1)/nth;
        auto first_x = ith*nrc_x;
        if (first_x + nrc_x > Nx/num_rows) nrc_x = Nx/num_rows - first_x;
        first_x *= num_rows;
        nrc_x   *= num_rows;

        size_t row_size_qx = ggml_row_size(dequant_type, ne00);
        size_t row_size_qy = strideB;

        DataInfo info{C + first_x, (const char *)B, nb1/sizeof(float), row_size_qy, 0, ne11, row_mapping, nb2/sizeof(float)};

        auto& f = thread_local_work_buffer();

        for (int ix = 0; ix < nrc_x; ix += k_x_step) {
            auto this_info = info;
            this_info.s += ix;
            int this_nrc_x = ix + k_x_step <= nrc_x ? k_x_step : nrc_x - ix;
            if (f.size() < row_size_qx*this_nrc_x) f.resize(row_size_qx*this_nrc_x);
            if (f8_q80) {
                convert_f8_q80(dequant_type, typeA, ne00, (const char *)A + (first_x + ix)*strideA, strideA, f.data(), this_nrc_x);
            } else if (!iqk_convert_repack(typeA, ne00, (const char *)A + (first_x + ix)*strideA, strideA, f.data(), ne00, this_nrc_x)) {
                GGML_ABORT("Fatal error");
            }
            if (typeA == GGML_TYPE_F8_E4M3_KS && !f8_q80) {
                mul_mat_f8_ks_repacked(mm, ne00, f.data(), row_size_qx,
                        (const char *)A + (first_x + ix)*strideA, strideA, this_info, this_nrc_x, Ny);
            } else {
                mm.mul_mat_NxM(ne00, f.data(), row_size_qx, this_info, this_nrc_x, Ny);
            }
        }

        return true;

    }

    if (!MulMat::prepare(typeA, typeB, ne00, mm, Ny)) {
        return false;
    }
    size_t row_size_qx = strideA;
    size_t row_size_qy = strideB;
    auto num_rows = MulMat::num_rows(ggml_type(typeA));
    GGML_ASSERT(Nx%num_rows == 0);
    auto nrc_x = (Nx/num_rows + nth - 1)/nth;
    auto first_x = ith*nrc_x;
    if (first_x + nrc_x > Nx/num_rows) nrc_x = Nx/num_rows - first_x;
    first_x *= num_rows;
    nrc_x *= num_rows;
    DataInfo info{C + first_x, (const char *)B, nb1/sizeof(float),
        row_size_qy, 0, ne11, row_mapping, nb2/sizeof(float)};
    mm.mul_mat_NxM(ne00, (const char *)A + row_size_qx*first_x, row_size_qx, info, nrc_x, Ny);
    return true;
}

extern "C" IQK_API bool iqk_moe_fused_up_gate(long Nx, long Ny, long ne00, int ne11, int unary_op,
        int typeA, const void * Aup, const void * Agate, long strideA,
        int typeB, const void * B, long strideB,
        const char * up_b_c, const char * gate_b_c,
        float * C, long nb1, long nb2, const void * vrow_mapping, float limit,
        float situ_beta, float situ_beta_linear, int ith, int nth,
        const iqk_exact_cols * aec_up, const iqk_exact_cols * aec_gate) {

    const mmid_row_mapping * row_mapping = (const mmid_row_mapping *)vrow_mapping;
    //assert(row_mapping != nullptr);
    size_t row_size_qx = strideA;
    size_t row_size_qy = strideB;

    MulMat mm;


    auto etypeA = ggml_type(typeA);
    const bool f8_q80 = is_f8_q80(typeA, typeB);
    if (auto dequant_type = f8_q80 ? f8_q80_type(Nx, Ny) : typeA == GGML_TYPE_F8_E4M3_KS ? etypeA : MulMat::is_dequant_better(etypeA, Ny); dequant_type != etypeA && Nx%MulMat::num_rows(dequant_type) == 0) {
        if (MulMat::prepare(dequant_type, typeB, ne00, mm, Ny)) {

            constexpr int k_x_step = 64;

            auto num_rows = MulMat::num_rows(ggml_type(dequant_type));
            GGML_ASSERT(Nx%num_rows == 0);
            size_t row_size_qx = ggml_row_size(dequant_type, ne00);
            size_t row_size_qy = strideB;

            auto& f = thread_local_work_buffer();

            split_units_and_columns(Nx/num_rows, num_rows, Ny, std::max(1, k_x_step/num_rows), !row_mapping, ith, nth,
                    [&](int ix, int nrc_x, int first_y, int last_y) {
                if (f.size() < 2*row_size_qx*nrc_x) f.resize(2*row_size_qx*nrc_x);
                auto Xu = f.data();
                auto Xg = f.data() + row_size_qx*nrc_x;
                if (f8_q80) {
                    convert_f8_q80(dequant_type, typeA, ne00, (const char *)Aup   + ix*strideA, strideA, Xu, nrc_x);
                    convert_f8_q80(dequant_type, typeA, ne00, (const char *)Agate + ix*strideA, strideA, Xg, nrc_x);
                } else {
                    if (!iqk_convert_repack(typeA, ne00, (const char *)Aup   + ix*strideA, strideA, Xu, ne00, nrc_x)) {
                        GGML_ABORT("Fatal error");
                    }
                    if (!iqk_convert_repack(typeA, ne00, (const char *)Agate + ix*strideA, strideA, Xg, ne00, nrc_x)) {
                        GGML_ABORT("Fatal error");
                    }
                }
                auto up_b   = up_b_c   ? (const float *)up_b_c + ix : nullptr;
                auto gate_b = gate_b_c ? (const float *)gate_b_c + ix : nullptr;
                DataInfo info{C + ix, (const char *)B, nb1/sizeof(float), row_size_qy, first_y, ne11, row_mapping, nb2/sizeof(float)};
                mm.mul_mat_up_gate_NxM(ne00, Xu, Xg, row_size_qx, up_b, gate_b, info, nrc_x, last_y, unary_op, limit, situ_beta, situ_beta_linear,
                        aec_up, aec_gate, ix);
            });

            return true;
        }

    }

    if (!MulMat::prepare(typeA, typeB, ne00, mm, Ny)) {
        return false;
    }
    auto num_rows = MulMat::num_rows(ggml_type(typeA));
    GGML_ASSERT(Nx%num_rows == 0);
    auto nrc_x = (Nx/num_rows + nth - 1)/nth;
    auto first_x = ith*nrc_x;
    if (first_x + nrc_x > Nx/num_rows) nrc_x = Nx/num_rows - first_x;
    first_x *= num_rows;
    nrc_x *= num_rows;
    DataInfo info{C + first_x, (const char *)B, nb1/sizeof(float),
        row_size_qy, 0, ne11, row_mapping, nb2/sizeof(float)};
    auto up_b   = up_b_c   ? (const float *)up_b_c + first_x : nullptr;
    auto gate_b = gate_b_c ? (const float *)gate_b_c + first_x : nullptr;
    mm.mul_mat_up_gate_NxM(ne00, (const char *)Aup + row_size_qx*first_x, (const char *)Agate + row_size_qx*first_x, row_size_qx,
            up_b, gate_b, info, nrc_x, Ny, unary_op, limit, situ_beta, situ_beta_linear, aec_up, aec_gate, (int)first_x);
    return true;
}

#if defined __x86_64__

namespace {

bool MulMat::prepare(int typeA, int typeB, int ne00, MulMat& mm, int Ny) {

    (void)Ny;

    switch (typeA) {
        case GGML_TYPE_F8_E4M3_KS:
        case GGML_TYPE_F8_E4M3_B128:
            return iqk_set_kernels_f8(typeA, typeB, mm.funcs);
        case GGML_TYPE_F16:
        case GGML_TYPE_F32:
        case GGML_TYPE_BF16:
        case GGML_TYPE_BF16_R16:
            return iqk_set_kernels_float(ne00, typeA, typeB, mm.funcs);
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_Q2_K_R4:
        case GGML_TYPE_Q3_K_R4:
        case GGML_TYPE_Q4_K_R4:
        case GGML_TYPE_Q5_K_R4:
        case GGML_TYPE_Q6_K_R4:
        case GGML_TYPE_IQ4_XS_R8:
        case GGML_TYPE_Q8_K_R8:
        case GGML_TYPE_Q8_KV:
        case GGML_TYPE_Q8_KV_R8:
        case GGML_TYPE_Q8_K_R16:
            return iqk_set_kernels_kquants(ne00, typeA, typeB, mm.funcs, mm.func16);
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_XXS_R4:
        case GGML_TYPE_IQ2_XS_R4:
        case GGML_TYPE_IQ2_S_R4:
        case GGML_TYPE_IQ3_XXS_R4:
        case GGML_TYPE_IQ3_S_R4:
            return iqk_set_kernels_iquants(ne00, typeA, typeB, mm.funcs, mm.func16);
        case GGML_TYPE_IQ2_KS:
        case GGML_TYPE_IQ2_K:
        case GGML_TYPE_IQ2_KL:
        case GGML_TYPE_IQ3_KS:
        case GGML_TYPE_IQ3_K:
        case GGML_TYPE_IQ4_KSS:
        case GGML_TYPE_IQ4_KS:
        case GGML_TYPE_IQ4_K:
        case GGML_TYPE_IQ5_KS:
        case GGML_TYPE_IQ5_K:
        case GGML_TYPE_IQ6_K:
        case GGML_TYPE_IQ2_K_R4:
        case GGML_TYPE_IQ3_K_R4:
        case GGML_TYPE_IQ4_K_R4:
        case GGML_TYPE_IQ5_K_R4:
        case GGML_TYPE_IQ4_KS_R4:
        case GGML_TYPE_IQ5_KS_R4:
            return iqk_set_kernels_iqk_quants(ne00, typeA, typeB, mm.funcs, mm.func16);
        case GGML_TYPE_IQ1_KT:
        case GGML_TYPE_IQ2_KT:
        case GGML_TYPE_IQ3_KT:
        case GGML_TYPE_IQ4_KT:
        case GGML_TYPE_TQ2_T:
        //case GGML_TYPE_TQK6:
        //case GGML_TYPE_TQK7:
        //case GGML_TYPE_TQP5:
        //case GGML_TYPE_TQP6:
        //case GGML_TYPE_TQP7:
            return iqk_set_kernels_ktquants(ne00, typeA, typeB, mm.funcs, mm.func16);
        case GGML_TYPE_IQ4_NT:
        case GGML_TYPE_IQ3_NT:
        case GGML_TYPE_Q8_K128_R16:
            return iqk_set_kernels_nt(ne00, typeA, typeB, mm.funcs, mm.func16);
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q2_0_R8:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q6_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ3_KS_R16:
        case GGML_TYPE_Q4_0_R8:
        case GGML_TYPE_Q5_0_R4:
        case GGML_TYPE_Q6_0_R4:
        case GGML_TYPE_Q8_0_R16:
        case GGML_TYPE_Q8_0_R8:
        case GGML_TYPE_IQ4_NL_R4:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_MXFP4_R8:
        case GGML_TYPE_NVFP4_KS:
        case GGML_TYPE_IQ4_KS_R16:
        case GGML_TYPE_IQ5_KS_R16:
            return iqk_set_kernels_legacy_quants(ne00, typeA, typeB, mm.funcs, mm.func16);
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ1_S_R4:
        case GGML_TYPE_IQ1_M_R4:
        case GGML_TYPE_IQ1_BN:
        case GGML_TYPE_IQ2_BN:
        case GGML_TYPE_IQ2_BN_R4:
        case GGML_TYPE_Q1_0_G128:
        case GGML_TYPE_Q1_0_G128_R8:
        case GGML_TYPE_PQ2_0_R8:
        case GGML_TYPE_PTQ1_0_R8:
            return iqk_set_kernels_1bit(ne00, typeA, typeB, mm.funcs, mm.func16);

        default:
            return false;
    }

    return false;
}

} // namespace


#else   // __aarch64__

namespace {

bool MulMat::prepare(int typeA, int typeB, int ne00, MulMat& m, int /*Ny*/) {

    switch (typeA) {
        case GGML_TYPE_F8_E4M3_KS:
        case GGML_TYPE_F8_E4M3_B128:
            return iqk_set_kernels_f8(typeA, typeB, m.funcs);
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_F32:
            return iqk_set_kernels_float(ne00, typeA, typeB, m.funcs);
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_Q2_K_R4:
        case GGML_TYPE_Q3_K_R4:
        case GGML_TYPE_Q4_K_R4:
        case GGML_TYPE_Q5_K_R4:
        case GGML_TYPE_Q6_K_R4:
        case GGML_TYPE_IQ4_XS_R8:
        case GGML_TYPE_Q8_K_R8:
        case GGML_TYPE_Q8_KV:
        case GGML_TYPE_Q8_KV_R8:
        case GGML_TYPE_Q8_K_R16:
            return iqk_set_kernels_kquants(ne00, typeA, typeB, m.funcs, m.func16);
        case GGML_TYPE_IQ2_KS:
        case GGML_TYPE_IQ2_K:
        case GGML_TYPE_IQ2_KL:
        case GGML_TYPE_IQ3_KS:
        case GGML_TYPE_IQ3_K:
        case GGML_TYPE_IQ4_KSS:
        case GGML_TYPE_IQ4_KS:
        case GGML_TYPE_IQ4_K:
        case GGML_TYPE_IQ5_KS:
        case GGML_TYPE_IQ5_K:
        case GGML_TYPE_IQ6_K:
        case GGML_TYPE_IQ2_K_R4:
        case GGML_TYPE_IQ3_K_R4:
        case GGML_TYPE_IQ4_K_R4:
        case GGML_TYPE_IQ5_K_R4:
        case GGML_TYPE_IQ4_KS_R4:
        case GGML_TYPE_IQ5_KS_R4:
            return iqk_set_kernels_iqk_quants(ne00, typeA, typeB, m.funcs, m.func16);
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_XXS_R4:
        case GGML_TYPE_IQ2_XS_R4:
        case GGML_TYPE_IQ2_S_R4:
        case GGML_TYPE_IQ3_XXS_R4:
        case GGML_TYPE_IQ3_S_R4:
            return iqk_set_kernels_iquants(ne00, typeA, typeB, m.funcs, m.func16);
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q2_0_R8:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q6_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ3_KS_R16:
        case GGML_TYPE_Q4_0_R8:
        case GGML_TYPE_Q5_0_R4:
        case GGML_TYPE_Q6_0_R4:
        case GGML_TYPE_Q8_0_R8:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_IQ4_NL_R4:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_MXFP4_R8:
        case GGML_TYPE_NVFP4_KS:
        case GGML_TYPE_IQ4_KS_R16:
        case GGML_TYPE_IQ5_KS_R16:
            return iqk_set_kernels_legacy_quants(ne00, typeA, typeB, m.funcs, m.func16);
        case GGML_TYPE_IQ1_BN:
        case GGML_TYPE_IQ2_BN:
        case GGML_TYPE_IQ2_BN_R4:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ1_S_R4:
        case GGML_TYPE_IQ1_M_R4:
        case GGML_TYPE_Q1_0_G128:
        case GGML_TYPE_Q1_0_G128_R8:
        case GGML_TYPE_PQ2_0_R8:
        case GGML_TYPE_PTQ1_0_R8:
            return iqk_set_kernels_1bit(ne00, typeA, typeB, m.funcs, m.func16);
        case GGML_TYPE_IQ1_KT:
        case GGML_TYPE_IQ2_KT:
        case GGML_TYPE_IQ3_KT:
        case GGML_TYPE_IQ4_KT:
        //case GGML_TYPE_TQ2_T:
        //case GGML_TYPE_TQK6:
        //case GGML_TYPE_TQK7:
        //case GGML_TYPE_TQP5:
        //case GGML_TYPE_TQP6:
        //case GGML_TYPE_TQP7:
            return iqk_set_kernels_ktquants(ne00, typeA, typeB, m.funcs, m.func16);
        default:
            return false;
    }

}

}

#endif // __aarch64__

namespace {

// TODO: these swiglu_oai constants shouldn't be hard coded
constexpr float k_swiglu_oai_alpha = 1.702f;
constexpr float k_swiglu_oai_limit = 7.f;

void MulMat::swiglu_oai(int n, const float * x, float * y) {
//    int i = 0;
//#if defined __AVX512F__ && defined __AVX512DQ__
//    {
//        auto max = _mm512_set1_ps(k_swiglu_oai_limit);
//        auto alpha = _mm512_set1_ps(-k_swiglu_oai_alpha);
//        for (; i + 15 < n; i += 16) {
//            auto xc = v_clamp_max(_mm512_loadu_ps(x + i), max);
//            _mm512_storeu_ps(y + i, v_silu_oai(xc, alpha));
//        }
//    }
//#endif
//#if defined __AVX2__ && defined __FMA__
//    if (i + 7 < n) {
//        auto max = _mm256_set1_ps(k_swiglu_oai_limit);
//        auto alpha = _mm256_set1_ps(-k_swiglu_oai_alpha);
//        for (; i + 7 < n; i += 8) {
//            auto xc = v_clamp_max(_mm256_loadu_ps(x + i), max);
//            _mm256_storeu_ps(y + i, v_silu_oai(xc, alpha));
//        }
//    }
//#endif
//    for (; i < n; ++i) {
//        auto xi = std::min(x[i], k_swiglu_oai_limit);
//        y[i] = xi / (1.0f + expf(-xi * k_swiglu_oai_alpha));
//    }
    for (int i = 0; i < n; ++i) {
        auto xi = std::min(x[i], k_swiglu_oai_limit);
        y[i] = xi / (1.0f + expf(-xi * k_swiglu_oai_alpha));
    }
}

void MulMat::clamp_oai(int n, float * x) {
    for (int i = 0; i < n; ++i) x[i] = 1.f + std::max(std::min(x[i], k_swiglu_oai_limit), -k_swiglu_oai_limit);
}

#if defined(__ARM_NEON) && defined(__aarch64__)
// Every element goes through the vector path; a shorter tail is zero-padded and computed by that same path
// (see the x86 versions below).
#define IQK_ACT_VEC(EXPR) \
    for (; i + 3 < n; i += 4) { float32x4_t v = vld1q_f32(x + i); vst1q_f32(y + i, EXPR); } \
    if (i < n) { \
        float t_[4] = {}; std::memcpy(t_, x + i, (n - i)*sizeof(float)); \
        { float32x4_t v = vld1q_f32(t_); vst1q_f32(t_, EXPR); } \
        std::memcpy(y + i, t_, (n - i)*sizeof(float)); \
    }
void MulMat::gelu(int n, const float * x, float * y) {
    constexpr float GELU_COEF_A = 0.044715f;
    constexpr float SQRT_2_OVER_PI  = 0.79788456080286535587989211986876f;
    int i = 0;
    auto c1 = vdupq_n_f32(GELU_COEF_A);
    auto c2 = vdupq_n_f32(2.f*SQRT_2_OVER_PI);
    IQK_ACT_VEC(v_gelu(v, c1, c2))
}
void MulMat::silu(int n, const float * x, float * y) {
    int i = 0;
    IQK_ACT_VEC(v_silu(v))
}
void MulMat::situ(int n, const float * x, float * y, float beta) {
    int i = 0;
    IQK_ACT_VEC(v_situ(v, beta))
}
void MulMat::situ_up(int n, const float * x, float * y, float beta) {
    if (beta <= 0.0f) {
        if (x != y) memcpy(y, x, n*sizeof(float));
        return;
    }
    int i = 0;
    IQK_ACT_VEC(v_situ_up(v, beta))
}
#undef IQK_ACT_VEC
void MulMat::relu(int n, const float * x, float * y) {
    for (int j = 0; j < n; ++j) y[j] = x[j] > 0 ? x[j] : 0;
}
#endif

#if defined(__AVX2__) && defined(__FMA__)

// Every element goes through the widest vector path; a shorter tail is zero-padded and computed by that same
// path. With narrower vectors or scalar libm for the tail, a value depended on its position in the row range of
// the call, i.e. on the thread partition of the fused up/gate kernels.
#if defined __AVX512F__ && defined __AVX512DQ__
#define IQK_ACT_VEC(EXPR) \
    for (; i + 15 < n; i += 16) { __m512 v = _mm512_loadu_ps(x + i); _mm512_storeu_ps(y + i, EXPR); } \
    if (i < n) { \
        float t_[16] = {}; std::memcpy(t_, x + i, (n - i)*sizeof(float)); \
        { __m512 v = _mm512_loadu_ps(t_); _mm512_storeu_ps(t_, EXPR); } \
        std::memcpy(y + i, t_, (n - i)*sizeof(float)); \
    }
#define IQK_ACT_SET1 _mm512_set1_ps
#else
#define IQK_ACT_VEC(EXPR) \
    for (; i + 7 < n; i += 8) { __m256 v = _mm256_loadu_ps(x + i); _mm256_storeu_ps(y + i, EXPR); } \
    if (i < n) { \
        float t_[8] = {}; std::memcpy(t_, x + i, (n - i)*sizeof(float)); \
        { __m256 v = _mm256_loadu_ps(t_); _mm256_storeu_ps(t_, EXPR); } \
        std::memcpy(y + i, t_, (n - i)*sizeof(float)); \
    }
#define IQK_ACT_SET1 _mm256_set1_ps
#endif

void MulMat::gelu(int n, const float * x, float * y) {
    constexpr float GELU_COEF_A = 0.044715f;
    constexpr float SQRT_2_OVER_PI  = 0.79788456080286535587989211986876f;
    int i = 0;
    const auto c1 = IQK_ACT_SET1(GELU_COEF_A);
    const auto c2 = IQK_ACT_SET1(2.f*SQRT_2_OVER_PI);
    IQK_ACT_VEC(v_gelu(v, c1, c2))
}

//void MulMat::swiglu_oai(int n, const float * x, float * y) {
//    int i = 0;
//#if defined __AVX512F__ && defined __AVX512DQ__
//    {
//        auto limit = _mm512_set1_ps(k_swiglu_oai_limit);
//        auto alpha = _mm512_set1_ps(k_swiglu_oai_alpha);
//        for (; i + 15 < n; i += 16) {
//            auto xi = _mm512_loadu_ps(x + i);
//            auto mask = _mm512_cmp
//
//        }
//        __m512 c1 = _mm512_set1_ps(GELU_COEF_A);
//        __m512 c2 = _mm512_set1_ps(2.f*SQRT_2_OVER_PI);
//        for (; i + 15 < n; i += 16) _mm512_storeu_ps(y + i, v_gelu(_mm512_loadu_ps(x + i), c1, c2));
//    }
//#endif
//#if defined __AVX2__ && defined __FMA__
//    if (i + 7 < n) {
//        __m256 c1 = _mm256_set1_ps(GELU_COEF_A);
//        __m256 c2 = _mm256_set1_ps(2.f*SQRT_2_OVER_PI);
//        for (; i + 7 < n; i += 8) _mm256_storeu_ps(y + i, v_gelu(_mm256_loadu_ps(x + i), c1, c2));
//
//    }
//#endif
//    for (; i < n; ++i) {
//        auto xi = std::min(x[i], k_swiglu_oai_limit);
//        y[i] = xi / (1.0f + expf(-xi * k_swiglu_oai_alpha));
//    }
//}


void MulMat::silu(int n, const float * x, float * y) {
    int i = 0;
    IQK_ACT_VEC(v_silu(v))
}
void MulMat::situ(int n, const float * x, float * y, float beta) {
    int i = 0;
    IQK_ACT_VEC(v_situ(v, beta))
}
void MulMat::situ_up(int n, const float * x, float * y, float beta) {
    if (beta <= 0.0f) {
        if (x != y) memcpy(y, x, n*sizeof(float));
        return;
    }
    int i = 0;
    IQK_ACT_VEC(v_situ_up(v, beta))
}
#undef IQK_ACT_VEC
#undef IQK_ACT_SET1

void MulMat::relu(int n, const float * x, float * y) {
    for (int j = 0; j < n; ++j) y[j] = x[j] > 0 ? x[j] : 0;
}

#endif
} // namespace

namespace {
void iqk_topk_moe(int n_experts, int n_experts_used, const float * logits,
        float * weights, int32_t * ids, void * work) {

    if (work) {
        auto sorted = (std::pair<float, int> *)work;
        for (int j = 0; j < n_experts; ++j) sorted[j] = {logits[j], j};

        std::partial_sort(sorted, sorted + n_experts_used, sorted + n_experts, std::greater<std::pair<float,int>>{});

        float max = sorted[0].first;
        float sum = 0;
        for (int j = 0; j < n_experts; ++j) {
            float p = expf(sorted[j].first - max);
            weights[j] = p;
            ids[j] = sorted[j].second;
            sum += p;
        }
        float norm = 1/sum;
        for (int j = 0; j < n_experts; ++j) weights[j] *= norm;
    } else {
        for (int j = 0; j < n_experts; ++j) ids[j] = j;

        std::partial_sort(ids, ids + n_experts_used, ids + n_experts,
                [logits] (int i1, int i2) {
                    return logits[i1] > logits[i2];
                });

        float max = logits[ids[0]];
        float sum = 0;
        for (int j = 0; j < n_experts_used; ++j) {
            float p = expf(logits[ids[j]] - max);
            weights[j] = p;
            sum += p;
        }
        for (int j = n_experts_used; j < n_experts; ++j) {
            sum += expf(logits[ids[j]] - max);
        }
        float norm = 1/sum;
        for (int j = 0; j < n_experts_used; ++j) weights[j] *= norm;
    }
}
}

void iqk_topk_moe(int n_experts, int n_experts_used, int nrows, const float * logits,
        float * weights, int32_t * ids, int ith, int nth) {

    int npt = (nrows + nth - 1)/nth;
    int first = ith*npt;
    int last  = std::min(nrows, first + npt);
    for (int row = first; row < last; ++row) {
        auto row_logits  = logits  + row*n_experts;
        auto row_weights = weights + row*n_experts_used;
        auto row_ids     = ids     + row*n_experts;
        iqk_topk_moe(n_experts, n_experts_used, row_logits, row_weights, row_ids, nullptr);
    }
}

#ifdef GGML_IQK_FLASH_ATTENTION

static inline bool iqk_fa_shape_supported(int Dk, int Dv) {
    return (Dk == 576 && Dv == 512) ||
           (Dk == 512 && Dv == 512) ||
           (Dk == 320 && Dv == 256) ||
           (Dk == 192 && Dv == 128) ||
           (Dk == 192 && Dv == 192) ||
           (Dk == 256 && Dv == 256) ||
           (Dk == 128 && Dv == 128) ||
           (Dk ==  96 && Dv ==  96) ||
           (Dk ==  80 && Dv ==  80) ||
           // Disabled for now as it does not wok on AVX512 and it is a pain to juggle
           // a different set of supported head sizes depending on platform.
           //(Dk ==  72 && Dv ==  72) || <--- Let's disable for now as it does not wok on AVX512
           (Dk ==  64 && Dv ==  64);
}

static const ggml_fp16_t iqk_fp16_neg_inf = 0xfc00; // -INFINITY in IEEE-754 half

void * iqk_repack_k(int int_type_k, int nek0, int nek1, int nek2, int nek3, long nbk1, long nbk2, long nbk3,
        const void * data, void * work, int ith, int nth, int& repacked_type, uint64_t& row_size) {
    repacked_type = int_type_k;
    auto type_k = ggml_type(int_type_k);
    if (type_k != GGML_TYPE_Q8_0 || nek0%QK8_0 != 0) return work;
    int nrows = nek1*nek2*nek3;
    if (nrows%8 != 0) return work;
    repacked_type = int(GGML_TYPE_Q8_0_R8);
    row_size = ggml_row_size(GGML_TYPE_Q8_0, nek0);
    void * result = (char *)work + nrows*row_size;
    int npt = 8*((nrows/8 + nth - 1)/nth);
    int first = npt*ith;
    if (first >= nrows) return result;
    int last = std::min(first + npt, nrows);
    const block_q8_0 * x8[8];
    auto y = (block_q8_0_r8 *)((char *)work + first*row_size);
    int nblock = nek0/QK8_0;
#ifdef __ARM_NEON
    int8x16x2_t m0, m1, m2, m3;
#endif
    for (int row = first; row < last; row += 8) {
        int ik3 = row/(nek1*nek2);
        int ik2 = (row - ik3*nek1*nek2)/nek1;
        int ik1 = row - ik3*nek1*nek2 - ik2*nek1;
        auto this_data = (const char *)data + ik1*nbk1 + ik2*nbk2 + ik3*nbk3;
        for (int k = 0; k < 8; ++k) x8[k] = (const block_q8_0 *)(this_data + k*nbk1);
        for (int ib = 0; ib < nblock; ++ib) {
            for (int k = 0; k < 8; ++k) y[ib].d[k] = x8[k][ib].d;
#ifdef __AVX2__
            auto m0 = MM256_SET_M128I(_mm_loadu_si128((const __m128i *)x8[4][ib].qs), _mm_loadu_si128((const __m128i *)x8[0][ib].qs));
            auto m1 = MM256_SET_M128I(_mm_loadu_si128((const __m128i *)x8[5][ib].qs), _mm_loadu_si128((const __m128i *)x8[1][ib].qs));
            auto m2 = MM256_SET_M128I(_mm_loadu_si128((const __m128i *)x8[6][ib].qs), _mm_loadu_si128((const __m128i *)x8[2][ib].qs));
            auto m3 = MM256_SET_M128I(_mm_loadu_si128((const __m128i *)x8[7][ib].qs), _mm_loadu_si128((const __m128i *)x8[3][ib].qs));
            auto t0 = _mm256_unpacklo_epi32(m0, m1);
            auto t1 = _mm256_unpacklo_epi32(m2, m3);
            auto t2 = _mm256_unpackhi_epi32(m0, m1);
            auto t3 = _mm256_unpackhi_epi32(m2, m3);
            m0 = _mm256_unpacklo_epi64(t0, t1);
            m1 = _mm256_unpackhi_epi64(t0, t1);
            m2 = _mm256_unpacklo_epi64(t2, t3);
            m3 = _mm256_unpackhi_epi64(t2, t3);
            //#ifdef HAVE_FANCY_SIMD
            //                m0 = _mm256_add_epi8(m0, _mm256_set1_epi8(127));
            //                m1 = _mm256_add_epi8(m1, _mm256_set1_epi8(127));
            //                m2 = _mm256_add_epi8(m2, _mm256_set1_epi8(127));
            //                m3 = _mm256_add_epi8(m3, _mm256_set1_epi8(127));
            //#endif
            _mm256_storeu_si256((__m256i *)y[ib].qs + 0, m0);
            _mm256_storeu_si256((__m256i *)y[ib].qs + 1, m1);
            _mm256_storeu_si256((__m256i *)y[ib].qs + 2, m2);
            _mm256_storeu_si256((__m256i *)y[ib].qs + 3, m3);
            m0 = MM256_SET_M128I(_mm_loadu_si128((const __m128i *)x8[4][ib].qs+1), _mm_loadu_si128((const __m128i *)x8[0][ib].qs+1));
            m1 = MM256_SET_M128I(_mm_loadu_si128((const __m128i *)x8[5][ib].qs+1), _mm_loadu_si128((const __m128i *)x8[1][ib].qs+1));
            m2 = MM256_SET_M128I(_mm_loadu_si128((const __m128i *)x8[6][ib].qs+1), _mm_loadu_si128((const __m128i *)x8[2][ib].qs+1));
            m3 = MM256_SET_M128I(_mm_loadu_si128((const __m128i *)x8[7][ib].qs+1), _mm_loadu_si128((const __m128i *)x8[3][ib].qs+1));
            t0 = _mm256_unpacklo_epi32(m0, m1);
            t1 = _mm256_unpacklo_epi32(m2, m3);
            t2 = _mm256_unpackhi_epi32(m0, m1);
            t3 = _mm256_unpackhi_epi32(m2, m3);
            m0 = _mm256_unpacklo_epi64(t0, t1);
            m1 = _mm256_unpackhi_epi64(t0, t1);
            m2 = _mm256_unpacklo_epi64(t2, t3);
            m3 = _mm256_unpackhi_epi64(t2, t3);
            //#ifdef HAVE_FANCY_SIMD
            //                m0 = _mm256_add_epi8(m0, _mm256_set1_epi8(127));
            //                m1 = _mm256_add_epi8(m1, _mm256_set1_epi8(127));
            //                m2 = _mm256_add_epi8(m2, _mm256_set1_epi8(127));
            //                m3 = _mm256_add_epi8(m3, _mm256_set1_epi8(127));
            //#endif
            _mm256_storeu_si256((__m256i *)y[ib].qs + 4, m0);
            _mm256_storeu_si256((__m256i *)y[ib].qs + 5, m1);
            _mm256_storeu_si256((__m256i *)y[ib].qs + 6, m2);
            _mm256_storeu_si256((__m256i *)y[ib].qs + 7, m3);
#elif defined __ARM_NEON
            for (int l = 0; l < 2; ++l) {
                m0.val[0] = vld1q_s8(x8[0][ib].qs+16*l); m0.val[1] = vld1q_s8(x8[4][ib].qs+16*l);
                m1.val[0] = vld1q_s8(x8[1][ib].qs+16*l); m1.val[1] = vld1q_s8(x8[5][ib].qs+16*l);
                m2.val[0] = vld1q_s8(x8[2][ib].qs+16*l); m2.val[1] = vld1q_s8(x8[6][ib].qs+16*l);
                m3.val[0] = vld1q_s8(x8[3][ib].qs+16*l); m3.val[1] = vld1q_s8(x8[7][ib].qs+16*l);
                auto row01 = vtrnq_s32(vreinterpretq_s32_s8(m0.val[0]), vreinterpretq_s32_s8(m1.val[0]));
                auto row23 = vtrnq_s32(vreinterpretq_s32_s8(m2.val[0]), vreinterpretq_s32_s8(m3.val[0]));
                m0.val[0] = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s32(row01.val[0]), vreinterpretq_s64_s32(row23.val[0])));
                m1.val[0] = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s32(row01.val[1]), vreinterpretq_s64_s32(row23.val[1])));
                m2.val[0] = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s32(row01.val[0]), vreinterpretq_s64_s32(row23.val[0])));
                m3.val[0] = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s32(row01.val[1]), vreinterpretq_s64_s32(row23.val[1])));
                row01 = vtrnq_s32(vreinterpretq_s32_s8(m0.val[1]), vreinterpretq_s32_s8(m1.val[1]));
                row23 = vtrnq_s32(vreinterpretq_s32_s8(m2.val[1]), vreinterpretq_s32_s8(m3.val[1]));
                m0.val[1] = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s32(row01.val[0]), vreinterpretq_s64_s32(row23.val[0])));
                m1.val[1] = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s32(row01.val[1]), vreinterpretq_s64_s32(row23.val[1])));
                m2.val[1] = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s32(row01.val[0]), vreinterpretq_s64_s32(row23.val[0])));
                m3.val[1] = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s32(row01.val[1]), vreinterpretq_s64_s32(row23.val[1])));
                vst1q_s8_x2(y[ib].qs +  0 + 128*l, m0);
                vst1q_s8_x2(y[ib].qs + 32 + 128*l, m1);
                vst1q_s8_x2(y[ib].qs + 64 + 128*l, m2);
                vst1q_s8_x2(y[ib].qs + 96 + 128*l, m3);
            }
#else
            for (int l = 0; l < 4; ++l) {
                for (int k = 0; k < 8; ++k) for (int i = 0; i < 4; ++i) {
                    y[ib].qs[32*l+4*k+i+  0] = x8[k][ib].qs[i+4*l+ 0];
                    y[ib].qs[32*l+4*k+i+128] = x8[k][ib].qs[i+4*l+16];
                }
            }
#endif
        }
        y += nblock;
    }
    return result;
}

#include "iqk_flash_impl.h"
#include "fa/iqk_fa_templates.h"

namespace {
bool iqk_flash_attn_impl_nomask(int int_type_k, int int_type_v,
        int Dk, int Dv, int nq1, int nk1,
        int stride_q, int stride_k, int stride_v, int stride_qkv,
        const float * q, const void * k, const void * v,
        const float * sinksf, int sink_stride,
        float scale, float softcap, float * qkv,
        float * M, float * S, IQKRelBias * bias) {
    static thread_local std::vector<ggml_fp16_t> zero_mask;
    static thread_local std::vector<ggml_fp16_t> mask_pad;
    static thread_local std::vector<char> kv_pad;
    static thread_local int last_mask_nk1 = -1;

    const void * mask = nullptr;
    if (nk1%32 == 0) {
        const int n = std::max(nk1, 256);
        if ((int)zero_mask.size() < n) zero_mask.assign(n, 0);
        mask = zero_mask.data();
    } else {
        if (int_type_k < 0 || int_type_k >= GGML_TYPE_COUNT ||
            int_type_v < 0 || int_type_v >= GGML_TYPE_COUNT) return false;
        const auto type_k = ggml_type(int_type_k);
        const auto type_v = ggml_type(int_type_v);
        if (type_k == GGML_TYPE_Q8_0_R8 || type_v == GGML_TYPE_Q8_0_R8) return false;
        const int bs_k = ggml_blck_size(type_k);
        const int bs_v = ggml_blck_size(type_v);
        if (bs_k <= 0 || bs_v <= 0 || Dk%bs_k != 0 || Dv%bs_v != 0) return false;

        const int nk_pad = 32*((nk1 + 31)/32);
        const size_t row_k = ggml_row_size(type_k, Dk);
        const size_t row_v = ggml_row_size(type_v, Dv);
        kv_pad.resize(nk_pad*row_k + nk_pad*row_v + 127);
        auto kp = (char *)(((uintptr_t)kv_pad.data() + 63) & ~(uintptr_t)63);
        auto vp = (char *)(((uintptr_t)(kp + nk_pad*row_k) + 63) & ~(uintptr_t)63);
        if (stride_k == (int)row_k) {
            std::memcpy(kp, k, (size_t)nk1*row_k);
        } else {
            for (int i = 0; i < nk1; ++i) {
                std::memcpy(kp + i*row_k, (const char *)k + i*stride_k, row_k);
            }
        }
        if (stride_v == (int)row_v) {
            std::memcpy(vp, v, (size_t)nk1*row_v);
        } else {
            for (int i = 0; i < nk1; ++i) {
                std::memcpy(vp + i*row_v, (const char *)v + i*stride_v, row_v);
            }
        }
        std::memset(kp + nk1*row_k, 0, (nk_pad - nk1)*row_k);
        std::memset(vp + nk1*row_v, 0, (nk_pad - nk1)*row_v);
        if (last_mask_nk1 != nk1) {
            mask_pad.resize(nk_pad);
            std::memset(mask_pad.data(), 0, (size_t)nk1*sizeof(ggml_fp16_t));
            std::fill(mask_pad.begin() + nk1, mask_pad.end(), iqk_fp16_neg_inf);
            last_mask_nk1 = nk1;
        }
        k = kp;
        v = vp;
        nk1 = nk_pad;
        stride_k = (int)row_k;
        stride_v = (int)row_v;
        mask = mask_pad.data();
    }

    return iqk_flash_attn_impl(int_type_k, int_type_v, Dk, Dv, nq1, nk1,
            stride_q, stride_k, stride_v, 0, stride_qkv,
            q, k, v, mask, sinksf, sink_stride, scale, softcap, qkv, M, S, bias);
}
}

bool iqk_flash_attn_impl(int int_type_k,         // type of k
                         int int_type_v,         // type of v
                         int Dk,                 // K head size
                         int Dv,                 // V head size
                         int nq1,                // number of columns in q
                         int nk1,                // number of rows in k
                         int stride_q,           // distance between q columns in bytes
                         int stride_k,           // distance between k rows in bytes
                         int stride_v,           // distance between v rows in bytes
                         int stride_m,           // distance between mask rows (in bytes
                         int stride_qkv,         // distance between rows in mask (in bytes)
                         const float * q,        // q matrix.
                         const void  * k,        // k matrix. Assumed to be fp16, nq x nk elements
                         const void  * v,        // v matrix. Assumed to be fp16, nq x nk elements
                         const void  * mask,     // mask. If not null, assumed to be fp16. nq x nk elements
                         const float * sinksf,   // mask. If not null, assumed to be fp16. nq x nk elements
                         int      sink_stride,   // stride between sinks (used if sinksf is not null)
                         float         scale,    // scale applied before softmax
                         float         softcap,  // if > 0, a "soft-cap" operation is applied before softmax
                         float       * qkv,      // v*softmax(scale*(k*q))
                         float * M, float * S, IQKRelBias * bias) {

    if (nk1 <= 0) return false;
    if (!iqk_fa_shape_supported(Dk, Dv)) return false;

    if (bias && bias->rs) {
        if (!mask || nk1%32 != 0 || Dk != 128 || Dv != 128) return false;
        return iqk_fa_128_128_bias(int_type_k, int_type_v, nq1, nk1, stride_q, stride_k, stride_v, stride_m, stride_qkv,
                q, k, v, mask, scale, softcap, qkv, sinksf, sink_stride, M, S, bias);
    }

    if (mask && nk1%32 != 0) return false;

    if (!mask) {
        return iqk_flash_attn_impl_nomask(int_type_k, int_type_v, Dk, Dv, nq1, nk1,
                stride_q, stride_k, stride_v, stride_qkv, q, k, v,
                sinksf, sink_stride, scale, softcap, qkv, M, S, bias);
    }

    if (Dk == 576 && Dv == 512) {
        return iqk_fa_576_512(int_type_k, int_type_v, nq1, nk1, stride_q, stride_k, stride_v, stride_m, stride_qkv,
                q, k, v, mask, scale, softcap, qkv, sinksf, sink_stride, M, S);
    }
    if (Dk == 512 && Dv == 512) {
        return iqk_fa_512_512(int_type_k, int_type_v, nq1, nk1, stride_q, stride_k, stride_v, stride_m, stride_qkv,
                q, k, v, mask, scale, softcap, qkv, sinksf, sink_stride, M, S);
    }
    if (Dk == 320 && Dv == 256) {
        return iqk_fa_320_256(int_type_k, int_type_v, nq1, nk1, stride_q, stride_k, stride_v, stride_m, stride_qkv,
                q, k, v, mask, scale, softcap, qkv, sinksf, sink_stride, M, S);
    }

    if (Dk == 192 && Dv == 128) {
        return iqk_fa_192_128(int_type_k, int_type_v, nq1, nk1, stride_q, stride_k, stride_v, stride_m, stride_qkv,
                q, k, v, mask, scale, softcap, qkv, sinksf, sink_stride, M, S);
    }

    if (Dk == 192 && Dv == 192) {
        return iqk_fa_192_192(int_type_k, int_type_v, nq1, nk1, stride_q, stride_k, stride_v, stride_m, stride_qkv,
                q, k, v, mask, scale, softcap, qkv, sinksf, sink_stride, M, S);
    }

    if (Dk == 256 && Dv == 256) {
        return iqk_fa_256_256(int_type_k, int_type_v, nq1, nk1, stride_q, stride_k, stride_v, stride_m, stride_qkv,
                q, k, v, mask, scale, softcap, qkv, sinksf, sink_stride, M, S);
    }

    if (Dk == 128 && Dv == 128) {
        return iqk_fa_128_128(int_type_k, int_type_v, nq1, nk1, stride_q, stride_k, stride_v, stride_m, stride_qkv,
                q, k, v, mask, scale, softcap, qkv, sinksf, sink_stride, M, S);
    }

    if (Dk == 96 && Dv == 96) {
        return iqk_fa_96_96(int_type_k, int_type_v, nq1, nk1, stride_q, stride_k, stride_v, stride_m, stride_qkv,
                q, k, v, mask, scale, softcap, qkv, sinksf, sink_stride, M, S);
    }

    if (Dk == 80 && Dv == 80) {
        return iqk_fa_80_80(int_type_k, int_type_v, nq1, nk1, stride_q, stride_k, stride_v, stride_m, stride_qkv,
                q, k, v, mask, scale, softcap, qkv, sinksf, sink_stride, M, S);
    }

    if (Dk == 72 && Dv == 72) {
        return iqk_fa_72_72(int_type_k, int_type_v, nq1, nk1, stride_q, stride_k, stride_v, stride_m, stride_qkv,
                q, k, v, mask, scale, softcap, qkv, sinksf, sink_stride, M, S);
    }

    if (Dk == 64 && Dv == 64) {
        return iqk_fa_64_64(int_type_k, int_type_v, nq1, nk1, stride_q, stride_k, stride_v, stride_m, stride_qkv,
                q, k, v, mask, scale, softcap, qkv, sinksf, sink_stride, M, S);
    }

    return false;
}
#endif

namespace {
#ifdef __ARM_NEON
template <int head_dim>
void iqk_fused_delta_net_neon_impl(int n_heads, int gqa_ratio, int repeat_type, int n_tokens, int n_seqs,
        size_t vnb1, size_t vnb2, size_t vnb3,
        const float * q_data, const float * k_data, const float * v_data, const float * g_data, const float * beta_data,
        const float * state_in, float * out_data, float * state_out, float * saved_steps, int state_step_stride, int ith, int nth) {
    const int total_heads = n_heads * n_seqs;
    const int heads_per_thread = (total_heads + nth - 1) / nth;
    const int h_start = ith * heads_per_thread;
    const int h_end = (h_start + heads_per_thread < total_heads) ? h_start + heads_per_thread : total_heads;

    static_assert(head_dim % 4 == 0);

    const float scale = 1.0f / sqrtf((float) head_dim);

    float v_new_buf[head_dim];
    float v_prime[head_dim], out_val[head_dim];

    float32x4x4_t vs4[4];

    for (int h_idx = h_start; h_idx < h_end; ++h_idx) {
        const int batch_idx = h_idx / n_heads;
        const int head_idx  = h_idx % n_heads;
        const int head_idx_kq = repeat_type == 0 ? head_idx / gqa_ratio : head_idx % (n_heads/gqa_ratio);

        const int qkv_head_offset_kq  = batch_idx * (head_dim * n_tokens * n_heads/gqa_ratio) + head_idx_kq * (head_dim * n_tokens);
        const int qkv_token_stride    = head_dim;
        const int g_batch_offset      = batch_idx * n_tokens * n_heads;
        const int state_head_offset   = batch_idx * (head_dim * head_dim * n_heads) + head_idx * (head_dim * head_dim);
        const int out_head_offset     = batch_idx * (head_dim * n_heads * n_tokens) + head_idx * head_dim;
        const int out_token_stride    = head_dim * n_heads;

        float * state = state_out + state_head_offset;
        if (state_out != state_in) {
            for (int i = 0; i < head_dim * head_dim; ++i) {
                state[i] = state_in[state_head_offset + i];
            }
        }

        for (int t = 0; t < n_tokens; ++t) {
            const float * q_t = q_data + qkv_head_offset_kq + t * qkv_token_stride;
            const float * k_t = k_data + qkv_head_offset_kq + t * qkv_token_stride;
            const float * v_t = v_data + batch_idx * vnb3 + head_idx * vnb2 + t * vnb1;

            const float g_val    = g_data[g_batch_offset + t * n_heads + head_idx];
            const float beta_raw = beta_data[g_batch_offset + t * n_heads + head_idx];

            float kq_sum    = 0.0f;
            auto vqksum = vdupq_n_f32(0.0f);
            for (int i = 0; i < head_dim; i += 4) {
                auto vq = vld1q_f32(q_t + i);
                auto vk = vld1q_f32(k_t + i);
                vqksum = vfmaq_f32(vqksum, vq, vk);
            }
            kq_sum = vaddvq_f32(vqksum);

            const float beta_val = 1.0f / (1.0f + expf(-beta_raw));
            const float decay    = expf(fminf(g_val, 50.0f));

            float attn_score = kq_sum * scale;

            float * out_t = out_data + out_head_offset + t * out_token_stride;

            std::memset(v_prime, 0, head_dim*sizeof(float));
            std::memset(out_val, 0, head_dim*sizeof(float));
            for (int col = 0; col < head_dim; ++col) {
                const float k_col = k_t[col];
                const float q_col = q_t[col];
                for (int row = 0; row < head_dim; ++row) {
                    const float s = state[row + col * head_dim];
                    v_prime[row] += s * k_col;
                    out_val[row] += s * q_col;
                }
            }
            for (int row = 0; row < head_dim; ++row) {
                const float v_new = v_t[row] * beta_val - v_prime[row] * beta_val * decay;
                v_new_buf[row] = v_new;
                out_t[row] = out_val[row] * decay * scale + v_new * attn_score;
            }

            auto vd = vdupq_n_f32(decay);
            auto vmin = vdupq_n_f32(-1e6f);
            auto vmax = vdupq_n_f32( 1e6f);
            for (int col = 0; col < head_dim; col += 4) {
                auto vk = vld1q_f32(k_t + col);
                for (int row = 0; row < head_dim; row += 16) {
                    for (int k = 0; k < 4; ++k) {
                        vs4[k] = vld1q_f32_x4(state + (col + k)*head_dim + row);
                        for (int j = 0; j < 4; ++j) vs4[k].val[j] = vmulq_f32(vs4[k].val[j], vd);
                    }
                    auto vn = vld1q_f32_x4(v_new_buf + row);
                    for (int j = 0; j < 4; ++j) {
                        vs4[0].val[j] = vfmaq_laneq_f32(vs4[0].val[j], vn.val[j], vk, 0);
                        vs4[1].val[j] = vfmaq_laneq_f32(vs4[1].val[j], vn.val[j], vk, 1);
                        vs4[2].val[j] = vfmaq_laneq_f32(vs4[2].val[j], vn.val[j], vk, 2);
                        vs4[3].val[j] = vfmaq_laneq_f32(vs4[3].val[j], vn.val[j], vk, 3);
                    }
                    for (int k = 0; k < 4; ++k) {
                        for (int j = 0; j < 4; ++j) {
                            vs4[k].val[j] = vmaxq_f32(vminq_f32(vs4[k].val[j], vmax), vmin);
                        }
                        vst1q_f32_x4(state + (col + k)*head_dim + row, vs4[k]);
                    }
                }
            }

            if (saved_steps && t + 1 < n_tokens) {
                float * this_state = saved_steps + state_head_offset + t * state_step_stride;
                std::memcpy(this_state, state, head_dim * head_dim * sizeof(float));
            }
        }
    }
}
#endif
#if defined __AVX2__ && !defined __AVX512F__
// AVX2 single-token register-resident tile (16 or 32 rows) for partial-head shard slices:
// Keeps vp/ov/vn in YMM registers with zero stack traffic and 2-instruction vmin/vmax clamping.
#ifdef GGML_NUMA_SHARD
template <int head_dim, int kTile>
static inline void iqk_delta_net_avx2_t1_tile(
        const float * q_t, const float * k_t, const float * v_t,
        float beta_val, float decay, float attn_score, float scale,
        const float * state_in, float * out_t, float * state_out) {
    static_assert(kTile == 16 || kTile == 32);
    constexpr int nvec = kTile / 8;

    __m256 vp[nvec], ov[nvec];
    for (int j = 0; j < nvec; ++j) {
        vp[j] = _mm256_setzero_ps();
        ov[j] = _mm256_setzero_ps();
    }
    for (int col = 0; col < head_dim; ++col) {
        const __m256 vk = _mm256_set1_ps(k_t[col]);
        const __m256 vq = _mm256_set1_ps(q_t[col]);
        const float * scol = state_in + col * head_dim;
        for (int j = 0; j < nvec; ++j) {
            const __m256 s = _mm256_loadu_ps(scol + 8 * j);
            vp[j] = _mm256_fmadd_ps(s, vk, vp[j]);
            ov[j] = _mm256_fmadd_ps(s, vq, ov[j]);
        }
    }

    const __m256 c1 = _mm256_set1_ps(beta_val);
    const __m256 c2 = _mm256_set1_ps(beta_val * decay);
    const __m256 c3 = _mm256_set1_ps(decay * scale);
    const __m256 c4 = _mm256_set1_ps(attn_score);
    __m256 vn[nvec];
    for (int j = 0; j < nvec; ++j) {
        const __m256 v = _mm256_loadu_ps(v_t + 8 * j);
        vn[j] = _mm256_sub_ps(_mm256_mul_ps(v, c1), _mm256_mul_ps(vp[j], c2));
        const __m256 o = _mm256_fmadd_ps(vn[j], c4, _mm256_mul_ps(ov[j], c3));
        _mm256_storeu_ps(out_t + 8 * j, o);
    }

    const __m256 vd   = _mm256_set1_ps(decay);
    const __m256 vmin = _mm256_set1_ps(-1e6f);
    const __m256 vmax = _mm256_set1_ps( 1e6f);
    for (int col = 0; col < head_dim; ++col) {
        const __m256 vk = _mm256_set1_ps(k_t[col]);
        const float * sin_col  = state_in  + col * head_dim;
        float       * sout_col = state_out + col * head_dim;
        for (int j = 0; j < nvec; ++j) {
            __m256 vs = _mm256_loadu_ps(sin_col + 8 * j);
            vs = _mm256_fmadd_ps(vn[j], vk, _mm256_mul_ps(vs, vd));
            vs = _mm256_max_ps(vmin, _mm256_min_ps(vmax, vs));
            _mm256_storeu_ps(sout_col + 8 * j, vs);
        }
    }
}
#endif

// AVX2 whole-head single-token 4-column blocked linear streaming kernel:
// Streams the entire head linearly in 2 passes (preserving DRAM stream prefetching on cold state),
// cuts L1 vp/ov/vn traffic 4x vs single-column loops, and stays within 11 YMM registers (zero spills).
template <int head_dim>
static inline void iqk_delta_net_avx2_t1_full_head(
        const float * q_t, const float * k_t, const float * v_t,
        float beta_val, float decay, float attn_score, float scale,
        const float * state_in, float * out_t, float * state_out) {
    static_assert(head_dim % 8 == 0 && head_dim % 4 == 0);
    alignas(32) float vp[head_dim], ov[head_dim], vn[head_dim];

    // Pass 1: 4-column blocked linear stream (11 YMM live)
    {
        const __m256 vk0 = _mm256_set1_ps(k_t[0]);
        const __m256 vk1 = _mm256_set1_ps(k_t[1]);
        const __m256 vk2 = _mm256_set1_ps(k_t[2]);
        const __m256 vk3 = _mm256_set1_ps(k_t[3]);
        const __m256 vq0 = _mm256_set1_ps(q_t[0]);
        const __m256 vq1 = _mm256_set1_ps(q_t[1]);
        const __m256 vq2 = _mm256_set1_ps(q_t[2]);
        const __m256 vq3 = _mm256_set1_ps(q_t[3]);
        const float * s0 = state_in + 0 * head_dim;
        const float * s1 = state_in + 1 * head_dim;
        const float * s2 = state_in + 2 * head_dim;
        const float * s3 = state_in + 3 * head_dim;
        for (int r = 0; r < head_dim; r += 8) {
            __m256 s   = _mm256_loadu_ps(s0 + r);
            __m256 avp = _mm256_mul_ps(s, vk0);
            __m256 aov = _mm256_mul_ps(s, vq0);
            s = _mm256_loadu_ps(s1 + r); avp = _mm256_fmadd_ps(s, vk1, avp); aov = _mm256_fmadd_ps(s, vq1, aov);
            s = _mm256_loadu_ps(s2 + r); avp = _mm256_fmadd_ps(s, vk2, avp); aov = _mm256_fmadd_ps(s, vq2, aov);
            s = _mm256_loadu_ps(s3 + r); avp = _mm256_fmadd_ps(s, vk3, avp); aov = _mm256_fmadd_ps(s, vq3, aov);
            _mm256_store_ps(vp + r, avp);
            _mm256_store_ps(ov + r, aov);
        }
    }
    for (int col = 4; col < head_dim; col += 4) {
        const __m256 vk0 = _mm256_set1_ps(k_t[col + 0]);
        const __m256 vk1 = _mm256_set1_ps(k_t[col + 1]);
        const __m256 vk2 = _mm256_set1_ps(k_t[col + 2]);
        const __m256 vk3 = _mm256_set1_ps(k_t[col + 3]);
        const __m256 vq0 = _mm256_set1_ps(q_t[col + 0]);
        const __m256 vq1 = _mm256_set1_ps(q_t[col + 1]);
        const __m256 vq2 = _mm256_set1_ps(q_t[col + 2]);
        const __m256 vq3 = _mm256_set1_ps(q_t[col + 3]);
        const float * s0 = state_in + (col + 0) * head_dim;
        const float * s1 = state_in + (col + 1) * head_dim;
        const float * s2 = state_in + (col + 2) * head_dim;
        const float * s3 = state_in + (col + 3) * head_dim;
        for (int r = 0; r < head_dim; r += 8) {
            __m256 avp = _mm256_load_ps(vp + r);
            __m256 aov = _mm256_load_ps(ov + r);
            __m256 s;
            s = _mm256_loadu_ps(s0 + r); avp = _mm256_fmadd_ps(s, vk0, avp); aov = _mm256_fmadd_ps(s, vq0, aov);
            s = _mm256_loadu_ps(s1 + r); avp = _mm256_fmadd_ps(s, vk1, avp); aov = _mm256_fmadd_ps(s, vq1, aov);
            s = _mm256_loadu_ps(s2 + r); avp = _mm256_fmadd_ps(s, vk2, avp); aov = _mm256_fmadd_ps(s, vq2, aov);
            s = _mm256_loadu_ps(s3 + r); avp = _mm256_fmadd_ps(s, vk3, avp); aov = _mm256_fmadd_ps(s, vq3, aov);
            _mm256_store_ps(vp + r, avp);
            _mm256_store_ps(ov + r, aov);
        }
    }

    const __m256 c1 = _mm256_set1_ps(beta_val);
    const __m256 c2 = _mm256_set1_ps(beta_val * decay);
    const __m256 c3 = _mm256_set1_ps(decay * scale);
    const __m256 c4 = _mm256_set1_ps(attn_score);
    for (int r = 0; r < head_dim; r += 8) {
        const __m256 vv   = _mm256_loadu_ps(v_t + r);
        const __m256 vnew = _mm256_sub_ps(_mm256_mul_ps(vv, c1), _mm256_mul_ps(_mm256_load_ps(vp + r), c2));
        _mm256_store_ps(vn + r, vnew);
        _mm256_storeu_ps(out_t + r, _mm256_fmadd_ps(vnew, c4, _mm256_mul_ps(_mm256_load_ps(ov + r), c3)));
    }

    // Pass 2: 4-column blocked linear stream (9 YMM live, 2-insn vmin/vmax clamp)
    const __m256 vd   = _mm256_set1_ps(decay);
    const __m256 vmin = _mm256_set1_ps(-1e6f);
    const __m256 vmax = _mm256_set1_ps( 1e6f);
    for (int col = 0; col < head_dim; col += 4) {
        const __m256 vk0 = _mm256_set1_ps(k_t[col + 0]);
        const __m256 vk1 = _mm256_set1_ps(k_t[col + 1]);
        const __m256 vk2 = _mm256_set1_ps(k_t[col + 2]);
        const __m256 vk3 = _mm256_set1_ps(k_t[col + 3]);
        const float * in0 = state_in  + (col + 0) * head_dim;
        const float * in1 = state_in  + (col + 1) * head_dim;
        const float * in2 = state_in  + (col + 2) * head_dim;
        const float * in3 = state_in  + (col + 3) * head_dim;
        float       * o0  = state_out + (col + 0) * head_dim;
        float       * o1  = state_out + (col + 1) * head_dim;
        float       * o2  = state_out + (col + 2) * head_dim;
        float       * o3  = state_out + (col + 3) * head_dim;
        for (int r = 0; r < head_dim; r += 8) {
            const __m256 vnew = _mm256_load_ps(vn + r);
            __m256 vs;
            vs = _mm256_fmadd_ps(vnew, vk0, _mm256_mul_ps(_mm256_loadu_ps(in0 + r), vd));
            _mm256_storeu_ps(o0 + r, _mm256_max_ps(vmin, _mm256_min_ps(vmax, vs)));
            vs = _mm256_fmadd_ps(vnew, vk1, _mm256_mul_ps(_mm256_loadu_ps(in1 + r), vd));
            _mm256_storeu_ps(o1 + r, _mm256_max_ps(vmin, _mm256_min_ps(vmax, vs)));
            vs = _mm256_fmadd_ps(vnew, vk2, _mm256_mul_ps(_mm256_loadu_ps(in2 + r), vd));
            _mm256_storeu_ps(o2 + r, _mm256_max_ps(vmin, _mm256_min_ps(vmax, vs)));
            vs = _mm256_fmadd_ps(vnew, vk3, _mm256_mul_ps(_mm256_loadu_ps(in3 + r), vd));
            _mm256_storeu_ps(o3 + r, _mm256_max_ps(vmin, _mm256_min_ps(vmax, vs)));
        }
    }
}

// AVX2 whole-head contiguous streaming path for checkpoint-saving MTP (saved_steps != nullptr):
// Streams columns linearly without stride gaps (preventing strided RFO misses into saved_steps),
// blocks 4 columns in Pass 1 / final Pass 2 and 2 columns in the fused Pass 2 + Save + Pass 1 loop
// so every inner loop stays within 16 YMM registers with zero spills and minimal L1 accumulator traffic.
template <int head_dim>
static inline void iqk_delta_net_avx2_full_head_saved(
        int n_tokens, int n_heads, int head_idx, size_t vnb1, int out_token_stride,
        const float * q_head, const float * k_head, const float * v_head,
        const float * g_batch, const float * beta_batch, float scale,
        const float * state_in, float * out_head, float * state_out,
        float * saved_head, size_t state_step_stride) {
    static_assert(head_dim % 8 == 0 && head_dim % 4 == 0);
    alignas(32) float vp[head_dim], ov[head_dim], vn[head_dim];

    // t = 0 Pass 1: 4-column blocked linear stream (11 YMM live, 4x fewer vp/ov stores)
    {
        const float * q0 = q_head;
        const float * k0 = k_head;
        for (int col = 0; col < head_dim; col += 4) {
            const __m256 vk0 = _mm256_set1_ps(k0[col + 0]);
            const __m256 vk1 = _mm256_set1_ps(k0[col + 1]);
            const __m256 vk2 = _mm256_set1_ps(k0[col + 2]);
            const __m256 vk3 = _mm256_set1_ps(k0[col + 3]);
            const __m256 vq0 = _mm256_set1_ps(q0[col + 0]);
            const __m256 vq1 = _mm256_set1_ps(q0[col + 1]);
            const __m256 vq2 = _mm256_set1_ps(q0[col + 2]);
            const __m256 vq3 = _mm256_set1_ps(q0[col + 3]);
            const float * s0 = state_in + (col + 0) * head_dim;
            const float * s1 = state_in + (col + 1) * head_dim;
            const float * s2 = state_in + (col + 2) * head_dim;
            const float * s3 = state_in + (col + 3) * head_dim;
            for (int r = 0; r < head_dim; r += 8) {
                __m256 avp = (col == 0) ? _mm256_setzero_ps() : _mm256_load_ps(vp + r);
                __m256 aov = (col == 0) ? _mm256_setzero_ps() : _mm256_load_ps(ov + r);
                __m256 s;
                s = _mm256_loadu_ps(s0 + r); avp = _mm256_fmadd_ps(s, vk0, avp); aov = _mm256_fmadd_ps(s, vq0, aov);
                s = _mm256_loadu_ps(s1 + r); avp = _mm256_fmadd_ps(s, vk1, avp); aov = _mm256_fmadd_ps(s, vq1, aov);
                s = _mm256_loadu_ps(s2 + r); avp = _mm256_fmadd_ps(s, vk2, avp); aov = _mm256_fmadd_ps(s, vq2, aov);
                s = _mm256_loadu_ps(s3 + r); avp = _mm256_fmadd_ps(s, vk3, avp); aov = _mm256_fmadd_ps(s, vq3, aov);
                _mm256_store_ps(vp + r, avp);
                _mm256_store_ps(ov + r, aov);
            }
        }
    }

    for (int t = 0; t < n_tokens; ++t) {
        const float g_val    = g_batch[(size_t) t * n_heads + head_idx];
        const float beta_raw = beta_batch[(size_t) t * n_heads + head_idx];
        const float beta_val = 1.0f / (1.0f + expf(-beta_raw));
        const float decay    = expf(g_val < 50.0f ? g_val : 50.0f);

        const float * q_t = q_head + (size_t) t * head_dim;
        const float * k_t = k_head + (size_t) t * head_dim;
        __m256 vqksum = _mm256_setzero_ps();
        for (int i = 0; i < head_dim; i += 8) {
            vqksum = _mm256_fmadd_ps(_mm256_loadu_ps(k_t + i), _mm256_loadu_ps(q_t + i), vqksum);
        }
        const float attn_score = hsum_float_8(vqksum) * scale;

        const __m256 c1 = _mm256_set1_ps(beta_val);
        const __m256 c2 = _mm256_set1_ps(beta_val * decay);
        const __m256 c3 = _mm256_set1_ps(decay * scale);
        const __m256 c4 = _mm256_set1_ps(attn_score);

        const float * v_t   = v_head + (size_t) t * vnb1;
        float       * out_t = out_head + (size_t) t * out_token_stride;
        for (int r = 0; r < head_dim; r += 8) {
            const __m256 vv   = _mm256_loadu_ps(v_t + r);
            const __m256 vnew = _mm256_sub_ps(_mm256_mul_ps(vv, c1), _mm256_mul_ps(_mm256_load_ps(vp + r), c2));
            _mm256_store_ps(vn + r, vnew);
            _mm256_storeu_ps(out_t + r, _mm256_fmadd_ps(vnew, c4, _mm256_mul_ps(_mm256_load_ps(ov + r), c3)));
        }

        const float * s_src = (t == 0) ? state_in : state_out;
        const __m256 vd   = _mm256_set1_ps(decay);
        const __m256 vmin = _mm256_set1_ps(-1e6f);
        const __m256 vmax = _mm256_set1_ps( 1e6f);

        if (t + 1 < n_tokens) {
            const float * k_next = k_t + head_dim;
            const float * q_next = q_t + head_dim;
            float * sav_t = saved_head + (size_t) t * state_step_stride;

            // 2-column blocked fused Pass 2(t) + saved_steps[t] + Pass 1(t+1) (13 YMM live)
            for (int col = 0; col < head_dim; col += 2) {
                const __m256 vk0  = _mm256_set1_ps(k_t[col + 0]);
                const __m256 vk1  = _mm256_set1_ps(k_t[col + 1]);
                const __m256 vkn0 = _mm256_set1_ps(k_next[col + 0]);
                const __m256 vkn1 = _mm256_set1_ps(k_next[col + 1]);
                const __m256 vqn0 = _mm256_set1_ps(q_next[col + 0]);
                const __m256 vqn1 = _mm256_set1_ps(q_next[col + 1]);
                const float * in0 = s_src     + (col + 0) * head_dim;
                const float * in1 = s_src     + (col + 1) * head_dim;
                float       * o0  = state_out + (col + 0) * head_dim;
                float       * o1  = state_out + (col + 1) * head_dim;
                float       * sv0 = sav_t     + (col + 0) * head_dim;
                float       * sv1 = sav_t     + (col + 1) * head_dim;
                for (int r = 0; r < head_dim; r += 8) {
                    const __m256 vnew = _mm256_load_ps(vn + r);
                    __m256 avp = (col == 0) ? _mm256_setzero_ps() : _mm256_load_ps(vp + r);
                    __m256 aov = (col == 0) ? _mm256_setzero_ps() : _mm256_load_ps(ov + r);

                    __m256 vs = _mm256_fmadd_ps(vnew, vk0, _mm256_mul_ps(_mm256_loadu_ps(in0 + r), vd));
                    vs = _mm256_max_ps(vmin, _mm256_min_ps(vmax, vs));
                    _mm256_storeu_ps(o0  + r, vs);
                    _mm256_storeu_ps(sv0 + r, vs);
                    avp = _mm256_fmadd_ps(vs, vkn0, avp);
                    aov = _mm256_fmadd_ps(vs, vqn0, aov);

                    vs = _mm256_fmadd_ps(vnew, vk1, _mm256_mul_ps(_mm256_loadu_ps(in1 + r), vd));
                    vs = _mm256_max_ps(vmin, _mm256_min_ps(vmax, vs));
                    _mm256_storeu_ps(o1  + r, vs);
                    _mm256_storeu_ps(sv1 + r, vs);
                    avp = _mm256_fmadd_ps(vs, vkn1, avp);
                    aov = _mm256_fmadd_ps(vs, vqn1, aov);

                    _mm256_store_ps(vp + r, avp);
                    _mm256_store_ps(ov + r, aov);
                }
            }
        } else {
            // Final Pass 2: 4-column blocked linear stream (9 YMM live, 4x fewer vn L1 loads)
            for (int col = 0; col < head_dim; col += 4) {
                const __m256 vk0 = _mm256_set1_ps(k_t[col + 0]);
                const __m256 vk1 = _mm256_set1_ps(k_t[col + 1]);
                const __m256 vk2 = _mm256_set1_ps(k_t[col + 2]);
                const __m256 vk3 = _mm256_set1_ps(k_t[col + 3]);
                const float * in0 = s_src     + (col + 0) * head_dim;
                const float * in1 = s_src     + (col + 1) * head_dim;
                const float * in2 = s_src     + (col + 2) * head_dim;
                const float * in3 = s_src     + (col + 3) * head_dim;
                float       * o0  = state_out + (col + 0) * head_dim;
                float       * o1  = state_out + (col + 1) * head_dim;
                float       * o2  = state_out + (col + 2) * head_dim;
                float       * o3  = state_out + (col + 3) * head_dim;
                for (int r = 0; r < head_dim; r += 8) {
                    const __m256 vnew = _mm256_load_ps(vn + r);
                    __m256 vs;
                    vs = _mm256_fmadd_ps(vnew, vk0, _mm256_mul_ps(_mm256_loadu_ps(in0 + r), vd));
                    _mm256_storeu_ps(o0 + r, _mm256_max_ps(vmin, _mm256_min_ps(vmax, vs)));
                    vs = _mm256_fmadd_ps(vnew, vk1, _mm256_mul_ps(_mm256_loadu_ps(in1 + r), vd));
                    _mm256_storeu_ps(o1 + r, _mm256_max_ps(vmin, _mm256_min_ps(vmax, vs)));
                    vs = _mm256_fmadd_ps(vnew, vk2, _mm256_mul_ps(_mm256_loadu_ps(in2 + r), vd));
                    _mm256_storeu_ps(o2 + r, _mm256_max_ps(vmin, _mm256_min_ps(vmax, vs)));
                    vs = _mm256_fmadd_ps(vnew, vk3, _mm256_mul_ps(_mm256_loadu_ps(in3 + r), vd));
                    _mm256_storeu_ps(o3 + r, _mm256_max_ps(vmin, _mm256_min_ps(vmax, vs)));
                }
            }
        }
    }
}

// AVX2 multi-token 16-row (64 B cache-line) L1-tiled kernel:
// - Keeps the 16 x head_dim slice contiguous in L1 (4-8 KiB, avoiding 512 B stride L1d set conflicts).
// - Fuses state update for token t, optional saved_steps write, and matvec for token t + 1 into one pass.
// - Fits all live vectors in 14 YMM registers (zero stack spills).
template <int head_dim>
static inline void iqk_delta_net_avx2_multi_tile16(
        int chunk_len, bool save_last_step, size_t vnb1, int out_token_stride,
        const float * q_head, const float * k_head, const float * v_head,
        const float * beta_arr, const float * decay_arr, const float * attn_arr,
        float scale, const float * state_in, float * out_head, float * state_out,
        float * saved_head, size_t state_step_stride, float * S) {
    constexpr int kTile = 16;

    __m256 vp0 = _mm256_setzero_ps(), vp1 = _mm256_setzero_ps();
    __m256 ov0 = _mm256_setzero_ps(), ov1 = _mm256_setzero_ps();
    for (int col = 0; col < head_dim; ++col) {
        const __m256 vk = _mm256_set1_ps(k_head[col]);
        const __m256 vq = _mm256_set1_ps(q_head[col]);
        const float * sin_col = state_in + col * head_dim;
        float       * scol    = S + col * kTile;
        const __m256 s0 = _mm256_loadu_ps(sin_col + 0);
        const __m256 s1 = _mm256_loadu_ps(sin_col + 8);
        _mm256_store_ps(scol + 0, s0);
        _mm256_store_ps(scol + 8, s1);
        vp0 = _mm256_fmadd_ps(s0, vk, vp0);
        vp1 = _mm256_fmadd_ps(s1, vk, vp1);
        ov0 = _mm256_fmadd_ps(s0, vq, ov0);
        ov1 = _mm256_fmadd_ps(s1, vq, ov1);
    }

    const __m256 vmin = _mm256_set1_ps(-1e6f);
    const __m256 vmax = _mm256_set1_ps( 1e6f);

    for (int t = 0; t + 1 < chunk_len; ++t) {
        const float beta_val   = beta_arr[t];
        const float decay      = decay_arr[t];
        const float attn_score = attn_arr[t];

        const __m256 c1 = _mm256_set1_ps(beta_val);
        const __m256 c2 = _mm256_set1_ps(beta_val * decay);
        const __m256 c3 = _mm256_set1_ps(decay * scale);
        const __m256 c4 = _mm256_set1_ps(attn_score);

        const float * v_t   = v_head + (size_t) t * vnb1;
        float       * out_t = out_head + (size_t) t * out_token_stride;
        const __m256 vn0 = _mm256_sub_ps(_mm256_mul_ps(_mm256_loadu_ps(v_t + 0), c1), _mm256_mul_ps(vp0, c2));
        const __m256 vn1 = _mm256_sub_ps(_mm256_mul_ps(_mm256_loadu_ps(v_t + 8), c1), _mm256_mul_ps(vp1, c2));
        _mm256_storeu_ps(out_t + 0, _mm256_fmadd_ps(vn0, c4, _mm256_mul_ps(ov0, c3)));
        _mm256_storeu_ps(out_t + 8, _mm256_fmadd_ps(vn1, c4, _mm256_mul_ps(ov1, c3)));

        const float * k_t    = k_head + (size_t) t * head_dim;
        const float * k_next = k_t + head_dim;
        const float * q_next = q_head + (size_t) (t + 1) * head_dim;
        const __m256 vd = _mm256_set1_ps(decay);

        vp0 = _mm256_setzero_ps();
        vp1 = _mm256_setzero_ps();
        ov0 = _mm256_setzero_ps();
        ov1 = _mm256_setzero_ps();

        if (saved_head) {
            float * sav_t = saved_head + (size_t) t * state_step_stride;
            for (int col = 0; col < head_dim; ++col) {
                const __m256 vk  = _mm256_set1_ps(k_t[col]);
                const __m256 vkn = _mm256_set1_ps(k_next[col]);
                const __m256 vqn = _mm256_set1_ps(q_next[col]);
                float * scol = S + col * kTile;
                float * dcol = sav_t + col * head_dim;
                __m256 s0 = _mm256_load_ps(scol + 0);
                __m256 s1 = _mm256_load_ps(scol + 8);
                s0 = _mm256_fmadd_ps(vn0, vk, _mm256_mul_ps(s0, vd));
                s1 = _mm256_fmadd_ps(vn1, vk, _mm256_mul_ps(s1, vd));
                s0 = _mm256_max_ps(vmin, _mm256_min_ps(vmax, s0));
                s1 = _mm256_max_ps(vmin, _mm256_min_ps(vmax, s1));
                _mm256_store_ps(scol + 0, s0);
                _mm256_store_ps(scol + 8, s1);
                _mm256_storeu_ps(dcol + 0, s0);
                _mm256_storeu_ps(dcol + 8, s1);
                vp0 = _mm256_fmadd_ps(s0, vkn, vp0);
                vp1 = _mm256_fmadd_ps(s1, vkn, vp1);
                ov0 = _mm256_fmadd_ps(s0, vqn, ov0);
                ov1 = _mm256_fmadd_ps(s1, vqn, ov1);
            }
        } else {
            for (int col = 0; col < head_dim; ++col) {
                const __m256 vk  = _mm256_set1_ps(k_t[col]);
                const __m256 vkn = _mm256_set1_ps(k_next[col]);
                const __m256 vqn = _mm256_set1_ps(q_next[col]);
                float * scol = S + col * kTile;
                __m256 s0 = _mm256_load_ps(scol + 0);
                __m256 s1 = _mm256_load_ps(scol + 8);
                s0 = _mm256_fmadd_ps(vn0, vk, _mm256_mul_ps(s0, vd));
                s1 = _mm256_fmadd_ps(vn1, vk, _mm256_mul_ps(s1, vd));
                s0 = _mm256_max_ps(vmin, _mm256_min_ps(vmax, s0));
                s1 = _mm256_max_ps(vmin, _mm256_min_ps(vmax, s1));
                _mm256_store_ps(scol + 0, s0);
                _mm256_store_ps(scol + 8, s1);
                vp0 = _mm256_fmadd_ps(s0, vkn, vp0);
                vp1 = _mm256_fmadd_ps(s1, vkn, vp1);
                ov0 = _mm256_fmadd_ps(s0, vqn, ov0);
                ov1 = _mm256_fmadd_ps(s1, vqn, ov1);
            }
        }
    }

    const int t = chunk_len - 1;
    const float beta_val   = beta_arr[t];
    const float decay      = decay_arr[t];
    const float attn_score = attn_arr[t];

    const __m256 c1 = _mm256_set1_ps(beta_val);
    const __m256 c2 = _mm256_set1_ps(beta_val * decay);
    const __m256 c3 = _mm256_set1_ps(decay * scale);
    const __m256 c4 = _mm256_set1_ps(attn_score);

    const float * v_t   = v_head + (size_t) t * vnb1;
    float       * out_t = out_head + (size_t) t * out_token_stride;
    const __m256 vn0 = _mm256_sub_ps(_mm256_mul_ps(_mm256_loadu_ps(v_t + 0), c1), _mm256_mul_ps(vp0, c2));
    const __m256 vn1 = _mm256_sub_ps(_mm256_mul_ps(_mm256_loadu_ps(v_t + 8), c1), _mm256_mul_ps(vp1, c2));
    _mm256_storeu_ps(out_t + 0, _mm256_fmadd_ps(vn0, c4, _mm256_mul_ps(ov0, c3)));
    _mm256_storeu_ps(out_t + 8, _mm256_fmadd_ps(vn1, c4, _mm256_mul_ps(ov1, c3)));

    const float * k_t = k_head + (size_t) t * head_dim;
    const __m256 vd   = _mm256_set1_ps(decay);
    float * sav_last  = (saved_head && save_last_step) ? saved_head + (size_t) t * state_step_stride : nullptr;
    for (int col = 0; col < head_dim; ++col) {
        const __m256 vk = _mm256_set1_ps(k_t[col]);
        const float * scol     = S + col * kTile;
        float       * sout_col = state_out + col * head_dim;
        __m256 s0 = _mm256_load_ps(scol + 0);
        __m256 s1 = _mm256_load_ps(scol + 8);
        s0 = _mm256_fmadd_ps(vn0, vk, _mm256_mul_ps(s0, vd));
        s1 = _mm256_fmadd_ps(vn1, vk, _mm256_mul_ps(s1, vd));
        s0 = _mm256_max_ps(vmin, _mm256_min_ps(vmax, s0));
        s1 = _mm256_max_ps(vmin, _mm256_min_ps(vmax, s1));
        _mm256_storeu_ps(sout_col + 0, s0);
        _mm256_storeu_ps(sout_col + 8, s1);
        if (sav_last) {
            float * dcol = sav_last + col * head_dim;
            _mm256_storeu_ps(dcol + 0, s0);
            _mm256_storeu_ps(dcol + 8, s1);
        }
    }
}

// Non-shard whole-head AVX2 single-token path: owns complete heads so threads on different NUMA
// nodes (e.g. --numa distribute round-robin ith % n_nodes) never split a head or share 4 KiB pages,
// and streams each head linearly in 2 passes (4-column blocked).
template <int head_dim>
IQK_NOINLINE void iqk_fused_delta_net_avx2_whole_t1(int n_heads, int gqa_ratio, int repeat_type, int n_seqs,
        size_t vnb2, size_t vnb3,
        const float * q_data, const float * k_data, const float * v_data, const float * g_data, const float * beta_data,
        const float * state_in, float * out_data, float * state_out, int ith, int nth) {
    const int total_heads = n_heads * n_seqs;
    const int heads_per_thread = (total_heads + nth - 1) / nth;
    const int h_start = ith * heads_per_thread;
    const int h_end   = std::min(total_heads, h_start + heads_per_thread);
    if (h_start >= h_end) {
        return;
    }

    const float scale = 1.0f / sqrtf((float) head_dim);

    for (int h_idx = h_start; h_idx < h_end; ++h_idx) {
        const int batch_idx   = h_idx / n_heads;
        const int head_idx    = h_idx % n_heads;
        const int head_idx_kq = repeat_type == 0 ? head_idx / gqa_ratio : head_idx % (n_heads / gqa_ratio);

        const size_t qkv_head_offset_kq = (size_t) batch_idx * (head_dim * (n_heads / gqa_ratio))
                                        + (size_t) head_idx_kq * head_dim;
        const size_t g_batch_offset     = (size_t) batch_idx * n_heads;
        const size_t state_head_offset  = (size_t) batch_idx * (head_dim * head_dim * n_heads)
                                        + (size_t) head_idx * (head_dim * head_dim);
        const size_t out_head_offset    = (size_t) batch_idx * (head_dim * n_heads)
                                        + (size_t) head_idx * head_dim;

        const float * q_head = q_data + qkv_head_offset_kq;
        const float * k_head = k_data + qkv_head_offset_kq;
        const float * v_head = v_data + (size_t) batch_idx * vnb3 + (size_t) head_idx * vnb2;
        const float * sin_p  = state_in + state_head_offset;
        float       * sout_p = state_out + state_head_offset;
        float       * out_p  = out_data + out_head_offset;

        const float g_val    = g_data[g_batch_offset + head_idx];
        const float beta_raw = beta_data[g_batch_offset + head_idx];
        const float beta_val = 1.0f / (1.0f + expf(-beta_raw));
        const float decay    = expf(g_val < 50.0f ? g_val : 50.0f);

        __m256 vqksum = _mm256_setzero_ps();
        for (int i = 0; i < head_dim; i += 8) {
            vqksum = _mm256_fmadd_ps(_mm256_loadu_ps(k_head + i), _mm256_loadu_ps(q_head + i), vqksum);
        }
        const float attn_score = hsum_float_8(vqksum) * scale;

        iqk_delta_net_avx2_t1_full_head<head_dim>(
                q_head, k_head, v_head, beta_val, decay, attn_score, scale,
                sin_p, out_p, sout_p);
    }
}

// Non-shard whole-head AVX2 multi-token path (short T < 32 or checkpoint-saving MTP):
// Owns complete heads to avoid cross-socket head splitting under --numa distribute while using
// the linear fused streaming kernel (saved_steps != nullptr) or L1-tiled kernel (saved_steps == nullptr).
template <int head_dim>
IQK_NOINLINE void iqk_fused_delta_net_avx2_whole_multi(int n_heads, int gqa_ratio, int repeat_type, int n_tokens, int n_seqs,
        size_t vnb1, size_t vnb2, size_t vnb3,
        const float * q_data, const float * k_data, const float * v_data, const float * g_data, const float * beta_data,
        const float * state_in, float * out_data, float * state_out, float * saved_steps, int state_step_stride, int ith, int nth) {
    constexpr int kBlock = 16;
    static_assert(head_dim % kBlock == 0);
    constexpr int kChunk = 128;

    const int total_heads = n_heads * n_seqs;
    const int heads_per_thread = (total_heads + nth - 1) / nth;
    const int h_start = ith * heads_per_thread;
    const int h_end   = std::min(total_heads, h_start + heads_per_thread);
    if (h_start >= h_end) {
        return;
    }

    const float scale = 1.0f / sqrtf((float) head_dim);
    alignas(32) float S[head_dim * kBlock];
    float beta_buf[kChunk], decay_buf[kChunk], attn_buf[kChunk];

    for (int h_idx = h_start; h_idx < h_end; ++h_idx) {
        const int batch_idx   = h_idx / n_heads;
        const int head_idx    = h_idx % n_heads;
        const int head_idx_kq = repeat_type == 0 ? head_idx / gqa_ratio : head_idx % (n_heads / gqa_ratio);

        const size_t qkv_head_offset_kq = (size_t) batch_idx * (head_dim * n_tokens * (n_heads / gqa_ratio))
                                        + (size_t) head_idx_kq * (head_dim * n_tokens);
        const size_t g_batch_offset     = (size_t) batch_idx * n_tokens * n_heads;
        const size_t state_head_offset  = (size_t) batch_idx * (head_dim * head_dim * n_heads)
                                        + (size_t) head_idx * (head_dim * head_dim);
        const size_t out_head_offset    = (size_t) batch_idx * (head_dim * n_heads * n_tokens)
                                        + (size_t) head_idx * head_dim;
        const int out_token_stride      = head_dim * n_heads;

        const float * q_head = q_data + qkv_head_offset_kq;
        const float * k_head = k_data + qkv_head_offset_kq;
        const float * v_head = v_data + (size_t) batch_idx * vnb3 + (size_t) head_idx * vnb2;
        const float * sin_p  = state_in + state_head_offset;
        float       * sout_p = state_out + state_head_offset;
        float       * out_p  = out_data + out_head_offset;
        float       * sav_p  = saved_steps ? saved_steps + state_head_offset : nullptr;

        if (n_tokens <= 0) {
            if (state_out != state_in) {
                std::memcpy(sout_p, sin_p, (size_t) head_dim * head_dim * sizeof(float));
            }
            continue;
        }

        if (sav_p != nullptr) {
            iqk_delta_net_avx2_full_head_saved<head_dim>(
                    n_tokens, n_heads, head_idx, vnb1, out_token_stride,
                    q_head, k_head, v_head, g_data + g_batch_offset, beta_data + g_batch_offset, scale,
                    sin_p, out_p, sout_p, sav_p, (size_t) state_step_stride);
            continue;
        }

        for (int t0 = 0; t0 < n_tokens; t0 += kChunk) {
            const int chunk_len = std::min(kChunk, n_tokens - t0);
            for (int tc = 0; tc < chunk_len; ++tc) {
                const int t = t0 + tc;
                const float g_val    = g_data[g_batch_offset + (size_t) t * n_heads + head_idx];
                const float beta_raw = beta_data[g_batch_offset + (size_t) t * n_heads + head_idx];
                beta_buf[tc]  = 1.0f / (1.0f + expf(-beta_raw));
                decay_buf[tc] = expf(g_val < 50.0f ? g_val : 50.0f);

                const float * q_t = q_head + (size_t) t * head_dim;
                const float * k_t = k_head + (size_t) t * head_dim;
                __m256 vqksum = _mm256_setzero_ps();
                for (int i = 0; i < head_dim; i += 8) {
                    vqksum = _mm256_fmadd_ps(_mm256_loadu_ps(k_t + i), _mm256_loadu_ps(q_t + i), vqksum);
                }
                attn_buf[tc] = hsum_float_8(vqksum) * scale;
            }

            const float * chunk_sin = (t0 == 0) ? sin_p : sout_p;
            const float * chunk_q   = q_head + (size_t) t0 * head_dim;
            const float * chunk_k   = k_head + (size_t) t0 * head_dim;
            const float * chunk_v   = v_head + (size_t) t0 * vnb1;
            float       * chunk_out = out_p + (size_t) t0 * out_token_stride;

            for (int r = 0; r < head_dim; r += kBlock) {
                iqk_delta_net_avx2_multi_tile16<head_dim>(
                        chunk_len, false, vnb1, out_token_stride,
                        chunk_q, chunk_k, chunk_v + r,
                        beta_buf, decay_buf, attn_buf, scale,
                        chunk_sin + r, chunk_out + r, sout_p + r,
                        nullptr, 0, S);
            }
        }
    }
}

// Row-split AVX2 single-token entry point for --numa shard (contiguous worker teams per node):
// Keeps a minimal stack frame (no scratchpad) and uses register-resident 32/16-row tiles.
#ifdef GGML_NUMA_SHARD
template <int head_dim>
IQK_NOINLINE void iqk_fused_delta_net_avx2_shard_t1(int n_heads, int gqa_ratio, int repeat_type, int n_seqs,
        size_t vnb2, size_t vnb3,
        const float * q_data, const float * k_data, const float * v_data, const float * g_data, const float * beta_data,
        const float * state_in, float * out_data, float * state_out, int ith, int nth) {
    constexpr int kBlock = 16;
    static_assert(head_dim % kBlock == 0);
    constexpr int blocks_per_head = head_dim / kBlock;

    const int total_heads = n_heads * n_seqs;
    const int64_t blocks = int64_t(total_heads) * blocks_per_head;
    const int end = int(blocks * (ith + 1) / nth);
    int block = int(blocks * ith / nth);
    if (block >= end) {
        return;
    }

    const float scale = 1.0f / sqrtf((float) head_dim);

    while (block < end) {
        const int h_idx = block / blocks_per_head;
        const int first = block % blocks_per_head;
        const int count = std::min(blocks_per_head - first, end - block);
        block += count;

        const int first_row = first * kBlock;
        const int rows      = count * kBlock;

        const int batch_idx   = h_idx / n_heads;
        const int head_idx    = h_idx % n_heads;
        const int head_idx_kq = repeat_type == 0 ? head_idx / gqa_ratio : head_idx % (n_heads / gqa_ratio);

        const size_t qkv_head_offset_kq = (size_t) batch_idx * (head_dim * (n_heads / gqa_ratio))
                                        + (size_t) head_idx_kq * head_dim;
        const size_t g_batch_offset     = (size_t) batch_idx * n_heads;
        const size_t state_head_offset  = (size_t) batch_idx * (head_dim * head_dim * n_heads)
                                        + (size_t) head_idx * (head_dim * head_dim) + first_row;
        const size_t out_head_offset    = (size_t) batch_idx * (head_dim * n_heads)
                                        + (size_t) head_idx * head_dim + first_row;

        const float * q_head = q_data + qkv_head_offset_kq;
        const float * k_head = k_data + qkv_head_offset_kq;
        const float * v_head = v_data + (size_t) batch_idx * vnb3 + (size_t) head_idx * vnb2 + first_row;
        const float * sin_p  = state_in + state_head_offset;
        float       * sout_p = state_out + state_head_offset;
        float       * out_p  = out_data + out_head_offset;

        const float g_val    = g_data[g_batch_offset + head_idx];
        const float beta_raw = beta_data[g_batch_offset + head_idx];
        const float beta_val = 1.0f / (1.0f + expf(-beta_raw));
        const float decay    = expf(g_val < 50.0f ? g_val : 50.0f);

        __m256 vqksum = _mm256_setzero_ps();
        for (int i = 0; i < head_dim; i += 8) {
            vqksum = _mm256_fmadd_ps(_mm256_loadu_ps(k_head + i), _mm256_loadu_ps(q_head + i), vqksum);
        }
        const float attn_score = hsum_float_8(vqksum) * scale;

        int r = 0;
        for (; r + 32 <= rows; r += 32) {
            iqk_delta_net_avx2_t1_tile<head_dim, 32>(
                    q_head, k_head, v_head + r, beta_val, decay, attn_score, scale,
                    sin_p + r, out_p + r, sout_p + r);
        }
        if (r < rows) {
            iqk_delta_net_avx2_t1_tile<head_dim, 16>(
                    q_head, k_head, v_head + r, beta_val, decay, attn_score, scale,
                    sin_p + r, out_p + r, sout_p + r);
        }
    }
}
#endif

// Row-split multi-token AVX2 fused delta-net (prompt processing, and --numa shard MTP/PP):
// Partitions (sequence, head, 16-row block) proportionally across threads and coalesces adjacent
// blocks within each head. With equal worker teams per NUMA node and divisible head counts,
// node boundaries fall cleanly between heads (matching NUMA shard state and checkpoint layout).
template <int head_dim>
IQK_NOINLINE void iqk_fused_delta_net_avx2_rows_multi(int n_heads, int gqa_ratio, int repeat_type, int n_tokens, int n_seqs,
        size_t vnb1, size_t vnb2, size_t vnb3,
        const float * q_data, const float * k_data, const float * v_data, const float * g_data, const float * beta_data,
        const float * state_in, float * out_data, float * state_out, float * saved_steps, int state_step_stride, int ith, int nth) {
    constexpr int kBlock = 16;
    static_assert(head_dim % kBlock == 0);
    constexpr int blocks_per_head = head_dim / kBlock;
    constexpr int kChunk = 128;

    const int total_heads = n_heads * n_seqs;
    const int64_t blocks = int64_t(total_heads) * blocks_per_head;
    const int end = int(blocks * (ith + 1) / nth);
    int block = int(blocks * ith / nth);
    if (block >= end) {
        return;
    }

    const float scale = 1.0f / sqrtf((float) head_dim);
    alignas(32) float S[head_dim * kBlock];
    float beta_buf[kChunk], decay_buf[kChunk], attn_buf[kChunk];

    while (block < end) {
        const int h_idx = block / blocks_per_head;
        const int first = block % blocks_per_head;
        const int count = std::min(blocks_per_head - first, end - block);
        block += count;

        const int first_row = first * kBlock;
        const int rows      = count * kBlock;

        const int batch_idx   = h_idx / n_heads;
        const int head_idx    = h_idx % n_heads;
        const int head_idx_kq = repeat_type == 0 ? head_idx / gqa_ratio : head_idx % (n_heads / gqa_ratio);

        const size_t qkv_head_offset_kq = (size_t) batch_idx * (head_dim * n_tokens * (n_heads / gqa_ratio))
                                        + (size_t) head_idx_kq * (head_dim * n_tokens);
        const size_t g_batch_offset     = (size_t) batch_idx * n_tokens * n_heads;
        const size_t state_head_offset  = (size_t) batch_idx * (head_dim * head_dim * n_heads)
                                        + (size_t) head_idx * (head_dim * head_dim) + first_row;
        const size_t out_head_offset    = (size_t) batch_idx * (head_dim * n_heads * n_tokens)
                                        + (size_t) head_idx * head_dim + first_row;
        const int out_token_stride      = head_dim * n_heads;

        const float * q_head = q_data + qkv_head_offset_kq;
        const float * k_head = k_data + qkv_head_offset_kq;
        const float * v_head = v_data + (size_t) batch_idx * vnb3 + (size_t) head_idx * vnb2 + first_row;
        const float * sin_p  = state_in + state_head_offset;
        float       * sout_p = state_out + state_head_offset;
        float       * out_p  = out_data + out_head_offset;
        float       * sav_p  = saved_steps ? saved_steps + state_head_offset : nullptr;

        if (n_tokens <= 0) {
            if (state_out != state_in) {
                for (int col = 0; col < head_dim; ++col) {
                    std::memcpy(sout_p + col * head_dim, sin_p + col * head_dim, (size_t) rows * sizeof(float));
                }
            }
            continue;
        }

        // Whole-head checkpoint-saving MTP: stream contiguously to avoid strided RFO misses
        if (rows == head_dim && sav_p != nullptr) {
            iqk_delta_net_avx2_full_head_saved<head_dim>(
                    n_tokens, n_heads, head_idx, vnb1, out_token_stride,
                    q_head, k_head, v_head, g_data + g_batch_offset, beta_data + g_batch_offset, scale,
                    sin_p, out_p, sout_p, sav_p, (size_t) state_step_stride);
            continue;
        }

        for (int t0 = 0; t0 < n_tokens; t0 += kChunk) {
            const int chunk_len = std::min(kChunk, n_tokens - t0);
            for (int tc = 0; tc < chunk_len; ++tc) {
                const int t = t0 + tc;
                const float g_val    = g_data[g_batch_offset + (size_t) t * n_heads + head_idx];
                const float beta_raw = beta_data[g_batch_offset + (size_t) t * n_heads + head_idx];
                beta_buf[tc]  = 1.0f / (1.0f + expf(-beta_raw));
                decay_buf[tc] = expf(g_val < 50.0f ? g_val : 50.0f);

                const float * q_t = q_head + (size_t) t * head_dim;
                const float * k_t = k_head + (size_t) t * head_dim;
                __m256 vqksum = _mm256_setzero_ps();
                for (int i = 0; i < head_dim; i += 8) {
                    vqksum = _mm256_fmadd_ps(_mm256_loadu_ps(k_t + i), _mm256_loadu_ps(q_t + i), vqksum);
                }
                attn_buf[tc] = hsum_float_8(vqksum) * scale;
            }

            const float * chunk_sin = (t0 == 0) ? sin_p : sout_p;
            const float * chunk_q   = q_head + (size_t) t0 * head_dim;
            const float * chunk_k   = k_head + (size_t) t0 * head_dim;
            const float * chunk_v   = v_head + (size_t) t0 * vnb1;
            float       * chunk_out = out_p + (size_t) t0 * out_token_stride;
            float       * chunk_sav = sav_p ? sav_p + (size_t) t0 * (size_t) state_step_stride : nullptr;
            const bool save_last    = (t0 + chunk_len < n_tokens);

            for (int r = 0; r < rows; r += kBlock) {
                iqk_delta_net_avx2_multi_tile16<head_dim>(
                        chunk_len, save_last, vnb1, out_token_stride,
                        chunk_q, chunk_k, chunk_v + r,
                        beta_buf, decay_buf, attn_buf, scale,
                        chunk_sin + r, chunk_out + r, sout_p + r,
                        chunk_sav ? chunk_sav + r : nullptr, (size_t) state_step_stride, S);
            }
        }
    }
}
#endif
template <int head_dim, int shard_rows = 0>
void iqk_fused_delta_net_impl(int n_heads, int gqa_ratio, int repeat_type, int n_tokens, int n_seqs,
        size_t vnb1, size_t vnb2, size_t vnb3,
        const float * q_data, const float * k_data, const float * v_data, const float * g_data, const float * beta_data,
        const float * state_in, float * out_data, float * state_out, float * saved_steps, int state_step_stride, int ith, int nth,
        int shard_head = 0, int first_row = 0) {
#ifdef __ARM_NEON
    iqk_fused_delta_net_neon_impl<head_dim>(n_heads, gqa_ratio, repeat_type, n_tokens, n_seqs, vnb1, vnb2, vnb3,
            q_data, k_data, v_data, g_data, beta_data, state_in, out_data, state_out, saved_steps, state_step_stride, ith, nth);
    return;
#endif
#if defined __AVX2__ && !defined __AVX512F__
    if (n_tokens >= 32 && !saved_steps) {
        iqk_fused_delta_net_avx2_rows_multi<head_dim>(n_heads, gqa_ratio, repeat_type, n_tokens, n_seqs, vnb1, vnb2, vnb3,
                q_data, k_data, v_data, g_data, beta_data, state_in, out_data, state_out, nullptr, 0, ith, nth);
    } else if (n_tokens == 1) {
        iqk_fused_delta_net_avx2_whole_t1<head_dim>(n_heads, gqa_ratio, repeat_type, n_seqs, vnb2, vnb3,
                q_data, k_data, v_data, g_data, beta_data, state_in, out_data, state_out, ith, nth);
    } else {
        iqk_fused_delta_net_avx2_whole_multi<head_dim>(n_heads, gqa_ratio, repeat_type, n_tokens, n_seqs, vnb1, vnb2, vnb3,
                q_data, k_data, v_data, g_data, beta_data, state_in, out_data, state_out, saved_steps, state_step_stride, ith, nth);
    }
    return;
#endif
    // The default specialization owns whole heads. The shard scheduler
    // supplies one head and a compile-time number of value rows per call.
    constexpr int rows = shard_rows ? shard_rows : head_dim;
    int h_start, h_end;
    if constexpr (shard_rows) {
        h_start = shard_head;
        h_end = shard_head + 1;
    } else {
        const int total_heads = n_heads * n_seqs;
        const int heads_per_thread = (total_heads + nth - 1) / nth;
        h_start = ith * heads_per_thread;
        h_end = (h_start + heads_per_thread < total_heads) ? h_start + heads_per_thread : total_heads;
    }

#ifdef __AVX2__
    static_assert(head_dim % 8 == 0);
#endif

    const float scale = 1.0f / sqrtf((float) head_dim);

#ifdef __AVX512F__
    __m512 v_prime[rows/16], out_val[rows/16];
#else
    float v_new_buf[head_dim];
    float v_prime[head_dim], out_val[head_dim];
#endif

    for (int h_idx = h_start; h_idx < h_end; ++h_idx) {
        const int batch_idx = h_idx / n_heads;
        const int head_idx  = h_idx % n_heads;
        const int head_idx_kq = repeat_type == 0 ? head_idx / gqa_ratio : head_idx % (n_heads/gqa_ratio);

        const int qkv_head_offset_kq  = batch_idx * (head_dim * n_tokens * n_heads/gqa_ratio) + head_idx_kq * (head_dim * n_tokens);
        const int qkv_token_stride = head_dim;
        const int g_batch_offset   = batch_idx * n_tokens * n_heads;
        const int state_head_offset = batch_idx * (head_dim * head_dim * n_heads) + head_idx * (head_dim * head_dim) + first_row;
        const int out_head_offset  = batch_idx * (head_dim * n_heads * n_tokens) + head_idx * head_dim + first_row;
        const int out_token_stride = head_dim * n_heads;

        auto copy_state = [](float * dst, const float * src) {
            if constexpr (rows == head_dim) {
                std::memcpy(dst, src, head_dim * head_dim * sizeof(float));
            } else {
                // Copy one vector at a time to avoid out-of-line memcpy calls per column.
                for (int col = 0; col < head_dim; ++col) {
                    for (int row = 0; row < rows; row += 16) {
                        const int offset = col * head_dim + row;
                        std::memcpy(dst + offset, src + offset, 16 * sizeof(float));
                    }
                }
            }
        };

        float * state = state_out + state_head_offset;
        if (state_out != state_in) {
            if constexpr (shard_rows) {
                copy_state(state, state_in + state_head_offset);
            } else {
                for (int i = 0; i < head_dim * head_dim; ++i) {
                    state[i] = state_in[state_head_offset + i];
                }
            }
        }

        for (int t = 0; t < n_tokens; ++t) {
            const float * q_t = q_data + qkv_head_offset_kq + t * qkv_token_stride;
            const float * k_t = k_data + qkv_head_offset_kq + t * qkv_token_stride;
            const float * v_t = v_data + batch_idx * vnb3 + head_idx * vnb2 + t * vnb1 + first_row;

            const float g_val    = g_data[g_batch_offset + t * n_heads + head_idx];
            const float beta_raw = beta_data[g_batch_offset + t * n_heads + head_idx];

            // Finish the scalar expf calls before the shard dot product so its
            // vectors need not survive a call. Keep the original whole-head order.
            float beta_val, decay;
            auto compute_gates = [&] {
                beta_val = 1.0f / (1.0f + expf(-beta_raw));
                decay    = expf(fminf(g_val, 50.0f));
            };
            if constexpr (shard_rows) {
                compute_gates();
            }

            float kq_sum    = 0.0f;
#if defined __AVX512F__
            auto vqksum = _mm512_setzero_ps();
            for (int i = 0; i < head_dim; i += 16) {
                auto vq = _mm512_loadu_ps(q_t + i);
                auto vk = _mm512_loadu_ps(k_t + i);
                vqksum = _mm512_fmadd_ps(vk, vq, vqksum);
            }
            kq_sum = _mm512_reduce_add_ps(vqksum);
#elif defined __AVX2__
            auto vqksum = _mm256_setzero_ps();
            for (int i = 0; i < head_dim; i += 8) {
                auto vq = _mm256_loadu_ps(q_t + i);
                auto vk = _mm256_loadu_ps(k_t + i);
                vqksum = _mm256_fmadd_ps(vk, vq, vqksum);
            }
            kq_sum = hsum_float_8(vqksum);
#else
            for (int i = 0; i < head_dim; ++i) {
                kq_sum += k_t[i] * q_t[i];
            }
#endif

            if constexpr (!shard_rows) {
                compute_gates();
            }

            float attn_score = kq_sum * scale;

            float * out_t = out_data + out_head_offset + t * out_token_stride;

#ifdef __AVX512F__
            for (int j = 0; j < rows/16; ++j) {
                v_prime[j] = out_val[j] = _mm512_setzero_ps();
            }
            for (int col = 0; col < head_dim; ++col) {
                auto k_col = _mm512_set1_ps(k_t[col]);
                auto q_col = _mm512_set1_ps(q_t[col]);
                for (int j = 0; j < rows/16; ++j) {
                    auto s = _mm512_loadu_ps(state + col * head_dim + 16*j);
                    v_prime[j] = _mm512_fmadd_ps(s, k_col, v_prime[j]);
                    out_val[j] = _mm512_fmadd_ps(s, q_col, out_val[j]);
                }
            }
            auto c1 = _mm512_set1_ps(beta_val);
            auto c2 = _mm512_set1_ps(beta_val*decay);
            auto c3 = _mm512_set1_ps(decay*scale);
            auto c4 = _mm512_set1_ps(attn_score);
            for (int j = 0; j < rows/16; ++j) {
                auto v = _mm512_loadu_ps(v_t + 16*j);
                v_prime[j] = _mm512_sub_ps(_mm512_mul_ps(v, c1), _mm512_mul_ps(v_prime[j], c2));
                auto oval = _mm512_fmadd_ps(v_prime[j], c4, _mm512_mul_ps(out_val[j], c3));
                _mm512_storeu_ps(out_t + 16*j, oval);
            }
            auto vmin = _mm512_set1_ps(-1e6f);
            auto vmax = _mm512_set1_ps( 1e6f);
            auto vd   = _mm512_set1_ps(decay);
            for (int col = 0; col < head_dim; ++col) {
                auto vk = _mm512_set1_ps(k_t[col]);
                for (int j = 0; j < rows/16; ++j) {
                    auto vs = _mm512_loadu_ps(state + col * head_dim + 16*j);
                    vs = _mm512_fmadd_ps(v_prime[j], vk, _mm512_mul_ps(vs, vd));
                    vs = _mm512_max_ps(vmin, _mm512_min_ps(vmax, vs));
                    _mm512_storeu_ps(state + col * head_dim + 16*j, vs);
                }
            }
#else
            std::memset(v_prime, 0, head_dim*sizeof(float));
            std::memset(out_val, 0, head_dim*sizeof(float));
            for (int col = 0; col < head_dim; ++col) {
                const float k_col = k_t[col];
                const float q_col = q_t[col];
                for (int row = 0; row < head_dim; ++row) {
                    const float s = state[row + col * head_dim];
                    v_prime[row] += s * k_col;
                    out_val[row] += s * q_col;
                }
            }
            for (int row = 0; row < head_dim; ++row) {
                const float v_new = v_t[row] * beta_val - v_prime[row] * beta_val * decay;
                v_new_buf[row] = v_new;
                out_t[row] = out_val[row] * decay * scale + v_new * attn_score;
            }

#ifdef __AVX2__
            auto vd = _mm256_set1_ps(decay);
            auto vmin = _mm256_set1_ps(-1e6f);
            auto vmax = _mm256_set1_ps( 1e6f);
            for (int col = 0; col < head_dim; ++col) {
                auto vk = _mm256_set1_ps(k_t[col]);
                for (int row = 0; row < head_dim; row += 8) {
                    auto vs = _mm256_loadu_ps(state + col * head_dim + row);
                    auto vn = _mm256_loadu_ps(v_new_buf + row);
                    vs = _mm256_fmadd_ps(vn, vk, _mm256_mul_ps(vs, vd));
                    auto mask_l = _mm256_cmp_ps(vs, vmin, _CMP_LT_OQ);
                    auto mask_u = _mm256_cmp_ps(vs, vmax, _CMP_GT_OQ);
                    vs = _mm256_or_ps(_mm256_and_ps(mask_l, vmin), _mm256_andnot_ps(mask_l, vs));
                    vs = _mm256_or_ps(_mm256_and_ps(mask_u, vmax), _mm256_andnot_ps(mask_u, vs));
                    _mm256_storeu_ps(state + col * head_dim + row, vs);
                }
            }
#else
            for (int col = 0; col < head_dim; ++col) {
                const float k_col = k_t[col];
                for (int row = 0; row < head_dim; ++row) {
                    float s = state[row + col * head_dim];
                    s = decay * s + v_new_buf[row] * k_col;
                    state[row + col * head_dim] = fminf(fmaxf(s, -1e6f), 1e6f);
                }
            }
#endif
#endif

            if (saved_steps && t + 1 < n_tokens) {
                float * this_state = saved_steps + state_head_offset + t * state_step_stride;
                copy_state(this_state, state);
            }
        }
    }
}

#if defined(__AVX512F__) && defined(GGML_NUMA_SHARD)
template <int head_dim>
void iqk_fused_delta_net_shard_impl(int n_heads, int gqa_ratio, int repeat_type, int n_tokens, int n_seqs,
        size_t vnb1, size_t vnb2, size_t vnb3,
        const float * q_data, const float * k_data, const float * v_data, const float * g_data, const float * beta_data,
        const float * state_in, float * out_data, float * state_out, float * saved_steps, int state_step_stride, int ith, int nth) {
    const int total_heads = n_heads * n_seqs;
    auto process_head = [&]<int rows>(int head, int first_row) {
        static_assert(rows % 16 == 0 && rows <= head_dim);
        iqk_fused_delta_net_impl<head_dim, rows>(n_heads, gqa_ratio, repeat_type, n_tokens, n_seqs, vnb1, vnb2, vnb3,
                q_data, k_data, v_data, g_data, beta_data, state_in, out_data, state_out, saved_steps, state_step_stride,
                ith, nth, head, first_row);
    };

    constexpr int blocks_per_head = head_dim / 16;
    // Divide the flattened (sequence, head, row block) range proportionally.
    // With 32 heads and 24 workers this keeps all workers busy.
    // The product with the worker index can exceed int before division.
    const int64_t blocks = int64_t(total_heads) * blocks_per_head;
    const int end = int(blocks * (ith + 1) / nth);
    for (int block = int(blocks * ith / nth); block < end; ) {
        const int head = block / blocks_per_head;
        const int first = block % blocks_per_head;
        const int count = std::min(blocks_per_head - first, end - block);
        block += count;

        // Coalesce adjacent blocks of the same head. A balanced split takes
        // only the full-head path, including contiguous state copies.
        if (count == blocks_per_head) {
            process_head.template operator()<head_dim>(head, 0);
            continue;
        }
        const int row = first * 16;
        switch (count) {
            case 1: process_head.template operator()<16>(head, row); break;
            case 2: process_head.template operator()<32>(head, row); break;
            case 3: process_head.template operator()<48>(head, row); break;
            case 4: process_head.template operator()<64>(head, row); break;
            case 5: if constexpr (head_dim == 128) process_head.template operator()< 80>(head, row); break;
            case 6: if constexpr (head_dim == 128) process_head.template operator()< 96>(head, row); break;
            case 7: if constexpr (head_dim == 128) process_head.template operator()<112>(head, row); break;
        }
    }
}
#endif
}

bool iqk_fused_delta_net(int head_dim, int n_heads, int gqa_ratio, int repeat_type, int n_tokens, int n_seqs,
        size_t vnb1, size_t vnb2, size_t vnb3,
        const float * q_data, const float * k_data, const float * v_data, const float * g_data, const float * beta_data,
        const float * state_in, float * out_data, float * state_out, float * saved_steps, int state_step_stride, int ith, int nth) {
    if (head_dim != 64 && head_dim != 128) {
        return false;
    }
    if (head_dim == 64) {
        iqk_fused_delta_net_impl<64>(n_heads, gqa_ratio, repeat_type, n_tokens, n_seqs, vnb1, vnb2, vnb3, q_data, k_data, v_data, g_data, beta_data, state_in,
                out_data, state_out, saved_steps, state_step_stride, ith, nth);
    } else {
        iqk_fused_delta_net_impl<128>(n_heads, gqa_ratio, repeat_type, n_tokens, n_seqs, vnb1, vnb2, vnb3, q_data, k_data, v_data, g_data, beta_data, state_in,
                out_data, state_out, saved_steps, state_step_stride, ith, nth);
    }
    return true;
}

#ifdef GGML_NUMA_SHARD
bool iqk_fused_delta_net_shard(int head_dim, int n_heads, int gqa_ratio, int repeat_type, int n_tokens, int n_seqs,
        size_t vnb1, size_t vnb2, size_t vnb3,
        const float * q_data, const float * k_data, const float * v_data, const float * g_data, const float * beta_data,
        const float * state_in, float * out_data, float * state_out, float * saved_steps, int state_step_stride, int ith, int nth) {
#ifdef __AVX512F__
    if (head_dim != 64 && head_dim != 128) {
        return false;
    }
    const auto kernel = head_dim == 64 ? iqk_fused_delta_net_shard_impl<64> : iqk_fused_delta_net_shard_impl<128>;
    kernel(n_heads, gqa_ratio, repeat_type, n_tokens, n_seqs, vnb1, vnb2, vnb3, q_data, k_data, v_data, g_data, beta_data,
            state_in, out_data, state_out, saved_steps, state_step_stride, ith, nth);
    return true;
#elif defined(__AVX2__)
    if (head_dim != 64 && head_dim != 128) {
        return false;
    }
    if (n_tokens == 1) {
        if (head_dim == 64) {
            iqk_fused_delta_net_avx2_shard_t1<64>(n_heads, gqa_ratio, repeat_type, n_seqs, vnb2, vnb3,
                    q_data, k_data, v_data, g_data, beta_data, state_in, out_data, state_out, ith, nth);
        } else {
            iqk_fused_delta_net_avx2_shard_t1<128>(n_heads, gqa_ratio, repeat_type, n_seqs, vnb2, vnb3,
                    q_data, k_data, v_data, g_data, beta_data, state_in, out_data, state_out, ith, nth);
        }
    } else {
        if (head_dim == 64) {
            iqk_fused_delta_net_avx2_rows_multi<64>(n_heads, gqa_ratio, repeat_type, n_tokens, n_seqs, vnb1, vnb2, vnb3,
                    q_data, k_data, v_data, g_data, beta_data, state_in, out_data, state_out, saved_steps, state_step_stride, ith, nth);
        } else {
            iqk_fused_delta_net_avx2_rows_multi<128>(n_heads, gqa_ratio, repeat_type, n_tokens, n_seqs, vnb1, vnb2, vnb3,
                    q_data, k_data, v_data, g_data, beta_data, state_in, out_data, state_out, saved_steps, state_step_stride, ith, nth);
        }
    }
    return true;
#else
    return iqk_fused_delta_net(head_dim, n_heads, gqa_ratio, repeat_type, n_tokens, n_seqs, vnb1, vnb2, vnb3,
            q_data, k_data, v_data, g_data, beta_data, state_in, out_data, state_out, saved_steps, state_step_stride, ith, nth);
#endif
}
#endif

namespace {
constexpr int k_indexer_chunks = 64;
constexpr int k_n_bucket = 64;
// an I32 mask holds the visible count of each row
int iqk_indexer_n_kv(const struct ggml_tensor * dst) {
    auto m = dst->src[3];
    auto c = dst->src[4];
    return m->type != GGML_TYPE_I32 ? m->ne[0] : c ? c->ne[0] : dst->src[0]->ne[1];
}
size_t iqk_idx_topk_work_wbs_per_thread(const struct ggml_tensor * dst, int nth) {
    auto k = dst->src[0];
    auto q = dst->src[1];
    auto c = dst->src[4];
    auto n_kv = iqk_indexer_n_kv(dst);
    if (q->ne[2] >= nth) {
        size_t size = 0;
        auto tt = ggml_internal_get_type_traits(k->type);
        if (tt.is_quantized && tt.vec_dot_type != q->type) {
            auto row_size_q = ggml_row_size(tt.vec_dot_type, q->ne[0]);
            size = row_size_q * q->ne[1];
        }
#ifdef __aarch64__
        else if (k->type == GGML_TYPE_F16 && q->type == GGML_TYPE_F32) {
            size = ggml_row_size(GGML_TYPE_F16, q->ne[0]) * q->ne[1];   // q is converted to f16 (no f16 x f32 kernel on arm)
        }
#endif
        size += k_indexer_chunks * q->ne[1] * sizeof(float);
        size += n_kv * sizeof(float);
        size += n_kv * sizeof(int32_t);
        if (c) size += k->ne[1] * sizeof(float);
        if (dst->op_params[2] != 0) {
            const int n_b = n_kv/(int) dst->op_params[1];
            size += n_b * sizeof(float);
            size += ((n_b + 31)/32) * sizeof(uint32_t);
        }
#ifdef __AVX2__
        if (k->type == GGML_TYPE_F16 && q->type == GGML_TYPE_F32 && k->ne[1] % 32 == 0 && q->ne[1] % 8 == 0) {
            size += 32*k->ne[0]*sizeof(float); // K repacked into row-interleaved floats
            size += 32*q->ne[1]*sizeof(float);
        }
#endif
        // We will not use iqk_bucket_sort for batch processing, so
        // no need to allocate the extra work buffers.
        //size += (2*k->ne[1] + k_n_bucket)*sizeof(int);
        size = GGML_PAD(size, 128);
        return size;
    }
    return 0;
}
// TODO: SIMDify
inline void iqk_f16_to_f32(int n, const ggml_fp16_t * x, float * y) {
    for (int i = 0; i < n; ++i) {
        y[i] = GGML_FP16_TO_FP32(x[i]);
    }
}
void iqk_indexer_group_max(int n_b, int group_size, const float * score, float * group_score) {
    for (int b = 0; b < n_b; ++b) {
        const float * s = score + b*group_size;
        float mx = -INFINITY;
        for (int i = 0; i < group_size; ++i) {
            mx = fmaxf(mx, s[i]);
        }
        group_score[b] = mx;
    }
    for (int b = n_b - 1; b >= 0; --b) {
        if (group_score[b] > -INFINITY) {
            group_score[b] = FLT_MAX;
            break;
        }
    }
}

void iqk_indexer_group_keep(int n_kv, int n_b, int group_size, int n_top_groups,
        const int32_t * group_ids, float * score, uint32_t * kept) {
    const int nword = (n_b + 31)/32;
    for (int i = 0; i < nword; ++i) {
        kept[i] = 0;
    }
    for (int j = 0; j < n_top_groups; ++j) {
        const int b = group_ids[j];
        if (b >= 0 && b < n_b) {
            kept[b >> 5] |= 1u << (b & 31);
        }
    }
    for (int col = 0; col < n_kv; ++col) {
        const int b = col/group_size;
        if ((kept[b >> 5] & (1u << (b & 31))) == 0) {
            score[col] = -INFINITY;
        }
    }
}

static void iqk_indexer_select_blocks(int n_blocks, int nneed, int r, float * score, int32_t * blocks,
        const uint32_t * bmask, const ggml_half * bias, int n_kv, int32_t * result) {
    for (int j = 0; j < n_blocks; ++j) {
        if ((bmask[j >> 5] & (1u << (j & 31))) == 0) score[j] = -INFINITY;
        blocks[j] = j;
    }
    auto better = [score] (int32_t a, int32_t b) { return score[a] > score[b] || (score[a] == score[b] && a < b); };
    std::nth_element(blocks, blocks + nneed, blocks + n_blocks, better);
    for (int j = 0; j < nneed; ++j) {
        for (int k = 0; k < r; ++k) result[r*j + k] = blocks[j]*r + k;
    }
    auto extra = bmask + (n_blocks + 31)/32;
    for (int k = 0; k < r-1; ++k) result[r*nneed + k] = extra[k];
    if (!extra[r-1]) return;

    const int limit = r*nneed;
    int n = 0;
    for (int j = 0; j < limit; ++j) {
        int cell = result[j];
        if (bias[cell] == 0) result[n++] = cell;
    }
    // nth_element already placed the first runner-up at nneed
    for (int j = nneed; n < limit && j < n_blocks; ++j) {
        if (j > nneed) std::iter_swap(blocks + j, std::min_element(blocks + j, blocks + n_blocks, better));
        if (score[blocks[j]] == -INFINITY) break;
        for (int k = 0; k < r && n < limit; ++k) {
            int cell = blocks[j]*r + k;
            if (bias[cell] == 0) result[n++] = cell;
        }
    }
    const ggml_half h_inf = ggml_fp32_to_fp16(-INFINITY);
    for (int j = 0; n < limit && j < n_kv; ++j) {
        if (bias[j] == h_inf) result[n++] = j;
    }
}

void iqk_indexer_mask_row(const struct ggml_tensor * m, int iq, int first, int n, float * y) {
    auto row = (const char *)m->data + iq*m->nb[1];
    if (m->type == GGML_TYPE_F32) {
        std::memcpy(y, (const float *)row + first, n*sizeof(float));
    } else if (m->type == GGML_TYPE_F16) {
        iqk_f16_to_f32(n, (const ggml_fp16_t *)row + first, y);
    } else {
        auto n_visible = *(const int32_t *)row;
        for (int j = 0; j < n; ++j) y[j] = first + j < n_visible ? 0.0f : -INFINITY;
    }
}

#ifdef __AVX2__
inline float hmin_f32_8(__m256 x) {
    __m128 min4 = _mm_min_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    min4 = _mm_min_ps(min4, _mm_movehl_ps(min4, min4));
    min4 = _mm_min_ss(min4, _mm_movehdup_ps(min4));
    return  _mm_cvtss_f32(min4);
}
#endif

// Note: result is not actually sorted in decreasing order, we just get the indices of the ntop
//       values stored in idx.
// In micro-benchmark testing this code outperforms std::partial_sort by a factor of 4-6
// (factors, not percentages!).
// For DS4 running CPU-only this translates into a 3% better TG at a context of 128k tokens.
void iqk_bucket_topk(int nval, int ntop, float * values, int * idx, int * idx_inf, int nbucket, int * counts,
        int * idx_aux) {
#if 0
    int ngood = nval;
    while (ngood > 0 && values[ngood-1] == -INFINITY) --ngood;
    if (ngood <= ntop) {
        for (int j = 0; j < ntop; ++j) idx[j] = j;
        return;
    }
    float max = values[0], min = values[0];
#ifdef __AVX2__
    auto vmax = _mm256_loadu_ps(values);
    auto vmin = vmax;
    auto vidx = _mm256_set_epi32(7,6,5,4,3,2,1,0);
    auto vstep = _mm256_set1_epi32(8);
    _mm256_storeu_si256((__m256i *)idx, vidx);
    for (int j = 1; j < ngood/8; ++j) {
        auto v = _mm256_loadu_ps(values + 8*j);
        vidx = _mm256_add_epi32(vidx, vstep);
        _mm256_storeu_si256((__m256i *)idx + j, vidx);
        vmax = _mm256_max_ps(vmax, v);
        vmin = _mm256_min_ps(vmin, v);
    }
    max = hmax_f32_8(vmax);
    min = hmin_f32_8(vmin);
    for (int j = 8*(ngood/8); j < ngood; ++j) {
        float v = values[j];
        max = std::max(max, v);
        min = std::min(min, v);
        idx[j] = j;
    }
#else
    for (int j = 0; j < ngood; ++j) {
        float v = values[j];
        max = std::max(max, v);
        min = std::min(min, v);
        idx[j] = j;
    }
#endif
#else
    // If we knew that we don't have -inf values, we could do this more efficiently.
    // But we don't. At least not for sure.
    // Oh, I did measure using the above commented out code, which assumes that
    // -inf values if present are at the end, and I saw no real performance difference.
    int ngood = 0, ninf = 0;
    float max = values[0], min = values[0];
    for (int j = 0; j < nval; ++j) {
        if (float v = values[j]; v > -INFINITY) {
            values[ngood] = v;
            idx[ngood++] = j;
            max = std::max(max, v);
            min = std::min(min, v);
        } else {
            idx_inf[ninf++] = j;
        }
    }
#endif
    if (ngood <= ntop) {
        for (int j = ngood; j < ntop; ++j) idx[j] = idx_inf[j-ngood];
        return;
    }
    if (max - min < 1e-6f) return; // we got basically the same values, so it doesn't matter which we pick
    // bv is rounded, so for v close to max av*v + bv can be negative once |bv| >= 2^24 (values clustered
    // tightly around a large magnitude). This is why the bucket index is clamped from below as well.
    float av = (nbucket - 0.75f)/(min - max);
    float bv = -av*max;
#ifdef __AVX2__
    auto v_av = _mm256_set1_ps(av);
    auto v_bv = _mm256_set1_ps(bv);
    for (int i = 0; i < nbucket; ++i) counts[i] = 0;
    for (int j = 0; j < ngood/8; ++j) {
        auto v = _mm256_loadu_ps(values + 8*j);
        auto xv = _mm256_fmadd_ps(v_av, v, v_bv);
        auto iv = _mm256_cvtps_epi32(xv);
        iv = _mm256_min_epi32(iv, _mm256_set1_epi32(nbucket-1));
        iv = _mm256_max_epi32(iv, _mm256_setzero_si256());
        auto aux = idx_aux + 8*j;
        _mm256_storeu_si256((__m256i *)aux, iv);
        for (int k = 0; k < 8; ++k) ++counts[aux[k]];
    }
    for (int j = 8*(ngood/8); j < ngood; ++j) {
        int i = int(av*values[j] + bv);
        i = std::max(0, std::min(i, nbucket-1));
        idx_aux[j] = i;
        ++counts[i];
    }
#else
    for (int i = 0; i < nbucket; ++i) counts[i] = 0;
    for (int j = 0; j < ngood; ++j) {
        int i = int(av*values[j] + bv);
        i = std::max(0, std::min(i, nbucket-1));
        idx_aux[j] = i;
        ++counts[i];
    }
#endif
    int last_bucket = 0;
    int sum = 0;
    for (; last_bucket < nbucket-1; ++last_bucket) {
        sum += counts[last_bucket];
        if (sum >= ntop) break;
    }
    if (idx[ngood-1] != ngood-1) {
        // Some -inf values were not at the end, so values[] (compacted above) no longer lines up with the
        // indices the comparator below uses. Put the values back where they came from.
        for (int j = ngood-1; j >= 0; --j) values[idx[j]] = values[j];
        for (int j = 0; j < ninf; ++j) values[idx_inf[j]] = -INFINITY;
    }
    int nhave = 0, nlast = 0;
    for (int j = 0; j < ngood; ++j) {
        if (idx_aux[j] < last_bucket) {
            idx[nhave++] = idx[j];
        } else if (idx_aux[j] == last_bucket) {
            idx_inf[nlast++] = idx[j];
        }
    }
    int n_extra = ntop - nhave;
    auto compare = [values] (int l, int r) {
        return values[l] > values[r];
    };
    if (2*n_extra < nlast) {
        std::partial_sort(idx_inf, idx_inf + n_extra, idx_inf + nlast, compare);
    } else {
        std::sort(idx_inf, idx_inf + nlast, compare);
    }
    for (int j = 0; j < n_extra; ++j) idx[nhave + j] = idx_inf[j];
}
#ifdef __AVX2__
inline void iqk_repack_f16(int nrows, int n_per_row, const char * k_in, size_t nb, float * k_out) {
    __m256 xv[4];
    for (int row = 0; row < nrows; row += 4) {
        for (int i = 0; i < n_per_row/8; ++i) {
            for (int k = 0; k < 4; ++k) {
                xv[k] = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k_in + (row + k)*nb) + i));
            }
            auto t0 = _mm256_unpacklo_ps(xv[0], xv[1]);
            auto t1 = _mm256_unpacklo_ps(xv[2], xv[3]);
            auto t2 = _mm256_unpackhi_ps(xv[0], xv[1]);
            auto t3 = _mm256_unpackhi_ps(xv[2], xv[3]);
            xv[0] = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(t0), _mm256_castps_pd(t1)));
            xv[1] = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(t0), _mm256_castps_pd(t1)));
            xv[2] = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(t2), _mm256_castps_pd(t3)));
            xv[3] = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(t2), _mm256_castps_pd(t3)));
            _mm256_storeu_ps(k_out, xv[0]); k_out += 8;
            _mm256_storeu_ps(k_out, xv[1]); k_out += 8;
            _mm256_storeu_ps(k_out, xv[2]); k_out += 8;
            _mm256_storeu_ps(k_out, xv[3]); k_out += 8;
        }
    }
}
template <int nrc_y> inline void iqk_mul_f32_f32_r(int n_per_row, int n_rows, size_t nby, const float * x, const float * y_in,
        float * result) {
    __m256 vx[4];
    const float * y[nrc_y];
    for (int iy = 0; iy < nrc_y; ++iy) y[iy] = y_in + nby*iy;
    for (int row = 0; row < n_rows; row += 4) {
        __m256 acc[nrc_y] = {};
        for (int ib = 0; ib < n_per_row/8; ++ib) {
            for (int k = 0; k < 4; ++k) vx[k] = _mm256_loadu_ps(x + 8*k);
            x += 32;
            for (int iy = 0; iy < nrc_y; ++iy) {
                auto vy = _mm256_loadu_ps(y[iy] + 8*ib);
                acc[iy] = _mm256_fmadd_ps(vx[0], _mm256_shuffle_ps(vy, vy, 0x00), acc[iy]);
                acc[iy] = _mm256_fmadd_ps(vx[1], _mm256_shuffle_ps(vy, vy, 0x55), acc[iy]);
                acc[iy] = _mm256_fmadd_ps(vx[2], _mm256_shuffle_ps(vy, vy, 0xaa), acc[iy]);
                acc[iy] = _mm256_fmadd_ps(vx[3], _mm256_shuffle_ps(vy, vy, 0xff), acc[iy]);
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            auto sum = _mm_add_ps(_mm256_castps256_ps128(acc[iy]), _mm256_extractf128_ps(acc[iy], 1));
            _mm_storeu_ps(result + n_rows*iy + row, sum);
        }
    }
}
#endif
}

size_t iqk_idx_topk_work_buffer_size(const struct ggml_tensor * dst, int nthread) {
    auto k = dst->src[0];
    auto q = dst->src[1];
    if (q->ne[2] >= nthread) {
        size_t common_size = 0;
        auto requant_type = MulMat::is_dequant_better(k->type, q->ne[1]);
        if (requant_type != k->type) {
            int nr = MulMat::num_rows(requant_type);
            if (k->ne[1] % nr == 0 && k->ne[1] % k_indexer_chunks == 0 && k_indexer_chunks % nr == 0) {
                common_size = ggml_row_size(requant_type, k->ne[0]) * k->ne[1];
            }
        }
        return common_size + iqk_idx_topk_work_wbs_per_thread(dst, nthread) * nthread;
    }
    size_t size = 0;
    auto tt = ggml_internal_get_type_traits(k->type);
    if (tt.is_quantized && tt.vec_dot_type != q->type) {
        auto row_size_q = ggml_row_size(tt.vec_dot_type, q->ne[0]);
        size = row_size_q * q->ne[1] * q->ne[2];
    }
#ifdef __aarch64__
    else if (k->type == GGML_TYPE_F16 && q->type == GGML_TYPE_F32) {
        size = ggml_row_size(GGML_TYPE_F16, q->ne[0]) * q->ne[1] * q->ne[2];
    }
#endif
    auto n_kv = iqk_indexer_n_kv(dst);
    size += n_kv * q->ne[1] * sizeof(float);
    size += n_kv * sizeof(float);
    size += n_kv * sizeof(int32_t);
    size += (size_t(2)*n_kv + k_n_bucket)*sizeof(int);
    if (dst->op_params[2] != 0) {
        const int n_b = n_kv/(int) dst->op_params[1];
        size += n_b * sizeof(float);
        size += ((n_b + 31)/32) * sizeof(uint32_t);
    }
    return size;
}

bool iqk_indexer_topk(struct ggml_tensor * dst, void * work_buffer, barrier_t barrier, void * barrier_data, int ith, int nth) {
    if (dst->op != GGML_OP_INDEXER_TOPK) {
        return false;
    }
    auto op = ggml_unary_op(dst->op_params[0]);
    if (op != GGML_UNARY_OP_RELU) {
        return false;
    }
    int n_top_k = dst->ne[0];
    auto k = dst->src[0];
    auto q = dst->src[1];
    auto w = dst->src[2];
    auto m = dst->src[3];
    const int  group_size    = (int) dst->op_params[1];
    const bool select_groups = dst->op_params[2] != 0;
    auto c = select_groups ? nullptr : dst->src[4];
    auto bm = dst->src[6];
    auto bk = dst->src[7];
    const int bk_block_size = (int) dst->op_params[3];
    auto top_k_out = select_groups ? dst->src[5] : nullptr;
    if (k->ne[2] != 1 || k->ne[3] != 1) return false;
    int n_kv = iqk_indexer_n_kv(dst);
    int n_b  = 0;
    if (select_groups) {
        if (group_size <= 1 || n_kv % group_size != 0 || k->ne[1] != n_kv) return false;
        n_b = n_kv/group_size;
        if (n_top_k <= 0 || n_top_k > n_b) return false;
        if (top_k_out && (top_k_out->type != GGML_TYPE_I32 || top_k_out->ne[0] <= 0 ||
                    top_k_out->ne[0] > n_kv || top_k_out->ne[1] != q->ne[2])) return false;
    } else {
        if (top_k_out) return false;
        if (c) {
            GGML_ASSERT(c->type == GGML_TYPE_I32);
            GGML_ASSERT(ggml_nrows(c) == 1);
            GGML_ASSERT(c->ne[0] == n_kv);
        } else {
            if (k->ne[1] != n_kv) return false;
        }
        if (n_kv <= n_top_k) return false;
    }
    if (k->ne[0] != q->ne[0]) return false;
    if (q->ne[2] > m->ne[1]) return false;
    if (q->ne[1] != w->ne[0]) return false;
    if (q->ne[2] != w->ne[1]) return false;
    if (q->type != GGML_TYPE_F32) return false;
    if (m->type != GGML_TYPE_F32 && m->type != GGML_TYPE_F16 && m->type != GGML_TYPE_I32) return false;
    if (bk) {
        if (c) return false;
        if (bk->type != GGML_TYPE_I32) return false;
        if (bk_block_size <= 0 || n_kv % bk_block_size != 0) return false;
        if (bk->ne[1] != q->ne[2]) return false;
    }

    std::vector<uint32_t> bk_bits;
    if (bk) {
        bk_bits.resize((n_kv / bk_block_size + 31)/32);
    }

    auto work_size = iqk_idx_topk_work_wbs_per_thread(dst, nth);
    auto work_all = (char *)work_buffer;
    ggml_from_float_t from_float = nullptr;

    auto k_type = k->type;
    int num_k_rows = 1;
    if (q->ne[2] >= nth) {
        auto requant_type = MulMat::is_dequant_better(k_type, q->ne[1]);
        if (requant_type != k_type) {
            int nr = MulMat::num_rows(requant_type);
            if (k->ne[1] % nr == 0 && k->ne[1] % k_indexer_chunks == 0 && k_indexer_chunks % nr == 0) {
                k_type = requant_type;
                num_k_rows = nr;
            }
            //else if (ith == 0) {
            //    printf("Not repacking K from %s to %s because %d, %d, %d\n", ggml_type_name(k->type), ggml_type_name(requant_type),
            //            k->ne[1] % nr == 0, k->ne[1] % k_indexer_chunks == 0, k_indexer_chunks % nr == 0);
            //}
        }
    }

    auto tt = ggml_internal_get_type_traits(k_type);

    size_t quantize_size = 0;
    auto q_type = q->type;
    auto row_size_q = q->nb[1];
    if (tt.is_quantized && tt.vec_dot_type != q->type) {
        auto ttq = ggml_internal_get_type_traits(tt.vec_dot_type);
        from_float = ttq.from_float;
        row_size_q = ggml_row_size(tt.vec_dot_type, q->ne[0]);
        quantize_size = row_size_q * q->ne[1];
        q_type = tt.vec_dot_type;
    }
#ifdef __aarch64__
    else if (k_type == GGML_TYPE_F16 && q_type == GGML_TYPE_F32) {
        // arm: iqk_set_kernels_float provides f16 x f16 but not f16 x f32; convert the q rows to f16
        auto ttq = ggml_internal_get_type_traits(GGML_TYPE_F16);
        from_float = ttq.from_float;
        row_size_q = ggml_row_size(GGML_TYPE_F16, q->ne[0]);
        quantize_size = row_size_q * q->ne[1];
        q_type = GGML_TYPE_F16;
    }
#endif

    MulMat mm;
    if (!MulMat::prepare(int(k_type), int(q_type), k->ne[0], mm, q->ne[1])) {
        return false;
    }

    auto k_data = k->data;
    auto k_nb1  = k->nb[1];
    if (k_type != k->type) {
        auto row_size = ggml_row_size(k_type, k->ne[0]);
        k_data = work_all;
        work_all += row_size * k->ne[1];
        int nk_tot = k->ne[1] / num_k_rows;
        int npt = (nk_tot + nth - 1)/nth;
        int first = npt*ith;
        int last  = std::min(nk_tot, first + npt);
        if (last > first) {
            if (!iqk_convert_repack(int(k->type), k->ne[0], (const char *)k->data + first*num_k_rows*k->nb[1], k->nb[1],
                        (char *)k_data + first*num_k_rows*row_size, k->ne[0], (last - first)*num_k_rows)) {
                GGML_ABORT("Fatal error");
            }
        }
        k_nb1 = row_size;
        barrier(barrier_data);
    }

    auto work = work_all + ith*work_size;

    if (q->ne[2] >= nth) {
        auto kq = (float *)(work + quantize_size);
        auto score = kq + k_indexer_chunks*q->ne[1];
        auto score_c = c ? score + k->ne[1] : score;
        auto sorted = (int32_t *)(score_c + n_kv);
        auto slice_end = (char *)work + work_size;
        auto kept = (uint32_t *)(slice_end - ((n_b + 31)/32)*sizeof(uint32_t));
        auto group_score = (float *)((char *)kept - n_b*sizeof(float));
        //auto idx_inf = sorted + k->ne[1];
        //auto idx_aux = idx_inf + k->ne[1];
        //auto counts  = idx_aux + k->ne[1];
        for (int iq = ith; iq < q->ne[2]; iq += nth) {
            auto bmask = (c && bm) ? (const uint32_t *)((const char *)bm->data + iq*bm->nb[1]) : nullptr;
            auto this_q = (const char *)q->data + iq*q->nb[2];
            auto this_w = (const float *)((const char *)w->data + w->nb[1]*iq);
            bool done = false;
            int first_k = 0, last_k = k->ne[1];
            if (false && c && m->type == GGML_TYPE_F16 && group_size > 1) {
                // Something is wrong with this code (and that's why the 'false && ...').
                // Do you see the bug?
                // If you do, fix it! It saves a bunch of computations when we have multiple sequences.
                const ggml_half h_boost = ggml_fp32_to_fp16(65504.f);
                auto row = (const uint16_t *)((const char *)m->data + iq*m->nb[1]);
                auto frow = (const ggml_half *)row;
                int last_visible = -1;
                int first_visible = 0;
                for (; first_visible < n_kv && row[first_visible] != 0; first_visible += group_size);
                if (first_visible < n_kv) {
                    for (int j = first_visible + group_size-1; j < n_kv; j += group_size) {
                        if (row[j] == 0) last_visible = j;
                    }
                    int nhave = (last_visible + 1 - first_visible) / group_size;
                    int nneed = n_top_k / group_size;
                    if (nhave <= nneed) {
                        auto result = (int *)((char *)dst->data + dst->nb[1]*iq);
                        for (int j = 0; j < group_size*nhave; ++j) result[j] = first_visible + j;
                        int nin = group_size*nhave;
                        for (int j = first_visible + group_size*nhave + 1; j < n_kv && nin < n_top_k; ++j) {
                            if (frow[j] == h_boost) result[nin++] = j;
                        }
                        for (; nin < n_top_k; ++nin) result[nin] = n_kv - 1;
                        continue;
                    }
                    first_k = first_visible / group_size;
                    last_k  = (last_visible + 1) / group_size;
                    if ((last_k - first_k) % 32 != 0) {
                        int n32 = 32*((last_k - first_k)/32) + 32;
                        last_k  = std::min<int>(first_k + n32, k->ne[1]);
                        first_k = last_k - n32;
                        GGML_ASSERT(first_k >= 0);
                    }
                    for (int j = 0; j < first_k; ++j) score[j] = -INFINITY;
                    for (int j = last_k; j < int(k->ne[1]); ++j) score[j] = -INFINITY;
                } else {
                    auto result = (int *)((char *)dst->data + dst->nb[1]*iq);
                    for (int j = 0; j < n_top_k; ++j) result[j] = j;
                    continue;
                }
            }
#ifdef __AVX2__
            if (k_type == GGML_TYPE_F16 && q->type == GGML_TYPE_F32 && k->ne[1] % 32 == 0 && q->ne[1] % 8 == 0) {
                auto k_repacked = (float *)(sorted + n_kv);
                auto kq_local = k_repacked + 32*k->ne[0];
                for (int ik = first_k; ik < last_k; ik += 32) {
                    if (bmask && bmask[ik/32] == 0) {
                        continue;
                    }
                    iqk_repack_f16(32, k->ne[0], (const char *)k->data + k->nb[1]*ik, k->nb[1], k_repacked);
                    for (int iq = 0; iq < (int)q->ne[1]; iq += 8) {
                        iqk_mul_f32_f32_r<8>(k->ne[0], 32, q->nb[1]/sizeof(float), k_repacked,
                                (const float *)(this_q + iq*q->nb[1]), kq_local + 32*iq);
                    }
                    __m256 acc[4];
                    if (c) {
                        for (int i = 0; i < 4; ++i) acc[i] = _mm256_setzero_ps();
                    } else if (m->type == GGML_TYPE_I32) {
                        iqk_indexer_mask_row(m, iq, ik, 32, score + ik);
                        for (int k = 0; k < 4; ++k) acc[k] = _mm256_loadu_ps(score + ik + 8*k);
                    } else if (m->type == GGML_TYPE_F32) {
                        auto m32 = (const float *)((const char *)m->data + iq*m->nb[1]) + ik;
                        for (int k = 0; k < 4; ++k) acc[k] = _mm256_loadu_ps(m32 + 8*k);
                    } else {
                        auto m16 = (const ggml_fp16_t *)((const char *)m->data + iq*m->nb[1]) + ik;
                        for (int k = 0; k < 4; ++k) acc[k] = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)m16 + k));
                    }
                    auto kq_i = kq_local;
                    for (int i = 0; i < int(q->ne[1]); ++i) {
                        auto vw = _mm256_set1_ps(this_w[i]);
                        for (int k = 0; k < 4; ++k) {
                            auto relu = _mm256_max_ps(_mm256_setzero_ps(), _mm256_loadu_ps(kq_i + 8*k));
                            acc[k] = _mm256_fmadd_ps(vw, relu, acc[k]);
                        }
                        kq_i += 32;
                    }
                    for (int k = 0; k < 4; ++k) _mm256_storeu_ps(score + ik + 8*k, acc[k]);
                }
                done = true;
            }
#endif
            if (!done) {
            if (from_float) {
                for (int ih = 0; ih < q->ne[1]; ++ih) from_float((const float *)(this_q + ih*q->nb[1]), work + ih*row_size_q, q->ne[0]);
                this_q = work;
            }
            int n_visible_k = last_k - first_k;
            int n_step = (n_visible_k + k_indexer_chunks - 1)/k_indexer_chunks;
            for (int i_step = 0; i_step < n_step; ++i_step) {
                int nk = std::min(k_indexer_chunks, last_k - (first_k + i_step*k_indexer_chunks));
                DataInfo info{kq, this_q, (size_t)nk, (size_t)row_size_q, 0, 1, nullptr, 0};
                mm.mul_mat_NxM(k->ne[0], (const char *)k_data + first_k + i_step*k_indexer_chunks*k_nb1, k_nb1, info, nk, q->ne[1]);

                auto kq_i = kq;
                auto this_score = score + first_k + i_step*k_indexer_chunks;

                if (!c) {
                    iqk_indexer_mask_row(m, iq, first_k + i_step*k_indexer_chunks, nk, this_score);
                } else {
                    for (int i = 0; i < nk; ++i) this_score[i] = 0;
                }
#ifdef __AVX2__
                if constexpr (k_indexer_chunks == 64) {
                    if (nk == k_indexer_chunks) {
                        __m256 acc[k_indexer_chunks/8];
                        for (int j = 0; j < k_indexer_chunks/8; ++j) acc[j] = _mm256_loadu_ps(this_score + 8*j);
                        for (int i = 0; i < int(q->ne[1]); ++i) {
                            auto wi = _mm256_set1_ps(this_w[i]);
                            for (int j = 0; j < k_indexer_chunks/8; ++j) {
                                auto relu = _mm256_max_ps(_mm256_setzero_ps(), _mm256_loadu_ps(kq_i + 8*j));
                                acc[j] = _mm256_fmadd_ps(wi, relu, acc[j]);
                            }
                            kq_i += k_indexer_chunks;
                        }
                        for (int j = 0; j < k_indexer_chunks/8; ++j) _mm256_storeu_ps(this_score + 8*j, acc[j]);
                        continue;
                    }
                }
#endif
                for (int i = 0; i < int(q->ne[1]); ++i) {
                    float wi = this_w[i];
                    for (int j = 0; j < nk; ++j) {
                        float relu = kq_i[j] > 0.0f ? kq_i[j] : 0.0f;
                        this_score[j] += wi * relu;
                    }
                    kq_i += nk;
                }
            }
            }

            // Here iqk_bucket_topk is not faster than just using std::partial_sort, so no need to allocate the extra
            // work buffers.
            // iqk_bucket_topk(k->ne[1], n_top_k, score, sorted, idx_inf, k_n_bucket, counts, idx_aux);

            if (select_groups) {
                iqk_indexer_group_max(n_b, group_size, score, group_score);
                for (int j = 0; j < n_b; ++j) sorted[j] = j;
                std::partial_sort(sorted, sorted + n_top_k, sorted + n_b,
                        [group_score] (int32_t l, int32_t r) -> bool { return group_score[l] > group_score[r]; });
                std::memcpy((char *)dst->data + dst->nb[1]*iq, sorted, n_top_k*sizeof(int32_t));
                if (top_k_out) {
                    const int n_top_out = (int) top_k_out->ne[0];
                    iqk_indexer_group_keep(n_kv, n_b, group_size, n_top_k, sorted, score, kept);
                    for (int j = 0; j < n_kv; ++j) sorted[j] = j;
                    std::partial_sort(sorted, sorted + n_top_out, sorted + n_kv,
                            [score] (int32_t l, int32_t r) -> bool { return score[l] > score[r]; });
                    std::memcpy((char *)top_k_out->data + top_k_out->nb[1]*iq, sorted, n_top_out*sizeof(int32_t));
                }
                continue;
            }
            if (bmask && k->ne[1] > n_top_k / group_size) {
                auto result = (int32_t *)((char *)dst->data + dst->nb[1]*iq);
                iqk_indexer_select_blocks(k->ne[1], n_top_k/group_size, group_size, score, sorted, bmask,
                        (const ggml_half *)((const char *)m->data + iq*m->nb[1]), n_kv, result);
                continue;
            }
            if (bk) {
                std::fill(bk_bits.begin(), bk_bits.end(), 0u);
                const int32_t * ids = (const int32_t *)((const char *)bk->data + iq*bk->nb[1]);
                const int n_ids = (int) bk->ne[0];
                const int n_bk_blocks = n_kv / bk_block_size;
                for (int j = 0; j < n_ids; ++j) {
                    const int b = ids[j];
                    if (b >= 0 && b < n_bk_blocks) bk_bits[b >> 5] |= 1u << (b & 31);
                }
                for (int j = 0; j < n_kv; ++j) {
                    const int b = j / bk_block_size;
                    if ((bk_bits[b >> 5] & (1u << (b & 31))) == 0) score[j] = -INFINITY;
                }
            }
            for (int j = 0; j < n_kv; ++j) sorted[j] = j;
            if (c) {
                if (m->type == GGML_TYPE_F16 && group_size > 1 && n_top_k % group_size == group_size - 1) {
                    const ggml_half h_boost = ggml_fp32_to_fp16(65504.f);
                    auto row = (const uint16_t *)((const char *)m->data + iq*m->nb[1]);
                    auto frow = (const ggml_half *)row;
                    int last_visible = -1;
                    int first_visible = 0;
                    for (; first_visible < n_kv && row[first_visible] != 0 && frow[first_visible] != h_boost; first_visible += group_size);
                    if (first_visible < n_kv) {
                        for (int j = first_visible + group_size-1; j < n_kv; j += group_size) {
                            if (row[j] == 0) last_visible = j;
                        }
                        int nhave = (last_visible + 1 - first_visible) / group_size;
                        int nneed = n_top_k / group_size;
                        if (nhave <= nneed) {
                            for (int j = 0; j < n_top_k; ++j) sorted[j] = std::min<int>(first_visible + j, n_kv - 1);
                        } else {
                            GGML_ASSERT(nneed <= k->ne[1]);
                            auto aux = (int *)score_c;
                            first_visible /= group_size;
                            for (int j = 0; j < nhave; ++j) aux[j] = first_visible + j;
                            //std::nth_element is slightly faster than std::partial_sort. Leaving it here commented out so we remember we tried.
                            //std::partial_sort(aux, aux + nneed, aux + std::min<int>(k->ne[1], nhave+1), [score] (int32_t l, int32_t r) -> bool { return score[l] > score[r] || (score[l] == score[r] && l < r); });
                            std::nth_element(aux, aux + nneed, aux + nhave, [score] (int32_t l, int32_t r) -> bool { return score[l] > score[r] || (score[l] == score[r] && l < r); });
                            for (int j = 0; j < nneed; ++j) {
                                for (int k = 0; k < group_size; ++k) sorted[group_size*j + k] = group_size*aux[j] + k;
                            }
                            int nextra = 0;
                            auto extra_sorted = sorted + group_size*nneed;
                            for (int j = (first_visible + nhave)*group_size; j < n_kv && nextra < group_size - 1; ++j) {
                                if (frow[j] == h_boost) extra_sorted[nextra++] = j;
                            }
                            int last_kv = n_kv - 1;
                            for (; nextra < group_size - 1; ++nextra) extra_sorted[nextra] = last_kv--;
                        }
                    }
                } else {
                    iqk_indexer_mask_row(m, iq, 0, n_kv, score_c);
                    auto idx = (const int32_t *)c->data;
                    for (int j = 0; j < n_kv; ++j) score_c[j] += score[idx[j]];
                    std::partial_sort(sorted, sorted + n_top_k, sorted + n_kv, [score_c] (int32_t l, int32_t r) -> bool { return score_c[l] > score_c[r]; });
                }
            } else {
                std::partial_sort(sorted, sorted + n_top_k, sorted + n_kv, [score] (int32_t l, int32_t r) -> bool { return score[l] > score[r]; });
            }
            std::memcpy((char *)dst->data + dst->nb[1]*iq, sorted, n_top_k*sizeof(int32_t));
        }
        return true;
    }

    if (k->ne[1] % 32 != 0) return false; // we can assume cache size is a multiple of at least 32
    int n32 = k->ne[1] / 32;

    // We have more than 1 thread per q row
    // To not make it too complicated, let's just have all threads process the same row

    int npt = (n32 + nth - 1)/nth;
    int ith_mid = nth;
    int n_this_thread = npt;
    int first = ith*npt;
    if (npt*nth > n32) {
        ith_mid = n32 - nth*(npt - 1);
        if (ith >= ith_mid) {
            --n_this_thread;
            first = ith_mid*npt + (ith - ith_mid)*n_this_thread;
        }
    }
    n_this_thread *= 32;
    first *= 32;
    auto q_data = (const char *)q->data;
    auto qnb2 = q->nb[2];
    if (from_float) {
        auto quantized = (char *)work_buffer;
        if (ith < q->ne[2]) {
            auto this_q = q_data + ith*q->nb[2];
            for (int ih = 0; ih < q->ne[1]; ++ih) from_float((const float *)(this_q + ih*q->nb[1]), quantized + quantize_size*ith + ih*row_size_q, q->ne[0]);
        }
        qnb2 = quantize_size;
        q_data = quantized;
        work += quantize_size;

        barrier(barrier_data);
    }
    auto kq = (float *)((char *)work_buffer + quantize_size*q->ne[2]);
    auto kq_th = kq + first*q->ne[1];
    auto score = kq + k->ne[1]*q->ne[1];
    auto score_th = score + first;
    auto score_c = c ? score + k->ne[1] : score;
    auto sorted = (int32_t *)(score_c + n_kv);
    auto idx_inf = sorted + n_kv;
    auto idx_aux = idx_inf + n_kv;
    auto counts  = idx_aux + n_kv;
    auto group_score = (float *)(counts + k_n_bucket);
    auto kept = (uint32_t *)(group_score + n_b);
    for (int iq = 0; iq < q->ne[2]; ++iq) {
        if (n_this_thread > 0) {
            auto this_q = q_data + iq*qnb2;
            auto this_w = (const float *)((const char *)w->data + w->nb[1]*iq);
            DataInfo info{kq_th, this_q, (size_t)n_this_thread, (size_t)row_size_q, 0, 1, nullptr, 0};
            mm.mul_mat_NxM(k->ne[0], (const char *)k->data + first*k->nb[1], k->nb[1], info, n_this_thread, q->ne[1]);
            if (!c) {
                iqk_indexer_mask_row(m, iq, first, n_this_thread, score_th);
            } else {
                for (int j = 0; j < n_this_thread; ++j) score_th[j] = 0.0f;
            }
            auto kq_i = kq_th;
            for (int i = 0; i < int(q->ne[1]); ++i) {
                float wi = this_w[i];
                for (int j = 0; j < n_this_thread; ++j) {
                    float relu = kq_i[j] > 0.0f ? kq_i[j] : 0.0f;
                    score_th[j] += wi * relu;
                }
                kq_i += n_this_thread;
            }
        }
        barrier(barrier_data);
        if (select_groups) {
            for (int b = ith; b < n_b; b += nth) {
                const float * s = score + b*group_size;
                float mx = -INFINITY;
                for (int i = 0; i < group_size; ++i) {
                    mx = fmaxf(mx, s[i]);
                }
                group_score[b] = mx;
            }
            barrier(barrier_data);
            if (ith == 0) {
                for (int b = n_b - 1; b >= 0; --b) {
                    if (group_score[b] > -INFINITY) {
                        group_score[b] = FLT_MAX;
                        break;
                    }
                }
                iqk_bucket_topk(n_b, n_top_k, group_score, sorted, idx_inf, k_n_bucket, counts, idx_aux);
                std::memcpy((char *)dst->data + dst->nb[1]*iq, sorted, n_top_k*sizeof(int32_t));
            }
            if (top_k_out) {
                const int n_top_out = (int) top_k_out->ne[0];
                barrier(barrier_data);
                if (ith == 0) {
                    iqk_indexer_group_keep(n_kv, n_b, group_size, n_top_k, sorted, score, kept);
                    iqk_bucket_topk(n_kv, n_top_out, score, sorted, idx_inf, k_n_bucket, counts, idx_aux);
                    std::memcpy((char *)top_k_out->data + top_k_out->nb[1]*iq, sorted, n_top_out*sizeof(int32_t));
                }
            }
            if (iq + 1 < q->ne[2]) {
                barrier(barrier_data);
            }
            continue;
        }
        auto bmask = c && bm ? (const uint32_t *)((const char *)bm->data + iq*bm->nb[1]) : nullptr;
        if (bmask && k->ne[1] > n_top_k/group_size) {
            if (ith == 0) {
                auto result = (int32_t *)((char *)dst->data + dst->nb[1]*iq);
                iqk_indexer_select_blocks(k->ne[1], n_top_k/group_size, group_size, score, (int32_t *)score_c, bmask,
                        (const ggml_half *)((const char *)m->data + iq*m->nb[1]), n_kv, result);
            }
            if (iq + 1 < q->ne[2]) {
                barrier(barrier_data);
            }
            continue;
        }
        if (ith == 0) {
            if (bk) {
                std::fill(bk_bits.begin(), bk_bits.end(), 0u);
                const int32_t * ids = (const int32_t *)((const char *)bk->data + iq*bk->nb[1]);
                const int n_ids = (int) bk->ne[0];
                const int n_bk_blocks = n_kv / bk_block_size;
                for (int j = 0; j < n_ids; ++j) {
                    const int b = ids[j];
                    if (b >= 0 && b < n_bk_blocks) bk_bits[b >> 5] |= 1u << (b & 31);
                }
                for (int j = 0; j < n_kv; ++j) {
                    const int b = j / bk_block_size;
                    if ((bk_bits[b >> 5] & (1u << (b & 31))) == 0) score[j] = -INFINITY;
                }
            }
            bool done = false;
            if (c) {
                if (m->type == GGML_TYPE_F16 && group_size > 1 && n_top_k % group_size == group_size - 1) {
                    const ggml_half h_boost = ggml_fp32_to_fp16(65504.f);
                    auto row = (const uint16_t *)((const char *)m->data + iq*m->nb[1]);
                    auto frow = (const ggml_half *)row;
                    int first_visible = 0;
                    for (; first_visible < n_kv && row[first_visible] != 0 && frow[first_visible] != h_boost; first_visible += group_size);
                    if (first_visible >= n_kv) {
                        for (int j = 0; j < n_top_k; ++j) sorted[j] = j;
                    } else {
                        int last_visible = -1;
                        for (int j = first_visible + group_size-1; j < n_kv; j += group_size) {
                            if (row[j] == 0) last_visible = j;
                        }
                        int nhave = (last_visible + 1 - first_visible) / group_size;
                        int nneed = n_top_k / group_size;
                        if (nhave <= nneed) {
                            for (int j = 0; j < n_top_k; ++j) sorted[j] = std::min<int>(n_kv - 1, first_visible + j);
                        } else {
                            GGML_ASSERT(nneed <= k->ne[1]);
                            first_visible /= group_size;
                            auto aux = (int *)score_c;
                            for (int j = 0; j < nhave; ++j) aux[j] = first_visible + j;
                            //std::nth_element is slightly faster than std::partial_sort. Leaving it here commented out so we remember we tried.
                            //std::partial_sort(aux, aux + nneed, aux + std::min<int>(k->ne[1], nhave+1), [score] (int32_t l, int32_t r) -> bool { return score[l] > score[r] || (score[l] == score[r] && l < r); });
                            std::nth_element(aux, aux + nneed, aux + nhave, [score] (int32_t l, int32_t r) -> bool { return score[l] > score[r] || (score[l] == score[r] && l < r); });
                            for (int j = 0; j < nneed; ++j) {
                                for (int k = 0; k < group_size; ++k) sorted[group_size*j + k] = group_size*aux[j] + k;
                            }
                            int nin = nneed*group_size;
                            for (int j = (first_visible + nhave)*group_size; j < n_kv && nin < n_top_k; ++j) {
                                if (frow[j] == h_boost) sorted[nin++] = j;
                            }
                            int last_kv = n_kv - 1;
                            for (; nin < n_top_k; ++nin) sorted[nin] = last_kv--;
                        }
                    }
                    done = true;
                } else {
                    iqk_indexer_mask_row(m, iq, 0, n_kv, score_c);
                    auto idx = (const int32_t *)c->data;
                    for (int j = 0; j < n_kv; ++j) score_c[j] += score[idx[j]];
                }
            }
            if (!done) {
                iqk_bucket_topk(n_kv, n_top_k, score_c, sorted, idx_inf, k_n_bucket, counts, idx_aux);
            }
            std::memcpy((char *)dst->data + dst->nb[1]*iq, sorted, n_top_k*sizeof(int32_t));
        }
        if (iq + 1 < q->ne[2]) {
            barrier(barrier_data);
        }
    }

    return true;
}

#else  // IQK_IMPLEMENT

#include "ggml-impl.h"

extern "C" IQK_API bool iqk_mul_mat(int, long, long, long, int, const void *, long, int, const void *, long, float *, long, int, int) {
    GGML_ABORT("Unsupported CPU. You may need to manually set compilation flags\n");
    return false;
}

extern "C" IQK_API bool iqk_mul_mat_4d(long /*Nx*/, long /*Ny*/, long /*ne00*/,
        long /*ne02*/, long /*ne03*/, long /*ne12*/, long /*ne13*/,
        long /*nb02*/, long /*nb03*/, long /*nb12*/, long /*nb13*/, long /*nb2*/, long /*nb3*/,
        int /*typeA*/, const void * /*A*/, long /*strideA*/,
        int /*typeB*/, const void * /*B*/, long /*strideB*/,
        float * /*C*/, long /*stride_C*/, int /*ith*/, int /*nth*/, const iqk_exact_cols * /*aec*/) {
    GGML_ABORT("Unsupported CPU. You may need to manually set compilation flags\n");
    return false;
}

extern "C" IQK_API bool iqk_mul_mat_moe(long, long, long, int, int, const void *, long, int, const void *, long, float *, long, long,
        const void *, int, int) {
    GGML_ABORT("Unsupported CPU. You may need to manually set compilation flags\n");
    return false;
}

extern "C" IQK_API bool iqk_moe_fused_up_gate(long /*Nx*/, long /*Ny*/, long /*ne00*/, int /*ne11*/, int /*unary_op*/,
        int /*typeA*/, const void * /*Aup*/, const void * /*Agate*/, long /*strideA*/,
        int /*typeB*/, const void * /*B*/, long /*strideB*/,
        float * /*C*/, long /*nb1*/, long /*nb2*/, const void * /*vrow_mapping*/, float,
        float, float, int /*ith*/, int /*nth*/, const iqk_exact_cols *, const iqk_exact_cols *) {
    GGML_ABORT("Unsupported CPU. You may need to manually set compilation flags\n");
    return false;
}

bool iqk_fused_delta_net(int, int, int, int, int, int,
        size_t, size_t, size_t,
        const float *, const float *, const float *, const float *, const float *,
        const float *, float *, float *, float *, int, int, int) {
    return false;
}

bool iqk_indexer_topk(struct ggml_tensor *, void *, barrier_t, void *, int, int) {
    return false;
}

size_t iqk_idx_topk_work_buffer_size(const struct ggml_tensor *, int) {
    return 0;
}

#endif
