#pragma once

#include "iqk_common.h"

#ifdef IQK_IMPLEMENT

#include <array>

#ifdef __AVX512F__
bool iqk_convert_bf16_r16(int n, const void * vx, size_t bx, void * vy, int nrc_x);
#endif
bool iqk_convert_f16_r8(int n, const void * vx, size_t bx, void * vy, int nrc_x);

bool iqk_set_kernels_float(int ne00, int typeA, int typeB, std::array<mul_mat_t, IQK_MAX_NY>& kernels);

bool iqk_set_kernels_f8(int typeA, int typeB, std::array<mul_mat_t, IQK_MAX_NY>& kernels);

bool iqk_convert_f8(int typeA, int n, const void * vx, size_t bx, void * vy, size_t stride_y, int nrc_x);

void iqk_convert_f8_q80(int typeA, int n, const void * vx, size_t bx, void * vy, size_t stride_y, int nrc_x);

void iqk_gemm_default_floats(int D, int nq, const char * vx, size_t bx, DataInfo& info, int k_step);

#if defined(__ARM_FEATURE_BF16)
void iqk_gemm_bf16_fa(int D, int nq, const char * vx, size_t bx, DataInfo& info, int k_step);
#endif

#endif
