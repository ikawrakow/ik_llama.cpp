//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//

#include "common.cuh"

#define MMVQ_MAX_BATCH_SIZE 8 // Max. batch size for which to use MMVQ kernels.
// sm_60 has no MMQ, so it uses MMVQ up to 16 columns: kernels for 9-12 columns (compiled for sm_60 only),
// launches of at most MMVQ_MAX_BATCH_SIZE columns for 13-16.
#define MMVQ_MAX_BATCH_SIZE_PASCAL 16
#define MMVQ_MAX_NCOLS_PASCAL 12

// Largest batch for which MMVQ is used instead of MMQ, measured on 3090 and 4070. These limits are too low for small tensors and for Blackwell.
static inline int ggml_cuda_mmvq_max_batch_size(const ggml_tensor * src0, int cc) {
    if (cc == CC_PASCAL && ggml_cuda_highest_compiled_arch(cc) == CC_PASCAL) return MMVQ_MAX_BATCH_SIZE_PASCAL;
    if (cc < CC_AMPERE || cc >= 1000 || src0->ne[1] <= 2048) return MMVQ_MAX_BATCH_SIZE;
    const bool ada = cc >= CC_ADA_LOVELACE;
    switch (src0->type) {
        case GGML_TYPE_Q3_K:
            return ada ? 2 : 1;
        case GGML_TYPE_Q2_K:
            return 2;
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
            return ada ? 3 : 2;
        case GGML_TYPE_IQ2_KL:
        case GGML_TYPE_IQ2_KS:
            return 3;
        case GGML_TYPE_IQ2_K:
        case GGML_TYPE_IQ3_K:
        case GGML_TYPE_IQ3_KS:
            return ada ? 4 : 3;
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ5_K:
            return ada ? 5 : 3;
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ6_K:
            return ada ? 6 : 3;
        case GGML_TYPE_IQ2_XS:
            return ada ? 8 : 3;
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_IQ2_KT:
            return 5;
        case GGML_TYPE_IQ1_KT:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ3_KT:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ4_K:
            return ada ? 6 : 5;
        case GGML_TYPE_IQ4_KT:
            return ada ? 7 : 5;
        case GGML_TYPE_Q6_0:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ4_KS:
        case GGML_TYPE_IQ5_KS:
            return ada ? 8 : 5;
        case GGML_TYPE_Q4_0:
            return ada ? 7 : 6;
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_IQ3_S:
            return ada ? 8 : 6;
        case GGML_TYPE_NVFP4_KS:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_IQ4_KSS:
        case GGML_TYPE_IQ4_NL:
            return 7;
        default:
            return MMVQ_MAX_BATCH_SIZE;
    }
}

void ggml_cuda_op_mul_mat_vec_q_biased(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const ggml_tensor * bias,
    const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

void ggml_cuda_op_mul_mat_vec_q(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
    const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

bool ggml_cuda_mmvq_type_supported(ggml_type src0_type);

void ggml_cuda_op_mul_mat_vec_q_3D(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

void ggml_cuda_op_mul_mat_vec_q_id(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
    const ggml_tensor * bias,
    const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

void ggml_cuda_op_fused_mul_mat_vec_q_id(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
    const ggml_tensor * bias_u, const ggml_tensor * bias_g,
    const char * src0_dd_u, const char * src0_dd_g, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, ggml_unary_op unary_op, float limit, float beta, float beta_linear, cudaStream_t stream);

bool ggml_cuda_op_mul_mat_vec_nt_dual_id(const ggml_tensor * src0_u, const ggml_tensor * src0_g, const ggml_tensor * ids,
        const char * src1_ddq, int64_t src1_nb2, float * dst_u, float * dst_g, int64_t dst_nb2, int64_t src1_padded_row_size, cudaStream_t stream);

bool ggml_cuda_op_mul_mat_vec_nt_dual(const ggml_tensor * src0_u, const ggml_tensor * src0_g, const ggml_tensor * src1,
        const char * src1_ddq, float * dst_u, float * dst_g, int64_t src1_padded_row_size, cudaStream_t stream);
