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

static inline int ggml_cuda_mmvq_max_batch_size(int cc) {
    return cc == CC_PASCAL && ggml_cuda_highest_compiled_arch(cc) == CC_PASCAL ? MMVQ_MAX_BATCH_SIZE_PASCAL : MMVQ_MAX_BATCH_SIZE;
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
