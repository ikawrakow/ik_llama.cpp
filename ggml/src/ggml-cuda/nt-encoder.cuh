#pragma once

#include "common.cuh"

size_t ggml_cuda_quantize_nt4(int device, const float * src, void * dst, int64_t nrows, int64_t n_per_row, int64_t nslice,
        const float * imatrix);

size_t ggml_cuda_quantize_nt3(int device, const float * src, void * dst, int64_t nrows, int64_t n_per_row, int64_t nslice,
        const float * imatrix);
