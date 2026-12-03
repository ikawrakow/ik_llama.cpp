#include "ggml-cuda/common.cuh"
#include "ggml.h"
#include "topk-moe.cuh"

/*
    This kernel does the following:
    1. softmax over the logits per token [n_experts, n_tokens]
    2. argmax reduce over the top-k (n_experts_used) logits
    3. write weights + ids to global memory

    It is intended as fusion of softmax->top-k->get_rows pipeline for MoE models
*/
static constexpr int topk_moe_rows_per_block = 4;

template <size_t n_experts, bool normalize>
__launch_bounds__(topk_moe_rows_per_block * WARP_SIZE, 1) __global__ void topk_moe_cuda(const float * logits,
                                                                  float *       weights,
                                                                  int32_t *     ids,
                                                                  const float * bias,
                                                                  const int     n_rows,
                                                                  const int     n_expert_used) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= n_rows) {
        return;
    }

    logits += n_experts * row;
    weights += n_expert_used * row;
    ids += n_experts * row;

    constexpr int experts_per_thread = (n_experts > WARP_SIZE) ? n_experts / WARP_SIZE : 1;

    float logits_r[experts_per_thread];

#pragma unroll
    for (int i = 0; i < n_experts; i += WARP_SIZE) {
        const int expert        = i + threadIdx.x;
        logits_r[i / WARP_SIZE] = expert < n_experts ? logits[expert] + (bias ? bias[expert] : 0.0f) : -INFINITY;
    }

    // the outputs may overlap the logits of other rows in this block
    __syncthreads();

    float max_val = logits_r[0];

#pragma unroll
    for (int i = 1; i < experts_per_thread; i++) {
        const float val = logits_r[i];
        max_val         = max(val, max_val);
    }

    max_val = warp_reduce_max(max_val);

    float wt[experts_per_thread];
    float tmp = 0.f;

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const float val = logits_r[i];
        wt[i]           = expf(val - max_val);
        tmp += wt[i];
    }

    tmp = warp_reduce_sum(tmp);

    const float inv_sum = 1.0f / tmp;
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        wt[i] = wt[i] * inv_sum;
    }

    //at this point, each thread holds a portion of softmax,
    //we do the argmax reduce over n_expert_used, each time marking
    //the expert weight as -inf to exclude from the next iteration

    [[maybe_unused]] float sum_selected = 0;
    for (int k = 0; k < n_expert_used; k++) {
        float max_val    = wt[0];
        int   max_expert = threadIdx.x;

#pragma unroll
        for (int i = 1; i < experts_per_thread; i++) {
            const int expert = threadIdx.x + i * WARP_SIZE;
            if (expert < n_experts && wt[i] > max_val) {
                max_val    = wt[i];
                max_expert = expert;
            }
        }

#pragma unroll
        for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2) {
            const float val    = __shfl_xor_sync(0xFFFFFFFF, max_val, mask, WARP_SIZE);
            const int   expert = __shfl_xor_sync(0xFFFFFFFF, max_expert, mask, WARP_SIZE);
            if (val > max_val) {
                max_val    = val;
                max_expert = expert;
            }
        }

        sum_selected += max_val;
        if ((max_expert & (WARP_SIZE - 1)) == threadIdx.x) {
            wt[max_expert / WARP_SIZE] = -INFINITY;

            weights[k] = max_val;
            ids[k]     = max_expert;
        }
    }

    if (!normalize) return;

    __syncthreads();

    float norm = 1/sum_selected;
    for (int k = threadIdx.x; k < n_expert_used; k += WARP_SIZE) {
        weights[k] *= norm;
    }

}

__launch_bounds__(4 * WARP_SIZE, 1) __global__ void simple_moe_cuda(const float * logits,
                                                                    float *       weights,
                                                                    int32_t *     ids,
                                                                    const int     n_rows,
                                                                    const int     n_experts) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= n_rows) {
        return;
    }

    logits  += n_experts * row;
    weights += n_experts * row;
    ids     += n_experts * row;

    float max_val = -INFINITY;
#pragma unroll
    for (int i = threadIdx.x; i < n_experts; i += WARP_SIZE) {
        max_val = max(max_val, logits[i]);
        ids[i]  = i;
    }

    max_val = warp_reduce_max(max_val);

    float sum = 0;
#pragma unroll
    for (int i = threadIdx.x; i < n_experts; i += WARP_SIZE) {
        weights[i] = expf(logits[i] - max_val);
        sum += weights[i];
    }

    sum = warp_reduce_sum(sum);
    float norm = 1/sum;
#pragma unroll
    for (int i = threadIdx.x; i < n_experts; i += WARP_SIZE) {
        weights[i] *= norm;
    }
}

template <bool normalize>
static void launch_topk_moe_cuda(ggml_backend_cuda_context & ctx,
                                 const float *               logits,
                                 float *                     weights,
                                 int32_t *                   ids,
                                 const float *               bias,
                                 const int                   n_rows,
                                 const int                   n_expert,
                                 const int                   n_expert_used) {
    const int    rows_per_block = topk_moe_rows_per_block;
    dim3         grid_dims((n_rows + rows_per_block - 1) / rows_per_block, 1, 1);
    dim3         block_dims(WARP_SIZE, rows_per_block, 1);
    cudaStream_t stream = ctx.stream();

    if (n_expert_used == n_expert) {
        simple_moe_cuda<<<grid_dims, block_dims, 0, stream>>>(logits, weights, ids, n_rows, n_expert);
        return;
    }

    switch (n_expert) {
        case 1:
            topk_moe_cuda<1, normalize><<<grid_dims, block_dims, 0, stream>>>(logits, weights, ids, bias, n_rows, n_expert_used);
            break;
        case 2:
            topk_moe_cuda<2, normalize><<<grid_dims, block_dims, 0, stream>>>(logits, weights, ids, bias, n_rows, n_expert_used);
            break;
        case 4:
            topk_moe_cuda<4, normalize><<<grid_dims, block_dims, 0, stream>>>(logits, weights, ids, bias, n_rows, n_expert_used);
            break;
        case 8:
            topk_moe_cuda<8, normalize><<<grid_dims, block_dims, 0, stream>>>(logits, weights, ids, bias, n_rows, n_expert_used);
            break;
        case 16:
            topk_moe_cuda<16, normalize><<<grid_dims, block_dims, 0, stream>>>(logits, weights, ids, bias, n_rows, n_expert_used);
            break;
        case 32:
            topk_moe_cuda<32, normalize><<<grid_dims, block_dims, 0, stream>>>(logits, weights, ids, bias, n_rows, n_expert_used);
            break;
        case 64:
            topk_moe_cuda<64, normalize><<<grid_dims, block_dims, 0, stream>>>(logits, weights, ids, bias, n_rows, n_expert_used);
            break;
        case 128:
            topk_moe_cuda<128, normalize><<<grid_dims, block_dims, 0, stream>>>(logits, weights, ids, bias, n_rows, n_expert_used);
            break;
        case 256:
            topk_moe_cuda<256, normalize><<<grid_dims, block_dims, 0, stream>>>(logits, weights, ids, bias, n_rows, n_expert_used);
            break;
        case 512:
            topk_moe_cuda<512, normalize><<<grid_dims, block_dims, 0, stream>>>(logits, weights, ids, bias, n_rows, n_expert_used);
            break;
        default:
            GGML_ASSERT(false && "fatal error");
            break;
    }
}

void ggml_cuda_op_topk_moe(ggml_backend_cuda_context & ctx,
                           const ggml_tensor *         logits,
                           ggml_tensor *               weights,
                           ggml_tensor *               ids,
                           ggml_tensor *               bias) {
    GGML_ASSERT(logits->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(ids->type == GGML_TYPE_I32);

    if (bias) {
        GGML_ASSERT(logits->ne[0] == bias->ne[0] && ggml_nrows(bias) == 1 && bias->type == GGML_TYPE_F32);
    }

    const int n_experts = logits->ne[0];
    const int n_rows    = logits->ne[1];

    const float * logits_d  = (const float *) logits->src[0]->data;
    float *       weights_d = (float *) weights->data;
    int32_t *     ids_d     = (int32_t *) ids->data;
    const float * bias_d    = bias ? (const float *)bias->data : nullptr;

    GGML_ASSERT(ids->nb[1] / ggml_type_size(ids->type) == (size_t) n_experts);

    cudaStream_t stream = ctx.stream();

    const bool normalize     = weights->op == GGML_OP_DIV;
    const int  n_expert_used = normalize ? weights->ne[0] : weights->ne[1];

    // the allocator may place weights or ids on the logits, and only topk_moe_cuda in one block reads them all first
    ggml_cuda_pool_alloc<float> logits_copy(ctx.pool());
    if (n_rows > topk_moe_rows_per_block || n_expert_used == n_experts) {
        const size_t nbytes = ggml_nbytes(logits->src[0]);
        auto overlaps = [logits_d, nbytes](const ggml_tensor * t) {
            const char * l = (const char *) logits_d;
            const char * d = (const char *) t->data;
            return d < l + nbytes && l < d + ggml_nbytes(t);
        };
        if (overlaps(weights) || overlaps(ids)) {
            CUDA_CHECK(cudaMemcpyAsync(logits_copy.alloc(ggml_nelements(logits->src[0])), logits_d, nbytes, cudaMemcpyDeviceToDevice, stream));
            logits_d = logits_copy.get();
        }
    }

    if (normalize) {
        launch_topk_moe_cuda<true >(ctx, logits_d, weights_d, ids_d, bias_d, n_rows, n_experts, n_expert_used);
    } else {
        launch_topk_moe_cuda<false>(ctx, logits_d, weights_d, ids_d, bias_d, n_rows, n_experts, n_expert_used);
    }
}

bool ggml_cuda_should_use_topk_moe(const ggml_tensor * softmax, const ggml_tensor * weights) {
    float scale    = 1.0f;
    float max_bias = 0.0f;

    memcpy(&scale, (const float *) softmax->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) softmax->op_params + 1, sizeof(float));

    if (!ggml_is_contiguous(softmax->src[0]) || !ggml_is_contiguous(weights)) {
        return false;
    }

    if (scale != 1.0f || max_bias != 0.0f) {
        return false;
    }

    // don't fuse when masks or sinks are present
    if (softmax->src[1] || softmax->src[2]) {
        return false;
    }

    const int n_expert = softmax->ne[0];
    // n_expert must be a power of 2
    if ((n_expert & (n_expert - 1)) != 0 || n_expert > 512) {
        return false;
    }

    return true;
}


/*
    DeepSeek-V4 router (expert_gating_func = sqrt_softplus) in one kernel:
      p   = sqrt(softplus(logits))      unbiased scores, used for the weights
      sel = p + bias                    only used to select the experts
      ids = top_k(sel), w = p[ids], w /= sum(w)
    Fuses UNARY(sqrt_softplus) -> RESHAPE -> ADD -> ARGSORT -> VIEW -> GET_ROWS -> RESHAPE -> SUM_ROWS -> DIV.
    One warp per row; n_experts must be a multiple of WARP_SIZE, n_expert_used <= WARP_SIZE.
*/
template <int n_experts>
__launch_bounds__(topk_moe_rows_per_block * WARP_SIZE, 1) __global__ void topk_moe_sqrtsp_cuda(const float * logits,
                                                                  const float * bias,
                                                                  float *       weights,
                                                                  int32_t *     ids,
                                                                  const int     n_rows,
                                                                  const int     n_expert_used,
                                                                  const size_t  weights_stride,
                                                                  const size_t  ids_stride,
                                                                  float *       scaled = nullptr,
                                                                  const float   sc_scale = 1.0f,
                                                                  const float   sc_bias  = 0.0f) {
    static_assert(n_experts % WARP_SIZE == 0, "n_experts must be a multiple of WARP_SIZE");
    constexpr int ept = n_experts / WARP_SIZE;

    const int  row   = blockIdx.x * blockDim.y + threadIdx.y;
    const bool valid = row < n_rows;

    float p[ept];
    float s[ept];
    if (valid) {
        const float * l = logits + (size_t) n_experts * row;
#pragma unroll
        for (int i = 0; i < ept; ++i) {
            const int   e = i * WARP_SIZE + threadIdx.x;
            const float x = l[e];
            p[i] = (x > 20.0f) ? sqrtf(x) : sqrtf(logf(1.0f + expf(x)));
            s[i] = p[i] + bias[e];
        }
    }

    // the outputs may overlap the logits of other rows in this block
    __syncthreads();
    if (!valid) {
        return;
    }

    float my_p   = 0.0f;
    int   my_e   = 0;
    for (int k = 0; k < n_expert_used; ++k) {
        float best   = -INFINITY;
        float best_p = 0.0f;
        int   best_e = n_experts;
#pragma unroll
        for (int i = 0; i < ept; ++i) {
            if (s[i] > best) {
                best   = s[i];
                best_p = p[i];
                best_e = i * WARP_SIZE + threadIdx.x;
            }
        }
#pragma unroll
        for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2) {
            const float v  = __shfl_xor_sync(0xFFFFFFFF, best,   mask, WARP_SIZE);
            const float vp = __shfl_xor_sync(0xFFFFFFFF, best_p, mask, WARP_SIZE);
            const int   ve = __shfl_xor_sync(0xFFFFFFFF, best_e, mask, WARP_SIZE);
            if (v > best || (v == best && ve < best_e)) {
                best   = v;
                best_p = vp;
                best_e = ve;
            }
        }
#pragma unroll
        for (int i = 0; i < ept; ++i) {
            if (i * WARP_SIZE + (int) threadIdx.x == best_e) {
                s[i] = -INFINITY;
            }
        }
        if ((int) threadIdx.x == k) {
            my_p = best_p;
            my_e = best_e;
        }
    }

    // Normalize exactly like the unfused GET_ROWS -> SUM_ROWS -> DIV path (k_sum_rows_div_f32): lane k holds the
    // k-th selected weight, butterfly warp sum, multiply by the reciprocal. This keeps the result bit-identical,
    // which matters because MoE routing in later layers amplifies even 1-ulp differences.
    const float sel_sum = warp_reduce_sum((int) threadIdx.x < n_expert_used ? my_p : 0.0f);
    const float norm    = sel_sum > 0 ? 1/sel_sum : 0.0f;
    if ((int) threadIdx.x < n_expert_used) {
        const float w = my_p * norm;
        weights[row * weights_stride + threadIdx.x] = w;
        ids[row * ids_stride + threadIdx.x]         = my_e;
        if (scaled) {
            // the following GGML_OP_SCALE (expert_weights_scale), same expression as scale_f32
            scaled[row * n_expert_used + threadIdx.x] = sc_scale * w + sc_bias;
        }
    }
}

bool ggml_cuda_topk_moe_sqrtsp_supported(int n_experts, int n_expert_used) {
    if (n_expert_used < 1 || n_expert_used > WARP_SIZE || n_expert_used > n_experts) {
        return false;
    }
    switch (n_experts) {
        case 64: case 128: case 256: case 384: case 512: return true;
        default: return false;
    }
}

void ggml_cuda_op_topk_moe_sqrtsp(ggml_backend_cuda_context & ctx,
                                  const ggml_tensor *         probs,
                                  const ggml_tensor *         bias,
                                  ggml_tensor *               ids,
                                  ggml_tensor *               weights,
                                  float *                     weights_out,
                                  int32_t *                   ids_out,
                                  ggml_tensor *               scale_node) {
    const ggml_tensor * logits = probs->src[0];
    GGML_ASSERT(logits->type == GGML_TYPE_F32 && ggml_is_contiguous(logits));
    GGML_ASSERT(bias->type == GGML_TYPE_F32 && bias->ne[0] == logits->ne[0]);
    GGML_ASSERT(ids->type == GGML_TYPE_I32 && weights->type == GGML_TYPE_F32);

    const int n_experts     = logits->ne[0];
    const int n_rows        = ggml_nrows(logits);
    const int n_expert_used = weights->ne[0];
    GGML_ASSERT(ids->ne[0] == n_expert_used && ggml_nrows(weights) == n_rows);

    const float * logits_d  = (const float *) logits->data;
    float *       weights_d = weights_out ? weights_out : (float *) weights->data;
    int32_t *     ids_d     = ids_out ? ids_out : (int32_t *) ids->data;
    const float * bias_d    = (const float *) bias->data;

    cudaStream_t stream = ctx.stream();

    // the allocator may place weights or ids on the logits; only rows of the same block are read before writing
    ggml_cuda_pool_alloc<float> logits_copy(ctx.pool());
    if (n_rows > topk_moe_rows_per_block && !weights_out) {
        const size_t nbytes = ggml_nbytes(logits);
        auto overlaps = [logits_d, nbytes](const ggml_tensor * t) {
            const char * l = (const char *) logits_d;
            const char * d = (const char *) t->data;
            return d < l + nbytes && l < d + ggml_nbytes(t);
        };
        if (overlaps(weights) || overlaps(ids) || (scale_node && overlaps(scale_node))) {
            CUDA_CHECK(cudaMemcpyAsync(logits_copy.alloc(ggml_nelements(logits)), logits_d, nbytes, cudaMemcpyDeviceToDevice, stream));
            logits_d = logits_copy.get();
        }
    }

    const size_t w_stride   = weights_out ? (size_t) n_expert_used : weights->nb[1] / sizeof(float);
    const size_t ids_stride = ids_out ? (size_t) n_expert_used : ids->nb[1] / sizeof(int32_t);

    dim3 grid_dims((n_rows + topk_moe_rows_per_block - 1) / topk_moe_rows_per_block, 1, 1);
    dim3 block_dims(WARP_SIZE, topk_moe_rows_per_block, 1);

    float * scaled_d = nullptr;
    float sc_scale = 1.0f, sc_bias = 0.0f;
    if (scale_node && !weights_out) {
        GGML_ASSERT(scale_node->type == GGML_TYPE_F32 && ggml_is_contiguous(scale_node) &&
                    ggml_nelements(scale_node) == (int64_t) n_rows*n_expert_used);
        scaled_d = (float *) scale_node->data;
        memcpy(&sc_scale, (const float *) scale_node->op_params + 0, sizeof(float));
        memcpy(&sc_bias,  (const float *) scale_node->op_params + 1, sizeof(float));
    }
#define SQRTSP_CASE(N) case N: topk_moe_sqrtsp_cuda<N><<<grid_dims, block_dims, 0, stream>>>(logits_d, bias_d, weights_d, ids_d, n_rows, n_expert_used, w_stride, ids_stride, scaled_d, sc_scale, sc_bias); break;
    switch (n_experts) {
        SQRTSP_CASE(64)
        SQRTSP_CASE(128)
        SQRTSP_CASE(256)
        SQRTSP_CASE(384)
        SQRTSP_CASE(512)
        default: GGML_ABORT("unsupported number of experts");
    }
#undef SQRTSP_CASE
}

// Debug (GGML_CUDA_SQRTSP_CHECK=1): compare the fused result against the unfused graph result.
static __global__ void k_topk_moe_sqrtsp_compare(const float * w_ref, const int32_t * id_ref, size_t w_stride, size_t id_stride,
        const float * w_new, const int32_t * id_new, int n_rows, int n_used, unsigned int * counters) {
    const int row = blockIdx.x;
    const int k   = threadIdx.x;
    if (row >= n_rows || k >= n_used) return;
    const int32_t a = id_ref[row*id_stride + k], b = id_new[row*n_used + k];
    const float   x = w_ref[row*w_stride + k],   y = w_new[row*n_used + k];
    if (a != b) atomicAdd(counters + 0, 1u);
    if (__float_as_uint(x) != __float_as_uint(y)) {
        atomicAdd(counters + 1, 1u);
        const float d = fabsf(x - y) / fmaxf(fabsf(x), 1e-30f);
        atomicMax(counters + 2, __float_as_uint(d));
    }
    if (a != b && atomicCAS(counters + 3, 0u, 1u) == 0u) {
        counters[4] = row; counters[5] = k; counters[6] = a; counters[7] = b;
    }
}

void ggml_cuda_topk_moe_sqrtsp_compare(ggml_backend_cuda_context & ctx, const ggml_tensor * ids, const ggml_tensor * weights,
        const float * w_new, const int32_t * id_new, int n_rows, int n_used, const char * tag) {
    unsigned int * d_cnt = nullptr;
    CUDA_CHECK(cudaMallocAsync((void **) &d_cnt, 8*sizeof(unsigned int), ctx.stream()));
    CUDA_CHECK(cudaMemsetAsync(d_cnt, 0, 8*sizeof(unsigned int), ctx.stream()));
    k_topk_moe_sqrtsp_compare<<<n_rows, WARP_SIZE, 0, ctx.stream()>>>((const float *) weights->data, (const int32_t *) ids->data,
            weights->nb[1]/sizeof(float), ids->nb[1]/sizeof(int32_t), w_new, id_new, n_rows, n_used, d_cnt);
    unsigned int h[8];
    CUDA_CHECK(cudaMemcpyAsync(h, d_cnt, sizeof(h), cudaMemcpyDeviceToHost, ctx.stream()));
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    CUDA_CHECK(cudaFreeAsync(d_cnt, ctx.stream()));
    float maxrel; memcpy(&maxrel, &h[2], sizeof(float));
    static int n_reports = 0;
    if ((h[0] || h[1]) && n_reports < 40) {
        ++n_reports;
        fprintf(stderr, "SQRTSP_CHECK %s rows=%d id_mismatch=%u w_mismatch=%u max_rel=%.3g first_id_mismatch(row=%u k=%u ref=%d new=%d)\n",
                tag, n_rows, h[0], h[1], maxrel, h[4], h[5], (int) h[6], (int) h[7]);
    }
    static long n_checked = 0, n_bad = 0;
    ++n_checked; if (h[0] || h[1]) ++n_bad;
    if ((n_checked & 1023) == 0) fprintf(stderr, "SQRTSP_CHECK summary: %ld checked, %ld with differences\n", n_checked, n_bad);
}
