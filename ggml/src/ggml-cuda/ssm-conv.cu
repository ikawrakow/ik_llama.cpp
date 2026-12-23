#include "ssm-conv.cuh"

#define CUDA_SSM_CONV_BLOCK_SIZE 256

template <bool do_silu>
float __device__ __forceinline__ value(float x) {
    if constexpr (do_silu) {
        return x/(1.0f + expf(-x));
    } else {
        return x;
    }
}

template <int split_n_t, bool save_steps, bool do_silu>
static __global__ void ssm_conv_single_seq_f32(
        const float * src0,
        const float * src1,
        const float * src2,
        float * dst_x,
        [[maybe_unused]] float * saved,
        int nc,
        int nr,
        int n_t,
        int src0_s0,
        int src0_s1,
        int src1_s1) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= nr) {
        return;
    }

    const int t0 = blockIdx.y * split_n_t;
    if (t0 >= n_t) {
        return;
    }

    const float * state_row = src0 + (size_t) row * src0_s1;
    const float * c_row = src2 + (size_t) row * nc;

    [[maybe_unused]] float * y;
    if constexpr (save_steps) {
        y = saved + t0*(nc - 1)*nr;
    }

#pragma unroll
    for (int it = 0; it < split_n_t; ++it) {
        const int t = t0 + it;
        if (t >= n_t) {
            break;
        }

        float sumf = 0.0f;
        for (int j = 0; j < nc; ++j) {
            const int idx = t + j;
            const float x = idx < nc - 1
                ? state_row[(size_t) idx * src0_s0]
                : src1[row + (size_t) (idx - (nc - 1)) * src1_s1];

            sumf += x * c_row[j];
            if constexpr (save_steps) {
                if (j > 0) {
                    y[j-1] = x;
                }
            }
        }

        dst_x[row + (size_t) t * nr] = value<do_silu>(sumf);

        if constexpr (save_steps) {
            y += (nc - 1)*nr;
        }
    }
}

template <int split_n_t, bool save_steps, bool do_silu>
static __global__ void ssm_conv_single_seq_f32_nc4(
        const float * src0,
        const float * src1,
        const float * src2,
        float * dst_x,
        [[maybe_unused]] float * saved,
        int nr,
        int n_t,
        int src0_s0,
        int src0_s1,
        int src1_s1) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= nr) {
        return;
    }

    const int t0 = blockIdx.y * split_n_t;
    if (t0 >= n_t) {
        return;
    }

    [[maybe_unused]] float * y;
    if constexpr (save_steps) {
        y = saved + 3*(t0*nr + row);
    }

    const float * state_row = src0 + (size_t) row * src0_s1;
    const float * c_row = src2 + (size_t) row * 4;
    const float c0 = c_row[0];
    const float c1 = c_row[1];
    const float c2 = c_row[2];
    const float c3 = c_row[3];

#pragma unroll
    for (int it = 0; it < split_n_t; ++it) {
        const int t = t0 + it;
        if (t >= n_t) {
            break;
        }

        const int i0 = t;
        const int i1 = t + 1;
        const int i2 = t + 2;
        const int i3 = t + 3;

        const float x0 = i0 < 3 ? state_row[(size_t) i0 * src0_s0] : src1[row + (size_t) (i0 - 3) * src1_s1];
        const float x1 = i1 < 3 ? state_row[(size_t) i1 * src0_s0] : src1[row + (size_t) (i1 - 3) * src1_s1];
        const float x2 = i2 < 3 ? state_row[(size_t) i2 * src0_s0] : src1[row + (size_t) (i2 - 3) * src1_s1];
        const float x3 = i3 < 3 ? state_row[(size_t) i3 * src0_s0] : src1[row + (size_t) (i3 - 3) * src1_s1];

        dst_x[row + (size_t) t * nr] = value<do_silu>(x0 * c0 + x1 * c1 + x2 * c2 + x3 * c3);

        if constexpr (save_steps) {
            y[0] = x1;
            y[1] = x2;
            y[2] = x3;
            y += 3*nr;
        }
    }
}

static __global__ void ssm_conv_single_seq_final_state_f32(
        const float * src0,
        const float * src1,
        float * dst_state,
        int nc,
        int nr,
        int n_t,
        int src0_s0,
        int src0_s1,
        int src1_s1) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= nr) {
        return;
    }

    const float * state_row = src0 + (size_t) row * src0_s1;
    float * dst_row = dst_state + (size_t) row * nc;

    for (int j = 0; j < nc; ++j) {
        const int idx = n_t - 1 + j;
        dst_row[j] = idx < nc - 1
            ? state_row[(size_t) idx * src0_s0]
            : src1[row + (size_t) (idx - (nc - 1)) * src1_s1];
    }
}

static __global__ void ssm_conv_init_states_f32_nc4(
        const float * src0,
        float * state,
        int nr,
        int n_kv) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int seq = blockIdx.y;

    if (row >= nr || seq >= n_kv) {
        return;
    }

    const float * src_row = src0 + (size_t) seq * nr * 3 + (size_t) row * 3;
    float * state_row = state + (size_t) seq * nr * 4 + (size_t) row * 4;

    state_row[1] = src_row[0];
    state_row[2] = src_row[1];
    state_row[3] = src_row[2];
}

static __global__ void ssm_conv_init_states_f32(
        const float * src0,
        float * state,
        int nc,
        int nr,
        int n_kv) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int seq = blockIdx.y;

    if (row >= nr || seq >= n_kv) {
        return;
    }

    const float * src_row = src0 + (size_t) seq * nr * (nc - 1) + (size_t) row * (nc - 1);
    float * state_row = state + (size_t) seq * nr * nc + (size_t) row * nc;

    for (int i0 = 0; i0 < nc - 1; ++i0) {
        state_row[1 + i0] = src_row[i0];
    }
}

static __global__ void ssm_conv_validate_unique_seq_map(
        const int32_t * src3,
        int32_t * seq_ids,
        int32_t * seq_seen,
        int32_t * fast_path_ok,
        int n_t,
        int n_kv,
        int src3_nb1) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_t) {
        return;
    }

    const int32_t * sq = src3 + (size_t) t * src3_nb1;
    const int32_t seq0 = sq[0];
    if (seq0 < 0 || seq0 >= n_kv) {
        atomicExch(fast_path_ok, 0);
        return;
    }

    // Fast path supports one sequence per token (no copy-to-multiple-sequences routing).
    if (n_kv > 1) {
        const int32_t seq1 = sq[1];
        if (seq1 >= 0 && seq1 < n_kv) {
            atomicExch(fast_path_ok, 0);
            return;
        }
    }

    seq_ids[t] = seq0;
    if (atomicAdd(seq_seen + seq0, 1) != 0) {
        // Sequence is updated by multiple tokens in the same batch => recurrent dependency across t.
        atomicExch(fast_path_ok, 0);
    }
}

template <bool do_silu>
static __global__ void ssm_conv_multi_seq_unique_f32_kernel(
        const float * src0,
        const float * src1,
        const float * src2,
        const int32_t * seq_ids,
        const int32_t * fast_path_ok,
        float * dst_x,
        float * dst_state,
        int nc,
        int nr,
        int n_t,
        int src1_nb1) {
    if (fast_path_ok != nullptr && fast_path_ok[0] == 0) {
        return;
    }

    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int t   = blockIdx.y;

    if (row >= nr || t >= n_t) {
        return;
    }

    const int seq = seq_ids[t];
    const float * src_state_row = src0 + (size_t) seq * nr * (nc - 1) + (size_t) row * (nc - 1);
    float * state_row = dst_state + (size_t) seq * nr * nc + (size_t) row * nc;
    const float * c_row = src2 + (size_t) row * nc;

    float sumf = 0.0f;
    for (int i0 = 0; i0 < nc - 1; ++i0) {
        const float v = src_state_row[i0];
        state_row[i0] = v;
        sumf += v * c_row[i0];
    }

    const float x = src1[row + (size_t) t * src1_nb1];
    state_row[nc - 1] = x;
    sumf += x * c_row[nc - 1];
    dst_x[row + (size_t) t * nr] = value<do_silu>(sumf);
}

template <bool do_silu>
static __global__ void ssm_conv_multi_seq_unique_f32_kernel_nc4(
        const float * src0,
        const float * src1,
        const float * src2,
        const int32_t * seq_ids,
        const int32_t * fast_path_ok,
        float * dst_x,
        float * dst_state,
        int nr,
        int n_t,
        int src1_nb1) {
    if (fast_path_ok != nullptr && fast_path_ok[0] == 0) {
        return;
    }

    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int t   = blockIdx.y;

    if (row >= nr || t >= n_t) {
        return;
    }

    const int seq = seq_ids[t];
    const float * src_state_row = src0 + (size_t) seq * nr * 3 + (size_t) row * 3;
    float * state_row = dst_state + (size_t) seq * nr * 4 + (size_t) row * 4;
    const float * c_row = src2 + (size_t) row * 4;

    const float s0 = src_state_row[0];
    const float s1 = src_state_row[1];
    const float s2 = src_state_row[2];
    const float x  = src1[row + (size_t) t * src1_nb1];

    state_row[0] = s0;
    state_row[1] = s1;
    state_row[2] = s2;
    state_row[3] = x;

    dst_x[row + (size_t) t * nr] = value<do_silu>(s0 * c_row[0] + s1 * c_row[1] + s2 * c_row[2] + x * c_row[3]);
}

template <bool do_silu>
static __global__ void ssm_conv_f32_kernel(
        const float * src0,
        const float * src1,
        const float * src2,
        const int32_t * src3,
        const int32_t * fast_path_ok,
        float * dst_x,
        float * dst_state,
        int nc,
        int nr,
        int n_t,
        int n_kv,
        int src1_nb1,
        int src3_nb1) {
    if (fast_path_ok != nullptr && fast_path_ok[0] != 0) {
        return;
    }

    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= nr) {
        return;
    }

    const float * c_row = src2 + (size_t) row * nc;

    for (int t = 0; t < n_t; ++t) {
        const int32_t * sq = src3 + (size_t) t * src3_nb1;
        const int seq0 = sq[0];

        if (seq0 < 0 || seq0 >= n_kv) {
            continue;
        }

        float * state_row = dst_state + (size_t) seq0 * nr * nc + (size_t) row * nc;
        const float * src_state_row;
        if (t == 0) {
            src_state_row = src0 + (size_t) seq0 * nr * (nc - 1) + (size_t) row * (nc - 1);
        } else {
            src_state_row = state_row + 1;
        }

        for (int i0 = 0; i0 < nc - 1; ++i0) {
            state_row[i0] = src_state_row[i0];
        }
        state_row[nc - 1] = src1[row + (size_t) t * src1_nb1];

        for (int i3 = 1; i3 < n_kv; ++i3) {
            const int seq = sq[i3];
            if (seq < 0 || seq >= n_kv) {
                break;
            }

            float * state_row_copy = dst_state + (size_t) seq * nr * nc + (size_t) row * nc;
            for (int i0 = 0; i0 < nc; ++i0) {
                state_row_copy[i0] = state_row[i0];
            }
        }

        float sumf = 0.0f;
        for (int i0 = 0; i0 < nc; ++i0) {
            sumf += state_row[i0] * c_row[i0];
        }
        dst_x[row + (size_t) t * nr] = value<do_silu>(sumf);
    }
}

template <bool has_multi_seq, bool do_silu>
static __global__ void ssm_conv_f32_kernel_nc4(
        const float * src0,
        const float * src1,
        const float * src2,
        const int32_t * src3,
        const int32_t * fast_path_ok,
        float * dst_x,
        float * dst_state,
        int nr,
        int n_t,
        int n_kv,
        int src1_nb1,
        int src3_nb1) {
    if (fast_path_ok != nullptr && fast_path_ok[0] != 0) {
        return;
    }

    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= nr) {
        return;
    }

    const float * c_row = src2 + (size_t) row * 4;
    const float c0 = c_row[0];
    const float c1 = c_row[1];
    const float c2 = c_row[2];
    const float c3 = c_row[3];

    for (int t = 0; t < n_t; ++t) {
        const int32_t * sq = src3 + (size_t) t * src3_nb1;
        const int seq0 = sq[0];

        if (seq0 < 0 || seq0 >= n_kv) {
            continue;
        }

        float * state_row = dst_state + (size_t) seq0 * nr * 4 + (size_t) row * 4;

        const float * src_state_row;
        if (t == 0) {
            src_state_row = src0 + (size_t) seq0 * nr * 3 + (size_t) row * 3;
        } else {
            src_state_row = state_row + 1;
        }

        const float s0 = src_state_row[0];
        const float s1 = src_state_row[1];
        const float s2 = src_state_row[2];
        const float x = src1[row + (size_t) t * src1_nb1];

        state_row[0] = s0;
        state_row[1] = s1;
        state_row[2] = s2;
        state_row[3] = x;

        if constexpr (has_multi_seq) {
            for (int i3 = 1; i3 < n_kv; ++i3) {
                const int seq = sq[i3];
                if (seq < 0 || seq >= n_kv) {
                    break;
                }

                float * state_row_copy = dst_state + (size_t) seq * nr * 4 + (size_t) row * 4;
                state_row_copy[0] = s0;
                state_row_copy[1] = s1;
                state_row_copy[2] = s2;
                state_row_copy[3] = x;
            }
        }

        dst_x[row + (size_t) t * nr] = value<do_silu>(s0 * c0 + s1 * c1 + s2 * c2 + x * c3);
    }
}

template <bool do_silu>
void launch_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0]; // conv_state: [d_conv - 1, d_inner, n_kv]
    const ggml_tensor * src1 = dst->src[1]; // x: [d_inner, n_tokens]
    const ggml_tensor * src2 = dst->src[2]; // conv1d.weight: [d_conv, d_inner]
    const ggml_tensor * src3 = dst->src[3]; // state_seq: [n_kv, n_tokens]
    const ggml_tensor * src4 = dst->src[4]; // [d_conv - 1, d_inner, n_tokens]

    const int nc   = src2->ne[0];
    const int nr   = src0->ne[1];
    const int n_t  = src1->ne[1];
    const int n_kv = src0->ne[2];

    GGML_ASSERT((int64_t) nr * n_t + (int64_t) nc * nr * n_kv == ggml_nelements(dst));

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(src2->type == GGML_TYPE_F32);
    GGML_ASSERT(src3->type == GGML_TYPE_I32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(src2->nb[0] == sizeof(float));
    GGML_ASSERT(src3->nb[0] == sizeof(int32_t));
    GGML_ASSERT(src0->nb[1] == src0->ne[0] * sizeof(float));
    GGML_ASSERT(src2->nb[1] == src2->ne[0] * sizeof(float));
    GGML_ASSERT(src2->nb[2] == src2->ne[1] * src2->ne[0] * sizeof(float));

    GGML_ASSERT(src2->ne[0] == src0->ne[0] + 1);
    GGML_ASSERT(src2->ne[1] == src0->ne[1]);
    GGML_ASSERT(src1->ne[0] == src0->ne[1]);
    GGML_ASSERT(src3->ne[0] == src0->ne[2]);
    GGML_ASSERT(src3->ne[1] == src1->ne[1]);

    if (src4) {
        GGML_ASSERT(n_kv == 1);
        GGML_ASSERT(src4->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_nelements(src4) >= (nc - 1)*nr*n_t);
    }

    float * dst_data = (float *) dst->data;
    float * dst_x = dst_data;
    float * dst_state = dst_data + (size_t) nr * n_t;

    const dim3 block_dims(CUDA_SSM_CONV_BLOCK_SIZE, 1, 1);
    const dim3 row_grid((nr + CUDA_SSM_CONV_BLOCK_SIZE - 1) / CUDA_SSM_CONV_BLOCK_SIZE, 1, 1);
    ggml_cuda_pool_alloc<int32_t> fast_path_ok_d(ctx.pool());
    const int32_t * multi_seq_fast_path_ok = nullptr;

    // Fast path for single-sequence recurrent updates (Qwen3Next prompt/decode path).
    // In this case, outputs are independent given the initial conv state, so we parallelize over token blocks.
    if (n_kv == 1 && src3->ne[0] == 1) {
        GGML_ASSERT(n_t > 0);

        const int src0_s0 = src0->nb[0] / sizeof(float);
        const int src0_s1 = src0->nb[1] / sizeof(float);
        const int src1_s1 = src1->nb[1] / sizeof(float);

        constexpr int split_n_t = 32;
        const dim3 token_grid(row_grid.x, (n_t + split_n_t - 1) / split_n_t, 1);

        if (src4) {
            if (nc == 4) {
                ssm_conv_single_seq_f32_nc4<split_n_t, true, do_silu><<<token_grid, block_dims, 0, ctx.stream()>>>(
                        (const float *) src0->data,
                        (const float *) src1->data,
                        (const float *) src2->data,
                        dst_x, (float *)src4->data,
                        nr, n_t,
                        src0_s0, src0_s1, src1_s1);
            } else {
                ssm_conv_single_seq_f32<split_n_t, true, do_silu><<<token_grid, block_dims, 0, ctx.stream()>>>(
                        (const float *) src0->data,
                        (const float *) src1->data,
                        (const float *) src2->data,
                        dst_x, (float *)src4->data,
                        nc, nr, n_t,
                        src0_s0, src0_s1, src1_s1);
            }
        } else {
            if (nc == 4) {
                ssm_conv_single_seq_f32_nc4<split_n_t, false, do_silu><<<token_grid, block_dims, 0, ctx.stream()>>>(
                        (const float *) src0->data,
                        (const float *) src1->data,
                        (const float *) src2->data,
                        dst_x, nullptr,
                        nr, n_t,
                        src0_s0, src0_s1, src1_s1);
            } else {
                ssm_conv_single_seq_f32<split_n_t, false, do_silu><<<token_grid, block_dims, 0, ctx.stream()>>>(
                        (const float *) src0->data,
                        (const float *) src1->data,
                        (const float *) src2->data,
                        dst_x, nullptr,
                        nc, nr, n_t,
                        src0_s0, src0_s1, src1_s1);
            }
        }

        ssm_conv_single_seq_final_state_f32<<<row_grid, block_dims, 0, ctx.stream()>>>(
            (const float *) src0->data,
            (const float *) src1->data,
            dst_state,
            nc, nr, n_t,
            src0_s0, src0_s1, src1_s1);
        return;
    }

    if (n_kv > 1) {
        const dim3 init_grid(row_grid.x, n_kv, 1);
        if (nc == 4) {
            ssm_conv_init_states_f32_nc4<<<init_grid, block_dims, 0, ctx.stream()>>>(
                (const float *) src0->data,
                dst_state,
                nr, n_kv);
        } else {
            ssm_conv_init_states_f32<<<init_grid, block_dims, 0, ctx.stream()>>>(
                (const float *) src0->data,
                dst_state,
                nc, nr, n_kv);
        }

        // Fast path for multi-sequence decode-like batches:
        // one token per unique sequence, no copy-to-multiple-sequences routing.
        ggml_cuda_pool_alloc<int32_t> seq_ids(ctx.pool(), n_t);
        ggml_cuda_pool_alloc<int32_t> seq_seen(ctx.pool(), n_kv);
        int32_t fast_path_ok = 1;
        fast_path_ok_d.alloc(1);

        CUDA_CHECK(cudaMemsetAsync(seq_seen.get(), 0, n_kv * sizeof(int32_t), ctx.stream()));
        CUDA_CHECK(cudaMemcpyAsync(fast_path_ok_d.get(), &fast_path_ok, sizeof(int32_t), cudaMemcpyHostToDevice, ctx.stream()));

        constexpr int seq_map_block_size = 256;
        const dim3 seq_map_grid((n_t + seq_map_block_size - 1) / seq_map_block_size, 1, 1);
        ssm_conv_validate_unique_seq_map<<<seq_map_grid, seq_map_block_size, 0, ctx.stream()>>>(
            (const int32_t *) src3->data,
            seq_ids.get(),
            seq_seen.get(),
            fast_path_ok_d.get(),
            n_t,
            n_kv,
            src3->nb[1] / sizeof(int32_t));
        CUDA_CHECK(cudaGetLastError());
        multi_seq_fast_path_ok = fast_path_ok_d.get();

        const dim3 token_grid(row_grid.x, n_t, 1);
        if (nc == 4) {
            ssm_conv_multi_seq_unique_f32_kernel_nc4<do_silu><<<token_grid, block_dims, 0, ctx.stream()>>>(
                (const float *) src0->data,
                (const float *) src1->data,
                (const float *) src2->data,
                seq_ids.get(),
                multi_seq_fast_path_ok,
                dst_x,
                dst_state,
                nr, n_t,
                src1->nb[1] / sizeof(float));
        } else {
            ssm_conv_multi_seq_unique_f32_kernel<do_silu><<<token_grid, block_dims, 0, ctx.stream()>>>(
                (const float *) src0->data,
                (const float *) src1->data,
                (const float *) src2->data,
                seq_ids.get(),
                multi_seq_fast_path_ok,
                dst_x,
                dst_state,
                nc, nr, n_t,
                src1->nb[1] / sizeof(float));
        }
    }

    if (nc == 4) {
        if (n_kv > 1) {
            ssm_conv_f32_kernel_nc4<true, do_silu><<<row_grid, block_dims, 0, ctx.stream()>>>(
                (const float *) src0->data,
                (const float *) src1->data,
                (const float *) src2->data,
                (const int32_t *) src3->data,
                multi_seq_fast_path_ok,
                dst_x,
                dst_state,
                nr, n_t, n_kv,
                src1->nb[1] / sizeof(float),
                src3->nb[1] / sizeof(int32_t));
        } else {
            ssm_conv_f32_kernel_nc4<false, do_silu><<<row_grid, block_dims, 0, ctx.stream()>>>(
                (const float *) src0->data,
                (const float *) src1->data,
                (const float *) src2->data,
                (const int32_t *) src3->data,
                nullptr,
                dst_x,
                dst_state,
                nr, n_t, n_kv,
                src1->nb[1] / sizeof(float),
                src3->nb[1] / sizeof(int32_t));
        }
    } else {
        ssm_conv_f32_kernel<do_silu><<<row_grid, block_dims, 0, ctx.stream()>>>(
            (const float *) src0->data,
            (const float *) src1->data,
            (const float *) src2->data,
            (const int32_t *) src3->data,
            multi_seq_fast_path_ok,
            dst_x,
            dst_state,
            nc, nr, n_t, n_kv,
            src1->nb[1] / sizeof(float),
            src3->nb[1] / sizeof(int32_t));
    }
}

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (dst->op_params[0] == 1) {
        launch_ssm_conv<true>(ctx, dst);
    } else {
        launch_ssm_conv<false>(ctx, dst);
    }
}

template <int d_conv>
static __global__ void k_inkling2_conv_1(int n, int d_inner, float scale, bool zeros,
        size_t nbs, size_t nbc,
        float * __restrict__ s, const float * __restrict__ x, const float * __restrict__ c, float * y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    s += i*nbs;
    c += i*nbc;
    float sum = x[i]*c[d_conv-1];
    if (zeros) {
        for (int j = 0; j < d_conv-2; ++j) s[j] = 0.0f;
    } else {
#pragma unroll
        for (int j = 0; j < d_conv-1; ++j) sum += c[j]*s[j];
#pragma unroll
        for (int j = 1; j < d_conv-1; ++j) s[j-1] = s[j];
    }
    s[d_conv-2] = x[i];
    y[i] = scale*(sum + x[i]);
}
static __global__ void k_inkling2_conv_1(int n, int d_conv, int d_inner, float scale, bool zeros,
        size_t nbs, size_t nbc,
        float * __restrict__ s, const float * __restrict__ x, const float * __restrict__ c, float * y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    s += i*nbs;
    c += i*nbc;
    float sum = x[i]*c[d_conv-1];
    if (zeros) {
        for (int j = 0; j < d_conv-2; ++j) s[j] = 0.0f;
    } else {
        for (int j = 0; j < d_conv-1; ++j) sum += c[j]*s[j];
        for (int j = 1; j < d_conv-1; ++j) s[j-1] = s[j];
    }
    s[d_conv-2] = x[i];
    y[i] = scale*(sum + x[i]);
}

template <int d_conv>
static __global__ void k_inkling2_conv_1_biased(int n, int d_inner, int head_size, float scale, bool zeros,
        size_t nbs, size_t nbc,
        float * __restrict__ s, const float * __restrict__ x, const float * __restrict__ c, const float * __restrict__ a, float * y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    s += i*nbs;
    c += i*nbc;
    a += (i/head_size)*d_conv;
    float sum = x[i]*(c[d_conv-1] + a[0]);
    if (zeros) {
#pragma unroll
        for (int j = 0; j < d_conv-2; ++j) s[j] = 0.0f;
    } else {
#pragma unroll
        for (int j = 0; j < d_conv-1; ++j) sum += (c[j] + a[d_conv-1-j])*s[j];
#pragma unroll
        for (int j = 1; j < d_conv-1; ++j) s[j-1] = s[j];
    }
    s[d_conv-2] = x[i];
    y[i] = scale*(sum + x[i]);
}
static __global__ void k_inkling2_conv_1_biased(int n, int d_conv, int d_inner, int head_size, float scale, bool zeros,
        size_t nbs, size_t nbc,
        float * __restrict__ s, const float * __restrict__ x, const float * __restrict__ c, const float * __restrict__ a, float * y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    s += i*nbs;
    c += i*nbc;
    a += (i/head_size)*d_conv;
    float sum = x[i]*(c[d_conv-1] + a[0]);
    if (zeros) {
        for (int j = 0; j < d_conv-2; ++j) s[j] = 0.0f;
    } else {
        for (int j = 0; j < d_conv-1; ++j) sum += (c[j] + a[d_conv-1-j])*s[j];
        for (int j = 1; j < d_conv-1; ++j) s[j-1] = s[j];
    }
    s[d_conv-2] = x[i];
    y[i] = scale*(sum + x[i]);
}

template <int d_conv>
static __global__ void k_inkling2_conv_n_small(int n, int nt, int d_inner, float scale, bool zeros,
        size_t nbs, size_t nbc, size_t nbx, size_t nby,
        float * __restrict__ s, const float * __restrict__ x, const float * __restrict__ c, float * y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    s += i*nbs;
    c += i*nbc;
    float aux[d_conv-1];
    if (zeros) {
#pragma unroll
        for (int j = 0; j < d_conv-1; ++j) aux[j] = 0.0f;
    } else {
#pragma unroll
        for (int j = 0; j < d_conv-1; ++j) aux[j] = s[j];
    }
    for (int it = 0; it < nt; ++it) {
        float sum = x[i]*c[d_conv-1];
#pragma unroll
        for (int j = 0; j < d_conv-1; ++j) sum += c[j]*aux[j];
#pragma unroll
        for (int j = 1; j < d_conv-1; ++j) aux[j-1] = aux[j];
        aux[d_conv-2] = x[i];
        y[i] = scale*(sum + x[i]);
        x += nbx;
        y += nby;
    }
#pragma unroll
    for (int j = 0; j < d_conv-1; ++j) s[j] = aux[j];
}
static __global__ void k_inkling2_conv_n_small(int n, int nt, int d_conv, int d_inner, float scale, bool zeros,
        size_t nbs, size_t nbc, size_t nbx, size_t nby,
        float * __restrict__ s, const float * __restrict__ x, const float * __restrict__ c, float * y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    s += i*nbs;
    c += i*nbc;
    if (zeros) {
        for (int j = 1; j < d_conv-1; ++j) s[j] = 0.0f;
    }
    for (int it = 0; it < nt; ++it) {
        float sum = x[i]*c[d_conv-1];
        for (int j = 0; j < d_conv-1; ++j) sum += c[j]*s[j];
        for (int j = 1; j < d_conv-1; ++j) s[j-1] = s[j];
        s[d_conv-2] = x[i];
        y[i] = scale*(sum + x[i]);
        x += nbx;
        y += nby;
    }
}

template <int d_conv>
static __global__ void k_inkling2_conv_n_small_biased(int n, int nt, int d_inner, int head_size, float scale, bool zeros,
        size_t nbs, size_t nbc, size_t nbx, size_t nby, size_t nba,
        float * __restrict__ s, const float * __restrict__ x, const float * __restrict__ c, const float * __restrict__ a, float * y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    s += i*nbs;
    c += i*nbc;
    a += (i/head_size)*d_conv;
    float aux[d_conv-1];
    if (zeros) {
#pragma unroll
        for (int j = 0; j < d_conv-1; ++j) aux[j] = 0.0f;
    } else {
#pragma unroll
        for (int j = 0; j < d_conv-1; ++j) aux[j] = s[j];
    }
    for (int it = 0; it < nt; ++it) {
        float sum = x[i]*(c[d_conv-1] + a[0]);
#pragma unroll
        for (int j = 0; j < d_conv-1; ++j) sum += (c[j] + a[d_conv-1-j])*aux[j];
#pragma unroll
        for (int j = 1; j < d_conv-1; ++j) aux[j-1] = aux[j];
        aux[d_conv-2] = x[i];
        y[i] = scale*(sum + x[i]);
        x += nbx;
        y += nby;
        a += nba;
    }
    #pragma unroll
    for (int j = 0; j < d_conv-1; ++j) s[j] = aux[j];
}
static __global__ void k_inkling2_conv_n_small_biased(int n, int nt, int d_conv, int d_inner, int head_size, float scale, bool zeros,
        size_t nbs, size_t nbc, size_t nbx, size_t nby, size_t nba,
        float * __restrict__ s, const float * __restrict__ x, const float * __restrict__ c, const float * __restrict__ a, float * y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    s += i*nbs;
    c += i*nbc;
    a += (i/head_size)*d_conv;
    if (zeros) {
        for (int j = 0; j < d_conv-1; ++j) s[j] = 0.0f;
    }
    for (int it = 0; it < nt; ++it) {
        float sum = x[i]*(c[d_conv-1] + a[0]);
        for (int j = 0; j < d_conv-1; ++j) sum += (c[j] + a[d_conv-1-j])*s[j];
        for (int j = 1; j < d_conv-1; ++j) s[j-1] = s[j];
        s[d_conv-2] = x[i];
        y[i] = scale*(sum + x[i]);
        x += nbx;
        y += nby;
        a += nba;
    }
}

template <int d_conv, int n_block>
static __global__ void k_inkling2_conv_n_large_biased(int n, int ntok, int d_inner, int head_size, float scale, bool zeros,
        size_t nbs, size_t nbc, size_t nbx, size_t nby, size_t nba,
        const float * __restrict__ s, const float * __restrict__ x, const float * __restrict__ c, const float * __restrict__ a, float * y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int it0 = blockIdx.y * n_block;
    if (i >= n || it0 >= ntok) {
        return;
    }
    s += i*nbs;
    c += i*nbc;
    float aux[d_conv-1];
    if (head_size > 0) {
        a += (i/head_size)*d_conv + it0*nba;
    }
    if (blockIdx.y == 0) {
        if (zeros) {
#pragma unroll
            for (int j = 0; j < d_conv-1; ++j) aux[j] = 0.0f;
        } else {
#pragma unroll
            for (int j = 0; j < d_conv-1; ++j) aux[j] = s[j];
        }
    } else {
        x += (it0 - d_conv + 1)*nbx;
        for (int j = 0; j < d_conv-1; ++j) {
            aux[j] = x[i];
            x += nbx;
        }
    }
    y += it0*nby;
    int nt = it0 + n_block <= ntok ? n_block : ntok - it0;
    if (head_size > 0) {
#pragma unroll
        for (int it = 0; it < nt; ++it) {
            float sum = x[i]*(c[d_conv-1] + a[0]);
#pragma unroll
            for (int j = 0; j < d_conv-1; ++j) sum += (c[j] + a[d_conv-1-j])*aux[j];
#pragma unroll
            for (int j = 1; j < d_conv-1; ++j) aux[j-1] = aux[j];
            aux[d_conv-2] = x[i];
            y[i] = scale*(sum + x[i]);
            x += nbx;
            y += nby;
            a += nba;
        }
    } else {
#pragma unroll
        for (int it = 0; it < nt; ++it) {
            float sum = x[i]*c[d_conv-1];
#pragma unroll
            for (int j = 0; j < d_conv-1; ++j) sum += c[j]*aux[j];
#pragma unroll
            for (int j = 1; j < d_conv-1; ++j) aux[j-1] = aux[j];
            aux[d_conv-2] = x[i];
            y[i] = scale*(sum + x[i]);
            x += nbx;
            y += nby;
        }
    }
}
template <int n_block>
static __global__ void k_inkling2_conv_n_large_biased(int n, int ntok, int d_conv, int d_inner, int head_size, float scale, bool zeros,
        size_t nbs, size_t nbc, size_t nbx, size_t nby, size_t nba,
        const float * __restrict__ s, const float * __restrict__ x, const float * __restrict__ c, const float * __restrict__ a, float * y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int it0 = blockIdx.y * n_block;
    if (i >= n || it0 >= ntok) {
        return;
    }
    s += i*nbs;
    c += i*nbc;
    float aux[8];
    if (head_size > 0) {
        a += (i/head_size)*d_conv + it0*nba;
    }
    if (blockIdx.y == 0) {
        if (zeros) {
#pragma unroll
            for (int j = 0; j < d_conv-1; ++j) aux[j] = 0.0f;
        } else {
#pragma unroll
            for (int j = 0; j < d_conv-1; ++j) aux[j] = s[j];
        }
    } else {
        x += (it0 - d_conv + 1)*nbx;
        for (int j = 0; j < d_conv-1; ++j) {
            aux[j] = x[i];
            x += nbx;
        }
    }
    y += it0*nby;
    int nt = it0 + n_block <= ntok ? n_block : ntok - it0;
    if (head_size > 0) {
        for (int it = 0; it < nt; ++it) {
            float sum = x[i]*(c[d_conv-1] + a[0]);
            for (int j = 0; j < d_conv-1; ++j) sum += (c[j] + a[d_conv-1-j])*aux[j];
            for (int j = 1; j < d_conv-1; ++j) aux[j-1] = aux[j];
            aux[d_conv-2] = x[i];
            y[i] = scale*(sum + x[i]);
            x += nbx;
            y += nby;
        }
    } else {
        for (int it = 0; it < nt; ++it) {
            float sum = x[i]*c[d_conv-1];
            for (int j = 0; j < d_conv-1; ++j) sum += c[j]*aux[j];
            for (int j = 1; j < d_conv-1; ++j) aux[j-1] = aux[j];
            aux[d_conv-2] = x[i];
            y[i] = scale*(sum + x[i]);
            x += nbx;
            y += nby;
        }
    }
}

static __global__ void k_inkling2_conv_store_state(int n, int d_conv, size_t nbx, size_t nbs, const float * x, float * s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    s += i*nbs;
    for (int j = 0; j < d_conv-1; ++j) {
        s[j] = x[i + j*nbx];
    }
}

void ggml_cuda_op_inkling2_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0]; // conv_state: [d_conv - 1, d_inner]
    const ggml_tensor * src1 = dst->src[1]; // x: [d_inner, n_tokens]
    const ggml_tensor * src2 = dst->src[2]; // conv1d.weight: [d_conv, d_inner]
    const ggml_tensor * src3 = dst->src[3]; // delta

    GGML_ASSERT(dst->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && src2->type == GGML_TYPE_F32);
    int d_conv  = src2->ne[0];
    int d_inner = src2->ne[1];
    int n_tok   = src1->ne[1];
    GGML_ASSERT(src0->ne[0] == d_conv - 1);
    GGML_ASSERT(src0->ne[1] == d_inner);
    GGML_ASSERT(src1->ne[0] == d_inner);
    GGML_ASSERT(dst->ne[2]*dst->ne[3] == 1 && src0->ne[2]*src0->ne[3] == 1 && src1->ne[2]*src1->ne[3] == 1);

    int head_size = 0;
    if (src3) {
        GGML_ASSERT(src3->type == GGML_TYPE_F32);
        GGML_ASSERT(src3->ne[0] % d_conv == 0);
        int n_head = src3->ne[0] / d_conv;
        GGML_ASSERT(d_inner % n_head == 0);
        head_size = d_inner / n_head;
    }

    //printf("%s: d_conv = %d, d_inner = %d, n_tok = %d, head_size = %d\n", __func__, d_conv, d_inner, n_tok, head_size);

    float scale;
    memcpy(&scale, dst->op_params, sizeof(scale));

    bool zeros = dst->op_params[1];

    int n = d_inner;
    if (n_tok == 1) {
        constexpr int k_block_size = 128;
        int nblock = (n + k_block_size - 1)/k_block_size;
        if (src3) {
            if (d_conv == 4) {
                k_inkling2_conv_1_biased<4><<<nblock, k_block_size, 0, ctx.stream()>>>(n, d_inner, head_size, scale, zeros, src0->nb[1]/sizeof(float), src2->nb[1]/sizeof(float),
                        (float *)src0->data, (const float *)src1->data, (const float *)src2->data, (const float *)src3->data, (float *)dst->data);
            } else {
                k_inkling2_conv_1_biased<<<nblock, k_block_size, 0, ctx.stream()>>>(n, d_inner, d_conv, head_size, scale, zeros, src0->nb[1]/sizeof(float), src2->nb[1]/sizeof(float),
                        (float *)src0->data, (const float *)src1->data, (const float *)src2->data, (const float *)src3->data, (float *)dst->data);
            }
        } else {
            if (d_conv == 4) {
                k_inkling2_conv_1<4><<<nblock, k_block_size, 0, ctx.stream()>>>(n, d_inner, scale, zeros, src0->nb[1]/sizeof(float), src2->nb[1]/sizeof(float),
                        (float *)src0->data, (const float *)src1->data, (const float *)src2->data, (float *)dst->data);
            } else {
                k_inkling2_conv_1<<<nblock, k_block_size, 0, ctx.stream()>>>(n, d_inner, d_conv, scale, zeros, src0->nb[1]/sizeof(float), src2->nb[1]/sizeof(float),
                        (float *)src0->data, (const float *)src1->data, (const float *)src2->data, (float *)dst->data);
            }
        }
    }
    else if (n_tok <= 32) {
        constexpr int k_block_size = 128;
        int nblock = (n + k_block_size - 1)/k_block_size;
        if (src3) {
            if (d_conv == 4) {
                k_inkling2_conv_n_small_biased<4><<<nblock, k_block_size, 0, ctx.stream()>>>(n, n_tok, d_inner, head_size, scale, zeros,
                        src0->nb[1]/sizeof(float), src2->nb[1]/sizeof(float), src1->nb[1]/sizeof(float), dst->nb[1]/sizeof(float), src3->nb[1]/sizeof(float),
                        (float *)src0->data, (const float *)src1->data, (const float *)src2->data, (const float *)src3->data, (float *)dst->data);
            } else {
                k_inkling2_conv_n_small_biased<<<nblock, k_block_size, 0, ctx.stream()>>>(n, n_tok, d_inner, d_conv, head_size, scale, zeros,
                        src0->nb[1]/sizeof(float), src2->nb[1]/sizeof(float), src1->nb[1]/sizeof(float), dst->nb[1]/sizeof(float), src3->nb[1]/sizeof(float),
                        (float *)src0->data, (const float *)src1->data, (const float *)src2->data, (const float *)src3->data, (float *)dst->data);
            }
        } else {
            if (d_conv == 4) {
                k_inkling2_conv_n_small<4><<<nblock, k_block_size, 0, ctx.stream()>>>(n, n_tok, d_inner, scale, zeros,
                        src0->nb[1]/sizeof(float), src2->nb[1]/sizeof(float), src1->nb[1]/sizeof(float), dst->nb[1]/sizeof(float),
                        (float *)src0->data, (const float *)src1->data, (const float *)src2->data, (float *)dst->data);
            } else {
                k_inkling2_conv_n_small<<<nblock, k_block_size, 0, ctx.stream()>>>(n, n_tok, d_inner, d_conv, scale, zeros,
                        src0->nb[1]/sizeof(float), src2->nb[1]/sizeof(float), src1->nb[1]/sizeof(float), dst->nb[1]/sizeof(float),
                        (float *)src0->data, (const float *)src1->data, (const float *)src2->data, (float *)dst->data);
            }
        }
    } else {
        constexpr int k_block_size = 256;
        int nblock = (n + k_block_size - 1)/k_block_size;
        int nbt = (n_tok + 31)/32;
        dim3 grid(nblock, nbt, 1);
        if (d_conv == 4) {
            k_inkling2_conv_n_large_biased<4, 32><<<grid, k_block_size, 0, ctx.stream()>>>(n, n_tok, d_inner, head_size, scale, zeros,
                    src0->nb[1]/sizeof(float), src2->nb[1]/sizeof(float), src1->nb[1]/sizeof(float), dst->nb[1]/sizeof(float), src3 ? src3->nb[1]/sizeof(float) : 0,
                    (const float *)src0->data, (const float *)src1->data, (const float *)src2->data, src3 ? (const float *)src3->data : nullptr, (float *)dst->data);
        } else {
            k_inkling2_conv_n_large_biased<32><<<grid, k_block_size, 0, ctx.stream()>>>(n, n_tok, d_inner, d_conv, head_size, scale, zeros,
                    src0->nb[1]/sizeof(float), src2->nb[1]/sizeof(float), src1->nb[1]/sizeof(float), dst->nb[1]/sizeof(float), src3 ? src3->nb[1]/sizeof(float) : 0,
                    (const float *)src0->data, (const float *)src1->data, (const float *)src2->data, src3 ? (const float *)src3->data : nullptr, (float *)dst->data);
        }
        k_inkling2_conv_store_state<<<nblock, k_block_size, 0, ctx.stream()>>>(n, d_conv, src1->nb[1]/sizeof(float), src0->nb[1]/sizeof(float),
                (const float *)((const char *)src1->data + (n_tok - d_conv + 1)*src1->nb[1]), (float *)src0->data);
    }
}
