#include "delta-product.cuh"

struct delta_product_input {
    const float * data;
    size_t nb0, nb1, nb2, nb3;

    explicit delta_product_input(const ggml_tensor * x) : data((const float *) x->data),
        nb0(x->nb[0]/sizeof(float)), nb1(x->nb[1]/sizeof(float)),
        nb2(x->nb[2]/sizeof(float)), nb3(x->nb[3]/sizeof(float)) {}

    __device__ const float * row(int t, int h, int b) const {
        return data + t*nb1 + h*nb2 + b*nb3;
    }
};

template<int lanes, int rows>
static __device__ __forceinline__ float delta_sum(float x) {
#pragma unroll
    for (int mask = lanes*rows/2; mask >= rows; mask >>= 1) {
        x += __shfl_xor_sync(0xffffffff, x, mask, 32);
    }
    return x;
}

template<int cols, int n_upd>
struct delta_product_token {
    float kq[n_upd + 1][cols], v[n_upd], beta[n_upd], g;
};

template<int K, int rows, int lanes, int n_upd>
static __global__ void delta_product_f32(
        delta_product_input q, delta_product_input k, delta_product_input v, delta_product_input g, delta_product_input beta,
        const float * state, float * dst, float * saved, const float * mask, int V, int n_heads, int n_heads_k, int n_tokens, int n_seqs) {
    constexpr int cols = K/lanes;
    const int group = blockIdx.x*blockDim.y + threadIdx.y;
    const int head = group / (V/rows);
    const int h = head % n_heads;
    const int hk = h*n_heads_k/n_heads;
    const int b = head / n_heads;
    const int row = group % (V/rows)*rows + threadIdx.x % rows;
    const int col = threadIdx.x / rows;
    const size_t offset = ((size_t) head*K + col)*V + row;
    const size_t state_size = (size_t) n_seqs*n_heads*K*V;
    float * final_state = dst + (size_t) n_seqs*n_tokens*n_heads*V;

    float s[cols];
#pragma unroll
    for (int i = 0; i < cols; ++i) {
        s[i] = state[offset + i*lanes*V];
        if (mask) {
            s[i] *= mask[b];
        }
    }

    auto load = [&](delta_product_token<cols, n_upd> & x, int t) {
#pragma unroll
        for (int j = 0; j <= n_upd; ++j) {
            const float * kq = j < n_upd ? k.row(t, j*n_heads_k + hk, b) : q.row(t, hk, b);
#pragma unroll
            for (int i = 0; i < cols; ++i) {
                x.kq[j][i] = kq[col + lanes*i];
            }
            if (j < n_upd) {
                x.v[j] = v.row(t, j*n_heads + h, b)[row];
                x.beta[j] = beta.row(j, t, b)[h*beta.nb0];
            }
        }
        x.g = g.row(0, h, b)[t*g.nb0];
    };

    delta_product_token<cols, n_upd> next;
    load(next, 0);
    for (int t = 0; t < n_tokens; ++t) {
        const auto x = next;
        load(next, min(t + 1, n_tokens - 1));
        const float decay = expf(x.g);
#pragma unroll
        for (int i = 0; i < cols; ++i) {
            s[i] *= decay;
        }

#pragma unroll
        for (int j = 0; j < n_upd; ++j) {
            const float gate = 1.0f / (1.0f + expf(-x.beta[j]));
            float pred = 0.0f;
#pragma unroll
            for (int i = 0; i < cols; ++i) {
                pred += s[i] * x.kq[j][i];
            }
            const float residual = gate * (x.v[j] - delta_sum<lanes, rows>(pred));
#pragma unroll
            for (int i = 0; i < cols; ++i) {
                s[i] += residual * x.kq[j][i];
            }
        }

        float y = 0.0f;
#pragma unroll
        for (int i = 0; i < cols; ++i) {
            y += s[i] * x.kq[n_upd][i];
        }
        y = delta_sum<lanes, rows>(y);
        if (col == 0) {
            dst[(((size_t) b*n_tokens + t)*n_heads + h)*V + row] = y * (1.0f / sqrtf((float) K));
        }
        if (saved || t + 1 == n_tokens) {
            float * out = t + 1 == n_tokens ? final_state : saved + t*state_size;
#pragma unroll
            for (int i = 0; i < cols; ++i) {
                out[offset + i*lanes*V] = s[i];
            }
        }
    }
}

template<int K>
static void launch_delta_product(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const auto src = dst->src;
    const int n_tokens = src[0]->ne[1];
    const int n_heads  = src[4]->ne[0];
    const int n_heads_k = src[0]->ne[2];
    const int n_seqs   = src[0]->ne[3];
    const int V        = src[2]->ne[0];
    constexpr int rows = 4;
    constexpr int lanes = 8;
    constexpr int warps = 2;
    constexpr int n_upd = 3;
    const dim3 block(lanes*rows, warps);
    const int blocks = n_heads*n_seqs*(V/(rows*warps));
    delta_product_f32<K, rows, lanes, n_upd><<<blocks, block, 0, ctx.stream()>>>(
        delta_product_input(src[0]), delta_product_input(src[1]), delta_product_input(src[2]),
        delta_product_input(src[3]), delta_product_input(src[4]),
        (const float *) src[5]->data, (float *) dst->data, src[6] ? (float *) src[6]->data : nullptr,
        src[7] ? (const float *) src[7]->data : nullptr, V, n_heads, n_heads_k, n_tokens, n_seqs);
}

void ggml_cuda_op_delta_product(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->src[0]->ne[0]) {
        case  64: launch_delta_product< 64>(ctx, dst); break;
        case 128: launch_delta_product<128>(ctx, dst); break;
    }
    CUDA_CHECK(cudaGetLastError());
}
