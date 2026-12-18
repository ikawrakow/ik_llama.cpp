#include "add-exact-cols.cuh"

template <typename vt> static __device__ __forceinline__ float aec_to_float(vt v);
template <> __device__ __forceinline__ float aec_to_float<float>(float v) { return v; }
template <> __device__ __forceinline__ float aec_to_float<nv_bfloat16>(nv_bfloat16 v) { return __bfloat162float(v); }

template <typename vt>
static __global__ void k_add_exact_cols(float * __restrict__ dst, const char * __restrict__ x, const int32_t * __restrict__ cols,
        const char * __restrict__ vals, const char * __restrict__ ids, int64_t nr, int k, int64_t x_ne1,
        size_t x_nb1, size_t x_nb2, size_t d_nb1, size_t d_nb2, size_t ids_nb0, size_t ids_nb1, size_t vals_nb1, size_t vals_nb2) {
    const int64_t r = (int64_t)blockIdx.x*blockDim.x + threadIdx.x;
    if (r >= nr) return;
    const int i1 = blockIdx.y, i2 = blockIdx.z;
    const int m = ids ? *(const int32_t *)(ids + i1*ids_nb0 + i2*ids_nb1) : 0;
    if (m < 0) return;
    const float * xr = (const float *)(x + (ids ? i1 % x_ne1 : i1)*x_nb1 + i2*x_nb2);
    const int32_t * cm = cols + m*k;
    const char * vm = vals + m*vals_nb2;
    float s = 0.0f;
    for (int j = 0; j < k; ++j) s += aec_to_float(((const vt *)(vm + j*vals_nb1))[r]) * xr[cm[j]];
    float * d = (float *)((char *)dst + i1*d_nb1 + i2*d_nb2);
    d[r] += s;
}

void ggml_cuda_op_add_exact_cols(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x    = dst->src[1];
    const ggml_tensor * cols = dst->src[2];
    const ggml_tensor * vals = dst->src[3];
    const ggml_tensor * ids  = dst->src[4];
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32 && cols->type == GGML_TYPE_I32);
    GGML_ASSERT(dst->ne[3] == 1 && x->ne[3] == 1 && dst->ne[1] <= 65535 && dst->ne[2] <= 65535);
    const int64_t nr = dst->ne[0];
    const int k = (int)cols->ne[0];
    const dim3 block(128, 1, 1), grid((nr + 127)/128, dst->ne[1], dst->ne[2]);
    cudaStream_t stream = ctx.stream();
    const char * idsd = ids ? (const char *)ids->data : nullptr;
    const size_t ids_nb0 = ids ? ids->nb[0] : 0, ids_nb1 = ids ? ids->nb[1] : 0;
    if (vals->type == GGML_TYPE_BF16) {
        k_add_exact_cols<nv_bfloat16><<<grid, block, 0, stream>>>((float *)dst->data, (const char *)x->data, (const int32_t *)cols->data,
                (const char *)vals->data, idsd, nr, k, x->ne[1], x->nb[1], x->nb[2], dst->nb[1], dst->nb[2], ids_nb0, ids_nb1, vals->nb[1], vals->nb[2]);
    } else {
        GGML_ASSERT(vals->type == GGML_TYPE_F32);
        k_add_exact_cols<float><<<grid, block, 0, stream>>>((float *)dst->data, (const char *)x->data, (const int32_t *)cols->data,
                (const char *)vals->data, idsd, nr, k, x->ne[1], x->nb[1], x->nb[2], dst->nb[1], dst->nb[2], ids_nb0, ids_nb1, vals->nb[1], vals->nb[2]);
    }
}

struct nt_aec_seg {
    float * dst; const float * x; const int32_t * cols; const char * vals;
    size_t x_nb1, d_nb1, vals_nb1; int nr, k, b0;
};
struct nt_aec_multi_args {
    nt_aec_seg s[3]; int nseg;
    float * out; const float * res; size_t out_nb1, res_nb1;
};
static constexpr int kAecBlock = 128;

template <typename vt>
static __device__ __forceinline__ float aec_seg_add(const nt_aec_seg & g, int r, int i1) {
    const float * xr = (const float *)((const char *)g.x + i1*g.x_nb1);
    float s = 0.0f;
    for (int j = 0; j < g.k; ++j) s += aec_to_float(((const vt *)(g.vals + j*g.vals_nb1))[r]) * xr[g.cols[j]];
    float * d = (float *)((char *)g.dst + i1*g.d_nb1);
    const float v = d[r] + s;
    d[r] = v;
    return v;
}

template <typename vt, int mode, bool res_first>
static __global__ void k_aec_multi(const nt_aec_multi_args p) {
    const int i1 = blockIdx.y;
    if constexpr (mode == 0) {
        const int b = blockIdx.x;
        const int si = p.nseg > 2 && b >= p.s[2].b0 ? 2 : p.nseg > 1 && b >= p.s[1].b0 ? 1 : 0;
        const int r = (b - p.s[si].b0)*kAecBlock + threadIdx.x;
        if (r >= p.s[si].nr) return;
        aec_seg_add<vt>(p.s[si], r, i1);
    } else {
        const int r = blockIdx.x*kAecBlock + threadIdx.x;
        if (r >= p.s[0].nr) return;
        float * o = (float *)((char *)p.out + i1*p.out_nb1);
        if constexpr (mode == 1) {
            const float g = aec_seg_add<vt>(p.s[0], r, i1);
            const float u = aec_seg_add<vt>(p.s[1], r, i1);
            o[r] = g * u / (1.0f + expf(-g));
        } else {
            const float v = aec_seg_add<vt>(p.s[0], r, i1);
            const float * rr = (const float *)((const char *)p.res + i1*p.res_nb1);
            o[r] = res_first ? rr[r] + v : v + rr[r];
        }
    }
}

static bool aec_fill(nt_aec_seg & g, const ggml_tensor * t, ggml_type & vt) {
    const ggml_tensor * x = t->src[1], * cols = t->src[2], * vals = t->src[3];
    if (t->src[4] || t->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || cols->type != GGML_TYPE_I32) return false;
    if (t->ne[2] != 1 || t->ne[3] != 1 || t->nb[0] != sizeof(float) || x->nb[0] != sizeof(float)) return false;
    if (vt == GGML_TYPE_COUNT) vt = vals->type;
    if (vals->type != vt || (vt != GGML_TYPE_BF16 && vt != GGML_TYPE_F32)) return false;
    g.dst = (float *)t->data; g.x = (const float *)x->data; g.cols = (const int32_t *)cols->data; g.vals = (const char *)vals->data;
    g.x_nb1 = x->nb[1]; g.d_nb1 = t->nb[1]; g.vals_nb1 = vals->nb[1]; g.nr = (int)t->ne[0]; g.k = (int)cols->ne[0];
    return true;
}

template <typename vt>
static void aec_launch(const nt_aec_multi_args & p, int mode, bool res_first, int nblk, int ne1, cudaStream_t stream) {
    const dim3 grid(nblk, ne1, 1), block(kAecBlock, 1, 1);
    if (mode == 0) k_aec_multi<vt, 0, false><<<grid, block, 0, stream>>>(p);
    else if (mode == 1) k_aec_multi<vt, 1, false><<<grid, block, 0, stream>>>(p);
    else if (res_first) k_aec_multi<vt, 2, true><<<grid, block, 0, stream>>>(p);
    else k_aec_multi<vt, 2, false><<<grid, block, 0, stream>>>(p);
}

int ggml_cuda_aec_multi(ggml_backend_cuda_context & ctx, const ggml_tensor * const * aec, int n, const ggml_tensor * fold) {
    if (n < 1 || n > 3) return -1;
    nt_aec_multi_args p = {};
    ggml_type vt = GGML_TYPE_COUNT;
    const int64_t ne1 = aec[0]->ne[1];
    for (int i = 0; i < n; ++i) {
        if (!aec_fill(p.s[i], aec[i], vt) || aec[i]->ne[1] != ne1) return -1;
    }
    if (ne1 > 65535) return -1;
    p.nseg = n;
    int mode = 0; bool res_first = false;
    auto f32c = [](const ggml_tensor * t) { return t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float) && t->ne[2] == 1 && t->ne[3] == 1; };
    if (fold && n == 2 && fold->op == GGML_OP_FUSED_MUL_UNARY && (ggml_unary_op)fold->op_params[0] == GGML_UNARY_OP_SILU &&
            *(const float *)(fold->op_params + 1) < 1e-6f && fold->src[1] && f32c(fold) && ggml_is_contiguous(fold) &&
            ggml_are_same_shape(fold->src[0], fold->src[1]) && ggml_are_same_shape(fold, aec[0]) &&
            ((fold->src[0] == aec[0] && fold->src[1] == aec[1]) || (fold->src[0] == aec[1] && fold->src[1] == aec[0]))) {
        if (fold->src[0] == aec[1]) std::swap(p.s[0], p.s[1]);
        mode = 1;
    } else if (fold && n == 1 && fold->op == GGML_OP_ADD && f32c(fold) && ggml_are_same_shape(fold, aec[0]) &&
            (fold->src[0] == aec[0]) != (fold->src[1] == aec[0])) {
        const ggml_tensor * res = fold->src[0] == aec[0] ? fold->src[1] : fold->src[0];
        if (f32c(res) && ggml_are_same_shape(res, aec[0])) {
            res_first = fold->src[1] == aec[0];
            p.res = (const float *)res->data; p.res_nb1 = res->nb[1];
            mode = 2;
        }
    }
    if (mode != 0) { p.out = (float *)fold->data; p.out_nb1 = fold->nb[1]; }
    int nblk = 0;
    if (mode == 0) {
        for (int i = 0; i < n; ++i) { p.s[i].b0 = nblk; nblk += (p.s[i].nr + kAecBlock - 1)/kAecBlock; }
    } else {
        nblk = (p.s[0].nr + kAecBlock - 1)/kAecBlock;
    }
    if (vt == GGML_TYPE_BF16) aec_launch<nv_bfloat16>(p, mode, res_first, nblk, (int)ne1, ctx.stream());
    else aec_launch<float>(p, mode, res_first, nblk, (int)ne1, ctx.stream());
    CUDA_CHECK_OOM(cudaGetLastError());
    return mode != 0 ? 1 : 0;
}

struct nt_moe_aec_args {
    const float * gate; const float * up; float * dst;
    int64_t gu_nb1, gu_nb2, d_nb1, d_nb2;
    const float * x; int64_t x_nb1, x_nb2; int x_ne1;
    const char * ids; size_t ids_nb0, ids_nb1;
    const int32_t * cols_g; const int32_t * cols_u; const char * vals_g; const char * vals_u; size_t vals_nb1, vals_nb2;
    int n_ff, k, op; float limit, beta, beta_linear;
};

template <typename vt>
static __global__ void k_moe_aec_act(const nt_moe_aec_args p) {
    const int r = blockIdx.x*blockDim.x + threadIdx.x;
    if (r >= p.n_ff) return;
    const int i1 = blockIdx.y, i2 = blockIdx.z;
    const int m = *(const int32_t *)(p.ids + i1*p.ids_nb0 + i2*p.ids_nb1);
    float * d = p.dst + i1*p.d_nb1 + i2*p.d_nb2;
    if (m < 0) { d[r] = 0.0f; return; }
    const float * xr = p.x + (i1 % p.x_ne1)*p.x_nb1 + i2*p.x_nb2;
    const int32_t * cg = p.cols_g + m*p.k, * cu = p.cols_u + m*p.k;
    const char * vg = p.vals_g + m*p.vals_nb2, * vu = p.vals_u + m*p.vals_nb2;
    float sg = 0.0f, su = 0.0f;
    for (int j = 0; j < p.k; ++j) {
        sg += aec_to_float(((const vt *)(vg + j*p.vals_nb1))[r]) * xr[cg[j]];
        su += aec_to_float(((const vt *)(vu + j*p.vals_nb1))[r]) * xr[cu[j]];
    }
    const float g = p.gate[i1*p.gu_nb1 + i2*p.gu_nb2 + r] + sg;
    const float u = p.up  [i1*p.gu_nb1 + i2*p.gu_nb2 + r] + su;
    float o;
    if (p.op == GGML_UNARY_OP_SITU_GLU) {
        o = situ_glu(g, u, p.beta, p.beta_linear);
    } else if (p.op == GGML_UNARY_OP_GELU) {
        constexpr float GELU_COEF_A    = 0.044715f;
        constexpr float SQRT_2_OVER_PI = 0.79788456080286535587989211986876f;
        o = 0.5f*g*u*(1.0f + tanhf(SQRT_2_OVER_PI*g*(1.0f + GELU_COEF_A*g*g)));
    } else if (p.limit < 1e-6f) {
        o = g * u / (1.0f + expf(-g));
    } else {
        float s = g / (1.0f + expf(-g));
        s = min(s, p.limit);
        o = s * max(-p.limit, min(p.limit, u));
    }
    d[r] = o;
}

void ggml_cuda_moe_aec_act(ggml_backend_cuda_context & ctx, const ggml_tensor * node, const float * gate, const float * up,
        int64_t gu_nb1, int64_t gu_nb2) {
    const ggml_tensor * x  = node->src[2];
    const ggml_tensor * ids = node->src[3];
    const ggml_tensor * cu = node->src[6], * vu = node->src[7];
    const ggml_tensor * cg = node->src[8] ? node->src[8] : cu, * vg = node->src[9] ? node->src[9] : vu;
    const int64_t n_ff = node->ne[0];
    GGML_ASSERT(node->type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32 && node->ne[3] == 1 && node->ne[1] <= 65535 && node->ne[2] <= 65535);
    const size_t half = node->src[1] ? 0 : n_ff*ggml_element_size(vu);
    nt_moe_aec_args p;
    p.gate = gate; p.up = up; p.dst = (float *)node->data;
    p.gu_nb1 = gu_nb1; p.gu_nb2 = gu_nb2; p.d_nb1 = node->nb[1]/sizeof(float); p.d_nb2 = node->nb[2]/sizeof(float);
    p.x = (const float *)x->data; p.x_nb1 = x->nb[1]/sizeof(float); p.x_nb2 = x->nb[2]/sizeof(float); p.x_ne1 = (int)x->ne[1];
    p.ids = (const char *)ids->data; p.ids_nb0 = ids->nb[0]; p.ids_nb1 = ids->nb[1];
    p.cols_g = (const int32_t *)cg->data; p.cols_u = (const int32_t *)cu->data;
    p.vals_g = (const char *)vg->data; p.vals_u = (const char *)vu->data + half; p.vals_nb1 = vu->nb[1]; p.vals_nb2 = vu->nb[2];
    p.n_ff = (int)n_ff; p.k = (int)cu->ne[0]; p.op = node->op_params[0];
    p.limit = *(const float *)(node->op_params + 1); p.beta = *(const float *)(node->op_params + 2); p.beta_linear = *(const float *)(node->op_params + 3);
    const dim3 block(128, 1, 1), grid((n_ff + 127)/128, node->ne[1], node->ne[2]);
    if (vu->type == GGML_TYPE_BF16) {
        k_moe_aec_act<nv_bfloat16><<<grid, block, 0, ctx.stream()>>>(p);
    } else {
        k_moe_aec_act<float><<<grid, block, 0, ctx.stream()>>>(p);
    }
}
