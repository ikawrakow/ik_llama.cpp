#include "multiadd.cuh"

static __global__ void multi_add_f32(int nused, int64_t ne0, int64_t ne1, int64_t nb1, int64_t nb01, const char * src0, char * dst, [[maybe_unused]] float scale) {
    const int64_t i = blockDim.x*blockIdx.x + threadIdx.x;
    int64_t k = ne0*ne1;
    if (i >= k) {
        return;
    }
    int i1 = i / ne0;
    int i0 = i % ne0;
    float * result = (float *)(dst + i1*nb1);
    const float * s = (const float *)(src0 + i1*nb01) + i0;
    if (nused == 1) {
        result[i0] = s[0]*scale;
    } else {
        float sum = s[0] + s[ne0];
        for (int j = 2; j < nused; ++j) sum += s[j*ne0];
        result[i0] = sum*scale;
    }
}

static void multi_add_f32_cuda(int nused, int64_t ne0, int64_t ne1, int64_t nb1, int64_t nb01, const char * src0, char * dst, cudaStream_t stream, float scale = 1.0f) {
    int64_t k = ne0 * ne1;
    const int num_blocks = (k + CUDA_MULTI_ADD_BLOCK_SIZE - 1) / CUDA_MULTI_ADD_BLOCK_SIZE;
    multi_add_f32<<<num_blocks, CUDA_MULTI_ADD_BLOCK_SIZE, 0, stream>>>(nused, ne0, ne1, nb1, nb01, src0, dst, scale);
}

static __global__ void multi_add_unary_f32(int nused, int64_t ne0, int64_t nelem, const float * src0, const float * src1, float * dst, [[maybe_unused]] float scale) {
    const int64_t i = blockDim.x*blockIdx.x + threadIdx.x;
    if (i >= nelem) {
        return;
    }
    int i1 = i / ne0;
    int i0 = i % ne0;
    auto result = dst + i1*ne0;
    auto gate   = src0 + i1*ne0*nused + i0;
    auto up     = src1 + i1*ne0*nused + i0;
    float sum   = 0.0f;
    for (int j = 0; j < nused; ++j) {
        sum += up[0] / (1.0f + expf(-gate[0]));
        gate += ne0; up += ne0;
    }
    result[i0] = sum*scale;
}

void ggml_cuda_op_multi_add_unary(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && dst->ne[2] == 1 && dst->ne[3] == 1 && ggml_is_contiguous(dst));
    auto src0 = dst->src[0];
    auto src1 = dst->src[1];
    GGML_ASSERT(src0->type == GGML_TYPE_F32 && src0->ne[2] == 1 && src0->ne[3] == 1 && ggml_is_contiguous(src0));
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && src1->ne[2] == 1 && src1->ne[3] == 1 && ggml_is_contiguous(src1));
    GGML_ASSERT(ggml_are_same_shape(src0, src1));
    GGML_ASSERT(src0->ne[1] == dst->ne[1]);
    GGML_ASSERT(src0->ne[0] % dst->ne[0] == 0);
    int nused = src0->ne[0] / dst->ne[0];
    auto unary_op = ggml_unary_op(dst->op_params[0]);
    GGML_ASSERT(unary_op == GGML_UNARY_OP_SIGMOID);
    float scale;
    memcpy(&scale, dst->op_params + 1, sizeof(scale));

    auto nelem = ggml_nelements(dst);
    int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    if (nsm*256 <= nelem) {
        int num_blocks = (nelem + 255)/256;
        multi_add_unary_f32<<<num_blocks, 256, 0, ctx.stream()>>>(nused, dst->ne[0], nelem,
                (const float *)src0->data, (const float *)src1->data, (float *)dst->data, scale);
    } else {
        int num_blocks = (nelem + 127)/128;
        multi_add_unary_f32<<<num_blocks, 128, 0, ctx.stream()>>>(nused, dst->ne[0], nelem,
                (const float *)src0->data, (const float *)src1->data, (float *)dst->data, scale);
    }
}

void ggml_cuda_op_multi_add(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->ne[2] == 1 && dst->ne[3] == 1);
    GGML_ASSERT(dst->nb[0] == sizeof(float));
    if (dst->op == GGML_OP_SCALE) {
        auto madd = dst->src[0];
        GGML_ASSERT(madd->op == GGML_OP_MULTI_ADD);
        float scale;
        memcpy(&scale, dst->op_params, sizeof(scale));
        int nused = madd->op_params[0];
        GGML_ASSERT(nused >= 1);
        const char * src0 = (const char *)madd->src[0]->data;
        cudaStream_t stream = ctx.stream();
        multi_add_f32_cuda(nused, madd->ne[0], madd->ne[1], madd->nb[1], madd->src[0]->nb[1], src0, (char *)dst->data, stream, scale);
        return;
    }
    int nused = dst->op_params[0];
    GGML_ASSERT(nused >= 1);
    const char * src0 = (const char *)dst->src[0]->data;
    cudaStream_t stream = ctx.stream();
    multi_add_f32_cuda(nused, dst->ne[0], dst->ne[1], dst->nb[1], dst->src[0]->nb[1], src0, (char *)dst->data, stream);
}


static __global__ void mul_multi_add_f32(int nused, int64_t ne0, int64_t ne1, int64_t nb1, int64_t nb01, int64_t nb02, int64_t nb11, int64_t nb12, const char * src0, const char * src1, char * dst) {
    const int64_t i = blockDim.x*blockIdx.x + threadIdx.x;
    int64_t k = ne0*ne1;
    if (i >= k) {
        return;
    }
    int i1 = i / ne0;
    int i0 = i % ne0;
    float * result = (float *)(dst + i1*nb1);

    auto c0 = src0 + i1*nb02;
    auto c1 = src1 + i1*nb12;

    float sum = 0;
    for (int j = 0; j < nused; ++j) {
        auto x0 = (const float *)c0;
        auto x1 = (const float *)c1;
        sum += x0[i0] * x1[0];
        c0 += nb01;
        c1 += nb11;
    }
    result[i0] = sum;
}

static void mul_multi_add_f32_cuda(int nused, int64_t ne0, int64_t ne1, int64_t nb1, int64_t nb01, int64_t nb02, int64_t nb11, int64_t nb12,
        const char * src0, const char * src1, char * dst, cudaStream_t stream) {
    int64_t k = ne0 * ne1;
    const int num_blocks = (k + CUDA_MULTI_ADD_BLOCK_SIZE - 1) / CUDA_MULTI_ADD_BLOCK_SIZE;
    mul_multi_add_f32<<<num_blocks, CUDA_MULTI_ADD_BLOCK_SIZE, 0, stream>>>(nused, ne0, ne1, nb1, nb01, nb02, nb11, nb12, src0, src1, dst);
}

static __global__ void mul_multi_add_f32(int nused, int64_t ne0, int64_t ne1, int64_t nb1, int64_t nb01, int64_t nb02, int64_t nb11, int64_t nb12, int64_t nb31,
        const char * src0, const char * src1, char * dst, const float * scales, const char * cids) {
    const int64_t i = blockDim.x*blockIdx.x + threadIdx.x;
    int64_t k = ne0*ne1;
    if (i >= k) {
        return;
    }
    int i1 = i / ne0;
    int i0 = i % ne0;
    float * result = (float *)(dst + i1*nb1);

    const int * ids = (const int *)(cids + i1 * nb31);

    auto c0 = src0 + i1*nb02;
    auto c1 = src1 + i1*nb12;

    float sum = 0;
    for (int j = 0; j < nused; ++j) {
        auto x0 = (const float *)c0;
        auto x1 = (const float *)c1;
        sum += x0[i0] * x1[0] * scales[ids[j]];
        c0 += nb01;
        c1 += nb11;
    }
    result[i0] = sum;
}

static void mul_multi_add_f32_cuda(int nused, int64_t ne0, int64_t ne1, int64_t nb1, int64_t nb01, int64_t nb02, int64_t nb11, int64_t nb12, int64_t nb31,
        const char * src0, const char * src1, char * dst, const float * scales, const char * ids, cudaStream_t stream) {
    int64_t k = ne0 * ne1;
    const int num_blocks = (k + CUDA_MULTI_ADD_BLOCK_SIZE - 1) / CUDA_MULTI_ADD_BLOCK_SIZE;
    mul_multi_add_f32<<<num_blocks, CUDA_MULTI_ADD_BLOCK_SIZE, 0, stream>>>(nused, ne0, ne1, nb1, nb01, nb02, nb11, nb12, nb31, src0, src1, dst, scales, ids);
}

void ggml_cuda_op_mul_multi_add(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    auto src0 = dst->src[0];
    auto src1 = dst->src[1];
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->ne[0] ==  dst->ne[0]);
    GGML_ASSERT(src0->ne[2] ==  dst->ne[1]);
    GGML_ASSERT(src0->ne[1] == src1->ne[1]);
    GGML_ASSERT(src0->ne[2] == src1->ne[2]);
    GGML_ASSERT(src0->ne[3] == src1->ne[3]);
    GGML_ASSERT(src0->ne[3] == 1);
    GGML_ASSERT(src1->ne[0] == 1);

    auto src2 = dst->src[2];
    auto src3 = dst->src[3];
    if (src2 && src3) {
        GGML_ASSERT(src3->ne[0] == src0->ne[1]);
        GGML_ASSERT(src3->type == GGML_TYPE_I32);
        GGML_ASSERT(src2->type == GGML_TYPE_F32);

        mul_multi_add_f32_cuda(src0->ne[1], dst->ne[0], dst->ne[1], dst->nb[1], src0->nb[1], src0->nb[2], src1->nb[1], src1->nb[2], src3->nb[1],
                (const char *)src0->data, (const char *)src1->data, (char *)dst->data, (const float *)src2->data, (const char *)src3->data, ctx.stream());

        return;
    }

    mul_multi_add_f32_cuda(src0->ne[1], dst->ne[0], dst->ne[1], dst->nb[1], src0->nb[1], src0->nb[2], src1->nb[1], src1->nb[2],
            (const char *)src0->data, (const char *)src1->data, (char *)dst->data, ctx.stream());
}

// ---------------------------------------------------------------------------------------------
// MoE merge (on by default, GGML_CUDA_FUSE_MOE_MERGE=0 disables):
//   experts = ADD(a, b)                       (GPU + CPU expert results of a share-split MoE layer)
//   moe     = MUL_MULTI_ADD(experts, w [, scales, ids])
//   out     = ADD(moe, s)  or ADD(s, moe)     (optional: + shared expert)
// in one kernel. Per element exactly the unfused arithmetic: x = a + b; sum += x * w (* scale); out = sum + s.
// experts and moe are still written (cheap, keeps other readers valid).
// ---------------------------------------------------------------------------------------------
static __global__ void k_sk_moe_merge(int nused, int64_t ne0, int64_t ne1,
        const char * a, int64_t nba1, int64_t nba2, const char * b, int64_t nbb1, int64_t nbb2,
        char * e, int64_t nbe1, int64_t nbe2,
        const char * w, int64_t nbw1, int64_t nbw2,
        const float * scales, const char * cids, int64_t nbi1,
        char * r, int64_t nbr1,
        const char * sh, int64_t nbs1, char * f, int64_t nbf1) {
    const int64_t i = (int64_t)blockDim.x*blockIdx.x + threadIdx.x;
    if (i >= ne0*ne1) {
        return;
    }
    const int64_t i1 = i / ne0;
    const int64_t i0 = i % ne0;

    const int * ids = scales ? (const int *)(cids + i1*nbi1) : nullptr;
    float sum = 0;
    for (int j = 0; j < nused; ++j) {
        const float x = ((const float *)(a + i1*nba2 + j*nba1))[i0] + ((const float *)(b + i1*nbb2 + j*nbb1))[i0];
        ((float *)(e + i1*nbe2 + j*nbe1))[i0] = x;
        const float x1 = *(const float *)(w + i1*nbw2 + j*nbw1);
        if (scales) {
            sum += x * x1 * scales[ids[j]];
        } else {
            sum += x * x1;
        }
    }
    ((float *)(r + i1*nbr1))[i0] = sum;
    if (f) {
        ((float *)(f + i1*nbf1))[i0] = sum + ((const float *)(sh + i1*nbs1))[i0];
    }
}

static bool sk_overlap(const ggml_tensor * x, const ggml_tensor * y) {
    const char * x0 = (const char *) x->data, * x1 = x0 + ggml_nbytes(x);
    const char * y0 = (const char *) y->data, * y1 = y0 + ggml_nbytes(y);
    return x0 < y1 && y0 < x1;
}

static bool sk_same_layout(const ggml_tensor * x, const ggml_tensor * y) {
    return x->data == y->data && ggml_are_same_shape(x, y) && x->nb[1] == y->nb[1] && x->nb[2] == y->nb[2] && x->nb[3] == y->nb[3];
}

bool ggml_cuda_fuse_moe_merge_enabled() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_FUSE_MOE_MERGE"); return !e || atoi(e) != 0; }();
    return on;
}

bool ggml_cuda_op_sk_moe_merge(ggml_backend_cuda_context & ctx, ggml_tensor * add1, ggml_tensor * mmadd, ggml_tensor * add2) {
    if (add1->op != GGML_OP_ADD || mmadd->op != GGML_OP_MUL_MULTI_ADD || mmadd->src[0] != add1) return false;
    const ggml_tensor * a = add1->src[0], * b = add1->src[1];
    const ggml_tensor * w = mmadd->src[1];
    const ggml_tensor * scales = mmadd->src[2], * ids = mmadd->src[3];
    if ((scales == nullptr) != (ids == nullptr)) return false;
    for (const ggml_tensor * t : {a, b, (const ggml_tensor *) add1, w, (const ggml_tensor *) mmadd}) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float) || t->ne[3] != 1) return false;
    }
    if (!ggml_are_same_shape(a, b) || !ggml_are_same_shape(a, add1)) return false;
    if (w->ne[0] != 1 || w->ne[1] != add1->ne[1] || w->ne[2] != add1->ne[2]) return false;
    if (mmadd->ne[0] != add1->ne[0] || mmadd->ne[1] != add1->ne[2] || mmadd->ne[2] != 1 || mmadd->ne[3] != 1) return false;
    if (scales && (scales->type != GGML_TYPE_F32 || !ggml_is_contiguous(scales) || ids->type != GGML_TYPE_I32 || ids->ne[0] != add1->ne[1])) return false;

    const ggml_tensor * sh = nullptr;
    if (add2) {
        if (add2->op != GGML_OP_ADD || add2->type != GGML_TYPE_F32) return false;
        if (add2->src[0] == mmadd) sh = add2->src[1];
        else if (add2->src[1] == mmadd) sh = add2->src[0];
        else return false;
        if (sh->type != GGML_TYPE_F32 || !ggml_are_same_shape(sh, mmadd) || !ggml_are_same_shape(add2, mmadd) ||
            sh->nb[0] != sizeof(float) || add2->nb[0] != sizeof(float)) return false;
    }

    // outputs: add1 (e), mmadd (r), add2 (f). Only exact aliasing with an input read at the same index is safe.
    auto bad = [](const ggml_tensor * out, const ggml_tensor * in) {
        return sk_overlap(out, in) && !sk_same_layout(out, in);
    };
    if (bad(add1, a) || bad(add1, b) || sk_overlap(add1, w)) return false;
    if (scales && (sk_overlap(add1, scales) || sk_overlap(add1, ids))) return false;
    for (const ggml_tensor * in : {a, b, (const ggml_tensor *) add1, w}) {
        if (sk_overlap(mmadd, in)) return false;
    }
    if (scales && (sk_overlap(mmadd, scales) || sk_overlap(mmadd, ids))) return false;
    if (add2) {
        if (sk_overlap(mmadd, sh)) return false;
        for (const ggml_tensor * in : {a, b, (const ggml_tensor *) add1, w}) {
            if (sk_overlap(add2, in)) return false;
        }
        if (scales && (sk_overlap(add2, scales) || sk_overlap(add2, ids))) return false;
        if (bad(add2, mmadd) || bad(add2, sh)) return false;
    }

    const int64_t ne0 = add1->ne[0], ne1 = add1->ne[2];
    const int64_t k = ne0*ne1;
    const int num_blocks = (k + CUDA_MULTI_ADD_BLOCK_SIZE - 1) / CUDA_MULTI_ADD_BLOCK_SIZE;
    k_sk_moe_merge<<<num_blocks, CUDA_MULTI_ADD_BLOCK_SIZE, 0, ctx.stream()>>>((int) add1->ne[1], ne0, ne1,
            (const char *) a->data, a->nb[1], a->nb[2], (const char *) b->data, b->nb[1], b->nb[2],
            (char *) add1->data, add1->nb[1], add1->nb[2],
            (const char *) w->data, w->nb[1], w->nb[2],
            scales ? (const float *) scales->data : nullptr, ids ? (const char *) ids->data : nullptr, ids ? ids->nb[1] : 0,
            (char *) mmadd->data, mmadd->nb[1],
            sh ? (const char *) sh->data : nullptr, sh ? sh->nb[1] : 0,
            add2 ? (char *) add2->data : nullptr, add2 ? add2->nb[1] : 0);
    CUDA_CHECK(cudaGetLastError());
    return true;
}
