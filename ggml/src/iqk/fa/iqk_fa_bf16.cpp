#include "iqk/iqk_config.h"

#if defined IQK_IMPLEMENT && defined GGML_IQK_FLASH_ATTENTION && defined __ARM_FEATURE_BF16

#include "iqk/fa/iqk_fa_templates.h"

namespace {

template <int Dk, int Dv>
inline bool iqk_fa_bf16(int int_type_k, int int_type_v, int nq, int nk, int stride_q, int stride_k, int stride_v, int stride_m, int stride_qkv,
        const float * q, const void * k, const void * v, const void * mask, float scale, float softcap,
        float * qkv, const float * sinkf, int sink_stride, float * M, float * S) {
    GGML_UNUSED(int_type_k);
    if (int_type_v != GGML_TYPE_BF16) return false;
    iqk_flash_helper_T<Dk, Dv, 32>(nq, nk, stride_q/int(sizeof(float)), stride_k, stride_v, stride_m, stride_qkv,
            q, (const char *)k, (const char *)v, (const char *)mask, scale, softcap, qkv, sinkf, sink_stride, M, S);
    return true;
}

}

IQK_FA_CASE(iqk_fa_576_512_bf16) {
    return iqk_fa_bf16<576, 512>(int_type_k, int_type_v, nq, nk, stride_q, stride_k, stride_v, stride_m, stride_qkv,
            q, k, v, mask, scale, softcap, qkv, sinkf, sink_stride, M, S);
}

IQK_FA_CASE(iqk_fa_320_256_bf16) {
    return iqk_fa_bf16<320, 256>(int_type_k, int_type_v, nq, nk, stride_q, stride_k, stride_v, stride_m, stride_qkv,
            q, k, v, mask, scale, softcap, qkv, sinkf, sink_stride, M, S);
}

#endif
