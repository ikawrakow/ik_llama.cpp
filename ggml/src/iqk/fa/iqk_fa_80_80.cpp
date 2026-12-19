#include "iqk/iqk_config.h"

#if defined IQK_IMPLEMENT && defined GGML_IQK_FLASH_ATTENTION

#include "iqk/fa/iqk_fa_templates.h"

IQK_FA_CASE(iqk_fa_80_80) {

    auto type_k = ggml_type(int_type_k);
    auto type_v = ggml_type(int_type_v);

    if (type_k != GGML_TYPE_F16 || type_v != GGML_TYPE_F16) {
        return false;
    }

    stride_q /= sizeof(float); // q stride as float
    auto ck = (const char *)k;
    auto cv = (const char *)v;
    auto cm = (const char *)mask;

    HelperF16 kh(ck, stride_k);
    HelperF16 vh(cv, stride_v);

    if (nk%128 == 0) {
        iqk_flash_helper<80, 80, 128>(kh, vh, nq, nk, stride_q, stride_m, stride_qkv, q, cm, scale, softcap, qkv, sinkf, sink_stride, M, S);
    }
    else if (nk%64 == 0) {
        iqk_flash_helper<80, 80,  64>(kh, vh, nq, nk, stride_q, stride_m, stride_qkv, q, cm, scale, softcap, qkv, sinkf, sink_stride, M, S);
    }
    else if (nk%32 == 0) {
        iqk_flash_helper<80, 80,  32>(kh, vh, nq, nk, stride_q, stride_m, stride_qkv, q, cm, scale, softcap, qkv, sinkf, sink_stride, M, S);
    } else {
        return false;
    }

    return true;

}

IQK_FA_CASE(iqk_fa_72_72) {

    auto type_k = ggml_type(int_type_k);
    auto type_v = ggml_type(int_type_v);

    if (type_k != GGML_TYPE_F16 || type_v != GGML_TYPE_F16) {
        return false;
    }

    stride_q /= sizeof(float); // q stride as float
    auto ck = (const char *)k;
    auto cv = (const char *)v;
    auto cm = (const char *)mask;

    if constexpr (72 % F16::block_size == 0) {

//#ifdef __AVX512__
//    HelperF16S kh(ck, stride_k);
//    HelperF16S vh(cv, stride_v);
//#else
    HelperF16 kh(ck, stride_k);
    HelperF16 vh(cv, stride_v);
//#endif

    if (nk%128 == 0) {
        iqk_flash_helper<72, 72, 128>(kh, vh, nq, nk, stride_q, stride_m, stride_qkv, q, cm, scale, softcap, qkv, sinkf, sink_stride, M, S);
    }
    else if (nk%64 == 0) {
        iqk_flash_helper<72, 72,  64>(kh, vh, nq, nk, stride_q, stride_m, stride_qkv, q, cm, scale, softcap, qkv, sinkf, sink_stride, M, S);
    }
    else if (nk%32 == 0) {
        iqk_flash_helper<72, 72,  32>(kh, vh, nq, nk, stride_q, stride_m, stride_qkv, q, cm, scale, softcap, qkv, sinkf, sink_stride, M, S);
    } else {
        return false;
    }

    return true;

    } else {
        return false;
    }

}

#endif
