#include "../iqk_mmvq_templates.cuh"
#include "../nt-mmvq.cuh"

void mul_mat_vec_iq3_nt_q8_1_cuda(const mmvq_args & args, cudaStream_t stream) {
    nt_mul_mat_vec_1_cuda<GGML_TYPE_IQ3_NT>(args, stream);
}
