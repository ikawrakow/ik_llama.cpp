#include "common.cuh"

void ggml_cuda_op_topk_moe(ggml_backend_cuda_context & ctx,
                           const ggml_tensor *         logits,
                           ggml_tensor *               weights,
                           ggml_tensor *               top_k,
                           ggml_tensor *               bias = nullptr);

bool ggml_cuda_should_use_topk_moe(const ggml_tensor * softmax, const ggml_tensor * weights);

bool ggml_cuda_topk_moe_sqrtsp_supported(int n_experts, int n_expert_used);

void ggml_cuda_op_topk_moe_sqrtsp(ggml_backend_cuda_context & ctx,
                                  const ggml_tensor *         probs,
                                  const ggml_tensor *         bias,
                                  ggml_tensor *               ids,
                                  ggml_tensor *               weights,
                                  ggml_tensor *               scale_node = nullptr); // also write the following GGML_OP_SCALE

