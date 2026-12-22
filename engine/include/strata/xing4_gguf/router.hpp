// Xing4.0-29B-A4B's router: sigmoid gate, selection bias, top-4.  Host reference for the engine's CUDA
// router, whose k used to be the compile-time constant 16 (hy4-flash's top-16).
//
// The model's order (modeling_xing4_0.py:143-155) is the Hy4 router's with another k:
//   p_e = sigmoid(logit_e);  rank_e = p_e + bias_e;  take the k best (a tie keeps the lower expert index);
//   weight_r = p_{id_r} / max(sum_r p_{id_r}, 2^-14) * routed_scale.
// The weights are the UNBIASED p; the bias only ranks.  This function is what the kernel must reproduce.
#pragma once

#include <cstdint>

namespace strata::xing4_0 {

/// The CUDA kernel's shared-memory cap.  Xing4 needs 4; keeping room to 16 lets the same kernel serve the
/// existing families without a second instantiation.
inline constexpr int kRouterMaxTopK = 16;

bool router_topk_sigmoid_supported(int n_expert, int k);

/// `logits` [n_tok, n_expert] F32; `ids` [n_tok, k] int32; `weights` [n_tok, k] F32.  Returns false (nothing
/// written) when the shape is unsupported.
bool router_topk_sigmoid(const float* logits, const float* bias, int n_expert, int k, int n_tok, float scale,
                         int32_t* ids, float* weights);

}  // namespace strata::xing4_0
