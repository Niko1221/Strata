// Xing4.0-29B-A4B's MoE half: routed SwiGLU experts plus one shared expert.  Host reference for the engine's
// standard_moe (the hy4-flash path is a latent MoE and cannot be reused: Xing4 experts read and write n_embd
// directly, there is no latent projection, no post-FFN norm and no swiglu clamp).
//
// The model's order (modeling_xing4_0.py:204-211, Xing4_0MoE.forward):
//   routed[t] = sum_r w[t,r] * down_{id_r}( silu(gate_{id_r}(x_t)) * up_{id_r}(x_t) )
//   y[t]      = routed[t] + down_shared( silu(gate_shared(x_t)) * up_shared(x_t) )
// The shared expert reads the ORIGINAL residual x, not the routed output.
#pragma once

#include <cstdint>

namespace strata::xing4_0 {

/// One pass over the routed experts and then the shared expert.  Layouts are the dequantised per-expert GGUF
/// tensors, row-major (row = output unit, column = input unit):
///   expert_gate / expert_up: [n_expert][n_ff][n_embd]
///   expert_down:             [n_expert][n_embd][n_ff]
///   shared_gate / shared_up: [n_shared_ff][n_embd]
///   shared_down:             [n_embd][n_shared_ff]
/// `ids` [n_tok, top_k] int32 and `weights` [n_tok, top_k] F32 come from router_topk_sigmoid.  `n_shared_ff` may
/// be 0 (then the three shared pointers are ignored).  `scratch` holds max(n_ff, n_shared_ff) floats.
/// Returns false, without a documented output, on a bad shape, a null buffer or an id out of range.
bool standard_moe(const float* x, const float* expert_gate, const float* expert_up, const float* expert_down,
                  const float* shared_gate, const float* shared_up, const float* shared_down, const int32_t* ids,
                  const float* weights, int n_tok, int n_embd, int n_ff, int n_expert, int top_k, int n_shared_ff,
                  float* out, float* scratch);

/// One dense SwiGLU MLP (the two leading dense blocks): gate/up are [n_ff][n_embd], down [n_embd][n_ff].
/// `out` is [n_tok][n_embd], `scratch` holds n_ff floats.
void dense_mlp(const float* x, const float* gate, const float* up, const float* down, int n_tok, int n_embd,
               int n_ff, float* out, float* scratch);

}  // namespace strata::xing4_0
