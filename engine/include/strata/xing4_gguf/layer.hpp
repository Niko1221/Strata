// Xing4.0-29B-A4B's decoder layer, host-side: the mHC half around attention and the mHC half around the FFN.
// This is the composition the CUDA port has to reproduce (modeling_xing4_0.py:503-536):
//
//   post, comb, collapsed = attn_hc(streams);  collapsed = input_layernorm(collapsed)
//   streams = post * mla(collapsed) + comb * streams
//   post, comb, collapsed = ffn_hc(streams);   collapsed = post_attention_layernorm(collapsed)
//   out     = post * ffn(collapsed) + comb * streams
//
// `ffn` is the dense MLP on the two leading blocks and the standard MoE on every later block.  Streams are
// [n_tok][hc][n_embd]; the FFN/MLA halves see the collapsed [n_tok][n_embd] row.
#pragma once

#include <cstdint>

#include "strata/xing4_gguf/mla.hpp"

namespace strata::xing4_0 {

struct LayerShape {
    int n_tok = 0;
    int n_embd = 0;
    int hc = 0;
    float rms_eps = 1.0e-6f;
    int sinkhorn_iters = 20;
    float hc_eps = 1.0e-6f;
    float clamp_min = -30.0f;
    float clamp_max = 30.0f;
    int n_ff = 0;         ///< dense MLP width, or the routed experts' width when n_expert > 0
    int n_expert = 0;     ///< 0 = the dense layer (the two leading blocks)
    int top_k = 0;
    int n_shared_ff = 0;
    float routed_scale = 2.0f;
    MlaShape mla{};
};

struct LayerWeights {
    const float* attn_hc_fn = nullptr;
    const float* attn_hc_base = nullptr;
    const float* attn_hc_scale = nullptr;
    const float* attn_norm = nullptr;
    const float* q_a_weight = nullptr;
    const float* q_a_norm = nullptr;
    const float* q_b_weight = nullptr;
    const float* kv_a_weight = nullptr;
    const float* kv_a_norm = nullptr;
    const float* kv_b_weight = nullptr;
    const float* o_weight = nullptr;
    const float* ffn_hc_fn = nullptr;
    const float* ffn_hc_base = nullptr;
    const float* ffn_hc_scale = nullptr;
    const float* ffn_norm = nullptr;
    const float* dense_gate = nullptr;
    const float* dense_up = nullptr;
    const float* dense_down = nullptr;
    const float* router_weight = nullptr;  ///< [n_expert][n_embd]
    const float* router_bias = nullptr;    ///< [n_expert]
    const float* expert_gate = nullptr;    ///< [n_expert][n_ff][n_embd]
    const float* expert_up = nullptr;
    const float* expert_down = nullptr;    ///< [n_expert][n_embd][n_ff]
    const float* shared_gate = nullptr;    ///< [n_shared_ff][n_embd]
    const float* shared_up = nullptr;
    const float* shared_down = nullptr;
};

/// Floats the workspace must hold, or 0 when the shape is invalid.
long long layer_workspace_floats(const LayerShape& shape);

/// int32 ids + float weights the MoE half needs (n_tok*top_k each), or 0 for a dense layer.
long long layer_router_slots(const LayerShape& shape);

/// `cos`/`sin` [n_tok][qk_rope/2]; `out_streams` [n_tok][hc][n_embd].  `ids`/`topk_weights` are only touched
/// when `shape.n_expert > 0`.  Returns false on a bad shape, a null buffer or a failed sub-step.
bool layer_forward(const float* streams, const float* cos, const float* sin, const LayerWeights& weights,
                   const LayerShape& shape, float* out_streams, float* workspace, int32_t* ids, float* topk_weights);

}  // namespace strata::xing4_0
