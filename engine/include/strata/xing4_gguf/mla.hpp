// Xing4.0-29B-A4B's attention: standard DeepSeek MLA (q LoRA, kv LoRA, interleaved rope on the 64-wide tail,
// causal softmax over the 192-wide q/k and a 128-wide value).  Host reference for the engine's re-use of
// Xing4.0's MLA path: q/kv LoRA, interleaved rope, latent attention (no indexer, window, sinks or gate).
//
// The model's order (modeling_xing4_0.py:385-449, Xing4_0Attention.forward):
//   q = q_b( rmsnorm( q_a(x) ) )                      split per head: q_pass [qk_nope] + q_rot [qk_rope]
//   kv = kv_a(x)                                     split: k_pass [kv_lora] + k_rot [qk_rope]
//   k_nope, v = kv_b( rmsnorm(k_pass) )              per head: [qk_nope] + [v_head]
//   rope(q_rot) and rope(k_rot) are interleaved pairs (rope_interleave=true), k_rot is shared by every head
//   o = o_proj( concat_head( softmax(q.k * scale + causal) v ) )
// `cos`/`sin` are the per-pair angles [n_tok][qk_rope/2] (HuggingFace's cat(freqs, freqs) tables carry the
// same values twice; the interleaved helper only reads the first half).  Xing4 ships one KV head per attention
// head (32:32), so k_rot is expanded by the caller and a GQA ratio is not modelled here.
#pragma once

#include <cstdint>

namespace strata::xing4_0 {

struct MlaShape {
    int n_tok = 0;
    int n_embd = 0;
    int n_head = 0;
    int q_lora = 0;
    int kv_lora = 0;
    int qk_nope = 0;
    int qk_rope = 0;  ///< even; the tail that rope rotates, two units per pair
    int v_head = 0;
    float rms_eps = 1.0e-6f;
    float scale = 0.0f;  ///< 1/sqrt(qk_nope+qk_rope) * mscale^2 for the shipped model
};

/// Floats the workspace must hold, or 0 when the shape is invalid.
long long mla_workspace_floats(const MlaShape& shape);

/// Row-major weights, all without biases (attention_bias is false):
///   q_a_weight [q_lora][n_embd]           q_a_norm [q_lora]
///   q_b_weight [n_head*(qk_nope+qk_rope)][q_lora]
///   kv_a_weight [kv_lora+qk_rope][n_embd] kv_a_norm [kv_lora]
///   kv_b_weight [n_head*(qk_nope+v_head)][kv_lora]
///   o_weight [n_embd][n_head*v_head]
/// `x` [n_tok][n_embd], `cos`/`sin` [n_tok][qk_rope/2], `out` [n_tok][n_embd].
bool mla_attention(const float* x, const float* cos, const float* sin, const float* q_a_weight, const float* q_a_norm,
                   const float* q_b_weight, const float* kv_a_weight, const float* kv_a_norm, const float* kv_b_weight,
                   const float* o_weight, const MlaShape& shape, float* out, float* workspace);

}  // namespace strata::xing4_0
