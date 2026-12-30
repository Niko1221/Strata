#pragma once
// Cleanroom CUDA/HIP device kernels for Opt-In MoE Expert Masking, Router Profiling, and SCORE (SSCR).
// Zero overhead when inactive (nullptr mask / nullptr stats -> immediate no-op, 0-ULP stock path).
// Compiles with 0 warnings and 0 B spills across sm_86, sm_89, and sm_120.

#include "strata/hy4flash_gguf/expert_stats.hpp"

#include <cstdint>

namespace strata::hy4_flash::own {

/// Apply per-layer expert mask to router logits IN PLACE BEFORE softmax/sigmoid and BEFORE top-k.
/// Sets `logits[t * n_expert + e] = -INFINITY` wherever `mask_layer[e] == 0`, leaving active lanes
/// bit-for-bit untouched. Supports T = 1..4096+ (decode, verify W=1..8, prefill) with 0 B spills.
/// Zero-cost no-op when `mask_layer == nullptr`.
void apply_expert_mask_logits(float* logits, const std::uint8_t* mask_layer,
                              int n_expert, int n_tok, void* stream);

/// Apply per-layer expert mask to router selection bias (`dst_bias[e] = mask_layer[e] ? src_e : -INFINITY`).
/// Allows unmodified stock `own::router_sigmoid` to guarantee 0 masked hits even with positive bias
/// or saturated negative logits. Zero-cost no-op when `mask_layer == nullptr`.
void apply_expert_mask_bias(const float* src_bias, float* dst_bias,
                            const std::uint8_t* mask_layer, int n_expert, void* stream);

/// Fused mask-aware Hy4.1-Flash sigmoid + selection-bias top-16 router.
/// - When `mask_layer == nullptr`: runs the exact 0-ULP stock algorithm (delegating to stock path).
/// - When `mask_layer != nullptr`: masks out disabled experts (`prob = 0`, `rank = -INFINITY`)
///   BEFORE sigmoid evaluation and BEFORE top-16 selection, guaranteeing 0 masked hits,
///   clean renormalization of remaining top-16 weights to `scale` (or `1.0`), and 0 tie-break artifacts.
void router_sigmoid_masked(const float* logits, const float* bias, const std::uint8_t* mask_layer,
                           std::int32_t* ids, float* weights, int n_expert, int k,
                           int n_tok, float scale, void* stream);

/// Opt-in GPU atomic accumulator for MoE routing statistics `(count, top1, sum_w, max_w)`.
/// Caller supplies `d_phase_slots` pointing to either the Prefill or Decode device array of
/// `n_layers * n_experts` `ExpertStatSlot` entries; records into layer `layer`.
/// Normalizes weights by `inv_scale = (routed_scale != 0 ? 1/routed_scale : 1)` so `mean_sum_w == 1.0`.
/// Zero-cost no-op when `d_phase_slots == nullptr`.
void record_expert_stats(const std::int32_t* ids, const float* weights,
                         ExpertStatSlot* d_phase_slots, int layer,
                         int n_expert, int top_k, int n_tok,
                         float routed_scale, void* stream);

/// Fast GPU exact Top-32 log-softmax + target log-probability kernel for `SCORE` (`SSCR` v1).
/// - `logits`: `[n_tok, vocab_size]` FP32
/// - `target_ids`: `[n_tok]` int32 (optional; if non-null, writes `target_logp_out[t]`)
/// - `top32_ids_out`: `[n_tok, 32]` int32 (sorted descending by logprob, ties -> lower token ID)
/// - `top32_logp_out`: `[n_tok, 32]` FP32
void score_top32_logprobs(const float* logits, const std::int32_t* target_ids,
                          float* target_logp_out, std::int32_t* top32_ids_out,
                          float* top32_logp_out, int vocab_size, int n_tok, void* stream);

}  // namespace strata::hy4_flash::own
