// The MiniCPM5 MoE router on the host: the reference semantics the engine path must match (and a small CPU fallback
// for the first native MiniCPM5 build).  From llama.cpp's build_moe_ffn with the SIGMOID gating function:
//
//   p_e        = sigmoid(logit_e)
//   selection  = p_e + bias_e                     (bias is ffn_exp_probs_b; absent = 0)
//   top-k      = the largest selection values, lower expert index on an exact float tie
//   weight_e   = p_e for the selected experts (the UNBIASED p, never p + bias)
//   norm_w     = weights / max(sum, 2^-14)
//   then       = weights * scale                 (scale 0 and 1 both mean no scaling)
//
// MiniCPM5 uses 160 experts, top-16, norm_w = true and scale = 3.66.  This header is CPU-only and does no allocation
// in the engine loop; the caller provides the ids and weights.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace strata::core {

/// One call fills ids [n_tokens * top_k] (best first) and weights [n_tokens * top_k].
/// False on a null buffer or a shape the router cannot take; the caller decides whether that is fatal.
inline bool minicpm5_router(const float* logits, const float* bias, int n_tokens, int n_expert, int top_k, float scale,
                            bool normalize, int32_t* ids, float* weights) {
    if (logits == nullptr || ids == nullptr || weights == nullptr || n_tokens <= 0 || n_expert <= 0 || top_k <= 0 ||
        top_k > n_expert)
        return false;
    std::vector<float> p((size_t) n_expert);
    std::vector<unsigned char> used((size_t) n_expert);
    for (int t = 0; t < n_tokens; ++t) {
        const float* row = logits + (size_t) t * n_expert;
        for (int e = 0; e < n_expert; ++e) p[(size_t) e] = 1.0f / (1.0f + std::exp(-row[e]));
        std::fill(used.begin(), used.end(), 0);
        for (int r = 0; r < top_k; ++r) {
            float best_score = -std::numeric_limits<float>::infinity();
            int best = -1;
            for (int e = 0; e < n_expert; ++e) {
                if (used[(size_t) e]) continue;
                const float score = p[(size_t) e] + (bias ? bias[e] : 0.0f);
                // strict > keeps the lower index on an exact tie (the ascending walk already has it first)
                if (best < 0 || score > best_score) {
                    best_score = score;
                    best = e;
                }
            }
            if (best < 0) return false;
            used[(size_t) best] = 1;
            ids[(size_t) t * top_k + r] = best;
        }
        float sum = 0.0f;
        for (int r = 0; r < top_k; ++r) {
            const int id = ids[(size_t) t * top_k + r];
            if (id < 0 || id >= n_expert) return false;
            const float value = p[(size_t) id];
            weights[(size_t) t * top_k + r] = value;
            sum += value;
        }
        if (normalize) {
            const float denom = std::max(sum, 6.103515625e-5f);
            for (int r = 0; r < top_k; ++r) weights[(size_t) t * top_k + r] /= denom;
        }
        if (scale != 0.0f && scale != 1.0f)
            for (int r = 0; r < top_k; ++r) weights[(size_t) t * top_k + r] *= scale;
    }
    return true;
}

}  // namespace strata::core
