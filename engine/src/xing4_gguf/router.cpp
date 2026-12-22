// src/xing4_gguf/router.cpp - host reference for Xing4.0's top-4 sigmoid router.
#include "strata/xing4_gguf/router.hpp"

#include <cmath>

namespace strata::xing4_0 {

bool router_topk_sigmoid_supported(int n_expert, int k) {
    return k >= 1 && k <= kRouterMaxTopK && n_expert >= k && n_expert <= 4096;
}

bool router_topk_sigmoid(const float* logits, const float* bias, int n_expert, int k, int n_tok, float scale,
                         int32_t* ids, float* weights) {
    if (logits == nullptr || ids == nullptr || weights == nullptr || n_tok <= 0 ||
        !router_topk_sigmoid_supported(n_expert, k))
        return false;

    for (int t = 0; t < n_tok; ++t) {
        const float* row = logits + (long long) t * n_expert;
        float* prob = weights + (long long) t * k;  // reused below for the selected probabilities
        int chosen[kRouterMaxTopK];

        // Selection: k passes, each taking the best not-yet-taken expert.  This is the kernel's order too:
        // best first, an exact tie at the lower index.
        for (int r = 0; r < k; ++r) {
            int best = -1;
            float best_rank = 0.0f;
            float best_prob = 0.0f;
            for (int e = 0; e < n_expert; ++e) {
                bool used = false;
                for (int q = 0; q < r; ++q) used = used || chosen[q] == e;
                if (used) continue;
                const float p = 1.0f / (1.0f + std::exp(-row[e]));
                const float rank = p + (bias != nullptr ? bias[e] : 0.0f);
                if (best < 0 || rank > best_rank) {
                    best = e;
                    best_rank = rank;
                    best_prob = p;
                }
            }
            chosen[r] = best;
            prob[r] = best_prob;
        }
        float sum = 0.0f;
        for (int r = 0; r < k; ++r) sum += prob[r];
        const float denom = std::fmax(sum, 6.103515625e-5f);  // engine's floor (2^-14); HF uses +0, equivalent in range
        const float s = scale != 0.0f ? scale : 1.0f;
        for (int r = 0; r < k; ++r) {
            ids[(long long) t * k + r] = chosen[r];
            weights[(long long) t * k + r] = prob[r] / denom * s;
        }
    }
    return true;
}

}  // namespace strata::xing4_0
