// Watch Your Norms: token-wise Top-K mass calibration contract.
// This header is deliberately host/device agnostic and dependency-free so the
// exact contract can be tested without a GPU. Runtime integration is opt-in.
#pragma once

#include <cmath>
#include <cstdint>

namespace strata::core::watch_your_norms {

inline constexpr float kNormFloor = 6.103515625e-5f; // 2^-14, matching the existing MoE router clamp.

enum class Mode : uint8_t { None = 0, TopKMass = 1 };

struct Config {
    Mode mode = Mode::None; // Default-off: existing routing is unchanged.
    int32_t k_train = 0;    // Read from immutable model metadata, never from runtime overrides.
    int32_t r = 0;          // Number of routed experts evaluated for this token.
};

inline constexpr bool valid(const Config& c, int32_t n_expert) {
    return c.mode == Mode::None ||
           (c.mode == Mode::TopKMass && n_expert > 0 && c.k_train > 0 &&
            c.k_train <= n_expert && c.r > 0 && c.r <= n_expert);
}

// p_top_k_train is the sum of the probabilities of the original model's
// top-k_train experts, before any runtime-r truncation. The selected top-r
// probabilities are divided by this mass, NOT by their own sum.
inline float denominator(double p_top_k_train) {
    return static_cast<float>(p_top_k_train < static_cast<double>(kNormFloor)
                                  ? static_cast<double>(kNormFloor)
                                  : p_top_k_train);
}

inline float calibrated_weight(double selected_probability, double p_top_k_train) {
    return static_cast<float>(selected_probability / static_cast<double>(denominator(p_top_k_train)));
}

} // namespace strata::core::watch_your_norms
