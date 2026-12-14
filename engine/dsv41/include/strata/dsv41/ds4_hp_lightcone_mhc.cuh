#pragma once
/**
 * Hakua mHC (4-stream residual anti-divergence guard) and Light-Cone v2.3
 * (causal-cone sparse indexer pruning + consecutive fail-open auto-reset)
 * ported to the DeepSeek-V4.1-Flash (dsv41 / GSQ-RCO) CUDA engine.
 *
 * Opt-in environment controls (zero overhead & bit-identical when disabled):
 *   STRATA_HP_RESIDUAL=1          Enable mHC 4-stream soft-clamp + L2 norm cap + non-finite guard
 *   STRATA_HP_RESIDUAL_MIX_NUM=N  Cross-lane doubly-stochastic shrinkage numerator (0..256, default 1)
 *   STRATA_HP_LIGHTCONE=1         Enable Light-Cone v2.3 causal-cone indexer guard + fail-open reset
 */

#include <cmath>
#include <cstdint>
#include <cstdlib>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define DS4_HP_HD __host__ __device__ __forceinline__
#else
#define DS4_HP_HD inline
#endif

namespace strata::dsv41::hp {

constexpr float kSoftKnee = 32768.0f;
constexpr float kSoftHeadroom = 27232.0f;  // 32768 + 27232 = 60000 < FP16 max (65504)
constexpr float kSoftCap = 60000.0f;
constexpr float kFourLaneNormCap = 120000.0f;
constexpr int kFailOpenResetThreshold = 2;

inline bool env_flag_on(const char* name) {
    const char* v = std::getenv(name);
    if (!v || !*v) return false;
    return v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y';
}

inline bool hp_residual_enabled() {
    static const bool enabled = env_flag_on("STRATA_HP_RESIDUAL");
    return enabled;
}

inline int hp_residual_mix_num() {
    static const int num = []() {
        const char* v = std::getenv("STRATA_HP_RESIDUAL_MIX_NUM");
        if (!v || !*v) return 1;
        int n = std::atoi(v);
        if (n < 0) n = 0;
        if (n > 256) n = 256;
        return n;
    }();
    return num;
}

inline bool hp_lightcone_enabled() {
    static const bool enabled = env_flag_on("STRATA_HP_LIGHTCONE");
    return enabled;
}

/**
 * C^1 smooth soft-clamp + non-finite sanitizer.
 * Bit-identical to identity for all finite |x| <= 32768.0f.
 * Maps NaN -> 0, +/-Inf -> +/-60000, and |x| > 32768 smoothly into (32768, 60000).
 */
DS4_HP_HD float sanitize_soft_clamp(float x) {
    if (isnan(x)) return 0.0f;
    if (isinf(x)) return x > 0.0f ? kSoftCap : -kSoftCap;
    const float ax = fabsf(x);
    if (ax <= kSoftKnee) return x;
    const float excess = ax - kSoftKnee;
    const float clamped = kSoftKnee + kSoftHeadroom * (excess / (excess + kSoftHeadroom));
    return x > 0.0f ? clamped : -clamped;
}

/**
 * 4-stream mHC guarded doubly-stochastic residual update.
 * Preserves normal-range parity when mix_num == 0 and |x_i| <= 32768,
 * applies non-expansive doubly-stochastic shrinkage when mix_num > 0,
 * and caps the 4-lane L2 norm at <= 120000.
 */
DS4_HP_HD void mhc_guard_4(float& x0, float& x1, float& x2, float& x3, int mix_num) {
    float a0 = sanitize_soft_clamp(x0);
    float a1 = sanitize_soft_clamp(x1);
    float a2 = sanitize_soft_clamp(x2);
    float a3 = sanitize_soft_clamp(x3);

    if (mix_num > 0) {
        // Doubly-stochastic convex mix toward 4-stream mean: alpha = mix_num / 1024
        const float alpha = (float) mix_num * (1.0f / 1024.0f);
        const float keep = 1.0f - alpha;
        const float mean = 0.25f * (a0 + a1 + a2 + a3);
        a0 = keep * a0 + alpha * mean;
        a1 = keep * a1 + alpha * mean;
        a2 = keep * a2 + alpha * mean;
        a3 = keep * a3 + alpha * mean;
    }

    const float sq = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
    const float max_sq = kFourLaneNormCap * kFourLaneNormCap;
    if (sq > max_sq && isfinite(sq)) {
        const float scale = kFourLaneNormCap * rsqrtf(sq);
        a0 *= scale;
        a1 *= scale;
        a2 *= scale;
        a3 *= scale;
    }

    x0 = a0;
    x1 = a1;
    x2 = a2;
    x3 = a3;
}

/**
 * Light-Cone v2.3 indexer score guard: ensures non-finite query/key products
 * cannot poison ord_key() radix/bitonic top-K selection.
 */
DS4_HP_HD float lightcone_score_guard(float score) {
    if (!isfinite(score)) return -INFINITY;
    return score;
}

/**
 * Light-Cone v2.3 causal-cone upper bound and consecutive fail-open auto-reset state.
 * Exact Cauchy-Schwarz bound:
 *   score(q_t, k) <= prev_score + ||q_t - q_{t-1}||_2 * ||k||_2
 * Guarantees zero false negatives whenever prev_score + cone_radius < tau.
 */
struct LightConeState {
    int has_prev_q = 0;
    int failopen_streak = 0;
    int failopen_resets = 0;
};

DS4_HP_HD bool lightcone_can_prune(float prev_score, float dq_norm, float k_norm, float tau) {
    if (!isfinite(prev_score) || !isfinite(dq_norm) || !isfinite(k_norm) || !isfinite(tau)) {
        return false;
    }
    const float upper_bound = prev_score + dq_norm * k_norm;
    return upper_bound < tau;
}

DS4_HP_HD void lightcone_step_guard(LightConeState& st, bool query_finite, bool full_failopen) {
    if (!query_finite) {
        st.has_prev_q = 0;
        st.failopen_streak = 0;
        st.failopen_resets += 1;
        return;
    }
    if (full_failopen) {
        st.failopen_streak += 1;
        if (st.failopen_streak >= kFailOpenResetThreshold) {
            st.has_prev_q = 0;
            st.failopen_streak = 0;
            st.failopen_resets += 1;
        }
    } else {
        st.failopen_streak = 0;
        st.has_prev_q = 1;
    }
}

}  // namespace strata::dsv41::hp
