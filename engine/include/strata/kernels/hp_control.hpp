// Qwen4 Lite inference controls. No changes to serialized tensors.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace strata::kernels {
#if defined(__CUDACC__)
#define STRATA_HP_HD __host__ __device__
#else
#define STRATA_HP_HD
#endif

// Soft-clamp thresholds for 4-stream Hyper-Connections residual guard.
// Values with |x| <= kHpSoftClampThreshold remain bit-identical to hp_mix_four.
// Values above kHpSoftClampThreshold smoothly saturate strictly below FP16 max (65504).
constexpr float kHpSoftClampThreshold = 32768.0f;
constexpr float kHpSoftClampLimit     = 60000.0f;
constexpr double kHpLaneL2Limit       = 120000.0;

// D = (255/256) I + (1/256) J/4. Compute the common sum before any write.
// Binary64 intermediates avoid spurious overflow for finite binary32 streams.
STRATA_HP_HD inline void hp_mix_four(float (&x)[4]) {
    const double sum = (double(x[0]) + x[1]) + (double(x[2]) + x[3]);
    for (int i = 0; i < 4; ++i)
        x[i] = float((1020.0 * double(x[i]) + sum) / 1024.0);
}

STRATA_HP_HD inline bool hp_is_finite_f(float v) {
#if defined(__CUDA_ARCH__)
    return ::isfinite(v) != 0;
#else
    return std::isfinite(v);
#endif
}

STRATA_HP_HD inline bool hp_is_nan_f(float v) {
#if defined(__CUDA_ARCH__)
    return ::isnan(v) != 0;
#else
    return std::isnan(v);
#endif
}

STRATA_HP_HD inline float hp_soft_clamp_f(float v, uint32_t* clamp_hits, uint32_t* nonfinite_hits) {
    if (!hp_is_finite_f(v)) {
        if (nonfinite_hits) ++(*nonfinite_hits);
        if (hp_is_nan_f(v)) return 0.0f;
        return v > 0.0f ? kHpSoftClampLimit : -kHpSoftClampLimit;
    }
    const float av = v < 0.0f ? -v : v;
    if (av <= kHpSoftClampThreshold) return v;
    if (clamp_hits) ++(*clamp_hits);
    const double span = double(kHpSoftClampLimit) - double(kHpSoftClampThreshold);
    const double excess = (double(av) - double(kHpSoftClampThreshold)) / span;
#if defined(__CUDA_ARCH__)
    const double mag = double(kHpSoftClampThreshold) + span * ::tanh(excess);
    return ::copysignf(float(mag), v);
#else
    const double mag = double(kHpSoftClampThreshold) + span * std::tanh(excess);
    return std::copysign(float(mag), v);
#endif
}

// Guarded 4-stream HC doubly-stochastic mix with non-finite sanitization,
// C^1 smooth soft-clamp before FP16 saturation, and 4-lane L2 norm cap.
// For finite inputs whose mixed outputs satisfy |y_i| <= 32768 and mix_num == 1,
// the result is bit-identical to hp_mix_four().
STRATA_HP_HD inline void hp_mix_four_guarded(float (&x)[4], int mix_num = 1,
                                             uint32_t* clamp_hits = nullptr,
                                             uint32_t* nonfinite_hits = nullptr) {
    for (int i = 0; i < 4; ++i) {
        if (!hp_is_finite_f(x[i])) {
            if (nonfinite_hits) ++(*nonfinite_hits);
            x[i] = hp_is_nan_f(x[i]) ? 0.0f : (x[i] > 0.0f ? kHpSoftClampLimit : -kHpSoftClampLimit);
        }
    }
    const int m = (mix_num < 1) ? 1 : (mix_num > 256 ? 256 : mix_num);
    const double sum = (double(x[0]) + x[1]) + (double(x[2]) + x[3]);
    const double diag = 1024.0 - 4.0 * double(m);
    const double off  = double(m);
    double l2 = 0.0;
    for (int i = 0; i < 4; ++i) {
        const float y = float((diag * double(x[i]) + off * sum) / 1024.0);
        const float g = hp_soft_clamp_f(y, clamp_hits, nonfinite_hits);
        x[i] = g;
        l2 += double(g) * double(g);
    }
    if (l2 > kHpLaneL2Limit * kHpLaneL2Limit) {
#if defined(__CUDA_ARCH__)
        const double scale = kHpLaneL2Limit / ::sqrt(l2);
#else
        const double scale = kHpLaneL2Limit / std::sqrt(l2);
#endif
        if (clamp_hits) ++(*clamp_hits);
        for (int i = 0; i < 4; ++i) x[i] = float(double(x[i]) * scale);
    }
}

STRATA_HP_HD inline int hp_old_page(int id, int n_kv, int full_pages, int page_size) {
    if (id < 0 || id >= n_kv || page_size <= 0) return -1;
    const int b = id / page_size;
    return b < full_pages ? b : -1;
}

inline bool hp_legacy_width_fits(int64_t cap, int max_blocks) {
    return cap > 0 && cap <= int64_t(max_blocks) * 4;
}

// qsa_buffers_init carves both regions from the same device allocation.
// Only borrow the second half if it immediately follows the first.
inline uint64_t hp_gather_workspace(const void* k, const void* v, uint64_t bytes) {
    const auto a = reinterpret_cast<uintptr_t>(k), b = reinterpret_cast<uintptr_t>(v);
    return k && b > a && b - a == bytes ? 2 * bytes : (k ? bytes : 0);
}
#undef STRATA_HP_HD

inline bool hp_gdn_strict_fp32_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_GDN_STRICT_FP32");
        return !v || !*v || v[0] != '0';
    }();
    return enabled;
}

// Read once, before CUDA graph capture. On by default; an explicit 0 turns it off.
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
#define STRATA_HP_Q4_CUDA 1
inline bool hp_selected_pages() {
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_HP_LIGHTCONE");
        return !v || !*v || v[0] == '1';
    }();
    return enabled;
}
inline bool hp_residual_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_HP_RESIDUAL");
        // On by default (owner decision 2026-12-19): only an explicit value other than "1" turns it off.
        return !v || (v[0] == '1' && !v[1]);
    }();
    return enabled;
}
inline bool hp_residual_guard_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_HP_RESIDUAL_GUARD");
        return !v || !*v || v[0] != '0';
    }();
    return enabled;
}
inline int hp_residual_mix_num() {
    static const int val = [] {
        const char* v = std::getenv("STRATA_HP_RESIDUAL_MIX_NUM");
        if (!v || !*v) return 1;
        const int parsed = std::atoi(v);
        return parsed < 1 ? 1 : (parsed > 256 ? 256 : parsed);
    }();
    return val;
}
struct QsaAttnPools;
struct KvHostPools;
struct QsaShapes;
void hp_stage_boundary(const QsaAttnPools&, const KvHostPools&, int fmt,
                       int64_t prefix, const QsaShapes&, void* stream);
void hp_stage_selected(const QsaAttnPools&, const KvHostPools&, int fmt,
                       int64_t prefix, const QsaShapes&, const int32_t* ids, const int32_t* steps,
                       int64_t rows, int64_t cap, float* scratch, int64_t scratch_words, void* stream);
void hp_residual_mix(float* residual, int64_t dim, int64_t streams, int64_t tokens, void* stream);
#endif
}  // namespace strata::kernels
