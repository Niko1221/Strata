// include/strata/program/batch_df2_policy.hpp - Pure host helpers for opt-in batch DFlash2 policies:
//   - STRATA_BATCH_DF2_BUCKET: downward-only 0-ULP draft-length ladder bucketing for nact >= 3.
//   - STRATA_BATCH_DF2_UNIFORM: uniform window width using rounded-nearest mean across eligible slots.
//   - STRATA_BATCH_DF2_ADAPT: concurrency-adaptive DFlash2 confidence threshold (0.25 / base / 0.37).
// Zero CUDA / OS dependencies so unit tests exercise the exact production helpers directly.
#pragma once

#include <algorithm>
#include <cmath>

namespace strata::program::batch_df2_policy {

/// Opt-in boolean env parser (default OFF: unset, empty, or leading '0' disables).
inline bool env_flag_on(const char* env) noexcept {
    return env != nullptr && env[0] != '\0' && env[0] != '0';
}

/// Concurrency-adaptive DFlash2 confidence threshold (STRATA_BATCH_DF2_ADAPT=1).
/// Low concurrency (nact <= 2): lower floor to 0.25 while windows have spare rows.
/// Mid concurrency (nact 3..6): keep base_conf (default 0.35).
/// High concurrency (nact >= 7): gently raise floor to 0.37 to trim noisy speculative rows.
inline double resolve_adaptive_df2_conf(double base_conf, int nact, bool adapt_on) {
    if (!adapt_on || !std::isfinite(base_conf) || base_conf <= 0.0) return base_conf;
    if (nact <= 2) return std::min(base_conf, 0.25);
    if (nact >= 7) return std::max(base_conf, 0.37);
    return base_conf;
}

/// Downward-only 0-ULP speculative draft-length bucketing (never snaps up).
/// - nact <= 2: exact unbucketed extra.
/// - nact 3..5: snap down to {0, 1, 3, 5, 7}.
/// - nact >= 6: snap down to {0, 2, 4, 6}.
inline int bucket_df2_extra(int extra, int nact) {
    if (extra <= 0) return 0;
    if (nact <= 2) return extra;
    if (nact <= 5) {
        static constexpr int kLadMid[] = {0, 1, 3, 5, 7};
        int best = 0;
        for (int v : kLadMid) {
            if (v <= extra) best = v;
        }
        return best;
    }
    static constexpr int kLadHi[] = {0, 2, 4, 6};
    int best = 0;
    for (int v : kLadHi) {
        if (v <= extra) best = v;
    }
    return best;
}

/// Uniform window width for nact >= 3: harmonizes eligible draft_ready slots onto one ladder width
/// using rounded-nearest mean `(sum + cnt / 2) / cnt`, floored onto {0, 1, 2, 3, 5, 7} (nact 3..5)
/// or {0, 1, 2, 3, 4, 6} (nact >= 6) and clamped to uniform_cap.
inline int uniform_df2_extra_for_window(const int* raw_want, const bool* eligible, int nact, int uniform_cap) {
    if (raw_want == nullptr || eligible == nullptr || nact < 3 || uniform_cap <= 0) return 0;
    int sum = 0;
    int cnt = 0;
    for (int i = 0; i < nact; ++i) {
        if (!eligible[i]) continue;
        sum += std::clamp(raw_want[i], 0, uniform_cap);
        ++cnt;
    }
    if (cnt == 0) return 0;
    const int rnd = (sum + cnt / 2) / cnt;
    int best = 0;
    if (nact <= 5) {
        static constexpr int kUniMid[] = {0, 1, 2, 3, 5, 7};
        for (int v : kUniMid) {
            if (v <= rnd && v <= uniform_cap) best = v;
        }
    } else {
        static constexpr int kUniHi[] = {0, 1, 2, 3, 4, 6};
        for (int v : kUniHi) {
            if (v <= rnd && v <= uniform_cap) best = v;
        }
    }
    return best;
}

/// Apply uniform window width `U` to eligible slots whose room and slot budget support `U`.
/// Tighter slots fall back to `bucket_df2_extra(min(out_extra[i], max(0, lim)), nact)`.
inline int harmonize_uniform_window_extra(const int* raw_want, const bool* eligible, const int* room_cap,
                                          const int* max_slot, int nact, int uniform_cap, int* out_extra) {
    const int u = uniform_df2_extra_for_window(raw_want, eligible, nact, uniform_cap);
    if (eligible == nullptr || room_cap == nullptr || max_slot == nullptr || out_extra == nullptr) return u;
    for (int i = 0; i < nact; ++i) {
        if (!eligible[i]) continue;
        const int lim = std::min(room_cap[i], max_slot[i]);
        if (lim >= u) {
            out_extra[i] = u;
        } else {
            out_extra[i] = bucket_df2_extra(std::min(out_extra[i], std::max(0, lim)), nact);
        }
    }
    return u;
}

}  // namespace strata::program::batch_df2_policy
