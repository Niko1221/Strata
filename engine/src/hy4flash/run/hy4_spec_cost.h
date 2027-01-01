// SPDX-License-Identifier: MIT
// hy4_spec_cost.h - Pure host-testable adaptive cost-model & stale-decay helpers for Hy4.1-Flash Spec controller.
#pragma once

#include <algorithm>

namespace hy4 {

inline double spec_dm_scale(int m) {
    static constexpr double DM[8] = {16.0, 26.5, 35.6, 43.9, 51.4, 58.2, 64.8, 70.8};
    return (5.1 + 0.127 * DM[std::max(1, std::min(m, 8)) - 1]) / 7.13;
}

inline constexpr int spec_backoff_next_p(int p) {
    return (p < 8 ? 16 : (p * 2 > 256 ? 256 : p * 2));
}

// Estimate verify latency (ms) for window size `m` (2..8), decaying stale spikes across total (spec + plain) steps.
// Never anchors `m` to itself (`k != m`) or to a stale cross-bucket sample, preventing permanent K'=0 self-lockout.
inline double spec_tver_estimate(int m, double tp, const double tv[9], const long tv_step[9],
                                 long total_steps, bool hyb) {
    const double base_tp = tp > 0.0 ? tp : 30.0;
    if (m < 2 || m > 8) return base_tp * spec_dm_scale(m);
    const long stale_age = hyb ? 6 : 12;
    int ref_m = 0;
    long best_st = -1;
    for (int k = 2; k <= 8; ++k) {
        if (k == m || tv[k] <= 0.0) continue;
        if (total_steps - tv_step[k] <= stale_age && tv_step[k] > best_st) {
            best_st = tv_step[k];
            ref_m = k;
        }
    }
    const double est = (ref_m > 0) ? (tv[ref_m] * spec_dm_scale(m) / spec_dm_scale(ref_m))
                                   : (base_tp * spec_dm_scale(m));
    if (tv[m] <= 0.0) return est;
    const long age = std::max(0L, total_steps - tv_step[m]);
    if (age > stale_age && tv[m] > est * 1.15) {
        const double w = std::min(0.92, (double)(age - stale_age) / (hyb ? 12.0 : 24.0));
        return tv[m] * (1.0 - w) + est * w;
    }
    return tv[m];
}

// Record a non-graph-capture verify measurement into tv[T], clamping one-time cold first-sample I/O bursts
// (e.g. initial Engram NVMe page faults when tv_cnt[T] == 0) while allowing sustained latency shifts to converge.
inline void spec_record_tver(int T, double tver_ms, double tp, long total_steps, long spec_iters,
                             double tv[9], long tv_step[9], int tv_cnt[9]) {
    if (T < 2 || T > 8) return;
    double sample = tver_ms;
    if (tv_cnt[T] == 0 && tp > 0.0) {
        sample = std::min(sample, tp * spec_dm_scale(T) * 2.5);
    }
    if (tv[T] > sample && total_steps - tv_step[T] > 12) {
        tv[T] = sample;
    }
    const double alpha = (tv_cnt[T] < 4 || spec_iters < 16) ? 0.5 : 0.3;
    tv[T] = tv[T] > 0.0 ? (1.0 - alpha) * tv[T] + alpha * sample : sample;
    tv_step[T] = total_steps;
    ++tv_cnt[T];
}

inline int spec_choose_m_cost(int tree_M, const float* node_reach, double tp,
                              const double tv[9], const long tv_step[9], long total_steps, bool hyb) {
    const double tpl = tp > 0.0 ? tp : 46.0;
    int best_m = 1;
    double bt = 1.0 / tpl, E = 0.0;
    const int max_m = std::min(tree_M, 8);
    for (int m = 2; m <= max_m; ++m) {
        E += (double)node_reach[m - 1];
        const double thr = (1.0 + E) / spec_tver_estimate(m, tp, tv, tv_step, total_steps, hyb);
        if (thr > bt) {
            bt = thr;
            best_m = m;
        }
    }
    return best_m;
}

// Per-request --serve transition: preserve escalated backoff (P up to 256 and active plain_left) across same-tier
// requests so persistently slow verify (e.g. cold SSD-spilled experts) stays backed off across turns, while resetting
// tv[] and backoff state whenever the request switches between host-mapped PCIe KV and resident VRAM KV.
inline bool spec_begin_request_state(bool kv_tier_is_host, int& last_kv_host,
                                     double tv[9], long tv_step[9], int tv_cnt[9],
                                     int& P, int& plain_left, int& zero_k_streak, bool& probing) {
    const int kh = kv_tier_is_host ? 1 : 0;
    const bool tier_changed = (last_kv_host >= 0 && last_kv_host != kh);
    last_kv_host = kh;
    if (tier_changed) {
        for (int m = 2; m <= 8; ++m) {
            tv[m] = 0.0;
            tv_step[m] = 0;
            tv_cnt[m] = 0;
        }
        probing = false;
        zero_k_streak = 0;
        P = 8;
        plain_left = 2;
    }
    return tier_changed;
}

}  // namespace hy4
