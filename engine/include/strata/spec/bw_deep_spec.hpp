// include/strata/spec/bw_deep_spec.hpp - Renewal-reward adaptive deep speculation controller (K = 4..16, T = 5..17).
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Selects optimal verify window width T in [1..17] (up to 16 drafts from chained DFlash2 + SuffixDrafter LOOK)
// by maximizing expected renewal-reward rate E[accepted(k)] / (verify_ms(k+1) + draft_ms) from live measured
// per-T verify latencies and online calibrated acceptance rates. Automatically ramps up to T=13..17 on
// high-acceptance structured/code/editing prompts and backs off to T=5..8 on low-acceptance prose (zero regression).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace strata::spec {

struct BwDeepSpec {
    static constexpr int kMaxT = 17;
    static constexpr int kMaxK = kMaxT - 1;

    // Live EMA verify window latencies (ms) per T in [1..17]
    double cw[kMaxT + 1] = {};
    bool seen[kMaxT + 1] = {};
    double draft_ms = 0.45;
    double b2_ms = 0.35;
    // Online calibration factor mapping drafter probability to realized acceptance (EMA, starts neutral = 1.0)
    double cal_b1 = 1.0;
    double cal_b2 = 0.92;
    double cal_look = 0.94;
    double acc_ema = 0.65;
    int64_t rounds = 0;

    BwDeepSpec() { reset_costs(3.55); }

    void reset_costs(double t1_ms) {
        for (int t = 1; t <= kMaxT; ++t) {
            // Blackwell sm_120 prior: ~4.8% marginal latency per extra verify row in single-graph TC mode
            cw[t] = t1_ms * (1.0 + 0.048 * (double) (t - 1));
            seen[t] = false;
        }
        cw[1] = t1_ms;
    }

    static bool enabled_env() {
        static const bool on = [] {
            const char* v = std::getenv("STRATA_BW_DEEP_SPEC");
            return !(v != nullptr && v[0] == '0');
        }();
        return on;
    }

    double cost_of(int t) const {
        t = std::clamp(t, 1, kMaxT);
        if (seen[t]) return cw[t];
        // Interpolate from nearest observed T using measured slope (or prior)
        int lo = t - 1, hi = t + 1;
        while (lo >= 1 && !seen[lo]) --lo;
        while (hi <= kMaxT && !seen[hi]) ++hi;
        if (lo >= 1 && hi <= kMaxT) {
            const double f = (double) (t - lo) / (double) (hi - lo);
            return cw[lo] + f * (cw[hi] - cw[lo]);
        }
        if (lo >= 1) return cw[lo] + (cw[1] * 0.048) * (double) (t - lo);
        if (hi <= kMaxT) return std::max(0.5, cw[hi] - (cw[1] * 0.048) * (double) (hi - t));
        return cw[t];
    }

    void observe_verify(int t, double ms) {
        if (t < 1 || t > kMaxT || ms <= 0.05 || ms > 500.0) return;
        if (!seen[t]) {
            cw[t] = ms;
            seen[t] = true;
            if (t == 1) {
                for (int i = 2; i <= kMaxT; ++i)
                    if (!seen[i]) cw[i] = ms * (1.0 + 0.048 * (double) (i - 1));
            }
        } else {
            cw[t] = 0.85 * cw[t] + 0.15 * ms;
        }
    }

    void observe_draft(double b1_ms_meas, double b2_ms_meas = 0.0) {
        if (b1_ms_meas > 0.01 && b1_ms_meas < 50.0) draft_ms = 0.85 * draft_ms + 0.15 * b1_ms_meas;
        if (b2_ms_meas > 0.01 && b2_ms_meas < 50.0) b2_ms = 0.85 * b2_ms + 0.15 * b2_ms_meas;
    }

    void observe_outcome(int drafted, int accepted, bool from_look, double pred_sum_b1, int b1_n,
                         double pred_sum_b2 = 0.0, int b2_n = 0) {
        ++rounds;
        if (drafted <= 0) return;
        const double rate = (double) accepted / (double) drafted;
        acc_ema = 0.88 * acc_ema + 0.12 * rate;
        if (from_look) {
            cal_look = std::clamp(0.85 * cal_look + 0.15 * rate, 0.35, 0.99);
            return;
        }
        if (b1_n > 0 && pred_sum_b1 > 0.25) {
            const int acc1 = std::min(accepted, b1_n);
            const double r1 = std::clamp((double) acc1 / pred_sum_b1, 0.50, 1.30);
            cal_b1 = 0.90 * cal_b1 + 0.10 * r1;
        }
        if (b2_n > 0 && accepted >= b1_n && pred_sum_b2 > 0.25) {
            const int acc2 = std::min(accepted - b1_n, b2_n);
            const double r2 = std::clamp((double) acc2 / pred_sum_b2, 0.45, 1.25);
            cal_b2 = 0.88 * cal_b2 + 0.12 * r2;
        }
    }

    /// True when Block 1's survival justifies spending `b2_ms` on a conditional Block-2 overlap draft.
    bool should_chain_block2(const float* p_b1, int n_b1, int max_k) const {
        if (n_b1 < 7 || max_k <= 7) return false;
        double reach = 1.0;
        for (int i = 0; i < n_b1; ++i) {
            const double p = std::clamp((double) p_b1[i] * cal_b1, 0.0, 0.995);
            reach *= p;
        }
        // Expected extra tokens from Block 2 (~4.5 * reach * cal_b2) must easily beat b2_ms + marginal verify latency!
        const double gain_tok = reach * 4.2 * cal_b2;
        const double base_rate = (1.0 + 4.0 * acc_ema) / std::max(0.5, cost_of(8) + draft_ms);
        const double extra_cost = b2_ms + std::max(0.10, cost_of(std::min(kMaxT, 13)) - cost_of(8));
        return reach >= 0.72 && (gain_tok / extra_cost) > base_rate * 1.05;
    }

    /// Pick optimal window size T in [1..max_t] maximizing expected committed tokens / round_ms.
    int choose_t(const float* dprob, int avail_k, int n_b1, int n_b2, int max_t, double round_draft_ms) const {
        const int cap_t = std::min(max_t, std::min(kMaxT, avail_k + 1));
        if (cap_t <= 1) return 1;
        double best_rate = 1.0 / std::max(0.25, cost_of(1) + round_draft_ms * 0.25);
        int best_t = 1;
        double surv = 1.0;
        double exp_tok = 1.0;
        for (int k = 1; k < cap_t; ++k) {
            const double cal = (k <= n_b1) ? cal_b1 : ((k <= n_b1 + n_b2) ? cal_b2 : cal_look);
            const double pk = std::clamp((double) dprob[k - 1] * cal, 0.0, 0.995);
            surv *= pk;
            exp_tok += surv;
            const double c_t = cost_of(k + 1) + round_draft_ms;
            const double rate = exp_tok / std::max(0.25, c_t);
            if (rate > best_rate) {
                best_rate = rate;
                best_t = k + 1;
            }
        }
        // Snap wide T >= 10 to compact CUDA Graph buckets {11, 13, 15, 17} so graphs stay warm with zero capture thrash.
        if (best_t >= 10) {
            int snapped = (best_t % 2 == 0) ? (best_t + 1) : best_t;
            if (snapped > cap_t) snapped = cap_t;
            best_t = snapped;
        }
        return best_t;
    }
};

}  // namespace strata::spec
