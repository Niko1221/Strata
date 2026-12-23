// SPDX-License-Identifier: MIT
// include/strata/spec/speculative_controller.hpp - Pure C++17 renewal-reward speculative controller.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Strict C++17 portable header: zero GPU headers, zero virtual dispatch, zero getenv/setenv,
// zero mutable global or thread_local state.
// Consolidates DF2/shadow/copy skipping, EV-based Block-2 chaining (without hard reach walls),
// and TC-aligned verify window selection {1..8, 12, 16, 24, 32} (avoiding unaligned T=17 cliffs).
#pragma once

#pragma push_macro("DeviceCapabilities")
#undef DeviceCapabilities
#pragma push_macro("min")
#pragma push_macro("max")
#undef min
#undef max

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace strata::spec {

inline constexpr std::array<int, 12> kTcAlignedWidthBuckets = {
    1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32
};

inline constexpr bool is_tc_aligned_width_bucket(int t) noexcept {
    for (int b : kTcAlignedWidthBuckets) {
        if (b == t) return true;
    }
    return false;
}

struct SpecControllerConfig {
    int max_window_t = 16;
    int df2_skip_min = 0;
    int shadow_skip_min = 0;
    bool bw_chain_enabled = false;
    bool chain_block3_enabled = false;
    bool snap_wide_buckets = true;
    bool draft_copy_enabled = false;
    double min_block2_ev_gain = 1.02;
    double min_block3_ev_gain = 1.02;
    double default_t1_ms = 3.55;
    double default_draft_ms = 0.45;
    double default_b2_ms = 0.35;
    double default_b3_ms = 0.35;
    double draft_conf = 0.0;
};

struct DraftContext {
    bool df2_active = false;
    bool copy_supplied = false;
    int lookup_k = 0;
    int lookup_match = 0;
    int lookup_source = 0; // 0=none, 1=raw, 2=copy, 3=json_shadow, 4=diff_shadow
    int b1_count = 0;
    const float* b1_probs = nullptr;
    int max_draft_k = 0;
};

struct DraftPlan {
    bool skip_df2 = false;
    bool chain_block2 = false;
    bool use_draft_copy = false;
    int target_k_cap = 0;
};

struct CandidateSet {
    const float* dprob = nullptr;
    int avail_k = 0;
    int n_b1 = 0;
    int n_b2 = 0;
    int n_b3 = 0;
    int room_t = 0;
    std::uint64_t allowed_mask = 0;
    bool from_lookup = false;
    bool first_window = false;
};

struct WindowDecision {
    int chosen_t = 1;
    int raw_optimal_t = 1;
    double predicted_tok_per_ms = 0.0;
    bool used_bw_ev = false;
};

struct RoundOutcome {
    int chosen_t = 1;
    int drafted = 0;
    int accepted = 0;
    bool from_lookup = false;
    double verify_ms = 0.0;
    double b1_ms = 0.0;
    double b2_ms = 0.0;
    double b3_ms = 0.0;
    double pred_sum_b1 = 0.0;
    int b1_n = 0;
    double pred_sum_b2 = 0.0;
    int b2_n = 0;
};

class SpeculativeController {
public:
    static constexpr int kMaxTrackedT = 32;

    explicit SpeculativeController(SpecControllerConfig cfg = {}) noexcept
        : cfg_(cfg),
          draft_ms_((cfg.default_draft_ms > 0.01) ? cfg.default_draft_ms : 0.45),
          b2_ms_((cfg.default_b2_ms > 0.01) ? cfg.default_b2_ms : 0.35),
          b3_ms_((cfg.default_b3_ms > 0.01) ? cfg.default_b3_ms : ((cfg.default_b2_ms > 0.01) ? cfg.default_b2_ms : 0.35)) {
        if (cfg_.max_window_t < 1) cfg_.max_window_t = 1;
        if (cfg_.max_window_t > kMaxTrackedT) cfg_.max_window_t = kMaxTrackedT;
        reset_costs((cfg.default_t1_ms > 0.05) ? cfg.default_t1_ms : 3.55);
    }

    void reset_costs(double t1_ms) noexcept {
        const double base = (t1_ms > 0.05) ? t1_ms : 3.55;
        for (int t = 1; t <= kMaxTrackedT; ++t) {
            cw_[static_cast<std::size_t>(t)] =
                base * (1.0 + 0.048 * static_cast<double>(t - 1));
            seen_[static_cast<std::size_t>(t)] = false;
            override_cw_[static_cast<std::size_t>(t)] = 0.0;
            has_override_[static_cast<std::size_t>(t)] = false;
        }
        cw_[1] = base;
    }

    void set_cost_override(int t, double ms) noexcept {
        if (t < 1 || t > kMaxTrackedT || !std::isfinite(ms) || ms <= 0.0) return;
        const std::size_t idx = static_cast<std::size_t>(t);
        override_cw_[idx] = ms;
        has_override_[idx] = true;
    }

    void clear_cost_overrides() noexcept {
        has_override_.fill(false);
    }

    double cost_of(int t) const noexcept {
        t = clamp_int(t, 1, kMaxTrackedT);
        const std::size_t idx = static_cast<std::size_t>(t);
        if (has_override_[idx]) return (std::max)(0.25, override_cw_[idx]);
        if (seen_[idx]) return (std::max)(0.25, cw_[idx]);

        int lo = t - 1;
        while (lo >= 1 && !has_sample(lo)) --lo;
        int hi = t + 1;
        while (hi <= kMaxTrackedT && !has_sample(hi)) ++hi;

        if (lo >= 1 && hi <= kMaxTrackedT) {
            const double c_lo = sample_cost(lo);
            const double c_hi = sample_cost(hi);
            const double f = static_cast<double>(t - lo) / static_cast<double>(hi - lo);
            return (std::max)(0.25, c_lo + f * (c_hi - c_lo));
        }
        const double slope = sample_base_t1() * 0.048;
        if (lo >= 1) {
            return (std::max)(0.25, sample_cost(lo) + slope * static_cast<double>(t - lo));
        }
        if (hi <= kMaxTrackedT) {
            return (std::max)(0.25, sample_cost(hi) - slope * static_cast<double>(hi - t));
        }
        return (std::max)(0.25, cw_[idx]);
    }

    DraftPlan plan_draft(const DraftContext& ctx) const noexcept {
        DraftPlan plan{};
        const int cfg_k_cap = (std::max)(0, cfg_.max_window_t - 1);
        const int req_k_cap = (ctx.max_draft_k > 0) ? ctx.max_draft_k : cfg_k_cap;
        plan.target_k_cap = (std::min)(cfg_k_cap, req_k_cap);

        const bool use_copy =
            cfg_.draft_copy_enabled && ctx.lookup_source >= 2 &&
            ctx.lookup_match >= 4 && ctx.lookup_k > 0;
        const bool lookup_skip =
            cfg_.df2_skip_min > 0 && ctx.lookup_k > 0 &&
            ctx.lookup_match >= cfg_.df2_skip_min;
        const bool shadow_skip =
            ctx.lookup_k > 0 &&
            ((cfg_.shadow_skip_min > 0 && ctx.lookup_source >= 3 &&
              ctx.lookup_match >= cfg_.shadow_skip_min) ||
             (cfg_.shadow_skip_min < 0 && ctx.lookup_source == 3 &&
              ctx.lookup_match >= -cfg_.shadow_skip_min));

        plan.use_draft_copy = use_copy;
        plan.skip_df2 = ctx.df2_active && (lookup_skip || shadow_skip || (use_copy && ctx.copy_supplied));

        // EV-based Block-2 gating without any fixed reach wall.
        if (cfg_.bw_chain_enabled && ctx.df2_active && !plan.skip_df2 &&
            ctx.b1_probs != nullptr && ctx.b1_count > 0 &&
            plan.target_k_cap > ctx.b1_count) {
            double reach = 1.0;
            double b1_exp_tok = 1.0;
            for (int i = 0; i < ctx.b1_count; ++i) {
                const double p = clamp_double(static_cast<double>(ctx.b1_probs[i]) * cal_b1_,
                                              0.0, 0.995);
                reach *= p;
                b1_exp_tok += reach;
            }
            const int b1_t = clamp_int(ctx.b1_count + 1, 1, kMaxTrackedT);
            const int b2_t = (std::min)(
                cfg_.max_window_t,
                clamp_int((std::min)(plan.target_k_cap + 1, ctx.b1_count + 7), b1_t, kMaxTrackedT));
            const int avail_slots = b2_t - b1_t;
            if (avail_slots <= 0) return plan;
            const double slot_scale = static_cast<double>(avail_slots) / 6.0;
            const double gain_tok = reach * (std::min)(static_cast<double>(avail_slots), 4.2 * cal_b2_ * slot_scale);
            const double base_rate =
                b1_exp_tok / (std::max)(0.5, cost_of(b1_t) + draft_ms_);
            const double marg_verify_ms = (std::max)(0.05, cost_of(b2_t) - cost_of(b1_t));
            const double extra_cost = (std::max)(0.01, b2_ms_) + marg_verify_ms;
            plan.chain_block2 =
                (gain_tok / extra_cost) > (base_rate * cfg_.min_block2_ev_gain);
        }

        return plan;
    }

    bool should_chain_block3(const float* b1_probs, int b1_count,
                             const float* b2_probs, int b2_count,
                             int avail_k, int max_draft_k) const noexcept {
        if (!cfg_.bw_chain_enabled || !cfg_.chain_block3_enabled ||
            b1_probs == nullptr || b2_probs == nullptr ||
            b1_count <= 0 || b2_count <= 0 || max_draft_k <= avail_k) {
            return false;
        }
        double reach = 1.0;
        double b1_exp_tok = 1.0;
        for (int i = 0; i < b1_count; ++i) {
            reach *= clamp_double(static_cast<double>(b1_probs[i]) * cal_b1_, 0.0, 0.995);
            b1_exp_tok += reach;
        }
        for (int j = 0; j < b2_count; ++j) {
            reach *= clamp_double(static_cast<double>(b2_probs[j]) * cal_b2_, 0.0, 0.995);
        }
        const int b1_t = clamp_int(b1_count + 1, 1, kMaxTrackedT);
        const int b2_t = (std::min)(
            cfg_.max_window_t,
            clamp_int(b1_count + b2_count + 1, b1_t + 1, kMaxTrackedT));
        const int b3_t = (std::min)(
            cfg_.max_window_t,
            clamp_int((std::min)(max_draft_k + 1, b1_count + b2_count + 7), b2_t, kMaxTrackedT));
        const int avail_slots = b3_t - b2_t;
        if (avail_slots <= 0) return false;
        const double slot_scale = static_cast<double>(avail_slots) / 6.0;
        const double gain_tok = reach * (std::min)(static_cast<double>(avail_slots), 4.5 * cal_b2_ * slot_scale);
        const double base_rate =
            b1_exp_tok / (std::max)(0.5, cost_of(b1_t) + draft_ms_);
        const double marg_ms = (std::max)(0.05, cost_of(b3_t) - cost_of(b2_t));
        const double extra_cost = (std::max)(0.01, b3_ms_) + marg_ms;
        return (gain_tok / extra_cost) > (base_rate * cfg_.min_block3_ev_gain);
    }

    bool should_pipeline_block3(const float* b1_probs, int b1_count,
                                int max_draft_k) const noexcept {
        if (!cfg_.bw_chain_enabled || !cfg_.chain_block3_enabled ||
            b1_probs == nullptr || b1_count <= 0 || max_draft_k <= b1_count + 6) {
            return false;
        }
        double reach = 1.0;
        double b1_exp_tok = 1.0;
        for (int i = 0; i < b1_count; ++i) {
            reach *= clamp_double(static_cast<double>(b1_probs[i]) * cal_b1_, 0.0, 0.995);
            b1_exp_tok += reach;
        }
        if (reach < 0.72) return false;
        // Conservative B2 projection assuming high continuation (p ~= 0.98 * cal_b2_) over 6 overlap tokens.
        const double p2_step = clamp_double(0.98 * cal_b2_, 0.0, 0.995);
        double proj_reach = reach;
        for (int j = 0; j < 6; ++j) proj_reach *= p2_step;
        const int b1_t = clamp_int(b1_count + 1, 1, kMaxTrackedT);
        const int b2_t = (std::min)(cfg_.max_window_t, clamp_int(b1_count + 7, b1_t + 1, kMaxTrackedT));
        const int b3_t = (std::min)(cfg_.max_window_t, clamp_int((std::min)(max_draft_k + 1, b1_count + 13), b2_t, kMaxTrackedT));
        const int avail_slots = b3_t - b2_t;
        if (avail_slots <= 0) return false;
        const double slot_scale = static_cast<double>(avail_slots) / 6.0;
        const double gain_tok = proj_reach * (std::min)(static_cast<double>(avail_slots), 4.5 * cal_b2_ * slot_scale);
        const double base_rate = b1_exp_tok / (std::max)(0.5, cost_of(b1_t) + draft_ms_);
        const double marg_ms = (std::max)(0.05, cost_of(b3_t) - cost_of(b2_t));
        const double extra_cost = (std::max)(0.01, b3_ms_) + marg_ms;
        return (gain_tok / extra_cost) > (base_rate * cfg_.min_block3_ev_gain);
    }

    WindowDecision choose_window(const CandidateSet& cs) const noexcept {
        WindowDecision dec{};
        int cap_t = (std::min)(
            kMaxTrackedT,
            (std::min)((std::max)(1, cfg_.max_window_t), (std::max)(0, cs.avail_k) + 1));
        if (cs.room_t > 0) {
            cap_t = (std::min)(cap_t, cs.room_t);
        }
        auto is_allowed = [&](int t) noexcept -> bool {
            if (cs.allowed_mask == 0 || t <= 1) return true;
            if (t >= 64) return false;
            return (cs.allowed_mask & (std::uint64_t{1} << t)) != 0;
        };

        const double t1_draft_pen = cs.from_lookup ? 0.0 : (draft_ms_ * 0.25);
        const double base_rate = 1.0 / (std::max)(0.25, cost_of(1) + t1_draft_pen);

        if (cap_t <= 1 || cs.dprob == nullptr) {
            dec.chosen_t = 1;
            dec.raw_optimal_t = 1;
            dec.predicted_tok_per_ms = base_rate;
            dec.used_bw_ev = cfg_.bw_chain_enabled && !cs.first_window;
            return dec;
        }

        std::array<double, kMaxTrackedT + 1> rates{};
        rates[1] = base_rate;

        const bool use_bw_ev = cfg_.bw_chain_enabled && !cs.first_window;
        dec.used_bw_ev = use_bw_ev;

        const int eval_cap_t = use_bw_ev ? cap_t : (std::min)(cap_t, 8);
        double best_rate = base_rate;
        int best_t = 1;
        double surv = 1.0;
        double exp_tok = 1.0;

        // Current-round draft GPU work (B1 + executed B2/B3) is already sunk when choosing
        // truncation width within this round; hold it fixed across k = 1..eval_cap_t-1.
        const double sunk_draft_ms =
            cs.from_lookup
                ? 0.01
                : (draft_ms_ +
                   ((cs.n_b2 > 0) ? b2_ms_ : 0.0) +
                   ((cs.n_b3 > 0) ? b3_ms_ : 0.0));

        for (int k = 1; k < eval_cap_t; ++k) {
            const double cal =
                cs.from_lookup
                    ? cal_look_
                    : ((k <= cs.n_b1) ? cal_b1_
                                      : ((k <= cs.n_b1 + cs.n_b2 + cs.n_b3) ? cal_b2_ : cal_look_));
            const double pk =
                clamp_double(static_cast<double>(cs.dprob[k - 1]) * cal, 0.0, 0.995);
            if (!use_bw_ev && cfg_.draft_conf > 0.0 && pk < cfg_.draft_conf) {
                break;
            }
            surv *= pk;
            exp_tok += surv;
            const int t = k + 1;
            const double rate = exp_tok / (std::max)(0.25, cost_of(t) + sunk_draft_ms);
            rates[static_cast<std::size_t>(t)] = rate;
            if (is_allowed(t) && rate > best_rate) {
                best_rate = rate;
                best_t = t;
            }
        }

        dec.raw_optimal_t = best_t;

        if (use_bw_ev && cfg_.snap_wide_buckets && best_t >= 9) {
            // Snap to TC-aligned buckets {12, 16, 24, 32} (with 8 as aligned fallback if
            // cap_t < 12 or a cliff makes 8 faster than every wide bucket).
            int snapped_t = is_allowed(8) ? 8 : 1;
            double snapped_rate = rates[static_cast<std::size_t>(snapped_t)];
            for (int b : {12, 16, 24, 32}) {
                if (b > eval_cap_t) break;
                if (!is_allowed(b)) continue;
                const double r = rates[static_cast<std::size_t>(b)];
                if (r > snapped_rate) {
                    snapped_rate = r;
                    snapped_t = b;
                }
            }
            dec.chosen_t = snapped_t;
            dec.predicted_tok_per_ms = snapped_rate;
        } else {
            dec.chosen_t = best_t;
            dec.predicted_tok_per_ms = best_rate;
        }

        return dec;
    }

    void observe_draft(double b1_ms, double b2_ms = 0.0, double b3_ms = 0.0) noexcept {
        if (std::isfinite(b1_ms) && b1_ms > 0.01 && b1_ms < 50.0) {
            draft_ms_ = 0.85 * draft_ms_ + 0.15 * b1_ms;
        }
        if (std::isfinite(b2_ms) && b2_ms > 0.01 && b2_ms < 50.0) {
            b2_ms_ = 0.85 * b2_ms_ + 0.15 * b2_ms;
        }
        if (std::isfinite(b3_ms) && b3_ms > 0.01 && b3_ms < 50.0) {
            b3_ms_ = 0.85 * b3_ms_ + 0.15 * b3_ms;
        }
    }

    void observe_verify(int chosen_t, double verify_ms, int accepted_tok,
                        int drafted, int n_b1, int n_b2, bool from_lookup,
                        double pred_sum_b1 = 0.0, double pred_sum_b2 = 0.0) noexcept {
        ++rounds_;
        if (chosen_t >= 1 && chosen_t <= kMaxTrackedT &&
            std::isfinite(verify_ms) && verify_ms > 0.05 && verify_ms < 500.0) {
            const std::size_t idx = static_cast<std::size_t>(chosen_t);
            if (!seen_[idx]) {
                cw_[idx] = verify_ms;
                seen_[idx] = true;
                if (chosen_t == 1) {
                    for (int i = 2; i <= kMaxTrackedT; ++i) {
                        const std::size_t j = static_cast<std::size_t>(i);
                        if (!seen_[j]) {
                            cw_[j] = verify_ms * (1.0 + 0.048 * static_cast<double>(i - 1));
                        }
                    }
                }
            } else {
                cw_[idx] = 0.85 * cw_[idx] + 0.15 * verify_ms;
            }
        }

        if (drafted <= 0) return;
        const double rate =
            clamp_double(static_cast<double>(accepted_tok) / static_cast<double>(drafted),
                         0.0, 1.0);
        acc_ema_ = 0.88 * acc_ema_ + 0.12 * rate;

        if (from_lookup) {
            cal_look_ = clamp_double(0.85 * cal_look_ + 0.15 * rate, 0.35, 0.99);
            return;
        }

        if (n_b1 > 0 && pred_sum_b1 > 0.25) {
            const int acc1 = (std::min)(accepted_tok, n_b1);
            const double r1 = clamp_double(static_cast<double>(acc1) / pred_sum_b1, 0.50, 1.30);
            cal_b1_ = 0.90 * cal_b1_ + 0.10 * r1;
        }
        if (n_b2 > 0 && accepted_tok >= n_b1 && pred_sum_b2 > 0.25) {
            const int acc2 = (std::min)(accepted_tok - n_b1, n_b2);
            const double r2 = clamp_double(static_cast<double>(acc2) / pred_sum_b2, 0.45, 1.25);
            cal_b2_ = 0.88 * cal_b2_ + 0.12 * r2;
        }
    }

    void observe_round(const RoundOutcome& o) noexcept {
        observe_draft(o.b1_ms, o.b2_ms, o.b3_ms);
        observe_verify(o.chosen_t, o.verify_ms, o.accepted, o.drafted,
                       o.b1_n, o.b2_n, o.from_lookup, o.pred_sum_b1, o.pred_sum_b2);
    }

    const SpecControllerConfig& config() const noexcept { return cfg_; }
    double cal_b1() const noexcept { return cal_b1_; }
    double cal_b2() const noexcept { return cal_b2_; }
    double cal_look() const noexcept { return cal_look_; }
    double acc_ema() const noexcept { return acc_ema_; }
    double draft_ms() const noexcept { return draft_ms_; }
    double b2_ms() const noexcept { return b2_ms_; }
    double b3_ms() const noexcept { return b3_ms_; }
    std::int64_t rounds() const noexcept { return rounds_; }

private:
    static constexpr int clamp_int(int v, int lo, int hi) noexcept {
        return (v < lo) ? lo : ((v > hi) ? hi : v);
    }

    static constexpr double clamp_double(double v, double lo, double hi) noexcept {
        return (v < lo) ? lo : ((v > hi) ? hi : v);
    }

    bool has_sample(int t) const noexcept {
        const std::size_t idx = static_cast<std::size_t>(t);
        return has_override_[idx] || seen_[idx];
    }

    double sample_cost(int t) const noexcept {
        const std::size_t idx = static_cast<std::size_t>(t);
        return has_override_[idx] ? override_cw_[idx] : cw_[idx];
    }

    double sample_base_t1() const noexcept {
        return has_override_[1] ? override_cw_[1] : cw_[1];
    }

    SpecControllerConfig cfg_{};
    std::array<double, kMaxTrackedT + 1> cw_{};
    std::array<bool, kMaxTrackedT + 1> seen_{};
    std::array<double, kMaxTrackedT + 1> override_cw_{};
    std::array<bool, kMaxTrackedT + 1> has_override_{};
    double draft_ms_ = 0.45;
    double b2_ms_ = 0.35;
    double b3_ms_ = 0.35;
    double cal_b1_ = 1.0;
    double cal_b2_ = 0.92;
    double cal_look_ = 0.94;
    double acc_ema_ = 0.65;
    std::int64_t rounds_ = 0;
};

} // namespace strata::spec

#pragma pop_macro("max")
#pragma pop_macro("min")
#pragma pop_macro("DeviceCapabilities")
