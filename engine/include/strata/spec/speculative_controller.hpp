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

inline constexpr std::array<int, 13> kTcAlignedWidthBucketsV2 = {
    1, 2, 3, 4, 5, 6, 7, 8, 12, 14, 16, 24, 32
};

inline constexpr bool is_tc_aligned_width_bucket(int t) noexcept {
    for (int b : kTcAlignedWidthBuckets) {
        if (b == t) return true;
    }
    return false;
}

inline constexpr bool is_tc_aligned_width_bucket_v2(int t) noexcept {
    for (int b : kTcAlignedWidthBucketsV2) {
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
    bool ctrl_v2 = false;               // opt-in STRATA_SPEC_CTRL_V2: T=14 bucket, snap-aware EV, capture guard, survival cal_alpha
    bool dinkelbach_enabled = false;    // opt-in STRATA_SPEC_DINKELBACH: global surplus argmax_T { E(T) - R* * cost_of(T) }
    double min_block2_ev_gain = 1.02;
    double min_block3_ev_gain = 1.02;
    double default_t1_ms = 3.55;
    double default_draft_ms = 0.45;
    double default_b2_ms = 0.35;
    double default_b3_ms = 0.35;
    double draft_conf = 0.0;
    double default_global_rate = 0.0;   // optional initial R* (tok/ms) override when > 0
};

struct DraftContext {
    bool df2_active = false;
    bool copy_supplied = false;
    int lookup_k = 0;
    int lookup_match = 0;
    int lookup_source = 0; // 0=none, 1=raw, 2=copy, 3=json_shadow, 4=diff_shadow
    int b1_count = 0;
    int pre_dc_count = 0; // trailing entries of b1_probs belonging to pre-B2 DraftCopy/suffix bridge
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
    int n_pre_dc = 0;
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
    double dinkelbach_surplus = 0.0;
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
    const float* dprob = nullptr;
    int b2_off = -1;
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
        if (std::isfinite(cfg_.default_global_rate) && cfg_.default_global_rate > 0.01 &&
            cfg_.default_global_rate < 20.0) {
            global_rate_ema_ = cfg_.default_global_rate;
            rate_obs_ = 8;
        }
        reset_costs((cfg.default_t1_ms > 0.05) ? cfg.default_t1_ms : 3.55);
    }

    void reset_costs(double t1_ms) noexcept {
        const double base = (t1_ms > 0.05) ? t1_ms : 3.55;
        for (int t = 1; t <= kMaxTrackedT; ++t) {
            cw_[static_cast<std::size_t>(t)] =
                base * (1.0 + 0.048 * static_cast<double>(t - 1));
            seen_[static_cast<std::size_t>(t)] = false;
            raw_hits_[static_cast<std::size_t>(t)] = 0;
            pending_first_[static_cast<std::size_t>(t)] = 0.0;
            override_cw_[static_cast<std::size_t>(t)] = 0.0;
            has_override_[static_cast<std::size_t>(t)] = false;
        }
        cw_[1] = base;
        any_seen_ = false;
    }

    void set_global_rate(double r) noexcept {
        if (std::isfinite(r) && r > 0.01 && r < 20.0) {
            global_rate_ema_ = r;
            rate_obs_ = 8;
        }
    }

    double global_rate() const noexcept { return effective_global_rate(); }

    int snap_bucket_le(int raw_t) const noexcept {
        const int t = clamp_int(raw_t, 1, kMaxTrackedT);
        if (!cfg_.snap_wide_buckets || t <= 8) return t;
        int snapped = 8;
        if (cfg_.ctrl_v2) {
            for (int b : {12, 14, 16, 24, 32}) {
                if (b <= t) snapped = b;
            }
        } else {
            for (int b : {12, 16, 24, 32}) {
                if (b <= t) snapped = b;
            }
        }
        return snapped;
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
            if (!cfg_.ctrl_v2) {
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
            } else {
                // V2: bucket-snap-aware EV + separate pre_dc calibration + survival-censored cal_alpha.
                const int pure_b1 = (std::max)(0, ctx.b1_count - (std::max)(0, ctx.pre_dc_count));
                const int b1_t_raw = clamp_int(ctx.b1_count + 1, 1, kMaxTrackedT);
                const int b1_t = snap_bucket_le(b1_t_raw);
                const int b2_t_raw = (std::min)(
                    cfg_.max_window_t,
                    clamp_int((std::min)(plan.target_k_cap + 1, ctx.b1_count + 7), b1_t_raw, kMaxTrackedT));
                const int b2_t = snap_bucket_le(b2_t_raw);
                if (b2_t <= b1_t) return plan;

                double reach = 1.0;
                double b1_rescued_exp = 0.0;
                for (int i = 0; i < ctx.b1_count; ++i) {
                    const double p = (i < pure_b1)
                        ? cal_prob_b1(ctx.b1_probs[i])
                        : cal_prob_look(ctx.b1_probs[i]);
                    reach *= p;
                    const int pos_t = i + 2;
                    if (pos_t > b1_t && pos_t <= b2_t) b1_rescued_exp += reach;
                }
                const int b2_new_slots = (std::max)(0, b2_t - b1_t_raw);
                const double p2_step = clamp_double(std::pow(0.90, cal_alpha_b2_), 0.25, 0.985);
                double b2_geom = 0.0;
                double pw = 1.0;
                for (int j = 0; j < b2_new_slots; ++j) {
                    pw *= p2_step;
                    b2_geom += pw;
                }
                const double gain_tok = b1_rescued_exp + reach * b2_geom;
                // Renewal-reward opportunity cost of extra B2 time is the long-run session rate R*,
                // never local B1+pre_dc rate (which spikes to 1.6+ tok/ms when pre_dc > 0 and falsely vetoes B2).
                const double ref_rate = (std::max)(
                    effective_global_rate(), 1.0 / (std::max)(0.5, cost_of(1)));
                const double marg_verify_ms = (std::max)(0.05, cost_of(b2_t) - cost_of(b1_t));
                const double extra_cost = (std::max)(0.01, b2_ms_) + marg_verify_ms;
                plan.chain_block2 =
                    (gain_tok / extra_cost) > (ref_rate * cfg_.min_block2_ev_gain);
            }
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
        if (!cfg_.ctrl_v2) {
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

        const int b2_t_raw = (std::min)(
            cfg_.max_window_t,
            clamp_int((std::max)(avail_k, b1_count + b2_count) + 1, 2, kMaxTrackedT));
        const int b2_t = snap_bucket_le(b2_t_raw);
        const int b3_t_raw = (std::min)(
            cfg_.max_window_t,
            clamp_int((std::min)(max_draft_k + 1, b2_t_raw + 6), b2_t_raw, kMaxTrackedT));
        const int b3_t = snap_bucket_le(b3_t_raw);
        if (b3_t <= b2_t) return false;

        double reach = 1.0;
        double b12_rescued_exp = 0.0;
        int pos_t = 1;
        for (int i = 0; i < b1_count; ++i) {
            reach *= cal_prob_b1(b1_probs[i]);
            ++pos_t;
            if (pos_t > b2_t && pos_t <= b3_t) b12_rescued_exp += reach;
        }
        for (int j = 0; j < b2_count; ++j) {
            reach *= cal_prob_b2(b2_probs[j]);
            ++pos_t;
            if (pos_t > b2_t && pos_t <= b3_t) b12_rescued_exp += reach;
        }
        const int b3_new_slots = (std::max)(0, b3_t - b2_t_raw);
        const double p3_step = clamp_double(std::pow(0.90, cal_alpha_b2_), 0.25, 0.985);
        double b3_geom = 0.0;
        double pw = 1.0;
        for (int j = 0; j < b3_new_slots; ++j) {
            pw *= p3_step;
            b3_geom += pw;
        }
        const double gain_tok = b12_rescued_exp + reach * b3_geom;
        const double ref_rate = (std::max)(
            effective_global_rate(), 1.0 / (std::max)(0.5, cost_of(1)));
        const double marg_ms = (std::max)(0.05, cost_of(b3_t) - cost_of(b2_t));
        const double extra_cost = (std::max)(0.01, b3_ms_) + marg_ms;
        return (gain_tok / extra_cost) > (ref_rate * cfg_.min_block3_ev_gain);
    }

    bool should_pipeline_block3(const float* b1_probs, int b1_count,
                                int max_draft_k) const noexcept {
        if (!cfg_.bw_chain_enabled || !cfg_.chain_block3_enabled ||
            b1_probs == nullptr || b1_count <= 0 || max_draft_k <= b1_count + 6) {
            return false;
        }
        if (!cfg_.ctrl_v2) {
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

        const int b1_t_raw = clamp_int(b1_count + 1, 1, kMaxTrackedT);
        const int b2_t_raw = (std::min)(cfg_.max_window_t, clamp_int(b1_count + 7, b1_t_raw + 1, kMaxTrackedT));
        const int b2_t = snap_bucket_le(b2_t_raw);
        const int b3_t_raw = (std::min)(cfg_.max_window_t, clamp_int((std::min)(max_draft_k + 1, b1_count + 13), b2_t_raw, kMaxTrackedT));
        const int b3_t = snap_bucket_le(b3_t_raw);
        if (b3_t <= b2_t) return false;

        double reach = 1.0;
        for (int i = 0; i < b1_count; ++i) {
            reach *= cal_prob_b1(b1_probs[i]);
        }
        if (reach < 0.72) return false;
        const double p2_step = clamp_double(std::pow(0.96, cal_alpha_b2_), 0.25, 0.99);
        double proj_reach = reach;
        for (int j = 0; j < 6; ++j) {
            proj_reach *= p2_step;
        }
        const int b3_new_slots = (std::max)(0, b3_t - b2_t_raw);
        const double p3_step = clamp_double(std::pow(0.90, cal_alpha_b2_), 0.25, 0.985);
        double b3_geom = 0.0;
        double pw = 1.0;
        for (int j = 0; j < b3_new_slots; ++j) {
            pw *= p3_step;
            b3_geom += pw;
        }
        const double gain_tok = proj_reach * b3_geom;
        const double ref_rate = (std::max)(
            effective_global_rate(), 1.0 / (std::max)(0.5, cost_of(1)));
        const double marg_ms = (std::max)(0.05, cost_of(b3_t) - cost_of(b2_t));
        const double extra_cost = (std::max)(0.01, b3_ms_) + marg_ms;
        return (gain_tok / extra_cost) > (ref_rate * cfg_.min_block3_ev_gain);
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

        const bool use_dink = cfg_.dinkelbach_enabled && !cs.first_window;
        const double r_star = effective_global_rate();
        const double t1_draft_pen = cs.from_lookup ? 0.0 : (draft_ms_ * 0.25);
        const double base_rate = 1.0 / (std::max)(0.25, cost_of(1) + t1_draft_pen);
        const double base_surplus = 1.0 - r_star * cost_of(1);

        if (cap_t <= 1 || cs.dprob == nullptr) {
            dec.chosen_t = 1;
            dec.raw_optimal_t = 1;
            dec.predicted_tok_per_ms = base_rate;
            dec.dinkelbach_surplus = base_surplus;
            dec.used_bw_ev = (cfg_.bw_chain_enabled || cfg_.dinkelbach_enabled) && !cs.first_window;
            return dec;
        }

        std::array<double, kMaxTrackedT + 1> rates{};
        std::array<double, kMaxTrackedT + 1> surplus{};
        rates[1] = base_rate;
        surplus[1] = base_surplus;

        const bool use_bw_ev =
            (cfg_.bw_chain_enabled || use_dink || (cfg_.ctrl_v2 && cs.avail_k > 7)) && !cs.first_window;
        dec.used_bw_ev = use_bw_ev;

        const int eval_cap_t = use_bw_ev ? cap_t : (std::min)(cap_t, 8);
        double best_score = use_dink ? base_surplus : base_rate;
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

        const int pre_dc = (std::max)(0, cs.n_pre_dc);
        for (int k = 1; k < eval_cap_t; ++k) {
            double pk = 0.0;
            if (cfg_.ctrl_v2) {
                if (cs.from_lookup) {
                    pk = cal_prob_look(cs.dprob[k - 1]);
                } else if (k <= cs.n_b1) {
                    pk = cal_prob_b1(cs.dprob[k - 1]);
                } else if (k <= cs.n_b1 + pre_dc) {
                    pk = cal_prob_look(cs.dprob[k - 1]);
                } else if (k <= cs.n_b1 + pre_dc + cs.n_b2 + cs.n_b3) {
                    pk = cal_prob_b2(cs.dprob[k - 1]);
                } else {
                    pk = cal_prob_look(cs.dprob[k - 1]);
                }
            } else {
                const double cal =
                    cs.from_lookup
                        ? cal_look_
                        : ((k <= cs.n_b1) ? cal_b1_
                                          : ((k <= cs.n_b1 + pre_dc) ? cal_look_
                                                                     : ((k <= cs.n_b1 + pre_dc + cs.n_b2 + cs.n_b3) ? cal_b2_ : cal_look_)));
                pk = clamp_double(static_cast<double>(cs.dprob[k - 1]) * cal, 0.0, 0.995);
            }
            if (!use_bw_ev && cfg_.draft_conf > 0.0 && pk < cfg_.draft_conf) {
                break;
            }
            surv *= pk;
            exp_tok += surv;
            const int t = k + 1;
            const double ct = cost_of(t);
            const double rate = exp_tok / (std::max)(0.25, ct + sunk_draft_ms);
            const double surp = exp_tok - r_star * ct;
            rates[static_cast<std::size_t>(t)] = rate;
            surplus[static_cast<std::size_t>(t)] = surp;
            const double sc = use_dink ? surp : rate;
            if (is_allowed(t) && sc > best_score) {
                best_score = sc;
                best_t = t;
            }
        }

        dec.raw_optimal_t = best_t;

        if (use_bw_ev && cfg_.snap_wide_buckets && best_t >= 9) {
            // Snap to TC-aligned buckets: V2 adds natural T=14 (B1=7 + B2=6 = 13 drafts) inside T<=16 tile.
            int snapped_t = is_allowed(8) ? 8 : 1;
            double snapped_score = use_dink
                ? surplus[static_cast<std::size_t>(snapped_t)]
                : rates[static_cast<std::size_t>(snapped_t)];
            const auto consider_bucket = [&](int b) noexcept {
                if (b > eval_cap_t || !is_allowed(b)) return;
                const double sc = use_dink
                    ? surplus[static_cast<std::size_t>(b)]
                    : rates[static_cast<std::size_t>(b)];
                if (sc > snapped_score) {
                    snapped_score = sc;
                    snapped_t = b;
                }
            };
            if (cfg_.ctrl_v2) {
                for (int b : {12, 14, 16, 24, 32}) consider_bucket(b);
            } else {
                for (int b : {12, 16, 24, 32}) consider_bucket(b);
            }
            dec.chosen_t = snapped_t;
            dec.predicted_tok_per_ms = rates[static_cast<std::size_t>(snapped_t)];
            dec.dinkelbach_surplus = surplus[static_cast<std::size_t>(snapped_t)];
        } else {
            dec.chosen_t = best_t;
            dec.predicted_tok_per_ms = rates[static_cast<std::size_t>(best_t)];
            dec.dinkelbach_surplus = surplus[static_cast<std::size_t>(best_t)];
        }

        return dec;
    }

    void observe_draft(double b1_ms, double b2_ms = 0.0, double b3_ms = 0.0) noexcept {
        auto update_draft = [&](double sample, double& ema, std::uint32_t& hits) noexcept {
            if (!std::isfinite(sample) || sample <= 0.01 || sample >= 50.0) return;
            if (!cfg_.ctrl_v2) {
                ema = 0.85 * ema + 0.15 * sample;
                return;
            }
            // V2 capture-spike guard: ignore a first-round CUDA graph capture spike (> 4x prior),
            // and clamp later outliers to 2.5x EMA.
            if (hits == 0 && sample > 4.0 * ema) {
                ++hits;
                return;
            }
            ++hits;
            const double clamped = (hits > 1) ? (std::min)(sample, 2.5 * ema) : sample;
            ema = 0.85 * ema + 0.15 * clamped;
        };
        update_draft(b1_ms, draft_ms_, b1_draft_hits_);
        update_draft(b2_ms, b2_ms_, b2_draft_hits_);
        update_draft(b3_ms, b3_ms_, b3_draft_hits_);
    }

    void observe_verify(int chosen_t, double verify_ms, int accepted_tok,
                        int drafted, int n_b1, int n_b2, bool from_lookup,
                        double pred_sum_b1 = 0.0, double pred_sum_b2 = 0.0,
                        const float* dprob = nullptr, int b2_off = -1) noexcept {
        ++rounds_;
        bool skipped_capture = false;
        double eff_verify_ms = verify_ms;
        if (chosen_t >= 1 && chosen_t <= kMaxTrackedT &&
            std::isfinite(verify_ms) && verify_ms > 0.05 && verify_ms < 500.0) {
            const std::size_t idx = static_cast<std::size_t>(chosen_t);
            if (!cfg_.ctrl_v2) {
                if (!seen_[idx]) {
                    cw_[idx] = verify_ms;
                    seen_[idx] = true;
                    any_seen_ = true;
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
            } else {
                // V2 two-sample capture-spike guard: a first-use CUDA graph capture spike (>1.75x
                // interpolated estimate when warm, or >2.5x prior on cold first round) is held and
                // confirmed on a 2nd hit before committing to cw_, preventing permanent width poisoning.
                const double ref = cost_of(chosen_t);
                if (!seen_[idx]) {
                    if (raw_hits_[idx] == 0) {
                        raw_hits_[idx] = 1;
                        const double spike_mult = any_seen_ ? 1.75 : 2.50;
                        if (verify_ms > spike_mult * ref) {
                            pending_first_[idx] = verify_ms;
                            skipped_capture = true;
                        } else {
                            commit_first_verify_cost(chosen_t, verify_ms);
                        }
                    } else {
                        ++raw_hits_[idx];
                        const double init_ms =
                            (verify_ms <= 1.75 * ref || verify_ms <= 0.70 * pending_first_[idx])
                                ? verify_ms
                                : (std::min)(pending_first_[idx], verify_ms);
                        commit_first_verify_cost(chosen_t, init_ms);
                        eff_verify_ms = init_ms;
                    }
                } else {
                    ++raw_hits_[idx];
                    const double clamped = (std::min)(verify_ms, 1.75 * cw_[idx]);
                    cw_[idx] = 0.85 * cw_[idx] + 0.15 * clamped;
                    eff_verify_ms = clamped;
                }
            }

            // Update global renewal rate R* (tok/ms) from non-capture rounds for Dinkelbach surplus.
            if (!skipped_capture) {
                const double round_draft = from_lookup
                    ? 0.0
                    : (draft_ms_ + ((n_b2 > 0) ? b2_ms_ : 0.0));
                const double total_ms = eff_verify_ms + round_draft;
                if (std::isfinite(total_ms) && total_ms > 0.2 && total_ms < 200.0) {
                    const double r_tok = static_cast<double>(clamp_int(accepted_tok, 0, kMaxTrackedT) + 1);
                    if (rate_obs_ < 8) {
                        rate_tok_sum_ += r_tok;
                        rate_ms_sum_ += total_ms;
                        ++rate_obs_;
                        global_rate_ema_ = clamp_double(rate_tok_sum_ / (std::max)(0.2, rate_ms_sum_), 0.05, 5.0);
                    } else {
                        const double inst_r = clamp_double(r_tok / total_ms, 0.05, 5.0);
                        global_rate_ema_ = clamp_double(0.88 * global_rate_ema_ + 0.12 * inst_r, 0.05, 5.0);
                    }
                }
            }
        }

        if (drafted <= 0) return;
        const double rate =
            clamp_double(static_cast<double>(accepted_tok) / static_cast<double>(drafted),
                         0.0, 1.0);
        acc_ema_ = 0.88 * acc_ema_ + 0.12 * rate;

        if (!cfg_.ctrl_v2) {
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
            return;
        }

        // V2: survival-censored per-token calibration (prevents cumulative cal_b1_/cal_b2_ collapse).
        if (from_lookup) {
            const int acc_c = clamp_int(accepted_tok, 0, drafted);
            const int trials = acc_c + ((acc_c < drafted) ? 1 : 0);
            const double p_hat = (trials > 0)
                ? (static_cast<double>(acc_c) / static_cast<double>(trials))
                : 0.0;
            cal_look_ = clamp_double(0.85 * cal_look_ + 0.15 * p_hat, 0.35, 0.99);
            return;
        }

        const int off2 = (b2_off >= 0) ? b2_off : n_b1;
        auto update_cal_block = [](double& acc_num, double& pred_num, double& trial_den,
                                   double decay_base, int acc_k, int trials_k, double sum_rp,
                                   double alpha_hi, double ratio_lo,
                                   double& alpha_out, double& ratio_out) noexcept {
            if (trials_k <= 0) return;
            const double dec = std::pow(decay_base, static_cast<double>(trials_k));
            acc_num = dec * acc_num + static_cast<double>(acc_k);
            pred_num = dec * pred_num + sum_rp;
            trial_den = dec * trial_den + static_cast<double>(trials_k);
            const double den = (std::max)(1.0, trial_den);
            const double a_c = clamp_double(acc_num / den, 0.18, 0.96);
            const double p_c = clamp_double(pred_num / den, 0.18, 0.95);
            alpha_out = clamp_double(std::log(a_c) / std::log(p_c), 0.70, alpha_hi);
            ratio_out = clamp_double(a_c / p_c, ratio_lo, 1.20);
        };
        if (dprob != nullptr) {
            if (n_b1 > 0) {
                const int lim1 = (std::min)((std::min)(n_b1, drafted), kMaxTrackedT);
                const int acc1 = clamp_int(accepted_tok, 0, lim1);
                const int trials1 = acc1 + ((acc1 < lim1) ? 1 : 0);
                double sum_rp1 = 0.0;
                for (int d = 0; d < trials1; ++d) {
                    sum_rp1 += clamp_double(static_cast<double>(dprob[d]), 0.03, 0.992);
                }
                update_cal_block(acc_num_b1_, pred_num_b1_, trial_den_b1_, 0.985,
                                 acc1, trials1, sum_rp1, 1.50, 0.70, cal_alpha_b1_, cal_b1_);
            }
            if (n_b2 > 0 && accepted_tok >= off2 && off2 < drafted && off2 < kMaxTrackedT) {
                const int lim2 = (std::min)((std::min)(n_b2, drafted - off2), kMaxTrackedT - off2);
                const int acc2 = clamp_int(accepted_tok - off2, 0, lim2);
                const int trials2 = acc2 + ((acc2 < lim2) ? 1 : 0);
                double sum_rp2 = 0.0;
                for (int d = 0; d < trials2; ++d) {
                    sum_rp2 += clamp_double(static_cast<double>(dprob[off2 + d]), 0.03, 0.992);
                }
                update_cal_block(acc_num_b2_, pred_num_b2_, trial_den_b2_, 0.982,
                                 acc2, trials2, sum_rp2, 1.55, 0.65, cal_alpha_b2_, cal_b2_);
            }
        } else {
            // Fallback without dprob[]: invert geometric sum pred_sum -> implied per-token p_pred
            // and apply martingale-unbiased survival-censored updates (acc vs p_pred * trials).
            if (n_b1 > 0 && pred_sum_b1 > 0.10) {
                const int lim1 = (std::min)(n_b1, drafted);
                const int acc1 = clamp_int(accepted_tok, 0, lim1);
                const int trials1 = acc1 + ((acc1 < lim1) ? 1 : 0);
                const double p_pred = invert_geom_sum(pred_sum_b1, lim1);
                update_cal_block(acc_num_b1_, pred_num_b1_, trial_den_b1_, 0.985,
                                 acc1, trials1, p_pred * static_cast<double>(trials1),
                                 1.50, 0.70, cal_alpha_b1_, cal_b1_);
            }
            if (n_b2 > 0 && accepted_tok >= off2 && off2 < drafted && pred_sum_b2 > 0.10) {
                const int lim2 = (std::min)(n_b2, drafted - off2);
                const int acc2 = clamp_int(accepted_tok - off2, 0, lim2);
                const int trials2 = acc2 + ((acc2 < lim2) ? 1 : 0);
                const double p_pred2 = invert_geom_sum(pred_sum_b2, lim2);
                update_cal_block(acc_num_b2_, pred_num_b2_, trial_den_b2_, 0.982,
                                 acc2, trials2, p_pred2 * static_cast<double>(trials2),
                                 1.55, 0.65, cal_alpha_b2_, cal_b2_);
            }
        }
    }

    void observe_round(const RoundOutcome& o) noexcept {
        observe_draft(o.b1_ms, o.b2_ms, o.b3_ms);
        observe_verify(o.chosen_t, o.verify_ms, o.accepted, o.drafted,
                       o.b1_n, o.b2_n, o.from_lookup, o.pred_sum_b1, o.pred_sum_b2,
                       o.dprob, o.b2_off);
    }

    const SpecControllerConfig& config() const noexcept { return cfg_; }
    double cal_b1() const noexcept { return cal_b1_; }
    double cal_b2() const noexcept { return cal_b2_; }
    double cal_alpha_b1() const noexcept { return cal_alpha_b1_; }
    double cal_alpha_b2() const noexcept { return cal_alpha_b2_; }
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

    static double invert_geom_sum(double target_sum, int n) noexcept {
        if (n <= 0) return 0.5;
        const double tgt = clamp_double(target_sum, 0.01, static_cast<double>(n));
        double lo = 0.03, hi = 0.992;
        for (int it = 0; it < 14; ++it) {
            const double mid = 0.5 * (lo + hi);
            double s = 0.0, pw = 1.0;
            for (int k = 0; k < n; ++k) {
                pw *= mid;
                s += pw;
            }
            if (s < tgt) lo = mid;
            else hi = mid;
        }
        return 0.5 * (lo + hi);
    }

    void commit_first_verify_cost(int chosen_t, double ms) noexcept {
        const std::size_t idx = static_cast<std::size_t>(chosen_t);
        cw_[idx] = ms;
        seen_[idx] = true;
        any_seen_ = true;
        if (chosen_t == 1) {
            for (int i = 2; i <= kMaxTrackedT; ++i) {
                const std::size_t j = static_cast<std::size_t>(i);
                if (!seen_[j]) {
                    cw_[j] = ms * (1.0 + 0.048 * static_cast<double>(i - 1));
                }
            }
        }
    }

    double cal_prob_b1(float raw_p) const noexcept {
        const double rc = clamp_double(static_cast<double>(raw_p), 0.0, 1.0);
        return (rc > 0.0) ? clamp_double(std::pow(rc, cal_alpha_b1_), 0.0, 0.995) : 0.0;
    }

    double cal_prob_b2(float raw_p) const noexcept {
        const double rc = clamp_double(static_cast<double>(raw_p), 0.0, 1.0);
        return (rc > 0.0) ? clamp_double(std::pow(rc, cal_alpha_b2_), 0.0, 0.995) : 0.0;
    }

    double cal_prob_look(float raw_p) const noexcept {
        return clamp_double(static_cast<double>(raw_p) * cal_look_, 0.0, 0.995);
    }

    double effective_global_rate() const noexcept {
        if (global_rate_ema_ > 0.0) return global_rate_ema_;
        const double c4 = (std::max)(0.5, cost_of(4) + draft_ms_);
        return clamp_double((1.0 + 2.5 * acc_ema_) / c4, 0.05, 5.0);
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
    std::array<std::uint16_t, kMaxTrackedT + 1> raw_hits_{};
    std::array<double, kMaxTrackedT + 1> pending_first_{};
    std::array<double, kMaxTrackedT + 1> override_cw_{};
    std::array<bool, kMaxTrackedT + 1> has_override_{};
    bool any_seen_ = false;
    double draft_ms_ = 0.45;
    double b2_ms_ = 0.35;
    double b3_ms_ = 0.35;
    std::uint32_t b1_draft_hits_ = 0;
    std::uint32_t b2_draft_hits_ = 0;
    std::uint32_t b3_draft_hits_ = 0;
    double cal_b1_ = 1.0;
    double cal_b2_ = 0.92;
    double cal_look_ = 0.94;
    double acc_num_b1_ = 16.0 * 0.78;
    double pred_num_b1_ = 16.0 * 0.78;
    double trial_den_b1_ = 16.0;
    double cal_alpha_b1_ = 1.00;
    double acc_num_b2_ = 12.0 * 0.74;
    double pred_num_b2_ = 12.0 * 0.76;
    double trial_den_b2_ = 12.0;
    double cal_alpha_b2_ = 1.05;
    double acc_ema_ = 0.65;
    double global_rate_ema_ = 0.0;
    double rate_tok_sum_ = 0.0;
    double rate_ms_sum_ = 0.0;
    int rate_obs_ = 0;
    std::int64_t rounds_ = 0;
};

} // namespace strata::spec

#pragma pop_macro("max")
#pragma pop_macro("min")
#pragma pop_macro("DeviceCapabilities")
