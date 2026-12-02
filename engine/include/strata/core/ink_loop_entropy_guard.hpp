// MIT License - Copyright (c) 2026 Strata contributors
// engine/include/strata/core/ink_loop_entropy_guard.hpp
//
// Zero-allocation, candidate-space (K <= 128) Looped-Transformer entropy-divergence
// stabilizer for Inkling-2-Mini (inkling2_loop) and Elastic Looped Transformers (ELT).
//
// Mathematical basis:
//   - Normalized truncated Shannon entropy: H_t = (-sum_{i<K} p_i ln p_i) / ln(K) in [0, 1]
//   - Top-2 probability margin: m_t = p_0 - p_1 (from zapabob/elastic-looped-transformer ilsd.py)
//   - Discrete second-order entropy curvature: d2H_t = H_t - 2*H_{t-1} + H_{t-2} (ELT ILSD curvature)
//   - Fixed-ring O(1)-amortized cycle detector (periods P in [4, 64], 4-gram match)
//   - Dual-mode Lyapunov contractive feedback:
//       1) Low-entropy collapse + cycle -> targeted cyclic-token logit damping + bounded temp lift
//          + optional thinking-loop early exit (saves wasted reasoning tokens).
//       2) High-entropy chaotic drift / curvature spike -> contractive temperature sharpening.
//       3) Normal contractive regime -> exact identity (0.0 KL, bit-identical sampling).
//
// Performance contract:
//   - Zero prefill overhead (never invoked during prompt prefill).
//   - Zero heap allocations on the hot decode path; O(K) with K <= 128 (~0.5-1.5 us/token on CPU).
//   - Opt-in (OFF by default via STRATA_INK_LOOP_GUARD); default path stays byte-identical.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace strata::core {

enum class InkLoopGuardAction : uint8_t {
    None = 0,
    DampCollapse = 1,
    SharpenDrift = 2,
    EarlyExit = 3,
    ProjectiveOrtho = 4,
};

enum class InkOutputOrthoMode : uint8_t {
    Off = 0,   // Disabled (default, byte-identical path)
    Mean = 1,  // Projective gauge zero-sum hyperplane: <v', 1> = 0
    Prev = 2,  // Orthogonal to previous output vector on shared support: <v', v_{t-1}> = 0
    Loop = 3,  // Orthogonal to EMA loop-attractor vector on shared support: <v', u_ema> = 0
};

struct InkLoopGuardConfig {
    bool enabled = false;
    float h_floor = 0.08f;          // Low-entropy collapse floor (normalized in [0, 1])
    float h_ceil = 0.82f;           // High-entropy chaotic drift ceiling (normalized in [0, 1])
    float curvature_cap = 0.28f;    // Max |Delta^2 H_t| before drift damping engages
    float margin_floor = 0.88f;     // Top-2 margin above which low-entropy collapse is confirmed
    float ema_alpha = 0.15f;        // EMA smoothing for baseline entropy
    float kp_collapse = 0.85f;      // Proportional temperature lift on low-entropy collapse
    float kd_drift = 1.15f;         // Exponential contractive sharpening on high-entropy drift
    float kc_curv = 0.65f;          // Curvature damping coefficient on |Delta^2 H_t| spikes
    float rep_gamma = 2.25f;        // Targeted logit damping on detected cyclic token
    float temp_min = 0.15f;         // Lower clamp for effective temperature
    float temp_max = 1.45f;         // Upper clamp for effective temperature
    int min_cycle_period = 4;       // Shortest repetition period P tracked
    int max_cycle_period = 64;      // Longest repetition period P tracked
    int drift_window = 3;           // Consecutive high-entropy/curvature steps before sharpening
    int early_exit_streak = 6;      // Consecutive severe collapse cycles before thinking early-exit
    bool allow_early_exit = true;   // Allow early exit when inside a hold_budget thinking block
    InkOutputOrthoMode ortho_mode = InkOutputOrthoMode::Off;  // Projective-geometry zero-inner-product mode
    float ortho_alpha = 1.0f;       // 1.0 = exact <v', u> = 0 orthogonal projection

    static InkOutputOrthoMode parse_ortho_mode(const std::string& v) noexcept {
        if (v == "mean" || v == "gauge" || v == "1") return InkOutputOrthoMode::Mean;
        if (v == "prev") return InkOutputOrthoMode::Prev;
        if (v == "loop" || v == "ema") return InkOutputOrthoMode::Loop;
        return InkOutputOrthoMode::Off;
    }

    static InkLoopGuardConfig preset(const std::string& name) noexcept {
        InkLoopGuardConfig c;
        if (name.empty() || name == "off" || name == "0") {
            c.enabled = false;
            return c;
        }
        c.enabled = true;
        if (name == "strict") {
            c.h_floor = 0.10f;
            c.h_ceil = 0.78f;
            c.curvature_cap = 0.22f;
            c.rep_gamma = 2.75f;
            c.early_exit_streak = 4;
        } else if (name == "elt") {
            // Aligned with zapabob/elastic-looped-transformer ILSD entropy floor & d2H curvature
            c.h_floor = 0.12f;
            c.h_ceil = 0.80f;
            c.curvature_cap = 0.20f;
            c.kd_drift = 1.30f;
            c.kc_curv = 0.85f;
            c.rep_gamma = 2.40f;
            c.early_exit_streak = 5;
        }
        // "auto" / "balanced" / "1" / "on" use the balanced struct defaults.
        return c;
    }

    static bool parse(const std::string& spec, InkLoopGuardConfig& out, std::string& err) {
        if (spec.empty() || spec == "off" || spec == "0") {
            out = InkLoopGuardConfig{};
            return true;
        }
        if (spec == "auto" || spec == "balanced" || spec == "on" || spec == "1" ||
            spec == "strict" || spec == "elt") {
            out = preset(spec);
            return true;
        }
        InkLoopGuardConfig c = preset("auto");
        size_t i = 0;
        while (i < spec.size()) {
            size_t j = spec.find(',', i);
            if (j == std::string::npos) j = spec.size();
            const std::string kv = spec.substr(i, j - i);
            const size_t eq = kv.find('=');
            const std::string k = kv.substr(0, eq);
            const std::string v = (eq == std::string::npos) ? "" : kv.substr(eq + 1);
            if (k == "preset") { c = preset(v); }
            else if (k == "h_floor") c.h_floor = static_cast<float>(std::atof(v.c_str()));
            else if (k == "h_ceil") c.h_ceil = static_cast<float>(std::atof(v.c_str()));
            else if (k == "curv_cap") c.curvature_cap = static_cast<float>(std::atof(v.c_str()));
            else if (k == "margin") c.margin_floor = static_cast<float>(std::atof(v.c_str()));
            else if (k == "ema") c.ema_alpha = static_cast<float>(std::atof(v.c_str()));
            else if (k == "kp") c.kp_collapse = static_cast<float>(std::atof(v.c_str()));
            else if (k == "kd") c.kd_drift = static_cast<float>(std::atof(v.c_str()));
            else if (k == "kc") c.kc_curv = static_cast<float>(std::atof(v.c_str()));
            else if (k == "rep_gamma") c.rep_gamma = static_cast<float>(std::atof(v.c_str()));
            else if (k == "tmin") c.temp_min = static_cast<float>(std::atof(v.c_str()));
            else if (k == "tmax") c.temp_max = static_cast<float>(std::atof(v.c_str()));
            else if (k == "drift_win") c.drift_window = std::atoi(v.c_str());
            else if (k == "exit_streak") c.early_exit_streak = std::atoi(v.c_str());
            else if (k == "early_exit") c.allow_early_exit = (std::atoi(v.c_str()) != 0);
            else if (k == "ortho") c.ortho_mode = parse_ortho_mode(v);
            else if (k == "ortho_alpha") c.ortho_alpha = std::clamp(static_cast<float>(std::atof(v.c_str())), 0.0f, 1.0f);
            else {
                err = "unknown loop-guard key: " + k;
                return false;
            }
            i = j + 1;
        }
        if (!(c.h_floor >= 0.0f && c.h_floor < c.h_ceil && c.h_ceil <= 1.0f)) {
            err = "loop-guard requires 0 <= h_floor < h_ceil <= 1";
            return false;
        }
        if (!(c.temp_min > 0.0f && c.temp_min <= c.temp_max)) {
            err = "loop-guard requires 0 < tmin <= tmax";
            return false;
        }
        if (c.drift_window < 1) c.drift_window = 1;
        if (c.early_exit_streak < 1) c.early_exit_streak = 1;
        out = c;
        return true;
    }
};

struct InkLoopGuardStepResult {
    InkLoopGuardAction action = InkLoopGuardAction::None;
    float norm_entropy = 0.0f;
    float top2_margin = 0.0f;
    float d2_entropy = 0.0f;
    float effective_temp = 0.0f;
    float ortho_residual_dot = 0.0f;
    int detected_period = 0;
    int32_t damped_token = -1;
    bool request_early_exit = false;
};

struct InkLoopGuardStats {
    uint64_t tokens_observed = 0;
    uint64_t collapse_interventions = 0;
    uint64_t drift_interventions = 0;
    uint64_t early_exits = 0;
    uint64_t ortho_projections = 0;
};

class InkLoopEntropyGuard {
public:
    static constexpr size_t kRingSize = 256;
    static constexpr size_t kRingMask = kRingSize - 1;
    static constexpr int kMaxCand = 128;

    explicit InkLoopEntropyGuard(const InkLoopGuardConfig& cfg = {}) noexcept : cfg_(cfg) {}

    void configure(const InkLoopGuardConfig& cfg) noexcept { cfg_ = cfg; }
    const InkLoopGuardConfig& config() const noexcept { return cfg_; }
    bool enabled() const noexcept {
        return cfg_.enabled || cfg_.ortho_mode != InkOutputOrthoMode::Off;
    }
    const InkLoopGuardStats& stats() const noexcept { return stats_; }

    void reset() noexcept {
        ring_len_ = 0;
        ring_pos_ = 0;
        h_prev1_ = 0.0f;
        h_prev2_ = 0.0f;
        h_ema_ = 0.0f;
        h_count_ = 0;
        collapse_streak_ = 0;
        drift_streak_ = 0;
        ref_len_ = 0;
    }

    // Record a committed generated token into the fixed-size ring buffer (O(1), zero alloc).
    void observe_token(int32_t tok) noexcept {
        ring_[ring_pos_] = tok;
        ring_pos_ = (ring_pos_ + 1) & kRingMask;
        if (ring_len_ < kRingSize) ++ring_len_;
    }

    // Evaluate top-K candidate logits (K <= 128, sorted descending) and apply contractive
    // feedback in-place ONLY when entropy collapse+cycle or chaotic drift is detected.
    // In the normal regime, `cand_val` and `out.effective_temp` are untouched (0.0 KL).
    InkLoopGuardStepResult stabilize_candidates(
        float* cand_val,
        int32_t* cand_idx,
        int K,
        float base_temp,
        bool in_thinking_budget) noexcept {
        InkLoopGuardStepResult res;
        res.effective_temp = base_temp;
        if (!enabled() || K < 2 || cand_val == nullptr || cand_idx == nullptr) {
            return res;
        }
        const int n = std::min(K, kMaxCand);

        // 0. Optional projective-geometry zero-inner-product projection: <v', u> = 0.
        if (cfg_.ortho_mode != InkOutputOrthoMode::Off && cfg_.ortho_alpha > 0.0f) {
            res.ortho_residual_dot = apply_projective_ortho(cand_val, cand_idx, n);
            ++stats_.ortho_projections;
            if (!cfg_.enabled) {
                res.action = InkLoopGuardAction::ProjectiveOrtho;
                return res;
            }
        }
        if (!cfg_.enabled) return res;
        const float eval_temp = (base_temp > 1e-4f) ? base_temp : 1.0f;

        // 1. Single-pass truncated softmax over top-n candidates (stack buffer, ~200 ns).
        std::array<float, kMaxCand> probs{};
        const float z0 = cand_val[0];
        float sum = 0.0f;
        for (int i = 0; i < n; ++i) {
            const float x = (cand_val[i] - z0) / eval_temp;
            const float e = (x > -80.0f) ? std::exp(x) : 0.0f;
            probs[static_cast<size_t>(i)] = e;
            sum += e;
        }
        if (!(sum > 0.0f) || !std::isfinite(sum)) return res;

        const float inv_sum = 1.0f / sum;
        float h = 0.0f;
        for (int i = 0; i < n; ++i) {
            const float p = probs[static_cast<size_t>(i)] * inv_sum;
            probs[static_cast<size_t>(i)] = p;
            if (p > 1e-12f) h -= p * std::log(p);
        }
        const float norm_h = std::clamp(h / std::log(static_cast<float>(n)), 0.0f, 1.0f);
        const float margin = std::clamp(probs[0] - probs[1], 0.0f, 1.0f);

        // 2. Second-order discrete entropy curvature d2H_t = H_t - 2*H_{t-1} + H_{t-2}.
        float d2h = 0.0f;
        if (h_count_ >= 2) {
            d2h = norm_h - 2.0f * h_prev1_ + h_prev2_;
        }
        h_ema_ = (h_count_ == 0) ? norm_h : (1.0f - cfg_.ema_alpha) * h_ema_ + cfg_.ema_alpha * norm_h;
        h_prev2_ = h_prev1_;
        h_prev1_ = norm_h;
        ++h_count_;
        ++stats_.tokens_observed;

        res.norm_entropy = norm_h;
        res.top2_margin = margin;
        res.d2_entropy = d2h;

        // 3. O(1)-amortized cycle detection against the ring buffer (4-gram suffix match).
        int32_t cyclic_tok = -1;
        const int period = detect_cycle_period(cand_idx[0], cyclic_tok);
        res.detected_period = period;

        // 4. Mode 1: Low-entropy collapse + cyclic repetition.
        const bool is_low_entropy_cycle =
            (period > 0) && (norm_h <= cfg_.h_floor || margin >= cfg_.margin_floor);
        if (is_low_entropy_cycle) {
            ++collapse_streak_;
            drift_streak_ = 0;

            if (cfg_.allow_early_exit && in_thinking_budget &&
                collapse_streak_ >= cfg_.early_exit_streak) {
                res.action = InkLoopGuardAction::EarlyExit;
                res.request_early_exit = true;
                ++stats_.early_exits;
                return res;
            }

            // Targeted logit damping ONLY on the cyclic token in cand_idx[0..n-1].
            const float penalty = cfg_.rep_gamma * static_cast<float>(std::min(collapse_streak_, 4));
            int damped_pos = -1;
            for (int i = 0; i < n; ++i) {
                if (cand_idx[i] == cyclic_tok) {
                    cand_val[i] -= penalty;
                    res.damped_token = cyclic_tok;
                    damped_pos = i;
                    break;
                }
            }
            // Keep (cand_val, cand_idx) paired and sorted descending (single bubble pass, O(n)).
            if (damped_pos >= 0) {
                for (int i = damped_pos; i + 1 < n; ++i) {
                    if (cand_val[i] < cand_val[i + 1]) {
                        std::swap(cand_val[i], cand_val[i + 1]);
                        std::swap(cand_idx[i], cand_idx[i + 1]);
                    } else {
                        break;
                    }
                }
            }
            if (base_temp > 0.0f) {
                const float deficit = std::max(0.0f, cfg_.h_floor - norm_h);
                const float lift = 1.0f + cfg_.kp_collapse * deficit + 0.08f * static_cast<float>(std::min(collapse_streak_, 4));
                res.effective_temp = std::clamp(base_temp * lift, cfg_.temp_min, cfg_.temp_max);
            }
            res.action = InkLoopGuardAction::DampCollapse;
            ++stats_.collapse_interventions;
            return res;
        }
        collapse_streak_ = 0;

        // 5. Mode 2: High-entropy chaotic drift or sustained |Delta^2 H| spike.
        const float excess_h = std::max(0.0f, norm_h - cfg_.h_ceil);
        const float excess_c = std::max(0.0f, std::fabs(d2h) - cfg_.curvature_cap);
        if (excess_h > 0.0f || excess_c > 0.0f) {
            ++drift_streak_;
            if (drift_streak_ >= cfg_.drift_window && base_temp > 0.0f) {
                const float damp = std::exp(-(cfg_.kd_drift * excess_h + cfg_.kc_curv * excess_c));
                res.effective_temp = std::clamp(base_temp * damp, cfg_.temp_min, cfg_.temp_max);
                res.action = InkLoopGuardAction::SharpenDrift;
                ++stats_.drift_interventions;
                return res;
            }
        } else {
            drift_streak_ = 0;
        }

        // 6. Normal contractive regime: exact identity (0.0 KL, zero accuracy loss).
        return res;
    }

private:
    int32_t ring_back(size_t ago) const noexcept {
        // ago == 1 is the most recently committed token.
        return ring_[(ring_pos_ + kRingSize - ago) & kRingMask];
    }

    int detect_cycle_period(int32_t predicted_next, int32_t& out_cyclic_tok) const noexcept {
        const size_t min_p = static_cast<size_t>(std::max(2, cfg_.min_cycle_period));
        const size_t max_p = static_cast<size_t>(std::min<int>(cfg_.max_cycle_period, static_cast<int>(kRingSize / 2)));
        if (ring_len_ < min_p + 4) return 0;

        const int32_t prev1 = ring_back(1);
        const int32_t prev2 = ring_back(2);
        const int32_t prev3 = ring_back(3);

        const size_t limit = std::min(max_p, ring_len_ - 3);
        for (size_t p = min_p; p <= limit; ++p) {
            // Check if the candidate continues a period-p cycle (4-token exact match).
            if (ring_back(p) == predicted_next &&
                ring_back(p + 1) == prev1 &&
                ring_back(p + 2) == prev2 &&
                ring_back(p + 3) == prev3) {
                out_cyclic_tok = predicted_next;
                return static_cast<int>(p);
            }
        }
        return 0;
    }

    // Projective orthogonalization onto u^\perp: v' = v - alpha * (<v, u> / ||u||^2) * u.
    // When alpha == 1.0, enforces exact <v', u> = 0 in O(n) / O(n*m) with zero heap allocation.
    float apply_projective_ortho(float* cand_val, int32_t* cand_idx, int n) noexcept {
        if (cfg_.ortho_mode == InkOutputOrthoMode::Mean) {
            double sum = 0.0;
            for (int i = 0; i < n; ++i) sum += static_cast<double>(cand_val[i]);
            const double mean = sum / static_cast<double>(n);
            const double shift = static_cast<double>(cfg_.ortho_alpha) * mean;
            double res_dot = 0.0;
            for (int i = 0; i < n; ++i) {
                cand_val[i] = static_cast<float>(static_cast<double>(cand_val[i]) - shift);
                res_dot += static_cast<double>(cand_val[i]);
            }
            return static_cast<float>(res_dot);
        }

        // Prev / Loop modes: align reference vector u on shared candidate token IDs.
        std::array<float, kMaxCand> u{};
        double dot = 0.0;
        double norm2 = 0.0;
        if (ref_len_ > 0) {
            for (int i = 0; i < n; ++i) {
                const int32_t id = cand_idx[i];
                for (int j = 0; j < ref_len_; ++j) {
                    if (ref_idx_[static_cast<size_t>(j)] == id) {
                        const double uj = static_cast<double>(ref_val_[static_cast<size_t>(j)]);
                        u[static_cast<size_t>(i)] = static_cast<float>(uj);
                        dot += static_cast<double>(cand_val[i]) * uj;
                        norm2 += uj * uj;
                        break;
                    }
                }
            }
        }

        // Snapshot pre-projection vector to update reference state cleanly.
        std::array<float, kMaxCand> snap_val{};
        std::array<int32_t, kMaxCand> snap_idx{};
        for (int i = 0; i < n; ++i) {
            snap_val[static_cast<size_t>(i)] = cand_val[i];
            snap_idx[static_cast<size_t>(i)] = cand_idx[i];
        }

        double res_dot = 0.0;
        if (norm2 > 1e-12) {
            const double coeff = static_cast<double>(cfg_.ortho_alpha) * (dot / norm2);
            for (int i = 0; i < n; ++i) {
                const double ui = static_cast<double>(u[static_cast<size_t>(i)]);
                if (ui != 0.0) {
                    cand_val[i] = static_cast<float>(static_cast<double>(cand_val[i]) - coeff * ui);
                    res_dot += static_cast<double>(cand_val[i]) * ui;
                }
            }
            // Restore descending sort of (cand_val, cand_idx) via insertion sort (n <= 128, nearly sorted).
            for (int i = 1; i < n; ++i) {
                const float kv = cand_val[i];
                const int32_t ki = cand_idx[i];
                int j = i - 1;
                while (j >= 0 && cand_val[j] < kv) {
                    cand_val[j + 1] = cand_val[j];
                    cand_idx[j + 1] = cand_idx[j];
                    --j;
                }
                cand_val[j + 1] = kv;
                cand_idx[j + 1] = ki;
            }
        }

        // Update reference direction for the next step.
        if (cfg_.ortho_mode == InkOutputOrthoMode::Prev || ref_len_ == 0) {
            for (int i = 0; i < n; ++i) {
                ref_val_[static_cast<size_t>(i)] = snap_val[static_cast<size_t>(i)];
                ref_idx_[static_cast<size_t>(i)] = snap_idx[static_cast<size_t>(i)];
            }
            ref_len_ = n;
        } else {
            // Loop EMA blend on aligned support
            const float a = cfg_.ema_alpha;
            for (int i = 0; i < n; ++i) {
                const float prev_u = u[static_cast<size_t>(i)];
                ref_val_[static_cast<size_t>(i)] = (1.0f - a) * prev_u + a * snap_val[static_cast<size_t>(i)];
                ref_idx_[static_cast<size_t>(i)] = snap_idx[static_cast<size_t>(i)];
            }
            ref_len_ = n;
        }
        return static_cast<float>(res_dot);
    }

    InkLoopGuardConfig cfg_{};
    std::array<int32_t, kRingSize> ring_{};
    size_t ring_len_ = 0;
    size_t ring_pos_ = 0;
    float h_prev1_ = 0.0f;
    float h_prev2_ = 0.0f;
    float h_ema_ = 0.0f;
    uint32_t h_count_ = 0;
    int collapse_streak_ = 0;
    int drift_streak_ = 0;
    std::array<float, kMaxCand> ref_val_{};
    std::array<int32_t, kMaxCand> ref_idx_{};
    int ref_len_ = 0;
    InkLoopGuardStats stats_{};
};

}  // namespace strata::core
