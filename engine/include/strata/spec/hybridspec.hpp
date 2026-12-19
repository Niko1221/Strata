#pragma once
// include/strata/spec/hybridspec.hpp
//
// Opt-in throughput-aware dynamic verify-window controller for hybrid GDN-MoE
// speculative decoding with DFlash2 (inspired by HybridSpec, arXiv:2611.04055:
// renewal-reward / Dinkelbach optimization).
//
// Instead of a static cumulative-probability cutoff (--draft-conf) or hardcoded
// per-card lookup tables, this controller:
//   1. Tracks the non-linear per-width round latency curve T(W) (W = 1..cap),
//      seeded from post-capture startup warm-up runs and refined via an
//      outlier-clamped EMA. Measured widths are preserved verbatim (so genuine
//      non-monotone tensor-core crossovers where a wider tile is faster are not
//      erased), while unmeasured widths use a smooth monotone fallback estimate.
//   2. Online-calibrates DFlash2's raw selector probabilities into empirical
//      conditional acceptance probabilities p_hat(dprob) via 10 smoothed bins.
//   3. Tracks live workload throughput R = ema_tok / ema_ms and chooses:
//         W* = argmax_{W in 1..cap} ( E_cal[tokens(W)] - R * T(W) )
//      (Dinkelbach's theorem for maximizing long-run renewal-reward throughput).
//
// Draft policy only: target verification and sampling are untouched, so greedy
// outputs stay bit-identical to stock Strata.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::spec {

class HybridSpecController {
public:
    static constexpr int kMaxW = 16;
    static constexpr int kBins = 10;

    HybridSpecController() { reset(); }

    void reset() {
        for (int w = 0; w <= kMaxW; ++w) {
            t_ms_[w] = 0.0;
            t_n_[w] = 0;
        }
        // Gentle Beta prior slightly below diagonal (typical DFlash2 calibration),
        // weight = 10 so real workload rounds dominate within ~20-40 steps.
        static constexpr double kPriorP[kBins] = {
            0.03, 0.08, 0.18, 0.27, 0.37, 0.48, 0.57, 0.67, 0.78, 0.94
        };
        static constexpr double kPriorW = 10.0;
        for (int b = 0; b < kBins; ++b) {
            bin_acc_[b] = kPriorP[b] * kPriorW;
            bin_tot_[b] = kPriorW;
        }
        ema_tok_ = 2.30;
        ema_ms_ = 10.70;
        total_rounds_ = 0;
        w_hist_.fill(0);
    }

    /// Seed T(w) from a steady-state post-capture warm-up run of width w.
    /// Repeated seeds for the same width keep the minimum to reject cold stalls.
    void seed_width(int w, double ms) {
        if (w < 1 || w > kMaxW || !std::isfinite(ms) || ms <= 0.1 || ms > 500.0) return;
        if (t_n_[w] == 0) {
            t_ms_[w] = ms;
            t_n_[w] = 1;
        } else {
            t_ms_[w] = std::min(t_ms_[w], ms);
        }
        if (w == 1 && total_rounds_ == 0) {
            ema_ms_ = std::max(1.0, t_ms_[1] * 1.25);
        }
    }

    /// Effective latency T(w) in ms: returns exact measured/EMA value when observed,
    /// or a smooth fallback estimate for unmeasured widths without altering measured entries.
    double t_ms(int w) const {
        if (w < 1 || w > kMaxW) return 0.0;
        if (t_n_[w] > 0) return t_ms_[w];

        int lo = 0;
        for (int i = w - 1; i >= 1; --i) {
            if (t_n_[i] > 0) { lo = i; break; }
        }
        int hi = 0;
        for (int i = w + 1; i <= kMaxW; ++i) {
            if (t_n_[i] > 0) { hi = i; break; }
        }
        if (lo > 0 && hi > 0) {
            const double frac = (double) (w - lo) / (double) (hi - lo);
            return t_ms_[lo] + frac * (t_ms_[hi] - t_ms_[lo]);
        }
        if (lo > 0) {
            return t_ms_[lo] + 1.15 * (double) (w - lo);
        }
        if (hi > 0) {
            return std::max(0.5, t_ms_[hi] - 1.15 * (double) (hi - w));
        }
        return 8.0 + 1.15 * (double) (w - 1);
    }

    /// Interpolated empirical conditional acceptance probability for raw dprob in [0, 1].
    double calibrated_prob(double raw_p) const {
        const double p = std::clamp(std::isfinite(raw_p) ? raw_p : 0.0, 0.0, 0.9999);
        const double x = p * (double) kBins - 0.5;
        const int i0 = std::clamp((int) std::floor(x), 0, kBins - 2);
        const double frac = std::clamp(x - (double) i0, 0.0, 1.0);
        const double p0 = bin_acc_[i0] / std::max(1.0, bin_tot_[i0]);
        const double p1 = bin_acc_[i0 + 1] / std::max(1.0, bin_tot_[i0 + 1]);
        return std::clamp(p0 * (1.0 - frac) + p1 * frac, 0.005, 0.995);
    }

    /// Choose verify width W* in [1, min(cap, kMaxW, dprob_n + 1)] maximizing E_cal[tokens(W)] - R * T(W).
    int choose(const float* dprob, int dprob_n, int cap) const {
        if (dprob == nullptr || dprob_n <= 0 || cap <= 1) return 1;
        const int max_w = std::min({cap, kMaxW, dprob_n + 1});
        // Running throughput R in tokens / ms (clamped to avoid startup oscillation).
        const double R = std::clamp(ema_tok_ / std::max(1.0, ema_ms_), 0.02, 2.0);

        int best_w = 1;
        double best_score = 1.0 - R * t_ms(1);
        double e_tok = 1.0;
        double chain = 1.0;

        for (int w = 2; w <= max_w; ++w) {
            const double pk = calibrated_prob((double) dprob[w - 2]);
            chain *= pk;
            e_tok += chain;
            const double score = e_tok - R * t_ms(w);
            if (score > best_score) {
                best_score = score;
                best_w = w;
            }
        }
        return best_w;
    }

    /// Update per-width latency T(W) for executed width w, live R, and empirical probability
    /// calibration over the available prefix dprob[0..min(w - 1, dprob_n) - 1].
    void observe(int w, int accepted, const float* dprob, int dprob_n, double round_ms) {
        if (w < 1 || w > kMaxW) return;
        const int acc = std::clamp(accepted, 0, w - 1);
        ++total_rounds_;
        ++w_hist_[w];

        // 1. Update T(w) with outlier clamping so one OS/cache stall cannot poison T(w).
        if (std::isfinite(round_ms) && round_ms > 0.2 && round_ms < 250.0) {
            if (t_n_[w] == 0) {
                t_ms_[w] = round_ms;
                t_n_[w] = 1;
            } else if (round_ms <= 2.2 * t_ms_[w] && round_ms >= 0.45 * t_ms_[w]) {
                const double alpha = t_n_[w] < 16 ? 0.15 : 0.06;
                t_ms_[w] = (1.0 - alpha) * t_ms_[w] + alpha * round_ms;
                ++t_n_[w];
            }

            // 2. Update live workload throughput R = ema_tok / ema_ms.
            const double r_alpha = 0.04;
            ema_tok_ = (1.0 - r_alpha) * ema_tok_ + r_alpha * (double) (acc + 1);
            ema_ms_ = (1.0 - r_alpha) * ema_ms_ + r_alpha * std::min(round_ms, 2.2 * t_ms(w));
        }

        // 3. Update conditional acceptance calibration for every draft position reached and available.
        const int n_drafts = std::min(w - 1, std::max(0, dprob_n));
        if (dprob != nullptr && n_drafts > 0) {
            const int reached = std::min(acc + 1, n_drafts);
            for (int j = 0; j < reached; ++j) {
                const double raw = std::isfinite((double) dprob[j]) ? (double) dprob[j] : 0.0;
                const int b = std::clamp((int) (std::clamp(raw, 0.0, 0.9999) * kBins), 0, kBins - 1);
                constexpr double kMaxWeight = 400.0;
                if (bin_tot_[b] >= kMaxWeight) {
                    bin_acc_[b] *= 0.98;
                    bin_tot_[b] *= 0.98;
                }
                bin_tot_[b] += 1.0;
                if (j < acc) bin_acc_[b] += 1.0;
            }
        }
    }

    double rate_tps() const { return 1000.0 * ema_tok_ / std::max(1.0, ema_ms_); }
    int64_t rounds() const { return total_rounds_; }
    int64_t width_count(int w) const { return (w >= 1 && w <= kMaxW) ? w_hist_[w] : 0; }

    void log_summary(int cap) const {
        const int max_w = std::min(cap, kMaxW);
        std::fprintf(stderr, "strata hybridspec: rounds=%lld R=%.1f tok/s T_ms=[",
                     (long long) total_rounds_, rate_tps());
        for (int w = 1; w <= max_w; ++w)
            std::fprintf(stderr, "%s%d:%.2f", w == 1 ? "" : " ", w, t_ms(w));
        std::fprintf(stderr, "] hist=[");
        bool first = true;
        for (int w = 1; w <= max_w; ++w) {
            if (w_hist_[w] > 0) {
                std::fprintf(stderr, "%s%d:%lld", first ? "" : " ", w, (long long) w_hist_[w]);
                first = false;
            }
        }
        std::fprintf(stderr, "]\n");
    }

private:
    std::array<double, kMaxW + 1> t_ms_{};
    std::array<int, kMaxW + 1> t_n_{};
    std::array<double, kBins> bin_acc_{};
    std::array<double, kBins> bin_tot_{};
    std::array<int64_t, kMaxW + 1> w_hist_{};
    double ema_tok_ = 2.3;
    double ema_ms_ = 10.7;
    int64_t total_rounds_ = 0;
};

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
inline bool hybridspec_env_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HYBRIDSPEC");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return on;
}

inline bool hybridspec_log_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HYBRIDSPEC_LOG");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return on;
}
#ifdef _MSC_VER
#pragma warning(pop)
#endif

}  // namespace strata::spec
