#pragma once
// STRATA_ADAPT_COST_GUARD (opt-in, default off; code lead A of the IQ3_S work): a cost-aware guard on the adaptive tier's swaps.
//
// Why: in the resident RAM mode (IQ3_S: 2.05 MB experts, ~6.9k of 24.6k in the GPU cache) a tier round is synchronous - GPU->RAM
// copy-back into an exchange buffer, RAM->GPU copy, host memcpy commit - and holds the host 13-33 ms (DECODE_TIMING "adapt wait" +
// "adapt join"), against 1-2 ms on the IQ2_XS arena.  STRATA_ADAPT_SWAPS_AUTO's climb looks only at the total window time and is
// blind to what a round costs against what it saves, so the tier can cost more than it earns.
//
// What: a pure state machine, no clock and no GPU.  The decode loop feeds it, per steady decode window, three host numbers it already
// measures (window ms, the tier's wait + join ms inside it, the verifier's per-layer host ms = CPU-expert work, ms_pool) and asks
// it once per round (when the round is posted) for the budget cap and the round period to use:
//   (a) share cap: the tier's cost over the cycle (the windows between two rounds) is held to <= STRATA_ADAPT_COST_SHARE percent
//       (default 5) of the window time: the swap budget is cut in proportion (cost grows about linearly with the swaps), never
//       below `lo`; when it is already at `lo` and the share is still over, the round period is doubled (up to x8).
//       Hysteresis: the cap is relaxed (x1.25) only below half the target.
//   (b) benefit rule: the tier's benefit is the fall of the CPU-expert ms per window from one cycle to the next (smoothed over two
//       cycles; a swap's gain lasts, so it is worth `horizon` windows).  A cycle whose benefit does not cover its cost, twice in a
//       row, doubles the period (up to x8): the placement has converged, more rounds only pay.  A benefit above twice the cost halves
//       it again.  A rise of the CPU-expert ms (the routing moved: a new topic) resets the period to 1 at once.
//   (c) the per-request line "adaptive tier: budget B, every N, cost X ms/window = Y%".
// Mode 1 acts in the resident RAM mode only (the arena's rounds cost 1-2 ms and its gains are kept as they are); mode 2 acts in every
// mode.  Mode 0 (unset): active() is false, the decode loop never calls window()/round() and cap() = INT_MAX, mult() = 1.
// Placement / timing only: the same experts are computed, the output is unchanged.
#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace strata::program {

class AdaptCostGuard {
public:
    struct Cfg {
        int mode = 0;            // 0 off, 1 resident RAM mode only, 2 every mode
        double share = 0.05;     // target share of the window time (fraction)
        int lo = 8;              // the budget is never cut below this
        int mult_max = 8;        // the period is never lengthened beyond x this
        double horizon = 256.0;  // windows a swap's gain is credited for
    };
    struct Decision {
        int cap = INT_MAX;       // swaps cap for the coming round (INT_MAX: none)
        int mult = 1;            // round period multiplier
        double cost_ms = 0;      // the closed cycle's tier cost, ms
        double cost_pw = 0;      // ... per window
        double share = 0;        // ... as a fraction of the window time
        double benefit_ms = 0;   // the credited benefit, ms
        const char* why = "";    // "", "share", "share-period", "relax", "benefit", "benefit-relax", "drift"
        bool changed = false;
    };

    // ---- pure helpers (tested one by one)
    static int parse_mode(const char* v) { return v != nullptr && v[0] >= '1' && v[0] <= '2' && v[1] == '\0' ? v[0] - '0' : 0; }
    /// STRATA_ADAPT_COST_SHARE: percent, (0, 50]; anything else is the default 5.
    static double parse_share(const char* v) {
        if (v == nullptr || v[0] == '\0') return 0.05;
        char* e = nullptr;
        const double p = std::strtod(v, &e);
        return (e != v && *e == '\0' && p > 0.0 && p <= 50.0) ? p / 100.0 : 0.05;
    }
    /// The budget that brings a cost of `share` down to `target`, the cost taken as proportional to the swaps; at least `lo`, strictly below `budget`
    /// (when `budget` > lo).
    static int cap_for_share(int budget, double share, double target, int lo) {
        if (share <= target || budget <= lo) return std::max(budget, lo);
        const int c = (int) ((double) budget * target / share);
        return std::max(lo, std::min(c, budget - 1));
    }
    static std::string line(int budget, int every, double cost_pw, double share) {
        char b[160];
        std::snprintf(b, sizeof b, "adaptive tier: budget %d, every %d, cost %.2f ms/window = %.1f%%", budget, every, cost_pw, 100.0 * share);
        return b;
    }

    static Cfg cfg_from_env() {
        Cfg c;
        c.mode = parse_mode(std::getenv("STRATA_ADAPT_COST_GUARD"));
        c.share = parse_share(std::getenv("STRATA_ADAPT_COST_SHARE"));
        return c;
    }
    static AdaptCostGuard from_env() { return AdaptCostGuard(cfg_from_env()); }
    AdaptCostGuard() {}
    explicit AdaptCostGuard(const Cfg& c) : c_(c) {}

    bool on() const { return c_.mode > 0; }
    /// The guard acts in this mode of the tier (`resident`: the resident RAM mode)?
    bool active(bool resident) const { return c_.mode == 2 || (c_.mode == 1 && resident); }
    const Cfg& cfg() const { return c_; }
    int cap() const { return cap_ > 0 ? cap_ : INT_MAX; }
    int mult() const { return std::max(mult_share_, mult_ben_); }

    /// A request starts: its totals restart, the period goes back to 1 (a new prompt moves the routing), the learned cap stays.
    void request_begin() {
        req_n_ = 0; req_win_ = req_adapt_ = 0;
        cyc_n_ = 0; cyc_win_ = cyc_adapt_ = cyc_pool_ = 0;
        have_prev_ = false; gain_ema_ = 0; have_gain_ = false; lose_ = 0;
        mult_share_ = mult_ben_ = 1;
    }
    /// One steady decode window (not a first / merged one): its total ms, the tier's wait + join ms inside it, the verifier's per-layer host ms.
    void window(double win_ms, double adapt_ms, double pool_ms) {
        ++cyc_n_; cyc_win_ += win_ms; cyc_adapt_ += adapt_ms; cyc_pool_ += pool_ms;
        ++req_n_; req_win_ += win_ms; req_adapt_ += adapt_ms;
    }
    long long request_windows() const { return req_n_; }
    double request_cost_pw() const { return req_n_ > 0 ? req_adapt_ / (double) req_n_ : 0.0; }
    double request_share() const { return req_win_ > 0 ? req_adapt_ / req_win_ : 0.0; }

    /// A round is posted: close the cycle.  `requested` is the budget the round would take without the guard.
    Decision round(int requested) {
        Decision d;
        d.cap = cap();
        d.mult = mult();
        if (cyc_n_ < 2 || cyc_win_ <= 0) return d;           // too little to judge: keep going, the cycle stays open
        const double target = c_.share;
        d.cost_ms = cyc_adapt_;
        d.cost_pw = cyc_adapt_ / (double) cyc_n_;
        d.share = cyc_adapt_ / cyc_win_;
        const double pool_cur = cyc_pool_ / (double) cyc_n_;
        bool drift = false;
        if (have_prev_) {
            if (pool_cur > pool_prev_ * 1.15 + 0.5) {        // the CPU-expert work rose: the routing moved
                drift = true;
                gain_ema_ = 0; have_gain_ = false; lose_ = 0;
                if (mult_ben_ != 1) { mult_ben_ = 1; d.why = "drift"; }
            } else {
                const double gain = pool_prev_ - pool_cur;
                gain_ema_ = have_gain_ ? 0.5 * gain_ema_ + 0.5 * gain : gain;
                have_gain_ = true;
            }
        }
        d.benefit_ms = std::max(0.0, gain_ema_) * c_.horizon;
        // (b) the benefit against the cost
        if (have_prev_ && have_gain_ && !drift) {
            if (d.benefit_ms < d.cost_ms) {
                if (++lose_ >= 2) {
                    lose_ = 0;
                    if (mult_ben_ < c_.mult_max) { mult_ben_ = std::min(c_.mult_max, mult_ben_ * 2); d.why = "benefit"; }
                }
            } else {
                lose_ = 0;
                if (d.benefit_ms > 2.0 * d.cost_ms && mult_ben_ > 1) { mult_ben_ /= 2; d.why = "benefit-relax"; }
            }
        }
        // (a) the share cap
        const int eff = std::min(std::max(1, requested), cap());
        if (d.share > target * 1.1) {
            if (eff > c_.lo) { cap_ = cap_for_share(eff, d.share, target, c_.lo); d.why = "share"; }
            else if (mult_share_ < c_.mult_max) { mult_share_ = std::min(c_.mult_max, mult_share_ * 2); d.why = "share-period"; }
        } else if (d.share < 0.5 * target) {
            if (mult_share_ > 1) { mult_share_ /= 2; d.why = "relax"; }
            else if (cap_ > 0) {
                cap_ = cap_ + cap_ / 4 + 1;
                if (cap_ >= requested) cap_ = 0;
                d.why = "relax";
            }
        }
        pool_prev_ = pool_cur;
        have_prev_ = true;
        cyc_n_ = 0; cyc_win_ = cyc_adapt_ = cyc_pool_ = 0;
        d.cap = cap();
        d.mult = mult();
        d.changed = d.why[0] != '\0';
        return d;
    }

private:
    Cfg c_;
    int cap_ = 0;                                           // 0: no cap
    int mult_share_ = 1, mult_ben_ = 1;
    int cyc_n_ = 0, lose_ = 0;
    long long req_n_ = 0;
    double cyc_win_ = 0, cyc_adapt_ = 0, cyc_pool_ = 0, req_win_ = 0, req_adapt_ = 0;
    double pool_prev_ = 0, gain_ema_ = 0;
    bool have_prev_ = false, have_gain_ = false;
};

}  // namespace strata::program
