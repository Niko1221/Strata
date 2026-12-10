#pragma once
// (Pie, UC Berkeley), STRATA_ADAPT_SWAPS_AUTO=1 (opt-in): the adaptive tier's swaps per round chosen
// online instead of a fixed --adapt-swaps.  A hill climb on the decode window time: hold a budget for `period` rounds,
// then try the next one up (x1.5); keep it while the mean window time is no worse than the best seen by more than `tol`,
// else step back and wait longer before trying again.  Bounds [lo, hi]; starts at --adapt-swaps.  Placement only.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace strata::program {

class SwapBudget {
public:
    static SwapBudget from_env(int start, int hi_cap) {
        SwapBudget b;
        const char* v = std::getenv("STRATA_ADAPT_SWAPS_AUTO");
        b.on_ = v != nullptr && v[0] == '1';
        b.fix_ = fix_from_env();
        b.cur_ = b.best_ = std::max(1, start);
        b.hi_ = std::max(b.cur_, hi_cap);
        if (b.on_)
            std::fprintf(stderr, "strata serve: STRATA_ADAPT_SWAPS_AUTO: swaps per round chosen online in [%d, %d], from %d\n",
                         b.lo_, b.hi_, b.cur_);
        return b;
    }
    bool on() const { return on_; }
    int swaps() const { return cur_; }

    /// STRATA_SWAP_BUDGET_FIX=1 (opt-in, default off; audit item C2): the climb's clock restarts at a request start (pause()) and the one blocking STRATA_PROMPT_TAIL round
    /// adds no sample - without it the first round of a request counts the idle time and the whole prompt read as `adapt_every` decode windows - AND an outlier guard inside
    /// the climb: a round whose per-window time is more than kClip x the running mean of the accepted ones is not a sample (an idle gap in the middle of a request, a stalled
    /// client), so it can neither inflate the baseline `best_ms_` (every later trial then "holds": the ratchet) nor sink a trial.  Placement only; unset: round_at is the code
    /// above, step for step.  (The separate dev switch STRATA_SWAP_BUDGET_CLOCK is not on this line: the clock fix here is part of STRATA_SWAP_BUDGET_FIX.)
    static bool fix_from_env() {
        const char* v = std::getenv("STRATA_SWAP_BUDGET_FIX");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }
    static bool clock_fix_from_env() { return fix_from_env(); }
    bool fix() const { return fix_; }
    int clipped() const { return clipped_; }
    /// The next round starts a new interval instead of adding the time since the last one (a request boundary).
    void pause() { started_ = false; }

    /// One adaptive round passed, covering `windows` decode windows.
    void round(int windows) {
        if (!on_) return;
        round_at(std::chrono::steady_clock::now(), windows);
    }

    /// The same with the clock given (the tests drive it).
    void round_at(std::chrono::steady_clock::time_point now, int windows) {
        if (!on_) return;
        if (started_) {
            const double iv = std::chrono::duration<double, std::milli>(now - t_).count();
            const int w = std::max(1, windows);
            if (fix_ && n_ok_ >= 4 && iv / w > kClip * ema_ms_) {
                ++clipped_;                                  // not a sample (STRATA_SWAP_BUDGET_FIX)
            } else {
                sum_ms_ += iv;
                win_ += w;
                if (fix_) { ema_ms_ = n_ok_ == 0 ? iv / w : 0.8 * ema_ms_ + 0.2 * (iv / w); ++n_ok_; }
            }
        }
        t_ = now;
        started_ = true;
        if (++rounds_ < period_) return;
        if (fix_ && win_ == 0) return;                       // every round of this period was clipped: decide on the next sample
        const double ms = sum_ms_ / std::max(1, win_);
        rounds_ = 0; sum_ms_ = 0; win_ = 0;
        if (best_ms_ <= 0 || cur_ == best_) {           // the held budget's measurement
            best_ms_ = best_ms_ <= 0 ? ms : (cur_ == best_ ? 0.5 * (best_ms_ + ms) : best_ms_);
        } else if (ms <= best_ms_ * (1.0 + tol_)) {     // the trial held: adopt it
            best_ = cur_;
            best_ms_ = ms;
            wait_ = 1;
        } else {                                        // the trial lost: back, and wait longer before the next one
            cur_ = best_;
            wait_ = std::min(wait_ * 2, 16);
            hold_ = wait_;
            return;
        }
        if (hold_ > 0) { --hold_; return; }
        const int next = std::min(hi_, std::max(cur_ + 1, cur_ * 3 / 2));
        if (next != cur_) cur_ = next;                  // the next trial
    }

private:
    static constexpr double kClip = 4.0;
    bool on_ = false, started_ = false, fix_ = false;
    int n_ok_ = 0, clipped_ = 0;
    double ema_ms_ = 0;
    int cur_ = 32, best_ = 32, lo_ = 8, hi_ = 192;
    int period_ = 32, rounds_ = 0, win_ = 0, wait_ = 1, hold_ = 0;
    double sum_ms_ = 0, best_ms_ = 0, tol_ = 0.01;
    std::chrono::steady_clock::time_point t_{};
};

}  // namespace strata::program
