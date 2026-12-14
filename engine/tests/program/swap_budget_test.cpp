// STRATA_ADAPT_SWAPS_AUTO (base): the swaps-per-round climb in
// include/strata/program/swap_budget.hpp.  No GPU, no engine.
//   1. with the switch set, SwapBudget gives the same swaps() after every round as a frozen copy of the climb (RefBudget
//      below), over random window times, and the comparison is not vacuous (the climb moves)
//   2. switch unset: round_at does nothing and swaps() stays the start
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "strata/program/swap_budget.hpp"

using strata::program::SwapBudget;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

static void set_env(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v == nullptr ? "" : v);
#else
    if (v == nullptr) unsetenv(k); else setenv(k, v, 1);
#endif
}

// ---- a frozen copy of SwapBudget's climb as it was as ported (the clock given, as round_at does) ----
class RefBudget {
public:
    RefBudget(int start, int hi_cap) { cur_ = best_ = std::max(1, start); hi_ = std::max(cur_, hi_cap); }
    int swaps() const { return cur_; }
    void round_at(std::chrono::steady_clock::time_point now, int windows) {
        if (started_) {
            sum_ms_ += std::chrono::duration<double, std::milli>(now - t_).count();
            win_ += std::max(1, windows);
        }
        t_ = now;
        started_ = true;
        if (++rounds_ < period_) return;
        const double ms = sum_ms_ / std::max(1, win_);
        rounds_ = 0; sum_ms_ = 0; win_ = 0;
        if (best_ms_ <= 0 || cur_ == best_) {
            best_ms_ = best_ms_ <= 0 ? ms : (cur_ == best_ ? 0.5 * (best_ms_ + ms) : best_ms_);
        } else if (ms <= best_ms_ * (1.0 + tol_)) {
            best_ = cur_;
            best_ms_ = ms;
            wait_ = 1;
        } else {
            cur_ = best_;
            wait_ = std::min(wait_ * 2, 16);
            hold_ = wait_;
            return;
        }
        if (hold_ > 0) { --hold_; return; }
        const int next = std::min(hi_, std::max(cur_ + 1, cur_ * 3 / 2));
        if (next != cur_) cur_ = next;
    }
private:
    bool started_ = false;
    int cur_ = 32, best_ = 32, hi_ = 192;
    int period_ = 32, rounds_ = 0, win_ = 0, wait_ = 1, hold_ = 0;
    double sum_ms_ = 0, best_ms_ = 0, tol_ = 0.01;
    std::chrono::steady_clock::time_point t_{};
};

using Clock = std::chrono::steady_clock;
static Clock::time_point at_ms(double ms) {
    return Clock::time_point(std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double, std::milli>(ms)));
}

int main() {
    // ---- 1. the climb equals the frozen copy
    {
        set_env("STRATA_ADAPT_SWAPS_AUTO", "1");
        SwapBudget nb = SwapBudget::from_env(32, 96);
        CHECK(nb.on());
        RefBudget rb(32, 96);
        std::mt19937 g(99);
        std::uniform_real_distribution<double> ms(20.0, 90.0);
        double t = 0;
        int differs = 0, moves = 0, last = nb.swaps();
        for (int i = 0; i < 20000; ++i) {
            t += ms(g);
            const int w = 1 + (int) (g() % 4);
            nb.round_at(at_ms(t), w);
            rb.round_at(at_ms(t), w);
            if (nb.swaps() != rb.swaps()) ++differs;
            if (nb.swaps() != last) { ++moves; last = nb.swaps(); }
        }
        CHECK(differs == 0);
        CHECK(moves > 3);   // the comparison is not vacuous: the old climb moves on this input
        // switch off: round_at does nothing and swaps() stays the start
        set_env("STRATA_ADAPT_SWAPS_AUTO", nullptr);
        SwapBudget off = SwapBudget::from_env(32, 96);
        off.round_at(at_ms(1.0), 1);
        off.round_at(at_ms(900000.0), 1);
        CHECK(!off.on() && off.swaps() == 32);
    }
    // ---- STRATA_SWAP_BUDGET_FIX (audit C2): the old clock ratchets, the fixed one does not.
    // A resident-mode model: a round at budget b costs 40 + 0.4 b ms a window and the swaps buy nothing (the worst case of a tier that costs more than it saves),
    // so a sane climb stays at its start.  Requests of 96 rounds; the first round of a request carries the idle gap and the prompt read (20 s).
    {
        set_env("STRATA_ADAPT_SWAPS_AUTO", "1");
        auto run = [&](const char* fix, int requests, int* clipped) {
            set_env("STRATA_SWAP_BUDGET_FIX", fix);
            SwapBudget s = SwapBudget::from_env(32, 192);
            const bool do_pause = SwapBudget::clock_fix_from_env();   // as generate.cpp: sbud_clock_fix gates sbud.pause() at a request start
            std::mt19937 g(7);
            std::uniform_real_distribution<double> noise(-2.0, 2.0);
            double t = 0;
            int peak = 0;
            for (int q = 0; q < requests; ++q) {
                t += 20000.0;                       // idle + prompt read
                if (do_pause) s.pause();
                for (int r = 0; r < 96; ++r) {
                    t += 40.0 + 0.4 * s.swaps() + noise(g);
                    s.round_at(at_ms(t), 1);
                    peak = std::max(peak, s.swaps());
                }
            }
            if (clipped != nullptr) *clipped = s.clipped();
            set_env("STRATA_SWAP_BUDGET_FIX", nullptr);
            return std::pair<int, int>(s.swaps(), peak);
        };
        int clipped = 0;
        const auto old_r = run(nullptr, 40, nullptr);   // the old clock: pause() is never called (sbud_clock_fix false)
        const auto fixed_r = run("1", 40, &clipped);
        std::printf("swap_budget_test: old clock ends at %d (peak %d); STRATA_SWAP_BUDGET_FIX=1 ends at %d (peak %d), %d samples clipped\n",
                    old_r.first, old_r.second, fixed_r.first, fixed_r.second, clipped);
        CHECK(old_r.second >= 96);                 // the old clock ratchets up
        CHECK(fixed_r.second <= 48 && fixed_r.first <= 48);   // the fixed one holds (one trial of 48 at most, then back)
        // the outlier guard alone (no pause): a gap in the middle of a request is clipped, the baseline is not inflated
        {
            set_env("STRATA_SWAP_BUDGET_FIX", "1");
            SwapBudget s = SwapBudget::from_env(32, 192);
            double t = 0;
            for (int r = 0; r < 200; ++r) { t += r == 150 ? 30000.0 : 50.0; s.round_at(at_ms(t), 1); }
            CHECK(s.clipped() == 1);
            set_env("STRATA_SWAP_BUDGET_FIX", nullptr);
        }
        // switch values: only "1"
        set_env("STRATA_SWAP_BUDGET_FIX", "0"); CHECK(!SwapBudget::fix_from_env() && !SwapBudget::clock_fix_from_env());
        set_env("STRATA_SWAP_BUDGET_FIX", "1"); CHECK(SwapBudget::fix_from_env() && SwapBudget::clock_fix_from_env());
        set_env("STRATA_SWAP_BUDGET_FIX", nullptr); CHECK(!SwapBudget::fix_from_env());
        // unset: the climb equals the frozen copy on a noisy trace with idle gaps (the default path is the old code), and it moves
        {
            SwapBudget nb = SwapBudget::from_env(32, 192);
            RefBudget rb(32, 192);
            std::mt19937 g(5);
            double t = 0;
            int differs = 0, moves = 0, last = nb.swaps();
            for (int i = 0; i < 20000; ++i) {
                t += (i % 700 == 0 ? 15000.0 : 0.0) + 30.0 + (double) (g() % 40);
                const int w = 1 + (int) (g() % 3);
                nb.round_at(at_ms(t), w);
                rb.round_at(at_ms(t), w);
                if (nb.swaps() != rb.swaps()) ++differs;
                if (nb.swaps() != last) { ++moves; last = nb.swaps(); }
            }
            CHECK(!nb.fix() && nb.clipped() == 0 && differs == 0 && moves > 3);
        }
        set_env("STRATA_ADAPT_SWAPS_AUTO", nullptr);
    }
    if (failed == 0) std::printf("swap_budget_test: ok\n");
    return failed == 0 ? 0 : 1;
}
