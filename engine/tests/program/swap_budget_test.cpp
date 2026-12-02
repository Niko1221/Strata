// STRATA_ADAPT_SWAPS_AUTO (MOD_PLAN item 53, LEADS.md Part Q7 base): the swaps-per-round climb in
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
    if (failed == 0) std::printf("swap_budget_test: ok\n");
    return failed == 0 ? 0 : 1;
}
