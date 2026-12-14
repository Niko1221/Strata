// STRATA_ADAPT_COST_GUARD (code lead A, IQ3_S): the cost-aware controller in include/strata/program/adapt_cost_guard.hpp.  Pure logic, no GPU, no engine.
//   1. the switch parsing, cap_for_share, the log line
//   2. unset (mode 0): never active, cap = INT_MAX, mult = 1; a mirror of generate.cpp's gating gives the same period and the same cap as the code without the guard
//   3. arena: mode 1 is inert unless the resident RAM mode is on, mode 2 acts in both
//   4. closed loop on synthetic cost traces: a resident-like tier (cost proportional to the swaps) is cut to the target share and no lower than `lo`;
//      a tier with a fixed cost over the share at `lo` gets its period lengthened; a cheap tier (arena-like, 1-2 ms) is never touched
//   5. the benefit rule: a converged tier (no fall of the CPU-expert ms) has its period doubled to x8, a drift resets it, a productive tier keeps x1
//   6. relax: when the cost falls, the cap goes away and the period comes back
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "strata/program/adapt_cost_guard.hpp"

using strata::program::AdaptCostGuard;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

struct Result { int cap, mult, budget_end; double share_end; int changes; };

// The closed loop as generate.cpp runs it, with a cost model: a round at budget b costs fixed + per_swap * b ms (wait + join, in the round's window), a window takes
// win_ms plus that; the verifier's CPU-expert ms per window is pool(cycle).  `every` is --adapt-every; the guard's period multiplier lengthens the cycle.
template <class PoolFn>
static Result run_loop(AdaptCostGuard& g, bool resident, int requested, int every, double win_ms, double fixed, double per_swap, int cycles, PoolFn pool) {
    Result r{INT_MAX, 1, requested, 0, 0};
    int budget = requested;
    for (int c = 0; c < cycles; ++c) {
        const bool live = g.on() && g.active(resident);
        const int n = live ? every * g.mult() : every;
        const double cost = fixed + per_swap * budget;
        for (int i = 0; i < n; ++i) {
            const double a = i == 0 ? cost : 0.0;
            if (live) g.window(win_ms + a, a, pool(c));
        }
        if (live) {
            const auto d = g.round(requested);
            if (d.changed) ++r.changes;
            budget = std::min(requested, d.cap);
            r.share_end = d.share;
        }
    }
    r.cap = g.cap();
    r.mult = g.mult();
    r.budget_end = budget;
    return r;
}

static void set_env(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v == nullptr ? "" : v);
#else
    if (v == nullptr) unsetenv(k); else setenv(k, v, 1);
#endif
}

int main() {
    // ---- 1. parsing and pure helpers
    CHECK(AdaptCostGuard::parse_mode(nullptr) == 0 && AdaptCostGuard::parse_mode("") == 0 && AdaptCostGuard::parse_mode("0") == 0);
    CHECK(AdaptCostGuard::parse_mode("1") == 1 && AdaptCostGuard::parse_mode("2") == 2 && AdaptCostGuard::parse_mode("3") == 0 && AdaptCostGuard::parse_mode("11") == 0);
    CHECK(std::fabs(AdaptCostGuard::parse_share(nullptr) - 0.05) < 1e-12 && std::fabs(AdaptCostGuard::parse_share("5") - 0.05) < 1e-12);
    CHECK(std::fabs(AdaptCostGuard::parse_share("2.5") - 0.025) < 1e-12 && std::fabs(AdaptCostGuard::parse_share("0") - 0.05) < 1e-12);
    CHECK(std::fabs(AdaptCostGuard::parse_share("-1") - 0.05) < 1e-12 && std::fabs(AdaptCostGuard::parse_share("80") - 0.05) < 1e-12 && std::fabs(AdaptCostGuard::parse_share("x") - 0.05) < 1e-12);
    CHECK(AdaptCostGuard::cap_for_share(192, 0.10, 0.05, 8) == 96);
    CHECK(AdaptCostGuard::cap_for_share(192, 0.04, 0.05, 8) == 192);   // under the target: no cut
    CHECK(AdaptCostGuard::cap_for_share(192, 0.90, 0.05, 8) == 10);
    CHECK(AdaptCostGuard::cap_for_share(192, 5.0, 0.05, 8) == 8);      // never below lo
    CHECK(AdaptCostGuard::cap_for_share(6, 5.0, 0.05, 8) == 8);
    CHECK(AdaptCostGuard::cap_for_share(100, 0.0501, 0.05, 8) == 99);  // strictly below the budget when it cuts
    CHECK(AdaptCostGuard::line(96, 8, 25.0, 0.104) == "adaptive tier: budget 96, every 8, cost 25.00 ms/window = 10.4%");
    set_env("STRATA_ADAPT_COST_GUARD", "1");
    set_env("STRATA_ADAPT_COST_SHARE", "3");
    {
        const AdaptCostGuard e = AdaptCostGuard::from_env();
        CHECK(e.on() && e.cfg().mode == 1 && std::fabs(e.cfg().share - 0.03) < 1e-12);
    }
    set_env("STRATA_ADAPT_COST_GUARD", nullptr);
    set_env("STRATA_ADAPT_COST_SHARE", nullptr);

    // ---- 2. unset: inert, and the loop's period and cap are those of the code without the guard
    {
        AdaptCostGuard off = AdaptCostGuard::from_env();
        CHECK(!off.on() && !off.active(true) && !off.active(false) && off.cap() == INT_MAX && off.mult() == 1);
        // the same heavy trace that makes the guard act in mode 1: with the switch unset the loop never feeds it, so nothing moves
        const Result r = run_loop(off, true, 192, 4, 60.0, 1.0, 0.13, 40, [](int) { return 20.0; });
        CHECK(r.changes == 0 && r.cap == INT_MAX && r.mult == 1 && r.budget_end == 192);
        CHECK(off.request_windows() == 0);
    }

    // ---- 3. arena: inert in mode 1 unless resident, acts in mode 2
    {
        AdaptCostGuard::Cfg c1; c1.mode = 1;
        AdaptCostGuard::Cfg c2; c2.mode = 2;
        AdaptCostGuard m1(c1), m2(c2);
        CHECK(m1.on() && !m1.active(false) && m1.active(true));
        CHECK(m2.active(false) && m2.active(true));
        // an arena tier (1.5 ms a round on a 40 ms window) in resident mode 1 stays untouched; in the arena with mode 1 the loop never feeds the guard
        const Result a = run_loop(m1, false, 192, 4, 40.0, 1.5, 0.0, 40, [](int) { return 5.0; });
        CHECK(a.changes == 0 && a.cap == INT_MAX && a.mult == 1);
        AdaptCostGuard m1b(c1);
        const Result a2 = run_loop(m1b, true, 192, 4, 40.0, 1.5, 0.0, 40, [](int c) { return 5.0 - 0.05 * c; });   // cheap and still earning
        CHECK(a2.cap == INT_MAX && a2.mult == 1 && a2.share_end < 0.05);
    }

    // ---- 4. closed loop, resident-like: cost proportional to the swaps
    {
        AdaptCostGuard::Cfg c; c.mode = 1;
        AdaptCostGuard g(c);
        g.request_begin();
        // 192 swaps cost 1 + 0.13 * 192 = 26 ms on a 60 ms window every 4 windows: 26 / 266 = 9.8% (the measured IQ3_S range 13-33 ms)
        // the CPU-expert ms falls 1 ms a cycle all along (a tier still earning: the benefit rule stays out of the way)
        const Result r = run_loop(g, true, 192, 4, 60.0, 1.0, 0.13, 30, [](int cy) { return 80.0 - 1.0 * cy; });
        std::printf("adapt_cost_guard_test: resident-like: budget 192 -> %d, period x%d, share %.1f%%, %d changes\n", r.budget_end, r.mult, 100.0 * r.share_end, r.changes);
        CHECK(r.budget_end < 192 && r.budget_end >= c.lo);
        CHECK(r.share_end <= 0.055);            // within a tenth of the 5% target
        CHECK(r.changes >= 1);
        // the cap holds: a second request with the same costs keeps the learned cap (only the period restarts)
        g.request_begin();
        CHECK(g.mult() == 1 && g.cap() < 192);
    }
    {   // a fixed cost above the share at lo: the period is lengthened (x2, x4, x8) after the cap hit lo
        AdaptCostGuard::Cfg c; c.mode = 1;
        AdaptCostGuard g(c);
        g.request_begin();
        const Result r = run_loop(g, true, 192, 4, 60.0, 14.0, 0.02, 80, [](int cy) { return 120.0 - 1.0 * cy; });
        std::printf("adapt_cost_guard_test: fixed-cost: budget %d, period x%d, share %.1f%%\n", r.budget_end, r.mult, 100.0 * r.share_end);
        CHECK(r.budget_end == c.lo);
        CHECK(r.mult >= 2);
        CHECK(r.share_end <= 0.055);
    }
    {   // the share target is a setting: 2% cuts further than 5%
        AdaptCostGuard::Cfg c5; c5.mode = 1;
        AdaptCostGuard::Cfg c2; c2.mode = 1; c2.share = 0.02;
        AdaptCostGuard g5(c5), g2(c2);
        auto pool = [](int cy) { return 80.0 - 1.0 * cy; };
        const Result r5 = run_loop(g5, true, 192, 4, 60.0, 1.0, 0.13, 30, pool);
        const Result r2 = run_loop(g2, true, 192, 4, 60.0, 1.0, 0.13, 30, pool);
        CHECK(r2.budget_end < r5.budget_end);
    }

    // ---- 5. the benefit rule
    {
        AdaptCostGuard::Cfg c; c.mode = 1;
        AdaptCostGuard conv(c);   // converged: the CPU-expert ms stays flat, so nothing the rounds do pays; the cost is under the share (2 ms of 242)
        const Result rc = run_loop(conv, true, 32, 4, 60.0, 2.0, 0.0, 12, [](int) { return 25.0; });
        std::printf("adapt_cost_guard_test: converged: period x%d\n", rc.mult);
        CHECK(rc.mult == c.mult_max && rc.cap == INT_MAX);
        // a drift: the CPU-expert ms rises 30%: the period is back to 1 at once
        const auto d0 = conv.mult();
        for (int i = 0; i < 8 * 4; ++i) conv.window(60.0, i == 0 ? 2.0 : 0.0, 33.0);
        const auto dd = conv.round(32);
        CHECK(d0 == c.mult_max && dd.mult == 1 && std::strcmp(dd.why, "drift") == 0);
        // a productive tier (the pool falls 2 ms a cycle, 3 ms cost): the period stays 1
        AdaptCostGuard prod(c);
        const Result rp = run_loop(prod, true, 32, 4, 60.0, 3.0, 0.0, 20, [](int cy) { return 60.0 - 2.0 * cy; });
        CHECK(rp.mult == 1);
        // a tier whose gain stops: x1 while it earns, then it doubles
        AdaptCostGuard stop(c);
        const Result rs = run_loop(stop, true, 32, 4, 60.0, 3.0, 0.0, 30, [](int cy) { return cy < 10 ? 60.0 - 2.0 * cy : 40.0; });
        CHECK(rs.mult > 1);
    }

    // ---- 6. relax: the cost falls, the cap goes and the period returns
    {
        AdaptCostGuard::Cfg c; c.mode = 1;
        AdaptCostGuard g(c);
        g.request_begin();
        (void) run_loop(g, true, 192, 4, 60.0, 1.0, 0.13, 20, [](int cy) { return 80.0 - 1.0 * cy; });
        CHECK(g.cap() < 192);
        // the model changes: swaps are cheap now (0.01 ms each)
        const Result r = run_loop(g, true, 192, 4, 60.0, 1.0, 0.01, 60, [](int cy) { return 60.0 - 1.0 * cy; });
        std::printf("adapt_cost_guard_test: relax: cap %s, period x%d\n", g.cap() == INT_MAX ? "none" : std::to_string(g.cap()).c_str(), r.mult);
        CHECK(g.cap() == INT_MAX);
    }

    // ---- request totals and a too-short cycle
    {
        AdaptCostGuard::Cfg c; c.mode = 1;
        AdaptCostGuard g(c);
        g.request_begin();
        g.window(50.0, 5.0, 10.0);
        const auto d = g.round(64);                       // one window: too little to judge
        CHECK(!d.changed && d.cap == INT_MAX && d.mult == 1);
        g.window(50.0, 0.0, 10.0);
        CHECK(g.request_windows() == 2 && std::fabs(g.request_cost_pw() - 2.5) < 1e-9 && std::fabs(g.request_share() - 0.05) < 1e-9);
    }
    if (failed == 0) std::printf("adapt_cost_guard_test: ok\n");
    return failed == 0 ? 0 : 1;
}
