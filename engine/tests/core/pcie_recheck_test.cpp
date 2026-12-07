#include "strata/core/pcie_recheck.hpp"
#include "strata/core/pcie_share_rule.hpp"
#include <cstdio>
#include <cstdlib>
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "check failed at %d: %s\n", __LINE__, #x); std::exit(1); } } while (false)
#include <cmath>

int main() {
    strata::core::PcieRecheck p(4);
    // Pressure makes the measured CPU pool slower and drives the share up.
    const double stressed = strata::pcie_share_for(28.3, 5.3, 0.95, true);
    const double recovered = strata::pcie_share_for(28.3, 26.2, 0.95, true);
    CHECK(stressed > recovered);
    // Run the same estimator used by the engine with synthetic CPU pool measurements.
    strata::core::PcieAuto a;
    a.on = true; a.link_gbps = 28.3; a.blob_bytes = 1500000;
    double ms = 0, tc = 0, rate = 0, share = 0.15; int64_t jobs = 0;
    auto choose = [](double r) { return strata::pcie_share_for(28.3, r, 0.95, true); };
    auto window = [&](double gbps) {
        constexpr int per_window = 30;
        jobs += per_window;
        ms += per_window * a.blob_bytes / (gbps * 1e6);
        const double next = a.window(ms, jobs, share, &tc, &rate, choose);
        if (next >= 0) share = next;
    };
    while (a.on) window(5.3);
    CHECK(std::fabs(share - stressed) < 0.001);
    CHECK(share > 0.8);
    // The controller re-arms after work continues and the pressure clears.
    a.rearm(ms, jobs);
    while (a.on) window(26.2);
    CHECK(std::fabs(share - recovered) < 0.001);
    CHECK(share < 0.5);
    for (int i = 0; i < 3; ++i) CHECK(!p.tick(true, false, true));
    CHECK(p.tick(true, false, true)); // retune while requests are still flowing
    for (int i = 0; i < 10; ++i) CHECK(!p.tick(true, true, true)); // sampling in progress
    for (int i = 0; i < 10; ++i) CHECK(!p.tick(true, false, false)); // explicit request share
    for (int i = 0; i < 10; ++i) CHECK(!p.tick(false, false, true)); // off or fixed table
    for (int i = 0; i < 3; ++i) CHECK(!p.tick(true, false, true));
    CHECK(p.tick(true, false, true)); // a second episode can recover too
}
