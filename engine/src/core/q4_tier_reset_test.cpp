// Exercise the publisher's slot-to-weight invariant using a CPU cache.
#include "strata/core/q4_tier_reset.hpp"

#include <cstdio>

using namespace strata::core;

static bool exercise(int fail_at, bool partial, bool fail_recovery) {
    // Two layers, a swap, an eviction, an unowned destination, and one unchanged slot.
    const std::vector<int32_t> current{1, 0, -1, 2, -1, -1, 4, -1};
    const std::vector<int32_t> snapshot{0, 1, 2, -1, -1, 3, 4, -1};
    std::vector<int> cache{1, 0, 3, -1, 6};
    std::vector<TierResetFill> plan;
    if (!tier_reset_plan(current, snapshot, 4, plan) || plan.size() != 4) return false;

    int attempts = 0;
    bool recovering = false;
    auto copy = [&](const TierResetFill& f) {
        if (recovering && fail_recovery) return false;
        if (!recovering && attempts++ == fail_at) {
            if (partial) cache[f.slot] = -2;   // a write failed after touching the destination
            recovering = true;
            return false;
        }
        cache[f.slot] = 4 * f.layer + f.expert;
        return true;
    };
    const auto result = tier_reset_refill(plan, current, 4, copy);
    if (fail_recovery) return result == TierResetResult::unrecoverable;
    if (fail_at < 0) {
        if (result != TierResetResult::complete || attempts != 4) return false;
    } else if (result != TierResetResult::rolled_back || attempts != fail_at + 1) {
        return false;
    }
    const auto& published = fail_at < 0 ? snapshot : current;
    for (size_t id = 0; id < published.size(); ++id) {
        if (published[id] >= 0 && cache[published[id]] != (int) id) return false;
    }
    return true;
}

int main() {
    if (!exercise(-1, false, false)) return 1;
    for (int i = 0; i < 4; ++i) {
        if (!exercise(i, false, false) || !exercise(i, true, false)) return 2;
    }
    if (!exercise(2, true, true)) return 3;
    std::puts("q4 tier reset: success, rejected/partial writes and failed recovery passed");
    return 0;
}
