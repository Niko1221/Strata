// engine/vulkan/tests/vk_drain_budget_test.cpp - DrainBudget semantics with a
// fake clock: a refusal starts one shared window, progress clears it, and a
// persistent refusal expires after the window - the contract the recursive
// alloc() retry tree depends on (wB4 review). Pure CPU, no device needed.
#include "../src/vk_rt.h"

#include <cstdio>

using Clock = std::chrono::steady_clock;

int main() {
    Clock::time_point fake{};
    auto make = [&] {
        vk::DrainBudget db;
        db.window = std::chrono::seconds(120);
        db.now = [&] { return fake; };
        return db;
    };
    auto fail = [](const char* what) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        return 1;
    };

    // Persistent refusal: window opens on first refusal, expires at +120 s.
    {
        auto db = make();
        if (db.waiting() || db.expired()) return fail("fresh budget must not wait or expire");
        db.refuse();
        if (!db.waiting()) return fail("refuse() must open the window");
        fake += std::chrono::seconds(119);
        if (db.expired()) return fail("window must still be open at 119 s");
        fake += std::chrono::seconds(2);
        if (!db.expired()) return fail("window must expire past 120 s");
    }

    // One budget, many refusals: the first refusal owns the window (no fresh
    // deadline per retry level).
    {
        auto db = make();
        db.refuse();
        fake += std::chrono::seconds(100);
        db.refuse();  // a nested retry refusing 100 s later must not extend
        fake += std::chrono::seconds(25);
        if (!db.expired()) return fail("later refusals must share, not extend, the window");
    }

    // Progress resets: a successful alloc clears the budget, and the next
    // refusal gets a fresh window from *that* refusal.
    {
        auto db = make();
        db.refuse();
        fake += std::chrono::seconds(60);
        db.progress();
        if (db.waiting()) return fail("progress() must clear the window");
        db.refuse();
        fake += std::chrono::seconds(60);  // total 180 s since t0, 60 since reuse
        if (db.expired()) return fail("window must restart from the new refusal");
        fake += std::chrono::seconds(61);
        if (!db.expired()) return fail("second window must expire on its own schedule");
    }

    // Rolled-back tiers must never extend the window: three tiers each place
    // some pieces, hit a refusal, then discard everything (no commit -> no
    // progress() call). The old per-piece progress reset let this reach
    // 120, 240, 360 s; the shared window must expire at the first refusal's
    // +120 s mark regardless of discarded work (wB4 review).
    {
        auto db = make();
        db.refuse();                        // tier 0 first refusal: window [0,120]
        fake += std::chrono::seconds(60);
        db.refuse();                        // tier 0 still refusing
        fake += std::chrono::seconds(60);   // t=120: window over
        if (!db.expired()) return fail("tier 0 window must expire at +120 s");
        db.refuse();                        // tier 1 rolled back, refuses again
        if (!db.expired()) return fail("rolled-back tier must not reopen the window");
        fake += std::chrono::seconds(120);  // t=240: the old bug's second window
        db.refuse();                        // tier 2 rolled back
        if (!db.expired()) return fail("second rolled-back tier must not extend");
        fake += std::chrono::seconds(120);  // t=360: the old bug's third window
        db.refuse();
        if (!db.expired()) return fail("three rolled-back tiers still bound by 120 s");
    }

    // Committed progress still resets: a kept tier clears the budget, and the
    // next refusal opens a fresh window from that refusal.
    {
        auto db = make();
        db.refuse();
        fake += std::chrono::seconds(90);
        db.progress();                      // tier committed, work kept
        if (db.waiting()) return fail("commit must clear the window");
        db.refuse();
        fake += std::chrono::seconds(119);
        if (db.expired()) return fail("fresh window after commit must not expire early");
        fake += std::chrono::seconds(2);
        if (!db.expired()) return fail("post-commit window must expire at its own +120 s");
    }

    std::fprintf(stderr, "ok\n");
    return 0;
}
