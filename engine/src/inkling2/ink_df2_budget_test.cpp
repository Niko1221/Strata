#include "ink_df2_budget.h"

#include <cstdio>
#include <cstdlib>

#ifdef _WIN32
#define SETENV(k, v) _putenv_s(k, v)
#define UNSETENV(k) _putenv_s(k, "")
#else
#define SETENV(k, v) setenv(k, v, 1)
#define UNSETENV(k) unsetenv(k)
#endif

int main() {
    using namespace ink2;
    int bad = 0;
    auto chk = [&](bool c, const char* what) { if (!c) { std::fprintf(stderr, "FAIL: %s\n", what); ++bad; } };
    const std::size_t MiB = 1ull << 20;
    const std::size_t one = 41 * MiB / 2;                       // K ring or V ring: 20.5 MiB, "41 MiB" a slot

    // the rule of ensure_slot
    chk(df2_ring_room(0, one, 0), "slot 0 always takes its ring");
    chk(df2_ring_room(200 * MiB, one, 1), "slot 1 with 200 MiB free: 41 + 128 margin fit");
    chk(!df2_ring_room(169 * MiB, one, 1), "slot 1 with 169 MiB free: the 128 MiB margin would be broken (needs more than 169)");
    chk(df2_ring_room(170 * MiB, one, 1), "slot 1 with 170 MiB free");
    chk(!df2_ring_room(1065 * MiB, one, 8), "slot 8 needs MORE than 41 + 1024 MiB free");
    chk(df2_ring_room(1066 * MiB, one, 8), "slot 8 with 1066 MiB free");
    chk(!df2_ring_room(500 * MiB, one, 8) && df2_ring_room(500 * MiB, one, 7), "the 1 GiB margin starts at slot 8");

    // the 5090 C64 runs of 11-27 (rel0223/bench71/results): 1,910 MiB free after the runner and the drafter started, slots 8..31 take their rings lazily.
    // adm1 refused slots 25..31 (17 rings fit), c1a slot 27 and up (19 fit): the other lazily taken buffers between the two points account for 66 to 189 MiB.
    chk(df2_rings_that_fit(1910 * MiB, 160 * MiB, one, 8, 31) == 17, "5090 C64 today, 160 MiB of other lazy buffers: slots 8..24 fit, 25..31 do not (the adm1 log)");
    chk(df2_rings_that_fit(1910 * MiB, 80 * MiB, one, 8, 31) == 19, "5090 C64 today, 80 MiB of other lazy buffers: slots 8..26 fit, 27..31 do not (the c1a log)");
    chk(df2_rings_that_fit(1910 * MiB, 190 * MiB, one, 8, 31) == 16, "190 MiB: one ring fewer");
    chk(df2_rings_that_fit(1910 * MiB, 65 * MiB, one, 8, 31) == 20, "65 MiB: one ring more");

    // the planner reserves room for the rings of slots 8..31 when asked: 24 more rings of 41 MiB (42 in df2_total_mib's round number) stay free at the start
    const std::size_t extra = (std::size_t)(24 * 42) * MiB;
    chk(df2_rings_that_fit(1910 * MiB + extra, 160 * MiB, one, 8, 31) == 24, "with the rings in the plan every slot 8..31 gets one");
    chk(df2_rings_that_fit(1910 * MiB + extra, 800 * MiB, one, 8, 31) == 24, "also with 800 MiB of other lazy buffers");
    chk(df2_rings_that_fit(1910 * MiB + extra, 1900 * MiB, one, 8, 31) < 24, "and not when the other buffers eat everything (the margin rule still protects the engine)");

    // how many rings the planner counts
    chk(df2_drafter_slots(64, false, 0) == 32 && df2_drafter_slots(64, true, 0) == 16, "the drafter serves 32 slots on a 24 GB+ card, 16 on a small one");
    chk(df2_drafter_slots(4, false, 0) == 4 && df2_drafter_slots(0, false, 0) == 1, "never more than the engine's slots, never fewer than 1");
    chk(df2_drafter_slots(64, false, 12) == 12 && df2_drafter_slots(8, false, 12) == 8, "STRATA_INK_DFLASH2_SLOTS caps it");
    chk(df2_planned_rings(64, false, 0, false) == 8, "switch off: 8 rings, as before");
    chk(df2_planned_rings(64, false, 0, true) == 32, "switch on, 64 slots, 32 GB card: 32");
    chk(df2_planned_rings(64, true, 0, true) == 16, "switch on, small card: 16");
    chk(df2_planned_rings(64, false, 12, true) == 12, "switch on with the slot cap 12: 12");
    chk(df2_planned_rings(64, false, 3, true) == 8, "switch on with a cap below 8: the first 8 stay planned, as before");
    for (int s = 0; s <= 8; ++s)
        chk(df2_planned_rings(s, false, 0, true) == df2_planned_rings(s, false, 0, false), "up to 8 slots the switch changes nothing (exact today's reserve)");
    chk(df2_planned_rings(1, true, 0, true) == 1 && df2_planned_rings(0, true, 0, false) == 1, "one slot: one ring");

    // the switch
    UNSETENV("STRATA_INK_DF2_RING_PLAN");
    chk(df2_ring_plan_on() == kDf2RingPlanDefault, "no setting: the default");
    SETENV("STRATA_INK_DF2_RING_PLAN", "1");
    chk(df2_ring_plan_on(), "1: on");
    SETENV("STRATA_INK_DF2_RING_PLAN", "0");
    chk(!df2_ring_plan_on(), "0: off");
    SETENV("STRATA_INK_DF2_RING_PLAN", "yes");
    chk(df2_ring_plan_on() == kDf2RingPlanDefault, "another word: the default");

    if (bad) return 1;
    std::printf("ink_df2_budget_test: ok\n");
    return 0;
}
