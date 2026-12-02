// ink_df2_budget.h - the drafter (DFlash 2) context-ring budget, host-only (0.2.25 item 25).
//
// DFlash 2 keeps a context ring of 2 x 20.5 MiB (K and V, "41 MiB") for every slot it drafts for. The runner's K/V planner (ink_runner.cuh) reserves room for the rings of the
// FIRST 8 slots only (df2_total_mib); the rings of slots 8 and up are taken lazily at the slot's first use, only while more than 2 x 20.5 MiB + 1 GiB stay free (ensure_slot), and a
// slot that is refused has no drafter for the rest of the run ("slot_dead"). On an RTX 5090 at 64 slots the K/V planner leaves 1,910 MiB free after the runner and the drafter
// started; the rings of slots 8 to 24 take 697 MiB, the engine's other lazily taken buffers some more, and slots 25 to 31 (the drafter has 32 slots on a 32 GB card) were refused in
// the 11-27 bench runs (rel0223/bench71/results/5090-adm1 and 5090-c1a: "no GPU memory for slot 25's context ring (41 MiB); that slot does not draft").
// STRATA_INK_DF2_RING_PLAN=1 makes the planner count the rings of every slot the drafter serves (up to 32 on a card of 24 GB and more, 16 below), so the K/V split leaves their room
// and the lazy rule above keeps its 1 GiB for the rest of the engine. Default off until the 5090 C64 A/B (kDf2RingPlanDefault is the one switch). Drafting is exact: the greedy
// tokens do not depend on which slots draft; only the speed does.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstring>

namespace ink2 {

inline constexpr bool kDf2RingPlanDefault = false;
inline constexpr int kDf2StartRings = 8;                       // rings taken at start-up, inside the planner's reserve (df2_total_mib)
inline constexpr std::size_t kDf2StartMargin = 128ull << 20;   // free memory kept after a ring of slots 1..7
inline constexpr std::size_t kDf2LateMargin = 1024ull << 20;   // free memory kept after a ring of slots 8 and up (the multi-slot paths allocate working buffers lazily)

/// STRATA_INK_DF2_RING_PLAN: "1" on, "0" off, anything else the default.
inline bool df2_ring_plan_on() {
    const char* e = std::getenv("STRATA_INK_DF2_RING_PLAN");
    if (e && std::strcmp(e, "1") == 0) return true;
    if (e && std::strcmp(e, "0") == 0) return false;
    return kDf2RingPlanDefault;
}

/// How many slots the drafter serves (ink_dspark.cuh init_dflash2): every slot up to 32 on a card of 24 GB and more, 16 on a smaller one or the all-SF4 compact layout;
/// `env_cap` is STRATA_INK_DFLASH2_SLOTS (0 = not set).
inline int df2_drafter_slots(int max_slots, bool small_card, int env_cap) {
    int slots = std::max(1, max_slots);
    if (env_cap > 0) return std::max(1, std::min(slots, env_cap));
    return std::min(slots, small_card ? 16 : 32);
}

/// How many rings the K/V planner reserves room for: the first 8 slots (the shipped rule), or with `plan_all` every slot the drafter serves.
inline int df2_planned_rings(int max_slots, bool small_card, int env_cap, bool plan_all) {
    const int slots = std::max(1, max_slots);
    if (!plan_all) return std::min(slots, kDf2StartRings);
    return std::max(std::min(slots, kDf2StartRings), df2_drafter_slots(max_slots, small_card, env_cap));
}

/// The rule of InkDFlash2::ensure_slot: slot 0 always takes its ring; slot s >= 1 takes it only while more than a ring pair plus its margin is free.
inline bool df2_ring_room(std::size_t free_bytes, std::size_t one_ring_bytes, int slot) {
    if (slot < 1) return true;
    const std::size_t margin = (slot >= kDf2StartRings) ? kDf2LateMargin : kDf2StartMargin;
    return free_bytes > 2 * one_ring_bytes + margin;
}

/// Replays the lazy ring sequence of slots `first`..`last` (inclusive) from `free_bytes` free memory, minus `other_lazy_bytes` that other lazily allocated buffers take before the
/// first of them; returns how many consecutive slots from `first` get a ring (a refused slot is dead for good, and free memory only falls, so the rest are refused too).
inline int df2_rings_that_fit(std::size_t free_bytes, std::size_t other_lazy_bytes, std::size_t one_ring_bytes, int first, int last) {
    std::size_t f = free_bytes > other_lazy_bytes ? free_bytes - other_lazy_bytes : 0;
    int n = 0;
    for (int s = first; s <= last; ++s) {
        if (!df2_ring_room(f, one_ring_bytes, s)) break;
        const std::size_t pair = 2 * one_ring_bytes;
        f = f > pair ? f - pair : 0;
        ++n;
    }
    return n;
}

}  // namespace ink2
