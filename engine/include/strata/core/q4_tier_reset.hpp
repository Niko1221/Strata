// q4_tier_reset: serving answers repeat without giving up the adaptive tier.
//
// The adaptive tier changes the VRAM residency (and the fetch admissions change it too), so every
// request after the first runs its tokens on a different set of experts than the first one did and
// the greedy text drifts.  Taking the residency table the first request saw as a snapshot and
// putting it back before a new request starts (resume == 0) makes every request repeat the first
// one's answer at the adaptive tier's speed.
#pragma once

#include <cstddef>
#include <cstdint>
#ifdef STRATA_Q4_LITE
#include <cstdlib>
#endif
#include <vector>

namespace strata::core {

struct TierResetFill {
    int32_t slot;    ///< the snapshot slot to refill
    int32_t layer;   ///< the snapshot's (layer, expert) that lived in that slot
    int32_t expert;
};

#ifdef STRATA_Q4_LITE
/// Whether a new request starts with the reset.  `reset` is STRATA_Q4_TIER_RESET: a value decides, 0 is
/// off.  Unset or empty, the reset follows `spec_fixed` (STRATA_SPEC_FIXED), the setting of someone who asks
/// for answers that repeat (the repeatable modes set it).  Everyone else keeps the shorter prompt time;
/// equal greedy requests can then differ, as they did before the reset existed.
inline bool tier_reset_wanted(const char* reset, const char* spec_fixed) {
    if (reset != nullptr && reset[0] != '\0') return std::atoi(reset) != 0;
    return spec_fixed != nullptr && spec_fixed[0] == '1';   // as spec/draft_policy.cpp reads it
}
#endif

/// The slots that must be refilled with the snapshot's expert: every (layer, expert) that was
/// resident in `snap` and is now away from its snapshot slot (evicted, swapped for another expert,
/// or its slot taken).  False when the current table already equals the snapshot: nothing to do.
/// The table itself is the snapshot's: the caller adopts `snap` after the fills.
inline bool tier_reset_plan(const std::vector<int32_t>& cur, const std::vector<int32_t>& snap,
                            int64_t n_expert, std::vector<TierResetFill>& fills) {
    fills.clear();
    if (cur.size() != snap.size() || snap.empty() || n_expert <= 0) return false;
    for (size_t i = 0; i < snap.size(); ++i) {
        if (snap[i] < 0 || cur[i] == snap[i]) continue;
        fills.push_back(TierResetFill{snap[i], (int32_t) (i / (size_t) n_expert), (int32_t) (i % (size_t) n_expert)});
    }
    return !fills.empty();
}

enum class TierResetResult { complete, rolled_back, unrecoverable };

/// A failed blocking copy may already have modified its destination. Recover every
/// attempted slot still named by the current map, including the failing slot.
/// Look up previous owners only on failure. No extra storage or copies on success.
template<class Copy>
inline TierResetResult tier_reset_refill(const std::vector<TierResetFill>& fills,
                                         const std::vector<int32_t>& current, int64_t n_expert, Copy copy) {
    for (size_t i = 0; i < fills.size(); ++i) {
        if (copy(fills[i])) continue;
        for (size_t j = 0; j <= i; ++j) {
            const int32_t slot = fills[j].slot;
            for (size_t id = 0; id < current.size(); ++id) {
                if (current[id] != slot) continue;
                const TierResetFill old{slot, (int32_t) (id / n_expert), (int32_t) (id % n_expert)};
                if (!copy(old)) return TierResetResult::unrecoverable;
                break;
            }
        }
        return TierResetResult::rolled_back;
    }
    return TierResetResult::complete;
}

}  // namespace strata::core
