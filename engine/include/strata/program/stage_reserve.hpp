// include/strata/program/stage_reserve.hpp - what the layer split keeps free on a card when it sizes the expert cache.
//
// This is the arithmetic of `stage_room` in src/program/generate.cpp, moved here unchanged so a host test can pin it
// (tests/program/stage_reserve_test.cpp). `reserve_mib` is exactly the sum that function subtracted from the card's
// free memory before; the default placement does not change.
//
// #3702: on an unequal pair (RTX 3060 + RTX 5060 Ti) the last card was left with 68 MiB after loading although
// 700 + 96 MiB were reserved for it, and the verify windows' graphs (captured on first use, 4-6 MiB each and once 42 MiB)
// then ran it out of memory. A larger window term was proposed for it; the proposal is not part of the default placement
// and lives in research/stage-reserve-proposal/ (nothing in the engine calls it).
#pragma once

#include "strata/core/tap_plan.hpp"

#include <algorithm>
#include <cstddef>
#include <vector>
#include <cstdint>

namespace strata::program::stage_reserve {

constexpr int64_t kWindowMib = 96;       ///< the verify windows on a later stage; 75 MiB measured, rounded up
constexpr int64_t kDrafterMib = 1000;    ///< the MTP drafter (Q2_0: 839 MiB) + the head, on the last stage only
constexpr int64_t kDf2BindMib = 48;           ///< DFlash2's draft logits, bound on its card after the expert cache
constexpr int64_t kDf2ServeStagingMib = 112;  ///< serve: DFlash2's prompt staging, bound there after the cache too

/// What DFlash2 binds on its card after the expert cache, beside its own draft head (generate.cpp's `df2_after` less
/// `df2_head_bytes()`), in MiB.  The cache step takes it out of the last stage's room, so the split search plans it too.
inline int64_t df2_after_mib(bool serve) { return kDf2BindMib + (serve ? kDf2ServeStagingMib : 0); }

// The split head is on the last card. A first-card drafter gathers there
// before copying the rows to the first card. Each card needs the rows and
// vocabulary IDs once. Only the drafter needs logits and prompt staging.
inline uint64_t df2_split_bind_bytes(uint64_t row_bytes, uint64_t subset_rows, bool first, bool last,
                                     bool drafter_first, bool serve) {
    const uint64_t subset = subset_rows * (row_bytes + sizeof(int32_t));
    if (drafter_first ? first : last) return subset + (uint64_t(df2_after_mib(serve)) << 20);
    return drafter_first && last ? subset : 0;
}

// DFlash2 reads its own vocabulary even if the fallback MTP uses the
// full target head. A shared subset needs only DFlash2's private logits.
// Prefill head aliasing already bound the subset and logits before cache
// sizing. The prompt buffers still come later in serve.
inline uint64_t df2_single_bind_bytes(uint64_t row_bytes, uint64_t subset_rows, bool shared,
                                      bool bound, bool serve) {
    if (bound) return serve ? uint64_t(kDf2ServeStagingMib) << 20 : 0;
    return df2_split_bind_bytes(row_bytes, shared ? 0 : subset_rows, true, true, false, serve);
}

/// DFlash2's drafter and the head on the last stage, over kDrafterMib's MTP figure.  2x 8 GB, 0.1.63, serve: CUDA1 went from
/// "holds its weights" to the cache step 7.30 -> 6.21 GiB at K=47 and 7.23 -> 6.13 GiB at K=46, ~1100 MiB with the session
/// (~10 MiB a layer) taken out ("strata dflash2: ... drafter 765 MiB of VRAM" + the head): ~100 MiB over, rounded up.
constexpr int64_t kDf2DrafterOverMib = 112;

/// What the split search books for DFlash2 on the drafter's stage: its drafter over kDrafterMib, and what it binds after the
/// cache (df2_after_mib).  The cache step measures the loaded drafter, so it subtracts only df2_after_mib.
inline int64_t df2_search_mib(bool serve) { return kDf2DrafterOverMib + df2_after_mib(serve); }

// Saturate outside the range of the signed placement arithmetic. Leave space for
// subtracting a stage's dense weights and the other reserves without wrapping.
inline int64_t sessions(uint64_t arena, int slots, uint64_t per_slot = 0) {
    constexpr uint64_t limit = INT64_MAX / 4;
    if (slots < 0 || arena > limit || per_slot > limit) return limit;
    if (slots && arena + per_slot > (limit - arena) / (uint64_t) slots) return limit;
    return (int64_t) (arena + (arena + per_slot) * (uint64_t) slots);
}

// DFlash2 loads its pack and private arena before releasing the upload
// scratch. Only then are clones allocated and the draft head bound.
// A fallback MTP, when loaded, stays live throughout both phases.
struct Df2Budget {
    uint64_t main_device = 0, main_host = 0, upload = 0;
    uint64_t slot_device = 0, slot_host = 0, subset_rows = 0;

    uint64_t context_device = 0;
    uint64_t main_pageable = 0, slot_pageable = 0;

    // Only the main drafter handles begin_request and parks lineages.
    // Each slot may diverge and write its own complete set of chunks.
    void reserve_lineage(uint64_t live, uint64_t stash) {
        main_pageable = live + stash;
        slot_pageable = slot_device ? live : 0;
    }

    void reserve_context(uint64_t device, uint64_t pinned, uint64_t deferred, bool main_defer, bool slot_defer) {
        context_device = device;
        main_host += pinned + (main_defer ? deferred : 0);
        if (slot_device) {
            slot_device += device;
            slot_host += pinned + (slot_defer ? deferred : 0);
        }
    }

    uint64_t peak(uint64_t row_bytes, int slots, bool first, bool last, bool df2_first, bool serve,
                  uint64_t other = 0) const {
        if (!main_device) return other;
        const auto bind = df2_split_bind_bytes(row_bytes, subset_rows, first, last, df2_first, serve);
        if (!(df2_first ? first : last)) return other + bind;
        const uint64_t clones = sessions(0, slots, slot_device);
        return other + main_device + std::max(upload, bind + clones + context_device);
    }

    enum class Fit { All, Main, None };
    Fit fit(uint64_t available, uint64_t row_bytes, int slots, bool first, bool last, bool df2_first,
            bool serve, uint64_t other) const {
        if (peak(row_bytes, slots, first, last, df2_first, serve, other) <= available) return Fit::All;
        if (peak(row_bytes, 0, first, last, df2_first, serve, other) <= available) return Fit::Main;
        return Fit::None;
    }
};

inline Df2Budget df2_budget(uint64_t pack, uint64_t buffers, uint64_t pinned, uint64_t upload,
                            uint64_t logits, uint64_t subset_rows, bool clones) {
    return {pack + buffers, pinned, upload, clones ? buffers + logits : 0, clones ? pinned : 0, subset_rows};
}

// Prefill owns a local 2048-row tap buffer on each participating stage.
// Only a split needs the assembled landing on the drafter's card. Credit
// the staging allowance there once, regardless of the chosen boundary.
inline uint64_t df2_prompt_extra(const std::vector<int>& layers, core::tap_plan::Style style, int lo, int hi,
                                 int n_layers, uint64_t width, bool serve, bool owner, bool split) {
    if (!serve || layers.empty()) return 0;
    uint64_t taps = owner && split ? layers.size() : 0;
    for (const int requested : layers) {
        if (!core::tap_plan::requested_ok(requested, n_layers)) continue;
        const int layer = core::tap_plan::layer_of(requested, style);
        if (lo <= layer && layer < hi) ++taps;
    }
    const uint64_t prompt = 2048 * taps * width * sizeof(float);
    const uint64_t allowance = owner ? kDf2ServeStagingMib << 20 : 0;
    return prompt > allowance ? prompt - allowance : 0;
}

struct Inputs {
    int64_t base_reserve_mib = 0;   ///< --vram-reserve-later-mib on a later stage when given, else --vram-reserve-mib
    int64_t prompt_buffers_mib = 0; ///< the prompt path's own buffers (0 when they are borrowed from the cache)
    bool later = false;             ///< a stage after the first
    bool drafter = false;           ///< the stage that carries the MTP drafter and the head
    int64_t drafter_mib = kDrafterMib; ///< VRAM reserved when `drafter` is true (larger for Q4_0 / IQ4_NL MTP packs)
    int64_t df2_bind_mib = 0;       ///< the drafter's stage with DFlash2 on it: df2_search_mib (0: no DFlash2 there)
    int64_t pipe_window_mib = 0;    ///< --pipeline-windows: a second verifier on every stage
    int64_t pipe_snap_mib = 0;      ///< --pipeline-windows 2 or more: the first stage's second GDN state
};

/// What the plan keeps free on the card, in MiB (generate.cpp's `reserve` before the shift).
inline int64_t reserve_mib(const Inputs& in) {
    return in.base_reserve_mib + in.prompt_buffers_mib + (in.later ? kWindowMib : in.pipe_snap_mib) + in.pipe_window_mib +
           (in.drafter ? in.drafter_mib + in.df2_bind_mib : 0);
}

/// The room the cache may use: the free bytes less the reserve, never below 0.
inline int64_t room_bytes(int64_t free_bytes, const Inputs& in) {
    return std::max<int64_t>(free_bytes - (reserve_mib(in) << 20), 0);
}

// Slot proposals are independent of the solo drafter. A RAM limit or a
// failed session allocation can leave fewer than two usable slots.
struct SlotDrafts {
    bool enabled = false, df2 = false, piped = false;
    int proposals = 0;

    int admit(int fit) {
        if (fit >= 2) return fit;
        *this = {};
        return 0;
    }
    bool clone_df2(int slots) const { return slots >= 2 && enabled && df2; }
};

// A stage index is not a device ordinal, including on an unsplit model.
template<class Stages>
int stage_device(int primary, const Stages& later, size_t stage) {
    return stage == 0 ? primary : later[stage - 1]->dev;
}

// A failed bind can leave a loaded drafter and its clones alive even
// after fallback disables proposals. Attribute each to its actual card.
// On a same-card split only one logical stage owns the allocation.
template<class Drafter, class Slots>
const Drafter* draft_owner(const Drafter& main, const Slots& slots, int b, int device, bool owning_stage) {
    const Drafter* d = b < 0 ? &main : (size_t) b < slots.size() ? slots[b].get() : nullptr;
    return owning_stage && d && d->device() == device ? d : nullptr;
}

// Only unpublished, synchronized sessions. Partial session_init leaves a
// value-initialized QSA array indexed by global ordinals. Release borrowers
// before the primary, then the descriptors and finally the device arena.
template<class Slots, class ReleaseLayer, class ReleaseArena>
bool trim_slots(Slots& slots, int keep, ReleaseLayer layer, ReleaseArena arena) {
    bool ok = true;
    while ((int) slots.size() > keep) {
        auto& slot = *slots.back();
        if (slot.qsa_states) {
            for (int64_t j = slot.qsa_alloc; j > 0; --j)
                if (!layer(slot.qsa_states[slot.qsa_ord0 + j - 1])) ok = false;
            delete[] slot.qsa_states;
        }
        if (!arena(slot.arena)) ok = false;
        slots.pop_back();
    }
    return ok;
}

}  // namespace strata::program::stage_reserve
