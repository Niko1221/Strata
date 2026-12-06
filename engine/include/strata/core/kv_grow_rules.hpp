// include/strata/core/kv_grow_rules.hpp - the elastic K/V (--kv-grow) once the expert cache is known.
//
// When --kv-grow is accepted at session init, every QSA pool lives in its own VMM range with physical memory for its
// first cells only (16,384 by default; layer.cpp). From then on a request may only run once its cells are mapped, so the
// K/V must be able to grow for the whole run. It grows in two ways: the expert cache gives it the chunks of slots just
// below the prompt path's loan (the experts there are given up), and when that pre-loan band reaches `floor`, it can
// retreat the prompt loan boundary upward into the tail loan region (leaving at least `min_loan_slots` for a minimum
// prompt chunk and keeping at least `floor` total mapped expert slots) before falling back to new VRAM.
// The cache can give slots only with a VMM range of its own, a residency table, an expert source to compute the given-up
// experts from, and at least one donatable slot (below `top` above `floor`, or above `top` up to `top_cap`); without one
// of those the K/V still grows, from new VRAM alone. (Before, the whole elastic K/V was switched off in that case while
// its pools stayed at their first cells, and a longer prompt wrote past them: an illegal memory access.)
#pragma once

#include <algorithm>
#include <cstdint>

namespace strata::core {

struct KvGrowStart {
    bool on = false;          ///< the K/V grows before a request that needs more cells (the pools are elastic)
    bool from_cache = false;  ///< ... and the expert cache gives it slots; false: new VRAM only, the cache stays whole
};

struct KvGrowBand {
    int64_t lo = 0;   ///< new lower unmapped boundary (<= old lo)
    int64_t top = 0;  ///< new upper unmapped boundary (>= old top)
};

struct KvTrimRemap {
    int64_t top_lo = 0, top_hi = 0;      ///< [top_lo, top_hi) chunks to map first (restoring [top_init, top))
    int64_t front_lo = 0, front_hi = 0;  ///< [front_lo, front_hi) chunks to map second (restoring [lo, min(top, top_init)))
};

/// Upper bound on `kvg.top` when elastic K/V retreats the prompt loan boundary after `[floor, lo)` is exhausted.
/// Preserves at least `min_loan_slots` mapped tail slots for the prompt path and keeps total mapped cache slots
/// `lo_after_front + (slots - top) >= floor` (honoring `STRATA_KV_GROW_FLOOR`). Never lowers `top_init` or exceeds
/// `slots`. When `can_retreat` is false (no prompt loan or non-relayoutable `--prefill-head-alias`), returns `top_init`.
inline int64_t kv_grow_top_cap(int64_t slots, int64_t top_init, int64_t lo_after_front, int64_t floor,
                               int64_t min_loan_slots, bool can_retreat) {
    if (!can_retreat || slots <= 0) return top_init;
    const int64_t keep_loan = std::max<int64_t>(0, min_loan_slots);
    const int64_t keep_floor = std::max<int64_t>(0, floor - std::max<int64_t>(0, lo_after_front));
    const int64_t tail_keep = std::max<int64_t>(keep_loan, keep_floor);
    return std::min<int64_t>(slots, std::max<int64_t>(top_init, slots - tail_keep));
}

/// `pools_elastic`: the session's pools were made elastic at init (qsa_kv_elastic()). `cache_vmm`: the expert cache
/// is one VMM range; `residency`: a residency table on the device and the host; `source`: an expert source; `top`: the
/// slot the K/V takes room below first (the startup prompt loan starts there); `floor`: the slots the cache always
/// keeps; `top_cap`: optional upper bound for retreating `top` into the prompt loan tail (< 0 defaults to `top`).
inline KvGrowStart kv_grow_start(bool pools_elastic, bool cache_vmm, bool residency, bool source, int64_t top,
                                 int64_t floor, int64_t top_cap = -1) {
    const int64_t eff_top_cap = top_cap < 0 ? top : std::max<int64_t>(top, top_cap);
    KvGrowStart s;
    s.on = pools_elastic;
    s.from_cache = pools_elastic && cache_vmm && residency && source && (top > floor || eff_top_cap > top);
    return s;
}

/// The cells one grow maps for a request that needs `cells`: whole steps of `step` cells, at most the context.
inline int64_t kv_grow_target(int64_t cells, int64_t step, int64_t max_context) {
    return std::min<int64_t>(max_context, (cells + step - 1) / step * step);
}

/// Plans the contiguous unmapped slot band `[lo, top)` for one `kvg_ensure` growth step:
/// 1. Lowers `lo` toward `floor` first so short/medium growth leaves the startup prompt loan region untouched.
/// 2. Only when `[floor, lo)` is exhausted and `spare_chunks + freeable_chunks(lo, top) < need_chunks`, advances
///    `top` up to `kv_grow_top_cap(slots, top, lo, floor, min_loan_slots, can_retreat)`.
/// 3. Tightens `top` then `lo` back to the narrowest band achieving the same `freeable_chunks`, avoiding vacating
///    unaligned boundary slots (or shrinking the prompt loan) for zero additional freed VMM chunks.
template <typename FreeableFn>
inline KvGrowBand kv_grow_plan_band(int64_t lo, int64_t top, int64_t slots, int64_t floor, int64_t min_loan_slots,
                                    bool can_retreat, int64_t need_chunks, int64_t spare_chunks,
                                    FreeableFn&& freeable_chunks) {
    KvGrowBand b{lo, top};
    while (spare_chunks + freeable_chunks(b.lo, b.top) < need_chunks && b.lo > floor) --b.lo;
    const int64_t top_cap = kv_grow_top_cap(slots, top, b.lo, floor, min_loan_slots, can_retreat);
    while (spare_chunks + freeable_chunks(b.lo, b.top) < need_chunks && b.top < top_cap) ++b.top;
    const int64_t gained = freeable_chunks(b.lo, b.top);
    while (b.top > top && freeable_chunks(b.lo, b.top - 1) == gained) --b.top;
    while (b.lo < lo && freeable_chunks(b.lo + 1, b.top) == gained) ++b.lo;
    return b;
}

/// Lowest cache slot a prompt loan may start at while elastic K/V holds unmapped VMM chunks in `[kv_lo, kv_top)`.
inline int64_t kv_lend_min_first(int64_t lend_keep, bool kv_active_on_cache, int64_t kv_lo, int64_t kv_top) {
    if (kv_active_on_cache && kv_lo < kv_top) return std::max<int64_t>(lend_keep, kv_top);
    return lend_keep;
}

/// Largest 256-token-aligned chunk `<= want` (down to `min_chunk`) whose prompt loan fits inside `avail_slots`
/// (`1 <= slots_for(c) <= avail_slots`). Scans linearly on the 256-token grid because ring sizing around
/// `g_ring_small_max` (#2090) makes `slots_for(c)` non-monotonic. Returns 0 when no chunk fits.
template <typename SlotsFn>
inline int64_t kv_lend_fit_chunk(int64_t want, int64_t avail_slots, SlotsFn&& slots_for, int64_t min_chunk = 256) {
    if (want <= 0 || avail_slots <= 0) return 0;
    const int64_t k0 = slots_for(want);
    if (k0 > 0 && k0 <= avail_slots) return want;
    constexpr int64_t kStep = 256;
    const int64_t floor_c = std::max<int64_t>(1, min_chunk);
    for (int64_t c = ((want - 1) / kStep) * kStep; c >= floor_c; c -= kStep) {
        const int64_t k = slots_for(c);
        if (k > 0 && k <= avail_slots) return c;
    }
    if (floor_c % kStep != 0 && floor_c < want) {
        const int64_t k = slots_for(floor_c);
        if (k > 0 && k <= avail_slots) return floor_c;
    }
    return 0;
}

/// Plans two-phase chunk remapping for `kvg_trim` given `spare_chunks` freed VMM chunks inside `[c0, c1)`:
/// Phase 1 maps from `c1 - 1` downward toward `max(c0, c_init)` so any retreated prompt-loan tail recovers first;
/// Phase 2 maps any leftover spare chunks from `c0` upward toward `max(c0, c_init)` (or `c1` when `!top_retreated`).
template <typename MappedFn>
inline KvTrimRemap kv_grow_trim_plan(int64_t c0, int64_t c1, int64_t c_init, bool top_retreated, int64_t spare_chunks,
                                     MappedFn&& is_mapped) {
    KvTrimRemap out;
    if (c1 <= c0 || spare_chunks <= 0) return out;
    int64_t rem = spare_chunks;
    const int64_t split = top_retreated ? std::min<int64_t>(c1, std::max<int64_t>(c0, c_init)) : c1;
    if (top_retreated && split < c1 && rem > 0) {
        int64_t cbegin = c1;
        for (int64_t c = c1 - 1; c >= split && rem > 0; --c) {
            if (!is_mapped(c)) {
                cbegin = c;
                --rem;
            }
        }
        if (cbegin < c1) {
            out.top_lo = cbegin;
            out.top_hi = c1;
        }
    }
    if (rem > 0 && c0 < split) {
        int64_t cend = c0;
        for (int64_t c = c0; c < split && rem > 0; ++c) {
            if (!is_mapped(c)) {
                cend = c + 1;
                --rem;
            }
        }
        if (cend > c0) {
            out.front_lo = c0;
            out.front_hi = cend;
        }
    }
    return out;
}

/// Advances `lo` upward and retreats `top` downward across newly mapped slots after `kvg_trim` chunk remapping.
/// Guarantees `lo <= top`, never lets `lo` cross `top_init`, and never lets `top` cross `max(top_init, lo)`,
/// preventing band inversion and duplicate slot refills when sub-granularity (< 2 MiB) slots share an unaligned
/// left boundary chunk that remained mapped across a partial trim.
template <typename SlotMappedFn>
inline KvGrowBand kv_grow_trim_bounds(int64_t lo, int64_t top, int64_t top_init, SlotMappedFn&& slot_mapped) {
    KvGrowBand b{lo, top};
    while (b.top > top_init && b.top > b.lo && slot_mapped(b.top - 1)) --b.top;
    const int64_t lo_cap = std::min<int64_t>(b.top, top_init);
    while (b.lo < lo_cap && slot_mapped(b.lo)) ++b.lo;
    return b;
}

}  // namespace strata::core
