// include/strata/core/kv_grow_rules.hpp - the elastic K/V (--kv-grow) once the expert cache is known.
//
// When --kv-grow is accepted at session init, every QSA pool lives in its own VMM range with physical memory for its
// first cells only (16,384 by default; layer.cpp). From then on a request may only run once its cells are mapped, so the
// K/V must be able to grow for the whole run. It grows in two ways: the expert cache gives it the chunks of slots just
// below the prompt path's loan (the experts there are given up), and free VRAM (used first where supported).
// The cache can give slots only with a VMM range of its own, a residency table, an expert source to compute the given-up
// experts from, and a top above its floor; without one of those the K/V still grows, from new VRAM alone. (Before, the
// whole elastic K/V was switched off in that case while its pools stayed at their first cells, and a longer prompt wrote
// past them: an illegal memory access.)
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace strata::core {

struct KvGrowStart {
    bool on = false;          ///< the K/V grows before a request that needs more cells (the pools are elastic)
    bool from_cache = false;  ///< ... and the expert cache gives it slots; false: new VRAM only, the cache stays whole
};

/// `pools_elastic`: the session's pools were made elastic at init (qsa_kv_elastic()). `cache_vmm`: the expert cache
/// is one VMM range; `residency`: a residency table on the device and the host; `source`: an expert source; `top`: the
/// slot the K/V may take room below (the prompt path's loan starts there); `floor`: the slots the cache always keeps.
inline KvGrowStart kv_grow_start(bool pools_elastic, bool cache_vmm, bool residency, bool source, int64_t top,
                                 int64_t floor) {
    KvGrowStart s;
    s.on = pools_elastic;
    s.from_cache = pools_elastic && cache_vmm && residency && source && top > floor;
    return s;
}

/// The cells one grow maps for a request that needs `cells`: whole steps of `step` cells, at most the context.
inline int64_t kv_grow_target(int64_t cells, int64_t step, int64_t max_context) {
    return std::min<int64_t>(max_context, (cells + step - 1) / step * step);
}

/// Whole VMM chunks still needed from the cache after spending spare VRAM. Keep the requested
/// reserve (at least 960 MiB) and one extra chunk for rounding. A failed memory query passes zero.
inline int64_t kv_grow_cache_need(int64_t need, uint64_t free_bytes, uint64_t chunk, int64_t reserve_mib) {
    if (need <= 0) return 0;
    const uint64_t keep_mib = static_cast<uint64_t>(std::max<int64_t>(960, reserve_mib));
    if (chunk == 0 || keep_mib > (free_bytes >> 20)) return need;
    const uint64_t chunks = (free_bytes - (keep_mib << 20)) / chunk;
    if (chunks <= 1) return need;
    return need - static_cast<int64_t>(std::min<uint64_t>(chunks - 1, static_cast<uint64_t>(need)));
}

struct KvColdCandidate {
    float heat = 0.0f;
    int32_t expert = -1;
    int32_t slot = -1;
    uint64_t slot_room = 0;
};

/// Pick the coldest candidate in `cold` (sorted hottest-first, so `cold[n - 1]` is coldest) that is strictly colder
/// than `moving_heat` and has `slot_room >= need_bytes`. Scanning past smaller-layer tail slots avoids head-of-line
/// blocking on mixed-quant / heterogeneous models where a single small `cold.back()` slot would otherwise force every
/// subsequent hotter large-layer expert in `[kvg.lo, kvg.top)` to evict directly to RAM. Breaks exact-heat ties in
/// favor of the tightest fitting slot. Returns `-1` if no candidate fits.
inline int64_t kv_ensure_pick_cold_victim(const KvColdCandidate* cold, size_t n, float moving_heat,
                                          uint64_t need_bytes) {
    if (cold == nullptr || n == 0 || need_bytes == 0) return -1;
    int64_t best = -1;
    for (size_t k = n; k-- > 0;) {
        if (!(cold[k].heat < moving_heat)) break;   // sorted hottest-first: earlier entries are >= moving_heat
        if (best >= 0 && cold[k].heat > cold[(size_t) best].heat) break;   // strictly hotter than coldest fit
        if (cold[k].slot_room >= need_bytes) {
            if (best < 0 || cold[k].slot_room < cold[(size_t) best].slot_room) best = (int64_t) k;
        }
    }
    return best;
}

/// Minimum starting slot index `lend()` may borrow from `xcache` (`first = slots - need_p >= min_first`).
/// While elastic K/V (`--kv-grow`) holds unmapped VMM chunks in `[kvg_lo, kvg_top)` (`kvg_from_cache && kvg_lo < kvg_top`),
/// `#2090`'s earlier-loan fallback must stay at or above `kvg_top` so prompt buffers never relayout into unmapped VMM pages.
inline int64_t kv_lend_min_first(int64_t lend_keep, bool kvg_from_cache, int64_t kvg_lo, int64_t kvg_top) {
    return (kvg_from_cache && kvg_lo < kvg_top) ? std::max<int64_t>(lend_keep, kvg_top) : lend_keep;
}

}  // namespace strata::core
