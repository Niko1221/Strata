// include/strata/core/kv_grow_rules.hpp - the elastic K/V (--kv-grow) once the expert cache is known.
//
// When --kv-grow is accepted at session init, every QSA pool lives in its own VMM range with physical memory for its
// first cells only (16,384 by default; layer.cpp). From then on a request may only run once its cells are mapped, so the
// K/V must be able to grow for the whole run. It grows in two ways: the expert cache gives it the chunks of slots just
// below the prompt path's loan (the experts there are given up), and when the cache has nothing to give, new VRAM.
// The cache can give slots only with a VMM range of its own, a residency table, an expert source to compute the given-up
// experts from, and a top above its floor; without one of those the K/V still grows, from new VRAM alone. (Before, the
// whole elastic K/V was switched off in that case while its pools stayed at their first cells, and a longer prompt wrote
// past them: an illegal memory access.)
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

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

/// The refill when the K/V hands cache slots back (kvg_trim): which expert each returned slot gets.
/// `taken[s]`: the expert the cache lost when the K/V took slot s (-1: none recorded); `room[s]`: slot s's bytes;
/// `resident[i]`: expert i is in VRAM now; `bytes[i]`: expert i's bytes; `profile`: experts, hottest first.
/// A slot first gets back the expert lost for it, when that one is still out of VRAM and fits; otherwise the hottest
/// expert out of VRAM that fits. An expert too big for one slot stays a candidate for the next (a single forward walk
/// over the profile dropped it for good, so a cache with slots of several sizes could stay short of experts after
/// every trim). Returns, per slot, the expert to copy in (-1: none).
inline std::vector<int32_t> kv_refill_plan(const std::vector<int32_t>& taken, const std::vector<uint64_t>& room,
                                           std::vector<char> resident, const std::vector<uint64_t>& bytes,
                                           const std::vector<int32_t>& profile) {
    std::vector<int32_t> plan(room.size(), -1);
    auto fits = [&](int32_t i, size_t s) {
        return i >= 0 && (size_t) i < resident.size() && !resident[(size_t) i] && bytes[(size_t) i] <= room[s];
    };
    for (size_t s = 0; s < room.size(); ++s)   // the exact return first, so the cache is what it was before the grow
        if (s < taken.size() && fits(taken[s], s)) {
            plan[s] = taken[s];
            resident[(size_t) taken[s]] = 1;
        }
    size_t first = 0;   // profile entries before `first` are all resident: no need to look at them again
    for (size_t s = 0; s < room.size(); ++s) {
        if (plan[s] >= 0) continue;
        while (first < profile.size() && (profile[first] < 0 || resident[(size_t) profile[first]])) ++first;
        for (size_t k = first; k < profile.size(); ++k)
            if (fits(profile[k], s)) {
                plan[s] = profile[k];
                resident[(size_t) profile[k]] = 1;
                break;
            }
    }
    return plan;
}

}  // namespace strata::core
