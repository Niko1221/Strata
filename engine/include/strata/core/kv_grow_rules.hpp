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
#include <cstddef>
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

/// Whether `kvg_trim` should move a tail slot's current occupant back into a reclaimed front slot (`m.src`):
/// only when the tail slot is strictly larger than the front slot (`dst_room > src_room`, avoiding wasted D2D
/// copies on uniform-layer models and preventing capacity downgrades across repeated grow/trim cycles) and the
/// current occupant's blob fits inside the reclaimed front slot.
inline bool kv_trim_should_undo_move(uint64_t src_room, uint64_t dst_room, uint64_t occupant_blob_bytes) {
    return dst_room > src_room && occupant_blob_bytes > 0 && occupant_blob_bytes <= src_room;
}

// A partial trim can put small experts in large slots without a matching recorded move.
// Once every slot is mapped, fill remaining holes by moving residents into smaller slots.
// A negative source means a load from the expert source. Replay in order on one stream.
struct KvRefillMove {
    int32_t expert, src, dst;
};

template<class Room, class Bytes>
std::vector<KvRefillMove> kv_full_refill(const std::vector<int32_t>& resident, int64_t slots,
                                         Room room, Bytes bytes) {
    std::vector<KvRefillMove> plan;
    if (slots != (int64_t) resident.size() ||
        std::none_of(resident.begin(), resident.end(), [](int32_t s) { return s < 0; })) return plan;

    std::vector<int32_t> owner(resident.size(), -1);
    std::vector<uint8_t> placed(resident.size(), 0);
    for (size_t i = 0; i < resident.size(); ++i) {
        const int32_t s = resident[i];
        if (s < 0) continue;
        if (s >= slots || owner[s] >= 0) return {};
        owner[s] = (int32_t) i;
    }
    for (int32_t hole = 0; hole < slots; ++hole) {
        if (owner[hole] >= 0) continue;
        int32_t dst = hole;
        for (;;) {
            const uint64_t cap = room(dst);
            // Each hop strictly increases capacity. Stop as soon as a missing expert fits.
            int32_t fit = -1;
            for (size_t i = 0; i < resident.size(); ++i) {
                if (resident[i] >= 0 || placed[i] || !bytes(i) || bytes(i) > cap) continue;
                if (fit < 0 || bytes(i) > bytes(fit)) fit = (int32_t) i;
            }
            if (fit >= 0) {
                plan.push_back({fit, -1, dst});
                owner[dst] = fit;
                placed[fit] = 1;
                break;
            }
            int32_t donor = -1;
            for (int32_t s = 0; s < slots; ++s) {
                if (owner[s] < 0 || room(s) <= cap || (donor >= 0 && room(s) <= room(donor))) continue;
                if (kv_trim_should_undo_move(cap, room(s), bytes(owner[s]))) donor = s;
            }
            if (donor < 0) return {};
            plan.push_back({owner[donor], donor, dst});
            owner[dst] = owner[donor];
            owner[donor] = -1;
            dst = donor;
        }
    }
    return plan;
}

}  // namespace strata::core
