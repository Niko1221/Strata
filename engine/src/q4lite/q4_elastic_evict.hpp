// src/q4lite/q4_elastic_evict.hpp - pure host-segment helpers for on-demand KV-growth eviction in ElasticExperts (q4_elastic.cu).
//
// On partial-VRAM cards (I.arena != nullptr), pre-sizing arena_lo = P - kv_reserve_bytes pins 3.0-5.9 GiB of empty host RAM at startup for
// 256K-512K contexts even when requests stay short.  When STRATA_NV_Q4 / STRATA_BW_Q4 elastic mode is active (lazy_evict = true), arena_lo starts at
// slab_floor(P) and slabs evicted below arena_lo during KV growth allocate incremental ElasticEvictSeg buffers on demand and free them on shrink.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::q4lite {

#define Q4_ELASTIC_HAS_LAZY_EVICT 1

struct ElasticEvictSeg {
    uint64_t lo = 0;
    uint64_t hi = 0;
    uint8_t* ptr = nullptr;
};

inline uint64_t elastic_init_arena_lo_raw(uint64_t prefix_bytes, uint64_t kv_reserve_bytes, bool lazy_evict) {
    if (lazy_evict) return prefix_bytes;
    return prefix_bytes > kv_reserve_bytes ? (prefix_bytes - kv_reserve_bytes) : 0;
}

inline uint8_t* elastic_evict_ptr_for(const std::vector<ElasticEvictSeg>& segs, uint64_t o, uint64_t e) {
    // Scan newest-first so re-eviction after a partial promotion + card swap never reads an older segment.
    for (size_t i = segs.size(); i-- > 0;) {
        const auto& sg = segs[i];
        if (o >= sg.lo && e <= sg.hi) return sg.ptr + (o - sg.lo);
    }
    return nullptr;
}

inline bool elastic_host_swap_eligible(uint64_t off, uint64_t end, uint64_t prefix, uint64_t arena_lo, uint64_t arena_hi) {
    return off >= std::max(prefix, arena_lo) && end <= arena_hi;
}

inline uint64_t elastic_evict_bytes(const std::vector<ElasticEvictSeg>& segs) {
    uint64_t sum = 0;
    for (const auto& sg : segs) sum += (sg.hi > sg.lo ? sg.hi - sg.lo : 0);
    return sum;
}

template <typename FreeFn>
inline void elastic_prune_promoted_segs(std::vector<ElasticEvictSeg>& segs, uint64_t new_prefix, FreeFn&& free_fn) {
    for (size_t i = 0; i < segs.size();) {
        if (segs[i].hi <= new_prefix) {
            if (segs[i].ptr) free_fn(segs[i].ptr);
            segs.erase(segs.begin() + static_cast<std::ptrdiff_t>(i));
        } else {
            ++i;
        }
    }
}

}  // namespace strata::q4lite
