// engine/src/nemochonk/pack/metal/nc_conv_cache_plan.hpp
// Pure-C++ admission, superseded-prefix pruning, and LRU eviction logic for
// Metal NemoChonk conversation-cache parking (`nc_engine.mm:park_live`).
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::nemochonk_metal {

struct ConvCacheSlotView {
    size_t bytes = 0;
    uint64_t used = 0;
    bool protected_slot = false;
    bool superseded_prefix = false;
};

struct ConvCacheParkPlan {
    bool admit = false;
    std::vector<bool> drop;
    uint64_t lru_evictions = 0;
};

// Decide whether a new snapshot of size `need_bytes` can be parked without
// discarding existing snapshots when admission fails.
//
// 1. Capacity (slots and bytes alongside any protected slot) is checked BEFORE
//    dropping superseded prefixes or LRU victims.
// 2. When admitted, non-protected superseded prefixes are dropped first without
//    incrementing `lru_evictions`, then oldest non-protected slots are evicted
//    until the new snapshot fits in both slot count and byte budget.
inline ConvCacheParkPlan plan_metal_conv_park(
    const std::vector<ConvCacheSlotView>& slots,
    size_t need_bytes,
    size_t max_bytes,
    int max_slots)
{
    ConvCacheParkPlan plan;
    plan.drop.assign(slots.size(), false);
    if (max_slots <= 0 || need_bytes > max_bytes) return plan;

    size_t protected_bytes = 0;
    int protected_count = 0;
    size_t remaining_bytes = 0;
    int remaining_count = int(slots.size());
    for (const auto& s : slots) {
        remaining_bytes += s.bytes;
        if (s.protected_slot) {
            ++protected_count;
            if (s.bytes > max_bytes - protected_bytes) return plan;
            protected_bytes += s.bytes;
        }
    }
    if (protected_count >= max_slots || protected_bytes > max_bytes - need_bytes) return plan;

    for (size_t i = 0; i < slots.size(); ++i) {
        if (!slots[i].protected_slot && slots[i].superseded_prefix) {
            plan.drop[i] = true;
            remaining_bytes -= slots[i].bytes;
            --remaining_count;
        }
    }

    while (remaining_count >= max_slots || remaining_bytes > max_bytes - need_bytes) {
        size_t victim = slots.size();
        for (size_t i = 0; i < slots.size(); ++i) {
            if (plan.drop[i] || slots[i].protected_slot) continue;
            if (victim == slots.size() || slots[i].used < slots[victim].used) victim = i;
        }
        if (victim == slots.size()) {
            plan.drop.assign(slots.size(), false);
            plan.lru_evictions = 0;
            return plan;
        }
        plan.drop[victim] = true;
        remaining_bytes -= slots[victim].bytes;
        --remaining_count;
        ++plan.lru_evictions;
    }

    plan.admit = true;
    return plan;
}

}  // namespace strata::nemochonk_metal
