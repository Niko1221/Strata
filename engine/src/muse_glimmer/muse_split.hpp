#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>

namespace strata::muse_glimmer {

// Keep the two endpoints in PCI order. The largest affordable prefix and
// suffix bound every fully resident cut, including nonuniform MoE layers.
// Subtract costs instead of summing them so overflow cannot create capacity.
// A zero result leaves the original tier planner in control.
inline size_t resident_cut(std::span<const uint64_t> layer_bytes,
                           uint64_t left, uint64_t right, size_t preferred) noexcept {
    if (layer_bytes.size() < 2) return 0;
    size_t last=0, first=layer_bytes.size();
    while (last+1 < layer_bytes.size() && layer_bytes[last] <= left)
        left -= layer_bytes[last++];
    while (first>1 && layer_bytes[first-1] <= right)
        right -= layer_bytes[--first];
    return first > last ? 0 : std::clamp(preferred,first,last);
}

}  // namespace strata::muse_glimmer
