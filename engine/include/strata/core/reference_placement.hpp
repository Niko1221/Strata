#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace strata::core {

// Build the smaller cache's membership from the loaded profile. Physical slot
// numbers are addresses, not ranks. Validate the larger prefix before using it.
inline const char* reference_membership(const std::vector<std::pair<int32_t, int32_t>>& profile,
                                        const std::vector<int32_t>& resident, int64_t layers, int64_t experts,
                                        int64_t physical, int64_t reference, std::vector<uint8_t>& hits) {
    if (reference > physical) return "reference exceeds the resident expert count";
    if (reference <= 0 || layers <= 0 || experts <= 0 || physical >= int64_t(resident.size()) ||
        profile.size() != resident.size() || resident.size() / size_t(experts) != size_t(layers) ||
        resident.size() % size_t(experts) != 0)
        return "requires a complete ranked profile and a partial expert cache";
    std::vector<uint8_t> seen(resident.size()), used(size_t(physical), 0);
    std::vector<uint8_t> mask(resident.size());
    for (size_t i = 0; i < profile.size(); ++i) {
        const auto [layer, expert] = profile[i];
        if (layer < 0 || layer >= layers || expert < 0 || expert >= experts)
            return "invalid expert profile entry";
        const size_t index = size_t(layer) * size_t(experts) + size_t(expert);
        if (seen[index]) return "duplicate expert profile entry";
        seen[index] = 1;
        const int32_t slot = resident[index];
        if ((slot >= 0) != (i < size_t(physical)) || slot >= physical)
            return "resident experts do not match the ranked profile prefix";
        if (slot >= 0 && used[slot]++) return "duplicate resident slot";
        mask[index] = i < size_t(reference);
    }
    hits.swap(mask);
    return nullptr;
}

// Call once per distinct expert in first-use order. A newly resident expert
// can avoid a transfer, but still consumes its place in the reference queue.
// Past the cutoff, even a physical cache hit must use the CPU.
struct ReferenceWindow {
    int64_t remaining;
    bool cpu(bool reference_hit) {
        if (reference_hit) return false;
        if (remaining == 0) return true;
        --remaining;
        return false;
    }
};
} // namespace strata::core
