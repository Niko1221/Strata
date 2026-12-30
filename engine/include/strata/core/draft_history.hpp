#pragma once
#include <cstdint>
#include <cstddef>
#include <vector>

namespace strata::core {
// The last draft window plus room for a turn checkpoint just before the answer.
// Only committed rows are saved. No device addresses, speculative scratch or padding.
struct DraftHistory {
    static constexpr size_t max_rows = 4096;
    static constexpr size_t max_width = 16384;
    uint64_t width = 0;
    std::vector<int32_t> positions;
    std::vector<int8_t> codes;
    std::vector<float> scales;

    size_t bytes() const {
        return positions.capacity() * sizeof(int32_t) + codes.capacity() + scales.capacity() * sizeof(float);
    }
    static size_t bound(size_t width) {
        return width && width <= max_width ? 40 + max_rows * (4 + width + width / 8) : 0;
    }
    bool valid(size_t tokens) const {
        if (!width) return positions.empty() && codes.empty() && scales.empty();
        if (width > max_width || width % 32 || positions.empty() || positions.size() > max_rows ||
            codes.size() != positions.size() * width || scales.size() != codes.size() / 32) return false;
        int32_t prev = -1;
        for (int32_t p : positions) {
            if (p <= prev || size_t(p) >= tokens || tokens - size_t(p) > max_rows) return false;
            prev = p;
        }
        return true;
    }
};
} // namespace strata::core
