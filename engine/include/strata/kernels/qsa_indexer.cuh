#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace strata::kernels::qsa {

// Host selection only. Each model supplies its own score, pooling and tail rules.
// Ties prefer earlier tokens; attention consumes the selected positions in time order.
inline std::vector<int32_t> top_k_indices(const float* scores, int64_t count, int64_t budget,
                                          bool guard = true) {
    if (count < 0 || count > INT32_MAX || budget < 0)
        throw std::invalid_argument("invalid sparse attention selection size");
    const auto k = std::min(count, budget);
    if (!k) return {};
    if (k < count && !scores) throw std::invalid_argument("missing sparse attention scores");
    std::vector<int32_t> positions(static_cast<std::size_t>(count));
    std::iota(positions.begin(), positions.end(), 0);
    if (k == count) return positions;
    const auto score = [&](int32_t i) {
        const float v = scores[i];
        // NaN must never enter the comparator, even when infinities are allowed.
        return (guard ? std::isfinite(v) : !std::isnan(v)) ? v : -std::numeric_limits<float>::infinity();
    };
    std::partial_sort(positions.begin(), positions.begin() + k, positions.end(),
                      [&](int32_t a, int32_t b) {
                          const float x = score(a), y = score(b);
                          return x == y ? a < b : x > y;
                      });
    positions.resize(static_cast<std::size_t>(k));
    std::sort(positions.begin(), positions.end());
    return positions;
}

} // namespace strata::kernels::qsa
