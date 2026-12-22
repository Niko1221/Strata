#pragma once
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

// Verify that a rank >= 2 tensor's payload byte size equals rb * product(shape[1..])
// without integer overflow. Rejects zero trailing dims and truncated rank-3 tensors.
inline bool check_tensor_geometry(uint64_t size, size_t rb, const std::vector<uint64_t>& shape) {
    if (shape.empty()) return false;
    if (shape.size() < 2) return size > 0;
    if (rb == 0) return false;
    uint64_t rows = 1;
    for (size_t i = 1; i < shape.size(); ++i) {
        if (shape[i] == 0 || rows > (std::numeric_limits<uint64_t>::max)() / shape[i]) return false;
        rows *= shape[i];
    }
    return rows <= (std::numeric_limits<uint64_t>::max)() / rb && size == rows * rb;
}

// Slot reuse follows the ordinal in cold_layers, never the physical layer index.
struct MuseTier {
    std::vector<int64_t> cold_layers;
    std::vector<int64_t> ordinal;

    MuseTier(int64_t layers = 0, int64_t hot = -1, bool spread = false) {
        if (layers <= 0) return;
        ordinal.assign(static_cast<size_t>(layers), -1);
        if (hot < 0 || hot >= layers) return;
        const int64_t cold = layers - hot;
        for (int64_t i = 0; i < cold; ++i) {
            // Put the first transfer under a full interval of resident work.
            const int64_t l = spread ? (i + 1) * layers / cold - 1 : hot + i;
            ordinal[l] = i;
            cold_layers.push_back(l);
        }
    }

    static constexpr int prefetch_slot(size_t ord, int slots) noexcept {
        return slots > 0 ? static_cast<int>(ord % static_cast<size_t>(slots)) : 0;
    }

    static constexpr size_t initial_prefetch_count(size_t cold_count, int slots) noexcept {
        const size_t keep = slots > 1 ? static_cast<size_t>(slots - 1) : 0;
        return keep < cold_count ? keep : cold_count;
    }

    static constexpr bool has_next_prefetch(size_t ord, size_t cold_count, int slots) noexcept {
        if (slots <= 1) return false;
        const size_t ahead = static_cast<size_t>(slots - 1);
        return ahead < cold_count && ord < cold_count - ahead;
    }

    static constexpr size_t next_prefetch_ord(size_t ord, int slots) noexcept {
        return ord + static_cast<size_t>(slots > 1 ? slots - 1 : 0);
    }

    bool cold(int64_t layer) const {
        return layer >= 0 && layer < (int64_t) ordinal.size() && ordinal[layer] >= 0;
    }
};
