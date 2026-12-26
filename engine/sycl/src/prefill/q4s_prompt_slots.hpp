#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::prefill::q4s_prompt {
inline constexpr size_t MiB = 1024 * 1024;
inline constexpr size_t experts = 256;

struct Region {
    uint8_t* address = nullptr;
    size_t bytes = 0;
    uint8_t* take(size_t size) {
        if (!address || !size || size > bytes) return nullptr;
        auto* next = address;
        address += size;
        bytes -= size;
        return next;
    }
};

// Only full 64-row blocks after the largest live batch may hold weights.
// Allocation rows can exceed the route count in the last prompt chunk.
inline Region batch_tail(float* base, size_t capacity, size_t width, size_t routes, size_t live) {
    if (!base || routes > capacity || live > routes) return {};
    const size_t spare = (routes - live) / 64 * 64;
    return {reinterpret_cast<uint8_t*>(base + (routes - spare) * width), spare * width * sizeof(float)};
}

} // namespace strata::prefill::q4s_prompt
