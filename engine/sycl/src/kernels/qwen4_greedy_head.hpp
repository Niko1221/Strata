#pragma once

#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>

namespace strata::kernels::qwen4_greedy {

inline constexpr int vocab = 248320;
inline constexpr size_t high_bytes = size_t(vocab) * 1024;
// The last 64 KiB serve first as a temporary scale reduction, then as
// per-window work space and a copy of the eight possible Q8_1 inputs.
inline constexpr size_t saved_offset = high_bytes + 32768;
inline constexpr size_t bytes = high_bytes + 65536;

constexpr bool fits(size_t available, size_t reserve) {
    constexpr size_t workspace = size_t{512} << 20;
    return available >= bytes && available - bytes >= (reserve > workspace ? reserve : workspace);
}

// The original planar head stays registered throughout. Read the high
// three bits first and the fourth bit only for possible winners. Both
// bounds are for the greedy argmax only. Each surviving row is
// evaluated with all six bits and an excluded row gets negative infinity.
bool prepare(const void* weights, uint8_t* scratch, float& peak, sycl::queue& q);
bool select(const void* weights, uint8_t* scratch, float peak, int rows, const void* xq, float* scores, sycl::queue& q);

} // namespace strata::kernels::qwen4_greedy
