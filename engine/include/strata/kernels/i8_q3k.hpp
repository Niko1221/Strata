// Packed Q3_K decode shared by the CUDA/HIP prompt tiles and the host arithmetic test.
#pragma once

#include <cstdint>

namespace strata::kernels {

// Four codes from one of the eight 32-value slices. Set the top bit before
// subtracting the bias so no byte can borrow from its neighbour.
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
constexpr uint32_t i8_q3k_codes(uint32_t low, uint32_t mask, int ib) {
    const uint32_t lo = (low >> (2 * (ib & 3))) & 0x03030303u;
    const uint32_t hi = ((mask >> ib) & 0x01010101u) << 2;
    return ((lo | hi | 0x80808080u) - 0x04040404u) ^ 0x80808080u;
}

// Both 16-value scales at once. The low nibbles repeat after four slices,
// the top two bits after two. Return two biased bytes (subtract 32 on unpack).
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
constexpr uint32_t i8_q3k_scales(uint32_t low, uint32_t high, int ib) {
    return ((low >> (4 * (ib >> 2))) & 0x0f0fu) | (((high >> (2 * (ib >> 1))) & 0x0303u) << 4);
}

}  // namespace strata::kernels
