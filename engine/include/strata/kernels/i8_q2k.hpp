// Packed Q2_K decode and split activation-sum packing shared by the CUDA/HIP prompt tiles and the host arithmetic test.
#pragma once

#include <cstdint>

namespace strata::kernels {

// Four 2-bit codes from one of the eight 32-value slices, pre-multiplied by the
// half's 4-bit unsigned scale (0..15). Each byte is at most 3 * 15 = 45 <= 127,
// so unsigned multiplication cannot carry across bytes and fits signed int8.
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
constexpr uint32_t i8_q2k_codes(uint32_t raw, uint32_t scale, int ib) {
    return ((raw >> (2 * (ib & 3))) & 0x03030303u) * (scale & 0x0Fu);
}

// Pack two signed 16-value activation sums (each in [-2048, 2032]) into one
// 32-bit raw shared-memory word using unsigned packing and explicit sign extension.
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
constexpr uint32_t i8_q2k_pack_sums(int sum0, int sum1) {
    return (uint32_t) (uint16_t) (int16_t) sum0 | ((uint32_t) (uint16_t) (int16_t) sum1 << 16);
}

#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
constexpr int i8_q2k_sum0(uint32_t packed) {
    return (int) (int16_t) (packed & 0xFFFFu);
}

#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
constexpr int i8_q2k_sum1(uint32_t packed) {
    return (int) (int16_t) (packed >> 16);
}

}  // namespace strata::kernels
