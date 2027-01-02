// include/strata/kernels/q3_k_scale.hpp - the 6-bit signed scale `is` (0..15) of a Q3_K block, branch-free.
//
// A Q3_K block keeps 16 scales in 12 bytes: the low nibble of scale `is` is byte is & 7, low or high half by is >> 3;
// its high two bits are byte 8 + (is & 3), bit pair is >> 2.  This gives the same integer as the four-case select it
// replaces (src/kernels/q3_k_scale_test.cpp checks every `is` against every value of the two bytes it reads), which
// compiled to divergent branches on RDNA2 because each lane of a warp decodes its own `is`.
// One function for the device kernels and for the host test.
#pragma once

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_Q3K_SCALE_HD __host__ __device__ __forceinline__
#define STRATA_Q3K_SCALE_RESTRICT __restrict__
#else
#define STRATA_Q3K_SCALE_HD inline
#define STRATA_Q3K_SCALE_RESTRICT
#endif

namespace strata::kernels {

STRATA_Q3K_SCALE_HD int q3_k_scale_at(const uint8_t* STRATA_Q3K_SCALE_RESTRICT scales, int is) {
    const int lo = (scales[is & 7] >> (4 * (is >> 3))) & 0xF;
    const int hi = (scales[8 + (is & 3)] >> (2 * (is >> 2))) & 3;
    return (lo | (hi << 4)) - 32;
}

}  // namespace strata::kernels
