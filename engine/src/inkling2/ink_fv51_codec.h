// MIT License - Copyright (c) 2026 Strata contributors
#pragma once

#if defined(__CUDACC__)
#define STRATA_FV51_HD __host__ __device__
#else
#define STRATA_FV51_HD
#endif

namespace ink2::fv51 {

inline constexpr int symbols_per_tile = 144;
inline constexpr int columns_per_tile = symbols_per_tile * 4;

template<int Rate>
STRATA_FV51_HD inline unsigned state(const unsigned char* tile, int symbol) noexcept {
    constexpr int bytes = 18 * Rate;
    // Adding the length of one tile keeps the circular bit offset nonnegative.
    const int start = (symbol + 1) * Rate + 8 * bytes - 16;
    const int first = (start / 8) % bytes;
    const unsigned window = (unsigned(tile[first]) << 16) |
                            (unsigned(tile[(first + 1) % bytes]) << 8) |
                             unsigned(tile[(first + 2) % bytes]);
    return (window >> (8 - start % 8)) & 0xffffu;
}

STRATA_FV51_HD inline unsigned round_bf16_bits(unsigned bits) noexcept {
    return (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
}

} // namespace ink2::fv51

#undef STRATA_FV51_HD
