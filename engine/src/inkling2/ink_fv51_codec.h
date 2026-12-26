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

struct StateWindow {
    unsigned char first;
    unsigned char second;
    unsigned char third;
    unsigned char shift;
};

template<int Rate>
STRATA_FV51_HD constexpr StateWindow state_window(int symbol) noexcept {
    constexpr int bytes = 18 * Rate;
    // Adding the length of one tile keeps the circular bit offset nonnegative.
    const int start = (symbol + 1) * Rate + 8 * bytes - 16;
    const int first = (start / 8) % bytes;
    return {static_cast<unsigned char>(first),
            static_cast<unsigned char>((first + 1) % bytes),
            static_cast<unsigned char>((first + 2) % bytes),
            static_cast<unsigned char>(8 - start % 8)};
}

STRATA_FV51_HD inline unsigned state_from_window(const unsigned char* tile, StateWindow w) noexcept {
    const unsigned bits = (unsigned(tile[w.first]) << 16) |
                          (unsigned(tile[w.second]) << 8) | unsigned(tile[w.third]);
    return (bits >> w.shift) & 0xffffu;
}

template<int Rate>
STRATA_FV51_HD inline unsigned state(const unsigned char* tile, int symbol) noexcept {
    return state_from_window(tile, state_window<Rate>(symbol));
}

STRATA_FV51_HD inline unsigned round_bf16_bits(unsigned bits) noexcept {
    return (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
}

} // namespace ink2::fv51

#undef STRATA_FV51_HD
