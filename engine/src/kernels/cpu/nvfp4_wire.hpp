#pragma once
#include <array>
#include <cstdint>

namespace strata::kernels::cpu::nvwire {
// Decode the serialized bytes, not C++ objects: both rows may start at odd offsets.
inline constexpr int width = 64;
struct Weights {
    const uint8_t* row;
    struct Tile {
        const uint8_t* scales;
        const uint8_t* codes() const { return scales + width / 16; }
    };
    Tile operator[](int i) const { return {row + i * (width / 16 + width / 2)}; }
};
struct Activations {
    const uint8_t* bytes{};
    Activations advance(int n) const { return {bytes + n * (2 + width / 2)}; }
    uint16_t scale(int n) const {
        const auto p = advance(n).bytes;
        return static_cast<uint16_t>(p[0] | (p[1] << 8));
    }
    const uint8_t* samples(int n) const { return advance(n).bytes + 2; }
};
// Twice E2M1 is integral; the existing UE4M3 scale path compensates by 1/2.
inline constexpr auto twice_e2m1 = [] {
    std::array<int8_t, 16> values{};
    for (int code = 0; code < 16; ++code) {
        const int exponent = (code >> 1) & 3;
        const int fraction = code & 1;
        const int magnitude = exponent ? (2 + fraction) << (exponent - 1) : fraction;
        values[code] = static_cast<int8_t>((code & 8) ? -magnitude : magnitude);
    }
    return values;
}();
}  // namespace strata::kernels::cpu::nvwire
