#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

namespace strata::kernels::cpu::gfx1201_exp {

constexpr uint32_t low = 0x32000000u;   // |gate| = 2^-27
constexpr uint32_t half = 0x3f000000u;
constexpr uint32_t high = 0x43000000u;  // |gate| = 128
constexpr unsigned grid_words = (1u << 24) / 32 * 2;
constexpr unsigned meta = 8;
constexpr unsigned payload = meta + 2 * 26 * 2;

inline float from_bits(uint32_t bits) {
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

// Only published for a fully validated, immutable table. Null selects the
// ordinary CPU formula used by the HIP-matched projection kernels.
#if defined(STRATA_HAS_GFX1201_EXP)
const uint32_t* table();
#else
inline const uint32_t* table() { return nullptr; }
#endif

inline float exp_neg_gate(float gate, const uint32_t* words) {
    if (!words)
        return std::exp2(-gate * 1.4426950408889634f);

    uint32_t bits;
    std::memcpy(&bits, &gate, sizeof(bits));
    const uint32_t mag = bits & 0x7fffffffu;
    const unsigned sign = bits >> 31;
    if (mag < low)
        return 1.0f;
    if (mag >= high) {
        if (mag > 0x7f800000u)
            return gate + gate;
        return sign ? INFINITY : 0.0f;
    }

    if (mag >= half) {
        // Reproduce the rounded HIP log2(e) multiply before indexing v_exp_f32.
        const float y = from_bits(mag) * 0x1.715476p0f;
        if (sign && y >= 128.0f)
            return INFINITY;
        if (!sign && y > 126.0f)
            return 0.0f;
        const uint32_t fixed = static_cast<uint32_t>(y * 0x1p24f);
        const uint32_t frac = fixed & 0xffffffu;
        const auto* pair = words + payload + (1 - sign) * grid_words + (frac >> 5) * 2;
        const uint32_t mask = (1u << (frac & 31)) - 1;
        const uint32_t delta = __builtin_popcount(pair[1] & mask) + ((fixed >> 24) << 23);
        return from_bits(sign ? pair[0] + delta : pair[0] - delta);
    }

    // Small magnitudes can round on either side of a transition in exp.
    // Each group stores an anchor, the cells containing a transition, and
    // the exact input offset of each transition within its cell.
    const uint32_t bin = (mag - low) >> 23;
    const uint32_t* descriptor = words + meta + (sign * 26 + bin) * 2;
    const uint32_t shift = descriptor[1];
    const uint32_t raw = mag & 0x7fffff;
    const uint32_t cell = raw >> shift;
    const uint32_t lane = cell & 31;
    const uint32_t* group = words + descriptor[0] + (cell >> 5) * (2 + shift);
    const uint32_t event = 1u << lane;
    uint32_t count = __builtin_popcount(group[1] & (event - 1));
    if (group[1] & event) {
        const uint32_t where = lane * shift;
        const uint32_t mask = (1u << shift) - 1;
        uint64_t packed;
        std::memcpy(&packed, group + 2 + (where >> 5), sizeof(packed));
        count += (raw & mask) >= ((packed >> (where & 31)) & mask);
    }
    return from_bits(sign ? group[0] + count : group[0] - count);
}

} // namespace strata::kernels::cpu::gfx1201_exp
