#pragma once
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace strata::qwen4_bmg {
// Six bits per coefficient and one FP32 scale per sixteen coefficients.
// A block is accepted only if multiplying back and rounding to BF16 gives
// the exact original 16 words, including the sign of zero.
#ifdef STRATA_Q4_LITE
inline bool fit_hc_up_q6(const uint16_t* source, uint8_t (&codes)[16], float& scale, bool columns = false) {
#else
inline bool fit_hc_up_q6(const uint16_t* source, uint8_t (&codes)[16], float& scale) {
#endif
    float magnitude[16], lower[16], upper[16];
    float peak = 0.f;
    bool neg_zero = false;
    for (int i = 0; i < 16; ++i) {
        const uint32_t bits = source[i] & 0x7fffu;
        if (bits >= 0x7f7fu || (bits && bits < 0x80u)) return false;
        magnitude[i] = std::bit_cast<float>(bits << 16);
        peak = std::max(peak, magnitude[i]);
        neg_zero |= source[i] == 0x8000u;
        if (bits) {
            lower[i] = .5f * (magnitude[i] + std::bit_cast<float>((bits - 1) << 16));
            upper[i] = .5f * (magnitude[i] + std::bit_cast<float>((bits + 1) << 16));
        }
    }
    if (peak == 0.f) {
        scale = 0.f;
        for (int i = 0; i < 16; ++i) codes[i] = source[i] ? 31 : 33;
        return true;
    }
    for (int max_code = 32; max_code >= 1; --max_code) {
        int values[16];
        float low = 0.f, high = std::numeric_limits<float>::infinity();
        bool flip = neg_zero;
        for (int i = 0; i < 16; ++i) {
            values[i] = int(std::lround((magnitude[i] / peak) * float(max_code)));
            if (!values[i]) {
                if (magnitude[i] != 0.f) { high = -1.f; break; }
                continue;
            }
            low = std::max(low, lower[i] / values[i]);
            high = std::min(high, upper[i] / values[i]);
            if (low > high) break;
            flip |= values[i] == 32 && !(source[i] & 0x8000u);
        }
        if (low > high) continue;
        scale = (low + .5f * (high - low)) * (flip ? -1.f : 1.f);
#ifdef STRATA_Q4_LITE
        if (columns) {
            // Round only the internal scale. Check all 16 reconstructed BF16
            // words below, including signed zero, before accepting the packet.
            const uint32_t u = std::bit_cast<uint32_t>(scale);
            scale = std::bit_cast<float>((u + 127u + ((u >> 8) & 1u)) & ~255u);
        }
#endif
        bool exact = true;
        for (int i = 0; i < 16; ++i) {
            const int code = ((source[i] >= 0x8000u) != flip) ? -values[i] : values[i];
            const uint32_t bits = std::bit_cast<uint32_t>(float(code) * scale);
            const uint16_t rounded = uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
            if (code < -32 || code > 31 || rounded != source[i]) { exact = false; break; }
            codes[i] = uint8_t(code + 32);
        }
        if (exact) return true;
    }
    return false;
}

#ifdef STRATA_Q4_LITE
// Each SIMD16 lane consumes two groups of eight, 128 positions apart.
// Keep three sets of four signed codes in the upper six bits of a byte.
// The fourth set occupies two bits in each set. A lane fetches 12 bytes
// of codes and one FP32 scale, then exchanges scales with its neighbor.
// In the row layout this takes one byte per BF16 weight. Column tiles
// put the codes first and the losslessly shortened scales in a second plane.
inline bool pack_hc_up_q6(const uint16_t* source, size_t elements, uint8_t* packed, bool columns = false) {
    if (columns && elements != 4 * 2048 * 256) return false;
    constexpr size_t width = 256;
    if (!elements || elements % width) return false;
    for (size_t row = 0; row < elements; row += width) {
        for (int group = 0; group < 8; group++) {
            uint8_t codes[2][16];
            float scale[2];
            for (int half = 0; half < 2; ++half) {
                if (!fit_hc_up_q6(source + row + half * 128 + 16 * group, codes[half], scale[half], columns)) return false;
                // Unpacking puts the six-bit integer in bits 10..15 of an
                // int16. Only accept exact power-of-two scale conversions.
                if (scale[half] != 0.f && !std::isnormal(scale[half] * 0x1p-10f)) return false;
#else
inline bool pack_hc_up_q6(const uint16_t* source, size_t elements, uint8_t* packed) {
    if (!elements || elements % 16) return false;
    for (size_t i = 0; i < elements; i += 16) {
        uint8_t codes[16];
        float scale;
        if (!fit_hc_up_q6(source + i, codes, scale)) return false;
        for (int j = 0; j < 16; j += 8) {
            uint32_t low = 0;
            uint16_t high = 0;
            for (int k = 0; k < 8; ++k) {
                low |= uint32_t(codes[j + k] & 15) << (4 * k);
                high |= uint16_t((codes[j + k] >> 4) << (2 * k));
#endif
            }
#ifdef STRATA_Q4_LITE
            for (int side = 0; side < 2; ++side) {
                const int lane = 2 * group + side;
                uint32_t words[4]{};
                for (int i = 0; i < 4; ++i) {
                    const int j = 8 * side + i;
                    // The fitted values are biased by 32. Flip the sign bit
                    // to obtain the six-bit two's complement representation.
                    const unsigned last = codes[1][j + 4] ^ 32u;
                    for (int set = 0; set < 3; ++set) {
                        const unsigned v = codes[set / 2][j + (set % 2) * 4] ^ 32u;
                        const unsigned byte = (v << 2) | ((last >> (2 * set)) & 3u);
                        words[set] |= uint32_t(byte) << (8 * i);
                    }
                }
                if (columns) {
                    const size_t output = row / width;
                    const size_t stream = output / 2048, col = output % 2048;
                    const size_t panel = (col / 32 * 4 + stream) * 2 + (col / 16 % 2);
                    const size_t stripe = panel * 8 + group;
                    for (int w = 0; w < 3; ++w) {
                        const size_t word = stripe * 96 + (3 * side + w) * 16 + col % 16;
                        std::memcpy(packed + word * sizeof(uint32_t), &words[w], sizeof(uint32_t));
                    }
                    if (!side) {
                        // The device keeps the codes shifted left by two. Store
                        // both high halves together, followed by the two low bytes.
                        const uint32_t a = std::bit_cast<uint32_t>(scale[0] * .25f);
                        const uint32_t b = std::bit_cast<uint32_t>(scale[1] * .25f);
                        const uint32_t high = (a >> 16) | (b & 0xffff0000u);
                        const uint16_t low = uint16_t(((a >> 8) & 255u) | (b & 0xff00u));
                        auto* dst = packed + elements / 16 * 12 + stripe * 96;
                        std::memcpy(dst + (col % 16) * 4, &high, sizeof(high));
                        std::memcpy(dst + 64 + (col % 16) * 2, &low, sizeof(low));
                    }
                } else {
                    words[3] = std::bit_cast<uint32_t>(scale[side] * 0x1p-10f);
                    std::memcpy(packed + row + lane * sizeof(words), words, sizeof(words));
                }
            }
#else
            std::memcpy(packed + (i + j) / 2, &low, sizeof(low));
            std::memcpy(packed + elements / 2 + (i + j) / 4, &high, sizeof(high));
#endif
        }
#ifndef STRATA_Q4_LITE
        std::memcpy(packed + 3 * elements / 4 + (i / 16) * sizeof(scale), &scale, sizeof(scale));
#endif
    }
    return true;
}
}
