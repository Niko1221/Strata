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
inline bool fit_hc_up_q6(const uint16_t* source, uint8_t (&codes)[16], float& scale) {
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
            }
            std::memcpy(packed + (i + j) / 2, &low, sizeof(low));
            std::memcpy(packed + elements / 2 + (i + j) / 4, &high, sizeof(high));
        }
        std::memcpy(packed + 3 * elements / 4 + (i / 16) * sizeof(scale), &scale, sizeof(scale));
    }
    return true;
}
}
