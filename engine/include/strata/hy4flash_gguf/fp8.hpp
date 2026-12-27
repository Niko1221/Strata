#pragma once
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace strata::hy4_flash {

// OCP E4M3FN, matching llama.cpp's ggml_f8_e4m3_to_fp32. A lookup avoids
// exponent arithmetic in the random-row Engram hot path; conversion is exact.
inline void dequant_f8_e4m3_row(const uint8_t* src, int n, float* dst) {
    static const std::array<float, 256> values = [] {
        std::array<float, 256> table{};
        for (int i = 0; i < 256; ++i) {
            const int magnitude = i & 127, exponent = magnitude >> 3, mantissa = magnitude & 7;
            const float value = magnitude == 127 ? std::numeric_limits<float>::quiet_NaN() :
                exponent == 0 ? std::ldexp(float(mantissa), -9) :
                                std::ldexp(1.f + float(mantissa) / 8.f, exponent - 7);
            table[i] = i & 128 ? -value : value;
        }
        return table;
    }();
    for (int i = 0; i < n; ++i) dst[i] = values[src[i]];
}

// IEEE-754 half -> float (exact helper for IQ4_NL block scales in header-only Engram path).
inline float half_bits_to_float(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 31u, m = h & 1023u;
    uint32_t bits;
    if (e == 0) {
        if (m == 0) {
            bits = sign;
        } else {
            const float v = float(m) * 5.9604644775390625e-8f;
            uint32_t b;
            std::memcpy(&b, &v, 4);
            bits = b | sign;
        }
    } else if (e == 31) {
        bits = sign | 0x7F800000u | (m << 13);
    } else {
        bits = sign | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    std::memcpy(&out, &bits, 4);
    return out;
}

// IQ4_NL (ggml type 20): 32-value blocks of 18 bytes { uint16 d_fp16; uint8 qs[16]; }.
inline void dequant_iq4_nl_row(const uint8_t* src, int n, float* dst) {
    static constexpr int8_t kValuesIq4Nl[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };
    const int nb = n / 32;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src + b * 18;
        uint16_t d_bits;
        std::memcpy(&d_bits, blk, 2);
        const float d = half_bits_to_float(d_bits);
        const uint8_t* qs = blk + 2;
        float* y = dst + b * 32;
        for (int j = 0; j < 16; ++j) {
            y[j] = d * float(kValuesIq4Nl[qs[j] & 0x0Fu]);
            y[j + 16] = d * float(kValuesIq4Nl[qs[j] >> 4]);
        }
    }
}

// BF16 (ggml type 30): 2 bytes per element, upper 16 bits of IEEE-754 float32.
inline void dequant_bf16_row(const uint8_t* src, int n, float* dst) {
    for (int i = 0; i < n; ++i) {
        const uint32_t u = (static_cast<uint32_t>(src[2 * i]) | (static_cast<uint32_t>(src[2 * i + 1]) << 8)) << 16;
        std::memcpy(dst + i, &u, 4);
    }
}

} // namespace strata::hy4_flash
