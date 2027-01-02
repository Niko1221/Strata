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

// BF16 (GGUF type 30): 2 bytes per value, exact 0-ULP shift into IEEE-754 binary32 upper half.
inline void dequant_bf16_row(const uint8_t* src, int n, float* dst) {
    for (int i = 0; i < n; ++i) {
        uint16_t raw = 0;
        std::memcpy(&raw, src + 2 * i, 2);
        const uint32_t bits = static_cast<uint32_t>(raw) << 16;
        std::memcpy(dst + i, &bits, 4);
    }
}

// F16 (GGUF type 1): 2 bytes per value, exact 0-ULP IEEE-754 binary16 -> binary32 (subnormals included).
inline void dequant_f16_row(const uint8_t* src, int n, float* dst) {
    for (int i = 0; i < n; ++i) {
        uint16_t raw = 0;
        std::memcpy(&raw, src + 2 * i, 2);
        dst[i] = half_bits_to_float(raw);
    }
}

inline bool engram_encoding_supported(uint32_t type) noexcept {
    return type == 1u || type == 8u || type == 20u || type == 30u || type == 43u;
}

inline int engram_encoding_row_bytes(uint32_t type, int head_dim) noexcept {
    if (head_dim <= 0) return 0;
    switch (type) {
        case 1u:  // F16
        case 30u: // BF16
            return head_dim * 2;
        case 43u: // F8_E4M3
            return head_dim;
        case 20u: // IQ4_NL
            return (head_dim % 32 == 0) ? (head_dim / 32) * 18 : 0;
        case 8u:  // Q8_0
            return (head_dim % 32 == 0) ? (head_dim / 32) * 34 : 0;
        default:
            return 0;
    }
}

} // namespace strata::hy4_flash
