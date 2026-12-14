// SPDX-License-Identifier: MIT
// engine/include/strata/kernels/sm86_blackwell_compat.hpp
//
// Ampere (sm_86, e.g. RTX 3080) NVFP4 & Blackwell (sm_120, e.g. RTX 5060 Ti)
// compatibility layer in C++20 / CUDA (__host__ __device__).
//
// Purpose:
//   Enables heterogeneous mixed-arch Windows/Linux multi-GPU rigs
//   (RTX 5060 Ti sm_120 + RTX 3080 sm_86) to share identical NVFP4 microscaled
//   buffers (E2M1 x UE4M3, block size 16, max = 6.0 * 448.0 = 2688.0) by
//   providing bit-exact E2M1/UE4M3 codecs, fast FP16/FP32 on-the-fly
//   dequantization for Ampere FP16 Tensor Cores (hmma), deterministic W4A4/W4A8
//   emulated dot products, and a unified Blackwell feature compatibility table.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define STRATA_HD __host__ __device__
#else
#define STRATA_HD
#endif

namespace strata::kernels::sm86_compat {

// -----------------------------------------------------------------------------
// Blackwell NVFP4 format constants (OCP Microscaling E2M1 + UE4M3, block = 16)
// -----------------------------------------------------------------------------

inline constexpr int kNvfp4BlockSize = 16;
inline constexpr float kE2M1Max = 6.0f;
inline constexpr float kUe4M3Max = 448.0f;
inline constexpr float kNvfp4MaxVal = kE2M1Max * kUe4M3Max;  // 2688.0f

/// Exact 16-entry FP4 E2M1 lookup table:
///   bit 3 = sign, bits 2..1 = exponent (bias 1), bit 0 = mantissa.
inline constexpr float kE2M1Lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

/// Packed NVFP4 block of 16 elements (9 bytes total = 4.5 bits/element):
///   - scale_ue4m3: unsigned FP8 E4M3 block scale (bias 7, range 0..448)
///   - qs[8]: 2 E2M1 nibbles per byte (low nibble = even index, high = odd)
struct Nvfp4Block16 {
    uint8_t scale_ue4m3 = 0;
    uint8_t qs[8] = {0, 0, 0, 0, 0, 0, 0, 0};
};
static_assert(sizeof(Nvfp4Block16) == 9, "Nvfp4Block16 must be tightly packed (9 bytes)");

// -----------------------------------------------------------------------------
// Bit-exact E2M1 & UE4M3 codecs (shared CPU / CUDA __host__ __device__)
// -----------------------------------------------------------------------------

/// Decode one 4-bit E2M1 code to FP32.
STRATA_HD inline float e2m1_to_fp32(uint8_t nibble) noexcept {
    return kE2M1Lut[nibble & 0x0Fu];
}

/// Round-to-nearest-even FP32 -> 4-bit E2M1 (matches Blackwell cvt.rn.satfinite.e2m1x2.f32).
STRATA_HD inline uint8_t fp32_to_e2m1(float x) noexcept {
    const uint8_t sign = (x < 0.0f) ? 0x08u : 0x00u;
    const float ax = x < 0.0f ? -x : x;
    // Decision boundaries (ties-to-even for E2M1 magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6}):
    //   0.25 -> 0 (even) vs 0.5 (odd)
    //   0.75 -> 1.0 (even) vs 0.5 (odd)
    //   1.25 -> 1.0 (even) vs 1.5 (odd)
    //   1.75 -> 2.0 (even) vs 1.5 (odd)
    //   2.50 -> 2.0 (even) vs 3.0 (odd)
    //   3.50 -> 4.0 (even) vs 3.0 (odd)
    //   5.00 -> 4.0 (even) vs 6.0 (odd)
    uint8_t mag = 0;
    if (ax <= 0.25f) {
        mag = 0;  // 0.0
    } else if (ax < 0.75f) {
        mag = 1;  // 0.5
    } else if (ax <= 1.25f) {
        mag = 2;  // 1.0
    } else if (ax < 1.75f) {
        mag = 3;  // 1.5
    } else if (ax <= 2.50f) {
        mag = 4;  // 2.0
    } else if (ax < 3.50f) {
        mag = 5;  // 3.0
    } else if (ax <= 5.00f) {
        mag = 6;  // 4.0
    } else {
        mag = 7;  // 6.0 (saturated)
    }
    return static_cast<uint8_t>(sign | mag);
}

/// Decode unsigned FP8 E4M3 (UE4M3, non-negative: bits 6..3 = exp bias 7, bits 2..0 = mant).
/// Note: 0x7F is NaN in E4M3FN and maps to 0.0f defensively; max finite is 0x7E = 448.0f.
STRATA_HD inline float ue4m3_to_fp32(uint8_t code) noexcept {
    const uint8_t u = code & 0x7Fu;
    if (u == 0u || u == 0x7Fu) return 0.0f;
    const int exp = static_cast<int>((u >> 3u) & 0x0Fu);
    const int mant = static_cast<int>(u & 0x07u);
    if (exp == 0) {
        // Subnormal: (mant / 8) * 2^-6 = mant * 2^-9
        return static_cast<float>(mant) * (1.0f / 512.0f);
    }
    // Normal: (1 + mant / 8) * 2^(exp - 7)
    const float significand = 1.0f + static_cast<float>(mant) * 0.125f;
    const int shift = exp - 7;
    if (shift >= 0) {
        return significand * static_cast<float>(1u << shift);
    }
    return significand / static_cast<float>(1u << (-shift));
}

/// Encode a non-negative FP32 scale into UE4M3 (0x00..0x7E, saturating at 448.0f).
STRATA_HD inline uint8_t fp32_to_ue4m3(float v) noexcept {
    if (!(v > 0.0f)) return 0x00u;
    if (v >= kUe4M3Max) return 0x7Eu;  // 448.0f (exp=15, mant=6)

    // Subnormal range: < 2^-6 (0.015625)
    if (v < (1.0f / 64.0f)) {
        int m = static_cast<int>(v * 512.0f + 0.5f);
        if (m <= 0) return 0x00u;
        if (m >= 8) return 0x08u;  // smallest normal (exp=1, mant=0)
        return static_cast<uint8_t>(m);
    }

    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    int fp32_exp = static_cast<int>((bits >> 23u) & 0xFFu) - 127;
    uint32_t fp32_mant = bits & 0x007FFFFFu;

    // Round mantissa from 23 bits to 3 bits (round-to-nearest)
    uint32_t m3 = (fp32_mant + (1u << 19u)) >> 20u;
    if (m3 >= 8u) {
        m3 = 0u;
        ++fp32_exp;
    }
    int e4 = fp32_exp + 7;
    if (e4 <= 0) return 0x08u;
    if (e4 > 15 || (e4 == 15 && m3 >= 7u)) return 0x7Eu;  // clamp to 448.0f
    return static_cast<uint8_t>((static_cast<uint32_t>(e4) << 3u) | (m3 & 0x07u));
}

/// IEEE-754 FP32 -> FP16 bit conversion (for Ampere sm_86 hmma Tensor Core staging).
STRATA_HD inline uint16_t fp32_to_fp16_bits(float v) noexcept {
    uint32_t x = 0;
    std::memcpy(&x, &v, sizeof(x));
    const uint16_t sign = static_cast<uint16_t>((x >> 16u) & 0x8000u);
    const int exp = static_cast<int>((x >> 23u) & 0xFFu) - 127;
    uint32_t mant = x & 0x007FFFFFu;

    if (exp > 15) return static_cast<uint16_t>(sign | 0x7BFFu);  // clamp finite max 65504
    if (exp < -24) return sign;
    if (exp < -14) {
        mant |= 0x00800000u;
        const int shift = -14 - exp + 13;
        return static_cast<uint16_t>(sign | static_cast<uint16_t>(mant >> shift));
    }
    const uint16_t h_exp = static_cast<uint16_t>((exp + 15) << 10);
    const uint16_t h_mant = static_cast<uint16_t>((mant + 0x1000u) >> 13u);
    return static_cast<uint16_t>(sign | (h_exp + h_mant));
}

// -----------------------------------------------------------------------------
// Block-16 NVFP4 quantize / dequantize (RTX 3080 sm_86 compatibility)
// -----------------------------------------------------------------------------

/// Quantize 16 FP32 values into one Blackwell-compatible Nvfp4Block16 using global `tensor_scale`.
STRATA_HD inline void quantize_block16_fp32_to_nvfp4(
    const float in[16],
    float tensor_scale,
    Nvfp4Block16& out) noexcept {
    const float inv_t = (tensor_scale > 0.0f) ? (1.0f / tensor_scale) : 1.0f;
    float amax = 0.0f;
    for (int i = 0; i < 16; ++i) {
        const float ax = in[i] < 0.0f ? -in[i] : in[i];
        if (ax > amax) amax = ax;
    }
    const float raw_block_scale = (amax * inv_t) / kE2M1Max;
    out.scale_ue4m3 = fp32_to_ue4m3(raw_block_scale);
    const float eff_scale = ue4m3_to_fp32(out.scale_ue4m3) * tensor_scale;
    const float inv_eff = (eff_scale > 0.0f) ? (1.0f / eff_scale) : 0.0f;

    for (int i = 0; i < 8; ++i) {
        const uint8_t lo = fp32_to_e2m1(in[2 * i] * inv_eff);
        const uint8_t hi = fp32_to_e2m1(in[2 * i + 1] * inv_eff);
        out.qs[i] = static_cast<uint8_t>((hi << 4u) | (lo & 0x0Fu));
    }
}

/// Dequantize one Nvfp4Block16 to 16 FP32 values.
STRATA_HD inline void dequantize_block16_nvfp4_to_fp32(
    const Nvfp4Block16& blk,
    float tensor_scale,
    float out[16]) noexcept {
    const float eff = ue4m3_to_fp32(blk.scale_ue4m3) * tensor_scale;
    for (int i = 0; i < 8; ++i) {
        const uint8_t packed = blk.qs[i];
        out[2 * i] = e2m1_to_fp32(packed & 0x0Fu) * eff;
        out[2 * i + 1] = e2m1_to_fp32((packed >> 4u) & 0x0Fu) * eff;
    }
}

/// Dequantize one Nvfp4Block16 directly to 16 IEEE-754 FP16 values for Ampere sm_86 Tensor Cores.
STRATA_HD inline void dequantize_block16_nvfp4_to_fp16(
    const Nvfp4Block16& blk,
    float tensor_scale,
    uint16_t out_fp16[16]) noexcept {
    const float eff = ue4m3_to_fp32(blk.scale_ue4m3) * tensor_scale;
    for (int i = 0; i < 8; ++i) {
        const uint8_t packed = blk.qs[i];
        out_fp16[2 * i] = fp32_to_fp16_bits(e2m1_to_fp32(packed & 0x0Fu) * eff);
        out_fp16[2 * i + 1] = fp32_to_fp16_bits(e2m1_to_fp32((packed >> 4u) & 0x0Fu) * eff);
    }
}

/// Ampere sm_86 emulated NVFP4 W4A16/W4A32 row dot product (deterministic FP32 accumulation).
STRATA_HD inline float sm86_emulated_nvfp4_dot_fp32(
    const Nvfp4Block16* w_blocks,
    float w_tensor_scale,
    const float* x_fp32,
    size_t num_blocks) noexcept {
    float acc = 0.0f;
    for (size_t b = 0; b < num_blocks; ++b) {
        const float eff = ue4m3_to_fp32(w_blocks[b].scale_ue4m3) * w_tensor_scale;
        const float* xb = x_fp32 + b * 16u;
        float blk_sum = 0.0f;
        for (int i = 0; i < 8; ++i) {
            const uint8_t p = w_blocks[b].qs[i];
            blk_sum += e2m1_to_fp32(p & 0x0Fu) * xb[2 * i];
            blk_sum += e2m1_to_fp32((p >> 4u) & 0x0Fu) * xb[2 * i + 1];
        }
        acc += blk_sum * eff;
    }
    return acc;
}

/// Ampere sm_86 emulated NVFP4 W4A4 dot product (consumes identical Blackwell weight + activation blocks).
STRATA_HD inline float sm86_emulated_nvfp4_w4a4_dot(
    const Nvfp4Block16* w_blocks,
    float w_tensor_scale,
    const Nvfp4Block16* a_blocks,
    float a_tensor_scale,
    size_t num_blocks) noexcept {
    const float global_scale = w_tensor_scale * a_tensor_scale;
    float acc = 0.0f;
    for (size_t b = 0; b < num_blocks; ++b) {
        const float sb = ue4m3_to_fp32(w_blocks[b].scale_ue4m3) * ue4m3_to_fp32(a_blocks[b].scale_ue4m3);
        float blk_sum = 0.0f;
        for (int i = 0; i < 8; ++i) {
            const uint8_t wp = w_blocks[b].qs[i];
            const uint8_t ap = a_blocks[b].qs[i];
            blk_sum += e2m1_to_fp32(wp & 0x0Fu) * e2m1_to_fp32(ap & 0x0Fu);
            blk_sum += e2m1_to_fp32((wp >> 4u) & 0x0Fu) * e2m1_to_fp32((ap >> 4u) & 0x0Fu);
        }
        acc += blk_sum * sb;
    }
    return acc * global_scale;
}

// -----------------------------------------------------------------------------
// Blackwell -> Ampere (sm_86) feature compatibility dispatch table
// -----------------------------------------------------------------------------

enum class BlackwellFeature : uint8_t {
    Nvfp4W4A4Prefill = 0,
    Nvfp4Decode = 1,
    HcUpmix = 2,
    PleCompact = 3,
    Qfuse = 4,
    VerifyDeviceHits = 5,
};

enum class CompatPath : uint8_t {
    Unsupported = 0,
    NativeBlackwell = 1,      ///< sm_120+ native hardware path (RTX 5060 Ti)
    AmpereSm86Emulated = 2,   ///< sm_80..sm_89 compatible emulation via FP16/FP32 LUT + hmma (RTX 3080)
    BitExactSafeFallback = 3, ///< Deterministic shared fallback (e.g. avoids sm_86 #6583 QFUSE divergence)
};

STRATA_HD inline CompatPath classify_blackwell_compat(int cc_major, int cc_minor, BlackwellFeature feat) noexcept {
    const int cc = cc_major * 10 + cc_minor;
    if (cc >= 120) {
        return CompatPath::NativeBlackwell;
    }
    if (cc >= 80 && cc < 120) {
        switch (feat) {
            case BlackwellFeature::Nvfp4W4A4Prefill:
            case BlackwellFeature::Nvfp4Decode:
                return CompatPath::AmpereSm86Emulated;
            case BlackwellFeature::HcUpmix:
            case BlackwellFeature::PleCompact:
            case BlackwellFeature::VerifyDeviceHits:
                return CompatPath::NativeBlackwell;  // fully supported on Ampere sm_86
            case BlackwellFeature::Qfuse:
                return CompatPath::BitExactSafeFallback;
        }
    }
    return CompatPath::Unsupported;
}

}  // namespace strata::kernels::sm86_compat
