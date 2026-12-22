// SPDX-License-Identifier: MIT
// include/strata/quant/nvfp4_math.hpp - Shared host/device NVFP4 block math and scale layout contract.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Strict C++17 portable header with zero GPU SDK headers.  Provides one authoritative implementation
// of UE4M3/E2M1 conversion, QAT activation clamping, split-half 36-byte block encoding, and W4A4 dot
// products shared across CPU reference tests and CUDA/HIP kernels.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_NVFP4_HD __host__ __device__ __forceinline__
#else
#define STRATA_NVFP4_HD inline
#endif

namespace strata::quant {

inline constexpr int kNvfp4BlockElems = 64;
inline constexpr int kNvfp4BlockBytes = 36; // d[4] (UE4M3) + qs[32] (split-half E2M1x2)
inline constexpr int kNvfp4SubElems = 16;
inline constexpr int kNvfp4SubBlocks = kNvfp4BlockElems / kNvfp4SubElems;
inline constexpr int kNvfp4ScaleTailBytes = 16; // s_gate, s_up, s_down, pad (FP32 x 4)
inline constexpr float kNvfp4E2m1Max = 6.0f;
inline constexpr float kNvfp4Ue4m3Max = 448.0f;
inline constexpr float kNvfp4QatClampFactor = kNvfp4E2m1Max * kNvfp4Ue4m3Max; // 2688.0f

enum class Nvfp4ScaleLayout : std::uint8_t {
    none = 0,
    inline_block = 1,     // UE4M3 sub-block scales stored inline inside 36-byte blocks
    blob_tail_16b = 2,    // Routed expert blob with 16-byte FP32 [s_gate, s_up, s_down, pad] tail
    tensor_scalar = 3,    // Dense projection with a single FP32 outer weight_scale_2 scalar
    planar_outer_f32 = 4, // External planar FP32 outer scale array
};

enum class CalibrationState : std::uint8_t {
    not_required = 0, // Non-NVFP4 or W4A8-only layer
    absent = 1,       // No <stem>.input_scale companion tensor present
    valid = 2,        // Finite positive <stem>.input_scale validated at load
    invalid = 3,      // Non-finite or non-positive <stem>.input_scale (must refuse load)
};

struct Nvfp4ScaleTail {
    float s_gate = 0.0f;
    float s_up = 0.0f;
    float s_down = 0.0f;
    float pad = 0.0f;

    static constexpr std::size_t kBytes = 16;

    STRATA_NVFP4_HD bool valid() const noexcept {
        return std::isfinite(s_gate) && s_gate > 0.0f &&
               std::isfinite(s_up) && s_up > 0.0f &&
               std::isfinite(s_down) && s_down > 0.0f;
    }
};

static_assert(sizeof(Nvfp4ScaleTail) == Nvfp4ScaleTail::kBytes, "Nvfp4ScaleTail must be 16 bytes");

struct Nvfp4Block {
    std::uint8_t d[kNvfp4SubBlocks];
    std::uint8_t qs[kNvfp4BlockElems / 2];
};

static_assert(sizeof(Nvfp4Block) == static_cast<std::size_t>(kNvfp4BlockBytes),
              "Nvfp4Block must be 36 bytes per 64 values");

struct Nvfp4ActBlock {
    std::uint8_t qs[kNvfp4BlockElems / 2];
    std::uint8_t d[kNvfp4SubBlocks];
    float g_blk;
};

namespace nvfp4_detail {

STRATA_NVFP4_HD constexpr float pow2_table(int exp_field) noexcept {
    // exp_field in [1, 15] -> 2^(exp_field - 7)
    constexpr float kPow2[16] = {
        0.0f,
        1.0f / 64.0f, 1.0f / 32.0f, 1.0f / 16.0f, 1.0f / 8.0f,
        1.0f / 4.0f,  1.0f / 2.0f,  1.0f,         2.0f,
        4.0f,         8.0f,         16.0f,        32.0f,
        64.0f,        128.0f,       256.0f,
    };
    return kPow2[exp_field & 0x0F];
}

STRATA_NVFP4_HD constexpr float abs_f32(float x) noexcept {
    return x < 0.0f ? -x : x;
}

STRATA_NVFP4_HD constexpr float max_f32(float a, float b) noexcept {
    return a > b ? a : b;
}

STRATA_NVFP4_HD constexpr float min_f32(float a, float b) noexcept {
    return a < b ? a : b;
}

} // namespace nvfp4_detail

// Exact E4M3 unsigned magnitude decoder (0x00 and 0x7F map to 0.0f, matching the reference table).
STRATA_NVFP4_HD constexpr float ue4m3_to_fp32_full(std::uint8_t x) noexcept {
    if (x == 0u || x == 0x7Fu) return 0.0f;
    const int exp = (x >> 3) & 0x0F;
    const int man = x & 0x07;
    if (exp == 0) return static_cast<float>(man) * (1.0f / 512.0f);
    return (1.0f + static_cast<float>(man) * 0.125f) * nvfp4_detail::pow2_table(exp);
}

// Halved UE4M3 scale paired with doubled integer E2M1 codes for exact row dequantization.
STRATA_NVFP4_HD constexpr float ue4m3_to_fp32_half(std::uint8_t x) noexcept {
    return ue4m3_to_fp32_full(x) * 0.5f;
}

// Round a non-negative float to UE4M3 (0x00..0x7E), clamping to 448.0f, ties to even.
// Uses binary search over the monotonic 0x00..0x7E code table (7 steps max).
STRATA_NVFP4_HD std::uint8_t fp32_to_ue4m3(float x) noexcept {
    if (!std::isfinite(x) || x <= 0.0f) return 0u;
    const float target = nvfp4_detail::min_f32(x, kNvfp4Ue4m3Max);
    int lo = 0;
    int hi = 0x7E;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (ue4m3_to_fp32_full(static_cast<std::uint8_t>(mid)) < target) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    const float v_lo = ue4m3_to_fp32_full(static_cast<std::uint8_t>(lo));
    const float v_hi = ue4m3_to_fp32_full(static_cast<std::uint8_t>(hi));
    const float e_lo = nvfp4_detail::abs_f32(target - v_lo);
    const float e_hi = nvfp4_detail::abs_f32(v_hi - target);
    if (e_lo < e_hi) return static_cast<std::uint8_t>(lo);
    if (e_hi < e_lo) return static_cast<std::uint8_t>(hi);
    return ((lo & 1) == 0) ? static_cast<std::uint8_t>(lo) : static_cast<std::uint8_t>(hi);
}

// Doubled integer E2M1 lookup table matching the packed 4-bit codebook.
STRATA_NVFP4_HD constexpr std::int8_t e2m1_doubled_i8(std::uint8_t nib) noexcept {
    constexpr std::int8_t kTable[16] = {
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12,
    };
    return kTable[nib & 0x0Fu];
}

// Exact FP32 E2M1 magnitude table (0..7 positive, 8..15 negative).
STRATA_NVFP4_HD constexpr float e2m1_to_fp32(std::uint8_t nib) noexcept {
    constexpr float kTable[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return kTable[nib & 0x0Fu];
}

// Quantize a single scalar to E2M1 nibble (ties to even mantissa bit).
STRATA_NVFP4_HD constexpr std::uint8_t fp32_to_e2m1_nibble(float x) noexcept {
    const float a = nvfp4_detail::abs_f32(x);
    std::uint8_t mag = 0u;
    if (a <= 0.25f) {
        mag = 0u;       // 0.0 (even)
    } else if (a < 0.75f) {
        mag = 1u;       // 0.5 (odd)
    } else if (a <= 1.25f) {
        mag = 2u;       // 1.0 (even)
    } else if (a < 1.75f) {
        mag = 3u;       // 1.5 (odd)
    } else if (a <= 2.5f) {
        mag = 4u;       // 2.0 (even)
    } else if (a < 3.5f) {
        mag = 5u;       // 3.0 (odd)
    } else if (a <= 5.0f) {
        mag = 6u;       // 4.0 (even)
    } else {
        mag = 7u;       // 6.0 (saturated)
    }
    return (x < 0.0f && mag != 0u) ? static_cast<std::uint8_t>(mag | 0x08u) : mag;
}

// Clamp activation to ModelOpt NVFP4-QAT range [-2688 * input_scale, +2688 * input_scale].
STRATA_NVFP4_HD float clamp_qat_activation(float x, float input_scale) noexcept {
    if (!std::isfinite(x)) return 0.0f;
    if (!std::isfinite(input_scale) || input_scale <= 0.0f) return x;
    const float lim = kNvfp4QatClampFactor * input_scale;
    if (x > lim) return lim;
    if (x < -lim) return -lim;
    return x;
}

// Encode 64 floats into one 36-byte split-half Nvfp4Block.
// Sub-block s in [0, 3] stores qs[s*8 + j] with low nibble = element s*16 + j,
// high nibble = element s*16 + 8 + j.
STRATA_NVFP4_HD void encode_nvfp4_block(const float* src, Nvfp4Block& dst, float outer_scale = 1.0f) noexcept {
    const bool valid_outer = std::isfinite(outer_scale) && outer_scale > 0.0f;
    const float inv_outer = valid_outer ? (1.0f / outer_scale) : 0.0f;
    for (int s = 0; s < kNvfp4SubBlocks; ++s) {
        const float* xs = src + s * kNvfp4SubElems;
        float am = 0.0f;
        for (int i = 0; i < kNvfp4SubElems; ++i) {
            const float v = std::isfinite(xs[i]) ? (xs[i] * inv_outer) : 0.0f;
            am = nvfp4_detail::max_f32(am, nvfp4_detail::abs_f32(v));
        }
        const std::uint8_t d_code = (am > 0.0f) ? fp32_to_ue4m3(am / kNvfp4E2m1Max) : 0u;
        const float d = ue4m3_to_fp32_full(d_code);
        const float inv_d = (d > 0.0f) ? (inv_outer / d) : 0.0f;
        dst.d[s] = d_code;
        for (int j = 0; j < (kNvfp4SubElems / 2); ++j) {
            const float v0 = std::isfinite(xs[j]) ? (xs[j] * inv_d) : 0.0f;
            const float v1 = std::isfinite(xs[j + 8]) ? (xs[j + 8] * inv_d) : 0.0f;
            const std::uint8_t q0 = fp32_to_e2m1_nibble(v0);
            const std::uint8_t q1 = fp32_to_e2m1_nibble(v1);
            dst.qs[s * 8 + j] = static_cast<std::uint8_t>(q0 | (q1 << 4));
        }
    }
}

// Encode 64 activation floats into split-half Nvfp4ActBlock with per-64 FP32 g_blk.
// When use_qat_clamp is true, applies clamp_qat_activation before per-64 dynamic scaling.
STRATA_NVFP4_HD void encode_nvfp4_act_block(const float* src, Nvfp4ActBlock& dst,
                                            bool use_qat_clamp = false,
                                            float input_scale = 1.0f) noexcept {
    float buf[kNvfp4BlockElems];
    float am_64 = 0.0f;
    for (int i = 0; i < kNvfp4BlockElems; ++i) {
        const float v = use_qat_clamp ? clamp_qat_activation(src[i], input_scale)
                                      : (std::isfinite(src[i]) ? src[i] : 0.0f);
        buf[i] = v;
        am_64 = nvfp4_detail::max_f32(am_64, nvfp4_detail::abs_f32(v));
    }
    const float g_blk = (am_64 > 0.0f && std::isfinite(am_64))
                            ? (am_64 * (1.0f / kNvfp4QatClampFactor))
                            : 0.0f;
    dst.g_blk = g_blk;
    for (int s = 0; s < kNvfp4SubBlocks; ++s) {
        const float* xs = buf + s * kNvfp4SubElems;
        float am_sub = 0.0f;
        for (int i = 0; i < kNvfp4SubElems; ++i) {
            am_sub = nvfp4_detail::max_f32(am_sub, nvfp4_detail::abs_f32(xs[i]));
        }
        const float ratio = (g_blk > 0.0f && std::isfinite(g_blk))
                                ? (am_sub / (g_blk * kNvfp4E2m1Max))
                                : 0.0f;
        const std::uint8_t d_code = fp32_to_ue4m3(ratio);
        const float d = ue4m3_to_fp32_full(d_code);
        const float denom = g_blk * d;
        const float inv = (denom > 0.0f && std::isfinite(denom)) ? (1.0f / denom) : 0.0f;
        dst.d[s] = d_code;
        for (int j = 0; j < (kNvfp4SubElems / 2); ++j) {
            const std::uint8_t q0 = fp32_to_e2m1_nibble(xs[j] * inv);
            const std::uint8_t q1 = fp32_to_e2m1_nibble(xs[j + 8] * inv);
            dst.qs[s * 8 + j] = static_cast<std::uint8_t>(q0 | (q1 << 4));
        }
    }
}

// Decode one 36-byte split-half Nvfp4Block into 64 FP32 values (exact match to dequant_row(Type::NVFP4)).
STRATA_NVFP4_HD void decode_nvfp4_block(const Nvfp4Block& src, float* dst, float outer_scale = 1.0f) noexcept {
    for (int s = 0; s < kNvfp4SubBlocks; ++s) {
        const float d = ue4m3_to_fp32_half(src.d[s]);
        float* yb = dst + s * kNvfp4SubElems;
        for (int j = 0; j < (kNvfp4SubElems / 2); ++j) {
            const std::uint8_t q = src.qs[s * 8 + j];
            const float v0 = static_cast<float>(e2m1_doubled_i8(q & 0x0Fu)) * d;
            const float v1 = static_cast<float>(e2m1_doubled_i8(q >> 4)) * d;
            yb[j] = (outer_scale == 1.0f) ? v0 : (v0 * outer_scale);
            yb[j + 8] = (outer_scale == 1.0f) ? v1 : (v1 * outer_scale);
        }
    }
}

// Compute block-scaled W4A4 dot product across n_blocks (64 elements each), matching mxf4nvf4 semantics.
STRATA_NVFP4_HD float dot_nvfp4_w4a4_row(const Nvfp4Block* weights, const Nvfp4ActBlock* acts,
                                         int n_blocks, float weight_outer_scale = 1.0f) noexcept {
    float acc = 0.0f;
    for (int b = 0; b < n_blocks; ++b) {
        float blk_sum = 0.0f;
        for (int s = 0; s < kNvfp4SubBlocks; ++s) {
            const float wd = ue4m3_to_fp32_full(weights[b].d[s]);
            const float ad = ue4m3_to_fp32_full(acts[b].d[s]);
            // Doubled integer E2M1 products are exact (|sub_sum| <= 16 * 12 * 12 = 2304).
            std::int32_t sub_sum = 0;
            for (int j = 0; j < (kNvfp4SubElems / 2); ++j) {
                const std::uint8_t wq = weights[b].qs[s * 8 + j];
                const std::uint8_t aq = acts[b].qs[s * 8 + j];
                sub_sum += static_cast<std::int32_t>(e2m1_doubled_i8(wq & 0x0Fu)) *
                           static_cast<std::int32_t>(e2m1_doubled_i8(aq & 0x0Fu));
                sub_sum += static_cast<std::int32_t>(e2m1_doubled_i8(wq >> 4)) *
                           static_cast<std::int32_t>(e2m1_doubled_i8(aq >> 4));
            }
            blk_sum += static_cast<float>(sub_sum) * (0.25f * wd * ad);
        }
        acc += blk_sum * acts[b].g_blk;
    }
    return acc * weight_outer_scale;
}

} // namespace strata::quant

#undef STRATA_NVFP4_HD
