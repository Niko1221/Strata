// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Strata Contributors
//
// engine/src/ergo/ergo_mxfp4.hpp - OCP MXFP4 (E2M1 + UE8M0 block-32) & BF16/FP8 math primitives
// and Ergo residual-gate folding shared across CPU reference and CUDA kernels.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace strata::ergo {

// OCP MXFP4 E2M1 lookup table: bit 3 is sign, bits 2..0 are {0, 0.5, 1, 1.5, 2, 3, 4, 6}.
inline constexpr float kE2M1Lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline float ue8m0_to_float(uint8_t e) noexcept {
    if (e == 255) return 0.0f;  // NaN sentinel guarded to 0
    if (e == 0)   return 5.877471754111438e-39f;  // 2^-127
    uint32_t bits = static_cast<uint32_t>(e) << 23;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline float bf16_to_f32(uint16_t b) noexcept {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline uint16_t f32_to_bf16(float f) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    // Round-to-nearest-even
    uint32_t lsb = (bits >> 16) & 1U;
    bits += 0x7FFFU + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

// Amazon Ergo residual gate (verified against Amazon-FMR/Ergo & llama.cpp PR #33485):
//   branch_scale = sigmoid(w)
//   resid_scale  = sqrt(1 + sigmoid(w)) * exp(-0.5 * softplus(w))
// Applied as: out = (RMSNorm(branch) * post_norm_weight * branch_scale) + resid_scale * residual
inline void ergo_residual_gate_scales(float w, float& branch_scale, float& resid_scale) noexcept {
    const double wd = static_cast<double>(w);
    const double sig = (wd >= 0.0)
        ? (1.0 / (1.0 + std::exp(-wd)))
        : (std::exp(wd) / (1.0 + std::exp(wd)));
    const double sp = (wd > 20.0) ? wd : std::log1p(std::exp(wd));
    branch_scale = static_cast<float>(sig);
    resid_scale  = static_cast<float>(std::sqrt(1.0 + sig) * std::exp(-0.5 * sp));
}

// Quantize one FP32 row of length `cols` (multiple of 32) into OCP MXFP4:
//   packed_out: [cols / 2] uint8 (low nibble = even col, high nibble = odd col)
//   scale_out : [cols / 32] uint8 (UE8M0 power-of-two block scale)
inline void mxfp4_quantize_row_f32(const float* src, int cols, uint8_t* packed_out, uint8_t* scale_out) noexcept {
    const int n_blocks = cols / 32;
    for (int b = 0; b < n_blocks; ++b) {
        const float* x = src + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            amax = std::max(amax, std::fabs(x[i]));
        }
        uint8_t exp_u8 = 0;
        float inv_scale = 0.0f;
        if (amax > 0.0f) {
            // Largest E2M1 magnitude is 6.0 -> choose power-of-2 scale >= amax / 6.0
            const float desired = amax / 6.0f;
            int e = static_cast<int>(std::ceil(std::log2(static_cast<double>(desired))));
            e = std::clamp(e + 127, 1, 254);
            exp_u8 = static_cast<uint8_t>(e);
            inv_scale = 1.0f / ue8m0_to_float(exp_u8);
        } else {
            exp_u8 = 127;
            inv_scale = 1.0f;
        }
        scale_out[b] = exp_u8;

        auto quant_e2m1 = [](float v) noexcept -> uint8_t {
            const uint8_t sign = (v < 0.0f) ? 8U : 0U;
            const float a = std::fabs(v);
            uint8_t code = 0;
            if      (a < 0.25f) code = 0;
            else if (a < 0.75f) code = 1;
            else if (a < 1.25f) code = 2;
            else if (a < 1.75f) code = 3;
            else if (a < 2.50f) code = 4;
            else if (a < 3.50f) code = 5;
            else if (a < 5.00f) code = 6;
            else                code = 7;
            return static_cast<uint8_t>(sign | code);
        };

        uint8_t* dst = packed_out + b * 16;
        for (int i = 0; i < 16; ++i) {
            const uint8_t lo = quant_e2m1(x[2 * i]     * inv_scale);
            const uint8_t hi = quant_e2m1(x[2 * i + 1] * inv_scale);
            dst[i] = static_cast<uint8_t>((hi << 4) | (lo & 0x0FU));
        }
    }
}

// Dot product between one OCP MXFP4 row and an FP32 vector of length `cols` (multiple of 32).
inline float mxfp4_dot_row_f32(const uint8_t* packed, const uint8_t* scales, const float* x, int cols) noexcept {
    const int n_blocks = cols / 32;
    float sum = 0.0f;
    for (int b = 0; b < n_blocks; ++b) {
        const float sc = ue8m0_to_float(scales[b]);
        const uint8_t* p = packed + b * 16;
        const float* xb = x + b * 32;
        float bsum = 0.0f;
        for (int i = 0; i < 16; ++i) {
            const uint8_t byte = p[i];
            bsum += kE2M1Lut[byte & 0x0FU] * xb[2 * i]
                  + kE2M1Lut[(byte >> 4) & 0x0FU] * xb[2 * i + 1];
        }
        sum += sc * bsum;
    }
    return sum;
}

}  // namespace strata::ergo
