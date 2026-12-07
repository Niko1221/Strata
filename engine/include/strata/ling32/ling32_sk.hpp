// include/strata/ling32/ling32_sk.hpp - CPU helpers of the Ling-3.2-Air S_K path on top of strata::quant::sk (the S_K codecs of
// src/quant/sk_codecs.cpp, which already decode the S4_K / S5_K / S6_K / S8_K superblocks of a `.strata v1.1` file): the FWHT-128
// and the Q8_1 activation quantiser used in front of the routed experts' W_gu / W_dn, and an fp16 conversion.  The GPU kernels
// (ling32_kernels.cu) are tested against these.
#pragma once

#include "strata/quant/sk_codecs.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace strata::ling32 {

constexpr float kFwht128Norm = 0.08838834764831845f;  // 1 / sqrt(128)

// y = x @ H128 (block-diagonal, n % 128 == 0), H128 the normalised Sylvester Hadamard: an involution.  In place when src == dst.
inline void fwht128_f32(const float* src, float* dst, size_t n) noexcept {
    if (src != dst) std::memcpy(dst, src, n * sizeof(float));
    for (size_t base = 0; base < n; base += 128) {
        float* b = dst + base;
        for (size_t step = 1; step < 128; step <<= 1)
            for (size_t i = 0; i < 128; i += step << 1)
                for (size_t j = 0; j < step; ++j) {
                    const float u = b[i + j], v = b[i + j + step];
                    b[i + j] = u + v;
                    b[i + j + step] = u - v;
                }
        for (size_t i = 0; i < 128; ++i) b[i] *= kFwht128Norm;
    }
}

// FWHT-128 then Q8_1 (64-wide blocks): the activation form of the routed experts' W_gu and W_dn inputs.
inline void fwht128_quantize_q8_1(const float* x, quant::sk::BlockQ8_1_G64* out, size_t n) {
    std::vector<float> t(n);
    fwht128_f32(x, t.data(), n);
    quant::sk::quantize_q8_1_g64(t.data(), out, n);
}

inline float f16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
    float v;
    if (e == 0) v = std::ldexp(static_cast<float>(m), -24);
    else if (e == 31) v = m ? std::nanf("") : INFINITY;
    else v = std::ldexp(static_cast<float>(m | 0x400u), static_cast<int>(e) - 25);
    return s ? -v : v;
}

// float -> binary16, round to nearest even (what numpy / torch .astype(float16) do)
inline uint16_t f32_to_f16_bits(float f) noexcept {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (((x >> 23) & 0xFF) == 0xFF) return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x200u : 0));
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t h = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1u))) ++h;
        return static_cast<uint16_t>(sign | h);
    }
    uint32_t h = (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return static_cast<uint16_t>(sign | h);
}

// Encode one 256-weight superblock (4 x 64-weight subgroups) into S4_K, S5_K, S6_K or S8_K wire bytes.
// Matches ling32_pyref.py encode_sk() / decode_sk() and all CUDA / HIP / SYCL / Metal S_K kernels.
inline void encode_sk_superblock(const float* w, int code, uint8_t* dst) noexcept {
    float amax_sub[4];
    float amax_sb = 0.0f;
    for (int g = 0; g < 4; ++g) {
        const float* wg = w + g * 64;
        float a = 0.0f;
        for (int j = 0; j < 64; ++j) {
            const float v = std::fabs(wg[j]);
            if (v > a) a = v;
        }
        amax_sub[g] = a;
        if (a > amax_sb) amax_sb = a;
    }
    const float half = code == 8 ? 127.0f : static_cast<float>((1 << code) - 1) * 0.5f;
    const uint16_t d16 = f32_to_f16_bits(amax_sb / half);
    const float d_eff = f16_bits_to_f32(d16);
    std::memcpy(dst, &d16, 2);
    const float denom = amax_sb > 0.0f ? amax_sb : 1.0f;
    uint8_t u[4];
    float inv[4];
    for (int g = 0; g < 4; ++g) {
        int q = static_cast<int>(std::nearbyintf(amax_sub[g] / denom * 255.0f));
        if (q < 0) q = 0;
        if (q > 255) q = 255;
        if (amax_sub[g] > 0.0f && q == 0) q = 1;
        u[g] = static_cast<uint8_t>(q);
        const float eff = d_eff * (static_cast<float>(q) / 255.0f);
        inv[g] = eff > 0.0f ? (1.0f / eff) : 0.0f;
    }
    std::memcpy(dst + 2, u, 4);
    uint8_t* pl = dst + 6;
    if (code == 8) {
        for (int g = 0; g < 4; ++g) {
            const float* wg = w + g * 64;
            const float iv = inv[g];
            int8_t* out = reinterpret_cast<int8_t*>(pl + g * 64);
            for (int j = 0; j < 64; ++j) {
                int q = static_cast<int>(std::nearbyintf(wg[j] * iv));
                if (q < -127) q = -127;
                if (q > 127) q = 127;
                out[j] = static_cast<int8_t>(q);
            }
        }
        return;
    }
    const int levels = 1 << code;
    uint8_t qu[256];
    for (int g = 0; g < 4; ++g) {
        const float* wg = w + g * 64;
        const float iv = inv[g];
        for (int j = 0; j < 64; ++j) {
            int q = static_cast<int>(std::floor(wg[j] * iv + half + 0.5f));
            if (q < 0) q = 0;
            if (q >= levels) q = levels - 1;
            qu[g * 64 + j] = static_cast<uint8_t>(q);
        }
    }
    for (int i = 0; i < 128; ++i) pl[i] = static_cast<uint8_t>((qu[2 * i] & 0x0Fu) | ((qu[2 * i + 1] & 0x0Fu) << 4));
    if (code == 5) {
        uint8_t* hi = pl + 128;
        for (int i = 0; i < 32; ++i) {
            uint8_t b = 0;
            for (int j = 0; j < 8; ++j) b |= static_cast<uint8_t>(((qu[8 * i + j] >> 4) & 1u) << j);
            hi[i] = b;
        }
    } else if (code == 6) {
        uint8_t* hi = pl + 128;
        for (int i = 0; i < 64; ++i) {
            hi[i] = static_cast<uint8_t>(((qu[4 * i] >> 4) & 3u) | (((qu[4 * i + 1] >> 4) & 3u) << 2) |
                                         (((qu[4 * i + 2] >> 4) & 3u) << 4) | (((qu[4 * i + 3] >> 4) & 3u) << 6));
        }
    }
}

inline void encode_sk_row(const float* w, int code, uint8_t* dst, size_t n) noexcept {
    const size_t sb = quant::sk::superblock_bytes(static_cast<quant::sk::SkCode>(code));
    for (size_t i = 0; i < n; i += 256) encode_sk_superblock(w + i, code, dst + (i / 256) * sb);
}

}  // namespace strata::ling32
