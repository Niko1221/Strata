#pragma once
// engine/src/glimmer/glimmer_host_dequant.hpp
// Clean-room host row dequantizer covering all 24 GGUF tensor formats used by
// strata-glimmer (baseline C++20, zero external dependencies).

#include "nc_iq_tables.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace strata::glimmer {

inline float fp16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = static_cast<uint32_t>(h >> 10) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            m &= 0x3FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline float bf16_bits_to_f32(uint16_t b) noexcept {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16_rne(float x) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    const uint32_t round_bias = 0x7FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + round_bias) >> 16);
}

inline uint16_t rd_u16_le(const uint8_t* p) noexcept {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint32_t rd_u32_le(const uint8_t* p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

// Half of 2^(e - 127) for E8M0 exponent bytes (pairs with 2x-scaled E2M1 table).
inline float e8m0_to_f32_half(uint8_t e) noexcept {
    const uint32_t bits = (e < 2u) ? (0x00200000u << e) : (static_cast<uint32_t>(e - 1u) << 23);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// Half of UE4M3 unsigned FP8 scale (pairs with 2x-scaled E2M1 table).
inline float ue4m3_to_f32_half(uint8_t x) noexcept {
    if (x == 0u || x == 0x7Fu) return 0.0f;
    const int exp = static_cast<int>((x >> 3) & 0x0Fu);
    const int man = static_cast<int>(x & 0x07u);
    const float raw = (exp == 0) ? std::ldexp(static_cast<float>(man), -9)
                                 : std::ldexp(1.0f + static_cast<float>(man) * 0.125f, exp - 7);
    return raw * 0.5f;
}

inline void decode_k4_scale_min(int idx, const uint8_t* sc12, uint8_t& sc, uint8_t& mn) noexcept {
    if (idx < 4) {
        sc = static_cast<uint8_t>(sc12[idx] & 63u);
        mn = static_cast<uint8_t>(sc12[idx + 4] & 63u);
    } else {
        sc = static_cast<uint8_t>((sc12[idx + 4] & 0x0Fu) | ((sc12[idx - 4] >> 6) << 4));
        mn = static_cast<uint8_t>((sc12[idx + 4] >> 4) | ((sc12[idx] >> 6) << 4));
    }
}

inline bool dequant_row(int qtype, const uint8_t* src, float* dst, int n) noexcept {
    if (n < 0) return false;
    if (n == 0) return true;
    if (!src || !dst) return false;

    using namespace strata::nemochonk::iq;
    constexpr float kIq1Delta = 0.125f;

    switch (qtype) {
    case 0: { // F32
        std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(float));
        return true;
    }
    case 1: { // F16
        for (int i = 0; i < n; ++i) dst[i] = fp16_bits_to_f32(rd_u16_le(src + static_cast<size_t>(i) * 2));
        return true;
    }
    case 30: { // BF16
        for (int i = 0; i < n; ++i) dst[i] = bf16_bits_to_f32(rd_u16_le(src + static_cast<size_t>(i) * 2));
        return true;
    }
    case 2: { // Q4_0 (32 vals, 18 B: fp16 d, 16 B qs)
        if ((n % 32) != 0) return false;
        const int nb = n / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + static_cast<size_t>(b) * 18;
            const float d = fp16_bits_to_f32(rd_u16_le(blk));
            const uint8_t* qs = blk + 2;
            float* out = dst + b * 32;
            for (int j = 0; j < 16; ++j) {
                out[j]      = static_cast<float>(static_cast<int>(qs[j] & 0x0Fu) - 8) * d;
                out[j + 16] = static_cast<float>(static_cast<int>(qs[j] >> 4) - 8) * d;
            }
        }
        return true;
    }
    case 3: { // Q4_1 (32 vals, 20 B: fp16 d, fp16 m, 16 B qs)
        if ((n % 32) != 0) return false;
        const int nb = n / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + static_cast<size_t>(b) * 20;
            const float d = fp16_bits_to_f32(rd_u16_le(blk));
            const float m = fp16_bits_to_f32(rd_u16_le(blk + 2));
            const uint8_t* qs = blk + 4;
            float* out = dst + b * 32;
            for (int j = 0; j < 16; ++j) {
                out[j]      = static_cast<float>(qs[j] & 0x0Fu) * d + m;
                out[j + 16] = static_cast<float>(qs[j] >> 4) * d + m;
            }
        }
        return true;
    }
    case 6: { // Q5_0 (32 vals, 22 B: fp16 d, 4 B qh, 16 B qs)
        if ((n % 32) != 0) return false;
        const int nb = n / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + static_cast<size_t>(b) * 22;
            const float d = fp16_bits_to_f32(rd_u16_le(blk));
            const uint32_t qh = rd_u32_le(blk + 2);
            const uint8_t* qs = blk + 6;
            float* out = dst + b * 32;
            for (int j = 0; j < 16; ++j) {
                const uint32_t h0 = ((qh >> j) << 4) & 0x10u;
                const uint32_t h1 = (qh >> (j + 12)) & 0x10u;
                out[j]      = static_cast<float>(static_cast<int32_t>((qs[j] & 0x0Fu) | h0) - 16) * d;
                out[j + 16] = static_cast<float>(static_cast<int32_t>((qs[j] >> 4) | h1) - 16) * d;
            }
        }
        return true;
    }
    case 7: { // Q5_1 (32 vals, 24 B: fp16 d, fp16 m, 4 B qh, 16 B qs)
        if ((n % 32) != 0) return false;
        const int nb = n / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + static_cast<size_t>(b) * 24;
            const float d = fp16_bits_to_f32(rd_u16_le(blk));
            const float m = fp16_bits_to_f32(rd_u16_le(blk + 2));
            const uint32_t qh = rd_u32_le(blk + 4);
            const uint8_t* qs = blk + 8;
            float* out = dst + b * 32;
            for (int j = 0; j < 16; ++j) {
                const uint32_t h0 = ((qh >> j) << 4) & 0x10u;
                const uint32_t h1 = (qh >> (j + 12)) & 0x10u;
                out[j]      = static_cast<float>((qs[j] & 0x0Fu) | h0) * d + m;
                out[j + 16] = static_cast<float>((qs[j] >> 4) | h1) * d + m;
            }
        }
        return true;
    }
    case 8: { // Q8_0 (32 vals, 34 B: fp16 d, 32 B int8 qs)
        if ((n % 32) != 0) return false;
        const int nb = n / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + static_cast<size_t>(b) * 34;
            const float d = fp16_bits_to_f32(rd_u16_le(blk));
            const auto* qs = reinterpret_cast<const int8_t*>(blk + 2);
            float* out = dst + b * 32;
            for (int j = 0; j < 32; ++j) out[j] = static_cast<float>(qs[j]) * d;
        }
        return true;
    }
    case 10: { // Q2_K (256 vals, 84 B: 16 B scales, 64 B qs, fp16 d, fp16 dmin)
        if ((n % 256) != 0) return false;
        const int nb = n / 256;
        float* y = dst;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + static_cast<size_t>(b) * 84;
            const uint8_t* sc = blk;
            const uint8_t* qs = blk + 16;
            const float d = fp16_bits_to_f32(rd_u16_le(blk + 80));
            const float dmin = fp16_bits_to_f32(rd_u16_le(blk + 82));
            int is = 0;
            for (int half = 0; half < 2; ++half) {
                for (int sh = 0; sh < 8; sh += 2) {
                    const uint8_t s0 = sc[is++];
                    const float d0 = d * static_cast<float>(s0 & 0x0Fu);
                    const float m0 = dmin * static_cast<float>(s0 >> 4);
                    for (int l = 0; l < 16; ++l) {
                        *y++ = d0 * static_cast<float>((qs[l] >> sh) & 3u) - m0;
                    }
                    const uint8_t s1 = sc[is++];
                    const float d1 = d * static_cast<float>(s1 & 0x0Fu);
                    const float m1 = dmin * static_cast<float>(s1 >> 4);
                    for (int l = 0; l < 16; ++l) {
                        *y++ = d1 * static_cast<float>((qs[l + 16] >> sh) & 3u) - m1;
                    }
                }
                qs += 32;
            }
        }
        return true;
    }
    case 11: { // Q3_K (256 vals, 110 B: 32 B hmask, 64 B qs, 12 B scales, fp16 d)
        if ((n % 256) != 0) return false;
        const int nb = n / 256;
        float* y = dst;
        constexpr uint32_t kM1 = 0x03030303u;
        constexpr uint32_t kM2 = 0x0F0F0F0Fu;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + static_cast<size_t>(b) * 110;
            const uint8_t* hm = blk;
            const uint8_t* qs = blk + 32;
            uint32_t sc_words[4] = {};
            std::memcpy(sc_words, blk + 96, 12);
            const uint32_t hi = sc_words[2];
            sc_words[2] = ((sc_words[0] >> 4) & kM2) | (((hi >> 4) & kM1) << 4);
            sc_words[3] = ((sc_words[1] >> 4) & kM2) | (((hi >> 6) & kM1) << 4);
            sc_words[0] = (sc_words[0] & kM2) | (((hi >> 0) & kM1) << 4);
            sc_words[1] = (sc_words[1] & kM2) | (((hi >> 2) & kM1) << 4);
            const auto* sc = reinterpret_cast<const int8_t*>(sc_words);
            const float d_all = fp16_bits_to_f32(rd_u16_le(blk + 108));
            int is = 0;
            uint8_t bit = 1u;
            for (int half = 0; half < 2; ++half) {
                for (int sh = 0; sh < 8; sh += 2) {
                    const float dl0 = d_all * static_cast<float>(sc[is++] - 32);
                    for (int l = 0; l < 16; ++l) {
                        const int qv = static_cast<int>((qs[l] >> sh) & 3u) - ((hm[l] & bit) ? 0 : 4);
                        *y++ = dl0 * static_cast<float>(qv);
                    }
                    const float dl1 = d_all * static_cast<float>(sc[is++] - 32);
                    for (int l = 0; l < 16; ++l) {
                        const int qv = static_cast<int>((qs[l + 16] >> sh) & 3u) - ((hm[l + 16] & bit) ? 0 : 4);
                        *y++ = dl1 * static_cast<float>(qv);
                    }
                    bit = static_cast<uint8_t>(bit << 1);
                }
                qs += 32;
            }
        }
        return true;
    }
    case 12: { // Q4_K (256 vals, 144 B: fp16 d, fp16 dmin, 12 B scales, 128 B qs)
        if ((n % 256) != 0) return false;
        const int nb = n / 256;
        float* y = dst;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + static_cast<size_t>(b) * 144;
            const float d = fp16_bits_to_f32(rd_u16_le(blk));
            const float dmin = fp16_bits_to_f32(rd_u16_le(blk + 2));
            const uint8_t* sc12 = blk + 4;
            const uint8_t* qs = blk + 16;
            int is = 0;
            for (int g = 0; g < 4; ++g) {
                uint8_t s0 = 0, m0 = 0, s1 = 0, m1 = 0;
                decode_k4_scale_min(is + 0, sc12, s0, m0);
                decode_k4_scale_min(is + 1, sc12, s1, m1);
                const float d0 = d * static_cast<float>(s0), mn0 = dmin * static_cast<float>(m0);
                const float d1 = d * static_cast<float>(s1), mn1 = dmin * static_cast<float>(m1);
                for (int l = 0; l < 32; ++l) *y++ = d0 * static_cast<float>(qs[l] & 0x0Fu) - mn0;
                for (int l = 0; l < 32; ++l) *y++ = d1 * static_cast<float>(qs[l] >> 4) - mn1;
                qs += 32;
                is += 2;
            }
        }
        return true;
    }
    case 13: { // Q5_K (256 vals, 176 B: fp16 d, fp16 dmin, 12 B scales, 32 B qh, 128 B qs)
        if ((n % 256) != 0) return false;
        const int nb = n / 256;
        float* y = dst;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + static_cast<size_t>(b) * 176;
            const float d = fp16_bits_to_f32(rd_u16_le(blk));
            const float dmin = fp16_bits_to_f32(rd_u16_le(blk + 2));
            const uint8_t* sc12 = blk + 4;
            const uint8_t* qh = blk + 16;
            const uint8_t* qs = blk + 48;
            int is = 0;
            uint8_t u0 = 1u, u1 = 2u;
            for (int g = 0; g < 4; ++g) {
                uint8_t s0 = 0, m0 = 0, s1 = 0, m1 = 0;
                decode_k4_scale_min(is + 0, sc12, s0, m0);
                decode_k4_scale_min(is + 1, sc12, s1, m1);
                const float d0 = d * static_cast<float>(s0), mn0 = dmin * static_cast<float>(m0);
                const float d1 = d * static_cast<float>(s1), mn1 = dmin * static_cast<float>(m1);
                for (int l = 0; l < 32; ++l) {
                    *y++ = d0 * static_cast<float>((qs[l] & 0x0Fu) + ((qh[l] & u0) ? 16u : 0u)) - mn0;
                }
                for (int l = 0; l < 32; ++l) {
                    *y++ = d1 * static_cast<float>((qs[l] >> 4) + ((qh[l] & u1) ? 16u : 0u)) - mn1;
                }
                qs += 32;
                is += 2;
                u0 = static_cast<uint8_t>(u0 << 2);
                u1 = static_cast<uint8_t>(u1 << 2);
            }
        }
        return true;
    }
    case 14: { // Q6_K (256 vals, 210 B: 128 B ql, 64 B qh, 16 B int8 sc, fp16 d)
        if ((n % 256) != 0) return false;
        const int nb = n / 256;
        float* y = dst;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + static_cast<size_t>(b) * 210;
            const uint8_t* ql = blk;
            const uint8_t* qh = blk + 128;
            const auto* sc = reinterpret_cast<const int8_t*>(blk + 192);
            const float d = fp16_bits_to_f32(rd_u16_le(blk + 208));
            for (int half = 0; half < 2; ++half) {
                for (int l = 0; l < 32; ++l) {
                    const int is = l / 16;
                    const int8_t q1 = static_cast<int8_t>((ql[l] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                    const int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                    const int8_t q3 = static_cast<int8_t>((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                    const int8_t q4 = static_cast<int8_t>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                    y[l + 0]  = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
                    y[l + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
                    y[l + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
                    y[l + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
                }
                y += 128;
                ql += 64;
                qh += 32;
                sc += 8;
            }
        }
        return true;
    }
    case 16: { // IQ2_XXS (256 vals, 66 B: fp16 d, 64 B qs)
        if ((n % 256) != 0) return false;
        const int nb = n / 256;
        float* y = dst;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + static_cast<size_t>(b) * 66;
            const float d = fp16_bits_to_f32(rd_u16_le(blk));
            const uint8_t* qs = blk + 2;
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t* gidx = qs + ib * 8;
                const uint32_t aux = rd_u32_le(gidx + 4);
                const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const uint64_t gval = iq2xxs_grid[gidx[l]];
                    const auto* gv = reinterpret_cast<const uint8_t*>(&gval);
                    const uint8_t sgn = ksigns_iq2xs[(aux >> (7 * l)) & 127u];
                    for (int j = 0; j < 8; ++j) {
                        y[j] = db * static_cast<float>(gv[j]) * ((sgn & kmask_iq2xs[j]) ? -1.0f : 1.0f);
                    }
                    y += 8;
                }
            }
        }
        return true;
    }
    case 17: { // IQ2_XS (256 vals, 74 B: fp16 d, 64 B uint16 qs, 8 B scales)
        if ((n % 256) != 0) return false;
        const int nb = n / 256;
        float* y = dst;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + static_cast<size_t>(b) * 74;
            const float d = fp16_bits_to_f32(rd_u16_le(blk));
            const uint8_t* qs = blk + 2;
            const uint8_t* sc = blk + 66;
            for (int ib = 0; ib < 8; ++ib) {
                const float db[2] = {
                    d * (0.5f + static_cast<float>(sc[ib] & 0x0Fu)) * 0.25f,
                    d * (0.5f + static_cast<float>(sc[ib] >> 4)) * 0.25f,
                };
                for (int l = 0; l < 4; ++l) {
                    const uint16_t qw = rd_u16_le(qs + (ib * 4 + l) * 2);
                    const uint64_t gval = iq2xs_grid[qw & 511u];
                    const auto* gv = reinterpret_cast<const uint8_t*>(&gval);
                    const uint8_t sgn = ksigns_iq2xs[qw >> 9];
                    const float dl = db[l >> 1];
                    for (int j = 0; j < 8; ++j) {
                        y[j] = dl * static_cast<float>(gv[j]) * ((sgn & kmask_iq2xs[j]) ? -1.0f : 1.0f);
                    }
                    y += 8;
                }
            }
        }
        return true;
    }
    case 18: { // IQ3_XXS (256 vals, 98 B: fp16 d, 64 B qs, 32 B scales_and_signs)
        if ((n % 256) != 0) return false;
        const int nb = n / 256;
        float* y = dst;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + static_cast<size_t>(b) * 98;
            const float d = fp16_bits_to_f32(rd_u16_le(blk));
            const uint8_t* qs = blk + 2;
            const uint8_t* ss = qs + 64;
            for (int ib = 0; ib < 8; ++ib) {
                const uint32_t aux = rd_u32_le(ss + ib * 4);
                const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
                for (int l = 0; l < 4; ++l) {
                    const uint8_t sgn = ksigns_iq2xs[(aux >> (7 * l)) & 127u];
                    const uint32_t g0 = iq3xxs_grid[qs[l * 2 + 0]];
                    const uint32_t g1 = iq3xxs_grid[qs[l * 2 + 1]];
                    const auto* b0 = reinterpret_cast<const uint8_t*>(&g0);
                    const auto* b1 = reinterpret_cast<const uint8_t*>(&g1);
                    for (int j = 0; j < 4; ++j) {
                        y[j]     = db * static_cast<float>(b0[j]) * ((sgn & kmask_iq2xs[j]) ? -1.0f : 1.0f);
                        y[j + 4] = db * static_cast<float>(b1[j]) * ((sgn & kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
                    }
                    y += 8;
                }
                qs += 8;
            }
        }
        return true;
    }
    case 19: { // IQ1_S (256 vals, 50 B: fp16 d, 32 B qs, 16 B uint16 qh)
        if ((n % 256) != 0) return false;
        const int nb = n / 256;
        float* y = dst;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + static_cast<size_t>(b) * 50;
            const float d = fp16_bits_to_f32(rd_u16_le(blk));
            const uint8_t* qs = blk + 2;
            const uint8_t* qh = blk + 34;
            for (int ib = 0; ib < 8; ++ib) {
                const uint16_t hw = rd_u16_le(qh + ib * 2);
                const float dl = d * static_cast<float>(2 * ((hw >> 12) & 7u) + 1);
                const float delta = (hw & 0x8000u) ? -kIq1Delta : kIq1Delta;
                for (int l = 0; l < 4; ++l) {
                    const uint32_t idx = qs[l] | (((hw >> (3 * l)) & 7u) << 8);
                    const uint64_t gval = iq1s_grid[idx];
                    const auto* gv = reinterpret_cast<const int8_t*>(&gval);
                    for (int j = 0; j < 8; ++j) {
                        y[j] = dl * (static_cast<float>(gv[j]) + delta);
                    }
                    y += 8;
                }
                qs += 4;
            }
        }
        return true;
    }
    case 20: { // IQ4_NL (32 vals, 18 B: fp16 d, 16 B qs)
        if ((n % 32) != 0) return false;
        const int nb = n / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + static_cast<size_t>(b) * 18;
            const float d = fp16_bits_to_f32(rd_u16_le(blk));
            const uint8_t* qs = blk + 2;
            float* out = dst + b * 32;
            for (int j = 0; j < 16; ++j) {
                out[j]      = d * static_cast<float>(kvalues_iq4nl[qs[j] & 0x0Fu]);
                out[j + 16] = d * static_cast<float>(kvalues_iq4nl[qs[j] >> 4]);
            }
        }
        return true;
    }
    case 21: { // IQ3_S (256 vals, 110 B: fp16 d, 64 B qs, 8 B qh, 32 B signs, 4 B scales)
        if ((n % 256) != 0) return false;
        const int nb = n / 256;
        float* y = dst;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + static_cast<size_t>(b) * 110;
            const float d = fp16_bits_to_f32(rd_u16_le(blk));
            const uint8_t* qs = blk + 2;
            const uint8_t* qh = blk + 66;
            const uint8_t* sgn = blk + 74;
            const uint8_t* sc = blk + 106;
            for (int ib = 0; ib < 4; ++ib) {
                const float db[2] = {
                    d * static_cast<float>(1 + 2 * (sc[ib] & 0x0Fu)),
                    d * static_cast<float>(1 + 2 * (sc[ib] >> 4)),
                };
                for (int sub = 0; sub < 2; ++sub) {
                    const uint8_t hb = qh[sub];
                    const float dl = db[sub];
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t i0 = qs[l * 2 + 0] | ((static_cast<uint32_t>(hb) << (8 - 2 * l)) & 256u);
                        const uint32_t i1 = qs[l * 2 + 1] | ((static_cast<uint32_t>(hb) << (7 - 2 * l)) & 256u);
                        const uint32_t g0 = iq3s_grid[i0];
                        const uint32_t g1 = iq3s_grid[i1];
                        const auto* b0 = reinterpret_cast<const uint8_t*>(&g0);
                        const auto* b1 = reinterpret_cast<const uint8_t*>(&g1);
                        const uint8_t sb = sgn[l];
                        for (int j = 0; j < 4; ++j) {
                            y[j]     = dl * static_cast<float>(b0[j]) * ((sb & kmask_iq2xs[j]) ? -1.0f : 1.0f);
                            y[j + 4] = dl * static_cast<float>(b1[j]) * ((sb & kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
                        }
                        y += 8;
                    }
                    qs += 8;
                    sgn += 4;
                }
                qh += 2;
            }
        }
        return true;
    }
    case 22: { // IQ2_S (256 vals, 82 B: fp16 d, 64 B qs+signs, 8 B qh, 8 B scales)
        if ((n % 256) != 0) return false;
        const int nb = n / 256;
        float* y = dst;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + static_cast<size_t>(b) * 82;
            const float d = fp16_bits_to_f32(rd_u16_le(blk));
            const uint8_t* qs = blk + 2;
            const uint8_t* sgn = qs + 32;
            const uint8_t* qh = blk + 66;
            const uint8_t* sc = blk + 74;
            for (int ib = 0; ib < 8; ++ib) {
                const float db[2] = {
                    d * (0.5f + static_cast<float>(sc[ib] & 0x0Fu)) * 0.25f,
                    d * (0.5f + static_cast<float>(sc[ib] >> 4)) * 0.25f,
                };
                for (int l = 0; l < 4; ++l) {
                    const uint32_t idx = qs[l] | ((static_cast<uint32_t>(qh[ib]) << (8 - 2 * l)) & 0x300u);
                    const uint64_t gval = iq2s_grid[idx];
                    const auto* gv = reinterpret_cast<const uint8_t*>(&gval);
                    const float dl = db[l >> 1];
                    for (int j = 0; j < 8; ++j) {
                        y[j] = dl * static_cast<float>(gv[j]) * ((sgn[l] & kmask_iq2xs[j]) ? -1.0f : 1.0f);
                    }
                    y += 8;
                }
                qs += 4;
                sgn += 4;
            }
        }
        return true;
    }
    case 23: { // IQ4_XS (256 vals, 136 B: fp16 d, uint16 scales_h, 4 B scales_l, 128 B qs)
        if ((n % 256) != 0) return false;
        const int nb = n / 256;
        float* y = dst;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + static_cast<size_t>(b) * 136;
            const float d = fp16_bits_to_f32(rd_u16_le(blk));
            const uint16_t sc_h = rd_u16_le(blk + 2);
            const uint8_t* sc_l = blk + 4;
            const uint8_t* qs = blk + 8;
            for (int ib = 0; ib < 8; ++ib) {
                const int ls = static_cast<int>(((sc_l[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu) |
                                                (((sc_h >> (2 * ib)) & 3u) << 4));
                const float dl = d * static_cast<float>(ls - 32);
                for (int j = 0; j < 16; ++j) {
                    y[j]      = dl * static_cast<float>(kvalues_iq4nl[qs[j] & 0x0Fu]);
                    y[j + 16] = dl * static_cast<float>(kvalues_iq4nl[qs[j] >> 4]);
                }
                y += 32;
                qs += 16;
            }
        }
        return true;
    }
    case 29: { // IQ1_M (256 vals, 56 B: 32 B qs, 16 B qh, 8 B scales)
        if ((n % 256) != 0) return false;
        const int nb = n / 256;
        float* y = dst;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + static_cast<size_t>(b) * 56;
            const uint8_t* qs = blk;
            const uint8_t* qh = blk + 32;
            const uint16_t s0 = rd_u16_le(blk + 48);
            const uint16_t s1 = rd_u16_le(blk + 50);
            const uint16_t s2 = rd_u16_le(blk + 52);
            const uint16_t s3 = rd_u16_le(blk + 54);
            const uint16_t scw[4] = {s0, s1, s2, s3};
            const uint16_t d_bits = static_cast<uint16_t>((s0 >> 12) | ((s1 >> 8) & 0x00F0u) |
                                                          ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
            const float d = fp16_bits_to_f32(d_bits);
            for (int ib = 0; ib < 8; ++ib) {
                const uint16_t sw = scw[ib >> 1];
                const int sh = 6 * (ib & 1);
                const float dl0 = d * static_cast<float>(2 * ((sw >> sh) & 7u) + 1);
                const float dl1 = d * static_cast<float>(2 * ((sw >> (sh + 3)) & 7u) + 1);
                const uint32_t idx[4] = {
                    static_cast<uint32_t>(qs[0]) | ((static_cast<uint32_t>(qh[0]) << 8) & 0x700u),
                    static_cast<uint32_t>(qs[1]) | ((static_cast<uint32_t>(qh[0]) << 4) & 0x700u),
                    static_cast<uint32_t>(qs[2]) | ((static_cast<uint32_t>(qh[1]) << 8) & 0x700u),
                    static_cast<uint32_t>(qs[3]) | ((static_cast<uint32_t>(qh[1]) << 4) & 0x700u),
                };
                const float delta[4] = {
                    (qh[0] & 0x08u) ? -kIq1Delta : kIq1Delta,
                    (qh[0] & 0x80u) ? -kIq1Delta : kIq1Delta,
                    (qh[1] & 0x08u) ? -kIq1Delta : kIq1Delta,
                    (qh[1] & 0x80u) ? -kIq1Delta : kIq1Delta,
                };
                for (int l = 0; l < 4; ++l) {
                    const float dl = (l < 2) ? dl0 : dl1;
                    const uint64_t gval = iq1s_grid[idx[l]];
                    const auto* gv = reinterpret_cast<const int8_t*>(&gval);
                    for (int j = 0; j < 8; ++j) {
                        y[j] = dl * (static_cast<float>(gv[j]) + delta[l]);
                    }
                    y += 8;
                }
                qs += 4;
                qh += 2;
            }
        }
        return true;
    }
    case 39: { // MXFP4 (32 vals, 17 B: uint8 e8m0, 16 B E2M1 pairs)
        if ((n % 32) != 0) return false;
        const int nb = n / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + static_cast<size_t>(b) * 17;
            const float d = e8m0_to_f32_half(blk[0]);
            const uint8_t* qs = blk + 1;
            float* out = dst + b * 32;
            for (int j = 0; j < 16; ++j) {
                out[j]      = static_cast<float>(kvalues_mxfp4x2[qs[j] & 0x0Fu]) * d;
                out[j + 16] = static_cast<float>(kvalues_mxfp4x2[qs[j] >> 4]) * d;
            }
        }
        return true;
    }
    case 40: { // NVFP4 (64 vals, 36 B: 4 B UE4M3 scales, 32 B E2M1 pairs)
        if ((n % 64) != 0) return false;
        const int nb = n / 64;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + static_cast<size_t>(b) * 36;
            const uint8_t* sc = blk;
            const uint8_t* qs = blk + 4;
            for (int s = 0; s < 4; ++s) {
                const float d = ue4m3_to_f32_half(sc[s]);
                const uint8_t* qsub = qs + s * 8;
                float* out = dst + b * 64 + s * 16;
                for (int j = 0; j < 8; ++j) {
                    out[j]     = static_cast<float>(kvalues_mxfp4x2[qsub[j] & 0x0Fu]) * d;
                    out[j + 8] = static_cast<float>(kvalues_mxfp4x2[qsub[j] >> 4]) * d;
                }
            }
        }
        return true;
    }
    case 42: { // Q2_0 (64 vals, 18 B: fp16 d, 16 B 2-bit quants: 0=-1,1=0,2=+1,3=+2)
        if ((n % 64) != 0) return false;
        const int nb = n / 64;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + static_cast<size_t>(b) * 18;
            const float d = fp16_bits_to_f32(rd_u16_le(blk));
            const uint8_t* qs = blk + 2;
            float* out = dst + b * 64;
            for (int j = 0; j < 64; ++j) {
                const int q = static_cast<int>((qs[j >> 2] >> ((j & 3) * 2)) & 3u);
                out[j] = static_cast<float>(q - 1) * d;
            }
        }
        return true;
    }
    default:
        return false;
    }
}

} // namespace strata::glimmer
