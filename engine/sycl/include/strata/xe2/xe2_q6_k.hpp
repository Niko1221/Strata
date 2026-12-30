// SPDX-License-Identifier: MIT
// xe2_q6_k.hpp - Q6_K for the Xe2 core: 256 weights = 256 six-bit values, 16 x int8 scale (one per 16 weights), fp16 d; w = d sc[i] (n - 32).
// Tile, 16 rows x 256 weights, 3392 bytes (GGUF: 3360, the rest is padding):
//   register 0       fp16 d[16], 32 bytes unused
//   registers 1-4    int8 sc[16][16 rows]
//   then per 32 weights 6 registers X0..X3, Y0, Y1.  With u = (n - 32) as a 6-bit two's complement number and byte lanes (dword = one row):
//     X_i bits 2-7 = u of value 4i + lane, bits 0-1 = high 2 bits of u of value 16 + 4i + lane;  Y_(i/2) nibble i % 2 = low 4 bits of the latter
// A byte with u in its top 6 bits is 4 (n - 32) as int8, so masks and shifts give the s8 DPAS operand; the factor 4 goes into the scale.
// Every 16 weights have their own scale: they fill half of a DPAS, the other half is zero registers.  Two DPAS per 32 weights.
#pragma once
#include "xe2_core.hpp"

namespace strata::xe2 {

struct Q6_K : NoTable {
    static constexpr Act A = Act::Q8_K;
    static constexpr int BW = 256, BB = 210;
    static constexpr int TW = 256, HB = 320, SB = 384, TB = HB + TW / 32 * SB;
    static constexpr int U = 1;                               // 3392 bytes per decode step
    static constexpr int NG = 2, WD = 192;                    // values 0-15, zeros, values 16-31
    static constexpr bool MINS = false, FP = false;
    static constexpr bool EXACT_BYTES = true;                 // unpack returns the GGUF bytes, not only the values
    static constexpr unsigned FIT128 = k16x32 | k16x64, FIT256 = k16x64 | k16x128 | k32x32 | k32x64 | k64x32;

    // GGUF, per 128 weights: 64 bytes of low nibbles (2 x 32 values each), 32 bytes of 2-bit high parts
    static unsigned get(const uint8_t* b, int j) {
        const int h = j / 128, l = j % 32, q = j % 128 / 32;
        return ((b[h * 64 + q % 2 * 32 + l] >> (q / 2 * 4)) & 15u) | ((b[128 + h * 32 + l] >> (2 * q)) & 3u) << 4;
    }
    static void pack(const uint8_t* b, uint8_t* tile, int r, int) {
        std::memcpy(tile + 2 * r, b + 208, 2);
        for (int i = 0; i < 16; ++i) tile[64 + i * 16 + r] = b[192 + i];
        for (int j = 0; j < 256; ++j) {
            uint8_t* t = tile + HB + j / 32 * SB; const int l = j % 32, i = l % 16 / 4, at = i * 64 + r * 4 + l % 4;
            const unsigned u = get(b, j) ^ 32u;
            if (l < 16) t[at] |= (uint8_t) (u << 2);
            else { t[at] |= (uint8_t) (u >> 4); t[256 + i / 2 * 64 + r * 4 + l % 4] |= (uint8_t) ((u & 15u) << (i % 2 * 4)); }
        }
    }
    static void unpack(const uint8_t* tile, uint8_t* b, int r, int) {
        std::memset(b, 0, 210);
        std::memcpy(b + 208, tile + 2 * r, 2);
        for (int i = 0; i < 16; ++i) b[192 + i] = tile[64 + i * 16 + r];
        for (int j = 0; j < 256; ++j) {
            const uint8_t* t = tile + HB + j / 32 * SB; const int l = j % 32, i = l % 16 / 4, at = i * 64 + r * 4 + l % 4;
            const unsigned u = l < 16 ? (unsigned) (t[at] >> 2) : (t[at] & 3u) << 4 | ((unsigned) (t[256 + i / 2 * 64 + r * 4 + l % 4] >> (i % 2 * 4)) & 15u);
            const unsigned n = u ^ 32u; const int h = j / 128, q = j % 128 / 32;
            b[h * 64 + q % 2 * 32 + l] |= (uint8_t) ((n & 15u) << (q / 2 * 4)); b[128 + h * 32 + l] |= (uint8_t) ((n >> 4) << (2 * q));
        }
    }
    static constexpr int PR = 80;                             // prepared header: 16 rows of scale bytes, then d / 4 as floats
    XE2_FN static es::simd<uint32_t, PR> prepare(es::simd<uint32_t, HB / 4> head) {
        es::simd<uint32_t, PR> p;
        p.template select<64, 1>(0) = head.template select<64, 1>(16);
        es::simd<float, 16> d = fp16_to_f32<16>(head.template bit_cast_view<uint16_t>().template select<16, 1>(0)) * 0.25f;
        p.template select<16, 1>(64) = d.template bit_cast_view<uint32_t>();
        return p;
    }
    template <int I> XE2_FN static es::simd<float, 16> scale(es::simd<uint32_t, PR>& p) {
        es::simd<float, 16> s = es::simd<int8_t, 16>(p.template bit_cast_view<int8_t>().template select<16, 1>(16 * I));
        return s * es::simd<float, 16>(p.template bit_cast_view<float>().template select<16, 1>(64));
    }
    XE2_FN static es::simd<uint32_t, WD> weights(es::simd<uint32_t, SB / 4> raw) {
        es::simd<uint32_t, WD> w;
        es::simd<uint32_t, 64> x = raw.template select<64, 1>(0), lo;
        urange<2>([&](auto i) XE2_LAMBDA {
            es::simd<uint32_t, 16> y = raw.template select<16, 1>(64 + 16 * i);
            lo.template select<16, 1>(32 * i) = y << 2; lo.template select<16, 1>(32 * i + 16) = y >> 2;
        });
        w.template select<64, 1>(0) = x & 0xFCFCFCFCu;
        w.template select<64, 1>(64) = 0u;
        w.template select<64, 1>(128) = ((x << 6) & 0xC0C0C0C0u) | (lo & 0x3C3C3C3Cu);
        return w;
    }
    template <int R, int G> XE2_FN static es::simd<int, 16 * R> dot(es::simd<uint32_t, WD>& w, es::simd<int8_t, 32 * R> a) {
        return dpas<WP::s8, R, 128>(es::simd<int, 16 * R>(kBiasBits), w.template select<128, 1>(64 * G), a);
    }
};

}  // namespace strata::xe2
