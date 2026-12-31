// SPDX-License-Identifier: MIT
// xe2_q1_0.hpp - Q1_0 for the Xe2 core: 128 weights = fp16 scale + 128 sign bits, w = +-d (bit 1 = +d).
// Tile, 16 rows x 256 weights, 576 bytes, same size as GGUF: fp16 d[2][16], then per 32 weights one register (dword = one row).  Bit 2i + 1 holds value i,
//   bit 2i value 16 + i, both inverted: with a one below it, an inverted sign bit is the 2-bit number +1 (01) or -1 (11).
#pragma once
#include "xe2_core.hpp"

namespace strata::xe2 {

struct Q1_0 : NoTable {
    static constexpr Act A = Act::Q8_0;
    static constexpr int BW = 128, BB = 18;
    static constexpr int TW = 256, HB = 64, SB = 64, TB = HB + TW / 32 * SB;
    static constexpr int U = 1;                               // 576 bytes per decode step
    static constexpr int NG = 1, WD = 32;
    static constexpr bool MINS = false, FP = false;
    static constexpr bool EXACT_BYTES = true;                 // unpack returns the GGUF bytes, not only the values
    static constexpr unsigned FIT128 = k16x32 | k16x64 | k32x32, FIT256 = k16x64 | k16x128 | k32x32 | k32x64 | k64x32;

    static constexpr int bit(int j) { return j < 16 ? 2 * j + 1 : 2 * (j - 16); }
    // sb = first sub-block of the GGUF block (0 or 4)
    static void pack(const uint8_t* b, uint8_t* tile, int r, int sb) {
        std::memcpy(tile + (sb / 4 * 16 + r) * 2, b, 2);
        for (int j = 0; j < 128; ++j)
            if (!((b[2 + j / 8] >> (j % 8)) & 1)) tile[HB + (sb + j / 32) * SB + r * 4 + bit(j % 32) / 8] |= (uint8_t) (1u << (bit(j % 32) % 8));
    }
    static void unpack(const uint8_t* tile, uint8_t* b, int r, int sb) {
        std::memcpy(b, tile + (sb / 4 * 16 + r) * 2, 2); std::memset(b + 2, 0, 16);
        for (int j = 0; j < 128; ++j)
            if (!((tile[HB + (sb + j / 32) * SB + r * 4 + bit(j % 32) / 8] >> (bit(j % 32) % 8)) & 1)) b[2 + j / 8] |= (uint8_t) (1u << (j % 8));
    }
    static constexpr int PR = 32;                             // prepared header: the two scale rows as floats
    XE2_FN static es::simd<uint32_t, PR> prepare(es::simd<uint32_t, HB / 4> head) {
        es::simd<float, 32> s = fp16_to_f32<32>(head.template bit_cast_view<uint16_t>());
        return es::simd<uint32_t, PR>(s.template bit_cast_view<uint32_t>());
    }
    template <int I> XE2_FN static es::simd<float, 16> scale(es::simd<uint32_t, PR>& p) { return es::simd<float, 16>(p.template bit_cast_view<float>().template select<16, 1>(I / 4 * 16)); }
    XE2_FN static es::simd<uint32_t, WD> weights(es::simd<uint32_t, SB / 4> x) {
        es::simd<uint32_t, WD> w;
        w.template select<16, 1>(0) = x | 0x55555555u;
        w.template select<16, 1>(16) = (x << 1) | 0x55555555u;
        return w;
    }
    template <int R, int G> XE2_FN static es::simd<int, 16 * R> dot(es::simd<uint32_t, WD>& w, es::simd<int8_t, 32 * R> a) {
        return dpas<WP::s2, R, WD>(es::simd<int, 16 * R>(kBiasBits), w, a);
    }
};

}  // namespace strata::xe2
