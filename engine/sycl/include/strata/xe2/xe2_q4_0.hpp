// SPDX-License-Identifier: MIT
// xe2_q4_0.hpp - Q4_0 for the Xe2 core: 32 weights = fp16 scale + 32 nibbles, w = (n - 8) d.
// n - 8 as a signed 4-bit number is n ^ 8.  The tile stores that, so its bytes are the DPAS operand and unpacking costs nothing.
// Tile, 16 rows x 64 weights, 576 bytes: fp16 d[2][16], then per 32 weights 256 bytes of s4 (dword = 8 weights of one row).  Same size as GGUF.
#pragma once
#include "xe2_core.hpp"

namespace strata::xe2 {

struct Q4_0 : NoTable {
    static constexpr Act A = Act::Q8_0;
    static constexpr int BW = 32, BB = 18;                    // GGUF block: weights, bytes
    static constexpr int TW = 64, HB = 64, SB = 256, TB = HB + TW / 32 * SB;
    static constexpr int U = 4;                               // tiles per decode step: 2304 bytes
    static constexpr int NG = 1, WD = 64;
    static constexpr bool MINS = false, FP = false;
    static constexpr bool EXACT_BYTES = true;                 // unpack returns the GGUF bytes, not only the values
    static constexpr unsigned FIT128 = k16x32 | k16x64 | k32x32, FIT256 = k16x64 | k16x128 | k32x32 | k32x64 | k64x32;

    static void pack(const uint8_t* b, uint8_t* tile, int r, int sb) {
        std::memcpy(tile + (sb * 16 + r) * 2, b, 2);
        for (int j = 0; j < 32; ++j) put4(tile + HB + sb * SB, r, j, ((b[2 + j % 16] >> (j / 16 * 4)) & 15u) ^ 8u);
    }
    static void unpack(const uint8_t* tile, uint8_t* b, int r, int sb) {
        std::memcpy(b, tile + (sb * 16 + r) * 2, 2);
        for (int j = 0; j < 16; ++j) b[2 + j] = (uint8_t) ((get4(tile + HB + sb * SB, r, j) ^ 8u) | (get4(tile + HB + sb * SB, r, j + 16) ^ 8u) << 4);
    }
    static constexpr int PR = 32;                             // prepared header: the two scale rows as floats
    XE2_FN static es::simd<uint32_t, PR> prepare(es::simd<uint32_t, HB / 4> head) {
        es::simd<float, 32> s = fp16_to_f32<32>(head.template bit_cast_view<uint16_t>());
        return es::simd<uint32_t, PR>(s.template bit_cast_view<uint32_t>());
    }
    template <int I> XE2_FN static es::simd<float, 16> scale(es::simd<uint32_t, PR>& p) { return es::simd<float, 16>(p.template bit_cast_view<float>().template select<16, 1>(16 * I)); }
    XE2_FN static es::simd<uint32_t, WD> weights(es::simd<uint32_t, SB / 4> raw) { return raw; }
    template <int R, int G> XE2_FN static es::simd<int, 16 * R> dot(es::simd<uint32_t, WD>& w, es::simd<int8_t, 32 * R> a) {
        return dpas<WP::s4, R, WD>(es::simd<int, 16 * R>(kBiasBits), w, a);
    }
};

}  // namespace strata::xe2
