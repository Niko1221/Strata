// SPDX-License-Identifier: MIT
// xe2_q8_0.hpp - Q8_0 for the Xe2 core: 32 weights = fp16 scale + 32 int8, w = q d.
// Tile, 16 rows x 64 weights, 1088 bytes: fp16 d[2][16], then per 32 weights 512 bytes of s8 (dword = 4 weights of one row).  Same size as GGUF.
#pragma once
#include "xe2_core.hpp"

namespace strata::xe2 {

struct Q8_0 : NoTable {
    static constexpr Act A = Act::Q8_0;
    static constexpr int BW = 32, BB = 34;
    static constexpr int TW = 64, HB = 64, SB = 512, TB = HB + TW / 32 * SB;
    static constexpr int U = 2;                               // 2176 bytes per decode step
    static constexpr int NG = 1, WD = 128;
    static constexpr bool MINS = false, FP = false;
    static constexpr bool EXACT_BYTES = true;                 // unpack returns the GGUF bytes, not only the values
    static constexpr unsigned FIT128 = k16x32 | k16x64 | k32x32, FIT256 = k16x64 | k16x128 | k32x32 | k32x64 | k64x32;

    static void pack(const uint8_t* b, uint8_t* tile, int r, int sb) {
        std::memcpy(tile + (sb * 16 + r) * 2, b, 2);
        for (int j = 0; j < 32; ++j) tile[HB + sb * SB + at8(r, j)] = b[2 + j];
    }
    static void unpack(const uint8_t* tile, uint8_t* b, int r, int sb) {
        std::memcpy(b, tile + (sb * 16 + r) * 2, 2);
        for (int j = 0; j < 32; ++j) b[2 + j] = tile[HB + sb * SB + at8(r, j)];
    }
    static constexpr int PR = 32;                             // prepared header: the two scale rows as floats
    XE2_FN static es::simd<uint32_t, PR> prepare(es::simd<uint32_t, HB / 4> head) {
        es::simd<float, 32> s = fp16_to_f32<32>(head.template bit_cast_view<uint16_t>());
        return es::simd<uint32_t, PR>(s.template bit_cast_view<uint32_t>());
    }
    template <int I> XE2_FN static es::simd<float, 16> scale(es::simd<uint32_t, PR>& p) { return es::simd<float, 16>(p.template bit_cast_view<float>().template select<16, 1>(16 * I)); }
    XE2_FN static es::simd<uint32_t, WD> weights(es::simd<uint32_t, SB / 4> raw) { return raw; }
    template <int R, int G> XE2_FN static es::simd<int, 16 * R> dot(es::simd<uint32_t, WD>& w, es::simd<int8_t, 32 * R> a) {
        return dpas<WP::s8, R, WD>(es::simd<int, 16 * R>(kBiasBits), w, a);
    }
};

}  // namespace strata::xe2
