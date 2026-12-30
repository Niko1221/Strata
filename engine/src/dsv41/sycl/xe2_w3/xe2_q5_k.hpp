// SPDX-License-Identifier: MIT
// xe2_q5_k.hpp - Q5_K for the Xe2 core: like Q4_K with 5-bit values; w = d sc[s] n - dmin m[s].
// Tile, 16 rows x 256 weights, 2816 bytes, same size as GGUF: the 256-byte header of Q4_K, then per 32 weights 5 registers X0..X3, Y.  Byte lanes (dword = one row):
//   X_i bits 0-4 = value 4i + lane, bits 5-7 = low 3 bits of value 16 + 4i + lane;  Y bits 2i, 2i + 1 = high 2 bits of value 16 + 4i + lane
// so the 32 values become the 8 registers of a u8 DPAS operand with a mask for the first half and two shifts and two logic operations for the second.
#pragma once
#include "xe2_core.hpp"
#include "xe2_q4_k.hpp"

namespace strata::xe2 {

struct Q5_K : NoTable {
    static constexpr Act A = Act::Q8_K;
    static constexpr int BW = 256, BB = 176;
    static constexpr int TW = 256, HB = 256, SB = 320, TB = HB + TW / 32 * SB;
    static constexpr int U = 1;                               // 2816 bytes per decode step
    static constexpr int NG = 1, WD = 128;
    static constexpr bool MINS = true, FP = false;
    static constexpr bool EXACT_BYTES = true;                 // unpack returns the GGUF bytes, not only the values
    static constexpr unsigned FIT128 = k16x32 | k16x64, FIT256 = k16x64 | k16x128 | k32x32 | k32x64 | k64x32;

    // GGUF: 32 bytes of high bits (bit s of byte l = value 32 s + l), then per 64 weights 32 bytes of nibbles, low nibbles first
    static void pack(const uint8_t* b, uint8_t* tile, int r, int) {
        KHead::pack(b, tile, r);
        for (int s = 0; s < 8; ++s) {
            uint8_t* t = tile + HB + s * SB;
            for (int l = 0; l < 32; ++l) {
                const unsigned v = ((b[48 + s / 2 * 32 + l] >> (s % 2 * 4)) & 15u) | ((b[16 + l] >> s) & 1u) << 4;
                const int i = l % 16 / 4, at = i * 64 + r * 4 + l % 4;
                if (l < 16) t[at] |= (uint8_t) v;
                else { t[at] |= (uint8_t) ((v & 7u) << 5); t[256 + r * 4 + l % 4] |= (uint8_t) ((v >> 3) << (2 * i)); }
            }
        }
    }
    static void unpack(const uint8_t* tile, uint8_t* b, int r, int) {
        KHead::unpack(tile, b, r);
        std::memset(b + 16, 0, 160);
        for (int s = 0; s < 8; ++s) {
            const uint8_t* t = tile + HB + s * SB;
            for (int l = 0; l < 32; ++l) {
                const int i = l % 16 / 4, at = i * 64 + r * 4 + l % 4;
                const unsigned v = l < 16 ? t[at] & 31u : (unsigned) (t[at] >> 5) | ((unsigned) (t[256 + r * 4 + l % 4] >> (2 * i)) & 3u) << 3;
                b[48 + s / 2 * 32 + l] |= (uint8_t) ((v & 15u) << (s % 2 * 4)); b[16 + l] |= (uint8_t) ((v >> 4) << s);
            }
        }
    }
    static constexpr int PR = KHead::PR;
    XE2_FN static es::simd<uint32_t, PR> prepare(es::simd<uint32_t, HB / 4> head) { return KHead::prepare(head); }
    template <int I> XE2_FN static es::simd<float, 16> scale(es::simd<uint32_t, PR>& p) { return KHead::scale<I>(p); }
    XE2_FN static void mins(es::simd<uint32_t, HB / 4> head, es::simd<float, 16>& dm, es::simd<uint32_t, 32>& m) { KHead::mins(head, dm, m); }
    XE2_FN static es::simd<uint32_t, WD> weights(es::simd<uint32_t, SB / 4> raw) {
        es::simd<uint32_t, WD> w;
        es::simd<uint32_t, 64> x = raw.template select<64, 1>(0), hi;
        es::simd<uint32_t, 16> y = raw.template select<16, 1>(64);
        hi.template select<16, 1>(0) = y << 3; hi.template select<16, 1>(16) = y << 1; hi.template select<16, 1>(32) = y >> 1; hi.template select<16, 1>(48) = y >> 3;
        w.template select<64, 1>(0) = x & 0x1F1F1F1Fu;
        w.template select<64, 1>(64) = ((x >> 5) & 0x07070707u) | (hi & 0x18181818u);
        return w;
    }
    template <int R, int G> XE2_FN static es::simd<int, 16 * R> dot(es::simd<uint32_t, WD>& w, es::simd<int8_t, 32 * R> a) {
        return dpas<WP::u8, R, WD>(es::simd<int, 16 * R>(kBiasBits), w, a);
    }
};

}  // namespace strata::xe2
