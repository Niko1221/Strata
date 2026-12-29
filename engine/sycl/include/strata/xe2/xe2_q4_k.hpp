// SPDX-License-Identifier: MIT
// xe2_q4_k.hpp - Q4_K for the Xe2 core: 256 weights = fp16 d, fp16 dmin, 8 x 6-bit scale, 8 x 6-bit min, 256 nibbles; w = d sc[s] n - dmin m[s].
// Tile, 16 rows x 256 weights, 2304 bytes, same size as GGUF:
//   register 0       fp16 d[16], fp16 dmin[16]
//   registers 1-3    192 bytes A, B, C.  Low 6 bits: A = sc[0..3][16 rows], B = sc[4..7][16 rows], C = m[0..3] as [16 rows][4].  The top 2 bits of the
//                    three bytes at one position hold the 6 bits of m[4..7] as [16 rows][4].
//   registers 4-35   per 32 weights 256 bytes of u4 (dword = 8 weights of one row): the DPAS operand as it is
#pragma once
#include "xe2_core.hpp"

namespace strata::xe2 {

/// the 6-bit fields Q4_K and Q5_K share
struct KHead {
    static void fields(const uint8_t* p, unsigned* sc, unsigned* m) {               // 12 GGUF bytes -> 8 scales, 8 mins
        for (int i = 0; i < 4; ++i) {
            sc[i] = p[i] & 63u; m[i] = p[4 + i] & 63u;
            sc[4 + i] = (p[8 + i] & 15u) | (p[i] >> 6) << 4; m[4 + i] = (unsigned) (p[8 + i] >> 4) | (unsigned) (p[4 + i] >> 6) << 4;
        }
    }
    static void pack(const uint8_t* b, uint8_t* tile, int r) {                       // b: GGUF block, starting with d, dmin, 12 bytes
        std::memcpy(tile + 2 * r, b, 2); std::memcpy(tile + 32 + 2 * r, b + 2, 2);
        unsigned sc[8], m[8];
        fields(b + 4, sc, m);
        uint8_t *A = tile + 64, *B = tile + 128, *C = tile + 192;
        for (int i = 0; i < 4; ++i) {
            A[i * 16 + r] |= (uint8_t) sc[i]; B[i * 16 + r] |= (uint8_t) sc[4 + i]; C[r * 4 + i] |= (uint8_t) m[i];
            A[r * 4 + i] |= (uint8_t) ((m[4 + i] & 3u) << 6); B[r * 4 + i] |= (uint8_t) ((m[4 + i] >> 2 & 3u) << 6); C[r * 4 + i] |= (uint8_t) ((m[4 + i] >> 4) << 6);
        }
    }
    static void unpack(const uint8_t* tile, uint8_t* b, int r) {
        std::memcpy(b, tile + 2 * r, 2); std::memcpy(b + 2, tile + 32 + 2 * r, 2);
        const uint8_t *A = tile + 64, *B = tile + 128, *C = tile + 192;
        for (int i = 0; i < 4; ++i) {
            const unsigned s0 = A[i * 16 + r] & 63u, s1 = B[i * 16 + r] & 63u, m0 = C[r * 4 + i] & 63u;
            const unsigned m1 = (unsigned) (A[r * 4 + i] >> 6) | (unsigned) (B[r * 4 + i] >> 6) << 2 | (unsigned) (C[r * 4 + i] >> 6) << 4;
            b[4 + i] = (uint8_t) (s0 | (s1 >> 4) << 6); b[8 + i] = (uint8_t) (m0 | (m1 >> 4) << 6); b[12 + i] = (uint8_t) ((s1 & 15u) | (m1 & 15u) << 4);
        }
    }
    static constexpr int PR = 48;                             // prepared header: 8 rows of scale bytes, then d as floats
    XE2_FN static es::simd<uint32_t, PR> prepare(es::simd<uint32_t, 64> head) {
        es::simd<uint32_t, PR> p;
        p.template select<32, 1>(0) = es::simd<uint32_t, 32>(head.template select<32, 1>(16)) & 0x3F3F3F3Fu;
        es::simd<float, 16> d = fp16_to_f32<16>(head.template bit_cast_view<uint16_t>().template select<16, 1>(0));
        p.template select<16, 1>(32) = d.template bit_cast_view<uint32_t>();
        return p;
    }
    /// d * sc[I]
    template <int I> XE2_FN static es::simd<float, 16> scale(es::simd<uint32_t, PR>& p) {
        es::simd<float, 16> s = es::simd<uint8_t, 16>(p.template bit_cast_view<uint8_t>().template select<16, 1>(16 * I));
        return s * es::simd<float, 16>(p.template bit_cast_view<float>().template select<16, 1>(32));
    }
    XE2_FN static void mins(es::simd<uint32_t, 64> head, es::simd<float, 16>& dm, es::simd<uint32_t, 32>& m) {
        dm = fp16_to_f32<16>(head.template bit_cast_view<uint16_t>().template select<16, 1>(16));
        es::simd<uint32_t, 16> a = head.template select<16, 1>(16), b = head.template select<16, 1>(32), c = head.template select<16, 1>(48);
        m.template select<16, 1>(0) = c & 0x3F3F3F3Fu;
        m.template select<16, 1>(16) = ((a >> 6) & 0x03030303u) | ((b >> 4) & 0x0C0C0C0Cu) | ((c >> 2) & 0x30303030u);
    }
};

struct Q4_K : NoTable {
    static constexpr Act A = Act::Q8_K;
    static constexpr int BW = 256, BB = 144;
    static constexpr int TW = 256, HB = 256, SB = 256, TB = HB + TW / 32 * SB;
    static constexpr int U = 1;                               // 2304 bytes per decode step
    static constexpr int NG = 1, WD = 64;
    static constexpr bool MINS = true, FP = false;
    static constexpr bool EXACT_BYTES = true;                 // unpack returns the GGUF bytes, not only the values
    static constexpr unsigned FIT128 = k16x32 | k16x64 | k32x32, FIT256 = k16x64 | k16x128 | k32x32 | k32x64 | k64x32;

    // GGUF nibbles: per 64 weights 32 bytes, low nibbles first
    static void pack(const uint8_t* b, uint8_t* tile, int r, int) {
        KHead::pack(b, tile, r);
        for (int j = 0; j < 256; ++j) put4(tile + HB + j / 32 * SB, r, j % 32, (b[16 + j / 64 * 32 + j % 32] >> (j / 32 % 2 * 4)) & 15u);
    }
    static void unpack(const uint8_t* tile, uint8_t* b, int r, int) {
        KHead::unpack(tile, b, r);
        std::memset(b + 16, 0, 128);
        for (int j = 0; j < 256; ++j) b[16 + j / 64 * 32 + j % 32] |= (uint8_t) (get4(tile + HB + j / 32 * SB, r, j % 32) << (j / 32 % 2 * 4));
    }
    static constexpr int PR = KHead::PR;
    XE2_FN static es::simd<uint32_t, PR> prepare(es::simd<uint32_t, HB / 4> head) { return KHead::prepare(head); }
    template <int I> XE2_FN static es::simd<float, 16> scale(es::simd<uint32_t, PR>& p) { return KHead::scale<I>(p); }
    XE2_FN static void mins(es::simd<uint32_t, HB / 4> head, es::simd<float, 16>& dm, es::simd<uint32_t, 32>& m) { KHead::mins(head, dm, m); }
    XE2_FN static es::simd<uint32_t, WD> weights(es::simd<uint32_t, SB / 4> raw) { return raw; }
    template <int R, int G> XE2_FN static es::simd<int, 16 * R> dot(es::simd<uint32_t, WD>& w, es::simd<int8_t, 32 * R> a) {
        return dpas<WP::u4, R, WD>(es::simd<int, 16 * R>(kBiasBits), w, a);
    }
};

}  // namespace strata::xe2
