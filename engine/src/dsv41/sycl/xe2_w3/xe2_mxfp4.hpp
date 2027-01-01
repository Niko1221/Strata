// SPDX-License-Identifier: MIT
// xe2_mxfp4.hpp - MXFP4 for the Xe2 core: 32 weights = E8M0 scale byte e + 32 E2M1 values, w = 2^(e - 128) v with v = 0, +-1, 2, 3, 4, 6, 8, 12.
// Tile, 16 rows x 128 weights, 1088 bytes, same size as GGUF: e[4][16], then per 32 weights 4 registers X0..X3.  Byte lanes (dword = one row):
//   X_i low nibble = code of value 4i + lane, high nibble = code of value 16 + 4i + lane
// The code of a value is chosen so that a few logic operations on whole registers give its int8 form.  Most codes are the low 4 bits of the value in two's complement, with the top bit as sign:
//   0 1 2 3 4 6 and -1 -2 -3 -4 -6 -8.  The other three values take codes that stay free, all of them with bit 0 set and bits 3 and 2 different:  8 = 1001, -12 = 0101, 12 = 1011.
//   For those bit 0 is turned, with bit 1 set also bits 1 and 2, and the sign is the opposite of bit 3.
// No table is involved.  -0 is stored as 0.  Scales below 2^-126 count as 0; |w| must stay below 2^100.
#pragma once
#include "xe2_core.hpp"

namespace strata::xe2 {

struct MXFP4 : NoTable {
    static constexpr Act A = Act::Q8_0;
    static constexpr int BW = 32, BB = 17;
    static constexpr int TW = 128, HB = 64, SB = 256, TB = HB + TW / 32 * SB;
    static constexpr int U = 2;                               // 2176 bytes per decode step
    static constexpr int NG = 1, WD = 128;
    static constexpr bool MINS = false, FP = false;
    static constexpr bool EXACT_BYTES = false;                // -0 comes back as 0
    static constexpr unsigned FIT128 = k16x32 | k16x64 | k32x32, FIT256 = k16x64 | k16x128 | k32x32 | k32x64 | k64x32;

    static unsigned code(unsigned n) {                        // GGUF nibble: sign, 2-bit exponent, 1-bit mantissa
        const int m = n & 7, a = m < 2 ? m : (2 + m % 2) << (m / 2 - 1), v = n & 8 ? -a : a;
        return v == 8 ? 9u : v == -12 ? 5u : v == 12 ? 11u : (unsigned) v & 15u;
    }
    static void pack(const uint8_t* b, uint8_t* tile, int r, int sb) {
        tile[sb * 16 + r] = b[0];
        uint8_t* t = tile + HB + sb * SB;
        for (int j = 0; j < 32; ++j) t[j % 16 / 4 * 64 + r * 4 + j % 4] |= (uint8_t) (code(j < 16 ? b[1 + j] & 15u : b[1 + j - 16] >> 4) << (j < 16 ? 0 : 4));
    }
    static void unpack(const uint8_t* tile, uint8_t* b, int r, int sb) {
        b[0] = tile[sb * 16 + r]; std::memset(b + 1, 0, 16);
        const uint8_t* t = tile + HB + sb * SB;
        for (int j = 0; j < 32; ++j) {
            const unsigned c = (unsigned) (t[j % 16 / 4 * 64 + r * 4 + j % 4] >> (j < 16 ? 0 : 4)) & 15u;
            for (unsigned n = 0; n < 16; ++n) if (n != 8 && code(n) == c) b[1 + j % 16] |= (uint8_t) (n << (j < 16 ? 0 : 4));
        }
    }
    static constexpr int PR = 16;                             // prepared header: the scale bytes
    XE2_FN static es::simd<uint32_t, PR> prepare(es::simd<uint32_t, HB / 4> head) { return head; }
    template <int I> XE2_FN static es::simd<float, 16> scale(es::simd<uint32_t, PR>& p) {
        es::simd<uint32_t, 16> e = es::simd<uint8_t, 16>(p.template bit_cast_view<uint8_t>().template select<16, 1>(16 * I));
        e = e << 23;
        return es::simd<float, 16>(e.template bit_cast_view<float>()) * 0.5f;
    }
    XE2_FN static es::simd<uint32_t, WD> weights(es::simd<uint32_t, SB / 4> x) {
        es::simd<uint32_t, WD> w;
        urange<4>([&](auto i) XE2_LAMBDA {                    // one register, as 16-bit numbers: their masks fit into the instructions
            using V = es::simd<uint16_t, 32>; V c = x.template bit_cast_view<uint16_t>().template select<32, 1>(32 * i), a = c >> (uint16_t) 2, b = c >> (uint16_t) 3;
            V odd = V(c & V(a ^ b)) & (uint16_t) 0x1111;      // the three values with codes of their own
            V two = V(odd & V(c >> (uint16_t) 1)) * (uint16_t) 6, low = V(c ^ odd) ^ two;                         // the low nibble of the value
            V sign = V(V(b ^ odd) & (uint16_t) 0x1111) * (uint16_t) 15;                                           // and the high one, 0 or 15
            w.template bit_cast_view<uint16_t>().template select<32, 1>(32 * i) = V(low & (uint16_t) 0x0F0F) | V(V(sign << (uint16_t) 4) & (uint16_t) 0xF0F0);
            w.template bit_cast_view<uint16_t>().template select<32, 1>(128 + 32 * i) = V(V(low >> (uint16_t) 4) & (uint16_t) 0x0F0F) | V(sign & (uint16_t) 0xF0F0);
        });
        return w;
    }
    template <int R, int G> XE2_FN static es::simd<int, 16 * R> dot(es::simd<uint32_t, WD>& w, es::simd<int8_t, 32 * R> a) {
        return dpas<WP::s8, R, WD>(es::simd<int, 16 * R>(kBiasBits), w, a);
    }
};

}  // namespace strata::xe2
