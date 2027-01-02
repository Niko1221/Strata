// SPDX-License-Identifier: MIT
// xe2_iq4.hpp - IQ4_NL and IQ4_XS for the Xe2 core: 4-bit indices into a codebook of 16 int8 values.
//   IQ4_NL: 32 weights = fp16 d + 32 indices, w = d v.         IQ4_XS: 256 weights = fp16 d + 8 x 6-bit scale + 256 indices, w = d (ls - 32) v.
// The codebook is not in this file: the caller passes it to make_table, which derives the F::TABLE bytes that packing and the kernels read.
//
// The lookup runs in registers, 128 indices per register.  The index is relabelled when packing: code = high nibble of v, xor a constant.  That is unique for
// all values but two; the second of those gets the unused code, which the xor makes 0.  So the high nibble of v is the code itself (three logic operations
// repair code 0), and only the low nibble needs a lookup: a tree of 15 selects between constants, on masks made of the four code bits.
#pragma once
#include "xe2_core.hpp"

#include <cstdio>
#include <cstdlib>

namespace strata::xe2 {

struct Iq4Lookup {
    static constexpr bool WITH_HEAD = true;
    static constexpr unsigned FIT128 = k16x32, FIT256 = k16x64 | k16x128 | k32x32 | k32x64 | k64x32;
    static constexpr int TABLE = 128;                         // uint32 low[16] (low nibble of code c, repeated), uint32 flip, fix; uint8 code[16]; uint8 index[16]
    static void make_table(uint8_t* out, const int8_t* codebook) {
        std::memset(out, 0, TABLE);
        unsigned hi[16], used = 0; int twin = -1;
        for (int i = 0; i < 16; ++i) {
            hi[i] = ((uint8_t) codebook[i]) >> 4;
            if (used >> hi[i] & 1u) { if (twin >= 0) { std::fprintf(stderr, "xe2 IQ4: this codebook needs another relabelling\n"); std::abort(); } twin = i; }
            used |= 1u << hi[i];
        }
        unsigned free = 0;
        if (used != 0xFFFFu) while (used >> free & 1u) ++free;                             // all different: the codes are the high nibbles
        uint32_t low[16];
        for (int i = 0; i < 16; ++i) {
            const unsigned c = i == twin ? 0u : hi[i] ^ free;
            low[c] = ((uint8_t) codebook[i] & 15u) * 0x11111111u; out[72 + i] = (uint8_t) c; out[88 + c] = (uint8_t) i;
        }
        const uint32_t flip = free * 0x11111111u, fix = twin >= 0 ? (free ^ hi[twin]) * 0x11111111u : 0u;
        std::memcpy(out, low, 64); std::memcpy(out + 64, &flip, 4); std::memcpy(out + 68, &fix, 4);
    }
    struct Regs { es::simd<uint32_t, 32> k; };
    XE2_FN static Regs setup(const uint8_t* table) { Regs r; r.k = ld_run<32, false>(table); return r; }

    /// 4 registers of codes -> 8 registers of int8: the low nibbles, then the high nibbles of each byte
    XE2_FN static es::simd<uint32_t, 128> lookup(es::simd<uint32_t, 64> x, Regs& g) {
        using V = es::simd<uint32_t, 64>;
        V m0 = (x & 0x11111111u) * 15u, m1 = ((x >> 1) & 0x11111111u) * 15u, m2 = ((x >> 2) & 0x11111111u) * 15u, m3 = ((x >> 3) & 0x11111111u) * 15u;
        auto pick = [&](V m, V one, V zero) XE2_LAMBDA { return V((m & one) | (~m & zero)); };
        auto four = [&](auto at) XE2_LAMBDA {                 // codes at .. at + 3
            V a = pick(m0, V((uint32_t) g.k[at + 1]), V((uint32_t) g.k[at])), b = pick(m0, V((uint32_t) g.k[at + 3]), V((uint32_t) g.k[at + 2]));
            return pick(m1, b, a);
        };
        V l0 = pick(m2, four(std::integral_constant<int, 4>{}), four(std::integral_constant<int, 0>{}));
        V l1 = pick(m2, four(std::integral_constant<int, 12>{}), four(std::integral_constant<int, 8>{}));
        V lo = pick(m3, l1, l0);
        V zero = ~(m0 | m1 | m2 | m3) & V((uint32_t) g.k[17]);
        V hi = x ^ V((uint32_t) g.k[16]) ^ zero;
        es::simd<uint32_t, 128> w;
        w.template select<64, 1>(0) = (lo & 0x0F0F0F0Fu) | ((hi << 4) & 0xF0F0F0F0u);
        w.template select<64, 1>(64) = ((lo >> 4) & 0x0F0F0F0Fu) | (hi & 0xF0F0F0F0u);
        return w;
    }
    // codes in a sub-block of 256 bytes: byte lanes (dword = one row), register i: low nibble = value 4i + lane, high nibble = value 16 + 4i + lane
    static void put(uint8_t* sb, int r, const uint8_t* idx, const uint8_t* table) {          // idx: 16 GGUF bytes, low nibbles first
        for (int j = 0; j < 32; ++j) sb[j % 16 / 4 * 64 + r * 4 + j % 4] |= (uint8_t) (table[72 + (j < 16 ? idx[j] & 15 : idx[j - 16] >> 4)] << (j < 16 ? 0 : 4));
    }
    static void get(const uint8_t* sb, int r, uint8_t* idx, const uint8_t* table) {
        std::memset(idx, 0, 16);
        for (int j = 0; j < 32; ++j) idx[j % 16] |= (uint8_t) (table[88 + (sb[j % 16 / 4 * 64 + r * 4 + j % 4] >> (j < 16 ? 0 : 4) & 15)] << (j < 16 ? 0 : 4));
    }
};

/// Tile, 16 rows x 64 weights, 576 bytes, same size as GGUF: fp16 d[2][16], then 256 bytes of codes per 32 weights
struct IQ4_NL : Iq4Lookup {
    static constexpr Act A = Act::Q8_0;
    static constexpr int BW = 32, BB = 18;
    static constexpr int TW = 64, HB = 64, SB = 256, TB = HB + TW / 32 * SB;
    static constexpr int U = 4;                               // 2304 bytes per decode step
    static constexpr int NG = 1, WD = 128;
    static constexpr bool MINS = false, FP = false;
    static constexpr bool EXACT_BYTES = true;                 // unpack returns the GGUF bytes, not only the values

    static void pack(const uint8_t* b, uint8_t* tile, int r, int sb, const uint8_t* table) { std::memcpy(tile + (sb * 16 + r) * 2, b, 2); put(tile + HB + sb * SB, r, b + 2, table); }
    static void unpack(const uint8_t* tile, uint8_t* b, int r, int sb, const uint8_t* table) { std::memcpy(b, tile + (sb * 16 + r) * 2, 2); get(tile + HB + sb * SB, r, b + 2, table); }
    static constexpr int PR = 32;                             // prepared header: the two scale rows as floats
    XE2_FN static es::simd<uint32_t, PR> prepare(es::simd<uint32_t, HB / 4> head) {
        es::simd<float, 32> s = fp16_to_f32<32>(head.template bit_cast_view<uint16_t>());
        return es::simd<uint32_t, PR>(s.template bit_cast_view<uint32_t>());
    }
    template <int I> XE2_FN static es::simd<float, 16> scale(es::simd<uint32_t, PR>& p) { return es::simd<float, 16>(p.template bit_cast_view<float>().template select<16, 1>(16 * I)); }
    template <int I> XE2_FN static es::simd<uint32_t, WD> weights(es::simd<uint32_t, SB / 4> raw, Regs& g, es::simd<uint32_t, PR>&) { return lookup(raw, g); }
    template <int R, int G> XE2_FN static es::simd<int, 16 * R> dot(es::simd<uint32_t, WD>& w, es::simd<int8_t, 32 * R> a) {
        return dpas<WP::s8, R, WD>(es::simd<int, 16 * R>(kBiasBits), w, a);
    }
};

/// Tile, 16 rows x 256 weights, 2176 bytes, same size as GGUF:
///   bytes 0-31 fp16 d[16];  32-63 H[2][16 rows]: the high 2 bits of the scales, xor 2;  64-127 L[4][16 rows]: the low 4 bits;  then 256 bytes of codes per 32 weights
///   scale s: L row s % 4 / 2 * 2 + s / 4, nibble s % 2;  H row s / 4, bits 2 (s % 4)
struct IQ4_XS : Iq4Lookup {
    static constexpr Act A = Act::Q8_K;
    static constexpr int BW = 256, BB = 136;
    static constexpr int TW = 256, HB = 128, SB = 256, TB = HB + TW / 32 * SB;
    static constexpr int U = 1;                               // 2176 bytes per decode step
    static constexpr int NG = 1, WD = 128;
    static constexpr bool MINS = false, FP = false;
    static constexpr bool EXACT_BYTES = true;                 // unpack returns the GGUF bytes, not only the values

    static constexpr int lrow(int s) { return s % 4 / 2 * 2 + s / 4; }
    static void pack(const uint8_t* b, uint8_t* tile, int r, int, const uint8_t* table) {
        std::memcpy(tile + 2 * r, b, 2);
        for (int s = 0; s < 8; ++s) {
            const unsigned lo = b[4 + s / 2] >> (4 * (s % 2)) & 15u, hi = ((unsigned) (b[2 + s / 4] >> (2 * (s % 4))) & 3u) ^ 2u;
            tile[64 + lrow(s) * 16 + r] |= (uint8_t) (lo << (4 * (s % 2))); tile[32 + s / 4 * 16 + r] |= (uint8_t) (hi << (2 * (s % 4)));
            put(tile + HB + s * SB, r, b + 8 + 16 * s, table);
        }
    }
    static void unpack(const uint8_t* tile, uint8_t* b, int r, int, const uint8_t* table) {
        std::memcpy(b, tile + 2 * r, 2); std::memset(b + 2, 0, 6);
        for (int s = 0; s < 8; ++s) {
            b[4 + s / 2] |= (uint8_t) ((tile[64 + lrow(s) * 16 + r] >> (4 * (s % 2)) & 15) << (4 * (s % 2)));
            b[2 + s / 4] |= (uint8_t) (((tile[32 + s / 4 * 16 + r] >> (2 * (s % 4)) & 3) ^ 2) << (2 * (s % 4)));
            get(tile + HB + s * SB, r, b + 8 + 16 * s, table);
        }
    }
    static constexpr int PR = 48;                             // prepared header: 8 rows of int8 4 (ls - 32), in the order s = 0 4 2 6 1 5 3 7, then d / 4 as floats
    XE2_FN static es::simd<uint32_t, PR> prepare(es::simd<uint32_t, HB / 4> head) {
        es::simd<uint32_t, PR> p;
        es::simd<uint32_t, 8> h = head.template select<8, 1>(8), a = head.template select<8, 1>(16), b = head.template select<8, 1>(24);
        p.template select<8, 1>(0) = ((a << 2) & 0x3C3C3C3Cu) | ((h << 6) & 0xC0C0C0C0u);
        p.template select<8, 1>(8) = ((b << 2) & 0x3C3C3C3Cu) | ((h << 2) & 0xC0C0C0C0u);
        p.template select<8, 1>(16) = ((a >> 2) & 0x3C3C3C3Cu) | ((h << 4) & 0xC0C0C0C0u);
        p.template select<8, 1>(24) = ((b >> 2) & 0x3C3C3C3Cu) | (h & 0xC0C0C0C0u);
        es::simd<float, 16> d = fp16_to_f32<16>(head.template bit_cast_view<uint16_t>().template select<16, 1>(0)) * 0.25f;
        p.template select<16, 1>(32) = d.template bit_cast_view<uint32_t>();
        return p;
    }
    template <int I> XE2_FN static es::simd<float, 16> scale(es::simd<uint32_t, PR>& p) {
        es::simd<float, 16> s = es::simd<int8_t, 16>(p.template bit_cast_view<int8_t>().template select<16, 1>(16 * (I % 2 * 4 + lrow(I))));
        return s * es::simd<float, 16>(p.template bit_cast_view<float>().template select<16, 1>(32));
    }
    template <int I> XE2_FN static es::simd<uint32_t, WD> weights(es::simd<uint32_t, SB / 4> raw, Regs& g, es::simd<uint32_t, PR>&) { return lookup(raw, g); }
    template <int R, int G> XE2_FN static es::simd<int, 16 * R> dot(es::simd<uint32_t, WD>& w, es::simd<int8_t, 32 * R> a) {
        return dpas<WP::s8, R, WD>(es::simd<int, 16 * R>(kBiasBits), w, a);
    }
};

}  // namespace strata::xe2
