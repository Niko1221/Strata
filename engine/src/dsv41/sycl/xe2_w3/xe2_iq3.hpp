// SPDX-License-Identifier: MIT
// xe2_iq3.hpp - IQ3_XXS and IQ3_S for the Xe2 core.  Every 4 weights are a grid entry (4 bytes, eight different values), every weight has a sign;
//   w = d (2 s + 1) k * (+-grid value), one 4-bit scale s per 32 weights, k = 1/4 (XXS) or 1 (S).
// Compact tile, 16 rows x 256 weights:                                                             bytes: XXS 1600 (GGUF 1568)   S 1792 (1760)
//   fp32 k d [16] | signs, dword[8][16 rows]: sign_at() | S: scale nibbles, byte[4][16 rows] | S: bit 8 of the eight indices, byte[8][16 rows]
//   then per 32 weights the low 8 bits of eight indices, dword[2][16 rows]: byte l of dword i = index 2 l + i.  XXS does not store the last sign of 8; its bit holds a scale bit.
// Wide tile, 16 rows x 256 weights:                                                                bytes: 2176
//   fp32 k d / t [16] | scale nibbles, byte[4][16 rows] | per 32 weights 4-bit codes of t * (+-value), stored and looked up in registers as in xe2_iq4.hpp.
//   t = 2 (XXS) or 8 (S): t times the value still fits in int8, and then the high nibbles of all 16 numbers differ, which that lookup needs.
#pragma once
#include "xe2_grid.hpp"
#include "xe2_iq4.hpp"

namespace strata::xe2 {

struct Iq3Sub { unsigned idx[8]; uint32_t signs; unsigned sc; };

struct Iq3XxsBlock {
    static constexpr int BB = 98, IDX = 8, TIMES = 2; static constexpr float UNIT = 0.25f;
    static Iq3Sub get(const uint8_t* b, int s) {
        Iq3Sub u{}; const uint32_t c = rd32(b + 66 + 4 * s);
        for (int i = 0; i < 8; ++i) u.idx[i] = b[2 + 8 * s + i];
        for (int l = 0; l < 4; ++l) u.signs |= with_even(c >> (7 * l) & 127u) << (8 * l);
        u.sc = c >> 28; return u;
    }
    static void put(uint8_t* b, int s, const Iq3Sub& u) {
        uint32_t c = u.sc << 28;
        for (int i = 0; i < 8; ++i) b[2 + 8 * s + i] = (uint8_t) u.idx[i];
        for (int l = 0; l < 4; ++l) c |= (u.signs >> (8 * l) & 127u) << (7 * l);
        wr32(b + 66 + 4 * s, c);
    }
};
struct Iq3SBlock {
    static constexpr int BB = 110, IDX = 9, TIMES = 8; static constexpr float UNIT = 1.0f;
    static Iq3Sub get(const uint8_t* b, int s) {
        Iq3Sub u{};
        for (int i = 0; i < 8; ++i) u.idx[i] = b[2 + 8 * s + i] | (b[66 + s] >> i & 1u) << 8;
        u.signs = rd32(b + 74 + 4 * s); u.sc = b[106 + s / 2] >> (s % 2 * 4) & 15u; return u;
    }
    static void put(uint8_t* b, int s, const Iq3Sub& u) {
        b[66 + s] = 0; if (s % 2 == 0) b[106 + s / 2] = 0;
        for (int i = 0; i < 8; ++i) { b[2 + 8 * s + i] = (uint8_t) u.idx[i]; b[66 + s] |= (uint8_t) ((u.idx[i] >> 8) << i); }
        wr32(b + 74 + 4 * s, u.signs); b[106 + s / 2] |= (uint8_t) (u.sc << (s % 2 * 4));
    }
};

template <class B> struct Iq3Base : GridFormat {
    static constexpr int BB = B::BB, NG = 1, WD = 128, ENTRIES = 1 << B::IDX, GRID = Iq4Lookup::TABLE;
    static constexpr int TABLE = GRID + ENTRIES * 4;          // the lookup of the wide tile (its unused bytes 104-111 hold the 8 levels), then the grid
    static void make_table(uint8_t* out, const uint32_t* grid) {
        std::memcpy(out + GRID, grid, ENTRIES * 4);
        uint8_t v[8]; int8_t code[16]; grid_levels(out + GRID, ENTRIES * 4, v, 8);
        if (v[7] * B::TIMES > 127) { std::fprintf(stderr, "xe2 IQ3: a grid value is too large for this tile\n"); std::abort(); }
        for (int i = 0; i < 8; ++i) { code[i] = (int8_t) (B::TIMES * v[i]); code[8 + i] = (int8_t) (-B::TIMES * v[i]); }
        Iq4Lookup::make_table(out, code); std::memcpy(out + 104, v, 8);
    }
    template <int R, int G> XE2_FN static es::simd<int, 16 * R> dot(es::simd<uint32_t, WD>& w, es::simd<int8_t, 32 * R> a) { return grid_dot<WD, R, G>(w, a); }
};

template <class B> struct Iq3Compact : Iq3Base<B> {
    static constexpr int SG = 64, SC = SG + 512, QH = SC + (B::IDX == 9 ? 64 : 0), HB = QH + (B::IDX == 9 ? 128 : 0), SB = 128, TB = HB + 8 * SB;
    static constexpr unsigned FIT128 = k16x32 | k16x64, FIT256 = k16x64 | k16x128 | k32x32;

    static void pack(const uint8_t* b, uint8_t* t, int r, int, const uint8_t*) {
        put_unit(t, r, b, B::UNIT);
        for (int s = 0; s < 8; ++s) {
            const Iq3Sub u = B::get(b, s); uint32_t x = spread_bits(u.signs);
            for (int i = 0; i < 8; ++i) t[HB + s * SB + i % 2 * 64 + r * 4 + i / 2] = (uint8_t) u.idx[i];
            if (B::IDX == 8) for (int l = 0; l < 4; ++l) x = (x & ~(1u << (25 + 2 * l))) | (u.sc >> l & 1u) << (25 + 2 * l);
            else { put_nib(t + SC, r, s, u.sc); for (int i = 0; i < 8; ++i) t[QH + s * 16 + r] |= (uint8_t) ((u.idx[i] >> 8) << i); }
            wr32(t + SG + s * 64 + r * 4, x);
        }
    }
    static void unpack(const uint8_t* t, uint8_t* b, int r, int, const uint8_t*) {
        get_unit(t, r, b, B::UNIT);
        for (int s = 0; s < 8; ++s) {
            Iq3Sub u{}; const uint32_t x = rd32(t + SG + s * 64 + r * 4); u.signs = gather_bits(x);
            for (int i = 0; i < 8; ++i) u.idx[i] = t[HB + s * SB + i % 2 * 64 + r * 4 + i / 2] | (B::IDX == 9 ? (t[QH + s * 16 + r] >> i & 1u) << 8 : 0u);
            if (B::IDX == 8) for (int l = 0; l < 4; ++l) u.sc |= (x >> (25 + 2 * l) & 1u) << l; else u.sc = get_nib(t + SC, r, s);
            B::put(b, s, u);
        }
    }
    struct Regs { const uint8_t* grid; };
    XE2_FN static Regs setup(const uint8_t* table) { return {table + Iq3Base<B>::GRID}; }
    static constexpr int PSC = 144, PQH = PSC + 16, PR = B::IDX == 9 ? PQH + 32 : 144;       // prepared header: signs, k d, scale nibbles, high index bits
    XE2_FN static es::simd<uint32_t, PR> prepare(es::simd<uint32_t, HB / 4> head) {
        es::simd<uint32_t, PR> p;
        p.template select<128, 1>(0) = head.template select<128, 1>(SG / 4);
        p.template select<16, 1>(128) = head.template select<16, 1>(0);
        if constexpr (B::IDX == 9) {
            p.template select<16, 1>(PSC) = head.template select<16, 1>(SC / 4);
            p.template select<32, 1>(PQH) = head.template select<32, 1>(QH / 4);
        }
        return p;
    }
    template <int I> XE2_FN static es::simd<float, 16> scale(es::simd<uint32_t, PR>& p) {
        es::simd<float, 16> unit = p.template bit_cast_view<float>().template select<16, 1>(128);
        if constexpr (B::IDX == 8) return scale_in_signs(p.template select<16, 1>(16 * I), unit);
        else {                                                // nibble v -> 2 v + 1; unpacked for the whole block they would need a register more, which 32 tokens per thread do not have
            es::simd<uint16_t, 16> v = p.template bit_cast_view<uint8_t>().template select<16, 1>(4 * PSC + 16 * (I / 2));
            if constexpr (I % 2) v = ((v >> 3) & (uint16_t) 30) | (uint16_t) 1; else v = ((v << 1) & (uint16_t) 30) | (uint16_t) 1;
            es::simd<float, 16> f = v; return f * unit;
        }
    }
    template <int I> XE2_FN static es::simd<uint32_t, 128> weights(es::simd<uint32_t, 32> x, Regs& g, es::simd<uint32_t, PR>& p) {
        es::simd<uint32_t, 16> s = p.template select<16, 1>(16 * I); es::simd<uint32_t, 32> h;
        if constexpr (B::IDX == 9) {
            es::simd<uint32_t, 16> q = es::simd<uint8_t, 16>(p.template bit_cast_view<uint8_t>().template select<16, 1>(4 * PQH + 16 * I));
            h.template select<16, 1>(0) = q << 10; h.template select<16, 1>(16) = q << 9;
        }
        es::simd<uint32_t, 128> w;
        urange<4>([&](auto l) XE2_LAMBDA {                    // 32 lanes: entries of values 8 l .. 8 l + 3 of all rows, then 8 l + 4 .. 8 l + 7
            es::simd<uint32_t, 32> at;
            if constexpr (l == 0) at = (x << 2) & 0x3FCu; else at = (x >> (uint32_t) (8 * l - 2)) & 0x3FCu;
            if constexpr (B::IDX == 9) at = at | ((h >> (uint32_t) (2 * l)) & 0x400u);
            w.template select<32, 1>(32 * l) = ld_lookup<32, 1>(g.grid, at);
        });
        if constexpr (B::IDX == 8) s = complete_signs(s);
        return apply_signs(w, s);
    }
};

template <class B> struct Iq3Wide : Iq3Base<B>, Iq4Lookup {
    static constexpr int TABLE = Iq3Base<B>::TABLE;
    using Iq3Base<B>::make_table;
    static constexpr int SC = 64, HB = 128, SB = 256, TB = HB + 8 * SB;
    static constexpr bool WITH_HEAD = true;
    static constexpr unsigned FIT128 = k16x32, FIT256 = k16x64 | k16x128 | k32x32 | k32x64 | k64x32;

    static void pack(const uint8_t* b, uint8_t* t, int r, int, const uint8_t* table) {
        put_unit(t, r, b, B::UNIT / B::TIMES);
        for (int s = 0; s < 8; ++s) {
            const Iq3Sub u = B::get(b, s); uint8_t c[16] = {};
            for (int j = 0; j < 32; ++j) {
                const uint8_t v = table[Iq3Base<B>::GRID + u.idx[j / 4] * 4 + j % 4]; unsigned k = 0;
                while (table[104 + k] != v) ++k;
                c[j % 16] |= (uint8_t) ((k | (u.signs >> j & 1u) << 3) << (j < 16 ? 0 : 4));
            }
            put(t + HB + s * SB, r, c, table); put_nib(t + SC, r, s, u.sc);
        }
    }
    static void unpack(const uint8_t* t, uint8_t* b, int r, int, const uint8_t* table) {
        get_unit(t, r, b, B::UNIT / B::TIMES);
        for (int s = 0; s < 8; ++s) {
            uint8_t c[16], v[32]; Iq3Sub u{}; get(t + HB + s * SB, r, c, table);
            for (int j = 0; j < 32; ++j) { const unsigned k = c[j % 16] >> (j < 16 ? 0 : 4) & 15u; v[j] = table[104 + (k & 7u)]; u.signs |= (k >> 3) << j; }
            for (int i = 0; i < 8; ++i) u.idx[i] = find_entry(table + Iq3Base<B>::GRID, Iq3Base<B>::ENTRIES, 4, v + 4 * i);
            u.sc = get_nib(t + SC, r, s); B::put(b, s, u);
        }
    }
    static constexpr int PR = 48;                             // prepared header: k d / t, bytes 2 s + 1
    XE2_FN static es::simd<uint32_t, PR> prepare(es::simd<uint32_t, HB / 4> head) {
        es::simd<uint32_t, PR> p;
        p.template select<16, 1>(0) = head.template select<16, 1>(0);
        p.template select<32, 1>(16) = odd_scales<16>(head.template select<16, 1>(16));
        return p;
    }
    template <int I> XE2_FN static es::simd<float, 16> scale(es::simd<uint32_t, PR>& p) {
        return odd_scale<16, I>(p.template select<32, 1>(16), p.template bit_cast_view<float>().template select<16, 1>(0));
    }
    template <int I> XE2_FN static es::simd<uint32_t, 128> weights(es::simd<uint32_t, 64> x, Regs& g, es::simd<uint32_t, PR>&) { return lookup(x, g); }
};

struct IQ3_XXS : Iq3Compact<Iq3XxsBlock> {};
struct IQ3_S : Iq3Compact<Iq3SBlock> {};
struct IQ3_XXS_W : Iq3Wide<Iq3XxsBlock> {};
struct IQ3_S_W : Iq3Wide<Iq3SBlock> {};

}  // namespace strata::xe2
