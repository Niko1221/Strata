// SPDX-License-Identifier: MIT
// xe2_iq2.hpp - IQ2_XXS, IQ2_XS and IQ2_S for the Xe2 core.  Every 8 weights are a grid entry (8 bytes, three different values) with 8 signs;
//   w = d (2 s + 1) / 8 * (+-grid value), one 4-bit scale s per 32 weights (XXS) or per 16 (XS, S).
// Compact tile, 16 rows x 256 weights:                                                             bytes: XXS 1088 (GGUF 1056)   XS 1216 (1184)   S 1344 (1312)
//   fp32 d / 8 [16] | signs, dword[8][16 rows]: sign_at() | XS, S: scale nibbles, byte[8][16 rows] | S: high 2 bits of the indices, byte[8][16 rows]
//   then per 32 weights the low 8 bits of four indices, dword[16 rows].  XXS and XS do not store the last sign of 8; its bit holds a scale bit (XXS) or index bit 8 (XS).
// Wide tile, 16 rows x 256 weights:                                                                bytes: XXS 1664   XS, S 1728
//   fp32 d / 8 [16] | scale nibbles, byte[4 or 8][16 rows] | per 32 weights three bit planes, dword[3][16 rows], bits as sign_at(): value >= middle level, value = high level, sign
#pragma once
#include "xe2_grid.hpp"

namespace strata::xe2 {

/// what a GGUF block says about 32 weights
struct Iq2Sub { unsigned idx[4]; uint32_t signs; unsigned sc[2]; };

struct Iq2XxsBlock {
    static constexpr int BB = 66, IDX = 8, NSC = 1;
    static Iq2Sub get(const uint8_t* b, int s) {
        const uint32_t a = rd32(b + 2 + 8 * s), c = rd32(b + 6 + 8 * s); Iq2Sub u{};
        for (int l = 0; l < 4; ++l) { u.idx[l] = a >> (8 * l) & 255u; u.signs |= with_even(c >> (7 * l) & 127u) << (8 * l); }
        u.sc[0] = c >> 28; return u;
    }
    static void put(uint8_t* b, int s, const Iq2Sub& u) {
        uint32_t a = 0, c = u.sc[0] << 28;
        for (int l = 0; l < 4; ++l) { a |= u.idx[l] << (8 * l); c |= (u.signs >> (8 * l) & 127u) << (7 * l); }
        wr32(b + 2 + 8 * s, a); wr32(b + 6 + 8 * s, c);
    }
};
struct Iq2XsBlock {
    static constexpr int BB = 74, IDX = 9, NSC = 2;
    static Iq2Sub get(const uint8_t* b, int s) {
        Iq2Sub u{};
        for (int l = 0; l < 4; ++l) { const unsigned q = b[2 + 8 * s + 2 * l] | (unsigned) b[3 + 8 * s + 2 * l] << 8; u.idx[l] = q & 511u; u.signs |= with_even(q >> 9) << (8 * l); }
        u.sc[0] = b[66 + s] & 15u; u.sc[1] = b[66 + s] >> 4; return u;
    }
    static void put(uint8_t* b, int s, const Iq2Sub& u) {
        for (int l = 0; l < 4; ++l) { const unsigned q = u.idx[l] | (u.signs >> (8 * l) & 127u) << 9; b[2 + 8 * s + 2 * l] = (uint8_t) q; b[3 + 8 * s + 2 * l] = (uint8_t) (q >> 8); }
        b[66 + s] = (uint8_t) (u.sc[0] | u.sc[1] << 4);
    }
};
struct Iq2SBlock {
    static constexpr int BB = 82, IDX = 10, NSC = 2;
    static Iq2Sub get(const uint8_t* b, int s) {
        Iq2Sub u{};
        for (int l = 0; l < 4; ++l) u.idx[l] = b[2 + 4 * s + l] | (b[66 + s] >> (2 * l) & 3u) << 8;
        u.signs = rd32(b + 34 + 4 * s); u.sc[0] = b[74 + s] & 15u; u.sc[1] = b[74 + s] >> 4; return u;
    }
    static void put(uint8_t* b, int s, const Iq2Sub& u) {
        b[66 + s] = 0;
        for (int l = 0; l < 4; ++l) { b[2 + 4 * s + l] = (uint8_t) u.idx[l]; b[66 + s] |= (uint8_t) ((u.idx[l] >> 8) << (2 * l)); }
        wr32(b + 34 + 4 * s, u.signs); b[74 + s] = (uint8_t) (u.sc[0] | u.sc[1] << 4);
    }
};

template <class B> struct Iq2Base : GridFormat {
    static constexpr int BB = B::BB, NG = B::NSC, WD = NG == 1 ? 128 : 192, ENTRIES = 1 << B::IDX;
    static constexpr int TABLE = 64 + ENTRIES * 8;            // the three levels as bytes, low first, each four times; then the grid
    static void make_table(uint8_t* out, const uint64_t* grid) {
        uint8_t v[3]; std::memset(out, 0, 64); std::memcpy(out + 64, grid, ENTRIES * 8); grid_levels(out + 64, ENTRIES * 8, v, 3);
        for (int i = 0; i < 3; ++i) std::memset(out + 4 * i, v[i], 4);
    }
    template <int R, int G> XE2_FN static es::simd<int, 16 * R> dot(es::simd<uint32_t, WD>& w, es::simd<int8_t, 32 * R> a) { return grid_dot<WD, R, G>(w, a); }
    XE2_FN static es::simd<uint32_t, WD> operand(es::simd<uint32_t, 128> w) { if constexpr (NG == 1) return w; else return in_halves(w); }
};

template <class B> struct Iq2Compact : Iq2Base<B> {
    static constexpr int NG = B::NSC, WD = Iq2Base<B>::WD;
    static constexpr int SG = 64, SC = SG + 512, QH = SC + (NG == 2 ? 128 : 0), HB = QH + (B::IDX == 10 ? 128 : 0), SB = 64, TB = HB + 8 * SB;
    static constexpr unsigned FIT128 = k16x32 | (B::NSC == 1 ? k16x64 : 0u), FIT256 = k16x64 | k16x128 | k32x32 | (B::NSC == 1 ? k32x64 : 0u);

    static void pack(const uint8_t* b, uint8_t* t, int r, int, const uint8_t*) {
        put_unit(t, r, b, 0.125f);
        for (int s = 0; s < 8; ++s) {
            const Iq2Sub u = B::get(b, s); uint32_t x = spread_bits(u.signs);
            for (int l = 0; l < 4; ++l) {
                t[HB + s * SB + r * 4 + l] = (uint8_t) u.idx[l];
                if (B::IDX < 10) x = (x & ~(1u << (25 + 2 * l))) | (B::IDX == 8 ? u.sc[0] >> l & 1u : u.idx[l] >> 8) << (25 + 2 * l);
                else t[QH + s * 16 + r] |= (uint8_t) ((u.idx[l] >> 8) << (2 * l));
            }
            wr32(t + SG + s * 64 + r * 4, x);
            if (NG == 2) for (int g = 0; g < 2; ++g) put_nib(t + SC, r, 2 * s + g, u.sc[g]);
        }
    }
    static void unpack(const uint8_t* t, uint8_t* b, int r, int, const uint8_t*) {
        get_unit(t, r, b, 0.125f);
        for (int s = 0; s < 8; ++s) {
            Iq2Sub u{}; const uint32_t x = rd32(t + SG + s * 64 + r * 4); u.signs = gather_bits(x);
            for (int l = 0; l < 4; ++l) {
                u.idx[l] = t[HB + s * SB + r * 4 + l]; const unsigned e = x >> (25 + 2 * l) & 1u;
                if (B::IDX == 8) u.sc[0] |= e << l; else u.idx[l] |= (B::IDX == 9 ? e : t[QH + s * 16 + r] >> (2 * l) & 3u) << 8;
            }
            if (NG == 2) for (int g = 0; g < 2; ++g) u.sc[g] = get_nib(t + SC, r, 2 * s + g);
            B::put(b, s, u);
        }
    }
    struct Regs { const uint8_t* grid; };
    XE2_FN static Regs setup(const uint8_t* table) { return {table + 64}; }
    static constexpr int PSC = 144, PQH = PSC + (NG == 2 ? 64 : 0), PR = PQH + (B::IDX == 10 ? 32 : 0);    // prepared header: signs, d / 8, bytes 2 s + 1, high index bits
    XE2_FN static es::simd<uint32_t, PR> prepare(es::simd<uint32_t, HB / 4> head) {
        es::simd<uint32_t, PR> p;
        p.template select<128, 1>(0) = head.template select<128, 1>(SG / 4);
        p.template select<16, 1>(128) = head.template select<16, 1>(0);
        if constexpr (NG == 2) p.template select<64, 1>(PSC) = odd_scales<32>(head.template select<32, 1>(SC / 4));
        if constexpr (B::IDX == 10) p.template select<32, 1>(PQH) = head.template select<32, 1>(QH / 4);
        return p;
    }
    template <int I> XE2_FN static es::simd<float, 16> scale(es::simd<uint32_t, PR>& p) {
        es::simd<float, 16> unit = p.template bit_cast_view<float>().template select<16, 1>(128);
        if constexpr (NG == 1) return scale_in_signs(p.template select<16, 1>(16 * I), unit);
        else return odd_scale<32, I>(p.template select<64, 1>(PSC), unit);
    }
    template <int I> XE2_FN static es::simd<uint32_t, WD> weights(es::simd<uint32_t, 16> x, Regs& g, es::simd<uint32_t, PR>& p) {
        es::simd<uint32_t, 16> s = p.template select<16, 1>(16 * I), h;
        if constexpr (B::IDX == 10) h = es::simd<uint8_t, 16>(p.template bit_cast_view<uint8_t>().template select<16, 1>(4 * PQH + 16 * I));
        es::simd<uint32_t, 128> w;
        urange<4>([&](auto l) XE2_LAMBDA {
            es::simd<uint32_t, 16> at = entry_at<l>(x);
            if constexpr (B::IDX == 9) at = at | ((s >> (uint32_t) (14 + 2 * l)) & 0x800u);
            if constexpr (B::IDX == 10) at = at | ((h << (uint32_t) (11 - 2 * l)) & 0x1800u);
            w.template select<32, 1>(32 * l) = ld_lookup<16, 2>(g.grid, at);
        });
        if constexpr (B::IDX < 10) s = complete_signs(s);
        return Iq2Base<B>::operand(apply_signs(w, s));
    }
};

template <class B> struct Iq2Wide : Iq2Base<B> {
    static constexpr int NG = B::NSC, WD = Iq2Base<B>::WD;
    static constexpr int SC = 64, HB = SC + 64 * NG, SB = 192, TB = HB + 8 * SB;
    static constexpr unsigned FIT128 = k16x32 | k16x64, FIT256 = k16x64 | k16x128 | k32x32 | (B::NSC == 1 ? k32x64 : 0u);

    static void pack(const uint8_t* b, uint8_t* t, int r, int, const uint8_t* table) {
        put_unit(t, r, b, 0.125f);
        for (int s = 0; s < 8; ++s) {
            const Iq2Sub u = B::get(b, s); uint32_t mid = 0, high = 0;
            for (int j = 0; j < 32; ++j) { const uint8_t v = table[64 + u.idx[j / 8] * 8 + j % 8]; mid |= (uint32_t) (v >= table[4]) << j; high |= (uint32_t) (v == table[8]) << j; }
            uint8_t* q = t + HB + s * SB + r * 4;
            wr32(q, spread_bits(mid)); wr32(q + 64, spread_bits(high)); wr32(q + 128, spread_bits(u.signs));
            for (int g = 0; g < NG; ++g) put_nib(t + SC, r, NG * s + g, u.sc[g]);
        }
    }
    static void unpack(const uint8_t* t, uint8_t* b, int r, int, const uint8_t* table) {
        get_unit(t, r, b, 0.125f);
        for (int s = 0; s < 8; ++s) {
            const uint8_t* q = t + HB + s * SB + r * 4; const uint32_t mid = gather_bits(rd32(q)), high = gather_bits(rd32(q + 64)); Iq2Sub u{}; uint8_t v[32];
            for (int j = 0; j < 32; ++j) v[j] = table[4 * ((mid >> j & 1u) + (high >> j & 1u))];
            for (int l = 0; l < 4; ++l) u.idx[l] = find_entry(table + 64, Iq2Base<B>::ENTRIES, 8, v + 8 * l);
            u.signs = gather_bits(rd32(q + 128));
            for (int g = 0; g < NG; ++g) u.sc[g] = get_nib(t + SC, r, NG * s + g);
            B::put(b, s, u);
        }
    }
    struct Regs { es::simd<uint32_t, 16> level; };
    XE2_FN static Regs setup(const uint8_t* table) { Regs g; g.level = ld_run<16, false>(table); return g; }
    static constexpr int PR = 16 + 32 * NG;                   // prepared header: d / 8, bytes 2 s + 1
    XE2_FN static es::simd<uint32_t, PR> prepare(es::simd<uint32_t, HB / 4> head) {
        es::simd<uint32_t, PR> p;
        p.template select<16, 1>(0) = head.template select<16, 1>(0);
        p.template select<32 * NG, 1>(16) = odd_scales<16 * NG>(head.template select<16 * NG, 1>(16));
        return p;
    }
    template <int I> XE2_FN static es::simd<float, 16> scale(es::simd<uint32_t, PR>& p) {
        return odd_scale<16 * NG, I>(p.template select<32 * NG, 1>(16), p.template bit_cast_view<float>().template select<16, 1>(0));
    }
    template <int I> XE2_FN static es::simd<uint32_t, WD> weights(es::simd<uint32_t, 48> x, Regs& g, es::simd<uint32_t, PR>&) {
        using V = es::simd<uint32_t, 16>;
        V low((uint32_t) g.level[0]), mid((uint32_t) g.level[1]), high((uint32_t) g.level[2]), a = x.template select<16, 1>(0), b = x.template select<16, 1>(16);
        es::simd<uint32_t, 128> w;
        urange<8>([&](auto i) XE2_LAMBDA {
            V m = ((a >> (uint32_t) i) & 0x01010101u) * 255u, h = ((b >> (uint32_t) i) & 0x01010101u) * 255u;
            V v = (m & mid) | (~m & low);
            w.template select<16, 1>(16 * i) = V((h & high) | (~h & v));
        });
        return Iq2Base<B>::operand(apply_signs(w, x.template select<16, 1>(32)));
    }
};

struct IQ2_XXS : Iq2Compact<Iq2XxsBlock> {};
struct IQ2_XS : Iq2Compact<Iq2XsBlock> {};
struct IQ2_S : Iq2Compact<Iq2SBlock> {};
struct IQ2_XXS_W : Iq2Wide<Iq2XxsBlock> {};
struct IQ2_XS_W : Iq2Wide<Iq2XsBlock> {};
struct IQ2_S_W : Iq2Wide<Iq2SBlock> {};

}  // namespace strata::xe2
