// SPDX-License-Identifier: MIT
// xe2_raw.hpp - the matrix product of xe2_gemm2.hpp on weights exactly as they are in the GGUF file: no packing, no second copy in VRAM.
//
// 16 lanes read 16 rows with gather loads.  A gather returns dword 0 of all rows, then dword 1: the register layout a DPAS operand needs, so rows are transposed by the load.
// What packing does for the other kernels (relabelled codes, sorted sign bits, scales in rows) is done here in registers, which costs integer work and no memory.  For up to
// 32 tokens VRAM is the limit, not the arithmetic, so raw and packed weights run at about the same speed; for large batches packed tiles are faster.
//
// GGUF blocks of most formats are 2 bytes more than a multiple of 4, so a row, or a block, may start in the middle of a dword.  Gathers need dword addresses: they start
// 2 bytes early in such lanes, and the registers are put right afterwards.
//
// Weights: N rows of K / BW * BB bytes one after the other, 4-byte aligned start, less than 4 GB, and 64 readable bytes after the last row.
#pragma once
#include "xe2_gemm2.hpp"

namespace strata::xe2 {

/// what a raw format shares.  LOT weights are loaded together: PD dwords per row at part_at(i) of a block of 256 weights, after HD dwords of header at offset 0.
template <class Base, int Lot, int Pd, int Hd, bool Half> struct RawFormat {
    using Raw = Base;
    static constexpr Act A = Base::A;
    static constexpr int BW = Base::BW, BB = Base::BB, CH = 256 / BW * BB;                                 // CH: bytes of 256 weights of a row
    static constexpr int TW = 256, TB = 16 * CH, HB = 64, SB = 256;                                       // only for the planner's byte counts
    static constexpr int LOT = Lot, PD = Pd, HD = Hd; static constexpr bool HALF = Half;
    static constexpr int NG = 1, TABLE = 0; static constexpr bool MINS = false, FP = false;
    struct Regs {};
    XE2_FN static Regs setup(const uint8_t*) { return {}; }
};
using Row = es::simd<uint32_t, 16>;                                     // one dword, or one number, of each of the 16 rows
/// the dword that starts in the middle of lo and ends in the middle of hi.  Moves of 16-bit halves: written with shifts, this makes the ESIMD compiler of oneAPI crash (funnel shift).
XE2_FN Row middle(Row lo, Row hi) {
    Row r;
    r.template bit_cast_view<uint16_t>().template select<16, 2>(0) = lo.template bit_cast_view<uint16_t>().template select<16, 2>(1);
    r.template bit_cast_view<uint16_t>().template select<16, 2>(1) = hi.template bit_cast_view<uint16_t>().template select<16, 2>(0);
    return r;
}
XE2_FN es::simd<float, 16> half_row(Row bits) { es::simd<uint16_t, 16> h = bits; return fp16_to_f32<16>(h); }

/// two blocks of fp16 + 16 bytes: dword K of the 16 bytes of block S
template <int S, int K, class D> XE2_FN Row block_dword(D& dw) {
    if constexpr (S) return dw(std::integral_constant<int, 5 + K>{});
    else return middle(dw(std::integral_constant<int, K>{}), dw(std::integral_constant<int, K + 1>{}));
}
template <int S, class D> XE2_FN es::simd<float, 16> block_scale(D& dw) {
    if constexpr (S) return half_row(Row(dw(std::integral_constant<int, 4>{}) >> 16)); else return half_row(Row(dw(std::integral_constant<int, 0>{}) & 0xFFFFu));
}

// ---------------------------------------------------------------------------------------------------- the weight source
template <class F, int G> struct RawShape {
    static constexpr int NPC = 256 / F::LOT, SPP = F::LOT / 32;        // parts per block, sub-blocks per part
    static constexpr bool LED = F::HALF && F::BW == 256;                 // blocks start with a half dword, and every second one in the middle of a dword
    static constexpr int GD = F::PD + (F::HALF && !LED ? 1 : 0);         // registers per part: one more, in case a row starts in the middle of a dword
    static constexpr int SEQ = (8 + (F::MINS ? 1 : 0)) * G, ARING = F::MINS ? (G == 1 ? 3 : G == 2 ? 6 : 4) : (F::NG == 2 || LED) && G == 4 ? 2 : 4, FAR = G == 4 ? 4 : 8;
    static constexpr int RING = NPC > 1 ? (F::MINS && G == 4 ? 2 : 4) : 2 * GD + 8 * G + 4 * ARING + F::WD / 16 <= (G == 1 ? 92 : 80) ? 2 : 1;             // parts in registers
    static constexpr int SLOTS = NPC > 1 ? RING : 1;                     // the older of two blocks is moved out of the ring
    static constexpr bool CUT = F::BW < 256;
};
/// VS dwords of 16 rows each: 8 at a time, then the rest
template <int VS> XE2_FN es::simd<uint32_t, 16 * VS> ld_rows(const uint8_t* w, Row at) {
    es::simd<uint32_t, 16 * VS> r;
    constexpr int a = VS / 8 * 8, b = a + (VS - a) / 4 * 4;
    urange<VS / 8>([&](auto i) XE2_LAMBDA { r.template select<128, 1>(128 * i) = ld_lookup<16, 8>(w, Row(at + (uint32_t) (32 * i))); });
    if constexpr (b > a) r.template select<64, 1>(16 * a) = ld_lookup<16, 4>(w, Row(at + (uint32_t) (4 * a)));
    if constexpr (VS > b) r.template select<16 * (VS - b), 1>(16 * b) = ld_lookup<16, VS - b>(w, Row(at + (uint32_t) (4 * b)));
    return r;
}
template <class F, int G> struct Raw2 {
    using X = RawShape<F, G>;
    const uint8_t* w; typename F::Regs regs; int skew;                   // skew: rows are not a multiple of 4 bytes apart
    Row at;                                                              // byte offset of this block in every row
    es::simd<uint32_t, X::SLOTS * X::GD * 16> ring;
    es::simd<uint32_t, F::HD ? F::HD * 16 : 16> head, headn;

    template <int J> XE2_FN void load_part() {
        Row o = at + (uint32_t) (J / X::NPC * F::CH + F::part_at(J % X::NPC));
        if constexpr (F::HALF) o = o & ~3u;
        ring.template select<F::PD * 16, 1>(J % X::SLOTS * X::GD * 16) = ld_rows<F::PD>(w, o);
        if constexpr (X::GD > F::PD) if (skew) ring.template select<16, 1>((J % X::SLOTS * X::GD + F::PD) * 16) = ld_rows<1>(w, Row(o + (uint32_t) (4 * F::PD)));
    }
    XE2_FN void open(const Gemm2Args& a, int panel, int c0, int have) {
        w = a.w; regs = F::setup(a.table);
        const uint32_t rb = (uint32_t) (a.K / F::BW * F::BB), last = (uint32_t) (a.N - 1);
        skew = (int) (rb & 3u);
        Row r; urange<16>([&](auto i) XE2_LAMBDA { const uint32_t n = (uint32_t) (panel * 16 + i); r.template select<1, 1>(i) = n < last ? n : last; });        // past the last row: read that one again
        at = r * rb + (uint32_t) (c0 * F::CH);
        if constexpr (F::HD > 0) head = ld_rows<F::HD>(w, at);
        if constexpr (X::RING > 1) urange<X::RING - 1>([&](auto j) XE2_LAMBDA { if (!X::CUT || j * X::SPP < have) load_part<j>(); });
    }
    XE2_FN void block(bool) {}
    template <int B> XE2_FN void refill(int have, bool more) {
        if constexpr (B % X::SPP == 0) {
            constexpr int p = B / X::SPP, j = p + X::RING - 1;
            if constexpr (X::NPC == 1 && X::RING == 2) {                 // two blocks in registers: the older one moves out
                if constexpr (B == 0) { cur = ring.template select<X::GD * 16, 1>(0); if (more) load_part_into_next(); }
            } else if ((j < X::NPC || more) && (!X::CUT || j * X::SPP < have)) load_part<j>();
            if constexpr (F::HD > 0 && B == 2 * X::SPP) if (more) headn = ld_rows<F::HD>(w, Row(at + (uint32_t) F::CH));
        }
    }
    es::simd<uint32_t, X::NPC == 1 && X::RING == 2 ? X::GD * 16 : 16> cur;
    XE2_FN void load_part_into_next() { at = at + (uint32_t) F::CH; load_part<0>(); at = at - (uint32_t) F::CH; }
    template <int B> XE2_FN es::simd<uint32_t, F::WD> operand(es::simd<float, 16 * F::NG>& s, es::simd<float, 16 * F::NG>& nb) {
        constexpr int base = X::NPC > 1 ? B / X::SPP % X::SLOTS * X::GD * 16 : 0;
        auto raw = [&](auto k) XE2_LAMBDA { if constexpr (X::NPC == 1 && X::RING == 2) return Row(cur.template select<16, 1>(16 * k)); else return Row(ring.template select<16, 1>(base + 16 * k)); };
        es::simd<uint32_t, F::WD> wt;
        if constexpr (X::LED) {
            auto dw = [&](auto k) XE2_LAMBDA {                           // lanes that start in the middle of a dword were read 2 bytes early
                Row lo = raw(std::integral_constant<int, (k < 0 ? 0 : (int) k)>{}), r;
                if constexpr (k < 0) { r = lo & 0xFFFFu; r.merge(Row(lo >> 16), (at & 2u) > 0u); }
                else { Row hi = raw(std::integral_constant<int, k + 1>{}); r = middle(lo, hi); r.merge(hi, (at & 2u) > 0u); }
                return r;
            };
            wt = F::template weights<B>(dw, regs); F::template scales<B>(dw, head, s);
        } else {
            if constexpr (F::HALF && B % X::SPP == 0) if (skew) urange<F::PD>([&](auto k) XE2_LAMBDA {
                Row lo = raw(k), hi = raw(std::integral_constant<int, k + 1>{}); lo.merge(middle(lo, hi), (at & 2u) > 0u);
                if constexpr (X::NPC == 1 && X::RING == 2) cur.template select<16, 1>(16 * k) = lo; else ring.template select<16, 1>(base + 16 * k) = lo;
            });
            wt = F::template weights<B>(raw, regs); F::template scales<B>(raw, head, s);
        }
        nb = s * -kBias;
        return wt;
    }
    XE2_FN void mins(es::simd<float, 16>& dm, es::simd<uint32_t, 32>& m) { if constexpr (F::MINS) F::mins(head, dm, m); }
    XE2_FN void close() { if constexpr (F::HD > 0) head = headn; at = at + (uint32_t) F::CH; }
};
template <class F, int G> struct Source2<F, G, std::void_t<typename F::Raw>> { using Type = Raw2<F, G>; using Shape = RawShape<F, G>; };

}  // namespace strata::xe2
