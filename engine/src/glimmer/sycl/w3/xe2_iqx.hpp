// SPDX-License-Identifier: MIT
// xe2_iqx.hpp - matrix product for IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S that unpacks every weight once per work-group.  Same tiles and same activations as xe2_gemm2.hpp,
// or the rows of the GGUF file as they are.
//
// Why: a vector engine of the B70 starts one instruction at a time.  Matrix, float and integer instructions do not run side by side, so everything around a DPAS adds to its
//   time.  With that rule the instruction counts of xe2_gemm2.hpp explain what the card measured (Q1_0 155, Q4_K 138, IQ2_XS 72, IQ3_XXS 77, IQ3_S 84 TFLOPS) within 9 to 19%;
//   with three pipes in parallel they were off by a factor of 2.  Per 16 rows x 32 weights x 32 tokens an IQ3 kernel spent 64 clocks in DPAS, 64 on adding results up as floats
//   and about 150 on unpacking.  Here
//   - `share` threads with different tokens work on the same weights.  Each unpacks a part of the next block into local memory, then all of them use all of it.  Two blocks are
//     there at a time: the next one is written while this one is read, and one barrier per block keeps them apart.  Every thread has the same work, so nobody waits long;
//   - the codebook lies in local memory too: no 64-bit addresses to compute, and no lookup leaves the core;
//   - IQ2_XS and IQ2_S have a scale for every 16 weights, and xe2_gemm2.hpp fills half of each DPAS operand with zeros for that.  Here the weights are multiplied by their scale
//     while they are unpacked: 12 bits, which go through DPAS as a low and a high byte.  The sums of a block of 256 weights are exact integers, and nothing but DPAS is left
//     inside a block.  (For the other formats two float instructions per result stay the shortest way: the integer mad of Xe2 takes 16-bit factors, and these sums have 18 bits.)
//
// With split = 1 the result has the same bits for every M, share, rows and number of tokens per thread, from tiles and from GGUF rows.  For IQ2_XXS and both IQ3 formats they are
// the bits of xe2_gemm2.hpp with split = 1.
#pragma once
#include "xe2_gemm2.hpp"
#include "xe2_raw_iq2.hpp"
#include "xe2_raw_iq3.hpp"

namespace strata::xe2 {

struct IqxArgs {
    const uint8_t* w;                  // packed_bytes<F>(N, K), 64-byte aligned; or GGUF rows, 4-byte aligned, 64 readable bytes after them
    const uint8_t* act;                // act2_bytes(Act::Q8_K, M, K), 64-byte aligned
    float* y;                          // [M][N]
    int M, N, K;
    int share = 1;                     // threads with different tokens on the same weights
    int rows = 1;                      // panels of 16 rows per work-group
    int split = 1;                     // parts of K, at most one per 256 weights
    const uint8_t* table = nullptr;    // F::TABLE bytes from F::make_table
};

// ---------------------------------------------------------------------------------------------------- small additions to the ESIMD layer
#if defined(STRATA_XE2_HOST_MODEL)
struct Local : Slm {
    template <class H> static Local of(H& h, int bytes) { return {Slm::of(h, bytes)}; }
    /// N entries of VS dwords at byte offsets `at`: dword 0 of all, then dword 1 of all
    template <int N, int VS> es::simd<uint32_t, N * VS> pick(es::simd<uint32_t, N> at) const {
        es::simd<uint32_t, N * VS> r;
        for (int i = 0; i < N; ++i) { check(at.v[i] % 4 ? ~0u : at.v[i] + 4 * VS); for (int k = 0; k < VS; ++k) std::memcpy(r.v + i + N * k, es::tl_group->slm.data() + at.v[i] + 4 * k, 4); }
        return r;
    }
    /// 512 bytes in one message
    es::simd<uint32_t, 128> wide(uint32_t at) const { es::simd<uint32_t, 128> r; for (int i = 0; i < 2; ++i) r.template select<64, 1>(64 * i) = load<uint32_t, 64>(at + 256 * i); return r; }
    void put_wide(uint32_t at, es::simd<uint32_t, 128> v) const { for (int i = 0; i < 2; ++i) store<uint32_t, 64>(at + 256 * i, es::simd<uint32_t, 64>(v.template select<64, 1>(64 * i))); }
};
XE2_FN void pf_rows(const uint8_t* w, Row at) { for (int i = 0; i < 16; ++i) es::check_access(w + (at.v[i] & ~3u), 4, 4, 4); }
/// DW = 64 or 128 dwords in one message, through L1
template <int DW> XE2_FN es::simd<uint32_t, DW> ld_wide(const uint8_t* p) { es::simd<uint32_t, DW> r; for (int i = 0; i < DW / 64; ++i) r.template select<64, 1>(64 * i) = ld_cached<uint32_t, 64, 64>(p + 256 * i); return r; }
template <int DW> XE2_FN void pf_wide(const uint8_t*) {}
#else
struct Local : Slm {
    template <class H> static Local of(H& h, int bytes) { return {Slm::of(h, bytes)}; }
    template <int N, int VS> XE2_FN es::simd<uint32_t, N * VS> pick(es::simd<uint32_t, N> at) const {
        if constexpr (VS == 1) return es::gather<uint32_t, N>(m, at, sx::properties{es::alignment<4>});
        else return es::gather<uint32_t, N * VS, VS>(m, at, sx::properties{es::alignment<4>});
    }
    XE2_FN es::simd<uint32_t, 128> wide(uint32_t at) const {
        es::simd<uint64_t, 64> v = es::block_load<uint64_t, 64>(m, at, sx::properties{es::alignment<16>});
        return es::simd<uint32_t, 128>(v.template bit_cast_view<uint32_t>());
    }
    XE2_FN void put_wide(uint32_t at, es::simd<uint32_t, 128> v) const { es::block_store<uint64_t, 64>(m, at, es::simd<uint64_t, 64>(v.template bit_cast_view<uint64_t>()), sx::properties{es::alignment<16>}); }
};
/// fetches the cache lines at 16 byte offsets into L1
XE2_FN void pf_rows(const uint8_t* w, Row at) {
    constexpr sx::properties h{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>, es::alignment<4>};
    es::prefetch<uint32_t, 16>(reinterpret_cast<const uint32_t*>(w), Row(at & ~3u), h);
}
template <int DW> XE2_FN es::simd<uint32_t, DW> ld_wide(const uint8_t* p) {
    constexpr sx::properties h{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>, es::alignment<64>};
    es::simd<uint64_t, DW / 2> v = es::block_load<uint64_t, DW / 2>(reinterpret_cast<const uint64_t*>(p), h);
    return es::simd<uint32_t, DW>(v.template bit_cast_view<uint32_t>());
}
template <int DW> XE2_FN void pf_wide(const uint8_t* p) {
    constexpr sx::properties h{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>, es::alignment<8>};
    es::prefetch<uint64_t, DW / 2>(reinterpret_cast<const uint64_t*>(p), h);
}
#endif

// ---------------------------------------------------------------------------------------------------- where 16 rows x 256 weights come from
/// packed tiles: block c of a panel
template <class F> struct TileAt {
    static constexpr bool RAW = false;
    const uint8_t* t;
    XE2_FN static TileAt of(const IqxArgs& a, int panel, int c) { return {a.w + (size_t) panel * panel_stride<F>(a.K) + (size_t) c * F::TB}; }
    XE2_FN void next() { t += F::TB; }
    /// part `me` of `share` of the tile
    XE2_FN void fetch(int me, int share) const {
        constexpr int n = (F::TB + 255) / 256;
        int turn = me;
        urange<n>([&](auto i) XE2_LAMBDA { if (turn == 0) { pf<Prefetch::L1, 64>(t + (256 * i + 256 <= F::TB ? 256 * i : F::TB - 256)); turn = share; } --turn; });
    }
    template <int N> XE2_FN es::simd<uint32_t, N> row(int at) const { return ld_cached<uint32_t, N, (N < 16 ? N * 4 : 64)>(t + at); }
    /// 16 bytes, one per row
    XE2_FN Row bytes(int at) const { es::simd<uint32_t, 4> v = row<4>(at); return es::simd<uint8_t, 16>(v.template bit_cast_view<uint8_t>()); }
};
/// GGUF rows.  A block of 256 weights starts with an fp16 scale, so either the scale or the dwords after it start in the middle of a dword
template <class F> struct RowsAt {
    static constexpr bool RAW = true;
    const uint8_t* w; Row at;
    XE2_FN static RowsAt of(const IqxArgs& a, int panel, int c) {
        const uint32_t rb = (uint32_t) (a.K / 256 * F::BB), last = (uint32_t) (a.N - 1); Row r;
        urange<16>([&](auto i) XE2_LAMBDA { const uint32_t n = (uint32_t) (panel * 16 + i); r.template select<1, 1>(i) = n < last ? n : last; });        // past the last row: read that one again
        return {a.w, r * rb + (uint32_t) (c * F::BB)};
    }
    XE2_FN void next() { at = at + (uint32_t) F::BB; }
    XE2_FN void fetch(int me, int share) const {                         // no two of these bytes are 64 or more apart, so every cache line of the block is hit
        int turn = me;
        urange<3>([&](auto i) XE2_LAMBDA { if (turn == 0) { pf_rows(w, Row(at + (uint32_t) (i * (F::BB - 1) / 2))); turn = share; } --turn; });
    }
    /// dwords k .. k + N - 1 after the scale, each for all 16 rows
    template <int N> XE2_FN es::simd<uint32_t, 16 * N> dw(int k) const {
        es::simd<uint32_t, 16 * (N + 1)> v = ld_lookup<16, N + 1>(w, Row((at + (uint32_t) (2 + 4 * k)) & ~3u)); es::simd<uint32_t, 16 * N> r;
        urange<N>([&](auto i) XE2_LAMBDA {
            Row lo = v.template select<16, 1>(16 * i), hi = v.template select<16, 1>(16 * i + 16), x = middle(lo, hi);
            x.merge(lo, (at & 2u) > 0u); r.template select<16, 1>(16 * i) = x;
        });
        return r;
    }
    XE2_FN es::simd<float, 16> half() const { Row v = ld_lookup<16, 1>(w, Row(at & ~3u)), x = v & 0xFFFFu; x.merge(Row(v >> 16), (at & 2u) > 0u); return half_row(x); }
};

// ---------------------------------------------------------------------------------------------------- 16 rows x 32 weights -> int8
/// byte l of every row, times 4 or 8
template <int L, int SH> XE2_FN Row times(Row x) { if constexpr (8 * L < SH) return (x << (uint32_t) (SH - 8 * L)) & (255u << SH); else return (x >> (uint32_t) (8 * L - SH)) & (255u << SH); }
XE2_FN Row odd4(Row v) { return ((v & 15u) << 1) + 1u; }                 // 4-bit scale s -> 2 s + 1

/// IQ3: 8 entries of 4 weights, one scale
template <class B, class F, class From> struct Cut3 {
    using T = Iq3Compact<B>; using At = From;
    static constexpr int PLANES = 1, GRID_AT = Iq3Base<B>::GRID, GRID = Iq3Base<B>::ENTRIES * 4;
    static constexpr double UNPACK = At::RAW ? (B::IDX == 8 ? 1152 : 1523) : B::IDX == 8 ? 733 : 893;       // clocks per block of 16 rows x 256 weights, counted in the compiled code
    XE2_FN static es::simd<float, 16> unit(const At& t) { if constexpr (At::RAW) return t.half() * B::UNIT; else { es::simd<uint32_t, 16> v = t.template row<16>(0); return es::simd<float, 16>(v.template bit_cast_view<float>()); } }
    template <int U> XE2_FN static es::simd<uint32_t, 128> weights(const At& t, const Local& slm, es::simd<uint16_t, 16>& s) {
        Row e[8], sg;                                                    // e: byte offsets of the entries
        if constexpr (At::RAW) {
            es::simd<uint32_t, 32> x = t.template dw<2>(2 * U); Row h;
            if constexpr (B::IDX == 9) h = Row(t.template dw<1>(16 + U / 4)) >> (uint32_t) (U % 4 * 8);
            urange<8>([&](auto i) XE2_LAMBDA { e[i] = times<i % 4, 2>(Row(x.template select<16, 1>(i / 4 * 16))); if constexpr (B::IDX == 9) e[i] = e[i] | ((h << (uint32_t) (10 - i)) & 0x400u); });
            if constexpr (B::IDX == 8) { sg = t.template dw<1>(16 + U); s = es::simd<uint16_t, 16>(odd4(Row(sg >> 28))); sg = signs_7x4(sg); }
            else { sg = t.template dw<1>(18 + U); s = es::simd<uint16_t, 16>(odd4(Row(Row(t.template dw<1>(26)) >> (uint32_t) (4 * U)))); }
        } else {
            es::simd<uint32_t, 32> x = t.template row<32>(T::HB + U * T::SB); Row h; sg = t.template row<16>(T::SG + U * 64);
            if constexpr (B::IDX == 9) h = t.bytes(T::QH + U * 16);
            urange<8>([&](auto i) XE2_LAMBDA { e[i] = times<i / 2, 2>(Row(x.template select<16, 1>(i % 2 * 16))); if constexpr (B::IDX == 9) e[i] = e[i] | ((h << (uint32_t) (10 - i)) & 0x400u); });
            if constexpr (B::IDX == 8) {                                 // the scale is in the bits of the signs that the file does not store
                Row v = (sg >> 25) & 0x55u; v = (v | (v >> 1)) & 0x33u; v = (v | (v >> 2)) & 15u;
                s = es::simd<uint16_t, 16>(odd4(v)); sg = complete_signs(sg);
            } else s = es::simd<uint16_t, 16>(odd4(Row(t.bytes(T::SC + U / 2 * 16) >> (uint32_t) (U % 2 * 4))));
        }
        es::simd<uint32_t, 128> w;
        urange<4>([&](auto l) XE2_LAMBDA {
            es::simd<uint32_t, 32> at; at.template select<16, 1>(0) = e[2 * l]; at.template select<16, 1>(16) = e[2 * l + 1];
            w.template select<32, 1>(32 * l) = slm.template pick<32, 1>(at);
        });
        if constexpr (At::RAW) return apply_plain_signs(w, sg); else return apply_signs(w, sg);
    }
};
/// IQ2: 4 entries of 8 weights, one scale (XXS) or two
template <class B, class F, class From> struct Cut2 {
    using T = Iq2Compact<B>; using At = From;
    static constexpr int PLANES = B::NSC, GRID_AT = 64, GRID = Iq2Base<B>::ENTRIES * 8;
    static constexpr double UNPACK = At::RAW ? (B::IDX == 8 ? 1008 : B::IDX == 9 ? 1575 : 1653) : B::IDX == 8 ? 653 : B::IDX == 9 ? 1197 : 1069;
    XE2_FN static es::simd<float, 16> unit(const At& t) { if constexpr (At::RAW) return t.half() * 0.125f; else { es::simd<uint32_t, 16> v = t.template row<16>(0); return es::simd<float, 16>(v.template bit_cast_view<float>()); } }
    template <int U> XE2_FN static es::simd<uint32_t, 128> weights(const At& t, const Local& slm, es::simd<uint16_t, 16 * B::NSC>& s) {
        Row e[4], sg, v;
        if constexpr (At::RAW) {
            if constexpr (B::IDX == 10) {
                Row x = t.template dw<1>(U), h = Row(t.template dw<1>(16 + U / 4)) >> (uint32_t) (U % 4 * 8); sg = t.template dw<1>(8 + U);
                urange<4>([&](auto l) XE2_LAMBDA { e[l] = times<l, 3>(x) | ((h << (uint32_t) (11 - 2 * l)) & 0x1800u); });
            } else {
                es::simd<uint32_t, 32> x = t.template dw<2>(2 * U); Row a = x.template select<16, 1>(0), b = x.template select<16, 1>(16);
                if constexpr (B::IDX == 8) { urange<4>([&](auto l) XE2_LAMBDA { e[l] = times<l, 3>(a); }); v = b >> 28; sg = signs_7x4(b); }
                else {
                    urange<4>([&](auto l) XE2_LAMBDA { Row y = l < 2 ? a : b; if constexpr (l % 2) e[l] = (y >> 13) & 0xFF8u; else e[l] = (y << 3) & 0xFF8u; });
                    sg = parity_signs(Row(((a >> 9) & 0x7Fu) | ((a >> 17) & 0x7F00u) | ((b << 7) & 0x7F0000u) | ((b >> 1) & 0x7F000000u)));
                }
            }
            if constexpr (B::NSC == 2) v = Row(t.template dw<1>((B::IDX == 9 ? 16 : 18) + U / 4)) >> (uint32_t) (U % 4 * 8);
        } else {
            Row x = t.template row<16>(T::HB + U * T::SB), h; sg = t.template row<16>(T::SG + U * 64);
            if constexpr (B::IDX == 10) h = t.bytes(T::QH + U * 16);
            urange<4>([&](auto l) XE2_LAMBDA {
                e[l] = times<l, 3>(x);
                if constexpr (B::IDX == 9) e[l] = e[l] | ((sg >> (uint32_t) (14 + 2 * l)) & 0x800u);
                if constexpr (B::IDX == 10) e[l] = e[l] | ((h << (uint32_t) (11 - 2 * l)) & 0x1800u);
            });
            if constexpr (B::NSC == 2) v = t.bytes(T::SC + U * 16);
            else { v = (sg >> 25) & 0x55u; v = (v | (v >> 1)) & 0x33u; v = (v | (v >> 2)) & 15u; }
            if constexpr (B::IDX < 10) sg = complete_signs(sg);
        }
        s.template select<16, 1>(0) = es::simd<uint16_t, 16>(odd4(v));
        if constexpr (B::NSC == 2) s.template select<16, 1>(16) = es::simd<uint16_t, 16>(odd4(Row(v >> 4)));
        es::simd<uint32_t, 128> w;
        urange<4>([&](auto l) XE2_LAMBDA { w.template select<32, 1>(32 * l) = slm.template pick<16, 2>(e[l]); });
        if constexpr (At::RAW) return apply_plain_signs(w, sg); else return apply_signs(w, sg);
    }
};
template <class F> struct Cut;
template <> struct Cut<IQ3_XXS> : Cut3<Iq3XxsBlock, IQ3_XXS, TileAt<IQ3_XXS>> {};
template <> struct Cut<IQ3_S> : Cut3<Iq3SBlock, IQ3_S, TileAt<IQ3_S>> {};
template <> struct Cut<IQ2_XXS> : Cut2<Iq2XxsBlock, IQ2_XXS, TileAt<IQ2_XXS>> {};
template <> struct Cut<IQ2_XS> : Cut2<Iq2XsBlock, IQ2_XS, TileAt<IQ2_XS>> {};
template <> struct Cut<IQ2_S> : Cut2<Iq2SBlock, IQ2_S, TileAt<IQ2_S>> {};
template <> struct Cut<RawIQ3_XXS> : Cut3<Iq3XxsBlock, RawIQ3_XXS, RowsAt<RawIQ3_XXS>> {};
template <> struct Cut<RawIQ3_S> : Cut3<Iq3SBlock, RawIQ3_S, RowsAt<RawIQ3_S>> {};
template <> struct Cut<RawIQ2_XXS> : Cut2<Iq2XxsBlock, RawIQ2_XXS, RowsAt<RawIQ2_XXS>> {};
template <> struct Cut<RawIQ2_XS> : Cut2<Iq2XsBlock, RawIQ2_XS, RowsAt<RawIQ2_XS>> {};
template <> struct Cut<RawIQ2_S> : Cut2<Iq2SBlock, RawIQ2_S, RowsAt<RawIQ2_S>> {};

/// int8 weights times the scale of their 16 (values 0-15: s[0..15], 16-31: s[16..31], one per row): 12 bits, as a register set of low bytes (unsigned) and one of high bytes (signed)
XE2_FN void to_planes(es::simd<uint32_t, 128>& w, es::simd<uint16_t, 32> s, es::simd<uint32_t, 128>& lo, es::simd<uint32_t, 128>& hi) {
    urange<2>([&](auto h) XE2_LAMBDA {
        Row s2 = es::simd<uint16_t, 16>(s.template select<16, 1>(16 * h)); s2 = s2 | (s2 << 16);
        es::simd<uint32_t, 32> s4;                                       // each row's scale four times, as 16-bit numbers
        s4.template select<16, 2>(0) = s2; s4.template select<16, 2>(1) = s2;
        urange<8>([&](auto i) XE2_LAMBDA {                               // 32 weights: 8 rows x 4
            constexpr int at = 256 * h + 32 * i;
            es::simd<int16_t, 32> v = es::simd<int8_t, 32>(w.template bit_cast_view<int8_t>().template select<32, 1>(at)), f = s4.template bit_cast_view<int16_t>().template select<32, 1>(i % 2 * 32), p = v * f;
            lo.template bit_cast_view<uint8_t>().template select<32, 1>(at) = p.template bit_cast_view<uint8_t>().template select<32, 2>(0);
            hi.template bit_cast_view<uint8_t>().template select<32, 1>(at) = p.template bit_cast_view<uint8_t>().template select<32, 2>(1);
        });
    });
}

// ---------------------------------------------------------------------------------------------------- local memory
/// One unpacked block of 16 rows x 256 weights: 8 units of 32 weights, then float scales [16 rows]: d k (2 s + 1) for every unit, or d k once if 2 s + 1 is in the weights already
template <class F> struct IqxSlot {
    static constexpr int PLANES = Cut<F>::PLANES, UNIT = 512 * PLANES, SC = 8 * UNIT, BYTES = SC + (PLANES == 1 ? 512 : 64);
};
constexpr int iqx_threads(const IqxArgs& a) { return a.share * a.rows * a.split; }
constexpr int iqx_tiles(int M, int T) { return (M + T - 1) / T; }
template <int T> constexpr int iqx_groups(const IqxArgs& a) { return (gemm2_panels(a.N) + a.rows - 1) / a.rows * ((iqx_tiles(a.M, T) + a.share - 1) / a.share); }
/// bytes for one panel and one part of K.  After the last block the same memory holds the partial sums
template <class F> constexpr int iqx_place(int T, int share, int split) { const int a = 2 * IqxSlot<F>::BYTES, b = split > 1 ? share * T * 64 : 0; return a > b ? a : b; }
/// local memory of a work-group: the codebook, then a place for every panel and part of K
template <class F> constexpr int iqx_slm(int T, int share, int rows, int split) { return Cut<F>::GRID + rows * split * iqx_place<F>(T, share, split); }

// ---------------------------------------------------------------------------------------------------- the kernel
/// this thread's units of a block -> local memory
template <class F> XE2_FN void iqx_unpack(const typename Cut<F>::At& t, const Local& slm, uint32_t slot, int me, int share) {
    using C = Cut<F>; using S = IqxSlot<F>;
    int turn = me;
    es::simd<float, 16> kd; if constexpr (C::PLANES == 1) kd = C::unit(t);
    urange<8>([&](auto u) XE2_LAMBDA {
        if (turn == 0) {
            es::simd<uint16_t, 16 * C::PLANES> s; es::simd<uint32_t, 128> w = C::template weights<u>(t, slm, s);
            if constexpr (C::PLANES == 1) { es::simd<float, 16> f = s; slm.put_wide(slot + (uint32_t) (u * S::UNIT), w); slm.template store<float, 16>(slot + (uint32_t) (S::SC + 64 * u), f * kd); }
            else {
                es::simd<uint32_t, 128> lo, hi; to_planes(w, s, lo, hi); slm.put_wide(slot + (uint32_t) (u * S::UNIT), lo); slm.put_wide(slot + (uint32_t) (u * S::UNIT + 512), hi);
                if constexpr (u == 0) slm.template store<float, 16>(slot + (uint32_t) S::SC, C::unit(t));
            }
            turn = share;
        }
        --turn;
    });
}
/// tokens of one tile and one part of K, block after block
template <class F, int G> struct IqxTile {
    using S = IqxSlot<F>; static constexpr int P = S::PLANES, ABS = act2_block(Act::Q8_K), FAR = 4, PER = G % 2 ? 1 : 2, MSG = G / PER;      // PER: groups of 8 tokens per message
    es::simd<float, 128 * G> acc; es::simd<uint32_t, 64 * G> act;
    const uint8_t *q[MSG], *d[MSG];                                      // where the tokens and their scales are in this block

    template <int N> XE2_FN void load() { urange<MSG>([&](auto i) XE2_LAMBDA { act.template select<64 * PER, 1>(64 * PER * i) = ld_wide<64 * PER>(q[i] + (N / 8 * ABS + N % 8 * 1024)); }); }
    XE2_FN void open(const IqxArgs& a, int t0, int c) {
        const uint32_t st = (uint32_t) act2_stride(Act::Q8_K, a.K), last = (uint32_t) (pad_to(a.M, kTokGroup) / 8 - PER); acc = 0.0f;
        urange<MSG>([&](auto i) XE2_LAMBDA {
            uint32_t n = (uint32_t) (t0 / 8 + i * PER); if (n > last) n = last;                 // no tokens there: read others, the results are thrown away
            const uint8_t* b = a.act + (size_t) c * ABS + n / 4 * st; q[i] = b + n % 4 * 256; d[i] = b + 9216 + n % 4 * 32; });
        load<0>();
    }
    /// all 256 weights of a block, from local memory.  rows: threads that read the same activations and take turns in fetching them
    XE2_FN void block(const Local& slm, uint32_t slot, bool more, int rows, int& turn) {
        es::simd<float, 8 * G> dt;
        urange<MSG>([&](auto i) XE2_LAMBDA { dt.template select<8 * PER, 1>(8 * PER * i) = ld_cached<float, 8 * PER>(d[i]); });
        es::simd<int, P == 2 ? 128 * G : 16> lo, hi; es::simd<uint32_t, 256> w;                  // w: this unit's weights and the next one's, or this unit's two planes
        auto fetch = [&](auto u) XE2_LAMBDA {
            const uint32_t at = slot + (uint32_t) (u * S::UNIT);
            if constexpr (P == 1) w.template select<128, 1>(u % 2 * 128) = slm.wide(at); else { w.template select<128, 1>(0) = slm.wide(at); w.template select<128, 1>(128) = slm.wide(at + 512u); }
        };
        fetch(std::integral_constant<int, 0>{});
        urange<8>([&](auto u) XE2_LAMBDA {
            if constexpr (P == 1 && u < 7) fetch(std::integral_constant<int, u + 1>{});
            if (turn == 0) {
                if (u + FAR < 8 || more) urange<MSG>([&](auto i) XE2_LAMBDA { pf_wide<64 * PER>(q[i] + ((u + FAR) / 8 * ABS + (u + FAR) % 8 * 1024)); });
                turn = rows;
            }
            --turn;
            es::simd<float, 16> s, nb;
            if constexpr (P == 1) { s = slm.template load<float, 16>(slot + (uint32_t) (S::SC + 64 * u)); nb = s * -kBias; }
            urange<G>([&](auto g) XE2_LAMBDA {
                es::simd<int8_t, 256> ao = act.template bit_cast_view<int8_t>().template select<256, 1>(256 * g);
                if constexpr (P == 1) {
                    es::simd<int, 128> r = dpas<WP::s8, 8, 128>(es::simd<int, 128>(kBiasBits), es::simd<uint32_t, 128>(w.template select<128, 1>(u % 2 * 128)), ao);
                    add_scaled<8, 1>(acc, 128 * g, r, s, nb, es::simd<float, 8>(dt.template select<8, 1>(8 * g)));
                } else {
                    es::simd<int, 128> l(0), h(0);
                    if constexpr (u > 0) { l = lo.template select<128, 1>(128 * g); h = hi.template select<128, 1>(128 * g); }
                    lo.template select<128, 1>(128 * g) = dpas<WP::u8, 8, 128>(l, es::simd<uint32_t, 128>(w.template select<128, 1>(0)), ao);
                    hi.template select<128, 1>(128 * g) = dpas<WP::s8, 8, 128>(h, es::simd<uint32_t, 128>(w.template select<128, 1>(128)), ao);
                }
            });
            if (u < 7 || more) load<u + 1>();
            if constexpr (P == 2 && u < 7) fetch(std::integral_constant<int, u + 1>{});
        });
        if constexpr (P == 2) {
            es::simd<float, 16> kd = slm.template load<float, 16>(slot + (uint32_t) S::SC);
            urange<G>([&](auto g) XE2_LAMBDA {
                urange<8>([&](auto r) XE2_LAMBDA {
                    constexpr int at = 128 * g + 16 * r;
                    es::simd<int, 16> n = (es::simd<int, 16>(hi.template select<16, 1>(at)) << 8) + es::simd<int, 16>(lo.template select<16, 1>(at));
                    es::simd<float, 16> f = n, e((float) dt[8 * g + r]);
                    acc.template select<16, 1>(at) = mul_add<16>(f * kd, e, es::simd<float, 16>(acc.template select<16, 1>(at)));
                });
            });
        }
        urange<MSG>([&](auto i) XE2_LAMBDA { q[i] += ABS; d[i] += ABS; });
    }
};
/// thread lid of work-group grp.  Launch iqx_groups<8 G>(a) groups of iqx_threads(a) threads with iqx_slm bytes of local memory
template <class F, int G> XE2_FN void iqx_thread(const IqxArgs& a, int grp, int lid, const Local& slm) {
    using C = Cut<F>; using S = IqxSlot<F>; constexpr int T = 8 * G;
    const int nt = iqx_tiles(a.M, T), tg = (nt + a.share - 1) / a.share, nb = a.K / 256;
    const int me = lid % a.share, part = lid / a.share % a.split, row = lid / a.share / a.split, panel = grp / tg * a.rows + row, tile = grp % tg * a.share + me;
    const int c0 = nb * part / a.split, c1 = nb * (part + 1) / a.split, most = (nb + a.split - 1) / a.split;       // most: blocks of the longest part
    const bool mine = panel < gemm2_panels(a.N), eat = mine && tile < nt;      // a thread without tokens still helps to unpack
    const uint32_t base = (uint32_t) (C::GRID + (row * a.split + part) * iqx_place<F>(T, a.share, a.split));

    // the codebook -> local memory, 256 bytes per thread and turn
    for (int i = lid; i < C::GRID / 256; i += iqx_threads(a)) slm.template store<uint32_t, 64>((uint32_t) (i * 256), ld_cached<uint32_t, 64, 64>(a.table + C::GRID_AT + i * 256));
    IqxTile<F, G> x;
    typename C::At t = C::At::of(a, mine ? panel : 0, c0), far = t; far.next();
    if (mine) { t.fetch(me, a.share); if (c0 + 1 < c1) far.fetch(me, a.share); }
    if (eat) x.open(a, tile * T, c0);
    es::barrier();
    if (mine) iqx_unpack<F>(t, slm, base, me, a.share);
    es::barrier();
    int turn = row;
    for (int i = 0; i < most; ++i) {                                     // block c is read from one half of the place while the next one is written to the other
        const int c = c0 + i;
        if (mine && c < c1) {
            const bool more = c + 1 < c1;
            if (more) {
                t.next(); far.next();
                if (c + 2 < c1) far.fetch(me, a.share);
                iqx_unpack<F>(t, slm, base + (uint32_t) ((i + 1) % 2 * S::BYTES), me, a.share);
            }
            const uint32_t slot = base + (uint32_t) (i % 2 * S::BYTES);
            if (eat) x.block(slm, slot, more, a.rows, turn);
        }
        if (i + 1 < most) es::barrier();
    }
    float* y = a.y + (size_t) (tile * T) * a.N;
    if (a.split == 1) {
        if (eat) urange<T>([&](auto k) XE2_LAMBDA { if (tile * T + k < a.M) store_rows<16>(y + (size_t) k * a.N, x.acc.template select<16, 1>(16 * k), panel * 16, a.N); });
        return;
    }
    // the parts of K leave their sums where the weights were, then each adds up its share of the tokens
    es::barrier();
    const uint32_t mask = (uint32_t) (me * T * 64), from = (uint32_t) (C::GRID + row * a.split * iqx_place<F>(T, a.share, a.split)) + mask, step = (uint32_t) iqx_place<F>(T, a.share, a.split);
    if (eat) urange<T / 4>([&](auto u) XE2_LAMBDA { slm.template store<float, 64>(from + (uint32_t) part * step + u * 256, x.acc.template select<64, 1>(64 * u)); });
    es::barrier();
    if (eat) for (int u = T / 4 * part / a.split; u < T / 4 * (part + 1) / a.split; ++u) {
        es::simd<float, 64> sum = slm.template load<float, 64>(from + (uint32_t) (u * 256));
        for (int p = 1; p < a.split; ++p) sum += slm.template load<float, 64>(from + (uint32_t) p * step + (uint32_t) (u * 256));
        urange<4>([&](auto k) XE2_LAMBDA { const int m = 4 * u + k; if (tile * T + m < a.M) store_rows<16>(y + (size_t) m * a.N, sum.template select<16, 1>(16 * k), panel * 16, a.N); });
    }
}

// ---------------------------------------------------------------------------------------------------- how to cut a matrix for a GPU (plain C++)
struct PlanX { int tokens, share, rows, split; };
/// Picks the cut with the smallest estimated time, for M >= 64.  Below that xe2_gemm2.hpp is faster: there are not enough tokens to share the weights.  cores: Xe cores
/// (max_compute_units / 8).  Takes some microseconds of CPU time, more than a launch: compute it once per shape and keep it.
/// A core's time is the work of its engines or its share of L2, whichever is longer, and part of the waits of one thread; then VRAM for the whole launch.  The constants were fitted to
/// the timing model: over 220 cases its choice is 3% slower than the model's best cut on average, 16% at most.  From the card (2026-12-23): no groups below 16 threads if there are
/// several for the same rows.
template <class F> PlanX plan_iqx(int M, int N, int K, int cores) {
    constexpr int P = Cut<F>::PLANES; const double fixed = P == 1 ? 140 : 110, per8 = (P == 1 ? 16 : 65) + 256, tile = Cut<F>::At::RAW ? 16.0 * F::BB : (double) F::TB;
    const int np = gemm2_panels(N), nb = std::max(1, K / 256); double best = 1e300; PlanX p{8, 1, 1, 1}; cores = std::max(1, cores);
    for (int T : {P == 2 ? 24 : 32, 16, 8}) for (int share : {1, 2, 3, 4, 6, 8}) for (int rows : {1, 2, 3, 4, 6, 8, 12, 16, 32}) for (int split : {1, 2, 4, 8}) {
        const int nt = iqx_tiles(M, T), W = share * rows * split, G = T / 8, slm = iqx_slm<F>(T, share, rows, split);
        if (W > 64 || slm > 128 * 1024 || share > nt || rows > np || split > nb) continue;
        const int tg = (nt + share - 1) / share, blk = (nb + split - 1) / split, per = groups_per_core(W, slm); const long groups = (long) ((np + rows - 1) / rows) * tg, n = (groups + cores - 1) / cores;
        const double eat = fixed + per8 * G, most = Cut<F>::UNPACK * ((8 + share - 1) / share) / 8 + eat, mean = Cut<F>::UNPACK / share + eat * nt / (tg * share), at = (double) std::min((long) per, n);
        const double foot = split * (std::min(at, (double) tg) * share * T * 512.0 + at * rows * tile * 4) / 98304, own = blk * (most + 690 + 260.0 * G) * (1 + 0.02 * std::max(0.0, foot - 1));      // foot: of L1
        const double busy = 0.83 * (double) ((n * W + 7) / 8) * blk * mean, l2 = (double) n * nb * (tile * rows + 2336.0 * G * share) / 48;
        const double core = 5850 + std::max(busy, l2) + 0.1 * std::min(busy, l2) + 0.31 * own * std::max(1.0, (double) n / per) + (split > 1 ? 500 + 32.0 * T * split : 0), vram = 5850 + np * nb * tile / (6.5 * cores);
        const double t = (std::max(core, vram) + 0.15 * std::min(core, vram)) * (tg > 1 && W < kMinGroup ? 2 : 1);
        if (t < best) best = t, p = {T, share, rows, split};
    }
    return p;
}

}  // namespace strata::xe2
