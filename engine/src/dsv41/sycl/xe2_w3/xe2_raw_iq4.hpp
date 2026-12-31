// SPDX-License-Identifier: MIT
// xe2_raw_iq4.hpp - IQ4_NL and IQ4_XS for xe2_raw.hpp.  The codebook comes from the caller's Codes type (Strata's own header) and is folded into logic operations.
#pragma once
#include "xe2_raw.hpp"
#include "xe2_iq4_logic.hpp"

namespace strata::xe2 {

/// 4 registers of 4-bit codebook indices -> 8 registers of int8.  As Iq4Planes (xe2_iq4_logic.hpp), but for indices as they are in the file: all 8 bits of a value are looked up.
template <class Codes> struct RawPlanes {
    using V = Row; using P = Iq4Planes<Codes>;
    template <int I> static constexpr int kI = I;
    XE2_FN static es::simd<uint32_t, 128> lookup(V x0, V x1, V x2, V x3) {
        P::transpose(x0, x1, x2, x3);
        auto bit = [&](auto k) XE2_LAMBDA {                              // bit k of the value, for all 512 indices
            auto leaf = [&](auto c) XE2_LAMBDA { return V(((unsigned) (uint8_t) Codes::at(c) >> k & 1u) ? 0xFFFFFFFFu : 0u); };
            auto two = [&](auto c) XE2_LAMBDA { return P::mux(x0, leaf(std::integral_constant<int, c + 1>{}), leaf(std::integral_constant<int, c>{})); };
            auto four = [&](auto c) XE2_LAMBDA { return P::mux(x1, two(std::integral_constant<int, c + 2>{}), two(std::integral_constant<int, c>{})); };
            auto eight = [&](auto c) XE2_LAMBDA { return P::mux(x2, four(std::integral_constant<int, c + 4>{}), four(std::integral_constant<int, c>{})); };
            return P::mux(x3, eight(std::integral_constant<int, 8>{}), eight(std::integral_constant<int, 0>{}));
        };
        V l0 = bit(std::integral_constant<int, 0>{}), l1 = bit(std::integral_constant<int, 1>{}), l2 = bit(std::integral_constant<int, 2>{}), l3 = bit(std::integral_constant<int, 3>{});
        V h0 = bit(std::integral_constant<int, 4>{}), h1 = bit(std::integral_constant<int, 5>{}), h2 = bit(std::integral_constant<int, 6>{}), h3 = bit(std::integral_constant<int, 7>{});
        P::transpose(l0, l1, l2, l3); P::transpose(h0, h1, h2, h3);
        es::simd<uint32_t, 128> w;
        auto out = [&](auto i, V lo, V hi) XE2_LAMBDA { w.template select<16, 1>(16 * i) = P::mux(0x0F0F0F0Fu, lo, hi << 4); w.template select<16, 1>(64 + 16 * i) = P::mux(0x0F0F0F0Fu, lo >> 4, hi); };
        out(std::integral_constant<int, 0>{}, l0, h0); out(std::integral_constant<int, 1>{}, l1, h1); out(std::integral_constant<int, 2>{}, l2, h2); out(std::integral_constant<int, 3>{}, l3, h3);
        return w;
    }
};
template <class Codes> struct RawIQ4_NL : RawFormat<IQ4_NL, 64, 9, 0, true> {
    using Regs = typename RawFormat<IQ4_NL, 64, 9, 0, true>::Regs;
    static constexpr int WD = 128, DECODE = 150;
    static constexpr int part_at(int i) { return 36 * i; }
    template <int B, class D> XE2_FN static es::simd<uint32_t, WD> weights(D& dw, Regs&) { return RawPlanes<Codes>::lookup(block_dword<B % 2, 0>(dw), block_dword<B % 2, 1>(dw), block_dword<B % 2, 2>(dw), block_dword<B % 2, 3>(dw)); }
    template <int B, class D, class H> XE2_FN static void scales(D& dw, H&, es::simd<float, 16>& s) { s = block_scale<B % 2>(dw); }
    template <int R, int G> XE2_FN static es::simd<int, 16 * R> dot(es::simd<uint32_t, WD>& w, es::simd<int8_t, 32 * R> a) { return dpas<WP::s8, R, WD>(es::simd<int, 16 * R>(kBiasBits), w, a); }
};
template <class Codes> struct RawIQ4_XS : RawFormat<IQ4_XS, 64, 8, 2, false> {
    using Regs = typename RawFormat<IQ4_XS, 64, 8, 2, false>::Regs;
    static constexpr int WD = 128, DECODE = 150;
    static constexpr int part_at(int i) { return 8 + 32 * i; }
    template <int B, class D> XE2_FN static es::simd<uint32_t, WD> weights(D& dw, Regs&) {
        constexpr int k = B % 2 * 4;
        return RawPlanes<Codes>::lookup(dw(std::integral_constant<int, k>{}), dw(std::integral_constant<int, k + 1>{}), dw(std::integral_constant<int, k + 2>{}), dw(std::integral_constant<int, k + 3>{}));
    }
    template <int B, class D> XE2_FN static void scales(D&, es::simd<uint32_t, 32>& h, es::simd<float, 16>& s) {       // d (ls - 32), 6 bits: low 4 in the second dword, high 2 in the first
        Row a = h.template select<16, 1>(0), b = h.template select<16, 1>(16);
        es::simd<int, 16> v = ((b >> (uint32_t) (4 * B)) & 15u) | ((a >> (uint32_t) (12 + 2 * B)) & 0x30u);
        es::simd<float, 16> f = es::simd<int, 16>(v - 32);
        s = f * half_row(Row(a & 0xFFFFu));
    }
    template <int R, int G> XE2_FN static es::simd<int, 16 * R> dot(es::simd<uint32_t, WD>& w, es::simd<int8_t, 32 * R> a) { return dpas<WP::s8, R, WD>(es::simd<int, 16 * R>(kBiasBits), w, a); }
};

}  // namespace strata::xe2
