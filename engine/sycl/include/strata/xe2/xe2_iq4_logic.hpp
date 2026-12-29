// SPDX-License-Identifier: MIT
// xe2_iq4_logic.hpp - the IQ4 lookup (4-bit code -> int8) as boolean logic on bit planes.  Same tiles as xe2_iq4.hpp, about 80 instead of 200 integer operations
//   per 16 rows x 32 weights, so the matrix units no longer wait for it.
//
// A tile code is the high nibble of the weight, relabelled so that it is free of duplicates (Iq4Lookup::make_table).  The low nibble is a function of the code:
//   4 registers of nibbles -> 4 bit planes of 512 codes each (a 4 x 4 bit transpose), four functions of four planes, transpose back.
// The functions come from Codes::at(i), the codebook in Strata's own header.  It is a constant, so the compiler folds everything but the logic.
#pragma once
#include "xe2_iq4.hpp"

namespace strata::xe2 {

template <class Codes> struct Iq4Planes {
    using V = es::simd<uint32_t, 16>;
    XE2_FN static V mux(V m, V a, V b) { return (m & a) | (~m & b); }
    XE2_FN static V mux(uint32_t m, V a, V b) { return (a & m) | (b & ~m); }
    /// bit j of nibble n of register i <-> bit i of nibble n of register j
    XE2_FN static void transpose(V& a, V& b, V& c, V& d) {
        V a1 = mux(0x33333333u, a, c << 2), c1 = mux(0x33333333u, a >> 2, c), b1 = mux(0x33333333u, b, d << 2), d1 = mux(0x33333333u, b >> 2, d);
        a = mux(0x55555555u, a1, b1 << 1); b = mux(0x55555555u, a1 >> 1, b1); c = mux(0x55555555u, c1, d1 << 1); d = mux(0x55555555u, c1 >> 1, d1);
    }
    struct Label { unsigned free, fix, low[16]; };           // what make_table does, written so that the compiler can evaluate it
    XE2_FN static Label label() {
        Label l{}; unsigned sum = 0, dup = 0, twins = 0;
        urange<16>([&](auto i) XE2_LAMBDA {
            const unsigned h = (unsigned) (uint8_t) Codes::at(i) >> 4; unsigned twin = 0;
            urange<i>([&](auto j) XE2_LAMBDA { twin |= ((unsigned) (uint8_t) Codes::at(j) >> 4) == h ? 1u : 0u; });
            sum += h; dup += twin * h; twins += twin;
        });
        l.free = 120u + dup - sum; l.fix = twins ? l.free ^ dup : 0u;
        urange<16>([&](auto i) XE2_LAMBDA {
            const unsigned h = (unsigned) (uint8_t) Codes::at(i) >> 4; unsigned twin = 0;
            urange<i>([&](auto j) XE2_LAMBDA { twin |= ((unsigned) (uint8_t) Codes::at(j) >> 4) == h ? 1u : 0u; });
            const unsigned c = twin ? 0u : h ^ l.free;
            urange<16>([&](auto k) XE2_LAMBDA { l.low[k] |= c == (unsigned) k ? (unsigned) (uint8_t) Codes::at(i) & 15u : 0u; });
        });
        return l;
    }
    XE2_FN static es::simd<uint32_t, 128> lookup(es::simd<uint32_t, 64> x) {
        const Label l = label();
        V x0 = x.template select<16, 1>(0), x1 = x.template select<16, 1>(16), x2 = x.template select<16, 1>(32), x3 = x.template select<16, 1>(48);
        V p0 = x0, p1 = x1, p2 = x2, p3 = x3;
        transpose(p0, p1, p2, p3);
        auto bit = [&](auto k) XE2_LAMBDA {                   // bit k of the low nibble, for all codes
            auto leaf = [&](auto c) XE2_LAMBDA { return V((l.low[c] >> k & 1u) ? 0xFFFFFFFFu : 0u); };
            auto two = [&](auto c) XE2_LAMBDA { return mux(p0, leaf(std::integral_constant<int, c + 1>{}), leaf(std::integral_constant<int, c>{})); };
            auto four = [&](auto c) XE2_LAMBDA { return mux(p1, two(std::integral_constant<int, c + 2>{}), two(std::integral_constant<int, c>{})); };
            auto eight = [&](auto c) XE2_LAMBDA { return mux(p2, four(std::integral_constant<int, c + 4>{}), four(std::integral_constant<int, c>{})); };
            return mux(p3, eight(std::integral_constant<int, 8>{}), eight(std::integral_constant<int, 0>{}));
        };
        V o0 = bit(std::integral_constant<int, 0>{}), o1 = bit(std::integral_constant<int, 1>{}), o2 = bit(std::integral_constant<int, 2>{}), o3 = bit(std::integral_constant<int, 3>{});
        V zero = ~(p0 | p1 | p2 | p3);                        // code 0 stands for the second value of the shared high nibble
        transpose(o0, o1, o2, o3);
        es::simd<uint32_t, 128> w;
        auto out = [&](auto i, V xi, V lo) XE2_LAMBDA {
            V hi = xi ^ V(l.free * 0x11111111u);
            urange<4>([&](auto k) XE2_LAMBDA {
                const uint32_t m = (l.fix >> k & 1u) * (0x11111111u << k);
                if constexpr (k >= i) hi = hi ^ ((zero << (uint32_t) (k - i)) & m); else hi = hi ^ ((zero >> (uint32_t) (i - k)) & m);
            });
            w.template select<16, 1>(16 * i) = mux(0x0F0F0F0Fu, lo, hi << 4);
            w.template select<16, 1>(64 + 16 * i) = mux(0x0F0F0F0Fu, lo >> 4, hi);
        };
        out(std::integral_constant<int, 0>{}, x0, o0); out(std::integral_constant<int, 1>{}, x1, o1); out(std::integral_constant<int, 2>{}, x2, o2); out(std::integral_constant<int, 3>{}, x3, o3);
        return w;
    }
};
/// IQ4_NL or IQ4_XS with this lookup.  It needs no table at run time
template <class Base, class Codes> struct Iq4Logic : Base {
    static constexpr int DECODE = 113;                        // clocks per 16 rows x 32 weights
    struct Regs {};
    XE2_FN static Regs setup(const uint8_t*) { return {}; }
    template <int I> XE2_FN static es::simd<uint32_t, Base::WD> weights(es::simd<uint32_t, Base::SB / 4> raw, Regs&, es::simd<uint32_t, Base::PR>&) { return Iq4Planes<Codes>::lookup(raw); }
};

}  // namespace strata::xe2