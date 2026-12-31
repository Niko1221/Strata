// SPDX-License-Identifier: MIT
// xe2_raw_iq3.hpp - IQ3_XXS and IQ3_S for xe2_raw.hpp (block layouts: Iq3*Block in xe2_iq3.hpp).
#pragma once
#include "xe2_raw_grid.hpp"
#include "xe2_iq3.hpp"

namespace strata::xe2 {

template <class Blk> struct RawIq3 : RawGrid<Iq3Compact<Blk>, Blk::BB / 4 + 1> {
    using Up = RawGrid<Iq3Compact<Blk>, Blk::BB / 4 + 1>; using Regs = typename Up::Regs; static constexpr int WD = 128, IDX = Blk::IDX, DECODE = 130;
    template <int K> using C = std::integral_constant<int, K>;
    template <int B, class D> XE2_FN static es::simd<uint32_t, WD> weights(D& dw, Regs& g) {
        Row a = dw(C<2 * B>{}), b = dw(C<2 * B + 1>{}), s, h;
        if constexpr (IDX == 9) h = dw(C<16 + B / 4>{}) >> (uint32_t) (B % 4 * 8);
        es::simd<uint32_t, 128> w;
        urange<4>([&](auto l) XE2_LAMBDA {                               // 32 lanes: entries of values 8 l .. 8 l + 3 of all rows, then 8 l + 4 .. 8 l + 7
            es::simd<uint32_t, 32> at;
            urange<2>([&](auto u) XE2_LAMBDA {
                constexpr int i = 2 * l + u; Row x = i < 4 ? a : b, e;
                if constexpr (i % 4 == 0) e = (x << 2) & 0x3FCu; else e = (x >> (uint32_t) (i % 4 * 8 - 2)) & 0x3FCu;
                if constexpr (IDX == 9) e = e | ((h << (uint32_t) (10 - i)) & 0x400u);
                at.template select<16, 1>(16 * u) = e;
            });
            w.template select<32, 1>(32 * l) = ld_lookup<32, 1>(g.grid, at);
        });
        if constexpr (IDX == 8) s = signs_7x4(dw(C<16 + B>{})); else s = dw(C<18 + B>{});
        return apply_plain_signs(w, s);
    }
    template <int B, class D, class H> XE2_FN static void scales(D& dw, H&, es::simd<float, 16>& s) {
        if constexpr (IDX == 8) s = Up::scale4(dw, Row(dw(C<16 + B>{}) >> 28), Blk::UNIT);
        else s = Up::scale4(dw, Row(dw(C<26>{}) >> (uint32_t) (4 * B)), Blk::UNIT);
    }
};
using RawIQ3_XXS = RawIq3<Iq3XxsBlock>; using RawIQ3_S = RawIq3<Iq3SBlock>;

}  // namespace strata::xe2
