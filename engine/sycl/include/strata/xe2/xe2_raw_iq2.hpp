// SPDX-License-Identifier: MIT
// xe2_raw_iq2.hpp - IQ2_XXS, IQ2_XS and IQ2_S for xe2_raw.hpp (block layouts: Iq2*Block in xe2_iq2.hpp).
#pragma once
#include "xe2_raw_grid.hpp"
#include "xe2_iq2.hpp"

namespace strata::xe2 {

template <class Blk> struct RawIq2 : RawGrid<Iq2Compact<Blk>, Blk::BB / 4 + 1> {
    using Up = RawGrid<Iq2Compact<Blk>, Blk::BB / 4 + 1>; using Regs = typename Up::Regs; static constexpr int WD = Up::WD, IDX = Blk::IDX, DECODE = 130;
    template <int K> using C = std::integral_constant<int, K>;
    template <int B, class D> XE2_FN static es::simd<uint32_t, WD> weights(D& dw, Regs& g) {
        Row a, b, s, h;
        if constexpr (IDX == 10) { a = dw(C<B>{}); s = dw(C<8 + B>{}); h = dw(C<16 + B / 4>{}) >> (uint32_t) (B % 4 * 8); }     // bytes of indices; signs; two high bits per index
        else { a = dw(C<2 * B>{}); b = dw(C<2 * B + 1>{}); }
        es::simd<uint32_t, 128> w;
        urange<4>([&](auto l) XE2_LAMBDA {
            Row at;
            if constexpr (IDX == 9) { Row x = l < 2 ? a : b; at = l % 2 ? Row((x >> 13) & 0xFF8u) : Row((x << 3) & 0xFF8u); }
            else at = entry_at<l>(a);
            if constexpr (IDX == 10) at = at | ((h << (uint32_t) (11 - 2 * l)) & 0x1800u);
            w.template select<32, 1>(32 * l) = ld_lookup<16, 2>(g.grid, at);
        });
        if constexpr (IDX == 8) s = signs_7x4(b);
        if constexpr (IDX == 9) s = parity_signs(Row(((a >> 9) & 0x7Fu) | ((a >> 17) & 0x7F00u) | ((b << 7) & 0x7F0000u) | ((b >> 1) & 0x7F000000u)));
        return Iq2Base<Blk>::operand(apply_plain_signs(w, s));
    }
    template <int B, class D, class H> XE2_FN static void scales(D& dw, H&, es::simd<float, 16 * Up::NG>& s) {
        if constexpr (IDX == 8) s = Up::scale4(dw, Row(dw(C<2 * B + 1>{}) >> 28), 0.125f);
        else {
            Row v = dw(C<(IDX == 9 ? 16 : 18) + B / 4>{});
            s.template select<16, 1>(0) = Up::scale4(dw, Row(v >> (uint32_t) (B % 4 * 8)), 0.125f); s.template select<16, 1>(16) = Up::scale4(dw, Row(v >> (uint32_t) (B % 4 * 8 + 4)), 0.125f);
        }
    }
};
using RawIQ2_XXS = RawIq2<Iq2XxsBlock>; using RawIQ2_XS = RawIq2<Iq2XsBlock>; using RawIQ2_S = RawIq2<Iq2SBlock>;

}  // namespace strata::xe2
