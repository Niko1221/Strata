// SPDX-License-Identifier: MIT
// xe2_raw_q1_0.hpp - Q1_0 for xe2_raw.hpp: 128 weights = fp16 scale + 128 sign bits, bit 1 = +d.
#pragma once
#include "xe2_raw.hpp"
#include "xe2_q1_0.hpp"

namespace strata::xe2 {

struct RawQ1_0 : RawFormat<Q1_0, 256, 9, 0, true> {
    static constexpr int WD = 32, DECODE = 45;
    static constexpr int part_at(int) { return 0; }
    XE2_FN static Row spread(Row v) {                                    // bit i -> bit 2 i
        v = (v | (v << 8)) & 0x00FF00FFu; v = (v | (v << 4)) & 0x0F0F0F0Fu; v = (v | (v << 2)) & 0x33333333u; return (v | (v << 1)) & 0x55555555u;
    }
    template <int B, class D> XE2_FN static es::simd<uint32_t, WD> weights(D& dw, Regs&) {
        Row x = ~block_dword<B / 4, B % 4>(dw); es::simd<uint32_t, WD> w;
        w.template select<16, 1>(0) = (spread(Row(x & 0xFFFFu)) << 1) | 0x55555555u; w.template select<16, 1>(16) = (spread(Row(x >> 16)) << 1) | 0x55555555u;
        return w;
    }
    template <int B, class D, class H> XE2_FN static void scales(D& dw, H&, es::simd<float, 16>& s) { s = block_scale<B / 4>(dw); }
    template <int R, int G> XE2_FN static es::simd<int, 16 * R> dot(es::simd<uint32_t, WD>& w, es::simd<int8_t, 32 * R> a) { return dpas<WP::s2, R, WD>(es::simd<int, 16 * R>(kBiasBits), w, a); }
};

}  // namespace strata::xe2
