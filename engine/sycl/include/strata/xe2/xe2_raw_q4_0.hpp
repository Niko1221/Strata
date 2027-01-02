// SPDX-License-Identifier: MIT
// xe2_raw_q4_0.hpp - Q4_0 for xe2_raw.hpp: 32 weights = fp16 scale + 16 bytes, low nibbles first; w = (n - 8) d.
#pragma once
#include "xe2_raw.hpp"
#include "xe2_q4_0.hpp"

namespace strata::xe2 {

struct RawQ4_0 : RawFormat<Q4_0, 64, 9, 0, true> {
    static constexpr int WD = 128, DECODE = 45;
    static constexpr int part_at(int i) { return 36 * i; }
    /// (n - 8) * 16 as int8: the nibble in the upper half of its byte, top bit flipped
    template <int B, class D> XE2_FN static es::simd<uint32_t, WD> weights(D& dw, Regs&) {
        es::simd<uint32_t, WD> w;
        urange<4>([&](auto k) XE2_LAMBDA {
            Row x = block_dword<B % 2, k>(dw);
            w.template select<16, 1>(16 * k) = ((x << 4) & 0xF0F0F0F0u) ^ 0x80808080u; w.template select<16, 1>(64 + 16 * k) = (x & 0xF0F0F0F0u) ^ 0x80808080u;
        });
        return w;
    }
    template <int B, class D, class H> XE2_FN static void scales(D& dw, H&, es::simd<float, 16>& s) { s = block_scale<B % 2>(dw) * 0.0625f; }
    template <int R, int G> XE2_FN static es::simd<int, 16 * R> dot(es::simd<uint32_t, WD>& w, es::simd<int8_t, 32 * R> a) { return dpas<WP::s8, R, WD>(es::simd<int, 16 * R>(kBiasBits), w, a); }
};

}  // namespace strata::xe2
