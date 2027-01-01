// SPDX-License-Identifier: MIT
// xe2_raw_q4_k.hpp - Q4_K for xe2_raw.hpp: 256 weights = fp16 d, fp16 dmin, 12 bytes of 6-bit scales and minimums, 128 bytes of nibbles.
#pragma once
#include "xe2_raw.hpp"
#include "xe2_q4_k.hpp"

namespace strata::xe2 {

/// 256 GGUF bytes per 512 weights: per 64 weights 32 bytes, the low nibbles first, then the high ones
struct RawQ4_K : RawFormat<Q4_K, 64, 8, 4, false> {
    static constexpr int WD = 128, DECODE = 40; static constexpr bool MINS = true;
    static constexpr int part_at(int i) { return 16 + 32 * i; }
    template <int B, class D> XE2_FN static es::simd<uint32_t, WD> weights(D& dw, Regs&) {
        es::simd<uint32_t, WD> w;
        urange<8>([&](auto k) XE2_LAMBDA { Row x = dw(k); if constexpr (B % 2) x = x >> 4; w.template select<16, 1>(16 * k) = x & 0x0F0F0F0Fu; });
        return w;
    }
    template <int B, class D> XE2_FN static void scales(D&, es::simd<uint32_t, 64>& h, es::simd<float, 16>& s) {
        constexpr int i = B % 4; Row v, a = h.template select<16, 1>(16), c = h.template select<16, 1>(48);
        if constexpr (B < 4) v = (a >> (uint32_t) (8 * i)) & 63u;
        else v = ((c >> (uint32_t) (8 * i)) & 15u) | ((a >> (uint32_t) (8 * i + 2)) & 0x30u);
        es::simd<float, 16> f = v; Row lo = h.template select<16, 1>(0);
        s = f * half_row(Row(lo & 0xFFFFu));
    }
    XE2_FN static void mins(es::simd<uint32_t, 64>& h, es::simd<float, 16>& dm, es::simd<uint32_t, 32>& m) {
        Row b = h.template select<16, 1>(32), c = h.template select<16, 1>(48), lo = h.template select<16, 1>(0);
        dm = half_row(Row(lo >> 16));
        m.template select<16, 1>(0) = b & 0x3F3F3F3Fu;
        m.template select<16, 1>(16) = ((c >> 4) & 0x0F0F0F0Fu) | ((b >> 2) & 0x30303030u);
    }
    template <int R, int G> XE2_FN static es::simd<int, 16 * R> dot(es::simd<uint32_t, WD>& w, es::simd<int8_t, 32 * R> a) { return dpas<WP::u8, R, WD>(es::simd<int, 16 * R>(kBiasBits), w, a); }
};

}  // namespace strata::xe2
