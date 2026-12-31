// SPDX-License-Identifier: MIT
// xe2_raw_grid.hpp - what the formats with a grid share when they are read as GGUF rows.
#pragma once
#include "xe2_raw.hpp"
#include "xe2_grid.hpp"

namespace strata::xe2 {

// Blocks of 256 weights start with an fp16 scale.  dw(k) = bytes 2 + 4 k .. of a block, dw(-1) = its fp16 scale
/// four groups of 7 sign bits -> 32 signs, value j at bit j; the 8th sign of a group makes the number of minus signs even
XE2_FN Row parity_signs(Row y) {
    Row x = y ^ (y >> 4); x = x ^ (x >> 2); x = x ^ (x >> 1);
    return y | ((x & 0x01010101u) << 7);
}
XE2_FN Row signs_7x4(Row c) { return parity_signs(Row((c & 0x7Fu) | ((c << 1) & 0x7F00u) | ((c << 2) & 0x7F0000u) | ((c << 3) & 0x7F000000u))); }
/// negates the bytes whose sign bit is set: value j has bit j
XE2_FN es::simd<uint32_t, 128> apply_plain_signs(es::simd<uint32_t, 128> w, Row s) {
    es::simd<uint32_t, 128> r;
    urange<8>([&](auto i) XE2_LAMBDA {
        Row n = (s >> (uint32_t) (4 * i)) & 15u;                         // four bits to four bytes
        Row m = (n | (n << 7) | (n << 14) | (n << 21)) & 0x01010101u, v = w.template select<16, 1>(16 * i);
        r.template select<16, 1>(16 * i) = (v ^ Row((m << 8) - m)) + m;
    });
    return r;
}
template <class Base, int Pd> struct RawGrid : RawFormat<Base, 256, Pd, 0, true> {
    static constexpr int TABLE = Base::TABLE, NG = Base::NG, WD = Base::WD; static constexpr bool LED = true;       // LED: the block starts with a half dword
    using Regs = typename Base::Regs;
    XE2_FN static Regs setup(const uint8_t* table) { return Base::setup(table); }
    static constexpr int part_at(int) { return 0; }
    template <int R, int G> XE2_FN static es::simd<int, 16 * R> dot(es::simd<uint32_t, WD>& w, es::simd<int8_t, 32 * R> a) { return Base::template dot<R, G>(w, a); }
    /// d k (2 v + 1), v = 4-bit scale
    template <class D> XE2_FN static es::simd<float, 16> scale4(D& dw, Row v, float k) { es::simd<float, 16> f = Row(((v & 15u) << 1) + 1u); return f * (half_row(dw(std::integral_constant<int, -1>{})) * k); }
};

}  // namespace strata::xe2
