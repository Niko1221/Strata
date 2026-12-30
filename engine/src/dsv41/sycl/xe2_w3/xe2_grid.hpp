// SPDX-License-Identifier: MIT
// xe2_grid.hpp - shared by the formats whose weights are entries of a grid: IQ2_*, IQ3_*, IQ1_*.  No grid is in these files: the caller passes the one of its own
// GGUF header to make_table and copies the result to the device.
//
// Two tile layouts per format:
//   compact  the GGUF bits in another order.  Grid entries are fetched with gather loads that hit L1 (tables of 1 to 16 KB).  A gather returns dword 0 of all
//            16 rows, then dword 1, which is the register layout a DPAS operand needs, so the bytes are not moved again.
//   wide     (names ending in _W) the grid is resolved when packing: 2 to 4 bits per weight, no table access in the kernel, more VRAM.
#pragma once
#include "xe2_core.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace strata::xe2 {

// ---------------------------------------------------------------------------------------------------- packing helpers (plain C++)
/// fp16 bits <-> float, exact; tiles hold the block scale as fp32 because its row has the space
inline float half_value(unsigned h) {
    const int e = h >> 10 & 31, m = h & 1023; const float v = e ? std::ldexp(1.0f + (float) m / 1024.0f, e - 15) : std::ldexp((float) m, -24);
    return h >> 15 & 1 ? -v : v;
}
inline unsigned half_bits(float f) {
    const unsigned s = std::signbit(f) ? 0x8000u : 0u; if (f == 0.0f) return s;
    int e; const float m = std::frexp(std::fabs(f), &e);
    return s | (e >= -13 ? (unsigned) ((e + 14) << 10) + (unsigned) (m * 2048.0f) - 1024u : (unsigned) std::ldexp(m, e + 24));
}
inline void put_unit(uint8_t* tile, int r, const uint8_t* fp16, float times) { const float f = half_value(fp16[0] | (unsigned) fp16[1] << 8) * times; std::memcpy(tile + 4 * r, &f, 4); }
inline void get_unit(const uint8_t* tile, int r, uint8_t* fp16, float times) { float f; std::memcpy(&f, tile + 4 * r, 4); const unsigned h = half_bits(f / times); fp16[0] = (uint8_t) h; fp16[1] = (uint8_t) (h >> 8); }
/// sign bit of value j (0..31) of a sub-block: bit j / 4 of byte j % 4, so (dword >> i) & 0x01010101 are the four signs of operand register i
constexpr int sign_at(int j) { return j / 4 + 8 * (j % 4); }
inline uint32_t spread_bits(uint32_t v) { uint32_t x = 0; for (int j = 0; j < 32; ++j) x |= (v >> j & 1u) << sign_at(j); return x; }
inline uint32_t gather_bits(uint32_t x) { uint32_t v = 0; for (int j = 0; j < 32; ++j) v |= (x >> sign_at(j) & 1u) << j; return v; }
inline uint32_t rd32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline void wr32(uint8_t* p, uint32_t v) { std::memcpy(p, &v, 4); }
/// The 8th sign of each 8 values is not stored in some formats: it makes the number of minus signs even.  7 bits <-> 8 bits
inline uint32_t with_even(uint32_t s7) { unsigned n = 0; for (int i = 0; i < 7; ++i) n ^= s7 >> i & 1u; return s7 | n << 7; }
/// scale nibble s of a row: byte s / 2, low nibble first
inline void put_nib(uint8_t* rows, int r, int s, unsigned v) { rows[s / 2 * 16 + r] |= (uint8_t) (v << (s % 2 * 4)); }
inline unsigned get_nib(const uint8_t* rows, int r, int s) { return rows[s / 2 * 16 + r] >> (s % 2 * 4) & 15u; }
/// the entry of a grid that holds these bytes
inline unsigned find_entry(const uint8_t* grid, int entries, int bytes, const uint8_t* v) {
    for (int e = 0; e < entries; ++e) if (!std::memcmp(grid + e * bytes, v, bytes)) return (unsigned) e;
    std::fprintf(stderr, "xe2 grid: no such entry\n"); std::abort();
}
/// sorted distinct bytes of a grid; there must be exactly n
inline void grid_levels(const uint8_t* grid, size_t bytes, uint8_t* out, int n) {
    bool seen[256] = {}; int c = 0;
    for (size_t i = 0; i < bytes; ++i) seen[grid[i]] = true;
    for (int v = 0; v < 256; ++v) if (seen[v]) { if (c < n) out[c] = (uint8_t) v; ++c; }
    if (c != n) { std::fprintf(stderr, "xe2 grid: %d different values, this tile holds %d\n", c, n); std::abort(); }
}

// ---------------------------------------------------------------------------------------------------- kernel helpers
struct GridFormat {
    static constexpr Act A = Act::Q8_K;
    static constexpr int BW = 256, TW = 256, U = 1, DECODE = 105;     // DECODE: clocks to look up 16 rows x 32 weights
    static constexpr bool MINS = false, FP = false, WITH_HEAD = true;
    static constexpr bool EXACT_BYTES = true;                 // unpack returns the GGUF bytes, not only the values
};
/// 4 N bytes with two scale nibbles each -> 8 N bytes 2 v + 1; scale s is in row s % 2 * (N / 4) + s / 2
template <int N> XE2_FN es::simd<uint32_t, 2 * N> odd_scales(es::simd<uint32_t, N> x) {
    es::simd<uint32_t, 2 * N> r;
    r.template select<N, 1>(0) = ((x << 1) & 0x1E1E1E1Eu) | 0x01010101u;
    r.template select<N, 1>(N) = ((x >> 3) & 0x1E1E1E1Eu) | 0x01010101u;
    return r;
}
template <int N, int S> XE2_FN es::simd<float, 16> odd_scale(es::simd<uint32_t, 2 * N> rows, es::simd<float, 16> unit) {
    es::simd<float, 16> s = es::simd<int8_t, 16>(rows.template bit_cast_view<int8_t>().template select<16, 1>(16 * (S % 2 * (N / 4) + S / 2)));
    return s * unit;
}
/// The four bits where the unstored signs belong hold something else (4 bits per row, v0 at bit 25, v1 at 27, ...).  This one is a scale: 2 v + 1, times unit
XE2_FN es::simd<float, 16> scale_in_signs(es::simd<uint32_t, 16> s, es::simd<float, 16> unit) {
    es::simd<uint32_t, 16> t = (s >> 25) & 0x55u;
    t = (t | (t >> 1)) & 0x33u;
    t = (t | (t >> 2)) & 0x0Fu;
    es::simd<float, 16> f = t;
    return mul_add<16>(f, unit + unit, unit);
}
/// puts the unstored signs in place: the parity of the 7 others.  Group l has bits 2 l and 2 l + 1 of every byte
XE2_FN es::simd<uint32_t, 16> complete_signs(es::simd<uint32_t, 16> s) {
    es::simd<uint32_t, 16> x = s & 0x55FFFFFFu;
    es::simd<uint32_t, 16> y = x ^ (x >> 16);
    y = y ^ (y >> 8);
    y = y ^ (y >> 1);
    return x | ((y << 25) & 0xAA000000u);
}
/// negates the bytes whose sign bit is set.  No byte is 0, so the + 1 never carries into the next one
XE2_FN es::simd<uint32_t, 128> apply_signs(es::simd<uint32_t, 128> w, es::simd<uint32_t, 16> s) {
    es::simd<uint32_t, 128> r;
    urange<8>([&](auto i) XE2_LAMBDA {
        es::simd<uint32_t, 16> m = (s >> (uint32_t) i) & 0x01010101u;
        es::simd<uint32_t, 16> v = w.template select<16, 1>(16 * i);
        r.template select<16, 1>(16 * i) = (v ^ es::simd<uint32_t, 16>(m * 255u)) + m;
    });
    return r;
}
/// 8-byte entries of four 8-bit indices per row (byte l of x), more index bits in hi[l] already in place -> 8 operand registers
template <int L> XE2_FN es::simd<uint32_t, 16> entry_at(es::simd<uint32_t, 16> x) {
    if constexpr (L == 0) return (x << 3) & 0x7F8u;
    else return (x >> (uint32_t) (8 * L - 3)) & 0x7F8u;
}
/// one scale per 16 values: each half fills half of a DPAS operand, zeros in between (values 0-15, zeros, values 16-31)
XE2_FN es::simd<uint32_t, 192> in_halves(es::simd<uint32_t, 128> w) {
    es::simd<uint32_t, 192> r;
    r.template select<64, 1>(0) = w.template select<64, 1>(0); r.template select<64, 1>(64) = 0u; r.template select<64, 1>(128) = w.template select<64, 1>(64);
    return r;
}
template <int WD, int R, int G> XE2_FN es::simd<int, 16 * R> grid_dot(es::simd<uint32_t, WD>& w, es::simd<int8_t, 32 * R> a) {
    if constexpr (WD == 128) return dpas<WP::s8, R, 128>(es::simd<int, 16 * R>(kBiasBits), w, a);
    else return dpas<WP::s8, R, 128>(es::simd<int, 16 * R>(kBiasBits), w.template select<128, 1>(64 * G), a);
}

}  // namespace strata::xe2
