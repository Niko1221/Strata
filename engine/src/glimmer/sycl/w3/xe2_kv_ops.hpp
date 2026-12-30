// SPDX-License-Identifier: MIT
// xe2_kv_ops.hpp - small register and memory helpers shared by the KV cell formats and by the attention kernel that uses them.
#pragma once
#include "xe2_attn.hpp"

namespace strata::xe2 {

// ---------------------------------------------------------------------------------------------------- device, or host model
#if defined(STRATA_XE2_HOST_MODEL)
/// bits of a where m is 1, bits of b where it is 0
template <int N> XE2_FN es::simd<uint32_t, N> pick_bits(uint32_t m, es::simd<uint32_t, N> a, es::simd<uint32_t, N> b) { return (a & m) | (b & ~m); }
/// (a & m) ^ x
template <int N> XE2_FN es::simd<uint32_t, N> mask_flip(es::simd<uint32_t, N> a, uint32_t m, es::simd<uint32_t, N> x) { return es::simd<uint32_t, N>(a & m) ^ x; }
template <int N> XE2_FN es::simd<uint32_t, N> rotate_right(es::simd<uint32_t, N> a, int n) { es::simd<uint32_t, N> r; for (int i = 0; i < N; ++i) r.v[i] = a.v[i] >> n | a.v[i] << (32 - n); return r; }
template <class T, int N> XE2_FN es::simd<T, N> larger(es::simd<T, N> a, es::simd<T, N> b) { es::simd<T, N> r; for (int i = 0; i < N; ++i) r.v[i] = a.v[i] < b.v[i] ? b.v[i] : a.v[i]; return r; }
template <int N> XE2_FN es::simd<float, N> log2_of(es::simd<float, N> a) { es::simd<float, N> r; for (int i = 0; i < N; ++i) r.v[i] = std::log2(a.v[i]); return r; }
#else
template <int N> XE2_FN es::simd<uint32_t, N> pick_bits(uint32_t m, es::simd<uint32_t, N> a, es::simd<uint32_t, N> b) {
    constexpr es::bfn_t f = (es::bfn_t::x & es::bfn_t::y) | (~es::bfn_t::x & es::bfn_t::z);
    return es::bfn<f>(es::simd<uint32_t, N>(m), a, b);
}
template <int N> XE2_FN es::simd<uint32_t, N> mask_flip(es::simd<uint32_t, N> a, uint32_t m, es::simd<uint32_t, N> x) {
    constexpr es::bfn_t f = (es::bfn_t::x & es::bfn_t::y) ^ es::bfn_t::z;
    return es::bfn<f>(a, es::simd<uint32_t, N>(m), x);
}
template <int N> XE2_FN es::simd<uint32_t, N> rotate_right(es::simd<uint32_t, N> a, int n) { return es::ror<uint32_t>(a, es::simd<uint32_t, N>((uint32_t) n)); }
template <class T, int N> XE2_FN es::simd<T, N> larger(es::simd<T, N> a, es::simd<T, N> b) { return es::max<T>(a, b); }
template <int N> XE2_FN es::simd<float, N> log2_of(es::simd<float, N> a) { return es::log2(a); }
#endif

/// DW dwords that other work-groups may have written: past L1
template <int DW> XE2_FN es::simd<uint32_t, DW> ld_shared_run(const uint8_t* p) {
    es::simd<uint32_t, DW> r; constexpr int a = DW / 64 * 64, b = a + (DW - a) / 32 * 32;
    static_assert((DW - b) % 16 == 0);
    urange<DW / 64>([&](auto i) XE2_LAMBDA { r.template select<64, 1>(64 * i) = ld_shared<uint32_t, 64>(p + 256 * i); });
    if constexpr (b > a) r.template select<32, 1>(a) = ld_shared<uint32_t, 32>(p + a * 4);
    if constexpr (DW > b) r.template select<16, 1>(b) = ld_shared<uint32_t, 16>(p + b * 4);
    return r;
}
template <int DW> XE2_FN void st_run(uint8_t* p, es::simd<uint32_t, DW> v) {
    constexpr int a = DW / 64 * 64, b = a + (DW - a) / 32 * 32;
    static_assert((DW - b) % 16 == 0);
    urange<DW / 64>([&](auto i) XE2_LAMBDA { st<uint32_t, 64>(p + 256 * i, es::simd<uint32_t, 64>(v.template select<64, 1>(64 * i))); });
    if constexpr (b > a) st<uint32_t, 32>(p + a * 4, es::simd<uint32_t, 32>(v.template select<32, 1>(a)));
    if constexpr (DW > b) st<uint32_t, 16>(p + b * 4, es::simd<uint32_t, 16>(v.template select<16, 1>(b)));
}
/// bits of a finite fp32 number -> fp16 bits, nearest even, by integer steps: small numbers become subnormal and not 0
XE2_FN uint32_t bits_to_fp16(uint32_t bits) {
    const uint32_t f = bits & 0x7FFFFFFFu; const int e = (int) (f >> 23) - 112;
    const uint32_t m = (f & 0x7FFFFFu) | 0x800000u, sh = e >= 1 ? 13u : (uint32_t) (14 - e > 25 ? 25 : 14 - e);
    const uint32_t r = (m >> sh) + ((((m >> (sh - 1)) & 1u) != 0u) && (((m & ((1u << (sh - 1)) - 1u)) | ((m >> sh) & 1u)) != 0u) ? 1u : 0u);
    return (bits >> 16 & 0x8000u) | (f == 0u ? 0u : e >= 1 ? ((uint32_t) (e - 1) << 10) + r : r);
}
template <int N> XE2_FN void scale_rows(es::simd<float, 16 * N>& a, es::simd<float, 16> f) {
    urange<N>([&](auto j) XE2_LAMBDA { a.template select<16, 1>(16 * j) = es::simd<float, 16>(a.template select<16, 1>(16 * j)) * f; });
}

}  // namespace strata::xe2
