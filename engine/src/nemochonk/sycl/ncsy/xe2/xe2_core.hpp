// SPDX-License-Identifier: MIT
// xe2_core.hpp - the part every Xe2 (bmg-g21, bmg-g31) weight format shares: loads, DPAS, activation layouts, decode GEMV, fused MoE, prefill GEMM.
// A format header (xe2_<format>.hpp) only says how a tile is laid out and how its bits become DPAS operands and scales.
//
// Weight tile: 16 rows x F::TW weights = F::HB header bytes (scales), then F::TW / 32 sub-blocks of F::SB bytes.  A row panel is its tiles in K order, so a
//   thread reads one linear stream.  Tiles hold the GGUF bits in another order (each format header has pack and unpack); rows are padded to 64.
//
// One sub-block, 16 rows x 32 weights x R tokens, is one dpas.8xR.  Its accumulator starts at 0x4B400000, the bits of the float 12582912 = 1.5 * 2^23, so the
//   integer result read as a float is exactly 12582912 + dot (|dot| < 2^22).  Then
//       acc += fma(result, s, -12582912 * s) * d            s = weight scale per row, d = activation scale per token
//   costs two multiply-adds per register and no int-to-float conversion.  The inner fma is exact up to one rounding because s has at most 22 significant bits.
// MXFP8 (F::FP) uses the fp16 DPAS instead, two per sub-block, with a float result.
//
// Formats with a minimum per sub-block (Q4_K, Q5_K) need sum_s min[s] * asum[s].  asum = 32 h + l with int8 h, l, so two more DPAS per 256 weights do it.
//
// Activations, values in natural order, K padded to 256:
//   decode, per token:      int8 q[Kp];             Q8_0: float d[Kp / 32]         Q8_K: rec[Kp / 256]       rec = {int8 h[8], int8 l[8], float d, 12 bytes 0}
//   prefill, per 8 tokens:  int8 q[Kp / 32][8][32]; Q8_0: float d[Kp / 32][8]      Q8_K: rec[Kp / 256][8], then float d[Kp / 256][8]
//                           Q8_0F (MXFP8): fp16 q[Kp / 32][2][8][16] instead of int8, the operands of two fp16 DPAS
// Weights are 64-byte aligned, activations 64-byte aligned, y is 4-byte aligned.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>

#if defined(__FAST_MATH__) && !defined(STRATA_XE2_ALLOW_FAST_MATH)
#warning "xe2: built with fast math.  Use -ffp-model=precise; icx on Windows ignores that and wants /fp:precise"
#endif

#if defined(STRATA_XE2_HOST_MODEL)
#include "host_esimd_model.hpp"
#define XE2_FN inline
#define XE2_LAMBDA
#else
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#define XE2_FN inline __attribute__((always_inline)) SYCL_ESIMD_FUNCTION
#define XE2_LAMBDA SYCL_ESIMD_FUNCTION
#endif

namespace strata::xe2 {

enum class Act : int { Q8_0 = 0, Q8_K = 1, Q8_0F = 2 };         // activation type a weight format is multiplied with; Q8_0F: Q8_0, held as fp16 for prefill
enum class Prefetch : int { None = 0, L2 = 1, L1 = 2 };         // where the next weights are prefetched to
enum class WP : int { u2, s2, u4, s4, u8, s8 };                 // precision of the DPAS weight operand

/// Prefill tiles, rows x tokens per hardware thread.  Each format lists the ones that compile without spilling, with 128 and with 256 registers.
enum : unsigned { k16x32 = 1, k16x64 = 2, k16x128 = 4, k32x32 = 8, k32x64 = 16, k64x32 = 32 };

constexpr int kRowPad = 64;                                     // rows of a packed matrix are padded to this
constexpr int kMaxTok = 4;                                      // tokens per decode launch
constexpr float kBias = 12582912.0f;
constexpr int kBiasBits = 0x4B400000;

// ---------------------------------------------------------------------------------------------------- sizes (plain C++)
constexpr int pad_to(int v, int m) { return (v + m - 1) / m * m; }
template <class F> constexpr int tiles(int K) { return (K + F::TW - 1) / F::TW; }
template <class F> constexpr size_t panel_stride(int K) { return (size_t) tiles<F>(K) * F::TB; }                         // 16 rows
template <class F> constexpr size_t packed_bytes(int N, int K) { return (size_t) (pad_to(N, kRowPad) / 16) * panel_stride<F>(K); }
template <class F> constexpr size_t gguf_bytes(int N, int K) { return (size_t) N * (size_t) (K / F::BW) * F::BB; }

constexpr size_t act_tok_stride(Act t, int K) {                 // decode: bytes per token
    const size_t kp = pad_to(K, 256);
    return (kp + (t != Act::Q8_K ? kp / 32 * 4 : kp / 256 * 32) + 63) & ~(size_t) 63;
}
constexpr int grp_sub(Act t) { return t == Act::Q8_0F ? 512 : 256; }                      // prefill: bytes of 8 tokens x 32 values
constexpr size_t act_grp_stride(Act t, int K) {                 // prefill: bytes per 8 tokens
    const size_t kp = pad_to(K, 256);
    return (kp / 32 * grp_sub(t) + (t != Act::Q8_K ? kp / 32 * 32 : kp / 256 * (256 + 32)) + 63) & ~(size_t) 63;
}
constexpr size_t act_grp_bytes(Act t, int M, int K) { return (size_t) ((M + 7) / 8) * act_grp_stride(t, K); }

// ---------------------------------------------------------------------------------------------------- host-side packing (plain C++)
/// GGUF rows -> tiles.  Padding rows and blocks are zero, which every format reads as weight scale 0.  table: F::TABLE bytes from F::make_table, for the formats
/// that have a codebook (the kernels read the same bytes in device memory).
template <class F> void pack_weights(const uint8_t* gguf, uint8_t* out, int N, int K, const uint8_t* table = nullptr) {
    std::memset(out, 0, packed_bytes<F>(N, K));
    const int nb = K / F::BW;
    for (int r = 0; r < N; ++r)
        for (int b = 0; b < nb; ++b) {
            const uint8_t* from = gguf + ((size_t) r * nb + b) * F::BB; uint8_t* to = out + (size_t) (r / 16) * panel_stride<F>(K) + (size_t) (b * F::BW / F::TW) * F::TB;
            if constexpr (F::TABLE > 0) F::pack(from, to, r % 16, b * F::BW % F::TW / 32, table); else F::pack(from, to, r % 16, b * F::BW % F::TW / 32);
        }
}
/// the inverse, for checking that nothing was lost
template <class F> void unpack_weights(const uint8_t* tilesp, uint8_t* gguf, int N, int K, const uint8_t* table = nullptr) {
    const int nb = K / F::BW;
    for (int r = 0; r < N; ++r)
        for (int b = 0; b < nb; ++b) {
            const uint8_t* from = tilesp + (size_t) (r / 16) * panel_stride<F>(K) + (size_t) (b * F::BW / F::TW) * F::TB; uint8_t* to = gguf + ((size_t) r * nb + b) * F::BB;
            if constexpr (F::TABLE > 0) F::unpack(from, to, r % 16, b * F::BW % F::TW / 32, table); else F::unpack(from, to, r % 16, b * F::BW % F::TW / 32);
        }
}
// fields inside a sub-block: value j of row r in a 4-bit or 8-bit DPAS operand
inline void put4(uint8_t* sb, int r, int j, unsigned v) { sb[j / 8 * 64 + r * 4 + j % 8 / 2] |= (uint8_t) (v << (j % 2 * 4)); }
inline unsigned get4(const uint8_t* sb, int r, int j) { return (sb[j / 8 * 64 + r * 4 + j % 8 / 2] >> (j % 2 * 4)) & 15u; }
constexpr int at8(int r, int j) { return j / 4 * 64 + r * 4 + j % 4; }

namespace detail {
inline void put_rec(uint8_t* rec, const int8_t* q, float d) {   // q: 256 values
    for (int s = 0; s < 8; ++s) {
        int sum = 0;
        for (int j = 0; j < 32; ++j) sum += q[s * 32 + j];
        const int h = (sum + 16) >> 5;
        rec[s] = (uint8_t) (int8_t) h; rec[8 + s] = (uint8_t) (int8_t) (sum - 32 * h);
    }
    std::memcpy(rec + 16, &d, 4);
}
}  // namespace detail
/// one token -> decode layout.  q[K]; d[K / 32] (Q8_0) or d[K / 256] (Q8_K)
inline void pack_act_token(Act t, const int8_t* q, const float* d, uint8_t* out, int K) {
    const int kp = pad_to(K, 256);
    std::memset(out, 0, act_tok_stride(t, K)); std::memcpy(out, q, K);
    if (t != Act::Q8_K) std::memcpy(out + kp, d, K / 32 * 4);
    else for (int b = 0; b < K / 256; ++b) detail::put_rec(out + kp + b * 32, q + b * 256, d[b]);
}
/// place of value j in an fp16 group of 8 tokens x 32 values: one DPAS operand of 16 values after the other
constexpr int at_fp16(int k, int j) { return j / 16 * 256 + k * 32 + j % 16 * 2; }
inline uint16_t int8_to_fp16(int q) {
    if (q == 0) return 0;
    const int a = q < 0 ? -q : q; int e = 7;
    while (!(a >> e)) --e;
    return (uint16_t) ((q < 0 ? 0x8000 : 0) | (e + 15) << 10 | ((a << (10 - e)) & 1023));
}
/// token m of a prefill batch -> its place; `out` must have been zeroed
inline void pack_act_group(Act t, const int8_t* q, const float* d, uint8_t* out, int m, int K) {
    const size_t kp = pad_to(K, 256); uint8_t* g = out + (size_t) (m / 8) * act_grp_stride(t, K); const int k = m % 8;
    for (int s = 0; s < K / 32; ++s) {
        if (t != Act::Q8_0F) { std::memcpy(g + s * 256 + k * 32, q + s * 32, 32); continue; }
        for (int j = 0; j < 32; ++j) { const uint16_t h = int8_to_fp16(q[s * 32 + j]); std::memcpy(g + s * 512 + at_fp16(k, j), &h, 2); }
    }
    if (t != Act::Q8_K) { for (int s = 0; s < K / 32; ++s) std::memcpy(g + kp / 32 * grp_sub(t) + s * 32 + k * 4, d + s, 4); return; }
    for (int b = 0; b < K / 256; ++b) {
        detail::put_rec(g + kp * 8 + b * 256 + k * 32, q + b * 256, d[b]);
        std::memcpy(g + kp * 8 + kp + b * 32 + k * 4, d + b, 4);
    }
}

// ---------------------------------------------------------------------------------------------------- the ESIMD layer: device, or host model
#if defined(STRATA_XE2_HOST_MODEL)
namespace es = es_model;
template <class T, int N, int Al> XE2_FN es::simd<T, N> ld_stream(const uint8_t* p) {
    static_assert(sizeof(T) == 4 && Al >= 4, "block loads are dword aligned");
    es::check_access(p, sizeof(T) * N, Al, sizeof(T)); es::simd<T, N> r; std::memcpy((void*) r.v, p, sizeof r.v); return r; }
template <class T, int N, int Al = 4> XE2_FN es::simd<T, N> ld_cached(const uint8_t* p) { return ld_stream<T, N, Al>(p); }
template <class T, int N> XE2_FN void st(uint8_t* p, es::simd<T, N> v) { es::check_access(p, sizeof(T) * N, 4, sizeof(T)); std::memcpy(p, v.v, sizeof v.v); }
template <Prefetch P, int DW> XE2_FN void pf(const uint8_t*) {}
template <WP P, int R, int NW> XE2_FN es::simd<int, 16 * R> dpas(es::simd<int, 16 * R> acc, es::simd<uint32_t, NW> w, es::simd<int8_t, 32 * R> a) {
    return es::dpas_int<P == WP::u2 || P == WP::s2 ? 2 : P == WP::u4 || P == WP::s4 ? 4 : 8, P == WP::s2 || P == WP::s4 || P == WP::s8, R>(acc, w, a);
}
/// N table entries of VS dwords at byte offsets `at`; result: dword 0 of all entries, then dword 1 of all
template <int N, int VS> XE2_FN es::simd<uint32_t, N * VS> ld_lookup(const uint8_t* table, es::simd<uint32_t, N> at) {
    es::simd<uint32_t, N * VS> r;
    for (int i = 0; i < N; ++i) { es::check_access(table + at.v[i], 4 * VS, 4, 4); for (int k = 0; k < VS; ++k) std::memcpy(r.v + i + N * k, table + at.v[i] + 4 * k, 4); }
    return r;
}
template <int N> XE2_FN es::simd<float, N> mul_add(es::simd<float, N> a, es::simd<float, N> b, es::simd<float, N> c) { return es::fma(a, b, c); }
template <int N> XE2_FN int sum_of(es::simd<int, N> v) { return es::hsum(v); }
template <int N> XE2_FN es::simd<uint16_t, N> sub_fp16(es::simd<uint16_t, N> a, es::simd<uint16_t, N> b) { return es::hf_sub(a, b); }
template <int R> XE2_FN es::simd<float, 16 * R> dpas_fp16(es::simd<float, 16 * R> acc, es::simd<uint32_t, 128> w, es::simd<uint16_t, 16 * R> a) { return es::dpas_hf<R>(acc, w, a); }
XE2_FN void st_byte(uint8_t* p, int v) { es::check_access(p, 1, 1, 1); *p = (uint8_t) v; }
#else
namespace es = sycl::ext::intel::esimd;
namespace sx = sycl::ext::oneapi::experimental;

template <class T, int N, int Al> XE2_FN es::simd<T, N> ld_stream(const uint8_t* p) {         // read once: stream through L1, keep in the device cache
    constexpr sx::properties h{es::cache_hint_L1<es::cache_hint::streaming>, es::cache_hint_L2<es::cache_hint::cached>, es::alignment<Al>};
    return es::block_load<T, N>(reinterpret_cast<const T*>(p), h);
}
template <class T, int N, int Al = 4> XE2_FN es::simd<T, N> ld_cached(const uint8_t* p) {     // read by several threads: keep in L1
    constexpr sx::properties h{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>, es::alignment<Al>};
    return es::block_load<T, N>(reinterpret_cast<const T*>(p), h);
}
/// N table entries of VS dwords at byte offsets `at`; result: dword 0 of all entries, then dword 1 of all
template <int N, int VS> XE2_FN es::simd<uint32_t, N * VS> ld_lookup(const uint8_t* table, es::simd<uint32_t, N> at) {
    constexpr sx::properties h{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>, es::alignment<4>};
    if constexpr (VS == 1) return es::gather<uint32_t, N>(reinterpret_cast<const uint32_t*>(table), at, h);
    else return es::gather<uint32_t, N * VS, VS>(reinterpret_cast<const uint32_t*>(table), at, h);
}
template <class T, int N> XE2_FN void st(uint8_t* p, es::simd<T, N> v) {
    constexpr sx::properties h{es::alignment<4>};
    es::block_store<T, N>(reinterpret_cast<T*>(p), v, h);
}
template <Prefetch P, int DW> XE2_FN void pf(const uint8_t* p) {
    if constexpr (P != Prefetch::None) {
        constexpr sx::properties h{es::cache_hint_L1<P == Prefetch::L1 ? es::cache_hint::cached : es::cache_hint::uncached>, es::cache_hint_L2<es::cache_hint::cached>, es::alignment<4>};
        es::prefetch<uint32_t, DW>(reinterpret_cast<const uint32_t*>(p), h);
    }
}
template <WP P, int R, int NW> XE2_FN es::simd<int, 16 * R> dpas(es::simd<int, 16 * R> acc, es::simd<uint32_t, NW> w, es::simd<int8_t, 32 * R> a) {
    using T = es::xmx::dpas_argument_type;
    constexpr T p = P == WP::u2 ? T::u2 : P == WP::s2 ? T::s2 : P == WP::u4 ? T::u4 : P == WP::s4 ? T::s4 : P == WP::u8 ? T::u8 : T::s8;
    return es::xmx::dpas<8, R, int, int, uint32_t, int8_t, p, T::s8>(acc, w, a);
}
/// one rounding: compiles to the ternary mad, which is fused
template <int N> XE2_FN es::simd<float, N> mul_add(es::simd<float, N> a, es::simd<float, N> b, es::simd<float, N> c) {
    return es::simd<float, N>(__builtin_elementwise_fma(a.data(), b.data(), c.data()));
}
template <int N> XE2_FN int sum_of(es::simd<int, N> v) { return es::reduce<int>(v, std::plus<>()); }
/// fp16 numbers are passed around as their bits
template <int N> XE2_FN es::simd<uint16_t, N> sub_fp16(es::simd<uint16_t, N> a, es::simd<uint16_t, N> b) {
    es::simd<sycl::half, N> r = es::simd<sycl::half, N>(a.template bit_cast_view<sycl::half>()) - es::simd<sycl::half, N>(b.template bit_cast_view<sycl::half>());
    return es::simd<uint16_t, N>(r.template bit_cast_view<uint16_t>());
}
/// fp16 DPAS: 16 rows x 16 weights (dword = 2 weights of one row) x R tokens
template <int R> XE2_FN es::simd<float, 16 * R> dpas_fp16(es::simd<float, 16 * R> acc, es::simd<uint32_t, 128> w, es::simd<uint16_t, 16 * R> a) {
    es::simd<sycl::half, 256> wh = w.template bit_cast_view<sycl::half>();
    es::simd<sycl::half, 16 * R> ah = a.template bit_cast_view<sycl::half>();
    return es::xmx::dpas<8, R, float, float, sycl::half, sycl::half>(acc, wh, ah);
}
XE2_FN void st_byte(uint8_t* p, int v) { *p = (uint8_t) v; }
#endif

// compile-time unrolled loop: every register offset below is a constant
template <class F, int... I> XE2_FN void urange_(F&& f, std::integer_sequence<int, I...>) { (f(std::integral_constant<int, I>{}), ...); }
template <int N, class F> XE2_FN void urange(F&& f) { urange_(f, std::make_integer_sequence<int, N>{}); }

/// DW dwords from consecutive addresses: 256-byte messages, then the rest.  Once: streaming hint for data only this thread reads.
template <int DW, bool Once> XE2_FN es::simd<uint32_t, DW> ld_run(const uint8_t* p) {
    es::simd<uint32_t, DW> r;
    auto part = [&](auto at, auto n) XE2_LAMBDA {
        if constexpr (Once) r.template select<n, 1>(at) = ld_stream<uint32_t, n, 64>(p + at * 4);
        else r.template select<n, 1>(at) = ld_cached<uint32_t, n, 64>(p + at * 4);
    };
    urange<DW / 64>([&](auto i) XE2_LAMBDA { part(std::integral_constant<int, 64 * i>{}, std::integral_constant<int, 64>{}); });
    constexpr int a = DW / 64 * 64, b = a + (DW - a) / 32 * 32;
    static_assert((DW - b) % 16 == 0);
    if constexpr (b > a) part(std::integral_constant<int, a>{}, std::integral_constant<int, 32>{});
    if constexpr (DW > b) part(std::integral_constant<int, b>{}, std::integral_constant<int, 16>{});
    return r;
}
template <Prefetch PF, int BYTES> XE2_FN void pf_run(const uint8_t* p) {
    if constexpr (PF != Prefetch::None) urange<(BYTES + 255) / 256>([&](auto i) XE2_LAMBDA { pf<PF, 64>(p + 256 * i); });
}

/// fp16 bits -> float for finite values.  ESIMD kernels flush subnormals by default, which would turn scales below 2^-14 into zero; a subnormal
/// m * 2^-24 is built as (0.5 + m * 2^-24) - 0.5, which never holds a subnormal, so the result does not depend on the float mode.
template <int N> XE2_FN es::simd<float, N> fp16_to_f32(es::simd<uint16_t, N> d16) {
    es::simd<uint32_t, N> h = d16;
    es::simd<uint32_t, N> m = h & 0x7FFFu;
    es::simd<uint32_t, N> sub = m | 0x3F000000u;
    es::simd<float, N> fs = es::simd<float, N>(sub.template bit_cast_view<float>()) - 0.5f;
    es::simd<uint32_t, N> bits = (m << 13) + 0x38000000u;
    bits.merge(es::simd<uint32_t, N>(fs.template bit_cast_view<uint32_t>()), m < 0x400u);
    bits = bits | ((h & 0x8000u) << 16);
    return es::simd<float, N>(bits.template bit_cast_view<float>());
}

/// formats without a codebook derive from this
struct NoTable {
    static constexpr int TABLE = 0;
    static constexpr bool WITH_HEAD = false;                  // weights() needs only the bytes of its sub-block, not the codebook registers and the prepared header
    struct Regs {};
    XE2_FN static Regs setup(const uint8_t*) { return {}; }
};
/// raw bytes of sub-block I -> DPAS operand
template <class F, int I> XE2_FN es::simd<uint32_t, F::WD> expand(es::simd<uint32_t, F::SB / 4> raw, typename F::Regs& g, es::simd<uint32_t, F::PR>& prep) {
    if constexpr (F::WITH_HEAD) return F::template weights<I>(raw, g, prep);
    else return F::weights(raw);
}

// ---------------------------------------------------------------------------------------------------- the arithmetic
/// acc[r] += (bits - 12582912) * s * d[r]      acc: 16 rows per token, tokens Stride registers apart
template <int R, int Stride, int NA> XE2_FN void add_scaled(es::simd<float, NA>& acc, int at, es::simd<int, 16 * R> bits, es::simd<float, 16> s, es::simd<float, 16> nb, es::simd<float, R> d) {
    es::simd<float, 16 * R> f = bits.template bit_cast_view<float>();
    urange<R>([&](auto r) XE2_LAMBDA {
        const float dr = d[r];
        acc.template select<16, 1>(at + 16 * Stride * r) += mul_add<16>(f.template select<16, 1>(16 * r), s, nb) * dr;
    });
}
/// the F::NG scale rows of sub-block Sb, and -12582912 times them.  They are expanded per sub-block: a whole tile of them would not fit in registers.
template <class F, int Sb> XE2_FN void sub_scales(es::simd<uint32_t, F::PR>& prep, es::simd<float, 16 * F::NG>& s, es::simd<float, 16 * F::NG>& nb) {
    urange<F::NG>([&](auto g) XE2_LAMBDA { s.template select<16, 1>(16 * g) = F::template scale<Sb * F::NG + g>(prep); });
    nb = s * -kBias;
}
/// decode: 32 int8 activations of R tokens -> DPAS operand: as they are, or as fp16 for two DPAS of 16 weights each.  1536 + q is exact in fp16, so no conversion is needed.
template <class F> using act_t = std::conditional_t<F::FP, uint16_t, int8_t>;
template <int R> XE2_FN es::simd<uint16_t, 32 * R> to_fp16_operand(es::simd<int8_t, 32 * R> q) {
    es::simd<uint16_t, 32 * R> b;
    urange<2 * R>([&](auto i) XE2_LAMBDA {
        es::simd<int16_t, 16> v = es::simd<int8_t, 16>(q.template select<16, 1>(16 * i));
        b.template select<16, 1>((i % 2 * R + i / 2) * 16) = es::simd<uint16_t, 16>(es::simd<int16_t, 16>(v + (int16_t) 0x6600));
    });
    return sub_fp16<32 * R>(b, es::simd<uint16_t, 32 * R>((uint16_t) 0x6600));
}
template <class F, int R> XE2_FN es::simd<act_t<F>, 32 * R> act_operand(es::simd<int8_t, 32 * R> q) {
    if constexpr (F::FP) return to_fp16_operand<R>(q);
    else return q;
}
/// one sub-block: F::NG scale groups, each one or more chained DPAS
template <class F, int R, int Stride, int NA> XE2_FN void mac_sub(es::simd<float, NA>& acc, int at, es::simd<uint32_t, F::WD>& w, es::simd<float, 16 * F::NG> s, es::simd<float, 16 * F::NG> nb,
                                                                  es::simd<act_t<F>, 32 * R> a, es::simd<float, R> d) {
    if constexpr (F::FP) {
        es::simd<float, 16 * R> y = F::template dot<R, 0>(w, a);
        urange<R>([&](auto r) XE2_LAMBDA {
            const float dr = d[r];
            acc.template select<16, 1>(at + 16 * Stride * r) += y.template select<16, 1>(16 * r) * s * dr;
        });
    } else urange<F::NG>([&](auto g) XE2_LAMBDA {
        add_scaled<R, Stride>(acc, at, F::template dot<R, g>(w, a), s.template select<16, 1>(16 * g), nb.template select<16, 1>(16 * g), d);
    });
}
/// acc[r] -= dm * sum_s m[s] * asum[r][s] * d[r].  m: 8 bytes per row (two registers of dwords); rec: R activation records
template <int R, int Stride, int NA> XE2_FN void mac_min(es::simd<float, NA>& acc, int at, es::simd<uint32_t, 32> m, es::simd<float, 16> dm, es::simd<uint32_t, 8 * R> rec) {
    es::simd<uint32_t, 160> w(0u);
    w.template select<32, 1>(32) = m;                           // depths 2, 3 of the first operand and 0, 1 of the second
    es::simd<int8_t, 32 * R> a = rec.template bit_cast_view<int8_t>();
    es::simd<int, 16 * R> h = dpas<WP::u8, R, 128>(es::simd<int, 16 * R>(kBiasBits >> 5), w.template select<128, 1>(32), a);       // sum m * h
    es::simd<int, 16 * R> y = dpas<WP::u8, R, 128>(es::simd<int, 16 * R>(h << 5), w.template select<128, 1>(0), a);                // 32 * that + sum m * l
    es::simd<float, R> d;
    urange<R>([&](auto r) XE2_LAMBDA { d.template select<1, 1>(r) = rec.template bit_cast_view<float>().template select<1, 1>(8 * r + 4); });
    add_scaled<R, Stride>(acc, at, y, es::simd<float, 16>(dm * -1.0f), es::simd<float, 16>(dm * kBias), d);
}

// ---------------------------------------------------------------------------------------------------- decode: 16 rows x K x R tokens
/// U tiles whose bytes are in c; a[r] = token r's values, x its scale data (decode layout) for these tiles
template <class F, int U, int R> XE2_FN void decode_tiles(es::simd<float, 16 * R>& acc, es::simd<uint32_t, U * F::TB / 4>& c, const es::simd<uint64_t, R> act, int t, int kp, typename F::Regs& regs) {
    constexpr int CW = U * F::TW;
    static_assert(CW == 64 || CW == 128 || CW == 256);
    es::simd<int8_t, CW * R> q;
    es::simd<uint32_t, 8 * R> rec;                              // Q8_K: one record per token; Q8_0: up to 8 scales per token
    urange<R>([&](auto r) XE2_LAMBDA {
        const uint8_t* a = reinterpret_cast<const uint8_t*>((uintptr_t) (uint64_t) act[r]);
        es::simd<uint32_t, CW / 4> qw = ld_cached<uint32_t, CW / 4>(a + (size_t) t * F::TW);
        q.template select<CW, 1>(CW * r) = qw.template bit_cast_view<int8_t>();
        if constexpr (F::A != Act::Q8_K) rec.template select<CW / 32, 1>(8 * r) = ld_cached<uint32_t, CW / 32>(a + kp + (size_t) t * (F::TW / 32 * 4));
        else rec.template select<8, 1>(8 * r) = ld_cached<uint32_t, 8>(a + kp + (size_t) t * 32);
    });
    urange<U>([&](auto u) XE2_LAMBDA {
        constexpr int base = u * F::TB / 4;
        es::simd<uint32_t, F::HB / 4> head = c.template select<F::HB / 4, 1>(base);
        es::simd<uint32_t, F::PR> prep = F::prepare(head);
        urange<F::TW / 32>([&](auto b) XE2_LAMBDA {
            constexpr int sb = u * (F::TW / 32) + b;
            es::simd<uint32_t, F::WD> w = expand<F, b>(es::simd<uint32_t, F::SB / 4>(c.template select<F::SB / 4, 1>(base + F::HB / 4 + b * (F::SB / 4))), regs, prep);
            es::simd<int8_t, 32 * R> a;
            es::simd<float, R> d;
            urange<R>([&](auto r) XE2_LAMBDA {
                a.template select<32, 1>(32 * r) = q.template select<32, 1>(CW * r + 32 * sb);
                d.template select<1, 1>(r) = rec.template bit_cast_view<float>().template select<1, 1>(8 * r + (F::A != Act::Q8_K ? (int) sb : 4));
            });
            es::simd<float, 16 * F::NG> s, nb;
            sub_scales<F, b>(prep, s, nb);
            mac_sub<F, R, 1>(acc, 0, w, s, nb, act_operand<F, R>(a), d);
        });
        if constexpr (F::MINS) {
            es::simd<float, 16> dm; es::simd<uint32_t, 32> m;
            F::mins(head, dm, m);
            mac_min<R, 1>(acc, 0, m, dm, rec);
        }
    });
}

/// rows r0 .. r0+15, tiles of part `part` of `parts`
template <class F, int R, Prefetch PF> XE2_FN es::simd<float, 16 * R> gemv16(const uint8_t* w, int K, int r0, const es::simd<uint64_t, R> act, const uint8_t* table, int part = 0, int parts = 1) {
    const int nt = tiles<F>(K), kp = pad_to(K, 256), steps = (nt + F::U - 1) / F::U;
    int t = steps * part / parts * F::U;
    const int e = steps * (part + 1) / parts * F::U, end = e < nt ? e : nt;
    const uint8_t* p = w + (size_t) (r0 / 16) * panel_stride<F>(K) + (size_t) t * F::TB;
    es::simd<float, 16 * R> acc(0.0f);
    typename F::Regs regs = F::setup(table);
    for (; t + F::U <= end; t += F::U, p += F::U * F::TB) {
        if constexpr (PF != Prefetch::None)
            if (t + 2 * F::U <= end) pf_run<PF, F::U * F::TB>(p + F::U * F::TB);
        es::simd<uint32_t, F::U * F::TB / 4> c = ld_run<F::U * F::TB / 4, true>(p);
        decode_tiles<F, F::U, R>(acc, c, act, t, kp, regs);
    }
    if constexpr (F::U > 1)
        for (; t < end; ++t, p += F::TB) {
            es::simd<uint32_t, F::TB / 4> c = ld_run<F::TB / 4, true>(p);
            decode_tiles<F, 1, R>(acc, c, act, t, kp, regs);
        }
    return acc;
}

/// y[r0 .. r0+W) of one token, cut at N
template <int W> XE2_FN void store_rows(float* y, es::simd<float, W> v, int r0, int N) {
    if (r0 + W <= N) {
        st<float, W>(reinterpret_cast<uint8_t*>(y + r0), v);
    } else {
        for (int i = 0; i < N - r0; ++i) st<float, 1>(reinterpret_cast<uint8_t*>(y + r0 + i), es::simd<float, 1>(v.template select<1, 1>(i)));
    }
}

struct GemvArgs {
    const uint8_t* w;      // packed_bytes<F>(N, K)
    const uint8_t* act;    // R tokens in decode layout, act_tok_stride apart
    float* y;              // [R][N]
    int N, K;
    const uint8_t* table = nullptr;    // F::TABLE bytes, for the formats that have a codebook; the same in every *Args below
};
template <Act T, int R> XE2_FN es::simd<uint64_t, R> token_ptrs(const uint8_t* act, int K) {
    es::simd<uint64_t, R> p;
    urange<R>([&](auto r) XE2_LAMBDA { p.template select<1, 1>(r) = (uint64_t) (uintptr_t) (act + r * act_tok_stride(T, K)); });
    return p;
}
/// one hardware thread: rows 16g .. 16g+15.  Launch (N + 15) / 16 of them.
template <class F, int R, Prefetch PF> XE2_FN void gemv_thread(const GemvArgs& a, int g) {
    es::simd<float, 16 * R> y = gemv16<F, R, PF>(a.w, a.K, 16 * g, token_ptrs<F::A, R>(a.act, a.K), a.table);
    urange<R>([&](auto r) XE2_LAMBDA { store_rows<16>(a.y + (size_t) r * a.N, y.template select<16, 1>(16 * r), 16 * g, a.N); });
}
/// The same 16 rows shared by a work-group of S threads, each taking 1/S of K: S times more threads for one matrix.  The partial sums meet once in SLM at
/// the end; no SLM and no barrier inside the K loop.  The kernel must call slm_init<split_slm<R, S>>() first.
template <int R, int S> constexpr int split_slm = S * R * 64;
template <class F, int R, int S> XE2_FN void gemv_split_thread(const GemvArgs& a, int g, int s) {
    es::simd<float, 16 * R> y = gemv16<F, R, Prefetch::None>(a.w, a.K, 16 * g, token_ptrs<F::A, R>(a.act, a.K), a.table, s, S);
    if (s != 0) es::slm_block_store<float, 16 * R>((uint32_t) (s * R * 64), y);
    es::barrier();
    if (s == 0) {
        urange<S - 1>([&](auto i) XE2_LAMBDA { y += es::slm_block_load<float, 16 * R>((uint32_t) ((i + 1) * R * 64)); });
        urange<R>([&](auto r) XE2_LAMBDA { store_rows<16>(a.y + (size_t) r * a.N, y.template select<16, 1>(16 * r), 16 * g, a.N); });
    }
}

// ---------------------------------------------------------------------------------------------------- decode: fused MoE layer
/// One unique expert of a layer and the tokens that use it (64 bytes, read with one block load).
struct MoeJob {
    const uint8_t* gate;
    const uint8_t* up;
    const uint8_t* down;
    int32_t ntok;              // 1..R
    int32_t tok[kMaxTok];      // token index of each slot
    float p[kMaxTok];          // router weight of each slot
    int32_t pad;
};
static_assert(sizeof(MoeJob) == 64, "MoeJob must be 64 B");
struct MoeArgs {
    const MoeJob* jobs;
    const uint8_t* act;    // input activations, decode layout, act_tok_stride(D) apart
    uint8_t* h;            // [njobs][R] hidden activations, act_tok_stride(F) apart, zeroed once when allocated (the padding stays zero)
    float* y;              // [M][D]
    int njobs, M, D, F;    // F % 32 == 0 (Q8_0 formats) or F % 256 == 0 (Q8_K formats)
    const uint8_t* table = nullptr;
};
/// Hidden rows are quantized where they are computed.  A Q8_0 scale covers one thread's 32 rows; a Q8_K scale covers 256 rows, so 8 threads form a
/// work-group and exchange their maxima through SLM once.
template <class F> constexpr int moe_group = F::A != Act::Q8_K ? 1 : 8;
template <int R> constexpr int moe_slm = 8 * 16 * ((R + 3) / 4);

/// Phase 1: job j, hidden rows 32g .. 32g+31, h = silu(gate . x) * (up . x).  Launch njobs * F / 32 threads; g % 8 = place in the work-group for Q8_K.
template <class F, int R, Prefetch PF> XE2_FN void moe_gate_up_thread(const MoeArgs& a, int j, int g) {
    es::simd<uint32_t, 16> job = ld_cached<uint32_t, 16>(reinterpret_cast<const uint8_t*>(a.jobs + j));
    es::simd<uint64_t, 8> ptr = job.template bit_cast_view<uint64_t>();
    const uint8_t* gate = reinterpret_cast<const uint8_t*>((uintptr_t) (uint64_t) ptr[0]);
    const uint8_t* up = reinterpret_cast<const uint8_t*>((uintptr_t) (uint64_t) ptr[1]);
    const int ntok = (int) (uint32_t) job[6];
    es::simd<uint64_t, R> act;
    urange<R>([&](auto r) XE2_LAMBDA {           // an unused slot repeats slot 0
        const int tok = r < ntok ? (int) (uint32_t) job[7 + r] : (int) (uint32_t) job[7];
        act.template select<1, 1>(r) = (uint64_t) (uintptr_t) (a.act + (size_t) tok * act_tok_stride(F::A, a.D));
    });
    es::simd<float, 32 * R> h;
    urange<2>([&](auto half) XE2_LAMBDA {
        es::simd<float, 16 * R> gx = gemv16<F, R, PF>(gate, a.D, 32 * g + 16 * half, act, a.table);
        es::simd<float, 16 * R> ux = gemv16<F, R, PF>(up, a.D, 32 * g + 16 * half, act, a.table);
        es::simd<float, 16 * R> e = es::exp2(es::simd<float, 16 * R>(gx * -1.44269504f)) + 1.0f;     // 1 + exp(-g)
        es::simd<float, 16 * R> v = gx * es::inv(e) * ux;
        urange<R>([&](auto r) XE2_LAMBDA { h.template select<16, 1>(32 * r + 16 * half) = v.template select<16, 1>(16 * r); });
    });
    constexpr int RS = (R + 3) / 4 * 4;
    es::simd<float, RS> top(0.0f);
    urange<R>([&](auto r) XE2_LAMBDA { top.template select<1, 1>(r) = es::hmax<float>(es::simd<float, 32>(es::abs(es::simd<float, 32>(h.template select<32, 1>(32 * r))))); });
    if constexpr (F::A == Act::Q8_K) {
        es::slm_block_store<float, RS>((uint32_t) (g % 8 * RS * 4), top);
        es::barrier();
        urange<8>([&](auto i) XE2_LAMBDA {
            es::simd<float, RS> o = es::slm_block_load<float, RS>((uint32_t) (i * RS * 4));
            top.merge(o, top < o);
        });
    }
    const int kp = pad_to(a.F, 256);
    urange<R>([&](auto r) XE2_LAMBDA {
        if (r < ntok) {
            const float amax = top[r];
            es::simd<float, 1> d(amax * (1.0f / 127.0f));
            es::simd<float, 1> id(0.0f);
            if (amax > 1e-30f) id = es::inv(d); else d = 0.0f;
            es::simd<int, 32> q = es::rnde<float>(es::simd<float, 32>(es::simd<float, 32>(h.template select<32, 1>(32 * r)) * (float) id[0]));
            es::simd<int8_t, 32> qb = q;
            uint8_t* out = a.h + ((size_t) j * R + r) * act_tok_stride(F::A, a.F);
            st<uint32_t, 8>(out + 32 * g, es::simd<uint32_t, 8>(qb.template bit_cast_view<uint32_t>()));
            if constexpr (F::A != Act::Q8_K) {
                st<float, 1>(out + kp + 4 * g, d);        // the scale stays fp32: an fp16 one would flush small blocks
            } else {
                const int sum = sum_of<32>(q), hi = (sum + 16) >> 5;
                uint8_t* rec = out + kp + g / 8 * 32;
                st_byte(rec + g % 8, hi); st_byte(rec + 8 + g % 8, sum - 32 * hi);
                if (g % 8 == 0) st<float, 1>(rec + 16, d);
            }
        }
    });
}
/// Phase 2: output rows 16g .. 16g+15 of all tokens, summed over the experts in registers.  Launch (D + 15) / 16 threads.
template <class F, int R, Prefetch PF> XE2_FN void moe_down_thread(const MoeArgs& a, int g) {
    es::simd<float, 16 * R> y(0.0f);
    for (int j = 0; j < a.njobs; ++j) {
        es::simd<uint32_t, 16> job = ld_cached<uint32_t, 16>(reinterpret_cast<const uint8_t*>(a.jobs + j));
        es::simd<uint64_t, 8> ptr = job.template bit_cast_view<uint64_t>();
        es::simd<float, 16> jf = job.template bit_cast_view<float>();
        const uint8_t* down = reinterpret_cast<const uint8_t*>((uintptr_t) (uint64_t) ptr[2]);
        const int ntok = (int) (uint32_t) job[6];
        es::simd<uint64_t, R> act;
        urange<R>([&](auto r) XE2_LAMBDA {
            act.template select<1, 1>(r) = (uint64_t) (uintptr_t) (a.h + ((size_t) j * R + (r < ntok ? (int) r : 0)) * act_tok_stride(F::A, a.F));
        });
        es::simd<float, 16 * R> v = gemv16<F, R, PF>(down, a.F, 16 * g, act, a.table);
        urange<R>([&](auto r) XE2_LAMBDA {
            if (r < ntok) {
                const int tok = (int) (uint32_t) job[7 + r];
                const float p = jf[11 + r];
                y.template select<16, 1>(16 * tok) += v.template select<16, 1>(16 * r) * p;
            }
        });
    }
    urange<R>([&](auto r) XE2_LAMBDA {
        if (r < a.M) store_rows<16>(a.y + (size_t) r * a.D, y.template select<16, 1>(16 * r), 16 * g, a.D);
    });
}

// ---------------------------------------------------------------------------------------------------- prefill: 16P rows x K x 8G tokens per thread
struct GemmArgs {
    const uint8_t* w;       // packed_bytes<F>(N, K)
    const uint8_t* act;     // prefill layout, act_grp_bytes(M, K)
    float* y;               // [M][N]
    int M, N, K;
    const uint8_t* table = nullptr;
};
constexpr int kAhead = 512;  // prefetch distance in weights

template <class F, int P, int G, Prefetch PF, bool Partial> XE2_FN void gemm_body(const GemmArgs& a, int r0, int t0, int ng) {
    const int nt = tiles<F>(a.K); const size_t kp = pad_to(a.K, 256), ps = panel_stride<F>(a.K), gs = act_grp_stride(F::A, a.K);
    const uint8_t* w = a.w + (size_t) (r0 / 16) * ps;
    const uint8_t* act = a.act + (size_t) (t0 / 8) * gs;
    es::simd<float, 128 * P * G> acc(0.0f);                     // [token][panel][16 rows]
    typename F::Regs regs = F::setup(a.table);
    for (int t = 0; t < nt; ++t, w += F::TB) {
        if constexpr (PF != Prefetch::None)
            if (t + kAhead / F::TW < nt) urange<P>([&](auto p) XE2_LAMBDA { pf_run<PF, F::TB>(w + p * ps + kAhead / F::TW * F::TB); });
        constexpr bool whole = F::TB <= 1024 || (F::SB < 256 && P * G >= 16);     // small sub-blocks are loaded at once if there is room, others when they are needed
        constexpr int RW = whole ? (F::TB - F::HB) / 4 : 16;
        es::simd<uint32_t, P * RW> raw;
        es::simd<uint32_t, P * F::PR> prep;
        es::simd<uint32_t, P * 32> m; es::simd<float, P * 16> dm;               // minimums, for the formats that have them
        urange<P>([&](auto p) XE2_LAMBDA {
            es::simd<uint32_t, F::HB / 4> head;
            if constexpr (whole) {
                es::simd<uint32_t, F::TB / 4> c = ld_run<F::TB / 4, false>(w + p * ps);
                head = c.template select<F::HB / 4, 1>(0);
                raw.template select<RW, 1>(p * RW) = c.template select<RW, 1>(F::HB / 4);
            } else head = ld_run<F::HB / 4, false>(w + p * ps);
            prep.template select<F::PR, 1>(p * F::PR) = F::prepare(head);
            if constexpr (F::MINS) {
                es::simd<float, 16> d; es::simd<uint32_t, 32> v;
                F::mins(head, d, v);
                m.template select<32, 1>(32 * p) = v; dm.template select<16, 1>(16 * p) = d;
            }
        });
        es::simd<float, 8 * G> dk;                              // Q8_K: one scale per token for the whole tile
        if constexpr (F::A == Act::Q8_K)
            urange<G>([&](auto g) XE2_LAMBDA { if (!Partial || g < ng) dk.template select<8, 1>(8 * g) = ld_cached<float, 8>(act + g * gs + kp * 9 + (size_t) t * 32); });
        urange<F::TW / 32>([&](auto b) XE2_LAMBDA {
            es::simd<uint32_t, P * F::WD> wt; es::simd<float, P * F::NG * 16> s, nb;
            urange<P>([&](auto p) XE2_LAMBDA {
                es::simd<uint32_t, F::PR> pp = prep.template select<F::PR, 1>(p * F::PR);
                if constexpr (whole) wt.template select<F::WD, 1>(p * F::WD) = expand<F, b>(es::simd<uint32_t, F::SB / 4>(raw.template select<F::SB / 4, 1>(p * RW + b * (F::SB / 4))), regs, pp);
                else wt.template select<F::WD, 1>(p * F::WD) = expand<F, b>(ld_run<F::SB / 4, false>(w + p * ps + F::HB + b * F::SB), regs, pp);
                es::simd<float, 16 * F::NG> sp, np;
                sub_scales<F, b>(pp, sp, np);
                s.template select<16 * F::NG, 1>(16 * F::NG * p) = sp; nb.template select<16 * F::NG, 1>(16 * F::NG * p) = np;
            });
            const size_t sb = (size_t) t * (F::TW / 32) + b;
            urange<G>([&](auto g) XE2_LAMBDA {
                if (!Partial || g < ng) {
                    es::simd<uint32_t, grp_sub(F::A) / 4> aw = ld_run<grp_sub(F::A) / 4, false>(act + g * gs + sb * grp_sub(F::A));
                    es::simd<float, 8> d;
                    if constexpr (F::A == Act::Q8_K) d = dk.template select<8, 1>(8 * g);
                    else d = ld_cached<float, 8>(act + g * gs + kp / 32 * grp_sub(F::A) + sb * 32);
                    es::simd<act_t<F>, 256> ao = aw.template bit_cast_view<act_t<F>>();
                    urange<P>([&](auto p) XE2_LAMBDA {
                        es::simd<uint32_t, F::WD> wp = wt.template select<F::WD, 1>(p * F::WD);
                        mac_sub<F, 8, P>(acc, 128 * P * g + 16 * p, wp, s.template select<16 * F::NG, 1>(16 * F::NG * p), nb.template select<16 * F::NG, 1>(16 * F::NG * p), ao, d);
                    });
                }
            });
        });
        if constexpr (F::MINS) {
            urange<G>([&](auto g) XE2_LAMBDA {
                if (!Partial || g < ng) {
                    es::simd<uint32_t, 64> rec = ld_cached<uint32_t, 64, 64>(act + g * gs + kp * 8 + (size_t) t * 256);
                    urange<P>([&](auto p) XE2_LAMBDA { mac_min<8, P>(acc, 128 * P * g + 16 * p, m.template select<32, 1>(32 * p), dm.template select<16, 1>(16 * p), rec); });
                }
            });
        }
    }
    urange<8 * G>([&](auto k) XE2_LAMBDA {
        if (t0 + k < a.M) store_rows<16 * P>(a.y + (size_t) (t0 + k) * a.N, acc.template select<16 * P, 1>(16 * P * k), r0, a.N);
    });
}
/// rows 16P * (id % np) .., tokens 8G * (id / np) ..: consecutive threads share tokens, so a work-group of them shares activations in L1
template <int P> constexpr int gemm_row_groups(const GemmArgs& a) { return (a.N + 16 * P - 1) / (16 * P); }
template <int P, int G> constexpr int gemm_threads(const GemmArgs& a) { return gemm_row_groups<P>(a) * ((a.M + 8 * G - 1) / (8 * G)); }
template <class F, int P, int G, Prefetch PF> XE2_FN void gemm_thread(const GemmArgs& a, int id) {
    static_assert(kRowPad % (16 * P) == 0, "packed rows are padded to 64");
    const int np = gemm_row_groups<P>(a), r0 = id % np * 16 * P, t0 = id / np * 8 * G, ng = (a.M - t0 + 7) / 8;
    if (ng >= G) gemm_body<F, P, G, PF, false>(a, r0, t0, G);
    else gemm_body<F, P, G, PF, true>(a, r0, t0, ng);
}

// ---------------------------------------------------------------------------------------------------- activation quantizers (FP32 -> decode or prefill layout)
struct ActArgs {
    const float* x;         // [M][K]
    uint8_t* act;
    int M, K;
};
/// 256 values of one token -> int8 values, scales (8 for Q8_0, 1 for Q8_K) and the Q8_K record.  Rounds half to even.
template <Act T> XE2_FN void quantize256(es::simd<float, 256>& v, es::simd<int8_t, 256>& q, es::simd<float, 8>& d, es::simd<uint32_t, 8>& rec) {
    es::simd<float, 256> av = es::abs(v);
    auto scale = [&](float amax, es::simd<float, 1>& ds, es::simd<float, 1>& is) XE2_LAMBDA {
        ds = 0.0f; is = 0.0f;
        if (amax > 1e-30f) { ds = es::simd<float, 1>(amax) * (1.0f / 127.0f); is = es::inv(ds); }
    };
    d = 0.0f; rec = 0u;
    if constexpr (T != Act::Q8_K) {
        urange<8>([&](auto s) XE2_LAMBDA {
            es::simd<float, 1> ds, is;
            scale(es::hmax<float>(es::simd<float, 32>(av.template select<32, 1>(32 * s))), ds, is);
            es::simd<int, 32> qi = es::rnde<float>(es::simd<float, 32>(es::simd<float, 32>(v.template select<32, 1>(32 * s)) * (float) is[0]));
            q.template select<32, 1>(32 * s) = qi;
            // the reference keeps this scale as fp16: round to 11 significant bits, half to even (integer rounding, so small scales are kept)
            es::simd<uint32_t, 1> b = ds.template bit_cast_view<uint32_t>();
            es::simd<uint32_t, 1> r = (b + 0xFFFu + ((b >> 13) & 1u)) & 0xFFFFE000u;
            d.template select<1, 1>(s) = r.template bit_cast_view<float>();
        });
    } else {
        float amax = 0.0f;
        urange<8>([&](auto s) XE2_LAMBDA { const float m = es::hmax<float>(es::simd<float, 32>(av.template select<32, 1>(32 * s))); amax = m > amax ? m : amax; });
        es::simd<float, 1> ds, is;
        scale(amax, ds, is);
        d.template select<1, 1>(0) = ds;
        rec.template select<1, 1>(4) = ds.template bit_cast_view<uint32_t>();
        urange<8>([&](auto s) XE2_LAMBDA {
            es::simd<int, 32> qi = es::rnde<float>(es::simd<float, 32>(es::simd<float, 32>(v.template select<32, 1>(32 * s)) * (float) is[0]));
            q.template select<32, 1>(32 * s) = qi;
            const int sum = sum_of<32>(qi), h = (sum + 16) >> 5;
            rec.template bit_cast_view<int8_t>().template select<1, 1>(s) = (int8_t) h;
            rec.template bit_cast_view<int8_t>().template select<1, 1>(8 + s) = (int8_t) (sum - 32 * h);
        });
    }
}
template <int N32> XE2_FN es::simd<float, 256> load_values(const float* x) {       // the first 32 * N32 of 256 values, zero after them
    es::simd<float, 256> v(0.0f);
    urange<N32 / 2>([&](auto i) XE2_LAMBDA { v.template select<64, 1>(64 * i) = ld_cached<float, 64>(reinterpret_cast<const uint8_t*>(x + 64 * i)); });
    if constexpr (N32 % 2) v.template select<32, 1>(32 * (N32 - 1)) = ld_cached<float, 32>(reinterpret_cast<const uint8_t*>(x + 32 * (N32 - 1)));
    return v;
}
XE2_FN es::simd<float, 256> load_values_cut(const float* x, int n) {
    es::simd<float, 256> v;
    if (n >= 256) { v = load_values<8>(x); return v; }
    v = 0.0f;
    urange<8>([&](auto i) XE2_LAMBDA { if (32 * i < n) v.template select<32, 1>(32 * i) = ld_cached<float, 32>(reinterpret_cast<const uint8_t*>(x + 32 * i)); });
    return v;
}
/// decode layout: one token x 256 values per thread.  Launch M * ceil(K / 256).
template <Act T> XE2_FN void act_token_thread(const ActArgs& a, int id) {
    const int nt = pad_to(a.K, 256) / 256, m = id / nt, b = id % nt;
    es::simd<float, 256> v = load_values_cut(a.x + (size_t) m * a.K + b * 256, a.K - b * 256);
    es::simd<int8_t, 256> q; es::simd<float, 8> d; es::simd<uint32_t, 8> rec;
    quantize256<T>(v, q, d, rec);
    uint8_t* out = a.act + (size_t) m * act_tok_stride(T, a.K);
    st<uint32_t, 64>(out + b * 256, es::simd<uint32_t, 64>(q.template bit_cast_view<uint32_t>()));
    if constexpr (T != Act::Q8_K) st<float, 8>(out + nt * 256 + b * 32, d);
    else st<uint32_t, 8>(out + nt * 256 + b * 32, rec);
}
/// prefill layout: 8 tokens x 256 values per thread.  Launch ceil(M / 8) * ceil(K / 256).
template <Act T> XE2_FN void act_group_thread(const ActArgs& a, int id) {
    const int nt = pad_to(a.K, 256) / 256, tg = id / nt, b = id % nt;
    es::simd<int8_t, 2048> q8; es::simd<float, 64> d8(0.0f); es::simd<uint32_t, 64> r8(0u);
    q8 = (int8_t) 0;
    urange<8>([&](auto k) XE2_LAMBDA {
        const int m = 8 * tg + k;
        if (m < a.M) {
            es::simd<float, 256> v = load_values_cut(a.x + (size_t) m * a.K + b * 256, a.K - b * 256);
            es::simd<int8_t, 256> q; es::simd<float, 8> d; es::simd<uint32_t, 8> rec;
            quantize256<T>(v, q, d, rec);
            urange<8>([&](auto s) XE2_LAMBDA {
                q8.template select<32, 1>(256 * s + 32 * k) = q.template select<32, 1>(32 * s);
                d8.template select<1, 1>(8 * s + k) = d.template select<1, 1>(s);
            });
            r8.template select<8, 1>(8 * k) = rec;
        }
    });
    uint8_t* out = a.act + (size_t) tg * act_grp_stride(T, a.K); const size_t kp = (size_t) nt * 256;
    urange<8>([&](auto s) XE2_LAMBDA {
        uint8_t* o = out + ((size_t) b * 8 + s) * grp_sub(T);
        if constexpr (T == Act::Q8_0F) {
            es::simd<uint16_t, 256> h = to_fp16_operand<8>(es::simd<int8_t, 256>(q8.template select<256, 1>(256 * s)));
            urange<2>([&](auto i) XE2_LAMBDA { st<uint32_t, 64>(o + 256 * i, es::simd<uint32_t, 64>(h.template bit_cast_view<uint32_t>().template select<64, 1>(64 * i))); });
        } else st<uint32_t, 64>(o, es::simd<uint32_t, 64>(q8.template bit_cast_view<uint32_t>().template select<64, 1>(64 * s)));
    });
    if constexpr (T != Act::Q8_K) st<float, 64>(out + kp / 32 * grp_sub(T) + (size_t) b * 256, d8);
    else {
        st<uint32_t, 64>(out + kp * 8 + (size_t) b * 256, r8);
        st<float, 8>(out + kp * 9 + (size_t) b * 32, es::simd<float, 8>(d8.template select<8, 1>(0)));
    }
}

}  // namespace strata::xe2
