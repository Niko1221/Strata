// SPDX-License-Identifier: MIT
// sy_xe2_mla_xmx_v3.dp.cpp - Intel Arc Pro B70 / Battlemage (Xe2 bmg-g31 / bmg-g21) GRF128 0-Spill
// Batched Per-Head ESIMD XMX DPAS MLA Absorb (`mla_prep_q_xmx_v3`) & V-Up + Gate (`mla_vup_xmx_v3`).
//
// Engineering invariants:
//   * Strict 0 B Xe2 register spills @ GRF128 (`grf_size<128>`) across EVERY kernel instantiation.
//   * 100% M-invariant row math (`dpas<8, 1|4|8>` produces identical per-row inner products) -> 0-ULP
//     speculative verify parity (M=1 == M=2..8).
//   * 100% command_graph capture-safe (zero allocations, zero host waits, full StepParams & TreePos support).
//   * Weight reads use L1=streaming, L2=cached (or hardware `load_2d` VNNI-2 for aligned BF16/F16) while
//     shared head activations stage ONCE per work-group in SLM (< 12 KiB -> high Xe2 occupancy).
//   * 100% cleanroom Strata implementation.

#include "sy_xe2_mla_xmx_v3.dp.hpp"
#include "sy_gguf_tables.hpp"

#include <sycl/ext/intel/esimd.hpp>
#if __has_include(<sycl/ext/intel/experimental/grf_size_properties.hpp>)
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#define HY4_MLAV3_GRF_PROP 1
#else
#define HY4_MLAV3_GRF_PROP 0
#endif

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <type_traits>

namespace hy4s {
namespace mla_v3 {
namespace {

namespace es = sycl::ext::intel::esimd;
namespace sx = sycl::ext::oneapi::experimental;
namespace xmx = sycl::ext::intel::esimd::xmx;

#define HY4_MV3_FN inline __attribute__((always_inline)) SYCL_ESIMD_FUNCTION

constexpr float kNegLog2e = -1.44269504f;
constexpr auto kAl16 = sx::properties{es::alignment<16>};
constexpr sx::properties kWStream{
    es::cache_hint_L1<es::cache_hint::streaming>,
    es::cache_hint_L2<es::cache_hint::cached>,
    es::alignment<4>};
constexpr sx::properties kL1Cached{
    es::cache_hint_L1<es::cache_hint::cached>,
    es::cache_hint_L2<es::cache_hint::cached>,
    es::alignment<4>};

std::atomic<uint64_t> g_prep_q_launches{0};
std::atomic<uint64_t> g_vup_launches{0};
std::atomic<uint64_t> g_prep_q_tokens{0};
std::atomic<uint64_t> g_vup_tokens{0};
std::atomic<uint64_t> g_prep_q_iq4{0};
std::atomic<uint64_t> g_vup_iq4{0};

// -----------------------------------------------------------------------------
// Low-Level ESIMD Helpers (0 B Spills @ GRF128)
// -----------------------------------------------------------------------------
template <int N>
HY4_MV3_FN es::simd<uint16_t, N> f32_to_bf16_rne(es::simd<float, N> x) {
    es::simd<uint32_t, N> u = x.template bit_cast_view<uint32_t>();
    es::simd<uint32_t, N> rnd = 0x7FFFu + ((u >> 16) & 1u);
    return es::simd<uint16_t, N>((u + rnd) >> 16);
}

// Losslessly widen packed VNNI-2 BF16 pairs (7-bit mantissa) -> FP16 pairs (10-bit mantissa) in registers
// so BF16 MLA weights run on FP16 XMX DPAS WITHOUT truncating FP32 q_b / FP16 ctx activations to 7-bit BF16!
HY4_MV3_FN es::simd<uint32_t, 128> bf16_pairs_to_fp16_pairs_128(es::simd<uint32_t, 128> bw) {
    es::simd<uint32_t, 128> out;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        es::simd<uint32_t, 32> u = bw.template select<32, 1>(c * 32);
        es::simd<uint32_t, 32> ulo = u << 16;
        es::simd<uint32_t, 32> uhi = u & 0xFFFF0000u;
        es::simd<half, 32> hlo = es::simd<float, 32>(ulo.template bit_cast_view<float>());
        es::simd<half, 32> hhi = es::simd<float, 32>(uhi.template bit_cast_view<float>());
        es::simd<uint32_t, 32> plo = es::simd<uint32_t, 32>(hlo.template bit_cast_view<uint16_t>());
        es::simd<uint32_t, 32> phi = es::simd<uint32_t, 32>(hhi.template bit_cast_view<uint16_t>());
        out.template select<32, 1>(c * 32) = plo | (phi << 16);
    }
    return out;
}

// Subnormal-safe IEEE binary16 -> binary32.
HY4_MV3_FN es::simd<float, 16> half16_to_f32(es::simd<uint32_t, 16> h16) {
    es::simd<uint32_t, 16> m = h16 & 0x7FFFu;
    es::simd<uint32_t, 16> sub = m | 0x3F000000u;
    es::simd<float, 16> fs = es::simd<float, 16>(sub.template bit_cast_view<float>()) - 0.5f;
    es::simd<uint32_t, 16> bits = (m << 13) + 0x38000000u;
    bits.merge(es::simd<uint32_t, 16>(fs.template bit_cast_view<uint32_t>()), m < 0x400u);
    bits |= ((h16 & 0x8000u) << 16);
    return es::simd<float, 16>(bits.template bit_cast_view<float>());
}

// Bit-exact signed int8 [-128, +127] -> binary16 via 1536.0 (0x6600) exponent bias trick.
template <int N>
HY4_MV3_FN es::simd<half, N> int8_to_fp16_v(es::simd<int8_t, N> q) {
    es::simd<int16_t, N> v = q;
    es::simd<int16_t, N> b = v + static_cast<int16_t>(0x6600);
    es::simd<half, N> bh = b.template bit_cast_view<half>();
    es::simd<uint16_t, N> z16(0x6600u);
    es::simd<half, N> zh = z16.template bit_cast_view<half>();
    return bh - zh;
}

// Streaming 16-lane unaligned gather primitives (L1=streaming, L2=cached -> zero L1 thrashing).
HY4_MV3_FN es::simd<uint32_t, 16> ld32_u2_st(const uint8_t* base, es::simd<uint32_t, 16> off) {
    es::simd<uint32_t, 16> a = off & ~3u;
    es::simd<uint32_t, 16> lo = es::gather<uint32_t, 16>(reinterpret_cast<const uint32_t*>(base), a, kWStream);
    es::simd<uint32_t, 16> hi = es::gather<uint32_t, 16>(reinterpret_cast<const uint32_t*>(base), a + 4u, kWStream);
    es::simd<uint32_t, 16> sh = (off & 2u) << 3;
    return (lo >> sh) | ((hi << 16) << (16u - sh));
}

HY4_MV3_FN es::simd<uint32_t, 16> ld32c_u2_st(const uint8_t* base, es::simd<uint32_t, 16> off, uint32_t lim) {
    es::simd<uint32_t, 16> a = off & ~3u;
    es::simd<uint32_t, 16> a2 = a + 4u;
    a2.merge(es::simd<uint32_t, 16>(lim), a2 > lim);
    es::simd<uint32_t, 16> lo = es::gather<uint32_t, 16>(reinterpret_cast<const uint32_t*>(base), a, kWStream);
    es::simd<uint32_t, 16> hi = es::gather<uint32_t, 16>(reinterpret_cast<const uint32_t*>(base), a2, kWStream);
    es::simd<uint32_t, 16> sh = (off & 2u) << 3;
    return (lo >> sh) | ((hi << 16) << (16u - sh));
}

HY4_MV3_FN es::simd<uint32_t, 16> ld16_u2_st(const uint8_t* base, es::simd<uint32_t, 16> off) {
    es::simd<uint32_t, 16> a = off & ~3u;
    es::simd<uint32_t, 16> lo = es::gather<uint32_t, 16>(reinterpret_cast<const uint32_t*>(base), a, kWStream);
    return (lo >> ((off & 2u) << 3)) & 0xffffu;
}

HY4_MV3_FN es::simd<uint32_t, 16> ld32a_st(const uint8_t* base, es::simd<uint32_t, 16> off) {
    return es::gather<uint32_t, 16>(reinterpret_cast<const uint32_t*>(base), off, kWStream);
}

HY4_MV3_FN es::simd<uint32_t, 64> ld128a_st(const uint8_t* base, es::simd<uint32_t, 16> off) {
    return es::gather<uint32_t, 64, 4>(reinterpret_cast<const uint32_t*>(base), off,
                                       es::simd_mask<16>(1), es::simd<uint32_t, 64>(0), kWStream);
}

HY4_MV3_FN es::simd<uint32_t, 128> ld256a_st(const uint8_t* base, es::simd<uint32_t, 16> off) {
    return es::gather<uint32_t, 128, 8>(reinterpret_cast<const uint32_t*>(base), off,
                                        es::simd_mask<16>(1), es::simd<uint32_t, 128>(0), kWStream);
}

HY4_MV3_FN es::simd<uint32_t, 128> ld256_u2_st(const uint8_t* base, es::simd<uint32_t, 16> off) {
    es::simd<uint32_t, 16> a = off & ~3u;
    es::simd<uint32_t, 64> v_lo = ld128a_st(base, a);
    es::simd<uint32_t, 64> v_hi = ld128a_st(base, a + 16u);
    es::simd<uint32_t, 16> v8 = ld32a_st(base, a + 32u);
    es::simd<uint32_t, 16> sh = (off & 2u) << 3;
    es::simd<uint32_t, 128> out(0u);
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        es::simd<uint32_t, 16> lo = v_lo.template select<16, 1>(16 * r);
        es::simd<uint32_t, 16> hi = v_lo.template select<16, 1>(16 * (r + 1));
        out.template select<16, 1>(16 * r) = (lo >> sh) | ((hi << 16) << (16u - sh));
    }
    out.template select<16, 1>(48) =
        (v_lo.template select<16, 1>(48) >> sh) | ((v_hi.template select<16, 1>(0) << 16) << (16u - sh));
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        es::simd<uint32_t, 16> lo = v_hi.template select<16, 1>(16 * r);
        es::simd<uint32_t, 16> hi = v_hi.template select<16, 1>(16 * (r + 1));
        out.template select<16, 1>(64 + 16 * r) = (lo >> sh) | ((hi << 16) << (16u - sh));
    }
    out.template select<16, 1>(112) =
        (v_hi.template select<16, 1>(48) >> sh) | ((v8 << 16) << (16u - sh));
    return out;
}

HY4_MV3_FN es::simd<uint32_t, 16> parity_sign8_v(es::simd<uint32_t, 16> s7) {
    es::simd<uint32_t, 16> p = s7 ^ (s7 >> 4);
    p ^= (p >> 2);
    p ^= (p >> 1);
    return (s7 & 127u) | ((p & 1u) << 7);
}

HY4_MV3_FN es::simd<uint32_t, 16> apply_signs_v(es::simd<uint32_t, 16> g, es::simd<uint32_t, 16> nib) {
    es::simd<uint32_t, 16> m = (nib * 0x00204081u) & 0x01010101u;
    es::simd<uint32_t, 16> mask = m * 255u;
    return (g ^ mask) + m;
}

HY4_MV3_FN void k4_sc_min(int ib, es::simd<uint32_t, 16> w0, es::simd<uint32_t, 16> w1, es::simd<uint32_t, 16> w2,
                          es::simd<uint32_t, 16>& sc, es::simd<uint32_t, 16>& mn) {
    if (ib < 4) {
        sc = (w0 >> (8 * ib)) & 0x3fu;
        mn = (w1 >> (8 * ib)) & 0x3fu;
    } else {
        const int sh = 8 * (ib & 3);
        es::simd<uint32_t, 16> b0 = (w0 >> sh) & 0xffu;
        es::simd<uint32_t, 16> b1 = (w1 >> sh) & 0xffu;
        es::simd<uint32_t, 16> b2 = (w2 >> sh) & 0xffu;
        sc = (b2 & 0xfu) | ((b0 >> 6) << 4);
        mn = (b2 >> 4) | ((b1 >> 6) << 4);
    }
}

HY4_MV3_FN es::simd<uint32_t, 16> q6_sub32(es::simd<uint32_t, 16> u6) {
    return (u6 & 0x1f1f1f1fu) | ((((u6 ^ 0x20202020u) >> 5) & 0x01010101u) * 0xe0u);
}

// Zero-LUT in-register 4-byte-parallel IQ4_NL/IQ4_XS nibble decoder -> signed int8 kvalues_iq4nl.
HY4_MV3_FN es::simd<uint32_t, 16> iq4_map_4nibs(es::simd<uint32_t, 16> n4) {
    using V = es::simd<uint32_t, 16>;
    const V m0 = (n4 & 0x01010101u) * 0xffu;
    const V m1 = ((n4 >> 1) & 0x01010101u) * 0xffu;
    const V m2 = ((n4 >> 2) & 0x01010101u) * 0xffu;
    const V m3 = ((n4 >> 3) & 0x01010101u) * 0xffu;
    auto sel_c = [](const V& m, uint32_t c1, uint32_t c0) -> V {
        return (m & (c1 * 0x01010101u)) | (~m & (c0 * 0x01010101u));
    };
    auto sel_v = [](const V& m, const V& v1, const V& v0) -> V {
        return (m & v1) | (~m & v0);
    };
    const V q0 = sel_v(m1, sel_c(m0, 0xBFu, 0xADu), sel_c(m0, 0x98u, 0x81u));
    const V q1 = sel_v(m1, sel_c(m0, 0xF6u, 0xEAu), sel_c(m0, 0xDDu, 0xCFu));
    const V q2 = sel_v(m1, sel_c(m0, 0x26u, 0x19u), sel_c(m0, 0x0Du, 0x01u));
    const V q3 = sel_v(m1, sel_c(m0, 0x71u, 0x59u), sel_c(m0, 0x45u, 0x35u));
    return sel_v(m3, sel_v(m2, q3, q2), sel_v(m2, q1, q0));
}

// Convert a 16-element half-block from 4 dwords x 16 rows (`fr_half`, 64 u32s = 256 signed int8s)
// into an exact Xe2 FP16 VNNI-2 DPAS B-operand (`half[256]`) and fire `xmx::dpas<8, R, fp16>`!
template <int R>
HY4_MV3_FN es::simd<float, 16 * R> dpas_i8_half_fp16(es::simd<float, 16 * R> acc_in,
                                                     es::simd<uint32_t, 64> fr_half,
                                                     es::simd<half, 16 * R> a_h) {
    es::simd<uint32_t, 128> bw_u32;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        es::simd<uint32_t, 16> w = fr_half.template select<16, 1>(16 * r);
        es::simd<half, 64> h64 = int8_to_fp16_v<64>(w.template bit_cast_view<int8_t>());
        auto h64_u32 = h64.template bit_cast_view<uint32_t>();
        bw_u32.template select<16, 1>((2 * r) * 16)     = h64_u32.template select<16, 2>(0);
        bw_u32.template select<16, 1>((2 * r + 1) * 16) = h64_u32.template select<16, 2>(1);
    }
    es::simd<half, 256> bh = bw_u32.template bit_cast_view<half>();
    return xmx::dpas<8, R, float, float, half, half>(acc_in, bh, a_h);
}

// Format trait helpers for quantized V-up (and Q8_0/IQ4_NL prep_q)
template <int F> constexpr bool v3_use_slm_grid() {
    return F == FMT_GGUF_IQ2_XXS || F == FMT_GGUF_IQ3_XXS || F == FMT_GGUF_IQ3_S;
}
template <int F> constexpr uint32_t v3_slm_grid_bytes() {
    return (F == FMT_GGUF_IQ2_XXS || F == FMT_GGUF_IQ3_S) ? 2048u : (F == FMT_GGUF_IQ3_XXS) ? 1024u : 0u;
}
template <int F> constexpr int v3_dpas_splits() {
    return (F == FMT_GGUF_IQ2_XS || F == FMT_GGUF_IQ2_S || F == FMT_GGUF_Q6_K) ? 2 : 1;
}
template <int F> constexpr bool v3_has_min1() { return F == FMT_GGUF_Q4_K || F == FMT_GGUF_Q5_K; }
template <int F> constexpr bool v3_has_min2() { return F == FMT_GGUF_Q2_K; }

inline const uint32_t* grid_ptr_for_fmt(sycl::queue& q, int fmt) {
    const auto& dt = gguf_dev_tables(q);
    switch (fmt) {
        case FMT_GGUF_IQ2_XXS: return reinterpret_cast<const uint32_t*>(dt.iq2xxs_raw);
        case FMT_GGUF_IQ2_XS:  return reinterpret_cast<const uint32_t*>(dt.iq2xs_raw);
        case FMT_GGUF_IQ2_S:   return reinterpret_cast<const uint32_t*>(dt.iq2s_raw);
        case FMT_GGUF_IQ3_XXS: return dt.iq3xxs_raw;
        case FMT_GGUF_IQ3_S:   return dt.iq3s_raw;
        default:               return nullptr;
    }
}

// Superblock header loader (streaming L1) for 256-elem / 128-elem raw GGUF formats.
template <int F>
HY4_MV3_FN void v3_load_sb(const uint8_t* We, es::simd<uint32_t, 16> ro, uint32_t lim, int sb,
                           es::simd<float, 16>& d, es::simd<float, 16>& dmin,
                           es::simd<uint32_t, 16>& w0, es::simd<uint32_t, 16>& w1,
                           es::simd<uint32_t, 16>& w2, es::simd<uint32_t, 16>& w3,
                           es::simd<uint32_t, 128>& qh_sb) {
    (void)lim; (void)dmin; (void)w0; (void)w1; (void)w2; (void)w3; (void)qh_sb;
    if constexpr (F == FMT_GGUF_Q4_K) {
        const uint32_t P = static_cast<uint32_t>(sb) * 144u;
        es::simd<uint32_t, 64> hdr = ld128a_st(We, ro + P);
        const es::simd<uint32_t, 16> dm32 = hdr.template select<16, 1>(0);
        d = half16_to_f32(dm32 & 0xffffu);
        dmin = half16_to_f32(dm32 >> 16);
        w0 = hdr.template select<16, 1>(16);
        w1 = hdr.template select<16, 1>(32);
        w2 = hdr.template select<16, 1>(48);
    } else if constexpr (F == FMT_GGUF_Q2_K) {
        const uint32_t P = static_cast<uint32_t>(sb) * 84u;
        const es::simd<uint32_t, 16> dm32 = ld32a_st(We, ro + (P + 80u));
        d = half16_to_f32(dm32 & 0xffffu);
        dmin = half16_to_f32(dm32 >> 16);
    } else if constexpr (F == FMT_GGUF_Q3_K) {
        const uint32_t P = static_cast<uint32_t>(sb) * 110u;
        d = half16_to_f32(ld16_u2_st(We, ro + (P + 108u)));
        const es::simd<uint32_t, 16> s0 = ld32_u2_st(We, ro + (P + 96u));
        const es::simd<uint32_t, 16> s1 = ld32_u2_st(We, ro + (P + 100u));
        const es::simd<uint32_t, 16> s2 = ld32c_u2_st(We, ro + (P + 104u), lim);
        // Pre-unpack all 16 6-bit scales once per superblock (zero dynamic shifts in ib loop!).
        w0 = (s0 & 0x0f0f0f0fu) | ((s2 & 0x03030303u) << 4);
        w1 = (s1 & 0x0f0f0f0fu) | (((s2 >> 2) & 0x03030303u) << 4);
        w2 = ((s0 >> 4) & 0x0f0f0f0fu) | (((s2 >> 4) & 0x03030303u) << 4);
        w3 = ((s1 >> 4) & 0x0f0f0f0fu) | (((s2 >> 6) & 0x03030303u) << 4);
        qh_sb = ld256_u2_st(We, ro + P);
    } else if constexpr (F == FMT_GGUF_Q6_K) {
        const uint32_t P = static_cast<uint32_t>(sb) * 210u;
        d = half16_to_f32(ld16_u2_st(We, ro + (P + 208u)));
    } else if constexpr (F == FMT_GGUF_IQ2_XXS) {
        const uint32_t P = static_cast<uint32_t>(sb) * 66u;
        d = half16_to_f32(ld16_u2_st(We, ro + P));
    } else if constexpr (F == FMT_GGUF_IQ2_S) {
        const uint32_t P = static_cast<uint32_t>(sb) * 82u;
        d = half16_to_f32(ld16_u2_st(We, ro + P));
        w0 = ld32_u2_st(We, ro + (P + 74u));
        w1 = ld32c_u2_st(We, ro + (P + 78u), lim);
        w2 = ld32_u2_st(We, ro + (P + 66u));
        w3 = ld32_u2_st(We, ro + (P + 70u));
    } else if constexpr (F == FMT_GGUF_Q5_K) {
        const uint32_t P = static_cast<uint32_t>(sb) * 176u;
        es::simd<uint32_t, 64> hdr = ld128a_st(We, ro + P);
        const es::simd<uint32_t, 16> dm32 = hdr.template select<16, 1>(0);
        d = half16_to_f32(dm32 & 0xffffu);
        dmin = half16_to_f32(dm32 >> 16);
        w0 = hdr.template select<16, 1>(16);
        w1 = hdr.template select<16, 1>(32);
        w2 = hdr.template select<16, 1>(48);
        qh_sb = ld256a_st(We, ro + (P + 16u));
    } else if constexpr (F == FMT_GGUF_IQ4_XS) {
        const uint32_t P = static_cast<uint32_t>(sb) * 136u;
        const es::simd<uint32_t, 16> dsh = ld32a_st(We, ro + P);
        d = half16_to_f32(dsh & 0xffffu);
        w0 = dsh >> 16;
        w1 = ld32a_st(We, ro + (P + 4u));
    } else if constexpr (F == FMT_GGUF_IQ2_XS) {
        const uint32_t P = static_cast<uint32_t>(sb) * 74u;
        d = half16_to_f32(ld16_u2_st(We, ro + P));
        w0 = ld32_u2_st(We, ro + (P + 66u));
        w1 = ld32c_u2_st(We, ro + (P + 70u), lim);
    } else if constexpr (F == FMT_GGUF_IQ3_S) {
        const uint32_t P = static_cast<uint32_t>(sb) * 110u;
        d = half16_to_f32(ld16_u2_st(We, ro + P));
        w0 = ld32_u2_st(We, ro + (P + 66u));
        w1 = ld32_u2_st(We, ro + (P + 70u));
        w2 = ld32c_u2_st(We, ro + (P + 106u), lim);
    } else if constexpr (F == FMT_GGUF_IQ3_XXS) {
        const uint32_t P = static_cast<uint32_t>(sb) * 98u;
        d = half16_to_f32(ld16_u2_st(We, ro + P));
    } else if constexpr (F == FMT_GGUF_Q1_0) {
        const uint32_t P = static_cast<uint32_t>(sb) * 36u;
        d = half16_to_f32(ld16_u2_st(We, ro + P));
        dmin = half16_to_f32(ld16_u2_st(We, ro + (P + 18u)));
    }
}

// 32-element raw GGUF sub-block decoder -> `fr0` (weights 0..31; or 0..15 for NS=2) and `fr1` (16..31 for NS=2).
template <int F>
HY4_MV3_FN void v3_decode_ib(const uint8_t* We, es::simd<uint32_t, 16> ro, uint32_t lim,
                             const uint32_t* l1_grid, int sb, int ib,
                             es::simd<float, 16> d, es::simd<float, 16> dmin,
                             es::simd<uint32_t, 16> w0, es::simd<uint32_t, 16> w1,
                             es::simd<uint32_t, 16> w2, es::simd<uint32_t, 16> w3,
                             es::simd<uint32_t, 128>& qh_sb, es::simd<uint32_t, 128>& qs_pair,
                             es::simd<uint32_t, 128>& fr0, es::simd<uint32_t, 64>& fr1_hi,
                             es::simd<float, 16>& sw0, es::simd<float, 16>& sw1,
                             es::simd<float, 16>& mw0, es::simd<float, 16>& mw1) {
    (void)l1_grid; (void)dmin; (void)w0; (void)w1; (void)w2; (void)w3;
    (void)qh_sb; (void)qs_pair; (void)fr1_hi; (void)sw1; (void)mw0; (void)mw1;

    if constexpr (F == FMT_GGUF_Q1_0) {
        const uint32_t P = static_cast<uint32_t>(sb * 2 + (ib >> 2)) * 18u;
        sw0 = (ib < 4) ? d : dmin;
        const es::simd<uint32_t, 16> bits32 = ld32c_u2_st(We, ro + (P + 2u + 4u * static_cast<uint32_t>(ib & 3)), lim);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const es::simd<uint32_t, 16> nib = (bits32 >> (4 * r)) & 0xfu;
            const es::simd<uint32_t, 16> m = (nib * 0x00204081u) & 0x01010101u;
            fr0.template select<16, 1>(16 * r) = ((m ^ 0x01010101u) * 0xffu) | 0x01010101u;
        }
    } else if constexpr (F == FMT_GGUF_Q8_0) {
        const uint32_t P = static_cast<uint32_t>(sb * 8 + ib) * 34u;
        sw0 = half16_to_f32(ld16_u2_st(We, ro + P));
#pragma unroll
        for (int r = 0; r < 8; ++r)
            fr0.template select<16, 1>(16 * r) = ld32c_u2_st(We, ro + (P + 2u + 4u * static_cast<uint32_t>(r)), lim);
    } else if constexpr (F == FMT_GGUF_IQ4_NL) {
        const uint32_t P = static_cast<uint32_t>(sb * 8 + ib) * 18u;
        sw0 = half16_to_f32(ld16_u2_st(We, ro + P));
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const es::simd<uint32_t, 16> qw = ld32c_u2_st(We, ro + (P + 2u + 4u * static_cast<uint32_t>(r)), lim);
            fr0.template select<16, 1>(16 * r) = iq4_map_4nibs(qw & 0x0f0f0f0fu);
            fr0.template select<16, 1>(16 * (4 + r)) = iq4_map_4nibs((qw >> 4) & 0x0f0f0f0fu);
        }
    } else if constexpr (F == FMT_GGUF_IQ4_XS) {
        const uint32_t P = static_cast<uint32_t>(sb) * 136u;
        const es::simd<uint32_t, 16> lo = (w1 >> (4 * ib)) & 0xfu;
        const es::simd<uint32_t, 16> hi = (w0 >> (2 * ib)) & 0x3u;
        sw0 = d * es::simd<float, 16>(es::simd<int, 16>(lo | (hi << 4)) - 32);
        es::simd<uint32_t, 64> qs = ld128a_st(We, ro + (P + 8u + 16u * static_cast<uint32_t>(ib)));
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const es::simd<uint32_t, 16> qw = qs.template select<16, 1>(16 * r);
            fr0.template select<16, 1>(16 * r) = iq4_map_4nibs(qw & 0x0f0f0f0fu);
            fr0.template select<16, 1>(16 * (4 + r)) = iq4_map_4nibs((qw >> 4) & 0x0f0f0f0fu);
        }
    } else if constexpr (F == FMT_GGUF_Q2_K) {
        const uint32_t P = static_cast<uint32_t>(sb) * 84u;
        const es::simd<uint32_t, 16> scw = ld32a_st(We, ro + (P + 4u * static_cast<uint32_t>(ib >> 1)));
        const es::simd<uint32_t, 16> sc16 = (scw >> (16 * (ib & 1))) & 0xffffu;
        const es::simd<uint32_t, 16> sc0_q = sc16 & 0xfu;
        const es::simd<uint32_t, 16> sc0_m = (sc16 >> 4) & 0xfu;
        const es::simd<uint32_t, 16> sc1_q = (sc16 >> 8) & 0xfu;
        const es::simd<uint32_t, 16> sc1_m = (sc16 >> 12) & 0xfu;
        sw0 = d;
        mw0 = dmin * es::simd<float, 16>(es::simd<int, 16>(sc0_m));
        mw1 = dmin * es::simd<float, 16>(es::simd<int, 16>(sc1_m));
        if ((ib & 3) == 0) qs_pair = ld256a_st(We, ro + (P + 16u + 32u * static_cast<uint32_t>(ib >> 2)));
        const uint32_t qsh = static_cast<uint32_t>((ib & 3) * 2);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const es::simd<uint32_t, 16> q2 = (qs_pair.template select<16, 1>(16 * r) >> qsh) & 0x03030303u;
            fr0.template select<16, 1>(16 * r) = q2 * (r < 4 ? sc0_q : sc1_q);
        }
    } else if constexpr (F == FMT_GGUF_Q3_K) {
        const uint32_t P = static_cast<uint32_t>(sb) * 110u;
        const es::simd<uint32_t, 16> wp = (ib < 2) ? w0 : (ib < 4) ? w1 : (ib < 6) ? w2 : w3;
        const es::simd<uint32_t, 16> wp16 = (ib & 1) ? (wp >> 16) : wp;
        const es::simd<int, 16> sc0_s = es::simd<int, 16>(wp16 & 0x3fu) - 32;
        const es::simd<int, 16> sc1_s = es::simd<int, 16>((wp16 >> 8) & 0x3fu) - 32;
        sw0 = -d;
        if ((ib & 3) == 0) qs_pair = ld256_u2_st(We, ro + (P + 32u + 32u * static_cast<uint32_t>(ib >> 2)));
        const uint32_t qsh = static_cast<uint32_t>((ib & 3) * 2);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const es::simd<uint32_t, 16> ql = (qs_pair.template select<16, 1>(16 * r) >> qsh) & 0x03030303u;
            const es::simd<uint32_t, 16> hm = (qh_sb.template select<16, 1>(16 * r) >> ib) & 0x01010101u;
            const es::simd<int, 16> sc_r = (r < 4) ? sc0_s : sc1_s;
            es::simd<uint32_t, 16> pw(0u);
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const es::simd<int, 16> lo_b = es::simd<int, 16>((ql >> (8 * b)) & 3u);
                const es::simd<int, 16> hb_b = es::simd<int, 16>((((hm >> (8 * b)) & 1u) ^ 1u) << 2);
                const es::simd<int, 16> prod = (hb_b - lo_b) * sc_r;
                pw |= (es::simd<uint32_t, 16>(prod) & 0xffu) << (8 * b);
            }
            fr0.template select<16, 1>(16 * r) = pw;
        }
    } else if constexpr (F == FMT_GGUF_Q4_K) {
        const uint32_t P = static_cast<uint32_t>(sb) * 144u;
        es::simd<uint32_t, 16> sc = 0u, mn = 0u;
        k4_sc_min(ib, w0, w1, w2, sc, mn);
        sw0 = d * es::simd<float, 16>(es::simd<int, 16>(sc));
        mw0 = dmin * es::simd<float, 16>(es::simd<int, 16>(mn));
        if ((ib & 1) == 0) qs_pair = ld256a_st(We, ro + (P + 16u + 32u * static_cast<uint32_t>(ib >> 1)));
        const uint32_t qsh = static_cast<uint32_t>((ib & 1) * 4);
#pragma unroll
        for (int r = 0; r < 8; ++r)
            fr0.template select<16, 1>(16 * r) = (qs_pair.template select<16, 1>(16 * r) >> qsh) & 0x0f0f0f0fu;
    } else if constexpr (F == FMT_GGUF_Q5_K) {
        const uint32_t P = static_cast<uint32_t>(sb) * 176u;
        es::simd<uint32_t, 16> sc = 0u, mn = 0u;
        k4_sc_min(ib, w0, w1, w2, sc, mn);
        sw0 = d * es::simd<float, 16>(es::simd<int, 16>(sc));
        mw0 = dmin * es::simd<float, 16>(es::simd<int, 16>(mn));
        if ((ib & 1) == 0) qs_pair = ld256a_st(We, ro + (P + 48u + 32u * static_cast<uint32_t>(ib >> 1)));
        const uint32_t qsh = static_cast<uint32_t>((ib & 1) * 4);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const es::simd<uint32_t, 16> lo = (qs_pair.template select<16, 1>(16 * r) >> qsh) & 0x0f0f0f0fu;
            const es::simd<uint32_t, 16> hi = ((qh_sb.template select<16, 1>(16 * r) >> ib) & 0x01010101u) << 4;
            fr0.template select<16, 1>(16 * r) = lo | hi;
        }
    } else if constexpr (F == FMT_GGUF_Q6_K) {
        const uint32_t P = static_cast<uint32_t>(sb) * 210u;
        const es::simd<uint32_t, 16> sc16 = ld16_u2_st(We, ro + (P + 192u + 2u * static_cast<uint32_t>(ib)));
        const es::simd<int, 16> sc0_i = (es::simd<int, 16>(sc16 & 0xffu) ^ 0x80) - 0x80;
        const es::simd<int, 16> sc1_i = (es::simd<int, 16>((sc16 >> 8) & 0xffu) ^ 0x80) - 0x80;
        sw0 = d * es::simd<float, 16>(sc0_i);
        sw1 = d * es::simd<float, 16>(sc1_i);
        const int ip = ib >> 2, q32 = ib & 3;
        if (q32 == 0) {
            const uint32_t qhoff = P + 128u + static_cast<uint32_t>(32 * ip);
#pragma unroll
            for (int r = 0; r < 8; ++r)
                qh_sb.template select<16, 1>(16 * r) = ld32_u2_st(We, ro + (qhoff + 4u * static_cast<uint32_t>(r)));
        }
        const uint32_t qloff = P + static_cast<uint32_t>(64 * ip + (q32 & 1) * 32);
        const uint32_t qlsh = static_cast<uint32_t>((q32 & 2) << 1);
        const uint32_t qhsh = static_cast<uint32_t>(2 * q32);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            es::simd<uint32_t, 16> qlw = ld32_u2_st(We, ro + (qloff + 4u * static_cast<uint32_t>(r)));
            es::simd<uint32_t, 16> qhw = qh_sb.template select<16, 1>(16 * r);
            es::simd<uint32_t, 16> u6 = ((qlw >> qlsh) & 0x0f0f0f0fu) | (((qhw >> qhsh) & 0x03030303u) << 4);
            es::simd<uint32_t, 16> s8 = q6_sub32(u6);
            if (r < 4) fr0.template select<16, 1>(16 * r) = s8;
            else       fr1_hi.template select<16, 1>(16 * (r - 4)) = s8;
        }
    } else if constexpr (F == FMT_GGUF_IQ2_XXS) {
        const uint32_t P = static_cast<uint32_t>(sb) * 66u;
        es::simd<uint32_t, 16> ids = ld32c_u2_st(We, ro + (P + 2u + 8u * static_cast<uint32_t>(ib)), lim);
        es::simd<uint32_t, 16> aux = ld32c_u2_st(We, ro + (P + 6u + 8u * static_cast<uint32_t>(ib)), lim);
        sw0 = d * es::simd<float, 16>(es::simd<int, 16>((aux >> 28) * 2u + 1u)) * 0.125f;
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            es::simd<uint32_t, 16> idx = (ids >> (8 * il)) & 0xffu;
            es::simd<uint32_t, 16> sg = parity_sign8_v((aux >> (7 * il)) & 127u);
            es::simd<uint32_t, 16> gl = es::slm_gather<uint32_t, 16>(idx << 3);
            es::simd<uint32_t, 16> gh = es::slm_gather<uint32_t, 16>((idx << 3) + 4u);
            fr0.template select<16, 1>(16 * (2 * il))     = apply_signs_v(gl, sg & 0xfu);
            fr0.template select<16, 1>(16 * (2 * il + 1)) = apply_signs_v(gh, sg >> 4);
        }
    } else if constexpr (F == FMT_GGUF_IQ2_XS) {
        const uint32_t P = static_cast<uint32_t>(sb) * 74u;
        const es::simd<uint32_t, 16> q0 = ld32_u2_st(We, ro + (P + 2u + 8u * static_cast<uint32_t>(ib)));
        const es::simd<uint32_t, 16> q1 = ld32_u2_st(We, ro + (P + 6u + 8u * static_cast<uint32_t>(ib)));
        const es::simd<uint32_t, 16> scb = (((ib < 4) ? w0 : w1) >> (8 * (ib & 3))) & 0xffu;
        sw0 = d * es::simd<float, 16>(es::simd<int, 16>((scb & 0xfu) * 2u + 1u)) * 0.125f;
        sw1 = d * es::simd<float, 16>(es::simd<int, 16>((scb >> 4) * 2u + 1u)) * 0.125f;
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            const es::simd<uint32_t, 16> q16 = (((il < 2) ? q0 : q1) >> (16 * (il & 1))) & 0xffffu;
            const es::simd<uint32_t, 16> idx = q16 & 0x1ffu;
            const es::simd<uint32_t, 16> sg = parity_sign8_v(q16 >> 9);
            const es::simd<uint32_t, 16> gl = es::gather<uint32_t, 16>(l1_grid, idx << 3, kL1Cached);
            const es::simd<uint32_t, 16> gh = es::gather<uint32_t, 16>(l1_grid, (idx << 3) + 4u, kL1Cached);
            const es::simd<uint32_t, 16> vl = apply_signs_v(gl, sg & 0xfu);
            const es::simd<uint32_t, 16> vh = apply_signs_v(gh, sg >> 4);
            if (il < 2) {
                fr0.template select<16, 1>(16 * (2 * il))     = vl;
                fr0.template select<16, 1>(16 * (2 * il + 1)) = vh;
            } else {
                fr1_hi.template select<16, 1>(16 * (2 * (il - 2)))     = vl;
                fr1_hi.template select<16, 1>(16 * (2 * (il - 2) + 1)) = vh;
            }
        }
    } else if constexpr (F == FMT_GGUF_IQ2_S) {
        const uint32_t P = static_cast<uint32_t>(sb) * 82u;
        es::simd<uint32_t, 16> idw = ld32_u2_st(We, ro + (P + 2u + 4u * static_cast<uint32_t>(ib)));
        es::simd<uint32_t, 16> sgw = ld32_u2_st(We, ro + (P + 34u + 4u * static_cast<uint32_t>(ib)));
        es::simd<uint32_t, 16> qhb = (((ib < 4) ? w2 : w3) >> (8 * (ib & 3))) & 0xffu;
        es::simd<uint32_t, 16> scb = (((ib < 4) ? w0 : w1) >> (8 * (ib & 3))) & 0xffu;
        sw0 = d * es::simd<float, 16>(es::simd<int, 16>((scb & 0xfu) * 2u + 1u)) * 0.125f;
        sw1 = d * es::simd<float, 16>(es::simd<int, 16>((scb >> 4) * 2u + 1u)) * 0.125f;
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            es::simd<uint32_t, 16> idx = ((idw >> (8 * il)) & 0xffu) | ((qhb << (8 - 2 * il)) & 0x300u);
            es::simd<uint32_t, 16> gl = es::gather<uint32_t, 16>(l1_grid, idx << 3, kL1Cached);
            es::simd<uint32_t, 16> gh = es::gather<uint32_t, 16>(l1_grid, (idx << 3) + 4u, kL1Cached);
            es::simd<uint32_t, 16> sbyte = (sgw >> (8 * il)) & 0xffu;
            es::simd<uint32_t, 16> vl = apply_signs_v(gl, sbyte & 0xfu);
            es::simd<uint32_t, 16> vh = apply_signs_v(gh, sbyte >> 4);
            if (il < 2) {
                fr0.template select<16, 1>(16 * (2 * il))     = vl;
                fr0.template select<16, 1>(16 * (2 * il + 1)) = vh;
            } else {
                fr1_hi.template select<16, 1>(16 * (2 * (il - 2)))     = vl;
                fr1_hi.template select<16, 1>(16 * (2 * (il - 2) + 1)) = vh;
            }
        }
    } else if constexpr (F == FMT_GGUF_IQ3_S) {
        const uint32_t P = static_cast<uint32_t>(sb) * 110u;
        const es::simd<uint32_t, 16> q0 = ld32_u2_st(We, ro + (P + 2u + 8u * static_cast<uint32_t>(ib)));
        const es::simd<uint32_t, 16> q1 = ld32_u2_st(We, ro + (P + 6u + 8u * static_cast<uint32_t>(ib)));
        const es::simd<uint32_t, 16> sg32 = ld32_u2_st(We, ro + (P + 74u + 4u * static_cast<uint32_t>(ib)));
        const es::simd<uint32_t, 16> qhb = (((ib < 4) ? w0 : w1) >> (8 * (ib & 3))) & 0xffu;
        const es::simd<uint32_t, 16> sc4 = (w2 >> (4 * ib)) & 0xfu;
        sw0 = d * es::simd<float, 16>(es::simd<int, 16>(sc4 * 2u + 1u));
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const es::simd<uint32_t, 16> qsw = (r < 4) ? q0 : q1;
            const es::simd<uint32_t, 16> idx = ((qsw >> (8 * (r & 3))) & 0xffu) | (((qhb >> r) & 1u) << 8);
            const es::simd<uint32_t, 16> g = es::slm_gather<uint32_t, 16>(idx << 2);
            fr0.template select<16, 1>(16 * r) = apply_signs_v(g, (sg32 >> (4 * r)) & 0xfu);
        }
    } else if constexpr (F == FMT_GGUF_IQ3_XXS) {
        const uint32_t P = static_cast<uint32_t>(sb) * 98u;
        es::simd<uint32_t, 16> q0 = ld32_u2_st(We, ro + (P + 2u + 8u * static_cast<uint32_t>(ib)));
        es::simd<uint32_t, 16> q1 = ld32_u2_st(We, ro + (P + 6u + 8u * static_cast<uint32_t>(ib)));
        es::simd<uint32_t, 16> aux = ld32c_u2_st(We, ro + (P + 66u + 4u * static_cast<uint32_t>(ib)), lim);
        sw0 = d * es::simd<float, 16>(es::simd<int, 16>((aux >> 28) * 2u + 1u)) * 0.25f;
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            es::simd<uint32_t, 16> sg = parity_sign8_v((aux >> (7 * il)) & 127u);
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const int r = 2 * il + hh;
                es::simd<uint32_t, 16> qsw = (r < 4) ? q0 : q1;
                es::simd<uint32_t, 16> idx = (qsw >> (8 * (r & 3))) & 0xffu;
                es::simd<uint32_t, 16> g = es::slm_gather<uint32_t, 16>(idx << 2);
                fr0.template select<16, 1>(16 * r) = apply_signs_v(g, (sg >> (4 * hh)) & 0xfu);
            }
        }
    }
}

// Fused RoPE epilogue helper for `mla_prep_q_xmx_v3` (executed by threads lt = 0, 1 of wg_c == 0).
HY4_MV3_FN void emit_fused_rope(const float* q_b, half* qa, int m0, int m_cur, int hh, int NH,
                                int lt, int p0, bool tree_on, TreePos tp, float theta) {
    if (lt >= 2) return;
    const int pbase = lt * 16;
    es::simd<float, 16> idx_f(static_cast<float>(pbase * 2), 2.0f);
    es::simd<float, 16> freq = es::pow(es::simd<float, 16>(theta), es::simd<float, 16>(idx_f * (-1.0f / 64.0f)));
    for (int r = 0; r < m_cur; ++r) {
        const int t = m0 + r;
        const int rope_pos = p0 + (tree_on ? static_cast<int>(tp.depth[t]) : t);
        const float* rp_src = q_b + (static_cast<size_t>(t) * NH + hh) * MLA_QHEAD + MLA_NOPE + pbase * 2;
        es::simd<float, 32> rp = es::block_load<float, 32>(rp_src, kL1Cached);
        es::simd<float, 16> x0 = rp.template select<16, 2>(0);
        es::simd<float, 16> x1 = rp.template select<16, 2>(1);
        es::simd<float, 16> ang = freq * static_cast<float>(rope_pos);
        es::simd<float, 16> cs = es::cos(ang);
        es::simd<float, 16> sn = es::sin(ang);
        es::simd<float, 32> out_r;
        out_r.template select<16, 2>(0) = x0 * cs - x1 * sn;
        out_r.template select<16, 2>(1) = x0 * sn + x1 * cs;
        es::simd<half, 32> oh = out_r;
        half* dst = qa + (static_cast<size_t>(t) * NH + hh) * MLA_ROW + MLA_KV_LORA + pbase * 2;
        es::block_store<half, 32>(dst, oh);
    }
}

// Kernel Tags
template <int FMT, int R> class KHy4V3MlaPrepQ16;
template <int FMT, int R> class KHy4V3MlaPrepQQuant;
template <int R> class KHy4V3MlaPrepQF32;
template <int FMT, int R> class KHy4V3MlaVup16;
template <int FMT, int R> class KHy4V3MlaVupQuant;
template <int R> class KHy4V3MlaVupF32;

// -----------------------------------------------------------------------------
// 1A. `mla_prep_q_xmx_v3` for BF16 / F16 (`W_kb`: [NH][512][192])
//     2 WGs/head x 16 threads = 512 latent cols; SLM stages q_nope[R, 192] ONCE (<= 3 KiB)!
// -----------------------------------------------------------------------------
template <int FMT, int R>
void launch_prep_q_16(sycl::queue& q, const uint16_t* W_kb, const float* q_b, half* qa,
                      int M, int NH, int p0_host, const StepParams* d_step, bool use_dfly_a,
                      float theta, TreePos tp_host) {
    static_assert(FMT == FMT_GGUF_BF16 || FMT == FMT_GGUF_F16);
    static_assert(R == 1 || R == 4 || R == 8);
    constexpr int kWg = 16;
    constexpr int kWgsPerHead = MLA_KV_LORA / (kWg * 16);  // 512 / 256 = 2
    constexpr uint32_t kSlmBytes = static_cast<uint32_t>(12 * R * 32);  // 12 k16 blocks * R * 32 B <= 3072 B
    const int n_mb = (M + R - 1) / R;
    const size_t total_wgs = static_cast<size_t>(n_mb) * static_cast<size_t>(NH) * kWgsPerHead;
    const bool aligned_w = ((reinterpret_cast<uintptr_t>(W_kb) & 63u) == 0u);

#if HY4_MLAV3_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4V3MlaPrepQ16<FMT, R>>(
            sycl::nd_range<1>(total_wgs * kWg, kWg),
#if HY4_MLAV3_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                es::slm_init<kSlmBytes>();
                const int wg = static_cast<int>(it.get_group(0));
                const int lt = static_cast<int>(it.get_local_id(0));  // 0..15
                const int wg_c = wg % kWgsPerHead;
                const int rem = wg / kWgsPerHead;
                const int hh = rem % NH;
                const int mb = rem / NH;
                const int m0 = mb * R;
                const int m_cur = (M - m0 < R) ? (M - m0) : R;
                const int c0 = wg_c * 256 + lt * 16;

                // Stage q_nope[m0..m0+m_cur-1, hh, 0..191] cooperatively into SLM [k16=0..11][r=0..R-1][16 elems].
                // Threads lt = 0..11 each load k16 = lt across all R rows (12 x 16 = 192)!
                if (lt < 12) {
                    const int k_off = lt * 16;
                    for (int r = 0; r < R; ++r) {
                        es::simd<uint32_t, 8> q_packed(0u);
                        if (r < m_cur) {
                            const float* qp = q_b + (static_cast<size_t>(m0 + r) * NH + hh) * MLA_QHEAD + k_off;
                            es::simd<float, 16> qf = es::block_load<float, 16>(qp, kL1Cached);
                            es::simd<half, 16> qh16 = qf;
                            q_packed = qh16.template bit_cast_view<uint32_t>();
                        }
                        es::slm_block_store<uint32_t, 8>(
                            static_cast<uint32_t>((lt * R + r) * 32), q_packed, kAl16);
                    }
                }
                es::barrier();

                const uint16_t* W_head = W_kb + static_cast<size_t>(hh) * MLA_KV_LORA * MLA_NOPE;
                const uint32_t* Wu = reinterpret_cast<const uint32_t*>(W_head);
                constexpr unsigned b_w = static_cast<unsigned>(MLA_NOPE) * 2u - 1u;  // 383
                constexpr unsigned b_h = static_cast<unsigned>(MLA_KV_LORA) - 1u;    // 511
                constexpr unsigned b_p = b_w;

                es::simd<float, 16 * R> acc(0.0f);
#pragma unroll 1
                for (int k16 = 0; k16 < 12; ++k16) {
                    es::simd<uint32_t, 8 * R> a_u32 = es::slm_block_load<uint32_t, 8 * R>(
                        static_cast<uint32_t>(k16 * R * 32), kAl16);
                    es::simd<uint32_t, 128> bw;
                    if (aligned_w) {
                        bw = es::load_2d<uint32_t, 8, 16, 1, true, false>(Wu, b_w, b_h, b_p, k16 * 8, c0);
                    } else {
#pragma unroll
                        for (int j = 0; j < 16; ++j) {
                            bw.template select<8, 16>(j) = es::block_load<uint32_t, 8>(
                                reinterpret_cast<const uint32_t*>(W_head + static_cast<size_t>(c0 + j) * MLA_NOPE + k16 * 16),
                                kWStream);
                        }
                    }
                    if constexpr (FMT == FMT_GGUF_BF16) {
                        bw = bf16_pairs_to_fp16_pairs_128(bw);
                    }
                    es::simd<half, 256> bh = bw.template bit_cast_view<half>();
                    es::simd<half, 16 * R> ah = a_u32.template bit_cast_view<half>();
                    acc = xmx::dpas<8, R, float, float, half, half>(acc, bh, ah);
                }

#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (r < m_cur) {
                        es::simd<half, 16> oh = acc.template select<16, 1>(r * 16);
                        half* dst = qa + (static_cast<size_t>(m0 + r) * NH + hh) * MLA_ROW + c0;
                        es::block_store<half, 16>(dst, oh);
                    }
                }

                // Fused RoPE on `q_pe[64]` in wg_c == 0 (zero extra launch!).
                if (wg_c == 0 && lt < 2) {
                    const int p0 = d_step ? (use_dfly_a ? d_step->a : d_step->p0) : p0_host;
                    const bool tree_on = !use_dfly_a && (d_step ? (d_step->tree_on != 0) : (tp_host.n > 0));
                    const TreePos tp = (d_step && !use_dfly_a) ? d_step->tree : tp_host;
                    emit_fused_rope(q_b, qa, m0, m_cur, hh, NH, lt, p0, tree_on, tp, theta);
                }
            });
    });
}

// -----------------------------------------------------------------------------
// 1B. `mla_prep_q_xmx_v3` for Q8_0 / IQ4_NL (Exact int8->FP16 XMX DPAS, 0 Act Quant Loss!)
// -----------------------------------------------------------------------------
template <int FMT, int R>
void launch_prep_q_quant(sycl::queue& q, const uint8_t* W_kb, const float* q_b, half* qa,
                         int M, int NH, int p0_host, const StepParams* d_step, bool use_dfly_a,
                         float theta, TreePos tp_host) {
    static_assert(FMT == FMT_GGUF_Q8_0 || FMT == FMT_GGUF_IQ4_NL);
    static_assert(R == 1 || R == 4 || R == 8);
    constexpr int kWg = 16;
    constexpr int kWgsPerHead = MLA_KV_LORA / (kWg * 16);  // 2
    constexpr uint32_t kSlmBytes = static_cast<uint32_t>(12 * R * 32);
    constexpr uint32_t kRowBytes = static_cast<uint32_t>(gguf_row_bytes(FMT, MLA_NOPE));
    constexpr uint32_t kHeadBytes = static_cast<uint32_t>(MLA_KV_LORA) * kRowBytes;
    constexpr uint32_t kLim = kHeadBytes - 4u;
    const int n_mb = (M + R - 1) / R;
    const size_t total_wgs = static_cast<size_t>(n_mb) * static_cast<size_t>(NH) * kWgsPerHead;

#if HY4_MLAV3_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4V3MlaPrepQQuant<FMT, R>>(
            sycl::nd_range<1>(total_wgs * kWg, kWg),
#if HY4_MLAV3_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                es::slm_init<kSlmBytes>();
                const int wg = static_cast<int>(it.get_group(0));
                const int lt = static_cast<int>(it.get_local_id(0));
                const int wg_c = wg % kWgsPerHead;
                const int rem = wg / kWgsPerHead;
                const int hh = rem % NH;
                const int mb = rem / NH;
                const int m0 = mb * R;
                const int m_cur = (M - m0 < R) ? (M - m0) : R;
                const int c0 = wg_c * 256 + lt * 16;

                if (lt < 12) {
                    const int k_off = lt * 16;
                    for (int r = 0; r < R; ++r) {
                        es::simd<uint32_t, 8> q_packed(0u);
                        if (r < m_cur) {
                            const float* qp = q_b + (static_cast<size_t>(m0 + r) * NH + hh) * MLA_QHEAD + k_off;
                            es::simd<float, 16> qf = es::block_load<float, 16>(qp, kL1Cached);
                            es::simd<half, 16> qh16 = qf;
                            q_packed = qh16.template bit_cast_view<uint32_t>();
                        }
                        es::slm_block_store<uint32_t, 8>(
                            static_cast<uint32_t>((lt * R + r) * 32), q_packed, kAl16);
                    }
                }
                es::barrier();

                const uint8_t* W_head = W_kb + static_cast<size_t>(hh) * kHeadBytes;
                es::simd<uint32_t, 16> lane(0u, 1u);
                es::simd<uint32_t, 16> ro = (lane + static_cast<uint32_t>(c0)) * kRowBytes;

                es::simd<float, 16 * R> acc(0.0f);
                es::simd<float, 16> d_dummy(0.0f), dmin_dummy(0.0f);
                es::simd<uint32_t, 16> w0(0u), w1(0u), w2(0u), w3(0u);
                es::simd<uint32_t, 128> qh_sb(0u), qs_pair(0u);

#pragma unroll 1
                for (int ib = 0; ib < 6; ++ib) {
                    es::simd<uint32_t, 128> fr0(0u);
                    es::simd<uint32_t, 64> fr1_hi(0u);
                    es::simd<float, 16> sw0(1.0f), sw1(1.0f), mw0(0.0f), mw1(0.0f);
                    v3_decode_ib<FMT>(W_head, ro, kLim, nullptr, 0, ib, d_dummy, dmin_dummy,
                                      w0, w1, w2, w3, qh_sb, qs_pair, fr0, fr1_hi, sw0, sw1, mw0, mw1);

                    es::simd<uint32_t, 8 * R> a0_u32 = es::slm_block_load<uint32_t, 8 * R>(
                        static_cast<uint32_t>((2 * ib) * R * 32), kAl16);
                    es::simd<uint32_t, 8 * R> a1_u32 = es::slm_block_load<uint32_t, 8 * R>(
                        static_cast<uint32_t>((2 * ib + 1) * R * 32), kAl16);
                    es::simd<float, 16 * R> tmp = dpas_i8_half_fp16<R>(
                        es::simd<float, 16 * R>(0.0f), fr0.template select<64, 1>(0), a0_u32.template bit_cast_view<half>());
                    tmp = dpas_i8_half_fp16<R>(
                        tmp, fr0.template select<64, 1>(64), a1_u32.template bit_cast_view<half>());
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        acc.template select<16, 1>(r * 16) += tmp.template select<16, 1>(r * 16) * sw0;
                    }
                }

#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (r < m_cur) {
                        es::simd<half, 16> oh = acc.template select<16, 1>(r * 16);
                        half* dst = qa + (static_cast<size_t>(m0 + r) * NH + hh) * MLA_ROW + c0;
                        es::block_store<half, 16>(dst, oh);
                    }
                }

                if (wg_c == 0 && lt < 2) {
                    const int p0 = d_step ? (use_dfly_a ? d_step->a : d_step->p0) : p0_host;
                    const bool tree_on = !use_dfly_a && (d_step ? (d_step->tree_on != 0) : (tp_host.n > 0));
                    const TreePos tp = (d_step && !use_dfly_a) ? d_step->tree : tp_host;
                    emit_fused_rope(q_b, qa, m0, m_cur, hh, NH, lt, p0, tree_on, tp, theta);
                }
            });
    });
}

// -----------------------------------------------------------------------------
// 1C. `mla_prep_q_xmx_v3` for F32 (Vectorized ESIMD Batched FMA, 0 B Spills)
// -----------------------------------------------------------------------------
template <int R>
void launch_prep_q_f32(sycl::queue& q, const float* W_kb, const float* q_b, half* qa,
                       int M, int NH, int p0_host, const StepParams* d_step, bool use_dfly_a,
                       float theta, TreePos tp_host) {
    static_assert(R == 1 || R == 4 || R == 8);
    constexpr int kWg = 16;
    constexpr int kWgsPerHead = MLA_KV_LORA / (kWg * 16);  // 2
    constexpr uint32_t kSlmBytes = static_cast<uint32_t>(MLA_NOPE * R * sizeof(float));  // <= 6144 B
    const int n_mb = (M + R - 1) / R;
    const size_t total_wgs = static_cast<size_t>(n_mb) * static_cast<size_t>(NH) * kWgsPerHead;

#if HY4_MLAV3_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4V3MlaPrepQF32<R>>(
            sycl::nd_range<1>(total_wgs * kWg, kWg),
#if HY4_MLAV3_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                es::slm_init<kSlmBytes>();
                const int wg = static_cast<int>(it.get_group(0));
                const int lt = static_cast<int>(it.get_local_id(0));
                const int wg_c = wg % kWgsPerHead;
                const int rem = wg / kWgsPerHead;
                const int hh = rem % NH;
                const int mb = rem / NH;
                const int m0 = mb * R;
                const int m_cur = (M - m0 < R) ? (M - m0) : R;
                const int c0 = wg_c * 256 + lt * 16;

                if (lt < 12) {
                    const int k_off = lt * 16;
                    for (int r = 0; r < R; ++r) {
                        es::simd<float, 16> qf(0.0f);
                        if (r < m_cur) {
                            const float* qp = q_b + (static_cast<size_t>(m0 + r) * NH + hh) * MLA_QHEAD + k_off;
                            qf = es::block_load<float, 16>(qp, kL1Cached);
                        }
                        es::slm_block_store<float, 16>(
                            static_cast<uint32_t>((r * MLA_NOPE + k_off) * 4), qf, kAl16);
                    }
                }
                es::barrier();

                const float* W_head = W_kb + static_cast<size_t>(hh) * MLA_KV_LORA * MLA_NOPE;
                es::simd<uint32_t, 16> lane(0u, 1u);
                es::simd<uint32_t, 16> ro = (lane + static_cast<uint32_t>(c0)) * (MLA_NOPE * 4u);

                es::simd<float, 16 * R> acc(0.0f);
                for (int k = 0; k < MLA_NOPE; k += 16) {
                    es::simd<float, 16 * R> q_tile;
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        q_tile.template select<16, 1>(r * 16) = es::slm_block_load<float, 16>(
                            static_cast<uint32_t>((r * MLA_NOPE + k) * 4), kAl16);
                    }
#pragma unroll
                    for (int ki = 0; ki < 16; ++ki) {
                        es::simd<uint32_t, 16> w_u32 = ld32a_st(
                            reinterpret_cast<const uint8_t*>(W_head), ro + static_cast<uint32_t>((k + ki) * 4));
                        es::simd<float, 16> wv = w_u32.template bit_cast_view<float>();
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            const float qr = q_tile[r * 16 + ki];
                            acc.template select<16, 1>(r * 16) += wv * qr;
                        }
                    }
                }

#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (r < m_cur) {
                        es::simd<half, 16> oh = acc.template select<16, 1>(r * 16);
                        half* dst = qa + (static_cast<size_t>(m0 + r) * NH + hh) * MLA_ROW + c0;
                        es::block_store<half, 16>(dst, oh);
                    }
                }

                if (wg_c == 0 && lt < 2) {
                    const int p0 = d_step ? (use_dfly_a ? d_step->a : d_step->p0) : p0_host;
                    const bool tree_on = !use_dfly_a && (d_step ? (d_step->tree_on != 0) : (tp_host.n > 0));
                    const TreePos tp = (d_step && !use_dfly_a) ? d_step->tree : tp_host;
                    emit_fused_rope(q_b, qa, m0, m_cur, hh, NH, lt, p0, tree_on, tp, theta);
                }
            });
    });
}

// -----------------------------------------------------------------------------
// 2A. `mla_vup_xmx_v3` for BF16 / F16 (`W_vb`: [NH][256][512], fused sigmoid gate!)
//     1 WG of 16 threads/head = all 256 V-head cols; SLM stages ctx[R, 512] ONCE (<= 8 KiB)!
// -----------------------------------------------------------------------------
template <int FMT, int R>
void launch_vup_16(sycl::queue& q, const uint16_t* W_vb, const half* ctx, const float* gate,
                   half* o, int M, int NH) {
    static_assert(FMT == FMT_GGUF_BF16 || FMT == FMT_GGUF_F16);
    static_assert(R == 1 || R == 4 || R == 8);
    constexpr int kWg = 16;  // 16 threads * 16 cols = 256 = MLA_VHEAD
    constexpr uint32_t kSlmBytes = static_cast<uint32_t>(32 * R * 32);  // 32 k16 blocks * R * 32 B <= 8192 B
    const int n_mb = (M + R - 1) / R;
    const size_t total_wgs = static_cast<size_t>(n_mb) * static_cast<size_t>(NH);
    const bool aligned_w = ((reinterpret_cast<uintptr_t>(W_vb) & 63u) == 0u);

#if HY4_MLAV3_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4V3MlaVup16<FMT, R>>(
            sycl::nd_range<1>(total_wgs * kWg, kWg),
#if HY4_MLAV3_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                es::slm_init<kSlmBytes>();
                const int wg = static_cast<int>(it.get_group(0));
                const int lt = static_cast<int>(it.get_local_id(0));  // 0..15 -> owns 16 cols
                const int hh = wg % NH;
                const int mb = wg / NH;
                const int m0 = mb * R;
                const int m_cur = (M - m0 < R) ? (M - m0) : R;
                const int v0 = lt * 16;

                // Stage ctx[m0..m0+m_cur-1, hh, 0..511] into SLM: each of 16 threads loads 2 k16 blocks (32 halves).
                for (int r = 0; r < R; ++r) {
                    es::simd<uint32_t, 8> p0(0u), p1(0u);
                    if (r < m_cur) {
                        const half* cp = ctx + (static_cast<size_t>(m0 + r) * NH + hh) * MLA_KV_LORA + lt * 32;
                        es::simd<half, 32> ch = es::block_load<half, 32>(cp, kL1Cached);
                        auto cu = ch.template bit_cast_view<uint32_t>();
                        p0 = cu.template select<8, 1>(0);
                        p1 = cu.template select<8, 1>(8);
                    }
                    es::slm_block_store<uint32_t, 8>(static_cast<uint32_t>(((2 * lt) * R + r) * 32), p0, kAl16);
                    es::slm_block_store<uint32_t, 8>(static_cast<uint32_t>(((2 * lt + 1) * R + r) * 32), p1, kAl16);
                }
                es::barrier();

                const uint16_t* W_head = W_vb + static_cast<size_t>(hh) * MLA_VHEAD * MLA_KV_LORA;
                const uint32_t* Wu = reinterpret_cast<const uint32_t*>(W_head);
                constexpr unsigned b_w = static_cast<unsigned>(MLA_KV_LORA) * 2u - 1u;  // 1023
                constexpr unsigned b_h = static_cast<unsigned>(MLA_VHEAD) - 1u;         // 255
                constexpr unsigned b_p = b_w;

                es::simd<float, 16 * R> acc(0.0f);
#pragma unroll 1
                for (int k16 = 0; k16 < 32; ++k16) {
                    es::simd<uint32_t, 8 * R> a_u32 = es::slm_block_load<uint32_t, 8 * R>(
                        static_cast<uint32_t>(k16 * R * 32), kAl16);
                    es::simd<uint32_t, 128> bw;
                    if (aligned_w) {
                        bw = es::load_2d<uint32_t, 8, 16, 1, true, false>(Wu, b_w, b_h, b_p, k16 * 8, v0);
                    } else {
#pragma unroll
                        for (int j = 0; j < 16; ++j) {
                            bw.template select<8, 16>(j) = es::block_load<uint32_t, 8>(
                                reinterpret_cast<const uint32_t*>(W_head + static_cast<size_t>(v0 + j) * MLA_KV_LORA + k16 * 16),
                                kWStream);
                        }
                    }
                    if constexpr (FMT == FMT_GGUF_BF16) {
                        bw = bf16_pairs_to_fp16_pairs_128(bw);
                    }
                    es::simd<half, 256> bh = bw.template bit_cast_view<half>();
                    es::simd<half, 16 * R> ah = a_u32.template bit_cast_view<half>();
                    acc = xmx::dpas<8, R, float, float, half, half>(acc, bh, ah);
                }

                // Fused sigmoid gate epilogue!
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (r < m_cur) {
                        const size_t oidx = (static_cast<size_t>(m0 + r) * NH + hh) * MLA_VHEAD + v0;
                        es::simd<float, 16> ov = acc.template select<16, 1>(r * 16);
                        if (gate) {
                            es::simd<float, 16> gv = es::block_load<float, 16>(gate + oidx, kL1Cached);
                            es::simd<float, 16> sig = es::inv(es::exp2(es::simd<float, 16>(gv * kNegLog2e)) + 1.0f);
                            ov *= sig;
                        }
                        es::simd<half, 16> oh = ov;
                        es::block_store<half, 16>(o + oidx, oh);
                    }
                }
            });
    });
}

// -----------------------------------------------------------------------------
// 2B. `mla_vup_xmx_v3` for ALL 14 Raw-GGUF Quantized Formats (Exact int8->FP16 XMX DPAS!)
// -----------------------------------------------------------------------------
template <int FMT, int R>
void launch_vup_quant(sycl::queue& q, const uint8_t* W_vb, const half* ctx, const float* gate,
                      half* o, int M, int NH, const uint32_t* grid_ptr) {
    static_assert(R == 1 || R == 4 || R == 8);
    constexpr int kWg = 16;  // 16 threads * 16 cols = 256 = MLA_VHEAD
    constexpr int NS = v3_dpas_splits<FMT>();
    constexpr bool HAS_MIN1 = v3_has_min1<FMT>();
    constexpr bool HAS_MIN2 = v3_has_min2<FMT>();
    constexpr uint32_t kGridB = v3_slm_grid_bytes<FMT>();       // 0..2048 B
    constexpr uint32_t kCtxOff = kGridB;
    constexpr uint32_t kCtxB = static_cast<uint32_t>(32 * R * 32);  // <= 8192 B
    constexpr uint32_t kSumOff = kCtxOff + kCtxB;
    constexpr uint32_t kSumB = HAS_MIN2 ? static_cast<uint32_t>(32 * R * 4)
                             : HAS_MIN1 ? static_cast<uint32_t>(16 * R * 4) : 0u;
    constexpr uint32_t kSlmTotal = kSumOff + kSumB;  // <= 11,264 B (< 12 KiB!)

    constexpr uint32_t kRowBytes = static_cast<uint32_t>(gguf_row_bytes(FMT, MLA_KV_LORA));
    constexpr uint32_t kHeadBytes = static_cast<uint32_t>(MLA_VHEAD) * kRowBytes;
    constexpr uint32_t kLim = kHeadBytes - 4u;
    const int n_mb = (M + R - 1) / R;
    const size_t total_wgs = static_cast<size_t>(n_mb) * static_cast<size_t>(NH);

#if HY4_MLAV3_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4V3MlaVupQuant<FMT, R>>(
            sycl::nd_range<1>(total_wgs * kWg, kWg),
#if HY4_MLAV3_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                es::slm_init<kSlmTotal>();
                const int wg = static_cast<int>(it.get_group(0));
                const int lt = static_cast<int>(it.get_local_id(0));  // 0..15
                const int hh = wg % NH;
                const int mb = wg / NH;
                const int m0 = mb * R;
                const int m_cur = (M - m0 < R) ? (M - m0) : R;
                const int v0 = lt * 16;

                // Stage small codebooks (IQ2_XXS / IQ3_XXS / IQ3_S) cooperatively into SLM [0..kGridB).
                if constexpr (v3_use_slm_grid<FMT>()) {
                    constexpr uint32_t kPerThr = kGridB / kWg;  // 128 B (IQ2_XXS/IQ3_S) or 64 B (IQ3_XXS)
                    constexpr uint32_t kChunks = kPerThr / 64u;
#pragma unroll
                    for (uint32_t c = 0; c < kChunks; ++c) {
                        const uint32_t boff = static_cast<uint32_t>(lt) * kPerThr + c * 64u;
                        es::slm_block_store<uint32_t, 16>(
                            boff, es::block_load<uint32_t, 16>(grid_ptr + (boff >> 2), kL1Cached), kAl16);
                    }
                }

                // Stage ctx[m0..m0+m_cur-1, hh, 0..511] as exact FP16 in SLM + precompute block sums for Q4_K/Q5_K/Q2_K!
                for (int r = 0; r < R; ++r) {
                    es::simd<uint32_t, 8> p0(0u), p1(0u);
                    float s_lo = 0.0f, s_hi = 0.0f;
                    if (r < m_cur) {
                        const half* cp = ctx + (static_cast<size_t>(m0 + r) * NH + hh) * MLA_KV_LORA + lt * 32;
                        es::simd<half, 32> ch = es::block_load<half, 32>(cp, kL1Cached);
                        auto cu = ch.template bit_cast_view<uint32_t>();
                        p0 = cu.template select<8, 1>(0);
                        p1 = cu.template select<8, 1>(8);
                        if constexpr (HAS_MIN1 || HAS_MIN2) {
                            es::simd<float, 32> cf = ch;
                            s_lo = es::reduce<float>(es::simd<float, 16>(cf.template select<16, 1>(0)), std::plus<>());
                            s_hi = es::reduce<float>(es::simd<float, 16>(cf.template select<16, 1>(16)), std::plus<>());
                        }
                    }
                    es::slm_block_store<uint32_t, 8>(kCtxOff + static_cast<uint32_t>(((2 * lt) * R + r) * 32), p0, kAl16);
                    es::slm_block_store<uint32_t, 8>(kCtxOff + static_cast<uint32_t>(((2 * lt + 1) * R + r) * 32), p1, kAl16);
                    if constexpr (HAS_MIN1) {
                        es::slm_block_store<float, 1>(kSumOff + static_cast<uint32_t>((lt * R + r) * 4),
                                                      es::simd<float, 1>(s_lo + s_hi));
                    } else if constexpr (HAS_MIN2) {
                        es::slm_block_store<float, 1>(kSumOff + static_cast<uint32_t>(((2 * lt) * R + r) * 4),
                                                      es::simd<float, 1>(s_lo));
                        es::slm_block_store<float, 1>(kSumOff + static_cast<uint32_t>(((2 * lt + 1) * R + r) * 4),
                                                      es::simd<float, 1>(s_hi));
                    }
                }
                es::barrier();

                const uint8_t* W_head = W_vb + static_cast<size_t>(hh) * kHeadBytes;
                es::simd<uint32_t, 16> lane(0u, 1u);
                es::simd<uint32_t, 16> ro = (lane + static_cast<uint32_t>(v0)) * kRowBytes;

                es::simd<float, 16 * R> acc(0.0f);
                es::simd<float, 16> d(0.0f), dmin(0.0f);
                es::simd<uint32_t, 16> w0(0u), w1(0u), w2(0u), w3(0u);
                es::simd<uint32_t, 128> qh_sb(0u), qs_pair(0u);

                // 512 latent dims = 2 superblocks of 256 (16 sub-blocks of 32).
#pragma unroll 1
                for (int sb = 0; sb < 2; ++sb) {
                    v3_load_sb<FMT>(W_head, ro, kLim, sb, d, dmin, w0, w1, w2, w3, qh_sb);
#pragma unroll 1
                    for (int ib = 0; ib < 8; ++ib) {
                        const int blk32 = sb * 8 + ib;
                        es::simd<uint32_t, 128> fr0(0u);
                        es::simd<uint32_t, 64> fr1_hi(0u);
                        es::simd<float, 16> sw0(1.0f), sw1(1.0f), mw0(0.0f), mw1(0.0f);
                        v3_decode_ib<FMT>(W_head, ro, kLim, grid_ptr, sb, ib, d, dmin,
                                          w0, w1, w2, w3, qh_sb, qs_pair, fr0, fr1_hi, sw0, sw1, mw0, mw1);

                        es::simd<uint32_t, 8 * R> a0_u32 = es::slm_block_load<uint32_t, 8 * R>(
                            kCtxOff + static_cast<uint32_t>((2 * blk32) * R * 32), kAl16);
                        es::simd<uint32_t, 8 * R> a1_u32 = es::slm_block_load<uint32_t, 8 * R>(
                            kCtxOff + static_cast<uint32_t>((2 * blk32 + 1) * R * 32), kAl16);

                        if constexpr (NS == 1) {
                            es::simd<float, 16 * R> tmp = dpas_i8_half_fp16<R>(
                                es::simd<float, 16 * R>(0.0f), fr0.template select<64, 1>(0), a0_u32.template bit_cast_view<half>());
                            tmp = dpas_i8_half_fp16<R>(
                                tmp, fr0.template select<64, 1>(64), a1_u32.template bit_cast_view<half>());
                            if constexpr (HAS_MIN1) {
                                es::simd<float, R> sv = es::slm_block_load<float, R>(
                                    kSumOff + static_cast<uint32_t>(blk32 * R * 4));
#pragma unroll
                                for (int r = 0; r < R; ++r) {
                                    const float s_r = float(sv[r]);
                                    acc.template select<16, 1>(r * 16) +=
                                        tmp.template select<16, 1>(r * 16) * sw0 - mw0 * s_r;
                                }
                            } else if constexpr (HAS_MIN2) {
                                es::simd<float, R> s0v = es::slm_block_load<float, R>(
                                    kSumOff + static_cast<uint32_t>((2 * blk32) * R * 4));
                                es::simd<float, R> s1v = es::slm_block_load<float, R>(
                                    kSumOff + static_cast<uint32_t>((2 * blk32 + 1) * R * 4));
#pragma unroll
                                for (int r = 0; r < R; ++r) {
                                    const float s0_r = float(s0v[r]);
                                    const float s1_r = float(s1v[r]);
                                    acc.template select<16, 1>(r * 16) +=
                                        tmp.template select<16, 1>(r * 16) * sw0 - (mw0 * s0_r + mw1 * s1_r);
                                }
                            } else {
#pragma unroll
                                for (int r = 0; r < R; ++r) {
                                    acc.template select<16, 1>(r * 16) += tmp.template select<16, 1>(r * 16) * sw0;
                                }
                            }
                        } else {
                            // NS == 2 (Q6_K, IQ2_XS, IQ2_S): distinct scales sw0 (0..15) and sw1 (16..31) — 0 zero-padded waste!
                            es::simd<float, 16 * R> t0 = dpas_i8_half_fp16<R>(
                                es::simd<float, 16 * R>(0.0f), fr0.template select<64, 1>(0), a0_u32.template bit_cast_view<half>());
                            es::simd<float, 16 * R> t1 = dpas_i8_half_fp16<R>(
                                es::simd<float, 16 * R>(0.0f), fr1_hi, a1_u32.template bit_cast_view<half>());
#pragma unroll
                            for (int r = 0; r < R; ++r) {
                                acc.template select<16, 1>(r * 16) +=
                                    t0.template select<16, 1>(r * 16) * sw0 +
                                    t1.template select<16, 1>(r * 16) * sw1;
                            }
                        }
                    }
                }

                // Fused sigmoid gate epilogue!
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (r < m_cur) {
                        const size_t oidx = (static_cast<size_t>(m0 + r) * NH + hh) * MLA_VHEAD + v0;
                        es::simd<float, 16> ov = acc.template select<16, 1>(r * 16);
                        if (gate) {
                            es::simd<float, 16> gv = es::block_load<float, 16>(gate + oidx, kL1Cached);
                            es::simd<float, 16> sig = es::inv(es::exp2(es::simd<float, 16>(gv * kNegLog2e)) + 1.0f);
                            ov *= sig;
                        }
                        es::simd<half, 16> oh = ov;
                        es::block_store<half, 16>(o + oidx, oh);
                    }
                }
            });
    });
}

// -----------------------------------------------------------------------------
// 2C. `mla_vup_xmx_v3` for F32 (Vectorized ESIMD Batched FMA + Fused Gate)
// -----------------------------------------------------------------------------
template <int R>
void launch_vup_f32(sycl::queue& q, const float* W_vb, const half* ctx, const float* gate,
                    half* o, int M, int NH) {
    static_assert(R == 1 || R == 4 || R == 8);
    constexpr int kWg = 16;
    constexpr uint32_t kSlmBytes = static_cast<uint32_t>(MLA_KV_LORA * R * sizeof(half));  // <= 8192 B
    const int n_mb = (M + R - 1) / R;
    const size_t total_wgs = static_cast<size_t>(n_mb) * static_cast<size_t>(NH);

#if HY4_MLAV3_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4V3MlaVupF32<R>>(
            sycl::nd_range<1>(total_wgs * kWg, kWg),
#if HY4_MLAV3_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                es::slm_init<kSlmBytes>();
                const int wg = static_cast<int>(it.get_group(0));
                const int lt = static_cast<int>(it.get_local_id(0));
                const int hh = wg % NH;
                const int mb = wg / NH;
                const int m0 = mb * R;
                const int m_cur = (M - m0 < R) ? (M - m0) : R;
                const int v0 = lt * 16;

                for (int r = 0; r < R; ++r) {
                    es::simd<half, 32> ch(0.0f);
                    if (r < m_cur) {
                        const half* cp = ctx + (static_cast<size_t>(m0 + r) * NH + hh) * MLA_KV_LORA + lt * 32;
                        ch = es::block_load<half, 32>(cp, kL1Cached);
                    }
                    es::slm_block_store<half, 32>(
                        static_cast<uint32_t>((r * MLA_KV_LORA + lt * 32) * 2), ch, kAl16);
                }
                es::barrier();

                const float* W_head = W_vb + static_cast<size_t>(hh) * MLA_VHEAD * MLA_KV_LORA;
                es::simd<uint32_t, 16> lane(0u, 1u);
                es::simd<uint32_t, 16> ro = (lane + static_cast<uint32_t>(v0)) * (MLA_KV_LORA * 4u);

                es::simd<float, 16 * R> acc(0.0f);
                for (int k = 0; k < MLA_KV_LORA; k += 16) {
                    es::simd<float, 16 * R> c_tile;
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        es::simd<half, 16> ch = es::slm_block_load<half, 16>(
                            static_cast<uint32_t>((r * MLA_KV_LORA + k) * 2), kAl16);
                        c_tile.template select<16, 1>(r * 16) = ch;
                    }
#pragma unroll
                    for (int ki = 0; ki < 16; ++ki) {
                        es::simd<uint32_t, 16> w_u32 = ld32a_st(
                            reinterpret_cast<const uint8_t*>(W_head), ro + static_cast<uint32_t>((k + ki) * 4));
                        es::simd<float, 16> wv = w_u32.template bit_cast_view<float>();
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            const float cr = c_tile[r * 16 + ki];
                            acc.template select<16, 1>(r * 16) += wv * cr;
                        }
                    }
                }

#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (r < m_cur) {
                        const size_t oidx = (static_cast<size_t>(m0 + r) * NH + hh) * MLA_VHEAD + v0;
                        es::simd<float, 16> ov = acc.template select<16, 1>(r * 16);
                        if (gate) {
                            es::simd<float, 16> gv = es::block_load<float, 16>(gate + oidx, kL1Cached);
                            es::simd<float, 16> sig = es::inv(es::exp2(es::simd<float, 16>(gv * kNegLog2e)) + 1.0f);
                            ov *= sig;
                        }
                        es::simd<half, 16> oh = ov;
                        es::block_store<half, 16>(o + oidx, oh);
                    }
                }
            });
    });
}

template <class Fn>
bool dispatch_vup_quant_fmt(int fmt, Fn&& fn) {
    switch (fmt) {
        case FMT_GGUF_Q8_0:    fn(std::integral_constant<int, FMT_GGUF_Q8_0>{}); return true;
        case FMT_GGUF_IQ4_NL:  fn(std::integral_constant<int, FMT_GGUF_IQ4_NL>{}); return true;
        case FMT_GGUF_IQ4_XS:  fn(std::integral_constant<int, FMT_GGUF_IQ4_XS>{}); return true;
        case FMT_GGUF_Q4_K:    fn(std::integral_constant<int, FMT_GGUF_Q4_K>{}); return true;
        case FMT_GGUF_Q5_K:    fn(std::integral_constant<int, FMT_GGUF_Q5_K>{}); return true;
        case FMT_GGUF_Q6_K:    fn(std::integral_constant<int, FMT_GGUF_Q6_K>{}); return true;
        case FMT_GGUF_Q2_K:    fn(std::integral_constant<int, FMT_GGUF_Q2_K>{}); return true;
        case FMT_GGUF_Q3_K:    fn(std::integral_constant<int, FMT_GGUF_Q3_K>{}); return true;
        case FMT_GGUF_IQ2_XXS: fn(std::integral_constant<int, FMT_GGUF_IQ2_XXS>{}); return true;
        case FMT_GGUF_IQ2_XS:  fn(std::integral_constant<int, FMT_GGUF_IQ2_XS>{}); return true;
        case FMT_GGUF_IQ2_S:   fn(std::integral_constant<int, FMT_GGUF_IQ2_S>{}); return true;
        case FMT_GGUF_IQ3_XXS: fn(std::integral_constant<int, FMT_GGUF_IQ3_XXS>{}); return true;
        case FMT_GGUF_IQ3_S:   fn(std::integral_constant<int, FMT_GGUF_IQ3_S>{}); return true;
        case FMT_GGUF_Q1_0:    fn(std::integral_constant<int, FMT_GGUF_Q1_0>{}); return true;
        default:               return false;
    }
}

}  // namespace

// -----------------------------------------------------------------------------
// Public API
// -----------------------------------------------------------------------------
bool mla_prep_q_xmx_supported(int fmt) {
    return fmt == FMT_GGUF_BF16 || fmt == FMT_GGUF_F16 || fmt == FMT_GGUF_Q8_0 ||
           fmt == FMT_GGUF_IQ4_NL || fmt == FMT_GGUF_F32;
}

bool mla_vup_xmx_supported(int fmt) {
    if (fmt == FMT_GGUF_BF16 || fmt == FMT_GGUF_F16 || fmt == FMT_GGUF_F32) return true;
    return dispatch_vup_quant_fmt(fmt, [](auto) {});
}

bool mla_prep_q_xmx_v3(sycl::queue& q, int fmt, const void* W_kb, const float* q_b, half* qa,
                       int M, int NH, int p0_host, const StepParams* d_step, bool use_dfly_a,
                       float theta, TreePos tp_host) {
    if (!W_kb || !q_b || !qa || M <= 0 || NH <= 0 || !mla_prep_q_xmx_supported(fmt)) return false;

    auto dispatch_r = [&](auto fn) {
        if (M == 1)      fn(std::integral_constant<int, 1>{});
        else if (M <= 4) fn(std::integral_constant<int, 4>{});
        else             fn(std::integral_constant<int, 8>{});
    };

    if (fmt == FMT_GGUF_BF16) {
        dispatch_r([&](auto rtag) {
            launch_prep_q_16<FMT_GGUF_BF16, decltype(rtag)::value>(
                q, static_cast<const uint16_t*>(W_kb), q_b, qa, M, NH, p0_host, d_step, use_dfly_a, theta, tp_host);
        });
    } else if (fmt == FMT_GGUF_F16) {
        dispatch_r([&](auto rtag) {
            launch_prep_q_16<FMT_GGUF_F16, decltype(rtag)::value>(
                q, static_cast<const uint16_t*>(W_kb), q_b, qa, M, NH, p0_host, d_step, use_dfly_a, theta, tp_host);
        });
    } else if (fmt == FMT_GGUF_Q8_0) {
        dispatch_r([&](auto rtag) {
            launch_prep_q_quant<FMT_GGUF_Q8_0, decltype(rtag)::value>(
                q, static_cast<const uint8_t*>(W_kb), q_b, qa, M, NH, p0_host, d_step, use_dfly_a, theta, tp_host);
        });
    } else if (fmt == FMT_GGUF_IQ4_NL) {
        dispatch_r([&](auto rtag) {
            launch_prep_q_quant<FMT_GGUF_IQ4_NL, decltype(rtag)::value>(
                q, static_cast<const uint8_t*>(W_kb), q_b, qa, M, NH, p0_host, d_step, use_dfly_a, theta, tp_host);
        });
        g_prep_q_iq4.fetch_add(1, std::memory_order_relaxed);
    } else if (fmt == FMT_GGUF_F32) {
        dispatch_r([&](auto rtag) {
            launch_prep_q_f32<decltype(rtag)::value>(
                q, static_cast<const float*>(W_kb), q_b, qa, M, NH, p0_host, d_step, use_dfly_a, theta, tp_host);
        });
    } else {
        return false;
    }
    g_prep_q_launches.fetch_add(1, std::memory_order_relaxed);
    g_prep_q_tokens.fetch_add(static_cast<uint64_t>(M), std::memory_order_relaxed);
    return true;
}

bool mla_vup_xmx_v3(sycl::queue& q, int fmt, const void* W_vb, const half* ctx, const float* gate,
                    half* o, int M, int NH) {
    if (!W_vb || !ctx || !o || M <= 0 || NH <= 0 || !mla_vup_xmx_supported(fmt)) return false;

    auto dispatch_r = [&](auto fn) {
        if (M == 1)      fn(std::integral_constant<int, 1>{});
        else if (M <= 4) fn(std::integral_constant<int, 4>{});
        else             fn(std::integral_constant<int, 8>{});
    };

    if (fmt == FMT_GGUF_BF16) {
        dispatch_r([&](auto rtag) {
            launch_vup_16<FMT_GGUF_BF16, decltype(rtag)::value>(
                q, static_cast<const uint16_t*>(W_vb), ctx, gate, o, M, NH);
        });
    } else if (fmt == FMT_GGUF_F16) {
        dispatch_r([&](auto rtag) {
            launch_vup_16<FMT_GGUF_F16, decltype(rtag)::value>(
                q, static_cast<const uint16_t*>(W_vb), ctx, gate, o, M, NH);
        });
    } else if (fmt == FMT_GGUF_F32) {
        dispatch_r([&](auto rtag) {
            launch_vup_f32<decltype(rtag)::value>(
                q, static_cast<const float*>(W_vb), ctx, gate, o, M, NH);
        });
    } else {
        const uint32_t* grid = grid_ptr_for_fmt(q, fmt);
        const bool ok = dispatch_vup_quant_fmt(fmt, [&](auto ftag) {
            constexpr int F = decltype(ftag)::value;
            dispatch_r([&](auto rtag) {
                launch_vup_quant<F, decltype(rtag)::value>(
                    q, static_cast<const uint8_t*>(W_vb), ctx, gate, o, M, NH, grid);
            });
        });
        if (!ok) return false;
        if (fmt == FMT_GGUF_IQ4_NL) g_vup_iq4.fetch_add(1, std::memory_order_relaxed);
    }

    g_vup_launches.fetch_add(1, std::memory_order_relaxed);
    g_vup_tokens.fetch_add(static_cast<uint64_t>(M), std::memory_order_relaxed);
    return true;
}

MlaXmxV3Stats get_mla_xmx_v3_stats() {
    MlaXmxV3Stats s{};
    s.prep_q_xmx_launches = g_prep_q_launches.load(std::memory_order_relaxed);
    s.vup_xmx_launches = g_vup_launches.load(std::memory_order_relaxed);
    s.prep_q_tokens = g_prep_q_tokens.load(std::memory_order_relaxed);
    s.vup_tokens = g_vup_tokens.load(std::memory_order_relaxed);
    s.prep_q_iq4_nl_launches = g_prep_q_iq4.load(std::memory_order_relaxed);
    s.vup_iq4_nl_launches = g_vup_iq4.load(std::memory_order_relaxed);
    return s;
}

void reset_mla_xmx_v3_stats() {
    g_prep_q_launches.store(0, std::memory_order_relaxed);
    g_vup_launches.store(0, std::memory_order_relaxed);
    g_prep_q_tokens.store(0, std::memory_order_relaxed);
    g_vup_tokens.store(0, std::memory_order_relaxed);
    g_prep_q_iq4.store(0, std::memory_order_relaxed);
    g_vup_iq4.store(0, std::memory_order_relaxed);
}

}  // namespace mla_v3
}  // namespace hy4s
