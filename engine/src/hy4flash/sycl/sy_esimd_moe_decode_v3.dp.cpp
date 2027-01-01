// SPDX-License-Identifier: MIT
// sy_esimd_moe_decode_v3.dp.cpp - Intel Arc Pro B70 / Battlemage (Xe2 bmg-g31 / bmg-g21) GRF128 0-Spill
// Dedicated MT=1 K-Split Raw-GGUF Decode/Verify ESIMD MoE Engine (`dpas<8, 1|2|4|8>`).
//
// Key improvements over prefill-reused `moe_decode_raw_v2` (`sy_esimd_moe_v2.dp.cpp:1564-1750`):
//   1. Adaptive MT=1 DPAS (`dpas<8, 1|2|4|8>`) selected dynamically per expert job `jb.ntok` -> kills
//      90%-96.9% padded 32-row DPAS waste on M=1 decode and M=2..8 DFly2.1 verify!
//   2. In-WG 2-way K-split (`KS=2`) over K=1536 (6 superblocks -> 3 superblocks/thread) with deterministic
//      SLM reduction (`half0 + half1`) -> 2x thread occupancy at M=1, ZERO extra launches, ZERO atomics!
//   3. Zero SLM activation double-buffering & zero K-loop barriers: cold raw-GGUF weights stream via
//      `L1=streaming, L2=cached` while compact Q8_1 token activations (<= 16 KiB) stay hot in L1!
//   4. Fused `prep_resident_jobs_and_quant_v3` eliminates `DecPrep` & `DecPack` (7 -> 4 total launches/layer,
//      3 MoE compute launches: GuFused -> Down -> Deterministic Scatter).
//   5. Strict 0 B Xe2 register spills @ GRF128 across ALL 14 raw-GGUF formats; 0-ULP M=1 == M=2..8 parity!
//   6. 100% cleanroom Strata implementation; 100% WDDM command_graph safe.

#include "sy_esimd_moe_decode_v3.dp.hpp"
#include "sy_gguf_tables.hpp"

#include <sycl/ext/intel/esimd.hpp>
#if __has_include(<sycl/ext/intel/experimental/grf_size_properties.hpp>)
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#define HY4_MOEV3_GRF_PROP 1
#else
#define HY4_MOEV3_GRF_PROP 0
#endif

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <type_traits>

namespace hy4s {
namespace xe2_v3 {
namespace {

namespace es = sycl::ext::intel::esimd;
namespace sx = sycl::ext::oneapi::experimental;
namespace xmx = sycl::ext::intel::esimd::xmx;

#define HY4_DV3_FN inline __attribute__((always_inline)) SYCL_ESIMD_FUNCTION

constexpr int kBiasBits = 0x4B400000;
constexpr float kBiasVal = 12582912.0f;
constexpr float kNegLog2e = -1.44269504f;
constexpr auto kAl16 = sx::properties{es::alignment<16>};
constexpr sx::properties kWStream{
    es::cache_hint_L1<es::cache_hint::streaming>,
    es::cache_hint_L2<es::cache_hint::cached>,
    es::alignment<4>};
constexpr sx::properties kActCached{
    es::cache_hint_L1<es::cache_hint::cached>,
    es::cache_hint_L2<es::cache_hint::cached>,
    es::alignment<4>};

std::atomic<uint64_t> g_prep_quant_fused{0};
std::atomic<uint64_t> g_decode_v3_calls{0};
std::atomic<uint64_t> g_gu_fused_ks2{0};
std::atomic<uint64_t> g_gu_mixed_ks2{0};
std::atomic<uint64_t> g_dn_ks2{0};
std::atomic<uint64_t> g_scatter_v3{0};
std::atomic<uint64_t> g_r1_calls{0};
std::atomic<uint64_t> g_r4_calls{0};
std::atomic<uint64_t> g_r8_calls{0};

// -----------------------------------------------------------------------------
// Format Metadata & Streaming Raw-GGUF Primitives
// -----------------------------------------------------------------------------
template <int F>
constexpr int v3_blk_bytes() {
    if constexpr (F == FMT_GGUF_Q1_0) return 18;
    else if constexpr (F == FMT_GGUF_IQ2_XXS) return 66;
    else if constexpr (F == FMT_GGUF_IQ2_XS) return 74;
    else if constexpr (F == FMT_GGUF_IQ2_S) return 82;
    else if constexpr (F == FMT_GGUF_Q2_K) return 84;
    else if constexpr (F == FMT_GGUF_Q3_K) return 110;
    else if constexpr (F == FMT_GGUF_IQ3_XXS) return 98;
    else if constexpr (F == FMT_GGUF_IQ3_S) return 110;
    else if constexpr (F == FMT_GGUF_Q4_K) return 144;
    else if constexpr (F == FMT_GGUF_IQ4_NL) return 18;
    else if constexpr (F == FMT_GGUF_IQ4_XS) return 136;
    else if constexpr (F == FMT_GGUF_Q5_K) return 176;
    else if constexpr (F == FMT_GGUF_Q6_K) return 210;
    else if constexpr (F == FMT_GGUF_Q8_0) return 34;
    else return 0;
}

template <int F>
constexpr int v3_blk_vals() {
    if constexpr (F == FMT_GGUF_Q8_0 || F == FMT_GGUF_IQ4_NL) return 32;
    else if constexpr (F == FMT_GGUF_Q1_0) return 128;
    else return 256;
}

template <int F>
constexpr bool v3_use_slm_grid() {
    return F == FMT_GGUF_IQ2_XXS || F == FMT_GGUF_IQ3_XXS || F == FMT_GGUF_IQ3_S;
}

template <int F>
constexpr uint32_t v3_slm_grid_bytes() {
    return (F == FMT_GGUF_IQ2_XXS || F == FMT_GGUF_IQ3_S) ? 2048u : (F == FMT_GGUF_IQ3_XXS) ? 1024u : 0u;
}

template <int F>
constexpr int v3_dpas_splits() {
    return (F == FMT_GGUF_IQ2_XS || F == FMT_GGUF_IQ2_S || F == FMT_GGUF_Q6_K) ? 2 : 1;
}

template <int F> constexpr bool v3_has_min1() { return F == FMT_GGUF_Q4_K || F == FMT_GGUF_Q5_K; }
template <int F> constexpr bool v3_has_min2() { return F == FMT_GGUF_Q2_K; }

HY4_DV3_FN es::simd<uint32_t, 16> ld32_u2_st(const uint8_t* base, es::simd<uint32_t, 16> off) {
    es::simd<uint32_t, 16> a = off & ~3u;
    es::simd<uint32_t, 16> lo = es::gather<uint32_t, 16>(reinterpret_cast<const uint32_t*>(base), a, kWStream);
    es::simd<uint32_t, 16> hi = es::gather<uint32_t, 16>(reinterpret_cast<const uint32_t*>(base), a + 4u, kWStream);
    es::simd<uint32_t, 16> sh = (off & 2u) << 3;
    return (lo >> sh) | ((hi << 16) << (16u - sh));
}

HY4_DV3_FN es::simd<uint32_t, 16> ld32c_u2_st(const uint8_t* base, es::simd<uint32_t, 16> off, uint32_t lim) {
    es::simd<uint32_t, 16> a = off & ~3u;
    es::simd<uint32_t, 16> a2 = a + 4u;
    a2.merge(es::simd<uint32_t, 16>(lim), a2 > lim);
    es::simd<uint32_t, 16> lo = es::gather<uint32_t, 16>(reinterpret_cast<const uint32_t*>(base), a, kWStream);
    es::simd<uint32_t, 16> hi = es::gather<uint32_t, 16>(reinterpret_cast<const uint32_t*>(base), a2, kWStream);
    es::simd<uint32_t, 16> sh = (off & 2u) << 3;
    return (lo >> sh) | ((hi << 16) << (16u - sh));
}

HY4_DV3_FN es::simd<uint32_t, 16> ld16_u2_st(const uint8_t* base, es::simd<uint32_t, 16> off) {
    es::simd<uint32_t, 16> a = off & ~3u;
    es::simd<uint32_t, 16> lo = es::gather<uint32_t, 16>(reinterpret_cast<const uint32_t*>(base), a, kWStream);
    return (lo >> ((off & 2u) << 3)) & 0xffffu;
}

HY4_DV3_FN es::simd<uint32_t, 16> ld32a_st(const uint8_t* base, es::simd<uint32_t, 16> off) {
    return es::gather<uint32_t, 16>(reinterpret_cast<const uint32_t*>(base), off, kWStream);
}

HY4_DV3_FN es::simd<uint32_t, 64> ld128a_st(const uint8_t* base, es::simd<uint32_t, 16> off) {
    return es::gather<uint32_t, 64, 4>(reinterpret_cast<const uint32_t*>(base), off,
                                       es::simd_mask<16>(1), es::simd<uint32_t, 64>(0), kWStream);
}

HY4_DV3_FN es::simd<uint32_t, 128> ld256a_st(const uint8_t* base, es::simd<uint32_t, 16> off) {
    return es::gather<uint32_t, 128, 8>(reinterpret_cast<const uint32_t*>(base), off,
                                        es::simd_mask<16>(1), es::simd<uint32_t, 128>(0), kWStream);
}

HY4_DV3_FN es::simd<uint32_t, 128> ld256_u2_st(const uint8_t* base, es::simd<uint32_t, 16> off) {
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

HY4_DV3_FN es::simd<float, 16> half16_to_f32(es::simd<uint32_t, 16> h16) {
    es::simd<uint32_t, 16> m = h16 & 0x7FFFu;
    es::simd<uint32_t, 16> sub = m | 0x3F000000u;
    es::simd<float, 16> fs = es::simd<float, 16>(sub.template bit_cast_view<float>()) - 0.5f;
    es::simd<uint32_t, 16> bits = (m << 13) + 0x38000000u;
    bits.merge(es::simd<uint32_t, 16>(fs.template bit_cast_view<uint32_t>()), m < 0x400u);
    bits |= ((h16 & 0x8000u) << 16);
    return es::simd<float, 16>(bits.template bit_cast_view<float>());
}

template <int R>
HY4_DV3_FN es::simd<float, 16 * R> dpas_s8_f32_r(es::simd<uint32_t, 128> b, es::simd<int, 8 * R> a) {
    es::simd<int, 128> bi = b.template bit_cast_view<int>();
    es::simd<int, 16 * R> raw = xmx::dpas<8, R, int, int, int, int,
                                          xmx::dpas_argument_type::s8,
                                          xmx::dpas_argument_type::s8>(
        es::simd<int, 16 * R>(kBiasBits), bi, a);
    return es::simd<float, 16 * R>(raw.template bit_cast_view<float>()) - kBiasVal;
}

HY4_DV3_FN es::simd<uint32_t, 16> parity_sign8_v(es::simd<uint32_t, 16> s7) {
    es::simd<uint32_t, 16> p = s7 ^ (s7 >> 4);
    p ^= (p >> 2);
    p ^= (p >> 1);
    return (s7 & 127u) | ((p & 1u) << 7);
}

HY4_DV3_FN es::simd<uint32_t, 16> apply_signs_v(es::simd<uint32_t, 16> g, es::simd<uint32_t, 16> nib) {
    es::simd<uint32_t, 16> m = (nib * 0x00204081u) & 0x01010101u;
    es::simd<uint32_t, 16> mask = m * 255u;
    return (g ^ mask) + m;
}

HY4_DV3_FN void k4_sc_min(int ib, es::simd<uint32_t, 16> w0, es::simd<uint32_t, 16> w1, es::simd<uint32_t, 16> w2,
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

HY4_DV3_FN es::simd<uint32_t, 16> q6_sub32(es::simd<uint32_t, 16> u6) {
    return (u6 & 0x1f1f1f1fu) | ((((u6 ^ 0x20202020u) >> 5) & 0x01010101u) * 0xe0u);
}

HY4_DV3_FN es::simd<uint32_t, 16> iq4_map_4nibs(es::simd<uint32_t, 16> n4) {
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

// Quantize 32 FP32 values into Q8_1 (round half away from zero) AND precompute scaled sums sx, sx0, sx1!
HY4_DV3_FN es::simd<uint32_t, 8> quantize_q81_32_sums(es::simd<float, 32> x,
                                                      float& scale, float& sx, float& sx0, float& sx1) {
    const float amax = es::hmax<float>(es::simd<float, 32>(es::abs(x)));
    scale = amax * (1.0f / 127.0f);
    const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
    es::simd<float, 32> y = x * inv;
    es::simd<float, 32> adj(0.5f);
    adj.merge(es::simd<float, 32>(-0.5f), y < 0.0f);
    es::simd<int, 32> qi = es::convert<int>(es::simd<float, 32>(y + adj));
    qi = es::min<int>(es::max<int>(qi, es::simd<int, 32>(-127)), es::simd<int, 32>(127));
    const int s0 = es::reduce<int>(es::simd<int, 16>(qi.template select<16, 1>(0)), std::plus<>());
    const int s1 = es::reduce<int>(es::simd<int, 16>(qi.template select<16, 1>(16)), std::plus<>());
    sx0 = scale * static_cast<float>(s0);
    sx1 = scale * static_cast<float>(s1);
    sx = scale * static_cast<float>(s0 + s1);
    es::simd<int8_t, 32> q8 = es::convert<int8_t>(qi);
    return q8.template bit_cast_view<uint32_t>();
}

HY4_DV3_FN es::simd<uint32_t, 8> swiglu_clamp_quant32_sums(es::simd<float, 32> g, es::simd<float, 32> u,
                                                           float clamp_lim,
                                                           float& scale, float& sx, float& sx0, float& sx1) {
    if (clamp_lim > 0.0f) {
        g = es::min<float>(g, es::simd<float, 32>(clamp_lim));
        u = es::min<float>(es::max<float>(u, es::simd<float, 32>(-clamp_lim)), es::simd<float, 32>(clamp_lim));
    }
    es::simd<float, 32> e = es::exp2(es::simd<float, 32>(g * kNegLog2e)) + 1.0f;
    es::simd<float, 32> h = g * es::inv(e) * u;
    return quantize_q81_32_sums(h, scale, sx, sx0, sx1);
}

// Streaming raw-GGUF superblock header & sub-block decoders (identical bit-exact math to v2, with L1=streaming!).
template <int F>
HY4_DV3_FN void load_raw_sb_st(const uint8_t* We, es::simd<uint32_t, 16> ro, uint32_t lim, int sb,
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

template <int F>
HY4_DV3_FN void decode_raw_ib_st(const uint8_t* We, es::simd<uint32_t, 16> ro, uint32_t lim,
                                 const uint32_t* l1_grid, int sb, int ib,
                                 es::simd<float, 16> d, es::simd<float, 16> dmin,
                                 es::simd<uint32_t, 16> w0, es::simd<uint32_t, 16> w1,
                                 es::simd<uint32_t, 16> w2, es::simd<uint32_t, 16> w3,
                                 es::simd<uint32_t, 128>& qh_sb, es::simd<uint32_t, 128>& qs_pair,
                                 es::simd<uint32_t, 128>& fr0, es::simd<uint32_t, 128>& fr1,
                                 es::simd<float, 16>& sw0, es::simd<float, 16>& sw1,
                                 es::simd<float, 16>& mw0, es::simd<float, 16>& mw1) {
    (void)l1_grid; (void)dmin; (void)w0; (void)w1; (void)w2; (void)w3;
    (void)qh_sb; (void)qs_pair; (void)fr1; (void)sw1; (void)mw0; (void)mw1;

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
            else       fr1.template select<16, 1>(16 * r) = s8;
        }
        fr0.template select<64, 1>(64) = 0u;
        fr1.template select<64, 1>(0) = 0u;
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
            const es::simd<uint32_t, 16> gl = es::gather<uint32_t, 16>(l1_grid, idx << 3, kActCached);
            const es::simd<uint32_t, 16> gh = es::gather<uint32_t, 16>(l1_grid, (idx << 3) + 4u, kActCached);
            const es::simd<uint32_t, 16> vl = apply_signs_v(gl, sg & 0xfu);
            const es::simd<uint32_t, 16> vh = apply_signs_v(gh, sg >> 4);
            if (il < 2) {
                fr0.template select<16, 1>(16 * (2 * il))     = vl;
                fr0.template select<16, 1>(16 * (2 * il + 1)) = vh;
            } else {
                fr1.template select<16, 1>(16 * (2 * il))     = vl;
                fr1.template select<16, 1>(16 * (2 * il + 1)) = vh;
            }
        }
        fr0.template select<64, 1>(64) = 0u;
        fr1.template select<64, 1>(0) = 0u;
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
            es::simd<uint32_t, 16> gl = es::gather<uint32_t, 16>(l1_grid, idx << 3, kActCached);
            es::simd<uint32_t, 16> gh = es::gather<uint32_t, 16>(l1_grid, (idx << 3) + 4u, kActCached);
            es::simd<uint32_t, 16> sbyte = (sgw >> (8 * il)) & 0xffu;
            es::simd<uint32_t, 16> vl = apply_signs_v(gl, sbyte & 0xfu);
            es::simd<uint32_t, 16> vh = apply_signs_v(gh, sbyte >> 4);
            if (il < 2) {
                fr0.template select<16, 1>(16 * (2 * il))     = vl;
                fr0.template select<16, 1>(16 * (2 * il + 1)) = vh;
            } else {
                fr1.template select<16, 1>(16 * (2 * il))     = vl;
                fr1.template select<16, 1>(16 * (2 * il + 1)) = vh;
            }
        }
        fr0.template select<64, 1>(64) = 0u;
        fr1.template select<64, 1>(0) = 0u;
    } else if constexpr (F == FMT_GGUF_IQ4_NL) {
        const uint32_t P = static_cast<uint32_t>(sb * 8 + ib) * 18u;
        sw0 = half16_to_f32(ld16_u2_st(We, ro + P));
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const es::simd<uint32_t, 16> qw = ld32c_u2_st(We, ro + (P + 2u + 4u * static_cast<uint32_t>(r)), lim);
            fr0.template select<16, 1>(16 * r)     = iq4_map_4nibs(qw & 0x0f0f0f0fu);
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
            fr0.template select<16, 1>(16 * r)     = iq4_map_4nibs(qw & 0x0f0f0f0fu);
            fr0.template select<16, 1>(16 * (4 + r)) = iq4_map_4nibs((qw >> 4) & 0x0f0f0f0fu);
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

// Adaptive `dpas<8, R_RUN>` accumulation over L1-cached activations (ZERO SLM staging, 0-ULP bit-exact!).
template <int R_MAX, int R_RUN, int NS, bool HAS_MIN1, bool HAS_MIN2>
HY4_DV3_FN void dpas_accum_r(es::simd<float, 16 * R_MAX>& acc,
                             const es::simd<uint32_t, 128>& fr0, const es::simd<uint32_t, 128>& fr1,
                             const es::simd<float, 16>& sw0, const es::simd<float, 16>& sw1,
                             const es::simd<float, 16>& mw0, const es::simd<float, 16>& mw1,
                             const int* xq_i, const float* dx_in,
                             const float* sx_in, const float* sx0_in, const float* sx1_in,
                             const int32_t* tok_ids, int cnt, int nkb, int kb) {
    (void)fr1; (void)sw1; (void)mw0; (void)mw1; (void)sx_in; (void)sx0_in; (void)sx1_in;
    es::simd<int, 8 * R_RUN> av(0);
    es::simd<float, R_RUN> dxv(0.0f), sxv(0.0f), sx0v(0.0f), sx1v(0.0f);
#pragma unroll
    for (int r = 0; r < R_RUN; ++r) {
        if (r < cnt) {
            const size_t blk = static_cast<size_t>(tok_ids[r]) * static_cast<size_t>(nkb) + static_cast<size_t>(kb);
            av.template select<8, 1>(r * 8) = es::block_load<int, 8>(xq_i + blk * 8u, kActCached);
            dxv[r] = dx_in[blk];
            if constexpr (HAS_MIN1) sxv[r] = sx_in[blk];
            if constexpr (HAS_MIN2) { sx0v[r] = sx0_in[blk]; sx1v[r] = sx1_in[blk]; }
        }
    }
    es::simd<float, 16 * R_RUN> tf = dpas_s8_f32_r<R_RUN>(fr0, av);
#pragma unroll
    for (int r = 0; r < R_RUN; ++r) {
        if (r < cnt) {
            const float dx_r = float(dxv[r]);
            if constexpr (HAS_MIN1) {
                const float sx_r = float(sxv[r]);
                acc.template select<16, 1>(r * 16) += tf.template select<16, 1>(r * 16) * (sw0 * dx_r) - mw0 * sx_r;
            } else if constexpr (HAS_MIN2) {
                const float sx0_r = float(sx0v[r]);
                const float sx1_r = float(sx1v[r]);
                acc.template select<16, 1>(r * 16) += tf.template select<16, 1>(r * 16) * (sw0 * dx_r) -
                                                      (mw0 * sx0_r + mw1 * sx1_r);
            } else {
                acc.template select<16, 1>(r * 16) += tf.template select<16, 1>(r * 16) * (sw0 * dx_r);
            }
        }
    }
    if constexpr (NS == 2) {
        es::simd<float, 16 * R_RUN> tg = dpas_s8_f32_r<R_RUN>(fr1, av);
#pragma unroll
        for (int r = 0; r < R_RUN; ++r) {
            if (r < cnt) {
                const float dx_r = float(dxv[r]);
                acc.template select<16, 1>(r * 16) += tg.template select<16, 1>(r * 16) * (sw1 * dx_r);
            }
        }
    }
}

// Runtime `cnt`-adaptive dispatcher inside K-loop: 100% of M=1 and ~75% of M=6 verify jobs execute `dpas<8, 1>`!
template <int R_MAX, int NS, bool HAS_MIN1, bool HAS_MIN2>
HY4_DV3_FN void dpas_accum_adaptive(es::simd<float, 16 * R_MAX>& acc,
                                    const es::simd<uint32_t, 128>& fr0, const es::simd<uint32_t, 128>& fr1,
                                    const es::simd<float, 16>& sw0, const es::simd<float, 16>& sw1,
                                    const es::simd<float, 16>& mw0, const es::simd<float, 16>& mw1,
                                    const int* xq_i, const float* dx_in,
                                    const float* sx_in, const float* sx0_in, const float* sx1_in,
                                    const int32_t* tok_ids, int cnt, int nkb, int kb) {
    if constexpr (R_MAX == 1) {
        dpas_accum_r<1, 1, NS, HAS_MIN1, HAS_MIN2>(
            acc, fr0, fr1, sw0, sw1, mw0, mw1, xq_i, dx_in, sx_in, sx0_in, sx1_in, tok_ids, cnt, nkb, kb);
    } else if constexpr (R_MAX == 4) {
        if (cnt == 1) {
            dpas_accum_r<4, 1, NS, HAS_MIN1, HAS_MIN2>(
                acc, fr0, fr1, sw0, sw1, mw0, mw1, xq_i, dx_in, sx_in, sx0_in, sx1_in, tok_ids, 1, nkb, kb);
        } else if (cnt == 2) {
            dpas_accum_r<4, 2, NS, HAS_MIN1, HAS_MIN2>(
                acc, fr0, fr1, sw0, sw1, mw0, mw1, xq_i, dx_in, sx_in, sx0_in, sx1_in, tok_ids, 2, nkb, kb);
        } else {
            dpas_accum_r<4, 4, NS, HAS_MIN1, HAS_MIN2>(
                acc, fr0, fr1, sw0, sw1, mw0, mw1, xq_i, dx_in, sx_in, sx0_in, sx1_in, tok_ids, cnt, nkb, kb);
        }
    } else {
        if (cnt == 1) {
            dpas_accum_r<8, 1, NS, HAS_MIN1, HAS_MIN2>(
                acc, fr0, fr1, sw0, sw1, mw0, mw1, xq_i, dx_in, sx_in, sx0_in, sx1_in, tok_ids, 1, nkb, kb);
        } else if (cnt == 2) {
            dpas_accum_r<8, 2, NS, HAS_MIN1, HAS_MIN2>(
                acc, fr0, fr1, sw0, sw1, mw0, mw1, xq_i, dx_in, sx_in, sx0_in, sx1_in, tok_ids, 2, nkb, kb);
        } else if (cnt <= 4) {
            dpas_accum_r<8, 4, NS, HAS_MIN1, HAS_MIN2>(
                acc, fr0, fr1, sw0, sw1, mw0, mw1, xq_i, dx_in, sx_in, sx0_in, sx1_in, tok_ids, cnt, nkb, kb);
        } else {
            dpas_accum_r<8, 8, NS, HAS_MIN1, HAS_MIN2>(
                acc, fr0, fr1, sw0, sw1, mw0, mw1, xq_i, dx_in, sx_in, sx0_in, sx1_in, tok_ids, cnt, nkb, kb);
        }
    }
}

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

template <class Fn>
bool dispatch_raw_v3_fmt(int fmt, Fn&& fn) {
    switch (fmt) {
        case FMT_GGUF_Q1_0:    fn(std::integral_constant<int, FMT_GGUF_Q1_0>{}); return true;
        case FMT_GGUF_IQ2_XXS: fn(std::integral_constant<int, FMT_GGUF_IQ2_XXS>{}); return true;
        case FMT_GGUF_IQ2_XS:  fn(std::integral_constant<int, FMT_GGUF_IQ2_XS>{}); return true;
        case FMT_GGUF_IQ2_S:   fn(std::integral_constant<int, FMT_GGUF_IQ2_S>{}); return true;
        case FMT_GGUF_Q2_K:    fn(std::integral_constant<int, FMT_GGUF_Q2_K>{}); return true;
        case FMT_GGUF_Q3_K:    fn(std::integral_constant<int, FMT_GGUF_Q3_K>{}); return true;
        case FMT_GGUF_IQ3_XXS: fn(std::integral_constant<int, FMT_GGUF_IQ3_XXS>{}); return true;
        case FMT_GGUF_IQ3_S:   fn(std::integral_constant<int, FMT_GGUF_IQ3_S>{}); return true;
        case FMT_GGUF_Q4_K:    fn(std::integral_constant<int, FMT_GGUF_Q4_K>{}); return true;
        case FMT_GGUF_IQ4_NL:  fn(std::integral_constant<int, FMT_GGUF_IQ4_NL>{}); return true;
        case FMT_GGUF_IQ4_XS:  fn(std::integral_constant<int, FMT_GGUF_IQ4_XS>{}); return true;
        case FMT_GGUF_Q5_K:    fn(std::integral_constant<int, FMT_GGUF_Q5_K>{}); return true;
        case FMT_GGUF_Q6_K:    fn(std::integral_constant<int, FMT_GGUF_Q6_K>{}); return true;
        case FMT_GGUF_Q8_0:    fn(std::integral_constant<int, FMT_GGUF_Q8_0>{}); return true;
        default:               return false;
    }
}

// Kernel Tags
class KHy4V3PrepAndQuant;
class KHy4V3QuantOnly;
class KHy4V3MixedSwiglu;
class KHy4V3DecScatter;
template <int F, int R_MAX> class KHy4V3DecGuFused;
template <int F, int R_MAX> class KHy4V3DecProj;

// -----------------------------------------------------------------------------
// Launch 2A: In-WG KS=2 Fused Gate + Up + Clamped-SwiGLU -> Q8_1 (GRF128, 0 B Spills!)
//   * WG = 16 threads = 64 hidden cols x 2 projections (Gate/Up) x 2 K-splits (KS=2):
//       lt = 0..3:  Gate, K-half 0 (sb 0..mid-1), cols 0..63
//       lt = 4..7:  Gate, K-half 1 (sb mid..n-1), cols 0..63
//       lt = 8..11: Up,   K-half 0 (sb 0..mid-1), cols 0..63
//       lt = 12..15:Up,   K-half 1 (sb mid..n-1), cols 0..63
//   * ZERO SLM activation staging, ZERO barriers inside the K-loop!
//   * Only 2 barriers total at epilogue (deterministic half0+half1 reduction + SwiGLU->Q8_1 writeback)!
// -----------------------------------------------------------------------------
template <int F, int R_MAX>
void launch_dec_gu_fused_v3(sycl::queue& q,
                            const l0v2::MoeJobV2* d_jobs, const int32_t* d_njobs,
                            const int8_t* xq_tok, const float* dx_tok,
                            const float* sx_tok, const float* sx0_tok, const float* sx1_tok,
                            int8_t* hq_dec, float* dh_dec,
                            float* sh_dec, float* sh0_dec, float* sh1_dec,
                            const uint32_t* grid_ptr,
                            int max_jobs, int D, int F_dim, float clamp_lim) {
    static_assert(R_MAX == 1 || R_MAX == 4 || R_MAX == 8);
    constexpr int kWg = 16;
    constexpr int NS = v3_dpas_splits<F>();
    constexpr bool HAS_MIN1 = v3_has_min1<F>();
    constexpr bool HAS_MIN2 = v3_has_min2<F>();
    constexpr uint32_t kGridB = v3_slm_grid_bytes<F>();
    // Epilogue scratch: [R_MAX][2 (gate/up)][64 floats] = R_MAX * 512 B (<= 4096 B) -> total SLM <= 6144 B!
    constexpr uint32_t kSlmEpiOff = kGridB;
    constexpr uint32_t kSlmTotal = kSlmEpiOff + static_cast<uint32_t>(R_MAX) * 512u;

    constexpr uint32_t kBlkB = static_cast<uint32_t>(v3_blk_bytes<F>());
    constexpr int kBlkV = v3_blk_vals<F>();
    const uint32_t rowb = static_cast<uint32_t>(D / kBlkV) * kBlkB;
    const uint32_t lim = static_cast<uint32_t>(static_cast<size_t>(F_dim) * rowb) - 4u;
    const int n_sb = D >> 8;
    const int sb_mid = (n_sb + 1) >> 1;
    const int nkb_in = D >> 5;
    const int nkb_ff = F_dim >> 5;
    const int nwg_f = F_dim >> 6;  // 64 hidden cols/WG
    const int* xq_i = reinterpret_cast<const int*>(xq_tok);
    uint32_t* hq_u32 = reinterpret_cast<uint32_t*>(hq_dec);

#if HY4_MOEV3_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4V3DecGuFused<F, R_MAX>>(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(max_jobs), static_cast<size_t>(nwg_f) * kWg),
                              sycl::range<2>(1, kWg)),
#if HY4_MOEV3_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                es::slm_init<kSlmTotal>();
                const int j = static_cast<int>(it.get_group(0));
                if (j >= d_njobs[0]) return;
                const int wg_n = static_cast<int>(it.get_group(1));
                const int lt = static_cast<int>(it.get_local_id(1));  // 0..15

                const l0v2::MoeJobV2 jb = d_jobs[j];
                const int cnt = (jb.ntok > R_MAX) ? R_MAX : jb.ntok;
                if (cnt <= 0) return;

                // Stage small codebooks (IQ2_XXS / IQ3_XXS / IQ3_S) once across all 16 threads.
                if constexpr (v3_use_slm_grid<F>()) {
                    constexpr uint32_t kPerThr = kGridB / kWg;
                    constexpr uint32_t kChunks = kPerThr / 64u;
#pragma unroll
                    for (uint32_t c = 0; c < kChunks; ++c) {
                        const uint32_t boff = static_cast<uint32_t>(lt) * kPerThr + c * 64u;
                        es::slm_block_store<uint32_t, 16>(
                            boff, es::block_load<uint32_t, 16>(grid_ptr + (boff >> 2), kActCached), kAl16);
                    }
                    es::barrier();
                }

                const int is_up = (lt >> 3) & 1;   // 0=Gate, 1=Up
                const int ks = (lt >> 2) & 1;      // 0=K-half 0, 1=K-half 1
                const int sub_lt = lt & 3;         // 0..3 -> 16 rows each
                const uint8_t* We = is_up ? jb.up : jb.gate;
                const uint32_t r0 = static_cast<uint32_t>(wg_n * 64 + sub_lt * 16);
                es::simd<uint32_t, 16> lane(0u, 1u);
                es::simd<uint32_t, 16> ro = (lane + r0) * rowb;

                const int sb_beg = (ks == 0) ? 0 : sb_mid;
                const int sb_end = (ks == 0) ? sb_mid : n_sb;

                es::simd<float, 16 * R_MAX> acc(0.0f);
                es::simd<float, 16> d(0.0f), dmin(0.0f);
                es::simd<uint32_t, 16> w0(0u), w1(0u), w2(0u), w3(0u);
                es::simd<uint32_t, 128> qh_sb(0u), qs_pair(0u);

                // ZERO barriers in the entire K-loop!
#pragma unroll 1
                for (int sb = sb_beg; sb < sb_end; ++sb) {
                    load_raw_sb_st<F>(We, ro, lim, sb, d, dmin, w0, w1, w2, w3, qh_sb);
#pragma unroll 1
                    for (int ib = 0; ib < 8; ++ib) {
                        es::simd<uint32_t, 128> fr0(0u), fr1(0u);
                        es::simd<float, 16> sw0(1.0f), sw1(1.0f), mw0(0.0f), mw1(0.0f);
                        decode_raw_ib_st<F>(We, ro, lim, grid_ptr, sb, ib, d, dmin, w0, w1, w2, w3,
                                            qh_sb, qs_pair, fr0, fr1, sw0, sw1, mw0, mw1);
                        dpas_accum_adaptive<R_MAX, NS, HAS_MIN1, HAS_MIN2>(
                            acc, fr0, fr1, sw0, sw1, mw0, mw1,
                            xq_i, dx_tok, sx_tok, sx0_tok, sx1_tok,
                            jb.tok, cnt, nkb_in, sb * 8 + ib);
                    }
                }

                // Epilogue Stage 1: Deterministic K-split reduction (`half0 + half1`) in SLM!
                if (ks == 1) {
                    for (int r = 0; r < cnt; ++r) {
                        const uint32_t off = kSlmEpiOff + static_cast<uint32_t>(r) * 512u +
                                             static_cast<uint32_t>(is_up) * 256u +
                                             static_cast<uint32_t>(sub_lt) * 64u;
                        es::slm_block_store<float, 16>(off, acc.template select<16, 1>(r * 16), kAl16);
                    }
                }
                es::barrier();
                if (ks == 0) {
                    for (int r = 0; r < cnt; ++r) {
                        const uint32_t off = kSlmEpiOff + static_cast<uint32_t>(r) * 512u +
                                             static_cast<uint32_t>(is_up) * 256u +
                                             static_cast<uint32_t>(sub_lt) * 64u;
                        es::simd<float, 16> hi = es::slm_block_load<float, 16>(off, kAl16);
                        es::simd<float, 16> sum = acc.template select<16, 1>(r * 16) + hi;
                        es::slm_block_store<float, 16>(off, sum, kAl16);
                    }
                }
                es::barrier();

                // Epilogue Stage 2: Clamped-SwiGLU + Q8_1 quantization directly into `ws.hq_dec`!
                // Up to 2 * cnt <= 16 blocks -> 1 block per thread `lt` in parallel (zero extra loops!).
                const int tot_out_blks = cnt * 2;  // 2 hidden 32-elem blocks per token
                if (lt < tot_out_blks) {
                    const int r = lt >> 1;
                    const int b2 = lt & 1;  // 0: cols 0..31, 1: cols 32..63
                    const uint32_t base_r = kSlmEpiOff + static_cast<uint32_t>(r) * 512u + static_cast<uint32_t>(b2) * 128u;
                    es::simd<float, 32> gv = es::slm_block_load<float, 32>(base_r, kAl16);
                    es::simd<float, 32> uv = es::slm_block_load<float, 32>(base_r + 256u, kAl16);
                    float dd = 0.0f, sx = 0.0f, sx0 = 0.0f, sx1 = 0.0f;
                    es::simd<uint32_t, 8> q8 = swiglu_clamp_quant32_sums(gv, uv, clamp_lim, dd, sx, sx0, sx1);
                    const size_t out_blk = static_cast<size_t>(j * 8 + r) * static_cast<size_t>(nkb_ff) +
                                           static_cast<size_t>(wg_n * 2 + b2);
                    es::block_store<uint32_t, 8>(hq_u32 + out_blk * 8u, q8);
                    dh_dec[out_blk] = dd;
                    sh_dec[out_blk] = sx;
                    sh0_dec[out_blk] = sx0;
                    sh1_dec[out_blk] = sx1;
                }
            });
    });
}

// -----------------------------------------------------------------------------
// Launch 2B / Launch 3: In-WG KS=2 Single-Matrix Projection (`proj_kind`: 0=gate, 1=up, 2=down)
//   * WG = 16 threads = 128 output cols (8 col-groups x 16 rows) x 2 K-splits (KS=2):
//       lt = 0..7:  K-half 0 (sb 0..mid-1), cols 0..127
//       lt = 8..15: K-half 1 (sb mid..n-1), cols 0..127
//   * ZERO SLM activation staging, ZERO barriers inside the K-loop, 1 barrier total at epilogue!
// -----------------------------------------------------------------------------
template <int F, int R_MAX>
void launch_dec_proj_v3(sycl::queue& q,
                        const l0v2::MoeJobV2* d_jobs, const int32_t* d_njobs,
                        int proj_kind,
                        const int8_t* xq_in, const float* dx_in,
                        const float* sx_in, const float* sx0_in, const float* sx1_in,
                        float* y_out,
                        const uint32_t* grid_ptr,
                        int max_jobs, int N_dim, int K_dim) {
    static_assert(R_MAX == 1 || R_MAX == 4 || R_MAX == 8);
    constexpr int kWg = 16;
    constexpr int NS = v3_dpas_splits<F>();
    constexpr bool HAS_MIN1 = v3_has_min1<F>();
    constexpr bool HAS_MIN2 = v3_has_min2<F>();
    constexpr uint32_t kGridB = v3_slm_grid_bytes<F>();
    // Epilogue scratch: [R_MAX][128 floats] = R_MAX * 512 B (<= 4096 B) -> total SLM <= 6144 B!
    constexpr uint32_t kSlmEpiOff = kGridB;
    constexpr uint32_t kSlmTotal = kSlmEpiOff + static_cast<uint32_t>(R_MAX) * 512u;

    constexpr uint32_t kBlkB = static_cast<uint32_t>(v3_blk_bytes<F>());
    constexpr int kBlkV = v3_blk_vals<F>();
    const uint32_t rowb = static_cast<uint32_t>(K_dim / kBlkV) * kBlkB;
    const uint32_t lim = static_cast<uint32_t>(static_cast<size_t>(N_dim) * rowb) - 4u;
    const int n_sb = K_dim >> 8;
    const int sb_mid = (n_sb + 1) >> 1;
    const int nkb = K_dim >> 5;
    const int nwg_n = (N_dim + 127) >> 7;  // 128 output cols/WG
    const int* xq_i = reinterpret_cast<const int*>(xq_in);

#if HY4_MOEV3_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4V3DecProj<F, R_MAX>>(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(max_jobs), static_cast<size_t>(nwg_n) * kWg),
                              sycl::range<2>(1, kWg)),
#if HY4_MOEV3_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                es::slm_init<kSlmTotal>();
                const int j = static_cast<int>(it.get_group(0));
                if (j >= d_njobs[0]) return;
                const int wg_n = static_cast<int>(it.get_group(1));
                const int lt = static_cast<int>(it.get_local_id(1));  // 0..15

                const l0v2::MoeJobV2 jb = d_jobs[j];
                const int cnt = (jb.ntok > R_MAX) ? R_MAX : jb.ntok;
                if (cnt <= 0) return;

                if constexpr (v3_use_slm_grid<F>()) {
                    constexpr uint32_t kPerThr = kGridB / kWg;
                    constexpr uint32_t kChunks = kPerThr / 64u;
#pragma unroll
                    for (uint32_t c = 0; c < kChunks; ++c) {
                        const uint32_t boff = static_cast<uint32_t>(lt) * kPerThr + c * 64u;
                        es::slm_block_store<uint32_t, 16>(
                            boff, es::block_load<uint32_t, 16>(grid_ptr + (boff >> 2), kActCached), kAl16);
                    }
                    es::barrier();
                }

                const int ks = (lt >> 3) & 1;   // 0 or 1
                const int sub_lt = lt & 7;      // 0..7 -> 16 cols each = 128 cols/WG
                const int col0 = wg_n * 128 + sub_lt * 16;
                const uint8_t* We = (proj_kind == 0) ? jb.gate : (proj_kind == 1) ? jb.up : jb.down;

                es::simd<uint32_t, 16> lane(0u, 1u);
                es::simd<uint32_t, 16> row_idx = lane + static_cast<uint32_t>(col0);
                row_idx.merge(es::simd<uint32_t, 16>(static_cast<uint32_t>(N_dim - 1)),
                              row_idx >= static_cast<uint32_t>(N_dim));
                es::simd<uint32_t, 16> ro = row_idx * rowb;

                // Token index mapping: Gate/Up read unique `jb.tok[r]`; Down reads contiguous `j * 8 + r`!
                int32_t tok_ids[8];
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    tok_ids[r] = (proj_kind == 2) ? (j * 8 + r) : jb.tok[r];
                }

                const int sb_beg = (ks == 0) ? 0 : sb_mid;
                const int sb_end = (ks == 0) ? sb_mid : n_sb;

                es::simd<float, 16 * R_MAX> acc(0.0f);
                es::simd<float, 16> d(0.0f), dmin(0.0f);
                es::simd<uint32_t, 16> w0(0u), w1(0u), w2(0u), w3(0u);
                es::simd<uint32_t, 128> qh_sb(0u), qs_pair(0u);

                if (col0 < N_dim) {
#pragma unroll 1
                    for (int sb = sb_beg; sb < sb_end; ++sb) {
                        load_raw_sb_st<F>(We, ro, lim, sb, d, dmin, w0, w1, w2, w3, qh_sb);
#pragma unroll 1
                        for (int ib = 0; ib < 8; ++ib) {
                            es::simd<uint32_t, 128> fr0(0u), fr1(0u);
                            es::simd<float, 16> sw0(1.0f), sw1(1.0f), mw0(0.0f), mw1(0.0f);
                            decode_raw_ib_st<F>(We, ro, lim, grid_ptr, sb, ib, d, dmin, w0, w1, w2, w3,
                                                qh_sb, qs_pair, fr0, fr1, sw0, sw1, mw0, mw1);
                            dpas_accum_adaptive<R_MAX, NS, HAS_MIN1, HAS_MIN2>(
                                acc, fr0, fr1, sw0, sw1, mw0, mw1,
                                xq_i, dx_in, sx_in, sx0_in, sx1_in,
                                tok_ids, cnt, nkb, sb * 8 + ib);
                        }
                    }
                }

                // Single-barrier deterministic K-split reduction & direct L2-cached store!
                if (ks == 1 && col0 < N_dim) {
                    for (int r = 0; r < cnt; ++r) {
                        const uint32_t off = kSlmEpiOff + static_cast<uint32_t>(r) * 512u +
                                             static_cast<uint32_t>(sub_lt) * 64u;
                        es::slm_block_store<float, 16>(off, acc.template select<16, 1>(r * 16), kAl16);
                    }
                }
                es::barrier();
                if (ks == 0 && col0 < N_dim) {
                    for (int r = 0; r < cnt; ++r) {
                        const uint32_t off = kSlmEpiOff + static_cast<uint32_t>(r) * 512u +
                                             static_cast<uint32_t>(sub_lt) * 64u;
                        es::simd<float, 16> hi = es::slm_block_load<float, 16>(off, kAl16);
                        es::simd<float, 16> sum = acc.template select<16, 1>(r * 16) + hi;
                        float* dst = y_out + static_cast<size_t>(j * 8 + r) * static_cast<size_t>(N_dim) + col0;
                        if (col0 + 16 <= N_dim) {
                            es::block_store<float, 16>(dst, sum);
                        } else {
                            for (int c = 0; c < N_dim - col0; ++c) dst[c] = sum[c];
                        }
                    }
                }
            });
    });
}

}  // namespace

// -----------------------------------------------------------------------------
// Workspace Lifecycle
// -----------------------------------------------------------------------------
bool MoeDecodeV3Workspace::ensure(sycl::queue& q, int max_jobs, int max_M, int D, int F, bool allow_mixed) {
    if (max_jobs <= 0 || max_M <= 0 || D <= 0 || F <= 0) return false;
    const bool ok_existing = (cap_jobs >= max_jobs) && (cap_M >= max_M) && (cap_D >= D) && (cap_F >= F) &&
                             (!allow_mixed || has_mixed);
    if (ok_existing) return true;

    const int n_jobs = std::max(max_jobs, cap_jobs);
    const int n_M = std::max(max_M, std::max(cap_M, l0v2::kMaxTokV2));
    const int n_D = std::max(D, cap_D);
    const int n_F = std::max(F, cap_F);
    const bool want_mixed = allow_mixed || has_mixed;

    release(q);

    const size_t nkb_D = static_cast<size_t>(n_D >> 5);
    const size_t nkb_F = static_cast<size_t>(n_F >> 5);
    const size_t tok_blks = static_cast<size_t>(n_M) * nkb_D;
    const size_t dec_rows = static_cast<size_t>(n_jobs) * 8u;
    const size_t hid_blks = dec_rows * nkb_F;

    xq_tok = sycl::malloc_device<int8_t>(tok_blks * 32u, q);
    dx_tok = sycl::malloc_device<float>(tok_blks, q);
    sx_tok = sycl::malloc_device<float>(tok_blks, q);
    sx0_tok = sycl::malloc_device<float>(tok_blks, q);
    sx1_tok = sycl::malloc_device<float>(tok_blks, q);

    hq_dec = sycl::malloc_device<int8_t>(hid_blks * 32u, q);
    dh_dec = sycl::malloc_device<float>(hid_blks, q);
    sh_dec = sycl::malloc_device<float>(hid_blks, q);
    sh0_dec = sycl::malloc_device<float>(hid_blks, q);
    sh1_dec = sycl::malloc_device<float>(hid_blks, q);

    dec_y = sycl::malloc_device<float>(dec_rows * static_cast<size_t>(n_D), q);
    if (want_mixed) {
        g_tmp = sycl::malloc_device<float>(dec_rows * static_cast<size_t>(n_F), q);
        u_tmp = sycl::malloc_device<float>(dec_rows * static_cast<size_t>(n_F), q);
    }

    const bool all_ok = xq_tok && dx_tok && sx_tok && sx0_tok && sx1_tok &&
                        hq_dec && dh_dec && sh_dec && sh0_dec && sh1_dec &&
                        dec_y && (!want_mixed || (g_tmp && u_tmp));
    if (!all_ok) {
        release(q);
        return false;
    }
    cap_M = n_M;
    cap_jobs = n_jobs;
    cap_D = n_D;
    cap_F = n_F;
    has_mixed = want_mixed;
    return true;
}

void MoeDecodeV3Workspace::release(sycl::queue& q) {
    auto freep = [&](auto*& p) {
        if (p) {
            sycl::free(p, q);
            p = nullptr;
        }
    };
    freep(xq_tok); freep(dx_tok); freep(sx_tok); freep(sx0_tok); freep(sx1_tok);
    freep(hq_dec); freep(dh_dec); freep(sh_dec); freep(sh0_dec); freep(sh1_dec);
    freep(dec_y); freep(g_tmp); freep(u_tmp);
    cap_M = cap_jobs = cap_D = cap_F = 0;
    has_mixed = false;
}

// -----------------------------------------------------------------------------
// Public Entry Points
// -----------------------------------------------------------------------------
bool moe_decode_v3_supported(int fmt, int K) {
    if (K <= 0 || (K % 256) != 0) return false;
    return dispatch_raw_v3_fmt(fmt, [](auto) {});
}

bool prep_resident_jobs_and_quant_v3(sycl::queue& q,
                                     const int32_t* d_idx,
                                     const float* d_w,
                                     const l0v2::ExpertPtrTriple* d_exp_tbl,
                                     l0v2::MoeJobV2* d_jobs_out,
                                     int32_t* d_njobs_out,
                                     const float* z_dev,
                                     MoeDecodeV3Workspace& ws,
                                     int M, int E, int topk, int D,
                                     uint32_t req_flag_mask) {
    if (!d_idx || !d_w || !d_exp_tbl || !d_jobs_out || !d_njobs_out || !z_dev) return false;
    if (M <= 0 || M > l0v2::kMaxTokV2 || E <= 0 || E > 512 || topk <= 0 || D <= 0 || (D & 31) != 0) return false;
    if (ws.cap_M < M || ws.cap_D < D || !ws.xq_tok) return false;

    const int nkb = D >> 5;
    uint32_t* xq_u32 = reinterpret_cast<uint32_t*>(ws.xq_tok);
    float* dx_dst = ws.dx_tok;
    float* sx_dst = ws.sx_tok;
    float* sx0_dst = ws.sx0_tok;
    float* sx1_dst = ws.sx1_tok;

    // SLM (for WG 0 only; unused by WGs 1..M):
    //   [0..511]:        s_mask[512] (uint8_t)
    //   [512..2559]:     s_job_idx[512] (int32_t)
    //   [2560..18943]:   s_wt[512 * 8] (float = 16,384 B)
    //   Total = 18,944 B (< 19 KiB).
    constexpr uint32_t OFF_MASK = 0u;
    constexpr uint32_t OFF_JIDX = 512u;
    constexpr uint32_t OFF_WT   = 2560u;
    constexpr uint32_t kSlmPrep = 18944u;
    constexpr int kWg = 16;

#if HY4_MOEV3_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4V3PrepAndQuant>(
            sycl::nd_range<1>(static_cast<size_t>(1 + M) * kWg, kWg),
#if HY4_MOEV3_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                es::slm_init<kSlmPrep>();
                const int wg = static_cast<int>(it.get_group(0));
                const int lt = static_cast<int>(it.get_local_id(0));  // 0..15

                if (wg == 0) {
                    // Clear 512 mask bytes (32 B/thread = 8 dwords) and 512 int32 job indices (128 B/thread).
                    es::slm_block_store<uint32_t, 8>(OFF_MASK + static_cast<uint32_t>(lt) * 32u,
                                                     es::simd<uint32_t, 8>(0u), kAl16);
                    es::slm_block_store<int32_t, 32>(OFF_JIDX + static_cast<uint32_t>(lt) * 128u,
                                                     es::simd<int32_t, 32>(-1), kAl16);
                    es::barrier();

                    if (lt == 0) {
                        const int ntot = M * topk;
                        int misses = 0;
                        for (int p = 0; p < ntot; ++p) {
                            const int m = p / topk;
                            const int e = d_idx[p];
                            if (e >= 0 && e < E) {
                                const l0v2::ExpertPtrTriple tr = d_exp_tbl[e];
                                if ((tr.flags & req_flag_mask) != 0u && tr.gate != nullptr) {
                                    // Read/modify 1 mask byte in SLM using aligned dword load/store.
                                    const uint32_t woff = OFF_MASK + static_cast<uint32_t>(e & ~3);
                                    const uint32_t sh = static_cast<uint32_t>((e & 3) * 8);
                                    es::simd<uint32_t, 1> mw = es::slm_block_load<uint32_t, 1>(woff);
                                    mw[0] |= (static_cast<uint32_t>(1u << m) << sh);
                                    es::slm_block_store<uint32_t, 1>(woff, mw);
                                    es::slm_block_store<float, 1>(
                                        OFF_WT + static_cast<uint32_t>(e * l0v2::kMaxTokV2 + m) * 4u,
                                        es::simd<float, 1>(d_w[p]));
                                } else {
                                    ++misses;
                                }
                            }
                        }
                        int nj = 0;
                        for (int e = 0; e < E; ++e) {
                            const uint32_t woff = OFF_MASK + static_cast<uint32_t>(e & ~3);
                            const uint32_t sh = static_cast<uint32_t>((e & 3) * 8);
                            const uint32_t mbyte = (es::slm_block_load<uint32_t, 1>(woff)[0] >> sh) & 0xffu;
                            if (mbyte != 0u) {
                                es::slm_block_store<int32_t, 1>(OFF_JIDX + static_cast<uint32_t>(e) * 4u,
                                                                es::simd<int32_t, 1>(nj));
                                ++nj;
                            }
                        }
                        d_njobs_out[0] = nj;
                        d_njobs_out[1] = misses;
                    }
                    es::barrier();

                    for (int e = lt; e < E; e += kWg) {
                        const int ji = es::slm_block_load<int32_t, 1>(OFF_JIDX + static_cast<uint32_t>(e) * 4u)[0];
                        if (ji < 0) continue;
                        const uint32_t woff = OFF_MASK + static_cast<uint32_t>(e & ~3);
                        const uint32_t sh = static_cast<uint32_t>((e & 3) * 8);
                        const uint32_t mask = (es::slm_block_load<uint32_t, 1>(woff)[0] >> sh) & 0xffu;
                        const l0v2::ExpertPtrTriple tr = d_exp_tbl[e];
                        l0v2::MoeJobV2 job{};
                        job.gate = tr.gate;
                        job.up = tr.up;
                        job.down = tr.down;
                        job.expert_id = e;
                        int cnt = 0;
                        es::simd<float, 8> wrow = es::slm_block_load<float, 8>(
                            OFF_WT + static_cast<uint32_t>(e * l0v2::kMaxTokV2) * 4u, kAl16);
                        for (int m = 0; m < M; ++m) {
                            if ((mask >> m) & 1u) {
                                job.tok[cnt] = m;
                                job.p[cnt] = wrow[m];
                                ++cnt;
                            }
                        }
                        job.ntok = cnt;
                        d_jobs_out[ji] = job;
                    }
                } else {
                    // WGs 1..M: quantize token `t = wg - 1` into L1-resident Q8_1 + precomputed scaled sums!
                    const int t = wg - 1;
                    for (int kb = lt; kb < nkb; kb += kWg) {
                        const size_t blk = static_cast<size_t>(t) * static_cast<size_t>(nkb) + static_cast<size_t>(kb);
                        es::simd<float, 32> xv = es::block_load<float, 32>(
                            z_dev + static_cast<size_t>(t) * static_cast<size_t>(D) + static_cast<size_t>(kb) * 32u,
                            kActCached);
                        float dd = 0.0f, sx = 0.0f, sx0 = 0.0f, sx1 = 0.0f;
                        es::simd<uint32_t, 8> q8 = quantize_q81_32_sums(xv, dd, sx, sx0, sx1);
                        es::block_store<uint32_t, 8>(xq_u32 + blk * 8u, q8);
                        dx_dst[blk] = dd;
                        sx_dst[blk] = sx;
                        sx0_dst[blk] = sx0;
                        sx1_dst[blk] = sx1;
                    }
                }
            });
    });
    g_prep_quant_fused.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool quantize_decode_tokens_v3(sycl::queue& q, const float* z_dev, MoeDecodeV3Workspace& ws, int M, int D) {
    if (!z_dev || M <= 0 || M > l0v2::kMaxTokV2 || D <= 0 || (D & 31) != 0) return false;
    if (ws.cap_M < M || ws.cap_D < D || !ws.xq_tok) return false;

    const int nkb = D >> 5;
    uint32_t* xq_u32 = reinterpret_cast<uint32_t*>(ws.xq_tok);
    float* dx_dst = ws.dx_tok;
    float* sx_dst = ws.sx_tok;
    float* sx0_dst = ws.sx0_tok;
    float* sx1_dst = ws.sx1_tok;

#if HY4_MOEV3_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4V3QuantOnly>(
            sycl::range<2>(static_cast<size_t>(M), static_cast<size_t>(nkb)),
#if HY4_MOEV3_GRF_PROP
            props,
#endif
            [=](sycl::id<2> id) SYCL_ESIMD_KERNEL {
                const int t = static_cast<int>(id[0]);
                const int kb = static_cast<int>(id[1]);
                const size_t blk = static_cast<size_t>(t) * static_cast<size_t>(nkb) + static_cast<size_t>(kb);
                es::simd<float, 32> xv = es::block_load<float, 32>(
                    z_dev + static_cast<size_t>(t) * static_cast<size_t>(D) + static_cast<size_t>(kb) * 32u,
                    kActCached);
                float dd = 0.0f, sx = 0.0f, sx0 = 0.0f, sx1 = 0.0f;
                es::simd<uint32_t, 8> q8 = quantize_q81_32_sums(xv, dd, sx, sx0, sx1);
                es::block_store<uint32_t, 8>(xq_u32 + blk * 8u, q8);
                dx_dst[blk] = dd;
                sx_dst[blk] = sx;
                sx0_dst[blk] = sx0;
                sx1_dst[blk] = sx1;
            });
    });
    return true;
}

bool moe_decode_raw_prequant_v3(sycl::queue& q,
                                int gate_fmt, int up_fmt, int dn_fmt,
                                const l0v2::MoeJobV2* d_jobs, const int32_t* d_njobs,
                                int max_jobs, int M,
                                float* zout_dev,
                                MoeDecodeV3Workspace& ws,
                                int D, int F, float swiglu_clamp) {
    if (!d_jobs || !d_njobs || !zout_dev || max_jobs <= 0 || M <= 0 || M > l0v2::kMaxTokV2) return false;
    if (!moe_decode_v3_supported(gate_fmt, D) || !moe_decode_v3_supported(up_fmt, D) ||
        !moe_decode_v3_supported(dn_fmt, F)) {
        return false;
    }
    const bool is_mixed = (gate_fmt != up_fmt);
    if (ws.cap_jobs < max_jobs || ws.cap_M < M || ws.cap_D < D || ws.cap_F < F || (is_mixed && !ws.has_mixed)) {
        return false;
    }

    auto dispatch_rmax = [&](auto fn) {
        if (M == 1) {
            g_r1_calls.fetch_add(1, std::memory_order_relaxed);
            fn(std::integral_constant<int, 1>{});
        } else if (M <= 4) {
            g_r4_calls.fetch_add(1, std::memory_order_relaxed);
            fn(std::integral_constant<int, 4>{});
        } else {
            g_r8_calls.fetch_add(1, std::memory_order_relaxed);
            fn(std::integral_constant<int, 8>{});
        }
    };

    // Launch 1 (of 3): Gate + Up + Clamped-SwiGLU -> Q8_1 hidden activations (`KS=2`, `MT=1`, `0 B` spills!)
    if (!is_mixed) {
        const uint32_t* gu_grid = grid_ptr_for_fmt(q, gate_fmt);
        const bool ok_gu = dispatch_raw_v3_fmt(gate_fmt, [&](auto ftag) {
            constexpr int FMT = decltype(ftag)::value;
            dispatch_rmax([&](auto rtag) {
                launch_dec_gu_fused_v3<FMT, decltype(rtag)::value>(
                    q, d_jobs, d_njobs,
                    ws.xq_tok, ws.dx_tok, ws.sx_tok, ws.sx0_tok, ws.sx1_tok,
                    ws.hq_dec, ws.dh_dec, ws.sh_dec, ws.sh0_dec, ws.sh1_dec,
                    gu_grid, max_jobs, D, F, swiglu_clamp);
            });
        });
        if (!ok_gu) return false;
        g_gu_fused_ks2.fetch_add(1, std::memory_order_relaxed);
    } else {
        const uint32_t* g_grid = grid_ptr_for_fmt(q, gate_fmt);
        const uint32_t* u_grid = grid_ptr_for_fmt(q, up_fmt);
        const bool ok_g = dispatch_raw_v3_fmt(gate_fmt, [&](auto ftag) {
            constexpr int FMT = decltype(ftag)::value;
            if (M == 1) launch_dec_proj_v3<FMT, 1>(q, d_jobs, d_njobs, 0, ws.xq_tok, ws.dx_tok, ws.sx_tok, ws.sx0_tok, ws.sx1_tok, ws.g_tmp, g_grid, max_jobs, F, D);
            else if (M <= 4) launch_dec_proj_v3<FMT, 4>(q, d_jobs, d_njobs, 0, ws.xq_tok, ws.dx_tok, ws.sx_tok, ws.sx0_tok, ws.sx1_tok, ws.g_tmp, g_grid, max_jobs, F, D);
            else launch_dec_proj_v3<FMT, 8>(q, d_jobs, d_njobs, 0, ws.xq_tok, ws.dx_tok, ws.sx_tok, ws.sx0_tok, ws.sx1_tok, ws.g_tmp, g_grid, max_jobs, F, D);
        });
        const bool ok_u = dispatch_raw_v3_fmt(up_fmt, [&](auto ftag) {
            constexpr int FMT = decltype(ftag)::value;
            if (M == 1) launch_dec_proj_v3<FMT, 1>(q, d_jobs, d_njobs, 1, ws.xq_tok, ws.dx_tok, ws.sx_tok, ws.sx0_tok, ws.sx1_tok, ws.u_tmp, u_grid, max_jobs, F, D);
            else if (M <= 4) launch_dec_proj_v3<FMT, 4>(q, d_jobs, d_njobs, 1, ws.xq_tok, ws.dx_tok, ws.sx_tok, ws.sx0_tok, ws.sx1_tok, ws.u_tmp, u_grid, max_jobs, F, D);
            else launch_dec_proj_v3<FMT, 8>(q, d_jobs, d_njobs, 1, ws.xq_tok, ws.dx_tok, ws.sx_tok, ws.sx0_tok, ws.sx1_tok, ws.u_tmp, u_grid, max_jobs, F, D);
        });
        if (!ok_g || !ok_u) return false;

        const int nkb_ff = F >> 5;
        uint32_t* hq_u32 = reinterpret_cast<uint32_t*>(ws.hq_dec);
        float* dh_dst = ws.dh_dec;
        float* sh_dst = ws.sh_dec;
        float* sh0_dst = ws.sh0_dec;
        float* sh1_dst = ws.sh1_dec;
        const float* g_src = ws.g_tmp;
        const float* u_src = ws.u_tmp;
#if HY4_MOEV3_GRF_PROP
        sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
        q.submit([&](sycl::handler& h) {
            h.parallel_for<KHy4V3MixedSwiglu>(
                sycl::range<2>(static_cast<size_t>(max_jobs), static_cast<size_t>(nkb_ff)),
#if HY4_MOEV3_GRF_PROP
                props,
#endif
                [=](sycl::id<2> id) SYCL_ESIMD_KERNEL {
                    const int j = static_cast<int>(id[0]);
                    if (j >= d_njobs[0]) return;
                    const int kb = static_cast<int>(id[1]);
                    const int cnt = d_jobs[j].ntok;
                    for (int r = 0; r < cnt; ++r) {
                        const size_t row = static_cast<size_t>(j * 8 + r);
                        const size_t off = row * static_cast<size_t>(F) + static_cast<size_t>(kb) * 32u;
                        es::simd<float, 32> gv = es::block_load<float, 32>(g_src + off);
                        es::simd<float, 32> uv = es::block_load<float, 32>(u_src + off);
                        float dd = 0.0f, sx = 0.0f, sx0 = 0.0f, sx1 = 0.0f;
                        es::simd<uint32_t, 8> q8 = swiglu_clamp_quant32_sums(gv, uv, swiglu_clamp, dd, sx, sx0, sx1);
                        const size_t ob = row * static_cast<size_t>(nkb_ff) + static_cast<size_t>(kb);
                        es::block_store<uint32_t, 8>(hq_u32 + ob * 8u, q8);
                        dh_dst[ob] = dd;
                        sh_dst[ob] = sx;
                        sh0_dst[ob] = sx0;
                        sh1_dst[ob] = sx1;
                    }
                });
        });
        g_gu_mixed_ks2.fetch_add(1, std::memory_order_relaxed);
    }

    // Launch 2 (of 3): Down Projection (`KS=2`, `MT=1`, `0 B` spills!) -> `ws.dec_y[j*8 + r, D]` (L2-resident!)
    {
        const uint32_t* dn_grid = grid_ptr_for_fmt(q, dn_fmt);
        const bool ok_dn = dispatch_raw_v3_fmt(dn_fmt, [&](auto ftag) {
            constexpr int FMT = decltype(ftag)::value;
            if (M == 1) launch_dec_proj_v3<FMT, 1>(q, d_jobs, d_njobs, 2, ws.hq_dec, ws.dh_dec, ws.sh_dec, ws.sh0_dec, ws.sh1_dec, ws.dec_y, dn_grid, max_jobs, D, F);
            else if (M <= 4) launch_dec_proj_v3<FMT, 4>(q, d_jobs, d_njobs, 2, ws.hq_dec, ws.dh_dec, ws.sh_dec, ws.sh0_dec, ws.sh1_dec, ws.dec_y, dn_grid, max_jobs, D, F);
            else launch_dec_proj_v3<FMT, 8>(q, d_jobs, d_njobs, 2, ws.hq_dec, ws.dh_dec, ws.sh_dec, ws.sh0_dec, ws.sh1_dec, ws.dec_y, dn_grid, max_jobs, D, F);
        });
        if (!ok_dn) return false;
        g_dn_ks2.fetch_add(1, std::memory_order_relaxed);
    }

    // Launch 3 (of 3): Deterministic ascending-job-order weighted scatter into `zout_dev[M, D]` (0-ULP M=1 == M=2..8!)
    {
        const int nchunks = D >> 5;
        const float* dec_y = ws.dec_y;
#if HY4_MOEV3_GRF_PROP
        sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
        q.submit([&](sycl::handler& h) {
            h.parallel_for<KHy4V3DecScatter>(
                sycl::range<2>(static_cast<size_t>(M), static_cast<size_t>(nchunks)),
#if HY4_MOEV3_GRF_PROP
                props,
#endif
                [=](sycl::id<2> id) SYCL_ESIMD_KERNEL {
                    const int m = static_cast<int>(id[0]);
                    const int c = static_cast<int>(id[1]) * 32;
                    const int nj = d_njobs[0];
                    es::simd<float, 32> acc(0.0f);
                    for (int j = 0; j < nj; ++j) {
                        const int cnt = d_jobs[j].ntok;
                        for (int r = 0; r < cnt; ++r) {
                            if (d_jobs[j].tok[r] == m) {
                                const float w = d_jobs[j].p[r];
                                es::simd<float, 32> yv = es::block_load<float, 32>(
                                    dec_y + static_cast<size_t>(j * 8 + r) * static_cast<size_t>(D) + c, kActCached);
                                acc += yv * w;
                                break;
                            }
                        }
                    }
                    es::block_store<float, 32>(zout_dev + static_cast<size_t>(m) * static_cast<size_t>(D) + c, acc);
                });
        });
        g_scatter_v3.fetch_add(1, std::memory_order_relaxed);
    }

    g_decode_v3_calls.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool moe_decode_raw_v3(sycl::queue& q,
                       int gate_fmt, int up_fmt, int dn_fmt,
                       const l0v2::MoeJobV2* d_jobs, const int32_t* d_njobs,
                       int max_jobs, int M,
                       const float* z_dev, float* zout_dev,
                       MoeDecodeV3Workspace& ws,
                       int D, int F, float swiglu_clamp) {
    if (!z_dev) return false;
    if (!ws.ensure(q, max_jobs, M, D, F, gate_fmt != up_fmt)) return false;
    if (!quantize_decode_tokens_v3(q, z_dev, ws, M, D)) return false;
    return moe_decode_raw_prequant_v3(q, gate_fmt, up_fmt, dn_fmt, d_jobs, d_njobs,
                                      max_jobs, M, zout_dev, ws, D, F, swiglu_clamp);
}

MoeDecodeV3Stats get_moe_decode_v3_stats() {
    MoeDecodeV3Stats s{};
    s.prep_quant_fused_launches = g_prep_quant_fused.load(std::memory_order_relaxed);
    s.decode_v3_calls = g_decode_v3_calls.load(std::memory_order_relaxed);
    s.gu_fused_ks2_launches = g_gu_fused_ks2.load(std::memory_order_relaxed);
    s.gu_mixed_ks2_launches = g_gu_mixed_ks2.load(std::memory_order_relaxed);
    s.dn_ks2_launches = g_dn_ks2.load(std::memory_order_relaxed);
    s.scatter_launches = g_scatter_v3.load(std::memory_order_relaxed);
    s.r1_calls = g_r1_calls.load(std::memory_order_relaxed);
    s.r4_calls = g_r4_calls.load(std::memory_order_relaxed);
    s.r8_calls = g_r8_calls.load(std::memory_order_relaxed);
    return s;
}

void reset_moe_decode_v3_stats() {
    g_prep_quant_fused.store(0, std::memory_order_relaxed);
    g_decode_v3_calls.store(0, std::memory_order_relaxed);
    g_gu_fused_ks2.store(0, std::memory_order_relaxed);
    g_gu_mixed_ks2.store(0, std::memory_order_relaxed);
    g_dn_ks2.store(0, std::memory_order_relaxed);
    g_scatter_v3.store(0, std::memory_order_relaxed);
    g_r1_calls.store(0, std::memory_order_relaxed);
    g_r4_calls.store(0, std::memory_order_relaxed);
    g_r8_calls.store(0, std::memory_order_relaxed);
}

}  // namespace xe2_v3
}  // namespace hy4s
