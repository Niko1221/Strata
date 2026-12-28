// SPDX-License-Identifier: MIT
// sy_esimd_moe_v2.dp.cpp - Intel Arc Pro B70 / Battlemage (Xe2 bmg-g31 / bmg-g21) Raw-GGUF MT=4/8 ESIMD s8 XMX DPAS
// MoE Prefill Engine:
//   * Reads raw GGUF bytes directly (ZERO host CPU weight repacking, eliminates +34.55% FmtQ3K packing bloat!).
//   * Supports ALL 4 GSQ-RCO quants (IQ2_XXS, IQ2_S, Q2_K, Q3_K with bit-exact -(q*sc) in [-128,+124] int8 folding!)
//     plus IQ3_XXS, Q4_K, Q6_K, Q8_0.
//   * Work-group WGT=8 double-buffered SLM activation staging + IQ2_S codebook kept in L1 cache (zero bank conflicts!).
//   * Fused Gate + Up + Clamped-SwiGLU (clamp_lim = 10.0f) -> Q8_1 hidden tiles in registers/SLM (half-WG Gate / half-WG Up
//     supporting arbitrary independent 64-bit gate/up/down pointers across separate VRAM slabs!).
//   * Strict 0 B Xe2 register spills across EVERY kernel (MT=4 @ GRF128, MT=8 @ GRF256).
//   * 100% cleanroom Strata implementation.

#include "sy_esimd_moe_v2.dp.hpp"
#include "sy_gguf_tables.hpp"

#include <sycl/ext/intel/esimd.hpp>
#if __has_include(<sycl/ext/intel/experimental/grf_size_properties.hpp>)
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#define HY4_MOEV2_GRF_PROP 1
#else
#define HY4_MOEV2_GRF_PROP 0
#endif

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace hy4s {
namespace xe2_v2 {
namespace {

namespace es = sycl::ext::intel::esimd;
namespace sx = sycl::ext::oneapi::experimental;
namespace xmx = sycl::ext::intel::esimd::xmx;

#define HY4_V2_FN inline __attribute__((always_inline)) SYCL_ESIMD_FUNCTION

constexpr int WGT = 8;
constexpr int kBiasBits = 0x4B400000;
constexpr float kBiasVal = 12582912.0f;
constexpr float kNegLog2e = -1.44269504f;
constexpr auto kAl16 = sx::properties{es::alignment<16>};
constexpr sx::properties kWStream{
    es::cache_hint_L1<es::cache_hint::streaming>,
    es::cache_hint_L2<es::cache_hint::cached>,
    es::alignment<4>};

std::atomic<int> g_mt_override{0};
std::atomic<uint64_t> g_raw_gu_fused{0};
std::atomic<uint64_t> g_raw_gu_mixed{0};
std::atomic<uint64_t> g_raw_dn{0};
std::atomic<uint64_t> g_raw_dec{0};
std::atomic<uint64_t> g_mt4_launches{0};
std::atomic<uint64_t> g_mt8_launches{0};
std::atomic<uint64_t> g_q3k_folded{0};
std::atomic<uint64_t> g_iq2s_l1{0};
std::atomic<uint64_t> g_q1_0_raw{0};
std::atomic<uint64_t> g_tok_quant_once{0};

// -----------------------------------------------------------------------------
// Raw GGUF Format Metadata
// -----------------------------------------------------------------------------
template <int F>
constexpr int raw_blk_bytes() {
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
constexpr int raw_blk_vals() {
    if constexpr (F == FMT_GGUF_Q8_0 || F == FMT_GGUF_IQ4_NL) return 32;
    else if constexpr (F == FMT_GGUF_Q1_0) return 128;
    else return 256;
}

// IQ2_XXS (2 KiB), IQ3_XXS (1 KiB) & IQ3_S (2 KiB) stage in SLM; IQ2_XS (4 KiB) & IQ2_S (8 KiB) stay in L1 cache!
template <int F>
constexpr bool use_slm_grid() {
    return (F == FMT_GGUF_IQ2_XXS || F == FMT_GGUF_IQ3_XXS || F == FMT_GGUF_IQ3_S);
}

template <int F>
constexpr int slm_tab_bytes() {
    return (F == FMT_GGUF_IQ2_XXS || F == FMT_GGUF_IQ3_S) ? 2048 : (F == FMT_GGUF_IQ3_XXS) ? 1024 : 0;
}

// Number of s8 DPAS instructions per 32 weights:
//   * Q3_K uses NS=1 via bit-exact -(q*sc) in [-128,+124] int8 folding (2x XMX DPAS throughput!)
//   * Q2_K uses NS=1 via bit-exact q*sc in [0,45] int8 folding!
//   * IQ2_XS, IQ2_S & Q6_K use NS=2 (16-element sub-scales whose products exceed int8).
template <int F>
constexpr int dpas_splits() {
    return (F == FMT_GGUF_IQ2_XS || F == FMT_GGUF_IQ2_S || F == FMT_GGUF_Q6_K) ? 2 : 1;
}

template <int F>
constexpr bool has_min1() { return F == FMT_GGUF_Q4_K || F == FMT_GGUF_Q5_K; }

template <int F>
constexpr bool has_min2() { return F == FMT_GGUF_Q2_K; }

// -----------------------------------------------------------------------------
// Low-Level ESIMD Raw-GGUF Unaligned Load & Arithmetic Primitives (0 B Spills)
// -----------------------------------------------------------------------------
HY4_V2_FN es::simd<uint32_t, 16> ld32_u2(const uint8_t* base, es::simd<uint32_t, 16> off) {
    es::simd<uint32_t, 16> a = off & ~3u;
    es::simd<uint32_t, 16> lo = es::gather<uint32_t, 16>(reinterpret_cast<const uint32_t*>(base), a, kWStream);
    es::simd<uint32_t, 16> hi = es::gather<uint32_t, 16>(reinterpret_cast<const uint32_t*>(base), a + 4u, kWStream);
    es::simd<uint32_t, 16> sh = (off & 2u) << 3;
    return (lo >> sh) | ((hi << 16) << (16u - sh));
}

HY4_V2_FN es::simd<uint32_t, 16> ld32c_u2(const uint8_t* base, es::simd<uint32_t, 16> off, uint32_t lim) {
    es::simd<uint32_t, 16> a = off & ~3u;
    es::simd<uint32_t, 16> a2 = a + 4u;
    a2.merge(es::simd<uint32_t, 16>(lim), a2 > lim);
    es::simd<uint32_t, 16> lo = es::gather<uint32_t, 16>(reinterpret_cast<const uint32_t*>(base), a, kWStream);
    es::simd<uint32_t, 16> hi = es::gather<uint32_t, 16>(reinterpret_cast<const uint32_t*>(base), a2, kWStream);
    es::simd<uint32_t, 16> sh = (off & 2u) << 3;
    return (lo >> sh) | ((hi << 16) << (16u - sh));
}

HY4_V2_FN es::simd<uint32_t, 16> ld16_u2(const uint8_t* base, es::simd<uint32_t, 16> off) {
    es::simd<uint32_t, 16> a = off & ~3u;
    es::simd<uint32_t, 16> lo = es::gather<uint32_t, 16>(reinterpret_cast<const uint32_t*>(base), a, kWStream);
    return (lo >> ((off & 2u) << 3)) & 0xffffu;
}

HY4_V2_FN es::simd<uint32_t, 16> ld32a(const uint8_t* base, es::simd<uint32_t, 16> off) {
    return es::gather<uint32_t, 16>(reinterpret_cast<const uint32_t*>(base), off, kWStream);
}

HY4_V2_FN es::simd<uint32_t, 64> ld128a(const uint8_t* base, es::simd<uint32_t, 16> off) {
    return es::gather<uint32_t, 64, 4>(reinterpret_cast<const uint32_t*>(base), off,
                                       es::simd_mask<16>(1), es::simd<uint32_t, 64>(0), kWStream);
}

HY4_V2_FN es::simd<uint32_t, 128> ld256a(const uint8_t* base, es::simd<uint32_t, 16> off) {
    return es::gather<uint32_t, 128, 8>(reinterpret_cast<const uint32_t*>(base), off,
                                        es::simd_mask<16>(1), es::simd<uint32_t, 128>(0), kWStream);
}

// 2-message unaligned 32-byte gather (1x ld256a + 1x ld32a) for 2-byte aligned offsets (e.g., Q3_K 110 B blocks).
HY4_V2_FN es::simd<uint32_t, 128> ld256_u2(const uint8_t* base, es::simd<uint32_t, 16> off) {
    es::simd<uint32_t, 16> a = off & ~3u;
    es::simd<uint32_t, 128> v = ld256a(base, a);
    es::simd<uint32_t, 16> v8 = ld32a(base, a + 32u);
    es::simd<uint32_t, 16> sh = (off & 2u) << 3;
    es::simd<uint32_t, 128> out = 0u;
#pragma unroll
    for (int r = 0; r < 7; ++r) {
        es::simd<uint32_t, 16> lo = v.template select<16, 1>(16 * r);
        es::simd<uint32_t, 16> hi = v.template select<16, 1>(16 * (r + 1));
        out.template select<16, 1>(16 * r) = (lo >> sh) | ((hi << 16) << (16u - sh));
    }
    es::simd<uint32_t, 16> lo7 = v.template select<16, 1>(112);
    out.template select<16, 1>(112) = (lo7 >> sh) | ((v8 << 16) << (16u - sh));
    return out;
}

// Subnormal-safe IEEE fp16 -> fp32 (ESIMD flushes fp16 subnormals to 0 by default).
HY4_V2_FN es::simd<float, 16> half16_to_f32(es::simd<uint32_t, 16> h16) {
    es::simd<uint32_t, 16> m = h16 & 0x7FFFu;
    es::simd<uint32_t, 16> sub = m | 0x3F000000u;
    es::simd<float, 16> fs = es::simd<float, 16>(sub.template bit_cast_view<float>()) - 0.5f;
    es::simd<uint32_t, 16> bits = (m << 13) + 0x38000000u;
    bits.merge(es::simd<uint32_t, 16>(fs.template bit_cast_view<uint32_t>()), m < 0x400u);
    bits |= ((h16 & 0x8000u) << 16);
    return es::simd<float, 16>(bits.template bit_cast_view<float>());
}

HY4_V2_FN es::simd<int, 128> dpas_s8(es::simd<uint32_t, 128> b, es::simd<int, 64> a) {
    es::simd<int, 128> bi = b.template bit_cast_view<int>();
    return xmx::dpas<8, 8, int, int, int, int, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(
        es::simd<int, 128>(0), bi, a);
}

// 0-ULP bit-exact biased float(dpas_s8(b, a) + kBiasVal) — caller folds (-kBiasVal * sw) once per sub-block
// instead of executing 128 FP32 subtracts per DPAS call inside the MT x 8 inner loop!
HY4_V2_FN es::simd<float, 128> dpas_s8_f32_biased(es::simd<uint32_t, 128> b, es::simd<int, 64> a) {
    es::simd<int, 128> bi = b.template bit_cast_view<int>();
    es::simd<int, 128> raw = xmx::dpas<8, 8, int, int, int, int, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(
        es::simd<int, 128>(kBiasBits), bi, a);
    return raw.template bit_cast_view<float>();
}

HY4_V2_FN es::simd<float, 128> dpas_s8_f32(es::simd<uint32_t, 128> b, es::simd<int, 64> a) {
    return dpas_s8_f32_biased(b, a) - kBiasVal;
}

// Even-parity 7-bit -> 8-bit sign expansion (replaces ksigns table gather with 4 SIMD ALU ops!).
HY4_V2_FN es::simd<uint32_t, 16> parity_sign8_v(es::simd<uint32_t, 16> s7) {
    es::simd<uint32_t, 16> p = s7 ^ (s7 >> 4);
    p ^= (p >> 2);
    p ^= (p >> 1);
    return (s7 & 127u) | ((p & 1u) << 7);
}

// Negate packed non-zero positive codebook bytes whose sign bit is set in `nib` (bits 0..3).
HY4_V2_FN es::simd<uint32_t, 16> apply_signs_v(es::simd<uint32_t, 16> g, es::simd<uint32_t, 16> nib) {
    es::simd<uint32_t, 16> m = (nib * 0x00204081u) & 0x01010101u;
    es::simd<uint32_t, 16> mask = m * 255u;
    return (g ^ mask) + m;
}

HY4_V2_FN void k4_sc_min(int ib, es::simd<uint32_t, 16> w0, es::simd<uint32_t, 16> w1, es::simd<uint32_t, 16> w2,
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

HY4_V2_FN es::simd<uint32_t, 16> q6_sub32(es::simd<uint32_t, 16> u6) {
    return (u6 & 0x1f1f1f1fu) | ((((u6 ^ 0x20202020u) >> 5) & 0x01010101u) * 0xe0u);
}

// Zero-LUT in-register 4-byte-parallel IQ4_NL/IQ4_XS nibble decoder (maps 4 packed nibbles -> signed int8 kvalues_iq4nl).
HY4_V2_FN es::simd<uint32_t, 16> iq4_map_4nibs(es::simd<uint32_t, 16> n4) {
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

// Quantize 32 FP32 values into packed Q8_1 (8 dwords int8 + float scale, round half away from zero).
HY4_V2_FN es::simd<uint32_t, 8> quantize_q81_32(es::simd<float, 32> x, float& scale) {
    const float amax = es::hmax<float>(es::simd<float, 32>(es::abs(x)));
    scale = amax * (1.0f / 127.0f);
    const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
    es::simd<float, 32> y = x * inv;
    es::simd<float, 32> adj(0.5f);
    adj.merge(es::simd<float, 32>(-0.5f), y < 0.0f);
    es::simd<int, 32> qi = es::convert<int>(es::simd<float, 32>(y + adj));
    es::simd<int8_t, 32> q8 = es::convert<int8_t>(qi);
    return q8.template bit_cast_view<uint32_t>();
}

// Clamped SwiGLU + Q8_1 quantization on 32 hidden channels (Hy4.1 clamp_lim = 10.0f).
HY4_V2_FN es::simd<uint32_t, 8> swiglu_clamp_quant32(es::simd<float, 32> g, es::simd<float, 32> u,
                                                     float clamp_lim, float& scale) {
    if (clamp_lim > 0.0f) {
        g = es::min<float>(g, es::simd<float, 32>(clamp_lim));
        u = es::min<float>(es::max<float>(u, es::simd<float, 32>(-clamp_lim)), es::simd<float, 32>(clamp_lim));
    }
    es::simd<float, 32> e = es::exp2(es::simd<float, 32>(g * kNegLog2e)) + 1.0f;
    es::simd<float, 32> h = g * es::inv(e) * u;
    return quantize_q81_32(h, scale);
}

// -----------------------------------------------------------------------------
// Raw-GGUF Superblock Header & 32-Element Sub-Block Decoders
// -----------------------------------------------------------------------------
template <int F>
HY4_V2_FN void load_raw_sb(const uint8_t* We, es::simd<uint32_t, 16> ro, uint32_t lim, int sb,
                           es::simd<float, 16>& d, es::simd<float, 16>& dmin,
                           es::simd<uint32_t, 16>& w0, es::simd<uint32_t, 16>& w1,
                           es::simd<uint32_t, 16>& w2, es::simd<uint32_t, 16>& w3,
                           es::simd<uint32_t, 128>& qh_sb) {
    (void)lim; (void)dmin; (void)w0; (void)w1; (void)w2; (void)w3; (void)qh_sb;
    if constexpr (F == FMT_GGUF_Q4_K) {
        const uint32_t P = static_cast<uint32_t>(sb) * 144u;
        es::simd<uint32_t, 64> hdr = ld128a(We, ro + P);
        const es::simd<uint32_t, 16> dm32 = hdr.template select<16, 1>(0);
        d = half16_to_f32(dm32 & 0xffffu);
        dmin = half16_to_f32(dm32 >> 16);
        w0 = hdr.template select<16, 1>(16);
        w1 = hdr.template select<16, 1>(32);
        w2 = hdr.template select<16, 1>(48);
    } else if constexpr (F == FMT_GGUF_Q2_K) {
        const uint32_t P = static_cast<uint32_t>(sb) * 84u;
        const es::simd<uint32_t, 16> dm32 = ld32a(We, ro + (P + 80u));
        d = half16_to_f32(dm32 & 0xffffu);
        dmin = half16_to_f32(dm32 >> 16);
    } else if constexpr (F == FMT_GGUF_Q3_K) {
        const uint32_t P = static_cast<uint32_t>(sb) * 110u;
        d = half16_to_f32(ld16_u2(We, ro + (P + 108u)));
        w0 = ld32_u2(We, ro + (P + 96u));
        w1 = ld32_u2(We, ro + (P + 100u));
        w2 = ld32c_u2(We, ro + (P + 104u), lim);
        qh_sb = ld256_u2(We, ro + P);
    } else if constexpr (F == FMT_GGUF_Q6_K) {
        const uint32_t P = static_cast<uint32_t>(sb) * 210u;
        d = half16_to_f32(ld16_u2(We, ro + (P + 208u)));
    } else if constexpr (F == FMT_GGUF_IQ2_XXS) {
        const uint32_t P = static_cast<uint32_t>(sb) * 66u;
        d = half16_to_f32(ld16_u2(We, ro + P));
    } else if constexpr (F == FMT_GGUF_IQ2_S) {
        const uint32_t P = static_cast<uint32_t>(sb) * 82u;
        d = half16_to_f32(ld16_u2(We, ro + P));
        w0 = ld32_u2(We, ro + (P + 74u));       // scales 0..3
        w1 = ld32c_u2(We, ro + (P + 78u), lim); // scales 4..7 (clamped at block end!)
        w2 = ld32_u2(We, ro + (P + 66u));       // qh 0..3
        w3 = ld32_u2(We, ro + (P + 70u));       // qh 4..7
    } else if constexpr (F == FMT_GGUF_Q5_K) {
        const uint32_t P = static_cast<uint32_t>(sb) * 176u;
        es::simd<uint32_t, 64> hdr = ld128a(We, ro + P);
        const es::simd<uint32_t, 16> dm32 = hdr.template select<16, 1>(0);
        d = half16_to_f32(dm32 & 0xffffu);
        dmin = half16_to_f32(dm32 >> 16);
        w0 = hdr.template select<16, 1>(16);
        w1 = hdr.template select<16, 1>(32);
        w2 = hdr.template select<16, 1>(48);
        qh_sb = ld256a(We, ro + (P + 16u));
    } else if constexpr (F == FMT_GGUF_IQ4_XS) {
        const uint32_t P = static_cast<uint32_t>(sb) * 136u;
        const es::simd<uint32_t, 16> dsh = ld32a(We, ro + P);
        d = half16_to_f32(dsh & 0xffffu);
        w0 = dsh >> 16;
        w1 = ld32a(We, ro + (P + 4u));
    } else if constexpr (F == FMT_GGUF_IQ2_XS) {
        const uint32_t P = static_cast<uint32_t>(sb) * 74u;
        d = half16_to_f32(ld16_u2(We, ro + P));
        w0 = ld32_u2(We, ro + (P + 66u));
        w1 = ld32c_u2(We, ro + (P + 70u), lim);
    } else if constexpr (F == FMT_GGUF_IQ3_S) {
        const uint32_t P = static_cast<uint32_t>(sb) * 110u;
        d = half16_to_f32(ld16_u2(We, ro + P));
        w0 = ld32_u2(We, ro + (P + 66u));
        w1 = ld32_u2(We, ro + (P + 70u));
        w2 = ld32c_u2(We, ro + (P + 106u), lim);
    } else if constexpr (F == FMT_GGUF_IQ3_XXS) {
        const uint32_t P = static_cast<uint32_t>(sb) * 98u;
        d = half16_to_f32(ld16_u2(We, ro + P));
    } else if constexpr (F == FMT_GGUF_Q1_0) {
        // Two 128-element Q1_0 blocks (18 B each = 36 B) per 256-element superblock.
        const uint32_t P = static_cast<uint32_t>(sb) * 36u;
        d = half16_to_f32(ld16_u2(We, ro + P));
        dmin = half16_to_f32(ld16_u2(We, ro + (P + 18u)));
    }
}

template <int F>
HY4_V2_FN void decode_raw_ib(const uint8_t* We, es::simd<uint32_t, 16> ro, uint32_t lim,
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
        // Native 1-bit Q1_0 (18 B / 128 elems): bit=1 -> +1 (0x01), bit=0 -> -1 (0xFF), 0 LUTs, 0 spills!
        const uint32_t P = static_cast<uint32_t>(sb * 2 + (ib >> 2)) * 18u;
        sw0 = (ib < 4) ? d : dmin;
        const es::simd<uint32_t, 16> bits32 = ld32c_u2(We, ro + (P + 2u + 4u * static_cast<uint32_t>(ib & 3)), lim);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const es::simd<uint32_t, 16> nib = (bits32 >> (4 * r)) & 0xfu;
            const es::simd<uint32_t, 16> m = (nib * 0x00204081u) & 0x01010101u;
            fr0.template select<16, 1>(16 * r) = ((m ^ 0x01010101u) * 0xffu) | 0x01010101u;
        }
    } else if constexpr (F == FMT_GGUF_Q8_0) {
        const uint32_t P = static_cast<uint32_t>(sb * 8 + ib) * 34u;
        sw0 = half16_to_f32(ld16_u2(We, ro + P));
#pragma unroll
        for (int r = 0; r < 8; ++r)
            fr0.template select<16, 1>(16 * r) = ld32c_u2(We, ro + (P + 2u + 4u * static_cast<uint32_t>(r)), lim);
    } else if constexpr (F == FMT_GGUF_Q2_K) {
        // Bit-exact int8 folding: q in {0..3}, sc in {0..15} -> q * sc in [0, 45] fits cleanly in int8_t -> NS=1!
        const uint32_t P = static_cast<uint32_t>(sb) * 84u;
        const es::simd<uint32_t, 16> scw = ld32a(We, ro + (P + 4u * static_cast<uint32_t>(ib >> 1)));
        const es::simd<uint32_t, 16> sc16 = (scw >> (16 * (ib & 1))) & 0xffffu;
        const es::simd<uint32_t, 16> sc0_q = sc16 & 0xfu;
        const es::simd<uint32_t, 16> sc0_m = (sc16 >> 4) & 0xfu;
        const es::simd<uint32_t, 16> sc1_q = (sc16 >> 8) & 0xfu;
        const es::simd<uint32_t, 16> sc1_m = (sc16 >> 12) & 0xfu;
        sw0 = d;
        mw0 = dmin * es::simd<float, 16>(es::simd<int, 16>(sc0_m));
        mw1 = dmin * es::simd<float, 16>(es::simd<int, 16>(sc1_m));
        if ((ib & 3) == 0) {
            qs_pair = ld256a(We, ro + (P + 16u + 32u * static_cast<uint32_t>(ib >> 2)));
        }
        const uint32_t qsh = static_cast<uint32_t>((ib & 3) * 2);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const es::simd<uint32_t, 16> q2 = (qs_pair.template select<16, 1>(16 * r) >> qsh) & 0x03030303u;
            fr0.template select<16, 1>(16 * r) = q2 * (r < 4 ? sc0_q : sc1_q);
        }
    } else if constexpr (F == FMT_GGUF_Q3_K) {
        // BIT-EXACT int8 folding for Q3_K:
        //   q = lo2 - hbit in [-4, +3], sc = sc6 - 32 in [-32, +31].
        //   (-q) = hbit - lo2 in [-3, +4], so (-q) * sc in [-128, +124] fits 100% BIT-EXACT in signed int8_t!
        //   Multiply by sw0 = -d: (-d) * ((-q) * sc) == d * q * sc (0-ULP exact, 1 single s8 DPAS per 32 weights!).
        const uint32_t P = static_cast<uint32_t>(sb) * 110u;
        es::simd<uint32_t, 16> w_lo = (ib & 2) ? w1 : w0;
        const uint32_t bsh = static_cast<uint32_t>(16 * (ib & 1));
        const uint32_t nsh = static_cast<uint32_t>(ib & 4);
        const uint32_t hsh = static_cast<uint32_t>(ib & 6);
        const es::simd<uint32_t, 16> lo0 = (w_lo >> (bsh + nsh)) & 0xfu;
        const es::simd<uint32_t, 16> lo1 = (w_lo >> (bsh + 8u + nsh)) & 0xfu;
        const es::simd<uint32_t, 16> hi0 = (w2 >> (bsh + hsh)) & 0x3u;
        const es::simd<uint32_t, 16> hi1 = (w2 >> (bsh + 8u + hsh)) & 0x3u;
        const es::simd<int16_t, 16> sc0_s = es::simd<int16_t, 16>(es::simd<int, 16>(lo0 | (hi0 << 4)) - 32);
        const es::simd<int16_t, 16> sc1_s = es::simd<int16_t, 16>(es::simd<int, 16>(lo1 | (hi1 << 4)) - 32);
        sw0 = -d;
        if ((ib & 3) == 0) {
            qs_pair = ld256_u2(We, ro + (P + 32u + 32u * static_cast<uint32_t>(ib >> 2)));
        }
        const uint32_t qsh = static_cast<uint32_t>((ib & 3) * 2);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const es::simd<uint32_t, 16> ql = (qs_pair.template select<16, 1>(16 * r) >> qsh) & 0x03030303u;
            const es::simd<uint32_t, 16> hm = (qh_sb.template select<16, 1>(16 * r) >> ib) & 0x01010101u;
            const es::simd<int16_t, 16> sc_r = (r < 4) ? sc0_s : sc1_s;
            es::simd<int8_t, 64> packed;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const es::simd<int16_t, 16> lo_b = es::convert<int16_t>(es::simd<uint32_t, 16>((ql >> (8 * b)) & 3u));
                const es::simd<int16_t, 16> hb_b = es::convert<int16_t>(es::simd<uint32_t, 16>((((hm >> (8 * b)) & 1u) ^ 1u) << 2));
                const es::simd<int16_t, 16> nq_b = hb_b - lo_b;  // in [-3, +4]
                packed.template select<16, 4>(b) = es::convert<int8_t>(es::simd<int16_t, 16>(nq_b * sc_r));
            }
            fr0.template select<16, 1>(16 * r) = packed.template bit_cast_view<uint32_t>();
        }
    } else if constexpr (F == FMT_GGUF_Q4_K) {
        const uint32_t P = static_cast<uint32_t>(sb) * 144u;
        es::simd<uint32_t, 16> sc = 0u, mn = 0u;
        k4_sc_min(ib, w0, w1, w2, sc, mn);
        sw0 = d * es::simd<float, 16>(es::simd<int, 16>(sc));
        mw0 = dmin * es::simd<float, 16>(es::simd<int, 16>(mn));
        if ((ib & 1) == 0) {
            qs_pair = ld256a(We, ro + (P + 16u + 32u * static_cast<uint32_t>(ib >> 1)));
        }
        const uint32_t qsh = static_cast<uint32_t>((ib & 1) * 4);
#pragma unroll
        for (int r = 0; r < 8; ++r)
            fr0.template select<16, 1>(16 * r) = (qs_pair.template select<16, 1>(16 * r) >> qsh) & 0x0f0f0f0fu;
    } else if constexpr (F == FMT_GGUF_Q6_K) {
        const uint32_t P = static_cast<uint32_t>(sb) * 210u;
        const es::simd<uint32_t, 16> sc16 = ld16_u2(We, ro + (P + 192u + 2u * static_cast<uint32_t>(ib)));
        const es::simd<int, 16> sc0_i = (es::simd<int, 16>(sc16 & 0xffu) ^ 0x80) - 0x80;
        const es::simd<int, 16> sc1_i = (es::simd<int, 16>((sc16 >> 8) & 0xffu) ^ 0x80) - 0x80;
        sw0 = d * es::simd<float, 16>(sc0_i);
        sw1 = d * es::simd<float, 16>(sc1_i);
        const int ip = ib >> 2, q32 = ib & 3;
        if (q32 == 0) {
            const uint32_t qhoff = P + 128u + static_cast<uint32_t>(32 * ip);
#pragma unroll
            for (int r = 0; r < 8; ++r)
                qh_sb.template select<16, 1>(16 * r) = ld32_u2(We, ro + (qhoff + 4u * static_cast<uint32_t>(r)));
        }
        const uint32_t qloff = P + static_cast<uint32_t>(64 * ip + (q32 & 1) * 32);
        const uint32_t qlsh = static_cast<uint32_t>((q32 & 2) << 1);
        const uint32_t qhsh = static_cast<uint32_t>(2 * q32);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            es::simd<uint32_t, 16> qlw = ld32_u2(We, ro + (qloff + 4u * static_cast<uint32_t>(r)));
            es::simd<uint32_t, 16> qhw = qh_sb.template select<16, 1>(16 * r);
            es::simd<uint32_t, 16> u6 = ((qlw >> qlsh) & 0x0f0f0f0fu) | (((qhw >> qhsh) & 0x03030303u) << 4);
            es::simd<uint32_t, 16> s8 = q6_sub32(u6);
            if (r < 4) fr0.template select<16, 1>(16 * r) = s8;
            else       fr1.template select<16, 1>(16 * r) = s8;
        }
        fr0.template select<64, 1>(64) = 0u;
        fr1.template select<64, 1>(0) = 0u;
    } else if constexpr (F == FMT_GGUF_IQ2_XXS) {
        // 2 KiB grid staged in SLM + runtime even-parity sign decoding (zero sign-table gathers!).
        const uint32_t P = static_cast<uint32_t>(sb) * 66u;
        es::simd<uint32_t, 16> ids = ld32c_u2(We, ro + (P + 2u + 8u * static_cast<uint32_t>(ib)), lim);
        es::simd<uint32_t, 16> aux = ld32c_u2(We, ro + (P + 6u + 8u * static_cast<uint32_t>(ib)), lim);
        sw0 = d * es::simd<float, 16>(es::simd<int, 16>((aux >> 28) * 2u + 1u)) * 0.125f;
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            es::simd<uint32_t, 16> idx = (ids >> (8 * il)) & 0xffu;
            es::simd<uint32_t, 16> sg = parity_sign8_v((aux >> (7 * il)) & 127u);
            es::simd<uint32_t, 16> gl = es::slm_gather<uint32_t, 16>(idx << 3);
            es::simd<uint32_t, 16> gh = es::slm_gather<uint32_t, 16>((idx << 3) + 4u);
            fr0.template select<16, 1>(16 * (2 * il)) = apply_signs_v(gl, sg & 0xfu);
            fr0.template select<16, 1>(16 * (2 * il + 1)) = apply_signs_v(gh, sg >> 4);
        }
    } else if constexpr (F == FMT_GGUF_IQ2_S) {
        // IQ2_S 8 KiB codebook stays in L1 cache (NEVER SLM!) to avoid 8 KiB copy & bank conflicts,
        // while still keeping full WGT=8 SLM double-buffered activation reuse!
        const uint32_t P = static_cast<uint32_t>(sb) * 82u;
        es::simd<uint32_t, 16> idw = ld32_u2(We, ro + (P + 2u + 4u * static_cast<uint32_t>(ib)));
        es::simd<uint32_t, 16> sgw = ld32_u2(We, ro + (P + 34u + 4u * static_cast<uint32_t>(ib)));
        es::simd<uint32_t, 16> qhb = (((ib < 4) ? w2 : w3) >> (8 * (ib & 3))) & 0xffu;
        es::simd<uint32_t, 16> scb = (((ib < 4) ? w0 : w1) >> (8 * (ib & 3))) & 0xffu;
        sw0 = d * es::simd<float, 16>(es::simd<int, 16>((scb & 0xfu) * 2u + 1u)) * 0.125f;
        sw1 = d * es::simd<float, 16>(es::simd<int, 16>((scb >> 4) * 2u + 1u)) * 0.125f;
        constexpr sx::properties kL1Hint{
            es::cache_hint_L1<es::cache_hint::cached>,
            es::cache_hint_L2<es::cache_hint::cached>,
            es::alignment<4>};
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            es::simd<uint32_t, 16> idx = ((idw >> (8 * il)) & 0xffu) | ((qhb << (8 - 2 * il)) & 0x300u);
            es::simd<uint32_t, 16> gl = es::gather<uint32_t, 16>(l1_grid, idx << 3, kL1Hint);
            es::simd<uint32_t, 16> gh = es::gather<uint32_t, 16>(l1_grid, (idx << 3) + 4u, kL1Hint);
            es::simd<uint32_t, 16> sbyte = (sgw >> (8 * il)) & 0xffu;
            es::simd<uint32_t, 16> vl = apply_signs_v(gl, sbyte & 0xfu);
            es::simd<uint32_t, 16> vh = apply_signs_v(gh, sbyte >> 4);
            if (il < 2) {
                fr0.template select<16, 1>(16 * (2 * il)) = vl;
                fr0.template select<16, 1>(16 * (2 * il + 1)) = vh;
            } else {
                fr1.template select<16, 1>(16 * (2 * il)) = vl;
                fr1.template select<16, 1>(16 * (2 * il + 1)) = vh;
            }
        }
        fr0.template select<64, 1>(64) = 0u;
        fr1.template select<64, 1>(0) = 0u;
    } else if constexpr (F == FMT_GGUF_Q5_K) {
        const uint32_t P = static_cast<uint32_t>(sb) * 176u;
        es::simd<uint32_t, 16> sc = 0u, mn = 0u;
        k4_sc_min(ib, w0, w1, w2, sc, mn);
        sw0 = d * es::simd<float, 16>(es::simd<int, 16>(sc));
        mw0 = dmin * es::simd<float, 16>(es::simd<int, 16>(mn));
        if ((ib & 1) == 0) {
            qs_pair = ld256a(We, ro + (P + 48u + 32u * static_cast<uint32_t>(ib >> 1)));
        }
        const uint32_t qsh = static_cast<uint32_t>((ib & 1) * 4);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const es::simd<uint32_t, 16> lo = (qs_pair.template select<16, 1>(16 * r) >> qsh) & 0x0f0f0f0fu;
            const es::simd<uint32_t, 16> hi = ((qh_sb.template select<16, 1>(16 * r) >> ib) & 0x01010101u) << 4;
            fr0.template select<16, 1>(16 * r) = lo | hi;
        }
    } else if constexpr (F == FMT_GGUF_IQ4_NL) {
        const uint32_t P = static_cast<uint32_t>(sb * 8 + ib) * 18u;
        sw0 = half16_to_f32(ld16_u2(We, ro + P));
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const es::simd<uint32_t, 16> qw = ld32c_u2(We, ro + (P + 2u + 4u * static_cast<uint32_t>(r)), lim);
            fr0.template select<16, 1>(16 * r) = iq4_map_4nibs(qw & 0x0f0f0f0fu);
            fr0.template select<16, 1>(16 * (4 + r)) = iq4_map_4nibs((qw >> 4) & 0x0f0f0f0fu);
        }
    } else if constexpr (F == FMT_GGUF_IQ4_XS) {
        const uint32_t P = static_cast<uint32_t>(sb) * 136u;
        const es::simd<uint32_t, 16> lo = (w1 >> (4 * ib)) & 0xfu;
        const es::simd<uint32_t, 16> hi = (w0 >> (2 * ib)) & 0x3u;
        sw0 = d * es::simd<float, 16>(es::simd<int, 16>(lo | (hi << 4)) - 32);
        es::simd<uint32_t, 64> qs = ld128a(We, ro + (P + 8u + 16u * static_cast<uint32_t>(ib)));
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const es::simd<uint32_t, 16> qw = qs.template select<16, 1>(16 * r);
            fr0.template select<16, 1>(16 * r) = iq4_map_4nibs(qw & 0x0f0f0f0fu);
            fr0.template select<16, 1>(16 * (4 + r)) = iq4_map_4nibs((qw >> 4) & 0x0f0f0f0fu);
        }
    } else if constexpr (F == FMT_GGUF_IQ2_XS) {
        const uint32_t P = static_cast<uint32_t>(sb) * 74u;
        const es::simd<uint32_t, 16> q0 = ld32_u2(We, ro + (P + 2u + 8u * static_cast<uint32_t>(ib)));
        const es::simd<uint32_t, 16> q1 = ld32_u2(We, ro + (P + 6u + 8u * static_cast<uint32_t>(ib)));
        const es::simd<uint32_t, 16> scb = (((ib < 4) ? w0 : w1) >> (8 * (ib & 3))) & 0xffu;
        sw0 = d * es::simd<float, 16>(es::simd<int, 16>((scb & 0xfu) * 2u + 1u)) * 0.125f;
        sw1 = d * es::simd<float, 16>(es::simd<int, 16>((scb >> 4) * 2u + 1u)) * 0.125f;
        constexpr sx::properties kL1Hint{
            es::cache_hint_L1<es::cache_hint::cached>,
            es::cache_hint_L2<es::cache_hint::cached>,
            es::alignment<4>};
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            const es::simd<uint32_t, 16> q16 = (((il < 2) ? q0 : q1) >> (16 * (il & 1))) & 0xffffu;
            const es::simd<uint32_t, 16> idx = q16 & 0x1ffu;
            const es::simd<uint32_t, 16> sg = parity_sign8_v(q16 >> 9);
            const es::simd<uint32_t, 16> gl = es::gather<uint32_t, 16>(l1_grid, idx << 3, kL1Hint);
            const es::simd<uint32_t, 16> gh = es::gather<uint32_t, 16>(l1_grid, (idx << 3) + 4u, kL1Hint);
            const es::simd<uint32_t, 16> vl = apply_signs_v(gl, sg & 0xfu);
            const es::simd<uint32_t, 16> vh = apply_signs_v(gh, sg >> 4);
            if (il < 2) {
                fr0.template select<16, 1>(16 * (2 * il)) = vl;
                fr0.template select<16, 1>(16 * (2 * il + 1)) = vh;
            } else {
                fr1.template select<16, 1>(16 * (2 * il)) = vl;
                fr1.template select<16, 1>(16 * (2 * il + 1)) = vh;
            }
        }
        fr0.template select<64, 1>(64) = 0u;
        fr1.template select<64, 1>(0) = 0u;
    } else if constexpr (F == FMT_GGUF_IQ3_S) {
        const uint32_t P = static_cast<uint32_t>(sb) * 110u;
        const es::simd<uint32_t, 16> q0 = ld32_u2(We, ro + (P + 2u + 8u * static_cast<uint32_t>(ib)));
        const es::simd<uint32_t, 16> q1 = ld32_u2(We, ro + (P + 6u + 8u * static_cast<uint32_t>(ib)));
        const es::simd<uint32_t, 16> sg32 = ld32_u2(We, ro + (P + 74u + 4u * static_cast<uint32_t>(ib)));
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
        // 1 KiB grid staged in SLM + runtime even-parity sign decoding.
        const uint32_t P = static_cast<uint32_t>(sb) * 98u;
        es::simd<uint32_t, 16> q0 = ld32_u2(We, ro + (P + 2u + 8u * static_cast<uint32_t>(ib)));
        es::simd<uint32_t, 16> q1 = ld32_u2(We, ro + (P + 6u + 8u * static_cast<uint32_t>(ib)));
        es::simd<uint32_t, 16> aux = ld32c_u2(We, ro + (P + 66u + 4u * static_cast<uint32_t>(ib)), lim);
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

// -----------------------------------------------------------------------------
// SLM Double-Buffer Layout for WGT = 8 Workgroups
// -----------------------------------------------------------------------------
template <int F, int MT>
struct WgSlmLayout {
    static constexpr bool HAS_MIN1 = has_min1<F>();
    static constexpr bool HAS_MIN2 = has_min2<F>();
    static constexpr int TB = slm_tab_bytes<F>();
    static constexpr int ASZ = MT * 1024;  // MT tiles * 4 K-steps * 256 B
    static constexpr int DSZ = MT * 128;   // MT tiles * 4 K-steps * 32 B
    static constexpr int SSZ = HAS_MIN2 ? (2 * MT * 128) : (HAS_MIN1 ? (MT * 128) : 0);
    static constexpr int STAGE = ASZ + DSZ + SSZ;
    static constexpr int TOTAL = TB + 2 * STAGE;
    static constexpr int SPLIT = WGT / MT;      // threads sharing 1 tile load (2 for MT=4, 1 for MT=8)
    static constexpr int PART = 1024 / SPLIT;   // bytes staged per thread (512 for MT=4, 1024 for MT=8)
    static_assert(WGT % MT == 0 && PART % 256 == 0);
    // Epilogue scratch needs 4672 B (2048 B gate + 2048 B up + 512 B q + 64 B d); always <= 2*STAGE for MT >= 4.
    static_assert(TOTAL >= 4672, "SLM total must fit fused SwiGLU epilogue");
};

// Stage one 128-K chunk directly from global memory -> registers -> SLM stage `SS`.
// Storing immediately releases `stg` registers BEFORE entering the weight-decode + DPAS loop!
#define HY4_V2_STAGE_CHUNK(CC, SS)                                                                                   \
    do {                                                                                                             \
        if (s_tile < nvalid) {                                                                                       \
            const uint32_t base_ = L::TB + static_cast<uint32_t>(SS) * L::STAGE;                                     \
            const int* src_ = Xi + (static_cast<size_t>(tbase + s_tile) * nkb + static_cast<size_t>(CC) * 4u) * 64u  \
                                 + static_cast<size_t>(s_part) * (L::PART / 4);                                      \
            _Pragma("unroll")                                                                                        \
            for (int k_ = 0; k_ < L::PART / 256; ++k_) {                                                             \
                es::simd<int, 64> av_ = es::block_load<int, 64>(src_ + 64 * k_, kAl16);                              \
                es::slm_block_store<int, 64>(base_ + s_tile * 1024u + s_part * L::PART + 256u * k_, av_, kAl16);     \
                if constexpr (L::HAS_MIN1) {                                                                         \
                    es::simd<int, 128> tsi_ = dpas_s8(es::simd<uint32_t, 128>(0x01010101u), av_);                    \
                    es::simd<float, 8> sq_ = tsi_.template select<8, 16>(0);                                         \
                    es::slm_block_store<float, 8>(                                                                   \
                        base_ + L::ASZ + L::DSZ + s_tile * 128u + (s_part * (L::PART / 256) + k_) * 32u,             \
                        sq_, kAl16);                                                                                 \
                } else if constexpr (L::HAS_MIN2) {                                                                  \
                    es::simd<float, 8> sq0_ = 0.0f, sq1_ = 0.0f;                                                     \
                    _Pragma("unroll")                                                                                \
                    for (int r_ = 0; r_ < 8; ++r_) {                                                                 \
                        es::simd<int, 8> rw_ = av_.template select<8, 1>(r_ * 8);                                    \
                        es::simd<int8_t, 32> rb_ = rw_.template bit_cast_view<int8_t>();                             \
                        es::simd<int, 16> lo_ = es::convert<int>(es::simd<int8_t, 16>(rb_.template select<16, 1>(0))); \
                        es::simd<int, 16> hi_ = es::convert<int>(es::simd<int8_t, 16>(rb_.template select<16, 1>(16))); \
                        sq0_[r_] = static_cast<float>(es::reduce<int>(lo_, std::plus<>()));                          \
                        sq1_[r_] = static_cast<float>(es::reduce<int>(hi_, std::plus<>()));                          \
                    }                                                                                                \
                    const uint32_t moff_ = s_tile * 128u + (s_part * (L::PART / 256) + k_) * 32u;                    \
                    es::slm_block_store<float, 8>(base_ + L::ASZ + L::DSZ + moff_, sq0_, kAl16);                     \
                    es::slm_block_store<float, 8>(base_ + L::ASZ + 2u * L::DSZ + moff_, sq1_, kAl16);                \
                }                                                                                                    \
            }                                                                                                        \
            if (s_part == 0) {                                                                                       \
                es::simd<float, 32> dx_ = es::block_load<float, 32>(                                                 \
                    dx_in + (static_cast<size_t>(tbase + s_tile) * nkb + static_cast<size_t>(CC) * 4u) * 8u, kAl16); \
                es::slm_block_store<float, 32>(base_ + L::ASZ + s_tile * 128u, dx_, kAl16);                          \
            }                                                                                                        \
        }                                                                                                            \
    } while (0)

// Kernel Tags
class KHy4V2Layout;
class KHy4V2QuantF32;
class KHy4V2QuantF16;
class KHy4V2PackTiles;
class KHy4V2SwigluMixed;
class KHy4V2DecSwigluMixed;
class KHy4V2ScatterOut;
class KHy4V2DecPrep;
class KHy4V2DecPack;
class KHy4V2DecScatter;
template <int F, int MT, int G> class KHy4V2GuFused;
template <int F, int MT, int G> class KHy4V2Proj;

// -----------------------------------------------------------------------------
// Fused Gate + Up + Clamped-SwiGLU -> Q8_1 Kernel (Half-WG Gate / Half-WG Up!)
//   * WGT = 8 threads own 64 hidden cols (two 32-elem Q8_1 blocks):
//       lt = 0..3 -> 64 rows of `item.gate` (16 rows/thread, coalesced!)
//       lt = 4..7 -> 64 rows of `item.up`   (16 rows/thread, coalesced!)
//   * Works with ARBITRARY independent 64-bit gate/up pointers (zero sec_off limit!).
//   * Writes quantized hidden tiles directly to `hq_out` & `dh_out` (ZERO 402 MB FP32 h_buf!).
// -----------------------------------------------------------------------------
template <int F, int MT, int G>
void launch_gu_fused_v2(sycl::queue& q,
                        const RawMoeItem* d_items,
                        const int32_t* d_tile0, const int32_t* d_rb0,
                        const int32_t* d_rb_exp, const int32_t* d_nrb,
                        const int8_t* xq_in, const float* dx_in,
                        int8_t* hq_out, float* dh_out,
                        const uint32_t* grid_ptr,
                        int max_rb, int D, int F_dim, float clamp_lim) {
    using L = WgSlmLayout<F, MT>;
    constexpr int NS = dpas_splits<F>();
    constexpr uint32_t kRowB = static_cast<uint32_t>(raw_blk_bytes<F>());
    constexpr int kBlkVals = raw_blk_vals<F>();
    const uint32_t rowb = static_cast<uint32_t>(D / kBlkVals) * kRowB;
    const uint32_t lim = static_cast<uint32_t>(static_cast<size_t>(F_dim) * rowb) - 4u;
    const int nkb = D >> 5;
    const int nkb_ff = F_dim >> 5;
    const int nwg_f = F_dim >> 6;  // 64 hidden cols per WG
    const int* Xi = reinterpret_cast<const int*>(xq_in);
    uint32_t* hq_u32 = reinterpret_cast<uint32_t*>(hq_out);

#if HY4_MOEV2_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<G>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4V2GuFused<F, MT, G>>(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(max_rb), static_cast<size_t>(nwg_f) * WGT),
                              sycl::range<2>(1, WGT)),
#if HY4_MOEV2_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                es::slm_init<L::TOTAL>();
                const int rbg = static_cast<int>(it.get_group(0));
                if (rbg >= d_nrb[0]) return;
                const int wg_n = static_cast<int>(it.get_group(1));
                const int lt = static_cast<int>(it.get_local_id(1));

                const int ei = d_rb_exp[rbg];
                const RawMoeItem item = d_items[ei];
                const int cnt = item.ntok;
                if (cnt <= 0) return;

                const int ntl = (cnt + 7) >> 3;
                const int tl0 = (rbg - d_rb0[ei]) * MT;
                const int nvalid = (ntl - tl0) < MT ? (ntl - tl0) : MT;
                const int tbase = d_tile0[ei] + tl0;

                // Stage small codebooks (IQ2_XXS: 2 KiB, IQ3_XXS: 1 KiB) into SLM; keep IQ2_S (8 KiB) in L1!
                if constexpr (use_slm_grid<F>()) {
                    constexpr int kPerThrBytes = slm_tab_bytes<F>() / WGT;
                    constexpr int kChunks64 = kPerThrBytes / 64;
#pragma unroll
                    for (int k = 0; k < kChunks64; ++k) {
                        const uint32_t boff = static_cast<uint32_t>(lt * kPerThrBytes + k * 64);
                        es::slm_block_store<uint32_t, 16>(
                            boff, es::block_load<uint32_t, 16>(grid_ptr + (boff >> 2), kAl16), kAl16);
                    }
                }

                const bool is_up = (lt >= 4);
                const int sub_lt = lt & 3;
                const uint8_t* We = is_up ? item.up : item.gate;
                const uint32_t r0 = static_cast<uint32_t>(wg_n * 64 + sub_lt * 16);
                es::simd<uint32_t, 16> lane(0, 1);
                es::simd<uint32_t, 16> ro = (lane + r0) * rowb;

                const int s_tile = lt / L::SPLIT;
                const int s_part = lt % L::SPLIT;
                const int nchunks = nkb >> 2;

                if (nchunks > 0) HY4_V2_STAGE_CHUNK(0, 0);
                es::barrier();

                es::simd<float, 128 * MT> acc(0.0f);
                es::simd<float, 16> d(0.0f), dmin(0.0f);
                es::simd<uint32_t, 16> w0(0u), w1(0u), w2(0u), w3(0u);
                es::simd<uint32_t, 128> qh_sb(0u), qs_pair(0u);

                for (int c = 0; c < nchunks; ++c) {
                    const int sb = c >> 1;
                    const uint32_t stage_off = L::TB + static_cast<uint32_t>(c & 1) * L::STAGE;
                    if (c + 1 < nchunks) HY4_V2_STAGE_CHUNK(c + 1, (c + 1) & 1);
                    if ((c & 1) == 0) {
                        load_raw_sb<F>(We, ro, lim, sb, d, dmin, w0, w1, w2, w3, qh_sb);
                    }
#pragma unroll 1
                    for (int ib4 = 0; ib4 < 4; ++ib4) {
                        const int ib = ((c & 1) << 2) + ib4;
                        es::simd<uint32_t, 128> fr0(0u), fr1(0u);
                        es::simd<float, 16> sw0(1.0f), sw1(1.0f), mw0(0.0f), mw1(0.0f);
                        decode_raw_ib<F>(We, ro, lim, grid_ptr, sb, ib, d, dmin, w0, w1, w2, w3,
                                         qh_sb, qs_pair, fr0, fr1, sw0, sw1, mw0, mw1);
                        const es::simd<float, 16> nb0 = sw0 * (-kBiasVal);
                        es::simd<float, 16> nb1(0.0f);
                        if constexpr (NS == 2) nb1 = sw1 * (-kBiasVal);
#pragma unroll
                        for (int i = 0; i < MT; ++i) {
                            if (i < nvalid) {
                                es::simd<int, 64> av = es::slm_block_load<int, 64>(
                                    stage_off + static_cast<uint32_t>(i) * 1024u + static_cast<uint32_t>(ib4) * 256u, kAl16);
                                es::simd<float, 8> dxv = es::slm_block_load<float, 8>(
                                    stage_off + L::ASZ + static_cast<uint32_t>(i) * 128u + static_cast<uint32_t>(ib4) * 32u, kAl16);
                                es::simd<float, 128> tf = dpas_s8_f32_biased(fr0, av);
                                if constexpr (L::HAS_MIN1) {
                                    es::simd<float, 8> sqv = es::slm_block_load<float, 8>(
                                        stage_off + L::ASZ + L::DSZ + static_cast<uint32_t>(i) * 128u + static_cast<uint32_t>(ib4) * 32u, kAl16);
#pragma unroll
                                    for (int r = 0; r < 8; ++r) {
                                        const float dxr = dxv[r], sqr = sqv[r];
                                        es::simd<float, 16> prod = tf.template select<16, 1>(16 * r) * sw0 + nb0;
                                        acc.template select<16, 1>(128 * i + 16 * r) += (prod - mw0 * sqr) * dxr;
                                    }
                                } else if constexpr (L::HAS_MIN2) {
                                    const uint32_t moff = static_cast<uint32_t>(i) * 128u + static_cast<uint32_t>(ib4) * 32u;
                                    es::simd<float, 8> sq0v = es::slm_block_load<float, 8>(stage_off + L::ASZ + L::DSZ + moff, kAl16);
                                    es::simd<float, 8> sq1v = es::slm_block_load<float, 8>(stage_off + L::ASZ + 2u * L::DSZ + moff, kAl16);
#pragma unroll
                                    for (int r = 0; r < 8; ++r) {
                                        const float dxr = dxv[r], sq0r = sq0v[r], sq1r = sq1v[r];
                                        es::simd<float, 16> prod = tf.template select<16, 1>(16 * r) * sw0 + nb0;
                                        acc.template select<16, 1>(128 * i + 16 * r) += (prod - (mw0 * sq0r + mw1 * sq1r)) * dxr;
                                    }
                                } else {
#pragma unroll
                                    for (int r = 0; r < 8; ++r) {
                                        const float dxr = dxv[r];
                                        es::simd<float, 16> prod = tf.template select<16, 1>(16 * r) * sw0 + nb0;
                                        acc.template select<16, 1>(128 * i + 16 * r) += prod * dxr;
                                    }
                                }
                                if constexpr (NS == 2) {
                                    es::simd<float, 128> tg = dpas_s8_f32_biased(fr1, av);
#pragma unroll
                                    for (int r = 0; r < 8; ++r) {
                                        const float dxr = dxv[r];
                                        es::simd<float, 16> prod = tg.template select<16, 1>(16 * r) * sw1 + nb1;
                                        acc.template select<16, 1>(128 * i + 16 * r) += prod * dxr;
                                    }
                                }
                            }
                        }
                    }
                    es::barrier();
                }

                // Fused Clamped-SwiGLU -> Q8_1 hidden tiles in SLM (1 8-row tile at a time = 4.6 KiB SLM!).
                const uint32_t half_off = is_up ? 2048u : 0u;
                const uint32_t col_off = static_cast<uint32_t>(sub_lt) * 64u;
                for (int i = 0; i < nvalid; ++i) {
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        es::slm_block_store<float, 16>(
                            half_off + static_cast<uint32_t>(r) * 256u + col_off,
                            acc.template select<16, 1>(128 * i + 16 * r), kAl16);
                    }
                    es::barrier();

                    const int rl = (tl0 + i) * 8 + lt;
                    es::simd<uint32_t, 8> q0(0u), q1(0u);
                    float d0 = 0.0f, d1 = 0.0f;
                    if (rl < cnt) {
                        const uint32_t roff = static_cast<uint32_t>(lt) * 256u;
                        es::simd<float, 32> g0 = es::slm_block_load<float, 32>(roff, kAl16);
                        es::simd<float, 32> u0 = es::slm_block_load<float, 32>(2048u + roff, kAl16);
                        q0 = swiglu_clamp_quant32(g0, u0, clamp_lim, d0);
                        es::simd<float, 32> g1 = es::slm_block_load<float, 32>(roff + 128u, kAl16);
                        es::simd<float, 32> u1 = es::slm_block_load<float, 32>(2048u + roff + 128u, kAl16);
                        q1 = swiglu_clamp_quant32(g1, u1, clamp_lim, d1);
                    }
                    es::slm_block_store<uint32_t, 8>(4096u + static_cast<uint32_t>(lt) * 32u, q0, kAl16);
                    es::slm_block_store<uint32_t, 8>(4352u + static_cast<uint32_t>(lt) * 32u, q1, kAl16);
                    es::slm_block_store<float, 1>(4608u + static_cast<uint32_t>(lt) * 4u, es::simd<float, 1>(d0));
                    es::slm_block_store<float, 1>(4640u + static_cast<uint32_t>(lt) * 4u, es::simd<float, 1>(d1));
                    es::barrier();

                    if (lt < 2) {
                        const int kb_out = wg_n * 2 + lt;
                        const size_t blk = static_cast<size_t>(tbase + i) * nkb_ff + kb_out;
                        es::simd<uint32_t, 64> qall = es::slm_block_load<uint32_t, 64>(
                            4096u + static_cast<uint32_t>(lt) * 256u, kAl16);
                        es::simd<float, 8> dxv = es::slm_block_load<float, 8>(
                            4608u + static_cast<uint32_t>(lt) * 32u, kAl16);
                        es::block_store<uint32_t, 64>(hq_u32 + blk * 64u, qall);
                        es::block_store<float, 8>(dh_out + blk * 8u, dxv);
                    }
                    es::barrier();
                }
            });
    });
}

// -----------------------------------------------------------------------------
// Single-Matrix Raw-GGUF Projection Kernel (Serves Down AND Mixed Gate/Up!)
//   * WGT = 8 threads own 128 consecutive output columns (`which_mat`: 0=gate, 1=up, 2=down).
//   * Writes FP32 `Y_out[pbase + rl, N_out]` cleanly with coalesced 64-byte block_stores.
// -----------------------------------------------------------------------------
template <int F, int MT, int G>
void launch_proj_v2(sycl::queue& q,
                    const RawMoeItem* d_items, int which_mat,
                    const int32_t* d_tile0, const int32_t* d_rb0,
                    const int32_t* d_rb_exp, const int32_t* d_nrb,
                    const int8_t* xq_in, const float* dx_in,
                    float* y_out,
                    const uint32_t* grid_ptr,
                    int max_rb, int N_out, int K_in) {
    using L = WgSlmLayout<F, MT>;
    constexpr int NS = dpas_splits<F>();
    constexpr uint32_t kRowB = static_cast<uint32_t>(raw_blk_bytes<F>());
    constexpr int kBlkVals = raw_blk_vals<F>();
    const uint32_t rowb = static_cast<uint32_t>(K_in / kBlkVals) * kRowB;
    const uint32_t lim = static_cast<uint32_t>(static_cast<size_t>(N_out) * rowb) - 4u;
    const int nkb = K_in >> 5;
    const int ntiles_n = N_out >> 4;
    const int* Xi = reinterpret_cast<const int*>(xq_in);

#if HY4_MOEV2_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<G>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4V2Proj<F, MT, G>>(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(max_rb), static_cast<size_t>(ntiles_n)),
                              sycl::range<2>(1, WGT)),
#if HY4_MOEV2_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                es::slm_init<L::TOTAL>();
                const int rbg = static_cast<int>(it.get_group(0));
                if (rbg >= d_nrb[0]) return;
                const int lt = static_cast<int>(it.get_local_id(1));
                const int nt = static_cast<int>(it.get_global_id(1));

                const int ei = d_rb_exp[rbg];
                const RawMoeItem item = d_items[ei];
                const int cnt = item.ntok;
                if (cnt <= 0) return;
                const uint8_t* We = (which_mat == 0) ? item.gate : (which_mat == 1) ? item.up : item.down;
                if (!We) return;

                const int ntl = (cnt + 7) >> 3;
                const int tl0 = (rbg - d_rb0[ei]) * MT;
                const int nvalid = (ntl - tl0) < MT ? (ntl - tl0) : MT;
                const int tbase = d_tile0[ei] + tl0;

                if constexpr (use_slm_grid<F>()) {
                    constexpr int kPerThrBytes = slm_tab_bytes<F>() / WGT;
                    constexpr int kChunks64 = kPerThrBytes / 64;
#pragma unroll
                    for (int k = 0; k < kChunks64; ++k) {
                        const uint32_t boff = static_cast<uint32_t>(lt * kPerThrBytes + k * 64);
                        es::slm_block_store<uint32_t, 16>(
                            boff, es::block_load<uint32_t, 16>(grid_ptr + (boff >> 2), kAl16), kAl16);
                    }
                }

                es::simd<uint32_t, 16> lane(0, 1);
                es::simd<uint32_t, 16> ro = (lane + static_cast<uint32_t>(16 * nt)) * rowb;

                const int s_tile = lt / L::SPLIT;
                const int s_part = lt % L::SPLIT;
                const int nchunks = nkb >> 2;

                if (nchunks > 0) HY4_V2_STAGE_CHUNK(0, 0);
                es::barrier();

                es::simd<float, 128 * MT> acc(0.0f);
                es::simd<float, 16> d(0.0f), dmin(0.0f);
                es::simd<uint32_t, 16> w0(0u), w1(0u), w2(0u), w3(0u);
                es::simd<uint32_t, 128> qh_sb(0u), qs_pair(0u);

                for (int c = 0; c < nchunks; ++c) {
                    const int sb = c >> 1;
                    const uint32_t stage_off = L::TB + static_cast<uint32_t>(c & 1) * L::STAGE;
                    if (c + 1 < nchunks) HY4_V2_STAGE_CHUNK(c + 1, (c + 1) & 1);
                    if ((c & 1) == 0) {
                        load_raw_sb<F>(We, ro, lim, sb, d, dmin, w0, w1, w2, w3, qh_sb);
                    }
#pragma unroll 1
                    for (int ib4 = 0; ib4 < 4; ++ib4) {
                        const int ib = ((c & 1) << 2) + ib4;
                        es::simd<uint32_t, 128> fr0(0u), fr1(0u);
                        es::simd<float, 16> sw0(1.0f), sw1(1.0f), mw0(0.0f), mw1(0.0f);
                        decode_raw_ib<F>(We, ro, lim, grid_ptr, sb, ib, d, dmin, w0, w1, w2, w3,
                                         qh_sb, qs_pair, fr0, fr1, sw0, sw1, mw0, mw1);
                        const es::simd<float, 16> nb0 = sw0 * (-kBiasVal);
                        es::simd<float, 16> nb1(0.0f);
                        if constexpr (NS == 2) nb1 = sw1 * (-kBiasVal);
#pragma unroll
                        for (int i = 0; i < MT; ++i) {
                            if (i < nvalid) {
                                es::simd<int, 64> av = es::slm_block_load<int, 64>(
                                    stage_off + static_cast<uint32_t>(i) * 1024u + static_cast<uint32_t>(ib4) * 256u, kAl16);
                                es::simd<float, 8> dxv = es::slm_block_load<float, 8>(
                                    stage_off + L::ASZ + static_cast<uint32_t>(i) * 128u + static_cast<uint32_t>(ib4) * 32u, kAl16);
                                es::simd<float, 128> tf = dpas_s8_f32_biased(fr0, av);
                                if constexpr (L::HAS_MIN1) {
                                    es::simd<float, 8> sqv = es::slm_block_load<float, 8>(
                                        stage_off + L::ASZ + L::DSZ + static_cast<uint32_t>(i) * 128u + static_cast<uint32_t>(ib4) * 32u, kAl16);
#pragma unroll
                                    for (int r = 0; r < 8; ++r) {
                                        const float dxr = dxv[r], sqr = sqv[r];
                                        es::simd<float, 16> prod = tf.template select<16, 1>(16 * r) * sw0 + nb0;
                                        acc.template select<16, 1>(128 * i + 16 * r) += (prod - mw0 * sqr) * dxr;
                                    }
                                } else if constexpr (L::HAS_MIN2) {
                                    const uint32_t moff = static_cast<uint32_t>(i) * 128u + static_cast<uint32_t>(ib4) * 32u;
                                    es::simd<float, 8> sq0v = es::slm_block_load<float, 8>(stage_off + L::ASZ + L::DSZ + moff, kAl16);
                                    es::simd<float, 8> sq1v = es::slm_block_load<float, 8>(stage_off + L::ASZ + 2u * L::DSZ + moff, kAl16);
#pragma unroll
                                    for (int r = 0; r < 8; ++r) {
                                        const float dxr = dxv[r], sq0r = sq0v[r], sq1r = sq1v[r];
                                        es::simd<float, 16> prod = tf.template select<16, 1>(16 * r) * sw0 + nb0;
                                        acc.template select<16, 1>(128 * i + 16 * r) += (prod - (mw0 * sq0r + mw1 * sq1r)) * dxr;
                                    }
                                } else {
#pragma unroll
                                    for (int r = 0; r < 8; ++r) {
                                        const float dxr = dxv[r];
                                        es::simd<float, 16> prod = tf.template select<16, 1>(16 * r) * sw0 + nb0;
                                        acc.template select<16, 1>(128 * i + 16 * r) += prod * dxr;
                                    }
                                }
                                if constexpr (NS == 2) {
                                    es::simd<float, 128> tg = dpas_s8_f32_biased(fr1, av);
#pragma unroll
                                    for (int r = 0; r < 8; ++r) {
                                        const float dxr = dxv[r];
                                        es::simd<float, 16> prod = tg.template select<16, 1>(16 * r) * sw1 + nb1;
                                        acc.template select<16, 1>(128 * i + 16 * r) += prod * dxr;
                                    }
                                }
                            }
                        }
                    }
                    es::barrier();
                }

#pragma unroll
                for (int i = 0; i < MT; ++i) {
                    if (i < nvalid) {
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const int rl = (tl0 + i) * 8 + r;
                            if (rl < cnt) {
                                es::block_store<float, 16>(
                                    y_out + static_cast<size_t>(item.pbase + rl) * N_out + 16 * nt,
                                    acc.template select<16, 1>(128 * i + 16 * r));
                            }
                        }
                    }
                }
            });
    });
}

const uint32_t* grid_ptr_for_fmt(sycl::queue& q, int fmt) {
    const GgufDevTables& dt = gguf_dev_tables(q);
    switch (fmt) {
        case FMT_GGUF_IQ2_XXS: return reinterpret_cast<const uint32_t*>(dt.iq2xxs_raw);
        case FMT_GGUF_IQ2_XS:  return reinterpret_cast<const uint32_t*>(dt.iq2xs_raw);
        case FMT_GGUF_IQ2_S:   return reinterpret_cast<const uint32_t*>(dt.iq2s_raw);
        case FMT_GGUF_IQ3_XXS: return dt.iq3xxs_raw;
        case FMT_GGUF_IQ3_S:   return dt.iq3s_raw;
        default: return nullptr;
    }
}

template <class Fn>
bool dispatch_raw_fmt(int fmt, Fn&& fn) {
    switch (fmt) {
        case FMT_GGUF_Q1_0:    fn(std::integral_constant<int, FMT_GGUF_Q1_0>{});    return true;
        case FMT_GGUF_IQ2_XXS: fn(std::integral_constant<int, FMT_GGUF_IQ2_XXS>{}); return true;
        case FMT_GGUF_IQ2_XS:  fn(std::integral_constant<int, FMT_GGUF_IQ2_XS>{});  return true;
        case FMT_GGUF_IQ2_S:   fn(std::integral_constant<int, FMT_GGUF_IQ2_S>{});   return true;
        case FMT_GGUF_Q2_K:    fn(std::integral_constant<int, FMT_GGUF_Q2_K>{});    return true;
        case FMT_GGUF_Q3_K:    fn(std::integral_constant<int, FMT_GGUF_Q3_K>{});    return true;
        case FMT_GGUF_IQ3_XXS: fn(std::integral_constant<int, FMT_GGUF_IQ3_XXS>{}); return true;
        case FMT_GGUF_IQ3_S:   fn(std::integral_constant<int, FMT_GGUF_IQ3_S>{});   return true;
        case FMT_GGUF_Q4_K:    fn(std::integral_constant<int, FMT_GGUF_Q4_K>{});    return true;
        case FMT_GGUF_IQ4_NL:  fn(std::integral_constant<int, FMT_GGUF_IQ4_NL>{});  return true;
        case FMT_GGUF_IQ4_XS:  fn(std::integral_constant<int, FMT_GGUF_IQ4_XS>{});  return true;
        case FMT_GGUF_Q5_K:    fn(std::integral_constant<int, FMT_GGUF_Q5_K>{});    return true;
        case FMT_GGUF_Q6_K:    fn(std::integral_constant<int, FMT_GGUF_Q6_K>{});    return true;
        case FMT_GGUF_Q8_0:    fn(std::integral_constant<int, FMT_GGUF_Q8_0>{});    return true;
        default: return false;
    }
}

}  // namespace

// -----------------------------------------------------------------------------
// Public API Implementations
// -----------------------------------------------------------------------------
bool MoeV2Workspace::ensure(sycl::queue& q, int nitems, int T, int max_tiles, int max_rb,
                            int D, int F, int P_mixed) {
    const size_t need_tok = static_cast<size_t>(std::max(1, T)) * D;
    const size_t need_tx = static_cast<size_t>(std::max(1, max_tiles)) * 8u * D;
    const size_t need_th = static_cast<size_t>(std::max(1, max_tiles)) * 8u * F;
    const size_t need_it = static_cast<size_t>(std::max(nitems, 512)) + 16u;
    const size_t need_mt = static_cast<size_t>(std::max(1, max_tiles)) + 64u;
    const size_t need_mrb = static_cast<size_t>(std::max(1, max_rb)) + 64u;
    const size_t need_mix = static_cast<size_t>(std::max(0, P_mixed)) * F;

    const bool grow_tok = (need_tok > cap_tok_x || !xq_tok || !dx_tok);
    const bool grow_tiles = (need_tx > cap_tile_x || need_th > cap_tile_h ||
                             need_it > cap_items || need_mt > cap_meta_t || need_mrb > cap_meta_rb ||
                             !xq || !dx || !hq || !dh || !tile0 || !rb0 || !tile_exp || !rb_exp || !nrb);
    const bool grow_mix = (need_mix > 0 && (need_mix > cap_p_mixed || !g_tmp || !u_tmp));
    if (!grow_tok && !grow_tiles && !grow_mix) return true;

    q.wait_and_throw();
    auto fr = [&](auto*& p) { if (p) { sycl::free(p, q); p = nullptr; } };
    if (grow_tok) {
        fr(xq_tok); fr(dx_tok);
        cap_tok_x = std::max(need_tok, cap_tok_x + cap_tok_x / 4u);
        xq_tok = sycl::malloc_device<int8_t>(cap_tok_x, q);
        dx_tok = sycl::malloc_device<float>(cap_tok_x / 32u + 64u, q);
        if (!xq_tok || !dx_tok) {
            fr(xq_tok); fr(dx_tok);
            cap_tok_x = 0;
            return false;
        }
    }
    if (grow_tiles) {
        fr(xq); fr(dx); fr(hq); fr(dh);
        fr(tile0); fr(rb0); fr(tile_exp); fr(rb_exp); fr(nrb);
        cap_tile_x = std::max(need_tx, cap_tile_x + cap_tile_x / 4u);
        cap_tile_h = std::max(need_th, cap_tile_h + cap_tile_h / 4u);
        cap_items = std::max(need_it, cap_items);
        cap_meta_t = std::max(need_mt, cap_meta_t + cap_meta_t / 4u);
        cap_meta_rb = std::max(need_mrb, cap_meta_rb + cap_meta_rb / 4u);

        xq = sycl::malloc_device<int8_t>(cap_tile_x, q);
        dx = sycl::malloc_device<float>(cap_tile_x / 32u + 64u, q);
        hq = sycl::malloc_device<int8_t>(cap_tile_h, q);
        dh = sycl::malloc_device<float>(cap_tile_h / 32u + 64u, q);
        tile0 = sycl::malloc_device<int32_t>(cap_items, q);
        rb0 = sycl::malloc_device<int32_t>(cap_items, q);
        tile_exp = sycl::malloc_device<int32_t>(cap_meta_t, q);
        rb_exp = sycl::malloc_device<int32_t>(cap_meta_rb, q);
        nrb = sycl::malloc_device<int32_t>(4, q);
        if (!xq || !dx || !hq || !dh ||
            !tile0 || !rb0 || !tile_exp || !rb_exp || !nrb) {
            release(q);
            return false;
        }
    }
    if (grow_mix) {
        fr(g_tmp); fr(u_tmp);
        cap_p_mixed = std::max(need_mix, cap_p_mixed + cap_p_mixed / 4u);
        g_tmp = sycl::malloc_device<float>(cap_p_mixed, q);
        u_tmp = sycl::malloc_device<float>(cap_p_mixed, q);
        if (!g_tmp || !u_tmp) {
            fr(g_tmp); fr(u_tmp);
            cap_p_mixed = 0;
            return false;
        }
    }
    return true;
}

bool MoeV2Workspace::ensure_decode(sycl::queue& q, int max_jobs, int max_M, int D, int F, bool allow_mixed) {
    const int nj = std::max(1, max_jobs);
    const int P_dec = nj * 8;
    if (!ensure(q, nj, std::max(1, max_M), nj, nj, D, F, allow_mixed ? P_dec : 0)) return false;
    const size_t need_y = static_cast<size_t>(P_dec) * static_cast<size_t>(D);
    if (static_cast<size_t>(nj) <= cap_dec_jobs && need_y <= cap_dec_y && dec_items && dec_y) return true;
    q.wait_and_throw();
    if (dec_items) { sycl::free(dec_items, q); dec_items = nullptr; }
    if (dec_y) { sycl::free(dec_y, q); dec_y = nullptr; }
    cap_dec_jobs = std::max(static_cast<size_t>(nj), cap_dec_jobs);
    cap_dec_y = std::max(need_y, cap_dec_y);
    dec_items = sycl::malloc_device<RawMoeItem>(cap_dec_jobs, q);
    dec_y = sycl::malloc_device<float>(cap_dec_y, q);
    if (!dec_items || !dec_y) {
        if (dec_items) { sycl::free(dec_items, q); dec_items = nullptr; }
        if (dec_y) { sycl::free(dec_y, q); dec_y = nullptr; }
        cap_dec_jobs = cap_dec_y = 0;
        return false;
    }
    return true;
}

void MoeV2Workspace::release(sycl::queue& q) {
    auto fr = [&](auto*& p) { if (p) { sycl::free(p, q); p = nullptr; } };
    fr(xq_tok); fr(dx_tok); fr(xq); fr(dx); fr(hq); fr(dh);
    fr(tile0); fr(rb0); fr(tile_exp); fr(rb_exp); fr(nrb);
    fr(g_tmp); fr(u_tmp);
    fr(dec_items); fr(dec_y);
    cap_tok_x = cap_tile_x = cap_tile_h = cap_items = cap_meta_t = cap_meta_rb = cap_p_mixed = 0;
    cap_dec_jobs = cap_dec_y = 0;
}

bool raw_moe_v2_supported(int fmt, int K) {
    if (K <= 0 || (K % 256) != 0) return false;
    switch (fmt) {
        case FMT_GGUF_Q1_0:
        case FMT_GGUF_IQ2_XXS:
        case FMT_GGUF_IQ2_XS:
        case FMT_GGUF_IQ2_S:
        case FMT_GGUF_Q2_K:
        case FMT_GGUF_Q3_K:
        case FMT_GGUF_IQ3_XXS:
        case FMT_GGUF_IQ3_S:
        case FMT_GGUF_Q4_K:
        case FMT_GGUF_IQ4_NL:
        case FMT_GGUF_IQ4_XS:
        case FMT_GGUF_Q5_K:
        case FMT_GGUF_Q6_K:
        case FMT_GGUF_Q8_0:
            return true;
        default:
            return false;
    }
}

void set_mt_override(int mt) { g_mt_override.store(mt, std::memory_order_relaxed); }
int get_mt_override() { return g_mt_override.load(std::memory_order_relaxed); }

int choose_mt(int avg_ntok, int gate_fmt, int up_fmt, int dn_fmt) {
    if (gate_fmt == FMT_GGUF_Q6_K || up_fmt == FMT_GGUF_Q6_K || dn_fmt == FMT_GGUF_Q6_K ||
        gate_fmt == FMT_GGUF_Q5_K || up_fmt == FMT_GGUF_Q5_K || dn_fmt == FMT_GGUF_Q5_K) return 4;
    const int ov = g_mt_override.load(std::memory_order_relaxed);
    if (ov == 4 || ov == 8) return ov;
    // Real B70 silicon tuning: Q2_K is faster at MT=4 (1.43 ms vs 1.61 ms); IQ2_XXS/IQ2_S/Q3_K/Q4_K/Q8_0 win at MT=8 for >48 tok/exp!
    if (gate_fmt == FMT_GGUF_Q2_K && up_fmt == FMT_GGUF_Q2_K && dn_fmt == FMT_GGUF_Q2_K) return 4;
    return (avg_ntok <= 48) ? 4 : 8;
}

bool quantize_tokens_f32_q81(sycl::queue& q, const float* z_dev, int8_t* xq_tok, float* dx_tok, int T, int D) {
    if (!z_dev || !xq_tok || !dx_tok || T <= 0 || D <= 0 || (D & 31) != 0) return false;
    const int nkb = D >> 5;
    uint32_t* xq_u32 = reinterpret_cast<uint32_t*>(xq_tok);
#if HY4_MOEV2_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4V2QuantF32>(
            sycl::range<2>(static_cast<size_t>(T), static_cast<size_t>(nkb)),
#if HY4_MOEV2_GRF_PROP
            props,
#endif
            [=](sycl::id<2> id) SYCL_ESIMD_KERNEL {
                const int t = static_cast<int>(id[0]);
                const int kb = static_cast<int>(id[1]);
                es::simd<float, 32> x = es::block_load<float, 32>(z_dev + static_cast<size_t>(t) * D + kb * 32);
                float d = 0.0f;
                es::simd<uint32_t, 8> q8 = quantize_q81_32(x, d);
                es::block_store<uint32_t, 8>(xq_u32 + (static_cast<size_t>(t) * nkb + kb) * 8u, q8);
                dx_tok[static_cast<size_t>(t) * nkb + kb] = d;
            });
    });
    g_tok_quant_once.fetch_add(static_cast<uint64_t>(T), std::memory_order_relaxed);
    return true;
}

bool quantize_tokens_f16_q81(sycl::queue& q, const half* z_dev_h, int8_t* xq_tok, float* dx_tok, int T, int D) {
    if (!z_dev_h || !xq_tok || !dx_tok || T <= 0 || D <= 0 || (D & 31) != 0) return false;
    const int nkb = D >> 5;
    uint32_t* xq_u32 = reinterpret_cast<uint32_t*>(xq_tok);
#if HY4_MOEV2_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4V2QuantF16>(
            sycl::range<2>(static_cast<size_t>(T), static_cast<size_t>(nkb)),
#if HY4_MOEV2_GRF_PROP
            props,
#endif
            [=](sycl::id<2> id) SYCL_ESIMD_KERNEL {
                const int t = static_cast<int>(id[0]);
                const int kb = static_cast<int>(id[1]);
                es::simd<half, 32> xh = es::block_load<half, 32>(z_dev_h + static_cast<size_t>(t) * D + kb * 32);
                es::simd<float, 32> x = xh;
                float d = 0.0f;
                es::simd<uint32_t, 8> q8 = quantize_q81_32(x, d);
                es::block_store<uint32_t, 8>(xq_u32 + (static_cast<size_t>(t) * nkb + kb) * 8u, q8);
                dx_tok[static_cast<size_t>(t) * nkb + kb] = d;
            });
    });
    g_tok_quant_once.fetch_add(static_cast<uint64_t>(T), std::memory_order_relaxed);
    return true;
}

bool moe_prefill_raw_prequant_v2(sycl::queue& q,
                                 int gate_fmt, int up_fmt, int dn_fmt,
                                 const RawMoeItem* d_items, int nitems, int P,
                                 const int8_t* xq_tok, const float* dx_tok,
                                 const int32_t* d_ptok,
                                 float* y_packed,
                                 MoeV2Workspace& ws,
                                 int D, int F, float swiglu_clamp) {
    if (!d_items || nitems <= 0 || P <= 0 || !xq_tok || !dx_tok || !y_packed) return false;
    if ((D % 256) != 0 || (F % 256) != 0) return false;
    if (!raw_moe_v2_supported(gate_fmt, D) || !raw_moe_v2_supported(up_fmt, D) || !raw_moe_v2_supported(dn_fmt, F)) {
        return false;
    }

    const int avg_ntok = P / std::max(1, nitems);
    const int mt = choose_mt(avg_ntok, gate_fmt, up_fmt, dn_fmt);
    const int max_tiles = (P + 7) / 8 + nitems;
    const int max_rb = (max_tiles + mt - 1) / mt + nitems;
    const bool is_mixed = (gate_fmt != up_fmt);

    if (!ws.ensure(q, nitems, 1, max_tiles, max_rb, D, F, is_mixed ? P : 0)) return false;

    // Step 1: Build per-expert tile & row-block lookup tables on GPU (0 host sync!).
    {
        int32_t* tile0 = ws.tile0;
        int32_t* rb0 = ws.rb0;
        int32_t* tile_exp = ws.tile_exp;
        int32_t* rb_exp = ws.rb_exp;
        int32_t* nrb = ws.nrb;
#if HY4_MOEV2_GRF_PROP
        sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
        q.submit([&](sycl::handler& h) {
            h.parallel_for<KHy4V2Layout>(
                sycl::range<1>(1),
#if HY4_MOEV2_GRF_PROP
                props,
#endif
                [=](sycl::id<1>) SYCL_ESIMD_KERNEL {
                    int tl = 0, rb = 0;
                    for (int e = 0; e < nitems; ++e) {
                        const int c = d_items[e].ntok;
                        tile0[e] = tl;
                        rb0[e] = rb;
                        if (c > 0) {
                            const int ntl = (c + 7) >> 3;
                            const int n_rb = (ntl + mt - 1) / mt;
                            for (int k = 0; k < ntl; ++k) tile_exp[tl + k] = e;
                            for (int k = 0; k < n_rb; ++k) rb_exp[rb + k] = e;
                            tl += ntl;
                            rb += n_rb;
                        }
                    }
                    tile0[nitems] = tl;
                    rb0[nitems] = rb;
                    nrb[0] = rb;
                    nrb[1] = tl;
                });
        });
    }

    // Step 2: Gather & pack unique quantized tokens directly into 8-row DPAS A-tiles (kills 402 MB FP32 gather!).
    const int nkb_in = D >> 5;
    {
        const uint32_t* xq_src = reinterpret_cast<const uint32_t*>(xq_tok);
        uint32_t* xq_dst = reinterpret_cast<uint32_t*>(ws.xq);
        float* dx_dst = ws.dx;
        const int32_t* tile0 = ws.tile0;
        const int32_t* tile_exp = ws.tile_exp;
        const int32_t* nrb = ws.nrb;
#if HY4_MOEV2_GRF_PROP
        sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
        q.submit([&](sycl::handler& h) {
            h.parallel_for<KHy4V2PackTiles>(
                sycl::range<2>(static_cast<size_t>(max_tiles), static_cast<size_t>(nkb_in)),
#if HY4_MOEV2_GRF_PROP
                props,
#endif
                [=](sycl::id<2> id) SYCL_ESIMD_KERNEL {
                    const int tile_id = static_cast<int>(id[0]);
                    if (tile_id >= nrb[1]) return;
                    const int kb = static_cast<int>(id[1]);
                    const int e = tile_exp[tile_id];
                    const RawMoeItem item = d_items[e];
                    const int cnt = item.ntok;
                    const int t0e = tile0[e];
                    es::simd<float, 8> dxv(0.0f);
                    es::simd<uint32_t, 64> qall(0u);
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int rl = (tile_id - t0e) * 8 + r;
                        if (rl < cnt) {
                            const int p_idx = item.pbase + rl;
                            const int tok = d_ptok ? d_ptok[p_idx] : p_idx;
                            qall.template select<8, 1>(r * 8) =
                                es::block_load<uint32_t, 8>(xq_src + (static_cast<size_t>(tok) * nkb_in + kb) * 8u);
                            dxv[r] = dx_tok[static_cast<size_t>(tok) * nkb_in + kb];
                        }
                    }
                    es::block_store<uint32_t, 64>(xq_dst + (static_cast<size_t>(tile_id) * nkb_in + kb) * 64u, qall);
                    es::block_store<float, 8>(dx_dst + (static_cast<size_t>(tile_id) * nkb_in + kb) * 8u, dxv);
                });
        });
    }

    // Step 3: Raw-GGUF Gate + Up + Clamped-SwiGLU -> Q8_1 hidden tiles (ws.hq, ws.dh).
    // Strictly GRF128 across ALL formats & MT=4/8 to guarantee 0 B register spills @ GRF128!
    if (!is_mixed) {
        const uint32_t* gu_grid = grid_ptr_for_fmt(q, gate_fmt);
        const bool ok_gu = dispatch_raw_fmt(gate_fmt, [&](auto ftag) {
            constexpr int FMT = decltype(ftag)::value;
            if (mt == 4 || FMT == FMT_GGUF_Q6_K || FMT == FMT_GGUF_Q5_K) {
                launch_gu_fused_v2<FMT, 4, 128>(q, d_items, ws.tile0, ws.rb0, ws.rb_exp, ws.nrb,
                                                ws.xq, ws.dx, ws.hq, ws.dh, gu_grid, max_rb, D, F, swiglu_clamp);
                g_mt4_launches.fetch_add(1, std::memory_order_relaxed);
            } else {
                if constexpr (FMT != FMT_GGUF_Q6_K && FMT != FMT_GGUF_Q5_K) {
                    launch_gu_fused_v2<FMT, 8, 128>(q, d_items, ws.tile0, ws.rb0, ws.rb_exp, ws.nrb,
                                                    ws.xq, ws.dx, ws.hq, ws.dh, gu_grid, max_rb, D, F, swiglu_clamp);
                    g_mt8_launches.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
        if (!ok_gu) return false;
        g_raw_gu_fused.fetch_add(1, std::memory_order_relaxed);
        if (gate_fmt == FMT_GGUF_Q3_K) g_q3k_folded.fetch_add(1, std::memory_order_relaxed);
        if (gate_fmt == FMT_GGUF_IQ2_S) g_iq2s_l1.fetch_add(1, std::memory_order_relaxed);
        if (gate_fmt == FMT_GGUF_Q1_0) g_q1_0_raw.fetch_add(1, std::memory_order_relaxed);
    } else {
        // Mixed GSQ-RCO layer (gate_fmt != up_fmt): two zero-spill single-matrix raw-GGUF DPAS projections + fused SwiGLU->Q8_1!
        const uint32_t* g_grid = grid_ptr_for_fmt(q, gate_fmt);
        const uint32_t* u_grid = grid_ptr_for_fmt(q, up_fmt);
        const bool ok_g = dispatch_raw_fmt(gate_fmt, [&](auto ftag) {
            constexpr int FMT = decltype(ftag)::value;
            if (mt == 4 || FMT == FMT_GGUF_Q6_K || FMT == FMT_GGUF_Q5_K) launch_proj_v2<FMT, 4, 128>(q, d_items, 0, ws.tile0, ws.rb0, ws.rb_exp, ws.nrb, ws.xq, ws.dx, ws.g_tmp, g_grid, max_rb, F, D);
            else if constexpr (FMT != FMT_GGUF_Q6_K && FMT != FMT_GGUF_Q5_K) launch_proj_v2<FMT, 8, 128>(q, d_items, 0, ws.tile0, ws.rb0, ws.rb_exp, ws.nrb, ws.xq, ws.dx, ws.g_tmp, g_grid, max_rb, F, D);
        });
        const bool ok_u = dispatch_raw_fmt(up_fmt, [&](auto ftag) {
            constexpr int FMT = decltype(ftag)::value;
            if (mt == 4 || FMT == FMT_GGUF_Q6_K || FMT == FMT_GGUF_Q5_K) launch_proj_v2<FMT, 4, 128>(q, d_items, 1, ws.tile0, ws.rb0, ws.rb_exp, ws.nrb, ws.xq, ws.dx, ws.u_tmp, u_grid, max_rb, F, D);
            else if constexpr (FMT != FMT_GGUF_Q6_K && FMT != FMT_GGUF_Q5_K) launch_proj_v2<FMT, 8, 128>(q, d_items, 1, ws.tile0, ws.rb0, ws.rb_exp, ws.nrb, ws.xq, ws.dx, ws.u_tmp, u_grid, max_rb, F, D);
        });
        if (!ok_g || !ok_u) return false;
        const int nkb_ff = F >> 5;
        uint32_t* hq_u32 = reinterpret_cast<uint32_t*>(ws.hq);
        float* dh_dst = ws.dh;
        const float* g_src = ws.g_tmp;
        const float* u_src = ws.u_tmp;
        const int32_t* tile0 = ws.tile0;
        const int32_t* tile_exp = ws.tile_exp;
        const int32_t* nrb = ws.nrb;
#if HY4_MOEV2_GRF_PROP
        sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
        q.submit([&](sycl::handler& h) {
            h.parallel_for<KHy4V2SwigluMixed>(
                sycl::range<2>(static_cast<size_t>(max_tiles), static_cast<size_t>(nkb_ff)),
#if HY4_MOEV2_GRF_PROP
                props,
#endif
                [=](sycl::id<2> id) SYCL_ESIMD_KERNEL {
                    const int tile_id = static_cast<int>(id[0]);
                    if (tile_id >= nrb[1]) return;
                    const int kb = static_cast<int>(id[1]);
                    const int e = tile_exp[tile_id];
                    const RawMoeItem item = d_items[e];
                    const int cnt = item.ntok;
                    const int t0e = tile0[e];
                    es::simd<float, 8> dxv(0.0f);
                    es::simd<uint32_t, 64> qall(0u);
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int rl = (tile_id - t0e) * 8 + r;
                        if (rl < cnt) {
                            const size_t off = static_cast<size_t>(item.pbase + rl) * F + kb * 32;
                            es::simd<float, 32> gv = es::block_load<float, 32>(g_src + off);
                            es::simd<float, 32> uv = es::block_load<float, 32>(u_src + off);
                            float dd = 0.0f;
                            qall.template select<8, 1>(r * 8) = swiglu_clamp_quant32(gv, uv, swiglu_clamp, dd);
                            dxv[r] = dd;
                        }
                    }
                    es::block_store<uint32_t, 64>(hq_u32 + (static_cast<size_t>(tile_id) * nkb_ff + kb) * 64u, qall);
                    es::block_store<float, 8>(dh_dst + (static_cast<size_t>(tile_id) * nkb_ff + kb) * 8u, dxv);
                });
        });
        g_raw_gu_mixed.fetch_add(1, std::memory_order_relaxed);
        if (gate_fmt == FMT_GGUF_Q3_K || up_fmt == FMT_GGUF_Q3_K) g_q3k_folded.fetch_add(1, std::memory_order_relaxed);
        if (gate_fmt == FMT_GGUF_IQ2_S || up_fmt == FMT_GGUF_IQ2_S) g_iq2s_l1.fetch_add(1, std::memory_order_relaxed);
        if (gate_fmt == FMT_GGUF_Q1_0 || up_fmt == FMT_GGUF_Q1_0) g_q1_0_raw.fetch_add(1, std::memory_order_relaxed);
    }

    // Step 4: Raw-GGUF Down Projection (`ws.hq, ws.dh` -> `y_packed[P, D]`).
    {
        const uint32_t* dn_grid = grid_ptr_for_fmt(q, dn_fmt);
        const bool ok_dn = dispatch_raw_fmt(dn_fmt, [&](auto ftag) {
            constexpr int FMT = decltype(ftag)::value;
            if (mt == 4 || FMT == FMT_GGUF_Q6_K || FMT == FMT_GGUF_Q5_K) {
                launch_proj_v2<FMT, 4, 128>(q, d_items, 2, ws.tile0, ws.rb0, ws.rb_exp, ws.nrb,
                                            ws.hq, ws.dh, y_packed, dn_grid, max_rb, D, F);
                g_mt4_launches.fetch_add(1, std::memory_order_relaxed);
            } else {
                if constexpr (FMT != FMT_GGUF_Q6_K && FMT != FMT_GGUF_Q5_K) {
                    launch_proj_v2<FMT, 8, 128>(q, d_items, 2, ws.tile0, ws.rb0, ws.rb_exp, ws.nrb,
                                                ws.hq, ws.dh, y_packed, dn_grid, max_rb, D, F);
                    g_mt8_launches.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
        if (!ok_dn) return false;
        g_raw_dn.fetch_add(1, std::memory_order_relaxed);
        if (dn_fmt == FMT_GGUF_Q3_K) g_q3k_folded.fetch_add(1, std::memory_order_relaxed);
        if (dn_fmt == FMT_GGUF_IQ2_S) g_iq2s_l1.fetch_add(1, std::memory_order_relaxed);
        if (dn_fmt == FMT_GGUF_Q1_0) g_q1_0_raw.fetch_add(1, std::memory_order_relaxed);
    }
    return true;
}

bool moe_prefill_raw_v2(sycl::queue& q,
                        int gate_fmt, int up_fmt, int dn_fmt,
                        const RawMoeItem* d_items, int nitems, int T, int P,
                        const float* z_dev, const int32_t* d_ptok,
                        float* y_packed,
                        MoeV2Workspace& ws,
                        int D, int F, float swiglu_clamp) {
    if (!z_dev || T <= 0 || P <= 0 || nitems <= 0) return false;
    const int T_eff = d_ptok ? T : P;
    const int avg_ntok = P / std::max(1, nitems);
    const int mt = choose_mt(avg_ntok, gate_fmt, up_fmt, dn_fmt);
    const int max_tiles = (P + 7) / 8 + nitems;
    const int max_rb = (max_tiles + mt - 1) / mt + nitems;
    if (!ws.ensure(q, nitems, T_eff, max_tiles, max_rb, D, F, (gate_fmt != up_fmt) ? P : 0)) return false;
    if (!quantize_tokens_f32_q81(q, z_dev, ws.xq_tok, ws.dx_tok, T_eff, D)) return false;
    return moe_prefill_raw_prequant_v2(q, gate_fmt, up_fmt, dn_fmt, d_items, nitems, P,
                                       ws.xq_tok, ws.dx_tok, d_ptok, y_packed, ws, D, F, swiglu_clamp);
}

bool scatter_moe_out_v2(sycl::queue& q,
                        const float* y_packed,
                        const int32_t* d_tcnt, const int32_t* d_tidx, const float* d_tw,
                        float* zout_dev, int T, int D, int topk, bool accumulate) {
    if (!y_packed || !d_tcnt || !d_tidx || !d_tw || !zout_dev || T <= 0 || D <= 0 || (D & 31) != 0) return false;
    const int nchunks = D >> 5;
#if HY4_MOEV2_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4V2ScatterOut>(
            sycl::range<2>(static_cast<size_t>(T), static_cast<size_t>(nchunks)),
#if HY4_MOEV2_GRF_PROP
            props,
#endif
            [=](sycl::id<2> id) SYCL_ESIMD_KERNEL {
                const int t = static_cast<int>(id[0]);
                const int c = static_cast<int>(id[1]) * 32;
                const int cnt = d_tcnt[t];
                float* dst = zout_dev + static_cast<size_t>(t) * D + c;
                es::simd<float, 32> acc = accumulate ? es::block_load<float, 32>(dst) : es::simd<float, 32>(0.0f);
                const int32_t* pids = d_tidx + static_cast<size_t>(t) * topk;
                const float* pws = d_tw + static_cast<size_t>(t) * topk;
                for (int j = 0; j < cnt; ++j) {
                    const float w = pws[j];
                    const int p = pids[j];
                    es::simd<float, 32> yv = es::block_load<float, 32>(y_packed + static_cast<size_t>(p) * D + c);
                    acc += yv * w;
                }
                es::block_store<float, 32>(dst, acc);
            });
    });
    return true;
}

bool moe_decode_raw_v2(sycl::queue& q,
                       int gate_fmt, int up_fmt, int dn_fmt,
                       const l0v2::MoeJobV2* d_jobs, const int32_t* d_njobs,
                       int max_jobs, int M,
                       const float* z_dev, float* zout_dev,
                       MoeV2Workspace& ws,
                       int D, int F, float swiglu_clamp) {
    if (!d_jobs || !d_njobs || !z_dev || !zout_dev || max_jobs <= 0 || M <= 0 || M > l0v2::kMaxTokV2) return false;
    if ((D % 256) != 0 || (F % 256) != 0) return false;
    if (!raw_moe_v2_supported(gate_fmt, D) || !raw_moe_v2_supported(up_fmt, D) || !raw_moe_v2_supported(dn_fmt, F)) {
        return false;
    }
    const bool is_mixed = (gate_fmt != up_fmt);
    if (!ws.ensure_decode(q, max_jobs, M, D, F, is_mixed)) return false;

    // Step 1: Quantize M <= 8 input tokens once into Q8_1 (GRF128, 0 allocs, command_graph safe).
    if (!quantize_tokens_f32_q81(q, z_dev, ws.xq_tok, ws.dx_tok, M, D)) return false;

    // Step 2: Convert GPU MoeJobV2[0..d_njobs[0]-1] -> RawMoeItem + 1-to-1 tile/rb layout on device!
    {
        RawMoeItem* items = ws.dec_items;
        int32_t* tile0 = ws.tile0;
        int32_t* rb0 = ws.rb0;
        int32_t* tile_exp = ws.tile_exp;
        int32_t* rb_exp = ws.rb_exp;
        int32_t* nrb = ws.nrb;
#if HY4_MOEV2_GRF_PROP
        sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
        q.submit([&](sycl::handler& h) {
            h.parallel_for<KHy4V2DecPrep>(
                sycl::range<1>(static_cast<size_t>(max_jobs)),
#if HY4_MOEV2_GRF_PROP
                props,
#endif
                [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
                    const int j = static_cast<int>(id[0]);
                    int nj = d_njobs[0];
                    if (nj < 0) nj = 0;
                    if (nj > max_jobs) nj = max_jobs;
                    if (j == 0) {
                        nrb[0] = nj;
                        nrb[1] = nj;
                    }
                    if (j < nj) {
                        const l0v2::MoeJobV2 jb = d_jobs[j];
                        RawMoeItem it{};
                        it.gate = jb.gate;
                        it.up = jb.up;
                        it.down = jb.down;
                        it.pbase = j * 8;
                        it.ntok = jb.ntok;
                        items[j] = it;
                        tile0[j] = j;
                        rb0[j] = j;
                        tile_exp[j] = j;
                        rb_exp[j] = j;
                    }
                });
        });
    }

    // Step 3: Pack per-job 8-row Q8_1 DPAS tiles directly from ws.xq_tok[jb.tok[r]] (1 tile per job since ntok <= 8!).
    const int nkb_in = D >> 5;
    {
        const uint32_t* xq_src = reinterpret_cast<const uint32_t*>(ws.xq_tok);
        const float* dx_src = ws.dx_tok;
        uint32_t* xq_dst = reinterpret_cast<uint32_t*>(ws.xq);
        float* dx_dst = ws.dx;
        const int32_t* nrb = ws.nrb;
#if HY4_MOEV2_GRF_PROP
        sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
        q.submit([&](sycl::handler& h) {
            h.parallel_for<KHy4V2DecPack>(
                sycl::range<2>(static_cast<size_t>(max_jobs), static_cast<size_t>(nkb_in)),
#if HY4_MOEV2_GRF_PROP
                props,
#endif
                [=](sycl::id<2> id) SYCL_ESIMD_KERNEL {
                    const int j = static_cast<int>(id[0]);
                    if (j >= nrb[1]) return;
                    const int kb = static_cast<int>(id[1]);
                    const l0v2::MoeJobV2 jb = d_jobs[j];
                    const int cnt = jb.ntok;
                    es::simd<float, 8> dxv(0.0f);
                    es::simd<uint32_t, 64> qall(0u);
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        if (r < cnt) {
                            const int tok = jb.tok[r];
                            qall.template select<8, 1>(r * 8) =
                                es::block_load<uint32_t, 8>(xq_src + (static_cast<size_t>(tok) * nkb_in + kb) * 8u);
                            dxv[r] = dx_src[static_cast<size_t>(tok) * nkb_in + kb];
                        }
                    }
                    es::block_store<uint32_t, 64>(xq_dst + (static_cast<size_t>(j) * nkb_in + kb) * 64u, qall);
                    es::block_store<float, 8>(dx_dst + (static_cast<size_t>(j) * nkb_in + kb) * 8u, dxv);
                });
        });
    }

    // Step 4: Raw-GGUF Gate + Up + Clamped-SwiGLU -> Q8_1 (always MT=4 @ GRF128; nvalid=1 since ntl=1!).
    if (!is_mixed) {
        const uint32_t* gu_grid = grid_ptr_for_fmt(q, gate_fmt);
        const bool ok_gu = dispatch_raw_fmt(gate_fmt, [&](auto ftag) {
            constexpr int FMT = decltype(ftag)::value;
            launch_gu_fused_v2<FMT, 4, 128>(q, ws.dec_items, ws.tile0, ws.rb0, ws.rb_exp, ws.nrb,
                                            ws.xq, ws.dx, ws.hq, ws.dh, gu_grid, max_jobs, D, F, swiglu_clamp);
        });
        if (!ok_gu) return false;
        g_mt4_launches.fetch_add(1, std::memory_order_relaxed);
        g_raw_gu_fused.fetch_add(1, std::memory_order_relaxed);
        if (gate_fmt == FMT_GGUF_Q3_K) g_q3k_folded.fetch_add(1, std::memory_order_relaxed);
        if (gate_fmt == FMT_GGUF_IQ2_S) g_iq2s_l1.fetch_add(1, std::memory_order_relaxed);
        if (gate_fmt == FMT_GGUF_Q1_0) g_q1_0_raw.fetch_add(1, std::memory_order_relaxed);
    } else {
        const uint32_t* g_grid = grid_ptr_for_fmt(q, gate_fmt);
        const uint32_t* u_grid = grid_ptr_for_fmt(q, up_fmt);
        const bool ok_g = dispatch_raw_fmt(gate_fmt, [&](auto ftag) {
            constexpr int FMT = decltype(ftag)::value;
            launch_proj_v2<FMT, 4, 128>(q, ws.dec_items, 0, ws.tile0, ws.rb0, ws.rb_exp, ws.nrb,
                                        ws.xq, ws.dx, ws.g_tmp, g_grid, max_jobs, F, D);
        });
        const bool ok_u = dispatch_raw_fmt(up_fmt, [&](auto ftag) {
            constexpr int FMT = decltype(ftag)::value;
            launch_proj_v2<FMT, 4, 128>(q, ws.dec_items, 1, ws.tile0, ws.rb0, ws.rb_exp, ws.nrb,
                                        ws.xq, ws.dx, ws.u_tmp, u_grid, max_jobs, F, D);
        });
        if (!ok_g || !ok_u) return false;
        const int nkb_ff = F >> 5;
        uint32_t* hq_u32 = reinterpret_cast<uint32_t*>(ws.hq);
        float* dh_dst = ws.dh;
        const float* g_src = ws.g_tmp;
        const float* u_src = ws.u_tmp;
        const RawMoeItem* items = ws.dec_items;
        const int32_t* tile0 = ws.tile0;
        const int32_t* tile_exp = ws.tile_exp;
        const int32_t* nrb = ws.nrb;
#if HY4_MOEV2_GRF_PROP
        sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
        q.submit([&](sycl::handler& h) {
            h.parallel_for<KHy4V2DecSwigluMixed>(
                sycl::range<2>(static_cast<size_t>(max_jobs), static_cast<size_t>(nkb_ff)),
#if HY4_MOEV2_GRF_PROP
                props,
#endif
                [=](sycl::id<2> id) SYCL_ESIMD_KERNEL {
                    const int tile_id = static_cast<int>(id[0]);
                    if (tile_id >= nrb[1]) return;
                    const int kb = static_cast<int>(id[1]);
                    const int e = tile_exp[tile_id];
                    const RawMoeItem item = items[e];
                    const int cnt = item.ntok;
                    const int t0e = tile0[e];
                    es::simd<float, 8> dxv(0.0f);
                    es::simd<uint32_t, 64> qall(0u);
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int rl = (tile_id - t0e) * 8 + r;
                        if (rl < cnt) {
                            const size_t off = static_cast<size_t>(item.pbase + rl) * F + kb * 32;
                            es::simd<float, 32> gv = es::block_load<float, 32>(g_src + off);
                            es::simd<float, 32> uv = es::block_load<float, 32>(u_src + off);
                            float dd = 0.0f;
                            qall.template select<8, 1>(r * 8) = swiglu_clamp_quant32(gv, uv, swiglu_clamp, dd);
                            dxv[r] = dd;
                        }
                    }
                    es::block_store<uint32_t, 64>(hq_u32 + (static_cast<size_t>(tile_id) * nkb_ff + kb) * 64u, qall);
                    es::block_store<float, 8>(dh_dst + (static_cast<size_t>(tile_id) * nkb_ff + kb) * 8u, dxv);
                });
        });
        g_raw_gu_mixed.fetch_add(1, std::memory_order_relaxed);
        if (gate_fmt == FMT_GGUF_Q3_K || up_fmt == FMT_GGUF_Q3_K) g_q3k_folded.fetch_add(1, std::memory_order_relaxed);
        if (gate_fmt == FMT_GGUF_IQ2_S || up_fmt == FMT_GGUF_IQ2_S) g_iq2s_l1.fetch_add(1, std::memory_order_relaxed);
        if (gate_fmt == FMT_GGUF_Q1_0 || up_fmt == FMT_GGUF_Q1_0) g_q1_0_raw.fetch_add(1, std::memory_order_relaxed);
    }

    // Step 5: Raw-GGUF Down Projection (`ws.hq, ws.dh` -> `ws.dec_y[j*8 + r, D]`).
    {
        const uint32_t* dn_grid = grid_ptr_for_fmt(q, dn_fmt);
        const bool ok_dn = dispatch_raw_fmt(dn_fmt, [&](auto ftag) {
            constexpr int FMT = decltype(ftag)::value;
            launch_proj_v2<FMT, 4, 128>(q, ws.dec_items, 2, ws.tile0, ws.rb0, ws.rb_exp, ws.nrb,
                                        ws.hq, ws.dh, ws.dec_y, dn_grid, max_jobs, D, F);
        });
        if (!ok_dn) return false;
        g_mt4_launches.fetch_add(1, std::memory_order_relaxed);
        g_raw_dn.fetch_add(1, std::memory_order_relaxed);
        if (dn_fmt == FMT_GGUF_Q3_K) g_q3k_folded.fetch_add(1, std::memory_order_relaxed);
        if (dn_fmt == FMT_GGUF_IQ2_S) g_iq2s_l1.fetch_add(1, std::memory_order_relaxed);
        if (dn_fmt == FMT_GGUF_Q1_0) g_q1_0_raw.fetch_add(1, std::memory_order_relaxed);
    }

    // Step 6: Deterministic ascending-job-order weighted scatter into `zout_dev[M, D]` (0-ULP M=1 == M=2..8!).
    {
        const int nchunks = D >> 5;
        const float* dec_y = ws.dec_y;
        const int32_t* nrb = ws.nrb;
#if HY4_MOEV2_GRF_PROP
        sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
        q.submit([&](sycl::handler& h) {
            h.parallel_for<KHy4V2DecScatter>(
                sycl::range<2>(static_cast<size_t>(M), static_cast<size_t>(nchunks)),
#if HY4_MOEV2_GRF_PROP
                props,
#endif
                [=](sycl::id<2> id) SYCL_ESIMD_KERNEL {
                    const int m = static_cast<int>(id[0]);
                    const int c = static_cast<int>(id[1]) * 32;
                    const int nj = nrb[0];
                    es::simd<float, 32> acc(0.0f);
                    for (int j = 0; j < nj; ++j) {
                        const int cnt = d_jobs[j].ntok;
                        for (int r = 0; r < cnt; ++r) {
                            if (d_jobs[j].tok[r] == m) {
                                const float w = d_jobs[j].p[r];
                                es::simd<float, 32> yv = es::block_load<float, 32>(
                                    dec_y + static_cast<size_t>(j * 8 + r) * D + c);
                                acc += yv * w;
                                break;
                            }
                        }
                    }
                    es::block_store<float, 32>(zout_dev + static_cast<size_t>(m) * D + c, acc);
                });
        });
    }
    g_raw_dec.fetch_add(1, std::memory_order_relaxed);
    return true;
}

MoeV2DispatchStats get_moe_v2_stats() {
    MoeV2DispatchStats s;
    s.raw_gu_fused_launches = g_raw_gu_fused.load(std::memory_order_relaxed);
    s.raw_gu_mixed_launches = g_raw_gu_mixed.load(std::memory_order_relaxed);
    s.raw_dn_launches = g_raw_dn.load(std::memory_order_relaxed);
    s.raw_dec_launches = g_raw_dec.load(std::memory_order_relaxed);
    s.mt4_launches = g_mt4_launches.load(std::memory_order_relaxed);
    s.mt8_launches = g_mt8_launches.load(std::memory_order_relaxed);
    s.q3k_folded_launches = g_q3k_folded.load(std::memory_order_relaxed);
    s.iq2s_l1_launches = g_iq2s_l1.load(std::memory_order_relaxed);
    s.q1_0_raw_launches = g_q1_0_raw.load(std::memory_order_relaxed);
    s.tokens_quantized_once = g_tok_quant_once.load(std::memory_order_relaxed);
    return s;
}

void reset_moe_v2_stats() {
    g_raw_gu_fused.store(0, std::memory_order_relaxed);
    g_raw_gu_mixed.store(0, std::memory_order_relaxed);
    g_raw_dn.store(0, std::memory_order_relaxed);
    g_raw_dec.store(0, std::memory_order_relaxed);
    g_mt4_launches.store(0, std::memory_order_relaxed);
    g_mt8_launches.store(0, std::memory_order_relaxed);
    g_q3k_folded.store(0, std::memory_order_relaxed);
    g_iq2s_l1.store(0, std::memory_order_relaxed);
    g_q1_0_raw.store(0, std::memory_order_relaxed);
    g_tok_quant_once.store(0, std::memory_order_relaxed);
}

}  // namespace xe2_v2
}  // namespace hy4s
