// SPDX-License-Identifier: MIT
// engine/src/glimmer/sycl/glimmer_sycl_w2_norm.hpp
// Cleanroom Wave-2 Intel Xe2 Battlemage (bmg-g31 / bmg-g21) 1-pass ESIMD GRF128 (0 B spill)
// fused RMSNorm + Residual-Add + Q8_1 Quantize, standalone Q8_1 Quantize, AttnGate+Q8_1, and SwiGLU+Q8_1.
// Zero ggml / zero llama.cpp / zero MMQ / zero MITNC-1.0.
#pragma once

#include "glimmer_sycl_kernels.hpp"
#include "sycl_rt.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#if __has_include(<sycl/ext/intel/experimental/grf_size_properties.hpp>)
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#define GLIMMER_W2N_GRF_PROPS 1
#else
#define GLIMMER_W2N_GRF_PROPS 0
#endif

#include <cstdint>
#include <cstdlib>
#include <utility>
#include <type_traits>

namespace strata::glimmer::sycl_kernels::w2_norm {

namespace es = sycl::ext::intel::esimd;
namespace sx = sycl::ext::oneapi::experimental;

#define W2N_FN inline __attribute__((always_inline)) SYCL_ESIMD_FUNCTION
#define W2N_LAMBDA SYCL_ESIMD_FUNCTION

inline bool w2_norm_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_GLIMMER_NO_W2_NORM");
        return v == nullptr || v[0] == '0';
    }();
    return on && sycl_rt::device_info(sycl_rt::current_device()).is_xe2_plus;
}

template <class F, int... I>
W2N_FN void urange_(F&& f, std::integer_sequence<int, I...>) {
    (f(std::integral_constant<int, I>{}), ...);
}
template <int N, class F>
W2N_FN void urange(F&& f) {
    urange_(f, std::make_integer_sequence<int, N>{});
}

template <class T, int N, int Al = 4>
W2N_FN es::simd<T, N> ld_cached(const uint8_t* p) {
    constexpr sx::properties h{
        es::cache_hint_L1<es::cache_hint::cached>,
        es::cache_hint_L2<es::cache_hint::cached>,
        es::alignment<Al>};
    return es::block_load<T, N>(reinterpret_cast<const T*>(p), h);
}

template <class T, int N, int Al = 4>
W2N_FN void st_vec(uint8_t* p, es::simd<T, N> v) {
    constexpr sx::properties h{es::alignment<Al>};
    es::block_store<T, N>(reinterpret_cast<T*>(p), v, h);
}

template <int N>
W2N_FN es::simd<float, N> mul_add(es::simd<float, N> a, es::simd<float, N> b, es::simd<float, N> c) {
    return es::simd<float, N>(__builtin_elementwise_fma(a.data(), b.data(), c.data()));
}

W2N_FN uint16_t f32_to_fp16_clamped_bits(float f) {
    if (f > 65504.0f) f = 65504.0f;
    else if (f < -65504.0f) f = -65504.0f;
    sycl::half h = static_cast<sycl::half>(f);
    return sycl::bit_cast<uint16_t>(h);
}

W2N_FN float hsum32(es::simd<float, 32> v) {
    es::simd<float, 16> a = v.template select<16, 1>(0) + v.template select<16, 1>(16);
    es::simd<float, 8>  b = a.template select<8, 1>(0)  + a.template select<8, 1>(8);
    es::simd<float, 4>  c = b.template select<4, 1>(0)  + b.template select<4, 1>(4);
    es::simd<float, 2>  d = c.template select<2, 1>(0)  + c.template select<2, 1>(2);
    return static_cast<float>(d[0]) + static_cast<float>(d[1]);
}

// Use the same Q8_1 arithmetic for raw blocks and Q4_K input tiles.
template <typename Block>
W2N_FN void quant32_store_q81(es::simd<float, 32> v, Block* dst, int row = 0) {
    const float amax = es::hmax<float>(es::abs(v));
    const float sum = hsum32(v);
    float d = amax * (1.0f / 127.0f);
    if (d > 65504.0f) d = 65504.0f;
    const float inv_d = (amax > 0.0f && d > 0.0f) ? (1.0f / d) : 0.0f;
    es::simd<int8_t, 32> qb(0);
    if (amax > 0.0f && d > 0.0f) {
        es::simd<float, 32> y = v * inv_d;
        es::simd<float, 32> adj(0.5f);
        adj.merge(es::simd<float, 32>(-0.5f), y < 0.0f);
        es::simd<int, 32> qi = es::convert<int>(y + adj);
        qi = es::max<int>(es::min<int>(qi, 127), -127);
        qb = es::convert<int8_t>(qi);
    }
    const auto db = f32_to_fp16_clamped_bits(d);
    const auto sb = f32_to_fp16_clamped_bits(sum);
    if constexpr (std::is_same_v<Block, Q81Tile16>) {
        // Q4_K consumes only d, s and qs. Preserve the raw block's half round-trip.
        dst->d[row] = static_cast<float>(sycl::bit_cast<sycl::half>(db));
        dst->s[row] = static_cast<float>(sycl::bit_cast<sycl::half>(sb));
        st_vec<uint32_t, 8, 4>(reinterpret_cast<uint8_t*>(dst->qs + row * 8),
                               es::simd<uint32_t, 8>(qb.template bit_cast_view<uint32_t>()));
    } else {
        dst->d_bits = db;
        dst->s_bits = sb;
        st_vec<uint32_t, 8, 4>(reinterpret_cast<uint8_t*>(dst->qs),
                               es::simd<uint32_t, 8>(qb.template bit_cast_view<uint32_t>()));
    }
}

W2N_FN es::simd<float, 256> ld256_f32(const float* p) {
    es::simd<float, 256> v;
    urange<4>([&](auto i) W2N_LAMBDA {
        v.template select<64, 1>(64 * i) = ld_cached<float, 64, 4>(reinterpret_cast<const uint8_t*>(p + 64 * i));
    });
    return v;
}

W2N_FN void st256_f32(float* p, es::simd<float, 256>& v) {
    urange<4>([&](auto i) W2N_LAMBDA {
        st_vec<float, 64, 4>(reinterpret_cast<uint8_t*>(p + 64 * i),
                             es::simd<float, 64>(v.template select<64, 1>(64 * i)));
    });
}

// Compute sum of squares of 256 floats across 16 partial lanes -> 4 floats stored to SLM[b*16..b*16+15],
// reduce across all `nb` threads in WG, return rsqrt(mean + eps).
W2N_FN float wg_rsqrt_sq256(es::simd<float, 256>& v, int b, int nb, int K, float eps) {
    es::simd<float, 16> sq(0.0f);
    urange<16>([&](auto i) W2N_LAMBDA {
        es::simd<float, 16> r = v.template select<16, 1>(16 * i);
        sq = mul_add<16>(r, r, sq);
    });
    es::simd<float, 4> p4 =
        es::simd<float, 4>(sq.template select<4, 1>(0)) +
        es::simd<float, 4>(sq.template select<4, 1>(4)) +
        es::simd<float, 4>(sq.template select<4, 1>(8)) +
        es::simd<float, 4>(sq.template select<4, 1>(12));
    es::slm_block_store<float, 4>(static_cast<uint32_t>(b * 16), p4);
    es::barrier();
    es::simd<float, 4> all(0.0f);
    for (int i = 0; i < nb; ++i) {
        all += es::slm_block_load<float, 4>(static_cast<uint32_t>(i * 16));
    }
    const float mean = ((static_cast<float>(all[0]) + static_cast<float>(all[1])) +
                        (static_cast<float>(all[2]) + static_cast<float>(all[3]))) * (1.0f / static_cast<float>(K));
    es::simd<float, 1> r(mean + eps);
    r = es::inv(es::simd<float, 1>(es::sqrt(r)));
    return static_cast<float>(r[0]);
}

class KW2RmsNormQ81;
class KW2ResRmsNormQ81;
class KW2QuantQ81;
class KW2SwigluQ81;
class KW2AttnGateQ81;

// 1-pass ESIMD GRF128 RMSNorm (+ optional Q8_1 output): 1 WG per token, 1 thread per 256 elements (nb <= 64).
// Target verification bypasses this reduction to match single-row decode.
inline bool try_launch_rmsnorm_q8_1(sycl::queue& q, const float* x, const float* w,
                                    float* y, Q81BlockRaw* y_q8, int T, int n_embd, float eps) {
    if (!w2_norm_enabled() || T < 8 || n_embd <= 0 || (n_embd & 255) != 0) return false;
    const int nb = n_embd >> 8;
    if (nb < 1 || nb > 64) return false;
    const int n_blks32 = n_embd >> 5;
#if GLIMMER_W2N_GRF_PROPS
    auto props = sx::properties{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.parallel_for<KW2RmsNormQ81>(
        sycl::nd_range<1>(static_cast<size_t>(T) * static_cast<size_t>(nb), static_cast<size_t>(nb)),
#if GLIMMER_W2N_GRF_PROPS
        props,
#endif
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            es::slm_init<64 * 16>();
            const int row = static_cast<int>(it.get_group(0));
            const int b = static_cast<int>(it.get_local_id(0));
            const size_t off = static_cast<size_t>(row) * static_cast<size_t>(n_embd) + static_cast<size_t>(b) * 256u;
            es::simd<float, 256> v = ld256_f32(x + off);
            const float inv = wg_rsqrt_sq256(v, b, nb, n_embd, eps);
            es::simd<float, 256> wv = ld256_f32(w + static_cast<size_t>(b) * 256u);
            v = v * inv * wv;
            if (y != nullptr) st256_f32(y + off, v);
            if (y_q8 != nullptr) {
                Q81BlockRaw* dst = y_q8 + static_cast<size_t>(row) * static_cast<size_t>(n_blks32) + static_cast<size_t>(b) * 8u;
                urange<8>([&](auto s) W2N_LAMBDA {
                    quant32_store_q81(es::simd<float, 32>(v.template select<32, 1>(32 * s)), dst + s);
                });
            }
        });
    return true;
}

// 1-pass ESIMD GRF128 Fused Residual + Post-RMSNorm + Pre-RMSNorm (+ optional Q8_1 output):
// Keeps `branch` and `res` in registers across both norms -> cuts global DRAM trips by 3x!
inline bool try_launch_residual_rmsnorm_q8_1(sycl::queue& q, float* res, const float* branch,
                                             const float* post_w, const float* next_w,
                                             float* out_norm, Q81BlockRaw* out_q8,
                                             int T, int n_embd, float post_eps, float pre_eps) {
    if (!w2_norm_enabled() || T < 8 || n_embd <= 0 || (n_embd & 255) != 0) return false;
    const int nb = n_embd >> 8;
    if (nb < 1 || nb > 64) return false;
    const int n_blks32 = n_embd >> 5;
#if GLIMMER_W2N_GRF_PROPS
    auto props = sx::properties{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.parallel_for<KW2ResRmsNormQ81>(
        sycl::nd_range<1>(static_cast<size_t>(T) * static_cast<size_t>(nb), static_cast<size_t>(nb)),
#if GLIMMER_W2N_GRF_PROPS
        props,
#endif
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            es::slm_init<64 * 16>();
            const int row = static_cast<int>(it.get_group(0));
            const int b = static_cast<int>(it.get_local_id(0));
            const size_t off = static_cast<size_t>(row) * static_cast<size_t>(n_embd) + static_cast<size_t>(b) * 256u;
            const size_t woff = static_cast<size_t>(b) * 256u;

            // 1. Post-branch RMSNorm + residual add (res[i] += branch[i] * binv * post_w[i])
            es::simd<float, 256> br = ld256_f32(branch + off);
            const float binv = wg_rsqrt_sq256(br, b, nb, n_embd, post_eps);
            es::simd<float, 256> pw = ld256_f32(post_w + woff);
            es::simd<float, 256> rr = ld256_f32(res + off);
            rr = mul_add<256>(br * binv, pw, rr);
            st256_f32(res + off, rr);

            // 2. Pre-next RMSNorm on updated residual (still in registers!)
            es::barrier();
            const float rinv = wg_rsqrt_sq256(rr, b, nb, n_embd, pre_eps);
            es::simd<float, 256> nw = ld256_f32(next_w + woff);
            es::simd<float, 256> yn = rr * rinv * nw;
            if (out_norm != nullptr) st256_f32(out_norm + off, yn);
            if (out_q8 != nullptr) {
                Q81BlockRaw* dst = out_q8 + static_cast<size_t>(row) * static_cast<size_t>(n_blks32) + static_cast<size_t>(b) * 8u;
                urange<8>([&](auto s) W2N_LAMBDA {
                    quant32_store_q81(es::simd<float, 32>(yn.template select<32, 1>(32 * s)), dst + s);
                });
            }
        });
    return true;
}

// Fast 1-pass ESIMD GRF128 Q8_1 Quantizer (1 thread = 1 block of 32 floats, zero subgroup shuffles!)
inline bool try_launch_quantize_q8_1(sycl::queue& q, const float* x, Q81BlockRaw* y, int n_total) {
    if (!w2_norm_enabled() || !x || !y || n_total < kW2QuantMinElements || (n_total & 31) != 0) return false;
    const size_t n_blks = static_cast<size_t>(n_total >> 5);
    constexpr size_t WG = 32;
    const size_t gs = ((n_blks + WG - 1u) / WG) * WG;
#if GLIMMER_W2N_GRF_PROPS
    auto props = sx::properties{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.parallel_for<KW2QuantQ81>(
        sycl::nd_range<1>(gs, WG),
#if GLIMMER_W2N_GRF_PROPS
        props,
#endif
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const size_t b = it.get_global_id(0);
            if (b >= n_blks) return;
            es::simd<float, 32> v = ld_cached<float, 32, 4>(reinterpret_cast<const uint8_t*>(x + b * 32u));
            quant32_store_q81(v, y + b);
        });
    return true;
}

// Fast 1-pass ESIMD GRF128 SwiGLU + Q8_1 Quantizer
inline bool try_launch_swiglu_quant_q8_1(sycl::queue& q, float* gate_io, const float* up,
                                         Q81BlockRaw* y_q8, int n_total, bool write_f32) {
    if (!w2_norm_enabled() || !gate_io || !up || !y_q8 || n_total < kW2QuantMinElements || (n_total & 31) != 0) return false;
    const size_t n_blks = static_cast<size_t>(n_total >> 5);
    constexpr size_t WG = 32;
    const size_t gs = ((n_blks + WG - 1u) / WG) * WG;
#if GLIMMER_W2N_GRF_PROPS
    auto props = sx::properties{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.parallel_for<KW2SwigluQ81>(
        sycl::nd_range<1>(gs, WG),
#if GLIMMER_W2N_GRF_PROPS
        props,
#endif
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const size_t b = it.get_global_id(0);
            if (b >= n_blks) return;
            es::simd<float, 32> g = ld_cached<float, 32, 4>(reinterpret_cast<const uint8_t*>(gate_io + b * 32u));
            es::simd<float, 32> u = ld_cached<float, 32, 4>(reinterpret_cast<const uint8_t*>(up + b * 32u));
            es::simd<float, 32> v = (g / (1.0f + es::exp(-g))) * u;
            if (write_f32) st_vec<float, 32, 4>(reinterpret_cast<uint8_t*>(gate_io + b * 32u), v);
            quant32_store_q81(v, y_q8 + b);
        });
    return true;
}

// Fast 1-pass ESIMD GRF128 AttnGate + Q8_1 Quantizer
inline bool try_launch_attn_gate_quant_q8_1(sycl::queue& q, const float* attn_out, const float* gate,
                                            Q81BlockRaw* y_q8, int n_total) {
    if (!w2_norm_enabled() || !attn_out || !gate || !y_q8 || n_total < kW2QuantMinElements || (n_total & 31) != 0) return false;
    const size_t n_blks = static_cast<size_t>(n_total >> 5);
    constexpr size_t WG = 32;
    const size_t gs = ((n_blks + WG - 1u) / WG) * WG;
#if GLIMMER_W2N_GRF_PROPS
    auto props = sx::properties{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.parallel_for<KW2AttnGateQ81>(
        sycl::nd_range<1>(gs, WG),
#if GLIMMER_W2N_GRF_PROPS
        props,
#endif
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const size_t b = it.get_global_id(0);
            if (b >= n_blks) return;
            es::simd<float, 32> a = ld_cached<float, 32, 4>(reinterpret_cast<const uint8_t*>(attn_out + b * 32u));
            es::simd<float, 32> g = ld_cached<float, 32, 4>(reinterpret_cast<const uint8_t*>(gate + b * 32u));
            es::simd<float, 32> v = a * (1.0f / (1.0f + es::exp(-g)));
            quant32_store_q81(v, y_q8 + b);
        });
    return true;
}

} // namespace strata::glimmer::sycl_kernels::w2_norm
