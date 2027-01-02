// SPDX-License-Identifier: MIT
// engine/src/glimmer/sycl/glimmer_sycl_w2_prefill.hpp
// Cleanroom Wave-2 Intel Xe2 Battlemage (bmg-g31 / bmg-g21) ESIMD INT8 XMX DPAS prefill v2 kernels
// for strata-glimmer SOA-16 weights (Q4_K, Q5_K, Q6_K).
// Ported from verified Strata-Kernel-Lab xe2_q4_k_prefill_gemm_v2 (134.2 TFLOPS, 0 B spill) and
// xe2_q6_k_prefill_gemm_v2 (82.6 TFLOPS, 0 B spill) on Arc Pro B70.
// Zero ggml / zero llama.cpp / zero MMQ / zero MITNC-1.0.
#pragma once

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#if __has_include(<sycl/ext/intel/experimental/grf_size_properties.hpp>)
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#define GLIMMER_W2_GRF_PROPS 1
#else
#define GLIMMER_W2_GRF_PROPS 0
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <utility>

namespace strata::glimmer::sycl_kernels::w2 {

namespace es = sycl::ext::intel::esimd;
namespace sx = sycl::ext::oneapi::experimental;

#define W2_FN inline __attribute__((always_inline)) SYCL_ESIMD_FUNCTION
#define W2_LAMBDA SYCL_ESIMD_FUNCTION

constexpr int kTokGroup = 32;
constexpr float kBias = 12582912.0f;
constexpr int kBiasBits = 0x4B400000;
constexpr int kAct2Q8KBlock = 8192 + 1024 + 128; // 9344 B per 32 tokens x 256 weights

constexpr int pad_to(int v, int m) { return (v + m - 1) / m * m; }
constexpr size_t act2_q8k_stride(int K) {
    return static_cast<size_t>(pad_to(K, 256) / 256) * static_cast<size_t>(kAct2Q8KBlock);
}
constexpr size_t act2_q8k_bytes(int M, int K) {
    return static_cast<size_t>(pad_to(M, kTokGroup) / kTokGroup) * act2_q8k_stride(K);
}

template <class F, int... I>
W2_FN void urange_(F&& f, std::integer_sequence<int, I...>) {
    (f(std::integral_constant<int, I>{}), ...);
}
template <int N, class F>
W2_FN void urange(F&& f) {
    urange_(f, std::make_integer_sequence<int, N>{});
}

template <class T, int N, int Al = 64>
W2_FN es::simd<T, N> ld_past(const uint8_t* p) {
    constexpr sx::properties h{
        es::cache_hint_L1<es::cache_hint::uncached>,
        es::cache_hint_L2<es::cache_hint::cached>,
        es::alignment<Al>};
    return es::block_load<T, N>(reinterpret_cast<const T*>(p), h);
}

template <class T, int N, int Al = 4>
W2_FN es::simd<T, N> ld_cached(const uint8_t* p) {
    constexpr sx::properties h{
        es::cache_hint_L1<es::cache_hint::cached>,
        es::cache_hint_L2<es::cache_hint::cached>,
        es::alignment<Al>};
    return es::block_load<T, N>(reinterpret_cast<const T*>(p), h);
}

template <class T, int N>
W2_FN void st_vec(uint8_t* p, es::simd<T, N> v) {
    constexpr sx::properties h{es::alignment<4>};
    es::block_store<T, N>(reinterpret_cast<T*>(p), v, h);
}

template <int DW>
W2_FN void pf_l1(const uint8_t* p) {
    constexpr sx::properties h{
        es::cache_hint_L1<es::cache_hint::cached>,
        es::cache_hint_L2<es::cache_hint::cached>,
        es::alignment<4>};
    es::prefetch<uint32_t, DW>(reinterpret_cast<const uint32_t*>(p), h);
}

template <int N>
W2_FN es::simd<float, N> mul_add(es::simd<float, N> a, es::simd<float, N> b, es::simd<float, N> c) {
    return es::simd<float, N>(__builtin_elementwise_fma(a.data(), b.data(), c.data()));
}

template <int N>
W2_FN es::simd<float, N> fp16_to_f32(es::simd<uint16_t, N> d16) {
    es::simd<uint32_t, N> h = d16;
    es::simd<uint32_t, N> m = h & 0x7FFFu;
    es::simd<uint32_t, N> sub = m | 0x3F000000u;
    es::simd<float, N> fs = es::simd<float, N>(sub.template bit_cast_view<float>()) - 0.5f;
    es::simd<uint32_t, N> bits = (m << 13) + 0x38000000u;
    bits.merge(es::simd<uint32_t, N>(fs.template bit_cast_view<uint32_t>()), m < 0x400u);
    bits = bits | ((h & 0x8000u) << 16);
    return es::simd<float, N>(bits.template bit_cast_view<float>());
}

template <int N>
W2_FN es::simd<uint16_t, N> int_to_fp16(es::simd<int, N> v) {
    es::simd<float, N> f = v;
    es::simd<sycl::half, N> h = f;
    return es::simd<uint16_t, N>(h.template bit_cast_view<uint16_t>());
}

template <int N>
W2_FN es::simd<uint16_t, N> sub_fp16(es::simd<uint16_t, N> a, es::simd<uint16_t, N> b) {
    es::simd<sycl::half, N> r =
        es::simd<sycl::half, N>(a.template bit_cast_view<sycl::half>()) -
        es::simd<sycl::half, N>(b.template bit_cast_view<sycl::half>());
    return es::simd<uint16_t, N>(r.template bit_cast_view<uint16_t>());
}

W2_FN es::simd<int, 128> dpas_u8s8_8(es::simd<int, 128> acc, es::simd<uint32_t, 128> w, es::simd<int8_t, 256> a) {
    using T = es::xmx::dpas_argument_type;
    return es::xmx::dpas<8, 8, int, int, uint32_t, int8_t, T::u8, T::s8>(acc, w, a);
}

W2_FN es::simd<int, 128> dpas_s8s8_8(es::simd<int, 128> acc, es::simd<uint32_t, 128> w, es::simd<int8_t, 256> a) {
    using T = es::xmx::dpas_argument_type;
    return es::xmx::dpas<8, 8, int, int, uint32_t, int8_t, T::s8, T::s8>(acc, w, a);
}

W2_FN es::simd<float, 128> dpas_fp16_8(es::simd<float, 128> acc, es::simd<uint32_t, 128> w, es::simd<uint16_t, 128> a) {
    es::simd<sycl::half, 256> wh = w.template bit_cast_view<sycl::half>();
    es::simd<sycl::half, 128> ah = a.template bit_cast_view<sycl::half>();
    return es::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(acc, wh, ah);
}

W2_FN void store_rows16(float* y, es::simd<float, 16> v, int r0, int N) {
    if (r0 + 16 <= N) {
        st_vec<float, 16>(reinterpret_cast<uint8_t*>(y + r0), v);
    } else {
        for (int i = 0; i < N - r0; ++i) {
            st_vec<float, 1>(reinterpret_cast<uint8_t*>(y + r0 + i), es::simd<float, 1>(v.template select<1, 1>(i)));
        }
    }
}

// =============================================================================
// 1. Wave-2 Q8_K Activation Quantizer (FP32 [M][K] -> 32-token packed act2)
// =============================================================================
class KW2QuantAct2Q8K;

inline void launch_quant_act2_q8k(sycl::queue& q, const float* x_f32, uint8_t* act2, int M, int K) {
    const int nb = pad_to(K, 256) / 256;
    const int total = (pad_to(M, kTokGroup) / 8) * nb;
    const int wg = 16;
    const int gs = pad_to(total, wg);
#if GLIMMER_W2_GRF_PROPS
    auto props = sx::properties{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.parallel_for<KW2QuantAct2Q8K>(
        sycl::nd_range<1>(static_cast<size_t>(gs), static_cast<size_t>(wg)),
#if GLIMMER_W2_GRF_PROPS
        props,
#endif
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int id = static_cast<int>(it.get_global_id(0));
            if (id >= total) return;
            const int tg = id / nb;
            const int b  = id % nb;
            es::simd<int8_t, 2048> q8(static_cast<int8_t>(0));
            es::simd<float, 8> d8(0.0f);
            es::simd<uint32_t, 64> h8(0u);
            urange<8>([&](auto k) W2_LAMBDA {
                const int m = 8 * tg + static_cast<int>(k);
                if (m < M) {
                    const float* xp = x_f32 + static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(b) * 256u;
                    es::simd<float, 256> v;
                    urange<4>([&](auto i) W2_LAMBDA {
                        v.template select<64, 1>(64 * i) = ld_cached<float, 64, 4>(reinterpret_cast<const uint8_t*>(xp + 64 * i));
                    });
                    es::simd<float, 256> av = es::abs(v);
                    float amax = 0.0f;
                    urange<8>([&](auto s) W2_LAMBDA {
                        const float mv = es::hmax<float>(es::simd<float, 32>(av.template select<32, 1>(32 * s)));
                        amax = mv > amax ? mv : amax;
                    });
                    float ds = 0.0f, inv_d = 0.0f;
                    if (amax > 1e-30f) {
                        ds = amax * (1.0f / 127.0f);
                        inv_d = 127.0f / amax;
                    }
                    d8[k] = ds;
                    es::simd<int, 8> sums(0);
                    urange<8>([&](auto s) W2_LAMBDA {
                        es::simd<int, 32> qi = es::rnde<float>(es::simd<float, 32>(v.template select<32, 1>(32 * s)) * inv_d);
                        q8.template select<32, 1>(256 * s + 32 * k) = qi;
                        sums[s] = es::reduce<int>(qi, std::plus<>());
                    });
                    es::simd<int, 8> a1 = sums >> 1;
                    es::simd<int, 8> a2 = sums - a1;
                    es::simd<uint32_t, 8> f1 = int_to_fp16<8>(a1);
                    es::simd<uint32_t, 8> f2 = int_to_fp16<8>(a2);
                    h8.template select<8, 1>(8 * k) = f1 | (f2 << 16);
                }
            });
            uint8_t* out = act2 + static_cast<size_t>(tg / 4) * act2_q8k_stride(K) + static_cast<size_t>(b) * kAct2Q8KBlock;
            const int g = tg % 4;
            urange<8>([&](auto s) W2_LAMBDA {
                st_vec<uint32_t, 64>(out + s * 1024 + g * 256,
                                     es::simd<uint32_t, 64>(q8.template bit_cast_view<uint32_t>().template select<64, 1>(64 * s)));
            });
            st_vec<uint32_t, 64>(out + 8192 + g * 256, h8);
            st_vec<float, 8>(out + 9216 + g * 32, d8);
        });
}

// =============================================================================
// 2. Wave-2 Q4_K (IS_Q5=false) & Q5_K (IS_Q5=true) Prefill v2 on Glimmer SOA-16
//    Double-buffered weight ring + rotating L1 activation ring + FP16 DPAS mins
//    Strictly GRF128 (0 B spill)
// =============================================================================
template <int G, bool IS_Q5> class KW2Q45KSoa16Prefill;

template <int G, bool IS_Q5>
inline void launch_q45k_soa16_prefill_g(sycl::queue& q, const uint8_t* W_soa16, const uint8_t* act2,
                                        float* Y, int M, int N, int K, int rows_per_wg) {
    constexpr int T = 8 * G;              // 32 tokens per thread for G=4
    constexpr int kSeq = 9 * G;           // 8 sub-blocks + 1 mins group
    constexpr int kAring = (G == 4) ? 4 : 6;
    constexpr size_t kTileBytes = IS_Q5 ? 2816u : 2304u; // 44*64 vs 36*64
    constexpr size_t kQBase = IS_Q5 ? (12u * 64u) : (4u * 64u);
    const int nb = K / 256;
    const int n_panels = (N + 15) / 16;
    const int nt = (M + T - 1) / T;
    const int n_rg = (n_panels + rows_per_wg - 1) / rows_per_wg;
    const size_t n_groups = static_cast<size_t>(n_rg) * static_cast<size_t>(nt);
    const size_t panel_bytes = static_cast<size_t>(nb) * kTileBytes;
    const size_t a_stride = act2_q8k_stride(K);

#if GLIMMER_W2_GRF_PROPS
    auto props = sx::properties{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.parallel_for<KW2Q45KSoa16Prefill<G, IS_Q5>>(
        sycl::nd_range<1>(n_groups * static_cast<size_t>(rows_per_wg), static_cast<size_t>(rows_per_wg)),
#if GLIMMER_W2_GRF_PROPS
        props,
#endif
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int grp = static_cast<int>(it.get_group(0));
            const int lid = static_cast<int>(it.get_local_id(0));
            const int panel = (grp / nt) * rows_per_wg + lid;
            const int t0 = (grp % nt) * T;
            if (panel >= n_panels) return;

            es::simd<float, 128 * G> acc(0.0f);
            const uint8_t* wp = W_soa16 + static_cast<size_t>(panel) * panel_bytes;
            const uint8_t* aq = act2 + static_cast<size_t>(t0 / kTokGroup) * a_stride + static_cast<size_t>(t0 % kTokGroup) * 32u;

            es::simd<uint32_t, kAring * 64> act;
            es::simd<float, T> d_cur, d_nxt;

            auto load_act = [&](auto n) W2_LAMBDA {
                constexpr int nn = static_cast<int>(n);
                act.template select<64, 1>((nn % kAring) * 64) =
                    ld_cached<uint32_t, 64, 64>(aq + (nn / kSeq) * kAct2Q8KBlock + ((nn % kSeq) / G) * 1024 + (nn % G) * 256);
            };
            auto load_d = [&](int blk_off) W2_LAMBDA {
                return ld_cached<float, T, 4>(aq - static_cast<size_t>(t0 % kTokGroup) * 32u +
                                              static_cast<size_t>(blk_off) * kAct2Q8KBlock + 9216u +
                                              static_cast<size_t>(t0 % kTokGroup) * 4u);
            };

            urange<kAring>([&](auto n) W2_LAMBDA { load_act(n); });
            d_cur = load_d(0);
            es::simd<uint32_t, 64> head = ld_past<uint32_t, 64, 64>(wp);
            es::simd<uint32_t, 64> headn;
            es::simd<uint32_t, 64> qv0_cur = ld_past<uint32_t, 64, 64>(wp + kQBase);
            es::simd<uint32_t, 64> qv1_cur = ld_past<uint32_t, 64, 64>(wp + kQBase + 256u);
            es::simd<uint32_t, 64> qv0_nxt, qv1_nxt;

            int turn = lid;
            for (int c = 0; c < nb; ++c, wp += kTileBytes, aq += kAct2Q8KBlock) {
                const bool more = (c + 1 < nb);
                es::simd<uint32_t, 16> dm  = head.template select<16, 1>(0);
                es::simd<uint32_t, 16> sc0 = head.template select<16, 1>(16);
                es::simd<uint32_t, 16> sc1 = head.template select<16, 1>(32);
                es::simd<uint32_t, 16> sc2 = head.template select<16, 1>(48);
                es::simd<float, 16> d_w = fp16_to_f32<16>(es::simd<uint16_t, 16>(dm & 0xFFFFu));

                es::simd<uint32_t, IS_Q5 ? 64 : 1> qh0, qh1;
                if constexpr (IS_Q5) {
                    qh0 = ld_past<uint32_t, 64, 64>(wp + 4u * 64u);
                    qh1 = ld_past<uint32_t, 64, 64>(wp + 8u * 64u);
                }

                urange<4>([&](auto g_idx) W2_LAMBDA {
                    constexpr int g = static_cast<int>(g_idx);
                    // Preload next group's weights ahead of DPAS (double-buffered weight ring)
                    if constexpr (g < 3) {
                        qv0_nxt = ld_past<uint32_t, 64, 64>(wp + kQBase + (g + 1) * 512u);
                        qv1_nxt = ld_past<uint32_t, 64, 64>(wp + kQBase + (g + 1) * 512u + 256u);
                    } else if (more) {
                        qv0_nxt = ld_past<uint32_t, 64, 64>(wp + kTileBytes + kQBase);
                        qv1_nxt = ld_past<uint32_t, 64, 64>(wp + kTileBytes + kQBase + 256u);
                    }
                    if constexpr (g == 1) {
                        if (more) headn = ld_past<uint32_t, 64, 64>(wp + kTileBytes);
                    }
                    if constexpr (g == 2) {
                        if (more) d_nxt = load_d(1);
                    }

                    urange<2>([&](auto half) W2_LAMBDA {
                        constexpr int b = 2 * g + static_cast<int>(half);
                        if (turn == 0) {
                            constexpr int far = b + 4;
                            if (far < 8 || more) {
                                urange<G>([&](auto gg) W2_LAMBDA {
                                    pf_l1<64>(aq + (far / 8) * kAct2Q8KBlock + (far % 8) * 1024 + gg * 256);
                                });
                            }
                            turn = rows_per_wg;
                        }
                        --turn;

                        es::simd<uint32_t, 16> sv;
                        if constexpr (b < 4) {
                            sv = (sc0 >> static_cast<uint32_t>(8 * b)) & 63u;
                        } else {
                            constexpr int i = b - 4;
                            sv = ((sc2 >> static_cast<uint32_t>(8 * i)) & 15u) |
                                 ((sc0 >> static_cast<uint32_t>(8 * i + 2)) & 0x30u);
                        }
                        es::simd<float, 16> s = es::simd<float, 16>(sv) * d_w;
                        es::simd<float, 16> nb16 = s * (-kBias);

                        es::simd<uint32_t, 128> bw;
                        if constexpr (half == 0) {
                            if constexpr (IS_Q5) {
                                bw.template select<64, 1>(0)  = (qv0_cur & 0x0F0F0F0Fu) | (((qh0 >> (2 * g)) & 0x01010101u) << 4);
                                bw.template select<64, 1>(64) = (qv1_cur & 0x0F0F0F0Fu) | (((qh1 >> (2 * g)) & 0x01010101u) << 4);
                            } else {
                                bw.template select<64, 1>(0)  = qv0_cur & 0x0F0F0F0Fu;
                                bw.template select<64, 1>(64) = qv1_cur & 0x0F0F0F0Fu;
                            }
                        } else {
                            if constexpr (IS_Q5) {
                                bw.template select<64, 1>(0)  = ((qv0_cur >> 4) & 0x0F0F0F0Fu) | (((qh0 >> (2 * g + 1)) & 0x01010101u) << 4);
                                bw.template select<64, 1>(64) = ((qv1_cur >> 4) & 0x0F0F0F0Fu) | (((qh1 >> (2 * g + 1)) & 0x01010101u) << 4);
                            } else {
                                bw.template select<64, 1>(0)  = (qv0_cur >> 4) & 0x0F0F0F0Fu;
                                bw.template select<64, 1>(64) = (qv1_cur >> 4) & 0x0F0F0F0Fu;
                            }
                        }

                        urange<G>([&](auto gg) W2_LAMBDA {
                            constexpr int n = b * G + static_cast<int>(gg);
                            es::simd<int8_t, 256> ao =
                                act.template bit_cast_view<int8_t>().template select<256, 1>((n % kAring) * 256);
                            es::simd<int, 128> bits = dpas_u8s8_8(es::simd<int, 128>(kBiasBits), bw, ao);
                            es::simd<float, 128> f = bits.template bit_cast_view<float>();
                            urange<8>([&](auto r) W2_LAMBDA {
                                const float dr = d_cur[8 * gg + r];
                                acc.template select<16, 1>(128 * gg + 16 * r) +=
                                    mul_add<16>(f.template select<16, 1>(16 * r), s, nb16) * dr;
                            });
                            if (n + kAring < kSeq || more) {
                                load_act(std::integral_constant<int, n + kAring>{});
                            }
                        });
                    });

                    if constexpr (g < 3) {
                        qv0_cur = qv0_nxt;
                        qv1_cur = qv1_nxt;
                    } else if (more) {
                        qv0_cur = qv0_nxt;
                        qv1_cur = qv1_nxt;
                    }
                });

                // Minimums: single FP16 DPAS per 8 tokens per 256 weights (exact integer sums)
                {
                    es::simd<float, 16> dmin_neg = fp16_to_f32<16>(es::simd<uint16_t, 16>(dm >> 16)) * (-1.0f);
                    es::simd<uint32_t, 32> m;
                    m.template select<16, 1>(0)  = sc1 & 0x3F3F3F3Fu;
                    m.template select<16, 1>(16) = ((sc2 >> 4) & 0x0F0F0F0Fu) | ((sc1 >> 2) & 0x30303030u);
                    es::simd<uint32_t, 128> wm;
                    urange<8>([&](auto s_idx) W2_LAMBDA {
                        constexpr int s = static_cast<int>(s_idx);
                        es::simd<uint32_t, 16> v = m.template select<16, 1>((s / 4) * 16);
                        wm.template select<16, 1>(16 * s) =
                            ((v >> static_cast<uint32_t>((s % 4) * 8)) & 0x3Fu) * 0x10001u + 0x64006400u;
                    });
                    es::simd<uint16_t, 256> wh = sub_fp16<256>(
                        es::simd<uint16_t, 256>(wm.template bit_cast_view<uint16_t>()),
                        es::simd<uint16_t, 256>(static_cast<uint16_t>(0x6400)));
                    wm = wh.template bit_cast_view<uint32_t>();

                    urange<G>([&](auto gg) W2_LAMBDA {
                        constexpr int n = 8 * G + static_cast<int>(gg);
                        es::simd<uint16_t, 128> h =
                            act.template bit_cast_view<uint16_t>().template select<128, 1>((n % kAring) * 128);
                        es::simd<float, 128> y = dpas_fp16_8(es::simd<float, 128>(0.0f), wm, h);
                        urange<8>([&](auto r) W2_LAMBDA {
                            const float dr = d_cur[8 * gg + r];
                            acc.template select<16, 1>(128 * gg + 16 * r) +=
                                y.template select<16, 1>(16 * r) * dmin_neg * dr;
                        });
                        if (more) {
                            load_act(std::integral_constant<int, n + kAring>{});
                        }
                    });
                }

                if (more) {
                    head = headn;
                    d_cur = d_nxt;
                }
            }

            float* y_out = Y + static_cast<size_t>(t0) * static_cast<size_t>(N);
            urange<T>([&](auto k) W2_LAMBDA {
                if (t0 + static_cast<int>(k) < M) {
                    store_rows16(y_out + static_cast<size_t>(k) * static_cast<size_t>(N),
                                 acc.template select<16, 1>(16 * k), panel * 16, N);
                }
            });
        });
}

// =============================================================================
// 3. Wave-2 Q6_K Prefill v2 on Glimmer SOA-16 tiles (GRF128, 0 B spill)
//    Tile layout (3360 B / 16 rows x 256 weights):
//      [0..31]    : fp16 d[16]
//      w32[0..31] : ql (half 0: 0..15, half 1: 16..31)
//      w32[32..47]: qh (half 0: 32..39, half 1: 40..47)
//      w32[48..51]: sc_all (16 signed int8 scales per row)
// =============================================================================
template <int G> class KW2Q6KSoa16Prefill;

template <int G>
inline void launch_q6k_soa16_prefill_g(sycl::queue& q, const uint8_t* W_soa16, const uint8_t* act2,
                                       float* Y, int M, int N, int K, int rows_per_wg) {
    constexpr int T = 8 * G;
    constexpr int kSeq = 8 * G;           // no mins group for Q6_K
    constexpr int kAring = 2;             // compact activation ring for 0 B spill at GRF128
    constexpr size_t kTileBytes = 3360u;
    const int nb = K / 256;
    const int n_panels = (N + 15) / 16;
    const int nt = (M + T - 1) / T;
    const int n_rg = (n_panels + rows_per_wg - 1) / rows_per_wg;
    const size_t n_groups = static_cast<size_t>(n_rg) * static_cast<size_t>(nt);
    const size_t panel_bytes = static_cast<size_t>(nb) * kTileBytes;
    const size_t a_stride = act2_q8k_stride(K);

#if GLIMMER_W2_GRF_PROPS
    auto props = sx::properties{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.parallel_for<KW2Q6KSoa16Prefill<G>>(
        sycl::nd_range<1>(n_groups * static_cast<size_t>(rows_per_wg), static_cast<size_t>(rows_per_wg)),
#if GLIMMER_W2_GRF_PROPS
        props,
#endif
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int grp = static_cast<int>(it.get_group(0));
            const int lid = static_cast<int>(it.get_local_id(0));
            const int panel = (grp / nt) * rows_per_wg + lid;
            const int t0 = (grp % nt) * T;
            if (panel >= n_panels) return;

            es::simd<float, 128 * G> acc(0.0f);
            const uint8_t* wp = W_soa16 + static_cast<size_t>(panel) * panel_bytes;
            const uint8_t* aq = act2 + static_cast<size_t>(t0 / kTokGroup) * a_stride + static_cast<size_t>(t0 % kTokGroup) * 32u;

            es::simd<uint32_t, kAring * 64> act;
            es::simd<float, T> d_cur, d_nxt;

            auto load_act = [&](auto n) W2_LAMBDA {
                constexpr int nn = static_cast<int>(n);
                act.template select<64, 1>((nn % kAring) * 64) =
                    ld_cached<uint32_t, 64, 64>(aq + (nn / kSeq) * kAct2Q8KBlock + ((nn % kSeq) / G) * 1024 + (nn % G) * 256);
            };
            auto load_d = [&](int blk_off) W2_LAMBDA {
                return ld_cached<float, T, 4>(aq - static_cast<size_t>(t0 % kTokGroup) * 32u +
                                              static_cast<size_t>(blk_off) * kAct2Q8KBlock + 9216u +
                                              static_cast<size_t>(t0 % kTokGroup) * 4u);
            };

            urange<kAring>([&](auto n) W2_LAMBDA { load_act(n); });
            d_cur = load_d(0);

            int turn = lid;
            for (int c = 0; c < nb; ++c, wp += kTileBytes, aq += kAct2Q8KBlock) {
                const bool more = (c + 1 < nb);
                es::simd<float, 16> d_w = fp16_to_f32<16>(ld_past<uint16_t, 16, 32>(wp));
                const uint8_t* w32 = wp + 32u;
                es::simd<uint32_t, 64> sc_all = ld_past<uint32_t, 64, 32>(w32 + 48u * 64u);

                urange<2>([&](auto h_idx) W2_LAMBDA {
                    constexpr int half = static_cast<int>(h_idx);
                    if constexpr (half == 1) {
                        if (more) d_nxt = load_d(1);
                    }
                    es::simd<uint32_t, 16> sc_a = sc_all.template select<16, 1>((half * 2 + 0) * 16);
                    es::simd<uint32_t, 16> sc_b = sc_all.template select<16, 1>((half * 2 + 1) * 16);
                    es::simd<uint32_t, 128> qh;
                    qh.template select<64, 1>(0)  = ld_past<uint32_t, 64, 32>(w32 + (32u + half * 8u) * 64u);
                    qh.template select<64, 1>(64) = ld_past<uint32_t, 64, 32>(w32 + (36u + half * 8u) * 64u);

                    urange<4>([&](auto q_idx) W2_LAMBDA {
                        constexpr int qid = static_cast<int>(q_idx);
                        constexpr int b = half * 4 + qid;
                        if (turn == 0) {
                            constexpr int far = b + 4;
                            if (far < 8 || more) {
                                urange<G>([&](auto gg) W2_LAMBDA {
                                    pf_l1<64>(aq + (far / 8) * kAct2Q8KBlock + (far % 8) * 1024 + gg * 256);
                                });
                            }
                            turn = rows_per_wg;
                        }
                        --turn;

                        es::simd<uint32_t, 128> ql;
                        constexpr size_t q_off = (half * 16u + (qid & 1) * 8u) * 64u;
                        ql.template select<64, 1>(0)  = ld_past<uint32_t, 64, 32>(w32 + q_off);
                        ql.template select<64, 1>(64) = ld_past<uint32_t, 64, 32>(w32 + q_off + 256u);

                        es::simd<uint32_t, 128> lo4 = (qid < 2) ? (ql & 0x0F0F0F0Fu) : ((ql >> 4) & 0x0F0F0F0Fu);
                        es::simd<uint32_t, 128> u = lo4 | (((qh >> static_cast<uint32_t>(qid * 2)) & 0x03030303u) << 4);
                        es::simd<int8_t, 512> qi = u.template bit_cast_view<int8_t>() - static_cast<int8_t>(32);
                        es::simd<uint32_t, 128> bw = qi.template bit_cast_view<uint32_t>();

                        // Half-zeroed weight operands for 16-element sub-scales s0 (0..15) and s1 (16..31)
                        es::simd<uint32_t, 128> bw0(0u), bw1(0u);
                        bw0.template select<64, 1>(0)  = bw.template select<64, 1>(0);
                        bw1.template select<64, 1>(64) = bw.template select<64, 1>(64);

                        es::simd<uint32_t, 16> sw = (qid < 2) ? sc_a : sc_b;
                        constexpr int bsh = (qid & 1) * 16;
                        es::simd<int32_t, 16> s0i = es::simd<int32_t, 16>(es::simd<int32_t, 16>((sw >> bsh) & 0xFFu) << 24) >> 24;
                        es::simd<int32_t, 16> s1i = es::simd<int32_t, 16>(es::simd<int32_t, 16>((sw >> (bsh + 8)) & 0xFFu) << 24) >> 24;
                        es::simd<float, 16> s0 = d_w * es::simd<float, 16>(s0i);
                        es::simd<float, 16> s1 = d_w * es::simd<float, 16>(s1i);
                        es::simd<float, 16> nb0 = s0 * (-kBias);
                        es::simd<float, 16> nb1 = s1 * (-kBias);

                        urange<G>([&](auto gg) W2_LAMBDA {
                            constexpr int n = b * G + static_cast<int>(gg);
                            es::simd<int8_t, 256> ao =
                                act.template bit_cast_view<int8_t>().template select<256, 1>((n % kAring) * 256);
                            es::simd<int, 128> bits0 = dpas_s8s8_8(es::simd<int, 128>(kBiasBits), bw0, ao);
                            es::simd<int, 128> bits1 = dpas_s8s8_8(es::simd<int, 128>(kBiasBits), bw1, ao);
                            es::simd<float, 128> f0 = bits0.template bit_cast_view<float>();
                            es::simd<float, 128> f1 = bits1.template bit_cast_view<float>();
                            urange<8>([&](auto r) W2_LAMBDA {
                                const float dr = d_cur[8 * gg + r];
                                es::simd<float, 16> p0 = mul_add<16>(f0.template select<16, 1>(16 * r), s0, nb0);
                                es::simd<float, 16> p1 = mul_add<16>(f1.template select<16, 1>(16 * r), s1, nb1);
                                acc.template select<16, 1>(128 * gg + 16 * r) += (p0 + p1) * dr;
                            });
                            if (n + kAring < kSeq || more) {
                                load_act(std::integral_constant<int, n + kAring>{});
                            }
                        });
                    });
                });

                if (more) d_cur = d_nxt;
            }

            float* y_out = Y + static_cast<size_t>(t0) * static_cast<size_t>(N);
            urange<T>([&](auto k) W2_LAMBDA {
                if (t0 + static_cast<int>(k) < M) {
                    store_rows16(y_out + static_cast<size_t>(k) * static_cast<size_t>(N),
                                 acc.template select<16, 1>(16 * k), panel * 16, N);
                }
            });
        });
}

// =============================================================================
// 4. Wave-2 Prefill v2 for Q4_0 (2), IQ4_XS (23), FastIQ2_XXS (50), FastIQ2_S16 (51),
//    FastIQ3_XXS (52), FastIQ3_S (53) on Glimmer SOA-16 tiles (GRF128, 0 B spill)
// =============================================================================
template <int L>
W2_FN es::simd<uint32_t, L> iq4_lut_bfn_w2(es::simd<uint32_t, L> q) {
    constexpr uint32_t table[16] = {
        0x81818181u, 0x98989898u, 0xadadadadu, 0xbfbfbfbfu,
        0xcfcfcfcfu, 0xddddddddu, 0xeaeaeaeau, 0xf6f6f6f6u,
        0x01010101u, 0x0d0d0d0du, 0x19191919u, 0x26262626u,
        0x35353535u, 0x45454545u, 0x59595959u, 0x71717171u};
    constexpr auto sel = (es::bfn_t::x & ~es::bfn_t::z) | (es::bfn_t::y & es::bfn_t::z);
    es::simd<uint32_t, L> mask[4], a[8], b[4], c[2];
    urange<4>([&](auto i) W2_LAMBDA {
        es::simd<uint32_t, L> bit = (q >> static_cast<uint32_t>(i.value)) & 0x01010101u;
        mask[i] = (bit << 8) - bit;
    });
    urange<8>([&](auto i) W2_LAMBDA {
        a[i] = es::bfn<sel>(es::simd<uint32_t, L>(table[2 * i]), es::simd<uint32_t, L>(table[2 * i + 1]), mask[0]);
    });
    urange<4>([&](auto i) W2_LAMBDA { b[i] = es::bfn<sel>(a[2 * i], a[2 * i + 1], mask[1]); });
    urange<2>([&](auto i) W2_LAMBDA { c[i] = es::bfn<sel>(b[2 * i], b[2 * i + 1], mask[2]); });
    return es::bfn<sel>(c[0], c[1], mask[3]);
}

W2_FN es::simd<uint32_t, 128> unpack_iq3xxs_u_w2(es::simd<uint32_t, 128> q4) {
    return (q4 << 2) +
           (((q4 + 0x0F0F0F0Fu) >> 4) & 0x01010101u) +
           (((q4 + 0x01010101u) >> 4) & 0x01010101u);
}

template <int L>
W2_FN es::simd<uint32_t, L> nvfp4_lut_bfn_w2(es::simd<uint32_t, L> q) {
    constexpr uint32_t table[16] = {
        0x00000000u, 0x01010101u, 0x02020202u, 0x03030303u,
        0x04040404u, 0x06060606u, 0x08080808u, 0x0C0C0C0Cu,
        0x00000000u, 0xFFFFFFFFu, 0xFEFEFEFEu, 0xFDFDFDFDu,
        0xFCFCFCFCu, 0xFAFAFAFAu, 0xF8F8F8F8u, 0xF4F4F4F4u};
    constexpr auto sel = (es::bfn_t::x & ~es::bfn_t::z) | (es::bfn_t::y & es::bfn_t::z);
    es::simd<uint32_t, L> mask[4], a[8], b[4], c[2];
    urange<4>([&](auto i) W2_LAMBDA {
        es::simd<uint32_t, L> bit = (q >> static_cast<uint32_t>(i.value)) & 0x01010101u;
        mask[i] = (bit << 8) - bit;
    });
    urange<8>([&](auto i) W2_LAMBDA {
        a[i] = es::bfn<sel>(es::simd<uint32_t, L>(table[2 * i]), es::simd<uint32_t, L>(table[2 * i + 1]), mask[0]);
    });
    urange<4>([&](auto i) W2_LAMBDA { b[i] = es::bfn<sel>(a[2 * i], a[2 * i + 1], mask[1]); });
    urange<2>([&](auto i) W2_LAMBDA { c[i] = es::bfn<sel>(b[2 * i], b[2 * i + 1], mask[2]); });
    return es::bfn<sel>(c[0], c[1], mask[3]);
}

W2_FN es::simd<float, 16> ue4m3_to_f32_half_w2(es::simd<uint32_t, 16> x) {
    es::simd<uint32_t, 16> exp = (x >> 3) & 0x0Fu;
    es::simd<uint32_t, 16> man = x & 0x07u;
    es::simd<uint32_t, 16> norm_bits = ((exp + 119u) << 23) | (man << 20);
    es::simd<float, 16> res = norm_bits.template bit_cast_view<float>();
    es::simd<float, 16> sub = es::simd<float, 16>(man) * (1.0f / 1024.0f);
    res.merge(sub, exp == 0u);
    res.merge(0.0f, x == 0x7Fu);
    return res;
}

template <int G, int QT> class KW2ExtraSoa16Prefill;

template <int G, int QT>
inline void launch_extra_soa16_prefill_g(sycl::queue& q, const uint8_t* W_soa16, const uint8_t* act2,
                                         float* Y, int M, int N, int K, int rows_per_wg, float alpha = 1.0f) {
    static_assert(QT == 2 || QT == 8 || QT == 11 || QT == 23 || QT == 40 || QT == 42 ||
                  QT == 50 || QT == 51 || QT == 52 || QT == 53);
    constexpr int T = 8 * G;
    constexpr int kSeq = 8 * G;
    constexpr int kAring = (QT == 11 || QT == 40 || QT == 51) ? 2 : 4;
    constexpr size_t kTileBytes =
        (QT == 2)  ? 2304u :
        (QT == 8)  ? 4352u :
        (QT == 11) ? 1760u :
        (QT == 23) ? 2176u :
        (QT == 40) ? 2304u :
        (QT == 42) ? 1152u :
        (QT == 50) ? 1632u :
        (QT == 51) ? 1696u :
                     2144u; // QT == 52, 53
    const int nb = K / 256;
    const int n_panels = (N + 15) / 16;
    const int nt = (M + T - 1) / T;
    const int n_rg = (n_panels + rows_per_wg - 1) / rows_per_wg;
    const size_t n_groups = static_cast<size_t>(n_rg) * static_cast<size_t>(nt);
    const size_t panel_bytes = static_cast<size_t>(nb) * kTileBytes;
    const size_t a_stride = act2_q8k_stride(K);

#if GLIMMER_W2_GRF_PROPS
    auto props = sx::properties{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.parallel_for<KW2ExtraSoa16Prefill<G, QT>>(
        sycl::nd_range<1>(n_groups * static_cast<size_t>(rows_per_wg), static_cast<size_t>(rows_per_wg)),
#if GLIMMER_W2_GRF_PROPS
        props,
#endif
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int grp = static_cast<int>(it.get_group(0));
            const int lid = static_cast<int>(it.get_local_id(0));
            const int panel = (grp / nt) * rows_per_wg + lid;
            const int t0 = (grp % nt) * T;
            if (panel >= n_panels) return;

            es::simd<float, 128 * G> acc(0.0f);
            const uint8_t* wp = W_soa16 + static_cast<size_t>(panel) * panel_bytes;
            const uint8_t* aq = act2 + static_cast<size_t>(t0 / kTokGroup) * a_stride + static_cast<size_t>(t0 % kTokGroup) * 32u;

            es::simd<uint32_t, kAring * 64> act;
            es::simd<float, T> d_cur, d_nxt;

            auto load_act = [&](auto n) W2_LAMBDA {
                constexpr int nn = static_cast<int>(n);
                act.template select<64, 1>((nn % kAring) * 64) =
                    ld_cached<uint32_t, 64, 64>(aq + (nn / kSeq) * kAct2Q8KBlock + ((nn % kSeq) / G) * 1024 + (nn % G) * 256);
            };
            auto load_d = [&](int blk_off) W2_LAMBDA {
                return ld_cached<float, T, 4>(aq - static_cast<size_t>(t0 % kTokGroup) * 32u +
                                              static_cast<size_t>(blk_off) * kAct2Q8KBlock + 9216u +
                                              static_cast<size_t>(t0 % kTokGroup) * 4u);
            };

            urange<kAring>([&](auto n) W2_LAMBDA { load_act(n); });
            d_cur = load_d(0);

            int turn = lid;
            for (int c = 0; c < nb; ++c, wp += kTileBytes, aq += kAct2Q8KBlock) {
                const bool more = (c + 1 < nb);

                auto emit_single = [&](auto b_c, es::simd<uint32_t, 128> bw, es::simd<float, 16> s) W2_LAMBDA {
                    constexpr int b = static_cast<int>(b_c);
                    if (turn == 0) {
                        constexpr int far = b + 4;
                        if (far < 8 || more) {
                            urange<G>([&](auto gg) W2_LAMBDA {
                                pf_l1<64>(aq + (far / 8) * kAct2Q8KBlock + (far % 8) * 1024 + gg * 256);
                            });
                        }
                        turn = rows_per_wg;
                    }
                    --turn;
                    if constexpr (b == 4) {
                        if (more) d_nxt = load_d(1);
                    }
                    es::simd<float, 16> nb16 = s * (-kBias);
                    urange<G>([&](auto gg) W2_LAMBDA {
                        constexpr int n = b * G + static_cast<int>(gg);
                        es::simd<int8_t, 256> ao =
                            act.template bit_cast_view<int8_t>().template select<256, 1>((n % kAring) * 256);
                        es::simd<int, 128> bits = dpas_s8s8_8(es::simd<int, 128>(kBiasBits), bw, ao);
                        es::simd<float, 128> f = bits.template bit_cast_view<float>();
                        urange<8>([&](auto r) W2_LAMBDA {
                            const float dr = d_cur[8 * gg + r];
                            acc.template select<16, 1>(128 * gg + 16 * r) +=
                                mul_add<16>(f.template select<16, 1>(16 * r), s, nb16) * dr;
                        });
                        if (n + kAring < kSeq || more) {
                            load_act(std::integral_constant<int, n + kAring>{});
                        }
                    });
                };

                if constexpr (QT == 2) {
                    urange<8>([&](auto sub) W2_LAMBDA {
                        const uint8_t* sp = wp + static_cast<size_t>(sub) * 288u;
                        es::simd<float, 16> dw = fp16_to_f32<16>(ld_past<uint16_t, 16, 32>(sp));
                        es::simd<uint32_t, 64> q64 = ld_past<uint32_t, 64, 32>(sp + 32u);
                        es::simd<uint32_t, 128> bw;
                        es::simd<uint32_t, 64> lo_u = q64 & 0x0F0F0F0Fu;
                        es::simd<uint32_t, 64> hi_u = (q64 >> 4) & 0x0F0F0F0Fu;
                        es::simd<int8_t, 256> lo_i = lo_u.template bit_cast_view<int8_t>() - static_cast<int8_t>(8);
                        es::simd<int8_t, 256> hi_i = hi_u.template bit_cast_view<int8_t>() - static_cast<int8_t>(8);
                        bw.template select<64, 1>(0)  = lo_i.template bit_cast_view<uint32_t>();
                        bw.template select<64, 1>(64) = hi_i.template bit_cast_view<uint32_t>();
                        emit_single(sub, bw, dw);
                    });
                } else if constexpr (QT == 8) {
                    urange<8>([&](auto sub) W2_LAMBDA {
                        const uint8_t* sp = wp + static_cast<size_t>(sub) * 544u;
                        es::simd<float, 16> dw = fp16_to_f32<16>(ld_past<uint16_t, 16, 32>(sp));
                        es::simd<uint32_t, 128> bw;
                        bw.template select<64, 1>(0)  = ld_past<uint32_t, 64, 32>(sp + 32u);
                        bw.template select<64, 1>(64) = ld_past<uint32_t, 64, 32>(sp + 32u + 256u);
                        emit_single(sub, bw, dw);
                    });
                } else if constexpr (QT == 11) {
                    // Q3_K: 32B d[16] + 27 u32 words x 16 rows (dual-DPAS 16-elem sub-scales, GRF128, 0 B spill)
                    es::simd<float, 16> d = fp16_to_f32<16>(ld_past<uint16_t, 16, 32>(wp));
                    const uint8_t* w32 = wp + 32u;
                    es::simd<uint32_t, 16> sr0 = ld_past<uint32_t, 16, 32>(w32 + 24u * 64u);
                    es::simd<uint32_t, 16> sr1 = ld_past<uint32_t, 16, 32>(w32 + 25u * 64u);
                    es::simd<uint32_t, 16> sr2 = ld_past<uint32_t, 16, 32>(w32 + 26u * 64u);
                    constexpr uint32_t kM1 = 0x03030303u, kM2 = 0x0F0F0F0Fu;
                    es::simd<uint32_t, 16> scw[4] = {
                        (sr0 & kM2) | (((sr2 >> 0) & kM1) << 4),
                        (sr1 & kM2) | (((sr2 >> 2) & kM1) << 4),
                        ((sr0 >> 4) & kM2) | (((sr2 >> 4) & kM1) << 4),
                        ((sr1 >> 4) & kM2) | (((sr2 >> 6) & kM1) << 4)
                    };
                    es::simd<uint32_t, 128> hm;
                    hm.template select<64, 1>(0)  = ld_past<uint32_t, 64, 32>(w32 + 0u);
                    hm.template select<64, 1>(64) = ld_past<uint32_t, 64, 32>(w32 + 4u * 64u);
                    urange<2>([&](auto half) W2_LAMBDA {
                        if constexpr (half == 1) { if (more) d_nxt = load_d(1); }
                        es::simd<uint32_t, 128> qv;
                        qv.template select<64, 1>(0)  = ld_past<uint32_t, 64, 32>(w32 + (8u + half * 8u) * 64u);
                        qv.template select<64, 1>(64) = ld_past<uint32_t, 64, 32>(w32 + (12u + half * 8u) * 64u);
                        urange<4>([&](auto s) W2_LAMBDA {
                            constexpr int b = half * 4 + s;
                            if (turn == 0) {
                                constexpr int far = b + 4;
                                if (far < 8 || more) {
                                    urange<G>([&](auto gg) W2_LAMBDA {
                                        pf_l1<64>(aq + (far / 8) * kAct2Q8KBlock + (far % 8) * 1024 + gg * 256);
                                    });
                                }
                                turn = rows_per_wg;
                            }
                            --turn;
                            es::simd<uint32_t, 16> sw = scw[b >> 1];
                            constexpr int bsh = (b & 1) * 16;
                            es::simd<int32_t, 16> s0i = es::simd<int32_t, 16>((sw >> bsh) & 0xFFu) - 32;
                            es::simd<int32_t, 16> s1i = es::simd<int32_t, 16>((sw >> (bsh + 8)) & 0xFFu) - 32;
                            es::simd<float, 16> s0 = d * es::simd<float, 16>(s0i);
                            es::simd<float, 16> s1 = d * es::simd<float, 16>(s1i);
                            es::simd<float, 16> nb0 = s0 * (-kBias);
                            es::simd<float, 16> nb1 = s1 * (-kBias);
                            es::simd<uint32_t, 128> u = ((qv >> (s * 2)) & 0x03030303u) | (((hm >> b) & 0x01010101u) << 2);
                            es::simd<int8_t, 512> qi = u.template bit_cast_view<int8_t>() - static_cast<int8_t>(4);
                            es::simd<uint32_t, 128> bw = qi.template bit_cast_view<uint32_t>();
                            es::simd<uint32_t, 128> bw0(0u), bw1(0u);
                            bw0.template select<64, 1>(0)  = bw.template select<64, 1>(0);
                            bw1.template select<64, 1>(64) = bw.template select<64, 1>(64);
                            urange<G>([&](auto gg) W2_LAMBDA {
                                constexpr int n = b * G + static_cast<int>(gg);
                                es::simd<int8_t, 256> ao =
                                    act.template bit_cast_view<int8_t>().template select<256, 1>((n % kAring) * 256);
                                es::simd<int, 128> bits0 = dpas_s8s8_8(es::simd<int, 128>(kBiasBits), bw0, ao);
                                es::simd<int, 128> bits1 = dpas_s8s8_8(es::simd<int, 128>(kBiasBits), bw1, ao);
                                es::simd<float, 128> f0 = bits0.template bit_cast_view<float>();
                                es::simd<float, 128> f1 = bits1.template bit_cast_view<float>();
                                urange<8>([&](auto r) W2_LAMBDA {
                                    const float dr = d_cur[8 * gg + r];
                                    es::simd<float, 16> p0 = mul_add<16>(f0.template select<16, 1>(16 * r), s0, nb0);
                                    es::simd<float, 16> p1 = mul_add<16>(f1.template select<16, 1>(16 * r), s1, nb1);
                                    acc.template select<16, 1>(128 * gg + 16 * r) += (p0 + p1) * dr;
                                });
                                if (n + kAring < kSeq || more) {
                                    load_act(std::integral_constant<int, n + kAring>{});
                                }
                            });
                        });
                    });
                } else if constexpr (QT == 40) {
                    // NVFP4: 4 x 9 = 36 u32 words x 16 rows (dual-DPAS 16-elem UE4M3 scales * alpha, GRF128, 0 B spill)
                    urange<4>([&](auto blk) W2_LAMBDA {
                        constexpr size_t bw0 = static_cast<size_t>(blk) * 9u;
                        es::simd<uint32_t, 16> sc_w = ld_past<uint32_t, 16, 64>(wp + bw0 * 64u);
                        if constexpr (blk == 2) { if (more) d_nxt = load_d(1); }
                        urange<2>([&](auto h) W2_LAMBDA {
                            constexpr int b = static_cast<int>(blk) * 2 + static_cast<int>(h);
                            if (turn == 0) {
                                constexpr int far = b + 4;
                                if (far < 8 || more) {
                                    urange<G>([&](auto gg) W2_LAMBDA {
                                        pf_l1<64>(aq + (far / 8) * kAct2Q8KBlock + (far % 8) * 1024 + gg * 256);
                                    });
                                }
                                turn = rows_per_wg;
                            }
                            --turn;
                            es::simd<uint32_t, 64> q4 = ld_past<uint32_t, 64, 64>(wp + (bw0 + 1u + static_cast<size_t>(h) * 4u) * 64u);
                            es::simd<uint32_t, 32> q01 = q4.template select<32, 1>(0);
                            es::simd<uint32_t, 32> q23 = q4.template select<32, 1>(32);
                            es::simd<uint32_t, 64> n0, n1;
                            n0.template select<32, 1>(0)  = q01 & 0x0F0F0F0Fu;
                            n0.template select<32, 1>(32) = (q01 >> 4) & 0x0F0F0F0Fu;
                            n1.template select<32, 1>(0)  = q23 & 0x0F0F0F0Fu;
                            n1.template select<32, 1>(32) = (q23 >> 4) & 0x0F0F0F0Fu;
                            es::simd<uint32_t, 128> bw0_m(0u), bw1_m(0u);
                            bw0_m.template select<64, 1>(0)  = nvfp4_lut_bfn_w2<64>(n0);
                            bw1_m.template select<64, 1>(64) = nvfp4_lut_bfn_w2<64>(n1);
                            es::simd<float, 16> s0 = ue4m3_to_f32_half_w2((sc_w >> static_cast<uint32_t>(h * 16)) & 0xFFu) * alpha;
                            es::simd<float, 16> s1 = ue4m3_to_f32_half_w2((sc_w >> static_cast<uint32_t>(h * 16 + 8)) & 0xFFu) * alpha;
                            es::simd<float, 16> nb0 = s0 * (-kBias);
                            es::simd<float, 16> nb1 = s1 * (-kBias);
                            urange<G>([&](auto gg) W2_LAMBDA {
                                constexpr int n = b * G + static_cast<int>(gg);
                                es::simd<int8_t, 256> ao =
                                    act.template bit_cast_view<int8_t>().template select<256, 1>((n % kAring) * 256);
                                es::simd<int, 128> bits0 = dpas_s8s8_8(es::simd<int, 128>(kBiasBits), bw0_m, ao);
                                es::simd<int, 128> bits1 = dpas_s8s8_8(es::simd<int, 128>(kBiasBits), bw1_m, ao);
                                es::simd<float, 128> f0 = bits0.template bit_cast_view<float>();
                                es::simd<float, 128> f1 = bits1.template bit_cast_view<float>();
                                urange<8>([&](auto r) W2_LAMBDA {
                                    const float dr = d_cur[8 * gg + r];
                                    es::simd<float, 16> p0 = mul_add<16>(f0.template select<16, 1>(16 * r), s0, nb0);
                                    es::simd<float, 16> p1 = mul_add<16>(f1.template select<16, 1>(16 * r), s1, nb1);
                                    acc.template select<16, 1>(128 * gg + 16 * r) += (p0 + p1) * dr;
                                });
                                if (n + kAring < kSeq || more) {
                                    load_act(std::integral_constant<int, n + kAring>{});
                                }
                            });
                        });
                    });
                } else if constexpr (QT == 42) {
                    // Q2_0: 4 sub-tiles of (32B d[16] + 256B qs[4][16]) = 288 B
                    urange<4>([&](auto b_idx) W2_LAMBDA {
                        const uint8_t* sp = wp + static_cast<size_t>(b_idx) * 288u;
                        es::simd<float, 16> dw = fp16_to_f32<16>(ld_past<uint16_t, 16, 32>(sp));
                        es::simd<uint32_t, 64> q64 = ld_past<uint32_t, 64, 32>(sp + 32u);
                        urange<2>([&](auto h) W2_LAMBDA {
                            es::simd<uint32_t, 128> bw;
                            urange<2>([&](auto j) W2_LAMBDA {
                                es::simd<uint32_t, 16> qw = q64.template select<16, 1>((h * 2 + j) * 16);
                                urange<4>([&](auto bi) W2_LAMBDA {
                                    es::simd<uint32_t, 16> byte = (qw >> (bi * 8)) & 0xFFu;
                                    es::simd<uint32_t, 16> u = (byte & 3u) | (((byte >> 2) & 3u) << 8) |
                                                               (((byte >> 4) & 3u) << 16) | (((byte >> 6) & 3u) << 24);
                                    es::simd<int8_t, 64> qi = u.template bit_cast_view<int8_t>() - static_cast<int8_t>(1);
                                    bw.template select<16, 1>((j * 4 + bi) * 16) = qi.template bit_cast_view<uint32_t>();
                                });
                            });
                            emit_single(std::integral_constant<int, static_cast<int>(b_idx) * 2 + static_cast<int>(h)>{}, bw, dw);
                        });
                    });
                } else if constexpr (QT == 23) {
                    es::simd<uint32_t, 32> hdr = ld_past<uint32_t, 32, 64>(wp);
                    es::simd<uint32_t, 16> dh = hdr.template select<16, 1>(0);
                    es::simd<uint32_t, 16> sl = hdr.template select<16, 1>(16);
                    es::simd<float, 16> d = fp16_to_f32<16>(es::simd<uint16_t, 16>(dh & 0xFFFFu));
                    urange<8>([&](auto ib) W2_LAMBDA {
                        es::simd<uint32_t, 16> ls = ((sl >> (4 * ib)) & 0x0Fu) | (((dh >> (16 + 2 * ib)) & 3u) << 4);
                        es::simd<int32_t, 16> lsm = es::simd<int32_t, 16>(ls) - 32;
                        es::simd<uint32_t, 64> packed = ld_past<uint32_t, 64, 64>(wp + (2u + static_cast<size_t>(ib) * 4u) * 64u);
                        es::simd<uint32_t, 128> bw;
                        bw.template select<64, 1>(0)  = iq4_lut_bfn_w2<64>(packed & 0x0F0F0F0Fu);
                        bw.template select<64, 1>(64) = iq4_lut_bfn_w2<64>((packed >> 4) & 0x0F0F0F0Fu);
                        emit_single(ib, bw, d * es::simd<float, 16>(lsm));
                    });
                } else if constexpr (QT == 50) {
                    es::simd<float, 16> d = fp16_to_f32<16>(ld_past<uint16_t, 16, 32>(wp));
                    const uint8_t* w32 = wp + 32u;
                    es::simd<uint32_t, 16> sc_w = ld_past<uint32_t, 16, 32>(w32);
                    es::simd<uint32_t, 128> hm;
                    hm.template select<64, 1>(0)  = ld_past<uint32_t, 64, 32>(w32 + 1u * 64u);
                    hm.template select<64, 1>(64) = ld_past<uint32_t, 64, 32>(w32 + 5u * 64u);
                    urange<2>([&](auto half) W2_LAMBDA {
                        es::simd<uint32_t, 128> qv;
                        qv.template select<64, 1>(0)  = ld_past<uint32_t, 64, 32>(w32 + (9u + half * 8u) * 64u);
                        qv.template select<64, 1>(64) = ld_past<uint32_t, 64, 32>(w32 + (13u + half * 8u) * 64u);
                        urange<4>([&](auto s) W2_LAMBDA {
                            constexpr int sub = half * 4 + s;
                            es::simd<float, 16> db = d * (0.5f + es::simd<float, 16>((sc_w >> (4 * sub)) & 0x0Fu)) * 0.25f;
                            es::simd<uint32_t, 128> q = ((qv >> (s * 2)) & 0x03030303u) | (((hm >> sub) & 0x01010101u) << 2);
                            es::simd<uint32_t, 128> bw_u = (q << 4) + q + ((q ^ (q >> 1)) & 0x01010101u);
                            es::simd<int8_t, 512> qi = bw_u.template bit_cast_view<int8_t>() - static_cast<int8_t>(43);
                            emit_single(std::integral_constant<int, sub>{}, qi.template bit_cast_view<uint32_t>(), db);
                        });
                    });
                } else if constexpr (QT == 51) {
                    es::simd<float, 16> d = fp16_to_f32<16>(ld_past<uint16_t, 16, 32>(wp));
                    const uint8_t* w32 = wp + 32u;
                    es::simd<uint32_t, 32> sc = ld_past<uint32_t, 32, 32>(w32);
                    es::simd<uint32_t, 16> sc0 = sc.template select<16, 1>(0);
                    es::simd<uint32_t, 16> sc1 = sc.template select<16, 1>(16);
                    es::simd<uint32_t, 128> hm;
                    hm.template select<64, 1>(0)  = ld_past<uint32_t, 64, 32>(w32 + 2u * 64u);
                    hm.template select<64, 1>(64) = ld_past<uint32_t, 64, 32>(w32 + 6u * 64u);
                    urange<2>([&](auto half) W2_LAMBDA {
                        if constexpr (half == 1) { if (more) d_nxt = load_d(1); }
                        es::simd<uint32_t, 128> qv;
                        qv.template select<64, 1>(0)  = ld_past<uint32_t, 64, 32>(w32 + (10u + half * 8u) * 64u);
                        qv.template select<64, 1>(64) = ld_past<uint32_t, 64, 32>(w32 + (14u + half * 8u) * 64u);
                        urange<4>([&](auto s) W2_LAMBDA {
                            constexpr int b = half * 4 + s;
                            if (turn == 0) {
                                constexpr int far = b + 4;
                                if (far < 8 || more) {
                                    urange<G>([&](auto gg) W2_LAMBDA {
                                        pf_l1<64>(aq + (far / 8) * kAct2Q8KBlock + (far % 8) * 1024 + gg * 256);
                                    });
                                }
                                turn = rows_per_wg;
                            }
                            --turn;
                            es::simd<uint32_t, 16> scb = ((b < 4 ? sc0 : sc1) >> ((b & 3) * 8)) & 0xFFu;
                            es::simd<float, 16> s0 = d * (0.5f + es::simd<float, 16>(scb & 0x0Fu)) * 0.25f;
                            es::simd<float, 16> s1 = d * (0.5f + es::simd<float, 16>(scb >> 4)) * 0.25f;
                            es::simd<float, 16> nb0 = s0 * (-kBias);
                            es::simd<float, 16> nb1 = s1 * (-kBias);
                            es::simd<uint32_t, 128> q = ((qv >> (s * 2)) & 0x03030303u) | (((hm >> b) & 0x01010101u) << 2);
                            es::simd<uint32_t, 128> bw_u = (q << 4) + q + ((q ^ (q >> 1)) & 0x01010101u);
                            es::simd<int8_t, 512> qi = bw_u.template bit_cast_view<int8_t>() - static_cast<int8_t>(43);
                            es::simd<uint32_t, 128> bw = qi.template bit_cast_view<uint32_t>();
                            es::simd<uint32_t, 128> bw0(0u), bw1(0u);
                            bw0.template select<64, 1>(0)  = bw.template select<64, 1>(0);
                            bw1.template select<64, 1>(64) = bw.template select<64, 1>(64);
                            urange<G>([&](auto gg) W2_LAMBDA {
                                constexpr int n = b * G + static_cast<int>(gg);
                                es::simd<int8_t, 256> ao =
                                    act.template bit_cast_view<int8_t>().template select<256, 1>((n % kAring) * 256);
                                es::simd<int, 128> bits0 = dpas_s8s8_8(es::simd<int, 128>(kBiasBits), bw0, ao);
                                es::simd<int, 128> bits1 = dpas_s8s8_8(es::simd<int, 128>(kBiasBits), bw1, ao);
                                es::simd<float, 128> f0 = bits0.template bit_cast_view<float>();
                                es::simd<float, 128> f1 = bits1.template bit_cast_view<float>();
                                urange<8>([&](auto r) W2_LAMBDA {
                                    const float dr = d_cur[8 * gg + r];
                                    es::simd<float, 16> p0 = mul_add<16>(f0.template select<16, 1>(16 * r), s0, nb0);
                                    es::simd<float, 16> p1 = mul_add<16>(f1.template select<16, 1>(16 * r), s1, nb1);
                                    acc.template select<16, 1>(128 * gg + 16 * r) += (p0 + p1) * dr;
                                });
                                if (n + kAring < kSeq || more) {
                                    load_act(std::integral_constant<int, n + kAring>{});
                                }
                            });
                        });
                    });
                } else if constexpr (QT == 52) {
                    es::simd<float, 16> d = fp16_to_f32<16>(ld_past<uint16_t, 16, 32>(wp));
                    const uint8_t* w32 = wp + 32u;
                    es::simd<uint32_t, 16> sc_w = ld_past<uint32_t, 16, 32>(w32);
                    urange<4>([&](auto g) W2_LAMBDA {
                        es::simd<uint32_t, 128> qv;
                        qv.template select<64, 1>(0)  = ld_past<uint32_t, 64, 32>(w32 + (1u + g * 8u) * 64u);
                        qv.template select<64, 1>(64) = ld_past<uint32_t, 64, 32>(w32 + (5u + g * 8u) * 64u);
                        es::simd<float, 16> db0 = d * (0.5f + es::simd<float, 16>((sc_w >> (8 * g)) & 0x0Fu));
                        es::simd<float, 16> db1 = d * (0.5f + es::simd<float, 16>((sc_w >> (8 * g + 4)) & 0x0Fu));
                        es::simd<uint32_t, 128> u0 = unpack_iq3xxs_u_w2(qv & 0x0F0F0F0Fu);
                        es::simd<uint32_t, 128> u1 = unpack_iq3xxs_u_w2((qv >> 4) & 0x0F0F0F0Fu);
                        es::simd<int8_t, 512> b0 = u0.template bit_cast_view<int8_t>() - static_cast<int8_t>(31);
                        es::simd<int8_t, 512> b1 = u1.template bit_cast_view<int8_t>() - static_cast<int8_t>(31);
                        emit_single(std::integral_constant<int, 2 * g + 0>{}, b0.template bit_cast_view<uint32_t>(), db0);
                        emit_single(std::integral_constant<int, 2 * g + 1>{}, b1.template bit_cast_view<uint32_t>(), db1);
                    });
                } else { // QT == 53 (FastIQ3_S)
                    es::simd<float, 16> d = fp16_to_f32<16>(ld_past<uint16_t, 16, 32>(wp));
                    const uint8_t* w32 = wp + 32u;
                    es::simd<uint32_t, 16> sc_w = ld_past<uint32_t, 16, 32>(w32);
                    urange<4>([&](auto g) W2_LAMBDA {
                        es::simd<uint32_t, 128> qv;
                        qv.template select<64, 1>(0)  = ld_past<uint32_t, 64, 32>(w32 + (1u + g * 8u) * 64u);
                        qv.template select<64, 1>(64) = ld_past<uint32_t, 64, 32>(w32 + (5u + g * 8u) * 64u);
                        es::simd<float, 16> dl0 = d * es::simd<float, 16>(1u + 2u * ((sc_w >> (8 * g)) & 0x0Fu));
                        es::simd<float, 16> dl1 = d * es::simd<float, 16>(1u + 2u * ((sc_w >> (8 * g + 4)) & 0x0Fu));
                        es::simd<uint32_t, 128> q0 = (qv & 0x0F0F0F0Fu) << 1;
                        es::simd<uint32_t, 128> q1 = ((qv >> 4) & 0x0F0F0F0Fu) << 1;
                        es::simd<int8_t, 512> b0 = q0.template bit_cast_view<int8_t>() - static_cast<int8_t>(15);
                        es::simd<int8_t, 512> b1 = q1.template bit_cast_view<int8_t>() - static_cast<int8_t>(15);
                        emit_single(std::integral_constant<int, 2 * g + 0>{}, b0.template bit_cast_view<uint32_t>(), dl0);
                        emit_single(std::integral_constant<int, 2 * g + 1>{}, b1.template bit_cast_view<uint32_t>(), dl1);
                    });
                }

                if (more) d_cur = d_nxt;
            }

            float* y_out = Y + static_cast<size_t>(t0) * static_cast<size_t>(N);
            urange<T>([&](auto k) W2_LAMBDA {
                if (t0 + static_cast<int>(k) < M) {
                    store_rows16(y_out + static_cast<size_t>(k) * static_cast<size_t>(N),
                                 acc.template select<16, 1>(16 * k), panel * 16, N);
                }
            });
        });
}

inline bool w2_prefill_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_GLIMMER_NO_W2_PREFILL");
        return v == nullptr || v[0] == '0';
    }();
    return on;
}

} // namespace strata::glimmer::sycl_kernels::w2
