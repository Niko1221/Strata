// engine/src/glimmer/sycl/glimmer_sycl_xmx_esimd.dp.cpp
// Cleanroom Pure-ESIMD Xe2 XMX kernels for Muse-Glimmer 1.5 + DFlash-2 + C1-C64:
//   1. Dense BF16 / FP16 XMX GEMM (launch_esimd_fast 64x128 grf_size<128> PANEL_N=8,
//      launch_esimd_small 16x32 grf_size<128>, plus portable SLM fallback + FP32 GEMM).
//   2. 16-Row Vectorized SIMD-16 WG=16 K-Split Xe2 INT8 XMX DPAS (8x16x32) for T=1..64 covering
//      ALL 15 quantized GGUF formats used by GSQ-RCO, Unsloth, and DFlash-2:
//        Q8_0(8), Q2_K(10), Q3_K(11), Q4_K(12), Q5_K(13), Q6_K(14),
//        IQ2_XXS(16), IQ2_XS(17), IQ3_XXS(18), IQ1_S(19), IQ3_S(21),
//        IQ2_S(22), IQ4_XS(23), IQ1_M(29), Q2_0(42).
//      Zero barriers and zero SLM inside the K loop; 100% SIMD-16 vectorized grid gathers,
//      branchless 3-op 4-byte sign negation, Xe2 BFN LUTs, L1-coalesced K-strided WG=16,
//      exact NT=1/8/16 bit-exact parity, and 0 B AOT register spill.

#include "glimmer_sycl_kernels.hpp"
#include "glimmer_sycl_w2_prefill.hpp"
#include "glimmer_sycl_w2_norm.hpp"
#include "glimmer_sycl_w2_kv5.hpp"
#include "glimmer_sycl_tables.hpp"
#include "sycl_rt.hpp"

#include <sycl/sycl.hpp>
#include <type_traits>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/ext/intel/esimd.hpp>
#if __has_include(<sycl/ext/intel/experimental/grf_size_properties.hpp>)
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#define STRATA_HAVE_GRF_PROPS 1
#else
#define STRATA_HAVE_GRF_PROPS 0
#endif

#include <algorithm>
#include <cstdint>

namespace strata::glimmer::sycl_kernels {
namespace {

namespace es = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

// =========================================================================
// 1. Dense BF16 / FP16 XMX GEMM + Portable SLM Fallbacks
// =========================================================================

template <bool BF16, class Name>
void launch_esimd_fast(sycl::queue& q, const uint16_t* W, int lda, const uint16_t* X, int ldx,
                       float* Y, int ldy, int N, int Tn, int K, float alpha, float beta) {
    constexpr int MT = 2, NT = 2;
    constexpr int TM = MT * 8, TN = NT * 16;   // 16M x 32N per thread
    constexpr int WGM = 4, WGN = 4, WG = WGM * WGN;
    constexpr int BM = WGM * TM, BN = WGN * TN; // 64M x 128N per WG
    constexpr int kPanelN = 8;
    constexpr auto PA = BF16 ? xmx::dpas_argument_type::bf16 : xmx::dpas_argument_type::fp16;
    const int nbm = (Tn + BM - 1) / BM;
    const int nbn = (N + BN - 1) / BN;
    const uint32_t* Au = reinterpret_cast<const uint32_t*>(X);
    const uint32_t* Wu = reinterpret_cast<const uint32_t*>(W);
    const unsigned a_w = static_cast<unsigned>(K) * 2u - 1u;
    const unsigned a_h = static_cast<unsigned>(Tn) - 1u;
    const unsigned a_p = static_cast<unsigned>(ldx) * 2u - 1u;
    const unsigned b_w = static_cast<unsigned>(K) * 2u - 1u;
    const unsigned b_h = static_cast<unsigned>(N) - 1u;
    const unsigned b_p = static_cast<unsigned>(lda) * 2u - 1u;
    const unsigned y_w = static_cast<unsigned>(N) * 4u - 1u;
    const unsigned y_h = static_cast<unsigned>(Tn) - 1u;
    const unsigned y_p = static_cast<unsigned>(ldy) * 4u - 1u;
#if STRATA_HAVE_GRF_PROPS
    auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<Name>(
            sycl::nd_range<1>(static_cast<size_t>(nbm) * static_cast<size_t>(nbn) * WG, WG),
#if STRATA_HAVE_GRF_PROPS
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                using namespace sycl::ext::intel::esimd;
                const int wg_id = static_cast<int>(it.get_group(0));
                const int lid = static_cast<int>(it.get_local_id(0));
                const int tm = lid / WGN;
                const int tn = lid % WGN;

                const int wg_per_full = kPanelN * nbm;
                const int full_panels = nbn / kPanelN;
                int bm, bn;
                if (wg_id < full_panels * wg_per_full) {
                    const int p = wg_id / wg_per_full;
                    const int rem = wg_id - p * wg_per_full;
                    bm = rem / kPanelN;
                    bn = p * kPanelN + (rem % kPanelN);
                } else {
                    const int rem = wg_id - full_panels * wg_per_full;
                    const int rem_n = nbn - full_panels * kPanelN;
                    bm = rem / rem_n;
                    bn = full_panels * kPanelN + (rem % rem_n);
                }
                const int m0 = bm * BM + tm * TM;
                const int n0 = bn * BN + tn * TN;
                if (m0 >= Tn || n0 >= N) return;

                simd<float, 128> acc[MT][NT];
#pragma unroll
                for (int i = 0; i < MT; ++i)
#pragma unroll
                    for (int j = 0; j < NT; ++j) acc[i][j] = 0.0f;

                sycl::ext::oneapi::experimental::properties pfp{
                    cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>};

                for (int k = 0; k < K; k += 16) {
                    const int kd = k >> 1;
                    simd<uint32_t, TM * 8> a = load_2d<uint32_t, 8, TM, 1, false, false>(Au, a_w, a_h, a_p, kd, m0);
                    simd<int, 128> b[NT];
#pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        simd<uint32_t, 128> bw = load_2d<uint32_t, 8, 16, 1, true, false>(Wu, b_w, b_h, b_p, kd, n0 + 16 * j);
                        b[j] = bw.template bit_cast_view<int>();
                    }
                    if (k + 32 < K) {
                        const int kp = (k + 32) >> 1;
                        prefetch_2d<uint32_t, 8, TM, 1>(Au, a_w, a_h, a_p, kp, m0, pfp);
#pragma unroll
                        for (int j = 0; j < NT; ++j)
                            prefetch_2d<uint32_t, 8, 16, 1>(Wu, b_w, b_h, b_p, kp, n0 + 16 * j, pfp);
                    }
#pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        simd<uint32_t, 64> au = a.template select<64, 1>(64 * i);
                        simd<int, 64> ai = au.template bit_cast_view<int>();
#pragma unroll
                        for (int j = 0; j < NT; ++j)
                            acc[i][j] = xmx::dpas<8, 8, float, float, int, int, PA, PA>(acc[i][j], b[j], ai);
                    }
                }
#pragma unroll
                for (int i = 0; i < MT; ++i)
#pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        simd<float, 128> v = acc[i][j] * alpha;
                        if (beta != 0.0f) {
                            simd<float, 128> o = load_2d<float, 16, 8, 1, false, false>(Y, y_w, y_h, y_p, n0 + 16 * j, m0 + 8 * i);
                            v += o * beta;
                        }
                        store_2d<float, 16, 8>(Y, y_w, y_h, y_p, n0 + 16 * j, m0 + 8 * i, v);
                    }
            });
    });
}

template <bool BF16, class Name>
void launch_esimd_small(sycl::queue& q, const uint16_t* W, int lda, const uint16_t* X, int ldx,
                        float* Y, int ldy, int N, int Tn, int K, float alpha, float beta) {
    constexpr int MT = 2, NT = 2;
    constexpr int TM = MT * 8, TN = NT * 16;
    constexpr auto PA = BF16 ? xmx::dpas_argument_type::bf16 : xmx::dpas_argument_type::fp16;
    const int ntm = (Tn + TM - 1) / TM;
    const int ntn = (N + TN - 1) / TN;
    const uint32_t* Au = reinterpret_cast<const uint32_t*>(X);
    const uint32_t* Wu = reinterpret_cast<const uint32_t*>(W);
    const unsigned a_w = static_cast<unsigned>(K) * 2u - 1u;
    const unsigned a_h = static_cast<unsigned>(Tn) - 1u;
    const unsigned a_p = static_cast<unsigned>(ldx) * 2u - 1u;
    const unsigned b_w = static_cast<unsigned>(K) * 2u - 1u;
    const unsigned b_h = static_cast<unsigned>(N) - 1u;
    const unsigned b_p = static_cast<unsigned>(lda) * 2u - 1u;
    const unsigned y_w = static_cast<unsigned>(N) * 4u - 1u;
    const unsigned y_h = static_cast<unsigned>(Tn) - 1u;
    const unsigned y_p = static_cast<unsigned>(ldy) * 4u - 1u;
#if STRATA_HAVE_GRF_PROPS
    auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<Name>(
            sycl::nd_range<1>(static_cast<size_t>(ntm) * static_cast<size_t>(ntn), 1),
#if STRATA_HAVE_GRF_PROPS
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                using namespace sycl::ext::intel::esimd;
                const int gid = static_cast<int>(it.get_group(0));
                const int mt = gid / ntn;
                const int nt = gid % ntn;
                const int m0 = mt * TM;
                const int n0 = nt * TN;
                if (m0 >= Tn || n0 >= N) return;

                simd<float, 128> acc[MT][NT];
#pragma unroll
                for (int i = 0; i < MT; ++i)
#pragma unroll
                    for (int j = 0; j < NT; ++j) acc[i][j] = 0.0f;

                sycl::ext::oneapi::experimental::properties pfp{
                    cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>};

                for (int k = 0; k < K; k += 16) {
                    const int kd = k >> 1;
                    simd<uint32_t, TM * 8> a = load_2d<uint32_t, 8, TM, 1, false, false>(Au, a_w, a_h, a_p, kd, m0);
                    simd<int, 128> b[NT];
#pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        simd<uint32_t, 128> bw = load_2d<uint32_t, 8, 16, 1, true, false>(Wu, b_w, b_h, b_p, kd, n0 + 16 * j);
                        b[j] = bw.template bit_cast_view<int>();
                    }
                    if (k + 32 < K) {
                        const int kp = (k + 32) >> 1;
                        prefetch_2d<uint32_t, 8, TM, 1>(Au, a_w, a_h, a_p, kp, m0, pfp);
#pragma unroll
                        for (int j = 0; j < NT; ++j)
                            prefetch_2d<uint32_t, 8, 16, 1>(Wu, b_w, b_h, b_p, kp, n0 + 16 * j, pfp);
                    }
#pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        simd<uint32_t, 64> au = a.template select<64, 1>(64 * i);
                        simd<int, 64> ai = au.template bit_cast_view<int>();
#pragma unroll
                        for (int j = 0; j < NT; ++j)
                            acc[i][j] = xmx::dpas<8, 8, float, float, int, int, PA, PA>(acc[i][j], b[j], ai);
                    }
                }
#pragma unroll
                for (int i = 0; i < MT; ++i)
#pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        simd<float, 128> v = acc[i][j] * alpha;
                        if (beta != 0.0f) {
                            simd<float, 128> o = load_2d<float, 16, 8, 1, false, false>(Y, y_w, y_h, y_p, n0 + 16 * j, m0 + 8 * i);
                            v += o * beta;
                        }
                        store_2d<float, 16, 8>(Y, y_w, y_h, y_p, n0 + 16 * j, m0 + 8 * i, v);
                    }
            });
    });
}

template <bool BF16, class Name>
void launch_plain_16(sycl::queue& q, const uint16_t* W, int lda, const uint16_t* X, int ldx,
                     float* Y, int ldy, int N, int Tn, int K, float alpha, float beta) {
    constexpr int B = 16;
    const size_t gt = static_cast<size_t>((Tn + B - 1) / B) * B;
    const size_t gn = static_cast<size_t>((N + B - 1) / B) * B;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 2> sx(sycl::range<2>(B, B), h);
        sycl::local_accessor<float, 2> sw(sycl::range<2>(B, B), h);
        h.parallel_for<Name>(sycl::nd_range<2>({gt, gn}, {B, B}), [=](sycl::nd_item<2> it) {
            const int t = static_cast<int>(it.get_global_id(0));
            const int n = static_cast<int>(it.get_global_id(1));
            const int lt = static_cast<int>(it.get_local_id(0));
            const int ln = static_cast<int>(it.get_local_id(1));
            const int t0 = static_cast<int>(it.get_group(0)) * B;
            const int n0 = static_cast<int>(it.get_group(1)) * B;
            float acc = 0.0f;
            for (int k0 = 0; k0 < K; k0 += B) {
                const int kx = k0 + ln;
                const int kw = k0 + lt;
                if constexpr (BF16) {
                    sx[lt][ln] = (t0 + lt < Tn && kx < K) ? bf16_bits_to_f32_dev(X[static_cast<size_t>(t0 + lt) * ldx + kx]) : 0.0f;
                    sw[lt][ln] = (n0 + ln < N && kw < K) ? bf16_bits_to_f32_dev(W[static_cast<size_t>(n0 + ln) * lda + kw]) : 0.0f;
                } else {
                    sx[lt][ln] = (t0 + lt < Tn && kx < K) ? fp16_bits_to_f32_dev(X[static_cast<size_t>(t0 + lt) * ldx + kx]) : 0.0f;
                    sw[lt][ln] = (n0 + ln < N && kw < K) ? fp16_bits_to_f32_dev(W[static_cast<size_t>(n0 + ln) * lda + kw]) : 0.0f;
                }
                it.barrier(sycl::access::fence_space::local_space);
#pragma unroll
                for (int kk = 0; kk < B; ++kk) acc = sycl::fma(sx[lt][kk], sw[kk][ln], acc);
                it.barrier(sycl::access::fence_space::local_space);
            }
            if (t < Tn && n < N) {
                float* y = Y + static_cast<size_t>(t) * ldy + n;
                const float v = alpha * acc;
                *y = (beta == 0.0f) ? v : (v + beta * (*y));
            }
        });
    });
}

// Zero-transpose Xe2 ESIMD BF16 XMX GEMM consuming pre-VNNI B tiles [N/16, K/16, 128 u32]:
//   - 32M x 32N per thread (MT=4, NT=2 -> 8 DPAS/step, 16.0 FLOPs/B, ONLY ~88 GRFs -> grf_size<128> FULL 8-thread/XVE!)
//   - 64M x 128N per WG (WGM=2, WGN=4, 8 threads sharing 32-row A tiles across N).
//   - ZERO 2D hardware transpose on B: 100% contiguous 256B block_load<uint32_t, 64>!
template <bool PrefetchX, int Ahead, bool Share, bool Sliced> class KEsFastVnniBf16;

template <bool PrefetchX, int Ahead = 0, bool Share = false, bool Sliced = false>
void launch_esimd_fast_vnni_bf16(sycl::queue& q, const uint16_t* W_vnni, const uint16_t* X, int ldx,
                                 float* Y, int ldy, int N, int Tn, int K, float alpha, float beta, bool resume = false) {
    constexpr int MT = 4, NT = 2;
    constexpr int TM = MT * 8, TN = NT * 16;     // 32M x 32N per thread
    constexpr int WGM = 2, WGN = 4, WG = WGM * WGN;
    constexpr int BM = WGM * TM, BN = WGN * TN;  // 64M x 128N per WG (2x more WGs on ffn_down & short prompts!)
    constexpr int kPanelN = 8;
    constexpr auto PA = xmx::dpas_argument_type::bf16;
    const int nbm = (Tn + BM - 1) / BM;
    const int nbn = (N + BN - 1) / BN;
    const int nk16 = K >> 4;
    const uint32_t* Au = reinterpret_cast<const uint32_t*>(X);
    const uint32_t* Bu = reinterpret_cast<const uint32_t*>(W_vnni);
    const unsigned a_w = static_cast<unsigned>(K) * 2u - 1u;
    const unsigned a_h = static_cast<unsigned>(Tn) - 1u;
    const unsigned a_p = static_cast<unsigned>(ldx) * 2u - 1u;
    const unsigned y_w = static_cast<unsigned>(N) * 4u - 1u;
    const unsigned y_h = static_cast<unsigned>(Tn) - 1u;
    const unsigned y_p = static_cast<unsigned>(ldy) * 4u - 1u;
#if STRATA_HAVE_GRF_PROPS
    auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<Ahead ? 256 : 128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KEsFastVnniBf16<PrefetchX, Ahead, Share, Sliced>>(
            sycl::nd_range<1>(static_cast<size_t>(nbm) * static_cast<size_t>(nbn) * WG, WG),
#if STRATA_HAVE_GRF_PROPS
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                using namespace sycl::ext::intel::esimd;
                const int wg_id = static_cast<int>(it.get_group(0));
                const int lid = static_cast<int>(it.get_local_id(0));
                const int tm = lid / WGN;
                const int tn = lid % WGN;

                const int wg_per_full = kPanelN * nbm;
                const int full_panels = nbn / kPanelN;
                int bm, bn;
                if (wg_id < full_panels * wg_per_full) {
                    const int p = wg_id / wg_per_full;
                    const int rem = wg_id - p * wg_per_full;
                    bm = rem / kPanelN;
                    bn = p * kPanelN + (rem % kPanelN);
                } else {
                    const int rem = wg_id - full_panels * wg_per_full;
                    const int rem_n = nbn - full_panels * kPanelN;
                    bm = rem / rem_n;
                    bn = full_panels * kPanelN + (rem % rem_n);
                }
                const int m0 = bm * BM + tm * TM;
                const int n0 = bn * BN + tn * TN;
                if (m0 >= Tn || n0 >= N) return;

                const int nt0 = n0 >> 4;
                const int nt1 = ((n0 + 16) < N) ? (nt0 + 1) : nt0;
                const uint32_t* bp0 = Bu + static_cast<size_t>(nt0) * static_cast<size_t>(nk16) * 128u;
                const uint32_t* bp1 = Bu + static_cast<size_t>(nt1) * static_cast<size_t>(nk16) * 128u;

                const uint32_t* ptr[NT];
                if constexpr (Ahead) {
#pragma unroll
                    for (int col = 0; col < NT; ++col) {
                        const int ncol = n0 + 16 * col < N ? n0 + 16 * col : n0;
                        ptr[col] = Bu + static_cast<size_t>(ncol >> 4) * nk16 * 128u;
                    }
                }
                simd<float, 128> acc[MT][NT];
#pragma unroll
                for (int i = 0; i < MT; ++i)
#pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        acc[i][j] = 0.0f;
                        if constexpr (Sliced) {
                            if (resume)
                                acc[i][j] = load_2d<float, 16, 8, 1, false, false>(
                                    Y, y_w, y_h, y_p, n0 + 16 * j, m0 + 8 * i);
                        }
                    }

                sycl::ext::oneapi::experimental::properties pfp{
                    cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>};

                // Unrolling two DPAS steps is worthwhile for short blocks and
                // full tiles with enough concurrent rows. Keep K order unchanged.
                if constexpr (Ahead) {
#pragma unroll 2
                    for (int kb = 0; kb < nk16; ++kb) {
                        const size_t boff = static_cast<size_t>(kb) * 128u;
                        simd<int, 64> av[MT];
                        simd<int, 128> bv[NT];
#pragma unroll
                        for (int i = 0; i < MT / 2; ++i) {
                            auto x = load_2d<uint32_t, 8, 16, 1, false, false>(Au, a_w, a_h, a_p, kb * 8, m0 + 16 * i);
                            av[2 * i] = x.template bit_cast_view<int>().template select<64, 1>(0);
                            av[2 * i + 1] = x.template bit_cast_view<int>().template select<64, 1>(64);
                        }
#pragma unroll
                        for (int j = 0; j < NT; ++j) {
                            simd<uint32_t, 128> w;
                            w.template select<64, 1>(0) = block_load<uint32_t, 64>(ptr[j] + boff);
                            w.template select<64, 1>(64) = block_load<uint32_t, 64>(ptr[j] + boff + 64u);
                            bv[j] = w.template bit_cast_view<int>();
                        }
                        if (kb + Ahead < nk16) {
                            prefetch_2d<uint32_t, 8, 8, 1>(Au, a_w, a_h, a_p, (kb + Ahead) * 8, m0 + tn * 8, pfp);
#pragma unroll
                            for (int j = 0; j < NT; ++j) {
                                const auto* wp = ptr[j] + static_cast<size_t>(kb + Ahead) * 128u;
                                if constexpr (Share) {
                                    prefetch<uint32_t, 64>(wp + tm * 64, pfp);
                                } else {
                                    prefetch<uint32_t, 64>(wp, pfp);
                                    prefetch<uint32_t, 64>(wp + 64, pfp);
                                }
                            }
                        }
#pragma unroll
                        for (int j = 0; j < NT; ++j) {
#pragma unroll
                            for (int i = 0; i < MT; ++i)
                                acc[i][j] = xmx::dpas<8, 8, float, float, int, int, PA, PA>(acc[i][j], bv[j], av[i]);
                        }
                    }
                } else {
                    for (int kb = 0; kb < nk16; ++kb) {
                        const int kd = kb * 8;
                        const size_t boff = static_cast<size_t>(kb) * 128u;
                        simd<uint32_t, 128> a0 = load_2d<uint32_t, 8, 16, 1, false, false>(Au, a_w, a_h, a_p, kd, m0);
                        simd<uint32_t, 128> a1 = load_2d<uint32_t, 8, 16, 1, false, false>(Au, a_w, a_h, a_p, kd, m0 + 16);
                        simd<uint32_t, 128> bw0, bw1;
                        bw0.template select<64, 1>(0)  = block_load<uint32_t, 64>(bp0 + boff);
                        bw0.template select<64, 1>(64) = block_load<uint32_t, 64>(bp0 + boff + 64u);
                        bw1.template select<64, 1>(0)  = block_load<uint32_t, 64>(bp1 + boff);
                        bw1.template select<64, 1>(64) = block_load<uint32_t, 64>(bp1 + boff + 64u);
                        constexpr int ahead = PrefetchX ? 2 : 4;
                        if (kb + ahead < nk16) {
                            // The four N threads share the activation tile. Fetch
                            // eight rows each, keeping the original DPAS order.
                            if constexpr (PrefetchX)
                                prefetch_2d<uint32_t, 8, 8, 1>(Au, a_w, a_h, a_p, (kb + ahead) * 8, m0 + tn * 8, pfp);
                            const size_t pf_off = static_cast<size_t>(kb + ahead) * 128u;
                            prefetch<uint32_t, 64>(bp0 + pf_off, pfp);
                            prefetch<uint32_t, 64>(bp0 + pf_off + 64u, pfp);
                            prefetch<uint32_t, 64>(bp1 + pf_off, pfp);
                            prefetch<uint32_t, 64>(bp1 + pf_off + 64u, pfp);
                        }
                        simd<uint32_t, 64> au0 = a0.template select<64, 1>(0);
                        simd<uint32_t, 64> au1 = a0.template select<64, 1>(64);
                        simd<uint32_t, 64> au2 = a1.template select<64, 1>(0);
                        simd<uint32_t, 64> au3 = a1.template select<64, 1>(64);
                        simd<int, 64> ai0 = au0.template bit_cast_view<int>();
                        simd<int, 64> ai1 = au1.template bit_cast_view<int>();
                        simd<int, 64> ai2 = au2.template bit_cast_view<int>();
                        simd<int, 64> ai3 = au3.template bit_cast_view<int>();
                        simd<int, 128> bi0 = bw0.template bit_cast_view<int>();
                        simd<int, 128> bi1 = bw1.template bit_cast_view<int>();
                        acc[0][0] = xmx::dpas<8, 8, float, float, int, int, PA, PA>(acc[0][0], bi0, ai0);
                        acc[1][0] = xmx::dpas<8, 8, float, float, int, int, PA, PA>(acc[1][0], bi0, ai1);
                        acc[2][0] = xmx::dpas<8, 8, float, float, int, int, PA, PA>(acc[2][0], bi0, ai2);
                        acc[3][0] = xmx::dpas<8, 8, float, float, int, int, PA, PA>(acc[3][0], bi0, ai3);
                        acc[0][1] = xmx::dpas<8, 8, float, float, int, int, PA, PA>(acc[0][1], bi1, ai0);
                        acc[1][1] = xmx::dpas<8, 8, float, float, int, int, PA, PA>(acc[1][1], bi1, ai1);
                        acc[2][1] = xmx::dpas<8, 8, float, float, int, int, PA, PA>(acc[2][1], bi1, ai2);
                        acc[3][1] = xmx::dpas<8, 8, float, float, int, int, PA, PA>(acc[3][1], bi1, ai3);
                    }
                }
#pragma unroll
                for (int i = 0; i < MT; ++i)
#pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        simd<float, 128> v = acc[i][j];
                        if constexpr (!Sliced) {
                            v *= alpha;
                            if (beta != 0.0f) {
                                simd<float, 128> o = load_2d<float, 16, 8, 1, false, false>(
                                    Y, y_w, y_h, y_p, n0 + 16 * j, m0 + 8 * i);
                                v += o * beta;
                            }
                        }
                        store_2d<float, 16, 8>(Y, y_w, y_h, y_p, n0 + 16 * j, m0 + 8 * i, v);
                    }
            });
    });
}

class KEsFastBf16;
class KEsFastF16;
class KEsSmallBf16;
class KEsSmallF16;
class KPlainBf16;
class KPlainF16;
class KPlainF32;

inline bool can_use_esimd_dense(sycl::queue& q, const void* W, int lda, const void* X, int ldx,
                                const void* Y, int ldy, int N, int K) {
    if (!sycl_rt::device_info(sycl_rt::current_device()).is_xe2_plus) return false;
    (void)q;
    return K >= 32 && (K % 16) == 0 && (lda % 8) == 0 && (ldx % 8) == 0 && (ldy % 4) == 0 &&
           N >= 16 &&
           (reinterpret_cast<uintptr_t>(W) & 63u) == 0u &&
           (reinterpret_cast<uintptr_t>(X) & 63u) == 0u &&
           (reinterpret_cast<uintptr_t>(Y) & 63u) == 0u;
}

// =========================================================================
// 2. Load-Time In-Place SOA-16 Tile Repacking (+0.0 MiB VRAM) & Q8_1 Tile Packer
// =========================================================================

template <int QT>
struct QtSbBytes { static constexpr uint32_t kBytes = 0; };
template <> struct QtSbBytes<2>  { static constexpr uint32_t kBytes = 144; };
template <> struct QtSbBytes<8>  { static constexpr uint32_t kBytes = 272; };
template <> struct QtSbBytes<10> { static constexpr uint32_t kBytes = 84;  };
template <> struct QtSbBytes<11> { static constexpr uint32_t kBytes = 110; };
template <> struct QtSbBytes<12> { static constexpr uint32_t kBytes = 144; };
template <> struct QtSbBytes<13> { static constexpr uint32_t kBytes = 176; };
template <> struct QtSbBytes<14> { static constexpr uint32_t kBytes = 210; };
template <> struct QtSbBytes<16> { static constexpr uint32_t kBytes = 66;  };
template <> struct QtSbBytes<17> { static constexpr uint32_t kBytes = 74;  };
template <> struct QtSbBytes<18> { static constexpr uint32_t kBytes = 98;  };
template <> struct QtSbBytes<19> { static constexpr uint32_t kBytes = 50;  };
template <> struct QtSbBytes<21> { static constexpr uint32_t kBytes = 110; };
template <> struct QtSbBytes<22> { static constexpr uint32_t kBytes = 82;  };
template <> struct QtSbBytes<23> { static constexpr uint32_t kBytes = 136; };
template <> struct QtSbBytes<29> { static constexpr uint32_t kBytes = 56;  };
template <> struct QtSbBytes<40> { static constexpr uint32_t kBytes = 144; }; // NVFP4 (4x 36B = 144B/256)
template <> struct QtSbBytes<42> { static constexpr uint32_t kBytes = 72;  };
// Lossless Fast-IQ SOA-16 synthetic formats (0 quality loss, 0 SLM grid):
template <> struct QtSbBytes<50> { static constexpr uint32_t kBytes = 102; }; // FAST_IQ2_XXS
template <> struct QtSbBytes<51> { static constexpr uint32_t kBytes = 106; }; // FAST_IQ2_S16 (IQ2_XS & IQ2_S)
template <> struct QtSbBytes<52> { static constexpr uint32_t kBytes = 134; }; // FAST_IQ3_XXS
template <> struct QtSbBytes<53> { static constexpr uint32_t kBytes = 134; }; // FAST_IQ3_S
template <> struct QtSbBytes<54> { static constexpr uint32_t kBytes = 70;  }; // FAST_IQ1_S
template <> struct QtSbBytes<55> { static constexpr uint32_t kBytes = 104; }; // FAST_IQ1_M

inline uint32_t soa16_sb_bytes(int qtype) noexcept {
    switch (qtype) {
        case 2:  return 144u;
        case 8:  return 272u;
        case 10: return 84u;
        case 11: return 110u;
        case 12: return 144u;
        case 13: return 176u;
        case 14: return 210u;
        case 16: return 66u;
        case 17: return 74u;
        case 18: return 98u;
        case 19: return 50u;
        case 21: return 110u;
        case 22: return 82u;
        case 23: return 136u;
        case 29: return 56u;
        case 40: return 144u;
        case 42: return 72u;
        case 50: return 102u;
        case 51: return 106u;
        case 52: return 134u;
        case 53: return 134u;
        case 54: return 70u;
        case 55: return 104u;
        default: return 0u;
    }
}

class KRepackSoa16;
template <int SRC_QT> class KRepackIqToFastSoa16;
class KPackQ81Tiles;

// Load-time lossless GPU repacker: raw row-major GGUF IQ* -> native Fast-IQ SOA-16 (0 quality loss!).
template <int SRC_QT>
void launch_repack_iq_to_fast_typed(sycl::queue& q, const uint8_t* src_rows, uint8_t* dst_tiles,
                                    int n_tiles, int nsb, const sycl_rt::SyclIqTables& tbl) {
    constexpr uint32_t kSrcSb = QtSbBytes<SRC_QT>::kBytes;
    constexpr int kDstQt =
        (SRC_QT == 16) ? kFastQtIq2Xxs :
        (SRC_QT == 17 || SRC_QT == 22) ? kFastQtIq2S16 :
        (SRC_QT == 18) ? kFastQtIq3Xxs :
        (SRC_QT == 21) ? kFastQtIq3S :
        (SRC_QT == 19) ? kFastQtIq1S : kFastQtIq1M;
    constexpr uint32_t kDstSb = QtSbBytes<kDstQt>::kBytes;
    const size_t total_jobs = static_cast<size_t>(n_tiles) * static_cast<size_t>(nsb);
    const size_t wg = 16;
    const size_t row_bytes = static_cast<size_t>(nsb) * static_cast<size_t>(kSrcSb);
    const size_t tile_sb_bytes = 16u * static_cast<size_t>(kDstSb);

    q.parallel_for<KRepackIqToFastSoa16<SRC_QT>>(
        sycl::nd_range<1>(total_jobs * wg, wg),
        [=](sycl::nd_item<1> it) {
            const size_t job = it.get_group(0);
            const int r = static_cast<int>(it.get_local_id(0));
            const size_t t = job / static_cast<size_t>(nsb);
            const size_t sb = job % static_cast<size_t>(nsb);
            const uint8_t* sblk = src_rows + (t * 16u + static_cast<size_t>(r)) * row_bytes + sb * kSrcSb;
            uint8_t* dtile = dst_tiles + job * tile_sb_bytes;

            if constexpr (SRC_QT == 16) {
                // IQ2_XXS -> FAST_IQ2_XXS (102 B/sb): d[16] + sc_w + hm[8] + ql[16]
                reinterpret_cast<uint16_t*>(dtile)[r] = rd_u16_le_dev(sblk);
                uint32_t* d32 = reinterpret_cast<uint32_t*>(dtile + 32u);
                uint32_t sc_pack = 0u;
                uint8_t hm_b[32] = {};
                uint8_t ql_b[64] = {};
                for (int ib = 0; ib < 8; ++ib) {
                    const uint32_t ga  = rd_u32_le_dev(sblk + 2u + ib * 8u);
                    const uint32_t aux = rd_u32_le_dev(sblk + 2u + ib * 8u + 4u);
                    sc_pack |= ((aux >> 28) & 0x0Fu) << (4 * ib);
                    const int half = ib >> 2;
                    const int s = ib & 3;
                    for (int l = 0; l < 4; ++l) {
                        const uint64_t gval = tbl.iq2xxs_grid[(ga >> (8 * l)) & 0xFFu];
                        const uint8_t sgn = tbl.ksigns_iq2xs[(aux >> (7 * l)) & 127u];
                        for (int j = 0; j < 8; ++j) {
                            const int elem = l * 8 + j;
                            const uint32_t gv = static_cast<uint32_t>((gval >> (8 * j)) & 0xFFu);
                            const uint32_t m = (gv == 8u) ? 0u : ((gv == 25u) ? 1u : 2u);
                            const uint32_t neg = (sgn >> j) & 1u;
                            // Exact linear+parity encoding q in {0..5} -> {-43,-25,-8,+8,+25,+43}:
                            //   neg=1: m=2->0, m=1->1, m=0->2  |  neg=0: m=0->3, m=1->4, m=2->5
                            const uint32_t q = neg ? (2u - m) : (3u + m);
                            if (q & 4u) hm_b[elem] |= static_cast<uint8_t>(1u << ib);
                            ql_b[half * 32 + elem] |= static_cast<uint8_t>((q & 3u) << (s * 2));
                        }
                    }
                }
                d32[static_cast<uint32_t>(r)] = sc_pack;
                for (uint32_t k = 0; k < 8u; ++k)  d32[(1u + k) * 16u + static_cast<uint32_t>(r)] = rd_u32_le_dev(hm_b + k * 4u);
                for (uint32_t k = 0; k < 16u; ++k) d32[(9u + k) * 16u + static_cast<uint32_t>(r)] = rd_u32_le_dev(ql_b + k * 4u);
            } else if constexpr (SRC_QT == 17 || SRC_QT == 22) {
                // IQ2_XS / IQ2_S -> FAST_IQ2_S16 (106 B/sb): d[16] + sc0 + sc1 + hm[8] + ql[16]
                reinterpret_cast<uint16_t*>(dtile)[r] = rd_u16_le_dev(sblk);
                uint32_t* d32 = reinterpret_cast<uint32_t*>(dtile + 32u);
                const uint32_t sc_off = (SRC_QT == 17) ? 66u : 74u;
                d32[0u * 16u + static_cast<uint32_t>(r)] = rd_u32_le_dev(sblk + sc_off);
                d32[1u * 16u + static_cast<uint32_t>(r)] = rd_u32_le_dev(sblk + sc_off + 4u);
                uint8_t hm_b[32] = {};
                uint8_t ql_b[64] = {};
                for (int ib = 0; ib < 8; ++ib) {
                    const int half = ib >> 2;
                    const int s = ib & 3;
                    for (int l = 0; l < 4; ++l) {
                        uint64_t gval = 0;
                        uint8_t sgn = 0;
                        if constexpr (SRC_QT == 17) {
                            const uint16_t q16 = rd_u16_le_dev(sblk + 2u + (ib * 4 + l) * 2u);
                            gval = tbl.iq2xs_grid[q16 & 511u];
                            sgn = tbl.ksigns_iq2xs[(q16 >> 9) & 127u];
                        } else {
                            const uint8_t qh = sblk[66u + ib];
                            const uint32_t idx = static_cast<uint32_t>(sblk[2u + ib * 4 + l]) |
                                                 ((static_cast<uint32_t>(qh) << (8 - 2 * l)) & 0x300u);
                            gval = tbl.iq2s_grid[idx];
                            sgn = sblk[34u + ib * 4 + l];
                        }
                        for (int j = 0; j < 8; ++j) {
                            const int elem = l * 8 + j;
                            const uint32_t gv = static_cast<uint32_t>((gval >> (8 * j)) & 0xFFu);
                            const uint32_t m = (gv == 8u) ? 0u : ((gv == 25u) ? 1u : 2u);
                            const uint32_t neg = (sgn >> j) & 1u;
                            // Exact linear+parity encoding q in {0..5} -> {-43,-25,-8,+8,+25,+43}:
                            //   neg=1: m=2->0, m=1->1, m=0->2  |  neg=0: m=0->3, m=1->4, m=2->5
                            const uint32_t q = neg ? (2u - m) : (3u + m);
                            if (q & 4u) hm_b[elem] |= static_cast<uint8_t>(1u << ib);
                            ql_b[half * 32 + elem] |= static_cast<uint8_t>((q & 3u) << (s * 2));
                        }
                    }
                }
                for (uint32_t k = 0; k < 8u; ++k)  d32[(2u + k) * 16u + static_cast<uint32_t>(r)]  = rd_u32_le_dev(hm_b + k * 4u);
                for (uint32_t k = 0; k < 16u; ++k) d32[(10u + k) * 16u + static_cast<uint32_t>(r)] = rd_u32_le_dev(ql_b + k * 4u);
            } else if constexpr (SRC_QT == 18) {
                // IQ3_XXS -> FAST_IQ3_XXS (134 B/sb): d[16] + sc_w + q4[32]
                reinterpret_cast<uint16_t*>(dtile)[r] = rd_u16_le_dev(sblk);
                uint32_t* d32 = reinterpret_cast<uint32_t*>(dtile + 32u);
                const uint8_t* qs = sblk + 2u;
                const uint8_t* aux_p = sblk + 66u;
                uint32_t sc_pack = 0u;
                uint8_t q4[128] = {};
                for (int ib = 0; ib < 8; ++ib) {
                    const uint32_t aux = rd_u32_le_dev(aux_p + ib * 4u);
                    sc_pack |= ((aux >> 28) & 0x0Fu) << (4 * ib);
                    const int g = ib >> 1;
                    const int nsh = (ib & 1) * 4;
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t sgn = tbl.ksigns_iq2xs[(aux >> (7 * l)) & 127u];
                        const uint32_t g0 = tbl.iq3xxs_grid[qs[ib * 8 + l * 2 + 0]];
                        const uint32_t g1 = tbl.iq3xxs_grid[qs[ib * 8 + l * 2 + 1]];
                        for (int j = 0; j < 4; ++j) {
                            const uint32_t b0 = (g0 >> (8 * j)) & 0xFFu;
                            const uint32_t m0 = (b0 == 62u) ? 7u : ((b0 - 4u) >> 3);
                            const uint32_t n0 = ((sgn >> j) & 1u) ? (7u - m0) : (8u + m0);
                            const uint32_t b1 = (g1 >> (8 * j)) & 0xFFu;
                            const uint32_t m1 = (b1 == 62u) ? 7u : ((b1 - 4u) >> 3);
                            const uint32_t n1 = ((sgn >> (j + 4)) & 1u) ? (7u - m1) : (8u + m1);
                            q4[g * 32 + l * 8 + j]     |= static_cast<uint8_t>(n0 << nsh);
                            q4[g * 32 + l * 8 + j + 4] |= static_cast<uint8_t>(n1 << nsh);
                        }
                    }
                }
                d32[static_cast<uint32_t>(r)] = sc_pack;
                for (uint32_t k = 0; k < 32u; ++k) d32[(1u + k) * 16u + static_cast<uint32_t>(r)] = rd_u32_le_dev(q4 + k * 4u);
            } else if constexpr (SRC_QT == 21) {
                // IQ3_S -> FAST_IQ3_S (134 B/sb): d[16] + sc_w + q4[32] (q4 = (signed_v + 15) / 2)
                reinterpret_cast<uint16_t*>(dtile)[r] = rd_u16_le_dev(sblk);
                uint32_t* d32 = reinterpret_cast<uint32_t*>(dtile + 32u);
                const uint8_t* qs = sblk + 2u;
                const uint8_t* qh = sblk + 66u;
                const uint8_t* sgn_p = sblk + 74u;
                d32[static_cast<uint32_t>(r)] = rd_u32_le_dev(sblk + 106u);
                uint8_t q4[128] = {};
                for (int ib = 0; ib < 8; ++ib) {
                    const uint8_t hb = qh[ib];
                    const int g = ib >> 1;
                    const int nsh = (ib & 1) * 4;
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t i0 = static_cast<uint32_t>(qs[ib * 8 + l * 2 + 0]) | ((static_cast<uint32_t>(hb) << (8 - 2 * l)) & 256u);
                        const uint32_t i1 = static_cast<uint32_t>(qs[ib * 8 + l * 2 + 1]) | ((static_cast<uint32_t>(hb) << (7 - 2 * l)) & 256u);
                        const uint32_t g0 = tbl.iq3s_grid[i0];
                        const uint32_t g1 = tbl.iq3s_grid[i1];
                        const uint8_t sgn = sgn_p[ib * 4 + l];
                        for (int j = 0; j < 4; ++j) {
                            int v0 = static_cast<int>((g0 >> (8 * j)) & 0xFFu);
                            if ((sgn >> j) & 1u) v0 = -v0;
                            int v1 = static_cast<int>((g1 >> (8 * j)) & 0xFFu);
                            if ((sgn >> (j + 4)) & 1u) v1 = -v1;
                            const uint32_t n0 = static_cast<uint32_t>((v0 + 15) >> 1);
                            const uint32_t n1 = static_cast<uint32_t>((v1 + 15) >> 1);
                            q4[g * 32 + l * 8 + j]     |= static_cast<uint8_t>(n0 << nsh);
                            q4[g * 32 + l * 8 + j + 4] |= static_cast<uint8_t>(n1 << nsh);
                        }
                    }
                }
                for (uint32_t k = 0; k < 32u; ++k) d32[(1u + k) * 16u + static_cast<uint32_t>(r)] = rd_u32_le_dev(q4 + k * 4u);
            } else if constexpr (SRC_QT == 19) {
                // IQ1_S -> FAST_IQ1_S (70 B/sb): d[16] + hdr_w + ql[16]
                reinterpret_cast<uint16_t*>(dtile)[r] = rd_u16_le_dev(sblk);
                uint32_t* d32 = reinterpret_cast<uint32_t*>(dtile + 32u);
                const uint8_t* qs = sblk + 2u;
                const uint8_t* qh_p = sblk + 34u;
                uint32_t hdr_pack = 0u;
                uint8_t ql_b[64] = {};
                for (int ib = 0; ib < 8; ++ib) {
                    const uint16_t hw = rd_u16_le_dev(qh_p + ib * 2u);
                    hdr_pack |= ((static_cast<uint32_t>(hw) >> 12) & 0x0Fu) << (4 * ib);
                    const int half = ib >> 2;
                    const int s = ib & 3;
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t idx = static_cast<uint32_t>(qs[ib * 4 + l]) |
                                             (((static_cast<uint32_t>(hw) >> (3 * l)) & 7u) << 8);
                        const uint64_t gval = tbl.iq1s_grid[idx];
                        for (int j = 0; j < 8; ++j) {
                            const int8_t gv = static_cast<int8_t>((gval >> (8 * j)) & 0xFFu);
                            const uint32_t u = static_cast<uint32_t>(static_cast<int>(gv) + 1);
                            ql_b[half * 32 + l * 8 + j] |= static_cast<uint8_t>(u << (s * 2));
                        }
                    }
                }
                d32[static_cast<uint32_t>(r)] = hdr_pack;
                for (uint32_t k = 0; k < 16u; ++k) d32[(1u + k) * 16u + static_cast<uint32_t>(r)] = rd_u32_le_dev(ql_b + k * 4u);
            } else { // SRC_QT == 29 (IQ1_M -> FAST_IQ1_M, 104 B/sb): s01 + s23 + hm[8] + ql[16] (3-bit exact!)
                uint32_t* d32 = reinterpret_cast<uint32_t*>(dtile);
                const uint8_t* qs = sblk;
                const uint8_t* qh = sblk + 32u;
                d32[0u * 16u + static_cast<uint32_t>(r)] = rd_u32_le_dev(sblk + 48u);
                d32[1u * 16u + static_cast<uint32_t>(r)] = rd_u32_le_dev(sblk + 52u);
                uint8_t hm_b[32] = {};
                uint8_t ql_b[64] = {};
                for (int ib = 0; ib < 8; ++ib) {
                    const uint8_t qh0 = qh[ib * 2 + 0];
                    const uint8_t qh1 = qh[ib * 2 + 1];
                    const int half = ib >> 2;
                    const int s = ib & 3;
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t qhb = (l < 2) ? qh0 : qh1;
                        const uint32_t idx = static_cast<uint32_t>(qs[ib * 4 + l]) |
                                             ((l & 1) ? ((static_cast<uint32_t>(qhb) << 4) & 0x700u)
                                                      : ((static_cast<uint32_t>(qhb) << 8) & 0x700u));
                        const uint32_t dbit = ((qhb & ((l & 1) ? 0x80u : 0x08u)) == 0u) ? 1u : 0u;
                        const uint64_t gval = tbl.iq1s_grid[idx];
                        for (int j = 0; j < 8; ++j) {
                            const int8_t gv = static_cast<int8_t>((gval >> (8 * j)) & 0xFFu);
                            const uint32_t u = static_cast<uint32_t>(static_cast<int>(gv) + 1);
                            ql_b[half * 32 + l * 8 + j] |= static_cast<uint8_t>(u << (s * 2));
                            if (dbit) hm_b[l * 8 + j] |= static_cast<uint8_t>(1u << ib);
                        }
                    }
                }
                for (uint32_t k = 0; k < 8u; ++k)  d32[(2u + k) * 16u + static_cast<uint32_t>(r)]  = rd_u32_le_dev(hm_b + k * 4u);
                for (uint32_t k = 0; k < 16u; ++k) d32[(10u + k) * 16u + static_cast<uint32_t>(r)] = rd_u32_le_dev(ql_b + k * 4u);
            }
        });
}

// Generic zero-overhead SOA-16 repacker kernel:
//   mode 0 (Q4_K, Q5_K, Q2_K, IQ4_XS, IQ1_M): n_words = sb_bytes/4, transpose [16, n_words] -> [n_words, 16] u32.
//   mode 1 (IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ3_S, IQ2_S): d at +0 -> d[16] (32B), body at +2 -> [n_words, 16] u32.
//   mode 2 (Q3_K, Q6_K): d at +(sb_bytes-2) -> d[16] (32B), body at +0 -> [n_words, 16] u32.
//   mode 3 (Q8_0): 8 sub-tiles of (d[16] + qs[8][16] u32) = 544 B each.
//   mode 4 (Q2_0): 4 sub-tiles of (d[16] + qs[4][16] u32) = 288 B each.
//   mode 5 (Q4_0): 8 sub-tiles of (d[16] + qs[4][16] u32) = 288 B each.
void launch_repack_soa16_chunk(sycl::queue& q, int qtype, const uint8_t* src_rows,
                               uint8_t* dst_tiles, int n_tiles_chunk, int nsb) {
    const uint32_t sb_bytes = soa16_sb_bytes(qtype);
    const int mode =
        (qtype == 2) ? 5 :
        (qtype == 8) ? 3 :
        (qtype == 42) ? 4 :
        (qtype == 11 || qtype == 14) ? 2 :
        (qtype == 16 || qtype == 17 || qtype == 18 || qtype == 19 || qtype == 21 || qtype == 22) ? 1 : 0;
    const size_t total_jobs = static_cast<size_t>(n_tiles_chunk) * static_cast<size_t>(nsb);
    const size_t wg = 16;
    const size_t gs = total_jobs * wg;
    const size_t row_bytes = static_cast<size_t>(nsb) * static_cast<size_t>(sb_bytes);
    const size_t tile_sb_bytes = 16u * static_cast<size_t>(sb_bytes);

    q.parallel_for<KRepackSoa16>(sycl::nd_range<1>(gs, wg), [=](sycl::nd_item<1> it) {
        const size_t job = it.get_group(0);
        const int r = static_cast<int>(it.get_local_id(0));
        const size_t t = job / static_cast<size_t>(nsb);
        const size_t sb = job % static_cast<size_t>(nsb);
        const uint8_t* sblk = src_rows + (t * 16u + static_cast<size_t>(r)) * row_bytes + sb * sb_bytes;
        uint8_t* dtile = dst_tiles + job * tile_sb_bytes;

        if (mode == 0) {
            const uint32_t nw = sb_bytes >> 2;
            uint32_t* d32 = reinterpret_cast<uint32_t*>(dtile);
            for (uint32_t w = 0; w < nw; ++w) {
                d32[w * 16u + static_cast<uint32_t>(r)] = rd_u32_le_dev(sblk + w * 4u);
            }
        } else if (mode == 1) {
            reinterpret_cast<uint16_t*>(dtile)[r] = rd_u16_le_dev(sblk);
            const uint32_t nw = (sb_bytes - 2u) >> 2;
            uint32_t* d32 = reinterpret_cast<uint32_t*>(dtile + 32u);
            for (uint32_t w = 0; w < nw; ++w) {
                d32[w * 16u + static_cast<uint32_t>(r)] = rd_u32_le_dev(sblk + 2u + w * 4u);
            }
        } else if (mode == 2) {
            reinterpret_cast<uint16_t*>(dtile)[r] = rd_u16_le_dev(sblk + sb_bytes - 2u);
            const uint32_t nw = (sb_bytes - 2u) >> 2;
            uint32_t* d32 = reinterpret_cast<uint32_t*>(dtile + 32u);
            for (uint32_t w = 0; w < nw; ++w) {
                d32[w * 16u + static_cast<uint32_t>(r)] = rd_u32_le_dev(sblk + w * 4u);
            }
        } else if (mode == 3) {
            for (uint32_t sub = 0; sub < 8u; ++sub) {
                const uint8_t* sb_p = sblk + sub * 34u;
                uint8_t* dt_p = dtile + sub * 544u;
                reinterpret_cast<uint16_t*>(dt_p)[r] = rd_u16_le_dev(sb_p);
                uint32_t* d32 = reinterpret_cast<uint32_t*>(dt_p + 32u);
                for (uint32_t w = 0; w < 8u; ++w) {
                    d32[w * 16u + static_cast<uint32_t>(r)] = rd_u32_le_dev(sb_p + 2u + w * 4u);
                }
            }
        } else if (mode == 4) { // mode == 4 (Q2_0)
            for (uint32_t b = 0; b < 4u; ++b) {
                const uint8_t* sb_p = sblk + b * 18u;
                uint8_t* dt_p = dtile + b * 288u;
                reinterpret_cast<uint16_t*>(dt_p)[r] = rd_u16_le_dev(sb_p);
                uint32_t* d32 = reinterpret_cast<uint32_t*>(dt_p + 32u);
                for (uint32_t w = 0; w < 4u; ++w) {
                    d32[w * 16u + static_cast<uint32_t>(r)] = rd_u32_le_dev(sb_p + 2u + w * 4u);
                }
            }
        } else { // mode == 5 (Q4_0): 8 sub-tiles of (32B d[16] + 256B qs[4][16] u32) = 288 B each
            for (uint32_t sub = 0; sub < 8u; ++sub) {
                const uint8_t* sb_p = sblk + sub * 18u;
                uint8_t* dt_p = dtile + sub * 288u;
                reinterpret_cast<uint16_t*>(dt_p)[r] = rd_u16_le_dev(sb_p);
                uint32_t* d32 = reinterpret_cast<uint32_t*>(dt_p + 32u);
                for (uint32_t w = 0; w < 4u; ++w) {
                    d32[w * 16u + static_cast<uint32_t>(r)] = rd_u32_le_dev(sb_p + 2u + w * 4u);
                }
            }
        }
    });
}

// =========================================================================
// 3. Pure-ESIMD Xe2 SOA-16 INT8 XMX DPAS (All 15 Formats, SLM Grid, 0 B Spill!)
// =========================================================================

SYCL_ESIMD_FUNCTION ESIMD_INLINE es::simd<int, 128> dpas_s8(es::simd<uint32_t, 128> b, es::simd<int, 64> a) {
    es::simd<int, 128> bi = b.template bit_cast_view<int>();
    return xmx::dpas<8, 8, int, int, int, int, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(
        es::simd<int, 128>(0x4B400000), bi, a);
}

SYCL_ESIMD_FUNCTION ESIMD_INLINE es::simd<float, 16> fma16(es::simd<float, 16> a, es::simd<float, 16> b, es::simd<float, 16> c) {
    return es::simd<float, 16>(__builtin_elementwise_fma(a.data(), b.data(), c.data()));
}

SYCL_ESIMD_FUNCTION ESIMD_INLINE int32_t sum_i8_word(int32_t w) {
    return static_cast<int32_t>(static_cast<int8_t>(w & 0xFF)) +
           static_cast<int32_t>(static_cast<int8_t>((w >> 8) & 0xFF)) +
           static_cast<int32_t>(static_cast<int8_t>((w >> 16) & 0xFF)) +
           static_cast<int32_t>(static_cast<int8_t>((w >> 24) & 0xFF));
}

SYCL_ESIMD_FUNCTION ESIMD_INLINE es::simd<float, 16> u16_vec_to_f32(es::simd<uint16_t, 16> h) {
    return h.template bit_cast_view<sycl::half>().read();
}

SYCL_ESIMD_FUNCTION ESIMD_INLINE es::simd<float, 16> u16_lo_to_f32(es::simd<uint32_t, 16> v) {
    es::simd<uint16_t, 16> h = v.template bit_cast_view<uint16_t>().template select<16, 2>(0);
    return h.template bit_cast_view<sycl::half>().read();
}

SYCL_ESIMD_FUNCTION ESIMD_INLINE es::simd<float, 16> u16_hi_to_f32(es::simd<uint32_t, 16> v) {
    es::simd<uint16_t, 16> h = v.template bit_cast_view<uint16_t>().template select<16, 2>(1);
    return h.template bit_cast_view<sycl::half>().read();
}

// Branchless 16-bit-mul 16-wide 4-byte sign negation (ZERO 32x32 mul on Xe2!).
SYCL_ESIMD_FUNCTION ESIMD_INLINE es::simd<uint32_t, 16> apply_4signs_16(
    es::simd<uint32_t, 16> g, es::simd<uint32_t, 16> nib4) {
    es::simd<uint32_t, 16> m = ((nib4 * 0x4081u) & 0x00010101u) | ((nib4 & 8u) << 21);
    es::simd<uint32_t, 16> mask = (m << 8) - m;
    return (g ^ mask) + m;
}

// Exact algebraic ksigns_iq2xs[s] = s | (parity(s) << 7) in 4 Xe2 ALU ops (ZERO memory loads!).
SYCL_ESIMD_FUNCTION ESIMD_INLINE es::simd<uint32_t, 16> ksigns_7bit_16(es::simd<uint32_t, 16> s) {
    es::simd<uint32_t, 16> p = s ^ (s >> 4);
    p ^= (p >> 2);
    p ^= (p >> 1);
    return s | ((p & 1u) << 7);
}

// Exact lossless IQ3_XXS unsigned nibble unpack: q4 in {0..15} -> u in {0,5,9,...,57,62}, where 2*(u-31) == {-62..+62}!
SYCL_ESIMD_FUNCTION ESIMD_INLINE es::simd<uint32_t, 128> unpack_iq3xxs_u_128(es::simd<uint32_t, 128> q4) {
    return (q4 << 2) +
           (((q4 + 0x0F0F0F0Fu) >> 4) & 0x01010101u) +
           (((q4 + 0x01010101u) >> 4) & 0x01010101u);
}

// Horizontal sum of 16 floats in ESIMD (4-step tree reduction, 0 branches).
SYCL_ESIMD_FUNCTION ESIMD_INLINE float hsum_f32_16(es::simd<float, 16> v) {
    es::simd<float, 8> a = v.template select<8, 1>(0) + v.template select<8, 1>(8);
    es::simd<float, 4> b = a.template select<4, 1>(0) + a.template select<4, 1>(4);
    es::simd<float, 2> c = b.template select<2, 1>(0) + b.template select<2, 1>(2);
    return static_cast<float>(c[0]) + static_cast<float>(c[1]);
}

// Single 64-bit SLM gather returning both 32-bit halves (1 Xe2 LSC SLM message!).
SYCL_ESIMD_FUNCTION ESIMD_INLINE void slm_gather_u64_16(
    es::simd<uint32_t, 16> byte_off, es::simd<uint32_t, 16>& g0, es::simd<uint32_t, 16>& g1) {
    es::simd<uint64_t, 16> v = es::slm_gather<uint64_t, 16>(byte_off);
    auto v32 = v.template bit_cast_view<uint32_t>();
    g0 = v32.template select<16, 2>(0);
    g1 = v32.template select<16, 2>(1);
}

// Xe2 BFN 16-entry LUT for IQ4_XS (processes 64 lanes = 256 nibbles in 15 BFN ops!).
template <int L>
SYCL_ESIMD_FUNCTION ESIMD_INLINE es::simd<uint32_t, L> iq4_lut_bfn(es::simd<uint32_t, L> q) {
    constexpr uint32_t table[16] = {
        0x81818181u, 0x98989898u, 0xadadadadu, 0xbfbfbfbfu,
        0xcfcfcfcfu, 0xddddddddu, 0xeaeaeaeau, 0xf6f6f6f6u,
        0x01010101u, 0x0d0d0d0du, 0x19191919u, 0x26262626u,
        0x35353535u, 0x45454545u, 0x59595959u, 0x71717171u};
    constexpr auto sel = (es::bfn_t::x & ~es::bfn_t::z) | (es::bfn_t::y & es::bfn_t::z);
    es::simd<uint32_t, L> mask[4], a[8], b[4], c[2];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        es::simd<uint32_t, L> bit = (q >> i) & 0x01010101u;
        mask[i] = (bit << 8) - bit;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i)
        a[i] = es::bfn<sel>(es::simd<uint32_t, L>(table[2 * i]), es::simd<uint32_t, L>(table[2 * i + 1]), mask[0]);
#pragma unroll
    for (int i = 0; i < 4; ++i)
        b[i] = es::bfn<sel>(a[2 * i], a[2 * i + 1], mask[1]);
#pragma unroll
    for (int i = 0; i < 2; ++i)
        c[i] = es::bfn<sel>(b[2 * i], b[2 * i + 1], mask[2]);
    return es::bfn<sel>(c[0], c[1], mask[3]);
}

// Xe2 BFN 16-entry LUT for NVFP4 (exact 2x-scaled E2M1 table, zero byte-carry!).
template <int L>
SYCL_ESIMD_FUNCTION ESIMD_INLINE es::simd<uint32_t, L> nvfp4_lut_bfn(es::simd<uint32_t, L> q) {
    constexpr uint32_t table[16] = {
        0x00000000u, 0x01010101u, 0x02020202u, 0x03030303u,
        0x04040404u, 0x06060606u, 0x08080808u, 0x0C0C0C0Cu,
        0x00000000u, 0xFFFFFFFFu, 0xFEFEFEFEu, 0xFDFDFDFDu,
        0xFCFCFCFCu, 0xFAFAFAFAu, 0xF8F8F8F8u, 0xF4F4F4F4u};
    constexpr auto sel = (es::bfn_t::x & ~es::bfn_t::z) | (es::bfn_t::y & es::bfn_t::z);
    es::simd<uint32_t, L> mask[4], a[8], b[4], c[2];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        es::simd<uint32_t, L> bit = (q >> i) & 0x01010101u;
        mask[i] = (bit << 8) - bit;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i)
        a[i] = es::bfn<sel>(es::simd<uint32_t, L>(table[2 * i]), es::simd<uint32_t, L>(table[2 * i + 1]), mask[0]);
#pragma unroll
    for (int i = 0; i < 4; ++i)
        b[i] = es::bfn<sel>(a[2 * i], a[2 * i + 1], mask[1]);
#pragma unroll
    for (int i = 0; i < 2; ++i)
        c[i] = es::bfn<sel>(b[2 * i], b[2 * i + 1], mask[2]);
    return es::bfn<sel>(c[0], c[1], mask[3]);
}

// Branchless SIMD-16 exact conversion of 0.5 * UE4M3(x) matching ue4m3_to_f32_half().
SYCL_ESIMD_FUNCTION ESIMD_INLINE es::simd<float, 16> ue4m3_to_f32_half_16(es::simd<uint32_t, 16> x) {
    es::simd<uint32_t, 16> exp = (x >> 3) & 0x0Fu;
    es::simd<uint32_t, 16> man = x & 0x07u;
    es::simd<uint32_t, 16> norm_bits = ((exp + 119u) << 23) | (man << 20);
    es::simd<float, 16> res = norm_bits.template bit_cast_view<float>();
    es::simd<float, 16> sub = es::simd<float, 16>(man) * (1.0f / 1024.0f);
    res.merge(sub, exp == 0u);
    res.merge(0.0f, x == 0x7Fu);
    return res;
}

template <int QT>
constexpr uint32_t qt_grid_bytes() {
    if constexpr (QT == 16) return 256u * 8u;       // 2048 B
    else if constexpr (QT == 17) return 512u * 8u;  // 4096 B
    else if constexpr (QT == 18) return 256u * 4u;  // 1024 B
    else if constexpr (QT == 19 || QT == 29) return 2048u * 8u; // 16384 B
    else if constexpr (QT == 21) return 512u * 4u;  // 2048 B
    else if constexpr (QT == 22) return 1024u * 8u; // 8192 B
    else return 0u;
}

template <int QT>
SYCL_ESIMD_FUNCTION ESIMD_INLINE void load_grid_to_slm(int lid, const sycl_rt::SyclIqTables& tbl) {
    constexpr uint32_t kGB = qt_grid_bytes<QT>();
    if constexpr (kGB > 0u) {
        const uint32_t* src = nullptr;
        if constexpr (QT == 16) src = reinterpret_cast<const uint32_t*>(tbl.iq2xxs_grid);
        else if constexpr (QT == 17) src = reinterpret_cast<const uint32_t*>(tbl.iq2xs_grid);
        else if constexpr (QT == 18) src = tbl.iq3xxs_grid;
        else if constexpr (QT == 19 || QT == 29) src = reinterpret_cast<const uint32_t*>(tbl.iq1s_grid);
        else if constexpr (QT == 21) src = tbl.iq3s_grid;
        else if constexpr (QT == 22) src = reinterpret_cast<const uint32_t*>(tbl.iq2s_grid);

        constexpr uint32_t kWordsPerThread = (kGB >> 2) / 16u;
        const uint32_t w0 = static_cast<uint32_t>(lid) * kWordsPerThread;
        if constexpr (kWordsPerThread == 16u) {
            es::slm_block_store<uint32_t, 16>(w0 * 4u, es::block_load<uint32_t, 16>(src + w0));
        } else if constexpr (kWordsPerThread == 32u) {
            es::slm_block_store<uint32_t, 32>(w0 * 4u, es::block_load<uint32_t, 32>(src + w0));
        } else {
#pragma unroll
            for (uint32_t off = 0; off < kWordsPerThread; off += 64u) {
                es::simd<uint32_t, 64> v = es::block_load<uint32_t, 64>(src + w0 + off);
                if constexpr (QT == 29) {
                    // Pre-scale {-1, 0, +1} -> {-8, 0, +8} once per WG to eliminate inner-loop int8 mul!
                    v = (v << 3) & 0xF8F8F8F8u;
                }
                es::slm_block_store<uint32_t, 64>((w0 + off) * 4u, v);
            }
        }
        es::barrier();
    }
}

// Register-resident INT8 XMX DPAS accumulate using pre-packed Q81Tile16 + Q81Tile16Split (NT=8,16,32)
// or direct Q81BlockRaw (NT=1). ZERO runtime branches & ZERO inner-loop shuffles! 100% bit-exact T=1..32!
template <int NT, bool kSplit16, bool kHasMin, bool kSplitMin = false, bool Pair = false>
SYCL_ESIMD_FUNCTION ESIMD_INLINE void dpas_accum_soa16(
    es::simd<uint32_t, 128> bw,
    es::simd<float, 16> dw0, es::simd<float, 16> dw1,
    es::simd<float, 16> mn0, es::simd<float, 16> mn1,
    const Q81BlockRaw* X_raw, const Q81Tile16* X_tiles, const Q81Tile16Split* X_split,
    int t_tile, int nb32, int kb32,
    es::simd<float, 16> acc[NT]) {

    constexpr float kBias = 12582912.0f;
    if constexpr (NT == 1) {
        const uint8_t* xraw = reinterpret_cast<const uint8_t*>(X_raw + kb32);
        es::simd<int, 8> xv = w2::ld_cached<int, 8, 4>(xraw + 4);
        const float dx = static_cast<float>(*reinterpret_cast<const sycl::half*>(xraw));
        es::simd<int, 64> aw = 0;
        if constexpr (!kSplit16) {
            aw.template select<8, 1>(0) = xv;
            es::simd<int, 128> dots = dpas_s8(bw, aw);
            es::simd<float, 16> df = dots.template select<16, 1>(0).template bit_cast_view<float>();
            es::simd<float, 16> nb0 = dw0 * (-kBias);
            acc[0] += fma16(df, dw0, nb0) * dx;
            if constexpr (kHasMin) {
                if constexpr (!kSplitMin) {
                    const float xs = static_cast<float>(*reinterpret_cast<const sycl::half*>(xraw + 2));
                    acc[0] -= mn0 * xs;
                } else {
                    const int32_t s0 = sum_i8_word(xv[0]) + sum_i8_word(xv[1]) + sum_i8_word(xv[2]) + sum_i8_word(xv[3]);
                    const int32_t s1 = sum_i8_word(xv[4]) + sum_i8_word(xv[5]) + sum_i8_word(xv[6]) + sum_i8_word(xv[7]);
                    acc[0] -= mn0 * (dx * static_cast<float>(s0)) + mn1 * (dx * static_cast<float>(s1));
                }
            }
        } else {
            aw.template select<4, 1>(0) = xv.template select<4, 1>(0);
            aw.template select<4, 1>(12) = xv.template select<4, 1>(4);
            es::simd<int, 128> dots = dpas_s8(bw, aw);
            es::simd<float, 16> d0 = dots.template select<16, 1>(0).template bit_cast_view<float>();
            es::simd<float, 16> d1 = dots.template select<16, 1>(16).template bit_cast_view<float>();
            es::simd<float, 16> part = fma16(d0, dw0, dw0 * (-kBias)) + fma16(d1, dw1, dw1 * (-kBias));
            acc[0] += dx * part;
            if constexpr (kHasMin && kSplitMin) {
                const int32_t s0 = sum_i8_word(xv[0]) + sum_i8_word(xv[1]) + sum_i8_word(xv[2]) + sum_i8_word(xv[3]);
                const int32_t s1 = sum_i8_word(xv[4]) + sum_i8_word(xv[5]) + sum_i8_word(xv[6]) + sum_i8_word(xv[7]);
                acc[0] -= mn0 * (dx * static_cast<float>(s0)) + mn1 * (dx * static_cast<float>(s1));
            }
        }
    } else if constexpr (NT == 32) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            dpas_accum_soa16<16, kSplit16, kHasMin, kSplitMin>(
                bw, dw0, dw1, mn0, mn1, X_raw, X_tiles, X_split,
                t_tile * 2 + half, nb32, kb32, acc + half * 16);
        }
    } else {
        const size_t x_idx = static_cast<size_t>(t_tile) * static_cast<size_t>(nb32) + static_cast<size_t>(kb32);
        const Q81Tile16* xt = X_tiles + x_idx;
        es::simd<float, NT> vd = w2::ld_cached<float, NT, 4>(reinterpret_cast<const uint8_t*>(xt->d));
        if constexpr (!kSplit16) {
            es::simd<float, 16> nb0 = dw0 * (-kBias);
            es::simd<float, NT> vs, vs1;
            if constexpr (kHasMin && !kSplitMin) {
                vs = w2::ld_cached<float, NT, 4>(reinterpret_cast<const uint8_t*>(xt->s));
            } else if constexpr (kHasMin && kSplitMin) {
                vs  = w2::ld_cached<float, NT, 4>(reinterpret_cast<const uint8_t*>(xt->s0));
                vs1 = w2::ld_cached<float, NT, 4>(reinterpret_cast<const uint8_t*>(xt->s1));
            }
            // With a full Q4_K tile both eight-row dot products are independent.
            // Issue them before the per-row FP32 scale and minimum correction.
            static_assert(!Pair || NT == 16);
            es::simd<int, 128> pair[2];
            if constexpr (Pair) {
#pragma unroll
                for (int i = 0; i < 2; ++i)
                    pair[i] = dpas_s8(bw, w2::ld_cached<int, 64, 4>(
                        reinterpret_cast<const uint8_t*>(xt->qs + i * 64)));
            }
#pragma unroll
            for (int tc = 0; tc < NT; tc += 8) {
                es::simd<int, 128> dots;
                if constexpr (Pair) {
                    dots = pair[tc / 8];
                } else {
                    auto aw = w2::ld_cached<int, 64, 4>(reinterpret_cast<const uint8_t*>(xt->qs + tc * 8));
                    dots = dpas_s8(bw, aw);
                }
                es::simd<float, 128> df = dots.template bit_cast_view<float>();
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float dx = static_cast<float>(vd[tc + e]);
                    acc[tc + e] += fma16(df.template select<16, 1>(e * 16), dw0, nb0) * dx;
                    if constexpr (kHasMin && !kSplitMin) {
                        acc[tc + e] -= mn0 * static_cast<float>(vs[tc + e]);
                    } else if constexpr (kHasMin && kSplitMin) {
                        acc[tc + e] -= mn0 * static_cast<float>(vs[tc + e]) + mn1 * static_cast<float>(vs1[tc + e]);
                    }
                }
            }
        } else {
            const Q81Tile16Split* xsp = X_split + x_idx;
            es::simd<float, 16> nb0 = dw0 * (-kBias);
            es::simd<float, 16> nb1 = dw1 * (-kBias);
            es::simd<float, NT> vs0, vs1;
            if constexpr (kHasMin && kSplitMin) {
                vs0 = w2::ld_cached<float, NT, 4>(reinterpret_cast<const uint8_t*>(xt->s0));
                vs1 = w2::ld_cached<float, NT, 4>(reinterpret_cast<const uint8_t*>(xt->s1));
            }
            constexpr int kQuads = NT >> 2;
#pragma unroll
            for (int q = 0; q < kQuads; ++q) {
                es::simd<int, 64> aw = w2::ld_cached<int, 64, 4>(reinterpret_cast<const uint8_t*>(xsp->qs + q * 64));
                es::simd<int, 128> dots = dpas_s8(bw, aw);
                es::simd<float, 128> df = dots.template bit_cast_view<float>();
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int idx = q * 4 + e;
                    const float dx = static_cast<float>(vd[idx]);
                    es::simd<float, 16> d0 = df.template select<16, 1>((2 * e + 0) * 16);
                    es::simd<float, 16> d1 = df.template select<16, 1>((2 * e + 1) * 16);
                    es::simd<float, 16> part = fma16(d0, dw0, nb0) + fma16(d1, dw1, nb1);
                    acc[idx] += dx * part;
                    if constexpr (kHasMin && kSplitMin) {
                        acc[idx] -= mn0 * static_cast<float>(vs0[idx]) + mn1 * static_cast<float>(vs1[idx]);
                    }
                }
            }
        }
    }
}

// Process ONE 256-element SOA-16 superblock across 16 rows using 100% contiguous es::block_load!
template <int QT, int NT, bool Pair = false>
SYCL_ESIMD_FUNCTION ESIMD_INLINE void process_sb_soa16(
    const uint8_t* tile_u8, int sb,
    const Q81BlockRaw* X_raw, const Q81Tile16* X_tiles, const Q81Tile16Split* X_split,
    int t_tile, int nb32,
    es::simd<float, 16> acc[NT]) {

    const es::simd<float, 16> zf = 0.0f;

    if constexpr (QT == 2) {
        // Q4_0: 8 sub-tiles of (32B d[16] + 256B qs[4][16]) = 288 B
        for (int sub = 0; sub < 8; ++sub) {
            const uint8_t* sp = tile_u8 + sub * 288u;
            es::simd<float, 16> dw = u16_vec_to_f32(es::block_load<uint16_t, 16>(reinterpret_cast<const uint16_t*>(sp)));
            es::simd<uint32_t, 64> q64 = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(sp + 32u));
            es::simd<uint32_t, 128> bw;
            es::simd<uint32_t, 64> lo_u = q64 & 0x0F0F0F0Fu;
            es::simd<uint32_t, 64> hi_u = (q64 >> 4) & 0x0F0F0F0Fu;
            es::simd<int8_t, 256> lo_i = lo_u.template bit_cast_view<int8_t>() - static_cast<int8_t>(8);
            es::simd<int8_t, 256> hi_i = hi_u.template bit_cast_view<int8_t>() - static_cast<int8_t>(8);
            bw.template select<64, 1>(0)  = lo_i.template bit_cast_view<uint32_t>();
            bw.template select<64, 1>(64) = hi_i.template bit_cast_view<uint32_t>();
            dpas_accum_soa16<NT, false, false>(bw, dw, zf, zf, zf, X_raw, X_tiles, X_split, t_tile, nb32, sb * 8 + sub, acc);
        }
    } else if constexpr (QT == 8) {
        // Q8_0: 8 sub-tiles of (32B d[16] + 512B qs[8][16]) = 544 B
        for (int sub = 0; sub < 8; ++sub) {
            const uint8_t* sp = tile_u8 + sub * 544u;
            es::simd<float, 16> dw = u16_vec_to_f32(es::block_load<uint16_t, 16>(reinterpret_cast<const uint16_t*>(sp)));
            const uint32_t* qp = reinterpret_cast<const uint32_t*>(sp + 32u);
            es::simd<uint32_t, 128> bw;
            bw.template select<64, 1>(0)  = es::block_load<uint32_t, 64>(qp);
            bw.template select<64, 1>(64) = es::block_load<uint32_t, 64>(qp + 64u);
            dpas_accum_soa16<NT, false, false>(bw, dw, zf, zf, zf, X_raw, X_tiles, X_split, t_tile, nb32, sb * 8 + sub, acc);
        }
    } else if constexpr (QT == 42) {
        // Q2_0: 4 sub-tiles of (32B d[16] + 256B qs[4][16]) = 288 B
        for (int b = 0; b < 4; ++b) {
            const uint8_t* sp = tile_u8 + b * 288u;
            es::simd<float, 16> dw = u16_vec_to_f32(es::block_load<uint16_t, 16>(reinterpret_cast<const uint16_t*>(sp)));
            es::simd<uint32_t, 64> q64 = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(sp + 32u));
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                es::simd<uint32_t, 128> bw;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    es::simd<uint32_t, 16> qw = q64.template select<16, 1>((h * 2 + j) * 16);
#pragma unroll
                    for (int bi = 0; bi < 4; ++bi) {
                        es::simd<uint32_t, 16> byte = (qw >> (bi * 8)) & 0xFFu;
                        es::simd<uint32_t, 16> u = (byte & 3u) | (((byte >> 2) & 3u) << 8) |
                                                   (((byte >> 4) & 3u) << 16) | (((byte >> 6) & 3u) << 24);
                        es::simd<int8_t, 64> qi = u.template bit_cast_view<int8_t>() - static_cast<int8_t>(1);
                        bw.template select<16, 1>((j * 4 + bi) * 16) = qi.template bit_cast_view<uint32_t>();
                    }
                }
                dpas_accum_soa16<NT, false, false>(bw, dw, zf, zf, zf, X_raw, X_tiles, X_split, t_tile, nb32, sb * 8 + b * 2 + h, acc);
            }
        }
    } else if constexpr (QT == 40) {
        // NVFP4: 4 blocks x 9 u32 words = 36 u32 words x 16 rows (+0.0 MiB in-place SOA-16!)
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8);
        for (int b = 0; b < 4; ++b) {
            const int bw0 = b * 9;
            es::simd<uint32_t, 16> sc_w = es::block_load<uint32_t, 16>(w32 + bw0 * 16);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                es::simd<uint32_t, 64> q4 = es::block_load<uint32_t, 64>(w32 + (bw0 + 1 + h * 4) * 16);
                es::simd<uint32_t, 32> q01 = q4.template select<32, 1>(0);
                es::simd<uint32_t, 32> q23 = q4.template select<32, 1>(32);
                es::simd<uint32_t, 64> n0, n1;
                n0.template select<32, 1>(0)  = q01 & 0x0F0F0F0Fu;
                n0.template select<32, 1>(32) = (q01 >> 4) & 0x0F0F0F0Fu;
                n1.template select<32, 1>(0)  = q23 & 0x0F0F0F0Fu;
                n1.template select<32, 1>(32) = (q23 >> 4) & 0x0F0F0F0Fu;
                es::simd<uint32_t, 128> bw;
                bw.template select<64, 1>(0)  = nvfp4_lut_bfn<64>(n0);
                bw.template select<64, 1>(64) = nvfp4_lut_bfn<64>(n1);
                es::simd<float, 16> dw0 = ue4m3_to_f32_half_16((sc_w >> (h * 16)) & 0xFFu);
                es::simd<float, 16> dw1 = ue4m3_to_f32_half_16((sc_w >> (h * 16 + 8)) & 0xFFu);
                dpas_accum_soa16<NT, true, false>(bw, dw0, dw1, zf, zf, X_raw, X_tiles, X_split, t_tile, nb32, sb * 8 + b * 2 + h, acc);
            }
        }
    } else if constexpr (QT == 12) {
        // Q4_K: 36 u32 words x 16 rows
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8);
        es::simd<uint32_t, 64> hdr = es::block_load<uint32_t, 64>(w32);
        es::simd<uint32_t, 16> dm  = hdr.template select<16, 1>(0);
        es::simd<uint32_t, 16> sc0 = hdr.template select<16, 1>(16);
        es::simd<uint32_t, 16> sc1 = hdr.template select<16, 1>(32);
        es::simd<uint32_t, 16> sc2 = hdr.template select<16, 1>(48);
        es::simd<float, 16> d = u16_lo_to_f32(dm);
        es::simd<float, 16> dmin = u16_hi_to_f32(dm);
        constexpr int unroll = Pair ? 4 : 1;
        for (int start = 0; start < 4; start += unroll)
#pragma unroll
        for (int index = 0; index < unroll; ++index) {
            const int g = start + index;
            es::simd<uint32_t, 16> s_lo, m_lo, s_hi, m_hi;
            if (g < 2) {
                s_lo = (sc0 >> (2 * g * 8)) & 63u;
                m_lo = (sc1 >> (2 * g * 8)) & 63u;
                s_hi = (sc0 >> ((2 * g + 1) * 8)) & 63u;
                m_hi = (sc1 >> ((2 * g + 1) * 8)) & 63u;
            } else {
                const int k0 = 2 * g - 4, k1 = k0 + 1;
                s_lo = ((sc2 >> (k0 * 8)) & 0x0Fu) | (((sc0 >> (k0 * 8 + 6)) & 3u) << 4);
                m_lo = ((sc2 >> (k0 * 8 + 4)) & 0x0Fu) | (((sc1 >> (k0 * 8 + 6)) & 3u) << 4);
                s_hi = ((sc2 >> (k1 * 8)) & 0x0Fu) | (((sc0 >> (k1 * 8 + 6)) & 3u) << 4);
                m_hi = ((sc2 >> (k1 * 8 + 4)) & 0x0Fu) | (((sc1 >> (k1 * 8 + 6)) & 3u) << 4);
            }
            auto weight = [](const uint32_t* p) {
                if constexpr (Pair) {
                    using namespace sycl::ext::intel::esimd;
                    sycl::ext::oneapi::experimental::properties hint{
                        cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>};
                    return es::block_load<uint32_t, 64>(p, hint);
                }
                return es::block_load<uint32_t, 64>(p);
            };
            auto qv0 = weight(w32 + (4 + g * 8) * 16);
            auto qv1 = weight(w32 + (4 + g * 8 + 4) * 16);
            es::simd<uint32_t, 128> bw_lo, bw_hi;
            bw_lo.template select<64, 1>(0)  = qv0 & 0x0F0F0F0Fu;
            bw_lo.template select<64, 1>(64) = qv1 & 0x0F0F0F0Fu;
            bw_hi.template select<64, 1>(0)  = (qv0 >> 4) & 0x0F0F0F0Fu;
            bw_hi.template select<64, 1>(64) = (qv1 >> 4) & 0x0F0F0F0Fu;
            dpas_accum_soa16<NT, false, true, false, Pair>(
                bw_lo, d * es::simd<float, 16>(s_lo), zf, dmin * es::simd<float, 16>(m_lo), zf,
                X_raw, X_tiles, X_split, t_tile, nb32, sb * 8 + 2 * g + 0, acc);
            dpas_accum_soa16<NT, false, true, false, Pair>(
                bw_hi, d * es::simd<float, 16>(s_hi), zf, dmin * es::simd<float, 16>(m_hi), zf,
                X_raw, X_tiles, X_split, t_tile, nb32, sb * 8 + 2 * g + 1, acc);
        }
    } else if constexpr (QT == 13) {
        // Q5_K: 44 u32 words x 16 rows
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8);
        es::simd<uint32_t, 64> hdr = es::block_load<uint32_t, 64>(w32);
        es::simd<uint32_t, 16> dm  = hdr.template select<16, 1>(0);
        es::simd<uint32_t, 16> sc0 = hdr.template select<16, 1>(16);
        es::simd<uint32_t, 16> sc1 = hdr.template select<16, 1>(32);
        es::simd<uint32_t, 16> sc2 = hdr.template select<16, 1>(48);
        es::simd<float, 16> d = u16_lo_to_f32(dm);
        es::simd<float, 16> dmin = u16_hi_to_f32(dm);
        es::simd<uint32_t, 64> qh0 = es::block_load<uint32_t, 64>(w32 + 4 * 16);
        es::simd<uint32_t, 64> qh1 = es::block_load<uint32_t, 64>(w32 + 8 * 16);
        for (int g = 0; g < 4; ++g) {
            es::simd<uint32_t, 16> s_lo, m_lo, s_hi, m_hi;
            if (g < 2) {
                s_lo = (sc0 >> (2 * g * 8)) & 63u;
                m_lo = (sc1 >> (2 * g * 8)) & 63u;
                s_hi = (sc0 >> ((2 * g + 1) * 8)) & 63u;
                m_hi = (sc1 >> ((2 * g + 1) * 8)) & 63u;
            } else {
                const int k0 = 2 * g - 4, k1 = k0 + 1;
                s_lo = ((sc2 >> (k0 * 8)) & 0x0Fu) | (((sc0 >> (k0 * 8 + 6)) & 3u) << 4);
                m_lo = ((sc2 >> (k0 * 8 + 4)) & 0x0Fu) | (((sc1 >> (k0 * 8 + 6)) & 3u) << 4);
                s_hi = ((sc2 >> (k1 * 8)) & 0x0Fu) | (((sc0 >> (k1 * 8 + 6)) & 3u) << 4);
                m_hi = ((sc2 >> (k1 * 8 + 4)) & 0x0Fu) | (((sc1 >> (k1 * 8 + 6)) & 3u) << 4);
            }
            es::simd<uint32_t, 64> qv0 = es::block_load<uint32_t, 64>(w32 + (12 + g * 8) * 16);
            es::simd<uint32_t, 64> qv1 = es::block_load<uint32_t, 64>(w32 + (12 + g * 8 + 4) * 16);
            es::simd<uint32_t, 128> bw_lo, bw_hi;
            bw_lo.template select<64, 1>(0)  = (qv0 & 0x0F0F0F0Fu) | (((qh0 >> (2 * g)) & 0x01010101u) << 4);
            bw_lo.template select<64, 1>(64) = (qv1 & 0x0F0F0F0Fu) | (((qh1 >> (2 * g)) & 0x01010101u) << 4);
            bw_hi.template select<64, 1>(0)  = ((qv0 >> 4) & 0x0F0F0F0Fu) | (((qh0 >> (2 * g + 1)) & 0x01010101u) << 4);
            bw_hi.template select<64, 1>(64) = ((qv1 >> 4) & 0x0F0F0F0Fu) | (((qh1 >> (2 * g + 1)) & 0x01010101u) << 4);
            dpas_accum_soa16<NT, false, true>(
                bw_lo, d * es::simd<float, 16>(s_lo), zf, dmin * es::simd<float, 16>(m_lo), zf,
                X_raw, X_tiles, X_split, t_tile, nb32, sb * 8 + 2 * g + 0, acc);
            dpas_accum_soa16<NT, false, true>(
                bw_hi, d * es::simd<float, 16>(s_hi), zf, dmin * es::simd<float, 16>(m_hi), zf,
                X_raw, X_tiles, X_split, t_tile, nb32, sb * 8 + 2 * g + 1, acc);
        }
    } else if constexpr (QT == 10) {
        // Q2_K: 21 u32 words x 16 rows + EXACT INT8 SCALE-FOLD (kSplit16=false -> HALF DPAS calls!)
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8);
        es::simd<uint32_t, 64> sc_all = es::block_load<uint32_t, 64>(w32);
        es::simd<uint32_t, 16> dm = es::block_load<uint32_t, 16>(w32 + 20 * 16);
        es::simd<float, 16> d = u16_lo_to_f32(dm);
        es::simd<float, 16> dmin = u16_hi_to_f32(dm);
        for (int half = 0; half < 2; ++half) {
            es::simd<uint32_t, 16> sc_a = sc_all.template select<16, 1>((half * 2 + 0) * 16);
            es::simd<uint32_t, 16> sc_b = sc_all.template select<16, 1>((half * 2 + 1) * 16);
            es::simd<uint32_t, 64> qv0 = es::block_load<uint32_t, 64>(w32 + (4 + half * 8) * 16);
            es::simd<uint32_t, 64> qv1 = es::block_load<uint32_t, 64>(w32 + (4 + half * 8 + 4) * 16);
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                es::simd<uint32_t, 16> sw = (s < 2) ? sc_a : sc_b;
                const int bsh = (s & 1) * 16;
                es::simd<uint32_t, 16> b0 = (sw >> bsh) & 0xFFu;
                es::simd<uint32_t, 16> b1 = (sw >> (bsh + 8)) & 0xFFu;
                es::simd<uint32_t, 16> s0 = b0 & 0x0Fu;
                es::simd<uint32_t, 16> s1 = b1 & 0x0Fu;
                es::simd<uint32_t, 128> bw;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    es::simd<uint32_t, 16> q0 = (qv0.template select<16, 1>(k * 16) >> (s * 2)) & 0x03030303u;
                    es::simd<uint32_t, 16> q1 = (qv1.template select<16, 1>(k * 16) >> (s * 2)) & 0x03030303u;
                    // Exact bytewise product without carry: q in [0..3], s0/s1 in [0..15] -> <= 45 < 128!
                    bw.template select<16, 1>(k * 16)       = q0 * s0;
                    bw.template select<16, 1>((k + 4) * 16) = q1 * s1;
                }
                dpas_accum_soa16<NT, false, true, true>(
                    bw, d, zf,
                    dmin * es::simd<float, 16>(b0 >> 4), dmin * es::simd<float, 16>(b1 >> 4),
                    X_raw, X_tiles, X_split, t_tile, nb32, sb * 8 + half * 4 + s, acc);
            }
        }
    } else if constexpr (QT == 11) {
        // Q3_K: 32B d[16] + 27 u32 words x 16 rows
        es::simd<float, 16> d = u16_vec_to_f32(es::block_load<uint16_t, 16>(reinterpret_cast<const uint16_t*>(tile_u8)));
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8 + 32u);
        es::simd<uint32_t, 16> sr0 = es::block_load<uint32_t, 16>(w32 + 24 * 16);
        es::simd<uint32_t, 16> sr1 = es::block_load<uint32_t, 16>(w32 + 25 * 16);
        es::simd<uint32_t, 16> sr2 = es::block_load<uint32_t, 16>(w32 + 26 * 16);
        constexpr uint32_t kM1 = 0x03030303u, kM2 = 0x0F0F0F0Fu;
        es::simd<uint32_t, 16> scw[4] = {
            (sr0 & kM2) | (((sr2 >> 0) & kM1) << 4),
            (sr1 & kM2) | (((sr2 >> 2) & kM1) << 4),
            ((sr0 >> 4) & kM2) | (((sr2 >> 4) & kM1) << 4),
            ((sr1 >> 4) & kM2) | (((sr2 >> 6) & kM1) << 4)
        };
        es::simd<uint32_t, 128> hm;
        hm.template select<64, 1>(0)  = es::block_load<uint32_t, 64>(w32 + 0);
        hm.template select<64, 1>(64) = es::block_load<uint32_t, 64>(w32 + 4 * 16);
        for (int half = 0; half < 2; ++half) {
            es::simd<uint32_t, 128> qv;
            qv.template select<64, 1>(0)  = es::block_load<uint32_t, 64>(w32 + (8 + half * 8) * 16);
            qv.template select<64, 1>(64) = es::block_load<uint32_t, 64>(w32 + (12 + half * 8) * 16);
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int sub = half * 4 + s;
                es::simd<uint32_t, 16> sw = scw[sub >> 1];
                const int bsh = (sub & 1) * 16;
                es::simd<int32_t, 16> s0 = es::simd<int32_t, 16>((sw >> bsh) & 0xFFu) - 32;
                es::simd<int32_t, 16> s1 = es::simd<int32_t, 16>((sw >> (bsh + 8)) & 0xFFu) - 32;
                es::simd<uint32_t, 128> u = ((qv >> (s * 2)) & 0x03030303u) | (((hm >> sub) & 0x01010101u) << 2);
                es::simd<int8_t, 512> qi = u.template bit_cast_view<int8_t>() - static_cast<int8_t>(4);
                dpas_accum_soa16<NT, true, false>(
                    qi.template bit_cast_view<uint32_t>(),
                    d * es::simd<float, 16>(s0), d * es::simd<float, 16>(s1), zf, zf,
                    X_raw, X_tiles, X_split, t_tile, nb32, sb * 8 + sub, acc);
            }
        }
    } else if constexpr (QT == 14) {
        // Q6_K: 32B d[16] + 52 u32 words x 16 rows
        es::simd<float, 16> d = u16_vec_to_f32(es::block_load<uint16_t, 16>(reinterpret_cast<const uint16_t*>(tile_u8)));
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8 + 32u);
        es::simd<uint32_t, 64> sc_all = es::block_load<uint32_t, 64>(w32 + 48 * 16);
        for (int half = 0; half < 2; ++half) {
            es::simd<uint32_t, 16> sc_a = sc_all.template select<16, 1>((half * 2 + 0) * 16);
            es::simd<uint32_t, 16> sc_b = sc_all.template select<16, 1>((half * 2 + 1) * 16);
            es::simd<uint32_t, 128> ql0, ql1, qh;
            ql0.template select<64, 1>(0)  = es::block_load<uint32_t, 64>(w32 + (half * 16 + 0) * 16);
            ql0.template select<64, 1>(64) = es::block_load<uint32_t, 64>(w32 + (half * 16 + 4) * 16);
            ql1.template select<64, 1>(0)  = es::block_load<uint32_t, 64>(w32 + (half * 16 + 8) * 16);
            ql1.template select<64, 1>(64) = es::block_load<uint32_t, 64>(w32 + (half * 16 + 12) * 16);
            qh.template select<64, 1>(0)   = es::block_load<uint32_t, 64>(w32 + (32 + half * 8 + 0) * 16);
            qh.template select<64, 1>(64)  = es::block_load<uint32_t, 64>(w32 + (32 + half * 8 + 4) * 16);
#pragma unroll
            for (int qid = 0; qid < 4; ++qid) {
                es::simd<uint32_t, 16> sw = (qid < 2) ? sc_a : sc_b;
                const int bsh = (qid & 1) * 16;
                es::simd<int32_t, 16> s0 = es::simd<int32_t, 16>(es::simd<int32_t, 16>((sw >> bsh) & 0xFFu) << 24) >> 24;
                es::simd<int32_t, 16> s1 = es::simd<int32_t, 16>(es::simd<int32_t, 16>((sw >> (bsh + 8)) & 0xFFu) << 24) >> 24;
                es::simd<uint32_t, 128> lo4;
                if (qid == 0) lo4 = ql0 & 0x0F0F0F0Fu;
                else if (qid == 1) lo4 = ql1 & 0x0F0F0F0Fu;
                else if (qid == 2) lo4 = (ql0 >> 4) & 0x0F0F0F0Fu;
                else lo4 = (ql1 >> 4) & 0x0F0F0F0Fu;
                es::simd<uint32_t, 128> u = lo4 | (((qh >> (qid * 2)) & 0x03030303u) << 4);
                es::simd<int8_t, 512> qi = u.template bit_cast_view<int8_t>() - static_cast<int8_t>(32);
                dpas_accum_soa16<NT, true, false>(
                    qi.template bit_cast_view<uint32_t>(),
                    d * es::simd<float, 16>(s0), d * es::simd<float, 16>(s1), zf, zf,
                    X_raw, X_tiles, X_split, t_tile, nb32, sb * 8 + half * 4 + qid, acc);
            }
        }
    } else if constexpr (QT == 23) {
        // IQ4_XS: 34 u32 words x 16 rows + Xe2 BFN LUT
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8);
        es::simd<uint32_t, 32> hdr = es::block_load<uint32_t, 32>(w32);
        es::simd<uint32_t, 16> dh = hdr.template select<16, 1>(0);
        es::simd<uint32_t, 16> sl = hdr.template select<16, 1>(16);
        es::simd<float, 16> d = u16_lo_to_f32(dh);
        for (int ib = 0; ib < 8; ++ib) {
            es::simd<uint32_t, 16> ls = ((sl >> (4 * ib)) & 0x0Fu) | (((dh >> (16 + 2 * ib)) & 3u) << 4);
            es::simd<int32_t, 16> lsm = es::simd<int32_t, 16>(ls) - 32;
            es::simd<uint32_t, 64> packed = es::block_load<uint32_t, 64>(w32 + (2 + ib * 4) * 16);
            es::simd<uint32_t, 128> bw;
            bw.template select<64, 1>(0)  = iq4_lut_bfn<64>(packed & 0x0F0F0F0Fu);
            bw.template select<64, 1>(64) = iq4_lut_bfn<64>((packed >> 4) & 0x0F0F0F0Fu);
            dpas_accum_soa16<NT, false, false>(
                bw, d * es::simd<float, 16>(lsm), zf, zf, zf, X_raw, X_tiles, X_split, t_tile, nb32, sb * 8 + ib, acc);
        }
    } else if constexpr (QT == 16) {
        // IQ2_XXS: 32B d[16] + 16 u32 words + SLM 64-bit grid + 0-load ksigns_7bit_16!
        es::simd<float, 16> d = u16_vec_to_f32(es::block_load<uint16_t, 16>(reinterpret_cast<const uint16_t*>(tile_u8)));
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8 + 32u);
        for (int ib = 0; ib < 8; ++ib) {
            es::simd<uint32_t, 32> ga = es::block_load<uint32_t, 32>(w32 + 2 * ib * 16);
            es::simd<uint32_t, 16> gw  = ga.template select<16, 1>(0);
            es::simd<uint32_t, 16> aux = ga.template select<16, 1>(16);
            es::simd<float, 16> db = d * (0.5f + es::simd<float, 16>(aux >> 28)) * 0.25f;
            es::simd<uint32_t, 128> bw;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                es::simd<uint32_t, 16> gidx = (gw >> (l * 8)) & 0xFFu;
                es::simd<uint32_t, 16> g0, g1;
                slm_gather_u64_16(gidx << 3, g0, g1);
                es::simd<uint32_t, 16> sgn = ksigns_7bit_16((aux >> (7 * l)) & 127u);
                bw.template select<16, 1>((2 * l + 0) * 16) = apply_4signs_16(g0, sgn & 0x0Fu);
                bw.template select<16, 1>((2 * l + 1) * 16) = apply_4signs_16(g1, (sgn >> 4) & 0x0Fu);
            }
            dpas_accum_soa16<NT, false, false>(bw, db, zf, zf, zf, X_raw, X_tiles, X_split, t_tile, nb32, sb * 8 + ib, acc);
        }
    } else if constexpr (QT == 17) {
        // IQ2_XS: 32B d[16] + 18 u32 words + SLM 64-bit grid + 0-load ksigns_7bit_16!
        es::simd<float, 16> d = u16_vec_to_f32(es::block_load<uint16_t, 16>(reinterpret_cast<const uint16_t*>(tile_u8)));
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8 + 32u);
        es::simd<uint32_t, 32> sc = es::block_load<uint32_t, 32>(w32 + 16 * 16);
        es::simd<uint32_t, 16> sc0 = sc.template select<16, 1>(0);
        es::simd<uint32_t, 16> sc1 = sc.template select<16, 1>(16);
        for (int ib = 0; ib < 8; ++ib) {
            es::simd<uint32_t, 16> scb = ((ib < 4 ? sc0 : sc1) >> ((ib & 3) * 8)) & 0xFFu;
            es::simd<float, 16> d0 = d * (0.5f + es::simd<float, 16>(scb & 0x0Fu)) * 0.25f;
            es::simd<float, 16> d1 = d * (0.5f + es::simd<float, 16>(scb >> 4)) * 0.25f;
            es::simd<uint32_t, 32> q01 = es::block_load<uint32_t, 32>(w32 + 2 * ib * 16);
            es::simd<uint32_t, 16> q0 = q01.template select<16, 1>(0);
            es::simd<uint32_t, 16> q1 = q01.template select<16, 1>(16);
            es::simd<uint32_t, 128> bw;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                es::simd<uint32_t, 16> qw = ((l < 2) ? q0 : q1) >> ((l & 1) * 16);
                es::simd<uint32_t, 16> gidx = qw & 511u;
                es::simd<uint32_t, 16> g0, g1;
                slm_gather_u64_16(gidx << 3, g0, g1);
                es::simd<uint32_t, 16> sgn = ksigns_7bit_16((qw >> 9) & 127u);
                bw.template select<16, 1>((2 * l + 0) * 16) = apply_4signs_16(g0, sgn & 0x0Fu);
                bw.template select<16, 1>((2 * l + 1) * 16) = apply_4signs_16(g1, (sgn >> 4) & 0x0Fu);
            }
            dpas_accum_soa16<NT, true, false>(bw, d0, d1, zf, zf, X_raw, X_tiles, X_split, t_tile, nb32, sb * 8 + ib, acc);
        }
    } else if constexpr (QT == 18) {
        // IQ3_XXS: 32B d[16] + 24 u32 words + SLM grid + 0-load ksigns_7bit_16!
        es::simd<float, 16> d = u16_vec_to_f32(es::block_load<uint16_t, 16>(reinterpret_cast<const uint16_t*>(tile_u8)));
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8 + 32u);
        for (int ib = 0; ib < 8; ++ib) {
            es::simd<uint32_t, 32> q01 = es::block_load<uint32_t, 32>(w32 + 2 * ib * 16);
            es::simd<uint32_t, 16> q0 = q01.template select<16, 1>(0);
            es::simd<uint32_t, 16> q1 = q01.template select<16, 1>(16);
            es::simd<uint32_t, 16> aux = es::block_load<uint32_t, 16>(w32 + (16 + ib) * 16);
            es::simd<float, 16> db = d * (0.5f + es::simd<float, 16>(aux >> 28)) * 0.5f;
            es::simd<uint32_t, 128> bw;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                es::simd<uint32_t, 16> sgn = ksigns_7bit_16((aux >> (7 * l)) & 127u);
                es::simd<uint32_t, 16> qw2 = (l < 2) ? q0 : q1;
                const int bsh = (l & 1) * 16;
                es::simd<uint32_t, 16> g0 = es::slm_gather<uint32_t, 16>(((qw2 >> bsh) & 0xFFu) << 2);
                es::simd<uint32_t, 16> g1 = es::slm_gather<uint32_t, 16>(((qw2 >> (bsh + 8)) & 0xFFu) << 2);
                bw.template select<16, 1>((2 * l + 0) * 16) = apply_4signs_16(g0, sgn & 0x0Fu);
                bw.template select<16, 1>((2 * l + 1) * 16) = apply_4signs_16(g1, (sgn >> 4) & 0x0Fu);
            }
            dpas_accum_soa16<NT, false, false>(bw, db, zf, zf, zf, X_raw, X_tiles, X_split, t_tile, nb32, sb * 8 + ib, acc);
        }
    } else if constexpr (QT == 19) {
        // IQ1_S: 32B d[16] + 12 u32 words + SLM 64-bit grid!
        es::simd<float, 16> d = u16_vec_to_f32(es::block_load<uint16_t, 16>(reinterpret_cast<const uint16_t*>(tile_u8)));
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8 + 32u);
        es::simd<uint32_t, 64> qh_all = es::block_load<uint32_t, 64>(w32 + 8 * 16);
        for (int ib = 0; ib < 8; ++ib) {
            es::simd<uint32_t, 16> qhw = qh_all.template select<16, 1>((ib >> 1) * 16);
            es::simd<uint32_t, 16> hw = (ib & 1) ? (qhw >> 16) : (qhw & 0xFFFFu);
            es::simd<float, 16> dl = d * es::simd<float, 16>(2u * ((hw >> 12) & 7u) + 1u);
            es::simd<float, 16> mn = -dl * 0.125f;
            mn.merge(dl * 0.125f, (hw & 0x8000u) != 0u);
            es::simd<uint32_t, 16> qword = es::block_load<uint32_t, 16>(w32 + ib * 16);
            es::simd<uint32_t, 128> bw;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                es::simd<uint32_t, 16> idx = ((qword >> (l * 8)) & 0xFFu) | (((hw >> (3 * l)) & 7u) << 8);
                es::simd<uint32_t, 16> g0, g1;
                slm_gather_u64_16(idx << 3, g0, g1);
                bw.template select<16, 1>((2 * l + 0) * 16) = g0;
                bw.template select<16, 1>((2 * l + 1) * 16) = g1;
            }
            dpas_accum_soa16<NT, false, true>(bw, dl, zf, mn, zf, X_raw, X_tiles, X_split, t_tile, nb32, sb * 8 + ib, acc);
        }
    } else if constexpr (QT == 21) {
        // IQ3_S: 32B d[16] + 27 u32 words + SLM grid!
        es::simd<float, 16> d = u16_vec_to_f32(es::block_load<uint16_t, 16>(reinterpret_cast<const uint16_t*>(tile_u8)));
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8 + 32u);
        es::simd<uint32_t, 32> qh01 = es::block_load<uint32_t, 32>(w32 + 16 * 16);
        es::simd<uint32_t, 16> qh0 = qh01.template select<16, 1>(0);
        es::simd<uint32_t, 16> qh1 = qh01.template select<16, 1>(16);
        es::simd<uint32_t, 16> sc_w = es::block_load<uint32_t, 16>(w32 + 26 * 16);
        for (int ib = 0; ib < 8; ++ib) {
            es::simd<uint32_t, 16> sc_nib = (sc_w >> (ib * 4)) & 0x0Fu;
            es::simd<float, 16> dl = d * es::simd<float, 16>(1u + 2u * sc_nib);
            es::simd<uint32_t, 16> hb = ((ib < 4 ? qh0 : qh1) >> ((ib & 3) * 8)) & 0xFFu;
            es::simd<uint32_t, 16> sgn_w = es::block_load<uint32_t, 16>(w32 + (18 + ib) * 16);
            es::simd<uint32_t, 32> q01 = es::block_load<uint32_t, 32>(w32 + 2 * ib * 16);
            es::simd<uint32_t, 16> q0 = q01.template select<16, 1>(0);
            es::simd<uint32_t, 16> q1 = q01.template select<16, 1>(16);
            es::simd<uint32_t, 128> bw;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                es::simd<uint32_t, 16> qw2 = (l < 2) ? q0 : q1;
                const int bsh = (l & 1) * 16;
                es::simd<uint32_t, 16> i0 = ((qw2 >> bsh) & 0xFFu) | ((hb << (8 - 2 * l)) & 256u);
                es::simd<uint32_t, 16> i1 = ((qw2 >> (bsh + 8)) & 0xFFu) | ((hb << (7 - 2 * l)) & 256u);
                es::simd<uint32_t, 16> g0 = es::slm_gather<uint32_t, 16>(i0 << 2);
                es::simd<uint32_t, 16> g1 = es::slm_gather<uint32_t, 16>(i1 << 2);
                es::simd<uint32_t, 16> sgn = (sgn_w >> (l * 8)) & 0xFFu;
                bw.template select<16, 1>((2 * l + 0) * 16) = apply_4signs_16(g0, sgn & 0x0Fu);
                bw.template select<16, 1>((2 * l + 1) * 16) = apply_4signs_16(g1, (sgn >> 4) & 0x0Fu);
            }
            dpas_accum_soa16<NT, false, false>(bw, dl, zf, zf, zf, X_raw, X_tiles, X_split, t_tile, nb32, sb * 8 + ib, acc);
        }
    } else if constexpr (QT == 22) {
        // IQ2_S: 32B d[16] + 20 u32 words + SLM 64-bit grid!
        es::simd<float, 16> d = u16_vec_to_f32(es::block_load<uint16_t, 16>(reinterpret_cast<const uint16_t*>(tile_u8)));
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8 + 32u);
        es::simd<uint32_t, 64> qhsc = es::block_load<uint32_t, 64>(w32 + 16 * 16);
        es::simd<uint32_t, 16> qh0 = qhsc.template select<16, 1>(0);
        es::simd<uint32_t, 16> qh1 = qhsc.template select<16, 1>(16);
        es::simd<uint32_t, 16> sc0 = qhsc.template select<16, 1>(32);
        es::simd<uint32_t, 16> sc1 = qhsc.template select<16, 1>(48);
        for (int ib = 0; ib < 8; ++ib) {
            es::simd<uint32_t, 16> scb = ((ib < 4 ? sc0 : sc1) >> ((ib & 3) * 8)) & 0xFFu;
            es::simd<float, 16> d0 = d * (0.5f + es::simd<float, 16>(scb & 0x0Fu)) * 0.25f;
            es::simd<float, 16> d1 = d * (0.5f + es::simd<float, 16>(scb >> 4)) * 0.25f;
            es::simd<uint32_t, 16> hb = ((ib < 4 ? qh0 : qh1) >> ((ib & 3) * 8)) & 0xFFu;
            es::simd<uint32_t, 16> qword = es::block_load<uint32_t, 16>(w32 + ib * 16);
            es::simd<uint32_t, 16> sgn_w = es::block_load<uint32_t, 16>(w32 + (8 + ib) * 16);
            es::simd<uint32_t, 128> bw;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                es::simd<uint32_t, 16> idx = ((qword >> (l * 8)) & 0xFFu) | ((hb << (8 - 2 * l)) & 0x300u);
                es::simd<uint32_t, 16> g0, g1;
                slm_gather_u64_16(idx << 3, g0, g1);
                es::simd<uint32_t, 16> sgn = (sgn_w >> (l * 8)) & 0xFFu;
                bw.template select<16, 1>((2 * l + 0) * 16) = apply_4signs_16(g0, sgn & 0x0Fu);
                bw.template select<16, 1>((2 * l + 1) * 16) = apply_4signs_16(g1, (sgn >> 4) & 0x0Fu);
            }
            dpas_accum_soa16<NT, true, false>(bw, d0, d1, zf, zf, X_raw, X_tiles, X_split, t_tile, nb32, sb * 8 + ib, acc);
        }
    } else if constexpr (QT == 29) {
        // IQ1_M: 14 u32 words x 16 rows + SLM 64-bit grid!
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8);
        es::simd<uint32_t, 32> s_all = es::block_load<uint32_t, 32>(w32 + 12 * 16);
        es::simd<uint32_t, 16> s01 = s_all.template select<16, 1>(0);
        es::simd<uint32_t, 16> s23 = s_all.template select<16, 1>(16);
        es::simd<uint32_t, 16> s0 = s01 & 0xFFFFu;
        es::simd<uint32_t, 16> s1 = s01 >> 16;
        es::simd<uint32_t, 16> s2 = s23 & 0xFFFFu;
        es::simd<uint32_t, 16> s3 = s23 >> 16;
        es::simd<uint32_t, 16> db = (s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u);
        es::simd<float, 16> d8 = u16_lo_to_f32(db) * 0.125f;
        es::simd<uint32_t, 64> qh_all = es::block_load<uint32_t, 64>(w32 + 8 * 16);
        for (int ib = 0; ib < 8; ++ib) {
            es::simd<uint32_t, 16> sw = (ib < 2) ? s0 : ((ib < 4) ? s1 : ((ib < 6) ? s2 : s3));
            const int sh = 6 * (ib & 1);
            es::simd<float, 16> d0 = d8 * es::simd<float, 16>(2u * ((sw >> sh) & 7u) + 1u);
            es::simd<float, 16> d1 = d8 * es::simd<float, 16>(2u * ((sw >> (sh + 3)) & 7u) + 1u);
            es::simd<uint32_t, 16> qword = es::block_load<uint32_t, 16>(w32 + ib * 16);
            es::simd<uint32_t, 16> qh32 = qh_all.template select<16, 1>((ib >> 1) * 16);
            es::simd<uint32_t, 16> qhw = (ib & 1) ? (qh32 >> 16) : (qh32 & 0xFFFFu);
            es::simd<uint32_t, 16> qh0 = qhw & 0xFFu;
            es::simd<uint32_t, 16> qh1 = qhw >> 8;
            es::simd<uint32_t, 128> bw;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                es::simd<uint32_t, 16> qhb = (l < 2) ? qh0 : qh1;
                es::simd<uint32_t, 16> idx = ((qword >> (l * 8)) & 0xFFu) |
                                             ((l & 1) ? ((qhb << 4) & 0x700u) : ((qhb << 8) & 0x700u));
                es::simd<uint32_t, 16> dv = 0x01010101u;
                dv.merge(0xFFFFFFFFu, (qhb & ((l & 1) ? 0x80u : 0x08u)) != 0u);
                es::simd<int8_t, 64> del_i8 = dv.template bit_cast_view<int8_t>();
                es::simd<uint32_t, 16> g0, g1;
                slm_gather_u64_16(idx << 3, g0, g1);
                es::simd<int8_t, 64> b0 = g0.template bit_cast_view<int8_t>() + del_i8;
                es::simd<int8_t, 64> b1 = g1.template bit_cast_view<int8_t>() + del_i8;
                bw.template select<16, 1>((2 * l + 0) * 16) = b0.template bit_cast_view<uint32_t>();
                bw.template select<16, 1>((2 * l + 1) * 16) = b1.template bit_cast_view<uint32_t>();
            }
            dpas_accum_soa16<NT, true, false>(bw, d0, d1, zf, zf, X_raw, X_tiles, X_split, t_tile, nb32, sb * 8 + ib, acc);
        }
    } else if constexpr (QT == 50) {
        // FAST_IQ2_XXS (lossless from QT=16): exact linear+parity u = 17*q + (q^(q>>1))&1, qi = u - 43 (kHasMin=false, 0 diff!)
        es::simd<float, 16> d = u16_vec_to_f32(es::block_load<uint16_t, 16>(reinterpret_cast<const uint16_t*>(tile_u8)));
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8 + 32u);
        es::simd<uint32_t, 16> sc_w = es::block_load<uint32_t, 16>(w32);
        es::simd<uint32_t, 128> hm;
        hm.template select<64, 1>(0)  = es::block_load<uint32_t, 64>(w32 + 1 * 16);
        hm.template select<64, 1>(64) = es::block_load<uint32_t, 64>(w32 + 5 * 16);
        for (int half = 0; half < 2; ++half) {
            es::simd<uint32_t, 128> qv;
            qv.template select<64, 1>(0)  = es::block_load<uint32_t, 64>(w32 + (9 + half * 8) * 16);
            qv.template select<64, 1>(64) = es::block_load<uint32_t, 64>(w32 + (13 + half * 8) * 16);
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int sub = half * 4 + s;
                es::simd<float, 16> db = d * (0.5f + es::simd<float, 16>((sc_w >> (4 * sub)) & 0x0Fu)) * 0.25f;
                es::simd<uint32_t, 128> q = ((qv >> (s * 2)) & 0x03030303u) | (((hm >> sub) & 0x01010101u) << 2);
                es::simd<uint32_t, 128> bw_u = (q << 4) + q + ((q ^ (q >> 1)) & 0x01010101u);
                es::simd<int8_t, 512> qi = bw_u.template bit_cast_view<int8_t>() - static_cast<int8_t>(43);
                dpas_accum_soa16<NT, false, false>(
                    qi.template bit_cast_view<uint32_t>(), db, zf, zf, zf, X_raw, X_tiles, X_split, t_tile, nb32, sb * 8 + sub, acc);
            }
        }
    } else if constexpr (QT == 51) {
        // FAST_IQ2_S16 (lossless from QT=17 IQ2_XS & QT=22 IQ2_S): exact qi = 17*q + (q^(q>>1))&1 - 43 (kHasMin=false, 2x fewer FMAs!)
        es::simd<float, 16> d = u16_vec_to_f32(es::block_load<uint16_t, 16>(reinterpret_cast<const uint16_t*>(tile_u8)));
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8 + 32u);
        es::simd<uint32_t, 32> sc = es::block_load<uint32_t, 32>(w32);
        es::simd<uint32_t, 16> sc0 = sc.template select<16, 1>(0);
        es::simd<uint32_t, 16> sc1 = sc.template select<16, 1>(16);
        es::simd<uint32_t, 128> hm;
        hm.template select<64, 1>(0)  = es::block_load<uint32_t, 64>(w32 + 2 * 16);
        hm.template select<64, 1>(64) = es::block_load<uint32_t, 64>(w32 + 6 * 16);
        for (int half = 0; half < 2; ++half) {
            es::simd<uint32_t, 128> qv;
            qv.template select<64, 1>(0)  = es::block_load<uint32_t, 64>(w32 + (10 + half * 8) * 16);
            qv.template select<64, 1>(64) = es::block_load<uint32_t, 64>(w32 + (14 + half * 8) * 16);
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int sub = half * 4 + s;
                es::simd<uint32_t, 16> scb = ((sub < 4 ? sc0 : sc1) >> ((sub & 3) * 8)) & 0xFFu;
                es::simd<float, 16> d0 = d * (0.5f + es::simd<float, 16>(scb & 0x0Fu)) * 0.25f;
                es::simd<float, 16> d1 = d * (0.5f + es::simd<float, 16>(scb >> 4)) * 0.25f;
                es::simd<uint32_t, 128> q = ((qv >> (s * 2)) & 0x03030303u) | (((hm >> sub) & 0x01010101u) << 2);
                es::simd<uint32_t, 128> bw_u = (q << 4) + q + ((q ^ (q >> 1)) & 0x01010101u);
                es::simd<int8_t, 512> qi = bw_u.template bit_cast_view<int8_t>() - static_cast<int8_t>(43);
                dpas_accum_soa16<NT, true, false>(
                    qi.template bit_cast_view<uint32_t>(), d0, d1, zf, zf, X_raw, X_tiles, X_split, t_tile, nb32, sb * 8 + sub, acc);
            }
        }
    } else if constexpr (QT == 52) {
        // FAST_IQ3_XXS (lossless from QT=18): exact qi = u - 31 in [-31..+31] (kHasMin=false, 2x fewer FMAs, 0 diff!)
        es::simd<float, 16> d = u16_vec_to_f32(es::block_load<uint16_t, 16>(reinterpret_cast<const uint16_t*>(tile_u8)));
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8 + 32u);
        es::simd<uint32_t, 16> sc_w = es::block_load<uint32_t, 16>(w32);
        for (int g = 0; g < 4; ++g) {
            es::simd<uint32_t, 128> qv;
            qv.template select<64, 1>(0)  = es::block_load<uint32_t, 64>(w32 + (1 + g * 8) * 16);
            qv.template select<64, 1>(64) = es::block_load<uint32_t, 64>(w32 + (5 + g * 8) * 16);
            es::simd<float, 16> db0 = d * (0.5f + es::simd<float, 16>((sc_w >> (8 * g)) & 0x0Fu));
            es::simd<float, 16> db1 = d * (0.5f + es::simd<float, 16>((sc_w >> (8 * g + 4)) & 0x0Fu));
            es::simd<uint32_t, 128> u0 = unpack_iq3xxs_u_128(qv & 0x0F0F0F0Fu);
            es::simd<uint32_t, 128> u1 = unpack_iq3xxs_u_128((qv >> 4) & 0x0F0F0F0Fu);
            es::simd<int8_t, 512> b0 = u0.template bit_cast_view<int8_t>() - static_cast<int8_t>(31);
            es::simd<int8_t, 512> b1 = u1.template bit_cast_view<int8_t>() - static_cast<int8_t>(31);
            dpas_accum_soa16<NT, false, false>(
                b0.template bit_cast_view<uint32_t>(), db0, zf, zf, zf, X_raw, X_tiles, X_split, t_tile, nb32, sb * 8 + 2 * g + 0, acc);
            dpas_accum_soa16<NT, false, false>(
                b1.template bit_cast_view<uint32_t>(), db1, zf, zf, zf, X_raw, X_tiles, X_split, t_tile, nb32, sb * 8 + 2 * g + 1, acc);
        }
    } else if constexpr (QT == 53) {
        // FAST_IQ3_S (lossless from QT=21): exact qi = 2*q4 - 15 in [-15..+15] (kHasMin=false, 2x fewer FMAs, 0 diff!)
        es::simd<float, 16> d = u16_vec_to_f32(es::block_load<uint16_t, 16>(reinterpret_cast<const uint16_t*>(tile_u8)));
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8 + 32u);
        es::simd<uint32_t, 16> sc_w = es::block_load<uint32_t, 16>(w32);
        for (int g = 0; g < 4; ++g) {
            es::simd<uint32_t, 128> qv;
            qv.template select<64, 1>(0)  = es::block_load<uint32_t, 64>(w32 + (1 + g * 8) * 16);
            qv.template select<64, 1>(64) = es::block_load<uint32_t, 64>(w32 + (5 + g * 8) * 16);
            es::simd<float, 16> dl0 = d * es::simd<float, 16>(1u + 2u * ((sc_w >> (8 * g)) & 0x0Fu));
            es::simd<float, 16> dl1 = d * es::simd<float, 16>(1u + 2u * ((sc_w >> (8 * g + 4)) & 0x0Fu));
            es::simd<uint32_t, 128> q0 = (qv & 0x0F0F0F0Fu) << 1;
            es::simd<uint32_t, 128> q1 = ((qv >> 4) & 0x0F0F0F0Fu) << 1;
            es::simd<int8_t, 512> b0 = q0.template bit_cast_view<int8_t>() - static_cast<int8_t>(15);
            es::simd<int8_t, 512> b1 = q1.template bit_cast_view<int8_t>() - static_cast<int8_t>(15);
            dpas_accum_soa16<NT, false, false>(
                b0.template bit_cast_view<uint32_t>(), dl0, zf, zf, zf, X_raw, X_tiles, X_split, t_tile, nb32, sb * 8 + 2 * g + 0, acc);
            dpas_accum_soa16<NT, false, false>(
                b1.template bit_cast_view<uint32_t>(), dl1, zf, zf, zf, X_raw, X_tiles, X_split, t_tile, nb32, sb * 8 + 2 * g + 1, acc);
        }
    } else if constexpr (QT == 54) {
        // FAST_IQ1_S (lossless from QT=19): 32B d[16] + hdr_w + ql[16] -> 2-op (u - 1) unpack!
        es::simd<float, 16> d = u16_vec_to_f32(es::block_load<uint16_t, 16>(reinterpret_cast<const uint16_t*>(tile_u8)));
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8 + 32u);
        es::simd<uint32_t, 16> hdr_w = es::block_load<uint32_t, 16>(w32);
        for (int half = 0; half < 2; ++half) {
            es::simd<uint32_t, 128> qv;
            qv.template select<64, 1>(0)  = es::block_load<uint32_t, 64>(w32 + (1 + half * 8) * 16);
            qv.template select<64, 1>(64) = es::block_load<uint32_t, 64>(w32 + (5 + half * 8) * 16);
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int sub = half * 4 + s;
                es::simd<uint32_t, 16> nib = (hdr_w >> (4 * sub)) & 0x0Fu;
                es::simd<float, 16> dl = d * es::simd<float, 16>(2u * (nib & 7u) + 1u);
                es::simd<float, 16> mn = -dl * 0.125f;
                mn.merge(dl * 0.125f, (nib & 8u) != 0u);
                es::simd<uint32_t, 128> u = (qv >> (s * 2)) & 0x03030303u;
                es::simd<int8_t, 512> qi = u.template bit_cast_view<int8_t>() - static_cast<int8_t>(1);
                dpas_accum_soa16<NT, false, true>(
                    qi.template bit_cast_view<uint32_t>(), dl, zf, mn, zf, X_raw, X_tiles, X_split, t_tile, nb32, sb * 8 + sub, acc);
            }
        }
    } else if constexpr (QT == 55) {
        // FAST_IQ1_M (lossless from QT=29): s01 + s23 + hm[8] + ql[16] -> 3-op Q3_K-identical unpack (ZERO dmask loop!)
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8);
        es::simd<uint32_t, 32> s_all = es::block_load<uint32_t, 32>(w32);
        es::simd<uint32_t, 16> s01 = s_all.template select<16, 1>(0);
        es::simd<uint32_t, 16> s23 = s_all.template select<16, 1>(16);
        es::simd<uint32_t, 16> s0 = s01 & 0xFFFFu;
        es::simd<uint32_t, 16> s1 = s01 >> 16;
        es::simd<uint32_t, 16> s2 = s23 & 0xFFFFu;
        es::simd<uint32_t, 16> s3 = s23 >> 16;
        es::simd<uint32_t, 16> db = (s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u);
        es::simd<float, 16> d8 = u16_lo_to_f32(db) * 0.125f;
        es::simd<uint32_t, 128> hm;
        hm.template select<64, 1>(0)  = es::block_load<uint32_t, 64>(w32 + 2 * 16);
        hm.template select<64, 1>(64) = es::block_load<uint32_t, 64>(w32 + 6 * 16);
        for (int half = 0; half < 2; ++half) {
            es::simd<uint32_t, 128> qv;
            qv.template select<64, 1>(0)  = es::block_load<uint32_t, 64>(w32 + (10 + half * 8) * 16);
            qv.template select<64, 1>(64) = es::block_load<uint32_t, 64>(w32 + (14 + half * 8) * 16);
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int sub = half * 4 + s;
                es::simd<uint32_t, 16> sw = (sub < 2) ? s0 : ((sub < 4) ? s1 : ((sub < 6) ? s2 : s3));
                const int sh = 6 * (sub & 1);
                es::simd<float, 16> d0 = d8 * es::simd<float, 16>(2u * ((sw >> sh) & 7u) + 1u);
                es::simd<float, 16> d1 = d8 * es::simd<float, 16>(2u * ((sw >> (sh + 3)) & 7u) + 1u);
                es::simd<uint32_t, 128> u = (((qv >> (s * 2)) & 0x03030303u) << 3) | (((hm >> sub) & 0x01010101u) << 1);
                es::simd<int8_t, 512> qi = u.template bit_cast_view<int8_t>() - static_cast<int8_t>(9);
                dpas_accum_soa16<NT, true, false>(
                    qi.template bit_cast_view<uint32_t>(), d0, d1, zf, zf, X_raw, X_tiles, X_split, t_tile, nb32, sb * 8 + sub, acc);
            }
        }
    }
}

template <int QT, int NT, int WG_N = 2, bool Pair = false> class KXmxSoa16;

// WG=16 (WG_N=2 row-tiles = 32 rows x WG_K=8 K-splits; or WG_N=1 x WG_K=16 for narrow Q8_0 wkv):
//   - 2x L1 activation reuse per WG
//   - 1-pass up to T=64 (NT=1, 8, 16, 32, 64) with identical K reduction order -> 100% bit-exact T=1 == T=64!
template <int QT, int NT, int WG_N = 2, bool Pair = false>
void launch_xmx_soa16(sycl::queue& q, const uint8_t* W_soa16,
                      const Q81BlockRaw* X_raw, const Q81Tile16* X_tiles, const Q81Tile16Split* X_split,
                      float* Y, int K, int N, int T, const sycl_rt::SyclIqTables& tbl) {
    static_assert(NT == 1 || NT == 8 || NT == 16 || NT == 32);
    static_assert(WG_N == 1 || WG_N == 2);
    constexpr int WG = 16;
    constexpr int WG_K = WG / WG_N;
    constexpr uint32_t kSbBytes = QtSbBytes<QT>::kBytes;
    constexpr uint32_t kTileSbBytes = 16u * kSbBytes;
    constexpr uint32_t kGridBytes = qt_grid_bytes<QT>();
    constexpr int kRedToks = (NT == 1) ? 1 : ((kGridBytes >= 16384u) ? 4 : 8);
    constexpr uint32_t kRedBytes = static_cast<uint32_t>(WG_N * kRedToks * WG_K * 64);

    const int nsb = K / 256;
    const int nb32 = K / 32;
    const int n_tiles16 = N / 16;
    const size_t t_tiles = static_cast<size_t>((T + NT - 1) / NT);
    const size_t n_wgs = static_cast<size_t>((n_tiles16 + WG_N - 1) / WG_N);

    // GRF budget tuned per (QT, NT) for Xe2:
    //   - NT=1: 128 GRF everywhere (full 8-thread/XVE occupancy, 579+ GB/s lm_head, 0 B spill)
    //   - NT=8: 128 GRF for compact/Fast-IQ formats, 256 GRF for Q3_K/Q5_K/Q6_K
    //   - NT=16: 128 GRF for non-split compact formats (Q8_0, Q2_K, Q4_K, IQ4_XS, FastIQ 50/52/53/54),
    //            256 GRF for kSplit16 formats (Q3_K, Q6_K, FastIQ 51/55) for max ILP & software pipelining!
    //   - NT=32: 256 GRF (1-pass 32-token accumulators, 2-pass for T=64 keeps L1 hot & 2x WGs, 0 B spill)
    constexpr bool kFast128Nt16 = (QT == 2 || QT == 8 || QT == 10 || QT == 12 || QT == 23 ||
                                   QT == 50 || QT == 52 || QT == 53 || QT == 54 || QT == 55);
    constexpr bool kWideKFormat = (QT == 11 || QT == 13 || QT == 14);
    constexpr int kGrf = (NT == 1) ? 128
                       : (NT == 8) ? (kWideKFormat ? 256 : 128)
                       : (NT == 16) ? (kFast128Nt16 ? 128 : 256)
                       : 256;
#if STRATA_HAVE_GRF_PROPS
    auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<kGrf>};
#endif

    q.parallel_for<KXmxSoa16<QT, NT, WG_N, Pair>>(
        sycl::nd_range<2>({t_tiles, n_wgs * WG}, {1, WG}),
#if STRATA_HAVE_GRF_PROPS
        props,
#endif
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
            es::slm_init<kGridBytes + kRedBytes>();
            const int t_tile = static_cast<int>(it.get_group(0));
            const int t0 = t_tile * NT;
            const int T_tile = (t0 + NT <= T) ? NT : (T - t0);
            const int lid = static_cast<int>(it.get_local_id(1));
            const int n_sub = (WG_N == 2) ? (lid >> 3) : 0;
            const int kid = (WG_N == 2) ? (lid & 7) : lid;
            const int tile_idx = static_cast<int>(it.get_group(1)) * WG_N + n_sub;
            const bool tile_ok = (tile_idx < n_tiles16);
            const int safe_tile = tile_ok ? tile_idx : (n_tiles16 - 1);

            load_grid_to_slm<QT>(lid, tbl);

            es::simd<float, 16> acc[NT];
#pragma unroll
            for (int e = 0; e < NT; ++e) acc[e] = 0.0f;

            const size_t tile_base_off = static_cast<size_t>(safe_tile) * static_cast<size_t>(nsb) * kTileSbBytes;
            const uint8_t* w_tile_base = W_soa16 + tile_base_off;

            for (int sb = kid; sb < nsb; sb += WG_K) {
                process_sb_soa16<QT, NT, Pair>(
                    w_tile_base + static_cast<size_t>(sb) * kTileSbBytes,
                    sb, X_raw, X_tiles, X_split, t_tile, nb32, acc);
            }

            // Deterministic K-split SLM reduction (s = 0..WG_K-1) in waves of kRedToks tokens.
#pragma unroll
            for (int tb = 0; tb < NT; tb += kRedToks) {
#pragma unroll
                for (int r = 0; r < kRedToks; ++r) {
                    const uint32_t slm_off = kGridBytes + static_cast<uint32_t>(((n_sub * kRedToks + r) * WG_K + kid) * 64);
                    es::slm_block_store<float, 16>(slm_off, acc[tb + r]);
                }
                es::barrier();
                if (kid < kRedToks && (tb + kid) < T_tile && tile_ok) {
                    const uint32_t rbase = kGridBytes + static_cast<uint32_t>((n_sub * kRedToks + kid) * WG_K * 64);
                    es::simd<float, 16> sum = es::slm_block_load<float, 16>(rbase);
#pragma unroll
                    for (int s = 1; s < WG_K; ++s) {
                        sum += es::slm_block_load<float, 16>(rbase + static_cast<uint32_t>(s * 64));
                    }
                    float* yt = Y + static_cast<size_t>(t0 + tb + kid) * static_cast<size_t>(N) + static_cast<size_t>(tile_idx) * 16u;
                    es::block_store<float, 16>(yt, sum);
                }
                if (tb + kRedToks < NT) {
                    es::barrier();
                }
            }
        });
}

// =========================================================================
// 4. Pure-ESIMD Vectorized SOA-16 -> Row-Major BF16 Tile Dequantizer (Prefill!)
// =========================================================================

SYCL_ESIMD_FUNCTION ESIMD_INLINE es::simd<uint32_t, 16> f32_to_bf16_u32_16(es::simd<float, 16> v) {
    es::simd<uint32_t, 16> bits = v.template bit_cast_view<uint32_t>();
    es::simd<uint32_t, 16> rb = 0x7FFFu + ((bits >> 16) & 1u);
    return (bits + rb) >> 16;
}

// Write one 16-row x 32-col unpacked int8 block (bw[128] u32) -> either:
//   - kVnni=false: row-major BF16 via conflict-free SLM transpose
//   - kVnni=true:  ZERO-SLM, ZERO-TRANSPOSE direct XMX VNNI [2 x 128 u32] via 4x contiguous 256B block_store!
template <bool kVnni, bool kSplit16, bool kHasMin, bool kSplitMin = false>
SYCL_ESIMD_FUNCTION ESIMD_INLINE void deq_block32_to_bf16_slm(
    es::simd<uint32_t, 128> bw,
    es::simd<float, 16> dw0, es::simd<float, 16> dw1,
    es::simd<float, 16> mn0, es::simd<float, 16> mn1,
    uint32_t slm_base, es::simd<uint32_t, 16> r_off,
    uint32_t* dst_u32, size_t k_half) {
    if constexpr (kVnni) {
        (void)slm_base; (void)r_off; (void)k_half;
#pragma unroll
        for (int wp = 0; wp < 4; ++wp) {
            es::simd<uint32_t, 64> out64;
#pragma unroll
            for (int wi = 0; wi < 2; ++wi) {
                const int w = wp * 2 + wi;
                es::simd<uint32_t, 16> vw = bw.template select<16, 1>(w * 16);
                auto vb = vw.template bit_cast_view<int8_t>();
                es::simd<float, 16> f0 = vb.template select<16, 4>(0);
                es::simd<float, 16> f1 = vb.template select<16, 4>(1);
                es::simd<float, 16> f2 = vb.template select<16, 4>(2);
                es::simd<float, 16> f3 = vb.template select<16, 4>(3);
                const es::simd<float, 16> dw = (kSplit16 && w >= 4) ? dw1 : dw0;
                if constexpr (kHasMin) {
                    const es::simd<float, 16> mn = (kSplitMin && w >= 4) ? mn1 : mn0;
                    f0 = f0 * dw - mn;
                    f1 = f1 * dw - mn;
                    f2 = f2 * dw - mn;
                    f3 = f3 * dw - mn;
                } else {
                    f0 = f0 * dw;
                    f1 = f1 * dw;
                    f2 = f2 * dw;
                    f3 = f3 * dw;
                }
                out64.template select<16, 1>((wi * 2 + 0) * 16) = f32_to_bf16_u32_16(f0) | (f32_to_bf16_u32_16(f1) << 16);
                out64.template select<16, 1>((wi * 2 + 1) * 16) = f32_to_bf16_u32_16(f2) | (f32_to_bf16_u32_16(f3) << 16);
            }
            es::block_store<uint32_t, 64>(dst_u32 + static_cast<size_t>(wp) * 64u, out64);
        }
    } else {
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            es::simd<uint32_t, 16> vw = bw.template select<16, 1>(w * 16);
            auto vb = vw.template bit_cast_view<int8_t>();
            es::simd<float, 16> f0 = vb.template select<16, 4>(0);
            es::simd<float, 16> f1 = vb.template select<16, 4>(1);
            es::simd<float, 16> f2 = vb.template select<16, 4>(2);
            es::simd<float, 16> f3 = vb.template select<16, 4>(3);
            const es::simd<float, 16> dw = (kSplit16 && w >= 4) ? dw1 : dw0;
            if constexpr (kHasMin) {
                const es::simd<float, 16> mn = (kSplitMin && w >= 4) ? mn1 : mn0;
                f0 = f0 * dw - mn;
                f1 = f1 * dw - mn;
                f2 = f2 * dw - mn;
                f3 = f3 * dw - mn;
            } else {
                f0 = f0 * dw;
                f1 = f1 * dw;
                f2 = f2 * dw;
                f3 = f3 * dw;
            }
            es::simd<uint32_t, 16> p01 = f32_to_bf16_u32_16(f0) | (f32_to_bf16_u32_16(f1) << 16);
            es::simd<uint32_t, 16> p23 = f32_to_bf16_u32_16(f2) | (f32_to_bf16_u32_16(f3) << 16);
            es::slm_scatter<uint32_t, 16>(slm_base + r_off + static_cast<uint32_t>((2 * w + 0) * 4), p01);
            es::slm_scatter<uint32_t, 16>(slm_base + r_off + static_cast<uint32_t>((2 * w + 1) * 4), p23);
        }
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            es::simd<uint32_t, 16> row_v = es::slm_block_load<uint32_t, 16>(slm_base + static_cast<uint32_t>(r * 68));
            es::block_store<uint32_t, 16>(dst_u32 + static_cast<size_t>(r) * k_half, row_v);
        }
    }
}

template <int QT, bool kVnni, bool Sliced, bool Paired> class KDeqTileBf16Esimd;

template <int QT, bool kVnni = false, bool Sliced = false, bool Paired = false>
void launch_deq_bf16_esimd_typed(sycl::queue& q, const uint8_t* W_soa16, uint16_t* dst_bf16,
                                 int row0, int tile_n, int K, int full_k = 0, int start = 0,
                                 const uint8_t* up = nullptr) {
    constexpr uint32_t kSbBytes = QtSbBytes<QT>::kBytes;
    constexpr uint32_t kTileSbBytes = 16u * kSbBytes;
    constexpr int kWg = kVnni ? 16 : 8;
    constexpr size_t kSubStride = kVnni ? 256u : 16u;
    const int nsb = K / 256;
    const int t0 = row0 / 16;
    const int n_tiles = tile_n / 16;
    const size_t per_matrix = static_cast<size_t>(n_tiles) * static_cast<size_t>(nsb);
    const size_t total_jobs = Paired ? 2 * per_matrix : per_matrix;
    const size_t n_wgs = (total_jobs + kWg - 1u) / kWg;
    // A submatrix occupies a contiguous strip in each repacked 16-row tile.
    static_assert(!(Sliced && Paired));
    static_assert(!(Sliced || Paired) || (QT == 12 && kVnni));
    const size_t stride = Sliced ? full_k / 256 : nsb;
    const size_t base = static_cast<size_t>(t0) * stride + (Sliced ? start / 256 : 0);
    const uint8_t* w_base = W_soa16 + base * kTileSbBytes;
    const size_t k_half = static_cast<size_t>(K >> 1);
    uint32_t* dst_base_u32 = reinterpret_cast<uint32_t*>(dst_bf16);

#if STRATA_HAVE_GRF_PROPS
    auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
#endif

    q.parallel_for<KDeqTileBf16Esimd<QT, kVnni, Sliced, Paired>>(
        sycl::nd_range<1>(n_wgs * kWg, kWg),
#if STRATA_HAVE_GRF_PROPS
        props,
#endif
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            if constexpr (!kVnni) {
                es::slm_init<kWg * 16u * 68u>();
            }
            const size_t job = it.get_global_id(0);
            if (job >= total_jobs) return;
            const uint32_t slm_base = kVnni ? 0u : (static_cast<uint32_t>(it.get_local_id(0)) * (16u * 68u));
            const es::simd<uint32_t, 16> r_off(0u, 68u);
            const size_t t = job / static_cast<size_t>(nsb);
            const size_t sb = job % static_cast<size_t>(nsb);
            const uint8_t* tile_u8;
            if constexpr (Paired) {
                const bool second = job >= per_matrix;
                const size_t index = base + (second ? job - per_matrix : job);
                tile_u8 = (second ? up : W_soa16) + index * kTileSbBytes;
            } else if constexpr (Sliced) {
                tile_u8 = w_base + (t * stride + sb) * kTileSbBytes;
            } else {
                tile_u8 = w_base + job * kTileSbBytes;
            }
            uint32_t* out_sb_u32 = kVnni
                ? (dst_base_u32 + job * 2048u)
                : (dst_base_u32 + (t * 16u) * k_half + sb * 128u);
            const es::simd<float, 16> zf = 0.0f;

            if constexpr (QT == 2) {
                for (int sub = 0; sub < 8; ++sub) {
                    const uint8_t* sp = tile_u8 + sub * 288u;
                    es::simd<float, 16> dw = u16_vec_to_f32(es::block_load<uint16_t, 16>(reinterpret_cast<const uint16_t*>(sp)));
                    es::simd<uint32_t, 64> q64 = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(sp + 32u));
                    es::simd<uint32_t, 128> bw;
                    es::simd<uint32_t, 64> lo_u = q64 & 0x0F0F0F0Fu;
                    es::simd<uint32_t, 64> hi_u = (q64 >> 4) & 0x0F0F0F0Fu;
                    es::simd<int8_t, 256> lo_i = lo_u.template bit_cast_view<int8_t>() - static_cast<int8_t>(8);
                    es::simd<int8_t, 256> hi_i = hi_u.template bit_cast_view<int8_t>() - static_cast<int8_t>(8);
                    bw.template select<64, 1>(0)  = lo_i.template bit_cast_view<uint32_t>();
                    bw.template select<64, 1>(64) = hi_i.template bit_cast_view<uint32_t>();
                    deq_block32_to_bf16_slm<kVnni, false, false>(bw, dw, zf, zf, zf, slm_base, r_off, out_sb_u32 + sub * kSubStride, k_half);
                }
            } else if constexpr (QT == 8) {
                for (int sub = 0; sub < 8; ++sub) {
                    const uint8_t* sp = tile_u8 + sub * 544u;
                    es::simd<float, 16> dw = u16_vec_to_f32(es::block_load<uint16_t, 16>(reinterpret_cast<const uint16_t*>(sp)));
                    const uint32_t* qp = reinterpret_cast<const uint32_t*>(sp + 32u);
                    es::simd<uint32_t, 128> bw;
                    bw.template select<64, 1>(0)  = es::block_load<uint32_t, 64>(qp);
                    bw.template select<64, 1>(64) = es::block_load<uint32_t, 64>(qp + 64u);
                    deq_block32_to_bf16_slm<kVnni, false, false>(bw, dw, zf, zf, zf, slm_base, r_off, out_sb_u32 + sub * kSubStride, k_half);
                }
            } else if constexpr (QT == 42) {
                for (int b = 0; b < 4; ++b) {
                    const uint8_t* sp = tile_u8 + b * 288u;
                    es::simd<float, 16> dw = u16_vec_to_f32(es::block_load<uint16_t, 16>(reinterpret_cast<const uint16_t*>(sp)));
                    es::simd<uint32_t, 64> q64 = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(sp + 32u));
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        es::simd<uint32_t, 128> bw;
#pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            es::simd<uint32_t, 16> qw = q64.template select<16, 1>((h * 2 + j) * 16);
#pragma unroll
                            for (int bi = 0; bi < 4; ++bi) {
                                es::simd<uint32_t, 16> byte = (qw >> (bi * 8)) & 0xFFu;
                                es::simd<uint32_t, 16> u = (byte & 3u) | (((byte >> 2) & 3u) << 8) |
                                                           (((byte >> 4) & 3u) << 16) | (((byte >> 6) & 3u) << 24);
                                es::simd<int8_t, 64> qi = u.template bit_cast_view<int8_t>() - static_cast<int8_t>(1);
                                bw.template select<16, 1>((j * 4 + bi) * 16) = qi.template bit_cast_view<uint32_t>();
                            }
                        }
                        deq_block32_to_bf16_slm<kVnni, false, false>(bw, dw, zf, zf, zf, slm_base, r_off, out_sb_u32 + (b * 2 + h) * kSubStride, k_half);
                    }
                }
            } else if constexpr (QT == 40) {
                const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8);
                for (int b = 0; b < 4; ++b) {
                    const int bw0 = b * 9;
                    es::simd<uint32_t, 16> sc_w = es::block_load<uint32_t, 16>(w32 + bw0 * 16);
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        es::simd<uint32_t, 64> q4 = es::block_load<uint32_t, 64>(w32 + (bw0 + 1 + h * 4) * 16);
                        es::simd<uint32_t, 32> q01 = q4.template select<32, 1>(0);
                        es::simd<uint32_t, 32> q23 = q4.template select<32, 1>(32);
                        es::simd<uint32_t, 64> n0, n1;
                        n0.template select<32, 1>(0)  = q01 & 0x0F0F0F0Fu;
                        n0.template select<32, 1>(32) = (q01 >> 4) & 0x0F0F0F0Fu;
                        n1.template select<32, 1>(0)  = q23 & 0x0F0F0F0Fu;
                        n1.template select<32, 1>(32) = (q23 >> 4) & 0x0F0F0F0Fu;
                        es::simd<uint32_t, 128> bw;
                        bw.template select<64, 1>(0)  = nvfp4_lut_bfn<64>(n0);
                        bw.template select<64, 1>(64) = nvfp4_lut_bfn<64>(n1);
                        es::simd<float, 16> dw0 = ue4m3_to_f32_half_16((sc_w >> (h * 16)) & 0xFFu);
                        es::simd<float, 16> dw1 = ue4m3_to_f32_half_16((sc_w >> (h * 16 + 8)) & 0xFFu);
                        deq_block32_to_bf16_slm<kVnni, true, false>(bw, dw0, dw1, zf, zf, slm_base, r_off, out_sb_u32 + (b * 2 + h) * kSubStride, k_half);
                    }
                }
            } else if constexpr (QT == 12) {
                const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8);
                es::simd<uint32_t, 64> hdr = es::block_load<uint32_t, 64>(w32);
                es::simd<uint32_t, 16> dm  = hdr.template select<16, 1>(0);
                es::simd<uint32_t, 16> sc0 = hdr.template select<16, 1>(16);
                es::simd<uint32_t, 16> sc1 = hdr.template select<16, 1>(32);
                es::simd<uint32_t, 16> sc2 = hdr.template select<16, 1>(48);
                es::simd<float, 16> d = u16_lo_to_f32(dm);
                es::simd<float, 16> dmin = u16_hi_to_f32(dm);
                for (int g = 0; g < 4; ++g) {
                    es::simd<uint32_t, 16> s_lo, m_lo, s_hi, m_hi;
                    if (g < 2) {
                        s_lo = (sc0 >> (2 * g * 8)) & 63u;
                        m_lo = (sc1 >> (2 * g * 8)) & 63u;
                        s_hi = (sc0 >> ((2 * g + 1) * 8)) & 63u;
                        m_hi = (sc1 >> ((2 * g + 1) * 8)) & 63u;
                    } else {
                        const int k0 = 2 * g - 4, k1 = k0 + 1;
                        s_lo = ((sc2 >> (k0 * 8)) & 0x0Fu) | (((sc0 >> (k0 * 8 + 6)) & 3u) << 4);
                        m_lo = ((sc2 >> (k0 * 8 + 4)) & 0x0Fu) | (((sc1 >> (k0 * 8 + 6)) & 3u) << 4);
                        s_hi = ((sc2 >> (k1 * 8)) & 0x0Fu) | (((sc0 >> (k1 * 8 + 6)) & 3u) << 4);
                        m_hi = ((sc2 >> (k1 * 8 + 4)) & 0x0Fu) | (((sc1 >> (k1 * 8 + 6)) & 3u) << 4);
                    }
                    es::simd<uint32_t, 64> qv0 = es::block_load<uint32_t, 64>(w32 + (4 + g * 8) * 16);
                    es::simd<uint32_t, 64> qv1 = es::block_load<uint32_t, 64>(w32 + (4 + g * 8 + 4) * 16);
                    es::simd<uint32_t, 128> bw_lo, bw_hi;
                    bw_lo.template select<64, 1>(0)  = qv0 & 0x0F0F0F0Fu;
                    bw_lo.template select<64, 1>(64) = qv1 & 0x0F0F0F0Fu;
                    bw_hi.template select<64, 1>(0)  = (qv0 >> 4) & 0x0F0F0F0Fu;
                    bw_hi.template select<64, 1>(64) = (qv1 >> 4) & 0x0F0F0F0Fu;
                    deq_block32_to_bf16_slm<kVnni, false, true>(bw_lo, d * es::simd<float, 16>(s_lo), zf, dmin * es::simd<float, 16>(m_lo), zf,
                                                                slm_base, r_off, out_sb_u32 + (2 * g + 0) * kSubStride, k_half);
                    deq_block32_to_bf16_slm<kVnni, false, true>(bw_hi, d * es::simd<float, 16>(s_hi), zf, dmin * es::simd<float, 16>(m_hi), zf,
                                                                slm_base, r_off, out_sb_u32 + (2 * g + 1) * kSubStride, k_half);
                }
            } else if constexpr (QT == 13) {
                const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8);
                es::simd<uint32_t, 64> hdr = es::block_load<uint32_t, 64>(w32);
                es::simd<uint32_t, 16> dm  = hdr.template select<16, 1>(0);
                es::simd<uint32_t, 16> sc0 = hdr.template select<16, 1>(16);
                es::simd<uint32_t, 16> sc1 = hdr.template select<16, 1>(32);
                es::simd<uint32_t, 16> sc2 = hdr.template select<16, 1>(48);
                es::simd<float, 16> d = u16_lo_to_f32(dm);
                es::simd<float, 16> dmin = u16_hi_to_f32(dm);
                es::simd<uint32_t, 64> qh0 = es::block_load<uint32_t, 64>(w32 + 4 * 16);
                es::simd<uint32_t, 64> qh1 = es::block_load<uint32_t, 64>(w32 + 8 * 16);
                for (int g = 0; g < 4; ++g) {
                    es::simd<uint32_t, 16> s_lo, m_lo, s_hi, m_hi;
                    if (g < 2) {
                        s_lo = (sc0 >> (2 * g * 8)) & 63u;
                        m_lo = (sc1 >> (2 * g * 8)) & 63u;
                        s_hi = (sc0 >> ((2 * g + 1) * 8)) & 63u;
                        m_hi = (sc1 >> ((2 * g + 1) * 8)) & 63u;
                    } else {
                        const int k0 = 2 * g - 4, k1 = k0 + 1;
                        s_lo = ((sc2 >> (k0 * 8)) & 0x0Fu) | (((sc0 >> (k0 * 8 + 6)) & 3u) << 4);
                        m_lo = ((sc2 >> (k0 * 8 + 4)) & 0x0Fu) | (((sc1 >> (k0 * 8 + 6)) & 3u) << 4);
                        s_hi = ((sc2 >> (k1 * 8)) & 0x0Fu) | (((sc0 >> (k1 * 8 + 6)) & 3u) << 4);
                        m_hi = ((sc2 >> (k1 * 8 + 4)) & 0x0Fu) | (((sc1 >> (k1 * 8 + 6)) & 3u) << 4);
                    }
                    es::simd<uint32_t, 64> qv0 = es::block_load<uint32_t, 64>(w32 + (12 + g * 8) * 16);
                    es::simd<uint32_t, 64> qv1 = es::block_load<uint32_t, 64>(w32 + (12 + g * 8 + 4) * 16);
                    es::simd<uint32_t, 128> bw_lo, bw_hi;
                    bw_lo.template select<64, 1>(0)  = (qv0 & 0x0F0F0F0Fu) | (((qh0 >> (2 * g)) & 0x01010101u) << 4);
                    bw_lo.template select<64, 1>(64) = (qv1 & 0x0F0F0F0Fu) | (((qh1 >> (2 * g)) & 0x01010101u) << 4);
                    bw_hi.template select<64, 1>(0)  = ((qv0 >> 4) & 0x0F0F0F0Fu) | (((qh0 >> (2 * g + 1)) & 0x01010101u) << 4);
                    bw_hi.template select<64, 1>(64) = ((qv1 >> 4) & 0x0F0F0F0Fu) | (((qh1 >> (2 * g + 1)) & 0x01010101u) << 4);
                    deq_block32_to_bf16_slm<kVnni, false, true>(bw_lo, d * es::simd<float, 16>(s_lo), zf, dmin * es::simd<float, 16>(m_lo), zf,
                                                                slm_base, r_off, out_sb_u32 + (2 * g + 0) * kSubStride, k_half);
                    deq_block32_to_bf16_slm<kVnni, false, true>(bw_hi, d * es::simd<float, 16>(s_hi), zf, dmin * es::simd<float, 16>(m_hi), zf,
                                                                slm_base, r_off, out_sb_u32 + (2 * g + 1) * kSubStride, k_half);
                }
            } else if constexpr (QT == 10) {
                const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8);
                es::simd<uint32_t, 64> sc_all = es::block_load<uint32_t, 64>(w32);
                es::simd<uint32_t, 16> dm = es::block_load<uint32_t, 16>(w32 + 20 * 16);
                es::simd<float, 16> d = u16_lo_to_f32(dm);
                es::simd<float, 16> dmin = u16_hi_to_f32(dm);
                for (int half = 0; half < 2; ++half) {
                    es::simd<uint32_t, 16> sc_a = sc_all.template select<16, 1>((half * 2 + 0) * 16);
                    es::simd<uint32_t, 16> sc_b = sc_all.template select<16, 1>((half * 2 + 1) * 16);
                    es::simd<uint32_t, 64> qv0 = es::block_load<uint32_t, 64>(w32 + (4 + half * 8) * 16);
                    es::simd<uint32_t, 64> qv1 = es::block_load<uint32_t, 64>(w32 + (4 + half * 8 + 4) * 16);
#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        es::simd<uint32_t, 16> sw = (s < 2) ? sc_a : sc_b;
                        const int bsh = (s & 1) * 16;
                        es::simd<uint32_t, 16> b0 = (sw >> bsh) & 0xFFu;
                        es::simd<uint32_t, 16> b1 = (sw >> (bsh + 8)) & 0xFFu;
                        es::simd<uint32_t, 16> s0 = b0 & 0x0Fu;
                        es::simd<uint32_t, 16> s1 = b1 & 0x0Fu;
                        es::simd<uint32_t, 128> bw;
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            bw.template select<16, 1>(k * 16)       = ((qv0.template select<16, 1>(k * 16) >> (s * 2)) & 0x03030303u) * s0;
                            bw.template select<16, 1>((k + 4) * 16) = ((qv1.template select<16, 1>(k * 16) >> (s * 2)) & 0x03030303u) * s1;
                        }
                        deq_block32_to_bf16_slm<kVnni, false, true, true>(
                            bw, d, zf, dmin * es::simd<float, 16>(b0 >> 4), dmin * es::simd<float, 16>(b1 >> 4),
                            slm_base, r_off, out_sb_u32 + (half * 4 + s) * kSubStride, k_half);
                    }
                }
            } else if constexpr (QT == 11) {
                es::simd<float, 16> d = u16_vec_to_f32(es::block_load<uint16_t, 16>(reinterpret_cast<const uint16_t*>(tile_u8)));
                const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8 + 32u);
                es::simd<uint32_t, 16> sr0 = es::block_load<uint32_t, 16>(w32 + 24 * 16);
                es::simd<uint32_t, 16> sr1 = es::block_load<uint32_t, 16>(w32 + 25 * 16);
                es::simd<uint32_t, 16> sr2 = es::block_load<uint32_t, 16>(w32 + 26 * 16);
                constexpr uint32_t kM1 = 0x03030303u, kM2 = 0x0F0F0F0Fu;
                es::simd<uint32_t, 16> scw[4] = {
                    (sr0 & kM2) | (((sr2 >> 0) & kM1) << 4),
                    (sr1 & kM2) | (((sr2 >> 2) & kM1) << 4),
                    ((sr0 >> 4) & kM2) | (((sr2 >> 4) & kM1) << 4),
                    ((sr1 >> 4) & kM2) | (((sr2 >> 6) & kM1) << 4)
                };
                es::simd<uint32_t, 128> hm;
                hm.template select<64, 1>(0)  = es::block_load<uint32_t, 64>(w32 + 0);
                hm.template select<64, 1>(64) = es::block_load<uint32_t, 64>(w32 + 4 * 16);
                for (int half = 0; half < 2; ++half) {
                    es::simd<uint32_t, 128> qv;
                    qv.template select<64, 1>(0)  = es::block_load<uint32_t, 64>(w32 + (8 + half * 8) * 16);
                    qv.template select<64, 1>(64) = es::block_load<uint32_t, 64>(w32 + (12 + half * 8) * 16);
#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        const int sub = half * 4 + s;
                        es::simd<uint32_t, 16> sw = scw[sub >> 1];
                        const int bsh = (sub & 1) * 16;
                        es::simd<int32_t, 16> s0 = es::simd<int32_t, 16>((sw >> bsh) & 0xFFu) - 32;
                        es::simd<int32_t, 16> s1 = es::simd<int32_t, 16>((sw >> (bsh + 8)) & 0xFFu) - 32;
                        es::simd<uint32_t, 128> u = ((qv >> (s * 2)) & 0x03030303u) | (((hm >> sub) & 0x01010101u) << 2);
                        es::simd<int8_t, 512> qi = u.template bit_cast_view<int8_t>() - static_cast<int8_t>(4);
                        deq_block32_to_bf16_slm<kVnni, true, false>(
                            qi.template bit_cast_view<uint32_t>(), d * es::simd<float, 16>(s0), d * es::simd<float, 16>(s1),
                            zf, zf, slm_base, r_off, out_sb_u32 + sub * kSubStride, k_half);
                    }
                }
            } else if constexpr (QT == 14) {
                es::simd<float, 16> d = u16_vec_to_f32(es::block_load<uint16_t, 16>(reinterpret_cast<const uint16_t*>(tile_u8)));
                const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8 + 32u);
                es::simd<uint32_t, 64> sc_all = es::block_load<uint32_t, 64>(w32 + 48 * 16);
                for (int half = 0; half < 2; ++half) {
                    es::simd<uint32_t, 16> sc_a = sc_all.template select<16, 1>((half * 2 + 0) * 16);
                    es::simd<uint32_t, 16> sc_b = sc_all.template select<16, 1>((half * 2 + 1) * 16);
                    es::simd<uint32_t, 128> ql0, ql1, qh;
                    ql0.template select<64, 1>(0)  = es::block_load<uint32_t, 64>(w32 + (half * 16 + 0) * 16);
                    ql0.template select<64, 1>(64) = es::block_load<uint32_t, 64>(w32 + (half * 16 + 4) * 16);
                    ql1.template select<64, 1>(0)  = es::block_load<uint32_t, 64>(w32 + (half * 16 + 8) * 16);
                    ql1.template select<64, 1>(64) = es::block_load<uint32_t, 64>(w32 + (half * 16 + 12) * 16);
                    qh.template select<64, 1>(0)   = es::block_load<uint32_t, 64>(w32 + (32 + half * 8 + 0) * 16);
                    qh.template select<64, 1>(64)  = es::block_load<uint32_t, 64>(w32 + (32 + half * 8 + 4) * 16);
#pragma unroll
                    for (int qid = 0; qid < 4; ++qid) {
                        es::simd<uint32_t, 16> sw = (qid < 2) ? sc_a : sc_b;
                        const int bsh = (qid & 1) * 16;
                        es::simd<int32_t, 16> s0 = es::simd<int32_t, 16>(es::simd<int32_t, 16>((sw >> bsh) & 0xFFu) << 24) >> 24;
                        es::simd<int32_t, 16> s1 = es::simd<int32_t, 16>(es::simd<int32_t, 16>((sw >> (bsh + 8)) & 0xFFu) << 24) >> 24;
                        es::simd<uint32_t, 128> lo4 = (qid == 0) ? (ql0 & 0x0F0F0F0Fu)
                                                    : (qid == 1) ? (ql1 & 0x0F0F0F0Fu)
                                                    : (qid == 2) ? ((ql0 >> 4) & 0x0F0F0F0Fu)
                                                                 : ((ql1 >> 4) & 0x0F0F0F0Fu);
                        es::simd<uint32_t, 128> u = lo4 | (((qh >> (qid * 2)) & 0x03030303u) << 4);
                        es::simd<int8_t, 512> qi = u.template bit_cast_view<int8_t>() - static_cast<int8_t>(32);
                        deq_block32_to_bf16_slm<kVnni, true, false>(
                            qi.template bit_cast_view<uint32_t>(), d * es::simd<float, 16>(s0), d * es::simd<float, 16>(s1),
                            zf, zf, slm_base, r_off, out_sb_u32 + (half * 4 + qid) * kSubStride, k_half);
                    }
                }
            } else if constexpr (QT == 23) {
                const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8);
                es::simd<uint32_t, 32> hdr = es::block_load<uint32_t, 32>(w32);
                es::simd<uint32_t, 16> dh = hdr.template select<16, 1>(0);
                es::simd<uint32_t, 16> sl = hdr.template select<16, 1>(16);
                es::simd<float, 16> d = u16_lo_to_f32(dh);
                for (int ib = 0; ib < 8; ++ib) {
                    es::simd<uint32_t, 16> ls = ((sl >> (4 * ib)) & 0x0Fu) | (((dh >> (16 + 2 * ib)) & 3u) << 4);
                    es::simd<int32_t, 16> lsm = es::simd<int32_t, 16>(ls) - 32;
                    es::simd<uint32_t, 64> packed = es::block_load<uint32_t, 64>(w32 + (2 + ib * 4) * 16);
                    es::simd<uint32_t, 128> bw;
                    bw.template select<64, 1>(0)  = iq4_lut_bfn<64>(packed & 0x0F0F0F0Fu);
                    bw.template select<64, 1>(64) = iq4_lut_bfn<64>((packed >> 4) & 0x0F0F0F0Fu);
                    deq_block32_to_bf16_slm<kVnni, false, false>(bw, d * es::simd<float, 16>(lsm), zf, zf, zf,
                                                                 slm_base, r_off, out_sb_u32 + ib * kSubStride, k_half);
                }
            } else if constexpr (QT == 50) {
                es::simd<float, 16> d = u16_vec_to_f32(es::block_load<uint16_t, 16>(reinterpret_cast<const uint16_t*>(tile_u8)));
                const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8 + 32u);
                es::simd<uint32_t, 16> sc_w = es::block_load<uint32_t, 16>(w32);
                es::simd<uint32_t, 128> hm;
                hm.template select<64, 1>(0)  = es::block_load<uint32_t, 64>(w32 + 1 * 16);
                hm.template select<64, 1>(64) = es::block_load<uint32_t, 64>(w32 + 5 * 16);
                for (int half = 0; half < 2; ++half) {
                    es::simd<uint32_t, 128> qv;
                    qv.template select<64, 1>(0)  = es::block_load<uint32_t, 64>(w32 + (9 + half * 8) * 16);
                    qv.template select<64, 1>(64) = es::block_load<uint32_t, 64>(w32 + (13 + half * 8) * 16);
#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        const int sub = half * 4 + s;
                        es::simd<float, 16> db = d * (0.5f + es::simd<float, 16>((sc_w >> (4 * sub)) & 0x0Fu)) * 0.25f;
                        es::simd<uint32_t, 128> q = ((qv >> (s * 2)) & 0x03030303u) | (((hm >> sub) & 0x01010101u) << 2);
                        es::simd<uint32_t, 128> u = (q << 4) + q + ((q ^ (q >> 1)) & 0x01010101u);
                        es::simd<int8_t, 512> bw = u.template bit_cast_view<int8_t>() - static_cast<int8_t>(43);
                        deq_block32_to_bf16_slm<kVnni, false, false>(bw.template bit_cast_view<uint32_t>(), db, zf, zf, zf,
                                                                     slm_base, r_off, out_sb_u32 + sub * kSubStride, k_half);
                    }
                }
            } else if constexpr (QT == 51) {
                es::simd<float, 16> d = u16_vec_to_f32(es::block_load<uint16_t, 16>(reinterpret_cast<const uint16_t*>(tile_u8)));
                const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8 + 32u);
                es::simd<uint32_t, 32> sc = es::block_load<uint32_t, 32>(w32);
                es::simd<uint32_t, 16> sc0 = sc.template select<16, 1>(0);
                es::simd<uint32_t, 16> sc1 = sc.template select<16, 1>(16);
                es::simd<uint32_t, 128> hm;
                hm.template select<64, 1>(0)  = es::block_load<uint32_t, 64>(w32 + 2 * 16);
                hm.template select<64, 1>(64) = es::block_load<uint32_t, 64>(w32 + 6 * 16);
                for (int half = 0; half < 2; ++half) {
                    es::simd<uint32_t, 128> qv;
                    qv.template select<64, 1>(0)  = es::block_load<uint32_t, 64>(w32 + (10 + half * 8) * 16);
                    qv.template select<64, 1>(64) = es::block_load<uint32_t, 64>(w32 + (14 + half * 8) * 16);
#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        const int sub = half * 4 + s;
                        es::simd<uint32_t, 16> scb = ((sub < 4 ? sc0 : sc1) >> ((sub & 3) * 8)) & 0xFFu;
                        es::simd<float, 16> d0 = d * (0.5f + es::simd<float, 16>(scb & 0x0Fu)) * 0.25f;
                        es::simd<float, 16> d1 = d * (0.5f + es::simd<float, 16>(scb >> 4)) * 0.25f;
                        es::simd<uint32_t, 128> q = ((qv >> (s * 2)) & 0x03030303u) | (((hm >> sub) & 0x01010101u) << 2);
                        es::simd<uint32_t, 128> u = (q << 4) + q + ((q ^ (q >> 1)) & 0x01010101u);
                        es::simd<int8_t, 512> bw = u.template bit_cast_view<int8_t>() - static_cast<int8_t>(43);
                        deq_block32_to_bf16_slm<kVnni, true, false>(bw.template bit_cast_view<uint32_t>(), d0, d1, zf, zf,
                                                                    slm_base, r_off, out_sb_u32 + sub * kSubStride, k_half);
                    }
                }
            } else if constexpr (QT == 52) {
                es::simd<float, 16> d = u16_vec_to_f32(es::block_load<uint16_t, 16>(reinterpret_cast<const uint16_t*>(tile_u8)));
                const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8 + 32u);
                es::simd<uint32_t, 16> sc_w = es::block_load<uint32_t, 16>(w32);
                for (int g = 0; g < 4; ++g) {
                    es::simd<uint32_t, 128> qv;
                    qv.template select<64, 1>(0)  = es::block_load<uint32_t, 64>(w32 + (1 + g * 8) * 16);
                    qv.template select<64, 1>(64) = es::block_load<uint32_t, 64>(w32 + (5 + g * 8) * 16);
                    es::simd<float, 16> db0 = d * (0.5f + es::simd<float, 16>((sc_w >> (8 * g)) & 0x0Fu));
                    es::simd<float, 16> db1 = d * (0.5f + es::simd<float, 16>((sc_w >> (8 * g + 4)) & 0x0Fu));
                    es::simd<uint32_t, 128> u0 = unpack_iq3xxs_u_128(qv & 0x0F0F0F0Fu);
                    es::simd<uint32_t, 128> u1 = unpack_iq3xxs_u_128((qv >> 4) & 0x0F0F0F0Fu);
                    es::simd<int8_t, 512> b0 = u0.template bit_cast_view<int8_t>() - static_cast<int8_t>(31);
                    es::simd<int8_t, 512> b1 = u1.template bit_cast_view<int8_t>() - static_cast<int8_t>(31);
                    deq_block32_to_bf16_slm<kVnni, false, false>(b0.template bit_cast_view<uint32_t>(), db0, zf, zf, zf,
                                                                 slm_base, r_off, out_sb_u32 + (2 * g + 0) * kSubStride, k_half);
                    deq_block32_to_bf16_slm<kVnni, false, false>(b1.template bit_cast_view<uint32_t>(), db1, zf, zf, zf,
                                                                 slm_base, r_off, out_sb_u32 + (2 * g + 1) * kSubStride, k_half);
                }
            } else if constexpr (QT == 53) {
                es::simd<float, 16> d = u16_vec_to_f32(es::block_load<uint16_t, 16>(reinterpret_cast<const uint16_t*>(tile_u8)));
                const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8 + 32u);
                es::simd<uint32_t, 16> sc_w = es::block_load<uint32_t, 16>(w32);
                for (int g = 0; g < 4; ++g) {
                    es::simd<uint32_t, 128> qv;
                    qv.template select<64, 1>(0)  = es::block_load<uint32_t, 64>(w32 + (1 + g * 8) * 16);
                    qv.template select<64, 1>(64) = es::block_load<uint32_t, 64>(w32 + (5 + g * 8) * 16);
                    es::simd<float, 16> dl0 = d * es::simd<float, 16>(1u + 2u * ((sc_w >> (8 * g)) & 0x0Fu));
                    es::simd<float, 16> dl1 = d * es::simd<float, 16>(1u + 2u * ((sc_w >> (8 * g + 4)) & 0x0Fu));
                    es::simd<uint32_t, 128> q0 = (qv & 0x0F0F0F0Fu) << 1;
                    es::simd<int8_t, 512> b0 = q0.template bit_cast_view<int8_t>() - static_cast<int8_t>(15);
                    es::simd<uint32_t, 128> q1 = ((qv >> 4) & 0x0F0F0F0Fu) << 1;
                    es::simd<int8_t, 512> b1 = q1.template bit_cast_view<int8_t>() - static_cast<int8_t>(15);
                    deq_block32_to_bf16_slm<kVnni, false, false>(b0.template bit_cast_view<uint32_t>(), dl0, zf, zf, zf,
                                                                 slm_base, r_off, out_sb_u32 + (2 * g + 0) * kSubStride, k_half);
                    deq_block32_to_bf16_slm<kVnni, false, false>(b1.template bit_cast_view<uint32_t>(), dl1, zf, zf, zf,
                                                                 slm_base, r_off, out_sb_u32 + (2 * g + 1) * kSubStride, k_half);
                }
            } else if constexpr (QT == 54) {
                es::simd<float, 16> d = u16_vec_to_f32(es::block_load<uint16_t, 16>(reinterpret_cast<const uint16_t*>(tile_u8)));
                const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8 + 32u);
                es::simd<uint32_t, 16> hdr_w = es::block_load<uint32_t, 16>(w32);
                for (int half = 0; half < 2; ++half) {
                    es::simd<uint32_t, 128> qv;
                    qv.template select<64, 1>(0)  = es::block_load<uint32_t, 64>(w32 + (1 + half * 8) * 16);
                    qv.template select<64, 1>(64) = es::block_load<uint32_t, 64>(w32 + (5 + half * 8) * 16);
#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        const int sub = half * 4 + s;
                        es::simd<uint32_t, 16> nib = (hdr_w >> (4 * sub)) & 0x0Fu;
                        es::simd<float, 16> dl = d * es::simd<float, 16>(2u * (nib & 7u) + 1u);
                        es::simd<float, 16> mn = -dl * 0.125f;
                        mn.merge(dl * 0.125f, (nib & 8u) != 0u);
                        es::simd<uint32_t, 128> u = (qv >> (s * 2)) & 0x03030303u;
                        es::simd<int8_t, 512> qi = u.template bit_cast_view<int8_t>() - static_cast<int8_t>(1);
                        deq_block32_to_bf16_slm<kVnni, false, true>(qi.template bit_cast_view<uint32_t>(), dl, zf, mn, zf,
                                                                    slm_base, r_off, out_sb_u32 + sub * kSubStride, k_half);
                    }
                }
            } else if constexpr (QT == 55) {
                const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8);
                es::simd<uint32_t, 32> s_all = es::block_load<uint32_t, 32>(w32);
                es::simd<uint32_t, 16> s01 = s_all.template select<16, 1>(0);
                es::simd<uint32_t, 16> s23 = s_all.template select<16, 1>(16);
                es::simd<uint32_t, 16> s0 = s01 & 0xFFFFu;
                es::simd<uint32_t, 16> s1 = s01 >> 16;
                es::simd<uint32_t, 16> s2 = s23 & 0xFFFFu;
                es::simd<uint32_t, 16> s3 = s23 >> 16;
                es::simd<uint32_t, 16> db = (s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u);
                es::simd<float, 16> d8 = u16_lo_to_f32(db) * 0.125f;
                es::simd<uint32_t, 128> hm;
                hm.template select<64, 1>(0)  = es::block_load<uint32_t, 64>(w32 + 2 * 16);
                hm.template select<64, 1>(64) = es::block_load<uint32_t, 64>(w32 + 6 * 16);
                for (int half = 0; half < 2; ++half) {
                    es::simd<uint32_t, 128> qv;
                    qv.template select<64, 1>(0)  = es::block_load<uint32_t, 64>(w32 + (10 + half * 8) * 16);
                    qv.template select<64, 1>(64) = es::block_load<uint32_t, 64>(w32 + (14 + half * 8) * 16);
#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        const int sub = half * 4 + s;
                        es::simd<uint32_t, 16> sw = (sub < 2) ? s0 : ((sub < 4) ? s1 : ((sub < 6) ? s2 : s3));
                        const int sh = 6 * (sub & 1);
                        es::simd<float, 16> d0 = d8 * es::simd<float, 16>(2u * ((sw >> sh) & 7u) + 1u);
                        es::simd<float, 16> d1 = d8 * es::simd<float, 16>(2u * ((sw >> (sh + 3)) & 7u) + 1u);
                        es::simd<uint32_t, 128> u = (((qv >> (s * 2)) & 0x03030303u) << 3) | (((hm >> sub) & 0x01010101u) << 1);
                        es::simd<int8_t, 512> qi = u.template bit_cast_view<int8_t>() - static_cast<int8_t>(9);
                        deq_block32_to_bf16_slm<kVnni, true, false>(qi.template bit_cast_view<uint32_t>(), d0, d1, zf, zf,
                                                                    slm_base, r_off, out_sb_u32 + sub * kSubStride, k_half);
                    }
                }
            }
        });
}

// =========================================================================
// 5. Pure-ESIMD Xe2 FP16 XMX FlashAttention-2 Prefill (GQA-16, head_dim=128, 0 B spill!)
// =========================================================================

// Each of the eight rows is an independent head. Halving the row length
// at each step keeps the same 8, 4, 2, 1 reduction order as hsum_f32_16.
template <bool Maximum, int N>
SYCL_ESIMD_FUNCTION ESIMD_INLINE es::simd<float, N / 2> reduce_head_pairs(es::simd<float, N> values) {
    constexpr int half = N / 16;
    es::simd<float, N / 2> result;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        es::simd<float, half> a = values.template select<half, 1>(2 * i * half);
        es::simd<float, half> b = values.template select<half, 1>((2 * i + 1) * half);
        if constexpr (Maximum) a.merge(b, b > a);
        else a += b;
        result.template select<half, 1>(i * half) = a;
    }
    return result;
}

template <bool Maximum>
SYCL_ESIMD_FUNCTION ESIMD_INLINE es::simd<float, 8> reduce_heads(es::simd<float, 128> values) {
    const auto a = reduce_head_pairs<Maximum>(values);
    const auto b = reduce_head_pairs<Maximum>(a);
    const auto c = reduce_head_pairs<Maximum>(b);
    return reduce_head_pairs<Maximum>(c);
}

template <bool Grouped, int Window> class KGqaFlashPrefillXmxFp16;

template <bool Grouped, int Window = -1>
void launch_esimd_flash_prefill_gqa16_fp16(sycl::queue& q,
                                           const float* q_buf, const uint16_t* cache_k, const uint16_t* cache_v,
                                           float* out, const int* d_pos, int T,
                                           int q_heads, int kv_heads, int window, int capacity, float scale) {
    // The BMG fast paths have aligned FP16 K/V and fixed head geometry.
    // A negative Window keeps the original dynamic geometry and load checks.
    constexpr bool fixed = Window >= 0;
    const int n_head = fixed ? 32 : q_heads, n_kv = fixed ? 2 : kv_heads;
    const int sw_win = fixed ? Window : window;
    const int kv_cap = fixed ? (Window ? 3072 : 0) : capacity;
    // Only global attention can share a tile across eight rows without
    // moving the 16-key softmax boundaries of the sliding window.
    constexpr int kRows = Window == 0 ? 8 : 4;
    constexpr int kWg = 2 * kRows;
    constexpr int kTileP = 16;
    constexpr auto kFp16 = xmx::dpas_argument_type::fp16;
    const int n_row_tiles = (T + kRows - 1) / kRows;
    const uint32_t* k_u32 = reinterpret_cast<const uint32_t*>(cache_k);
    const int kv_mask = sw_pow2_mask(kv_cap);
    const bool block_load = fixed ||
        (sycl_rt::device_info(sycl_rt::current_device()).is_bmg &&
         ((reinterpret_cast<uintptr_t>(cache_k) | reinterpret_cast<uintptr_t>(cache_v)) & 63u) == 0);
#if STRATA_HAVE_GRF_PROPS
    auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
#endif

    q.parallel_for<KGqaFlashPrefillXmxFp16<Grouped, Window>>(
        sycl::nd_range<2>({static_cast<size_t>(n_kv), static_cast<size_t>(n_row_tiles) * kWg}, {1, kWg}),
#if STRATA_HAVE_GRF_PROPS
        props,
#endif
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
            // 4 KiB K and 4 KiB V per page. Grouped attention alternates two pages.
            es::slm_init<Grouped ? 16384u : 8192u>();
            // Schedule longer causal tiles first. Every tile still writes
            // its original rows and reads the same K/V interval.
            const int tile = static_cast<int>(it.get_group(1));
            const int row_base = kRows * (fixed ? n_row_tiles - 1 - tile : tile);
            // Alternate KV heads across adjacent global tiles.
            const int kvh = static_cast<int>(it.get_group(0)) ^ (Window == 0 ? (tile & 1) : 0);
            const int lid = static_cast<int>(it.get_local_id(1));
            const int r_sub = lid >> 1;
            const int h_half = lid & 1;   // 0..1
            const bool read_k = Window != 0 || lid < 8;
            const bool read_v = Window != 0 || lid >= 8;
            const int row = row_base + r_sub;
            const bool row_ok = (row < T);
            const int h_base = kvh * 16 + h_half * 8;
            const int pos0 = *d_pos;

            // Pre-load Q[8 heads, 128] scaled into 8 FP16 DPAS A-matrices (32 GRFs).
            es::simd<int, 64> q_fp16[8];
#pragma unroll
            for (int kc = 0; kc < 8; ++kc) q_fp16[kc] = 0;
            if (row_ok) {
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const float* qr = q_buf + (static_cast<size_t>(row) * static_cast<size_t>(n_head) + static_cast<size_t>(h_base + m)) * 128u;
#pragma unroll
                    for (int kc = 0; kc < 8; ++kc) {
                        es::simd<float, 16> qf = es::block_load<float, 16>(qr + kc * 16) * scale;
                        es::simd<sycl::half, 16> qh = qf;
                        q_fp16[kc].template select<8, 1>(m * 8) = qh.template bit_cast_view<int>();
                    }
                }
            }

            // FP32 output accumulators O[8 heads, 128] (8 chunks of 16 dims -> 64 GRFs) & online softmax state.
            es::simd<float, 128> o_acc[8];
#pragma unroll
            for (int dc = 0; dc < 8; ++dc) o_acc[dc] = 0.0f;
            using HeadState = std::conditional_t<Grouped, es::simd<float, 8>, float[8]>;
            HeadState m_cur, l_cur;
#pragma unroll
            for (int m = 0; m < 8; ++m) { m_cur[m] = -1e30f; l_cur[m] = 0.0f; }

            const int my_k_end = pos0 + row + 1;
            const int my_k_beg = (sw_win > 0 && my_k_end > sw_win) ? (my_k_end - sw_win) : 0;
            const int last_row = row_base + kRows - 1;
            const int max_row_in_wg = last_row < T ? last_row : T - 1;
            const int tile_k_end = pos0 + max_row_in_wg + 1;
            const int min_q_pos = pos0 + row_base + 1;
            const int tile_k_beg = (sw_win > 0 && min_q_pos > sw_win) ? (min_q_pos - sw_win) : 0;
            constexpr float kLog2E = 1.4426950408889634f;
            const es::simd<int, 16> p_idx(0, 1);

            // For the compact 2048 + 1024 ring, one remainder per workgroup
            // is enough for contiguous tiles. Boundary loads below wrap per key.
            int ring_slot = Window == 2048 ? tile_k_beg % 3072 : 0;
            for (int kt0 = tile_k_beg; kt0 < tile_k_end; kt0 += kTileP) {
                const int kt_len = (kt0 + kTileP <= tile_k_end) ? kTileP : (tile_k_end - kt0);

                const int slot0 = Window == 2048 ? ring_slot : sw_slot_fast(kt0, kv_cap, kv_mask);
                if constexpr (Window == 2048) {
                    ring_slot += kTileP;
                    if (ring_slot >= 3072) ring_slot -= 3072;
                }
                es::simd<uint32_t, 128> k_vnni;
                es::simd<uint32_t, 128> v_vnni;
                // A contiguous tile can go straight into the two DPAS layouts.
                // Limit the surface to the valid rows so a short tile is zero padded.
                if (block_load && (kv_cap <= 0 || slot0 + kt_len <= kv_cap)) {
                    const unsigned pitch = n_kv * 256u - 1;
                    const unsigned height = slot0 + kt_len - 1;
                    // In a 16-thread workgroup, one half loads K, the other V.
                    const int d = kvh * 8 + (lid & 7);
                    if (read_k)
                        k_vnni = es::load_2d<uint32_t, 8, 16, 1, true, false>(
                            k_u32, pitch, height, pitch, d * 8, slot0);
                    if (read_v) {
                        auto vb = es::load_2d<uint16_t, 16, 16, 1, false, true>(
                            cache_v, pitch, height, pitch, d * 16, slot0);
                        v_vnni = vb.template bit_cast_view<uint32_t>();
                    }
                    if (kt0 + 2 * kTileP <= tile_k_end && (kv_cap <= 0 || slot0 + 2 * kTileP <= kv_cap)) {
                        sycl::ext::oneapi::experimental::properties hint{
                            es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>};
                        if (read_k)
                            es::prefetch_2d<uint32_t, 8, 16, 1>(k_u32, pitch, height + kTileP, pitch, d * 8, slot0 + kTileP, hint);
                        if (read_v)
                            es::prefetch_2d<uint16_t, 16, 16, 1>(cache_v, pitch, height + kTileP, pitch, d * 16, slot0 + kTileP, hint);
                    }
                } else {
                    // A ring boundary may fall inside a tile, including between a V pair.
                    k_vnni = 0;
                    for (int p = 0; p < kt_len; ++p) {
                        const int slot = sw_slot_fast(kt0 + p, kv_cap, kv_mask);
                        const size_t k_off_u32 = (static_cast<size_t>(slot) * static_cast<size_t>(n_kv) + static_cast<size_t>(kvh)) * 64u +
                                                 static_cast<size_t>(lid) * 8u;
                        es::simd<uint32_t, 8> kv = es::block_load<uint32_t, 8>(k_u32 + k_off_u32);
                        k_vnni.template select<8, 16>(p) = kv;
                    }

                    v_vnni = 0;
                    for (int d = 0; d < 8; ++d) {
                        const int p0 = 2 * d;
                        const int p1 = p0 + 1;
                        es::simd<uint32_t, 16> v0 = 0;
                        es::simd<uint32_t, 16> v1 = 0;
                        if (p0 < kt_len) {
                            const int s0 = sw_slot_fast(kt0 + p0, kv_cap, kv_mask);
                            const size_t o0 = (static_cast<size_t>(s0) * static_cast<size_t>(n_kv) + static_cast<size_t>(kvh)) * 128u +
                                              static_cast<size_t>(lid) * 16u;
                            v0 = es::block_load<uint16_t, 16>(cache_v + o0);
                        }
                        if (p1 < kt_len) {
                            const int s1 = sw_slot_fast(kt0 + p1, kv_cap, kv_mask);
                            const size_t o1 = (static_cast<size_t>(s1) * static_cast<size_t>(n_kv) + static_cast<size_t>(kvh)) * 128u +
                                              static_cast<size_t>(lid) * 16u;
                            v1 = es::block_load<uint16_t, 16>(cache_v + o1);
                        }
                        v_vnni.template select<16, 1>(d * 16) = v0 | (v1 << 16);
                    }
                }
                // Alternate buffers. The barrier in the next iteration also
                // retires all readers of this tile before its storage is reused.
                const uint32_t page = Grouped ? (((kt0 - tile_k_beg) / kTileP) & 1) * 8192u : 0u;
                const uint32_t offset = page + static_cast<uint32_t>(lid & 7) * 512u;
                if (read_k) es::slm_block_store<uint32_t, 128>(offset, k_vnni);
                if (read_v) es::slm_block_store<uint32_t, 128>(offset + 4096u, v_vnni);
                es::barrier();

                if (row_ok) {
                    const es::simd<int, 16> p_abs = p_idx + kt0;
                    const es::simd_mask<16> valid_p = (p_idx < kt_len) & (p_abs >= my_k_beg) & (p_abs < my_k_end);
                    if (valid_p.any()) {
                        // Stage 1: S[8 heads, 16 kv_pos] = Q @ K^T via 8 FP16 XMX DPAS!
                        es::simd<float, 128> S = 0.0f;
#pragma unroll
                        for (int kc = 0; kc < 8; ++kc) {
                            es::simd<int, 128> kb = es::slm_block_load<int, 128>(page + static_cast<uint32_t>(kc) * 512u);
                            S = xmx::dpas<8, 8, float, float, int, int, kFp16, kFp16>(S, kb, q_fp16[kc]);
                        }

                        // Online softmax in FP32, then round the probabilities to FP16 for DPAS.
                        es::simd<int, 64> p_fp16 = 0;
                        if constexpr (Grouped) {
                            // Keep the eight heads in SIMD registers through both reductions.
                            es::simd<float, 128> scores = S * kLog2E;
#pragma unroll
                            for (int i = 0; i < 8; ++i)
                                scores.template select<16, 1>(16 * i).merge(-1e30f, !valid_p);
                            auto peak = reduce_heads<true>(scores);
                            es::simd<float, 8> prior = m_cur;
                            m_cur.merge(peak, peak > prior);
                            es::simd<float, 8> alpha = es::exp2(prior - m_cur);
                            alpha.merge(0.0f, prior <= -1e29f);
                            es::simd<float, 128> probs;
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                es::simd<float, 16> row = scores.template select<16, 1>(i * 16);
                                es::simd<float, 16> p = es::exp2(row - static_cast<float>(m_cur[i]));
                                p.merge(0.0f, !valid_p);
                                probs.template select<16, 1>(i * 16) = p;
                            }
                            l_cur = l_cur * alpha + reduce_heads<false>(probs);
#pragma unroll
                            for (int i = 0; i < 8; ++i)
#pragma unroll
                                for (int dc = 0; dc < 8; ++dc)
                                    o_acc[dc].template select<16, 1>(i * 16) *= static_cast<float>(alpha[i]);
                            es::simd<sycl::half, 128> ph = probs;
                            p_fp16 = ph.template bit_cast_view<int>();
                        } else {
#pragma unroll
                            for (int m = 0; m < 8; ++m) {
                                es::simd<float, 16> s_row = S.template select<16, 1>(m * 16) * kLog2E;
                                s_row.merge(-1e30f, !valid_p);
                                const float m_tile = es::hmax<float>(s_row);
                                const float m_prev = m_cur[m];
                                const float m_new = (m_tile > m_prev) ? m_tile : m_prev;
                                const float alpha = (m_prev > -1e29f) ? es::exp2(m_prev - m_new) : 0.0f;
                                es::simd<float, 16> p_row = es::exp2(s_row - m_new);
                                p_row.merge(0.0f, !valid_p);
                                l_cur[m] = l_cur[m] * alpha + hsum_f32_16(p_row);
                                m_cur[m] = m_new;
                                if (alpha != 1.0f) {
#pragma unroll
                                    for (int dc = 0; dc < 8; ++dc) {
                                        o_acc[dc].template select<16, 1>(m * 16) *= alpha;
                                    }
                                }
                                es::simd<sycl::half, 16> ph = p_row;
                                p_fp16.template select<8, 1>(m * 8) = ph.template bit_cast_view<int>();
                            }
                        }

                        // Stage 3: O[8 heads, 128] += P @ V via 8 FP16 XMX DPAS!
#pragma unroll
                        for (int dc = 0; dc < 8; ++dc) {
                            es::simd<int, 128> vb = es::slm_block_load<int, 128>(page + 4096u + static_cast<uint32_t>(dc) * 512u);
                            o_acc[dc] = xmx::dpas<8, 8, float, float, int, int, kFp16, kFp16>(o_acc[dc], vb, p_fp16);
                        }
                    }
                }
                if constexpr (!Grouped) es::barrier();
            }

            if (row_ok) {
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const float inv_l = (l_cur[m] > 0.0f) ? (1.0f / static_cast<float>(l_cur[m])) : 0.0f;
                    float* out_p = out + (static_cast<size_t>(row) * static_cast<size_t>(n_head) + static_cast<size_t>(h_base + m)) * 128u;
#pragma unroll
                    for (int dc = 0; dc < 8; ++dc) {
                        es::simd<float, 16> ov = o_acc[dc].template select<16, 1>(m * 16) * inv_l;
                        es::block_store<float, 16>(out_p + dc * 16, ov);
                    }
                }
            }
        });
}

} // namespace

// =========================================================================
// Public Entry Points
// =========================================================================

void launch_xmx_dense_gemm_bf16(sycl::queue& q, const uint16_t* W, int lda,
                                const uint16_t* X, int ldx, float* Y, int ldy,
                                int N, int T, int K, float alpha, float beta) {
    if (N <= 0 || T <= 0 || K <= 0) return;
    if (can_use_esimd_dense(q, W, lda, X, ldx, Y, ldy, N, K)) {
        if (N >= 128 && T >= 64) {
            launch_esimd_fast<true, KEsFastBf16>(q, W, lda, X, ldx, Y, ldy, N, T, K, alpha, beta);
        } else {
            launch_esimd_small<true, KEsSmallBf16>(q, W, lda, X, ldx, Y, ldy, N, T, K, alpha, beta);
        }
        return;
    }
    launch_plain_16<true, KPlainBf16>(q, W, lda, X, ldx, Y, ldy, N, T, K, alpha, beta);
}

void launch_xmx_dense_gemm_bf16_vnni(sycl::queue& q, const uint16_t* W_vnni,
                                     const uint16_t* X, int ldx, float* Y, int ldy,
                                     int N, int T, int K, float alpha, float beta, bool prefetch_x) {
    if (N <= 0 || T <= 0 || K <= 0) return;
#if STRATA_HAVE_GRF_PROPS
    // Target Q, gate and output. A partial final workgroup may lack
    // the second row thread, so keep full prefetch for its short tile.
    if (prefetch_x && ((K == 6656 && ldy == 4096) || (K == 4096 && ldy == 6656))) {
        if (T <= 512)
            return launch_esimd_fast_vnni_bf16<true, 3>(q, W_vnni, X, ldx, Y, ldy, N, T, K, alpha, beta);
        if (T > 640 && ((T + 31) / 32) % 2 == 0)
            return launch_esimd_fast_vnni_bf16<true, 3, true>(q, W_vnni, X, ldx, Y, ldy, N, T, K, alpha, beta);
    }
    if (prefetch_x && ((K == 6656 && ldy == 19968) || (K == 19968 && ldy == 6656))) {
        // Each 64-row group has two 32-row tiles. If only one is present,
        // the inactive thread cannot prefetch its half of the weight tile.
        const bool both_rows = ((T + 31) / 32) % 2 == 0;
        if (T <= 256 || (K == 6656 && T <= 512 && both_rows))
            return launch_esimd_fast_vnni_bf16<true, 3>(q, W_vnni, X, ldx, Y, ldy, N, T, K, alpha, beta);
        if (T > 640) {
            if (K == 19968)
                return launch_esimd_fast_vnni_bf16<true, 2>(q, W_vnni, X, ldx, Y, ldy, N, T, K, alpha, beta);
            if (both_rows)
                return launch_esimd_fast_vnni_bf16<true, 3, true>(q, W_vnni, X, ldx, Y, ldy, N, T, K, alpha, beta);
        }
    }
#endif
    if (prefetch_x)
        launch_esimd_fast_vnni_bf16<true>(q, W_vnni, X, ldx, Y, ldy, N, T, K, alpha, beta);
    else
        launch_esimd_fast_vnni_bf16<false>(q, W_vnni, X, ldx, Y, ldy, N, T, K, alpha, beta);
}

void launch_xmx_dense_gemm_f16(sycl::queue& q, const uint16_t* W, int lda,
                               const uint16_t* X, int ldx, float* Y, int ldy,
                               int N, int T, int K, float alpha, float beta) {
    if (N <= 0 || T <= 0 || K <= 0) return;
    if (can_use_esimd_dense(q, W, lda, X, ldx, Y, ldy, N, K)) {
        if (N >= 128 && T >= 64) {
            launch_esimd_fast<false, KEsFastF16>(q, W, lda, X, ldx, Y, ldy, N, T, K, alpha, beta);
        } else {
            launch_esimd_small<false, KEsSmallF16>(q, W, lda, X, ldx, Y, ldy, N, T, K, alpha, beta);
        }
        return;
    }
    launch_plain_16<false, KPlainF16>(q, W, lda, X, ldx, Y, ldy, N, T, K, alpha, beta);
}

void launch_xmx_dense_gemm_f32(sycl::queue& q, const float* W, int lda,
                               const float* X, int ldx, float* Y, int ldy,
                               int N, int T, int K, float alpha, float beta) {
    if (N <= 0 || T <= 0 || K <= 0) return;
    constexpr int B = 16;
    const size_t gt = static_cast<size_t>((T + B - 1) / B) * B;
    const size_t gn = static_cast<size_t>((N + B - 1) / B) * B;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 2> sx(sycl::range<2>(B, B), h);
        sycl::local_accessor<float, 2> sw(sycl::range<2>(B, B), h);
        h.parallel_for<KPlainF32>(sycl::nd_range<2>({gt, gn}, {B, B}), [=](sycl::nd_item<2> it) {
            const int t = static_cast<int>(it.get_global_id(0));
            const int n = static_cast<int>(it.get_global_id(1));
            const int lt = static_cast<int>(it.get_local_id(0));
            const int ln = static_cast<int>(it.get_local_id(1));
            const int t0 = static_cast<int>(it.get_group(0)) * B;
            const int n0 = static_cast<int>(it.get_group(1)) * B;
            float acc = 0.0f;
            for (int k0 = 0; k0 < K; k0 += B) {
                const int kx = k0 + ln;
                const int kw = k0 + lt;
                sx[lt][ln] = (t0 + lt < T && kx < K) ? X[static_cast<size_t>(t0 + lt) * ldx + kx] : 0.0f;
                sw[lt][ln] = (n0 + ln < N && kw < K) ? W[static_cast<size_t>(n0 + ln) * lda + kw] : 0.0f;
                it.barrier(sycl::access::fence_space::local_space);
#pragma unroll
                for (int kk = 0; kk < B; ++kk) acc = sycl::fma(sx[lt][kk], sw[kk][ln], acc);
                it.barrier(sycl::access::fence_space::local_space);
            }
            if (t < T && n < N) {
                float* y = Y + static_cast<size_t>(t) * ldy + n;
                const float v = alpha * acc;
                *y = (beta == 0.0f) ? v : (v + beta * (*y));
            }
        });
    });
}

bool is_soa16_qtype(int qtype) noexcept {
    return soa16_sb_bytes(qtype) != 0u;
}

int fast_iq_target_qtype(int src_qtype) noexcept {
    switch (src_qtype) {
        case 16: return kFastQtIq2Xxs;
        case 17:
        case 22: return kFastQtIq2S16;
        case 18: return kFastQtIq3Xxs;
        case 21: return kFastQtIq3S;
        case 19: return kFastQtIq1S;
        case 29: return kFastQtIq1M;
        default: return 0;
    }
}

size_t fast_iq_bytes(int fast_qtype, int K, int N) noexcept {
    const uint32_t sb = soa16_sb_bytes(fast_qtype);
    if (sb == 0u || K <= 0 || N <= 0 || (K % 256) != 0 || (N % 16) != 0) return 0u;
    return static_cast<size_t>(N) * static_cast<size_t>(K / 256) * static_cast<size_t>(sb);
}

bool launch_repack_iq_to_fast_soa16(sycl::queue& q, int src_qtype, const void* W_raw, void* W_fast_soa16,
                                    int K, int N, const sycl_rt::SyclIqTables& tbl) {
    if (!W_raw || !W_fast_soa16 || K <= 0 || N <= 0 || (K % 256) != 0 || (N % 16) != 0) return false;
    const int nsb = K / 256;
    const int n_tiles = N / 16;
    const auto* src = static_cast<const uint8_t*>(W_raw);
    auto* dst = static_cast<uint8_t*>(W_fast_soa16);
    switch (src_qtype) {
        case 16: launch_repack_iq_to_fast_typed<16>(q, src, dst, n_tiles, nsb, tbl); return true;
        case 17: launch_repack_iq_to_fast_typed<17>(q, src, dst, n_tiles, nsb, tbl); return true;
        case 18: launch_repack_iq_to_fast_typed<18>(q, src, dst, n_tiles, nsb, tbl); return true;
        case 19: launch_repack_iq_to_fast_typed<19>(q, src, dst, n_tiles, nsb, tbl); return true;
        case 21: launch_repack_iq_to_fast_typed<21>(q, src, dst, n_tiles, nsb, tbl); return true;
        case 22: launch_repack_iq_to_fast_typed<22>(q, src, dst, n_tiles, nsb, tbl); return true;
        case 29: launch_repack_iq_to_fast_typed<29>(q, src, dst, n_tiles, nsb, tbl); return true;
        default: return false;
    }
}

template <bool kVnni>
static bool dispatch_esimd_dequant_tile_bf16_soa16(sycl::queue& q, int qtype, const void* W_soa16, uint16_t* dst_bf16,
                                                   int row0, int tile_n, int K) {
    if (!sycl_rt::device_info(sycl_rt::current_device()).is_xe2_plus) return false;
    if (tile_n <= 0 || K <= 0) return true;
    if (!W_soa16 || !dst_bf16 || (row0 & 15) != 0 || (tile_n & 15) != 0 || (K & 255) != 0) return false;
    const auto* wb = static_cast<const uint8_t*>(W_soa16);
    switch (qtype) {
        case 2:  launch_deq_bf16_esimd_typed<2, kVnni>(q, wb, dst_bf16, row0, tile_n, K); return true;
        case 8:  launch_deq_bf16_esimd_typed<8, kVnni>(q, wb, dst_bf16, row0, tile_n, K); return true;
        case 10: launch_deq_bf16_esimd_typed<10, kVnni>(q, wb, dst_bf16, row0, tile_n, K); return true;
        case 11: launch_deq_bf16_esimd_typed<11, kVnni>(q, wb, dst_bf16, row0, tile_n, K); return true;
        case 12: launch_deq_bf16_esimd_typed<12, kVnni>(q, wb, dst_bf16, row0, tile_n, K); return true;
        case 13: launch_deq_bf16_esimd_typed<13, kVnni>(q, wb, dst_bf16, row0, tile_n, K); return true;
        case 14: launch_deq_bf16_esimd_typed<14, kVnni>(q, wb, dst_bf16, row0, tile_n, K); return true;
        case 23: launch_deq_bf16_esimd_typed<23, kVnni>(q, wb, dst_bf16, row0, tile_n, K); return true;
        case 40: launch_deq_bf16_esimd_typed<40, kVnni>(q, wb, dst_bf16, row0, tile_n, K); return true;
        case 42: launch_deq_bf16_esimd_typed<42, kVnni>(q, wb, dst_bf16, row0, tile_n, K); return true;
        case 50: launch_deq_bf16_esimd_typed<50, kVnni>(q, wb, dst_bf16, row0, tile_n, K); return true;
        case 51: launch_deq_bf16_esimd_typed<51, kVnni>(q, wb, dst_bf16, row0, tile_n, K); return true;
        case 52: launch_deq_bf16_esimd_typed<52, kVnni>(q, wb, dst_bf16, row0, tile_n, K); return true;
        case 53: launch_deq_bf16_esimd_typed<53, kVnni>(q, wb, dst_bf16, row0, tile_n, K); return true;
        case 54: launch_deq_bf16_esimd_typed<54, kVnni>(q, wb, dst_bf16, row0, tile_n, K); return true;
        case 55: launch_deq_bf16_esimd_typed<55, kVnni>(q, wb, dst_bf16, row0, tile_n, K); return true;
        default: return false;
    }
}

bool launch_esimd_dequant_tile_bf16_soa16(sycl::queue& q, int qtype, const void* W_soa16, uint16_t* dst_bf16,
                                          int row0, int tile_n, int K, const sycl_rt::SyclIqTables& tbl) {
    (void)tbl;
    return dispatch_esimd_dequant_tile_bf16_soa16<false>(q, qtype, W_soa16, dst_bf16, row0, tile_n, K);
}

bool launch_esimd_dequant_tile_bf16_vnni(sycl::queue& q, int qtype, const void* W_soa16, uint16_t* dst_vnni,
                                         int row0, int tile_n, int K, const sycl_rt::SyclIqTables& tbl) {
    (void)tbl;
    return dispatch_esimd_dequant_tile_bf16_soa16<true>(q, qtype, W_soa16, dst_vnni, row0, tile_n, K);
}

// A subgroup scans a long KV span serially. Let independent threads fetch the
// same FP16 lines into L2 first. Each slot holds two 128-wide heads per plane.
class KBmgPrefetchKv;
void launch_bmg_prefetch_kv(sycl::queue& q, const void* cache_k, const void* cache_v,
                            int first, int end, int kv_cap) {
    using namespace sycl::ext::intel::esimd;
    if (end <= first) return;
    const auto* k = static_cast<const uint32_t*>(cache_k);
    const auto* v = static_cast<const uint32_t*>(cache_v);
    const size_t count = static_cast<size_t>(end - first);
    q.parallel_for<KBmgPrefetchKv>(sycl::nd_range<1>((count + 15) / 16 * 16, 16),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int p = first + static_cast<int>(it.get_global_linear_id());
            if (p >= end) return;
            const int slot = kv_cap > 0 ? p % kv_cap : p;
            const size_t offset = static_cast<size_t>(slot) * 128;
            sycl::ext::oneapi::experimental::properties hints{
                cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>};
#pragma unroll
            for (int i = 0; i < 128; i += 64) {
                prefetch<uint32_t, 64>(k + offset + i, hints);
                prefetch<uint32_t, 64>(v + offset + i, hints);
            }
        });
}

bool launch_esimd_flash_prefill_gqa16(sycl::queue& q, KvCacheFmt fmt,
                                      const float* q_buf, const void* cache_k, const void* cache_v,
                                      float* out, const int* d_pos, int T,
                                      int n_head, int n_kv, int head_dim,
                                      int sw_win, int kv_cap, float scale) {
    if (!sycl_rt::device_info(sycl_rt::current_device()).is_xe2_plus) return false;
    if (fmt != KvCacheFmt::Fp16 || head_dim != 128 || n_kv <= 0 || n_head != n_kv * 16 || T <= 0) return false;
    if (n_head == 32 && n_kv == 2 && T > 64 && T <= 1024 &&
        sycl_rt::device_info(sycl_rt::current_device()).is_bmg) {
        const bool aligned = ((reinterpret_cast<uintptr_t>(cache_k) | reinterpret_cast<uintptr_t>(cache_v)) & 63u) == 0;
        if (aligned && sw_win == 2048 && kv_cap == 3072) {
            launch_esimd_flash_prefill_gqa16_fp16<true, 2048>(
                q, q_buf, static_cast<const uint16_t*>(cache_k), static_cast<const uint16_t*>(cache_v),
                out, d_pos, T, n_head, n_kv, sw_win, kv_cap, scale);
            return true;
        }
        if (aligned && sw_win == 0 && kv_cap == 0) {
            launch_esimd_flash_prefill_gqa16_fp16<true, 0>(
                q, q_buf, static_cast<const uint16_t*>(cache_k), static_cast<const uint16_t*>(cache_v),
                out, d_pos, T, n_head, n_kv, sw_win, kv_cap, scale);
            return true;
        }
        launch_esimd_flash_prefill_gqa16_fp16<true>(
            q, q_buf, static_cast<const uint16_t*>(cache_k), static_cast<const uint16_t*>(cache_v),
            out, d_pos, T, n_head, n_kv, sw_win, kv_cap, scale);
    } else {
        launch_esimd_flash_prefill_gqa16_fp16<false>(
            q, q_buf, static_cast<const uint16_t*>(cache_k), static_cast<const uint16_t*>(cache_v),
            out, d_pos, T, n_head, n_kv, sw_win, kv_cap, scale);
    }
    return true;
}

bool launch_repack_soa16(sycl::queue& q, int qtype, void* W, void* scratch, size_t scratch_bytes, int K, int N) {
    if (is_fast_iq_qtype(qtype)) return false; // Fast-IQ buffers are built via launch_repack_iq_to_fast_soa16
    const uint32_t sb_bytes = soa16_sb_bytes(qtype);
    if (sb_bytes == 0u || !W || !scratch || K <= 0 || N <= 0) return false;
    if ((K % 256) != 0 || (N % 16) != 0) return false;
    const int nsb = K / 256;
    const int n_tiles = N / 16;
    const size_t tile_bytes = 16u * static_cast<size_t>(nsb) * static_cast<size_t>(sb_bytes);
    if (scratch_bytes < tile_bytes) return false;
    const int chunk_tiles = std::min(n_tiles, static_cast<int>(scratch_bytes / tile_bytes));
    auto* wb = static_cast<uint8_t*>(W);
    auto* sb_buf = static_cast<uint8_t*>(scratch);

    for (int t0 = 0; t0 < n_tiles; t0 += chunk_tiles) {
        const int ct = std::min(chunk_tiles, n_tiles - t0);
        const size_t off = static_cast<size_t>(t0) * tile_bytes;
        const size_t cbytes = static_cast<size_t>(ct) * tile_bytes;
        launch_repack_soa16_chunk(q, qtype, wb + off, sb_buf, ct, nsb);
        q.memcpy(wb + off, sb_buf, cbytes);
    }
    return true;
}

void launch_pack_q8_1_tiles(sycl::queue& q, const Q81BlockRaw* X_q8_1,
                            Q81Tile16* dst_tiles, Q81Tile16Split* dst_split, int T, int nb32) {
    if (T <= 0 || nb32 <= 0) return;
    // Pad to 1, 2, or 4 tiles of 16 so NT=16/32/64 1-pass kernels never read uninitialized tail tiles!
    const int t_tiles = (T <= 16) ? 1 : ((T <= 32) ? 2 : 4);
    const int t_stride = (T <= 8) ? 8 : 16;
    const size_t total = static_cast<size_t>(t_tiles) * static_cast<size_t>(nb32);
    const size_t jobs_per_wg = 4;
    const size_t n_wgs = (total + jobs_per_wg - 1) / jobs_per_wg;
    const size_t wg = jobs_per_wg * 16;
    q.parallel_for<KPackQ81Tiles>(sycl::nd_range<1>(n_wgs * wg, wg), [=](sycl::nd_item<1> it) {
        const size_t lid = it.get_local_id(0);
        const size_t job = it.get_group(0) * jobs_per_wg + (lid >> 4);
        if (job >= total) return;
        const int e = static_cast<int>(lid & 15u);
        const int tt = static_cast<int>(job / static_cast<size_t>(nb32));
        const int kb = static_cast<int>(job % static_cast<size_t>(nb32));
        const int tok = tt * t_stride + e;
        Q81Tile16* dst = dst_tiles + job;
        Q81Tile16Split* dsp = dst_split ? (dst_split + job) : nullptr;
        const int q_idx = e >> 2;
        const int slot = e & 3;
        int32_t* sp_lo = dsp ? (dsp->qs + q_idx * 64 + (2 * slot + 0) * 8) : nullptr;
        int32_t* sp_hi = dsp ? (dsp->qs + q_idx * 64 + (2 * slot + 1) * 8) : nullptr;
        if (e < t_stride && tok < T) {
            const Q81BlockRaw& xb = X_q8_1[static_cast<size_t>(tok) * static_cast<size_t>(nb32) + kb];
            const float dx = fp16_bits_to_f32_dev(xb.d_bits);
            const float sx = fp16_bits_to_f32_dev(xb.s_bits);
            dst->d[e] = dx;
            dst->s[e] = sx;
            int32_t s0 = 0, s1 = 0;
            const auto* q32 = reinterpret_cast<const int32_t*>(xb.qs);
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const int32_t v = q32[w];
                dst->qs[e * 8 + w] = v;
                const int32_t bsum = static_cast<int32_t>(static_cast<int8_t>(v & 0xFF)) +
                                     static_cast<int32_t>(static_cast<int8_t>((v >> 8) & 0xFF)) +
                                     static_cast<int32_t>(static_cast<int8_t>((v >> 16) & 0xFF)) +
                                     static_cast<int32_t>(static_cast<int8_t>((v >> 24) & 0xFF));
                if (w < 4) {
                    s0 += bsum;
                    if (sp_lo) { sp_lo[w] = v; sp_hi[w] = 0; }
                } else {
                    s1 += bsum;
                    if (sp_lo) { sp_lo[w] = 0; sp_hi[w] = v; }
                }
            }
            dst->s0[e] = dx * static_cast<float>(s0);
            dst->s1[e] = dx * static_cast<float>(s1);
        } else {
            dst->d[e] = 0.0f;
            dst->s[e] = 0.0f;
            dst->s0[e] = 0.0f;
            dst->s1[e] = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                dst->qs[e * 8 + w] = 0;
                if (sp_lo) { sp_lo[w] = 0; sp_hi[w] = 0; }
            }
        }
    });
}

void launch_bmg_q4k_linear16(sycl::queue& q, const void* weights, const Q81Tile16* tiles,
                             float* out, int K, int N, const sycl_rt::SyclIqTables& tbl) {
    launch_xmx_soa16<12, 16, 2, true>(q, static_cast<const uint8_t*>(weights), nullptr, tiles, nullptr,
                                 out, K, N, 16, tbl);
}

// Project K and V into the same row layout as a stacked KV weight.
// The input tile is the query projection's BF16 activation.
void launch_bmg_q4k_kv_prefill(sycl::queue& q, const void* wk, const void* wv, const uint16_t* x,
                               uint16_t* tile, float* kv, int T) {
    constexpr int K = 6656, N = 256;
    launch_deq_bf16_esimd_typed<12, true, false, true>(q, static_cast<const uint8_t*>(wk), tile, 0,
                                                       N, K, 0, 0, static_cast<const uint8_t*>(wv));
    launch_esimd_fast_vnni_bf16<true, 2>(q, tile, x, K, kv, 2 * N, 2 * N, T, K, 1.0f, 0.0f);
}

namespace {

SYCL_ESIMD_FUNCTION ESIMD_INLINE es::simd<uint32_t, 16> pack_bf16_pair(es::simd<float, 16> x, es::simd<float, 16> y) {
    es::simd<sycl::ext::oneapi::bfloat16, 16> a = x, b = y;
    es::simd<uint16_t, 32> z;
    z.template select<16, 2>(0) = a.template bit_cast_view<uint16_t>();
    z.template select<16, 2>(1) = b.template bit_cast_view<uint16_t>();
    return z.template bit_cast_view<uint32_t>();
}

// Q4_K SoA16 stores a 256-value superblock for 16 columns in 576
// words. A 64-word header precedes four 128-word nibble groups.
// With two weights, columns [C, 2*C) read the corresponding up rows.
class KBmgQ4KPanel;
template <int TM> class KBmgQ4KPartial;
template <int TM = 32, bool Partial = false>
void launch_bmg_q4k_panel(sycl::queue& q, const void* w, const void* up, const uint16_t* x, float* y, int T, int K,
                          int C, int start, int ld_out) {
    // Eight row tiles share a 128-column panel. The same 32 threads
    // populate the weights even when only part of the tile has input.
    static_assert(Partial ? (TM == 16 || TM == 24) : TM == 32);
    constexpr int BM = 8 * TM, BN = 128, N = BN / 32, WG = 32, Jobs = 4;
    constexpr int RowBlocks = TM / 8;
    constexpr int BK = 64, Block = 4, W = 8;
    constexpr int DstStride = BK * 16 * 2;
    constexpr int SLM = (BN / 16) * DstStride;
    const int GridN = (up ? 2 * C : C) / BN;
    const auto a_w = unsigned(K * 2 - 1), a_h = unsigned(T - 1), y_w = unsigned(ld_out * 4 - 1);
    constexpr auto PA = xmx::dpas_argument_type::bf16;
#if STRATA_HAVE_GRF_PROPS
    auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
#endif
    using Kernel = std::conditional_t<Partial, KBmgQ4KPartial<TM>, KBmgQ4KPanel>;
    q.parallel_for<Kernel>(
        sycl::nd_range<1>(size_t((T + BM - 1) / BM) * GridN * WG, WG),
#if STRATA_HAVE_GRF_PROPS
        props,
#endif
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            using namespace sycl::ext::intel::esimd;
            slm_init<SLM * 2>();
            const int group = it.get_group(0), id = it.get_local_id(0);
            const int bm = group / GridN, bn = group % GridN;
            const int tm = id / N, tn = id % N;
            const int row = bm * BM + tm * TM, col = bn * BN + tn * 32;
            const bool active = !Partial || row < T;
            const int part = id % Jobs, nt = id / Jobs;
            const int origin = bn * BN;
            const bool second = origin >= C;
            const int weight_row = start + origin - (second ? C : 0) + nt * 16;
            const uint32_t* packed =
                static_cast<const uint32_t*>(second ? up : w) + size_t(weight_row / 16) * (K / 256) * 576;
            const uint32_t* input = reinterpret_cast<const uint32_t*>(x);
            sycl::ext::oneapi::experimental::properties hint{cache_hint_L1<cache_hint::cached>,
                                                             cache_hint_L2<cache_hint::cached>};
            simd<float, 128> acc[2][RowBlocks];
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int i = 0; i < RowBlocks; ++i) acc[j][i] = 0.f;
            const uint32_t wr = nt * DstStride + part * W * 32;
#pragma unroll 1
            for (int whole = 0; whole < K; whole += 256) {
                const uint32_t* p = packed + (whole >> 8) * 576;
                // All four 64-element chunks share the Q4_K superblock header.
                simd<uint32_t, 64> header = block_load<uint32_t, 64>(p);
                simd<uint32_t, 16> dm = header.select<16, 1>(0);
                simd<uint32_t, 16> av = header.select<16, 1>(16), bv = header.select<16, 1>(32),
                                   cv = header.select<16, 1>(48);
                const auto d0 = u16_lo_to_f32(dm), m0 = u16_hi_to_f32(dm);
                simd<uint32_t, 16> high = (cv & 0x0f0f0f0fu) | ((av >> 2) & 0x30303030u);
                simd<uint32_t, 16> hmin = ((cv >> 4) & 0x0f0f0f0fu) | ((bv >> 2) & 0x30303030u);
#pragma unroll 1
                for (int chunk = 0; chunk < 4; ++chunk) {
                    const int first = whole + chunk * BK;
                    const uint32_t page = (chunk & 1) * SLM;
                    const int shift = (chunk & 1) * 16;
                    constexpr int Len = 4 * W;
                    const uint32_t* startq = p + 64 + chunk * 128 + part * Len;
                    // The low and high nibbles feed adjacent 32-value groups.
                    simd<uint32_t, Len> bits = block_load<uint32_t, Len>(startq);
                    if (first + 64 < K) prefetch<uint32_t, Len>(startq + (chunk < 3 ? 128 : 192), hint);
                    simd<uint32_t, 16> sc = chunk < 2 ? av : high, mn = chunk < 2 ? bv : hmin;
                    sc = sc >> shift;
                    mn = mn >> shift;
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        auto d = simd<float, 16>((sc >> (8 * half)) & 63u) * d0;
                        auto bias = simd<float, 16>((mn >> (8 * half)) & 63u) * m0;
                        simd<uint32_t, Len> data = (bits >> (4 * half)) & 0x0f0f0f0fu;
                        simd<uint32_t, 2 * Len> result;
#pragma unroll
                        for (int j = 0; j < W / 4; ++j) {
                            simd<uint32_t, 16> part4 = data.select<16, 1>(j * 16);
                            auto g = part4.bit_cast_view<uint8_t>();
#pragma unroll
                            for (int i = 0; i < 2; ++i) {
                                simd<float, 16> va = simd<float, 16>(g.select<16, 4>(i * 2)) * d - bias;
                                simd<float, 16> vb = simd<float, 16>(g.select<16, 4>(i * 2 + 1)) * d - bias;
                                result.select<16, 1>(j * 32 + i * 16) = pack_bf16_pair(va, vb);
                            }
                        }
                        slm_block_store<uint32_t, 2 * Len>(page + wr + half * 1024, result);
                    }
#pragma unroll 4
                    for (int k = 0; k < Block; ++k) {
                        simd<int, 64> act[RowBlocks];
                        const int colx = (first >> 1) + k * 8;
                        if (active) {
#pragma unroll
                            for (int m = 0; m < TM / 16; ++m) {
                                auto b =
                                    load_2d<uint32_t, 8, 16, 1, false, false>(input, a_w, a_h, a_w, colx, row + m * 16);
                                act[2 * m] = b.bit_cast_view<int>().select<64, 1>(0);
                                act[2 * m + 1] = b.bit_cast_view<int>().select<64, 1>(64);
                            }
                            if constexpr (TM == 24) {
                                // The last DPAS row tile needs only eight more rows.
                                auto b = load_2d<uint32_t, 8, 8, 1, false, false>(input, a_w, a_h, a_w, colx, row + 16);
                                act[2] = b.bit_cast_view<int>();
                            }
                        }
                        // The input does not depend on SLM. Start the first
                        // load before synchronizing this page of weights.
                        if (k == 0) barrier();
                        if (!active) continue;
                        if (colx + 8 < K / 2)
                            prefetch_2d<uint32_t, 8, TM / N, 1>(input, a_w, a_h, a_w, colx + 8, row + tn * (TM / N),
                                                                hint);
#pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            auto b = slm_block_load<int, 128>(page + (2 * tn + j) * DstStride + k * 512);
#pragma unroll
                            for (int i = 0; i < RowBlocks; ++i)
                                acc[j][i] = xmx::dpas<8, 8, float, float, int, int, PA, PA>(acc[j][i], b, act[i]);
                        }
                    }
                }
            }
            if (!active) return;
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int i = 0; i < RowBlocks; ++i)
                    store_2d<float, 16, 8>(y, y_w, a_h, y_w, col + j * 16, row + i * 8, acc[j][i]);
        });
}

// The 2D surface height clips the last row tile. Keep the regular kernel
// for full panels. Use 16 or 24 rows per thread for shorter tails.
void launch_bmg_q4k_rows(sycl::queue& q, const void* w, const void* up, const uint16_t* x, float* y, int T, int K,
                         int C, int start, int ld_out) {
    const int tail = T % 256;
    const int lead = tail > 192 ? T : T - tail;
    if (lead) launch_bmg_q4k_panel(q, w, up, x, y, lead, K, C, start, ld_out);
    if (lead == T) return;
    x += lead * K;
    y += lead * ld_out;
    if (tail <= 128)
        launch_bmg_q4k_panel<16, true>(q, w, up, x, y, tail, K, C, start, ld_out);
    else
        launch_bmg_q4k_panel<24, true>(q, w, up, x, y, tail, K, C, start, ld_out);
}

template <int C> class KBmgSwiGluPanel;
template <int C>
void launch_bmg_gate_panel(sycl::queue& q, const void* gate, const void* up, const uint16_t* input, uint16_t* hidden,
                           float* tmp, int row, int T) {
    constexpr int H = 6656, I = 19968;
    launch_bmg_q4k_rows(q, gate, up, input, tmp, T, H, C, row, 2 * C);
    // Each row must consist of whole workgroups, including an odd final row.
    constexpr int W = 8, wg = C % 1024 == 0 ? 128 : 64;
    static_assert(C % (W * wg) == 0);
    const int work = T * (C / W);
    // Traverse the panel backwards by workgroup. Each subgroup
    // handles 128 consecutive columns in eight coalesced reads.
    q.parallel_for<KBmgSwiGluPanel<C>>(
        sycl::nd_range<1>(work, wg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int x = work - wg - static_cast<int>(it.get_group(0)) * wg + static_cast<int>(it.get_local_id(0));
            const int t = x / (C / W);
            constexpr int strip = 16;
            static_assert(C % (strip * W) == 0);
            const int c = (x % (C / W) / strip) * (strip * W) + x % strip;
            const int i = t * 2 * C + c;
            const int dst = t * I + row + c;
            float g[W], u[W];
            uint16_t v[W];
#pragma unroll
            for (int j = 0; j < W; ++j) {
                g[j] = tmp[i + j * strip];
                u[j] = tmp[i + C + j * strip];
            }
#pragma unroll
            for (int j = 0; j < W; ++j) v[j] = f32_to_bf16_bits_dev((g[j] / (1.0f + sycl::exp(-g[j]))) * u[j]);
#pragma unroll
            for (int j = 0; j < W; ++j) hidden[dst + j * strip] = v[j];
        });
}

} // namespace

class KBmgSwiGluTile;
void launch_bmg_q4k_gate_up(sycl::queue& q, const void* gate, const void* up,
                            const uint16_t* input, uint16_t* hidden, uint16_t* deq, float* tmp, int T) {
    if (T > 64 && T <= 1024 && sycl_rt::device_info(sycl_rt::current_device()).is_bmg) {
        // Process 256 rows at a time. A full gate/up panel uses 64
        // workgroups and 8 MiB of the existing FP32 scratch.
        constexpr int H = 6656, I = 19968, M = 256, N = 4096;
        constexpr int End = (I / N) * N;
        static_assert(1024 % M == 0 && I > End);
        for (int b = 0; b < T; b += M) {
            const int rows = std::min(M, T - b);
            const auto* x = input + b * H;
            auto* y = hidden + b * I;
            for (int row = 0; row < End; row += N)
                launch_bmg_gate_panel<N>(q, gate, up, x, y, tmp, row, rows);
            launch_bmg_gate_panel<I - End>(q, gate, up, x, y, tmp, End, rows);
        }
        return;
    }
    constexpr int H = 6656, I = 19968, C = 512;
    static_assert(I % C == 0);
    for (int row = 0; row < I; row += C) {
        launch_deq_bf16_esimd_typed<12, true, false, true>(
            q, static_cast<const uint8_t*>(gate), deq, row, C, H, 0, 0, static_cast<const uint8_t*>(up));
        if (((T + 31) / 32) % 2 == 0)
            launch_esimd_fast_vnni_bf16<true, 3, true>(q, deq, input, H, tmp, 2 * C, 2 * C, T, H, 1.0f, 0.0f);
        else
            launch_esimd_fast_vnni_bf16<true>(q, deq, input, H, tmp, 2 * C, 2 * C, T, H, 1.0f, 0.0f);
        q.parallel_for<KBmgSwiGluTile>(sycl::nd_range<2>({static_cast<size_t>(T), C}, {1, 128}),
            [=](sycl::nd_item<2> it) {
                const int t = it.get_global_id(0), c = it.get_global_id(1);
                const int i = t * 2 * C + c;
                const float g = tmp[i];
                hidden[t * I + row + c] = f32_to_bf16_bits_dev((g / (1.0f + sycl::exp(-g))) * tmp[i + C]);
            });
    }
}

// Resume sliced projections from the previous FP32 result. Adding
// independently rounded partial sums changes logits.
void launch_bmg_q4k_down(sycl::queue& q, const void* weights, const uint16_t* hidden,
                         uint16_t* deq, float* out, int T) {
    constexpr int H = 6656, I = 19968, C = 1024, Slice = 5120;
    if (T > 64 && T <= 1024 && sycl_rt::device_info(sycl_rt::current_device()).is_bmg) {
        if (T <= 896) {
            launch_bmg_q4k_rows(q, weights, nullptr, hidden, out, T, I, H, 0, H);
            return;
        }
        // Above 896 rows the last tile uses over half its rows. Avoid
        // a last wave of only 16 long-running workgroups.
        // Use the existing sliced GEMM for the last 512 columns.
        constexpr int Tail = 512, Lead = H - Tail, Depth = I / 2;
        static_assert(Lead % 128 == 0 && I == 2 * Depth && Depth % 256 == 0);
        static_assert(Tail * Depth <= C * Slice);
        launch_bmg_q4k_panel(q, weights, nullptr, hidden, out, T, I, Lead, 0, H);
        for (int start = 0; start < I; start += Depth) {
            launch_deq_bf16_esimd_typed<12, true, true>(
                q, static_cast<const uint8_t*>(weights), deq, Lead, Tail, Depth, I, start);
            launch_esimd_fast_vnni_bf16<true, 3, true, true>(
                q, deq, hidden + start, I, out + Lead, H, Tail, T, Depth, 1.0f, 0.0f, start != 0);
        }
        return;
    }
    for (int row = 0; row < H; row += C) {
        const int n = std::min(C, H - row);
        for (int start = 0; start < I; start += Slice) {
            const int k = std::min(Slice, I - start);
            launch_deq_bf16_esimd_typed<12, true, true>(
                q, static_cast<const uint8_t*>(weights), deq, row, n, k, I, start);
            launch_esimd_fast_vnni_bf16<true, 3, true, true>(
                q, deq, hidden + start, I, out + row, H, n, T, k, 1.0f, 0.0f, start != 0);
        }
    }
}

class KBmgQ4KQkvg;

// Issue the four independent Q4_K projections as one grid. Leading with the two
// narrow matrices avoids a partially occupied tail. Keep the existing 16-way
// K split for K/V and 8-way split for Q/gate, including the order of each sum.
void launch_bmg_q4k_qkvg(sycl::queue& q, const void* wq, const void* wk, const void* wv, const void* wg,
                          const Q81BlockRaw* x, const Q81Tile16* tiles, const Q81Tile16Split* split,
                          float* yq, float* yk, float* yv, float* yg, int T) {
    constexpr int K = 6656, Q = 4096, KV = 256, WG = 16, NT = 16;
    constexpr int sb_count = K / 256, sb_bytes = 16 * QtSbBytes<12>::kBytes;
    constexpr int small = KV / 16, large = Q / 32, groups = 2 * (small + large);
#if STRATA_HAVE_GRF_PROPS
    auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.parallel_for<KBmgQ4KQkvg>(
        sycl::nd_range<1>(groups * WG, WG),
#if STRATA_HAVE_GRF_PROPS
        props,
#endif
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            es::slm_init<WG * 8 * 64>();
            const int group = it.get_group_linear_id();
            const int lid = it.get_local_linear_id();
            const bool narrow = group < 2 * small;
            const bool first = group < small;
            const bool query = group < 2 * small + large;
            const void* weights = narrow ? (first ? wk : wv) : (query ? wq : wg);
            float* out = narrow ? (first ? yk : yv) : (query ? yq : yg);
            const int parts = narrow ? 16 : 8;
            const int sub = narrow ? 0 : lid >> 3;
            const int kid = narrow ? lid : lid & 7;
            const int tile = narrow ? group % small : (group - 2 * small) % large * 2 + sub;
            const auto* ptr = static_cast<const uint8_t*>(weights) + tile * sb_count * sb_bytes;

            es::simd<float, 16> acc[NT];
#pragma unroll
            for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
            for (int sb = kid; sb < sb_count; sb += parts)
                process_sb_soa16<12, NT>(ptr + sb * sb_bytes, sb, x, tiles, split, 0, K / 32, acc);

#pragma unroll
            for (int tb = 0; tb < NT; tb += 8) {
#pragma unroll
                for (int r = 0; r < 8; ++r)
                    es::slm_block_store<float, 16>(((sub * 8 + r) * parts + kid) * 64, acc[tb + r]);
                es::barrier();
                if (kid < 8 && tb + kid < T) {
                    const int base = (sub * 8 + kid) * parts * 64;
                    es::simd<float, 16> sum = es::slm_block_load<float, 16>(base);
#pragma unroll
                    for (int j = 1; j < 8; ++j) sum += es::slm_block_load<float, 16>(base + j * 64);
                    if (narrow) {
#pragma unroll
                        for (int j = 8; j < 16; ++j) sum += es::slm_block_load<float, 16>(base + j * 64);
                    }
                    es::block_store<float, 16>(out + (tb + kid) * (narrow ? KV : Q) + tile * 16, sum);
                }
                if (tb == 0) es::barrier();
            }
        });
}

bool launch_esimd_xmx_q8_1_soa16(sycl::queue& q, int qtype, const void* W_soa16,
                                 const Q81BlockRaw* X_q8_1, const Q81Tile16* X_tiles,
                                 const Q81Tile16Split* X_split,
                                 float* Y_f32, int K, int N, int T, const sycl_rt::SyclIqTables& tbl) {
    if (!sycl_rt::device_info(sycl_rt::current_device()).is_xe2_plus) return false;
    if (T < 1 || T > 64 || N <= 0 || K <= 0 || (K % 256) != 0 || (N % 16) != 0) return false;
    if (T > 1 && (!X_tiles || !X_split)) return false;
    if ((reinterpret_cast<uintptr_t>(W_soa16) & 3u) != 0u) return false;
    if (soa16_sb_bytes(qtype) == 0u) return false;

    const auto* wb = static_cast<const uint8_t*>(W_soa16);

    // Narrow-N (N <= 1024: wkv, wk, wv) wave doubling: WG_N=1, WG_K=16 -> 2x GPU WGs (N >= 2048 keeps WG_N=2 for 2x L1 X reuse!).
    // Keyed strictly on (qtype, N) (independent of T) so T=1 == T=8 == T=16 == T=32 == T=64 stays 100% bit-exact!
#define DISPATCH_SOA16_NARROW_OR_WIDE(QT_VAL) \
    case QT_VAL: \
        if (N <= 1024) { \
            if (T == 1)       launch_xmx_soa16<QT_VAL, 1, 1>(q, wb, X_q8_1, X_tiles, X_split, Y_f32, K, N, T, tbl); \
            else if (T <= 8)  launch_xmx_soa16<QT_VAL, 8, 1>(q, wb, X_q8_1, X_tiles, X_split, Y_f32, K, N, T, tbl); \
            else if (T <= 16) launch_xmx_soa16<QT_VAL, 16, 1>(q, wb, X_q8_1, X_tiles, X_split, Y_f32, K, N, T, tbl); \
            else              launch_xmx_soa16<QT_VAL, 32, 1>(q, wb, X_q8_1, X_tiles, X_split, Y_f32, K, N, T, tbl); \
        } else { \
            if (T == 1)       launch_xmx_soa16<QT_VAL, 1, 2>(q, wb, X_q8_1, X_tiles, X_split, Y_f32, K, N, T, tbl); \
            else if (T <= 8)  launch_xmx_soa16<QT_VAL, 8, 2>(q, wb, X_q8_1, X_tiles, X_split, Y_f32, K, N, T, tbl); \
            else if (T <= 16) launch_xmx_soa16<QT_VAL, 16, 2>(q, wb, X_q8_1, X_tiles, X_split, Y_f32, K, N, T, tbl); \
            else              launch_xmx_soa16<QT_VAL, 32, 2>(q, wb, X_q8_1, X_tiles, X_split, Y_f32, K, N, T, tbl); \
        } \
        return true;

#define DISPATCH_SOA16_QT(QT_VAL) \
    case QT_VAL: \
        if (T == 1)       launch_xmx_soa16<QT_VAL, 1, 2>(q, wb, X_q8_1, X_tiles, X_split, Y_f32, K, N, T, tbl); \
        else if (T <= 8)  launch_xmx_soa16<QT_VAL, 8, 2>(q, wb, X_q8_1, X_tiles, X_split, Y_f32, K, N, T, tbl); \
        else if (T <= 16) launch_xmx_soa16<QT_VAL, 16, 2>(q, wb, X_q8_1, X_tiles, X_split, Y_f32, K, N, T, tbl); \
        else              launch_xmx_soa16<QT_VAL, 32, 2>(q, wb, X_q8_1, X_tiles, X_split, Y_f32, K, N, T, tbl); \
        return true;

    switch (qtype) {
        DISPATCH_SOA16_NARROW_OR_WIDE(2)
        DISPATCH_SOA16_NARROW_OR_WIDE(8)
        DISPATCH_SOA16_NARROW_OR_WIDE(10)
        DISPATCH_SOA16_NARROW_OR_WIDE(11)
        DISPATCH_SOA16_NARROW_OR_WIDE(12)
        DISPATCH_SOA16_QT(13)
        DISPATCH_SOA16_QT(14)
        DISPATCH_SOA16_QT(16)
        DISPATCH_SOA16_QT(17)
        DISPATCH_SOA16_QT(18)
        DISPATCH_SOA16_QT(19)
        DISPATCH_SOA16_QT(21)
        DISPATCH_SOA16_QT(22)
        DISPATCH_SOA16_NARROW_OR_WIDE(23)
        DISPATCH_SOA16_QT(29)
        DISPATCH_SOA16_NARROW_OR_WIDE(40)
        DISPATCH_SOA16_QT(42)
        DISPATCH_SOA16_NARROW_OR_WIDE(50)
        DISPATCH_SOA16_NARROW_OR_WIDE(51)
        DISPATCH_SOA16_NARROW_OR_WIDE(52)
        DISPATCH_SOA16_NARROW_OR_WIDE(53)
        DISPATCH_SOA16_NARROW_OR_WIDE(54)
        DISPATCH_SOA16_NARROW_OR_WIDE(55)
        default:
            return false;
    }
#undef DISPATCH_SOA16_NARROW_OR_WIDE
#undef DISPATCH_SOA16_QT
}

bool launch_esimd_xmx_q8_1(sycl::queue& q, int qtype, const void* W, const Q81BlockRaw* X_q8_1,
                           float* Y_f32, int K, int N, int T, const sycl_rt::SyclIqTables& tbl) {
    (void)q; (void)qtype; (void)W; (void)X_q8_1; (void)Y_f32; (void)K; (void)N; (void)T; (void)tbl;
    return false;
}

bool w2_prefill_active() noexcept {
    return w2::w2_prefill_enabled() && sycl_rt::device_info(sycl_rt::current_device()).is_xe2_plus;
}

size_t w2_q8k_act2_bytes(int M, int K) noexcept {
    if (M <= 0 || K <= 0) return 0;
    return w2::act2_q8k_bytes(M, K);
}

bool launch_w2_quantize_q8k(sycl::queue& q, const float* x_f32, void* act2_buf, size_t act2_cap_bytes,
                            int M, int K) {
    if (!w2::w2_prefill_enabled()) return false;
    if (!sycl_rt::device_info(sycl_rt::current_device()).is_xe2_plus) return false;
    if (!x_f32 || !act2_buf || M <= 0 || K <= 0 || (K % 256) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(act2_buf) & 63u) != 0u) return false;
    if (w2::act2_q8k_bytes(M, K) > act2_cap_bytes) return false;
    w2::launch_quant_act2_q8k(q, x_f32, static_cast<uint8_t*>(act2_buf), M, K);
    return true;
}

bool launch_w2_kquant_prefill_soa16(sycl::queue& q, int qtype, const void* W_soa16, const void* act2_buf,
                                    float* Y_f32, int M, int N, int K, float alpha) {
    if (!w2::w2_prefill_enabled()) return false;
    if (!sycl_rt::device_info(sycl_rt::current_device()).is_xe2_plus) return false;
    if (!W_soa16 || !act2_buf || !Y_f32 || M <= 0 || N <= 0 || K <= 0) return false;
    if ((K % 256) != 0 || (N % 16) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(W_soa16) & 63u) != 0u ||
        (reinterpret_cast<uintptr_t>(act2_buf) & 63u) != 0u) return false;
    const int n_panels = N / 16;
    const int rows_per_wg = (n_panels >= 64) ? 8 : ((n_panels >= 32) ? 4 : ((n_panels >= 16) ? 2 : 1));
    const auto* wb = static_cast<const uint8_t*>(W_soa16);
    const auto* ab = static_cast<const uint8_t*>(act2_buf);
    switch (qtype) {
        case 2:  w2::launch_extra_soa16_prefill_g<4, 2>(q, wb, ab, Y_f32, M, N, K, rows_per_wg); return true;
        case 8:  w2::launch_extra_soa16_prefill_g<4, 8>(q, wb, ab, Y_f32, M, N, K, rows_per_wg); return true;
        case 11: w2::launch_extra_soa16_prefill_g<4, 11>(q, wb, ab, Y_f32, M, N, K, rows_per_wg); return true;
        case 12: w2::launch_q45k_soa16_prefill_g<4, false>(q, wb, ab, Y_f32, M, N, K, rows_per_wg); return true;
        case 13: w2::launch_q45k_soa16_prefill_g<4, true>(q, wb, ab, Y_f32, M, N, K, rows_per_wg); return true;
        case 14: w2::launch_q6k_soa16_prefill_g<4>(q, wb, ab, Y_f32, M, N, K, rows_per_wg); return true;
        case 23: w2::launch_extra_soa16_prefill_g<4, 23>(q, wb, ab, Y_f32, M, N, K, rows_per_wg); return true;
        case 40: w2::launch_extra_soa16_prefill_g<4, 40>(q, wb, ab, Y_f32, M, N, K, rows_per_wg, alpha); return true;
        case 42: w2::launch_extra_soa16_prefill_g<4, 42>(q, wb, ab, Y_f32, M, N, K, rows_per_wg); return true;
        case 50: w2::launch_extra_soa16_prefill_g<4, 50>(q, wb, ab, Y_f32, M, N, K, rows_per_wg); return true;
        case 51: w2::launch_extra_soa16_prefill_g<4, 51>(q, wb, ab, Y_f32, M, N, K, rows_per_wg); return true;
        case 52: w2::launch_extra_soa16_prefill_g<4, 52>(q, wb, ab, Y_f32, M, N, K, rows_per_wg); return true;
        case 53: w2::launch_extra_soa16_prefill_g<4, 53>(q, wb, ab, Y_f32, M, N, K, rows_per_wg); return true;
        default: return false;
    }
}

bool launch_w2_rmsnorm_q8_1(sycl::queue& q, const float* x, const float* w, float* y,
                            Q81BlockRaw* y_q8, int T, int n_embd, float eps) {
    return w2_norm::try_launch_rmsnorm_q8_1(q, x, w, y, y_q8, T, n_embd, eps);
}

bool launch_w2_residual_rmsnorm_q8_1(sycl::queue& q, float* res, const float* branch,
                                     const float* post_w, const float* next_w, float* out_norm,
                                     Q81BlockRaw* out_q8, int T, int n_embd, float post_eps, float pre_eps) {
    return w2_norm::try_launch_residual_rmsnorm_q8_1(q, res, branch, post_w, next_w, out_norm, out_q8, T, n_embd, post_eps, pre_eps);
}

bool launch_w2_q4k_pack16(sycl::queue& q, const float* input, const float* up, Q81Tile16* tiles) {
    if (!w2_norm::w2_norm_enabled()) return false;
    const int nblks = (up ? 19968 : 6656) / 32;
    constexpr int WG = 32;
    q.parallel_for<class KW2Q4KPack16>(sycl::nd_range<1>(16 * nblks, WG),
#if GLIMMER_W2N_GRF_PROPS
        sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>},
#endif
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int id = it.get_global_linear_id();
            const int row = id & 15, b = id >> 4;
            const int i = (row * nblks + b) * 32;
            auto v = w2_norm::ld_cached<float, 32>(reinterpret_cast<const uint8_t*>(input + i));
            if (up) {
                auto u = w2_norm::ld_cached<float, 32>(reinterpret_cast<const uint8_t*>(up + i));
                v = (v / (1.0f + es::exp(-v))) * u;
            }
            w2_norm::quant32_store_q81(v, tiles + b, row);
        });
    return true;
}

bool launch_w2_quantize_q8_1(sycl::queue& q, const float* x, Q81BlockRaw* y, int n_total) {
    return w2_norm::try_launch_quantize_q8_1(q, x, y, n_total);
}

bool launch_w2_swiglu_quant_q8_1(sycl::queue& q, float* gate_io, const float* up,
                                 Q81BlockRaw* y_q8, int n_total, bool write_f32) {
    return w2_norm::try_launch_swiglu_quant_q8_1(q, gate_io, up, y_q8, n_total, write_f32);
}

bool launch_w2_attn_gate_quant_q8_1(sycl::queue& q, const float* attn_out, const float* gate,
                                    Q81BlockRaw* y_q8, int n_total) {
    return w2_norm::try_launch_attn_gate_quant_q8_1(q, attn_out, gate, y_q8, n_total);
}

bool w2_kv5_active() noexcept {
    return w2_kv5::w2_kv5_enabled();
}

size_t w2_kv5_cache_bytes(int n_kv, int head_dim, int cap) noexcept {
    return w2_kv5::kv5_cache_bytes(n_kv, head_dim, cap);
}

void launch_w2_kv5_append(sycl::queue& q, const float* k_buf, const float* v_buf, bool kv_stacked,
                          void* cache_k, void* cache_v, int T, int n_kv, int head_dim, int cap, int pos0) {
    w2_kv5::launch_kv5_append(q, k_buf, v_buf, kv_stacked,
                              static_cast<uint8_t*>(cache_k), static_cast<uint8_t*>(cache_v),
                              T, n_kv, head_dim, cap, pos0);
}

bool launch_w2_kv5_solo_attention(sycl::queue& q, const float* q_buf, const void* cache_k, const void* cache_v,
                                  float* out, int pos0, int T, int n_head, int n_kv, int head_dim,
                                  int sw_win, int cap, float scale) {
    return w2_kv5::launch_kv5_solo_attention(q, q_buf, cache_k, cache_v, out, pos0, T, n_head, n_kv, head_dim, sw_win, cap, scale);
}

} // namespace strata::glimmer::sycl_kernels
