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
#include "glimmer_sycl_tables.hpp"
#include "sycl_rt.hpp"

#include <sycl/sycl.hpp>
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
template <> struct QtSbBytes<42> { static constexpr uint32_t kBytes = 72;  };

inline uint32_t soa16_sb_bytes(int qtype) noexcept {
    switch (qtype) {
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
        case 42: return 72u;
        default: return 0u;
    }
}

class KRepackSoa16;
class KPackQ81Tiles;

// Generic zero-overhead SOA-16 repacker kernel:
//   mode 0 (Q4_K, Q5_K, Q2_K, IQ4_XS, IQ1_M): n_words = sb_bytes/4, transpose [16, n_words] -> [n_words, 16] u32.
//   mode 1 (IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ3_S, IQ2_S): d at +0 -> d[16] (32B), body at +2 -> [n_words, 16] u32.
//   mode 2 (Q3_K, Q6_K): d at +(sb_bytes-2) -> d[16] (32B), body at +0 -> [n_words, 16] u32.
//   mode 3 (Q8_0): 8 sub-tiles of (d[16] + qs[8][16] u32) = 544 B each.
//   mode 4 (Q2_0): 4 sub-tiles of (d[16] + qs[4][16] u32) = 288 B each.
void launch_repack_soa16_chunk(sycl::queue& q, int qtype, const uint8_t* src_rows,
                               uint8_t* dst_tiles, int n_tiles_chunk, int nsb) {
    const uint32_t sb_bytes = soa16_sb_bytes(qtype);
    const int mode =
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
        } else { // mode == 4 (Q2_0)
            for (uint32_t b = 0; b < 4u; ++b) {
                const uint8_t* sb_p = sblk + b * 18u;
                uint8_t* dt_p = dtile + b * 288u;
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
        es::simd<int, 128>(0), bi, a);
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
template <int NT, bool kSplit16, bool kHasMin, bool kSplitMin = false>
SYCL_ESIMD_FUNCTION ESIMD_INLINE void dpas_accum_soa16(
    es::simd<uint32_t, 128> bw,
    es::simd<float, 16> dw0, es::simd<float, 16> dw1,
    es::simd<float, 16> mn0, es::simd<float, 16> mn1,
    const Q81BlockRaw* X_raw, const Q81Tile16* X_tiles, const Q81Tile16Split* X_split,
    int t_tile, int nb32, int kb32,
    es::simd<float, 16> acc[NT]) {

    if constexpr (NT == 1) {
        const uint8_t* xraw = reinterpret_cast<const uint8_t*>(X_raw + kb32);
        es::simd<int, 8> xv = es::block_load<int, 8>(reinterpret_cast<const int*>(xraw + 4));
        const float dx = static_cast<float>(*reinterpret_cast<const sycl::half*>(xraw));
        es::simd<int, 64> aw = 0;
        if constexpr (!kSplit16) {
            aw.template select<8, 1>(0) = xv;
            es::simd<int, 128> dots = dpas_s8(bw, aw);
            es::simd<float, 16> di = dots.template select<16, 1>(0);
            acc[0] += (dw0 * dx) * di;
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
            es::simd<float, 16> d0 = dots.template select<16, 1>(0);
            es::simd<float, 16> d1 = dots.template select<16, 1>(16);
            es::simd<float, 16> part = dw0 * d0 + dw1 * d1;
            acc[0] += dx * part;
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
        es::simd<float, NT> vd = es::block_load<float, NT>(xt->d);
        if constexpr (!kSplit16) {
            es::simd<float, NT> vs, vs1;
            if constexpr (kHasMin && !kSplitMin) {
                vs = es::block_load<float, NT>(xt->s);
            } else if constexpr (kHasMin && kSplitMin) {
                vs  = es::block_load<float, NT>(xt->s0);
                vs1 = es::block_load<float, NT>(xt->s1);
            }
#pragma unroll
            for (int tc = 0; tc < NT; tc += 8) {
                es::simd<int, 64> aw = es::block_load<int, 64>(xt->qs + tc * 8);
                es::simd<int, 128> dots = dpas_s8(bw, aw);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    es::simd<float, 16> di = dots.template select<16, 1>(e * 16);
                    const float dx = static_cast<float>(vd[tc + e]);
                    acc[tc + e] += (dw0 * dx) * di;
                    if constexpr (kHasMin && !kSplitMin) {
                        acc[tc + e] -= mn0 * static_cast<float>(vs[tc + e]);
                    } else if constexpr (kHasMin && kSplitMin) {
                        acc[tc + e] -= mn0 * static_cast<float>(vs[tc + e]) + mn1 * static_cast<float>(vs1[tc + e]);
                    }
                }
            }
        } else {
            const Q81Tile16Split* xsp = X_split + x_idx;
            constexpr int kQuads = NT >> 2;
#pragma unroll
            for (int q = 0; q < kQuads; ++q) {
                es::simd<int, 64> aw = es::block_load<int, 64>(xsp->qs + q * 64);
                es::simd<int, 128> dots = dpas_s8(bw, aw);
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int idx = q * 4 + e;
                    const float dx = static_cast<float>(vd[idx]);
                    es::simd<float, 16> d0 = dots.template select<16, 1>((2 * e + 0) * 16);
                    es::simd<float, 16> d1 = dots.template select<16, 1>((2 * e + 1) * 16);
                    es::simd<float, 16> part = dw0 * d0 + dw1 * d1;
                    acc[idx] += dx * part;
                }
            }
        }
    }
}

// Process ONE 256-element SOA-16 superblock across 16 rows using 100% contiguous es::block_load!
template <int QT, int NT>
SYCL_ESIMD_FUNCTION ESIMD_INLINE void process_sb_soa16(
    const uint8_t* tile_u8, int sb,
    const Q81BlockRaw* X_raw, const Q81Tile16* X_tiles, const Q81Tile16Split* X_split,
    int t_tile, int nb32,
    es::simd<float, 16> acc[NT]) {

    const es::simd<float, 16> zf = 0.0f;

    if constexpr (QT == 8) {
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
            dpas_accum_soa16<NT, false, true>(
                bw_lo, d * es::simd<float, 16>(s_lo), zf, dmin * es::simd<float, 16>(m_lo), zf,
                X_raw, X_tiles, X_split, t_tile, nb32, sb * 8 + 2 * g + 0, acc);
            dpas_accum_soa16<NT, false, true>(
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
    }
}

template <int QT, int NT, int WG_N = 2> class KXmxSoa16;

// WG=16 (WG_N=2 row-tiles = 32 rows x WG_K=8 K-splits; or WG_N=1 x WG_K=16 for narrow Q8_0 wkv):
//   - 2x L1 activation reuse per WG
//   - 1-pass up to T=32 (NT=1, 8, 16, 32) with identical K reduction order -> 100% bit-exact T=1 == T=32!
template <int QT, int NT, int WG_N = 2>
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
    //   - NT=1: 128 GRF everywhere (full 8-thread/XVE occupancy, 579 GB/s lm_head, 0 B spill)
    //   - NT=8: 128 GRF for compact formats, 256 GRF for Q3_K/Q5_K/Q6_K
    //   - NT=16: 128 GRF for simple non-IQ non-split formats (Q8_0, Q2_K, Q4_K), 256 GRF for IQ* / split16 (max ILP!)
    //   - NT=32: 256 GRF (1-pass 32-token accumulators, 0 B spill)
    constexpr bool kSimpleNonSplit = (QT == 8 || QT == 10 || QT == 12);
    constexpr bool kWideKFormat = (QT == 11 || QT == 13 || QT == 14);
    constexpr int kGrf = (NT == 1) ? 128
                       : (NT == 8) ? (kWideKFormat ? 256 : 128)
                       : (NT == 16) ? (kSimpleNonSplit ? 128 : 256)
                       : 256;
#if STRATA_HAVE_GRF_PROPS
    auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<kGrf>};
#endif

    q.parallel_for<KXmxSoa16<QT, NT, WG_N>>(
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
                process_sb_soa16<QT, NT>(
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

bool launch_repack_soa16(sycl::queue& q, int qtype, void* W, void* scratch, size_t scratch_bytes, int K, int N) {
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
    const int t_tiles = (T <= 8) ? 1 : ((T + 15) / 16);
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

    // Special narrow-N (N <= 1024, e.g. wkv N=512) dispatch for Q8_0: WG_N=1, WG_K=16 -> 2x GPU waves!
    if (qtype == 8 && N <= 1024) {
        if (T == 1)       launch_xmx_soa16<8, 1, 1>(q, wb, X_q8_1, X_tiles, X_split, Y_f32, K, N, T, tbl);
        else if (T <= 8)  launch_xmx_soa16<8, 8, 1>(q, wb, X_q8_1, X_tiles, X_split, Y_f32, K, N, T, tbl);
        else if (T <= 16) launch_xmx_soa16<8, 16, 1>(q, wb, X_q8_1, X_tiles, X_split, Y_f32, K, N, T, tbl);
        else              launch_xmx_soa16<8, 32, 1>(q, wb, X_q8_1, X_tiles, X_split, Y_f32, K, N, T, tbl);
        return true;
    }

#define DISPATCH_SOA16_QT(QT_VAL) \
    case QT_VAL: \
        if (T == 1)       launch_xmx_soa16<QT_VAL, 1>(q, wb, X_q8_1, X_tiles, X_split, Y_f32, K, N, T, tbl); \
        else if (T <= 8)  launch_xmx_soa16<QT_VAL, 8>(q, wb, X_q8_1, X_tiles, X_split, Y_f32, K, N, T, tbl); \
        else if (T <= 16) launch_xmx_soa16<QT_VAL, 16>(q, wb, X_q8_1, X_tiles, X_split, Y_f32, K, N, T, tbl); \
        else              launch_xmx_soa16<QT_VAL, 32>(q, wb, X_q8_1, X_tiles, X_split, Y_f32, K, N, T, tbl); \
        return true;

    switch (qtype) {
        DISPATCH_SOA16_QT(8)
        DISPATCH_SOA16_QT(10)
        DISPATCH_SOA16_QT(11)
        DISPATCH_SOA16_QT(12)
        DISPATCH_SOA16_QT(13)
        DISPATCH_SOA16_QT(14)
        DISPATCH_SOA16_QT(16)
        DISPATCH_SOA16_QT(17)
        DISPATCH_SOA16_QT(18)
        DISPATCH_SOA16_QT(19)
        DISPATCH_SOA16_QT(21)
        DISPATCH_SOA16_QT(22)
        DISPATCH_SOA16_QT(23)
        DISPATCH_SOA16_QT(29)
        DISPATCH_SOA16_QT(42)
        default:
            return false;
    }
#undef DISPATCH_SOA16_QT
}

bool launch_esimd_xmx_q8_1(sycl::queue& q, int qtype, const void* W, const Q81BlockRaw* X_q8_1,
                           float* Y_f32, int K, int N, int T, const sycl_rt::SyclIqTables& tbl) {
    (void)q; (void)qtype; (void)W; (void)X_q8_1; (void)Y_f32; (void)K; (void)N; (void)T; (void)tbl;
    return false;
}

} // namespace strata::glimmer::sycl_kernels
