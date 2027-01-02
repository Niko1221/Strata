// engine/src/dsv41/sycl/ds4_sycl_xmx.dp.cpp
// 100% Cleanroom Intel Xe2 Battlemage (bmg-g31 / bmg-g21) ESIMD XMX DPAS Dense GEMM.
// Computes column-major C(m x n, ldc) = alpha * A^T * B + beta * C, i.e., row-major:
//   Y[Tn][ldy] = alpha * X[Tn][ldx] * W[N][lda]^T + beta * Y[Tn][ldy]
// where N = m, Tn = n, K = k, W = A (FP16 or BF16), X = B (FP16 or BF16), Y = C (FP32).
// Uses grf_size<128>, 2D LSC block loads with hardware VNNI transpose on W, L1/L2 2D prefetches,
// and Xe2 xmx::dpas<8, 8> instructions (0 B AOT register spill).

#include "ds4_sycl_rt.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#if __has_include(<sycl/ext/intel/experimental/grf_size_properties.hpp>)
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#define DS4_XMX_GRF_PROP 1
#else
#define DS4_XMX_GRF_PROP 0
#endif

#include <cstdint>
#include <cstdlib>

namespace strata::ds4::sycl_rt {
namespace {

namespace es = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

class Ds4XmxFastF16;
class Ds4XmxFastBf16;
class Ds4XmxSmallF16;
class Ds4XmxSmallBf16;

bool xmx_enabled_env() {
    static const bool on = [] {
        const char* v = std::getenv("DS4_SYCL_XMX");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

template <bool BF16, class Name>
void launch_xmx_fast(sycl::queue& q, const uint16_t* W, int lda, const uint16_t* X, int ldx,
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
#if DS4_XMX_GRF_PROP
    auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<Name>(
            sycl::nd_range<1>(static_cast<size_t>(nbm) * static_cast<size_t>(nbn) * WG, WG),
#if DS4_XMX_GRF_PROP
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
void launch_xmx_small(sycl::queue& q, const uint16_t* W, int lda, const uint16_t* X, int ldx,
                      float* Y, int ldy, int N, int Tn, int K, float alpha, float beta) {
    constexpr int MT = 2, NT = 2;
    constexpr int TM = MT * 8, TN = NT * 16;   // 16M x 32N per thread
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
#if DS4_XMX_GRF_PROP
    auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<Name>(
            sycl::nd_range<1>(static_cast<size_t>(ntm) * static_cast<size_t>(ntn), 1),
#if DS4_XMX_GRF_PROP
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

}  // namespace

bool try_launch_xmx_gemm_tn_f32(sycl::queue& q, int dev, bool is_bf16, int m, int n, int k,
                                float alpha, const uint16_t* A, int lda,
                                const uint16_t* B, int ldb, float beta, float* C, int ldc) {
    if (!xmx_enabled_env()) return false;
    const auto& info = device_info(dev);
    // Per-architecture separation: Xe2 Battlemage (bmg-g31 Arc Pro B70 / bmg-g21 B580) ESIMD XMX DPAS path.
    if (info.arch != IntelArch::BmgG31 && info.arch != IntelArch::BmgG21) return false;
    if (m < 16 || n < 1 || k < 32 || (k % 16) != 0) return false;
    if ((lda % 8) != 0 || (ldb % 8) != 0 || (ldc % 4) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(A) & 63u) != 0u ||
        (reinterpret_cast<uintptr_t>(B) & 63u) != 0u ||
        (reinterpret_cast<uintptr_t>(C) & 63u) != 0u) {
        return false;
    }
    if (is_bf16) {
        if (n >= 64 && m >= 128) launch_xmx_fast<true, Ds4XmxFastBf16>(q, A, lda, B, ldb, C, ldc, m, n, k, alpha, beta);
        else launch_xmx_small<true, Ds4XmxSmallBf16>(q, A, lda, B, ldb, C, ldc, m, n, k, alpha, beta);
    } else {
        if (n >= 64 && m >= 128) launch_xmx_fast<false, Ds4XmxFastF16>(q, A, lda, B, ldb, C, ldc, m, n, k, alpha, beta);
        else launch_xmx_small<false, Ds4XmxSmallF16>(q, A, lda, B, ldb, C, ldc, m, n, k, alpha, beta);
    }
    return true;
}

}  // namespace strata::ds4::sycl_rt
