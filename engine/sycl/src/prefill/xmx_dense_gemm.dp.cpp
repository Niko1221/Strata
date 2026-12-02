// The dense prompt GEMM on the XMX units. See include/strata/prefill/xmx_dense_gemm.hpp.
//
// A SLM-tiled joint_matrix kernel in the shape of xmx_moe.dp.cpp's grouped FP16 GEMM, with what a dense product needs on top:
// BF16 as well as FP16 inputs, any N and T (zero-filled edge tiles, bounded stores), K a multiple of 8 (16-byte loads; the
// tail of a K step is zero-filled), alpha / beta in the epilogue. Shapes it does not take (K % 8 != 0, unaligned pointers or
// leading dimensions) go to a plain tiled FMA kernel: slow, exact the same product, never wrong.
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include "strata/kprof.hpp"
#include "strata/sycl_queue.hpp"
#include "strata/prefill/xmx_dense_gemm.hpp"

namespace strata::prefill::xmxd {
namespace {
namespace jm = sycl::ext::oneapi::experimental::matrix;
using half = sycl::half;
using bf16 = sycl::ext::oneapi::bfloat16;

#ifdef STRATA_XMX_SG16
constexpr int kSgW = 16;
#else
constexpr int kSgW = 8;
#endif

template <int SGM_, int SGN_, int MT_, int NT_, int KS_>
struct Cfg {
    static constexpr int SGM = SGM_, SGN = SGN_, MT = MT_, NT = NT_, KS = KS_;
    static constexpr int SG = kSgW;
    static constexpr int BM = SGM * MT * 8, BN = SGN * NT * kSgW, NSG = SGM * SGN, WG = NSG * SG;
};

#ifdef STRATA_XMX_SG16
using Small = Cfg<2, 4, 4, 2, 32>;   // 64 x 128 tile
using Big = Cfg<4, 2, 4, 4, 32>;     // 128 x 128 tile
#else
using Small = Cfg<2, 8, 4, 2, 32>;
using Big = Cfg<4, 4, 4, 4, 32>;
#endif

template <class T, class C, class Name>
void launch_xmx(sycl::queue& q, const T* W, int lda, const T* X, int ldx, float* Y, int ldy, int N, int Tn, int K, float alpha,
                float beta) {
#ifndef STRATA_NO_DG2_XMX
    constexpr int BM = C::BM, BN = C::BN, KS = C::KS, WG = C::WG, SG = C::SG, TN = kSgW;
    constexpr int LDA = KS + 8, LDB = KS + 8;
    const int mt = (Tn + BM - 1) / BM, nb = (N + BN - 1) / BN;
    strata::kprof::kp(&q, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& h) {
        sycl::local_accessor<T, 1> sa(BM * LDA, h), sb(BN * LDB, h);
        auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
        h.parallel_for<Name>(sycl::nd_range<2>({(size_t) mt, (size_t) nb * WG}, {1, (size_t) WG}), props,
                             [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kSgW)]] {
            auto sg = it.get_sub_group();
            const int m0 = (int) it.get_group(0) * BM;
            const int n0 = (int) it.get_group(1) * BN;
            const int rows = sycl::min(BM, Tn - m0);
            const int cols = sycl::min(BN, N - n0);
            const T* Xe = X + (size_t) m0 * ldx;
            const T* We = W + (size_t) n0 * lda;
            const int lid = (int) it.get_local_id(1), sgid = lid / SG;
            const int sgm = sgid / C::SGN, sgn = sgid % C::SGN;
            jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, TN> acc[C::MT][C::NT];
            for (int i = 0; i < C::MT; ++i)
                for (int j = 0; j < C::NT; ++j) jm::joint_matrix_fill(sg, acc[i][j], 0.0f);
            T* pa = sa.template get_multi_ptr<sycl::access::decorated::no>().get();
            T* pb = sb.template get_multi_ptr<sycl::access::decorated::no>().get();
            for (int k0 = 0; k0 < K; k0 += KS) {
                constexpr int VA = BM * KS / 8, VB = BN * KS / 8;
                for (int v = lid; v < VA; v += WG) {
                    const int r = v / (KS / 8), c = (v % (KS / 8)) * 8;
                    sycl::vec<uint16_t, 8> x(0);
                    if (r < rows && k0 + c < K) x = *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(Xe + (size_t) r * ldx + k0 + c);
                    *reinterpret_cast<sycl::vec<uint16_t, 8>*>(pa + r * LDA + c) = x;
                }
                for (int v = lid; v < VB; v += WG) {
                    const int r = v / (KS / 8), c = (v % (KS / 8)) * 8;
                    sycl::vec<uint16_t, 8> x(0);
                    if (r < cols && k0 + c < K) x = *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(We + (size_t) r * lda + k0 + c);
                    *reinterpret_cast<sycl::vec<uint16_t, 8>*>(pb + r * LDB + c) = x;
                }
                it.barrier(sycl::access::fence_space::local_space);
                for (int kk = 0; kk < KS; kk += 16) {
                    jm::joint_matrix<sycl::sub_group, T, jm::use::a, 8, 16, jm::layout::row_major> a[C::MT];
                    jm::joint_matrix<sycl::sub_group, T, jm::use::b, 16, TN, jm::layout::col_major> b[C::NT];
                    for (int i = 0; i < C::MT; ++i)
                        jm::joint_matrix_load(sg, a[i], sa.template get_multi_ptr<sycl::access::decorated::no>() +
                                                            (sgm * C::MT * 8 + i * 8) * LDA + kk, LDA);
                    for (int j = 0; j < C::NT; ++j)
                        jm::joint_matrix_load(sg, b[j], sb.template get_multi_ptr<sycl::access::decorated::no>() +
                                                            (sgn * C::NT * TN + j * TN) * LDB + kk, LDB);
                    for (int i = 0; i < C::MT; ++i)
                        for (int j = 0; j < C::NT; ++j) jm::joint_matrix_mad(sg, acc[i][j], a[i], b[j], acc[i][j]);
                }
                it.barrier(sycl::access::fence_space::local_space);
            }
            // epilogue: each sub-group moves its 8 x TN accumulator tiles through its own SLM slice (the A tile's space,
            // free after the last barrier), then writes alpha * acc + beta * Y with the row and column bounds
            float* st = reinterpret_cast<float*>(pa) + sgid * 8 * TN;
            const int ln = (int) sg.get_local_linear_id();
            for (int i = 0; i < C::MT; ++i) {
                const int r = sgm * C::MT * 8 + i * 8;
                if (r >= rows) continue;
                for (int j = 0; j < C::NT; ++j) {
                    const int c = sgn * C::NT * TN + j * TN;
                    if (c >= cols) continue;
                    jm::joint_matrix_store(sg, acc[i][j],
                        sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(st),
                        TN, jm::layout::row_major);
                    sycl::group_barrier(sg);
                    const int lim = sycl::min(8, rows - r);
                    if (c + ln < cols) {
                        for (int rr = 0; rr < lim; ++rr) {
                            float* y = Y + (size_t) (m0 + r + rr) * ldy + n0 + c + ln;
                            const float v = alpha * st[rr * TN + ln];
                            *y = beta == 0.0f ? v : v + beta * *y;
                        }
                    }
                    sycl::group_barrier(sg);
                }
            }
        });
    });
#else
    (void) q; (void) W; (void) lda; (void) X; (void) ldx; (void) Y; (void) ldy; (void) N; (void) Tn; (void) K; (void) alpha; (void) beta;
    std::fprintf(stderr, "xmx dense gemm: the XMX kernel is not built for this device (STRATA_NO_DG2_XMX)\n");
    std::exit(1);
#endif
}

// the plain kernel: a 16 x 16 output tile per work-group, K in steps of 16 through SLM
template <class T>
float to_f32(T v);
template <> inline float to_f32<half>(half v) { return (float) v; }
template <> inline float to_f32<bf16>(bf16 v) { return (float) v; }

template <class T, class Name>
void launch_plain(sycl::queue& q, const T* W, int64_t lda, const T* X, int64_t ldx, float* Y, int64_t ldy, int64_t N, int64_t Tn,
                  int64_t K, float alpha, float beta) {
    constexpr int B = 16;
    const size_t gn = (size_t) ((N + B - 1) / B) * B, gt = (size_t) ((Tn + B - 1) / B) * B;
    strata::kprof::kp(&q, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 2> sw(sycl::range<2>(B, B), h), sx(sycl::range<2>(B, B), h);
        h.parallel_for<Name>(sycl::nd_range<2>({gt, gn}, {B, B}), [=](sycl::nd_item<2> it) {
            const int64_t t = (int64_t) it.get_global_id(0), n = (int64_t) it.get_global_id(1);
            const int lt = (int) it.get_local_id(0), ln = (int) it.get_local_id(1);
            const int64_t t0 = (int64_t) it.get_group(0) * B, n0 = (int64_t) it.get_group(1) * B;
            float acc = 0.0f;
            for (int64_t k0 = 0; k0 < K; k0 += B) {
                const int64_t k = k0 + ln;
                sx[lt][ln] = (t0 + lt < Tn && k < K) ? to_f32<T>(X[(t0 + lt) * ldx + k]) : 0.0f;
                const int64_t k2 = k0 + lt;
                sw[lt][ln] = (n0 + ln < N && k2 < K) ? to_f32<T>(W[(n0 + ln) * lda + k2]) : 0.0f;
                it.barrier(sycl::access::fence_space::local_space);
                for (int kk = 0; kk < B; ++kk) acc = sycl::fma(sx[lt][kk], sw[kk][ln], acc);
                it.barrier(sycl::access::fence_space::local_space);
            }
            if (t < Tn && n < N) {
                float* y = Y + t * ldy + n;
                const float v = alpha * acc;
                *y = beta == 0.0f ? v : v + beta * *y;
            }
        });
    });
}

class k_x_f16_s; class k_x_f16_b; class k_x_bf16_s; class k_x_bf16_b; class k_p_f16; class k_p_bf16;

bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }
}  // namespace

bool gemm_tn(sycl::queue& q, Elem e, const uint16_t* W, int64_t lda, const uint16_t* X, int64_t ldx, float* Y, int64_t ldy,
             int64_t N, int64_t T, int64_t K, float alpha, float beta) {
    if (N <= 0 || T <= 0 || K <= 0) return true;
    static const bool force_plain = [] { const char* v = std::getenv("STRATA_DENSE_GEMM_PLAIN"); return v && v[0] == '1'; }();
#ifndef STRATA_NO_DG2_XMX
    const bool xmx_ok = !force_plain && K % 8 == 0 && lda % 8 == 0 && ldx % 8 == 0 && aligned16(W) && aligned16(X) &&
                        N < (1 << 30) && T < (1 << 30) && K < (1 << 30) && lda < (1 << 30) && ldx < (1 << 30) && ldy < (1 << 30);
#else
    const bool xmx_ok = false;
#endif
    if (xmx_ok) {
        const bool few = T <= 64;
        if (e == Elem::f16) {
            auto w = reinterpret_cast<const half*>(W);
            auto x = reinterpret_cast<const half*>(X);
            if (few) launch_xmx<half, Small, k_x_f16_s>(q, w, (int) lda, x, (int) ldx, Y, (int) ldy, (int) N, (int) T, (int) K, alpha, beta);
            else launch_xmx<half, Big, k_x_f16_b>(q, w, (int) lda, x, (int) ldx, Y, (int) ldy, (int) N, (int) T, (int) K, alpha, beta);
        } else {
            auto w = reinterpret_cast<const bf16*>(W);
            auto x = reinterpret_cast<const bf16*>(X);
            if (few) launch_xmx<bf16, Small, k_x_bf16_s>(q, w, (int) lda, x, (int) ldx, Y, (int) ldy, (int) N, (int) T, (int) K, alpha, beta);
            else launch_xmx<bf16, Big, k_x_bf16_b>(q, w, (int) lda, x, (int) ldx, Y, (int) ldy, (int) N, (int) T, (int) K, alpha, beta);
        }
        return true;
    }
    if (e == Elem::f16)
        launch_plain<half, k_p_f16>(q, reinterpret_cast<const half*>(W), lda, reinterpret_cast<const half*>(X), ldx, Y, ldy, N, T, K, alpha, beta);
    else
        launch_plain<bf16, k_p_bf16>(q, reinterpret_cast<const bf16*>(W), lda, reinterpret_cast<const bf16*>(X), ldx, Y, ldy, N, T, K, alpha, beta);
    return true;
}

}  // namespace strata::prefill::xmxd
