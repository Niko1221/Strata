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
#include <sycl/ext/intel/esimd.hpp>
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

#if defined(STRATA_NO_DG2_XMX)
#define STRATA_HAVE_XMX_SG16 0
#define STRATA_HAVE_XMX_SG8 0
#elif defined(STRATA_XMX_SG16)
#define STRATA_HAVE_XMX_SG16 1
#define STRATA_HAVE_XMX_SG8 0
#elif defined(STRATA_XMX_SG8_ONLY)
#define STRATA_HAVE_XMX_SG16 0
#define STRATA_HAVE_XMX_SG8 1
#else
#define STRATA_HAVE_XMX_SG16 1
#define STRATA_HAVE_XMX_SG8 1
#endif

template <int SG_, int SGM_, int SGN_, int MT_, int NT_, int KS_>
struct Cfg {
    static constexpr int SGM = SGM_, SGN = SGN_, MT = MT_, NT = NT_, KS = KS_;
    static constexpr int SG = SG_;
    static constexpr int BM = SGM * MT * 8, BN = SGN * NT * SG_, NSG = SGM * SGN, WG = NSG * SG;
};

using Small16 = Cfg<16, 2, 4, 4, 2, 32>;   // 64 x 128 tile (Xe2 SG16)
using Big16   = Cfg<16, 4, 2, 4, 4, 32>;   // 128 x 128 tile (Xe2 SG16)
using Small8  = Cfg<8,  2, 8, 4, 2, 32>;   // 64 x 128 tile (Alchemist SG8)
using Big8    = Cfg<8,  4, 4, 4, 4, 32>;   // 128 x 128 tile (Alchemist SG8)

template <class T, class C, class Name>
void launch_xmx(sycl::queue& q, const T* W, int lda, const T* X, int ldx, float* Y, int ldy, int N, int Tn, int K, float alpha,
                float beta) {
#if STRATA_HAVE_XMX_SG16 || STRATA_HAVE_XMX_SG8
    constexpr int BM = C::BM, BN = C::BN, KS = C::KS, WG = C::WG, SG = C::SG, TN = SG;
    constexpr int LDA = KS + 8, LDB = KS + 8;
    const int mt = (Tn + BM - 1) / BM, nb = (N + BN - 1) / BN;
    strata::kprof::kp(&q, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& h) {
        sycl::local_accessor<T, 1> sa(BM * LDA, h), sb(BN * LDB, h);
        auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
        h.parallel_for<Name>(sycl::nd_range<2>({(size_t) mt, (size_t) nb * WG}, {1, (size_t) WG}), props,
                             [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(SG)]] {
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


#if STRATA_HAVE_XMX_SG16
// BM=128, BN=64, BK=32, 256 threads (16 sub-groups of 16): the weights go to SLM already in the VNNI-2 packed order the DPAS B operand wants
// (a 32-bit word = two consecutive K values of one output column), so joint_matrix_load takes it with layout ext_intel_packed and no
// repacking; the activation rows go to SLM as they are.  Each sub-group owns 16 rows x 32 columns (2 x 2 accumulator tiles of 8 x 16).
// 20 KiB of SLM: 6 work-groups per Xe2 core.  Same layout idea as the owner's Inkling BM=128 GEMM (ink_sy_intelarc_xmx.h); written for
// this engine's operands (activation and weights both BF16 or FP16, FP32 accumulate, alpha / beta epilogue).  K must be a multiple of 32.
constexpr int kSbLd = 136;   // elements per packed row (64 columns x 2 + 8 pad: no bank conflicts on the packed stores)
#ifndef STRATA_PK_KS
#define STRATA_PK_KS 32      // K per step (32 or 64)
#endif
#ifndef STRATA_PK_GRF256
#define STRATA_PK_GRF256 0   // large-GRF mode halves the resident threads; the 4 accumulator tiles do not need it
#endif
template <class T, class Name>
void launch_pk(sycl::queue& q, const T* W, int lda, const T* X, int ldx, float* Y, int ldy, int N, int Tn, int K, float alpha, float beta) {
    constexpr int KS = STRATA_PK_KS, KP = KS / 2, NK16 = KS / 16;
    const int nbm = (Tn + 127) / 128, nbn = (N + 63) / 64;
    strata::kprof::kp(&q, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& h) {
        sycl::local_accessor<T, 1> sA(128 * KS, h);
        sycl::local_accessor<T, 1> sB(KP * kSbLd, h);
        sycl::local_accessor<float, 1> sC(16 * 128, h);
        auto kern = [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = it.get_sub_group();
            const int gid = (int) it.get_group(0);
            const int bn = gid % nbn, bm = gid / nbn;
            const int tid = (int) it.get_local_id(0);
            const int sgi = tid >> 4, lane = tid & 15;
            const int m_base = bm * 128, n_base = bn * 64;
            const int sg_m = sgi >> 1, sg_n = sgi & 1;
            auto sA_mp = sA.template get_multi_ptr<sycl::access::decorated::no>();
            uint16_t* sA_u16 = reinterpret_cast<uint16_t*>(sA_mp.get());
            auto sB_mp = sB.template get_multi_ptr<sycl::access::decorated::no>();
            uint32_t* sB_u32 = reinterpret_cast<uint32_t*>(sB_mp.get());
            float* sC_f = sC.template get_multi_ptr<sycl::access::decorated::no>().get();
            jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16> c00, c10, c01, c11;
            jm::joint_matrix<sycl::sub_group, T, jm::use::a, 8, 16, jm::layout::row_major> a0, a1;
            jm::joint_matrix<sycl::sub_group, T, jm::use::b, 16, 16, jm::layout::ext_intel_packed> b0, b1;
            jm::joint_matrix_fill(sg, c00, 0.0f);
            jm::joint_matrix_fill(sg, c10, 0.0f);
            jm::joint_matrix_fill(sg, c01, 0.0f);
            jm::joint_matrix_fill(sg, c11, 0.0f);
            const int ra = tid >> 1, ka = (tid & 1) * (KS / 2);    // this thread's KS/2 activation values of the K step
            const int gm = m_base + ra;
            for (int k0 = 0; k0 < K; k0 += KS) {
                sycl::vec<uint16_t, 8> xv[KS / 16];
#pragma unroll
                for (int v = 0; v < KS / 16; ++v) xv[v] = sycl::vec<uint16_t, 8>(0);
                if (gm < Tn) {
                    const uint16_t* xp = reinterpret_cast<const uint16_t*>(X) + (size_t) gm * ldx + k0 + ka;
#pragma unroll
                    for (int v = 0; v < KS / 16; ++v) xv[v] = *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(xp + 8 * v);
                }
#pragma unroll
                for (int v = 0; v < KS / 16; ++v) *reinterpret_cast<sycl::vec<uint16_t, 8>*>(&sA_u16[ra * KS + ka + 8 * v]) = xv[v];
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int n = p * 16 + sgi;
                    const int gn = n_base + n;
                    const uint32_t* wp = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint16_t*>(W) + (size_t) gn * lda + k0);
#pragma unroll
                    for (int kb = 0; kb < KS / 32; ++kb)
                        sB_u32[(lane + 16 * kb) * (kSbLd / 2) + n] = (gn < N) ? wp[lane + 16 * kb] : 0u;
                }
                sycl::group_barrier(it.get_group());
#pragma unroll
                for (int ks = 0; ks < NK16; ++ks) {
                    auto pB = sB_mp + ks * 8 * kSbLd + sg_n * 64;
                    jm::joint_matrix_load(sg, b0, pB, kSbLd);
                    jm::joint_matrix_load(sg, b1, pB + 32, kSbLd);
                    jm::joint_matrix_load(sg, a0, sA_mp + (sg_m * 8) * KS + ks * 16, KS);
                    jm::joint_matrix_load(sg, a1, sA_mp + (64 + sg_m * 8) * KS + ks * 16, KS);
                    jm::joint_matrix_mad(sg, c00, a0, b0, c00);
                    jm::joint_matrix_mad(sg, c10, a0, b1, c10);
                    jm::joint_matrix_mad(sg, c01, a1, b0, c01);
                    jm::joint_matrix_mad(sg, c11, a1, b1, c11);
                }
                sycl::group_barrier(it.get_group());
            }
            float* pS = sC_f + sgi * 128;
            const int col0 = n_base + sg_n * 32 + lane, col1 = col0 + 16;
            auto epi = [&](auto& acc, int m_off, int col) {
                jm::joint_matrix_store(sg, acc, sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(pS), 16,
                                       jm::layout::row_major);
                sycl::group_barrier(sg);
                float hv[8];
                for (int r = 0; r < 8; ++r) hv[r] = pS[r * 16 + lane];
                sycl::group_barrier(sg);
                if (col < N) {
                    for (int r = 0; r < 8; ++r) {
                        const int g = m_base + m_off + sg_m * 8 + r;
                        if (g < Tn) {
                            float* y = Y + (size_t) g * ldy + col;
                            const float v = alpha * hv[r];
                            *y = beta == 0.0f ? v : v + beta * *y;
                        }
                    }
                }
            };
            epi(c00, 0, col0);
            epi(c10, 0, col1);
            epi(c01, 64, col0);
            epi(c11, 64, col1);
        };
#if STRATA_PK_GRF256
        auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
        h.parallel_for<Name>(sycl::nd_range<1>((size_t) nbm * nbn * 256, 256), props, kern);
#else
        h.parallel_for<Name>(sycl::nd_range<1>((size_t) nbm * nbn * 256, 256), kern);
#endif
    });
}
class k_pk_f16; class k_pk_bf16;
#endif


#if STRATA_HAVE_XMX_SG16
// ESIMD, no SLM, no barriers: one hardware thread computes a (ES_MT*8) x (ES_NT*16) tile of Y. The activation block (rows x 16 K) and the
// weight blocks come straight from global memory with 2D block loads; the weights are loaded as 32-bit words TRANSPOSED, which is exactly
// the VNNI-2 packed B operand (a dword = two consecutive K of one column), so there is no repacking at all. Out-of-range rows and columns
// read as zero and out-of-range stores are dropped by the block unit. K % 16 == 0, 64-byte aligned bases, pitches multiple of 16 bytes.
#ifndef STRATA_ES_MT
#define STRATA_ES_MT 2
#endif
#ifndef STRATA_ES_NT
#define STRATA_ES_NT 2
#endif
#ifndef STRATA_ES_GRF
#define STRATA_ES_GRF 256
#endif
#ifndef STRATA_ES_PF
#define STRATA_ES_PF 2        // K steps ahead for the prefetches (0 = none)
#endif
namespace es = sycl::ext::intel::esimd;
template <bool BF16, class Name>
void launch_esimd(sycl::queue& q, const uint16_t* W, int lda, const uint16_t* X, int ldx, float* Y, int ldy, int N, int Tn, int K, float alpha, float beta) {
    constexpr int MT = STRATA_ES_MT, NT = STRATA_ES_NT;
    constexpr int TM = MT * 8, TN = NT * 16;
    constexpr auto PA = BF16 ? es::xmx::dpas_argument_type::bf16 : es::xmx::dpas_argument_type::fp16;
    const int ntm = (Tn + TM - 1) / TM, ntn = (N + TN - 1) / TN;
    const int gmb = (ntm + 3) / 4, gnb = (ntn + 3) / 4;   // blocks of 4 x 4 tiles
    const uint32_t* Au = reinterpret_cast<const uint32_t*>(X);
    const uint32_t* Wu = reinterpret_cast<const uint32_t*>(W);
    const unsigned a_w = (unsigned) K * 2 - 1, a_h = (unsigned) Tn - 1, a_p = (unsigned) ldx * 2 - 1;
    const unsigned b_w = (unsigned) K * 2 - 1, b_h = (unsigned) N - 1, b_p = (unsigned) lda * 2 - 1;
    const unsigned y_w = (unsigned) N * 4 - 1, y_h = (unsigned) Tn - 1, y_p = (unsigned) ldy * 4 - 1;
    auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<STRATA_ES_GRF>};
    strata::kprof::kp(&q, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& h) {
        h.parallel_for<Name>(sycl::nd_range<1>((size_t) gmb * gnb * 16, 1), props, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            using namespace sycl::ext::intel::esimd;
            const int gid = (int) it.get_group(0);
            // 4 x 4 blocks of tiles per run of 16 consecutive threads: a row block of A and a column block of B stay in the cache together
            const int grp = 4;
            const int per = grp * grp;
            const int g = gid / per, r = gid % per;
            const int gm = gmb;
            const int mt = ((g % gm) * grp + r / grp), nt = ((g / gm) * grp + r % grp);
            if (mt >= ntm || nt >= ntn) return;
            const int m0 = mt * TM, n0 = nt * TN;
            simd<float, 128> acc[MT][NT];
#pragma unroll
            for (int i = 0; i < MT; ++i)
#pragma unroll
                for (int j = 0; j < NT; ++j) acc[i][j] = 0.0f;
            for (int k = 0; k < K; k += 16) {
                const int kd = k / 2;
                simd<uint32_t, TM * 8> a = load_2d<uint32_t, 8, TM, 1, false, false>(Au, a_w, a_h, a_p, kd, m0);
                simd<int, 128> b[NT];
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    simd<uint32_t, 128> bw = load_2d<uint32_t, 8, 16, 1, true, false>(Wu, b_w, b_h, b_p, kd, n0 + 16 * j);
                    b[j] = bw.template bit_cast_view<int>();
                }
#if STRATA_ES_PF > 0
                if (k + 16 * STRATA_ES_PF < K) {
                    sycl::ext::oneapi::experimental::properties pfp{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>};
                    const int kp = (k + 16 * STRATA_ES_PF) / 2;
                    prefetch_2d<uint32_t, 8, TM, 1>(Au, a_w, a_h, a_p, kp, m0, pfp);
#pragma unroll
                    for (int j = 0; j < NT; ++j) prefetch_2d<uint32_t, 8, 16, 1>(Wu, b_w, b_h, b_p, kp, n0 + 16 * j, pfp);
                }
#endif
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
class k_es_f16; class k_es_bf16;

// High-occupancy L1/L2-shared Xe2 ESIMD XMX GEMM (0 B spill, 0 B SLM, 0 barriers):
//   Same proven 16M x 32N per ESIMD thread (MT=2, NT=2 -> 32 GRFs accumulators, ~60 GRFs total),
//   upgraded to:
//     1. grf_size<128> (2x EU occupancy = 64 HW threads / Xe2 core, 0 B register spill)
//     2. Local = 16 (4 M-threads x 4 N-threads = 64M x 128N per WG co-resident on the same Xe2 core -> 4x A + 4x B L1 sharing)
//     3. PANEL_N = 8 L2 cache swizzle across 64M x 128N WGs (keeps A & W hot in B70's 24 MiB L2)
//     4. Unconditional per-thread prefetch_2d (2 steps ahead) -> zero cross-thread race.
template <bool BF16, class Name>
void launch_esimd_fast(sycl::queue& q, const uint16_t* W, int lda, const uint16_t* X, int ldx,
                       float* Y, int ldy, int N, int Tn, int K, float alpha, float beta) {
    constexpr int MT = 2, NT = 2;
    constexpr int TM = MT * 8, TN = NT * 16;   // 16M x 32N per thread
    constexpr int WGM = 4, WGN = 4, WG = WGM * WGN;
    constexpr int BM = WGM * TM, BN = WGN * TN;  // 64M x 128N per WG
    constexpr int kPanelN = 8;
    constexpr auto PA = BF16 ? es::xmx::dpas_argument_type::bf16 : es::xmx::dpas_argument_type::fp16;
    const int nbm = (Tn + BM - 1) / BM;
    const int nbn = (N + BN - 1) / BN;
    const uint32_t* Au = reinterpret_cast<const uint32_t*>(X);
    const uint32_t* Wu = reinterpret_cast<const uint32_t*>(W);
    const unsigned a_w = (unsigned) K * 2 - 1, a_h = (unsigned) Tn - 1, a_p = (unsigned) ldx * 2 - 1;
    const unsigned b_w = (unsigned) K * 2 - 1, b_h = (unsigned) N - 1, b_p = (unsigned) lda * 2 - 1;
    const unsigned y_w = (unsigned) N * 4 - 1, y_h = (unsigned) Tn - 1, y_p = (unsigned) ldy * 4 - 1;
    auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    strata::kprof::kp(&q, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& h) {
        h.parallel_for<Name>(
            sycl::nd_range<1>((size_t) nbm * (size_t) nbn * WG, WG),
            props,
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                using namespace sycl::ext::intel::esimd;
                const int wg_id = (int) it.get_group(0);
                const int lid = (int) it.get_local_id(0);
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
class k_esf_f16; class k_esf_bf16;
#endif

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

class k_x_f16_s16; class k_x_f16_b16; class k_x_bf16_s16; class k_x_bf16_b16;
class k_x_f16_s8;  class k_x_f16_b8;  class k_x_bf16_s8;  class k_x_bf16_b8;
class k_p_f16; class k_p_bf16;

bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }
}  // namespace

bool gemm_tn(sycl::queue& q, Elem e, const uint16_t* W, int64_t lda, const uint16_t* X, int64_t ldx, float* Y, int64_t ldy,
             int64_t N, int64_t T, int64_t K, float alpha, float beta) {
    if (N <= 0 || T <= 0 || K <= 0) return true;
    static const bool force_plain = [] { const char* v = std::getenv("STRATA_DENSE_GEMM_PLAIN"); return v && v[0] == '1'; }();
    const auto gen = strata::intel_gpu_gen(q.get_device());
    const bool is_bmg = (gen == strata::IntelGpuGen::Battlemage);
    const bool is_alch = (gen == strata::IntelGpuGen::Alchemist);
#if STRATA_HAVE_XMX_SG16 && STRATA_HAVE_XMX_SG8
    const bool arch_has_xmx = is_bmg || is_alch;
#elif STRATA_HAVE_XMX_SG16
    const bool arch_has_xmx = is_bmg;
#elif STRATA_HAVE_XMX_SG8
    const bool arch_has_xmx = is_alch;
#else
    const bool arch_has_xmx = false;
#endif
    const bool xmx_ok = arch_has_xmx && !force_plain && K % 8 == 0 && lda % 8 == 0 && ldx % 8 == 0 && aligned16(W) && aligned16(X) &&
                        N < (1 << 30) && T < (1 << 30) && K < (1 << 30) && lda < (1 << 30) && ldx < (1 << 30) && ldy < (1 << 30);
#if STRATA_HAVE_XMX_SG16
    if (xmx_ok && is_bmg) {
        // the ESIMD kernel (about 70 TFLOP/s against 31 for the SLM one in the standalone bench); STRATA_DENSE_GEMM_ESIMD=0 turns it off
        static const bool es_on = [] { const char* v = std::getenv("STRATA_DENSE_GEMM_ESIMD"); return !(v && v[0] == '0'); }();
        static const bool es_fast = [] { const char* v = std::getenv("STRATA_ES_FAST"); return !(v && v[0] == '0'); }();
        if (es_on && T >= 32 && K % 16 == 0 && ldy % 4 == 0 && (reinterpret_cast<uintptr_t>(W) & 63u) == 0 &&
            (reinterpret_cast<uintptr_t>(X) & 63u) == 0 && (reinterpret_cast<uintptr_t>(Y) & 63u) == 0 && N >= 16) {
            if (es_fast && N >= 128 && T >= 64) {
                if (e == Elem::f16) launch_esimd_fast<false, k_esf_f16>(q, W, (int) lda, X, (int) ldx, Y, (int) ldy, (int) N, (int) T, (int) K, alpha, beta);
                else launch_esimd_fast<true, k_esf_bf16>(q, W, (int) lda, X, (int) ldx, Y, (int) ldy, (int) N, (int) T, (int) K, alpha, beta);
                return true;
            }
            if (e == Elem::f16) launch_esimd<false, k_es_f16>(q, W, (int) lda, X, (int) ldx, Y, (int) ldy, (int) N, (int) T, (int) K, alpha, beta);
            else launch_esimd<true, k_es_bf16>(q, W, (int) lda, X, (int) ldx, Y, (int) ldy, (int) N, (int) T, (int) K, alpha, beta);
            return true;
        }
        static const bool pk_off = [] { const char* v = std::getenv("STRATA_DENSE_GEMM_PK"); return v && v[0] == '0'; }();
        if (!pk_off && T >= 128 && K % STRATA_PK_KS == 0 && lda % 2 == 0) {
            if (e == Elem::f16)
                launch_pk<half, k_pk_f16>(q, reinterpret_cast<const half*>(W), (int) lda, reinterpret_cast<const half*>(X), (int) ldx, Y, (int) ldy, (int) N,
                                          (int) T, (int) K, alpha, beta);
            else
                launch_pk<bf16, k_pk_bf16>(q, reinterpret_cast<const bf16*>(W), (int) lda, reinterpret_cast<const bf16*>(X), (int) ldx, Y, (int) ldy, (int) N,
                                           (int) T, (int) K, alpha, beta);
            return true;
        }
        const bool few = T <= 64;
        if (e == Elem::f16) {
            auto w = reinterpret_cast<const half*>(W);
            auto x = reinterpret_cast<const half*>(X);
            if (few) launch_xmx<half, Small16, k_x_f16_s16>(q, w, (int) lda, x, (int) ldx, Y, (int) ldy, (int) N, (int) T, (int) K, alpha, beta);
            else launch_xmx<half, Big16, k_x_f16_b16>(q, w, (int) lda, x, (int) ldx, Y, (int) ldy, (int) N, (int) T, (int) K, alpha, beta);
        } else {
            auto w = reinterpret_cast<const bf16*>(W);
            auto x = reinterpret_cast<const bf16*>(X);
            if (few) launch_xmx<bf16, Small16, k_x_bf16_s16>(q, w, (int) lda, x, (int) ldx, Y, (int) ldy, (int) N, (int) T, (int) K, alpha, beta);
            else launch_xmx<bf16, Big16, k_x_bf16_b16>(q, w, (int) lda, x, (int) ldx, Y, (int) ldy, (int) N, (int) T, (int) K, alpha, beta);
        }
        return true;
    }
#endif
#if STRATA_HAVE_XMX_SG8
    if (xmx_ok && is_alch) {
        const bool few = T <= 64;
        if (e == Elem::f16) {
            auto w = reinterpret_cast<const half*>(W);
            auto x = reinterpret_cast<const half*>(X);
            if (few) launch_xmx<half, Small8, k_x_f16_s8>(q, w, (int) lda, x, (int) ldx, Y, (int) ldy, (int) N, (int) T, (int) K, alpha, beta);
            else launch_xmx<half, Big8, k_x_f16_b8>(q, w, (int) lda, x, (int) ldx, Y, (int) ldy, (int) N, (int) T, (int) K, alpha, beta);
        } else {
            auto w = reinterpret_cast<const bf16*>(W);
            auto x = reinterpret_cast<const bf16*>(X);
            if (few) launch_xmx<bf16, Small8, k_x_bf16_s8>(q, w, (int) lda, x, (int) ldx, Y, (int) ldy, (int) N, (int) T, (int) K, alpha, beta);
            else launch_xmx<bf16, Big8, k_x_bf16_b8>(q, w, (int) lda, x, (int) ldx, Y, (int) ldy, (int) N, (int) T, (int) K, alpha, beta);
        }
        return true;
    }
#endif
    if (e == Elem::f16)
        launch_plain<half, k_p_f16>(q, reinterpret_cast<const half*>(W), lda, reinterpret_cast<const half*>(X), ldx, Y, ldy, N, T, K, alpha, beta);
    else
        launch_plain<bf16, k_p_bf16>(q, reinterpret_cast<const bf16*>(W), lda, reinterpret_cast<const bf16*>(X), ldx, Y, ldy, N, T, K, alpha, beta);
    return true;
}

}  // namespace strata::prefill::xmxd
