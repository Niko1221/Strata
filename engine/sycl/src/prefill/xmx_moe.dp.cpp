// A770 port: grouped FP16 XMX GEMM for the prompt path's experts (STRATA_PF_XMX=1).
// Y[r][n] = sum_k X[r][k] * W_e[n][k] for each expert e of a group, its rows r in [row0 + off[e], row0 + off[e+1]).
// One launch per group instead of one oneMKL call per expert.  joint_matrix 8x8x16 (DG2), SLM-tiled, 256 GRF.
// Measured standalone on the A770 (64 experts, gamma-distributed rows, vs per-expert oneMKL): down 6.1x at mean 40
// rows, 2.8x at 160, 1.75x at 320; gate/up 3.0x / 1.46x / 0.79x (oneMKL wins above ~250 rows: the caller picks).
#include <sycl/sycl.hpp>
#include "strata/kprof.hpp"
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <cstdlib>
#include <cstdio>
#include "strata/sycl_queue.hpp"
#include "strata/prefill/xmx_moe.hpp"

namespace strata::prefill::xmx {
namespace {
using half = sycl::half;
namespace jm = sycl::ext::oneapi::experimental::matrix;
// Sub-group width = the XMX tile's N: 8 on Alchemist (DG2, joint_matrix 8x8x16), 16 on Xe2 (Battlemage, 8x16x16).
// Pure AOT builds compile only their target's width; SPIR-V / fat builds compile both per-kernel modules and dispatch at run time.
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

struct Grp {
    const half* w[kMaxGroup];
    int off[kMaxGroup + 1];     // rows, relative to row0
    int tstart[kMaxGroup + 1];  // first M-tile of each expert
    int n;
};

template <int SG_, int SGM_, int SGN_, int MT_, int NT_, int KS_>
struct Cfg {
    static constexpr int SGM = SGM_, SGN = SGN_, MT = MT_, NT = NT_, KS = KS_;
    static constexpr int SG = SG_;
    static constexpr int BM = SGM * MT * 8, BN = SGN * NT * SG_, NSG = SGM * SGN, WG = NSG * SG;
};

template <class C, class Name>
void launch(sycl::queue& q, const half* X, float* Y, const Grp& gp, int ntiles, int N, int K) {
    constexpr int BM = C::BM, BN = C::BN, KS = C::KS, WG = C::WG, SG = C::SG;
    constexpr int LDA = KS + 8, LDB = KS + 8;
    const int nb = N / BN;
#if STRATA_HAVE_XMX_SG16 || STRATA_HAVE_XMX_SG8
    constexpr int TN = SG;
    strata::kprof::kp(&q, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& h) {
        sycl::local_accessor<half, 1> sa(BM * LDA, h), sb(BN * LDB, h);
        auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
        h.parallel_for<Name>(sycl::nd_range<2>({(size_t) ntiles, (size_t) nb * WG}, {1, (size_t) WG}), props,
                             [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            const int t = (int) it.get_group(0);
            int e = 0;
            while (e + 1 < gp.n && t >= gp.tstart[e + 1]) ++e;
            const int m0 = (t - gp.tstart[e]) * BM;
            const int rows = sycl::min(BM, gp.off[e + 1] - gp.off[e] - m0);
            const half* Xe = X + ((size_t) gp.off[e] + m0) * K;
            float* Ye = Y + ((size_t) gp.off[e] + m0) * N;
            const half* We = gp.w[e];
            const int n0 = (int) it.get_group(1) * BN;
            const int lid = (int) it.get_local_id(1), sgid = lid / SG;
            const int sgm = sgid / C::SGN, sgn = sgid % C::SGN;
            jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, TN> acc[C::MT][C::NT];
            for (int i = 0; i < C::MT; ++i)
                for (int j = 0; j < C::NT; ++j) jm::joint_matrix_fill(sg, acc[i][j], 0.0f);
            half* pa = sa.template get_multi_ptr<sycl::access::decorated::no>().get();
            half* pb = sb.template get_multi_ptr<sycl::access::decorated::no>().get();
            for (int k0 = 0; k0 < K; k0 += KS) {
                constexpr int VA = BM * KS / 8, VB = BN * KS / 8;
                for (int v = lid; v < VA; v += WG) {
                    const int r = v / (KS / 8), c = (v % (KS / 8)) * 8;
                    sycl::vec<half, 8> x(0);
                    if (r < rows) x = *reinterpret_cast<const sycl::vec<half, 8>*>(Xe + (size_t) r * K + k0 + c);
                    *reinterpret_cast<sycl::vec<half, 8>*>(pa + r * LDA + c) = x;
                }
                for (int v = lid; v < VB; v += WG) {
                    const int r = v / (KS / 8), c = (v % (KS / 8)) * 8;
                    *reinterpret_cast<sycl::vec<half, 8>*>(pb + r * LDB + c) =
                        *reinterpret_cast<const sycl::vec<half, 8>*>(We + (size_t) (n0 + r) * K + k0 + c);
                }
                it.barrier(sycl::access::fence_space::local_space);
                for (int kk = 0; kk < KS; kk += 16) {
                    jm::joint_matrix<sycl::sub_group, half, jm::use::a, 8, 16, jm::layout::row_major> a[C::MT];
                    jm::joint_matrix<sycl::sub_group, half, jm::use::b, 16, TN, jm::layout::col_major> b[C::NT];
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
            for (int i = 0; i < C::MT; ++i) {
                const int r = sgm * C::MT * 8 + i * 8;
                if (r >= rows) continue;
                for (int j = 0; j < C::NT; ++j) {
                    const int c = n0 + sgn * C::NT * TN + j * TN;
                    if (r + 8 <= rows) {
                        jm::joint_matrix_store(sg, acc[i][j],
                            sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                                Ye + (size_t) r * N + c), N, jm::layout::row_major);
                    } else {   // partial rows: through this sub-group's own SLM slice
                        float* st = reinterpret_cast<float*>(pa) + sgid * 8 * TN;
                        jm::joint_matrix_store(sg, acc[i][j],
                            sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(st),
                            TN, jm::layout::row_major);
                        sycl::group_barrier(sg);
                        const int lim = rows - r, ln = (int) sg.get_local_linear_id();
                        for (int rr = 0; rr < lim; ++rr) Ye[(size_t) (r + rr) * N + c + ln] = st[rr * TN + ln];
                        sycl::group_barrier(sg);
                    }
                }
            }
        });
    });
#else
    (void) q; (void) X; (void) Y; (void) gp; (void) ntiles; (void) N; (void) K;
    std::fprintf(stderr, "grouped XMX: the 8x8x16 / sub-group 8 kernel is not built for this device (STRATA_NO_DG2_XMX)\n");
    std::exit(1);
#endif
}

class k_small_16; class k_big_16;
class k_small_8;  class k_big_8;
using Small16 = Cfg<16, 2, 4, 4, 2, 32>;   // 64 x 128 tile (Xe2 SG16)
using Big16   = Cfg<16, 4, 2, 4, 4, 32>;   // 128 x 128 tile (Xe2 SG16)
using Small8  = Cfg<8,  2, 8, 4, 2, 32>;   // 64 x 128 tile (Alchemist SG8)
using Big8    = Cfg<8,  4, 4, 4, 4, 32>;   // 128 x 128 tile (Alchemist SG8)

template <class C>
int fill(Grp& gp, const int32_t* cnt, int n) {
    int t = 0, o = 0;
    for (int i = 0; i < n; ++i) {
        gp.off[i] = o; gp.tstart[i] = t;
        o += cnt[i]; t += (cnt[i] + C::BM - 1) / C::BM;
    }
    gp.off[n] = o; gp.tstart[n] = t; gp.n = n;
    return t;
}
}  // namespace

int mode() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_PF_XMX");
        const auto gen = strata::intel_gpu_gen(strata::q_of(nullptr)->get_device());
        const bool alchemist = (gen == strata::IntelGpuGen::Alchemist);
        const bool battlemage = (gen == strata::IntelGpuGen::Battlemage);
        const int want = e ? std::atoi(e) : alchemist ? 2 : 0;
        if (want == 0) return 0;
#if !STRATA_HAVE_XMX_SG16 && !STRATA_HAVE_XMX_SG8
        std::fprintf(stderr, "STRATA_PF_XMX ignored: this build has no XMX grouped kernels\n");
        return 0;
#else
        if (battlemage && !STRATA_HAVE_XMX_SG16) {
            std::fprintf(stderr, "STRATA_PF_XMX ignored: this build has only sub-group 8 kernels (Alchemist)\n");
            return 0;
        }
        if (alchemist && !STRATA_HAVE_XMX_SG8) {
            std::fprintf(stderr, "STRATA_PF_XMX ignored: this build has only sub-group 16 kernels (Battlemage)\n");
            return 0;
        }
        return want;
#endif
    }();
    return v;
}
bool enabled() { return mode() != 0; }
bool sg16_built() { return STRATA_HAVE_XMX_SG16 != 0; }

int gu_max_mean() {
    static const int v = [] { const char* e = std::getenv("STRATA_PF_XMX_GU_MAX"); return e ? std::atoi(e) : 250; }();
    return v;
}

void grouped_f16(const uint16_t* X, const uint16_t* const* W, const int32_t* cnt, int n, float* Y, int N, int K,
                 void* stream) {
    if (n <= 0) return;
    sycl::queue& q = *strata::q_of(stream);
    Grp gp{};
    int64_t tot = 0;
    for (int i = 0; i < n; ++i) { gp.w[i] = reinterpret_cast<const half*>(W[i]); tot += cnt[i]; }
    if (tot <= 0) return;
    const half* Xh = reinterpret_cast<const half*>(X);
    const bool use_sg16 =
#if STRATA_HAVE_XMX_SG16 && STRATA_HAVE_XMX_SG8
        (strata::intel_gpu_gen(q.get_device()) == strata::IntelGpuGen::Battlemage);
#elif STRATA_HAVE_XMX_SG16
        true;
#else
        false;
#endif
    if (use_sg16) {
#if STRATA_HAVE_XMX_SG16
        if (tot / n < 96) {
            const int nt = fill<Small16>(gp, cnt, n);
            launch<Small16, k_small_16>(q, Xh, Y, gp, nt, N, K);
        } else {
            const int nt = fill<Big16>(gp, cnt, n);
            launch<Big16, k_big_16>(q, Xh, Y, gp, nt, N, K);
        }
#endif
    } else {
#if STRATA_HAVE_XMX_SG8
        if (tot / n < 96) {
            const int nt = fill<Small8>(gp, cnt, n);
            launch<Small8, k_small_8>(q, Xh, Y, gp, nt, N, K);
        } else {
            const int nt = fill<Big8>(gp, cnt, n);
            launch<Big8, k_big_8>(q, Xh, Y, gp, nt, N, K);
        }
#endif
    }
}
}  // namespace strata::prefill::xmx
