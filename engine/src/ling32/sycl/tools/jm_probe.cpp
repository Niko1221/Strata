// L32-SY-MLA: compiler probe, which joint_matrix construct crashes ocloc / IGC for a Battlemage target.  Compile only (never run):
//   icpx -fsycl -fsycl-targets=intel_gpu_bmg_g31 -O3 -DCASE=n jm_probe.cpp -o /tmp/jm_probe_n        (jm_probe.sh does all cases)
// CASE 0 baseline (A, B from shared memory, result stored to shared memory), 1 B packed from global, 2 A from global, 3 accumulator loaded from global, 4 accumulator stored to global,
// 5 joint_matrix_apply of two accumulators, 6 joint_matrix_apply of one accumulator with shared-memory reads in the lambda, 7 acc apply2 + store with the full set of the projection kernel
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>

#ifndef CASE
#define CASE 0
#endif
namespace jm = sycl::ext::oneapi::experimental::matrix;
constexpr auto kLoc = sycl::access::address_space::local_space;
constexpr auto kGlb = sycl::access::address_space::global_space;

template <class F> inline void ap1(sycl::sub_group sg, jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16>& c, F f) {
    int r = 0;
    jm::joint_matrix_apply(sg, c, [&](float& x) { f(x, r); ++r; });
}
template <class F> inline void ap2(sycl::sub_group sg, jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16>& c, jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16>& d, F f) {
    int r = 0;
    jm::joint_matrix_apply(sg, c, d, [&](float& x, float& y) { f(x, y, r); ++r; });
}

int main() {
    sycl::queue q;
    sycl::half* gA = sycl::malloc_device<sycl::half>(8 * 16 * 64, q);
    sycl::half* gB = sycl::malloc_device<sycl::half>(16 * 16 * 64, q);
    float* gC = sycl::malloc_device<float>(8 * 16 * 64, q);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> lm(sycl::range<1>(8 * 80 + 8 * 80 + 8 * 16 * 2), h);
        h.parallel_for(sycl::nd_range<1>(16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = it.get_sub_group();
            sycl::half* l = lm.get_multi_ptr<sycl::access::decorated::no>().get();
            sycl::half* lA = l;
            sycl::half* lB = l + 8 * 80;
            float* lC = reinterpret_cast<float*>(l + 16 * 80);
            auto pAl = sycl::address_space_cast<kLoc, sycl::access::decorated::no>(lA);
            auto pBl = sycl::address_space_cast<kLoc, sycl::access::decorated::no>(lB);
            auto pAg = sycl::address_space_cast<kGlb, sycl::access::decorated::no>(gA);
            auto pBg = sycl::address_space_cast<kGlb, sycl::access::decorated::no>(gB);
            auto pCl = sycl::address_space_cast<kLoc, sycl::access::decorated::no>(lC);
            auto pCg = sycl::address_space_cast<kGlb, sycl::access::decorated::no>(gC);
            jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16> c, x;
            jm::joint_matrix<sycl::sub_group, sycl::half, jm::use::a, 8, 16, jm::layout::row_major> a;
            jm::joint_matrix<sycl::sub_group, sycl::half, jm::use::b, 16, 16, jm::layout::ext_intel_packed> b;
#if CASE == 3
            jm::joint_matrix_load(sg, c, pCg, 128, jm::layout::row_major);
#else
            jm::joint_matrix_fill(sg, c, 0.0f);
#endif
            jm::joint_matrix_fill(sg, x, 0.0f);
#if CASE == 2
            jm::joint_matrix_load(sg, a, pAg, 192);
#else
            jm::joint_matrix_load(sg, a, pAl, 80);
#endif
#if CASE == 1 || CASE == 7
            jm::joint_matrix_load(sg, b, pBg, 256);
#else
            jm::joint_matrix_load(sg, b, pBl, 80);
#endif
            jm::joint_matrix_mad(sg, c, a, b, c);
            jm::joint_matrix_mad(sg, x, a, b, x);
#if CASE == 8
            ap1(sg, c, [&](float& p, int r) { p *= static_cast<float>(lA[r]); });
#endif
#if CASE == 9
            ap2(sg, c, x, [&](float& p, float& q, int) { p = (p + q * 0.00048828125f) * 0.5f; });
#endif
#if CASE == 10
            for (int i = 0; i < 4; ++i) {
                jm::joint_matrix_load(sg, a, pAl, 80);
                jm::joint_matrix_mad(sg, c, a, b, c);
            }
            ap1(sg, c, [&](float& p, int r) { p *= static_cast<float>(lA[r]); });
#endif
#if CASE == 11
            for (int i = 0; i < 4; ++i) {
                jm::joint_matrix_load(sg, a, pAl, 80);
                jm::joint_matrix_load(sg, b, pBl, 80);
                jm::joint_matrix_mad(sg, c, a, b, c);
                jm::joint_matrix_mad(sg, x, a, b, x);
            }
            ap2(sg, c, x, [&](float& p, float& q, int) { p = (p + q * 0.00048828125f) * 0.5f; });
#endif
#if CASE == 12 || CASE == 13 || CASE == 14
            for (int i = 0; i < 4; ++i) {
                sycl::group_barrier(it.get_group());
                lA[it.get_local_id(0) + i] = static_cast<sycl::half>(i);
                sycl::group_barrier(it.get_group());
#if CASE == 13
                jm::joint_matrix_load(sg, b, pBg + i * 256, 256);
#endif
                jm::joint_matrix_load(sg, a, pAl, 80);
                jm::joint_matrix_mad(sg, c, a, b, c);
                jm::joint_matrix_mad(sg, x, a, b, x);
            }
#if CASE == 14
            ap1(sg, c, [&](float& p, int r) { p *= static_cast<float>(lA[r]); });
#else
            ap2(sg, c, x, [&](float& p, float& q, int) { p = (p + q * 0.00048828125f) * 0.5f; });
#endif
#endif
#if CASE == 5 || CASE == 7
            jm::joint_matrix_apply(sg, c, x, [&](float& p, float& r) { p = (p + r * 0.00048828125f) * 0.5f; });
#endif
#if CASE == 6
            int row = 0;
            jm::joint_matrix_apply(sg, c, [&](float& p) { p *= static_cast<float>(lA[row]); ++row; });
#endif
#if CASE == 4
            jm::joint_matrix_store(sg, c, pCg, 128, jm::layout::row_major);
#else
            jm::joint_matrix_store(sg, c, pCl, 16, jm::layout::row_major);
            sycl::group_barrier(sg);
            gC[it.get_local_id(0)] = lC[it.get_local_id(0)];
#endif
        });
    });
    q.wait();
    return 0;
}
