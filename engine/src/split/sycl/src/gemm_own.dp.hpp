// gemm_own.dp.hpp - the dense prompt products of the SYCL split engine: out[t * ldo + r] = sum_k W[r * cols + k] * X[t * cols + k], t < C, r < rows.
//
// FNX_ONEMKL=1 (Linux, the default there): oneMKL through dpct::blas, as the CUDA engine uses cuBLAS.
// FNX_ONEMKL=0 (Windows, whose toolchain has no oneMKL): the f16 products on the engine's own XMX kernel (engine/sycl/src/prefill/xmx_dense_gemm.dp.cpp)
// when it takes the shape, and a plain tiled kernel for the rest (the f32 router / indexer products, odd shapes).  The tiled kernel is written for
// correctness (16 x 16 tiles through local memory, float32 accumulation), not speed.
#pragma once

#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>

#include <cstdint>
#include <stdexcept>
#include <string>

#if FNX_ONEMKL
#include <dpct/blas_utils.hpp>
#else
#include "strata/prefill/xmx_dense_gemm.hpp"
#endif

namespace fnx {

#if FNX_ONEMKL
using BlasDesc = dpct::blas::descriptor;
using BlasPtr = dpct::blas::descriptor_ptr;
#else
// the queue a product runs on (the oneMKL descriptor's job in the other build)
struct BlasLite {
    sycl::queue* q = nullptr;
    sycl::queue& get_queue() const { return *q; }
    int set_queue(sycl::queue* s) {
        q = s;
        return 0;
    }
};
using BlasDesc = BlasLite;
using BlasPtr = BlasLite*;

namespace gemm_own {

template <class TW, class TX>
class TiledGemm;

template <class TW, class TX>
inline void tiled_tn(sycl::queue& q, const TW* W, int rows, int cols, const TX* X, int C, float* out, int ldo) {
    constexpr int T = 16;
    const int gt = (C + T - 1) / T * T, gr = (rows + T - 1) / T * T;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 2> ws(sycl::range<2>(T, T), h), xs(sycl::range<2>(T, T), h);
        h.parallel_for<TiledGemm<TW, TX>>(sycl::nd_range<2>(sycl::range<2>(gt, gr), sycl::range<2>(T, T)), [=](sycl::nd_item<2> it) {
            const int lt = (int) it.get_local_id(0), lr = (int) it.get_local_id(1);
            const int t0 = (int) it.get_group(0) * T, r0 = (int) it.get_group(1) * T;
            float acc = 0.f;
            for (int k0 = 0; k0 < cols; k0 += T) {
                const int k = k0 + lr;
                ws[lt][lr] = (r0 + lt < rows && k < cols) ? (float) W[(size_t) (r0 + lt) * cols + k] : 0.f;
                xs[lt][lr] = (t0 + lt < C && k < cols) ? (float) X[(size_t) (t0 + lt) * cols + k] : 0.f;
                sycl::group_barrier(it.get_group());
#pragma unroll
                for (int kk = 0; kk < T; ++kk) acc += ws[lr][kk] * xs[lt][kk];
                sycl::group_barrier(it.get_group());
            }
            if (t0 + lt < C && r0 + lr < rows) out[(size_t) (t0 + lt) * ldo + r0 + lr] = acc;
        });
    });
}

}  // namespace gemm_own
#endif

// f16 weights and activations, f32 result
inline void gemm_f16_f32(BlasPtr h, const sycl::half* W, int rows, int cols, const sycl::half* X, int C, float* out, int ldo) {
#if FNX_ONEMKL
    const float one = 1.0f, zero = 0.0f;
    const int s = dpct::blas::gemm(h, oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans, rows, C, cols, &one, W, dpct::library_data_t::real_half,
                                   cols, X, dpct::library_data_t::real_half, cols, &zero, out, dpct::library_data_t::real_float, ldo, dpct::compute_type::f32);
    if (s != 0) throw std::runtime_error("prefill: gemm: " + std::to_string(s));
#else
    sycl::queue& q = h->get_queue();
    if (strata::prefill::xmxd::gemm_tn(q, strata::prefill::xmxd::Elem::f16, reinterpret_cast<const uint16_t*>(W), cols, reinterpret_cast<const uint16_t*>(X),
                                       cols, out, ldo, rows, C, cols, 1.0f, 0.0f))
        return;
    gemm_own::tiled_tn(q, W, rows, cols, X, C, out, ldo);
#endif
}

// f32 weights and activations, f32 result (the router, the indexer's projections, alpha / beta)
inline void gemm_f32_f32(BlasPtr h, const float* W, int rows, int cols, const float* X, int C, float* out, int ldo) {
#if FNX_ONEMKL
    const float one = 1.0f, zero = 0.0f;
    (void) oneapi::mkl::blas::column_major::gemm(h->get_queue(), oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans, rows, C, cols, one, W, cols, X,
                                                 cols, zero, out, ldo);
#else
    gemm_own::tiled_tn(h->get_queue(), W, rows, cols, X, C, out, ldo);
#endif
}

}  // namespace fnx
