// SPDX-License-Identifier: MIT
// xe2_moe3_raw.dp.cpp - Wave-3 Xe2 single-launch masked grouped MoE for raw-GGUF Qwen4 formats
// (Q4_K, IQ2_XS, IQ3_XXS, IQ3_S, IQ4_NL, and mixed Q4_K/IQ4_NL + IQ3_S/IQ4_NL).
#include "strata/xe2/xe2_gemm2_api.hpp"
#include "strata/xe2/xe2_moe3_api.hpp"
#include "strata/xe2/xe2_qwen4_formats.hpp"

#include <algorithm>
#include <stdexcept>

namespace strata::xe2 {
namespace {

template <class F, class FD, int G> struct Moe3 {
    static constexpr bool kTogether = true;
    Moe3Args a;
    uint32_t step;
    Slm slm;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        moe3_worker<F, FD, G>(a, (int) it.get_local_id(0), step, slm);
    }
};

template <class F, class FD, int G>
sycl::event run_moe3(sycl::queue& q, const Moe3Args& a, int M, const std::vector<sycl::event>& deps) {
    const int slm = moe3_slm<G>(M);
    return q.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        h.parallel_for(sycl::nd_range<1>((size_t) a.workers * kMoe3Threads, kMoe3Threads),
                       Moe3<F, FD, G>{a, (uint32_t) slm / kMoe3Threads, Slm::of(h, slm)});
    });
}

template <class F> struct Quantize2 {
    ActArgs a;
    const int32_t* pick;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        act2_thread<F::A>(a, (int) it.get_global_id(0), pick);
    }
};

}  // namespace

template <class F, class FD>
sycl::event moe3(sycl::queue& q, int tokens, int M, const Moe3Layer* layer, const uint8_t* plan,
                 const std::vector<sycl::event>& deps, int workers) {
    if (M < 1 || !layer || !plan) throw std::invalid_argument("xe2 moe3: missing arguments");
    Moe3Args a{layer, plan, workers};
    if (a.workers <= 0)
        a.workers = 2 * std::max(1, (int) q.get_device().get_info<sycl::info::device::max_compute_units>() / 8);
    switch (tokens) {
        case 8: return run_moe3<F, FD, 1>(q, a, M, deps);
        case 16: return run_moe3<F, FD, 2>(q, a, M, deps);
        case 32: return run_moe3<F, FD, 4>(q, a, M, deps);
        default: throw std::invalid_argument("xe2 moe3: tokens per thread must be 8, 16 or 32");
    }
}

template <class F>
sycl::event quantize2(sycl::queue& q, const ActArgs& a, const int32_t* pick, const Deps& deps) {
    if (a.M < 1 || a.K < 32 || a.K % 32) throw std::invalid_argument("xe2 quantize2: invalid M/K");
    const size_t t = (size_t) act2_threads(a.M, a.K);
    return q.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        h.parallel_for(sycl::nd_range<1>(t, 4), Quantize2<F>{a, pick});
    });
}

// Raw-GGUF single-launch masked grouped MoE instantiations (zero weight repacking, GRF128, 0 B spills).
template sycl::event moe3<RawQ4_K, RawQ4_K>(sycl::queue&, int, int, const Moe3Layer*, const uint8_t*, const std::vector<sycl::event>&, int);
template sycl::event moe3<RawQ4_K, RawIQ4_NL_Q4>(sycl::queue&, int, int, const Moe3Layer*, const uint8_t*, const std::vector<sycl::event>&, int);
template sycl::event moe3<RawIQ2_XS, RawIQ2_XS>(sycl::queue&, int, int, const Moe3Layer*, const uint8_t*, const std::vector<sycl::event>&, int);
template sycl::event moe3<RawIQ3_XXS, RawIQ3_XXS>(sycl::queue&, int, int, const Moe3Layer*, const uint8_t*, const std::vector<sycl::event>&, int);
template sycl::event moe3<RawIQ3_S, RawIQ3_S>(sycl::queue&, int, int, const Moe3Layer*, const uint8_t*, const std::vector<sycl::event>&, int);
template sycl::event moe3<RawIQ3_S, RawIQ4_NL_Q4>(sycl::queue&, int, int, const Moe3Layer*, const uint8_t*, const std::vector<sycl::event>&, int);
template sycl::event moe3<RawIQ4_NL_Q4, RawIQ4_NL_Q4>(sycl::queue&, int, int, const Moe3Layer*, const uint8_t*, const std::vector<sycl::event>&, int);
template sycl::event moe3<RawIQ4_XS_Q4, RawQ4_K>(sycl::queue&, int, int, const Moe3Layer*, const uint8_t*, const std::vector<sycl::event>&, int);
template sycl::event moe3<RawIQ4_XS_Q4, RawIQ4_XS_Q4>(sycl::queue&, int, int, const Moe3Layer*, const uint8_t*, const std::vector<sycl::event>&, int);

// Activation quantizers: Q4_K -> Act::Q8_K; Q4_0 -> Act::Q8_0.
template sycl::event quantize2<Q4_K>(sycl::queue&, const ActArgs&, const int32_t*, const Deps&);
template sycl::event quantize2<Q4_0>(sycl::queue&, const ActArgs&, const int32_t*, const Deps&);

}  // namespace strata::xe2
