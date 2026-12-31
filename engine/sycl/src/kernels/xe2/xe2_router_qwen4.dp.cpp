// SPDX-License-Identifier: MIT
// xe2_router_qwen4.dp.cpp - Wave-3 Xe2 fused router top-k + Moe3Plan builder for Qwen4-35B-A3B.
#include "strata/xe2/xe2_router_api.hpp"

#include <stdexcept>
#include <type_traits>

namespace strata::xe2 {
namespace {
template <class R, int T> struct Router {
    static constexpr bool kTogether = true;
    RouterArgs a;
    Slm slm;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        router_thread<R, T>(a, (int) it.get_group(0), (int) it.get_local_id(0), slm);
    }
};

template <class R, int T> sycl::event run(sycl::queue& q, RouterArgs a, const std::vector<sycl::event>& deps) {
    const Moe3Layout at = router_layout(a.M, a.E, a.top);
    a.entries_at = at.entries_at();
    a.slots_at = at.slots_at();
    RouterCut<R>::set(a, T);
    const int slm = router_slm<R>(a, T);
    return q.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        h.parallel_for(sycl::nd_range<1>((size_t) a.groups * kRouterThreads, kRouterThreads),
                       Router<R, T>{a, Slm::of(h, slm)});
    });
}
}  // namespace

template <class R> sycl::event router(sycl::queue& q, const RouterArgs& a, const std::vector<sycl::event>& deps) {
    if (a.M < 1 || a.M > kMoe3Batch || a.E < 16 || a.E > kRouterExperts || a.E % 16 ||
        a.top < 1 || a.top > kRouterTop || a.top > a.E)
        throw std::invalid_argument("xe2 router: invalid M/E/top");
    if (!a.logits || !a.heads || !a.plan || !a.state || (a.ids && !(a.offsets && a.tokens && a.weights)))
        throw std::invalid_argument("xe2 router: missing buffer");
    if constexpr (std::is_same_v<R, Given>) {
        return run<R, 1>(q, a, deps);
    } else {
        if (!a.w || !a.x) throw std::invalid_argument("xe2 router: missing matrix or activations");
        if constexpr (std::is_same_v<R, RowsF16> || std::is_same_v<R, RowsF32>) {
            if (a.D < 64 || a.D % 64) throw std::invalid_argument("xe2 router: D must be a multiple of 64");
            return a.M == 1 ? run<R, 1>(q, a, deps) : run<R, 8>(q, a, deps);
        } else {
            if (a.D < R::BW || a.D % R::BW) throw std::invalid_argument("xe2 router: D must be a multiple of block width");
            return a.M <= 8 ? run<R, 8>(q, a, deps) : a.M <= 16 ? run<R, 16>(q, a, deps) : run<R, 32>(q, a, deps);
        }
    }
}

template sycl::event router<Given>(sycl::queue&, const RouterArgs&, const std::vector<sycl::event>&);
template sycl::event router<RowsF16>(sycl::queue&, const RouterArgs&, const std::vector<sycl::event>&);
template sycl::event router<RowsF32>(sycl::queue&, const RouterArgs&, const std::vector<sycl::event>&);

}  // namespace strata::xe2
