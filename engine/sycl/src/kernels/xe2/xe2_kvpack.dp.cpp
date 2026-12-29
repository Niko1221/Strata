// SPDX-License-Identifier: MIT
// xe2_kvpack.dp.cpp - SYCL launcher of the q, k, v step (interface: xe2_kvpack_api.hpp).  It does not depend on the weight format: compile it once.
#include "xe2_kvpack_api.hpp"

#include <stdexcept>

namespace strata::xe2 {
namespace {
template <class F> struct Pack {
    static constexpr bool kTogether = true;
    KvPackArgs a; Slm slm;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { kvpack_thread<F>(a, (int) it.get_group(0), (int) it.get_local_id(0), slm); }
};
void need(bool ok, const char* what) { if (!ok) throw std::invalid_argument(std::string("xe2 kvpack: ") + what); }
}  // namespace

template <class F> sycl::event kvpack(sycl::queue& q, const KvPackArgs& args, const std::vector<sycl::event>& deps) {
    KvPackArgs a = args; auto width = [](int D) { return D >= 32 && D <= 512 && D % 32 == 0; };
    need(a.M > 0 && a.H >= 0 && a.HKV >= 0 && a.H + a.HKV > 0, "nothing to do"); need(width(a.Dk) && (!a.HKV || width(a.Dv)), "head sizes are multiples of 32, up to 512");
    need(!a.H || (a.q && a.qo && a.q != a.qo), "q or its output is missing, or they are the same"); need(!a.HKV || (a.k && a.v && a.kc && a.vc), "k, v or the cache is missing");
    if (a.rope != Rope::Off) need(a.fine && a.coarse && a.n_rot >= 32 && a.n_rot % 32 == 0 && a.rot_at >= 0 && a.rot_at % 32 == 0 && a.rot_at + a.n_rot <= a.Dk, "rotary embedding: tables, and multiples of 32 inside the head");
    if (a.HKV) {
        if constexpr (std::is_same_v<F, KvQ8_0>) need(a.vmax != nullptr, "vmax is missing");
        if (!a.runs) need(a.cap % F::CELLS == 0 && a.cap >= a.M && a.cell0 >= 0 && a.cell0 < a.cap, "ring: cap is a multiple of a tile and at least M, cell0 is inside"); else need(a.items != nullptr, "the plan has no items");
        a.tiles = kvpack_tiles<F>(a);
    } else a.tiles = 0;
    const size_t w = (size_t) kvpack_width(a), n = (size_t) kvpack_groups(a);
    if (!n) { need(false, "a plan without tiles"); }
    return q.submit([&](sycl::handler& h) { h.depends_on(deps); h.parallel_for(sycl::nd_range<1>(n * w, w), Pack<F>{a, Slm::of(h, kvpack_slm(a))}); });
}
template sycl::event kvpack<KvQ8_0>(sycl::queue&, const KvPackArgs&, const std::vector<sycl::event>&);
template sycl::event kvpack<KvQ5_0>(sycl::queue&, const KvPackArgs&, const std::vector<sycl::event>&);
template sycl::event kvpack<KvQ4_0>(sycl::queue&, const KvPackArgs&, const std::vector<sycl::event>&);
template sycl::event kvpack<KvF16>(sycl::queue&, const KvPackArgs&, const std::vector<sycl::event>&);
}  // namespace strata::xe2
