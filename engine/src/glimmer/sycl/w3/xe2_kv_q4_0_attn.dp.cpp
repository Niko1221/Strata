// SPDX-License-Identifier: MIT
// xe2_kv_q4_0_attn.dp.cpp - SYCL launchers of attention over a Q4_0 KV cache and of the cache writer (interface: xe2_kv_q4_0_api.hpp).  128 registers, the default.
#include "xe2_kv_q4_0_api.hpp"

#include <stdexcept>

namespace strata::xe2 {
namespace {

template <int D, int L, Mode M> struct KvQ4Attn {
    using C = IntCfg<D, L, M>;
    static constexpr bool kTogether = true;                 // the threads of a work-group meet at barriers
    AttnArgs a;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<C::SLM>();
        int_attn_thread<KvQ4_0, C>(a, (int) it.get_group(0), (int) it.get_local_id(0));
    }
};
struct KvQ4Append {
    KvAppendArgs a;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { KvQ4_0::append(a, (int) it.get_global_id(0)); }
};
template <int D, int L, Mode M> sycl::event run(sycl::queue& q, const AttnArgs& a, const Deps& deps) {
    using K = KvQ4Attn<D, L, M>;
    const size_t w = K::C::W, t = (size_t) attn_groups<typename K::C>(a) * w;
    return q.submit([&](sycl::handler& h) { h.depends_on(deps); h.parallel_for(sycl::nd_range<1>(t, w), K{a}); });
}
template <int D, Mode M> sycl::event run(sycl::queue& q, const AttnArgs& a, const Deps& deps) {
    const int L = kv_q4_0_lane_tiles(a, D);
    if (L == 1) return run<D, 1, M>(q, a, deps);
    if constexpr (max_lane_tiles(D) >= 4) { if (L == 4) return run<D, 4, M>(q, a, deps); }
    if constexpr (max_lane_tiles(D) >= 8) { if (L == 8) return run<D, 8, M>(q, a, deps); }
    return run<D, 2, M>(q, a, deps);
}
template <int D> sycl::event run(sycl::queue& q, Mode mode, const AttnArgs& a, const Deps& deps) {
    return mode == Mode::exact ? run<D, Mode::exact>(q, a, deps) : run<D, Mode::fast>(q, a, deps);
}

}  // namespace

sycl::event kv_q4_0_attention(sycl::queue& q, int D, Mode mode, const AttnArgs& a, const Deps& deps) {
    if (a.M < 1 || a.HKV < 1 || a.H < a.HKV || a.H % a.HKV || a.splits < 1 || a.cap < 1) throw std::invalid_argument("xe2 attention: wrong sizes");
    if (a.splits > 1 && (!a.part || !a.done)) throw std::invalid_argument("xe2 attention: a split context needs room for its parts, and counters");
    if (D == 128) return run<128>(q, mode, a, deps);
    if (D == 256) return run<256>(q, mode, a, deps);
    if (D == 512) return run<512>(q, mode, a, deps);
    throw std::invalid_argument("xe2 attention: the head dimension must be 128, 256 or 512");
}
sycl::event kv_q4_0_append(sycl::queue& q, const KvAppendArgs& a, const Deps& deps) {
    if (a.M < 1 || a.HKV < 1 || a.pos < 0 || a.pos + a.M > a.cap || a.D < 32 || a.D % 32) throw std::invalid_argument("xe2 KV cache: the new cells do not fit");
    const size_t t = (size_t) KvQ4_0::append_threads(a);
    return q.submit([&](sycl::handler& h) { h.depends_on(deps); h.parallel_for(sycl::nd_range<1>(t, 1), KvQ4Append{a}); });
}

}  // namespace strata::xe2
