// SPDX-License-Identifier: MIT
// xe2_norm3.dp.cpp - SYCL launcher of residual update + RMS norm + quantization (interface: xe2_norm3_api.hpp).
#include "xe2_norm3_api.hpp"

#include <stdexcept>

namespace strata::xe2 {
namespace {
template <Act T, Out3 O, int S> struct Norm3 {
    static constexpr bool kTogether = true;
    Norm3Args a; Slm slm;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { norm3_thread<T, O, S>(a, (int) it.get_group(0), (int) it.get_local_id(0), slm); }
};
template <Act T, Out3 O, int S> sycl::event run(sycl::queue& q, const Norm3Args& a, const std::vector<sycl::event>& deps) {
    const size_t w = (size_t) norm2_width(a.K);
    return q.submit([&](sycl::handler& h) { h.depends_on(deps); h.parallel_for(sycl::nd_range<1>((size_t) a.M * w, w), Norm3<T, O, S>{a, Slm::of(h, norm2_slm(a.K))}); });
}
template <Act T, Out3 O> sycl::event run(sycl::queue& q, const Norm3Args& a, const std::vector<sycl::event>& deps) {
    return a.streams == 1 ? run<T, O, 1>(q, a, deps) : a.streams == 2 ? run<T, O, 2>(q, a, deps) : run<T, O, 4>(q, a, deps);
}
}  // namespace

template <Act T> sycl::event norm3(sycl::queue& q, Out3 out, const Norm3Args& a, const std::vector<sycl::event>& deps) {
    if (a.M < 1 || a.K < 32 || a.K % out3_multiple(out, T) || norm2_width(a.K) > 64) throw std::invalid_argument("xe2 norm3: K must be a multiple of 32 (Q8_0 blocks: 64, Q8_K: 256), at most 16384");
    if ((a.streams != 1 && a.streams != 2 && a.streams != 4) || a.tok_step < 1 || (a.streams > 1 && a.stream_step < 1)) throw std::invalid_argument("xe2 norm3: 1, 2 or 4 streams, and their steps");
    if ((a.streams > 1) != (a.coef != nullptr) || (a.coef && a.coef_step != 0 && a.coef_step < coef3_count(a.streams))) throw std::invalid_argument("xe2 norm3: several streams need coefficients, one stream has none");
    if (out == Out3::Batch) return run<T, Out3::Batch>(q, a, deps);
    if (out == Out3::Token) return run<T, Out3::Token>(q, a, deps);
    if constexpr (T == Act::Q8_K) { if (out == Out3::Q8_K) return run<T, Out3::Q8_K>(q, a, deps); }
    else { if (out == Out3::Q8_0) return run<T, Out3::Q8_0>(q, a, deps); if (out == Out3::Q8_1) return run<T, Out3::Q8_1>(q, a, deps); }
    throw std::invalid_argument("xe2 norm3: this kind of block does not go with the activation type");
}
template sycl::event norm3<Act::Q8_0>(sycl::queue&, Out3, const Norm3Args&, const std::vector<sycl::event>&);
template sycl::event norm3<Act::Q8_K>(sycl::queue&, Out3, const Norm3Args&, const std::vector<sycl::event>&);
}  // namespace strata::xe2
