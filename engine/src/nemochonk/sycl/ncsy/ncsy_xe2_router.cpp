// =============================================================================
// ncsy_xe2_router.cpp - Single-launch Xe2 ESIMD fused NemoChonk MoE router
// (F32 gate GEMV/GEMM + Score::Sigmoid + router_biases + top-10 lowest-index
// tie-break + normalized * 3.16f weights -> token-major idx[M][10], wts[M][10]).
// Built on Wave-3 xe2_router.hpp primitives; GRF128, 0 B spills, M=1..32.
// =============================================================================
#include "ncsy_xe2.hpp"

#include "xe2/xe2_router.hpp"

#include <algorithm>
#include <stdexcept>

namespace ncsy {
namespace {

namespace x2 = strata::xe2;
namespace es = sycl::ext::intel::esimd;

struct NcsyRouterArgs {
    x2::RouterArgs r;
    int32_t* idx_out;  // [M][top] token-major expert indices
    float* wts_out;    // [M][top] token-major normalized * scale weights
};

// NemoChonk exact sigmoid + bias + top-k + normalize * 3.16f writing token-major [M][top]
XE2_FN void ncsy_pick_token(const NcsyRouterArgs& na, int m) {
    const x2::RouterArgs& a = na.r;
    es::simd<float, x2::kRouterExperts> key, s;
    es::simd<float, x2::kRouterTop> picked(0.0f);
    es::simd<int32_t, x2::kRouterTop> who(0);
    x2::load_row(key, a.logits + (size_t) m * a.E, a.E, x2::kNoExpert);
    // Score::Sigmoid: 1 / (1 + exp(-x))
    x2::urange<x2::kRouterExperts / 16>([&](auto i) XE2_LAMBDA {
        es::simd<float, 16> lg = key.template select<16, 1>(16 * i);
        s.template select<16, 1>(16 * i) = es::inv(es::simd<float, 16>(es::exp2(es::simd<float, 16>(lg * -x2::kLog2e)) + 1.0f));
    });
    if (a.bias) {
        x2::load_row(key, a.bias, a.E, x2::kNoExpert);
        key += s;
    } else {
        key = s;
    }
    float all = 0.0f;
    for (int i = 0; i < a.top; ++i) {
        int e = x2::first_equal<x2::kRouterExperts>(key, es::hmax<float>(key));
        if (e < 0 || e >= a.E) e = 0;
        const float p = x2::lane<float, x2::kRouterExperts>(s, e);
        all += p;
        x2::set_lane<float, x2::kRouterExperts>(key, e, x2::kTaken);
        x2::set_lane<float, x2::kRouterTop>(picked, i, p);
        x2::set_lane<int32_t, x2::kRouterTop>(who, i, e);
    }
    const float inv_all = (all > 0.0f) ? (float) es::inv(es::simd<float, 1>(all))[0] : 0.0f;
    const float f = a.scale * inv_all;
    int32_t* io = na.idx_out + (size_t) m * a.top;
    float* wo = na.wts_out + (size_t) m * a.top;
    for (int i = 0; i < a.top; ++i) {
        const int32_t ei = x2::lane<int32_t, x2::kRouterTop>(who, i);
        const float wi = x2::lane<float, x2::kRouterTop>(picked, i) * f;
        x2::sync::put<int32_t, 1>(reinterpret_cast<uint8_t*>(io + i), es::simd<int32_t, 1>(ei));
        x2::sync::put<float, 1>(reinterpret_cast<uint8_t*>(wo + i), es::simd<float, 1>(wi));
    }
}

template <int T> struct NcsyRouterF32Kernel {
    static constexpr bool kTogether = true;
    NcsyRouterArgs na;
    x2::Slm slm;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int grp = (int) it.get_group(0);
        const int lid = (int) it.get_local_id(0);
        x2::router_rows<4, T>(na.r, grp, lid, slm);
        if (!x2::router_last(na.r, lid, slm)) return;
        es::barrier();
        if (lid < na.r.M) ncsy_pick_token(na, lid);
        es::barrier();
        if (lid == 0) {
            x2::sync::put<uint32_t, 1>(reinterpret_cast<uint8_t*>(na.r.state), es::simd<uint32_t, 1>(0u));
        }
        x2::sync::fence_out();
    }
};

template <int T> void launch_ncsy_router(sycl::queue& q, NcsyRouterArgs na) {
    x2::RouterCut<x2::RowsF32>::set(na.r, T);
    const int slm_bytes = x2::pad_to(std::max(x2::RouterCut<x2::RowsF32>::slm(na.r, T), x2::kRouterThreads * 16), 64);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>((size_t) na.r.groups * x2::kRouterThreads, x2::kRouterThreads),
            NcsyRouterF32Kernel<T>{na, x2::Slm::of(h, slm_bytes)});
    });
}

}  // namespace

bool Xe2State::fused_router_f32(sycl::queue& q, const float* gate_w, const float* x, const float* bias,
                                float* logits_buf, int32_t* idx_out, float* wts_out,
                                int M, int E, int D, int top, float scale) {
    if (!router_on || !d_router_state || M < 1 || M > x2::kMoe3Batch ||
        E < 16 || E > x2::kRouterExperts || (E % 16) != 0 ||
        D < 64 || (D % 64) != 0 || top < 1 || top > x2::kRouterTop || top > E) {
        return false;
    }
    NcsyRouterArgs na{};
    na.r.logits = logits_buf;
    na.r.w = reinterpret_cast<const uint8_t*>(gate_w);
    na.r.x = x;
    na.r.bias = bias;
    na.r.state = d_router_state;
    na.r.M = M;
    na.r.E = E;
    na.r.D = D;
    na.r.top = top;
    na.r.score = x2::Score::Sigmoid;
    na.r.norm = 1;
    na.r.scale = scale;
    na.idx_out = idx_out;
    na.wts_out = wts_out;
    if (M == 1) launch_ncsy_router<1>(q, na);
    else launch_ncsy_router<8>(q, na);
    ++hits_router;
    return true;
}

}  // namespace ncsy
