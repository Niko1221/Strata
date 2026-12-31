// SPDX-License-Identifier: MIT
// xe2_gdn.dp.cpp - SYCL launchers of the Gated DeltaNet layer (interface: xe2_gdn_api.hpp).  They do not depend on a weight format.
#include "xe2_gdn_api.hpp"

#include <algorithm>
#include <string>

namespace strata::xe2 {
namespace {
template <int NH> struct GdnPrep { GdnArgs a; void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { gdn_prep_thread<NH>(a, (int) it.get_global_id(0)); } };
template <int C> struct GdnScan {                                         // C columns per thread
    GdnArgs a; GdnSlm slm; int threads;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { const int i = (int) it.get_global_id(0), b = C == 8 ? i : i >> 1, lb = log2_blocks(a.s); gdn_scan_thread<C>(a, b >> lb, b & ((1 << lb) - 1), C == 8 ? 0 : i & 1, (int) it.get_local_id(0), threads, slm); }
};
template <Act T, Out3 O, bool Quant> struct GdnFinish {
    GdnArgs a;                           // a work-group is a token
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { gdn_finish_thread<T, O, Quant>(a, (int) it.get_group(0), (int) it.get_local_id(0)); }
};
template <Act T, Out3 O, bool Quant> struct GdnStep {
    static constexpr bool kTogether = true;
    GdnArgs a; GdnSlm slm;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { gdn_step_thread<T, O, Quant>(a, (int) it.get_group(0), (int) it.get_local_id(0), slm); }
};
struct GdnConv {
    static constexpr bool kTogether = true;
    GdnConvArgs a;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { gdn_conv_thread(a, (int) it.get_group(0), (int) it.get_local_id(0)); }
};
void need(bool ok, const char* what) { if (!ok) throw std::invalid_argument(std::string("xe2 gdn: ") + what); }

void check(const GdnArgs& a, const GdnCursor& at, bool quant, Out3 out, Act t) {
    const GdnShape& s = a.s;
    need(s.Hk > 0 && s.Hv >= s.Hk && s.Hv % s.Hk == 0, "the value heads are a multiple of the key heads"); need(s.Dv == 64 || s.Dv == 128 || s.Dv == 256, "64, 128 or 256 columns per head"); need(s.nh >= 1 && s.nh <= 4, "1 to 4 pairs per token");
    need(a.M > 0 && a.x && a.x_tok >= s.C && a.b && a.state, "tokens, the projection, b or the state is missing"); need(!a.a || (a.gain && a.bias), "a needs gain and bias");
    need(at.pos >= at.base && at.base >= 0 && at.pos - at.base <= kGdnRing - kGdnMaxStep, "the cursor does not fit the state"); need(a.out && (!quant || a.act), "the output is missing.  out is needed in any case");
    need(!((uintptr_t) a.x % 64 || (uintptr_t) a.w % 64 || (uintptr_t) a.state % 64 || a.x_tok % 16 || s.C % 16), "x, w and state must be aligned to 64 bytes, x_tok and C multiples of 16");
    if (quant) need((s.Hv * s.Dv) % out3_multiple(out, t) == 0, "Q8_0 blocks need a multiple of 64 output columns, Q8_K of 256");
}
template <Act T, Out3 O, bool Quant> sycl::event step(sycl::queue& q, const GdnArgs& args, GdnCursor& at, const std::vector<sycl::event>& deps, int keep) {
    check(args, at, Quant, O, T); need(args.M <= kGdnMaxStep, "at most 16 tokens per step"); need(keep >= 0 && keep <= 16, "keep is 0 to 16");
    GdnArgs a = args; const int cores = std::max(1, (int) q.get_device().get_info<sycl::info::device::max_compute_units>() / 8), local = gdn_local(a.s, cores), most = gdn_step_tokens(a.s, local); sycl::event e; std::vector<sycl::event> wait = deps;
    a.commit = keep == 0; a.fold = !a.commit && gdn_must_fold(at, args.M, keep);
    for (int m = 0; m < args.M; m += most) {                             // several launches only for more than 13 tokens with 4 pairs each.  The bits are the same
        a.M = std::min(most, args.M - m); a.pos = at.pos + m; a.base = at.base; a.act0 = args.act0 + m;
        a.x = args.x + (size_t) m * a.x_tok; a.a = args.a ? args.a + (size_t) m * a.a_tok : nullptr; a.b = args.b + (size_t) m * a.b_tok; a.z = args.z ? args.z + (size_t) m * a.z_tok : nullptr; a.out = args.out + (size_t) m * a.s.Hv * a.s.Dv;
        const size_t n = (size_t) a.s.Hv * gdn_blocks(a.s);
        e = q.submit([&](sycl::handler& h) { h.depends_on(wait); h.parallel_for(sycl::nd_range<1>(n, (size_t) local), GdnStep<T, O, Quant>{gdn_ready(a, local), GdnSlm::of(h, gdn_step_slm(a.s, local, a.M))}); });
        if (a.fold) { at.base = at.pos; a.fold = false; } if (a.commit) at.base = at.pos + m + a.M;
        wait = {e};
    }
    at.pos += args.M; return e;
}
template <int NH> sycl::event prep(sycl::queue& q, const GdnArgs& a, const std::vector<sycl::event>& deps) {
    return q.submit([&](sycl::handler& h) { h.depends_on(deps); h.parallel_for(sycl::nd_range<1>((size_t) a.chunks * gdn_prep_items(a.s), 1), GdnPrep<NH>{a}); });
}
template <int C> sycl::event scan(sycl::queue& q, const GdnArgs& a, int threads, const sycl::event& e) {
    return q.submit([&](sycl::handler& h) { h.depends_on(e); h.parallel_for(sycl::nd_range<1>((size_t) a.s.Hv * a.s.Dv / C, (size_t) threads), GdnScan<C>{a, GdnSlm::of(h, gdn_scan_slm(threads, 8 / C)), threads}); });
}
template <Act T, Out3 O, bool Quant> sycl::event prefill(sycl::queue& q, const GdnArgs& args, GdnCursor& at, const std::vector<sycl::event>& deps) {
    check(args, at, Quant, O, T); const GdnShape& s = args.s; need(args.work && args.work_bytes >= gdn_chunk_bytes(s) && (uintptr_t) args.work % 64 == 0, "a prefill needs work, at least gdn_chunk_bytes(s), aligned to 64 bytes");
    const int cores = std::max(1, (int) q.get_device().get_info<sycl::info::device::max_compute_units>() / 8), width = norm2_width(s.Hv * s.Dv), most = (int) std::min<size_t>(args.work_bytes / gdn_chunk_bytes(s), 4096) * gdn_per_chunk(s), threads = gdn_local(s, cores), split = gdn_scan_split(s, cores);
    std::vector<sycl::event> wait = deps;
    for (int m = 0; m < args.M; m += most) {
        GdnArgs a = args; a.M = std::min(most, args.M - m); a.pos = at.pos; a.base = at.base; a.x += (size_t) m * a.x_tok; a.a = args.a ? args.a + (size_t) m * a.a_tok : nullptr; a.b += (size_t) m * a.b_tok; a.out += (size_t) m * s.Hv * s.Dv; a = gdn_ready(a, threads / split);
        const sycl::event e = s.nh == 1 ? prep<1>(q, a, wait) : s.nh == 2 ? prep<2>(q, a, wait) : s.nh == 3 ? prep<3>(q, a, wait) : prep<4>(q, a, wait);
        wait = {split == 1 ? scan<8>(q, a, threads, e) : scan<4>(q, a, threads, e)};
        at.pos += a.M; at.base = at.pos;
    }
    return q.submit([&](sycl::handler& h) { h.depends_on(wait); h.parallel_for(sycl::nd_range<1>((size_t) args.M * width, (size_t) width), GdnFinish<T, O, Quant>{gdn_ready(args)}); });
}
}  // namespace

sycl::event gdn_reset(sycl::queue& q, const GdnShape& s, uint8_t* state, GdnCursor& at, const std::vector<sycl::event>& deps) { at = {}; return q.memset(state, 0, gdn_state_bytes(s), deps); }
template <Act T> sycl::event gdn_step(sycl::queue& q, Out3 out, const GdnArgs& a, GdnCursor& at, const std::vector<sycl::event>& deps, int keep) {
    if (out == Out3::Batch) return step<T, Out3::Batch, true>(q, a, at, deps, keep);
    if (out == Out3::Token) return step<T, Out3::Token, true>(q, a, at, deps, keep);
    if constexpr (T == Act::Q8_K) { if (out == Out3::Q8_K) return step<T, Out3::Q8_K, true>(q, a, at, deps, keep); }
    else { if (out == Out3::Q8_0) return step<T, Out3::Q8_0, true>(q, a, at, deps, keep); if (out == Out3::Q8_1) return step<T, Out3::Q8_1, true>(q, a, at, deps, keep); }
    need(false, "this kind of block does not go with the activation type"); return {};
}
template <Act T> sycl::event gdn_prefill(sycl::queue& q, Out3 out, const GdnArgs& a, GdnCursor& at, const std::vector<sycl::event>& deps) {
    if (out == Out3::Batch) return prefill<T, Out3::Batch, true>(q, a, at, deps);
    if (out == Out3::Token) return prefill<T, Out3::Token, true>(q, a, at, deps);
    if constexpr (T == Act::Q8_K) { if (out == Out3::Q8_K) return prefill<T, Out3::Q8_K, true>(q, a, at, deps); }
    else { if (out == Out3::Q8_0) return prefill<T, Out3::Q8_0, true>(q, a, at, deps); if (out == Out3::Q8_1) return prefill<T, Out3::Q8_1, true>(q, a, at, deps); }
    need(false, "this kind of block does not go with the activation type"); return {};
}
sycl::event gdn_step(sycl::queue& q, const GdnArgs& a, GdnCursor& at, const std::vector<sycl::event>& deps, int keep) { return step<Act::Q8_0, Out3::Batch, false>(q, a, at, deps, keep); }
sycl::event gdn_prefill(sycl::queue& q, const GdnArgs& a, GdnCursor& at, const std::vector<sycl::event>& deps) { return prefill<Act::Q8_0, Out3::Batch, false>(q, a, at, deps); }
sycl::event gdn_conv(sycl::queue& q, const GdnConvArgs& args, const std::vector<sycl::event>& deps) {
    GdnConvArgs a = args; a.share = gdn_conv_share(a.M);
    need(a.x && a.w && a.ring && a.M > 0 && a.C > 0 && a.C % 64 == 0 && a.x_tok >= a.C && a.pos >= 0, "convolution: a multiple of 64 channels, taps and the ring of old rows"); const size_t w = (size_t) gdn_conv_width(a.M);
    return q.submit([&](sycl::handler& h) { h.depends_on(deps); h.parallel_for(sycl::nd_range<1>((size_t) (a.C / 64) * w, w), GdnConv{a}); });
}
template sycl::event gdn_step<Act::Q8_0>(sycl::queue&, Out3, const GdnArgs&, GdnCursor&, const std::vector<sycl::event>&, int);
template sycl::event gdn_step<Act::Q8_K>(sycl::queue&, Out3, const GdnArgs&, GdnCursor&, const std::vector<sycl::event>&, int);
template sycl::event gdn_prefill<Act::Q8_0>(sycl::queue&, Out3, const GdnArgs&, GdnCursor&, const std::vector<sycl::event>&);
template sycl::event gdn_prefill<Act::Q8_K>(sycl::queue&, Out3, const GdnArgs&, GdnCursor&, const std::vector<sycl::event>&);
}  // namespace strata::xe2
