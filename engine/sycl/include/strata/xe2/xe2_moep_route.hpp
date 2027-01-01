// SPDX-License-Identifier: MIT
// xe2_moep_route.hpp - the router for all tokens of a prompt part in ONE launch: logits, softmax or sigmoid, top-k, weights, and who computes what (the plan of xe2_moep.hpp).
// The rules are those of xe2_router.hpp: exact fp32 sums, the largest score + bias first, equal ones: the lower index.
//
// Who does what.  A block is 32 tokens.
//   1. `parts` work-groups of 32 threads per block compute its logits: 4 experts x 8 tokens per thread and tile
//   2. the group that finds it was the last of its block picks the experts of these 32 tokens, one token per thread, and writes one word per expert: which of the 32 tokens use it
//   3. the group that finds its block was the last one counts these bits over all blocks: where the slots of every expert begin, and the units
// Nobody ever waits for another group.  The number of tokens may lie in device memory, so a recorded launch serves every prompt part up to the largest: groups without work leave at once.
#pragma once
#include "xe2_moep.hpp"
#include "xe2_router.hpp"

namespace strata::xe2 {

struct MoepRoute {
    float* logits;                     // [M][E]: written by the launch, or read if it is launched for given logits
    const uint8_t* w;                  // the router matrix as in the GGUF file, [E][D] fp16 or fp32
    const float* x;                    // the input, [M][D]
    const float* bias;                 // [E], added to the score for the choice only; may be null
    const int32_t* count;              // how many tokens there are, 1 .. M, in device memory; null: M
    uint8_t* plan;                     // moep_plan_bytes
    uint32_t* state;                   // moep_route_state_bytes(M).  Zero before the first launch; every launch leaves it that way
    int M, E, D, top;                  // M: the most tokens.  E: a multiple of 16, up to 512.  D: a multiple of 64
    Score score; int norm; float scale;                                  // norm: weights divided by the sum of the picked ones; then times scale
    int parts = 1;                     // set by the launcher
};
constexpr int kMoepRouteSlm = 4096, kMoepExpertsPerGroup = 32;           // bytes; the 32 tokens of a block x 32 experts are one tile for each of the 32 threads
constexpr size_t moep_route_state_bytes(int M) { return 64 + (size_t) pad_to((M + 31) / 32, 16) * 4; }                           // finished blocks; then for each block: groups that have its logits

#if defined(STRATA_XE2_HOST_MODEL)
template <int N> XE2_FN es::simd<int32_t, N> moep_count_bits(es::simd<uint32_t, N> v) { es::simd<int32_t, N> r; for (int i = 0; i < N; ++i) r.v[i] = __builtin_popcount(v.v[i]); return r; }
/// bit i of the result: bit `at` of lane i
XE2_FN uint32_t moep_column(es::simd<uint32_t, 32> v, uint32_t at) { uint32_t m = 0; for (int i = 0; i < 32; ++i) m |= (v.v[i] >> at & 1u) << i; return m; }
#else
template <int N> XE2_FN es::simd<int32_t, N> moep_count_bits(es::simd<uint32_t, N> v) { return es::cbit(v); }
XE2_FN uint32_t moep_column(es::simd<uint32_t, 32> v, uint32_t at) { return es::pack_mask(((v >> at) & 1u) != 0u); }
#endif

/// token m: its experts and weights go to the plan; result: one bit per expert
XE2_FN void moep_pick_token(const MoepRoute& a, const MoepLayout& at, int m, es::simd<uint32_t, 16>& bits) {
    es::simd<float, kRouterExperts> key, s; es::simd<float, kMoepTop> picked(0.0f); es::simd<int32_t, kMoepTop> who(-1);
    load_row(key, a.logits + (size_t) m * a.E, a.E, kNoExpert);
    if (a.score == Score::Softmax) {
        const float most = es::hmax<float>(key); es::simd<float, 16> sum(0.0f);
        urange<kRouterExperts / 16>([&](auto i) XE2_LAMBDA { es::simd<float, 16> p = es::exp2(es::simd<float, 16>((es::simd<float, 16>(key.template select<16, 1>(16 * i)) - most) * kLog2e)); s.template select<16, 1>(16 * i) = p; sum += p; });
        const float inv = es::inv(es::simd<float, 1>(sum16(sum)))[0]; s = s * inv;
    } else urange<kRouterExperts / 16>([&](auto i) XE2_LAMBDA { s.template select<16, 1>(16 * i) = es::inv(es::simd<float, 16>(es::exp2(es::simd<float, 16>(es::simd<float, 16>(key.template select<16, 1>(16 * i)) * -kLog2e)) + 1.0f)); });
    if (a.bias) { load_row(key, a.bias, a.E, kNoExpert); key += s; }
    float all = 0.0f;
    for (int i = 0; i < a.top; ++i) {
        int e = first_equal<kRouterExperts>(key, es::hmax<float>(key)); if (e < 0 || e >= a.E) { e = 0; while (lane<uint32_t, 16>(bits, e >> 5) >> (e & 31) & 1u) ++e; }             // only if the logits were not numbers: still different experts
        const float p = lane<float, kRouterExperts>(s, e); all += p; set_lane<float, kRouterExperts>(key, e, kTaken); set_lane<float, kMoepTop>(picked, i, p); set_lane<int32_t, kMoepTop>(who, i, e);
        set_lane<uint32_t, 16>(bits, e >> 5, lane<uint32_t, 16>(bits, e >> 5) | 1u << (e & 31));
    }
    float f = a.scale; if (a.norm) f = f * (float) es::inv(es::simd<float, 1>(all))[0];
    sync::put<int32_t, 16>(a.plan + at.who_at() + (size_t) m * 64, who); sync::put<float, 16>(a.plan + at.weight_at() + (size_t) m * 64, es::simd<float, 16>(picked * f));
}
/// 32 numbers in local memory that thread 0 .. 31 left as [thread][4]: the sum of number I over the threads before this one, and over all
template <int I> XE2_FN int moep_before(es::simd<int32_t, 128>& c, int lid, int& all) {
    es::simd<int, 32> v = c.template select<32, 4>(I); all = sum_of<32>(v); v.merge(es::simd<int, 32>(0), count_up<32>() > lid - 1); return sum_of<32>(v);
}
/// the last group of the launch: slots and units, 16 experts per thread
XE2_FN void moep_number(const MoepRoute& a, const MoepLayout& at, int tokens, int lid, const Slm& slm) {
    const int blocks = (tokens + 31) / 32, e0 = 16 * lid; const bool mine = e0 < a.E; const size_t row = (size_t) a.E * 4;
    es::simd<int32_t, 16> n(0); es::simd<int32_t, 4> sums(0);
    if (mine) {
        for (int b = 0; b < blocks; ++b) n += moep_count_bits<16>(sync::ld<uint32_t, 16>(a.plan + at.mask_at() + b * row + e0 * 4));
        sums.template select<1, 1>(0) = es::simd<int32_t, 1>(sum_of<16>(n)); sums.template select<1, 1>(1) = es::simd<int32_t, 1>(sum_of<16>(es::simd<int, 16>((n + 31) >> 5)));
        es::simd<int, 16> one(0); one.merge(es::simd<int, 16>(1), n > 0); sums.template select<1, 1>(2) = es::simd<int32_t, 1>(sum_of<16>(one));
    }
    slm.template store<int32_t, 4>((uint32_t) lid * 16, sums);
    es::barrier();
    es::simd<int32_t, 128> c; urange<2>([&](auto i) XE2_LAMBDA { c.template select<64, 1>(64 * i) = slm.template load<int32_t, 64>(256 * i); });
    int slots, units, active; const int s0 = moep_before<0>(c, lid, slots); int u = moep_before<1>(c, lid, units); moep_before<2>(c, lid, active);
    if (mine) {
        es::simd<int32_t, 16> up = n;                                    // running sums over the 16 experts, in steps of 1, 2, 4 and 8
        urange<4>([&](auto i) XE2_LAMBDA { constexpr int d = 1 << i; es::simd<int32_t, 16> z(0); z.template select<16 - d, 1>(d) = es::simd<int32_t, 16 - d>(up.template select<16 - d, 1>(0)); up += z; });
        es::simd<int32_t, 16> first = up - n + s0, run = first;
        for (int b = 0; b < blocks; ++b) {
            sync::put<int32_t, 16>(a.plan + at.place_at() + b * row + e0 * 4, run);
            run += moep_count_bits<16>(sync::ld<uint32_t, 16>(a.plan + at.mask_at() + b * row + e0 * 4));
        }
        for (int i = 0; i < 16; ++i) for (int s = lane<int32_t, 16>(first, i), end = s + lane<int32_t, 16>(n, i); s < end; s += kMoepBlock, ++u) {
            es::simd<int32_t, 4> unit(0); unit.template select<1, 1>(0) = es::simd<int32_t, 1>(e0 + i); unit.template select<1, 1>(1) = es::simd<int32_t, 1>(s); unit.template select<1, 1>(2) = es::simd<int32_t, 1>(end - s < kMoepBlock ? end - s : kMoepBlock);
            sync::put<int32_t, 4>(a.plan + at.units_at() + (size_t) u * 16, unit);
        }
    }
    if (lid == 0) {
        es::simd<int32_t, 16> h(0); h.template select<1, 1>(0) = es::simd<int32_t, 1>(tokens); h.template select<1, 1>(1) = es::simd<int32_t, 1>(units); h.template select<1, 1>(2) = es::simd<int32_t, 1>(slots); h.template select<1, 1>(3) = es::simd<int32_t, 1>(active);
        sync::put<int32_t, 16>(a.plan, h); sync::put<uint32_t, 1>(reinterpret_cast<uint8_t*>(a.state), es::simd<uint32_t, 1>(0u));
    }
    sync::fence_out();
}
/// adds 1 to a counter for the whole group, after all of its stores: true if that makes it `full`
XE2_FN bool moep_last(uint32_t* counter, int full, int lid, const Slm& slm) {
    sync::fence_out();
    es::barrier();
    if (lid == 0) tell_all(slm, 16, sync::add1(counter));
    es::barrier();
    const bool last = (int) (uint32_t) slm.template load<uint32_t, 1>((uint32_t) lid * 16)[0] == full - 1;
    es::barrier();                                                       // the local memory gets another use
    return last;
}
/// one thread of the launch: a.parts groups per block of 32 tokens, kRouterThreads threads, kMoepRouteSlm bytes of local memory.  R: RowsF16, RowsF32 or Given
template <class R> XE2_FN void moep_route_thread(const MoepRoute& a, int grp, int lid, const Slm& slm) {
    const MoepLayout at{a.M, a.E, a.top}; int tokens = a.M; if (a.count) { const int n = sync::ld<int32_t, 1>(reinterpret_cast<const uint8_t*>(a.count))[0]; if (n < tokens) tokens = n; }
    int b = 0; if constexpr (std::is_same_v<R, Given>) b = grp; else b = grp / a.parts;
    if (b * kMoepBlock >= tokens) return;
    const int t0 = b * kMoepBlock, nt = tokens - t0 < kMoepBlock ? tokens - t0 : kMoepBlock;
    if constexpr (!std::is_same_v<R, Given>) {
        const RouterArgs r{a.logits + (size_t) t0 * a.E, a.w, nullptr, a.x + (size_t) t0 * a.D, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nt, a.E, a.D, a.top, a.score, a.norm, a.scale};
        router_rows<R::B, 8>(r, grp - b * a.parts, lid, slm);
        if (!moep_last(a.state + 16 + b, a.parts, lid, slm)) return;
        if (lid == 0) sync::put<uint32_t, 1>(reinterpret_cast<uint8_t*>(a.state + 16 + b), es::simd<uint32_t, 1>(0u));
    }
    es::simd<uint32_t, 16> bits(0u); if (lid < nt) moep_pick_token(a, at, t0 + lid, bits);
    urange<16>([&](auto w) XE2_LAMBDA { slm.template store<uint32_t, 1>((uint32_t) (w * 128 + lid * 4), es::simd<uint32_t, 1>(bits.template select<1, 1>(w))); });              // [word of 32 experts][token]
    es::barrier();
    if (16 * lid < a.E) {
        const es::simd<uint32_t, 32> word = slm.template load<uint32_t, 32>((uint32_t) (lid / 2 * 128)); es::simd<uint32_t, 16> mask(0u); const uint32_t half = (uint32_t) (lid % 2 * 16);
        urange<16>([&](auto i) XE2_LAMBDA { mask.template select<1, 1>(i) = es::simd<uint32_t, 1>(moep_column(word, half + i)); });
        sync::put<uint32_t, 16>(a.plan + at.mask_at() + ((size_t) b * a.E + 16 * lid) * 4, mask);
    }
    if (moep_last(a.state, (tokens + kMoepBlock - 1) / kMoepBlock, lid, slm)) moep_number(a, at, tokens, lid, slm);
}
/// work-groups of the launch
template <class R> int moep_route_parts(int E) { return std::is_same_v<R, Given> ? 1 : (E + kMoepExpertsPerGroup - 1) / kMoepExpertsPerGroup; }

}  // namespace strata::xe2
