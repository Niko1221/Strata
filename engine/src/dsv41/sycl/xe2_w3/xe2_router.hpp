// SPDX-License-Identifier: MIT
// xe2_router.hpp - the router of a mixture-of-experts layer in ONE launch: logits, softmax or sigmoid, top-k, weights, and the index from tokens to experts.  The result is the plan that
// xe2_moe3.hpp reads, so the experts can be launched right behind it and the CPU never has to see the routing.  Up to 32 tokens, 512 experts, 16 experts per token.
//
//   logits  y[m][e] = sum_k W[e][k] * x[m][k]        W: fp16 or fp32 rows as in the GGUF file with float activations, exact fp32 sums; or tiles of a quantized format with int8 activations;
//                                                    or no product at all: the logits are given
//   score   softmax over all experts, or a sigmoid per expert
//   pick    the `top` experts with the largest score + bias; equal ones: the lower index.  Without a bias the logits themselves are compared, so scores that round to the same number do not matter
//   weight  the score (without the bias), divided by the sum of the picked ones if `norm` is set, times `scale`
//
// Who does what.  Every work-group has 32 threads.  All of them compute logits; each group then adds 1 to a counter, and the one that finds that it is the last does the rest alone:
// one thread per token picks, then every thread takes a 32nd of the experts and writes their part of the plan.  Nobody ever waits for another group, so nothing can lock up.
//
// The plan is a masked one: entry n is an active expert with all tokens of the batch, and tokens that were not routed to it have weight 0.
#pragma once
#include "xe2_fetch.hpp"
#include "xe2_moe3.hpp"

namespace strata::xe2 {

enum class Score : int { Softmax, Sigmoid, SqrtSoftplus };
struct RouterArgs {
    float* logits;                     // [M][E]: written by the launch, or read if it is launched for given logits
    const uint8_t* w;                  // the router matrix, E x D
    const uint8_t* table;              // codebook of its format, if it has one
    const void* x;                     // float [M][D] for fp16 and fp32 rows; act2_bytes(F::A, M, D) for tiles
    const float* bias;                 // [E], added to the score for the choice only; may be null
    const Moe3Head* heads;             // [entries + 1], from router_heads
    uint8_t* plan;                     // router_layout(M, E, top).bytes()
    int32_t *ids, *offsets, *tokens;   // the routing as lists, for other kernels: active experts [entries], where their tokens start [entries + 1], tokens in ascending order [M * top].
    float* weights;                    //   weights of those tokens.  All four or none: ids may be null
    uint32_t* state;                   // 16 numbers, zero before the first launch.  Every launch leaves them zero
    int M, E, D, top;                  // E: a multiple of 16.  D: a multiple of 64 for rows, of the block size for tiles
    Score score; int norm; float scale;
    const float* bias_vl = nullptr;    // optional DSV41 vision-token routing bias [E]; selected for token m when ((vl_mask >> m) & 1)
    uint32_t vl_mask = 0u;
    int entries_at = 0, slots_at = 0, split = 1, rows = 1, groups = 1;       // set by the launcher
};
constexpr int kRouterThreads = 32, kRouterExperts = 512, kRouterTop = 16;
constexpr int router_lanes(int M) { return M <= 16 ? 16 : 32; }          // slots per entry
constexpr int router_entries(int M, int E, int top) { return std::min(E, M * top); }                                            // the most experts that can be active
constexpr Moe3Layout router_layout(int M, int E, int top) { return {1, router_entries(M, E, top), router_entries(M, E, top) * router_lanes(M)}; }
constexpr int router_tokens(int M) { return M <= 8 ? 8 : M <= 16 ? 16 : 32; }                                                   // for moe3: tokens per thread
constexpr int router_pick_slm(int M, int E) { return E * router_lanes(M) * 4 + kRouterThreads * 16; }
/// What the workers of moe3 have to do for 0, 1, 2 .. active experts: how to cut the layer depends on their number, and only the GPU knows it.  z: the shape of the layer, z.M = M
inline std::vector<Moe3Head> router_heads(int E, int top, const Moe3Shape& z) {
    std::vector<Moe3Head> h(1); for (int n = 1; n <= router_entries(z.M, E, top); ++n) h.push_back(moe3_head_of(n, 1, moe3_cut(n, 1, router_tokens(z.M), z), z)); return h;
}

// ---------------------------------------------------------------------------------------------------- device, or host model
#if defined(STRATA_XE2_HOST_MODEL)
template <int N> XE2_FN es::simd<float, N> router_log2(es::simd<float, N> v) { es::simd<float, N> r; for (int i = 0; i < N; ++i) r.v[i] = std::log2(v.v[i]); return r; }
template <int N> XE2_FN void router_zero_nan(es::simd<float, N>& v) { for (int i = 0; i < N; ++i) if (!(v.v[i] >= 0.0f)) v.v[i] = 0.0f; }
template <int N> XE2_FN int first_equal(es::simd<float, N>& v, float x) { for (int i = 0; i < N; ++i) if (v.v[i] == x) return i; return -1; }
template <int N> XE2_FN uint32_t used_lanes(es::simd<float, N> v) { uint32_t m = 0; for (int i = 0; i < N; ++i) m |= (uint32_t) (v.v[i] != 0.0f) << i; return m; }
XE2_FN int bits_in(uint32_t v) { return __builtin_popcount(v); }
XE2_FN int lowest_bit(uint32_t v) { return __builtin_ctz(v); }
template <class T, int N> XE2_FN T lane(es::simd<T, N>& v, int i) { if (i < 0 || i >= N) es::die("lane out of range", nullptr, (size_t) i); return v.v[i]; }
template <class T, int N> XE2_FN void set_lane(es::simd<T, N>& v, int i, T x) { if (i < 0 || i >= N) es::die("lane out of range", nullptr, (size_t) i); v.v[i] = x; }
template <int N> XE2_FN es::simd<int, N> count_up() { es::simd<int, N> r; for (int i = 0; i < N; ++i) r.v[i] = i; return r; }
#else
template <int N> XE2_FN es::simd<float, N> router_log2(es::simd<float, N> v) { return es::log2(v); }
template <int N> XE2_FN void router_zero_nan(es::simd<float, N>& v) { es::simd_mask<N> ok = (v >= 0.0f); v.merge(es::simd<float, N>(0.0f), ok == 0); }
/// the first lane that holds x, or -1
template <int N> XE2_FN int first_equal(es::simd<float, N>& v, float x) {
    es::simd<uint32_t, N / 32> m;
    urange<N / 32>([&](auto i) XE2_LAMBDA { m.template select<1, 1>(i) = es::pack_mask(es::simd<float, 32>(v.template select<32, 1>(32 * i)) == x); });
    es::simd<uint32_t, N / 32> at = es::fbl(m) + es::simd<uint32_t, N / 32>(0u, 32u);
    at.merge(es::simd<uint32_t, N / 32>(0x7FFFFFFFu), m == 0u);
    const uint32_t r = es::hmin<uint32_t>(at); return r == 0x7FFFFFFFu ? -1 : (int) r;
}
/// which of up to 32 lanes are not zero
template <int N> XE2_FN uint32_t used_lanes(es::simd<float, N> v) { return es::pack_mask(v != 0.0f); }
XE2_FN int bits_in(uint32_t v) { return (int) es::cbit(v); }
XE2_FN int lowest_bit(uint32_t v) { return (int) es::fbl(v); }
template <class T, int N> XE2_FN T lane(es::simd<T, N>& v, int i) { return v[i]; }
template <class T, int N> XE2_FN void set_lane(es::simd<T, N>& v, int i, T x) { v.template select<1, 1>(i) = x; }
template <int N> XE2_FN es::simd<int, N> count_up() { return es::simd<int, N>(0, 1); }
#endif
/// the sum of 16 lanes in pairs
XE2_FN float sum16(es::simd<float, 16> v) {
    es::simd<float, 8> a = es::simd<float, 8>(v.template select<8, 1>(0)) + es::simd<float, 8>(v.template select<8, 1>(8)); es::simd<float, 4> b = es::simd<float, 4>(a.template select<4, 1>(0)) + es::simd<float, 4>(a.template select<4, 1>(4));
    es::simd<float, 2> c = es::simd<float, 2>(b.template select<2, 1>(0)) + es::simd<float, 2>(b.template select<2, 1>(2)); return (float) c[0] + (float) c[1];
}

// ---------------------------------------------------------------------------------------------------- top-k and the plan: one group of 32 threads
constexpr float kNoExpert = -1e30f, kTaken = -2e30f, kLog2e = 1.44269504f;
/// up to 512 floats, `none` in the lanes after them
XE2_FN void load_row(es::simd<float, kRouterExperts>& v, const float* p, int E, float none) {
    v = none;
    urange<kRouterExperts / 64>([&](auto i) XE2_LAMBDA {
        const uint8_t* q = reinterpret_cast<const uint8_t*>(p + 64 * i);
        if (64 * i + 64 <= E) v.template select<64, 1>(64 * i) = sync::ld<float, 64>(q);
        else if (64 * i < E) urange<3>([&](auto j) XE2_LAMBDA { if (64 * i + 16 * j < E) v.template select<16, 1>(64 * i + 16 * j) = sync::ld<float, 16>(q + 64 * j); });
    });
}
/// token m: its experts and weights go to table[expert][m] in local memory, which was zero
XE2_FN void router_pick_token(const RouterArgs& a, int m, uint32_t row, const Slm& slm) {
    es::simd<float, kRouterExperts> key, s; es::simd<float, kRouterTop> picked(0.0f); es::simd<uint32_t, kRouterTop> who(0u);
    load_row(key, a.logits + (size_t) m * a.E, a.E, kNoExpert);
    if (a.score == Score::Softmax) {
        const float top = es::hmax<float>(key); es::simd<float, 16> sum(0.0f);
        urange<kRouterExperts / 16>([&](auto i) XE2_LAMBDA { es::simd<float, 16> p = es::exp2(es::simd<float, 16>((es::simd<float, 16>(key.template select<16, 1>(16 * i)) - top) * kLog2e)); s.template select<16, 1>(16 * i) = p; sum += p; });
        const float inv = es::inv(es::simd<float, 1>(sum16(sum)))[0]; s = s * inv;
    } else if (a.score == Score::SqrtSoftplus) {
        constexpr float kLn2 = 0.6931471805599453f;
        urange<kRouterExperts / 16>([&](auto i) XE2_LAMBDA {
            es::simd<float, 16> x = key.template select<16, 1>(16 * i);
            es::simd<float, 16> sp = router_log2<16>(es::simd<float, 16>(es::exp2(es::simd<float, 16>(x * kLog2e)) + 1.0f)) * kLn2;
            sp.merge(x, x > 20.0f);
            sp.merge(es::simd<float, 16>(0.0f), sp < 0.0f);
            es::simd<float, 16> sc = es::sqrt(sp);
            router_zero_nan<16>(sc);
            s.template select<16, 1>(16 * i) = sc;
        });
    } else urange<kRouterExperts / 16>([&](auto i) XE2_LAMBDA { s.template select<16, 1>(16 * i) = es::inv(es::simd<float, 16>(es::exp2(es::simd<float, 16>(es::simd<float, 16>(key.template select<16, 1>(16 * i)) * -kLog2e)) + 1.0f)); });
    const float* bptr = (a.bias_vl && ((a.vl_mask >> m) & 1u)) ? a.bias_vl : a.bias;
    if (bptr) { load_row(key, bptr, a.E, kNoExpert); key += s; }
    else if (a.score == Score::SqrtSoftplus) { key = s; }
    float all = 0.0f;
    for (int i = 0; i < a.top; ++i) {
        int e = first_equal<kRouterExperts>(key, es::hmax<float>(key));
        if (e < 0 || e >= a.E) {
            e = 0;
            for (int j = 0; j < a.E; ++j) {
                if (lane<float, kRouterExperts>(key, j) != kTaken) { e = j; break; }
            }
        }
        const float p = lane<float, kRouterExperts>(s, e); all += p; set_lane<float, kRouterExperts>(key, e, kTaken); set_lane<float, kRouterTop>(picked, i, p); set_lane<uint32_t, kRouterTop>(who, i, (uint32_t) e);
    }
    float f = a.scale;
    if (a.norm) {
        const float denom = (a.score == Score::SqrtSoftplus) ? (all + 1e-20f) : all;
        f = f * (float) es::inv(es::simd<float, 1>(denom))[0];
    }
    for (int i = 0; i < a.top; ++i) {
        float w = lane<float, kRouterTop>(picked, i) * f; if (w == 0.0f) w = 0x1p-126f;                                           // too small for a float: still routed, and nothing in the sum
        slm.template store<float, 1>(lane<uint32_t, kRouterTop>(who, i) * row + (uint32_t) m * 4, es::simd<float, 1>(w));
    }
}
/// experts e0 .. e1 - 1: writes their entries, starting with entry n, and their tokens in the lists, starting at t.  L: slots per entry
template <int L> XE2_FN void router_write(const RouterArgs& a, int e0, int e1, int n, int t, uint32_t row, const Slm& slm) {
    for (int e = e0; e < e1; ++e) {
        es::simd<float, L> p = slm.template load<float, L>((uint32_t) e * row); uint32_t used = used_lanes<L>(p);
        if (used == 0u) continue;
        es::simd<int32_t, 4> en; en.template select<1, 1>(0) = e; en.template select<1, 1>(1) = n * L; en.template select<1, 1>(2) = a.M; en.template select<1, 1>(3) = 0;
        sync::put<int32_t, 4>(a.plan + a.entries_at + (size_t) n * 16, en);
        es::simd<uint32_t, 2 * L> s; s.template select<L, 2>(0) = es::simd<uint32_t, L>(count_up<L>()); s.template select<L, 2>(1) = es::simd<uint32_t, L>(p.template bit_cast_view<uint32_t>());
        sync::put<uint32_t, 2 * L>(a.plan + a.slots_at + (size_t) n * L * 8, s);
        if (a.ids) {
            sync::put<int32_t, 1>(reinterpret_cast<uint8_t*>(a.ids + n), es::simd<int32_t, 1>(e)); sync::put<int32_t, 1>(reinterpret_cast<uint8_t*>(a.offsets + n), es::simd<int32_t, 1>(t));
            for (; used; used &= used - 1u, ++t) { const int m = lowest_bit(used); sync::put<int32_t, 1>(reinterpret_cast<uint8_t*>(a.tokens + t), es::simd<int32_t, 1>(m)); sync::put<float, 1>(reinterpret_cast<uint8_t*>(a.weights + t), es::simd<float, 1>(lane<float, L>(p, m))); }
        }
        ++n;
    }
}
XE2_FN void router_pick(const RouterArgs& a, int lid, const Slm& slm) {
    const int L = router_lanes(a.M), e0 = a.E * lid / kRouterThreads, e1 = a.E * (lid + 1) / kRouterThreads; const uint32_t row = (uint32_t) L * 4, counts = (uint32_t) a.E * row;
    for (uint32_t at = (uint32_t) e0 * row; at < (uint32_t) e1 * row; at += 64) slm.template store<float, 16>(at, es::simd<float, 16>(0.0f));
    es::barrier();
    if (lid < a.M) router_pick_token(a, lid, row, slm);
    es::barrier();
    int active = 0, routed = 0;
    for (int e = e0; e < e1; ++e) {
        uint32_t used = used_lanes<16>(slm.template load<float, 16>((uint32_t) e * row)); if (L == 32) used |= used_lanes<16>(slm.template load<float, 16>((uint32_t) e * row + 64)) << 16;
        active += used != 0u; routed += bits_in(used);
    }
    es::simd<int, 4> mine(0); mine.template select<1, 1>(0) = active; mine.template select<1, 1>(1) = routed;
    slm.template store<int, 4>(counts + (uint32_t) lid * 16, mine);
    es::barrier();
    es::simd<int, 128> c; urange<2>([&](auto i) XE2_LAMBDA { c.template select<64, 1>(64 * i) = slm.template load<int, 64>(counts + 256 * i); });
    es::simd<int, 32> ca = c.template select<32, 4>(0), cr = c.template select<32, 4>(1), at = count_up<32>();
    const int entries = sum_of<32>(ca), tokens = sum_of<32>(cr);
    ca.merge(es::simd<int, 32>(0), at > lid - 1); cr.merge(es::simd<int, 32>(0), at > lid - 1);                                   // what the threads before this one have
    const int n = sum_of<32>(ca), t = sum_of<32>(cr);
    if (L == 16) router_write<16>(a, e0, e1, n, t, row, slm); else router_write<32>(a, e0, e1, n, t, row, slm);
    if (lid == 0) {
        sync::put<uint32_t, 16>(a.plan, sync::ld<uint32_t, 16>(reinterpret_cast<const uint8_t*>(a.heads + entries)));
        es::simd<int32_t, 2> begin(0); begin.template select<1, 1>(1) = entries; sync::put<int32_t, 2>(a.plan + 64, begin);
        if (a.ids) sync::put<int32_t, 1>(reinterpret_cast<uint8_t*>(a.offsets + entries), es::simd<int32_t, 1>(tokens));
        sync::put<uint32_t, 1>(reinterpret_cast<uint8_t*>(a.state), es::simd<uint32_t, 1>(0u));
    }
    sync::fence_out();
}
/// after its share of the logits: true for the threads of the group that was the last one
XE2_FN bool router_last(const RouterArgs& a, int lid, const Slm& slm) {
    sync::fence_out();
    es::barrier();
    if (lid == 0) tell_all(slm, 16, sync::add1(a.state));
    es::barrier();
    return (int) (uint32_t) slm.template load<uint32_t, 1>((uint32_t) lid * 16)[0] == a.groups - 1;
}

// ---------------------------------------------------------------------------------------------------- the logits
/// a router matrix as it is in the GGUF file, [E][D] numbers of type fp16 or fp32
template <int BYTES> struct Rows { static constexpr int B = BYTES; };
using RowsF16 = Rows<2>; using RowsF32 = Rows<4>;
struct Given {};                                                         // no product: the logits are there
constexpr int kRowsPerThread = 4;
/// 64 values of a row as floats
template <int B> XE2_FN es::simd<float, 64> load_row64(const uint8_t* p) {
    if constexpr (B == 4) return ld_cached<float, 64>(p);
    else { es::simd<uint32_t, 32> h = ld_cached<uint32_t, 32>(p); return fp16_to_f32<64>(es::simd<uint16_t, 64>(h.template bit_cast_view<uint16_t>())); }
}
/// 4 rows x T tokens x one of `split` parts of D.  Sums in 16 lanes, then over the lanes, then over the parts: fp32 all the way
template <int B, int T> XE2_FN void router_rows(const RouterArgs& a, int grp, int lid, const Slm& slm) {
    const int S = a.split, unit = grp * (kRouterThreads / S) + lid / S, part = lid % S, nt = (a.M + T - 1) / T, t0 = unit % nt * T, r0 = unit / nt * kRowsPerThread, nb = a.D / 64, c1 = nb * (part + 1) / S; const bool mine = r0 < a.E;
    const uint32_t step = kRowsPerThread * T * 4;
    if (mine) {
        es::simd<float, 16 * kRowsPerThread * T> acc(0.0f); const uint8_t* w = a.w + (size_t) r0 * a.D * B; const float* x = static_cast<const float*>(a.x) + (size_t) t0 * a.D;
        for (int c = nb * part / S; c < c1; ++c) {
            constexpr int AHEAD = 4;
            if (c + AHEAD < c1) {
                urange<kRowsPerThread>([&](auto r) XE2_LAMBDA { fetch_l1<16 * B>(w + ((size_t) r * a.D + (c + AHEAD) * 64) * B); });
                urange<T>([&](auto t) XE2_LAMBDA { if (t0 + t < a.M) fetch_l1<64>(x + (size_t) t * a.D + (c + AHEAD) * 64); });
            }
            es::simd<float, 64 * T> xs(0.0f);
            urange<T>([&](auto t) XE2_LAMBDA { if (t0 + t < a.M) xs.template select<64, 1>(64 * t) = ld_cached<float, 64>(reinterpret_cast<const uint8_t*>(x + (size_t) t * a.D + c * 64)); });
            urange<kRowsPerThread>([&](auto r) XE2_LAMBDA {
                es::simd<float, 64> ws = load_row64<B>(w + ((size_t) r * a.D + c * 64) * B);
                urange<T>([&](auto t) XE2_LAMBDA { urange<4>([&](auto u) XE2_LAMBDA {
                    acc.template select<16, 1>((r * T + t) * 16) = mul_add<16>(es::simd<float, 16>(ws.template select<16, 1>(16 * u)), es::simd<float, 16>(xs.template select<16, 1>(64 * t + 16 * u)), es::simd<float, 16>(acc.template select<16, 1>((r * T + t) * 16)));
                }); });
            });
        }
        es::simd<float, kRowsPerThread * T> sum;                         // [T][4 rows]
        urange<T>([&](auto t) XE2_LAMBDA { urange<kRowsPerThread>([&](auto r) XE2_LAMBDA { sum.template select<1, 1>(t * kRowsPerThread + r) = sum16(es::simd<float, 16>(acc.template select<16, 1>((r * T + t) * 16))); }); });
        slm.template store<float, kRowsPerThread * T>((uint32_t) lid * step, sum);
    }
    es::barrier();
    if (!mine || part) return;
    es::simd<float, kRowsPerThread * T> sum = slm.template load<float, kRowsPerThread * T>((uint32_t) lid * step);
    for (int p = 1; p < S; ++p) sum += slm.template load<float, kRowsPerThread * T>((uint32_t) (lid + p) * step);
    urange<T>([&](auto t) XE2_LAMBDA { if (t0 + t < a.M) sync::put<float, kRowsPerThread>(reinterpret_cast<uint8_t*>(a.logits + (size_t) (t0 + t) * a.E + r0), es::simd<float, kRowsPerThread>(sum.template select<kRowsPerThread, 1>(t * kRowsPerThread))); });
}
/// a quantized router: tiles of 16 rows x 8 G tokens, `split` threads per tile
template <class F, int G> XE2_FN void router_tiles(const RouterArgs& a, int grp, int lid, const Slm& slm) {
    constexpr int T = 8 * G; const int S = a.split, row = lid / S, part = lid % S, panel = grp * a.rows + row; const bool mine = 16 * panel < a.E;
    const uint32_t base = (uint32_t) (row * S * T * 64);
    if (mine) {
        es::simd<float, 16 * T> acc(0.0f);
        gemm2_tile<F, G, kLean<F, G>>(acc, Gemm2Args{a.w, static_cast<const uint8_t*>(a.x), nullptr, a.M, a.E, a.D, S, a.rows, a.table}, panel, 0, part);
        urange<T / 4>([&](auto u) XE2_LAMBDA { slm.template store<float, 64>(base + (uint32_t) (part * T * 64 + u * 256), acc.template select<64, 1>(64 * u)); });
    }
    es::barrier();
    if (!mine) return;
    for (int m = a.M * part / S; m < a.M * (part + 1) / S; ++m) {        // each thread adds up its share of the tokens
        es::simd<float, 16> sum = slm.template load<float, 16>(base + (uint32_t) (m * 64));
        for (int p = 1; p < S; ++p) sum += slm.template load<float, 16>(base + (uint32_t) ((p * T + m) * 64));
        sync::put<float, 16>(reinterpret_cast<uint8_t*>(a.logits + (size_t) m * a.E + panel * 16), sum);
    }
}
/// How the launch is cut.  E x D is small, so D is split as far as that gives every Xe core a group
template <class R> struct RouterCut {                                    // tiles
    static int slm(const RouterArgs& a, int T) { return kRouterThreads * T * 64; }
    static void set(RouterArgs& a, int T) { a.split = std::min(8, (a.D + 255) / 256); while (a.split & (a.split - 1)) --a.split; a.rows = kRouterThreads / a.split; a.groups = (a.E / 16 + a.rows - 1) / a.rows; }
};
template <int B> struct RouterCut<Rows<B>> {
    static int slm(const RouterArgs&, int T) { return kRouterThreads * kRowsPerThread * T * 4; }
    static void set(RouterArgs& a, int T) { a.split = std::min(8, a.D / 64); while (a.split & (a.split - 1)) --a.split; a.rows = kRowsPerThread; a.groups = (a.E / kRowsPerThread * ((a.M + T - 1) / T) * a.split + kRouterThreads - 1) / kRouterThreads; }
};
template <> struct RouterCut<Given> { static int slm(const RouterArgs&, int) { return 0; } static void set(RouterArgs& a, int) { a.groups = 1; } };
template <class R> int router_slm(const RouterArgs& a, int T) { return pad_to(std::max({router_pick_slm(a.M, a.E), RouterCut<R>::slm(a, T), kRouterThreads * 16}), 64); }
/// one thread of the launch: a.groups groups of kRouterThreads threads with router_slm bytes of local memory.  T: tokens per thread, 1 or 8 for rows, 8, 16 or 32 (at least M) for tiles
template <class R, int T> XE2_FN void router_thread(const RouterArgs& a, int grp, int lid, const Slm& slm) {
    if constexpr (!std::is_same_v<R, Given>) {
        if constexpr (std::is_same_v<R, RowsF16> || std::is_same_v<R, RowsF32>) router_rows<R::B, T>(a, grp, lid, slm); else router_tiles<R, T / 8>(a, grp, lid, slm);
        if (!router_last(a, lid, slm)) return;
        es::barrier();                                                   // the local memory gets another use
    }
    router_pick(a, lid, slm);
}
template <class R> constexpr int router_width(int M) { return std::is_same_v<R, RowsF16> || std::is_same_v<R, RowsF32> ? (M == 1 ? 1 : 8) : router_tokens(M); }

}  // namespace strata::xe2
