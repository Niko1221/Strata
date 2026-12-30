// SPDX-License-Identifier: MIT
// xe2_head.hpp - the output layer and the choice of the next token in ONE launch, for 1 to 32 tokens.  The logits never go through memory unless somebody wants them, and the CPU need not
// see them: the launch checks drafted tokens, writes the next token where the next step reads it, and moves the position on.  So a recorded chain can run token after token.
//
//   l[m][v] = sum_k W[v][k] * x[m][k]                       W: packed tiles as in xe2_gemm2.hpp, or GGUF rows for formats that have them; or the logits are given
//   l += bias;  tokens whose bit in `mask` is 0 are out     both optional
//   candidates = the k largest; equal ones: the lower number first
//   choice     = the first candidate, or drawn from them: temperature, top-k, top-p, min-p, one given random number per position
//   check      = the longest run of drafts that are what the choice was; the choice behind it is the next token.  Same text as one token at a time
//
// Who does what.  A work-group has 32 threads, each computes one tile (16 rows) for all tokens and leaves its logits in local memory.  Then thread m looks through the 512 logits of
// token m.  What can still be among the k best goes to device memory; a bound that all groups raise together keeps nearly everything else out.  Each group then adds 1 to a counter, and the
// one that finds that it is the last merges the lists, chooses and checks.  Nobody ever waits for another group, so nothing can lock up.
#pragma once
#include "xe2_gemm2.hpp"
#include "xe2_sync.hpp"

namespace strata::xe2 {

constexpr int kHeadThreads = 32, kHeadRows = 16 * kHeadThreads;          // threads and vocabulary entries of a work-group
constexpr int kHeadTokens = 32, kHeadTop = 64;                           // the most tokens of a launch, the most candidates per token
constexpr float kForbidden = -1e30f;                                     // a logit (with its bias) below this is never chosen
/// how to choose.  In device memory, so that it can change while the recorded launch stays
struct Sampling {
    float temperature;                 // 0: the largest logit; nothing else is read then
    float top_p;                       // smallest set of candidates whose probabilities reach this sum; 1: off
    float min_p;                       // candidates below min_p times the largest probability are out; 0: off
    int32_t top_k;                     // 1 .. HeadArgs::k, or 0 for all HeadArgs::k
    int32_t temperature_last;          // 0: temperature first, then top-k, top-p, min-p.  1: those three look at the probabilities without temperature, which only counts for the draw
    int32_t whole;                     // top-p counts 0: probabilities among the top-k, 1: among the whole vocabulary
    int32_t pad[2];
};
struct HeadResult {                    // 576 bytes
    int32_t token[kHeadTokens];        // the choice after each token of the step; -1 if everything was forbidden
    float logp[kHeadTokens];           // natural logarithm of its probability (softmax over the vocabulary, without temperature), if HeadArgs::logp is set, otherwise 0
    int32_t accepted[kHeadTokens];     // per sequence: how many drafts agree
    int32_t next[kHeadTokens];         // per sequence: the token that follows
    uint32_t serial;                   // launches so far.  Written last
    uint32_t pad[15];
};
struct HeadTop { float logit; int32_t token; };                          // token -1: no more candidates
struct HeadArgs {
    // ---- the output layer
    const uint8_t* w;                  // V x K: packed_bytes<F>(V, K), or GGUF rows for raw formats
    const uint8_t* table;              // codebook of the format, if it has one
    const uint8_t* act;                // act2_bytes(F::A, M, K), the layout of quantize2 and norm3 (Out3::Batch)
    int M, V, K;                       // tokens (1 to 32), vocabulary (any number), width
    // ---- the choice
    int k;                             // candidates per token, 1 to 64.  1 is enough for the largest logit
    const Sampling* how; int how_step; // null: always the largest logit.  how_step 0: one for all tokens, 1: one per token
    const float* u; int nu;            // random numbers in [0, 1), a ring of nu (a power of two).  The token at position p of a text uses u[p % nu], with and without drafts
    const float* bias; int bias_step;  // added to the logits: [V], readable up to a multiple of 16.  Floats from one token's row to the next, 0: one row for all.  Or null
    const uint32_t* mask; int mask_step;                                 // bit v % 32 of word v / 32: may token v be chosen?  Words from one token's row to the next, 0: one row.  Or null
    // ---- the step
    const int32_t* in;                 // [32]: the M input tokens.  Inside a sequence, token m + 1 is the draft for what follows token m.  Null: M sequences of one token each
    const int32_t* starts; int runs;   // several sequences in one step: sequence r is tokens starts[r] .. starts[r + 1] - 1; tokens behind the last one are ignored.  Null: one sequence of M tokens
    int32_t* pos;                      // [runs]: position of the first token of each sequence.  Grows by accepted + 1.  Or null
    int32_t* feed;                     // [runs]: gets the next token; with one sequence that may be `in`.  Or null
    // ---- results
    HeadResult* out;                   // device memory, zero before the first launch
    HeadResult* host; int host_slots;  // a ring in host memory (a power of two): launch n writes host[n % host_slots], its serial n + 1 comes last.  Or null
    HeadTop* top;                      // [M][k], the candidates, largest first.  Or null
    float* logits;                     // [M][V], the logits without bias and mask.  Or null.  With GivenLogits: the input
    int logp;                          // 1: compute HeadResult::logp
    uint8_t* work;                     // head_work_bytes(M, V, k), its first kHeadState bytes zero before the first launch.  Every launch leaves them zero
};
struct GivenLogits { static constexpr Act A = Act::Q8_0; };              // no product: a.logits is the input

// ---------------------------------------------------------------------------------------------------- sizes (plain C++)
constexpr int kHeadBest = 32;
constexpr size_t kHeadState = 256;                                       // counter, then one bound per token
constexpr int head_groups(int V) { return (V + kHeadRows - 1) / kHeadRows; }
constexpr int head_slots(int V) { return pad_to(head_groups(V), 64); }
constexpr int head_rest(int k) { return pad_to(k - 1, 8); }              // candidates of a group behind its best one
constexpr size_t head_best_at(int V, int m) { return kHeadState + (size_t) m * head_slots(V) * kHeadBest; }                     // per group: best logit, its token, two sums of probabilities, second best logit
constexpr size_t head_rest_at(int M, int V, int k, int m, int g) { return head_best_at(V, M) + ((size_t) m * head_groups(V) + g) * head_rest(k) * sizeof(HeadTop); }
constexpr size_t head_work_bytes(int M, int V, int k) { return head_rest_at(M, V, k, M, 0); }
constexpr int head_tokens(int M) { return M <= 8 ? 8 : M <= 16 ? 16 : 32; }                                                     // per thread
constexpr int head_slm(int T) { return T * kHeadRows * 4; }              // [token][512 logits].  The end of the launch uses the first kilobyte again

// ---------------------------------------------------------------------------------------------------- device, or host model
constexpr float kHeadNone = -2e30f, kHeadLog2e = 1.44269504f, kHeadLn2 = 0.693147182f;
using HeadList = es::simd<float, kHeadTop>; using HeadNames = es::simd<uint32_t, kHeadTop>;      // sorted; free places hold kHeadNone
#if defined(STRATA_XE2_HOST_MODEL)
template <class T, int N> XE2_FN es::simd<T, N> head_slm_ld(uint32_t at) { return es::slm_block_load<T, N>(at); }
template <class T, int N> XE2_FN void head_slm_st(uint32_t at, es::simd<T, N> v) { es::slm_block_store<T, N>(at, v); }
XE2_FN void head_umax(uint32_t* p, uint32_t v) { es::check_access(p, 4, 4, 4); std::atomic_ref<uint32_t> r(*p); uint32_t o = r.load(); while (o < v && !r.compare_exchange_weak(o, v)) {} }
template <class T, int N> XE2_FN T head_lane(es::simd<T, N>& v, int i) { if (i < 0 || i >= N) es::die("lane out of range", nullptr, (size_t) i); return v.v[i]; }
template <class T, int N> XE2_FN void head_set_lane(es::simd<T, N>& v, int i, T x) { if (i < 0 || i >= N) es::die("lane out of range", nullptr, (size_t) i); v.v[i] = x; }
XE2_FN uint32_t head_at_least(es::simd<float, 32> v, float x) { uint32_t m = 0; for (int i = 0; i < 32; ++i) m |= (uint32_t) (v.v[i] >= x) << i; return m; }
XE2_FN int head_lowest_bit(uint32_t v) { return __builtin_ctz(v); }
template <int N> XE2_FN int head_first_of(es::simd<float, N>& v, float x) { for (int i = 0; i < N; ++i) if (v.v[i] == x) return i; return 0; }
template <int N> XE2_FN es::simd<int, N> head_count_up() { es::simd<int, N> r; for (int i = 0; i < N; ++i) r.v[i] = i; return r; }
XE2_FN float head_log2_of(float x) { return std::log2(x); }
XE2_FN void head_insert(HeadList& v, HeadNames& id, float x, uint32_t i) {
    int at = 0; while (at < kHeadTop && !(v.v[at] < x || (v.v[at] == x && id.v[at] > i))) ++at;
    if (at == kHeadTop) return;
    for (int j = kHeadTop - 1; j > at; --j) { v.v[j] = v.v[j - 1]; id.v[j] = id.v[j - 1]; }
    v.v[at] = x; id.v[at] = i;
}
/// lanes whose bit is 0 become kHeadNone
XE2_FN void head_forbid(es::simd<float, 16>& v, uint32_t bits) { for (int i = 0; i < 16; ++i) if (!(bits >> i & 1u)) v.v[i] = kHeadNone; }
template <class T, int N> XE2_FN void head_put_host(uint8_t* p, es::simd<T, N> v) { st<T, N>(p, v); }
XE2_FN void head_fence_host() { std::atomic_thread_fence(std::memory_order_seq_cst); }
#else
template <class T, int N> XE2_FN es::simd<T, N> head_slm_ld(uint32_t at) { return es::slm_block_load<T, N>(at, sx::properties{es::alignment<16>}); }
template <class T, int N> XE2_FN void head_slm_st(uint32_t at, es::simd<T, N> v) { es::slm_block_store<T, N>(at, v, sx::properties{es::alignment<16>}); }
XE2_FN void head_umax(uint32_t* p, uint32_t v) {
    constexpr sx::properties h{es::cache_hint_L1<es::cache_hint::uncached>, es::cache_hint_L2<es::cache_hint::write_back>};
    es::atomic_update<es::atomic_op::umax, uint32_t, 1>(p, es::simd<uint32_t, 1>(0u), es::simd<uint32_t, 1>(v), h);
}
template <class T, int N> XE2_FN T head_lane(es::simd<T, N>& v, int i) { return v[i]; }
template <class T, int N> XE2_FN void head_set_lane(es::simd<T, N>& v, int i, T x) { v.template select<1, 1>(i) = x; }
XE2_FN uint32_t head_at_least(es::simd<float, 32> v, float x) { return es::pack_mask(v >= x); }
XE2_FN int head_lowest_bit(uint32_t v) { return (int) es::fbl(v); }
/// the first lane that holds x; 0 if none does, which only happens if there was something that is not a number
template <int N> XE2_FN int head_first_of(es::simd<float, N>& v, float x) {
    es::simd<uint32_t, N / 32> m; urange<N / 32>([&](auto i) XE2_LAMBDA { m.template select<1, 1>(i) = es::pack_mask(es::simd<float, 32>(v.template select<32, 1>(32 * i)) == x); });
    es::simd<uint32_t, N / 32> at = es::fbl(m) + es::simd<uint32_t, N / 32>(0u, 32u); at.merge(es::simd<uint32_t, N / 32>(0x7FFFFFFFu), m == 0u);
    const uint32_t r = es::hmin<uint32_t>(at); return r == 0x7FFFFFFFu ? 0 : (int) r;
}
template <int N> XE2_FN es::simd<int, N> head_count_up() { return es::simd<int, N>(0, 1); }
XE2_FN float head_log2_of(float x) { return es::log2(es::simd<float, 1>(x))[0]; }
/// token i with logit x into its place.  Whatever falls out at the end is lost
XE2_FN void head_insert(HeadList& v, HeadNames& id, float x, uint32_t i) {
    es::simd_mask<kHeadTop> after = (v < x) | ((v == x) & (id > i));
    const uint32_t lo = es::pack_mask(es::simd_mask<32>(after.template select<32, 1>(0))), hi = es::pack_mask(es::simd_mask<32>(after.template select<32, 1>(32)));
    if ((lo | hi) == 0u) return;
    const int at = lo ? (int) es::fbl(lo) : 32 + (int) es::fbl(hi);
    es::simd<float, kHeadTop + 16> ev(0.0f); ev.template select<kHeadTop, 1>(16) = v; es::simd<uint32_t, kHeadTop + 16> ei(0u); ei.template select<kHeadTop, 1>(16) = id;                 // lane j of these minus 15: lane j - 1
    v.merge(es::simd<float, kHeadTop>(ev.template select<kHeadTop, 1>(15)), after); id.merge(es::simd<uint32_t, kHeadTop>(ei.template select<kHeadTop, 1>(15)), after);
    v.template select<1, 1>(at) = x; id.template select<1, 1>(at) = i;
}
XE2_FN void head_forbid(es::simd<float, 16>& v, uint32_t bits) { es::simd<uint32_t, 16> b = (es::simd<uint32_t, 16>(bits) >> es::simd<uint32_t, 16>(0u, 1u)) & 1u; v.merge(es::simd<float, 16>(kHeadNone), b == 0u); }
/// for the CPU: past the caches of the GPU
template <class T, int N> XE2_FN void head_put_host(uint8_t* p, es::simd<T, N> v) {
    constexpr sx::properties h{es::cache_hint_L1<es::cache_hint::uncached>, es::cache_hint_L2<es::cache_hint::uncached>, es::alignment<4>}; es::block_store<T, N>(reinterpret_cast<T*>(p), v, h);
}
XE2_FN void head_fence_host() { es::fence<es::memory_kind::global, es::fence_flush_op::none, es::fence_scope::system>(); }
#endif
/// floats as unsigned numbers in the same order.  0 is below all of them: a bound that nobody has raised yet
XE2_FN uint32_t head_to_key(float x) { es::simd<float, 1> f(x); es::simd<uint32_t, 1> b = f.template bit_cast_view<uint32_t>(); const uint32_t u = b[0]; return (u >> 31) ? ~u : u | 0x80000000u; }
XE2_FN float head_from_key(uint32_t k) { if (k == 0u) return kForbidden; es::simd<uint32_t, 1> b((k >> 31) ? k & 0x7FFFFFFFu : ~k); es::simd<float, 1> f = b.template bit_cast_view<float>(); const float x = f[0]; return x > kForbidden ? x : kForbidden; }
/// the sum of 16 lanes in pairs
XE2_FN float head_sum16(es::simd<float, 16> v) {
    es::simd<float, 8> a = es::simd<float, 8>(v.template select<8, 1>(0)) + es::simd<float, 8>(v.template select<8, 1>(8)); es::simd<float, 4> b = es::simd<float, 4>(a.template select<4, 1>(0)) + es::simd<float, 4>(a.template select<4, 1>(4));
    es::simd<float, 2> c = es::simd<float, 2>(b.template select<2, 1>(0)) + es::simd<float, 2>(b.template select<2, 1>(2)); return (float) c[0] + (float) c[1];
}
/// sum of 2^((v - top) * c)
template <int N> XE2_FN float head_sum_exp(es::simd<float, N>& v, float top, float c) {
    es::simd<float, 16> s(0.0f); urange<N / 16>([&](auto i) XE2_LAMBDA { s += es::exp2(es::simd<float, 16>((es::simd<float, 16>(v.template select<16, 1>(16 * i)) - top) * c)); }); return head_sum16(s);
}
/// all of 32 logits that can still be among the k best.  bound: no smaller one matters; rises with the list
XE2_FN void head_take(HeadList& v, HeadNames& id, es::simd<float, 32> x, uint32_t first, int k, float& bound) {
    for (uint32_t hit = head_at_least(x, bound); hit; hit &= hit - 1u) {
        const int j = head_lowest_bit(hit); const float l = head_lane<float, 32>(x, j);
        if (l >= bound) { head_insert(v, id, l, first + (uint32_t) j); const float last = head_lane<float, kHeadTop>(v, k - 1); if (last > bound) bound = last; }
    }
}

// ---------------------------------------------------------------------------------------------------- one group: 512 logits of token m
struct HeadSums { bool plain, warm; float cwarm; };                      // which sums over the vocabulary are needed: without temperature, and with it
XE2_FN HeadSums head_sums(const HeadArgs& a, const Sampling& s) {
    const bool whole = a.how && s.temperature > 0.0f && s.whole;
    HeadSums r{a.logp != 0 || (whole && s.temperature_last), whole && !s.temperature_last, kHeadLog2e}; if (r.warm) r.cwarm = kHeadLog2e * (float) es::inv(es::simd<float, 1>(s.temperature))[0]; return r;
}
XE2_FN Sampling head_how(const HeadArgs& a, int m) {
    Sampling s{0.0f, 1.0f, 0.0f, 0, 0, 0, {0, 0}};
    if (a.how) { es::simd<uint32_t, 8> d = ld_cached<uint32_t, 8>(reinterpret_cast<const uint8_t*>(a.how + (size_t) m * a.how_step)); es::simd<float, 8> f = d.template bit_cast_view<float>(); s.temperature = f[0]; s.top_p = f[1]; s.min_p = f[2]; s.top_k = (int32_t) (uint32_t) d[3]; s.temperature_last = (int32_t) (uint32_t) d[4]; s.whole = (int32_t) (uint32_t) d[5]; }
    return s;
}
XE2_FN void head_pick(const HeadArgs& a, int g, int m) {
    es::simd<float, kHeadRows> x; urange<kHeadRows / 64>([&](auto i) XE2_LAMBDA { x.template select<64, 1>(64 * i) = head_slm_ld<float, 64>((uint32_t) (m * kHeadRows * 4 + 256 * i)); });
    const float best = es::hmax<float>(x); const int at = head_first_of<kHeadRows>(x, best); const uint32_t base = (uint32_t) g * kHeadRows; const HeadSums need = head_sums(a, head_how(a, m));
    es::simd<float, 8> b(0.0f); b.template select<1, 1>(0) = best; b.template bit_cast_view<uint32_t>().template select<1, 1>(1) = base + (uint32_t) at;
    if (need.plain) b.template select<1, 1>(2) = head_sum_exp<kHeadRows>(x, best, kHeadLog2e);
    if (need.warm) b.template select<1, 1>(3) = head_sum_exp<kHeadRows>(x, best, need.cwarm);
    uint8_t* mine = a.work + head_best_at(a.V, m) + (size_t) g * kHeadBest;
    if (a.k == 1) { sync::put<float, 8>(mine, b); return; }
    uint32_t* shared = reinterpret_cast<uint32_t*>(a.work + 64) + m; float bound = head_from_key(sync::ld<uint32_t, 1>(reinterpret_cast<const uint8_t*>(shared))[0]); const float before = bound;
    if (!(best >= bound)) { sync::put<float, 8>(mine, b); return; }      // nothing here can matter, and whoever merges sees that from `best`
    HeadList v(kHeadNone); HeadNames id(0xFFFFFFFFu);
    urange<kHeadRows / 32>([&](auto i) XE2_LAMBDA { head_take(v, id, es::simd<float, 32>(x.template select<32, 1>(32 * i)), base + 32 * i, a.k, bound); });
    b.template select<1, 1>(4) = es::simd<float, 1>(v.template select<1, 1>(1)); sync::put<float, 8>(mine, b);
    if (bound > before) head_umax(shared, head_to_key(bound));                     // k candidates of this group are at least that large
    uint8_t* p = a.work + head_rest_at(a.M, a.V, a.k, m, g); es::simd<float, kHeadTop + 16> ev(kHeadNone); ev.template select<kHeadTop, 1>(0) = v; es::simd<uint32_t, kHeadTop + 16> ei(0u); ei.template select<kHeadTop, 1>(0) = id;
    for (int i = 0; i < head_rest(a.k); i += 8) {                        // up to the first one that does not count
        es::simd<float, 8> fv = ev.template select<8, 1>(1 + i); es::simd<uint32_t, 8> fi = ei.template select<8, 1>(1 + i); es::simd<uint32_t, 16> o; o.template select<8, 2>(0) = es::simd<uint32_t, 8>(fv.template bit_cast_view<uint32_t>()); o.template select<8, 2>(1) = fi;
        sync::put<uint32_t, 16>(p + i * sizeof(HeadTop), o);
        if ((float) fv[7] < bound) return;
    }
}

// ---------------------------------------------------------------------------------------------------- the last group: merge, choose, check
/// which of the sorted candidates.  whole: sum of the probabilities of the whole vocabulary relative to the largest one, if the rule asks for it
XE2_FN int head_draw(const Sampling& s, HeadList& v, int k, float u, float whole) {
    if (!(s.temperature > 0.0f)) return 0;
    const int n = s.top_k > 0 && s.top_k < k ? s.top_k : k; const float first = v[0], warm = kHeadLog2e * (float) es::inv(es::simd<float, 1>(s.temperature))[0];
    auto weights = [&](float c) XE2_LAMBDA { HeadList p = es::exp2(HeadList((v - first) * c)); es::simd<int, kHeadTop> at = head_count_up<kHeadTop>(); p.merge(HeadList(0.0f), v < kForbidden); p.merge(HeadList(0.0f), at > n - 1); return p; };
    HeadList p = weights(s.temperature_last ? kHeadLog2e : warm); float all = whole, cum = 0.0f; int keep = 0;
    if (!s.whole) { es::simd<float, 16> t(0.0f); urange<kHeadTop / 16>([&](auto i) XE2_LAMBDA { t += es::simd<float, 16>(p.template select<16, 1>(16 * i)); }); all = head_sum16(t); }
    const float limit = s.top_p < 1.0f ? s.top_p * all : 3e38f;
    for (; keep < n; ++keep) { const float x = head_lane<float, kHeadTop>(p, keep); if (keep > 0 && (x < s.min_p || x <= 0.0f || cum >= limit)) break; cum += x; }
    if (s.temperature_last) { p = weights(warm); cum = 0.0f; for (int i = 0; i < keep; ++i) cum += head_lane<float, kHeadTop>(p, i); }
    const float r = u * cum; float t = 0.0f;
    for (int i = 0; i < keep; ++i) { t += head_lane<float, kHeadTop>(p, i); if (t > r) return i; }
    return keep - 1;
}
/// the random number of token m
XE2_FN float head_random(const HeadArgs& a, int m) {
    int r = m, first = m;                                                // sequence of this token, and its first token
    if (a.in) { r = 0; first = 0; if (a.starts) for (int i = 0; i < a.runs; ++i) { const int s = ld_cached<int32_t, 1>(reinterpret_cast<const uint8_t*>(a.starts + i))[0]; if (s <= m) { r = i; first = s; } } }
    uint32_t p = (uint32_t) m; if (a.pos) p = (uint32_t) (int32_t) sync::ld<int32_t, 1>(reinterpret_cast<const uint8_t*>(a.pos + r))[0] + (uint32_t) (m - first);
    return ld_cached<float, 1>(reinterpret_cast<const uint8_t*>(a.u + (p & (uint32_t) (a.nu - 1))))[0];
}
/// token m: its choice and the logarithm of the probability go to local memory
XE2_FN void head_choose(const HeadArgs& a, int m) {
    const Sampling s = head_how(a, m); const HeadSums need = head_sums(a, s); const int groups = head_groups(a.V);
    float bound = a.k > 1 ? head_from_key(sync::ld<uint32_t, 1>(a.work + 64 + m * 4)[0]) : kForbidden, ref = kHeadNone, plain = 0.0f, warm = 0.0f; HeadList v(kHeadNone); HeadNames id(0xFFFFFFFFu);
    for (int g0 = 0; g0 < groups; g0 += 64) {
        es::simd<uint32_t, 512> h; urange<8>([&](auto i) XE2_LAMBDA { h.template select<64, 1>(64 * i) = sync::ld<uint32_t, 64>(a.work + head_best_at(a.V, m) + (size_t) g0 * kHeadBest + 256 * i); });
        es::simd<float, 64> b = h.template bit_cast_view<float>().template select<64, 8>(0); { es::simd<int, 64> at = head_count_up<64>(); b.merge(es::simd<float, 64>(kHeadNone), at > groups - g0 - 1); }
        es::simd<float, 64> two = h.template bit_cast_view<float>().template select<64, 8>(4); const float top = es::hmax<float>(b), now = top > ref ? top : ref;
        auto add = [&](float& sum, auto field, float c) XE2_LAMBDA {     // the groups' sums are relative to their own best logits
            es::simd<float, 64> t = h.template bit_cast_view<float>().template select<64, 8>(field), f = es::exp2(es::simd<float, 64>((b - now) * c)); t = t * f; es::simd<float, 16> q(0.0f); urange<4>([&](auto i) XE2_LAMBDA { q += es::simd<float, 16>(t.template select<16, 1>(16 * i)); });
            sum = sum * (float) es::exp2(es::simd<float, 1>((ref - now) * c))[0] + head_sum16(q);
        };
        if (need.plain) add(plain, std::integral_constant<int, 2>{}, kHeadLog2e);
        if (need.warm) add(warm, std::integral_constant<int, 3>{}, need.cwarm);
        if (a.k == 1) { if (top > ref && top >= kForbidden) { const int j = head_first_of<64>(b, top); v.template select<1, 1>(0) = top; id.template select<1, 1>(0) = head_lane<uint32_t, 512>(h, 8 * j + 1); } }
        else urange<2>([&](auto half) XE2_LAMBDA {
            for (uint32_t hit = head_at_least(es::simd<float, 32>(b.template select<32, 1>(32 * half)), bound); hit; hit &= hit - 1u) {
                const int j = 32 * half + head_lowest_bit(hit); const float best = head_lane<float, 64>(b, j);
                if (!(best >= bound)) continue;
                head_insert(v, id, best, head_lane<uint32_t, 512>(h, 8 * j + 1)); float last = head_lane<float, kHeadTop>(v, a.k - 1); if (last > bound) bound = last;
                const uint8_t* p = a.work + head_rest_at(a.M, a.V, a.k, m, g0 + j); bool more = head_lane<float, 64>(two, j) >= bound;
                for (int i = 0; more && i < head_rest(a.k); i += 8) {
                    es::simd<uint32_t, 16> e = sync::ld<uint32_t, 16>(p + i * sizeof(HeadTop)); es::simd<float, 16> ef = e.template bit_cast_view<float>();
                    for (int c = 0; more && c < 8; ++c) {
                        const float l = ef[2 * c]; more = l >= bound;
                        if (more) { head_insert(v, id, l, (uint32_t) e[2 * c + 1]); last = head_lane<float, kHeadTop>(v, a.k - 1); if (last > bound) bound = last; }
                    }
                }
            }
        });
        ref = now;
    }
    int at = 0; if (a.how && s.temperature > 0.0f) at = head_draw(s, v, a.k, head_random(a, m), s.temperature_last ? plain : warm);
    const float l = head_lane<float, kHeadTop>(v, at); es::simd<float, 4> r(0.0f); r.template bit_cast_view<uint32_t>().template select<1, 1>(0) = l >= kForbidden ? head_lane<uint32_t, kHeadTop>(id, at) : 0xFFFFFFFFu;
    if (a.logp && l >= kForbidden) r.template select<1, 1>(1) = (l - ref) - head_log2_of(plain) * kHeadLn2;
    head_slm_st<float, 4>((uint32_t) m * 16, r);
    if (a.top) for (int i = 0; i < a.k; ++i) {
        const float x = head_lane<float, kHeadTop>(v, i); es::simd<uint32_t, 2> o; es::simd<float, 1> fx(x); o.template select<1, 1>(0) = fx.template bit_cast_view<uint32_t>(); o.template select<1, 1>(1) = x >= kForbidden ? head_lane<uint32_t, kHeadTop>(id, i) : 0xFFFFFFFFu;
        st<uint32_t, 2>(reinterpret_cast<uint8_t*>(a.top + (size_t) m * a.k + i), o);
    }
}
/// one thread: the drafts, the results, and everything back to zero
XE2_FN void head_finish(const HeadArgs& a) {
    es::simd<uint32_t, 4 * kHeadTokens> c; urange<2>([&](auto i) XE2_LAMBDA { c.template select<64, 1>(64 * i) = head_slm_ld<uint32_t, 64>(256 * i); });
    es::simd<int32_t, kHeadTokens> tok = es::simd<uint32_t, kHeadTokens>(c.template select<kHeadTokens, 4>(0)), given(0), accepted(0), next(-1); es::simd<float, kHeadTokens> logp = c.template bit_cast_view<float>().template select<kHeadTokens, 4>(1);
    { es::simd<int, kHeadTokens> at = head_count_up<kHeadTokens>(); tok.merge(es::simd<int32_t, kHeadTokens>(-1), at > a.M - 1); logp.merge(es::simd<float, kHeadTokens>(0.0f), at > a.M - 1); }
    if (a.in) given = sync::ld<int32_t, kHeadTokens>(reinterpret_cast<const uint8_t*>(a.in));
    const int runs = !a.in ? a.M : a.starts ? a.runs : 1;
    for (int r = 0; r < runs; ++r) {
        int first = r, n = 1;
        if (a.in) { first = 0; n = a.M; if (a.starts) { es::simd<int32_t, 2> s = ld_cached<int32_t, 2>(reinterpret_cast<const uint8_t*>(a.starts + r)); first = s[0]; n = (int) s[1] - first; } }
        if (n < 1) continue;                                             // a sequence that has no token in this step
        int ok = 0; while (ok + 1 < n && head_lane<int32_t, kHeadTokens>(tok, first + ok) == head_lane<int32_t, kHeadTokens>(given, first + ok + 1)) ++ok;
        const int32_t follow = head_lane<int32_t, kHeadTokens>(tok, first + ok); head_set_lane<int32_t, kHeadTokens>(accepted, r, ok); head_set_lane<int32_t, kHeadTokens>(next, r, follow);
        if (a.pos) { uint8_t* p = reinterpret_cast<uint8_t*>(a.pos + r); sync::put<int32_t, 1>(p, es::simd<int32_t, 1>(sync::ld<int32_t, 1>(p) + (ok + 1))); }
        if (a.feed) sync::put<int32_t, 1>(reinterpret_cast<uint8_t*>(a.feed + r), es::simd<int32_t, 1>(follow));
    }
    uint8_t* o = reinterpret_cast<uint8_t*>(a.out); const uint32_t serial = sync::ld<uint32_t, 1>(reinterpret_cast<const uint8_t*>(&a.out->serial))[0] + 1u;
    sync::put<int32_t, 32>(o, tok); sync::put<float, 32>(o + 128, logp); sync::put<int32_t, 32>(o + 256, accepted); sync::put<int32_t, 32>(o + 384, next); sync::put<uint32_t, 1>(o + 512, es::simd<uint32_t, 1>(serial));
    if (a.host) {
        uint8_t* h = reinterpret_cast<uint8_t*>(a.host + ((serial - 1u) & (uint32_t) (a.host_slots - 1)));
        head_put_host<int32_t, 32>(h, tok); head_put_host<float, 32>(h + 128, logp); head_put_host<int32_t, 32>(h + 256, accepted); head_put_host<int32_t, 32>(h + 384, next); head_fence_host(); head_put_host<uint32_t, 1>(h + 512, es::simd<uint32_t, 1>(serial));
    }
    urange<3>([&](auto i) XE2_LAMBDA { sync::put<uint32_t, 16>(a.work + 64 * i, es::simd<uint32_t, 16>(0u)); }); sync::fence_out();
}

// ---------------------------------------------------------------------------------------------------- one thread of the launch
/// 16 logits of all tokens: out to whoever wants them, then bias, mask and the end of the vocabulary, then to local memory
template <int T> XE2_FN void head_leave(const HeadArgs& a, int r0, int lid, es::simd<float, 16 * T>& acc, bool given) {
    urange<T>([&](auto m) XE2_LAMBDA {
        if (m < a.M) {
            es::simd<float, 16> x = acc.template select<16, 1>(16 * m);
            if (a.logits && !given) store_rows<16>(a.logits + (size_t) m * a.V, x, r0, a.V);
            if (a.bias && r0 < a.V) x += ld_cached<float, 16>(reinterpret_cast<const uint8_t*>(a.bias + (size_t) m * a.bias_step + r0));
            if (a.mask && r0 < a.V) head_forbid(x, (uint32_t) ld_cached<uint32_t, 1>(reinterpret_cast<const uint8_t*>(a.mask + (size_t) m * a.mask_step + r0 / 32))[0] >> (r0 % 32));
            if (r0 + 16 > a.V) { es::simd<int, 16> at = head_count_up<16>(); x.merge(es::simd<float, 16>(kHeadNone), at > a.V - r0 - 1); }
            head_slm_st<float, 16>((uint32_t) (m * kHeadRows * 4 + lid * 64), x);
        }
    });
}
/// 16 logits of every token, from the matrix
template <class F, int T> XE2_FN void head_product(es::simd<float, 16 * T>& acc, const Gemm2Args& t, int panel) {
    if (16 * panel < t.N) { acc = 0.0f; gemm2_tile<F, T / 8>(acc, t, panel, 0, 0); } else acc = kHeadNone;         // else: the last group, threads without a tile
}
/// everything behind the product
template <class F, int T> XE2_FN void head_after(const HeadArgs& a, int g, int lid, es::simd<float, 16 * T>& acc) {
    const int r0 = (g * kHeadThreads + lid) * 16;
    if constexpr (std::is_same_v<F, GivenLogits>) {
        acc = kHeadNone;
        if (r0 < a.V) urange<T>([&](auto m) XE2_LAMBDA {
            es::simd<float, 16> x(kHeadNone); const float* l = a.logits + (size_t) m * a.V + r0;
            if (m < a.M) { if (r0 + 16 <= a.V) x = ld_cached<float, 16>(reinterpret_cast<const uint8_t*>(l)); else for (int i = 0; i < a.V - r0; ++i) x.template select<1, 1>(i) = ld_cached<float, 1>(reinterpret_cast<const uint8_t*>(l + i)); }
            acc.template select<16, 1>(16 * m) = x;
        });
    }
    head_leave<T>(a, r0, lid, acc, std::is_same_v<F, GivenLogits>);
    es::barrier();
    uint32_t* counter = reinterpret_cast<uint32_t*>(a.work); const int groups = head_groups(a.V);
    if (a.M == 1) {                                                      // one token: thread 0 does the rest, the others are free for the next group
        if (lid) return;
        head_pick(a, g, 0); sync::fence_out();
        if ((int) sync::add1(counter) == groups - 1) { head_choose(a, 0); head_finish(a); }
        return;
    }
    if (lid < a.M) { head_pick(a, g, lid); sync::fence_out(); }
    es::barrier();
    if (lid == 0) { const uint32_t n = sync::add1(counter); es::simd<uint32_t, 4> all(n); urange<kHeadThreads>([&](auto i) XE2_LAMBDA { head_slm_st<uint32_t, 4>(i * 16, all); }); }
    es::barrier();
    if ((int) (uint32_t) head_slm_ld<uint32_t, 4>((uint32_t) lid * 16)[0] != groups - 1) return;
    if (lid < a.M) head_choose(a, lid);
    es::barrier();
    if (lid == 0) head_finish(a);
}
/// launch head_groups(V) groups of kHeadThreads threads with head_slm(T) bytes of local memory
template <class F, int T> XE2_FN void head_thread(const HeadArgs& a, int g, int lid) {
    es::simd<float, 16 * T> acc; if constexpr (!std::is_same_v<F, GivenLogits>) head_product<F, T>(acc, Gemm2Args{a.w, a.act, nullptr, a.M, a.V, a.K, 1, kHeadThreads, a.table}, g * kHeadThreads + lid);
    head_after<F, T>(a, g, lid, acc);
}
/// the same with the arguments in memory.  The product needs nearly all registers, so the other arguments are loaded behind it
template <class F, int T> XE2_FN void head_thread_at(const HeadArgs* p, int g, int lid) {
    es::simd<float, 16 * T> acc; if constexpr (!std::is_same_v<F, GivenLogits>) head_product<F, T>(acc, Gemm2Args{p->w, p->act, nullptr, p->M, p->V, p->K, 1, kHeadThreads, p->table}, g * kHeadThreads + lid);
    const HeadArgs a = *p; head_after<F, T>(a, g, lid, acc);
}

}  // namespace strata::xe2
