// SPDX-License-Identifier: MIT
// xe2_gdn.hpp - Gated DeltaNet and Gated DeltaProduct layers on Xe2: everything between the fused q, k, v projection and the output projection.
//
//   [q | k | v](t) = silu(conv1d(x))(t)                      causal, depthwise, 4 taps
//   k <- k_scale k / |k|,  q <- q_scale q / |q|              |.| = sqrt(sum of squares + eps)
//   alpha = exp(max(-gain softplus(a + bias), -20)),  beta = beta_scale sigmoid(b)
//   S <- alpha S;   d = beta (v - S'k);   S <- S + k d'      S: [128 key dimensions][Dv columns] per value head.  Gated DeltaProduct: 2 to 4 pairs (k, v) per token, one after the other, alpha before the first
//   y = S'q / rms(S'q) * weight * silu(z)                    one RMS per head
//
// Decode and verify, 1 to 16 tokens in ONE launch (gdn_step_thread): plain fp32 recurrence.  The bits of the result do not depend on how the tokens are cut into launches.
//   S is read once per launch and written back only every few tokens: until then the pairs (k, d) of the last tokens are kept in a ring and applied again after loading.  That halves the memory
//   traffic, and it makes the state reversible: to drop rejected draft tokens the caller sets the position back, nothing is copied.
// Prefill (gdn_prep_thread, gdn_scan_thread, gdn_finish_thread): 16 pairs at a time in compact WY form.  With K, V, W: 16 x (128 | Dv | Dv)
//   W + T W = V - diag(gamma) K S0        T: strictly lower triangular, from K K' and the decays: 16 steps of forward substitution
//   out = diag(gamma) Q S0 + F W          S16 = gamma16 S0 + K' diag W
//   The products with S and K run on the matrix engine: bf16 inputs, fp32 sums.  Every operand is cut into two bf16 numbers (together 16 bits), of the four products the smallest is left out.
//   S stays fp32, in local memory for the whole batch: a thread is 8 columns of a head and never waits for another one.  The update of one chunk and the products of the next one are fused: each
//   sixteenth of the key dimensions is loaded once, updated, stored and multiplied.
#pragma once
#include "xe2_norm3.hpp"
#include "xe2_sync.hpp"

namespace strata::xe2 {

constexpr int kGdnKey = 128, kGdnCols = 8, kGdnRing = 32, kGdnMaxStep = 16;              // key dimensions; columns per thread; tokens a ring holds (a power of two, at least twice kGdnMaxStep); tokens per decode launch
constexpr int kGdnTile = 24576, kGdnTab = 2560;                                          // bytes per chunk: of a key head's operands, of a value head's coefficients

/// where things are in a row of the fused projection.  Channel i of ...   q of key head h: q_at + h * q_head + i     k, v of pair s: .._at + h * .._head + s * .._sub + i
struct GdnShape { int C, Hk, Hv, Dv, nh; int q_at, q_head, k_at, k_head, k_sub, v_at, v_head, v_sub; };       // C channels; Hv a multiple of Hk; Dv 64, 128 or 256; nh pairs per token
constexpr GdnShape gdn_fused(int Hk, int Hv, int Dv, int nh = 1) {                       // [q heads | k heads | v heads], the pairs of a head next to each other
    const int q = Hk * kGdnKey, k = q * nh, v = Hv * Dv * nh; return {q + k + v, Hk, Hv, Dv, nh, 0, kGdnKey, q, kGdnKey * nh, kGdnKey, q + k, Dv * nh, Dv};
}
struct GdnArgs {
    GdnShape s; int M;
    const float* x; int x_tok;         // the fused projection, x_tok floats from one token to the next one.  Not changed.  Aligned to 64 bytes, C and x_tok multiples of 16
    const float* w;                    // [4][C] taps of the convolution, the oldest token's first, aligned to 64 bytes.  Null: no convolution
    bool silu, unit;                   // silu after the convolution; q and k are divided by their length
    float eps_unit, q_scale, k_scale;
    const float* a; int a_tok, a_head; // a of value head h: a[m * a_tok + h * a_head].  Null: alpha = 1
    const float *gain, *bias;          // [Hv]: exp(A_log) and the bias of a
    const float* b; int b_tok, b_head, b_sub; float beta_scale;
    const float* z; int z_tok;         // gate, [Hv * Dv] per token.  Null: no gate
    bool gate_sigmoid = false;         // false: silu(z) (default); true: sigmoid(z) (Qwen4 GDN)
    bool key_mod = false;              // false: kh = h / (Hv/Hk) (GQA); true: kh = h % Hk (Qwen4 GDN)
    const float* weight; int weight_head; float eps_norm;                // [Dv] of the output norm, weight_head floats from one head's to the next one's (0: one for all).  Null: 1
    float* out;                        // [M][Hv * Dv], the result as floats.  With quantized output: work space, needed as well
    uint8_t* act;                      // the result quantized, out3_bytes(..., Hv * Dv).  Used by the launches with quantized output
    uint8_t* state;                    // gdn_state_bytes(s), zeros at the start of a sequence
    uint8_t* work; size_t work_bytes;  // prefill only, aligned to 64 bytes.  gdn_work_bytes(s, M) or less: then the tokens go in several passes.  Its contents do not matter; all layers can share it
    int pos = 0, base = 0, act0 = 0; bool fold = false, commit = false;  // set by the launchers: tokens so far; tokens that are in S; place of the first token in act; write S back before, after the new tokens
    int ratio = 0, per = 0, chunks = 0, local = 0; float r_ratio = 0, r_hk = 0, r_nh = 0, r_parts = 0, r_dv = 0, r_items = 0;                  // set by gdn_ready.  Divisions by numbers known only at run time are calls on Xe2, and calls cost registers
};
/// where a sequence stands in one layer, kept by the engine.  Tokens base .. pos - 1 are not in S yet, only in the rings.  Rejected draft tokens: pos back to any value from base on
struct GdnCursor { int pos = 0, base = 0; };
/// true: the next launch, of M tokens, writes S back first.  keep: from how many waiting tokens on, 1 to 16.
/// Never more than 16 wait: a launch reads their ring slots in one work-group while another one fills those of its up to 16 new tokens
constexpr bool gdn_must_fold(GdnCursor c, int M, int keep) { const int wait = c.pos - c.base; return wait > 0 && (wait >= keep || wait + M > kGdnRing - kGdnMaxStep); }
constexpr int gdn_ratio(const GdnShape& s) { return s.Hv / s.Hk; }
constexpr int gdn_blocks(const GdnShape& s) { return s.Dv / kGdnCols; }                  // threads of a head
constexpr size_t gdn_block_bytes(const GdnShape& s) { return 4096 + (size_t) s.nh * kGdnRing * 32; }           // 8 columns of S, then their ring of d
constexpr size_t gdn_alpha_at(const GdnShape& s) { return gdn_block_bytes(s) * s.Hv * gdn_blocks(s); }
constexpr size_t gdn_keys_at(const GdnShape& s) { return gdn_alpha_at(s) + (size_t) s.Hv * kGdnRing * 4; }
constexpr size_t gdn_rows_at(const GdnShape& s) { return gdn_keys_at(s) + (size_t) s.Hk * kGdnRing * s.nh * kGdnKey * 4; }
constexpr size_t gdn_count_at(const GdnShape& s) { return gdn_rows_at(s) + (size_t) (kGdnRing + 3) * s.C * 4; }
constexpr size_t gdn_state_bytes(const GdnShape& s) { return gdn_count_at(s) + (size_t) (s.Hv * s.Dv + 4095) / 4096 * 64; }                 // the first three rows are there twice: any four in a row are one block
constexpr int gdn_per_chunk(const GdnShape& s) { return 16 / s.nh; }                     // tokens
constexpr int gdn_chunks(const GdnShape& s, int M) { return (M + gdn_per_chunk(s) - 1) / gdn_per_chunk(s); }
constexpr int gdn_prep_items(const GdnShape& s) { return s.Hk + s.Hv * s.Dv / 32; }       // threads per chunk in the first prefill launch: a key head, or 32 columns of a value head
/// fills in what the kernels would have to divide for.  local: blocks of 8 columns per work-group
constexpr GdnArgs gdn_ready(GdnArgs a, int local = 0) {
    a.ratio = gdn_ratio(a.s); a.per = gdn_per_chunk(a.s); a.chunks = gdn_chunks(a.s, a.M); a.local = local;
    a.r_ratio = 1.0f / (float) a.ratio; a.r_hk = 1.0f / (float) a.s.Hk; a.r_nh = 1.0f / (float) a.s.nh; a.r_parts = 1.0f / (float) (1 + a.s.nh); a.r_dv = 1.0f / (float) a.s.Dv; a.r_items = 1.0f / (float) gdn_prep_items(a.s); return a;
}
constexpr size_t gdn_chunk_bytes(const GdnShape& s) { return (size_t) s.Hk * kGdnTile + (size_t) s.Hv * (kGdnTab + (size_t) s.Dv * 64); }              // operands of the keys, coefficients, v after the convolution
constexpr size_t gdn_work_bytes(const GdnShape& s, int M) { return (size_t) gdn_chunks(s, M) * gdn_chunk_bytes(s); }
/// tokens per pass that keep a pass inside half of the device cache
constexpr int gdn_pass(const GdnShape& s, size_t cache_bytes) { const size_t n = cache_bytes / 2 / gdn_chunk_bytes(s); return (int) (n < 4 ? 4 : n > 4096 ? 4096 : n) * gdn_per_chunk(s); }

// ---------------------------------------------------------------------------------------------------- additions to the ESIMD layer
using Lanes = es::simd<int, 16>;
using Addr = es::simd<uint64_t, 16>;
#if defined(STRATA_XE2_HOST_MODEL)
inline bool g_bf_flush = false;                                          // the test runs with and without subnormal numbers
inline float bf_value(uint16_t b) { if (g_bf_flush && !(b & 0x7F80)) return 0.0f; const uint32_t u = (uint32_t) b << 16; float f; std::memcpy(&f, &u, 4); return f; }
/// bf16 inputs, fp32 sums.  The document does not say how the sums are rounded inside; here after every step
template <int R> XE2_FN es::simd<float, 16 * R> dpas_bf16(es::simd<float, 16 * R> acc, es::simd<uint32_t, 128> w, es::simd<uint16_t, 16 * R> a) {
    for (int r = 0; r < R; ++r) for (int i = 0; i < 16; ++i) { float s = acc.v[r * 16 + i]; for (int d = 0; d < 16; ++d) s += bf_value((uint16_t) (w.v[d / 2 * 16 + i] >> (16 * (d % 2)))) * bf_value(a.v[r * 16 + d]); acc.v[r * 16 + i] = s; }
    return acc;
}
/// a matrix in memory for 2D block loads.  In floats, rows, floats
struct Plane { const float* p; int width, height, pitch; };
inline float plane_at(const Plane& f, int x, int y) {
    if ((uintptr_t) f.p % 64 || f.pitch % 16 || f.pitch < f.width || f.width < 16 || x < 0 || x >= f.width) es::die("not a legal 2D block load", f.p, (size_t) x);
    if (y < 0 || y >= f.height) return 1e30f;                            // the kernels must not depend on what comes from outside
    const float* p = f.p + (size_t) y * f.pitch + x; es::check_access(p, 4, 4, 4); return *p;
}
/// columns x .. x + 7 of the rows y .. y + H - 1: [8 columns][H rows]
template <int H> XE2_FN es::simd<float, 8 * H> ld_turned(const Plane& f, int x, int y) { es::simd<float, 8 * H> r; for (int c = 0; c < 8; ++c) for (int i = 0; i < H; ++i) r.v[c * H + i] = plane_at(f, x + c, y + i); return r; }
/// [H rows][W columns]
template <int W, int H> XE2_FN es::simd<float, W * H> ld_block(const Plane& f, int x, int y) { es::simd<float, W * H> r; for (int c = 0; c < W; ++c) for (int i = 0; i < H; ++i) r.v[i * W + c] = plane_at(f, x + c, y + i); return r; }
/// fetches 16 columns of H rows into L1
template <int H> XE2_FN void pf_block(const Plane& f, int x, int y) { if (y < 0 || x + 16 > f.width) es::die("prefetch outside", f.p, (size_t) x); }
XE2_FN es::simd<float, 16> pick_lanes(es::simd<float, 24> x, es::simd<uint16_t, 16> at) { es::simd<float, 16> r; for (int i = 0; i < 16; ++i) { if (at.v[i] >= 24) es::die("pick outside", nullptr, at.v[i]); r.v[i] = x.v[at.v[i]]; } return r; }
struct GdnSlm : Slm {                                                    // 512 bytes in one message
    template <class H> static GdnSlm of(H& h, int bytes) { return {Slm::of(h, bytes)}; }
    es::simd<float, 128> wide(uint32_t at) const { es::simd<float, 128> r; for (int i = 0; i < 2; ++i) r.template select<64, 1>(64 * i) = load<float, 64>(at + 256 * i); return r; }
    void put_wide(uint32_t at, es::simd<float, 128> v) const { for (int i = 0; i < 2; ++i) store<float, 64>(at + 256 * i, es::simd<float, 64>(v.template select<64, 1>(64 * i))); }
};
XE2_FN es::simd<uint32_t, 128> ld_unit(const uint8_t* p) { es::simd<uint32_t, 128> r; for (int i = 0; i < 2; ++i) r.template select<64, 1>(64 * i) = ld_cached<uint32_t, 64, 64>(p + 256 * i); return r; }
XE2_FN void st_unit(uint8_t* p, es::simd<uint32_t, 128> v) { for (int i = 0; i < 2; ++i) st<uint32_t, 64>(p + 256 * i, es::simd<uint32_t, 64>(v.template select<64, 1>(64 * i))); }
XE2_FN void pf_unit(const uint8_t*) {}
XE2_FN es::simd<float, 16> ld_lanes(Addr at) { es::simd<float, 16> r; for (int l = 0; l < 16; ++l) { es::check_access((const void*) at.v[l], 4, 4, 4); std::memcpy(r.v + l, (const void*) at.v[l], 4); } return r; }
/// R numbers to each of 16 addresses, from [R][16 lanes]; lanes with live = 0 write nothing
template <class T, int R> XE2_FN void st_rows(Addr at, es::simd<T, 16 * R> v, es::simd<float, 16> live) {
    for (int l = 0; l < 16; ++l) if (live.v[l] > 0.5f) { es::check_access((const void*) at.v[l], 4 * R, 4, 4); for (int i = 0; i < R; ++i) std::memcpy((void*) (at.v[l] + 4 * i), v.v + 16 * i + l, 4); }
}
template <int N> XE2_FN es::simd<float, N> cap_at(es::simd<float, N> x, float top) { for (int i = 0; i < N; ++i) x.v[i] = std::min(x.v[i], top); return x; }
template <int N> XE2_FN es::simd<float, N> floor_at(es::simd<float, N> x, float low) { for (int i = 0; i < N; ++i) x.v[i] = std::max(x.v[i], low); return x; }
template <int N> XE2_FN es::simd<float, N> log2_of(es::simd<float, N> x) { for (int i = 0; i < N; ++i) x.v[i] = std::log2(x.v[i]); return x; }
#else
template <int R> XE2_FN es::simd<float, 16 * R> dpas_bf16(es::simd<float, 16 * R> acc, es::simd<uint32_t, 128> w, es::simd<uint16_t, 16 * R> a) {
    using bf = sycl::ext::oneapi::bfloat16;
    es::simd<bf, 256> wb = w.template bit_cast_view<bf>(); es::simd<bf, 16 * R> ab = a.template bit_cast_view<bf>();
    return es::xmx::dpas<8, R, float, float, bf, bf>(acc, wb, ab);
}
struct Plane { const float* p; int width, height, pitch; };
template <int H> XE2_FN es::simd<float, 8 * H> ld_turned(const Plane& f, int x, int y) {
    constexpr sx::properties h{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>};
    return es::load_2d<float, 8, H, 1, true, false, 8 * H>(f.p, (unsigned) f.width * 4 - 1, (unsigned) f.height - 1, (unsigned) f.pitch * 4 - 1, x, y, h);
}
template <int W, int H> XE2_FN es::simd<float, W * H> ld_block(const Plane& f, int x, int y) {
    constexpr sx::properties h{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>};
    return es::load_2d<float, W, H, 1, false, false, W * H>(f.p, (unsigned) f.width * 4 - 1, (unsigned) f.height - 1, (unsigned) f.pitch * 4 - 1, x, y, h);
}
template <int H> XE2_FN void pf_block(const Plane& f, int x, int y) {
    constexpr sx::properties h{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>};
    es::prefetch_2d<float, 16, H, 1>(f.p, (unsigned) f.width * 4 - 1, (unsigned) f.height - 1, (unsigned) f.pitch * 4 - 1, x, y, h);
}
XE2_FN es::simd<float, 16> pick_lanes(es::simd<float, 24> x, es::simd<uint16_t, 16> at) {
    es::simd<uint32_t, 24> u = x.template bit_cast_view<uint32_t>(); es::simd<uint32_t, 16> r = u.template iselect<16>(at); return es::simd<float, 16>(r.template bit_cast_view<float>());
}
struct GdnSlm : Slm {
    template <class H> static GdnSlm of(H& h, int bytes) { return {Slm::of(h, bytes)}; }
    XE2_FN es::simd<float, 128> wide(uint32_t at) const { es::simd<uint64_t, 64> v = es::block_load<uint64_t, 64>(m, at, sx::properties{es::alignment<16>}); return es::simd<float, 128>(v.template bit_cast_view<float>()); }
    XE2_FN void put_wide(uint32_t at, es::simd<float, 128> v) const { es::block_store<uint64_t, 64>(m, at, es::simd<uint64_t, 64>(v.template bit_cast_view<uint64_t>()), sx::properties{es::alignment<16>}); }
};
/// 512 bytes, aligned to 64
XE2_FN es::simd<uint32_t, 128> ld_unit(const uint8_t* p) {
    constexpr sx::properties h{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>, es::alignment<64>};
    es::simd<uint64_t, 64> v = es::block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(p), h); return es::simd<uint32_t, 128>(v.template bit_cast_view<uint32_t>());
}
XE2_FN void st_unit(uint8_t* p, es::simd<uint32_t, 128> v) { es::block_store<uint64_t, 64>(reinterpret_cast<uint64_t*>(p), es::simd<uint64_t, 64>(v.template bit_cast_view<uint64_t>()), sx::properties{es::alignment<64>}); }
XE2_FN void pf_unit(const uint8_t* p) {
    constexpr sx::properties h{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>, es::alignment<64>};
    es::prefetch<uint64_t, 64>(reinterpret_cast<const uint64_t*>(p), h);
}
XE2_FN es::simd<float, 16> ld_lanes(Addr at) {
    constexpr sx::properties h{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>, es::alignment<4>};
    return es::gather<float, 16>(static_cast<const float*>(nullptr), at, h);
}
template <class T, int R> XE2_FN void st_rows(Addr at, es::simd<T, 16 * R> v, es::simd<float, 16> live) {
    const es::simd_mask<16> on = live > 0.5f;
    es::scatter<T, 16 * R, R>(static_cast<T*>(nullptr), at, v, on, sx::properties{es::alignment<4>});
}
template <int N> XE2_FN es::simd<float, N> cap_at(es::simd<float, N> x, float top) { return es::min<float, N>(x, top); }
template <int N> XE2_FN es::simd<float, N> floor_at(es::simd<float, N> x, float low) { return es::max<float, N>(x, low); }
template <int N> XE2_FN es::simd<float, N> log2_of(es::simd<float, N> x) { return es::log2(x); }
#endif
/// i / n for r = 1.0f / n.  Exact up to i = 4 million: (i + 0.5) / n is never closer than 0.5 / n to a whole number
XE2_FN int part_of(int i, float r) { return (int) (((float) i + 0.5f) * r); }
XE2_FN int gdn_kh(const GdnArgs& a, int h) { return a.key_mod ? (h - part_of(h, a.r_hk) * a.s.Hk) : part_of(h, a.r_ratio); }
XE2_FN int log2_blocks(const GdnShape& s) { return s.Dv == 64 ? 3 : s.Dv == 128 ? 4 : 5; }
constexpr float kLog2e = 1.44269504f;
template <int N> XE2_FN es::simd<float, N> sigmoid_of(es::simd<float, N> x) { es::simd<float, N> e = cap_at<N>(es::simd<float, N>(x * -kLog2e), 126.0f); e = es::simd<float, N>(es::exp2(e)) + 1.0f; return es::inv(e); }
template <int N> XE2_FN es::simd<float, N> silu_of(es::simd<float, N> x) { es::simd<float, N> s = sigmoid_of<N>(x); return x * s; }
/// log2 of alpha
template <int N> XE2_FN es::simd<float, N> gdn_log_alpha(es::simd<float, N> a, float gain, float bias) {
    es::simd<float, N> t = a + bias, big = floor_at<N>(t, 0.0f), e = es::simd<float, N>(es::abs(t)) * -kLog2e;                                 // softplus(t) = max(t, 0) + ln(1 + exp(-|t|))
    e = es::simd<float, N>(es::exp2(floor_at<N>(e, -126.0f))) + 1.0f;
    es::simd<float, N> s = (big * kLog2e + log2_of<N>(e)) * -gain;
    return floor_at<N>(s, -20.0f * kLog2e);
}
/// N numbers -> two bf16 each, both rounded.  hi + lo differs from x by less than 2^-16 of it
template <int N> XE2_FN void split_bf16(es::simd<float, N> x, es::simd<uint32_t, N>& hi, es::simd<uint32_t, N>& lo) {      // in the upper halves of 32 bits
    es::simd<uint32_t, N> u = x.template bit_cast_view<uint32_t>(); hi = (u + 0x8000u) & 0xFFFF0000u;
    es::simd<float, N> r = x - es::simd<float, N>(hi.template bit_cast_view<float>()); lo = es::simd<uint32_t, N>(r.template bit_cast_view<uint32_t>()) + 0x8000u;
}
template <int N> XE2_FN es::simd<uint16_t, N> upper(es::simd<uint32_t, N>& x) { return es::simd<uint16_t, N>(x.template bit_cast_view<uint16_t>().template select<N, 2>(1)); }
/// rows of 16 numbers -> pairs of rows, as the matrix engine wants its first operand
XE2_FN es::simd<uint32_t, 128> pair_rows(es::simd<uint32_t, 256>& x) {
    es::simd<uint32_t, 128> r;
    urange<8>([&](auto p) XE2_LAMBDA { r.template select<16, 1>(16 * p) = (es::simd<uint32_t, 16>(x.template select<16, 1>(32 * p)) >> 16) | (es::simd<uint32_t, 16>(x.template select<16, 1>(32 * p + 16)) & 0xFFFF0000u); });
    return r;
}
/// y[r] += x[r] * f[r], 16 numbers at a time
template <int N> XE2_FN void add_product(es::simd<float, N>& y, es::simd<float, N>& x, es::simd<float, N>& f) {
    urange<N / 16>([&](auto i) XE2_LAMBDA { y.template select<16, 1>(16 * i) = mul_add<16>(es::simd<float, 16>(x.template select<16, 1>(16 * i)), es::simd<float, 16>(f.template select<16, 1>(16 * i)), es::simd<float, 16>(y.template select<16, 1>(16 * i))); });
}
/// every row of 16 numbers times f
template <int N> XE2_FN void times_rows(es::simd<float, N>& y, es::simd<float, 16> f) { urange<N / 16>([&](auto i) XE2_LAMBDA { y.template select<16, 1>(16 * i) = es::simd<float, 16>(y.template select<16, 1>(16 * i)) * f; }); }

// ---------------------------------------------------------------------------------------------------- input rows
XE2_FN const uint8_t* gdn_ring_row(const GdnArgs& a, int r) { return a.state + gdn_rows_at(a.s) + (size_t) ((a.pos + r) & (kGdnRing - 1)) * a.s.C * 4; }
/// token r of the batch; r < 0: one of the tokens before it, which are in the state
XE2_FN const uint8_t* gdn_row(const GdnArgs& a, int r) { return r >= 0 ? reinterpret_cast<const uint8_t*>(a.x + (size_t) r * a.x_tok) : gdn_ring_row(a, r); }
XE2_FN Plane gdn_x_plane(const GdnArgs& a) { return {a.x, a.s.C, a.M, a.x_tok}; }
XE2_FN Plane gdn_w_plane(const GdnArgs& a) { return {a.w, a.s.C, 4, a.s.C}; }
XE2_FN Plane gdn_old_plane(const GdnArgs& a) { return {reinterpret_cast<const float*>(a.state + gdn_rows_at(a.s)), a.s.C, kGdnRing + 3, a.s.C}; }                    // from row (pos - 4) % 32 on: the last four rows
/// writes to row r of the ring at byte c
template <int N> XE2_FN void gdn_keep(const GdnArgs& a, int r, size_t c, es::simd<float, N> v) {
    uint8_t* to = const_cast<uint8_t*>(gdn_ring_row(a, r)) + c; st<float, N>(to, v);
    if (((a.pos + r) & (kGdnRing - 1)) < 3) st<float, N>(to + (size_t) kGdnRing * a.s.C * 4, v);
}

// ---------------------------------------------------------------------------------------------------- the recurrence in fp32.  S: [8 pieces of k][8 columns][16 of k]
using Cols = es::simd<float, 1024>; using Key = es::simd<float, 128>; using Col8 = es::simd<float, 8>;
XE2_FN void gdn_load(const uint8_t* p, Cols& S) { urange<16>([&](auto i) XE2_LAMBDA { S.template select<64, 1>(64 * i) = ld_past<float, 64, 64>(p + 256 * i); }); }
XE2_FN void gdn_store(uint8_t* p, Cols& S) { urange<16>([&](auto i) XE2_LAMBDA { st<float, 64>(p + 256 * i, es::simd<float, 64>(S.template select<64, 1>(64 * i))); }); }
/// S'k
XE2_FN Col8 gdn_dot(Cols& S, Key& k) {
    es::simd<float, 128> u;
    urange<8>([&](auto c) XE2_LAMBDA { const es::simd<float, 16> f = k.template select<16, 1>(16 * c); urange<8>([&](auto j) XE2_LAMBDA {
        es::simd<float, 16> x = S.template select<16, 1>(128 * c + 16 * j);
        if constexpr (c == 0) u.template select<16, 1>(16 * j) = x * f; else u.template select<16, 1>(16 * j) = mul_add<16>(x, f, es::simd<float, 16>(u.template select<16, 1>(16 * j)));
    }); });
    es::simd<float, 64> h = u.template select<64, 2>(0) + u.template select<64, 2>(1); es::simd<float, 32> i = h.template select<32, 2>(0) + h.template select<32, 2>(1);
    es::simd<float, 16> l = i.template select<16, 2>(0) + i.template select<16, 2>(1); return l.template select<8, 2>(0) + l.template select<8, 2>(1);
}
/// S += k d'
XE2_FN void gdn_add(Cols& S, Key& k, Col8& d) {
    urange<8>([&](auto c) XE2_LAMBDA { const es::simd<float, 16> f = k.template select<16, 1>(16 * c); urange<8>([&](auto j) XE2_LAMBDA {
        S.template select<16, 1>(128 * c + 16 * j) = mul_add<16>(f, es::simd<float, 16>((float) d[j]), es::simd<float, 16>(S.template select<16, 1>(128 * c + 16 * j)));
    }); });
}
XE2_FN Key gdn_ld_key(const uint8_t* p) { Key k; urange<2>([&](auto i) XE2_LAMBDA { k.template select<64, 1>(64 * i) = ld_cached<float, 64>(p + 256 * i); }); return k; }
XE2_FN uint8_t* gdn_block(const GdnArgs& a, int h, int cb) { return a.state + gdn_block_bytes(a.s) * ((size_t) h * gdn_blocks(a.s) + cb); }
XE2_FN uint8_t* gdn_key(const GdnArgs& a, int kh, int slot, int sub) { return a.state + gdn_keys_at(a.s) + (((size_t) kh * kGdnRing + slot) * a.s.nh + sub) * kGdnKey * 4; }
/// fetches what gdn_replay reads: the pairs of the tokens base .. pos - 1.  The threads of a group share the keys
template <Prefetch To> XE2_FN void gdn_fetch(const GdnArgs& a, int h, int cb) {
    const int kh = gdn_kh(a, h); const uint8_t* d0 = gdn_block(a, h, cb) + 4096;
    for (int t = a.base; t < a.pos; ++t) for (int i = 0; i < a.s.nh; i += 2) pf<To, 16>(d0 + (size_t) ((t & (kGdnRing - 1)) * a.s.nh + i) * 32);
    for (int i = cb & (a.local - 1); i < (a.pos - a.base) * a.s.nh * 2; i += a.local) { const int e = i >> 1, t = part_of(e, a.r_nh); pf<To, 64>(gdn_key(a, kh, (a.base + t) & (kGdnRing - 1), e - t * a.s.nh) + (i & 1) * 256); }
}
/// the tokens base .. pos - 1 once more
XE2_FN void gdn_replay(const GdnArgs& a, int h, int cb, Cols& S) {
    const int kh = gdn_kh(a, h); const uint8_t *d0 = gdn_block(a, h, cb) + 4096, *al = a.state + gdn_alpha_at(a.s) + (size_t) h * kGdnRing * 4;
    for (int t = a.base; t < a.pos; ++t) {
        const int slot = t & (kGdnRing - 1); const float alpha = ld_cached<float, 1>(al + slot * 4)[0];
        if (alpha != 1.0f) S = S * alpha;
        for (int s = 0; s < a.s.nh; ++s) { Key k = gdn_ld_key(gdn_key(a, kh, slot, s)); Col8 d = ld_cached<float, 8>(d0 + (size_t) (slot * a.s.nh + s) * 32); gdn_add(S, k, d); }
    }
}
XE2_FN uint32_t gdn_q_channel(const GdnShape& s, int kh) { return (uint32_t) (s.q_at + kh * s.q_head) * 4; }
XE2_FN uint32_t gdn_k_channel(const GdnShape& s, int kh, int sub) { return (uint32_t) (s.k_at + kh * s.k_head + sub * s.k_sub) * 4; }
XE2_FN uint32_t gdn_v_channel(const GdnShape& s, int h, int cb) { return (uint32_t) (s.v_at + h * s.v_head + cb * kGdnCols) * 4; }

// ---------------------------------------------------------------------------------------------------- prefill, first launch: a thread is one key head, or 32 columns of a value head, x one chunk
// NH pairs per token: a chunk is 16 / NH tokens, lane l is pair l % NH of token l / NH.
// Tile of a key head: [8 pieces of 16 key dimensions][k hi, q hi, k lo, q lo] pairs of dimensions x 16 lanes, then [8 pieces][k hi, k lo] pairs of lanes x 16 dimensions.
// Table of a value head: 16 rows T, F (hi, lo) as pairs of rows, gamma |k|^-1, gamma |q|^-1, beta |k|^-1 (decay to the end of the chunk), the decay of S, where each lane's result goes, and which lanes have one.
XE2_FN uint8_t* gdn_tile(const GdnArgs& a, int c, int kh) { return a.work + ((size_t) c * a.s.Hk + kh) * kGdnTile; }
XE2_FN uint8_t* gdn_table(const GdnArgs& a, int c, int h) { return a.work + (size_t) a.chunks * a.s.Hk * kGdnTile + ((size_t) c * a.s.Hv + h) * kGdnTab; }
XE2_FN uint8_t* gdn_values(const GdnArgs& a, int c, int h) { return a.work + (size_t) a.chunks * ((size_t) a.s.Hk * kGdnTile + (size_t) a.s.Hv * kGdnTab) + ((size_t) c * a.s.Hv + h) * a.s.Dv * 64; }       // [columns][16 lanes]
struct GdnChunk { Lanes tok, sub; es::simd<float, 16> live, last; };     // token and pair of the lanes; 1 for lanes with a token; 1 for the last pair of a token, after which the query is read
template <int NH> XE2_FN GdnChunk gdn_chunk(const GdnArgs& a, int c) {
    constexpr int P = 16 / NH; GdnChunk k; k.live = 1.0f; k.last = 0.0f;
    urange<16>([&](auto l) XE2_LAMBDA { constexpr int t = l / NH < P ? l / NH : P - 1; k.tok.template select<1, 1>(l) = t; k.sub.template select<1, 1>(l) = l % NH; if constexpr (l % NH == NH - 1) k.last.template select<1, 1>(l) = 1.0f; if constexpr (l / NH >= P) k.live.template select<1, 1>(l) = 0.0f; });
    k.tok = k.tok + c * P; const auto none = k.tok > a.M - 1;
    k.live.merge(es::simd<float, 16>(0.0f), none); k.last = k.last * k.live; k.tok.merge(Lanes(a.M - 1), none); return k;
}
/// 8 channels of the 16 lanes of chunk c after convolution and silu, a row per channel.  ch: the first channel; sub: channels from one pair to the next one.
/// Query: the only pair of a token goes to its last lane.  What lanes without `on` hold does not matter to the caller: they are 0
template <int NH, bool Query> XE2_FN es::simd<float, 128> gdn_channels(const GdnArgs& a, int c, int ch, int sub, es::simd<float, 16> on) {
    constexpr int P = 16 / NH, R = NH == 1 ? 16 : NH == 4 ? 4 : 8;       // rows loaded
    const Plane x = gdn_x_plane(a); Plane before = x; int y0 = c * P - 4;
    if (c == 0) { before = gdn_old_plane(a); y0 = (a.pos - 4) & (kGdnRing - 1); }
    es::simd<float, 128> y(0.0f); es::simd<float, NH == 3 ? 192 : 16> three(0.0f);
    urange<Query ? 1 : NH>([&](auto s) XE2_LAMBDA {
        const int at = ch + s * sub; es::simd<float, 8 * R> now = ld_turned<R>(x, at, c * P); es::simd<float, 32> old, f;
        if (a.w) { old = ld_turned<4>(before, at, y0); f = ld_block<8, 4>(gdn_w_plane(a), at, 0); }
        urange<8>([&](auto i) XE2_LAMBDA {
            es::simd<float, R> v = now.template select<R, 1>(R * i);
            if (a.w) {
                es::simd<float, 32> z; z.template select<4, 1>(12) = old.template select<4, 1>(4 * i); z.template select<R, 1>(16) = v;       // tokens -4 .. R - 1 in one piece
                v = es::simd<float, R>(z.template select<R, 1>(13)) * (float) f[i];
                urange<3>([&](auto j) XE2_LAMBDA { v = mul_add<R>(es::simd<float, R>(z.template select<R, 1>(14 + j)), es::simd<float, R>((float) f[8 * j + 8 + i]), v); });
            }
            if constexpr (NH == 3) three.template select<8, 1>(24 * i + 8 * s) = v; else y.template select<R, NH>(16 * i + (Query ? NH - 1 : s)) = v;
        });
    });
    if constexpr (NH == 3) {
        es::simd<uint16_t, 16> from; urange<16>([&](auto l) XE2_LAMBDA { from.template select<1, 1>(l) = (uint16_t) (l == 15 ? 0 : Query ? l / 3 : l % 3 * 8 + l / 3); });
        urange<8>([&](auto i) XE2_LAMBDA { y.template select<16, 1>(16 * i) = pick_lanes(es::simd<float, 24>(three.template select<24, 1>(24 * i)), from); });
    }
    const auto off = on < 0.5f;
    urange<8>([&](auto i) XE2_LAMBDA { es::simd<float, 16> r = y.template select<16, 1>(16 * i); r.merge(es::simd<float, 16>(0.0f), off); if (a.silu) r = silu_of<16>(r); y.template select<16, 1>(16 * i) = r; });
    return y;
}
/// fetches what gdn_channels reads for 16 * Pieces channels
template <int NH, int Pieces> XE2_FN void gdn_fetch_channels(const GdnArgs& a, int c, int ch) {
    constexpr int P = 16 / NH; const int y = c ? c * P - 3 : 0;
    urange<Pieces>([&](auto p) XE2_LAMBDA { pf_block<P + 3>(gdn_x_plane(a), ch + 16 * p, y); if (a.w) pf_block<4>(gdn_w_plane(a), ch + 16 * p, 0); });
}
/// 16 key dimensions of 16 lanes, cut in two
template <int NH, bool Query> XE2_FN void gdn_piece(const GdnArgs& a, int c, int ch, es::simd<float, 16> on, es::simd<float, 16>& sq, es::simd<uint32_t, 256>& hi, es::simd<uint32_t, 256>& lo) {
    urange<2>([&](auto u) XE2_LAMBDA {
        es::simd<float, 128> y = gdn_channels<NH, Query>(a, c, ch + 8 * u, a.s.k_sub, on);
        urange<8>([&](auto i) XE2_LAMBDA { es::simd<float, 16> r = y.template select<16, 1>(16 * i); sq = mul_add<16>(r, r, sq); });
        es::simd<uint32_t, 128> h, o; split_bf16<128>(y, h, o); hi.template select<128, 1>(128 * u) = h; lo.template select<128, 1>(128 * u) = o;
    });
}
/// sum over the key dimensions of (row j of k) x (lane t of the operand), three of four products
XE2_FN void dpas3(es::simd<float, 128>& acc, es::simd<uint32_t, 128>& whi, es::simd<uint32_t, 128>& wlo, es::simd<uint16_t, 128>& ahi, es::simd<uint16_t, 128>& alo) {
    acc = dpas_bf16<8>(acc, whi, ahi); acc = dpas_bf16<8>(acc, whi, alo); acc = dpas_bf16<8>(acc, wlo, ahi);
}
template <int NH> XE2_FN void gdn_prep_keys(const GdnArgs& a, int c, int kh) {
    const GdnChunk l = gdn_chunk<NH>(a, c); uint8_t* tile = gdn_tile(a, c, kh); es::simd<float, 16> sk(0.0f), sq(0.0f);
    {                                                                    // operands
        const int kc = a.s.k_at + kh * a.s.k_head, qc = a.s.q_at + kh * a.s.q_head;
        auto fetch_k = [&](int p) XE2_LAMBDA { for (int s = 0; s < NH; ++s) gdn_fetch_channels<NH, 1>(a, c, kc + s * a.s.k_sub + p * 16); };              // one piece ahead: more than that would not stay in L1
        Addr turned; { Lanes o; urange<16>([&](auto i) XE2_LAMBDA { o.template select<1, 1>(i) = (int) i % 8 * 64 + (int) i / 8 * 32; }); turned = es::simd<uint32_t, 16>(o); }
        const uint64_t to = reinterpret_cast<uintptr_t>(tile); const es::simd<float, 16> all(1.0f);
        for (int p = 0; p < 8; ++p) {
            gdn_fetch_channels<NH, 1>(a, c, qc + p * 16);
            es::simd<uint32_t, 256> hi, lo; gdn_piece<NH, false>(a, c, kc + p * 16, l.live, sk, hi, lo);
            st_unit(tile + p * 2048, pair_rows(hi)); st_unit(tile + p * 2048 + 1024, pair_rows(lo));
            urange<2>([&](auto x) XE2_LAMBDA {                           // pairs of lanes: two halves of a register per address
                es::simd<uint32_t, 256>& from = x == 0 ? hi : lo; es::simd<uint32_t, 128> r;
                urange<16>([&](auto k) XE2_LAMBDA { r.template bit_cast_view<uint16_t>().template select<16, 1>(k % 8 * 32 + k / 8 * 16) = from.template bit_cast_view<uint16_t>().template select<16, 2>(32 * k + 1); });
                st_rows<uint32_t, 8>(turned + (to + 16384 + p * 1024 + x * 512), r, all);
            });
            if (p < 7) fetch_k(p + 1);
            gdn_piece<NH, true>(a, c, qc + p * 16, l.last, sq, hi, lo);
            st_unit(tile + p * 2048 + 512, pair_rows(hi)); st_unit(tile + p * 2048 + 1536, pair_rows(lo));
        }
    }
    es::simd<float, 256> kk(0.0f), qk(0.0f);                             // [j][t]: k_j k_t and k_j q_t
    for (int p = 0; p < 8; ++p) {
        es::simd<uint32_t, 128> kh_ = ld_unit(tile + p * 2048), qh = ld_unit(tile + p * 2048 + 512), kl = ld_unit(tile + p * 2048 + 1024), ql = ld_unit(tile + p * 2048 + 1536), rh = ld_unit(tile + 16384 + p * 1024), rl = ld_unit(tile + 16384 + p * 1024 + 512);
        urange<2>([&](auto u) XE2_LAMBDA {
            es::simd<uint16_t, 128> ah, al;
            urange<8>([&](auto j) XE2_LAMBDA { ah.template select<16, 1>(16 * j) = rh.template bit_cast_view<uint16_t>().template select<16, 2>(128 * u + j / 2 * 32 + j % 2); al.template select<16, 1>(16 * j) = rl.template bit_cast_view<uint16_t>().template select<16, 2>(128 * u + j / 2 * 32 + j % 2); });
            es::simd<float, 128> x = kk.template select<128, 1>(128 * u), y = qk.template select<128, 1>(128 * u);
            dpas3(x, kh_, kl, ah, al); dpas3(y, qh, ql, ah, al); kk.template select<128, 1>(128 * u) = x; qk.template select<128, 1>(128 * u) = y;
        });
    }
    es::simd<float, 16> rk(a.k_scale), rq(a.q_scale);
    if (a.unit) { rk = es::simd<float, 16>(es::inv(es::simd<float, 16>(es::sqrt(es::simd<float, 16>(sk + a.eps_unit))))) * a.k_scale; rq = es::simd<float, 16>(es::inv(es::simd<float, 16>(es::sqrt(es::simd<float, 16>(sq + a.eps_unit))))) * a.q_scale; }
    urange<16>([&](auto j) XE2_LAMBDA { const float f = rk[j]; kk.template select<16, 1>(16 * j) = es::simd<float, 16>(kk.template select<16, 1>(16 * j)) * rk * f; qk.template select<16, 1>(16 * j) = es::simd<float, 16>(qk.template select<16, 1>(16 * j)) * rq * f; });
    es::simd<float, 16> first(0.0f); first.merge(l.live, l.sub < 1);     // alpha belongs to the first pair of a token
    for (int r = 0; r < a.ratio; ++r) {
        const int h = a.key_mod ? (kh + r * a.s.Hk) : (kh * a.ratio + r);
        const Addr tok = Addr(es::simd<uint32_t, 16>(l.tok * (a.b_tok * 4))) + Addr(es::simd<uint32_t, 16>(l.sub * (a.b_sub * 4)));
        const es::simd<float, 16> beta = sigmoid_of<16>(ld_lanes(tok + (uint64_t) reinterpret_cast<uintptr_t>(a.b + (size_t) h * a.b_head))) * a.beta_scale * l.live;
        es::simd<float, 16> lg(0.0f);                                    // log2 of the product of all decays up to and including this lane
        if (a.a) {
            const Addr at = Addr(es::simd<uint32_t, 16>(l.tok * (a.a_tok * 4))) + (uint64_t) reinterpret_cast<uintptr_t>(a.a + (size_t) h * a.a_head);
            lg = gdn_log_alpha<16>(ld_lanes(at), ld_cached<float, 1>(reinterpret_cast<const uint8_t*>(a.gain + h))[0], ld_cached<float, 1>(reinterpret_cast<const uint8_t*>(a.bias + h))[0]) * first;
            urange<15>([&](auto t) XE2_LAMBDA { lg.template select<1, 1>(t + 1) = (float) lg[t] + (float) lg[t + 1]; });
        }
        const es::simd<float, 16> gamma = es::exp2(lg); uint8_t* tab = gdn_table(a, c, h); es::simd<float, 16> end;
        es::simd<uint32_t, 256> fh, fl;
        urange<16>([&](auto j) XE2_LAMBDA {
            es::simd<float, 16> d = es::exp2(cap_at<16>(es::simd<float, 16>(lg - (float) lg[j]), 0.0f)); end.template select<1, 1>(j) = (float) d[15]; d = d * (float) beta[j];             // decay from pair j to pair t, for t >= j
            urange<j>([&](auto t) XE2_LAMBDA { d.template select<1, 1>(t) = 0.0f; });
            es::simd<float, 16> f = d * es::simd<float, 16>(qk.template select<16, 1>(16 * j)); es::simd<uint32_t, 16> x, y; split_bf16<16>(f, x, y); fh.template select<16, 1>(16 * j) = x; fl.template select<16, 1>(16 * j) = y;
            d.template select<1, 1>(j) = 0.0f; d = d * es::simd<float, 16>(kk.template select<16, 1>(16 * j)); st<float, 16>(tab + j * 64, d);
        });
        st_unit(tab + 1024, pair_rows(fh)); st_unit(tab + 1536, pair_rows(fl));
        st<float, 16>(tab + 2048, es::simd<float, 16>(gamma * rk)); st<float, 16>(tab + 2112, es::simd<float, 16>(gamma * rq)); st<float, 16>(tab + 2176, es::simd<float, 16>(end * beta * rk)); st<float, 16>(tab + 2240, es::simd<float, 16>((float) gamma[15]));
        st<int, 16>(tab + 2304, Lanes(l.tok * (a.s.Hv * a.s.Dv * 4))); st<float, 16>(tab + 2368, l.last);
    }
}
template <int NH> XE2_FN void gdn_prep_thread(const GdnArgs& a, int id) {
    const int items = a.s.Hk + (a.s.Hv * a.s.Dv >> 5), c = part_of(id, a.r_items), j = id - c * items;
    if (j < a.s.Hk) { gdn_prep_keys<NH>(a, c, j); return; }
    const int lq = log2_blocks(a.s) - 2, h = (j - a.s.Hk) >> lq, part = (j - a.s.Hk) & ((1 << lq) - 1); uint8_t* to = gdn_values(a, c, h) + part * 2048; const GdnChunk l = gdn_chunk<NH>(a, c);
    const int ch = a.s.v_at + h * a.s.v_head + part * 32; for (int s = 0; s < NH; ++s) gdn_fetch_channels<NH, 2>(a, c, ch + s * a.s.v_sub);
    for (int u = 0; u < 4; ++u) { es::simd<float, 128> y = gdn_channels<NH, false>(a, c, ch + u * 8, a.s.v_sub, l.live); st_unit(to + u * 512, es::simd<uint32_t, 128>(y.template bit_cast_view<uint32_t>())); }
}

// ---------------------------------------------------------------------------------------------------- prefill, second launch: a thread is 8 or 4 columns of a value head, all tokens
using Unit = es::simd<uint32_t, 128>;
XE2_FN void gdn_keep_rows(const GdnArgs& a, int h, int cb) {             // the last three rows go to the state, every channel by one thread
    if (!a.w) return;
    const int id = h * gdn_blocks(a.s) + cb, all = a.s.Hv * gdn_blocks(a.s), pieces = a.s.Hk * (1 + a.s.nh) * 2;
    for (int r = a.M > 3 ? a.M - 3 : 0; r < a.M; ++r) {
        const uint8_t* from = gdn_row(a, r);
        for (int s = 0; s < a.s.nh; ++s) { const size_t c = gdn_v_channel(a.s, h, cb) + (size_t) s * a.s.v_sub * 4; gdn_keep<8>(a, r, c, ld_cached<float, 8>(from + c)); }
        for (int i = id; i < pieces; i += all) { const int kh = part_of(i / 2, a.r_parts), part = i / 2 - kh * (1 + a.s.nh); const size_t c = (part ? gdn_k_channel(a.s, kh, part - 1) : gdn_q_channel(a.s, kh)) + (size_t) (i % 2) * 256; gdn_keep<64>(a, r, c, ld_cached<float, 64>(from + c)); }
    }
}
/// threads of the scan per 8 columns.  2 where a head has so few columns that most engines would have a single thread and wait for memory
constexpr int gdn_scan_split(const GdnShape& s, int cores) { return s.Hv * gdn_blocks(s) < 12 * cores ? 2 : 1; }
constexpr int gdn_scan_slm(int threads, int split) { return threads * 4096 / split; }                 // the state of every thread: [8 pieces of k][columns][16 of k]
/// s <- gamma s + K' W, for C columns
template <int C> XE2_FN void gdn_update(es::simd<float, 16 * C>& s, float gamma, Unit& khi, Unit& klo, es::simd<uint16_t, 16 * C>& wh, es::simd<uint16_t, 16 * C>& wl) {
    s = s * gamma; s = dpas_bf16<C>(s, khi, wh); s = dpas_bf16<C>(s, khi, wl); s = dpas_bf16<C>(s, klo, wh);
}
template <int C> XE2_FN void split_half(es::simd<float, 16 * C>& x, es::simd<uint16_t, 16 * C>& hi, es::simd<uint16_t, 16 * C>& lo) {
    urange<C / 2>([&](auto i) XE2_LAMBDA { es::simd<uint32_t, 32> h, l; split_bf16<32>(es::simd<float, 32>(x.template select<32, 1>(32 * i)), h, l); hi.template select<32, 1>(32 * i) = upper<32>(h); lo.template select<32, 1>(32 * i) = upper<32>(l); });
}
/// 64 * C bytes in one message, from local memory and from a buffer aligned to 64
template <int C> XE2_FN es::simd<float, 16 * C> gdn_ld_slm(const GdnSlm& slm, uint32_t at) { if constexpr (C == 8) return slm.wide(at); else return slm.template load<float, 64>(at); }
template <int C> XE2_FN void gdn_st_slm(const GdnSlm& slm, uint32_t at, es::simd<float, 16 * C> v) { if constexpr (C == 8) slm.put_wide(at, v); else slm.template store<float, 64>(at, v); }
template <int C> XE2_FN es::simd<float, 16 * C> gdn_ld_piece(const uint8_t* p) { if constexpr (C == 8) { Unit x = ld_unit(p); return es::simd<float, 128>(x.template bit_cast_view<float>()); } else return ld_cached<float, 64, 64>(p); }
/// C columns, 8 or 4: part `part` of block cb of head h.  lid: number of the thread in its group of `threads`
template <int C> XE2_FN void gdn_scan_thread(const GdnArgs& a, int h, int cb, int part, int lid, int threads, const GdnSlm& slm) {
    using F = es::simd<float, 16 * C>; using H16 = es::simd<uint16_t, 16 * C>;
    constexpr int PIECE = 64 * C, Ahead = C == 8 ? 3 : 4;                // bytes of the state per 16 key dimensions; pairs of units in registers: the one in use and those on their way
    const int chunks = a.chunks, kh = gdn_kh(a, h), col = cb * kGdnCols + part * C; const uint32_t mine = (uint32_t) (lid * 8 * PIECE); uint8_t* block = gdn_block(a, h, cb) + part * PIECE;
    { Cols S; gdn_fetch<Prefetch::L1>(a, h, cb); gdn_load(gdn_block(a, h, cb), S); gdn_replay(a, h, cb, S);
      urange<8>([&](auto p) XE2_LAMBDA { if constexpr (C == 8) gdn_st_slm<C>(slm, mine + PIECE * p, F(S.template select<16 * C, 1>(128 * p))); else { if (part) gdn_st_slm<C>(slm, mine + PIECE * p, F(S.template select<16 * C, 1>(128 * p + 64))); else gdn_st_slm<C>(slm, mine + PIECE * p, F(S.template select<16 * C, 1>(128 * p))); } }); }
    const uint8_t *tile = gdn_tile(a, 0, kh), *back = tile + 16384, *tab = gdn_table(a, 0, h), *val = gdn_values(a, 0, h) + col * 64; const uint64_t to = reinterpret_cast<uintptr_t>(a.out + h * a.s.Dv + col);
    const size_t next = (size_t) a.s.Hk * kGdnTile, tab_next = (size_t) a.s.Hv * kGdnTab, val_next = (size_t) a.s.Hv * a.s.Dv * 64;
    H16 wh(0), wl(0); float gamma = 1.0f;                                // the first chunk's update changes nothing
    for (int c = 0; c < chunks; ++c) {
        const bool more = c + 1 < chunks;                                // the group fetches this chunk's operands of the update and the next chunk's of the products
        for (int i = more ? lid : lid + 32; i < 48; i += threads) pf_unit(tile + (i < 32 ? next : 0) + i * 512);
        if (more) { if (lid < 5) pf_unit(tab + tab_next + lid * 512); pf_unit(val + val_next); }
        F W(0.0f), O(0.0f);                                              // [columns][16 lanes]
        {
            es::simd<uint32_t, Ahead * 256> r; F s = gdn_ld_slm<C>(slm, mine); H16 sh, sl;                         // pairs of units: update, products with the upper halves, with the lower halves
            auto fetch = [&](auto u) XE2_LAMBDA {
                constexpr int p = u / 3, k = u % 3, slot = u % Ahead * 256; const uint8_t* from = k == 0 ? back + p * 1024 : tile + p * 2048 + (k - 1) * 1024;
                r.template select<128, 1>(slot) = ld_unit(from); r.template select<128, 1>(slot + 128) = ld_unit(from + 512);
            };
            urange<Ahead>([&](auto u) XE2_LAMBDA { fetch(u); });
            urange<24>([&](auto u) XE2_LAMBDA {
                constexpr int p = u / 3, k = u % 3, slot = u % Ahead * 256;
                {
                    Unit x = r.template select<128, 1>(slot), y = r.template select<128, 1>(slot + 128);
                    if constexpr (k == 0) { gdn_update<C>(s, gamma, x, y, wh, wl); gdn_st_slm<C>(slm, mine + PIECE * p, s); split_half<C>(s, sh, sl); }
                    else if constexpr (k == 1) {
                        if constexpr (p < 7) s = gdn_ld_slm<C>(slm, mine + PIECE * (p + 1));                     // the next piece, into the registers of this one
                        W = dpas_bf16<C>(W, x, sh); O = dpas_bf16<C>(O, y, sh); W = dpas_bf16<C>(W, x, sl); O = dpas_bf16<C>(O, y, sl);
                    } else { W = dpas_bf16<C>(W, x, sh); O = dpas_bf16<C>(O, y, sh); }
                }
                if constexpr (u + Ahead < 24) fetch(std::integral_constant<int, u + Ahead>{});
            });
        }
        {
            F v = gdn_ld_piece<C>(val); es::simd<float, 128> t0, t1; { Unit x = ld_unit(tab); t0 = x.template bit_cast_view<float>(); x = ld_unit(tab + 512); t1 = x.template bit_cast_view<float>(); } es::simd<float, 64> k = ld_cached<float, 64>(tab + 2048);
            times_rows<16 * C>(W, es::simd<float, 16>(k.template select<16, 1>(0))); times_rows<16 * C>(O, es::simd<float, 16>(k.template select<16, 1>(16)));
            W = v - W;
            urange<15>([&](auto j) XE2_LAMBDA {                          // forward substitution
                es::simd<float, 16> f; if constexpr (j < 8) f = t0.template select<16, 1>(16 * j); else f = t1.template select<16, 1>(16 * (j - 8));
                urange<C>([&](auto i) XE2_LAMBDA { es::simd<float, 16> r = W.template select<16, 1>(16 * i); r = mul_add<16>(f, es::simd<float, 16>(-(float) r[j]), r); W.template select<16, 1>(16 * i) = r; });
            });
            split_half<C>(W, wh, wl);
            { Unit f = ld_unit(tab + 1024), g = ld_unit(tab + 1536); O = dpas_bf16<C>(O, f, wh); O = dpas_bf16<C>(O, f, wl); O = dpas_bf16<C>(O, g, wh); }
            { const es::simd<uint32_t, 16> at = ld_cached<uint32_t, 16>(tab + 2304); st_rows<float, C>(Addr(at) + to, O, ld_cached<float, 16>(tab + 2368)); }
            times_rows<16 * C>(W, es::simd<float, 16>(k.template select<16, 1>(32))); split_half<C>(W, wh, wl); gamma = k[48];
        }
        back = tile + 16384; tile += next; tab += tab_next; val += val_next;
    }
    {                                                                    // the last chunk's update
        es::simd<uint32_t, 512> r; F s = gdn_ld_slm<C>(slm, mine);
        auto fetch = [&](auto p) XE2_LAMBDA { r.template select<128, 1>(p % 2 * 256) = ld_unit(back + p * 1024); r.template select<128, 1>(p % 2 * 256 + 128) = ld_unit(back + p * 1024 + 512); };
        urange<2>([&](auto p) XE2_LAMBDA { fetch(p); });
        urange<8>([&](auto p) XE2_LAMBDA {
            { Unit x = r.template select<128, 1>(p % 2 * 256), y = r.template select<128, 1>(p % 2 * 256 + 128); gdn_update<C>(s, gamma, x, y, wh, wl); }
            urange<C / 4>([&](auto i) XE2_LAMBDA { st<float, 64>(block + 512 * p + 256 * i, es::simd<float, 64>(s.template select<64, 1>(64 * i))); });
            if constexpr (p < 7) s = gdn_ld_slm<C>(slm, mine + PIECE * (p + 1));
            if constexpr (p + 2 < 8) fetch(std::integral_constant<int, p + 2>{});
        });
    }
    if (part == 0) gdn_keep_rows(a, h, cb);
}
// ---------------------------------------------------------------------------------------------------- output norm and gate
/// 256 output columns of a token: v / rms per head, weight, gate.  sums: of squares, per 32 columns
XE2_FN void gdn_gate(const GdnArgs& a, int m, int b, es::simd<float, 256>& v, es::simd<float, 8> sums) {
    const int D = a.s.Hv * a.s.Dv, n = D - b * 256, per = a.s.Dv / 32, lp = log2_blocks(a.s) - 2;
    auto join = [&](auto step) XE2_LAMBDA {                              // sums of 2 * step neighbours, each of which holds the sum of its step
        const es::simd<float, 8> old = sums; urange<8>([&](auto i) XE2_LAMBDA { constexpr int at = i / (2 * step) * (2 * step); sums.template select<1, 1>(i) = (float) old[at] + (float) old[at + step]; });
    };
    join(std::integral_constant<int, 1>{}); if (per > 2) join(std::integral_constant<int, 2>{}); if (per > 4) join(std::integral_constant<int, 4>{});
    es::simd<float, 8> r = sums * a.r_dv + a.eps_norm; r = es::inv(es::simd<float, 8>(es::sqrt(r)));
    urange<8>([&](auto i) XE2_LAMBDA {
        es::simd<float, 32> y = es::simd<float, 32>(v.template select<32, 1>(32 * i)) * (float) r[i];
        if (a.weight && 32 * i < n) y = y * ld_cached<float, 32>(reinterpret_cast<const uint8_t*>(a.weight + (size_t) ((b * 8 + i) >> lp) * a.weight_head + (i & (per - 1)) * 32));
        v.template select<32, 1>(32 * i) = y;
    });
    if (a.z) {
        es::simd<float, 256> z = load_values_cut(a.z + (size_t) m * a.z_tok + b * 256, n);
        v = v * (a.gate_sigmoid ? sigmoid_of<256>(z) : silu_of<256>(z));
    }
}
/// 256 columns of a token, from out.  The third prefill launch, and the end of a decode step.  Quant: the result goes to act and not to out
template <Act T, Out3 O, bool Quant> XE2_FN void gdn_finish_thread(const GdnArgs& a, int m, int b) {
    const int D = a.s.Hv * a.s.Dv, n = D - b * 256; float* at = a.out + (size_t) m * D + b * 256;
    es::simd<float, 256> v = load_values_cut(at, n); es::simd<float, 8> sums;
    urange<8>([&](auto i) XE2_LAMBDA {
        es::simd<float, 16> x = v.template select<16, 1>(32 * i), y = v.template select<16, 1>(32 * i + 16); x = mul_add<16>(x, x, es::simd<float, 16>(y * y));
        es::simd<float, 8> p = x.template select<8, 1>(0) + x.template select<8, 1>(8); es::simd<float, 4> r = p.template select<4, 1>(0) + p.template select<4, 1>(4); sums.template select<1, 1>(i) = (float) r[0] + (float) r[1] + ((float) r[2] + (float) r[3]);
    });
    gdn_gate(a, m, b, v, sums);
    if constexpr (Quant) out3_put<T, O>(a.act, a.act0 + m, b, D, v); else store_values_cut(at, v, n);
}

// ---------------------------------------------------------------------------------------------------- decode and verify, one launch
// A thread is 8 columns of a value head, a work-group 8 or 16 neighbours.  Every group makes q and k of its key head for itself.  The norm of a head and the int8 blocks need 256 columns
// together: every group stores its part of the result and adds 1 to a counter, and the group that finds that it is the last one of these 256 columns finishes them.  Nobody waits for another group.
// Local memory: q and all k [vector][token][128], their sums of squares [vector][token][8], v [thread][token][pair][8], [token][1 + pairs]: alpha and the betas, 16 bytes each, then one number for the whole group.
constexpr int gdn_step_slm(const GdnShape& s, int local, int M) { return M * ((1 + s.nh) * (kGdnKey * 4 + 32 + 16) + local * s.nh * 32) + 16; }
/// tokens per launch, so that a group's local memory stays below 64 KiB
constexpr int gdn_step_tokens(const GdnShape& s, int local) { const int n = 65536 / gdn_step_slm(s, local, 1); return n < 1 ? 1 : n < kGdnMaxStep ? n : kGdnMaxStep; }

/// W channels of all tokens after convolution and silu: use(m, the new value itself, the result).  H: rows read at once, at least M
template <int W, int H, class Fn> XE2_FN void gdn_filter(const GdnArgs& a, int ch, Fn&& use) {
    es::simd<float, W * (H + 4)> r; es::simd<float, W * 4> f;            // tokens -4 .. H - 1
    r.template select<W * H, 1>(W * 4) = ld_block<W, H>(gdn_x_plane(a), ch, 0);
    if (a.w) { r.template select<W * 4, 1>(0) = ld_block<W, 4>(gdn_old_plane(a), ch, (a.pos - 4) & (kGdnRing - 1)); f = ld_block<W, 4>(gdn_w_plane(a), ch, 0); }
    urange<H>([&](auto m) XE2_LAMBDA { if (m < a.M) {
        es::simd<float, W> x = r.template select<W, 1>(W * (m + 4)), y = x;
        if (a.w) { y = es::simd<float, W>(r.template select<W, 1>(W * (m + 1))) * es::simd<float, W>(f.template select<W, 1>(0)); urange<3>([&](auto i) XE2_LAMBDA { y = mul_add<W>(es::simd<float, W>(r.template select<W, 1>(W * (m + 2 + i))), es::simd<float, W>(f.template select<W, 1>(W * (i + 1))), y); }); }
        if (a.silu) y = silu_of<W>(y);
        use(m, x, y);
    } });
}
template <int H> XE2_FN void gdn_step_inputs(const GdnArgs& a, int lid, int h, int cb, int kh, bool owner, const GdnSlm& slm) {
    const GdnShape& s = a.s; const int N = 1 + s.nh, M = a.M; const uint32_t sums_at = (uint32_t) (N * M * kGdnKey * 4), val_at = sums_at + (uint32_t) (N * M * 32);
    auto fetch = [&](int ch) XE2_LAMBDA { pf_block<H>(gdn_x_plane(a), ch, 0); if (a.w) { pf_block<4>(gdn_old_plane(a), ch, (a.pos - 4) & (kGdnRing - 1)); pf_block<4>(gdn_w_plane(a), ch, 0); } };
    auto channel = [&](int j) XE2_LAMBDA { const int part = j >> 3; return (part ? gdn_k_channel(s, kh, part - 1) : gdn_q_channel(s, kh)) + (uint32_t) (j & 7) * 64; };
    for (int j = lid; j < N * 8; j += a.local) fetch((int) (channel(j) >> 2));
    for (int i = 0; i < s.nh; ++i) fetch((int) (gdn_v_channel(s, h, cb & ~1) >> 2) + i * s.v_sub);                   // together with the neighbour
    for (int j = lid; j < N * 8; j += a.local) {                         // 16 channels of q or of one k
        const int part = j >> 3, p = j & 7; const uint32_t c = channel(j);
        gdn_filter<16, H>(a, (int) (c >> 2), [&](int m, es::simd<float, 16> x, es::simd<float, 16> y) XE2_LAMBDA {
            slm.template store<float, 16>((uint32_t) (((part * M + m) * 8 + p) * 64), y);
            es::simd<float, 16> q = y * y; es::simd<float, 8> q8 = q.template select<8, 1>(0) + q.template select<8, 1>(8); es::simd<float, 4> q4 = q8.template select<4, 1>(0) + q8.template select<4, 1>(4);
            slm.template store<float, 1>(sums_at + (uint32_t) (((part * M + m) * 8 + p) * 4), es::simd<float, 1>((float) q4[0] + (float) q4[1] + ((float) q4[2] + (float) q4[3])));
            if (owner) { if (a.w) gdn_keep<16>(a, m, c, x); if (part) st<float, 16>(gdn_key(a, kh, (a.pos + m) & (kGdnRing - 1), part - 1) + p * 64, y); }                  // one group per key head stores what the state needs
        });
    }
    for (int i = 0; i < s.nh; ++i) { const uint32_t c = gdn_v_channel(s, h, cb) + (uint32_t) (i * s.v_sub * 4); gdn_filter<8, H>(a, (int) (c >> 2), [&](int m, es::simd<float, 8> x, es::simd<float, 8> y) XE2_LAMBDA { slm.template store<float, 8>(val_at + (uint32_t) (((lid * M + m) * s.nh + i) * 32), y); if (a.w) gdn_keep<8>(a, m, c, x); }); }
}
/// 1 / length of vector `part` of token m, times scale
XE2_FN float gdn_length(const GdnArgs& a, const GdnSlm& slm, int part, int m, float scale) {
    if (!a.unit) return scale;
    es::simd<float, 8> p = slm.template load<float, 8>((uint32_t) ((1 + a.s.nh) * a.M * kGdnKey * 4 + (part * a.M + m) * 32)); es::simd<float, 4> q = p.template select<4, 1>(0) + p.template select<4, 1>(4);
    es::simd<float, 1> r((float) q[0] + (float) q[1] + ((float) q[2] + (float) q[3]) + a.eps_unit); r = es::inv(es::simd<float, 1>(es::sqrt(r))); return (float) r[0] * scale;
}
template <Act T, Out3 O, bool Quant> XE2_FN void gdn_step_thread(const GdnArgs& a, int grp, int lid, const GdnSlm& slm) {
    const GdnShape& s = a.s; const int lb = log2_blocks(s), M = a.M, N = 1 + s.nh, D = s.Hv * s.Dv, id = grp * a.local + lid, h = id >> lb, cb = id & ((1 << lb) - 1), kh = gdn_kh(a, h);
    const uint32_t val_at = (uint32_t) (N * M * (kGdnKey * 4 + 32)), num_at = val_at + (uint32_t) (a.local * M * s.nh * 32), flag_at = num_at + (uint32_t) (M * N * 16);
    uint8_t *block = gdn_block(a, h, cb), *d0 = block + 4096, *alphas = a.state + gdn_alpha_at(s) + (size_t) h * kGdnRing * 4;
    gdn_fetch<Prefetch::L2>(a, h, cb);                                   // into L1 later: the inputs would push it out again
    const bool owner = (grp * a.local) == ((a.key_mod ? kh : kh * a.ratio) << lb);
    Cols S;                                                              // on its way from memory while q, k and v are made: in registers for up to 4 tokens, otherwise the rows need these registers
    if (M > 4) { urange<16>([&](auto i) XE2_LAMBDA { pf<Prefetch::L2, 64>(block + 256 * i); }); gdn_step_inputs<16>(a, lid, h, cb, kh, owner, slm); gdn_load(block, S); }
    else { gdn_load(block, S); gdn_step_inputs<4>(a, lid, h, cb, kh, owner, slm); }
    for (int m = lid; m < M; m += a.local) {                             // alpha and the betas
        es::simd<float, 1> alpha(1.0f); const uint8_t* b = reinterpret_cast<const uint8_t*>(a.b + (size_t) m * a.b_tok + (size_t) h * a.b_head);
        if (a.a) { es::simd<float, 1> g = ld_cached<float, 1>(reinterpret_cast<const uint8_t*>(a.a + (size_t) m * a.a_tok + (size_t) h * a.a_head)); g = es::exp2(gdn_log_alpha<1>(g, ld_cached<float, 1>(reinterpret_cast<const uint8_t*>(a.gain + h))[0], ld_cached<float, 1>(reinterpret_cast<const uint8_t*>(a.bias + h))[0])); alpha = g; }
        slm.template store<float, 1>(num_at + (uint32_t) (m * N * 16), alpha);
        for (int i = 0; i < s.nh; ++i) { es::simd<float, 1> g = ld_cached<float, 1>(b + (size_t) (i * a.b_sub) * 4); g = sigmoid_of<1>(g) * a.beta_scale; slm.template store<float, 1>(num_at + (uint32_t) ((m * N + 1 + i) * 16), g); }
        if (cb < a.local) st<float, 1>(alphas + ((a.pos + m) & (kGdnRing - 1)) * 4, alpha);
    }
    gdn_fetch<Prefetch::L1>(a, h, cb);
    es::barrier();
    gdn_replay(a, h, cb, S);
    if (a.fold) gdn_store(block, S);
    for (int m = 0; m < M; ++m) {
        const int slot = (a.pos + m) & (kGdnRing - 1); const uint32_t n = num_at + (uint32_t) (m * N * 16); const float alpha = slm.template load<float, 1>(n)[0];
        for (int i = 0; i < s.nh; ++i) {                                 // a real loop: unrolled, the compiler keeps several copies of S
            Key k = slm.wide((uint32_t) (((1 + i) * M + m) * kGdnKey * 4)); const float r = gdn_length(a, slm, 1 + i, m, a.k_scale); const Col8 v = slm.template load<float, 8>(val_at + (uint32_t) (((lid * M + m) * s.nh + i) * 32));
            Col8 w = gdn_dot(S, k) * r; if (i == 0) w = w * alpha;
            Col8 d = (v - w) * ((float) slm.template load<float, 1>(n + 16 + (uint32_t) i * 16)[0] * r);                    // k stays as it is, its length goes into d
            if (i == 0 && alpha != 1.0f) S = S * alpha;
            gdn_add(S, k, d); st<float, 8>(d0 + (size_t) (slot * s.nh + i) * 32, d);
        }
        Key q = slm.wide((uint32_t) (m * kGdnKey * 4)); const Col8 o = gdn_dot(S, q) * gdn_length(a, slm, 0, m, a.q_scale);
        sync::put<float, 8>(reinterpret_cast<uint8_t*>(a.out + (size_t) m * D + h * s.Dv + cb * kGdnCols), o);
    }
    if (a.commit) gdn_store(block, S);
    sync::fence_out(); es::barrier();
    const int unit = id >> 5, each = a.local == 16 ? 1 : 2, all = (s.Hv << lb) >> (a.local == 16 ? 4 : 3), left = all - (unit << each); uint32_t* count = reinterpret_cast<uint32_t*>(a.state + gdn_count_at(s)) + unit;                 // groups per 256 columns: 2 or 4
    if (lid == 0) { const uint32_t before = sync::add1(count); slm.template store<uint32_t, 4>(flag_at, es::simd<uint32_t, 4>(before)); }
    es::barrier();
    if ((int) slm.template load<uint32_t, 4>(flag_at)[0] + 1 != (left < 1 << each ? left : 1 << each)) return;
    if (lid == 0) sync::put<uint32_t, 1>(reinterpret_cast<uint8_t*>(count), es::simd<uint32_t, 1>(0u));
    sync::drop_l1();
    for (int m = lid; m < M; m += a.local) gdn_finish_thread<T, O, Quant>(a, m, unit);
}

/// threads per work-group: neighbours share the operands of their key head.  8 instead of 16 where that spreads the heads better over the cores
constexpr int gdn_local(const GdnShape& s, int cores) {
    const int all = s.Hv * gdn_blocks(s), big = gdn_blocks(s) < 16 ? gdn_blocks(s) : 16; if (big <= 8) return big;
    const int t16 = (all / 16 + cores - 1) / cores * 16, t8 = (all / 8 + cores - 1) / cores * 8; return t8 < t16 ? 8 : 16;
}
// ---------------------------------------------------------------------------------------------------- the convolution alone, in place
struct GdnConvArgs {
    float* x; int x_tok, M, C;         // [M][C], x_tok floats from one token to the next; C a multiple of 64
    const float* w; bool silu;         // [4][C], the oldest token's first
    float* ring; int pos;              // [32][C]: row t of the sequence is in slot t % 32.  Zeros at the start of a sequence
    int share = 0;                     // set by the launcher: gdn_conv_share(M)
};
constexpr int gdn_conv_width(int M) { const int n = (M + 7) / 8; return n < 16 ? n : 16; }                 // threads of a group: they share the tokens of 64 channels
constexpr int gdn_conv_share(int M) { const int n = gdn_conv_width(M); return (M + n - 1) / n; }          // tokens per thread
XE2_FN void gdn_conv_thread(const GdnConvArgs& a, int tile, int lid) {
    const int share = a.share, t0 = lid * share, t1 = t0 + share < a.M ? t0 + share : a.M; const size_t c = (size_t) tile * 64;
    auto row = [&](int t) XE2_LAMBDA { return t >= 0 ? a.x + (size_t) t * a.x_tok + c : a.ring + (size_t) ((a.pos + t) & (kGdnRing - 1)) * a.C + c; };
    es::simd<float, 192> before; const bool some = t0 < t1;              // the three rows before this thread's: another thread is going to overwrite them
    if (some) urange<3>([&](auto i) XE2_LAMBDA { before.template select<64, 1>(64 * i) = ld_cached<float, 64>(reinterpret_cast<const uint8_t*>(row(t0 - 3 + i))); });
    if (some) for (int t = t0 > a.M - 3 ? t0 : a.M - 3; t < t1; ++t) if (t >= 0) pf<Prefetch::L1, 64>(reinterpret_cast<const uint8_t*>(row(t)));
    es::barrier();
    if (!some) return;
    es::simd<float, 256> f, r;                                           // taps; the last four rows
    urange<4>([&](auto i) XE2_LAMBDA { f.template select<64, 1>(64 * i) = ld_cached<float, 64>(reinterpret_cast<const uint8_t*>(a.w + (size_t) i * a.C + c)); });
    r.template select<192, 1>(64) = before;
    for (int t = t0; t < t1; ++t) {
        if (t + 4 < t1) pf<Prefetch::L1, 64>(reinterpret_cast<const uint8_t*>(row(t + 4)));
        const es::simd<float, 64> x = ld_cached<float, 64>(reinterpret_cast<const uint8_t*>(row(t)));
        es::simd<float, 192> up = r.template select<192, 1>(64); r.template select<192, 1>(0) = up; r.template select<64, 1>(192) = x;
        es::simd<float, 64> y;
        urange<4>([&](auto i) XE2_LAMBDA { es::simd<float, 64> u = r.template select<64, 1>(64 * i), g = f.template select<64, 1>(64 * i); if constexpr (i == 0) y = u * g; else add_product<64>(y, u, g); });
        if (a.silu) y = silu_of<64>(y);
        if (t >= a.M - 3) st<float, 64>(reinterpret_cast<uint8_t*>(a.ring + (size_t) ((a.pos + t) & (kGdnRing - 1)) * a.C + c), x);
        st<float, 64>(reinterpret_cast<uint8_t*>(row(t)), y);
    }
}

}  // namespace strata::xe2
