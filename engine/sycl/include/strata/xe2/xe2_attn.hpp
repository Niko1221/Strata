// SPDX-License-Identifier: MIT
// xe2_attn.hpp - split-KV softmax attention on Xe2 (bmg-g21, bmg-g31) over a Q8_0 KV cache that is unpacked in registers.  One kernel for prefill and decode.
//
//   y[t][h] = sum_c softmax_c(scale * q[t][h] . K[g][c]) * V[g][c]        g = the KV head of head h; c = the cells token t may see, one range [lo, hi) per token
//
// Lanes.  One query row (token t, head h) is a SIMD lane, 16 lanes are a lane tile.  Prefill fills tiles with 16 tokens of one head, decode with the heads that
//   share a KV head, so each cell is loaded once for all of them.
// KV cache.  Per KV head, tiles of 16 cells, 17 * D bytes (the size of Q8_0), K and V alike: fp16 scale[D / 32][16 cells], then per 32 dimensions 512 bytes:
//       K: int8 [16 cells][32 dimensions]                    V: int8 [32 dimensions][16 cells]
//   K is the activation operand of a DPAS whose weights are 16 queries, V^T the one whose weights are the probabilities of 16 queries.  So max, exp and sum of
//   the softmax run down the registers, 16 queries at a time, without a horizontal operation.
//
// A work-group takes 16 * L lanes and a range of cells, in rounds of CR cells:
//   1. each thread: scores of CB cells for LT lane tiles, their maximum goes to SLM                                              barrier
//   2. reference = largest score so far; p = 2^(score - reference + 15) to SLM                                                   barrier
//   3. each thread: DV dimensions of sum p * V for LV lane tiles over 1/S of the round's cells; the sums stay in registers       barrier
//   Queries are 16-bit integers, one scale per 32 dimensions, as a high and a low byte: two int8 DPAS per 32 dimensions (Mode::fastest: 8 bits, one).
//   p times the scale of its V block is rounded to fp16 for the DPAS.  Mode::exact adds a second fp16 number, the rounding error, and a second DPAS.
//   When the reference grows, the sums are multiplied by 2^(old - new).  Every p is at most 2^15, and V scales are normalized to at most 1, so the fp16 range
//   covers 2^-29 .. 1 relative to the largest probability.  Smaller ones do not matter, so it does not matter either how the GPU treats fp16 subnormals.
// Split KV.  Long contexts are cut into `splits` ranges.  Each work-group leaves (reference, sum of p, sums); the group that finishes last merges them in the
//   same launch.
#pragma once
#include "xe2_core.hpp"

namespace strata::xe2 {

enum class Mode : int { exact = 0, fast = 1, fastest = 2 };   // matrix instructions per 16 lanes x 16 cells x 32 dimensions, K + V: 4 + 8, 4 + 4, 2 + 4
enum class Order : int { tokens_first = 0, heads_first = 1 }; // what a lane tile holds: 16 tokens of a head (prefill), or the heads of a token (decode)

struct AttnArgs {
    const float* q;          // [M][H][D], position embedding already applied
    const uint8_t* k;        // KV cache, kv_bytes(HKV, D, cap) each.  Zero them once when allocated: cells never written must have scale 0
    const uint8_t* v;
    const float* vmax;       // [HKV] upper bound of the V scales, kept by kv_append
    const int32_t* win;      // [M][2] cells [lo, hi) that token t may see
    float* y;                // [M][H][D]
    uint8_t* part;           // attn_part_bytes(...) if splits > 1
    int32_t* done;           // [HKV * lane groups] zero before the first launch; every launch leaves them zero
    int M, H, HKV, cap;      // H % HKV == 0; cap = cells the cache was allocated for
    float scale;             // usually 1 / sqrt(D)
    int splits;
    Order order;
};

// ---------------------------------------------------------------------------------------------------- sizes and lanes (plain C++)
constexpr size_t kv_tile_bytes(int D) { return (size_t) 17 * D; }
constexpr size_t kv_head_stride(int D, int cap) { return (size_t) (pad_to(cap, 64) / 16) * kv_tile_bytes(D); }          // whole score blocks, so none reads past the end
constexpr size_t kv_bytes(int HKV, int D, int cap) { return HKV * kv_head_stride(D, cap); }
constexpr int lane_tiles(const AttnArgs& a) { return a.order == Order::tokens_first ? a.H / a.HKV * ((a.M + 15) / 16) : (a.H / a.HKV * a.M + 15) / 16; }       // per KV head
constexpr int lane_groups(const AttnArgs& a, int L) { return (lane_tiles(a) + L - 1) / L; }                                                                       // per KV head
constexpr size_t part_stride(int D) { return (size_t) (D + 2) * 64; }                                      // one split of one lane tile: reference, sum of p, sums
constexpr size_t attn_part_bytes(const AttnArgs& a, int L, int D) { return (size_t) a.HKV * lane_groups(a, L) * L * a.splits * part_stride(D); }
/// The 16 lanes of a lane tile: head within the KV head's group, and token, or -1 if the lane is not used.  One division for the first lane, then steps.
struct Lanes {
    int token, head, hg, M; bool tokens_first;
    constexpr Lanes(const AttnArgs& a, int tile) : token(0), head(0), hg(a.H / a.HKV), M(a.M), tokens_first(a.order == Order::tokens_first) {
        const int n = tokens_first ? pad_to(M, 16) / 16 : hg, x = tokens_first ? tile : 16 * tile, d = x / n, r = x - d * n;
        token = tokens_first ? 16 * r : d; head = tokens_first ? d : r;
    }
    constexpr int tok() const { return token < M && head < hg ? token : -1; }
    constexpr void step() { if (tokens_first) ++token; else if (++head == hg) { head = 0; ++token; } }
};
// place of (cell, dimension) in a tile
constexpr size_t kv_at_scale(int c, int j) { return (size_t) (j / 32) * 32 + c % 16 * 2; }
constexpr size_t k_at(int D, int c, int j) { return (size_t) D + j / 32 * 512 + c % 16 * 32 + j % 32; }
constexpr size_t v_at(int D, int c, int j) { return (size_t) D + j / 32 * 512 + j % 32 * 16 + c % 16; }
/// Q8_0 row of D values (34-byte blocks) -> cell c of a KV head.  For tests and for loading a saved cache; kv_append is the GPU version.
inline void kv_put_q8_0(uint8_t* head, int D, int c, const uint8_t* row, bool is_v) {
    uint8_t* t = head + (size_t) (c / 16) * kv_tile_bytes(D);
    for (int j = 0; j < D; ++j) {
        const uint8_t* b = row + j / 32 * 34;
        if (j % 32 == 0) std::memcpy(t + kv_at_scale(c, j), b, 2);
        t[is_v ? v_at(D, c, j) : k_at(D, c, j)] = b[2 + j % 32];
    }
}

/// W threads of a group, L lane tiles.  Score step: LT lane tiles x CB cells per thread.  Value step: LV lane tiles x DV dimensions per thread.
template <int D_, int W_, int L_, int LT_, int CB_, int LV_, int DV_, Mode M_> struct AttnCfg {
    static constexpr int D = D_, W = W_, L = L_, LT = LT_, CB = CB_, LV = LV_, DV = DV_;
    static constexpr Mode mode = M_;
    static constexpr bool Q16 = M_ != Mode::fastest, SPLIT = M_ == Mode::exact;     // 16-bit queries; p as two fp16 numbers
    static constexpr int NB = W * LT / L, CR = NB * CB;                             // cell blocks and cells per round
    static constexpr int VT = L / LV * (D / DV), S = W / VT;                        // value tasks, and threads that share one of them
    static_assert(W % (L / LT) == 0 && L % LT == 0 && L % LV == 0 && D % DV == 0 && W % VT == 0 && (S & (S - 1)) == 0 && CB % 8 == 0 && CR % 64 == 0 && NB % 4 == 0);
    // shared local memory
    static constexpr int QS = Q16 ? 1024 : 512, QB = D / 32 * (QS + 64);            // queries of one lane tile: 32 dimensions, all of them with scales
    static constexpr int PC = SPLIT ? 64 : 32;                                      // p of one cell: fp32, or fp16 with two cells interleaved
    static constexpr int P = 0, PB = CR * L * PC, MAX = P + PB, SUM = MAX + NB * L * 64, REF = SUM + NB * L * 64, QRY = REF + L * 64, WIN = QRY + L * QB, CNT = WIN + L * 16, SLM = CNT + 64;
    static_assert(SLM <= 128 * 1024, "at most 128 KiB of shared local memory");
};

// ---------------------------------------------------------------------------------------------------- helpers: device, or host model
constexpr float kNone = -1e30f, kMasked = -2e30f;            // reference before the first visible cell; score of a cell the token may not see
#if defined(STRATA_XE2_HOST_MODEL)
template <int N> XE2_FN es::simd<uint16_t, N> f32_to_fp16(es::simd<float, N> f) { return es::hf_from_f32(f); }
template <int N> XE2_FN es::simd<uint16_t, N> mul_fp16(es::simd<uint16_t, N> a, es::simd<uint16_t, N> b) { return es::hf_mul(a, b); }
template <int R> XE2_FN es::simd<float, 16 * R> dpas_attn(es::simd<float, 16 * R> acc, es::simd<uint32_t, 128> w, es::simd<uint16_t, 16 * R> a) { return es::dpas_hf_any<R>(acc, w, a); }
template <int N> XE2_FN es::simd<float, N> fp16_to_f32_fast(es::simd<uint16_t, N> h) { return es::f32_from_hf(h); }
template <int DW> XE2_FN es::simd<uint32_t, DW> slm_ld(uint32_t off) { return es::slm_block_load<uint32_t, DW>(off); }
template <int DW> XE2_FN void slm_st(uint32_t off, es::simd<uint32_t, DW> v) { es::slm_block_store<uint32_t, DW>(off, v); }
template <class T, int N> XE2_FN es::simd<T, N> ld_shared(const uint8_t* p) { return ld_stream<T, N, 4>(p); }
template <class T, int N> XE2_FN void st_shared(uint8_t* p, es::simd<T, N> v) { st<T, N>(p, v); }
XE2_FN void fence_shared() { std::atomic_thread_fence(std::memory_order_seq_cst); }
XE2_FN int fetch_inc(int32_t* p) { es::check_access(p, 4, 4, 4); return std::atomic_ref<int32_t>(*p).fetch_add(1); }
XE2_FN void fetch_umax(uint32_t* p, uint32_t v) { es::check_access(p, 4, 4, 4); std::atomic_ref<uint32_t> r(*p); uint32_t o = r.load(); while (o < v && !r.compare_exchange_weak(o, v)) {} }
XE2_FN void st_u16(uint8_t* p, uint16_t v) { es::check_access(p, 2, 2, 2); std::memcpy(p, &v, 2); }
#else
template <int N> XE2_FN es::simd<uint16_t, N> f32_to_fp16(es::simd<float, N> f) { es::simd<sycl::half, N> h = f; return es::simd<uint16_t, N>(h.template bit_cast_view<uint16_t>()); }
template <int N> XE2_FN es::simd<uint16_t, N> mul_fp16(es::simd<uint16_t, N> a, es::simd<uint16_t, N> b) {
    es::simd<sycl::half, N> r = es::simd<sycl::half, N>(a.template bit_cast_view<sycl::half>()) * es::simd<sycl::half, N>(b.template bit_cast_view<sycl::half>());
    return es::simd<uint16_t, N>(r.template bit_cast_view<uint16_t>());
}
template <int R> XE2_FN es::simd<float, 16 * R> dpas_attn(es::simd<float, 16 * R> acc, es::simd<uint32_t, 128> w, es::simd<uint16_t, 16 * R> a) { return dpas_fp16<R>(acc, w, a); }
/// the hardware conversion; it may flush subnormals, which only matters where fp16_to_f32 is used
template <int N> XE2_FN es::simd<float, N> fp16_to_f32_fast(es::simd<uint16_t, N> h) { return es::simd<float, N>(es::simd<sycl::half, N>(h.template bit_cast_view<sycl::half>())); }
template <int DW> XE2_FN es::simd<uint32_t, DW> slm_ld(uint32_t off) { return es::slm_block_load<uint32_t, DW>(off, sx::properties{es::alignment<16>}); }
template <int DW> XE2_FN void slm_st(uint32_t off, es::simd<uint32_t, DW> v) { es::slm_block_store<uint32_t, DW>(off, v, sx::properties{es::alignment<16>}); }
/// data that work-groups on other cores write or read: past L1, in the device cache
template <class T, int N> XE2_FN es::simd<T, N> ld_shared(const uint8_t* p) {
    constexpr sx::properties h{es::cache_hint_L1<es::cache_hint::uncached>, es::cache_hint_L2<es::cache_hint::cached>, es::alignment<4>};
    return es::block_load<T, N>(reinterpret_cast<const T*>(p), h);
}
template <class T, int N> XE2_FN void st_shared(uint8_t* p, es::simd<T, N> v) {
    constexpr sx::properties h{es::cache_hint_L1<es::cache_hint::uncached>, es::cache_hint_L2<es::cache_hint::write_back>, es::alignment<4>};
    es::block_store<T, N>(reinterpret_cast<T*>(p), v, h);
}
XE2_FN void fence_shared() { es::fence<es::memory_kind::global, es::fence_flush_op::none, es::fence_scope::gpu>(); }
XE2_FN int fetch_inc(int32_t* p) { return es::atomic_update<es::atomic_op::inc, int32_t, 1>(p, es::simd<uint32_t, 1>(0u))[0]; }
XE2_FN void fetch_umax(uint32_t* p, uint32_t v) { es::atomic_update<es::atomic_op::umax, uint32_t, 1>(p, es::simd<uint32_t, 1>(0u), es::simd<uint32_t, 1>(v)); }
XE2_FN void st_u16(uint8_t* p, uint16_t v) { *reinterpret_cast<uint16_t*>(p) = v; }
#endif

/// N floats or dwords from or to SLM in messages of at most 256 bytes
template <int DW> XE2_FN es::simd<uint32_t, DW> slm_run(uint32_t off) {
    if constexpr (DW <= 64) return slm_ld<DW>(off);
    else { es::simd<uint32_t, DW> r; urange<DW / 64>([&](auto i) XE2_LAMBDA { r.template select<64, 1>(64 * i) = slm_ld<64>(off + 256 * i); }); return r; }
}
template <int DW> XE2_FN void slm_put(uint32_t off, es::simd<uint32_t, DW> v) {
    if constexpr (DW <= 64) slm_st<DW>(off, v);
    else urange<DW / 64>([&](auto i) XE2_LAMBDA { slm_st<64>(off + 256 * i, es::simd<uint32_t, 64>(v.template select<64, 1>(64 * i))); });
}
template <int N> XE2_FN es::simd<float, N> slm_f32(uint32_t off) { es::simd<uint32_t, N> r = slm_run<N>(off); return es::simd<float, N>(r.template bit_cast_view<float>()); }
template <int N> XE2_FN void slm_put_f32(uint32_t off, es::simd<float, N> v) { slm_put<N>(off, es::simd<uint32_t, N>(v.template bit_cast_view<uint32_t>())); }

/// int8 -> fp16 for operands whose rows are 16 values: 1536 + q is exact in fp16
template <int N> XE2_FN es::simd<uint16_t, N> int8_to_fp16_regs(es::simd<int8_t, N> q) {
    es::simd<int16_t, N> v = q;
    return sub_fp16<N>(es::simd<uint16_t, N>(es::simd<int16_t, N>(v + (int16_t) 0x6600)), es::simd<uint16_t, N>((uint16_t) 0x6600));
}
template <int N> XE2_FN void raise(es::simd<float, N>& m, es::simd<float, N> v) { m.merge(v, m < v); }

// ---------------------------------------------------------------------------------------------------- step 0: queries of 16 lanes x 32 dimensions -> DPAS weights in SLM
template <class C> XE2_FN void attn_pack_queries(const AttnArgs& a, int g, int tile, int lt, int b) {
    es::simd<uint32_t, C::QS / 4> w(0u);                        // [8 x 4 dimensions][lane]: high bytes, then low bytes; or the 8-bit values
    es::simd<float, 16> dq(0.0f);
    constexpr float top = C::Q16 ? 32767.0f : 127.0f;
    const float qs = a.scale * 1.44269504f;                     // scores in powers of two
    Lanes n(a, tile);
    urange<16>([&](auto i) XE2_LAMBDA {
        if (n.tok() >= 0) {
            es::simd<float, 32> x = ld_cached<float, 32>(reinterpret_cast<const uint8_t*>(a.q + ((size_t) n.token * a.H + g * n.hg + n.head) * C::D + b * 32));
            const float amax = es::hmax<float>(es::simd<float, 32>(es::abs(x)));
            es::simd<float, 1> d(amax * (1.0f / top)), id(0.0f);
            if (amax > 1e-30f) id = es::inv(d); else d = 0.0f;
            es::simd<int, 32> q = es::rnde<float>(es::simd<float, 32>(x * (float) id[0]));
            if constexpr (C::Q16) {
                es::simd<int8_t, 32> hi = es::simd<int, 32>(q >> 8); es::simd<uint8_t, 32> lo = es::simd<int, 32>(q & 255);
                w.template select<8, 16>(i) = hi.template bit_cast_view<uint32_t>();
                w.template select<8, 16>(128 + i) = lo.template bit_cast_view<uint32_t>();
            } else {
                es::simd<int8_t, 32> qb = q;
                w.template select<8, 16>(i) = qb.template bit_cast_view<uint32_t>();
            }
            dq.template select<1, 1>(i) = es::simd<float, 1>(d * qs);
        }
        n.step();
    });
    const uint32_t at = C::QRY + lt * C::QB;
    slm_put<C::QS / 4>(at + b * C::QS, w);
    slm_put_f32<16>(at + C::D / 32 * C::QS + b * 64, dq);
}

/// what the lanes of LT lane tiles may see.  Unused lanes see everything, so they never cause masking.
template <int LT> struct Windows { es::simd<int, 16 * LT> lo, hi; int first, last, lo_max, hi_min; };
template <int LT> XE2_FN Windows<LT> lane_windows(const AttnArgs& a, int tile) {
    Windows<LT> w; w.lo = 0; w.hi = 0x7FFFFFFF; w.first = 0x7FFFFFFF; w.last = 0; w.lo_max = 0; w.hi_min = 0x7FFFFFFF;
    Lanes n(a, tile);
    urange<16 * LT>([&](auto i) XE2_LAMBDA {
        if constexpr (i == 16) n = Lanes(a, tile + 1);
        if (n.tok() >= 0) {
            es::simd<int, 2> r = ld_cached<int, 2>(reinterpret_cast<const uint8_t*>(a.win + 2 * (size_t) n.token));
            const int lo = r[0], hi = r[1];
            w.lo.template select<1, 1>(i) = lo; w.hi.template select<1, 1>(i) = hi;
            w.lo_max = lo > w.lo_max ? lo : w.lo_max; w.hi_min = hi < w.hi_min ? hi : w.hi_min;
            if (lo < hi) { w.first = lo < w.first ? lo : w.first; w.last = hi > w.last ? hi : w.last; }
        }
        n.step();
    });
    return w;
}

// ---------------------------------------------------------------------------------------------------- step 1: scores [cell][lane] of CB cells
/// cells c .. c + CB - 1 (c % CB == 0 or c % 16 == 0) against lane tiles lt .. lt + LT - 1 of the group.  Reads each K byte once.
template <class C> XE2_FN void attn_scores(es::simd<float, 16 * C::LT * C::CB>& s, const uint8_t* k, int c, int lt) {
    constexpr int LT = C::LT, OC = C::CB / 8;                   // octets of cells: one DPAS each
    s = 0.0f;
    for (int b = 0; b < C::D / 32; ++b) {
        constexpr int QW = C::QS / 4;                           // dwords of 16 lanes x 32 dimensions
        es::simd<uint32_t, LT * QW> qw; es::simd<float, 16 * LT> dq;
        urange<LT>([&](auto t) XE2_LAMBDA {
            const uint32_t at = C::QRY + (lt + t) * C::QB;
            qw.template select<QW, 1>(QW * t) = slm_run<QW>(at + b * C::QS);
            dq.template select<16, 1>(16 * t) = slm_f32<16>(at + C::D / 32 * C::QS + b * 64);
        });
        es::simd<float, 8 * OC> sk;                             // one scale per cell
        es::simd<uint32_t, 64 * OC> raw;
        const uint8_t* tile = k + (size_t) (c / 16) * kv_tile_bytes(C::D);
        const int half = c % 16 / 8;                            // only blocks of 8 cells start inside a tile
        urange<OC>([&](auto o) XE2_LAMBDA {
            const uint8_t* t = tile + (size_t) ((half + o) / 2) * kv_tile_bytes(C::D); const int e = (half + o) % 2;
            es::simd<uint32_t, 4> d = ld_cached<uint32_t, 4>(t + b * 32 + e * 16);
            sk.template select<8, 1>(8 * o) = fp16_to_f32<8>(es::simd<uint16_t, 8>(d.template bit_cast_view<uint16_t>()));
            raw.template select<64, 1>(64 * o) = ld_run<64, C::LT == C::L>(t + C::D + b * 512 + e * 256);        // streaming if this thread is the only reader
        });
        urange<OC>([&](auto o) XE2_LAMBDA {
            es::simd<uint32_t, 64> r = raw.template select<64, 1>(64 * o);
            es::simd<int8_t, 256> cells = r.template bit_cast_view<int8_t>();
            urange<LT>([&](auto t) XE2_LAMBDA {
                es::simd<float, 16> dt = dq.template select<16, 1>(16 * t);
                if constexpr (C::Q16) {                         // exact in int32; the conversion rounds to 24 bits
                    es::simd<int, 128> z = dpas<WP::s8, 8, 128>(es::simd<int, 128>(0), es::simd<uint32_t, 128>(qw.template select<128, 1>(QW * t)), cells);
                    z = dpas<WP::u8, 8, 128>(es::simd<int, 128>(z << 8), es::simd<uint32_t, 128>(qw.template select<128, 1>(QW * t + 128)), cells);
                    es::simd<float, 128> y = z;
                    urange<8>([&](auto i) XE2_LAMBDA { const float d = sk[8 * o + i]; s.template select<16, 1>(16 * (LT * (8 * o + i) + t)) += es::simd<float, 16>(es::simd<float, 16>(y.template select<16, 1>(16 * i)) * dt) * d; });
                } else {
                    es::simd<int, 128> z = dpas<WP::s8, 8, 128>(es::simd<int, 128>(kBiasBits), es::simd<uint32_t, 128>(qw.template select<128, 1>(QW * t)), cells);
                    es::simd<float, 128> y = z.template bit_cast_view<float>();
                    urange<8>([&](auto i) XE2_LAMBDA {
                        const float d = sk[8 * o + i];
                        s.template select<16, 1>(16 * (LT * (8 * o + i) + t)) += mul_add<16>(y.template select<16, 1>(16 * i), es::simd<float, 16>(d), es::simd<float, 16>(d * -kBias)) * dt;
                    });
                }
            });
        });
    }
}

// ---------------------------------------------------------------------------------------------------- step 3: DV dimensions of sum p * V
/// largest power of two times which the biggest V scale is still at most 1, its fp16 bits, and its inverse
struct VNorm { float up, down; uint16_t up16; };
XE2_FN VNorm attn_vnorm(const AttnArgs& a, int g) {
    es::simd<uint32_t, 1> m = ld_cached<uint32_t, 1>(reinterpret_cast<const uint8_t*>(a.vmax + g));
    int n = 126 - (int) ((uint32_t) m[0] >> 23);                // vmax < 2^-n
    n = n > 14 ? 14 : n < -14 ? -14 : n;
    es::simd<uint32_t, 2> d; d.template select<1, 1>(0) = (uint32_t) (127 + n) << 23; d.template select<1, 1>(1) = (uint32_t) (127 - n) << 23;
    es::simd<float, 2> f = d.template bit_cast_view<float>();
    return {(float) f[0], (float) f[1], (uint16_t) ((n + 15) << 10)};
}
/// 16 cells whose probabilities are in SLM at row `cr` of the round
template <class C> XE2_FN void attn_values(es::simd<float, 16 * C::DV * C::LV>& acc, const uint8_t* tile, int cr, int lv, int dv0, const VNorm& vn) {
    constexpr int B = C::DV < 32 ? C::DV : 32;                  // dimensions that share a scale
    es::simd<uint32_t, C::DV * 4> raw;
    urange<C::DV / 16>([&](auto i) XE2_LAMBDA { raw.template select<64, 1>(64 * i) = ld_run<64, C::LV == C::L>(tile + C::D + dv0 / 32 * 512 + dv0 % 32 * 16 + 256 * i); });
    es::simd<uint32_t, C::DV / B * 8> sc = ld_cached<uint32_t, C::DV / B * 8>(tile + dv0 / 32 * 32);
    es::simd<uint16_t, 16 * C::DV> vt = int8_to_fp16_regs<16 * C::DV>(es::simd<int8_t, 16 * C::DV>(raw.template bit_cast_view<int8_t>()));
    auto mac = [&](auto at, auto row, es::simd<uint32_t, 128>& w) XE2_LAMBDA {        // 8 dimensions: acc[at ..] += V rows * w
        es::simd<float, 128> y = acc.template select<128, 1>(at);
        acc.template select<128, 1>(at) = dpas_attn<8>(y, w, es::simd<uint16_t, 128>(vt.template select<128, 1>(16 * row)));
    };
    if constexpr (C::SPLIT) {
        es::simd<float, C::DV / B * 16> sv = fp16_to_f32<C::DV / B * 16>(es::simd<uint16_t, C::DV / B * 16>(sc.template bit_cast_view<uint16_t>())) * vn.up;
        urange<C::LV>([&](auto t) XE2_LAMBDA {
            es::simd<float, 256> p = slm_f32<256>(C::P + ((lv + t) * C::CR + cr) * 64);
            urange<C::DV / B>([&](auto b) XE2_LAMBDA {
                es::simd<uint32_t, 128> hi, lo;                 // [cell pair][lane][2 cells]
                urange<16>([&](auto i) XE2_LAMBDA {
                    const float d = sv[16 * b + i];
                    es::simd<float, 16> x = es::simd<float, 16>(p.template select<16, 1>(16 * i)) * d;
                    es::simd<uint16_t, 16> h = f32_to_fp16<16>(x);
                    hi.template bit_cast_view<uint16_t>().template select<16, 2>(i / 2 * 32 + i % 2) = h;
                    lo.template bit_cast_view<uint16_t>().template select<16, 2>(i / 2 * 32 + i % 2) = f32_to_fp16<16>(es::simd<float, 16>(x - fp16_to_f32_fast<16>(h)));
                });
                urange<B / 8>([&](auto e) XE2_LAMBDA {
                    constexpr int row = b * B + 8 * e;
                    mac(std::integral_constant<int, 16 * (t * C::DV + row)>{}, std::integral_constant<int, row>{}, hi);
                    mac(std::integral_constant<int, 16 * (t * C::DV + row)>{}, std::integral_constant<int, row>{}, lo);
                });
            });
        });
    } else {
        es::simd<uint16_t, C::DV / B * 16> sv = mul_fp16<C::DV / B * 16>(es::simd<uint16_t, C::DV / B * 16>(sc.template bit_cast_view<uint16_t>()), es::simd<uint16_t, C::DV / B * 16>(vn.up16));
        urange<C::LV>([&](auto t) XE2_LAMBDA {
            es::simd<uint32_t, 128> p = slm_run<128>(C::P + ((lv + t) * C::CR + cr) * 32);
            urange<C::DV / B>([&](auto b) XE2_LAMBDA {
                es::simd<uint32_t, 128> ps;                     // [cell pair][lane][2 cells]: p times the scale of its cell
                es::simd<uint32_t, 8> pair = sv.template bit_cast_view<uint32_t>().template select<8, 1>(8 * b);
                urange<8>([&](auto i) XE2_LAMBDA {
                    es::simd<uint32_t, 16> pi = p.template select<16, 1>(16 * i), two = es::simd<uint32_t, 16>((uint32_t) pair[i]);
                    es::simd<uint16_t, 32> x = mul_fp16<32>(es::simd<uint16_t, 32>(pi.template bit_cast_view<uint16_t>()), es::simd<uint16_t, 32>(two.template bit_cast_view<uint16_t>()));
                    ps.template select<16, 1>(16 * i) = x.template bit_cast_view<uint32_t>();
                });
                urange<B / 8>([&](auto e) XE2_LAMBDA {
                    constexpr int row = b * B + 8 * e;
                    mac(std::integral_constant<int, 16 * (t * C::DV + row)>{}, std::integral_constant<int, row>{}, ps);
                });
            });
        });
    }
}

// ---------------------------------------------------------------------------------------------------- output and the merge of a split context
/// sums [DV dimensions][16 lanes] of a lane tile -> y
template <int D, int DV> XE2_FN void attn_emit(const AttnArgs& a, int g, int tile, int dv0, es::simd<float, 16 * DV> acc, es::simd<float, 16> norm) {
    Lanes n(a, tile);
    urange<16>([&](auto i) XE2_LAMBDA {
        if (n.tok() >= 0) {
            es::simd<float, DV> r = acc.template select<DV, 16>(i);
            const float f = norm[i];
            st<float, DV>(reinterpret_cast<uint8_t*>(a.y + ((size_t) n.token * a.H + g * n.hg + n.head) * D + dv0), es::simd<float, DV>(r * f));
        }
        n.step();
    });
}
/// 1 / sum, or 0 for lanes that saw no cell; f undoes the normalization of the V scales
XE2_FN es::simd<float, 16> attn_norm(es::simd<float, 16> sum, float f) {
    es::simd<float, 16> n(0.0f), one = es::simd<float, 16>(es::inv(sum) * f);
    n.merge(one, es::simd<float, 16>(0.0f) < sum);
    return n;
}
XE2_FN uint8_t* part_ptr(const AttnArgs& a, int D, int L, int g, int tile, int split) {
    return a.part + ((size_t) (g * lane_groups(a, L) * L + tile) * a.splits + split) * part_stride(D);
}
template <int D, int L> XE2_FN void attn_merge_unit(const AttnArgs& a, int g, int tile, int b, float down) {
    es::simd<float, 16> ref(kNone), sum(0.0f);
    for (int s = 0; s < a.splits; ++s) raise<16>(ref, ld_shared<float, 16>(part_ptr(a, D, L, g, tile, s)));
    es::simd<float, 512> acc(0.0f);
    for (int s = 0; s < a.splits; ++s) {
        const uint8_t* p = part_ptr(a, D, L, g, tile, s);
        es::simd<float, 32> h = ld_shared<float, 32>(p);
        es::simd<float, 16> f = es::exp2(es::simd<float, 16>(es::simd<float, 16>(h.template select<16, 1>(0)) - ref));
        sum += es::simd<float, 16>(h.template select<16, 1>(16)) * f;
        urange<8>([&](auto i) XE2_LAMBDA {
            es::simd<float, 64> x = ld_shared<float, 64>(p + 128 + b * 2048 + 256 * i);
            urange<4>([&](auto j) XE2_LAMBDA { acc.template select<16, 1>(64 * i + 16 * j) += es::simd<float, 16>(x.template select<16, 1>(16 * j)) * f; });
        });
    }
    attn_emit<D, 32>(a, g, tile, b * 32, acc, attn_norm(sum, down));
}

// ---------------------------------------------------------------------------------------------------- the kernel
template <class C> constexpr int attn_groups(const AttnArgs& a) { return a.HKV * lane_groups(a, C::L) * a.splits; }
/// thread `id` of the W threads of work-group `wg`.  Launch attn_groups<C>(a) * C::W threads; the kernel must call slm_init<C::SLM>() first.
template <class C> XE2_FN void attn_thread(const AttnArgs& a, int wg, int id) {
    constexpr int D = C::D, W = C::W, L = C::L, LT = C::LT, CB = C::CB, LV = C::LV, DV = C::DV;
    const int nlg = lane_groups(a, L), lg = wg % nlg, split = wg / nlg % a.splits, g = wg / nlg / a.splits;       // lane groups of the same cells run side by side
    const int tile0 = lg * L;
    for (int u = id; u < L * (D / 32); u += W) attn_pack_queries<C>(a, g, tile0 + u / (D / 32), u / (D / 32), u % (D / 32));
    const int kt = id / C::NB, kb = id % C::NB;                 // score step: lane tiles kt * LT .., cell block kb
    Windows<LT> w = lane_windows<LT>(a, tile0 + kt * LT);
    if (kb == 0) { es::simd<int, 4> r(0); r.template select<1, 1>(0) = w.first; r.template select<1, 1>(1) = w.last; slm_put<4>(C::WIN + kt * 16, es::simd<uint32_t, 4>(r.template bit_cast_view<uint32_t>())); }
    es::barrier();
    int first = 0x7FFFFFFF, last = 0;
    for (int t = 0; t < L / LT; ++t) {
        es::simd<uint32_t, 4> r = slm_run<4>(C::WIN + t * 16);
        const int lo = (int) (uint32_t) r[0], hi = (int) (uint32_t) r[1];
        first = lo < first ? lo : first; last = hi > last ? hi : last;
    }
    const int t0 = first < last ? first / 64 : 0, nt = first < last ? (last + 63) / 64 - t0 : 0;                  // the range in steps of 64 cells
    const int c0 = (t0 + (int) ((int64_t) nt * split / a.splits)) * 64, c1 = (t0 + (int) ((int64_t) nt * (split + 1) / a.splits)) * 64;
    const uint8_t* k = a.k + (size_t) g * kv_head_stride(D, a.cap);
    const uint8_t* v = a.v + (size_t) g * kv_head_stride(D, a.cap);
    const int s = id / C::VT, vt = id % C::VT, dv0 = vt % (D / DV) * DV, lv = vt / (D / DV) * LV;                 // value step: dimensions dv0 .., lane tiles lv .., share s
    const VNorm vn = attn_vnorm(a, g);

    es::simd<float, 16 * LT> kref(kNone);
    es::simd<float, 16 * LV> vref(kNone), sum(0.0f);
    es::simd<float, 16 * DV * LV> acc(0.0f);
    for (int c = c0; c < c1; c += C::CR) {
        const int nc = c1 - c < C::CR ? c1 - c : C::CR, nb = (nc + CB - 1) / CB;
        {
            es::simd<float, 16 * LT * CB> sc;
            es::simd<float, 16 * LT> top(kMasked);
            const int at = c + kb * CB;
            if (kb < nb) {
                attn_scores<C>(sc, k, at, kt * LT);
                if (at < w.lo_max || at + CB > w.hi_min)
                    urange<CB>([&](auto i) XE2_LAMBDA {
                        es::simd<int, 16 * LT> cell(at + i);
                        es::simd<float, 16 * LT> x = sc.template select<16 * LT, 1>(16 * LT * i), no(kMasked);
                        x.merge(no, cell < w.lo);
                        no.merge(x, cell < w.hi);
                        sc.template select<16 * LT, 1>(16 * LT * i) = no;
                    });
                urange<CB>([&](auto i) XE2_LAMBDA { raise<16 * LT>(top, es::simd<float, 16 * LT>(sc.template select<16 * LT, 1>(16 * LT * i))); });
            }
            urange<LT>([&](auto t) XE2_LAMBDA { slm_put_f32<16>(C::MAX + ((kt * LT + t) * C::NB + kb) * 64, es::simd<float, 16>(top.template select<16, 1>(16 * t))); });
            es::barrier();
            urange<LT>([&](auto t) XE2_LAMBDA {
                es::simd<float, 16> r = kref.template select<16, 1>(16 * t);
                urange<C::NB / 4>([&](auto j) XE2_LAMBDA {      // all blocks: the ones past the range hold kMasked
                    es::simd<float, 64> x = slm_f32<64>(C::MAX + ((kt * LT + t) * C::NB + 4 * j) * 64);
                    urange<4>([&](auto i) XE2_LAMBDA { raise<16>(r, es::simd<float, 16>(x.template select<16, 1>(16 * i))); });
                });
                kref.template select<16, 1>(16 * t) = r;
            });
            if (kb == 0) urange<LT>([&](auto t) XE2_LAMBDA { slm_put_f32<16>(C::REF + (kt * LT + t) * 64, es::simd<float, 16>(kref.template select<16, 1>(16 * t))); });
            es::simd<float, 16 * LT> total(0.0f);
            if (kb < nb) {
                es::simd<float, 16 * LT> bias = es::simd<float, 16 * LT>(kref * -1.0f) + 15.0f;
                es::simd<uint32_t, C::PC / 4 * CB * LT> pw;     // [lane tile][cell][lane] fp32, or [lane tile][cell pair][lane][2 cells] fp16
                urange<CB>([&](auto i) XE2_LAMBDA {
                    es::simd<float, 16 * LT> p = es::exp2(es::simd<float, 16 * LT>(es::simd<float, 16 * LT>(sc.template select<16 * LT, 1>(16 * LT * i)) + bias));
                    total += p;
                    urange<LT>([&](auto t) XE2_LAMBDA {
                        es::simd<float, 16> pt = p.template select<16, 1>(16 * t);
                        if constexpr (C::SPLIT) pw.template select<16, 1>((t * CB + i) * 16) = pt.template bit_cast_view<uint32_t>();
                        else pw.template bit_cast_view<uint16_t>().template select<16, 2>(t * 16 * CB + i / 2 * 32 + i % 2) = f32_to_fp16<16>(pt);
                    });
                });
                urange<LT>([&](auto t) XE2_LAMBDA {
                    slm_put<C::PC / 4 * CB>(C::P + ((kt * LT + t) * C::CR + kb * CB) * C::PC, es::simd<uint32_t, C::PC / 4 * CB>(pw.template select<C::PC / 4 * CB, 1>(C::PC / 4 * CB * t)));
                });
            }
            urange<LT>([&](auto t) XE2_LAMBDA { slm_put_f32<16>(C::SUM + ((kt * LT + t) * C::NB + kb) * 64, es::simd<float, 16>(total.template select<16, 1>(16 * t))); });
            es::barrier();
        }
        urange<LV>([&](auto t) XE2_LAMBDA {
            es::simd<float, 16> now = slm_f32<16>(C::REF + (lv + t) * 64);
            es::simd<float, 16> f = es::exp2(es::simd<float, 16>(es::simd<float, 16>(vref.template select<16, 1>(16 * t)) - now));
            vref.template select<16, 1>(16 * t) = now;
            urange<DV>([&](auto j) XE2_LAMBDA { acc.template select<16, 1>(16 * (t * DV + j)) = es::simd<float, 16>(acc.template select<16, 1>(16 * (t * DV + j))) * f; });
            es::simd<float, 16> x = es::simd<float, 16>(sum.template select<16, 1>(16 * t)) * f;
            urange<C::NB / 4>([&](auto j) XE2_LAMBDA {
                es::simd<float, 64> y = slm_f32<64>(C::SUM + ((lv + t) * C::NB + 4 * j) * 64);
                urange<4>([&](auto i) XE2_LAMBDA { x += es::simd<float, 16>(y.template select<16, 1>(16 * i)); });
            });
            sum.template select<16, 1>(16 * t) = x;
        });
        const int tiles = nc / 16;
        for (int j = tiles * s / C::S; j < tiles * (s + 1) / C::S; ++j) attn_values<C>(acc, v + (size_t) (c / 16 + j) * kv_tile_bytes(D), 16 * j, lv, dv0, vn);
        es::barrier();
    }

    // the S threads that share dimensions add up their sums, half of the rest at a time, in the SLM the probabilities used
    if constexpr (C::S > 1) {
        constexpr int all = DV * LV, room = C::PB / (W / 2) / 64, part = all < room ? all : room;                 // registers per message round
        static_assert(all % part == 0);
        for (int h = C::S / 2; h >= 1; h /= 2)
            urange<all / part>([&](auto i) XE2_LAMBDA {
                const uint32_t at = C::P + (uint32_t) ((s % h * C::VT + vt) * part * 64);
                if (s >= h && s < 2 * h) slm_put_f32<16 * part>(at, es::simd<float, 16 * part>(acc.template select<16 * part, 1>(16 * part * i)));
                es::barrier();
                if (s < h) { es::simd<float, 16 * part> x = es::simd<float, 16 * part>(acc.template select<16 * part, 1>(16 * part * i)) + slm_f32<16 * part>(at); acc.template select<16 * part, 1>(16 * part * i) = x; }
                es::barrier();
            });
    }
    if (a.splits == 1) {
        if (s == 0) urange<LV>([&](auto t) XE2_LAMBDA { attn_emit<D, DV>(a, g, tile0 + lv + t, dv0, es::simd<float, 16 * DV>(acc.template select<16 * DV, 1>(16 * DV * t)), attn_norm(es::simd<float, 16>(sum.template select<16, 1>(16 * t)), vn.down)); });
        return;
    }
    if (s == 0) {
        urange<LV>([&](auto t) XE2_LAMBDA {
            uint8_t* p = part_ptr(a, D, L, g, tile0 + lv + t, split);
            if (dv0 == 0) { st_shared<float, 16>(p, es::simd<float, 16>(vref.template select<16, 1>(16 * t))); st_shared<float, 16>(p + 64, es::simd<float, 16>(sum.template select<16, 1>(16 * t))); }
            urange<DV / 4>([&](auto i) XE2_LAMBDA { st_shared<float, 64>(p + 128 + dv0 * 64 + 256 * i, es::simd<float, 64>(acc.template select<64, 1>(16 * DV * t + 64 * i))); });
        });
        fence_shared();
    }
    es::barrier();
    int32_t* done = a.done + g * nlg + lg;
    if (id == 0) { const int n = fetch_inc(done); es::simd<uint32_t, 4> r((uint32_t) n); slm_put<4>(C::CNT, r); }
    es::barrier();
    es::simd<uint32_t, 4> r = slm_run<4>(C::CNT);
    if ((int) (uint32_t) r[0] != a.splits - 1) return;
    for (int u = id; u < L * (D / 32); u += W) attn_merge_unit<D, L>(a, g, tile0 + u / (D / 32), u % (D / 32), vn.down);
    if (id == 0) st_shared<int, 1>(reinterpret_cast<uint8_t*>(done), es::simd<int, 1>(0));
}

// ---------------------------------------------------------------------------------------------------- writing the cache
struct KvAppendArgs {
    const float* k;          // [M][HKV][D] new cells, position embedding already applied to k
    const float* v;
    uint8_t* kc;             // the cache, kv_bytes(HKV, D, cap) each
    uint8_t* vc;
    float* vmax;             // [HKV] zero when the cache is allocated
    int M, HKV, D, cap, pos; // the new cells are pos .. pos + M - 1
};
constexpr int kv_append_threads(const KvAppendArgs& a) { return a.HKV * ((a.pos + a.M + 15) / 16 - a.pos / 16); }
/// One tile of one KV head.  The same numbers as the lab's Q8_0 quantizer except that ties round to even.
XE2_FN void kv_append_thread(const KvAppendArgs& a, int id) {
    const int t0 = a.pos / 16, nt = (a.pos + a.M + 15) / 16 - t0, g = id / nt, t = t0 + id % nt;
    const int lo = a.pos > 16 * t ? a.pos : 16 * t, end = a.pos + a.M, hi = end < 16 * t + 16 ? end : 16 * t + 16;
    float vtop = 0.0f;
    for (int is_v = 0; is_v < 2; ++is_v) {
        uint8_t* tile = (is_v ? a.vc : a.kc) + (size_t) g * kv_head_stride(a.D, a.cap) + (size_t) t * kv_tile_bytes(a.D);
        for (int b = 0; b < a.D / 32; ++b) {
            uint8_t* o = tile + a.D + b * 512;
            es::simd<uint32_t, 128> old;
            if (is_v) urange<2>([&](auto i) XE2_LAMBDA { old.template select<64, 1>(64 * i) = ld_shared<uint32_t, 64>(o + 256 * i); });
            for (int c = lo; c < hi; ++c) {
                es::simd<float, 32> x = ld_cached<float, 32>(reinterpret_cast<const uint8_t*>((is_v ? a.v : a.k) + ((size_t) (c - a.pos) * a.HKV + g) * a.D + b * 32));
                const float amax = es::hmax<float>(es::simd<float, 32>(es::abs(x)));
                es::simd<float, 1> d(amax * (1.0f / 127.0f)), id1(0.0f);
                if (amax > 1e-30f) id1 = es::inv(d); else d = 0.0f;
                es::simd<int, 32> q = es::rnde<float>(es::simd<float, 32>(x * (float) id1[0]));
                es::simd<int8_t, 32> qb = q;
                // fp16 scale from integer steps, so that small scales become subnormal fp16 numbers instead of 0
                es::simd<uint32_t, 1> bits = d.template bit_cast_view<uint32_t>();
                const uint32_t f = bits[0]; const int e = (int) (f >> 23) - 112;
                const uint32_t m = (f & 0x7FFFFFu) | 0x800000u, sh = e >= 1 ? 13u : (uint32_t) (14 - e > 25 ? 25 : 14 - e);
                const uint32_t r = (m >> sh) + ((((m >> (sh - 1)) & 1u) != 0u) && (((m & ((1u << (sh - 1)) - 1u)) | ((m >> sh) & 1u)) != 0u) ? 1u : 0u);
                const uint32_t half = f == 0u ? 0u : e >= 1 ? ((uint32_t) (e - 1) << 10) + r : r;
                st_u16(tile + b * 32 + c % 16 * 2, (uint16_t) half);
                if (!is_v) st<uint32_t, 8>(o + c % 16 * 32, es::simd<uint32_t, 8>(qb.template bit_cast_view<uint32_t>()));
                else {
                    old.template bit_cast_view<int8_t>().template select<32, 16>(c % 16) = qb;
                    vtop = d[0] > vtop ? (float) d[0] : vtop;
                }
            }
            if (is_v) urange<2>([&](auto i) XE2_LAMBDA { st<uint32_t, 64>(o + 256 * i, es::simd<uint32_t, 64>(old.template select<64, 1>(64 * i))); });
        }
    }
    es::simd<float, 1> top(vtop * 1.001f);                      // the stored scale may have been rounded up
    es::simd<uint32_t, 1> bits = top.template bit_cast_view<uint32_t>();
    fetch_umax(reinterpret_cast<uint32_t*>(a.vmax + g), bits[0]);
}

// ---------------------------------------------------------------------------------------------------- the configurations that are built
/// decode, 128 registers, 64 threads per group: 1, 2 or 4 lane tiles, always Mode::exact, because memory is the limit
template <int D, int L> struct DecodeCfg;
template <> struct DecodeCfg<128, 1> : AttnCfg<128, 64, 1, 1, 16, 1, 32, Mode::exact> {};
template <> struct DecodeCfg<128, 2> : AttnCfg<128, 64, 2, 2, 8, 1, 32, Mode::exact> {};
template <> struct DecodeCfg<128, 4> : AttnCfg<128, 64, 4, 2, 8, 1, 32, Mode::exact> {};
template <> struct DecodeCfg<256, 1> : AttnCfg<256, 64, 1, 1, 16, 1, 32, Mode::exact> {};
template <> struct DecodeCfg<256, 2> : AttnCfg<256, 64, 2, 2, 8, 1, 32, Mode::exact> {};
template <> struct DecodeCfg<256, 4> : AttnCfg<256, 64, 4, 2, 8, 1, 32, Mode::exact> {};
template <> struct DecodeCfg<512, 1> : AttnCfg<512, 64, 1, 1, 16, 1, 32, Mode::exact> {};
template <> struct DecodeCfg<512, 2> : AttnCfg<512, 64, 2, 2, 8, 1, 32, Mode::exact> {};
template <> struct DecodeCfg<512, 4> : AttnCfg<512, 64, 4, 1, 8, 1, 32, Mode::exact> {};
/// prefill: 128 registers with 64 threads per group, or 256 registers (Large) with 32
template <int D, Mode M, bool Large> struct PrefillCfg;
template <Mode M> struct PrefillCfg<128, M, false> : AttnCfg<128, 64, 8, 1, 32, 1, 16, M> {};
template <Mode M> struct PrefillCfg<256, M, false> : AttnCfg<256, 64, 8, 1, 16, 1, 32, M> {};
template <Mode M> struct PrefillCfg<512, M, false> : AttnCfg<512, 64, 4, 1, 16, 1, 32, M> {};
template <Mode M> struct PrefillCfg<128, M, true> : AttnCfg<128, 32, 8, 1, 64, 1, 32, M> {};
template <Mode M> struct PrefillCfg<256, M, true> : AttnCfg<256, 32, 8, 1, 32, 1, 64, M> {};
template <Mode M> struct PrefillCfg<512, M, true> : AttnCfg<512, 32, 4, 1, 32, 1, 64, M> {};
template <> struct PrefillCfg<128, Mode::exact, false> : AttnCfg<128, 64, 8, 1, 16, 1, 16, Mode::exact> {};
template <> struct PrefillCfg<256, Mode::exact, false> : AttnCfg<256, 64, 4, 1, 16, 1, 16, Mode::exact> {};
template <> struct PrefillCfg<512, Mode::exact, false> : AttnCfg<512, 64, 4, 1, 8, 1, 32, Mode::exact> {};
template <> struct PrefillCfg<128, Mode::exact, true> : AttnCfg<128, 32, 8, 1, 32, 1, 32, Mode::exact> {};
template <> struct PrefillCfg<256, Mode::exact, true> : AttnCfg<256, 32, 4, 1, 32, 1, 32, Mode::exact> {};
template <> struct PrefillCfg<512, Mode::exact, true> : AttnCfg<512, 32, 4, 1, 16, 1, 64, Mode::exact> {};

}  // namespace strata::xe2
