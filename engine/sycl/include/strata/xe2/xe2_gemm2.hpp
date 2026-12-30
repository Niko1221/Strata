// SPDX-License-Identifier: MIT
// xe2_gemm2.hpp - second generation of the Xe2 matrix product, M = 1..1024 and more.  Same packed weights as xe2_core.hpp, other activation layout, other loop.
//
// Why: on a B70 the first generation reached 45-105 TFLOPS of 364.  Its threads loaded weights and activations directly before each DPAS and waited for them, and
//   small matrices gave the GPU too few threads to hide that.  Here
//   - weights are loaded kRing - 1 sub-blocks ahead into rotating registers, past L1 (only this thread reads them, L1 is left to the activations);
//   - activations are prefetched into L1 by the threads that share them, and the registers of a used group are refilled at once with the group that comes next;
//   - `split` threads share the K range of one tile and add their parts up in local memory, so that every thread slot of the GPU has work;
//   - the minimums of Q4_K and Q5_K cost one fp16 DPAS per 256 weights instead of two int8 DPAS.  All its operands and sums are integers below 2^24: exact.
//
// One thread: 16 rows x 8 G tokens x its part of K.  128 registers.
// Activations: groups of 32 tokens, in blocks of 256 values: int8 q[8][32 tokens][32], then
//   Q8_0: float d[8][32 tokens]                                             9216 bytes per block
//   Q8_K: fp16 half sums [32 tokens][8][2], float d[32 tokens]              9344 bytes; the two halves add up to the sum of 32 values, for the minimums
#pragma once
#include "xe2_core.hpp"

#include <algorithm>
#include <type_traits>

namespace strata::xe2 {

constexpr int kTokGroup = 32;
constexpr int act2_block(Act t) { return 8192 + (t == Act::Q8_K ? 1024 + 128 : 1024); }
constexpr size_t act2_stride(Act t, int K) { return (size_t) (pad_to(K, 256) / 256) * act2_block(t); }                    // bytes per 32 tokens
constexpr size_t act2_bytes(Act t, int M, int K) { return (size_t) (pad_to(M, kTokGroup) / kTokGroup) * act2_stride(t, K); }

/// token m of a batch -> its place (host).  q[K]; d[K / 32] (Q8_0) or d[K / 256] (Q8_K).  `out` must have been zeroed
inline void pack_act2(Act t, const int8_t* q, const float* d, uint8_t* out, int m, int K) {
    uint8_t* g = out + (size_t) (m / kTokGroup) * act2_stride(t, K); const int k = m % kTokGroup, bs = act2_block(t);
    for (int s = 0; s < K / 32; ++s) {
        uint8_t* b = g + (size_t) (s / 8) * bs;
        std::memcpy(b + s % 8 * 1024 + k * 32, q + s * 32, 32);
        if (t != Act::Q8_K) { std::memcpy(b + 8192 + s % 8 * 128 + k * 4, d + s, 4); continue; }
        int sum = 0;
        for (int j = 0; j < 32; ++j) sum += q[s * 32 + j];
        for (int i = 0; i < 2; ++i) {
            const int v = i ? sum - (sum >> 1) : sum >> 1, a = v < 0 ? -v : v; int e = 0;      // |v| <= 2032: exact in fp16
            while (a >> (e + 1)) ++e;
            const uint16_t h = a ? (uint16_t) ((v < 0 ? 0x8000 : 0) | (e + 15) << 10 | ((e <= 10 ? a << (10 - e) : a >> (e - 10)) & 1023)) : (uint16_t) 0;
            std::memcpy(b + 8192 + k * 32 + s % 8 * 4 + 2 * i, &h, 2);
        }
        if (s % 8 == 0) std::memcpy(b + 9216 + k * 4, d + s / 8, 4);
    }
}

struct Gemm2Args {
    const uint8_t* w;                  // packed_bytes<F>(N, K), 64-byte aligned
    const uint8_t* act;                // act2_bytes(M, K), 64-byte aligned
    float* y;                          // [M][N]
    int M, N, K;
    int split = 1;                     // threads per tile, at most one per 256 weights of K
    int rows = 1;                      // tiles (16 rows each) per work-group
    const uint8_t* table = nullptr;
};
constexpr int gemm2_panels(int N) { return (N + 15) / 16; }
constexpr int gemm2_row_groups(const Gemm2Args& a) { return (gemm2_panels(a.N) + a.rows - 1) / a.rows; }
template <int G> constexpr int gemm2_groups(const Gemm2Args& a) { return gemm2_row_groups(a) * ((a.M + 8 * G - 1) / (8 * G)); }
template <int G> constexpr int gemm2_slm(const Gemm2Args& a) { return a.split > 1 ? a.rows * a.split * G * 512 : 0; }     // bytes per work-group

// ---------------------------------------------------------------------------------------------------- small additions to the ESIMD layer
#if defined(STRATA_XE2_HOST_MODEL)
template <class T, int N, int Al> XE2_FN es::simd<T, N> ld_past(const uint8_t* p) { return ld_stream<T, N, Al>(p); }
template <int N> XE2_FN es::simd<uint16_t, N> int_to_fp16(es::simd<int, N> v) { es::simd<uint16_t, N> r; for (int i = 0; i < N; ++i) r.v[i] = es::hf_round((float) v.v[i]); return r; }
struct Slm {
    uint32_t bytes = ~0u;
    template <class H> static Slm of(H&, int bytes) { return {(uint32_t) bytes}; }
    template <class T, int N> es::simd<T, N> load(uint32_t at) const { check(at + 4 * N); return es::slm_block_load<T, N>(at); }
    template <class T, int N> void store(uint32_t at, es::simd<T, N> v) const {
        check(at + 4 * N); if constexpr (N >= 4) es::slm_block_store<T, N>(at, v); else { check(at % 4 ? ~0u : 0u); std::memcpy(es::tl_group->slm.data() + at, v.v, 4 * N); }       // below 16 bytes: aligned to 4
    }
    void check(uint32_t end) const { if (end > bytes) { std::fprintf(stderr, "HOST MODEL ABORT: local memory beyond the size asked for\n"); std::abort(); } }
};
#else
template <class T, int N, int Al> XE2_FN es::simd<T, N> ld_past(const uint8_t* p) {          // keeps L1 for the data that threads share
    constexpr sx::properties h{es::cache_hint_L1<es::cache_hint::uncached>, es::cache_hint_L2<es::cache_hint::cached>, es::alignment<Al>};
    return es::block_load<T, N>(reinterpret_cast<const T*>(p), h);
}
template <int N> XE2_FN es::simd<uint16_t, N> int_to_fp16(es::simd<int, N> v) {
    es::simd<float, N> f = v; es::simd<sycl::half, N> h = f;
    return es::simd<uint16_t, N>(h.template bit_cast_view<uint16_t>());
}
/// local memory of a size chosen at launch time
struct Slm {
    sycl::local_accessor<uint32_t, 1> m;
    template <class H> static Slm of(H& h, int bytes) { return {sycl::local_accessor<uint32_t, 1>((size_t) bytes / 4, h)}; }
    template <class T, int N> XE2_FN es::simd<T, N> load(uint32_t at) const {
        es::simd<uint32_t, N> v = es::block_load<uint32_t, N>(m, at, sx::properties{es::alignment<16>});
        return es::simd<T, N>(v.template bit_cast_view<T>());
    }
    template <class T, int N> XE2_FN void store(uint32_t at, es::simd<T, N> v) const {
        es::block_store<uint32_t, N>(m, at, es::simd<uint32_t, N>(v.template bit_cast_view<uint32_t>()), sx::properties{es::alignment<(N < 4 ? 4 : 16)>});
    }
};
#endif
/// BYTES bytes in messages of 256, 128 and 64 bytes, past L1
template <int DW> XE2_FN es::simd<uint32_t, DW> ld_ahead(const uint8_t* p) {
    es::simd<uint32_t, DW> r;
    constexpr int a = DW / 64 * 64, b = a + (DW - a) / 32 * 32;
    static_assert((DW - b) % 16 == 0);
    urange<DW / 64>([&](auto i) XE2_LAMBDA { r.template select<64, 1>(64 * i) = ld_past<uint32_t, 64, 64>(p + 256 * i); });
    if constexpr (b > a) r.template select<32, 1>(a) = ld_past<uint32_t, 32, 64>(p + a * 4);
    if constexpr (DW > b) r.template select<16, 1>(b) = ld_past<uint32_t, 16, 64>(p + b * 4);
    return r;
}

// ---------------------------------------------------------------------------------------------------- the kernel
/// what the loop needs to know about a tile format.  Lean: for kernels that do more than one product (lists, mixture-of-experts layers).  They keep pointers and counters besides,
/// so the loop looks less far ahead and leaves a few registers free
template <class F, int G, bool Lean = false> struct Shape2 {
    static_assert(!F::FP && F::NG <= 2 && (G == 1 || G == 2 || G == 4));
    static constexpr int PB = 256 / F::TW, SPT = F::TW / 32;             // tiles per block of 256 weights, sub-blocks per tile
    static constexpr int SW = F::SB / 4, HW = F::HB / 4, BLK = PB * F::TB;
    static constexpr int SEQ = (8 + (F::MINS ? 1 : 0)) * G;              // activation groups per block, the half sums are the last ones
    static constexpr bool TIGHT = G == 4 && !F::MINS && F::SB <= 128 && F::HB >= 768;    // IQ3_S, IQ2_S: two headers of 12 registers beside 32 tokens, so the next one is loaded later
    static constexpr int ARING = F::MINS ? (G == 1 ? 3 : G == 2 ? 6 : 4) : Lean || (F::NG == 2 && G == 4) ? 2 : 4;                  // activation groups in registers
    static constexpr int FAR = G == 4 ? 4 : 8;                           // sub-blocks between a prefetch of activations and their use
    /// Small tiles are loaded whole, one block ahead, if there is room for two blocks.  All others come sub-block by sub-block, with the header of the next block.
    /// LATE (IQ2_S with 32 tokens) has no registers for either: whole blocks, loaded when they are needed.
    static constexpr bool LATE = TIGHT && F::NG == 2;
    static constexpr bool WHOLE = F::SB <= 128 && (LATE || 2 * BLK / 64 + 8 * G + 4 * ARING + (F::PR + F::WD) / 16 <= (Lean ? 80 : G == 1 ? 104 : 96));
    static constexpr int RING = WHOLE || (G == 1 && F::SB == 256) ? 8 : G == 4 && (F::SB > 256 || (Lean && (TIGHT || F::NG == 2))) ? 2 : 4;       // sub-blocks of weights in registers
    static constexpr bool CUT = PB > 1;                                  // K may end inside a block
    static_assert(SEQ % ARING == 0 && 8 % RING == 0);
};

/// Where the weights of one tile come from: packed tiles.  xe2_raw.hpp has the same interface for GGUF rows.
template <class F, int G, bool Lean = false> struct Packed2 {
    using X = Shape2<F, G, Lean>;
    template <int I> using C = std::integral_constant<int, I>;
    const uint8_t* w; typename F::Regs regs;
    es::simd<uint32_t, X::RING * X::SW> ring;                            // weights
    es::simd<uint32_t, X::PB * X::HW> head, headn;                       // tile headers of this block and of the next
    es::simd<uint32_t, X::WHOLE && !X::LATE ? X::BLK / 4 : 16> ahead;               // small tiles: the whole next block
    es::simd<uint32_t, F::PR> prep;
    XE2_FN void fresh() { ring = 0u; head = 0u; if constexpr (!X::WHOLE) headn = 0u; if constexpr (X::WHOLE && !X::LATE) ahead = 0u; prep = 0u; }      // see gemm2_tile

    /// sub-block J of this block (J >= 8: of the next one) -> its registers
    template <int J> XE2_FN void load_sub() { ring.template select<X::SW, 1>(J % X::RING * X::SW) = ld_ahead<X::SW>(w + (J / 8 * X::PB + J % 8 / X::SPT) * F::TB + F::HB + J % X::SPT * F::SB); }
    template <int Next> XE2_FN void load_head(es::simd<uint32_t, X::PB * X::HW>& h, int have) {
        urange<X::PB>([&](auto i) XE2_LAMBDA { if (X::PB == 1 || i * X::SPT < have) h.template select<X::HW, 1>(i * X::HW) = ld_ahead<X::HW>(w + (Next * X::PB + i) * F::TB); });
    }
    /// first loads.  have: sub-blocks from block c0 to the end of the matrix
    XE2_FN void open(const Gemm2Args& a, int panel, int c0, int have) {
        w = a.w + (size_t) panel * panel_stride<F>(a.K) + (size_t) c0 * X::BLK; regs = F::setup(a.table);
        if constexpr (!X::WHOLE) {
            load_head<0>(head, have);
            urange<X::RING - 1>([&](auto j) XE2_LAMBDA { if (X::PB == 1 || j < have) load_sub<j>(); });
        }
        else if constexpr (!X::LATE) ahead = ld_ahead<X::BLK / 4>(w);
    }
    XE2_FN void use_block(es::simd<uint32_t, X::BLK / 4> b) { head = b.template select<X::HW, 1>(0); ring = b.template select<8 * X::SW, 1>(X::HW); }
    XE2_FN void block(bool more) {
        if constexpr (X::WHOLE) {
            static_assert(X::PB == 1);
            if constexpr (X::LATE) use_block(ld_ahead<X::BLK / 4>(w));
            else { use_block(ahead); if (more) ahead = ld_ahead<X::BLK / 4>(w + X::BLK); }
        }
    }
    /// the registers of sub-block B - 1 are free: load what comes next into them
    template <int B> XE2_FN void refill(int have, bool more) {
        if constexpr (!X::WHOLE) {
            constexpr int j = B + X::RING - 1;
            if ((j < 8 || more) && (X::PB == 1 || j < have)) load_sub<j>();
            if constexpr (B == (X::TIGHT ? 4 : 2)) if (more) load_head<1>(headn, have - 8);
        }
    }
    template <int B> XE2_FN es::simd<uint32_t, F::WD> operand(es::simd<float, 16 * F::NG>& s, es::simd<float, 16 * F::NG>& nb) {
        if constexpr (B % X::SPT == 0) prep = F::prepare(es::simd<uint32_t, X::HW>(head.template select<X::HW, 1>(B / X::SPT * X::HW)));
        es::simd<uint32_t, F::WD> wt = expand<F, B % X::SPT>(es::simd<uint32_t, X::SW>(ring.template select<X::SW, 1>(B % X::RING * X::SW)), regs, prep);
        sub_scales<F, B % X::SPT>(prep, s, nb);
        return wt;
    }
    XE2_FN void mins(es::simd<float, 16>& dm, es::simd<uint32_t, 32>& m) { F::mins(head, dm, m); }
    XE2_FN void close() { if constexpr (!X::WHOLE) head = headn; w += X::BLK; }
};
/// formats that read GGUF rows (xe2_raw.hpp) have a member type Raw
template <class F, class = void> struct IsRaw : std::false_type {};
template <class F> struct IsRaw<F, std::void_t<typename F::Raw>> : std::true_type {};
template <class F> constexpr size_t weight_bytes(int N, int K) {
    if constexpr (IsRaw<F>::value) return (size_t) N * (size_t) (K / F::BW * F::BB) + 64; else return packed_bytes<F>(N, K);
}
/// GGUF rows -> what the kernels of format F read.  For raw formats a plain copy: an engine passes its own buffer, with 64 readable bytes after the last row.
template <class F> void place_weights(const uint8_t* gguf, uint8_t* out, int N, int K, const uint8_t* table = nullptr) {
    if constexpr (IsRaw<F>::value) std::memcpy(out, gguf, (size_t) N * (size_t) (K / F::BW * F::BB)); else pack_weights<F>(gguf, out, N, K, table);
}
/// Which kernels with several products are lean: those that need scratch memory otherwise (compilers before 26.2x, or all of them)
template <class F, int G> constexpr bool lean() { if constexpr (IsRaw<F>::value) return false; else return Shape2<F, G>::TIGHT || (F::NG == 2 && G >= 2); }
template <class F, int G> constexpr bool kLean = lean<F, G>();
template <class F, int G, class = void> struct Source2 { using Type = Packed2<F, G>; using Shape = Shape2<F, G>; };       // formats that read GGUF rows say so with F::Raw
template <class F, int G> struct Source2Lean { using Type = Packed2<F, G, true>; using Shape = Shape2<F, G, true>; };

template <class F, int G, bool Lean = false> XE2_FN void gemm2_tile(es::simd<float, 128 * G>& acc, const Gemm2Args& a, int panel, int t0, int part, int place = -1) {
    using Src = std::conditional_t<Lean && !IsRaw<F>::value, Source2Lean<F, G>, Source2<F, G>>; using X = typename Src::Shape;
    constexpr int T = 8 * G, ABS = act2_block(F::A), ARING = Lean && X::SEQ % 2 == 0 && X::ARING > 2 ? 2 : X::ARING;
    const int nb = (a.K + 255) / 256, c0 = nb * part / a.split, c1 = nb * (part + 1) / a.split, team = place < 0 ? panel % a.rows : place;      // team: this thread among those that share activations
    if (c0 >= c1) return;
    const int subs = X::CUT ? pad_to(a.K, F::TW < 256 ? F::TW : 32) / 32 : nb * 8;     // sub-blocks that exist; fewer than 8 nb if K is not a multiple of 256
    const uint8_t* q = a.act + (size_t) (t0 / kTokGroup) * act2_stride(F::A, a.K) + (size_t) c0 * ABS + t0 % kTokGroup * 32;
    typename Src::Type src;
    es::simd<uint32_t, ARING * 64> act;                                  // activation groups of 8 tokens
    es::simd<float, (F::A == Act::Q8_K ? 1 : 2) * T> d;                  // activation scales: of this block, or of this and the next sub-block
    es::simd<float, F::A == Act::Q8_K ? T : 1> dn;

    // activation group n of this block (n >= SEQ: of the next one)
    auto load_act = [&](auto n) XE2_LAMBDA {
        act.template select<64, 1>(n % ARING * 64) = ld_cached<uint32_t, 64, 64>(q + n / X::SEQ * ABS + n % X::SEQ / G * 1024 + n % G * 256);
    };
    // scales of all tokens of this tile: per sub-block j (Q8_0) or per block
    auto load_d = [&](auto j) XE2_LAMBDA { return ld_cached<float, T>(q - t0 % kTokGroup * 32 + j / 8 * ABS + (F::A == Act::Q8_K ? 9216 : 8192 + j % 8 * 128) + t0 % kTokGroup * 4); };

    // These registers are filled piece by piece.  In a kernel that computes tiles in a loop the compiler takes that for "may still hold something from the last round" and keeps them
    // through everything else in the loop; a full write ends it.  Costs a few moves per tile.
    if constexpr (Lean) { act = 0u; d = 0.0f; if constexpr (F::A == Act::Q8_K) dn = 0.0f; if constexpr (!IsRaw<F>::value) src.fresh(); }
    src.open(a, panel, c0, subs - c0 * 8);
    urange<ARING>([&](auto n) XE2_LAMBDA { load_act(n); });
    d.template select<T, 1>(0) = load_d(std::integral_constant<int, 0>{});

    int turn = team;                                                     // sub-blocks until it is this thread's turn to prefetch
    for (int c = c0; c < c1; ++c, q += ABS) {
        const int have = subs - c * 8;                                   // sub-blocks from here to the end of the matrix
        const bool more = c + 1 < c1;
        src.block(more);
        urange<8>([&](auto b) XE2_LAMBDA {
            if (!X::CUT || b < have) {
                src.template refill<b>(have, more);
                if constexpr (F::A == Act::Q8_K) { if constexpr (b == 3) if (more) dn = load_d(std::integral_constant<int, 8>{}); }
                else if (b < 7 || more) d.template select<T, 1>((b + 1) % 2 * T) = load_d(std::integral_constant<int, b + 1>{});
                if (turn == 0) {
                    constexpr int far = b + X::FAR;
                    if (far < 8 || more) urange<G>([&](auto g) XE2_LAMBDA { pf<Prefetch::L1, 64>(q + far / 8 * ABS + far % 8 * 1024 + g * 256); });
                    turn = a.rows;
                }
                --turn;
                es::simd<float, 16 * F::NG> s, nb16;
                es::simd<uint32_t, F::WD> wt = src.template operand<b>(s, nb16);
                urange<G>([&](auto g) XE2_LAMBDA {
                    constexpr int n = b * G + g;
                    es::simd<int8_t, 256> ao = act.template bit_cast_view<int8_t>().template select<256, 1>(n % ARING * 256);
                    es::simd<float, 8> dg = d.template select<8, 1>((F::A == Act::Q8_K ? 0 : b % 2 * T) + 8 * g);
                    mac_sub<F, 8, 1>(acc, 128 * g, wt, s, nb16, ao, dg);
                    if (n + ARING < X::SEQ || more) load_act(std::integral_constant<int, n + ARING>{});
                });
            }
        });
        if constexpr (F::MINS) {
            es::simd<float, 16> dm; es::simd<uint32_t, 32> m; es::simd<uint32_t, 128> wm;
            src.mins(dm, m);
            urange<8>([&](auto s) XE2_LAMBDA {                           // two equal fp16 per row: m = (1024 + m) - 1024
                es::simd<uint32_t, 16> v = m.template select<16, 1>(s / 4 * 16);
                wm.template select<16, 1>(16 * s) = ((v >> (uint32_t) (s % 4 * 8)) & 0x3Fu) * 0x10001u + 0x64006400u;
            });
            es::simd<uint16_t, 256> wh = sub_fp16<256>(es::simd<uint16_t, 256>(wm.template bit_cast_view<uint16_t>()), es::simd<uint16_t, 256>((uint16_t) 0x6400));
            wm = wh.template bit_cast_view<uint32_t>();
            dm = dm * -1.0f;
            urange<G>([&](auto g) XE2_LAMBDA {
                constexpr int n = 8 * G + g;
                es::simd<uint16_t, 128> h = act.template bit_cast_view<uint16_t>().template select<128, 1>(n % ARING * 128);
                es::simd<float, 128> y = dpas_fp16<8>(es::simd<float, 128>(0.0f), wm, h);
                urange<8>([&](auto r) XE2_LAMBDA {
                    const float dr = d[8 * g + r];
                    acc.template select<16, 1>(128 * g + 16 * r) += y.template select<16, 1>(16 * r) * dm * dr;
                });
                if (n + ARING < X::SEQ || more) load_act(std::integral_constant<int, n + ARING>{});
            });
        }
        src.close();
        if constexpr (F::A == Act::Q8_K) d = dn;
    }
}
/// thread lid of work-group grp.  Launch gemm2_groups<G>(a) groups of a.rows * a.split threads (at most 64).  Split: a.split > 1
template <class F, int G, bool Split, bool Lean = false> XE2_FN void gemm2_thread(const Gemm2Args& a, int grp, int lid, const Slm& slm) {
    constexpr int T = 8 * G;
    const int nt = (a.M + T - 1) / T, row = lid / a.split, part = lid % a.split, panel = grp / nt * a.rows + row, t0 = grp % nt * T;     // groups that run together read the same weights
    const bool mine = panel < gemm2_panels(a.N);
    es::simd<float, 16 * T> acc(0.0f);
    if (mine) gemm2_tile<F, G, Lean>(acc, a, panel, t0, part);
    float* y = a.y + (size_t) t0 * a.N;
    if constexpr (!Split) {
        if (mine) urange<T>([&](auto k) XE2_LAMBDA { if (t0 + k < a.M) store_rows<16>(y + (size_t) k * a.N, acc.template select<16, 1>(16 * k), panel * 16, a.N); });
        return;
    }
    // every thread leaves its part in local memory, then adds up all parts of its share of the tokens, 4 tokens at a time
    const uint32_t base = (uint32_t) (row * a.split * T * 64);
    urange<T / 4>([&](auto u) XE2_LAMBDA { slm.template store<float, 64>(base + (uint32_t) (part * T * 64 + u * 256), acc.template select<64, 1>(64 * u)); });
    es::barrier();
    if (!mine) return;
    for (int u = T / 4 * part / a.split; u < T / 4 * (part + 1) / a.split; ++u) {
        es::simd<float, 64> sum = slm.template load<float, 64>(base + (uint32_t) (u * 256));
        for (int p = 1; p < a.split; ++p) sum += slm.template load<float, 64>(base + (uint32_t) (p * T * 64 + u * 256));
        urange<4>([&](auto k) XE2_LAMBDA { const int m = 4 * u + k; if (t0 + m < a.M) store_rows<16>(y + (size_t) m * a.N, sum.template select<16, 1>(16 * k), panel * 16, a.N); });
    }
}

// ---------------------------------------------------------------------------------------------------- many matrices in one launch
/// One matrix of a list: the experts of a layer with the tokens routed to each, or the q, k, v and output projections, which are too small to fill a GPU one by one.
/// Small matrices spend their time on starting and on waiting for the first weights; in one launch they share both.
struct Gemm2Job {
    const uint8_t* w; const uint8_t* act; float* y;
    int32_t M, N, K, split, rows, pad[5];                                // split * rows = threads per work-group, the same for the whole list
};
static_assert(sizeof(Gemm2Job) == 64, "Gemm2Job must be 64 bytes");
struct Gemm2Place { uint32_t job, group; };                              // which matrix a work-group belongs to, and its number there
struct Gemm2Jobs { const Gemm2Job* jobs; const Gemm2Place* place; const uint8_t* table; };
/// Work-groups of a list with T tokens per thread.  With place != nullptr writes the table, which is that many entries long.
inline int gemm2_place(const Gemm2Job* jobs, int n, int T, Gemm2Place* place) {
    int total = 0;
    for (int j = 0; j < n; ++j) {
        const Gemm2Job& a = jobs[j]; const int g = (gemm2_panels(a.N) + a.rows - 1) / a.rows * ((a.M + T - 1) / T);
        if (place) for (int i = 0; i < g; ++i) place[total + i] = {(uint32_t) j, (uint32_t) i};
        total += g;
    }
    return total;
}
template <class F, int G> XE2_FN void gemm2_job_thread(const Gemm2Jobs& l, int grp, int lid, const Slm& slm) {
    es::simd<uint32_t, 2> at = ld_cached<uint32_t, 2>(reinterpret_cast<const uint8_t*>(l.place + grp));
    es::simd<uint32_t, 16> j = ld_cached<uint32_t, 16>(reinterpret_cast<const uint8_t*>(l.jobs + (uint32_t) at[0]));
    es::simd<uint64_t, 3> ptr = j.template bit_cast_view<uint64_t>().template select<3, 1>(0);
    Gemm2Args a{reinterpret_cast<const uint8_t*>((uintptr_t) (uint64_t) ptr[0]), reinterpret_cast<const uint8_t*>((uintptr_t) (uint64_t) ptr[1]), reinterpret_cast<float*>((uintptr_t) (uint64_t) ptr[2]),
                (int) (uint32_t) j[6], (int) (uint32_t) j[7], (int) (uint32_t) j[8], (int) (uint32_t) j[9], (int) (uint32_t) j[10], l.table};
    gemm2_thread<F, G, true, kLean<F, G>>(a, (int) (uint32_t) at[1], lid, slm);
}

// ---------------------------------------------------------------------------------------------------- activation quantizer
/// FP32 [M][K] -> the layout above: 8 tokens x 256 values per thread.  Launch act2_threads.  With pick != nullptr token m is row pick[m] of x, or empty if that is negative.
constexpr int act2_threads(int M, int K) { return pad_to(M, kTokGroup) / 8 * (pad_to(K, 256) / 256); }
/// the Q8_K record of quantize256 -> the 8 pairs of fp16 half sums
XE2_FN es::simd<uint32_t, 8> half_sums(es::simd<uint32_t, 8>& rec) {
    es::simd<int, 8> hi = es::simd<int8_t, 8>(rec.template bit_cast_view<int8_t>().template select<8, 1>(0)), lo = es::simd<int8_t, 8>(rec.template bit_cast_view<int8_t>().template select<8, 1>(8));
    es::simd<int, 8> sum = hi * 32 + lo, a1 = sum >> 1, a2 = sum - a1;
    es::simd<uint32_t, 8> f1 = int_to_fp16<8>(a1), f2 = int_to_fp16<8>(a2);
    return f1 | (f2 << 16);
}
template <Act T> XE2_FN void act2_thread(const ActArgs& a, int id, const int32_t* pick = nullptr) {
    const int nb = pad_to(a.K, 256) / 256, tg = id / nb, b = id % nb;
    es::simd<int8_t, 2048> q8((int8_t) 0); es::simd<float, 64> d8(0.0f); es::simd<uint32_t, 64> h8(0u);
    urange<8>([&](auto k) XE2_LAMBDA {
        const int m = 8 * tg + k;
        if (m < a.M) {
            int src = m;
            if (pick) src = (int) (uint32_t) ld_cached<uint32_t, 1>(reinterpret_cast<const uint8_t*>(pick + m))[0];
            es::simd<float, 256> v(0.0f);
            if (src >= 0) v = load_values_cut(a.x + (size_t) src * a.K + b * 256, a.K - b * 256);
            es::simd<int8_t, 256> q; es::simd<float, 8> d; es::simd<uint32_t, 8> rec;
            quantize256<T>(v, q, d, rec);
            urange<8>([&](auto s) XE2_LAMBDA {
                q8.template select<32, 1>(256 * s + 32 * k) = q.template select<32, 1>(32 * s);
                d8.template select<1, 1>(8 * s + k) = d.template select<1, 1>(s);
            });
            if constexpr (T == Act::Q8_K) {
                h8.template select<8, 1>(8 * k) = half_sums(rec);
            }
        }
    });
    uint8_t* out = a.act + (size_t) (tg / 4) * act2_stride(T, a.K) + (size_t) b * act2_block(T); const int g = tg % 4;
    urange<8>([&](auto s) XE2_LAMBDA { st<uint32_t, 64>(out + s * 1024 + g * 256, es::simd<uint32_t, 64>(q8.template bit_cast_view<uint32_t>().template select<64, 1>(64 * s))); });
    if constexpr (T != Act::Q8_K) urange<8>([&](auto s) XE2_LAMBDA { st<float, 8>(out + 8192 + s * 128 + g * 32, es::simd<float, 8>(d8.template select<8, 1>(8 * s))); });
    else { st<uint32_t, 64>(out + 8192 + g * 256, h8); st<float, 8>(out + 9216 + g * 32, es::simd<float, 8>(d8.template select<8, 1>(0))); }
}

// ---------------------------------------------------------------------------------------------------- how to cut a matrix for a GPU (plain C++)
struct Plan2 { int tokens, split, rows; };                               // per thread 8, 16 or 32 tokens; Gemm2Args::split and ::rows
/// what a format costs per tile of 16 rows x 32 weights: DPAS per 8 tokens, clocks of integer work to decode it, bytes
struct Cost2 { int dpas = 1; double decode = 25, bytes = 288; };
template <class F, class = void> struct Decode2 { static constexpr double clocks = 25.0 * F::NG; };
template <class F> struct Decode2<F, std::void_t<decltype(F::DECODE)>> { static constexpr double clocks = F::DECODE; };      // formats with a codebook say what the lookup costs
template <class F> constexpr Cost2 cost2() { return {F::NG, Decode2<F>::clocks, (double) F::TB / (F::TW / 32)}; }
/// Work-groups that run on one Xe core at a time: limited by its 64 threads and by its 128 KB of local memory, which a group gets in these steps
constexpr int groups_per_core(int threads, int slm_bytes) {
    for (int kb : {1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128}) if (slm_bytes <= kb * 1024) return slm_bytes > 0 && 128 / kb < 64 / threads ? 128 / kb : 64 / threads;
    return 1;
}
/// Picks the cut with the smallest estimated time.  It depends on nothing but its arguments and costs a few microseconds of CPU time, more than a launch: compute it once per
/// shape and keep it.  cores: Xe cores (max_compute_units / 8), 64 threads each.  tokens = 0: any width.
/// Per wave of work-groups it takes the longest of: one thread's own chain of waits, the work of an engine, the core's share of L2; then VRAM for the whole launch.
/// The constants were fitted to the timing model that reproduces nine first-generation results of a B70 (typical error 17%).  Two rules come from its second run (2026-12-23):
///   - small groups are slow when there is more than one group of tokens, because each asks for its own activations.  2304x5120 with 256 tokens, IQ3_XXS rows: 48.6 TFLOPS with
///     2 groups of 24 threads per core, 35.1 with 8 groups of 6.  So these get at least kMinGroup threads, unless the matrix has too few rows;
///   - splitting K costs local memory, a barrier and a second pass over the sums.  Once the tiles alone give every core kMinGroup threads (512 tiles on a B70, 320 on a B580) it
///     has to promise kSplitGain.  Below that it is what fills the card, and stays free.
constexpr int kMinGroup = 16;
constexpr double kSplitGain = 0.90;                                      // estimated time with split K over the best one without
inline Plan2 plan_gemm2(int M, int N, int K, int cores, Cost2 f = {}, int tokens = 0) {
    const int np = gemm2_panels(N), nb = (K + 255) / 256; double best[2] = {1e300, 1e300}; Plan2 p[2] = {{32, 1, 1}, {32, 1, 1}}; cores = std::max(1, cores);      // [split K?]
    for (int T : {32, 16, 8}) {
        if (tokens && T != tokens) continue;
        const int nt = (M + T - 1) / T, G = T / 8;
        for (int S = 1; S <= 8 && S <= nb; ++S)
            for (int R = 1; R * S <= 64 && R <= np; ++R) {
                const int W = R * S; if (nt > 1 && W < kMinGroup && R < np) continue;
                const long at_once = (long) cores * groups_per_core(W, S > 1 ? W * G * 512 : 0), groups = (long) ((np + R - 1) / R) * nt, full = groups / at_once, rest = groups % at_once;
                const double subs = (nb + S - 1) / S * 8.0, dp = G * f.dpas, own = subs * (f.decode + 45 * dp), work = subs * std::max(17.5 * dp + 4, f.decode + 2.0 * G);
                const double l2 = nb * 8.0 * (f.bytes * R + 290.0 * G) / 48, sum = S > 1 ? 250 + 8.0 * T : 0;
                auto wave = [&](long g) { const long n = (g + cores - 1) / cores; return 900 + std::max({own, (double) ((n * W + 7) / 8) * work, n * l2}) + sum; };
                const double vram = (double) np * nb * 8 * f.bytes * ((nt + at_once - 1) / at_once) / (6.5 * cores);
                const double cores_t = full * wave(at_once) + (rest ? wave(rest) : 0), t = std::max(cores_t, vram + 900) + 0.15 * std::min(cores_t, vram + 900);
                if (t < best[S > 1] * 0.995) best[S > 1] = t, p[S > 1] = {T, S, R};
            }
    }
    return p[best[1] < ((long) np * ((M + 31) / 32) >= (long) kMinGroup * cores ? kSplitGain : 1.0) * best[0]];
}
template <class F> Plan2 plan_gemm2(int M, int N, int K, int cores, int tokens = 0) { return plan_gemm2(M, N, K, cores, cost2<F>(), tokens); }

/// Cut for a list: sets split and rows of every job and returns tokens per thread and threads per work-group.  A GPU needs about 32 threads per core with loads on the
/// way to use all of its VRAM bandwidth, so short lists of small matrices are split along K.
struct JobPlan2 { int tokens, width; };
inline JobPlan2 plan_jobs2(Gemm2Job* jobs, int n, int cores) {
    int top = 1; for (int j = 0; j < n; ++j) top = std::max(top, jobs[j].M);
    const int T = top <= 8 ? 8 : top <= 16 ? 16 : 32; long tiles16 = 0;
    for (int j = 0; j < n; ++j) tiles16 += (long) gemm2_panels(jobs[j].N) * ((jobs[j].M + T - 1) / T);
    int S = 1; while (S < 8 && tiles16 * S < 32L * cores) S *= 2;
    const int width = S < 8 ? 16 : 32;
    for (int j = 0; j < n; ++j) { int s = S; while (s > 1 && s > (jobs[j].K + 255) / 256) s /= 2; jobs[j].split = s; jobs[j].rows = width / s; }
    return {T, width};
}

}  // namespace strata::xe2