// SPDX-License-Identifier: MIT
// xe2_moep.hpp - a mixture-of-experts layer for a PROMPT, 64 to 4096 tokens, in one launch: gate, up, silu(gate) * up, int8 hidden values, down, y[token] = sum over its experts of p * down.
//
// Why not batches of 32 tokens: with 512 tokens and 8 of 256 experts per token an expert has 16 tokens of the prompt, but only 1 or 2 of every 32.  The matrix unit always works on 8.  So batches
// do 4 to 5 times the arithmetic that is needed.  Here an expert gets ALL its tokens of the prompt: they are collected in units of up to 32, and its weights come from VRAM once.
//
//   unit      up to 32 tokens of one expert.  Computed with 8, 16 or 32 tokens per thread, whatever is enough
//   slot      one (token, expert) pair.  The slots of an expert follow one another, in the order of its tokens
//
// Workers and tickets, as in xe2_moe3.hpp: work-groups of 32 threads, two per Xe core, take tickets from a counter in device memory until none is left.  The order of the tickets:
//   1. rows     32 tokens: input -> int8 values, once per token; and the slot of each of its experts
//   2. pack     one unit: the int8 values of its tokens side by side, as the matrix unit wants them
//      up       one unit x 256 hidden rows: gate and up together, activation function, int8 hidden values
//               The pack tickets run `lag` units ahead of the up tickets, so what they write is used while it is still in L2
//   3. down     a few units x `rows` tiles of 16 output rows (a chunk): results go to a buffer with one line per slot
//      gather   sums up a chunk for some tokens: y = sum of p * line, always in the same order, so the bits of the result never change
//               The buffer has room for three chunks and is used again and again.  So it stays in L2, although all lines of a layer would be 134 MB for 2048 tokens
// Nobody writes to a place where somebody else writes: there are no locks and no atomic additions of numbers.  A ticket waits only for tickets that were given out before it, and those are in the
// hands of groups that are already running.  So the launch cannot lock up, in whatever order the GPU starts work-groups.  As a safety net a thread stops waiting after a while and counts that.
#pragma once
#include "xe2_moe3.hpp"
#include "xe2_router.hpp"

#include <vector>

namespace strata::xe2 {

constexpr int kMoepThreads = 32, kMoepBlock = 32, kMoepTop = 16, kMoepRing = 3;                                                   // threads per group; tokens per block and per unit; experts per token
constexpr int kMoepStep = 2048, kMoepSlm = kMoepThreads * kMoepStep;     // local memory per thread and per group: 64 KB, so two groups fit on a core
constexpr int kMoepRow = 320;                                            // one token x 256 values: 256 int8, then 64 bytes for scales and sums

struct MoepHead { int32_t tokens, units, slots, experts, unused[12]; };  // what is in the plan
struct MoepUnit { int32_t expert, first, ntok, unused; };                // slots first .. first + ntok - 1
static_assert(sizeof(MoepHead) == 64 && sizeof(MoepUnit) == 16);
/// The plan of a layer in device memory: who computes what.  Made by the routing launch (xe2_moep_route.hpp) or on the CPU (moep_plan).  The sizes are those of the largest prompt part.
struct MoepLayout {
    int M, E, top;                                                       // the most tokens; experts of the layer; the most experts per token
    constexpr int blocks() const { return (M + kMoepBlock - 1) / kMoepBlock; }
    constexpr int slots() const { return M * top; }
    constexpr int units() const { const int active = E < M * top ? E : M * top; return (M * top + (kMoepBlock - 1) * active) / kMoepBlock; }        // the most there can be
    constexpr int who_at() const { return 64; }                          // int32 [M][16]: experts of a token, -1: none
    constexpr int weight_at() const { return who_at() + M * 64; }        // float [M][16]: their weights
    constexpr int mask_at() const { return weight_at() + M * 64; }       // uint32 [blocks][E]: which tokens of the block use the expert
    constexpr int place_at() const { return mask_at() + blocks() * pad_to(E, 16) * 4; }                                           // int32 [blocks][E]: slot of the first of them
    constexpr int units_at() const { return place_at() + blocks() * pad_to(E, 16) * 4; }                                          // MoepUnit [units]
    constexpr int slots_at() const { return units_at() + pad_to(units() * 16, 64); }                                              // int32 [M][16]: the slot of every (token, expert) pair.  Written by the experts
    constexpr int tokens_at() const { return slots_at() + M * 64; }      // int32 [slots]: the token of every slot.  Written by the experts
    constexpr int bytes() const { return tokens_at() + pad_to(slots() * 4, 64); }
};
/// The shape of a layer: M: the most tokens of a prompt part.  D, H, R: width of the input, hidden width, width of the output; D and H: multiples of the block size of their format
struct MoepCut { int rows = 0, share = 0, gather = 0; };                 // tiles of 16 output rows per chunk (4, 8, 16, 32); units per thread and ticket (1, 2, 4); tokens per thread of a gather ticket (1, 2, 4)
struct MoepShape { int M, E, top, D, H, R, cores; size_t l2 = 0; MoepCut cut = {}; };                                            // cores: Xe cores of the GPU; l2: bytes of its last cache, 0: 18 MiB up to 20 cores, else 64 MiB; cut: 0 = moep_cut decides
constexpr int moep_chunks(int R, int rows) { return ((R + 15) / 16 + rows - 1) / rows; }
/// How to cut the second half.  Chosen with the timing model: many rows per chunk share the hidden values in L1, but three chunks must fit into half of L2
inline MoepCut moep_cut(const MoepShape& z) {
    if (z.cut.rows) return z.cut;
    const size_t l2 = z.l2 ? z.l2 : (size_t) (z.cores <= 20 ? 18 : 64) << 20, line = (size_t) z.M * z.top * 64; const int panels = (z.R + 15) / 16; MoepCut c{16, 1, 1};
    while (c.rows > 4 && kMoepRing * line * c.rows > l2 / 2) c.rows /= 2;
    const int units = std::max(std::min(z.E, z.M * z.top), z.M * z.top / kMoepBlock), workers = 2 * std::max(1, z.cores);           // about what is to be expected
    while (c.rows < 32 && c.rows < panels && (long) units * c.rows / 32 * moep_chunks(z.R, c.rows) < 2L * workers) c.rows *= 2;
    c.share = moe3_blocks(z.H) <= 4 ? 4 : moe3_blocks(z.H) <= 8 ? 2 : 1;
    while (c.share > 1 && (long) units * c.rows / 32 / c.share * moep_chunks(z.R, c.rows) < 4L * workers) c.share /= 2;
    c.gather = z.M >= 2048 ? 2 : 1; return c;
}

/// Everything about a layer that stays the same from launch to launch.  In device memory, written once (moep_layer).  The kernel has one pointer as argument: a recorded command list stays valid
struct MoepLayer {
    const Moe3Expert* experts;                                           // [E]
    const float* x;                                                      // the input, [M][D]
    uint8_t* plan;                                                       // MoepLayout::bytes()
    uint8_t *rows, *act, *hidden, *lines;                                // parts of the work buffer
    uint32_t* state;                                                     // moep_state_bytes.  Zero before the first launch; every launch leaves it that way
    float* y;                                                            // [M][R], overwritten for the tokens that are there
    const uint8_t *table, *table_down;                                   // codebooks of the format of gate and up, and of the format of down, or null
    uint64_t unused[5];
    int32_t D, H, R, blocks, chunks, chunk_rows, team_log2, unit_log2, share, gather_log2, slots, units, lag, who_at, weight_at, mask_at;
    int32_t place_at, units_at, slots_at, tokens_at, E, top; float limit; int32_t more[9];
};
static_assert(sizeof(MoepLayer) == 256);
struct MoepArgs { const MoepLayer* layer; int workers, unused; };
enum MoepState : int { kMoepTicket = 0, kMoepLeft = 1, kMoepGaveUp = 2, kMoepRows = 3, kMoepReady = 16 };                          // then: units packed, blocks of units ready, tickets done of each chunk: down, gather
constexpr int moep_state_words(int units, int chunks) { return kMoepReady + pad_to(2 * units + 2 * chunks, 16); }

/// bytes of the work buffer: any content, may be shared by all layers and with other kernels.  Its parts one after the other
struct MoepWork {
    size_t rows, act, hidden, lines;
    MoepWork(const MoepShape& z, Act a, Act down) {
        const MoepLayout at{z.M, z.E, z.top}; rows = (size_t) z.M * moe3_blocks(z.D) * kMoepRow; act = (size_t) at.units() * act2_stride(a, z.D); hidden = (size_t) at.units() * act2_stride(down, z.H);
        lines = (size_t) std::min(kMoepRing, moep_chunks(z.R, moep_cut(z).rows)) * moep_cut(z).rows * at.slots() * 64;
    }
    size_t bytes() const { return rows + act + hidden + lines; }
};
template <class F, class FD = F> size_t moep_work_bytes(const MoepShape& z) { return MoepWork(z, F::A, FD::A).bytes(); }
inline size_t moep_state_bytes(const MoepShape& z) { return 4 * (size_t) moep_state_words(MoepLayout{z.M, z.E, z.top}.units(), moep_chunks(z.R, moep_cut(z).rows)); }
inline size_t moep_plan_bytes(const MoepShape& z) { return (size_t) MoepLayout{z.M, z.E, z.top}.bytes(); }
/// F: format of gate and up, FD: of down.  All pointers are device memory; the function only fills the structure
template <class F, class FD = F> MoepLayer moep_layer(const MoepShape& z, const Moe3Expert* experts, const float* x, uint8_t* plan, uint8_t* work, uint32_t* state, float* y, const uint8_t* table = nullptr, const uint8_t* table_down = nullptr, float limit = 0.0f) {
    const MoepLayout at{z.M, z.E, z.top}; const MoepWork w(z, F::A, FD::A); const MoepCut c = moep_cut(z); MoepLayer l{}; auto log2 = [](int v) { int n = 0; while (1 << (n + 1) <= v) ++n; return n; };
    l.experts = experts; l.x = x; l.plan = plan; l.rows = work; l.act = work + w.rows; l.hidden = l.act + w.act; l.lines = l.hidden + w.hidden; l.state = state; l.y = y; l.table = table; l.table_down = table_down;
    l.D = z.D; l.H = z.H; l.R = z.R; l.blocks = moe3_blocks(z.H); l.chunks = moep_chunks(z.R, c.rows); l.chunk_rows = c.rows; l.team_log2 = log2(c.rows); l.unit_log2 = log2(32 / c.rows * c.share); l.share = c.share; l.gather_log2 = log2(c.gather);
    l.slots = at.slots(); l.units = at.units(); l.lag = 2 * std::max(1, z.cores) / (l.blocks + 1) + 8; l.who_at = at.who_at(); l.weight_at = at.weight_at(); l.mask_at = at.mask_at(); l.place_at = at.place_at();
    l.units_at = at.units_at(); l.slots_at = at.slots_at(); l.tokens_at = at.tokens_at(); l.E = pad_to(z.E, 16); l.top = z.top; l.limit = limit; return l;
}

// ---------------------------------------------------------------------------------------------------- the kernel
/// The fields of MoepLayer, loaded where they are needed: nothing of this has to stay in registers during a matrix product
struct MoepPtrs {
    es::simd<uint32_t, 32> v;
    XE2_FN explicit MoepPtrs(const MoepLayer* l) : v(ld_cached<uint32_t, 32>(reinterpret_cast<const uint8_t*>(l))) {}
    template <int I> XE2_FN uint8_t* get() { es::simd<uint64_t, 1> p = v.template bit_cast_view<uint64_t>().template select<1, 1>(I); return reinterpret_cast<uint8_t*>((uintptr_t) (uint64_t) p[0]); }
};
struct MoepNums {
    es::simd<int32_t, 32> v;
    XE2_FN explicit MoepNums(const MoepLayer* l) : v(ld_cached<int32_t, 32>(reinterpret_cast<const uint8_t*>(l) + 128)) {}
    template <int I> XE2_FN int get() { return v[I]; }
    XE2_FN float limit() { return v.template bit_cast_view<float>()[22]; }
};
enum : int { kpExperts, kpX, kpPlan, kpRows, kpAct, kpHidden, kpLines, kpState, kpY, kpTable, kpTableDown };                      // pointers of MoepLayer
enum : int { knD, knH, knR, knBlocks, knChunks, knRows, knTeam, knUnit, knShare, knGather, knSlots, knUnits, knLag, knWho, knWeight, knMask, knPlace, knUnitsAt, knSlotsAt, knTokensAt, knE, knTop };       // numbers

#if defined(STRATA_XE2_HOST_MODEL)
inline void (*moep_test_hook)(int ticket) = nullptr;                    // the CPU model test makes some tickets slow, so that others overtake them
XE2_FN void moep_started(int ticket) { if (moep_test_hook) moep_test_hook(ticket); }
#else
XE2_FN void moep_started(int) {}
#endif
/// waits until counter `at` of the state has reached `v`.  Gives up after a while, so a mistake cannot hang the GPU
XE2_FN void moep_wait(uint32_t* state, int at, int v) {
    for (uint32_t polls = 0; (int) sync::look(state + at) < v; sync::breathe()) if (++polls == sync::kPatience) { sync::add1(state + kMoepGaveUp); return; }
}
XE2_FN void moep_wait_wg(uint32_t* state, int at, int v, int lid) {
    if (lid == 0) moep_wait(state, at, v);
    es::barrier();
}
/// Ends a ticket and takes the next one, the same number in all threads of the worker.  done: the counter that says this one is finished, or -1
XE2_FN int moep_next(const MoepArgs& a, int lid, int done, const Slm& slm) {
    sync::fence_out();
    es::barrier();                                                       // all stores of the ticket are out, and nobody uses the local memory any more
    if (lid == 0) {
        MoepPtrs p(a.layer); uint32_t* const state = reinterpret_cast<uint32_t*>(p.template get<kpState>());
        if (done >= 0) sync::add1(state + done);
        tell_all(slm, kMoepStep, sync::add1(state + kMoepTicket));
    }
    es::barrier();
    const int t = (int) (uint32_t) slm.template load<uint32_t, 1>((uint32_t) lid * kMoepStep)[0]; moep_started(t); return t;
}

/// x = q * d + r with 0 <= r < d, for x below 2^23.  An integer division at run time costs far more registers
XE2_FN void moep_divide(int x, int d, int& q, int& r) {
    q = (int) ((float) x * (float) es::inv(es::simd<float, 1>((float) d))[0]); r = x - q * d;
    while (r < 0) { --q; r += d; } while (r >= d) { ++q; r -= d; }
}
/// What ticket t is, in the second and in the third part.  Computed anew for every ticket: nothing of it has to stay in registers during a matrix product
struct MoepHead2 {                                                       // the plan's numbers
    int tokens, units, token_blocks;
    XE2_FN explicit MoepHead2(MoepPtrs& p) { const es::simd<int32_t, 2> h = ld_cached<int32_t, 2>(p.template get<kpPlan>()); tokens = h[0]; units = h[1]; token_blocks = (tokens + kMoepBlock - 1) / kMoepBlock; }
};
struct MoepUp {                                                          // b >= 0: block b of unit u.  b < 0: unit u has to be packed, or nothing if u < 0.  end: the part is over
    int u = -1, b = -1; bool end = false;
    XE2_FN MoepUp(const MoepArgs& a, int t) {
        MoepPtrs p(a.layer); MoepNums n(a.layer); const MoepHead2 h(p); const int blocks = n.template get<knBlocks>(); int lag = n.template get<knLag>(); if (lag > h.units) lag = h.units;
        const int x = t - h.token_blocks; if (x < lag) { u = x; return; }               // the first tickets pack units 0 .. lag - 1; then for every unit: its blocks, and one more unit to pack
        moep_divide(x - lag, blocks + 1, u, b); end = u >= h.units;
        if (b == blocks) { b = -1; u += lag; if (u >= h.units) u = -1; }
    }
};
struct MoepDown {                                                        // ticket j of chunk c, down or gather.  end: the launch is over
    int c, j, units, tokens, downs, gathers; bool gather, end = false;   // downs, gathers: tickets per chunk
    XE2_FN MoepDown(const MoepArgs& a, int t) {
        MoepPtrs p(a.layer); MoepNums n(a.layer); const MoepHead2 h(p); const int k = n.template get<knUnit>(), g = n.template get<knGather>(), chunks = n.template get<knChunks>(); int lag = n.template get<knLag>(); if (lag > h.units) lag = h.units;
        units = h.units; tokens = h.tokens; downs = (units + (1 << k) - 1) >> k; gathers = (tokens + (kMoepThreads << g) - 1) >> (5 + g);
        // down 0 | down 1, gather 0 | down 2, gather 1 | .. | gather chunks - 1.  One chunk between the two, so that a gather ticket rarely has to wait
        int x = t - h.token_blocks - lag - units * (n.template get<knBlocks>() + 1); c = 0; j = x; gather = false; if (x < downs) return;
        x -= downs; const int round = downs + gathers, rest = x - (chunks - 1) * round;
        if (rest >= 0) { c = chunks - 1; j = rest; gather = true; end = rest >= gathers; return; }
        moep_divide(x, round, c, j); gather = j >= downs; if (gather) j -= downs; else ++c;
    }
};

/// rows: the 32 tokens of block b, one per thread.  Where its results will be, and its input as int8 values
template <Act T> XE2_FN int moep_rows(const MoepArgs& a, int b, int tokens, int lid) {
    const int m = b * kMoepBlock + lid; if (m >= tokens) return kMoepRows;
    MoepPtrs p(a.layer); MoepNums n(a.layer); uint8_t* const plan = p.template get<kpPlan>();
    {
        const es::simd<int32_t, 16> who = sync::ld<int32_t, 16>(plan + n.template get<knWho>() + (size_t) m * 64); es::simd<int32_t, 16> slot(-1); es::simd<uint32_t, 16> mask(0u);
        const uint8_t *place = plan + n.template get<knPlace>() + (size_t) (b * n.template get<knE>()) * 4, *masks = plan + n.template get<knMask>() + (size_t) (b * n.template get<knE>()) * 4;
        urange<kMoepTop>([&](auto k) XE2_LAMBDA { const int e = who[k]; if (e >= 0) { slot.template select<1, 1>(k) = sync::ld<int32_t, 1>(place + (size_t) e * 4); mask.template select<1, 1>(k) = sync::ld<uint32_t, 1>(masks + (size_t) e * 4); } });
        const uint32_t before = (1u << lid) - 1u;                        // the tokens of the block that come before this one
        urange<kMoepTop>([&](auto k) XE2_LAMBDA {
            if (who[k] >= 0) { const int s = (int) slot[k] + bits_in((uint32_t) mask[k] & before); slot.template select<1, 1>(k) = s; sync::put<int32_t, 1>(plan + n.template get<knTokensAt>() + (size_t) s * 4, es::simd<int32_t, 1>(m)); }
        });
        sync::put<int32_t, 16>(plan + n.template get<knSlotsAt>() + (size_t) m * 64, slot);
    }
    const int D = n.template get<knD>(), nb = moe3_blocks(D); const float* const x = reinterpret_cast<const float*>(p.template get<kpX>()) + (size_t) m * D; uint8_t* const out = p.template get<kpRows>() + (size_t) (m * nb) * kMoepRow;
    for (int c = 0; c < nb; ++c) {
        es::simd<float, 256> v = load_values_cut(x + c * 256, D - c * 256); es::simd<int8_t, 256> q; es::simd<float, 8> d; es::simd<uint32_t, 8> rec;
        quantize256<T>(v, q, d, rec);
        es::simd<uint32_t, 16> tail(0u); tail.template select<8, 1>(8) = es::simd<uint32_t, 8>(d.template bit_cast_view<uint32_t>());
        if constexpr (T == Act::Q8_K) tail.template select<8, 1>(0) = half_sums(rec);
        sync::put<uint32_t, 64>(out + c * kMoepRow, es::simd<uint32_t, 64>(q.template bit_cast_view<uint32_t>())); sync::put<uint32_t, 16>(out + c * kMoepRow + 256, tail);
    }
    return kMoepRows;
}
XE2_FN es::simd<int32_t, 4> moep_unit(MoepPtrs& p, MoepNums& n, int u) { return ld_cached<int32_t, 4>(p.template get<kpPlan>() + n.template get<knUnitsAt>() + (size_t) u * 16); }
/// pack: the tokens of unit u, one per thread
template <Act T> XE2_FN int moep_pack(const MoepArgs& a, int u, int lid) {
    MoepPtrs p(a.layer); MoepNums n(a.layer); const es::simd<int32_t, 4> unit = moep_unit(p, n, u);
    moep_wait_wg(reinterpret_cast<uint32_t*>(p.template get<kpState>()), kMoepRows, MoepHead2(p).token_blocks, lid);
    if (lid < (int) unit[2]) {
        const int D = n.template get<knD>(), nb = moe3_blocks(D), m = sync::ld<int32_t, 1>(p.template get<kpPlan>() + n.template get<knTokensAt>() + (size_t) ((int) unit[1] + lid) * 4)[0];
        const uint8_t* const in = p.template get<kpRows>() + (size_t) (m * nb) * kMoepRow; uint8_t* out = p.template get<kpAct>() + (size_t) u * act2_stride(T, D);
        for (int c = 0; c < nb; ++c, out += act2_block(T)) {
            es::simd<uint32_t, 64> q = sync::ld<uint32_t, 64>(in + c * kMoepRow); es::simd<uint32_t, 16> tail = sync::ld<uint32_t, 16>(in + c * kMoepRow + 256);
            urange<8>([&](auto s) XE2_LAMBDA { sync::put<uint32_t, 8>(out + s * 1024 + lid * 32, es::simd<uint32_t, 8>(q.template select<8, 1>(8 * s))); });
            if constexpr (T != Act::Q8_K) urange<8>([&](auto s) XE2_LAMBDA { sync::put<uint32_t, 1>(out + 8192 + s * 128 + lid * 4, es::simd<uint32_t, 1>(tail.template select<1, 1>(8 + s))); });
            else { sync::put<uint32_t, 8>(out + 8192 + lid * 32, es::simd<uint32_t, 8>(tail.template select<8, 1>(0))); sync::put<uint32_t, 1>(out + 9216 + lid * 4, es::simd<uint32_t, 1>(tail.template select<1, 1>(8))); }
        }
    }
    return kMoepReady + u;
}

/// Formats whose decoding takes longer than the four matrix instructions for 32 tokens: a tile for 8 tokens would take just as long as one for 32, so there is only that one
template <class F> constexpr bool kMoepOneWidth = cost2<F>().decode > 4 * 17.5 * cost2<F>().dpas;
/// 16 rows x 8 G tokens of gate or up -> this thread's part of the local memory
template <class F, int G> XE2_FN void moep_up_tile(const Gemm2Args& g, int panel, int place, uint32_t mine, const Slm& slm) {
    es::simd<float, 128 * G> acc(0.0f);
    gemm2_tile<F, G, true>(acc, g, panel, 0, 0, place);
    urange<2 * G>([&](auto u) XE2_LAMBDA { slm.template store<float, 64>(mine + (uint32_t) (256 * u), es::simd<float, 64>(acc.template select<64, 1>(64 * u))); });
}
/// up: unit u, hidden rows 256 b .. 256 b + 255.  Even threads compute gate, odd ones up; then one token per thread.  What the ticket says is computed before the product and once more after it
template <class F, class FD> XE2_FN int moep_up(const MoepArgs& a, int t, int lid, const Slm& slm) {
    {
        const MoepUp k(a, t); const int u = k.u; const uint32_t mine = (uint32_t) lid * kMoepStep;
        MoepPtrs p(a.layer); MoepNums n(a.layer); const es::simd<int32_t, 4> unit = moep_unit(p, n, u); const int H = n.template get<knH>(), D = n.template get<knD>(), panel = k.b * 16 + lid / 2, ntok = unit[2];
        moep_wait_wg(reinterpret_cast<uint32_t*>(p.template get<kpState>()), kMoepReady + u, 1, lid);
        if (16 * panel < H) {
            const Gemm2Args g{expert_matrix(p.template get<kpExperts>(), (uint32_t) (int) unit[0], lid & 1), p.template get<kpAct>() + (size_t) u * act2_stride(F::A, D), nullptr, ntok, H, D, 1, 8, p.template get<kpTable>()};
            if constexpr (kMoepOneWidth<F>) moep_up_tile<F, 4>(g, panel, lid % 8, mine, slm);
            else { if (ntok > 16) moep_up_tile<F, 4>(g, panel, lid % 8, mine, slm); else if (ntok > 8) moep_up_tile<F, 2>(g, panel, lid % 8, mine, slm); else moep_up_tile<F, 1>(g, panel, lid % 8, mine, slm); }
        } else urange<8>([&](auto i) XE2_LAMBDA { slm.template store<float, 64>(mine + (uint32_t) (256 * i), es::simd<float, 64>(0.0f)); });                 // rows that only fill up the last 256
    }
    es::barrier();
    const MoepUp k(a, t); MoepPtrs p(a.layer); MoepNums n(a.layer); const int u = k.u, b = k.b, ntok = moep_unit(p, n, u)[2];
    if (lid < ntok) {
        es::simd<float, 256> g(0.0f), h(0.0f);                           // gate and up of this token.  A full write first: see gemm2_tile
        urange<16>([&](auto i) XE2_LAMBDA { g.template select<16, 1>(16 * i) = slm.template load<float, 16>((uint32_t) (2 * i * kMoepStep + lid * 64)); h.template select<16, 1>(16 * i) = slm.template load<float, 16>((uint32_t) ((2 * i + 1) * kMoepStep + lid * 64)); });
        const float lim = n.limit();
        urange<16>([&](auto i) XE2_LAMBDA {                              // clamped silu(g) * h (DSV41: limit > 0)
            es::simd<float, 16> v = g.template select<16, 1>(16 * i);
            es::simd<float, 16> u = h.template select<16, 1>(16 * i);
            if (lim > 0.0f) {
                v.merge(es::simd<float, 16>(lim), v > lim);
                u.merge(es::simd<float, 16>(lim), u > lim);
                u.merge(es::simd<float, 16>(-lim), u < -lim);
            }
            es::simd<float, 16> z = es::exp2(es::simd<float, 16>(v * -1.44269504f)) + 1.0f;
            h.template select<16, 1>(16 * i) = es::simd<float, 16>(v * es::inv(z) * u);
        });
        put_token2<FD::A>(p.template get<kpHidden>() + (size_t) u * act2_stride(FD::A, n.template get<knH>()) + (size_t) b * act2_block(FD::A), lid, h);
    }
    return kMoepReady + n.template get<knUnits>() + u;
}

/// 16 output rows x the tokens of a unit -> the lines of its slots
template <class F, int G> XE2_FN void moep_down_tile(const Gemm2Args& g, int panel, int row, uint8_t* out) {
    es::simd<float, 128 * G> acc(0.0f); const int ntok = g.M;
    gemm2_tile<F, G, true>(acc, g, panel, 0, 0, row);
    urange<2 * G>([&](auto u) XE2_LAMBDA {
        if (4 * u + 4 <= ntok) sync::put<float, 64>(out + u * 256, es::simd<float, 64>(acc.template select<64, 1>(64 * u)));
        else urange<3>([&](auto i) XE2_LAMBDA { if (4 * u + i < ntok) sync::put<float, 16>(out + (4 * u + i) * 64, es::simd<float, 16>(acc.template select<16, 1>(64 * u + 16 * i))); });
    });
}
/// down: teams of `rows` threads, one tile each; a team works on the same units, so it shares their hidden values in L1
template <class F> XE2_FN int moep_down(const MoepArgs& a, int t, int lid) {
    {
        const MoepDown k(a, t); MoepPtrs p(a.layer); MoepNums n(a.layer);
        if (k.c >= kMoepRing) moep_wait_wg(reinterpret_cast<uint32_t*>(p.template get<kpState>()), kMoepReady + 2 * n.template get<knUnits>() + n.template get<knChunks>() + k.c - kMoepRing, k.gathers, lid);
    }
    for (int s = 0;; ++s) {
        uint8_t *out, *hidden, *w, *table; int panel, row, rows, R, H, ntok;
        {
            const MoepDown k(a, t); MoepPtrs p(a.layer); MoepNums n(a.layer); uint32_t* const state = reinterpret_cast<uint32_t*>(p.template get<kpState>()); const int team = n.template get<knTeam>();
            rows = 1 << team; row = lid & (rows - 1); panel = (k.c << team) + row; R = n.template get<knR>(); H = n.template get<knH>(); const int u = (k.j << n.template get<knUnit>()) + (s << (5 - team)) + (lid >> team);
            if (s >= n.template get<knShare>() || u >= k.units || 16 * panel >= R) return kMoepReady + 2 * n.template get<knUnits>() + k.c;
            // ring wait hoisted to WG-leader above
            moep_wait(state, kMoepReady + n.template get<knUnits>() + u, n.template get<knBlocks>());
            const es::simd<int32_t, 4> unit = moep_unit(p, n, u); int ring = k.c; while (ring >= kMoepRing) ring -= kMoepRing;
            ntok = unit[2]; out = p.template get<kpLines>() + ((size_t) ((ring << team) + row) * n.template get<knSlots>() + (int) unit[1]) * 64; hidden = p.template get<kpHidden>() + (size_t) u * act2_stride(F::A, H);
            w = const_cast<uint8_t*>(expert_matrix(p.template get<kpExperts>(), (uint32_t) (int) unit[0], 2)); table = p.template get<kpTableDown>();
        }
        const Gemm2Args g{w, hidden, nullptr, ntok, R, H, 1, rows, table};
        if constexpr (kMoepOneWidth<F>) moep_down_tile<F, 4>(g, panel, row, out);
        else { if (ntok > 16) moep_down_tile<F, 4>(g, panel, row, out); else if (ntok > 8) moep_down_tile<F, 2>(g, panel, row, out); else moep_down_tile<F, 1>(g, panel, row, out); }
    }
}
/// gather: ticket j of chunk c, `gather` tokens per thread
XE2_FN int moep_gather(const MoepArgs& a, const MoepDown& k, int lid) {
    MoepPtrs p(a.layer); MoepNums n(a.layer); const int c = k.c, tokens = k.tokens, each = 1 << n.template get<knGather>(), rows = n.template get<knRows>(), R = n.template get<knR>(), top = n.template get<knTop>(), done = kMoepReady + 2 * n.template get<knUnits>() + c; const size_t line = (size_t) n.template get<knSlots>() * 64;
    int m = (k.j * kMoepThreads + lid) * each, ring = c; while (ring >= kMoepRing) ring -= kMoepRing;
    moep_wait_wg(reinterpret_cast<uint32_t*>(p.template get<kpState>()), done, k.downs, lid);
    for (int i = 0; i < each && m < tokens; ++i, ++m) {
        const uint8_t* const plan = p.template get<kpPlan>(); const es::simd<int32_t, 16> slot = sync::ld<int32_t, 16>(plan + n.template get<knSlotsAt>() + (size_t) m * 64); const es::simd<float, 16> w = ld_cached<float, 16>(plan + n.template get<knWeight>() + (size_t) m * 64);
        for (int q = 0; q < rows; q += 2) {                              // two tiles at a time: up to 32 loads on the way
            const uint8_t* const in = p.template get<kpLines>() + (size_t) (ring * rows + q) * line; const int r0 = 16 * (c * rows + q); if (r0 >= R) break;
            es::simd<float, 32 * kMoepTop> v(0.0f); es::simd<float, 32> sum(0.0f);
            urange<kMoepTop>([&](auto e) XE2_LAMBDA { if (e < top && (int) slot[e] >= 0) urange<2>([&](auto i) XE2_LAMBDA { v.template select<16, 1>(32 * e + 16 * i) = sync::ld<float, 16>(in + (size_t) i * line + (size_t) (int) slot[e] * 64); }); });
            urange<kMoepTop>([&](auto e) XE2_LAMBDA { if (e < top) sum = mul_add<32>(es::simd<float, 32>(v.template select<32, 1>(32 * e)), es::simd<float, 32>((float) w[e]), sum); });
            store_rows<16>(reinterpret_cast<float*>(p.template get<kpY>()) + (size_t) m * R, es::simd<float, 16>(sum.template select<16, 1>(0)), r0, R);
            if (r0 + 16 < R) store_rows<16>(reinterpret_cast<float*>(p.template get<kpY>()) + (size_t) m * R, es::simd<float, 16>(sum.template select<16, 1>(16)), r0 + 16, R);
        }
    }
    return done + n.template get<knChunks>();
}

/// one thread of a worker.  Launch a.workers groups of kMoepThreads threads with kMoepSlm bytes of local memory
template <class F, class FD> XE2_FN void moep_worker(const MoepArgs& a, int lid, const Slm& slm) {
    if (lid == 0) sync::drop_l1();                                       // the buffers are used by every layer
    int t = moep_next(a, lid, -1, slm);
    while (true) { MoepPtrs p(a.layer); const MoepHead2 h(p); if (t >= h.token_blocks) break; t = moep_next(a, lid, moep_rows<F::A>(a, t, h.tokens, lid), slm); }
    while (true) {
        const MoepUp k(a, t); if (k.end) break;
        t = moep_next(a, lid, k.b >= 0 ? moep_up<F, FD>(a, t, lid, slm) : k.u >= 0 ? moep_pack<F::A>(a, k.u, lid) : -1, slm);
    }
    while (true) {
        const MoepDown k(a, t); if (k.end) break;
        t = moep_next(a, lid, k.gather ? moep_gather(a, k, lid) : moep_down<FD>(a, t, lid), slm);
    }
    if (lid != 0) return;
    MoepPtrs p(a.layer); MoepNums n(a.layer); uint8_t* const state = p.template get<kpState>();
    if ((int) sync::add1(reinterpret_cast<uint32_t*>(state) + kMoepLeft) == a.workers - 1) {                                      // the last one out leaves the counters as it found them
        for (int i = 0; i < pad_to(2 * (n.template get<knUnits>() + n.template get<knChunks>()), 16); i += 16) sync::put<uint32_t, 16>(state + (kMoepReady + i) * 4, es::simd<uint32_t, 16>(0u));
        sync::put<uint32_t, 1>(state + 4 * kMoepRows, es::simd<uint32_t, 1>(0u)); sync::put<uint32_t, 2>(state, es::simd<uint32_t, 2>(0u));
        sync::fence_out();
    }
}

// ---------------------------------------------------------------------------------------------------- the plan of a routing that the CPU made (plain C++)
/// who[M][top]: experts of each token, -1: none.  weights: the same shape
inline std::vector<uint8_t> moep_plan(const MoepShape& z, int M, const int32_t* who, const float* weights) {
    const MoepLayout at{z.M, z.E, z.top}; const int E = pad_to(z.E, 16); std::vector<uint8_t> out(at.bytes(), 0); auto ints = [&](int where) { return reinterpret_cast<int32_t*>(out.data() + where); };
    MoepHead h{}; h.tokens = M; int32_t *w = ints(at.who_at()), *mask = ints(at.mask_at()), *place = ints(at.place_at()); auto* p = reinterpret_cast<float*>(ints(at.weight_at())); auto* unit = reinterpret_cast<MoepUnit*>(ints(at.units_at()));
    for (int m = 0; m < M; ++m) for (int k = 0; k < kMoepTop; ++k) { const int e = k < z.top ? who[(size_t) m * z.top + k] : -1; w[m * 16 + k] = e; if (e >= 0) p[m * 16 + k] = weights[(size_t) m * z.top + k], mask[m / 32 * E + e] |= (int32_t) (1u << (m % 32)); }
    for (int e = 0; e < z.E; ++e) {
        const int first = h.slots;
        for (int b = 0; b * 32 < M; ++b) { place[b * E + e] = h.slots; for (uint32_t v = (uint32_t) mask[b * E + e]; v; v &= v - 1) ++h.slots; }
        h.experts += h.slots > first; for (int s = first; s < h.slots; s += kMoepBlock) unit[h.units++] = {e, s, std::min(kMoepBlock, h.slots - s), 0};
    }
    std::memcpy(out.data(), &h, sizeof h); return out;
}
/// The same from lists per expert, as moe3_plan takes them: tokens token_offsets[i] .. token_offsets[i + 1] of active expert expert_ids[i]
inline std::vector<uint8_t> moep_plan(const MoepShape& z, int M, int active, const int32_t* expert_ids, const int32_t* token_offsets, const int32_t* tokens, const float* weights) {
    std::vector<int32_t> who((size_t) M * z.top, -1), n(M, 0); std::vector<float> w((size_t) M * z.top, 0.0f);
    for (int i = 0; i < active; ++i) for (int s = token_offsets[i]; s < token_offsets[i + 1]; ++s) { const int m = tokens[s]; if (n[m] == z.top) return {}; const size_t k = (size_t) m * z.top + n[m]++; who[k] = expert_ids[i]; w[k] = weights[s]; }      // more experts than `top`: nothing
    return moep_plan(z, M, who.data(), w.data());
}

}  // namespace strata::xe2
