// SPDX-License-Identifier: MIT
// xe2_moe3.hpp - a whole mixture-of-experts layer in ONE launch: gate, up, silu(gate) * up, int8 hidden values, down, and y[token] = sum over its experts of p * down.
//
// Why one launch: with one launch per matrix a layer of 8 experts costs 24 submissions, and between two launches the GPU runs empty.
//
// Workers and tickets.  The launch is `workers` work-groups of 32 threads, two per Xe core.  Each takes tickets from a counter in device memory until none is left:
//   tickets 0 .. nup - 1    one block of 256 hidden rows of one expert (or a half or a quarter of it): gate and up together
//   then ndown tickets      `rows` tiles of 16 output rows, all experts of up to 32 tokens
// With more than 32 tokens (several batches) the tickets that need the same weights follow one another.  They then run at about the same time and share the weights in L2, so VRAM is read once
// and not once per batch.
// A "down" ticket waits until the hidden values it needs are there.  This cannot lock up: such a ticket is only given out after every "up" ticket was, so those are in the hands of
// groups that are already running, and they never wait for anything.  The order in which the GPU starts work-groups does not matter.  As a safety net a thread stops waiting after a
// while and counts that in the state (Moe3State::gave_up), so a mistake gives a wrong result and not a hung GPU.
// While a "down" ticket waits it fetches its weights into L2, so VRAM stays busy when the "up" part runs out of work.
//
// Masked or packed.  An entry of the plan is one expert with up to 32 tokens.
//   masked: the entry covers all tokens of the batch, in their usual order, and tokens that were not routed to the expert have weight 0.  All experts read the activations of the batch:
//           nothing is copied or sorted.  The matrix unit works on 8 tokens at a time, so up to 8 tokens this costs nothing at all.
//   packed: the entry has only its own tokens, and an activation block of its own (quantize2 with a pick list, one launch before this one).
#pragma once
#include "xe2_gemm2.hpp"
#include "xe2_sync.hpp"

#include <cmath>
#include <vector>

namespace strata::xe2 {

struct Moe3Expert { const uint8_t *gate, *up, *down, *unused; };         // one per expert of the layer, in device memory, written once
struct Moe3Entry { int32_t expert, first, ntok, act; };                  // slots[first .. first + ntok); act: which group of 32 tokens in the activation buffer
struct Moe3Slot { int32_t tok; float p; };                               // token index in y, router weight (0: not for this expert)
struct Moe3Head {                                                        // what the workers have to do; made on the CPU (moe3_plan) or by a kernel (router)
    int32_t nup, ndown, entries, batches;                                // tickets of both kinds; entries of all batches; a batch: up to 32 tokens
    int32_t pieces;                                                      // 1, 2 or 4: tickets per block of 256 hidden rows, each with 1 / pieces of its rows and that many threads along K
    int32_t ksplit, parts, rows;                                         // down: threads along K per expert, threads that share the experts of a tile, tiles per ticket.  parts * rows <= 32
    int32_t down_groups, M;                                              // tickets per batch; tokens
    int32_t order_at, unused[5];                                         // place in the plan of int32 [entries * blocks per entry]: which block comes when.  0: as they are numbered
};
static_assert(sizeof(Moe3Expert) == 32 && sizeof(Moe3Entry) == 16 && sizeof(Moe3Slot) == 8 && sizeof(Moe3Head) == 64);
/// Where things are in the plan buffer.  The sizes are upper limits; what is really there says the head.
struct Moe3Layout {
    int batches, entries, slots, blocks = 0;                             // blocks: entries * moe3_blocks(H), needed for more than one batch
    constexpr int begin_at() const { return 64; }                        // int32 [batches + 1]: first entry of each batch
    constexpr int entries_at() const { return 64 + pad_to(4 * (batches + 1), 64); }
    constexpr int slots_at() const { return entries_at() + pad_to(16 * entries, 64); }
    constexpr int order_at() const { return slots_at() + pad_to(8 * slots, 64); }
    constexpr int bytes() const { return order_at() + pad_to(4 * blocks, 64); }
};
/// Everything about a layer that stays the same from launch to launch.  In device memory, written once (Moe3Layer::of), so that the kernel has only two pointers as arguments:
/// the inner loop needs the registers, and a recorded command list can be replayed as it is, because only the content of the plan changes.
struct Moe3Layer {
    const Moe3Expert* experts;
    const uint8_t* act;                                                  // quantized input in the layout of xe2_gemm2.hpp
    uint8_t* h;                                                          // scratch: moe3_hidden_bytes
    uint32_t* state;                                                     // scratch: moe3_state_bytes.  Zero before the first launch; every launch leaves it that way
    float* y;                                                            // [M][R], overwritten
    const uint8_t *table, *table_down;                                   // codebooks of the format of gate and up, and of the format of down, or null
    uint64_t unused;
    int32_t D, H, R;                                                     // width of the input; hidden width of an expert; width of the output (mostly = D).  D and H: multiples of the block size
    int32_t entries, begin_at, entries_at, slots_at; float limit; int32_t more[8]; // from Moe3Layout + optional SwiGLU clamp limit (DSV41: 10.0f, 0 = unclamped)
    static Moe3Layer of(const Moe3Layout& at, const Moe3Expert* experts, const uint8_t* act, uint8_t* h, uint32_t* state, float* y, int D, int H, int R, const uint8_t* table = nullptr, const uint8_t* table_down = nullptr, float limit = 0.0f) {
        return {experts, act, h, state, y, table, table_down, 0, D, H, R, at.entries, at.begin_at(), at.entries_at(), at.slots_at(), limit, {}};
    }
};
static_assert(sizeof(Moe3Layer) == 128);
struct Moe3Args { const Moe3Layer* layer; const uint8_t* plan; int workers; };                                                   // workers: work-groups of the launch
constexpr int kMoe3Threads = 32, kMoe3Batch = 32;                        // threads per worker, tokens per batch
constexpr int moe3_blocks(int H) { return (H + 255) / 256; }
template <int G> constexpr int moe3_slm(int M) { return kMoe3Threads * 64 * std::max(8 * G, std::min(M, kMoe3Batch)); }          // at most 64 KB: two workers fit on a core
constexpr size_t moe3_float_bytes(int entries, int H) { return (size_t) entries * moe3_blocks(H) * 32 * 1024; }               // the hidden values before they are quantized
constexpr size_t moe3_hidden_bytes(Act t, int entries, int H) { return (size_t) entries * act2_stride(t, H) + moe3_float_bytes(entries, H); }
enum Moe3State : int { kTicket = 0, kLeft = 1, kGaveUp = 2, kReady = 16 };                                                     // then: blocks ready [entries], pieces done [entries * blocks]
constexpr size_t moe3_state_bytes(int entries, int H) { return 64 + (size_t) pad_to(entries * (1 + moe3_blocks(H)), 16) * 4; }

// ---------------------------------------------------------------------------------------------------- the kernel
/// bytes of 16 rows
template <class F> constexpr size_t weight_stride(int K) { if constexpr (IsRaw<F>::value) return (size_t) 16 * (size_t) (K / F::BW * F::BB); else return panel_stride<F>(K); }
/// The arguments, loaded where they are needed and forgotten again: nothing of this has to stay in registers during the matrix product
struct Moe3Ptrs {
    es::simd<uint32_t, 16> v;
    XE2_FN explicit Moe3Ptrs(const Moe3Layer* l) : v(ld_cached<uint32_t, 16>(reinterpret_cast<const uint8_t*>(l))) {}
    template <int I> XE2_FN uint8_t* get() { es::simd<uint64_t, 1> p = v.template bit_cast_view<uint64_t>().template select<1, 1>(I); return reinterpret_cast<uint8_t*>((uintptr_t) (uint64_t) p[0]); }
};
struct Moe3Nums {
    int D, H, R, entries, begin_at, entries_at, slots_at;
    float limit;
    XE2_FN explicit Moe3Nums(const Moe3Layer* l) {
        es::simd<int32_t, 8> v = ld_cached<int32_t, 8>(reinterpret_cast<const uint8_t*>(l) + 64); D = v[0]; H = v[1]; R = v[2]; entries = v[3]; begin_at = v[4]; entries_at = v[5]; slots_at = v[6];
        es::simd<float, 8> vf = v.template bit_cast_view<float>();
        limit = vf[7];
    }
};
enum : int { kExperts, kAct, kHidden, kState, kOut, kTable, kTableDown };                                                        // pointers of Moe3Layer
XE2_FN const uint8_t* expert_matrix(const uint8_t* experts, uint32_t expert, int which) {                                       // which: 0 gate, 1 up, 2 down
    es::simd<uint32_t, 2> v = ld_cached<uint32_t, 2>(experts + (size_t) expert * sizeof(Moe3Expert) + which * 8); es::simd<uint64_t, 1> p = v.template bit_cast_view<uint64_t>();
    return reinterpret_cast<const uint8_t*>((uintptr_t) (uint64_t) p[0]);
}
/// token k of a batch-layout activation block <- 256 values
template <Act T> XE2_FN void put_token2(uint8_t* out, int k, es::simd<float, 256>& v) {
    es::simd<int8_t, 256> q; es::simd<float, 8> d; es::simd<uint32_t, 8> rec;
    quantize256<T>(v, q, d, rec);
    urange<8>([&](auto s) XE2_LAMBDA { sync::put<uint32_t, 8>(out + s * 1024 + k * 32, es::simd<uint32_t, 8>(q.template bit_cast_view<uint32_t>().template select<8, 1>(8 * s))); });
    if constexpr (T != Act::Q8_K) urange<8>([&](auto s) XE2_LAMBDA { sync::put<float, 1>(out + 8192 + s * 128 + k * 4, es::simd<float, 1>(d.template select<1, 1>(s))); });
    else { sync::put<uint32_t, 8>(out + 8192 + k * 32, half_sums(rec)); sync::put<float, 1>(out + 9216 + k * 4, es::simd<float, 1>(d.template select<1, 1>(0))); }
}
/// thread 0 -> all threads of the group, each in its own part of local memory, so nobody has to wait before using that memory again
XE2_FN void tell_all(const Slm& slm, uint32_t step, uint32_t v) { urange<kMoe3Threads>([&](auto i) XE2_LAMBDA { slm.template store<uint32_t, 1>(i * step, es::simd<uint32_t, 1>(v)); }); }

/// an "up" ticket.  block: number of the block of 256 hidden rows, counted over all entries
template <class F, class FD, int G> XE2_FN void moe3_up(const Moe3Args& a, int S, int block, int piece, int lid, uint32_t step, const Slm& slm) {
    constexpr int T = 8 * G; const int team = lid / (2 * S), mate = lid % (2 * S), tile = piece * (16 / S) + team;                // 2 S threads per tile: S for gate, S for up
    const uint32_t mine = (uint32_t) lid * step; int e, b, ntok;
    {
        es::simd<float, 16 * T> acc(0.0f);                               // stays zero for rows that only pad the last 256
        {
            const Moe3Nums n(a.layer); const int hb = moe3_blocks(n.H); e = block / hb; b = block - e * hb;
            es::simd<uint32_t, 4> en = ld_cached<uint32_t, 4>(a.plan + n.entries_at + (size_t) e * 16); ntok = (int) (uint32_t) en[2];
            if (16 * (b * 16 + tile) < n.H) {
                Moe3Ptrs p(a.layer); const uint8_t* w = expert_matrix(p.template get<kExperts>(), (uint32_t) en[0], mate < S ? 0 : 1);
                gemm2_tile<F, G, true>(acc, Gemm2Args{w, p.template get<kAct>() + (size_t) (uint32_t) en[3] * act2_stride(F::A, n.D), nullptr, ntok, n.H, n.D, S, 8, p.template get<kTable>()}, b * 16 + tile, 0, mate % S, lid / S % 8);
            }
        }
        urange<2 * G>([&](auto u) XE2_LAMBDA { slm.template store<float, 64>(mine + (uint32_t) (256 * u), acc.template select<64, 1>(64 * u)); });
    }
    es::barrier();
    const Moe3Nums n(a.layer); Moe3Ptrs p(a.layer); uint8_t* const hidden = p.template get<kHidden>(); uint32_t* const ready = reinterpret_cast<uint32_t*>(p.template get<kState>()) + kReady;
    uint8_t* const fl = hidden + (size_t) n.entries * act2_stride(FD::A, n.H) + (size_t) block * 32768;                           // [32 tokens][256] floats
    const uint32_t first = (uint32_t) (team * 2 * S) * step;
    for (int k = ntok * mate / (2 * S); k < ntok * (mate + 1) / (2 * S); ++k) {                                                   // the 2 S threads of a tile share its tokens
        const uint32_t at = first + (uint32_t) k * 64;
        es::simd<float, 16> g = slm.template load<float, 16>(at), u = slm.template load<float, 16>(at + (uint32_t) S * step);
        for (int s = 1; s < S; ++s) { g += slm.template load<float, 16>(at + (uint32_t) s * step); u += slm.template load<float, 16>(at + (uint32_t) (S + s) * step); }
        if (n.limit > 0.0f) {
            const float lim = n.limit;
            g.merge(es::simd<float, 16>(lim), g > lim);
            u.merge(es::simd<float, 16>(lim), u > lim);
            u.merge(es::simd<float, 16>(-lim), u < -lim);
        }
        es::simd<float, 16> z = es::exp2(es::simd<float, 16>(g * -1.44269504f)) + 1.0f;                                          // silu(g) * u = g / (1 + exp(-g)) * u
        sync::put<float, 16>(fl + k * 1024 + tile * 64, es::simd<float, 16>(g * es::inv(z) * u));
    }
    sync::fence_out();
    es::barrier();
    if (S > 1) {                                                         // the group that finishes the last piece of a block quantizes the block
        if (lid == 0) tell_all(slm, step, sync::add1(ready + n.entries + block));
        es::barrier();
        if ((int) (uint32_t) slm.template load<uint32_t, 1>(mine)[0] != S - 1) return;
    }
    if (lid < ntok) {                                                    // one token per thread
        es::simd<float, 256> v; urange<4>([&](auto i) XE2_LAMBDA { v.template select<64, 1>(64 * i) = sync::ld<float, 64>(fl + lid * 1024 + 256 * i); });
        put_token2<FD::A>(hidden + (size_t) e * act2_stride(FD::A, n.H) + (size_t) b * act2_block(FD::A), lid, v);
    }
    sync::fence_out();
    es::barrier();
    if (lid == 0) sync::add1(ready + e);
}

/// share s of ks of one tile of weights goes to L2.  Rows in GGUF order end with row R: nothing after it is touched
template <class F> XE2_FN void moe3_fetch(const uint8_t* w, int R, int H, int panel, int s, int ks) {
    size_t bytes = weight_stride<F>(H); w += (size_t) panel * bytes;
    if constexpr (IsRaw<F>::value) { if (R - 16 * panel < 16) bytes = bytes / 16 * (size_t) (R - 16 * panel); }
    for (size_t i = bytes * s / ks / 256; i < (bytes * (s + 1) / ks + 255) / 256; ++i) sync::fetch_l2(w + i * 256);
}
/// waits until the hidden values of entry e are complete.  The first time a thread has to wait it uses the time: the weights of its units u .. u1 - 1 go to L2.   false: gave up
template <class F> XE2_FN bool moe3_wait(const Moe3Args& a, int e0, int u, int u1, int ks, int panel, bool& fetched) {
    const Moe3Nums n(a.layer); Moe3Ptrs p(a.layer); uint32_t* const state = reinterpret_cast<uint32_t*>(p.template get<kState>()); const uint32_t* ready = state + kReady + e0 + u / ks; const int blocks = moe3_blocks(n.H);
    if ((int) sync::look(ready) >= blocks) return true;
    if (!fetched) {
        fetched = true;
        for (int v = u; v < u1; ++v) {
            es::simd<uint32_t, 1> x = ld_cached<uint32_t, 1>(a.plan + n.entries_at + (size_t) (e0 + v / ks) * 16);
            moe3_fetch<F>(expert_matrix(p.template get<kExperts>(), (uint32_t) x[0], 2), n.R, n.H, panel, v % ks, ks);
        }
    }
    for (uint32_t polls = 0; (int) sync::look(ready) < blocks; sync::breathe()) if (++polls == sync::kPatience) { sync::add1(state + kGaveUp); return false; }
    return true;
}
/// a "down" ticket: `rows` tiles of batch `batch`, starting with tile `panel0`
template <class F, int G> XE2_FN void moe3_down(const Moe3Args& a, int batch, int panel0, int rows, int parts, int ks, int M, int lid, uint32_t step, const Slm& slm) {
    constexpr int T = 8 * G; const int part = lid % parts, row = lid / parts, panel = panel0 + row, t0 = batch * kMoe3Batch, nt = M - t0 < kMoe3Batch ? M - t0 : kMoe3Batch;
    const uint32_t base = (uint32_t) lid * step; bool mine = row < rows; // threads without a tile still have to reach the barrier
    if (mine) {
        int e0, u, u1; { const Moe3Nums n(a.layer); mine = 16 * panel < n.R; es::simd<int32_t, 2> be = ld_cached<int32_t, 2>(a.plan + n.begin_at + batch * 4); e0 = be[0]; const int units = ((int) be[1] - e0) * ks; u = units * part / parts; u1 = units * (part + 1) / parts; }
        if (mine) {
            for (int m = 0; m < nt; ++m) slm.template store<float, 16>(base + (uint32_t) (64 * m), es::simd<float, 16>(0.0f));
            bool fetched = false, wait = true;
            for (; u < u1; ++u) {                                        // a unit: one expert, or one of its ranges of K
                if (wait) wait = moe3_wait<F>(a, e0, u, u1, ks, panel, fetched);
                es::simd<float, 16 * T> acc(0.0f);
                {
                    const Moe3Nums n(a.layer); const int e = e0 + u / ks; es::simd<uint32_t, 4> en = ld_cached<uint32_t, 4>(a.plan + n.entries_at + (size_t) e * 16); Moe3Ptrs p(a.layer);
                    gemm2_tile<F, G, true>(acc, Gemm2Args{expert_matrix(p.template get<kExperts>(), (uint32_t) en[0], 2), p.template get<kHidden>() + (size_t) e * act2_stride(F::A, n.H), nullptr, (int) (uint32_t) en[2], n.R, n.H, ks, rows, p.template get<kTableDown>()}, panel, 0, u % ks, row);
                }
                const Moe3Nums n(a.layer); es::simd<int32_t, 4> en = ld_cached<int32_t, 4>(a.plan + n.entries_at + (size_t) (e0 + u / ks) * 16); const uint8_t* slots = a.plan + n.slots_at + (size_t) (uint32_t) (int) en[1] * 8; const int ntok = en[2];
                urange<T>([&](auto i) XE2_LAMBDA {
                    if (i < ntok) {
                        es::simd<uint32_t, 2> slot = ld_cached<uint32_t, 2>(slots + i * 8);
                        const float w = es::simd<float, 2>(slot.template bit_cast_view<float>())[1];
                        if (w != 0.0f) {
                            const uint32_t to = base + ((uint32_t) slot[0] - (uint32_t) t0) * 64;
                            slm.template store<float, 16>(to, mul_add<16>(acc.template select<16, 1>(16 * i), es::simd<float, 16>(w), slm.template load<float, 16>(to)));
                        }
                    }
                });
            }
        }
    }
    if (parts > 1) es::barrier();
    if (!mine) return;
    const Moe3Nums n(a.layer); Moe3Ptrs p(a.layer); float* const y = reinterpret_cast<float*>(p.template get<kOut>()) + (size_t) t0 * n.R;
    for (int m = nt * part / parts; m < nt * (part + 1) / parts; ++m) {  // each thread adds up its share of the tokens
        const uint32_t from = (uint32_t) (lid - part) * step + (uint32_t) (m * 64); es::simd<float, 16> sum = slm.template load<float, 16>(from);
        for (int q = 1; q < parts; ++q) sum += slm.template load<float, 16>(from + (uint32_t) q * step);
        store_rows<16>(y + (size_t) m * n.R, sum, panel * 16, n.R);
    }
}
/// the next ticket of this worker, the same number in all of its threads
XE2_FN int next_ticket(const Moe3Args& a, int lid, uint32_t step, const Slm& slm) {
    es::barrier();                                                       // nobody uses the local memory of the last ticket any more
    if (lid == 0) { Moe3Ptrs p(a.layer); tell_all(slm, step, sync::add1(reinterpret_cast<uint32_t*>(p.template get<kState>()) + kTicket)); }
    es::barrier();
    return (int) (uint32_t) slm.template load<uint32_t, 1>((uint32_t) lid * step)[0];
}
/// one thread of a worker.  F: format of gate and up, FD: of down.  Launch a.workers groups of kMoe3Threads threads with moe3_slm<G>(M) bytes of local memory; step: that / kMoe3Threads
/// Numbers are given out in order, so a worker never gets an "up" ticket after a "down" ticket.  Two loops one after the other therefore do the same as one loop, and the compiler sees that the
/// registers of both parts are never needed at the same time.  In one loop most formats need scratch memory with 32 tokens.
template <class F, class FD, int G> XE2_FN void moe3_worker(const Moe3Args& a, int lid, uint32_t step, const Slm& slm) {
    if (lid == 0) sync::drop_l1();                                       // the buffer of the hidden values is used by every layer
    int t = next_ticket(a, lid, step, slm);
    while (true) {
        es::simd<int32_t, 16> h = ld_cached<int32_t, 16>(a.plan); if (t >= h[0]) break;                                           // the fields of Moe3Head
        const int S = h[4], at = h[10]; int block = t / S; const int piece = t - block * S; if (at) block = es::simd<int32_t, 1>(ld_cached<int32_t, 1>(a.plan + at + (size_t) block * 4))[0];
        moe3_up<F, FD, G>(a, S, block, piece, lid, step, slm);
        t = next_ticket(a, lid, step, slm);
    }
    while (true) {
        es::simd<int32_t, 16> h = ld_cached<int32_t, 16>(a.plan); const int d = t - h[0]; if (d >= h[1]) break;
        const int batches = h[3], rows = h[7], group = d / batches; moe3_down<FD, G>(a, d - group * batches, group * rows, rows, h[6], h[5], h[9], lid, step, slm);
        t = next_ticket(a, lid, step, slm);
    }
    if (lid != 0) return;
    const Moe3Nums n(a.layer); Moe3Ptrs p(a.layer); uint8_t* const state = p.template get<kState>();
    if ((int) sync::add1(reinterpret_cast<uint32_t*>(state) + kLeft) == a.workers - 1) {                                          // the last one out leaves the counters as it found them
        for (int i = 0; i < pad_to(n.entries * (1 + moe3_blocks(n.H)), 16); i += 16) sync::put<uint32_t, 16>(state + (kReady + i) * 4, es::simd<uint32_t, 16>(0u));
        sync::put<uint32_t, 2>(state, es::simd<uint32_t, 2>(0u));
        sync::fence_out();
    }
}

// ---------------------------------------------------------------------------------------------------- the plan (plain C++)
struct Moe3Shape { int M, D, H, R, cores; Cost2 up = {}, down = {}; };    // tokens; widths as in Moe3Layer; Xe cores of the GPU (max_compute_units / 8); cost2<F>() of both formats
/// How to cut a layer: estimated with the constants of plan_gemm2, for `entries` experts per batch
struct Moe3Cut { int pieces, ksplit, parts, rows; };
inline Moe3Cut moe3_cut(int entries, int batches, int tokens, const Moe3Shape& z) {
    const int G = tokens / 8, workers = 2 * std::max(1, z.cores), hb = moe3_blocks(z.H), db = moe3_blocks(z.D), panels = (z.R + 15) / 16, all = entries * batches;
    auto phase = [&](const Cost2& f, long tickets, double blocks, double tiles) {                                                 // tickets of 32 threads, each with `tiles` tiles of `blocks` blocks of 256 weights
        const double dp = G * f.dpas, subs = 8 * blocks * tiles, own = subs * (f.decode + 45 * dp), work = 8 * subs * std::max(17.5 * dp + 4, f.decode + 2.0 * G);              // 8 threads per engine
        const long waves = (tickets + workers - 1) / workers; const double fill = std::min(1.0, (double) tickets / waves / workers);
        return waves * (3500 + std::max(own, work * (0.5 + 0.5 * fill)));
    };
    Moe3Cut c{1, 1, 1, 32}; double best = 1e300;
    for (int s : {1, 2, 4}) if (s <= db) { const double t = phase(z.up, (long) all * hb * s, (double) ((db + s - 1) / s), 1); if (t < best * 0.98) best = t, c.pieces = s; }
    best = 1e300;
    for (int ks : {1, 2, 4}) if (ks <= hb)
        for (int parts : {1, 2, 4, 8, 16, 32}) {
            const int units = entries * ks, p = std::min(parts, units), share = (units + p - 1) / p, q = (units + share - 1) / share, rows = std::min(panels, 32 / q);      // q: the fewest threads with that share
            const double t = phase(z.down, (long) batches * ((panels + rows - 1) / rows), (double) ((hb + ks - 1) / ks), share) * (1 + 0.01 * q);
            if (t < best * 0.98) best = t, c.ksplit = ks, c.parts = q, c.rows = rows;
        }
    return c;
}
inline Moe3Head moe3_head_of(int entries, int batches, const Moe3Cut& c, const Moe3Shape& z, int order_at = 0) {
    Moe3Head h{}; h.order_at = order_at; h.entries = entries; h.batches = batches; h.pieces = c.pieces; h.ksplit = c.ksplit; h.parts = c.parts; h.rows = c.rows;
    h.nup = entries * moe3_blocks(z.H) * c.pieces; h.down_groups = ((z.R + 15) / 16 + c.rows - 1) / c.rows; h.ndown = h.down_groups * batches; h.M = z.M; return h;
}
/// The routing of a layer as the plan wants it.  tokens: per thread, 8, 16 or 32.  packed: act has to be made with quantize2(ActArgs{x, act, entries * 32, D}, pick)
/// at: where things are.  If the plan of the next step goes to the same device buffer, use one layout for all steps (largest sizes: `room`), because Moe3Layer has the places in it
struct Moe3Plan { std::vector<uint8_t> bytes; Moe3Layout at; int tokens = 8, entries = 0; bool packed = false; std::vector<int32_t> pick; };
/// lists[e]: the tokens (ascending) and weights of active expert expert_ids[e], token_offsets[e] .. token_offsets[e + 1].  mode: 0 masked, 1 packed, -1 the cheaper one
inline Moe3Plan moe3_plan(const Moe3Shape& z, int E, const int32_t* expert_ids, const int32_t* token_offsets, const int32_t* tokens, const float* weights, int mode = -1, const Moe3Layout* room = nullptr) {
    const int M = z.M, batches = (M + kMoe3Batch - 1) / kMoe3Batch; Moe3Plan p; int most = 0, active = 0; auto width = [](int n) { return n <= 8 ? 8 : n <= 16 ? 16 : 32; };
    std::vector<std::vector<int>> of(batches);                           // per batch: the experts with a token in it
    std::vector<std::vector<int>> lo(E, std::vector<int>(batches + 1));  // per expert: where the tokens of each batch start
    for (int e = 0; e < E; ++e) {
        int i = token_offsets[e];
        for (int b = 0; b < batches; ++b) { lo[e][b] = i; while (i < token_offsets[e + 1] && tokens[i] < (b + 1) * kMoe3Batch) ++i; const int n = i - lo[e][b]; if (n) of[b].push_back(e), ++active, most = std::max(most, n); }
        lo[e][batches] = i;
    }
    const int tm = width(std::min(M, kMoe3Batch)), tp = width(most); auto cost = [&](int T) { const Cost2& f = z.up; return std::max({17.5 * T / 8 * f.dpas + 4, f.decode + T / 4.0, f.bytes * 1.2}); };       // engine clocks per sub-block; 1.2 per byte: VRAM
    p.packed = mode < 0 ? tp < tm && cost(tp) * 1.15 < cost(tm) : mode == 1; p.tokens = p.packed ? tp : tm; p.entries = active;
    int slots = 0; for (int b = 0; b < batches; ++b) for (int e : of[b]) slots += p.packed ? lo[e][b + 1] - lo[e][b] : std::min(kMoe3Batch, M - b * kMoe3Batch);
    const int hb = moe3_blocks(z.H); p.at = {batches, active, slots, batches > 1 ? active * hb : 0}; if (room) p.at = *room; p.bytes.assign(p.at.bytes(), 0); if (p.packed) p.pick.assign((size_t) active * kMoe3Batch, -1);
    auto* begin = reinterpret_cast<int32_t*>(p.bytes.data() + p.at.begin_at()); auto* entry = reinterpret_cast<Moe3Entry*>(p.bytes.data() + p.at.entries_at()); auto* slot = reinterpret_cast<Moe3Slot*>(p.bytes.data() + p.at.slots_at());
    int n = 0, s = 0; size_t largest = 1;
    for (int b = 0; b < batches; ++b) {
        begin[b] = n; largest = std::max(largest, of[b].size());
        for (int e : of[b]) {
            const int t0 = b * kMoe3Batch, nt = std::min(kMoe3Batch, M - t0), i0 = lo[e][b], i1 = lo[e][b + 1];
            if (p.packed) { entry[n] = {expert_ids[e], s, i1 - i0, n}; for (int i = i0; i < i1; ++i) { p.pick[(size_t) n * kMoe3Batch + i - i0] = tokens[i]; slot[s++] = {tokens[i], weights[i]}; } }
            else { entry[n] = {expert_ids[e], s, nt, b}; for (int m = 0; m < nt; ++m) slot[s + m] = {t0 + m, 0.0f}; for (int i = i0; i < i1; ++i) slot[s + tokens[i] - t0].p = weights[i]; s += nt; }
            ++n;
        }
    }
    begin[batches] = n; const bool sorted = batches > 1 && p.at.blocks >= n * hb;
    if (sorted) {                                                        // expert by expert, block by block, and the batches of a block together
        auto* order = reinterpret_cast<int32_t*>(p.bytes.data() + p.at.order_at()); std::vector<std::vector<int>> mine(E);        // the entries of each expert
        for (int b = 0, k = 0; b < batches; ++b) for (int e : of[b]) mine[e].push_back(k++);
        for (int e = 0; e < E; ++e) for (int i = 0; i < hb; ++i) for (int k : mine[e]) *order++ = k * hb + i;
    }
    const Moe3Head h = moe3_head_of(n, batches, moe3_cut((int) largest, batches, p.tokens, z), z, sorted ? p.at.order_at() : 0); std::memcpy(p.bytes.data(), &h, sizeof h);
    return p;
}

}  // namespace strata::xe2
