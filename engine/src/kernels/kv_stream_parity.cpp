// src/kernels/kv_stream_parity.cpp - KV streaming (kv_stream.hpp) against a fully resident pool (GPU, no model).
//
// Decodes a synthetic sequence twice: into a fully resident pool with the identity page table, and into a streamed
// layer (host copy + a small VRAM slot pool that must evict constantly). Every few cells a batch of 1-8 queries
// with selections shaped like the indexer's (whole 4-cell blocks, a partial threshold block, the tail block, half of
// them recent) is attended in both; `kv_stream_resolve` runs before the streamed attention. Checks:
//   1. the attention outputs are BITWISE equal (the streamed readers see exactly the resident values);
//   2. the residency map is consistent after every call (slot_block and page_table invert each other);
//   3. no call overflowed, and the hit/miss counters add up;
//   4. a ring (the MTP drafter's layout) restored from the host copy reads the same values as the resident pool.
//   5. a host copy registered in pieces (STRATA_KV_HOST_LAZY=1) stages and ring-restores across a piece's end.
// INT8, FP16, Q4_0 (PR #21) and hybrid K8V4 pools; K8V4's appends are the engine's folded calls (layer.cpp), its host
// copy written through kv_hybrid_k_half / kv_hybrid_v_half.
#include "strata/core/host_ranges.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_bench.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace k = strata::kernels;

namespace {
int g_fail = 0;
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 64), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 64), "memset");
    return p;
}
template <typename T> T* halloc(size_t n) {   // pinned, mapped; returns the device pointer
    void* h = nullptr;
    void* d = nullptr;
    ck(cudaHostAlloc(&h, n * sizeof(T) + 64, cudaHostAllocMapped), "hostalloc");
    std::memset(h, 0, n * sizeof(T) + 64);
    ck(cudaHostGetDevicePointer(&d, h, 0), "devptr");
    return (T*) d;
}

#if defined(__linux__)
struct LazyMapping {
    uint8_t* ptr = nullptr;
    size_t bytes = 0;
    std::vector<uint8_t*> pieces;
};

template <typename T> T* lalloc(size_t n, std::vector<LazyMapping>& owned) {
    const long ps = sysconf(_SC_PAGESIZE);
    const size_t pg = ps > 0 ? static_cast<size_t>(ps) : 4096u;
    const size_t bytes = (n * sizeof(T) + 64 + pg - 1) & ~(pg - 1);
    const size_t piece = ((bytes / 8) + pg - 1) & ~(pg - 1);
    void* m = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) { std::fprintf(stderr, "lazy copy: mmap failed\n"); std::exit(2); }
    uint8_t* h = static_cast<uint8_t*>(m);
    for (size_t i = 0; i < bytes; ++i) h[i] = static_cast<uint8_t>(i * 131 + i / 4096);
    LazyMapping lm{h, bytes, {}};
    for (size_t at = 0; at < bytes; at += piece) {
        const size_t len = std::min(piece, bytes - at);
        ck(cudaHostRegister(h + at, len, cudaHostRegisterPortable | cudaHostRegisterMapped), "register");
        strata::core::note_registered_range(h + at, len);
        lm.pieces.push_back(h + at);
    }
    void* d = nullptr;
    ck(cudaHostGetDevicePointer(&d, h, 0), "devptr");
    if (d != static_cast<void*>(h)) {
        std::fprintf(stderr, "lazy copy: the mapped copy is not at its host address\n");
        std::exit(2);
    }
    owned.push_back(std::move(lm));
    return reinterpret_cast<T*>(h);
}
#endif

struct Pools {   // one K/V pool set of `pages` pages
    k::KvHostPools p;   // reused as a plain pointer bundle
    bool lazy = false;
    std::vector<std::pair<const uint8_t*, size_t>> arrays;
#if defined(__linux__)
    std::vector<LazyMapping> lazy_owned;
    ~Pools() {
        for (const auto& lm : lazy_owned) {
            for (uint8_t* pc : lm.pieces) {
                (void) cudaHostUnregister(pc);
                strata::core::forget_registered_range(pc);
            }
            (void) munmap(lm.ptr, lm.bytes);
        }
    }
#endif
    template <typename T> T* take(size_t n, bool host) {
#if defined(__linux__)
        T* q = !host ? dalloc<T>(n) : lazy ? lalloc<T>(n, lazy_owned) : halloc<T>(n);
#else
        T* q = host ? halloc<T>(n) : dalloc<T>(n);
#endif
        arrays.push_back({reinterpret_cast<const uint8_t*>(q), n * sizeof(T)});
        return q;
    }
    void alloc(int64_t pages, const k::QsaShapes& s, int fmt, bool host) {
        const size_t rows = (size_t) pages * s.n_head_kv * s.page_size;
        if (fmt == k::kKvHybrid) {
            const size_t b = rows * k::kv_q4_bytes_per_head((int) s.head_dim);
            p.k_q = take<int8_t>(rows * s.head_dim, host);
            p.k_scale = take<uint16_t>(rows * 4, host);
            p.v_q4 = take<uint8_t>(b, host);
        } else if (fmt == k::kKvQ4) {
            const size_t b = rows * k::kv_q4_bytes_per_head((int) s.head_dim);
            p.k_q4 = take<uint8_t>(b, host);
            p.v_q4 = take<uint8_t>(b, host);
        } else if (fmt == k::kKvInt8) {
            p.k_q = take<int8_t>(rows * s.head_dim, host);
            p.v_q = take<int8_t>(rows * s.head_dim, host);
            p.k_scale = take<uint16_t>(rows * 4, host);
            p.v_scale = take<uint16_t>(rows * 4, host);
        } else {
            p.k_pool = take<uint16_t>(rows * s.head_dim, host);
            p.v_pool = take<uint16_t>(rows * s.head_dim, host);
        }
    }
    k::QsaAttnPools attn(const int32_t* table) const {
        k::QsaAttnPools a;
        a.k_pool = p.k_pool; a.v_pool = p.v_pool; a.k_q = p.k_q; a.v_q = p.v_q; a.k_scale = p.k_scale;
        a.v_scale = p.v_scale; a.k_q4 = p.k_q4; a.v_q4 = p.v_q4; a.page_table = table;
        return a;
    }
};

void append(const Pools& pl, const int32_t* table, const int32_t* step, const float* kc, const float* vc,
            const k::QsaShapes& s, int fmt, const k::KvHostPools* host) {
    if (fmt == k::kKvHybrid) {   // exactly as qsa_layer: each half folded onto its own pool, host copy by halves
        const k::KvHostPools hk = host ? k::kv_hybrid_k_half(*host) : k::KvHostPools{},
                             hv = host ? k::kv_hybrid_v_half(*host) : k::KvHostPools{};
        k::kv_append_q8_step(pl.p.k_q, pl.p.k_q, pl.p.k_scale, pl.p.k_scale, table, step, kc, kc, s, nullptr,
                             host ? &hk : nullptr);
        k::kv_append_q4_step(pl.p.v_q4, pl.p.v_q4, table, step, vc, vc, s, nullptr, host ? &hv : nullptr);
    } else if (fmt == k::kKvQ4) k::kv_append_q4_step(pl.p.k_q4, pl.p.v_q4, table, step, kc, vc, s, nullptr, host);
    else if (fmt == k::kKvInt8) k::kv_append_q8_step(pl.p.k_q, pl.p.v_q, pl.p.k_scale, pl.p.v_scale, table, step, kc, vc, s, nullptr, host);
    else k::kv_append_step(pl.p.k_pool, pl.p.v_pool, table, step, kc, vc, s, nullptr, host);
}

// A selection like qsa_block_topk's: ascending cells, whole blocks, the tail block's cells, and one partial block.
std::vector<int32_t> selection(int64_t n_kv, int64_t width, std::mt19937& rng) {
    std::vector<int32_t> ids;
    if (n_kv <= width) {
        for (int64_t c = 0; c < n_kv; ++c) ids.push_back((int32_t) c);
        return ids;
    }
    const int64_t n_bid = n_kv / 4, tail = n_kv - n_bid * 4;
    std::set<int64_t> blocks;
    const int64_t want_full = (width - tail) / 4, part = (width - tail) % 4;
    std::uniform_int_distribution<int64_t> any(0, n_bid - 1), recent(std::max<int64_t>(0, n_bid - 2048), n_bid - 1);
    while ((int64_t) blocks.size() < want_full + (part ? 1 : 0)) blocks.insert(rng() % 2 ? recent(rng) : any(rng));
    int64_t partial_block = part ? *std::next(blocks.begin(), (long) (rng() % blocks.size())) : -1;
    for (int64_t b : blocks) {
        const int64_t take = b == partial_block ? part : 4;
        for (int64_t i = 0; i < take; ++i) ids.push_back((int32_t) (b * 4 + i));
    }
    for (int64_t c = n_bid * 4; c < n_kv; ++c) ids.push_back((int32_t) c);
    std::sort(ids.begin(), ids.end());
    return ids;
}

bool run(int fmt) {
    const char* name = fmt == k::kKvHybrid ? "k8v4" : fmt == k::kKvQ4 ? "q4_0" : fmt == k::kKvInt8 ? "int8" : "fp16";
    k::QsaShapes s = k::qsa_real_shapes();
    const int64_t N = 40000, n_blocks = (N + 3) / 4, n_slots = 8 * 516 + 700;   // must evict: slots < blocks
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s), NQ = 8;
    const int64_t H = s.n_head_kv, D = s.head_dim, NH = s.n_head;
    std::mt19937 rng(7 + 4 * fmt);
    std::normal_distribution<float> nd(0.f, 1.f);

    Pools ref, slots, host;
    ref.alloc(n_blocks, s, fmt, false);
    slots.alloc(n_slots, s, fmt, false);
    host.alloc(n_blocks, s, fmt, true);
    int32_t* ident = dalloc<int32_t>(n_blocks);
    {
        std::vector<int32_t> t(n_blocks);
        for (int64_t i = 0; i < n_blocks; ++i) t[i] = (int32_t) i;
        ck(cudaMemcpy(ident, t.data(), n_blocks * 4, cudaMemcpyHostToDevice), "ident");
    }
    k::KvStreamMap m;
    m.page_table = dalloc<int32_t>(n_blocks);
    m.slot_block = dalloc<int32_t>(n_slots); m.slot_stamp = dalloc<int32_t>(n_slots); m.slot_ref = dalloc<int32_t>(n_slots);
    m.miss_block = dalloc<int32_t>(n_slots); m.miss_slot = dalloc<int32_t>(n_slots);
    m.ctl = dalloc<int32_t>(k::kKvCtlInts);
    m.n_blocks = n_blocks; m.n_slots = n_slots;
    k::kv_stream_reset(m, nullptr);

    float* kc = dalloc<float>(H * D);
    float* vc = dalloc<float>(H * D);
    int32_t* step = dalloc<int32_t>(k::kStepCount);
    int32_t* steps = dalloc<int32_t>(NQ * k::kStepCount);
    int32_t* ids = dalloc<int32_t>(NQ * cap);
    float* q = dalloc<float>(NQ * NH * D);
    const uint64_t scr = k::qsa_decode_attn_scratch_floats(cap, s);
    float* scratch = dalloc<float>(NQ * scr);
    float* out_ref = dalloc<float>(NQ * NH * D);
    float* out_str = dalloc<float>(NQ * NH * D);
    std::vector<float> hk(H * D), hv(H * D), hq(NQ * NH * D), a((size_t) NQ * NH * D), b2((size_t) NQ * NH * D);
    std::vector<int32_t> pt(n_blocks), sb(n_slots);

    int batches = 0, bad = 0;
    uint64_t expected_lookups = 0;
    for (int64_t pos = 0; pos < N; ++pos) {
        for (auto& x : hk) x = nd(rng) * ((pos % 17 == 0) ? 30.f : 1.f);
        for (auto& x : hv) x = nd(rng);
        const int32_t st[4] = {(int32_t) pos, (int32_t) (pos + 1), (int32_t) ((pos + 1) / 4), 0};
        ck(cudaMemcpy(kc, hk.data(), hk.size() * 4, cudaMemcpyHostToDevice), "k");
        ck(cudaMemcpy(vc, hv.data(), hv.size() * 4, cudaMemcpyHostToDevice), "v");
        ck(cudaMemcpy(step, st, sizeof(st), cudaMemcpyHostToDevice), "step");
        append(ref, ident, step, kc, vc, s, fmt, nullptr);
        append(slots, m.page_table, step, kc, vc, s, fmt, &host.p);
        if (pos % 131 != 130 && pos != N - 1) continue;
        // a batch: n_q queries at the last n_q positions (as a verify window), each with its own selection
        const int n_q = 1 + (int) (rng() % NQ);
        std::vector<int32_t> hids((size_t) NQ * cap, 0), hst(NQ * 4, 0);
        for (int t = 0; t < n_q; ++t) {
            const int64_t p = std::max<int64_t>(0, pos - (n_q - 1 - t)), n_kv = p + 1;
            const int64_t width = std::min<int64_t>(n_kv, cap);
            const std::vector<int32_t> sel = selection(n_kv, width, rng);
            if ((int64_t) sel.size() != width) { std::fprintf(stderr, "selection size %zu != %lld\n", sel.size(), (long long) width); return false; }
            std::copy(sel.begin(), sel.end(), hids.begin() + (size_t) t * cap);
            for (int64_t i = 0; i < width; ++i)
                if (i == 0 || (sel[(size_t) i] / s.page_size) != (sel[(size_t) (i - 1)] / s.page_size)) ++expected_lookups;
            hst[t * 4 + 0] = (int32_t) p; hst[t * 4 + 1] = (int32_t) n_kv; hst[t * 4 + 2] = (int32_t) (n_kv / 4);
            hst[t * 4 + 3] = (int32_t) width;
        }
        for (auto& x : hq) x = nd(rng);
        ck(cudaMemcpy(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "ids");
        ck(cudaMemcpy(steps, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice), "steps");
        ck(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "q");
        k::qsa_decode_attn_batch(q, ref.attn(ident), ids, steps, cap, s, scratch, out_ref, n_q, nullptr);
        k::kv_stream_resolve(m, slots.attn(m.page_table), host.p, fmt, ids, steps, n_q, cap, s, nullptr);
        k::qsa_decode_attn_batch(q, slots.attn(m.page_table), ids, steps, cap, s, scratch, out_str, n_q, nullptr);
        ck(cudaDeviceSynchronize(), "batch");
        ck(cudaMemcpy(a.data(), out_ref, (size_t) n_q * NH * D * 4, cudaMemcpyDeviceToHost), "a");
        ck(cudaMemcpy(b2.data(), out_str, (size_t) n_q * NH * D * 4, cudaMemcpyDeviceToHost), "b");
        if (std::memcmp(a.data(), b2.data(), (size_t) n_q * NH * D * 4) != 0) {
            if (bad++ < 5) std::fprintf(stderr, "  %s pos %lld n_q %d: streamed attention differs\n", name, (long long) pos, n_q);
        }
        // the map inverts itself
        ck(cudaMemcpy(pt.data(), m.page_table, n_blocks * 4, cudaMemcpyDeviceToHost), "pt");
        ck(cudaMemcpy(sb.data(), m.slot_block, n_slots * 4, cudaMemcpyDeviceToHost), "sb");
        int64_t resident = 0;
        for (int64_t bk = 0; bk < n_blocks; ++bk) {
            if (pt[bk] < -1 || pt[bk] >= n_slots || (pt[bk] >= 0 && sb[pt[bk]] != bk)) {
                if (bad++ < 5) std::fprintf(stderr, "  map broken at block %lld (table %d)\n", (long long) bk, pt[bk]);
                break;
            }
            resident += pt[bk] >= 0;
        }
        for (int64_t sl = 0; sl < n_slots; ++sl)
            if (sb[sl] >= 0 && pt[sb[sl]] != sl) { if (bad++ < 5) std::fprintf(stderr, "  slot %lld not in the table\n", (long long) sl); break; }
        ++batches;
    }
    const k::KvStreamCounters c = k::kv_stream_counters(m);
    std::printf("  %s: %d batches, %llu block lookups (expected %llu), %llu misses (%.1f%% hit), overflow %d, %d failures\n",
                name, batches, (unsigned long long) c.lookups, (unsigned long long) expected_lookups,
                (unsigned long long) c.misses,
                c.lookups ? 100.0 * (double) (c.lookups - c.misses) / (double) c.lookups : 0.0, (int) c.overflow, bad);
    if (c.overflow || c.overflow_count != 0 || c.calls != (uint64_t) batches || c.lookups != expected_lookups ||
        c.misses == 0 || c.misses >= c.lookups) ++bad;

#if defined(STRATA_HAS_KV_EXT)
    // Each refill either occupies a free slot or evicts a previous occupant.
    // Invalidating the cache between requests preserves only benchmark totals.
    k::kv_stream_invalidate(m, nullptr);
    k::KvBenchCounters total;
    if (!k::kv_bench_accumulate(m, k::kv_block_bytes(s, fmt), total)) return false;
    if (k::kv_bench_enabled()) {
        uint64_t occupied = 0;
        for (const auto block : sb) occupied += block >= 0;
        if (total.reads != c.lookups || total.misses != c.misses ||
            total.bytes != c.misses * k::kv_block_bytes(s, fmt) ||
            total.evictions + occupied != c.misses || total.overflow != 0) ++bad;
    } else if (total.reads || total.misses || total.evictions || total.bytes || total.overflow) ++bad;
    ck(cudaMemcpy(pt.data(), m.page_table, n_blocks * 4, cudaMemcpyDeviceToHost), "invalidated table");
    for (const auto slot : pt) if (slot != -1) ++bad;
#endif

    // 4. a ring over the same host copy: blocks [b1 - R, b1) restored, read through `b % R`
    {
        const int64_t R = 1500, b1 = n_blocks, b0 = b1 - R;
        Pools ring;
        ring.alloc(R, s, fmt, false);
        int32_t* rt = dalloc<int32_t>(n_blocks);
        k::kv_ring_table(rt, n_blocks, R, nullptr);
        k::kv_ring_restore(ring.attn(rt), host.p, fmt, b0, b1, R, s, nullptr);
        const int64_t width = cap;
        std::vector<int32_t> hids((size_t) cap), hst = {(int32_t) (N - 1), (int32_t) N, (int32_t) (N / 4), (int32_t) width};
        for (int64_t i = 0; i < width; ++i) hids[i] = (int32_t) (N - width + i);   // the window's last cells
        ck(cudaMemcpy(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "ids");
        ck(cudaMemcpy(steps, hst.data(), 16, cudaMemcpyHostToDevice), "steps");
        k::qsa_decode_attn_batch(q, ref.attn(ident), ids, steps, cap, s, scratch, out_ref, 1, nullptr);
        k::qsa_decode_attn_batch(q, ring.attn(rt), ids, steps, cap, s, scratch, out_str, 1, nullptr);
        ck(cudaDeviceSynchronize(), "ring");
        ck(cudaMemcpy(a.data(), out_ref, (size_t) NH * D * 4, cudaMemcpyDeviceToHost), "a");
        ck(cudaMemcpy(b2.data(), out_str, (size_t) NH * D * 4, cudaMemcpyDeviceToHost), "b");
        const bool ok = std::memcmp(a.data(), b2.data(), (size_t) NH * D * 4) == 0;
        std::printf("  %s ring restore: %s\n", name, ok ? "identical" : "DIFFERS");
        if (!ok) ++bad;
    }
#if defined(__linux__)
    // 5. STRATA_KV_HOST_LAZY's layout: a host copy registered in 8 ranges stages whole and ring-restores blocks
    //    spanning a registration boundary byte for byte (HIP refuses one copy across two ranges).
    {
        const int64_t R = 1500, b1 = n_blocks, b0 = b1 - R;
        Pools lazy, stage, ring;
        lazy.lazy = true;
        lazy.alloc(n_blocks, s, fmt, true);
        stage.alloc(n_blocks, s, fmt, false);
        ring.alloc(R, s, fmt, false);
        int32_t* rt = dalloc<int32_t>(n_blocks);
        k::kv_ring_table(rt, n_blocks, R, nullptr);
        k::kv_stage_from_host(stage.attn(ident), lazy.p, fmt, n_blocks, s, nullptr);
        k::kv_ring_restore(ring.attn(rt), lazy.p, fmt, b0, b1, R, s, nullptr);
        ck(cudaDeviceSynchronize(), "lazy");
        int wrong = 0;
        // Also exercise the D2H write direction across the 8 registered host ranges via kv_unstage_to_host.
        // Sentinel-fill lazy_dst before unstage so the memcmp cannot pass vacuously on pre-populated bytes.
        Pools lazy_dst;
        lazy_dst.lazy = true;
        lazy_dst.alloc(n_blocks, s, fmt, true);
        for (const auto& lm : lazy_dst.lazy_owned)
            std::memset(lm.ptr, 0xA5, lm.bytes);
        k::kv_unstage_to_host(stage.attn(ident), lazy_dst.p, fmt, 0, n_blocks, s, nullptr);
        ck(cudaDeviceSynchronize(), "lazy_unstage");
        for (size_t i = 0; i < lazy.arrays.size(); ++i) {
            const size_t bytes = lazy.arrays[i].second, len = bytes / static_cast<size_t>(n_blocks);
            const uint8_t* h = lazy.arrays[i].first;
            std::vector<uint8_t> st(bytes), rg(ring.arrays[i].second);
            ck(cudaMemcpy(st.data(), stage.arrays[i].first, bytes, cudaMemcpyDeviceToHost), "stage");
            ck(cudaMemcpy(rg.data(), ring.arrays[i].first, rg.size(), cudaMemcpyDeviceToHost), "ring");
            wrong += std::memcmp(st.data(), h, bytes) != 0;
            wrong += std::memcmp(lazy_dst.arrays[i].first, h, bytes) != 0;
            for (int64_t b = b0; b < b1; ++b)
                if (std::memcmp(rg.data() + static_cast<size_t>(b % R) * len, h + static_cast<size_t>(b) * len, len) != 0) {
                    ++wrong;
                    break;
                }
        }
        std::printf("  %s lazy host copy in 8 registered ranges: stage + unstage + ring restore %s\n", name,
                    wrong ? "DIFFER" : "identical");
        if (wrong) ++bad;
    }
#endif
    return bad == 0;
}

// 6. Multi-slot grouped resolve (`kv_stream_resolve_groups`), edge widths ({0, 1, 5, 2045} and {2048, 2051}),
//    unaligned row strides (cap = 2051 -> (cap & 3) == 3), mixed formats, and the need == 0 early-exit path.
bool run_groups_and_edges() {
    k::QsaShapes s = k::qsa_real_shapes();
    const int64_t N = 12000, n_blocks = (N + 3) / 4, n_slots = 4 * 516 + 200;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);   // 2051: exercises per-row 16B alignment peeling
    const int64_t H = s.n_head_kv, D = s.head_dim, NH = s.n_head;
    constexpr int NG = 4;
    const int fmts_mixed[NG] = {k::kKvInt8, k::kKvF16, k::kKvQ4, k::kKvHybrid};
    const int fmts_homog[NG] = {k::kKvInt8, k::kKvInt8, k::kKvInt8, k::kKvInt8};

    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.f, 1.f);
    int32_t* ident = dalloc<int32_t>(n_blocks);
    {
        std::vector<int32_t> t((size_t) n_blocks);
        for (int64_t i = 0; i < n_blocks; ++i) t[(size_t) i] = (int32_t) i;
        ck(cudaMemcpy(ident, t.data(), (size_t) n_blocks * 4, cudaMemcpyHostToDevice), "g_ident");
    }

    auto count_lookups = [&](const std::vector<int32_t>& hids, int first, int ntok, const std::vector<int32_t>& hst) {
        uint64_t total = 0;
        for (int t = 0; t < ntok; ++t) {
            const int64_t w = hst[(size_t) (first + t) * 4 + 3];
            const int32_t* qi = hids.data() + (size_t) (first + t) * (size_t) cap;
            for (int64_t i = 0; i < w; ++i)
                if (i == 0 || (qi[i] / s.page_size) != (qi[i - 1] / s.page_size)) ++total;
        }
        return total;
    };

    auto run_case = [&](const char* label, const int fmts[NG]) -> bool {
        Pools ref[NG], slots[NG], host[NG];
        k::KvStreamMap m[NG]{};
        for (int g = 0; g < NG; ++g) {
            ref[g].alloc(n_blocks, s, fmts[g], false);
            slots[g].alloc(n_slots, s, fmts[g], false);
            host[g].alloc(n_blocks, s, fmts[g], true);
            m[g].page_table = dalloc<int32_t>(n_blocks);
            m[g].slot_block = dalloc<int32_t>(n_slots);
            m[g].slot_stamp = dalloc<int32_t>(n_slots);
            m[g].slot_ref = dalloc<int32_t>(n_slots);
            m[g].miss_block = dalloc<int32_t>(n_slots);
            m[g].miss_slot = dalloc<int32_t>(n_slots);
            m[g].ctl = dalloc<int32_t>(k::kKvCtlInts);
            m[g].n_blocks = n_blocks;
            m[g].n_slots = n_slots;
            k::kv_stream_reset(m[g], nullptr);
        }
        float* kc = dalloc<float>(H * D);
        float* vc = dalloc<float>(H * D);
        int32_t* step = dalloc<int32_t>(k::kStepCount);
        std::vector<float> hk((size_t) (H * D)), hv((size_t) (H * D));
        // Populate host + ref for every group (different data per group).
        for (int64_t pos = 0; pos < N; ++pos) {
            const int32_t st[4] = {(int32_t) pos, (int32_t) (pos + 1), (int32_t) ((pos + 1) / 4), 0};
            ck(cudaMemcpy(step, st, sizeof(st), cudaMemcpyHostToDevice), "g_step");
            for (int g = 0; g < NG; ++g) {
                for (auto& x : hk) x = nd(rng) * ((pos % 19 == 0) ? 20.f : 1.f);
                for (auto& x : hv) x = nd(rng);
                ck(cudaMemcpy(kc, hk.data(), hk.size() * 4, cudaMemcpyHostToDevice), "g_k");
                ck(cudaMemcpy(vc, hv.data(), hv.size() * 4, cudaMemcpyHostToDevice), "g_v");
                append(ref[g], ident, step, kc, vc, s, fmts[g], nullptr);
                append(slots[g], m[g].page_table, step, kc, vc, s, fmts[g], &host[g].p);
            }
        }
        constexpr int TOTAL_Q = 10;   // groups have ntok = {4, 2, 2, 2}
        const int firsts[NG] = {0, 4, 6, 8};
        const int ntoks[NG] = {4, 2, 2, 2};
        // Mix edge widths (0, 1, 5, 2045) in group 0, equal full widths (2051, 2051) in group 1,
        // equal aligned widths (2048, 2048) in group 2, and unaligned unequal widths (2, 7) in group 3.
        const int64_t widths[TOTAL_Q] = {0, 1, 5, 2045, cap, cap, 2048, 2048, 2, 7};
        std::vector<int32_t> hids((size_t) TOTAL_Q * (size_t) cap, 0), hst((size_t) TOTAL_Q * 4, 0);
        for (int t = 0; t < TOTAL_Q; ++t) {
            const int64_t w = widths[t];
            if (w > 0) {
                const std::vector<int32_t> sel = selection(N, w, rng);
                std::copy(sel.begin(), sel.end(), hids.begin() + (size_t) t * (size_t) cap);
            }
            hst[(size_t) t * 4 + 0] = (int32_t) (N - 1);
            hst[(size_t) t * 4 + 1] = (int32_t) N;
            hst[(size_t) t * 4 + 2] = (int32_t) (N / 4);
            hst[(size_t) t * 4 + 3] = (int32_t) w;
        }
        int32_t* ids = dalloc<int32_t>(TOTAL_Q * cap);
        int32_t* steps = dalloc<int32_t>(TOTAL_Q * k::kStepCount);
        float* q = dalloc<float>(TOTAL_Q * NH * D);
        const uint64_t scr = k::qsa_decode_attn_scratch_floats(cap, s);
        float* scratch = dalloc<float>(TOTAL_Q * scr);
        float* out_ref = dalloc<float>(TOTAL_Q * NH * D);
        float* out_str = dalloc<float>(TOTAL_Q * NH * D);
        std::vector<float> hq((size_t) TOTAL_Q * NH * D), a((size_t) TOTAL_Q * NH * D), b2((size_t) TOTAL_Q * NH * D);
        for (auto& x : hq) x = nd(rng);
        ck(cudaMemcpy(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "g_ids");
        ck(cudaMemcpy(steps, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice), "g_steps");
        ck(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "g_q");

        k::KvResolveGroups rg{};
        rg.ng = NG;
        for (int g = 0; g < NG; ++g) {
            rg.map[g] = m[g];
            rg.slots[g] = slots[g].attn(m[g].page_table);
            rg.host[g] = host[g].p;
            rg.fmt[g] = fmts[g];
            rg.first[g] = firsts[g];
            rg.ntok[g] = ntoks[g];
        }

        int bad = 0;
        // Pass 1: cold misses; Pass 2: identical selections -> strictly need == 0 (all hits).
        uint64_t prev_misses[NG] = {};
        for (int pass = 0; pass < 2; ++pass) {
            k::kv_stream_resolve_groups(rg, ids, steps, cap, s, nullptr);
            for (int g = 0; g < NG; ++g) {
                const int f = firsts[g], nt = ntoks[g];
                // Skip attention on width=0 query (row 0) by comparing non-zero-width rows.
                for (int t = 0; t < nt; ++t) {
                    if (widths[f + t] == 0) continue;
                    const size_t q_off = (size_t) (f + t) * (size_t) (NH * D);
                    k::qsa_decode_attn_batch(q + q_off, ref[g].attn(ident), ids + (size_t) (f + t) * (size_t) cap,
                                             steps + (size_t) (f + t) * k::kStepCount, cap, s, scratch, out_ref + q_off, 1,
                                             nullptr);
                    k::qsa_decode_attn_batch(q + q_off, slots[g].attn(m[g].page_table),
                                             ids + (size_t) (f + t) * (size_t) cap,
                                             steps + (size_t) (f + t) * k::kStepCount, cap, s, scratch, out_str + q_off, 1,
                                             nullptr);
                }
            }
            ck(cudaDeviceSynchronize(), "g_pass");
            ck(cudaMemcpy(a.data(), out_ref, a.size() * 4, cudaMemcpyDeviceToHost), "g_a");
            ck(cudaMemcpy(b2.data(), out_str, b2.size() * 4, cudaMemcpyDeviceToHost), "g_b");
            for (int t = 0; t < TOTAL_Q; ++t) {
                if (widths[t] == 0) continue;
                const size_t off = (size_t) t * (size_t) (NH * D);
                if (std::memcmp(a.data() + off, b2.data() + off, (size_t) (NH * D) * 4) != 0) {
                    std::fprintf(stderr, "  groups(%s) pass %d query %d (width=%lld): attention differs\n",
                                 label, pass, t, (long long) widths[t]);
                    ++bad;
                }
            }
            for (int g = 0; g < NG; ++g) {
                const k::KvStreamCounters c = k::kv_stream_counters(m[g]);
                const uint64_t exp_l = count_lookups(hids, firsts[g], ntoks[g], hst) * (uint64_t) (pass + 1);
                if (c.overflow || c.overflow_count != 0 || c.calls != (uint64_t) (pass + 1) || c.lookups != exp_l) {
                    std::fprintf(stderr, "  groups(%s) pass %d g=%d counters mismatch: calls=%llu lookups=%llu (exp %llu) ovf=%u\n",
                                 label, pass, g, (unsigned long long) c.calls, (unsigned long long) c.lookups,
                                 (unsigned long long) exp_l, c.overflow_count);
                    ++bad;
                }
                if (pass == 0) {
                    if (c.misses == 0) { std::fprintf(stderr, "  groups(%s) pass 0 g=%d had 0 misses\n", label, g); ++bad; }
                    prev_misses[g] = c.misses;
                } else if (c.misses != prev_misses[g]) {
                    std::fprintf(stderr, "  groups(%s) pass 1 g=%d expected 0 new misses, got +%llu\n",
                                 label, g, (unsigned long long) (c.misses - prev_misses[g]));
                    ++bad;
                }
            }
        }
        std::printf("  groups(%s, cap=%lld, edge widths + need==0): %s\n", label, (long long) cap, bad ? "FAIL" : "identical");
        return bad == 0;
    };

    const bool ok1 = run_case("mixed-4fmt", fmts_mixed);
    const bool ok2 = run_case("homog-int8", fmts_homog);
    return ok1 && ok2;
}
}  // namespace

int main() {
    std::printf("kv_stream_parity: streamed vs resident KV, bitwise\n");
    const bool a = run(k::kKvInt8), b = run(k::kKvF16), c = run(k::kKvQ4), d = run(k::kKvHybrid);
    const bool e = run_groups_and_edges();
    if (!a || !b || !c || !d || !e) ++g_fail;
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
