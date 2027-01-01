#pragma once
// prefill_index_sm120.cuh — exact top-k over the cached index keys for a whole block of query tokens (M of 128 and more), for sm_120a.
//
// SCORE, RANK and key formats are those of indexer_sm120.cuh, and so are the results: higher FP64 score first, lower index on ties.
//     s_mi = scale_i * sum over h of w_mh * max(0, q_mh . v_i)            (relu = false drops the max; w may be negative or nullptr)
// WHAT A TOKEN SEES. Token m of the block stands at position *first + m, read on the device after the PDL wait. It ranks the entries
//     0 ... visible(m) - 1   with   visible(m) = (*first + m + (own_group ? 1 : 0)) >> group_shift.
//   One key per token: group_shift 0. Groups of 4 whose complete ones compete, the token's own group included: 2, own_group = true. Groups of 4 before
//   the token's own group: 2, own_group = false. The keys of all visible entries, those of this block included, have to be stored before the launch.
// RESULT. index[m][0 .. count[m]) in ascending order, count[m] = min(k, visible(m)); the rest of the row is 0xFFFFFFFF.
//
// USE
//     IndexState st = make_index_state(memory, M, max_entries);        // memory: index_state_bytes(M, max_entries) bytes, no reset needed
//     search_index<KeyFormat::FP16, H>(problem, default_index_config(card, H, M), st, {index, count}, stream, pdl);
//   H = 4, 8, 16 or 32 heads of 128 values. One state serves any number of layers one after the other. Blocks of more than kChunk tokens are cut.
//
// HOW. sample: scores of one entry in 16 or 32, spread over all keys. cut: the score that about 1.6 k (k = 2048) or 2 k entries reach, per query. scan:
//   every entry against every query on the FP16 tensor cores; a CTA holds the queries of 512 heads in registers, so they share one read of the keys. What may
//   reach the cut goes to a list, with bounds for the rounding of the tensor cores. finish: takes what is certainly in and ranks the few entries around the
//   k-th score in FP64. With relu many scores can be exactly zero; the index alone ranks those, and only as many as needed are listed. If the cut was too
//   high or the list too short, finish searches all keys of that query once more by itself: slow (milliseconds at 128K keys), rare on ordinary keys, and
//   what makes the result exact for every input. Many equal scores other than zero around the cut end up there too.
//// PDL. Every kernel waits, then triggers, then reads. A kernel behind search_index() has to wait before it reads index or count.

#include "indexer_sm120.cuh"

namespace strata::cuda::sm120_v3::block_index {

namespace ix = strata::cuda::sm120_v3::indexer;
using ix::KeyFormat;
using ix::u32;
using ix::u64;

struct IndexProblem {
    const void* keys;        // [entries][128], 16-byte aligned
    const float* key_scale;  // FP8 only: one factor > 0 per entry, or nullptr
    const __half* q;         // [M][H][128], 16-byte aligned
    const float* w;          // [M][H], or nullptr for all ones
    const int* first;        // position of the first token of the block, in device memory
    int M;
    int group_shift;
    bool own_group;
    bool relu;
    int k;                   // 1 ... 2048 entries
};
struct IndexOutput {
    u32* index;  // [M][k]
    u32* count;  // [M]
};
struct IndexConfig {
    int splits = 1;         // CTAs that share the keys, per group of queries
    int sample_splits = 1;
};

constexpr int kDim = 128;
constexpr int kChunk = 1024;                   // queries per round
constexpr int kListed = 5120;                  // candidates per query
constexpr int kScanWarps = 16, kScanRows = 32;  // heads per warp

struct IndexState {
    float* sample;  // [chunk][samples]
    float* cut;     // [chunk]
    int* zeros_to;  // [chunk]: entries with a score of exactly zero are listed only below this index
    u32* listed;    // [chunk]: candidates found, also those that did not fit; bit 31: finish had to search alone
    uint2* list;    // [chunk][kListed]: see indexer::pack_candidate()
    int queries, samples, max_entries;
};
inline int samples_for(int max_entries) { return max_entries >= 1 << 19 ? 32768 : 8192; }
inline std::size_t index_state_bytes(int M, int max_entries) {
    const std::size_t n = M < kChunk ? (M + 3) & ~3 : kChunk;
    return n * (samples_for(max_entries) * sizeof(float) + sizeof(float) + sizeof(int) + sizeof(u32) + kListed * sizeof(uint2));
}
inline IndexState make_index_state(void* memory, int M, int max_entries) {  // 16-byte aligned memory
    IndexState s;
    s.queries = M < kChunk ? (M + 3) & ~3 : kChunk;
    s.samples = samples_for(max_entries);
    s.max_entries = max_entries;
    s.list = static_cast<uint2*>(memory);
    s.sample = reinterpret_cast<float*>(s.list + static_cast<std::size_t>(s.queries) * kListed);
    s.cut = s.sample + static_cast<std::size_t>(s.queries) * s.samples;
    s.zeros_to = reinterpret_cast<int*>(s.cut + s.queries);
    s.listed = reinterpret_cast<u32*>(s.zeros_to + s.queries);
    return s;
}

namespace detail {

struct Args {
    IndexProblem p;
    IndexState s;
    IndexOutput out;
    int from, count;  // the queries of this round
    int splits;
    float floor;      // 0 with relu, else -infinity
};
__device__ __forceinline__ int visible(const IndexProblem& p, int first, int m) { return (first + m + (p.own_group ? 1 : 0)) >> p.group_shift; }

// Which entries are samples: one of every 2^shift, at a place that looks random. About 32 to 64 of them are among the k best.
struct Sampling {
    int shift, count;
    __device__ __forceinline__ Sampling(int entries, int samples, int k) {
        ++k;  // 511 (Hy4.1, which adds the token's own group itself) is meant to count like 512
        shift = k >= 2048 ? 5 : k >= 512 ? 4 : k >= 256 ? 3 : k >= 128 ? 2 : k >= 64 ? 1 : 0;
        while ((entries >> shift) > samples) ++shift;
        count = entries >> shift;
    }
    // The top bits of i times the golden ratio: evenly spread, and no two neighbours at the same place of their group.
    __device__ __forceinline__ int entry(int i) const { return (i << shift) + static_cast<int>((static_cast<u32>(i) * 0x9E3779B1u >> 1) >> (31 - shift)); }
};

// Bound of the rounding of a dot product of 128 FP16 values with FP32 sums, relative to sum |q| * max |v|. PTX promises sums of "at least single
// precision" and nothing about the rounding. If every product and every partial sum is cut to 24 bits, 128 * 2^-23 is the limit; data made for it reached 0.19
// of that on RTX 5090 and RTX 5070, ordinary data 0.004.
constexpr float kErr = 1.0f / (1 << 16);

// Orders like the float, with -0 below +0.
__device__ __forceinline__ u32 order_of(float x) {
    const u32 b = __float_as_uint(x);
    return (b >> 31) ? ~b : b | 0x80000000u;
}
__device__ __forceinline__ float value_of(u32 o) { return __uint_as_float((o >> 31) ? o & 0x7FFFFFFFu : ~o); }

// The bin d of 256 with fewer than `want` counts above it and at least `want` from it on. One warp; the same answer on every lane.
struct Digit {
    u32 digit, above;
};
__device__ __forceinline__ Digit find_digit(const u32* bins, u32 want, int lane) {
    u32 h[8], own = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) own += h[i] = bins[8 * lane + i];
    u32 from = own;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const u32 y = __shfl_down_sync(0xFFFFFFFFu, from, o);
        if (lane + o < 32) from += y;
    }
    u32 run = from - own, digit = 0u, above = 0u;
    const bool here = run < want && from >= want;
#pragma unroll
    for (int i = 7; i >= 0; --i) {
        if (run < want && run + h[i] >= want) digit = 8 * lane + i, above = run;
        run += h[i];
    }
    const int src = __ffs(__ballot_sync(0xFFFFFFFFu, here)) - 1;
    return {__shfl_sync(0xFFFFFFFFu, digit, src), __shfl_sync(0xFFFFFFFFu, above, src)};
}

// The want-th largest of n numbers, 1 <= want <= n. each(fn) calls fn(value) for the numbers of the calling thread. A whole CTA of 256 threads.
// The digits start at the highest bit in which the numbers differ: equal digits would all go to one bin, and atomics on one address are slow.
constexpr int kThreads = 256;
struct Select {
    u32 bins[256], low[8], high[8];
    Digit found;
};
template <typename Each>
__device__ __forceinline__ u32 nth_largest(Select& s, u32 want, const Each& each) {
    const int tid = threadIdx.x;
    u32 low = ~0u, high = 0u;
    each([&](u32 v) { low = min(low, v), high = max(high, v); });
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) low = min(low, __shfl_xor_sync(0xFFFFFFFFu, low, o)), high = max(high, __shfl_xor_sync(0xFFFFFFFFu, high, o));
    if ((tid & 31) == 0) s.low[tid >> 5] = low, s.high[tid >> 5] = high;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) low = min(low, s.low[i]), high = max(high, s.high[i]);
    u32 prefix = 0u;
#pragma unroll 1
    for (int top = 32 - __clz(high - low); top > 0;) {
        const int shift = max(top - 8, 0);
        const u32 mask = (1u << (top - shift)) - 1u;
        s.bins[tid] = 0u;
        __syncthreads();
        each([&](u32 v) {
            v -= low;
            if (top == 32 || (v >> top) == (prefix >> top)) atomicAdd(&s.bins[(v >> shift) & mask], 1u);
        });
        __syncthreads();
        if (tid < 32) {
            const Digit d = find_digit(s.bins, want, tid);
            if (tid == 0) s.found = d;
        }
        __syncthreads();
        prefix |= s.found.digit << shift;
        want -= s.found.above;
        top = shift;
        __syncthreads();
    }
    return low + prefix;
}// Calls fn(i, get(i)) for i = tid, tid + 256, ... < n. Eight loads at a time are under way, so that a thread waits once and not eight times.
template <typename Get, typename Fn>
__device__ __forceinline__ void for_each(int n, const Get& get, const Fn& fn) {
#pragma unroll 1
    for (int at = threadIdx.x; at < n; at += 8 * kThreads) {
        decltype(get(0)) v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if (at + i * kThreads < n) v[i] = get(at + i * kThreads);
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if (at + i * kThreads < n) fn(at + i * kThreads, v[i]);
    }
}
template <typename T, typename Fn>
__device__ __forceinline__ void for_loaded(const T* p, int n, const Fn& fn) {
    for_each(n, [&](int i) { return __ldcg(p + i); }, fn);
}
// Scores 8 keys (B operand) against one group of heads: H >= 16: one query in H / 16 products, else 16 / H queries in one. The result belongs to key
// indexer::reported_key(lane) and to query lane >> 3 of the group. product(t, c) runs the 8 tensor-core steps of tile t.
template <int H>
struct Group {
    static constexpr int kTilesPer = H == 32 ? 2 : 1;
    float c[kTilesPer][4];

    template <typename Product>
    __device__ __forceinline__ Group(const Product& product) {
#pragma unroll
        for (int t = 0; t < kTilesPer; ++t) {
            c[t][0] = c[t][1] = c[t][2] = c[t][3] = 0.0f;
            product(t, c[t]);
        }
    }
    __device__ static __forceinline__ float gather(const float (&x)[4], int lane) {
        const bool odd = (lane & 4) != 0, second = (lane & 8) != 0;
        float v;
        if constexpr (H >= 16) {
            const float a = x[0] + x[2], b = x[1] + x[3];
            v = (odd ? b : a) + __shfl_xor_sync(0xFFFFFFFFu, odd ? a : b, 4);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
        } else {
            const float v0 = (odd ? x[1] : x[0]) + __shfl_xor_sync(0xFFFFFFFFu, odd ? x[0] : x[1], 4);
            const float v1 = (odd ? x[3] : x[2]) + __shfl_xor_sync(0xFFFFFFFFu, odd ? x[2] : x[3], 4);
            v = (second ? v1 : v0) + __shfl_xor_sync(0xFFFFFFFFu, second ? v0 : v1, 8);
        }
        if constexpr (H >= 8) v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
        return v;
    }
    __device__ __forceinline__ float score(int lane, const float (*weight)[2], float floor) const {
        float r[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int t = 0; t < kTilesPer; ++t)
#pragma unroll
            for (int i = 0; i < 4; ++i) r[i] += weight[t][i >> 1] * fmaxf(c[t][i], floor);
        return gather(r, lane) + 0.0f;  // -0 becomes +0
    }
    // Is the score exactly zero, because every head certainly adds zero? With relu a head does that if it is certainly not positive, and always if the key
    // or the head is all zero. size[t][b]: sum of |q| of row g + 8 b; bound[i]: largest |value| of key 2 (lane & 3) + i. All lanes of the warp.
    __device__ __forceinline__ bool zero(int lane, const float (*weight)[2], const float (*size)[2], const float (&bound)[2], float floor) const {
        float r[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int t = 0; t < kTilesPer; ++t)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float off = kErr * size[t][i >> 1] * bound[i & 1];
                if (weight[t][i >> 1] != 0.0f && off > 0.0f && c[t][i] + off > floor) r[i] += 1.0f;
            }
        return gather(r, lane) == 0.0f;
    }
};
// Bound of the error of a score that is not exactly zero; stays above what FP32 loses near zero.
__device__ __forceinline__ float error_of(float weighted_size, float bound) { return fmaxf(kErr * 1.0001f * weighted_size * bound, 1e-36f); }
// ============================================================================
// Scan: all entries, or the sample, against the queries of 512 heads
// ============================================================================
// Grid: x = group of queries, y = share of the keys. 16 warps, each with 32 heads in registers as A operands of two 16-row products. Every thread also
// carries its part of the key tiles from the L2 to shared memory. The tiles go through a ring of three places with two mbarriers each, so that a warp can
// be up to two tiles ahead of another one.
__device__ __forceinline__ u32 shared_address(const void* p) { return static_cast<u32>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void bar_init(u64* b, u32 arrivals) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(shared_address(b)), "r"(arrivals) : "memory"); }
__device__ __forceinline__ void bar_arrive(u64* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(shared_address(b)) : "memory"); }
__device__ __forceinline__ void bar_wait(u64* b, u32 parity) {
    u32 done;
    do {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(done) : "r"(shared_address(b)), "r"(parity) : "memory");
    } while (!done);
}

template <int H>
struct ScanMemory {
    static constexpr int kKeys = 32, kHeld = 32, kPlaces = 3;  // keys per tile; candidates per query that wait for being written; tiles
    static constexpr int kQueries = kScanWarps * kScanRows / H;
    struct Tile {
        __half key[kKeys][kDim];
        float bound[kKeys], scale[kKeys];
    } tile[kPlaces];
    u64 stored[kPlaces], done[kPlaces];
    float size[kScanWarps * kScanRows];           // of a head: |w| * sum of |q|
    float plain[kScanWarps][kScanRows / 16][16];  // sum of |q|, by row of a product
    float weight[kScanWarps][kScanRows / 16][16];
    struct __align__(16) Limits {
        float size, cut;  // sum over the heads of |w| * sum of |q|; the score that a candidate has to reach
        int sees;         // visible entries; 0: no such query
        u32 none;
    } limits[kQueries];
    uint2 held[kQueries][kHeld];
};
// A place of the ring and the parity of its barriers in this round.
struct Place {
    int at;
    u32 parity;
    __device__ __forceinline__ void next() {
        if (++at == 3) at = 0, parity ^= 1u;
    }
};

template <KeyFormat F, int H, bool SAMPLE>
__global__ __maxnreg__(128) void index_scan_kernel(Args a) {
    using Memory = ScanMemory<H>;
    constexpr int kTiles = kScanRows / 16, kPerTile = H >= 16 ? 1 : 16 / H, kTilesPer = Group<H>::kTilesPer, kGroups = kTiles / kTilesPer;
    constexpr int kKeys = Memory::kKeys, kHeld = Memory::kHeld, kFlush = kHeld - 8;
    extern __shared__ __align__(16) unsigned char index_scan_smem[];
    Memory& sm = *reinterpret_cast<Memory*>(index_scan_smem);
    if (threadIdx.x < 32) pdl_wait_fence_trigger();
    else pdl_wait();
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, tq = lane & 3;
    const IndexProblem& p = a.p;
    const int first = __ldcg(p.first), from = a.from + blockIdx.x * Memory::kQueries, heads = (a.from + a.count) * H;
    const int entries = visible(p, first, a.from + a.count - 1);
    if (entries <= p.k) return;  // every query picks all that it sees: the other kernels do not look at samples and candidates then
    const Sampling sampling(entries, a.s.samples, a.p.k);
    const int items = SAMPLE ? sampling.count : entries;
    if (tid < 3) bar_init(&sm.stored[tid], kScanWarps), bar_init(&sm.done[tid], kScanWarps);

    // Queries: lane tq of a quad holds the values 32 s + 8 tq ... + 7 of rows g and g + 8, for s = 0 ... 3.
    u32 qa[kTiles][8][4];
#pragma unroll
    for (int n = 0; n < kTiles; ++n) {
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const int local = ix::head_in_row<H>(kTiles * warp + n, g + 8 * b), c = from * H + local;
            const uint4* src = reinterpret_cast<const uint4*>(p.q + static_cast<std::size_t>(c < heads ? c : 0) * kDim) + tq;
            float l1 = 0.0f;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint4 v = c < heads ? __ldcg(src + 4 * s) : make_uint4(0u, 0u, 0u, 0u);
                qa[n][2 * s][b] = v.x, qa[n][2 * s][b + 2] = v.y, qa[n][2 * s + 1][b] = v.z, qa[n][2 * s + 1][b + 2] = v.w;
                const u32 x[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) l1 += ix::half_bits_to_float(x[i] & 0x7FFFu) + ix::half_bits_to_float((x[i] >> 16) & 0x7FFFu);
            }
            l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 1);
            l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 2);
            const float w = c >= heads ? 0.0f : p.w ? __ldcg(p.w + c) : 1.0f;
            if (tq == 0) sm.size[local] = l1 * fabsf(w), sm.plain[warp][n][g + 8 * b] = l1, sm.weight[warp][n][g + 8 * b] = w;
        }
    }
    __syncthreads();
    // The query that this lane reports on, per group: lanes 8 i ... 8 i + 7 belong to query i of the group.
    u32 held[kGroups];
#pragma unroll
    for (int n = 0; n < kGroups; ++n) {
        const int slot = (kGroups * warp + n) * kPerTile + (lane >> 3), m = from + slot;
        const bool real = lane < 8 * kPerTile && m < a.from + a.count;
        float l1 = 0.0f;
        for (int h = 0; h < H; ++h) l1 += real ? sm.size[slot * H + h] : 0.0f;
        if (lane < 8 * kPerTile && (lane & 7) == 0) {
            const typename Memory::Limits x{l1, SAMPLE || !real ? 0.0f : __ldcg(a.s.cut + m - a.from), real ? visible(p, first, m) : 0, 0u};
            *reinterpret_cast<uint4*>(&sm.limits[slot]) = *reinterpret_cast<const uint4*>(&x);
        }
        held[n] = 0u;
    }

    __syncwarp();
    // Read again for every product group: they are worth more than registers here.
    const auto limits = [&](int n) {
        const uint4 x = lane < 8 * kPerTile ? *reinterpret_cast<const uint4*>(&sm.limits[(kGroups * warp + n) * kPerTile + (lane >> 3)]) : make_uint4(0u, 0u, 0u, 0u);
        return typename Memory::Limits{__uint_as_float(x.x), __uint_as_float(x.y), static_cast<int>(x.z), 0u};
    };
    const auto query = [&](int n) { return static_cast<int>(blockIdx.x) * Memory::kQueries + (kGroups * warp + n) * kPerTile + (lane >> 3); };
    const auto flush = [&](int n, u32 limit) {  // groups of 8 lanes with more than `limit` waiting candidates write them out
        const int slot = (kGroups * warp + n) * kPerTile + (lane >> 3);
        const bool go = lane < 8 * kPerTile && held[n] > limit;
        u32 to = go && (lane & 7) == 0 ? atomicAdd(a.s.listed + query(n), held[n]) : 0u;
        to = __shfl_sync(0xFFFFFFFFu, to, lane & 24);
        if (go) {
#pragma unroll 1
            for (u32 i = lane & 7; i < held[n]; i += 8) {
                if (to + i < static_cast<u32>(kListed)) a.s.list[static_cast<std::size_t>(query(n)) * kListed + to + i] = sm.held[slot][i];
            }
            held[n] = 0u;
        }
        __syncwarp();
    };

    // From the L2 to registers, and later from there to a place of the ring.
    const int key = tid >> 4, part = tid & 15;  // 8 values per thread
    using Piece = std::conditional_t<F == KeyFormat::FP16, uint4, uint2>;
    static_assert(16 * kKeys == 32 * kScanWarps, "every thread carries one piece");
    Piece next{};
    float next_scale = 1.0f;
    const auto load = [&](int tile) {
        const int item = tile * kKeys + key, mine = tile * kKeys + tid;
        next = item < items ? __ldcg(static_cast<const Piece*>(p.keys) + static_cast<std::size_t>(SAMPLE ? sampling.entry(item) : item) * 16 + part) : Piece{};
        if (F == KeyFormat::FP8 && p.key_scale && tid < kKeys) next_scale = mine < items ? __ldcg(p.key_scale + (SAMPLE ? sampling.entry(mine) : mine)) : 1.0f;
    };
    const auto store = [&](int place) {
        typename Memory::Tile& to = sm.tile[place];
        uint4 v;
        if constexpr (F == KeyFormat::FP16) v = next;
        else v = make_uint4(ix::fp8x2_to_fp16x2(next.x & 0xFFFFu), ix::fp8x2_to_fp16x2(next.x >> 16), ix::fp8x2_to_fp16x2(next.y & 0xFFFFu), ix::fp8x2_to_fp16x2(next.y >> 16));
        reinterpret_cast<uint4*>(to.key[key])[part] = v;
        u32 top = ix::max_u16x2(ix::max_u16x2(v.x & 0x7FFF7FFFu, v.y & 0x7FFF7FFFu), ix::max_u16x2(v.z & 0x7FFF7FFFu, v.w & 0x7FFF7FFFu));
        top = max(top >> 16, top & 0xFFFFu);
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) top = max(top, __shfl_xor_sync(0xFFFFFFFFu, top, o));
        if (part == 0) to.bound[key] = ix::half_bits_to_float(top);
        if (tid < kKeys) to.scale[tid] = next_scale;
        __syncwarp();
        if (lane == 0) bar_arrive(&sm.stored[place]);
    };
    const int tiles = (items + kKeys - 1) / kKeys;
    int ahead = blockIdx.y;  // the tile in the registers
    Place put{0, 0u}, get{0, 0u}, old{0, 0u};
    load(ahead);
#pragma unroll 1
    for (int i = 0; i < 2; ++i) {
        store(put.at);
        put.next();
        ahead += a.splits;
        load(ahead);  // past the end: zeros, and nothing is read
    }
    const int column = ix::reported_key(lane);
#pragma unroll 1
    for (int tile = blockIdx.y; tile < tiles; tile += a.splits) {
        bar_wait(&sm.stored[get.at], get.parity);
        const typename Memory::Tile& now = sm.tile[get.at];
#pragma unroll 1
        for (int o = 0; o < kKeys; o += 8) {
            const int item = tile * kKeys + o + column;
            const float scale = now.scale[o + column], bound = now.bound[o + column] * scale;
#pragma unroll
            for (int n = 0; n < kGroups; ++n) {
                const Group<H> group([&](int t, float (&c)[4]) {
                    const int at = n * kTilesPer + t;
#pragma unroll
                    for (int s = 0; s < 4; ++s) {  // read again for every product: holding the keys costs 12 registers
                        const uint4 b = *reinterpret_cast<const uint4*>(&now.key[o + g][32 * s + 8 * tq]);
                        ix::mma_16x8x16(c, qa[at][2 * s][0], qa[at][2 * s][1], qa[at][2 * s][2], qa[at][2 * s][3], b.x, b.y);
                        ix::mma_16x8x16(c, qa[at][2 * s + 1][0], qa[at][2 * s + 1][1], qa[at][2 * s + 1][2], qa[at][2 * s + 1][3], b.z, b.w);
                    }
                });
                float weight[kTilesPer][2];
#pragma unroll
                for (int t = 0; t < kTilesPer; ++t) weight[t][0] = sm.weight[warp][n * kTilesPer + t][g], weight[t][1] = sm.weight[warp][n * kTilesPer + t][g + 8];
                const float v = group.score(lane, weight, a.floor) * scale + 0.0f;
                const typename Memory::Limits is = limits(n);
                if constexpr (SAMPLE) {  // the next kernel sorts out what a query may not see
                    if (item < items && is.sees > 0) a.s.sample[static_cast<std::size_t>(query(n)) * a.s.samples + item] = v;
                } else {
                    const int entry = item;
                    const bool real = item < items && entry < is.sees;
                    float e = error_of(is.size, bound);
                    bool pass = real && v + e >= is.cut;
                    if (__any_sync(0xFFFFFFFFu, pass && v == 0.0f)) {
                        const float bounds[2] = {now.bound[o + 2 * tq], now.bound[o + 2 * tq + 1]};
                        float size[kTilesPer][2];
#pragma unroll
                        for (int t = 0; t < kTilesPer; ++t) size[t][0] = sm.plain[warp][n * kTilesPer + t][g], size[t][1] = sm.plain[warp][n * kTilesPer + t][g + 8];
                        const bool zero = group.zero(lane, weight, size, bounds, a.floor);
                        if (zero) {
                            e = 0.0f;
                            pass = real && 0.0f >= is.cut && entry < __ldcg(a.s.zeros_to + query(n));
                        }
                    }
                    const u32 votes = __ballot_sync(0xFFFFFFFFu, pass);
                    if (votes) {
                        const u32 mine = (votes >> (lane & 24)) & 0xFFu;
                        if (pass) sm.held[(kGroups * warp + n) * kPerTile + (lane >> 3)][held[n] + __popc(mine & ((1u << (lane & 7)) - 1u))] = ix::pack_candidate(v - e, ix::width_of(2.0f * e), entry);
                        held[n] += __popc(mine);
                        if (__any_sync(0xFFFFFFFFu, held[n] > static_cast<u32>(kFlush))) flush(n, kFlush);
                    }
                }
            }
        }
        __syncwarp();
        if (lane == 0) bar_arrive(&sm.done[get.at]);
        get.next();
        // The tile after the next one takes the place of the one before this one, as soon as no warp reads that any more.
        if (tile != static_cast<int>(blockIdx.y)) {
            bar_wait(&sm.done[old.at], old.parity);
            old.next();
        }
        if (tile + a.splits < tiles) {
            store(put.at);
            put.next();
            ahead += a.splits;
            load(ahead);
        }
    }
    if constexpr (!SAMPLE) {
#pragma unroll
        for (int n = 0; n < kGroups; ++n) {
            __syncwarp();
            flush(n, 0u);
        }
    }
}

// ============================================================================
// Cut
// ============================================================================
// One CTA per query.
template <int = 0>
__global__ void index_cut_kernel(Args a) {
    __shared__ Select select;
    __shared__ u32 valid[8], positive[8];
    if (threadIdx.x < 32) pdl_wait_fence_trigger();
    else pdl_wait();
    const int tid = threadIdx.x, m = blockIdx.x, first = __ldcg(a.p.first);
    const int entries = visible(a.p, first, a.from + a.count - 1), sees = visible(a.p, first, a.from + m);
    const Sampling sampling(entries, a.s.samples, a.p.k);
    if (tid == 0) a.s.listed[m] = 0u, a.s.zeros_to[m] = 0x7FFFFFFF;
    if (sees <= a.p.k) {  // finish takes all of them
        if (tid == 0) a.s.cut[m] = HUGE_VALF;
        return;
    }
    const float* sample = a.s.sample + static_cast<std::size_t>(m) * a.s.samples;
    const auto samples = [&](const auto& fn) { for_loaded(sample, sampling.count, [&](int i, float v) { fn(i, sampling.entry(i) < sees ? v : -HUGE_VALF); }); };
    u32 n = 0u, above = 0u;
    samples([&](int, float v) {
        n += v != -HUGE_VALF ? 1u : 0u;
        above += v > 0.0f ? 1u : 0u;
    });
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) n += __shfl_xor_sync(0xFFFFFFFFu, n, o), above += __shfl_xor_sync(0xFFFFFFFFu, above, o);
    if ((tid & 31) == 0) valid[tid >> 5] = n, positive[tid >> 5] = above;
    __syncthreads();
    n = above = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) n += valid[i], above += positive[i];
    // The k-th best entry is expected at place `mean` of the sample; the real place varies by about its square root.
    const float mean = static_cast<float>(a.p.k) * static_cast<float>(n) / static_cast<float>(sees);
    const float place = ceilf(mean + (sampling.shift ? 4.0f * sqrtf(mean) + 8.0f : 32.0f));
    if (place >= static_cast<float>(n)) {
        if (tid == 0) a.s.cut[m] = -HUGE_VALF;
        return;
    }
    const u32 want = static_cast<u32>(round_to_int(place));
    const float cut = value_of(nth_largest(select, want, [&](const auto& fn) { samples([&](int, float v) { fn(order_of(v)); }); }));
    if (tid == 0) a.s.cut[m] = cut;
    if (cut == 0.0f) {  // that many zeros of the sample, the first ones, are enough
        __syncthreads();
        const u32 last = nth_largest(select, want - above, [&](const auto& fn) { samples([&](int i, float v) { fn(v == 0.0f ? ~static_cast<u32>(i) : 0u); }); });
        if (tid == 0) a.s.zeros_to[m] = static_cast<int>(~last + 1u) << sampling.shift;
    }
}

// ============================================================================
// Finish
// ============================================================================
constexpr int kEdges = 256;       // entries whose FP64 scores are computed at once
constexpr int kBest = 2560;       // slow path: the best entries so far
constexpr int kSlowBins = 4096;
constexpr int kBitWords = 4544;   // of the bitmap that sorts the picks; 4 words share one running count
constexpr int kWindow = 32 * kBitWords;
constexpr u32 kZeroKey = 0x80000000u;              // order_of(+0)
constexpr u64 kZeroKey64 = 0x8000000000000000ull;  // sortable(0)
constexpr u32 kNone = 0xFFFFFFFFu, kExactZero = 0x80000000u, kAlone = 0x80000000u;

template <int H>
struct FinishMemory {
    union {
        struct {
            union {
                u32 lower[kListed];
                struct {
                    u32 bits[kBitWords];
                    std::uint16_t before[kBitWords / 4];
                };
            };
            u32 tag[kListed];  // see indexer::pack_candidate(); later the picked entries, kNone for the others
        } list;
        u32 hist[2][kSlowBins];
        struct {
            u64 key[kBest];
            u32 entry[kBest];
            std::uint16_t hole[kBest / 2], mover[kBest / 2];
        } best;
    };
    Select select;
    __align__(16) __half q[H][kDim];  // read 16 bytes at a time
    float w[H], size[H];
    double part[kThreads / 32];
    u64 edge_key[kEdges];
    u32 edge[kEdges];  // entry; bit 31: its score is exactly zero
    std::uint16_t edge_at[kEdges];
    u32 taken, edges, zeros, ahead, best_n, holes, movers, total[8];
    float highest[8];
    int lo_bin, up_bin;
    u32 in_lo, in_up, near;
};

// FP64 scores of sm.edge[0 .. n), in the order of operations of indexer_sm120.cuh: one thread adds one of the four sums of a head.
template <KeyFormat F, int H>
__device__ void exact_edges(FinishMemory<H>& sm, const IndexProblem& p, int n) {
    constexpr int kPer = 4 * H, kAtOnce = kThreads / kPer;  // threads per entry
    static_assert(kAtOnce >= 1 && sizeof(__half) == 2, "one block computes at least two entries at once");
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, slot = tid / kPer, h = (tid % kPer) >> 2, r = tid & 3;
#pragma unroll 1
    for (int base = 0; base < n; base += kAtOnce) {
        const int e = base + slot;
        const bool zero = e < n && (sm.edge[e] & kExactZero) != 0u, live = e < n && !zero;
        double x = 0.0;
        if (live) {
            const char* key = static_cast<const char*>(p.keys) + static_cast<std::size_t>(sm.edge[e]) * (F == KeyFormat::FP16 ? 2 * kDim : kDim);
#pragma unroll 1
            for (int from = 0; from < kDim; from += 32) {
                u32 v[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int at = from + 4 * j + r;
                    if constexpr (F == KeyFormat::FP16) v[j] = *reinterpret_cast<const volatile std::uint16_t*>(key + 2 * at);
                    else v[j] = ix::fp8x2_to_fp16x2(*reinterpret_cast<const volatile std::uint8_t*>(key + at)) & 0xFFFFu;
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) x += ix::widen(__half2float(sm.q[h][from + 4 * j + r]) * ix::half_bits_to_float(v[j]));  // products of FP16 values are exact in FP32
            }
        }
        const auto add = [&](int o) {
            const int lo = __shfl_xor_sync(0xFFFFFFFFu, __double2loint(x), o), hi = __shfl_xor_sync(0xFFFFFFFFu, __double2hiint(x), o);
            x += __hiloint2double(hi, lo);
        };
        add(1);
        add(2);
        if (p.relu && __double2hiint(x) < 0) x = 0.0;
        x *= static_cast<double>(live ? sm.w[h] : 0.0f);
#pragma unroll
        for (int o = 4; o < 32 && o < kPer; o <<= 1) add(o);
        if constexpr (kPer > 32) {  // several warps per entry
            if (lane == 0) sm.part[warp] = x;
            __syncthreads();
            constexpr int kWarps = kPer / 32;
            if ((tid % kPer) == 0) {
                x = sm.part[warp] + sm.part[warp + 1];
                if constexpr (kWarps == 4) x += sm.part[warp + 2] + sm.part[warp + 3];
            }
        }
        if ((tid % kPer) == 0 && e < n) {
            if (live && F == KeyFormat::FP8 && p.key_scale) x *= static_cast<double>(__ldcg(p.key_scale + sm.edge[e]));
            sm.edge_key[e] = zero ? kZeroKey64 : ix::sortable(x);
        }
        __syncthreads();
    }
}

// Slow path: keeps the `need` best of the sm.best_n entries in sm.best.
template <int H>
__device__ void keep_best(FinishMemory<H>& sm, u32 need) {
    const int tid = threadIdx.x, n = static_cast<int>(sm.best_n);
    if (static_cast<u32>(n) <= need) return;
    u64 cut_key = 0ull;
    u32 cut_index = 0u, want = need;
#pragma unroll 1
    for (int digit = 0; digit < 12; ++digit) {
        sm.select.bins[tid] = 0u;
        __syncthreads();
#pragma unroll 1
        for (int i = tid; i < n; i += kThreads) {
            const u64 key = sm.best.key[i];
            const u32 inv = ~sm.best.entry[i];
            const bool same = digit < 8 ? digit == 0 || (key >> (64 - 8 * digit)) == (cut_key >> (64 - 8 * digit))
                                        : key == cut_key && (digit == 8 || (inv >> (32 - 8 * (digit - 8))) == (cut_index >> (32 - 8 * (digit - 8))));
            if (same) atomicAdd(&sm.select.bins[ix::rank_digit(key, ~inv, digit)], 1u);
        }
        __syncthreads();
        if (tid < 32) {
            const Digit d = find_digit(sm.select.bins, want, tid);
            if (tid == 0) sm.select.found = d;
        }
        __syncthreads();
        if (digit < 8) cut_key |= static_cast<u64>(sm.select.found.digit) << (56 - 8 * digit);
        else cut_index |= sm.select.found.digit << (24 - 8 * (digit - 8));
        want -= sm.select.found.above;
        __syncthreads();
    }
    if (tid == 0) sm.holes = sm.movers = 0u;
    __syncthreads();
#pragma unroll 1
    for (int i = tid; i < n; i += kThreads) {
        const u64 key = sm.best.key[i];
        const bool stays = key > cut_key || (key == cut_key && ~sm.best.entry[i] >= cut_index);
        if (stays && static_cast<u32>(i) >= need) sm.best.mover[atomicAdd(&sm.movers, 1u)] = static_cast<std::uint16_t>(i);
        if (!stays && static_cast<u32>(i) < need) sm.best.hole[atomicAdd(&sm.holes, 1u)] = static_cast<std::uint16_t>(i);
    }
    __syncthreads();
#pragma unroll 1
    for (u32 i = tid; i < sm.movers; i += kThreads) {
        sm.best.key[sm.best.hole[i]] = sm.best.key[sm.best.mover[i]];
        sm.best.entry[sm.best.hole[i]] = sm.best.entry[sm.best.mover[i]];
    }
    __syncthreads();
    if (tid == 0) sm.best_n = need;
    __syncthreads();
}

// Slow path: every visible entry of one query, by one CTA. Appends the k picked entries to out; sm.taken counts them.
template <KeyFormat F, int H>
__device__ __noinline__ void search_alone(FinishMemory<H>& sm, const Args& a, int sees, u32* out) {
    constexpr int kTilesPer = Group<H>::kTilesPer;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, tq = lane & 3;
    const ix::Problem p{a.p.keys, a.p.key_scale, sees, nullptr, nullptr, a.p.relu, a.p.k};
    const u32 k = static_cast<u32>(a.p.k);
    float weight[kTilesPer][2], size[kTilesPer][2], weighted = 0.0f;
#pragma unroll
    for (int t = 0; t < kTilesPer; ++t)
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const int h = ix::head_in_row<H>(t, g + 8 * b);
            weight[t][b] = h < H ? sm.w[h] : 0.0f;
            size[t][b] = h < H ? sm.size[h] : 0.0f;
        }
#pragma unroll 1
    for (int h = 0; h < H; ++h) weighted += sm.size[h] * fabsf(sm.w[h]);
    // Calls fn(real, lower, upper, exactly zero, entry) for the 8 keys of an octet; lanes 0 ... 7 report.
    const auto octet = [&](int o, const auto& fn) {
        ix::KeyTile<F, kDim, 8> keys;
        keys.load(p, o, lane);
        u32 x[kDim / 8], top = 0u;
        keys.unpack(0, x);
#pragma unroll
        for (int i = 0; i < kDim / 8; ++i) top = ix::max_u16x2(top, x[i] & 0x7FFF7FFFu);
        top = max(top >> 16, top & 0xFFFFu);
        top = max(top, __shfl_xor_sync(0xFFFFFFFFu, top, 1));
        top = max(top, __shfl_xor_sync(0xFFFFFFFFu, top, 2));
        const float bounds[2] = {ix::half_bits_to_float(__shfl_sync(0xFFFFFFFFu, top, 8 * tq)), ix::half_bits_to_float(__shfl_sync(0xFFFFFFFFu, top, 8 * tq + 4))};
        const int entry = 8 * o + ix::reported_key(lane);
        const bool real = lane < 8 && entry < sees;
        // Lane tq of a quad holds the values 32 tq ... 32 tq + 31 of a key (KeyTile), so it takes the same ones of the query.
        const Group<H> group([&](int t, float (&c)[4]) {
            const int h0 = ix::head_in_row<H>(t, g), h1 = ix::head_in_row<H>(t, g + 8);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint2 y = h0 < H ? *reinterpret_cast<const uint2*>(&sm.q[h0][32 * tq + 4 * i]) : make_uint2(0u, 0u);
                const uint2 z = h1 < H ? *reinterpret_cast<const uint2*>(&sm.q[h1][32 * tq + 4 * i]) : make_uint2(0u, 0u);
                ix::mma_16x8x16(c, y.x, z.x, y.y, z.y, x[2 * i], x[2 * i + 1]);
            }
        });
        const float scale = F == KeyFormat::FP8 && p.key_scale && entry < sees ? __ldcg(p.key_scale + entry) : 1.0f;
        const float v = group.score(lane, weight, a.floor) * scale + 0.0f;
        const bool zero = group.zero(lane, weight, size, bounds, a.floor);
        const u32 largest = __shfl_sync(0xFFFFFFFFu, top, 4 * ix::reported_key(lane));  // not inside the selection: every lane has to take part
        const float e = zero ? 0.0f : error_of(weighted, ix::half_bits_to_float(largest) * scale);
        fn(real, order_of(v - e), order_of(v + e), zero, static_cast<u32>(entry));
    };
    const int octets = (sees + 7) / 8;
    u32* const counts = reinterpret_cast<u32*>(&sm.hist);  // both histograms as one array: an index past the end of sm.hist[0] would be undefined
    // Narrows the range [lo, hi] in which the k-th best score lies, 4096 steps at a time.
    u32 lo = 0u, hi = 0xFFFFFFFFu;
#pragma unroll 1
    for (int pass = 0; pass < 4; ++pass) {
        int shift = 0;
        while (((hi - lo) >> shift) >= static_cast<u32>(kSlowBins)) ++shift;
#pragma unroll 1
        for (int i = tid; i < 2 * kSlowBins; i += kThreads) counts[i] = 0u;
        if (tid == 0) sm.in_lo = sm.in_up = 0u;
        __syncthreads();
#pragma unroll 1
        for (int o = warp; o < octets; o += kThreads / 32) {
            octet(o, [&](bool real, u32 lower, u32 upper, bool, u32) {
                if (!real) return;
                if (lower > hi) atomicAdd(&sm.in_lo, 1u);
                else if (lower >= lo) atomicAdd(&sm.hist[0][(lower - lo) >> shift], 1u);
                if (upper > hi) atomicAdd(&sm.in_up, 1u);
                else if (upper >= lo) atomicAdd(&sm.hist[1][(upper - lo) >> shift], 1u);
            });
        }
        __syncthreads();
        if (tid == 0) {
            int bin = kSlowBins - 1;
            u32 run = sm.in_lo;
#pragma unroll 1
            for (; bin > 0 && run + sm.hist[0][bin] < k; --bin) run += sm.hist[0][bin];
            sm.lo_bin = bin;
        }
        if (tid == 32) {
            int bin = kSlowBins - 1;
            u32 run = sm.in_up;
#pragma unroll 1
            for (; bin > 0 && run + sm.hist[1][bin] < k; --bin) run += sm.hist[1][bin];
            sm.up_bin = bin;
        }
        __syncthreads();
        const u32 new_lo = lo + (static_cast<u32>(sm.lo_bin) << shift);
        const u64 end = static_cast<u64>(lo) + ((static_cast<u64>(sm.up_bin) + 1ull) << shift) - 1ull;
        const u32 new_hi = end < hi ? static_cast<u32>(end) : hi;
        if (tid == 0) {  // entries that are neither certainly in nor certainly out
            u32 reach = sm.in_up, over = sm.in_lo;
#pragma unroll 1
            for (int bin = sm.lo_bin; bin < kSlowBins; ++bin) reach += sm.hist[1][bin];
#pragma unroll 1
            for (int bin = sm.up_bin + 1; bin < kSlowBins; ++bin) over += sm.hist[0][bin];
            sm.near = reach - over;
            sm.taken = 0u;
            sm.ahead = over;  // certainly in
        }
        __syncthreads();
        lo = new_lo, hi = new_hi;
        const bool enough = shift == 0 || sm.near <= 512u;
        __syncthreads();
        if (enough) break;
    }
    const u32 need = k - sm.ahead;
    if (tid == 0) sm.best_n = 0u;
    // Entries above the range are in; those that overlap it are ranked in FP64.
    constexpr int kRound = kEdges / 8;  // octets of all warps together
#pragma unroll 1
    for (int start = 0; start < octets; start += kRound) {
        if (tid == 0) sm.edges = 0u;
        __syncthreads();
#pragma unroll 1
        for (int o = start + warp; o < min(octets, start + kRound); o += kThreads / 32) {
            octet(o, [&](bool real, u32 lower, u32 upper, bool zero, u32 entry) {
                if (!real) return;
                if (lower > hi) out[atomicAdd(&sm.taken, 1u)] = entry;
                else if (upper >= lo) sm.edge[atomicAdd(&sm.edges, 1u)] = entry | (zero ? kExactZero : 0u);
            });
        }
        __syncthreads();
        const int n = static_cast<int>(sm.edges);
        if (n > 0 && need > 0u) {
            exact_edges<F, H>(sm, a.p, n);
            if (tid < n) {
                sm.best.key[sm.best_n + tid] = sm.edge_key[tid];
                sm.best.entry[sm.best_n + tid] = sm.edge[tid] & ~kExactZero;
            }
            __syncthreads();
            if (tid == 0) sm.best_n += n;
            __syncthreads();
            if (sm.best_n > static_cast<u32>(kBest - kEdges)) keep_best(sm, need);
        }
        __syncthreads();
    }
    if (need > 0u) {
        keep_best(sm, need);
        const u32 taken = sm.taken;
        __syncthreads();
#pragma unroll 1
        for (u32 i = tid; i < need; i += kThreads) out[taken + i] = sm.best.entry[i];
    }
    __syncthreads();
}

// Writes the entries of sm.list.tag[0 .. n) that are not kNone to out, in ascending order.
template <int H>
__device__ void write_sorted(FinishMemory<H>& sm, u32* out, int n, int sees) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    u32* bits = sm.list.bits;
    u32 done = 0u;
#pragma unroll 1
    for (int from = 0; from < sees; from += kWindow) {
        const int fours = (min(sees - from, kWindow) + 127) / 128, each = (fours + kThreads - 1) / kThreads;  // groups of 4 words
#pragma unroll 1
        for (int i = tid; i < fours; i += kThreads) reinterpret_cast<uint4*>(bits)[i] = make_uint4(0u, 0u, 0u, 0u);
        __syncthreads();
        const auto mine = [&](const auto& fn) {
            for_each(n, [&](int i) { return sm.list.tag[i]; }, [&](int, u32 v) {
                if (v != kNone && v - static_cast<u32>(from) < static_cast<u32>(kWindow)) fn(v - static_cast<u32>(from));
            });
        };
        mine([&](u32 e) { atomicOr(&bits[e >> 5], 1u << (e & 31u)); });
        __syncthreads();
        u32 own = 0u;
#pragma unroll 1
        for (int i = tid * each; i < min(fours, (tid + 1) * each); ++i) {
            const uint4 b = reinterpret_cast<const uint4*>(bits)[i];
            own += __popc(b.x) + __popc(b.y) + __popc(b.z) + __popc(b.w);
        }
        u32 upto = own;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const u32 y = __shfl_up_sync(0xFFFFFFFFu, upto, o);
            if (lane >= o) upto += y;
        }
        if (lane == 31) sm.total[warp] = upto;
        __syncthreads();
        u32 at = upto - own, all = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (i < warp) at += sm.total[i];
            all += sm.total[i];
        }
#pragma unroll 1
        for (int i = tid * each; i < min(fours, (tid + 1) * each); ++i) {
            const uint4 b = reinterpret_cast<const uint4*>(bits)[i];
            sm.list.before[i] = static_cast<std::uint16_t>(at);
            at += __popc(b.x) + __popc(b.y) + __popc(b.z) + __popc(b.w);
        }
        __syncthreads();
        for_each(n, [&](int i) {
            const u32 v = sm.list.tag[i], e = v - static_cast<u32>(from);
            const bool on = v != kNone && e < static_cast<u32>(kWindow);
            const uint4 b = on ? reinterpret_cast<const uint4*>(bits)[e >> 7] : make_uint4(0u, 0u, 0u, 0u);
            const u32 w[4] = {b.x, b.y, b.z, b.w}, word = (e >> 5) & 3u;
            u32 place = on ? done + sm.list.before[e >> 7] : kNone;
#pragma unroll
            for (u32 j = 0u; j < 4u; ++j) place += j < word ? __popc(w[j]) : j == word ? __popc(w[j] & ((1u << (e & 31u)) - 1u)) : 0u;
            return make_uint2(place, v);
        }, [&](int, uint2 x) { if (x.x != kNone) out[x.x] = x.y; });
        done += all;
        __syncthreads();
    }
}

// One CTA of 256 threads per query.
template <KeyFormat F, int H>
__global__ __maxnreg__(128) void index_finish_kernel(Args a) {
    using Memory = FinishMemory<H>;
    extern __shared__ __align__(16) unsigned char index_finish_smem[];
    Memory& sm = *reinterpret_cast<Memory*>(index_finish_smem);
    if (threadIdx.x < 32) pdl_wait_fence_trigger();
    else pdl_wait();
    const int tid = threadIdx.x, m = blockIdx.x, k = a.p.k;
    const int first = __ldcg(a.p.first), sees = visible(a.p, first, a.from + m);
    u32* out = a.out.index + static_cast<std::size_t>(a.from + m) * k;
    if (sees <= k) {
#pragma unroll 1
        for (int i = tid; i < k; i += kThreads) out[i] = i < sees ? static_cast<u32>(i) : 0xFFFFFFFFu;
        if (tid == 0) a.out.count[a.from + m] = static_cast<u32>(sees > 0 ? sees : 0);
        return;
    }
    const std::size_t row = static_cast<std::size_t>(a.from + m) * H;
    const u32 listed = __ldcg(a.s.listed + m) & ~kAlone, want = static_cast<u32>(k);
    const float cut = __ldcg(a.s.cut + m), weight = tid < H ? (a.p.w ? __ldcg(a.p.w + row + tid) : 1.0f) : 0.0f;
    bool slow = listed < want || listed > static_cast<u32>(kListed);
    int n = static_cast<int>(listed);
    for_loaded(reinterpret_cast<const uint4*>(a.p.q + row * kDim), H * kDim / 8, [&](int i, uint4 v) { reinterpret_cast<uint4*>(sm.q)[i] = v; });
    if (tid < H) sm.w[tid] = weight;
    if (tid == 0) sm.taken = sm.edges = sm.zeros = sm.ahead = 0u;
    if (!slow) {
        for_loaded(a.s.list + static_cast<std::size_t>(m) * kListed, n, [&](int i, uint2 c) {
            sm.list.lower[i] = c.x;
            sm.list.tag[i] = c.y;
        });
        __syncthreads();
        const auto lower = [&](int i) { return order_of(__uint_as_float(sm.list.lower[i])); };
        // The k-th best score is not below the k-th largest lower bound, lo.
        const u32 lo = nth_largest(sm.select, want, [&](const auto& fn) { for_each(n, lower, [&](int, u32 v) { fn(v); }); });
        // What the scan left out has an upper bound below the cut. That is only safe if k entries certainly reach the cut.
        slow = lo < order_of(cut);
        if (!slow) {
            // At most k - 1 lower bounds lie above lo, so the k-th best score is not above the largest upper bound of the others.
            float top = -HUGE_VALF;
            const auto both = [&](int i) { return make_uint2(sm.list.lower[i], sm.list.tag[i]); };
            for_each(n, both, [&](int, uint2 c) {
                const float x = __uint_as_float(c.x);
                if (order_of(x) <= lo) top = fmaxf(top, ix::upper_of(x, c.y >> 24));
            });
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, o));
            if ((tid & 31) == 0) sm.highest[tid >> 5] = top;
            __syncthreads();
#pragma unroll
            for (int i = 0; i < 8; ++i) top = fmaxf(top, sm.highest[i]);
            const u32 hi = order_of(top + 0.0f);
            // In: above the range. Out: below it. Exact zeros inside it stay in the list, the others go to FP64.
            const auto zero = [&](int i) { return sm.list.lower[i] == 0u && (sm.list.tag[i] >> 24) == 0u; };
            const bool zeros_near = lo <= kZeroKey && hi >= kZeroKey;
            u32 taken = 0u, zeros = 0u;
            for_each(n, both, [&](int i, uint2 c) {
                const u32 entry = c.y & 0xFFFFFFu;
                const float x = __uint_as_float(c.x);
                if (order_of(x) > hi) {
                    ++taken;
                    sm.list.tag[i] = entry;
                    sm.list.lower[i] = 1u;  // not an exact zero any more
                } else if (zeros_near && c.x == 0u && (c.y >> 24) == 0u) {
                    ++zeros;
                } else {
                    if (order_of(ix::upper_of(x, c.y >> 24) + 0.0f) >= lo) {
                        const u32 e = atomicAdd(&sm.edges, 1u);
                        if (e < static_cast<u32>(kEdges)) sm.edge[e] = entry, sm.edge_at[e] = static_cast<std::uint16_t>(i);
                    }
                    sm.list.tag[i] = kNone;
                }
            });
            if (taken) atomicAdd(&sm.taken, taken);
            if (zeros) atomicAdd(&sm.zeros, zeros);
            __syncthreads();
            const u32 edges = sm.edges, need = want - sm.taken;
            slow = edges > static_cast<u32>(kEdges);
            __syncthreads();
            if (!slow) {
                const bool edge = static_cast<u32>(tid) < edges;
                u64 key = 0ull;
                if (edges > 0u) {
                    exact_edges<F, H>(sm, a.p, static_cast<int>(edges));
                    if (edge) {
                        key = sm.edge_key[tid];
                        if (key > kZeroKey64) atomicAdd(&sm.ahead, 1u);
                        if (key == kZeroKey64) {  // one of the zeros after all
                            atomicAdd(&sm.zeros, 1u);
                            sm.list.tag[sm.edge_at[tid]] = sm.edge[tid];
                            sm.list.lower[sm.edge_at[tid]] = 0u;
                        }
                    }
                }
                __syncthreads();
                zeros = sm.zeros;
                const u32 ahead = sm.ahead;
                if (edge && key != kZeroKey64) {
                    const u32 entry = sm.edge[tid];
                    u32 rank = key < kZeroKey64 ? zeros : 0u;
#pragma unroll 1
                    for (u32 j = 0u; j < edges; ++j) rank += sm.edge_key[j] != kZeroKey64 && (sm.edge_key[j] > key || (sm.edge_key[j] == key && sm.edge[j] < entry)) ? 1u : 0u;
                    if (rank < need) {
                        sm.list.tag[sm.edge_at[tid]] = entry;
                        sm.list.lower[sm.edge_at[tid]] = 1u;
                    }
                }
                __syncthreads();
                if (zeros > 0u) {  // the lowest indices win
                    const u32 some = need > ahead ? min(need - ahead, zeros) : 0u;
                    const auto open = [&](int i) { return sm.list.tag[i] != kNone && zero(i); };
                    const u32 last = some == 0u || some == zeros ? 0u : nth_largest(sm.select, some, [&](const auto& fn) {
#pragma unroll 1
                        for (int i = tid; i < n; i += kThreads) fn(open(i) ? ~sm.list.tag[i] : 0u);
                    });
#pragma unroll 1
                    for (int i = tid; i < n; i += kThreads)
                        if (open(i) && (some == 0u || ~sm.list.tag[i] < last)) sm.list.tag[i] = kNone;
                    __syncthreads();
                }
            }
        }
    }
    if (slow) {
        if (tid == 0) a.s.listed[m] = listed | kAlone;
        if (tid < H) {
            float size = 0.0f;
#pragma unroll 1
            for (int j = 0; j < kDim; ++j) size += fabsf(__half2float(sm.q[tid][j]));
            sm.size[tid] = size;
        }
        __syncthreads();
        search_alone<F, H>(sm, a, sees, out);
        __threadfence();  // the picks were written by other threads of this block
        __syncthreads();
#pragma unroll 1
        for (int i = tid; i < k; i += kThreads) sm.list.tag[i] = *const_cast<const volatile u32*>(out + i);
        n = k;
    }
    __syncthreads();
    write_sorted(sm, out, n, sees);
    if (tid == 0) a.out.count[a.from + m] = want;
}
}  // namespace detail

// ============================================================================
// Launch
// ============================================================================
// Shares per group of queries, so that the CTAs fill whole waves of one CTA per SM as well as possible. The time is ceil(groups * n / SMs) / n.
inline int even_splits(int groups, int sm_count, int most) {
    int best = 1;
    float least = 1e30f;
    for (int n = 1; n <= most; ++n) {
        const float cost = static_cast<float>((groups * n + sm_count - 1) / sm_count) / n * (1.0f + 0.002f * n / most);
        if (cost < least * 0.995f) least = cost, best = n;
    }
    return best;
}
inline IndexConfig default_index_config(const Card& card, int H, int M) {
    const int queries = M < kChunk ? M : kChunk, per = kScanWarps * kScanRows / H, groups = (queries + per - 1) / per;
    IndexConfig c;
    c.splits = c.sample_splits = even_splits(groups, card.sm_count, card.sm_count / groups > 8 ? 2 * card.sm_count / groups : 16);
    return c;
}

template <KeyFormat F, int H>
inline cudaError_t search_index(const IndexProblem& p, const IndexConfig& c, const IndexState& s, const IndexOutput& out, cudaStream_t stream, bool pdl) {
    static_assert(H == 4 || H == 8 || H == 16 || H == 32, "4, 8, 16 or 32 heads");
    if (p.M < 1 || (p.M < kChunk ? p.M : kChunk) > s.queries || p.k < 1 || p.k > ix::kMaxK || p.group_shift < 0 || p.group_shift > 8 || c.splits < 1 || c.sample_splits < 1) return cudaErrorInvalidValue;
    constexpr int kPer = kScanWarps * kScanRows / H;
    detail::Args a{p, s, out, 0, 0, 1, p.relu ? 0.0f : -HUGE_VALF};
    for (; a.from < p.M; a.from += kChunk) {
        a.count = p.M - a.from < kChunk ? p.M - a.from : kChunk;
        const unsigned groups = (a.count + kPer - 1) / kPer;
        a.splits = c.sample_splits;
        cudaError_t e = launch(detail::index_scan_kernel<F, H, true>, dim3(groups, c.sample_splits), dim3(32 * kScanWarps), sizeof(detail::ScanMemory<H>), stream, pdl || a.from > 0, a);
        if (e == cudaSuccess) e = launch(detail::index_cut_kernel<0>, dim3(a.count), dim3(detail::kThreads), 0, stream, true, a);
        a.splits = c.splits;
        if (e == cudaSuccess) e = launch(detail::index_scan_kernel<F, H, false>, dim3(groups, c.splits), dim3(32 * kScanWarps), sizeof(detail::ScanMemory<H>), stream, true, a);
        if (e == cudaSuccess) e = launch(detail::index_finish_kernel<F, H>, dim3(a.count), dim3(detail::kThreads), sizeof(detail::FinishMemory<H>), stream, true, a);
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
}

}  // namespace strata::cuda::sm120_v3::block_index
