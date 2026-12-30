#pragma once
// indexer_sm120.cuh — exact top-k over up to a million cached index keys, for NVIDIA Blackwell (sm_120a).
//
// SCORE. Entry i has one key v_i of D values, shared by all heads. Query m has H heads q_mh of D values and a weight w_mh per head:
//     s_mi = scale_i * sum over h of w_mh * max(0, q_mh . v_i)            (relu = false drops the max; scale_i = 1 without key_scale)
// ENTRY. One key stands for `group` consecutive tokens: entry i covers tokens i * group ... i * group + group - 1. Hy4.1-Flash has one key
// per 4 tokens, so its top 2048 tokens are k = 512 entries. A model with one key per token has entries = tokens.
// RANK. Higher score first; on equal scores the lower index wins. Scores are compared as FP64 values in this order of operations:
//     c_r = sum over j = r, r + 4, r + 8, ... of q_j * v_j, added in this order (r = 0..3);   d_h = (c_0 + c_1) + (c_2 + c_3)
//     x_h = w_h * max(0, d_h);  neighbours are added pairwise until one value is left: (x_0 + x_1), (x_2 + x_3), ...;  s = scale * sum
// For ordinary keys and queries no FP64 addition rounds, and any other order gives the same result.
//
// USE (all pointers are device memory):
//     size_t bytes = state_bytes(M, max_entries);  State st = make_state(memory, M, max_entries);  reset_state(st, stream);   // once
//     topk<KeyFormat::FP8, H, M>(problem, default_config(card, KeyFormat::FP8, H, M, entries), st, {index, count}, stream);
// index: [M][k] entries in no particular order, count: [M] = min(k, entries), the rest of index is 0xFFFFFFFF. One State serves any number of
// layers one after the other, with up to the M it was made for; two calls that can overlap in time need two States.
//
// HOW. Two kernels. scan: every warp streams 8 FP16 or 16 FP8 keys at a time straight into registers (no shared memory, no barrier in the loop) and scores
// them with FP16 tensor cores. The rounding of tensor cores is unspecified, so a score is only used together with an error bound. Entries whose
// upper bound reaches the current cut go to the warp's own list, and their lower bounds into a histogram; the cut is the highest histogram bin
// with k entries at or above it. finish: takes what is certainly in, evaluates the few entries around the cut in FP64, and picks the rest of the
// k among them. If more than 512 entries are around the cut, because many scores are nearly equal, it first sorts most of them out with a finer
// histogram of their bounds; entries that score exactly zero are then picked by index. No input makes the result wrong, but such inputs take longer,
// and many equal scores other than zero take much longer: they all go to FP64. So leave padding out, or make it keys of zeros. Scores must be finite
// in FP32.
//
// PDL. Both kernels wait, then trigger, then read: when a kernel behind topk() starts, everything in front of topk() is complete, and it may read
// that at once. It must execute pdl_wait() before it reads index or count and before it writes keys, queries, weights or scales.

#include "sm120_common.cuh"

namespace strata::cuda::sm120_v3::indexer {

using u32 = std::uint32_t;
using u64 = unsigned long long;

enum class KeyFormat : unsigned char { FP16, FP8 };  // FP8 = E4M3 without NaN

struct Problem {
    const void* keys;        // [entries][D], 16-byte aligned
    const float* key_scale;  // FP8 only: one factor > 0 per entry, or nullptr
    int entries;
    const __half* q;         // [M][H][D], 16-byte aligned
    const float* w;          // [M][H], or nullptr for all ones
    bool relu;
    int k;                   // 1 ... kMaxK entries
};
struct Output {
    u32* index;  // [M][k]
    u32* count;  // [M]
};
struct Config {
    int grid = 0;             // CTAs of scan
    int warps = 8;            // per CTA of scan
    int finish_ctas = 0;      // CTAs of finish per query
    bool pdl = true;          // scan may start while the kernel in front of it is still running
    bool pdl_finish = true;   // finish is linked to scan
    int refresh = 31;         // one warp in refresh + 1 recomputes the cut after each tile (2^n - 1)
};

constexpr int kMaxK = 2048;
constexpr int kMaxLists = 4096;    // scan warps
constexpr int kMaxEntries = 1 << 24;
constexpr int kBinsPerOctave = 128, kOctaves = 64, kLowestOctave = -40;
constexpr int kBins = kBinsPerOctave * kOctaves;
constexpr int kCtl = 16;           // words per query: [1] top bin, [2..3] one 64-bit word: kEdgeOne, kDoneOne
// The 64-bit word counts entries that are taken (bits 0-24), entries near the cut (25-49) and CTAs of finish that are done (from 50).
constexpr u64 kEdgeOne = 1ull << 25, kDoneOne = 1ull << 50;
constexpr int kFinishWarps = 8;
constexpr int kFinishThreads = 32 * kFinishWarps;  // a constant loop stride: with blockDim.x nvcc divides to get trip counts, and that is an F2I
constexpr int kPool = 128 * kFinishWarps;
constexpr int kFine = 4096;        // bins of the refinement in finish
constexpr int kRefineCtl = 4;      // ctl words of the refinement: [4] lists claimed, [5] lists done, [6..7] the same for the second pass, [8] chunks, [9] zeros

// Error bound of a score: kErr * scale_i * max|v_i| * sum over h of |w_h| * sum over j of |q_hj|. The tensor cores cut low bits off instead of rounding: if
// every one of the 128 additions of a head lost a whole last bit, that would be 128 * 2^-23 = 2^-16 of the sum of the |products|. This is twice that. The first
// pack had 2^-18, and data made for it came close to that bound.
constexpr float kErr = 1.0f / (1 << 15);

struct State {
    u32* cut;         // [16]: cut bin of every query. All in one sector: every warp keeps reading them, and one L2 slice has to serve that
    u32* ctl;         // [M][kCtl]
    u32* hist;        // [M][kBins]: entries per bin of their lower bound
    int* shift;       // [M][kBins]: what to add to hist to count entries by their upper bound
    u32* counts;      // [M][lists]
    uint2* cand;      // [M][cand_stride]: a candidate, see pack_candidate()
    u32* fine;        // [M][3 * kFine], refinement: like hist and shift, but only over the bins around the cut; then zero scores by index
    u64* edge_key;    // [M][max_entries]
    u32* edge_index;  // [M][max_entries]
    int cand_stride;
    int max_entries;
    int queries;      // M of make_state()
};

inline std::size_t cand_entries(int max_entries) { return static_cast<std::size_t>(max_entries) + 16 * (kMaxLists + 1); }
inline std::size_t reset_bytes(int M) { return (16 + static_cast<std::size_t>(M) * (kCtl + 2 * kBins + 3 * kFine)) * sizeof(u32); }
inline std::size_t state_bytes(int M, int max_entries) {
    const std::size_t e = (static_cast<std::size_t>(max_entries) + 3) & ~static_cast<std::size_t>(3);
    return reset_bytes(M) + M * (kMaxLists * sizeof(u32) + cand_entries(static_cast<int>(e)) * sizeof(uint2) + e * (sizeof(u64) + sizeof(u32)));
}
inline State make_state(void* memory, int M, int max_entries) {
    State s;
    s.queries = M;
    s.max_entries = (max_entries + 3) & ~3;
    s.cand_stride = static_cast<int>(cand_entries(s.max_entries));
    s.cut = static_cast<u32*>(memory);
    s.ctl = s.cut + 16;
    s.hist = s.ctl + static_cast<std::size_t>(M) * kCtl;
    s.shift = reinterpret_cast<int*>(s.hist + static_cast<std::size_t>(M) * kBins);
    s.fine = reinterpret_cast<u32*>(s.shift + static_cast<std::size_t>(M) * kBins);
    s.counts = s.fine + static_cast<std::size_t>(M) * 3 * kFine;
    s.cand = reinterpret_cast<uint2*>(s.counts + static_cast<std::size_t>(M) * kMaxLists);
    s.edge_key = reinterpret_cast<u64*>(s.cand + static_cast<std::size_t>(M) * s.cand_stride);
    s.edge_index = reinterpret_cast<u32*>(s.edge_key + static_cast<std::size_t>(M) * s.max_entries);
    return s;
}
// Once after make_state(). Every topk() leaves the state ready for the next one.
inline cudaError_t reset_state(const State& s, cudaStream_t stream) { return cudaMemsetAsync(s.cut, 0, reset_bytes(s.queries), stream); }

struct Args {
    Problem p;
    State st;
    Output out;
    int tiles, lists, cap, refresh;  // cap: entries per list
    float floor;                     // 0 with relu, else -infinity
};

// ============================================================================
// Device helpers
// ============================================================================
__device__ __forceinline__ u32 max_u16x2(u32 a, u32 b) {
    u32 r;
    asm("max.u16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
__device__ __forceinline__ u32 fp8x2_to_fp16x2(u32 low_half) {  // two E4M3 values in bits 0-15
    u32 r;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(static_cast<unsigned short>(low_half)));
    return r;
}
__device__ __forceinline__ float half_bits_to_float(u32 low_half) { return __half2float(__ushort_as_half(static_cast<unsigned short>(low_half))); }

__device__ __forceinline__ void mma_16x8x16(float (&c)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Monotone: x <= y gives bin_of(x) <= bin_of(y). Everything below 2^kLowestOctave, zero and negative values included, is bin 0.
__device__ __forceinline__ int bin_of(float x) {
    const int b = (__float_as_int(x) >> 16) - ((127 + kLowestOctave) << 7);
    return min(max(b, 0), kBins - 1);
}

// A candidate in 8 bytes: the lower bound of its score as FP32, and entry | width << 24. The upper bound is lower + 2^(width - 127), or lower itself
// if width is 0. Rounding the distance up to a power of two costs a factor of two at most, on an error bound that is small against a bin.
__device__ __forceinline__ u32 width_of(float distance) {
    const u32 b = __float_as_uint(distance);
    return b ? (b >> 23) + 1u : 0u;
}
__device__ __forceinline__ float upper_of(float lower, u32 width) { return lower + __int_as_float(static_cast<int>(width << 23)); }
__device__ __forceinline__ uint2 pack_candidate(float lower, u32 width, int entry) { return make_uint2(__float_as_uint(lower), static_cast<u32>(entry) | width << 24); }
struct Candidate {
    float lower, upper;
    u32 entry;
};
__device__ __forceinline__ Candidate unpack_candidate(uint2 c) {
    const float lower = __int_as_float(static_cast<int>(c.x));
    return {lower, upper_of(lower, c.y >> 24), c.y & 0xFFFFFFu};
}

// Exact FP32 -> FP64 for zero and normal numbers, with integer instructions: conversions to FP64 run at 2 per clock and SM.
__device__ __forceinline__ double widen(float x) {
    const u32 b = __float_as_uint(x), mag = b & 0x7FFFFFFFu;
    const u32 hi = mag ? (b & 0x80000000u) | ((mag >> 3) + (896u << 20)) : 0u;
    return __hiloint2double(static_cast<int>(hi), static_cast<int>(b << 29));
}
// Orders like the FP64 value, with -0 equal to +0.
__device__ __forceinline__ u64 sortable(double x) {
    const u64 b = static_cast<u64>(__double_as_longlong(x));
    if (b == 0x8000000000000000ull) return b;
    return (b >> 63) ? ~b : b | 0x8000000000000000ull;
}

// ============================================================================
// Scan
// ============================================================================
// Keys are the B operand of the tensor cores and queries the A operand. One lane then needs D / 4 values of one key, and because it does not
// matter which dimension is which k index as long as both sides agree, these are a plain 16-byte aligned stretch of global memory: a 128-bit
// load puts them into the very registers that two MMAs read.
template <int H, int D, int M>
struct ScanShared {
    static constexpr int kPerTile = H >= 16 ? 1 : 16 / H;                // queries in one MMA tile of 16 heads
    static constexpr int kTilesPer = H == 32 ? 2 : 1;                    // MMA tiles of one group
    static constexpr int kGroups = (M + kPerTile - 1) / kPerTile;        // a group is scored at once and holds kPerTile queries
    static constexpr int kTiles = kGroups * kTilesPer;
    uint4 q[kTiles][D / 16][32];  // A fragment of (tile, k step, lane)
    float w[kTiles][16];
    float l1[M * H];              // |w| * sum of |q|
    float err[M], inv[M];
    u32 cut[M], top[M];
    u32 end[32][M];               // where the list of (warp, query) ends in State::cand
};

// Entries per warp and step. 16 FP8 keys fill 16 registers like 8 FP16 keys do, but only the smallest kernels have room for the
// second half of them while they score the first.
template <KeyFormat F, int H, int M>
constexpr int kTileOf = F == KeyFormat::FP8 && ScanShared<H, 128, M>::kTiles == 1 ? 16 : 8;

// Which head (query * H + head) sits in which row of an MMA tile. The order makes lane >> 3 the query after the shuffles of group_score().
template <int H>
__device__ __forceinline__ int head_in_row(int tile, int row) {
    if constexpr (H == 4) return (4 * tile + ((row >> 3) & 1) + 2 * ((row >> 2) & 1)) * 4 + (row & 3);
    else return 16 * tile + row;
}

template <int H, int D, int M>
__device__ __forceinline__ void load_queries(ScanShared<H, D, M>& sm, const Problem& p, int lane, int warp, int warps) {
    constexpr int kWords = D / 8;
    const int quad = lane & 3;
    for (int n = 2 * warp; n < 2 * sm.kTiles; n += 2 * warps) {
#pragma unroll 1
        for (int b = 0; b < 2; ++b) {
            const int row = (lane >> 2) + 8 * b, c = head_in_row<H>(n >> 1, row);
            u32 x[kWords];
            const uint4* src = reinterpret_cast<const uint4*>(p.q + c * D + quad * (D / 4));
#pragma unroll
            for (int i = 0; i < kWords / 4; ++i) {
                const uint4 v = c < M * H ? __ldcg(src + i) : make_uint4(0u, 0u, 0u, 0u);
                x[4 * i] = v.x, x[4 * i + 1] = v.y, x[4 * i + 2] = v.z, x[4 * i + 3] = v.w;
            }
            const float w = c >= M * H ? 0.0f : p.w ? __ldcg(p.w + c) : 1.0f;
            float l1 = 0.0f;
#pragma unroll
            for (int i = 0; i < kWords; ++i) l1 += half_bits_to_float(x[i] & 0x7FFFu) + half_bits_to_float((x[i] >> 16) & 0x7FFFu);
            l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 1);
            l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 2);
#pragma unroll
            for (int s = 0; s < D / 16; ++s) {
                u32* a = reinterpret_cast<u32*>(&sm.q[n >> 1][s][lane]);
                a[b] = x[2 * s];
                a[b + 2] = x[2 * s + 1];
            }
            if (quad == 0) {
                sm.w[n >> 1][row] = w;
                if (c < M * H) sm.l1[c] = l1 * fabsf(w);
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < M) {
        const int m = threadIdx.x;
        float l1 = 0.0f;
        for (int h = 0; h < H; ++h) l1 += sm.l1[m * H + h];
        l1 *= 1.0001f;
        sm.err[m] = kErr * l1;
        sm.inv[m] = l1 > 1e-30f ? 1.0f / l1 : 1.0f;
        sm.cut[m] = sm.top[m] = 0u;
    }
    __syncthreads();
}

// This lane's part of the keys tile * Tile + 8 * half + (lane >> 2). Rows past the end are zero and never read. __ldcs goes through the L1; the fence
// between the kernel's wait and its first load invalidates that, so it cannot return keys from before the wait. __ldcg cost up to 9% more time.
template <KeyFormat F, int D, int Tile>
struct KeyTile {
    static constexpr int kHalves = Tile / 8;
    static constexpr int kRaw = F == KeyFormat::FP16 ? D / 32 : D / 64;  // 16-byte words per lane and key
    uint4 raw[kHalves][kRaw];

    __device__ __forceinline__ void load(const Problem& p, int tile, int lane) {
#pragma unroll
        for (int b = 0; b < kHalves; ++b) {
            const int i = tile * Tile + 8 * b + (lane >> 2);
            const uint4* src = static_cast<const uint4*>(p.keys) + static_cast<std::size_t>(i) * (4 * kRaw) + (lane & 3) * kRaw;
#pragma unroll
            for (int j = 0; j < kRaw; ++j) raw[b][j] = i < p.entries ? __ldcs(src + j) : make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __device__ __forceinline__ void unpack(int half, u32 (&x)[D / 8]) const {
#pragma unroll
        for (int j = 0; j < kRaw; ++j) {
            const u32 v[4] = {raw[half][j].x, raw[half][j].y, raw[half][j].z, raw[half][j].w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if constexpr (F == KeyFormat::FP16) {
                    x[4 * j + i] = v[i];
                } else {
                    x[8 * j + 2 * i] = fp8x2_to_fp16x2(v[i] & 0xFFFFu);
                    x[8 * j + 2 * i + 1] = fp8x2_to_fp16x2(v[i] >> 16);
                }
            }
        }
    }
};

// After the shuffles a lane reports on another key than the one it loaded.
__device__ __forceinline__ int reported_key(int lane) { return 2 * (lane & 3) + ((lane >> 2) & 1); }

// Largest |value| of the key that this lane reports on.
template <int D>
__device__ __forceinline__ float key_max(const u32 (&x)[D / 8], int lane) {
    u32 a = 0u;
#pragma unroll
    for (int i = 0; i < D / 8; ++i) a = max_u16x2(a, x[i] & 0x7FFF7FFFu);
    a = max(a >> 16, a & 0xFFFFu);
    a = max(a, __shfl_xor_sync(0xFFFFFFFFu, a, 1));
    a = max(a, __shfl_xor_sync(0xFFFFFFFFu, a, 2));
    return half_bits_to_float(__shfl_sync(0xFFFFFFFFu, a, 4 * reported_key(lane)));
}

// Scores 8 keys against one group. The result, before scale, belongs to key reported_key(lane) and to query lane >> 3 of the group; lanes from
// 8 * kPerTile on hold copies.
template <int H, int D, int M>
__device__ __forceinline__ float group_score(const ScanShared<H, D, M>& sm, const u32 (&x)[D / 8], int group, int lane, float floor) {
    using Shared = ScanShared<H, D, M>;
    const int row = lane >> 2;
    const bool odd = (row & 1) != 0;
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
#pragma unroll
    for (int t = 0; t < Shared::kTilesPer; ++t) {
        const int n = group * Shared::kTilesPer + t;
        float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int s = 0; s < D / 16; ++s) {
            const uint4 a = sm.q[n][s][lane];
            mma_16x8x16(c, a.x, a.y, a.z, a.w, x[2 * s], x[2 * s + 1]);
        }
        const float w0 = sm.w[n][row], w1 = sm.w[n][row + 8];
        r0 += w0 * fmaxf(c[0], floor);
        r1 += w0 * fmaxf(c[1], floor);
        r2 += w1 * fmaxf(c[2], floor);
        r3 += w1 * fmaxf(c[3], floor);
    }
    float v;
    if constexpr (H >= 16) {
        r0 += r2;
        r1 += r3;
        v = (odd ? r1 : r0) + __shfl_xor_sync(0xFFFFFFFFu, odd ? r0 : r1, 4);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    } else {
        const float v0 = (odd ? r1 : r0) + __shfl_xor_sync(0xFFFFFFFFu, odd ? r0 : r1, 4);
        const float v1 = (odd ? r3 : r2) + __shfl_xor_sync(0xFFFFFFFFu, odd ? r2 : r3, 4);
        const bool second = (lane & 8) != 0;
        v = (second ? v1 : v0) + __shfl_xor_sync(0xFFFFFFFFu, second ? v0 : v1, 8);
    }
    if constexpr (H >= 8) v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    return v;
}

// Raises the cut of query m to the highest bin that has k counted entries at or above it. It looks at 256 bins only; what lies outside, or is
// not counted yet, makes the cut lower than it could be but never wrong. cut and top count on lane 0 only. One warp.
__device__ __forceinline__ void raise_cut(const State& st, int m, int k, int cut, int top, int lane) {
    const int base = __shfl_sync(0xFFFFFFFFu, min(max(cut, top - 207), kBins - 256) & ~15, 0);
    const uint4* src = reinterpret_cast<const uint4*>(st.hist + m * kBins + base + 8 * lane);
    const uint4 a = __ldcg(src), b = __ldcg(src + 1);
    const u32 sum = a.x + a.y + a.z + a.w + b.x + b.y + b.z + b.w;
    u32 from = sum;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const u32 y = __shfl_down_sync(0xFFFFFFFFu, from, o);
        if (lane + o < 32) from += y;
    }
    u32 run = from - sum;
    const u32 want = static_cast<u32>(k);
    if (run < want && from >= want) {  // exactly one lane
        const u32 v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        int bin = base + 8 * lane;
        bool found = false;
#pragma unroll
        for (int i = 7; i >= 0; --i) {
            run += v[i];
            if (!found && run >= want) {
                found = true;
                bin += i;
            }
        }
        atomicMax(st.cut + m, static_cast<u32>(bin));
    }
}

template <KeyFormat F, int H, int D, int M>
__global__ __maxnreg__(64) void indexer_scan_kernel(Args a) {
    using Shared = ScanShared<H, D, M>;
    constexpr int kTile = kTileOf<F, H, M>;
    using Keys = KeyTile<F, D, kTile>;
    constexpr int kUnroll = Shared::kGroups <= 2 ? Shared::kGroups : 1;
    extern __shared__ __align__(16) unsigned char smem[];
    pdl_wait_fence_trigger();
    Shared& sm = *reinterpret_cast<Shared*>(smem);
    const State& st = a.st;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, list = warp * gridDim.x + blockIdx.x;

    // The first keys are on their way while the queries are being prepared.
    Keys keys;
    float scale[Keys::kHalves];
    u32 fresh = 0u;
    const auto load = [&](int tile) {
        keys.load(a.p, tile, lane);
#pragma unroll
        for (int b = 0; b < Keys::kHalves; ++b) {
            const int entry = tile * kTile + 8 * b + reported_key(lane);
            scale[b] = F == KeyFormat::FP8 && a.p.key_scale && entry < a.p.entries ? __ldcg(a.p.key_scale + entry) : 1.0f;
        }
    };
    int tile = list;
    if (tile < a.tiles) load(tile);
    if (lane < M) sm.end[warp][lane] = static_cast<u32>(lane * st.cand_stride + list * a.cap);
    load_queries<H, D, M>(sm, a.p, lane, warp, blockDim.x >> 5);

    for (int step = list; tile < a.tiles; ++step) {
        if (lane < M && fresh > sm.cut[lane]) sm.cut[lane] = fresh;
#pragma unroll
        for (int b = 0; b < Keys::kHalves; ++b) {
            const int entry = tile * kTile + 8 * b + reported_key(lane);
            u32 x[D / 8];
            keys.unpack(b, x);
            const float bound = key_max<D>(x, lane) * scale[b];
#pragma unroll kUnroll
            for (int g = 0; g < Shared::kGroups; ++g) {
                const int m = g * Shared::kPerTile + (lane >> 3), mm = m < M ? m : 0;
                const float s = group_score<H, D, M>(sm, x, g, lane, a.floor) * scale[b], e = sm.err[mm] * bound, inv = sm.inv[mm];
                const bool pass = lane < 8 * Shared::kPerTile && m < M && entry < a.p.entries && bin_of((s + e) * inv) >= static_cast<int>(sm.cut[mm]);
                const u32 votes = __ballot_sync(0xFFFFFFFFu, pass);
                if (votes) {
                    const u32 mine = votes & (0xFFu << (lane & 24)), before = __popc(mine & ((1u << lane) - 1u));
                    const u32 end = sm.end[warp][mm];
                    if (pass) {
                        const float lower = (s - e) * inv;
                        const u32 width = width_of(2.0f * e * inv);
                        const int lo = bin_of(lower), hi = bin_of(upper_of(lower, width));
                        st.cand[end + before] = pack_candidate(lower, width, entry);
                        atomicAdd(st.hist + m * kBins + lo, 1u);
                        if (lo != hi) {
                            atomicAdd(st.shift + m * kBins + hi, 1);
                            atomicAdd(st.shift + m * kBins + lo, -1);
                        }
                        if (static_cast<u32>(hi) > sm.top[m]) atomicMax(&sm.top[m], static_cast<u32>(hi));
                    }
                    __syncwarp();
                    if (pass && before == 0u) sm.end[warp][m] = end + __popc(mine);
                    __syncwarp();
                }
            }
        }
        if ((step & a.refresh) == a.refresh) {
            for (int m = 0; m < M; ++m) raise_cut(st, m, a.p.k, static_cast<int>(sm.cut[m]), static_cast<int>(sm.top[m]), lane);
        }
        tile += a.lists;
        if (tile < a.tiles) {
            load(tile);
            // The cut rises fast in the first steps and slowly later. Reading it every time would keep one L2 slice busy on cards with many SMs.
            const int done = step - list;
            if (lane < M && (done < 4 || ((done + warp) & 3) == 0)) fresh = __ldcg(st.cut + lane);
        }
    }

    if (lane < M) st.counts[lane * kMaxLists + list] = sm.end[warp][lane] - static_cast<u32>(lane * st.cand_stride + list * a.cap);
    __syncthreads();
    if (threadIdx.x < M) atomicMax(st.ctl + threadIdx.x * kCtl + 1, sm.top[threadIdx.x]);
}
// ============================================================================
// Finish
// ============================================================================
template <int H, int D>
struct FinishShared {
    __half q[H][D];
    __half v[kFinishWarps][32 / H][D];  // the keys that a warp is evaluating
    u64 key[kPool];
    u32 edge[kPool], taken[kPool];
    u32 digits[256];
    float w[H];
    u64 totals;
    int cut_lo, cut_hi;  // the k-th best score lies in no bin below cut_lo; fewer than k entries can lie above cut_hi
    u32 taken_n, edge_n, more, top;
    u32 reach_lo, above_hi;  // entries whose upper bound reaches cut_lo, and entries that lie above cut_hi for certain
    int fine_lo, fine_hi;    // the same four for the refinement
    u32 fine_reach, fine_above;
    int index_cut;
    u32 chunk;
    float l1;
};

// Finds both cuts by adding up the histograms from the top. One warp.
__device__ __forceinline__ void find_cuts(u32 top, const uint4* hist, const uint4* shift, u32 k, int lane, int* cut_lo, int* cut_hi, u32* reach, u32* beyond) {
    if (lane == 0) *cut_lo = 0, *cut_hi = -1, *reach = *beyond = 0u;  // fewer than k entries in all: everything is taken
    __syncwarp();
    u32 above_lo = 0u, above_hi = 0u;
    int end = static_cast<int>(top | 15u) + 1;
    while (end > 0) {
        const int bin = end - 512 + 16 * lane;
        uint4 h[4], d[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            h[i] = bin >= 0 ? __ldcg(hist + bin / 4 + i) : make_uint4(0u, 0u, 0u, 0u);
            d[i] = bin >= 0 ? __ldcg(shift + bin / 4 + i) : make_uint4(0u, 0u, 0u, 0u);
        }
        u32 own_lo = 0u, own_hi = 0u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            own_lo += h[i].x + h[i].y + h[i].z + h[i].w;
            own_hi += d[i].x + d[i].y + d[i].z + d[i].w;
        }
        own_hi += own_lo;
        u32 from_lo = own_lo, from_hi = own_hi;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const u32 y = __shfl_down_sync(0xFFFFFFFFu, from_lo, o), z = __shfl_down_sync(0xFFFFFFFFu, from_hi, o);
            if (lane + o < 32) from_lo += y, from_hi += z;
        }
        u32 run_lo = above_lo + from_lo - own_lo, run_hi = above_hi + from_hi - own_hi;
        for (int i = 3; i >= 0; --i) {
            const u32 v[4] = {h[i].x, h[i].y, h[i].z, h[i].w}, u[4] = {d[i].x, d[i].y, d[i].z, d[i].w};
#pragma unroll
            for (int j = 3; j >= 0; --j) {
                if (run_lo < k && run_lo + v[j] >= k) *cut_lo = bin + 4 * i + j, *reach = run_hi + v[j] + u[j];
                if (run_hi < k && run_hi + v[j] + u[j] >= k) *cut_hi = bin + 4 * i + j, *beyond = run_lo;
                run_lo += v[j];
                run_hi += v[j] + u[j];
            }
        }
        above_lo += __shfl_sync(0xFFFFFFFFu, from_lo, 0);
        above_hi += __shfl_sync(0xFFFFFFFFu, from_hi, 0);
        if (above_lo >= k && above_hi >= k) break;
        end -= 512;
    }
}

// The highest bin with k entries at or above it. One warp.
__device__ __forceinline__ void find_index_cut(const uint4* hist, u32 k, int lane, int* cut) {
    if (lane == 0) *cut = 0;
    __syncwarp();
    u32 above = 0u;
#pragma unroll 1
    for (int end = kFine; end > 0 && above < k; end -= 128) {
        const int bin = end - 128 + 4 * lane;
        const uint4 h = __ldcg(hist + bin / 4);
        const u32 own = h.x + h.y + h.z + h.w;
        u32 from = own;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const u32 y = __shfl_down_sync(0xFFFFFFFFu, from, o);
            if (lane + o < 32) from += y;
        }
        const u32 run = above + from - own;
        if (run < k && run + own >= k) *cut = bin + (run + h.w >= k ? 3 : run + h.w + h.z >= k ? 2 : run + h.w + h.z + h.y >= k ? 1 : 0);
        above += __shfl_sync(0xFFFFFFFFu, from, 0);
    }
}

// FP64 scores of 32 / H entries at once; lane = entry * H + head.
template <KeyFormat F, int H, int D>
__device__ __forceinline__ void exact_scores(FinishShared<H, D>& sm, const Problem& p, int first, int edges, int lane, int warp) {
    constexpr int kPer = 32 / H, kRowBytes = F == KeyFormat::FP16 ? 2 * D : D, kLoads = kRowBytes / 16;
    const int e = lane / H, h = lane % H;
    for (int i = lane; i < kPer * kLoads; i += 32) {
        const int slot = i / kLoads, part = i % kLoads;
        if (first + slot >= edges) continue;
        const uint4 v = __ldcg(static_cast<const uint4*>(p.keys) + static_cast<std::size_t>(sm.edge[first + slot]) * kLoads + part);
        if constexpr (F == KeyFormat::FP16) {
            reinterpret_cast<uint4*>(sm.v[warp][slot])[part] = v;
        } else {
            const u32 lo[4] = {fp8x2_to_fp16x2(v.x & 0xFFFFu), fp8x2_to_fp16x2(v.x >> 16), fp8x2_to_fp16x2(v.y & 0xFFFFu), fp8x2_to_fp16x2(v.y >> 16)};
            const u32 hi[4] = {fp8x2_to_fp16x2(v.z & 0xFFFFu), fp8x2_to_fp16x2(v.z >> 16), fp8x2_to_fp16x2(v.w & 0xFFFFu), fp8x2_to_fp16x2(v.w >> 16)};
            uint4* dst = reinterpret_cast<uint4*>(sm.v[warp][slot]) + 2 * part;
            dst[0] = make_uint4(lo[0], lo[1], lo[2], lo[3]);
            dst[1] = make_uint4(hi[0], hi[1], hi[2], hi[3]);
        }
    }
    __syncwarp();
    const bool live = first + e < edges;
    double x = 0.0;
    if (live) {
        double c0 = 0.0, c1 = 0.0, c2 = 0.0, c3 = 0.0;
        const uint2* q = reinterpret_cast<const uint2*>(sm.q[h]);
        const uint2* v = reinterpret_cast<const uint2*>(sm.v[warp][e]);
#pragma unroll 4
        for (int j = 0; j < D / 4; ++j) {
            const uint2 a = q[j], b = v[j];
            c0 += widen(half_bits_to_float(a.x) * half_bits_to_float(b.x));  // products of FP16 values are exact in FP32
            c1 += widen(half_bits_to_float(a.x >> 16) * half_bits_to_float(b.x >> 16));
            c2 += widen(half_bits_to_float(a.y) * half_bits_to_float(b.y));
            c3 += widen(half_bits_to_float(a.y >> 16) * half_bits_to_float(b.y >> 16));
        }
        x = (c0 + c1) + (c2 + c3);
        if (p.relu && __double2hiint(x) < 0) x = 0.0;
        x *= static_cast<double>(sm.w[h]);
    }
#pragma unroll
    for (int o = 1; o < H; o <<= 1) {
        const int lo = __shfl_xor_sync(0xFFFFFFFFu, __double2loint(x), o), hi = __shfl_xor_sync(0xFFFFFFFFu, __double2hiint(x), o);
        x += __hiloint2double(hi, lo);
    }
    if (live && h == 0) {
        if (F == KeyFormat::FP8 && p.key_scale) x *= static_cast<double>(__ldcg(p.key_scale + sm.edge[first + e]));
        sm.key[first + e] = sortable(x);
    }
    __syncwarp();
}

// Byte `digit` (0 = most significant) of the 96-bit rank (key, ~index): larger is better, and all ranks are different.
__device__ __forceinline__ u32 rank_digit(u64 key, u32 index, int digit) {
    return digit < 8 ? static_cast<u32>(key >> (56 - 8 * digit)) & 255u : (~index >> (24 - 8 * (digit - 8))) & 255u;
}

// Picks the best `need` of n entries and appends them to out, for any n: a radix selection from the top digit down. One CTA.
template <typename Shared>
__device__ __forceinline__ void select_many(Shared& sm, const u64* keys, const u32* index, int n, u32 need, u32* out) {
    u64 cut_key = 0ull;  // the rank of the worst entry that is still taken
    u32 cut_index = 0u, left = need;
    for (int digit = 0; digit < 12; ++digit) {
        for (int i = threadIdx.x; i < 256; i += kFinishThreads) sm.digits[i] = 0u;
        __syncthreads();
        for (int i = threadIdx.x; i < n; i += kFinishThreads) {
            const u64 key = __ldcg(keys + i);
            const u32 inv = digit >= 8 ? ~__ldcg(index + i) : 0u;
            const bool same = digit < 8 ? digit == 0 || (key >> (64 - 8 * digit)) == (cut_key >> (64 - 8 * digit))
                                        : key == cut_key && (digit == 8 || (inv >> (32 - 8 * (digit - 8))) == (cut_index >> (32 - 8 * (digit - 8))));
            if (same) atomicAdd(&sm.digits[rank_digit(key, ~inv, digit)], 1u);
        }
        __syncthreads();
        u32 d = 255u;
        for (; d > 0u && sm.digits[d] < left; --d) left -= sm.digits[d];
        if (digit < 8) cut_key |= static_cast<u64>(d) << (56 - 8 * digit);
        else cut_index |= d << (24 - 8 * (digit - 8));
        __syncthreads();
    }
    if (threadIdx.x == 0) sm.taken_n = 0u;
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += kFinishThreads) {
        const u64 key = __ldcg(keys + i);
        const u32 idx = __ldcg(index + i);
        if (key > cut_key || (key == cut_key && ~idx >= cut_index)) out[atomicAdd(&sm.taken_n, 1u)] = idx;
    }
}

// ---- Refinement: many entries around the cut ----
// Every CTA of finish finds the same cuts and so takes the same decision without asking the others. The work is claimed list by list, and a CTA only
// ever waits for lists that running warps have claimed, never for a CTA that may not have started: calls in other streams cannot block it.

// True only if no head of this entry can have a positive dot product, so that its score with relu is exactly zero. An FP32 sum of 128 exact products is
// off by at most 2^-17 of the sum of their sizes.
template <KeyFormat F, int H, int D>
__device__ __forceinline__ bool certainly_zero(const FinishShared<H, D>& sm, const Problem& p, u32 entry) {
    constexpr int kBytes = F == KeyFormat::FP16 ? 16 : 8;  // of 8 values
    const char* key = static_cast<const char*>(p.keys) + static_cast<std::size_t>(entry) * (D / 8) * kBytes;
#pragma unroll 1
    for (int first = 0; first < H; first += 4) {
        float c[4] = {0.0f, 0.0f, 0.0f, 0.0f}, size[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
        for (int j = 0; j < D / 8; ++j) {
            u32 x[4];
            if constexpr (F == KeyFormat::FP16) {
                const uint4 v = __ldcg(reinterpret_cast<const uint4*>(key) + j);
                x[0] = v.x, x[1] = v.y, x[2] = v.z, x[3] = v.w;
            } else {
                const uint2 v = __ldcg(reinterpret_cast<const uint2*>(key) + j);
                x[0] = fp8x2_to_fp16x2(v.x & 0xFFFFu), x[1] = fp8x2_to_fp16x2(v.x >> 16), x[2] = fp8x2_to_fp16x2(v.y & 0xFFFFu), x[3] = fp8x2_to_fp16x2(v.y >> 16);
            }
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const uint4 q = reinterpret_cast<const uint4*>(sm.q[first + h])[j];
                const u32 y[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float a = half_bits_to_float(x[i]) * half_bits_to_float(y[i]), b = half_bits_to_float(x[i] >> 16) * half_bits_to_float(y[i] >> 16);
                    c[h] += a + b;
                    size[h] += fabsf(a) + fabsf(b);
                }
            }
        }
#pragma unroll
        for (int h = 0; h < 4; ++h) if (!(c[h] + 0x1p-16f * size[h] <= 0.0f)) return false;
    }
    return true;
}

// Calls fn(valid, candidate, its place) for 32 candidates at a time until no list is left, then waits until all lists are done. claim[1] counts those. One CTA.
template <typename Fn>
__device__ __forceinline__ void for_candidates(const Args& a, int m, u32* claim, int lane, const Fn& fn) {
    u32 done = 0u;
    while (true) {
        const u32 list = __shfl_sync(0xFFFFFFFFu, lane == 0 ? atomicAdd(claim, 1u) : 0u, 0);
        if (list >= static_cast<u32>(a.lists)) break;
        const int size = static_cast<int>(__ldcg(a.st.counts + m * kMaxLists + list));
        uint2* cand = a.st.cand + static_cast<std::size_t>(m) * a.st.cand_stride + static_cast<std::size_t>(list) * a.cap + lane;
#pragma unroll 1
        for (int at = 0; at < size; at += 32) {
            const bool valid = at + lane < size;
            fn(valid, unpack_candidate(valid ? __ldcg(cand + at) : make_uint2(0u, 0u)), cand + at);
        }
        ++done;
    }
    __threadfence();
    if (lane == 0 && done) atomicAdd(claim + 1, done);
    __syncthreads();
    if (threadIdx.x == 0) {
        while (atomicAdd(claim + 1, 0u) != static_cast<u32>(a.lists)) __nanosleep(200);
    }
    __syncthreads();
    __threadfence();
}
// Adds `by` to hist[bin] for every lane that is on; lanes with the same bin share one atomic.
__device__ __forceinline__ void count_bin(u32* hist, bool on, int bin, u32 by, int lane) {
    const u32 same = __match_any_sync(0xFFFFFFFFu, on ? bin : -1);
    if (on && lane == __ffs(same) - 1) atomicAdd(hist + bin, by * static_cast<u32>(__popc(same)));
}
// Appends to the result and to the list of entries that need FP64.
__device__ __forceinline__ void append(u64* totals, bool take, bool edge, u32 entry, u32* out, u32* edge_index, int lane) {
    const u32 takes = __ballot_sync(0xFFFFFFFFu, take), edges = __ballot_sync(0xFFFFFFFFu, edge), below = (1u << lane) - 1u;
    if ((takes | edges) == 0u) return;
    u64 to = lane == 0 ? atomicAdd(totals, static_cast<u64>(__popc(takes)) + static_cast<u64>(__popc(edges)) * kEdgeOne) : 0ull;
    to = static_cast<u64>(__shfl_sync(0xFFFFFFFFu, static_cast<u32>(to >> 32), 0)) << 32 | __shfl_sync(0xFFFFFFFFu, static_cast<u32>(to), 0);
    if (take) out[static_cast<u32>(to & (kEdgeOne - 1)) + __popc(takes & below)] = entry;
    if (edge) edge_index[static_cast<u32>(to / kEdgeOne % kEdgeOne) + __popc(edges & below)] = entry;
}

template <KeyFormat F, int H, int D>
__device__ __forceinline__ void refine(FinishShared<H, D>& sm, const Args& a, int m, u32* out, int lane, int warp) {
    const State& st = a.st;
    u32* ctl = st.ctl + m * kCtl;
    u32* fine = st.fine + static_cast<std::size_t>(m) * 3 * kFine;
    u64* totals = reinterpret_cast<u64*>(ctl + 2);
    u64* keys = st.edge_key + static_cast<std::size_t>(m) * st.max_entries;
    u32* index = st.edge_index + static_cast<std::size_t>(m) * st.max_entries;
    const int cut_lo = sm.cut_lo, cut_hi = sm.cut_hi;
    // Any monotone map gives valid bins. This one spreads the bins cut_lo ... cut_hi over kFine; one of them alone gives steps of 16 ulp, and the
    // error bound is at least 32.
    const int base = (cut_lo + ((127 + kLowestOctave) << 7)) << 16, down = 20 - __clz(((cut_hi - cut_lo + 1) << 16) - 1);
    const auto fine_of = [&](float x) { return min((max(__float_as_int(x), base) - base) >> down, kFine - 1); };
    // A key of zeros has both bounds zero, and then the score is exactly zero, unless the bound is only zero because it underflowed. With the sum of
    // |w| |q| and the scale above 2^-40 it cannot.
    if (threadIdx.x == 0) sm.l1 = 0.0f;
    __syncthreads();
    if (threadIdx.x < H) {
        float l1 = 0.0f;
#pragma unroll 1
        for (int j = 0; j < D; ++j) l1 += fabsf(__half2float(sm.q[threadIdx.x][j]));
        atomicAdd(&sm.l1, l1 * fabsf(sm.w[threadIdx.x]));
    }
    __syncthreads();
    const bool zeros_ok = sm.l1 > 0x1p-39f;
    const int index_down = max(20 - __clz(a.p.entries - 1), 0);
    const auto is_zero = [&](bool on, const Candidate& x) {
        return on && zeros_ok && x.lower == 0.0f && x.upper == 0.0f && (F != KeyFormat::FP8 || !a.p.key_scale || __ldcg(a.p.key_scale + x.entry) > 0x1p-40f);
    };
    const auto index_bin = [&](u32 entry) { return kFine - 1 - static_cast<int>(entry >> index_down); };

    for_candidates(a, m, ctl + kRefineCtl, lane, [&](bool valid, Candidate x, uint2* place) {
        const int lo = bin_of(x.lower), hi = bin_of(x.upper);
        const bool take = valid && lo > cut_hi, edge = valid && !take && hi >= cut_lo;
        append(totals, take, false, x.entry, out, index, lane);
        bool zero = is_zero(edge, x);
        if (edge && !zero && cut_lo == 0 && a.p.relu && x.lower < 0.0f && certainly_zero<F, H, D>(sm, a.p, x.entry)) {
            zero = true;
            x.lower = x.upper = 0.0f;
            *place = make_uint2(0u, x.entry);  // both bounds zero, for the second pass
        }
        __syncwarp();
        const int from = fine_of(x.lower), to = fine_of(x.upper);
        count_bin(fine, edge, from, 1u, lane);
        count_bin(fine + kFine, edge && from != to, from, ~0u, lane);
        count_bin(fine + kFine, edge && from != to, to, 1u, lane);
        const u32 zeros = __ballot_sync(0xFFFFFFFFu, zero);
        if (zeros) {
            if (lane == 0) atomicAdd(ctl + 9, static_cast<u32>(__popc(zeros)));
            count_bin(fine + 2 * kFine, zero, index_bin(x.entry), 1u, lane);
        }
    });
    // Of the entries around the old cuts, the best k - above_hi are still missing.
    if (warp == 0) {
        find_cuts(kFine - 1, reinterpret_cast<const uint4*>(fine), reinterpret_cast<const uint4*>(fine + kFine), static_cast<u32>(a.p.k) - sm.above_hi, lane, &sm.fine_lo,
                  &sm.fine_hi, &sm.fine_reach, &sm.fine_above);
    }
    __syncthreads();
    const int fine_lo = sm.fine_lo, fine_hi = sm.fine_hi;
    // If only exact zeros are left, the index alone decides. Zeros are always in fine bin 0, so with fine_lo == 0 all of them are among the entries at
    // the cut, and equal numbers mean the same entries. With a higher cut they are not, and equal numbers would be chance.
    const bool ties = fine_lo == 0 && __ldcg(ctl + 9) == sm.fine_reach - sm.fine_above;
    int index_cut = 0;
    if (ties) {
        const uint4* none = reinterpret_cast<const uint4*>(fine + 2 * kFine);
        if (warp == 0) find_index_cut(none, static_cast<u32>(a.p.k) - sm.above_hi - sm.fine_above, lane, &sm.index_cut);
        __syncthreads();
        index_cut = sm.index_cut;
    }
    for_candidates(a, m, ctl + kRefineCtl + 2, lane, [&](bool valid, Candidate x, uint2* place) {
        const int lo = bin_of(x.lower), hi = bin_of(x.upper);
        const bool old = valid && lo <= cut_hi && hi >= cut_lo;
        bool take = old && fine_of(x.lower) > fine_hi, edge = old && !take && fine_of(x.upper) >= fine_lo;
        if (ties && edge) {
            const int bin = index_bin(x.entry);
            take = bin > index_cut;
            edge = bin == index_cut;
        }
        append(totals, take, edge, x.entry, out, index, lane);
    });
    const int edges = static_cast<int>(__ldcg(totals) / kEdgeOne % kEdgeOne);
    constexpr int kChunk = kFinishThreads / H;
    while (true) {
        if (threadIdx.x == 0) sm.chunk = atomicAdd(ctl + 8, 1u);
        __syncthreads();
        const int first = static_cast<int>(sm.chunk) * kChunk, n = min(edges - first, kChunk);
        if (n <= 0) break;
        if (threadIdx.x < n) {
            sm.edge[threadIdx.x] = __ldcg(index + first + threadIdx.x);
            if (ties) sm.key[threadIdx.x] = 0x8000000000000000ull;
        }
        __syncthreads();
        if (!ties) exact_scores<F, H, D>(sm, a.p, warp * (32 / H), n, lane, warp);
        __syncthreads();
        if (threadIdx.x < n) keys[first + threadIdx.x] = sm.key[threadIdx.x];
        __syncthreads();
    }
}

template <KeyFormat F, int H, int D>
__global__ __maxnreg__(64) void indexer_finish_kernel(Args a) {
    using Shared = FinishShared<H, D>;
    extern __shared__ __align__(16) unsigned char smem[];
    pdl_wait_fence_trigger();
    Shared& sm = *reinterpret_cast<Shared*>(smem);
    const State& st = a.st;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, m = blockIdx.y;
    u32* ctl = st.ctl + m * kCtl;
    const u32* hist = st.hist + m * kBins;
    const int* shift = st.shift + m * kBins;
    u32* out = a.out.index + static_cast<std::size_t>(m) * a.p.k;

    // Lists, up to 128 entries per warp and round. The first round is on its way while warp 0 finds the cuts.
    int list = blockIdx.x + gridDim.x * warp, at = 0, size = 0;
    const int list_step = gridDim.x * kFinishWarps;
    uint2 c[4];
    const auto load_round = [&] {
        const uint2* cand = st.cand + static_cast<std::size_t>(m) * st.cand_stride + static_cast<std::size_t>(list) * a.cap + at + lane;
#pragma unroll
        for (int u = 0; u < 4; ++u) c[u] = list < a.lists && at + 32 * u + lane < a.cap ? __ldcg(cand + 32 * u) : make_uint2(0u, 0u);
        if (at == 0) size = list < a.lists ? static_cast<int>(__ldcg(st.counts + m * kMaxLists + list)) : 0;
    };
    load_round();
    for (int i = threadIdx.x; i < H * D / 8; i += kFinishThreads) {
        reinterpret_cast<uint4*>(sm.q)[i] = __ldcg(reinterpret_cast<const uint4*>(a.p.q + static_cast<std::size_t>(m) * H * D) + i);
    }
    if (threadIdx.x < H) sm.w[threadIdx.x] = a.p.w ? __ldcg(a.p.w + m * H + threadIdx.x) : 1.0f;
    if (warp == 0) {
        const u32 top = __ldcg(ctl + 1);
        if (lane == 0) sm.top = top;
        find_cuts(top, reinterpret_cast<const uint4*>(hist), reinterpret_cast<const uint4*>(shift), static_cast<u32>(a.p.k), lane, &sm.cut_lo, &sm.cut_hi, &sm.reach_lo, &sm.above_hi);
    }
    if (threadIdx.x == 0) sm.taken_n = sm.edge_n = sm.more = 0u;
    __syncthreads();
    // Up to 512 entries are quickly evaluated and ranked; sorting out more of them with their bounds is faster than both.
    const bool many = STRATA_V3_UNLIKELY(sm.reach_lo - sm.above_hi > 512u);
    if (many) refine<F, H, D>(sm, a, m, out, lane, warp);

    // Entries above both cuts are certainly in, entries below are certainly out.
    while (!many) {
        if (list < a.lists) {
            const int cut_lo = sm.cut_lo, cut_hi = sm.cut_hi;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const bool valid = at + 32 * u + lane < size;
                const Candidate x = unpack_candidate(c[u]);
                const int lo = bin_of(x.lower), hi = bin_of(x.upper);
                const bool take = valid && lo > cut_hi, edge = valid && !take && hi >= cut_lo;
                const u32 takes = __ballot_sync(0xFFFFFFFFu, take), edges = __ballot_sync(0xFFFFFFFFu, edge), below = (1u << lane) - 1u;
                if (takes) {
                    const u32 to = __shfl_sync(0xFFFFFFFFu, lane == 0 ? atomicAdd(&sm.taken_n, static_cast<u32>(__popc(takes))) : 0u, 0);
                    if (take) sm.taken[to + __popc(takes & below)] = x.entry;
                }
                if (edges) {
                    const u32 to = __shfl_sync(0xFFFFFFFFu, lane == 0 ? atomicAdd(&sm.edge_n, static_cast<u32>(__popc(edges))) : 0u, 0);
                    if (edge) sm.edge[to + __popc(edges & below)] = x.entry;
                }
            }
            at += 128;
            if (at >= size) list += list_step, at = 0;
            if (list < a.lists) sm.more = 1u;
            load_round();
        }
        __syncthreads();
        const int taken = static_cast<int>(sm.taken_n), edges = static_cast<int>(sm.edge_n);
        const bool more = sm.more != 0u;
        if (threadIdx.x == 0 && taken + edges > 0) sm.totals = atomicAdd(reinterpret_cast<u64*>(ctl + 2), taken + edges * kEdgeOne);
        for (int first = warp * (32 / H); first < edges; first += kFinishThreads / H) exact_scores<F, H, D>(sm, a.p, first, edges, lane, warp);
        __syncthreads();
        const u32 to = static_cast<u32>(sm.totals & (kEdgeOne - 1)), edge_to = static_cast<u32>(sm.totals / kEdgeOne % kEdgeOne);
        for (int i = threadIdx.x; i < taken; i += kFinishThreads) out[to + i] = sm.taken[i];
        for (int i = threadIdx.x; i < edges; i += kFinishThreads) {
            const std::size_t j = static_cast<std::size_t>(m) * st.max_entries + edge_to + i;
            st.edge_key[j] = sm.key[i];
            st.edge_index[j] = sm.edge[i];
        }
        if (!more) break;
        if (threadIdx.x == 0) sm.taken_n = sm.edge_n = sm.more = 0u;
        __syncthreads();
    }

    // The CTA that gets here last sees everything the others wrote and completes the result.
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) sm.totals = atomicAdd(reinterpret_cast<u64*>(ctl + 2), kDoneOne);
    __syncthreads();
    if (static_cast<u32>(sm.totals / kDoneOne) != gridDim.x - 1u) return;
    __threadfence();
    const u32 taken = static_cast<u32>(sm.totals & (kEdgeOne - 1)), edges = static_cast<u32>(sm.totals / kEdgeOne % kEdgeOne), top = sm.top;
    const u32 want = static_cast<u32>(min(a.p.k, a.p.entries)), need = want - taken;
    const u64* keys = st.edge_key + static_cast<std::size_t>(m) * st.max_entries;
    const u32* index = st.edge_index + static_cast<std::size_t>(m) * st.max_entries;
    if (need > 0u && edges <= 512u) {
        const int n = static_cast<int>(edges);
        for (int i = threadIdx.x; i < n; i += kFinishThreads) {
            sm.key[i] = __ldcg(keys + i);
            sm.edge[i] = __ldcg(index + i);
        }
        __syncthreads();
        for (int i = threadIdx.x; i < n; i += kFinishThreads) {
            const u64 key = sm.key[i];
            const u32 idx = sm.edge[i];
            u32 rank = 0u;
            for (int j = 0; j < n; ++j) rank += sm.key[j] > key || (sm.key[j] == key && sm.edge[j] < idx) ? 1u : 0u;
            if (rank < need) out[taken + rank] = idx;
        }
    } else if (need > 0u) {
        select_many(sm, keys, index, static_cast<int>(edges), need, out + taken);
    }
    for (u32 i = want + threadIdx.x; i < static_cast<u32>(a.p.k); i += kFinishThreads) out[i] = 0xFFFFFFFFu;
    if (threadIdx.x == 0) a.out.count[m] = want;
    // Ready for the next topk().
    if (many) {
        for (int i = threadIdx.x; i < 3 * kFine / 4; i += kFinishThreads) reinterpret_cast<uint4*>(st.fine + static_cast<std::size_t>(m) * 3 * kFine)[i] = make_uint4(0u, 0u, 0u, 0u);
        if (threadIdx.x < 2) reinterpret_cast<uint4*>(ctl)[1 + threadIdx.x] = make_uint4(0u, 0u, 0u, 0u);
    }
    for (u32 i = threadIdx.x; i <= top / 4u; i += kFinishThreads) {
        reinterpret_cast<uint4*>(st.hist + m * kBins)[i] = make_uint4(0u, 0u, 0u, 0u);
        reinterpret_cast<uint4*>(st.shift + m * kBins)[i] = make_uint4(0u, 0u, 0u, 0u);
    }
    if (threadIdx.x == 0) {
        *reinterpret_cast<uint4*>(ctl) = make_uint4(0u, 0u, 0u, 0u);
        st.cut[m] = 0u;
    }
}

// ============================================================================
// Launch
// ============================================================================
// Fitted to sweeps of 36 configurations on eight cards from 30 to 188 SMs (M = 1, 4, 8; other M are not measured). One query: 8 warps per SM, as two
// CTAs or, for few entries, as one; warps that take only 1 KB of keys per step need to be 16 to keep the memory busy, and a card with few SMs has
// more bandwidth for each and wants 16 too (4 x 4 there: 1 x 12 and 3 x 4 were up to 11% slower in some linked runs). Several queries: one CTA with 8 or 12 warps, because arithmetic decides, and two CTAs per SM for finish.
inline Config default_config(const Card& card, KeyFormat f, int H, int M, int entries) {
    const int per_sm = entries / card.sm_count;
    const bool fp8 = f == KeyFormat::FP8, small_step = fp8 && M * H > 16, few_sms = card.sm_count <= 32;
    int ctas = 1, warps = 8, finish = M > 1 ? 2 : 1;
    Config c;
    if (M > 1) {
        bool wide;
        if (H == 32) wide = per_sm >= 900 || (M > 4 && fp8);
        else if (H == 16) wide = per_sm >= (M > 4 || fp8 ? 900 : 2500);
        else wide = (small_step && per_sm >= 2500) || (few_sms && per_sm >= 8000);
        if (small_step && H < 32 && per_sm >= (H == 16 ? 3000 : 8000)) ctas = 2;
        else if (wide) warps = 12;
        c.pdl = false;
    } else if (small_step && per_sm >= 1500) {
        ctas = 2, finish = 2;
    } else if (few_sms && fp8 && per_sm >= 4000) {
        ctas = 4, warps = 4, finish = 2;
    } else if (per_sm >= 512 && H != 32) {
        ctas = 2, warps = 4;
    }
    c.grid = ctas * card.sm_count;
    c.warps = warps;
    c.finish_ctas = finish * card.sm_count / M > 0 ? finish * card.sm_count / M : 1;
    return c;
}

// nullptr, or why topk() would refuse.
inline const char* config_error(const Problem& p, const Config& c, const State& st, int M) {
    if (M < 1 || M > st.queries) return "more queries than the state was made for";
    if (p.entries < 1 || p.entries > kMaxEntries || p.entries > st.max_entries) return "entries must be 1 ... the size of the state, at most 2^24";
    if (p.k < 1 || p.k > kMaxK) return "k must be 1 ... 2048";
    if (c.warps < 1 || c.warps > 32 || c.grid < 1 || c.grid * c.warps > kMaxLists) return "scan needs 1 ... 32 warps and at most 4096 in all";
    if (c.finish_ctas < 1 || c.finish_ctas > 4096) return "finish_ctas must be 1 ... 4096";
    if (c.refresh < 0 || (c.refresh & (c.refresh + 1)) != 0) return "refresh must be 2^n - 1";
    return nullptr;
}

template <KeyFormat F, int H, int M, int D = 128>
inline cudaError_t topk(const Problem& p, const Config& c, const State& st, const Output& out, cudaStream_t stream) {
    static_assert(H == 4 || H == 8 || H == 16 || H == 32, "4, 8, 16 or 32 heads; pad with zero queries and zero weights");
    static_assert(D == 64 || D == 128, "keys of 64 or 128 values");
    static_assert(M >= 1 && M <= 8, "1 ... 8 queries");
    if (config_error(p, c, st, M)) return cudaErrorInvalidValue;
    constexpr int kTile = kTileOf<F, H, M>;
    Args a{p, st, out, (p.entries + kTile - 1) / kTile, c.grid * c.warps, 0, c.refresh, p.relu ? 0.0f : -HUGE_VALF};
    a.cap = kTile * ((a.tiles + a.lists - 1) / a.lists);
    const cudaError_t e = launch(indexer_scan_kernel<F, H, D, M>, dim3(static_cast<unsigned>(c.grid)), dim3(static_cast<unsigned>(32 * c.warps)), sizeof(ScanShared<H, D, M>), stream, c.pdl, a);
    if (e != cudaSuccess) return e;
    return launch(indexer_finish_kernel<F, H, D>, dim3(static_cast<unsigned>(c.finish_ctas), static_cast<unsigned>(M)), dim3(32 * kFinishWarps),
                  sizeof(FinishShared<H, D>), stream, c.pdl_finish, a);
}

}  // namespace strata::cuda::sm120_v3::indexer
