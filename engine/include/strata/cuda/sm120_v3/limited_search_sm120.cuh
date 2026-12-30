#include <cmath>
#pragma once
// limited_search_sm120.cuh — exact top-k over cached index keys, with a limit of visible entries per token and forced entries, for sm_120a.
//
// SCORE. Entry i has one key v_i of 128 values. Query m has H heads q_mh of 128 FP16 values and a weight w_mh per head, of any sign:
//     s_mi = scale_i * sum over h of w_mh * max(0, q_mh . v_i)            (relu = false drops the max; scale_i = 1 without key scales)
// RANK. Higher score first; on equal scores the lower index wins. The order of the FP64 operations that defines a score is the one of
//   indexer_sm120.cuh (Task 18), so both return the same entries.
// VISIBLE. Token m of the step has the position t = *pos + m. An entry covers 2^shift tokens. Rule::own says what happens to the token's own entry:
//     kByScore      entries 0 .. (t + 1) / 2^shift - 1, all complete ones, have to win their place
//     kUnfinished   the same, and the unfinished entry (t + 1) / 2^shift is added on top if it has any token
//     kAlways       only entries in front of the token's own one compete; the own one is always added on top
//   NemoChonk {0, kByScore}, k = 2048, or {0, kAlways}, k = 2047.  Qwen4 {2, kUnfinished}, k = 512.  Hy4.1-Flash {2, kAlways}, k = 511.
//
// USE (all pointers are device memory):
//     State st = make_state(memory of state_bytes(M, max_entries), M, max_entries);  reset_state(st, stream);                       // once
//     prepare<F, H>(q, w, prepared, M, stream, pdl);                             // q FP32 [M][H][128], rounded to FP16 here; w FP32 [M][H]
//     launch<F, H, M>(keys, prepared, pos, rule, k, relu, default_config(card, H, M, max_entries), st, out, stride, stream);
//   out [M][stride]: min(k, visible) entries, then the forced entry if there is one, then 0xFFFFFFFF. stride >= k + 1. With Config::fixed_order (the default)
//   the order of the entries depends on the scores and on Config only, never on timing: whoever adds up in list order gets the same bits in every run.
//   Keys::norm is an upper bound for the 2-norm of any visible key, scale included. Keys that have passed an RMS norm with weights w stay below
//   1.07 * sqrt(128) * max|w|, whatever the text is (the 7% are the rounding to E4M3), so it is a constant of the layer: norm_bound(). A bound that is too
//   large costs time, one that is too small makes the result wrong.
//   One State serves any number of layers one after the other. Everything that changes per step is read from device memory: a captured graph can advance.
//
// KEYS. FP16 (256 bytes per entry), FP8 (128 bytes and a scale; on real keys of NemoChonk 10 to 20 of 2048 picks differ from FP16), or SPLIT (integers of 14 bits,
//   256 bytes and a scale, at least as fine as FP16; the scan reads only half of the bytes). recommended_keys() says from which size on SPLIT is faster than FP16.
// HOW. scan_kernel scores all keys on the tensor cores, writes one FP32 score per entry and token, and counts the scores in a histogram, first in shared memory.
//   Scores are relative to the largest possible one, sum of |w| |q| |v| (2-norms), so one constant bounds all their errors. select_kernel finds the bin with the
//   k-th score and takes what is certainly above it. The entries go to its blocks in pieces of 128, by ticket. Every block evaluates its own entries around the cut
//   again with FP32 pairs, which carry about 44 bits. The last block to arrive ranks them, in FP64 if even the pairs cannot tell two of them apart. If very many
//   entries lie around the cut, all blocks count a second time in finer steps; if that does not help, all blocks evaluate them in FP64.
//   Scores that are certainly zero (no head is positive) are counted by index, because the index decides among them.
//   SPLIT: the scan knows for every entry how far its score can be off, and counts lower and upper bounds. The selection evaluates all entries that could lie on
//   either side of the cut from the complete keys, with exact integers on the tensor cores, and goes on as above. There is no limit for their number.
// PDL. Both kernels wait, then trigger, then read.
// REGISTERS. select_kernel needs all 64 in several forms. After a change compile all of them: FP16 and FP8 with 4, 16 and 32 heads, SPLIT with 4.
#include "sm120_common.cuh"

namespace strata::cuda::sm120_v3::search {

using u32 = std::uint32_t;
using u64 = unsigned long long;
// SPLIT: integers of 14 bits, v = 64 * high + low, with the bytes of all high parts in one array and those of all low parts in another one. The scan reads
// only the high parts; the selection reads both for the entries whose place is not certain yet, and the result is exact for the 14-bit keys. The lowest byte c
// of a scale says how much the low parts hold: their 2-norm is at most 1.5 c. 4 heads only, through sparse_step_sm120.cuh.
enum class KeyFormat : unsigned char { FP16, FP8, SPLIT };
enum class Own : unsigned char { kByScore, kUnfinished, kAlways };

struct Rule {
    int shift;
    Own own;
};
struct Keys {
    const void* keys;    // [max_entries][128], 16-byte aligned
    const float* scale;  // FP8: one factor > 0 per entry, or nullptr. SPLIT: one per entry, 16-byte aligned, room for a multiple of 4 entries
    float norm;          // see above
    const void* low = nullptr;  // SPLIT: [max_entries][128], the low parts
};
// Cache rows that belong to the entries, if the caller reads them next: the selection then fetches the rows of all entries that are certainly in into the L2
// cache while the last ones are still being decided. Row r of plane p of array i starts at base[i] + (p * cap + r) * bytes; an entry has 2^shift rows.
struct Rows {
    const void* base[2] = {nullptr, nullptr};
    const float* scale[2] = {nullptr, nullptr};
    std::size_t cap = 0;
    int planes = 0, bytes = 0;
    int most = 2048;   // requests per block, see fetch_rows()
    u32 inverse = 0u;  // set by make_args(): 2^32 / 128-byte lines of an entry, rounded up
};
struct Config {
    int scan_ctas = 170;    // blocks of the scan
    int scan_warps = 16;
    int select_ctas = 170;  // blocks of the selection per token
    bool pdl = true;        // scan may start while the kernel in front of it is still running
    bool fixed_order = true;
    int rank_most = 12;  // more entries near the cut than this go through a histogram first, the others are ranked in pairs at once; tuned on both cards
};

constexpr int kDim = 128, kNone = -1;
constexpr int kMaxK = 2048;
// Histogram of one token, in words: up to 256 bins for negative scores (16 per octave), up to 1024 for positive ones (64 per octave), 1 for everything around
// zero, 512 for exact zeros by index.
constexpr int kBins = 2048, kNeg = 0, kPos = 256, kTiny = 1280, kZero = 1536, kZeroBins = 512;
// Largest error of a score of the scan, relative to the largest possible score. The tensor cores cut low bits off instead of rounding: if every one of the
// 128 additions of a head lost a whole last bit, that would be 128 * 2^-23 = 2^-16 of the sum of the |products|. This is twice that. Task 18 used 2^-18; data
// made for it (one large and 127 small products of one sign) came close to that. Entries within this distance of the cut are evaluated exactly anyway.
constexpr float kErr = 1.0f / (1 << 15);
// The same for sums of exact integers, where only a handful of operations round.
template <KeyFormat F> constexpr float kErrOf = F == KeyFormat::SPLIT ? 1.0f / (1 << 19) : kErr;
constexpr int kLowest = 13;                       // scores below 2^-13 of the largest possible one count as "around zero"; has to be more than 2 * kErr
static_assert(1.0f / (1 << kLowest) > 2.0f * kErr, "a score outside the bin around zero must be certain not to be zero");
constexpr int kFine = 1024;                       // bins of the second split
constexpr u32 kLight = 512;                       // entries around the cut that the last block can order alone
constexpr int kMaxBlocks = 512;                   // of the selection per token
constexpr int kSlot = 8;                          // 16-byte words per block: a number, then the first 7 entries around the cut with their scores
constexpr int kBatch = 1024;                      // scores per block and pass of the selection
constexpr int kPiece = 128;                       // consecutive entries of one warp: the pieces go to the blocks in turn, so that short texts keep many blocks busy
constexpr int kStateTokens = 8;                   // what has to stay zero between calls is laid out for this many tokens, whatever M is
constexpr int kSelectThreads = 256;               // constant loop strides: with blockDim.x nvcc divides to get trip counts, and that is an F2I
constexpr u64 kEdgeOne = 1ull << 25, kDoneOne = 1ull << 50;  // one word counts entries taken, entries at the cut and blocks that are done

// What prepare() writes per token. Tensor-core rows: with 4 heads, part p of head h is row h + 4 (p / 2) + 8 (p % 2); otherwise tile p holds part p of 16 heads.
template <KeyFormat F, int H>
struct Query {
    static constexpr int PARTS = F == KeyFormat::FP16 ? 1 : F == KeyFormat::SPLIT ? 2 : H == 4 ? 4 : 3;
    static constexpr int TILES = H == 4 ? 1 : PARTS * (H / 16);
    static constexpr int K = F == KeyFormat::FP16 ? 16 : 32, STEPS = kDim / K;
    static constexpr int PIECE = F == KeyFormat::FP16 ? 8 : 16;  // values in 16 bytes
    uint4 a[TILES][STEPS][32];
    __half q[H][kDim];  // SPLIT: integers 256 * x + y, per head first the 128 bytes x, then the 128 bytes y
    float w[32];      // weight * unit of the parts, for the scan
    float exact[32];  // the weight itself; SPLIT: weight * unit of the integers
    float size;  // sum of |w| |q|, 2-norms
    float rest;  // the same of q - its parts
    float head;  // largest |q| of a head
    float pad;
};

struct State {
    u32* hist;        // [M][kBins]; SPLIT: of the lower bounds of the scores
    u32* hist2;       // [M][kBins], SPLIT: of the upper bounds
    u32* ctl;         // [M][16]: [0..1] the 64-bit counter, [2] claimed, [3] done, [4] scores above the range that is split, [5] tickets
    u32* fine;        // [M][kFine]
    u32* ready;       // [M][kMaxBlocks]: 1 + certain entries of the block with this ticket, 0: not known yet
    uint4* slot;      // [M][kMaxBlocks][kSlot]
    float* score;     // [M][max_entries], negative zero: certainly zero. SPLIT: the lowest bit is 1 for a score of the scan and 0 after the second look
    u64* edge_key;    // [M][max_entries]
    u32* edge_index;  // [M][max_entries]
    int max_entries;  // a multiple of kBatch
    int queries;
};
inline int rounded_entries(int max_entries) { return (max_entries + kBatch - 1) / kBatch * kBatch; }
// The first reset_bytes() bytes of the memory have to be zero before every call, and every call leaves them so. Their layout does not depend on M or max_entries,
// and nothing else in the memory outlives a call: States for different M (up to 8) or max_entries may share one memory, if their calls run one after the other.
inline std::size_t reset_bytes(int M) { return static_cast<std::size_t>(M > kStateTokens ? M : kStateTokens) * (2 * kBins + 16 + kFine + kMaxBlocks) * sizeof(u32); }
inline std::size_t state_bytes(int M, int max_entries) { return reset_bytes(M) + static_cast<std::size_t>(M) * (kMaxBlocks * kSlot * sizeof(uint4) + static_cast<std::size_t>(rounded_entries(max_entries)) * 16); }
inline State make_state(void* memory, int M, int max_entries) {
    State s;
    const std::size_t e = static_cast<std::size_t>(rounded_entries(max_entries)) * M;
    const std::size_t t = M > kStateTokens ? M : kStateTokens;
    s.hist = static_cast<u32*>(memory);
    s.hist2 = s.hist + t * kBins;
    s.ctl = s.hist2 + t * kBins;
    s.fine = s.ctl + t * 16;
    s.ready = s.fine + t * kFine;
    s.slot = reinterpret_cast<uint4*>(s.ready + t * kMaxBlocks);
    s.score = reinterpret_cast<float*>(s.slot + static_cast<std::size_t>(M) * kMaxBlocks * kSlot);
    s.edge_key = reinterpret_cast<u64*>(s.score + e);
    s.edge_index = reinterpret_cast<u32*>(s.edge_key + e);
    s.max_entries = rounded_entries(max_entries);
    s.queries = M;
    return s;
}
inline cudaError_t reset_state(const State& s, cudaStream_t stream) { return cudaMemsetAsync(s.hist, 0, reset_bytes(s.queries), stream); }

namespace detail {

struct Args {
    Keys keys;
    const void* prepared;
    const std::int32_t* pos;
    State st;
    u32* out;
    int stride, k, shift, zero_shift;
    Own own;
    bool relu;
    Rows rows;
    bool fixed_order;
    int rank_most = 12;
};

// ============================================================================
// Device helpers
// ============================================================================
__device__ __forceinline__ void mma_fp8(float (&c)[4], uint4 a, u32 b0, u32 b1, u32 e) {  // e: E8M0 scale of row g in lane 0 of a quad, of row g + 8 in lane 1
    asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "r"(e), "r"(127u));
}
__device__ __forceinline__ void mma_fp16(float (&c)[4], uint4 a, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_int8(int (&c)[4], uint4 a, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ __forceinline__ int dot4(u32 a, u32 b) {  // of four signed bytes
    int r;
    asm("dp4a.s32.s32 %0, %1, %2, 0;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
__device__ __forceinline__ u32 bytes4(int a, int b, int c, int d) { return (a & 255) | (b & 255) << 8 | (c & 255) << 16 | static_cast<u32>(d) << 24; }
__device__ __forceinline__ float bits_float(u32 b) { return __uint_as_float(b); }
__device__ __forceinline__ float mark_first(float x) { return bits_float(__float_as_uint(x) | 1u); }
__device__ __forceinline__ float mark_final(float x) { return bits_float(__float_as_uint(x) & ~1u); }
__device__ __forceinline__ uint4 load_volatile(const void* p) {  // for loops that wait for other blocks: ld.volatile, not only asm volatile
    uint4 v;
    asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}
// Four scores of the second look, starting at entry `at` of n: waits until the block that computes them has written them.
__device__ __forceinline__ float4 load_final(const float* score, int at, int n) {
    while (true) {
        const uint4 v = load_volatile(score + at);
        const u32 open = (at < n ? v.x : 0u) | (at + 1 < n ? v.y : 0u) | (at + 2 < n ? v.z : 0u) | (at + 3 < n ? v.w : 0u);
        if ((open & 1u) == 0u) return make_float4(bits_float(v.x), bits_float(v.y), bits_float(v.z), bits_float(v.w));
    }
}
// SPLIT: how far the score of the high parts can be off, over the scale of the unit: 1.5 c * scale * (sum of |w| |q|).
__device__ __forceinline__ float low_part(float scale) { return static_cast<float>(__float_as_uint(scale) & 255u) * scale; }
__device__ __forceinline__ float round_fp8(float r) {
    const float s = fmaxf(fabsf(r) * 1048576.0f, 24576.0f);
    return (r + s) - s;
}
__device__ __forceinline__ u32 to_fp8x4(const float* v) {
    unsigned short lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(v[1]), "f"(v[0]));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(v[3]), "f"(v[2]));
    return static_cast<u32>(lo) | static_cast<u32>(hi) << 16;
}
__device__ __forceinline__ u32 fp8x2_to_fp16x2(u32 low_half) {
    u32 r;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(static_cast<unsigned short>(low_half)));
    return r;
}
__device__ __forceinline__ float half_bits(u32 low_half) { return __half2float(__ushort_as_half(static_cast<unsigned short>(low_half))); }

// First value of tensor-core step s in quad lane t: a lane holds the 16-byte pieces t, t + 4, ... of a key, so a load of a warp covers whole sectors.
template <KeyFormat F>
__device__ __forceinline__ int value_at(int s, int t) {
    using Q = Query<F, 4>;
    constexpr int kPer = 4 * Q::PIECE / Q::K;
    return Q::PIECE * (t + 4 * (s / kPer)) + Q::K / 4 * (s % kPer);
}
// The power of two just above x > 0, as a factor that maps [0, x] into [0, 1).
__device__ __forceinline__ float shrink(float x) { return bits_float((253u - min(max(__float_as_uint(x) >> 23, 2u), 250u)) << 23); }

// Visible entries of the token at position t, and its forced entry or kNone.
__device__ __forceinline__ int visible(const Args& a, int t) { return a.own == Own::kAlways ? t >> a.shift : (t + 1) >> a.shift; }
__device__ __forceinline__ int forced(const Args& a, int t) {
    const bool some = a.own == Own::kAlways || (a.own == Own::kUnfinished && ((t + 1) & ((1 << a.shift) - 1)) != 0);
    return some ? t >> a.shift : kNone;
}

// Histogram word of a score x in (-1, 1), monotone within each of the three groups.
__device__ __forceinline__ int bin_of(float x) {
    const int b = __float_as_int(fabsf(x));
    if (b < ((127 - kLowest) << 23)) return kTiny;
    if (x > 0.0f) return kPos + min((b >> 17) - ((127 - kLowest) << 6), 1023);
    return kNeg + 255 - min((b >> 19) - ((127 - kLowest) << 4), 255);
}

// ============================================================================
// Queries
// ============================================================================
// Grid: x = token. Block: one warp per 4 heads.
template <KeyFormat F, int H>
__global__ __maxnreg__(64) void prepare_kernel(const float* q, const float* w, Query<F, H>* out) {
    using Q = Query<F, H>;
    __shared__ float size[H], rest[H], weight[H];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, m = blockIdx.x;
    pdl_wait_fence_trigger();
    Q& o = out[m];
    // Lane: head 4 * warp + (lane >> 3), values 16 * (lane & 7) .. + 15.
    const int h = 4 * warp + (lane >> 3), first = 16 * (lane & 7);
    float4 x[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = reinterpret_cast<const float4*>(q + (static_cast<std::size_t>(m) * H + h) * kDim + first)[i];
    const float wh = w[m * H + h];
    float v[16], mx = 0.0f, sum = 0.0f;  // sum of squares
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float4 y = x[i >> 2];
        const __half z = __float2half((i & 3) == 0 ? y.x : (i & 3) == 1 ? y.y : (i & 3) == 2 ? y.z : y.w);
        o.q[h][first + i] = z;
        v[i] = __half2float(z);
        mx = fmaxf(mx, fabsf(v[i]));
        sum = fmaf(v[i], v[i], sum);
    }
#pragma unroll
    for (int d = 1; d < 8; d <<= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, d));
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, d);
    }
    // FP8 parts of q * 2^-n, the largest value in [232, 464); every head has its own n, which goes into the weight.
    float unit = 1.0f, left = 0.0f;
    if constexpr (F == KeyFormat::FP8) {
        const u32 field = max((__float_as_uint(mx) + 0x00180000u) >> 23, 40u) - 8u;
        unit = bits_float(field << 23);
        const float inv = bits_float((254u - field) << 23);
#pragma unroll
        for (int i = 0; i < 16; ++i) v[i] *= inv;
#pragma unroll
        for (int p = 0; p < Q::PARTS; ++p) {
            float f[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                f[i] = round_fp8(v[i]);
                v[i] = (v[i] - f[i]) * 16.0f;
            }
            const int row = H == 4 ? h + 4 * (p >> 1) + 8 * (p & 1) : h & 15, tile = H == 4 ? 0 : (h >> 4) * Q::PARTS + p;
            // Piece lane & 7 of a row: steps 2 (piece / 4) and + 1 of quad lane piece % 4, 8 values each, words 0 and 1 of row g in x, z, of row g + 8 in y, w.
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                u32* a = reinterpret_cast<u32*>(&o.a[tile][2 * ((lane & 7) >> 2) + i][4 * (row & 7) + (lane & 3)]) + (row >> 3);
                a[0] = to_fp8x4(f + 8 * i);
                a[2] = to_fp8x4(f + 8 * i + 4);
            }
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) left = fmaf(v[i], v[i], left);
#pragma unroll
        for (int d = 1; d < 8; d <<= 1) left += __shfl_xor_sync(0xFFFFFFFFu, left, d);
        left = sqrtf(left) * (unit * (Q::PARTS == 4 ? 0x1p-16f : 0x1p-12f));
    } else {
        const int row = h & 15, tile = h >> 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {  // steps of 4 values per quad lane: two per 16-byte piece of 8 values, and this lane holds two pieces
            const int piece = 2 * (lane & 7) + (i >> 1);
            u32* a = reinterpret_cast<u32*>(&o.a[tile][2 * (piece >> 2) + (i & 1)][4 * (row & 7) + (piece & 3)]) + (row >> 3);
            const __half2 y0 = __floats2half2_rn(v[4 * i], v[4 * i + 1]), y1 = __floats2half2_rn(v[4 * i + 2], v[4 * i + 3]);
            a[0] = *reinterpret_cast<const u32*>(&y0);
            a[2] = *reinterpret_cast<const u32*>(&y1);
        }
    }
    if ((lane & 7) == 0) {
        size[h] = sqrtf(sum);
        rest[h] = left;
        weight[h] = wh;
        o.w[h] = wh * unit;
        o.exact[h] = wh;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float a = 0.0f, b = 0.0f, c = 0.0f;
        for (int i = 0; i < H; ++i) {
            a += fabsf(weight[i]) * size[i];
            b += fabsf(weight[i]) * rest[i];
            c = fmaxf(c, size[i]);
        }
        o.size = a * 1.0001f;
        o.rest = b * 1.0001f;
        o.head = c * 1.0001f;
        o.pad = 0.0f;
    }
}

// ============================================================================
// Scan
// ============================================================================
template <KeyFormat F, int H, int M>
struct ScanShared {
    using Q = Query<F, H>;
    uint4 a[M][Q::TILES][Q::STEPS][32];
    float w[M][32];
    float inv[M], head[M];  // factor to scores in (-1, 1), error of one head without key scales. SPLIT: head = factor for low_part()
    int visible[M];
    static constexpr int HISTS = F == KeyFormat::SPLIT ? 2 : 1;
    alignas(16) unsigned short hist[HISTS * M][kBins];  // a block sees less than 2^16 entries
};
// Keys per warp and step: 16 FP8 keys fill 16 registers, like 8 FP16 keys.
template <KeyFormat F, int H, int M>
constexpr int kHalves = F != KeyFormat::FP16 && H * M <= 16 ? 2 : 1;

// Takes the queries as prepare_kernel left them.
template <KeyFormat F, int H, int M>
struct FromMemory {
    static constexpr int kWarps = 0;  // warps that compute the queries before they load keys
    __device__ __forceinline__ void compute(const Args&, ScanShared<F, H, M>&, int, int, int) const {}
    __device__ __forceinline__ void finish(int, float*, float*) const {}
    __device__ __forceinline__ void load(const Args& a, ScanShared<F, H, M>& sm, float* size) const {
        using Q = Query<F, H>;
        const Q* q = static_cast<const Q*>(a.prepared);
        const int tid = threadIdx.x;
#pragma unroll 1
        for (int m = 0; m < M; ++m) {
#pragma unroll 1
            for (int i = tid; i < Q::TILES * Q::STEPS * 32; i += blockDim.x) sm.a[m][0][0][i] = __ldcg(&q[m].a[0][0][0] + i);
            if (tid < 32) sm.w[m][tid] = __ldcg(&q[m].w[tid]);
            if (tid == m) {
                *size = __ldcg(&q[m].size);
                sm.head[m] = __ldcg(&q[m].head);
            }
        }
    }
};

// One block of the scan. Thread m < M gets the 2-norm sum of query m from source.load(). old_only: only entries that were complete before this step, because
// other blocks of the same launch write and score the new ones.
template <KeyFormat F, int H, int M, class Source>
__device__ __forceinline__ void scan_block(const Args& a, ScanShared<F, H, M>& sm, const Source& source, int pos, int block, int blocks, bool old_only) {
    using Q = Query<F, H>;
    constexpr int HALVES = kHalves<F, H, M>, TILE = 8 * HALVES, PIECES = Q::STEPS / 2;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, t = lane & 3, g = lane >> 2, warps = blockDim.x >> 5;
    const int entries = min(old_only ? pos >> a.shift : visible(a, pos + M - 1), a.st.max_entries), tiles = (entries + TILE - 1) / TILE, step = blocks * warps;
#pragma unroll 1
    for (int i = tid; i < sm.HISTS * M * kBins / 8; i += blockDim.x) reinterpret_cast<uint4*>(sm.hist)[i] = make_uint4(0u, 0u, 0u, 0u);
    if (warp < Source::kWarps) source.compute(a, sm, warp, lane, pos);

    // The first keys are on their way while the queries are being prepared. Loads past the end read entry 0; nobody looks at the result.
    uint4 raw[HALVES][PIECES];
    float scale[HALVES];
    const int reported = H == 4 ? 2 * t + (lane >> 4) : 2 * t + (g & 1);  // after the shuffles a lane reports on this key of 8
    const auto load = [&](int tile) {
#pragma unroll
        for (int b = 0; b < HALVES; ++b) {
            const int i = tile * TILE + 8 * b + g, e = tile * TILE + 8 * b + reported;
            const uint4* src = static_cast<const uint4*>(a.keys.keys) + static_cast<std::size_t>(i < entries ? i : 0) * (4 * PIECES) + t;
#pragma unroll
            for (int n = 0; n < PIECES; ++n) raw[b][n] = __ldcg(src + 4 * n);
            scale[b] = F != KeyFormat::FP16 && a.keys.scale != nullptr ? __ldcg(a.keys.scale + (e < entries ? e : 0)) : 1.0f;
        }
    };
    int tile = warp * blocks + block;
    if (tile < tiles) load(tile);
    float size = 0.0f;
    source.load(a, sm, &size);
    if (Source::kWarps > 0) __syncthreads();
    if (tid < M) {
        if (Source::kWarps > 0) source.finish(tid, &size, &sm.head[tid]);
        sm.inv[tid] = shrink(fmaxf(size * a.keys.norm, 1e-30f));
        if (F == KeyFormat::SPLIT) sm.head[tid] = size * sm.inv[tid] * 1.501f;
        else sm.head[tid] *= a.keys.norm * (4.0f * kErr);
        sm.visible[tid] = old_only ? entries : min(visible(a, pos + tid), entries);
    }
    __syncthreads();
#pragma unroll 1
    for (; tile < tiles;) {
#pragma unroll
        for (int b = 0; b < HALVES; ++b) {
            const int entry = tile * TILE + 8 * b + reported;
#pragma unroll 1
            for (int m = 0; m < M; ++m) {
                float y = 0.0f, top = -INFINITY;  // the score without scale and factor, the largest product of a head
                if constexpr (H == 4) {
                    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    const u32 e = 127u - 4u * (2u * (lane >> 4) + (t & 1));  // rows g and g + 8 hold parts 2 (g / 4) and + 1
                    int d[4] = {0, 0, 0, 0};
#pragma unroll
                    for (int n = 0; n < PIECES; ++n) {
                        const uint4 k = raw[b][n];
                        const uint4 a0 = sm.a[m][0][2 * n][lane], a1 = sm.a[m][0][2 * n + 1][lane];
                        if constexpr (F == KeyFormat::SPLIT) {
                            mma_int8(d, a0, k.x, k.y);
                            mma_int8(d, a1, k.z, k.w);
                        } else if constexpr (F == KeyFormat::FP8) {
                            mma_fp8(c, a0, k.x, k.y, e);
                            mma_fp8(c, a1, k.z, k.w, e);
                        } else {
                            mma_fp16(c, a0, k.x, k.y);
                            mma_fp16(c, a1, k.z, k.w);
                        }
                    }
                    if constexpr (F == KeyFormat::SPLIT) {  // rows h and h + 8 hold the two bytes of the query; the key counts 64 fold
                        c[0] = static_cast<float>(d[0]) * 16384.0f, c[1] = static_cast<float>(d[1]) * 16384.0f;
                        c[2] = static_cast<float>(d[2]) * 64.0f, c[3] = static_cast<float>(d[3]) * 64.0f;
                    }
                    const float v0 = c[0] + c[2], v1 = c[1] + c[3];
                    const bool second = (lane & 16) != 0;
                    top = (second ? v1 : v0) + __shfl_xor_sync(0xFFFFFFFFu, second ? v0 : v1, 16);
                    y = sm.w[m][g & 3] * (a.relu ? fmaxf(top, 0.0f) : top);
                    y += __shfl_xor_sync(0xFFFFFFFFu, y, 4);
                    y += __shfl_xor_sync(0xFFFFFFFFu, y, 8);
                } else {
                    float y0 = 0.0f, y1 = 0.0f, top0 = -INFINITY, top1 = -INFINITY;
#pragma unroll
                    for (int j = 0; j < H / 16; ++j) {
                        float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                        for (int n = 0; n < PIECES; ++n) {
                            const uint4 k = raw[b][n];
#pragma unroll
                            for (int p = 0; p < Q::PARTS; ++p) {
                                const uint4 a0 = sm.a[m][j * Q::PARTS + p][2 * n][lane], a1 = sm.a[m][j * Q::PARTS + p][2 * n + 1][lane];
                                if constexpr (F == KeyFormat::FP8) {
                                    mma_fp8(c, a0, k.x, k.y, 127u - 4u * p);
                                    mma_fp8(c, a1, k.z, k.w, 127u - 4u * p);
                                } else {
                                    mma_fp16(c, a0, k.x, k.y);
                                    mma_fp16(c, a1, k.z, k.w);
                                }
                            }
                        }
                        const float w0 = sm.w[m][16 * j + g], w1 = sm.w[m][16 * j + g + 8], floor = a.relu ? 0.0f : -INFINITY;
                        y0 += w0 * fmaxf(c[0], floor) + w1 * fmaxf(c[2], floor);
                        y1 += w0 * fmaxf(c[1], floor) + w1 * fmaxf(c[3], floor);
                        top0 = fmaxf(top0, fmaxf(c[0], c[2]));
                        top1 = fmaxf(top1, fmaxf(c[1], c[3]));
                    }
                    const bool odd = (g & 1) != 0;
                    y = (odd ? y1 : y0) + __shfl_xor_sync(0xFFFFFFFFu, odd ? y0 : y1, 4);
                    y += __shfl_xor_sync(0xFFFFFFFFu, y, 8);
                    y += __shfl_xor_sync(0xFFFFFFFFu, y, 16);
                    top = fmaxf(odd ? top1 : top0, __shfl_xor_sync(0xFFFFFFFFu, odd ? top0 : top1, 4));
                }
                // Certainly zero: with relu, if no head can be positive; always, if the key is all zeros. Only looked at where the sum came out as zero.
                bool zero = false;
                if (F != KeyFormat::SPLIT && __ballot_sync(0xFFFFFFFFu, y == 0.0f) != 0u) {
                    if constexpr (H == 4) {
                        top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, 4));
                        top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, 8));
                    } else {
                        top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, 8));
                        top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, 16));
                    }
                    u32 any = 0u;
#pragma unroll
                    for (int n = 0; n < PIECES; ++n) any |= raw[b][n].x | raw[b][n].y | raw[b][n].z | raw[b][n].w;
                    any = F == KeyFormat::FP8 ? any & 0x7F7F7F7Fu : any & 0x7FFF7FFFu;
                    any |= __shfl_xor_sync(0xFFFFFFFFu, any, 1);
                    any |= __shfl_xor_sync(0xFFFFFFFFu, any, 2);
                    any = __shfl_sync(0xFFFFFFFFu, any, 4 * reported);
                    // top is in units of (query unit) * (key code); a head's unit is at most 2^-7.5 of its largest value, and a code is at most 448
                    zero = y == 0.0f && (any == 0u || (a.relu && top <= (F == KeyFormat::FP8 ? -kErr * 448.0f * 464.0f * kDim : -sm.head[m])));
                }
                const bool mine = (H == 4 ? (g & 3) == 0 : g < 2) && entry < sm.visible[m];
                if (mine) {
                    const float x = y * scale[b] * sm.inv[m] + 0.0f;
                    __stcg(a.st.score + static_cast<std::size_t>(m) * a.st.max_entries + entry, F == KeyFormat::SPLIT ? mark_first(x) : zero ? -0.0f : x);
                    if constexpr (F == KeyFormat::SPLIT) {
                        const float e = low_part(scale[b]) * sm.head[m] + kErrOf<F>;
                        const int low = bin_of(x - e), high = bin_of(x + e);
                        atomicAdd(reinterpret_cast<u32*>(sm.hist[m]) + (low >> 1), 1u << (16 * (low & 1)));
                        atomicAdd(reinterpret_cast<u32*>(sm.hist[M + m]) + (high >> 1), 1u << (16 * (high & 1)));
                    } else {
                        const int bin = zero ? kZero + (entry >> a.zero_shift) : bin_of(x);
                        atomicAdd(reinterpret_cast<u32*>(sm.hist[m]) + (bin >> 1), 1u << (16 * (bin & 1)));
                    }
                }
            }
        }
        tile += step;
        if (tile < tiles) load(tile);
    }
    __syncthreads();
    // 32 bins per warp and access: the L2 cache adds a whole line at once
#pragma unroll 1
    for (int i = warp; i < sm.HISTS * M * kBins / 32; i += warps) {
        const u32 n = (&sm.hist[0][0])[32 * i + lane];
        u32* to = i < M * kBins / 32 ? a.st.hist + 32 * i : a.st.hist2 + (32 * i - M * kBins);
        if (__ballot_sync(0xFFFFFFFFu, n != 0u) != 0u && n != 0u) atomicAdd(to + lane, n);
    }
}

template <KeyFormat F, int H, int M>
__global__ __maxnreg__(64) void scan_kernel(Args a) {
    extern __shared__ __align__(16) char search_scan_smem[];
    pdl_wait();
    if (threadIdx.x == blockDim.x - 1) {  // no loads under way that the fence would wait for
        __threadfence();
        pdl_trigger();
    }
    scan_block<F, H, M>(a, *reinterpret_cast<ScanShared<F, H, M>*>(search_scan_smem), FromMemory<F, H, M>{}, *a.pos, blockIdx.x, gridDim.x, false);
}

// ============================================================================
// Selection
// ============================================================================
template <int H>
struct SelectShared {
    __half q[H][kDim];
    union {
        __half v[8][kDim];  // the key that a warp is evaluating
        uint4 qa[4][32];    // SPLIT: the query as operands of the tensor cores
    };
    float w[H];
    u64 key[kBatch];
    union {
        uint2 pair[kLight];  // entries of this block around the cut: index, FP32 score
        u32 bins[kFine];
    };
    uint4 close[kLight + 8];  // index, score as FP32 pair, 1 if the pair is not certain
    u32 taken[kMaxK], edge[kBatch], digits[256];
    u32 total[8];
    u64 totals;
    float lo, hi;       // scores above hi are certainly in, scores below lo certainly out
    int zero_in, zero_out;  // the same for exact zeros, as numbers of index bins
    u32 own, near, above, below, taken_n, edge_n, claim, unclear, ticket, before, count[2][8];
    // Values that only the end of the kernel needs again: not worth a register each in between
    float largest, margin;
    int want, place;
};

// Exact FP32 -> FP64 for zero and normal numbers, with integer instructions.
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
__device__ __forceinline__ double shuffle_add(double x, int o) {
    const int lo = __shfl_xor_sync(0xFFFFFFFFu, __double2loint(x), o), hi = __shfl_xor_sync(0xFFFFFFFFu, __double2hiint(x), o);
    return x + __hiloint2double(hi, lo);
}

// Byte `digit` (0 = most significant) of the 96-bit rank (key, ~index): larger is better, and all ranks are different.
__device__ __forceinline__ u32 rank_digit(u64 key, u32 index, int digit) {
    return digit < 8 ? static_cast<u32>(key >> (56 - 8 * digit)) & 255u : (~index >> (24 - 8 * (digit - 8))) & 255u;
}
// Picks the best `need` of n entries and appends them to out, for any n: a radix selection from the top digit down. One block.
template <typename Shared>
__device__ __forceinline__ void select_many(Shared& sm, const u64* keys, const u32* index, int n, u32 need, u32* out) {
    u64 cut_key = 0ull;  // the rank of the worst entry that is still taken
    u32 cut_index = 0u, left = need;
    for (int digit = 0; digit < 12; ++digit) {
        for (int i = threadIdx.x; i < 256; i += kSelectThreads) sm.digits[i] = 0u;
        __syncthreads();
        for (int i = threadIdx.x; i < n; i += kSelectThreads) {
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
    for (int i = threadIdx.x; i < n; i += kSelectThreads) {
        const u64 key = __ldcg(keys + i);
        const u32 idx = __ldcg(index + i);
        if (key > cut_key || (key == cut_key && ~idx >= cut_index)) out[atomicAdd(&sm.taken_n, 1u)] = idx;
    }
}

// Range of scores of a histogram word.
__device__ __forceinline__ float2 range_of(int bin) {
    if (bin >= kPos) {
        const u32 j = bin - kPos + ((127 - kLowest) << 6);
        return make_float2(bits_float(j << 17), bin - kPos == 1023 ? INFINITY : bits_float((j + 1u) << 17));
    }
    const u32 j = 255 - bin + ((127 - kLowest) << 4);
    return make_float2(bin == 0 ? -INFINITY : -bits_float((j + 1u) << 19), -bits_float(j << 19));
}

// Finds the bin of the k-th best score and what follows from it, from the histogram words that the threads have loaded: h[2] = words 8 tid .. + 7.
template <int H>
__device__ __forceinline__ void find_cut(SelectShared<H>& sm, const uint4 (&h)[2], u32 k, bool all, float margin) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const u32 v[8] = {h[0].x, h[0].y, h[0].z, h[0].w, h[1].x, h[1].y, h[1].z, h[1].w};
    u32 own = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) own += v[i];
    u32 from = own;  // this lane and the ones above it
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const u32 y = __shfl_down_sync(0xFFFFFFFFu, from, o);
        if (lane + o < 32) from += y;
    }
    if (lane == 0) sm.total[warp] = from;
    if (tid == 0) {
        sm.lo = sm.hi = -INFINITY;  // everything is in
        sm.zero_in = sm.zero_out = kZeroBins;
        sm.near = 0u;
    }
    __syncthreads();
    if (all) return;
    const u32 pos = sm.total[1] + sm.total[2] + sm.total[3] + sm.total[4], tiny = sm.total[5], zeros = sm.total[6] + sm.total[7];
    const bool in_pos = pos >= k, in_zero = !in_pos && pos + tiny + zeros >= k;
    if (in_zero) {
        const float edge = 1.0f / (1 << kLowest);
        if (tid == 0) {
            sm.lo = -edge - margin, sm.hi = edge + margin;
            sm.zero_in = sm.zero_out = 0;
        }
        __syncthreads();
        if (warp >= 6) {
            const u32 need = k - pos;  // of the zeros and what is around them. An unclear score may lie above or below zero.
            u32 before = sm.total[warp] - from + (warp == 7 ? sm.total[6] : 0u);
            int in = 0, out = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                out += before < need;
                before += v[i];
                in += before + tiny <= need;
            }
            atomicAdd(&sm.zero_in, in);
            atomicAdd(&sm.zero_out, out);
        }
    } else {
        u32 above = in_pos ? 0u : pos + tiny + zeros;
        const bool candidate = in_pos ? warp >= 1 && warp <= 4 : warp == 0;
        if (in_pos) {
            for (int w = 4; w > warp && w >= 1; --w) above += sm.total[w];
        } else if (tid == 0) {
            sm.zero_in = sm.zero_out = kZeroBins;
        }
        if (in_pos && tid == 0) sm.zero_in = sm.zero_out = 0;
        u32 run = above + from - own;
        if (candidate && run < k && run + own >= k) {  // exactly one lane
#pragma unroll
            for (int i = 7; i >= 0; --i) {
                if (run < k && run + v[i] >= k) {
                    const float2 r = range_of(8 * tid + i);
                    sm.lo = r.x - margin;
                    sm.hi = r.y + margin;
                }
                run += v[i];
            }
        }
    }
    __syncthreads();
    // How many entries can lie around the cut
    const float edge = 1.0f / (1 << kLowest);
    const int low = bin_of(sm.lo), high = bin_of(sm.hi);  // kTiny if the bound itself is around zero
    const int from_bin = low == kTiny ? kPos : low, to_bin = high == kTiny ? kPos - 1 : high;
    u32 near = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int bin = 8 * tid + i;
        const bool in = bin < kTiny ? bin >= from_bin && bin <= to_bin : bin == kTiny ? sm.lo < edge && sm.hi > -edge : bin >= kZero + sm.zero_in && bin < kZero + sm.zero_out;
        near += in ? v[i] : 0u;
    }
    if (near) atomicAdd(&sm.near, near);
    __syncthreads();
}

// The same after a second count in kFine equal steps from sm.lo to sm.hi: sm.bins, `above` entries lie over them. Sets sm.lo, sm.hi and sm.near.
template <int H>
__device__ __forceinline__ void find_fine_cut(SelectShared<H>& sm, u32 above) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const uint4 b = reinterpret_cast<const uint4*>(sm.bins)[tid];
    const u32 v[4] = {b.x, b.y, b.z, b.w}, own = (v[0] + v[1]) + (v[2] + v[3]);
    u32 from = own;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const u32 y = __shfl_down_sync(0xFFFFFFFFu, from, o);
        if (lane + o < 32) from += y;
    }
    if (lane == 0) sm.total[warp] = from;
    __syncthreads();
    const u32 want = static_cast<u32>(sm.want);
    u32 run = above + from - own;
#pragma unroll 1
    for (int w = 7; w > warp; --w) run += sm.total[w];
    if ((run < want || tid == kSelectThreads - 1) && (run + own >= want || tid == 0)) {  // one thread: the counts add up to at least want
        int i = 3;
#pragma unroll 1
        for (; i > 0 && run + v[i] < want; --i) run += v[i];
        i += 4 * tid;
        // round_to_int() takes a score to the nearest step; one step on either side covers that and its rounding.
        const float lo = sm.lo, up_to = sm.hi, margin = sm.margin, up = static_cast<float>(kFine - 1) / (up_to - lo);
        const float x = fmaxf(lo, lo + static_cast<float>(i - 1) / up - margin), y = fminf(up_to, lo + static_cast<float>(i + 1) / up + margin);
        const int first = max(round_to_int((x - lo) * up) - 1, 0), last = min(round_to_int((y - lo) * up) + 1, kFine - 1);
        u32 near = 0u;
#pragma unroll 1
        for (int j = first; j <= last; ++j) near += sm.bins[j];
        sm.lo = x, sm.hi = y, sm.near = near;
    }
    __syncthreads();
}

// Score of entry `entry` as an FP32 pair, over all lanes of a warp: 16 exact products per lane, added without losing the rounding errors. The result is off by
// less than 2^-35 of the largest possible score. Returns true if the sign of a head is unclear at that precision.
__device__ __forceinline__ void two_sum(float& hi, float& lo, float x) {
    const float s = hi + x, b = s - hi;
    lo += (hi - (s - b)) + (x - b);
    hi = s;
}
__device__ __forceinline__ void times(float& hi, float& lo, float f) {
    const float p = hi * f, e = __fmaf_rn(hi, f, -p);
    lo = __fmaf_rn(lo, f, e);
    hi = p;
}
// Sum of product(0) .. product(N - 1), each exact in FP32, as an FP32 pair. Long sums run as four independent chains, so that an addition need not wait for the
// one in front of it. The error stays below that of one chain: the chains are shorter, and joining them takes three more additions.
template <int N, typename Product>
__device__ __forceinline__ void add_products(const Product& product, float& hi, float& lo) {
    constexpr int kChains = N >= 32 ? 4 : 1;
    float h[kChains], l[kChains];
#pragma unroll
    for (int i = 0; i < kChains; ++i) h[i] = l[i] = 0.0f;
#pragma unroll 2
    for (int j = 0; j < N; j += kChains)
#pragma unroll
        for (int i = 0; i < kChains; ++i) two_sum(h[i], l[i], product(j + i));
    hi = h[0], lo = l[0];
#pragma unroll
    for (int i = 1; i < kChains; ++i) {
        two_sum(hi, lo, h[i]);
        lo += l[i];
    }
}
// between: work that can go on while the key is on its way.
template <KeyFormat F, int H, typename Between>
__device__ __forceinline__ void load_key(SelectShared<H>& sm, const Args& a, u32 entry, int lane, const Between& between) {
    // Copied into shared memory without a register: FP16 as it is, FP8 into the upper half of the place, from where it is widened.
    constexpr int kBytes = F == KeyFormat::FP16 ? 2 * kDim : kDim;
    char* v = reinterpret_cast<char*>(sm.v[threadIdx.x >> 5]);
    if (lane < kBytes / 16) {
        const u32 to = static_cast<u32>(__cvta_generic_to_shared(v + (2 * kDim - kBytes) + 16 * lane));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(to), "l"(static_cast<const char*>(a.keys.keys) + static_cast<std::size_t>(entry) * kBytes + 16 * lane) : "memory");
    }
    between();
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncwarp();
    if constexpr (F == KeyFormat::FP8) {
        const u32 b = reinterpret_cast<const u32*>(v + kDim)[lane];
        __syncwarp();
        reinterpret_cast<uint2*>(v)[lane] = make_uint2(fp8x2_to_fp16x2(b), fp8x2_to_fp16x2(b >> 16));
        __syncwarp();
    }
}
template <KeyFormat F, int H>
__device__ __forceinline__ float2 close_score(SelectShared<H>& sm, const Args& a, float scale, int lane, float tolerance, bool& unclear) {
    const __half* v = sm.v[threadIdx.x >> 5];
    constexpr int kSpread = 32 / H;  // lanes per head
    const int h = lane / kSpread, r = lane % kSpread;
    float hi = 0.0f, lo = 0.0f;
    add_products<kDim / kSpread>([&](int j) { return __half2float(sm.q[h][kSpread * j + r]) * __half2float(v[kSpread * j + r]); }, hi, lo);
#pragma unroll
    for (int o = 1; o < kSpread; o <<= 1) {
        const float h2 = __shfl_xor_sync(0xFFFFFFFFu, hi, o), l2 = __shfl_xor_sync(0xFFFFFFFFu, lo, o);
        two_sum(hi, lo, h2);
        lo += l2;
    }
    const float w = sm.w[h];
    if (a.relu) {
        unclear = __ballot_sync(0xFFFFFFFFu, fabsf((hi + lo) * w) <= tolerance && hi != 0.0f) != 0u;
        if (hi + lo < 0.0f) hi = lo = 0.0f;
    }
    times(hi, lo, w);
#pragma unroll
    for (int o = kSpread; o < 32; o <<= 1) {
        const float h2 = __shfl_xor_sync(0xFFFFFFFFu, hi, o), l2 = __shfl_xor_sync(0xFFFFFFFFu, lo, o);
        two_sum(hi, lo, h2);
        lo += l2;
    }
    if (F == KeyFormat::FP8 && a.keys.scale != nullptr) times(hi, lo, scale);
    const float sum = hi + lo;
    lo = lo - (sum - hi);
    return make_float2(sum, lo);
}
// SPLIT. Four values of a key per lane: high parts in x, low parts in y.
__device__ __forceinline__ uint2 load_split(const Args& a, u32 entry, int lane) {
    const std::size_t at = static_cast<std::size_t>(entry) * (kDim / 4) + lane;
    return make_uint2(__ldcg(static_cast<const u32*>(a.keys.keys) + at), __ldcg(static_cast<const u32*>(a.keys.low) + at));
}
// Dot product of head lane & 3 with a key, exactly 256 x + y. 4 heads.
template <int H>
__device__ __forceinline__ int2 split_products(const SelectShared<H>& sm, uint2 key, int lane) {
    static_assert(H == 4, "4 heads");
    int r[2];
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        int c[4];
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const u32 q = reinterpret_cast<const u32*>(sm.q[h])[32 * p + lane];
            c[h] = 64 * dot4(key.x, q) + dot4(key.y, q);
        }
        const bool odd = (lane & 1) != 0, upper = (lane & 2) != 0;
        const int c0 = (odd ? c[1] : c[0]) + __shfl_xor_sync(0xFFFFFFFFu, odd ? c[0] : c[1], 1), c1 = (odd ? c[3] : c[2]) + __shfl_xor_sync(0xFFFFFFFFu, odd ? c[2] : c[3], 1);
        int y = (upper ? c1 : c0) + __shfl_xor_sync(0xFFFFFFFFu, upper ? c0 : c1, 2);
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) y += __shfl_xor_sync(0xFFFFFFFFu, y, o);
        r[p] = y;
    }
    return make_int2(r[0], r[1]);
}
// The score of these products in FP64: this order of the operations defines it.
template <int H>
__device__ __forceinline__ double split_score(const SelectShared<H>& sm, const Args& a, int2 p, float scale, int lane) {
    double x = static_cast<double>(p.x) * 256.0 + static_cast<double>(p.y);
    if (a.relu && __double2hiint(x) < 0) x = 0.0;
    x *= static_cast<double>(sm.w[lane & 3]);
    x = shuffle_add(x, 1);
    x = shuffle_add(x, 2);
    return x * static_cast<double>(scale);
}
// (With 16 heads, two lanes share a head and compute two of its four sums each.)
// FP64 score of entry sm.edge[at], with the operations in the order that indexer_sm120.cuh documents. One warp. With 4 heads lane = 8 r + h uses the four
// sums c_r of a head in four lanes; otherwise lane = head, four sums each.
template <KeyFormat F, int H>
__device__ __forceinline__ void exact_score(SelectShared<H>& sm, const Args& a, int at, int lane) {
    const u32 entry = sm.edge[at];
    if constexpr (F == KeyFormat::SPLIT) {
        const uint2 key = load_split(a, entry, lane);
        const double y = split_score(sm, a, split_products(sm, key, lane), __ldcg(a.keys.scale + entry), lane);
        if (lane == 0) sm.key[at] = sortable(y);
        __syncwarp();
        return;
    }
    load_key<F, H>(sm, a, entry, lane, [] {});
    const __half* v = sm.v[threadIdx.x >> 5];
    const auto product = [&](int h, int j) { return __half2float(sm.q[h][j]) * __half2float(v[j]); };  // exact in FP32
    double x = 0.0;
    if constexpr (H == 4) {
        const int h = lane & 3, r = (lane >> 2) & 3;  // lanes 16 .. 31 repeat
        if (lane < 16) {
#pragma unroll 1
            for (int j = 0; j < 32; ++j) x += widen(product(h, 4 * j + r));
        }
        __syncwarp();
        x = shuffle_add(x, 4);
        x = shuffle_add(x, 8);
        if (a.relu && __double2hiint(x) < 0) x = 0.0;
        x *= static_cast<double>(sm.w[h]);
        x = shuffle_add(x, 1);
        x = shuffle_add(x, 2);
    } else {
        constexpr int kSums = H == 16 ? 2 : 4;
        double c[kSums] = {};
        const int h = lane & (H - 1), first = H == 16 ? 2 * (lane >> 4) : 0;
#pragma unroll 1
        for (int j = first; j < kDim; j += 4)
#pragma unroll
            for (int r = 0; r < kSums; ++r) c[r] += widen(product(h, j + r));
        if constexpr (H == 16) x = shuffle_add(c[0] + c[1], 16);
        else x = (c[0] + c[1]) + (c[2] + c[3]);
        if (a.relu && __double2hiint(x) < 0) x = 0.0;
        x *= static_cast<double>(sm.w[h]);
#pragma unroll
        for (int o = 1; o < H; o <<= 1) x = shuffle_add(x, o);
    }
    if (lane == 0) {
        if (F == KeyFormat::FP8 && a.keys.scale != nullptr) x *= static_cast<double>(__ldcg(a.keys.scale + entry));
        sm.key[at] = sortable(x);
    }
    __syncwarp();
}

// Ranks the `close` entries sm.close[sm.edge[..]] against each other: sm.key[i] = number of better ones. Higher pair first; of two that are both exactly zero the lower index.
// sm.unclear = 1 if two of them are closer than the pairs can tell. One block; ends without a barrier.
template <int H>
__device__ __forceinline__ void rank_close(SelectShared<H>& sm, int close, float tolerance) {
    // Dense copies in the place of the FP32 scores that nobody needs any more: one load per step instead of two dependent ones, and several of them under way
    constexpr int kDense = kLight / 2;
    static_assert(sizeof(sm.pair) >= kDense * sizeof(uint4), "room for the copies");
    uint4* dense = reinterpret_cast<uint4*>(sm.pair);
    const bool packed = close <= kDense;
    const int tid = threadIdx.x;
    if (packed && tid < close) dense[tid] = sm.close[sm.edge[tid]];
    __syncthreads();
#pragma unroll 1
    for (int i = tid; i < close; i += kSelectThreads) {
        const uint4 y = sm.close[sm.edge[i]];
        u32 rank = 0u;
        bool unclear = y.w != 0u;
#pragma unroll 4
        for (int j = 0; j < close; ++j) {
            const uint4 z = packed ? dense[j] : sm.close[sm.edge[j]];
            const float d = (bits_float(z.y) - bits_float(y.y)) + (bits_float(z.z) - bits_float(y.z));
            const bool same = (z.y << 1) == 0u && (y.y << 1) == 0u;  // both are exactly zero
            rank += d > 0.0f || (same && z.x < y.x) ? 1u : 0u;
            unclear = unclear || (j != i && !same && fabsf(d) <= 2.0f * tolerance);
        }
        sm.key[i] = rank;
        if (unclear) sm.unclear = 1u;
    }
}

// Asks the L2 cache for the rows of n entries: 128 bytes per request. A block sends about one request per clock, and the next kernel waits for the last one, so
// a block with more than a.rows.most requests sends none: in short texts a few blocks have all the rows, and the attention loads them faster with all its blocks.
__device__ __forceinline__ void prefetch(const void* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p) : "memory"); }
__device__ __forceinline__ void fetch_rows(const Args& a, const u32* entries, int n) {
    const u32 lines = max((a.rows.bytes << a.shift) >> 7, 1);  // of the rows of one entry, which start at a multiple of 128 bytes
    const int jobs = n * static_cast<int>(lines);
    if (2 * a.rows.planes * jobs > a.rows.most) return;
#pragma unroll 1
    for (int i = threadIdx.x; i < jobs; i += kSelectThreads) {
        const u32 e = lines == 1u ? i : static_cast<u32>((static_cast<u64>(i) * a.rows.inverse) >> 32), line = i - e * lines;  // i / lines without a division
        const std::size_t row = static_cast<std::size_t>(entries[e]) << a.shift;
#pragma unroll 1
        for (int p = 0; p < a.rows.planes; ++p)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                if (a.rows.base[j] == nullptr) continue;
                prefetch(static_cast<const char*>(a.rows.base[j]) + (p * a.rows.cap + row) * a.rows.bytes + 128 * line);
                if (line == 0 && a.rows.scale[j] != nullptr) prefetch(a.rows.scale[j] + p * a.rows.cap + row);
            }
    }
}
template <KeyFormat F, int H>
__global__ __maxnreg__(64) void select_kernel(Args a) {
    extern __shared__ __align__(16) char search_select_smem[];
    SelectShared<H>& sm = *reinterpret_cast<SelectShared<H>*>(search_select_smem);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, m = blockIdx.y;
    pdl_wait();
    if (warp == 7) {
        __threadfence();
        pdl_trigger();
    }
    const State& st = a.st;
    u32* ctl = st.ctl + 16 * m;
    const Query<F, H>& q = static_cast<const Query<F, H>*>(a.prepared)[m];
    const float* score = st.score + static_cast<std::size_t>(m) * st.max_entries;
    u32* out = a.out + static_cast<std::size_t>(m) * a.stride;
    u64* edge_key = st.edge_key + static_cast<std::size_t>(m) * st.max_entries;
    u32* edge_index = st.edge_index + static_cast<std::size_t>(m) * st.max_entries;
    uint4* slot = st.slot + static_cast<std::size_t>(m) * kMaxBlocks * kSlot;

    // Everything the block needs is requested before anything is used: one trip to the L2 cache instead of one after the other.
    constexpr bool kSplit = F == KeyFormat::SPLIT;
    uint4 h[2], h2[2] = {};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        h[i] = __ldcg(reinterpret_cast<const uint4*>(st.hist + m * kBins) + 2 * tid + i);
        if (kSplit) h2[i] = __ldcg(reinterpret_cast<const uint4*>(st.hist2 + m * kBins) + 2 * tid + i);
    }
    if (kSplit && tid == 32) sm.claim = atomicAdd(ctl + 2, 1u);
    if (kSplit && tid < 128) sm.qa[0][tid] = __ldcg(&q.a[0][0][0] + tid);
    // Entries go by ticket. All lower tickets belong to blocks that are running, so a block may wait for them: that gives the list an order.
    if (tid == 0) sm.ticket = atomicAdd(ctl + 5, 1u);
    const int pos = __ldcg(a.pos);
    const float size = __ldcg(&q.size), rest = __ldcg(&q.rest), weight = __ldcg(&q.exact[tid < H ? tid : 0]);
    const uint4 q0 = __ldcg(reinterpret_cast<const uint4*>(q.q) + (tid < H * kDim / 8 ? tid : 0));
    if (tid < H * kDim / 8) reinterpret_cast<uint4*>(sm.q)[tid] = q0;
#pragma unroll 1
    for (int i = tid + kSelectThreads; i < H * kDim / 8; i += kSelectThreads) reinterpret_cast<uint4*>(sm.q)[i] = __ldcg(reinterpret_cast<const uint4*>(q.q) + i);
    if (tid < H) sm.w[tid] = weight;
    if (tid == 0) sm.edge_n = sm.unclear = 0u;
    __syncthreads();
    // The first `share` tickets divide the entries: each warp of a block takes a piece of kPiece entries, and a pass covers share * kBatch of them. Later blocks
    // get none, because their part of edge_key would lie outside the memory.
    const int ticket = static_cast<int>(sm.ticket), share = min(static_cast<int>(gridDim.x), st.max_entries / kBatch);
    int place = kPiece * (warp * share + ticket) + 4 * lane;  // first of the four entries of this lane; its scores are on their way while the cut is being found
    const int at_first = kSplit ? min(static_cast<int>(sm.claim) * kBatch, st.max_entries - kBatch) + 4 * tid : min(place, st.max_entries - 4);
    float4 x = __ldcg(reinterpret_cast<const float4*>(score + at_first));
    float4 unit4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const int t = pos + m, n = min(visible(a, t), st.max_entries);
    if (kSplit) unit4 = __ldcg(reinterpret_cast<const float4*>(a.keys.scale + (at_first < n ? at_first : 0)));  // the caller's array ends with the entries
    const float largest = fmaxf(size * a.keys.norm, 1e-30f), margin = 2.0f * (kErrOf<F> + rest / fmaxf(size, 1e-30f));
    if (tid == 0) {
        sm.largest = largest;
        sm.margin = margin;
        sm.want = min(a.k, n);
        sm.place = t;
    }
    find_cut(sm, h, static_cast<u32>(min(a.k, n)), n <= a.k, margin);
    if constexpr (kSplit) {  // at least k scores reach the k-th best lower bound, and at most k can lie above the k-th best upper bound
        const float reached = sm.lo;
        __syncthreads();
        find_cut(sm, h2, static_cast<u32>(min(a.k, n)), n <= a.k, margin);
        if (tid == 0 && n > a.k) sm.lo = fmaxf(reached, -1.0f), sm.hi = fminf(sm.hi, 1.0f);
        __syncthreads();
    }

    // Very many entries around the cut: all blocks count their scores again in kFine steps. The work is claimed batch by batch, and a block only waits for
    // batches that running blocks have claimed, so calls in other streams cannot block it.
    // SPLIT: always. On the way the scores that can lie on either side of the cut are replaced by those of the complete keys, the others by +-infinity.
    const bool split = kSplit ? n > a.k : STRATA_SM120_V3_EXPECT(sm.near > kLight && sm.hi - sm.lo > 16.0f * margin && sm.hi < INFINITY && sm.lo > -INFINITY, 0);
    if (split) {
        const float lo = sm.lo, up_to = sm.hi, up = static_cast<float>(kFine - 1) / (up_to - lo);
        const auto fine_of = [&](float s) { return min(max(round_to_int((s - lo) * up), 0), kFine - 1); };
        u32* fine = st.fine + m * kFine;
        u32* bins = sm.bins;
        for (int i = tid; i < kFine; i += kSelectThreads) bins[i] = 0u;
        const u32 batches = static_cast<u32>((n + kBatch - 1) / kBatch);
        if (tid == 0) {
            sm.above = sm.below = 0u;
            if (kSplit) sm.near = 0u;  // here: entries counted in sm.bins
        }
        u32 counted_batches = 0u;
        if constexpr (kSplit) {
            const float inv = shrink(largest), wide = size * inv * 1.501f;
            float* val = reinterpret_cast<float*>(sm.key);
            __syncthreads();
            u32 batch = sm.claim;
#pragma unroll 1
            for (; batch < batches; ++counted_batches) {
                u32 next = 0u;
                if (tid == 32) next = atomicAdd(ctl + 2, 1u);  // is on its way while this batch is being worked on
                const int from = static_cast<int>(batch) * kBatch;
                if (counted_batches != 0u) {
                    x = __ldcg(reinterpret_cast<const float4*>(score + from) + tid);
                    unit4 = __ldcg(reinterpret_cast<const float4*>(a.keys.scale + (from + 4 * tid < n ? from + 4 * tid : 0)));
                }
                const float s[4] = {x.x, x.y, x.z, x.w}, unit[4] = {unit4.x, unit4.y, unit4.z, unit4.w};
                u32 above = 0u, below = 0u, look[4], count = 0u;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float e = low_part(unit[i]) * wide + kErrOf<F>;
                    const bool valid = from + 4 * tid + i < n, in = valid && s[i] - e > up_to, unsure = valid && !in && s[i] + e >= lo;
                    above += in ? 1u : 0u;
                    below += valid && !in && !unsure ? 1u : 0u;
                    val[4 * tid + i] = unsure ? unit[i] : in ? INFINITY : -INFINITY;
                    look[i] = __ballot_sync(0xFFFFFFFFu, unsure);
                    count += __popc(look[i]);
                }
                u32 at = 0u;
                if (lane == 0 && count) at = atomicAdd(&sm.edge_n, count);
                at = __shfl_sync(0xFFFFFFFFu, at, 0);
                const u32 bit = 1u << lane;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (look[i] & bit) sm.edge[at + __popc(look[i] & (bit - 1u))] = static_cast<u32>(from + 4 * tid + i);
                    at += __popc(look[i]);
                }
                if (above) atomicAdd(&sm.above, above);
                if (below) atomicAdd(&sm.below, below);
                __syncthreads();
                const int found = static_cast<int>(sm.edge_n);
                for (int i = tid; i < found; i += kSelectThreads) {
                    prefetch(static_cast<const char*>(a.keys.low) + static_cast<std::size_t>(sm.edge[i]) * kDim);
                    prefetch(static_cast<const char*>(a.keys.keys) + static_cast<std::size_t>(sm.edge[i]) * kDim);
                }
#pragma unroll 1
                for (int i = 8 * warp; i < found; i += kSelectThreads / 4) {  // eight keys per warp on the tensor cores, in the layout of the scan
                    const int g = lane >> 2, t = lane & 3, reported = 2 * t + (lane >> 4);
                    const std::size_t key = static_cast<std::size_t>(sm.edge[min(i + g, found - 1)]) * (kDim / 16) + t;
                    uint4 hk[2], lk[2];
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        hk[j] = __ldcg(static_cast<const uint4*>(a.keys.keys) + key + 4 * j);
                        lk[j] = __ldcg(static_cast<const uint4*>(a.keys.low) + key + 4 * j);
                    }
                    int c[4] = {0, 0, 0, 0}, d[4] = {0, 0, 0, 0};
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const uint4 q0 = sm.qa[2 * j][lane], q1 = sm.qa[2 * j + 1][lane];
                        mma_int8(c, q0, hk[j].x, hk[j].y);
                        mma_int8(c, q1, hk[j].z, hk[j].w);
                        mma_int8(d, q0, lk[j].x, lk[j].y);
                        mma_int8(d, q1, lk[j].z, lk[j].w);
                    }
                    const float v0 = static_cast<float>(64 * c[0] + d[0]) * 256.0f + static_cast<float>(64 * c[2] + d[2]);
                    const float v1 = static_cast<float>(64 * c[1] + d[1]) * 256.0f + static_cast<float>(64 * c[3] + d[3]);
                    const bool second = (lane & 16) != 0;
                    float y = (second ? v1 : v0) + __shfl_xor_sync(0xFFFFFFFFu, second ? v0 : v1, 16);  // rows 4 .. 7 are zero
                    y = (a.relu ? fmaxf(y, 0.0f) : y) * sm.w[g & 3];
                    y += __shfl_xor_sync(0xFFFFFFFFu, y, 4);
                    y += __shfl_xor_sync(0xFFFFFFFFu, y, 8);
                    if ((g & 3) == 0 && i + reported < found) {
                        float& value = val[sm.edge[i + reported] - from];  // holds the scale of the key until now
                        y = mark_final(y * value * inv + 0.0f);
                        value = y;
                        if (y > up_to) atomicAdd(&sm.above, 1u);
                        else if (y >= lo) atomicAdd(&bins[fine_of(y)], 1u), atomicAdd(&sm.near, 1u);
                        else atomicAdd(&sm.below, 1u);
                    }
                }
                __syncthreads();
                reinterpret_cast<float4*>(const_cast<float*>(score) + from)[tid] = reinterpret_cast<const float4*>(val)[tid];
                if (tid == 0) sm.edge_n = 0u;
                if (tid == 32) sm.claim = next;
                __syncthreads();
                batch = sm.claim;
            }
        } else while (true) {
            __syncthreads();
            if (tid == 0) sm.claim = atomicAdd(ctl + 2, 1u);
            __syncthreads();
            const u32 batch = sm.claim;
            if (batch >= batches) break;
            const float4 s4 = __ldcg(reinterpret_cast<const float4*>(score + batch * kBatch) + tid);
            const float s[4] = {s4.x, s4.y, s4.z, s4.w};
            u32 above = 0u;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (static_cast<int>(batch) * kBatch + 4 * tid + i >= n) continue;
                const bool zero = __float_as_uint(s[i]) == 0x80000000u;
                if (zero ? up_to < 0.0f : s[i] > up_to) ++above;
                else if (!zero && s[i] >= lo) atomicAdd(&bins[fine_of(s[i])], 1u);
            }
            if (above) atomicAdd(&sm.above, above);
            ++counted_batches;
        }
        for (int i = tid; i < kFine; i += kSelectThreads)
            if (bins[i] != 0u) atomicAdd(fine + i, bins[i]);
        if (tid == 0 && sm.above != 0u) atomicAdd(ctl + 4, sm.above);
        if constexpr (kSplit) {
            // Every entry is counted once: in a step, above or below. When the counts add up to n, all blocks have finished, and what was read is complete.
            // That needs no fence and no message from block to block.
            // One thread watches three counters first, so that the blocks do not keep the cache busy while others still count.
            if (tid == 0) {
                if (sm.below != 0u) atomicAdd(ctl + 3, sm.below);
                if (sm.near != 0u) atomicAdd(ctl + 6, sm.near);
                uint4 r, r2;
                do r = load_volatile(ctl), r2 = load_volatile(ctl + 4);
                while (r.w + r2.x + r2.z != static_cast<u32>(n));
            }
            __syncthreads();
            uint4 c;
            while (true) {
                c = load_volatile(fine + 4 * tid);
                u32 sum = (c.x + c.y) + (c.z + c.w);
                if (tid == 0) {
                    const uint4 r = load_volatile(ctl);
                    const uint4 r2 = load_volatile(ctl + 4);
                    sum += r.w + r2.x;
                    sm.above = r2.x;
                }
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, o);
                if (lane == 0) sm.total[warp] = sum;
                __syncthreads();
                sum = 0u;
#pragma unroll
                for (int w = 0; w < 8; ++w) sum += sm.total[w];
                __syncthreads();
                if (sum == static_cast<u32>(n)) break;
            }
            reinterpret_cast<uint4*>(bins)[tid] = c;
            x = load_final(score, min(place, st.max_entries - 4), n);
            __syncthreads();
            find_fine_cut(sm, sm.above);
        } else {
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            u32 done = counted_batches ? atomicAdd(ctl + 3, counted_batches) + counted_batches : 0u;
            while (done != batches) asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(done) : "l"(ctl + 3) : "memory");
        }
        __syncthreads();
        __threadfence();
        const uint4 counted = __ldcg(reinterpret_cast<const uint4*>(fine) + tid);
        const u32 over = __ldcg(ctl + 4);
        x = __ldcg(reinterpret_cast<const float4*>(score + min(place, st.max_entries - 4)));  // not kept in registers during the count
        reinterpret_cast<uint4*>(bins)[tid] = counted;
        __syncthreads();
        find_fine_cut(sm, over);
        }
    } else if (kSplit) {
        x = __ldcg(reinterpret_cast<const float4*>(score + min(place, st.max_entries - 4)));
    }

    const float lo = sm.lo, hi = sm.hi;
    const bool light = STRATA_SM120_V3_EXPECT(sm.near <= kLight && (sm.near == 0u || (hi < INFINITY && lo > -INFINITY)), 1);
    u32 own_n = 0u, turn = 0u;  // certain entries of this block so far
#pragma unroll 1
    for (int first = ticket < share ? kPiece * ticket : n; first < n; first += share * kBatch) {  // first entry of the block in this pass
        if (first >= share * kBatch) x = kSplit && split ? load_final(score, min(place, st.max_entries - 4), n) : __ldcg(reinterpret_cast<const float4*>(score + min(place, st.max_entries - 4)));
        const float s[4] = {x.x, x.y, x.z, x.w};
        const int zero_in = sm.zero_in, zero_out = sm.zero_out;  // read again for every batch: the FP64 path below needs the registers
        u32 takes[4], edges[4], n_take = 0u, n_edge = 0u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int entry = place + i, bin = entry >> a.zero_shift;
            const bool zero = __float_as_uint(s[i]) == 0x80000000u;
            const bool valid = entry < n, take = valid && (zero ? bin < zero_in : s[i] > hi), edge = valid && !take && (zero ? bin < zero_out : s[i] >= lo);
            takes[i] = __ballot_sync(0xFFFFFFFFu, take);
            edges[i] = __ballot_sync(0xFFFFFFFFu, edge);
            n_take += __popc(takes[i]);
            n_edge += __popc(edges[i]);
        }
        // The certain ones in the order of their index, by a sum over the warps in front; two sets of counters, so that one barrier per batch is enough.
        u32 to_take = own_n, to_edge = 0u;
        if (lane == 0) {
            sm.count[turn][warp] = n_take;
            if (n_edge) to_edge = atomicAdd(&sm.edge_n, n_edge);
        }
        to_edge = __shfl_sync(0xFFFFFFFFu, to_edge, 0);
        __syncthreads();
#pragma unroll 1
        for (int w = 0; w < 8; ++w) {
            const u32 c = sm.count[turn][w];
            if (w < warp) to_take += c;
            own_n += c;
        }
        turn ^= 1u;
        const u32 bit = 1u << lane;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const u32 entry = static_cast<u32>(place + i);
            if (takes[i] & bit) sm.taken[to_take + __popc(takes[i] & (bit - 1u))] = entry;
            if (edges[i] & bit) {
                const u32 at = to_edge + __popc(edges[i] & (bit - 1u));
                if (light) sm.pair[at] = make_uint2(entry, __float_as_uint(s[i]));
                else if (at < kBatch) sm.edge[at] = entry, sm.key[at] = __float_as_uint(s[i]) == 0x80000000u ? 0x8000000000000000ull : 0ull;
            }
            to_take += __popc(takes[i]);
            to_edge += __popc(edges[i]);
        }
        place += share * kBatch;
        if (light) continue;
        __syncthreads();
        const int taken = static_cast<int>(own_n), found = static_cast<int>(sm.edge_n);
        if (tid == 0 && taken + found > 0) sm.totals = atomicAdd(reinterpret_cast<u64*>(ctl), taken + found * kEdgeOne);
#pragma unroll 1
        for (int i = warp; i < found; i += kSelectThreads / 32)
            if (sm.key[i] == 0ull) exact_score<F, H>(sm, a, i, lane);
        __syncthreads();
        const u32 to = static_cast<u32>(sm.totals & (kEdgeOne - 1)), edge_to = static_cast<u32>(sm.totals / kEdgeOne % kEdgeOne);
        for (int i = tid; i < taken; i += kSelectThreads) out[to + i] = sm.taken[i];
        for (int i = tid; i < found; i += kSelectThreads) {
            edge_key[edge_to + i] = sm.key[i];
            edge_index[edge_to + i] = sm.edge[i];
        }
        __syncthreads();
        if (tid == 0) sm.edge_n = 0u;
        own_n = 0u;
        __syncthreads();
    }
    __syncthreads();

    // Entries around the cut: this block evaluates its own ones to about 44 bits, and asks for the rows of its certain entries while the keys are on their way.
    constexpr bool kFull = H == 16;  // these forms have no register left for the count
    if constexpr (kFull) {
        if (tid == 0) sm.own = own_n;
        __syncthreads();
    }
    const int own_taken = static_cast<int>(kFull ? sm.own : own_n), own_edges = static_cast<int>(sm.edge_n);
    u32* ready = st.ready + m * kMaxBlocks;
    const auto own_ticket = [&] { return kFull ? static_cast<int>(sm.ticket) : ticket; };
    if (light && a.fixed_order && tid == 0) __stcg(ready + own_ticket(), own_n + 1u);
    if (light) {
        const float tolerance = sm.largest * 0x1p-35f;
        bool asked = false;
        const auto ask = [&] {
            if (!asked && a.rows.planes > 0) fetch_rows(a, sm.taken, own_taken);
            asked = true;
        };
#pragma unroll 1
        for (int i = warp; i < own_edges; i += kSelectThreads / 32) {
            const uint2 p = sm.pair[i];
            bool unclear = false;
            float2 y = make_float2(0.0f, 0.0f);
            if (p.y != 0x80000000u) {
                const float scale = F != KeyFormat::FP16 && a.keys.scale != nullptr ? __ldcg(a.keys.scale + p.x) : 1.0f;
                if constexpr (kSplit) {
                    const uint2 key = load_split(a, p.x, lane);
                    ask();
                    const double z = split_score(sm, a, split_products(sm, key, lane), scale, lane);
                    y.x = static_cast<float>(z);
                    y.y = static_cast<float>(z - static_cast<double>(y.x));
                } else {
                    load_key<F, H>(sm, a, p.x, lane, ask);
                    y = close_score<F, H>(sm, a, scale, lane, tolerance, unclear);
                }
            }
            // A pair of zeros may hide a tiny score: 2^20 + 2^-5 + 2^-31 - 2^-5 - 2^20 loses its 2^-31. Only the scan can be certain of a zero.
            if (lane == 0) sm.close[i] = make_uint4(p.x, __float_as_uint(y.x), __float_as_uint(y.y), unclear || (p.y != 0x80000000u && y.x == 0.0f) ? 1u : 0u);
        }
        ask();
        if (a.fixed_order && warp == 7) {  // certain entries of all blocks with lower tickets; this warp seldom has a score to compute
            u32 before = 0u;
            const int ticket = own_ticket();
#pragma unroll 1
            for (int i = 4 * lane; i < ((ticket + 127) & ~127); i += 128) {
                uint4 v;
                while (true) {
                    v = load_volatile(ready + i);
                    if ((v.x != 0u || i >= ticket) && (v.y != 0u || i + 1 >= ticket) && (v.z != 0u || i + 2 >= ticket) && (v.w != 0u || i + 3 >= ticket)) break;
                }
                before += (i < ticket ? v.x - 1u : 0u) + (i + 1 < ticket ? v.y - 1u : 0u) + (i + 2 < ticket ? v.z - 1u : 0u) + (i + 3 < ticket ? v.w - 1u : 0u);
            }
            __syncwarp();
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) before += __shfl_xor_sync(0xFFFFFFFFu, before, o);
            if (lane == 0) sm.before = before;
        }
        __syncthreads();
        // They go to this block's slot, the ones that do not fit to its part of edge_key.
        if (tid < kSlot) slot[own_ticket() * kSlot + tid] = tid == 0 ? make_uint4(own_edges, 0u, 0u, 0u) : tid <= own_edges ? sm.close[tid - 1] : make_uint4(0xFFFFFFFFu, 0u, 0u, 0u);
        for (int i = kSlot - 1 + tid; i < own_edges; i += kSelectThreads) reinterpret_cast<uint4*>(edge_key + sm.ticket * kBatch)[i] = sm.close[i];
    }
    // One atomic reserves room for the certain entries and tells the block whether it is the last one, which sees everything the others wrote.
    __threadfence();
    __syncthreads();
    if (tid == 0) sm.totals = atomicAdd(reinterpret_cast<u64*>(ctl), kDoneOne + own_taken + own_edges * kEdgeOne);
    __syncthreads();
    const u32 taken = static_cast<u32>(sm.totals & (kEdgeOne - 1)) + own_taken;
    const int edges = static_cast<int>(sm.totals / kEdgeOne % kEdgeOne) + own_edges;
    if (light) {
        const u32 to = a.fixed_order ? sm.before : taken - own_taken;
        for (int i = tid; i < own_taken; i += kSelectThreads) out[to + i] = sm.taken[i];
    }
    if (static_cast<u32>(sm.totals / kDoneOne) != gridDim.x - 1u) return;
    __threadfence();
    const u32 want = static_cast<u32>(sm.want), need = want - taken;
    if (light && need > 0u) {
        const float tolerance = sm.largest * 0x1p-35f, inv = shrink(sm.largest);
        if (tid == 0) sm.edge_n = sm.taken_n = 0u;
        sm.digits[tid] = 0u;
        __syncthreads();
        const int words = gridDim.x * kSlot;
#pragma unroll 1
        for (int first = tid; first < words; first += 3 * kSelectThreads) {
            uint4 p[3];
#pragma unroll
            for (int i = 0; i < 3; ++i) p[i] = __ldcg(slot + min(first + i * kSelectThreads, words - 1));
#pragma unroll 1
            for (int i = 0; i < 3; ++i) {
                const int at = first + i * kSelectThreads;
                if (at >= words || p[i].x == 0xFFFFFFFFu) continue;
                if ((at & (kSlot - 1)) != 0) {
                    sm.close[atomicAdd(&sm.edge_n, 1u)] = p[i];
                } else {
#pragma unroll 1
                    for (int j = kSlot - 1; j < static_cast<int>(p[i].x); ++j) sm.close[atomicAdd(&sm.edge_n, 1u)] = __ldcg(reinterpret_cast<const uint4*>(edge_key + static_cast<std::size_t>(at / kSlot) * kBatch) + j);
                }
            }
        }
        __syncthreads();
        // More than a dozen: a histogram of their scores leaves the ones next to the need-th best. Fewer are ranked at once.
        float low = -INFINITY, high = INFINITY;
        if (edges > a.rank_most) {
            const float up = 255.0f / (hi - lo);
            const auto step_of = [&](u32 bits) { return min(max(round_to_int((bits_float(bits) * inv - lo) * up), 0), 255); };
            for (int i = tid; i < edges; i += kSelectThreads) atomicAdd(&sm.digits[step_of(sm.close[i].y)], 1u);
            __syncthreads();
            if (warp == 0) {
                u32 own = 0u, from;
#pragma unroll
                for (int i = 0; i < 8; ++i) own += sm.digits[8 * lane + i];
                from = own;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const u32 y = __shfl_down_sync(0xFFFFFFFFu, from, o);
                    if (lane + o < 32) from += y;
                }
                u32 run = from - own;
                if (run < need && run + own >= need) {
                    int i = 7;
                    for (; i > 0 && run + sm.digits[8 * lane + i] < need; --i) run += sm.digits[8 * lane + i];
                    // One step on either side covers the rounding of step_of(); the outer steps also hold everything beyond them.
                    const int bin = 8 * lane + i;
                    sm.lo = bin <= 1 ? -INFINITY : lo + static_cast<float>(bin - 1) / up;
                    sm.hi = bin >= 254 ? INFINITY : lo + static_cast<float>(bin + 1) / up;
                }
            }
            __syncthreads();
            low = sm.lo, high = sm.hi;
        }
        if (tid == 0) sm.edge_n = 0u;
        __syncthreads();
#pragma unroll 1
        for (int i = tid; i < edges; i += kSelectThreads) {
            const uint4 p = sm.close[i];
            const float s = bits_float(p.y) * inv;
            if (s > high) sm.taken[atomicAdd(&sm.taken_n, 1u)] = p.x;
            else if (s >= low) sm.edge[atomicAdd(&sm.edge_n, 1u)] = i;  // place in sm.close
        }
        __syncthreads();
        const int close = static_cast<int>(sm.edge_n);
        const u32 above = sm.taken_n, left = need - above;
        rank_close(sm, close, tolerance);
        __syncthreads();
        if (STRATA_SM120_V3_EXPECT(sm.unclear != 0u, 0)) {
            // Two of them are closer than the pairs can tell: FP64 for all of them
            for (int i = tid; i < close; i += kSelectThreads) sm.pair[i].x = sm.close[sm.edge[i]].x;
            __syncthreads();
            for (int i = tid; i < close; i += kSelectThreads) sm.edge[i] = sm.pair[i].x;
            __syncthreads();
#pragma unroll 1
            for (int i = warp; i < close; i += kSelectThreads / 32) exact_score<F, H>(sm, a, i, lane);
            __syncthreads();
#pragma unroll 1
            for (int i = tid; i < close; i += kSelectThreads) {
                const u64 key = sm.key[i];
                const u32 idx = sm.edge[i];
                u32 rank = 0u;
                for (int j = 0; j < close; ++j) rank += sm.key[j] > key || (sm.key[j] == key && sm.edge[j] < idx) ? 1u : 0u;
                if (rank < left) sm.taken[above + rank] = idx;
            }
        } else {
#pragma unroll 1
            for (int i = tid; i < close; i += kSelectThreads)
                if (sm.key[i] < left) sm.taken[above + static_cast<u32>(sm.key[i])] = sm.close[sm.edge[i]].x;
        }
        __syncthreads();
#pragma unroll 1
        for (int i = tid; i < static_cast<int>(need); i += kSelectThreads) {
            const u32 idx = sm.taken[i];
            u32 rank = a.fixed_order ? 0u : i;
            if (a.fixed_order) {
#pragma unroll 4
                for (int j = 0; j < static_cast<int>(need); ++j) rank += sm.taken[j] < idx ? 1u : 0u;
            }
            out[taken + rank] = idx;
        }
    } else if (need > 0u) {
        select_many(sm, edge_key, edge_index, edges, need, out + taken);
        if (a.fixed_order) {  // every block and thread appended as it came: sort the whole list
            __syncthreads();
            for (int i = tid; i < static_cast<int>(want); i += kSelectThreads) sm.taken[i] = *const_cast<const volatile u32*>(out + i);
            __syncthreads();
#pragma unroll 1
            for (int i = tid; i < static_cast<int>(want); i += kSelectThreads) {
                const u32 idx = sm.taken[i];
                u32 rank = 0u;
#pragma unroll 4
                for (int j = 0; j < static_cast<int>(want); ++j) rank += sm.taken[j] < idx ? 1u : 0u;
                out[rank] = idx;
            }
        }
    }
    const int extra = forced(a, sm.place);
#pragma unroll 1
    for (int i = static_cast<int>(want) + tid; i < a.stride; i += kSelectThreads) out[i] = i == static_cast<int>(want) && extra != kNone ? static_cast<u32>(extra) : 0xFFFFFFFFu;
    // Ready for the next call
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        reinterpret_cast<uint4*>(st.hist + m * kBins)[2 * tid + i] = make_uint4(0u, 0u, 0u, 0u);
        if (kSplit) reinterpret_cast<uint4*>(st.hist2 + m * kBins)[2 * tid + i] = make_uint4(0u, 0u, 0u, 0u);
    }
    if (split) reinterpret_cast<uint4*>(st.fine + m * kFine)[tid] = make_uint4(0u, 0u, 0u, 0u);
    if (tid < 2) reinterpret_cast<uint4*>(ctl)[tid] = make_uint4(0u, 0u, 0u, 0u);
    if (tid < kMaxBlocks / 4) reinterpret_cast<uint4*>(ready)[tid] = make_uint4(0u, 0u, 0u, 0u);
}
}  // namespace detail

// ============================================================================
// Launch
// ============================================================================
// Format of the index keys for a cache of max_entries entries: both give the exact selection of keys that are at least as fine as FP16. SPLIT scans half the bytes
// and pays for it with a second look, so it is for long texts. Measured with 4 heads at 32K, 64K and 128K entries.
inline KeyFormat recommended_keys(const Card& card, int max_entries) { return max_entries >= (card.sm_count > 100 ? 65536 : 49152) ? KeyFormat::SPLIT : KeyFormat::FP16; }
// keys_per_warp: keys that a warp of the scan loads at once, 16 with FP8 and SPLIT keys and 4 heads, otherwise 8.
inline Config default_config(const Card& card, [[maybe_unused]] int H, int M, int max_entries, int keys_per_warp = 8) {
    Config c;
    const int batches = rounded_entries(max_entries) / kBatch, most = (M == 1 ? 1 : 2) * card.sm_count / M;
    c.scan_ctas = card.sm_count;
    c.scan_warps = M > 1 || max_entries > 16 * card.sm_count * keys_per_warp ? 32 : 16;  // 16 where they already have less than one round of work
    c.select_ctas = batches < most ? batches : most > 0 ? most : 1;
    if (c.select_ctas > kMaxBlocks) c.select_ctas = kMaxBlocks;
    return c;
}
// Keys::norm of keys that are rms(x) * weight or (x - mean) / deviation * weight + bias, stored as E4M3. On the host.
inline float norm_bound(const float* weight, const float* bias = nullptr) {
    double w = 0.0, c = 0.0;
    for (int i = 0; i < kDim; ++i) {
        const double x = weight[i] < 0.0f ? -weight[i] : weight[i];
        if (x > w) w = x;
        if (bias != nullptr) c += static_cast<double>(bias[i]) * bias[i];
    }
    return static_cast<float>(1.07 * (11.3137085 * w + std::sqrt(c)));
}
template <KeyFormat F, int H>
inline std::size_t prepared_bytes(int M) { return static_cast<std::size_t>(M) * sizeof(Query<F, H>); }
// The memory of `prepared` has to be zero before the first call: rows that no head uses are never written.
template <KeyFormat F, int H>
inline cudaError_t prepare(const float* q, const float* w, void* prepared, int M, cudaStream_t stream, bool pdl) {
    static_assert((H == 4 || H == 16 || H == 32) && F != KeyFormat::SPLIT, "4, 16 or 32 heads; keys in two parts: sparse_step_sm120.cuh");
    return sm120_v3::launch(detail::prepare_kernel<F, H>, dim3(M), dim3(8 * H), 0, stream, pdl, q, w, static_cast<Query<F, H>*>(prepared));
}
inline detail::Args make_args(const Keys& keys, const void* prepared, const std::int32_t* pos, Rule rule, int k, bool relu, const State& st, u32* out, int stride, const Rows& rows, bool fixed_order) {
    detail::Args a{keys, prepared, pos, st, out, stride, k, rule.shift, 0, rule.own, relu, rows, fixed_order};
    while ((st.max_entries - 1) >> a.zero_shift >= kZeroBins) ++a.zero_shift;
    const u32 lines = (rows.bytes << rule.shift) >> 7;
    a.rows.inverse = lines <= 1u ? 0u : static_cast<u32>(((1ull << 32) + lines - 1) / lines);
    return a;
}
template <KeyFormat F, int H>
inline cudaError_t launch_select(detail::Args a, const Config& c, int M, cudaStream_t stream) {
    a.rank_most = c.rank_most;
    return sm120_v3::launch(detail::select_kernel<F, H>, dim3(c.select_ctas, M), dim3(kSelectThreads), sizeof(detail::SelectShared<H>), stream, true, a);
}
template <KeyFormat F, int H, int M>
inline cudaError_t launch(const Keys& keys, const void* prepared, const std::int32_t* pos, Rule rule, int k, bool relu, const Config& c, const State& st, u32* out, int stride, cudaStream_t stream, const Rows& rows = {}) {
    static_assert(M >= 1 && M <= 8, "1 ... 8 tokens");
    static_assert(F != KeyFormat::SPLIT, "keys in two parts: sparse_step_sm120.cuh");
    if (M > st.queries || k < 1 || k > kMaxK || stride < k + 1 || c.scan_ctas < 1 || c.scan_warps < 2 || c.scan_warps > 32 || c.select_ctas < 1 || c.select_ctas > kMaxBlocks) return cudaErrorInvalidValue;
    if (st.max_entries / c.scan_ctas >= 60000) return cudaErrorInvalidValue;  // the counters in shared memory have 16 bits
    const detail::Args a = make_args(keys, prepared, pos, rule, k, relu, st, out, stride, rows, c.fixed_order);
    const cudaError_t e = sm120_v3::launch(detail::scan_kernel<F, H, M>, dim3(c.scan_ctas), dim3(32 * c.scan_warps), sizeof(detail::ScanShared<F, H, M>), stream, c.pdl, a);
    if (e != cudaSuccess) return e;
    return launch_select<F, H>(a, c, M, stream);
}

}  // namespace strata::cuda::sm120_v3::search
