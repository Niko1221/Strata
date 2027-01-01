#pragma once
// latent_attention_sm120.cuh — Hy4.1's attention over latent cache rows for a whole block of prompt tokens, between its products per head, for sm_120a.
//
//   z[m][h] = sum over the rows j of token m of p_hj c_j,   p_hj = exp(s_hj) / (sum_j exp(s_hj) + exp(sink_h)),   s_hj = scale * (qc_h . c_j + rot(q_h) . k_j)
//
//   using Shape = latent_attention::Geo<LIST, FINE>;               // LIST: picked groups of 4 rows (sparse layers), otherwise the last 512 rows (window layers)
//   Work w = make_work<Shape>(memory, M, heads, ctas);             // work_bytes<Shape>(M, heads, ctas) bytes, 16-byte aligned
//   (the products per head write w.query, see Query)
//   launch_attention<Shape>(Rows{cache, cap}, Picks{...}, sink, scale, M, heads, w, z, ctas, stream, pdl);     // z: Output, [M][heads][512]
//
// ROWS. FP16 [cap][576 or 640]: 512 latent values c, 64 rotary values k, with FINE 64 more that hold what the rounding of k left out. Window layers: a ring, row =
//   position & (cap - 1). A row that a token may not see is never loaded.
// PRECISION. As in flat_attention_sm120.cuh: a query value is an FP16 number plus the rest as an FP8 number, sums in FP32, weights relative to a running maximum.
//   The weights go into the products as an FP16 number and the rest in E5M2, for which the values are rounded to E4M3: that product has 32 rows at once. Without the rest the error is
//   1.3e-4 to 2.0e-4 of the result (rel_l2) as soon as the values of different rows do not resemble each other, with it 3e-5.
//
// HOW. As flat_attention_sm120.cuh, but four warps share 16 heads of a token. Warp s takes the latent columns 128 s ... 128 s + 127, for the scores and for the
//   weighted sum, and 16 of the rotary ones. The warps exchange their parts of the scores in shared memory. A block has three such sets.
// PDL. Every kernel waits before it triggers.

#include <cstddef>

#include "act_quant_sm120.cuh"
#include "indexer_sm120.cuh"

namespace strata::cuda::sm120_v3::latent_attention {

using u32 = std::uint32_t;
using u64 = unsigned long long;
constexpr int kLatent = 512, kRotary = 64, kSet = 16, kParts = 4, kPieces = 5, kWindow = 512;  // heads per set; warps per set; pieces of 32 key values per warp

// PEEK, for tests only: one token in 16 also sees its successor. The comparison with the steps has to find that.
template <bool LIST_, bool FINE_, bool EXACT_ = true, bool PEEK_ = false>
struct Geo {
    static constexpr bool LIST = LIST_, FINE = FINE_, EXACT = EXACT_, PEEK = PEEK_;  // EXACT false: weights as one FP16 number, for measurements
    static constexpr int GS = LIST ? 2 : 0, ROW = kLatent + (FINE ? 2 : 1) * kRotary, ROW_BYTES = 2 * ROW;  // log2 of the rows per entry; values per row
    static constexpr int WARPS = 12, SETS = WARPS / kParts, ROUND = 32, REGS = 168;
};
struct Picks {  // window layers: only first
    const u32* index;  // [M][k]: complete groups of 4 rows; the token's own group is added here
    const u32* count;  // [M]
    int k;
    const int* first;
};
struct Rows {
    const void* cache;
    int cap;  // window layers: a power of two, at least 512 + M - 1
};
// Queries of a set of 16 heads for the columns of one warp. Pieces 0 ... 3: latent columns 128 s + 32 p; piece 4: rotary values 16 s ... + 15 twice, for k and for its rest.
struct alignas(16) Query {
    uint4 b[2][kPieces][32];    // [heads 0 ... 7, 8 ... 15 of the set][piece][lane 4 * head + t]: FP16, values 8 t ... 8 t + 7 of the piece
    uint2 low[2][kPieces][32];  // what the rounding to FP16 left out, times 2^-5, in E5M2
    float unit[16];             // the values are in units of this
};
struct Output {        // 16-bit values as in ActQ16, but without the sums: Q81Meta::sum is 0
    std::int16_t* q;   // [M][heads][512]
    Q81Meta* meta;     // [M][heads][16]
};
struct Work {
    Query* query;     // [M][sets][4]
    float* part;      // [2 * CTAs][SETS * 16][512]
    float2* part_ml;  // [2 * CTAs][SETS * 16]: log2 of the unit, sum of the weights
    u32* start;       // [groups + 1]: rounds in front of each group of sets
    int M, heads, ctas;  // what the memory was laid out for
};
template <class G> constexpr int groups_of(int M, int heads) { return (M * (heads / kSet) + G::SETS - 1) / G::SETS; }
template <class G> inline std::size_t part_rows(int ctas) { return static_cast<std::size_t>(2 * ctas) * G::SETS * kSet; }
template <class G> inline std::size_t work_bytes(int M, int heads, int ctas) {
    return static_cast<std::size_t>(M) * (heads / kSet) * kParts * sizeof(Query) + part_rows<G>(ctas) * (kLatent * sizeof(float) + sizeof(float2)) + (groups_of<G>(M, heads) + 1) * sizeof(u32);
}
template <class G> inline Work make_work(void* memory, int M, int heads, int ctas) {
    Work w;
    w.query = static_cast<Query*>(memory);
    w.part = reinterpret_cast<float*>(w.query + static_cast<std::size_t>(M) * (heads / kSet) * kParts);
    w.part_ml = reinterpret_cast<float2*>(w.part + part_rows<G>(ctas) * kLatent);
    w.start = reinterpret_cast<u32*>(w.part_ml + part_rows<G>(ctas));
    w.M = M, w.heads = heads, w.ctas = ctas;
    return w;
}
namespace detail {

__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float lg2(float x) {
    float y;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float rcp(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ u32 to_half2(float a, float b) {
    u32 r;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(b), "f"(a));
    return r;
}
// C[16 x 8] += A[16 x 16] * B[16 x 8] in FP16 with FP16 sums; c.x: row g, c.y: row g + 8, two columns each.
__device__ __forceinline__ void multiply_half(uint2& c, u32 a0, u32 a1, u32 a2, u32 a3, uint2 b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};" : "+r"(c.x), "+r"(c.y) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b.x), "r"(b.y));
}
__device__ __forceinline__ uint2 decode_e5m2x4(u32 v) {  // to FP16, exact
    uint2 r;
    asm("cvt.rn.f16x2.e5m2x2 %0, %1;" : "=r"(r.x) : "h"(static_cast<unsigned short>(v & 0xFFFFu)));
    asm("cvt.rn.f16x2.e5m2x2 %0, %1;" : "=r"(r.y) : "h"(static_cast<unsigned short>(v >> 16)));
    return r;
}
__device__ __forceinline__ u32 to_e5m2x4(const float* x) {
    unsigned short a, b;
    asm("cvt.rn.satfinite.e5m2x2.f32 %0, %1, %2;" : "=h"(a) : "f"(x[1]), "f"(x[0]));
    asm("cvt.rn.satfinite.e5m2x2.f32 %0, %1, %2;" : "=h"(b) : "f"(x[3]), "f"(x[2]));
    return static_cast<u32>(a) | static_cast<u32>(b) << 16;
}
// C[16 x 8] += A[16 x 32] * B[32 x 8], A in E4M3, B in E5M2, sums in FP32. a0, a1: 4 values of rows g and g + 8, a2, a3: 4 more; b0, b1: column g.
__device__ __forceinline__ void multiply_f8(float (&c)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e5m2.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ u32 half4_to_e4m3x4(u32 low, u32 high) {
    unsigned short a, b;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(a) : "r"(low));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(b) : "r"(high));
    return static_cast<u32>(a) | static_cast<u32>(b) << 16;
}
__device__ __forceinline__ u32 half4_to_e5m2x4(u32 low, u32 high) {
    unsigned short a, b;
    asm("cvt.rn.satfinite.e5m2x2.f16x2 %0, %1;" : "=h"(a) : "r"(low));
    asm("cvt.rn.satfinite.e5m2x2.f16x2 %0, %1;" : "=h"(b) : "r"(high));
    return static_cast<u32>(a) | static_cast<u32>(b) << 16;
}
__device__ __forceinline__ void meet(u32 id) { asm volatile("barrier.cta.sync %0, 128;" ::"r"(id) : "memory"); }  // the four warps of a set
// ============================================================================
// Attention
// ============================================================================
struct AttentionArgs {
    Rows rows;
    Picks p;
    Work w;
    const float* sink;  // [heads], natural logarithm
    Output z;           // [M][heads][512]
    float scale;
    int M, sets, groups, ctas;  // sets: per token
    u64 share;                  // ceil(2^40 / CTAs)
};
constexpr int kMaxGroups = 1366;  // 4096 tokens with 16 heads each
constexpr float kLift = 10.0f;  // the largest weight of a head becomes at most 2^10
__device__ __forceinline__ u32 share_start(u32 total, int c, int ctas, u64 share) { return c >= ctas ? total : static_cast<u32>(static_cast<u64>(total) * static_cast<u64>(c) * share >> 40); }

// The part of the groups that belongs to this block, one group at a time.
struct Range {
    int group;     // -1: no more
    u32 from, to;  // rounds of the group
    bool whole, first;
};
struct Walk {
    const volatile u32* start;  // volatile: read again whenever it is needed, instead of being kept in registers across a whole group
    int groups;
    u32 begin, end;
    __device__ __forceinline__ Range range(int s) const {
#pragma unroll 1
        while (s < groups && (start[s + 1] <= begin || start[s + 1] == start[s])) ++s;
        if (s >= groups || start[s] >= end) return {-1, 0u, 0u, false, false};
        const u32 from = start[s], to = start[s + 1], lo = max(from, begin), hi = min(to, end);
        return {s, lo - from, hi - from, lo == from && hi == to, lo == begin};
    }
};
struct alignas(16) HeadState {  // of the heads 2 t and 2 t + 1: the same for all eight quads, lanes 0 to 3 write it
    float2 klog, eref;          // factor of this warp's part of the scores; log2 of the unit of the sums
};
// What a warp keeps in shared memory because it does not fit into the registers. One struct per warp, so that few addresses reach all of it.
struct alignas(16) WarpMemory {
    uint4 query[2][kPieces][32];
    float2 sum[2][32];            // each lane's part of the denominators
    float4 part[kParts - 1][32];  // scores with this warp's columns, for the three other warps of the set
    float4 full[32];              // complete scores of the 8 heads and 16 rows that this warp adds up
    HeadState state[2][4];
    u32 entry[32];                // LIST: entries of the round to come, by asynchronous copies
    int4 list;                    // token, entries, the token's own group or (window) its first row, position
    int group;                    // where the warp is
    u32 round, last;              // the round it is in; end of its rounds in this group
    u32 seen;                     // bit i: the token may see row i of the round
};
template <class G>
struct AttentionMemory {
    WarpMemory warp[G::WARPS];
    u32 start[kMaxGroups + 1], begin, end;  // rounds in front of each group; this block's share of all rounds
    __device__ __forceinline__ Range range(int groups, int s) const {
        const volatile AttentionMemory& now = *this;
        return Walk{now.start, groups, now.begin, now.end}.range(s);
    }
};
// The thread number, read again by an instruction that the compiler may not move. From threadIdx it would compute addresses and lane numbers once, in front of the
// loops, and keep them in registers that the rounds need.
__device__ __forceinline__ int thread_again() {
    int tid;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid));
    return tid;
}
// The set of 16 heads that a warp works on, counted over all tokens, and its token.
template <class G> __device__ __forceinline__ int set_of(int group, int warp) { return group * G::SETS + warp / kParts; }
__device__ __forceinline__ int token_of(int set, int sets) { return sets == 4 ? set >> 2 : sets == 2 ? set >> 1 : set; }
// Entries of the token at position pos: picked groups and its own one, or single rows of the window.
template <class G>
__device__ __forceinline__ int entries_of(const AttentionArgs& a, int m, int pos) {
    if constexpr (G::LIST) return static_cast<int>(__ldcg(a.p.count + m)) + 1;
    else return min(pos + 1, kWindow);
}
// sm.start[s] = rounds in front of group s: three neighbouring sets, with as many rounds as the longest of them has. All threads: thread i takes the groups i, i + 384
// and so on. Block 0 also writes the table for the merge kernel.
template <class G>
__device__ __forceinline__ void sum_groups(const AttentionArgs& a, AttentionMemory<G>& sm) {
    const int tid = thread_again(), lane = tid & 31, warp = tid >> 5, first = __ldcg(a.p.first);
    u32 before = 0u;
#pragma unroll 1
    for (int i = 0; i < a.groups; i += 32 * G::WARPS) {
        const int group = i + tid;
        int n[G::SETS], most = 0;
#pragma unroll
        for (int j = 0; j < G::SETS; ++j) {
            const int m = token_of(group * G::SETS + j, a.sets);
            n[j] = m < a.M ? entries_of<G>(a, m, first + m) : 0;
        }
#pragma unroll
        for (int j = 0; j < G::SETS; ++j) most = max(most, n[j]);
        const u32 rounds = ((static_cast<u32>(most) << G::GS) + G::ROUND - 1) / G::ROUND;
        u32 upto = rounds;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const u32 y = __shfl_up_sync(0xFFFFFFFFu, upto, o);
            if (lane >= o) upto += y;
        }
        if (lane == 31) sm.warp[warp].last = upto;
        __syncthreads();
        u32 at = before + upto - rounds;
#pragma unroll
        for (int w = 0; w < G::WARPS; ++w) {
            const u32 y = sm.warp[w].last;
            if (w < warp) at += y;
            before += y;
        }
        if (group < a.groups) {
            sm.start[group] = at;
            if (blockIdx.x == 0) a.w.start[group] = at;
        }
        __syncthreads();
    }
    if (tid == 0) {
        sm.start[a.groups] = before;
        if (blockIdx.x == 0) a.w.start[a.groups] = before;
    }
}

__device__ __forceinline__ uint4 load_piece(const char* p) { return *reinterpret_cast<const uint4*>(p); }  // through the L1

// Queries, scale factors and list of the warp's set.
template <class G>
__device__ __forceinline__ void start_group(const AttentionArgs& a, AttentionMemory<G>& sm) {
    const int tid = thread_again(), lane = tid & 31, warp = tid >> 5, t = lane & 3, side = warp & 3;
    WarpMemory& here = sm.warp[warp];
    const int set = set_of<G>(here.group, warp), m = token_of(set, a.sets);
    const Query& query = a.w.query[static_cast<std::size_t>(set) * kParts + side];
#pragma unroll
    for (int hb = 0; hb < 2; ++hb) {
#pragma unroll
        for (int p = 0; p < kPieces; ++p) here.query[hb][p][lane] = __ldcg(&query.b[hb][p][lane]);
        const float2 unit = __ldcg(reinterpret_cast<const float2*>(query.unit + 8 * hb) + t);
        const float f = 1.44269504f * a.scale;
        if (lane < 4) here.state[hb][t] = {make_float2(f * unit.x, f * unit.y), make_float2(-1e9f, -1e9f)};
        here.sum[hb][lane] = make_float2(0.0f, 0.0f);
    }
    if (lane == 0) {
        const int pos = __ldcg(a.p.first) + m, n = entries_of<G>(a, m, pos);
        const int peek = G::PEEK && (m & 15) == 5 ? 1 : 0;
        here.list = make_int4(m, n, G::LIST ? pos >> 2 : pos + 1 - n + peek, pos + peek);
        const Range r = sm.range(a.groups, here.group);
        here.round = r.from, here.last = r.to;
    }
    __syncwarp();
}
// Eight neighbouring values of a head from column `at` on. 32 values, those of four threads, have one scale; step: distance of these threads' lanes. The whole warp calls it.
__device__ __forceinline__ void store_z(const Output& z, std::size_t at, float4 x, float4 y, int step, bool first) {
    float most = fmaxf(act::absmax4(x), act::absmax4(y)), inverse;
    most = fmaxf(most, __shfl_xor_sync(0xFFFFFFFFu, most, step));
    most = fmaxf(most, __shfl_xor_sync(0xFFFFFFFFu, most, 2 * step));
    const float scale = act::block_scale<std::int16_t>(most, inverse);
    std::int32_t sum = 0;
    const uint2 a = act::quantize4<std::int16_t>(x, inverse, sum), b = act::quantize4<std::int16_t>(y, inverse, sum);
    *reinterpret_cast<uint4*>(z.q + at) = make_uint4(a.x, a.y, b.x, b.y);
    if (first) z.meta[at >> 5] = Q81Meta{scale, 0};
}
// Writes the result of a warp, or this block's part of it.
template <class G>
__device__ __forceinline__ void finish_group(const AttentionArgs& a, AttentionMemory<G>& sm, const float (&acc)[2][8][4]) {
    const int tid = thread_again(), lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3, side = warp & 3;
    const WarpMemory& here = sm.warp[warp];
    const Range r = sm.range(a.groups, here.group);
    const int set = set_of<G>(here.group, warp), head0 = (set - token_of(set, a.sets) * a.sets) * kSet;
#pragma unroll
    for (int hb = 0; hb < 2; ++hb)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const HeadState& state = here.state[hb][t];
            const float eref = h ? state.eref.y : state.eref.x;
            float den = h ? here.sum[hb][lane].y : here.sum[hb][lane].x;
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) den += __shfl_xor_sync(0xFFFFFFFFu, den, o);
            const int of = 8 * hb + 2 * t + h;
            const int column = 128 * side + 8 * g;  // eight columns in a row per 64
            if (r.whole) {
                const float f = rcp(den + ex2(1.44269504f * __ldcg(a.sink + head0 + of) - eref + kLift));
#pragma unroll
                for (int c = 0; c < 8; c += 4) {
                    const float(&c0)[4] = acc[hb][c], (&c1)[4] = acc[hb][c + 1], (&c2)[4] = acc[hb][c + 2], (&c3)[4] = acc[hb][c + 3];
                    store_z(a.z, (static_cast<std::size_t>(set) * kSet + of) * kLatent + column + 16 * c, make_float4(c0[h] * f, c0[2 + h] * f, c1[h] * f, c1[2 + h] * f), make_float4(c2[h] * f, c2[2 + h] * f, c3[h] * f, c3[2 + h] * f), 4,
                            (g & 3) == 0);
                }
            } else {
                const std::size_t slot = (static_cast<std::size_t>(2 * blockIdx.x + (r.first ? 0 : 1)) * G::SETS + warp / kParts) * kSet + of;
                if (g == 0 && side == 0) a.w.part_ml[slot] = make_float2(eref - kLift, den);
#pragma unroll
                for (int c = 0; c < 8; c += 2) {
                    const float(&c0)[4] = acc[hb][c], (&c1)[4] = acc[hb][c + 1];
                    *reinterpret_cast<float4*>(a.w.part + slot * kLatent + column + (c >> 2) * 64 + 2 * (c & 3)) = make_float4(c0[h], c0[2 + h], c1[h], c1[2 + h]);
                }
            }
        }
}

// One round: 32 rows of the warp's token, lane i has row number i. WarpMemory::seen says which of them count.
template <class G>
__device__ __forceinline__ void compute_round(const AttentionArgs& a, AttentionMemory<G>& sm, float (&acc)[2][8][4], int row) {
    const int tid = thread_again(), lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3, side = warp & 3;
    const u32 barrier = 1u + (warp >> 2);
    WarpMemory& here = sm.warp[warp];
    const u32 at_row = static_cast<u32>(row) * G::ROW_BYTES;  // launch_attention() checks that the cache has less than 4 GB
    const auto from_row = [&](int of, u32 more) { return static_cast<const char*>(a.rows.cache) + (__shfl_sync(0xFFFFFFFFu, at_row, of) + more); };

    // Scores of 32 rows with this warp's columns. Stage: one piece of the keys of one batch of 16 rows. In the rotary piece two lanes of a quad have values and two
    // have what their rounding left out.
    constexpr int kStages = 2 * kPieces, kAhead = 2;
    float s[2][2][4] = {};
    uint2 s_low[2][2] = {};  // sums of the products with the rest of the queries, times 2^-5
    uint4 x[kAhead][2];
    const auto load_keys = [&](int stage) {
        const int piece = stage >> 1;
        u32 more = 256u * side + 64u * piece + 16u * t;
        if (piece == 4) {  // computed here from the thread number and not kept through all stages
            const u32 again = static_cast<u32>(thread_again());
            more = 2u * kLatent + (again & 2u) * kRotary + (again >> 5 & 3u) * 32u + (again & 1u) * 16u;
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const char* from = from_row(16 * (stage & 1) + 8 * i + g, more);
            x[stage % kAhead][i] = G::FINE || piece < 4 || t < 2 ? load_piece(from) : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    const uint2* const low = &a.w.query[static_cast<std::size_t>(set_of<G>(here.group, warp)) * kParts + side].low[0][0][lane];
#pragma unroll
    for (int stage = 0; stage < kAhead; ++stage) load_keys(stage);
#pragma unroll
    for (int stage = 0; stage < kStages; ++stage) {
        const uint4 y0 = x[stage % kAhead][0], y1 = x[stage % kAhead][1];
#pragma unroll
        for (int hb = 0; hb < 2; ++hb) {
            const int n = 32 * (kPieces * hb + (stage >> 1));
            const uint4 y = here.query[0][0][n + lane];
            const uint2 rest = low[n];  // through the L1: a set needs its queries again in every round
            multiply_half(s_low[stage & 1][hb], y0.x, y1.x, y0.y, y1.y, decode_e5m2x4(rest.x));
            multiply_half(s_low[stage & 1][hb], y0.z, y1.z, y0.w, y1.w, decode_e5m2x4(rest.y));
            indexer::mma_16x8x16(s[stage & 1][hb], y0.x, y1.x, y0.y, y1.y, y.x, y.y);
            indexer::mma_16x8x16(s[stage & 1][hb], y0.z, y1.z, y0.w, y1.w, y.z, y.w);
        }
        if (stage + kAhead < kStages) load_keys(stage + kAhead);
    }
    // In units of log2, so that the parts of the four warps can be added: each of them has units of its own.
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float(&c)[4] = s[i >> 1][i & 1];
        const uint2 y = s_low[i >> 1][i & 1];
        const float2 f = here.state[i & 1][t].klog;
        c[0] = fmaf(indexer::half_bits_to_float(y.x), 32.0f, c[0]) * f.x, c[1] = fmaf(indexer::half_bits_to_float(y.x >> 16), 32.0f, c[1]) * f.y;
        c[2] = fmaf(indexer::half_bits_to_float(y.y), 32.0f, c[2]) * f.x, c[3] = fmaf(indexer::half_bits_to_float(y.y >> 16), 32.0f, c[3]) * f.y;
    }

    // Values, 128 bytes of all 32 rows at a time; the first ones are on their way while the weights are computed.
    uint4 z[2][4];
    const auto load_values = [&](int chunk) {
#pragma unroll
        for (int b = 0; b < 2; ++b)
#pragma unroll
            for (int i = 0; i < 4; ++i) z[b][i] = load_piece(from_row(16 * b + 8 * (i >> 1) + 2 * t + (i & 1), 256u * side + 128u * chunk + 16u * g));  // 128 bytes for the eight quads
    };
    load_values(0);

    // Warp w adds up quarter w of the scores (batch, 8 heads): everybody sends it the three parts, then it shows the sums to the others.
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int p = 0; p < kParts; ++p) {
        const int j = (p - side - 1) & 3;  // 0 to 2: for warp p; 3: the own quarter
        const float(&c)[4] = s[p >> 1][p & 1];
        const float4 y = make_float4(c[0], c[1], c[2], c[3]);
        if (j < 3) here.part[j][lane] = y;
        else sum = y;
    }
    meet(barrier);
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const float4 y = sm.warp[(warp & ~3) + ((side - 1 - j) & 3)].part[j][lane];
        sum = make_float4(sum.x + y.x, sum.y + y.y, sum.z + y.z, sum.w + y.w);
    }
    here.full[lane] = sum;
    meet(barrier);
#pragma unroll
    for (int p = 0; p < kParts; ++p) {  // these places are written again behind the first meeting of the next round, when all have read them
        const float4 y = sm.warp[(warp & ~3) + p].full[lane];
        float(&c)[4] = s[p >> 1][p & 1];
        c[0] = y.x, c[1] = y.y, c[2] = y.z, c[3] = y.w;
    }

    // Bits 0, 8, 16, 24: the rows of this lane. As C++ this would become four masks 1 << g, 256 << g and so on, which occupy registers all the time.
    u32 sees;
    asm("shr.u32 %0, %1, %2;" : "=r"(sees) : "r"(static_cast<const volatile u32&>(here.seen)), "r"(g));
    // Weights, as powers of two relative to eref.
    uint2 w[2][2];
#pragma unroll
    for (int hb = 0; hb < 2; ++hb) {
        HeadState& state = here.state[hb][t];
        float eref[2] = {state.eref.x, state.eref.y}, l[2] = {here.sum[hb][lane].x, here.sum[hb][lane].y};
        float y[2][2][2], mx[2] = {-INFINITY, -INFINITY}, alpha[2] = {1.0f, 1.0f};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int b = 0; b < 2; ++b)
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    y[b][i][h] = (sees >> (16 * b + 8 * i)) & 1u ? s[b][hb][2 * i + h] : -INFINITY;
                    mx[h] = fmaxf(mx[h], y[b][i][h]);
                }
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xFFFFFFFFu, mx[h], o));
            if (mx[h] > eref[h]) {  // rare after the first rounds
                const float to = ceilf(mx[h]);
                alpha[h] = to - eref[h] > 120.0f ? 0.0f : ex2(eref[h] - to);
                eref[h] = to;
                l[h] *= alpha[h];
            }
        }
        if (__any_sync(0xFFFFFFFFu, alpha[0] != 1.0f || alpha[1] != 1.0f)) {
#pragma unroll
            for (int c = 0; c < 8; ++c)
#pragma unroll
                for (int k = 0; k < 4; ++k) acc[hb][c][k] *= alpha[k & 1];
        }
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            u32 have[2], got[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float w0 = ex2(y[b][0][h] - eref[h] + kLift), w1 = ex2(y[b][1][h] - eref[h] + kLift);  // rows g and g + 8
                have[h] = to_half2(w0, w1);
                const float r0 = indexer::half_bits_to_float(have[h]), r1 = indexer::half_bits_to_float(have[h] >> 16);
                l[h] += G::EXACT ? w0 : r0;
                l[h] += G::EXACT ? w1 : r1;
                // Everybody read the parts of the scores before the second meeting, so their place is free until the next round. The rests take it as they are and are put in
                // order after the weights: here every register is taken.
                if constexpr (G::EXACT) reinterpret_cast<u32*>(&here.part[1 + hb][lane])[2 * b + h] = to_half2(w0 - r0, w1 - r1);
            }
            // This lane needs head g for the rows 2 t, 2 t + 1 and those + 8.
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int from = 4 * (2 * t + i) + (g >> 1);
                const u32 p0 = __shfl_sync(0xFFFFFFFFu, have[0], from), p1 = __shfl_sync(0xFFFFFFFFu, have[1], from);
                got[i] = (g & 1) ? p1 : p0;
            }
            w[b][hb] = make_uint2(__byte_perm(got[0], got[1], 0x5410), __byte_perm(got[0], got[1], 0x7632));
        }
        __syncwarp();  // all lanes have read the old values
        if (g == 0) state.eref = make_float2(eref[0], eref[1]);
        here.sum[hb][lane] = make_float2(l[0], l[1]);
    }

    if constexpr (G::EXACT) {  // the rest of the weights of head g for the rows 2 t, 2 t + 1 and those + 8, as E5M2
        __syncwarp();
#pragma unroll
        for (int hb = 0; hb < 2; ++hb)
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const auto rest = [&](int i) { return reinterpret_cast<const u32*>(&here.part[1 + hb][4 * (2 * t + i) + (g >> 1)])[2 * b + (g & 1)]; };
                const u32 r0 = rest(0), r1 = rest(1);
                reinterpret_cast<u32*>(&here.part[0][lane])[2 * hb + b] = half4_to_e5m2x4(__byte_perm(r0, r1, 0x5410), __byte_perm(r0, r1, 0x7632));
            }
    }
    // Values times weights.
#pragma unroll
    for (int chunk = 0; chunk < 2; ++chunk) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            u32 coarse[4];  // the values of all 32 rows in E4M3
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const auto word = [&](int j) { return i == 0 ? z[b][j].x : i == 1 ? z[b][j].y : i == 2 ? z[b][j].z : z[b][j].w; };
                const u32 v[4] = {word(0), word(1), word(2), word(3)};
                const u32 a0 = __byte_perm(v[0], v[1], 0x5410), a1 = __byte_perm(v[0], v[1], 0x7632), a2 = __byte_perm(v[2], v[3], 0x5410), a3 = __byte_perm(v[2], v[3], 0x7632);
#pragma unroll
                for (int hb = 0; hb < 2; ++hb) indexer::mma_16x8x16(acc[hb][4 * chunk + i], a0, a1, a2, a3, w[b][hb].x, w[b][hb].y);
                if constexpr (G::EXACT) coarse[2 * b] = half4_to_e4m3x4(a0, a2), coarse[2 * b + 1] = half4_to_e4m3x4(a1, a3);
            }
            if constexpr (G::EXACT) {
#pragma unroll
                for (int hb = 0; hb < 2; ++hb) {
                    const uint2 low = reinterpret_cast<const uint2*>(&here.part[0][thread_again() & 31])[hb];  // not earlier: every register counts here
                    multiply_f8(acc[hb][4 * chunk + i], coarse[0], coarse[1], coarse[2], coarse[3], low.x, low.y);
                }
            }
        }
        if (chunk == 0) load_values(1);
    }
}

template <class G>
__device__ __forceinline__ void compute_group(const AttentionArgs& a, AttentionMemory<G>& sm) {
    constexpr int kEntries = G::ROUND >> G::GS;
    WarpMemory& here = sm.warp[threadIdx.x >> 5];
    if (set_of<G>(here.group, threadIdx.x >> 5) >= a.M * a.sets) return;
    start_group<G>(a, sm);
    // Fetches the entries of a round. Lane i is responsible for row i of the round.
    const auto fetch = [&](u32 round) {
        if constexpr (G::LIST) {
            const int lane = thread_again() & 31, i = static_cast<int>(round) * kEntries + (lane >> G::GS);
            if (i < here.list.y - 1) {
                // The offset belongs into the instruction: as a finished address the compiler keeps &here.entry in a register throughout, which is one too many.
                asm volatile("cp.async.ca.shared.global [%0+%2], [%1], 4;" ::"r"(static_cast<u32>(__cvta_generic_to_shared(&here)) + 4u * static_cast<u32>(lane)), "l"(a.p.index + static_cast<std::size_t>(here.list.x) * a.p.k + i), "n"(offsetof(WarpMemory, entry)) : "memory");
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
    };
    // The row of the cache, or -1: nothing, or a row behind the token.
    const auto row_of = [&](u32 round) {
        const int lane = thread_again() & 31, i = static_cast<int>(round) * kEntries + (lane >> G::GS);
        if constexpr (G::LIST) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            const int4 list = here.list;
            const int e = i < list.y - 1 ? static_cast<int>(here.entry[lane]) : i == list.y - 1 ? list.z : -1;
            const int row = e < 0 ? -1 : (e << G::GS) + (lane & ((1 << G::GS) - 1));
            return row > list.w ? -1 : row;
        } else {
            return i < here.list.y ? (here.list.z + i) & (a.rows.cap - 1) : -1;
        }
    };
    float acc[2][8][4];  // [8 heads][block of 16 columns][2 * column + h]: heads 2 t + h
#pragma unroll
    for (auto& set : acc)
#pragma unroll
        for (auto& c : set) c[0] = c[1] = c[2] = c[3] = 0.0f;
    fetch(here.round);
#pragma unroll 1
    while (here.round < here.last) {
        const int row = row_of(here.round);
        fetch(here.round + 1u);  // behind the last round: not used
        __syncwarp();
        if ((thread_again() & 31) == 0) ++here.round;
        __syncwarp();
        const u32 seen = __ballot_sync(0xFFFFFFFFu, row >= 0);
        if (seen == 0u) continue;
        const int some = __shfl_sync(0xFFFFFFFFu, row, __ffs(seen) - 1);
        if ((thread_again() & 31) == 0) here.seen = seen;  // read behind two meetings
        compute_round<G>(a, sm, acc, row < 0 ? some : row);  // rows that the token may not see: another one is loaded, with a weight of zero
    }
    __syncwarp();
    finish_group<G>(a, sm, acc);
}

template <class G>
__global__ __maxnreg__(G::REGS) void attention_kernel(AttentionArgs a) {
    extern __shared__ __align__(16) unsigned char latent_attention_smem[];
    AttentionMemory<G>& sm = *reinterpret_cast<AttentionMemory<G>*>(latent_attention_smem);
    if (threadIdx.x < 32) pdl_wait_fence_trigger();
    else pdl_wait();
    sum_groups<G>(a, sm);
    __syncthreads();
    if (threadIdx.x == 0) {
        const u32 total = sm.start[a.groups];
        sm.begin = share_start(total, blockIdx.x, a.ctas, a.share), sm.end = share_start(total, blockIdx.x + 1, a.ctas, a.share);
    }
    __syncthreads();
#pragma unroll 1
    for (int from = 0;; from = sm.warp[thread_again() >> 5].group + 1) {
        const int group = sm.range(a.groups, from).group, tid = thread_again();
        if (group < 0) break;
        if ((tid & 31) == 0) sm.warp[tid >> 5].group = group;
        __syncwarp();
        compute_group<G>(a, sm);
        __syncwarp();
    }
}

// ============================================================================
// Merge: groups that are spread over several blocks.  Grid: x = set of 16 heads, y = 8 heads and half of the 512 columns.  Block: 8 warps, one per head; lane l:
// columns 8 l to 8 l + 7 of the half
// ============================================================================
template <class G>
__global__ __maxnreg__(40) void merge_kernel(AttentionArgs a) {
    __shared__ u32 counts[2][8];
    if (threadIdx.x < 32) pdl_wait_fence_trigger();
    else pdl_wait();
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, set = blockIdx.x, of = 8 * (blockIdx.y >> 1) + warp, word = 32 * (blockIdx.y & 1) + lane, group = set / G::SETS, j = set - group * G::SETS;
    const u32 total = __ldcg(a.w.start + a.groups), lo = __ldcg(a.w.start + group), hi = __ldcg(a.w.start + group + 1);
    // Blocks whose share starts at or before lo, and before hi.
    int before = 0, inside = 0;
#pragma unroll 1
    for (int c = tid; c < a.ctas; c += 256) {
        const u32 s = share_start(total, c, a.ctas, a.share);
        before += s <= lo;
        inside += s < hi;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) before += __shfl_xor_sync(0xFFFFFFFFu, before, o), inside += __shfl_xor_sync(0xFFFFFFFFu, inside, o);
    if (lane == 0) counts[0][warp] = before, counts[1][warp] = inside;
    __syncthreads();
    before = inside = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) before += counts[0][i], inside += counts[1][i];
    const int c0 = before - 1, c1 = inside;  // parts: c0 to c1 - 1, without those that have an empty share
    if (c1 - c0 <= 1) return;                // the result is there: every token sees at least itself
    const auto slot_of = [&](int c) { return (static_cast<std::size_t>(2 * c + (c == c0 && share_start(total, c, a.ctas, a.share) != lo ? 1 : 0)) * G::SETS + j) * kSet + of; };
    const auto add = [](float4 x, float f, float4 y) { return make_float4(fmaf(f, y.x, x.x), fmaf(f, y.y, x.y), fmaf(f, y.z, x.z), fmaf(f, y.w, x.w)); };
    const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 x = zero, y = zero;
    float top = -INFINITY, den = 0.0f;
#pragma unroll 1
    for (int c = c0; c < c1; ++c) {
        if (share_start(total, c, a.ctas, a.share) == share_start(total, c + 1, a.ctas, a.share)) continue;
        const std::size_t slot = slot_of(c);
        const float2 ml = __ldcg(a.w.part_ml + slot);
        const float4 *src = reinterpret_cast<const float4*>(a.w.part + slot * kLatent) + 2 * word, u = __ldcg(src), v = __ldcg(src + 1);
        if (!(ml.y > 0.0f)) continue;
        if (ml.x > top) {
            const float f = top > ml.x - 120.0f ? ex2(top - ml.x) : 0.0f;
            x = add(zero, f, x), y = add(zero, f, y);
            den *= f;
            top = ml.x;
        }
        const float f = ex2(ml.x - top);
        x = add(x, f, u), y = add(y, f, v);
        den = fmaf(f, ml.y, den);
    }
    const int head = (set - token_of(set, a.sets) * a.sets) * kSet + of;
    const float f = rcp(den + ex2(1.44269504f * __ldcg(a.sink + head) - top));
    store_z(a.z, (static_cast<std::size_t>(set) * kSet + of) * kLatent + 8 * word, make_float4(x.x * f, x.y * f, x.z * f, x.w * f), make_float4(y.x * f, y.y * f, y.z * f, y.w * f), 1, (lane & 3) == 0);
}

}  // namespace detail

// ============================================================================
// Launch
// ============================================================================
// Everything that launch_attention() refuses, so that a caller can ask before the first launch of a chain.
template <class G>
inline bool attention_fits(const Rows& rows, int M, int heads, const Work& w, int ctas) {
    if (M < 1 || M > w.M || (heads != 16 && heads != 32 && heads != 64) || heads > w.heads || groups_of<G>(M, heads) > detail::kMaxGroups || ctas < 1 || ctas > 1024 || ctas > w.ctas) return false;
    if (static_cast<std::size_t>(rows.cap) * G::ROW_BYTES >> 32 != 0) return false;  // the kernel has 32-bit offsets
    return G::LIST || ((rows.cap & (rows.cap - 1)) == 0 && rows.cap >= kWindow + M - 1);
}
// heads: 16, 32 or 64, a part of the layer's heads or all of them; sink points to the first of these.
template <class G>
inline cudaError_t launch_attention(const Rows& rows, const Picks& p, const float* sink, float scale, int M, int heads, const Work& w, const Output& z, int ctas, cudaStream_t stream, bool pdl) {
    const int sets = heads / kSet, groups = groups_of<G>(M, heads);
    static_assert(sizeof(detail::AttentionMemory<G>) <= 101376, "more shared memory than a block may have");
    if (!attention_fits<G>(rows, M, heads, w, ctas)) return cudaErrorInvalidValue;
    const detail::AttentionArgs a{rows, p, w, sink, z, scale, M, sets, groups, ctas, ((1ull << 40) + ctas - 1) / ctas};
    const cudaError_t e = launch(detail::attention_kernel<G>, dim3(ctas), dim3(32 * G::WARPS), sizeof(detail::AttentionMemory<G>), stream, pdl, a);
    return e != cudaSuccess ? e : launch(detail::merge_kernel<G>, dim3(M * sets, 4), dim3(256), 0, stream, true, a);
}

}  // namespace strata::cuda::sm120_v3::latent_attention
