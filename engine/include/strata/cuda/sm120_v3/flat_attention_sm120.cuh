#pragma once
// flat_attention_sm120.cuh — attention of a whole block of prompt tokens (M of 128 and more) over the cache rows that each token picked, for sm_120a.
//
//   using Shape = flat_attention::NemoChonk<Format::FP16>;          // or Qwen4<...>; Format::FP8 for E4M3 rows
//   Work w = make_work<Shape>(memory, M, ctas);                     // memory: work_bytes<Shape>(M, ctas) bytes; ctas: SMs of the card
//   launch_queries<Shape>(q, stride, M, w, stream, pdl);            // FP32 [M][16][stride] -> tensor-core operands
//   launch_attention<Shape>(Cache{k, v, ks, vs, cap}, Picks{index, count, k, first, tail}, scale, M, w, Output{out}, ctas, stream, pdl);
//   out: FP32 [M][16][256], out[m][h] = sum over the rows j of token m of softmax_j(scale * q[m][h] . k_j) v_j
//
// PICKS. index[m][0 .. count[m]) as search_index() of prefill_index_sm120.cuh writes them: entries of 2^GS rows. Tail adds the entry that holds the token
//   itself: kNone: nothing (NemoChonk); kUnfinished: if that entry is not complete yet (Qwen4); kOwn: always (Hy4.1). A token never sees a row behind its
//   own position *first + m, and such a row is never loaded: its memory may hold anything. While fewer than k entries are visible the picks are all of
//   them, so the start of a prompt is plain full attention. No entry may be in a list twice, so with kOwn the search must not offer the own entry.
// CACHE. Rows [kv_head][row][256] of keys and of values, row = absolute position. FP8: E4M3 bytes with one FP32 scale per row (store_fp8() of
//   kv_fp8_sm120.cuh); FP16: __half, ks = vs = nullptr. The rows of this block have to be stored before the launch.
// PRECISION. Keys, weights and values go into the tensor cores as FP16; E4M3 rows are decoded, which is exact. A query value is an FP16 number plus the rest as
//   an FP8 number, both times the exact key: about 14 bits together. FP16 alone would move single scores by several thousandths when the scores of a query
//   have a standard deviation of 8. Scores and results have FP32 sums. Weights are relative to a running maximum of the head, which becomes at most 2^10.
//   FP8 rows: a weight carries the scale of its value row. A row whose values are about 2^32 times smaller than those of others drops out of the denominator as
//   well, although it should count there. With large constant channels (x176, not a gated case) the error is 1.3e-2.
//   FP16 rows: the 1-norm of a key has to stay below 2^17, because its products with the rest of the query are summed up in FP16.
//
// HOW. A block is 6 neighbouring tokens with two warps each, 32 rows per round. Scores: keys [16 rows x 16] times queries [16 x 8 heads]. Values: [16 columns
//   x 16 rows] times weights [16 rows x 8 heads]. All rows go straight into registers, in the order in which the tensor cores want them. With one KV head
//   the two warps of a token split the columns of keys and values and exchange their parts of the scores; with two KV heads each warp has one of them and
//   works alone. All tokens of a block are at the same place of their lists, so that rows that several of them picked are found in the L1.
//   One block per SM; all rounds together are cut into equal shares, so a group of tokens may be spread over several blocks. merge_kernel adds those up.
// PDL. Every kernel waits before it triggers. Everything that changes from block to block is read from device memory.

#include "indexer_sm120.cuh"

namespace strata::cuda::sm120_v3::flat_attention {

using u32 = std::uint32_t;
using u64 = unsigned long long;
enum class Format : unsigned char { FP8, FP16 };
enum class Tail : unsigned char { kNone, kUnfinished, kOwn };

template <Format F_, int KV_, int GS_, int WARPS_ = 12>
struct Geo {
    static constexpr Format F = F_;
    static constexpr bool FP8 = F == Format::FP8, PAIR = KV_ == 1;  // PAIR: the two warps of a token split the columns, not the heads
    static constexpr int KV = KV_, GS = GS_, HEADS = 16, HU = HEADS / KV, D = 256, WARPS = WARPS_, TOKENS = WARPS / 2;  // tokens per block
    static constexpr int BYTES = FP8 ? 1 : 2, ROUND = 32, REGS = (2048 / WARPS) & ~7;
    static_assert(KV == 1 || KV == 2, "a warp has 8 or 16 heads of one KV head");
};
template <Format F> using NemoChonk = Geo<F, 1, 0>;
template <Format F> using Qwen4 = Geo<F, 2, 2>;

struct Picks {
    const u32* index;  // [M][k]
    const u32* count;  // [M]
    int k;
    const int* first;
    Tail tail;
};
struct Cache {
    const void *k, *v;
    const float *ks, *vs;
    std::size_t cap;  // rows per KV head
};
struct Output {
    float* out;                   // [M][16][256]
    const float* gate = nullptr;  // [M][16][gate_stride]: the result is multiplied by sigmoid(gate)
    int gate_stride = 0;
    int gate_token = 0;           // values from one token's gate to the next; 0: 16 * gate_stride
};
struct alignas(16) Query {  // 8 query rows of one token as B operands
    uint4 b[8][32];             // FP16: two tensor-core steps of 16 values
    uint2 low[8][32];           // the rest: times 2^5 in E4M3 for E4M3 rows, one step of 32 values; times 2^-5 in E5M2 for FP16 rows
    float unit[8];
};
struct Work {
    Query* query;     // [M][2]
    float* part;      // [2 * CTAs][TOKENS * 16][256]
    float2* part_ml;  // [2 * CTAs][TOKENS * 16]: log2 of the unit, sum of the weights
    u32* start;       // [groups + 1]: rounds in front of each group of tokens, from the attention kernel for the merge kernel
    int M = 0, ctas = 0, shape = 0;
};
template <class G> constexpr int groups_of(int M) { return (M + G::TOKENS - 1) / G::TOKENS; }
template <class G> inline std::size_t part_rows(int ctas) { return static_cast<std::size_t>(2 * ctas) * G::TOKENS * G::HEADS; }
// What a Work was laid out for. A launch refuses one that is too small or belongs to another shape.
template <class G> constexpr int kShapeId = ((G::D * 4 + G::KV) * 4 + G::BYTES) * 16 + G::TOKENS;
template <class G> inline std::size_t work_bytes(int M, int ctas) { return static_cast<std::size_t>(M) * 2 * sizeof(Query) + part_rows<G>(ctas) * (G::D * sizeof(float) + sizeof(float2)) + (groups_of<G>(M) + 1) * sizeof(u32); }
template <class G> inline Work make_work(void* memory, int M, int ctas) {  // 16-byte aligned memory
    Work w;
    w.query = static_cast<Query*>(memory);
    w.part = reinterpret_cast<float*>(w.query + static_cast<std::size_t>(M) * 2);
    w.part_ml = reinterpret_cast<float2*>(w.part + part_rows<G>(ctas) * G::D);
    w.start = reinterpret_cast<u32*>(w.part_ml + part_rows<G>(ctas));
    w.M = M, w.ctas = ctas, w.shape = kShapeId<G>;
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
__device__ __forceinline__ uint2 decode4(u32 v) { return make_uint2(indexer::fp8x2_to_fp16x2(v & 0xFFFFu), indexer::fp8x2_to_fp16x2(v >> 16)); }  // E4M3 to FP16, exact
// C[16 x 8] += 2^-5 * A[16 x 32] * B[32 x 8] in E4M3 with FP32 sums. Lane t of a quad has 8 of the 32 inner values: words 0 and 1 of row g in a0 and a2, of
// row g + 8 in a1 and a3. The two scale factors are biased exponents: 2^(122 - 127) and 1.
__device__ __forceinline__ void multiply_low(float (&c)[4], u32 a0, u32 a1, u32 a2, u32 a3, uint2 b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b.x), "r"(b.y), "r"(122u), "r"(127u));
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
template <bool E4M3>
__device__ __forceinline__ u32 to_fp8x4(const float* x) {
    unsigned short a, b;
    if constexpr (E4M3) {
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(a) : "f"(x[1]), "f"(x[0]));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(b) : "f"(x[3]), "f"(x[2]));
    } else {
        asm("cvt.rn.satfinite.e5m2x2.f32 %0, %1, %2;" : "=h"(a) : "f"(x[1]), "f"(x[0]));
        asm("cvt.rn.satfinite.e5m2x2.f32 %0, %1, %2;" : "=h"(b) : "f"(x[3]), "f"(x[2]));
    }
    return static_cast<u32>(a) | static_cast<u32>(b) << 16;
}
__device__ __forceinline__ void meet(u32 id) { asm volatile("barrier.cta.sync %0, 64;" ::"r"(id) : "memory"); }  // the two warps of a token
// The entry that Tail adds to token t's list, or -1.
__device__ __forceinline__ int tail_entry(Tail rule, int shift, int t) {
    if (rule == Tail::kNone) return -1;
    return rule == Tail::kUnfinished && ((t + 1) & ((1 << shift) - 1)) == 0 ? -1 : t >> shift;
}

// ============================================================================
// Queries.  Grid: token, half of the heads.  Block: 8 warps, one per head; lane l holds values 8 l ... 8 l + 7.
// ============================================================================
struct QueryArgs {
    const float* q;  // [M][16][stride]
    int stride;
    Query* query;
};
// One warp writes one query row, head g of 8. Lane l has values 8 l ... 8 l + 7.
template <class G>
__device__ __forceinline__ void write_query(Query& to, const float (&x)[8], int g, int lane) {
    float mx = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) mx = fmaxf(mx, fabsf(x[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
    // A power of two brings the largest value into [2^14, 2^15): the rest behind FP16 is then at most 8.
    const u32 e = min(max(__float_as_uint(mx) >> 23, 24u), 230u) - 14u;
    const float inv = __uint_as_float((254u - e) << 23);
    if (lane == 0) to.unit[g] = __uint_as_float(e << 23);
    constexpr float kRest = G::FP8 ? 32.0f : 1.0f / 32.0f;
    u32 half[4];
    float rest[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float u = x[2 * i] * inv, v = x[2 * i + 1] * inv;
        half[i] = to_half2(u, v);
        rest[2 * i] = (u - indexer::half_bits_to_float(half[i])) * kRest, rest[2 * i + 1] = (v - indexer::half_bits_to_float(half[i] >> 16)) * kRest;
    }
    // Quad lane t of the attention holds a 16-byte piece of a key: 8 values of FP16 rows, 16 of E4M3 rows. Its values in steps 2 i and 2 i + 1:
    const int i = G::FP8 ? 2 * (lane >> 3) + (lane & 1) : lane >> 2, t = G::FP8 ? (lane >> 1) & 3 : lane & 3;
    to.b[i][4 * g + t] = make_uint4(half[0], half[1], half[2], half[3]);
    to.low[i][4 * g + t] = make_uint2(to_fp8x4<G::FP8>(rest), to_fp8x4<G::FP8>(rest + 4));
}
template <class G>
__global__ __maxnreg__(64) void queries_kernel(QueryArgs a) {
    if (threadIdx.x < 32) pdl_wait_fence_trigger();
    else pdl_wait();
    const int m = blockIdx.x, hb = blockIdx.y, g = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float4* src = reinterpret_cast<const float4*>(a.q + (static_cast<std::size_t>(m) * G::HEADS + 8 * hb + g) * a.stride) + 2 * lane;
    const float4 y = __ldcg(src), z = __ldcg(src + 1);
    const float x[8] = {y.x, y.y, y.z, y.w, z.x, z.y, z.z, z.w};
    write_query<G>(a.query[2 * m + hb], x, g, lane);
}

// ============================================================================
// Attention
// ============================================================================
struct AttentionArgs {
    Cache kv;
    Picks p;
    Work w;
    Output o;
    float scale;
    int M, groups, ctas;
    u64 share;  // ceil(2^40 / CTAs)
};
constexpr int kMaxGroups = 1024;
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
struct alignas(16) HeadState {  // of the heads 2 t and 2 t + 1: the same for all eight quads, lanes 0 ... 3 write it
    float2 klog, eref;          // factor of the scores; log2 of the unit of the sums
};
// What a warp keeps in shared memory because it does not fit into the registers. One struct per warp, so that few addresses reach all of it.
template <class G>
struct alignas(16) WarpMemory {
    static constexpr int HB = G::PAIR ? 2 : 1;
    uint4 query[8][32];         // [8 / HB * hb + i][lane]
    uint2 low[8][32];
    float2 sum[HB][32];         // each lane's part of the denominators
    float4 part[HB][G::PAIR ? 32 : 1];  // PAIR: scores of one batch, for the other warp of the token
    HeadState state[HB][4];
    u32 entry[32];              // entries of the round to come, by asynchronous copies: on their way without occupying registers
    int4 list;                  // token, picked entries, the entry that Tail adds or -1, position
    int group;                  // where the warp is
    u32 round, last;            // the round it is in; end of its rounds in this group
    u32 head;                   // first row of its KV head
};
template <class G>
struct AttentionMemory {
    WarpMemory<G> warp[G::WARPS];
    u32 start[kMaxGroups + 1], begin, end;  // rounds in front of each group; this block's share of all rounds
    __device__ __forceinline__ Range range(int groups, int s) const {
        const volatile AttentionMemory& now = *this;
        return Walk{now.start, groups, now.begin, now.end}.range(s);
    }
};

// The thread number, read again by an instruction that the compiler may not move. From threadIdx it would compute the addresses for the start and the end of a
// group once, in front of the loop over the groups, and keep them in registers that compute_group() needs for its rounds.
__device__ __forceinline__ int thread_again() {
    int tid;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid));
    return tid;
}
// sm.start[s] = rounds in front of group s. A group has as many rounds as its longest list. All threads: thread i takes the groups i, i + 384, ... Block 0 also
// writes the table for the merge kernel, whose many blocks would otherwise all read the same counts again, from the same few places of the L2 cache.
template <class G>
__device__ __forceinline__ void sum_groups(const AttentionArgs& a, AttentionMemory<G>& sm) {
    const int tid = thread_again(), lane = tid & 31, warp = tid >> 5, first = __ldcg(a.p.first);
    u32 before = 0u;
#pragma unroll 1
    for (int i = 0; i < a.groups; i += 32 * G::WARPS) {
        const int group = i + tid;
        u32 n[G::TOKENS], most = 0u;
#pragma unroll
        for (int j = 0; j < G::TOKENS; ++j) n[j] = group * G::TOKENS + j < a.M ? __ldcg(a.p.count + group * G::TOKENS + j) : 0u;
#pragma unroll
        for (int j = 0; j < G::TOKENS; ++j) {
            const int m = group * G::TOKENS + j;
            if (m < a.M) most = max(most, n[j] + (tail_entry(a.p.tail, G::GS, first + m) >= 0 ? 1u : 0u));
        }
        const u32 rounds = ((most << G::GS) + G::ROUND - 1) / G::ROUND;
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

// Queries, scale factors and list of the warp's token.
template <class G>
__device__ __forceinline__ void start_group(const AttentionArgs& a, AttentionMemory<G>& sm) {
    constexpr int HB = G::PAIR ? 2 : 1;
    const int tid = thread_again(), lane = tid & 31, warp = tid >> 5, t = lane & 3, side = warp & 1;
    WarpMemory<G>& here = sm.warp[warp];
    const int m = here.group * G::TOKENS + (warp >> 1);
#pragma unroll
    for (int hb = 0; hb < HB; ++hb) {
        const Query& query = a.w.query[2 * m + (G::PAIR ? hb : side)];
#pragma unroll
        for (int i = 0; i < 8 / HB; ++i) {
            here.query[8 / HB * hb + i][lane] = __ldcg(&query.b[(G::PAIR ? 4 * side : 0) + i][lane]);
            here.low[8 / HB * hb + i][lane] = __ldcg(&query.low[(G::PAIR ? 4 * side : 0) + i][lane]);
        }
        const float2 unit = __ldcg(reinterpret_cast<const float2*>(query.unit) + t);
        const float f = 1.44269504f * a.scale;
        if (lane < 4) here.state[hb][t] = {make_float2(f * unit.x, f * unit.y), make_float2(-1e9f, -1e9f)};
        here.sum[hb][lane] = make_float2(0.0f, 0.0f);
    }
    if (lane == 0) {
        const int pos = __ldcg(a.p.first) + m;
        here.list = make_int4(m, static_cast<int>(__ldcg(a.p.count + m)), tail_entry(a.p.tail, G::GS, pos), pos);
        const Range r = sm.range(a.groups, here.group);
        here.round = r.from, here.last = r.to;
        here.head = G::PAIR ? 0u : side * static_cast<u32>(a.kv.cap);
    }
    __syncwarp();
}
// Writes the result of a warp, or this block's part of it.
template <class G>
__device__ __forceinline__ void finish_group(const AttentionArgs& a, AttentionMemory<G>& sm, const float (&acc)[G::PAIR ? 2 : 1][G::PAIR ? 8 : 16][4]) {
    constexpr int HB = G::PAIR ? 2 : 1, BLOCKS = 16 / HB;
    const int tid = thread_again(), lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3, side = warp & 1;
    const WarpMemory<G>& here = sm.warp[warp];
    const Range r = sm.range(a.groups, here.group);
    const int token = here.list.x;
#pragma unroll
    for (int hb = 0; hb < HB; ++hb)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const HeadState& state = here.state[hb][t];
            const float eref = h ? state.eref.y : state.eref.x;
            float den = h ? here.sum[hb][lane].y : here.sum[hb][lane].x;
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) den += __shfl_xor_sync(0xFFFFFFFFu, den, o);
            const int of = 8 * (G::PAIR ? hb : side) + 2 * t + h;
            const std::size_t at = static_cast<std::size_t>(token) * G::HEADS + of;
            float* to = a.o.out + at * G::D;
            float f = 1.0f;
            if (r.whole) {
                f = den > 0.0f ? rcp(den) : 0.0f;
            } else {
                const std::size_t slot = (static_cast<std::size_t>(2 * blockIdx.x + (r.first ? 0 : 1)) * G::TOKENS + (warp >> 1)) * G::HEADS + of;
                to = a.w.part + slot * G::D;
                if (g == 0 && !(G::PAIR && side)) a.w.part_ml[slot] = make_float2(eref, den);
            }
            // Each lane has 8 (FP16) or 16 (E4M3) columns in a row per 128 bytes of the cache row.
            constexpr int kRun = 16 / G::BYTES;
            to += (G::PAIR ? side * (G::D / 2) : 0) + kRun * g;  // one address for all eight stores: their distances are constants
#pragma unroll
            for (int c = 0; c < BLOCKS; c += 2) {  // columns 4 at a time
                const float(&c0)[4] = acc[hb][c], (&c1)[4] = acc[hb][c + 1];
                *reinterpret_cast<float4*>(to + (c / (kRun / 2)) * (8 * kRun) + 2 * (c % (kRun / 2))) = make_float4(c0[h] * f, c0[2 + h] * f, c1[h] * f, c1[2 + h] * f);
            }
        }
}

// One round: 32 rows of the warp's token, lane i has row number i; bit i of seen: the token may see it. The thread number is read again here as well: all the
// lane numbers of the shuffles would otherwise be computed in front of the loop and occupy a dozen registers for good.
template <class G>
__device__ __forceinline__ void compute_round(const AttentionArgs& a, AttentionMemory<G>& sm, float (&acc)[G::PAIR ? 2 : 1][G::PAIR ? 8 : 16][4], int row, u32 seen) {
    constexpr int HB = G::PAIR ? 2 : 1, BLOCKS = 16 / HB;  // per warp: sets of 8 heads; blocks of 16 columns
    constexpr int kRow = G::D * G::BYTES, kPart = kRow / HB;
    const int tid = thread_again(), lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3, side = warp & 1;
    const u32 barrier = 1u + (warp >> 1);
    WarpMemory<G>& here = sm.warp[warp];
    float ks_own = 1.0f, vs_own = 1.0f;
    if constexpr (G::FP8) ks_own = __ldcg(a.kv.ks + here.head + row), vs_own = __ldcg(a.kv.vs + here.head + row);
    // Offsets of 32 bits: launch_attention() checks that all keys or values together have less than 4 GB.
    const u32 at_row = (here.head + static_cast<u32>(row)) * kRow + (G::PAIR ? side * kPart : 0u);
    const auto from_row = [&](const void* p, int of, int more) { return static_cast<const char*>(p) + (__shfl_sync(0xFFFFFFFFu, at_row, of) + static_cast<u32>(more)); };

    // Scores of 32 rows. Stage: one 64-byte piece of the keys of one batch.
    constexpr int kStages = 2 * kPart / 64, kAhead = 2;
    float s[2][HB][4] = {};
    uint2 s_low[2][HB] = {};  // FP16 rows only: sums of the products with the rest of the queries, times 2^-5
    uint4 x[kAhead][2];
    const auto load_keys = [&](int stage) {
#pragma unroll
        for (int i = 0; i < 2; ++i) x[stage % kAhead][i] = load_piece(from_row(a.kv.k, 16 * (stage & 1) + 8 * i + g, 64 * (stage >> 1) + 16 * t));  // 64 bytes for a quad
    };
#pragma unroll
    for (int stage = 0; stage < kAhead; ++stage) load_keys(stage);
#pragma unroll
    for (int stage = 0; stage < kStages; ++stage) {
        const uint4 y0 = x[stage % kAhead][0], y1 = x[stage % kAhead][1];
        const u32 u0[4] = {y0.x, y0.y, y0.z, y0.w}, u1[4] = {y1.x, y1.y, y1.z, y1.w};
        constexpr int kParts = G::FP8 ? 2 : 1;
#pragma unroll
        for (int i = 0; i < kParts; ++i) {  // eight FP16 values of the rows g and g + 8
            uint2 a0, a1, b0, b1;
            if constexpr (G::FP8) a0 = decode4(u0[2 * i]), a1 = decode4(u1[2 * i]), b0 = decode4(u0[2 * i + 1]), b1 = decode4(u1[2 * i + 1]);
            else a0 = make_uint2(y0.x, y0.y), a1 = make_uint2(y1.x, y1.y), b0 = make_uint2(y0.z, y0.w), b1 = make_uint2(y1.z, y1.w);
#pragma unroll
            for (int hb = 0; hb < HB; ++hb) {
                const int n = 32 * (8 / HB * hb + kParts * (stage >> 1) + i);
                const uint4 y = here.query[0][n + lane];
                // The rest of the queries times the same keys, which have to be exact: rounded to 8 bits, a nearly constant channel would flip between two
                // levels from row to row, and its constant part of the scores would become noise.
                const uint2 rest = here.low[0][n + lane];
                if constexpr (G::FP8) {
                    multiply_low(s[stage & 1][hb], u0[2 * i], u1[2 * i], u0[2 * i + 1], u1[2 * i + 1], rest);
                } else {
                    multiply_half(s_low[stage & 1][hb], a0.x, a1.x, a0.y, a1.y, decode_e5m2x4(rest.x));
                    multiply_half(s_low[stage & 1][hb], b0.x, b1.x, b0.y, b1.y, decode_e5m2x4(rest.y));
                }
                indexer::mma_16x8x16(s[stage & 1][hb], a0.x, a1.x, a0.y, a1.y, y.x, y.y);
                indexer::mma_16x8x16(s[stage & 1][hb], b0.x, b1.x, b0.y, b1.y, y.z, y.w);
            }
        }
        if (stage + kAhead < kStages) load_keys(stage + kAhead);
    }

    if constexpr (!G::FP8) {
#pragma unroll
        for (int i = 0; i < 2 * HB; ++i) {
            float(&c)[4] = s[i / HB][i % HB];
            const uint2 y = s_low[i / HB][i % HB];
            c[0] = fmaf(indexer::half_bits_to_float(y.x), 32.0f, c[0]), c[1] = fmaf(indexer::half_bits_to_float(y.x >> 16), 32.0f, c[1]);
            c[2] = fmaf(indexer::half_bits_to_float(y.y), 32.0f, c[2]), c[3] = fmaf(indexer::half_bits_to_float(y.y >> 16), 32.0f, c[3]);
        }
    }

    // Values, 128 bytes of all 32 rows at a time; the first ones are on their way while the weights are computed.
    constexpr int kChunks = kPart / 128;
    uint4 z[2][4];
    const auto load_values = [&](int chunk) {
#pragma unroll
        for (int b = 0; b < 2; ++b)
#pragma unroll
            for (int i = 0; i < 4; ++i) z[b][i] = load_piece(from_row(a.kv.v, 16 * b + 8 * (i >> 1) + 2 * t + (i & 1), 128 * chunk + 16 * g));  // 128 bytes for the eight quads
    };
    load_values(0);

    if constexpr (G::PAIR) {
        // This warp completes batch side, the other warp the other batch: send the part of its batch, get the part of the own one, send the sums back.
        // Each place is read by its owner last, so the next round may write to it at once.
        float4 y[2];
        const auto pack = [](const float(&c)[4]) { return make_float4(c[0], c[1], c[2], c[3]); };
#pragma unroll
        for (int hb = 0; hb < 2; ++hb) here.part[hb][lane] = side == 0 ? pack(s[1][hb]) : pack(s[0][hb]);
        meet(barrier);
#pragma unroll
        for (int hb = 0; hb < 2; ++hb) {
            const float4 z = sm.warp[warp ^ 1].part[hb][lane], own = side == 0 ? pack(s[0][hb]) : pack(s[1][hb]);
            y[hb] = make_float4(own.x + z.x, own.y + z.y, own.z + z.z, own.w + z.w);
            sm.warp[warp ^ 1].part[hb][lane] = y[hb];
        }
        meet(barrier);
#pragma unroll
        for (int hb = 0; hb < 2; ++hb) {
            const float4 z = here.part[hb][lane], b0 = side == 0 ? y[hb] : z, b1 = side == 0 ? z : y[hb];
            s[0][hb][0] = b0.x, s[0][hb][1] = b0.y, s[0][hb][2] = b0.z, s[0][hb][3] = b0.w;
            s[1][hb][0] = b1.x, s[1][hb][1] = b1.y, s[1][hb][2] = b1.z, s[1][hb][3] = b1.w;
        }
    }

    // Bits 0, 8, 16, 24: the rows of this lane. As C++ this would become four masks 1 << g, 256 << g, ... that occupy registers all the time.
    u32 sees;
    asm("shr.u32 %0, %1, %2;" : "=r"(sees) : "r"(seen), "r"(g));
    // Weights, as powers of two relative to eref.
    constexpr float kLift = 10.0f;  // the largest weight of a head becomes at most 2^10
    const auto scale_of = [&](float x, int b, int i) { return G::FP8 ? __shfl_sync(0xFFFFFFFFu, x, 16 * b + 8 * i + g) : 1.0f; };
    uint2 w[2][HB];
#pragma unroll
    for (int hb = 0; hb < HB; ++hb) {
        HeadState& state = here.state[hb][t];
        const float klog[2] = {state.klog.x, state.klog.y};
        float eref[2] = {state.eref.x, state.eref.y}, l[2] = {here.sum[hb][lane].x, here.sum[hb][lane].y};
        float y[2][2][2], mx[2] = {-INFINITY, -INFINITY}, alpha[2] = {1.0f, 1.0f};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int b = 0; b < 2; ++b)
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    // All-zero values have a scale of zero or anything else: the row still counts in the denominator.
                    const float ks = scale_of(ks_own, b, i), vs = scale_of(vs_own, b, i), z = s[b][hb][2 * i + h] * klog[h];
                    const float at = G::FP8 ? fmaf(z, ks, vs != 0.0f ? lg2(vs) : 0.0f) : z;
                    y[b][i][h] = (sees >> (16 * b + 8 * i)) & 1u ? at : -INFINITY;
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
            for (int c = 0; c < BLOCKS; ++c)
#pragma unroll
                for (int k = 0; k < 4; ++k) acc[hb][c][k] *= alpha[k & 1];
        }
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            u32 have[2], got[2];
            float iv[2] = {1.0f, 1.0f};
            if constexpr (G::FP8) {  // keep the braces: nvcc 12.8 would drop the loops behind this one, see repro_if_constexpr_unroll.cu
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const float vs = scale_of(vs_own, b, i);
                    iv[i] = vs != 0.0f ? rcp(vs) : 1.0f;
                }
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                have[h] = to_half2(ex2(y[b][0][h] - eref[h] + kLift), ex2(y[b][1][h] - eref[h] + kLift));  // rows g and g + 8
                l[h] = fmaf(indexer::half_bits_to_float(have[h]), iv[0], l[h]);
                l[h] = fmaf(indexer::half_bits_to_float(have[h] >> 16), iv[1], l[h]);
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

    // Values times weights.
#pragma unroll
    for (int chunk = 0; chunk < kChunks; ++chunk) {
        constexpr int kWide = G::FP8 ? 2 : 1;  // blocks of 16 columns per word
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const auto word = [&](int j) { return i == 0 ? z[b][j].x : i == 1 ? z[b][j].y : i == 2 ? z[b][j].z : z[b][j].w; };
                u32 v[4][kWide];  // [row][pair of columns]
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if constexpr (G::FP8) {
                        const uint2 y = decode4(word(j));
                        v[j][0] = y.x, v[j][1] = y.y;
                    } else {
                        v[j][0] = word(j);
                    }
                }
#pragma unroll
                for (int e = 0; e < kWide; ++e) {
                    const u32 a0 = __byte_perm(v[0][e], v[1][e], 0x5410), a1 = __byte_perm(v[0][e], v[1][e], 0x7632), a2 = __byte_perm(v[2][e], v[3][e], 0x5410), a3 = __byte_perm(v[2][e], v[3][e], 0x7632);
#pragma unroll
                    for (int hb = 0; hb < HB; ++hb) {
                        indexer::mma_16x8x16(acc[hb][kWide * (4 * chunk + i) + e], a0, a1, a2, a3, w[b][hb].x, w[b][hb].y);
                    }
                }
            }
        }
        if (chunk + 1 < kChunks) load_values(chunk + 1);
    }
}

template <class G>
__device__ __forceinline__ void compute_group(const AttentionArgs& a, AttentionMemory<G>& sm) {
    constexpr int kEntries = G::ROUND >> G::GS;
    WarpMemory<G>& here = sm.warp[threadIdx.x >> 5];
    if (here.group * G::TOKENS + static_cast<int>(threadIdx.x >> 6) >= a.M) return;
    start_group<G>(a, sm);
    // Fetches the entries of a round. Lane i is responsible for row i of the round.
    const auto fetch = [&](u32 round) {
        const int lane = thread_again() & 31, i = static_cast<int>(round) * kEntries + (lane >> G::GS);
        if (i < here.list.y) {
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(static_cast<u32>(__cvta_generic_to_shared(&here.entry[lane]))), "l"(a.p.index + static_cast<std::size_t>(here.list.x) * a.p.k + i) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    // The row, or -1: nothing, or a row behind the token.
    const auto row_of = [&](u32 round) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        const int4 list = here.list;
        const int lane = thread_again() & 31, i = static_cast<int>(round) * kEntries + (lane >> G::GS);
        const int e = i < list.y ? static_cast<int>(here.entry[lane]) : i == list.y ? list.z : -1;
        const int row = e < 0 ? -1 : (e << G::GS) + (lane & ((1 << G::GS) - 1));
        return row > list.w ? -1 : row;
    };
    float acc[G::PAIR ? 2 : 1][G::PAIR ? 8 : 16][4];  // [set of 8 heads][block of 16 columns][2 * column + h]: heads 2 t + h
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
        compute_round<G>(a, sm, acc, row < 0 ? some : row, seen);  // rows that the token may not see: another one is loaded, with a weight of zero
    }
    // The result, or this block's part of it.
    __syncwarp();
    finish_group<G>(a, sm, acc);
}

template <class G>
__global__ __maxnreg__(G::REGS) void attention_kernel(AttentionArgs a) {
    extern __shared__ __align__(16) unsigned char flat_attention_smem[];
    AttentionMemory<G>& sm = *reinterpret_cast<AttentionMemory<G>*>(flat_attention_smem);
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
// Merge: groups that are spread over several blocks, and the output gate.  Grid: token, half of the heads.  Block: 8 warps, one per head; lane l: columns 8 l ... 8 l + 7.
// ============================================================================
template <class G>
__global__ __maxnreg__(40) void merge_kernel(AttentionArgs a) {
    __shared__ u32 counts[2][8];
    if (threadIdx.x < 32) pdl_wait_fence_trigger();
    else pdl_wait();
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, m = blockIdx.x, of = 8 * blockIdx.y + warp, group = m / G::TOKENS, j = m - group * G::TOKENS;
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
    const int c0 = before - 1, c1 = inside;  // parts: c0 ... c1 - 1, without those that have an empty share
    const std::size_t at = static_cast<std::size_t>(m) * G::HEADS + of;
    float4* to = reinterpret_cast<float4*>(a.o.out + at * G::D) + 2 * lane;
    if (lo == hi) {  // no rows at all
        to[0] = to[1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    const bool whole = c1 - c0 <= 1;  // the result is there, only the gate is missing
    if (whole && !a.o.gate) return;
    const auto slot_of = [&](int c) { return (static_cast<std::size_t>(2 * c + (c == c0 && share_start(total, c, a.ctas, a.share) != lo ? 1 : 0)) * G::TOKENS + j) * G::HEADS + of; };
    const auto add = [](float4 x, float f, float4 y) { return make_float4(fmaf(f, y.x, x.x), fmaf(f, y.y, x.y), fmaf(f, y.z, x.z), fmaf(f, y.w, x.w)); };
    float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f), y = x;
    float top = -INFINITY, den = 0.0f;
    if (whole) x = __ldcg(to), y = __ldcg(to + 1), den = 1.0f;
#pragma unroll 1
    for (int c = c0; c < c1 && !whole; ++c) {
        if (share_start(total, c, a.ctas, a.share) == share_start(total, c + 1, a.ctas, a.share)) continue;
        const std::size_t slot = slot_of(c);
        const float2 ml = __ldcg(a.w.part_ml + slot);
        const float4 *src = reinterpret_cast<const float4*>(a.w.part + slot * G::D) + 2 * lane, u = __ldcg(src), v = __ldcg(src + 1);
        if (!(ml.y > 0.0f)) continue;
        if (ml.x > top) {
            const float f = top > ml.x - 120.0f ? ex2(top - ml.x) : 0.0f;
            const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            x = add(zero, f, x), y = add(zero, f, y);
            den *= f;
            top = ml.x;
        }
        const float f = ex2(ml.x - top);
        x = add(x, f, u), y = add(y, f, v);
        den = fmaf(f, ml.y, den);
    }
    float4 out[2] = {x, y};
    const float f = den > 0.0f ? rcp(den) : 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        float4 v = make_float4(out[i].x * f, out[i].y * f, out[i].z * f, out[i].w * f);
        if (a.o.gate) {
            const float4 z = __ldcg(reinterpret_cast<const float4*>(a.o.gate + static_cast<std::size_t>(m) * a.o.gate_token + of * a.o.gate_stride) + 2 * lane + i);
            v.x *= rcp(1.0f + expf(-z.x)), v.y *= rcp(1.0f + expf(-z.y)), v.z *= rcp(1.0f + expf(-z.z)), v.w *= rcp(1.0f + expf(-z.w));
        }
        to[i] = v;
    }
}

}  // namespace detail

// ============================================================================
// Launch
// ============================================================================
template <class G>
inline cudaError_t launch_queries(const float* q, int stride, int M, const Work& w, cudaStream_t stream, bool pdl) {
    return launch(detail::queries_kernel<G>, dim3(M, 2), dim3(256), 0, stream, pdl, detail::QueryArgs{q, stride, w.query});
}
template <class G>
inline cudaError_t launch_attention(const Cache& kv, const Picks& p, float scale, int M, const Work& w, const Output& o, int ctas, cudaStream_t stream, bool pdl) {
    const int groups = groups_of<G>(M);
    static_assert(sizeof(detail::AttentionMemory<G>) <= 101376, "more shared memory than a block may have");
    if (kv.cap * G::KV * G::D * G::BYTES >> 32 != 0) return cudaErrorInvalidValue;  // the kernel has 32-bit offsets
    if (M < 1 || groups > detail::kMaxGroups || ctas < 1 || ctas > 1024 || M > w.M || ctas > w.ctas || w.shape != kShapeId<G>) return cudaErrorInvalidValue;
    detail::AttentionArgs a{kv, p, w, o, scale, M, groups, ctas, ((1ull << 40) + ctas - 1) / ctas};
    if (o.gate_token == 0) a.o.gate_token = G::HEADS * o.gate_stride;
    const cudaError_t e = launch(detail::attention_kernel<G>, dim3(ctas), dim3(32 * G::WARPS), sizeof(detail::AttentionMemory<G>), stream, pdl, a);
    return e != cudaSuccess ? e : launch(detail::merge_kernel<G>, dim3(M, 2), dim3(256), 0, stream, true, a);
}

}  // namespace strata::cuda::sm120_v3::flat_attention
