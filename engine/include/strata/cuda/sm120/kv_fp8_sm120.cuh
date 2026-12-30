#pragma once
// kv_fp8_sm120.cuh — attention over an FP8 E4M3 KV cache for sm_120a: MLA (latent 512 + rope 64) and MQA / GQA with head_dim 256.
//
//   Card card;  query_card(&card);
//   MlaCache kv{codes, scales, L};                                   // codes[L][576], scales[L]
//   MlaShape sh{M, heads};
//   launch_mla(kv, sh, q, scale, default_mla_config(card, sh, L), ws, out, stream);   // q FP32 [heads * M][576] -> out FP32 [heads * M][512]
//   GqaCache kv{k, v, ks, vs, cap, L};
//   GqaShape sh{M, heads, kv_heads};
//   launch_gqa(kv, sh, q, scale, default_gqa_config(card, sh, L), ws, out, stream);   // q FP32 [heads * M][256] -> out the same shape
//   store_fp8(x, n, dim, codes, scales, stream, pdl);                // FP32 [n][dim] -> n new cache rows
//   ws.o: workspace_floats(rows, dim, splits) floats, ws.ml: rows * splits float2.   out[r] = softmax(scale * q[r] K^T) V
//
// CACHE LAYOUT. One row of E4M3 bytes per token, in natural order, nothing interleaved, and one FP32 scale per row in a separate array:
//   value = scale[token] * e4m3(code).
//   MLA   codes[token][576]: 512 latent values, then 64 rotary-key values. One scale for the whole row.
//   GQA   k[kv_head][token][256] and v[...] in separate planes with their own scales ks / vs [kv_head][token]; `cap` = token capacity.
//         Keys and values of a token in one row work too: v = k + 256, stride = 512, and vs = ks if they share the scale.
//   Rows start at multiples of 16 bytes, scale arrays at multiples of 4. Codes 0x7F and 0xFF (NaN) must not occur in the rows that are read. A scale is
//   positive, or 0 for a row whose codes are all zero. store_fp8() uses the power of two that puts the row's largest magnitude into [232, 464), but
//   never less than 2^-126, and 1 for an all-zero row: E4M3 has the same relative precision over 15 binades, so a finer scale would not make the cache
//   more accurate.
//   VALUE ROWS THAT ARE MUCH SMALLER THAN THE OTHERS, such as attention sinks (large weight, tiny values), need a floor for their scale. A weight is
//   rounded after the multiplication with the value scale. A token whose weight * value scale is far below the largest such product in its tile of 32
//   tokens therefore drops out of the sum of the weights, and all other tokens count too much. Measured with a token that holds about half of the weight
//   and has 2^-n of the value scale of the others, largest error for values in [-1, 1]:
//     3 parts: 7e-4 at n = 16, 2.7e-3 at 18, 1.0e-2 at 20, about 0.2 from 22 on.    4 parts: 8e-4 at n = 24, about 0.2 at 30.
//   So keep every value scale at 2^-14 of the largest one in the cache or above, and encode smaller rows with that scale. This costs practically no
//   accuracy, because E4M3 itself covers about 15 binades below it. store_fp8() has no such floor. Rows that are all zero are fine.
//
// ROWS AND VISIBILITY. Query row and output row of head h, token m: row = h * M + m. (GqaShape::token_major = true: m * heads + h, the order in
//   which a GEMV writes [M][heads][256].) The cache is in chronological order and its last M rows belong to the M tokens of this step, which have
//   to be stored before the launch. Token m sees cache rows 0 .. L - M + m, its own row included, never those of later tokens. With window = W > 0
//   it sees only the last W of them; pass at least W + M - 1 rows then. For M = 1 every row counts, so the order of the rows does not matter.
//   slot != nullptr: the cache pointers are the start of the whole cache and *slot, read on the device after the PDL wait, is the row of token 0 of
//   this step. The L rows are then *slot + M - L .. *slot + M - 1; rows before 0 are skipped. This way a captured graph can advance.
//
// PRECISION. The cache goes into the FP8 tensor cores as it is. The query and the softmax weights are split into FP8 numbers that carry about 4 bits
//   each, and every part is multiplied with the same cache bytes, so the tensor-core work grows with the number of parts.
//     launch_mla<3>, launch_gqa<3>   the default: 3 parts per query value, 2 per weight.
//     launch_mla<4>, launch_gqa<4>   4 and 4 parts, for outputs that have to follow an FP32 reference through many layers. Fewer query rows per CTA.
//   The error grows with the spread of a query's scores over the tokens. Largest error for values in [-1, 1] and 4096 tokens, against exact attention
//   over the same cache, with the default: 8.3e-4 at a standard deviation of 4 and 1.0e-3 at 8; in a second test up to 1.9e-3 between 15 and 120. Two
//   query parts gave 6e-3 at 8 and are not offered. Channels that are up to 200 times larger than the others do not change that. The exception are
//   channels that give every token the same score, thousands of times larger than the spread: there the error reached about 1e-2, with 3 and with 4 parts.
//   If two tokens share the weight and have opposite values, the output nearly cancels: cosine 0.9998 with 3 parts, no loss with 4.
//   All of this is the error of the kernel. Storing the cache in FP8 instead of FP16 changes the output far more, see the handoff report.
//
// HOW IT WORKS. Tokens are cut into `splits` ranges, one CTA per range and group of query rows. A ring of 32-token tiles in shared memory is filled by
//   cp.async. Three kinds of warps work on neighbouring tiles at the same time and hand them on through named barriers:
//     score warps   query slice * key slice on the tensor cores -> partial scores
//     weight warps  fetch the tiles, add up the partial scores, softmax weights as FP8 parts. The weights are relative to the tile's own maximum, a
//                   power of two that the tensor cores apply as block scale, so that a long flat tail is not flushed.
//     value warps   weights * values on the tensor cores, each for its own columns
//   merge_kernel combines the ranges in a fixed order.
//
// PDL. Config::pdl: 0 off, 1 partial -> merge only, 2 also previous kernel -> partial. Every kernel waits before its first global load and triggers only
//   after that wait and a fence, so later kernels of the chain may read whatever was written before this operation: the query, the FP32 source of the
//   stored rows and so on (the order for "later readers" in sm120_common.cuh). The query and the newest cache row usually come from the kernel in
//   front, so these pointers must never get __restrict__.
#include "sm120_common.cuh"

namespace strata::cuda::sm120::kv {

constexpr int kLatent = 512, kRope = 64, kMlaDim = kLatent + kRope, kGqaDim = 256, kGqaDim128 = 128;
constexpr int kTile = 32;       // tokens per tile; ranges start at multiples of it
constexpr int kRing = 4;        // tiles in shared memory
constexpr int kMaxSplits = 512;

struct MlaCache {
    const std::uint8_t* kv;
    const float* scale;
    int len;
    int window = 0;
    const int* slot = nullptr;
    const int* sparse_idx = nullptr;  // optional [len] physical token indices (<0 = masked); if slot != nullptr, causal p_idx <= *slot + m
};
struct GqaCache {
    const std::uint8_t *k, *v;
    const float *ks, *vs;
    int cap, len;
    int window = 0;
    const int* slot = nullptr;
    int stride = kGqaDim;             // bytes from one token to the next in k and in v
    const int* sparse_idx = nullptr;  // optional [len] physical token indices (<0 = masked); if slot != nullptr, causal p_idx <= *slot + m
};
struct Gqa128Cache {
    const std::uint8_t *k, *v;
    const float *ks, *vs;
    int cap, len;
    int window = 0;
    const int* slot = nullptr;
    int stride = kGqaDim128;          // bytes from one token to the next in k and in v (>= 128, multiple of 16)
    const int* sparse_idx = nullptr;  // optional [len] physical token indices (<0 = masked); if slot != nullptr, causal p_idx <= *slot + m
};
struct MlaShape {
    int M, heads;
};
struct GqaShape {
    int M, heads, kv_heads;
    bool token_major = false;
};
struct Workspace {
    float* o;
    float2* ml;
};
struct Config {
    int splits = 1;
    int pdl = 0;
    bool late_trigger = false;  // the partial kernel lets its successor start after the main loop instead of at once
};

inline std::size_t workspace_floats(int rows, int dim, int splits) { return static_cast<std::size_t>(rows) * dim * splits; }

// ============================================================================
// Device helpers
// ============================================================================
namespace detail {

constexpr std::uint32_t kOne = 127u;  // E8M0 for 1.0

// RG groups of 16 query rows per CTA; PARTS FP8 numbers per query value, WP per softmax weight. A score warp has one of NS slices of the key and RS row
// groups, a value warp CB blocks of 32 columns and RV row groups. HW weight warps. At most REGS registers per thread.
template <bool MLA_, int RG_, int PARTS_, int WP_, int NS_, int RS_, int CB_, int RV_, int HW_, int REGS_, int DIM_ = kGqaDim>
struct Geo {
    static constexpr bool MLA = MLA_;
    static constexpr int RG = RG_, PARTS = PARTS_, WP = WP_, NS = NS_, RS = RS_, CB = CB_, RV = RV_, HW = HW_, REGS = REGS_, ROWS = 16 * RG;
    static constexpr int VD = MLA ? kLatent : DIM_, QD = MLA ? kMlaDim : DIM_;
    static constexpr int KB = VD / 32;                                    // 32-byte key blocks without the rope part
    static constexpr int SB = KB / NS, QB = SB + (MLA ? 1 : 0);           // blocks per slice, without and with the rope block
    static constexpr int OG = KB / CB;                                    // value warps per RV row groups
    static constexpr int SW = NS * RG / RS, OW = OG * RG / RV, WARPS = SW + OW + HW;
    static constexpr int RW = ROWS / HW, LR = 32 / RW, TL = kTile / LR;   // weights: rows per warp, lanes per row, tokens per lane
    static constexpr int QW = WARPS >= 16 ? 16 : 8;                       // warps that read the query
    static constexpr int kSide = MLA ? kRope : DIM_;
    static_assert(RG % RS == 0 && RG % RV == 0 && (!MLA || NS == 4 || NS == 8) && TL % 4 == 0 && WARPS >= QW && ROWS % QW == 0 && WARPS * REGS <= 2048, "geometry");
};
// PARTS = 3 is built for speed: as many query rows as possible share one read of the cache, with 96 registers for MLA and for more than 32 rows of GQA.
// CAPPED: at most 64 registers, with half as many rows per CTA in these two cases.
template <int PARTS, bool CAPPED>
struct Pick {
    static_assert(PARTS == 3 || PARTS == 4, "3 or 4 parts");
    static_assert(PARTS == 3 || !CAPPED, "the builds with 64 registers have 3 parts");
    using Mla = std::conditional_t<PARTS == 4, Geo<true, 1, 4, 4, 4, 1, 2, 1, 4, 128>, std::conditional_t<CAPPED, Geo<true, 1, 3, 2, 8, 1, 1, 1, 4, 64>, Geo<true, 2, 3, 2, 4, 1, 2, 2, 4, 96>>>;
    using Gqa16 = std::conditional_t<PARTS == 4, Geo<false, 1, 4, 4, 4, 1, 1, 1, 4, 128>, Geo<false, 1, 3, 2, 4, 1, 1, 1, 4, 64>>;
    using Gqa32 = std::conditional_t<PARTS == 4, Geo<false, 2, 4, 4, 4, 2, 1, 2, 4, 128>, Geo<false, 2, 3, 2, 4, 1, 1, 2, 4, 64>>;
    using Gqa64 = std::conditional_t<PARTS == 4 || CAPPED, Gqa32, Geo<false, 4, 3, 2, 2, 1, 1, 4, 4, 96>>;
    using Gqa128_16 = std::conditional_t<PARTS == 4, Geo<false, 1, 4, 4, 4, 1, 1, 1, 4, 128, kGqaDim128>, Geo<false, 1, 3, 2, 4, 1, 1, 1, 4, 64, kGqaDim128>>;
    using Gqa128_32 = std::conditional_t<PARTS == 4, Geo<false, 2, 4, 4, 4, 2, 1, 2, 4, 128, kGqaDim128>, Geo<false, 2, 3, 2, 4, 1, 1, 2, 4, 64, kGqaDim128>>;
    using Gqa128_64 = std::conditional_t<PARTS == 4 || CAPPED, Gqa128_32, Geo<false, 4, 3, 2, 2, 1, 1, 4, 4, 96, kGqaDim128>>;
};
template <class G>
struct Smem {
    struct Tile {
        std::uint8_t key[kTile][G::VD];
        std::uint8_t side[kTile][G::kSide];  // MLA: rotary keys, GQA: values
        float s[2][kTile];                   // key and value scales
    };
    Tile ring[kRing];                        // the FP8 query is staged in tiles 2 and 3, and in part and p, until the score warps have taken it
    float part[G::NS][G::ROWS][kTile];
    uint4 p[2][G::WP][G::RG][8][kTile / 8];  // weights as finished tensor-core operands: 4 tokens of row g, of row g + 8, the next 4 of row g, of row g + 8
    float alpha[2][G::ROWS];
    std::uint32_t sb[2][G::ROWS];
    float lv[2][kTile], iv[2][kTile];        // log2 and reciprocal of the value scales
    float qs[G::ROWS];
};

constexpr std::size_t kMaxSmem = 101376;  // per CTA, measured on RTX 5090 and RTX 5060 Ti

// Named barriers between the three kinds of warps; 0 belongs to __syncthreads(). Where the producer can be one tile ahead of the consumer, tiles take
// turns with two barriers, so that no warp arrives twice before a barrier completes.
enum Signal : std::uint32_t { kReady = 1, kScored = 3, kTaken = 4, kWeights = 5, kFree = 7 };
__device__ __forceinline__ void signal(std::uint32_t id, std::uint32_t threads) { asm volatile("barrier.cta.arrive %0, %1;" ::"r"(id), "r"(threads) : "memory"); }
__device__ __forceinline__ void await(std::uint32_t id, std::uint32_t threads) { asm volatile("barrier.cta.sync %0, %1;" ::"r"(id), "r"(threads) : "memory"); }
__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool ok) {  // !ok: 16 zero bytes, src is not read
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(static_cast<std::uint32_t>(__cvta_generic_to_shared(dst))), "l"(src), "r"(ok ? 16 : 0)
                 : "memory");
}
__device__ __forceinline__ void cp_async4(void* dst, const void* src, bool ok) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(static_cast<std::uint32_t>(__cvta_generic_to_shared(dst))), "l"(src), "r"(ok ? 4 : 0)
                 : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}

// C[16 x 8] += (sa * A[16 x 32]) * B[32 x 8]. a: words 0 and 1 of row g in a[0], a[2], of row g + 8 in a[1], a[3]. The order of the 32 inner
// elements is free as long as A and B agree: lane t of a quad holds elements 8 t .. 8 t + 7. sa: lane 0 of the quad gives the E8M0 scale of row g,
// lane 1 that of row g + 8.
__device__ __forceinline__ void mma_fp8(float (&c)[4], const std::uint32_t (&a)[4], uint2 b, std::uint32_t sa) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y), "r"(sa), "r"(kOne));
}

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

// Nearest E4M3 value of r as FP32, for |r| < 464: rounds to 4 significant bits, or to multiples of 2^-9 below 2^-6.
__device__ __forceinline__ float round_fp8(float r) {
    const float s = fmaxf(fabsf(r) * 1048576.0f, 24576.0f);
    return (r + s) - s;
}
// Two FP32 values to two E4M3 bytes, a in the low byte. Rounds to nearest even; exact for the results of round_fp8().
__device__ __forceinline__ std::uint32_t to_fp8x2(float a, float b) {
    std::uint16_t h;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(h) : "f"(b), "f"(a));
    return h;
}
__device__ __forceinline__ std::uint32_t to_fp8x4(float a, float b, float c, float d) { return to_fp8x2(a, b) | to_fp8x2(c, d) << 16; }

// Exponent field of the power of two s with amax / s in [232, 464). 464 is where rounding to 448, the largest E4M3 value, ends.
__device__ __forceinline__ std::uint32_t scale_field(float amax) {
    const std::uint32_t b = __float_as_uint(amax);
    if (b == 0u) return 127u;
    const std::uint32_t e = (b + 0x00180000u) >> 23;
    return e > 9u ? e - 8u : 1u;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    return v;
}

// Blocks of 32 bytes are permuted inside each 128 bytes of a tile row, so that both the key loads (8 consecutive tokens, one block) and the value
// loads (tokens i, i + 8, i + 16, i + 24, one block) spread over all shared-memory banks. swizzle(a ^ b) = swizzle(a) ^ swizzle(b): the kernels split off
// the part that is known at compile time, which leaves four addresses per tile instead of 16.
__host__ __device__ __forceinline__ constexpr int swizzle(int tok) { return (tok ^ (tok >> 3)) & 3; }

// Rows and columns: bytes of 4 tokens x 4 columns to 4 columns x 4 tokens.
__device__ __forceinline__ void transpose4(const std::uint32_t* x, std::uint32_t (&y)[4]) {
    const std::uint32_t a = __byte_perm(x[0], x[1], 0x5140), b = __byte_perm(x[0], x[1], 0x7362);
    const std::uint32_t c = __byte_perm(x[2], x[3], 0x5140), d = __byte_perm(x[2], x[3], 0x7362);
    y[0] = __byte_perm(a, c, 0x5410);
    y[1] = __byte_perm(a, c, 0x7632);
    y[2] = __byte_perm(b, d, 0x5410);
    y[3] = __byte_perm(b, d, 0x7632);
}

// The thread index id < 1024 in a form that neither compiler stage can see to be the same in every pass t of a loop. Addresses derived from it are
// computed again in each pass instead of being kept in registers, 8 to 34 of them per warp.
__device__ __forceinline__ int recompute(int id, int t) {
    int v = id + (t << 10);
    asm volatile("" : "+r"(v));
    return v & 1023;
}

struct PartialArgs {
    const std::uint8_t *k, *v;
    const float *ks, *vs, *q;
    float* o;
    float2* ml;
    const int* slot;
    const int* sparse_idx;
    std::size_t cap, stride;
    int len, window, splits, tiles_each, tiles_extra;  // range s has tiles_each tiles, the first tiles_extra ranges one more
    int M, heads, ratio, rows;                         // rows = ratio * M query rows attend to one KV head
    std::uint32_t div_m;                               // ceil(2^16 / M): j / M = j * div_m >> 16 for j * M < 2^16
    float scale;
    bool late_trigger, token_major;
};

// ============================================================================
// Partial attention over one range of tokens
// ============================================================================
// Grid: x = group of G::ROWS query rows, y = KV head, z = range.
template <class G, bool SPARSE = false>
__global__ __maxnreg__(G::REGS) void partial_kernel(PartialArgs a) {
    constexpr int PARTS = G::PARTS, RS = G::RS;
    constexpr std::uint32_t kScoreWeight = 32 * (G::SW + G::HW), kWeightValue = 32 * (G::HW + G::OW);  // threads that share a barrier
    static_assert(sizeof(Smem<G>) <= kMaxSmem, "too much shared memory");
    extern __shared__ __align__(16) char kv_partial_smem[];
    Smem<G>& sm = *reinterpret_cast<Smem<G>*>(kv_partial_smem);
    using Tile = typename Smem<G>::Tile;
    pdl_wait();  // fence and trigger: the first value warp or, with late_trigger, the first weight warp

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const bool scores = warp < G::SW, values = !scores && warp < G::SW + G::OW, weights = !scores && !values;
    const int split = blockIdx.z;
    const int tiles = a.tiles_each + (split < a.tiles_extra ? 1 : 0);
    const int beg = (split * a.tiles_each + min(split, a.tiles_extra)) * kTile, end = min(beg + tiles * kTile, a.len);
    const int first = SPARSE ? 0 : (a.slot != nullptr ? *a.slot + a.M - a.len : 0);  // cache row of token 0 of [0, len)
    const std::int64_t head_base = static_cast<std::int64_t>(blockIdx.y * a.cap);
    const std::int64_t head_row = head_base + first;

    // Row of q and out that belongs to row r of this CTA, or -1.
    const auto global_row = [&](int r) -> int {
        const int j = blockIdx.x * G::ROWS + r;
        if (j >= a.rows) return -1;
        if (!a.token_major) return blockIdx.y * a.rows + j;
        const int h = static_cast<int>(j * a.div_m >> 16);
        return (j - h * a.M) * a.heads + blockIdx.y * a.ratio + h;
    };

    // Weight warps: start the copy of tile t of the range, 16 bytes per thread and copy, 512 consecutive bytes per warp.
    const auto fetch = [&](int t) {
        if (t < tiles) {
            Tile& dst = sm.ring[t & (kRing - 1)];
            const int id = tid - 32 * (G::SW + G::OW), tok0 = beg + t * kTile;
            constexpr int kBlocks = G::VD / 16;                               // 16-byte chunks per row: 32 (MLA), 16 (D=256), 8 (D=128)
            constexpr int kRowStep = (32 * G::HW) / kBlocks;                  // rows covered per pass: 4 (MLA), 8 (D=256), 16 (D=128)
            constexpr int kKvPasses = kTile / kRowStep;                       // passes for K (and for V in GQA): 8 (MLA), 4 (D=256), 2 (D=128)
            constexpr int kTotalPasses = G::MLA ? kKvPasses : 2 * kKvPasses;
            const std::int64_t stride = G::MLA ? static_cast<std::int64_t>(kMlaDim) : static_cast<std::int64_t>(a.stride);
            {
                const int r0 = id / kBlocks, c = id % kBlocks, block = (c >> 1) ^ swizzle(r0);
#pragma unroll
                for (int i = 0; i < kTotalPasses; ++i) {
                    const int step = (kRowStep * i) & 31;
                    const bool value = !G::MLA && i >= kKvPasses;
                    const int tok = tok0 + r0 + step;
                    std::uint8_t* d = (value ? dst.side[step] : dst.key[step]) + r0 * G::VD + 32 * (block ^ swizzle(step)) + 16 * (c & 1);
                    if constexpr (SPARSE) {
                        const int p_idx = tok < end ? a.sparse_idx[tok] : -1;
                        const bool ok = p_idx >= 0;
                        cp_async16(d, (value ? a.v : a.k) + (head_base + (ok ? p_idx : 0)) * stride + 16 * c, ok);
                    } else {
                        const bool ok = tok < end && first + tok >= 0;
                        cp_async16(d, (value ? a.v : a.k) + (head_row + tok) * stride + 16 * c, ok);
                    }
                }
            }
            if constexpr (G::MLA) {
                const int row = id >> 2, c = id & 3, tok = tok0 + row;
                if constexpr (SPARSE) {
                    const int p_idx = tok < end ? a.sparse_idx[tok] : -1;
                    const bool ok = p_idx >= 0;
                    cp_async16(dst.side[row] + 32 * ((c >> 1) ^ ((row >> 1) & 1)) + 16 * (c & 1), a.k + (head_base + (ok ? p_idx : 0)) * stride + kLatent + 16 * c, ok);
                } else {
                    cp_async16(dst.side[row] + 32 * ((c >> 1) ^ ((row >> 1) & 1)) + 16 * (c & 1), a.k + (head_row + tok) * stride + kLatent + 16 * c,
                               tok < end && first + tok >= 0);
                }
            }
            if (id < (G::MLA ? 32 : 64)) {
                const int tok = tok0 + lane;
                if constexpr (SPARSE) {
                    const int p_idx = tok < end ? a.sparse_idx[tok] : -1;
                    const bool ok = p_idx >= 0;
                    cp_async4(&dst.s[id >> 5][lane], (id >> 5 ? a.vs : a.ks) + head_base + (ok ? p_idx : 0), ok);
                } else {
                    cp_async4(&dst.s[id >> 5][lane], (id >> 5 ? a.vs : a.ks) + head_row + tok, tok < end && first + tok >= 0);
                }
            }
        }
        cp_async_commit();
    };
    if (weights) {
        fetch(0);
        fetch(1);
    }

    // Query: 16 warps read whole rows, scale them to the E4M3 range and store them as FP8 parts where nothing else is kept yet.
    std::uint8_t(&q8)[PARTS][G::ROWS][G::QD] = *reinterpret_cast<std::uint8_t(*)[PARTS][G::ROWS][G::QD]>(&sm.ring[2]);
    static_assert(sizeof(q8) <= 2 * sizeof(Tile) + sizeof(sm.part) + sizeof(sm.p), "room for the FP8 query");
    if (warp < G::QW) {
        constexpr int kRows = G::ROWS / G::QW, kWords = G::QD / 64;
        float2 x[kRows][kWords];
#pragma unroll
        for (int i = 0; i < kRows; ++i) {
            const int row = global_row(warp * kRows + i);
            const float2* src = reinterpret_cast<const float2*>(a.q + static_cast<std::size_t>(row < 0 ? 0 : row) * G::QD) + lane;
#pragma unroll
            for (int j = 0; j < kWords; ++j) x[i][j] = row < 0 ? make_float2(0.0f, 0.0f) : src[32 * j];
        }
#pragma unroll
        for (int i = 0; i < kRows; ++i) {
            const int r = warp * kRows + i;
            float mx = 0.0f;
#pragma unroll
            for (int j = 0; j < kWords; ++j) mx = fmaxf(mx, fmaxf(fabsf(x[i][j].x), fabsf(x[i][j].y)));
            const std::uint32_t f = scale_field(warp_max(mx));
            const float inv = __uint_as_float((254u - f) << 23);
            if (lane == 0) sm.qs[r] = __uint_as_float(f << 23);
#pragma unroll
            for (int j = 0; j < kWords; ++j) {
                float u = x[i][j].x * inv, v = x[i][j].y * inv;
#pragma unroll
                for (int p = 0; p < PARTS; ++p) {
                    const float fu = round_fp8(u), fv = round_fp8(v);
                    *reinterpret_cast<std::uint16_t*>(&q8[p][r][64 * j + 2 * lane]) = static_cast<std::uint16_t>(to_fp8x2(fu, fv));
                    u = (u - fu) * 16.0f;
                    v = (v - fv) * 16.0f;
                }
            }
        }
    }
    __syncthreads();

    if (scores) {
        std::uint32_t qa[PARTS][G::QB][RS][4];
        const auto slice_of = [](int id) { return id >> 5 & (G::NS - 1); };
        const auto group_of = [](int id) { return static_cast<int>((static_cast<std::uint32_t>(id) >> 5) / G::NS * RS); };
        const int g = lane >> 2, tq = lane & 3;
#pragma unroll
        for (int p = 0; p < PARTS; ++p)
#pragma unroll
            for (int b = 0; b < G::QB; ++b)
#pragma unroll
                for (int i = 0; i < RS; ++i)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int col = (b < G::SB ? 32 * (slice_of(tid) * G::SB + b) : kLatent + 32 * (slice_of(tid) & 1)) + 8 * tq;
                        const uint2 w = *reinterpret_cast<const uint2*>(&q8[p][16 * (group_of(tid) + i) + g + 8 * h][col]);
                        qa[p][b][i][h] = w.x;
                        qa[p][b][i][h + 2] = w.y;
                    }
        __syncthreads();
        for (int t = 0; t < tiles; ++t) {
            await(kReady + (t & 1), kScoreWeight);
            if (t > 0) await(kTaken, kScoreWeight);  // the partial scores of the tile before have been read
            const Tile& tile = sm.ring[t & (kRing - 1)];
            const int at = recompute(tid, t), slice = slice_of(at), rg0 = group_of(at), g = at >> 2 & 7, tq = at & 3;
            if (at < 32) {
                float vs = tile.s[G::MLA ? 0 : 1][at];
                if (!(vs > 0.0f) || !isfinite(vs)) vs = 1.0f;  // guard zero, negative, or NaN value scales
                sm.lv[t & 1][at] = lg2(vs);
                sm.iv[t & 1][at] = rcp(vs);
            }
            const int block = (slice * G::SB) ^ (g & 3);  // token row g + 8 q has block b of the slice at place block ^ b ^ q
            constexpr int J = G::NS == 8 ? 1 : 2;  // groups of 8 tokens at a time; one keeps the build with 8 slices within 64 registers
#pragma unroll
            for (int q0 = 0; q0 < 4; q0 += J) {
                float s[J][RS][4];
#pragma unroll
                for (int j = 0; j < J; ++j)
#pragma unroll
                    for (int i = 0; i < RS; ++i) s[j][i][0] = s[j][i][1] = s[j][i][2] = s[j][i][3] = 0.0f;
#pragma unroll
                for (int b = 0; b < G::SB; ++b) {
                    uint2 x[J];
#pragma unroll
                    for (int j = 0; j < J; ++j) x[j] = *reinterpret_cast<const uint2*>(tile.key[8 * (q0 + j)] + g * G::VD + 32 * (block ^ (b ^ (q0 + j))) + 8 * tq);
#pragma unroll
                    for (int p = 0; p < PARTS; ++p)
#pragma unroll
                        for (int j = 0; j < J; ++j)
#pragma unroll
                            for (int i = 0; i < RS; ++i) mma_fp8(s[j][i], qa[p][b][i], x[j], kOne - 4u * p);
                }
                if constexpr (G::MLA) {  // the 2 rope blocks x 4 groups of 8 tokens are spread evenly over the slices
                    if (q0 / J == slice >> 1) {
#pragma unroll
                        for (int j = 0; j < J; ++j) {
                            const uint2 x = *reinterpret_cast<const uint2*>(tile.side[8 * (q0 + j)] + g * kRope + 32 * ((slice ^ (g >> 1)) & 1) + 8 * tq);
#pragma unroll
                            for (int p = 0; p < PARTS; ++p)
#pragma unroll
                                for (int i = 0; i < RS; ++i) mma_fp8(s[j][i], qa[p][G::SB][i], x, kOne - 4u * p);
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < J; ++j)
#pragma unroll
                    for (int i = 0; i < RS; ++i)
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            // row r keeps token tok at place tok ^ (r & 3) * 8
                            *reinterpret_cast<float2*>(&sm.part[slice][16 * (rg0 + i) + g + 8 * h][8 * ((g & 3) ^ (q0 + j)) + 2 * tq]) = make_float2(s[j][i][2 * h], s[j][i][2 * h + 1]);
                        }
            }
            signal(kScored, kScoreWeight);
        }
        if (tiles > 0) await(kTaken, kScoreWeight);
    } else if (weights) {
        __syncthreads();
        fetch(2);
        fetch(3);
        // One row per group of LR lanes. Sums are kept in units of 2^eref.
        const int hw = warp - G::SW - G::OW, my_row = hw * G::RW + lane / G::LR, t0 = (lane & (G::LR - 1)) * G::TL;
        const int my_j = blockIdx.x * G::ROWS + my_row, my_m = my_j - static_cast<int>(my_j * a.div_m >> 16) * a.M;
        const int see_end = a.len - (a.M - 1 - my_m), see_beg = max(a.window > 0 ? see_end - a.window : 0, -first);  // tokens this row may look at
        const float to_log2 = 1.44269504f * a.scale * sm.qs[my_row];
        float eref = -1e9f, l = 0.0f;
        cp_async_wait<kRing - 1>();
        if (tiles > 0) signal(kReady, kScoreWeight);
        for (int t = 0; t < tiles; ++t) {
            // Announce the next tile first: the score warps then work on it while this warp computes the weights of tile t.
            if (t == 0) cp_async_wait<kRing - 2>();
            else cp_async_wait<kRing - 3>();
            if (t + 1 < tiles) signal(kReady + ((t + 1) & 1), kScoreWeight);
            await(kScored, kScoreWeight);
            float y[G::TL];
#pragma unroll
            for (int k = 0; k < G::TL; k += 4) {
                const int at = (t0 + k) ^ ((my_row & 3) << 3);
                float4 x = *reinterpret_cast<const float4*>(&sm.part[0][my_row][at]);
#pragma unroll
                for (int s = 1; s < G::NS; ++s) {
                    const float4 z = *reinterpret_cast<const float4*>(&sm.part[s][my_row][at]);
                    x.x += z.x;
                    x.y += z.y;
                    x.z += z.z;
                    x.w += z.w;
                }
                y[k] = x.x;
                y[k + 1] = x.y;
                y[k + 2] = x.z;
                y[k + 3] = x.w;
            }
            signal(kTaken, kScoreWeight);

            const int buf = t & 1, tok0 = beg + t * kTile + t0;
            float mx = -1e8f;
            const int sparse_max_pos = (SPARSE && a.slot != nullptr) ? (*a.slot + my_m) : 0x7FFFFFFF;
#pragma unroll
            for (int k = 0; k < G::TL; ++k) {
                bool ok;
                if constexpr (SPARSE) {
                    const int p_idx = tok0 + k < a.len ? a.sparse_idx[tok0 + k] : -1;
                    ok = p_idx >= 0 && p_idx <= sparse_max_pos;
                } else {
                    ok = tok0 + k >= see_beg && tok0 + k < see_end;
                }
                const float ks = sm.ring[t & (kRing - 1)].s[0][t0 + k];
                y[k] = (ok && isfinite(ks)) ? fmaf(y[k], to_log2 * ks, sm.lv[buf][t0 + k]) : -INFINITY;
                mx = fmaxf(mx, y[k]);
            }
#pragma unroll
            for (int o = G::LR / 2; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
            const float top = ceilf(mx);
            float d = top - eref, alpha = 1.0f;
            if (d > 32.0f) {  // rare after the first tile
                alpha = d > 120.0f ? 0.0f : ex2(-d);
                l *= alpha;
                eref = top;
                d = 0.0f;
            }
            // Weights are at most 128 = 2^7, so the tile's unit is 2^(d - 7).
            const std::uint32_t sb = __float_as_uint(fmaxf(d, -100.0f) + (120.0f + kRoundBias)) & 0xFFu;
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < G::TL; k += 4) {
                const float4 iv4 = *reinterpret_cast<const float4*>(&sm.iv[buf][t0 + k]);
                const float iv[4] = {iv4.x, iv4.y, iv4.z, iv4.w};
                float u[4], f[4], total[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int i = 0; i < 4; ++i) u[i] = ex2(y[k + i] - top + 7.0f);
#pragma unroll
                for (int p = 0; p < G::WP; ++p) {
                    const float unit = __uint_as_float((127u - 4u * p) << 23);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        f[i] = round_fp8(u[i]);
                        u[i] = (u[i] - f[i]) * 16.0f;
                        total[i] = fmaf(f[i], unit, total[i]);
                    }
                    reinterpret_cast<std::uint32_t*>(&sm.p[buf][p][my_row >> 4][my_row & 7][(t0 + k) >> 3])[((t0 + k) >> 1 & 2) + (my_row >> 3 & 1)] = to_fp8x4(f[0], f[1], f[2], f[3]);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    if (total[i] != 0.0f) sum = fmaf(total[i], iv[i], sum);  // tokens out of sight have weight 0, whatever their scale is
            }
            l = fmaf(sum, __uint_as_float(sb << 23), l);
            if ((lane & (G::LR - 1)) == 0) {
                sm.alpha[buf][my_row] = alpha;
                sm.sb[buf][my_row] = sb;
            }
            signal(kWeights + buf, kWeightValue);
            if (t > 0) {  // the value warps are done with tile t - 1: its slot takes tile t + 3
                await(kFree + (buf ^ 1), kWeightValue);
                fetch(t + kRing - 1);
            }
        }
        if (tiles > 0) await(kFree + ((tiles - 1) & 1), kWeightValue);
#pragma unroll
        for (int o = G::LR / 2; o > 0; o >>= 1) l += __shfl_xor_sync(0xFFFFFFFFu, l, o);
        const int row = global_row(my_row);
        if ((lane & (G::LR - 1)) == 0 && row >= 0) a.ml[static_cast<std::size_t>(row) * a.splits + split] = make_float2(eref, l);
        if (a.late_trigger && hw == 0) {  // its loads are complete by now, so the fence is cheap here too
            __threadfence();
            pdl_trigger();
        }
    } else {
        __syncthreads();
        if (!a.late_trigger && warp == G::SW) {  // no loads under way that the fence would wait for, and nothing to do until the first weights arrive
            __threadfence();
            pdl_trigger();
        }
        constexpr int RV = G::RV;
        const auto block_of = [](int id) { return static_cast<int>(static_cast<std::uint32_t>(id - 32 * G::SW) / 32 % G::OG * G::CB); };
        const auto group_of = [](int id) { return static_cast<int>(static_cast<std::uint32_t>(id - 32 * G::SW) / 32 / G::OG * RV); };
        float acc[4 * G::CB][RV][4];
#pragma unroll
        for (int c = 0; c < 4 * G::CB; ++c)
#pragma unroll
            for (int i = 0; i < RV; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[c][i][j] = 0.0f;
        for (int t = 0; t < tiles; ++t) {
            const int buf = t & 1;
            const Tile& tile = sm.ring[t & (kRing - 1)];

            await(kWeights + buf, kWeightValue);
            const int at = recompute(tid, t), block0 = block_of(at), group0 = group_of(at), g = at >> 2 & 7, tq = at & 3;
#pragma unroll
            for (int i = 0; i < RV; ++i) {  // a new unit for the sums: rare after the first tile
                const float a0 = sm.alpha[buf][16 * (group0 + i) + g], a1 = sm.alpha[buf][16 * (group0 + i) + g + 8];
                if (a0 != 1.0f || a1 != 1.0f) {
#pragma unroll
                    for (int c = 0; c < 4 * G::CB; ++c) {
                        acc[c][i][0] *= a0;
                        acc[c][i][1] *= a0;
                        acc[c][i][2] *= a1;
                        acc[c][i][3] *= a1;
                    }
                }
            }
            uint2 y[G::CB][4];
#pragma unroll
            for (int c = 0; c < G::CB; ++c) {
                std::uint32_t x[8], lo[4], hi[4];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const std::uint8_t* row = (G::MLA ? tile.key[i] : tile.side[i]) + 8 * tq * G::VD;
                    x[i] = *reinterpret_cast<const std::uint32_t*>(row + 32 * ((block0 ^ tq) ^ (c ^ (i & 3))) + 4 * g);
                }
                transpose4(x, lo);
                transpose4(x + 4, hi);
#pragma unroll
                for (int j = 0; j < 4; ++j) y[c][j] = make_uint2(lo[j], hi[j]);
            }
#pragma unroll
            for (int i = 0; i < RV; ++i) {
                const std::uint32_t sb = sm.sb[buf][16 * (group0 + i) + g + 8 * (tq & 1)];

#pragma unroll
                for (int p = 0; p < G::WP; ++p) {
                    const uint4 w = sm.p[buf][p][group0 + i][g][tq];
                    const std::uint32_t pa[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
                    for (int c = 0; c < G::CB; ++c)
#pragma unroll
                        for (int j = 0; j < 4; ++j) mma_fp8(acc[4 * c + j][i], pa, y[c][j], sb - 4u * p);
                }
            }
            signal(kFree + buf, kWeightValue);
        }
        const int at = recompute(tid, tiles), block0 = block_of(at), group0 = group_of(at), g = at >> 2 & 7, tq = at & 3;
#pragma unroll
        for (int i = 0; i < RV; ++i) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = global_row(16 * (group0 + i) + g + 8 * h);
                if (row < 0) continue;
                float* dst = a.o + (static_cast<std::size_t>(row) * a.splits + split) * G::VD;
#pragma unroll
                for (int c = 0; c < G::CB; ++c)
#pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        *reinterpret_cast<float4*>(dst + 32 * (block0 + c) + 4 * (2 * tq + n)) =
                            make_float4(acc[4 * c][i][2 * h + n], acc[4 * c + 1][i][2 * h + n], acc[4 * c + 2][i][2 * h + n], acc[4 * c + 3][i][2 * h + n]);
                    }
            }
        }
    }
}

// ============================================================================
// Merge: out[row] = sum_s 2^(e_s - e) O_s / sum_s 2^(e_s - e) l_s, always in the same order
// ============================================================================
// Grid: x = 128 columns, y = row. Block: parts * 128 threads, of which every 128 take each parts-th range.
template <int parts>
__global__ void merge_kernel(const float* o, const float2* ml, float* out, int dim, int splits) {
    constexpr int warps = 4 * parts, threads = 128 * parts;
    __shared__ float e[kMaxSplits], l[kMaxSplits], red[2][warps], sums[parts][128];
    if (threadIdx.x < 32) pdl_wait_fence_trigger();
    else pdl_wait();
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, part = tid >> 7;
    const std::size_t row = blockIdx.y;
    ml += row * splits;
    float mx = -INFINITY;
    for (int s = tid; s < splits; s += threads) {
        const float2 x = ml[s];
        e[s] = x.x;
        l[s] = x.y;
        mx = fmaxf(mx, x.x);
    }
    mx = warp_max(mx);
    if (lane == 0) red[0][warp] = mx;
    __syncthreads();
    for (int w = 0; w < warps; ++w) mx = fmaxf(mx, red[0][w]);
    float den = 0.0f;
    for (int s = tid; s < splits; s += threads) {
        const float c = l[s] > 0.0f ? ex2(e[s] - mx) : 0.0f;
        e[s] = c;
        den = fmaf(c, l[s], den);
    }
#pragma unroll
    for (int f = 16; f > 0; f >>= 1) den += __shfl_xor_sync(0xFFFFFFFFu, den, f);
    if (lane == 0) red[1][warp] = den;
    __syncthreads();
    den = 0.0f;
    for (int w = 0; w < warps; ++w) den += red[1][w];
    constexpr int step = 16 * parts;
    const int col = blockIdx.x * 128 + (tid & 127);
    const float* src = o + row * splits * dim + col;
    float acc = 0.0f;
    int s = part;
    for (; s + step - parts < splits; s += step) {
        float x[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) x[i] = src[static_cast<std::size_t>(s + i * parts) * dim];
#pragma unroll
        for (int i = 0; i < 16; ++i) acc = fmaf(e[s + i * parts], x[i], acc);
    }
    for (; s < splits; s += parts) acc = fmaf(e[s], src[static_cast<std::size_t>(s) * dim], acc);
    if constexpr (parts > 1) {
        sums[part][tid & 127] = acc;
        __syncthreads();
        if (part > 0) return;
        for (int i = 1; i < parts; ++i) acc += sums[i][tid];
    }
    out[row * dim + col] = den > 0.0f ? acc * rcp(den) : 0.0f;
}
// ============================================================================
// FP32 rows to cache rows (Wave 0 Patch 4: integer bit-max NaN guard + V-scale floor)
// ============================================================================
// One warp per row; dim is a multiple of 4.
// Uses integer bit-max over (bits & 0x7FFFFFFF) so NaN/Inf is never dropped by fmaxf:
//   - If any element is NaN/Inf (max_bits >= 0x7F800000), sets *nonfinite_flag = 1 (if non-null) and sanitizes non-finite
//     elements to 0 so 0x7F/0xFF E4M3 NaN bytes and NaN scales can never enter the cache.
//   - If min_scale > 0 (e.g. max_v_scale * 2^-14), non-zero rows clamp their power-of-two scale upward to >= min_scale so
//     small-value attention sinks never drop out of the softmax denominator. All-zero rows keep scale = 1.0f with zero codes.
template <int = 0>  // a template, so that several translation units may include this file
__global__ void store_kernel(const float* x, std::uint8_t* codes, float* scales, int n, int dim, float min_scale, std::uint32_t* nonfinite_flag) {
    if (threadIdx.x < 32) pdl_wait_fence_trigger();
    else pdl_wait();
    const int lane = threadIdx.x & 31, words = dim / 4;
    const auto abs_bits = [](float v) -> std::uint32_t { return __float_as_uint(v) & 0x7FFFFFFFu; };
    for (int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); row < n; row += gridDim.x * (blockDim.x >> 5)) {
        const float4* src = reinterpret_cast<const float4*>(x + static_cast<std::size_t>(row) * dim);
        std::uint32_t max_all = 0u, max_fin = 0u;
        for (int i = lane; i < words; i += 32) {
            const float4 v = src[i];
            const std::uint32_t b0 = abs_bits(v.x), b1 = abs_bits(v.y), b2 = abs_bits(v.z), b3 = abs_bits(v.w);
            max_all = max(max_all, max(max(b0, b1), max(b2, b3)));
            max_fin = max(max_fin, max(max(b0 < 0x7F800000u ? b0 : 0u, b1 < 0x7F800000u ? b1 : 0u),
                                       max(b2 < 0x7F800000u ? b2 : 0u, b3 < 0x7F800000u ? b3 : 0u)));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            max_all = max(max_all, __shfl_xor_sync(0xFFFFFFFFu, max_all, o));
            max_fin = max(max_fin, __shfl_xor_sync(0xFFFFFFFFu, max_fin, o));
        }
        const bool has_nonfinite = max_all >= 0x7F800000u;
        if (has_nonfinite && lane == 0 && nonfinite_flag != nullptr) atomicOr(nonfinite_flag, 1u);
        const float amax = __uint_as_float(max_fin);
        const bool all_zero = max_fin == 0u;
        std::uint32_t f = all_zero ? 127u : scale_field(amax);
        if (!all_zero && min_scale > 0.0f && isfinite(min_scale)) {
            const std::uint32_t f_min = (__float_as_uint(min_scale) + 0x007FFFFFu) >> 23;
            const std::uint32_t clamped_min = f_min < 1u ? 1u : (f_min > 253u ? 253u : f_min);
            if (f < clamped_min) f = clamped_min;
        }
        if (f < 1u) f = 1u;
        if (f > 253u) f = 253u;
        const float inv = all_zero ? 0.0f : __uint_as_float((254u - f) << 23);
        std::uint32_t* dst = reinterpret_cast<std::uint32_t*>(codes + static_cast<std::size_t>(row) * dim);
        for (int i = lane; i < words; i += 32) {
            const float4 v = src[i];
            if (!has_nonfinite) {
                dst[i] = to_fp8x4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
            } else {
                const auto safe = [&](float u) { return (abs_bits(u) < 0x7F800000u) ? (u * inv) : 0.0f; };
                dst[i] = to_fp8x4(safe(v.x), safe(v.y), safe(v.z), safe(v.w));
            }
        }
        if (lane == 0) scales[row] = __uint_as_float(f << 23);
    }
}

inline cudaError_t launch_merge(const Workspace& ws, float* out, int rows, int dim, int splits, bool pdl, cudaStream_t stream) {
    const int parts = splits > 32 ? 4 : 1;
    return launch(parts == 4 ? merge_kernel<4> : merge_kernel<1>, dim3(dim / 128, rows), dim3(128 * parts), 0, stream, pdl, static_cast<const float*>(ws.o),
                  static_cast<const float2*>(ws.ml), out, dim, splits);
}
template <class G>
inline cudaError_t launch_partial(PartialArgs a, int kv_heads, const Config& c, cudaStream_t stream) {
    const int tiles = (a.len + kTile - 1) / kTile;
    a.rows = a.ratio * a.M;
    a.div_m = (65536u + a.M - 1) / a.M;
    a.splits = c.splits;
    a.tiles_each = tiles / c.splits;
    a.tiles_extra = tiles % c.splits;
    a.late_trigger = c.late_trigger;
    auto* kernel = a.sparse_idx != nullptr ? partial_kernel<G, true> : partial_kernel<G, false>;
    return launch(kernel, dim3((a.rows + G::ROWS - 1) / G::ROWS, kv_heads, c.splits), dim3(32 * G::WARPS), sizeof(Smem<G>), stream, c.pdl == 2, a);
}

inline bool args_ok(const Config& c, int len, int window, int M, int rows_per_kv_head, bool sparse = false) {
    return c.splits >= 1 && c.splits <= kMaxSplits && c.pdl >= 0 && c.pdl <= 2 && M >= 1 && len >= (sparse ? 1 : M) && window >= 0 && rows_per_kv_head >= 1 &&
           (rows_per_kv_head + 63) * M < 65536;
}

}  // namespace detail

// ============================================================================
// Launchers
// ============================================================================
inline cudaError_t store_fp8(const float* x, int n, int dim, std::uint8_t* codes, float* scales, cudaStream_t stream, bool pdl,
                             float min_scale = 0.0f, std::uint32_t* nonfinite_flag = nullptr) {
    if (n < 1 || dim < 4 || dim % 4 != 0) return cudaErrorInvalidValue;
    const int blocks = (n + 3) / 4;
    return launch(detail::store_kernel<0>, dim3(blocks < 2048 ? blocks : 2048), dim3(128), 0, stream, pdl, x, codes, scales, n, dim, min_scale, nonfinite_flag);
}

// Below this length MLA with 3 parts runs with 16 query rows per CTA, 64 registers and more warps: the start of a CTA then costs more than reading the
// cache twice. CAPPED = true takes that build for every length, and for GQA the one with at most 32 rows per CTA.
constexpr int kShortCache = 1024;

template <int PARTS = 3, bool CAPPED = false>
inline cudaError_t launch_mla(const MlaCache& kv, const MlaShape& sh, const float* q, float scale, const Config& c, const Workspace& ws, float* out, cudaStream_t stream) {
    const int rows = sh.M * sh.heads;
    if (!detail::args_ok(c, kv.len, kv.window, sh.M, rows, kv.sparse_idx != nullptr)) return cudaErrorInvalidValue;
    detail::PartialArgs a{};
    a.k = a.v = kv.kv;
    a.ks = a.vs = kv.scale;
    a.q = q;
    a.o = ws.o;
    a.ml = ws.ml;
    a.len = kv.len;
    a.window = kv.window;
    a.slot = kv.slot;
    a.sparse_idx = kv.sparse_idx;
    a.stride = kMlaDim;
    a.M = sh.M;
    a.heads = a.ratio = sh.heads;
    a.scale = scale;
    const cudaError_t e = PARTS == 3 && kv.len < kShortCache ? detail::launch_partial<typename detail::Pick<3, true>::Mla>(a, 1, c, stream)
                                                             : detail::launch_partial<typename detail::Pick<PARTS, CAPPED>::Mla>(a, 1, c, stream);
    return e != cudaSuccess ? e : detail::launch_merge(ws, out, rows, kLatent, c.splits, c.pdl >= 1, stream);
}

template <int PARTS = 3, bool CAPPED = false>
inline cudaError_t launch_gqa(const GqaCache& kv, const GqaShape& sh, const float* q, float scale, const Config& c, const Workspace& ws, float* out, cudaStream_t stream) {
    const bool sparse = kv.sparse_idx != nullptr;
    if (sh.kv_heads < 1 || sh.heads % sh.kv_heads != 0 || kv.cap < (sparse ? 1 : kv.len) || kv.stride < kGqaDim || kv.stride % 16 != 0) return cudaErrorInvalidValue;
    const int ratio = sh.heads / sh.kv_heads, rows = ratio * sh.M;
    if (!detail::args_ok(c, kv.len, kv.window, sh.M, rows, sparse)) return cudaErrorInvalidValue;
    detail::PartialArgs a{};
    a.k = kv.k;
    a.v = kv.v;
    a.ks = kv.ks;
    a.vs = kv.vs;
    a.q = q;
    a.o = ws.o;
    a.ml = ws.ml;
    a.cap = kv.cap;
    a.len = kv.len;
    a.window = kv.window;
    a.slot = kv.slot;
    a.sparse_idx = kv.sparse_idx;
    a.stride = kv.stride;
    a.M = sh.M;
    a.heads = sh.heads;
    a.ratio = ratio;
    a.token_major = sh.token_major;
    a.scale = scale;
    using P = detail::Pick<PARTS, CAPPED>;
    const cudaError_t e = rows <= 16   ? detail::launch_partial<typename P::Gqa16>(a, sh.kv_heads, c, stream)
                          : rows <= 32 ? detail::launch_partial<typename P::Gqa32>(a, sh.kv_heads, c, stream)
                                       : detail::launch_partial<typename P::Gqa64>(a, sh.kv_heads, c, stream);
    return e != cudaSuccess ? e : detail::launch_merge(ws, out, sh.M * sh.heads, kGqaDim, c.splits, c.pdl >= 1, stream);
}

// D = 128 GQA adapter (e.g. Muse-Glimmer 16:1 GQA: heads = 32, kv_heads = 2, head_dim = 128; supports dense, SWA window, and sparse_idx).
template <int PARTS = 3, bool CAPPED = false>
inline cudaError_t launch_gqa128(const Gqa128Cache& kv, const GqaShape& sh, const float* q, float scale, const Config& c, const Workspace& ws, float* out, cudaStream_t stream) {
    const bool sparse = kv.sparse_idx != nullptr;
    if (sh.kv_heads < 1 || sh.heads % sh.kv_heads != 0 || kv.cap < (sparse ? 1 : kv.len) || kv.stride < kGqaDim128 || kv.stride % 16 != 0) return cudaErrorInvalidValue;
    const int ratio = sh.heads / sh.kv_heads, rows = ratio * sh.M;
    if (!detail::args_ok(c, kv.len, kv.window, sh.M, rows, sparse)) return cudaErrorInvalidValue;
    detail::PartialArgs a{};
    a.k = kv.k;
    a.v = kv.v;
    a.ks = kv.ks;
    a.vs = kv.vs;
    a.q = q;
    a.o = ws.o;
    a.ml = ws.ml;
    a.cap = kv.cap;
    a.len = kv.len;
    a.window = kv.window;
    a.slot = kv.slot;
    a.sparse_idx = kv.sparse_idx;
    a.stride = kv.stride;
    a.M = sh.M;
    a.heads = sh.heads;
    a.ratio = ratio;
    a.token_major = sh.token_major;
    a.scale = scale;
    using P = detail::Pick<PARTS, CAPPED>;
    const cudaError_t e = rows <= 16   ? detail::launch_partial<typename P::Gqa128_16>(a, sh.kv_heads, c, stream)
                          : rows <= 32 ? detail::launch_partial<typename P::Gqa128_32>(a, sh.kv_heads, c, stream)
                                       : detail::launch_partial<typename P::Gqa128_64>(a, sh.kv_heads, c, stream);
    return e != cudaSuccess ? e : detail::launch_merge(ws, out, sh.M * sh.heads, kGqaDim128, c.splits, c.pdl >= 1, stream);
}

// ============================================================================
// Defaults
// ============================================================================
// One CTA fills the shared memory of an SM, so the CTAs run in waves of sm_count. In units of the time for one tile, a wave costs its tiles, `start` for
// the query, the first fetches and the results, and the traffic of the partial results, which grows with the square of the share of busy SMs and is
// worse on large chips; `share` scales it for CTAs that write less than the usual amount. The usual constants are fitted to RTX 5090 and RTX 5060 Ti, those
// for the small build of short caches to the 512-token window on seven cards with 30 to 188 SMs. The cheapest number of ranges wins.
inline int splits_for(const Card& card, int groups, int len, float share = 1.0f, float start = 6.0f) {
    const int tiles = (len + kTile - 1) / kTile, most = tiles < kMaxSplits ? tiles : kMaxSplits;
    const float traffic = share * (1.5f + card.sm_count / 38.0f);
    int best = 1;
    float least = 1e30f;
    for (int s = 1; s <= most; ++s) {
        const int waves = (groups * s + card.sm_count - 1) / card.sm_count;
        const float busy = static_cast<float>(groups * s) / (waves * card.sm_count);
        const float cost = waves * ((tiles + s - 1) / s + start + traffic * busy * busy);
        if (cost < least) {
            least = cost;
            best = s;
        }
    }
    return best;
}
// The merge kernel gains nothing from an early start behind a long partial kernel, and loses about 2% of the step on an RTX 5090.
inline bool late_for(int len) { return len >= 8192; }
inline int gqa_groups(const GqaShape& sh) {
    const int rows = sh.M * (sh.heads / sh.kv_heads), per = rows <= 16 ? 16 : rows <= 32 ? 32 : 64;
    return sh.kv_heads * ((rows + per - 1) / per);
}
inline int mla_groups(const MlaShape& sh, int len) {
    const int per = len < kShortCache ? 16 : 32;
    return (sh.M * sh.heads + per - 1) / per;
}
// Both defaults are meant for PARTS = 3.
inline Config default_mla_config(const Card& card, const MlaShape& sh, int len) {
    const bool brief = len < kShortCache;
    return {splits_for(card, mla_groups(sh, len), len, brief ? 0.64f : 1.0f, brief ? 4.0f : 6.0f), 1, late_for(len)};
}
inline Config default_gqa_config(const Card& card, const GqaShape& sh, int len) { return {splits_for(card, gqa_groups(sh), len), 1, late_for(len)}; }
inline Config default_gqa128_config(const Card& card, const GqaShape& sh, int len) { return {splits_for(card, gqa_groups(sh), len, 0.5f), 1, late_for(len)}; }

}  // namespace strata::cuda::sm120::kv
