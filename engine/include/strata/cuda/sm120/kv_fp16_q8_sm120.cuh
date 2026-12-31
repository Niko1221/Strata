#pragma once
// kv_fp16_q8_sm120.cuh — attention over an FP16 or Q8_0 KV cache for sm_120a: MLA (latent 512 + rope 64) and MQA / GQA with head_dim 256.
//
// The same calls as for the FP8 cache in kv_fp8_sm120.cuh; the type of the cache argument selects the format:
//   MlaCacheF16 kv{ptr, L};                 // FP16 [L][576]
//   MlaCacheQ8  kv{codes, scales, L};       // int8 [L][576], FP16 [L][18]
//   GqaCacheF16 kv{k, v, cap, L};           // FP16 [kv_heads][cap][256] each
//   GqaCacheQ8  kv{k, v, ks, vs, cap, L};   // int8 [kv_heads][cap][256] each, FP16 [kv_heads][cap][8] each
//   launch_mla(kv, MlaShape{M, heads}, q, scale, default_mla_config(card, kv, sh), ws, out, stream);            // q FP32 [heads * M][576] -> out FP32 [heads * M][512]
//   launch_gqa(kv, GqaShape{M, heads, kv_heads}, q, scale, default_gqa_config(card, kv, sh), ws, out, stream);  // q FP32 [heads * M][256] -> out the same shape
//   store_f16(x, n, dim, kv, stream, pdl);  store_q8(x, n, dim, codes, scales, stream, pdl);                    // FP32 [n][dim] -> n new cache rows
// Row order, causal limit, sliding window, slot, workspace and Config: see kv_fp8_sm120.cuh, they are the same.
//
// CACHE LAYOUT. Q8_0: value = scale * code, one FP16 scale per 32 codes, codes and scales in separate planes. Token rows start at multiples of 16 bytes.
//   FP16: every finite value is fine. Q8_0: scales may be negative or zero, |scale| * 127 must stay below 65504 (store_q8: |x| <= 64900).
//
// PRECISION. FP16 cache: the query is rounded to FP16 with a power-of-two unit per slice of 128 columns; the tensor cores add in FP32. As accurate as the
//   Wave-1 kernel, also with outlier channels. Q8_0: scores are exact integer sums over the blocks of 32 columns, each multiplied by its own block scale in
//   FP32; the query has 15 bits per row and block. Values are decoded to FP16. The error grows with the spread of the scores. FP16 cache,
//   MLA, no outliers: max_abs up to 1e-3 at a standard deviation of 4, 2e-3 at 8 and 1.1e-2 at 60; the Wave-1 kernel is about the same. Q8_0: at most 5e-4 up
//   to 8 without outliers. With a few nearly constant channels 50 times larger than the rest and the same score scale as for 4 and 8: FP16 1.6e-3 and 3.2e-3,
//   Q8_0 2.8e-3 and 6.4e-3. Storing the cache in Q8_0 at all costs far more than that, and this kernel cannot undo it.
//   HalfConfig::sums = Sums::kF16 (MLA with an FP16 cache only) lets the tensor cores add in FP16 within a tile, at twice their rate. It cannot overflow, but
//   it is NOT accurate enough in general, so no default chooses it: max_abs 5e-3 at a standard deviation of 4 without any outliers, and 1e-2 to 1 when a few
//   channels are 50 times larger in query and key and nearly constant over the tokens, as real models have them. Use it only for data you have checked.
//
// HOW IT WORKS. Tokens are cut into `splits` ranges, one CTA per range and group of up to 32 (MLA) or 64 (GQA) query rows, which share one read of the
//   cache. A ring of four 16-token tiles in shared memory; three kinds of warps work on neighbouring tiles and hand them on through named barriers:
//     score warps   16 query rows, a slice of 64 or 128 columns -> partial scores (Q8_0: two int8 parts of the query against the codes)
//     weight warps  fetch the tiles, add up the partial scores, softmax weights relative to the tile's own maximum
//     value warps   weights * values, 32 columns each
//   The merge kernel of kv_fp8_sm120.cuh combines the ranges.
//
// PDL as in kv_fp8_sm120.cuh: every kernel waits before its first global load and triggers after that wait and a fence, with late_trigger too. The pointers
// must never get __restrict__.

#include "kv_fp8_sm120.cuh"

namespace strata::cuda::sm120::kv {

struct MlaCacheF16 {
    const __half* kv;
    int len;
    int window = 0;
    const int* slot = nullptr;
    const int* sparse_idx = nullptr;  // optional [len] physical token indices (<0 = masked); if slot != nullptr, causal p_idx <= *slot + m
};
struct MlaCacheQ8 {
    const std::int8_t* codes;
    const __half* scales;
    int len;
    int window = 0;
    const int* slot = nullptr;
    const int* sparse_idx = nullptr;  // optional [len] physical token indices (<0 = masked); if slot != nullptr, causal p_idx <= *slot + m
};
struct GqaCacheF16 {
    const __half *k, *v;
    int cap, len;
    int window = 0;
    const int* slot = nullptr;
    const int* sparse_idx = nullptr;  // optional [len] physical token indices (<0 = masked); if slot != nullptr, causal p_idx <= *slot + m
};
struct GqaCacheQ8 {
    const std::int8_t *k, *v;
    const __half *ks, *vs;
    int cap, len;
    int window = 0;
    const int* slot = nullptr;
    const int* sparse_idx = nullptr;  // optional [len] physical token indices (<0 = masked); if slot != nullptr, causal p_idx <= *slot + m
};
// D = 128 GQA caches (e.g. Muse-Glimmer 16:1 GQA: heads = 32, kv_heads = 2, head_dim = 128; supports dense, SWA window, and sparse_idx).
struct Gqa128CacheF16 {
    const __half *k, *v;
    int cap, len;
    int window = 0;
    const int* slot = nullptr;
    const int* sparse_idx = nullptr;
};
struct Gqa128CacheQ8 {
    const std::int8_t *k, *v;
    const __half *ks, *vs;            // [kv_heads][cap][4] FP16 scales (1 per 32 values)
    int cap, len;
    int window = 0;
    const int* slot = nullptr;
    const int* sparse_idx = nullptr;
};

// How the tensor cores add up within a tile (see PRECISION above).
enum class Sums { kF16, kF32 };
struct HalfConfig : Config {
    Sums sums = Sums::kF32;
};

namespace half_detail {

constexpr int kStep = 16;   // tokens per tile; ranges start at multiples of it
constexpr int kSlots = 4;   // tiles in shared memory
constexpr int kQ8Block = 32;

// RG groups of 16 query rows per CTA. Q8: int8 cache, scores in integers. WIDE: FP32 sums in the tensor cores (always with Q8).
template <bool MLA_, int RG_, bool Q8_, bool WIDE_, int DIM_ = kGqaDim>
struct Geo {
    static constexpr bool MLA = MLA_, Q8 = Q8_, WIDE = WIDE_;
    static constexpr int RG = RG_, ROWS = 16 * RG, RS = RG >= 2 ? 2 : 1;       // row groups per value warp
    static constexpr int VD = MLA ? kLatent : DIM_, QD = MLA ? kMlaDim : DIM_, SIDE = MLA ? kRope : DIM_;
    static constexpr int SC = (!MLA && DIM_ == kGqaDim128) ? 64 : (RG >= 2 ? 128 : 64);
    static constexpr int NS = VD / SC, CG = VD / 32;                           // a score warp takes one row group and SC key columns: one of NS slices
    static constexpr int SW = NS * RG, OW = CG * RG / RS, HW = 4, WARPS = SW + OW + HW;
    static constexpr int KB = SC / 16, QB = KB + (MLA ? 1 : 0);                // blocks of 16 query columns per score warp; the last one is rotary
    static constexpr int RW = ROWS / HW, LR = 32 / RW, TL = kStep / LR;        // weights: rows per warp, lanes per row, tokens per lane
    static_assert(!MLA || NS == 4, "one rotary block for each slice");
    using Part = std::conditional_t<WIDE, float, __half>;                      // partial scores
    static_assert(RG == 1 || RG == 2 || RG == 4, "geometry");
    static_assert(TL >= 2, "geometry");
    static_assert(!Q8 || WIDE, "Q8_0 has one build");
    static constexpr int BLOCKS = QD / kQ8Block;                               // Q8_0 blocks per token
};

template <class G>
struct Smem {
    struct HalfTile {
        __half key[kStep][G::VD];
        __half side[kStep][G::SIDE];  // MLA: rotary keys, GQA: values
    };
    struct CodeTile {                 // Q8_0
        std::int8_t key[kStep][G::QD];
        std::int8_t val[G::MLA ? 1 : kStep][G::MLA ? 16 : G::VD];
        __half ks[kStep][G::BLOCKS], vs[G::MLA ? 8 : kStep][G::MLA ? 1 : G::BLOCKS];
    };
    using Tile = std::conditional_t<G::Q8, CodeTile, HalfTile>;
    Tile ring[kSlots];                      // tile t of T uses the places (T - t) mod 4 and mod 2, so that a warp can count down in one register
    typename G::Part part[2][G::NS][G::ROWS][kStep];
    __half p[2][G::ROWS][kStep];
    float unit[2][G::ROWS], alpha[2][G::ROWS];  // FP16 sums: unit < 0 means multiply the sums so far by alpha first. FP32 sums: unit is that factor
    float qs[G::NS][G::ROWS];
    float peak[G::ROWS];                    // FP32 sums: largest tile unit so far, log2
    // Q8_0: the query as unit * (128 * part 0 + part 1), one unit per block of 32 columns.
    std::int8_t q8[2][G::Q8 ? G::ROWS : 1][G::Q8 ? G::QD : 16];
    float q8_unit[G::Q8 ? G::BLOCKS : 1][G::Q8 ? G::ROWS : 1];
};

// Two barriers per hand-over, used in turns, so that no warp arrives twice before a barrier completes. 0 belongs to __syncthreads().
enum Signal : std::uint32_t { kReady = 1, kScored = 3, kTaken = 5, kWeights = 7, kFree = 9 };
__device__ __forceinline__ void signal(std::uint32_t id, std::uint32_t threads) { asm volatile("barrier.cta.arrive %0, %1;" ::"r"(id), "r"(threads) : "memory"); }
__device__ __forceinline__ void await(std::uint32_t id, std::uint32_t threads) { asm volatile("barrier.cta.sync %0, %1;" ::"r"(id), "r"(threads) : "memory"); }
__device__ __forceinline__ void copy16(void* dst, const void* src, bool ok) {  // !ok: 16 zero bytes, src is not read
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(static_cast<std::uint32_t>(__cvta_generic_to_shared(dst))), "l"(src), "r"(ok ? 16 : 0)
                 : "memory");
}
__device__ __forceinline__ void copy_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void copy_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}
// v, but the compiler cannot see that it is the same in every pass of a loop, so that addresses are not kept in registers.
__device__ __forceinline__ int again(int v) {
    asm volatile("" : "+r"(v));
    return v;
}
__device__ __forceinline__ float exp2_fast(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ __half2 as_half2(std::uint32_t x) { return *reinterpret_cast<const __half2*>(&x); }
__device__ __forceinline__ std::uint32_t bits(__half2 x) { return *reinterpret_cast<const std::uint32_t*>(&x); }
__device__ __forceinline__ float lo(std::uint32_t x) { return __half2float(__low2half(as_half2(x))); }
__device__ __forceinline__ float hi(std::uint32_t x) { return __half2float(__high2half(as_half2(x))); }

// C[16 x 8] += A[16 x 16] * B[16 x 8]. a: words 0 and 1 of row g in a[0], a[2], of row g + 8 in a[1], a[3]. The order of the 16 inner elements is free as
// long as A and B agree: lane t of a quad holds elements 4 t .. 4 t + 3. The sums of row g are the first pair of values, those of row g + 8 the second.
struct Sum16 {
    std::uint32_t w[2] = {0u, 0u};
    __device__ __forceinline__ void mma(const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                     : "+r"(w[0]), "+r"(w[1])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    }
    __device__ __forceinline__ float get(int i) const { return (i & 1) ? hi(w[i >> 1]) : lo(w[i >> 1]); }
    __device__ __forceinline__ void put(int i, __half* p) const { *reinterpret_cast<std::uint32_t*>(p) = w[i]; }  // pair i
};
struct Sum32 {
    float f[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    __device__ __forceinline__ void mma(const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(f[0]), "+f"(f[1]), "+f"(f[2]), "+f"(f[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    }
    __device__ __forceinline__ float get(int i) const { return f[i]; }
    __device__ __forceinline__ void put(int i, float* p) const { *reinterpret_cast<float2*>(p) = make_float2(f[2 * i], f[2 * i + 1]); }
};
template <bool WIDE> struct SumType { using type = Sum16; };
template <> struct SumType<true> { using type = Sum32; };

// Two int8 codes, already with their sign bit flipped, to FP16: 0x6400 | u is the FP16 number 1024 + u for u < 256, and 0xE480 is -1152.
__device__ __forceinline__ std::uint32_t decode2(std::uint32_t flipped, std::uint32_t sel, __half2 scale) {
    return bits(__hmul2(__hadd2(as_half2(__byte_perm(flipped, 0x64646464u, sel)), as_half2(0xE480E480u)), scale));
}
// C[16 x 8] += A[16 x 32] * B[32 x 8] in integers; lane t of a quad holds the inner elements 8 t .. 8 t + 7 of A and of B, otherwise like Sum16.
__device__ __forceinline__ void mma_s8(int (&c)[4], const std::uint32_t (&a)[4], const uint2& b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
}
// round(x * inv) = 128 * h + l for four values with |x * inv| <= 16256, packed into bytes.
__device__ __forceinline__ void split_q8(const float4& x, float inv, std::uint32_t& h, std::uint32_t& l) {
    const auto whole = [&](float v) { return static_cast<int>(__float_as_uint(fmaf(v, inv, 12582912.0f)) - 0x4B400000u); };
    const int a = whole(x.x), b = whole(x.y), c = whole(x.z), d = whole(x.w);
    const int ha = (a + 64) >> 7, hb = (b + 64) >> 7, hc = (c + 64) >> 7, hd = (d + 64) >> 7;
    const auto pack = [](int p, int q, int r, int s) { return __byte_perm(__byte_perm(p, q, 0x0040u), __byte_perm(r, s, 0x0040u), 0x5410u); };
    h = pack(ha, hb, hc, hd);
    l = pack(a - (ha << 7), b - (hb << 7), c - (hc << 7), d - (hd << 7));
}
// Blocks of 32 codes change places from token to token, so that score loads (8 consecutive tokens) and value loads (tokens i, i + 4, i + 8, i + 12) use all
// shared-memory banks. The rows of MLA (576 bytes) are half a bank row apart, those of GQA are not.
template <bool MLA>
__device__ __forceinline__ int key_block(int block, int tok) {
    if (!MLA) return block ^ (tok & 3);
    return block < 16 ? block ^ ((tok >> 2) & 3) : block ^ ((tok >> 2) & 1);
}
__device__ __forceinline__ int value_block(int block, int tok) { return block ^ ((tok >> 2) & 3); }
__device__ __forceinline__ void copy4(void* dst, const void* src, bool ok) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(static_cast<std::uint32_t>(__cvta_generic_to_shared(dst))), "l"(src), "r"(ok ? 4 : 0) : "memory");
}

// Blocks of 64 bytes (32 columns) change places in half of the token rows. Key loads (8 consecutive tokens, one block) and value loads (tokens i, i + 4,
// i + 8, i + 12, one block) then use all shared-memory banks.
__device__ __forceinline__ int swap_of(int tok) { return (tok >> 2) & 1; }

struct Args {
    const void *k, *v;                                 // __half or int8
    const __half *ks, *vs;                             // Q8_0 scales
    const float* q;
    float* o;
    float2* ml;
    const int* slot;
    const int* sparse_idx;
    std::size_t cap;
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
__global__ __maxnreg__(64) void half_partial_kernel(Args a) {
    using Sum = typename SumType<G::WIDE>::type;
    constexpr int RS = G::RS;
    constexpr std::uint32_t kScoreWeight = 32 * (G::SW + G::HW), kWeightValue = 32 * (G::HW + G::OW);  // threads that share a barrier
    extern __shared__ __align__(16) char half_partial_smem[];
    Smem<G>& sm = *reinterpret_cast<Smem<G>*>(half_partial_smem);
    using Tile = typename Smem<G>::Tile;
    // Wait, fence, trigger. One warp per block is enough to trigger: here a value warp, which has no loads that the fence would wait for, or, with
    // late_trigger, the first weight warp at its end.
    if (!a.late_trigger && threadIdx.x >> 5 == G::SW) pdl_wait_fence_trigger();
    else pdl_wait();

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int split = blockIdx.z, tiles = a.tiles_each + (split < a.tiles_extra ? 1 : 0);
    const auto global_row = [&](int r) -> int {  // row of q and out that belongs to row r of this CTA, or -1
        const int j = blockIdx.x * G::ROWS + r;
        if (j >= a.rows) return -1;
        if (!a.token_major) return blockIdx.y * a.rows + j;
        const int h = static_cast<int>(j * a.div_m >> 16);
        return (j - h * a.M) * a.heads + blockIdx.y * a.ratio + h;
    };

    if (G::Q8 && warp < G::SW) {  // --------------------------------------------------------------------------------- scores, Q8_0
        if constexpr (G::Q8) {
            constexpr int KB = G::SC / kQ8Block;  // blocks of 32 columns per warp; with MLA half of the warps have a rotary block for each half of the tile
            std::uint32_t qa[KB][2][4];
            {
                const int slice = warp & (G::NS - 1), rg = warp / G::NS, g = lane >> 2, tq = lane & 3;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int r = 16 * rg + g + 8 * h, row = global_row(r);
                    const float* src = a.q + static_cast<std::size_t>(row < 0 ? 0 : row) * G::QD + 8 * tq;
#pragma unroll 1
                    for (int b = 0; b < KB + (G::MLA && slice < 2 ? 1 : 0); ++b) {
                        const int block = b < KB ? KB * slice + b : 16 + slice;
                        float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f), y = x;
                        if (row >= 0) {
                            x = reinterpret_cast<const float4*>(src + kQ8Block * block)[0];
                            y = reinterpret_cast<const float4*>(src + kQ8Block * block)[1];
                        }
                        float mx = fmaxf(fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w))), fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w))));
                        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
                        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
                        const float inv = mx > 1e-30f ? 16256.0f * detail::rcp(mx) * 0.9999999f : 0.0f;
                        if (tq == 0) sm.q8_unit[block][r] = inv > 0.0f ? detail::rcp(inv) : 0.0f;
                        uint2 hi8, lo8;
                        split_q8(x, inv, hi8.x, lo8.x);
                        split_q8(y, inv, hi8.y, lo8.y);
                        *reinterpret_cast<uint2*>(&sm.q8[0][r][kQ8Block * block + 8 * tq]) = hi8;
                        *reinterpret_cast<uint2*>(&sm.q8[1][r][kQ8Block * block + 8 * tq]) = lo8;
                    }
                }
                __syncthreads();
#pragma unroll
                for (int b = 0; b < KB; ++b)
#pragma unroll
                    for (int part = 0; part < 2; ++part)
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const uint2 w = *reinterpret_cast<const uint2*>(&sm.q8[part][16 * rg + g + 8 * h][G::SC * slice + kQ8Block * b + 8 * tq]);
                            qa[b][part][h] = w.x;
                            qa[b][part][h + 2] = w.y;
                        }
            }
            __syncthreads();
            for (int left = tiles; left > 0; --left) {
                await(kReady + (left & 1), kScoreWeight);
                await(kTaken + (left & 1), kScoreWeight);
                const Tile& tile = sm.ring[left & (kSlots - 1)];
                const int at = again(tid), slice = at >> 5 & (G::NS - 1), rg = (at >> 5) / G::NS, g = at >> 2 & 7, tq = at & 3;
#pragma unroll
                for (int j = 0; j < 2; ++j) {  // 8 tokens at a time
                    float f[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    const auto add = [&](int block, const std::uint32_t (&high)[4], const std::uint32_t (&low)[4]) {
                        const uint2 x = *reinterpret_cast<const uint2*>(&tile.key[8 * j + g][kQ8Block * key_block<G::MLA>(block, 8 * j + g) + 8 * tq]);
                        int c[4] = {0, 0, 0, 0};
                        mma_s8(c, high, x);
#pragma unroll
                        for (int i = 0; i < 4; ++i) c[i] <<= 7;
                        mma_s8(c, low, x);
                        const float s0 = __half2float(tile.ks[8 * j + 2 * tq][block]), s1 = __half2float(tile.ks[8 * j + 2 * tq + 1][block]);
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const float u = sm.q8_unit[block][16 * rg + g + 8 * h];
                            f[2 * h] = fmaf(static_cast<float>(c[2 * h]), u * s0, f[2 * h]);
                            f[2 * h + 1] = fmaf(static_cast<float>(c[2 * h + 1]), u * s1, f[2 * h + 1]);
                        }
                    };
#pragma unroll
                    for (int b = 0; b < KB; ++b) add(KB * slice + b, qa[b][0], qa[b][1]);
                    if constexpr (G::MLA) {
                        if (j == slice >> 1) {
                            const int block = 16 + (slice & 1);
                            std::uint32_t qr[2][4];
#pragma unroll
                            for (int part = 0; part < 2; ++part)
#pragma unroll
                                for (int h = 0; h < 2; ++h) {
                                    const uint2 w = *reinterpret_cast<const uint2*>(&sm.q8[part][16 * rg + g + 8 * h][kQ8Block * block + 8 * tq]);
                                    qr[part][h] = w.x;
                                    qr[part][h + 2] = w.y;
                                }
                            add(block, qr[0], qr[1]);
                        }
                    }
#pragma unroll
                    for (int h = 0; h < 2; ++h)
                        *reinterpret_cast<float2*>(&sm.part[left & 1][slice][16 * rg + g + 8 * h][(8 * j + 2 * tq) ^ (swap_of(g) << 3)]) = make_float2(f[2 * h], f[2 * h + 1]);
                }
                signal(kScored + (left & 1), kScoreWeight);
            }
            await(kTaken, kScoreWeight);
            await(kTaken + 1, kScoreWeight);
        }
    } else if (!G::Q8 && warp < G::SW) {  // ------------------------------------------------------------------------- scores, FP16
        if constexpr (!G::Q8) {
            std::uint32_t qa[G::QB][4];
            {
                const int slice = warp & (G::NS - 1), rg = warp / G::NS, g = lane >> 2, tq = lane & 3;
                const auto column = [&](int b) { return b < G::KB ? G::SC * slice + 32 * (b >> 1) + 8 * tq + 4 * (b & 1) : kLatent + 16 * slice + 4 * tq; };
                // The FP16 query waits in the slots of tiles 2 and 3 until it is in registers.
                const auto staged = [&](int r) { return reinterpret_cast<__half*>(&sm.ring[(tiles - 2 - r / (G::ROWS / 2)) & (kSlots - 1)]) + r % (G::ROWS / 2) * G::QD; };
                static_assert(G::ROWS / 2 * G::QD * sizeof(__half) <= sizeof(Tile), "half of the query must fit into a tile");
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    __syncwarp();
                    const int r = 16 * rg + g + 8 * h, row = global_row(r);
                    const float* src = a.q + static_cast<std::size_t>(row < 0 ? 0 : row) * G::QD;
                    float4 x[G::QB];
                    float mx = 0.0f;
#pragma unroll
                    for (int b = 0; b < G::QB; ++b) {
                        x[b] = row < 0 ? make_float4(0.0f, 0.0f, 0.0f, 0.0f) : *reinterpret_cast<const float4*>(src + column(b));
                        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(x[b].x), fabsf(x[b].y)), fmaxf(fabsf(x[b].z), fabsf(x[b].w))));
                    }
                    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
                    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
                    // Unit of the slice. FP16 sums: its largest value becomes 2^-9 .. 2^-8, so 144 products with any FP16 value stay below 2^16. FP32 sums:
                    // 2^6 .. 2^7, so that values down to 2^-20 of the largest keep all 11 bits.
                    const int ex = static_cast<int>(__float_as_uint(mx) >> 23);
                    const std::uint32_t e = G::WIDE ? max(ex - 6, 1) : min(ex + 9, 253);
                    const float inv = __uint_as_float((254u - e) << 23);
                    if (tq == 0) sm.qs[slice][r] = __uint_as_float(e << 23);
#pragma unroll
                    for (int b = 0; b < G::QB; ++b)
                        *reinterpret_cast<uint2*>(staged(r) + column(b)) = make_uint2(bits(__floats2half2_rn(x[b].x * inv, x[b].y * inv)), bits(__floats2half2_rn(x[b].z * inv, x[b].w * inv)));
                }
                __syncthreads();
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const __half* src = staged(16 * rg + g + 8 * h);
#pragma unroll
                    for (int b = 0; b < G::QB; ++b) {
                        const uint2 w = *reinterpret_cast<const uint2*>(src + column(b));
                        qa[b][h] = w.x;
                        qa[b][h + 2] = w.y;
                    }
                }
            }
            __syncthreads();
            for (int left = tiles; left > 0; --left) {
                await(kReady + (left & 1), kScoreWeight);
                await(kTaken + (left & 1), kScoreWeight);  // the partial scores of two tiles ago have been read
                const Tile& tile = sm.ring[left & (kSlots - 1)];
                const int at = again(tid), slice = at >> 5 & (G::NS - 1), rg = (at >> 5) / G::NS, g = at >> 2 & 7, tq = at & 3;
#pragma unroll
                for (int j = 0; j < 2; ++j) {  // 8 tokens at a time
                    Sum s;
#pragma unroll
                    for (int b = 0; b < G::KB; b += 2) {
                        const uint4 x = *reinterpret_cast<const uint4*>(&tile.key[8 * j + g][32 * ((G::KB / 2 * slice + b / 2) ^ swap_of(g)) + 8 * tq]);
                        s.mma(qa[b], x.x, x.y);
                        s.mma(qa[b + 1], x.z, x.w);
                    }
                    if constexpr (G::MLA) {
                        const uint2 x = *reinterpret_cast<const uint2*>(&tile.side[8 * j + g][16 * (slice ^ (g & 3)) + 4 * tq]);
                        s.mma(qa[G::KB], x.x, x.y);
                    }
#pragma unroll
                    for (int h = 0; h < 2; ++h) s.put(h, &sm.part[left & 1][slice][16 * rg + g + 8 * h][(8 * j + 2 * tq) ^ (swap_of(g) << 3)]);
                }
                signal(kScored + (left & 1), kScoreWeight);
            }
            await(kTaken, kScoreWeight);
            await(kTaken + 1, kScoreWeight);
        }
    } else if (warp >= G::SW + G::OW) {  // ------------------------------------------------------------------------ fetch and weights
        const int id = tid - 32 * (G::SW + G::OW), beg = (split * a.tiles_each + min(split, a.tiles_extra)) * kStep;
        const int first = SPARSE ? 0 : (a.slot != nullptr ? *a.slot + a.M - a.len : 0);  // cache row of token 0 of [0, len)
        const std::int64_t head_base = static_cast<std::int64_t>(blockIdx.y * a.cap);
        const std::int64_t head_row = head_base + first;
        const auto exists = [&](int tok) { return tok < a.len && first + tok >= 0; };

        // Copies straight into the ring.
        const auto fetch = [&](int t) {
            if (t < tiles) {
                Tile& dst = sm.ring[(tiles - t) & (kSlots - 1)];
                const int tok0 = beg + t * kStep;
                if constexpr (G::Q8) {
                    constexpr int kKPasses = G::MLA ? 4 : (G::QD / 128);
                    constexpr int kTotal = G::MLA ? 4 : 2 * kKPasses;
                    constexpr int kChunksPerRow = G::MLA ? 32 : (G::QD / 16);
#pragma unroll
                    for (int i = 0; i < kTotal; ++i) {
                        const int pass = G::MLA ? i : (i % kKPasses);
                        const int n = id + 128 * pass, row = n / kChunksPerRow, c = n % kChunksPerRow;
                        const bool value = !G::MLA && i >= kKPasses;
                        std::int8_t* to = value ? dst.val[G::MLA ? 0 : row] + kQ8Block * value_block(c >> 1, row) : dst.key[row] + kQ8Block * key_block<G::MLA>(c >> 1, row);
                        const int tok = tok0 + row;
                        if constexpr (SPARSE) {
                            const int p_idx = tok < a.len ? a.sparse_idx[tok] : -1;
                            const bool ok = p_idx >= 0;
                            const std::int8_t* src = static_cast<const std::int8_t*>(value ? a.v : a.k) + (head_base + (ok ? p_idx : 0)) * G::QD + 16 * c;
                            copy16(to + 16 * (c & 1), src, ok);
                        } else {
                            const std::int8_t* src = static_cast<const std::int8_t*>(value ? a.v : a.k) + (head_row + tok) * G::QD + 16 * c;
                            copy16(to + 16 * (c & 1), src, exists(tok));
                        }
                    }
                    if constexpr (G::MLA) {
                        if (id < 4 * kStep) {  // rotary part
                            const int row = id >> 2, c = 32 + (id & 3), tok = tok0 + row;
                            if constexpr (SPARSE) {
                                const int p_idx = tok < a.len ? a.sparse_idx[tok] : -1;
                                const bool ok = p_idx >= 0;
                                copy16(dst.key[row] + kQ8Block * key_block<true>(c >> 1, row) + 16 * (c & 1),
                                       static_cast<const std::int8_t*>(a.k) + (head_base + (ok ? p_idx : 0)) * G::QD + 16 * c, ok);
                            } else {
                                copy16(dst.key[row] + kQ8Block * key_block<true>(c >> 1, row) + 16 * (c & 1),
                                       static_cast<const std::int8_t*>(a.k) + (head_row + tok) * G::QD + 16 * c, exists(tok));
                            }
                        }
                        {
                            const int row = id >> 3, tok = tok0 + row;
                            if constexpr (SPARSE) {
                                const int p_idx = tok < a.len ? a.sparse_idx[tok] : -1;
                                const bool ok = p_idx >= 0;
                                copy4(&dst.ks[row][2 * (id & 7)], a.ks + (head_base + (ok ? p_idx : 0)) * G::BLOCKS + 2 * (id & 7), ok);
                            } else {
                                copy4(&dst.ks[row][2 * (id & 7)], a.ks + (head_row + tok) * G::BLOCKS + 2 * (id & 7), exists(tok));
                            }
                        }
                        if (id < kStep) {
                            const int tok = tok0 + id;
                            if constexpr (SPARSE) {
                                const int p_idx = tok < a.len ? a.sparse_idx[tok] : -1;
                                const bool ok = p_idx >= 0;
                                copy4(&dst.ks[id][16], a.ks + (head_base + (ok ? p_idx : 0)) * G::BLOCKS + 16, ok);
                            } else {
                                copy4(&dst.ks[id][16], a.ks + (head_row + tok) * G::BLOCKS + 16, exists(tok));
                            }
                        }
                    } else if constexpr (G::BLOCKS == 8) {
                        if (id < 2 * kStep) {
                            const int row = id & (kStep - 1), tok = tok0 + row;
                            if constexpr (SPARSE) {
                                const int p_idx = tok < a.len ? a.sparse_idx[tok] : -1;
                                const bool ok = p_idx >= 0;
                                copy16(id < kStep ? dst.ks[row] : dst.vs[row], (id < kStep ? a.ks : a.vs) + (head_base + (ok ? p_idx : 0)) * G::BLOCKS, ok);
                            } else {
                                copy16(id < kStep ? dst.ks[row] : dst.vs[row], (id < kStep ? a.ks : a.vs) + (head_row + tok) * G::BLOCKS, exists(tok));
                            }
                        }
                    } else {  // D = 128: G::BLOCKS == 4 (8 bytes = 2x copy4 per row)
                        if (id < 4 * kStep) {
                            const bool is_v = id >= 2 * kStep;
                            const int row = (id >> 1) & (kStep - 1), pair = id & 1, tok = tok0 + row;
                            if constexpr (SPARSE) {
                                const int p_idx = tok < a.len ? a.sparse_idx[tok] : -1;
                                const bool ok = p_idx >= 0;
                                copy4(is_v ? &dst.vs[row][2 * pair] : &dst.ks[row][2 * pair],
                                      (is_v ? a.vs : a.ks) + (head_base + (ok ? p_idx : 0)) * G::BLOCKS + 2 * pair, ok);
                            } else {
                                copy4(is_v ? &dst.vs[row][2 * pair] : &dst.ks[row][2 * pair],
                                      (is_v ? a.vs : a.ks) + (head_row + tok) * G::BLOCKS + 2 * pair, exists(tok));
                            }
                        }
                    }
                } else {
                    constexpr int kKPasses = G::MLA ? 8 : (G::QD / 64);
                    constexpr int kTotal = G::MLA ? 8 : 2 * kKPasses;
                    constexpr int kChunksPerRow = G::MLA ? 64 : (G::QD / 8);
#pragma unroll
                    for (int i = 0; i < kTotal; ++i) {
                        const int pass = G::MLA ? i : (i % kKPasses);
                        const int n = id + 128 * pass, row = n / kChunksPerRow, c = n % kChunksPerRow;
                        const bool value = !G::MLA && i >= kKPasses;
                        const int tok = tok0 + row;
                        if constexpr (SPARSE) {
                            const int p_idx = tok < a.len ? a.sparse_idx[tok] : -1;
                            const bool ok = p_idx >= 0;
                            const __half* src = static_cast<const __half*>(value ? a.v : a.k) + (head_base + (ok ? p_idx : 0)) * G::QD + 8 * c;
                            copy16((value ? dst.side[row] : dst.key[row]) + 32 * ((c >> 2) ^ swap_of(row)) + 8 * (c & 3), src, ok);
                        } else {
                            const __half* src = static_cast<const __half*>(value ? a.v : a.k) + (head_row + tok) * G::QD + 8 * c;
                            copy16((value ? dst.side[row] : dst.key[row]) + 32 * ((c >> 2) ^ swap_of(row)) + 8 * (c & 3), src, exists(tok));
                        }
                    }
                    if constexpr (G::MLA) {
                        const int row = id >> 3, c = id & 7, tok = tok0 + row;
                        if constexpr (SPARSE) {
                            const int p_idx = tok < a.len ? a.sparse_idx[tok] : -1;
                            const bool ok = p_idx >= 0;
                            copy16(dst.side[row] + 16 * ((c >> 1) ^ (row & 3)) + 8 * (c & 1),
                                   static_cast<const __half*>(a.k) + (head_base + (ok ? p_idx : 0)) * G::QD + kLatent + 8 * c, ok);
                        } else {
                            copy16(dst.side[row] + 16 * ((c >> 1) ^ (row & 3)) + 8 * (c & 1),
                                   static_cast<const __half*>(a.k) + (head_row + tok) * G::QD + kLatent + 8 * c, exists(tok));
                        }
                    }
                }
            }
            copy_commit();
        };
#pragma unroll
        for (int t = 0; t < 2; ++t) fetch(t);
        __syncthreads();
        __syncthreads();
        fetch(2);
        fetch(3);

        // One row per group of LR lanes. Sums are kept in units of 2^eref.
        const int my_row = (warp - G::SW - G::OW) * G::RW + lane / G::LR, t0 = (lane & (G::LR - 1)) * G::TL;
        const int my_j = blockIdx.x * G::ROWS + my_row, my_m = my_j - static_cast<int>(my_j * a.div_m >> 16) * a.M;
        const int see_end = a.len - (a.M - 1 - my_m), see_beg = max(a.window > 0 ? see_end - a.window : 0, -first);  // tokens this row may look at
        float eref = -1e9f, l = 0.0f;
        if constexpr (G::WIDE) sm.peak[my_row] = -1e9f;
        signal(kTaken, kScoreWeight);
        signal(kTaken + 1, kScoreWeight);
        if (tiles > 0) {
            copy_wait<3>();
            signal(kReady + (tiles & 1), kScoreWeight);
        }
        for (int t = 0; t < tiles; ++t) {
            // Announce the next tile first: the score warps then work on it while this warp computes the weights of tile t.
            if (t == 0) copy_wait<2>();
            else copy_wait<1>();
            const int buf = (tiles - t) & 1;
            if (t + 1 < tiles) signal(kReady + (buf ^ 1), kScoreWeight);
            await(kScored + buf, kScoreWeight);
            float y[G::TL];
#pragma unroll
            for (int k = 0; k < G::TL; ++k) y[k] = 0.0f;
#pragma unroll
            for (int s = 0; s < G::NS; ++s) {
                const auto* from = &sm.part[buf][s][my_row][t0 ^ (swap_of(my_row) << 3)];
                const float unit_q = G::Q8 ? 1.0f : sm.qs[s][my_row];
                if constexpr (G::WIDE) {
#pragma unroll
                    for (int k = 0; k < G::TL; k += 2) {
                        const float2 u = *reinterpret_cast<const float2*>(from + k);
                        y[k] = G::Q8 ? y[k] + u.x : fmaf(u.x, unit_q, y[k]);
                        y[k + 1] = G::Q8 ? y[k + 1] + u.y : fmaf(u.y, unit_q, y[k + 1]);
                    }
                } else {
                    std::uint32_t z[G::TL / 2];
                    if constexpr (G::TL == 2) {
                        z[0] = *reinterpret_cast<const std::uint32_t*>(from);
                    } else {
#pragma unroll
                        for (int k = 0; k < G::TL / 4; ++k) {
                            const uint2 u = reinterpret_cast<const uint2*>(from)[k];
                            z[2 * k] = u.x;
                            z[2 * k + 1] = u.y;
                        }
                    }
#pragma unroll
                    for (int k = 0; k < G::TL; ++k) y[k] = fmaf((k & 1) ? hi(z[k >> 1]) : lo(z[k >> 1]), unit_q, y[k]);
                }
            }
            signal(kTaken + buf, kScoreWeight);

            const int tok0 = beg + t * kStep + t0;
            float mx = -1e8f, peak = 0.0f;
            if constexpr (G::WIDE) peak = sm.peak[my_row];  // read by the whole row before the shuffles, changed by its first lane after them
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
                y[k] = ok ? y[k] * (1.44269504f * a.scale) : -INFINITY;
                mx = fmaxf(mx, y[k]);
            }
#pragma unroll
            for (int o = G::LR / 2; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
            // Weights are at most 2^-4 in the unit of the tile, so 16 products with FP16 values cannot overflow.
            float top = ceilf(mx), unit = 1.0f, alpha = 1.0f;
            if constexpr (G::WIDE) {  // the sums change to the unit of every tile: 2^top, but not more than 2^64 below the largest so far
                top = fmaxf(top, peak - 64.0f);
                if ((lane & (G::LR - 1)) == 0) sm.peak[my_row] = fmaxf(peak, top);
                alpha = eref - top < -120.0f ? 0.0f : exp2_fast(eref - top);
                l *= alpha;
                eref = top;
            } else {  // the sums stay in units of 2^eref, the unit of the tile is 2^(d + 4)
                float d = top - eref;
                if (d > 32.0f) {  // rare after the first tile
                    alpha = d > 120.0f ? 0.0f : exp2_fast(-d);
                    l *= alpha;
                    eref = top;
                    d = 0.0f;
                }
                unit = __uint_as_float((__float_as_uint(fmaxf(d, -100.0f) + (131.0f + kRoundBias)) & 0xFFu) << 23);
            }
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < G::TL; k += 2) {
                const std::uint32_t w = bits(__floats2half2_rn(exp2_fast(y[k] - top - 4.0f), exp2_fast(y[k + 1] - top - 4.0f)));
                *reinterpret_cast<std::uint32_t*>(&sm.p[buf][my_row][t0 + k]) = w;
                sum += lo(w) + hi(w);
            }
            l = fmaf(sum, unit, l);
            if ((lane & (G::LR - 1)) == 0) {
                if constexpr (G::WIDE) {
                    sm.unit[buf][my_row] = alpha;
                } else {
                    sm.alpha[buf][my_row] = alpha;
                    sm.unit[buf][my_row] = alpha == 1.0f ? unit : -unit;
                }
            }
            signal(kWeights + buf, kWeightValue);
            if (t > 0) {  // the value warps are done with tile t - 1: its slot takes tile t + 3
                await(kFree + (buf ^ 1), kWeightValue);
                fetch(t + kSlots - 1);
            }
        }
        if (tiles > 0) await(kFree + 1, kWeightValue);
#pragma unroll
        for (int o = G::LR / 2; o > 0; o >>= 1) l += __shfl_xor_sync(0xFFFFFFFFu, l, o);
        const int row = global_row(my_row);
        if ((lane & (G::LR - 1)) == 0 && row >= 0) a.ml[static_cast<std::size_t>(row) * a.splits + split] = make_float2(eref, l);
        if (a.late_trigger && warp == G::SW + G::OW) {  // its loads are complete by now, so the fence is cheap here
            __threadfence();
            pdl_trigger();
        }
    } else {  // --------------------------------------------------------------------------------------------------------- values
        Sum32 acc[4][RS];
        __syncthreads();
        __syncthreads();
        for (int left = tiles; left > 0; --left) {
            const int buf = left & 1;
            await(kWeights + buf, kWeightValue);
            const int at = again(tid - 32 * G::SW), cg = at >> 5 & (G::CG - 1), rg0 = (at >> 5) / G::CG * RS, g = at >> 2 & 7, tq = at & 3;
            const Tile& tile = sm.ring[left & (kSlots - 1)];
            if constexpr (G::WIDE) {  // sums to the unit of this tile, then the tensor cores add to them directly
#pragma unroll
                for (int i = 0; i < RS; ++i)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const float f = sm.unit[buf][again(16 * (rg0 + i) + g + 8 * h)];
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            acc[c][i].f[2 * h] *= f;
                            acc[c][i].f[2 * h + 1] *= f;
                        }
                    }
                asm volatile("" ::: "memory");  // load the values after that, for want of registers
            }
            constexpr int kPasses = G::WIDE && G::MLA && !G::Q8 ? 2 : 1, kWords = 2 / kPasses;  // two passes of 4 columns each, for want of registers
#pragma unroll
            for (int u = 0; u < kPasses; ++u) {
                std::uint32_t b[2 * kWords][2];  // 2 columns x 4 tokens each
                if constexpr (G::Q8) {  // decode to FP16; the rounding is relative to each value, so it does no harm here
#pragma unroll
                    for (int n = 0; n < 2; ++n) {  // tokens 4 tq + 2 n and the next one
                        const int tok = 4 * tq + 2 * n;
                        const std::int8_t* src = G::MLA ? tile.key[tok] : tile.val[G::MLA ? 0 : tok];
                        const int at0 = kQ8Block * value_block(cg, tok) + 4 * g;  // the same block for both tokens
                        const std::uint32_t v0 = *reinterpret_cast<const std::uint32_t*>(src + at0) ^ 0x80808080u, v1 = *reinterpret_cast<const std::uint32_t*>(src + G::QD + at0) ^ 0x80808080u;
                        const __half* sc = G::MLA ? &tile.ks[tok][cg] : &tile.vs[G::MLA ? 0 : tok][G::MLA ? 0 : cg];
                        const __half2 s = __halves2half2(sc[0], sc[G::BLOCKS]);
                        const std::uint32_t low = __byte_perm(v0, v1, 0x5140u), high = __byte_perm(v0, v1, 0x7362u);
                        b[0][n] = decode2(low, 0x4140u, s);
                        b[1][n] = decode2(low, 0x4342u, s);
                        b[2][n] = decode2(high, 0x4140u, s);
                        b[3][n] = decode2(high, 0x4342u, s);
                    }
                } else {
                    std::uint32_t x[4][kWords];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const __half* src = (G::MLA ? tile.key[4 * tq + i] : tile.side[4 * tq + i]) + 32 * (cg ^ (tq & 1)) + 4 * g;
                        if constexpr (kWords == 1) {
                            x[i][0] = *reinterpret_cast<const std::uint32_t*>(src + 2 * u);
                        } else {
                            const uint2 w = *reinterpret_cast<const uint2*>(src);
                            x[i][0] = w.x;
                            x[i][1] = w.y;
                        }
                    }
#pragma unroll
                    for (int c = 0; c < 2 * kWords; ++c) {
                        const std::uint32_t sel = (c & 1) ? 0x7632u : 0x5410u;
                        b[c][0] = __byte_perm(x[0][c >> 1], x[1][c >> 1], sel);
                        b[c][1] = __byte_perm(x[2][c >> 1], x[3][c >> 1], sel);
                    }
                }
#pragma unroll
                for (int i = 0; i < RS; ++i) {
                    std::uint32_t pa[4];
                    float unit[2];
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int r = 16 * (rg0 + i) + g + 8 * h;
                        const uint2 w = *reinterpret_cast<const uint2*>(&sm.p[buf][r][4 * tq]);
                        pa[h] = w.x;
                        pa[h + 2] = w.y;
                        if constexpr (!G::WIDE) {
                            unit[h] = sm.unit[buf][r];
                            if (unit[h] < 0.0f) {
                                const float alpha = sm.alpha[buf][r];
                                unit[h] = -unit[h];
#pragma unroll
                                for (int c = 0; c < 4; ++c) {
                                    acc[c][i].f[2 * h] *= alpha;
                                    acc[c][i].f[2 * h + 1] *= alpha;
                                }
                            }
                        }
                    }
#pragma unroll
                    for (int c = 0; c < 2 * kWords; ++c) {
                        if constexpr (G::WIDE) {
                            acc[2 * u + c][i].mma(pa, b[c][0], b[c][1]);
                        } else {
                            Sum16 s;
                            s.mma(pa, b[c][0], b[c][1]);
#pragma unroll
                            for (int j = 0; j < 4; ++j) acc[c][i].f[j] = fmaf(s.get(j), unit[j >> 1], acc[c][i].f[j]);
                        }
                    }
                }
                if constexpr (kPasses == 2) asm volatile("" ::: "memory");
            }
            signal(kFree + buf, kWeightValue);
        }
        const int cg = (warp - G::SW) & (G::CG - 1), rg0 = (warp - G::SW) / G::CG * RS, g = lane >> 2, tq = lane & 3;
#pragma unroll
        for (int i = 0; i < RS; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                if constexpr (G::WIDE) asm volatile("" ::: "memory");  // one row after the other, for want of registers
                const int row = global_row(16 * (rg0 + i) + g + 8 * h);
                if (row < 0) continue;
                float* dst = a.o + (static_cast<std::size_t>(row) * a.splits + split) * G::VD + 32 * cg + 8 * tq;
#pragma unroll
                for (int n = 0; n < 4; ++n) *reinterpret_cast<float2*>(dst + 2 * n) = make_float2(acc[2 * n & 2][i].f[2 * h + (n >> 1)], acc[(2 * n & 2) + 1][i].f[2 * h + (n >> 1)]);
            }
    }
}

// ============================================================================
// FP32 rows to cache rows
// ============================================================================
template <int = 0>
__global__ void store_f16_kernel(const float* x, __half* kv, int n, int dim) {
    pdl_wait_fence_trigger();
    const int words = dim / 4;
#pragma unroll 1
    for (int row = blockIdx.x; row < n; row += gridDim.x) {
#pragma unroll 1
        for (int i = threadIdx.x; i < words; i += 64) {
            const float4 v = reinterpret_cast<const float4*>(x + static_cast<std::size_t>(row) * dim)[i];
            reinterpret_cast<uint2*>(kv + static_cast<std::size_t>(row) * dim)[i] = make_uint2(bits(__floats2half2_rn(v.x, v.y)), bits(__floats2half2_rn(v.z, v.w)));
        }
    }
}
// One group of 8 lanes per block of 32 values. The scale is the FP16 number next to max|x| / 127 that is not below it, so codes stay within 127.
template <int = 0>
__global__ void store_q8_kernel(const float* x, std::int8_t* codes, __half* scales, int n, int dim) {
    pdl_wait_fence_trigger();
    const int lane = threadIdx.x & 31, blocks = dim / kQ8Block;
#pragma unroll 1
    for (int row = blockIdx.x; row < n; row += gridDim.x) {
        const float4* src = reinterpret_cast<const float4*>(x + static_cast<std::size_t>(row) * dim);
#pragma unroll 1
        for (int b = threadIdx.x >> 3; b < ((blocks + 7) & ~7); b += 8) {  // a warp stays together until its last group is done
            const bool ok = b < blocks;
            const float4 v = ok ? src[8 * b + (lane & 7)] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float mx = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
            if (!ok) continue;
            const __half s = __float2half_ru(mx * (1.0f / 127.0f));
            const float f = __half2float(s), inv = f > 0.0f ? 1.0f / f : 0.0f;
            const auto q = [&](float u) { return fminf(fmaxf(u * inv, -127.0f), 127.0f); };
            reinterpret_cast<std::uint32_t*>(codes + static_cast<std::size_t>(row) * dim + 32 * b)[lane & 7] = round_pack_s8x4(q(v.x), q(v.y), q(v.z), q(v.w));
            if ((lane & 7) == 0) scales[static_cast<std::size_t>(row) * blocks + b] = s;
        }
    }
}

template <class G>
inline cudaError_t launch_partial(Args a, int kv_heads, const Config& c, cudaStream_t stream) {
    const int tiles = (a.len + kStep - 1) / kStep;
    a.rows = a.ratio * a.M;
    a.div_m = (65536u + a.M - 1) / a.M;
    a.splits = c.splits;
    a.tiles_each = tiles / c.splits;
    a.tiles_extra = tiles % c.splits;
    a.late_trigger = c.late_trigger;
    static_assert(sizeof(Smem<G>) <= 99 * 1024, "shared memory limit of the GeForce cards");
    auto* kernel = a.sparse_idx != nullptr ? half_partial_kernel<G, true> : half_partial_kernel<G, false>;
    return launch(kernel, dim3((a.rows + G::ROWS - 1) / G::ROWS, kv_heads, c.splits), dim3(32 * G::WARPS), sizeof(Smem<G>), stream, c.pdl == 2, a);
}
template <bool MLA, int RG, bool Q8, int DIM = kGqaDim>
inline cudaError_t launch_build(const Args& a, int kv_heads, const HalfConfig& c, cudaStream_t stream) {
    if constexpr (MLA && !Q8) {
        if (c.sums == Sums::kF16) return launch_partial<Geo<MLA, RG, Q8, false, DIM>>(a, kv_heads, c, stream);
    }
    return launch_partial<Geo<MLA, RG, Q8, true, DIM>>(a, kv_heads, c, stream);
}
inline bool args_ok(const Config& c, int len, int window, int M, int rows_per_kv_head, bool sparse = false) {
    return c.splits >= 1 && c.splits <= kMaxSplits && c.pdl >= 0 && c.pdl <= 2 && M >= 1 && len >= (sparse ? 1 : M) && window >= 0 && rows_per_kv_head >= 1 &&
           (rows_per_kv_head + 63) * M < 65536;
}

template <bool Q8, class Cache>
inline cudaError_t launch_mla(Args a, const Cache& kv, const MlaShape& sh, const float* q, float scale, const HalfConfig& c, const Workspace& ws, float* out, cudaStream_t stream) {
    const int rows = sh.M * sh.heads;
    if (!args_ok(c, kv.len, kv.window, sh.M, rows, kv.sparse_idx != nullptr)) return cudaErrorInvalidValue;
    a.q = q;
    a.o = ws.o;
    a.ml = ws.ml;
    a.len = kv.len;
    a.window = kv.window;
    a.slot = kv.slot;
    a.sparse_idx = kv.sparse_idx;
    a.M = sh.M;
    a.heads = a.ratio = sh.heads;
    a.scale = scale;
    const cudaError_t e = launch_build<true, 2, Q8>(a, 1, c, stream);
    return e != cudaSuccess ? e : detail::launch_merge(ws, out, rows, kLatent, c.splits, c.pdl >= 1, stream);
}
template <bool Q8, int DIM, class Cache>
inline cudaError_t launch_gqa_dim(Args a, const Cache& kv, const GqaShape& sh, const float* q, float scale, const HalfConfig& c, const Workspace& ws, float* out, cudaStream_t stream) {
    const bool sparse = kv.sparse_idx != nullptr;
    if (sh.kv_heads < 1 || sh.heads % sh.kv_heads != 0 || kv.cap < (sparse ? 1 : kv.len) || (!Q8 && c.sums == Sums::kF16)) return cudaErrorInvalidValue;
    const int ratio = sh.heads / sh.kv_heads, rows = ratio * sh.M;
    if (!args_ok(c, kv.len, kv.window, sh.M, rows, sparse)) return cudaErrorInvalidValue;
    a.q = q;
    a.o = ws.o;
    a.ml = ws.ml;
    a.cap = kv.cap;
    a.len = kv.len;
    a.window = kv.window;
    a.slot = kv.slot;
    a.sparse_idx = kv.sparse_idx;
    a.M = sh.M;
    a.heads = sh.heads;
    a.ratio = ratio;
    a.token_major = sh.token_major;
    a.scale = scale;
    const cudaError_t e = rows <= 16   ? launch_build<false, 1, Q8, DIM>(a, sh.kv_heads, c, stream)
                          : rows <= 32 ? launch_build<false, 2, Q8, DIM>(a, sh.kv_heads, c, stream)
                                       : launch_build<false, 4, Q8, DIM>(a, sh.kv_heads, c, stream);
    return e != cudaSuccess ? e : detail::launch_merge(ws, out, sh.M * sh.heads, DIM, c.splits, c.pdl >= 1, stream);
}
template <bool Q8, class Cache>
inline cudaError_t launch_gqa(Args a, const Cache& kv, const GqaShape& sh, const float* q, float scale, const HalfConfig& c, const Workspace& ws, float* out, cudaStream_t stream) {
    return launch_gqa_dim<Q8, kGqaDim>(a, kv, sh, q, scale, c, ws, out, stream);
}

// One CTA fills the shared memory of an SM, so the CTAs run in waves of sm_count. In units of the time for one tile, a wave costs its tiles, about 6 for the
// start, and the traffic of the partial results, which grows with the square of the share of busy SMs. The cheapest number of ranges wins. Fitted to 129
// timed cases on RTX 5090, RTX 5060 Ti and RTX PRO 6000 (512 to 131072 tokens). MLA caches below 1024 tokens (short_mla): even ranges matter there, so a
// number of ranges that is no power of two counts 8.5% more, and the traffic a little less. Fitted to the 512-token window with 64 heads, 1, 4 and 8 tokens on
// seven cards with 36 to 188 SMs, every number of ranges timed: 0.2% behind the best on average, 4% at most.
inline HalfConfig default_config(const Card& card, int groups, int len, bool short_mla = false) {
    const int tiles = (len + kStep - 1) / kStep, most = tiles < kMaxSplits ? tiles : kMaxSplits;
    const float traffic = 2.0f + (short_mla ? 0.04f : 0.05f) * card.sm_count, uneven = short_mla ? 1.085f : 1.0f;
    int best = 1;
    float least = 1e30f;
    for (int s = 1; s <= most; ++s) {
        const int waves = (groups * s + card.sm_count - 1) / card.sm_count;
        const float busy = static_cast<float>(groups * s) / (waves * card.sm_count);
        const float cost = waves * ((tiles + s - 1) / s + 6.0f + traffic * busy * busy) * ((s & (s - 1)) != 0 ? uneven : 1.0f);
        if (cost < least) {
            least = cost;
            best = s;
        }
    }
    return {{best, 1, true}, Sums::kF32};
}

}  // namespace half_detail

// ============================================================================
// Launchers
// ============================================================================
inline cudaError_t store_f16(const float* x, int n, int dim, __half* kv, cudaStream_t stream, bool pdl) {
    if (n < 1 || dim < 4 || dim % 4 != 0) return cudaErrorInvalidValue;
    return launch(half_detail::store_f16_kernel<0>, dim3(n < 4096 ? n : 4096), dim3(64), 0, stream, pdl, x, kv, n, dim);
}
inline cudaError_t store_q8(const float* x, int n, int dim, std::int8_t* codes, __half* scales, cudaStream_t stream, bool pdl) {
    if (n < 1 || dim < 32 || dim % 32 != 0) return cudaErrorInvalidValue;
    return launch(half_detail::store_q8_kernel<0>, dim3(n < 4096 ? n : 4096), dim3(64), 0, stream, pdl, x, codes, scales, n, dim);
}

inline cudaError_t launch_mla(const MlaCacheF16& kv, const MlaShape& sh, const float* q, float scale, const HalfConfig& c, const Workspace& ws, float* out, cudaStream_t stream) {
    half_detail::Args a{};
    a.k = kv.kv;
    return half_detail::launch_mla<false>(a, kv, sh, q, scale, c, ws, out, stream);
}
inline cudaError_t launch_mla(const MlaCacheQ8& kv, const MlaShape& sh, const float* q, float scale, const HalfConfig& c, const Workspace& ws, float* out, cudaStream_t stream) {
    half_detail::Args a{};
    a.k = kv.codes;
    a.ks = kv.scales;
    return half_detail::launch_mla<true>(a, kv, sh, q, scale, c, ws, out, stream);
}
inline cudaError_t launch_gqa(const GqaCacheF16& kv, const GqaShape& sh, const float* q, float scale, const HalfConfig& c, const Workspace& ws, float* out, cudaStream_t stream) {
    half_detail::Args a{};
    a.k = kv.k;
    a.v = kv.v;
    return half_detail::launch_gqa<false>(a, kv, sh, q, scale, c, ws, out, stream);
}
inline cudaError_t launch_gqa(const GqaCacheQ8& kv, const GqaShape& sh, const float* q, float scale, const HalfConfig& c, const Workspace& ws, float* out, cudaStream_t stream) {
    half_detail::Args a{};
    a.k = kv.k;
    a.v = kv.v;
    a.ks = kv.ks;
    a.vs = kv.vs;
    return half_detail::launch_gqa<true>(a, kv, sh, q, scale, c, ws, out, stream);
}
// D = 128 GQA adapters (e.g. Muse-Glimmer 16:1 GQA: heads = 32, kv_heads = 2, head_dim = 128).
inline cudaError_t launch_gqa128(const Gqa128CacheF16& kv, const GqaShape& sh, const float* q, float scale, const HalfConfig& c, const Workspace& ws, float* out, cudaStream_t stream) {
    half_detail::Args a{};
    a.k = kv.k;
    a.v = kv.v;
    return half_detail::launch_gqa_dim<false, kGqaDim128>(a, kv, sh, q, scale, c, ws, out, stream);
}
inline cudaError_t launch_gqa128(const Gqa128CacheQ8& kv, const GqaShape& sh, const float* q, float scale, const HalfConfig& c, const Workspace& ws, float* out, cudaStream_t stream) {
    half_detail::Args a{};
    a.k = kv.k;
    a.v = kv.v;
    a.ks = kv.ks;
    a.vs = kv.vs;
    return half_detail::launch_gqa_dim<true, kGqaDim128>(a, kv, sh, q, scale, c, ws, out, stream);
}

inline int half_mla_groups(const MlaShape& sh) { return (sh.M * sh.heads + 31) / 32; }
inline int half_gqa_groups(const GqaShape& sh) {
    const int rows = sh.M * (sh.heads / sh.kv_heads), per = rows <= 16 ? 16 : rows <= 32 ? 32 : 64;
    return sh.kv_heads * ((rows + per - 1) / per);
}
template <class Cache>
inline HalfConfig default_mla_config(const Card& card, const Cache& kv, const MlaShape& sh) { return half_detail::default_config(card, half_mla_groups(sh), kv.len, kv.len < 1024); }
template <class Cache>
inline HalfConfig default_gqa_config(const Card& card, const Cache& kv, const GqaShape& sh) { return half_detail::default_config(card, half_gqa_groups(sh), kv.len); }
template <class Cache>
inline HalfConfig default_gqa128_config(const Card& card, const Cache& kv, const GqaShape& sh) { return half_detail::default_config(card, half_gqa_groups(sh), kv.len); }

}  // namespace strata::cuda::sm120::kv
