#pragma once
// tma_fp_gemm.cuh - prefill GEMM on the FP4 and FP8 tensor cores of sm_120a, fed by the tensor copy engine (TMA).
//
//   Y[e][m][n] = alpha * sum_k X[..][k] * W_e[n][k]         for one dense matrix, or for a list of experts in one launch
//
// Formats: NVFP4 (E2M1 + E4M3 scale per 16), MXFP4 (E2M1 + E8M0 per 32), MXFP8 (E4M3 + E8M0 per 32).
//
// HOW IT WORKS
//   A CTA has one producer warp and 4 or 8 consumer warps. One producer thread hands boxes of W and X to the copy engine and tracks
//   them with two mbarriers per ring slot: `full` counts the bytes in, `empty` counts the consumer warps that are done with the slot.
//   No block-wide barrier runs inside the loop. CTAs are persistent: the grid has at most `ctas_per_sm` CTAs per SM, each one works
//   through several output tiles, and the producer fetches the next tile while the consumers still store the current one.
//
// MEMORY LAYOUT (identical for W and X; a row is an n of W or an m of X)
//   values  row-major without padding. FP4: K/2 bytes per row, element k in the low nibble of byte k/2 for even k, in the high one for
//           odd k. FP8: K bytes per row.
//   scales  one byte per block of k, GROUPED: kRowGroup consecutive rows form a group, and a group stores, for one K stage after the
//           other, kScaleBytes bytes of its first row, then of its second row, ... (scale_offset() below). TMA moves 16-byte rows at a
//           quarter of the speed of 64-byte rows, so a row-major scale plane would cost as much time as the values. The number of rows
//           is rounded up to a whole group. group_scales() converts a row-major scale plane at load time.
//           NVFP4 scales have to be positive: the tensor cores ignore bit 7 of a scale byte, so a negative scale gives a wrong result and no error.
//   X of a list with shared_x = false: the rows of expert e start at row e * x_row_stride<F>(M), which is M rounded up to a whole group.
//   Y       row-major FP32, y[(e * M + m) * N + n].
//
// USE
//   Card card;                                  query_card(&card);
//   FpGemm p;                                   p.w = {w_values, w_grouped_scales}; p.x = {x_values, x_grouped_scales}; p.y = y; p.M = M; p.N = N; p.K = K;
//   p.progress = words;                         progress_words(M, N, experts) words, zeroed once; one set per stream AND per parallel branch of a graph
//   FpConfig c = default_config<MXFP4>(card, p);                    // or the entry of a generated table. Triggers late, which is always safe
//   launch_fp_gemm<MXFP4>(p, c, card, stream, /*pdl=*/true);        // the kernel in front must trigger, or pass false
//   Experts: encode_expert() writes two descriptors per resident expert; upload them, set p.expert_maps, p.ids and p.experts. The descriptors
//   hold the height of a box of W, so make a set for every fp_tiles<F>()[c.tile].bn in use.
//   PDL: x, y, gate and ids may be written by the kernel in front. W, its descriptors and the progress words may not.
//   Two launches that can run at the same time must not share progress words: they would count each other's parts.
//   REPRODUCIBLE BITS: by default the last bits of y can differ between two equal launches (see MERGING). For a dense matrix, or a list with
//   sum = false, set c.snap = 1 << 20, or leave p.progress at nullptr: default_config() then picks among the configurations with whole tiles.
#include "sm120_common.cuh"

#include <cuda.h>  // CUtensorMap. The encoder is looked up at run time, so -lcuda is not needed.

#include <algorithm>
#include <cmath>

namespace strata::cuda::sm120_v3::gemm {

// Compute capability 12.0: 99 KB of shared memory per CTA and 100 KB per SM, static and dynamic together (CUDA C++ Programming Guide,
// technical specifications; archived versions up to 12.9 say 227 KB).
constexpr int kMaxSmemPerCta = 99 * 1024, kSmemPerSm = 100 * 1024;

// ============================================================================
// Formats
// ============================================================================
// Every K stage holds 64 bytes of values per row and two MMA steps.
struct NVFP4 { static constexpr int kStageK = 128, kScaleBytes = 8, kRowGroup = 8, kValueBits = 4; };
struct MXFP4 { static constexpr int kStageK = 128, kScaleBytes = 4, kRowGroup = 16, kValueBits = 4; };
struct MXFP8 { static constexpr int kStageK = 64, kScaleBytes = 2, kRowGroup = 16, kValueBits = 8; };

template <class F> constexpr std::size_t value_row_bytes(int K) { return static_cast<std::size_t>(K) / F::kStageK * 64; }
template <class F> constexpr std::size_t scale_plane_bytes(int rows, int K) {
    return static_cast<std::size_t>((rows + F::kRowGroup - 1) / F::kRowGroup) * F::kRowGroup * (K / F::kStageK) * F::kScaleBytes;
}
// First row of the next expert's activations in x, when every expert has its own.
template <class F> __host__ __device__ constexpr int x_row_stride(int M) { return (M + F::kRowGroup - 1) / F::kRowGroup * F::kRowGroup; }
// Byte offset of the kScaleBytes scale bytes of row `row` and K stage `stage`.
template <class F> __host__ __device__ constexpr std::size_t scale_offset(int row, int stage, int K) {
    return (static_cast<std::size_t>(row / F::kRowGroup) * (K / F::kStageK) + stage) * (F::kRowGroup * F::kScaleBytes) + (row % F::kRowGroup) * F::kScaleBytes;
}
// Host helper for the loader: row-major scale plane -> grouped plane. dst holds scale_plane_bytes<F>(rows, K) bytes.
template <class F> inline void group_scales(const std::uint8_t* src, std::uint8_t* dst, int rows, int K) {
    const int stages = K / F::kStageK;
    for (int r = 0; r < (rows + F::kRowGroup - 1) / F::kRowGroup * F::kRowGroup; ++r)
        for (int u = 0; u < stages; ++u)
            for (int b = 0; b < F::kScaleBytes; ++b)
                dst[scale_offset<F>(r, u, K) + b] = r < rows ? src[(static_cast<std::size_t>(r) * stages + u) * F::kScaleBytes + b] : 0;
}

// ============================================================================
// Instruction wrappers
// ============================================================================
__device__ __forceinline__ std::uint32_t smem_addr(const void* p) { return static_cast<std::uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(std::uint64_t* b, std::uint32_t arrivals) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_addr(b)), "r"(arrivals) : "memory");
}
__device__ __forceinline__ void mbar_expect(std::uint64_t* b, std::uint32_t bytes) {
    asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;" ::"r"(smem_addr(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(std::uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_addr(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(std::uint64_t* b, std::uint32_t parity) {
    std::uint32_t done;
    do {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(done) : "r"(smem_addr(b)), "r"(parity) : "memory");
    } while (!done);
}
// One box (bytes `x`.. of rows `row`..) into this CTA's shared memory; `b` counts the bytes in.
__device__ __forceinline__ void tma_load(void* dst, const CUtensorMap* map, int x, int row, std::uint64_t* b) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(smem_addr(dst)), "l"(map), "r"(x), "r"(row),
                 "r"(smem_addr(b)) : "memory");
}

// Descriptors in global memory were written by ordinary stores or copies; this makes them visible to the copy engine.
__device__ __forceinline__ void acquire_map(const CUtensorMap* map) { asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0], 128;" ::"l"(map) : "memory"); }

// c += (A scale_a)(B scale_b), MMA step S (0 or 1) of a stage.
//   scale_a: NVFP4  threads 2S, 2S+1 of a quad hold the 4 scale bytes of rows g and g + 8 for step S
//            MX*    threads 0, 1 hold the scale bytes of both steps
//   scale_b: NVFP4  thread S of a quad holds the 4 bytes of column g for step S;  MX*  thread 0 holds both steps
template <class F, int S>
__device__ __forceinline__ void mma_step(float (&c)[4], const std::uint32_t (&a)[4], const std::uint32_t (&b)[2], std::uint32_t sa, std::uint32_t sb) {
    if constexpr (F::kValueBits == 8) {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%12,0}, %11, {%12,0};"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb), "n"(S));
    } else if constexpr (F::kScaleBytes == 4) {
        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%12,0}, %11, {%12,0};"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb), "n"(2 * S));
    } else {
        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,%12}, %11, {0,%12};"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb), "n"(S));
    }
}

// ============================================================================
// Shared-memory loads
// ============================================================================
// Values arrive with CU_TENSOR_MAP_SWIZZLE_64B: 16-byte chunk c of row r sits at chunk c ^ ((r / 2) % 4) of its 64-byte line. The eight
// rows of a fragment therefore hit eight different 16-byte banks, and all rows that one lane touches are equal mod 8, so the XOR term
// is one constant per lane. Scales are not swizzled: kScaleBytes per row, contiguous.
__device__ __forceinline__ std::uint32_t ld32(const std::uint8_t* p) { return *reinterpret_cast<const std::uint32_t*>(p); }

template <class F>
__device__ __forceinline__ std::uint32_t load_scale_a(const std::uint8_t* s, int row, int tg) {
    const std::uint8_t* p = s + F::kScaleBytes * (row + 8 * (tg & 1));
    if constexpr (F::kScaleBytes == 8) return ld32(p + 4 * (tg >> 1));
    else if constexpr (F::kScaleBytes == 4) return ld32(p);
    else return *reinterpret_cast<const std::uint16_t*>(p);
}
template <class F>
__device__ __forceinline__ std::uint32_t load_scale_b(const std::uint8_t* s, int row, int tg) {
    const std::uint8_t* p = s + F::kScaleBytes * row;
    if constexpr (F::kScaleBytes == 8) return ld32(p + 4 * (tg & 1));
    else if constexpr (F::kScaleBytes == 4) return ld32(p);
    else return *reinterpret_cast<const std::uint16_t*>(p);
}

template <class F, int S, int NA, int NB>
__device__ __forceinline__ void half_stage(float (&c)[NA][NB][4], const std::uint8_t* a_val, const std::uint8_t* b_val, const std::uint8_t* b_scale, const std::uint32_t (&sa)[NA],
                                           int swz, int tg) {
    const int c0 = 16 * ((2 * S) ^ swz) + 4 * tg, c1 = 16 * ((2 * S + 1) ^ swz) + 4 * tg;
    std::uint32_t a[NA][4];
#pragma unroll
    for (int i = 0; i < NA; ++i) {
        a[i][0] = ld32(a_val + 64 * (16 * i) + c0);
        a[i][1] = ld32(a_val + 64 * (16 * i + 8) + c0);
        a[i][2] = ld32(a_val + 64 * (16 * i) + c1);
        a[i][3] = ld32(a_val + 64 * (16 * i + 8) + c1);
    }
#pragma unroll
    for (int j = 0; j < NB; ++j) {
        const std::uint32_t b[2] = {ld32(b_val + 64 * (8 * j) + c0), ld32(b_val + 64 * (8 * j) + c1)}, sb = load_scale_b<F>(b_scale, 8 * j, tg);
#pragma unroll
        for (int i = 0; i < NA; ++i) mma_step<F, S>(c[i][j], a[i], b, sa[i], sb);
    }
}

// ============================================================================
// Schedule
// ============================================================================
// Output tile of a CTA: BM x BN, split over PM x PN consumer warps. STAGES ring slots of one K stage each. TURN_ROWS: see flush_warp().
template <int BM_, int BN_, int PM_, int PN_, int STAGES_, int TURN_ROWS_ = 0>
struct FpTile {
    static constexpr int BM = BM_, BN = BN_, PM = PM_, PN = PN_, STAGES = STAGES_, WM = BM / PM, WN = BN / PN, CONSUMERS = PM * PN;
    // Registers. The register file has four partitions of 512 registers per lane, and a warp lives in one of them. With 8 consumer warps the
    // producer is a group of four warps (one works, three exit): the kernel starts with 168 registers per thread, the producers give theirs
    // back and the consumers grow, 3 * 168 = 40 + 2 * 232 per partition. With 4 consumer warps one extra warp is enough.
    static constexpr bool REBALANCE = CONSUMERS == 8;
    static constexpr int PRODUCERS = REBALANCE ? 4 : 1, THREADS = 32 * (CONSUMERS + PRODUCERS);
    // CTAs that must fit on one SM: bounds the registers. The 16-row tiles (M <= 16) get 64: 1024 threads of 64 registers fill an SM.
    static constexpr int PER_SM = BM == 16 ? (1024 + THREADS - 1) / THREADS : !REBALANCE && STAGES * (BM + BN) <= 672 ? 2 : 1;
    static_assert(WM % 16 == 0 && WN % 16 == 0 && STAGES >= 2);
    // A ring slot: values of the X rows and the W rows, then their scales. The copy engine wants destinations on multiples of 128 bytes.
    template <class F> __host__ __device__ static constexpr int x_scale_bytes() { return (F::kScaleBytes * BM + 127) / 128 * 128; }
    template <class F> __host__ __device__ static constexpr int scale_slot() { return x_scale_bytes<F>() + (F::kScaleBytes * BN + 127) / 128 * 128; }
    static constexpr int TURN_ROWS = TURN_ROWS_, TURN_BYTES = 4 * TURN_ROWS * WN;  // per consumer warp
    template <class F> static constexpr int smem_bytes() { return CONSUMERS * TURN_BYTES + STAGES * (64 * (BM + BN) + scale_slot<F>() + 16); }
};

// SCHEDULE. The output tiles are numbered. As many rounds of whole tiles as fit are dealt out in turn (CTA b gets tiles b, b + grid, ...), so
// CTAs that run side by side share a tile of W or X while it is in the L2. The K stages of the tiles that remain form one sequence, and
// every CTA gets an equal part of it: all SMs finish together even if the tiles do not divide evenly or there are fewer tiles than SMs. A
// cut closer than `snap` stages to a tile edge moves there.
//
// MERGING. progress[tile][consumer warp] counts the K stages that are already in y. A warp that holds a whole tile stores it and does not
// touch the word. Otherwise it takes the word as a lock (bit 31); the first part stores, later parts add, and the part that completes the
// count puts the word back to zero. A sum over experts is merged the same way. Two parts give the same bits in either order. Three or more
// are added in the order in which they arrive, so the last bits differ from run to run. With snap = 1 << 20 no tile is cut and launches without
// a sum are bit-identical; a sum over three or more experts still depends on the order.
struct alignas(64) GemmParams {
    unsigned long long stage_magic, inner_magic, plane_magic;  // t / d = t * ceil(2^32 / d) >> 32: a runtime division would compile to F2I
    float* y;
    const float* gate;
    std::uint32_t* progress;
    const std::int32_t* ids;  // expert of each slot; ids[e] < 0: slot e is empty; nullptr: dense
    float alpha;
    int M, N, stages, inner, plane, experts;
    int whole, part, extra, snap;  // tiles = whole + rest; whole is a multiple of the grid; rest * stages = part * CTAs + extra
    bool m_inner, shared_x, sum, late_trigger;
};

__host__ __device__ __forceinline__ int div_magic(int t, unsigned long long magic) { return static_cast<int>(static_cast<unsigned>(t) * magic >> 32); }
inline unsigned long long make_magic(int d) { return ((1ull << 32) + d - 1) / d; }  // exact while t * d < 2^32

struct TilePos { int e, m0, n0; };
template <class T>
__device__ __forceinline__ TilePos tile_pos(const GemmParams& g, int t) {
    const int e = div_magic(t, g.plane_magic), r = t - e * g.plane, o = div_magic(r, g.inner_magic), i = r - o * g.inner;
    return {e, (g.m_inner ? i : o) * T::BM, (g.m_inner ? o : i) * T::BN};
}
// Where CTA b's part of the remaining tiles starts, counted in stages.
__device__ __forceinline__ int cut_point(const GemmParams& g, int b) {
    const int c = b * g.part + min(b, g.extra), t = div_magic(c, g.stage_magic), d = c - t * g.stages;
    return d < g.snap ? c - d : g.stages - d < g.snap ? c - d + g.stages : c;
}

// The pieces of work of one CTA, in order: K stages [u0, u1) of a tile. Producer and consumers walk through the same list.
struct Work {
    int tile, u0, u1, at, end;
    __device__ __forceinline__ Work(const GemmParams& g)
        : tile(static_cast<int>(blockIdx.x) - static_cast<int>(gridDim.x)), u0(0), u1(0), at(cut_point(g, blockIdx.x)), end(cut_point(g, blockIdx.x + 1)) {}
    __device__ __forceinline__ bool next(const GemmParams& g) {
        tile += gridDim.x;
        if (tile < g.whole) {
            u0 = 0;
            u1 = g.stages;
            return true;
        }
        if (at >= end) return false;
        const int t = div_magic(at, g.stage_magic), base = t * g.stages;
        tile = g.whole + t;
        u0 = at - base;
        u1 = min(g.stages, end - base);
        at = base + u1;
        return true;
    }
    __device__ __forceinline__ bool last(const GemmParams& g) const { return tile + static_cast<int>(gridDim.x) >= g.whole && at >= end; }  // no piece follows
};

// Accumulators of one warp into y. In every 16 x 8 fragment, lane 4 * grp + tg holds rows grp and grp + 8 of columns 2 * tg and 2 * tg + 1,
// so a direct store is eight pieces of 32 bytes. With T::TURN_ROWS > 0 that many rows at a time go through `turn`, TURN_BYTES of shared
// memory, and a store instruction then covers two rows of 256 bytes (WN = 64). That is 4 to 10% faster per launch on the RTX 5090 for
// 256 x 128 and 192 x 192 tiles and for small batches, and slower for tiles whose warps hold few or odd columns: chosen per tile.
__device__ __forceinline__ void red_add2(float* p, float a, float b) { asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};" ::"l"(p), "f"(a), "f"(b) : "memory"); }
__device__ __forceinline__ void red_add4(float* p, const float4& v) {
    asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}

template <class T, int NA, int NB>
__device__ __forceinline__ void flush_warp(const GemmParams& g, const float (&c)[NA][NB][4], float* turn, int tile, int entries, int active, int warp, int lane) {
    constexpr std::uint32_t kLocked = 0x80000000u;
    const TilePos p = tile_pos<T>(g, tile);
    const int grp = lane >> 2, tg = lane & 3, m0 = p.m0 + (warp % T::PM) * T::WM, n0 = p.n0 + (warp / T::PM) * T::WN;
    float* y = g.y + static_cast<std::size_t>(g.sum ? 0 : p.e) * g.M * g.N;
    const int need = g.sum ? active * g.stages : g.stages;
    std::uint32_t* word = g.progress + (g.sum ? tile - p.e * g.plane : tile) * T::CONSUMERS + warp;
    const bool partial = entries < need;
    std::uint32_t merged = 0;
    if (partial) {  // the holder of the lock is a running warp that is just storing its part
        if (lane == 0) {
            do merged = atomicOr(word, kLocked); while (merged & kLocked);
            __threadfence();
        }
        merged = __shfl_sync(0xFFFFFFFFu, merged, 0);
        __syncwarp();
    }
    const auto put = [&](int m, int n, float v) {  // one value, anywhere
        if (m >= g.M || n >= g.N) return;
        float* q = y + static_cast<std::size_t>(m) * g.N + n;
        if (merged) atomicAdd(q, v);
        else *q = v;
    };
    if constexpr (T::TURN_ROWS == 0) {
        const bool pairs = m0 + T::WM <= g.M && n0 + T::WN <= g.N && (g.N & 1) == 0 && (reinterpret_cast<std::uintptr_t>(g.y) & 7) == 0;
        const int m = m0 + grp, n = n0 + 2 * tg;
        const std::size_t down = static_cast<std::size_t>(8) * g.N;
        float* corner = y + static_cast<std::size_t>(m) * g.N + n;
#pragma unroll
        for (int i = 0; i < NA; ++i) {
            const int mi = m + 16 * i;
            float s0 = g.alpha, s1 = g.alpha;
            if (g.gate) {
                if (mi < g.M) s0 *= g.gate[p.e * g.M + mi];
                if (mi + 8 < g.M) s1 *= g.gate[p.e * g.M + mi + 8];
            }
#pragma unroll
            for (int j = 0; j < NB; ++j) {
                const float r0 = s0 * c[i][j][0], r1 = s0 * c[i][j][1], r2 = s1 * c[i][j][2], r3 = s1 * c[i][j][3];
                if (pairs) {
                    float *y0 = corner + 2 * i * down + 8 * j, *y8 = y0 + down;
                    if (merged == 0) {
                        *reinterpret_cast<float2*>(y0) = make_float2(r0, r1);
                        *reinterpret_cast<float2*>(y8) = make_float2(r2, r3);
                    } else {
                        red_add2(y0, r0, r1);
                        red_add2(y8, r2, r3);
                    }
                } else {
                    put(mi, n + 8 * j, r0);
                    put(mi, n + 8 * j + 1, r1);
                    put(mi + 8, n + 8 * j, r2);
                    put(mi + 8, n + 8 * j + 1, r3);
                }
            }
        }
    } else {
        constexpr int R = T::TURN_ROWS, V = T::WN / 4, COUNT = R * V;  // V vectors of four floats per row
        const bool vectors = n0 + T::WN <= g.N && (g.N & 3) == 0 && (reinterpret_cast<std::uintptr_t>(g.y) & 15) == 0;
#pragma unroll
        for (int i = 0; i < 2 * NA; ++i) {  // rows 8 * i .. 8 * i + 7
            const int mine = m0 + 8 * i + grp;
            float scale = g.alpha;
            if (g.gate && mine < g.M) scale *= g.gate[p.e * g.M + mine];
#pragma unroll
            for (int first = 0; first < 8; first += R) {
                if (grp >= first && grp < first + R) {
#pragma unroll
                    for (int j = 0; j < NB; ++j) {
                        const float* r = &c[i >> 1][j][2 * (i & 1)];
                        *reinterpret_cast<float2*>(turn + (grp - first) * T::WN + 8 * j + 2 * tg) = make_float2(scale * r[0], scale * r[1]);
                    }
                }
                __syncwarp();
#pragma unroll
                for (int v0 = 0; v0 < COUNT; v0 += 32) {
                    const int v = v0 + lane, row = v / V, m = m0 + 8 * i + first + row, n = n0 + 4 * (v % V);
                    if (v >= COUNT || m >= g.M) continue;
                    const float4 value = *reinterpret_cast<const float4*>(turn + 4 * v);
                    if (vectors) {
                        float* q = y + static_cast<std::size_t>(m) * g.N + n;
                        if (merged == 0) *reinterpret_cast<float4*>(q) = value;
                        else red_add4(q, value);
                    } else {
                        put(m, n, value.x);
                        put(m, n + 1, value.y);
                        put(m, n + 2, value.z);
                        put(m, n + 3, value.w);
                    }
                }
                __syncwarp();
            }
        }
    }
    if (partial) {
        __threadfence();
        __syncwarp();
        if (lane == 0) {
            const std::uint32_t now = merged + static_cast<std::uint32_t>(entries);
            atomicExch(word, now == static_cast<std::uint32_t>(need) ? 0u : now);  // also releases the lock
        }
    }
}

// Number of slots that hold an expert.
__device__ __forceinline__ int active_slots(const GemmParams& g) {
    if (!g.sum || g.ids == nullptr) return g.experts;
    int n = 0;
    for (int e = 0; e < g.experts; ++e) n += g.ids[e] >= 0;
    return n;
}

// A sum without any expert is zero.
__device__ __forceinline__ void zero_result(const GemmParams& g, int threads) {
    pdl_wait();
    const std::size_t count = static_cast<std::size_t>(g.M) * g.N;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * threads + threadIdx.x; i < count; i += static_cast<std::size_t>(gridDim.x) * threads) g.y[i] = 0.0f;
}

// ============================================================================
// Kernel
// ============================================================================
struct alignas(64) FpParams {
    CUtensorMap w_val, w_scale, x_val, x_scale;
    const CUtensorMap* expert_maps;  // two descriptors (values, scales) per resident expert, in device memory; used if g.ids is set
    GemmParams g;
};

template <class F, class T>
__global__ void __launch_bounds__(T::THREADS, T::PER_SM) tma_fp_gemm_kernel(const __grid_constant__ FpParams a) {
    constexpr int S = T::STAGES, SB = F::kScaleBytes, SLOT_V = 64 * (T::BM + T::BN), SLOT_S = T::template scale_slot<F>(), W_SCALES = T::template x_scale_bytes<F>();
    constexpr int X_BYTES = (64 + SB) * T::BM, W_BYTES = (64 + SB) * T::BN, REC = SB * F::kRowGroup;
    // S value slots (X rows, W rows), S scale slots, turning buffers, barriers. Nothing is static, so smem_bytes() is all there is.
    extern __shared__ __align__(1024) std::uint8_t sm[];
    std::uint8_t *scales = sm + S * SLOT_V, *turn = scales + S * SLOT_S;
    std::uint64_t *full = reinterpret_cast<std::uint64_t*>(turn + T::CONSUMERS * T::TURN_BYTES), *empty = full + S;
    const GemmParams& g = a.g;

    if (!g.late_trigger) pdl_trigger();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int q = 0; q < S; ++q) { mbar_init(&full[q], 1); mbar_init(&empty[q], T::CONSUMERS); }
    }
    __syncthreads();
    // Each role builds its own "work" after its register change: a common one before the change makes ptxas spill.
    if (warp >= T::CONSUMERS) {
        // ---- producer ----
        if constexpr (T::REBALANCE) asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
        if (threadIdx.x != 32 * T::CONSUMERS) return;
        Work work(g);
        auto load_w = [&](int slot, const TilePos& p, int u) {
            const CUtensorMap* v = g.ids ? a.expert_maps + 2 * g.ids[p.e] : &a.w_val;
            tma_load(sm + slot * SLOT_V + 64 * T::BM, v, 64 * u, p.n0, &full[slot]);
            tma_load(scales + slot * SLOT_S + W_SCALES, v + 1, REC * u, p.n0 / F::kRowGroup, &full[slot]);
        };
        auto load_x = [&](int slot, const TilePos& p, int u) {
            const int row = p.m0 + (g.shared_x ? 0 : p.e * x_row_stride<F>(g.M));
            tma_load(sm + slot * SLOT_V, &a.x_val, 64 * u, row, &full[slot]);
            tma_load(scales + slot * SLOT_S, &a.x_scale, REC * u, row / F::kRowGroup, &full[slot]);
        };
        int slot = 0, issued = 0, early = -1;
        std::uint32_t phase = 1;  // parity of the empty-phase to wait for; the first S stages need no wait
        while (work.next(g)) {
            const TilePos p = tile_pos<T>(g, work.tile);
            if (early < 0) {  // a dense W is never written by the kernel in front, so its first stages are fetched before the PDL wait
                early = g.ids ? 0 : min(S, work.u1 - work.u0);
                for (int q = 0; q < early; ++q) { mbar_expect(&full[q], W_BYTES); load_w(q, p, work.u0 + q); }
                pdl_wait();
            }
            if (g.ids) {
                if (g.ids[p.e] < 0) continue;
                acquire_map(a.expert_maps + 2 * g.ids[p.e]);
                acquire_map(a.expert_maps + 2 * g.ids[p.e] + 1);
            }
            for (int u = work.u0; u < work.u1; ++u) {
                if (issued >= S) mbar_wait(&empty[slot], phase);
                mbar_expect(&full[slot], issued < early ? X_BYTES : X_BYTES + W_BYTES);
                if (issued >= early) load_w(slot, p, u);
                load_x(slot, p, u);
                mbar_arrive(&full[slot]);
                ++issued;
                if (++slot == S) { slot = 0; phase ^= 1u; }
            }
        }
        return;
    }

    // ---- consumers ----
    if constexpr (T::REBALANCE) asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
    Work work(g);
    constexpr int NA = T::WM / 16, NB = T::WN / 8;
    const int grp = lane >> 2, tg = lane & 3, swz = (grp >> 1) & 3;
    const int row_a = (warp % T::PM) * T::WM + grp, row_b = (warp / T::PM) * T::WN + grp;
    if (g.ids) pdl_wait();  // ids may still be written by the kernel in front
    const int active = active_slots(g);
    if (g.sum && active == 0) return zero_result(g, 32 * T::CONSUMERS);
    int slot = 0;
    std::uint32_t phase = 0;
    while (work.next(g)) {
        if (g.ids && g.ids[div_magic(work.tile, g.plane_magic)] < 0) continue;
        float c[NA][NB][4];
#pragma unroll
        for (int i = 0; i < NA; ++i)
#pragma unroll
            for (int j = 0; j < NB; ++j)
#pragma unroll
                for (int q = 0; q < 4; ++q) c[i][j][q] = 0.0f;
        for (int u = work.u0; u < work.u1; ++u) {
            mbar_wait(&full[slot], phase);
            const std::uint8_t *v = sm + slot * SLOT_V, *s = scales + slot * SLOT_S;
            std::uint32_t sa[NA];
#pragma unroll
            for (int i = 0; i < NA; ++i) sa[i] = load_scale_a<F>(s, row_a + 16 * i, tg);
            half_stage<F, 0>(c, v + 64 * row_a, v + 64 * (T::BM + row_b), s + W_SCALES + SB * row_b, sa, swz, tg);
            half_stage<F, 1>(c, v + 64 * row_a, v + 64 * (T::BM + row_b), s + W_SCALES + SB * row_b, sa, swz, tg);
            __syncwarp();
            if (lane == 0) mbar_arrive(&empty[slot]);
            if (++slot == S) { slot = 0; phase ^= 1u; }
        }
        // y may be in use by the kernel in front; the wait returns at once after the first tile
        if (g.late_trigger && work.last(g)) pdl_wait_fence_trigger();
        else pdl_wait();
        flush_warp<T>(g, c, reinterpret_cast<float*>(turn + warp * T::TURN_BYTES), work.tile, work.u1 - work.u0, active, warp, lane);
    }
}
// ============================================================================
// Host side
// ============================================================================
inline cudaError_t encode_map(CUtensorMap* map, const std::uint8_t* base, std::size_t row_bytes, int rows, int box_bytes, int box_rows, bool swizzle) {
    using Encode = decltype(&cuTensorMapEncodeTiled);
    static const Encode encode = [] {
        void* fp = nullptr;
        cudaDriverEntryPointQueryResult q{};
        return cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fp, 12000, cudaEnableDefault, &q) == cudaSuccess ? reinterpret_cast<Encode>(fp) : nullptr;
    }();
    if (encode == nullptr) return cudaErrorSymbolNotFound;
    const cuuint64_t dims[2] = {row_bytes, static_cast<cuuint64_t>(rows)}, strides[1] = {row_bytes};
    const cuuint32_t box[2] = {static_cast<cuuint32_t>(box_bytes), static_cast<cuuint32_t>(box_rows)}, step[2] = {1, 1};
    const CUresult rc = encode(map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<std::uint8_t*>(base), dims, strides, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE,
                               swizzle ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    return rc == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue;
}

struct FpMatrix { const std::uint8_t *values, *scales; };  // 128-byte aligned planes in the layout described at the top

// How the work is cut. Everything a launch decides besides the problem itself.
struct FpConfig {
    int tile = 0;               // index into fp_tiles<F>()
    int ctas_per_sm = 1;
    int snap = 1;               // K stages; 1 << 20 keeps every tile in one piece: slower, but the results are bit-identical (see MERGING)
    bool m_inner = true;        // number the tiles along M first
    bool late_trigger = true;   // let the next kernel start only after this one's own wait and its last tile; false is not safe for every successor
};
// Y[e][m][n] = alpha * gate[e][m] * sum_k X[..][k] * W_e[n][k], or its sum over e. Same meaning of shared_x, gate, sum and of negative ids
// as in GroupedGemv; expert_maps comes from encode_expert(), on the device, two descriptors per expert id.
struct FpGemm {
    FpMatrix w, x;
    const CUtensorMap* expert_maps = nullptr;
    const std::int32_t* ids = nullptr;
    int experts = 1;
    const float* gate = nullptr;
    float* y = nullptr;
    int M = 0, N = 0, K = 0;
    float alpha = 1.0f;
    bool shared_x = true, sum = false;
    std::uint32_t* progress = nullptr;  // progress_words() words, zero before the first launch; every launch leaves them zero. Not shared by parallel launches
};

struct FpTileInfo {
    int bm, bn, pm, pn, stages, smem, threads;
    void (*kernel)(FpParams);
};
template <class F, class T> inline FpTileInfo fp_tile_info() {
    static_assert(T::template smem_bytes<F>() <= kMaxSmemPerCta, "the ring does not fit into shared memory");
    return {T::BM, T::BN, T::PM, T::PN, T::STAGES, T::template smem_bytes<F>(), T::THREADS, tma_fp_gemm_kernel<F, T>};
}

// The tiles this file offers. Large batches want large tiles (fewer bytes copied per product), small ones enough tiles for every SM.
template <class F>
inline const FpTileInfo* fp_tiles(int* count = nullptr) {
    static const FpTileInfo list[] = {
        fp_tile_info<F, FpTile<16, 64, 1, 2, 4, 8>>(),   fp_tile_info<F, FpTile<16, 128, 1, 4, 4, 8>>(),  fp_tile_info<F, FpTile<64, 64, 2, 2, 3>>(),
        fp_tile_info<F, FpTile<128, 64, 2, 2, 3>>(),  fp_tile_info<F, FpTile<128, 96, 2, 2, 3>>(),  fp_tile_info<F, FpTile<128, 128, 2, 2, 3>>(),
        fp_tile_info<F, FpTile<256, 96, 4, 2, 3>>(),  fp_tile_info<F, FpTile<256, 128, 4, 2, 3, 8>>(), fp_tile_info<F, FpTile<256, 160, 4, 2, 3>>(),
        fp_tile_info<F, FpTile<192, 192, 2, 4, 3, 8>>()};
    if (count) *count = static_cast<int>(sizeof(list) / sizeof(list[0]));
    return list;
}

// Enough words for every tile of fp_tiles().
inline std::size_t progress_words(int M, int N, int experts) {
    return static_cast<std::size_t>(experts) * ((M + 15) / 16) * ((N + 63) / 64) * 8;
}

template <class F>
inline cudaError_t encode_pair(CUtensorMap* values, CUtensorMap* scales, const FpMatrix& a, int rows, int K, int box_rows) {
    const cudaError_t e = encode_map(values, a.values, value_row_bytes<F>(K), rows, 64, box_rows, true);
    if (e != cudaSuccess) return e;
    constexpr int kRec = F::kRowGroup * F::kScaleBytes;
    return encode_map(scales, a.scales, static_cast<std::size_t>(K / F::kStageK) * kRec, (rows + F::kRowGroup - 1) / F::kRowGroup, kRec, box_rows / F::kRowGroup, false);
}

// Deals the tiles out to at most `ctas` CTAs. Returns the grid, or 0 if the problem is too large for make_magic().
inline int plan_work(GemmParams& g, int bm, int bn, int experts, int stages, int ctas, int snap, bool m_inner) {
    const int tm = (g.M + bm - 1) / bm, tn = (g.N + bn - 1) / bn;
    g.experts = experts;
    g.stages = stages;
    g.m_inner = m_inner;
    g.inner = m_inner ? tm : tn;
    g.plane = tm * tn;
    const long long tiles = static_cast<long long>(g.plane) * experts, widest = g.plane > stages ? g.plane : stages;
    if (tiles * stages * widest >= (1ll << 32)) return 0;
    g.snap = g.progress && snap < stages ? snap : stages;
    const int count = static_cast<int>(tiles), most = g.snap < stages ? count * stages : count, grid = ctas < most ? ctas : most, rest = count % grid * stages;
    g.whole = count / grid * grid;
    g.part = rest / grid;
    g.extra = rest % grid;
    g.stage_magic = make_magic(stages);
    g.inner_magic = make_magic(g.inner);
    g.plane_magic = make_magic(g.plane);
    return grid;
}

template <class F>
inline cudaError_t encode_expert(CUtensorMap out[2], const FpMatrix& w, const FpTileInfo& t, int N, int K) {
    return encode_pair<F>(&out[0], &out[1], w, N, K, t.bn);
}
template <class F>
inline cudaError_t launch_fp_tile(const FpGemm& p, const FpTileInfo& t, const FpConfig& c, int sm_count, cudaStream_t stream, bool pdl) {
    if (p.M < 1 || p.N < 1 || p.K < F::kStageK || p.K % F::kStageK != 0 || p.experts < 1 || (p.ids != nullptr) != (p.expert_maps != nullptr)) return cudaErrorInvalidValue;
    if (p.ids == nullptr && p.experts != 1) return cudaErrorInvalidValue;
    if (p.sum && p.experts > 1 && p.progress == nullptr) return cudaErrorInvalidValue;
    FpParams a{};
    GemmParams& g = a.g;
    g.M = p.M; g.N = p.N; g.y = p.y; g.gate = p.gate; g.ids = p.ids; g.alpha = p.alpha;
    g.progress = p.progress;
    g.shared_x = p.shared_x;
    g.sum = p.sum;
    g.late_trigger = c.late_trigger;
    const int grid = plan_work(g, t.bm, t.bn, p.experts, p.K / F::kStageK, c.ctas_per_sm * sm_count, c.snap, c.m_inner);
    if (grid == 0) return cudaErrorInvalidValue;
    a.expert_maps = p.expert_maps;
    cudaError_t e = cudaSuccess;
    if (p.ids == nullptr) e = encode_pair<F>(&a.w_val, &a.w_scale, p.w, p.N, p.K, t.bn);
    if (e == cudaSuccess) e = encode_pair<F>(&a.x_val, &a.x_scale, p.x, p.shared_x ? p.M : x_row_stride<F>(p.M) * p.experts, p.K, t.bm);
    if (e != cudaSuccess) return e;
    return launch(t.kernel, dim3(grid), dim3(t.threads), t.smem, stream, pdl, a);
}

// ============================================================================
// Default configuration
// ============================================================================
// Estimated microseconds per launch. The constants were fitted to about 35000 timings of NVFP4, MXFP4 and MXFP8 (768 to 13824 rows, K = 768 to
// 13824, seven cards from 30 to 188 SMs, chains with an empty L2). Time per K stage is the same for all three formats. The configuration with
// the lowest estimate is on average 2.3% slower than the best measured one for M >= 128 (1% for M >= 2048, 5% at M = 128) and 6% for M <= 16.
// On the RTX 5060 Ti it is about 9% for M <= 128, and at M = 128 often slower than Wave 1's kernel: on cards with few SMs take the measured
// configuration from the generated table there, or Wave 1's kernel. For all shapes in the table the measured configuration is the better choice.
struct TileCost { float full, part, merge; };  // tensor rate on a full and on a partly filled grid (FP4 products per clock and SM), us per extra part of a tile
struct CostModel { float late_full, late_part, two, l2, dram, store, piece, start, power, store_all, out; };

inline double rated_read_gbs(const Card& c) { return c.sm_count >= 140 ? 1792 : c.sm_count >= 80 ? 960 : c.sm_count >= 64 ? 896 : c.sm_count >= 44 ? 672 : 448; }

template <class F>
inline double estimate_us(const Card& card, const FpGemm& p, const FpTileInfo& t, const TileCost& r, const FpConfig& c) {
    const CostModel large = {0.7525f, 1.136f, 1.088f, 5903, 0.638f, 14.26f, 0.1834f, 1.202f, 0.4856f, 3366, 0.01975f};
    const CostModel small = {0.3186f, 0.8105f, 0.8688f, 4370, 0.6979f, 63.86f, 1.476f, 0.03292f, 0.1343f, 7051, 0.008669f};
    const CostModel& k = t.bm == 16 ? small : large;
    const double sm = card.sm_count, S = p.K / F::kStageK, area = static_cast<double>(t.bm) * t.bn, clock = 2.5e3;  // cycles per us
    const double tiles = std::ceil(static_cast<double>(p.M) / t.bm) * std::ceil(static_cast<double>(p.N) / t.bn) * p.experts;
    const bool split = c.snap < S;
    const double grid = std::min(c.ctas_per_sm * sm, split ? tiles * S : tiles), whole = std::floor(tiles / grid), rest = tiles - whole * grid;
    const double stages = split ? whole * S + std::ceil(rest * S / grid) : std::ceil(tiles / grid) * S;
    const double parts = split && rest > 0 ? grid / rest : 0, pieces = split ? whole + (rest > 0) : std::ceil(tiles / grid);
    const bool full = grid >= c.ctas_per_sm * sm;
    double rate = full ? r.full : r.part;
    if (kSmemPerSm / t.smem > 1) {  // other CTAs fit next to this one: those of the next launch, unless the trigger is late
        if (full) rate *= c.ctas_per_sm > 1 ? k.two : c.late_trigger ? k.late_full : 1.0f;
        else if (c.late_trigger) rate *= k.late_part;
    }
    const double here = full ? c.ctas_per_sm : std::max(1.0, std::ceil(grid / sm)), l2 = std::pow(card.l2_bytes / 1e8, k.power);
    const double compute = here * area * 128 / (rate * clock), copy = grid * 72 * (t.bm + t.bn) / (k.l2 * 1e3 * l2);
    const double flush = std::max(here * area * 4 / (k.store * clock), grid * area * 4 / (k.store_all * 1e3 * l2));
    const double body = stages * std::pow(std::pow(compute, 5) + std::pow(copy, 5), 0.2) + pieces * (flush + k.piece) + parts * r.merge;
    const double bytes = static_cast<double>(value_row_bytes<F>(p.K) + p.K / F::kStageK * F::kScaleBytes) * p.N * p.experts;
    const double dram = (bytes + 4.0 * p.M * p.N * k.out) / (k.dram * rated_read_gbs(card) * 1e3);
    return std::pow(std::pow(body, 5) + std::pow(dram, 5), 0.2) + k.start;
}

// By default the kernel triggers only after its own wait and a fence, which is safe for every successor and right for serial launches. allow_early =
// true also considers a trigger at the start: only for successors that read nothing that the kernel IN FRONT of this one wrote. Never sets a
// configuration that needs p.progress if there is none.
template <class F>
inline FpConfig default_config(const Card& card, const FpGemm& p, bool allow_early = false) {
    static const TileCost cost[] = {{636, 336, 0.86f}, {696, 638, 0.83f}, {919, 863, 0.73f}, {1459, 1260, 1.08f}, {1649, 1420, 1.15f},
                                    {1700, 1841, 1.13f}, {1929, 2076, 1.42f}, {1999, 2139, 1.29f}, {1977, 2050, 3.60f}, {1992, 2057, 2.51f}};  // order of fp_tiles()
    int count;
    const FpTileInfo* list = fp_tiles<F>(&count);
    // Whatever is numbered second is read again in every round of tiles, so that should be the smaller matrix once the two do not fit into the L2.
    const double w = static_cast<double>(p.N) * p.experts, x = static_cast<double>(p.M) * (p.shared_x ? 1 : p.experts);
    const double row = static_cast<double>(value_row_bytes<F>(p.K) + p.K / F::kStageK * F::kScaleBytes);
    FpConfig best;
    best.m_inner = p.M > 128 && w * row > 0.35 * card.l2_bytes && w > x;
    double least = 1e300;
    for (int i = 0; i < count; ++i) {
        if ((list[i].bm == 16) != (p.M <= 16)) continue;
        for (int per_sm = 1; per_sm <= std::min(kSmemPerSm / list[i].smem, p.M <= 16 ? 3 : 2); ++per_sm)
            for (const int snap : {3, 1 << 20})
                for (const bool late : {true, false}) {  // at equal cost the late one: it is safe for every successor
                    if ((snap == 3 && p.progress == nullptr) || (!late && !allow_early)) continue;
                    FpConfig c = best;
                    c.tile = i; c.ctas_per_sm = per_sm; c.snap = snap; c.late_trigger = late;
                    const double us = estimate_us<F>(card, p, list[i], cost[i], c);
                    if (us < 0.999 * least) { least = us; best = c; }
                }
    }
    return best;
}

template <class F>
inline cudaError_t launch_fp_gemm(const FpGemm& p, const FpConfig& c, const Card& card, cudaStream_t stream, bool pdl) {
    int count;
    const FpTileInfo* list = fp_tiles<F>(&count);
    if (c.tile < 0 || c.tile >= count) return cudaErrorInvalidValue;
    return launch_fp_tile<F>(p, list[c.tile], c, card.sm_count, stream, pdl);
}
}  // namespace strata::cuda::sm120_v3::gemm
