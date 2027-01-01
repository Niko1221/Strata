#pragma once
// tma_quant_gemm.cuh - prefill GEMM on codebook-quantised and Q4_K weights for NVIDIA Blackwell (sm_120a), on the INT8 tensor cores.
//
//   Y[e][m][n] = sum_k X[..][k] * W_e[n][k]          X: ActQ81, Y: FP32, W: IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S or Q4_K blocks
//
// USAGE
//   1. Once, at load time:  Book book;  register_book(Format::kIQ2_XXS, mag, 256, 8, unit, &book);         (Q4_K needs no book)
//   2. Once per stream:     progress = progress_words(M, N, experts) words of device memory, set to zero. Every launch leaves them zero.
//   3. Per shape:           Config c = default_config(card, format, M, N, K, experts);  c.book = book;  c.progress = progress;
//   4. Per launch:          cudaError_t e = launch(gemv, c, stream, pdl);
//
// CONTRACT
//   Weights   rows of K / 256 blocks without padding, 16-byte aligned, readable up to the next multiple of 16 bytes after the end.
//   X         q and meta 16-byte aligned. K is a multiple of 256, N a multiple of 8; M is arbitrary.
//   Y         8-byte aligned, rows of N values without padding.
//   PDL       with pdl = true the kernel may start before its predecessor has finished. Before the wait it reads only the codebook, which therefore
//             must not be written by a kernel of the same chain. Everything else is read and written after the wait.
//
// HOW IT WORKS
//   A CTA has 8 consumer warps and 4 decoder warps, joined by a ring of slots in shared memory. A slot holds 64 columns of k ("stage") for the
//   BM rows of X and the BN rows of W of one output tile. One decoder thread has the tensor copy engine fetch the int8 codes of X; the
//   decoders read the packed weights, write them to the slot as int8 levels, and put the scales next to them. The consumers only multiply.
//   Two mbarriers per slot say "full" and "empty"; no block-wide barrier runs inside the loop.
//
//   ARITHMETIC. Every 32 weights and every 32 activations have their own scale, so each block of 32 is one exact integer product. The
//   accumulator operand of the MMA is the constant 0x4B400000: read as FP32, the result is 1.5 * 2^23 + sum. The FMA that applies the weight
//   scale subtracts the constant again, so the conversion to FP32 costs nothing. A second FMA applies the activation scale and adds.
#include "sm120_common.cuh"

#include <cuda.h>  // CUtensorMap. The encoder is looked up at run time, so -lcuda is not needed.

#include <type_traits>

namespace strata::cuda::sm120_v3::qgemm {

// ============================================================================
// Formats
// ============================================================================
enum class Format : std::uint8_t { kIQ2_XXS, kIQ2_S, kIQ3_XXS, kIQ3_S, kQ4_K };

// kBlock: bytes per 256 weights. kTable: bytes of the magnitude table. kPlanes: numbers per 32 weights next to the levels
// (IQ2_S has a scale per 16 weights, Q4_K a scale and an offset).
struct IQ2_XXS { static constexpr Format kFormat = Format::kIQ2_XXS; static constexpr int kBlock = 66, kTable = 256 * 8, kPlanes = 1; };
struct IQ2_S { static constexpr Format kFormat = Format::kIQ2_S; static constexpr int kBlock = 82, kTable = 1024 * 8, kPlanes = 2; };
struct IQ3_XXS { static constexpr Format kFormat = Format::kIQ3_XXS; static constexpr int kBlock = 98, kTable = 256 * 4, kPlanes = 1; };
struct IQ3_S { static constexpr Format kFormat = Format::kIQ3_S; static constexpr int kBlock = 110, kTable = 512 * 4, kPlanes = 1; };
struct Q4_K { static constexpr Format kFormat = Format::kQ4_K; static constexpr int kBlock = 144, kTable = 0, kPlanes = 2; };

template <class F> constexpr bool kHalves = std::is_same<F, IQ2_S>::value;
template <class F> constexpr bool kOffset = std::is_same<F, Q4_K>::value;

struct Book {
    std::uint8_t* table = nullptr;  // device memory, owned by whoever called register_book()
    float unit = 1.0f;
};

// mag: codes x weights magnitudes, one byte each, in weight order. Every byte has to be in 1..63.
inline cudaError_t register_book(Format f, const std::uint8_t* mag, int codes, int weights, float unit, Book* out) {
    const int want = f == Format::kIQ2_XXS ? IQ2_XXS::kTable : f == Format::kIQ2_S ? IQ2_S::kTable : f == Format::kIQ3_XXS ? IQ3_XXS::kTable : f == Format::kIQ3_S ? IQ3_S::kTable : 0;
    if (want == 0 || codes * weights != want || mag == nullptr || out == nullptr) return cudaErrorInvalidValue;
    for (int i = 0; i < want; ++i)
        if (mag[i] < 1 || mag[i] > 63) return cudaErrorInvalidValue;
    cudaError_t e = cudaMalloc(&out->table, static_cast<std::size_t>(want));
    if (e == cudaSuccess) e = cudaMemcpy(out->table, mag, static_cast<std::size_t>(want), cudaMemcpyHostToDevice);
    out->unit = unit;
    return e;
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
__device__ __forceinline__ void mbar_arrive(std::uint64_t* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_addr(b)) : "memory"); }
__device__ __forceinline__ void mbar_wait(std::uint64_t* b, std::uint32_t parity) {
    std::uint32_t done;
    do {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(done) : "r"(smem_addr(b)), "r"(parity) : "memory");
    } while (!done);
}
// One box (64 bytes from column `x`, rows from `row`) into this CTA's shared memory; `b` counts the bytes in.
__device__ __forceinline__ void tma_load(void* dst, const CUtensorMap* map, int x, int row, std::uint64_t* b) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(smem_addr(dst)), "l"(map), "r"(x), "r"(row),
                 "r"(smem_addr(b)) : "memory");
}
// d = kRoundBiasBits + A * B with A = 16 rows, B = 8 columns, 32 values of k. A lane passes eight neighbouring bytes of k per row; the
// instruction calls them k = 4t..4t+3 and 4t+16..4t+19, which is the same sum as long as A and B agree.
__device__ __forceinline__ void mma_s8(int (&d)[4], uint2 a0, uint2 a8, uint2 b) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0.x), "r"(a8.x), "r"(a0.y), "r"(a8.y), "r"(b.x), "r"(b.y), "r"(kRoundBiasBits));
}
__device__ __forceinline__ int thread_index() {  // volatile, so that it is read where it is written
    int t;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
    return t;
}
template <typename T> __device__ __forceinline__ T ld(const std::uint8_t* p) { return *reinterpret_cast<const T*>(p); }

// ============================================================================
// Decoding
// ============================================================================
// 32 weights as signed bytes, k ascending, and the scale(s) of their block.
struct Levels {
    std::uint32_t w[8];
    float s0, s1;  // IQ2_S: scales of the first and the second 16 weights; the others use s0 only
};
// The packed bytes of 64 weights as they come from memory. Blocks are only 2-byte aligned, so the code and sign fields are covered by aligned
// 8-byte loads, none of which touches a 16-byte unit without a wanted byte. All fields of a block start at the same offset from a multiple of 8.
struct Raw { std::uint32_t code[6], sign[4], d, extra, low; };

__device__ __forceinline__ void load_span(const std::uint8_t* p, int bytes, std::uint32_t* out) {
    const std::uint64_t a = reinterpret_cast<std::uint64_t>(p);
#pragma unroll
    for (int i = 0; i <= bytes / 8; ++i) {
        const uint2 v = *reinterpret_cast<const uint2*>((i < bytes / 8 ? a + 8 * i : a + bytes - 1) & ~7ull);
        out[2 * i] = v.x;
        out[2 * i + 1] = v.y;
    }
}
__device__ __forceinline__ std::uint32_t span_word(const std::uint32_t* v, std::uint32_t low, int i) {
    return low & 4 ? __funnelshift_r(v[i + 1], v[i + 2], 8 * (low & 2)) : __funnelshift_r(v[i], v[i + 1], 8 * (low & 2));
}

// Weights 64 * u .. 64 * u + 63 of the 256-weight block at `blk`. IQ formats only.
template <class F>
__device__ __forceinline__ Raw load_raw(const std::uint8_t* blk, int u) {
    Raw r{};
    r.low = static_cast<std::uint32_t>(reinterpret_cast<std::uint64_t>(blk + 2)) & 7u;
    r.d = ld<std::uint16_t>(blk);
    if constexpr (std::is_same<F, IQ2_S>::value) {
        load_span(blk + 2 + 8 * u, 8, r.code);
        load_span(blk + 34 + 8 * u, 8, r.sign);
        r.extra = ld<std::uint16_t>(blk + 66 + 2 * u) | static_cast<std::uint32_t>(ld<std::uint16_t>(blk + 74 + 2 * u)) << 16;
    } else {
        load_span(blk + 2 + 16 * u, 16, r.code);
        if constexpr (std::is_same<F, IQ3_XXS>::value) load_span(blk + 66 + 8 * u, 8, r.sign);
        if constexpr (std::is_same<F, IQ3_S>::value) {
            load_span(blk + 74 + 8 * u, 8, r.sign);
            r.extra = ld<std::uint16_t>(blk + 66 + 2 * u) | static_cast<std::uint32_t>(blk[106 + u]) << 16;
        }
    }
    return r;
}
// Four magnitudes in 1..63; bit j of the low four bits of `neg` negates byte j. A magnitude is never 0, so no byte carries into the next.
__device__ __forceinline__ std::uint32_t with_signs(std::uint32_t mag, std::uint32_t neg) {
    const std::uint32_t one = ((neg & 15u) * 0x00204081u) & 0x01010101u;
    return (mag ^ (one * 255u)) + one;
}
// Four 7-bit sign fields -> 32 sign bits; the eighth bit of each group is the parity of the other seven.
__device__ __forceinline__ std::uint32_t expand_signs(std::uint32_t v) {
    const std::uint32_t s = (v & 0x7Fu) | ((v << 1) & 0x7F00u) | ((v << 2) & 0x7F0000u) | ((v << 3) & 0x7F000000u);
    std::uint32_t p = s ^ (s >> 4);
    p ^= p >> 2;
    p ^= p >> 1;
    return s | ((p & 0x01010101u) << 7);
}

// Block b (0 or 1) of 32 weights out of the 64 in `r`.
template <class F>
__device__ __forceinline__ Levels decode(const Raw& r, int b, const std::uint8_t* table, float unit) {
    Levels o;
    // 16 significant bits: with the factor 2s + 1 and the constant 1.5 * 2^23 every product below stays exact. A power of two as unit loses nothing.
    const float d = __uint_as_float(__float_as_uint(unit * __half2float(__ushort_as_half(static_cast<unsigned short>(r.d)))) & 0xFFFFFF00u);
    std::uint32_t signs;
    o.s1 = 0.0f;
    if constexpr (kHalves<F>) {
        const std::uint32_t code = span_word(r.code, r.low, b), high = r.extra >> (8 * b), s = r.extra >> (16 + 8 * b);
        signs = span_word(r.sign, r.low, b);
        o.s0 = d * static_cast<float>(2 * (s & 15u) + 1);
        o.s1 = d * static_cast<float>(2 * ((s >> 4) & 15u) + 1);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint2 m = ld<uint2>(table + 8 * (((code >> (8 * c)) & 255u) | ((high >> (2 * c)) & 3u) << 8));
            o.w[2 * c] = with_signs(m.x, signs >> (8 * c));
            o.w[2 * c + 1] = with_signs(m.y, signs >> (8 * c + 4));
        }
        return o;
    }
    const std::uint32_t code[2] = {span_word(r.code, r.low, 2 * b), span_word(r.code, r.low, 2 * b + 1)};
    if constexpr (std::is_same<F, IQ3_S>::value) {
        signs = span_word(r.sign, r.low, b);
        o.s0 = d * static_cast<float>(2 * ((r.extra >> (16 + 4 * b)) & 15u) + 1);
    } else {
        const std::uint32_t v = std::is_same<F, IQ2_XXS>::value ? code[1] : span_word(r.sign, r.low, b);
        signs = expand_signs(v);
        o.s0 = d * static_cast<float>(2 * (v >> 28) + 1);
    }
    if constexpr (std::is_same<F, IQ2_XXS>::value) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint2 m = ld<uint2>(table + 8 * ((code[0] >> (8 * c)) & 255u));
            o.w[2 * c] = with_signs(m.x, signs >> (8 * c));
            o.w[2 * c + 1] = with_signs(m.y, signs >> (8 * c + 4));
        }
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            std::uint32_t c = (code[i >> 2] >> (8 * (i & 3))) & 255u;
            if constexpr (std::is_same<F, IQ3_S>::value) c |= ((r.extra >> (8 * b + i)) & 1u) << 8;
            o.w[i] = with_signs(ld<std::uint32_t>(table + 4 * c), signs >> (4 * i));
        }
    }
    return o;
}
// Q4_K: scale and offset need the header, the levels only the nibbles.
__device__ __forceinline__ void q4k_scales(uint4 h, int g, float& scale, float& neg_offset) {
    const std::uint32_t sh = 8 * (g & 3), a = h.y >> sh, m = h.z >> sh, c = h.w >> sh;
    const std::uint32_t s = g < 4 ? a & 63u : (c & 15u) | ((a >> 2) & 0x30u), o = g < 4 ? m & 63u : ((c >> 4) & 15u) | ((m >> 2) & 0x30u);
    scale = __half2float(__ushort_as_half(static_cast<unsigned short>(h.x & 0xFFFFu))) * static_cast<float>(s);
    neg_offset = -__half2float(__ushort_as_half(static_cast<unsigned short>(h.x >> 16))) * static_cast<float>(o);
}

// ============================================================================
// Schedule
// ============================================================================
constexpr int kMaxSmemPerCta = 99 * 1024;

// Output tile of a CTA: BM x BN, split over PM x PN consumer warps, with a ring of STAGES slots. The register file has four partitions of 512
// registers per lane, and three of the twelve warps live in each: the kernel starts with 168 registers per thread, then every decoder warp
// goes down to DREGS and every consumer warp up to CREGS. The sum must not grow, or the consumers wait for ever.
constexpr int kDecoders = 4, kLaunchRegs = 168;
template <int BM_, int BN_, int PM_, int PN_, int STAGES_, int DREGS_>
struct Tile {
    static constexpr int DREGS = DREGS_, CREGS = (3 * kLaunchRegs - DREGS) / 16 * 8;
    static_assert(DREGS % 8 == 0 && DREGS <= kLaunchRegs && CREGS >= kLaunchRegs && DREGS + 2 * CREGS <= 3 * kLaunchRegs);
    static constexpr int BM = BM_, BN = BN_, PM = PM_, PN = PN_, STAGES = STAGES_, WM = BM / PM, WN = BN / PN, CONSUMERS = PM * PN, THREADS = 32 * (CONSUMERS + kDecoders);
    static_assert(CONSUMERS == 8 && WM % 16 == 0 && WN % 8 == 0 && BM % 128 == 0 && BN % 32 == 0 && STAGES >= 2);
    static constexpr int kValues = 64 * (BM + BN);  // bytes of int8 codes and levels per slot
    template <class F> __host__ __device__ static constexpr int x_scales() { return 8 * BM * (kOffset<F> ? 2 : 1); }
    template <class F> __host__ __device__ static constexpr int scales() { return x_scales<F>() + 8 * BN * F::kPlanes; }
    template <class F> static constexpr int smem_bytes() { return STAGES * (kValues + scales<F>() + 16) + F::kTable; }
};

// The output tiles are numbered. As many rounds of whole tiles as fit are dealt out in turn. The stages of the remaining tiles form one sequence,
// and every CTA gets an equal part of it, so all SMs finish together. A cut closer than `snap` stages to a tile edge moves there.
//
// MERGING. progress[tile][consumer warp] counts the stages that are already in y. A warp that holds a whole tile stores it and does not touch the
// word. Otherwise it takes the word as a lock (bit 31); the first part stores, later parts add, and the part that completes the count puts the
// word back to zero. With three or more parts the last bits of a sum depend on the order of arrival.
struct alignas(64) Params {
    CUtensorMap x_map;
    const std::uint8_t* dense;
    const std::uint8_t* const* ptr;
    const std::int32_t* ids;  // nullptr: dense
    const Q81Meta* meta;
    const std::uint8_t* table;
    float* y;
    std::uint32_t* progress;
    unsigned long long stage_magic, inner_magic, plane_magic;  // t / d = t * ceil(2^32 / d) >> 32: a runtime division would compile to F2I
    float unit;
    int M, N, K, stages, inner, plane;
    int whole, part, extra, snap;  // tiles = whole + rest; whole is a multiple of the grid; rest * stages = part * CTAs + extra
    bool m_inner, shared_x, late_trigger;
};

__host__ __device__ __forceinline__ int div_magic(int t, unsigned long long magic) { return static_cast<int>(static_cast<unsigned>(t) * magic >> 32); }
inline unsigned long long make_magic(int d) { return ((1ull << 32) + d - 1) / d; }  // exact while t * d < 2^32

struct TilePos { int e, m0, n0; };
template <class T>
__device__ __forceinline__ TilePos tile_pos(const Params& g, int t) {
    const int e = div_magic(t, g.plane_magic), r = t - e * g.plane, o = div_magic(r, g.inner_magic), i = r - o * g.inner;
    return {e, (g.m_inner ? i : o) * T::BM, (g.m_inner ? o : i) * T::BN};
}
// Where CTA b's part of the remaining tiles starts, counted in stages.
__device__ __forceinline__ int cut_point(const Params& g, int b) {
    const int c = b * g.part + min(b, g.extra), t = div_magic(c, g.stage_magic), d = c - t * g.stages;
    return d < g.snap ? c - d : g.stages - d < g.snap ? c - d + g.stages : c;
}
// The pieces of work of one CTA, in order: stages [u0, u1) of a tile. Decoders and consumers walk through the same list.
struct Work {
    int tile, u0, u1, at, end;
    __device__ __forceinline__ Work(const Params& g)
        : tile(static_cast<int>(blockIdx.x) - static_cast<int>(gridDim.x)), u0(0), u1(0), at(cut_point(g, blockIdx.x)), end(cut_point(g, blockIdx.x + 1)) {}
    __device__ __forceinline__ bool next(const Params& g) {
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
    __device__ __forceinline__ bool last(const Params& g) const { return tile + static_cast<int>(gridDim.x) >= g.whole && at >= end; }
};

// ============================================================================
// Kernel
// ============================================================================
__device__ __forceinline__ void red_add2(float* p, float a, float b) { asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};" ::"l"(p), "f"(a), "f"(b) : "memory"); }

// Lock and progress word of a tile part. acquire: what earlier holders stored is visible afterwards. release: publishes this warp's stores.
__device__ __forceinline__ std::uint32_t lock_word(std::uint32_t* word) {
    std::uint32_t old;
    do asm volatile("atom.acquire.gpu.global.or.b32 %0, [%1], 0x80000000;" : "=r"(old) : "l"(word) : "memory"); while (old >> 31);  // the holder is a running warp that is just storing
    return old;
}
__device__ __forceinline__ void unlock_word(std::uint32_t* word, std::uint32_t value) {
    asm volatile("{ .reg .b32 old; atom.release.gpu.global.exch.b32 old, [%0], %1; }" ::"l"(word), "r"(value) : "memory");
}

// Sums of one consumer warp into y. Lane 4 * grp + tg holds rows grp, grp + 8 and columns 2 * tg, 2 * tg + 1 of every 16 x 8 fragment.
template <class T, int NA, int NB>
__device__ __forceinline__ void flush_warp(const Params& g, const float (&c)[NA][NB][4], const TilePos& p, int tile, int entries, int warp, int lane) {
    const int m = p.m0 + (warp % T::PM) * T::WM + (lane >> 2), n = p.n0 + (warp / T::PM) * T::WN + 2 * (lane & 3);
    float* y = g.y + (static_cast<std::size_t>(p.e) * g.M + m) * g.N + n;
    const std::size_t down = static_cast<std::size_t>(8) * g.N;
    std::uint32_t* word = g.progress + tile * T::CONSUMERS + warp;
    const bool partial = entries < g.stages;
    std::uint32_t merged = 0;
    if (partial) {
        if (lane == 0) merged = lock_word(word);
        merged = __shfl_sync(0xFFFFFFFFu, merged, 0);
        __syncwarp();
    }
    const int columns = (g.N - p.n0 - (warp / T::PM) * T::WN) / 8;  // fragments of this warp that lie inside y
#pragma unroll
    for (int r = 0; r < 2 * NA; ++r, y += down) {  // row by row: all addresses at once would not fit into the registers next to the sums
        __syncwarp();
        if (m + 8 * r >= g.M) continue;
#pragma unroll
        for (int j = 0; j < NB; ++j) {
            const float(&v)[4] = c[r >> 1][j];
            const int h = 2 * (r & 1);
            if (j >= columns) continue;
            if (merged == 0) *reinterpret_cast<float2*>(y + 8 * j) = make_float2(v[h], v[h + 1]);
            else red_add2(y + 8 * j, v[h], v[h + 1]);
        }
    }
    if (partial) {
        __syncwarp();
        const std::uint32_t now = merged + static_cast<std::uint32_t>(entries);
        if (lane == 0) unlock_word(word, now == static_cast<std::uint32_t>(g.stages) ? 0u : now);
    }
}

// One decoder warp fills the scales and the W levels of a slot. All loads are started before the first result is needed.
// Slot: X codes [BM][64], W levels [BN][64], both with 16-byte chunk c of row r at chunk c ^ ((r / 2) % 4), the pattern that the copy engine's
// 64-byte swizzle produces and that keeps the eight rows of a fragment in different banks.
// Scales: X [plane][block][BM / 16][8][2]: rows g and g + 8 of a fragment are neighbours. W [plane][block][BN].
template <class F, class T>
__device__ __forceinline__ void fill_slot(const Params& g, const TilePos& p, int u, const std::uint8_t* w, std::uint8_t* values, std::uint8_t* scales, const std::uint8_t* table, int lane) {
    constexpr int XROWS = T::BM / 32, ROWS = T::BN / 32;
    float* xs = reinterpret_cast<float*>(scales);
    float* ws = reinterpret_cast<float*>(scales + T::template x_scales<F>());
    const std::size_t row_bytes = static_cast<std::size_t>(g.K >> 8) * F::kBlock;
    const Q81Meta* m = g.meta + static_cast<std::size_t>(p.m0 + (g.shared_x ? 0 : p.e * g.M) + lane) * (g.K >> 5) + 2 * u;
    const std::uint8_t* blk = w + static_cast<std::size_t>(p.n0 + lane) * row_bytes + static_cast<std::size_t>(u >> 2) * F::kBlock;
    auto chunk = [&](int row, int c) { return reinterpret_cast<uint4*>(values + 64 * (T::BM + row) + 16 * (c ^ ((row >> 1) & 3))); };
    uint4 meta[XROWS];
#pragma unroll
    for (int i = 0; i < XROWS; ++i) meta[i] = p.m0 + lane + 32 * i < g.M ? *reinterpret_cast<const uint4*>(m + static_cast<std::size_t>(32 * i) * (g.K >> 5)) : make_uint4(0u, 0u, 0u, 0u);
    auto write_x = [&] {
#pragma unroll
        for (int i = 0; i < XROWS; ++i) {
            const int r = lane + 32 * i, at = 16 * (r >> 4) + 2 * (r & 7) + ((r >> 3) & 1);
            const float s0 = __uint_as_float(meta[i].x), s1 = __uint_as_float(meta[i].z);
            xs[at] = s0;
            xs[T::BM + at] = s1;
            if constexpr (kOffset<F>) {
                xs[2 * T::BM + at] = s0 * static_cast<float>(static_cast<int>(meta[i].y));
                xs[3 * T::BM + at] = s1 * static_cast<float>(static_cast<int>(meta[i].w));
            }
        }
    };
    if constexpr (kOffset<F>) {
        uint4 q0[ROWS], q1[ROWS], head[ROWS];
#pragma unroll
        for (int k = 0; k < ROWS; ++k) {
            const std::uint8_t* b = blk + 32 * k * row_bytes;
            const bool in = p.n0 + lane + 32 * k < g.N;
            const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
            head[k] = in ? ld<uint4>(b) : zero;
            q0[k] = in ? ld<uint4>(b + 16 + 32 * (u & 3)) : zero;
            q1[k] = in ? ld<uint4>(b + 32 + 32 * (u & 3)) : zero;
        }
        write_x();
#pragma unroll
        for (int k = 0; k < ROWS; ++k) {  // the low nibbles of 32 bytes are one block, the high nibbles the next
            __syncwarp();
            const int row = lane + 32 * k;
            constexpr std::uint32_t low = 0x0F0F0F0Fu;
            const uint4 a = q0[k], b = q1[k];
            *chunk(row, 0) = make_uint4(a.x & low, a.y & low, a.z & low, a.w & low);
            *chunk(row, 1) = make_uint4(b.x & low, b.y & low, b.z & low, b.w & low);
            *chunk(row, 2) = make_uint4((a.x >> 4) & low, (a.y >> 4) & low, (a.z >> 4) & low, (a.w >> 4) & low);
            *chunk(row, 3) = make_uint4((b.x >> 4) & low, (b.y >> 4) & low, (b.z >> 4) & low, (b.w >> 4) & low);
#pragma unroll
            for (int h = 0; h < 2; ++h) q4k_scales(head[k], 2 * (u & 3) + h, ws[h * T::BN + row], ws[(2 + h) * T::BN + row]);
        }
    } else {
        Raw raw[ROWS];
#pragma unroll
        for (int k = 0; k < ROWS; ++k) raw[k] = p.n0 + lane + 32 * k < g.N ? load_raw<F>(blk + 32 * k * row_bytes, u & 3) : Raw{};
        write_x();
#pragma unroll
        for (int k = 0; k < 2 * ROWS; ++k) {
            __syncwarp();  // block by block: ptxas would otherwise start all table look-ups at once and run out of registers
            const int row = lane + 32 * (k >> 1), b = k & 1;
            const Levels v = decode<F>(raw[k >> 1], b, table, g.unit);
            *chunk(row, 2 * b) = make_uint4(v.w[0], v.w[1], v.w[2], v.w[3]);
            *chunk(row, 2 * b + 1) = make_uint4(v.w[4], v.w[5], v.w[6], v.w[7]);
            ws[b * T::BN + row] = v.s0;
            if constexpr (kHalves<F>) ws[(2 + b) * T::BN + row] = v.s1;
        }
    }
}
// DECODE = false leaves the weights out. It exists to measure how much of the time decoding takes.
template <class F, class T, bool DECODE = true>
__global__ void __launch_bounds__(T::THREADS, 1) quant_gemm_kernel(const __grid_constant__ Params g) {
    constexpr int S = T::STAGES, SCALES = T::template scales<F>();
    // S value slots, S scale slots, barriers, magnitude table. Nothing is static, so smem_bytes() is all there is.
    extern __shared__ __align__(1024) std::uint8_t sm[];
    std::uint8_t* scales = sm + S * T::kValues;
    std::uint64_t *full = reinterpret_cast<std::uint64_t*>(scales + S * SCALES), *empty = full + S;
    std::uint8_t* table = reinterpret_cast<std::uint8_t*>(empty + S);

    if (!g.late_trigger) pdl_trigger();  // before this kernel's own wait: see Config::late_trigger
    if (threadIdx.x == 0) {
#pragma unroll
        for (int q = 0; q < S; ++q) { mbar_init(&full[q], 1); mbar_init(&empty[q], T::CONSUMERS); }
    }
#pragma unroll 1
    for (int i = threadIdx.x; i < F::kTable / 16; i += T::THREADS) reinterpret_cast<uint4*>(table)[i] = reinterpret_cast<const uint4*>(g.table)[i];
    pdl_wait();
    __syncthreads();

    // No value may live across a register change, or ptxas spills it. So each role reads its thread index again and has its own Work.
    if (threadIdx.x >= 32 * T::CONSUMERS) {
        // ---- decoders ----
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(T::DREGS) : "memory");
        const int id = thread_index(), lane = id & 31, own = (id >> 5) - T::CONSUMERS;
        Work work(g);
        // The decoder warps take the stages in turn, so that several of them wait for memory at the same time. Never more warps than slots: the
        // barrier shows only the parity of its phase, and a warp is sure that the round before last is over only because it has itself filled
        // a slot since then (stage i - TURNS, which had to wait for stage i - TURNS - S). With TURNS > S it could refill a slot that is in use.
        constexpr int TURNS = S < kDecoders ? S : kDecoders;
        int slot = 0, issued = 0;
        std::uint32_t phase = 1;  // parity of the empty-phase to wait for; the first S stages need no wait
        while (work.next(g)) {
            const TilePos p = tile_pos<T>(g, work.tile);
            const std::uint8_t* w = g.dense;
            if (g.ids) {
                const int expert = g.ids[p.e];
                if (expert < 0) continue;
                w = g.ptr[expert];
            }
            for (int u = work.u0; u < work.u1; ++u) {
                if (issued % TURNS == own) {
                    if (issued >= S) mbar_wait(&empty[slot], phase);
                    if (lane == 0) {
                        mbar_expect(&full[slot], 64 * T::BM);
                        tma_load(sm + slot * T::kValues, &g.x_map, 64 * u, p.m0 + (g.shared_x ? 0 : p.e * g.M), &full[slot]);
                    }
                    if constexpr (DECODE) fill_slot<F, T>(g, p, u, w, sm + slot * T::kValues, scales + slot * SCALES, table, lane);
                    __syncwarp();
                    if (lane == 0) mbar_arrive(&full[slot]);
                }
                ++issued;
                if (++slot == S) { slot = 0; phase ^= 1u; }
            }
        }
        return;
    }

    // ---- consumers ----
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(T::CREGS) : "memory");
    const int id = thread_index(), lane = id & 31, warp = id >> 5;
    Work work(g);
    constexpr int NA = T::WM / 16, NB = T::WN / 8;
    const int grp = lane >> 2, tg = lane & 3, swz = (grp >> 1) & 3, wm = warp % T::PM, wn = warp / T::PM;
    int slot = 0;
    std::uint32_t phase = 0;
    while (work.next(g)) {
        const TilePos p = tile_pos<T>(g, work.tile);
        if (g.ids && g.ids[p.e] < 0) continue;
        float c[NA][NB][4];
#pragma unroll
        for (int i = 0; i < NA; ++i)
#pragma unroll
            for (int j = 0; j < NB; ++j)
#pragma unroll
                for (int q = 0; q < 4; ++q) c[i][j][q] = 0.0f;
        for (int u = work.u0; u < work.u1; ++u) {
            mbar_wait(&full[slot], phase);
#pragma unroll 1
            for (int b = 0; b < 2; ++b) {
                const int off = 16 * ((2 * b + (tg >> 1)) ^ swz) + 8 * (tg & 1);
                const std::uint8_t* va = sm + slot * T::kValues + 64 * (wm * T::WM + grp) + off;
                const std::uint8_t* vb = sm + slot * T::kValues + 64 * (T::BM + wn * T::WN + grp) + off;
                const float* xs = reinterpret_cast<const float*>(scales + slot * SCALES) + b * T::BM + wm * T::WM + 2 * grp;
                const float* ws = reinterpret_cast<const float*>(scales + slot * SCALES + T::template x_scales<F>()) + b * T::BN + wn * T::WN + 2 * tg;
                uint2 a0[NA], a8[NA];
                float2 sx[NA], ox[NA];
#pragma unroll
                for (int i = 0; i < NA; ++i) {
                    a0[i] = ld<uint2>(va + 1024 * i);
                    a8[i] = ld<uint2>(va + 1024 * i + 512);
                    sx[i] = *reinterpret_cast<const float2*>(xs + 16 * i);
                    if constexpr (kOffset<F>) ox[i] = *reinterpret_cast<const float2*>(xs + 2 * T::BM + 16 * i);
                }
#pragma unroll
                for (int j = 0; j < NB; ++j) {
                    __syncwarp();  // keeps ptxas from pulling the loads of all columns to the front, which would cost registers
                    const uint2 wb = ld<uint2>(vb + 512 * j);
                    const float2 s = *reinterpret_cast<const float2*>(ws + 8 * j);
                    float2 t = make_float2(0.0f, 0.0f);  // second scale, or minus the offset
                    if constexpr (F::kPlanes == 2) t = *reinterpret_cast<const float2*>(ws + 2 * T::BN + 8 * j);
                    const float c0 = -kRoundBias * (kHalves<F> ? s.x + t.x : s.x), c1 = -kRoundBias * (kHalves<F> ? s.y + t.y : s.y);
#pragma unroll
                    for (int i = 0; i < NA; ++i) {
                        int d[4], h[4];
                        if constexpr (kHalves<F>) {  // lanes 0 and 1 of a quad hold the first 16 values of k, lanes 2 and 3 the others
                            const uint2 zero = make_uint2(0u, 0u);
                            mma_s8(d, a0[i], a8[i], tg < 2 ? wb : zero);
                            mma_s8(h, a0[i], a8[i], tg < 2 ? zero : wb);
                        } else {
                            mma_s8(d, a0[i], a8[i], wb);
                        }
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            float v = fmaf(__int_as_float(d[q]), (q & 1) ? s.y : s.x, (q & 1) ? c1 : c0);
                            if constexpr (kHalves<F>) v = fmaf(__int_as_float(h[q]), (q & 1) ? t.y : t.x, v);
                            c[i][j][q] = fmaf(v, q < 2 ? sx[i].x : sx[i].y, c[i][j][q]);
                            if constexpr (kOffset<F>) c[i][j][q] = fmaf(q < 2 ? ox[i].x : ox[i].y, (q & 1) ? t.y : t.x, c[i][j][q]);
                        }
                    }
                }
            }
            __syncwarp();
            if (lane == 0) mbar_arrive(&empty[slot]);
            if (++slot == S) { slot = 0; phase ^= 1u; }
        }
        if (g.late_trigger && work.last(g)) {  // the fence: a later kernel may read x or weights before its own wait and must not see older data
            __threadfence();
            pdl_trigger();
        }
        flush_warp<T>(g, c, p, work.tile, work.u1 - work.u0, warp, lane);
    }
}

// ============================================================================
// Decoding pass: packed weights -> BF16 in device memory
// ============================================================================
// An option for callers that accept BF16 weights, never the default: rounding costs a rel_l2 of about 2e-3 against the exact product, and it needs
// N * K * 2 bytes of scratch. See decode_bf16_gemm.cuh. out: row-major N x K.
__device__ __forceinline__ std::uint32_t pack_bf16(float a, float b) { return __byte_perm(__float_as_uint(a) + 0x8000u, __float_as_uint(b) + 0x8000u, 0x7632); }

template <class F>
__global__ void dequant_bf16_kernel(const std::uint8_t* w, const std::uint8_t* table_dev, float unit, std::uint32_t* out, std::size_t groups) {
    __shared__ __align__(16) std::uint8_t table[F::kTable ? F::kTable : 16];
#pragma unroll 1
    for (int i = threadIdx.x; i < F::kTable / 16; i += blockDim.x) reinterpret_cast<uint4*>(table)[i] = reinterpret_cast<const uint4*>(table_dev)[i];
    if (threadIdx.x < 32) pdl_wait_fence_trigger();  // a successor may read the weights without waiting, but has to wait before it reads `out`
    else pdl_wait();
    __syncthreads();
    // Rows have no padding, so the blocks of the whole matrix form one sequence. One lane takes 64 weights at a time.
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < groups; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        const std::uint8_t* blk = w + (i >> 2) * F::kBlock;
        const int u = static_cast<int>(i & 3);
        Raw raw{};
        uint4 h{}, a{}, c{};
        if constexpr (kOffset<F>) {
            h = ld<uint4>(blk);
            a = ld<uint4>(blk + 16 + 32 * u);
            c = ld<uint4>(blk + 32 + 32 * u);
        } else {
            raw = load_raw<F>(blk, u);
        }
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            std::uint32_t v[8];
            float s0, s1, add = 0.0f;
            if constexpr (kOffset<F>) {
                const std::uint32_t q[8] = {a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w};
#pragma unroll
                for (int j = 0; j < 8; ++j) v[j] = (q[j] >> (4 * b)) & 0x0F0F0F0Fu;
                q4k_scales(h, 2 * u + b, s0, add);
                s1 = s0;
            } else {
                const Levels l = decode<F>(raw, b, table, unit);
#pragma unroll
                for (int j = 0; j < 8; ++j) v[j] = l.w[j];
                s0 = l.s0;
                s1 = kHalves<F> ? l.s1 : l.s0;
            }
            std::uint32_t o[16];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float s = j < 4 ? s0 : s1;
                float f[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) f[q] = fmaf(static_cast<float>(static_cast<std::int8_t>(v[j] >> (8 * q))), s, add);
                o[2 * j] = pack_bf16(f[0], f[1]);
                o[2 * j + 1] = pack_bf16(f[2], f[3]);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) reinterpret_cast<uint4*>(out + 32 * i + 16 * b)[j] = make_uint4(o[4 * j], o[4 * j + 1], o[4 * j + 2], o[4 * j + 3]);
        }
    }
}
inline std::size_t decode_bf16_bytes(int N, int K) { return static_cast<std::size_t>(N) * K * 2; }  // size of `out`
template <class F>
inline cudaError_t launch_dequant_bf16(const std::uint8_t* w, const Book& book, void* out, int N, int K, int sm_count, cudaStream_t stream, bool pdl) {
    if (K % 256 != 0) return cudaErrorInvalidValue;
    return launch(dequant_bf16_kernel<F>, dim3(4 * sm_count), dim3(256), 0, stream, pdl, w, static_cast<const std::uint8_t*>(book.table), book.unit, static_cast<std::uint32_t*>(out),
                  static_cast<std::size_t>(N) * (K / 64));
}

// ============================================================================
// Host side
// ============================================================================
struct TileInfo {
    int bm, bn, stages, smem, threads, regs_peak;  // regs_peak: registers per thread of a consumer after setmaxnreg
    void (*kernel)(Params);
    void (*kernel_no_decode)(Params);  // for measurements only
};
template <class F, class T> inline TileInfo tile_info() {
    static_assert(T::template smem_bytes<F>() <= kMaxSmemPerCta, "the ring does not fit into shared memory");
    return {T::BM, T::BN, T::STAGES, T::template smem_bytes<F>(), T::THREADS, T::CREGS, quant_gemm_kernel<F, T>, quant_gemm_kernel<F, T, false>};
}
// One tile. 128 x 192, 256 x 64 and 256 x 96 also compile without spills (the wide ones only for formats with one scale), but were at most a few
// percent faster and only at M >= 2048; 128 x 256 spills.
template <class F>
inline const TileInfo* tiles(int* count = nullptr) {
    static const TileInfo list[] = {tile_info<F, Tile<128, 128, 2, 4, F::kPlanes == 1 ? 5 : 4, 136>>()};
    if (count) *count = 1;
    return list;
}
struct Config {
    int tile = 0;               // index into tiles<F>()
    int ctas = 0;               // CTAs of the launch, normally the SM count
    int snap = 1;               // in stages of 64 columns; a large value keeps every tile in one piece
    bool spread = false;        // cut all tiles, not only the last round: every CTA gets the same work and they store at different times
    bool m_inner = true;        // number the tiles along M first
    bool late_trigger = true;   // let the next kernel start only when the last tile is computed. A CTA fills its SM, so an early trigger gains nothing,
                                // and with false every later kernel has to wait before it reads anything that an earlier kernel of the chain writes
    Book book;                          // not tuning: the codebook of the weights
    std::uint32_t* progress = nullptr;  // not tuning: see USAGE. Two launches that overlap in time need different words.
};

inline std::size_t progress_words(int M, int N, int experts) { return static_cast<std::size_t>(experts) * ((M + 127) / 128) * ((N + 63) / 64) * 8; }

inline cudaError_t encode_x_map(CUtensorMap* map, const std::int8_t* q, int rows, int K, int box_rows) {
    using Encode = decltype(&cuTensorMapEncodeTiled);
    static const Encode encode = [] {
        void* fp = nullptr;
        cudaDriverEntryPointQueryResult r{};
        return cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fp, 12000, cudaEnableDefault, &r) == cudaSuccess ? reinterpret_cast<Encode>(fp) : nullptr;
    }();
    if (encode == nullptr) return cudaErrorSymbolNotFound;
    const cuuint64_t dims[2] = {static_cast<cuuint64_t>(K), static_cast<cuuint64_t>(rows)}, strides[1] = {static_cast<cuuint64_t>(K)};
    const cuuint32_t box[2] = {64, static_cast<cuuint32_t>(box_rows)}, step[2] = {1, 1};
    const CUresult rc = encode(map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<std::int8_t*>(q), dims, strides, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE,
                               CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    return rc == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue;
}

// Results for one dense matrix, or for a list of experts with separate results. Sums over experts are not supported.
template <class F>
inline cudaError_t launch_tile(const GroupedGemv<ActQ81>& p, const TileInfo& t, const Config& c, cudaStream_t stream, bool pdl) {
    const bool dense = p.experts.ptr == nullptr;
    const int experts = dense ? 1 : p.experts.count;
    if (p.sum || p.M < 1 || p.N < 1 || p.K < 256 || p.N % 8 != 0 || p.K % 256 != 0 || experts < 1 || (dense && p.dense == nullptr) || c.progress == nullptr || (F::kTable != 0 && c.book.table == nullptr) || c.ctas < 1)
        return cudaErrorInvalidValue;
    Params g{};
    g.dense = p.dense;
    if (!dense) { g.ptr = p.experts.ptr; g.ids = p.experts.ids; }
    g.meta = p.x.meta;
    g.table = c.book.table;
    g.unit = c.book.unit;
    g.y = p.y;
    g.progress = c.progress;
    g.M = p.M; g.N = p.N; g.K = p.K;
    g.stages = p.K / 64;
    g.shared_x = p.shared_x;
    g.late_trigger = c.late_trigger;
    g.m_inner = c.m_inner;
    const int tm = (p.M + t.bm - 1) / t.bm, tn = (p.N + t.bn - 1) / t.bn;
    g.inner = c.m_inner ? tm : tn;
    g.plane = tm * tn;
    const long long all = static_cast<long long>(g.plane) * experts, entries = all * g.stages;
    if (entries * (g.plane > g.stages ? g.plane : g.stages) >= (1ll << 32)) return cudaErrorInvalidValue;
    const int grid = entries < c.ctas ? static_cast<int>(entries) : c.ctas;
    g.whole = c.spread ? 0 : static_cast<int>(all / grid) * grid;
    const int rest = static_cast<int>(all - g.whole) * g.stages;
    g.part = rest / grid;
    g.extra = rest % grid;
    g.snap = c.snap < g.stages ? c.snap : g.stages;
    g.stage_magic = make_magic(g.stages);
    g.inner_magic = make_magic(g.inner);
    g.plane_magic = make_magic(g.plane);
    const cudaError_t e = encode_x_map(&g.x_map, p.x.q, p.shared_x ? p.M : p.M * experts, p.K, t.bm);
    if (e != cudaSuccess) return e;
    return sm120_v3::launch(t.kernel, dim3(grid), dim3(t.threads), static_cast<std::size_t>(t.smem), stream, pdl, g);
}
template <class F>
inline cudaError_t launch(const GroupedGemv<ActQ81>& p, const Config& c, cudaStream_t stream, bool pdl) {
    int count = 0;
    const TileInfo* list = tiles<F>(&count);
    return c.tile < 0 || c.tile >= count ? cudaErrorInvalidValue : launch_tile<F>(p, list[c.tile], c, stream, pdl);
}

// ============================================================================
// Default configuration
// ============================================================================
// The best schedule depends on how the output tiles fall onto the SMs, so a small time model picks it. Its constants are microseconds, fitted per tier
// to sweeps of all schedules for all formats on seven cards.
//   Tiles dealt out whole   the busiest SM decides, and each tile is stored once.
//   Tiles cut               every SM gets the same work, but the parts of a tile are merged one after another, and a CTA with parts of two tiles merges
//                           twice. So a few long tiles are cut into fewer parts than there are SMs.
//   X larger than the L2    what counts is how often X is fetched: once per round if the tiles are dealt out in turn. If every SM gets a run of
//                           neighbouring tiles, once for each different row of tiles that the SMs work on at the same time: sms / gcd(tiles along N, sms).
struct ScheduleCosts {
    double stage[5];                 // one stage of 64 columns of a tile, in the order of Format
    double store, merge, part, twice;  // storing a whole tile; merging parts: once, per part of a tile, for a CTA with parts of two tiles
    double run, run_q4k;             // time of runs of neighbouring tiles relative to tiles dealt out in turn; Q4_K reads twice as many bytes
    int reach;                       // X counts as larger than the L2 from L2 / reach on
};
inline Config default_config(const Card& card, Format f, int M, int N, int K, int experts = 1) {
    static const ScheduleCosts costs[] = {
        {{1.13, 1.63, 1.26, 1.36, 1.28}, 1.3, 2.6, 1.7, 1.7, 1.00, 0.97, 1},  // BW_BIG
        {{0.94, 1.38, 1.00, 1.06, 1.10}, 0.9, 2.6, 1.2, 0.8, 0.99, 1.01, 2},  // BW_MID
        {{0.99, 1.40, 1.04, 1.07, 1.12}, 0.6, 3.5, 1.2, 0.0, 0.99, 1.01, 2},  // BW_SMALL
    };
    const ScheduleCosts& t = costs[static_cast<int>(card.tier)];
    const int stages = K / 64, sms = card.sm_count, columns = (N + 127) / 128 * experts;
    const long long tiles = static_cast<long long>((M + 127) / 128) * columns, whole = tiles / sms, rest = tiles % sms;
    const double stage = t.stage[static_cast<int>(f)], all = static_cast<double>(tiles) * stages * stage;
    Config best;
    best.ctas = sms;
    double best_time = 1e30;
    const auto offer = [&](double time, long long ctas, int snap, bool spread) {
        if (time >= best_time) return;
        best_time = time;
        best.ctas = static_cast<int>(ctas);
        best.snap = snap;
        best.spread = spread;
    };
    const int snap = stages >= 6 ? 3 : 1;
    if (whole == 0) {
        offer(stages * stage + t.store, sms, stages, false);
        for (int parts = 0; parts <= 16; ++parts) {  // CTAs per tile; 0: one CTA per SM
            const long long ctas = parts == 0 ? sms : tiles * parts;
            if (parts == 1 || ctas > sms || ctas > tiles * stages) continue;
            offer(all / ctas + t.merge + t.part * ctas / tiles + (ctas % tiles ? t.twice : 0.0), ctas, snap, false);
        }
        return best;
    }
    int a = columns, b = sms;
    while (b) { const int r = a % b; a = b; b = r; }  // a = gcd
    const bool large = static_cast<long long>(t.reach) * M * K > card.l2_bytes, runs = sms / a < whole;
    if (!large || runs) offer(all / sms * (f == Format::kQ4_K ? t.run_q4k : t.run) + (rest ? t.merge + t.part : t.store), sms, snap, true);
    if (!large || !runs) {
        offer(whole * stages * stage + (rest ? rest * stages * stage / sms + t.merge + t.part * sms / rest : t.store), sms, snap, false);  // only the last round is cut
        offer((whole + (rest != 0)) * stages * stage + t.store, sms, stages, false);
    }
    return best;
}
}  // namespace strata::cuda::sm120_v3::qgemm