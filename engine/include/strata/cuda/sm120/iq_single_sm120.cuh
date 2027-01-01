#pragma once
// iq_single_sm120.cuh — one matrix per launch, M = 1, 4 or 8, for IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S with Q8_1 activations on NVIDIA
// Blackwell. For groups of experts, other M and FP32 activations use iq_sm120.cuh. Which of the two is faster for a single matrix depends on the
// card, the format, the shape and M: see the tier tables or HANDOFF_REPORT.md.
//
// USAGE
//   1. Once, at load time:  single::Book book;  single::register_book(iq::Format::kIQ2_S, mag, 1024, 8, unit, &book);
//   2. Per shape:           single::Config cfg = single::default_config(card, book, M, N, K);
//   3. Per launch:          cudaError_t e = single::launch(gemv, cfg, stream, pdl);       gemv: GroupedGemv<ActQ81> with `dense` set
//
// CONTRACT
//   Weights   Block order of wave2_formats.cuh, N rows of K / 256 blocks without padding, 2-byte alignment. K is a multiple of 256, at most 16384.
//   Codebook  Every level from 1 to 127 is exact, odd or even. register_book() refuses anything else.
//   x         q and meta start at multiples of 16 bytes; the scales must be finite.
//   PDL       With pdl = true the kernel may start before its predecessor has finished. It reads the weights and the codebook early, so the
//             predecessor must not write those two, and x only after griddepcontrol.wait.
//   Trigger   kAfterWait (default): an extra warp per CTA waits, fences and triggers; it has no loads under way, so the fence does not hold it up.
//             kStart: before the wait, with the rule that iq_sm120.cuh gives for it. kEnd is refused.
//   Results   The same bits for M = 1, 4 and 8 and for every configuration of this header. The float additions follow another order than in
//             iq_sm120.cuh, so the two headers differ in the last bits (about 1e-7). Do not mix them where results have to be identical.
//   Registers kDot with M = 1: 56 per thread. M = 4 and 8: 94 to 168.
//   Anything else (another M, a list of experts, a sum, a wrong address) returns cudaErrorInvalidValue, and nothing is launched.
//
// HOW IT WORKS
//   The loops are those of this lab's Wave-1 kernel (Task 04), which negated with ~m | 1 and was right for odd levels only. Here -m = ~m + 1. The
//   weights are loaded straight into registers. kDot: a warp decodes 1024 weights of one row at a time and multiplies with dp4a. kMma: a warp
//   decodes 16 rows x 512 weights into shared memory and multiplies on the INT8 tensor core.
#include "iq_sm120.cuh"

namespace strata::cuda::sm120::single {

using iq::Format;
using iq::Trigger;

constexpr int kMaxBatches = 16;      // of 1024 weights: K <= 16384
constexpr int kMaxWarps = 8;         // per CTA, dp4a path, without the extra warp
constexpr int kMmaMaxWarps = 6;      // per CTA, tensor-core path
constexpr int kMmaRows = 16;         // rows per tensor-core tile

namespace detail {
struct Params {
    const std::uint8_t* W;
    const std::uint32_t* cb;
    const std::int8_t* q;
    const Q81Meta* meta;
    float* y;
    float unit;
    int N, nb, split, warps, units;  // units = warps / split
    unsigned inv_split;              // unit of a warp = warp * inv_split >> 16
    bool guard;  // the last warp waits, fences and triggers; otherwise every warp triggers at the start
};
struct Group {
    uint32_t idx[8];    // codebook indices (4 codewords of 8 weights, or 8 of 4)
    uint32_t sign;      // bit i set = weight i negative
    int s0, s1;         // 2*s4+1 for weights 0-15 and 16-31
    float d;
};

__device__ __forceinline__ uint32_t ld16(const uint8_t* p) { return __ldcs(reinterpret_cast<const unsigned short*>(p)); }
__device__ __forceinline__ uint32_t ld8(const uint8_t* p) { return __ldcs(reinterpret_cast<const unsigned char*>(p)); }
__device__ __forceinline__ float half_bits_to_float(uint32_t h) {
    float f;
    asm("{ .reg .b16 t; cvt.u16.u32 t, %1; cvt.f32.f16 %0, t; }" : "=f"(f) : "r"(h));
    return f;
}

struct FmtIQ2XXS {
    static constexpr int kBytes = 66, kCodes = 256, kCwWeights = 8;
    static constexpr bool kTwoScales = false;
    struct Raw { uint32_t d, g0, g1, g2, g3; };
    static __device__ __forceinline__ Raw load(const uint8_t* blk, int q) {
        const uint8_t* g = blk + 2 + 8 * q;
        return {ld16(blk), ld16(g), ld16(g + 2), ld16(g + 4), ld16(g + 6)};
    }
    static __device__ __forceinline__ Group expand(const Raw& r) {
        Group o;
        const uint32_t lo = r.g0 | (r.g1 << 16), hi = r.g2 | (r.g3 << 16);
        for (int c = 0; c < 4; ++c) o.idx[c] = (lo >> (8 * c)) & 255u;
        // Spread the four 7-bit sign fields to bytes, then put the XOR of each field's bits into its bit 7.
        const uint32_t v = (hi & 0x7Fu) | ((hi << 1) & 0x7F00u) | ((hi << 2) & 0x7F0000u) | ((hi << 3) & 0x7F000000u);
        const uint32_t a = v ^ (v << 1), b = a ^ (a << 2);
        o.sign = v | ((b ^ (b << 4)) & 0x80808080u);
        o.s0 = o.s1 = static_cast<int>(2u * (hi >> 28) + 1u);
        o.d = half_bits_to_float(r.d);
        return o;
    }
};

struct FmtIQ2S {
    static constexpr int kBytes = 82, kCodes = 1024, kCwWeights = 8;
    static constexpr bool kTwoScales = true;
    struct Raw { uint32_t d, l0, l1, hi, s0, s1, sc; };
    static __device__ __forceinline__ Raw load(const uint8_t* blk, int q) {
        const uint8_t *l = blk + 2 + 4 * q, *s = blk + 34 + 4 * q;
        return {ld16(blk), ld16(l), ld16(l + 2), ld8(blk + 66 + q), ld16(s), ld16(s + 2), ld8(blk + 74 + q)};
    }
    static __device__ __forceinline__ Group expand(const Raw& r) {
        Group o;
        const uint32_t lo = r.l0 | (r.l1 << 16);
        for (int c = 0; c < 4; ++c) o.idx[c] = ((lo >> (8 * c)) & 255u) | (((r.hi >> (2 * c)) & 3u) << 8);
        o.sign = r.s0 | (r.s1 << 16);
        o.s0 = static_cast<int>(2u * (r.sc & 15u) + 1u);
        o.s1 = static_cast<int>(2u * (r.sc >> 4) + 1u);
        o.d = half_bits_to_float(r.d);
        return o;
    }
};

struct FmtIQ2XS {
    static constexpr int kBytes = 74, kCodes = 512, kCwWeights = 8;
    static constexpr bool kTwoScales = true;
    struct Raw { uint32_t d, g0, g1, g2, g3, sc; };
    static __device__ __forceinline__ Raw load(const uint8_t* blk, int q) {
        const uint8_t* g = blk + 2 + 8 * q;
        return {ld16(blk), ld16(g), ld16(g + 2), ld16(g + 4), ld16(g + 6), ld8(blk + 66 + q)};
    }
    static __device__ __forceinline__ Group expand(const Raw& r) {
        Group o;
        const uint32_t g[4] = {r.g0, r.g1, r.g2, r.g3};
        uint32_t v = 0;
        for (int c = 0; c < 4; ++c) {
            o.idx[c] = g[c] & 511u;
            v |= (g[c] >> 9) << (8 * c);
        }
        const uint32_t a = v ^ (v << 1), b = a ^ (a << 2);
        o.sign = v | ((b ^ (b << 4)) & 0x80808080u);
        o.s0 = static_cast<int>(2u * (r.sc & 15u) + 1u);
        o.s1 = static_cast<int>(2u * (r.sc >> 4) + 1u);
        o.d = half_bits_to_float(r.d);
        return o;
    }
};

struct FmtIQ3XXS {
    static constexpr int kBytes = 98, kCodes = 256, kCwWeights = 4;
    static constexpr bool kTwoScales = false;
    struct Raw { uint32_t d, l0, l1, l2, l3, s0, s1; };
    static __device__ __forceinline__ Raw load(const uint8_t* blk, int q) {
        const uint8_t *l = blk + 2 + 8 * q, *s = blk + 66 + 4 * q;
        return {ld16(blk), ld16(l), ld16(l + 2), ld16(l + 4), ld16(l + 6), ld16(s), ld16(s + 2)};
    }
    static __device__ __forceinline__ Group expand(const Raw& r) {
        Group o;
        const uint32_t lo = r.l0 | (r.l1 << 16), l2 = r.l2 | (r.l3 << 16), hi = r.s0 | (r.s1 << 16);
        for (int c = 0; c < 4; ++c) {
            o.idx[c] = (lo >> (8 * c)) & 255u;
            o.idx[c + 4] = (l2 >> (8 * c)) & 255u;
        }
        const uint32_t v = (hi & 0x7Fu) | ((hi << 1) & 0x7F00u) | ((hi << 2) & 0x7F0000u) | ((hi << 3) & 0x7F000000u);
        const uint32_t a = v ^ (v << 1), b = a ^ (a << 2);
        o.sign = v | ((b ^ (b << 4)) & 0x80808080u);
        o.s0 = o.s1 = static_cast<int>(2u * (hi >> 28) + 1u);
        o.d = half_bits_to_float(r.d);
        return o;
    }
};
struct FmtIQ3S {
    static constexpr int kBytes = 110, kCodes = 512, kCwWeights = 4;
    static constexpr bool kTwoScales = false;
    struct Raw { uint32_t d, l0, l1, l2, l3, hi, s0, s1, sc; };
    static __device__ __forceinline__ Raw load(const uint8_t* blk, int q) {
        const uint8_t *l = blk + 2 + 8 * q, *s = blk + 74 + 4 * q;
        return {ld16(blk), ld16(l), ld16(l + 2), ld16(l + 4), ld16(l + 6), ld8(blk + 66 + q), ld16(s), ld16(s + 2),
                ld8(blk + 106 + (q >> 1)) >> (4 * (q & 1))};
    }
    static __device__ __forceinline__ Group expand(const Raw& r) {
        Group o;
        const uint32_t lo = r.l0 | (r.l1 << 16), l2 = r.l2 | (r.l3 << 16);
        for (int c = 0; c < 4; ++c) {
            o.idx[c] = ((lo >> (8 * c)) & 255u) | (((r.hi >> c) & 1u) << 8);
            o.idx[c + 4] = ((l2 >> (8 * c)) & 255u) | (((r.hi >> (c + 4)) & 1u) << 8);
        }
        o.sign = r.s0 | (r.s1 << 16);
        o.s0 = o.s1 = static_cast<int>(2u * (r.sc & 15u) + 1u);
        o.d = half_bits_to_float(r.d);
        return o;
    }
};

// ---- shared register helpers ----
template <class F> constexpr int kCbVec = F::kCodes * F::kCwWeights / 16;  // size of the codebook in uint4

// 0xFF in byte j where bit 4*(k&1)+j of byte k>>1 of `sign` is set (weight negative), else 0x00.
__device__ __forceinline__ uint32_t negative_mask(uint32_t sign, int k) {
    uint32_t rep, m;
    asm("prmt.b32 %0, %1, 0, %2;" : "=r"(rep) : "r"(sign), "r"(0x1111u * (k >> 1)));
    const uint32_t t = 0x7F7F7F7Fu + (rep & ((k & 1) ? 0x80402010u : 0x08040201u));  // no carry between bytes
    asm("prmt.b32 %0, %1, 0, 0xba98;" : "=r"(m) : "r"(t));                          // replicate each byte's msb
    return m;
}

__device__ __forceinline__ int dp4a(uint32_t a, uint32_t b, int c) {
    int r;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

// 32 decoded weights: signed int8, four per word, and the real scales d*(2*s4+1) (exact in FP32).
struct Dec {
    uint32_t w[8];
    float ds0, ds1;  // weights 0-15 and 16-31; ds1 is used only if F::kTwoScales
};

// Exact for every magnitude from 1 to 127: -m = ~m + 1, and the addition never carries into the next byte, because m >= 1.
template <class F>
__device__ __forceinline__ Dec decode(const typename F::Raw& r, bool ok, const uint32_t* cb) {
    const Group g = F::expand(r);
    Dec o;
#pragma unroll
    for (int c = 0; c < 32 / F::kCwWeights; ++c) {
        if constexpr (F::kCwWeights == 8) {
            const uint2 e = reinterpret_cast<const uint2*>(cb)[g.idx[c]];
            o.w[2 * c] = e.x;
            o.w[2 * c + 1] = e.y;
        } else {
            o.w[c] = cb[g.idx[c]];
        }
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint32_t n = negative_mask(g.sign, k);
        o.w[k] = (o.w[k] ^ n) + (n & 0x01010101u);
    }
    const float d = ok ? g.d : 0.0f;
    o.ds0 = __fmul_rn(d, static_cast<float>(g.s0));
    o.ds1 = F::kTwoScales ? __fmul_rn(d, static_cast<float>(g.s1)) : 0.0f;
    return o;
}

// Value of one group for one activation column. i0/i1 are the exact integer sums of its two halves (or i0 the
// whole group). Every path must use exactly this expression.
template <class F>
__device__ __forceinline__ float group_value(float ds0, float ds1, int i0, int i1, float sx) {
    float t = __fmul_rn(ds0, static_cast<float>(i0));
    if constexpr (F::kTwoScales) t = __fmaf_rn(ds1, static_cast<float>(i1), t);
    return __fmul_rn(sx, t);
}

__device__ __forceinline__ float shfl_xor(float v, int o) { return __shfl_xor_sync(0xFFFFFFFFu, v, o); }

// Sums v[0..R-1] over the 32 lanes in the fixed tree order (offsets 1, 2, 4, 8, 16), exchanging halves so that R
// sums cost about R + 1 shuffles instead of 5R. On return the calling lane holds the total for index
// lane_to_col<R>(lane); lanes 0 .. R-1 cover every index. __fadd_rn keeps the compiler from fusing or reordering.
template <int R> __device__ __forceinline__ int lane_to_col(int lane) {
    if constexpr (R == 1) return 0;
    else if constexpr (R == 2) return lane & 1;
    else if constexpr (R == 4) return ((lane & 1) << 1) | ((lane >> 1) & 1);
    else return ((lane & 1) << 2) | (lane & 2) | ((lane >> 2) & 1);
}
template <int R>
__device__ __forceinline__ float tree_reduce(float* v, int lane) {
    int o = 1;
#pragma unroll
    for (int half = R / 2; half > 0; half >>= 1) {
        const bool up = (lane & o) != 0;  // this lane keeps the upper half of the columns
#pragma unroll
        for (int i = 0; i < half; ++i) {
            const float keep = up ? v[half + i] : v[i], give = up ? v[i] : v[half + i];
            v[i] = __fadd_rn(keep, shfl_xor(give, o));
        }
        o <<= 1;
    }
#pragma unroll
    for (int p = R; p < 32; p <<= 1) v[0] = __fadd_rn(v[0], shfl_xor(v[0], p));
    return v[0];
}

template <class F>
__device__ __forceinline__ void copy_codebook(uint4* s_cb, const uint32_t* cb, int threads) {
#pragma unroll 1
    for (int i = threadIdx.x; i < kCbVec<F>; i += threads) s_cb[i] = reinterpret_cast<const uint4*>(cb)[i];
}

template <class F, int M, int AHEAD, bool SMEM>
__global__ void iq_single_dot(const Params p) {
    const uint8_t* __restrict__ const W = p.W;
    const uint32_t* __restrict__ const cb = p.cb;
    const int8_t* const xq = p.q;
    const Q81Meta* const meta = p.meta;
    const int N = p.N, nb = p.nb, split = p.split;
    static_assert(AHEAD == 1 || AHEAD == 2);
    __shared__ uint4 s_cb[SMEM ? kCbVec<F> : 1];
    __shared__ float s_v[M == 1 ? kMaxWarps : kMaxWarps / 2][kMaxBatches][M];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = p.warps;
    if (!p.guard) pdl_trigger();
    if (warp == warps) {  // the extra warp
        if (SMEM) __syncthreads();
        pdl_wait_fence_trigger();
        if (split > 1) __syncthreads();
        return;
    }
    const int units = p.units, unit = static_cast<int>(static_cast<unsigned>(warp) * p.inv_split >> 16), part = warp - unit * split;
    const int row = blockIdx.x * units + unit, nbatch = (nb + 3) >> 2, K = nb * 256;
    const int end = row < N ? nbatch : 0;            // warps past the last row only take part in the barriers
    const int lane_nb = row < N ? nb - (lane >> 3) : 0;  // this lane's block exists in batch b iff 4b < lane_nb
    const int col = lane_to_col<M>(lane);

    const uint8_t* blk = W + static_cast<size_t>(row) * nb * F::kBytes + (4 * part + (lane >> 3)) * F::kBytes;
    const size_t blk_step = static_cast<size_t>(4 * split * F::kBytes);
    typename F::Raw raw[AHEAD];
    auto fetch = [&](int b) {
#pragma unroll
        for (int a = 0; a < AHEAD; ++a) {
            if (4 * (b + a * split) < lane_nb) raw[a] = F::load(blk, lane & 7);
            blk += blk_step;
        }
    };
    int b0 = part;
    fetch(b0);
    if constexpr (SMEM) { copy_codebook<F>(s_cb, cb, 32 * warps); __syncthreads(); }

    float acc = 0.0f;
    bool waited = false;
    while (b0 < end) {
        Dec dec[AHEAD];
        bool ok[AHEAD];
#pragma unroll
        for (int a = 0; a < AHEAD; ++a) {
            ok[a] = 4 * (b0 + a * split) < lane_nb;  // slots past the end decode garbage and are multiplied by 0
            if constexpr (SMEM) dec[a] = decode<F>(raw[a], ok[a], reinterpret_cast<const uint32_t*>(s_cb));
            else dec[a] = decode<F>(raw[a], ok[a], cb);
        }
        if (b0 + AHEAD * split < end) fetch(b0 + AHEAD * split);
        if (!waited) { pdl_wait(); waited = true; }

        float v[AHEAD][M];
        uint4 xv[AHEAD][M][2];
        float sx[AHEAD][M];
#pragma unroll
        for (int a = 0; a < AHEAD; ++a) {
            const int g = 32 * (b0 + a * split) + lane;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                sx[a][m] = 0.0f;
                if (ok[a]) {
                    const uint4* xp = reinterpret_cast<const uint4*>(xq + m * K + 32 * g);
                    xv[a][m][0] = xp[0];
                    xv[a][m][1] = xp[1];
                    sx[a][m] = meta[m * (K >> 5) + g].scale;
                }
            }
        }
#pragma unroll
        for (int a = 0; a < AHEAD; ++a)
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint32_t* w = dec[a].w;
                int i0 = dp4a(w[0], xv[a][m][0].x, 0), i1 = 0;
                i0 = dp4a(w[1], xv[a][m][0].y, i0);
                i0 = dp4a(w[2], xv[a][m][0].z, i0);
                i0 = dp4a(w[3], xv[a][m][0].w, i0);
                int& hi = F::kTwoScales ? i1 : i0;
                hi = dp4a(w[4], xv[a][m][1].x, hi);
                hi = dp4a(w[5], xv[a][m][1].y, hi);
                hi = dp4a(w[6], xv[a][m][1].z, hi);
                hi = dp4a(w[7], xv[a][m][1].w, hi);
                v[a][m] = group_value<F>(dec[a].ds0, dec[a].ds1, i0, i1, sx[a][m]);
            }
        if constexpr (M == 1) {
            const float t = tree_reduce<AHEAD>(&v[0][0], lane);
            const int b = b0 + lane_to_col<AHEAD>(lane) * split;
            if (lane < AHEAD && b < end) s_v[unit][b][0] = t;
        } else {
#pragma unroll
            for (int a = 0; a < AHEAD; ++a) {
                const int b = b0 + a * split;
                if (b >= end) break;
                const float t = tree_reduce<M>(v[a], lane);
                if (split == 1) acc = __fadd_rn(acc, t);
                else if (lane < M) s_v[unit][b][col] = t;
            }
        }
        b0 += AHEAD * split;
    }
    if (!waited) pdl_wait();
    if (split > 1) __syncthreads();
    else __syncwarp();
    if (part == 0 && lane < M && row < N) {
        if (M == 1 || split > 1)
            for (int i = 0; i < end; ++i) acc = __fadd_rn(acc, s_v[unit][i][col]);
        p.y[static_cast<size_t>(col) * N + row] = __fmul_rn(acc, p.unit);
    }
}

struct MmaTile {
    uint4 w[16][33];      // [group][4*g + t]: words 2t of rows g and g+8, then words 2t+1 of rows g and g+8
    float2 ds[2][16][9];  // [half][group][g]: scales of rows g and g+8
};

__device__ __forceinline__ void mma_s8(int c[4], const uint4& a, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "r"(0));
}

// Dynamic shared memory: codebook, one MmaTile per warp, then split-K partial sums [unit][batch][lane].
template <class F, int M, bool SMEM>
__global__ void iq_single_mma(const Params p) {
    const uint8_t* __restrict__ const W = p.W;
    const uint32_t* __restrict__ const cb = p.cb;
    const int8_t* const xq = p.q;
    const int N = p.N, nb = p.nb, split = p.split;
    extern __shared__ uint4 s_dyn[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = p.warps;
    if (!p.guard) pdl_trigger();
    if (warp == warps) {  // the extra warp
        if (SMEM) __syncthreads();
        pdl_wait_fence_trigger();
        if (split > 1) __syncthreads();
        return;
    }
    const int units = p.units, unit = static_cast<int>(static_cast<unsigned>(warp) * p.inv_split >> 16), part = warp - unit * split;
    const int row0 = (blockIdx.x * units + unit) * kMmaRows, nbatch = (nb + 3) >> 2, K = nb * 256;
    const int end = row0 < N ? nbatch : 0;
    const size_t row_bytes = static_cast<size_t>(nb) * F::kBytes;
    MmaTile* tiles = reinterpret_cast<MmaTile*>(s_dyn + (SMEM ? kCbVec<F> : 0));
    MmaTile& tile = tiles[warp];
    float4* s_v = reinterpret_cast<float4*>(tiles + warps) + unit * nbatch * 32;

    // Decode: lane -> group grp of the tile and rows {r, r+8} for r = 2i + hi, i = 0..3.
    const int grp = lane & 15, hi = lane >> 4;
    const uint8_t* base = W + (row0 + hi) * row_bytes + (grp >> 3) * F::kBytes;
    typename F::Raw raw[4][2];
    bool ok[4][2];
    auto fetch = [&](int first_blk) {
        const uint8_t* p0 = base + first_blk * F::kBytes;
        const bool blk_ok = first_blk + (grp >> 3) < nb;
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int r = 2 * i + 8 * j;
                ok[i][j] = blk_ok && row0 + hi + r < N;
                if (ok[i][j]) raw[i][j] = F::load(p0 + r * row_bytes, grp & 7);
            }
    };
    // Multiply: lane -> rows g, g+8 and columns ma, mb; it supplies column g of B.
    const int g = lane >> 2, t = lane & 3, mx = g & (M - 1), ma = (2 * t) & (M - 1), mb = ma + 1;

    int b = part, h = 0;
    if (b < end) fetch(4 * b);
    if constexpr (SMEM) { copy_codebook<F>(s_dyn, cb, 32 * warps); __syncthreads(); }

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f}, sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool waited = false;
    while (b < end) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            Dec d[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                if constexpr (SMEM) d[j] = decode<F>(raw[i][j], ok[i][j], reinterpret_cast<const uint32_t*>(s_dyn));
                else d[j] = decode<F>(raw[i][j], ok[i][j], cb);
            }
            const int r = 2 * i + hi;
#pragma unroll
            for (int k = 0; k < 4; ++k) tile.w[grp][4 * r + k] = make_uint4(d[0].w[2 * k], d[1].w[2 * k], d[0].w[2 * k + 1], d[1].w[2 * k + 1]);
            tile.ds[0][grp][r] = make_float2(d[0].ds0, d[1].ds0);
            if constexpr (F::kTwoScales) tile.ds[1][grp][r] = make_float2(d[0].ds1, d[1].ds1);
        }
        __syncwarp();
        const int blk0 = 4 * b + 2 * h;
        const bool last_half = h == 1 || blk0 + 2 >= nb;  // the second half of the last batch may not exist
        const int next_b = last_half ? b + split : b, next_h = last_half ? 0 : 1;
        if (next_b < end) fetch(4 * next_b + 2 * next_h);
        if (!waited) { pdl_wait(); waited = true; }

        float half[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
        for (int k = 0; k < 2 && blk0 + k < nb; ++k) {
            const uint2* xp = reinterpret_cast<const uint2*>(xq + mx * K + 256 * (blk0 + k)) + t;
            const float4 *pa = reinterpret_cast<const float4*>(p.meta + ma * (K >> 5) + 8 * (blk0 + k)), *pb = reinterpret_cast<const float4*>(p.meta + mb * (K >> 5) + 8 * (blk0 + k));
            float sa[8], sb[8];  // {scale, sum, scale, sum} per vector
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 u = pa[i], v = pb[i];
                sa[2 * i] = u.x;
                sa[2 * i + 1] = u.z;
                sb[2 * i] = v.x;
                sb[2 * i + 1] = v.z;
            }
            float l1[4], l2[4], l3[4];  // pending left operands of the tree, same order as tree_reduce()
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const uint2 x = xp[4 * q];
                const uint4 a = tile.w[8 * k + q][lane];
                const float2 e = tile.ds[0][8 * k + q][g];
                float v[4];
                int c[4];
                if constexpr (F::kTwoScales) {
                    const bool lo = t < 2;
                    const float2 e1 = tile.ds[1][8 * k + q][g];
                    int c1[4];
                    mma_s8(c, a, lo ? x.x : 0u, lo ? x.y : 0u);
                    mma_s8(c1, a, lo ? 0u : x.x, lo ? 0u : x.y);
                    v[0] = group_value<F>(e.x, e1.x, c[0], c1[0], sa[q]);
                    v[1] = group_value<F>(e.x, e1.x, c[1], c1[1], sb[q]);
                    v[2] = group_value<F>(e.y, e1.y, c[2], c1[2], sa[q]);
                    v[3] = group_value<F>(e.y, e1.y, c[3], c1[3], sb[q]);
                } else {
                    mma_s8(c, a, x.x, x.y);
                    v[0] = group_value<F>(e.x, 0.0f, c[0], 0, sa[q]);
                    v[1] = group_value<F>(e.x, 0.0f, c[1], 0, sb[q]);
                    v[2] = group_value<F>(e.y, 0.0f, c[2], 0, sa[q]);
                    v[3] = group_value<F>(e.y, 0.0f, c[3], 0, sb[q]);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float u = v[j];
                    if ((q & 1) == 0) { l1[j] = u; continue; }
                    u = __fadd_rn(l1[j], u);
                    if ((q & 2) == 0) { l2[j] = u; continue; }
                    u = __fadd_rn(l2[j], u);
                    if ((q & 4) == 0) { l3[j] = u; continue; }
                    half[j] = __fadd_rn(half[j], __fadd_rn(l3[j], u));
                }
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) sum[j] = __fadd_rn(sum[j], half[j]);
        if (last_half) {
            if (split > 1) s_v[b * 32 + lane] = make_float4(sum[0], sum[1], sum[2], sum[3]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[j] = __fadd_rn(acc[j], sum[j]);
                sum[j] = 0.0f;
            }
        }
        b = next_b;
        h = next_h;
        __syncwarp();
    }
    if (!waited) pdl_wait();
    if (split > 1) __syncthreads();
    if (part == 0 && 2 * t < M) {
        if (split > 1) {
            acc[0] = acc[1] = acc[2] = acc[3] = 0.0f;
            for (int i = 0; i < end; ++i) {
                const float4 v = s_v[i * 32 + lane];
                acc[0] = __fadd_rn(acc[0], v.x);
                acc[1] = __fadd_rn(acc[1], v.y);
                acc[2] = __fadd_rn(acc[2], v.z);
                acc[3] = __fadd_rn(acc[3], v.w);
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int row = row0 + g + (j & 2 ? 8 : 0);
            if (row < N) p.y[static_cast<size_t>(j & 1 ? mb : ma) * N + row] = __fmul_rn(acc[j], p.unit);
        }
    }
}
}  // namespace detail

// ============================================================================
// Codebook, configuration and launch
// ============================================================================
struct Book {
    Format format = Format::kIQ2_XXS;
    float unit = 1.0f;
    std::uint32_t* table = nullptr;
};

// mag: codes x weights magnitudes of 1 to 127, one byte each.
inline cudaError_t register_book(Format f, const std::uint8_t* mag, int codes, int weights, float unit, Book* out) {
    const int want = f == Format::kIQ2_S ? 1024 : f == Format::kIQ2_XS || f == Format::kIQ3_S ? 512 : 256;
    const int per = f == Format::kIQ3_XXS || f == Format::kIQ3_S ? 4 : 8;
    if (f == Format::kIQ4_XS || codes != want || weights != per || !mag || !out) return cudaErrorInvalidValue;
    const int words = per / 4;
    std::vector<std::uint32_t> t(static_cast<std::size_t>(codes) * words, 0u);
    for (int c = 0; c < codes; ++c) {
        for (int j = 0; j < per; ++j) {
            const std::uint8_t m = mag[c * per + j];
            if (m < 1 || m > 127) return cudaErrorInvalidValue;
            t[words * c + (j >> 2)] |= static_cast<std::uint32_t>(m) << (8 * (j & 3));
        }
    }
    Book b;
    b.format = f;
    b.unit = unit;
    cudaError_t e = cudaMalloc(&b.table, t.size() * 4);
    if (e != cudaSuccess) return e;
    e = cudaMemcpy(b.table, t.data(), t.size() * 4, cudaMemcpyHostToDevice);
    if (e != cudaSuccess) {
        cudaFree(b.table);
        return e;
    }
    *out = b;
    return cudaSuccess;
}
inline void release_book(Book* b) {
    if (b->table) cudaFree(b->table);
    b->table = nullptr;
}

enum class Path : std::uint8_t { kDot, kMma };
struct Config {
    Book book;
    Path path = Path::kDot;
    int warps = 4;      // per CTA, a multiple of split, without the extra warp
    int split = 1;      // warps that share one row (kDot) or 16 rows (kMma)
    int ahead = 1;      // kDot with M = 1: batches of 1024 weights per round, 1 or 2
    bool smem = false;  // codebook in shared memory, or read through L1 (always L1 for kDot with M > 1)
    Trigger trigger = Trigger::kAfterWait;
    bool exact_shape = false;  // information from default_config(): these settings were measured for this shape. launch() does not read it
};

using KernelFn = void (*)(detail::Params);
template <class F>
inline KernelFn kernel_of(const Config& c, int M) {
    using namespace detail;
    if (c.path == Path::kMma) {
        if (M == 4) return c.smem ? iq_single_mma<F, 4, true> : iq_single_mma<F, 4, false>;
        return c.smem ? iq_single_mma<F, 8, true> : iq_single_mma<F, 8, false>;
    }
    if (M == 4) return iq_single_dot<F, 4, 1, false>;
    if (M == 8) return iq_single_dot<F, 8, 1, false>;
    if (c.ahead == 2) return c.smem ? iq_single_dot<F, 1, 2, true> : iq_single_dot<F, 1, 2, false>;
    return c.smem ? iq_single_dot<F, 1, 1, true> : iq_single_dot<F, 1, 1, false>;
}
template <class Use>
inline auto with_format(Format f, const Use& use) {
    using namespace detail;
    return f == Format::kIQ2_XXS ? use(FmtIQ2XXS{}) : f == Format::kIQ2_XS ? use(FmtIQ2XS{}) : f == Format::kIQ2_S ? use(FmtIQ2S{}) : f == Format::kIQ3_XXS ? use(FmtIQ3XXS{}) : use(FmtIQ3S{});
}

// Settings by the number of SMs and the shape, timed with PDL and the safe trigger on RTX PRO 6000, 5090, 5080, 5070 and 5060 Ti for the three
// matrices below. Other shapes get those of the measured matrix with the nearest number of rows. Config::exact_shape is true only for IQ2_S and
// IQ3_S, N = 3072, 4608 or 9216 and K = 3072; IQ2_XXS and IQ2_XS use the settings of IQ2_S, IQ3_XXS those of IQ3_S.
namespace detail {
struct Setting {
    Path path;
    std::uint8_t warps, split;
    bool smem;
};
}  // namespace detail
inline Config default_config(const Card& card, const Book& book, int M, int N, int K) {
    constexpr Path kD = Path::kDot, kM = Path::kMma;
    static const detail::Setting table[4][3][2][3] = {  // [120, 60, 40 SMs and more, fewer][M = 1, 4, 8][IQ2, IQ3][rows]
        {{{{kD, 6, 1, true}, {kD, 8, 1, true}, {kD, 8, 1, true}}, {{kD, 6, 1, true}, {kD, 8, 1, true}, {kD, 8, 1, true}}},
          {{{kM, 3, 3, true}, {kM, 6, 3, true}, {kM, 6, 3, true}}, {{kD, 3, 1, false}, {kD, 8, 1, false}, {kD, 3, 1, false}}},
          {{{kM, 3, 3, true}, {kM, 6, 3, true}, {kM, 3, 3, true}}, {{kM, 4, 4, true}, {kM, 4, 4, true}, {kM, 4, 4, true}}}},
        {{{{kD, 4, 1, true}, {kD, 8, 1, true}, {kD, 8, 1, true}}, {{kD, 4, 1, true}, {kD, 4, 1, true}, {kD, 4, 1, true}}},
          {{{kM, 2, 2, true}, {kM, 4, 2, false}, {kM, 2, 1, false}}, {{kD, 3, 1, false}, {kD, 3, 1, false}, {kM, 4, 1, true}}},
          {{{kM, 2, 2, true}, {kM, 4, 2, false}, {kM, 2, 1, false}}, {{kD, 3, 1, false}, {kM, 4, 2, true}, {kM, 4, 1, true}}}},
        {{{{kD, 8, 1, true}, {kD, 8, 1, true}, {kD, 8, 1, true}}, {{kD, 8, 1, true}, {kD, 8, 1, true}, {kD, 4, 1, true}}},
          {{{kM, 4, 2, false}, {kM, 3, 1, true}, {kM, 3, 1, false}}, {{kD, 3, 1, false}, {kD, 3, 1, false}, {kD, 3, 1, false}}},
          {{{kM, 4, 2, false}, {kM, 3, 1, true}, {kM, 3, 1, true}}, {{kM, 4, 2, true}, {kM, 4, 1, true}, {kM, 2, 1, true}}}},
        {{{{kD, 8, 1, true}, {kD, 8, 1, true}, {kD, 8, 1, true}}, {{kD, 8, 1, true}, {kD, 3, 1, true}, {kD, 4, 1, true}}},
          {{{kM, 3, 1, true}, {kM, 2, 1, false}, {kM, 2, 1, false}}, {{kD, 3, 1, false}, {kM, 4, 1, true}, {kM, 2, 1, true}}},
          {{{kM, 3, 1, true}, {kM, 2, 1, false}, {kM, 2, 1, false}}, {{kM, 2, 1, true}, {kM, 2, 1, true}, {kM, 4, 1, true}}}}};
    const int sms = card.sm_count, cards = sms >= 120 ? 0 : sms >= 60 ? 1 : sms >= 40 ? 2 : 3, rows = N < 3840 ? 0 : N < 6912 ? 1 : 2;
    const bool iq3 = book.format == Format::kIQ3_XXS || book.format == Format::kIQ3_S;
    const detail::Setting& s = table[cards][M == 1 ? 0 : M <= 4 ? 1 : 2][iq3][rows];
    Config c;
    c.book = book;
    c.path = s.path;
    c.warps = s.warps;
    c.split = s.split;
    c.smem = s.smem;
    c.exact_shape = (M == 1 || M == 4 || M == 8) && K == 3072 && (N == 3072 || N == 4608 || N == 9216) && (book.format == Format::kIQ2_S || book.format == Format::kIQ3_S);
    return c;
}

inline cudaError_t launch(const GroupedGemv<ActQ81>& g, const Config& c, cudaStream_t stream, bool pdl) {
    const auto bad = [](const void* p, std::size_t n) { return !p || reinterpret_cast<std::uintptr_t>(p) % n != 0; };
    const bool mma = c.path == Path::kMma, one = g.M == 1;
    if (bad(g.dense, 2) || bad(c.book.table, 16) || bad(g.x.q, 16) || bad(g.x.meta, 16) || bad(g.y, 4) || g.sum || c.book.format == Format::kIQ4_XS || c.trigger == Trigger::kEnd || g.N < 1 || g.K < 256 || g.K % 256 != 0 || g.K > 1024 * kMaxBatches ||
        (!one && g.M != 4 && g.M != 8) || (mma && one) || c.split < 1 || c.warps < c.split || c.warps > (mma ? kMmaMaxWarps : kMaxWarps) || c.warps % c.split != 0 || c.ahead < 1 || c.ahead > (one ? 2 : 1))
        return cudaErrorInvalidValue;
    const int rows = c.warps / c.split * (mma ? kMmaRows : 1);
    std::size_t dyn = 0;
    if (mma) {
        const std::size_t table = with_format(c.book.format, [](auto f) { return static_cast<std::size_t>(16 * detail::kCbVec<decltype(f)>); });
        dyn = (c.smem ? table : 0) + c.warps * sizeof(detail::MmaTile) + (c.split > 1 ? static_cast<std::size_t>(c.warps / c.split) * ((g.K + 1023) / 1024) * 32 * sizeof(float4) : 0);
    }
    const bool guard = pdl && c.trigger != Trigger::kStart;
    const detail::Params p{g.dense, c.book.table, g.x.q, g.x.meta, g.y, c.book.unit, g.N, g.K / 256, c.split, c.warps, c.warps / c.split, 65535u / static_cast<unsigned>(c.split) + 1u, guard};
    const KernelFn kernel = with_format(c.book.format, [&](auto f) { return kernel_of<decltype(f)>(c, g.M); });
    return sm120::launch(kernel, dim3((g.N + rows - 1) / rows), dim3(32 * (c.warps + guard)), dyn, stream, pdl, p);
}

}  // namespace strata::cuda::sm120::single