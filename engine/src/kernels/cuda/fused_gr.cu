// src/kernels/cuda/fused_gr.cu - see include/strata/kernels/fused_gr.hpp.
#include "strata/core/emulate.hpp"
#include "strata/core/sm75_series.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/nv8211.hpp"
#include "strata/core/dispatch_stats.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/core/q4_opt.hpp"
#define STRATA_Q81_FASTMATH_DIV 1   // #3948: the q8_1 tails divide as native_mmvq.cu (--use_fast_math) does, see q8_1_finite.hpp
#include "strata/kernels/q8_1_finite.hpp"   // #606: q8_1_ds
#include "strata/core/geometry.hpp"
#include "strata/core/bw_dense_defaults.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "../../backends/cuda/dense.hpp"
#include <stdexcept>
#include "strata/kernels/dense_i8_tc.hpp"
#include "strata/core/r9700_q4.hpp"
#include "strata/core/kqp_amd.hpp"
#include "strata/core/kqp_parallel.hpp"
#if __has_include("strata/core/kqp_cuda.hpp")
#include "strata/core/kqp_cuda.hpp"
#define STRATA_FUSED_GR_HAS_KQP_CUDA 1
#else
#define STRATA_FUSED_GR_HAS_KQP_CUDA 0
#endif
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "s26_tsum.cuh"

#include <cuda_fp16.h>
#if !defined(__HIPCC__)
#include <cuda_bf16.h>
#endif
#include <cuda_runtime.h>

#include <atomic>
#include <mutex>
#include <type_traits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::kernels {
bool rdna_gr_enabled();
bool rdna_gr_q8_no_cnt();
void rdna_gr_read_multi(const FusedGrArgs* a, int n_tok, float* scratch, void* stream,
                        unsigned long long* sb = nullptr, int si = 0);
void rdna_gr_init();
void rdna_gr_mark_bad(int dev);
}  // namespace strata::kernels

namespace strata::kernels {
namespace {

constexpr int N = strata::core::kCompiledGeometry.n_embd;         // 2560 in Flash-Next
constexpr int HC = strata::core::kCompiledGeometry.hc;           // streams
constexpr int D = N * HC;       // 10240
constexpr int LR = strata::core::kCompiledGeometry.hc_lr;         // 320
// the latency-hidden norm/up (gr_norm_fast_kernel / gr_up_fast_kernel, STRATA_GR_FAST): gfx906's, built for CUDA too
#if defined(STRATA_HIP_GFX906) || !defined(__HIPCC__)
#define STRATA_GR_FAST_BUILD 1
#else
#define STRATA_GR_FAST_BUILD 0
#endif
static_assert(N == strata::core::kCompiledGeometry.n_embd && HC == strata::core::kCompiledGeometry.hc && LR == strata::core::kCompiledGeometry.hc_lr, "fused_gr is compiled for core/geometry.hpp");
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int DOWN_BLOCKS = LR / WARPS;          // 40 blocks of 8 rows; one more for the inject rows
constexpr int UP_COLS = 32;                      // columns d per `up` block (x 4 streams = 128 rows)
constexpr int UP_BLOCKS = N / UP_COLS;           // 80

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
// warp_sum of 8 independent values at once, token t's total ending in every lane whose bits 4..2 spell t ((lane >> 2) & 7).  The same
// additions as warp_sum(a[t]) in the same order (offset 16, 8, 4, 2, 1; a + b = b + a, so a lane adding its partner's value to its own gets the
// bits the plain butterfly gets): each level only exchanges the half of the values the partner keeps, 4 + 2 + 1 + 1 + 1 shuffles instead of 40.
__device__ __forceinline__ float warp_sum8(const float (&a)[8], int lane) {
    const bool h4 = (lane & 16) != 0, h3 = (lane & 8) != 0, h2 = (lane & 4) != 0;
    float b[4], c[2];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float send = h4 ? a[j] : a[j + 4], keep = h4 ? a[j + 4] : a[j];
        b[j] = keep + __shfl_xor_sync(0xffffffffu, send, 16);
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float send = h3 ? b[j] : b[j + 2], keep = h3 ? b[j + 2] : b[j];
        c[j] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
    }
    const float send = h2 ? c[0] : c[1], keep = h2 ? c[1] : c[0];
    float d = keep + __shfl_xor_sync(0xffffffffu, send, 4);
    d += __shfl_xor_sync(0xffffffffu, d, 2);
    d += __shfl_xor_sync(0xffffffffu, d, 1);
    return d;
}
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + __expf(-x)); }

// 8 bf16 packed in a uint4, unpacked to two float4 once when reused across tokens.
struct Bf16x8 { float4 a, b; };
__device__ __forceinline__ Bf16x8 unpack8(const uint4 w) {
    return {
        make_float4(__uint_as_float(w.x << 16), __uint_as_float(w.x & 0xffff0000u),
                    __uint_as_float(w.y << 16), __uint_as_float(w.y & 0xffff0000u)),
        make_float4(__uint_as_float(w.z << 16), __uint_as_float(w.z & 0xffff0000u),
                    __uint_as_float(w.w << 16), __uint_as_float(w.w & 0xffff0000u))
    };
}
__device__ __forceinline__ float dot8u(const Bf16x8& w, const float4 x0, const float4 x1) {
    float acc = 0.0f;
    acc = fmaf(w.a.x, x0.x, acc);
    acc = fmaf(w.a.y, x0.y, acc);
    acc = fmaf(w.a.z, x0.z, acc);
    acc = fmaf(w.a.w, x0.w, acc);
    acc = fmaf(w.b.x, x1.x, acc);
    acc = fmaf(w.b.y, x1.y, acc);
    acc = fmaf(w.b.z, x1.z, acc);
    acc = fmaf(w.b.w, x1.w, acc);
    return acc;
}
__device__ __forceinline__ float dot8u_ptr(const Bf16x8& w, const float* x) {
    const float4* x4 = reinterpret_cast<const float4*>(x);
    return dot8u(w, x4[0], x4[1]);
}

// 8 bf16 packed in a uint4 against 8 16-byte-aligned floats (same 8-FMA order).
__device__ __forceinline__ float dot8(const uint4 w, const float* x) {
    return dot8u_ptr(unpack8(w), x);
}

// STRATA_HC_Q8: a weight chunk of 8 values in one uint4 register either way - bf16 (4 words), or Q8 (8 int8 codes in
// .x/.y and the chunk's 32-value block scale in .z), so the kernels keep their register budget.
__device__ __forceinline__ float dot8q(const uint32_t a, const uint32_t b, const float* x) {
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) acc = fmaf((float) (int8_t) (a >> (8 * i)), x[i], acc);
#pragma unroll
    for (int i = 0; i < 4; ++i) acc = fmaf((float) (int8_t) (b >> (8 * i)), x[4 + i], acc);
    return acc;
}
/// STRATA_HC_REQ8: the chunk at element `e` (a multiple of 8) of a matrix - bf16 `wb`, or (Q8 and `sq` non-null)
/// int8 codes with scales `sq`, packed into the same uint4 register as 8 int8 codes in .x/.y and the 32-value block's
/// scale in .z.  Q8 is a template parameter: the BF16 instantiations compile exactly as before.
template <bool Q8>
__device__ __forceinline__ uint4 ldw(const uint16_t* wb, const float* sq, size_t e) {
    if constexpr (Q8) {
        if (sq != nullptr) {
            const uint2 v = __ldg(reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(wb) + e));
            return make_uint4(v.x, v.y, __float_as_uint(__ldg(sq + e / 32)), 0u);
        }
    }
    return __ldg(reinterpret_cast<const uint4*>(wb + e));
}
template <bool Q8>
__device__ __forceinline__ float dotw(const bool q8, const uint4 w, const float* x) {
    if constexpr (Q8) {
        if (q8) return __uint_as_float(w.z) * dot8q(w.x, w.y, x);
    }
    return dot8(w, x);
}

// The single-token down kernel keeps the whole normalised hidden row (D floats) in shared memory: static while it fits the
// 48 KB a static allocation may take (Flash-Next: 40 KB), dynamic (opted in at the launch) beyond (hidden 3072 and up).
constexpr bool kDownDynXn = (size_t) D * 4 + 512 > 48 * 1024;
template <bool Q8 = false>
__global__ void __launch_bounds__(THREADS) gr_down_kernel(FusedGrArgs a) {
    __shared__ __align__(16) float xn_static[kDownDynXn ? 1 : D];
    extern __shared__ __align__(16) float xn_dyn[];
    float* const xn = kDownDynXn ? xn_dyn : xn_static;
    __shared__ float part[WARPS][HC];
    __shared__ float s_rs[HC];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    float gw[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) gw[c] = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
    // 1. R' * w_norm into shared memory, and the per-stream sums of squares of R'.
    float ss[HC] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = t * 4; i < D; i += THREADS * 4) {
        const int c = i / N, d = i - c * N;
        const float4 g = __ldg(reinterpret_cast<const float4*>(a.w_norm + i));
        float4 r = *reinterpret_cast<const float4*>(a.R + i);
        if (a.apply) {
            const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + d);
            r.x = fmaf(b.x, gw[c], r.x); r.y = fmaf(b.y, gw[c], r.y);
            r.z = fmaf(b.z, gw[c], r.z); r.w = fmaf(b.w, gw[c], r.w);
        }
        float sq = r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) if (cc == c) ss[cc] += sq;
        *reinterpret_cast<float4*>(xn + i) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
    }
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const float v = warp_sum(ss[c]);
        if (lane == 0) part[warp][c] = v;
    }
    __syncthreads();
    if (t < HC) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += part[w][t];
        s_rs[t] = rsqrtf(s / (float) N + a.eps);
        if (blockIdx.x == 0) a.rs[t] = s_rs[t];
    }
    __syncthreads();
    for (int i = t; i < D; i += THREADS) xn[i] *= s_rs[i / N];
    __syncthreads();
    // 2. one warp per output row: 10240 bf16 = 1280 chunks of 8, 40 per lane.
    const bool inject_block = blockIdx.x == DOWN_BLOCKS;
    const int row = inject_block ? warp : blockIdx.x * WARPS + warp;
    if (inject_block && (a.w_inject == nullptr || warp >= HC)) return;
    const uint16_t* wmat = inject_block ? a.w_inject : a.w_down;
    const float* sq = (Q8 && !inject_block) ? a.s_down : nullptr;   // the inject rows stay bf16
    const bool q8 = Q8 && !inject_block;
    float acc = 0.0f;
#pragma unroll 4
    for (int j = lane; j < D / 8; j += 32) acc += dotw<Q8>(q8, ldw<Q8>(wmat, sq, (size_t) row * D + (size_t) j * 8), xn + j * 8);
    acc = warp_sum(acc);
    if (lane != 0) return;
    if (inject_block) {
        a.inject_out[row] = acc;
    } else {
        const float x = acc / (float) HC;
        a.lo[row] = x / (1.0f + __expf(-x));
    }
}

template <bool Q8 = false>
__global__ void __launch_bounds__(THREADS) gr_up_kernel(FusedGrArgs a) {
    __shared__ __align__(16) float lo[LR];
    __shared__ float g[HC][UP_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UP_COLS;
    for (int k = t; k < LR; k += THREADS) lo[k] = a.lo[k];
    __syncthreads();
    // 128 rows (4 streams x 32 columns), 16 per warp: 320 bf16 = 40 chunks of 8.
    for (int r = warp; r < HC * UP_COLS; r += WARPS) {
        const int c = r / UP_COLS, dd = r - c * UP_COLS, i = c * N + d0 + dd;
        const bool q8 = Q8;
        float acc = dotw<Q8>(q8, ldw<Q8>(a.w_up, a.s_up, (size_t) i * LR + (size_t) lane * 8), lo + lane * 8);
        if (lane < LR / 8 - 32)
            acc += dotw<Q8>(q8, ldw<Q8>(a.w_up, a.s_up, (size_t) i * LR + (size_t) (32 + lane) * 8), lo + (32 + lane) * 8);
        acc = warp_sum(acc);
        if (lane == 0) {
            float rv = a.R[i];
            if (a.apply) {
                rv = fmaf(a.bo_prev[d0 + dd], 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC), rv);
                a.R_out[i] = rv;                       // this block owns column d0+dd of every stream
            }
            const float x = rv * a.w_norm[i] * a.rs[c];
            g[c][dd] = x * sigmoidf_(acc);
        }
    }
    __syncthreads();
    if (t < UP_COLS) {
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[c][t];
        a.mixed[d0 + t] = s / (float) HC;
    }
}

// ================================ plan v0.3 P6: T tokens, one weight read ================================
struct GrMulti {
    FusedGrArgs a[kFusedGrMaxT];
    float* xn;
    int T;
};


// S26 STRATA_QFUSE=1: the q8_1 image of `mixed`, written by the up kernels below. A q8_1 block is 32 columns and an
// up block owns UPM_COLS = 16, so the second of the two blocks that own a 32-column group (a per-group counter,
// incremented after the block's writes are fenced, reset by that block for the next launch) reads the 32 values back
// and quantizes them with native_quantize_q8_1_kernel's quantizer: one warp per token, the same XOR-tree max and sum,
// d = amax / 127, roundf(x / d), ds = (d, sum) - the bytes the separate launch writes.
struct GrQ81 { half2 ds; int8_t qs[32]; };
static_assert(2 * 16 == 32, "two up blocks per q8_1 group");
template <int BLOCKS_PER_Q8 = 2>
__device__ __forceinline__ void gr_q8_tail_n(const GrMulti& m, int d0) {
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned* c = m.a[0].q8_cnt + d0 / 32;
        last = atomicAdd(c, 1u) == (unsigned) (BLOCKS_PER_Q8 - 1);
        if (last) atomicExch(c, 0u);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp >= m.T) return;
    const int c0 = (d0 / 32) * 32;
    const float xi = *reinterpret_cast<const volatile float*>(m.a[warp].mixed + c0 + lane);
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float d = q8_1_finite(q81_div(amax, 127.0f));   // #606: as native_quantize_q8_1_kernel - finite blocks bit for bit
    const int8_t q = q8_1_quant(xi, d, amax);
    GrQ81* y = reinterpret_cast<GrQ81*>(m.a[warp].q8_mixed) + c0 / 32;
    y->qs[lane] = q;
    if (lane == 0) y->ds = q8_1_ds(d, sum);   // #606: clamped scale/sum - an unclamped pair NaN-poisons the dot path
}
__device__ __forceinline__ void gr_q8_tail(const GrMulti& m, int d0) { gr_q8_tail_n<2>(m, d0); }

// 4-warp safe Q8_1 tail for 128-thread up kernels (UP_COLS=4 or UP8_COLS=8 non-cluster fallback; handles T=1..8).
template <int BLOCKS_PER_Q8>
__device__ __forceinline__ void gr_q8_tail_n_4w(const GrMulti& m, int d0) {
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned* c = m.a[0].q8_cnt + d0 / 32;
        last = atomicAdd(c, 1u) == (unsigned) (BLOCKS_PER_Q8 - 1);
        if (last) atomicExch(c, 0u);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int c0 = (d0 / 32) * 32;
    for (int tk = warp; tk < m.T; tk += 4) {
        const float xi = *reinterpret_cast<const volatile float*>(m.a[tk].mixed + c0 + lane);
        float amax = fabsf(xi), sum = xi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float d = q8_1_finite(q81_div(amax, 127.0f));
        const int8_t q = q8_1_quant(xi, d, amax);
        GrQ81* y = reinterpret_cast<GrQ81*>(m.a[tk].q8_mixed) + c0 / 32;
        y->qs[lane] = q;
        if (lane == 0) y->ds = q8_1_ds(d, sum);
    }
}
// Step 1 of `gr_down_kernel`, one block per token, same threads and reduction order: rs[t] and xn[t] to global.
__global__ void __launch_bounds__(THREADS) gr_norm_multi_kernel(GrMulti m) {
    __shared__ float part[WARPS][HC];
    __shared__ float s_rs[HC];
    const FusedGrArgs& a = m.a[blockIdx.x];
    float* xn = m.xn + (size_t) blockIdx.x * D;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    float gw[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) gw[c] = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
    float ss[HC] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = t * 4; i < D; i += THREADS * 4) {
        const int c = i / N, d = i - c * N;
        const float4 g = __ldg(reinterpret_cast<const float4*>(a.w_norm + i));
        float4 r = *reinterpret_cast<const float4*>(a.R + i);
        if (a.apply) {
            const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + d);
            r.x = fmaf(b.x, gw[c], r.x); r.y = fmaf(b.y, gw[c], r.y);
            r.z = fmaf(b.z, gw[c], r.z); r.w = fmaf(b.w, gw[c], r.w);
        }
        float sq = r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) if (cc == c) ss[cc] += sq;
        *reinterpret_cast<float4*>(xn + i) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
    }
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const float v = warp_sum(ss[c]);
        if (lane == 0) part[warp][c] = v;
    }
    __syncthreads();
    if (t < HC) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += part[w][t];
        s_rs[t] = rsqrtf(s / (float) N + a.eps);
        a.rs[t] = s_rs[t];
    }
    __syncthreads();
    for (int i = t; i < D; i += THREADS) xn[i] *= s_rs[i / N];
}

// Step 2 of `gr_down_kernel` for T tokens.  One warp per row (so each lane accumulates the same chunks in the
// same order as the single-token kernel); per tile the lane's weight chunks are loaded BEFORE the activation
// tile is staged, so the DRAM and L2 traffic are in flight together.
//
// TILEV = xn floats per token staged at a time.  The tile only changes the staging granularity: the lane's chunk
// order (lane + 32*q within the tile, tiles ascending) is strictly increasing for either value, so the results are
// bitwise identical to `gr_down_kernel` for both.  2560 stages 320 chunks of 8 per tile (10 per lane); cards whose
// opt-in below 8 * 2560 * 4 B slices the tokens - sm_75 (64 KiB) carries 6 tokens of it - run TILEV 1280 instead,
// which fits all eight tokens in one 40 KiB launch and stages 160 chunks of 8 (5 per lane, half the registers held
// for the weight prefetch); smaller tiles raise how many blocks share an SM (the 41-block grid), e.g. three blocks
// of four tokens instead of one on sm_75.
template <int TILEV, int MAX_T = kFusedGrMaxT, bool Q8 = false>
__global__ void __launch_bounds__(THREADS) gr_down_multi_kernel(GrMulti m) {
    constexpr int TQ = TILEV / 8 / 32;      // uint4 weight chunks per lane per tile
    extern __shared__ __align__(16) float tile[];   // [T][TILEV]
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = m.T;
    const bool inject_block = blockIdx.x == DOWN_BLOCKS;
    const int row = inject_block ? warp : blockIdx.x * WARPS + warp;
    const bool active = !(inject_block && (m.a[0].w_inject == nullptr || warp >= HC));
    const uint16_t* wmat = inject_block ? m.a[0].w_inject : m.a[0].w_down;
    const float* sq = (Q8 && !inject_block) ? m.a[0].s_down : nullptr;   // the inject rows stay bf16
    const bool q8 = Q8 && !inject_block;
    const size_t row0 = (size_t) (active ? row : 0) * D;
    float acc[MAX_T];
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) acc[k] = 0.0f;
    for (int base = 0; base < D; base += TILEV) {
        uint4 wv[TQ];
        if (active) {
#pragma unroll
            for (int q = 0; q < TQ; ++q) wv[q] = ldw<Q8>(wmat, sq, row0 + (size_t) base + (size_t) (lane + 32 * q) * 8);
        }
        __syncthreads();                                   // the previous tile is consumed
        const float4* src4 = reinterpret_cast<const float4*>(m.xn);
        float4* tile4 = reinterpret_cast<float4*>(tile);
        for (int i = t; i < T * (TILEV / 4); i += THREADS) {
            const int k = i / (TILEV / 4), off = i - k * (TILEV / 4);
            tile4[i] = src4[((size_t) k * D + base) / 4 + off];
        }
        __syncthreads();
        if (!active) continue;
#pragma unroll
        for (int q = 0; q < TQ; ++q) {
            const int j = lane + 32 * q;
#pragma unroll
            for (int k = 0; k < MAX_T; ++k)
                if (k < T) acc[k] += dotw<Q8>(q8, wv[q], tile + k * TILEV + j * 8);
        }
    }
    if (!active) return;
    float s[MAX_T];
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) s[k] = k < T ? warp_sum(acc[k]) : 0.0f;
    // lane k writes token k (every lane holds every sum after the xor reduction)
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) {
        if (k >= T || lane != k) continue;
        if (inject_block) {
            m.a[k].inject_out[row] = s[k];
        } else {
            const float x = s[k] / (float) HC;
            m.a[k].lo[row] = x / (1.0f + __expf(-x));
        }
    }
}

constexpr int UPM_COLS = 16;                      // columns per block (x 4 streams = 64 rows, 8 per warp)
constexpr int UPM_BLOCKS = N / UPM_COLS;          // 160

// `gr_up_kernel` for T tokens: each row of w_up read once; the T dots reduced by xor so every lane holds every
// sum, and lane k runs token k's epilogue - the T epilogues in parallel instead of one after another.
template <int MAX_T = kFusedGrMaxT, bool EXACT_T = false, bool Q8 = false>
__global__ void __launch_bounds__(THREADS) gr_up_multi_kernel(GrMulti m) {
    __shared__ __align__(16) float lo[MAX_T][LR];
    __shared__ float g[MAX_T][HC][UPM_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = EXACT_T ? MAX_T : m.T;
    const int d0 = blockIdx.x * UPM_COLS;
    for (int i = t; i < T * LR; i += THREADS) lo[i / LR][i % LR] = m.a[i / LR].lo[i % LR];
    __syncthreads();
    for (int r = warp; r < HC * UPM_COLS; r += WARPS) {
        const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
        uint4 qa = make_uint4(0, 0, 0, 0), qb = make_uint4(0, 0, 0, 0);
        Bf16x8 wa{}, wb{};
        if constexpr (Q8) {
            qa = ldw<true>(m.a[0].w_up, m.a[0].s_up, (size_t) i * LR + (size_t) lane * 8);
            if (lane < LR / 8 - 32) qb = ldw<true>(m.a[0].w_up, m.a[0].s_up, (size_t) i * LR + (size_t) (32 + lane) * 8);
        } else {
            const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
            wa = unpack8(__ldg(w4 + lane));
            wb = unpack8(lane < LR / 8 - 32 ? __ldg(w4 + 32 + lane) : make_uint4(0, 0, 0, 0));
        }
        // the epilogue inputs of this lane's token, fetched while the dots run
        float rv = 0.0f, wn = 0.0f, rsc = 0.0f, bo = 0.0f, ip = 0.0f;
        bool apply = false;
        if (lane < T) {
            const FusedGrArgs& a = m.a[lane];
            rv = a.R[i];
            wn = a.w_norm[i];
            rsc = a.rs[c];
            apply = a.apply;
            if (apply) { bo = a.bo_prev[d0 + dd]; ip = a.inj_prev[c]; }
        }
        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < MAX_T; ++k) {
            if (!EXACT_T && k >= T) break;
            float acc;
            if constexpr (Q8) {
                acc = dotw<true>(true, qa, lo[k] + lane * 8);
                if (lane < LR / 8 - 32) acc += dotw<true>(true, qb, lo[k] + (32 + lane) * 8);
            } else {
                acc = dot8u_ptr(wa, lo[k] + lane * 8);
                if (lane < LR / 8 - 32) acc += dot8u_ptr(wb, lo[k] + (32 + lane) * 8);
            }
            acc = warp_sum(acc);
            if (lane == k) mine = acc;
        }
        if (lane < T) {
            if (apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                m.a[lane].R_out[i] = rv;
            }
            const float x = rv * wn * rsc;
            g[lane][c][dd] = x * sigmoidf_(mine);
        }
    }
    __syncthreads();
    for (int i = t; i < T * UPM_COLS; i += THREADS) {
        const int k = i / UPM_COLS, col = i - k * UPM_COLS;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[k][c][col];
        m.a[k].mixed[d0 + col] = s / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail(m, d0);   // S26 STRATA_QFUSE
}

// 149-cuda: the same up projection with one warp per row instead of eight rows per warp.  A block still covers
// all HC streams x a few columns, so the cross-stream sum stays in shared memory, and every row's dot, xor tree
// and epilogue are gr_up_multi_kernel's - bitwise the same outputs.  8 warps cover 2 columns x 4 streams (8
// rows), so the grid grows from UPM_BLOCKS (160) to N/2 (1280): the card's SMs get ~8x the warps, which is what
// this read is short of on a 12.0 card (160 blocks do not fill 192 SMs; measured 2.6 ms per round for 1.26 GB,
// about 0.5 TB/s).  Not used when the S26 q8_1 tail is on (its counter assumes UPM_COLS columns a block).
constexpr int UPW_COLS = 2;
constexpr int UPW_BLOCKS = N / UPW_COLS;

/// STRATA_GR_UP_WIDE: the wide up read.  ON BY DEFAULT on a 12.0 card (sm120_series.hpp; STRATA_SM120_PERF=0 or
/// STRATA_GR_UP_WIDE=0 turns it off, =1 forces it on any card).  Measured on the RTX PRO 5000 (IQ3_S, all experts
/// resident, 5 interleaved pairs of fresh engines): story 197.6 -> 201.3 tok/s (+1.9%), code 243.5 -> 245.1 (+0.7%),
/// the produced token ids identical in 6/6 runs; the isolated read (fused_gr_bench) is bitwise the old kernel's.
bool gr_up_wide_on() {
#if defined(__HIPCC__)
    // A HIP build never takes it: gfx1200 / gfx1201 report compute capability 12.0 too, and sm120_default() would turn the
    // CUDA-measured kernel on there (unmeasured on AMD).  The persistent HC read is the HIP card's own opt-in.
    return false;
#else
    static const int env = [] {
        const char* v = std::getenv("STRATA_GR_UP_WIDE");
        return v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env >= 0) return env != 0;
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        per_dev[dev] = strata::gr_up_wide_default(false, major, minor, strata::qwen_defaults_026()) ? 2 : 1;
        cudaGetLastError();   // drop what an attribute query on a CPU-only box leaves behind
    }
    return per_dev[dev] == 2;
#endif
}

template <int MAX_T = kFusedGrMaxT, bool EXACT_T = false>
__global__ void __launch_bounds__(THREADS) gr_up_wide_kernel(GrMulti m) {
    __shared__ __align__(16) float lo[MAX_T][LR];
    __shared__ float g[MAX_T][HC][UPW_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = EXACT_T ? MAX_T : m.T;
    const int d0 = blockIdx.x * UPW_COLS;
    for (int i = t; i < T * LR; i += THREADS) lo[i / LR][i % LR] = m.a[i / LR].lo[i % LR];
    __syncthreads();
    if (warp < HC * UPW_COLS) {
        const int c = warp / UPW_COLS, dd = warp - c * UPW_COLS, i = c * N + d0 + dd;
        const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
        const Bf16x8 wa = unpack8(__ldg(w4 + lane));
        const Bf16x8 wb = unpack8(lane < LR / 8 - 32 ? __ldg(w4 + 32 + lane) : make_uint4(0, 0, 0, 0));
        float rv = 0.0f, wn = 0.0f, rsc = 0.0f, bo = 0.0f, ip = 0.0f;
        bool apply = false;
        if (lane < T) {
            const FusedGrArgs& a = m.a[lane];
            rv = a.R[i];
            wn = a.w_norm[i];
            rsc = a.rs[c];
            apply = a.apply;
            if (apply) { bo = a.bo_prev[d0 + dd]; ip = a.inj_prev[c]; }
        }
        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < MAX_T; ++k) {
            if (!EXACT_T && k >= T) break;
            float acc = dot8u_ptr(wa, lo[k] + lane * 8);
            if (lane < LR / 8 - 32) acc += dot8u_ptr(wb, lo[k] + (32 + lane) * 8);
            acc = warp_sum(acc);
            if (lane == k) mine = acc;
        }
        if (lane < T) {
            if (apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                m.a[lane].R_out[i] = rv;
            }
            const float x = rv * wn * rsc;
            g[lane][c][dd] = x * sigmoidf_(mine);
        }
    }
    __syncthreads();
    for (int i = t; i < T * UPW_COLS; i += THREADS) {
        const int k = i / UPW_COLS, col = i - k * UPW_COLS;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[k][c][col];
        m.a[k].mixed[d0 + col] = s / (float) HC;
    }
}

// Turing (sm_75): gr_up_multi_kernel's rows, sums and epilogue with the latency taken out of the warp's chain.  A warp's
// 8 rows of w_up are all loaded before any dot (was: one row's load after the previous row's epilogue: ~9k of the
// warp's ~22k cycles were waits on memory, ncu on an RTX 2080 Ti); a token's 8 activations per lane are read from
// shared memory once for the 8 rows; and the 8 rows' xor reductions run interleaved (8 independent shuffles per stage
// instead of one chain of 5 per row).  A row's last 8 chunks (lanes 0-7 of gr_up_multi_kernel) are held 4 rows to a
// uint4 - lane 8 i + j holds chunk 32 + j of row i - and their dot is shuffled to lane j before it is added, so lane j
// still sums its two dots in gr_up_multi_kernel's order.  Every row's lane sums, xor tree and epilogue are
// gr_up_multi_kernel's: the same bits.  STRATA_GR_UP75=0 keeps gr_up_multi_kernel.
template <int MAX_T = kFusedGrMaxT, bool EXACT_T = false>
__global__ void __launch_bounds__(THREADS, 4) gr_up75_kernel(GrMulti m) {
    constexpr int RPW = HC * UPM_COLS / WARPS;    // 8 rows per warp: row r = warp + WARPS i -> stream i / 2
    static_assert(RPW == 8 && UPM_COLS == 2 * WARPS && HC == 4, "geometry");   // LR == 320 (8 tail chunks) or LR == 256 (0 tail chunks), checked in up75_on()
    __shared__ __align__(16) float lo[MAX_T][LR];
    __shared__ float g[MAX_T][HC][UPM_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = EXACT_T ? MAX_T : m.T;
    const int d0 = blockIdx.x * UPM_COLS;
    float mine[RPW];
#pragma unroll
    for (int i = 0; i < RPW; ++i) mine[i] = 0.0f;
#pragma unroll
    for (int bt = 0; bt < 2; ++bt) {               // two batches of 4 rows: 4 loads in flight, registers for 4 blocks
        uint4 wa[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = 4 * bt + i, c = r >> 1, dd = warp + WARPS * (r & 1), row = c * N + d0 + dd;
            wa[i] = __ldg(reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) row * LR) + lane);
        }
        uint4 wt = make_uint4(0, 0, 0, 0);
        if constexpr (LR == 320) {
            const int tj = lane & 7, ti = lane >> 3;       // tail: chunk 32 + tj of row 4 b + ti
            const int r = 4 * bt + ti, c = r >> 1, dd = warp + WARPS * (r & 1), row = c * N + d0 + dd;
            wt = __ldg(reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) row * LR) + 32 + tj);
        }
        if (bt == 0) {
            for (int i = t; i < T * LR; i += THREADS) lo[i / LR][i % LR] = m.a[i / LR].lo[i % LR];
            __syncthreads();
        }
#pragma unroll 1
        for (int k = 0; k < T; ++k) {
            const float4* la = reinterpret_cast<const float4*>(lo[k] + lane * 8);
            const float4 x0 = la[0], x1 = la[1];
            float tb = 0.0f;
            if constexpr (LR == 320) {
                const int tj = lane & 7;
                const float4* lb = reinterpret_cast<const float4*>(lo[k] + (32 + tj) * 8);
                tb = dot8u(unpack8(wt), lb[0], lb[1]);
            }
            float p[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float acc = dot8u(unpack8(wa[i]), x0, x1);
                if constexpr (LR == 320) {
                    const int tj = lane & 7;
                    const float b = __shfl_sync(0xffffffffu, tb, i * 8 + tj);
                    if (lane < 8) acc += b;
                }
                p[i] = acc;
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
                for (int i = 0; i < 4; ++i) p[i] += __shfl_xor_sync(0xffffffffu, p[i], o);
            }
            if (lane == k) {
#pragma unroll
                for (int i = 0; i < 4; ++i) mine[4 * bt + i] = p[i];
            }
        }
    }
    if (lane < T) {
        const FusedGrArgs& a = m.a[lane];
        const bool apply = a.apply;
        float rv[RPW], wn[RPW], bo[RPW];
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
            const int c = i >> 1, dd = warp + WARPS * (i & 1), row = c * N + d0 + dd;
            rv[i] = a.R[row];
            wn[i] = a.w_norm[row];
            bo[i] = apply ? a.bo_prev[d0 + dd] : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
            const int c = i >> 1, dd = warp + WARPS * (i & 1), row = c * N + d0 + dd;
            float x0 = rv[i];
            if (apply) {
                x0 = fmaf(bo[i], 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC), x0);
                a.R_out[row] = x0;
            }
            const float x = x0 * wn[i] * a.rs[c];
            g[lane][c][dd] = x * sigmoidf_(mine[i]);
        }
    }
    __syncthreads();
    for (int i = t; i < T * UPM_COLS; i += THREADS) {
        const int k = i / UPM_COLS, col = i - k * UPM_COLS;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[k][c][col];
        m.a[k].mixed[d0 + col] = s / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail(m, d0);   // S26 STRATA_QFUSE, as gr_up_multi_kernel
}


// 143-amdk (STRATA_QFUSE_HC): gr_up_multi_kernel with 32 columns a block (512 threads, 80 blocks, the same 8 rows a warp), so a block owns a whole
// q8_1 group of `mixed` and writes its image itself.  STRATA_QFUSE's version (16 columns a block) needs a counter, two fences and a last block
// to finish the group; this one needs none.  Every row's math is gr_up_multi_kernel's.  Needs q8_mixed set for every token.
constexpr int Q32_COLS = 32, Q32_THREADS = 512, Q32_WARPS = Q32_THREADS / 32, Q32_BLOCKS = N / Q32_COLS;
template <int MAX_T = kFusedGrMaxT, bool EXACT_T = false>
__global__ void __launch_bounds__(Q32_THREADS) gr_up_q32_kernel(GrMulti m) {
    __shared__ __align__(16) float lo[MAX_T][LR];
    __shared__ float g[MAX_T][HC][Q32_COLS];
    __shared__ float mixed_s[MAX_T][Q32_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = EXACT_T ? MAX_T : m.T;
    const int d0 = blockIdx.x * Q32_COLS;
    for (int i = t; i < T * LR; i += Q32_THREADS) lo[i / LR][i % LR] = m.a[i / LR].lo[i % LR];
    __syncthreads();
    for (int r = warp; r < HC * Q32_COLS; r += Q32_WARPS) {
        const int c = r / Q32_COLS, dd = r - c * Q32_COLS, i = c * N + d0 + dd;
        const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
        const Bf16x8 wa = unpack8(__ldg(w4 + lane));
        const Bf16x8 wb = unpack8(lane < LR / 8 - 32 ? __ldg(w4 + 32 + lane) : make_uint4(0, 0, 0, 0));
        // the epilogue inputs of this lane's token, fetched while the dots run
        float rv = 0.0f, wn = 0.0f, rsc = 0.0f, bo = 0.0f, ip = 0.0f;
        bool apply = false;
        if (lane < T) {
            const FusedGrArgs& a = m.a[lane];
            rv = a.R[i];
            wn = a.w_norm[i];
            rsc = a.rs[c];
            apply = a.apply;
            if (apply) { bo = a.bo_prev[d0 + dd]; ip = a.inj_prev[c]; }
        }
        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < MAX_T; ++k) {
            if (!EXACT_T && k >= T) break;
            float acc = dot8u_ptr(wa, lo[k] + lane * 8);
            if (lane < LR / 8 - 32) acc += dot8u_ptr(wb, lo[k] + (32 + lane) * 8);
            acc = warp_sum(acc);
            if (lane == k) mine = acc;
        }
        if (lane < T) {
            if (apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                m.a[lane].R_out[i] = rv;
            }
            const float x = rv * wn * rsc;
            g[lane][c][dd] = x * sigmoidf_(mine);
        }
    }
    __syncthreads();
    for (int i = t; i < T * Q32_COLS; i += Q32_THREADS) {
        const int k = i / Q32_COLS, col = i - k * Q32_COLS;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[k][c][col];
        const float v = s / (float) HC;
        m.a[k].mixed[d0 + col] = v;
        mixed_s[k][col] = v;
    }
    __syncthreads();
    // the block owns the whole q8_1 group (32 columns): quantize it here, no counter, no fence.  One warp a token, the
    // quantizer of gr_q8_tail (native_quantize_q8_1's: XOR-tree max and sum, d = amax / 127, roundf(x / d)).
    if (warp < T) {
        const float xi = mixed_s[warp][lane];
        float amax = fabsf(xi), sum = xi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float d = q8_1_finite(q81_div(amax, 127.0f));
        const int8_t q = q8_1_quant(xi, d, amax);
        GrQ81* y = reinterpret_cast<GrQ81*>(m.a[warp].q8_mixed) + d0 / 32;
        y->qs[lane] = q;
        if (lane == 0) y->ds = q8_1_ds(d, sum);
    }
}



// ================================ hc read v3 (opt-in: STRATA_GR_V3=1) - two kernels, stream-split ================
// The norm kernel runs on only T blocks (~16 us of pure latency per call) and `down` on 41 blocks (~280 GB/s).
// v3: `down` is split over (row group, stream[, column half]) = 164 or 328 blocks; each block stages its slice of
// R' * w_norm for the T tokens, reduces that slice's sum of squares itself, and writes UNSCALED partial dots.  The
// rms scale is per stream, so  w_down . xn = sum_c rs[c] * (w_down[:, c] . (R'[c] * w_norm[c]))  - `up` applies it
// in its prologue (lo, inject, rs).  Same maths, ANOTHER SUMMATION ORDER: not bitwise the default kernels, hence
// opt-in.  Dynamic shared memory is T * (N / S) floats: S (1 or 2 column halves) is the smallest that fits the
// card's opt-in limit at kFusedGrMaxT tokens (Ampere 99 KB: S = 1; Turing / HIP 64 KB: S = 2); a card where
// neither fits keeps the default kernels.
constexpr int PR = LR + HC;                        // partial rows per (token, stream): 320 down + 4 inject

// BW-DENSE (STRATA_GR_V3_PF): the v3 kernels issue their weight loads FIRST, into registers, so the DRAM fetch overlaps the
// prologue (gr_down: staging R / bo / w_norm into shared memory; gr_up: the partial sums -> lo) instead of starting behind it.
// The same loads, the same values, the same arithmetic in the same order: bitwise the kernels without it (gr_v3_screen).
// ld.global.nc as a volatile asm so the compiler cannot sink the load back to its first use, behind the barrier.
__device__ __forceinline__ uint4 ldg_v4(const uint4* p) {
#if defined(__HIPCC__)
    return *p;   // (PTX does not exist on HIP; the plain load)
#else
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
#endif
}
constexpr int TQ3 = N / 8 / 32;                    // uint4 weight chunks per lane in one stream's slice (10)

// PF (BW-DENSE, bitwise the PF = 0 kernel): bit 0 issues the staging's loads (R, bo, w_norm of every token) before using any
// of them; bit 1 loads the warp's weight row into registers first. R2V == 1, S == 1 only.
// RB (DF2-MORE, STRATA_GR_V3_PF bit 7 (windows of 5+ rows, 2 rows a warp) / bit 8 (4 rows, any window), R2V > 1 only, bitwise the RB = false kernel): the dot phase loops over the lane's chunks first, then the tokens, then
// the warp's R2V rows, so a token's 8 activations are read from shared memory once for all R2V rows (it was once per row).  Each (row, token) accumulator
// adds the same chunk dots in the same ascending order, then the same warp reduction.
template <int S, int MAX_T = kFusedGrMaxT, bool EXACT_T = false, int R2V = 1, int PF = 0, bool RB = false>
__global__ void __launch_bounds__(THREADS) gr_down_v3_kernel(GrMulti m, float* __restrict__ part, float* __restrict__ ssg) {
    extern __shared__ __align__(16) float xs[];    // [T][N / S]
    constexpr int R2 = R2V;                        // down rows per warp (R2V > 1: fewer blocks, each stages its stream slice once for R2V x the rows; the same dots)
    __shared__ float red[WARPS][MAX_T];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = EXACT_T ? MAX_T : m.T;
    // S = 2: each stream's 2560 columns in two halves (blockIdx.y = stream * S + half): twice the blocks
    constexpr int SL = N / S, TQS = SL / 8 / 32;
    const int rg = blockIdx.x, c = blockIdx.y / S, h = blockIdx.y - (blockIdx.y / S) * S;
    constexpr int NDB = LR / (WARPS * R2);          // down row blocks per stream; block NDB = the inject rows
    const bool inject_block = rg == NDB;
    // warp w owns rows row0 + w * R2 + r (r < R2); the inject block: warps 0-3, one row each
    const int row0 = inject_block ? warp : (rg * WARPS + warp) * R2;
    const int nrows = inject_block ? ((m.a[0].w_inject != nullptr && warp < HC) ? 1 : 0) : R2;
    const bool active = nrows > 0;
    const uint16_t* wbase = inject_block ? m.a[0].w_inject : m.a[0].w_down;
    uint4 wq[(PF & 2) ? TQS : 1];   // PF bit 1: this warp's row of weights, loaded before the staging below
    if constexpr (PF != 0) static_assert(R2V == 1 && S == 1, "the prefetch variants are for the one-row-a-warp kernels");
    if constexpr ((PF & 2) != 0) {
        if (active) {
            const uint4* w4 = reinterpret_cast<const uint4*>(wbase + (size_t) row0 * D + (size_t) c * N + (size_t) h * SL);
#pragma unroll
            for (int q = 0; q < TQS; ++q) wq[q] = ldg_v4(w4 + lane + 32 * q);
        }
    }
    float ssp[MAX_T];
    if constexpr ((PF & 1) != 0) {
        // the same per-thread sums in the same order (items i = t, t + THREADS, ... ascending, tokens in order), with the
        // loads of a group of tokens in flight together instead of one dependent L2 round trip per item
        constexpr int NI = (SL / 4 + THREADS - 1) / THREADS;
        constexpr int TG = MAX_T < 4 ? MAX_T : 4;
        float4 gv[NI];
#pragma unroll
        for (int ii = 0; ii < NI; ++ii) {
            const int i = t + ii * THREADS;
            gv[ii] = i < SL / 4 ? reinterpret_cast<const float4*>(m.a[0].w_norm + (size_t) c * N + (size_t) h * SL)[i] : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int k0 = 0; k0 < MAX_T; k0 += TG) {
            float4 rv[TG][NI], bv[TG][NI];
#pragma unroll
            for (int kk = 0; kk < TG; ++kk) {
                const int k = k0 + kk;
                if (k >= MAX_T || (!EXACT_T && k >= T)) continue;
                const FusedGrArgs& a = m.a[k];
                const float4* R4 = reinterpret_cast<const float4*>(a.R + (size_t) c * N + (size_t) h * SL);
                const float4* B4 = reinterpret_cast<const float4*>(a.bo_prev + (size_t) h * SL);
#pragma unroll
                for (int ii = 0; ii < NI; ++ii) {
                    const int i = t + ii * THREADS;
                    rv[kk][ii] = i < SL / 4 ? R4[i] : make_float4(0.f, 0.f, 0.f, 0.f);
                    bv[kk][ii] = (a.apply && i < SL / 4) ? B4[i] : make_float4(0.f, 0.f, 0.f, 0.f);
                }
            }
#pragma unroll
            for (int kk = 0; kk < TG; ++kk) {
                const int k = k0 + kk;
                if (k >= MAX_T) continue;
                ssp[k] = 0.0f;
                if (!EXACT_T && k >= T) continue;
                const FusedGrArgs& a = m.a[k];
                const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
                float4* X4 = reinterpret_cast<float4*>(xs + (size_t) k * SL);
#pragma unroll
                for (int ii = 0; ii < NI; ++ii) {
                    const int i = t + ii * THREADS;
                    if (i < SL / 4) {
                        float4 r = rv[kk][ii];
                        if (a.apply) {
                            const float4 b = bv[kk][ii];
                            r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
                            r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
                        }
                        const float4 g = gv[ii];
                        ssp[k] += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
                        X4[i] = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
                    }
                }
            }
        }
    } else {
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) {
        ssp[k] = 0.0f;
        if (!EXACT_T && k >= T) continue;
        const FusedGrArgs& a = m.a[k];
        const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
        const float4* R4 = reinterpret_cast<const float4*>(a.R + (size_t) c * N + (size_t) h * SL);
        const float4* G4 = reinterpret_cast<const float4*>(a.w_norm + (size_t) c * N + (size_t) h * SL);
        const float4* B4 = reinterpret_cast<const float4*>(a.bo_prev + (size_t) h * SL);
        float4* X4 = reinterpret_cast<float4*>(xs + (size_t) k * SL);
        for (int i = t; i < SL / 4; i += THREADS) {
            float4 r = R4[i];
            if (a.apply) {
                const float4 b = B4[i];
                r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
                r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
            }
            const float4 g = G4[i];
            ssp[k] += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
            X4[i] = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
        }
    }
    }
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) {
        if (!EXACT_T && k >= T) break;
        const float v = warp_sum(ssp[k]);
        if (lane == 0) red[warp][k] = v;
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float sum = 0.0f;
        for (int w = 0; w < WARPS; ++w) sum += red[w][t];
        ssg[(t * HC + c) * S + h] = sum;
    }
    if (!active) return;
    if constexpr (RB && R2V > 1) {
        static_assert(S == 1 && EXACT_T && PF == 0, "the register-blocked down dots are for the exact-T, one-half, plain-staging kernels");
        float accr[R2][MAX_T];
#pragma unroll
        for (int r = 0; r < R2; ++r)
#pragma unroll
            for (int k = 0; k < MAX_T; ++k) accr[r][k] = 0.0f;
        const uint4* w4r[R2];
#pragma unroll
        for (int r = 0; r < R2; ++r)
            w4r[r] = reinterpret_cast<const uint4*>(wbase + (size_t) (row0 + (r < nrows ? r : 0)) * D + (size_t) c * N + (size_t) h * SL);
        uint4 wch[R2][TQS];
#pragma unroll
        for (int q = 0; q < TQS; ++q)
#pragma unroll
            for (int r = 0; r < R2; ++r) wch[r][q] = __ldg(w4r[r] + lane + 32 * q);
#pragma unroll
        for (int q = 0; q < TQS; ++q) {
            const int j = lane + 32 * q;
            Bf16x8 wv[R2];
#pragma unroll
            for (int r = 0; r < R2; ++r) wv[r] = unpack8(wch[r][q]);
#pragma unroll
            for (int k = 0; k < MAX_T; ++k) {
                const float4* x4 = reinterpret_cast<const float4*>(xs + (size_t) k * SL + j * 8);
                const float4 x0 = x4[0], x1 = x4[1];
#pragma unroll
                for (int r = 0; r < R2; ++r) accr[r][k] += dot8u(wv[r], x0, x1);
            }
        }
#pragma unroll
        for (int r = 0; r < R2; ++r) {
            if (r >= nrows) break;
            const int prow = inject_block ? LR + warp : row0 + r;
            if constexpr (MAX_T >= 5 && MAX_T <= 8) {
                float accs[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int k = 0; k < MAX_T; ++k) accs[k] = accr[r][k];
                const float d8 = warp_sum8(accs, lane);
                const int k = (lane >> 2) & 7;
                if ((lane & 3) == 0 && k < MAX_T) part[(((size_t) k * HC + c) * S + h) * PR + prow] = d8;
            } else {
#pragma unroll
                for (int k = 0; k < MAX_T; ++k) {
                    const float v = warp_sum(accr[r][k]);
                    if (lane == 0) part[(((size_t) k * HC + c) * S + h) * PR + prow] = v;
                }
            }
        }
        return;
    }
#pragma unroll
    for (int r = 0; r < R2; ++r) {
        if (r >= nrows) break;
        const uint4* w4 = reinterpret_cast<const uint4*>(wbase + (size_t) (row0 + r) * D + (size_t) c * N + (size_t) h * SL);
        float acc[MAX_T];
#pragma unroll
        for (int k = 0; k < MAX_T; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int q = 0; q < TQS; ++q) {
            const int j = lane + 32 * q;
            Bf16x8 wvq;
            if constexpr ((PF & 2) != 0) wvq = unpack8(wq[q]);
            else wvq = unpack8(__ldg(w4 + j));
#pragma unroll
            for (int k = 0; k < MAX_T; ++k)
                if (EXACT_T || k < T) acc[k] += dot8u_ptr(wvq, xs + (size_t) k * SL + j * 8);
        }
        const int prow = inject_block ? LR + warp : row0 + r;
        if constexpr (EXACT_T && MAX_T >= 5 && MAX_T <= 8) {   // warp_sum8: token k's total sits in lanes 4k..4k+3
            float accs[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int k = 0; k < MAX_T; ++k) accs[k] = acc[k];
            const float d8 = warp_sum8(accs, lane);
            const int k = (lane >> 2) & 7;
            if ((lane & 3) == 0 && k < MAX_T) part[(((size_t) k * HC + c) * S + h) * PR + prow] = d8;
        } else {
#pragma unroll
        for (int k = 0; k < MAX_T; ++k) {
            if (!EXACT_T && k >= T) break;
            const float v = warp_sum(acc[k]);
            if (lane == 0) part[(((size_t) k * HC + c) * S + h) * PR + prow] = v;
        }
        }
    }
}

// PF (BW-DENSE, bitwise the PF = 0 kernel): bit 0 issues the loads of the partial sums and of every row's R / w_norm / bo / inj before
// their first use (the in-place store of R in the row loop otherwise ends each row's loads at a full latency); bit 1 loads the
// warp's w_up rows first. S == 1, EXACT_T only.
// PF (BW-DENSE, bitwise the PF = 0 kernel): bit 0 issues the loads of the partial sums and of every row's R / w_norm / bo / inj before
// their first use (the in-place store of R in the row loop otherwise ends each row's loads at a full latency); bit 1 loads the
// warp's w_up rows first. S == 1, EXACT_T only.
template <int S, int MAX_T = kFusedGrMaxT, bool EXACT_T = false, int PF = 0>
__global__ void __launch_bounds__(THREADS) gr_up_v3_kernel(GrMulti m, const float* __restrict__ part,
                                                           const float* __restrict__ ssg) {
    __shared__ __align__(16) float lo[MAX_T][LR];
    __shared__ float rsS[MAX_T][HC];
    __shared__ float g[MAX_T][HC][UPM_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = EXACT_T ? MAX_T : m.T;
    const int d0 = blockIdx.x * UPM_COLS;
    constexpr int RPW = HC * UPM_COLS / WARPS;     // 8 rows per warp
    uint4 pwa[(PF & 2) ? RPW : 1], pwb[(PF & 2) ? RPW : 1];   // PF bit 1: the warp's 8 rows of w_up, loaded before the prologue
    if constexpr (PF != 0) static_assert(S == 1 && EXACT_T, "the prefetch variants are for the exact-T, one-half kernels");
    if constexpr ((PF & 2) != 0) {
#pragma unroll
        for (int q = 0; q < RPW; ++q) {
            const int r = warp + q * WARPS;
            const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
            const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
            pwa[q] = ldg_v4(w4 + lane);
            pwb[q] = lane < LR / 8 - 32 ? ldg_v4(w4 + 32 + lane) : make_uint4(0, 0, 0, 0);
        }
    }
    constexpr int NIT = (MAX_T * LR + THREADS - 1) / THREADS;
    float ppv[(PF & 1) ? NIT : 1][HC];                        // PF bit 0: the partial sums lo is built from
    float prv[(PF & 1) ? RPW : 1], pwn[(PF & 1) ? RPW : 1], pbo[(PF & 1) ? RPW : 1], pip[(PF & 1) ? RPW : 1];
    if constexpr ((PF & 1) != 0) {
#pragma unroll
        for (int it = 0; it < NIT; ++it) {
            const int i = t + it * THREADS;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                ppv[it][c] = 0.0f;
                if (i < MAX_T * LR) {
                    const int k = i / LR, r = i - k * LR;
                    ppv[it][c] = part[(((size_t) k * HC + c) * S + 0) * PR + r];
                }
            }
        }
        if (lane < T) {
            const FusedGrArgs& a = m.a[lane];
#pragma unroll
            for (int q = 0; q < RPW; ++q) {
                const int r = warp + q * WARPS;
                const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
                prv[q] = a.R[i];
                pwn[q] = a.w_norm[i];
                pbo[q] = 0.0f;
                pip[q] = 0.0f;
                if (a.apply) { pbo[q] = a.bo_prev[d0 + dd]; pip[q] = a.inj_prev[c]; }
            }
        }
    }
    if (t < T * HC) {
        const int k = t / HC, c = t - k * HC;
        float ss = 0.0f;
#pragma unroll
        for (int h = 0; h < S; ++h) ss += ssg[t * S + h];
        const float r = rsqrtf(ss / (float) N + m.a[k].eps);
        rsS[k][c] = r;
        if (blockIdx.x == 0) m.a[k].rs[c] = r;
    }
    __syncthreads();
    if constexpr ((PF & 1) != 0) {
#pragma unroll
        for (int it = 0; it < NIT; ++it) {
            const int i = t + it * THREADS;
            if (i < MAX_T * LR) {
                const int k = i / LR, r = i - k * LR;
                float sum = 0.0f;
#pragma unroll
                for (int c = 0; c < HC; ++c) {
                    float p = 0.0f;
                    p += ppv[it][c];
                    sum = fmaf(rsS[k][c], p, sum);
                }
                const float x = sum / (float) HC;
                lo[k][r] = x / (1.0f + __expf(-x));
            }
        }
    } else
    for (int i = t; i < T * LR; i += THREADS) {
        const int k = i / LR, r = i - k * LR;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int h = 0; h < S; ++h) p += part[(((size_t) k * HC + c) * S + h) * PR + r];
            sum = fmaf(rsS[k][c], p, sum);
        }
        const float x = sum / (float) HC;
        lo[k][r] = x / (1.0f + __expf(-x));
    }
    if (blockIdx.x == 0 && t < T * HC) {
        const int k = t / HC, cc = t - k * HC;
        if (m.a[k].w_inject != nullptr) {
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                float p = 0.0f;
#pragma unroll
                for (int h = 0; h < S; ++h) p += part[(((size_t) k * HC + c) * S + h) * PR + LR + cc];
                sum = fmaf(rsS[k][c], p, sum);
            }
            m.a[k].inject_out[cc] = sum;
        }
    }
    __syncthreads();
#pragma unroll
    for (int q = 0; q < RPW; ++q) {
        const int r = warp + q * WARPS;
        const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
        Bf16x8 wa, wb;
        if constexpr ((PF & 2) != 0) {
            wa = unpack8(pwa[q]);
            wb = unpack8(pwb[q]);
        } else {
            const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
            wa = unpack8(__ldg(w4 + lane));
            wb = unpack8(lane < LR / 8 - 32 ? __ldg(w4 + 32 + lane) : make_uint4(0, 0, 0, 0));
        }
        float rv = 0.0f, wn = 0.0f, bo = 0.0f, ip = 0.0f;
        bool apply = false;
        if (lane < T) {
            const FusedGrArgs& a = m.a[lane];
            apply = a.apply;
            if constexpr ((PF & 1) != 0) { rv = prv[q]; wn = pwn[q]; bo = pbo[q]; ip = pip[q]; }
            else {
                rv = a.R[i];
                wn = a.w_norm[i];
                if (apply) { bo = a.bo_prev[d0 + dd]; ip = a.inj_prev[c]; }
            }
        }
        float mine = 0.0f;
        if constexpr (EXACT_T && MAX_T >= 5 && MAX_T <= 8) {   // the tokens' warp sums together (warp_sum8, missing tokens 0): the same bits
            float accs[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int k = 0; k < MAX_T; ++k) {
                float acc = dot8u_ptr(wa, lo[k] + lane * 8);
                if (lane < LR / 8 - 32) acc += dot8u_ptr(wb, lo[k] + (32 + lane) * 8);
                accs[k] = acc;
            }
            const float d8 = warp_sum8(accs, lane);
            mine = __shfl_sync(0xffffffffu, d8, (lane & 7) << 2);
        } else {
#pragma unroll
        for (int k = 0; k < MAX_T; ++k) {
            if (!EXACT_T && k >= T) break;
            float acc = dot8u_ptr(wa, lo[k] + lane * 8);
            if (lane < LR / 8 - 32) acc += dot8u_ptr(wb, lo[k] + (32 + lane) * 8);
            acc = warp_sum(acc);
            if (lane == k) mine = acc;
        }
        }
        if (lane < T) {
            if (apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                m.a[lane].R_out[i] = rv;
            }
            const float x = rv * wn * rsS[lane][c];
            g[lane][c][dd] = x * sigmoidf_(mine);
        }
    }
    __syncthreads();
    for (int i = t; i < T * UPM_COLS; i += THREADS) {
        const int k = i / UPM_COLS, col = i - k * UPM_COLS;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) sum += g[k][c][col];
        m.a[k].mixed[d0 + col] = sum / (float) HC;
    }
}
// ================================ #315: split / staged - the same arithmetic, split differently ==================
// The multi read's variants beside the plain read (0.1.31's default; not main's opt-in STRATA_GR_V3 read, which sums
// in another order).  Every variant computes each output with exactly the plain read's operations in its order (so
// bitwise the plain read and the single-token read); only who does what, and when, changes.  `fused_gr_check`
// compares them on the card before a verify window uses them (STRATA_HC_SPLIT below).
//  - the norm (split and staged): one block per token AND stream instead of one per token.  Each thread visits
//    exactly the elements, in the order, it visited for that stream in the plain read, so every sum of squares and rs
//    is the same; it stores R' * w_norm and scales it in place, with the plain read's two roundings.
//    Before this scratch reuse, the split norm measured 0.23 ms per 4-token round (96 launches) on an RTX 4080
//    SUPER, compared with 0.58 ms for the plain read's norm.
//  - the down projection, split: the plain read's kernel.
//  - the down projection, staged: the plain read's 8 rows per block and lane order, but the activations arrive by
//    cp.async in half-stream tiles, two in flight, so no thread waits on a chain of loads, and they sit in shared
//    memory as two planes (floats 0-3 and 4-7 of every 8), so a warp's reads hit no bank twice.  The next tile's
//    weights are loaded while the current one is used.  A tile is 160 = 5 x 32 chunks of 8, so a lane still
//    accumulates its chunks lane + 32 q in ascending order, as in the plain read with either tile.  Before sm_80
//    (and on HIP) the staging is a plain copy: the same bits, only not asynchronous.
constexpr int kHcPlain = 1, kHcSplit = 2, kHcStaged = 3;
constexpr int H_TILE = N / 2;                         // staged tile: half a stream = 160 chunks of 8, 5 per lane (1280 for Flash-Next)
constexpr int HQ = H_TILE / 8 / 32;
constexpr int N_HTILES = D / H_TILE;                  // 8
static_assert(N % H_TILE == 0 && N % 512 == 0, "a staged tile never straddles two streams");
static_assert(H_TILE % 256 == 0, "a staged tile holds whole rounds of 32 chunks: the plain read's lane order");

__global__ void __launch_bounds__(THREADS) gr_norm_split_kernel(GrMulti m) {
    __shared__ float part[WARPS];
    __shared__ float s_rs;
    const FusedGrArgs& a = m.a[blockIdx.x];
    const int c = blockIdx.y;
    float* xn = m.xn + (size_t) blockIdx.x * D;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
    float ss = 0.0f;
    for (int i = t * 4; i < D; i += THREADS * 4) {
        if (i / N != c) continue;                       // another stream's element: another block's
        const int d = i - c * N;
        float4 r = *reinterpret_cast<const float4*>(a.R + i);
        if (a.apply) {
            const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + d);
            r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
            r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
        }
        const float sq = r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
        ss += sq;
        // Retain the unscaled product in the existing scratch instead of reloading R
        // and recomputing the pending write after the reduction.
        const float4 g = *reinterpret_cast<const float4*>(a.w_norm + i);
        *reinterpret_cast<float4*>(xn + i) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
    }
    const float v = warp_sum(ss);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    if (t == 0) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += part[w];
        s_rs = rsqrtf(s / (float) N + a.eps);
        a.rs[c] = s_rs;
    }
    __syncthreads();
    const float rs = s_rs;
    for (int d = t; d < N; d += THREADS) xn[c * N + d] *= rs;
}

// 143-amdk: gr_norm_split_kernel with the loads of a thread's (at most three) float4 issued together and the scaled
// product written once from registers.  The same elements go through the same operations in the same order (the
// thread's own sum of squares ascends in k; the warp sum, part[] sum and rsqrt are the kernel's), so rs and xn are
// bitwise the same; what goes is the loop's one-iteration-at-a-time loads and the second pass that read xn back from
// global memory (a write, a barrier, a read: two memory latencies).
__global__ void __launch_bounds__(THREADS) gr_norm_split_fast_kernel(GrMulti m) {
    __shared__ float part[WARPS];
    __shared__ float s_rs;
    const FusedGrArgs& a = m.a[blockIdx.x];
    const int c = blockIdx.y;
    float* xn = m.xn + (size_t) blockIdx.x * D;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
    // the thread's float4 of stream c: i = 4 t + 1024 k in [c N, (c + 1) N), ascending k; N / 1024 = 2.5 -> at most 3
    constexpr int KS = 3;
    int k0 = (c * N - 4 * t + THREADS * 4 - 1) / (THREADS * 4);
    if (k0 < 0) k0 = 0;
    float4 r[KS], g[KS];
    bool ok[KS];
#pragma unroll
    for (int j = 0; j < KS; ++j) {
        const int i = t * 4 + (k0 + j) * THREADS * 4;
        ok[j] = i < (c + 1) * N;
        if (ok[j]) {
            r[j] = *reinterpret_cast<const float4*>(a.R + i);
            g[j] = *reinterpret_cast<const float4*>(a.w_norm + i);
            if (a.apply) {
                const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + (i - c * N));
                r[j].x = fmaf(b.x, gw, r[j].x); r[j].y = fmaf(b.y, gw, r[j].y);
                r[j].z = fmaf(b.z, gw, r[j].z); r[j].w = fmaf(b.w, gw, r[j].w);
            }
        }
    }
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < KS; ++j) {
        if (ok[j]) {
            const float sq = r[j].x * r[j].x + r[j].y * r[j].y + r[j].z * r[j].z + r[j].w * r[j].w;
            ss += sq;
            r[j] = make_float4(r[j].x * g[j].x, r[j].y * g[j].y, r[j].z * g[j].z, r[j].w * g[j].w);
        }
    }
    const float v = warp_sum(ss);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    if (t == 0) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += part[w];
        s_rs = rsqrtf(s / (float) N + a.eps);
        a.rs[c] = s_rs;
    }
    __syncthreads();
    const float rs = s_rs;
#pragma unroll
    for (int j = 0; j < KS; ++j)
        if (ok[j])
            *reinterpret_cast<float4*>(xn + t * 4 + (k0 + j) * THREADS * 4) =
                make_float4(r[j].x * rs, r[j].y * rs, r[j].z * rs, r[j].w * rs);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__HIPCC__)
#define STRATA_GR_CP_ASYNC 1
#endif
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
#if defined(STRATA_GR_CP_ASYNC)
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa), "l"(gmem) : "memory");
#else
    *reinterpret_cast<float4*>(smem) = *reinterpret_cast<const float4*>(gmem);
#endif
}
__device__ __forceinline__ void cp_async_commit() {
#if defined(STRATA_GR_CP_ASYNC)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void cp_async_wait1() {
#if defined(STRATA_GR_CP_ASYNC)
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void cp_async_wait0() {
#if defined(STRATA_GR_CP_ASYNC)
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

// `dot8` with its 8 activations as two float4: the same eight fmaf in the same order
__device__ __forceinline__ float dot8v(const uint4 w, const float4 x0, const float4 x1) {
    float acc = 0.0f;
    acc = fmaf(__uint_as_float(w.x << 16), x0.x, acc);
    acc = fmaf(__uint_as_float(w.x & 0xffff0000u), x0.y, acc);
    acc = fmaf(__uint_as_float(w.y << 16), x0.z, acc);
    acc = fmaf(__uint_as_float(w.y & 0xffff0000u), x0.w, acc);
    acc = fmaf(__uint_as_float(w.z << 16), x1.x, acc);
    acc = fmaf(__uint_as_float(w.z & 0xffff0000u), x1.y, acc);
    acc = fmaf(__uint_as_float(w.w << 16), x1.z, acc);
    acc = fmaf(__uint_as_float(w.w & 0xffff0000u), x1.w, acc);
    return acc;
}

// Stage tile `h` of every token into `buf`: [T][2 planes][160 chunks] float4, plane 0 = floats 0-3 of a chunk.
__device__ __forceinline__ void stage_htile(const GrMulti& m, int T, int h, float4* buf, int t, int k0 = 0) {
    for (int i = t; i < T * (H_TILE / 4); i += THREADS) {
        const int k = i / (H_TILE / 4), s4 = i - k * (H_TILE / 4);   // s4: float4 of the tile, chunk s4/2, half s4&1
        const float* src = m.xn + (size_t) (k0 + k) * D + (size_t) h * H_TILE + (size_t) s4 * 4;
        cp_async16(buf + (size_t) k * (H_TILE / 4) + (s4 & 1) * (H_TILE / 8) + (s4 >> 1), src);
    }
}

template <int MAX_T = kFusedGrMaxT, bool EXACT_T = false>
__global__ void __launch_bounds__(THREADS) gr_down_staged_kernel(GrMulti m) {
    extern __shared__ __align__(16) float4 hbuf[];      // 2 buffers x [T][2][160] float4
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = EXACT_T ? MAX_T : m.T;
    // sm_75: a launch of EXACT_T groups of MAX_T tokens, one per blockIdx.y (gridDim.y 1: the whole launch); every
    // (row, token) is summed by one warp exactly as before - only more blocks share the card (#down-tg)
    const int k0 = EXACT_T ? (int) blockIdx.y * MAX_T : 0;
    const bool inject_block = blockIdx.x == DOWN_BLOCKS;
    const int row = inject_block ? warp : blockIdx.x * WARPS + warp;
    const bool active = !(inject_block && (m.a[0].w_inject == nullptr || warp >= HC));
    const uint16_t* wrow = (inject_block ? m.a[0].w_inject : m.a[0].w_down) + (size_t) (active ? row : 0) * D;
    const uint4* w4 = reinterpret_cast<const uint4*>(wrow);
    const size_t buf_f4 = (size_t) T * (H_TILE / 4);    // float4 per buffer (the second one follows the first)
    float acc[MAX_T];
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) acc[k] = 0.0f;
    uint4 wv[HQ], wnext[HQ];
    if (active) {
#pragma unroll
        for (int q = 0; q < HQ; ++q) wv[q] = __ldg(w4 + lane + 32 * q);
    }
    stage_htile(m, T, 0, hbuf, t, k0);
    cp_async_commit();
    stage_htile(m, T, 1, hbuf + buf_f4, t, k0);
    cp_async_commit();
#pragma unroll 1
    for (int h = 0; h < N_HTILES; ++h) {
        if (active && h + 1 < N_HTILES) {
#pragma unroll
            for (int q = 0; q < HQ; ++q) wnext[q] = __ldg(w4 + (h + 1) * (H_TILE / 8) + lane + 32 * q);
        }
        if (h + 1 < N_HTILES) cp_async_wait1();         // tile h has landed (h + 1 may still be on its way)
        else cp_async_wait0();
        __syncthreads();
        const float4* cur = hbuf + (h & 1) * buf_f4;
        if (active) {
#pragma unroll
            for (int q = 0; q < HQ; ++q) {
                const int j = lane + 32 * q;
                const Bf16x8 wvq = unpack8(wv[q]);
#pragma unroll
                for (int k = 0; k < MAX_T; ++k) {
                    if (EXACT_T || k < T) {
                        const float4* pk = cur + (size_t) k * (H_TILE / 4);
                        acc[k] += dot8u(wvq, pk[j], pk[H_TILE / 8 + j]);
                    }
                }
            }
        }
        __syncthreads();                                // every warp is done with buffer h & 1
        if (h + 2 < N_HTILES) stage_htile(m, T, h + 2, hbuf + (h & 1) * buf_f4, t, k0);
        cp_async_commit();                              // an empty group at the end keeps the wait counts simple
        if (h + 1 < N_HTILES) {
#pragma unroll
            for (int q = 0; q < HQ; ++q) wv[q] = wnext[q];
        }
    }
    if (!active) return;
    float s[MAX_T];
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) s[k] = (EXACT_T || k < T) ? warp_sum(acc[k]) : 0.0f;
    // lane k writes token k (every lane holds every sum after the xor reduction)
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) {
        if ((!EXACT_T && k >= T) || lane != k) continue;
        if (inject_block) {
            m.a[k0 + k].inject_out[row] = s[k];
        } else {
            const float x = s[k] / (float) HC;
            m.a[k0 + k].lo[row] = x / (1.0f + __expf(-x));
        }
    }
}

#if !defined(__HIPCC__)
// GB10 (sm_121) 1-warp-per-block streaming-weight down projection (0 shared memory, 0 __syncthreads):
// Each of the LR + HC blocks owns 1 output row, streaming w_down/w_inject with ld.global.cs.v4.u32 so the 6.6 MB
// weights do not evict xn (40-240 KB, read via __ldg) from L1/L2.  Visits the exact same 8-element chunks in the
// exact same ascending order as gr_down_staged_kernel -> bitwise identical.  Controlled by STRATA_GB10_GR_DOWN_W1
// (default on for sm_121 unless STRATA_GB10_GR_DOWN_W1=0, STRATA_SM121_PERF=0, or STRATA_DEFAULTS=026).
__device__ __forceinline__ uint4 gr_ld_cs_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

template <int MAX_T, int UNR = 2>
__global__ void __launch_bounds__(32) gr_down_w1_cs_kernel(GrMulti m) {
    constexpr int N_CHUNKS = D / 256;
    const int lane = threadIdx.x;
    const bool inject_block = (int) blockIdx.x >= LR;
    const int row = inject_block ? ((int) blockIdx.x - LR) : (int) blockIdx.x;
    if (inject_block && (m.a[0].w_inject == nullptr || row >= HC)) return;
    const uint16_t* wrow = (inject_block ? m.a[0].w_inject : m.a[0].w_down) + (size_t) row * D;
    const uint4* w4 = reinterpret_cast<const uint4*>(wrow);
    float acc[MAX_T];
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) acc[k] = 0.0f;
#pragma unroll UNR
    for (int j = 0; j < N_CHUNKS; ++j) {
        const int idx = j * 32 + lane;
        const Bf16x8 wvq = unpack8(gr_ld_cs_u4(w4 + idx));
#pragma unroll
        for (int k = 0; k < MAX_T; ++k) {
            const float* pk = m.xn + (size_t) k * D + (size_t) idx * 8;
            const float4 x0 = __ldg(reinterpret_cast<const float4*>(pk));
            const float4 x1 = __ldg(reinterpret_cast<const float4*>(pk + 4));
            acc[k] += dot8u(wvq, x0, x1);
        }
    }
    float s[MAX_T];
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) s[k] = warp_sum(acc[k]);
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) {
        if (lane != k) continue;
        if (inject_block) {
            m.a[k].inject_out[row] = s[k];
        } else {
            const float x = s[k] / (float) HC;
            m.a[k].lo[row] = x / (1.0f + __expf(-x));
        }
    }
}

bool gb10_gr_down_w1_on() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_GB10_GR_DOWN_W1");
        if (v == nullptr || v[0] == '\0') return -1;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    if (env == 0) return false;
    if (env == 1) return true;
    if (strata::qwen_defaults_026() || !strata::sm121_series()) return false;
    static int per_dev[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        int maj = 0, mnr = 0;
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev);
        per_dev[dev] = strata::is_sm121(maj, mnr) ? 2 : 1;
    }
    return per_dev[dev] == 2;
}
#endif

// the current device is Volta (sm_70): the fast norm/up is its default
bool cur_dev_volta() {
#if defined(__HIPCC__)
    return false;
#else
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        per_dev[dev] = major == 7 && minor < 5 ? 2 : 1;
    }
    return per_dev[dev] == 2;
#endif
}

// The tokens a down kernel may carry in one launch on the current card, and the plain read's tile: the plain read
// stages n_tok * TILEV floats ((N / 2) on sm_75, N elsewhere), staged two tiles of n_tok * H_TILE.  The shared-memory
// opt-in is set here once per device (a per-DEVICE setting: a layer split runs these kernels on two cards).
int down_chunk(bool staged, int* tile_out) {
    static bool attr[64] = {};
    static int chunk[64] = {};   // tokens the plain down kernel may carry in one launch on this card
    static int chunk_staged[64] = {};  // the same for staged
    static int tile[64] = {};    // the plain down kernel's TILEV on this card ((N / 2) on sm_75, N elsewhere)
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) {
        *tile_out = N;
        return kFusedGrMaxT;
    }
    if (!attr[dev]) {
        int optin = 0;
        cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        optin = strata::smem_optin_of(optin);   // STRATA_EMULATE_CC (tests only)
        // the down kernel stages n_tok*TILEV floats of dynamic shared memory - 80 KB at the full 8 tokens of the
        // CUDA tile.  sm_75 gets the smaller tile: all eight tokens fit one 40 KiB launch there (no more slicing),
        // the TQ-5 prefetch holds half the registers, and the smaller blocks raise how many of the 41-block grid
        // share an SM.  Cards whose opt-in is still below that (or that report no opt-in at all) slice the tokens;
        // the down kernel's outputs (lo, inject_out) are strictly per-token, so the chunk boundaries are safe, and
        // the up kernel below still sees every token of the batch in one launch.
#if defined(__HIPCC__)
#if defined(STRATA_HIP_GFX906)
        const bool small_tile = false;  // gfx906: 64 KiB LDS, the N tile as before (8 tokens slice into launches)
#else
        const bool small_tile = true;   // all eight tokens fit gfx1100's 64 KiB LDS at this tile
#endif
#else
        int cc_maj = 0, cc_min = 0;
        cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&cc_min, cudaDevAttrComputeCapabilityMinor, dev);
        const bool small_tile = strata::cc_of(cc_maj, cc_min) == 75;
#endif
        const int tv = small_tile ? (N / 2) : N;
        tile[dev] = tv;
        int want = (int) (kFusedGrMaxT * tv * sizeof(float));
        if (optin > 0 && want > optin) want = optin;
        if (small_tile) {
            cudaFuncSetAttribute(gr_down_multi_kernel<(N / 2)>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
            cudaFuncSetAttribute(gr_down_multi_kernel<(N / 2), kFusedGrMaxT, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
            cudaFuncSetAttribute(gr_down_multi_kernel<(N / 2), 4, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
        } else {
            cudaFuncSetAttribute(gr_down_multi_kernel<N>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
            cudaFuncSetAttribute(gr_down_multi_kernel<N, kFusedGrMaxT, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
            cudaFuncSetAttribute(gr_down_multi_kernel<N, 4, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
        }
        auto set_staged_attr = [&](auto kernel, int max_t) {
            int ws = (int) (2 * max_t * H_TILE * sizeof(float));
            if (optin > 0 && ws > optin) ws = optin;
            if (ws > 48 * 1024)
                cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, ws);
            cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        };
        set_staged_attr(gr_down_staged_kernel<1, true>, 1);
        set_staged_attr(gr_down_staged_kernel<2, true>, 2);
        set_staged_attr(gr_down_staged_kernel<3, true>, 3);
        set_staged_attr(gr_down_staged_kernel<4, true>, 4);
        set_staged_attr(gr_down_staged_kernel<5, true>, 5);
        set_staged_attr(gr_down_staged_kernel<6, true>, 6);
        set_staged_attr(gr_down_staged_kernel<4, false>, 4);
        set_staged_attr(gr_down_staged_kernel<kFusedGrMaxT, false>, kFusedGrMaxT);
        cudaGetLastError();      // drop any error the attempt left behind
        // The opt-in is a promise a pre-Volta card does not keep: an sm_60 answers 65536 and accepts the
        // cudaFuncSetAttribute for 61440 B, then fails the LAUNCH with "invalid argument".  What such a card
        // will launch is its per-block limit, so the capacity comes from that below sm_70 - the same tokens
        // the "no opt-in" branch assumes, but taken from the attribute that is actually enforced.
#if defined(__HIPCC__)
        const int usable = optin > 0 ? optin : 48 * 1024;
#else
        int cc = 0, per_block = 0;
        cudaDeviceGetAttribute(&cc, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&per_block, cudaDevAttrMaxSharedMemoryPerBlock, dev);
        cc = strata::cc_major_of(cc);
        const int usable = (cc >= 7 && optin > 0) ? optin : per_block;
#endif
        const int capacity = usable / (int) (tv * sizeof(float));
        chunk[dev] = capacity < 1 ? 1 : (capacity > kFusedGrMaxT ? kFusedGrMaxT : capacity);
        const int capacity_staged = usable / (int) (2 * H_TILE * sizeof(float));
        chunk_staged[dev] = capacity_staged < 1 ? 1 : (capacity_staged > kFusedGrMaxT ? kFusedGrMaxT : capacity_staged);
        attr[dev] = true;
    }
    *tile_out = tile[dev] ? tile[dev] : N;
    return staged ? chunk_staged[dev] : chunk[dev];
}

// The multi read as `variant` (kHcPlain, kHcSplit or kHcStaged): the norm, the down projection in launches of as
// many tokens as fit the card, the up projection; the profile's stamps after the norm and after the down projection.
// kHcPlain is the default read exactly as before (never main's opt-in STRATA_GR_V3 path, which fused_gr_read_multi
// takes first).
#if STRATA_GR_FAST_BUILD
__global__ void __launch_bounds__(THREADS) gr_norm_fast_kernel(GrMulti m);   // below, with the AMD fast path
__global__ void __launch_bounds__(THREADS) gr_up_fast_kernel(GrMulti m);
}  // namespace
static bool gr_fast();
namespace {
#endif
// STRATA_GR_DOWN_MAX4=1 (opt-in): launches of up to 4 tokens hold 4 tokens' sums per thread instead of kFusedGrMaxT (the
// same bits; checked bitwise on the 5070 for 0.1.40). Default off: a 10-pair interleaved decode A/B on the RTX 5070 (Q2_0,
// default config) did not show the +2.8-3.5% of bench #832 (medians 0.97-0.99 of the off arm).
bool gr_down_max4() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_GR_DOWN_MAX4");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}

// the split norm with registers (gr_norm_split_fast_kernel): on by default on gfx12; CUDA opt-in (measured on sm_70 only);
// STRATA_GR_NORM_FAST=0 / 1 forces it off / on
bool norm_fast_on() {
#if defined(__HIPCC__)
    static const int env = [] { const char* e = std::getenv("STRATA_GR_NORM_FAST"); return e != nullptr ? (std::atoi(e) != 0 ? 1 : 0) : -1; }();
    if (env >= 0) return env != 0;
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        cudaDeviceProp p;
        per_dev[dev] = cudaGetDeviceProperties(&p, dev) == cudaSuccess && strata::kernels::gfx_arch_is_gfx12(p.gcnArchName) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#else
    // CUDA: opt-in with STRATA_GR_NORM_FAST=1 (measured on sm_70 only)
    static const bool on = [] { const char* e = std::getenv("STRATA_GR_NORM_FAST"); return e != nullptr && std::atoi(e) != 0; }();
    return on;
#endif
}

// STRATA_QFUSE_HC_LOCAL=0 puts the atomic-tail up kernel back under STRATA_QFUSE_HC (default: the 32-column kernel)
bool qfuse_hc_local() {
    const char* e = std::getenv("STRATA_QFUSE_HC_LOCAL");
    return e == nullptr || std::atoi(e) != 0;
}
// gr_up75_kernel for 3+ tokens. LR == 320 keeps the existing defaults and STRATA_GR_UP75=0 / 1 override.
// LR == 256 requires an explicit STRATA_GR_UP75 >= 2. An unset value or 0 / 1 keeps the existing kernel.
bool up75_on() {
#if !defined(__HIPCC__)
    if constexpr (LR == 256) {
        static const bool opt_in = [] {
            const char* v = std::getenv("STRATA_GR_UP75");
            return v != nullptr && std::atoi(v) >= 2;
        }();
        return opt_in;
    }
#endif
    if (LR != 320) return false;   // the kernel holds the row's last 8 chunks 4 rows to a uint4: a tail of exactly 8 chunks
#if defined(__HIPCC__)
    return false;
#else
    static const int env = [] { const char* v = std::getenv("STRATA_GR_UP75"); return v ? (std::atoi(v) != 0 ? 1 : 0) : -1; }();
    if (env >= 0) return env != 0;
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        // Turing (STRATA_SM75_PERF=1), and a 12.0 card (sm120_series.hpp: RTX PRO 5000, a 4-token verify round -1.7%)
        per_dev[dev] = strata::sm75_default(major, minor) || strata::sm12x_default(major, minor, strata::kGb10GrUp75) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#endif
}
// sm_75 / a 12.0 card: the staged down kernel's tokens per block (gridDim.y = ct / tg), 0 = one block row for all of them.
// STRATA_GR_DOWN_TG=n forces n where it divides the launch (0 = off). Four-token groups require an explicit =4.
int down_tg(int ct) {
#if defined(__HIPCC__)
    (void) ct;
    return 0;
#else
    static const int env = [] { const char* v = std::getenv("STRATA_GR_DOWN_TG"); return v ? std::atoi(v) : -1; }();
    if (ct < 2) return 0;
    if (env >= 0) return env > 0 && env <= 4 && ct % env == 0 ? env : 0;
    // fused_gr_bench cold on an RTX 2080 Ti (down incl. a stamp): T 4 29.1 -> 27.3 us, T 6 38.5 -> 32.2 with pairs;
    // one token per block is slower at every T (the weights are read from L2 once per group)
    static int per_dev[64];   // 0 unknown, 1 no, 2 sm_75, 3 a 12.0 card with 80+ SMs, 4 a smaller 12.0 card
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 0;
    if (!per_dev[dev]) {
        int major = 0, minor = 0, sms = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        per_dev[dev] = strata::sm75_default(major, minor) ? 2 : strata::sm12x_default(major, minor, strata::kGb10GrDownTg) ? (sms >= 80 ? 3 : 4) : 1;   // Turing, STRATA_SM75_PERF=1
    }
    // a 12.0 card (sm120_series.hpp) with 80+ SMs: one token a block row for every launch of 2+ tokens (RTX PRO 5000, fixed
    // rounds against token pairs: 2 tokens -2.1%, 3 -2.3%, 4 -0.2%, 5 -2.5%; pairs against no split at 4 tokens -2.4%); a
    // smaller one (RTX 5070, 48 SMs: 1 and 2 could not be told apart, an earlier run leaned to 2) token pairs at every even launch
    if (per_dev[dev] == 3) return ct >= 2 ? 1 : 0;
    if (per_dev[dev] == 4) return ct % 2 == 0 ? 2 : 0;
    return per_dev[dev] == 2 && (ct == 4 || ct == 6) ? 2 : 0;
#endif
}
// STRATA_GR_R2 (v3 read, 5..8-token launches; default 2): 0 = the generic kernels as before, 1 / 2 / 4 = the exact-T kernels with that many down
// rows per warp (the same dots in the same order, so the same bits; fewer blocks stage the same activations less often)
static int gr_r2() {
    static const int v = [] { const char* e = std::getenv("STRATA_GR_R2"); return e != nullptr ? std::atoi(e) : 2; }();
    return v == 1 || v == 2 || v == 4 ? v : 0;
}

#if !defined(__HIPCC__)
// ---- STRATA_GR_V70=1 (opt-in, Volta sm_70 only): the token-split read.  On a V100 the default read keeps one warp
// per row for all of a window's tokens: 41 blocks of 8 rows for the down projection (half of the 80 SMs idle) and
// the activations staged by a plain copy (sm_70 has no cp.async), so each extra token adds ~4-5 us of latency-bound
// work.  Here a warp owns one (row, token) pair instead - the down read is 324 blocks of T warps (one row, warp k =
// token k), the up read N/2 blocks of 2 columns x HC streams x T tokens with 8 threads a (row, token).  Every value is
// computed with exactly the default kernels' operations in their order: the down lane L sums the chunks L + 32 q in
// ascending q (acc += the chunk's 8-FMA dot) and the xor butterfly, as gr_down_staged / gr_down_multi do; the up's
// group of 8 does gr_up_fast_kernel's old lanes j, j+8, j+16, j+24 and the tail chunk 32 + j with the same xor8 tree;
// the epilogues are theirs.  Only who computes what changes: more warps in flight, the T warps of a row reading its
// weights through L1.  The norm is the variant's own (plain / split / split-fast).  Not taken with Q8 weights
// (STRATA_HC_REQ8 / HC_Q8) or the q8_1 tail (STRATA_QFUSE).  fused_gr_check compares it bit for bit with the default
// read at 1-8 tokens on the card and turns it off there if any output differs.  Compiled for the shape it was
// written for (LR 320: the tail chunk 32 + j, HC 4) and for sm_70 device code only; any other build or card keeps the
// default read.
constexpr int V70_UC = 2;   // up: columns a block
constexpr bool kV70Shape = LR == 320 && HC == 4 && (D / 8) % 32 == 0 && N % V70_UC == 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 700
#define STRATA_GR_V70_DEVICE 0   // device code for another architecture: empty kernels the host never launches
#else
#define STRATA_GR_V70_DEVICE 1
#endif
__device__ __forceinline__ float v70_xor8(float v) {
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
template <int T>
__global__ void __launch_bounds__(32 * T) gr_down_ts_kernel(GrMulti m) {
    static_assert(T >= 1 && T <= kFusedGrMaxT, "one warp a token");
#if STRATA_GR_V70_DEVICE
    if constexpr (kV70Shape) {
        constexpr int NQ = D / 8 / 32;                               // chunks of 8 a lane: 40 in Flash-Next
        constexpr int BQ = NQ % 20 == 0 ? 20 : (NQ % 16 == 0 ? 16 : (NQ % 8 == 0 ? 8 : 1));
        const int lane = threadIdx.x & 31, k = threadIdx.x >> 5, row = blockIdx.x;
        const bool inj = row >= LR;                                  // launched only when w_inject is set
        const uint16_t* wrow = inj ? m.a[0].w_inject + (size_t) (row - LR) * D : m.a[0].w_down + (size_t) row * D;
        const uint4* w4 = reinterpret_cast<const uint4*>(wrow);
        const float4* x4 = reinterpret_cast<const float4*>(m.xn + (size_t) k * D);
        float acc = 0.0f;
#pragma unroll
        for (int q0 = 0; q0 < NQ; q0 += BQ) {
            uint4 w[BQ];
#pragma unroll
            for (int b = 0; b < BQ; ++b) w[b] = __ldg(w4 + lane + 32 * (q0 + b));
#pragma unroll
            for (int b = 0; b < BQ; ++b) {
                const int j = lane + 32 * (q0 + b);
                acc += dot8v(w[b], __ldg(x4 + 2 * j), __ldg(x4 + 2 * j + 1));
            }
        }
        const float s = warp_sum(acc);
        if (lane != 0) return;
        if (inj) {
            m.a[k].inject_out[row - LR] = s;
        } else {
            const float x = s / (float) HC;
            m.a[k].lo[row] = x / (1.0f + __expf(-x));
        }
    }
#endif
}
template <int T>
__global__ void __launch_bounds__(32 * V70_UC * T) gr_up_ts_kernel(GrMulti m) {
    static_assert(T >= 1 && T <= kFusedGrMaxT, "8 threads a (row, token)");
    static_assert(HC == 4, "32 UC T threads = HC x UC x T groups of 8");
#if STRATA_GR_V70_DEVICE
    if constexpr (kV70Shape) {   // LR 320: chunks 0..31 in 4 steps of 8, the tail chunk 32 + j (as gr_up_fast_kernel)
        constexpr int UC = V70_UC, NT = 32 * UC * T;
        __shared__ __align__(16) float lo[T][LR];
        __shared__ float g[T][HC][UC];
        const int t = threadIdx.x, j = t & 7, grp = t >> 3;
        const int k = grp % T, r = grp / T, c = r / UC, dd = r - c * UC, d0 = blockIdx.x * UC, i = c * N + d0 + dd;
        const FusedGrArgs& a = m.a[k];
        const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
        uint4 w[5];
#pragma unroll
        for (int q = 0; q < 4; ++q) w[q] = __ldg(w4 + j + 8 * q);
        w[4] = __ldg(w4 + 32 + j);
        const bool apply = a.apply;
        float rv = 0.0f, wn = 0.0f, rsc = 0.0f, bo = 0.0f, ip = 0.0f;
        if (j == 0) {
            rv = a.R[i];
            wn = a.w_norm[i];
            rsc = a.rs[c];
            if (apply) { bo = a.bo_prev[d0 + dd]; ip = a.inj_prev[c]; }
        }
        for (int x = t; x < T * LR; x += NT) lo[x / LR][x % LR] = m.a[x / LR].lo[x % LR];
        __syncthreads();
        const float* l = lo[k];
        const float p0 = dot8(w[0], l + j * 8) + dot8(w[4], l + (32 + j) * 8);   // old lane j and its tail chunk
        const float p1 = dot8(w[1], l + (j + 8) * 8);
        const float p2 = dot8(w[2], l + (j + 16) * 8);
        const float p3 = dot8(w[3], l + (j + 24) * 8);
        const float mine = v70_xor8((p0 + p2) + (p1 + p3));
        if (j == 0) {
            float x0 = rv;
            if (apply) {
                x0 = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), x0);
                a.R_out[i] = x0;
            }
            const float x = x0 * wn * rsc;
            g[k][c][dd] = x * sigmoidf_(mine);
        }
        __syncthreads();
        for (int x = t; x < T * UC; x += NT) {
            const int kk = x / UC, col = x - kk * UC;
            float s = 0.0f;
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) s += g[kk][cc][col];
            m.a[kk].mixed[d0 + col] = s / (float) HC;
        }
    }
#endif
}
// per device: fused_gr_check's verdict on the token-split read (0 = not checked, 1 = differs: off, 2 = bitwise)
std::atomic<int> g_v70_ok[64];
// STRATA_GR_V70=1 asked for, the build has the kernels and the current card is Volta (fused_gr_check's question)
bool gr_v70_wanted() {
    if constexpr (!kV70Shape) {
        return false;
    } else {
        static const bool env = [] { const char* v = std::getenv("STRATA_GR_V70"); return v != nullptr && std::atoi(v) != 0; }();
        return env && cur_dev_volta();
    }
}
bool gr_v70_on() {
    if (!gr_v70_wanted()) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    return g_v70_ok[dev].load(std::memory_order_relaxed) != 1;   // unchecked (a bench) or checked bitwise
}
template <int T>
void launch_v70_t(const GrMulti& m, cudaStream_t st, unsigned long long* stamp_buf, int stamp_i0) {
    const unsigned rows = (unsigned) (LR + (m.a[0].w_inject != nullptr ? HC : 0));
    gr_down_ts_kernel<T><<<rows, 32 * T, 0, st>>>(m);
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
    gr_up_ts_kernel<T><<<N / V70_UC, 32 * V70_UC * T, 0, st>>>(m);
}
// false (nothing launched) for a token count the kernels are not instantiated for
bool launch_v70(const GrMulti& m, cudaStream_t st, unsigned long long* stamp_buf, int stamp_i0) {
    static_assert(kFusedGrMaxT == 8, "launch_v70 instantiates T = 1..8");
    if constexpr (!kV70Shape) {
        (void) m; (void) st; (void) stamp_buf; (void) stamp_i0;
        return false;
    } else {
        switch (m.T) {
            case 1: launch_v70_t<1>(m, st, stamp_buf, stamp_i0); return true;
            case 2: launch_v70_t<2>(m, st, stamp_buf, stamp_i0); return true;
            case 3: launch_v70_t<3>(m, st, stamp_buf, stamp_i0); return true;
            case 4: launch_v70_t<4>(m, st, stamp_buf, stamp_i0); return true;
            case 5: launch_v70_t<5>(m, st, stamp_buf, stamp_i0); return true;
            case 6: launch_v70_t<6>(m, st, stamp_buf, stamp_i0); return true;
            case 7: launch_v70_t<7>(m, st, stamp_buf, stamp_i0); return true;
            case 8: launch_v70_t<8>(m, st, stamp_buf, stamp_i0); return true;
            default: return false;
        }
    }
}
#endif
#if defined(STRATA_HIP_GFX906)
#include "gfx906_hc_dec.cuh"
#endif
// v70 = false: never the STRATA_GR_V70 read (fused_gr_selftest's default-read sets)
void launch_multi(const GrMulti& m, int variant, cudaStream_t st, unsigned long long* stamp_buf, int stamp_i0,
                  bool v70 = true, bool g906_ok = true) {
    const int n_tok = m.T;
    const bool q8w = m.a[0].s_down != nullptr;   // STRATA_HC_REQ8: w_down / w_up hold int8 codes
#if defined(STRATA_HIP_GFX906)
    const bool g906_read = g906_ok && variant >= kHcSplit && g906::enabled();
#else
    (void) g906_ok;
    const bool g906_read = false;
#endif
#if STRATA_GR_FAST_BUILD
    // gfx906: the latency-hidden norm/up (STRATA_GR_FAST=0: off) - the same sums in the same order as the kernels
    // they replace (gr_parity checks the multi-token read against single-token calls bitwise)
    const bool fast = gr_fast();
    if (variant >= kHcSplit) {
        if (!g906_read) {
            if (norm_fast_on()) gr_norm_split_fast_kernel<<<dim3((unsigned) n_tok, HC), THREADS, 0, st>>>(m);
            else gr_norm_split_kernel<<<dim3((unsigned) n_tok, HC), THREADS, 0, st>>>(m);
        }
    } else if (fast) gr_norm_fast_kernel<<<n_tok, THREADS, 0, st>>>(m);
    else gr_norm_multi_kernel<<<n_tok, THREADS, 0, st>>>(m);
#else
    if (variant >= kHcSplit) {
        if (!g906_read) {
            if (norm_fast_on()) gr_norm_split_fast_kernel<<<dim3((unsigned) n_tok, HC), THREADS, 0, st>>>(m);
            else gr_norm_split_kernel<<<dim3((unsigned) n_tok, HC), THREADS, 0, st>>>(m);
        }
    } else gr_norm_multi_kernel<<<n_tok, THREADS, 0, st>>>(m);
#endif
#if defined(STRATA_HIP_GFX906)
    if (g906_read && g906::try_read(m, st, stamp_buf, stamp_i0)) return;
#endif
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
#if !defined(__HIPCC__)
    // STRATA_GR_V70=1 (Volta, opt-in): the token-split down and up reads above, bitwise the plain / split / staged kernels
    if (v70 && !q8w && m.a[0].q8_mixed == nullptr && gr_v70_on() && launch_v70(m, st, stamp_buf, stamp_i0)) {
        // BW-MEASURE: var 30 = the token-split read (as the stream-split read counts 20 + split), n_in = N, n_out = LR
        strata::dispatch::kernel(strata::dispatch::kHc, 30, 0, N, LR, n_tok);
        return;
    }
#else
    (void) v70;
#endif
    // STRATA_HC_Q8: the staged down kernel reads bf16 only, so Q8 weights take split's down kernel (the plain one)
    const bool staged = variant >= kHcStaged && m.a[0].s_down == nullptr;
    int tv = N;
    const int chunk_tok = down_chunk(staged, &tv);
    // BW-MEASURE: the hyper-connection read's form: var = layout variant (0 plain, 1 split, 2 staged), type = 1 for Q8 weights, n_in = down tile,
    // n_out = tokens a down launch, ncols = tokens
    strata::dispatch::kernel(strata::dispatch::kHc, variant, m.a[0].s_down != nullptr ? 1 : 0, tv, chunk_tok, n_tok);
    const size_t per_tok = (staged ? (size_t) 2 * H_TILE : (size_t) tv) * sizeof(float);
    static const bool no_multi_gr = [] {
        const char* no = std::getenv("STRATA_NO_MULTI_GR");
        return no != nullptr && no[0] != '\0' && no[0] != '0';
    }();
    const bool exact_t = !no_multi_gr;
    for (int c0 = 0; c0 < n_tok; c0 += chunk_tok) {
        const int ct = n_tok - c0 < chunk_tok ? n_tok - c0 : chunk_tok;
        GrMulti c{};
        if (ct == n_tok) {
            c = m;
        } else {
            c.xn = m.xn + (size_t) c0 * D;
            c.T = ct;
            for (int k = 0; k < ct; ++k) c.a[k] = m.a[c0 + k];
        }
        const size_t smem = (size_t) ct * per_tok;
        // #443, STRATA_GR_DOWN_MAX4: launches of up to 4 tokens hold 4 tokens' sums per thread instead of
        // kFusedGrMaxT - the same tile, block size, accumulation order and plain/split/staged path, so the same bits
        // (decided once per device: this runs per layer when decode is not captured)
        const bool max4 = ct <= 4 && gr_down_max4();
        if (staged) {
#if !defined(__HIPCC__)
            // GB10 (sm_121): 1-warp-per-block streaming-weight down kernel (0 smem, 324 blocks, bitwise identical).
            // Beats gr_down_staged_kernel by -18% (T=2), -10% (T=3), -35% (T=5), -21% (T=6); T=4 keeps staged TG=2.
            if (exact_t && gb10_gr_down_w1_on() && (ct == 1 || ct == 2 || ct == 3 || ct == 5 || ct == 6)) {
                const unsigned w1_grid = (unsigned) (LR + (c.a[0].w_inject != nullptr ? HC : 0));
                if (ct == 1) gr_down_w1_cs_kernel<1, 4><<<w1_grid, 32, 0, st>>>(c);
                else if (ct == 2) gr_down_w1_cs_kernel<2, 2><<<w1_grid, 32, 0, st>>>(c);
                else if (ct == 3) gr_down_w1_cs_kernel<3, 2><<<w1_grid, 32, 0, st>>>(c);
                else if (ct == 5) gr_down_w1_cs_kernel<5, 2><<<w1_grid, 32, 0, st>>>(c);
                else gr_down_w1_cs_kernel<6, 2><<<w1_grid, 32, 0, st>>>(c);
            } else
#endif
            // #783 PR-g (stuchapin909): a launch of exactly ct <= 6 tokens is its own instantiation, the loop bounds
            // are compile-time (the same sums in the same order); STRATA_NO_MULTI_GR=1 keeps the generic kernels
            {
            const int tg = down_tg(ct);
            if (exact_t && tg > 0 && tg < ct) {
                const dim3 grid(DOWN_BLOCKS + 1, (unsigned) (ct / tg));
                const size_t sm_g = (size_t) tg * per_tok;
                if (tg == 1) gr_down_staged_kernel<1, true><<<grid, THREADS, sm_g, st>>>(c);
                else if (tg == 2) gr_down_staged_kernel<2, true><<<grid, THREADS, sm_g, st>>>(c);
                else if (tg == 3) gr_down_staged_kernel<3, true><<<grid, THREADS, sm_g, st>>>(c);
                else gr_down_staged_kernel<4, true><<<grid, THREADS, sm_g, st>>>(c);
            } else
            if (exact_t && ct == 1) gr_down_staged_kernel<1, true><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            else if (exact_t && ct == 2) gr_down_staged_kernel<2, true><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            else if (exact_t && ct == 3) gr_down_staged_kernel<3, true><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            else if (exact_t && ct == 4) gr_down_staged_kernel<4, true><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            else if (exact_t && ct == 5) gr_down_staged_kernel<5, true><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            else if (exact_t && ct == 6) gr_down_staged_kernel<6, true><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            else if (max4) gr_down_staged_kernel<4><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            else gr_down_staged_kernel<><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            }
        } else if (tv == (N / 2)) {
            if (q8w) {   // STRATA_HC_REQ8
                if (max4) gr_down_multi_kernel<(N / 2), 4, true><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
                else gr_down_multi_kernel<(N / 2), kFusedGrMaxT, true><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            } else if (max4) gr_down_multi_kernel<(N / 2), 4><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            else gr_down_multi_kernel<(N / 2)><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
        } else {
            if (q8w) {   // STRATA_HC_REQ8
                if (max4) gr_down_multi_kernel<N, 4, true><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
                else gr_down_multi_kernel<N, kFusedGrMaxT, true><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            } else if (max4) gr_down_multi_kernel<N, 4><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            else gr_down_multi_kernel<N><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
        }
    }
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
    // 149-cuda: the wide up read (test arm; STRATA_GR_UP_WIDE=1).  The q8_1 tail of S26 needs the 16-column
    // blocks, so the wide kernel is only used when no q8_1 image is written.
    if (!q8w && m.a[0].q8_mixed == nullptr && gr_up_wide_on()) {
        switch (no_multi_gr ? kFusedGrMaxT : n_tok) {
            case 1: gr_up_wide_kernel<1, true><<<UPW_BLOCKS, THREADS, 0, st>>>(m); break;
            case 2: gr_up_wide_kernel<2, true><<<UPW_BLOCKS, THREADS, 0, st>>>(m); break;
            case 3: gr_up_wide_kernel<3, true><<<UPW_BLOCKS, THREADS, 0, st>>>(m); break;
            case 4: gr_up_wide_kernel<4, true><<<UPW_BLOCKS, THREADS, 0, st>>>(m); break;
            case 5: gr_up_wide_kernel<5, true><<<UPW_BLOCKS, THREADS, 0, st>>>(m); break;
            case 6: gr_up_wide_kernel<6, true><<<UPW_BLOCKS, THREADS, 0, st>>>(m); break;
            default: gr_up_wide_kernel<kFusedGrMaxT, false><<<UPW_BLOCKS, THREADS, 0, st>>>(m); break;
        }
    } else
#if STRATA_GR_FAST_BUILD
    if (fast && !q8w) gr_up_fast_kernel<<<UPM_BLOCKS, THREADS, 0, st>>>(m);
    else
#endif
#if !STRATA_GR_FAST_BUILD
    if (!q8w && m.a[0].q8_mixed != nullptr && qfuse_hc_local()) {
        switch (no_multi_gr ? kFusedGrMaxT : n_tok) {
            case 1: gr_up_q32_kernel<1, true><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m); break;
            case 2: gr_up_q32_kernel<2, true><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m); break;
            case 3: gr_up_q32_kernel<3, true><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m); break;
            case 4: gr_up_q32_kernel<4, true><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m); break;
            case 5: gr_up_q32_kernel<5, true><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m); break;
            case 6: gr_up_q32_kernel<6, true><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m); break;
            default: gr_up_q32_kernel<kFusedGrMaxT, false><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m); break;
        }
        return;
    }
#endif
    if (q8w) {   // STRATA_HC_REQ8: the up kernel on int8 rows
        switch (no_multi_gr ? kFusedGrMaxT : n_tok) {
            case 1: gr_up_multi_kernel<1, true, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
            case 2: gr_up_multi_kernel<2, true, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
            case 3: gr_up_multi_kernel<3, true, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
            case 4: gr_up_multi_kernel<4, true, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
            case 5: gr_up_multi_kernel<5, true, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
            case 6: gr_up_multi_kernel<6, true, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
            default: gr_up_multi_kernel<kFusedGrMaxT, false, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
        }
    } else if (n_tok >= 3 && up75_on()) {   // T 1-2: gr_up_multi_kernel is as fast or faster (fused_gr_bench, cold)
        if constexpr (LR == 256) {
            switch (no_multi_gr ? 0 : n_tok) {
                case 1: gr_up75_kernel<1, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
                case 2: gr_up75_kernel<2, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
                case 3: gr_up75_kernel<3, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
                case 4: gr_up75_kernel<4, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
                case 5: gr_up75_kernel<5, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
                case 6: gr_up75_kernel<6, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
                case 7: gr_up75_kernel<7, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
                case 8: gr_up75_kernel<8, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
                default: gr_up75_kernel<kFusedGrMaxT, false><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
            }
        } else {
            switch (no_multi_gr ? kFusedGrMaxT : n_tok) {
                case 1: gr_up75_kernel<1, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
                case 2: gr_up75_kernel<2, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
                case 3: gr_up75_kernel<3, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
                case 4: gr_up75_kernel<4, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
                case 5: gr_up75_kernel<5, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
                case 6: gr_up75_kernel<6, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
                default: gr_up75_kernel<kFusedGrMaxT, false><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
            }
        }
    } else
    switch (no_multi_gr ? kFusedGrMaxT : n_tok) {
        case 1: gr_up_multi_kernel<1, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
        case 2: gr_up_multi_kernel<2, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
        case 3: gr_up_multi_kernel<3, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
        case 4: gr_up_multi_kernel<4, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
        case 5: gr_up_multi_kernel<5, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
        case 6: gr_up_multi_kernel<6, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
        default: gr_up_multi_kernel<kFusedGrMaxT, false><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
    }
}

/// STRATA_HC_SPLIT: unset or 2 = the newest the check accepts (staged), 1 = at most split, 0 = the plain read
int env_variant() {
    const char* e = std::getenv("STRATA_HC_SPLIT");
    if (e == nullptr || e[0] == '\0') return kHcStaged;
    if (e[0] == '0') return kHcPlain;
    if (e[0] == '1') return kHcSplit;
    return kHcStaged;
}

// per device: the variant `fused_gr_check` chose (0 = not checked yet)
std::atomic<int> g_variant[64];


#if STRATA_GR_FAST_BUILD
// ---- AMD fast path (STRATA_GR_FAST, default 1; 0 = the old kernels): the same arithmetic per value in the same order, latency
// hidden.  gr_norm: one block per token (as before) but a thread's 10 float4 of R / bo / w_norm are loaded
// before any is used, and xn stays in registers until rs is known (was: store, then re-read the 40 KB).
// gr_up: a warp's 8 rows of w_up and their epilogue inputs are loaded before the dots (was: one row's load chain
// after another).
constexpr int NQ = D / (THREADS * 4);   // 10 float4 per thread
static_assert(D % (THREADS * 4) == 0, "whole float4 per thread");
__global__ void __launch_bounds__(THREADS) gr_norm_fast_kernel(GrMulti m) {
    __shared__ float part[WARPS][HC];
    __shared__ float s_rs[HC];
    const FusedGrArgs& a = m.a[blockIdx.x];
    float* xn = m.xn + (size_t) blockIdx.x * D;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    float gw[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) gw[c] = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
    float4 r[NQ], g[NQ];
#pragma unroll
    for (int k = 0; k < NQ; ++k) {
        const int i = t * 4 + k * THREADS * 4;
        r[k] = *reinterpret_cast<const float4*>(a.R + i);
        g[k] = *reinterpret_cast<const float4*>(a.w_norm + i);
    }
    if (a.apply) {
#pragma unroll
        for (int k = 0; k < NQ; ++k) {
            const int i = t * 4 + k * THREADS * 4, c = i / N, d = i - c * N;
            const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + d);
            r[k].x = fmaf(b.x, gw[c], r[k].x); r[k].y = fmaf(b.y, gw[c], r[k].y);
            r[k].z = fmaf(b.z, gw[c], r[k].z); r[k].w = fmaf(b.w, gw[c], r[k].w);
        }
    }
    float ss[HC] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int k = 0; k < NQ; ++k) {
        const int i = t * 4 + k * THREADS * 4, c = i / N;
        const float sq = r[k].x * r[k].x + r[k].y * r[k].y + r[k].z * r[k].z + r[k].w * r[k].w;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) if (cc == c) ss[cc] += sq;
        r[k] = make_float4(r[k].x * g[k].x, r[k].y * g[k].y, r[k].z * g[k].z, r[k].w * g[k].w);
    }
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const float v = warp_sum(ss[c]);
        if (lane == 0) part[warp][c] = v;
    }
    __syncthreads();
    if (t < HC) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += part[w][t];
        s_rs[t] = rsqrtf(s / (float) N + a.eps);
        a.rs[t] = s_rs[t];
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < NQ; ++k) {
        const int i = t * 4 + k * THREADS * 4;
        const float sr = s_rs[i / N];
        *reinterpret_cast<float4*>(xn + i) = make_float4(r[k].x * sr, r[k].y * sr, r[k].z * sr, r[k].w * sr);
    }
}
// gr_up: 8 lanes per row instead of a 32-lane warp.  Lane j holds the old lanes j, j+8, j+16, j+24 (and chunk
// 32+j, the old lane j's second chunk): the xor tree's stages 16 and 8 are its own adds (a + b == b + a), stages
// 4, 2, 1 are shuffles inside the 8 - the same tree, bitwise the same sum, 3 shuffles a token instead of 5 and no
// idle lanes on the tail chunks.  A block's 64 rows are 2 passes of 32 groups, their weights loaded up front.
__device__ __forceinline__ float xor8(float v) {
#pragma unroll
#if defined(__HIPCC__)
    for (int o = 4; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
#else
    for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
#endif
    return v;
}
__global__ void __launch_bounds__(THREADS) gr_up_fast_kernel(GrMulti m) {
    __shared__ __align__(16) float lo[kFusedGrMaxT][LR];
    __shared__ float g[kFusedGrMaxT][HC][UPM_COLS];
    const int t = threadIdx.x, j = t & 7, grp = t >> 3;
    const int T = m.T;
    const int d0 = blockIdx.x * UPM_COLS;
    static_assert(LR % 64 == 0 && LR >= 256 && LR <= 512 && HC * UPM_COLS == 64 && THREADS == 256, "geometry");
    constexpr int TM = (LR / 8 - 32) / 8;   // 8-chunk tails past the first 32 chunks: 0 (LR 256), 1 (320, Flash-Next), 2 (384), 4 (512)
    uint4 w[2][4 + TM + (TM == 0)];
    float rv[2] = {0.0f, 0.0f}, wn[2] = {0.0f, 0.0f}, rsc[2] = {0.0f, 0.0f}, bo[2] = {0.0f, 0.0f}, ip[2] = {0.0f, 0.0f};
    const bool apply = j < T && m.a[j < T ? j : 0].apply;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r = grp + 32 * p, c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
        const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
#pragma unroll
        for (int q = 0; q < 4; ++q) w[p][q] = __ldg(w4 + j + 8 * q);
#pragma unroll
        for (int mm = 0; mm < TM; ++mm) w[p][4 + mm] = __ldg(w4 + 32 + j + 8 * mm);
        if (j < T) {
            const FusedGrArgs& a = m.a[j];
            rv[p] = a.R[i];
            wn[p] = a.w_norm[i];
            rsc[p] = a.rs[c];
            if (apply) { bo[p] = a.bo_prev[d0 + dd]; ip[p] = a.inj_prev[c]; }
        }
    }
    for (int i = t; i < T * LR; i += THREADS) lo[i / LR][i % LR] = m.a[i / LR].lo[i % LR];
    __syncthreads();
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r = grp + 32 * p, c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < kFusedGrMaxT; ++k) {
            if (k >= T) break;
            const float* l = lo[k];
            // old lane j + 8 m: its chunk, then (when the row has a tail chunk 32 + j + 8 m) the tail's dot added to it
            float p0, p1, p2, p3;
            if constexpr (TM == 1) {   // Flash-Next: the expressions this replaced (device code unchanged)
                p0 = dot8(w[p][0], l + j * 8) + dot8(w[p][4], l + (32 + j) * 8);   // old lane j
                p1 = dot8(w[p][1], l + (j + 8) * 8);                               // old lane j + 8
                p2 = dot8(w[p][2], l + (j + 16) * 8);                              // old lane j + 16
                p3 = dot8(w[p][3], l + (j + 24) * 8);                              // old lane j + 24
            } else {
                float pq[4];
#pragma unroll
                for (int mm = 0; mm < 4; ++mm) {
                    pq[mm] = dot8(w[p][mm], l + (j + 8 * mm) * 8);
                    if (mm < TM) pq[mm] += dot8(w[p][4 + mm], l + (32 + j + 8 * mm) * 8);
                }
                p0 = pq[0]; p1 = pq[1]; p2 = pq[2]; p3 = pq[3];
            }
            const float s = xor8((p0 + p2) + (p1 + p3));   // stage 16: (j, j+16), (j+8, j+24); stage 8; then 4, 2, 1
            if (j == k) mine = s;
        }
        if (j < T) {
            float x0 = rv[p];
            if (apply) {
                x0 = fmaf(bo[p], 2.0f * sigmoidf_(ip[p] / (float) HC), x0);
                m.a[j].R_out[i] = x0;
            }
            const float x = x0 * wn[p] * rsc[p];
            g[j][c][dd] = x * sigmoidf_(mine);
        }
    }
    __syncthreads();
    for (int i = t; i < T * UPM_COLS; i += THREADS) {
        const int k = i / UPM_COLS, col = i - k * UPM_COLS;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[k][c][col];
        m.a[k].mixed[d0 + col] = s / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail(m, d0);   // S26 STRATA_QFUSE, as gr_up_multi_kernel
}
#endif

#if defined(STRATA_HIP_GFX906)
// ---- AMD: `gr_down_multi` split along K.  The CUDA kernel is one warp per row of w_down (320 + 4 rows), 41
// blocks: on a 60-CU gfx906 that left most of the card idle and read the 6.5 MB matrix at ~100 GB/s.  Here a block
// is 8 wavefronts = 8 rows of one K-slice of 2048 (the slice of every token's xn staged in LDS once), 41 x 5
// blocks, and a second kernel adds the 5 slice sums in a fixed order and runs the epilogue.  A token's result does
// not depend on how many tokens share the window (each column is reduced on its own).
constexpr int GS_SL = 2048;                   // K per slice
constexpr int GS_S = D / GS_SL;               // 5 slices
constexpr int GS_ROWS = LR + HC;              // 324: the down rows, then the inject rows
constexpr int GS_WAVES = 8;
static_assert(D % GS_SL == 0 && GS_SL == 64 * 8 * 4, "a lane takes 4 chunks of 8 per slice");
// the slice sums: a module-scope device array is per device by construction, and needs no allocation during a
// graph capture
__device__ float g_gr_part[GS_S * kFusedGrMaxT * GS_ROWS];
__global__ void __launch_bounds__(GS_WAVES * 64) gr_down_split_kernel(GrMulti m) {
    float* part = g_gr_part;
    extern __shared__ __align__(16) float tile[];   // [T][GS_SL]
    const int t = threadIdx.x, lane = t & 63, wave = t >> 6;
    const int T = m.T, sl = blockIdx.y;
    const bool inject_block = blockIdx.x == DOWN_BLOCKS;
    const int row = inject_block ? wave : blockIdx.x * GS_WAVES + wave;
    const bool active = !(inject_block && (m.a[0].w_inject == nullptr || wave >= HC));
    const uint16_t* wrow = (inject_block ? m.a[0].w_inject : m.a[0].w_down) + (size_t) (active ? row : 0) * D;
    const uint4* w4 = reinterpret_cast<const uint4*>(wrow) + sl * (GS_SL / 8);
    uint4 wv[4];
    if (active) {
#pragma unroll
        for (int q = 0; q < 4; ++q) wv[q] = __ldg(w4 + lane + 64 * q);
    }
    const float4* src4 = reinterpret_cast<const float4*>(m.xn);
    float4* tile4 = reinterpret_cast<float4*>(tile);
    for (int i = t; i < T * (GS_SL / 4); i += GS_WAVES * 64) {
        const int k = i / (GS_SL / 4), off = i - k * (GS_SL / 4);
        tile4[i] = src4[((size_t) k * D + (size_t) sl * GS_SL) / 4 + off];
    }
    __syncthreads();
    if (!active) return;
    float acc[kFusedGrMaxT];
#pragma unroll
    for (int k = 0; k < kFusedGrMaxT; ++k) acc[k] = 0.0f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int j = lane + 64 * q;
#pragma unroll
        for (int k = 0; k < kFusedGrMaxT; ++k)
            if (k < T) acc[k] += dot8(wv[q], tile + k * GS_SL + j * 8);
    }
#pragma unroll
    for (int k = 0; k < kFusedGrMaxT; ++k) {
        if (k >= T) break;
        float v = acc[k];
#pragma unroll
        for (int off = 32; off > 0; off >>= 1) v += __shfl_xor(v, off, 64);
        if (lane == 0) part[((size_t) sl * kFusedGrMaxT + k) * GS_ROWS + (inject_block ? LR + row : row)] = v;
    }
}
__global__ void gr_down_finish_kernel(GrMulti m) {
    const float* part = g_gr_part;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int k = i / GS_ROWS, r = i - k * GS_ROWS;
    if (k >= m.T) return;
    const bool inject = r >= LR;
    if (inject && m.a[0].w_inject == nullptr) return;
    float s = 0.0f;
#pragma unroll
    for (int sl = 0; sl < GS_S; ++sl) s += part[((size_t) sl * kFusedGrMaxT + k) * GS_ROWS + r];
    if (inject) {
        m.a[k].inject_out[r - LR] = s;
    } else {
        const float x = s / (float) HC;
        m.a[k].lo[r] = x / (1.0f + __expf(-x));
    }
}

#endif

// ================================ S23 experiment (STRATA_HC_Q8=1): the read with the GGUF's Q8_0 projections ======
// The pack holds the hyper-connection projections as BF16 (iq_pack.py --compat-bf16 rounds the GGUF's Q8_0 values to
// BF16: 1.20 GiB per verify step); this read takes the Q8_0 bytes as stored (0.65 GiB - and the GGUF's own values,
// not a rounding of them).  The layout is the stream split of the v3 read above, at 4 chunks per stream: `down` runs
// on (10 groups of 32 rows + the inject rows) x 16 chunks of 640 columns = 176 blocks, each staging its chunk of
// R' * w_norm (unscaled) for the T tokens and writing the chunk's partial dots and sums of squares; `up` sums them
// per stream in a fixed order, applies rs, SwiGLU-free silu, and runs the default epilogue.  Another summation order
// and other weights than the default read: an output-changing step (measured, quality-checked).
constexpr int Q8B = 34;                             // Q8_0 block: fp16 d + 32 int8
constexpr int Q8_RPW = 4;                           // down rows per warp
constexpr int Q8_RG = LR / (WARPS * Q8_RPW);        // 10 row groups (+1: the inject rows)
// the chunk width: the largest multiple of 128 up to 1024 that divides n_embd (Flash-Next's 2560: 640, as before; q4_lite's 2048: 1024; 3072: 1024;
// 4096: 1024: at most 16 chunks of the scratch's room), so a stream is a whole number of chunks and no column of D is left out (a fixed 640 left D % 640 columns unread at 2048/3072/4096)
constexpr int q8_chunk_cols(int n) { int best = 128; for (int k = 128; k <= 1024; k += 128) if (n % k == 0) best = k; return best; }
constexpr int Q8_KC = q8_chunk_cols(N), Q8_NKC = D / Q8_KC;      // 16 chunks, 4 per stream in Flash-Next
static_assert(N % Q8_KC == 0 && D % Q8_KC == 0, "fused_gr Q8_0 read: n_embd must be a multiple of 128 (chunks of the largest such width <= 1024)");
static_assert(LR % (WARPS * 4) == 0, "fused_gr Q8_0 read: hc_lr must be a multiple of 32");
constexpr int Q8_CPS = N / Q8_KC;                   // chunks per stream
constexpr int Q8_UPS = (LR + 127) / 128;            // steps of 128 values along an up row: 3 up to hc_lr 384 (Flash-Next 320), 4 for 512 (a fixed 3 dropped columns 384-511)
constexpr int Q8_SPB = Q8_KC / 128;                 // 5 steps of 4 Q8_0 blocks (8 lanes x 4 values each)
#if defined(__HIPCC__)
__device__ __forceinline__ uint32_t q8_ld16(const uint8_t* p) { return *(const uint16_t*) p; }
#else
__device__ __forceinline__ uint32_t q8_ld16(const uint8_t* p) { return __ldg(reinterpret_cast<const uint16_t*>(p)); }
#endif
__device__ __forceinline__ uint32_t q8_smem_ld16(const uint8_t* p) { return *reinterpret_cast<const uint16_t*>(p); }
__device__ __forceinline__ float q8_half(uint32_t h) { return __half2float(__ushort_as_half((unsigned short) h)); }
__device__ __forceinline__ float4 q8_four(uint32_t q, float d) {
    return make_float4(d * (float) (int8_t) (q & 255u), d * (float) (int8_t) ((q >> 8) & 255u),
                       d * (float) (int8_t) ((q >> 16) & 255u), d * (float) (int8_t) (q >> 24));
}

// Locked FP32 sum-of-squares contraction order matching gr_down_q8_fast_kernel's reference NVVM order:
// prevents CUDA 13.x / cross-toolkit FMA re-association drift (1-2 ULP) in RMS norm rs[c].
__device__ __forceinline__ float gr_ssp4_locked(float4 r, bool x_first = false) {
#if defined(__HIPCC__)
    return fmaf(r.w, r.w, fmaf(r.z, r.z, fmaf(r.x, r.x, r.y * r.y)));
#else
    if (x_first) return fmaf(r.w, r.w, fmaf(r.z, r.z, fmaf(r.y, r.y, __fmul_rn(r.x, r.x))));
    return fmaf(r.w, r.w, fmaf(r.z, r.z, fmaf(r.x, r.x, __fmul_rn(r.y, r.y))));
#endif
}

// gr_down_q8_fast_kernel (the sm_80+ default decode down kernel) takes the locked order on CUDA 13.2+ (all models) and on
// Qwen4 (STRATA_Q4_OPT) across all CUDA toolkits (A6 / #11591) so T=1 and T=2..16 agree bit-for-bit across all drafters
// (MTP / DFlash2 / suffix lookup) on sm_86 / sm_89 / sm_120. Non-Qwen4 models on CUDA <= 13.1 and HIP keep the released order.
#if !defined(__HIPCC__) && (defined(STRATA_Q4_OPT) || (defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2))))
#define STRATA_GR_FAST_SSP_LOCKED 1
#else
#define STRATA_GR_FAST_SSP_LOCKED 0
#endif

// On sm_89 before CUDA 13.2, the released one-row read rounds x*x first.
// Match it for two-row decode and the corresponding FAST and SoA128 reads.
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890 && !STRATA_GR_FAST_SSP_LOCKED
static constexpr bool GR_SSP_X_FIRST = true;
#else
static constexpr bool GR_SSP_X_FIRST = false;
#endif

// the released order (0.1.75.1 .. 0.1.79): the plain sum, which NVVM contracts into the `ssp[k] +=` at the call site
__device__ __forceinline__ float gr_ssp4_released(float4 r) {
    return r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
}

template <int T>
__global__ void __launch_bounds__(THREADS) gr_down_q8_kernel(GrMulti m, float* __restrict__ part, float* __restrict__ ssg) {
    __shared__ __align__(16) float xs[T][Q8_KC];
    __shared__ float red[WARPS][T];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / Q8_CPS;
    const bool inj = rg == Q8_RG;
    // S25: the inject rows are F32 in the GGUF with BF16-exact values, so by default they are read as the pack's BF16
    // (exact); a Q8_0 copy (STRATA_HC_Q8_INJECT=1) is the other option
    const bool inj_bf16 = inj && m.a[0].q8_inject == nullptr;
    const int nrows = inj ? (((m.a[0].q8_inject != nullptr || m.a[0].w_inject != nullptr) && warp < HC) ? 1 : 0) : Q8_RPW;
    const int row0 = inj ? warp : (rg * WARPS + warp) * Q8_RPW;
    const uint8_t* wb = inj ? m.a[0].q8_inject : m.a[0].q8_down;
    const int sub = lane & 7, bl = lane >> 3;       // lanes 8b..8b+7: one Q8_0 block, 4 values each
    uint32_t q[Q8_RPW][Q8_SPB];
    float dq[Q8_RPW][Q8_SPB];
#pragma unroll
    for (int r = 0; r < Q8_RPW; ++r) {
        if (r >= nrows || inj_bf16) break;
        const uint8_t* row = wb + (size_t) (row0 + r) * (D / 32) * Q8B + (size_t) kc * (Q8_KC / 32) * Q8B;
#pragma unroll
        for (int s = 0; s < Q8_SPB; ++s) {
            const uint8_t* blk = row + (4 * s + bl) * Q8B;
            dq[r][s] = q8_half(q8_ld16(blk));
            q[r][s] = q8_ld16(blk + 2 + 4 * sub) | q8_ld16(blk + 4 + 4 * sub) << 16;
        }
    }
    float ssp[T];
#pragma unroll
    for (int k = 0; k < T; ++k) {
        ssp[k] = 0.0f;
        const FusedGrArgs& a = m.a[k];
        const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
        for (int i = t; i < Q8_KC / 4; i += THREADS) {
            const int col = kc * Q8_KC + 4 * i;
            float4 r = *reinterpret_cast<const float4*>(a.R + col);
            if (a.apply) {
                const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + (col - c * N));
                r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
                r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
            }
            const float4 g = *reinterpret_cast<const float4*>(a.w_norm + col);
#if STRATA_GR_FAST_SSP_LOCKED
            ssp[k] += gr_ssp4_locked(r);
#else
            ssp[k] += gr_ssp4_released(r);
#endif
            *reinterpret_cast<float4*>(&xs[k][4 * i]) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
        }
    }
#pragma unroll
    for (int k = 0; k < T; ++k) {
        const float v = warp_sum(ssp[k]);
        if (lane == 0) red[warp][k] = v;
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += red[w][t];
        ssg[t * Q8_NKC + kc] = s;
    }
    if (nrows == 0) return;
#pragma unroll
    for (int r = 0; r < Q8_RPW; ++r) {
        if (r >= nrows) break;
        float acc[T];
#pragma unroll
        for (int k = 0; k < T; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int s = 0; s < Q8_SPB; ++s) {
            const int v = 32 * (4 * s + bl) + 4 * sub;
            float4 w;
            if (inj_bf16) {
                const uint2 b = *reinterpret_cast<const uint2*>(m.a[0].w_inject + (size_t) row0 * D + (size_t) kc * Q8_KC + v);
                w = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
            } else {
                w = q8_four(q[r][s], dq[r][s]);
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float4 x = *reinterpret_cast<const float4*>(&xs[k][v]);
                acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
            }
        }
        const int prow = inj ? LR + warp : row0 + r;
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float v = warp_sum(acc[k]);
            if (lane == 0) part[((size_t) k * Q8_NKC + kc) * PR + prow] = v;
        }
    }
}

template <int T>
__global__ void __launch_bounds__(THREADS) gr_up_q8_kernel(GrMulti m, const float* __restrict__ part,
                                                           const float* __restrict__ ssg) {
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float rsS[T][HC];
    __shared__ float g[T][HC][UPM_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UPM_COLS;
    if (t < T * HC) {
        const int k = t / HC, c = t - k * HC;
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + c * Q8_CPS + j];
        const float r = rsqrtf(ss / (float) N + m.a[k].eps);
        rsS[k][c] = r;
        if (blockIdx.x == 0) m.a[k].rs[c] = r;
    }
    __syncthreads();
    for (int i = t; i < T * PR; i += THREADS) {
        const int k = i / PR, r = i - k * PR;
        if (r >= LR && (blockIdx.x != 0 || (m.a[k].w_inject == nullptr && m.a[k].q8_inject == nullptr))) continue;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
            sum = fmaf(rsS[k][c], p, sum);
        }
        if (r < LR) {
            const float x = sum / (float) HC;
            lo[k][r] = x / (1.0f + __expf(-x));
        } else {
            m.a[k].inject_out[r - LR] = sum;
        }
    }
    __syncthreads();
    constexpr int RPW8 = HC * UPM_COLS / WARPS;     // 8 rows per warp
#pragma unroll 1
    for (int qq = 0; qq < RPW8; ++qq) {
        const int r = warp + qq * WARPS;
        const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
        const uint8_t* row = m.a[0].q8_up + (size_t) i * (LR / 32) * Q8B;
        float4 w[Q8_UPS];
#pragma unroll
        for (int s = 0; s < Q8_UPS; ++s) {   // lane: values 4 lane + 128 s (the third step: lanes 0-15)
            const int v = 4 * lane + 128 * s;
            if (v < LR) {
                const uint8_t* blk = row + (v >> 5) * Q8B;
                w[s] = q8_four(q8_ld16(blk + 2 + (v & 31)) | q8_ld16(blk + 4 + (v & 31)) << 16, q8_half(q8_ld16(blk)));
            } else {
                w[s] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        float rv = 0.0f, wn = 0.0f, bo = 0.0f, ip = 0.0f;
        bool apply = false;
        if (lane < T) {
            const FusedGrArgs& a = m.a[lane];
            rv = a.R[i];
            wn = a.w_norm[i];
            apply = a.apply;
            if (apply) { bo = a.bo_prev[d0 + dd]; ip = a.inj_prev[c]; }
        }
        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < T; ++k) {
            float acc = 0.0f;
#pragma unroll
            for (int s = 0; s < Q8_UPS; ++s) {
                const int v = 4 * lane + 128 * s;
                if (v < LR) {
                    const float4 x = *reinterpret_cast<const float4*>(&lo[k][v]);
                    acc = fmaf(w[s].x, x.x, acc); acc = fmaf(w[s].y, x.y, acc);
                    acc = fmaf(w[s].z, x.z, acc); acc = fmaf(w[s].w, x.w, acc);
                }
            }
            acc = warp_sum(acc);
            if (lane == k) mine = acc;
        }
        if (lane < T) {
            if (apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                m.a[lane].R_out[i] = rv;
            }
            const float x = rv * wn * rsS[lane][c];
            g[lane][c][dd] = x * sigmoidf_(mine);
        }
    }
    __syncthreads();
    for (int i = t; i < T * UPM_COLS; i += THREADS) {
        const int k = i / UPM_COLS, col = i - k * UPM_COLS;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) sum += g[k][c][col];
        m.a[k].mixed[d0 + col] = sum / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail(m, d0);   // S26 STRATA_QFUSE
}


// STRATA_HC_Q8 on HIP gfx12: gr_up_q8_kernel with 32 columns / 512 threads a block, so a block owns a whole q8_1 group
// (STRATA_QFUSE_HC: no counter, no fence; the same arithmetic per value as gr_up_q8_kernel)
template <int T, int G = 1>
__global__ void __launch_bounds__(Q32_THREADS) gr_up_q8_q32_kernel(GrMulti m, const float* __restrict__ part,
                                                           const float* __restrict__ ssg) {
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float rsS[T][HC];
    __shared__ float g[T][HC][Q32_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * Q32_COLS;
    constexpr int RPW8 = HC * Q32_COLS / Q32_WARPS;     // 8 rows per warp
    constexpr int NG = RPW8 / G;
    constexpr int NB = 1;
    float4 w[NB][G][Q8_UPS];
    float rvA[NB][G], wnA[NB][G], boA[NB][G], ipA[NB][G];
    bool applyA[NB][G];
    // G rows a warp are loaded together (weights, R, w_norm, bo, inj) before the first of them is computed and stored: the in-place
    // R_out store of one row otherwise ends the loads the compiler could issue for the next (G = 1 is the plain one-row loop).  (A
    // pipelined variant, STRATA_GR_Q32_PL, was removed in 0.2.13: no gain over G = 2.)
    // Every row's arithmetic is unchanged, so the outputs are bitwise the same.
    auto load_grp = [&](int qq0, int bf) {
#pragma unroll
        for (int gg = 0; gg < G; ++gg) {
            const int r = warp + (qq0 + gg) * Q32_WARPS;
            const int c = r / Q32_COLS, dd = r - c * Q32_COLS, i = c * N + d0 + dd;
            const uint8_t* row = m.a[0].q8_up + (size_t) i * (LR / 32) * Q8B;
#pragma unroll
            for (int s = 0; s < Q8_UPS; ++s) {   // lane: values 4 lane + 128 s (the third step: lanes 0-15)
                const int v = 4 * lane + 128 * s;
                if (v < LR) {
                    const uint8_t* blk = row + (v >> 5) * Q8B;
                    w[bf][gg][s] = q8_four(q8_ld16(blk + 2 + (v & 31)) | q8_ld16(blk + 4 + (v & 31)) << 16, q8_half(q8_ld16(blk)));
                } else {
                    w[bf][gg][s] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
            rvA[bf][gg] = 0.0f; wnA[bf][gg] = 0.0f; boA[bf][gg] = 0.0f; ipA[bf][gg] = 0.0f;
            applyA[bf][gg] = false;
            if (lane < T) {
                const FusedGrArgs& a = m.a[lane];
                rvA[bf][gg] = a.R[i];
                wnA[bf][gg] = a.w_norm[i];
                applyA[bf][gg] = a.apply;
                if (applyA[bf][gg]) { boA[bf][gg] = a.bo_prev[d0 + dd]; ipA[bf][gg] = a.inj_prev[c]; }
            }
        }
    };
    if (t < T * HC) {
        const int k = t / HC, c = t - k * HC;
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + c * Q8_CPS + j];
        const float r = rsqrtf(ss / (float) N + m.a[k].eps);
        rsS[k][c] = r;
        if (blockIdx.x == 0) m.a[k].rs[c] = r;
    }
    __syncthreads();
    for (int i = t; i < T * PR; i += Q32_THREADS) {
        const int k = i / PR, r = i - k * PR;
        if (r >= LR && (blockIdx.x != 0 || (m.a[k].w_inject == nullptr && m.a[k].q8_inject == nullptr))) continue;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
            sum = fmaf(rsS[k][c], p, sum);
        }
        if (r < LR) {
            const float x = sum / (float) HC;
            lo[k][r] = x / (1.0f + __expf(-x));
        } else {
            m.a[k].inject_out[r - LR] = sum;
        }
    }
    __syncthreads();
#pragma unroll
    for (int sg = 0; sg < NG; ++sg) {
        const int bf = 0;
        load_grp(sg * G, 0);
#pragma unroll
        for (int gg = 0; gg < G; ++gg) {
            const int r = warp + (sg * G + gg) * Q32_WARPS;
            const int c = r / Q32_COLS, dd = r - c * Q32_COLS, i = c * N + d0 + dd;
            float rv = rvA[bf][gg];
            float mine = 0.0f;
#pragma unroll
            for (int k = 0; k < T; ++k) {
                float acc = 0.0f;
#pragma unroll
                for (int s = 0; s < Q8_UPS; ++s) {
                    const int v = 4 * lane + 128 * s;
                    if (v < LR) {
                        const float4 x = *reinterpret_cast<const float4*>(&lo[k][v]);
                        acc = fmaf(w[bf][gg][s].x, x.x, acc); acc = fmaf(w[bf][gg][s].y, x.y, acc);
                        acc = fmaf(w[bf][gg][s].z, x.z, acc); acc = fmaf(w[bf][gg][s].w, x.w, acc);
                    }
                }
                acc = warp_sum(acc);
                if (lane == k) mine = acc;
            }
            if (lane < T) {
                if (applyA[bf][gg]) {
                    rv = fmaf(boA[bf][gg], 2.0f * sigmoidf_(ipA[bf][gg] / (float) HC), rv);
                    m.a[lane].R_out[i] = rv;
                }
                const float x = rv * wnA[bf][gg] * rsS[lane][c];
                g[lane][c][dd] = x * sigmoidf_(mine);
            }
        }
    }
    __syncthreads();
    for (int i = t; i < T * Q32_COLS; i += Q32_THREADS) {
        const int k = i / Q32_COLS, col = i - k * Q32_COLS;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) sum += g[k][c][col];
        m.a[k].mixed[d0 + col] = sum / (float) HC;
    }
    __syncthreads();
    // the block owns the whole q8_1 group (32 columns): quantize it here (gr_up_q32_kernel's tail), no counter, no fence
    if (m.a[0].q8_mixed != nullptr && warp < T) {
        const float xi = m.a[warp].mixed[d0 + lane];
        float amax = fabsf(xi), sum = xi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float d = q8_1_finite(q81_div(amax, 127.0f));
        const int8_t q = q8_1_quant(xi, d, amax);
        GrQ81* y = reinterpret_cast<GrQ81*>(m.a[warp].q8_mixed) + d0 / 32;
        y->qs[lane] = q;
        if (lane == 0) y->ds = q8_1_ds(d, sum);
    }
}



// S26 STRATA_TSUM=1: gr_down_q8_kernel / gr_up_q8_kernel with each row's T per-token warp sums (and the sums of
// squares) as one transposed butterfly (s26_tsum.cuh): bitwise the same values (S26 ws4 harness, every output equal,
// T 1-4: 1.00 / 1.03 / 1.03 / 1.15x per read). PF (all rows' weights in registers before the part / lo phase) was
// slower (0.92-1.03x) and is off.
using s26ts::tsum;
using s26ts::tsum_token;
using s26ts::tsum_lane;
using s26ts::pow2_ceil;
// gr_down_q8_kernel / gr_up_q8_kernel with every per-token warp sum done as one transposed butterfly per row (tsum)
template <int T, int RPW = Q8_RPW, bool PFS = false>
__global__ void __launch_bounds__(THREADS) gr_down_q8_fast_kernel(GrMulti m, float* __restrict__ part, float* __restrict__ ssg) {
    constexpr int P = pow2_ceil(T);
    constexpr int RG_ = LR / (WARPS * RPW);
    __shared__ __align__(16) float xs[T][Q8_KC];
    __shared__ float red[WARPS][T];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / Q8_CPS;
    const bool inj = rg == RG_;
    const bool inj_bf16 = inj && m.a[0].q8_inject == nullptr;
    const int nrows = inj ? (((m.a[0].q8_inject != nullptr || m.a[0].w_inject != nullptr) && warp < HC) ? 1 : 0) : RPW;
    const int row0 = inj ? warp : (rg * WARPS + warp) * RPW;
    const uint8_t* wb = inj ? m.a[0].q8_inject : m.a[0].q8_down;
    const int sub = lane & 7, bl = lane >> 3;
    const int tk = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(tk) && tk < T;
    uint32_t q[RPW][Q8_SPB];
    float dq[RPW][Q8_SPB];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        if (r >= nrows || inj_bf16) break;
        const uint8_t* row = wb + (size_t) (row0 + r) * (D / 32) * Q8B + (size_t) kc * (Q8_KC / 32) * Q8B;
#pragma unroll
        for (int s = 0; s < Q8_SPB; ++s) {
            const uint8_t* blk = row + (4 * s + bl) * Q8B;
            dq[r][s] = q8_half(q8_ld16(blk));
            q[r][s] = q8_ld16(blk + 2 + 4 * sub) | q8_ld16(blk + 4 + 4 * sub) << 16;
        }
    }
    float ssp[P];
#pragma unroll
    for (int k = 0; k < P; ++k) ssp[k] = 0.0f;
    if constexpr (PFS) {
        // the staging loads of all T tokens issued together (Q8_KC / 4 = 160 <= THREADS, so each thread has at most one chunk a token):
        // the plain loop below ends every token's loads with a store to shared memory and waits a memory latency a token.  The same
        // values in the same operation order.
        static_assert(Q8_KC / 4 <= THREADS, "one staging chunk a thread");
        if (t < Q8_KC / 4) {
            const int col = kc * Q8_KC + 4 * t;
            float4 rr[T], bb[T], gn[T];
            float gwk[T];
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const FusedGrArgs& a = m.a[k];
                rr[k] = *reinterpret_cast<const float4*>(a.R + col);
                gn[k] = *reinterpret_cast<const float4*>(a.w_norm + col);
                gwk[k] = 0.0f;
                if (a.apply) {
                    bb[k] = *reinterpret_cast<const float4*>(a.bo_prev + (col - c * N));
                    gwk[k] = 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC);
                }
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                float4 r = rr[k];
                if (m.a[k].apply) {
                    const float4 b = bb[k];
                    r.x = fmaf(b.x, gwk[k], r.x); r.y = fmaf(b.y, gwk[k], r.y);
                    r.z = fmaf(b.z, gwk[k], r.z); r.w = fmaf(b.w, gwk[k], r.w);
                }
                const float4 g = gn[k];
#if STRATA_GR_FAST_SSP_LOCKED
                ssp[k] = gr_ssp4_locked(r);   // locked FMA order: NVVM must not re-contract or re-fold ssp[k] into the chain across CUDA toolkits; this runs once per thread (Q8_KC / 4 <= THREADS), so = matches the q4 and soa128 down kernels
#else
                if constexpr (GR_SSP_X_FIRST && T == 2) ssp[k] += gr_ssp4_locked(r, true);
                else ssp[k] += gr_ssp4_released(r);
#endif
                *reinterpret_cast<float4*>(&xs[k][4 * t]) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
            }
        }
    } else {
#pragma unroll
    for (int k = 0; k < T; ++k) {
        const FusedGrArgs& a = m.a[k];
        const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
        for (int i = t; i < Q8_KC / 4; i += THREADS) {
            const int col = kc * Q8_KC + 4 * i;
            float4 r = *reinterpret_cast<const float4*>(a.R + col);
            if (a.apply) {
                const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + (col - c * N));
                r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
                r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
            }
            const float4 g = *reinterpret_cast<const float4*>(a.w_norm + col);
#if STRATA_GR_FAST_SSP_LOCKED
            ssp[k] += gr_ssp4_locked(r);   // locked FMA order: the strided loop keeps += so the accumulation stays explicit
#else
            ssp[k] += gr_ssp4_released(r);   // CUDA <= 13.1 / HIP: the released order (see STRATA_GR_FAST_SSP_LOCKED)
#endif
            *reinterpret_cast<float4*>(&xs[k][4 * i]) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
        }
    }
    }
    {
        const float v = tsum<P>(ssp, lane);
        if (owner) red[warp][tk] = v;
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += red[w][t];
        ssg[t * Q8_NKC + kc] = s;
    }
    if (nrows == 0) return;
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        if (r >= nrows) break;
        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int s = 0; s < Q8_SPB; ++s) {
            const int v = 32 * (4 * s + bl) + 4 * sub;
            float4 w;
            if (inj_bf16) {
                const uint2 b = *reinterpret_cast<const uint2*>(m.a[0].w_inject + (size_t) row0 * D + (size_t) kc * Q8_KC + v);
                w = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
            } else {
                w = q8_four(q[r][s], dq[r][s]);
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float4 x = *reinterpret_cast<const float4*>(&xs[k][v]);
                acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
            }
        }
        const int prow = inj ? LR + warp : row0 + r;
        const float v = tsum<P>(acc, lane);
        if (owner) part[((size_t) tk * Q8_NKC + kc) * PR + prow] = v;
    }
}

#if !defined(__HIPCC__)
// Opt-in zero-spill 0-ULP Q8_0 down kernel (STRATA_GR_DOWN_NOSPILL=1):
// - Loads layer-shared m.a[0].w_norm once via __ldg (eliminates 4*(T-1) redundant live regs).
// - Chunks staging in <=4-token waves (caps rr/bb/gwk live regs across T=1..8).
// - Computes ssp on rg == 0 with explicit fmaf(r.w, r.w, fmaf(r.z, r.z, fmaf(r.x, r.x, __fmul_rn(r.y, r.y))))
//   to match gr_down_q8_fast_kernel's NVVM contraction bit-for-bit (0-ULP memcmp == 0 on part & ssg).
// - STREAM_W=true loads Q8_0 weights per row AFTER __syncthreads() (disjoint live ranges -> STACK:0 LOCAL:0
//   on sm_86 and sm_120, REG:114 with 2 CTAs/SM at T=8 vs gr_down_q8_fast_kernel<8,4,true> STACK:1240).
// - STREAM_W=false (RPW=1 only, T=2) prefetches 1 row before staging (STACK:0, 264 CTAs on q4_lite).
template <int T, int RPW, bool STREAM_W>
__global__ void __launch_bounds__(THREADS, 2)
gr_down_q8_nospill_kernel(GrMulti m, float* __restrict__ part, float* __restrict__ ssg) {
    constexpr int P = pow2_ceil(T);
    constexpr int RG_ = LR / (WARPS * RPW);
    __shared__ __align__(16) float xs[T][Q8_KC];
    __shared__ float red[WARPS][T];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / Q8_CPS;
    const bool inj = rg == RG_;
    const bool inj_bf16 = inj && m.a[0].q8_inject == nullptr;
    const int nrows = inj ? (((m.a[0].q8_inject != nullptr || m.a[0].w_inject != nullptr) && warp < HC) ? 1 : 0) : RPW;
    const int row0 = inj ? warp : (rg * WARPS + warp) * RPW;
    const uint8_t* wb = inj ? m.a[0].q8_inject : m.a[0].q8_down;
    const int sub = lane & 7, bl = lane >> 3;
    const int tk = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(tk) && tk < T;

    auto load_row_q8 = [&](int r_idx, uint32_t* qr, float* dqr) {
        const uint8_t* row = wb + (size_t) (row0 + r_idx) * (D / 32) * Q8B + (size_t) kc * (Q8_KC / 32) * Q8B;
#pragma unroll
        for (int s = 0; s < Q8_SPB; ++s) {
            const uint8_t* blk = row + (4 * s + bl) * Q8B;
            dqr[s] = q8_half(q8_ld16(blk));
            qr[s] = q8_ld16(blk + 2 + 4 * sub) | (q8_ld16(blk + 4 + 4 * sub) << 16);
        }
    };

    [[maybe_unused]] uint32_t q_pf[STREAM_W ? 1 : Q8_SPB];
    [[maybe_unused]] float dq_pf[STREAM_W ? 1 : Q8_SPB];
    if constexpr (!STREAM_W) {
        static_assert(RPW == 1, "STREAM_W=false reserved for RPW=1 to guarantee STACK:0");
        if (nrows > 0 && !inj_bf16) load_row_q8(0, q_pf, dq_pf);
    }

    {
        float ssp[P];
#pragma unroll
        for (int k = 0; k < P; ++k) ssp[k] = 0.0f;
        static_assert(Q8_KC / 4 <= THREADS, "one staging chunk a thread");
        if (t < Q8_KC / 4) {
            const int col = kc * Q8_KC + 4 * t;
            const float4 g = __ldg(reinterpret_cast<const float4*>(m.a[0].w_norm + col));
#pragma unroll
            for (int k0 = 0; k0 < T; k0 += 4) {
                constexpr int C_MAX = 4;
                float4 rr[C_MAX], bb[C_MAX];
                float gwk[C_MAX];
#pragma unroll
                for (int j = 0; j < C_MAX; ++j) {
                    const int k = k0 + j;
                    if (k < T) {
                        const FusedGrArgs& a = m.a[k];
                        rr[j] = *reinterpret_cast<const float4*>(a.R + col);
                        gwk[j] = 0.0f;
                        if (a.apply) {
                            bb[j] = *reinterpret_cast<const float4*>(a.bo_prev + (col - c * N));
                            gwk[j] = 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC);
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < C_MAX; ++j) {
                    const int k = k0 + j;
                    if (k < T) {
                        float4 r = rr[j];
                        if (m.a[k].apply) {
                            const float4 b = bb[j];
                            r.x = fmaf(b.x, gwk[j], r.x); r.y = fmaf(b.y, gwk[j], r.y);
                            r.z = fmaf(b.z, gwk[j], r.z); r.w = fmaf(b.w, gwk[j], r.w);
                        }
                        if (rg == 0) ssp[k] = gr_ssp4_locked(r, GR_SSP_X_FIRST && T == 2);
                        *reinterpret_cast<float4*>(&xs[k][4 * t]) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
                    }
                }
            }
        }
        if (rg == 0) {
            const float v = tsum<P>(ssp, lane);
            if (owner) red[warp][tk] = v;
        }
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += red[w][t];
        ssg[t * Q8_NKC + kc] = s;
    }
    if (nrows == 0) return;

    auto compute_row = [&](int r_idx, const uint32_t* qr, const float* dqr) {
        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int s = 0; s < Q8_SPB; ++s) {
            const int v = 32 * (4 * s + bl) + 4 * sub;
            float4 w;
            if (inj_bf16) {
                const uint2 b = *reinterpret_cast<const uint2*>(m.a[0].w_inject + (size_t) row0 * D + (size_t) kc * Q8_KC + v);
                w = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
            } else {
                w = q8_four(qr[s], dqr[s]);
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float4 x = *reinterpret_cast<const float4*>(&xs[k][v]);
                acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
            }
        }
        const int prow = inj ? LR + warp : row0 + r_idx;
        const float v = tsum<P>(acc, lane);
        if (owner) part[((size_t) tk * Q8_NKC + kc) * PR + prow] = v;
    };

    if constexpr (!STREAM_W) {
        compute_row(0, q_pf, dq_pf);
    } else {
#pragma unroll 1
        for (int r = 0; r < RPW; ++r) {
            if (r >= nrows) break;
            uint32_t qs[Q8_SPB];
            float dqs[Q8_SPB];
            if (!inj_bf16) load_row_q8(r, qs, dqs);
            compute_row(r, qs, dqs);
        }
    }
}
#endif

template <int T, int RPW = Q8_RPW, bool STREAM_LOAD = true>
__global__ void __launch_bounds__(THREADS, 2) gr_down_q8_sm70_kernel(GrMulti m, float* __restrict__ part,
                                                                      float* __restrict__ ssg) {
    constexpr int P = pow2_ceil(T);
    constexpr int RG_ = LR / (WARPS * RPW);
    __shared__ __align__(16) float xs[T][Q8_KC];
    __shared__ float red[WARPS][T];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / Q8_CPS;
    const bool inj = rg == RG_;
    const bool inj_bf16 = inj && m.a[0].q8_inject == nullptr;
    const int nrows = inj ? (((m.a[0].q8_inject != nullptr || m.a[0].w_inject != nullptr) && warp < HC) ? 1 : 0) : RPW;
    const int row0 = inj ? warp : (rg * WARPS + warp) * RPW;
    const uint8_t* wb = inj ? m.a[0].q8_inject : m.a[0].q8_down;
    const int sub = lane & 7, bl = lane >> 3;
    const int tk = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(tk) && tk < T;
    uint32_t q_pre[STREAM_LOAD ? 1 : RPW][STREAM_LOAD ? 1 : Q8_SPB];
    float dq_pre[STREAM_LOAD ? 1 : RPW][STREAM_LOAD ? 1 : Q8_SPB];
    if constexpr (!STREAM_LOAD) {
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            if (r >= nrows || inj_bf16) break;
            const uint8_t* row = wb + (size_t) (row0 + r) * (D / 32) * Q8B + (size_t) kc * (Q8_KC / 32) * Q8B;
#pragma unroll
            for (int s = 0; s < Q8_SPB; ++s) {
                const uint8_t* blk = row + (4 * s + bl) * Q8B;
                dq_pre[r][s] = q8_half(q8_ld16(blk));
                q_pre[r][s] = q8_ld16(blk + 2 + 4 * sub) | q8_ld16(blk + 4 + 4 * sub) << 16;
            }
        }
    }
    float ssp[P];
#pragma unroll
    for (int k = 0; k < P; ++k) ssp[k] = 0.0f;
#pragma unroll
    for (int k = 0; k < T; ++k) {
        const FusedGrArgs& a = m.a[k];
        const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
        for (int i = t; i < Q8_KC / 4; i += THREADS) {
            const int col = kc * Q8_KC + 4 * i;
            float4 r = *reinterpret_cast<const float4*>(a.R + col);
            if (a.apply) {
                const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + (col - c * N));
                r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
                r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
            }
            const float4 g = *reinterpret_cast<const float4*>(a.w_norm + col);
#if STRATA_GR_FAST_SSP_LOCKED
            ssp[k] += gr_ssp4_locked(r);
#else
            ssp[k] += gr_ssp4_released(r);
#endif
            *reinterpret_cast<float4*>(&xs[k][4 * i]) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
        }
    }
    {
        const float v = tsum<P>(ssp, lane);
        if (owner) red[warp][tk] = v;
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += red[w][t];
        ssg[t * Q8_NKC + kc] = s;
    }
    if (nrows == 0) return;
#pragma unroll 1
    for (int r = 0; r < RPW; ++r) {
        if (r >= nrows) break;
        uint32_t qs[STREAM_LOAD ? Q8_SPB : 1];
        float dqs[STREAM_LOAD ? Q8_SPB : 1];
        if constexpr (STREAM_LOAD) {
            if (!inj_bf16) {
                const uint8_t* row = wb + (size_t) (row0 + r) * (D / 32) * Q8B + (size_t) kc * (Q8_KC / 32) * Q8B;
#pragma unroll
                for (int s = 0; s < Q8_SPB; ++s) {
                    const uint8_t* blk = row + (4 * s + bl) * Q8B;
                    dqs[s] = q8_half(q8_ld16(blk));
                    qs[s] = q8_ld16(blk + 2 + 4 * sub) | q8_ld16(blk + 4 + 4 * sub) << 16;
                }
            }
        }
        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int s = 0; s < Q8_SPB; ++s) {
            const int v = 32 * (4 * s + bl) + 4 * sub;
            float4 w;
            if (inj_bf16) {
                const uint2 b = *reinterpret_cast<const uint2*>(m.a[0].w_inject + (size_t) row0 * D + (size_t) kc * Q8_KC + v);
                w = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
            } else if constexpr (STREAM_LOAD) {
                w = q8_four(qs[s], dqs[s]);
            } else {
                w = q8_four(q_pre[r][s], dq_pre[r][s]);
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float4 x = *reinterpret_cast<const float4*>(&xs[k][v]);
                acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
            }
        }
        const int prow = inj ? LR + warp : row0 + r;
        const float v = tsum<P>(acc, lane);
        if (owner) part[((size_t) tk * Q8_NKC + kc) * PR + prow] = v;
    }
}

template <int T, bool PF = false>
__global__ void __launch_bounds__(THREADS) gr_up_q8_fast_kernel(GrMulti m, const float* __restrict__ part,
                                                                const float* __restrict__ ssg) {
    constexpr int P = pow2_ceil(T);
    constexpr int RPW8 = HC * UPM_COLS / WARPS;
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float rsS[T][HC];
    __shared__ float g[T][HC][UPM_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UPM_COLS;
    const int tk = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(tk) && tk < T;
    // PF: every row's weights in registers before the part / lo phase (its latency hides the weight read)
    uint32_t pq[PF ? RPW8 : 1][Q8_UPS];
    float pd[PF ? RPW8 : 1][Q8_UPS];
    if constexpr (PF) {
#pragma unroll
        for (int qq = 0; qq < RPW8; ++qq) {
            const int r = warp + qq * WARPS;
            const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
            const uint8_t* row = m.a[0].q8_up + (size_t) i * (LR / 32) * Q8B;
#pragma unroll
            for (int s = 0; s < Q8_UPS; ++s) {
                const int v = 4 * lane + 128 * s;
                if (v < LR) {
                    const uint8_t* blk = row + (v >> 5) * Q8B;
                    pq[qq][s] = q8_ld16(blk + 2 + (v & 31)) | q8_ld16(blk + 4 + (v & 31)) << 16;
                    pd[qq][s] = q8_half(q8_ld16(blk));
                } else {
                    pq[qq][s] = 0u; pd[qq][s] = 0.0f;
                }
            }
        }
    }
    if (t < T * HC) {
        const int k = t / HC, c = t - k * HC;
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + c * Q8_CPS + j];
        const float r = rsqrtf(ss / (float) N + m.a[k].eps);
        rsS[k][c] = r;
        if (blockIdx.x == 0) m.a[k].rs[c] = r;
    }
    __syncthreads();
    for (int i = t; i < T * PR; i += THREADS) {
        const int k = i / PR, r = i - k * PR;
        if (r >= LR && (blockIdx.x != 0 || (m.a[k].w_inject == nullptr && m.a[k].q8_inject == nullptr))) continue;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
            sum = fmaf(rsS[k][c], p, sum);
        }
        if (r < LR) {
            const float x = sum / (float) HC;
            lo[k][r] = x / (1.0f + __expf(-x));
        } else {
            m.a[k].inject_out[r - LR] = sum;
        }
    }
    __syncthreads();
#pragma unroll(PF ? RPW8 : 2)
    for (int qq = 0; qq < RPW8; ++qq) {
        const int r = warp + qq * WARPS;
        const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
        const uint8_t* row = m.a[0].q8_up + (size_t) i * (LR / 32) * Q8B;
        float4 w[Q8_UPS];
#pragma unroll
        for (int s = 0; s < Q8_UPS; ++s) {
            const int v = 4 * lane + 128 * s;
            if (PF) {
                w[s] = v < LR ? q8_four(pq[PF ? qq : 0][s], pd[PF ? qq : 0][s]) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            } else if (v < LR) {
                const uint8_t* blk = row + (v >> 5) * Q8B;
                w[s] = q8_four(q8_ld16(blk + 2 + (v & 31)) | q8_ld16(blk + 4 + (v & 31)) << 16, q8_half(q8_ld16(blk)));
            } else {
                w[s] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        float rv = 0.0f, wn = 0.0f, bo = 0.0f, ip = 0.0f;
        bool apply = false;
        if (owner) {
            const FusedGrArgs& a = m.a[tk];
            rv = a.R[i];
            wn = a.w_norm[i];
            apply = a.apply;
            if (apply) { bo = a.bo_prev[d0 + dd]; ip = a.inj_prev[c]; }
        }
        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int k = 0; k < T; ++k) {
#pragma unroll
            for (int s = 0; s < Q8_UPS; ++s) {
                const int v = 4 * lane + 128 * s;
                if (v < LR) {
                    const float4 x = *reinterpret_cast<const float4*>(&lo[k][v]);
                    acc[k] = fmaf(w[s].x, x.x, acc[k]); acc[k] = fmaf(w[s].y, x.y, acc[k]);
                    acc[k] = fmaf(w[s].z, x.z, acc[k]); acc[k] = fmaf(w[s].w, x.w, acc[k]);
                }
            }
        }
        const float mine = tsum<P>(acc, lane);
        if (owner) {
            if (apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                m.a[tk].R_out[i] = rv;
            }
            const float x = rv * wn * rsS[tk][c];
            g[tk][c][dd] = x * sigmoidf_(mine);
        }
    }
    __syncthreads();
    for (int i = t; i < T * UPM_COLS; i += THREADS) {
        const int k = i / UPM_COLS, col = i - k * UPM_COLS;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) sum += g[k][c][col];
        m.a[k].mixed[d0 + col] = sum / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail(m, d0);   // S26 STRATA_QFUSE
}

template <int T>
__global__ void __launch_bounds__(THREADS) gr_mid_q8_kernel(GrMulti m, const float* __restrict__ part,
                                                            const float* __restrict__ ssg) {
    const int t = threadIdx.x, k = blockIdx.x;
    __shared__ float rsS[HC];
    if (t < HC) {
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + t * Q8_CPS + j];
        const float r = rsqrtf(ss / (float) N + m.a[k].eps);
        rsS[t] = r;
        m.a[k].rs[t] = r;
    }
    __syncthreads();
    for (int r = t; r < PR; r += THREADS) {
        if (r >= LR && m.a[k].w_inject == nullptr && m.a[k].q8_inject == nullptr) continue;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
            sum = fmaf(rsS[c], p, sum);
        }
        if (r < LR) {
            const float x = sum / (float) HC;
            m.a[k].lo[r] = x / (1.0f + __expf(-x));
        } else {
            m.a[k].inject_out[r - LR] = sum;
        }
    }
}

template <int T, int UCOLS>
__global__ void __launch_bounds__(THREADS, (T <= 4) ? 4 : ((UCOLS >= 16 && T >= 8) ? 2 : 3)) gr_up_q8_split_kernel(GrMulti m) {
    constexpr int P = pow2_ceil(T);
    constexpr int RPW_U = HC * UCOLS / WARPS;
    static_assert((HC * UCOLS) % WARPS == 0 && RPW_U >= 1, "up_split geometry");
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float rsS[T][HC];
    __shared__ float g[T][HC][UCOLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UCOLS;
    const int tk = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(tk) && tk < T;
    if (t < T * HC) {
        const int k = t / HC, c = t - k * HC;
        rsS[k][c] = m.a[k].rs[c];
    }
    for (int i = t; i < T * LR; i += THREADS) {
        const int k = i / LR, r = i - k * LR;
        lo[k][r] = m.a[k].lo[r];
    }
    __syncthreads();
#pragma unroll 1
    for (int qq = 0; qq < RPW_U; ++qq) {
        const int r = warp + qq * WARPS;
        const int c = r / UCOLS, dd = r - c * UCOLS, i = c * N + d0 + dd;
        const uint8_t* row = m.a[0].q8_up + (size_t) i * (LR / 32) * Q8B;
        float4 w[Q8_UPS];
#pragma unroll
        for (int s = 0; s < Q8_UPS; ++s) {
            const int v = 4 * lane + 128 * s;
            if (v < LR) {
                const uint8_t* blk = row + (v >> 5) * Q8B;
                w[s] = q8_four(q8_ld16(blk + 2 + (v & 31)) | q8_ld16(blk + 4 + (v & 31)) << 16, q8_half(q8_ld16(blk)));
            } else {
                w[s] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        float rv = 0.0f, wn = 0.0f, bo = 0.0f, ip = 0.0f;
        bool apply = false;
        if (owner) {
            const FusedGrArgs& a = m.a[tk];
            rv = a.R[i];
            wn = a.w_norm[i];
            apply = a.apply;
            if (apply) { bo = a.bo_prev[d0 + dd]; ip = a.inj_prev[c]; }
        }
        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int k = 0; k < T; ++k) {
#pragma unroll
            for (int s = 0; s < Q8_UPS; ++s) {
                const int v = 4 * lane + 128 * s;
                if (v < LR) {
                    const float4 x = *reinterpret_cast<const float4*>(&lo[k][v]);
                    acc[k] = fmaf(w[s].x, x.x, acc[k]); acc[k] = fmaf(w[s].y, x.y, acc[k]);
                    acc[k] = fmaf(w[s].z, x.z, acc[k]); acc[k] = fmaf(w[s].w, x.w, acc[k]);
                }
            }
        }
        const float mine = tsum<P>(acc, lane);
        if (owner) {
            if (apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                m.a[tk].R_out[i] = rv;
            }
            const float x = rv * wn * rsS[tk][c];
            g[tk][c][dd] = x * sigmoidf_(mine);
        }
    }
    __syncthreads();
    for (int i = t; i < T * UCOLS; i += THREADS) {
        const int k = i / UCOLS, col = i - k * UCOLS;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) sum += g[k][c][col];
        m.a[k].mixed[d0 + col] = sum / (float) HC;
    }
    if constexpr (UCOLS == UPM_COLS) {
        if (m.a[0].q8_mixed != nullptr) gr_q8_tail(m, d0);
    }
}

#if !defined(__HIPCC__)
static_assert(((D / 32) * Q8B) % 4 == 0 && ((Q8_KC / 32) * Q8B) % 4 == 0 && ((LR / 32) * Q8B) % 4 == 0,
              "q8 row/chunk 4B alignment");

// Coalesced warp-wide load of nblocks (2 or 4) Q8_0 blocks via 32-bit __ldg + __shfl_sync (nblocks*34B).
__device__ __forceinline__ void q8_load4blocks_warp(const uint8_t* base, int lane, int nblocks,
                                                    uint32_t& q_out, float& d_out) {
    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(base);
    const int nwords = (nblocks * Q8B) >> 2;  // nblocks=4 -> 34 words, nblocks=2 -> 17 words
    const uint32_t w_lo = (lane < nwords) ? __ldg(p32 + lane) : 0u;
    const uint32_t w_hi = (lane + 32 < nwords) ? __ldg(p32 + 32 + lane) : 0u;
    const int bl = lane >> 3, sub = lane & 7;
    const int dw_idx = (bl * 17) >> 1;
    const uint32_t dw = __shfl_sync(0xffffffffu, w_lo, dw_idx);
    const int w0_idx = ((bl * 17 + 1) >> 1) + sub;
    const uint32_t a = __shfl_sync(0xffffffffu, w_lo, w0_idx & 31);
    const uint32_t ah = __shfl_sync(0xffffffffu, w_hi, w0_idx & 31);
    const uint32_t b = __shfl_sync(0xffffffffu, w_lo, (w0_idx + 1) & 31);
    if (bl < nblocks) {
        d_out = q8_half((dw >> ((bl & 1) << 4)) & 0xffffu);
        if ((bl & 1) == 0) {
            q_out = __funnelshift_r(a, b, 16);
        } else {
            q_out = (w0_idx < 32) ? a : ah;
        }
    } else {
        d_out = 0.0f;
        q_out = 0u;
    }
}

template <int T, int RPW = Q8_RPW>
__global__ void __launch_bounds__(THREADS, (T <= 4) ? 4 : 3) gr_down_q8_sm70_v2_kernel(GrMulti m, float* __restrict__ part,
                                                                                          float* __restrict__ ssg) {
    constexpr int P = pow2_ceil(T);
    constexpr int RG_ = LR / (WARPS * RPW);
    __shared__ __align__(16) float xs[T][Q8_KC];
    __shared__ float red[WARPS][T];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / Q8_CPS;
    const bool inj = rg == RG_;
    const bool inj_bf16 = inj && m.a[0].q8_inject == nullptr;
    const int nrows = inj ? (((m.a[0].q8_inject != nullptr || m.a[0].w_inject != nullptr) && warp < HC) ? 1 : 0) : RPW;
    const int row0 = inj ? warp : (rg * WARPS + warp) * RPW;
    const uint8_t* wb = inj ? m.a[0].q8_inject : m.a[0].q8_down;
    const int sub = lane & 7, bl = lane >> 3;
    const int tk = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(tk) && tk < T;
    static_assert(Q8_KC / 4 <= THREADS, "single-pass staging");
    float ssp[P];
#pragma unroll
    for (int k = 0; k < P; ++k) ssp[k] = 0.0f;
    if (t < Q8_KC / 4) {
        const int col = kc * Q8_KC + 4 * t;
        const float4 g = __ldg(reinterpret_cast<const float4*>(m.a[0].w_norm + col));
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const FusedGrArgs& a = m.a[k];
            const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
            float4 r = *reinterpret_cast<const float4*>(a.R + col);
            if (a.apply) {
                const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + (col - c * N));
                r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
                r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
            }
#if STRATA_GR_FAST_SSP_LOCKED
            ssp[k] += gr_ssp4_locked(r);
#else
            ssp[k] += gr_ssp4_released(r);
#endif
            *reinterpret_cast<float4*>(&xs[k][4 * t]) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
        }
    }
    {
        const float v = tsum<P>(ssp, lane);
        if (owner) red[warp][tk] = v;
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += red[w][t];
        ssg[t * Q8_NKC + kc] = s;
    }
    if (nrows == 0) return;
#pragma unroll 1
    for (int r = 0; r < RPW; ++r) {
        if (r >= nrows) break;
        uint32_t qs[Q8_SPB];
        float dqs[Q8_SPB];
        if (!inj_bf16) {
            const uint8_t* row = wb + (size_t) (row0 + r) * (D / 32) * Q8B + (size_t) kc * (Q8_KC / 32) * Q8B;
#pragma unroll
            for (int s = 0; s < Q8_SPB; ++s) {
                q8_load4blocks_warp(row + (size_t) (4 * s) * Q8B, lane, 4, qs[s], dqs[s]);
            }
        }
        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int s = 0; s < Q8_SPB; ++s) {
            const int v = 32 * (4 * s + bl) + 4 * sub;
            float4 w;
            if (inj_bf16) {
                const uint2 b = *reinterpret_cast<const uint2*>(m.a[0].w_inject + (size_t) row0 * D + (size_t) kc * Q8_KC + v);
                w = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
            } else {
                w = q8_four(qs[s], dqs[s]);
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float4 x = *reinterpret_cast<const float4*>(&xs[k][v]);
                acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
            }
        }
        const int prow = inj ? LR + warp : row0 + r;
        const float v = tsum<P>(acc, lane);
        if (owner) part[((size_t) tk * Q8_NKC + kc) * PR + prow] = v;
    }
}

template <int T, int UCOLS>
__global__ void __launch_bounds__(THREADS, (T <= 4) ? 4 : 3) gr_up_q8_split_v2_kernel(GrMulti m) {
    constexpr int P = pow2_ceil(T);
    constexpr int RPW_U = HC * UCOLS / WARPS;
    static_assert((HC * UCOLS) % WARPS == 0 && RPW_U >= 1 && (LR % 4) == 0 && (LR / 4) <= THREADS && (T * UCOLS) <= THREADS,
                  "up_split_v2 geometry");
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float rsS[T][HC];
    __shared__ float g[T][HC][UCOLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UCOLS;
    const int tk = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(tk) && tk < T;
    if (t < T * HC) {
        const int k = t / HC, c = t - k * HC;
        rsS[k][c] = m.a[k].rs[c];
    }
    if (t < LR / 4) {
#pragma unroll
        for (int k = 0; k < T; ++k) {
            *reinterpret_cast<float4*>(&lo[k][4 * t]) = *reinterpret_cast<const float4*>(m.a[k].lo + 4 * t);
        }
    }
    __syncthreads();
#pragma unroll 1
    for (int qq = 0; qq < RPW_U; ++qq) {
        const int r = warp + qq * WARPS;
        const int c = r / UCOLS, dd = r - c * UCOLS, i = c * N + d0 + dd;
        const uint8_t* row = m.a[0].q8_up + (size_t) i * (LR / 32) * Q8B;
        uint32_t qs[Q8_UPS];
        float dqs[Q8_UPS];
#pragma unroll
        for (int s = 0; s < Q8_UPS; ++s) {
            const int rem = (LR / 32) - 4 * s;
            const int nb = rem >= 4 ? 4 : rem;
            if (nb >= 2 && (nb & 1) == 0) {
                q8_load4blocks_warp(row + (size_t) (4 * s) * Q8B, lane, nb, qs[s], dqs[s]);
            } else {
                const int v = 4 * lane + 128 * s;
                if (v < LR) {
                    const uint8_t* blk = row + (v >> 5) * Q8B;
                    dqs[s] = q8_half(q8_ld16(blk));
                    qs[s] = q8_ld16(blk + 2 + (v & 31)) | q8_ld16(blk + 4 + (v & 31)) << 16;
                } else {
                    dqs[s] = 0.0f;
                    qs[s] = 0u;
                }
            }
        }
        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int s = 0; s < Q8_UPS; ++s) {
            const int v = 4 * lane + 128 * s;
            if (v < LR) {
                const float4 w = q8_four(qs[s], dqs[s]);
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const float4 x = *reinterpret_cast<const float4*>(&lo[k][v]);
                    acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                    acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
                }
            }
        }
        const float mine = tsum<P>(acc, lane);
        if (owner) g[tk][c][dd] = sigmoidf_(mine);
    }
    __syncthreads();
    if (t < T * UCOLS) {
        const int k = t / UCOLS, col = t - k * UCOLS;
        const FusedGrArgs& a = m.a[k];
        const bool apply = a.apply;
        const float bo = apply ? a.bo_prev[d0 + col] : 0.0f;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            const int i = c * N + d0 + col;
            float rv = a.R[i];
            if (apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC), rv);
                a.R_out[i] = rv;
            }
            const float x = __fmul_rn(__fmul_rn(rv, a.w_norm[i]), rsS[k][c]);
            sum = __fadd_rn(sum, __fmul_rn(x, g[k][c][col]));
        }
        a.mixed[d0 + col] = sum / (float) HC;
    }
    if constexpr (UCOLS == UPM_COLS) {
        if (m.a[0].q8_mixed != nullptr) gr_q8_tail(m, d0);
    }
}

template <int T> void configure_q8_sm70_carveout_t() {
    (void) cudaFuncSetAttribute(gr_down_q8_sm70_kernel<T, 4, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void) cudaFuncSetAttribute(gr_down_q8_sm70_v2_kernel<T, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void) cudaFuncSetAttribute(gr_up_q8_split_kernel<T, 16>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void) cudaFuncSetAttribute(gr_up_q8_split_v2_kernel<T, 16>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void) cudaFuncSetAttribute(gr_up_q8_split_kernel<T, 8>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void) cudaFuncSetAttribute(gr_up_q8_split_kernel<T, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void) cudaFuncSetAttribute(gr_up_q8_split_kernel<T, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
}
void configure_q8_sm70_carveout() {
    configure_q8_sm70_carveout_t<1>();
    configure_q8_sm70_carveout_t<2>();
    configure_q8_sm70_carveout_t<3>();
    configure_q8_sm70_carveout_t<4>();
    configure_q8_sm70_carveout_t<5>();
    configure_q8_sm70_carveout_t<6>();
    configure_q8_sm70_carveout_t<7>();
    configure_q8_sm70_carveout_t<8>();
    (void) cudaGetLastError();
}
#endif

// Clean-room MIT sm_80+ INT8 Tensor Core Q8_0 hyper-connection read (STRATA_HC_Q8_TC, default ON on sm_80+ CUDA when
// STRATA_HC_Q8=1; =0 disables). Quantizes the block's smem activations to int8 + per-32 FP32 scale on the fly and runs
// mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 across all T<=8 tokens simultaneously (zero spills, 6-15 KB smem).
#if !defined(__HIPCC__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
#define STRATA_GR_Q8_TC_SM80 1
#else
#define STRATA_GR_Q8_TC_SM80 0
#endif

#if STRATA_GR_Q8_TC_SM80
__device__ __forceinline__ void gr_mma_s8_m16n8k32(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                   uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void gr_mma_bf16_m16n8k16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                     uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t gr_f32x2_to_bf16x2(float f0, float f1) {
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(f0), "f"(f1));
    return out;
}

__device__ __forceinline__ uint32_t gr_i8x2_to_bf16x2(int8_t v0, int8_t v1) {
    return gr_f32x2_to_bf16x2((float) v0, (float) v1);
}
#endif

#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
__device__ __forceinline__ void gr_cl_arrive() {
    asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void gr_cl_wait() {
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
__device__ __forceinline__ unsigned gr_cl_rank() {
    unsigned r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
    return r;
}
template <typename U>
__device__ __forceinline__ U* gr_cl_map(U* p, unsigned rank) {
    uint64_t o;
    asm volatile("mapa.u64 %0, %1, %2;\n" : "=l"(o) : "l"((uint64_t) p), "r"(rank));
    return reinterpret_cast<U*>(o);
}
#endif

// Clean-room MIT sm_80+ BF16 Tensor Core Q8_0 hyper-connection read (STRATA_HC_Q8_BF16TC, default ON on sm_80+ CUDA
// when STRATA_HC_Q8=1; =0 disables). Every int8 weight in [-128..127] is bit-exact in BF16 (8-bit significand), and
// BF16 activations preserve full FP32 exponent range (zero outlier clipping on R*w_norm and 320-dim SiLU(lo)).
// Coalesced warp-wide weight loads into smem + mma.m16n8k16.f32.bf16.bf16.f32 across all T<=8 tokens simultaneously.
template <int T>
__global__ void __launch_bounds__(THREADS) gr_down_q8_bf16tc_kernel(GrMulti m, float* __restrict__ part,
                                                                    float* __restrict__ ssg) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int NB = Q8_KC / 32;            // 20 Q8_0 blocks for Flash-Next (640 cols)
    constexpr int ROW_BYTES = NB * Q8B;       // 680 bytes per row chunk (multiple of 4)
    constexpr int ROW_U32 = ROW_BYTES / 4;    // 170 uint32s per row chunk
    constexpr int TC_RG = LR / 32;            // 10 row groups of 32 rows (+1 inject group)
    __shared__ alignas(16) uint16_t xs_bf[8][Q8_KC];     // 10,240 B (BF16 activations, full FP32 exponent range)
    __shared__ float red_b[8][NB];                       //    640 B (deterministic ssp per block)
    __shared__ alignas(16) uint32_t s_w[16][ROW_U32];    // 10,880 B (16 rows x 680 B, 100% coalesced load)
    __shared__ float p_acc[WARPS][8][16];                //  4,096 B (total ~26 KB -> 3-4 CTAs/SM!)

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / Q8_CPS;
    const bool inj = (rg == TC_RG);

    for (int kb = warp; kb < T * NB; kb += WARPS) {
        const int k = kb / NB;
        const int b = kb - k * NB;
        const FusedGrArgs& a = m.a[k];
        const int col = kc * Q8_KC + b * 32 + lane;
        float r = a.R[col];
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC);
            r = fmaf(a.bo_prev[col - c * N], gw, r);
        }
        const float ss_blk = warp_sum(r * r);
        if (rg == 0 && lane == 0) red_b[k][b] = ss_blk;
        const float xv = r * a.w_norm[col];
        xs_bf[k][b * 32 + lane] = __bfloat16_as_ushort(__float2bfloat16_rn(xv));
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
#pragma unroll
        for (int b = 0; b < NB; ++b) s += red_b[t][b];
        ssg[t * Q8_NKC + kc] = s;
    }

    if (inj) {
        const bool have_inj = (m.a[0].q8_inject != nullptr || m.a[0].w_inject != nullptr);
        if (!have_inj || warp >= HC) return;
        const bool inj_bf16 = (m.a[0].q8_inject == nullptr);
        const int r = warp;
        float acc[T];
#pragma unroll
        for (int k = 0; k < T; ++k) acc[k] = 0.0f;
        if (inj_bf16) {
            const uint16_t* wr = m.a[0].w_inject + (size_t) r * D + (size_t) kc * Q8_KC;
            for (int b = 0; b < NB; ++b) {
                const float wv = __uint_as_float((uint32_t) wr[b * 32 + lane] << 16);
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const float xv = __uint_as_float((uint32_t) xs_bf[k][b * 32 + lane] << 16);
                    acc[k] = fmaf(wv, xv, acc[k]);
                }
            }
        } else {
            const uint8_t* wr = m.a[0].q8_inject + (size_t) r * (D / 32) * Q8B + (size_t) kc * ROW_BYTES;
            for (int b = 0; b < NB; ++b) {
                const uint8_t* blk = wr + b * Q8B;
                const float dw = q8_half(q8_ld16(blk));
                const float wv = dw * (float) (int8_t) blk[2 + lane];
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const float xv = __uint_as_float((uint32_t) xs_bf[k][b * 32 + lane] << 16);
                    acc[k] = fmaf(wv, xv, acc[k]);
                }
            }
        }
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float v = warp_sum(acc[k]);
            if (lane == 0) part[((size_t) k * Q8_NKC + kc) * PR + LR + r] = v;
        }
        return;
    }

    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;
    const size_t row_stride = (size_t) (D / 32) * Q8B;
    const uint8_t* base_w = m.a[0].q8_down + (size_t) kc * ROW_BYTES;
    const int b_start = (warp * NB) / WARPS;
    const int b_end = ((warp + 1) * NB) / WARPS;

#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int r_base = rg * 32 + half * 16;
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int lr = warp * 2 + rr;
            const uint8_t* src = base_w + (size_t) (r_base + lr) * row_stride;
            for (int u = lane; u < ROW_U32; u += 32) {
                const uint8_t* p = src + u * 4;
                s_w[lr][u] = (uint32_t) __ldg(reinterpret_cast<const uint16_t*>(p)) |
                             ((uint32_t) __ldg(reinterpret_cast<const uint16_t*>(p + 2)) << 16);
            }
        }
        __syncthreads();

        const uint8_t* w0 = reinterpret_cast<const uint8_t*>(s_w[g]);
        const uint8_t* w1 = reinterpret_cast<const uint8_t*>(s_w[8 + g]);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int b = b_start; b < b_end; ++b) {
            const uint8_t* blk0 = w0 + b * Q8B;
            const uint8_t* blk1 = w1 + b * Q8B;
            const float dw0 = q8_half(q8_smem_ld16(blk0));
            const float dw1 = q8_half(q8_smem_ld16(blk1));
            const int8_t* q0 = reinterpret_cast<const int8_t*>(blk0 + 2);
            const int8_t* q1 = reinterpret_cast<const int8_t*>(blk1 + 2);
            float db[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const int k0 = kh * 16 + 2 * tig;
                const uint32_t a0 = gr_i8x2_to_bf16x2(q0[k0], q0[k0 + 1]);
                const uint32_t a1 = gr_i8x2_to_bf16x2(q1[k0], q1[k0 + 1]);
                const uint32_t a2 = gr_i8x2_to_bf16x2(q0[k0 + 8], q0[k0 + 9]);
                const uint32_t a3 = gr_i8x2_to_bf16x2(q1[k0 + 8], q1[k0 + 9]);
                const uint32_t b0 = (g < T) ? *reinterpret_cast<const uint32_t*>(&xs_bf[g][b * 32 + k0]) : 0u;
                const uint32_t b1 = (g < T) ? *reinterpret_cast<const uint32_t*>(&xs_bf[g][b * 32 + k0 + 8]) : 0u;
                gr_mma_bf16_m16n8k16(db, a0, a1, a2, a3, b0, b1);
            }
            acc[0] = fmaf(dw0, db[0], acc[0]);
            acc[1] = fmaf(dw0, db[1], acc[1]);
            acc[2] = fmaf(dw1, db[2], acc[2]);
            acc[3] = fmaf(dw1, db[3], acc[3]);
        }
        if (t0 < T) { p_acc[warp][t0][g] = acc[0]; p_acc[warp][t0][8 + g] = acc[2]; }
        if (t1 < T) { p_acc[warp][t1][g] = acc[1]; p_acc[warp][t1][8 + g] = acc[3]; }
        __syncthreads();

        for (int idx = t; idx < T * 16; idx += THREADS) {
            const int tk = idx >> 4;
            const int lr = idx & 15;
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < WARPS; ++w) sum += p_acc[w][tk][lr];
            part[((size_t) tk * Q8_NKC + kc) * PR + r_base + lr] = sum;
        }
        __syncthreads();
    }
#else
    (void) m; (void) part; (void) ssg;
#endif
}

template <int T>
__global__ void __launch_bounds__(THREADS) gr_up_q8_bf16tc_kernel(GrMulti m, const float* __restrict__ part,
                                                                  const float* __restrict__ ssg) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int NB_UP = LR / 32;            // 10 Q8_0 blocks for LR=320
    constexpr int NB_HALF = NB_UP / 2;        // 5 Q8_0 blocks per warp
    constexpr int STREAM_BYTES = UPM_COLS * NB_UP * Q8B; // 16 * 340 = 5,440 contiguous bytes per stream
    constexpr int STREAM_U32 = STREAM_BYTES / 4;         // 1,360 uint32s per stream
    __shared__ alignas(16) uint16_t lo_bf[8][LR];        //  5,120 B (BF16 SiLU(lo), exact FP32 exponent range!)
    __shared__ uint16_t s_i8_bf16[256];                  //    512 B (bit-exact int8 -> bf16 LUT, zero I2F/CVT in loop!)
    __shared__ float rsS[T][HC];
    __shared__ float g_out[T][HC][UPM_COLS];
    __shared__ float p1[HC][8][UPM_COLS];
    __shared__ alignas(16) uint32_t s_w[HC][STREAM_U32]; // 21,760 B (4 streams x 5,440 B coalesced)

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UPM_COLS;

    // Every thread initializes 1 entry of the exact int8 -> bf16 lookup table (256 threads = 256 entries, 1 cycle!).
    s_i8_bf16[t] = __bfloat16_as_ushort(__float2bfloat16_rn((float) (int8_t) t));

    if (t < T * HC) {
        const int k = t / HC, c = t - k * HC;
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + c * Q8_CPS + j];
        const float r = rsqrtf(ss / (float) N + m.a[k].eps);
        rsS[k][c] = r;
        if (blockIdx.x == 0) m.a[k].rs[c] = r;
    }
    __syncthreads();
    for (int i = t; i < T * PR; i += THREADS) {
        const int k = i / PR, r = i - k * PR;
        if (r >= LR && (blockIdx.x != 0 || (m.a[k].w_inject == nullptr && m.a[k].q8_inject == nullptr))) continue;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
            sum = fmaf(rsS[k][c], p, sum);
        }
        if (r < LR) {
            const float x = sum / (float) HC;
            const float s = x / (1.0f + __expf(-x));
            lo_bf[k][r] = __bfloat16_as_ushort(__float2bfloat16_rn(s));
        } else {
            m.a[k].inject_out[r - LR] = sum;
        }
    }

    const int c = warp & 3;
    const int kh = warp >> 2;
    {
        const uint8_t* src = m.a[0].q8_up + (size_t) (c * N + d0) * NB_UP * Q8B;
        for (int u = kh * 32 + lane; u < STREAM_U32; u += 64) {
            const uint8_t* p = src + u * 4;
            s_w[c][u] = (uint32_t) __ldg(reinterpret_cast<const uint16_t*>(p)) |
                        ((uint32_t) __ldg(reinterpret_cast<const uint16_t*>(p + 2)) << 16);
        }
    }
    __syncthreads();

    const int g = lane >> 2;
    const int tig = lane & 3;
    const int r0 = c * N + d0 + g;
    const int r1 = r0 + 8;
    const uint8_t* sw_base = reinterpret_cast<const uint8_t*>(s_w[c]);
    const uint8_t* w0 = sw_base + (size_t) g * NB_UP * Q8B;
    const uint8_t* w1 = sw_base + (size_t) (8 + g) * NB_UP * Q8B;

    const int b_start = kh * NB_HALF;
    const int b_end = (kh == 0) ? NB_HALF : NB_UP;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;

#pragma unroll
    for (int b = b_start; b < b_end; ++b) {
        const uint8_t* blk0 = w0 + b * Q8B;
        const uint8_t* blk1 = w1 + b * Q8B;
        const float dw0 = q8_half(q8_smem_ld16(blk0));
        const float dw1 = q8_half(q8_smem_ld16(blk1));
        const int8_t* q0 = reinterpret_cast<const int8_t*>(blk0 + 2);
        const int8_t* q1 = reinterpret_cast<const int8_t*>(blk1 + 2);
        float db[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k2 = 0; k2 < 2; ++k2) {
            const int k0 = k2 * 16 + 2 * tig;
            const uint32_t a0 = (uint32_t) s_i8_bf16[(uint8_t) q0[k0]] |
                                ((uint32_t) s_i8_bf16[(uint8_t) q0[k0 + 1]] << 16);
            const uint32_t a1 = (uint32_t) s_i8_bf16[(uint8_t) q1[k0]] |
                                ((uint32_t) s_i8_bf16[(uint8_t) q1[k0 + 1]] << 16);
            const uint32_t a2 = (uint32_t) s_i8_bf16[(uint8_t) q0[k0 + 8]] |
                                ((uint32_t) s_i8_bf16[(uint8_t) q0[k0 + 9]] << 16);
            const uint32_t a3 = (uint32_t) s_i8_bf16[(uint8_t) q1[k0 + 8]] |
                                ((uint32_t) s_i8_bf16[(uint8_t) q1[k0 + 9]] << 16);
            const uint32_t b0 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_bf[g][b * 32 + k0]) : 0u;
            const uint32_t b1 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_bf[g][b * 32 + k0 + 8]) : 0u;
            gr_mma_bf16_m16n8k16(db, a0, a1, a2, a3, b0, b1);
        }
        acc[0] = fmaf(dw0, db[0], acc[0]);
        acc[1] = fmaf(dw0, db[1], acc[1]);
        acc[2] = fmaf(dw1, db[2], acc[2]);
        acc[3] = fmaf(dw1, db[3], acc[3]);
    }

    if (kh == 1) {
        if (t0 < T) { p1[c][t0][g] = acc[0]; p1[c][t0][8 + g] = acc[2]; }
        if (t1 < T) { p1[c][t1][g] = acc[1]; p1[c][t1][8 + g] = acc[3]; }
    }
    __syncthreads();

    if (kh == 0) {
        const int ts[2] = {t0, t1};
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int tk = ts[s];
            if (tk >= T) continue;
            const FusedGrArgs& a = m.a[tk];
            const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
            const float rs = rsS[tk][c];
            float rv0 = a.R[r0];
            if (a.apply) {
                rv0 = fmaf(a.bo_prev[d0 + g], gw, rv0);
                a.R_out[r0] = rv0;
            }
            g_out[tk][c][g] = (rv0 * a.w_norm[r0] * rs) * sigmoidf_(acc[s] + p1[c][tk][g]);

            float rv1 = a.R[r1];
            if (a.apply) {
                rv1 = fmaf(a.bo_prev[d0 + 8 + g], gw, rv1);
                a.R_out[r1] = rv1;
            }
            g_out[tk][c][8 + g] = (rv1 * a.w_norm[r1] * rs) * sigmoidf_(acc[2 + s] + p1[c][tk][8 + g]);
        }
    }
    __syncthreads();

    for (int i = t; i < T * UPM_COLS; i += THREADS) {
        const int k = i / UPM_COLS, col = i - k * UPM_COLS;
        float sum = 0.0f;
#pragma unroll
        for (int sc = 0; sc < HC; ++sc) sum += g_out[k][sc][col];
        m.a[k].mixed[d0 + col] = sum / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail(m, d0);   // S26 STRATA_QFUSE
#else
    (void) m; (void) part; (void) ssg;
#endif
}

template <int T>
__global__ void __launch_bounds__(THREADS) gr_down_q8_tc_kernel(GrMulti m, float* __restrict__ part, float* __restrict__ ssg) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int NB = Q8_KC / 32;            // 20 Q8_0 blocks for Flash-Next (640 cols)
    constexpr int ROW_BYTES = NB * Q8B;       // 680 bytes per row chunk (multiple of 8!)
    constexpr int ROW_U2 = ROW_BYTES / 8;     // 85 uint2s per row chunk
    constexpr int TC_RG = LR / 16;            // 20 row groups of 16 rows (+1 inject group -> 336 CTAs!)
    __shared__ alignas(16) int8_t xs_q[8][Q8_KC];        //  5,120 B
    __shared__ float xs_d[8][NB];                        //    640 B
    __shared__ float red_b[8][NB];                       //    640 B (deterministic, zero-spill ssp per block)
    __shared__ alignas(16) uint2 s_w[16][ROW_U2];        // 10,880 B (16 rows x 680 B, 100% aligned uint2 load!)
    __shared__ float p_acc[WARPS][8][16];                //  4,096 B (total ~21.4 KB -> 4+ CTAs/SM!)

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / Q8_CPS;
    const bool inj = (rg == TC_RG);

    // All 8 warps (256 threads) cooperatively load R (+ pending write) * w_norm, accumulate ssp, and quantize into xs_q/xs_d.
    for (int kb = warp; kb < T * NB; kb += WARPS) {
        const int k = kb / NB;
        const int b = kb - k * NB;
        const FusedGrArgs& a = m.a[k];
        const int col = kc * Q8_KC + b * 32 + lane;
        float r = a.R[col];
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC);
            r = fmaf(a.bo_prev[col - c * N], gw, r);
        }
        const float ss_blk = warp_sum(r * r);
        if (rg == 0 && lane == 0) red_b[k][b] = ss_blk;
        const float xv = r * a.w_norm[col];
        float amax = fabsf(xv);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float dx = amax * (1.0f / 127.0f);
        const float inv = dx > 0.0f ? (1.0f / dx) : 0.0f;
        int qv = dx > 0.0f ? __float2int_rn(xv * inv) : 0;
        qv = max(-127, min(127, qv));
        xs_q[k][b * 32 + lane] = (int8_t) qv;
        if (lane == 0) xs_d[k][b] = dx;
    }

    const size_t row_stride = (size_t) (D / 32) * Q8B;
    const uint8_t* base_w = m.a[0].q8_down + (size_t) kc * ROW_BYTES;
    const int r_base = rg * 16;

    // Overlap 16-row coalesced uint2 weight loads with activation staging before the single sync!
    if (!inj) {
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int lr = warp * 2 + rr;
            const uint2* src2 = reinterpret_cast<const uint2*>(base_w + (size_t) (r_base + lr) * row_stride);
            for (int u = lane; u < ROW_U2; u += 32) s_w[lr][u] = __ldg(src2 + u);
        }
    }
    __syncthreads();

    if (rg == 0 && t < T) {
        float s = 0.0f;
#pragma unroll
        for (int b = 0; b < NB; ++b) s += red_b[t][b];
        ssg[t * Q8_NKC + kc] = s;
    }

    if (inj) {
        const bool have_inj = (m.a[0].q8_inject != nullptr || m.a[0].w_inject != nullptr);
        if (!have_inj || warp >= HC) return;
        const bool inj_bf16 = (m.a[0].q8_inject == nullptr);
        const int r = warp;
        float acc[T];
#pragma unroll
        for (int k = 0; k < T; ++k) acc[k] = 0.0f;
        if (inj_bf16) {
            const uint16_t* wr = m.a[0].w_inject + (size_t) r * D + (size_t) kc * Q8_KC;
            for (int b = 0; b < NB; ++b) {
                const float wv = __uint_as_float((uint32_t) wr[b * 32 + lane] << 16);
#pragma unroll
                for (int k = 0; k < T; ++k) acc[k] = fmaf(wv * xs_d[k][b], (float) xs_q[k][b * 32 + lane], acc[k]);
            }
        } else {
            const uint8_t* wr = m.a[0].q8_inject + (size_t) r * (D / 32) * Q8B + (size_t) kc * ROW_BYTES;
            for (int b = 0; b < NB; ++b) {
                const uint8_t* blk = wr + b * Q8B;
                const float dw = q8_half(q8_ld16(blk));
                const int wq = (int) (int8_t) blk[2 + lane];
#pragma unroll
                for (int k = 0; k < T; ++k) acc[k] = fmaf(dw * xs_d[k][b], (float) (wq * (int) xs_q[k][b * 32 + lane]), acc[k]);
            }
        }
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float v = warp_sum(acc[k]);
            if (lane == 0) part[((size_t) k * Q8_NKC + kc) * PR + LR + r] = v;
        }
        return;
    }

    // All 8 warps split the NB=20 Q8_0 blocks across 8 warps (2-3 MMAs per warp, single 16-row pass!).
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;
    const int b_start = (warp * NB) / WARPS;
    const int b_end = ((warp + 1) * NB) / WARPS;

    const uint8_t* w0 = reinterpret_cast<const uint8_t*>(s_w[g]);
    const uint8_t* w1 = reinterpret_cast<const uint8_t*>(s_w[8 + g]);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = b_start; b < b_end; ++b) {
        const uint8_t* blk0 = w0 + b * Q8B;
        const uint8_t* blk1 = w1 + b * Q8B;
        const float dw0 = q8_half(q8_smem_ld16(blk0));
        const float dw1 = q8_half(q8_smem_ld16(blk1));
        const uint32_t a0 = q8_smem_ld16(blk0 + 2 + tig * 4) | (q8_smem_ld16(blk0 + 4 + tig * 4) << 16);
        const uint32_t a2 = q8_smem_ld16(blk0 + 18 + tig * 4) | (q8_smem_ld16(blk0 + 20 + tig * 4) << 16);
        const uint32_t a1 = q8_smem_ld16(blk1 + 2 + tig * 4) | (q8_smem_ld16(blk1 + 4 + tig * 4) << 16);
        const uint32_t a3 = q8_smem_ld16(blk1 + 18 + tig * 4) | (q8_smem_ld16(blk1 + 20 + tig * 4) << 16);
        const uint32_t b0 = (g < T) ? *reinterpret_cast<const uint32_t*>(&xs_q[g][b * 32 + tig * 4]) : 0u;
        const uint32_t b1 = (g < T) ? *reinterpret_cast<const uint32_t*>(&xs_q[g][b * 32 + 16 + tig * 4]) : 0u;
        int32_t d[4] = {0, 0, 0, 0};
        gr_mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
        if (t0 < T) {
            const float dx0 = xs_d[t0][b];
            acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
            acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
        }
        if (t1 < T) {
            const float dx1 = xs_d[t1][b];
            acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
            acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
        }
    }
    if (t0 < T) { p_acc[warp][t0][g] = acc[0]; p_acc[warp][t0][8 + g] = acc[2]; }
    if (t1 < T) { p_acc[warp][t1][g] = acc[1]; p_acc[warp][t1][8 + g] = acc[3]; }
    __syncthreads();

    if (t < T * 16) {
        const int tk = t >> 4;
        const int lr = t & 15;
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) sum += p_acc[w][tk][lr];
        part[((size_t) tk * Q8_NKC + kc) * PR + r_base + lr] = sum;
    }
#else
    (void) m; (void) part; (void) ssg;
#endif
}

constexpr int UP8_COLS = 8;
constexpr int UP8_BLOCKS = N / UP8_COLS;   // 320 CTAs (full wave saturation on 110-SM Blackwell & 82-SM 3090!)

template <int T>
__global__ void __launch_bounds__(THREADS) gr_up_q8_tc_kernel(GrMulti m, const float* __restrict__ part,
                                                              const float* __restrict__ ssg) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int NB_UP = LR / 32;                          // 10 Q8_0 blocks for LR=320
    constexpr int STREAM_BYTES = UP8_COLS * NB_UP * Q8B;    // 8 * 340 = 2,720 contiguous bytes per stream (% 16 == 0!)
    constexpr int STREAM_U4 = STREAM_BYTES / 16;            // 170 uint4s per stream (3 loads/thread!)
    __shared__ alignas(16) int8_t lo_q[8][LR];              //  2,560 B (direct warp-quantized SiLU(lo), zero float lo!)
    __shared__ float lo_d[8][NB_UP];                        //    320 B
    __shared__ float rsS[T][HC];                            //    128 B
    __shared__ float g_out[T][HC][UP8_COLS];                //  1,024 B
    __shared__ float p_acc[4][HC][8][UP8_COLS];             //  4,096 B
    __shared__ alignas(16) uint4 s_w[HC][STREAM_U4];        // 10,880 B (total ~19 KB -> 5+ CTAs/SM!)

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UP8_COLS;

    if (t < T * HC) {
        const int k = t / HC, c = t - k * HC;
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + c * Q8_CPS + j];
        const float r = rsqrtf(fmaf(ss, 1.0f / (float) N, m.a[k].eps));
        rsS[k][c] = r;
        if (blockIdx.x == 0) m.a[k].rs[c] = r;
    }

    // Overlap 100% 16-byte aligned uint4 weight loads (all 4 streams) with rsS computation before first sync!
    {
        const int lc = warp & 3;
        const int lhalf = warp >> 2;
        const uint4* src4 = reinterpret_cast<const uint4*>(m.a[0].q8_up + (size_t) (lc * N + d0) * NB_UP * Q8B);
        for (int u = lhalf * 32 + lane; u < STREAM_U4; u += 64) s_w[lc][u] = __ldg(src4 + u);
    }
    __syncthreads();

    // Direct register reduction of part -> SiLU(sum / HC) -> warp-level per-32 Q8 quantization into lo_q/lo_d!
    for (int kb = warp; kb < T * NB_UP; kb += WARPS) {
        const int k = kb / NB_UP;
        const int b = kb - k * NB_UP;
        const int r = b * 32 + lane;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
            sum = fmaf(rsS[k][c], p, sum);
        }
        const float x = sum / (float) HC;
        const float xv = x / (1.0f + __expf(-x));
        float amax = fabsf(xv);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float dx = amax * (1.0f / 127.0f);
        const float inv = dx > 0.0f ? (1.0f / dx) : 0.0f;
        int qv = dx > 0.0f ? __float2int_rn(xv * inv) : 0;
        qv = max(-127, min(127, qv));
        lo_q[k][r] = (int8_t) qv;
        if (lane == 0) lo_d[k][b] = dx;
    }
    if (blockIdx.x == 0 && (m.a[0].w_inject != nullptr || m.a[0].q8_inject != nullptr) && t < T * HC) {
        const int k = t / HC, ir = t - k * HC;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + LR + ir];
            sum = fmaf(rsS[k][c], p, sum);
        }
        m.a[k].inject_out[ir] = sum;
    }
    __syncthreads();

    // 8 warps = 2 stream-pairs (c0=2*pair, c1=2*pair+1 -> 16 rows per mma!) x 4 K-splits (2-3 MMAs per warp!).
    const int pair = warp & 1;
    const int kh = warp >> 1;
    const int c0 = pair * 2;
    const int c1 = c0 + 1;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;

    const uint8_t* w0 = reinterpret_cast<const uint8_t*>(s_w[c0]) + (size_t) g * NB_UP * Q8B;
    const uint8_t* w1 = reinterpret_cast<const uint8_t*>(s_w[c1]) + (size_t) g * NB_UP * Q8B;
    const int b_start = (kh * NB_UP) / 4;
    const int b_end = ((kh + 1) * NB_UP) / 4;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = b_start; b < b_end; ++b) {
        const uint8_t* blk0 = w0 + b * Q8B;
        const uint8_t* blk1 = w1 + b * Q8B;
        const float dw0 = q8_half(q8_smem_ld16(blk0));
        const float dw1 = q8_half(q8_smem_ld16(blk1));
        const uint32_t a0 = q8_smem_ld16(blk0 + 2 + tig * 4) | (q8_smem_ld16(blk0 + 4 + tig * 4) << 16);
        const uint32_t a2 = q8_smem_ld16(blk0 + 18 + tig * 4) | (q8_smem_ld16(blk0 + 20 + tig * 4) << 16);
        const uint32_t a1 = q8_smem_ld16(blk1 + 2 + tig * 4) | (q8_smem_ld16(blk1 + 4 + tig * 4) << 16);
        const uint32_t a3 = q8_smem_ld16(blk1 + 18 + tig * 4) | (q8_smem_ld16(blk1 + 20 + tig * 4) << 16);
        const uint32_t b0 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b * 32 + tig * 4]) : 0u;
        const uint32_t b1 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b * 32 + 16 + tig * 4]) : 0u;
        int32_t d[4] = {0, 0, 0, 0};
        gr_mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
        if (t0 < T) {
            const float dx0 = lo_d[t0][b];
            acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
            acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
        }
        if (t1 < T) {
            const float dx1 = lo_d[t1][b];
            acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
            acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
        }
    }

    if (t0 < T) { p_acc[kh][c0][t0][g] = acc[0]; p_acc[kh][c1][t0][g] = acc[2]; }
    if (t1 < T) { p_acc[kh][c0][t1][g] = acc[1]; p_acc[kh][c1][t1][g] = acc[3]; }
    __syncthreads();

    // T * HC * UP8_COLS <= 8 * 4 * 8 = 256 -> every thread owns at most 1 (token, stream, col) element!
    if (t < T * HC * UP8_COLS) {
        const int tk = t >> 5;
        const int sc = (t >> 3) & 3;
        const int dd = t & 7;
        const int r_idx = sc * N + d0 + dd;
        const float dot = (p_acc[0][sc][tk][dd] + p_acc[1][sc][tk][dd]) +
                          (p_acc[2][sc][tk][dd] + p_acc[3][sc][tk][dd]);
        const FusedGrArgs& a = m.a[tk];
        float rv = a.R[r_idx];
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[sc] / (float) HC);
            rv = fmaf(a.bo_prev[d0 + dd], gw, rv);
            a.R_out[r_idx] = rv;
        }
        g_out[tk][sc][dd] = (rv * a.w_norm[r_idx] * rsS[tk][sc]) * sigmoidf_(dot);
    }
    __syncthreads();

    if (t < T * UP8_COLS) {
        const int k = t >> 3;
        const int col = t & 7;
        float sum = 0.0f;
#pragma unroll
        for (int sc = 0; sc < HC; ++sc) sum += g_out[k][sc][col];
        m.a[k].mixed[d0 + col] = sum / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail_n<4>(m, d0);   // S26 STRATA_QFUSE (4 blocks per 32-col group)
#else
    (void) m; (void) part; (void) ssg;
#endif
}

#if defined(STRATA_Q4_OPT)
static bool hc_q8_sm120_q4_opt() {
#if defined(__HIPCC__)
    return false;
#else
    if constexpr (N != 2048 || HC != 4 || LR != 256) return false;
    if (!strata::core::q4_opt_enabled()) return false;
    static const int env = [] {
        const char* v = std::getenv("STRATA_HC_Q8_Q4");
        return (v && v[0] != '\0') ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env == 0) return false;
    // W2 (sm_120): gr_down_q8_q4_kernel + gr_up_q8_tc_q4_fast_kernel<false> (STRATA_HC_Q8_FAST=2) eliminates the
    // 1,240-1,528 B local-memory spill at T=7,8 in gr_down_q8_fast_kernel (and the 8 B cluster stack spill in =1)
    // while staying 0-ULP bit-exact to the baseline on sm_120 (verified via gr_parity, T=1..16 cycle, and live
    // greedy runs on RTX 5090 / RTX 5080 / RTX PRO 6000 across CUDA 12.8 & 13.0). Enabled by default on sm_120
    // via nv_defaults.cpp (STRATA_HC_Q8_FAST=2); STRATA_HC_Q8_Q4=1 selects only the down kernel.
    return env > 0;
#endif
}

// Bit-exact Q8_0 down kernel for q4_lite sm_120 (Q8_KC=1024, Q8_NKC=8, Q8_SPB=8):
// - loads w_norm once (m.a[k].w_norm == m.a[0].w_norm) instead of T times
// - stages PFS in <=4-token chunks to eliminate register spills across T=1..8
// - computes ssp/tsum/red only on rg == 0
// - T<=2 uses RPW=1 (264 CTAs) to saturate 170 SMs; T>=3 uses RPW=2 + STREAM_W (136 CTAs, zero spills)
template <int T, int RPW, bool STREAM_W>
__global__ void __launch_bounds__(THREADS, 2)
gr_down_q8_q4_kernel(GrMulti m, float* __restrict__ part, float* __restrict__ ssg) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int P = pow2_ceil(T);
    constexpr int RG_ = LR / (WARPS * RPW);
    __shared__ __align__(16) float xs[T][Q8_KC];
    __shared__ float red[WARPS][T];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / Q8_CPS;
    const bool inj = rg == RG_;
    const bool inj_bf16 = inj && m.a[0].q8_inject == nullptr;
    const int nrows = inj ? (((m.a[0].q8_inject != nullptr || m.a[0].w_inject != nullptr) && warp < HC) ? 1 : 0) : RPW;
    const int row0 = inj ? warp : (rg * WARPS + warp) * RPW;
    const uint8_t* wb = inj ? m.a[0].q8_inject : m.a[0].q8_down;
    const int sub = lane & 7, bl = lane >> 3;
    const int tk = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(tk) && tk < T;

    uint32_t q[STREAM_W ? 1 : RPW][STREAM_W ? 1 : Q8_SPB];
    float dq[STREAM_W ? 1 : RPW][STREAM_W ? 1 : Q8_SPB];
    if constexpr (!STREAM_W) {
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            if (r >= nrows || inj_bf16) break;
            const uint8_t* row = wb + (size_t) (row0 + r) * (D / 32) * Q8B + (size_t) kc * (Q8_KC / 32) * Q8B;
#pragma unroll
            for (int s = 0; s < Q8_SPB; ++s) {
                const uint8_t* blk = row + (4 * s + bl) * Q8B;
                dq[r][s] = q8_half(q8_ld16(blk));
                q[r][s] = q8_ld16(blk + 2 + 4 * sub) | (q8_ld16(blk + 4 + 4 * sub) << 16);
            }
        }
    }

    float ssp[P];
#pragma unroll
    for (int k = 0; k < P; ++k) ssp[k] = 0.0f;
    static_assert(Q8_KC / 4 <= THREADS, "one staging chunk a thread");
    if (t < Q8_KC / 4) {
        const int col = kc * Q8_KC + 4 * t;
        const float4 gn = __ldg(reinterpret_cast<const float4*>(m.a[0].w_norm + col));
#pragma unroll
        for (int k0 = 0; k0 < T; k0 += 4) {
            constexpr int C_MAX = 4;
            float4 rr[C_MAX], bb[C_MAX];
            float gwk[C_MAX];
#pragma unroll
            for (int j = 0; j < C_MAX; ++j) {
                const int k = k0 + j;
                if (k < T) {
                    const FusedGrArgs& a = m.a[k];
                    rr[j] = *reinterpret_cast<const float4*>(a.R + col);
                    gwk[j] = 0.0f;
                    if (a.apply) {
                        bb[j] = *reinterpret_cast<const float4*>(a.bo_prev + (col - c * N));
                        gwk[j] = 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC);
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < C_MAX; ++j) {
                const int k = k0 + j;
                if (k < T) {
                    float4 r = rr[j];
                    if (m.a[k].apply) {
                        const float4 b = bb[j];
                        r.x = fmaf(b.x, gwk[j], r.x); r.y = fmaf(b.y, gwk[j], r.y);
                        r.z = fmaf(b.z, gwk[j], r.z); r.w = fmaf(b.w, gwk[j], r.w);
                    }
                    if (rg == 0) ssp[k] = gr_ssp4_locked(r, GR_SSP_X_FIRST && T <= 2);   // locked FMA order matching reference RMS (0-ULP)
                    *reinterpret_cast<float4*>(&xs[k][4 * t]) = make_float4(r.x * gn.x, r.y * gn.y, r.z * gn.z, r.w * gn.w);
                }
            }
        }
    }
    if (rg == 0) {
        const float v = tsum<P>(ssp, lane);
        if (owner) red[warp][tk] = v;
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += red[w][t];
        ssg[t * Q8_NKC + kc] = s;
    }
    if (nrows == 0) {
        pdl_trigger();
        return;
    }

#pragma unroll 1
    for (int r = 0; r < RPW; ++r) {
        if (r >= nrows) break;
        uint32_t qs[STREAM_W ? Q8_SPB : 1];
        float dqs[STREAM_W ? Q8_SPB : 1];
        if constexpr (STREAM_W) {
            if (!inj_bf16) {
                const uint8_t* row = wb + (size_t) (row0 + r) * (D / 32) * Q8B + (size_t) kc * (Q8_KC / 32) * Q8B;
#pragma unroll
                for (int s = 0; s < Q8_SPB; ++s) {
                    const uint8_t* blk = row + (4 * s + bl) * Q8B;
                    dqs[s] = q8_half(q8_ld16(blk));
                    qs[s] = q8_ld16(blk + 2 + 4 * sub) | (q8_ld16(blk + 4 + 4 * sub) << 16);
                }
            }
        }
        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int s = 0; s < Q8_SPB; ++s) {
            const int v = 32 * (4 * s + bl) + 4 * sub;
            float4 w;
            if (inj_bf16) {
                const uint2 b = *reinterpret_cast<const uint2*>(m.a[0].w_inject + (size_t) row0 * D + (size_t) kc * Q8_KC + v);
                w = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
            } else if constexpr (STREAM_W) {
                w = q8_four(qs[s], dqs[s]);
            } else {
                w = q8_four(q[r][s], dq[r][s]);
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float4 x = *reinterpret_cast<const float4*>(&xs[k][v]);
                acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
            }
        }
        if (r + 1 == nrows) pdl_trigger();
        const int prow = inj ? LR + warp : row0 + r;
        const float v = tsum<P>(acc, lane);
        if (owner) part[((size_t) tk * Q8_NKC + kc) * PR + prow] = v;
    }
#else
    (void) m; (void) part; (void) ssg;
#endif
}

// Mid kernel for T>=3: 1 CTA per token reduces part + ssg once globally -> rsS, lo_q, lo_d, inject_out
template <int T>
__global__ void __launch_bounds__(THREADS) gr_mid_q8_tc_q4_kernel(GrMulti m, const float* __restrict__ part,
                                                                    float* __restrict__ ssg) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int NB_UP = LR / 32;
    __shared__ float rsS[HC];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int k = blockIdx.x;
    float* mid_rs = ssg + (size_t) T * Q8_NKC;
    float* mid_lod = mid_rs + (size_t) T * HC;
    int8_t* mid_loq = reinterpret_cast<int8_t*>(mid_lod + (size_t) T * NB_UP);

    if (t < HC) {
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + t * Q8_CPS + j];
        const float r = rsqrtf(fmaf(ss, 1.0f / (float) N, m.a[k].eps));
        rsS[t] = r;
        m.a[k].rs[t] = r;
        mid_rs[k * HC + t] = r;
    }
    __syncthreads();

    if (warp < NB_UP) {
        const int b = warp;
        const int r = b * 32 + lane;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
            sum = fmaf(rsS[c], p, sum);
        }
        const float x = sum / (float) HC;
        const float xv = x / (1.0f + __expf(-x));
        float amax = fabsf(xv);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float dx = amax * (1.0f / 127.0f);
        const float inv = dx > 0.0f ? (1.0f / dx) : 0.0f;
        int qv = dx > 0.0f ? __float2int_rn(xv * inv) : 0;
        qv = max(-127, min(127, qv));
        mid_loq[(size_t) k * LR + r] = (int8_t) qv;
        if (lane == 0) mid_lod[k * NB_UP + b] = dx;
    }
    if ((m.a[0].w_inject != nullptr || m.a[0].q8_inject != nullptr) && t < HC) {
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + LR + t];
            sum = fmaf(rsS[c], p, sum);
        }
        m.a[k].inject_out[t] = sum;
    }
#else
    (void) m; (void) part; (void) ssg;
#endif
}

// Up 8-col INT8 TC kernel for q4_lite: T-sized smem + warp-shuffle 4-stream reduction (no g_out smem, 1 fewer barrier)
template <int T, bool FROM_MID>
__global__ void __launch_bounds__(THREADS) gr_up_q8_tc_q4_8_kernel(GrMulti m, const float* __restrict__ part,
                                                                   const float* __restrict__ ssg) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int NB_UP = LR / 32;
    constexpr int STREAM_BYTES = UP8_COLS * NB_UP * Q8B;
    constexpr int STREAM_U4 = STREAM_BYTES / 16;
    __shared__ alignas(16) int8_t lo_q[T][LR];
    __shared__ float lo_d[T][NB_UP];
    __shared__ float rsS[T][HC];
    __shared__ float p_acc[4][HC][T][UP8_COLS];
    __shared__ alignas(16) uint4 s_w[HC][STREAM_U4];

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UP8_COLS;

    {
        const int lc = warp & 3;
        const int lhalf = warp >> 2;
        const uint4* src4 = reinterpret_cast<const uint4*>(m.a[0].q8_up + (size_t) (lc * N + d0) * NB_UP * Q8B);
        for (int u = lhalf * 32 + lane; u < STREAM_U4; u += 64) s_w[lc][u] = __ldg(src4 + u);
    }

    if constexpr (FROM_MID) {
        const float* mid_rs = ssg + (size_t) T * Q8_NKC;
        const float* mid_lod = mid_rs + (size_t) T * HC;
        const int8_t* mid_loq = reinterpret_cast<const int8_t*>(mid_lod + (size_t) T * NB_UP);
        if (t < T * HC) rsS[t / HC][t % HC] = mid_rs[t];
        if (t < T * NB_UP) lo_d[t / NB_UP][t % NB_UP] = mid_lod[t];
        for (int i = t; i < (T * LR) / 4; i += THREADS) {
            const int k = i / (LR / 4), r4 = i - k * (LR / 4);
            *reinterpret_cast<uint32_t*>(&lo_q[k][r4 * 4]) =
                *reinterpret_cast<const uint32_t*>(mid_loq + (size_t) k * LR + r4 * 4);
        }
    } else {
        if (t < T * HC) {
            const int k = t / HC, c = t - k * HC;
            float ss = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + c * Q8_CPS + j];
            const float r = rsqrtf(fmaf(ss, 1.0f / (float) N, m.a[k].eps));
            rsS[k][c] = r;
            if (blockIdx.x == 0) m.a[k].rs[c] = r;
        }
        __syncthreads();
        for (int kb = warp; kb < T * NB_UP; kb += WARPS) {
            const int k = kb / NB_UP;
            const int b = kb - k * NB_UP;
            const int r = b * 32 + lane;
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                float p = 0.0f;
#pragma unroll
                for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
                sum = fmaf(rsS[k][c], p, sum);
            }
            const float x = sum / (float) HC;
            const float xv = x / (1.0f + __expf(-x));
            float amax = fabsf(xv);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const float dx = amax * (1.0f / 127.0f);
            const float inv = dx > 0.0f ? (1.0f / dx) : 0.0f;
            int qv = dx > 0.0f ? __float2int_rn(xv * inv) : 0;
            qv = max(-127, min(127, qv));
            lo_q[k][r] = (int8_t) qv;
            if (lane == 0) lo_d[k][b] = dx;
        }
        if (blockIdx.x == 0 && (m.a[0].w_inject != nullptr || m.a[0].q8_inject != nullptr) && t < T * HC) {
            const int k = t / HC, ir = t - k * HC;
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                float p = 0.0f;
#pragma unroll
                for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + LR + ir];
                sum = fmaf(rsS[k][c], p, sum);
            }
            m.a[k].inject_out[ir] = sum;
        }
    }
    __syncthreads();

    const int pair = warp & 1;
    const int kh = warp >> 1;
    const int c0 = pair * 2;
    const int c1 = c0 + 1;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;

    const uint8_t* w0 = reinterpret_cast<const uint8_t*>(s_w[c0]) + (size_t) g * NB_UP * Q8B;
    const uint8_t* w1 = reinterpret_cast<const uint8_t*>(s_w[c1]) + (size_t) g * NB_UP * Q8B;
    const int b_start = (kh * NB_UP) / 4;
    const int b_end = ((kh + 1) * NB_UP) / 4;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = b_start; b < b_end; ++b) {
        const uint8_t* blk0 = w0 + b * Q8B;
        const uint8_t* blk1 = w1 + b * Q8B;
        const float dw0 = q8_half(q8_smem_ld16(blk0));
        const float dw1 = q8_half(q8_smem_ld16(blk1));
        const uint32_t a0 = q8_smem_ld16(blk0 + 2 + tig * 4) | (q8_smem_ld16(blk0 + 4 + tig * 4) << 16);
        const uint32_t a2 = q8_smem_ld16(blk0 + 18 + tig * 4) | (q8_smem_ld16(blk0 + 20 + tig * 4) << 16);
        const uint32_t a1 = q8_smem_ld16(blk1 + 2 + tig * 4) | (q8_smem_ld16(blk1 + 4 + tig * 4) << 16);
        const uint32_t a3 = q8_smem_ld16(blk1 + 18 + tig * 4) | (q8_smem_ld16(blk1 + 20 + tig * 4) << 16);
        const uint32_t b0 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b * 32 + tig * 4]) : 0u;
        const uint32_t b1 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b * 32 + 16 + tig * 4]) : 0u;
        int32_t d[4] = {0, 0, 0, 0};
        gr_mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
        if (t0 < T) {
            const float dx0 = lo_d[t0][b];
            acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
            acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
        }
        if (t1 < T) {
            const float dx1 = lo_d[t1][b];
            acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
            acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
        }
    }

    if (t0 < T) { p_acc[kh][c0][t0][g] = acc[0]; p_acc[kh][c1][t0][g] = acc[2]; }
    if (t1 < T) { p_acc[kh][c0][t1][g] = acc[1]; p_acc[kh][c1][t1][g] = acc[3]; }
    __syncthreads();

    if (warp < T) {
        const int tk = warp;
        const int sc = lane >> 3;
        const int dd = lane & 7;
        const int r_idx = sc * N + d0 + dd;
        const float dot = (p_acc[0][sc][tk][dd] + p_acc[1][sc][tk][dd]) +
                          (p_acc[2][sc][tk][dd] + p_acc[3][sc][tk][dd]);
        const FusedGrArgs& a = m.a[tk];
        float rv = a.R[r_idx];
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[sc] / (float) HC);
            rv = fmaf(a.bo_prev[d0 + dd], gw, rv);
            a.R_out[r_idx] = rv;
        }
        const float g0 = (rv * a.w_norm[r_idx] * rsS[tk][sc]) * sigmoidf_(dot);
        const float g1 = __shfl_down_sync(0xffffffffu, g0, 8);
        const float g2 = __shfl_down_sync(0xffffffffu, g0, 16);
        const float g3 = __shfl_down_sync(0xffffffffu, g0, 24);
        if (sc == 0) {
            float sum = 0.0f;
            sum += g0; sum += g1; sum += g2; sum += g3;
            a.mixed[d0 + dd] = sum / (float) HC;
        }
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail_n<4>(m, d0);
#else
    (void) m; (void) part; (void) ssg;
#endif
}

// =================================================================================================
// w4-hc-t8-fast: 0-ULP bit-exact q4_lite sm_120 fast Q8_0 HC up/mid path (STRATA_HC_Q8_FAST=1
// default on sm_120, =0 base, =2 fast without DSM cluster). Zero changes on flash_next or HIP.
//   - Keeps base gr_down_q8_q4_kernel untouched (fastest at T=8 and 0-ULP bit-exact ssg/part).
//   - gr_mid_q8_tc_q4_fast_kernel<T>: pdl_trigger() at entry so gr_up's 256 CTAs launch early and
//     hide all 80 gr_mid launches behind GDDR7 cp.async.cg weight DMA.
//   - gr_up_q8_tc_q4_fast_kernel<T, FROM_MID, CLUSTER_Q8>: cp.async.cg weight prefetch BEFORE
//     pdl_wait(), unrolled (b_even, b_odd) 32-bit aligned SMEM + __funnelshift_r INT8 TC MMA,
//     and 4-CTA DSM cluster Q8_1 epilogue unioned into sw (0 extra SMEM <= 16 KiB, 0 atomics,
//     0 __threadfence(), 0 volatile DRAM readback, 0-ULP bitwise identical to gr_up_q8_tc_q4_8_kernel).
//   - Does NOT call pdl_trigger() at gr_up entry (avoids premature GDN/QSA stall on T=8).
// =================================================================================================
#if !defined(__HIPCC__)
static int hc_q8_fast_mode() {
    const char* v = std::getenv("STRATA_HC_Q8_FAST");
    if (v != nullptr && v[0] != '\0') return std::atoi(v);
    return hc_q8_sm120_q4_opt() ? 1 : 0;
}

template <int T>
__global__ void __launch_bounds__(THREADS) gr_mid_q8_tc_q4_fast_kernel(GrMulti m, const float* part, float* ssg) {
#if STRATA_GR_Q8_TC_SM80
    pdl_wait();
    pdl_trigger();   // REVIEW-NV S4: wait before trigger
    constexpr int NB_UP = LR / 32;
    __shared__ float rsS[HC];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int k = blockIdx.x;
    float* mid_rs = ssg + (size_t) T * Q8_NKC;
    float* mid_lod = mid_rs + (size_t) T * HC;
    int8_t* mid_loq = reinterpret_cast<int8_t*>(mid_lod + (size_t) T * NB_UP);

    if (t < HC) {
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + t * Q8_CPS + j];
        const float r = rsqrtf(fmaf(ss, 1.0f / (float) N, m.a[k].eps));
        rsS[t] = r;
        m.a[k].rs[t] = r;
        mid_rs[k * HC + t] = r;
    }
    __syncthreads();

    if (warp < NB_UP) {
        const int b = warp;
        const int r = b * 32 + lane;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
            sum = fmaf(rsS[c], p, sum);
        }
        const float x = sum / (float) HC;
        const float xv = x / (1.0f + __expf(-x));
        float amax = fabsf(xv);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float dx = amax * (1.0f / 127.0f);
        const float inv = dx > 0.0f ? (1.0f / dx) : 0.0f;
        int qv = dx > 0.0f ? __float2int_rn(xv * inv) : 0;
        qv = max(-127, min(127, qv));
        mid_loq[(size_t) k * LR + r] = (int8_t) qv;
        if (lane == 0) mid_lod[k * NB_UP + b] = dx;
    }
    if ((m.a[0].w_inject != nullptr || m.a[0].q8_inject != nullptr) && t < HC) {
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + LR + t];
            sum = fmaf(rsS[c], p, sum);
        }
        m.a[k].inject_out[t] = sum;
    }
#else
    (void) m; (void) part; (void) ssg;
#endif
}

template <int T, bool FROM_MID, bool CLUSTER_Q8>
__global__ void __launch_bounds__(THREADS) gr_up_q8_tc_q4_fast_kernel(GrMulti m, const float* part, const float* ssg) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int NB_UP = LR / 32;                       // 8
    constexpr int STREAM_BYTES = UP8_COLS * NB_UP * Q8B; // 2176
    constexpr int STREAM_U4 = STREAM_BYTES / 16;         // 136
    union SwMix {
        uint4 w[HC][STREAM_U4];
        float mix[T][UP8_COLS];
    };
    __shared__ alignas(16) int8_t lo_q[T][LR];
    __shared__ float lo_d[T][NB_UP];
    __shared__ float rsS[T][HC];
    __shared__ float p_acc[4][HC][T][UP8_COLS];
    __shared__ alignas(16) SwMix sw;

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UP8_COLS;

    // 1. Issue async 16-byte GDDR7 weight DMA BEFORE pdl_wait() (hides gr_mid behind weight DMA!).
    {
        const int lc = warp & 3;
        const int lhalf = warp >> 2;
        const uint4* src4 = reinterpret_cast<const uint4*>(m.a[0].q8_up + (size_t) (lc * N + d0) * NB_UP * Q8B);
        const int u0 = lhalf * 32 + lane;
        cp_async16(&sw.w[lc][u0], src4 + u0);
        cp_async16(&sw.w[lc][u0 + 64], src4 + u0 + 64);
        if (u0 + 128 < STREAM_U4) cp_async16(&sw.w[lc][u0 + 128], src4 + u0 + 128);
        cp_async_commit();
    }

    pdl_wait();

    // 2. Load mid_* (or compute for T<=2) in parallel with in-flight cp.async weight DMA.
    if constexpr (FROM_MID) {
        const float* mid_rs = ssg + (size_t) T * Q8_NKC;
        const float* mid_lod = mid_rs + (size_t) T * HC;
        const int8_t* mid_loq = reinterpret_cast<const int8_t*>(mid_lod + (size_t) T * NB_UP);
        if (t < T * HC) rsS[t / HC][t % HC] = mid_rs[t];
        if (t < T * NB_UP) lo_d[t / NB_UP][t % NB_UP] = mid_lod[t];
        for (int i = t; i < (T * LR) / 4; i += THREADS) {
            const int k = i / (LR / 4), r4 = i - k * (LR / 4);
            *reinterpret_cast<uint32_t*>(&lo_q[k][r4 * 4]) =
                *reinterpret_cast<const uint32_t*>(mid_loq + (size_t) k * LR + r4 * 4);
        }
    } else {
        if (t < T * HC) {
            const int k = t / HC, c = t - k * HC;
            float ss = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + c * Q8_CPS + j];
            const float r = rsqrtf(fmaf(ss, 1.0f / (float) N, m.a[k].eps));
            rsS[k][c] = r;
            if (blockIdx.x == 0) m.a[k].rs[c] = r;
        }
        __syncthreads();
        for (int kb = warp; kb < T * NB_UP; kb += WARPS) {
            const int k = kb / NB_UP;
            const int b = kb - k * NB_UP;
            const int r = b * 32 + lane;
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                float p = 0.0f;
#pragma unroll
                for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
                sum = fmaf(rsS[k][c], p, sum);
            }
            const float x = sum / (float) HC;
            const float xv = x / (1.0f + __expf(-x));
            float amax = fabsf(xv);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const float dx = amax * (1.0f / 127.0f);
            const float inv = dx > 0.0f ? (1.0f / dx) : 0.0f;
            int qv = dx > 0.0f ? __float2int_rn(xv * inv) : 0;
            qv = max(-127, min(127, qv));
            lo_q[k][r] = (int8_t) qv;
            if (lane == 0) lo_d[k][b] = dx;
        }
        if (blockIdx.x == 0 && (m.a[0].w_inject != nullptr || m.a[0].q8_inject != nullptr) && t < T * HC) {
            const int k = t / HC, ir = t - k * HC;
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                float p = 0.0f;
#pragma unroll
                for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + LR + ir];
                sum = fmaf(rsS[k][c], p, sum);
            }
            m.a[k].inject_out[ir] = sum;
        }
    }
    cp_async_wait0();
    __syncthreads();

    // 3. Unrolled (b_even, b_odd) 32-bit aligned SMEM loads + __funnelshift_r INT8 TC MMA.
    const int pair = warp & 1;
    const int kh = warp >> 1;
    const int c0 = pair * 2;
    const int c1 = c0 + 1;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;

    const uint8_t* w0 = reinterpret_cast<const uint8_t*>(sw.w[c0]) + (size_t) g * NB_UP * Q8B;
    const uint8_t* w1 = reinterpret_cast<const uint8_t*>(sw.w[c1]) + (size_t) g * NB_UP * Q8B;
    const int b0 = kh * 2;
    const int b1 = b0 + 1;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    // b0 (even): (b0 * 34) % 4 == 0
    {
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w0 + b0 * Q8B);
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w1 + b0 * Q8B);
        const float dw0 = q8_half(p0[0] & 0xffffu);
        const float dw1 = q8_half(p1[0] & 0xffffu);
        const uint32_t a0 = __funnelshift_r(p0[tig], p0[tig + 1], 16);
        const uint32_t a2 = __funnelshift_r(p0[4 + tig], p0[5 + tig], 16);
        const uint32_t a1 = __funnelshift_r(p1[tig], p1[tig + 1], 16);
        const uint32_t a3 = __funnelshift_r(p1[4 + tig], p1[5 + tig], 16);
        const uint32_t bv0 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b0 * 32 + tig * 4]) : 0u;
        const uint32_t bv1 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b0 * 32 + 16 + tig * 4]) : 0u;
        int32_t d[4] = {0, 0, 0, 0};
        gr_mma_s8_m16n8k32(d, a0, a1, a2, a3, bv0, bv1);
        if (t0 < T) {
            const float dx0 = lo_d[t0][b0];
            acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
            acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
        }
        if (t1 < T) {
            const float dx1 = lo_d[t1][b0];
            acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
            acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
        }
    }
    // b1 (odd): (b1 * 34 - 2) % 4 == 0 -> qs are naturally 32-bit aligned (zero funnelshift!)
    {
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w0 + b1 * Q8B - 2);
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w1 + b1 * Q8B - 2);
        const float dw0 = q8_half(p0[0] >> 16);
        const float dw1 = q8_half(p1[0] >> 16);
        const uint32_t a0 = p0[1 + tig];
        const uint32_t a2 = p0[5 + tig];
        const uint32_t a1 = p1[1 + tig];
        const uint32_t a3 = p1[5 + tig];
        const uint32_t bv0 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b1 * 32 + tig * 4]) : 0u;
        const uint32_t bv1 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b1 * 32 + 16 + tig * 4]) : 0u;
        int32_t d[4] = {0, 0, 0, 0};
        gr_mma_s8_m16n8k32(d, a0, a1, a2, a3, bv0, bv1);
        if (t0 < T) {
            const float dx0 = lo_d[t0][b1];
            acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
            acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
        }
        if (t1 < T) {
            const float dx1 = lo_d[t1][b1];
            acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
            acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
        }
    }

    if (t0 < T) { p_acc[kh][c0][t0][g] = acc[0]; p_acc[kh][c1][t0][g] = acc[2]; }
    if (t1 < T) { p_acc[kh][c0][t1][g] = acc[1]; p_acc[kh][c1][t1][g] = acc[3]; }
    __syncthreads();

    // 4. Epilogue (sw.w is now dead -> sw.mix reuses bytes 0..255 with 0 extra SMEM!)
    if (warp < T) {
        const int tk = warp;
        const int sc = lane >> 3;
        const int dd = lane & 7;
        const int r_idx = sc * N + d0 + dd;
        const float dot = (p_acc[0][sc][tk][dd] + p_acc[1][sc][tk][dd]) +
                          (p_acc[2][sc][tk][dd] + p_acc[3][sc][tk][dd]);
        const FusedGrArgs& a = m.a[tk];
        float rv = a.R[r_idx];
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[sc] / (float) HC);
            rv = fmaf(a.bo_prev[d0 + dd], gw, rv);
            a.R_out[r_idx] = rv;
        }
        const float wn = a.w_norm[r_idx];
        const float g0 = (rv * wn * rsS[tk][sc]) * sigmoidf_(dot);
        const float g1 = __shfl_down_sync(0xffffffffu, g0, 8);
        const float g2 = __shfl_down_sync(0xffffffffu, g0, 16);
        const float g3 = __shfl_down_sync(0xffffffffu, g0, 24);
        if (sc == 0) {
            float sum = 0.0f;
            sum += g0; sum += g1; sum += g2; sum += g3;
            const float mv = sum / (float) HC;
            a.mixed[d0 + dd] = mv;
            if constexpr (CLUSTER_Q8) sw.mix[tk][dd] = mv;
        }
    }

    // 5. Q8_1 epilogue: 4-CTA DSM cluster (zero __threadfence, zero atomics, zero DRAM readback).
    // Trigger next kernel (router or dense proj) AFTER weight DMA + INT8 TC MMAs finish, overlapping
    // its launch + weight prefetch with our DSM cluster sync & Q8_1 store.
    pdl_trigger();
    if constexpr (CLUSTER_Q8) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        gr_cl_arrive();
        gr_cl_wait();
        const unsigned rank = gr_cl_rank();
        float xi = 0.0f;
        if (rank == 0u && warp < T) {
            const unsigned sr = (unsigned) (lane >> 3);
            const int dd = lane & 7;
            const float* pm = (sr == 0u) ? &sw.mix[warp][0] : gr_cl_map(&sw.mix[warp][0], sr);
            xi = pm[dd];
        }
        gr_cl_arrive();
        gr_cl_wait();
        if (rank == 0u && warp < T) {
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            const float d = q8_1_finite(q81_div(amax, 127.0f));
            const int8_t q = q8_1_quant(xi, d, amax);
            GrQ81* y = reinterpret_cast<GrQ81*>(m.a[warp].q8_mixed) + (d0 / 32);
            y->qs[lane] = q;
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
#else
        __trap();   // guarded on host by binaryVersion >= 90 && ptxVersion >= 90
#endif
    } else {
        if (m.a[0].q8_mixed != nullptr) gr_q8_tail_n<4>(m, d0);
    }
#else
    (void) m; (void) part; (void) ssg;
#endif
}

template <int T, bool FROM_MID>
static bool gr_up_q4_cluster_ok() {
    static std::atomic<int> ok[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    int cur = ok[dev].load(std::memory_order_acquire);
    if (cur == 0) {
        int major = 0, clusters = 0;
        cudaFuncAttributes fa{};
        cudaLaunchConfig_t probe{};
        cudaLaunchAttribute pat[1];
        pat[0].id = cudaLaunchAttributeClusterDimension;
        pat[0].val.clusterDim.x = 4;
        pat[0].val.clusterDim.y = 1;
        pat[0].val.clusterDim.z = 1;
        probe.gridDim = dim3(UP8_BLOCKS, 1, 1);
        probe.blockDim = dim3(THREADS, 1, 1);
        probe.dynamicSmemBytes = 0;
        probe.attrs = pat;
        probe.numAttrs = 1;
        const bool good = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          strata::cc_major_of(major) >= 9 &&
                          cudaFuncGetAttributes(&fa, gr_up_q8_tc_q4_fast_kernel<T, FROM_MID, true>) == cudaSuccess &&
                          fa.ptxVersion >= 90 && fa.binaryVersion >= 90 &&
                          cudaOccupancyMaxActiveClusters(&clusters, gr_up_q8_tc_q4_fast_kernel<T, FROM_MID, true>,
                                                         &probe) == cudaSuccess &&
                          clusters >= 1;
        (void) cudaGetLastError();
        cur = good ? 1 : -1;
        ok[dev].store(cur, std::memory_order_release);
    }
    return cur > 0;
}

template <int T, bool FROM_MID>
static void launch_gr_up_q4_fast(const GrMulti& m, const float* part, const float* ssg, cudaStream_t st,
                                 bool use_cluster) {
    if (use_cluster && m.a[0].q8_mixed != nullptr && (UP8_BLOCKS % 4 == 0) && gr_up_q4_cluster_ok<T, FROM_MID>()) {
        cudaLaunchConfig_t cfg{};
        cudaLaunchAttribute at[2];
        int n_attr = 0;
        at[n_attr].id = cudaLaunchAttributeClusterDimension;
        at[n_attr].val.clusterDim.x = 4;
        at[n_attr].val.clusterDim.y = 1;
        at[n_attr].val.clusterDim.z = 1;
        ++n_attr;
        if (pdl_scope() && pdl_launch_ok((const void*) gr_up_q8_tc_q4_fast_kernel<T, FROM_MID, true>, st)) {
            at[n_attr].id = cudaLaunchAttributeProgrammaticStreamSerialization;
            at[n_attr].val.programmaticStreamSerializationAllowed = 1;
            ++n_attr;
        }
        cfg.gridDim = dim3(UP8_BLOCKS, 1, 1);
        cfg.blockDim = dim3(THREADS, 1, 1);
        cfg.dynamicSmemBytes = 0;
        cfg.stream = st;
        cfg.attrs = at;
        cfg.numAttrs = n_attr;
        if (cudaLaunchKernelEx(&cfg, gr_up_q8_tc_q4_fast_kernel<T, FROM_MID, true>, m, part, ssg) == cudaSuccess) {
            return;
        }
        (void) cudaGetLastError();
    }
    launch_pdl(gr_up_q8_tc_q4_fast_kernel<T, FROM_MID, false>, dim3(UP8_BLOCKS), dim3(THREADS), 0, st, m, part, ssg);
}
#endif
#endif


// =================================================================================================
// K1 + K1b (opt-in STRATA_HC_SOA128=1, CUDA sm_80+ q4_lite):
// Warp-coalesced 16B SoA LDG.128 HC Q8_0 down + 512-CTA UP_COLS=4 SoA16 direct-to-MMA up.
// Warp-coalesced uint4 loader + warp-broadcast scale inspired by PcificLtd/perence V17 (MIT).
// 0-ULP bitwise identical to gr_down_q8_fast_kernel + gr_up_q8_tc_kernel (origin/main default).
// =================================================================================================
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)

namespace {
std::mutex& hc_soa128_mu() {
    static std::mutex mu;
    return mu;
}
std::unordered_map<const void*, int>& hc_soa128_map() {
    static std::unordered_map<const void*, int> m;
    return m;
}
int hc_soa128_lookup(const void* ptr) {
    if (!ptr) return 0;
    std::lock_guard<std::mutex> lk(hc_soa128_mu());
    const auto it = hc_soa128_map().find(ptr);
    return it == hc_soa128_map().end() ? 0 : it->second;
}

__device__ __forceinline__ uint4 hc_soa_ld_u4_cs(const uint4* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    return __ldcs(p);
#else
    return __ldg(p);
#endif
}

__device__ __forceinline__ uint32_t hc_soa_ld_u16_cs(const uint16_t* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    return (uint32_t) __ldcs(p);
#else
    return (uint32_t) __ldg(p);
#endif
}

__global__ void __launch_bounds__(256)
gr_repack_hc_down_soa128_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst) {
    // Grid: dim3(LR, Q8_NKC), Block: 32 threads (1 warp per (row, kc)).
    // Actually launch dim3(LR, Q8_NKC) with 32 threads, or 256 threads handling 8 (row, kc) pairs.
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = tid & 31;
    const int rk = tid >> 5;
    if (rk >= LR * Q8_NKC) return;
    const int r = rk / Q8_NKC;
    const int kc = rk - r * Q8_NKC;
    const int sub = lane & 7, bl = lane >> 3;
    const uint8_t* src_kc = src + (size_t) r * (D / 32) * Q8B + (size_t) kc * (Q8_KC / 32) * Q8B;
    uint4* dst4 = reinterpret_cast<uint4*>(dst + (size_t) r * D + (size_t) kc * Q8_KC);
    uint16_t* dst_d = reinterpret_cast<uint16_t*>(dst + (size_t) LR * D) + (size_t) r * (D / 32) + (size_t) kc * (Q8_KC / 32);

    uint32_t words[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        const uint8_t* blk = src_kc + (4 * s + bl) * Q8B;
        const uint32_t lo = (uint32_t) blk[2 + 4 * sub] | ((uint32_t) blk[3 + 4 * sub] << 8);
        const uint32_t hi = (uint32_t) blk[4 + 4 * sub] | ((uint32_t) blk[5 + 4 * sub] << 8);
        words[s] = lo | (hi << 16);
    }
    dst4[lane] = make_uint4(words[0], words[1], words[2], words[3]);
    dst4[32 + lane] = make_uint4(words[4], words[5], words[6], words[7]);
    const uint8_t* dblk = src_kc + lane * Q8B;
    dst_d[lane] = (uint16_t) ((uint32_t) dblk[0] | ((uint32_t) dblk[1] << 8));
}

__global__ void __launch_bounds__(128)
gr_repack_hc_up4_soa128_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst) {
    // Grid: N / 4 = 512 blocks, Block: 128 threads (4 warps).
    constexpr int NB_UP = LR / 32;
    const int blk = blockIdx.x;
    const int d0 = blk * 4;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b0 = warp * 2, b1 = b0 + 1;
    const size_t base_w = ((size_t) blk * 4 + warp) * 32;
    const int g = lane >> 2, tig = lane & 3;
    const int s0 = g >> 2, s1 = 2 + s0, dd = g & 3;

    auto read_u32 = [&](int sc, int col, int b, int off) -> uint32_t {
        const uint8_t* p = src + ((size_t) (sc * N + col) * NB_UP + b) * Q8B + off;
        return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
    };
    auto read_u16 = [&](int sc, int col, int b) -> uint16_t {
        const uint8_t* p = src + ((size_t) (sc * N + col) * NB_UP + b) * Q8B;
        return (uint16_t) ((uint32_t) p[0] | ((uint32_t) p[1] << 8));
    };

    uint4* dst_q = reinterpret_cast<uint4*>(dst);
    uint16_t* dst_d = reinterpret_cast<uint16_t*>(dst + (size_t) HC * N * LR);
    dst_q[(base_w + lane) * 2 + 0] = make_uint4(
        read_u32(s0, d0 + dd, b0, 2 + tig * 4),
        read_u32(s1, d0 + dd, b0, 2 + tig * 4),
        read_u32(s0, d0 + dd, b0, 18 + tig * 4),
        read_u32(s1, d0 + dd, b0, 18 + tig * 4));
    dst_q[(base_w + lane) * 2 + 1] = make_uint4(
        read_u32(s0, d0 + dd, b1, 2 + tig * 4),
        read_u32(s1, d0 + dd, b1, 2 + tig * 4),
        read_u32(s0, d0 + dd, b1, 18 + tig * 4),
        read_u32(s1, d0 + dd, b1, 18 + tig * 4));
    const int bb = (lane < 16) ? b0 : b1;
    const int half_g = lane & 15;
    const int ss = half_g >> 2;
    const int cd = half_g & 3;
    dst_d[base_w + lane] = read_u16(ss, d0 + cd, bb);
}

__global__ void __launch_bounds__(256)
gr_dequant_hc_soa_down_kernel(const uint8_t* __restrict__ soa, uint16_t* __restrict__ out, int64_t nb) {
    const int64_t b = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    const int elem = threadIdx.x & 31;
    if (b >= nb) return;
    const int r = (int) (b / (D / 32));
    const int b_row = (int) (b - (int64_t) r * (D / 32));
    const int kc = b_row >> 5;
    const int b_kc = b_row & 31;
    const int s = b_kc >> 2;
    const int bl = b_kc & 3;
    const int sub = elem >> 2;
    const int byte_i = elem & 3;
    const int lane = (bl << 3) | sub;
    const uint16_t* soa_d = reinterpret_cast<const uint16_t*>(soa + (size_t) LR * D);
    const float d = __half2float(__ushort_as_half(soa_d[b]));
    const uint32_t* w32 = reinterpret_cast<const uint32_t*>(soa + (size_t) r * D + (size_t) kc * Q8_KC) +
                          ((s >= 4 ? 32 : 0) + lane) * 4 + (s & 3);
    const int8_t qv = (int8_t) (((*w32) >> (byte_i * 8)) & 0xffu);
    out[b * 32 + elem] = bf16_from_f32(d * (float) qv);
}

__global__ void __launch_bounds__(256)
gr_dequant_hc_soa_up4_kernel(const uint8_t* __restrict__ soa, uint16_t* __restrict__ out, int64_t nb) {
    constexpr int NB_UP = LR / 32;
    const int64_t b_glob = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    const int elem = threadIdx.x & 31;
    if (b_glob >= nb) return;
    const int row = (int) (b_glob / NB_UP);
    const int b = (int) (b_glob - (int64_t) row * NB_UP);
    const int sc = row / N;
    const int col = row - sc * N;
    const int blk = col >> 2;
    const int dd = col & 3;
    const int warp = b >> 1;
    const int b_par = b & 1;
    const int s_hi = sc >> 1;
    const int s_lo = sc & 1;
    const int g = (s_lo << 2) | dd;
    const int half16 = elem >> 4;
    const int tig = (elem >> 2) & 3;
    const int byte_i = elem & 3;
    const int lane = (g << 2) | tig;
    const size_t base_w = ((size_t) blk * 4 + warp) * 32;
    const uint32_t* q32 = reinterpret_cast<const uint32_t*>(soa) + ((base_w + lane) * 2 + b_par) * 4;
    const uint32_t word = q32[half16 * 2 + s_hi];
    const int8_t qv = (int8_t) ((word >> (byte_i * 8)) & 0xffu);
    const uint16_t* soa_d = reinterpret_cast<const uint16_t*>(soa + (size_t) HC * N * LR);
    const int d_lane = (b_par << 4) | (sc << 2) | dd;
    const float d = __half2float(__ushort_as_half(soa_d[base_w + d_lane]));
    out[b_glob * 32 + elem] = bf16_from_f32(d * (float) qv);
}

// sm_75 FP32-exact coalesced SoA128 up layout (kind=3, STRATA_HC_SOA128_SM75=1, q4_lite N=2048 HC=4 LR=256).
// 64 CTAs (UP_SOA_COLS=32), 16 warps (512 threads), 8 rows/warp: 4x less part/L2 traffic + ZERO-atomic fused Q8_1!
static constexpr int UP_SOA_COLS = 32;
static constexpr int UP_SOA_BLOCKS = N / UP_SOA_COLS;
static constexpr int UP_SOA_THREADS = 512;
static constexpr int UP_SOA_WARPS = UP_SOA_THREADS / 32;

__global__ void __launch_bounds__(UP_SOA_THREADS)
gr_repack_hc_up_fp32_soa128_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst) {
    constexpr int NB_UP = LR / 32;
    const int blk = blockIdx.x;
    const int d0 = blk * UP_SOA_COLS;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int bl = lane >> 3, sub = lane & 7;
    const int off = 2 + 4 * sub;

    auto row_of = [&](int qq) -> int {
        const int r = warp + qq * UP_SOA_WARPS;
        const int c = r / UP_SOA_COLS;
        const int dd = r - c * UP_SOA_COLS;
        return c * N + d0 + dd;
    };
    auto read_u32 = [&](int row, int b, int boff) -> uint32_t {
        const uint8_t* p = src + ((size_t) row * NB_UP + b) * Q8B + boff;
        return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
    };
    auto read_u16 = [&](int row, int b) -> uint16_t {
        const uint8_t* p = src + ((size_t) row * NB_UP + b) * Q8B;
        return (uint16_t) ((uint32_t) p[0] | ((uint32_t) p[1] << 8));
    };

    uint4* dst_q = reinterpret_cast<uint4*>(dst) + (((size_t) blk * UP_SOA_WARPS + warp) * 4) * 32;
    uint16_t* dst_d = reinterpret_cast<uint16_t*>(dst + (size_t) HC * N * LR) + ((size_t) blk * UP_SOA_WARPS + warp) * 64;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int rA = row_of(2 * p);
        const int rB = row_of(2 * p + 1);
        dst_q[p * 32 + lane] = make_uint4(
            read_u32(rA, bl, off), read_u32(rA, 4 + bl, off),
            read_u32(rB, bl, off), read_u32(rB, 4 + bl, off));
    }
    dst_d[lane] = read_u16(row_of(lane >> 3), lane & 7);
    dst_d[32 + lane] = read_u16(row_of(4 + (lane >> 3)), lane & 7);
}

__global__ void __launch_bounds__(THREADS)
gr_dequant_hc_soa_up_fp32_kernel(const uint8_t* __restrict__ soa, uint16_t* __restrict__ out, int64_t nb) {
    constexpr int NB_UP = LR / 32;
    const int64_t b_glob = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    const int elem = threadIdx.x & 31;
    if (b_glob >= nb) return;
    const int row = (int) (b_glob / NB_UP);
    const int b = (int) (b_glob - (int64_t) row * NB_UP);
    const int sc = row / N;
    const int col = row - sc * N;
    const int blk = col / UP_SOA_COLS;
    const int dd = col - blk * UP_SOA_COLS;
    const int r = sc * UP_SOA_COLS + dd;
    const int warp = r & (UP_SOA_WARPS - 1);
    const int qq = r / UP_SOA_WARPS;
    const int p = qq >> 1;
    const int is_B = qq & 1;
    const int s = b >> 2;
    const int sub = elem >> 2;
    const int byte_i = elem & 3;
    const int lane = ((b & 3) << 3) | sub;
    const size_t q_idx = (((size_t) blk * UP_SOA_WARPS + warp) * 4 + p) * 32 + lane;
    const uint32_t* q32 = reinterpret_cast<const uint32_t*>(soa) + q_idx * 4;
    const uint32_t word = q32[is_B * 2 + s];
    const int8_t qv = (int8_t) ((word >> (byte_i * 8)) & 0xffu);
    const uint16_t* soa_d = reinterpret_cast<const uint16_t*>(soa + (size_t) HC * N * LR);
    const float d = __half2float(__ushort_as_half(soa_d[((size_t) blk * UP_SOA_WARPS + warp) * 64 + (qq * 8 + b)]));
    out[b_glob * 32 + elem] = bf16_from_f32(d * (float) qv);
}

#ifdef STRATA_Q4_LITE
static bool hc_l2_prefetch_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_HC_L2_PREFETCH");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}
#endif

// K1 Winner: LAYOUT=2 (SoA16_LDG128), STAGE=0 (inline PFS), RPW=2, WARPS=8, MINBLK=2, EVICT=1 (__ldcs), XSCACHE=1
// 0-ULP bitwise identical to gr_down_q8_fast_kernel (exact ssp[k] += r.x*r.x + ... order!).
#ifdef STRATA_Q4_LITE
template <int T, bool PREFETCH_UP = false>
#else
template <int T>
#endif
__global__ void __launch_bounds__(THREADS, 2)
gr_down_q8_soa128_kernel(GrMulti m, float* __restrict__ part, float* __restrict__ ssg) {
    constexpr int P = pow2_ceil(T);
    constexpr int RPW = 2;
    constexpr int RG_ = LR / (WARPS * RPW);
    __shared__ __align__(16) float xs[T][Q8_KC];
    __shared__ float red[WARPS][T];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / Q8_CPS;
    const bool inj = rg == RG_;
    const bool inj_bf16 = inj && m.a[0].q8_inject == nullptr;
    const int nrows = inj ? (((m.a[0].q8_inject != nullptr || m.a[0].w_inject != nullptr) && warp < HC) ? 1 : 0) : RPW;
    const int row0 = inj ? warp : (rg * WARPS + warp) * RPW;
    const int sub = lane & 7, bl = lane >> 3;
    const int tk = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(tk) && tk < T;

    // 4-token chunked staging to keep REG<=118, STACK:0 at T=8 with exact gr_down_q8_fast_kernel ssp order.
    float ssp[P];
#pragma unroll
    for (int k = 0; k < P; ++k) ssp[k] = 0.0f;
    static_assert(Q8_KC / 4 <= THREADS, "one staging chunk per thread");
    if (t < Q8_KC / 4) {
        const int col = kc * Q8_KC + 4 * t;
        const float4 g = __ldg(reinterpret_cast<const float4*>(m.a[0].w_norm + col));
#pragma unroll
        for (int k0 = 0; k0 < T; k0 += 4) {
            float4 rr[4], bb[4];
            float gwk[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int k = k0 + j;
                if (k < T) {
                    const FusedGrArgs& a = m.a[k];
                    rr[j] = *reinterpret_cast<const float4*>(a.R + col);
                    gwk[j] = 0.0f;
                    if (a.apply) {
                        bb[j] = *reinterpret_cast<const float4*>(a.bo_prev + (col - c * N));
                        gwk[j] = 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC);
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int k = k0 + j;
                if (k < T) {
                    float4 r = rr[j];
                    if (m.a[k].apply) {
                        const float4 b = bb[j];
                        r.x = fmaf(b.x, gwk[j], r.x); r.y = fmaf(b.y, gwk[j], r.y);
                        r.z = fmaf(b.z, gwk[j], r.z); r.w = fmaf(b.w, gwk[j], r.w);
                    }
#if STRATA_GR_FAST_SSP_LOCKED
                    if (rg == 0) ssp[k] = gr_ssp4_locked(r, GR_SSP_X_FIRST && T <= 2);   // locked FMA order (prevents CUDA 13.x contraction drift)
#else
                    if (rg == 0) {
                        if constexpr (GR_SSP_X_FIRST && T <= 2) ssp[k] = gr_ssp4_locked(r, true);
                        else ssp[k] += gr_ssp4_released(r);
                    }
#endif
                    *reinterpret_cast<float4*>(&xs[k][4 * t]) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
                }
            }
        }
    }
    if (rg == 0) {
        const float v = tsum<P>(ssp, lane);
        if (owner) red[warp][tk] = v;
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += red[w][t];
        ssg[t * Q8_NKC + kc] = s;
    }
    if (nrows == 0) return;

    const uint8_t* soa_q_base = m.a[0].q8_down;
    const uint16_t* soa_d_base = reinterpret_cast<const uint16_t*>(m.a[0].q8_down + (size_t) LR * D);

#pragma unroll 1
    for (int r = 0; r < RPW; ++r) {
        if (r >= nrows) break;
        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;
        if (inj) {
#pragma unroll
            for (int s = 0; s < Q8_SPB; ++s) {
                const int v = 32 * (4 * s + bl) + 4 * sub;
                float4 w;
                if (inj_bf16) {
                    const uint2 b = *reinterpret_cast<const uint2*>(m.a[0].w_inject + (size_t) row0 * D + (size_t) kc * Q8_KC + v);
                    w = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                    __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
                } else {
                    const uint8_t* blk = m.a[0].q8_inject + (size_t) row0 * (D / 32) * Q8B +
                                         (size_t) kc * (Q8_KC / 32) * Q8B + (4 * s + bl) * Q8B;
                    const float dw = q8_half(q8_ld16(blk));
                    const uint32_t qv = q8_ld16(blk + 2 + 4 * sub) | (q8_ld16(blk + 4 + 4 * sub) << 16);
                    w = q8_four(qv, dw);
                }
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const float4 x = *reinterpret_cast<const float4*>(&xs[k][v]);
                    acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                    acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
                }
            }
        } else {
            const uint4* q4_base = reinterpret_cast<const uint4*>(
                soa_q_base + (size_t) (row0 + r) * D + (size_t) kc * Q8_KC);
            const uint16_t* d_base = soa_d_base + (size_t) (row0 + r) * (D / 32) + (size_t) kc * (Q8_KC / 32);
            const uint4 c0 = hc_soa_ld_u4_cs(q4_base + lane);
            const uint4 c1 = hc_soa_ld_u4_cs(q4_base + 32 + lane);
            const float my_d = q8_half(hc_soa_ld_u16_cs(d_base + lane));
            const uint32_t qs[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
            for (int s = 0; s < Q8_SPB; ++s) {
                const int bidx = 4 * s + bl;
                const float dw = __shfl_sync(0xffffffffu, my_d, bidx);
                const float4 w = q8_four(qs[s], dw);
                const int v = 32 * bidx + 4 * sub;
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const float4 x = *reinterpret_cast<const float4*>(&xs[k][v]);
                    acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                    acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
                }
            }
        }
        const int prow = inj ? LR + warp : row0 + r;
        const float v = tsum<P>(acc, lane);
        if (owner) part[((size_t) tk * Q8_NKC + kc) * PR + prow] = v;
    }
#ifdef STRATA_Q4_LITE
    if constexpr (PREFETCH_UP) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        if (m.a[0].q8_up != nullptr) {
            constexpr size_t UP_BYTES = (size_t) HC * N * (LR + LR / 16);
            const size_t nblk = (size_t) gridDim.x * (size_t) gridDim.y;
            const size_t bid = (size_t) blockIdx.y * (size_t) gridDim.x + (size_t) blockIdx.x;
            const size_t chunk = ((UP_BYTES / nblk) + 127u) & ~size_t(127u);
            const size_t off0 = bid * chunk;
            const uint8_t* base = m.a[0].q8_up;
            for (size_t off = (size_t) threadIdx.x * 128u; off < chunk && off0 + off < UP_BYTES; off += (size_t) THREADS * 128u) {
                asm volatile("prefetch.global.L2 [%0];" ::"l"(base + off0 + off));
            }
        }
#endif
    }
#endif
}

template <int T>
__global__ void __launch_bounds__(UP_SOA_THREADS, 1)
gr_up_q8_soa128_fp32_kernel(GrMulti m, const float* __restrict__ part, const float* __restrict__ ssg) {
    constexpr int P = pow2_ceil(T);
    constexpr int RPW8 = HC * UP_SOA_COLS / UP_SOA_WARPS;
    static_assert(RPW8 == 8 && Q8_UPS == 2 && LR == 256, "sm75 SoA128 up geometry");
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float rsS[T][HC];
    __shared__ float g[T][HC][UP_SOA_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UP_SOA_COLS;
    const int bl = lane >> 3;
    const int tk = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(tk) && tk < T;

    const uint4* q_base = reinterpret_cast<const uint4*>(m.a[0].q8_up) + (((size_t) blockIdx.x * UP_SOA_WARPS + warp) * 4) * 32;
    const uint16_t* d_base = reinterpret_cast<const uint16_t*>(m.a[0].q8_up + (size_t) HC * N * LR) +
                             ((size_t) blockIdx.x * UP_SOA_WARPS + warp) * 64;
    const uint4 pair0 = hc_soa_ld_u4_cs(q_base + lane);
    const uint4 pair1 = hc_soa_ld_u4_cs(q_base + 32 + lane);
    const float my_d0 = q8_half(hc_soa_ld_u16_cs(d_base + lane));
    const float my_d1 = q8_half(hc_soa_ld_u16_cs(d_base + 32 + lane));

    if (t < T * HC) {
        const int k = t / HC, c = t - k * HC;
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + c * Q8_CPS + j];
        const float r = rsqrtf(ss / (float) N + m.a[k].eps);
        rsS[k][c] = r;
        if (blockIdx.x == 0) m.a[k].rs[c] = r;
    }
    __syncthreads();
    for (int i = t; i < T * PR; i += UP_SOA_THREADS) {
        const int k = i / PR, r = i - k * PR;
        if (r >= LR && (blockIdx.x != 0 || (m.a[k].w_inject == nullptr && m.a[k].q8_inject == nullptr))) continue;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
            sum = fmaf(rsS[k][c], p, sum);
        }
        if (r < LR) {
            const float x = sum / (float) HC;
            lo[k][r] = x / (1.0f + __expf(-x));
        } else {
            m.a[k].inject_out[r - LR] = sum;
        }
    }
    __syncthreads();
    const uint4 pair2 = hc_soa_ld_u4_cs(q_base + 64 + lane);
    const uint4 pair3 = hc_soa_ld_u4_cs(q_base + 96 + lane);

    auto eval_row = [&](int qq, uint32_t q0, uint32_t q1, float my_d) {
        const int r = warp + qq * UP_SOA_WARPS;
        const int c = r / UP_SOA_COLS, dd = r - c * UP_SOA_COLS, i = c * N + d0 + dd;
        const int dqq = (qq & 3) * 8;
        const float d0_w = __shfl_sync(0xffffffffu, my_d, dqq + bl);
        const float d1_w = __shfl_sync(0xffffffffu, my_d, dqq + 4 + bl);
        const float4 w0 = q8_four(q0, d0_w);
        const float4 w1 = q8_four(q1, d1_w);
        float rv = 0.0f, wn = 0.0f, bo = 0.0f, ip = 0.0f;
        bool apply = false;
        if (owner) {
            const FusedGrArgs& a = m.a[tk];
            rv = a.R[i];
            wn = a.w_norm[i];
            apply = a.apply;
            if (apply) { bo = a.bo_prev[d0 + dd]; ip = a.inj_prev[c]; }
        }
        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float4 x0 = *reinterpret_cast<const float4*>(&lo[k][4 * lane]);
            acc[k] = fmaf(w0.x, x0.x, acc[k]); acc[k] = fmaf(w0.y, x0.y, acc[k]);
            acc[k] = fmaf(w0.z, x0.z, acc[k]); acc[k] = fmaf(w0.w, x0.w, acc[k]);
            const float4 x1 = *reinterpret_cast<const float4*>(&lo[k][128 + 4 * lane]);
            acc[k] = fmaf(w1.x, x1.x, acc[k]); acc[k] = fmaf(w1.y, x1.y, acc[k]);
            acc[k] = fmaf(w1.z, x1.z, acc[k]); acc[k] = fmaf(w1.w, x1.w, acc[k]);
        }
        const float mine = tsum<P>(acc, lane);
        if (owner) {
            if (apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                m.a[tk].R_out[i] = rv;
            }
            const float x = rv * wn * rsS[tk][c];
            g[tk][c][dd] = x * sigmoidf_(mine);
        }
    };
    eval_row(0, pair0.x, pair0.y, my_d0);
    eval_row(1, pair0.z, pair0.w, my_d0);
    eval_row(2, pair1.x, pair1.y, my_d0);
    eval_row(3, pair1.z, pair1.w, my_d0);
    eval_row(4, pair2.x, pair2.y, my_d1);
    eval_row(5, pair2.z, pair2.w, my_d1);
    eval_row(6, pair3.x, pair3.y, my_d1);
    eval_row(7, pair3.z, pair3.w, my_d1);

    __syncthreads();
    const bool want_q8 = (m.a[0].q8_mixed != nullptr);
    for (int i = t; i < T * UP_SOA_COLS; i += UP_SOA_THREADS) {
        const int k = i >> 5, col = i & 31;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) sum += g[k][c][col];
        const float mv = sum / (float) HC;
        m.a[k].mixed[d0 + col] = mv;
        if (want_q8) g[k][0][col] = mv;
    }
    if (want_q8) {
        __syncthreads();
        if (warp < T) {
            const float xi = g[warp][0][lane];
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            const float d = q8_1_finite(q81_div(amax, 127.0f));
            const int8_t q = q8_1_quant(xi, d, amax);
            GrQ81* y = reinterpret_cast<GrQ81*>(m.a[warp].q8_mixed) + d0 / 32;
            y->qs[lane] = q;
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
    }
}

// K1b Winner: UP_COLS=4 (512 CTAs, 4 warps = 128 threads), MINBLK=4, SoA16_DIRECT (0 weight SMEM),
// EVICT=1 (__ldcs before pdl_wait), LO_CACHE=0 (direct L2 read of mid_* after pdl_wait),
// + 8-CTA DSM cluster Q8_1 epilogue (or 4-warp fallback). 0-ULP bitwise identical to gr_up_q8_tc_kernel.
template <int T, bool CLUSTER_Q8>
__global__ void __launch_bounds__(128, 4)
gr_up_q8_soa4_kernel(GrMulti m, const float* part, const float* ssg) {
#if STRATA_GR_Q8_TC_SM80
    (void) part;
    constexpr int NB_UP = LR / 32;  // 8
    __shared__ float p_acc[4][HC][T][4];
    __shared__ float s_mix[CLUSTER_Q8 ? T : 1][CLUSTER_Q8 ? 4 : 1];

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * 4;
    const int kh = warp;
    const int b0 = kh * 2, b1 = b0 + 1;
    const int g = lane >> 2, tig = lane & 3;
    const int t0 = 2 * tig, t1 = t0 + 1;

    // 1. Issue 2x coalesced 16B LDG.128 + 1x warp-coalesced scale load BEFORE pdl_wait()!
    const size_t widx = ((size_t) blockIdx.x * 4 + warp) * 32 + lane;
    const uint4* qptr = reinterpret_cast<const uint4*>(m.a[0].q8_up) + widx * 2;
    const uint16_t* dptr = reinterpret_cast<const uint16_t*>(m.a[0].q8_up + (size_t) HC * N * LR) +
                           ((size_t) blockIdx.x * 4 + warp) * 32;
    const uint4 frag_b0 = hc_soa_ld_u4_cs(qptr);
    const uint4 frag_b1 = hc_soa_ld_u4_cs(qptr + 1);
    const float my_d = q8_half(hc_soa_ld_u16_cs(dptr + lane));

    pdl_wait();

    // 2. Direct L2 reads of mid_rs / mid_lod / mid_loq (non-__ldg so compiler never hoists above pdl_wait!).
    const float* STRATA_PDL_RESTRICT mid_rs = ssg + (size_t) T * Q8_NKC;
    const float* STRATA_PDL_RESTRICT mid_lod = mid_rs + (size_t) T * HC;
    const int8_t* STRATA_PDL_RESTRICT mid_loq = reinterpret_cast<const int8_t*>(mid_lod + (size_t) T * NB_UP);

    const float dw0_b0 = __shfl_sync(0xffffffffu, my_d, g);
    const float dw1_b0 = __shfl_sync(0xffffffffu, my_d, 8 + g);
    const float dw0_b1 = __shfl_sync(0xffffffffu, my_d, 16 + g);
    const float dw1_b1 = __shfl_sync(0xffffffffu, my_d, 24 + g);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    {
        const uint32_t bv0 = (g < T) ? *reinterpret_cast<const uint32_t*>(mid_loq + (size_t) g * LR + b0 * 32 + tig * 4) : 0u;
        const uint32_t bv1 = (g < T) ? *reinterpret_cast<const uint32_t*>(mid_loq + (size_t) g * LR + b0 * 32 + 16 + tig * 4) : 0u;
        int32_t d[4] = {0, 0, 0, 0};
        gr_mma_s8_m16n8k32(d, frag_b0.x, frag_b0.y, frag_b0.z, frag_b0.w, bv0, bv1);
        if (t0 < T) { const float dx0 = mid_lod[t0 * NB_UP + b0]; acc[0] = fmaf(dw0_b0 * dx0, (float) d[0], acc[0]); acc[2] = fmaf(dw1_b0 * dx0, (float) d[2], acc[2]); }
        if (t1 < T) { const float dx1 = mid_lod[t1 * NB_UP + b0]; acc[1] = fmaf(dw0_b0 * dx1, (float) d[1], acc[1]); acc[3] = fmaf(dw1_b0 * dx1, (float) d[3], acc[3]); }
    }
    {
        const uint32_t bv0 = (g < T) ? *reinterpret_cast<const uint32_t*>(mid_loq + (size_t) g * LR + b1 * 32 + tig * 4) : 0u;
        const uint32_t bv1 = (g < T) ? *reinterpret_cast<const uint32_t*>(mid_loq + (size_t) g * LR + b1 * 32 + 16 + tig * 4) : 0u;
        int32_t d[4] = {0, 0, 0, 0};
        gr_mma_s8_m16n8k32(d, frag_b1.x, frag_b1.y, frag_b1.z, frag_b1.w, bv0, bv1);
        if (t0 < T) { const float dx0 = mid_lod[t0 * NB_UP + b1]; acc[0] = fmaf(dw0_b1 * dx0, (float) d[0], acc[0]); acc[2] = fmaf(dw1_b1 * dx0, (float) d[2], acc[2]); }
        if (t1 < T) { const float dx1 = mid_lod[t1 * NB_UP + b1]; acc[1] = fmaf(dw0_b1 * dx1, (float) d[1], acc[1]); acc[3] = fmaf(dw1_b1 * dx1, (float) d[3], acc[3]); }
    }

    const int s0 = g >> 2;
    const int s1 = 2 + s0;
    const int dd_m = g & 3;
    if (t0 < T) { p_acc[kh][s0][t0][dd_m] = acc[0]; p_acc[kh][s1][t0][dd_m] = acc[2]; }
    if (t1 < T) { p_acc[kh][s0][t1][dd_m] = acc[1]; p_acc[kh][s1][t1][dd_m] = acc[3]; }
    __syncthreads();

    // 3. Epilogue: 1 half-warp (16 threads) per token (4 streams x 4 cols).
    const int tk = t >> 4;
    if (tk < T) {
        const int sc = (t >> 2) & 3;
        const int dd = t & 3;
        const int r_idx = sc * N + d0 + dd;
        const float dot = (p_acc[0][sc][tk][dd] + p_acc[1][sc][tk][dd]) +
                          (p_acc[2][sc][tk][dd] + p_acc[3][sc][tk][dd]);
        const FusedGrArgs& a = m.a[tk];
        float rv = a.R[r_idx];
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[sc] / (float) HC);
            rv = fmaf(a.bo_prev[d0 + dd], gw, rv);
            a.R_out[r_idx] = rv;
        }
        const float wn = __ldg(a.w_norm + r_idx);
        const float rs = mid_rs[tk * HC + sc];
        const float g0 = (rv * wn * rs) * sigmoidf_(dot);
        const unsigned hm = (lane < 16) ? 0x0000ffffu : 0xffff0000u;
        const float g1 = __shfl_down_sync(hm, g0, 4, 16);
        const float g2 = __shfl_down_sync(hm, g0, 8, 16);
        const float g3 = __shfl_down_sync(hm, g0, 12, 16);
        if (sc == 0) {
            float sum = 0.0f;
            sum += g0; sum += g1; sum += g2; sum += g3;
            const float mv = sum / (float) HC;
            a.mixed[d0 + dd] = mv;
            if constexpr (CLUSTER_Q8) s_mix[tk][dd] = mv;
        }
    }

    // 4. Q8_1 epilogue: 8-CTA DSM cluster (zero atomics, zero __threadfence, zero DRAM readback).
    if constexpr (CLUSTER_Q8) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        gr_cl_arrive();
        gr_cl_wait();
        const unsigned rank = gr_cl_rank();
        float xi0 = 0.0f, xi1 = 0.0f;
        if (rank == 0u) {
            const unsigned sr = (unsigned) (lane >> 2);
            const int dd = lane & 3;
            if (warp < T) {
                const float* pm = (sr == 0u) ? &s_mix[warp][0] : gr_cl_map(&s_mix[warp][0], sr);
                xi0 = pm[dd];
            }
            if constexpr (T > 4) {
                if (warp + 4 < T) {
                    const float* pm = (sr == 0u) ? &s_mix[warp + 4][0] : gr_cl_map(&s_mix[warp + 4][0], sr);
                    xi1 = pm[dd];
                }
            }
        }
        gr_cl_arrive();
        gr_cl_wait();
        if (rank == 0u) {
            auto quant_store = [&](int tok_i, float xi) {
                float amax = fabsf(xi), sum = xi;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                const float d = q8_1_finite(q81_div(amax, 127.0f));
                const int8_t q = q8_1_quant(xi, d, amax);
                GrQ81* y = reinterpret_cast<GrQ81*>(m.a[tok_i].q8_mixed) + (d0 / 32);
                y->qs[lane] = q;
                if (lane == 0) y->ds = q8_1_ds(d, sum);
            };
            if (warp < T) quant_store(warp, xi0);
            if constexpr (T > 4) {
                if (warp + 4 < T) quant_store(warp + 4, xi1);
            }
        }
#else
        __trap();
#endif
    } else {
        if (m.a[0].q8_mixed != nullptr) gr_q8_tail_n_4w<8>(m, d0);
    }
#else
    (void) m; (void) part; (void) ssg;
#endif
}

template <int T>
static bool gr_up_soa4_cluster_ok() {
    static std::atomic<int> ok[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    int cur = ok[dev].load(std::memory_order_acquire);
    if (cur == 0) {
        cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
        int major = 0, clusters = 0;
        cudaFuncAttributes fa{};
        cudaLaunchConfig_t probe{};
        cudaLaunchAttribute pat[1];
        pat[0].id = cudaLaunchAttributeClusterDimension;
        pat[0].val.clusterDim.x = 8;
        pat[0].val.clusterDim.y = 1;
        pat[0].val.clusterDim.z = 1;
        probe.gridDim = dim3(N / 4, 1, 1);
        probe.blockDim = dim3(128, 1, 1);
        probe.dynamicSmemBytes = 0;
        probe.attrs = pat;
        probe.numAttrs = 1;
        const bool good = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          strata::cc_major_of(major) >= 9 &&
                          cudaFuncGetAttributes(&fa, gr_up_q8_soa4_kernel<T, true>) == cudaSuccess &&
                          fa.ptxVersion >= 90 && fa.binaryVersion >= 90 &&
                          cudaOccupancyMaxActiveClusters(&clusters, gr_up_q8_soa4_kernel<T, true>, &probe) == cudaSuccess &&
                          clusters >= 1;
        if (!good) (void) cudaGetLastError();
        if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&prev_mode);
        cur = good ? 1 : -1;
        ok[dev].store(cur, std::memory_order_release);
    }
    return cur > 0;
}

template <int T>
static void launch_gr_up_soa4(const GrMulti& m, const float* part, const float* ssg, cudaStream_t st) {
    constexpr int BLOCKS = N / 4;
    if (m.a[0].q8_mixed != nullptr && (BLOCKS % 8 == 0) && gr_up_soa4_cluster_ok<T>()) {
        cudaLaunchConfig_t cfg{};
        cudaLaunchAttribute at[2];
        int n_attr = 0;
        at[n_attr].id = cudaLaunchAttributeClusterDimension;
        at[n_attr].val.clusterDim.x = 8;
        at[n_attr].val.clusterDim.y = 1;
        at[n_attr].val.clusterDim.z = 1;
        ++n_attr;
        if (pdl_scope() && pdl_launch_ok((const void*) gr_up_q8_soa4_kernel<T, true>, st)) {
            at[n_attr].id = cudaLaunchAttributeProgrammaticStreamSerialization;
            at[n_attr].val.programmaticStreamSerializationAllowed = 1;
            ++n_attr;
        }
        cfg.gridDim = dim3(BLOCKS, 1, 1);
        cfg.blockDim = dim3(128, 1, 1);
        cfg.dynamicSmemBytes = 0;
        cfg.stream = st;
        cfg.attrs = at;
        cfg.numAttrs = n_attr;
        if (cudaLaunchKernelEx(&cfg, gr_up_q8_soa4_kernel<T, true>, m, part, ssg) == cudaSuccess) {
            return;
        }
        (void) cudaGetLastError();
    }
    launch_pdl(gr_up_q8_soa4_kernel<T, false>, dim3(BLOCKS), dim3(128), 0, st, m, part, ssg);
}

static bool hc_soa128_device_ok() {
    if constexpr (N != 2048 || HC != 4 || LR != 256) return false;
    static std::atomic<int> ok[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    int cur = ok[dev].load(std::memory_order_acquire);
    if (cur == 0) {
        cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
        int ma = 0;
        cudaFuncAttributes fa{};
        const bool good = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          strata::cc_major_of(ma) >= 8 &&
                          cudaFuncGetAttributes(&fa, gr_up_q8_soa4_kernel<1, false>) == cudaSuccess &&
                          fa.ptxVersion >= 80 && fa.binaryVersion >= 80;
        if (!good) (void) cudaGetLastError();
        if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&prev_mode);
        cur = good ? 1 : -1;
        ok[dev].store(cur, std::memory_order_release);
    }
    return cur > 0;
}
}  // namespace
#endif

static int hc_q8_tc_mode() {
#if defined(__HIPCC__)
    return 0;
#else
    static const int env = [] {
        const char* v = std::getenv("STRATA_HC_Q8_TC");
        if (v == nullptr || v[0] == '\0') return -1;
        return std::atoi(v);
    }();
    if (env == 0) return 0;
    static int ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return 0; }
    if (ok[dev] == 0) {
        int ma = 0;
        const bool good = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          strata::cc_major_of(ma) >= 8;
        if (!good) (void) cudaGetLastError();
        ok[dev] = good ? 1 : -1;
    }
    if (ok[dev] <= 0) return 0;
    return env > 0 ? env : 1;   // default 1 (exact gr_down_q8_fast + 320-CTA uint4 INT8 TC gr_up_q8_tc) on sm_80+ CUDA (STRATA_HC_Q8_TC=0 disables)
#endif
}

static bool hc_q8_sm80_fast() {
#if defined(__HIPCC__)
    return false;
#else
    static int ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    if (ok[dev] == 0) {
        int ma = 0;
        const bool good = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          strata::cc_major_of(ma) >= 8;
        if (!good) (void) cudaGetLastError();
        ok[dev] = good ? 1 : -1;
    }
    return ok[dev] > 0;
#endif
}

#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
// Opt-in 0-ULP decoupled Q8_0 HC up path (STRATA_HC_Q8_UP_FAST=1 with 4-CTA DSM cluster, =2 without cluster).
// Pairs exact-FP32 launch_down_fast_pfs<T> (stacks automatically with STRATA_GR_DOWN_NOSPILL=1) with
// gr_up_q8_tc_q4_fast_kernel (FROM_MID=false at T=1, gr_mid + FROM_MID=true at T>=2).
static int hc_q8_up_fast_mode() {
    if constexpr (N != 2048 || HC != 4 || LR != 256) return 0;
    if (!strata::core::q4_opt_enabled()) return 0;
    const char* v = std::getenv("STRATA_HC_Q8_UP_FAST");
    if (v == nullptr || v[0] == '\0') return 0;
    const int x = std::atoi(v);
    return x > 0 ? x : 0;
}

static bool hc_q8_up_fast_sm80_ok() {
    static std::atomic<int> bin_ok[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    int cur = bin_ok[dev].load(std::memory_order_acquire);
    if (cur == 0) {
        cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
        cudaFuncAttributes fa{};
        const bool ok = cudaFuncGetAttributes(&fa, gr_up_q8_tc_q4_fast_kernel<1, false, false>) == cudaSuccess &&
                        fa.binaryVersion >= 80 && fa.ptxVersion >= 80;
        if (!ok) (void) cudaGetLastError();
        if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&prev_mode);
        cur = ok ? 1 : -1;
        bin_ok[dev].store(cur, std::memory_order_release);
    }
    return cur > 0;
}

template <int T, bool FROM_MID>
static bool hc_q8_up_fast_cluster_ok() {
    static std::atomic<int> ok[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    int cur = ok[dev].load(std::memory_order_acquire);
    if (cur == 0) {
        cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
        int major = 0, clusters = 0;
        cudaFuncAttributes fa{};
        cudaLaunchConfig_t probe{};
        cudaLaunchAttribute pat[1];
        pat[0].id = cudaLaunchAttributeClusterDimension;
        pat[0].val.clusterDim.x = 4;
        pat[0].val.clusterDim.y = 1;
        pat[0].val.clusterDim.z = 1;
        probe.gridDim = dim3(UP8_BLOCKS, 1, 1);
        probe.blockDim = dim3(THREADS, 1, 1);
        probe.dynamicSmemBytes = 0;
        probe.attrs = pat;
        probe.numAttrs = 1;
        const bool good = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          strata::cc_major_of(major) >= 9 &&
                          cudaFuncGetAttributes(&fa, gr_up_q8_tc_q4_fast_kernel<T, FROM_MID, true>) == cudaSuccess &&
                          fa.ptxVersion >= 90 && fa.binaryVersion >= 90 &&
                          cudaOccupancyMaxActiveClusters(&clusters, gr_up_q8_tc_q4_fast_kernel<T, FROM_MID, true>,
                                                         &probe) == cudaSuccess &&
                          clusters >= 1;
        if (!good) (void) cudaGetLastError();
        if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&prev_mode);
        cur = good ? 1 : -1;
        ok[dev].store(cur, std::memory_order_release);
    }
    return cur > 0;
}

template <int T, bool FROM_MID>
static void launch_hc_q8_up_fast(const GrMulti& m, const float* part, const float* ssg, cudaStream_t st,
                                 bool use_cluster) {
    if (use_cluster && m.a[0].q8_mixed != nullptr && (UP8_BLOCKS % 4 == 0) &&
        hc_q8_up_fast_cluster_ok<T, FROM_MID>()) {
        cudaLaunchConfig_t cfg{};
        cudaLaunchAttribute at[2];
        int n_attr = 0;
        at[n_attr].id = cudaLaunchAttributeClusterDimension;
        at[n_attr].val.clusterDim.x = 4;
        at[n_attr].val.clusterDim.y = 1;
        at[n_attr].val.clusterDim.z = 1;
        ++n_attr;
        if constexpr (FROM_MID) {
            if (pdl_scope() && pdl_launch_ok((const void*) gr_up_q8_tc_q4_fast_kernel<T, FROM_MID, true>, st)) {
                at[n_attr].id = cudaLaunchAttributeProgrammaticStreamSerialization;
                at[n_attr].val.programmaticStreamSerializationAllowed = 1;
                ++n_attr;
            }
        }
        cfg.gridDim = dim3(UP8_BLOCKS, 1, 1);
        cfg.blockDim = dim3(THREADS, 1, 1);
        cfg.dynamicSmemBytes = 0;
        cfg.stream = st;
        cfg.attrs = at;
        cfg.numAttrs = n_attr;
        if (cudaLaunchKernelEx(&cfg, gr_up_q8_tc_q4_fast_kernel<T, FROM_MID, true>, m, part, ssg) == cudaSuccess) {
            return;
        }
        (void) cudaGetLastError();
    }
    if constexpr (FROM_MID) {
        launch_pdl(gr_up_q8_tc_q4_fast_kernel<T, FROM_MID, false>, dim3(UP8_BLOCKS), dim3(THREADS), 0, st, m, part, ssg);
    } else {
        gr_up_q8_tc_q4_fast_kernel<T, FROM_MID, false><<<UP8_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
    }
}
#endif

static int hc_q8_bf16tc_mode() {
#if defined(__HIPCC__)
    return 0;
#else
    static const int env = [] {
        const char* v = std::getenv("STRATA_HC_Q8_BF16TC");
        if (v == nullptr || v[0] == '\0') return -1;
        return std::atoi(v);
    }();
    if (env == 0) return 0;
    if (!hc_q8_sm80_fast()) return 0;
    return env > 0 ? env : 1;   // fallback when STRATA_HC_Q8_TC=0
#endif
}

// STRATA_GR_DOWN_RPW=1|2|4 (default 1 for T = 1, 4 for windows; the variable sets every T): rows per warp of the down kernel; fewer rows per warp = more blocks (the T = 1 decode read runs 72 blocks on a 170-SM card).  The per-row arithmetic does not depend on it.
// STRATA_GR_DOWN_NOSPILL=1 (opt-in, default 0, CUDA only): zero-spill 0-ULP per-T schedule when STRATA_GR_DOWN_RPW is unset (T=1 orig rpw=1, T=2 nospill rpw=1 prefetch, T=3..7 orig rpw=2, T=8 nospill rpw=2 streaming; STACK:0 LOCAL:0 on sm_86 and sm_120).
template <int T>
static void launch_down_fast_pfs(const GrMulti& m, float* part, float* ssg, cudaStream_t st) {
    static const int rpw_env = [] {
        const char* v = std::getenv("STRATA_GR_DOWN_RPW");
        if (v == nullptr) return -1;
        const int x = std::atoi(v);
        return (x == 1 || x == 2) ? x : 4;
    }();
#if !defined(__HIPCC__)
    static const bool nospill_env = [] {
        const char* v = std::getenv("STRATA_GR_DOWN_NOSPILL");
        return v != nullptr && v[0] == '1';
    }();
    if (rpw_env < 0 && nospill_env) {
        if constexpr (T == 1) {
            gr_down_q8_fast_kernel<1, 1, true><<<dim3(LR / (WARPS * 1) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
        } else if constexpr (T == 2) {
            gr_down_q8_nospill_kernel<2, 1, false><<<dim3(LR / (WARPS * 1) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
        } else if constexpr (T <= 7) {
            gr_down_q8_fast_kernel<T, 2, true><<<dim3(LR / (WARPS * 2) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
        } else {
            gr_down_q8_nospill_kernel<T, 2, true><<<dim3(LR / (WARPS * 2) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
        }
        return;
    }
#endif
    const int rpw = (rpw_env > 0) ? rpw_env : (T == 1 ? 1 : 4);
    if (rpw == 2) gr_down_q8_fast_kernel<T, 2, true><<<dim3(LR / (WARPS * 2) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
    else if (rpw == 1) gr_down_q8_fast_kernel<T, 1, true><<<dim3(LR / (WARPS * 1) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
    else gr_down_q8_fast_kernel<T, 4, true><<<dim3(LR / (WARPS * 4) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
}

template <int T> void launch_q8_t(const GrMulti& m, float* part, float* ssg, cudaStream_t st, unsigned long long* stamp_buf,
                                  int stamp_i0) {
    // High-wave coalesced INT8 TC path (default on sm_80+ CUDA; STRATA_HC_Q8_TC=0 disables, =1 uses fast down + TC up,
    // =2 uses TC down (336 CTAs, uint2 coalesced) + TC up (320 CTAs, uint4 coalesced)).
    const int tc_mode = hc_q8_tc_mode();
#if defined(STRATA_Q4_OPT)
    if constexpr (N == 2048 && HC == 4 && LR == 256) {
        static_assert(!(N == 2048 && HC == 4 && LR == 256) ||
                      ((LR / 32) <= WARPS && PR % 4 == 0 && (Q8_NKC * PR + Q8_NKC + HC + (LR / 32) + LR / 4) <= D),
                      "q4_lite HC Q8 scratch layout exceeds allocation");
        const bool q4_sm80_bin = []() -> bool {
#if defined(__HIPCC__)
            return false;
#else
            static std::atomic<int> bin_ok[64]{};
            int dev = 0;
            if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
            int cur = bin_ok[dev].load(std::memory_order_acquire);
            if (cur == 0) {
                cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
                const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
                cudaFuncAttributes fa{};
                const bool ok = cudaFuncGetAttributes(&fa, gr_up_q8_tc_q4_8_kernel<1, false>) == cudaSuccess &&
                                fa.binaryVersion >= 80 && fa.ptxVersion >= 80;
                if (!ok) (void) cudaGetLastError();
                if (swapped) cudaThreadExchangeStreamCaptureMode(&prev_mode);
                cur = ok ? 1 : -1;
                bin_ok[dev].store(cur, std::memory_order_release);
            }
            return cur > 0;
#endif
        }();
#if !defined(__HIPCC__)
        if (fused_gr_hc_soa128_enabled() &&
            hc_soa128_lookup(m.a[0].q8_down) == 1 &&
            hc_soa128_lookup(m.a[0].q8_up) == 3) {
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
            gr_down_q8_soa128_kernel<T><<<dim3(LR / (WARPS * 2) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
            gr_up_q8_soa128_fp32_kernel<T><<<UP_SOA_BLOCKS, UP_SOA_THREADS, 0, st>>>(m, part, ssg);
            return;
        }
        if (tc_mode == 1 && fused_gr_hc_soa128_enabled() &&
            (reinterpret_cast<uintptr_t>(ssg) & 15u) == 0 &&
            hc_soa128_lookup(m.a[0].q8_down) == 1 &&
            hc_soa128_lookup(m.a[0].q8_up) == 2) {
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
#ifdef STRATA_Q4_LITE
            if (hc_l2_prefetch_enabled()) {
                gr_down_q8_soa128_kernel<T, true><<<dim3(LR / (WARPS * 2) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
            } else {
                gr_down_q8_soa128_kernel<T, false><<<dim3(LR / (WARPS * 2) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
            }
#else
            gr_down_q8_soa128_kernel<T><<<dim3(LR / (WARPS * 2) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
#endif
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
            launch_pdl(gr_mid_q8_tc_q4_fast_kernel<T>, dim3(T), dim3(THREADS), 0, st, m, part, ssg);
            launch_gr_up_soa4<T>(m, part, ssg, st);
            return;
        }
        const int fast_mode = hc_q8_fast_mode();
        if (tc_mode == 1 && fast_mode > 0 && q4_sm80_bin &&
            (reinterpret_cast<uintptr_t>(ssg) & 15u) == 0 &&
            (reinterpret_cast<uintptr_t>(m.a[0].q8_up) & 15u) == 0) {
            const bool use_cl = (fast_mode == 1);
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
            if constexpr (T <= 2) {
                gr_down_q8_q4_kernel<T, 1, false><<<dim3(LR / WARPS + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
            } else {
                gr_down_q8_q4_kernel<T, 2, true><<<dim3(LR / (WARPS * 2) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
            }
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
            if constexpr (T <= 2) {
                launch_gr_up_q4_fast<T, false>(m, part, ssg, st, use_cl);
            } else {
                launch_pdl(gr_mid_q8_tc_q4_fast_kernel<T>, dim3(T), dim3(THREADS), 0, st, m, part, ssg);
                launch_gr_up_q4_fast<T, true>(m, part, ssg, st, use_cl);
            }
            return;
        }
#endif
        if (tc_mode == 1 && q4_sm80_bin && (reinterpret_cast<uintptr_t>(ssg) & 15u) == 0 && hc_q8_sm120_q4_opt()) {
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
            if constexpr (T <= 2) {
                gr_down_q8_q4_kernel<T, 1, false><<<dim3(LR / WARPS + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
            } else {
                gr_down_q8_q4_kernel<T, 2, true><<<dim3(LR / (WARPS * 2) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
            }
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
            if constexpr (T <= 2) {
                gr_up_q8_tc_q4_8_kernel<T, false><<<UP8_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
            } else {
                gr_mid_q8_tc_q4_kernel<T><<<T, THREADS, 0, st>>>(m, part, ssg);
                gr_up_q8_tc_q4_8_kernel<T, true><<<UP8_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
            }
            return;
        }
    }
#endif
    if (tc_mode >= 1 && (LR % 32 == 0) && ((Q8_KC / 32) % 2 == 0) && ((LR / 32) % 2 == 0)) {
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
        if (tc_mode >= 2) {
            gr_down_q8_tc_kernel<T><<<dim3(LR / 16 + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
        } else {
            launch_down_fast_pfs<T>(m, part, ssg, st);
        }
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
        if constexpr (N == 2048 && HC == 4 && LR == 256) {
            const int up_fast = hc_q8_up_fast_mode();
            if (up_fast > 0 && hc_q8_up_fast_sm80_ok() &&
                (reinterpret_cast<uintptr_t>(ssg) & 15u) == 0 &&
                (reinterpret_cast<uintptr_t>(m.a[0].q8_up) & 15u) == 0) {
                const bool use_cl = (up_fast == 1);
                if constexpr (T == 1) {
                    launch_hc_q8_up_fast<1, false>(m, part, ssg, st, use_cl);
                } else {
                    gr_mid_q8_tc_q4_fast_kernel<T><<<T, THREADS, 0, st>>>(m, part, ssg);
                    launch_hc_q8_up_fast<T, true>(m, part, ssg, st, use_cl);
                }
                return;
            }
        }
#endif
        gr_up_q8_tc_kernel<T><<<UP8_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        return;
    }
    // Default on sm_80+ CUDA: exact-FP32 gr_down_q8_fast<T, 4, true> (fastest at T=1..8) + BF16 Tensor Core
    // gr_up_q8_bf16tc_kernel (full FP32 exponent range on SiLU(lo), bit-exact int8->bf16 LUT, coalesced weights;
    // STRATA_HC_Q8_BF16TC=0 falls back to scalar gr_up_q8_fast, =2 also uses BF16 TC for down).
    const int bf_mode = hc_q8_bf16tc_mode();
    if (bf_mode >= 1 && (LR % 32 == 0) && ((Q8_KC / 32) % 2 == 0) && ((LR / 32) % 2 == 0)) {
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
        if (bf_mode >= 2) {
            gr_down_q8_bf16tc_kernel<T><<<dim3(LR / 32 + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
        } else {
            launch_down_fast_pfs<T>(m, part, ssg, st);
        }
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
        gr_up_q8_bf16tc_kernel<T><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        return;
    }
    // On CUDA sm_80+, default to the exact-FP32-activation gr_down_q8_fast_kernel<T, 4, true> + gr_up_q8_fast_kernel
    // (transposed butterfly + prefetched Q8_0 weights; beats BF16 HC across T=1..8 with 0 KLD loss on force_check.py).
    static const int ts_env = [] { const char* v = std::getenv("STRATA_TSUM"); return v ? std::atoi(v) : -1; }();
    static const int pfs_env = [] { const char* v = std::getenv("STRATA_GR_Q8_PFS"); return v ? std::atoi(v) : -1; }();
    static const int down_mode = [] {
        const char* v = std::getenv("STRATA_GR_Q8_DOWN_MODE");
        const int x = v ? std::atoi(v) : 0;
        return (x == 1 || x == 2) ? x : 0;
    }();
    static const int up_cols = [] {
        const char* v = std::getenv("STRATA_GR_Q8_UP_COLS");
        const int x = v ? std::atoi(v) : 0;
        return (x == 16 || x == 8 || x == 4 || x == 2) ? x : 0;
    }();
    static const int up_mode = [] {
        const char* v = std::getenv("STRATA_GR_Q8_UP_MODE");
        return (v && std::atoi(v) == 2) ? 2 : 1;
    }();
    const bool ts = (ts_env >= 0) ? (ts_env != 0) : hc_q8_sm80_fast();
    const bool pfs = (pfs_env >= 0) ? (pfs_env != 0) : hc_q8_sm80_fast();
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
    if (ts && pfs) launch_down_fast_pfs<T>(m, part, ssg, st);
    else if (ts) {
#if !defined(__HIPCC__)
        if (down_mode == 2) gr_down_q8_sm70_v2_kernel<T, 4><<<dim3(LR / (WARPS * 4) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
        else if (down_mode == 1) gr_down_q8_sm70_kernel<T, 4, true><<<dim3(LR / (WARPS * 4) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
        else gr_down_q8_fast_kernel<T, 4><<<dim3(LR / (WARPS * 4) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
#else
        if (down_mode == 1) gr_down_q8_sm70_kernel<T, 4, true><<<dim3(LR / (WARPS * 4) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
        else gr_down_q8_fast_kernel<T, 4><<<dim3(LR / (WARPS * 4) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
#endif
    } else gr_down_q8_kernel<T><<<dim3(Q8_RG + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
#if !STRATA_GR_FAST_BUILD
    if (m.a[0].q8_mixed != nullptr && qfuse_hc_local()) {   // HIP (not gfx906): the block owns a q8_1 group
        static const int upg = [] { const char* v = std::getenv("STRATA_GR_Q32_G"); const int g = v ? std::atoi(v) : 1; return g == 2 || g == 4 || g == 8 ? g : 1; }();
        if (upg == 2) gr_up_q8_q32_kernel<T, 2><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m, part, ssg);
        else if (upg == 4) gr_up_q8_q32_kernel<T, 4><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m, part, ssg);
        else if (upg == 8) gr_up_q8_q32_kernel<T, 8><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m, part, ssg);
        else gr_up_q8_q32_kernel<T, 1><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m, part, ssg);
        return;
    }
#endif
    if (ts) {
        if (up_cols != 0 && (up_cols == UPM_COLS || m.a[0].q8_mixed == nullptr)) {
            gr_mid_q8_kernel<T><<<T, THREADS, 0, st>>>(m, part, ssg);
            switch (up_cols) {
                case 16:
#if !defined(__HIPCC__)
                    if (up_mode == 2) gr_up_q8_split_v2_kernel<T, 16><<<N / 16, THREADS, 0, st>>>(m);
                    else gr_up_q8_split_kernel<T, 16><<<N / 16, THREADS, 0, st>>>(m);
#else
                    gr_up_q8_split_kernel<T, 16><<<N / 16, THREADS, 0, st>>>(m);
#endif
                    break;
                case 8:  gr_up_q8_split_kernel<T, 8><<<N / 8, THREADS, 0, st>>>(m); break;
                case 4:  gr_up_q8_split_kernel<T, 4><<<N / 4, THREADS, 0, st>>>(m); break;
                case 2:  gr_up_q8_split_kernel<T, 2><<<N / 2, THREADS, 0, st>>>(m); break;
                default: gr_up_q8_fast_kernel<T, false><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg); break;
            }
        } else {
            gr_up_q8_fast_kernel<T, false><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        }
    } else gr_up_q8_kernel<T><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
}
void launch_q8(const GrMulti& m, float* scratch, cudaStream_t st, unsigned long long* stamp_buf, int stamp_i0) {
    float* part = scratch;
    float* ssg = scratch + (size_t) m.T * Q8_NKC * PR;
    switch (m.T) {
        case 1: launch_q8_t<1>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 2: launch_q8_t<2>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 3: launch_q8_t<3>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 4: launch_q8_t<4>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 5: launch_q8_t<5>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 6: launch_q8_t<6>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 7: launch_q8_t<7>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        default: launch_q8_t<8>(m, part, ssg, st, stamp_buf, stamp_i0); break;
    }
}

}  // namespace

#if STRATA_GR_FAST_BUILD
int g_gr_fast = -1;   // fused_gr_set_fast (the bench); -1 = STRATA_GR_FAST, else the card's default
static bool gr_fast() {
    static const int env = [] { const char* v = std::getenv("STRATA_GR_FAST"); return v ? (std::atoi(v) != 0 ? 1 : 0) : -1; }();
    if (g_gr_fast >= 0) return g_gr_fast != 0;
    if (env >= 0) return env != 0;
#if defined(__HIPCC__)
    return true;
#else
    { const char* v = std::getenv("STRATA_SM70_TABLE"); return cur_dev_volta() && v != nullptr && std::atoi(v) != 0; }   // PR 1401: opt-in   // CUDA: on Volta (V100-SXM2: 50.9 -> 46.7 us a read at T 1, bitwise); elsewhere opt-in
#endif
}
#else
int g_gr_fast = -1;
#endif
void fused_gr_set_fast(int on) { g_gr_fast = on; }

// STRATA_GR_V3: the stream-split hyper-connection read (gr_down_v3_kernel / gr_up_v3_kernel).  Another summation order than the default
// read (~1e-7; a greedy tie can flip, so the answers are not byte-identical to 0.2.6's).  0.2.7: ON by default on a compute capability 12.0
// card (RTX 50 / RTX PRO Blackwell: sm120_series.hpp, STRATA_SM120_PERF=0 turns the set off) with more than 13 GiB of memory, discrete;
// measured on the RTX PRO 5000 72 GB with every expert resident: code decode 245.1 -> 248.1 tok/s (+1.2%, identical tokens), a story prompt
// +6.4% (tokens changed, not a claim), held-out document prompt +4.3%, with STRATA_PROMPT_ATTN_IMMA=1 +1.5% decode / +1.6-1.8% prompt together,
// 5 pairs.  NOT a default elsewhere: it measured -3.0% / -5.9% on 2x RTX A4000 (sm_86) and +1.0% / -3.4% on an RTX 3060 (sm_86), and a 12 GB
// sm_120 card (RTX 5070: streams most experts, the read is a small share of its window) is unmeasured.  STRATA_GR_V3=0 / 1 forces it off / on
// on any card; never in a HIP build (gfx12 reports compute capability 12.0 too).  Decided per card, first asked in fused_gr_check (before any
// graph capture).
static bool gr_v3_default_on(int dev) {
#if defined(__HIPCC__)
    (void) dev;
    return false;
#else
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    if (dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        cudaDeviceProp p;
        const bool ok = cudaGetDeviceProperties(&p, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = ok && strata::gr_v3_default(false, p.major, p.minor, p.integrated != 0, (double) p.totalGlobalMem, strata::qwen_defaults_026()) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#endif
}


// BW-DENSE STRATA_GR_V3_PF: the v3 read's load-ordering variants, bitwise the kernels without them (gr_v3_screen: 0 differing, T 1-8).
// Bits 0-1 gr_down (1 = the staging's loads of every token in flight together, 2 = weight prefetch), bits 2-3 gr_up (1 = partial sums and
// per-row inputs loaded before use, 2 = weight prefetch), bits 4-5 gr_down rows a warp 2 / 4 (T <= 4).  Measured on the RTX PRO 5000 (cold
// weights, 16 sets, read = down + up): 5 (= down 1, up 1) is 4-8% faster at T 1-8 (T4 26.45 -> 24.90 us); weight prefetch and 2 / 4 rows a
// warp are slower (2 = +17% at T4) and stay off.  Default: 5 on a compute capability 12.0 card, 0 elsewhere (unmeasured there);
// STRATA_GR_V3_PF=0 restores the plain kernels, any value forces that mask.
static int v3_pf_mask() {
    static const int env = [] { const char* e = std::getenv("STRATA_GR_V3_PF"); return e != nullptr ? std::atoi(e) : -1; }();
    if (env >= 0) return env;
#if defined(__HIPCC__)
    return 0;
#else
    static int per_dev[64];   // 0 unknown, else mask + 1
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 0; }
    if (!per_dev[dev]) {
        int ma = 0, mi = 0;
        const bool ok = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = 1 + (ok ? strata::gr_v3_pf_default(ma, mi) : 0);
    }
    return per_dev[dev] - 1;
#endif
}
static int g_v3_pf_force = -1;   // fused_gr_v3_pf (tests, benchmarks): the mask for every read; -1 = STRATA_GR_V3_PF
// A kernel's dynamic shared memory opt-in (and its carveout) belongs to the DEVICE it is set on, not to the process: a layer split or a tensor-parallel run launches the
// same kernel on several cards, and a process-wide `static const bool once` set it on the first card that got there only.  The second card then launched past the
// 48 KB default and failed ("invalid argument", reported inside a graph capture as "operation failed due to a previous error during capture", 0 tokens).
// `done` is one flag per device; the first launch on each device sets the attributes (under a mutex: two cards' threads may arrive together).
template <class F>
static void set_attr_once_per_device(bool (&done)[64], F&& set) {
    static std::mutex mu;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); set(); return; }
    std::lock_guard<std::mutex> lk(mu);
    if (!done[dev]) {
        set();
        done[dev] = true;
    }
}
template <int K, int PF>
static void gr_down_pf_launch(const GrMulti& m, float* part, float* ssg, cudaStream_t st) {
    constexpr size_t sm = (size_t) K * N * sizeof(float);
    static bool done[64] = {};
    set_attr_once_per_device(done, [] {
        cudaFuncSetAttribute(gr_down_v3_kernel<1, K, true, 1, PF>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm);
        cudaFuncSetAttribute(gr_down_v3_kernel<1, K, true, 1, PF>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    });
    gr_down_v3_kernel<1, K, true, 1, PF><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
}
template <int PF>
static bool gr_down_pf_dispatch_k(int n_tok, const GrMulti& m, float* part, float* ssg, cudaStream_t st) {
    switch (n_tok) {
    case 1: gr_down_pf_launch<1, PF>(m, part, ssg, st); return true;
    case 2: gr_down_pf_launch<2, PF>(m, part, ssg, st); return true;
    case 3: gr_down_pf_launch<3, PF>(m, part, ssg, st); return true;
    case 4: gr_down_pf_launch<4, PF>(m, part, ssg, st); return true;
    case 5: gr_down_pf_launch<5, PF>(m, part, ssg, st); return true;
    case 6: gr_down_pf_launch<6, PF>(m, part, ssg, st); return true;
    case 7: if (kFusedGrMaxT >= 7) { gr_down_pf_launch<7, PF>(m, part, ssg, st); return true; } return false;
    case 8: if (kFusedGrMaxT >= 8) { gr_down_pf_launch<8, PF>(m, part, ssg, st); return true; } return false;
    default: return false;
    }
}
// the exact-T down kernels of 1..4 tokens with R2V rows a warp (2 or 4: half / a quarter of the blocks, each staging the stream's
// activations once for R2V times the rows; the same dots)
template <int K, int R2V>
static void gr_down_r2_launch(const GrMulti& m, float* part, float* ssg, cudaStream_t st) {
    constexpr size_t sm = (size_t) K * N * sizeof(float);
    gr_down_v3_kernel<1, K, true, R2V><<<dim3(LR / (WARPS * R2V) + 1, HC), THREADS, sm, st>>>(m, part, ssg);
}
// the same with the register-blocked dot phase (RB, STRATA_GR_V3_PF bit 7): its shared memory opt-in is set on first use
template <int K, int R2V>
static void gr_down_rb_launch(const GrMulti& m, float* part, float* ssg, cudaStream_t st) {
    constexpr size_t sm = (size_t) K * N * sizeof(float);
    static bool done[64] = {};
    set_attr_once_per_device(done, [] {
        cudaFuncSetAttribute(gr_down_v3_kernel<1, K, true, R2V, 0, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm);
        cudaFuncSetAttribute(gr_down_v3_kernel<1, K, true, R2V, 0, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    });
    gr_down_v3_kernel<1, K, true, R2V, 0, true><<<dim3(LR / (WARPS * R2V) + 1, HC), THREADS, sm, st>>>(m, part, ssg);
}
template <int R2V>
static bool gr_down_rb_dispatch_k(int n_tok, const GrMulti& m, float* part, float* ssg, cudaStream_t st) {
    switch (n_tok) {
    case 1: gr_down_rb_launch<1, R2V>(m, part, ssg, st); return true;
    case 2: gr_down_rb_launch<2, R2V>(m, part, ssg, st); return true;
    case 3: gr_down_rb_launch<3, R2V>(m, part, ssg, st); return true;
    case 4: gr_down_rb_launch<4, R2V>(m, part, ssg, st); return true;
    case 5: gr_down_rb_launch<5, R2V>(m, part, ssg, st); return true;
    case 6: gr_down_rb_launch<6, R2V>(m, part, ssg, st); return true;
    case 7: if (kFusedGrMaxT >= 7) { gr_down_rb_launch<7, R2V>(m, part, ssg, st); return true; } return false;
    case 8: if (kFusedGrMaxT >= 8) { gr_down_rb_launch<8, R2V>(m, part, ssg, st); return true; } return false;
    default: return false;
    }
}
template <int R2V>
static bool gr_down_r2_dispatch_k(int n_tok, const GrMulti& m, float* part, float* ssg, cudaStream_t st) {
    switch (n_tok) {
    case 1: gr_down_r2_launch<1, R2V>(m, part, ssg, st); return true;
    case 2: gr_down_r2_launch<2, R2V>(m, part, ssg, st); return true;
    case 3: gr_down_r2_launch<3, R2V>(m, part, ssg, st); return true;
    case 4: gr_down_r2_launch<4, R2V>(m, part, ssg, st); return true;
    default: return false;
    }
}
static bool gr_down_pf_dispatch(int pf, int n_tok, const GrMulti& m, float* part, float* ssg, cudaStream_t st) {
    switch (pf & 3) {
    case 1: return gr_down_pf_dispatch_k<1>(n_tok, m, part, ssg, st);
    case 2: return gr_down_pf_dispatch_k<2>(n_tok, m, part, ssg, st);
    case 3: return gr_down_pf_dispatch_k<3>(n_tok, m, part, ssg, st);
    default: return false;
    }
}
template <int PF>
static bool gr_up_pf_dispatch_k(int n_tok, const GrMulti& m, const float* part, const float* ssg, cudaStream_t st) {
#define GR_UP_PF(K) case K: gr_up_v3_kernel<1, K, true, PF><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg); return true;
    switch (n_tok) {
    GR_UP_PF(1) GR_UP_PF(2) GR_UP_PF(3) GR_UP_PF(4) GR_UP_PF(5) GR_UP_PF(6)
    case 7: if (kFusedGrMaxT >= 7) { gr_up_v3_kernel<1, 7, true, PF><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg); return true; } return false;
    case 8: if (kFusedGrMaxT >= 8) { gr_up_v3_kernel<1, 8, true, PF><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg); return true; } return false;
    default: return false;
    }
#undef GR_UP_PF
}
static bool gr_up_pf_dispatch(int pf, int n_tok, const GrMulti& m, const float* part, const float* ssg, cudaStream_t st) {
    switch (pf & 3) {
    case 1: return gr_up_pf_dispatch_k<1>(n_tok, m, part, ssg, st);
    case 2: return gr_up_pf_dispatch_k<2>(n_tok, m, part, ssg, st);
    case 3: return gr_up_pf_dispatch_k<3>(n_tok, m, part, ssg, st);
    default: return false;
    }
}

// ================================ SM80+ Native BF16 Tensor Core Hyper-Connection Read v3 (STRATA_HC_BF16TC) ================
// Keeps 100% native BF16 weights (w_down, w_up, w_inject) with ZERO weight quantization while saturating sm_86 HBM:
//   1. gr_down_bf16_tc_native_kernel: fuses norm + down + inject with 64 rows/CTA -> (LR/64 + 1) x (D/512) = 5 x 16 = 80 CTAs
//      (97.6% 1-wave fit on 82-SM RTX 3090, cutting redundant R/w_norm reads 9x -> 5x) + software-pipelined 128-bit uint4 loads
//      into bank-conflict-free 36-dword-strided smem + mma.m16n8k16.
//   2. gr_part_reduce_bf16_kernel: T-block epilogue reducing part[] ONCE (eliminates 128x redundant 133 KB part reads).
//   3. gr_up_bf16_tc_native_kernel: 128 CTAs reading 4 KB lo_bf + software-pipelined 128-bit uint4 w_up -> mma.m16n8k16 +
//      fused R-apply + sigmoid + stream mean + gr_q8_tail (STRATA_QFUSE=1).
// Opt-in via STRATA_HC_BF16TC=1 (default off to preserve bitwise gr_parity).
constexpr int BF_KC = (N % 512 == 0) ? 512 : Q8_KC;
constexpr int BF_NB = BF_KC / 32;
constexpr int BF_CPS = N / BF_KC;
constexpr int BF_NKC = D / BF_KC;
constexpr int BF_RG64 = LR / 64;
constexpr int BF_SW_STRIDE = 36;   // 32 uint32s (64 BF16) + 4 pad -> 16B aligned & gcd(36,32)=4 => 0 bank conflicts

template <int T>
__global__ void __launch_bounds__(THREADS) gr_down_bf16_tc_native_kernel(GrMulti m, float* __restrict__ part,
                                                                         float* __restrict__ ssg) {
#if STRATA_GR_Q8_TC_SM80
    __shared__ alignas(16) uint16_t xs_bf[8][BF_KC];
    __shared__ float red_b[8][BF_NB];
    __shared__ alignas(16) uint32_t s_w[WARPS][16][BF_SW_STRIDE];
    __shared__ float p_acc[WARPS][8][16];

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / BF_CPS;
    const bool inj = (rg == BF_RG64);

    for (int kb = warp; kb < T * BF_NB; kb += WARPS) {
        const int k = kb / BF_NB;
        const int b = kb - k * BF_NB;
        const FusedGrArgs& a = m.a[k];
        const int col = kc * BF_KC + b * 32 + lane;
        float r = a.R[col];
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC);
            r = fmaf(a.bo_prev[col - c * N], gw, r);
        }
        const float ss_blk = warp_sum(r * r);
        if (rg == 0 && lane == 0) red_b[k][b] = ss_blk;
        const float xv = r * a.w_norm[col];
        xs_bf[k][b * 32 + lane] = __bfloat16_as_ushort(__float2bfloat16_rn(xv));
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
#pragma unroll
        for (int b = 0; b < BF_NB; ++b) s += red_b[t][b];
        ssg[(size_t) t * BF_NKC + kc] = s;
    }

    if (inj) {
        if (m.a[0].w_inject == nullptr || warp >= HC) return;
        const int r = warp;
        const uint16_t* wr = m.a[0].w_inject + (size_t) r * D + (size_t) kc * BF_KC;
        float acc[T];
#pragma unroll
        for (int k = 0; k < T; ++k) acc[k] = 0.0f;
        for (int b = 0; b < BF_NB; ++b) {
            const float wv = __uint_as_float((uint32_t) __ldg(wr + b * 32 + lane) << 16);
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float xv = __uint_as_float((uint32_t) xs_bf[k][b * 32 + lane] << 16);
                acc[k] = fmaf(wv, xv, acc[k]);
            }
        }
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float v = warp_sum(acc[k]);
            if (lane == 0) part[((size_t) k * BF_NKC + kc) * PR + LR + r] = v;
        }
        return;
    }

    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;
    const int ld_r = lane >> 3;   // 0..3
    const int ld_v = lane & 7;    // 0..7 (8 uint4 = 128 B = 64 BF16)
    constexpr int K_PER_WARP = BF_KC / WARPS;   // 64 BF16 per warp
    const int k_start = warp * K_PER_WARP;
    const uint16_t* w_kc = m.a[0].w_down + (size_t) kc * BF_KC + k_start;

    // Prologue: issue first 16-row tile uint4 loads
    uint4 pref[4];
    {
        const int r_base = rg * 64;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const uint4* src4 = reinterpret_cast<const uint4*>(w_kc + (size_t) (r_base + ri * 4 + ld_r) * D);
            pref[ri] = ldg_v4(src4 + ld_v);
        }
    }

#pragma unroll
    for (int tile = 0; tile < 4; ++tile) {
        const int r_base = rg * 64 + tile * 16;
        // Commit prefetched tile into bank-conflict-free s_w[warp]
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            *reinterpret_cast<uint4*>(&s_w[warp][ri * 4 + ld_r][ld_v * 4]) = pref[ri];
        }
        __syncwarp();

        // Software-pipeline next tile uint4 DRAM loads while MMA computes current tile
        if (tile < 3) {
            const int next_base = r_base + 16;
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const uint4* src4 = reinterpret_cast<const uint4*>(w_kc + (size_t) (next_base + ri * 4 + ld_r) * D);
                pref[ri] = ldg_v4(src4 + ld_v);
            }
        }

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int ko = 0; ko < K_PER_WARP; ko += 16) {
            const int u0 = (ko >> 1) + tig;
            const uint32_t a0 = s_w[warp][g][u0];
            const uint32_t a1 = s_w[warp][8 + g][u0];
            const uint32_t a2 = s_w[warp][g][u0 + 4];
            const uint32_t a3 = s_w[warp][8 + g][u0 + 4];
            const uint32_t b0 = (g < T) ? *reinterpret_cast<const uint32_t*>(&xs_bf[g][k_start + ko + 2 * tig]) : 0u;
            const uint32_t b1 = (g < T) ? *reinterpret_cast<const uint32_t*>(&xs_bf[g][k_start + ko + 8 + 2 * tig]) : 0u;
            gr_mma_bf16_m16n8k16(acc, a0, a1, a2, a3, b0, b1);
        }
        if (t0 < T) { p_acc[warp][t0][g] = acc[0]; p_acc[warp][t0][8 + g] = acc[2]; }
        if (t1 < T) { p_acc[warp][t1][g] = acc[1]; p_acc[warp][t1][8 + g] = acc[3]; }
        __syncthreads();

        for (int idx = t; idx < T * 16; idx += THREADS) {
            const int tk = idx >> 4;
            const int lr = idx & 15;
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < WARPS; ++w) sum += p_acc[w][tk][lr];
            part[((size_t) tk * BF_NKC + kc) * PR + r_base + lr] = sum;
        }
        if (tile < 3) __syncthreads();
    }
#else
    (void) m; (void) part; (void) ssg;
#endif
}

template <int T>
__global__ void __launch_bounds__(THREADS) gr_part_reduce_bf16_kernel(GrMulti m, const float* __restrict__ part,
                                                                      const float* __restrict__ ssg) {
    const int k = blockIdx.x;
    const int t = threadIdx.x;
    __shared__ float rs_s[HC];
    if (t < HC) {
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < BF_CPS; ++j) ss += ssg[(size_t) k * BF_NKC + t * BF_CPS + j];
        const float r = rsqrtf(ss / (float) N + m.a[k].eps);
        rs_s[t] = r;
        m.a[k].rs[t] = r;
    }
    __syncthreads();

    for (int r = t; r < PR; r += THREADS) {
        if (r >= LR && m.a[k].w_inject == nullptr) continue;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float pv = 0.0f;
#pragma unroll
            for (int j = 0; j < BF_CPS; ++j) pv += part[((size_t) k * BF_NKC + c * BF_CPS + j) * PR + r];
            sum = fmaf(rs_s[c], pv, sum);
        }
        if (r < LR) {
            const float x = sum / (float) HC;
            m.a[k].lo[r] = x / (1.0f + __expf(-x));
        } else {
            m.a[k].inject_out[r - LR] = sum;
        }
    }
}

template <int T>
__global__ void __launch_bounds__(THREADS) gr_up_bf16_tc_native_kernel(GrMulti m) {
#if STRATA_GR_Q8_TC_SM80
    __shared__ alignas(16) uint16_t lo_bf[8][LR];
    __shared__ float rsS[T][HC];
    __shared__ alignas(16) uint32_t s_w[WARPS][16][BF_SW_STRIDE];
    __shared__ float g_out[T][HC][UPM_COLS];
    __shared__ float p1[HC][8][UPM_COLS];

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UPM_COLS;

    const int c = warp & 3;
    const int kh = warp >> 2;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;
    const int ld_r = lane >> 3;
    const int ld_v = lane & 7;
    const int r_base = c * N + d0;
    const int r0 = r_base + g;
    const int r1 = r0 + 8;

    constexpr int K_HALF = LR / 2;   // 128 BF16 per warp = two 64-BF16 stages
    const int k_warp = kh * K_HALF;

    // Issue stage-0 weight DRAM loads BEFORE loading lo_bf into smem so DRAM & L2 overlap!
    uint4 pref[4];
    {
        const uint16_t* w_stg0 = m.a[0].w_up + (size_t) r_base * LR + k_warp;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const uint4* src4 = reinterpret_cast<const uint4*>(w_stg0 + (size_t) (ri * 4 + ld_r) * LR);
            pref[ri] = ldg_v4(src4 + ld_v);
        }
    }

    if (t < T * HC) {
        const int k = t / HC, sc = t - k * HC;
        rsS[k][sc] = m.a[k].rs[sc];
    }
    for (int i = t; i < T * LR; i += THREADS) {
        const int k = i / LR, r = i - k * LR;
        lo_bf[k][r] = __bfloat16_as_ushort(__float2bfloat16_rn(m.a[k].lo[r]));
    }
    __syncthreads();

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
    for (int stg = 0; stg < K_HALF; stg += 64) {
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            *reinterpret_cast<uint4*>(&s_w[warp][ri * 4 + ld_r][ld_v * 4]) = pref[ri];
        }
        __syncwarp();
        if (stg + 64 < K_HALF) {
            const uint16_t* w_next = m.a[0].w_up + (size_t) r_base * LR + (k_warp + stg + 64);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const uint4* src4 = reinterpret_cast<const uint4*>(w_next + (size_t) (ri * 4 + ld_r) * LR);
                pref[ri] = ldg_v4(src4 + ld_v);
            }
        }
#pragma unroll
        for (int ko = 0; ko < 64; ko += 16) {
            const int u0 = (ko >> 1) + tig;
            const int k = k_warp + stg + ko;
            const uint32_t a0 = s_w[warp][g][u0];
            const uint32_t a1 = s_w[warp][8 + g][u0];
            const uint32_t a2 = s_w[warp][g][u0 + 4];
            const uint32_t a3 = s_w[warp][8 + g][u0 + 4];
            const uint32_t b0 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_bf[g][k + 2 * tig]) : 0u;
            const uint32_t b1 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_bf[g][k + 8 + 2 * tig]) : 0u;
            gr_mma_bf16_m16n8k16(acc, a0, a1, a2, a3, b0, b1);
        }
    }

    if (kh == 1) {
        if (t0 < T) { p1[c][t0][g] = acc[0]; p1[c][t0][8 + g] = acc[2]; }
        if (t1 < T) { p1[c][t1][g] = acc[1]; p1[c][t1][8 + g] = acc[3]; }
    }
    __syncthreads();

    if (kh == 0) {
        const int ts[2] = {t0, t1};
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int tk = ts[s];
            if (tk >= T) continue;
            const FusedGrArgs& a = m.a[tk];
            const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
            const float rs = rsS[tk][c];
            float rv0 = a.R[r0];
            if (a.apply) {
                rv0 = fmaf(a.bo_prev[d0 + g], gw, rv0);
                a.R_out[r0] = rv0;
            }
            g_out[tk][c][g] = (rv0 * a.w_norm[r0] * rs) * sigmoidf_(acc[s] + p1[c][tk][g]);

            float rv1 = a.R[r1];
            if (a.apply) {
                rv1 = fmaf(a.bo_prev[d0 + 8 + g], gw, rv1);
                a.R_out[r1] = rv1;
            }
            g_out[tk][c][8 + g] = (rv1 * a.w_norm[r1] * rs) * sigmoidf_(acc[2 + s] + p1[c][tk][8 + g]);
        }
    }
    __syncthreads();

    for (int i = t; i < T * UPM_COLS; i += THREADS) {
        const int k = i / UPM_COLS, col = i - k * UPM_COLS;
        float sum = 0.0f;
#pragma unroll
        for (int sc = 0; sc < HC; ++sc) sum += g_out[k][sc][col];
        m.a[k].mixed[d0 + col] = sum / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail(m, d0);   // S26 STRATA_QFUSE
#else
    (void) m;
#endif
}

static bool hc_bf16tc_native_on() {
#if defined(__HIPCC__)
    return false;
#else
    static const bool env_on = [] {
        const char* v = std::getenv("STRATA_HC_BF16TC");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    if (!env_on) return false;
    if ((N % 512) != 0 || (LR % 128) != 0 || (BF_KC / WARPS) != 64) return false;
    if ((size_t) BF_NKC * (size_t) (PR + 1) > (size_t) D) return false;
    return hc_q8_sm80_fast();
#endif
}

// Opt-in 0-ULP PDL + coalesced R/R_out epilogue for BF16TC HC (STRATA_HC_BF16TC_PDL=1).
// Keeps exact v1 grids, exact 2-way K-split, and exact arithmetic order -> 0-ULP bitwise identical to STRATA_HC_BF16TC=1.
static bool hc_bf16tc_pdl_on() {
#if defined(__HIPCC__)
    return false;
#else
    static const bool env_on = [] {
        const char* v = std::getenv("STRATA_HC_BF16TC_PDL");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return env_on && hc_bf16tc_native_on() && UPM_COLS == 16 && HC == 4;
#endif
}

// Opt-in single-pass NG=4 BF16TC wide HC read for T = 25..32 (STRATA_HC_BF16TC_NG4=1, requires STRATA_HC_BF16TC=1).
static bool hc_bf16tc_ng4_on() {
#if defined(__HIPCC__)
    return false;
#else
    static const bool env_on = [] {
        const char* v = std::getenv("STRATA_HC_BF16TC_NG4");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return env_on && hc_bf16tc_native_on();
#endif
}

// Opt-in 0-ULP D09 barrier removal for BF16TC HC (STRATA_HC_BF16TC_FUSE_RED=1, default 0, requires STRATA_HC_BF16TC=1):
// eliminates the separate gr_part_reduce_bf16* kernel launch (80 drain barriers/window) via a spin-free,
// deadlock-free per-rg atomic last-CTA epilogue reading L2-coherent partials (__ldcg) in exact stock order.
static bool hc_bf16tc_fuse_red_on() {
#if defined(__HIPCC__)
    return false;
#else
    const char* v = std::getenv("STRATA_HC_BF16TC_FUSE_RED");
    if (v == nullptr || v[0] != '1' || v[1] != '\0') return false;
    if (!hc_bf16tc_native_on()) return false;
    if ((size_t) BF_NKC * (size_t) (PR + BF_RG64 + 1) > (size_t) D) return false;
    if ((BF_RG64 + 1) > 32 || HC > BF_NB) return false;
    return true;
#endif
}

// Thread-local override for fused_gr_bf16tc_sm120_selftest (-1 = read STRATA_HC_BF16TC_SM120 env).
#if !defined(__HIPCC__)
static thread_local int g_bf16tc_sm120_override = -1;
#endif

// Opt-in 170-SM BF16TC Hyper-Connections (STRATA_HC_BF16TC_SM120, default 0):
// strictly 0-ULP bit-exact (memcmp == 0) to STRATA_HC_BF16TC=1 on q4_lite (N=2048, HC=4, LR=256).
//   =1: stock gr_down_bf16_tc_fuse_red_kernel / wide_fuse_red_kernel down + UP8_BLOCKS (256 CTAs + 4-CTA DSM cluster) up
//   =2: stock gr_down_bf16_tc_fuse_red_kernel / wide_fuse_red_kernel down + UP8_BLOCKS non-cluster 4-warp up fallback
static int hc_bf16tc_sm120_mode() {
#if defined(__HIPCC__)
    return 0;
#else
    if constexpr (N != 2048 || HC != 4 || LR != 256) return 0;
    int mode = g_bf16tc_sm120_override;
    if (mode < 0) {
        const char* v = std::getenv("STRATA_HC_BF16TC_SM120");
        if (v == nullptr || v[0] == '\0') return 0;
        mode = std::atoi(v);
    }
    if (mode < 1 || mode > 2) return 0;
    if (!hc_bf16tc_native_on()) return 0;
    if ((size_t) BF_NKC * (size_t) (PR + BF_RG64 + 1) > (size_t) D) return 0;
    if ((BF_RG64 + 1) > 32 || HC > BF_NB || (UP8_BLOCKS % 4) != 0) return 0;
    return mode;
#endif
}

static bool hc_bf16tc_sm120_on() { return hc_bf16tc_sm120_mode() > 0; }

#if !defined(__HIPCC__)
static std::atomic<unsigned long long> g_hc_bf16tc_sm120_hits{0};
static std::atomic<int> g_hc_bf16tc_sm120_last_mode{0};
static void record_hc_bf16tc_sm120_dispatch(int mode) noexcept {
    static std::atomic<bool> registered{false};
    if (!registered.exchange(true, std::memory_order_relaxed)) {
        std::atexit([]() {
            const unsigned long long h = g_hc_bf16tc_sm120_hits.load(std::memory_order_relaxed);
            if (h > 0) {
                std::fprintf(stderr, "[fused_gr] hc_bf16tc_sm120 dispatch summary: mode=%d hits=%llu\n",
                             g_hc_bf16tc_sm120_last_mode.load(std::memory_order_relaxed), h);
            }
        });
    }
    g_hc_bf16tc_sm120_last_mode.store(mode, std::memory_order_relaxed);
    g_hc_bf16tc_sm120_hits.fetch_add(1, std::memory_order_relaxed);
}
#endif

#if !defined(__HIPCC__)
static unsigned* hc_bf16tc_fuse_done_ptr(cudaStream_t st) {
    static std::mutex mu;
    static unsigned* g_cnt[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(mu);
    if (g_cnt[dev] != nullptr) return g_cnt[dev];
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) {
        (void) cudaGetLastError();
        return nullptr;
    }
    unsigned* p = nullptr;
    constexpr size_t kDoneCntWords = 1024u;   // 32 cache lines (stride 32), covers rg = 0..31
    if (cudaMalloc((void**) &p, kDoneCntWords * sizeof(unsigned)) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    if (cudaMemset(p, 0, kDoneCntWords * sizeof(unsigned)) != cudaSuccess || cudaStreamSynchronize(0) != cudaSuccess) {
        (void) cudaGetLastError();
        cudaFree(p);
        return nullptr;
    }
    g_cnt[dev] = p;
    return p;
}
#endif

template <int T, bool PDL>
__global__ void __launch_bounds__(THREADS) gr_down_bf16_tc_fuse_red_kernel(
    GrMulti m_, float* part_, float* ssg_, unsigned* done_cnt_) {
#if STRATA_GR_Q8_TC_SM80
    __shared__ alignas(16) uint16_t xs_bf[8][BF_KC];
    __shared__ float red_b[8][BF_NB];
    __shared__ alignas(16) uint32_t s_w[WARPS][16][BF_SW_STRIDE];
    __shared__ float p_acc[WARPS][8][16];
    __shared__ int s_is_last;

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / BF_CPS;
    const bool inj = (rg == BF_RG64);
    const int ld_r = lane >> 3;
    const int ld_v = lane & 7;
    constexpr int K_PER_WARP = BF_KC / WARPS;
    const int k_start = warp * K_PER_WARP;
    const uint16_t* __restrict__ w_kc = m_.a[0].w_down + (size_t) kc * BF_KC + k_start;

    uint4 pref[4];
    if constexpr (PDL) {
        if (!inj) {
            const int r_base = rg * 64;
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const uint4* src4 = reinterpret_cast<const uint4*>(w_kc + (size_t) (r_base + ri * 4 + ld_r) * D);
                pref[ri] = ldg_v4(src4 + ld_v);
            }
        }
        pdl_wait();
    }

    const GrMulti m = m_;
    float* __restrict__ part = part_;
    float* __restrict__ ssg = ssg_;
    unsigned* __restrict__ done_cnt = done_cnt_;
    float* const ssg_rg = ssg + (size_t) rg * (size_t) T * (size_t) BF_NKC;

    for (int kb = warp; kb < T * BF_NB; kb += WARPS) {
        const int k = kb / BF_NB;
        const int b = kb - k * BF_NB;
        const FusedGrArgs& a = m.a[k];
        const int col = kc * BF_KC + b * 32 + lane;
        float r = a.R[col];
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC);
            r = fmaf(a.bo_prev[col - c * N], gw, r);
        }
        const float ss_blk = warp_sum(r * r);
        if (lane == 0) red_b[k][b] = ss_blk;
        const float xv = r * a.w_norm[col];
        xs_bf[k][b * 32 + lane] = __bfloat16_as_ushort(__float2bfloat16_rn(xv));
    }
    __syncthreads();
    if (t < T) {
        float s = 0.0f;
#pragma unroll
        for (int b = 0; b < BF_NB; ++b) s += red_b[t][b];
        ssg_rg[(size_t) t * BF_NKC + kc] = s;
    }

    if (inj) {
        if (m.a[0].w_inject == nullptr) {
            if constexpr (PDL) pdl_trigger();
            return;
        }
        if (warp < HC) {
            const int r = warp;
            const uint16_t* wr = m.a[0].w_inject + (size_t) r * D + (size_t) kc * BF_KC;
            float acc[T];
#pragma unroll
            for (int k = 0; k < T; ++k) acc[k] = 0.0f;
            for (int b = 0; b < BF_NB; ++b) {
                const float wv = __uint_as_float((uint32_t) __ldg(wr + b * 32 + lane) << 16);
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const float xv = __uint_as_float((uint32_t) xs_bf[k][b * 32 + lane] << 16);
                    acc[k] = fmaf(wv, xv, acc[k]);
                }
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float v = warp_sum(acc[k]);
                if (lane == 0) part[((size_t) k * BF_NKC + kc) * PR + LR + r] = v;
            }
        }
    } else {
        const int g = lane >> 2;
        const int tig = lane & 3;
        const int t0 = 2 * tig;
        const int t1 = t0 + 1;

        if constexpr (!PDL) {
            const int r_base = rg * 64;
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const uint4* src4 = reinterpret_cast<const uint4*>(w_kc + (size_t) (r_base + ri * 4 + ld_r) * D);
                pref[ri] = ldg_v4(src4 + ld_v);
            }
        }

#pragma unroll
        for (int tile = 0; tile < 4; ++tile) {
            const int r_base = rg * 64 + tile * 16;
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                *reinterpret_cast<uint4*>(&s_w[warp][ri * 4 + ld_r][ld_v * 4]) = pref[ri];
            }
            __syncwarp();
            if (tile < 3) {
                const int next_base = r_base + 16;
#pragma unroll
                for (int ri = 0; ri < 4; ++ri) {
                    const uint4* src4 = reinterpret_cast<const uint4*>(w_kc + (size_t) (next_base + ri * 4 + ld_r) * D);
                    pref[ri] = ldg_v4(src4 + ld_v);
                }
            }
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int ko = 0; ko < K_PER_WARP; ko += 16) {
                const int u0 = (ko >> 1) + tig;
                const uint32_t a0 = s_w[warp][g][u0];
                const uint32_t a1 = s_w[warp][8 + g][u0];
                const uint32_t a2 = s_w[warp][g][u0 + 4];
                const uint32_t a3 = s_w[warp][8 + g][u0 + 4];
                const uint32_t b0 = (g < T) ? *reinterpret_cast<const uint32_t*>(&xs_bf[g][k_start + ko + 2 * tig]) : 0u;
                const uint32_t b1 = (g < T) ? *reinterpret_cast<const uint32_t*>(&xs_bf[g][k_start + ko + 8 + 2 * tig]) : 0u;
                gr_mma_bf16_m16n8k16(acc, a0, a1, a2, a3, b0, b1);
            }
            if (t0 < T) { p_acc[warp][t0][g] = acc[0]; p_acc[warp][t0][8 + g] = acc[2]; }
            if (t1 < T) { p_acc[warp][t1][g] = acc[1]; p_acc[warp][t1][8 + g] = acc[3]; }
            __syncthreads();
            for (int idx = t; idx < T * 16; idx += THREADS) {
                const int tk = idx >> 4;
                const int lr = idx & 15;
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < WARPS; ++w) sum += p_acc[w][tk][lr];
                part[((size_t) tk * BF_NKC + kc) * PR + r_base + lr] = sum;
            }
            if (tile < 3) __syncthreads();
        }
    }

    // Flush every thread's global writes to L2 before atomic release; last CTA for this rg reduces in exact order.
    __threadfence();
    __syncthreads();
    if constexpr (PDL) pdl_trigger();
    if (t == 0) {
        const unsigned prev = atomicAdd(&done_cnt[rg * 32], 1u);
        if (prev == (unsigned) (BF_NKC - 1)) {
            atomicExch(&done_cnt[rg * 32], 0u);
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();
    if (!s_is_last) return;
    __threadfence();

    for (int idx = t; idx < T * HC; idx += THREADS) {
        const int k = idx / HC;
        const int sc = idx - k * HC;
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < BF_CPS; ++j) {
            ss += __ldcg(&ssg_rg[(size_t) k * BF_NKC + sc * BF_CPS + j]);
        }
        const float rv = rsqrtf(ss / (float) N + m.a[k].eps);
        red_b[k][sc] = rv;
        if (rg == 0) m.a[k].rs[sc] = rv;
    }
    __syncthreads();

    if (!inj) {
        const int r_base = rg * 64;
        for (int idx = t; idx < T * 64; idx += THREADS) {
            const int k = idx >> 6;
            const int lr = idx & 63;
            const int r = r_base + lr;
            float sum = 0.0f;
#pragma unroll
            for (int cs = 0; cs < HC; ++cs) {
                float pv = 0.0f;
#pragma unroll
                for (int j = 0; j < BF_CPS; ++j) {
                    pv += __ldcg(&part[((size_t) k * BF_NKC + cs * BF_CPS + j) * PR + r]);
                }
                sum = fmaf(red_b[k][cs], pv, sum);
            }
            const float x = sum / (float) HC;
            m.a[k].lo[r] = x / (1.0f + __expf(-x));
        }
    } else {
        for (int idx = t; idx < T * HC; idx += THREADS) {
            const int k = idx / HC;
            const int ir = idx - k * HC;
            const int r = LR + ir;
            if (m.a[k].w_inject == nullptr) continue;
            float sum = 0.0f;
#pragma unroll
            for (int cs = 0; cs < HC; ++cs) {
                float pv = 0.0f;
#pragma unroll
                for (int j = 0; j < BF_CPS; ++j) {
                    pv += __ldcg(&part[((size_t) k * BF_NKC + cs * BF_CPS + j) * PR + r]);
                }
                sum = fmaf(red_b[k][cs], pv, sum);
            }
            m.a[k].inject_out[ir] = sum;
        }
    }
#else
    (void) m_; (void) part_; (void) ssg_; (void) done_cnt_;
#endif
}

template <int T>
__global__ void __launch_bounds__(THREADS) gr_down_bf16_tc_pdl_kernel(GrMulti m_, float* part_, float* ssg_) {
#if STRATA_GR_Q8_TC_SM80
    __shared__ alignas(16) uint16_t xs_bf[8][BF_KC];
    __shared__ float red_b[8][BF_NB];
    __shared__ alignas(16) uint32_t s_w[WARPS][16][BF_SW_STRIDE];
    __shared__ float p_acc[WARPS][8][16];

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / BF_CPS;
    const bool inj = (rg == BF_RG64);
    const int ld_r = lane >> 3;
    const int ld_v = lane & 7;
    constexpr int K_PER_WARP = BF_KC / WARPS;
    const int k_start = warp * K_PER_WARP;
    const uint16_t* __restrict__ w_kc = m_.a[0].w_down + (size_t) kc * BF_KC + k_start;

    uint4 pref[4];
    if (!inj) {
        const int r_base = rg * 64;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const uint4* src4 = reinterpret_cast<const uint4*>(w_kc + (size_t) (r_base + ri * 4 + ld_r) * D);
            pref[ri] = ldg_v4(src4 + ld_v);
        }
    }

    pdl_wait();
    const GrMulti m = m_;
    float* __restrict__ part = part_;
    float* __restrict__ ssg = ssg_;

    for (int kb = warp; kb < T * BF_NB; kb += WARPS) {
        const int k = kb / BF_NB;
        const int b = kb - k * BF_NB;
        const FusedGrArgs& a = m.a[k];
        const int col = kc * BF_KC + b * 32 + lane;
        float r = a.R[col];
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC);
            r = fmaf(a.bo_prev[col - c * N], gw, r);
        }
        const float ss_blk = warp_sum(r * r);
        if (rg == 0 && lane == 0) red_b[k][b] = ss_blk;
        const float xv = r * a.w_norm[col];
        xs_bf[k][b * 32 + lane] = __bfloat16_as_ushort(__float2bfloat16_rn(xv));
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
#pragma unroll
        for (int b = 0; b < BF_NB; ++b) s += red_b[t][b];
        ssg[(size_t) t * BF_NKC + kc] = s;
    }

    if (inj) {
        if (m.a[0].w_inject != nullptr && warp < HC) {
            const int r = warp;
            const uint16_t* wr = m.a[0].w_inject + (size_t) r * D + (size_t) kc * BF_KC;
            float acc[T];
#pragma unroll
            for (int k = 0; k < T; ++k) acc[k] = 0.0f;
            for (int b = 0; b < BF_NB; ++b) {
                const float wv = __uint_as_float((uint32_t) __ldg(wr + b * 32 + lane) << 16);
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const float xv = __uint_as_float((uint32_t) xs_bf[k][b * 32 + lane] << 16);
                    acc[k] = fmaf(wv, xv, acc[k]);
                }
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float v = warp_sum(acc[k]);
                if (lane == 0) part[((size_t) k * BF_NKC + kc) * PR + LR + r] = v;
            }
        }
        pdl_trigger();
        return;
    }

    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;

#pragma unroll
    for (int tile = 0; tile < 4; ++tile) {
        const int r_base = rg * 64 + tile * 16;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            *reinterpret_cast<uint4*>(&s_w[warp][ri * 4 + ld_r][ld_v * 4]) = pref[ri];
        }
        __syncwarp();
        if (tile < 3) {
            const int next_base = r_base + 16;
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const uint4* src4 = reinterpret_cast<const uint4*>(w_kc + (size_t) (next_base + ri * 4 + ld_r) * D);
                pref[ri] = ldg_v4(src4 + ld_v);
            }
        }
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int ko = 0; ko < K_PER_WARP; ko += 16) {
            const int u0 = (ko >> 1) + tig;
            const uint32_t a0 = s_w[warp][g][u0];
            const uint32_t a1 = s_w[warp][8 + g][u0];
            const uint32_t a2 = s_w[warp][g][u0 + 4];
            const uint32_t a3 = s_w[warp][8 + g][u0 + 4];
            const uint32_t b0 = (g < T) ? *reinterpret_cast<const uint32_t*>(&xs_bf[g][k_start + ko + 2 * tig]) : 0u;
            const uint32_t b1 = (g < T) ? *reinterpret_cast<const uint32_t*>(&xs_bf[g][k_start + ko + 8 + 2 * tig]) : 0u;
            gr_mma_bf16_m16n8k16(acc, a0, a1, a2, a3, b0, b1);
        }
        if (t0 < T) { p_acc[warp][t0][g] = acc[0]; p_acc[warp][t0][8 + g] = acc[2]; }
        if (t1 < T) { p_acc[warp][t1][g] = acc[1]; p_acc[warp][t1][8 + g] = acc[3]; }
        __syncthreads();
        for (int idx = t; idx < T * 16; idx += THREADS) {
            const int tk = idx >> 4;
            const int lr = idx & 15;
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < WARPS; ++w) sum += p_acc[w][tk][lr];
            part[((size_t) tk * BF_NKC + kc) * PR + r_base + lr] = sum;
        }
        if (tile < 3) __syncthreads();
    }
    pdl_trigger();
#else
    (void) m_; (void) part_; (void) ssg_;
#endif
}

template <int T>
__global__ void __launch_bounds__(THREADS) gr_part_reduce_bf16_pdl_kernel(GrMulti m_, const float* part_,
                                                                          const float* ssg_) {
#if !defined(__HIPCC__)
    pdl_wait();
    const GrMulti m = m_;
    const float* STRATA_PDL_RESTRICT part = part_;
    const float* STRATA_PDL_RESTRICT ssg = ssg_;
    const int k = blockIdx.x;
    const int t = threadIdx.x;
    __shared__ float rs_s[HC];
    if (t < HC) {
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < BF_CPS; ++j) ss += ssg[(size_t) k * BF_NKC + t * BF_CPS + j];
        const float r = rsqrtf(ss / (float) N + m.a[k].eps);
        rs_s[t] = r;
        m.a[k].rs[t] = r;
    }
    __syncthreads();
    for (int r = t; r < PR; r += THREADS) {
        if (r >= LR && m.a[k].w_inject == nullptr) continue;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float pv = 0.0f;
#pragma unroll
            for (int j = 0; j < BF_CPS; ++j) pv += part[((size_t) k * BF_NKC + c * BF_CPS + j) * PR + r];
            sum = fmaf(rs_s[c], pv, sum);
        }
        if (r < LR) {
            const float x = sum / (float) HC;
            m.a[k].lo[r] = x / (1.0f + __expf(-x));
        } else {
            m.a[k].inject_out[r - LR] = sum;
        }
    }
    pdl_trigger();
#else
    (void) m_; (void) part_; (void) ssg_;
#endif
}

template <int T>
__global__ void __launch_bounds__(THREADS) gr_up_bf16_tc_pdl_kernel(GrMulti m_) {
#if STRATA_GR_Q8_TC_SM80
    __shared__ alignas(16) uint16_t lo_bf[8][LR];
    __shared__ float rsS[T][HC];
    __shared__ alignas(16) uint32_t s_w[WARPS][16][BF_SW_STRIDE];
    __shared__ float g_out[T][HC][UPM_COLS];
    __shared__ float p1[HC][8][UPM_COLS];

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UPM_COLS;
    const int c = warp & 3;
    const int kh = warp >> 2;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;
    const int ld_r = lane >> 3;
    const int ld_v = lane & 7;
    const int r_base = c * N + d0;
    constexpr int K_HALF = LR / 2;
    const int k_warp = kh * K_HALF;

    uint4 pref[4];
    {
        const uint16_t* __restrict__ w_stg0 = m_.a[0].w_up + (size_t) r_base * LR + k_warp;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const uint4* src4 = reinterpret_cast<const uint4*>(w_stg0 + (size_t) (ri * 4 + ld_r) * LR);
            pref[ri] = ldg_v4(src4 + ld_v);
        }
    }

    pdl_wait();
    const GrMulti m = m_;

    if (t < T * HC) {
        const int k = t / HC, sc = t - k * HC;
        rsS[k][sc] = m.a[k].rs[sc];
    }
    for (int i = t; i < T * LR; i += THREADS) {
        const int k = i / LR, r = i - k * LR;
        lo_bf[k][r] = __bfloat16_as_ushort(__float2bfloat16_rn(m.a[k].lo[r]));
    }
    __syncthreads();

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int stg = 0; stg < K_HALF; stg += 64) {
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            *reinterpret_cast<uint4*>(&s_w[warp][ri * 4 + ld_r][ld_v * 4]) = pref[ri];
        }
        __syncwarp();
        if (stg + 64 < K_HALF) {
            const uint16_t* __restrict__ w_next = m.a[0].w_up + (size_t) r_base * LR + (k_warp + stg + 64);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const uint4* src4 = reinterpret_cast<const uint4*>(w_next + (size_t) (ri * 4 + ld_r) * LR);
                pref[ri] = ldg_v4(src4 + ld_v);
            }
        }
#pragma unroll
        for (int ko = 0; ko < 64; ko += 16) {
            const int u0 = (ko >> 1) + tig;
            const int k = k_warp + stg + ko;
            const uint32_t a0 = s_w[warp][g][u0];
            const uint32_t a1 = s_w[warp][8 + g][u0];
            const uint32_t a2 = s_w[warp][g][u0 + 4];
            const uint32_t a3 = s_w[warp][8 + g][u0 + 4];
            const uint32_t b0 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_bf[g][k + 2 * tig]) : 0u;
            const uint32_t b1 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_bf[g][k + 8 + 2 * tig]) : 0u;
            gr_mma_bf16_m16n8k16(acc, a0, a1, a2, a3, b0, b1);
        }
    }

    if (kh == 1) {
        if (t0 < T) { p1[c][t0][g] = acc[0]; p1[c][t0][8 + g] = acc[2]; }
        if (t1 < T) { p1[c][t1][g] = acc[1]; p1[c][t1][8 + g] = acc[3]; }
    }
    __syncthreads();

    // Stage exact up logit into g_out so all 256 threads can execute 100% coalesced 64B R/R_out/bo_prev/w_norm accesses.
    if (kh == 0) {
        if (t0 < T) {
            g_out[t0][c][g] = acc[0] + p1[c][t0][g];
            g_out[t0][c][8 + g] = acc[2] + p1[c][t0][8 + g];
        }
        if (t1 < T) {
            g_out[t1][c][g] = acc[1] + p1[c][t1][g];
            g_out[t1][c][8 + g] = acc[3] + p1[c][t1][8 + g];
        }
    }
    __syncthreads();

    for (int idx = t; idx < T * HC * UPM_COLS; idx += THREADS) {
        const int col = idx & 15;
        const int sc = (idx >> 4) & 3;
        const int tk = idx >> 6;
        const FusedGrArgs& a = m.a[tk];
        const int rr = sc * N + d0 + col;
        float rv = a.R[rr];
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[sc] / (float) HC);
            rv = fmaf(a.bo_prev[d0 + col], gw, rv);
            a.R_out[rr] = rv;
        }
        g_out[tk][sc][col] = (rv * a.w_norm[rr] * rsS[tk][sc]) * sigmoidf_(g_out[tk][sc][col]);
    }
    __syncthreads();

    for (int i = t; i < T * UPM_COLS; i += THREADS) {
        const int k = i / UPM_COLS, col = i - k * UPM_COLS;
        float sum = 0.0f;
#pragma unroll
        for (int sc = 0; sc < HC; ++sc) sum += g_out[k][sc][col];
        m.a[k].mixed[d0 + col] = sum / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail(m, d0);
    pdl_trigger();
#else
    (void) m_;
#endif
}

#if !defined(__HIPCC__)
// 170-SM BF16TC up kernel (STRATA_HC_BF16TC_SM120=1/2, T=1..8):
// Grid = UP8_BLOCKS = 256 CTAs (8 cols/CTA -> 1.51 waves on 170 SMs), Block = 128 threads (4 warps):
// 2 stream-pairs (c0=0,c1=1 and c0=2,c1=3 -> 16 rows/MMA) x 2 K-halves (128 BF16 each) -> exact 2-way K-split
// order (0-ULP bit-exact to gr_up_bf16_tc_native_kernel!), 8.5-12.1 KiB SMEM, 4-CTA DSM cluster Q8_1 epilogue.
template <int T, bool USE_CLUSTER, bool PDL>
__global__ void __launch_bounds__(128) gr_up_bf16_tc_sm120_kernel(GrMulti m_) {
#if STRATA_GR_Q8_TC_SM80
    if constexpr (N == 2048 && HC == 4 && LR == 256) {
        static_assert(!(N == 2048 && HC == 4 && LR == 256) || (UP8_COLS == 8 && UP8_BLOCKS == 256 && (UP8_BLOCKS % 4) == 0), "sm120 BF16TC up geometry");
        struct Ep {
            float p_kh[2][8][HC][UP8_COLS];    // 2,048 B
            float s_mix[T][UP8_COLS];          // <= 256 B
        };
        union alignas(16) UpSmem {
            alignas(16) uint32_t s_w[4][16][32];   // 8,192 B (4 warps x 16 rows x 64 BF16, XOR-swizzled)
            Ep ep;                                 // <= 2,304 B
        };
        static_assert(sizeof(Ep) <= sizeof(UpSmem::s_w), "sm120 up epilogue exceeds s_w");
        __shared__ alignas(16) uint16_t lo_bf[T][LR];
        __shared__ float rsS[T][HC];
        __shared__ UpSmem u;

        const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
        const int d0 = blockIdx.x * UP8_COLS;
        const int pair = warp & 1;
        const int kh = warp >> 1;
        const int c0 = pair * 2;
        const int c1 = c0 + 1;
        const int g = lane >> 2;
        const int tig = lane & 3;
        const int t0 = 2 * tig;
        const int t1 = t0 + 1;
        const int ld_r = lane >> 3;
        const int ld_v = lane & 7;
        constexpr int K_HALF = LR / 2;   // 128 BF16 per warp (two 64-BF16 stages)
        const int k_warp = kh * K_HALF;

        const uint16_t* __restrict__ w_up0 = m_.a[0].w_up;
        const uint16_t* __restrict__ w_c0 = w_up0 + (size_t) (c0 * N + d0) * LR + k_warp;
        const uint16_t* __restrict__ w_c1 = w_up0 + (size_t) (c1 * N + d0) * LR + k_warp;

        // Prefetch stage-0 weights BEFORE pdl_wait() and lo_bf staging.
        uint4 pref[4];
        pref[0] = ldg_v4(reinterpret_cast<const uint4*>(w_c0 + (size_t) (0 + ld_r) * LR) + ld_v);
        pref[1] = ldg_v4(reinterpret_cast<const uint4*>(w_c0 + (size_t) (4 + ld_r) * LR) + ld_v);
        pref[2] = ldg_v4(reinterpret_cast<const uint4*>(w_c1 + (size_t) (0 + ld_r) * LR) + ld_v);
        pref[3] = ldg_v4(reinterpret_cast<const uint4*>(w_c1 + (size_t) (4 + ld_r) * LR) + ld_v);

        if constexpr (PDL) pdl_wait();
        const GrMulti& m = m_;

        if (t < T * HC) {
            const int k = t / HC, sc = t - k * HC;
            rsS[k][sc] = m.a[k].rs[sc];
        }
        for (int i = t; i < T * LR; i += 128) {
            const int k = i >> 8, r = i & 255;
            lo_bf[k][r] = __bfloat16_as_ushort(__float2bfloat16_rn(m.a[k].lo[r]));
        }
        __syncthreads();

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int stg = 0; stg < K_HALF; stg += 64) {
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const int sr = ri * 4 + ld_r;
                const int sv = ld_v ^ (sr & 7);
                *reinterpret_cast<uint4*>(&u.s_w[warp][sr][sv * 4]) = pref[ri];
            }
            __syncwarp();
            if (stg + 64 < K_HALF) {
                const uint16_t* __restrict__ wn0 = w_c0 + (stg + 64);
                const uint16_t* __restrict__ wn1 = w_c1 + (stg + 64);
                pref[0] = ldg_v4(reinterpret_cast<const uint4*>(wn0 + (size_t) (0 + ld_r) * LR) + ld_v);
                pref[1] = ldg_v4(reinterpret_cast<const uint4*>(wn0 + (size_t) (4 + ld_r) * LR) + ld_v);
                pref[2] = ldg_v4(reinterpret_cast<const uint4*>(wn1 + (size_t) (0 + ld_r) * LR) + ld_v);
                pref[3] = ldg_v4(reinterpret_cast<const uint4*>(wn1 + (size_t) (4 + ld_r) * LR) + ld_v);
            }
#pragma unroll
            for (int ko = 0; ko < 64; ko += 16) {
                const int u_vec = ko >> 3;
                const int v0 = (u_vec ^ g) * 4 + tig;
                const int v1 = ((u_vec + 1) ^ g) * 4 + tig;
                const int k = k_warp + stg + ko;
                const uint32_t a0 = u.s_w[warp][g][v0];
                const uint32_t a1 = u.s_w[warp][8 + g][v0];
                const uint32_t a2 = u.s_w[warp][g][v1];
                const uint32_t a3 = u.s_w[warp][8 + g][v1];
                const uint32_t b0 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_bf[g][k + 2 * tig]) : 0u;
                const uint32_t b1 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_bf[g][k + 8 + 2 * tig]) : 0u;
                gr_mma_bf16_m16n8k16(acc, a0, a1, a2, a3, b0, b1);
            }
            if (stg + 64 < K_HALF) __syncwarp();
        }
        __syncthreads();   // all 4 warps finished reading u.s_w before writing u.ep

        if (t0 < T) { u.ep.p_kh[kh][t0][c0][g] = acc[0]; u.ep.p_kh[kh][t0][c1][g] = acc[2]; }
        if (t1 < T) { u.ep.p_kh[kh][t1][c0][g] = acc[1]; u.ep.p_kh[kh][t1][c1][g] = acc[3]; }
        __syncthreads();

        // Coalesced 1-warp-per-token epilogue (4 streams x 8 cols = 32 lanes, warp-shuffle HC reduction).
        for (int tk = warp; tk < T; tk += 4) {
            const int sc = lane >> 3;
            const int dd = lane & 7;
            const int r_idx = sc * N + d0 + dd;
            const float dot = u.ep.p_kh[0][tk][sc][dd] + u.ep.p_kh[1][tk][sc][dd];
            const FusedGrArgs& a = m.a[tk];
            float rv = a.R[r_idx];
            if (a.apply) {
                const float gw = 2.0f * sigmoidf_(a.inj_prev[sc] / (float) HC);
                rv = fmaf(a.bo_prev[d0 + dd], gw, rv);
                a.R_out[r_idx] = rv;
            }
            const float g0 = (rv * a.w_norm[r_idx] * rsS[tk][sc]) * sigmoidf_(dot);
            const float g1 = __shfl_down_sync(0xffffffffu, g0, 8);
            const float g2 = __shfl_down_sync(0xffffffffu, g0, 16);
            const float g3 = __shfl_down_sync(0xffffffffu, g0, 24);
            if (sc == 0) {
                float sum = 0.0f;
                sum += g0; sum += g1; sum += g2; sum += g3;
                const float mv = sum / (float) HC;
                a.mixed[d0 + dd] = mv;
                if constexpr (USE_CLUSTER) u.ep.s_mix[tk][dd] = mv;
            }
        }

        if constexpr (PDL) pdl_trigger();
        if constexpr (USE_CLUSTER) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
            gr_cl_arrive();
            gr_cl_wait();
            const unsigned rank = gr_cl_rank();
            float xi0 = 0.0f, xi1 = 0.0f;
            if (rank == 0u) {
                const unsigned sr = (unsigned) (lane >> 3);
                const int dd = lane & 7;
                if (warp < T) {
                    const float* pm = (sr == 0u) ? &u.ep.s_mix[warp][0] : gr_cl_map(&u.ep.s_mix[warp][0], sr);
                    xi0 = pm[dd];
                }
                if constexpr (T > 4) {
                    if (warp + 4 < T) {
                        const float* pm = (sr == 0u) ? &u.ep.s_mix[warp + 4][0] : gr_cl_map(&u.ep.s_mix[warp + 4][0], sr);
                        xi1 = pm[dd];
                    }
                }
            }
            gr_cl_arrive();
            gr_cl_wait();
            if (rank == 0u) {
                auto quant_store = [&](int tok_i, float xi) {
                    float amax = fabsf(xi), sum = xi;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                    const float d = q8_1_finite(q81_div(amax, 127.0f));
                    const int8_t q = q8_1_quant(xi, d, amax);
                    GrQ81* y = reinterpret_cast<GrQ81*>(m.a[tok_i].q8_mixed) + (d0 / 32);
                    y->qs[lane] = q;
                    if (lane == 0) y->ds = q8_1_ds(d, sum);
                };
                if (warp < T) quant_store(warp, xi0);
                if constexpr (T > 4) {
                    if (warp + 4 < T) quant_store(warp + 4, xi1);
                }
            }
#else
            __trap();   // guarded on host by binaryVersion >= 90 && ptxVersion >= 90
#endif
        } else {
            if (m.a[0].q8_mixed != nullptr) gr_q8_tail_n_4w<4>(m, d0);
        }
    } else {
        (void) m_;
    }
#else
    (void) m_;
#endif
}

template <int T, bool PDL>
static bool hc_bf16tc_sm120_up_cluster_ok() {
    static std::atomic<int> ok[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    int cur = ok[dev].load(std::memory_order_acquire);
    if (cur == 0) {
        cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
        int major = 0, clusters = 0;
        cudaFuncAttributes fa{};
        cudaLaunchConfig_t probe{};
        cudaLaunchAttribute pat[1];
        pat[0].id = cudaLaunchAttributeClusterDimension;
        pat[0].val.clusterDim.x = 4;
        pat[0].val.clusterDim.y = 1;
        pat[0].val.clusterDim.z = 1;
        probe.gridDim = dim3(UP8_BLOCKS, 1, 1);
        probe.blockDim = dim3(128, 1, 1);
        probe.dynamicSmemBytes = 0;
        probe.attrs = pat;
        probe.numAttrs = 1;
        const bool good = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          strata::cc_major_of(major) >= 9 &&
                          cudaFuncGetAttributes(&fa, gr_up_bf16_tc_sm120_kernel<T, true, PDL>) == cudaSuccess &&
                          fa.ptxVersion >= 90 && fa.binaryVersion >= 90 &&
                          cudaOccupancyMaxActiveClusters(&clusters, gr_up_bf16_tc_sm120_kernel<T, true, PDL>,
                                                         &probe) == cudaSuccess &&
                          clusters >= 1;
        if (!good) (void) cudaGetLastError();
        if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&prev_mode);
        cur = good ? 1 : -1;
        ok[dev].store(cur, std::memory_order_release);
    }
    return cur > 0;
}

template <int T, bool PDL>
static void launch_bf16tc_sm120_up(const GrMulti& m, cudaStream_t st, bool use_cluster) {
    if (use_cluster && m.a[0].q8_mixed != nullptr && (UP8_BLOCKS % 4 == 0) &&
        hc_bf16tc_sm120_up_cluster_ok<T, PDL>()) {
        cudaLaunchConfig_t cfg{};
        cudaLaunchAttribute at[2];
        int n_attr = 0;
        at[n_attr].id = cudaLaunchAttributeClusterDimension;
        at[n_attr].val.clusterDim.x = 4;
        at[n_attr].val.clusterDim.y = 1;
        at[n_attr].val.clusterDim.z = 1;
        ++n_attr;
        if constexpr (PDL) {
            if (pdl_scope() && pdl_launch_ok((const void*) gr_up_bf16_tc_sm120_kernel<T, true, PDL>, st)) {
                at[n_attr].id = cudaLaunchAttributeProgrammaticStreamSerialization;
                at[n_attr].val.programmaticStreamSerializationAllowed = 1;
                ++n_attr;
            }
        }
        cfg.gridDim = dim3(UP8_BLOCKS, 1, 1);
        cfg.blockDim = dim3(128, 1, 1);
        cfg.dynamicSmemBytes = 0;
        cfg.stream = st;
        cfg.attrs = at;
        cfg.numAttrs = n_attr;
        if (cudaLaunchKernelEx(&cfg, gr_up_bf16_tc_sm120_kernel<T, true, PDL>, m) == cudaSuccess) {
            return;
        }
        (void) cudaGetLastError();
    }
    if constexpr (PDL) {
        launch_pdl(gr_up_bf16_tc_sm120_kernel<T, false, true>, dim3(UP8_BLOCKS), dim3(128), 0, st, m);
    } else {
        gr_up_bf16_tc_sm120_kernel<T, false, false><<<UP8_BLOCKS, 128, 0, st>>>(m);
    }
}
#endif

template <int T>
static void launch_bf16tc_native_t(const GrMulti& m, float* part, float* ssg, cudaStream_t st,
                                   unsigned long long* stamp_buf, int stamp_i0) {
    const bool pdl = hc_bf16tc_pdl_on();
#if !defined(__HIPCC__)
    const int sm120_mode = hc_bf16tc_sm120_mode();
    if (sm120_mode > 0) {
        if (unsigned* done_cnt = hc_bf16tc_fuse_done_ptr(st)) {
            record_hc_bf16tc_sm120_dispatch(sm120_mode);
            const bool use_cl = (sm120_mode == 1);
            const bool sm120_pdl = pdl || pdl_scope();
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
            if (sm120_pdl) {
                launch_pdl(gr_down_bf16_tc_fuse_red_kernel<T, true>, dim3(BF_RG64 + 1, BF_NKC), dim3(THREADS),
                           0, st, m, part, ssg, done_cnt);
            } else {
                gr_down_bf16_tc_fuse_red_kernel<T, false><<<dim3(BF_RG64 + 1, BF_NKC), THREADS, 0, st>>>(
                    m, part, ssg, done_cnt);
            }
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
            if (sm120_pdl) {
                launch_bf16tc_sm120_up<T, true>(m, st, use_cl);
            } else {
                launch_bf16tc_sm120_up<T, false>(m, st, use_cl);
            }
            return;
        }
    }
    if (hc_bf16tc_fuse_red_on()) {
        if (unsigned* done_cnt = hc_bf16tc_fuse_done_ptr(st)) {
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
            if (pdl) {
                launch_pdl(gr_down_bf16_tc_fuse_red_kernel<T, true>, dim3(BF_RG64 + 1, BF_NKC), dim3(THREADS), 0, st,
                           m, part, ssg, done_cnt);
                if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
                launch_pdl(gr_up_bf16_tc_pdl_kernel<T>, dim3(UPM_BLOCKS), dim3(THREADS), 0, st, m);
            } else {
                gr_down_bf16_tc_fuse_red_kernel<T, false><<<dim3(BF_RG64 + 1, BF_NKC), THREADS, 0, st>>>(
                    m, part, ssg, done_cnt);
                if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
                gr_up_bf16_tc_native_kernel<T><<<UPM_BLOCKS, THREADS, 0, st>>>(m);
            }
            return;
        }
    }
#endif
    if (pdl) {
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
        launch_pdl(gr_down_bf16_tc_pdl_kernel<T>, dim3(BF_RG64 + 1, BF_NKC), dim3(THREADS), 0, st, m, part, ssg);
        launch_pdl(gr_part_reduce_bf16_pdl_kernel<T>, dim3(T), dim3(THREADS), 0, st, m, part, ssg);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
        launch_pdl(gr_up_bf16_tc_pdl_kernel<T>, dim3(UPM_BLOCKS), dim3(THREADS), 0, st, m);
        return;
    }
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
    gr_down_bf16_tc_native_kernel<T><<<dim3(BF_RG64 + 1, BF_NKC), THREADS, 0, st>>>(m, part, ssg);
    gr_part_reduce_bf16_kernel<T><<<T, THREADS, 0, st>>>(m, part, ssg);
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
    gr_up_bf16_tc_native_kernel<T><<<UPM_BLOCKS, THREADS, 0, st>>>(m);
}

static void launch_bf16tc_native(const GrMulti& m, float* xn_scratch, cudaStream_t st,
                                 unsigned long long* stamp_buf, int stamp_i0) {
    float* part = xn_scratch;
    float* ssg = xn_scratch + (size_t) m.T * BF_NKC * PR;
    strata::dispatch::kernel(strata::dispatch::kHc, 40, 0, N, LR, m.T);
    switch (m.T) {
        case 1: launch_bf16tc_native_t<1>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 2: launch_bf16tc_native_t<2>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 3: launch_bf16tc_native_t<3>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 4: launch_bf16tc_native_t<4>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 5: launch_bf16tc_native_t<5>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 6: launch_bf16tc_native_t<6>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 7: launch_bf16tc_native_t<7>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        default: launch_bf16tc_native_t<8>(m, part, ssg, st, stamp_buf, stamp_i0); break;
    }
}

#if !defined(__HIPCC__) && defined(STRATA_VERIFY_MAX_T) && STRATA_VERIFY_MAX_T >= 16
// Single-pass wide BF16 TC hyper-connection read for T = 9..24 (NG=2,3) and opt-in T = 25..32 (NG=4).
// Compact per-token struct keeps kernel params well under the 4 KiB CUDA launch limit (32 * 80 + 56 = 2616 B).
struct GrTokWide {
    const float* R;
    float* R_out;
    const float* bo_prev;
    const float* inj_prev;
    float* lo;
    float* rs;
    float* inject_out;
    float* mixed;
    uint8_t* q8_mixed;
    int apply;
};
struct GrMultiWide {
    GrTokWide a[32];
    const float* w_norm;
    const uint16_t* w_down;
    const uint16_t* w_up;
    const uint16_t* w_inject;
    unsigned* q8_cnt;
    float eps;
    int T;
};
static_assert(sizeof(GrMultiWide) <= 4096u, "GrMultiWide exceeds 4 KiB CUDA launch parameter limit");

template <int NG>
struct alignas(16) GrDownWideSmem {
    alignas(16) uint16_t xs_bf[NG * 8][BF_KC];
    alignas(16) uint32_t s_w[WARPS][16][BF_SW_STRIDE];
    union {
        float red_b[NG * 8][BF_NB];
        float p_acc[WARPS][8][16];
    } scratch;
};
struct GrDownDummySmem {
    uint4 pad;
};

__device__ __forceinline__ void gr_q8_tail_wide(const GrMultiWide& m, int d0) {
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned* c = m.q8_cnt + d0 / 32;
        last = atomicAdd(c, 1u) == 1u;
        if (last) atomicExch(c, 0u);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int c0 = (d0 / 32) * 32;
    for (int k = warp; k < m.T; k += WARPS) {
        const float xi = *reinterpret_cast<const volatile float*>(m.a[k].mixed + c0 + lane);
        float amax = fabsf(xi), sum = xi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float d = q8_1_finite(q81_div(amax, 127.0f));
        const int8_t q = q8_1_quant(xi, d, amax);
        GrQ81* y = reinterpret_cast<GrQ81*>(m.a[k].q8_mixed) + c0 / 32;
        y->qs[lane] = q;
        if (lane == 0) y->ds = q8_1_ds(d, sum);
    }
}

template <int NG>
__global__ void __launch_bounds__(THREADS) gr_down_bf16_tc_wide_kernel(GrMultiWide m, float* __restrict__ part,
                                                                       float* __restrict__ ssg) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int MT = NG * 8;
    constexpr bool kUseDynSmem = sizeof(GrDownWideSmem<NG>) > 48u * 1024u;
    __shared__ typename std::conditional<kUseDynSmem, GrDownDummySmem, GrDownWideSmem<NG>>::type static_sm;
    extern __shared__ __align__(16) uint8_t dyn_sm_raw[];
    GrDownWideSmem<NG>* const sm = kUseDynSmem
        ? reinterpret_cast<GrDownWideSmem<NG>*>(dyn_sm_raw)
        : reinterpret_cast<GrDownWideSmem<NG>*>(&static_sm);
    auto& xs_bf = sm->xs_bf;
    auto& s_w = sm->s_w;
    auto& scratch = sm->scratch;

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / BF_CPS;
    const bool inj = (rg == BF_RG64);
    const int T = m.T;

    for (int kb = warp; kb < T * BF_NB; kb += WARPS) {
        const int k = kb / BF_NB;
        const int b = kb - k * BF_NB;
        const GrTokWide& a = m.a[k];
        const int col = kc * BF_KC + b * 32 + lane;
        float r = a.R[col];
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC);
            r = fmaf(a.bo_prev[col - c * N], gw, r);
        }
        const float ss_blk = warp_sum(r * r);
        if (rg == 0 && lane == 0) scratch.red_b[k][b] = ss_blk;
        const float xv = r * m.w_norm[col];
        xs_bf[k][b * 32 + lane] = __bfloat16_as_ushort(__float2bfloat16_rn(xv));
    }
    __syncthreads();
    if (rg == 0) {
        for (int k = t; k < T; k += THREADS) {
            float s = 0.0f;
#pragma unroll
            for (int b = 0; b < BF_NB; ++b) s += scratch.red_b[k][b];
            ssg[(size_t) k * BF_NKC + kc] = s;
        }
    }

    if (inj) {
        if (m.w_inject == nullptr || warp >= HC) return;
        const int r = warp;
        const uint16_t* wr = m.w_inject + (size_t) r * D + (size_t) kc * BF_KC;
        float acc[MT];
#pragma unroll
        for (int k = 0; k < MT; ++k) acc[k] = 0.0f;
        for (int b = 0; b < BF_NB; ++b) {
            const float wv = __uint_as_float((uint32_t) __ldg(wr + b * 32 + lane) << 16);
#pragma unroll
            for (int k = 0; k < MT; ++k) {
                if (k < T) {
                    const float xv = __uint_as_float((uint32_t) xs_bf[k][b * 32 + lane] << 16);
                    acc[k] = fmaf(wv, xv, acc[k]);
                }
            }
        }
#pragma unroll
        for (int k = 0; k < MT; ++k) {
            if (k < T) {
                const float v = warp_sum(acc[k]);
                if (lane == 0) part[((size_t) k * BF_NKC + kc) * PR + LR + r] = v;
            }
        }
        return;
    }

    __syncthreads();  // ensure scratch.red_b reads complete before aliasing to scratch.p_acc

    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;
    const int ld_r = lane >> 3;
    const int ld_v = lane & 7;
    constexpr int K_PER_WARP = BF_KC / WARPS;
    const int k_start = warp * K_PER_WARP;
    const uint16_t* w_kc = m.w_down + (size_t) kc * BF_KC + k_start;

    uint4 pref[4];
    {
        const int r_base = rg * 64;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const uint4* src4 = reinterpret_cast<const uint4*>(w_kc + (size_t) (r_base + ri * 4 + ld_r) * D);
            pref[ri] = ldg_v4(src4 + ld_v);
        }
    }

#pragma unroll
    for (int tile = 0; tile < 4; ++tile) {
        const int r_base = rg * 64 + tile * 16;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            *reinterpret_cast<uint4*>(&s_w[warp][ri * 4 + ld_r][ld_v * 4]) = pref[ri];
        }
        __syncwarp();
        if (tile < 3) {
            const int next_base = r_base + 16;
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const uint4* src4 = reinterpret_cast<const uint4*>(w_kc + (size_t) (next_base + ri * 4 + ld_r) * D);
                pref[ri] = ldg_v4(src4 + ld_v);
            }
        }
        float acc[NG][4];
#pragma unroll
        for (int ng = 0; ng < NG; ++ng) {
            acc[ng][0] = 0.0f; acc[ng][1] = 0.0f; acc[ng][2] = 0.0f; acc[ng][3] = 0.0f;
        }
#pragma unroll
        for (int ko = 0; ko < K_PER_WARP; ko += 16) {
            const int u0 = (ko >> 1) + tig;
            const uint32_t a0 = s_w[warp][g][u0];
            const uint32_t a1 = s_w[warp][8 + g][u0];
            const uint32_t a2 = s_w[warp][g][u0 + 4];
            const uint32_t a3 = s_w[warp][8 + g][u0 + 4];
#pragma unroll
            for (int ng = 0; ng < NG; ++ng) {
                const int tg = ng * 8 + g;
                const uint32_t b0 = (tg < T) ? *reinterpret_cast<const uint32_t*>(&xs_bf[tg][k_start + ko + 2 * tig]) : 0u;
                const uint32_t b1 = (tg < T) ? *reinterpret_cast<const uint32_t*>(&xs_bf[tg][k_start + ko + 8 + 2 * tig]) : 0u;
                gr_mma_bf16_m16n8k16(acc[ng], a0, a1, a2, a3, b0, b1);
            }
        }
#pragma unroll
        for (int ng = 0; ng < NG; ++ng) {
            const int base_t = ng * 8;
            if (base_t >= T) break;
            const int nt_g = min(8, T - base_t);
            if (t0 < nt_g) { scratch.p_acc[warp][t0][g] = acc[ng][0]; scratch.p_acc[warp][t0][8 + g] = acc[ng][2]; }
            if (t1 < nt_g) { scratch.p_acc[warp][t1][g] = acc[ng][1]; scratch.p_acc[warp][t1][8 + g] = acc[ng][3]; }
            __syncthreads();
            for (int idx = t; idx < nt_g * 16; idx += THREADS) {
                const int tk = idx >> 4;
                const int lr = idx & 15;
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < WARPS; ++w) sum += scratch.p_acc[w][tk][lr];
                part[((size_t) (base_t + tk) * BF_NKC + kc) * PR + r_base + lr] = sum;
            }
            if (ng + 1 < NG && base_t + 8 < T) __syncthreads();
        }
        if (tile < 3) __syncthreads();
    }
#else
    (void) m; (void) part; (void) ssg;
#endif
}

__global__ void __launch_bounds__(THREADS) gr_part_reduce_bf16_wide_kernel(GrMultiWide m, const float* __restrict__ part,
                                                                           const float* __restrict__ ssg) {
    const int k = blockIdx.x;
    const int t = threadIdx.x;
    __shared__ float rs_s[HC];
    if (t < HC) {
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < BF_CPS; ++j) ss += ssg[(size_t) k * BF_NKC + t * BF_CPS + j];
        const float r = rsqrtf(ss / (float) N + m.eps);
        rs_s[t] = r;
        m.a[k].rs[t] = r;
    }
    __syncthreads();
    for (int r = t; r < PR; r += THREADS) {
        if (r >= LR && m.w_inject == nullptr) continue;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float pv = 0.0f;
#pragma unroll
            for (int j = 0; j < BF_CPS; ++j) pv += part[((size_t) k * BF_NKC + c * BF_CPS + j) * PR + r];
            sum = fmaf(rs_s[c], pv, sum);
        }
        if (r < LR) {
            const float x = sum / (float) HC;
            m.a[k].lo[r] = x / (1.0f + __expf(-x));
        } else {
            m.a[k].inject_out[r - LR] = sum;
        }
    }
}

template <int NG>
__global__ void __launch_bounds__(THREADS) gr_up_bf16_tc_wide_kernel(GrMultiWide m) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int MT = NG * 8;
    __shared__ alignas(16) uint16_t lo_bf[MT][LR];
    __shared__ float rsS[MT][HC];
    __shared__ alignas(16) uint32_t s_w[WARPS][16][BF_SW_STRIDE];
    __shared__ float g_out[8][HC][UPM_COLS];
    __shared__ float p1[HC][8][UPM_COLS];

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UPM_COLS;
    const int c = warp & 3;
    const int kh = warp >> 2;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;
    const int ld_r = lane >> 3;
    const int ld_v = lane & 7;
    const int r_base = c * N + d0;
    const int r0 = r_base + g;
    const int r1 = r0 + 8;
    const int T = m.T;

    constexpr int K_HALF = LR / 2;
    const int k_warp = kh * K_HALF;

    uint4 pref[4];
    {
        const uint16_t* w_stg0 = m.w_up + (size_t) r_base * LR + k_warp;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const uint4* src4 = reinterpret_cast<const uint4*>(w_stg0 + (size_t) (ri * 4 + ld_r) * LR);
            pref[ri] = ldg_v4(src4 + ld_v);
        }
    }
    for (int i = t; i < T * HC; i += THREADS) {
        const int k = i / HC, sc = i - k * HC;
        rsS[k][sc] = m.a[k].rs[sc];
    }
    for (int i = t; i < T * LR; i += THREADS) {
        const int k = i / LR, r = i - k * LR;
        lo_bf[k][r] = __bfloat16_as_ushort(__float2bfloat16_rn(m.a[k].lo[r]));
    }
    __syncthreads();

    float acc[NG][4];
#pragma unroll
    for (int ng = 0; ng < NG; ++ng) {
        acc[ng][0] = 0.0f; acc[ng][1] = 0.0f; acc[ng][2] = 0.0f; acc[ng][3] = 0.0f;
    }

#pragma unroll
    for (int stg = 0; stg < K_HALF; stg += 64) {
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            *reinterpret_cast<uint4*>(&s_w[warp][ri * 4 + ld_r][ld_v * 4]) = pref[ri];
        }
        __syncwarp();
        if (stg + 64 < K_HALF) {
            const uint16_t* w_next = m.w_up + (size_t) r_base * LR + (k_warp + stg + 64);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const uint4* src4 = reinterpret_cast<const uint4*>(w_next + (size_t) (ri * 4 + ld_r) * LR);
                pref[ri] = ldg_v4(src4 + ld_v);
            }
        }
#pragma unroll
        for (int ko = 0; ko < 64; ko += 16) {
            const int u0 = (ko >> 1) + tig;
            const int k = k_warp + stg + ko;
            const uint32_t a0 = s_w[warp][g][u0];
            const uint32_t a1 = s_w[warp][8 + g][u0];
            const uint32_t a2 = s_w[warp][g][u0 + 4];
            const uint32_t a3 = s_w[warp][8 + g][u0 + 4];
#pragma unroll
            for (int ng = 0; ng < NG; ++ng) {
                const int tg = ng * 8 + g;
                const uint32_t b0 = (tg < T) ? *reinterpret_cast<const uint32_t*>(&lo_bf[tg][k + 2 * tig]) : 0u;
                const uint32_t b1 = (tg < T) ? *reinterpret_cast<const uint32_t*>(&lo_bf[tg][k + 8 + 2 * tig]) : 0u;
                gr_mma_bf16_m16n8k16(acc[ng], a0, a1, a2, a3, b0, b1);
            }
        }
    }

#pragma unroll
    for (int ng = 0; ng < NG; ++ng) {
        const int base_t = ng * 8;
        if (base_t >= T) break;
        const int nt_g = min(8, T - base_t);
        if (kh == 1) {
            if (t0 < nt_g) { p1[c][t0][g] = acc[ng][0]; p1[c][t0][8 + g] = acc[ng][2]; }
            if (t1 < nt_g) { p1[c][t1][g] = acc[ng][1]; p1[c][t1][8 + g] = acc[ng][3]; }
        }
        __syncthreads();
        if (kh == 0) {
            const int ts[2] = {t0, t1};
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int lk = ts[s];
                if (lk >= nt_g) continue;
                const int tk = base_t + lk;
                const GrTokWide& a = m.a[tk];
                const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
                const float rs = rsS[tk][c];
                float rv0 = a.R[r0];
                if (a.apply) {
                    rv0 = fmaf(a.bo_prev[d0 + g], gw, rv0);
                    a.R_out[r0] = rv0;
                }
                g_out[lk][c][g] = (rv0 * m.w_norm[r0] * rs) * sigmoidf_(acc[ng][s] + p1[c][lk][g]);

                float rv1 = a.R[r1];
                if (a.apply) {
                    rv1 = fmaf(a.bo_prev[d0 + 8 + g], gw, rv1);
                    a.R_out[r1] = rv1;
                }
                g_out[lk][c][8 + g] = (rv1 * m.w_norm[r1] * rs) * sigmoidf_(acc[ng][2 + s] + p1[c][lk][8 + g]);
            }
        }
        __syncthreads();
        for (int i = t; i < nt_g * UPM_COLS; i += THREADS) {
            const int lk = i / UPM_COLS, col = i - lk * UPM_COLS;
            float sum = 0.0f;
#pragma unroll
            for (int sc = 0; sc < HC; ++sc) sum += g_out[lk][sc][col];
            m.a[base_t + lk].mixed[d0 + col] = sum / (float) HC;
        }
        if (ng + 1 < NG && base_t + 8 < T) __syncthreads();
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail_wide(m, d0);
#else
    (void) m;
#endif
}

template <int NG>
__global__ void __launch_bounds__(THREADS) gr_down_bf16_tc_wide_pdl_kernel(GrMultiWide m_, float* part_, float* ssg_) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int MT = NG * 8;
    constexpr bool kUseDynSmem = sizeof(GrDownWideSmem<NG>) > 48u * 1024u;
    __shared__ typename std::conditional<kUseDynSmem, GrDownDummySmem, GrDownWideSmem<NG>>::type static_sm;
    extern __shared__ __align__(16) uint8_t dyn_sm_raw[];
    GrDownWideSmem<NG>* const sm = kUseDynSmem
        ? reinterpret_cast<GrDownWideSmem<NG>*>(dyn_sm_raw)
        : reinterpret_cast<GrDownWideSmem<NG>*>(&static_sm);
    auto& xs_bf = sm->xs_bf;
    auto& s_w = sm->s_w;
    auto& scratch = sm->scratch;

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / BF_CPS;
    const bool inj = (rg == BF_RG64);
    const int ld_r = lane >> 3;
    const int ld_v = lane & 7;
    constexpr int K_PER_WARP = BF_KC / WARPS;
    const int k_start = warp * K_PER_WARP;
    const uint16_t* __restrict__ w_kc = m_.w_down + (size_t) kc * BF_KC + k_start;

    uint4 pref[4];
    if (!inj) {
        const int r_base = rg * 64;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const uint4* src4 = reinterpret_cast<const uint4*>(w_kc + (size_t) (r_base + ri * 4 + ld_r) * D);
            pref[ri] = ldg_v4(src4 + ld_v);
        }
    }

    pdl_wait();
    const GrMultiWide m = m_;
    float* __restrict__ part = part_;
    float* __restrict__ ssg = ssg_;
    const int T = m.T;

    for (int kb = warp; kb < T * BF_NB; kb += WARPS) {
        const int k = kb / BF_NB;
        const int b = kb - k * BF_NB;
        const GrTokWide& a = m.a[k];
        const int col = kc * BF_KC + b * 32 + lane;
        float r = a.R[col];
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC);
            r = fmaf(a.bo_prev[col - c * N], gw, r);
        }
        const float ss_blk = warp_sum(r * r);
        if (rg == 0 && lane == 0) scratch.red_b[k][b] = ss_blk;
        const float xv = r * m.w_norm[col];
        xs_bf[k][b * 32 + lane] = __bfloat16_as_ushort(__float2bfloat16_rn(xv));
    }
    __syncthreads();
    if (rg == 0) {
        for (int k = t; k < T; k += THREADS) {
            float s = 0.0f;
#pragma unroll
            for (int b = 0; b < BF_NB; ++b) s += scratch.red_b[k][b];
            ssg[(size_t) k * BF_NKC + kc] = s;
        }
    }

    if (inj) {
        if (m.w_inject != nullptr && warp < HC) {
            const int r = warp;
            const uint16_t* wr = m.w_inject + (size_t) r * D + (size_t) kc * BF_KC;
            float acc[MT];
#pragma unroll
            for (int k = 0; k < MT; ++k) acc[k] = 0.0f;
            for (int b = 0; b < BF_NB; ++b) {
                const float wv = __uint_as_float((uint32_t) __ldg(wr + b * 32 + lane) << 16);
#pragma unroll
                for (int k = 0; k < MT; ++k) {
                    if (k < T) {
                        const float xv = __uint_as_float((uint32_t) xs_bf[k][b * 32 + lane] << 16);
                        acc[k] = fmaf(wv, xv, acc[k]);
                    }
                }
            }
#pragma unroll
            for (int k = 0; k < MT; ++k) {
                if (k < T) {
                    const float v = warp_sum(acc[k]);
                    if (lane == 0) part[((size_t) k * BF_NKC + kc) * PR + LR + r] = v;
                }
            }
        }
        pdl_trigger();
        return;
    }

    __syncthreads();

    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;

#pragma unroll
    for (int tile = 0; tile < 4; ++tile) {
        const int r_base = rg * 64 + tile * 16;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            *reinterpret_cast<uint4*>(&s_w[warp][ri * 4 + ld_r][ld_v * 4]) = pref[ri];
        }
        __syncwarp();
        if (tile < 3) {
            const int next_base = r_base + 16;
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const uint4* src4 = reinterpret_cast<const uint4*>(w_kc + (size_t) (next_base + ri * 4 + ld_r) * D);
                pref[ri] = ldg_v4(src4 + ld_v);
            }
        }
        float acc[NG][4];
#pragma unroll
        for (int ng = 0; ng < NG; ++ng) {
            acc[ng][0] = 0.0f; acc[ng][1] = 0.0f; acc[ng][2] = 0.0f; acc[ng][3] = 0.0f;
        }
#pragma unroll
        for (int ko = 0; ko < K_PER_WARP; ko += 16) {
            const int u0 = (ko >> 1) + tig;
            const uint32_t a0 = s_w[warp][g][u0];
            const uint32_t a1 = s_w[warp][8 + g][u0];
            const uint32_t a2 = s_w[warp][g][u0 + 4];
            const uint32_t a3 = s_w[warp][8 + g][u0 + 4];
#pragma unroll
            for (int ng = 0; ng < NG; ++ng) {
                const int tg = ng * 8 + g;
                const uint32_t b0 = (tg < T) ? *reinterpret_cast<const uint32_t*>(&xs_bf[tg][k_start + ko + 2 * tig]) : 0u;
                const uint32_t b1 = (tg < T) ? *reinterpret_cast<const uint32_t*>(&xs_bf[tg][k_start + ko + 8 + 2 * tig]) : 0u;
                gr_mma_bf16_m16n8k16(acc[ng], a0, a1, a2, a3, b0, b1);
            }
        }
#pragma unroll
        for (int ng = 0; ng < NG; ++ng) {
            const int base_t = ng * 8;
            if (base_t >= T) break;
            const int nt_g = min(8, T - base_t);
            if (t0 < nt_g) { scratch.p_acc[warp][t0][g] = acc[ng][0]; scratch.p_acc[warp][t0][8 + g] = acc[ng][2]; }
            if (t1 < nt_g) { scratch.p_acc[warp][t1][g] = acc[ng][1]; scratch.p_acc[warp][t1][8 + g] = acc[ng][3]; }
            __syncthreads();
            for (int idx = t; idx < nt_g * 16; idx += THREADS) {
                const int tk = idx >> 4;
                const int lr = idx & 15;
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < WARPS; ++w) sum += scratch.p_acc[w][tk][lr];
                part[((size_t) (base_t + tk) * BF_NKC + kc) * PR + r_base + lr] = sum;
            }
            if (ng + 1 < NG && base_t + 8 < T) __syncthreads();
        }
        if (tile < 3) __syncthreads();
    }
    pdl_trigger();
#else
    (void) m_; (void) part_; (void) ssg_;
#endif
}

__global__ void __launch_bounds__(THREADS) gr_part_reduce_bf16_wide_pdl_kernel(GrMultiWide m_, const float* part_,
                                                                               const float* ssg_) {
#if !defined(__HIPCC__)
    pdl_wait();
    const GrMultiWide m = m_;
    const float* STRATA_PDL_RESTRICT part = part_;
    const float* STRATA_PDL_RESTRICT ssg = ssg_;
    const int k = blockIdx.x;
    const int t = threadIdx.x;
    __shared__ float rs_s[HC];
    if (t < HC) {
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < BF_CPS; ++j) ss += ssg[(size_t) k * BF_NKC + t * BF_CPS + j];
        const float r = rsqrtf(ss / (float) N + m.eps);
        rs_s[t] = r;
        m.a[k].rs[t] = r;
    }
    __syncthreads();
    for (int r = t; r < PR; r += THREADS) {
        if (r >= LR && m.w_inject == nullptr) continue;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float pv = 0.0f;
#pragma unroll
            for (int j = 0; j < BF_CPS; ++j) pv += part[((size_t) k * BF_NKC + c * BF_CPS + j) * PR + r];
            sum = fmaf(rs_s[c], pv, sum);
        }
        if (r < LR) {
            const float x = sum / (float) HC;
            m.a[k].lo[r] = x / (1.0f + __expf(-x));
        } else {
            m.a[k].inject_out[r - LR] = sum;
        }
    }
    pdl_trigger();
#else
    (void) m_; (void) part_; (void) ssg_;
#endif
}

template <int NG>
__global__ void __launch_bounds__(THREADS) gr_up_bf16_tc_wide_pdl_kernel(GrMultiWide m_) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int MT = NG * 8;
    __shared__ alignas(16) uint16_t lo_bf[MT][LR];
    __shared__ float rsS[MT][HC];
    __shared__ alignas(16) uint32_t s_w[WARPS][16][BF_SW_STRIDE];
    __shared__ float g_out[8][HC][UPM_COLS];
    __shared__ float p1[HC][8][UPM_COLS];

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UPM_COLS;
    const int c = warp & 3;
    const int kh = warp >> 2;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;
    const int ld_r = lane >> 3;
    const int ld_v = lane & 7;
    const int r_base = c * N + d0;
    constexpr int K_HALF = LR / 2;
    const int k_warp = kh * K_HALF;

    uint4 pref[4];
    {
        const uint16_t* __restrict__ w_stg0 = m_.w_up + (size_t) r_base * LR + k_warp;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const uint4* src4 = reinterpret_cast<const uint4*>(w_stg0 + (size_t) (ri * 4 + ld_r) * LR);
            pref[ri] = ldg_v4(src4 + ld_v);
        }
    }

    pdl_wait();
    const GrMultiWide m = m_;
    const int T = m.T;

    for (int i = t; i < T * HC; i += THREADS) {
        const int k = i / HC, sc = i - k * HC;
        rsS[k][sc] = m.a[k].rs[sc];
    }
    for (int i = t; i < T * LR; i += THREADS) {
        const int k = i / LR, r = i - k * LR;
        lo_bf[k][r] = __bfloat16_as_ushort(__float2bfloat16_rn(m.a[k].lo[r]));
    }
    __syncthreads();

    float acc[NG][4];
#pragma unroll
    for (int ng = 0; ng < NG; ++ng) {
        acc[ng][0] = 0.0f; acc[ng][1] = 0.0f; acc[ng][2] = 0.0f; acc[ng][3] = 0.0f;
    }

#pragma unroll
    for (int stg = 0; stg < K_HALF; stg += 64) {
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            *reinterpret_cast<uint4*>(&s_w[warp][ri * 4 + ld_r][ld_v * 4]) = pref[ri];
        }
        __syncwarp();
        if (stg + 64 < K_HALF) {
            const uint16_t* __restrict__ w_next = m_.w_up + (size_t) r_base * LR + (k_warp + stg + 64);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const uint4* src4 = reinterpret_cast<const uint4*>(w_next + (size_t) (ri * 4 + ld_r) * LR);
                pref[ri] = ldg_v4(src4 + ld_v);
            }
        }
#pragma unroll
        for (int ko = 0; ko < 64; ko += 16) {
            const int u0 = (ko >> 1) + tig;
            const int k = k_warp + stg + ko;
            const uint32_t a0 = s_w[warp][g][u0];
            const uint32_t a1 = s_w[warp][8 + g][u0];
            const uint32_t a2 = s_w[warp][g][u0 + 4];
            const uint32_t a3 = s_w[warp][8 + g][u0 + 4];
#pragma unroll
            for (int ng = 0; ng < NG; ++ng) {
                const int tg = ng * 8 + g;
                const uint32_t b0 = (tg < T) ? *reinterpret_cast<const uint32_t*>(&lo_bf[tg][k + 2 * tig]) : 0u;
                const uint32_t b1 = (tg < T) ? *reinterpret_cast<const uint32_t*>(&lo_bf[tg][k + 8 + 2 * tig]) : 0u;
                gr_mma_bf16_m16n8k16(acc[ng], a0, a1, a2, a3, b0, b1);
            }
        }
    }

#pragma unroll
    for (int ng = 0; ng < NG; ++ng) {
        const int base_t = ng * 8;
        if (base_t >= T) break;
        const int nt_g = min(8, T - base_t);
        if (kh == 1) {
            if (t0 < nt_g) { p1[c][t0][g] = acc[ng][0]; p1[c][t0][8 + g] = acc[ng][2]; }
            if (t1 < nt_g) { p1[c][t1][g] = acc[ng][1]; p1[c][t1][8 + g] = acc[ng][3]; }
        }
        __syncthreads();
        if (kh == 0) {
            if (t0 < nt_g) {
                g_out[t0][c][g] = acc[ng][0] + p1[c][t0][g];
                g_out[t0][c][8 + g] = acc[ng][2] + p1[c][t0][8 + g];
            }
            if (t1 < nt_g) {
                g_out[t1][c][g] = acc[ng][1] + p1[c][t1][g];
                g_out[t1][c][8 + g] = acc[ng][3] + p1[c][t1][8 + g];
            }
        }
        __syncthreads();
        for (int idx = t; idx < nt_g * HC * UPM_COLS; idx += THREADS) {
            const int col = idx & 15;
            const int sc = (idx >> 4) & 3;
            const int lk = idx >> 6;
            const int tk = base_t + lk;
            const GrTokWide& a = m.a[tk];
            const int rr = sc * N + d0 + col;
            float rv = a.R[rr];
            if (a.apply) {
                const float gw = 2.0f * sigmoidf_(a.inj_prev[sc] / (float) HC);
                rv = fmaf(a.bo_prev[d0 + col], gw, rv);
                a.R_out[rr] = rv;
            }
            g_out[lk][sc][col] = (rv * m.w_norm[rr] * rsS[tk][sc]) * sigmoidf_(g_out[lk][sc][col]);
        }
        __syncthreads();
        for (int i = t; i < nt_g * UPM_COLS; i += THREADS) {
            const int lk = i / UPM_COLS, col = i - lk * UPM_COLS;
            float sum = 0.0f;
#pragma unroll
            for (int sc = 0; sc < HC; ++sc) sum += g_out[lk][sc][col];
            m.a[base_t + lk].mixed[d0 + col] = sum / (float) HC;
        }
        if (ng + 1 < NG && base_t + 8 < T) __syncthreads();
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail_wide(m, d0);
    pdl_trigger();
#else
    (void) m_;
#endif
}

template <int NG, bool PDL>
__global__ void __launch_bounds__(THREADS) gr_down_bf16_tc_wide_fuse_red_kernel(
    GrMultiWide m_, float* part_, float* ssg_, unsigned* done_cnt_) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int MT = NG * 8;
    constexpr bool kUseDynSmem = sizeof(GrDownWideSmem<NG>) > 48u * 1024u;
    __shared__ typename std::conditional<kUseDynSmem, GrDownDummySmem, GrDownWideSmem<NG>>::type static_sm;
    extern __shared__ __align__(16) uint8_t dyn_sm_raw[];
    GrDownWideSmem<NG>* const sm = kUseDynSmem
        ? reinterpret_cast<GrDownWideSmem<NG>*>(dyn_sm_raw)
        : reinterpret_cast<GrDownWideSmem<NG>*>(&static_sm);
    auto& xs_bf = sm->xs_bf;
    auto& s_w = sm->s_w;
    auto& scratch = sm->scratch;
    __shared__ int s_is_last;

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / BF_CPS;
    const bool inj = (rg == BF_RG64);
    const int ld_r = lane >> 3;
    const int ld_v = lane & 7;
    constexpr int K_PER_WARP = BF_KC / WARPS;
    const int k_start = warp * K_PER_WARP;
    const uint16_t* __restrict__ w_kc = m_.w_down + (size_t) kc * BF_KC + k_start;

    uint4 pref[4];
    if constexpr (PDL) {
        if (!inj) {
            const int r_base = rg * 64;
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const uint4* src4 = reinterpret_cast<const uint4*>(w_kc + (size_t) (r_base + ri * 4 + ld_r) * D);
                pref[ri] = ldg_v4(src4 + ld_v);
            }
        }
        pdl_wait();
    }

    const GrMultiWide m = m_;
    float* __restrict__ part = part_;
    float* __restrict__ ssg = ssg_;
    unsigned* __restrict__ done_cnt = done_cnt_;
    const int T = m.T;
    float* const ssg_rg = ssg + (size_t) rg * (size_t) T * (size_t) BF_NKC;

    for (int kb = warp; kb < T * BF_NB; kb += WARPS) {
        const int k = kb / BF_NB;
        const int b = kb - k * BF_NB;
        const GrTokWide& a = m.a[k];
        const int col = kc * BF_KC + b * 32 + lane;
        float r = a.R[col];
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC);
            r = fmaf(a.bo_prev[col - c * N], gw, r);
        }
        const float ss_blk = warp_sum(r * r);
        if (lane == 0) scratch.red_b[k][b] = ss_blk;
        const float xv = r * m.w_norm[col];
        xs_bf[k][b * 32 + lane] = __bfloat16_as_ushort(__float2bfloat16_rn(xv));
    }
    __syncthreads();
    for (int k = t; k < T; k += THREADS) {
        float s = 0.0f;
#pragma unroll
        for (int b = 0; b < BF_NB; ++b) s += scratch.red_b[k][b];
        ssg_rg[(size_t) k * BF_NKC + kc] = s;
    }

    if (inj) {
        if (m.w_inject == nullptr) {
            if constexpr (PDL) pdl_trigger();
            return;
        }
        if (warp < HC) {
            const int r = warp;
            const uint16_t* wr = m.w_inject + (size_t) r * D + (size_t) kc * BF_KC;
            float acc[MT];
#pragma unroll
            for (int k = 0; k < MT; ++k) acc[k] = 0.0f;
            for (int b = 0; b < BF_NB; ++b) {
                const float wv = __uint_as_float((uint32_t) __ldg(wr + b * 32 + lane) << 16);
#pragma unroll
                for (int k = 0; k < MT; ++k) {
                    if (k < T) {
                        const float xv = __uint_as_float((uint32_t) xs_bf[k][b * 32 + lane] << 16);
                        acc[k] = fmaf(wv, xv, acc[k]);
                    }
                }
            }
#pragma unroll
            for (int k = 0; k < MT; ++k) {
                if (k < T) {
                    const float v = warp_sum(acc[k]);
                    if (lane == 0) part[((size_t) k * BF_NKC + kc) * PR + LR + r] = v;
                }
            }
        }
    } else {
        __syncthreads();  // ensure scratch.red_b reads complete before aliasing to scratch.p_acc

        const int g = lane >> 2;
        const int tig = lane & 3;
        const int t0 = 2 * tig;
        const int t1 = t0 + 1;

        if constexpr (!PDL) {
            const int r_base = rg * 64;
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const uint4* src4 = reinterpret_cast<const uint4*>(w_kc + (size_t) (r_base + ri * 4 + ld_r) * D);
                pref[ri] = ldg_v4(src4 + ld_v);
            }
        }

#pragma unroll
        for (int tile = 0; tile < 4; ++tile) {
            const int r_base = rg * 64 + tile * 16;
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                *reinterpret_cast<uint4*>(&s_w[warp][ri * 4 + ld_r][ld_v * 4]) = pref[ri];
            }
            __syncwarp();
            if (tile < 3) {
                const int next_base = r_base + 16;
#pragma unroll
                for (int ri = 0; ri < 4; ++ri) {
                    const uint4* src4 = reinterpret_cast<const uint4*>(w_kc + (size_t) (next_base + ri * 4 + ld_r) * D);
                    pref[ri] = ldg_v4(src4 + ld_v);
                }
            }
            float acc[NG][4];
#pragma unroll
            for (int ng = 0; ng < NG; ++ng) {
                acc[ng][0] = 0.0f; acc[ng][1] = 0.0f; acc[ng][2] = 0.0f; acc[ng][3] = 0.0f;
            }
#pragma unroll
            for (int ko = 0; ko < K_PER_WARP; ko += 16) {
                const int u0 = (ko >> 1) + tig;
                const uint32_t a0 = s_w[warp][g][u0];
                const uint32_t a1 = s_w[warp][8 + g][u0];
                const uint32_t a2 = s_w[warp][g][u0 + 4];
                const uint32_t a3 = s_w[warp][8 + g][u0 + 4];
#pragma unroll
                for (int ng = 0; ng < NG; ++ng) {
                    const int tg = ng * 8 + g;
                    const uint32_t b0 = (tg < T) ? *reinterpret_cast<const uint32_t*>(&xs_bf[tg][k_start + ko + 2 * tig]) : 0u;
                    const uint32_t b1 = (tg < T) ? *reinterpret_cast<const uint32_t*>(&xs_bf[tg][k_start + ko + 8 + 2 * tig]) : 0u;
                    gr_mma_bf16_m16n8k16(acc[ng], a0, a1, a2, a3, b0, b1);
                }
            }
#pragma unroll
            for (int ng = 0; ng < NG; ++ng) {
                const int base_t = ng * 8;
                if (base_t >= T) break;
                const int nt_g = min(8, T - base_t);
                if (t0 < nt_g) { scratch.p_acc[warp][t0][g] = acc[ng][0]; scratch.p_acc[warp][t0][8 + g] = acc[ng][2]; }
                if (t1 < nt_g) { scratch.p_acc[warp][t1][g] = acc[ng][1]; scratch.p_acc[warp][t1][8 + g] = acc[ng][3]; }
                __syncthreads();
                for (int idx = t; idx < nt_g * 16; idx += THREADS) {
                    const int tk = idx >> 4;
                    const int lr = idx & 15;
                    float sum = 0.0f;
#pragma unroll
                    for (int w = 0; w < WARPS; ++w) sum += scratch.p_acc[w][tk][lr];
                    part[((size_t) (base_t + tk) * BF_NKC + kc) * PR + r_base + lr] = sum;
                }
                if (ng + 1 < NG && base_t + 8 < T) __syncthreads();
            }
            if (tile < 3) __syncthreads();
        }
    }

    __threadfence();
    __syncthreads();
    if constexpr (PDL) pdl_trigger();
    if (t == 0) {
        const unsigned prev = atomicAdd(&done_cnt[rg * 32], 1u);
        if (prev == (unsigned) (BF_NKC - 1)) {
            atomicExch(&done_cnt[rg * 32], 0u);
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();
    if (!s_is_last) return;
    __threadfence();

    for (int idx = t; idx < T * HC; idx += THREADS) {
        const int k = idx / HC;
        const int sc = idx - k * HC;
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < BF_CPS; ++j) {
            ss += __ldcg(&ssg_rg[(size_t) k * BF_NKC + sc * BF_CPS + j]);
        }
        const float rv = rsqrtf(ss / (float) N + m.eps);
        scratch.red_b[k][sc] = rv;
        if (rg == 0) m.a[k].rs[sc] = rv;
    }
    __syncthreads();

    if (!inj) {
        const int r_base = rg * 64;
        for (int idx = t; idx < T * 64; idx += THREADS) {
            const int k = idx >> 6;
            const int lr = idx & 63;
            const int r = r_base + lr;
            float sum = 0.0f;
#pragma unroll
            for (int cs = 0; cs < HC; ++cs) {
                float pv = 0.0f;
#pragma unroll
                for (int j = 0; j < BF_CPS; ++j) {
                    pv += __ldcg(&part[((size_t) k * BF_NKC + cs * BF_CPS + j) * PR + r]);
                }
                sum = fmaf(scratch.red_b[k][cs], pv, sum);
            }
            const float x = sum / (float) HC;
            m.a[k].lo[r] = x / (1.0f + __expf(-x));
        }
    } else {
        for (int idx = t; idx < T * HC; idx += THREADS) {
            const int k = idx / HC;
            const int ir = idx - k * HC;
            const int r = LR + ir;
            float sum = 0.0f;
#pragma unroll
            for (int cs = 0; cs < HC; ++cs) {
                float pv = 0.0f;
#pragma unroll
                for (int j = 0; j < BF_CPS; ++j) {
                    pv += __ldcg(&part[((size_t) k * BF_NKC + cs * BF_CPS + j) * PR + r]);
                }
                sum = fmaf(scratch.red_b[k][cs], pv, sum);
            }
            m.a[k].inject_out[ir] = sum;
        }
    }
#else
    (void) m_; (void) part_; (void) ssg_; (void) done_cnt_;
#endif
}

template <int NG>
static bool ensure_bf16tc_wide_fuse_red_smem(int dev, bool pdl) {
    constexpr size_t sm_bytes = sizeof(GrDownWideSmem<NG>);
    if constexpr (sm_bytes <= 48u * 1024u) {
        (void) dev; (void) pdl;
        return true;
    } else {
        static std::mutex mu;
        static int ok_dev[64][2] = {};
        if (dev < 0 || dev >= 64) return false;
        const int idx = pdl ? 1 : 0;
        std::lock_guard<std::mutex> lk(mu);
        if (ok_dev[dev][idx] != 0) return ok_dev[dev][idx] > 0;
        cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
        int optin = 0;
        bool good = false;
        if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
            optin >= (int) sm_bytes + 1024) {
            cudaError_t err = cudaSuccess;
            if (pdl) {
                err = cudaFuncSetAttribute(gr_down_bf16_tc_wide_fuse_red_kernel<NG, true>,
                                           cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm_bytes);
                if (err == cudaSuccess) {
                    (void) cudaFuncSetAttribute(gr_down_bf16_tc_wide_fuse_red_kernel<NG, true>,
                                                cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                }
            } else {
                err = cudaFuncSetAttribute(gr_down_bf16_tc_wide_fuse_red_kernel<NG, false>,
                                           cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm_bytes);
                if (err == cudaSuccess) {
                    (void) cudaFuncSetAttribute(gr_down_bf16_tc_wide_fuse_red_kernel<NG, false>,
                                                cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                }
            }
            good = (err == cudaSuccess);
        }
        if (!good) (void) cudaGetLastError();
        if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&prev_mode);
        ok_dev[dev][idx] = good ? 1 : -1;
        return good;
    }
}

template <int NG>
static bool ensure_bf16tc_wide_down_smem(int dev, bool pdl) {
    constexpr size_t sm_bytes = sizeof(GrDownWideSmem<NG>);
    if constexpr (sm_bytes <= 48u * 1024u) {
        (void) dev; (void) pdl;
        return true;
    } else {
        static std::mutex mu;
        static int ok_dev[64][2] = {};   // 0=unknown, 1=ok, -1=fail
        if (dev < 0 || dev >= 64) return false;
        const int idx = pdl ? 1 : 0;
        std::lock_guard<std::mutex> lk(mu);
        if (ok_dev[dev][idx] != 0) return ok_dev[dev][idx] > 0;
        int optin = 0;
        if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess ||
            optin < (int) sm_bytes + 1024) {
            (void) cudaGetLastError();
            ok_dev[dev][idx] = -1;
            return false;
        }
        cudaError_t err = cudaSuccess;
        if (pdl) {
            err = cudaFuncSetAttribute(gr_down_bf16_tc_wide_pdl_kernel<NG>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm_bytes);
            if (err == cudaSuccess) {
                (void) cudaFuncSetAttribute(gr_down_bf16_tc_wide_pdl_kernel<NG>,
                                            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            }
        } else {
            err = cudaFuncSetAttribute(gr_down_bf16_tc_wide_kernel<NG>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm_bytes);
            if (err == cudaSuccess) {
                (void) cudaFuncSetAttribute(gr_down_bf16_tc_wide_kernel<NG>,
                                            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            }
        }
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            ok_dev[dev][idx] = -1;
            return false;
        }
        ok_dev[dev][idx] = 1;
        return true;
    }
}

template <int BLOCKS_PER_Q8>
__device__ __forceinline__ void gr_q8_tail_wide_n_4w(const GrMultiWide& m, int d0) {
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned* c = m.q8_cnt + d0 / 32;
        last = atomicAdd(c, 1u) == (unsigned) (BLOCKS_PER_Q8 - 1);
        if (last) atomicExch(c, 0u);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int c0 = (d0 / 32) * 32;
    for (int k = warp; k < m.T; k += 4) {
        const float xi = *reinterpret_cast<const volatile float*>(m.a[k].mixed + c0 + lane);
        float amax = fabsf(xi), sum = xi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float d = q8_1_finite(q81_div(amax, 127.0f));
        const int8_t q = q8_1_quant(xi, d, amax);
        GrQ81* y = reinterpret_cast<GrQ81*>(m.a[k].q8_mixed) + c0 / 32;
        y->qs[lane] = q;
        if (lane == 0) y->ds = q8_1_ds(d, sum);
    }
}

// 170-SM BF16TC wide up kernel (STRATA_HC_BF16TC_SM120=1/2, T=9..32, NG=2..4):
// Grid = 256 CTAs (UP8_COLS=8), Block = 128 threads (4 warps), 16.3-24.5 KiB static SMEM (4-6 CTAs/SM!),
// exact 2-way K-split order (0-ULP bit-exact to gr_up_bf16_tc_wide_kernel), single-barrier 4-CTA DSM cluster Q8_1.
template <int NG, bool USE_CLUSTER, bool PDL>
__global__ void __launch_bounds__(128) gr_up_bf16_tc_sm120_wide_kernel(GrMultiWide m_) {
#if STRATA_GR_Q8_TC_SM80
    if constexpr (N == 2048 && HC == 4 && LR == 256) {
        static_assert(!(N == 2048 && HC == 4 && LR == 256) || (UP8_COLS == 8 && UP8_BLOCKS == 256 && (UP8_BLOCKS % 4) == 0), "sm120 BF16TC wide up geometry");
        constexpr int MT = NG * 8;
        struct Ep {
            float p_kh[2][8][HC][UP8_COLS];    // 2,048 B
            float s_mix[MT][UP8_COLS];         // <= 1,024 B (all T <= 32 tokens for single cluster sync)
        };
        union alignas(16) UpSmem {
            alignas(16) uint32_t s_w[4][16][32];   // 8,192 B (XOR-swizzled)
            Ep ep;                                 // <= 3,072 B
        };
        static_assert(sizeof(Ep) <= sizeof(UpSmem::s_w), "sm120 wide up epilogue exceeds s_w");
        __shared__ alignas(16) uint16_t lo_bf[MT][LR];
        __shared__ float rsS[MT][HC];
        __shared__ UpSmem u;

        const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
        const int d0 = blockIdx.x * UP8_COLS;
        const int pair = warp & 1;
        const int kh = warp >> 1;
        const int c0 = pair * 2;
        const int c1 = c0 + 1;
        const int g = lane >> 2;
        const int tig = lane & 3;
        const int t0 = 2 * tig;
        const int t1 = t0 + 1;
        const int ld_r = lane >> 3;
        const int ld_v = lane & 7;
        constexpr int K_HALF = LR / 2;
        const int k_warp = kh * K_HALF;

        const uint16_t* __restrict__ w_up0 = m_.w_up;
        const uint16_t* __restrict__ w_c0 = w_up0 + (size_t) (c0 * N + d0) * LR + k_warp;
        const uint16_t* __restrict__ w_c1 = w_up0 + (size_t) (c1 * N + d0) * LR + k_warp;

        uint4 pref[4];
        pref[0] = ldg_v4(reinterpret_cast<const uint4*>(w_c0 + (size_t) (0 + ld_r) * LR) + ld_v);
        pref[1] = ldg_v4(reinterpret_cast<const uint4*>(w_c0 + (size_t) (4 + ld_r) * LR) + ld_v);
        pref[2] = ldg_v4(reinterpret_cast<const uint4*>(w_c1 + (size_t) (0 + ld_r) * LR) + ld_v);
        pref[3] = ldg_v4(reinterpret_cast<const uint4*>(w_c1 + (size_t) (4 + ld_r) * LR) + ld_v);

        if constexpr (PDL) pdl_wait();
        const GrMultiWide& m = m_;
        const int T = m.T;

        for (int i = t; i < T * HC; i += 128) {
            const int k = i / HC, sc = i - k * HC;
            rsS[k][sc] = m.a[k].rs[sc];
        }
        for (int i = t; i < T * LR; i += 128) {
            const int k = i >> 8, r = i & 255;
            lo_bf[k][r] = __bfloat16_as_ushort(__float2bfloat16_rn(m.a[k].lo[r]));
        }
        __syncthreads();

        float acc[NG][4];
#pragma unroll
        for (int ng = 0; ng < NG; ++ng) {
            acc[ng][0] = 0.0f; acc[ng][1] = 0.0f; acc[ng][2] = 0.0f; acc[ng][3] = 0.0f;
        }

#pragma unroll
        for (int stg = 0; stg < K_HALF; stg += 64) {
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const int sr = ri * 4 + ld_r;
                const int sv = ld_v ^ (sr & 7);
                *reinterpret_cast<uint4*>(&u.s_w[warp][sr][sv * 4]) = pref[ri];
            }
            __syncwarp();
            if (stg + 64 < K_HALF) {
                const uint16_t* __restrict__ wn0 = w_c0 + (stg + 64);
                const uint16_t* __restrict__ wn1 = w_c1 + (stg + 64);
                pref[0] = ldg_v4(reinterpret_cast<const uint4*>(wn0 + (size_t) (0 + ld_r) * LR) + ld_v);
                pref[1] = ldg_v4(reinterpret_cast<const uint4*>(wn0 + (size_t) (4 + ld_r) * LR) + ld_v);
                pref[2] = ldg_v4(reinterpret_cast<const uint4*>(wn1 + (size_t) (0 + ld_r) * LR) + ld_v);
                pref[3] = ldg_v4(reinterpret_cast<const uint4*>(wn1 + (size_t) (4 + ld_r) * LR) + ld_v);
            }
#pragma unroll
            for (int ko = 0; ko < 64; ko += 16) {
                const int u_vec = ko >> 3;
                const int v0 = (u_vec ^ g) * 4 + tig;
                const int v1 = ((u_vec + 1) ^ g) * 4 + tig;
                const int k = k_warp + stg + ko;
                const uint32_t a0 = u.s_w[warp][g][v0];
                const uint32_t a1 = u.s_w[warp][8 + g][v0];
                const uint32_t a2 = u.s_w[warp][g][v1];
                const uint32_t a3 = u.s_w[warp][8 + g][v1];
#pragma unroll
                for (int ng = 0; ng < NG; ++ng) {
                    const int tg = ng * 8 + g;
                    const uint32_t b0 = (tg < T) ? *reinterpret_cast<const uint32_t*>(&lo_bf[tg][k + 2 * tig]) : 0u;
                    const uint32_t b1 = (tg < T) ? *reinterpret_cast<const uint32_t*>(&lo_bf[tg][k + 8 + 2 * tig]) : 0u;
                    gr_mma_bf16_m16n8k16(acc[ng], a0, a1, a2, a3, b0, b1);
                }
            }
            if (stg + 64 < K_HALF) __syncwarp();
        }
        __syncthreads();   // all 4 warps finished reading u.s_w before writing u.ep

#pragma unroll
        for (int ng = 0; ng < NG; ++ng) {
            const int base_t = ng * 8;
            if (base_t >= T) break;
            const int nt_g = min(8, T - base_t);
            if (t0 < nt_g) { u.ep.p_kh[kh][t0][c0][g] = acc[ng][0]; u.ep.p_kh[kh][t0][c1][g] = acc[ng][2]; }
            if (t1 < nt_g) { u.ep.p_kh[kh][t1][c0][g] = acc[ng][1]; u.ep.p_kh[kh][t1][c1][g] = acc[ng][3]; }
            __syncthreads();
            for (int lk = warp; lk < nt_g; lk += 4) {
                const int tk = base_t + lk;
                const int sc = lane >> 3;
                const int dd = lane & 7;
                const int r_idx = sc * N + d0 + dd;
                const float dot = u.ep.p_kh[0][lk][sc][dd] + u.ep.p_kh[1][lk][sc][dd];
                const GrTokWide& a = m.a[tk];
                float rv = a.R[r_idx];
                if (a.apply) {
                    const float gw = 2.0f * sigmoidf_(a.inj_prev[sc] / (float) HC);
                    rv = fmaf(a.bo_prev[d0 + dd], gw, rv);
                    a.R_out[r_idx] = rv;
                }
                const float g0 = (rv * m.w_norm[r_idx] * rsS[tk][sc]) * sigmoidf_(dot);
                const float g1 = __shfl_down_sync(0xffffffffu, g0, 8);
                const float g2 = __shfl_down_sync(0xffffffffu, g0, 16);
                const float g3 = __shfl_down_sync(0xffffffffu, g0, 24);
                if (sc == 0) {
                    float sum = 0.0f;
                    sum += g0; sum += g1; sum += g2; sum += g3;
                    const float mv = sum / (float) HC;
                    a.mixed[d0 + dd] = mv;
                    if constexpr (USE_CLUSTER) u.ep.s_mix[tk][dd] = mv;
                }
            }
            if (ng + 1 < NG && base_t + 8 < T) __syncthreads();
        }

        if constexpr (PDL) pdl_trigger();
        if constexpr (USE_CLUSTER) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
            gr_cl_arrive();
            gr_cl_wait();
            const unsigned rank = gr_cl_rank();
            float xi[NG * 2];
            if (rank == 0u) {
                const unsigned sr = (unsigned) (lane >> 3);
                const int dd = lane & 7;
#pragma unroll
                for (int ti = 0; ti < NG * 2; ++ti) {
                    const int tk = ti * 4 + warp;
                    if (tk < T) {
                        const float* pm = (sr == 0u) ? &u.ep.s_mix[tk][0] : gr_cl_map(&u.ep.s_mix[tk][0], sr);
                        xi[ti] = pm[dd];
                    }
                }
            }
            gr_cl_arrive();
            gr_cl_wait();
            if (rank == 0u) {
#pragma unroll
                for (int ti = 0; ti < NG * 2; ++ti) {
                    const int tk = ti * 4 + warp;
                    if (tk < T) {
                        const float v = xi[ti];
                        float amax = fabsf(v), sum = v;
#pragma unroll
                        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
                        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                        const float d = q8_1_finite(q81_div(amax, 127.0f));
                        const int8_t q = q8_1_quant(v, d, amax);
                        GrQ81* y = reinterpret_cast<GrQ81*>(m.a[tk].q8_mixed) + (d0 / 32);
                        y->qs[lane] = q;
                        if (lane == 0) y->ds = q8_1_ds(d, sum);
                    }
                }
            }
#else
            __trap();
#endif
        } else {
            if (m.a[0].q8_mixed != nullptr) gr_q8_tail_wide_n_4w<4>(m, d0);
        }
    } else {
        (void) m_;
    }
#else
    (void) m_;
#endif
}

template <int NG, bool PDL>
static bool hc_bf16tc_sm120_wide_up_cluster_ok() {
    static std::atomic<int> ok[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    int cur = ok[dev].load(std::memory_order_acquire);
    if (cur == 0) {
        cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
        int major = 0, clusters = 0;
        cudaFuncAttributes fa{};
        cudaLaunchConfig_t probe{};
        cudaLaunchAttribute pat[1];
        pat[0].id = cudaLaunchAttributeClusterDimension;
        pat[0].val.clusterDim.x = 4;
        pat[0].val.clusterDim.y = 1;
        pat[0].val.clusterDim.z = 1;
        probe.gridDim = dim3(UP8_BLOCKS, 1, 1);
        probe.blockDim = dim3(128, 1, 1);
        probe.dynamicSmemBytes = 0;
        probe.attrs = pat;
        probe.numAttrs = 1;
        const bool good = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          strata::cc_major_of(major) >= 9 &&
                          cudaFuncGetAttributes(&fa, gr_up_bf16_tc_sm120_wide_kernel<NG, true, PDL>) == cudaSuccess &&
                          fa.ptxVersion >= 90 && fa.binaryVersion >= 90 &&
                          cudaOccupancyMaxActiveClusters(&clusters, gr_up_bf16_tc_sm120_wide_kernel<NG, true, PDL>,
                                                         &probe) == cudaSuccess &&
                          clusters >= 1;
        if (!good) (void) cudaGetLastError();
        if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&prev_mode);
        cur = good ? 1 : -1;
        ok[dev].store(cur, std::memory_order_release);
    }
    return cur > 0;
}

template <int NG, bool PDL>
static void launch_bf16tc_sm120_wide_up(const GrMultiWide& mw, cudaStream_t st, bool use_cluster) {
    if (use_cluster && mw.a[0].q8_mixed != nullptr && (UP8_BLOCKS % 4 == 0) &&
        hc_bf16tc_sm120_wide_up_cluster_ok<NG, PDL>()) {
        cudaLaunchConfig_t cfg{};
        cudaLaunchAttribute at[2];
        int n_attr = 0;
        at[n_attr].id = cudaLaunchAttributeClusterDimension;
        at[n_attr].val.clusterDim.x = 4;
        at[n_attr].val.clusterDim.y = 1;
        at[n_attr].val.clusterDim.z = 1;
        ++n_attr;
        if constexpr (PDL) {
            if (pdl_scope() && pdl_launch_ok((const void*) gr_up_bf16_tc_sm120_wide_kernel<NG, true, PDL>, st)) {
                at[n_attr].id = cudaLaunchAttributeProgrammaticStreamSerialization;
                at[n_attr].val.programmaticStreamSerializationAllowed = 1;
                ++n_attr;
            }
        }
        cfg.gridDim = dim3(UP8_BLOCKS, 1, 1);
        cfg.blockDim = dim3(128, 1, 1);
        cfg.dynamicSmemBytes = 0;
        cfg.stream = st;
        cfg.attrs = at;
        cfg.numAttrs = n_attr;
        if (cudaLaunchKernelEx(&cfg, gr_up_bf16_tc_sm120_wide_kernel<NG, true, PDL>, mw) == cudaSuccess) {
            return;
        }
        (void) cudaGetLastError();
    }
    if constexpr (PDL) {
        launch_pdl(gr_up_bf16_tc_sm120_wide_kernel<NG, false, true>, dim3(UP8_BLOCKS), dim3(128), 0, st, mw);
    } else {
        gr_up_bf16_tc_sm120_wide_kernel<NG, false, false><<<UP8_BLOCKS, 128, 0, st>>>(mw);
    }
}

template <int NG>
static bool launch_bf16tc_wide_ng(const GrMultiWide& mw, float* part, float* ssg, cudaStream_t st,
                                  unsigned long long* stamp_buf, int stamp_i0, bool pdl) {
    constexpr size_t dyn_sm = (sizeof(GrDownWideSmem<NG>) > 48u * 1024u) ? sizeof(GrDownWideSmem<NG>) : 0u;
    const int sm120_mode = hc_bf16tc_sm120_mode();
    if (sm120_mode > 0) {
        if (unsigned* done_cnt = hc_bf16tc_fuse_done_ptr(st)) {
            const bool use_cl = (sm120_mode == 1);
            const bool sm120_pdl = pdl || pdl_scope();
            bool smem_ok = true;
            if constexpr (dyn_sm > 0u) {
                int dev = 0;
                if (cudaGetDevice(&dev) != cudaSuccess || !ensure_bf16tc_wide_fuse_red_smem<NG>(dev, sm120_pdl)) {
                    (void) cudaGetLastError();
                    smem_ok = false;
                }
            }
            if (smem_ok) {
                record_hc_bf16tc_sm120_dispatch(sm120_mode);
                if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
                if (sm120_pdl) {
                    launch_pdl(gr_down_bf16_tc_wide_fuse_red_kernel<NG, true>, dim3(BF_RG64 + 1, BF_NKC),
                               dim3(THREADS), dyn_sm, st, mw, part, ssg, done_cnt);
                } else {
                    gr_down_bf16_tc_wide_fuse_red_kernel<NG, false><<<dim3(BF_RG64 + 1, BF_NKC), THREADS, dyn_sm, st>>>(
                        mw, part, ssg, done_cnt);
                }
                if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
                if (sm120_pdl) {
                    launch_bf16tc_sm120_wide_up<NG, true>(mw, st, use_cl);
                } else {
                    launch_bf16tc_sm120_wide_up<NG, false>(mw, st, use_cl);
                }
                return cudaGetLastError() == cudaSuccess;
            }
        }
    }
    if (hc_bf16tc_fuse_red_on()) {
        if (unsigned* done_cnt = hc_bf16tc_fuse_done_ptr(st)) {
            bool smem_ok = true;
            if constexpr (dyn_sm > 0u) {
                int dev = 0;
                if (cudaGetDevice(&dev) != cudaSuccess || !ensure_bf16tc_wide_fuse_red_smem<NG>(dev, pdl)) {
                    (void) cudaGetLastError();
                    smem_ok = false;
                }
            }
            if (smem_ok) {
                if (pdl) {
                    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
                    launch_pdl(gr_down_bf16_tc_wide_fuse_red_kernel<NG, true>, dim3(BF_RG64 + 1, BF_NKC), dim3(THREADS),
                               dyn_sm, st, mw, part, ssg, done_cnt);
                    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
                    launch_pdl(gr_up_bf16_tc_wide_pdl_kernel<NG>, dim3(UPM_BLOCKS), dim3(THREADS), 0, st, mw);
                } else {
                    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
                    gr_down_bf16_tc_wide_fuse_red_kernel<NG, false><<<dim3(BF_RG64 + 1, BF_NKC), THREADS, dyn_sm, st>>>(
                        mw, part, ssg, done_cnt);
                    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
                    gr_up_bf16_tc_wide_kernel<NG><<<UPM_BLOCKS, THREADS, 0, st>>>(mw);
                }
                return cudaGetLastError() == cudaSuccess;
            }
        }
    }
    if constexpr (dyn_sm > 0u) {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || !ensure_bf16tc_wide_down_smem<NG>(dev, pdl)) {
            (void) cudaGetLastError();
            return false;
        }
    }
    if (pdl) {
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
        launch_pdl(gr_down_bf16_tc_wide_pdl_kernel<NG>, dim3(BF_RG64 + 1, BF_NKC), dim3(THREADS), dyn_sm, st, mw, part, ssg);
        launch_pdl(gr_part_reduce_bf16_wide_pdl_kernel, dim3(mw.T), dim3(THREADS), 0, st, mw, part, ssg);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
        launch_pdl(gr_up_bf16_tc_wide_pdl_kernel<NG>, dim3(UPM_BLOCKS), dim3(THREADS), 0, st, mw);
    } else {
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
        gr_down_bf16_tc_wide_kernel<NG><<<dim3(BF_RG64 + 1, BF_NKC), THREADS, dyn_sm, st>>>(mw, part, ssg);
        gr_part_reduce_bf16_wide_kernel<<<mw.T, THREADS, 0, st>>>(mw, part, ssg);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
        gr_up_bf16_tc_wide_kernel<NG><<<UPM_BLOCKS, THREADS, 0, st>>>(mw);
    }
    return cudaGetLastError() == cudaSuccess;
}

static bool bf16tc_wide_args_ok(const FusedGrArgs* a, int n_tok, const float* xn_scratch) {
    if (n_tok <= kFusedGrMaxT || a == nullptr || xn_scratch == nullptr) return false;
    if (a[0].q8_down != nullptr || a[0].q8_up != nullptr ||
        a[0].s_down != nullptr || a[0].s_up != nullptr ||
        a[0].w_norm == nullptr || a[0].w_down == nullptr || a[0].w_up == nullptr) return false;
    if (a[0].q8_mixed != nullptr && a[0].q8_cnt == nullptr) return false;
    for (int k = 0; k < n_tok; ++k) {
        const FusedGrArgs& x = a[k];
        if (x.R == nullptr || x.lo == nullptr || x.rs == nullptr || x.mixed == nullptr ||
            (x.w_inject != nullptr && x.inject_out == nullptr) ||
            (x.apply && (x.bo_prev == nullptr || x.inj_prev == nullptr || x.R_out == nullptr))) {
            return false;
        }
        if (k > 0 && (x.w_norm != a[0].w_norm || x.w_down != a[0].w_down || x.w_up != a[0].w_up ||
            x.w_inject != a[0].w_inject || x.eps != a[0].eps ||
            (x.q8_cnt != nullptr && x.q8_cnt != a[0].q8_cnt) ||
            (x.q8_mixed != nullptr) != (a[0].q8_mixed != nullptr))) {
            return false;
        }
    }
    return true;
}

static bool launch_bf16tc_wide(const FusedGrArgs* a, int n_tok, float* xn_scratch, cudaStream_t st,
                               unsigned long long* stamp_buf, int stamp_i0) {
    const int max_t = (STRATA_VERIFY_MAX_T >= 32 && (hc_bf16tc_ng4_on() || hc_bf16tc_sm120_on())) ? 32 : 24;
    if (n_tok > max_t || !bf16tc_wide_args_ok(a, n_tok, xn_scratch)) return false;
    GrMultiWide mw{};
    mw.w_norm = a[0].w_norm;
    mw.w_down = a[0].w_down;
    mw.w_up = a[0].w_up;
    mw.w_inject = a[0].w_inject;
    mw.q8_cnt = a[0].q8_cnt;
    mw.eps = a[0].eps;
    mw.T = n_tok;
    for (int k = 0; k < n_tok; ++k) {
        mw.a[k] = {a[k].R, a[k].R_out, a[k].bo_prev, a[k].inj_prev, a[k].lo, a[k].rs,
                   a[k].inject_out, a[k].mixed, a[k].q8_mixed, a[k].apply ? 1 : 0};
    }
    float* part = xn_scratch;
    float* ssg = xn_scratch + (size_t) n_tok * BF_NKC * PR;
    strata::dispatch::kernel(strata::dispatch::kHc, 40, 0, N, LR, n_tok);
    const bool pdl = hc_bf16tc_pdl_on();
    if (n_tok <= 16) return launch_bf16tc_wide_ng<2>(mw, part, ssg, st, stamp_buf, stamp_i0, pdl);
    if (n_tok <= 24) return launch_bf16tc_wide_ng<3>(mw, part, ssg, st, stamp_buf, stamp_i0, pdl);
#if STRATA_VERIFY_MAX_T >= 32
    return launch_bf16tc_wide_ng<4>(mw, part, ssg, st, stamp_buf, stamp_i0, pdl);
#else
    return false;
#endif
}
#endif

template <bool Pdl>
__global__ void gr_stamp_accum_down_kernel(unsigned long long* buf, int i0, unsigned long long* tmp) {
#if !defined(__HIPCC__)
    if constexpr (Pdl) {
        pdl_trigger();
        pdl_wait();
    }
#endif
    const unsigned long long t0 = tmp[0];
    const unsigned long long t1 = tmp[1];
    if (t0 != 0ull && t1 >= t0) {
        buf[i0 + 1] += (t1 - t0);
    }
    tmp[0] = 0ull;
    tmp[1] = 0ull;
}

static unsigned long long* gr_stamp_tmp_ptr(cudaStream_t st) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return nullptr;
    }
    static std::mutex mu;
    static unsigned long long* ptrs[64] = {};
    std::lock_guard<std::mutex> lk(mu);
    if (ptrs[dev] != nullptr) return ptrs[dev];
    if (st != nullptr) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) {
            (void) cudaGetLastError();
            return nullptr;
        }
    }
    unsigned long long* p = nullptr;
    if (cudaMalloc((void**) &p, 2 * sizeof(unsigned long long)) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    (void) cudaMemsetAsync(p, 0, 2 * sizeof(unsigned long long), st);
    ptrs[dev] = p;
    return p;
}

static void gr_stamp_accum_down(unsigned long long* stamp_buf, int stamp_i0, unsigned long long* d_tmp,
                                cudaStream_t st) {
    if (stamp_buf == nullptr || d_tmp == nullptr) return;
#if !defined(__HIPCC__)
    if (pdl_scope()) {
        launch_pdl(gr_stamp_accum_down_kernel<true>, dim3(1), dim3(1), 0, st, stamp_buf, stamp_i0, d_tmp);
        return;
    }
#endif
    gr_stamp_accum_down_kernel<false><<<1, 1, 0, st>>>(stamp_buf, stamp_i0, d_tmp);
}

// One read of at most kFusedGrMaxT tokens: the kernels below are built for that many (the instantiations, the shared
// memory, the by-value launch argument), whatever the window is.
static bool fused_gr_read_multi_slice(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream,
                                      unsigned long long* stamp_buf, int stamp_i0) {
    if (n_tok < 1 || n_tok > kFusedGrMaxT || xn_scratch == nullptr) {
        std::fprintf(stderr, "fused_gr_read_multi: invalid arguments\n");
        std::exit(1);
    }
    GrMulti m;
    for (int t = 0; t < n_tok; ++t) {
        m.a[t] = a[t];
        const FusedGrArgs& x = a[t];
        if (!x.R || !x.w_norm || !((x.w_down && x.w_up) || (x.q8_down && x.q8_up)) || !x.lo || !x.rs || !x.mixed || ((x.w_inject || x.q8_inject) && !x.inject_out) ||
            (x.apply && (!x.bo_prev || !x.inj_prev || !x.R_out)) || x.w_down != a[0].w_down || x.w_up != a[0].w_up ||
            x.w_inject != a[0].w_inject || x.w_norm != a[0].w_norm || x.q8_down != a[0].q8_down ||
            x.q8_up != a[0].q8_up || x.q8_inject != a[0].q8_inject) {
            std::fprintf(stderr, "fused_gr_read_multi: invalid arguments for token %d\n", t);
            std::exit(1);
        }
    }
    // S26 STRATA_QFUSE: every token needs its q8_1 destination; gr_up_q32_kernel / gr_up_q8_q32_kernel own whole 32-col
    // groups and need no atomic counter buffer (q8_cnt is only used when STRATA_QFUSE_HC_LOCAL=0 or STRATA_HC_REQ8)
#if !STRATA_GR_FAST_BUILD
    const bool q32_no_cnt = qfuse_hc_local() && a[0].s_down == nullptr &&
                            (!rdna_gr_enabled() || (a[0].q8_down != nullptr && a[0].q8_up != nullptr && rdna_gr_q8_no_cnt()));
#else
    const bool q32_no_cnt = false;
#endif
    bool q8 = a[0].q8_cnt != nullptr || q32_no_cnt;
    for (int t = 0; t < n_tok; ++t) q8 = q8 && a[t].q8_mixed != nullptr;
    if (!q8)
        for (int t = 0; t < n_tok; ++t) m.a[t].q8_mixed = nullptr;
    m.xn = xn_scratch;
    m.T = n_tok;
    cudaStream_t st = (cudaStream_t) stream;
    const bool rdna_q8_nocnt = a[0].q8_down != nullptr && a[0].q8_up != nullptr && rdna_gr_q8_no_cnt();
    if (rdna_gr_enabled() && (!(q8 && a[0].q8_cnt == nullptr) || rdna_q8_nocnt)) {
        rdna_gr_read_multi(m.a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0);
        const cudaError_t er = cudaGetLastError();
        if (er != cudaSuccess) {
            std::fprintf(stderr, "fused_gr_read_multi rdna: %s\n", cudaGetErrorString(er));
            std::exit(1);
        }
        return q8;
    }
    if (a[0].q8_down != nullptr && a[0].q8_up != nullptr) {   // inject: Q8_0 copy, or the BF16 rows
        launch_q8(m, xn_scratch, st, stamp_buf, stamp_i0);   // S23 experiment: STRATA_HC_Q8=1
        const cudaError_t eq = cudaGetLastError();
        if (eq != cudaSuccess) {
            std::fprintf(stderr, "fused_gr_read_multi q8: %s\n", cudaGetErrorString(eq));
            std::exit(1);
        }
        return q8;
    }
    if (a[0].s_down == nullptr && a[0].s_up == nullptr && hc_bf16tc_native_on()) {
        if (q8 && a[0].q8_cnt == nullptr) {
            q8 = false;
            for (int t = 0; t < n_tok; ++t) m.a[t].q8_mixed = nullptr;
        }
        launch_bf16tc_native(m, xn_scratch, st, stamp_buf, stamp_i0);
        const cudaError_t eb = cudaGetLastError();
        if (eb != cudaSuccess) {
            std::fprintf(stderr, "fused_gr_read_multi bf16tc: %s\n", cudaGetErrorString(eb));
            std::exit(1);
        }
        return q8;
    }
    // the two-kernel read above (another summation order): STRATA_GR_V3=0 / 1, unset = gr_v3_default_on (a 12.0 card with > 13 GiB)
    static const int v3_env = [] { const char* v = std::getenv("STRATA_GR_V3"); return v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : -1; }();
    static int split3[64] = {};   // per device: 0 = not decided yet, 1 / 2 = column halves S, -1 = does not fit
    int dev3 = 0;
    cudaGetDevice(&dev3);
    const bool v3 = v3_env >= 0 ? v3_env == 1 : gr_v3_default_on(dev3);
    if (v3) {
        if (dev3 >= 0 && dev3 < 64 && split3[dev3] == 0) {
            int optin = 0;
            cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev3);
            const int limit = optin > 0 ? optin : 48 * 1024;
            const int need1 = (int) (kFusedGrMaxT * N * sizeof(float)), need6 = (int) (6 * N * sizeof(float)),
                      need5 = (int) (5 * N * sizeof(float)), need2 = need1 / 2;
            int split = -1;
            if (need1 <= limit &&
                cudaFuncSetAttribute(gr_down_v3_kernel<1, kFusedGrMaxT, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, need1) == cudaSuccess &&
                cudaFuncSetAttribute(gr_down_v3_kernel<1, 6, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, need6) == cudaSuccess &&
                cudaFuncSetAttribute(gr_down_v3_kernel<1, 5, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, need5) == cudaSuccess) {
                if (kFusedGrMaxT >= 8) {   // the exact 7- and 8-token instantiations (STRATA_GR_R2: rows per warp 1 / 2 / 4)
                    const int need7 = (int) (7 * N * sizeof(float)), need8 = (int) (8 * N * sizeof(float));
                    cudaFuncSetAttribute(gr_down_v3_kernel<1, 5, true, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, need5);
                    cudaFuncSetAttribute(gr_down_v3_kernel<1, 6, true, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, need6);
                    cudaFuncSetAttribute(gr_down_v3_kernel<1, 7, true, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, need7);
                    cudaFuncSetAttribute(gr_down_v3_kernel<1, 7, true, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, need7);
                    cudaFuncSetAttribute(gr_down_v3_kernel<1, 7, true, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, need7);
                    cudaFuncSetAttribute(gr_down_v3_kernel<1, 8, true, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, need8);
                    cudaFuncSetAttribute(gr_down_v3_kernel<1, 8, true, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, need8);
                    cudaFuncSetAttribute(gr_down_v3_kernel<1, 8, true, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, need8);
                }
                cudaFuncSetAttribute(gr_down_v3_kernel<1, 1, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(gr_down_v3_kernel<1, 2, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(gr_down_v3_kernel<1, 3, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(gr_down_v3_kernel<1, 4, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(gr_down_v3_kernel<1, 5, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(gr_down_v3_kernel<1, 6, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(gr_down_v3_kernel<1, 4, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(gr_down_v3_kernel<1, kFusedGrMaxT, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                split = 1;
            } else if (need2 <= limit)
                // #375 (kenh0u): the S = 2 split (a 64 KB opt-in card: Turing) disagrees with itself in gr_parity
                // (graph replay vs direct call) - such a card keeps the default read until that split is fixed
                std::fprintf(stderr, "strata: STRATA_GR_V3=1 needs the two-half split on this card, which fails its "
                                     "checks (#375): the default read is used\n");
            cudaGetLastError();   // drop any error the attempts left behind
            split3[dev3] = split;
        }
    }
    const int split = v3 && dev3 >= 0 && dev3 < 64 && a[0].s_down == nullptr && a[0].s_up == nullptr ? split3[dev3] : -1;
    if (split > 0) {   // 2 kernels; scratch = partials + sums of squares
        float* part = xn_scratch;
        float* ssg = xn_scratch + (size_t) n_tok * HC * 2 * PR;   // room for S = 2
        strata::dispatch::kernel(strata::dispatch::kHc, 20 + split, 0, N, LR, n_tok);   // BW-MEASURE: the stream-split (v3) bf16 read; it declines Q8 weights (s_down set)
        const size_t sm = (size_t) n_tok * (N / split) * sizeof(float);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, stream);
        const int pfm = g_v3_pf_force >= 0 ? g_v3_pf_force : v3_pf_mask();
        if (split == 2) gr_down_v3_kernel<2><<<dim3(LR / WARPS + 1, HC * 2), THREADS, sm, st>>>(m, part, ssg);
        else if ((pfm & 128) != 0 && n_tok >= 5 && gr_down_rb_dispatch_k<2>(n_tok, m, part, ssg, st)) {}
        else if ((pfm & 256) != 0 && gr_down_rb_dispatch_k<4>(n_tok, m, part, ssg, st)) {}
        else if (((pfm >> 4) & 3) == 1 && gr_down_r2_dispatch_k<2>(n_tok, m, part, ssg, st)) {}
        else if (((pfm >> 4) & 3) == 2 && gr_down_r2_dispatch_k<4>(n_tok, m, part, ssg, st)) {}
        else if ((pfm & 3) != 0 && gr_down_pf_dispatch(pfm & 3, n_tok, m, part, ssg, st)) {}
        else if (n_tok == 1) gr_down_v3_kernel<1, 1, true><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 2) gr_down_v3_kernel<1, 2, true><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 3) gr_down_v3_kernel<1, 3, true><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 4) gr_down_v3_kernel<1, 4, true><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 5 && gr_r2() == 2) gr_down_v3_kernel<1, 5, true, 2><<<dim3(LR / (WARPS * 2) + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 5) gr_down_v3_kernel<1, 5, true><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 6 && gr_r2() == 2) gr_down_v3_kernel<1, 6, true, 2><<<dim3(LR / (WARPS * 2) + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 6) gr_down_v3_kernel<1, 6, true><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 7 && kFusedGrMaxT >= 7 && gr_r2() == 2) gr_down_v3_kernel<1, 7, true, 2><<<dim3(LR / (WARPS * 2) + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 7 && kFusedGrMaxT >= 7 && gr_r2() == 4) gr_down_v3_kernel<1, 7, true, 4><<<dim3(LR / (WARPS * 4) + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 7 && kFusedGrMaxT >= 7 && gr_r2() == 1) gr_down_v3_kernel<1, 7, true, 1><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 8 && kFusedGrMaxT >= 8 && gr_r2() == 2) gr_down_v3_kernel<1, 8, true, 2><<<dim3(LR / (WARPS * 2) + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 8 && kFusedGrMaxT >= 8 && gr_r2() == 4) gr_down_v3_kernel<1, 8, true, 4><<<dim3(LR / (WARPS * 4) + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 8 && kFusedGrMaxT >= 8 && gr_r2() == 1) gr_down_v3_kernel<1, 8, true, 1><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else gr_down_v3_kernel<1, kFusedGrMaxT, false><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);
        if (split == 2) gr_up_v3_kernel<2><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        else if (((pfm >> 2) & 3) != 0 && gr_up_pf_dispatch((pfm >> 2) & 3, n_tok, m, part, ssg, st)) {}
        else if (n_tok == 1) gr_up_v3_kernel<1, 1, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        else if (n_tok == 2) gr_up_v3_kernel<1, 2, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        else if (n_tok == 3) gr_up_v3_kernel<1, 3, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        else if (n_tok == 4) gr_up_v3_kernel<1, 4, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        else if (n_tok == 5) gr_up_v3_kernel<1, 5, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        else if (n_tok == 6) gr_up_v3_kernel<1, 6, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        else if (n_tok == 7 && kFusedGrMaxT >= 7 && gr_r2() > 0) gr_up_v3_kernel<1, 7, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        else if (n_tok == 8 && kFusedGrMaxT >= 8 && gr_r2() > 0) gr_up_v3_kernel<1, 8, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        else gr_up_v3_kernel<1, kFusedGrMaxT, false><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        const cudaError_t e3 = cudaGetLastError();
        if (e3 != cudaSuccess) {
            std::fprintf(stderr, "fused_gr_read_multi v3: %s\n", cudaGetErrorString(e3));
            std::exit(1);
        }
        return false;   // the v3 read: no q8_1 (the caller quantizes)
    }
#if defined(STRATA_HIP_GFX906)
    // gfx906, opt-in STRATA_GR_SPLIT=1: the latency-hidden norm/up (STRATA_GR_FAST) with the K-split down (~3% faster
    // per verify window).  Its fixed-order finish sums the K slices in another order than the single-token
    // fused_gr_read, so the multi-token read is then no longer bitwise equal to T single-token calls (gr_parity's
    // contract); off by default for that reason.
    static const bool split_on = std::getenv("STRATA_GR_SPLIT") && std::string(std::getenv("STRATA_GR_SPLIT")) == "1";
    if (split_on && a[0].s_down == nullptr) {   // its K-split down reads bf16 rows (not STRATA_HC_REQ8)
        const bool fast = gr_fast();
        if (fast) gr_norm_fast_kernel<<<n_tok, THREADS, 0, st>>>(m);
        else gr_norm_multi_kernel<<<n_tok, THREADS, 0, st>>>(m);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, stream);
        gr_down_split_kernel<<<dim3(DOWN_BLOCKS + 1, GS_S), GS_WAVES * 64, (size_t) n_tok * GS_SL * sizeof(float), st>>>(
            m);
        gr_down_finish_kernel<<<(unsigned) ((n_tok * GS_ROWS + 255) / 256), 256, 0, st>>>(m);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);
        if (fast) gr_up_fast_kernel<<<UPM_BLOCKS, THREADS, 0, st>>>(m);
        else gr_up_multi_kernel<<<UPM_BLOCKS, THREADS, 0, st>>>(m);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            std::fprintf(stderr, "fused_gr_read_multi: %s\n", cudaGetErrorString(e));
            std::exit(1);
        }
        return false;   // the gfx906 STRATA_GR_SPLIT read: no q8_1 (the caller quantizes), like the v3 path above
    }
#endif
    // the default read (STRATA_GR_V3 unset): v1, or the bitwise-equal v2 / v3 this card's check accepted
    launch_multi(m, fused_gr_variant(), st, stamp_buf, stamp_i0);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fused_gr_read_multi: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return q8;
}

// The multi read for a window of up to kFusedGrWideT tokens.  Up to kFusedGrMaxT tokens it is the read above untouched
// (the same kernels, the same bits).  A wider window (9..16 rows: the batch groups of a four-card split) is read in
// slices of at most kFusedGrMaxT tokens, in order on the stream.  Every token's outputs are strictly its own (no value
// crosses tokens), so the slices are bitwise the one wide read; the cost is the hyper-connection weights read once per
// slice.  The STRATA_QFUSE counters belong to token 0: each slice's first token carries them (the kernels zero them
// again for the next launch); the profile stamps are the first slice's.
void fused_gr_v3_pf(int mask) { g_v3_pf_force = mask; }
// The bench only: registers, spills, shared memory and resident blocks a multiprocessor of the v3 kernels (T = 4) on the current card, one line each.
void fused_gr_v3_print_resources() {
#if defined(__HIPCC__)
    std::printf("gr_v3 resources: not printed on HIP\n");
    return;
#else
    auto one = [](const char* name, const void* f, size_t dyn) {
        cudaFuncAttributes a;
        int blocks = 0;
        if (cudaFuncGetAttributes(&a, f) == cudaSuccess &&
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, f, THREADS, dyn) == cudaSuccess)
            std::printf("gr_v3 %-22s regs %3d  local %4zu B  static smem %5zu B  dyn smem %6zu B  blocks/SM %d\n", name, a.numRegs, a.localSizeBytes,
                        a.sharedSizeBytes, dyn, blocks);
        else {
            cudaGetLastError();
            std::printf("gr_v3 %-22s (no attributes)\n", name);
        }
    };
    const size_t sm4 = (size_t) 4 * N * sizeof(float);
    one("down T4 plain", (const void*) gr_down_v3_kernel<1, 4, true, 1, 0>, sm4);
    one("down T4 pf1 (batched)", (const void*) gr_down_v3_kernel<1, 4, true, 1, 1>, sm4);
    one("down T4 pf2 (weights)", (const void*) gr_down_v3_kernel<1, 4, true, 1, 2>, sm4);
    one("down T4 pf3", (const void*) gr_down_v3_kernel<1, 4, true, 1, 3>, sm4);
    one("up T4 plain", (const void*) gr_up_v3_kernel<1, 4, true, 0>, 0);
    one("up T4 pf1 (batched)", (const void*) gr_up_v3_kernel<1, 4, true, 1>, 0);
    one("up T4 pf2 (weights)", (const void*) gr_up_v3_kernel<1, 4, true, 2>, 0);
    one("up T4 pf3", (const void*) gr_up_v3_kernel<1, 4, true, 3>, 0);
#endif
}

// ================================ Single-Pass Wide Q8 Hyper-Connection (T = 9..32) ================================
// Avoids 2x-4x repeated reads of w_down & w_up at T=16..32 by running 1 norm+quant pass, 1 dense_i8_tc_mmvq(Q8_0)
// pass for w_down, 1 dense_i8_tc_mmvq(Q8_0) pass for w_up, and 1 fused mix+Q8_1 pass! (STRATA_HC_WIDE=0 disables.)
namespace {
struct WideGrQ81Block {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(WideGrQ81Block) == 36, "Q8_1 block size");

constexpr int kWideDownKS = 8;

struct WideGrScratch {
    uint8_t* xn_q8 = nullptr;   // kFusedGrWideT * (D / 32) * 36
    uint8_t* lo_q8 = nullptr;   // kFusedGrWideT * (LR / 32) * 36
    float* u_buf = nullptr;     // kFusedGrWideT * D
    float* down_part = nullptr; // kWideDownKS * kFusedGrWideT * LR
    uint32_t* bar = nullptr;    // 64 uint32s (4 cache-line-isolated monotonic barrier counters for fused_gr_coop_r97_kernel)
    uint32_t* bar_exact = nullptr; // 64 uint32s (separate barrier bank for fused_gr_coop_exact_r97_kernel — #10247)
    bool attempted = false;
};
WideGrScratch g_wide_gr_scr[64];

static void wide_gr_ensure_scratch(int dev) {
    if (dev < 0 || dev >= 64) return;
    WideGrScratch& s = g_wide_gr_scr[dev];
    if (s.xn_q8 != nullptr || s.attempted) return;
    s.attempted = true;
    const size_t b_xn = (size_t) kFusedGrWideT * (size_t) (D / 32) * 36u;
    const size_t b_lo = (size_t) kFusedGrWideT * (size_t) (LR / 32) * 36u;
    const size_t b_u  = (size_t) (STRATA_VERIFY_MAX_T > kFusedGrWideT ? STRATA_VERIFY_MAX_T : kFusedGrWideT) * (size_t) D * sizeof(float);
    const size_t b_dp = std::max<size_t>((size_t) kWideDownKS * (size_t) kFusedGrWideT, (size_t) 32u * 16u) * (size_t) (LR + HC) * sizeof(float);
    if (cudaMalloc(&s.xn_q8, b_xn) != cudaSuccess ||
        cudaMalloc(&s.lo_q8, b_lo) != cudaSuccess ||
        cudaMalloc(&s.u_buf, b_u) != cudaSuccess ||
        cudaMalloc(&s.down_part, b_dp) != cudaSuccess ||
        cudaMalloc(&s.bar, 64u * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&s.bar_exact, 64u * sizeof(uint32_t)) != cudaSuccess) {
        if (s.xn_q8) cudaFree(s.xn_q8);
        if (s.lo_q8) cudaFree(s.lo_q8);
        if (s.u_buf) cudaFree(s.u_buf);
        if (s.down_part) cudaFree(s.down_part);
        if (s.bar) cudaFree(s.bar);
        if (s.bar_exact) cudaFree(s.bar_exact);
        s.xn_q8 = nullptr; s.lo_q8 = nullptr; s.u_buf = nullptr; s.down_part = nullptr; s.bar = nullptr; s.bar_exact = nullptr;
        (void) cudaGetLastError();
    } else {
        (void) cudaMemset(s.bar, 0, 64u * sizeof(uint32_t));
        (void) cudaMemset(s.bar_exact, 0, 64u * sizeof(uint32_t));
        (void) cudaStreamSynchronize(nullptr);
    }
}

// K-split Coalesced uint4 SMEM INT8 Tensor Core GEMM for HC w_down [LR=256, D=8192] (Q8_0) x xn_q8 [T, D] (Q8_1):
// Launches (LR/16) * 8 = 128 CTAs (256 threads) — reads q8_down ONCE coalesced via uint4 for ALL T <= 64 tokens!
template <int KW, int TW, int NTILES>
__global__ void __launch_bounds__(256) gr_wide_down_q8_ksplit_kernel(
    const uint8_t* __restrict__ q8_down, const WideGrQ81Block* __restrict__ xn_q8,
    float* __restrict__ down_part, int n_tok) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(KW * TW == 8, "8 warps per CTA");
    constexpr int B_PER_W = 8 / KW;
    constexpr int BN_W = NTILES * 8;
    constexpr int BN = TW * BN_W;
    constexpr int NB_D = D / 32;  // 256
    constexpr size_t RBYTES = (size_t) NB_D * 34u;  // 8704 (% 256 == 0!)

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int kw = (TW == 2) ? (warp >> 1) : warp;
    const int tw = (TW == 2) ? (warp & 1) : 0;

    const int r_base = (int) blockIdx.x * 16;
    const int ks = (int) blockIdx.y;
    constexpr int B_PER_KS = NB_D / kWideDownKS;  // 32 (4 chunks of 8 blocks!)
    const int b0 = ks * B_PER_KS;
    const int b1 = b0 + B_PER_KS;

    __shared__ alignas(16) uint8_t s_w[16 * 272];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[BN * 256];
            float dx[BN * 8];
        } x;
        float red[KW * BN * 16];
    } u;

    const int tok_base = tw * BN_W;
    const int8_t* my_xq = u.x.xq + tok_base * 256;
    const float* my_dx = u.x.dx + tok_base * 8;
    const int b_start = kw * B_PER_W;

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int w_row = tid >> 4;
    const int w_vec = tid & 15;
    const bool w_ok = (r_base + w_row) < LR;
    const bool w16_ok = (tid < 16) && ((r_base + tid) < LR);

    for (int bk = b0; bk < b1; bk += 8) {
        if (w_ok) {
            const uint8_t* src = q8_down + (size_t) (r_base + w_row) * RBYTES + (size_t) bk * 34u;
            reinterpret_cast<uint4*>(s_w + w_row * 272)[w_vec] = __ldg(reinterpret_cast<const uint4*>(src) + w_vec);
        }
        if (w16_ok) {
            const uint8_t* src = q8_down + (size_t) (r_base + tid) * RBYTES + (size_t) bk * 34u;
            reinterpret_cast<uint4*>(s_w + tid * 272)[16] = __ldg(reinterpret_cast<const uint4*>(src) + 16);
        }
        for (int idx = tid; idx < BN * 8; idx += 256) {
            const int tk = idx >> 3;
            const int b = idx & 7;
            if (tk < n_tok) {
                const WideGrQ81Block& xb = xn_q8[(size_t) tk * NB_D + (size_t) (bk + b)];
                u.x.dx[idx] = __low2float(xb.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                uint4* d4 = reinterpret_cast<uint4*>(u.x.xq + idx * 32);
                d4[0] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                d4[1] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
            } else {
                u.x.dx[idx] = 0.0f;
                uint4* d4 = reinterpret_cast<uint4*>(u.x.xq + idx * 32);
                d4[0] = make_uint4(0u, 0u, 0u, 0u);
                d4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (tok_base < n_tok) {
#pragma unroll
            for (int bi = 0; bi < B_PER_W; ++bi) {
                const int b = b_start + bi;
                const uint8_t* blk0 = s_w + g * 272 + b * 34;
                const uint8_t* blk1 = s_w + (g + 8) * 272 + b * 34;
                const float dw0 = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(blk0)));
                const float dw1 = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(blk1)));
                const uint16_t* p0a = reinterpret_cast<const uint16_t*>(blk0 + 2 + tig * 4);
                const uint16_t* p0b = reinterpret_cast<const uint16_t*>(blk0 + 18 + tig * 4);
                const uint16_t* p1a = reinterpret_cast<const uint16_t*>(blk1 + 2 + tig * 4);
                const uint16_t* p1b = reinterpret_cast<const uint16_t*>(blk1 + 18 + tig * 4);
                const uint32_t a0 = (uint32_t) p0a[0] | ((uint32_t) p0a[1] << 16);
                const uint32_t a2 = (uint32_t) p0b[0] | ((uint32_t) p0b[1] << 16);
                const uint32_t a1 = (uint32_t) p1a[0] | ((uint32_t) p1a[1] << 16);
                const uint32_t a3 = (uint32_t) p1b[0] | ((uint32_t) p1b[1] << 16);
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(my_xq + (tg * 8 + b) * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(my_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(dw0 * my_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                    acc[nt][1] = fmaf(dw0 * my_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                    acc[nt][2] = fmaf(dw1 * my_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                    acc[nt][3] = fmaf(dw1 * my_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = tok_base + nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        u.red[(kw * BN + t0) * 16 + g] = acc[nt][0];
        u.red[(kw * BN + t1) * 16 + g] = acc[nt][1];
        u.red[(kw * BN + t0) * 16 + 8 + g] = acc[nt][2];
        u.red[(kw * BN + t1) * 16 + 8 + g] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < n_tok * 16; idx += 256) {
        const int tk = idx >> 4;
        const int lr = idx & 15;
        const int r_glob = r_base + lr;
        if (r_glob < LR) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < KW; ++k) sum += u.red[(k * BN + tk) * 16 + lr];
            down_part[((size_t) ks * (size_t) n_tok + (size_t) tk) * LR + r_glob] = sum;
        }
    }
#else
    (void) q8_down; (void) xn_q8; (void) down_part; (void) n_tok;
#if defined(__CUDA_ARCH__)
    __trap();
#endif
#endif
}

__global__ void __launch_bounds__(256) gr_wide_norm_q8_kernel(
    const float* R_base, float* R_out_base,
    const float* __restrict__ bo_base, const float* __restrict__ inj_base, bool apply,
    const float* __restrict__ w_norm, float eps,
    float* __restrict__ rs_base, float* __restrict__ xn_base,
    WideGrQ81Block* __restrict__ xn_q8) {
    // grid = dim3(HC, n_tok), block = 256 threads (8 warps)
    const int c = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float s_wsum[8];
    __shared__ float s_r;

    const float gw = apply ? (2.0f * sigmoidf_(inj_base[t * HC + c] / (float) HC)) : 0.0f;
    const float* Rp = R_base + (size_t) t * D + (size_t) c * N;
    float* Rop = apply ? (R_out_base + (size_t) t * D + (size_t) c * N) : nullptr;
    const float* bop = apply ? (bo_base + (size_t) t * N) : nullptr;
    const float* wnp = w_norm + (size_t) c * N;
    float* xnp = xn_base + (size_t) t * D + (size_t) c * N;

    // Pass 1: apply pending write (if any), compute sum of squares, write R' * w_norm into xnp
    float ss = 0.0f;
    for (int i = tid * 4; i < N; i += 256 * 4) {
        float4 r = *reinterpret_cast<const float4*>(Rp + i);
        if (apply) {
            const float4 b = *reinterpret_cast<const float4*>(bop + i);
            r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
            r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
            *reinterpret_cast<float4*>(Rop + i) = r;
        }
        ss += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
        const float4 g = *reinterpret_cast<const float4*>(wnp + i);
        *reinterpret_cast<float4*>(xnp + i) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
    }
    ss = warp_sum(ss);
    if (lane == 0) s_wsum[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_wsum[w];
        const float r = rsqrtf(tot / (float) N + eps);
        s_r = r;
        rs_base[t * HC + c] = r;
    }
    __syncthreads();
    const float r = s_r;

    // Pass 2: scale xnp by r and quantize each 32-elem group into xn_q8 (1 warp per 32 elems!)
    constexpr int NB_N = N / 32;
    constexpr int NB_D = D / 32;
    for (int b = warp; b < NB_N; b += 8) {
        const int idx = b * 32 + lane;
        const float v = xnp[idx] * r;
        xnp[idx] = v;
        float amax = fabsf(v), sum = v;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float d = q8_1_finite(q81_div(amax, 127.0f));
        const int8_t q = q8_1_quant(v, d, amax);
        WideGrQ81Block& dst = xn_q8[(size_t) t * NB_D + (size_t) c * NB_N + b];
        dst.qs[lane] = q;
        if (lane == 0) dst.ds = q8_1_ds(d, sum);
    }
}

__global__ void __launch_bounds__(256) gr_wide_inject_kernel(
    const float* __restrict__ xn_base, const uint8_t* __restrict__ q8_inj, const uint16_t* __restrict__ bf_inj,
    float* __restrict__ out_base, int n_tok) {
    (void) n_tok;
    // grid = dim3(HC, n_tok), block = 256 (8 warps)
    const int row = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float s_wsum[8];

    const float* xnp = xn_base + (size_t) t * D;
    float acc = 0.0f;
    if (q8_inj != nullptr) {
        constexpr int NB_D = D / 32;
        const uint8_t* wp = q8_inj + (size_t) row * NB_D * 34u;
        for (int b = warp; b < NB_D; b += 8) {
            const uint8_t* blk = wp + (size_t) b * 34u;
            const unsigned short dh = (unsigned short) blk[0] | ((unsigned short) blk[1] << 8);
            const float dw = __half2float(__ushort_as_half(dh));
            const int8_t wv = (int8_t) blk[2 + lane];
            acc = fmaf(dw * (float) wv, xnp[b * 32 + lane], acc);
        }
    } else {
        const uint16_t* wp = bf_inj + (size_t) row * D;
        for (int i = tid; i < D; i += 256) {
            const float wv = __uint_as_float((uint32_t) wp[i] << 16);
            acc = fmaf(wv, xnp[i], acc);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) s_wsum[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_wsum[w];
        out_base[t * HC + row] = tot;
    }
}

__global__ void __launch_bounds__(256) gr_wide_silu_q8_kernel(
    float* __restrict__ lo_base, const float* __restrict__ down_part, int n_tok, WideGrQ81Block* __restrict__ lo_q8) {
    // grid = n_tok, block = 256 (8 warps); LR = 256 or 320
    const int t = (int) blockIdx.x;
    const int lane = (int) threadIdx.x & 31;
    const int warp = (int) threadIdx.x >> 5;
    constexpr int NB_LR = LR / 32;
    float* lop = lo_base + (size_t) t * LR;
    for (int b = warp; b < NB_LR; b += 8) {
        const int idx = b * 32 + lane;
        float raw = 0.0f;
        if (down_part != nullptr) {
#pragma unroll
            for (int ks = 0; ks < kWideDownKS; ++ks)
                raw += down_part[((size_t) ks * (size_t) n_tok + (size_t) t) * LR + idx];
        } else {
            raw = lop[idx];
        }
        const float x = raw / (float) HC;
        const float v = x / (1.0f + __expf(-x));
        lop[idx] = v;
        float amax = fabsf(v), sum = v;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float d = q8_1_finite(q81_div(amax, 127.0f));
        const int8_t q = q8_1_quant(v, d, amax);
        WideGrQ81Block& dst = lo_q8[(size_t) t * NB_LR + b];
        dst.qs[lane] = q;
        if (lane == 0) dst.ds = q8_1_ds(d, sum);
    }
}

__global__ void __launch_bounds__(256) gr_wide_mix_q8_kernel(
    const float* __restrict__ xn_base, const float* __restrict__ u_base,
    float* __restrict__ mixed_base, WideGrQ81Block* __restrict__ q8_mixed_base) {
    // grid = dim3(N / 256, n_tok), block = 256 (8 warps -> 8 Q8_1 blocks of 32 cols!)
    const int blk = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const int lane = (int) threadIdx.x & 31;
    const int warp = (int) threadIdx.x >> 5;
    const int b = blk * 8 + warp;
    const int col = b * 32 + lane;
    constexpr int NB_N = N / 32;

    const float* xnp = xn_base + (size_t) t * D + col;
    const float* up = u_base + (size_t) t * D + col;
    float s = 0.0f;
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        s = fmaf(xnp[c * N], sigmoidf_(up[c * N]), s);
    }
    const float m = s / (float) HC;
    mixed_base[(size_t) t * N + col] = m;
    if (q8_mixed_base != nullptr) {
        float amax = fabsf(m), sum = m;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float d = q8_1_finite(q81_div(amax, 127.0f));
        const int8_t q = q8_1_quant(m, d, amax);
        WideGrQ81Block& dst = q8_mixed_base[(size_t) t * NB_N + b];
        dst.qs[lane] = q;
        if (lane == 0) dst.ds = q8_1_ds(d, sum);
    }
}

#if !defined(__HIPCC__)
#if STRATA_VERIFY_MAX_T >= 16
// ================================ Spec K11-A: Fused Wide-64 HC Pipeline (T = 9..64) ================================
// 1. gr_wide_norm_q8_smem_kernel: stages R_post*w_norm in SMEM (8 KiB for N=2048), eliminating 336 MB xnp DRAM bounce,
//    and emits pdl_trigger() after rsqrtf so gr_wide_down_inj prefetches static weights during Pass 2. (0-ULP exact)
// 2. gr_wide_down_inj_q8_pdl_kernel: double-buffered cp.async.cg + pre-pdl_wait() weight prefetch + folded HC=4 inject
//    (both BF16 w_inject and Q8_0 q8_inject evaluated directly against FP32 xn_scratch once across all 4 rows!).
// 3. gr_wide_silu_inj_q8_pdl_kernel: entry pdl_trigger() + pdl_wait() (hides all 80 silu launches behind up_mix DMA!)
//    reducing both LR lo_q8 (0-ULP exact) and HC inject_out.
// 4. gr_wide_up_mix_q8_pdl_{16,32}_kernel: pre-pdl_wait() cp.async.cg of static q8_up (<= 27.6 KiB <= 32 KiB SMEM,
//    0 carveout cliffs!), unrolled (b_even, b_odd) aligned LDS.32 + __funnelshift_r in exact sequential b=0..7 order
//    (0-ULP bit-exact with dense_i8_tc_mmvq + gr_wide_mix_q8_kernel!), fused HC mix + direct warp Q8_1!

__global__ void __launch_bounds__(256) gr_wide_norm_q8_smem_kernel(
    const float* R_base, float* R_out_base,
    const float* __restrict__ bo_base, const float* __restrict__ inj_base, bool apply,
    const float* __restrict__ w_norm, float eps,
    float* __restrict__ rs_base, float* __restrict__ xn_base,
    WideGrQ81Block* __restrict__ xn_q8) {
    const int c = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ alignas(16) float s_x[N];
    __shared__ float s_wsum[8];
    __shared__ float s_r;

    const float gw = apply ? (2.0f * sigmoidf_(inj_base[t * HC + c] / (float) HC)) : 0.0f;
    const float* Rp = R_base + (size_t) t * D + (size_t) c * N;
    float* Rop = apply ? (R_out_base + (size_t) t * D + (size_t) c * N) : nullptr;
    const float* bop = apply ? (bo_base + (size_t) t * N) : nullptr;
    const float* wnp = w_norm + (size_t) c * N;
    float* xnp = xn_base + (size_t) t * D + (size_t) c * N;

    float ss = 0.0f;
    for (int i = tid * 4; i < N; i += 256 * 4) {
        const float4 g = __ldg(reinterpret_cast<const float4*>(wnp + i));
        float4 r = *reinterpret_cast<const float4*>(Rp + i);
        if (apply) {
            const float4 b = *reinterpret_cast<const float4*>(bop + i);
            r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
            r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
            *reinterpret_cast<float4*>(Rop + i) = r;
        }
        ss += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
        *reinterpret_cast<float4*>(s_x + i) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
    }
    ss = warp_sum(ss);
    if (lane == 0) s_wsum[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_wsum[w];
        const float r = rsqrtf(tot / (float) N + eps);
        s_r = r;
        rs_base[t * HC + c] = r;
    }
    __syncthreads();
    const float r = s_r;
    pdl_trigger();

    constexpr int NB_N = N / 32;
    constexpr int NB_D = D / 32;
    for (int b = warp; b < NB_N; b += 8) {
        const int idx = b * 32 + lane;
        const float v = s_x[idx] * r;
        xnp[idx] = v;
        float amax = fabsf(v), sum = v;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float d = q8_1_finite(q81_div(amax, 127.0f));
        const int8_t q = q8_1_quant(v, d, amax);
        WideGrQ81Block& dst = xn_q8[(size_t) t * NB_D + (size_t) c * NB_N + b];
        dst.qs[lane] = q;
        if (lane == 0) dst.ds = q8_1_ds(d, sum);
    }
}

template <int KW, int TW, int NTILES, int KS>
__global__ void __launch_bounds__(256) gr_wide_down_inj_q8_pdl_kernel(
    const uint8_t* q8_down_, const uint8_t* q8_inj_, const uint16_t* bf_inj_,
    const float* xn_base_, const WideGrQ81Block* xn_q8_,
    float* down_part_, int n_tok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (LR == 256 && HC == 4 && (N % 32) == 0 && ((D / 32) % (KS * 8)) == 0) {
        static_assert(KW * TW == 8, "8 warps per CTA");
        static_assert(KS == 4 || KS == 8, "KS must be 4 or 8");
        constexpr int B_PER_W = 8 / KW;
        constexpr int BN_W = NTILES * 8;
        constexpr int BN = TW * BN_W;
        constexpr int NB_D = D / 32;
        constexpr size_t RBYTES = (size_t) NB_D * 34u;
        constexpr int B_PER_KS = NB_D / KS;            // 32 (KS=8) or 64 (KS=4)
        constexpr int CHUNK_B = 32;                    // 1024 cols per BF16/Q8_0 inject chunk (fits 8 KiB ws.bf!)
        constexpr int CHUNK_COLS = CHUNK_B * 32;       // 1024
        constexpr int CHUNK_Q8_BYTES = CHUNK_B * 34;   // 1088 B = 68 x 16 B
        constexpr int DP_STRIDE = LR + HC;

        const int tid = (int) threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int r_base = (int) blockIdx.x * 16;
        const int ks = (int) blockIdx.y;
        const int t_slice = (int) blockIdx.z * BN;     // 0 for single-slice, 0 or 32 for 2-slice KS=4!
        const int n_tok_here = (n_tok > t_slice) ? ((n_tok - t_slice < BN) ? (n_tok - t_slice) : BN) : 0;
        const int b0 = ks * B_PER_KS;
        const int b1 = b0 + B_PER_KS;

        __shared__ union {
            alignas(16) uint8_t sw[2][16 * 272];       // 8,704 B (also holds HC * CHUNK_Q8_BYTES = 4,352 B in sw[0])
            alignas(16) uint16_t bf[HC][CHUNK_COLS];   // 8,192 B (for HC=4, CHUNK_COLS=1024)
        } ws;
        __shared__ union {
            struct {
                alignas(16) int8_t xq[BN * 256];
                float dx[BN * 8];
            } x;
            float red[KW * BN * 16];
        } u;

        // Folded HC=4 inject CTAs (blockIdx.x >= LR/16):
        // Split across ceil(n_tok_here / 16) CTAs per (ks, slice) so each warp handles at most 2 tokens even at T=64
        // (eliminating the 8-CTA straggler tail!). Handles both BF16 w_inject and Q8_0 q8_inject FP32-exact!
        if (r_base >= LR) {
            const int inj_tile = (int) blockIdx.x - (LR / 16);
            const int tk0 = t_slice + inj_tile * 16;
            const int tk1 = (tk0 + 16 < n_tok) ? (tk0 + 16) : n_tok;
            const bool is_q8 = (q8_inj_ != nullptr);
            auto stage_inj_chunk = [&](int cb) {
                if (is_q8) {
                    constexpr int Q8_VECS = (HC * CHUNK_Q8_BYTES) / 16;   // 272 uint4s
                    for (int idx = tid; idx < Q8_VECS; idx += 256) {
                        const int row = idx / (CHUNK_Q8_BYTES / 16);
                        const int v = idx - row * (CHUNK_Q8_BYTES / 16);
                        cp_async16(ws.sw[0] + row * CHUNK_Q8_BYTES + v * 16,
                                   q8_inj_ + (size_t) row * RBYTES + (size_t) cb * 34u + (size_t) v * 16u);
                    }
                } else {
                    constexpr int BF_VECS = (HC * CHUNK_COLS) / 8;        // 512 uint4s
                    for (int idx = tid; idx < BF_VECS; idx += 256) {
                        const int row = idx / (CHUNK_COLS / 8);
                        const int v = idx - row * (CHUNK_COLS / 8);
                        cp_async16(&ws.bf[row][v * 8],
                                   bf_inj_ + (size_t) row * D + (size_t) cb * 32u + (size_t) v * 8u);
                    }
                }
                cp_async_commit();
            };

            stage_inj_chunk(b0);
            pdl_wait();
            const float* STRATA_PDL_RESTRICT xn_base = xn_base_;
            float* STRATA_PDL_RESTRICT down_part = down_part_;
            constexpr int N_CHUNKS = B_PER_KS / CHUNK_B;   // 1 (KS=8) or 2 (KS=4)
            float acc_t[2][HC];
#pragma unroll
            for (int ti = 0; ti < 2; ++ti)
#pragma unroll
                for (int r = 0; r < HC; ++r) acc_t[ti][r] = 0.0f;

#pragma unroll
            for (int ch = 0; ch < N_CHUNKS; ++ch) {
                const int cb = b0 + ch * CHUNK_B;
                if (ch > 0) stage_inj_chunk(cb);
                cp_async_wait0();
                __syncthreads();
#pragma unroll
                for (int ti = 0; ti < 2; ++ti) {
                    const int tk = tk0 + warp + ti * 8;
                    if (tk < tk1) {
                        const float* xnp = xn_base + (size_t) tk * D + (size_t) cb * 32u;
                        if (is_q8) {
                            for (int bi = 0; bi < CHUNK_B; ++bi) {
                                const float xv = xnp[bi * 32 + lane];
#pragma unroll
                                for (int r = 0; r < HC; ++r) {
                                    const uint8_t* blk = ws.sw[0] + r * CHUNK_Q8_BYTES + bi * 34;
                                    const float dw = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(blk)));
                                    const int8_t wv = (int8_t) blk[2 + lane];
                                    acc_t[ti][r] = fmaf(dw * (float) wv, xv, acc_t[ti][r]);
                                }
                            }
                        } else {
                            for (int j = lane * 4; j < CHUNK_COLS; j += 128) {
                                const float4 xv = *reinterpret_cast<const float4*>(xnp + j);
#pragma unroll
                                for (int r = 0; r < HC; ++r) {
                                    const uint2 w2 = *reinterpret_cast<const uint2*>(&ws.bf[r][j]);
                                    acc_t[ti][r] = fmaf(__uint_as_float(w2.x << 16), xv.x, acc_t[ti][r]);
                                    acc_t[ti][r] = fmaf(__uint_as_float(w2.x & 0xffff0000u), xv.y, acc_t[ti][r]);
                                    acc_t[ti][r] = fmaf(__uint_as_float(w2.y << 16), xv.z, acc_t[ti][r]);
                                    acc_t[ti][r] = fmaf(__uint_as_float(w2.y & 0xffff0000u), xv.w, acc_t[ti][r]);
                                }
                            }
                        }
                    }
                }
                if constexpr (N_CHUNKS > 1) {
                    if (ch + 1 < N_CHUNKS) __syncthreads();
                }
            }
            pdl_trigger();
#pragma unroll
            for (int ti = 0; ti < 2; ++ti) {
                const int tk = tk0 + warp + ti * 8;
                if (tk < tk1) {
#pragma unroll
                    for (int r = 0; r < HC; ++r) {
                        const float tot = warp_sum(acc_t[ti][r]);
                        if (lane == 0)
                            down_part[((size_t) ks * (size_t) n_tok + (size_t) tk) * DP_STRIDE + LR + r] = tot;
                    }
                }
            }
            return;
        }

        const int g = lane >> 2;
        const int tig = lane & 3;
        const int kw = (TW == 2) ? (warp >> 1) : warp;
        const int tw = (TW == 2) ? (warp & 1) : 0;
        const uint8_t* w_base = q8_down_ + (size_t) r_base * RBYTES;

        const int w_row = tid >> 4;
        const int w_vec = tid & 15;
        auto stage_w = [&](int slot, int bk) {
            const uint8_t* src0 = w_base + (size_t) w_row * RBYTES + (size_t) bk * 34u;
            cp_async16(ws.sw[slot] + w_row * 272 + w_vec * 16, src0 + w_vec * 16);
            if (tid < 16) {
                const uint8_t* src1 = w_base + (size_t) tid * RBYTES + (size_t) bk * 34u;
                cp_async16(ws.sw[slot] + tid * 272 + 256, src1 + 256);
            }
            cp_async_commit();
        };

        // Issue chunk 0 static weight DMA BEFORE pdl_wait()!
        stage_w(0, b0);
        pdl_wait();
        const WideGrQ81Block* STRATA_PDL_RESTRICT xn_q8 = xn_q8_;
        float* STRATA_PDL_RESTRICT down_part = down_part_;

        const int tok_base = tw * BN_W;
        const int8_t* my_xq = u.x.xq + tok_base * 256;
        const float* my_dx = u.x.dx + tok_base * 8;
        const int b_start = kw * B_PER_W;

        float acc[NTILES][4];
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
        }

        int slot = 0;
        for (int bk = b0; bk < b1; bk += 8) {
            const bool has_next = (bk + 8) < b1;
            if (has_next) stage_w(slot ^ 1, bk + 8);
            for (int idx = tid; idx < BN * 8; idx += 256) {
                const int ti = idx >> 3;
                const int b = idx & 7;
                const int tk = t_slice + ti;
                if (tk < n_tok) {
                    const WideGrQ81Block& xb = xn_q8[(size_t) tk * NB_D + (size_t) (bk + b)];
                    u.x.dx[idx] = __low2float(xb.ds);
                    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                    uint4* d4 = reinterpret_cast<uint4*>(u.x.xq + idx * 32);
                    d4[0] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                    d4[1] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
                } else {
                    u.x.dx[idx] = 0.0f;
                    uint4* d4 = reinterpret_cast<uint4*>(u.x.xq + idx * 32);
                    d4[0] = make_uint4(0u, 0u, 0u, 0u);
                    d4[1] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if (has_next) cp_async_wait1();
            else cp_async_wait0();
            __syncthreads();

            const uint8_t* sw_cur = ws.sw[slot];
            if (tok_base < n_tok_here) {
                const uint8_t* w0 = sw_cur + g * 272;
                const uint8_t* w1 = sw_cur + (g + 8) * 272;
#pragma unroll
                for (int bi = 0; bi < B_PER_W; ++bi) {
                    const int b = b_start + bi;
                    float dw0, dw1;
                    uint32_t a0, a1, a2, a3;
                    if ((b & 1) == 0) {
                        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w0 + b * 34);
                        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w1 + b * 34);
                        dw0 = __half2float(__ushort_as_half((uint16_t) (p0[0] & 0xffffu)));
                        dw1 = __half2float(__ushort_as_half((uint16_t) (p1[0] & 0xffffu)));
                        a0 = __funnelshift_r(p0[tig], p0[tig + 1], 16);
                        a2 = __funnelshift_r(p0[4 + tig], p0[5 + tig], 16);
                        a1 = __funnelshift_r(p1[tig], p1[tig + 1], 16);
                        a3 = __funnelshift_r(p1[4 + tig], p1[5 + tig], 16);
                    } else {
                        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w0 + b * 34 - 2);
                        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w1 + b * 34 - 2);
                        dw0 = __half2float(__ushort_as_half((uint16_t) (p0[0] >> 16)));
                        dw1 = __half2float(__ushort_as_half((uint16_t) (p1[0] >> 16)));
                        a0 = p0[1 + tig];
                        a2 = p0[5 + tig];
                        a1 = p1[1 + tig];
                        a3 = p1[5 + tig];
                    }
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int tg = nt * 8 + g;
                        const uint32_t b0v = *reinterpret_cast<const uint32_t*>(my_xq + (tg * 8 + b) * 32 + tig * 4);
                        const uint32_t b1v = *reinterpret_cast<const uint32_t*>(my_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                        int32_t d[4] = {0, 0, 0, 0};
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0v), "r"(b1v));
                        const int t0 = nt * 8 + 2 * tig;
                        const int t1 = t0 + 1;
                        acc[nt][0] = fmaf(dw0 * my_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                        acc[nt][1] = fmaf(dw0 * my_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                        acc[nt][2] = fmaf(dw1 * my_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                        acc[nt][3] = fmaf(dw1 * my_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
                    }
                }
            }
            __syncthreads();
            slot ^= 1;
        }

#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int t0 = tok_base + nt * 8 + 2 * tig;
            const int t1 = t0 + 1;
            u.red[(kw * BN + t0) * 16 + g] = acc[nt][0];
            u.red[(kw * BN + t1) * 16 + g] = acc[nt][1];
            u.red[(kw * BN + t0) * 16 + 8 + g] = acc[nt][2];
            u.red[(kw * BN + t1) * 16 + 8 + g] = acc[nt][3];
        }
        __syncthreads();

        pdl_trigger();
        for (int idx = tid; idx < n_tok_here * 16; idx += 256) {
            const int ti = idx >> 4;
            const int lr = idx & 15;
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < KW; ++k) sum += u.red[(k * BN + ti) * 16 + lr];
            down_part[((size_t) ks * (size_t) n_tok + (size_t) (t_slice + ti)) * DP_STRIDE + r_base + lr] = sum;
        }
    }
#else
    (void) q8_down_; (void) q8_inj_; (void) bf_inj_; (void) xn_base_; (void) xn_q8_; (void) down_part_; (void) n_tok;
#if defined(__CUDA_ARCH__)
    __trap();
#endif
#endif
}

template <int KS>
__global__ void __launch_bounds__(256) gr_wide_silu_inj_q8_pdl_kernel(
    float* lo_base_, const float* down_part_, int n_tok, WideGrQ81Block* lo_q8_, float* inj_out_) {
    // Emit pdl_trigger() at entry (12..64 CTAs on 170 SMs): gr_wide_up_mix launches onto idle SMs
    // and prefetches static q8_up via cp.async.cg while silu_inj runs, then waits at pdl_wait()!
    pdl_trigger();
    pdl_wait();
    float* STRATA_PDL_RESTRICT lo_base = lo_base_;
    const float* STRATA_PDL_RESTRICT down_part = down_part_;
    WideGrQ81Block* STRATA_PDL_RESTRICT lo_q8 = lo_q8_;
    float* STRATA_PDL_RESTRICT inj_out = inj_out_;

    const int t = (int) blockIdx.x;
    const int lane = (int) threadIdx.x & 31;
    const int warp = (int) threadIdx.x >> 5;
    constexpr int NB_LR = LR / 32;
    constexpr int DP_STRIDE = LR + HC;
    float* lop = lo_base + (size_t) t * LR;
    for (int b = warp; b < NB_LR; b += 8) {
        const int idx = b * 32 + lane;
        float raw = 0.0f;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks)
            raw += down_part[((size_t) ks * (size_t) n_tok + (size_t) t) * DP_STRIDE + idx];
        const float x = raw / (float) HC;
        const float v = x / (1.0f + __expf(-x));
        lop[idx] = v;
        float amax = fabsf(v), sum = v;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float d = q8_1_finite(q81_div(amax, 127.0f));
        const int8_t q = q8_1_quant(v, d, amax);
        WideGrQ81Block& dst = lo_q8[(size_t) t * NB_LR + b];
        dst.qs[lane] = q;
        if (lane == 0) dst.ds = q8_1_ds(d, sum);
    }
    if (inj_out != nullptr && warp == 0 && lane < HC) {
        float tot = 0.0f;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks)
            tot += down_part[((size_t) ks * (size_t) n_tok + (size_t) t) * DP_STRIDE + LR + lane];
        inj_out[(size_t) t * HC + lane] = tot;
    }
}

// Helper: evaluate 16 rows (w0, w1) x 8 tokens (t_off..t_off+7) across K=LR=256 (b=0..7) in exact sequential
// order (0-ULP bit-exact with dense_i8_tc_mmvq!) using aligned 32-bit SMEM loads + __funnelshift_r.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void gr_wide_up_tile_k256(
    const uint8_t* w0, const uint8_t* w1, const int8_t* sx_q, const float* sx_d,
    int t_off, int g, int tig, float (&acc)[4]) {
    acc[0] = 0.0f; acc[1] = 0.0f; acc[2] = 0.0f; acc[3] = 0.0f;
    const int tg = t_off + g;
    const int t0 = t_off + 2 * tig;
    const int t1 = t0 + 1;
#pragma unroll
    for (int bp = 0; bp < 4; ++bp) {
        // b_even = 2*bp: (b_even * 34) % 4 == 0
        {
            const int b = bp * 2;
            const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w0 + b * 34);
            const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w1 + b * 34);
            const float dw0 = __half2float(__ushort_as_half((uint16_t) (p0[0] & 0xffffu)));
            const float dw1 = __half2float(__ushort_as_half((uint16_t) (p1[0] & 0xffffu)));
            const uint32_t a0 = __funnelshift_r(p0[tig], p0[tig + 1], 16);
            const uint32_t a2 = __funnelshift_r(p0[4 + tig], p0[5 + tig], 16);
            const uint32_t a1 = __funnelshift_r(p1[tig], p1[tig + 1], 16);
            const uint32_t a3 = __funnelshift_r(p1[4 + tig], p1[5 + tig], 16);
            const uint32_t b0v = *reinterpret_cast<const uint32_t*>(sx_q + (tg * 8 + b) * 32 + tig * 4);
            const uint32_t b1v = *reinterpret_cast<const uint32_t*>(sx_q + (tg * 8 + b) * 32 + 16 + tig * 4);
            int32_t d[4] = {0, 0, 0, 0};
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0v), "r"(b1v));
            const float dx0 = sx_d[t0 * 8 + b];
            const float dx1 = sx_d[t1 * 8 + b];
            acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
            acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
            acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
            acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
        }
        // b_odd = 2*bp + 1: (b_odd * 34 - 2) % 4 == 0, qs natively 4-byte aligned at p[1..8]
        {
            const int b = bp * 2 + 1;
            const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w0 + b * 34 - 2);
            const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w1 + b * 34 - 2);
            const float dw0 = __half2float(__ushort_as_half((uint16_t) (p0[0] >> 16)));
            const float dw1 = __half2float(__ushort_as_half((uint16_t) (p1[0] >> 16)));
            const uint32_t a0 = p0[1 + tig];
            const uint32_t a2 = p0[5 + tig];
            const uint32_t a1 = p1[1 + tig];
            const uint32_t a3 = p1[5 + tig];
            const uint32_t b0v = *reinterpret_cast<const uint32_t*>(sx_q + (tg * 8 + b) * 32 + tig * 4);
            const uint32_t b1v = *reinterpret_cast<const uint32_t*>(sx_q + (tg * 8 + b) * 32 + 16 + tig * 4);
            int32_t d[4] = {0, 0, 0, 0};
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0v), "r"(b1v));
            const float dx0 = sx_d[t0 * 8 + b];
            const float dx1 = sx_d[t1 * 8 + b];
            acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
            acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
            acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
            acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
        }
    }
}
#endif

// Fused Q8_0 up + HC mix + direct warp Q8_1 (BN_T = 16, T = 9..32):
// - 8 warps = 2 streams (w_c=0..1) x 2 M-halves (w_h=0..1) x 2 T-tiles (w_t=0..1) -> 0-ULP bit-exact b=0..7 order!
// - SMEM = 22,016 B user (+1 KiB sys = 23,040 B <= 32 KiB carveout, 0 SMEM bucket cliffs, 4 CTAs/SM!).
__global__ void __launch_bounds__(256) gr_wide_up_mix_q8_pdl_16_kernel(
    const uint8_t* q8_up_, const WideGrQ81Block* lo_q8_, const float* xn_base_,
    float* mixed_base_, WideGrQ81Block* q8_mixed_base_, int n_tok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (LR == 256 && HC == 4 && (N % 32) == 0) {
        constexpr int BN_T = 16;
        constexpr int NB_LR = 8;
        constexpr size_t RBYTES_UP = 8u * 34u;   // 272 B = 17 x 16 B

        const int tid = (int) threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int g = lane >> 2;
        const int tig = lane & 3;
        const int d0 = (int) blockIdx.x * 32;
        const int t_base = (int) blockIdx.y * BN_T;

        __shared__ union {
            alignas(16) uint8_t sw[64 * 272];    // 17,408 B: 2 streams x 32 cols x 272 B
            float s_u[4][BN_T][33];              // 8,448 B <= 17,408 B, bank-conflict-free!
        } u;
        __shared__ alignas(16) int8_t sx_q[BN_T * 256];
        __shared__ float sx_d[BN_T * 8];

        auto stage_pair = [&](int c_base) {
            constexpr int VECS = 64 * 17;        // 1,088 uint4s
            for (int idx = tid; idx < VECS; idx += 256) {
                const int row64 = idx / 17;
                const int seg = idx - row64 * 17;
                const int c = c_base + (row64 >> 5);
                const int col = row64 & 31;
                const uint8_t* src = q8_up_ + ((size_t) c * N + (size_t) (d0 + col)) * RBYTES_UP + (size_t) seg * 16u;
                cp_async16(u.sw + row64 * 272 + seg * 16, src);
            }
            cp_async_commit();
        };

        stage_pair(0);
        pdl_wait();
        const WideGrQ81Block* STRATA_PDL_RESTRICT lo_q8 = lo_q8_;
        const float* STRATA_PDL_RESTRICT xn_base = xn_base_;
        float* STRATA_PDL_RESTRICT mixed_base = mixed_base_;
        WideGrQ81Block* STRATA_PDL_RESTRICT q8_mixed_base = q8_mixed_base_;

        if (tid < BN_T * NB_LR) {
            const int ti = tid >> 3;
            const int b = tid & 7;
            const int tk = t_base + ti;
            if (tk < n_tok) {
                const WideGrQ81Block& xb = lo_q8[(size_t) tk * NB_LR + b];
                sx_d[tid] = __low2float(xb.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                uint4* d4 = reinterpret_cast<uint4*>(sx_q + tid * 32);
                d4[0] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                d4[1] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
            } else {
                sx_d[tid] = 0.0f;
                uint4* d4 = reinterpret_cast<uint4*>(sx_q + tid * 32);
                d4[0] = make_uint4(0u, 0u, 0u, 0u);
                d4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        cp_async_wait0();
        __syncthreads();

        const int w_c = warp >> 2;
        const int w_h = (warp >> 1) & 1;
        const int w_t = warp & 1;
        const int t_off = w_t * 8;
        const uint8_t* w0 = u.sw + (w_c * 32 + w_h * 16 + g) * 272;
        const uint8_t* w1 = u.sw + (w_c * 32 + w_h * 16 + g + 8) * 272;

        float acc0[4], acc1[4];
        gr_wide_up_tile_k256(w0, w1, sx_q, sx_d, t_off, g, tig, acc0);
        __syncthreads();

        stage_pair(2);
        cp_async_wait0();
        __syncthreads();
        gr_wide_up_tile_k256(w0, w1, sx_q, sx_d, t_off, g, tig, acc1);
        __syncthreads();

        const int col0 = w_h * 16 + g;
        const int col1 = col0 + 8;
        const int t0 = t_off + 2 * tig;
        const int t1 = t0 + 1;
        u.s_u[w_c][t0][col0] = acc0[0];
        u.s_u[w_c][t1][col0] = acc0[1];
        u.s_u[w_c][t0][col1] = acc0[2];
        u.s_u[w_c][t1][col1] = acc0[3];
        u.s_u[2 + w_c][t0][col0] = acc1[0];
        u.s_u[2 + w_c][t1][col0] = acc1[1];
        u.s_u[2 + w_c][t0][col1] = acc1[2];
        u.s_u[2 + w_c][t1][col1] = acc1[3];
        __syncthreads();

        constexpr int NB_N = N / 32;
        for (int ti = warp; ti < BN_T; ti += 8) {
            const int tk = t_base + ti;
            if (tk >= n_tok) continue;
            const float* xnp = xn_base + (size_t) tk * D + d0 + lane;
            float s = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                s = fmaf(xnp[(size_t) c * N], sigmoidf_(u.s_u[c][ti][lane]), s);
            }
            const float m = s / 4.0f;
            mixed_base[(size_t) tk * N + d0 + lane] = m;
            if (q8_mixed_base != nullptr) {
                float amax = fabsf(m), sum = m;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                const float d = q8_1_finite(q81_div(amax, 127.0f));
                const int8_t q = q8_1_quant(m, d, amax);
                WideGrQ81Block& dst = q8_mixed_base[(size_t) tk * NB_N + (int) blockIdx.x];
                dst.qs[lane] = q;
                if (lane == 0) dst.ds = q8_1_ds(d, sum);
            }
        }
        pdl_trigger();
    }
#else
    (void) q8_up_; (void) lo_q8_; (void) xn_base_; (void) mixed_base_; (void) q8_mixed_base_; (void) n_tok;
#if defined(__CUDA_ARCH__)
    __trap();
#endif
#endif
}

// Double-buffered fused Q8_0 up + HC mix + direct warp Q8_1 (BN_T = 32, T = 33..64 -> 128 CTAs = 1 FULL WAVE!):
// - 8 warps = 2 M-halves (w_h=0..1) x 4 T-tiles (w_t=0..3, 8 tokens/warp) -> 0-ULP bit-exact b=0..7 order!
// - 2-slot double-buffered u.sw[2][32*272] = 17,408 B: prefetches stream 0 BEFORE pdl_wait(), overlaps stream c+1
//   cp.async.cg DMA behind stream c MMA compute -> ZERO mid-kernel DRAM stalls!
// - SMEM = 26,624 B user (+1 KiB sys = 27,648 B <= 32 KiB carveout, 0 SMEM bucket cliffs, 3 CTAs/SM!).
__global__ void __launch_bounds__(256) gr_wide_up_mix_q8_pdl_32_kernel(
    const uint8_t* q8_up_, const WideGrQ81Block* lo_q8_, const float* xn_base_,
    float* mixed_base_, WideGrQ81Block* q8_mixed_base_, int n_tok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (LR == 256 && HC == 4 && (N % 32) == 0) {
        constexpr int BN_T = 32;
        constexpr int NB_LR = 8;
        constexpr size_t RBYTES_UP = 8u * 34u;   // 272 B = 17 x 16 B

        const int tid = (int) threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int g = lane >> 2;
        const int tig = lane & 3;
        const int d0 = (int) blockIdx.x * 32;
        const int t_base = (int) blockIdx.y * BN_T;

        __shared__ union {
            alignas(16) uint8_t sw[2][32 * 272]; // 17,408 B: 2 slots x 32 cols x 272 B (1 stream per slot)
            float s_u[4][BN_T][33];              // 16,896 B <= 17,408 B, bank-conflict-free!
        } u;
        __shared__ alignas(16) int8_t sx_q[BN_T * 256];
        __shared__ float sx_d[BN_T * 8];

        auto stage_stream = [&](int slot, int c) {
            constexpr int VECS = 32 * 17;        // 544 uint4s (2.125 per thread)
            for (int idx = tid; idx < VECS; idx += 256) {
                const int col = idx / 17;
                const int seg = idx - col * 17;
                const uint8_t* src = q8_up_ + ((size_t) c * N + (size_t) (d0 + col)) * RBYTES_UP + (size_t) seg * 16u;
                cp_async16(u.sw[slot] + col * 272 + seg * 16, src);
            }
            cp_async_commit();
        };

        // Pre-pdl_wait(): prefetch stream 0 static q8_up into slot 0!
        stage_stream(0, 0);
        pdl_wait();
        const WideGrQ81Block* STRATA_PDL_RESTRICT lo_q8 = lo_q8_;
        const float* STRATA_PDL_RESTRICT xn_base = xn_base_;
        float* STRATA_PDL_RESTRICT mixed_base = mixed_base_;
        WideGrQ81Block* STRATA_PDL_RESTRICT q8_mixed_base = q8_mixed_base_;

        // BN_T * NB_LR = 32 * 8 = 256 -> exactly 1 Q8_1 block per thread!
        {
            const int ti = tid >> 3;
            const int b = tid & 7;
            const int tk = t_base + ti;
            if (tk < n_tok) {
                const WideGrQ81Block& xb = lo_q8[(size_t) tk * NB_LR + b];
                sx_d[tid] = __low2float(xb.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                uint4* d4 = reinterpret_cast<uint4*>(sx_q + tid * 32);
                d4[0] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                d4[1] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
            } else {
                sx_d[tid] = 0.0f;
                uint4* d4 = reinterpret_cast<uint4*>(sx_q + tid * 32);
                d4[0] = make_uint4(0u, 0u, 0u, 0u);
                d4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        // Kick off stream 1 into slot 1, then wait ONLY for stream 0 (slot 0)!
        stage_stream(1, 1);
        cp_async_wait1();
        __syncthreads();

        const int w_h = warp >> 2;
        const int w_t = warp & 3;
        const int t_off = w_t * 8;
        const int r0_off = (w_h * 16 + g) * 272;
        const int r1_off = (w_h * 16 + g + 8) * 272;

        float acc[4][4];
        // Stream 0 (slot 0), then kick off stream 2 into slot 0 while waiting for stream 1 (slot 1)
        gr_wide_up_tile_k256(u.sw[0] + r0_off, u.sw[0] + r1_off, sx_q, sx_d, t_off, g, tig, acc[0]);
        __syncthreads();
        stage_stream(0, 2);
        cp_async_wait1();
        __syncthreads();

        // Stream 1 (slot 1), then kick off stream 3 into slot 1 while waiting for stream 2 (slot 0)
        gr_wide_up_tile_k256(u.sw[1] + r0_off, u.sw[1] + r1_off, sx_q, sx_d, t_off, g, tig, acc[1]);
        __syncthreads();
        stage_stream(1, 3);
        cp_async_wait1();
        __syncthreads();

        // Stream 2 (slot 0), wait for stream 3 (slot 1)
        gr_wide_up_tile_k256(u.sw[0] + r0_off, u.sw[0] + r1_off, sx_q, sx_d, t_off, g, tig, acc[2]);
        cp_async_wait0();
        __syncthreads();

        // Stream 3 (slot 1), then switch union u.sw -> u.s_u
        gr_wide_up_tile_k256(u.sw[1] + r0_off, u.sw[1] + r1_off, sx_q, sx_d, t_off, g, tig, acc[3]);
        __syncthreads();

        const int col0 = w_h * 16 + g;
        const int col1 = col0 + 8;
        const int t0 = t_off + 2 * tig;
        const int t1 = t0 + 1;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            u.s_u[c][t0][col0] = acc[c][0];
            u.s_u[c][t1][col0] = acc[c][1];
            u.s_u[c][t0][col1] = acc[c][2];
            u.s_u[c][t1][col1] = acc[c][3];
        }
        __syncthreads();

        constexpr int NB_N = N / 32;
        for (int ti = warp; ti < BN_T; ti += 8) {
            const int tk = t_base + ti;
            if (tk >= n_tok) continue;
            const float* xnp = xn_base + (size_t) tk * D + d0 + lane;
            float s = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                s = fmaf(xnp[(size_t) c * N], sigmoidf_(u.s_u[c][ti][lane]), s);
            }
            const float m = s / 4.0f;
            mixed_base[(size_t) tk * N + d0 + lane] = m;
            if (q8_mixed_base != nullptr) {
                float amax = fabsf(m), sum = m;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                const float d = q8_1_finite(q81_div(amax, 127.0f));
                const int8_t q = q8_1_quant(m, d, amax);
                WideGrQ81Block& dst = q8_mixed_base[(size_t) tk * NB_N + (int) blockIdx.x];
                dst.qs[lane] = q;
                if (lane == 0) dst.ds = q8_1_ds(d, sum);
            }
        }
        pdl_trigger();
    }
#else
    (void) q8_up_; (void) lo_q8_; (void) xn_base_; (void) mixed_base_; (void) q8_mixed_base_; (void) n_tok;
#if defined(__CUDA_ARCH__)
    __trap();
#endif
#endif
}

static int hc_wide_fused_mode() {
    const char* v = std::getenv("STRATA_HC_WIDE_FUSED");
    const int env = (v == nullptr || v[0] == '\0') ? -1 : std::atoi(v);
    if (env == 0) return 0;
    static const bool bin_ok = [] {
        cudaFuncAttributes fa{};
        const bool ok = cudaFuncGetAttributes(&fa, gr_wide_up_mix_q8_pdl_16_kernel) == cudaSuccess &&
                        fa.binaryVersion >= 80;
        if (!ok) (void) cudaGetLastError();
        return ok;
    }();
    if (!bin_ok) return 0;
    if (env > 0) return env;
    static int dev_ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return 0; }
    if (dev_ok[dev] == 0) {
        int ma = 0, mi = 0;
        const bool ok = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                        !strata::qwen_defaults_026() &&
                        ((strata::is_sm120(ma, mi) && strata::nv8211_device(dev)) ||
                         (ma == 8 && (mi == 6 || mi == 9)));
        if (!ok) (void) cudaGetLastError();
        dev_ok[dev] = ok ? 1 : -1;
    }
    return dev_ok[dev] > 0 ? 1 : 0;
}
#endif  // STRATA_VERIFY_MAX_T >= 16

static bool hc_wide_enabled() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_HC_WIDE");
        return (v != nullptr && v[0] != '\0') ? std::atoi(v) : 1;
    }();
    return env != 0;
}
#endif  // !defined(__HIPCC__)

static bool fused_gr_q8_wide(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream,
                             unsigned long long* stamp_buf, int stamp_i0, bool* out_q8) {
#if defined(__HIPCC__)
    if (!strata::core::r9700_q4_hc_wide() || n_tok < strata::core::r9700_q4_hc_wide_min_t() || n_tok > 64) return false;
#else
    if (!hc_wide_enabled() || n_tok <= kFusedGrMaxT || n_tok > 64) return false;
#endif
    if (a[0].q8_down == nullptr || a[0].q8_up == nullptr || a[0].lo == nullptr ||
        (D % 32) != 0 || (LR % 32) != 0 || (N % 256) != 0 || !dense_i8_tc_supported() || !dense_i8_tc_type_ok(8)) return false;
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)   // hc_soa128_lookup is CUDA-only (the R9700 HIP branch reaches here)
    // Wide AoS kernels (n_tok > 8, e.g. W64 / B >= 9) expect AoS Q8_0 weights; reject SoA128-repacked pointers
    // so fused_gr_read_multi cleanly slices through the 8-token SoA128 path instead of reading SoA bytes as FP16 scales.
    if (hc_soa128_lookup(a[0].q8_down) != 0 || hc_soa128_lookup(a[0].q8_up) != 0) return false;
#endif
    const bool apply = a[0].apply;
    const bool has_inj = (a[0].q8_inject != nullptr || a[0].w_inject != nullptr) && a[0].inject_out != nullptr;
    const bool want_q8 = a[0].q8_mixed != nullptr;
    constexpr size_t kQ8RowBytes = (size_t) (N / 32) * 36u;
    for (int t = 0; t < n_tok; ++t) {
        if (a[t].apply != apply || a[t].q8_down != a[0].q8_down || a[t].q8_up != a[0].q8_up ||
            a[t].w_norm != a[0].w_norm || a[t].eps != a[0].eps) return false;
        if (a[t].R != a[0].R + (size_t) t * D || a[t].mixed != a[0].mixed + (size_t) t * N ||
            a[t].lo != a[0].lo + (size_t) t * LR || a[t].rs != a[0].rs + (size_t) t * HC) return false;
        if (apply && (a[t].R_out != a[0].R_out + (size_t) t * D ||
                      a[t].bo_prev != a[0].bo_prev + (size_t) t * N ||
                      a[t].inj_prev != a[0].inj_prev + (size_t) t * HC)) return false;
        if (has_inj && a[t].inject_out != a[0].inject_out + (size_t) t * HC) return false;
        if (want_q8 && a[t].q8_mixed != a[0].q8_mixed + (size_t) t * kQ8RowBytes) return false;
        if (!want_q8 && a[t].q8_mixed != nullptr) return false;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    cudaStream_t st = (cudaStream_t) stream;
    if (g_wide_gr_scr[dev].xn_q8 == nullptr) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone)
            wide_gr_ensure_scratch(dev);
    }
    WideGrScratch& scr = g_wide_gr_scr[dev];
    if (scr.xn_q8 == nullptr || scr.lo_q8 == nullptr || scr.u_buf == nullptr) return false;
    if (cudaPeekAtLastError() != cudaSuccess) return false;

    static const int down_ks_env = [] {
        const char* v = std::getenv("STRATA_HC_WIDE_DOWN_KS");
        return (v != nullptr && v[0] != '\0') ? std::atoi(v) : 1;
    }();
#if defined(__HIPCC__)
    (void) down_ks_env;
    const bool use_down_ks = false;
#else
    static const bool down_ks_sm80_bin = [] {
        cudaFuncAttributes fa{};
        const bool ok = cudaFuncGetAttributes(&fa, gr_wide_down_q8_ksplit_kernel<8, 1, 2>) == cudaSuccess && fa.binaryVersion >= 80;
        if (!ok) (void) cudaGetLastError();
        return ok;
    }();
    int dev_cc_maj = 0;
    const bool use_down_ks = down_ks_env != 0 && down_ks_sm80_bin && scr.down_part != nullptr &&
                             (((uintptr_t) a[0].q8_down & 15u) == 0) &&
                             ((D / 32) % (kWideDownKS * 8) == 0) &&
                             cudaDeviceGetAttribute(&dev_cc_maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                             strata::cc_major_of(dev_cc_maj) >= 8;
#endif

    auto* xn_q8 = reinterpret_cast<WideGrQ81Block*>(scr.xn_q8);
    auto* lo_q8 = reinterpret_cast<WideGrQ81Block*>(scr.lo_q8);
#if !defined(__HIPCC__) && STRATA_VERIFY_MAX_T >= 16
    if constexpr (LR == 256 && HC == 4 && (N % 32) == 0) {
        const bool inj_align_ok = !has_inj ||
            (a[0].q8_inject != nullptr ? (((uintptr_t) a[0].q8_inject & 15u) == 0)
                                       : (((uintptr_t) a[0].w_inject & 15u) == 0));
        const bool up_align_ok = (((uintptr_t) a[0].q8_up & 15u) == 0);
        const int fused_mode = (use_down_ks && inj_align_ok && up_align_ok) ? hc_wide_fused_mode() : 0;
        if (fused_mode > 0) {
            gr_wide_norm_q8_smem_kernel<<<dim3(HC, (unsigned) n_tok), 256, 0, st>>>(
                a[0].R, a[0].R_out, a[0].bo_prev, a[0].inj_prev, apply, a[0].w_norm, a[0].eps,
                a[0].rs, xn_scratch, xn_q8);
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, stream);
            const uint8_t* q8_inj_p = has_inj ? a[0].q8_inject : nullptr;
            const uint16_t* bf_inj_p = has_inj ? a[0].w_inject : nullptr;
            // KS=8 across all T=9..64 (0-ULP bit-exact lo vs gr_wide_down_q8_ksplit_kernel!) with multi-CTA
            // folded inject split (ceil(n_tok/16) CTAs/ks -> 160 CTAs = 1 wave at T=64, max 2 tokens/warp!).
            const int inj_ctas = has_inj ? ((n_tok + 15) / 16) : 0;
            const dim3 gd((unsigned) (LR / 16 + inj_ctas), (unsigned) kWideDownKS, 1u);
            if (n_tok <= 16)
                launch_pdl(gr_wide_down_inj_q8_pdl_kernel<8, 1, 2, 8>, gd, dim3(256), 0, st,
                           a[0].q8_down, q8_inj_p, bf_inj_p, xn_scratch, xn_q8, scr.down_part, n_tok);
            else if (n_tok <= 24)
                launch_pdl(gr_wide_down_inj_q8_pdl_kernel<8, 1, 3, 8>, gd, dim3(256), 0, st,
                           a[0].q8_down, q8_inj_p, bf_inj_p, xn_scratch, xn_q8, scr.down_part, n_tok);
            else if (n_tok <= 32)
                launch_pdl(gr_wide_down_inj_q8_pdl_kernel<8, 1, 4, 8>, gd, dim3(256), 0, st,
                           a[0].q8_down, q8_inj_p, bf_inj_p, xn_scratch, xn_q8, scr.down_part, n_tok);
            else
                launch_pdl(gr_wide_down_inj_q8_pdl_kernel<4, 2, 4, 8>, gd, dim3(256), 0, st,
                           a[0].q8_down, q8_inj_p, bf_inj_p, xn_scratch, xn_q8, scr.down_part, n_tok);
            launch_pdl(gr_wide_silu_inj_q8_pdl_kernel<8>, dim3((unsigned) n_tok), dim3(256), 0, st,
                       a[0].lo, scr.down_part, n_tok, lo_q8, has_inj ? a[0].inject_out : nullptr);
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);
            auto* q8_dst = want_q8 ? reinterpret_cast<WideGrQ81Block*>(a[0].q8_mixed) : nullptr;
            // T<=16 & T>32: double-buffered up_mix_32 (beat up_mix_16 at T=12/16 by -0.09/-0.02 ms in #376);
            // T=17..32: up_mix_16 (128 CTAs = 1 wave) unless fused_mode==2 forces up_mix_32.
            if (n_tok > 16 && n_tok <= 32 && fused_mode != 2) {
                const dim3 gu((unsigned) (N / 32), (unsigned) ((n_tok + 15) / 16));
                launch_pdl(gr_wide_up_mix_q8_pdl_16_kernel, gu, dim3(256), 0, st,
                           a[0].q8_up, lo_q8, xn_scratch, a[0].mixed, q8_dst, n_tok);
            } else {
                const dim3 gu((unsigned) (N / 32), (unsigned) ((n_tok + 31) / 32));
                launch_pdl(gr_wide_up_mix_q8_pdl_32_kernel, gu, dim3(256), 0, st,
                           a[0].q8_up, lo_q8, xn_scratch, a[0].mixed, q8_dst, n_tok);
            }
            if (out_q8) *out_q8 = want_q8;
            return true;
        }
    }
#endif
    gr_wide_norm_q8_kernel<<<dim3(HC, (unsigned) n_tok), 256, 0, st>>>(
        a[0].R, a[0].R_out, a[0].bo_prev, a[0].inj_prev, apply, a[0].w_norm, a[0].eps,
        a[0].rs, xn_scratch, xn_q8);
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, stream);
#if !defined(__HIPCC__)
    if (use_down_ks) {
        const dim3 gd((unsigned) ((LR + 15) / 16), (unsigned) kWideDownKS);
        if (n_tok <= 16) gr_wide_down_q8_ksplit_kernel<8, 1, 2><<<gd, 256, 0, st>>>(a[0].q8_down, xn_q8, scr.down_part, n_tok);
        else if (n_tok <= 24) gr_wide_down_q8_ksplit_kernel<8, 1, 3><<<gd, 256, 0, st>>>(a[0].q8_down, xn_q8, scr.down_part, n_tok);
        else if (n_tok <= 32) gr_wide_down_q8_ksplit_kernel<8, 1, 4><<<gd, 256, 0, st>>>(a[0].q8_down, xn_q8, scr.down_part, n_tok);
        else gr_wide_down_q8_ksplit_kernel<4, 2, 4><<<gd, 256, 0, st>>>(a[0].q8_down, xn_q8, scr.down_part, n_tok);
    } else
#endif
    {
        if (!dense_i8_tc_mmvq(8, a[0].q8_down, scr.xn_q8, a[0].lo, D, LR, n_tok, stream))
            throw std::runtime_error("fused_gr_q8_wide: dense_i8_tc_mmvq(q8_down) failed after residual update");
    }
    if (has_inj) {
        gr_wide_inject_kernel<<<dim3(HC, (unsigned) n_tok), 256, 0, st>>>(
            xn_scratch, a[0].q8_inject, a[0].w_inject, a[0].inject_out, n_tok);
    }
    gr_wide_silu_q8_kernel<<<(unsigned) n_tok, 256, 0, st>>>(a[0].lo, use_down_ks ? scr.down_part : nullptr, n_tok, lo_q8);
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);
    if (!dense_i8_tc_mmvq(8, a[0].q8_up, scr.lo_q8, scr.u_buf, LR, D, n_tok, stream))
        throw std::runtime_error("fused_gr_q8_wide: dense_i8_tc_mmvq(q8_up) failed after residual update");
    gr_wide_mix_q8_kernel<<<dim3(N / 256, (unsigned) n_tok), 256, 0, st>>>(
        xn_scratch, scr.u_buf, a[0].mixed, want_q8 ? reinterpret_cast<WideGrQ81Block*>(a[0].q8_mixed) : nullptr);
    if (out_q8) *out_q8 = want_q8;
    return true;
}

#if !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
// ---- CUDA sm_80+ 0-ULP Wide Exact Q8_0 Hyper-Connections (T = 9..128) ----
// Matches stock T<=8 CUDA (gr_down_q8_fast_kernel + gr_up_q8_tc_kernel) to 0.000000 ULP
// (exact FP32 down in Q8_SPB=128-float slices + exact float lo_d mid + INT8 TC up with s_w
// loaded ONCE from HBM and reused across all T tokens, zero extra VRAM via xn_scratch).
struct GrWideExactArgs {
    const float* R;
    float* R_out;
    const float* bo_prev;
    const float* inj_prev;
    const float* w_norm;
    const uint8_t* q8_down;
    const uint8_t* q8_up;
    const uint8_t* q8_inject;
    const uint16_t* w_inject;
    float* lo;
    float* rs;
    float* inject_out;
    float* mixed;
    uint8_t* q8_mixed;
    float eps;
    int n_tok;
    bool apply;
    bool has_inj;
    bool want_q8;
};

// Pre-pass: compute xn = (R + bo_prev * gw) * w_norm and exact ssg ONCE (1.0x R/bo_prev HBM read!).
__global__ void __launch_bounds__(THREADS) gr_wide_exact_norm_kernel(
    GrWideExactArgs args, float* __restrict__ xn, float* __restrict__ ssg) {
#if STRATA_GR_Q8_TC_SM80
    __shared__ float red[WARPS];
    const int t = (int) threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int kc = (int) blockIdx.x;
    const int tk = (int) blockIdx.y;
    if (tk >= args.n_tok) return;
    const int c = kc / Q8_CPS;
    const float gw = args.apply ? (2.0f * sigmoidf_(args.inj_prev[(size_t) tk * HC + c] / (float) HC)) : 0.0f;

    float ssp = 0.0f;
    for (int i = t; i < Q8_KC / 4; i += THREADS) {
        const int col = kc * Q8_KC + 4 * i;
        float4 r = *reinterpret_cast<const float4*>(args.R + (size_t) tk * D + col);
        if (args.apply) {
            const float4 b = *reinterpret_cast<const float4*>(args.bo_prev + (size_t) tk * N + (col - c * N));
            r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
            r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
        }
#if STRATA_GR_FAST_SSP_LOCKED
        ssp += gr_ssp4_locked(r);
#else
        ssp += gr_ssp4_released(r);
#endif
        const float4 gn = __ldg(reinterpret_cast<const float4*>(args.w_norm + col));
        *reinterpret_cast<float4*>(xn + (size_t) tk * D + col) = make_float4(r.x * gn.x, r.y * gn.y, r.z * gn.z, r.w * gn.w);
    }
    const float v = warp_sum(ssp);
    if (lane == 0) red[warp] = v;
    __syncthreads();
    if (t == 0) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) s += red[w];
        ssg[(size_t) tk * Q8_NKC + kc] = s;
    }
#else
    (void) args; (void) xn; (void) ssg;
#endif
}

// Zero-SMEM, zero-barrier, zero-spill NT=32 exact FP32 Q8_0 down kernel reading precomputed L2-resident xn!
__global__ void __launch_bounds__(THREADS, 4) gr_wide_exact_down_xn_kernel(
    GrWideExactArgs args, const float* __restrict__ xn, float* __restrict__ part) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int NT = 32;
    constexpr int RG_ = LR / WARPS;
    const int t = (int) threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int rg = (int) blockIdx.x;
    const int kc = (int) blockIdx.y;
    const int t_base = (int) blockIdx.z * NT;
    const int nt = (args.n_tok - t_base < NT) ? (args.n_tok - t_base) : NT;
    if (nt <= 0) return;

    const bool inj = (rg == RG_);
    if (inj && ((args.q8_inject == nullptr && args.w_inject == nullptr) || warp >= HC)) return;
    const bool inj_bf16 = inj && args.q8_inject == nullptr;
    const int row0 = inj ? warp : (rg * WARPS + warp);
    const uint8_t* wb = inj ? args.q8_inject : args.q8_down;

    float acc[NT];
#pragma unroll
    for (int k = 0; k < NT; ++k) acc[k] = 0.0f;

    const int sub = lane & 7;
    const int bl = lane >> 3;
    const uint8_t* w_row = (!inj_bf16)
        ? (wb + (size_t) row0 * (D / 32) * Q8B + (size_t) kc * (Q8_KC / 32) * Q8B)
        : nullptr;

#pragma unroll
    for (int s = 0; s < Q8_SPB; ++s) {
        const int v = 32 * (4 * s + bl) + 4 * sub;
        float4 w;
        if (inj_bf16) {
            const uint2 b = *reinterpret_cast<const uint2*>(args.w_inject + (size_t) row0 * D + (size_t) kc * Q8_KC + v);
            w = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                            __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
        } else {
            const uint8_t* blk = w_row + (4 * s + bl) * Q8B;
            const float dq = q8_half(q8_ld16(blk));
            const uint32_t qv = q8_ld16(blk + 2 + 4 * sub) | (q8_ld16(blk + 4 + 4 * sub) << 16);
            w = q8_four(qv, dq);
        }
        const float* x_col = xn + (size_t) kc * Q8_KC + v;
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            if (k < nt) {
                const float4 x = __ldg(reinterpret_cast<const float4*>(x_col + (size_t) (t_base + k) * D));
                acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
            }
        }
    }

    const int tk = tsum_token<NT>(lane);
    const float val = tsum<NT>(acc, lane);
    if (tk < nt) {
        const int prow = inj ? (LR + warp) : row0;
        part[((size_t) (t_base + tk) * Q8_NKC + kc) * PR + prow] = val;
    }
#else
    (void) args; (void) xn; (void) part;
#endif
}

__global__ void __launch_bounds__(THREADS, 4) gr_wide_exact_down_kernel(
    GrWideExactArgs args, float* __restrict__ part, float* __restrict__ ssg) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int NT = 16;
    constexpr int RPW = ((LR % (WARPS * 2)) == 0) ? 2 : 1;
    constexpr int RG_ = LR / (WARPS * RPW);
    union ShDown {
        float xs[NT][128];
        float red[WARPS][NT];
    };
    __shared__ __align__(16) ShDown sh;

    const int t = (int) threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int rg = (int) blockIdx.x;
    const int kc = (int) blockIdx.y;
    const int c = kc / Q8_CPS;
    const int t_base = (int) blockIdx.z * NT;
    const int nt = (args.n_tok - t_base < NT) ? (args.n_tok - t_base) : NT;
    if (nt <= 0) return;

    const bool inj = (rg == RG_);
    if (inj && args.q8_inject == nullptr && args.w_inject == nullptr) return;
    const bool inj_bf16 = inj && args.q8_inject == nullptr;
    const int nrows = inj ? ((warp < HC) ? 1 : 0) : RPW;
    const int row0 = inj ? warp : (rg * WARPS + warp) * RPW;
    const uint8_t* wb = inj ? args.q8_inject : args.q8_down;

    // 1. Exact sum-of-squares on rg == 0 (bitwise identical to gr_down_q8_fast_kernel).
    if (rg == 0) {
        for (int k = 0; k < nt; ++k) {
            const int tk_g = t_base + k;
            float ssp_k = 0.0f;
            for (int i = t; i < Q8_KC / 4; i += THREADS) {
                const int col = kc * Q8_KC + 4 * i;
                float4 r = *reinterpret_cast<const float4*>(args.R + (size_t) tk_g * D + col);
                if (args.apply) {
                    const float4 b = *reinterpret_cast<const float4*>(args.bo_prev + (size_t) tk_g * N + (col - c * N));
                    const float gw = 2.0f * sigmoidf_(args.inj_prev[(size_t) tk_g * HC + c] / (float) HC);
                    r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
                    r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
                }
#if STRATA_GR_FAST_SSP_LOCKED
                ssp_k += gr_ssp4_locked(r);
#else
                ssp_k += gr_ssp4_released(r);
#endif
            }
            const float v = warp_sum(ssp_k);
            if (lane == 0) sh.red[warp][k] = v;
        }
        __syncthreads();
        if (t < nt) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < WARPS; ++w) s += sh.red[w][t];
            ssg[(size_t) (t_base + t) * Q8_NKC + kc] = s;
        }
        __syncthreads();
    }

    // Compile-time NT=16 accumulators so NVCC keeps 100% of acc in registers (zero local-memory spills!).
    float acc[RPW][NT];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
#pragma unroll
        for (int k = 0; k < NT; ++k) acc[r][k] = 0.0f;
    }

    const int sub = lane & 7;
    const int bl = lane >> 3;
    const int v_local = 32 * bl + 4 * sub;
    const int col_f4 = t & 31;
    const int k_start = t >> 5;

#pragma unroll
    for (int s = 0; s < Q8_SPB; ++s) {
        const int col_base = kc * Q8_KC + s * 128;
        const float4 gn = __ldg(reinterpret_cast<const float4*>(args.w_norm + col_base + 4 * col_f4));
#pragma unroll
        for (int k = k_start; k < NT; k += WARPS) {
            if (k < nt) {
                const int tk_g = t_base + k;
                float4 r = *reinterpret_cast<const float4*>(args.R + (size_t) tk_g * D + col_base + 4 * col_f4);
                if (args.apply) {
                    const float4 b = *reinterpret_cast<const float4*>(args.bo_prev + (size_t) tk_g * N + (col_base + 4 * col_f4 - c * N));
                    const float gw = 2.0f * sigmoidf_(args.inj_prev[(size_t) tk_g * HC + c] / (float) HC);
                    r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
                    r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
                }
                *reinterpret_cast<float4*>(&sh.xs[k][4 * col_f4]) = make_float4(r.x * gn.x, r.y * gn.y, r.z * gn.z, r.w * gn.w);
            } else {
                *reinterpret_cast<float4*>(&sh.xs[k][4 * col_f4]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        __syncthreads();

#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            if (r < nrows) {
                float4 w;
                if (inj_bf16) {
                    const uint2 b = *reinterpret_cast<const uint2*>(args.w_inject + (size_t) (row0 + r) * D + (size_t) col_base + v_local);
                    w = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                    __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
                } else {
                    const uint8_t* blk = wb + (size_t) (row0 + r) * (D / 32) * Q8B + ((size_t) kc * (Q8_KC / 32) + 4 * s + bl) * Q8B;
                    const float dq = q8_half(q8_ld16(blk));
                    const uint32_t qv = q8_ld16(blk + 2 + 4 * sub) | (q8_ld16(blk + 4 + 4 * sub) << 16);
                    w = q8_four(qv, dq);
                }
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    const float4 x = *reinterpret_cast<const float4*>(&sh.xs[k][v_local]);
                    acc[r][k] = fmaf(w.x, x.x, acc[r][k]); acc[r][k] = fmaf(w.y, x.y, acc[r][k]);
                    acc[r][k] = fmaf(w.z, x.z, acc[r][k]); acc[r][k] = fmaf(w.w, x.w, acc[r][k]);
                }
            }
        }
        __syncthreads();
    }

    const int tk = tsum_token<NT>(lane);
    const bool owner = (lane == tsum_lane<NT>(tk)) && (tk < nt);
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        if (r < nrows) {
            const float v = tsum<NT>(acc[r], lane);
            if (owner) {
                const int prow = inj ? (LR + warp) : (row0 + r);
                part[((size_t) (t_base + tk) * Q8_NKC + kc) * PR + prow] = v;
            }
        }
    }
#else
    (void) args; (void) part; (void) ssg;
#endif
}

__global__ void __launch_bounds__(THREADS) gr_wide_exact_mid_kernel(
    GrWideExactArgs args, const float* __restrict__ part, const float* __restrict__ ssg,
    float* __restrict__ mid_rs, float* __restrict__ mid_lod, int8_t* __restrict__ mid_loq) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int NB_UP = LR / 32;
    __shared__ float rsS[HC];
    const int t = (int) threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int k = (int) blockIdx.x;
    if (k >= args.n_tok) return;

    if (t < HC) {
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < Q8_CPS; ++j) ss += ssg[(size_t) k * Q8_NKC + t * Q8_CPS + j];
        const float r = rsqrtf(fmaf(ss, 1.0f / (float) N, args.eps));
        rsS[t] = r;
        args.rs[(size_t) k * HC + t] = r;
        mid_rs[(size_t) k * HC + t] = r;
    }
    __syncthreads();

    for (int b = warp; b < NB_UP; b += WARPS) {
        const int r = b * 32 + lane;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
            sum = fmaf(rsS[c], p, sum);
        }
        const float x = sum / (float) HC;
        const float xv = x / (1.0f + __expf(-x));
        args.lo[(size_t) k * LR + r] = xv;
        float amax = fabsf(xv);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float dx = amax * (1.0f / 127.0f);
        const float inv = dx > 0.0f ? (1.0f / dx) : 0.0f;
        int qv = dx > 0.0f ? __float2int_rn(xv * inv) : 0;
        qv = max(-127, min(127, qv));
        mid_loq[(size_t) k * LR + r] = (int8_t) qv;
        if (lane == 0) mid_lod[(size_t) k * NB_UP + b] = dx;
    }
    if (args.has_inj && t < HC) {
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + LR + t];
            sum = fmaf(rsS[c], p, sum);
        }
        args.inject_out[(size_t) k * HC + t] = sum;
    }
#else
    (void) args; (void) part; (void) ssg; (void) mid_rs; (void) mid_lod; (void) mid_loq;
#endif
}

__global__ void __launch_bounds__(THREADS) gr_wide_exact_up_kernel(
    GrWideExactArgs args, const float* __restrict__ mid_rs, const float* __restrict__ mid_lod,
    const int8_t* __restrict__ mid_loq) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int NB_UP = LR / 32;
    constexpr int STREAM_BYTES = UP8_COLS * NB_UP * Q8B;
    constexpr int STREAM_U4 = STREAM_BYTES / 16;
    __shared__ alignas(16) int8_t lo_q[8][LR];
    __shared__ float lo_d[8][NB_UP];
    __shared__ float rsS[8][HC];
    __shared__ float g_out[8][HC][UP8_COLS];
    __shared__ float p_acc[4][HC][8][UP8_COLS];
    __shared__ alignas(16) uint4 s_w[HC][STREAM_U4];

    const int t = (int) threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int d0 = (int) blockIdx.x * UP8_COLS;

    const int y_splits = (int) gridDim.y;
    const int chunks = (args.n_tok + 7) / 8;
    const int c_per = (chunks + y_splits - 1) / y_splits;
    const int c_beg = (int) blockIdx.y * c_per;
    const int c_end = (c_beg + c_per < chunks) ? (c_beg + c_per) : chunks;
    if (c_beg >= chunks) return;

    // Load q8_up weights ONCE from HBM and reuse across all assigned chunks (exact same layout as gr_up_q8_tc_kernel).
    {
        const int lc = warp & 3;
        const int lhalf = warp >> 2;
        const uint4* src4 = reinterpret_cast<const uint4*>(args.q8_up + (size_t) (lc * N + d0) * NB_UP * Q8B);
        for (int u = lhalf * 32 + lane; u < STREAM_U4; u += 64) s_w[lc][u] = __ldg(src4 + u);
    }

    const int pair = warp & 1;
    const int kh = warp >> 1;
    const int c0 = pair * 2;
    const int c1 = c0 + 1;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;
    const uint8_t* w0 = reinterpret_cast<const uint8_t*>(s_w[c0]) + (size_t) g * NB_UP * Q8B;
    const uint8_t* w1 = reinterpret_cast<const uint8_t*>(s_w[c1]) + (size_t) g * NB_UP * Q8B;
    const int b_start = (kh * NB_UP) / 4;
    const int b_end = ((kh + 1) * NB_UP) / 4;

    for (int ci = c_beg; ci < c_end; ++ci) {
        const int t_base = ci * 8;
        const int nt = (args.n_tok - t_base < 8) ? (args.n_tok - t_base) : 8;
        if (t < nt * HC) rsS[t / HC][t % HC] = mid_rs[(size_t) t_base * HC + t];
        if (t < nt * NB_UP) lo_d[t / NB_UP][t % NB_UP] = mid_lod[(size_t) t_base * NB_UP + t];
        for (int i = t; i < (nt * LR) / 4; i += THREADS) {
            const int k = i / (LR / 4);
            const int r4 = i - k * (LR / 4);
            *reinterpret_cast<uint32_t*>(&lo_q[k][r4 * 4]) =
                *reinterpret_cast<const uint32_t*>(mid_loq + (size_t) (t_base + k) * LR + r4 * 4);
        }
        __syncthreads();

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int b = b_start; b < b_end; ++b) {
            const uint8_t* blk0 = w0 + b * Q8B;
            const uint8_t* blk1 = w1 + b * Q8B;
            const float dw0 = q8_half(q8_smem_ld16(blk0));
            const float dw1 = q8_half(q8_smem_ld16(blk1));
            const uint32_t a0 = q8_smem_ld16(blk0 + 2 + tig * 4) | (q8_smem_ld16(blk0 + 4 + tig * 4) << 16);
            const uint32_t a2 = q8_smem_ld16(blk0 + 18 + tig * 4) | (q8_smem_ld16(blk0 + 20 + tig * 4) << 16);
            const uint32_t a1 = q8_smem_ld16(blk1 + 2 + tig * 4) | (q8_smem_ld16(blk1 + 4 + tig * 4) << 16);
            const uint32_t a3 = q8_smem_ld16(blk1 + 18 + tig * 4) | (q8_smem_ld16(blk1 + 20 + tig * 4) << 16);
            const uint32_t b0 = (g < nt) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b * 32 + tig * 4]) : 0u;
            const uint32_t b1 = (g < nt) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b * 32 + 16 + tig * 4]) : 0u;
            int32_t d[4] = {0, 0, 0, 0};
            gr_mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
            if (t0 < nt) {
                const float dx0 = lo_d[t0][b];
                acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
                acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
            }
            if (t1 < nt) {
                const float dx1 = lo_d[t1][b];
                acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
                acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
            }
        }

        if (t0 < nt) { p_acc[kh][c0][t0][g] = acc[0]; p_acc[kh][c1][t0][g] = acc[2]; }
        if (t1 < nt) { p_acc[kh][c0][t1][g] = acc[1]; p_acc[kh][c1][t1][g] = acc[3]; }
        __syncthreads();

        if (t < nt * HC * UP8_COLS) {
            const int tk = t >> 5;
            const int sc = (t >> 3) & 3;
            const int dd = t & 7;
            const int r_idx = sc * N + d0 + dd;
            const int tk_g = t_base + tk;
            const float dot = (p_acc[0][sc][tk][dd] + p_acc[1][sc][tk][dd]) +
                              (p_acc[2][sc][tk][dd] + p_acc[3][sc][tk][dd]);
            float rv = args.R[(size_t) tk_g * D + r_idx];
            if (args.apply) {
                const float gw = 2.0f * sigmoidf_(args.inj_prev[(size_t) tk_g * HC + sc] / (float) HC);
                rv = fmaf(args.bo_prev[(size_t) tk_g * N + d0 + dd], gw, rv);
                args.R_out[(size_t) tk_g * D + r_idx] = rv;
            }
            g_out[tk][sc][dd] = (rv * args.w_norm[r_idx] * rsS[tk][sc]) * sigmoidf_(dot);
        }
        __syncthreads();

        if (t < nt * UP8_COLS) {
            const int k = t >> 3;
            const int col = t & 7;
            float sum = 0.0f;
#pragma unroll
            for (int sc = 0; sc < HC; ++sc) sum += g_out[k][sc][col];
            args.mixed[(size_t) (t_base + k) * N + d0 + col] = sum / (float) HC;
        }
        __syncthreads();
    }
#else
    (void) args; (void) mid_rs; (void) mid_lod; (void) mid_loq;
#endif
}

__global__ void __launch_bounds__(256) gr_wide_exact_quant_mixed_kernel(
    const float* __restrict__ mixed_base, WideGrQ81Block* __restrict__ q8_mixed_base, int n_tok) {
    const int tk = (int) blockIdx.y;
    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int blk = (int) blockIdx.x * 8 + warp;
    constexpr int NB_N = N / 32;
    if (tk >= n_tok || blk >= NB_N) return;
    const float xi = mixed_base[(size_t) tk * N + (size_t) blk * 32 + lane];
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float d = q8_1_finite(q81_div(amax, 127.0f));
    const int8_t q = q8_1_quant(xi, d, amax);
    WideGrQ81Block& dst = q8_mixed_base[(size_t) tk * NB_N + blk];
    dst.qs[lane] = q;
    if (lane == 0) dst.ds = q8_1_ds(d, sum);
}

static bool fused_gr_q8_wide_exact_cuda(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream,
                                        unsigned long long* stamp_buf, int stamp_i0, bool* out_q8) {
    if (n_tok <= kFusedGrMaxT || n_tok > 128 || xn_scratch == nullptr) return false;
    if (hc_q8_tc_mode() != 1 || !dense_i8_tc_supported()) return false;
    if (a[0].q8_down == nullptr || a[0].q8_up == nullptr || a[0].lo == nullptr) return false;
    if ((LR % 32) != 0 || ((Q8_KC / 32) % 2) != 0 || ((LR / 32) % 2) != 0 || (N % 256) != 0) return false;
    if (((UP8_COLS * (LR / 32) * Q8B) % 16) != 0 || (((uintptr_t) a[0].q8_up & 15u) != 0)) return false;
#if defined(STRATA_Q4_OPT)
    if constexpr (N == 2048 && HC == 4 && LR == 256) {
        if (hc_q8_sm120_q4_opt() || hc_q8_fast_mode() > 0 || hc_q8_up_fast_mode() > 0 ||
            hc_soa128_lookup(a[0].q8_down) != 0 || hc_soa128_lookup(a[0].q8_up) != 0)
            return false;
    }
#endif
    constexpr size_t kExactNeedPerTok =
        (size_t) Q8_NKC * PR + (size_t) Q8_NKC + (size_t) HC + (size_t) (LR / 32) + (size_t) (LR / 4) + 16u;
    if constexpr (kExactNeedPerTok > (size_t) D) return false;

    const bool apply = a[0].apply;
    const bool has_inj = (a[0].q8_inject != nullptr || a[0].w_inject != nullptr) && a[0].inject_out != nullptr;
    const bool want_q8 = a[0].q8_mixed != nullptr;
    constexpr size_t kQ8RowBytes = (size_t) (N / 32) * 36u;
    for (int t = 0; t < n_tok; ++t) {
        if (a[t].apply != apply || a[t].q8_down != a[0].q8_down || a[t].q8_up != a[0].q8_up ||
            a[t].w_norm != a[0].w_norm || a[t].eps != a[0].eps ||
            a[t].q8_inject != a[0].q8_inject || a[t].w_inject != a[0].w_inject) return false;
        if (a[t].R != a[0].R + (size_t) t * D || a[t].mixed != a[0].mixed + (size_t) t * N ||
            a[t].lo != a[0].lo + (size_t) t * LR || a[t].rs != a[0].rs + (size_t) t * HC) return false;
        if (apply && (a[t].R_out != a[0].R_out + (size_t) t * D ||
                      a[t].bo_prev != a[0].bo_prev + (size_t) t * N ||
                      a[t].inj_prev != a[0].inj_prev + (size_t) t * HC)) return false;
        if (has_inj && a[t].inject_out != a[0].inject_out + (size_t) t * HC) return false;
        if (want_q8 && a[t].q8_mixed != a[0].q8_mixed + (size_t) t * kQ8RowBytes) return false;
        if (!want_q8 && a[t].q8_mixed != nullptr) return false;
    }

    int dev = 0;
    float* u_buf = nullptr;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
        if (g_wide_gr_scr[dev].u_buf == nullptr) {
            cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing((cudaStream_t) stream, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone)
                wide_gr_ensure_scratch(dev);
        }
        u_buf = g_wide_gr_scr[dev].u_buf;
    } else {
        (void) cudaGetLastError();
    }

    auto align4 = [](size_t n) -> size_t { return (n + 3u) & ~size_t(3u); };
    const bool use_xn_prepass = (u_buf != nullptr) && (n_tok <= (STRATA_VERIFY_MAX_T > kFusedGrWideT ? STRATA_VERIFY_MAX_T : kFusedGrWideT));
    float* part = use_xn_prepass ? u_buf : xn_scratch;
    float* ssg = part + align4((size_t) n_tok * Q8_NKC * PR);
    float* mid_rs = ssg + align4((size_t) n_tok * Q8_NKC);
    float* mid_lod = mid_rs + align4((size_t) n_tok * HC);
    int8_t* mid_loq = reinterpret_cast<int8_t*>(mid_lod + align4((size_t) n_tok * (LR / 32)));

    GrWideExactArgs wa{};
    wa.R = a[0].R; wa.R_out = a[0].R_out; wa.bo_prev = a[0].bo_prev; wa.inj_prev = a[0].inj_prev;
    wa.w_norm = a[0].w_norm; wa.q8_down = a[0].q8_down; wa.q8_up = a[0].q8_up;
    wa.q8_inject = a[0].q8_inject; wa.w_inject = a[0].w_inject;
    wa.lo = a[0].lo; wa.rs = a[0].rs; wa.inject_out = a[0].inject_out;
    wa.mixed = a[0].mixed; wa.q8_mixed = a[0].q8_mixed;
    wa.eps = a[0].eps; wa.n_tok = n_tok; wa.apply = apply; wa.has_inj = has_inj; wa.want_q8 = want_q8;

    cudaStream_t st = (cudaStream_t) stream;
    if (use_xn_prepass) {
        gr_wide_exact_norm_kernel<<<dim3((unsigned) Q8_NKC, (unsigned) n_tok), THREADS, 0, st>>>(wa, xn_scratch, ssg);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, stream);
        const dim3 gd((unsigned) (LR / WARPS + 1), (unsigned) Q8_NKC, (unsigned) ((n_tok + 31) / 32));
        gr_wide_exact_down_xn_kernel<<<gd, THREADS, 0, st>>>(wa, xn_scratch, part);
    } else {
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, stream);
        constexpr int kDownRpw = ((LR % (WARPS * 2)) == 0) ? 2 : 1;
        const dim3 gd((unsigned) (LR / (WARPS * kDownRpw) + 1), (unsigned) Q8_NKC, (unsigned) ((n_tok + 15) / 16));
        gr_wide_exact_down_kernel<<<gd, THREADS, 0, st>>>(wa, part, ssg);
    }
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);
    gr_wide_exact_mid_kernel<<<(unsigned) n_tok, THREADS, 0, st>>>(wa, part, ssg, mid_rs, mid_lod, mid_loq);
    const unsigned up_y = (n_tok >= 64) ? 2u : 1u;
    gr_wide_exact_up_kernel<<<dim3((unsigned) UP8_BLOCKS, up_y), THREADS, 0, st>>>(wa, mid_rs, mid_lod, mid_loq);
    if (want_q8) {
        gr_wide_exact_quant_mixed_kernel<<<dim3((unsigned) (N / 256), (unsigned) n_tok), 256, 0, st>>>(
            wa.mixed, reinterpret_cast<WideGrQ81Block*>(wa.q8_mixed), n_tok);
    }
    if (out_q8) *out_q8 = want_q8;
    return true;
}
#endif
}  // namespace

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
// ---- R9700 (gfx1201, wave32) 0-ULP single-pass T = 1..16 exact-FP32 Q8_0 Hyper-Connections ----
// Zero-spill, low-VGPR (<=64 VGPRs, 16 KB LDS -> 24 waves/CU) exact-FP32 single-pass T=1..16 Q8_0 HC.
// Tiles Q8_KC (1024) in 256-float LDS slices (xs[T][256] = <=16 KB) inside the same kc chunk so every
// sum and FMA order matches gr_down_q8_kernel / gr_up_q8_kernel bit-for-bit (0.000000 ULP).
struct GrContigR97 {
    FusedGrArgs a0;
    bool has_inj;
    bool want_q8;
};

__device__ __forceinline__ GrContigR97 gr_advance_tok(GrContigR97 g, int t0) {
    constexpr size_t kQ8RowBytes = (size_t) (N / 32) * 36u;
    g.a0.R     += (size_t) t0 * D;
    g.a0.mixed += (size_t) t0 * N;
    g.a0.lo    += (size_t) t0 * LR;
    g.a0.rs    += (size_t) t0 * HC;
    if (g.a0.apply) {
        g.a0.R_out    += (size_t) t0 * D;
        g.a0.bo_prev  += (size_t) t0 * N;
        g.a0.inj_prev += (size_t) t0 * HC;
    }
    if (g.has_inj && g.a0.inject_out != nullptr) g.a0.inject_out += (size_t) t0 * HC;
    if (g.want_q8 && g.a0.q8_mixed != nullptr)
        g.a0.q8_mixed = reinterpret_cast<uint8_t*>(g.a0.q8_mixed) + (size_t) t0 * kQ8RowBytes;
    return g;
}
// The kernels below are for the Qwen4 q4_lite geometry only. In any other geometry (Flash-Next default build,
// HY4, ...) fused_gr_q8_r97_exact returns false before any launch, so they still compile there but never run.
constexpr bool kR97GrGeom = (N == 2048 && HC == 4 && LR == 256);

__device__ __forceinline__ uint32_t gr_r97_ld32_u(const uint8_t* p) {
    uint32_t v;
    __builtin_memcpy(&v, p, 4);
    return v;
}

template <int K0, int T, int KTILE>
__device__ __forceinline__ void gr_r97_fma4_lds(float* __restrict__ acc, float4 w,
                                                const float (&xs)[T][KTILE], int v_tile) {
    auto one = [&](int k, float& a) {
        const float4 x = *reinterpret_cast<const float4*>(&xs[k][v_tile]);
        a = fmaf(w.x, x.x, a); a = fmaf(w.y, x.y, a);
        a = fmaf(w.z, x.z, a); a = fmaf(w.w, x.w, a);
    };
    if constexpr (K0 + 0 < T) one(K0 + 0, acc[K0 + 0]);
    if constexpr (K0 + 1 < T) one(K0 + 1, acc[K0 + 1]);
    if constexpr (K0 + 2 < T) one(K0 + 2, acc[K0 + 2]);
    if constexpr (K0 + 3 < T) one(K0 + 3, acc[K0 + 3]);
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (K0 + 0 < T) asm volatile("" : "+v"(acc[K0 + 0]));
    if constexpr (K0 + 1 < T) asm volatile("" : "+v"(acc[K0 + 1]));
    if constexpr (K0 + 2 < T) asm volatile("" : "+v"(acc[K0 + 2]));
    if constexpr (K0 + 3 < T) asm volatile("" : "+v"(acc[K0 + 3]));
#endif
}

template <int K0, int T>
__device__ __forceinline__ void gr_r97_up_fma4(float* __restrict__ acc, const float4* __restrict__ w,
                                               const float (&lo)[T][LR], int lane) {
    auto one = [&](int k, float& a) {
#pragma unroll
        for (int s = 0; s < Q8_UPS; ++s) {
            const int v = 4 * lane + 128 * s;
            if (v < LR) {
                const float4 x = *reinterpret_cast<const float4*>(&lo[k][v]);
                a = fmaf(w[s].x, x.x, a); a = fmaf(w[s].y, x.y, a);
                a = fmaf(w[s].z, x.z, a); a = fmaf(w[s].w, x.w, a);
            }
        }
    };
    if constexpr (K0 + 0 < T) one(K0 + 0, acc[K0 + 0]);
    if constexpr (K0 + 1 < T) one(K0 + 1, acc[K0 + 1]);
    if constexpr (K0 + 2 < T) one(K0 + 2, acc[K0 + 2]);
    if constexpr (K0 + 3 < T) one(K0 + 3, acc[K0 + 3]);
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (K0 + 0 < T) asm volatile("" : "+v"(acc[K0 + 0]));
    if constexpr (K0 + 1 < T) asm volatile("" : "+v"(acc[K0 + 1]));
    if constexpr (K0 + 2 < T) asm volatile("" : "+v"(acc[K0 + 2]));
    if constexpr (K0 + 3 < T) asm volatile("" : "+v"(acc[K0 + 3]));
#endif
}

template <int K0, int T>
__device__ __forceinline__ void gr_r97_ssp4(float* __restrict__ ssp, const GrContigR97& g,
                                            int c, int col, bool apply) {
    auto one = [&](int k, float& dst) {
        float4 r = *reinterpret_cast<const float4*>(g.a0.R + (size_t) k * D + col);
        if (apply) {
            const float gw = 2.0f * sigmoidf_(g.a0.inj_prev[(size_t) k * HC + c] / (float) HC);
            const float4 b = *reinterpret_cast<const float4*>(g.a0.bo_prev + (size_t) k * N + (col - c * N));
            r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
            r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
        }
        dst += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
    };
    if constexpr (K0 + 0 < T) one(K0 + 0, ssp[K0 + 0]);
    if constexpr (K0 + 1 < T) one(K0 + 1, ssp[K0 + 1]);
    if constexpr (K0 + 2 < T) one(K0 + 2, ssp[K0 + 2]);
    if constexpr (K0 + 3 < T) one(K0 + 3, ssp[K0 + 3]);
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (K0 + 0 < T) asm volatile("" : "+v"(ssp[K0 + 0]));
    if constexpr (K0 + 1 < T) asm volatile("" : "+v"(ssp[K0 + 1]));
    if constexpr (K0 + 2 < T) asm volatile("" : "+v"(ssp[K0 + 2]));
    if constexpr (K0 + 3 < T) asm volatile("" : "+v"(ssp[K0 + 3]));
#endif
}

template <int T, bool WIDE = false>
__global__ void __launch_bounds__(THREADS, 2) gr_down_q8_r97_kernel(GrContigR97 g,
                                                                    float* __restrict__ part,
                                                                    float* __restrict__ ssg_w,
                                                                    int n_chunks = 1) {
    int rg = (int) blockIdx.x;
    if constexpr (WIDE) {
        rg = (int) blockIdx.x / n_chunks;
        const int ch = (int) blockIdx.x - rg * n_chunks;
        const int t0 = ch * 16;
        g = gr_advance_tok(g, t0);
        part  += (size_t) t0 * Q8_NKC * PR;
        ssg_w += (size_t) t0 * Q8_NKC * WARPS;
    } else {
        (void) n_chunks;
    }
    constexpr int P = pow2_ceil(T);
    constexpr int RPW = 2;                   // 2 rows/warp -> 16 rows/CTA -> 17 x 8 = 136 CTAs (~2.1 CTAs/CU, 2x less R+bo+xs traffic!)
    constexpr int RG_ = LR / (WARPS * RPW);  // 256 / 16 = 16 (+ 1 inj = 17)
    constexpr int KTILE = 256;               // 256 floats/tile -> xs[16][256] = 16 KB LDS (fits 3 CTAs/CU!)
    constexpr int NTILES = Q8_KC / KTILE;    // 1024 / 256 = 4 tiles per kc chunk
    static_assert(!kR97GrGeom || (Q8_KC % KTILE == 0 && (KTILE / 4) <= THREADS), "r97 down tile geometry");
    __shared__ __align__(16) float xs[T][KTILE];

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int kc = blockIdx.y, c = kc / Q8_CPS;
    const bool inj = rg == RG_;
    const bool inj_bf16 = inj && g.a0.q8_inject == nullptr;
    const bool active_r0 = inj ? (g.has_inj && warp < HC) : true;
    const bool active_r1 = !inj;
    const int row0 = inj ? warp : (rg * (WARPS * RPW) + warp);
    const int row1 = row0 + WARPS;
    const uint8_t* wb = inj ? g.a0.q8_inject : g.a0.q8_down;
    const uint8_t* row_base0 = (active_r0 && !inj_bf16)
        ? (wb + (size_t) row0 * (D / 32) * Q8B + (size_t) kc * (Q8_KC / 32) * Q8B) : nullptr;
    const uint8_t* row_base1 = active_r1
        ? (wb + (size_t) row1 * (D / 32) * Q8B + (size_t) kc * (Q8_KC / 32) * Q8B) : nullptr;
    const int sub = lane & 7, bl = lane >> 3;
    const int tk = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(tk) && tk < T;
    const bool apply = g.a0.apply;

    float acc0[P], acc1[P];
#pragma unroll
    for (int k = 0; k < P; ++k) { acc0[k] = 0.0f; acc1[k] = 0.0f; }

#pragma unroll 1
    for (int ti = 0; ti < NTILES; ++ti) {
        const int base_off = ti * KTILE;
        const int col0 = kc * Q8_KC + base_off;
        for (int idx = t; idx < T * (KTILE / 4); idx += THREADS) {
            const int k = idx / (KTILE / 4);
            const int i4 = idx - k * (KTILE / 4);
            const int col = col0 + 4 * i4;
            const float4 gn = *reinterpret_cast<const float4*>(g.a0.w_norm + col);
            float4 r = *reinterpret_cast<const float4*>(g.a0.R + (size_t) k * D + col);
            if (apply) {
                const float gw = 2.0f * sigmoidf_(g.a0.inj_prev[(size_t) k * HC + c] / (float) HC);
                const float4 b = *reinterpret_cast<const float4*>(g.a0.bo_prev + (size_t) k * N + (col - c * N));
                r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
                r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
            }
            *reinterpret_cast<float4*>(&xs[k][4 * i4]) = make_float4(r.x * gn.x, r.y * gn.y, r.z * gn.z, r.w * gn.w);
        }
        __syncthreads();
        if (active_r0) {
#pragma unroll 1
            for (int s = 0; s < 2; ++s) {
                const int s_glob = ti * 2 + s;
                const int v_tile = 32 * (4 * s + bl) + 4 * sub;
                float4 w0;
                if (inj_bf16) {
                    const uint2 b = *reinterpret_cast<const uint2*>(
                        g.a0.w_inject + (size_t) row0 * D + (size_t) kc * Q8_KC + base_off + v_tile);
                    w0 = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                     __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
                } else {
                    const uint8_t* blk = row_base0 + (4 * s_glob + bl) * Q8B;
                    const uint32_t q = gr_r97_ld32_u(blk + 2 + 4 * sub);
                    w0 = q8_four(q, q8_half(q8_ld16(blk)));
                }
                gr_r97_fma4_lds<0,  T, KTILE>(acc0, w0, xs, v_tile);
                gr_r97_fma4_lds<4,  T, KTILE>(acc0, w0, xs, v_tile);
                gr_r97_fma4_lds<8,  T, KTILE>(acc0, w0, xs, v_tile);
                gr_r97_fma4_lds<12, T, KTILE>(acc0, w0, xs, v_tile);
                if (active_r1) {
                    const uint8_t* blk1 = row_base1 + (4 * s_glob + bl) * Q8B;
                    const uint32_t q1 = gr_r97_ld32_u(blk1 + 2 + 4 * sub);
                    const float4 w1 = q8_four(q1, q8_half(q8_ld16(blk1)));
                    gr_r97_fma4_lds<0,  T, KTILE>(acc1, w1, xs, v_tile);
                    gr_r97_fma4_lds<4,  T, KTILE>(acc1, w1, xs, v_tile);
                    gr_r97_fma4_lds<8,  T, KTILE>(acc1, w1, xs, v_tile);
                    gr_r97_fma4_lds<12, T, KTILE>(acc1, w1, xs, v_tile);
                }
            }
        }
        __syncthreads();
    }

    if (active_r0) {
        const int prow0 = inj ? LR + warp : row0;
        const float v0 = tsum<P>(acc0, lane);
        if (owner) part[((size_t) tk * Q8_NKC + kc) * PR + prow0] = v0;
    }
    if (active_r1) {
        const float v1 = tsum<P>(acc1, lane);
        if (owner) part[((size_t) tk * Q8_NKC + kc) * PR + row1] = v1;
    }

    if (rg == 0) {
        float ssp_self[P];
#pragma unroll
        for (int k = 0; k < P; ++k) ssp_self[k] = 0.0f;
        for (int i = t; i < Q8_KC / 4; i += THREADS) {
            const int col = kc * Q8_KC + 4 * i;
            gr_r97_ssp4<0,  T>(ssp_self, g, c, col, apply);
            gr_r97_ssp4<4,  T>(ssp_self, g, c, col, apply);
            gr_r97_ssp4<8,  T>(ssp_self, g, c, col, apply);
            gr_r97_ssp4<12, T>(ssp_self, g, c, col, apply);
        }
        const float v = tsum<P>(ssp_self, lane);
        if (owner) ssg_w[((size_t) tk * Q8_NKC + kc) * WARPS + warp] = v;
    }
}

template <int T>
__global__ void __launch_bounds__(THREADS) gr_mid_q8_r97_kernel(GrContigR97 g,
                                                                const float* __restrict__ part,
                                                                const float* __restrict__ ssg_w) {
    const int t = threadIdx.x, k = blockIdx.x;
    __shared__ float rsS[HC];
    if (t < HC) {
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < Q8_CPS; ++j) {
            const size_t base = ((size_t) k * Q8_NKC + (size_t) t * Q8_CPS + j) * WARPS;
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < WARPS; ++w) s += ssg_w[base + w];
            ss += s;
        }
        const float r = rsqrtf(ss / (float) N + g.a0.eps);
        rsS[t] = r;
        g.a0.rs[(size_t) k * HC + t] = r;
    }
    __syncthreads();
    for (int r = t; r < PR; r += THREADS) {
        if (r >= LR && !g.has_inj) continue;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
            sum = fmaf(rsS[c], p, sum);
        }
        if (r < LR) {
            const float x = sum / (float) HC;
            g.a0.lo[(size_t) k * LR + r] = x / (1.0f + __expf(-x));
        } else {
            g.a0.inject_out[(size_t) k * HC + (r - LR)] = sum;
        }
    }
}

template <int T, bool WIDE = false>
__global__ void __launch_bounds__(512, 1) gr_up_q8_r97_kernel(GrContigR97 g, int n_chunks = 1) {
    constexpr int P = pow2_ceil(T);
    constexpr int U_THREADS = 512;
    constexpr int U_WARPS = 16;
    constexpr int U_COLS = 32;
    constexpr int RPW_U = HC * U_COLS / U_WARPS;  // 4 * 32 / 16 = 8 rows/warp
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float rsS[T][HC];
    __shared__ float gout[T][HC][U_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    int d_blk = (int) blockIdx.x;
    if constexpr (WIDE) {
        d_blk = (int) blockIdx.x / n_chunks;
        const int ch = (int) blockIdx.x - d_blk * n_chunks;
        g = gr_advance_tok(g, ch * 16);
    } else {
        (void) n_chunks;
    }
    const int d0 = d_blk * U_COLS;
    const int tk = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(tk) && tk < T;
    if (t < T * HC) {
        const int k = t / HC, c = t - k * HC;
        rsS[k][c] = g.a0.rs[(size_t) k * HC + c];
    }
    for (int i = t; i < T * LR; i += U_THREADS) {
        const int k = i / LR, r = i - k * LR;
        lo[k][r] = g.a0.lo[(size_t) k * LR + r];
    }
    __syncthreads();
    const bool apply = g.a0.apply;
#pragma unroll 1
    for (int qq = 0; qq < RPW_U; ++qq) {
        const int r = warp + qq * U_WARPS;
        const int c = r / U_COLS, dd = r - c * U_COLS, idx = c * N + d0 + dd;
        const uint8_t* row = g.a0.q8_up + (size_t) idx * (LR / 32) * Q8B;
        float4 w[Q8_UPS];
#pragma unroll
        for (int s = 0; s < Q8_UPS; ++s) {
            const int v = 4 * lane + 128 * s;
            if (v < LR) {
                const uint8_t* blk = row + (v >> 5) * Q8B;
                const uint32_t q = gr_r97_ld32_u(blk + 2 + (v & 31));
                w[s] = q8_four(q, q8_half(q8_ld16(blk)));
            } else {
                w[s] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        float rv = 0.0f, wn = 0.0f, bo = 0.0f, ip = 0.0f;
        if (owner) {
            rv = g.a0.R[(size_t) tk * D + idx];
            wn = g.a0.w_norm[idx];
            if (apply) {
                bo = g.a0.bo_prev[(size_t) tk * N + d0 + dd];
                ip = g.a0.inj_prev[(size_t) tk * HC + c];
            }
        }
        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;
        gr_r97_up_fma4<0,  T>(acc, w, lo, lane);
        gr_r97_up_fma4<4,  T>(acc, w, lo, lane);
        gr_r97_up_fma4<8,  T>(acc, w, lo, lane);
        gr_r97_up_fma4<12, T>(acc, w, lo, lane);
        const float mine = tsum<P>(acc, lane);
        if (owner) {
            if (apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                g.a0.R_out[(size_t) tk * D + idx] = rv;
            }
            const float x = rv * wn * rsS[tk][c];
            gout[tk][c][dd] = x * sigmoidf_(mine);
        }
    }
    __syncthreads();
    if (warp < T) {
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) sum += gout[warp][c][lane];
        const float xi = sum / (float) HC;
        g.a0.mixed[(size_t) warp * N + d0 + lane] = xi;
        if (g.want_q8) {
            float amax = fabsf(xi), qsum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
            const float d = q8_1_finite(q81_div(amax, 127.0f));
            const int8_t q = q8_1_quant(xi, d, amax);
            GrQ81* y = reinterpret_cast<GrQ81*>(g.a0.q8_mixed) + (size_t) warp * (N / 32) + d_blk;
            y->qs[lane] = q;
            if (lane == 0) y->ds = q8_1_ds(d, qsum);
        }
    }
}

template <int T>
static void launch_gr_q8_r97_t(const GrContigR97& g, float* part, float* ssg_w, cudaStream_t st,
                               unsigned long long* stamp_buf, int stamp_i0) {
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
    gr_down_q8_r97_kernel<T><<<dim3(LR / (WARPS * 2) + 1, Q8_NKC), THREADS, 0, st>>>(g, part, ssg_w);
    gr_mid_q8_r97_kernel<T><<<T, THREADS, 0, st>>>(g, part, ssg_w);
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
    gr_up_q8_r97_kernel<T><<<N / 32, 512, 0, st>>>(g);
}

static bool fused_gr_q8_r97_exact_can_run(const FusedGrArgs* a, int n_tok, void* stream) {
    if constexpr (!kR97GrGeom) {
        (void) a; (void) n_tok; (void) stream;
        return false;
    }
    if (n_tok < 1 || n_tok > kFusedGrWideT || a == nullptr) return false;
    if (a[0].q8_down == nullptr || a[0].q8_up == nullptr || a[0].lo == nullptr) return false;
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
    if (hc_soa128_lookup(a[0].q8_down) != 0 || hc_soa128_lookup(a[0].q8_up) != 0) return false;
#endif
    const bool apply = a[0].apply;
    const bool has_inj = (a[0].q8_inject != nullptr || a[0].w_inject != nullptr) && a[0].inject_out != nullptr;
    const bool want_q8 = a[0].q8_mixed != nullptr;
    constexpr size_t kQ8RowBytes = (size_t) (N / 32) * 36u;
    for (int t = 0; t < n_tok; ++t) {
        if (a[t].apply != apply || a[t].q8_down != a[0].q8_down || a[t].q8_up != a[0].q8_up ||
            a[t].w_norm != a[0].w_norm || a[t].eps != a[0].eps) return false;
        if (a[t].R != a[0].R + (size_t) t * D || a[t].mixed != a[0].mixed + (size_t) t * N ||
            a[t].lo != a[0].lo + (size_t) t * LR || a[t].rs != a[0].rs + (size_t) t * HC) return false;
        if (apply && (a[t].R_out != a[0].R_out + (size_t) t * D ||
                      a[t].bo_prev != a[0].bo_prev + (size_t) t * N ||
                      a[t].inj_prev != a[0].inj_prev + (size_t) t * HC)) return false;
        if (has_inj && a[t].inject_out != a[0].inject_out + (size_t) t * HC) return false;
        if (want_q8 && a[t].q8_mixed != a[0].q8_mixed + (size_t) t * kQ8RowBytes) return false;
        if (!want_q8 && a[t].q8_mixed != nullptr) return false;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    cudaStream_t st = (cudaStream_t) stream;
    if (g_wide_gr_scr[dev].u_buf == nullptr) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone)
            wide_gr_ensure_scratch(dev);
    }
    return g_wide_gr_scr[dev].u_buf != nullptr;
}

static bool fused_gr_q8_r97_exact(const FusedGrArgs* a, int n_tok, void* stream,
                                  unsigned long long* stamp_buf, int stamp_i0, bool* out_q8) {
    if constexpr (!kR97GrGeom) {
        (void) a; (void) n_tok; (void) stream; (void) stamp_buf; (void) stamp_i0; (void) out_q8;
        return false;
    }
    if (n_tok < 1 || n_tok > 16 || a == nullptr) return false;
    if (!fused_gr_q8_r97_exact_can_run(a, n_tok, stream)) return false;
    const bool has_inj = (a[0].q8_inject != nullptr || a[0].w_inject != nullptr) && a[0].inject_out != nullptr;
    const bool want_q8 = a[0].q8_mixed != nullptr;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    cudaStream_t st = (cudaStream_t) stream;
    WideGrScratch& scr = g_wide_gr_scr[dev];
    if (scr.u_buf == nullptr) return false;
    // u_buf holds kFusedGrWideT * D = 524,288 floats; part (16 * Q8_NKC * PR = 66,560) + ssg_w (16 * Q8_NKC * WARPS = 2,048) fits easily.
    float* part = scr.u_buf;
    float* ssg_w = scr.u_buf + (size_t) 16 * Q8_NKC * PR;
    GrContigR97 g{a[0], has_inj, want_q8};
    switch (n_tok) {
        case 1:  launch_gr_q8_r97_t<1> (g, part, ssg_w, st, stamp_buf, stamp_i0); break;
        case 2:  launch_gr_q8_r97_t<2> (g, part, ssg_w, st, stamp_buf, stamp_i0); break;
        case 3:  launch_gr_q8_r97_t<3> (g, part, ssg_w, st, stamp_buf, stamp_i0); break;
        case 4:  launch_gr_q8_r97_t<4> (g, part, ssg_w, st, stamp_buf, stamp_i0); break;
        case 5:  launch_gr_q8_r97_t<5> (g, part, ssg_w, st, stamp_buf, stamp_i0); break;
        case 6:  launch_gr_q8_r97_t<6> (g, part, ssg_w, st, stamp_buf, stamp_i0); break;
        case 7:  launch_gr_q8_r97_t<7> (g, part, ssg_w, st, stamp_buf, stamp_i0); break;
        case 8:  launch_gr_q8_r97_t<8> (g, part, ssg_w, st, stamp_buf, stamp_i0); break;
        case 9:  launch_gr_q8_r97_t<9> (g, part, ssg_w, st, stamp_buf, stamp_i0); break;
        case 10: launch_gr_q8_r97_t<10>(g, part, ssg_w, st, stamp_buf, stamp_i0); break;
        case 11: launch_gr_q8_r97_t<11>(g, part, ssg_w, st, stamp_buf, stamp_i0); break;
        case 12: launch_gr_q8_r97_t<12>(g, part, ssg_w, st, stamp_buf, stamp_i0); break;
        case 13: launch_gr_q8_r97_t<13>(g, part, ssg_w, st, stamp_buf, stamp_i0); break;
        case 14: launch_gr_q8_r97_t<14>(g, part, ssg_w, st, stamp_buf, stamp_i0); break;
        case 15: launch_gr_q8_r97_t<15>(g, part, ssg_w, st, stamp_buf, stamp_i0); break;
        case 16: launch_gr_q8_r97_t<16>(g, part, ssg_w, st, stamp_buf, stamp_i0); break;
        default: return false;
    }
    if (out_q8) *out_q8 = want_q8;
    return true;
}

static bool fused_gr_q8_r97_exact_wide(const FusedGrArgs* a, int n_tok, void* stream,
                                       unsigned long long* stamp_buf, int stamp_i0, bool* out_q8) {
    if constexpr (!kR97GrGeom) {
        (void) a; (void) n_tok; (void) stream; (void) stamp_buf; (void) stamp_i0; (void) out_q8;
        return false;
    }
    if (n_tok <= 16 || n_tok > kFusedGrWideT || a == nullptr) return false;
    if (!fused_gr_q8_r97_exact_can_run(a, n_tok, stream)) return false;
    const bool has_inj = (a[0].q8_inject != nullptr || a[0].w_inject != nullptr) && a[0].inject_out != nullptr;
    const bool want_q8 = a[0].q8_mixed != nullptr;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    cudaStream_t st = (cudaStream_t) stream;
    WideGrScratch& scr = g_wide_gr_scr[dev];
    if (scr.u_buf == nullptr) return false;
    const int n_chunks = n_tok / 16;
    const int T_full = n_chunks * 16;
    const int rem = n_tok - T_full;
    float* part  = scr.u_buf;
    float* ssg_w = scr.u_buf + (size_t) T_full * Q8_NKC * PR;
    GrContigR97 g{a[0], has_inj, want_q8};
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
    gr_down_q8_r97_kernel<16, true><<<dim3((unsigned) ((LR / (WARPS * 2) + 1) * n_chunks), (unsigned) Q8_NKC), THREADS, 0, st>>>(g, part, ssg_w, n_chunks);
    gr_mid_q8_r97_kernel<16><<<(unsigned) T_full, THREADS, 0, st>>>(g, part, ssg_w);
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
    gr_up_q8_r97_kernel<16, true><<<(unsigned) ((N / 32) * n_chunks), 512, 0, st>>>(g, n_chunks);
    if (rem > 0) {
        bool q8_rem = false;
        if (!fused_gr_q8_r97_exact(a + T_full, rem, stream, nullptr, 0, &q8_rem)) return false;
    }
    if (out_q8) *out_q8 = want_q8;
    return cudaGetLastError() == cudaSuccess;
}
#endif

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
// ---- R9700 (gfx1201) 4-kernel fused INT8 WMMA Hyper-Connections (T = 4..16, !EXACT) ----
// Cuts 80 HC ops from 5.25 ms -> ~1.0-1.2 ms:
//   1. gr_norm_q8_r97_kernel:       R+apply -> R_out + rs + xn_f32 + xn_q8 in 1 pass (64 CTAs)
//   2. gr_down_inj_wmma_r97_kernel: wmma_i32_16x16x16_iu8 over q8_down+q8_inject (136 CTAs, split_k=8)
//   3. gr_silu_q8_r97_kernel:       split_k reduce + SiLU + lo_q8 + inject_out (T CTAs)
//   4. gr_up_mix_wmma_r97_kernel:   wmma_i32_16x16x16_iu8 over q8_up + xn*sigmoid + mixed + q8_mixed (64 CTAs, 0 u_buf!)
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
#define R97_GR_HAS_WMMA 1
using gr_i8x8_t  = int __attribute__((ext_vector_type(2)));
using gr_i32x8_t = int __attribute__((ext_vector_type(8)));
__device__ __forceinline__ gr_i32x8_t gr_wmma_s8(gr_i8x8_t a, gr_i8x8_t b, gr_i32x8_t c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
}
using gr_f16x8_t = _Float16 __attribute__((ext_vector_type(8)));
using gr_f32x8_t = float    __attribute__((ext_vector_type(8)));
__device__ __forceinline__ gr_f32x8_t gr_wmma_f16(gr_f16x8_t a, gr_f16x8_t b, gr_f32x8_t c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}
__device__ __forceinline__ gr_f16x8_t gr_i8x8_to_f16x8(uint2 u) {
    const int8_t* p = reinterpret_cast<const int8_t*>(&u);
    gr_f16x8_t r;
#pragma unroll
    for (int i = 0; i < 8; ++i) r[i] = (_Float16) (int) p[i];
    return r;
}
#else
#define R97_GR_HAS_WMMA 0
#endif

__device__ __forceinline__ uint2 gr_ld64_u(const uint8_t* p) {
    uint2 v;
    __builtin_memcpy(&v, p, 8);
    return v;
}

__global__ void __launch_bounds__(256) gr_norm_q8_r97_kernel(
    GrContigR97 g, float* __restrict__ xn_f32, WideGrQ81Block* __restrict__ xn_q8) {
    constexpr int NB_N = N / 32;  // 64 blocks per stream
    const int c = (int) blockIdx.x;
    const int k = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool apply = g.a0.apply;
    const float gw = apply ? (2.0f * sigmoidf_(g.a0.inj_prev[(size_t) k * HC + c] / (float) HC)) : 0.0f;

    float rv[8];
    float ss = 0.0f;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const int b = warp * 8 + q;
        const int col = b * 32 + lane;
        const int idx = c * N + col;
        float r = g.a0.R[(size_t) k * D + idx];
        if (apply) {
            r = fmaf(g.a0.bo_prev[(size_t) k * N + col], gw, r);
            g.a0.R_out[(size_t) k * D + idx] = r;
        }
        rv[q] = r;
        ss = fmaf(r, r, ss);
    }
    ss = warp_sum(ss);
    __shared__ float wred[8];
    if (lane == 0) wred[warp] = ss;
    __syncthreads();
    const float tot = wred[0] + wred[1] + wred[2] + wred[3] + wred[4] + wred[5] + wred[6] + wred[7];
    const float rs = rsqrtf(tot / (float) N + g.a0.eps);
    if (tid == 0) g.a0.rs[(size_t) k * HC + c] = rs;

#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const int b = warp * 8 + q;
        const int col = b * 32 + lane;
        const int idx = c * N + col;
        const float xi = rv[q] * g.a0.w_norm[idx] * rs;
        xn_f32[(size_t) k * D + idx] = xi;
        float amax = fabsf(xi), qsum = xi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
        const float d = q8_1_finite(q81_div(amax, 127.0f));
        const int8_t qq = q8_1_quant(xi, d, amax);
        WideGrQ81Block& dst = xn_q8[(size_t) k * (D / 32) + (size_t) c * NB_N + b];
        dst.qs[lane] = qq;
        if (lane == 0) dst.ds = q8_1_ds(d, qsum);
    }
}

// Intra-CTA 4-way sub-block K-split down+inj WMMA: dim3(LR/16 + has_inj, 8) = 136 CTAs x 128 threads.
// Only 4.7 KB LDS (4x smaller than 2D!), 4x L0 cache-line sharing across all 4 waves, native global_load_b64, ks=0..7!
__global__ void __launch_bounds__(128, 4) gr_down_inj_wmma_r97_kernel(
    GrContigR97 g, const WideGrQ81Block* __restrict__ xn_q8, float* __restrict__ down_part, int n_tok) {
#if R97_GR_HAS_WMMA
    constexpr int kPad = 264;
    __shared__ union {
        struct {
            __align__(8) int8_t s_xq[16][kPad];  // 4,224 B shared by all 4 waves!
            float s_xd[16][8];                   //   512 B
        } x;
        float s_red[4][16][16];                  // 4,096 B -> 4.7 KB total LDS!
    } u_gr;

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int ks   = (int) blockIdx.y;  // 0..7 (each ks owns 1024 K-elems = 4 chunks of 256)
    const bool is_inj = ((int) blockIdx.x == (LR / 16));
    const int row0 = is_inj ? 0 : ((int) blockIdx.x * 16);
    const int r_my = row0 + l16;
    const bool r_ok = is_inj ? (l16 < HC) : (r_my < LR);
    const uint8_t* wbase = is_inj ? g.a0.q8_inject : g.a0.q8_down;
    constexpr int NB_D = D / 32;  // 256 blocks/row
    const uint8_t* w_my = r_ok ? (wbase + (size_t) r_my * NB_D * 34u) : nullptr;

    const int tk = tid >> 3;
    const int b_ld = tid & 7;
    if (tk >= n_tok) {
        u_gr.x.s_xd[tk][b_ld] = 0.0f;
        uint2* d2 = reinterpret_cast<uint2*>(&u_gr.x.s_xq[tk][b_ld * 32]);
        d2[0] = make_uint2(0u, 0u); d2[1] = make_uint2(0u, 0u);
        d2[2] = make_uint2(0u, 0u); d2[3] = make_uint2(0u, 0u);
    }

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int c4 = 0; c4 < 4; ++c4) {
        const int kb0 = (ks * 4 + c4) * 8;
        if (tk < n_tok) {
            const WideGrQ81Block& xb = xn_q8[(size_t) tk * NB_D + (kb0 + b_ld)];
            u_gr.x.s_xd[tk][b_ld] = __low2float(xb.ds);
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
            uint2* d2 = reinterpret_cast<uint2*>(&u_gr.x.s_xq[tk][b_ld * 32]);
            d2[0] = make_uint2(s32[0], s32[1]); d2[1] = make_uint2(s32[2], s32[3]);
            d2[2] = make_uint2(s32[4], s32[5]); d2[3] = make_uint2(s32[6], s32[7]);
        }
        __syncthreads();
#pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
            const int b = wave * 2 + bi;
            const uint8_t* blk = r_ok ? (w_my + (size_t) (kb0 + b) * 34u) : nullptr;
            const float dw_my = r_ok ? q8_half(q8_ld16(blk)) : 0.0f;
            const uint2 a0 = r_ok ? gr_ld64_u(blk + 2 + hi * 8) : make_uint2(0u, 0u);
            const uint2 a1 = r_ok ? gr_ld64_u(blk + 18 + hi * 8) : make_uint2(0u, 0u);
            const int2 bv0 = *reinterpret_cast<const int2*>(&u_gr.x.s_xq[l16][b * 32 + hi * 8]);
            const int2 bv1 = *reinterpret_cast<const int2*>(&u_gr.x.s_xq[l16][b * 32 + 16 + hi * 8]);
            gr_i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
            dot = gr_wmma_s8(gr_i8x8_t{(int) a0.x, (int) a0.y}, gr_i8x8_t{bv0.x, bv0.y}, dot);
            dot = gr_wmma_s8(gr_i8x8_t{(int) a1.x, (int) a1.y}, gr_i8x8_t{bv1.x, bv1.y}, dot);
            const float dx = u_gr.x.s_xd[l16][b];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float dw = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
                acc[k] = fmaf(dw * dx, (float) dot[k], acc[k]);
            }
        }
        __syncthreads();
    }

    if (l16 < n_tok) {
#pragma unroll
        for (int k = 0; k < 8; ++k) u_gr.s_red[wave][l16][hi * 8 + k] = acc[k];
    }
    __syncthreads();
    const int n_valid = is_inj ? HC : 16;
    for (int idx = tid; idx < n_tok * n_valid; idx += 128) {
        const int tki = idx / n_valid;
        const int rr = idx - tki * n_valid;
        const float sum = (u_gr.s_red[0][tki][rr] + u_gr.s_red[1][tki][rr]) +
                          (u_gr.s_red[2][tki][rr] + u_gr.s_red[3][tki][rr]);
        const int prow = is_inj ? (LR + rr) : (row0 + rr);
        down_part[((size_t) ks * (size_t) n_tok + (size_t) tki) * (size_t) PR + prow] = sum;
    }
#else
    (void) g; (void) xn_q8; (void) down_part; (void) n_tok;
#endif
}

__global__ void __launch_bounds__(256) gr_silu_q8_r97_kernel(
    GrContigR97 g, const float* __restrict__ down_part, WideGrQ81Block* __restrict__ lo_q8, int n_tok) {
    const int tk = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    // tid = 0..255 maps 1-to-1 to LR = 256!
    float raw = 0.0f;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks)
        raw += down_part[((size_t) ks * (size_t) n_tok + (size_t) tk) * (size_t) PR + tid];
    const float x = raw / (float) HC;
    const float v = x / (1.0f + __expf(-x));
    g.a0.lo[(size_t) tk * LR + tid] = v;
    float amax = fabsf(v), qsum = v;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
    const float d = q8_1_finite(q81_div(amax, 127.0f));
    const int8_t qq = q8_1_quant(v, d, amax);
    WideGrQ81Block& dst = lo_q8[(size_t) tk * (LR / 32) + warp];
    dst.qs[lane] = qq;
    if (lane == 0) dst.ds = q8_1_ds(d, qsum);

    if (g.has_inj && tid < HC) {
        float tot = 0.0f;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks)
            tot += down_part[((size_t) ks * (size_t) n_tok + (size_t) tk) * (size_t) PR + LR + tid];
        g.a0.inject_out[(size_t) tk * HC + tid] = tot;
    }
}

__global__ void __launch_bounds__(256) gr_up_mix_wmma_r97_kernel(
    GrContigR97 g, const WideGrQ81Block* __restrict__ lo_q8, const float* __restrict__ xn_f32, int n_tok) {
#if R97_GR_HAS_WMMA
    constexpr int kPad = 264;
    __shared__ union {
        struct {
            __align__(8) int8_t s_xq[16][kPad];      // 4,224 B
            float s_xd[16][8];                       //   512 B
        } x;
        float gout[16][HC][32];                      // 8,192 B -> ONLY 8.2 KB total LDS!
    } u_up;

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;   // 0..7: c = wave >> 1 (0..3), half = wave & 1 (0..1 -> cols 0..15 / 16..31)
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int d0   = (int) blockIdx.x * 32;

    for (int idx = tid; idx < 16 * 8; idx += 256) {
        const int tk = idx >> 3;
        const int b  = idx & 7;
        if (tk < n_tok) {
            const WideGrQ81Block& xb = lo_q8[(size_t) tk * 8 + b];
            u_up.x.s_xd[tk][b] = __low2float(xb.ds);
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
            uint2* d2 = reinterpret_cast<uint2*>(&u_up.x.s_xq[tk][b * 32]);
            d2[0] = make_uint2(s32[0], s32[1]);
            d2[1] = make_uint2(s32[2], s32[3]);
            d2[2] = make_uint2(s32[4], s32[5]);
            d2[3] = make_uint2(s32[6], s32[7]);
        } else {
            u_up.x.s_xd[tk][b] = 0.0f;
            uint2* d2 = reinterpret_cast<uint2*>(&u_up.x.s_xq[tk][b * 32]);
            d2[0] = make_uint2(0u, 0u); d2[1] = make_uint2(0u, 0u);
            d2[2] = make_uint2(0u, 0u); d2[3] = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    const int c = wave >> 1;
    const int half_col = (wave & 1) * 16;
    const int row_my = c * N + d0 + half_col + l16;
    const uint8_t* w_my = g.a0.q8_up + (size_t) row_my * 8u * 34u;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int b = 0; b < 8; ++b) {
        const uint8_t* blk = w_my + (size_t) b * 34u;
        const float dw_my = q8_half(q8_ld16(blk));
        const uint2 a0 = gr_ld64_u(blk + 2 + hi * 8);
        const uint2 a1 = gr_ld64_u(blk + 18 + hi * 8);
        const int2 bv0 = *reinterpret_cast<const int2*>(&u_up.x.s_xq[l16][b * 32 + hi * 8]);
        const int2 bv1 = *reinterpret_cast<const int2*>(&u_up.x.s_xq[l16][b * 32 + 16 + hi * 8]);
        gr_i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
        dot = gr_wmma_s8(gr_i8x8_t{(int) a0.x, (int) a0.y}, gr_i8x8_t{bv0.x, bv0.y}, dot);
        dot = gr_wmma_s8(gr_i8x8_t{(int) a1.x, (int) a1.y}, gr_i8x8_t{bv1.x, bv1.y}, dot);
        const float dx = u_up.x.s_xd[l16][b];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float dw = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
            acc[k] = fmaf(dw * dx, (float) dot[k], acc[k]);
        }
    }
    __syncthreads();
    if (l16 < n_tok) {
        const float* xrow = xn_f32 + (size_t) l16 * D + c * N + d0 + half_col + hi * 8;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            u_up.gout[l16][c][half_col + hi * 8 + k] = xrow[k] * sigmoidf_(acc[k]);
        }
    }
    __syncthreads();
    for (int tk = wave; tk < n_tok; tk += 8) {
        float sum = 0.0f;
#pragma unroll
        for (int sc = 0; sc < HC; ++sc) sum += u_up.gout[tk][sc][lane];
        const float xi = sum / (float) HC;
        g.a0.mixed[(size_t) tk * N + d0 + lane] = xi;
        if (g.want_q8) {
            float amax = fabsf(xi), qsum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
            const float d = q8_1_finite(q81_div(amax, 127.0f));
            const int8_t qq = q8_1_quant(xi, d, amax);
            GrQ81* y = reinterpret_cast<GrQ81*>(g.a0.q8_mixed) + (size_t) tk * (N / 32) + blockIdx.x;
            y->qs[lane] = qq;
            if (lane == 0) y->ds = q8_1_ds(d, qsum);
        }
    }
#else
    (void) g; (void) lo_q8; (void) xn_f32; (void) n_tok;
#endif
}

// ---- R9700 (gfx1201) 2-way FP16-split HC WMMA (22-bit mantissa ~2e-7, 0 INT8 act quantization error!) ----
__global__ void __launch_bounds__(256) gr_norm_f32_r97_kernel(
    GrContigR97 g, float* __restrict__ xn_f32) {
    const int c = (int) blockIdx.x;
    const int k = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool apply = g.a0.apply;
    const float gw = apply ? (2.0f * sigmoidf_(g.a0.inj_prev[(size_t) k * HC + c] / (float) HC)) : 0.0f;

    float rv[8];
    float ss = 0.0f;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const int b = warp * 8 + q;
        const int col = b * 32 + lane;
        const int idx = c * N + col;
        float r = g.a0.R[(size_t) k * D + idx];
        if (apply) {
            r = fmaf(g.a0.bo_prev[(size_t) k * N + col], gw, r);
            g.a0.R_out[(size_t) k * D + idx] = r;
        }
        rv[q] = r;
        ss = fmaf(r, r, ss);
    }
    ss = warp_sum(ss);
    __shared__ float wred[8];
    if (lane == 0) wred[warp] = ss;
    __syncthreads();
    const float tot = wred[0] + wred[1] + wred[2] + wred[3] + wred[4] + wred[5] + wred[6] + wred[7];
    const float rs = rsqrtf(tot / (float) N + g.a0.eps);
    if (tid == 0) g.a0.rs[(size_t) k * HC + c] = rs;

#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const int b = warp * 8 + q;
        const int col = b * 32 + lane;
        const int idx = c * N + col;
        xn_f32[(size_t) k * D + idx] = rv[q] * g.a0.w_norm[idx] * rs;
    }
}

__global__ void __launch_bounds__(128, 4) gr_down_inj_f16x2_wmma_r97_kernel(
    GrContigR97 g, const float* __restrict__ xn_f32, float* __restrict__ down_part, int n_tok) {
#if R97_GR_HAS_WMMA
    constexpr int kPad = 136;
    __shared__ union {
        struct {
            __align__(16) _Float16 s_hi[16][kPad];   // 4,352 B
            __align__(16) _Float16 s_lo[16][kPad];   // 4,352 B -> 8.7 KB LDS (6 CTAs/CU!)
        } x;
        float s_red[4][16][16];
    } u_gr;

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int ks   = (int) blockIdx.y;
    const bool is_inj = ((int) blockIdx.x == (LR / 16));
    const int row0 = is_inj ? 0 : ((int) blockIdx.x * 16);
    const int r_my = row0 + l16;
    const bool r_ok = is_inj ? (l16 < HC) : (r_my < LR);
    const uint8_t* wbase = is_inj ? g.a0.q8_inject : g.a0.q8_down;
    constexpr int NB_D = D / 32;
    const uint8_t* w_my = r_ok ? (wbase + (size_t) r_my * NB_D * 34u) : nullptr;

    for (int idx = tid; idx < 16 * 16; idx += 128) {
        const int tk = idx >> 4;
        const int c8 = idx & 15;
        if (tk >= n_tok) {
            *reinterpret_cast<uint4*>(&u_gr.x.s_hi[tk][c8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&u_gr.x.s_lo[tk][c8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int c8 = 0; c8 < 8; ++c8) {
        const int kb0 = (ks * 8 + c8) * 4;
        const int col0 = kb0 * 32;
        for (int idx = tid; idx < n_tok * 32; idx += 128) {
            const int tk = idx >> 5;
            const int i4 = idx & 31;
            const float4 v = *reinterpret_cast<const float4*>(xn_f32 + (size_t) tk * D + col0 + i4 * 4);
            const _Float16 h0 = (_Float16) v.x, h1 = (_Float16) v.y, h2 = (_Float16) v.z, h3 = (_Float16) v.w;
            u_gr.x.s_hi[tk][i4 * 4 + 0] = h0; u_gr.x.s_lo[tk][i4 * 4 + 0] = (_Float16) (v.x - (float) h0);
            u_gr.x.s_hi[tk][i4 * 4 + 1] = h1; u_gr.x.s_lo[tk][i4 * 4 + 1] = (_Float16) (v.y - (float) h1);
            u_gr.x.s_hi[tk][i4 * 4 + 2] = h2; u_gr.x.s_lo[tk][i4 * 4 + 2] = (_Float16) (v.z - (float) h2);
            u_gr.x.s_hi[tk][i4 * 4 + 3] = h3; u_gr.x.s_lo[tk][i4 * 4 + 3] = (_Float16) (v.w - (float) h3);
        }
        __syncthreads();
        const int b = wave;
        const uint8_t* blk = r_ok ? (w_my + (size_t) (kb0 + b) * 34u) : nullptr;
        const float dw_my = r_ok ? q8_half(q8_ld16(blk)) : 0.0f;
        const gr_f16x8_t a0 = gr_i8x8_to_f16x8(r_ok ? gr_ld64_u(blk + 2 + hi * 8) : make_uint2(0u, 0u));
        const gr_f16x8_t a1 = gr_i8x8_to_f16x8(r_ok ? gr_ld64_u(blk + 18 + hi * 8) : make_uint2(0u, 0u));
        const gr_f16x8_t b0_lo = *reinterpret_cast<const gr_f16x8_t*>(&u_gr.x.s_lo[l16][b * 32 + hi * 8]);
        const gr_f16x8_t b1_lo = *reinterpret_cast<const gr_f16x8_t*>(&u_gr.x.s_lo[l16][b * 32 + 16 + hi * 8]);
        const gr_f16x8_t b0_hi = *reinterpret_cast<const gr_f16x8_t*>(&u_gr.x.s_hi[l16][b * 32 + hi * 8]);
        const gr_f16x8_t b1_hi = *reinterpret_cast<const gr_f16x8_t*>(&u_gr.x.s_hi[l16][b * 32 + 16 + hi * 8]);
        gr_f32x8_t dot = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        dot = gr_wmma_f16(a0, b0_lo, dot);
        dot = gr_wmma_f16(a1, b1_lo, dot);
        dot = gr_wmma_f16(a0, b0_hi, dot);
        dot = gr_wmma_f16(a1, b1_hi, dot);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float dw = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
            acc[k] = fmaf(dw, dot[k], acc[k]);
        }
        __syncthreads();
    }

    if (l16 < n_tok) {
#pragma unroll
        for (int k = 0; k < 8; ++k) u_gr.s_red[wave][l16][hi * 8 + k] = acc[k];
    }
    __syncthreads();
    const int n_valid = is_inj ? HC : 16;
    for (int idx = tid; idx < n_tok * n_valid; idx += 128) {
        const int tki = idx / n_valid;
        const int rr = idx - tki * n_valid;
        const float sum = (u_gr.s_red[0][tki][rr] + u_gr.s_red[1][tki][rr]) +
                          (u_gr.s_red[2][tki][rr] + u_gr.s_red[3][tki][rr]);
        const int prow = is_inj ? (LR + rr) : (row0 + rr);
        down_part[((size_t) ks * (size_t) n_tok + (size_t) tki) * (size_t) PR + prow] = sum;
    }
#else
    (void) g; (void) xn_f32; (void) down_part; (void) n_tok;
#endif
}

__global__ void __launch_bounds__(256) gr_silu_f32_r97_kernel(
    GrContigR97 g, const float* __restrict__ down_part, int n_tok) {
    const int tk = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    float raw = 0.0f;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks)
        raw += down_part[((size_t) ks * (size_t) n_tok + (size_t) tk) * (size_t) PR + tid];
    const float x = raw / (float) HC;
    g.a0.lo[(size_t) tk * LR + tid] = x / (1.0f + __expf(-x));
    if (g.has_inj && tid < HC) {
        float tot = 0.0f;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks)
            tot += down_part[((size_t) ks * (size_t) n_tok + (size_t) tk) * (size_t) PR + LR + tid];
        g.a0.inject_out[(size_t) tk * HC + tid] = tot;
    }
}

__global__ void __launch_bounds__(256, 2) gr_up_mix_f16x2_wmma_r97_kernel(
    GrContigR97 g, const float* __restrict__ xn_f32, int n_tok) {
#if R97_GR_HAS_WMMA
    constexpr int kPad = 264;
    __shared__ union {
        struct {
            __align__(16) _Float16 s_hi[16][kPad];   // 8,448 B
            __align__(16) _Float16 s_lo[16][kPad];   // 8,448 B -> 16.9 KB LDS
        } x;
        float gout[16][HC][32];                      // 8,192 B
    } u_up;

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int d0   = (int) blockIdx.x * 32;

    for (int idx = tid; idx < 16 * 64; idx += 256) {
        const int tk = idx >> 6;
        const int i4 = idx & 63;
        if (tk < n_tok) {
            const float4 v = *reinterpret_cast<const float4*>(g.a0.lo + (size_t) tk * LR + i4 * 4);
            const _Float16 h0 = (_Float16) v.x, h1 = (_Float16) v.y, h2 = (_Float16) v.z, h3 = (_Float16) v.w;
            u_up.x.s_hi[tk][i4 * 4 + 0] = h0; u_up.x.s_lo[tk][i4 * 4 + 0] = (_Float16) (v.x - (float) h0);
            u_up.x.s_hi[tk][i4 * 4 + 1] = h1; u_up.x.s_lo[tk][i4 * 4 + 1] = (_Float16) (v.y - (float) h1);
            u_up.x.s_hi[tk][i4 * 4 + 2] = h2; u_up.x.s_lo[tk][i4 * 4 + 2] = (_Float16) (v.z - (float) h2);
            u_up.x.s_hi[tk][i4 * 4 + 3] = h3; u_up.x.s_lo[tk][i4 * 4 + 3] = (_Float16) (v.w - (float) h3);
        } else {
            *reinterpret_cast<uint2*>(&u_up.x.s_hi[tk][i4 * 4]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&u_up.x.s_lo[tk][i4 * 4]) = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    const int c = wave >> 1;
    const int half_col = (wave & 1) * 16;
    const int row_my = c * N + d0 + half_col + l16;
    const uint8_t* w_my = g.a0.q8_up + (size_t) row_my * 8u * 34u;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int b = 0; b < 8; ++b) {
        const uint8_t* blk = w_my + (size_t) b * 34u;
        const float dw_my = q8_half(q8_ld16(blk));
        const gr_f16x8_t a0 = gr_i8x8_to_f16x8(gr_ld64_u(blk + 2 + hi * 8));
        const gr_f16x8_t a1 = gr_i8x8_to_f16x8(gr_ld64_u(blk + 18 + hi * 8));
        const gr_f16x8_t b0_lo = *reinterpret_cast<const gr_f16x8_t*>(&u_up.x.s_lo[l16][b * 32 + hi * 8]);
        const gr_f16x8_t b1_lo = *reinterpret_cast<const gr_f16x8_t*>(&u_up.x.s_lo[l16][b * 32 + 16 + hi * 8]);
        const gr_f16x8_t b0_hi = *reinterpret_cast<const gr_f16x8_t*>(&u_up.x.s_hi[l16][b * 32 + hi * 8]);
        const gr_f16x8_t b1_hi = *reinterpret_cast<const gr_f16x8_t*>(&u_up.x.s_hi[l16][b * 32 + 16 + hi * 8]);
        gr_f32x8_t dot = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        dot = gr_wmma_f16(a0, b0_lo, dot);
        dot = gr_wmma_f16(a1, b1_lo, dot);
        dot = gr_wmma_f16(a0, b0_hi, dot);
        dot = gr_wmma_f16(a1, b1_hi, dot);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float dw = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
            acc[k] = fmaf(dw, dot[k], acc[k]);
        }
    }
    __syncthreads();
    if (l16 < n_tok) {
        const float* xrow = xn_f32 + (size_t) l16 * D + c * N + d0 + half_col + hi * 8;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            u_up.gout[l16][c][half_col + hi * 8 + k] = xrow[k] * sigmoidf_(acc[k]);
        }
    }
    __syncthreads();
    for (int tk = wave; tk < n_tok; tk += 8) {
        float sum = 0.0f;
#pragma unroll
        for (int sc = 0; sc < HC; ++sc) sum += u_up.gout[tk][sc][lane];
        const float xi = sum / (float) HC;
        g.a0.mixed[(size_t) tk * N + d0 + lane] = xi;
        if (g.want_q8) {
            float amax = fabsf(xi), qsum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
            const float d = q8_1_finite(q81_div(amax, 127.0f));
            const int8_t qq = q8_1_quant(xi, d, amax);
            GrQ81* y = reinterpret_cast<GrQ81*>(g.a0.q8_mixed) + (size_t) tk * (N / 32) + blockIdx.x;
            y->qs[lane] = qq;
            if (lane == 0) y->ds = q8_1_ds(d, qsum);
        }
    }
#else
    (void) g; (void) xn_f32; (void) n_tok;
#endif
}

static bool fused_gr_q8_r97_wmma(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream,
                                 unsigned long long* stamp_buf, int stamp_i0, bool* out_q8) {
    if constexpr (!(N == 2048 && HC == 4 && LR == 256)) {
        (void) a; (void) n_tok; (void) xn_scratch; (void) stream; (void) stamp_buf; (void) stamp_i0; (void) out_q8;
        return false;
    }
    if (n_tok < 1 || n_tok > 16 || a == nullptr || xn_scratch == nullptr) return false;
    if (a[0].q8_down == nullptr || a[0].q8_up == nullptr || a[0].lo == nullptr) return false;
    const bool apply = a[0].apply;
    const bool has_inj = (a[0].q8_inject != nullptr || a[0].w_inject != nullptr) && a[0].inject_out != nullptr;
    if (has_inj && a[0].q8_inject == nullptr) return false;   // WMMA down+inj requires Q8_0 inject
    const bool want_q8 = a[0].q8_mixed != nullptr;
    constexpr size_t kQ8RowBytes = (size_t) (N / 32) * 36u;
    for (int t = 0; t < n_tok; ++t) {
        if (a[t].apply != apply || a[t].q8_down != a[0].q8_down || a[t].q8_up != a[0].q8_up ||
            a[t].w_norm != a[0].w_norm || a[t].eps != a[0].eps) return false;
        if (a[t].R != a[0].R + (size_t) t * D || a[t].mixed != a[0].mixed + (size_t) t * N ||
            a[t].lo != a[0].lo + (size_t) t * LR || a[t].rs != a[0].rs + (size_t) t * HC) return false;
        if (apply && (a[t].R_out != a[0].R_out + (size_t) t * D ||
                      a[t].bo_prev != a[0].bo_prev + (size_t) t * N ||
                      a[t].inj_prev != a[0].inj_prev + (size_t) t * HC)) return false;
        if (has_inj && a[t].inject_out != a[0].inject_out + (size_t) t * HC) return false;
        if (want_q8 && a[t].q8_mixed != a[0].q8_mixed + (size_t) t * kQ8RowBytes) return false;
        if (!want_q8 && a[t].q8_mixed != nullptr) return false;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    cudaStream_t st = (cudaStream_t) stream;
    if (g_wide_gr_scr[dev].xn_q8 == nullptr) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone)
            wide_gr_ensure_scratch(dev);
    }
    WideGrScratch& scr = g_wide_gr_scr[dev];
    if (scr.xn_q8 == nullptr || scr.lo_q8 == nullptr || scr.down_part == nullptr) return false;
    auto* xn_q8 = reinterpret_cast<WideGrQ81Block*>(scr.xn_q8);
    auto* lo_q8 = reinterpret_cast<WideGrQ81Block*>(scr.lo_q8);
    GrContigR97 g{a[0], has_inj, want_q8};

    if (strata::core::r9700_q4_hc_fp16x2()) {
        gr_norm_f32_r97_kernel<<<dim3(HC, (unsigned) n_tok), 256, 0, st>>>(g, xn_scratch);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
        const dim3 gd((unsigned) (LR / 16 + (has_inj ? 1 : 0)), 8u);
        gr_down_inj_f16x2_wmma_r97_kernel<<<gd, 128, 0, st>>>(g, xn_scratch, scr.down_part, n_tok);
        gr_silu_f32_r97_kernel<<<(unsigned) n_tok, 256, 0, st>>>(g, scr.down_part, n_tok);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
        gr_up_mix_f16x2_wmma_r97_kernel<<<(unsigned) (N / 32), 256, 0, st>>>(g, xn_scratch, n_tok);
    } else {
        gr_norm_q8_r97_kernel<<<dim3(HC, (unsigned) n_tok), 256, 0, st>>>(g, xn_scratch, xn_q8);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
        const dim3 gd((unsigned) (LR / 16 + (has_inj ? 1 : 0)), 8u);
        gr_down_inj_wmma_r97_kernel<<<gd, 128, 0, st>>>(g, xn_q8, scr.down_part, n_tok);
        gr_silu_q8_r97_kernel<<<(unsigned) n_tok, 256, 0, st>>>(g, scr.down_part, lo_q8, n_tok);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
        gr_up_mix_wmma_r97_kernel<<<(unsigned) (N / 32), 256, 0, st>>>(g, lo_q8, xn_scratch, n_tok);
    }
    if (out_q8) *out_q8 = want_q8;
    return true;
}

// ---- Addition 2 Stage 3A: 64-CTA x 512-thread (16 waves/CU) Persistent Cooperative HC Mega-Kernel ----
// Fuses ALL 4 HC stages (norm+res+q8 -> down+inj -> silu+q8 -> up+mix+q8) into 1 launch per half (320/640 -> 80 nodes!).
// 16 waves/CU (512 threads/CTA) doubles memory latency hiding on 4.46 MB Q8_0 down+up weights, <=19 KB LDS, PRIV=0!
template <int MTILE>
__global__ void __launch_bounds__(512, 1) fused_gr_coop_r97_kernel(
    GrContigR97 g, float* __restrict__ xn_f32, WideGrQ81Block* __restrict__ xn_q8,
    float* __restrict__ down_part, WideGrQ81Block* __restrict__ lo_q8,
    uint32_t* __restrict__ bar, int n_tok) {
#if R97_GR_HAS_WMMA
    constexpr int kRows = MTILE * 16;
    constexpr int kPad  = 520;      // 16 blocks * 32 + 8 padding
    constexpr int NB_N  = N / 32;   // 64
    constexpr int NB_D  = D / 32;   // 256
    constexpr int kInjBase = 4 * 32 * LR;  // 32768 floats

    __shared__ uint32_t s_gen;
    __shared__ union {
        float wred[16];
        struct {
            __align__(8) int8_t s_xq[kRows][kPad];   // 8,320 B / 16,640 B
            float s_xd[kRows][16];                   // 1,024 B /  2,048 B -> 18.7 KB max!
        } x;
        float s_red[8][kRows][16];                   // 8,192 B / 16,384 B
        float gout[kRows][HC][32];                   // 8,192 B / 16,384 B
    } u;

    const int cid  = (int) blockIdx.x;   // 0..63 (1 CTA/CU on R9700!)
    const int tid  = (int) threadIdx.x;  // 0..511 (16 waves/CU!)
    const int wave = tid >> 5;           // 0..15
    const int lane = tid & 31;           // 0..31
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    if (tid == 0) s_gen = __hip_atomic_load(bar + 48, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    const uint32_t gen = s_gen;
    const uint32_t target = (gen + 1u) * 64u;

    auto coop_bar = [&](int slot) {
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_fetch_add(bar + slot * 16, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            while ((int32_t)(__hip_atomic_load(bar + slot * 16, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) - target) < 0) {
                __builtin_amdgcn_s_sleep(0);
            }
        }
        __syncthreads();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    };

    // ==================== PHASE 0: Norm + Residual-Apply + Q8_1 Quantize (16 waves/CTA) ====================
    const int total_norm = n_tok * HC;
    const bool apply = g.a0.apply;
    for (int item = cid; item < total_norm; item += 64) {
        const int k = item / HC;
        const int c = item - k * HC;
        const float gw = apply ? (2.0f * sigmoidf_(g.a0.inj_prev[(size_t) k * HC + c] / (float) HC)) : 0.0f;
        float rv[4];
        float ss = 0.0f;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int b = wave * 4 + q;
            const int d = b * 32 + lane;
            float v = g.a0.R[(size_t) k * D + c * N + d];
            if (apply) {
                v += gw * g.a0.bo_prev[(size_t) k * N + d];
                g.a0.R_out[(size_t) k * D + c * N + d] = v;
            }
            rv[q] = v;
            ss += v * v;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (lane == 0) u.wred[wave] = ss;
        __syncthreads();
        if (tid < 16) {
            float tot = u.wred[tid];
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
            if (tid == 0) {
                const float inv0 = rsqrtf(tot / (float) N + g.a0.eps);
                u.wred[0] = inv0;
                g.a0.rs[(size_t) k * HC + c] = inv0;
            }
        }
        __syncthreads();
        const float inv = u.wred[0];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int b = wave * 4 + q;
            const int d = b * 32 + lane;
            const float v = rv[q] * inv * g.a0.w_norm[c * N + d];
            float amax = fabsf(v), qsum = v;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
            const float dd = q8_1_finite(q81_div(amax, 127.0f));
            const int8_t qq = q8_1_quant(v, dd, amax);
            WideGrQ81Block& dst = xn_q8[(size_t) k * NB_D + c * NB_N + b];
            dst.qs[lane] = qq;
            if (lane == 0) dst.ds = q8_1_ds(dd, qsum);
        }
        __syncthreads();
    }

    coop_bar(0);

    // ==================== PHASE 1: Down (256 x 8192) + Inject (4 x 8192) — 16 waves/CTA ====================
    {
        const int rt = cid & 15;     // 0..15 -> rows [rt*16 .. rt*16+15]
        const int ks = cid >> 4;     // 0..3  -> 4 K-splits of 2048 dims = 64 blocks = 4 chunks of 16 blocks!
        const int row0 = rt * 16;
        const int row_my = row0 + l16;
        const uint8_t* w_my = g.a0.q8_down + (size_t) row_my * NB_D * 34u;

        // Zero unused token rows once
        for (int idx = tid; idx < kRows * 16; idx += 512) {
            const int tk = idx >> 4;
            const int b  = idx & 15;
            if (tk >= n_tok) {
                u.x.s_xd[tk][b] = 0.0f;
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                d2[0] = make_uint2(0u, 0u); d2[1] = make_uint2(0u, 0u);
                d2[2] = make_uint2(0u, 0u); d2[3] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        float acc[MTILE][8];
#pragma unroll
        for (int mt = 0; mt < MTILE; ++mt)
#pragma unroll
            for (int k = 0; k < 8; ++k) acc[mt][k] = 0.0f;

        // 4 chunks of 16 Q8_0 blocks (512 dims per chunk) -> 16 waves all reading consecutive 544 B/row!
#pragma unroll 1
        for (int c16 = 0; c16 < 4; ++c16) {
            const int kb0 = (ks * 4 + c16) * 16;
            for (int idx = tid; idx < n_tok * 16; idx += 512) {
                const int tk = idx >> 4;
                const int b  = idx & 15;
                const WideGrQ81Block& xb = xn_q8[(size_t) tk * NB_D + (kb0 + b)];
                u.x.s_xd[tk][b] = __low2float(xb.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                d2[0] = make_uint2(s32[0], s32[1]); d2[1] = make_uint2(s32[2], s32[3]);
                d2[2] = make_uint2(s32[4], s32[5]); d2[3] = make_uint2(s32[6], s32[7]);
            }
            // Prefetch weight block while LDS sync completes? No, load right after sync
            const uint8_t* blk = w_my + (size_t) (kb0 + wave) * 34u;
            const float dw_my = q8_half(q8_ld16(blk));
            const uint2 a0 = gr_ld64_u(blk + 2 + hi * 8);
            const uint2 a1 = gr_ld64_u(blk + 18 + hi * 8);
            __syncthreads();

            float dw_v[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) dw_v[k] = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt) {
                const int tk = mt * 16 + l16;
                const int2 bv0 = *reinterpret_cast<const int2*>(&u.x.s_xq[tk][wave * 32 + hi * 8]);
                const int2 bv1 = *reinterpret_cast<const int2*>(&u.x.s_xq[tk][wave * 32 + 16 + hi * 8]);
                gr_i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                dot = gr_wmma_s8(gr_i8x8_t{(int) a0.x, (int) a0.y}, gr_i8x8_t{bv0.x, bv0.y}, dot);
                dot = gr_wmma_s8(gr_i8x8_t{(int) a1.x, (int) a1.y}, gr_i8x8_t{bv1.x, bv1.y}, dot);
                const float dx = u.x.s_xd[tk][wave];
#pragma unroll
                for (int k = 0; k < 8; ++k) acc[mt][k] = fmaf(dw_v[k] * dx, (float) dot[k], acc[mt][k]);
            }
            __syncthreads();
        }

        // 2-step 16-wave -> 8-slot LDS reduction (keeps LDS <= 16 KB!)
        if (wave < 8) {
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt) {
                const int tk = mt * 16 + l16;
                if (tk < n_tok) {
#pragma unroll
                    for (int k = 0; k < 8; ++k) u.s_red[wave][tk][hi * 8 + k] = acc[mt][k];
                }
            }
        }
        __syncthreads();
        if (wave >= 8) {
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt) {
                const int tk = mt * 16 + l16;
                if (tk < n_tok) {
#pragma unroll
                    for (int k = 0; k < 8; ++k) u.s_red[wave - 8][tk][hi * 8 + k] += acc[mt][k];
                }
            }
        }
        __syncthreads();
        for (int idx = tid; idx < n_tok * 16; idx += 512) {
            const int tk = idx >> 4;
            const int rr = idx & 15;
            const float sum = ((u.s_red[0][tk][rr] + u.s_red[1][tk][rr]) + (u.s_red[2][tk][rr] + u.s_red[3][tk][rr])) +
                              ((u.s_red[4][tk][rr] + u.s_red[5][tk][rr]) + (u.s_red[6][tk][rr] + u.s_red[7][tk][rr]));
            down_part[((size_t) ks * (size_t) n_tok + (size_t) tk) * LR + row0 + rr] = sum;
        }

        // Inject (4 x 8192): balanced across ALL 64 CTAs (64 K-splits x 4 blocks = 4 waves, ZERO 48-CTA wait!)
        if (g.has_inj) {
            __syncthreads();
            const int ks_inj = cid;
            const bool r_ok = (l16 < HC);
            const uint8_t* wi_my = r_ok ? (g.a0.q8_inject + (size_t) l16 * NB_D * 34u) : nullptr;
            const int kb0 = ks_inj * 4;
            for (int idx = tid; idx < kRows * 4; idx += 512) {
                const int tk = idx >> 2;
                const int b  = idx & 3;
                if (tk < n_tok) {
                    const WideGrQ81Block& xb = xn_q8[(size_t) tk * NB_D + (kb0 + b)];
                    u.x.s_xd[tk][b] = __low2float(xb.ds);
                    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                    uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                    d2[0] = make_uint2(s32[0], s32[1]); d2[1] = make_uint2(s32[2], s32[3]);
                    d2[2] = make_uint2(s32[4], s32[5]); d2[3] = make_uint2(s32[6], s32[7]);
                } else {
                    u.x.s_xd[tk][b] = 0.0f;
                    uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                    d2[0] = make_uint2(0u, 0u); d2[1] = make_uint2(0u, 0u);
                    d2[2] = make_uint2(0u, 0u); d2[3] = make_uint2(0u, 0u);
                }
            }
            const bool w_act = (wave < 4);
            const uint8_t* blk = (r_ok && w_act) ? (wi_my + (size_t) (kb0 + wave) * 34u) : nullptr;
            const float dw_my = (r_ok && w_act) ? q8_half(q8_ld16(blk)) : 0.0f;
            const uint2 a0 = (r_ok && w_act) ? gr_ld64_u(blk + 2 + hi * 8) : make_uint2(0u, 0u);
            const uint2 a1 = (r_ok && w_act) ? gr_ld64_u(blk + 18 + hi * 8) : make_uint2(0u, 0u);
            __syncthreads();

            if (w_act) {
                float dw_v[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) dw_v[k] = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
#pragma unroll
                for (int mt = 0; mt < MTILE; ++mt) {
                    const int tk = mt * 16 + l16;
                    const int2 bv0 = *reinterpret_cast<const int2*>(&u.x.s_xq[tk][wave * 32 + hi * 8]);
                    const int2 bv1 = *reinterpret_cast<const int2*>(&u.x.s_xq[tk][wave * 32 + 16 + hi * 8]);
                    gr_i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                    dot = gr_wmma_s8(gr_i8x8_t{(int) a0.x, (int) a0.y}, gr_i8x8_t{bv0.x, bv0.y}, dot);
                    dot = gr_wmma_s8(gr_i8x8_t{(int) a1.x, (int) a1.y}, gr_i8x8_t{bv1.x, bv1.y}, dot);
                    const float dx = u.x.s_xd[tk][wave];
#pragma unroll
                    for (int k = 0; k < 8; ++k) acc[mt][k] = (dw_v[k] * dx) * (float) dot[k];
                }
            }
            __syncthreads();
            if (w_act) {
#pragma unroll
                for (int mt = 0; mt < MTILE; ++mt) {
                    const int tk = mt * 16 + l16;
                    if (tk < n_tok) {
#pragma unroll
                        for (int k = 0; k < 8; ++k) u.s_red[wave][tk][hi * 8 + k] = acc[mt][k];
                    }
                }
            }
            __syncthreads();
            for (int idx = tid; idx < n_tok * HC; idx += 512) {
                const int tk = idx / HC;
                const int rr = idx - tk * HC;
                const float sum = (u.s_red[0][tk][rr] + u.s_red[1][tk][rr]) + (u.s_red[2][tk][rr] + u.s_red[3][tk][rr]);
                down_part[kInjBase + ((size_t) ks_inj * (size_t) n_tok + (size_t) tk) * HC + rr] = sum;
            }
        }
    }

    coop_bar(1);

    // ==================== PHASE 2: Reduce K-splits + SiLU + Q8_1 + Inject Reduce (balanced across ALL 64 CTAs!) ====================
    {
        const int tot_blk = n_tok * (LR / 32);  // T * 8 blocks (128 @ T=16, 256 @ T=32)
        if (wave == 0) {
            for (int gb = cid; gb < tot_blk; gb += 64) {
                const int tk  = gb >> 3;
                const int b   = gb & 7;
                const int col = b * 32 + lane;
                const float raw = (down_part[((size_t) 0 * n_tok + tk) * LR + col] + down_part[((size_t) 1 * n_tok + tk) * LR + col]) +
                                  (down_part[((size_t) 2 * n_tok + tk) * LR + col] + down_part[((size_t) 3 * n_tok + tk) * LR + col]);
                const float x = raw / (float) HC;
                const float v = x / (1.0f + __expf(-x));
                g.a0.lo[(size_t) tk * LR + col] = v;
                float amax = fabsf(v), qsum = v;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
                const float d = q8_1_finite(q81_div(amax, 127.0f));
                const int8_t qq = q8_1_quant(v, d, amax);
                WideGrQ81Block& dst = lo_q8[(size_t) tk * (LR / 32) + b];
                dst.qs[lane] = qq;
                if (lane == 0) dst.ds = q8_1_ds(d, qsum);
            }
        } else if (g.has_inj && wave == 1 && cid < n_tok) {
            // 32 lanes sum 64 K-splits in 2 loads + warp sum -> 4 streams = 128 ops total!
            const int tk = cid;
#pragma unroll
            for (int rr = 0; rr < HC; ++rr) {
                float p = down_part[kInjBase + ((size_t) lane * (size_t) n_tok + (size_t) tk) * HC + rr] +
                          down_part[kInjBase + ((size_t) (lane + 32) * (size_t) n_tok + (size_t) tk) * HC + rr];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) p += __shfl_xor_sync(0xffffffffu, p, o);
                if (lane == 0) g.a0.inject_out[(size_t) tk * HC + rr] = p;
            }
        }
    }

    coop_bar(2);
    if (cid == 0 && tid == 0) {
        __hip_atomic_store(bar + 48, gen + 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }

    // ==================== PHASE 3: Up (8192 x 256) + Sigmoid Mix + Optional Q8_1 (64 CTAs x 16 waves) ====================
    {
        const int d0 = cid * 32;
        for (int idx = tid; idx < kRows * 8; idx += 512) {
            const int tk = idx >> 3;
            const int b  = idx & 7;
            if (tk < n_tok) {
                const WideGrQ81Block& xb = lo_q8[(size_t) tk * 8 + b];
                u.x.s_xd[tk][b] = __low2float(xb.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                d2[0] = make_uint2(s32[0], s32[1]); d2[1] = make_uint2(s32[2], s32[3]);
                d2[2] = make_uint2(s32[4], s32[5]); d2[3] = make_uint2(s32[6], s32[7]);
            } else {
                u.x.s_xd[tk][b] = 0.0f;
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                d2[0] = make_uint2(0u, 0u); d2[1] = make_uint2(0u, 0u);
                d2[2] = make_uint2(0u, 0u); d2[3] = make_uint2(0u, 0u);
            }
        }
        // 16 waves = 4 streams (c = wave>>2) x 2 col-halves ((wave>>1)&1) x 2 K-halves (kh = wave&1: b=0..3 vs 4..7)!
        const int c = wave >> 2;
        const int half_col = ((wave >> 1) & 1) * 16;
        const int kh = wave & 1;
        const int row_my = c * N + d0 + half_col + l16;
        const uint8_t* w_my = g.a0.q8_up + (size_t) row_my * 8u * 34u;

        // Preload first 2 blocks before __syncthreads() to overlap weight fetch with LDS stage!
        const int b0_init = kh * 4;
        const uint8_t* blk0 = w_my + (size_t) (b0_init + 0) * 34u;
        const uint8_t* blk1 = w_my + (size_t) (b0_init + 1) * 34u;
        float dw0 = q8_half(q8_ld16(blk0));
        uint2 a0_0 = gr_ld64_u(blk0 + 2 + hi * 8), a1_0 = gr_ld64_u(blk0 + 18 + hi * 8);
        float dw1 = q8_half(q8_ld16(blk1));
        uint2 a0_1 = gr_ld64_u(blk1 + 2 + hi * 8), a1_1 = gr_ld64_u(blk1 + 18 + hi * 8);
        __syncthreads();

        float acc[MTILE][8];
#pragma unroll
        for (int mt = 0; mt < MTILE; ++mt)
#pragma unroll
            for (int k = 0; k < 8; ++k) acc[mt][k] = 0.0f;

        auto do_blk = [&](int b_idx, float dw_my, uint2 a0, uint2 a1) {
            float dw_v[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) dw_v[k] = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt) {
                const int tk = mt * 16 + l16;
                const int2 bv0 = *reinterpret_cast<const int2*>(&u.x.s_xq[tk][b_idx * 32 + hi * 8]);
                const int2 bv1 = *reinterpret_cast<const int2*>(&u.x.s_xq[tk][b_idx * 32 + 16 + hi * 8]);
                gr_i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                dot = gr_wmma_s8(gr_i8x8_t{(int) a0.x, (int) a0.y}, gr_i8x8_t{bv0.x, bv0.y}, dot);
                dot = gr_wmma_s8(gr_i8x8_t{(int) a1.x, (int) a1.y}, gr_i8x8_t{bv1.x, bv1.y}, dot);
                const float dx = u.x.s_xd[tk][b_idx];
#pragma unroll
                for (int k = 0; k < 8; ++k) acc[mt][k] = fmaf(dw_v[k] * dx, (float) dot[k], acc[mt][k]);
            }
        };

        // Issue loads for blocks 2 & 3 while executing WMMAs for blocks 0 & 1!
        const uint8_t* blk2 = w_my + (size_t) (b0_init + 2) * 34u;
        const uint8_t* blk3 = w_my + (size_t) (b0_init + 3) * 34u;
        float dw2 = q8_half(q8_ld16(blk2));
        uint2 a0_2 = gr_ld64_u(blk2 + 2 + hi * 8), a1_2 = gr_ld64_u(blk2 + 18 + hi * 8);
        float dw3 = q8_half(q8_ld16(blk3));
        uint2 a0_3 = gr_ld64_u(blk3 + 2 + hi * 8), a1_3 = gr_ld64_u(blk3 + 18 + hi * 8);

        do_blk(b0_init + 0, dw0, a0_0, a1_0);
        do_blk(b0_init + 1, dw1, a0_1, a1_1);
        do_blk(b0_init + 2, dw2, a0_2, a1_2);
        do_blk(b0_init + 3, dw3, a0_3, a1_3);

        __syncthreads();
        // Combine K-halves kh=0 and kh=1 in-place via u.gout (zero extra LDS!)
        if (kh == 0) {
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt) {
                const int tk = mt * 16 + l16;
                if (tk < n_tok) {
#pragma unroll
                    for (int k = 0; k < 8; ++k) u.gout[tk][c][half_col + hi * 8 + k] = acc[mt][k];
                }
            }
        }
        __syncthreads();
        if (kh == 1) {
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt) {
                const int tk = mt * 16 + l16;
                if (tk < n_tok) {
                    const float* rbase = (g.a0.apply ? g.a0.R_out : g.a0.R) + (size_t) tk * D + c * N + d0 + half_col + hi * 8;
                    const float* wnbase = g.a0.w_norm + c * N + d0 + half_col + hi * 8;
                    const float inv_rs = g.a0.rs[(size_t) tk * HC + c];
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const float tot_up = u.gout[tk][c][half_col + hi * 8 + k] + acc[mt][k];
                        u.gout[tk][c][half_col + hi * 8 + k] = (rbase[k] * inv_rs * wnbase[k]) * sigmoidf_(tot_up);
                    }
                }
            }
        }
        __syncthreads();
        for (int tk = wave; tk < n_tok; tk += 16) {
            float sum = 0.0f;
#pragma unroll
            for (int sc = 0; sc < HC; ++sc) sum += u.gout[tk][sc][lane];
            const float xi = sum / (float) HC;
            g.a0.mixed[(size_t) tk * N + d0 + lane] = xi;
            if (g.want_q8) {
                float amax = fabsf(xi), qsum = xi;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
                const float d = q8_1_finite(q81_div(amax, 127.0f));
                const int8_t qq = q8_1_quant(xi, d, amax);
                GrQ81* y = reinterpret_cast<GrQ81*>(g.a0.q8_mixed) + (size_t) tk * NB_N + cid;
                y->qs[lane] = qq;
                if (lane == 0) y->ds = q8_1_ds(d, qsum);
            }
        }
    }
#else
    (void) g; (void) xn_f32; (void) xn_q8; (void) down_part; (void) lo_q8; (void) bar; (void) n_tok;
#endif
}

// ---- Phase 3: 0-ULP Exact 64-CTA Cooperative Hyper-Connections (HC0/HC1, T=1..32, PRIV=0) ----
// Replaces 3-kernel (T<=16) / 6-kernel (T=17..32) launch sequence with ONE 64-CTA x 512t cooperative kernel:
//   - Zero 8-CTA wave tail (64 CTAs on 64 CUs instead of 136 CTAs!)
//   - 2.1x less R/w_norm reads in Phase 0 (8 row-groups x 32 rows instead of 17 x 16)
//   - Single-pass w_down & w_up reads for T=17..32 (MTILE=2 -> 2x less weight traffic!)
//   - Exact 0-ULP bit-for-bit identical FP32 arithmetic to gr_down_q8_r97 / gr_mid_q8_r97 / gr_up_q8_r97!
template <int K0, int P, int kRows, int KTILE>
__device__ __forceinline__ void gr_r97_fma4_lds_mt(float* __restrict__ acc, float4 w,
                                                   const float (&xs)[kRows][KTILE], int t0, int v_tile) {
    auto one = [&](int k, float& a) {
        const float4 x = *reinterpret_cast<const float4*>(&xs[t0 + k][v_tile]);
        a = fmaf(w.x, x.x, a); a = fmaf(w.y, x.y, a);
        a = fmaf(w.z, x.z, a); a = fmaf(w.w, x.w, a);
    };
    if constexpr (K0 + 0 < P) one(K0 + 0, acc[K0 + 0]);
    if constexpr (K0 + 1 < P) one(K0 + 1, acc[K0 + 1]);
    if constexpr (K0 + 2 < P) one(K0 + 2, acc[K0 + 2]);
    if constexpr (K0 + 3 < P) one(K0 + 3, acc[K0 + 3]);
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (K0 + 0 < P) asm volatile("" : "+v"(acc[K0 + 0]));
    if constexpr (K0 + 1 < P) asm volatile("" : "+v"(acc[K0 + 1]));
    if constexpr (K0 + 2 < P) asm volatile("" : "+v"(acc[K0 + 2]));
    if constexpr (K0 + 3 < P) asm volatile("" : "+v"(acc[K0 + 3]));
#endif
}

template <int K0, int P, int kRows>
__device__ __forceinline__ void gr_r97_up_fma4_mt(float* __restrict__ acc, const float4* __restrict__ w,
                                                  const float (&lo)[kRows][LR], int t0, int lane) {
    auto one = [&](int k, float& a) {
#pragma unroll
        for (int s = 0; s < Q8_UPS; ++s) {
            const int v = 4 * lane + 128 * s;
            if (v < LR) {
                const float4 x = *reinterpret_cast<const float4*>(&lo[t0 + k][v]);
                a = fmaf(w[s].x, x.x, a); a = fmaf(w[s].y, x.y, a);
                a = fmaf(w[s].z, x.z, a); a = fmaf(w[s].w, x.w, a);
            }
        }
    };
    if constexpr (K0 + 0 < P) one(K0 + 0, acc[K0 + 0]);
    if constexpr (K0 + 1 < P) one(K0 + 1, acc[K0 + 1]);
    if constexpr (K0 + 2 < P) one(K0 + 2, acc[K0 + 2]);
    if constexpr (K0 + 3 < P) one(K0 + 3, acc[K0 + 3]);
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (K0 + 0 < P) asm volatile("" : "+v"(acc[K0 + 0]));
    if constexpr (K0 + 1 < P) asm volatile("" : "+v"(acc[K0 + 1]));
    if constexpr (K0 + 2 < P) asm volatile("" : "+v"(acc[K0 + 2]));
    if constexpr (K0 + 3 < P) asm volatile("" : "+v"(acc[K0 + 3]));
#endif
}

__device__ __forceinline__ float gr_exact_mul_add(float sum, float x, float s) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
#endif
    return sum + (x * s);
}

template <int P, int MTILE>
__global__ void __launch_bounds__(512, 1) fused_gr_coop_exact_r97_kernel(
    GrContigR97 g, float* __restrict__ part, float* __restrict__ ssg_w,
    uint32_t* __restrict__ bar, int n_tok) {
    constexpr int kRows = P * MTILE;
    constexpr int KTILE = 256;
    constexpr int NTILES = Q8_KC / KTILE;  // 4
    constexpr int U_THREADS = 512;
    constexpr int U_WARPS = 16;
    constexpr int U_COLS = 32;
    constexpr int RPW_U = HC * U_COLS / U_WARPS;  // 8

    __shared__ uint32_t s_gen;
    __shared__ union {
        __align__(16) float xs[kRows][KTILE];       // 4..32 KB
        float rs_mid[HC];                           // 16 B
        struct {
            __align__(16) float lo[kRows][LR];      // 4..32 KB
            float gout[kRows][HC][U_COLS];          // 2..16 KB
            float rsS[kRows][HC];                   // 64..512 B
        } up;
    } u;

    const int cid  = (int) blockIdx.x;   // 0..63
    const int tid  = (int) threadIdx.x;  // 0..511
    const int warp = tid >> 5;           // 0..15
    const int lane = tid & 31;           // 0..31
    const int sub  = lane & 7;
    const int bl   = lane >> 3;
    const int tk_loc = tsum_token<P>(lane);
    const bool owner_loc = (lane == tsum_lane<P>(tk_loc)) && (tk_loc < P);
    const bool apply = g.a0.apply;

    if (tid == 0) s_gen = __hip_atomic_load(bar + 48, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    const uint32_t gen = s_gen;
    const uint32_t target = (gen + 1u) * 64u;

    auto coop_bar = [&](int slot) {
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_fetch_add(bar + slot * 16, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            while ((int32_t)(__hip_atomic_load(bar + slot * 16, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) - target) < 0) {
                __builtin_amdgcn_s_sleep(0);
            }
        }
        __syncthreads();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    };

    // ==================== PHASE 0: Exact Down + Inject + SSP (64 CTAs = 8 rg x 8 kc) ====================
    {
        const int kc = cid & 7;          // 0..7
        const int rg = cid >> 3;         // 0..7 (32 rows/CTA: row0 = rg*32+warp, row1 = row0+16)
        const int c  = kc / Q8_CPS;      // 0..3
        const int row0 = rg * 32 + warp;
        const int row1 = row0 + 16;
        const uint8_t* row_base0 = g.a0.q8_down + (size_t) row0 * (D / 32) * Q8B + (size_t) kc * (Q8_KC / 32) * Q8B;
        const uint8_t* row_base1 = g.a0.q8_down + (size_t) row1 * (D / 32) * Q8B + (size_t) kc * (Q8_KC / 32) * Q8B;
        const bool do_inj = (rg == 0) && g.has_inj && (warp < HC);
        const bool inj_bf16 = do_inj && (g.a0.q8_inject == nullptr);
        const uint8_t* row_inj = (do_inj && !inj_bf16)
            ? (g.a0.q8_inject + (size_t) warp * (D / 32) * Q8B + (size_t) kc * (Q8_KC / 32) * Q8B) : nullptr;

        if (n_tok < kRows) {
            for (int idx = tid; idx < kRows * (KTILE / 4); idx += U_THREADS) {
                const int k = idx / (KTILE / 4);
                if (k >= n_tok) {
                    const int i4 = idx - k * (KTILE / 4);
                    *reinterpret_cast<float4*>(&u.xs[k][4 * i4]) = make_float4(0.f, 0.f, 0.f, 0.f);
                }
            }
        }

        float acc0[MTILE][P], acc1[MTILE][P], acc_inj[MTILE][P];
#pragma unroll
        for (int mt = 0; mt < MTILE; ++mt)
#pragma unroll
            for (int k = 0; k < P; ++k) {
                acc0[mt][k] = 0.0f;
                acc1[mt][k] = 0.0f;
                acc_inj[mt][k] = 0.0f;
            }

#pragma unroll 1
        for (int ti = 0; ti < NTILES; ++ti) {
            const int base_off = ti * KTILE;
            const int col0 = kc * Q8_KC + base_off;
            for (int idx = tid; idx < n_tok * (KTILE / 4); idx += U_THREADS) {
                const int k = idx / (KTILE / 4);
                const int i4 = idx - k * (KTILE / 4);
                const int col = col0 + 4 * i4;
                const float4 gn = *reinterpret_cast<const float4*>(g.a0.w_norm + col);
                float4 r = *reinterpret_cast<const float4*>(g.a0.R + (size_t) k * D + col);
                if (apply) {
                    const float gw = 2.0f * sigmoidf_(g.a0.inj_prev[(size_t) k * HC + c] / (float) HC);
                    const float4 b = *reinterpret_cast<const float4*>(g.a0.bo_prev + (size_t) k * N + (col - c * N));
                    r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
                    r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
                }
                *reinterpret_cast<float4*>(&u.xs[k][4 * i4]) = make_float4(r.x * gn.x, r.y * gn.y, r.z * gn.z, r.w * gn.w);
            }
            __syncthreads();

#pragma unroll 1
            for (int s = 0; s < 2; ++s) {
                const int s_glob = ti * 2 + s;
                const int v_tile = 32 * (4 * s + bl) + 4 * sub;

                const uint8_t* blk0 = row_base0 + (4 * s_glob + bl) * Q8B;
                const float4 w0 = q8_four(gr_r97_ld32_u(blk0 + 2 + 4 * sub), q8_half(q8_ld16(blk0)));
#pragma unroll
                for (int mt = 0; mt < MTILE; ++mt) {
                    gr_r97_fma4_lds_mt<0,  P, kRows, KTILE>(acc0[mt], w0, u.xs, mt * P, v_tile);
                    gr_r97_fma4_lds_mt<4,  P, kRows, KTILE>(acc0[mt], w0, u.xs, mt * P, v_tile);
                    gr_r97_fma4_lds_mt<8,  P, kRows, KTILE>(acc0[mt], w0, u.xs, mt * P, v_tile);
                    gr_r97_fma4_lds_mt<12, P, kRows, KTILE>(acc0[mt], w0, u.xs, mt * P, v_tile);
                }

                const uint8_t* blk1 = row_base1 + (4 * s_glob + bl) * Q8B;
                const float4 w1 = q8_four(gr_r97_ld32_u(blk1 + 2 + 4 * sub), q8_half(q8_ld16(blk1)));
#pragma unroll
                for (int mt = 0; mt < MTILE; ++mt) {
                    gr_r97_fma4_lds_mt<0,  P, kRows, KTILE>(acc1[mt], w1, u.xs, mt * P, v_tile);
                    gr_r97_fma4_lds_mt<4,  P, kRows, KTILE>(acc1[mt], w1, u.xs, mt * P, v_tile);
                    gr_r97_fma4_lds_mt<8,  P, kRows, KTILE>(acc1[mt], w1, u.xs, mt * P, v_tile);
                    gr_r97_fma4_lds_mt<12, P, kRows, KTILE>(acc1[mt], w1, u.xs, mt * P, v_tile);
                }

                if (do_inj) {
                    float4 wi;
                    if (inj_bf16) {
                        const uint2 b = *reinterpret_cast<const uint2*>(
                            g.a0.w_inject + (size_t) warp * D + (size_t) kc * Q8_KC + base_off + v_tile);
                        wi = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                         __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
                    } else {
                        const uint8_t* blki = row_inj + (4 * s_glob + bl) * Q8B;
                        wi = q8_four(gr_r97_ld32_u(blki + 2 + 4 * sub), q8_half(q8_ld16(blki)));
                    }
#pragma unroll
                    for (int mt = 0; mt < MTILE; ++mt) {
                        gr_r97_fma4_lds_mt<0,  P, kRows, KTILE>(acc_inj[mt], wi, u.xs, mt * P, v_tile);
                        gr_r97_fma4_lds_mt<4,  P, kRows, KTILE>(acc_inj[mt], wi, u.xs, mt * P, v_tile);
                        gr_r97_fma4_lds_mt<8,  P, kRows, KTILE>(acc_inj[mt], wi, u.xs, mt * P, v_tile);
                        gr_r97_fma4_lds_mt<12, P, kRows, KTILE>(acc_inj[mt], wi, u.xs, mt * P, v_tile);
                    }
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int mt = 0; mt < MTILE; ++mt) {
            const int tk_g = mt * P + tk_loc;
            const float v0 = tsum<P>(acc0[mt], lane);
            const float v1 = tsum<P>(acc1[mt], lane);
            if (owner_loc && tk_g < n_tok) {
                part[((size_t) tk_g * Q8_NKC + kc) * PR + row0] = v0;
                part[((size_t) tk_g * Q8_NKC + kc) * PR + row1] = v1;
            }
            if (do_inj) {
                const float vi = tsum<P>(acc_inj[mt], lane);
                if (owner_loc && tk_g < n_tok) {
                    part[((size_t) tk_g * Q8_NKC + kc) * PR + (LR + warp)] = vi;
                }
            }
        }

        // Exact 8-warp SSP matching gr_down_q8_r97_kernel (tid < 256, 1 float4 per thread per token!)
        if (rg == 0 && tid < 256) {
            const int col = kc * Q8_KC + 4 * tid;
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt) {
                float ssp_self[P];
#pragma unroll
                for (int k = 0; k < P; ++k) ssp_self[k] = 0.0f;
#pragma unroll
                for (int k = 0; k < P; ++k) {
                    const int tk_g = mt * P + k;
                    if (tk_g < n_tok) {
                        float4 r = *reinterpret_cast<const float4*>(g.a0.R + (size_t) tk_g * D + col);
                        if (apply) {
                            const float gw = 2.0f * sigmoidf_(g.a0.inj_prev[(size_t) tk_g * HC + c] / (float) HC);
                            const float4 b = *reinterpret_cast<const float4*>(g.a0.bo_prev + (size_t) tk_g * N + (col - c * N));
                            r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
                            r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
                        }
                        ssp_self[k] += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
                    }
                }
                const float v = tsum<P>(ssp_self, lane);
                const int tk_g = mt * P + tk_loc;
                if (owner_loc && tk_g < n_tok) {
                    ssg_w[((size_t) tk_g * Q8_NKC + kc) * WARPS + warp] = v;
                }
            }
        }
    }

    coop_bar(0);
    if (cid == 0 && tid == 0) {
        __hip_atomic_store(bar + 48, gen + 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }

    // ==================== PHASE 1: Exact Mid (CTAs 0..n_tok-1) ====================
    if (cid < n_tok) {
        const int k = cid;
        if (tid < HC) {
            float ss = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) {
                const size_t base = ((size_t) k * Q8_NKC + (size_t) tid * Q8_CPS + j) * WARPS;
                float s = 0.0f;
#pragma unroll
                for (int w = 0; w < WARPS; ++w) s += ssg_w[base + w];
                ss += s;
            }
            const float r = rsqrtf(ss / (float) N + g.a0.eps);
            u.rs_mid[tid] = r;
            g.a0.rs[(size_t) k * HC + tid] = r;
        }
        __syncthreads();
        if (tid < PR) {
            const int r = tid;
            if (r < LR || g.has_inj) {
                float sum = 0.0f;
#pragma unroll
                for (int c = 0; c < HC; ++c) {
                    float p = 0.0f;
#pragma unroll
                    for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
                    sum = fmaf(u.rs_mid[c], p, sum);
                }
                if (r < LR) {
                    const float x = sum / (float) HC;
                    g.a0.lo[(size_t) k * LR + r] = x / (1.0f + __expf(-x));
                } else {
                    g.a0.inject_out[(size_t) k * HC + (r - LR)] = sum;
                }
            }
        }
    }

    coop_bar(1);

    // ==================== PHASE 2: Exact Up + Apply + Mixed + Q8_1 (64 CTAs x 512t) ====================
    {
        const int d0 = cid * U_COLS;
        for (int i = tid; i < n_tok * HC; i += U_THREADS) {
            const int k = i / HC, c = i - k * HC;
            u.up.rsS[k][c] = g.a0.rs[(size_t) k * HC + c];
        }
        for (int i = tid; i < n_tok * LR; i += U_THREADS) {
            const int k = i / LR, r = i - k * LR;
            u.up.lo[k][r] = g.a0.lo[(size_t) k * LR + r];
        }
        if (n_tok < kRows) {
            for (int i = tid; i < kRows * LR; i += U_THREADS) {
                const int k = i / LR;
                if (k >= n_tok) u.up.lo[k][i - k * LR] = 0.0f;
            }
        }
        __syncthreads();

#pragma unroll 1
        for (int qq = 0; qq < RPW_U; ++qq) {
            const int r = warp + qq * U_WARPS;
            const int c = r / U_COLS, dd = r - c * U_COLS, idx = c * N + d0 + dd;
            const uint8_t* row = g.a0.q8_up + (size_t) idx * (LR / 32) * Q8B;
            float4 w[Q8_UPS];
#pragma unroll
            for (int s = 0; s < Q8_UPS; ++s) {
                const int v = 4 * lane + 128 * s;
                if (v < LR) {
                    const uint8_t* blk = row + (v >> 5) * Q8B;
                    const uint32_t q = gr_r97_ld32_u(blk + 2 + (v & 31));
                    w[s] = q8_four(q, q8_half(q8_ld16(blk)));
                } else {
                    w[s] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt) {
                float acc[P];
#pragma unroll
                for (int k = 0; k < P; ++k) acc[k] = 0.0f;
                gr_r97_up_fma4_mt<0,  P, kRows>(acc, w, u.up.lo, mt * P, lane);
                gr_r97_up_fma4_mt<4,  P, kRows>(acc, w, u.up.lo, mt * P, lane);
                gr_r97_up_fma4_mt<8,  P, kRows>(acc, w, u.up.lo, mt * P, lane);
                gr_r97_up_fma4_mt<12, P, kRows>(acc, w, u.up.lo, mt * P, lane);
                const float mine = tsum<P>(acc, lane);
                const int tk_g = mt * P + tk_loc;
                if (owner_loc && tk_g < n_tok) {
                    u.up.gout[tk_g][c][dd] = mine;
                }
            }
        }
        __syncthreads();

#pragma unroll
        for (int mt = 0; mt < MTILE; ++mt) {
            const int tk_g = mt * 16 + warp;
            if (tk_g < n_tok) {
                const float bo = apply ? g.a0.bo_prev[(size_t) tk_g * N + d0 + lane] : 0.0f;
                float sum = 0.0f;
#pragma unroll
                for (int c = 0; c < HC; ++c) {
                    const int idx = c * N + d0 + lane;
                    float rv = g.a0.R[(size_t) tk_g * D + idx];
                    if (apply) {
                        const float ip = g.a0.inj_prev[(size_t) tk_g * HC + c];
                        rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                        g.a0.R_out[(size_t) tk_g * D + idx] = rv;
                    }
                    const float x = rv * g.a0.w_norm[idx] * u.up.rsS[tk_g][c];
                    sum = gr_exact_mul_add(sum, x, sigmoidf_(u.up.gout[tk_g][c][lane]));
                }
                const float xi = sum / (float) HC;
                g.a0.mixed[(size_t) tk_g * N + d0 + lane] = xi;
                if (g.want_q8) {
                    float amax = fabsf(xi), qsum = xi;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
                    const float d = q8_1_finite(q81_div(amax, 127.0f));
                    const int8_t q = q8_1_quant(xi, d, amax);
                    GrQ81* y = reinterpret_cast<GrQ81*>(g.a0.q8_mixed) + (size_t) tk_g * (N / 32) + cid;
                    y->qs[lane] = q;
                    if (lane == 0) y->ds = q8_1_ds(d, qsum);
                }
            }
        }
    }
}

static bool fused_gr_q8_r97_coop_exact(const FusedGrArgs* a, int n_tok, void* stream,
                                       unsigned long long* stamp_buf, int stamp_i0, bool* out_q8) {
    if constexpr (!(N == 2048 && HC == 4 && LR == 256)) {
        (void) a; (void) n_tok; (void) stream; (void) stamp_buf; (void) stamp_i0; (void) out_q8;
        return false;
    }
    if (!strata::core::r9700_q4_exact() && !strata::core::kqp_r9700_active()) return false;
    static const bool on = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_HC_COOP_EXACT", true);
    if (!on) return false;
    if (n_tok < 1 || n_tok > 32 || a == nullptr) return false;
    if (a[0].q8_down == nullptr || a[0].q8_up == nullptr || a[0].lo == nullptr) return false;
    const bool apply = a[0].apply;
    const bool has_inj = (a[0].q8_inject != nullptr || a[0].w_inject != nullptr) && a[0].inject_out != nullptr;
    const bool want_q8 = a[0].q8_mixed != nullptr;
    constexpr size_t kQ8RowBytes = (size_t) (N / 32) * 36u;
    for (int t = 0; t < n_tok; ++t) {
        if (a[t].apply != apply || a[t].q8_down != a[0].q8_down || a[t].q8_up != a[0].q8_up ||
            a[t].w_norm != a[0].w_norm || a[t].eps != a[0].eps) return false;
        if (a[t].R != a[0].R + (size_t) t * D || a[t].mixed != a[0].mixed + (size_t) t * N ||
            a[t].lo != a[0].lo + (size_t) t * LR || a[t].rs != a[0].rs + (size_t) t * HC) return false;
        if (apply && (a[t].R_out != a[0].R_out + (size_t) t * D ||
                      a[t].bo_prev != a[0].bo_prev + (size_t) t * N ||
                      a[t].inj_prev != a[0].inj_prev + (size_t) t * HC)) return false;
        if (has_inj && a[t].inject_out != a[0].inject_out + (size_t) t * HC) return false;
        if (want_q8 && a[t].q8_mixed != a[0].q8_mixed + (size_t) t * kQ8RowBytes) return false;
        if (!want_q8 && a[t].q8_mixed != nullptr) return false;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    cudaStream_t st = (cudaStream_t) stream;
    if (g_wide_gr_scr[dev].u_buf == nullptr || g_wide_gr_scr[dev].bar_exact == nullptr) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone)
            wide_gr_ensure_scratch(dev);
    }
    WideGrScratch& scr = g_wide_gr_scr[dev];
    if (scr.u_buf == nullptr || scr.bar_exact == nullptr) return false;
    float* part  = scr.u_buf;
    float* ssg_w = scr.u_buf + (size_t) 32 * Q8_NKC * PR;
    GrContigR97 g{a[0], has_inj, want_q8};

    if (n_tok <= 4) {
        fused_gr_coop_exact_r97_kernel<4, 1><<<64u, 512u, 0, st>>>(g, part, ssg_w, scr.bar_exact, n_tok);
    } else if (n_tok <= 8) {
        fused_gr_coop_exact_r97_kernel<8, 1><<<64u, 512u, 0, st>>>(g, part, ssg_w, scr.bar_exact, n_tok);
    } else if (n_tok <= 16) {
        fused_gr_coop_exact_r97_kernel<16, 1><<<64u, 512u, 0, st>>>(g, part, ssg_w, scr.bar_exact, n_tok);
    } else {
        fused_gr_coop_exact_r97_kernel<16, 2><<<64u, 512u, 0, st>>>(g, part, ssg_w, scr.bar_exact, n_tok);
    }
    if (stamp_buf) {
        gpu_stamp(stamp_buf, stamp_i0, (void*) st);
        gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
    }
    if (out_q8) *out_q8 = want_q8;
    return cudaGetLastError() == cudaSuccess;
}

static bool fused_gr_q8_r97_coop(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream,
                                 unsigned long long* stamp_buf, int stamp_i0, bool* out_q8) {
    if constexpr (!(N == 2048 && HC == 4 && LR == 256)) {
        (void) a; (void) n_tok; (void) xn_scratch; (void) stream; (void) stamp_buf; (void) stamp_i0; (void) out_q8;
        return false;
    }
    static const bool on = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_HC_COOP", true);
    if (!on) return false;
    if (n_tok < 1 || n_tok > 32 || a == nullptr || xn_scratch == nullptr) return false;
    if (a[0].q8_down == nullptr || a[0].q8_up == nullptr || a[0].lo == nullptr) return false;
    const bool apply = a[0].apply;
    const bool has_inj = (a[0].q8_inject != nullptr || a[0].w_inject != nullptr) && a[0].inject_out != nullptr;
    if (has_inj && a[0].q8_inject == nullptr) return false;
    const bool want_q8 = a[0].q8_mixed != nullptr;
    constexpr size_t kQ8RowBytes = (size_t) (N / 32) * 36u;
    for (int t = 0; t < n_tok; ++t) {
        if (a[t].apply != apply || a[t].q8_down != a[0].q8_down || a[t].q8_up != a[0].q8_up ||
            a[t].w_norm != a[0].w_norm || a[t].eps != a[0].eps) return false;
        if (a[t].R != a[0].R + (size_t) t * D || a[t].mixed != a[0].mixed + (size_t) t * N ||
            a[t].lo != a[0].lo + (size_t) t * LR || a[t].rs != a[0].rs + (size_t) t * HC) return false;
        if (apply && (a[t].R_out != a[0].R_out + (size_t) t * D ||
                      a[t].bo_prev != a[0].bo_prev + (size_t) t * N ||
                      a[t].inj_prev != a[0].inj_prev + (size_t) t * HC)) return false;
        if (has_inj && a[t].inject_out != a[0].inject_out + (size_t) t * HC) return false;
        if (want_q8 && a[t].q8_mixed != a[0].q8_mixed + (size_t) t * kQ8RowBytes) return false;
        if (!want_q8 && a[t].q8_mixed != nullptr) return false;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    cudaStream_t st = (cudaStream_t) stream;
    if (g_wide_gr_scr[dev].xn_q8 == nullptr) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone)
            wide_gr_ensure_scratch(dev);
    }
    WideGrScratch& scr = g_wide_gr_scr[dev];
    if (scr.xn_q8 == nullptr || scr.lo_q8 == nullptr || scr.down_part == nullptr || scr.bar == nullptr) return false;
    auto* xn_q8 = reinterpret_cast<WideGrQ81Block*>(scr.xn_q8);
    auto* lo_q8 = reinterpret_cast<WideGrQ81Block*>(scr.lo_q8);
    GrContigR97 g{a[0], has_inj, want_q8};

    if (n_tok <= 16) {
        fused_gr_coop_r97_kernel<1><<<64u, 512u, 0, st>>>(g, xn_scratch, xn_q8, scr.down_part, lo_q8, scr.bar, n_tok);
    } else {
        fused_gr_coop_r97_kernel<2><<<64u, 512u, 0, st>>>(g, xn_scratch, xn_q8, scr.down_part, lo_q8, scr.bar, n_tok);
    }
    if (stamp_buf) {
        gpu_stamp(stamp_buf, stamp_i0, (void*) st);
        gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
    }
    if (out_q8) *out_q8 = want_q8;
    return cudaGetLastError() == cudaSuccess;
}


#endif


#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__) && CUDART_VERSION >= 13000
// Down and mid use separate z slices. Up stages one set of weights per pair of slices.
struct GrPair { GrMulti slice[2]; };
static_assert(sizeof(GrPair) + 16 <= 32764);
template <int T, int RPW, bool STREAM_W>
__global__ void __launch_bounds__(THREADS, 2)
gr_down_q8_nospill_kernel_pair16(const __grid_constant__ GrPair group, float* __restrict__ part, float* __restrict__ ssg) {
    static_assert(T == 8);
    const GrMulti& m = group.slice[blockIdx.z];
    part += (size_t) blockIdx.z * T * D;
    ssg += (size_t) blockIdx.z * T * D;
    constexpr int P = pow2_ceil(T);
    constexpr int RG_ = LR / (WARPS * RPW);
    __shared__ __align__(16) float xs[T][Q8_KC];
    __shared__ float red[WARPS][T];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / Q8_CPS;
    const bool inj = rg == RG_;
    const bool inj_bf16 = inj && m.a[0].q8_inject == nullptr;
    const int nrows = inj ? (((m.a[0].q8_inject != nullptr || m.a[0].w_inject != nullptr) && warp < HC) ? 1 : 0) : RPW;
    const int row0 = inj ? warp : (rg * WARPS + warp) * RPW;
    const uint8_t* wb = inj ? m.a[0].q8_inject : m.a[0].q8_down;
    const int sub = lane & 7, bl = lane >> 3;
    const int tk = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(tk) && tk < T;

    auto load_row_q8 = [&](int r_idx, uint32_t* qr, float* dqr) {
        const uint8_t* row = wb + (size_t) (row0 + r_idx) * (D / 32) * Q8B + (size_t) kc * (Q8_KC / 32) * Q8B;
#pragma unroll
        for (int s = 0; s < Q8_SPB; ++s) {
            const uint8_t* blk = row + (4 * s + bl) * Q8B;
            dqr[s] = q8_half(q8_ld16(blk));
            qr[s] = q8_ld16(blk + 2 + 4 * sub) | (q8_ld16(blk + 4 + 4 * sub) << 16);
        }
    };

    [[maybe_unused]] uint32_t q_pf[STREAM_W ? 1 : Q8_SPB];
    [[maybe_unused]] float dq_pf[STREAM_W ? 1 : Q8_SPB];
    if constexpr (!STREAM_W) {
        static_assert(RPW == 1, "STREAM_W=false reserved for RPW=1 to guarantee STACK:0");
        if (nrows > 0 && !inj_bf16) load_row_q8(0, q_pf, dq_pf);
    }

    {
        float ssp[P];
#pragma unroll
        for (int k = 0; k < P; ++k) ssp[k] = 0.0f;
        static_assert(Q8_KC / 4 <= THREADS, "one staging chunk a thread");
        if (t < Q8_KC / 4) {
            const int col = kc * Q8_KC + 4 * t;
            const float4 g = __ldg(reinterpret_cast<const float4*>(m.a[0].w_norm + col));
#pragma unroll
            for (int k0 = 0; k0 < T; k0 += 4) {
                constexpr int C_MAX = 4;
                float4 rr[C_MAX], bb[C_MAX];
                float gwk[C_MAX];
#pragma unroll
                for (int j = 0; j < C_MAX; ++j) {
                    const int k = k0 + j;
                    if (k < T) {
                        const FusedGrArgs& a = m.a[k];
                        rr[j] = *reinterpret_cast<const float4*>(a.R + col);
                        gwk[j] = 0.0f;
                        if (a.apply) {
                            bb[j] = *reinterpret_cast<const float4*>(a.bo_prev + (col - c * N));
                            gwk[j] = 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC);
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < C_MAX; ++j) {
                    const int k = k0 + j;
                    if (k < T) {
                        float4 r = rr[j];
                        if (m.a[k].apply) {
                            const float4 b = bb[j];
                            r.x = fmaf(b.x, gwk[j], r.x); r.y = fmaf(b.y, gwk[j], r.y);
                            r.z = fmaf(b.z, gwk[j], r.z); r.w = fmaf(b.w, gwk[j], r.w);
                        }
                        if (rg == 0) ssp[k] = gr_ssp4_locked(r, GR_SSP_X_FIRST && T == 2);
                        *reinterpret_cast<float4*>(&xs[k][4 * t]) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
                    }
                }
            }
        }
        if (rg == 0) {
            const float v = tsum<P>(ssp, lane);
            if (owner) red[warp][tk] = v;
        }
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += red[w][t];
        ssg[t * Q8_NKC + kc] = s;
    }
    if (nrows == 0) return;

    auto compute_row = [&](int r_idx, const uint32_t* qr, const float* dqr) {
        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int s = 0; s < Q8_SPB; ++s) {
            const int v = 32 * (4 * s + bl) + 4 * sub;
            float4 w;
            if (inj_bf16) {
                const uint2 b = *reinterpret_cast<const uint2*>(m.a[0].w_inject + (size_t) row0 * D + (size_t) kc * Q8_KC + v);
                w = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
            } else {
                w = q8_four(qr[s], dqr[s]);
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float4 x = *reinterpret_cast<const float4*>(&xs[k][v]);
                acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
            }
        }
        const int prow = inj ? LR + warp : row0 + r_idx;
        const float v = tsum<P>(acc, lane);
        if (owner) part[((size_t) tk * Q8_NKC + kc) * PR + prow] = v;
    };

    if constexpr (!STREAM_W) {
        compute_row(0, q_pf, dq_pf);
    } else {
#pragma unroll 1
        for (int r = 0; r < RPW; ++r) {
            if (r >= nrows) break;
            uint32_t qs[Q8_SPB];
            float dqs[Q8_SPB];
            if (!inj_bf16) load_row_q8(r, qs, dqs);
            compute_row(r, qs, dqs);
        }
    }
}
template <int T>
__global__ void __launch_bounds__(THREADS) gr_mid_q8_tc_q4_fast_kernel_pair16(const __grid_constant__ GrPair group, const float* part, float* ssg) {
    static_assert(T == 8);
    const GrMulti& m = group.slice[blockIdx.z];
    part += (size_t) blockIdx.z * T * D;
    ssg += (size_t) blockIdx.z * T * D;
#if STRATA_GR_Q8_TC_SM80
    pdl_wait();
    pdl_trigger();   // REVIEW-NV S4: wait before trigger
    constexpr int NB_UP = LR / 32;
    __shared__ float rsS[HC];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int k = blockIdx.x;
    float* mid_rs = ssg + (size_t) T * Q8_NKC;
    float* mid_lod = mid_rs + (size_t) T * HC;
    int8_t* mid_loq = reinterpret_cast<int8_t*>(mid_lod + (size_t) T * NB_UP);

    if (t < HC) {
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + t * Q8_CPS + j];
        const float r = rsqrtf(fmaf(ss, 1.0f / (float) N, m.a[k].eps));
        rsS[t] = r;
        m.a[k].rs[t] = r;
        mid_rs[k * HC + t] = r;
    }
    __syncthreads();

    if (warp < NB_UP) {
        const int b = warp;
        const int r = b * 32 + lane;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
            sum = fmaf(rsS[c], p, sum);
        }
        const float x = sum / (float) HC;
        const float xv = x / (1.0f + __expf(-x));
        float amax = fabsf(xv);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float dx = amax * (1.0f / 127.0f);
        const float inv = dx > 0.0f ? (1.0f / dx) : 0.0f;
        int qv = dx > 0.0f ? __float2int_rn(xv * inv) : 0;
        qv = max(-127, min(127, qv));
        mid_loq[(size_t) k * LR + r] = (int8_t) qv;
        if (lane == 0) mid_lod[k * NB_UP + b] = dx;
    }
    if ((m.a[0].w_inject != nullptr || m.a[0].q8_inject != nullptr) && t < HC) {
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + LR + t];
            sum = fmaf(rsS[c], p, sum);
        }
        m.a[k].inject_out[t] = sum;
    }
#else
    (void) m; (void) part; (void) ssg;
#endif
}
template <int T, bool FROM_MID, bool CLUSTER_Q8>
__global__ void __launch_bounds__(2 * THREADS) gr_up_q8_tc_q4_fast_kernel_shared16(const __grid_constant__ GrPair group, const float* part, const float* ssg) {
    static_assert(T == 8 && FROM_MID && CLUSTER_Q8 && THREADS == 256);
    const unsigned z = threadIdx.y;
    const GrMulti& m = group.slice[z];
    part += (size_t) z * T * D;
    ssg += (size_t) z * T * D;
#if STRATA_GR_Q8_TC_SM80
    constexpr int NB_UP = LR / 32;                       // 8
    constexpr int STREAM_BYTES = UP8_COLS * NB_UP * Q8B; // 2176
    constexpr int STREAM_U4 = STREAM_BYTES / 16;         // 136
    union SwMix {
        uint4 w[HC][STREAM_U4];
        float mix[2][T][UP8_COLS];
    };
    // Offset successive token rows by four banks for the four lanes of each MMA group.
    struct Slice {
        alignas(16) int8_t q[T][LR + 16];
        float d[T][NB_UP];
        float rs[T][HC];
        float acc[4][T][HC][UP8_COLS];
    };
    __shared__ Slice slices[2];
    auto& lo_q = slices[z].q;
    auto& lo_d = slices[z].d;
    auto& rsS = slices[z].rs;
    auto& p_acc = slices[z].acc;
    __shared__ alignas(16) SwMix sw;

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UP8_COLS;

    // 1. Issue async 16-byte GDDR7 weight DMA BEFORE pdl_wait() (hides gr_mid behind weight DMA!).
    {
        const int lc = warp & 3;
        const int lhalf = warp >> 2;
        const uint4* src4 = reinterpret_cast<const uint4*>(m.a[0].q8_up + (size_t) (lc * N + d0) * NB_UP * Q8B);
        const int u0 = z * 64 + lhalf * 32 + lane;
        cp_async16(&sw.w[lc][u0], src4 + u0);
        if (u0 + 128 < STREAM_U4) cp_async16(&sw.w[lc][u0 + 128], src4 + u0 + 128);
        cp_async_commit();
    }

    pdl_wait();

    // 2. Load mid_* (or compute for T<=2) in parallel with in-flight cp.async weight DMA.
    if constexpr (FROM_MID) {
        const float* mid_rs = ssg + (size_t) T * Q8_NKC;
        const float* mid_lod = mid_rs + (size_t) T * HC;
        const int8_t* mid_loq = reinterpret_cast<const int8_t*>(mid_lod + (size_t) T * NB_UP);
        if (t < T * HC) rsS[t / HC][t % HC] = mid_rs[t];
        if (t < T * NB_UP) lo_d[t / NB_UP][t % NB_UP] = mid_lod[t];
        for (int i = t; i < (T * LR) / 4; i += THREADS) {
            const int k = i / (LR / 4), r4 = i - k * (LR / 4);
            *reinterpret_cast<uint32_t*>(&lo_q[k][r4 * 4]) =
                *reinterpret_cast<const uint32_t*>(mid_loq + (size_t) k * LR + r4 * 4);
        }
    } else {
        if (t < T * HC) {
            const int k = t / HC, c = t - k * HC;
            float ss = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + c * Q8_CPS + j];
            const float r = rsqrtf(fmaf(ss, 1.0f / (float) N, m.a[k].eps));
            rsS[k][c] = r;
            if (blockIdx.x == 0) m.a[k].rs[c] = r;
        }
        __syncthreads();
        for (int kb = warp; kb < T * NB_UP; kb += WARPS) {
            const int k = kb / NB_UP;
            const int b = kb - k * NB_UP;
            const int r = b * 32 + lane;
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                float p = 0.0f;
#pragma unroll
                for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
                sum = fmaf(rsS[k][c], p, sum);
            }
            const float x = sum / (float) HC;
            const float xv = x / (1.0f + __expf(-x));
            float amax = fabsf(xv);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const float dx = amax * (1.0f / 127.0f);
            const float inv = dx > 0.0f ? (1.0f / dx) : 0.0f;
            int qv = dx > 0.0f ? __float2int_rn(xv * inv) : 0;
            qv = max(-127, min(127, qv));
            lo_q[k][r] = (int8_t) qv;
            if (lane == 0) lo_d[k][b] = dx;
        }
        if (blockIdx.x == 0 && (m.a[0].w_inject != nullptr || m.a[0].q8_inject != nullptr) && t < T * HC) {
            const int k = t / HC, ir = t - k * HC;
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                float p = 0.0f;
#pragma unroll
                for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + LR + ir];
                sum = fmaf(rsS[k][c], p, sum);
            }
            m.a[k].inject_out[ir] = sum;
        }
    }
    cp_async_wait0();
    __syncthreads();

    // 3. Unrolled (b_even, b_odd) 32-bit aligned SMEM loads + __funnelshift_r INT8 TC MMA.
    const int pair = warp & 1;
    const int kh = warp >> 1;
    const int c0 = pair * 2;
    const int c1 = c0 + 1;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;

    const uint8_t* w0 = reinterpret_cast<const uint8_t*>(sw.w[c0]) + (size_t) g * NB_UP * Q8B;
    const uint8_t* w1 = reinterpret_cast<const uint8_t*>(sw.w[c1]) + (size_t) g * NB_UP * Q8B;
    const int b0 = kh * 2;
    const int b1 = b0 + 1;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    // b0 (even): (b0 * 34) % 4 == 0
    {
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w0 + b0 * Q8B);
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w1 + b0 * Q8B);
        const float dw0 = q8_half(p0[0] & 0xffffu);
        const float dw1 = q8_half(p1[0] & 0xffffu);
        const uint32_t a0 = __funnelshift_r(p0[tig], p0[tig + 1], 16);
        const uint32_t a2 = __funnelshift_r(p0[4 + tig], p0[5 + tig], 16);
        const uint32_t a1 = __funnelshift_r(p1[tig], p1[tig + 1], 16);
        const uint32_t a3 = __funnelshift_r(p1[4 + tig], p1[5 + tig], 16);
        const uint32_t bv0 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b0 * 32 + tig * 4]) : 0u;
        const uint32_t bv1 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b0 * 32 + 16 + tig * 4]) : 0u;
        int32_t d[4] = {0, 0, 0, 0};
        gr_mma_s8_m16n8k32(d, a0, a1, a2, a3, bv0, bv1);
        if (t0 < T) {
            const float dx0 = lo_d[t0][b0];
            acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
            acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
        }
        if (t1 < T) {
            const float dx1 = lo_d[t1][b0];
            acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
            acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
        }
    }
    // b1 (odd): (b1 * 34 - 2) % 4 == 0 -> qs are naturally 32-bit aligned (zero funnelshift!)
    {
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w0 + b1 * Q8B - 2);
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w1 + b1 * Q8B - 2);
        const float dw0 = q8_half(p0[0] >> 16);
        const float dw1 = q8_half(p1[0] >> 16);
        const uint32_t a0 = p0[1 + tig];
        const uint32_t a2 = p0[5 + tig];
        const uint32_t a1 = p1[1 + tig];
        const uint32_t a3 = p1[5 + tig];
        const uint32_t bv0 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b1 * 32 + tig * 4]) : 0u;
        const uint32_t bv1 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b1 * 32 + 16 + tig * 4]) : 0u;
        int32_t d[4] = {0, 0, 0, 0};
        gr_mma_s8_m16n8k32(d, a0, a1, a2, a3, bv0, bv1);
        if (t0 < T) {
            const float dx0 = lo_d[t0][b1];
            acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
            acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
        }
        if (t1 < T) {
            const float dx1 = lo_d[t1][b1];
            acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
            acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
        }
    }

    // A warp writes four pairs of tokens, then a warp reads all four streams for one token.
    p_acc[kh][t0][c0 ^ tig][g] = acc[0]; p_acc[kh][t0][c1 ^ tig][g] = acc[2];
    p_acc[kh][t1][c0 ^ tig][g] = acc[1]; p_acc[kh][t1][c1 ^ tig][g] = acc[3];
    __syncthreads();

    // 4. Epilogue (sw.w is now dead -> sw.mix reuses bytes 0..255 with 0 extra SMEM!)
    if (warp < T) {
        const int tk = warp;
        const int sc = lane >> 3;
        const int dd = lane & 7;
        const int r_idx = sc * N + d0 + dd;
        const int slot = sc ^ (tk >> 1);
        const float dot = (p_acc[0][tk][slot][dd] + p_acc[1][tk][slot][dd]) +
                          (p_acc[2][tk][slot][dd] + p_acc[3][tk][slot][dd]);
        const FusedGrArgs& a = m.a[tk];
        float rv = a.R[r_idx];
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[sc] / (float) HC);
            rv = fmaf(a.bo_prev[d0 + dd], gw, rv);
            a.R_out[r_idx] = rv;
        }
        const float wn = a.w_norm[r_idx];
        const float g0 = (rv * wn * rsS[tk][sc]) * sigmoidf_(dot);
        const float g1 = __shfl_down_sync(0xffffffffu, g0, 8);
        const float g2 = __shfl_down_sync(0xffffffffu, g0, 16);
        const float g3 = __shfl_down_sync(0xffffffffu, g0, 24);
        if (sc == 0) {
            float sum = 0.0f;
            sum += g0; sum += g1; sum += g2; sum += g3;
            const float mv = sum / (float) HC;
            a.mixed[d0 + dd] = mv;
            sw.mix[z][tk][dd] = mv;
        }
    }

    // 5. Q8_1 epilogue: 4-CTA DSM cluster (zero __threadfence, zero atomics, zero DRAM readback).
    // Trigger next kernel (router or dense proj) AFTER weight DMA + INT8 TC MMAs finish, overlapping
    // its launch + weight prefetch with our DSM cluster sync & Q8_1 store.
    pdl_trigger();
    if constexpr (CLUSTER_Q8) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        gr_cl_arrive();
        gr_cl_wait();
        const unsigned rank = gr_cl_rank();
        float xi = 0.0f;
        if (rank == z && warp < T) {
            const unsigned sr = (unsigned) (lane >> 3);
            const int dd = lane & 7;
            const float* pm = (sr == rank) ? &sw.mix[z][warp][0] : gr_cl_map(&sw.mix[z][warp][0], sr);
            xi = pm[dd];
        }
        gr_cl_arrive();
        gr_cl_wait();
        if (rank == z && warp < T) {
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            const float d = q8_1_finite(q81_div(amax, 127.0f));
            const int8_t q = q8_1_quant(xi, d, amax);
            GrQ81* y = reinterpret_cast<GrQ81*>(m.a[warp].q8_mixed) + (d0 / 32);
            y->qs[lane] = q;
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
#else
        __trap();   // guarded on host by binaryVersion >= 90 && ptxVersion >= 90
#endif
    } else {
        if (m.a[0].q8_mixed != nullptr) gr_q8_tail_n<4>(m, d0);
    }
#else
    (void) m; (void) part; (void) ssg;
#endif
}

static bool gr_pair16(const FusedGrArgs* a, float* scratch, cudaStream_t st) {
    if constexpr (N != 2048 || HC != 4 || LR != 256 || kFusedGrMaxT != 8) return false;
    constexpr int t = 8;
    if (!a[0].q8_down || !a[0].q8_up || !a[0].q8_cnt ||
        (reinterpret_cast<uintptr_t>(scratch) & 15u) ||
        (reinterpret_cast<uintptr_t>(a[0].q8_up) & 15u) ||
        hc_q8_tc_mode() != 1 || hc_q8_fast_mode() != 0 || fused_gr_hc_soa128_enabled() ||
        hc_q8_up_fast_mode() != 1 || !hc_q8_up_fast_sm80_ok() || !hc_q8_up_fast_cluster_ok<t, true>())
        return false;
    const char* ns = std::getenv("STRATA_GR_DOWN_NOSPILL");
    if (!ns || ns[0] != '1' || std::getenv("STRATA_GR_DOWN_RPW")) return false;
    GrPair args{};
    for (int z = 0; z < 2; ++z) {
        auto& m = args.slice[z];
        m.T = t; m.xn = scratch + (size_t) z * t * D;
        for (int k = 0; k < t; ++k) {
            auto& x = m.a[k];
            x = a[t * z + k];
            if (!x.R || !x.w_norm || !x.lo || !x.rs || !x.mixed || !x.q8_mixed ||
                (x.apply && (!x.R_out || !x.inj_prev || !x.bo_prev)) ||
                ((x.w_inject || x.q8_inject) && !x.inject_out) ||
                x.w_inject != a[0].w_inject || x.w_norm != a[0].w_norm ||
                x.q8_down != a[0].q8_down || x.q8_up != a[0].q8_up ||
                x.q8_inject != a[0].q8_inject || x.w_down != a[0].w_down || x.w_up != a[0].w_up) return false;
        }
        m.a[0].q8_cnt = a[0].q8_cnt;
    }
    float* ssg = scratch + (size_t) t * Q8_NKC * PR;
    cudaLaunchConfig_t cfg{};
    cudaLaunchAttribute attrs[2]{};
    cfg.gridDim = dim3(UP8_BLOCKS);
    cfg.blockDim = dim3(THREADS, 2);
    cfg.stream = st;
    cfg.attrs = attrs;
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim.x = 4;
    attrs[0].val.clusterDim.y = 1;
    attrs[0].val.clusterDim.z = 1;
    cfg.numAttrs = 1;
    auto up = gr_up_q8_tc_q4_fast_kernel_shared16<t, true, true>;
    if (pdl_scope() && pdl_launch_ok((const void*) up, st)) {
        attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[1].val.programmaticStreamSerializationAllowed = 1;
        ++cfg.numAttrs;
    }
    gr_down_q8_nospill_kernel_pair16<t, 2, true><<<dim3(LR / (WARPS * 2) + 1, Q8_NKC, 2), THREADS, 0, st>>>(args, scratch, ssg);
    gr_mid_q8_tc_q4_fast_kernel_pair16<t><<<dim3(t, 1, 2), THREADS, 0, st>>>(args, scratch, ssg);
    if (cudaGetLastError() != cudaSuccess || cudaLaunchKernelEx(&cfg, up, args, scratch, ssg) != cudaSuccess)
        throw std::runtime_error("GR paired launch failed after residual update");
    return true;
}
#endif

bool gr_pair_image(int device) {
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__) && CUDART_VERSION >= 13000
    int current=-1,cluster=0;
    if(cudaGetDevice(&current)!=cudaSuccess || device!=current ||
       cudaDeviceGetAttribute(&cluster,cudaDevAttrClusterLaunch,device)!=cudaSuccess || !cluster)return false;
    auto supports=[](auto kernel,int threads) {
        cudaFuncAttributes a{};
        if(cudaFuncGetAttributes(&a,kernel)!=cudaSuccess){(void)cudaGetLastError();return false;}
        return a.binaryVersion==120 && a.maxThreadsPerBlock>=threads;
    };
    return supports(gr_down_q8_nospill_kernel_pair16<8,2,true>,THREADS) &&
           supports(gr_mid_q8_tc_q4_fast_kernel_pair16<8>,THREADS) &&
           supports(gr_up_q8_tc_q4_fast_kernel_shared16<8,true,true>,2*THREADS);
#else
    (void)device;
    return false;
#endif
}

bool fused_gr_read_multi(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream, unsigned long long* stamp_buf,
                         int stamp_i0) {
    return fused_gr_read_planned({},a,n_tok,xn_scratch,stream,stamp_buf,stamp_i0);
}

bool fused_gr_read_planned(cuda_provider::GrSchedule schedule,const FusedGrArgs* a,int n_tok,
                          float* xn_scratch,void* stream,unsigned long long* stamp_buf,int stamp_i0) {
    (void)schedule;
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (n_tok >= strata::core::r9700_q4_dense_wmma_min_t() && n_tok <= kFusedGrWideT && a != nullptr && xn_scratch != nullptr &&
        (strata::core::r9700_q4_hc_wmma() || strata::core::r9700_q4_hc_fp16x2())) {
        if (n_tok <= 32) {
            bool q8_r97 = false;
            if (fused_gr_q8_r97_coop(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0, &q8_r97)) return q8_r97;
        } else {
            bool all_ok = true, all_q8 = true;
            for (int t0 = 0; t0 < n_tok && all_ok; t0 += 32) {
                const int nt = (n_tok - t0 > 32) ? 32 : (n_tok - t0);
                bool q8_s = false;
                all_ok = fused_gr_q8_r97_coop(a + t0, nt, xn_scratch + (size_t) t0 * HC * N, stream,
                                              (t0 == 0) ? stamp_buf : nullptr, stamp_i0, &q8_s);
                all_q8 = all_q8 && q8_s;
            }
            if (all_ok) return all_q8;
        }
        if (n_tok <= 16) {
            bool q8_r97 = false;
            if (fused_gr_q8_r97_wmma(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0, &q8_r97)) return q8_r97;
        } else {
            bool all_ok = true, all_q8 = true;
            for (int t0 = 0; t0 < n_tok && all_ok; t0 += 16) {
                const int nt = (n_tok - t0 > 16) ? 16 : (n_tok - t0);
                bool q8_s = false;
                all_ok = fused_gr_q8_r97_wmma(a + t0, nt, xn_scratch + (size_t) t0 * HC * N, stream,
                                              (t0 == 0) ? stamp_buf : nullptr, stamp_i0, &q8_s);
                all_q8 = all_q8 && q8_s;
            }
            if (all_ok) return all_q8;
        }
    }
    if (n_tok >= 1 && n_tok <= kFusedGrWideT && a != nullptr && (strata::core::r9700_q4_hc_r97() || strata::core::kqp_amd_dec())) {
        if (n_tok <= 32) {
            bool q8_r97 = false;
            if (fused_gr_q8_r97_coop_exact(a, n_tok, stream, stamp_buf, stamp_i0, &q8_r97)) return q8_r97;
        } else if (strata::core::kqp_r9700_active()) {
            bool all_ok = true, all_q8 = true;
            for (int t0 = 0; t0 < n_tok && all_ok; t0 += 32) {
                const int nt = (n_tok - t0 > 32) ? 32 : (n_tok - t0);
                bool q8_s = false;
                all_ok = fused_gr_q8_r97_coop_exact(a + t0, nt, stream, (t0 == 0) ? stamp_buf : nullptr, stamp_i0, &q8_s);
                all_q8 = all_q8 && q8_s;
            }
            if (all_ok) return all_q8;
        }
        if (n_tok <= 16) {
            bool q8_r97 = false;
            if (fused_gr_q8_r97_exact(a, n_tok, stream, stamp_buf, stamp_i0, &q8_r97)) return q8_r97;
        } else {
            bool q8_r97 = false;
            if (strata::core::kqp_amd_active() && fused_gr_q8_r97_exact_wide(a, n_tok, stream, stamp_buf, stamp_i0, &q8_r97)) return q8_r97;   // the wide launch is the KQP AMD switch's; off: the 16-token slices of 0.2.33
            bool all_ok = true, all_q8 = true;
            for (int t0 = 0; t0 < n_tok && all_ok; t0 += 16) {
                const int nt = (n_tok - t0 > 16) ? 16 : (n_tok - t0);
                bool q8_s = false;
                all_ok = fused_gr_q8_r97_exact(a + t0, nt, stream, (t0 == 0) ? stamp_buf : nullptr, stamp_i0, &q8_s);
                all_q8 = all_q8 && q8_s;
            }
            if (all_ok) return all_q8;
        }
    }
#endif
#if defined(__HIPCC__)
    if (n_tok >= strata::core::r9700_q4_hc_wide_min_t() && n_tok <= kFusedGrWideT &&
        a != nullptr && xn_scratch != nullptr && strata::core::r9700_q4_hc_wide()) {
        bool q8_r97 = false;
        if (fused_gr_q8_wide(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0, &q8_r97)) return q8_r97;
    }
#endif
    if (n_tok <= kFusedGrMaxT) return fused_gr_read_multi_slice(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0);
    if (n_tok > kFusedGrWideT || a == nullptr || xn_scratch == nullptr) {
        std::fprintf(stderr, "fused_gr_read_multi: invalid arguments (%d tokens)\n", n_tok);
        std::exit(1);
    }
#if !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    // CUDA EXACT mode (STRATA_KQP_PARALLEL=1 exact or STRATA_KQP_CUDA=1 exact):
    // Use fused_gr_q8_wide_exact_cuda (0.000000 ULP vs T<=8 gr_down_q8_fast_kernel + gr_up_q8_tc_kernel,
    // loading q8_up once for all T=9..128 tokens) and fall back to exact 8-token slices if unsupported.
    const bool cuda_kqp_exact = strata::core::kqp_parallel_exact()
#if STRATA_FUSED_GR_HAS_KQP_CUDA
                                || strata::core::kqp_cuda_active()
#endif
        ;
    if (cuda_kqp_exact) {
        bool q8_ex = false;
        if (fused_gr_q8_wide_exact_cuda(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0, &q8_ex)) return q8_ex;
    }
#else
    const bool cuda_kqp_exact = false;
#endif
    bool q8 = false;
    if (!cuda_kqp_exact && n_tok <= 64) {
        if (fused_gr_q8_wide(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0, &q8)) return q8;
    } else if (!cuda_kqp_exact) {
        // Chunk >64 tokens safely: if c0=0 runs fused_gr_q8_wide(64) (which may apply residual in-place),
        // handle any remaining chunk (including a <= kFusedGrMaxT tail) without ever re-running c0=0.
        bool q8_0 = false;
        if (fused_gr_q8_wide(a, 64, xn_scratch, stream, stamp_buf, stamp_i0, &q8_0)) {
            bool all_q8 = q8_0;
            unsigned long long* const d_tmp = (stamp_buf != nullptr) ? gr_stamp_tmp_ptr((cudaStream_t) stream) : nullptr;
            for (int c0 = 64; c0 < n_tok; c0 += 64) {
                const int ct = n_tok - c0 < 64 ? n_tok - c0 : 64;
                bool q8_s = false;
                if (ct > kFusedGrMaxT && fused_gr_q8_wide(a + c0, ct, xn_scratch + (size_t) c0 * D, stream, d_tmp, 0, &q8_s)) {
                    if (d_tmp != nullptr) gr_stamp_accum_down(stamp_buf, stamp_i0, d_tmp, (cudaStream_t) stream);
                    all_q8 = all_q8 && q8_s;
                } else {
                    for (int k0 = 0; k0 < ct; k0 += kFusedGrMaxT) {
                        const int kt = ct - k0 < kFusedGrMaxT ? ct - k0 : kFusedGrMaxT;
                        FusedGrArgs s[kFusedGrMaxT];
                        for (int k = 0; k < kt; ++k) s[k] = a[c0 + k0 + k];
                        s[0].q8_cnt = a[0].q8_cnt;
                        all_q8 = fused_gr_read_multi_slice(s, kt, xn_scratch + (size_t) (c0 + k0) * D, stream, d_tmp, 0) && all_q8;
                        if (d_tmp != nullptr) gr_stamp_accum_down(stamp_buf, stamp_i0, d_tmp, (cudaStream_t) stream);
                    }
                }
            }
            return all_q8;
        }
    }
#if !defined(__HIPCC__) && defined(STRATA_VERIFY_MAX_T) && STRATA_VERIFY_MAX_T >= 16
    {
        const int max_bf16tc_t = (STRATA_VERIFY_MAX_T >= 32 && (hc_bf16tc_ng4_on() || hc_bf16tc_sm120_on())) ? 32 : 24;
        if (n_tok > kFusedGrMaxT && hc_bf16tc_native_on() && bf16tc_wide_args_ok(a, n_tok, xn_scratch)) {
            if (n_tok <= max_bf16tc_t) {
                if (launch_bf16tc_wide(a, n_tok, xn_scratch, (cudaStream_t) stream, stamp_buf, stamp_i0))
                    return a[0].q8_mixed != nullptr;
            } else {
                // Chunk n_tok > max_bf16tc_t (e.g., T=48 -> 32+16, T=64 -> 32+32) into wide slices of <= max_bf16tc_t
                // instead of falling through to 8-token slices (saves ~1,700 graph nodes at T=64, 0-ULP bit-exact).
                if (launch_bf16tc_wide(a, max_bf16tc_t, xn_scratch, (cudaStream_t) stream, stamp_buf, stamp_i0)) {
                    bool all_q8 = (a[0].q8_mixed != nullptr);
                    unsigned long long* const d_tmp = (stamp_buf != nullptr)
                        ? gr_stamp_tmp_ptr((cudaStream_t) stream)
                        : nullptr;
                    for (int c0 = max_bf16tc_t; c0 < n_tok; c0 += max_bf16tc_t) {
                        const int ct = (n_tok - c0 < max_bf16tc_t) ? (n_tok - c0) : max_bf16tc_t;
                        bool handled = false;
                        if (ct > kFusedGrMaxT) {
                            FusedGrArgs ws[32];
                            for (int k = 0; k < ct; ++k) {
                                ws[k] = a[c0 + k];
                                ws[k].q8_cnt = a[0].q8_cnt;
                            }
                            if (launch_bf16tc_wide(ws, ct, xn_scratch + (size_t) c0 * D, (cudaStream_t) stream,
                                                   d_tmp, 0)) {
                                if (d_tmp != nullptr) gr_stamp_accum_down(stamp_buf, stamp_i0, d_tmp, (cudaStream_t) stream);
                                all_q8 = all_q8 && (a[0].q8_mixed != nullptr);
                                handled = true;
                            }
                        }
                        if (!handled) {
                            for (int k0 = 0; k0 < ct; k0 += kFusedGrMaxT) {
                                const int kt = (ct - k0 < kFusedGrMaxT) ? (ct - k0) : kFusedGrMaxT;
                                FusedGrArgs s[kFusedGrMaxT];
                                for (int k = 0; k < kt; ++k) s[k] = a[c0 + k0 + k];
                                s[0].q8_cnt = a[0].q8_cnt;
                                all_q8 = fused_gr_read_multi_slice(s, kt, xn_scratch + (size_t) (c0 + k0) * D,
                                                                   stream, d_tmp, 0) && all_q8;
                                if (d_tmp != nullptr) gr_stamp_accum_down(stamp_buf, stamp_i0, d_tmp, (cudaStream_t) stream);
                            }
                        }
                    }
                    return all_q8;
                }
            }
        }
    }
#endif
    unsigned long long* const d_tmp = (stamp_buf != nullptr && n_tok > kFusedGrMaxT)
        ? gr_stamp_tmp_ptr((cudaStream_t) stream)
        : nullptr;
    for (int c0 = 0; c0 < n_tok; c0 += kFusedGrMaxT) {
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__) && CUDART_VERSION >= 13000
        // Preserve the two ordered eight-row slices, sharing the up weights.
        // The verifier passes the same counter to each row. Other callers
        // with a token-zero-only counter stay on the slice fallback.
        if (schedule.pair(n_tok,stamp_buf!=nullptr) && n_tok-c0>=16 &&
            c0%16==0 && a[c0].q8_cnt==a[0].q8_cnt &&
            gr_pair16(a+c0,xn_scratch+(size_t)c0*D,(cudaStream_t)stream)) {
            c0 += 16-kFusedGrMaxT;
            q8 = true;
            continue;
        }
#endif
        const int ct = n_tok - c0 < kFusedGrMaxT ? n_tok - c0 : kFusedGrMaxT;
        FusedGrArgs s[kFusedGrMaxT];
        for (int k = 0; k < ct; ++k) s[k] = a[c0 + k];
        s[0].q8_cnt = a[0].q8_cnt;
        if (c0 == 0) {
            q8 = fused_gr_read_multi_slice(s, ct, xn_scratch + (size_t) c0 * D, stream, stamp_buf, stamp_i0);
        } else {
            q8 = fused_gr_read_multi_slice(s, ct, xn_scratch + (size_t) c0 * D, stream, d_tmp, 0);
            if (d_tmp != nullptr) gr_stamp_accum_down(stamp_buf, stamp_i0, d_tmp, (cudaStream_t) stream);
        }
    }
    return q8;
}

bool fused_gr_bf16tc_wide_active() noexcept {
#if !defined(__HIPCC__) && defined(STRATA_VERIFY_MAX_T) && STRATA_VERIFY_MAX_T >= 16
    return hc_bf16tc_native_on();
#else
    return false;
#endif
}

bool fused_gr_bf16tc_sm120_active() noexcept {
#if !defined(__HIPCC__)
    return hc_bf16tc_sm120_on();
#else
    return false;
#endif
}

int fused_gr_bf16tc_wide_cap() noexcept {
#if !defined(__HIPCC__) && defined(STRATA_VERIFY_MAX_T) && STRATA_VERIFY_MAX_T >= 16
    if (!hc_bf16tc_native_on()) return 0;
    const int cap = (STRATA_VERIFY_MAX_T >= 32 && (hc_bf16tc_ng4_on() || hc_bf16tc_sm120_on())) ? 32 : 24;
    return cap < STRATA_VERIFY_MAX_T ? cap : STRATA_VERIFY_MAX_T;
#else
    return 0;
#endif
}

void fused_gr_bf16tc_prewarm(void* stream) {
#if !defined(__HIPCC__)
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return;
    }
    if (!hc_bf16tc_native_on()) return;
    cudaStream_t st = (cudaStream_t) stream;
    (void) hc_bf16tc_fuse_done_ptr(st);
#if defined(STRATA_VERIFY_MAX_T) && STRATA_VERIFY_MAX_T >= 32
    if (hc_bf16tc_ng4_on() || hc_bf16tc_sm120_on()) {
        (void) ensure_bf16tc_wide_down_smem<4>(dev, false);
        (void) ensure_bf16tc_wide_down_smem<4>(dev, true);
        (void) ensure_bf16tc_wide_fuse_red_smem<4>(dev, false);
        (void) ensure_bf16tc_wide_fuse_red_smem<4>(dev, true);
    }
#endif
#else
    (void) stream;
#endif
}

bool fused_gr_bf16tc_sm120_selftest(bool verbose) {
#if defined(__HIPCC__)
    (void) verbose;
    return true;
#else
    if constexpr (N != 2048 || HC != 4 || LR != 256) {
        (void) verbose;
        return true;
    } else {
    if (!hc_bf16tc_native_on()) return true;
    struct ScopedSm120Override {
        int prev = -1;
        ScopedSm120Override() : prev(g_bf16tc_sm120_override) {}
        ~ScopedSm120Override() { g_bf16tc_sm120_override = prev; }
    } ov_guard;

    g_bf16tc_sm120_override = 1;
    fused_gr_bf16tc_prewarm(nullptr);
    constexpr int MAX_T = kFusedGrWideT < 64 ? kFusedGrWideT : 64;
    constexpr size_t kQRowB = (size_t) (N / 32) * sizeof(GrQ81);
    std::mt19937 rng(20261223u);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<uint16_t> h_down((size_t) LR * D), h_up((size_t) D * LR), h_inj((size_t) HC * D);
    std::vector<float> h_norm(D), h_r0((size_t) MAX_T * D), h_r1((size_t) MAX_T * D), h_r2((size_t) MAX_T * D);
    std::vector<float> h_bo((size_t) MAX_T * N), h_ip((size_t) MAX_T * HC), h_inj_sent((size_t) MAX_T * HC, -73.25f);
    for (auto& w : h_down) w = bf16_from_f32(0.02f * nd(rng));
    for (auto& w : h_up) w = bf16_from_f32(0.05f * nd(rng));
    for (auto& w : h_inj) w = bf16_from_f32(0.02f * nd(rng));
    for (auto& w : h_norm) w = 1.0f + 0.1f * nd(rng);
    for (size_t i = 0; i < h_r0.size(); ++i) {
        h_r0[i] = nd(rng);
        h_r1[i] = -0.7f * h_r0[i] + 0.11f;
        h_r2[i] = 0.45f * h_r0[i] - 0.19f;
    }
    for (auto& x : h_bo) x = 0.5f * nd(rng);
    for (auto& x : h_ip) x = 1.5f * nd(rng);

    uint16_t *d_down = nullptr, *d_up = nullptr, *d_inj = nullptr;
    float *d_norm = nullptr, *d_r = nullptr, *d_bo = nullptr, *d_ip = nullptr, *d_xn = nullptr;
    float *d_lo = nullptr, *d_rs = nullptr, *d_inj_out = nullptr, *d_mix = nullptr;
    uint8_t* d_q = nullptr;
    unsigned* d_cnt = nullptr;
    cudaStream_t st = nullptr;
    auto cleanup = [&] {
        if (st) { cudaStreamSynchronize(st); cudaStreamDestroy(st); }
        cudaFree(d_down); cudaFree(d_up); cudaFree(d_inj); cudaFree(d_norm);
        cudaFree(d_r); cudaFree(d_bo); cudaFree(d_ip); cudaFree(d_xn);
        cudaFree(d_lo); cudaFree(d_rs); cudaFree(d_inj_out); cudaFree(d_mix);
        cudaFree(d_q); cudaFree(d_cnt);
        (void) cudaGetLastError();
    };
    if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess ||
        cudaMalloc(&d_down, h_down.size() * 2) != cudaSuccess ||
        cudaMalloc(&d_up, h_up.size() * 2) != cudaSuccess ||
        cudaMalloc(&d_inj, h_inj.size() * 2) != cudaSuccess ||
        cudaMalloc(&d_norm, h_norm.size() * 4) != cudaSuccess ||
        cudaMalloc(&d_r, (size_t) MAX_T * D * 4) != cudaSuccess ||
        cudaMalloc(&d_bo, (size_t) MAX_T * N * 4) != cudaSuccess ||
        cudaMalloc(&d_ip, (size_t) MAX_T * HC * 4) != cudaSuccess ||
        cudaMalloc(&d_xn, (size_t) MAX_T * D * 4) != cudaSuccess ||
        cudaMalloc(&d_lo, (size_t) MAX_T * LR * 4) != cudaSuccess ||
        cudaMalloc(&d_rs, (size_t) MAX_T * HC * 4) != cudaSuccess ||
        cudaMalloc(&d_inj_out, (size_t) MAX_T * HC * 4) != cudaSuccess ||
        cudaMalloc(&d_mix, (size_t) MAX_T * N * 4) != cudaSuccess ||
        cudaMalloc(&d_q, (size_t) MAX_T * kQRowB) != cudaSuccess ||
        cudaMalloc(&d_cnt, (size_t) (N / 32) * sizeof(unsigned)) != cudaSuccess ||
        cudaMemcpy(d_down, h_down.data(), h_down.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_up, h_up.data(), h_up.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_inj, h_inj.data(), h_inj.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_norm, h_norm.data(), h_norm.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_bo, h_bo.data(), h_bo.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_ip, h_ip.data(), h_ip.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        cleanup();
        return false;
    }

    struct Snap {
        std::vector<float> r_out, rs, lo, inj, mix;
        std::vector<uint8_t> q8;
        bool wrote_q8 = false;
    };
    auto make_args = [&](int tt, bool apply, bool has_inj, bool want_q8) {
        std::vector<FusedGrArgs> fa((size_t) tt);
        for (int k = 0; k < tt; ++k) {
            fa[(size_t) k].R = d_r + (size_t) k * D;
            fa[(size_t) k].R_out = d_r + (size_t) k * D;
            fa[(size_t) k].apply = apply;
            fa[(size_t) k].bo_prev = d_bo + (size_t) k * N;
            fa[(size_t) k].inj_prev = d_ip + (size_t) k * HC;
            fa[(size_t) k].w_norm = d_norm;
            fa[(size_t) k].w_down = d_down;
            fa[(size_t) k].w_up = d_up;
            fa[(size_t) k].w_inject = has_inj ? d_inj : nullptr;
            fa[(size_t) k].eps = 1e-6f;
            fa[(size_t) k].lo = d_lo + (size_t) k * LR;
            fa[(size_t) k].rs = d_rs + (size_t) k * HC;
            fa[(size_t) k].inject_out = has_inj ? (d_inj_out + (size_t) k * HC) : nullptr;
            fa[(size_t) k].mixed = d_mix + (size_t) k * N;
            fa[(size_t) k].q8_mixed = want_q8 ? (d_q + (size_t) k * kQRowB) : nullptr;
            fa[(size_t) k].q8_cnt = d_cnt;
        }
        return fa;
    };
    auto read_snap = [&](int tt, bool wrote_q8) {
        Snap s;
        s.wrote_q8 = wrote_q8;
        s.r_out.resize((size_t) tt * D);
        s.rs.resize((size_t) tt * HC);
        s.lo.resize((size_t) tt * LR);
        s.inj.resize((size_t) tt * HC);
        s.mix.resize((size_t) tt * N);
        s.q8.resize((size_t) tt * kQRowB);
        cudaMemcpy(s.r_out.data(), d_r, s.r_out.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(s.rs.data(), d_rs, s.rs.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(s.lo.data(), d_lo, s.lo.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(s.inj.data(), d_inj_out, s.inj.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(s.mix.data(), d_mix, s.mix.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(s.q8.data(), d_q, s.q8.size(), cudaMemcpyDeviceToHost);
        return s;
    };
    auto run_mode = [&](int mode, int tt, const std::vector<float>& hr, bool apply, bool has_inj, bool want_q8, int poison) {
        g_bf16tc_sm120_override = mode;
        auto fa = make_args(tt, apply, has_inj, want_q8);
        cudaMemcpyAsync(d_r, hr.data(), (size_t) tt * D * 4, cudaMemcpyHostToDevice, st);
        cudaMemsetAsync(d_xn, poison, (size_t) tt * D * 4, st);
        cudaMemsetAsync(d_lo, poison, (size_t) tt * LR * 4, st);
        cudaMemsetAsync(d_rs, poison, (size_t) tt * HC * 4, st);
        if (!has_inj) {
            cudaMemcpyAsync(d_inj_out, h_inj_sent.data(), (size_t) tt * HC * 4, cudaMemcpyHostToDevice, st);
        } else {
            cudaMemsetAsync(d_inj_out, poison, (size_t) tt * HC * 4, st);
        }
        cudaMemsetAsync(d_mix, poison, (size_t) tt * N * 4, st);
        cudaMemsetAsync(d_q, poison, (size_t) tt * kQRowB, st);
        cudaMemsetAsync(d_cnt, 0, (size_t) (N / 32) * sizeof(unsigned), st);
        const bool wq = fused_gr_read_multi(fa.data(), tt, d_xn, st);
        cudaStreamSynchronize(st);
        return read_snap(tt, wq);
    };
    auto cmp_exact = [](const Snap& ref, const Snap& got, bool has_inj, bool want_q8, size_t* bit_diffs) {
        auto count_f = [](const std::vector<float>& a, const std::vector<float>& b) -> size_t {
            size_t d = 0;
            for (size_t i = 0; i < a.size(); ++i) {
                uint32_t u1, u2;
                std::memcpy(&u1, &a[i], 4);
                std::memcpy(&u2, &b[i], 4);
                if (u1 != u2 || !std::isfinite(b[i])) ++d;
            }
            return d;
        };
        size_t d = count_f(ref.r_out, got.r_out) + count_f(ref.rs, got.rs) +
                   count_f(ref.lo, got.lo) + count_f(ref.mix, got.mix);
        if (has_inj) d += count_f(ref.inj, got.inj);
        if (want_q8 && std::memcmp(ref.q8.data(), got.q8.data(), ref.q8.size()) != 0) ++d;
        if (ref.wrote_q8 != got.wrote_q8) ++d;
        if (bit_diffs) *bit_diffs = d;
        return d == 0;
    };

    bool all_ok = true;
    const int test_ts[] = {1, 2, 4, 7, 8, 9, 12, 16, 24, 25, 32, 48, 64};
    for (int tt : test_ts) {
        if (tt > MAX_T) continue;
        const Snap ref = run_mode(0, tt, h_r0, true, true, true, 0x5a);
        for (int mode : {1, 2}) {
            const Snap got = run_mode(mode, tt, h_r0, true, true, true, 0xa5);
            size_t diffs = 0;
            const bool ok = ref.wrote_q8 && cmp_exact(ref, got, true, true, &diffs);
            if (!ok) all_ok = false;
            if (verbose) {
                std::fprintf(stderr, "strata hc: BF16TC_SM120=%d 0-ULP T=%2d: %s (bit_diff=%zu)\n",
                             mode, tt, ok ? "PASS" : "FAIL", diffs);
            }
        }
    }
    // Edge cases: apply=false, w_inject=nullptr, q8_mixed=nullptr at T=8 and max T across modes 1, 2.
    const int edge_ts[2] = {8, MAX_T};
    for (int ei = 0; ei < 2; ++ei) {
        const int et = edge_ts[ei];
        if (ei == 1 && et <= 8) continue;
        for (int ec = 0; ec < 3; ++ec) {
            const bool apply = (ec != 0);
            const bool has_inj = (ec != 1);
            const bool want_q8 = (ec != 2);
            const Snap ref = run_mode(0, et, h_r0, apply, has_inj, want_q8, 0x5a);
            for (int mode : {1, 2}) {
                const Snap got = run_mode(mode, et, h_r0, apply, has_inj, want_q8, 0xa5);
                size_t diffs = 0;
                bool ok = (got.wrote_q8 == want_q8) && cmp_exact(ref, got, has_inj, want_q8, &diffs);
                if (!apply && std::memcmp(got.r_out.data(), h_r0.data(), got.r_out.size() * 4) != 0) ok = false;
                if (!has_inj) {
                    for (float v : got.inj) if (v != -73.25f) { ok = false; break; }
                }
                if (!ok) all_ok = false;
                if (verbose) {
                    std::fprintf(stderr, "strata hc: BF16TC_SM120=%d edge T=%2d(apply=%d inj=%d q8=%d): %s (bit_diff=%zu)\n",
                                 mode, et, (int) apply, (int) has_inj, (int) want_q8, ok ? "PASS" : "FAIL", diffs);
                }
            }
        }
    }
    // CUDA Graph capture + 3x replay with PDL scope enabled and mutated inputs across modes 1, 2.
    {
        const bool prev_pdl = pdl_scope();
        pdl_scope() = true;
        const std::vector<float>* inputs[3] = {&h_r0, &h_r1, &h_r2};
        const int g_ts[] = {8, 16, 32, 64};
        for (int mode : {1, 2}) {
            for (int gt : g_ts) {
                if (gt > MAX_T) continue;
                g_bf16tc_sm120_override = mode;
                auto ga = make_args(gt, true, true, true);
                cudaGraph_t gg = nullptr;
                cudaGraphExec_t gx = nullptr;
                bool g_ok = cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
                bool gw = false;
                if (g_ok) {
                    gw = fused_gr_read_multi(ga.data(), gt, d_xn, st);
                    g_ok = gw && cudaStreamEndCapture(st, &gg) == cudaSuccess &&
                           cudaGraphInstantiate(&gx, gg, nullptr, nullptr, 0) == cudaSuccess;
                }
                Snap prev_g;
                for (int rep = 0; rep < 3 && g_ok; ++rep) {
                    const auto& in_r = *inputs[rep];
                    cudaMemcpyAsync(d_r, in_r.data(), (size_t) gt * D * 4, cudaMemcpyHostToDevice, st);
                    cudaMemsetAsync(d_xn, 0x5a + rep, (size_t) gt * D * 4, st);
                    cudaMemsetAsync(d_lo, 0x5a + rep, (size_t) gt * LR * 4, st);
                    cudaMemsetAsync(d_rs, 0x5a + rep, (size_t) gt * HC * 4, st);
                    cudaMemsetAsync(d_inj_out, 0x5a + rep, (size_t) gt * HC * 4, st);
                    cudaMemsetAsync(d_mix, 0x5a + rep, (size_t) gt * N * 4, st);
                    cudaMemsetAsync(d_q, 0x5a + rep, (size_t) gt * kQRowB, st);
                    cudaMemsetAsync(d_cnt, 0, (size_t) (N / 32) * sizeof(unsigned), st);
                    g_ok = cudaGraphLaunch(gx, st) == cudaSuccess && cudaStreamSynchronize(st) == cudaSuccess;
                    const Snap got = read_snap(gt, gw);
                    const Snap ref = run_mode(0, gt, in_r, true, true, true, 0xa5);
                    size_t diffs = 0;
                    g_ok = g_ok && cmp_exact(ref, got, true, true, &diffs);
                    if (rep > 0 && std::memcmp(prev_g.mix.data(), got.mix.data(), got.mix.size() * 4) == 0) g_ok = false;
                    prev_g = got;
                }
                if (gx) cudaGraphExecDestroy(gx);
                if (gg) cudaGraphDestroy(gg);
                if (!g_ok) all_ok = false;
                if (verbose) {
                    std::fprintf(stderr, "strata hc: BF16TC_SM120=%d graph+PDL 3x replay 0-ULP T=%2d: %s\n",
                                 mode, gt, g_ok ? "PASS" : "FAIL");
                }
            }
        }
        pdl_scope() = prev_pdl;
    }

    cleanup();
    return all_ok;
    }
#endif
}

// STRATA_HC_Q8 on a bf16 pack: one warp a Q8_0 block, ggml's reference rounding (d = amax / 127 as fp16, q = round(x * (1 / d)))
__global__ void __launch_bounds__(256) gr_quantize_q8_0_kernel(const uint16_t* __restrict__ w, uint8_t* __restrict__ out, int64_t nb) {
    const int64_t b = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= nb) return;
    const float v = __uint_as_float((uint32_t) w[b * 32 + lane] << 16);
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
    uint8_t* o = out + b * 34;
    if (lane == 0) {
        // Avoid nvcc/ptxas lowering __half_as_ushort(__float2half_rn(d)) + u8 byte store to F2I.U8.F16.TRUNC (see f16_bits.hpp).
        const uint16_t h = strata::kernels::f16_from_f32(d);
        o[0] = (uint8_t) (h & 255u);
        o[1] = (uint8_t) (h >> 8);
    }
    o[2 + lane] = (uint8_t) (int8_t) lrintf(roundf(v * id));
}

__global__ void __launch_bounds__(256) gr_dequant_q8_0_kernel(const uint8_t* __restrict__ q8, uint16_t* __restrict__ out, int64_t nb) {
    const int64_t b = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= nb) return;
    const uint8_t* p = q8 + b * 34;
    const float d = __half2float(__ushort_as_half((unsigned short) (p[0] | (p[1] << 8))));
    out[b * 32 + lane] = bf16_from_f32(d * (float) (int8_t) p[2 + lane]);
}

static bool hc_soa128_sm75_enabled() {
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
    if constexpr (N != 2048 || HC != 4 || LR != 256) return false;
    static const int env = [] {
        const char* v = std::getenv("STRATA_HC_SOA128_SM75");
        return (v != nullptr && v[0] == '1' && v[1] == '\0') ? 1 : 0;
    }();
    if (!env) return false;
    if (kFusedGrWideT > kFusedGrMaxT && hc_wide_enabled()) return false;
    static std::atomic<int> ok[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    int cur = ok[dev].load(std::memory_order_acquire);
    if (cur == 0) {
        int ma = 0, mi = 0;
        const bool good = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                          ma == 7 && mi >= 5;
        if (!good) (void) cudaGetLastError();
        cur = good ? 1 : -1;
        ok[dev].store(cur, std::memory_order_release);
    }
    return cur > 0;
#else
    return false;
#endif
}

bool fused_gr_hc_soa128_enabled() {
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
    if (hc_soa128_sm75_enabled()) return true;
    const char* v = std::getenv("STRATA_HC_SOA128");
    if (v == nullptr || v[0] != '1' || v[1] != '\0') return false;
    // Wide down quantizes normalized activations to Q8_1; SoA slices use FP32.
    // Keep AoS at load time whenever a later window can take the wide path.
    if (kFusedGrWideT > kFusedGrMaxT && hc_wide_enabled()) return false;
    // Require tc_mode == 1 so STRATA_HC_Q8_TC=0|2 never repacks in-place and then falls through to AoS kernels.
    return hc_q8_tc_mode() == 1 && hc_soa128_device_ok();
#else
    return false;
#endif
}

bool fused_gr_hc_soa128_repack_inplace(uint8_t* q8_dev, int64_t ne0, int64_t ne1, bool is_up, void* stream) {
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
    if (!q8_dev || ((reinterpret_cast<uintptr_t>(q8_dev) & 15u) != 0) || !fused_gr_hc_soa128_enabled()) return false;
    if constexpr (N != 2048 || HC != 4 || LR != 256) return false;
    if (!is_up && (ne0 != D || ne1 != LR)) return false;
    if (is_up && (ne0 != LR || ne1 != D)) return false;
    const bool sm75 = hc_soa128_sm75_enabled();
    const size_t bytes = (size_t) (ne0 / 32) * (size_t) Q8B * (size_t) ne1;
    uint8_t* tmp = nullptr;
    if (cudaMalloc(&tmp, bytes) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    cudaStream_t st = (cudaStream_t) stream;
    if (!is_up) {
        const unsigned blocks = (unsigned) ((LR * Q8_NKC * 32 + 255) / 256);
        gr_repack_hc_down_soa128_kernel<<<blocks, 256, 0, st>>>(q8_dev, tmp);
    } else if (sm75) {
        gr_repack_hc_up_fp32_soa128_kernel<<<(unsigned) UP_SOA_BLOCKS, UP_SOA_THREADS, 0, st>>>(q8_dev, tmp);
    } else {
        gr_repack_hc_up4_soa128_kernel<<<(unsigned) (N / 4), 128, 0, st>>>(q8_dev, tmp);
    }
    const bool ok = (cudaGetLastError() == cudaSuccess) &&
                    (cudaMemcpyAsync(q8_dev, tmp, bytes, cudaMemcpyDeviceToDevice, st) == cudaSuccess) &&
                    (cudaStreamSynchronize(st) == cudaSuccess);
    cudaFree(tmp);
    if (!ok) { (void) cudaGetLastError(); return false; }
    {
        static bool logged_sm75 = false;
        if (sm75 && !logged_sm75) {
            logged_sm75 = true;
            std::fprintf(stderr, "strata hc: STRATA_HC_SOA128_SM75=1 repacking HC Q8_0 weights to coalesced SoA128 (FP32-exact, +0 MiB)\n");
        }
        std::lock_guard<std::mutex> lk(hc_soa128_mu());
        hc_soa128_map()[q8_dev] = is_up ? (sm75 ? 3 : 2) : 1;
    }
    return true;
#else
    (void) q8_dev; (void) ne0; (void) ne1; (void) is_up; (void) stream;
    return false;
#endif
}

void fused_gr_hc_soa128_unregister(const void* q8_dev) {
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
    if (!q8_dev) return;
    std::lock_guard<std::mutex> lk(hc_soa128_mu());
    hc_soa128_map().erase(q8_dev);
#else
    (void) q8_dev;
#endif
}

void fused_gr_dequant_q8_0(const uint8_t* q8, uint16_t* bf16, int64_t n_blocks, void* stream) {
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
    const int kind = hc_soa128_lookup(q8);
    if (kind == 1) {
        gr_dequant_hc_soa_down_kernel<<<(unsigned) ((n_blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(q8, bf16, n_blocks);
        return;
    }
    if (kind == 2) {
        gr_dequant_hc_soa_up4_kernel<<<(unsigned) ((n_blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(q8, bf16, n_blocks);
        return;
    }
    if (kind == 3) {
        gr_dequant_hc_soa_up_fp32_kernel<<<(unsigned) ((n_blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(q8, bf16, n_blocks);
        return;
    }
#endif
    gr_dequant_q8_0_kernel<<<(unsigned) ((n_blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(q8, bf16, n_blocks);
}

void fused_gr_quantize_q8_0(const uint16_t* bf16, uint8_t* out, int64_t n_blocks, void* stream) {
    gr_quantize_q8_0_kernel<<<(unsigned) ((n_blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(bf16, out, n_blocks);
}

bool fused_gr_supported(int64_t n_embd, int64_t hc, int64_t hc_lr) {
    return n_embd == N && hc == HC && hc_lr == LR;
}

void fused_gr_read(const FusedGrArgs& a, void* stream) {
    if (!a.R || !a.w_norm || !a.w_down || !a.w_up || !a.lo || !a.rs || !a.mixed ||
        (a.w_inject && !a.inject_out) || (a.apply && (!a.bo_prev || !a.inj_prev || !a.R_out)) ||
        (a.apply && a.inj_prev == a.inject_out)) {
        std::fprintf(stderr, "fused_gr_read: invalid arguments\n");
        std::exit(1);
    }
    cudaStream_t st = (cudaStream_t) stream;
    constexpr size_t down_smem = kDownDynXn ? (size_t) D * 4 : 0;
    if (kDownDynXn) {
        static bool done[64] = {};   // the attribute belongs to each device, not the process (a layer split runs this on several cards)
        set_attr_once_per_device(done, [] {
            cudaFuncSetAttribute(gr_down_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) down_smem);
            cudaFuncSetAttribute(gr_down_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) down_smem);
        });
    }
    if (a.s_down != nullptr) {   // STRATA_HC_REQ8
        gr_down_kernel<true><<<DOWN_BLOCKS + 1, THREADS, down_smem, st>>>(a);
        gr_up_kernel<true><<<UP_BLOCKS, THREADS, 0, st>>>(a);
    } else {
        gr_down_kernel<<<DOWN_BLOCKS + 1, THREADS, down_smem, st>>>(a);
        gr_up_kernel<<<UP_BLOCKS, THREADS, 0, st>>>(a);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fused_gr_read: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}


namespace {

/// The plain read, split, staged and (for one token) the single-token read on random bf16 weights and random inputs,
/// 1..8 tokens, with and without the pending write; every output of split and staged compared with the plain read's
/// bit for bit (and the plain read's with the single-token read's).  `why[v]` gets the first difference of variant
/// v; false if the check itself could not run.  With `v70` (CUDA, STRATA_GR_V70=1 on a Volta card) the token-split
/// read also runs under each of the three variants and is compared bit for bit with that variant's default read at
/// every token count: *v70 = 2 when all agree, 1 when one differs or the check failed (`v70_why`), 0 when not run.
bool fused_gr_selftest(bool ok_variant[4], std::string why[4], int* v70 = nullptr, std::string* v70_why = nullptr) {
    constexpr int TM = kFusedGrMaxT;
    constexpr int NV = 7;   // sets: 0 = plain, 1 = split, 2 = staged, 3 = single-token, 4..6 = STRATA_GR_V70 under 0..2
#if !defined(__HIPCC__)
    const bool chk70 = v70 != nullptr && gr_v70_wanted();
#else
    const bool chk70 = false;
#endif
    const int nv = chk70 ? NV : 4;                    // the V70 sets only when that read is checked
    if (v70 != nullptr) *v70 = 0;
    std::mt19937 rng(20260930u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> h_down((size_t) LR * D), h_up((size_t) D * LR), h_inj((size_t) HC * D);
    std::vector<float> h_norm(D), h_R((size_t) TM * D), h_bo((size_t) TM * N), h_ip((size_t) TM * HC);
    for (auto& w : h_down) w = bf16_from_f32(0.02f * nd(rng));
    for (auto& w : h_up) w = bf16_from_f32(0.05f * nd(rng));
    for (auto& w : h_inj) w = bf16_from_f32(0.02f * nd(rng));
    for (auto& w : h_norm) w = 1.0f + 0.1f * nd(rng);
    for (auto& x : h_R) x = nd(rng);
    for (auto& x : h_bo) x = 0.5f * nd(rng);
    for (auto& x : h_ip) x = 2.0f * nd(rng);
    for (int v = 0; v < 4; ++v) { ok_variant[v] = v == 1; why[v].clear(); }

    const size_t n_set = (size_t) TM * (D + D + LR + HC + HC + N);   // R_out, xn, lo, rs, inject, mixed (floats)
    const size_t bytes = h_down.size() * 2 + h_up.size() * 2 + h_inj.size() * 2 +
                         (h_norm.size() + h_R.size() + h_bo.size() + h_ip.size() + nv * n_set) * 4 + 32 * 256;
    uint8_t* base = nullptr;
    if (cudaMalloc((void**) &base, bytes) != cudaSuccess) {
        cudaGetLastError();
        why[0] = "no room for the check (" + std::to_string(bytes >> 20) + " MiB)";
        if (chk70) {
            *v70 = 1;
            if (v70_why != nullptr) *v70_why = "the check could not run (" + why[0] + ")";
        }
        return false;
    }
    size_t off = 0;
    auto take = [&](size_t b) { void* p = base + off; off += (b + 255) / 256 * 256; return p; };
    uint16_t* d_down = (uint16_t*) take(h_down.size() * 2);
    uint16_t* d_up = (uint16_t*) take(h_up.size() * 2);
    uint16_t* d_inj = (uint16_t*) take(h_inj.size() * 2);
    float* d_norm = (float*) take(h_norm.size() * 4);
    float* d_R = (float*) take(h_R.size() * 4);
    float* d_bo = (float*) take(h_bo.size() * 4);
    float* d_ip = (float*) take(h_ip.size() * 4);
    struct Set { float *R_out, *xn, *lo, *rs, *inj, *mixed; } set[NV] = {};
    for (int v = 0; v < nv; ++v) {
        Set& x = set[v];
        x.R_out = (float*) take((size_t) TM * D * 4); x.xn = (float*) take((size_t) TM * D * 4);
        x.lo = (float*) take((size_t) TM * LR * 4); x.rs = (float*) take((size_t) TM * HC * 4);
        x.inj = (float*) take((size_t) TM * HC * 4); x.mixed = (float*) take((size_t) TM * N * 4);
    }
    cudaStream_t st = nullptr;
    bool ok = off <= bytes && cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess &&
              cudaMemcpyAsync(d_down, h_down.data(), h_down.size() * 2, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(d_up, h_up.data(), h_up.size() * 2, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(d_inj, h_inj.data(), h_inj.size() * 2, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(d_norm, h_norm.data(), h_norm.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(d_R, h_R.data(), h_R.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(d_bo, h_bo.data(), h_bo.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(d_ip, h_ip.data(), h_ip.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess;
    if (!ok) why[0] = "setting up the check failed";
    std::vector<float> h1, h2;
    // true when equal; false with the first difference in `w` (or a read-back failure in `ok`)
    auto same = [&](const float* d1, const float* d2, size_t n, const char* what, int T, int apply, std::string& w) {
        h1.resize(n);
        h2.resize(n);
        if (cudaMemcpyAsync(h1.data(), d1, n * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaMemcpyAsync(h2.data(), d2, n * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess) {
            why[0] = "reading back the check failed";
            ok = false;
            return false;
        }
        for (size_t i = 0; i < n; ++i) {
            uint32_t u1, u2;
            std::memcpy(&u1, &h1[i], 4);
            std::memcpy(&u2, &h2[i], 4);
            if (u1 != u2) {
                char buf[192];
                std::snprintf(buf, sizeof buf, "%s differs for %d token(s)%s at %zu (%08x, not %08x)", what, T,
                              apply ? " with the pending write" : "", i, u2, u1);
                w = buf;
                return false;
            }
        }
        return true;
    };
    auto all_same = [&](const Set& s1, const Set& s2, int T, int apply, std::string& w) {
        return same(s1.lo, s2.lo, (size_t) T * LR, "lo", T, apply, w) &&
               same(s1.rs, s2.rs, (size_t) T * HC, "rs", T, apply, w) &&
               same(s1.inj, s2.inj, (size_t) T * HC, "inject", T, apply, w) &&
               same(s1.mixed, s2.mixed, (size_t) T * N, "mixed", T, apply, w) &&
               same(s1.R_out, s2.R_out, (size_t) T * D, "R", T, apply, w);
    };
    ok_variant[2] = ok_variant[3] = ok;
    bool single_ok = ok;
    bool ok70 = ok;
    std::string w70;
    for (int apply = 0; apply < 2 && ok; ++apply) {
        for (int T = 1; T <= TM && ok; ++T) {
            FusedGrArgs a[NV][TM];
            for (int v = 0; v < nv; ++v) {
                const size_t span = (size_t) ((uint8_t*) (set[v].mixed + (size_t) TM * N) - (uint8_t*) set[v].R_out);
                ok = ok && cudaMemsetAsync(set[v].R_out, 0xFF, span, st) == cudaSuccess;   // the whole set
                for (int k = 0; k < T; ++k) {
                    FusedGrArgs& x = a[v][k];
                    x.R = d_R + (size_t) k * D; x.R_out = set[v].R_out + (size_t) k * D; x.apply = apply != 0;
                    x.bo_prev = d_bo + (size_t) k * N; x.inj_prev = d_ip + (size_t) k * HC;
                    x.w_norm = d_norm; x.w_down = d_down; x.w_up = d_up; x.w_inject = d_inj; x.eps = 1e-6f;
                    x.lo = set[v].lo + (size_t) k * LR; x.rs = set[v].rs + (size_t) k * HC;
                    x.inject_out = set[v].inj + (size_t) k * HC; x.mixed = set[v].mixed + (size_t) k * N;
                }
            }
            for (int v = 0; v < 3; ++v) {
                GrMulti m;
                for (int k = 0; k < T; ++k) m.a[k] = a[v][k];
                m.xn = set[v].xn;
                m.T = T;
                launch_multi(m, v + 1, st, nullptr, 0, false, false);   // the default read, never the STRATA_GR_V70 one
            }
            for (int v = 4; v < nv; ++v) {                      // STRATA_GR_V70 under plain / split / staged
                GrMulti m;
                for (int k = 0; k < T; ++k) m.a[k] = a[v][k];
                m.xn = set[v].xn;
                m.T = T;
                launch_multi(m, v - 3, st, nullptr, 0, true, false);
            }
            if (T == 1) fused_gr_read(a[3][0], st);
            if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess) {
                why[0] = "a kernel of the check failed";
                ok = false;
                break;
            }
            if (ok_variant[2] && !all_same(set[0], set[1], T, apply, why[2])) ok_variant[2] = false;
            if (ok && ok_variant[3] && !all_same(set[0], set[2], T, apply, why[3])) ok_variant[3] = false;
            if (ok && T == 1 && single_ok && !all_same(set[3], set[0], T, apply, why[1])) single_ok = false;
            for (int v = 4; v < nv && ok && ok70; ++v)
                if (!all_same(set[v - 4], set[v], T, apply, w70)) {
                    static const char* const vname[3] = {"plain", "split", "staged"};
                    w70 = std::string("under the ") + vname[v - 4] + " read: " + w70;
                    ok70 = false;
                }
        }
    }
    if (chk70) {
        *v70 = ok && ok70 ? 2 : 1;
        if (v70_why != nullptr) *v70_why = ok ? w70 : "the check could not run (" + why[0] + ")";
    }
    if (!single_ok && ok) {                            // the plain read itself disagrees with the single-token read
        why[2] = why[3] = "the plain read differs from the single-token read: " + why[1];
        ok_variant[2] = ok_variant[3] = false;
    }
    if (st != nullptr) {
        cudaStreamSynchronize(st);
        cudaStreamDestroy(st);
    }
    cudaFree(base);
    cudaGetLastError();
    if (!ok) ok_variant[2] = ok_variant[3] = false;
    return ok;
}

}  // namespace

namespace {

// HIP, the rdna read enabled (STRATA_GR_RDNA=1 / STRATA_HIP_FAST_DEC=1 on gfx11/gfx12): its down is split-K and folded in
// another order than the plain read, so it cannot be checked bit for bit like the split/staged variants. Checked here with a
// tolerance on 1..4 tokens, the pending write off and on: a direct call, and the same call replayed from a captured graph
// (the way the decode loop runs it), each against the plain read on the same inputs. Returns 2 = passed, 1 = could not run
// (the read stays on, as before), 0 = disagrees (the caller marks the card: the default read runs).
int rdna_gr_check(int dev, std::string* why) {
    constexpr int TM = 4;
    std::mt19937 rng(20261204u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> h_down((size_t) LR * D), h_up((size_t) D * LR), h_inj((size_t) HC * D);
    std::vector<float> h_norm(D), h_R((size_t) TM * D), h_bo((size_t) TM * N), h_ip((size_t) TM * HC);
    for (auto& w : h_down) w = bf16_from_f32(0.02f * nd(rng));
    for (auto& w : h_up) w = bf16_from_f32(0.05f * nd(rng));
    for (auto& w : h_inj) w = bf16_from_f32(0.02f * nd(rng));
    for (auto& w : h_norm) w = 1.0f + 0.1f * nd(rng);
    for (auto& x : h_R) x = nd(rng);
    for (auto& x : h_bo) x = 0.5f * nd(rng);
    for (auto& x : h_ip) x = 2.0f * nd(rng);

    const size_t n_set = (size_t) TM * (D + D + LR + HC + HC + N);   // R_out, xn, lo, rs, inject, mixed (floats)
    const size_t bytes = h_down.size() * 2 + h_up.size() * 2 + h_inj.size() * 2 +
                         (h_norm.size() + h_R.size() + h_bo.size() + h_ip.size() + 2 * n_set) * 4 + 32 * 256;
    uint8_t* base = nullptr;
    if (cudaMalloc((void**) &base, bytes) != cudaSuccess) {
        cudaGetLastError();
        return 1;
    }
    size_t off = 0;
    auto take = [&](size_t b) { void* p = base + off; off += (b + 255) / 256 * 256; return p; };
    uint16_t* d_down = (uint16_t*) take(h_down.size() * 2);
    uint16_t* d_up = (uint16_t*) take(h_up.size() * 2);
    uint16_t* d_inj = (uint16_t*) take(h_inj.size() * 2);
    float* d_norm = (float*) take(h_norm.size() * 4);
    float* d_R = (float*) take(h_R.size() * 4);
    float* d_bo = (float*) take(h_bo.size() * 4);
    float* d_ip = (float*) take(h_ip.size() * 4);
    struct Set { float *R_out, *xn, *lo, *rs, *inj, *mixed; } set[2] = {};
    for (int v = 0; v < 2; ++v) {
        Set& x = set[v];
        x.R_out = (float*) take((size_t) TM * D * 4); x.xn = (float*) take((size_t) TM * D * 4);
        x.lo = (float*) take((size_t) TM * LR * 4); x.rs = (float*) take((size_t) TM * HC * 4);
        x.inj = (float*) take((size_t) TM * HC * 4); x.mixed = (float*) take((size_t) TM * N * 4);
    }
    cudaStream_t st = nullptr;
    const bool setup = off <= bytes && cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess &&
                       cudaMemcpyAsync(d_down, h_down.data(), h_down.size() * 2, cudaMemcpyHostToDevice, st) == cudaSuccess &&
                       cudaMemcpyAsync(d_up, h_up.data(), h_up.size() * 2, cudaMemcpyHostToDevice, st) == cudaSuccess &&
                       cudaMemcpyAsync(d_inj, h_inj.data(), h_inj.size() * 2, cudaMemcpyHostToDevice, st) == cudaSuccess &&
                       cudaMemcpyAsync(d_norm, h_norm.data(), h_norm.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess &&
                       cudaMemcpyAsync(d_R, h_R.data(), h_R.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess &&
                       cudaMemcpyAsync(d_bo, h_bo.data(), h_bo.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess &&
                       cudaMemcpyAsync(d_ip, h_ip.data(), h_ip.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess;
    int verdict = setup ? 2 : 1;
    if (!setup) *why = "setting up the check failed";
    std::vector<float> h1, h2;
    float worst = 0.0f;
    // 1e-4 relative (1e-4 absolute near zero) on every output; NaN/inf on either side fails
    auto close = [&](const float* d1, const float* d2, size_t n, const char* what, int T, int apply, const char* how) {
        if (!setup) return false;
        h1.resize(n);
        h2.resize(n);
        if (cudaMemcpyAsync(h1.data(), d1, n * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaMemcpyAsync(h2.data(), d2, n * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess) {
            *why = "reading back the check failed";
            return false;
        }
        float m = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            const float r = h1[i], p = h2[i];
            if (!std::isfinite(r) || !std::isfinite(p)) {
                char buf[192];
                std::snprintf(buf, sizeof buf, "%s is not finite for %d token(s)%s at %zu (%.9g, not %.9g)%s", what, T,
                              apply ? " with the pending write" : "", i, r, p, how);
                *why = buf;
                return false;
            }
            const float diff = std::fabs(r - p);
            if (diff > m) m = diff;
            if (diff > 1e-4f * std::fmax(1.0f, std::fabs(p))) {
                char buf[192];
                std::snprintf(buf, sizeof buf, "%s differs for %d token(s)%s at %zu (%.9g, not %.9g)%s", what, T,
                              apply ? " with the pending write" : "", i, r, p, how);
                *why = buf;
                return false;
            }
        }
        if (m > worst) worst = m;
        return true;
    };
    for (int apply = 0; apply < 2 && verdict == 2; ++apply) {
        for (int T = 1; T <= TM && verdict == 2; ++T) {
            FusedGrArgs a[2][TM];
            size_t span = 0;
            for (int v = 0; v < 2; ++v) {
                span = (size_t) ((uint8_t*) (set[v].mixed + (size_t) TM * N) - (uint8_t*) set[v].R_out);
                if (cudaMemsetAsync(set[v].R_out, 0xFF, span, st) != cudaSuccess) verdict = 0;   // the whole set
                for (int k = 0; k < T; ++k) {
                    FusedGrArgs& x = a[v][k];
                    x.R = d_R + (size_t) k * D; x.R_out = set[v].R_out + (size_t) k * D; x.apply = apply != 0;
                    x.bo_prev = d_bo + (size_t) k * N; x.inj_prev = d_ip + (size_t) k * HC;
                    x.w_norm = d_norm; x.w_down = d_down; x.w_up = d_up; x.w_inject = d_inj; x.eps = 1e-6f;
                    x.lo = set[v].lo + (size_t) k * LR; x.rs = set[v].rs + (size_t) k * HC;
                    x.inject_out = set[v].inj + (size_t) k * HC; x.mixed = set[v].mixed + (size_t) k * N;
                }
            }
            GrMulti m;
            for (int k = 0; k < T; ++k) m.a[k] = a[0][k];
            m.xn = set[0].xn;
            m.T = T;
            launch_multi(m, kHcPlain, st, nullptr, 0, false, false);
            rdna_gr_read_multi(a[1], T, set[1].xn, st, nullptr, 0);
            if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess) {
                if (verdict == 2) *why = "a kernel of the check failed";
                verdict = 0;
                break;
            }
            if (!close(set[1].lo, set[0].lo, (size_t) T * LR, "lo", T, apply, "") ||
                !close(set[1].rs, set[0].rs, (size_t) T * HC, "rs", T, apply, "") ||
                !close(set[1].inj, set[0].inj, (size_t) T * HC, "inject", T, apply, "") ||
                !close(set[1].mixed, set[0].mixed, (size_t) T * N, "mixed", T, apply, "") ||
                (apply != 0 && !close(set[1].R_out, set[0].R_out, (size_t) T * D, "R", T, apply, ""))) {
                verdict = 0;
                break;
            }
            // the same call from a captured graph, the way the decode loop replays it
            cudaGraph_t g = nullptr;
            cudaGraphExec_t ge = nullptr;
            bool gok = cudaMemsetAsync(set[1].R_out, 0xFF, span, st) == cudaSuccess &&
                       cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
            if (gok) {
                rdna_gr_read_multi(a[1], T, set[1].xn, st, nullptr, 0);
                gok = cudaStreamEndCapture(st, &g) == cudaSuccess;
            }
            if (gok) gok = cudaGraphInstantiate(&ge, g, 0) == cudaSuccess;
            if (gok) gok = cudaGraphLaunch(ge, st) == cudaSuccess && cudaStreamSynchronize(st) == cudaSuccess;
            if (verdict == 2 && !gok) {
                *why = "capturing the read into a graph failed";
                verdict = 0;
            }
            if (verdict == 2 &&
                (!close(set[1].lo, set[0].lo, (size_t) T * LR, "lo", T, apply, " under the captured graph") ||
                 !close(set[1].rs, set[0].rs, (size_t) T * HC, "rs", T, apply, " under the captured graph") ||
                 !close(set[1].inj, set[0].inj, (size_t) T * HC, "inject", T, apply, " under the captured graph") ||
                 !close(set[1].mixed, set[0].mixed, (size_t) T * N, "mixed", T, apply, " under the captured graph") ||
                 (apply != 0 &&
                  !close(set[1].R_out, set[0].R_out, (size_t) T * D, "R", T, apply, " under the captured graph"))))
                verdict = 0;
            if (ge != nullptr) cudaGraphExecDestroy(ge);
            if (g != nullptr) cudaGraphDestroy(g);
            cudaGetLastError();
        }
    }
    if (st != nullptr) {
        cudaStreamSynchronize(st);
        cudaStreamDestroy(st);
    }
    cudaFree(base);
    cudaGetLastError();
    if (verdict == 2)
        std::fprintf(stderr, "strata hc: CUDA%d: the rdna read matches the plain read (1-%d tokens, the pending write off "
                             "and on, a direct call and a captured graph; max diff %.2e)\n", dev, TM, (double) worst);
    return verdict;
}

}  // namespace

int fused_gr_variant() {
    int dev = 0;
    cudaGetDevice(&dev);
    const int v = dev >= 0 && dev < 64 ? g_variant[dev].load() : 0;
    if (v > 0) return v;
    // not checked on this card: the plain read, unless STRATA_HC_SPLIT names a variant (a test such as gr_parity)
    const char* e = std::getenv("STRATA_HC_SPLIT");
    return e != nullptr && (e[0] == '1' || e[0] == '2') ? env_variant() : kHcPlain;
}

#if !defined(__HIPCC__) && defined(STRATA_Q4_OPT)
// A6 (#11591): verify Q8_0 hyper-connection read parity across window widths T=1 vs T=2..max_t on this GPU.
static void fused_gr_q8_width_selftest(int dev) {
    const int max_t = std::min(16, std::max((int) kFusedGrMaxT, (int) kFusedGrWideT));
    if (max_t < 2) return;
    std::mt19937 rng(20261225u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> h_down((size_t) LR * D), h_up((size_t) D * LR), h_inj((size_t) HC * D);
    std::vector<float> h_norm(D), h_R((size_t) max_t * D), h_bo((size_t) max_t * N), h_ip((size_t) max_t * HC);
    for (auto& w : h_down) w = bf16_from_f32(0.02f * nd(rng));
    for (auto& w : h_up) w = bf16_from_f32(0.05f * nd(rng));
    for (auto& w : h_inj) w = bf16_from_f32(0.02f * nd(rng));
    for (auto& w : h_norm) w = 1.0f + 0.1f * nd(rng);
    for (auto& x : h_R) x = nd(rng);
    for (auto& x : h_bo) x = 0.5f * nd(rng);
    for (auto& x : h_ip) x = 2.0f * nd(rng);

    const size_t q8_down_b = (size_t) LR * (D / 32) * 34;
    const size_t q8_up_b = (size_t) D * (LR / 32) * 34;
    const size_t q8_inj_b = (size_t) HC * (D / 32) * 34;
    const size_t bf_b = (h_down.size() + h_up.size() + h_inj.size()) * 2;
    const size_t f_b = (h_norm.size() + h_R.size() + h_bo.size() + h_ip.size() +
                        (size_t) max_t * (D + D + LR + HC + HC + N)) * 4;
    const size_t total = bf_b + q8_down_b + q8_up_b + q8_inj_b + f_b + 32 * 256;
    uint8_t* base = nullptr;
    if (cudaMalloc((void**) &base, total) != cudaSuccess) { cudaGetLastError(); return; }
    size_t off = 0;
    auto take = [&](size_t b) { void* p = base + off; off += (b + 255) / 256 * 256; return p; };
    uint16_t* d_bf_down = (uint16_t*) take(h_down.size() * 2);
    uint16_t* d_bf_up = (uint16_t*) take(h_up.size() * 2);
    uint16_t* d_bf_inj = (uint16_t*) take(h_inj.size() * 2);
    uint8_t* d_q8_down = (uint8_t*) take(q8_down_b);
    uint8_t* d_q8_up = (uint8_t*) take(q8_up_b);
    uint8_t* d_q8_inj = (uint8_t*) take(q8_inj_b);
    float* d_norm = (float*) take(h_norm.size() * 4);
    float* d_R_in = (float*) take(h_R.size() * 4);
    float* d_bo = (float*) take(h_bo.size() * 4);
    float* d_ip = (float*) take(h_ip.size() * 4);
    float* d_R_out = (float*) take((size_t) max_t * D * 4);
    float* d_xn = (float*) take((size_t) max_t * D * 4);
    float* d_lo = (float*) take((size_t) max_t * LR * 4);
    float* d_rs = (float*) take((size_t) max_t * HC * 4);
    float* d_inj_out = (float*) take((size_t) max_t * HC * 4);
    float* d_mixed = (float*) take((size_t) max_t * N * 4);
    cudaStream_t st = nullptr;
    bool ok = off <= total && cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess &&
              cudaMemcpyAsync(d_bf_down, h_down.data(), h_down.size() * 2, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(d_bf_up, h_up.data(), h_up.size() * 2, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(d_bf_inj, h_inj.data(), h_inj.size() * 2, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(d_norm, h_norm.data(), h_norm.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(d_R_in, h_R.data(), h_R.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(d_bo, h_bo.data(), h_bo.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(d_ip, h_ip.data(), h_ip.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess;
    if (ok) {
        fused_gr_quantize_q8_0(d_bf_down, d_q8_down, (int64_t) LR * (D / 32), st);
        fused_gr_quantize_q8_0(d_bf_up, d_q8_up, (int64_t) D * (LR / 32), st);
        fused_gr_quantize_q8_0(d_bf_inj, d_q8_inj, (int64_t) HC * (D / 32), st);
        ok = cudaStreamSynchronize(st) == cudaSuccess;
    }
    int fail_t = 0;
    std::vector<uint32_t> ref_mix(N), ref_rs(HC), ref_inj(HC), cur_mix(N), cur_rs(HC), cur_inj(HC);
    for (int T = 1; T <= max_t && ok; ++T) {
        std::vector<FusedGrArgs> a((size_t) T);
        for (int k = 0; k < T; ++k) {
            a[(size_t) k].R = d_R_in + (size_t) k * D;
            a[(size_t) k].R_out = d_R_out + (size_t) k * D;
            a[(size_t) k].apply = true;
            a[(size_t) k].bo_prev = d_bo + (size_t) k * N;
            a[(size_t) k].inj_prev = d_ip + (size_t) k * HC;
            a[(size_t) k].w_norm = d_norm;
            a[(size_t) k].q8_down = d_q8_down;
            a[(size_t) k].q8_up = d_q8_up;
            a[(size_t) k].q8_inject = d_q8_inj;
            a[(size_t) k].eps = 1e-6f;
            a[(size_t) k].lo = d_lo + (size_t) k * LR;
            a[(size_t) k].rs = d_rs + (size_t) k * HC;
            a[(size_t) k].inject_out = d_inj_out + (size_t) k * HC;
            a[(size_t) k].mixed = d_mixed + (size_t) k * N;
        }
        fused_gr_read_multi(a.data(), T, d_xn, st);
        if (cudaMemcpyAsync(cur_mix.data(), d_mixed, N * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaMemcpyAsync(cur_rs.data(), d_rs, HC * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaMemcpyAsync(cur_inj.data(), d_inj_out, HC * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess) {
            ok = false;
            break;
        }
        if (T == 1) {
            ref_mix = cur_mix; ref_rs = cur_rs; ref_inj = cur_inj;
        } else if (cur_mix != ref_mix || cur_rs != ref_rs || cur_inj != ref_inj) {
            fail_t = T;
            break;
        }
    }
    if (st != nullptr) cudaStreamDestroy(st);
    cudaFree(base);
    cudaGetLastError();
    if (ok) {
        if (fail_t == 0)
            std::fprintf(stderr, "strata hc: CUDA%d: Q8_0 read T=1..%d checked bit for bit on this card\n", dev, max_t);
        else
            std::fprintf(stderr, "strata hc: CUDA%d: WARNING: Q8_0 read T=%d differs from T=1 on this card\n", dev, fail_t);
    }
}
#endif

void fused_gr_check() {
    if (kFusedGrWideT > kFusedGrMaxT && ((dense_i8_tc_supported() && dense_i8_tc_type_ok(8)) ||
                                         strata::core::r9700_q4_hc_r97() || strata::core::kqp_amd_dec() ||
                                         strata::core::kqp_parallel_exact()
#if STRATA_FUSED_GR_HAS_KQP_CUDA
                                         || strata::core::kqp_cuda_active()
#endif
        )) {
        int _d = 0;
        if (cudaGetDevice(&_d) == cudaSuccess) wide_gr_ensure_scratch(_d);
    }
    int dev = 0;
    cudaGetDevice(&dev);
    (void) gr_v3_default_on(dev);   // decided here, before any graph capture asks
    rdna_gr_init();                 // HIP, STRATA_GR_FUSED=1: the fused read's barrier word, allocated outside any capture (#6730 / #6760)
    if (dev >= 0 && dev < 64 && rdna_gr_enabled()) {   // the rdna read (STRATA_GR_RDNA / STRATA_HIP_FAST_DEC on gfx11+)
        std::string why;
        const int r = rdna_gr_check(dev, &why);
        if (r == 0) {
            rdna_gr_mark_bad(dev);
            std::fprintf(stderr, "strata hc: CUDA%d: the rdna read differs from the plain read on this card - not used: %s\n",
                         dev, why.c_str());
        } else if (r == 1) {
            std::fprintf(stderr, "strata hc: CUDA%d: the check of the rdna read could not run\n", dev);
        }
    }
#if defined(STRATA_HIP_GFX906)
    if (g906::enabled()) {
        std::string why;
        const int r = g906::check(dev, &why);
        if (r == 0) {
            g906::mark_bad();
            std::fprintf(stderr, "strata hc: CUDA%d: the gfx906 read differs from the plain read on this card - not used: %s\n",
                         dev, why.c_str());
        } else if (r == 1) {
            std::fprintf(stderr, "strata hc: CUDA%d: the check of the gfx906 read could not run\n", dev);
        }
    }
#endif
#if !defined(__HIPCC__)
    {
        static bool q8_carve_done[64] = {};
        if (dev >= 0 && dev < 64 && !q8_carve_done[dev]) {
            configure_q8_sm70_carveout();
            q8_carve_done[dev] = true;
        }
    }
    fused_gr_bf16tc_prewarm(nullptr);
    if (dev >= 0 && dev < 64) {
        const char* chk = std::getenv("STRATA_HC_BF16TC_SM120_CHECK");
        if (chk != nullptr && chk[0] == '1' && chk[1] == '\0') {
            const bool ok = fused_gr_bf16tc_sm120_selftest(true);
            std::fprintf(stderr, "strata hc: CUDA%d: BF16TC_SM120 0-ULP selftest: %s\n", dev, ok ? "PASS" : "FAIL");
        }
    }
#endif
    if (std::getenv("STRATA_VERIFY_PROFILE") != nullptr) {
        (void) gr_stamp_tmp_ptr(nullptr);
    }
    if (dev < 0 || dev >= 64 || g_variant[dev].load() > 0) return;
    const int want = env_variant();
    int v70 = 0;
    std::string why70;
#if !defined(__HIPCC__)
    // STRATA_GR_V70=1: used on this card only once it matched the default read bit for bit at 1-8 tokens
    auto v70_verdict = [&] {
        if (v70 == 0) return;
        g_v70_ok[dev].store(v70);
        if (v70 == 2)
            std::fprintf(stderr, "strata hc: CUDA%d: STRATA_GR_V70=1: the token-split down and up reads (a warp per row "
                                 "and token); checked bit for bit against the default read at 1-%d tokens\n",
                         dev, kFusedGrMaxT);
        else
            std::fprintf(stderr, "strata hc: CUDA%d: STRATA_GR_V70=1 is off here: the token-split read differs from the "
                                 "default read: %s\n", dev, why70.c_str());
    };
#else
    auto v70_verdict = [] {};
#endif
    if (want == kHcPlain) {
        g_variant[dev].store(kHcPlain);
        std::fprintf(stderr, "strata hc: CUDA%d: the hyper-connection read runs as the plain one (STRATA_HC_SPLIT=0)\n",
                     dev);
#if !defined(__HIPCC__)
        if (gr_v70_wanted()) {   // the variants are not checked here, the token-split read still is
            bool okv[4];
            std::string why[4];
            (void) fused_gr_selftest(okv, why, &v70, &why70);
            v70_verdict();
        }
#endif
        return;
    }
    bool okv[4];
    std::string why[4];
    const bool ran = fused_gr_selftest(okv, why, &v70, &why70);
    int use = kHcPlain;
    if (want >= kHcStaged && okv[kHcStaged]) use = kHcStaged;
    else if (okv[kHcSplit]) use = kHcSplit;
    g_variant[dev].store(use);
    if (!ran)
        std::fprintf(stderr, "strata hc: CUDA%d: the check of split/staged could not run (%s)\n", dev, why[0].c_str());
    static const char* const name[4] = {"", "plain", "split", "staged"};
    for (int v = kHcStaged; v >= kHcSplit; --v)
        if (v <= want && !okv[v] && ran)
            std::fprintf(stderr, "strata hc: CUDA%d: the %s read differs from the plain read on this card - not used: "
                                 "%s\n", dev, name[v], why[v].c_str());
    static const char* const what[4] = {
        "", "the plain read (the norm per token, the down projection on 41 blocks)",
        "split (the norm per token and stream, then the plain read's down projection)",
        "staged (the norm per token and stream, the down projection's activations staged ahead by cp.async)"};
    std::fprintf(stderr, "strata hc: CUDA%d: the hyper-connection read runs as %s%s\n", dev, what[use],
                 use >= kHcSplit ? "; checked bit for bit against the plain read on this card (STRATA_HC_SPLIT=1 or 0 "
                                   "for the earlier ones)" : "");
    v70_verdict();
#if !defined(__HIPCC__) && defined(STRATA_Q4_OPT)
    fused_gr_q8_width_selftest(dev);
#endif
}


namespace {
__global__ void hc_q8_bf16_kernel(const int8_t* __restrict__ q, const float* __restrict__ sc, uint16_t* __restrict__ out,
                                  long long n) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = sc[i / 32] * (float) q[i];
    uint32_t b = __float_as_uint(v);
    b += 0x7fffu + ((b >> 16) & 1u);                  // round to nearest even (the values are finite)
    out[i] = (uint16_t) (b >> 16);
}
}  // namespace

void hc_q8_to_bf16(const void* codes, const float* scales, uint16_t* out, long long n, void* stream) {
    hc_q8_bf16_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>((const int8_t*) codes, scales, out, n);
}

// ================================== the read as ONE persistent kernel (opt-in STRATA_HC_PERSIST=1, CUDA + HIP) ==============
// 80 blocks that must all be resident (a start-up run per T decides; larger T keep the default read) and two grid
// barriers on an atomic counter.  Block b: (A) stages R' * w_norm for columns [128 b, 128 b + 128) (one stream) and writes
// that slice's sum of squares and the UNSCALED partial dots of the 320 down + 4 inject rows (the v3 identity
// w . xn = sum_c rs[c] (w[:, c] . x'[c])); barrier; (B) rs per stream, then rows (k, r) = b + 80 j reduced to lo / inject;
// barrier; (C) the up projection read straight from VRAM, a thread pair per row, the epilogue as gr_up_kernel.
// ANOTHER SUMMATION ORDER than the default read (not bitwise; the init check bounds the difference).  Only the verifier's hyper-connection reads use it: they run on one stream per card (both pipeline
// verifiers share it), so two of these kernels never wait on each other; the drafter's reads keep the default kernels.
#if defined(__HIPCC__) || defined(__CUDACC__)
namespace {
namespace hcp {
// CUDA spells the shuffle with an explicit mask; HIP without.  One helper so the kernel body below stays portable.
template <typename T>
__device__ __forceinline__ T shfl_xor_persist(T v, int mask) {
#if defined(__HIPCC__)
    return __shfl_xor(v, mask);
#else
    return __shfl_xor_sync(0xffffffffu, v, mask);
#endif
}
// Measured on gfx1030 (bench/results/2026-10-12-hc-persist-gfx1030): the gain over the three-kernel read is (1) the down
// projection split by column slices over all 80 blocks (the default read runs 41 blocks staging the activations through
// LDS) and (2) one launch with two grid barriers instead of three launches and the gaps between them.  Prefetching the
// up weights (into registers or by touching them into L2 / Infinity Cache) and the epilogue inputs measured no gain on
// gfx1030 and is gone: the 13 MB are read once from VRAM whichever way.
constexpr int NB = N / 32, SL = D / NB, SPS = N / SL, UPC = N / NB, NR = LR + HC;   // 80 blocks for Flash-Next: 32 up columns a block
static_assert(UPC * HC * 2 == THREADS, "a thread pair per up row");
struct PArgs {
    FusedGrArgs a[kFusedGrMaxT];
    float* part;        // [T][NR][NB]
    float* ssp;         // [T][NB]
    unsigned* bar;      // [0] count, [32] generation, [48] abort (a barrier that timed out)
    unsigned long long timeout_ticks;   // s_memrealtime ticks (100 MHz) a barrier waits before it aborts the read
    double* partd;      // STRATA_HC_PERSIST=3 (a reference only): the partial dots and sums of squares in double
    double* sspd;
};
// Returns false when the read was aborted: a block waited longer than `ticks` (the 80 blocks were not all resident - the
// start-up check finds that out by running every T with a short timeout) or another block aborted.  Then every block
// leaves the kernel; the outputs are not written completely and bar[48] stays set until the host clears the words.
__device__ __forceinline__ bool grid_sync(unsigned* bar, unsigned long long ticks) {
#if defined(__GFX11__) || defined(__GFX12__)
    // gfx11 and gfx12 have no s_memrealtime (clang: "needs target feature s-memrealtime"), so no barrier clock: this read is not
    // offered there (fused_gr_persist_init refuses it; an R9700 measured it neutral to 1% slower in #2226), and a launch that gets
    // here anyway aborts at once instead of waiting for a barrier it cannot time.
    (void) ticks;
    if (threadIdx.x == 0) __hip_atomic_store(&bar[48], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    return false;
#elif defined(__CUDACC__)
    // CUDA: the same generation barrier.  clock64() counts SM clocks (~2 GHz), so the tick constants below are scaled;
    // the timeout turns a card that cannot hold all NB blocks resident into a wrong-but-slow read rather than a hang.
    __shared__ int s_abort;
    volatile unsigned* vb = bar;
    __syncthreads();
    if (threadIdx.x == 0) {
        int ab = 0;
        const unsigned gen = vb[32];
        __threadfence();
        const unsigned arrived = atomicAdd(&bar[0], 1u);
        if (arrived == NB - 1) {
            atomicExch(&bar[0], 0u);
            __threadfence();
            atomicAdd(&bar[32], 1u);
        } else {
            const long long t0 = clock64();
            while (vb[32] == gen) {
                if (vb[48] != 0u) { ab = 1; break; }
                if (clock64() - t0 > (long long) ticks) { atomicExch(&bar[48], 1u); ab = 1; break; }
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
                __nanosleep(64);   // (sm_60 has no nanosleep: the barrier spins)
#endif
            }
        }
        if (vb[48] != 0u) ab = 1;
        s_abort = ab;
    }
    __syncthreads();
    __threadfence();
    return s_abort == 0;
#else
    __shared__ int s_abort;
    __syncthreads();
    if (threadIdx.x == 0) {
        int ab = 0;
        const unsigned gen = __hip_atomic_load(&bar[32], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __threadfence();
        const unsigned arrived = __hip_atomic_fetch_add(&bar[0], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (arrived == NB - 1) {
            __hip_atomic_store(&bar[0], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_fetch_add(&bar[32], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        } else {
            const unsigned long long t0 = __builtin_amdgcn_s_memrealtime();
            while (__hip_atomic_load(&bar[32], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) == gen) {
                if (__hip_atomic_load(&bar[48], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0u) { ab = 1; break; }
                if (__builtin_amdgcn_s_memrealtime() - t0 > ticks) {
                    __hip_atomic_store(&bar[48], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    ab = 1;
                    break;
                }
                __builtin_amdgcn_s_sleep(1);
            }
        }
        if (__hip_atomic_load(&bar[48], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0u) ab = 1;
        s_abort = ab;
    }
    __syncthreads();
    __threadfence();
    return s_abort == 0;
#endif
}
// STRATA_HC_PERSIST=3 (a reference only, slow): every dot and sum accumulated in double
__device__ __forceinline__ double dot8d(const uint4 w, const float* x) {
    double acc = 0.0;
    const unsigned u[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        acc += (double) __uint_as_float(u[q] << 16) * (double) x[2 * q];
        acc += (double) __uint_as_float(u[q] & 0xffff0000u) * (double) x[2 * q + 1];
    }
    return acc;
}
template <int T, bool DP = false>
__global__ void __launch_bounds__(THREADS) persist_kernel(PArgs f) {
    using A = typename std::conditional<DP, double, float>::type;
    __shared__ __align__(16) float xs[T][SL];
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float s_rs[T][HC];
    __shared__ float g[T][HC][UPC];
    const int tid = threadIdx.x, lane = tid & 31, b = blockIdx.x;
    const FusedGrArgs& a0 = f.a[0];
    // (A) block b: columns [128 b, 128 b + 128) of D (one stream): R' * w_norm into LDS, the slice's sum of squares, and
    // the UNSCALED partial dots of the 320 down + 4 inject rows (w . xn = sum_c rs[c] (w[:, c] . x'[c]))
    const int c_b = b / SPS, col0 = b * SL;
    if (tid < T * (SL / 4)) {
        const int k = tid / (SL / 4), o4 = tid - k * (SL / 4);
        const FusedGrArgs& a = f.a[k];
        const int i = col0 + o4 * 4, d = i - c_b * N;
        float4 r = *reinterpret_cast<const float4*>(a.R + i);
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[c_b] / (float) HC);
            const float4 bo = *reinterpret_cast<const float4*>(a.bo_prev + d);
            r.x = fmaf(bo.x, gw, r.x); r.y = fmaf(bo.y, gw, r.y); r.z = fmaf(bo.z, gw, r.z); r.w = fmaf(bo.w, gw, r.w);
        }
        const float4 gn = *reinterpret_cast<const float4*>(a.w_norm + i);
        if constexpr (DP) {
            double ss = (double) r.x * r.x + (double) r.y * r.y + (double) r.z * r.z + (double) r.w * r.w;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) ss += shfl_xor_persist(ss, o);
            if (lane == 0) f.sspd[k * NB + b] = ss;
        } else {
            const float ss = warp_sum(r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w);   // warp k = token k
            if (lane == 0) f.ssp[k * NB + b] = ss;
        }
        *reinterpret_cast<float4*>(&xs[k][o4 * 4]) = make_float4(r.x * gn.x, r.y * gn.y, r.z * gn.z, r.w * gn.w);
    }
    __syncthreads();
    const int hw = tid >> 4, hl = tid & 15;
    const bool inj = a0.w_inject != nullptr;
    const int nrows = inj ? NR : LR;
#pragma unroll 3
    for (int r = hw; r < nrows; r += 16) {
        const uint16_t* wrow = r < LR ? a0.w_down + (size_t) r * D : a0.w_inject + (size_t) (r - LR) * D;
        const uint4 w = __ldg(reinterpret_cast<const uint4*>(wrow + col0) + hl);
        A acc[T];
#pragma unroll
        for (int k = 0; k < T; ++k) {
            A v;
            if constexpr (DP) v = dot8d(w, &xs[k][hl * 8]); else v = dot8(w, &xs[k][hl * 8]);
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) v += shfl_xor_persist(v, o);
            acc[k] = v;
        }
#pragma unroll
        for (int k = 0; k < T; ++k)
            if (hl == k) {
                if constexpr (DP) f.partd[((size_t) k * NR + r) * NB + b] = acc[k];
                else f.part[((size_t) k * NR + r) * NB + b] = (float) acc[k];
            }
    }
    if (!grid_sync(f.bar, f.timeout_ticks)) return;
    // (B) rs per stream (every block), then rows (k, r) = b + 80 j reduced to lo / inject by the blocks in turn
    if (tid < T * HC) {
        const int k = tid / HC, c = tid - k * HC;
        float rr;
        if constexpr (DP) {
            double sd = 0.0;
            for (int j = 0; j < SPS; ++j) sd += f.sspd[k * NB + c * SPS + j];
            rr = (float) (1.0 / sqrt(sd / (double) N + (double) f.a[k].eps));
        } else {
            float s = 0.0f;
            for (int j = 0; j < SPS; ++j) s += f.ssp[k * NB + c * SPS + j];
            rr = rsqrtf(s / (float) N + f.a[k].eps);
        }
        s_rs[k][c] = rr;
        if (b == 0) f.a[k].rs[c] = rr;
    }
    __syncthreads();
    for (int idx = b + NB * tid; idx < T * nrows; idx += NB * THREADS) {
        const int k = idx / nrows, r = idx - k * nrows;
        A sum = 0;
        if constexpr (DP) {
            const double* p1 = f.partd + ((size_t) k * NR + r) * NB;
            for (int c = 0; c < HC; ++c) {
                double p = 0.0;
                for (int j = 0; j < SPS; ++j) p += p1[c * SPS + j];
                sum += (double) s_rs[k][c] * p;
            }
        } else {
            const float4* p4 = reinterpret_cast<const float4*>(f.part + ((size_t) k * NR + r) * NB);
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                float p = 0.0f;
#pragma unroll
                for (int j = 0; j < SPS / 4; ++j) {
                    const float4 v = p4[c * (SPS / 4) + j];
                    p += (v.x + v.y) + (v.z + v.w);
                }
                sum = fmaf(s_rs[k][c], p, sum);
            }
        }
        if (r < LR) {
            const A x = sum / (A) HC;
            f.a[k].lo[r] = (float) (x / ((A) 1 + (DP ? (A) exp((double) -x) : (A) __expf((float) -x))));
        } else {
            f.a[k].inject_out[r - LR] = (float) sum;
        }
    }
    if (!grid_sync(f.bar, f.timeout_ticks)) return;
    for (int idx = tid; idx < T * LR; idx += THREADS) {
        const int k = idx / LR, r = idx - k * LR;
        lo[k][r] = f.a[k].lo[r];
    }
    __syncthreads();
    // (C) the up projection, a thread pair per row (block b: columns 32 b .. 32 b + 31 of all four streams), then the
    // epilogue as gr_up_kernel
    {
        const int d0 = b * UPC;
        const int ur = tid >> 1, uh = tid & 1, uc = ur / UPC, udd = ur - uc * UPC, ui = uc * N + d0 + udd;
        // A thread pair splits the hc_lr row in halves of UPH chunks of 8: Flash-Next (hc_lr 320) 20 chunks read five a
        // batch, as before; q4_lite (hc_lr 256) 16 chunks, four a batch (it read 20 chunks a half before: past the row).
        constexpr int UPH = LR / 16, UPB = UPH % 5 == 0 ? 5 : 4;
        static_assert(LR % 16 == 0 && UPH % UPB == 0, "persistent hc read: hc_lr must split into halves of whole batches");
        const uint4* w4u = reinterpret_cast<const uint4*>(a0.w_up + (size_t) ui * LR) + uh * UPH;
        A v[T];
#pragma unroll
        for (int k = 0; k < T; ++k) v[k] = 0;
#pragma unroll 1
        for (int j0 = 0; j0 < UPH; j0 += UPB) {   // UPB chunks a batch (all of them at once costs registers)
            uint4 w[UPB];
#pragma unroll
            for (int q = 0; q < UPB; ++q) w[q] = __ldg(w4u + j0 + q);
#pragma unroll
            for (int q = 0; q < UPB; ++q)
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    if constexpr (DP) v[k] += dot8d(w[q], &lo[k][uh * (LR / 2)] + (j0 + q) * 8);
                    else v[k] += dot8(w[q], &lo[k][uh * (LR / 2)] + (j0 + q) * 8);
                }
        }
        float acc[T];
#pragma unroll
        for (int k = 0; k < T; ++k) acc[k] = (float) (v[k] + shfl_xor_persist(v[k], 1));
        if (uh == 0) {
            const float wn = a0.w_norm[ui];
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const FusedGrArgs& a = f.a[k];
                float rv = a.R[ui];
                if (a.apply) {
                    rv = fmaf(a.bo_prev[d0 + udd], 2.0f * sigmoidf_(a.inj_prev[uc] / (float) HC), rv);
                    a.R_out[ui] = rv;
                }
                g[k][uc][udd] = rv * wn * s_rs[k][uc] * sigmoidf_(acc[k]);
            }
        }
    }
    __syncthreads();
    for (int idx = tid; idx < T * UPC; idx += THREADS) {
        const int k = idx / UPC, col = idx - k * UPC;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[k][c][col];
        f.a[k].mixed[b * UPC + col] = s / (float) HC;
    }
}
struct DevState {
    float* part = nullptr;
    float* ssp = nullptr;
    double* partd = nullptr;
    double* sspd = nullptr;
    unsigned* bar = nullptr;
    int max_t = 0;      // 0: off on this card
    bool tried = false;
};
DevState g_dev[64];
using KFn = void (*)(PArgs);
template <bool DP>
KFn kernel_t(int T) {
    switch (T) {
        case 1: return persist_kernel<1, DP>;
        case 2: return persist_kernel<2, DP>;
        case 3: return persist_kernel<3, DP>;
        case 4: return persist_kernel<4, DP>;
        case 5: return persist_kernel<5, DP>;
        case 6: return persist_kernel<6, DP>;
        case 7: return persist_kernel<7, DP>;
        case 8: return persist_kernel<8, DP>;
    }
    return nullptr;
}
bool dp_on() {
    static const bool dp = [] { const char* v = std::getenv("STRATA_HC_PERSIST"); return v != nullptr && std::atoi(v) == 3; }();
    return dp;
}
KFn kernel_for(int T) { return dp_on() ? kernel_t<true>(T) : kernel_t<false>(T); }
// s_memrealtime runs at 100 MHz on RDNA: a barrier gives up after 2 s in a read (never in a working run; it only turns a
// hang into a wrong read) and after 50 ms in the start-up check (where a timeout means "not resident here")
#if defined(__CUDACC__)
// clock64() counts SM clocks (~2 GHz on these cards): 2 s a read, 50 ms the start-up check, the same wall times the
// HIP constants give at s_memrealtime's 100 MHz
constexpr unsigned long long kTicksRun = 4000000000ULL, kTicksCheck = 100000000ULL;
#else
constexpr unsigned long long kTicksRun = 200000000ULL, kTicksCheck = 5000000ULL;
#endif
void launch(const FusedGrArgs* a, int n_tok, const DevState& st, cudaStream_t s, unsigned long long ticks) {
    PArgs f;
    for (int t = 0; t < n_tok; ++t) f.a[t] = a[t];
    f.part = st.part; f.ssp = st.ssp; f.bar = st.bar; f.partd = st.partd; f.sspd = st.sspd; f.timeout_ticks = ticks;
    kernel_for(n_tok)<<<NB, THREADS, 0, s>>>(f);
}
bool env_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_HC_PERSIST"); return v != nullptr && std::atoi(v) != 0; }();
    return on;
}
}  // namespace hcp
}  // namespace

void fused_gr_persist_init() {
    if (!hcp::env_on()) return;
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64 || hcp::g_dev[dev].tried) return;
    hcp::DevState& st = hcp::g_dev[dev];
    st.tried = true;
#if !defined(__HIPCC__)
    // CUDA: its self-check fails on an RTX 5090 (finite = false at one token) and the failed launch leaves the context in a state where the engine's first pinned
    // allocation then reports pinned-memory-exhausted and the server never starts.  The read was written and measured for HIP (gfx1030); on CUDA the staged read
    // is the default and already beats it, so the switch is a no-op here.
    std::fprintf(stderr, "strata hc: CUDA%d: STRATA_HC_PERSIST=1 is off here: the persistent read is HIP-only\n", dev);
    return;
#endif
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, dev);
    if (prop.warpSize != 32) {
        std::fprintf(stderr, "strata hc: CUDA%d: STRATA_HC_PERSIST=1 is off here: the kernel is written for 32-lane waves "
                             "(this card runs %d)\n", dev, prop.warpSize);
        return;
    }
#if defined(__HIPCC__)
    if (strata::kernels::gfx_arch_is_gfx12(prop.gcnArchName) || strata::kernels::gfx_arch_is_gfx11_wmma(prop.gcnArchName)) {
        std::fprintf(stderr, "strata hc: CUDA%d: STRATA_HC_PERSIST=1 is off here: gfx11 / gfx12 have no s_memrealtime for the barrier "
                             "timeout (written and measured for gfx1030; an R9700 saw no gain from it, #2226)\n", dev);
        return;
    }
#endif
    const int mp = prop.multiProcessorCount;   // only for the confirmation line (WGPs on RDNA)
    bool ok = cudaMalloc((void**) &st.part, (size_t) kFusedGrMaxT * hcp::NR * hcp::NB * sizeof(float)) == cudaSuccess &&
              cudaMalloc((void**) &st.ssp, (size_t) kFusedGrMaxT * hcp::NB * sizeof(float)) == cudaSuccess &&
              cudaMalloc((void**) &st.bar, 64 * sizeof(unsigned)) == cudaSuccess &&
              cudaMalloc((void**) &st.partd, (size_t) kFusedGrMaxT * hcp::NR * hcp::NB * sizeof(double)) == cudaSuccess &&
              cudaMalloc((void**) &st.sspd, (size_t) kFusedGrMaxT * hcp::NB * sizeof(double)) == cudaSuccess &&
              cudaMemset(st.bar, 0, 64 * sizeof(unsigned)) == cudaSuccess;
    if (!ok) {
        cudaGetLastError();
        std::fprintf(stderr, "strata hc: CUDA%d: STRATA_HC_PERSIST=1 is off here: workspace allocation failed\n", dev);
        return;
    }
    // the check: random weights and inputs with the pending write and the inject rows, against the default read; the
    // persistent read sums in another order, so it is bounded, not bitwise.  Every T is RUN with a 50 ms barrier timeout; a
    // timeout means "not resident here" and larger T keep the default read.  No occupancy API in front of it: it promised
    // more than the card holds on 30 WGPs under HSA_CU_MASK (a hang without the timeout) and less than it holds with
    // the HIP 7.1 runtime (1 block per WGP on 40 WGPs, which turned the read off although it runs resident).
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto bf = [](float x) { uint32_t u; std::memcpy(&u, &x, 4); return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16); };
    const int TM = kFusedGrMaxT;
    std::vector<float> R((size_t) TM * D), bo((size_t) TM * N), inj((size_t) TM * HC), wn(D);
    for (auto& x : R) x = nd(rng);
    for (auto& x : bo) x = 0.5f * nd(rng);
    for (auto& x : inj) x = nd(rng);
    for (auto& x : wn) x = 1.0f + 0.3f * nd(rng);
    std::vector<uint16_t> wd((size_t) LR * D), wu((size_t) D * LR), wi((size_t) HC * D);
    for (auto& x : wd) x = bf(0.02f * nd(rng));
    for (auto& x : wu) x = bf(0.05f * nd(rng));
    for (auto& x : wi) x = bf(0.02f * nd(rng));
    float *dR, *dbo, *dinj, *dwn, *dxn, *dlo, *drs, *dio, *dmix;
    uint16_t *dwd, *dwu, *dwi;
    cudaMalloc((void**) &dR, R.size() * 4); cudaMalloc((void**) &dbo, bo.size() * 4);
    cudaMalloc((void**) &dinj, inj.size() * 4); cudaMalloc((void**) &dwn, wn.size() * 4);
    cudaMalloc((void**) &dxn, (size_t) TM * D * 4); cudaMalloc((void**) &dlo, (size_t) TM * LR * 4);
    cudaMalloc((void**) &drs, (size_t) TM * HC * 4); cudaMalloc((void**) &dio, (size_t) TM * HC * 4);
    cudaMalloc((void**) &dmix, (size_t) TM * N * 4);
    cudaMalloc((void**) &dwd, wd.size() * 2); cudaMalloc((void**) &dwu, wu.size() * 2); cudaMalloc((void**) &dwi, wi.size() * 2);
    cudaMemcpy(dbo, bo.data(), bo.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dinj, inj.data(), inj.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dwn, wn.data(), wn.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dwd, wd.data(), wd.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dwu, wu.data(), wu.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dwi, wi.data(), wi.size() * 2, cudaMemcpyHostToDevice);
    double worst = 0.0;
    int bad_t = 0, timeouts = 0;
    // 0: the read agrees with the default read; 1: a barrier timed out (not resident); 2: wrong or a device error
    auto check = [&](int T) -> int {
        FusedGrArgs a[kFusedGrMaxT];
        for (int t = 0; t < T; ++t) {
            a[t] = FusedGrArgs{};
            a[t].R = dR + (size_t) t * D; a[t].R_out = dR + (size_t) t * D; a[t].apply = true;
            a[t].bo_prev = dbo + (size_t) t * N; a[t].inj_prev = dinj + (size_t) t * HC;
            a[t].w_norm = dwn; a[t].w_down = dwd; a[t].w_up = dwu; a[t].w_inject = dwi; a[t].eps = 1e-6f;
            a[t].lo = dlo + (size_t) t * LR; a[t].rs = drs + (size_t) t * HC;
            a[t].inject_out = dio + (size_t) t * HC; a[t].mixed = dmix + (size_t) t * N;
        }
        std::vector<float> out[2];
        for (int which = 0; which < 2; ++which) {
            cudaMemcpy(dR, R.data(), R.size() * 4, cudaMemcpyHostToDevice);
            cudaMemset(dmix, 0xff, (size_t) TM * N * 4);
            cudaMemset(dio, 0xff, (size_t) TM * HC * 4);
            cudaDeviceSynchronize();
            if (which == 0) fused_gr_read_multi(a, T, dxn, nullptr);
            else hcp::launch(a, T, st, nullptr, hcp::kTicksCheck);
            if (cudaDeviceSynchronize() != cudaSuccess) { cudaGetLastError(); return 2; }
            if (which == 1) {
                unsigned abort_word = 0;
                cudaMemcpy(&abort_word, st.bar + 48, sizeof abort_word, cudaMemcpyDeviceToHost);
                if (abort_word != 0u) {
                    cudaMemset(st.bar, 0, 64 * sizeof(unsigned));
                    cudaDeviceSynchronize();
                    return 1;
                }
            }
            out[which].resize((size_t) T * (N + HC + D));
            cudaMemcpy(out[which].data(), dmix, (size_t) T * N * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(out[which].data() + (size_t) T * N, dio, (size_t) T * HC * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(out[which].data() + (size_t) T * (N + HC), dR, (size_t) T * D * 4, cudaMemcpyDeviceToHost);
        }
        double mref = 0.0, md = 0.0;
        bool finite = true;
        for (size_t i = 0; i < out[0].size(); ++i) {
            finite = finite && std::isfinite(out[1][i]);
            mref = std::fmax(mref, std::fabs((double) out[0][i]));
            md = std::fmax(md, std::fabs((double) out[1][i] - out[0][i]));
        }
        const double rel = md / (mref > 0 ? mref : 1.0);
        worst = std::fmax(worst, rel);
        return finite && rel < 1e-4 ? 0 : 2;
    };
    int max_t = 0;
    for (int T = 1; T <= kFusedGrMaxT && ok; ++T) {
        const int r = check(T);
        if (r == 1) ++timeouts; else if (r == 2) { bad_t = T; ok = false; }
        if (r != 0) break;
        max_t = T;
    }
    cudaFree(dR); cudaFree(dbo); cudaFree(dinj); cudaFree(dwn); cudaFree(dxn); cudaFree(dlo); cudaFree(drs);
    cudaFree(dio); cudaFree(dmix); cudaFree(dwd); cudaFree(dwu); cudaFree(dwi);
    cudaMemset(st.bar, 0, 64 * sizeof(unsigned));
    cudaDeviceSynchronize();
    cudaGetLastError();
    if (!ok) {
        std::fprintf(stderr, "strata hc: CUDA%d: STRATA_HC_PERSIST=1 is off here: the check failed at %d tokens "
                             "(max relative difference %.3g)\n", dev, bad_t, worst);
        return;
    }
    if (max_t == 0) {
        std::fprintf(stderr, "strata hc: CUDA%d: STRATA_HC_PERSIST=1 is off here: %d blocks are not resident at once on %d "
                             "multiprocessors (the check timed out)\n", dev, hcp::NB, mp);
        return;
    }
    st.max_t = max_t;
    std::fprintf(stderr, "strata hc: CUDA%d: STRATA_HC_PERSIST=1: the verifier's hyper-connection read runs as one "
                         "persistent kernel (80 blocks on %d multiprocessors, up to %d tokens; %d token counts timed out in "
                         "the check; checked against the default read, max relative difference %.2g)\n", dev, mp, max_t,
                 timeouts, worst);
}

bool fused_gr_read_persist(const FusedGrArgs* a, int n_tok, void* stream) {
    if (!hcp::env_on() || n_tok < 1) return false;
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return false;
    const hcp::DevState& st = hcp::g_dev[dev];
    if (n_tok > st.max_t) return false;
    if (a[0].q8_down != nullptr || a[0].q8_up != nullptr) return false;    // STRATA_HC_Q8: the default read
    if (a[0].s_down != nullptr || a[0].s_up != nullptr) return false;      // #5560 STRATA_HC_REQ8: int8 rows + scales, the default read (it knows them)
    for (int t = 0; t < n_tok; ++t)
        if (a[t].q8_mixed != nullptr) return false;                         // STRATA_QFUSE: the default read
    hcp::launch(a, n_tok, st, (cudaStream_t) stream, hcp::kTicksRun);
    return true;
}
#else
void fused_gr_persist_init() {}
bool fused_gr_read_persist(const FusedGrArgs*, int, void*) { return false; }
#endif

}  // namespace strata::kernels



