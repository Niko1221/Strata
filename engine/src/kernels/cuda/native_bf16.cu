#include "strata/core/bw_dense_defaults.hpp"
#include "strata/core/q4_opt.hpp"
#include "strata/core/wide_lfuse_16.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/nv8211.hpp"
#include "strata/kernels/window_limits.hpp"
#include "strata/core/r9700_q4.hpp"
#include "strata/core/kqp_parallel.hpp"
#if __has_include("strata/core/kqp_cuda.hpp")
#include "strata/core/kqp_cuda.hpp"
#define STRATA_NATIVE_BF16_HAS_KQP_CUDA 1
#else
#define STRATA_NATIVE_BF16_HAS_KQP_CUDA 0
#endif
#include "s26_tsum.cuh"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/grid_pad.hpp"

#include <cuda_runtime.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {

// The FP32-activation MMVF implementation below is adapted from llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d, ggml/src/ggml-cuda/{mmvf.cu,common.cuh}.
// Scope: ordinary contiguous BF16 matrix, one FP32 activation vector, no fusion/ids/channels.
//
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
__device__ __forceinline__ float mmvf_warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_xor_sync(0xffffffffu, value, offset, 32);
    return value;
}

// `fast`: bit 0 = STRATA_SMALL_UNR bit 0, 2 = that plus STRATA_MMVF_CHECK (mmvf_fast).  The q4_lite 2048-wide reads (STRATA_Q4_OPT) take any
// non-zero `fast` on CUDA, as before.  A HIP q4_lite build (-DSTRATA_HALO_Q4_BUILD=ON, or the RDNA23 cards' build) compiles them only for the cards that
// switch them on: there they also need bit 2 (4), which mmvf_fast sets when q4_opt_enabled() (STRATA_HALO_Q4=1 on a Strix Halo), so every other AMD card
// in that binary reads a 2048-wide row as a build without the macro did.
#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
#define STRATA_MMVF_Q4W(fast) (((fast) & 4) != 0)
#else
#define STRATA_MMVF_Q4W(fast) ((fast) != 0)
#endif
#define STRATA_MMVF_CHK(fast) (((fast) & 3) == 2)

// STRATA_MMVF_CHECK=1 (diagnostic): the constant-trip fast path also runs the plain loop with volatile loads (so the loads happen again, later) and
// compares each thread's accumulator bit for bit: g_mmvf_chk[0] checks, [1] differing accumulators, [2..4] block / thread / n_in of the first one.
// A difference means the activations or weights changed between the early and the late loads (no arithmetic differs between the two loops).
__device__ unsigned long long g_mmvf_chk[8];
__device__ __forceinline__ void mmvf_chk_note(float a, float b, int blk, int t, int n_in) {
    atomicAdd(&g_mmvf_chk[0], 1ull);
    if (__float_as_uint(a) != __float_as_uint(b)) {
        if (atomicAdd(&g_mmvf_chk[1], 1ull) == 0ull) { g_mmvf_chk[2] = (unsigned long long) blk; g_mmvf_chk[3] = (unsigned long long) t; g_mmvf_chk[4] = (unsigned long long) n_in;
                                                       g_mmvf_chk[5] = __float_as_uint(a); g_mmvf_chk[6] = __float_as_uint(b); }
    }
}

template <int BLOCK_SIZE>
__global__ void bf16_f32_mmvf_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                    float* __restrict__ y, int n_in, int fast, int n_out) {
    if (blockIdx.x >= unsigned(n_out)) return;   // grid_pad's empty blocks
    const int t = threadIdx.x;
    const uint16_t* row = w + (size_t) blockIdx.x * n_in;
    const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(row);
    const float2* inputs2 = reinterpret_cast<const float2*>(x);
    __shared__ float partials[32];
    if (t < 32) partials[t] = 0.0f;
    __syncthreads();
    float acc = 0.0f;
#ifdef STRATA_Q4_OPT   // qwen4-opt: the q4_lite width (2048 inputs, 256 threads: four passes of one weight pair), the same FMAs in the same order as the loop below
    if (BLOCK_SIZE == 256 && STRATA_MMVF_Q4W(fast) && n_in == 2048) {
        uint32_t wv[4];
        float2 xv[4];
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) { wv[qq] = weights2[t + qq * BLOCK_SIZE]; xv[qq] = inputs2[t + qq * BLOCK_SIZE]; }
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) {
            acc = __fmaf_rn(f32_from_bf16((uint16_t) wv[qq]), xv[qq].x, acc);
            acc = __fmaf_rn(f32_from_bf16((uint16_t) (wv[qq] >> 16)), xv[qq].y, acc);
        }
    } else
#endif
    if (BLOCK_SIZE == 256 && fast != 0 && n_in == 2560) {
        // STRATA_SMALL_UNR bit 0: the router-shaped single-column read, five passes of one weight pair each (all in range), constant
        // trip count so the weight and activation loads of the five passes are in flight together.  The same FMAs in the same order.
        uint32_t wv[5];
        float2 xv[5];
#pragma unroll
        for (int qq = 0; qq < 5; ++qq) { wv[qq] = weights2[t + qq * BLOCK_SIZE]; xv[qq] = inputs2[t + qq * BLOCK_SIZE]; }
#pragma unroll
        for (int qq = 0; qq < 5; ++qq) {
            acc = __fmaf_rn(f32_from_bf16((uint16_t) wv[qq]), xv[qq].x, acc);
            acc = __fmaf_rn(f32_from_bf16((uint16_t) (wv[qq] >> 16)), xv[qq].y, acc);
        }
        if (STRATA_MMVF_CHK(fast)) {
            float acc2 = 0.0f;
            for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
                const uint32_t weight = *(const volatile uint32_t*) (weights2 + pair);
                const volatile float* ip = reinterpret_cast<const volatile float*>(inputs2 + pair);
                const float2 input = make_float2(ip[0], ip[1]);
                acc2 = __fmaf_rn(f32_from_bf16((uint16_t) weight), input.x, acc2);
                acc2 = __fmaf_rn(f32_from_bf16((uint16_t) (weight >> 16)), input.y, acc2);
            }
            mmvf_chk_note(acc, acc2, (int) blockIdx.x, t, n_in);
        }
    } else
    for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
        const uint32_t weight = weights2[pair];
        const float2 input = inputs2[pair];
        // Match the two ordered multiply-adds in ggml_cuda_mad, not a pair sum followed by one add.
        acc = __fmaf_rn(f32_from_bf16((uint16_t) weight), input.x, acc);
        acc = __fmaf_rn(f32_from_bf16((uint16_t) (weight >> 16)), input.y, acc);
    }
    acc = mmvf_warp_sum(acc);
    if constexpr (BLOCK_SIZE > 32) {
        // All lanes have the same reduced value; one store avoids a same-value shared-memory race.
        if ((t & 31) == 0) partials[t / 32] = acc;
        __syncthreads();
        if (t < 32) acc = mmvf_warp_sum(partials[t]);
    }
    if (t == 0) y[blockIdx.x] = acc;
}

// the same kernel for up to 8 activation rows - the weight row is read ONCE and every
// token keeps its own accumulator with exactly the single-row kernel's order (pairs, two ordered FMAs, the same warp
// and block reductions), so each output is bit-identical to a bf16_f32_mmvf_kernel launch of its own.
template <int BLOCK_SIZE, int NT, bool EXACT_T = true, bool GRID_T = false>
__global__ void bf16_f32_mmvf_multi_kernel(const float* x_, int64_t ldx, const uint16_t* __restrict__ w,
                                          float* y_, int64_t ldy, int n_in, int n_tok, int fast) {
    const int token0 = GRID_T ? (int) blockIdx.y * NT : 0;
    const float* STRATA_PDL_RESTRICT x = x_ + (int64_t) token0 * ldx;   // __restrict__ below sm_70 only (pdl.hpp, #1469)
    float* STRATA_PDL_RESTRICT y = y_ + (int64_t) token0 * ldy;
    if constexpr (GRID_T) n_tok = min(NT, n_tok - token0);
    const int t = threadIdx.x;
    const uint16_t* row = w + (size_t) blockIdx.x * n_in;
    const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(row);
    __shared__ float partials[NT][32];
    if (t < 32) {
#pragma unroll
        for (int k = 0; k < NT; ++k) partials[k][t] = 0.0f;
    }
    __syncthreads();
    float acc[NT];
#pragma unroll
    for (int k = 0; k < NT; ++k) acc[k] = 0.0f;
    // PDL (pdl.hpp): this thread's first PRE weight pairs are loaded before waiting for the activations
    constexpr int PRE = (kPdlPrefetch && NT <= 8) ? 8 : 0;
    uint32_t wpre[PRE > 0 ? PRE : 1];
#pragma unroll
    for (int q = 0; q < PRE; ++q) {
        const int pair = t + q * BLOCK_SIZE;
        wpre[q] = pair < n_in / 2 ? __ldg(weights2 + pair) : 0u;
    }
    pdl_wait();
    bool ran_fast = false;
    if constexpr (!GRID_T && BLOCK_SIZE == 256 && NT <= 8) {
#ifdef STRATA_Q4_OPT   // qwen4-opt: the q4_lite width, as in bf16_f32_mmvf_kernel
    if (STRATA_MMVF_Q4W(fast) && n_in == 2048) {
        ran_fast = true;
        float2 xin[NT][4];
#pragma unroll
        for (int qq = 0; qq < 4; ++qq)
#pragma unroll
            for (int k = 0; k < NT; ++k)
                if (EXACT_T || k < n_tok) xin[k][qq] = *(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + (t + qq * BLOCK_SIZE));
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) {
            uint32_t weight;
            if constexpr (PRE >= 4) weight = wpre[qq];
            else weight = __ldg(weights2 + t + qq * BLOCK_SIZE);
            const float w0 = f32_from_bf16((uint16_t) weight), w1 = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                if (EXACT_T || k < n_tok) {
                    acc[k] = __fmaf_rn(w0, xin[k][qq].x, acc[k]);
                    acc[k] = __fmaf_rn(w1, xin[k][qq].y, acc[k]);
                }
            }
        }
    } else
#endif
    if (fast != 0 && n_in == 2560) {
        ran_fast = true;
        // BW-DENSE (STRATA_SMALL_UNR bit 0): the router-shaped read (2560 inputs, 256 threads: five passes of one weight pair each, all
        // in range) with constant trip counts, so the activation loads of every pass are in flight together instead of one memory
        // latency a pass.  The same FMAs in the same order (pass ascending, w0 then w1): bitwise the loop below.
        float2 xin[NT][5];
#pragma unroll
        for (int qq = 0; qq < 5; ++qq)
#pragma unroll
            for (int k = 0; k < NT; ++k)
                if (EXACT_T || k < n_tok) xin[k][qq] = *(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + (t + qq * BLOCK_SIZE));
#pragma unroll
        for (int qq = 0; qq < 5; ++qq) {
            uint32_t weight;
            if constexpr (PRE >= 5) weight = wpre[qq];
            else weight = __ldg(weights2 + t + qq * BLOCK_SIZE);
            const float w0 = f32_from_bf16((uint16_t) weight), w1 = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                if (EXACT_T || k < n_tok) {
                    acc[k] = __fmaf_rn(w0, xin[k][qq].x, acc[k]);
                    acc[k] = __fmaf_rn(w1, xin[k][qq].y, acc[k]);
                }
            }
        }
        if (STRATA_MMVF_CHK(fast)) {
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                if (EXACT_T || k < n_tok) {
                    float acc2 = 0.0f;
                    for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
                        const uint32_t weight = *(const volatile uint32_t*) (weights2 + pair);
                        const volatile float* ip = reinterpret_cast<const volatile float*>(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + pair);
                        const float2 input = make_float2(ip[0], ip[1]);
                        acc2 = __fmaf_rn(f32_from_bf16((uint16_t) weight), input.x, acc2);
                        acc2 = __fmaf_rn(f32_from_bf16((uint16_t) (weight >> 16)), input.y, acc2);
                    }
                    mmvf_chk_note(acc[k], acc2, (int) blockIdx.x, t, n_in);
                }
            }
        }
    }
    }
    if (!ran_fast) {
    int q = 0;
    for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE, ++q) {
        const uint32_t weight = q < PRE ? wpre[q] : __ldg(weights2 + pair);
        const float w0 = f32_from_bf16((uint16_t) weight), w1 = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            if (EXACT_T || k < n_tok) {
                const float2 input = *(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + pair);
                acc[k] = __fmaf_rn(w0, input.x, acc[k]);
                acc[k] = __fmaf_rn(w1, input.y, acc[k]);
            }
        }
    }
    }
#pragma unroll
    for (int k = 0; k < NT; ++k)
        if (EXACT_T || k < n_tok) acc[k] = mmvf_warp_sum(acc[k]);
    if constexpr (BLOCK_SIZE > 32) {
        if ((t & 31) == 0)
#pragma unroll
            for (int k = 0; k < NT; ++k)
                if (EXACT_T || k < n_tok) partials[k][t / 32] = acc[k];
        __syncthreads();
        if (t < 32)
#pragma unroll
            for (int k = 0; k < NT; ++k)
                if (EXACT_T || k < n_tok) acc[k] = mmvf_warp_sum(partials[k][t]);
    }
    if (t == 0)
#pragma unroll
        for (int k = 0; k < NT; ++k)
            if (EXACT_T || k < n_tok) y[(size_t) k * ldy + blockIdx.x] = acc[k];
}

// S25 (STRATA_MMVF_ROWS=1): RPB output rows per block. Each block read its row's weights once but all T activation
// rows again (n_out blocks x T x n_in floats through L2 - the part that grew with T); here a block reads the
// activations once for RPB rows. Per output, thread t still walks pairs t, t + BLOCK_SIZE, ... with the same two
// ordered FMAs and the same warp and block reductions: bit-identical to bf16_f32_mmvf_multi_kernel.
// S26 STRATA_LFUSE=1 (AUX): one more block computes row 0 of w_aux into y_aux[k * ldy_aux] - the same per-output
// code, so each aux output is bitwise what its own bf16_f32_mmvf_multi_kernel launch gave (the shared expert's gate)
template <int BLOCK_SIZE, int NT, int RPB, bool TS = false, bool AUX = false>
__global__ void bf16_f32_mmvf_rows_kernel(const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w,
                                          float* __restrict__ y, int64_t ldy, int n_in, int n_out, int n_tok,
                                          const uint16_t* __restrict__ w_aux = nullptr, float* __restrict__ y_aux = nullptr,
                                          int64_t ldy_aux = 0) {
    const int t = threadIdx.x;
    int o0 = blockIdx.x * RPB;
    if constexpr (AUX) {
        if (blockIdx.x == gridDim.x - 1) { w = w_aux; y = y_aux; ldy = ldy_aux; n_out = 1; o0 = 0; }
    }
    __shared__ float partials[RPB][NT][32];
    if constexpr (BLOCK_SIZE > 32) {
        if (t < 32)
#pragma unroll
            for (int r = 0; r < RPB; ++r)
#pragma unroll
                for (int k = 0; k < NT; ++k) partials[r][k][t] = 0.0f;
        __syncthreads();
    }
    float acc[RPB][NT];
#pragma unroll
    for (int r = 0; r < RPB; ++r)
#pragma unroll
        for (int k = 0; k < NT; ++k) acc[r][k] = 0.0f;
    for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
        float2 in[NT];
#pragma unroll
        for (int k = 0; k < NT; ++k)
            if (k < n_tok) in[k] = reinterpret_cast<const float2*>(x + (size_t) k * ldx)[pair];
#pragma unroll
        for (int r = 0; r < RPB; ++r) {
            if (o0 + r >= n_out) break;
            const uint32_t weight = reinterpret_cast<const uint32_t*>(w + (size_t) (o0 + r) * n_in)[pair];
            const float w0 = f32_from_bf16((uint16_t) weight), w1 = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                if (k < n_tok) {
                    acc[r][k] = __fmaf_rn(w0, in[k].x, acc[r][k]);
                    acc[r][k] = __fmaf_rn(w1, in[k].y, acc[r][k]);
                }
            }
        }
    }
    if constexpr (TS) {   // S26 STRATA_TSUM=1: the RPB x NT warp sums (both stages) as transposed butterflies, bitwise the same
        constexpr int V = RPB * NT, P = s26ts::pow2_ceil(V);
        const int lane = t & 31, j = s26ts::tsum_token<P>(lane);
        const bool own = lane == s26ts::tsum_lane<P>(j) && j < V;
        float v[P];
#pragma unroll
        for (int q = 0; q < P; ++q) v[q] = q < V ? acc[q / NT][q % NT] : 0.0f;
        float sum = s26ts::tsum<P>(v, lane);
        if constexpr (BLOCK_SIZE > 32) {
            if (own) partials[j / NT][j % NT][t / 32] = sum;
            __syncthreads();
            if (t >= 32) return;
#pragma unroll
            for (int q = 0; q < P; ++q) v[q] = q < V ? partials[q / NT][q % NT][t] : 0.0f;
            sum = s26ts::tsum<P>(v, lane);
        }
        const int r = j / NT, k = j % NT;
        if (own && o0 + r < n_out && k < n_tok) y[(size_t) k * ldy + o0 + r] = sum;
        return;
    }
#pragma unroll
    for (int r = 0; r < RPB; ++r)
#pragma unroll
        for (int k = 0; k < NT; ++k) acc[r][k] = mmvf_warp_sum(acc[r][k]);
    if constexpr (BLOCK_SIZE > 32) {
        if ((t & 31) == 0)
#pragma unroll
            for (int r = 0; r < RPB; ++r)
#pragma unroll
                for (int k = 0; k < NT; ++k) partials[r][k][t / 32] = acc[r][k];
        __syncthreads();
        if (t < 32)
#pragma unroll
            for (int r = 0; r < RPB; ++r)
#pragma unroll
                for (int k = 0; k < NT; ++k) acc[r][k] = mmvf_warp_sum(partials[r][k][t]);
    }
    if (t == 0)
#pragma unroll
        for (int r = 0; r < RPB; ++r)
            if (o0 + r < n_out)
#pragma unroll
                for (int k = 0; k < NT; ++k)
                    if (k < n_tok) y[(size_t) k * ldy + o0 + r] = acc[r][k];
}

// Mode 2 selects only the Qwen4 pair kernels. Leave other projections on the default path.
int mmvf_rows_mode() {
    static const int mode = [] {
        const char* v = std::getenv("STRATA_MMVF_ROWS");
#if defined(STRATA_Q4_LITE) && !defined(__HIPCC__)
        if (v && v[0] == '2' && !v[1]) {
            const char* check = std::getenv("STRATA_MMVF_CHECK");
            return strata::core::q4_opt_enabled() && !(check && check[0] == '1') ? 2 : 0;
        }
#endif
        return v && v[0] == '1' ? 1 : 0;
    }();
    return mode;
}

#if defined(STRATA_Q4_LITE) && !defined(__HIPCC__)
// Qwen4 K=2048 preserves the 256-thread pair order. Each CTA processes two rows
// so both reuse the activation vector, with one inter-warp barrier. A group
// of 8 lanes recovers the second XOR butterfly (the other 24 inputs are 0).
template<int NT>
__global__ void __launch_bounds__(256, 3)
bf16_mmvf_2048_pair_kernel(const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w,
                           float* __restrict__ y, int64_t ldy) {
    constexpr int K = 2048;
    static_assert(NT >= 1 && NT <= 8);
    const int tid = threadIdx.x;
    const int row = int(blockIdx.x) * 2;
    const auto* w0 = reinterpret_cast<const uint32_t*>(w + size_t(row) * K);
    const auto* w1 = w0 + K / 2;
    float a[2][NT] = {};
#pragma unroll
    for (int q = 0; q < K / 512; ++q) {
        const int p = tid + q * 256;
        const uint32_t av = __ldg(w0 + p), bv = __ldg(w1 + p);
        const float a0 = f32_from_bf16(uint16_t(av)), a1 = f32_from_bf16(uint16_t(av >> 16));
        const float b0 = f32_from_bf16(uint16_t(bv)), b1 = f32_from_bf16(uint16_t(bv >> 16));
#pragma unroll
        for (int c = 0; c < NT; ++c) {
            const float2 xv = __ldg(reinterpret_cast<const float2*>(x + c * ldx) + p);
            a[0][c] = __fmaf_rn(a1, xv.y, __fmaf_rn(a0, xv.x, a[0][c]));
            a[1][c] = __fmaf_rn(b1, xv.y, __fmaf_rn(b0, xv.x, a[1][c]));
        }
    }
    __shared__ float partial[2 * NT * 8];
#pragma unroll
    for (int i = 0; i < 2 * NT; ++i) {
        const float sum = mmvf_warp_sum(a[i / NT][i % NT]);
        if ((tid & 31) == 0) partial[8 * i + tid / 32] = sum;
    }
    __syncthreads();
    // Drop only whole warps. Lanes past the final group still participate in the shuffle.
    if ((tid & ~31) >= 2 * NT * 8) return;
    const int idx = tid / 8;
    float sum = idx < 2 * NT ? __fadd_rn(partial[tid], 0.0f) : 0.0f;
#pragma unroll
    for (int d = 4; d; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d, 8);
    if ((tid & 7) == 0 && idx < 2 * NT) y[(idx % NT) * ldy + row + idx / NT] = sum;
}
#endif

template <int B>
void launch_rows(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy, int n_in, int n_out, int n_tok,
                 cudaStream_t st, const uint16_t* w_aux = nullptr, float* y_aux = nullptr, int64_t ldy_aux = 0) {
    constexpr int RPB = 4;
    const unsigned nb = (unsigned) ((n_out + RPB - 1) / RPB);
    static const bool ts = [] { const char* v = std::getenv("STRATA_TSUM"); return v && v[0] == '1'; }();
    if (w_aux != nullptr) {   // S26 STRATA_LFUSE: + one aux row block
#define S26_AUX(TSV) \
        if (n_tok <= 4) bf16_f32_mmvf_rows_kernel<B, 4, RPB, TSV, true><<<nb + 1, B, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, n_tok, w_aux, y_aux, ldy_aux); \
        else bf16_f32_mmvf_rows_kernel<B, 8, RPB, TSV, true><<<nb + 1, B, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, n_tok, w_aux, y_aux, ldy_aux);
        if (ts) { S26_AUX(true) } else { S26_AUX(false) }
#undef S26_AUX
        return;
    }
    if (ts) {
        if (n_tok <= 4) bf16_f32_mmvf_rows_kernel<B, 4, RPB, true><<<nb, B, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, n_tok);
        else bf16_f32_mmvf_rows_kernel<B, 8, RPB, true><<<nb, B, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, n_tok);
        return;
    }
    if (n_tok <= 4) bf16_f32_mmvf_rows_kernel<B, 4, RPB><<<nb, B, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, n_tok);
    else bf16_f32_mmvf_rows_kernel<B, 8, RPB><<<nb, B, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, n_tok);
}

void mmvf_chk_report() {
    unsigned long long h[8] = {};
    if (cudaMemcpyFromSymbol(h, g_mmvf_chk, sizeof(h)) != cudaSuccess) return;
    std::fprintf(stderr, "strata mmvf check: %llu accumulators compared, %llu differ; first: block %llu thread %llu n_in %llu fast %08llx plain %08llx\n", h[0], h[1], h[2], h[3], h[4], h[5], h[6]);
}
// BW-DENSE STRATA_SMALL_UNR bit 0: see bf16_f32_mmvf_multi_kernel (bw_dense_defaults.hpp: on for a 12.0 card, else off; the variable wins)
int mmvf_fast_bit() {
    static int per_dev[64];   // 0 unknown, else bit + 1
    const char* e = std::getenv("STRATA_SMALL_UNR");
    if (e != nullptr) return std::atoi(e) & 1;
#if defined(__HIPCC__)
    return 0;
#else
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 0; }
    if (!per_dev[dev]) {
        int ma = 0, mi = 0;
        const bool ok = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = 1 + (ok ? (strata::small_unr_default(ma, mi) & 1) : 0);
    }
    return per_dev[dev] - 1;
#endif
}
// AMD-Q STRATA_MMVF_CHECK=1 (with the switch on): the kernel also computes the plain read and counts the accumulators that differ (2 = check mode)
int mmvf_fast() {
    const int b = mmvf_fast_bit();
    if (b == 0) return 0;
    static const bool chk = [] {
        const char* c = std::getenv("STRATA_MMVF_CHECK");
        const bool on = c != nullptr && c[0] == '1';
        if (on) std::atexit(mmvf_chk_report);
        return on;
    }();
#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
    // the q4_lite 2048-wide read (STRATA_MMVF_Q4W): only where q4_opt_enabled() (a constant false without STRATA_Q4_OPT)
    return (chk ? 2 : b) | (strata::core::q4_opt_enabled() ? 4 : 0);
#else
    return chk ? 2 : b;
#endif
}
int mmvf_block_size(int64_t n_in) {
    int best = 32;
    int64_t best_iterations = (n_in + 63) / 64;
    for (int candidate = 64; candidate <= 256; candidate += 32) {
        const int64_t iterations = (n_in + 2 * candidate - 1) / (2 * candidate);
        if (iterations < best_iterations) {
            best_iterations = iterations;
            best = candidate;
        }
    }
    return best;
}

}  // namespace

#ifdef STRATA_Q4_OPT
// ---- qwen4-opt (alesha-pro/Strata 0d42d69f1a): the shared expert's gate row (w_aux -> y_aux) rides in the router GEMV launch of a 1..8 row window, one extra CTA
// (STRATA_LFUSE; before, only the rows kernels took it, opt-in STRATA_MMVF_ROWS).  Each CTA is the plain / multi kernel's: bitwise the separate launches.
template <int BLOCK_SIZE>
__global__ void bf16_f32_mmvf_aux1_kernel(const float* x_, const uint16_t* __restrict__ w,
                                          float* y_, const uint16_t* __restrict__ w_aux,
                                          float* y_aux_, int n_in, int n_out, int fast) {
    const float* STRATA_PDL_RESTRICT x = x_;
    float* STRATA_PDL_RESTRICT y = y_;
    float* STRATA_PDL_RESTRICT y_aux = y_aux_;
    const int t = threadIdx.x;
    const bool is_aux = (int) blockIdx.x >= n_out;
    const uint16_t* row = is_aux ? w_aux : (w + (size_t) blockIdx.x * n_in);
    static_assert(BLOCK_SIZE >= 32 && BLOCK_SIZE % 32 == 0 && BLOCK_SIZE <= 1024,
                  "BLOCK_SIZE must be a warp multiple in [32, 1024]");
    const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(row);
    constexpr int NWARPS = BLOCK_SIZE / 32;
    __shared__ float partials[NWARPS];
    float acc = 0.0f;
    if (BLOCK_SIZE == 256 && STRATA_MMVF_Q4W(fast) && n_in == 2048) {
        uint32_t wv[4];
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) wv[qq] = __ldg(weights2 + t + qq * BLOCK_SIZE);
        pdl_wait();
        const float2* inputs2 = reinterpret_cast<const float2*>(x);
        float2 xv[4];
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) xv[qq] = inputs2[t + qq * BLOCK_SIZE];
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) {
            acc = __fmaf_rn(f32_from_bf16((uint16_t) wv[qq]), xv[qq].x, acc);
            acc = __fmaf_rn(f32_from_bf16((uint16_t) (wv[qq] >> 16)), xv[qq].y, acc);
        }
    } else {
        pdl_wait();
        const float2* inputs2 = reinterpret_cast<const float2*>(x);
        for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
            const uint32_t weight = weights2[pair];
            const float2 input = inputs2[pair];
            acc = __fmaf_rn(f32_from_bf16((uint16_t) weight), input.x, acc);
            acc = __fmaf_rn(f32_from_bf16((uint16_t) (weight >> 16)), input.y, acc);
        }
    }
    pdl_trigger();
    acc = mmvf_warp_sum(acc);
    if constexpr (BLOCK_SIZE > 32) {
        if ((t & 31) == 0) partials[t / 32] = acc;
        __syncthreads();
        if (t < 32) acc = mmvf_warp_sum(t < NWARPS ? partials[t] : 0.0f);
    }
    if (t == 0) {
        if (is_aux) y_aux[0] = acc;
        else y[blockIdx.x] = acc;
    }
}

template <int BLOCK_SIZE, int NT>
__global__ void bf16_f32_mmvf_multi_aux_cta_kernel(const float* x_, int64_t ldx, const uint16_t* __restrict__ w,
                                                   float* y_, int64_t ldy, const uint16_t* __restrict__ w_aux,
                                                   float* y_aux_, int64_t ldy_aux, int n_in, int n_out, int fast) {
    const float* STRATA_PDL_RESTRICT x = x_;
    float* STRATA_PDL_RESTRICT y = y_;
    float* STRATA_PDL_RESTRICT y_aux = y_aux_;
    const int t = threadIdx.x;
    const bool is_aux = (int) blockIdx.x >= n_out;
    static_assert(BLOCK_SIZE >= 32 && BLOCK_SIZE % 32 == 0 && BLOCK_SIZE <= 1024,
                  "BLOCK_SIZE must be a warp multiple in [32, 1024]");
    const uint16_t* row = is_aux ? w_aux : (w + (size_t) blockIdx.x * n_in);
    const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(row);
    constexpr int NWARPS = BLOCK_SIZE / 32;
    __shared__ float partials[NT][NWARPS];
    float acc[NT];
#pragma unroll
    for (int k = 0; k < NT; ++k) acc[k] = 0.0f;
    if (BLOCK_SIZE == 256 && STRATA_MMVF_Q4W(fast) && n_in == 2048) {
        uint32_t wv[4];
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) wv[qq] = __ldg(weights2 + t + qq * BLOCK_SIZE);
        pdl_wait();
        if constexpr (NT <= 4) {
            float2 xin[NT][4];
#pragma unroll
            for (int qq = 0; qq < 4; ++qq)
#pragma unroll
                for (int k = 0; k < NT; ++k)
                    xin[k][qq] = *(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + (t + qq * BLOCK_SIZE));
#pragma unroll
            for (int qq = 0; qq < 4; ++qq) {
                const float w0 = f32_from_bf16((uint16_t) wv[qq]), w1 = f32_from_bf16((uint16_t) (wv[qq] >> 16));
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    acc[k] = __fmaf_rn(w0, xin[k][qq].x, acc[k]);
                    acc[k] = __fmaf_rn(w1, xin[k][qq].y, acc[k]);
                }
            }
        } else {
#pragma unroll
            for (int qq = 0; qq < 4; ++qq) {
                const float w0 = f32_from_bf16((uint16_t) wv[qq]), w1 = f32_from_bf16((uint16_t) (wv[qq] >> 16));
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    const float2 input = *(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + (t + qq * BLOCK_SIZE));
                    acc[k] = __fmaf_rn(w0, input.x, acc[k]);
                    acc[k] = __fmaf_rn(w1, input.y, acc[k]);
                }
            }
        }
    } else {
        pdl_wait();
        for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
            const uint32_t weight = __ldg(weights2 + pair);
            const float w0 = f32_from_bf16((uint16_t) weight), w1 = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                const float2 input = *(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + pair);
                acc[k] = __fmaf_rn(w0, input.x, acc[k]);
                acc[k] = __fmaf_rn(w1, input.y, acc[k]);
            }
        }
    }
    pdl_trigger();
#pragma unroll
    for (int k = 0; k < NT; ++k) {
        acc[k] = mmvf_warp_sum(acc[k]);
        if constexpr (BLOCK_SIZE > 32) {
            if ((t & 31) == 0) partials[k][t / 32] = acc[k];
        }
    }
    if constexpr (BLOCK_SIZE > 32) {
        __syncthreads();
        if (t < 32) {
#pragma unroll
            for (int k = 0; k < NT; ++k) acc[k] = mmvf_warp_sum(t < NWARPS ? partials[k][t] : 0.0f);
        }
    }
    if (t == 0) {
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            if (is_aux) y_aux[(size_t) k * ldy_aux] = acc[k];
            else y[(size_t) k * ldy + blockIdx.x] = acc[k];
        }
    }
}
#endif   // STRATA_Q4_OPT

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
// R9700 (gfx1201) 1-launch BF16 WMMA router + shared-expert gate (n_in=2048, n_out=256, T=4..16).
// 17 CTAs (16 router tiles of 16 rows + 1 aux CTA) x 256 threads (8 waves, 8-way K-split = 256 K-elems/wave).
// Cuts 40-layer router GEMV from 1.13 ms -> ~0.15 ms!
__global__ void __launch_bounds__(256) bf16_router_wmma_r97_kernel(
    const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w,
    float* __restrict__ y, int64_t ldy, const uint16_t* __restrict__ w_aux,
    float* __restrict__ y_aux, int64_t ldy_aux, int n_tok) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
    const int tid = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    if (blockIdx.x == 16) {
        // Aux CTA: exact FP32 dot for the 1 shared-expert gate row (w_aux[2048])
        __shared__ float partials[16][8];
        const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(w_aux);
        float acc[16];
#pragma unroll
        for (int k = 0; k < 16; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) {
            const uint32_t wt = __ldg(weights2 + tid + qq * 256);
            const float w0 = f32_from_bf16((uint16_t) wt), w1 = f32_from_bf16((uint16_t) (wt >> 16));
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                if (k < n_tok) {
                    const float2 inp = __ldg(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + (tid + qq * 256));
                    acc[k] = __fmaf_rn(w0, inp.x, acc[k]);
                    acc[k] = __fmaf_rn(w1, inp.y, acc[k]);
                }
            }
        }
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            if (k < n_tok) {
                acc[k] = mmvf_warp_sum(acc[k]);
                if (lane == 0) partials[k][wave] = acc[k];
            }
        }
        __syncthreads();
        if (tid < n_tok) {
            float s = 0.0f;
#pragma unroll
            for (int wv = 0; wv < 8; ++wv) s += partials[tid][wv];
            y_aux[(size_t) tid * ldy_aux] = s;
        }
        return;
    }

    using bf16x8_t = __bf16 __attribute__((ext_vector_type(8)));
    using f32x8_t  = float  __attribute__((ext_vector_type(8)));
    // Each wave handles 256 K-elements (k0 = wave * 256) in 16 steps of 16 -> 16 BF16 WMMAs!
    // Stage X_bf16[16 tokens][256 K] per wave? Better: 16*2048*2 = 64 KB is too big; stream 256 K per CTA?
    // Even cleaner: stage 16 tokens x 16 K per wave in registers directly!
    // Wait: lane (hi, l16) in WMMA needs token l16's K[hi*8 .. hi*8+7]! Every lane reads its OWN 8 floats directly from L2/L1!
    const int l16 = lane & 15;
    const int hi  = lane >> 4;
    const int row0 = (int) blockIdx.x * 16;
    const int r_my = row0 + l16;
    const int k_base = wave * 256;
    const uint16_t* w_row = w + (size_t) r_my * 2048u + k_base;
    const float* x_tok = (l16 < n_tok) ? (x + (size_t) l16 * ldx + k_base) : nullptr;

    f32x8_t c_hi = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32x8_t c_cor = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int ks = 0; ks < 256; ks += 16) {
        // Load 8 BF16 weights for row r_my, K = ks + hi*8 .. +7 (128-bit coalesced load!)
        const uint4 wv = *reinterpret_cast<const uint4*>(w_row + ks + hi * 8);
        const uint32_t wa[4] = {wv.x, wv.y, wv.z, wv.w};
        const bf16x8_t a = __builtin_bit_cast(bf16x8_t, wa);
        // Exact 3-way BF16 split of FP32 x (x = x_hi + x_md + x_lo): FULL 24-bit FP32 mantissa (0 bits lost!)
        uint32_t xb_hi[4] = {0u, 0u, 0u, 0u};
        uint32_t xb_md[4] = {0u, 0u, 0u, 0u};
        uint32_t xb_lo[4] = {0u, 0u, 0u, 0u};
        if (x_tok != nullptr) {
            const float4 x0 = *reinterpret_cast<const float4*>(x_tok + ks + hi * 8);
            const float4 x1 = *reinterpret_cast<const float4*>(x_tok + ks + hi * 8 + 4);
            auto split3 = [](float v, uint32_t& h, uint32_t& m, uint32_t& l) {
                uint32_t u = __float_as_uint(v);
                uint32_t uh = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
                float r1 = v - __uint_as_float(uh);
                uint32_t u1 = __float_as_uint(r1);
                uint32_t um = (u1 + 0x7fffu + ((u1 >> 16) & 1u)) & 0xffff0000u;
                float r2 = r1 - __uint_as_float(um);
                uint32_t u2 = __float_as_uint(r2);
                uint32_t ul = (u2 + 0x7fffu + ((u2 >> 16) & 1u)) >> 16;
                h = uh >> 16; m = um >> 16; l = ul;
            };
            uint32_t h0, m0, l0, h1, m1, l1;
            split3(x0.x, h0, m0, l0); split3(x0.y, h1, m1, l1); xb_hi[0] = h0 | (h1 << 16); xb_md[0] = m0 | (m1 << 16); xb_lo[0] = l0 | (l1 << 16);
            split3(x0.z, h0, m0, l0); split3(x0.w, h1, m1, l1); xb_hi[1] = h0 | (h1 << 16); xb_md[1] = m0 | (m1 << 16); xb_lo[1] = l0 | (l1 << 16);
            split3(x1.x, h0, m0, l0); split3(x1.y, h1, m1, l1); xb_hi[2] = h0 | (h1 << 16); xb_md[2] = m0 | (m1 << 16); xb_lo[2] = l0 | (l1 << 16);
            split3(x1.z, h0, m0, l0); split3(x1.w, h1, m1, l1); xb_hi[3] = h0 | (h1 << 16); xb_md[3] = m0 | (m1 << 16); xb_lo[3] = l0 | (l1 << 16);
        }
        const bf16x8_t b_hi = __builtin_bit_cast(bf16x8_t, xb_hi);
        const bf16x8_t b_md = __builtin_bit_cast(bf16x8_t, xb_md);
        const bf16x8_t b_lo = __builtin_bit_cast(bf16x8_t, xb_lo);
        c_cor = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b_lo, c_cor);
        c_cor = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b_md, c_cor);
        c_hi  = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b_hi, c_hi);
    }
    __shared__ float red[8][16][16];  // 8 KB LDS: [wave][token][row_in_tile]
    if (l16 < n_tok) {
#pragma unroll
        for (int k = 0; k < 8; ++k) red[wave][l16][hi * 8 + k] = c_hi[k] + c_cor[k];
    }
    __syncthreads();
    // 256 threads = 16 tokens x 16 rows -> 1 thread per output!
    const int tk = tid >> 4;
    const int rr = tid & 15;
    if (tk < n_tok) {
        float s = 0.0f;
#pragma unroll
        for (int wv = 0; wv < 8; ++wv) s += red[wv][tk][rr];
        y[(size_t) tk * ldy + row0 + rr] = s;
    }
#else
    (void) x; (void) ldx; (void) w; (void) y; (void) ldy; (void) w_aux; (void) y_aux; (void) ldy_aux; (void) n_tok;
#endif
}

// General R9700 (gfx1201) 2-way BF16 WMMA GEMM for n_in % 256 == 0, n_out % 16 == 0, T <= 16:
// Accelerates ple_key, ple_value, q_idx, k_idx, attn_k, attn_v, and router projections!
__global__ void __launch_bounds__(256) bf16_gemm_wmma_r97_kernel(
    const float* __restrict__ x, int64_t ldx,
    const uint16_t* __restrict__ w, float* __restrict__ y, int64_t ldy,
    int n_in, int n_tok) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
    using bf16x8_t = __bf16 __attribute__((ext_vector_type(8)));
    using f32x8_t  = float  __attribute__((ext_vector_type(8)));
    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int row0 = (int) blockIdx.x * 16;
    const int r_my = row0 + l16;
    const int k_per_wave = n_in >> 3;
    const int k_base = wave * k_per_wave;
    const uint16_t* w_row = w + (size_t) r_my * (size_t) n_in + k_base;
    const float* x_tok = (l16 < n_tok) ? (x + (size_t) l16 * ldx + k_base) : nullptr;

    f32x8_t c_hi = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32x8_t c_cor = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int ks = 0; ks < k_per_wave; ks += 16) {
        const uint4 wv = *reinterpret_cast<const uint4*>(w_row + ks + hi * 8);
        const uint32_t wa[4] = {wv.x, wv.y, wv.z, wv.w};
        const bf16x8_t a = __builtin_bit_cast(bf16x8_t, wa);
        // Exact 3-way BF16 split of FP32 x (x = x_hi + x_md + x_lo): FULL 24-bit FP32 mantissa (0 bits lost!)
        uint32_t xb_hi[4] = {0u, 0u, 0u, 0u};
        uint32_t xb_md[4] = {0u, 0u, 0u, 0u};
        uint32_t xb_lo[4] = {0u, 0u, 0u, 0u};
        if (x_tok != nullptr) {
            const float4 x0 = *reinterpret_cast<const float4*>(x_tok + ks + hi * 8);
            const float4 x1 = *reinterpret_cast<const float4*>(x_tok + ks + hi * 8 + 4);
            auto split3 = [](float v, uint32_t& h, uint32_t& m, uint32_t& l) {
                uint32_t u = __float_as_uint(v);
                uint32_t uh = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
                float r1 = v - __uint_as_float(uh);
                uint32_t u1 = __float_as_uint(r1);
                uint32_t um = (u1 + 0x7fffu + ((u1 >> 16) & 1u)) & 0xffff0000u;
                float r2 = r1 - __uint_as_float(um);
                uint32_t u2 = __float_as_uint(r2);
                uint32_t ul = (u2 + 0x7fffu + ((u2 >> 16) & 1u)) >> 16;
                h = uh >> 16; m = um >> 16; l = ul;
            };
            uint32_t h0, m0, l0, h1, m1, l1;
            split3(x0.x, h0, m0, l0); split3(x0.y, h1, m1, l1); xb_hi[0] = h0 | (h1 << 16); xb_md[0] = m0 | (m1 << 16); xb_lo[0] = l0 | (l1 << 16);
            split3(x0.z, h0, m0, l0); split3(x0.w, h1, m1, l1); xb_hi[1] = h0 | (h1 << 16); xb_md[1] = m0 | (m1 << 16); xb_lo[1] = l0 | (l1 << 16);
            split3(x1.x, h0, m0, l0); split3(x1.y, h1, m1, l1); xb_hi[2] = h0 | (h1 << 16); xb_md[2] = m0 | (m1 << 16); xb_lo[2] = l0 | (l1 << 16);
            split3(x1.z, h0, m0, l0); split3(x1.w, h1, m1, l1); xb_hi[3] = h0 | (h1 << 16); xb_md[3] = m0 | (m1 << 16); xb_lo[3] = l0 | (l1 << 16);
        }
        const bf16x8_t b_hi = __builtin_bit_cast(bf16x8_t, xb_hi);
        const bf16x8_t b_md = __builtin_bit_cast(bf16x8_t, xb_md);
        const bf16x8_t b_lo = __builtin_bit_cast(bf16x8_t, xb_lo);
        c_cor = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b_lo, c_cor);
        c_cor = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b_md, c_cor);
        c_hi  = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b_hi, c_hi);
    }
    __shared__ float red[8][16][16];
    if (l16 < n_tok) {
#pragma unroll
        for (int k = 0; k < 8; ++k) red[wave][l16][hi * 8 + k] = c_hi[k] + c_cor[k];
    }
    __syncthreads();
    const int tk = tid >> 4;
    const int rr = tid & 15;
    if (tk < n_tok) {
        float s = 0.0f;
#pragma unroll
        for (int wv = 0; wv < 8; ++wv) s += red[wv][tk][rr];
        y[(size_t) tk * ldy + row0 + rr] = s;
    }
#else
    (void) x; (void) ldx; (void) w; (void) y; (void) ldy; (void) n_in; (void) n_tok;
#endif
}

template <int MTILE>
__global__ void __launch_bounds__(256) bf16_router_wmma_mt_r97_kernel(
    const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w,
    float* __restrict__ y, int64_t ldy, const uint16_t* __restrict__ w_aux,
    float* __restrict__ y_aux, int64_t ldy_aux, int n_tok) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
    constexpr int kRows = MTILE * 16;
    const int tid = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    if (blockIdx.x == 16) {
        __shared__ float partials[kRows][8];
        const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(w_aux);
        for (int mt = 0; mt < MTILE; ++mt) {
            const int t0 = mt * 16;
            const int nt = min(16, max(0, n_tok - t0));
            if (nt <= 0) break;
            float acc[16] = {};
#pragma unroll
            for (int qq = 0; qq < 4; ++qq) {
                const uint32_t wt = __ldg(weights2 + tid + qq * 256);
                const float w0 = f32_from_bf16((uint16_t) wt), w1 = f32_from_bf16((uint16_t) (wt >> 16));
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    if (k < nt) {
                        const float2 inp = __ldg(reinterpret_cast<const float2*>(x + (size_t) (t0 + k) * ldx) + (tid + qq * 256));
                        acc[k] = __fmaf_rn(w0, inp.x, acc[k]);
                        acc[k] = __fmaf_rn(w1, inp.y, acc[k]);
                    }
                }
            }
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                if (k < nt) {
                    acc[k] = mmvf_warp_sum(acc[k]);
                    if (lane == 0) partials[t0 + k][wave] = acc[k];
                }
            }
        }
        __syncthreads();
        if (tid < n_tok) {
            float s = 0.0f;
#pragma unroll
            for (int wv = 0; wv < 8; ++wv) s += partials[tid][wv];
            y_aux[(size_t) tid * ldy_aux] = s;
        }
        return;
    }

    using bf16x8_t = __bf16 __attribute__((ext_vector_type(8)));
    using f32x8_t  = float  __attribute__((ext_vector_type(8)));
    const int l16 = lane & 15;
    const int hi  = lane >> 4;
    const int row0 = (int) blockIdx.x * 16;
    const int r_my = row0 + l16;
    const int k_base = wave * 256;
    const uint16_t* w_row = w + (size_t) r_my * 2048u + k_base;

    auto split3 = [](float v, uint32_t& h, uint32_t& m, uint32_t& l) {
        uint32_t u = __float_as_uint(v);
        uint32_t uh = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
        float r1 = v - __uint_as_float(uh);
        uint32_t u1 = __float_as_uint(r1);
        uint32_t um = (u1 + 0x7fffu + ((u1 >> 16) & 1u)) & 0xffff0000u;
        float r2 = r1 - __uint_as_float(um);
        uint32_t u2 = __float_as_uint(r2);
        uint32_t ul = (u2 + 0x7fffu + ((u2 >> 16) & 1u)) >> 16;
        h = uh >> 16; m = um >> 16; l = ul;
    };

    f32x8_t c_hi[MTILE], c_cor[MTILE];
#pragma unroll
    for (int mt = 0; mt < MTILE; ++mt) {
        c_hi[mt]  = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
        c_cor[mt] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    }

#pragma unroll 1
    for (int ks = 0; ks < 256; ks += 16) {
        const uint4 wv = *reinterpret_cast<const uint4*>(w_row + ks + hi * 8);
        const uint32_t wa[4] = {wv.x, wv.y, wv.z, wv.w};
        const bf16x8_t a = __builtin_bit_cast(bf16x8_t, wa);
#pragma unroll
        for (int mt = 0; mt < MTILE; ++mt) {
            const int tk = mt * 16 + l16;
            uint32_t xb_hi[4] = {0u, 0u, 0u, 0u};
            uint32_t xb_md[4] = {0u, 0u, 0u, 0u};
            uint32_t xb_lo[4] = {0u, 0u, 0u, 0u};
            if (tk < n_tok) {
                const float* xp = x + (size_t) tk * ldx + k_base + ks + hi * 8;
                const float4 x0 = *reinterpret_cast<const float4*>(xp);
                const float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
                uint32_t h0, m0, l0, h1, m1, l1;
                split3(x0.x, h0, m0, l0); split3(x0.y, h1, m1, l1); xb_hi[0] = h0 | (h1 << 16); xb_md[0] = m0 | (m1 << 16); xb_lo[0] = l0 | (l1 << 16);
                split3(x0.z, h0, m0, l0); split3(x0.w, h1, m1, l1); xb_hi[1] = h0 | (h1 << 16); xb_md[1] = m0 | (m1 << 16); xb_lo[1] = l0 | (l1 << 16);
                split3(x1.x, h0, m0, l0); split3(x1.y, h1, m1, l1); xb_hi[2] = h0 | (h1 << 16); xb_md[2] = m0 | (m1 << 16); xb_lo[2] = l0 | (l1 << 16);
                split3(x1.z, h0, m0, l0); split3(x1.w, h1, m1, l1); xb_hi[3] = h0 | (h1 << 16); xb_md[3] = m0 | (m1 << 16); xb_lo[3] = l0 | (l1 << 16);
            }
            c_cor[mt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, __builtin_bit_cast(bf16x8_t, xb_lo), c_cor[mt]);
            c_cor[mt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, __builtin_bit_cast(bf16x8_t, xb_md), c_cor[mt]);
            c_hi[mt]  = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, __builtin_bit_cast(bf16x8_t, xb_hi), c_hi[mt]);
        }
    }
    __shared__ float red[8][kRows][16];
#pragma unroll
    for (int mt = 0; mt < MTILE; ++mt) {
        const int tk = mt * 16 + l16;
        if (tk < n_tok) {
#pragma unroll
            for (int k = 0; k < 8; ++k) red[wave][tk][hi * 8 + k] = c_hi[mt][k] + c_cor[mt][k];
        }
    }
    __syncthreads();
    for (int idx = tid; idx < n_tok * 16; idx += 256) {
        const int tk = idx >> 4;
        const int rr = idx & 15;
        float s = 0.0f;
#pragma unroll
        for (int wv = 0; wv < 8; ++wv) s += red[wv][tk][rr];
        y[(size_t) tk * ldy + row0 + rr] = s;
    }
#else
    (void) x; (void) ldx; (void) w; (void) y; (void) ldy; (void) w_aux; (void) y_aux; (void) ldy_aux; (void) n_tok;
#endif
}

template <int MTILE>
__global__ void __launch_bounds__(256) bf16_gemm_wmma_mt_r97_kernel(
    const float* __restrict__ x, int64_t ldx,
    const uint16_t* __restrict__ w1, float* __restrict__ y1, int64_t ldy1, int n_out1,
    const uint16_t* __restrict__ w2, float* __restrict__ y2, int64_t ldy2,
    int n_in, int n_tok) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
    constexpr int kRows = MTILE * 16;
    using bf16x8_t = __bf16 __attribute__((ext_vector_type(8)));
    using f32x8_t  = float  __attribute__((ext_vector_type(8)));
    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int b1 = n_out1 >> 4;
    const int bx = (int) blockIdx.x;
    const bool is2 = (w2 != nullptr && bx >= b1);
    const uint16_t* w = is2 ? w2 : w1;
    float* y = is2 ? y2 : y1;
    const int64_t ldy = is2 ? ldy2 : ldy1;
    const int row0 = (is2 ? (bx - b1) : bx) * 16;
    const int r_my = row0 + l16;
    const int k_per_wave = n_in >> 3;
    const int k_base = wave * k_per_wave;
    const uint16_t* w_row = w + (size_t) r_my * (size_t) n_in + k_base;

    auto split3 = [](float v, uint32_t& h, uint32_t& m, uint32_t& l) {
        uint32_t u = __float_as_uint(v);
        uint32_t uh = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
        float r1 = v - __uint_as_float(uh);
        uint32_t u1 = __float_as_uint(r1);
        uint32_t um = (u1 + 0x7fffu + ((u1 >> 16) & 1u)) & 0xffff0000u;
        float r2 = r1 - __uint_as_float(um);
        uint32_t u2 = __float_as_uint(r2);
        uint32_t ul = (u2 + 0x7fffu + ((u2 >> 16) & 1u)) >> 16;
        h = uh >> 16; m = um >> 16; l = ul;
    };

    f32x8_t c_hi[MTILE], c_cor[MTILE];
#pragma unroll
    for (int mt = 0; mt < MTILE; ++mt) {
        c_hi[mt]  = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
        c_cor[mt] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    }

#pragma unroll 1
    for (int ks = 0; ks < k_per_wave; ks += 16) {
        const uint4 wv = *reinterpret_cast<const uint4*>(w_row + ks + hi * 8);
        const uint32_t wa[4] = {wv.x, wv.y, wv.z, wv.w};
        const bf16x8_t a = __builtin_bit_cast(bf16x8_t, wa);
#pragma unroll
        for (int mt = 0; mt < MTILE; ++mt) {
            const int tk = mt * 16 + l16;
            uint32_t xb_hi[4] = {0u, 0u, 0u, 0u};
            uint32_t xb_md[4] = {0u, 0u, 0u, 0u};
            uint32_t xb_lo[4] = {0u, 0u, 0u, 0u};
            if (tk < n_tok) {
                const float* xp = x + (size_t) tk * ldx + k_base + ks + hi * 8;
                const float4 x0 = *reinterpret_cast<const float4*>(xp);
                const float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
                uint32_t h0, m0, l0, h1, m1, l1;
                split3(x0.x, h0, m0, l0); split3(x0.y, h1, m1, l1); xb_hi[0] = h0 | (h1 << 16); xb_md[0] = m0 | (m1 << 16); xb_lo[0] = l0 | (l1 << 16);
                split3(x0.z, h0, m0, l0); split3(x0.w, h1, m1, l1); xb_hi[1] = h0 | (h1 << 16); xb_md[1] = m0 | (m1 << 16); xb_lo[1] = l0 | (l1 << 16);
                split3(x1.x, h0, m0, l0); split3(x1.y, h1, m1, l1); xb_hi[2] = h0 | (h1 << 16); xb_md[2] = m0 | (m1 << 16); xb_lo[2] = l0 | (l1 << 16);
                split3(x1.z, h0, m0, l0); split3(x1.w, h1, m1, l1); xb_hi[3] = h0 | (h1 << 16); xb_md[3] = m0 | (m1 << 16); xb_lo[3] = l0 | (l1 << 16);
            }
            c_cor[mt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, __builtin_bit_cast(bf16x8_t, xb_lo), c_cor[mt]);
            c_cor[mt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, __builtin_bit_cast(bf16x8_t, xb_md), c_cor[mt]);
            c_hi[mt]  = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, __builtin_bit_cast(bf16x8_t, xb_hi), c_hi[mt]);
        }
    }
    __shared__ float red[8][kRows][16];
#pragma unroll
    for (int mt = 0; mt < MTILE; ++mt) {
        const int tk = mt * 16 + l16;
        if (tk < n_tok) {
#pragma unroll
            for (int k = 0; k < 8; ++k) red[wave][tk][hi * 8 + k] = c_hi[mt][k] + c_cor[mt][k];
        }
    }
    __syncthreads();
    for (int idx = tid; idx < n_tok * 16; idx += 256) {
        const int tk = idx >> 4;
        const int rr = idx & 15;
        float s = 0.0f;
#pragma unroll
        for (int wv = 0; wv < 8; ++wv) s += red[wv][tk][rr];
        y[(size_t) tk * ldy + row0 + rr] = s;
    }
#else
    (void) x; (void) ldx; (void) w1; (void) y1; (void) ldy1; (void) n_out1;
    (void) w2; (void) y2; (void) ldy2; (void) n_in; (void) n_tok;
#endif
}

#endif

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
// R9700 (gfx1201) 0-ULP bit-identical multi-row BF16 GEMV (RPB rows/CTA, static 4-token chunks -> 0 m0 stalls,
// 4x fewer x loads vs 1-row/CTA, bitwise identical to bf16_f32_mmvf_multi_kernel<256, NT, true>).
template <int K0, int NT, int RPB>
__device__ __forceinline__ void bf16_r97_fma4(float acc[RPB][NT], const float w0[RPB], const float w1[RPB],
                                              const float* __restrict__ x, int64_t ldx, int pair) {
    auto one = [&](int k) {
        const float2 xin = *(reinterpret_cast<const float2*>(x + (size_t) k * (size_t) ldx) + pair);
#pragma unroll
        for (int r = 0; r < RPB; ++r) {
            acc[r][k] = __fmaf_rn(w0[r], xin.x, acc[r][k]);
            acc[r][k] = __fmaf_rn(w1[r], xin.y, acc[r][k]);
        }
    };
    if constexpr (K0 + 0 < NT) one(K0 + 0);
    if constexpr (K0 + 1 < NT) one(K0 + 1);
    if constexpr (K0 + 2 < NT) one(K0 + 2);
    if constexpr (K0 + 3 < NT) one(K0 + 3);
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
    for (int r = 0; r < RPB; ++r) {
        if constexpr (K0 + 0 < NT) asm volatile("" : "+v"(acc[r][K0 + 0]));
        if constexpr (K0 + 1 < NT) asm volatile("" : "+v"(acc[r][K0 + 1]));
        if constexpr (K0 + 2 < NT) asm volatile("" : "+v"(acc[r][K0 + 2]));
        if constexpr (K0 + 3 < NT) asm volatile("" : "+v"(acc[r][K0 + 3]));
    }
#endif
}

template <int NT, int RPB, bool AUX = false>
__global__ void __launch_bounds__(256, 2) bf16_f32_mmvf_rows_r97_kernel(
    const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w, float* __restrict__ y, int64_t ldy,
    int n_in, int n_out, const uint16_t* __restrict__ w_aux = nullptr, float* __restrict__ y_aux = nullptr,
    int64_t ldy_aux = 0) {
    const int t = threadIdx.x;
    const int lane = t & 31, warp = t >> 5;
    int o0 = (int) blockIdx.x * RPB;
    bool is_aux = false;
    if constexpr (AUX) {
        if ((int) blockIdx.x == (int) gridDim.x - 1) {
            is_aux = true;
            w = w_aux; y = y_aux; ldy = ldy_aux; n_out = 1; o0 = 0;
        }
    }
    const int n_pairs = n_in >> 1;
    const uint32_t* w2 = reinterpret_cast<const uint32_t*>(w);
    float acc[RPB][NT];
#pragma unroll
    for (int r = 0; r < RPB; ++r)
#pragma unroll
        for (int k = 0; k < NT; ++k) acc[r][k] = 0.0f;

#pragma unroll 1
    for (int pair = t; pair < n_pairs; pair += 256) {
        float w0[RPB], w1[RPB];
#pragma unroll
        for (int r = 0; r < RPB; ++r) {
            const int row = o0 + r;
            if (!is_aux ? (row < n_out) : (r == 0)) {
                const uint32_t packed = __ldg(w2 + (size_t) row * (size_t) n_pairs + pair);
                w0[r] = f32_from_bf16((uint16_t) packed);
                w1[r] = f32_from_bf16((uint16_t) (packed >> 16));
            } else {
                w0[r] = 0.0f; w1[r] = 0.0f;
            }
        }
        bf16_r97_fma4<0,  NT, RPB>(acc, w0, w1, x, ldx, pair);
        bf16_r97_fma4<4,  NT, RPB>(acc, w0, w1, x, ldx, pair);
        bf16_r97_fma4<8,  NT, RPB>(acc, w0, w1, x, ldx, pair);
        bf16_r97_fma4<12, NT, RPB>(acc, w0, w1, x, ldx, pair);
    }

    __shared__ float partials[RPB][NT][32];
    if (t < 32) {
#pragma unroll
        for (int r = 0; r < RPB; ++r)
#pragma unroll
            for (int k = 0; k < NT; ++k) partials[r][k][t] = 0.0f;
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < RPB; ++r) {
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            const float s = mmvf_warp_sum(acc[r][k]);
            if (lane == 0) partials[r][k][warp] = s;
        }
    }
    __syncthreads();
    if (t < 32) {
#pragma unroll
        for (int r = 0; r < RPB; ++r) {
            const int row = o0 + r;
            if (!is_aux ? (row < n_out) : (r == 0)) {
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    const float sum = mmvf_warp_sum(partials[r][k][t]);
                    if (t == 0) y[(size_t) k * (size_t) ldy + row] = sum;
                }
            }
        }
    }
}


// Phase 4A: 0-ULP 512-thread Multi-Group LDS-Cached BF16 GEMV for R9700 (gfx1201):
// NGRP=2 groups of 256 threads share 16 KB LDS float2 sx[T_CHUNK][256], each group handles RPB rows (1 or 2)
// with explicit 1D acc0/acc1 arrays (V <= 56, PRIV = 0!). When AUX=true, grid = ceil(n_out / (2*RPB)) = 64 CTAs
// EXACT (eliminates the 65th straggler CTA wave on 64-CU R9700!) and blockIdx.x==0 grp==0 folds w_aux in-place!
template <int T0, int T_CHUNK, int NT, int RPB>
__device__ __forceinline__ void bf16_lds_r97_chunk(
    float* __restrict__ acc0, float* __restrict__ acc1,
    float w00, float w10, float w01, float w11,
    float2 (&sx)[T_CHUNK][256], const float* __restrict__ x, int64_t ldx,
    int pair_base, int n_pairs, int tid, int sub_tid) {
    constexpr int TOT = T_CHUNK * 256;
    for (int idx = tid; idx < TOT; idx += 512) {
        const int tc = idx >> 8;
        const int lp = idx & 255;
        const int p = pair_base + lp;
        if (T0 + tc < NT && p < n_pairs) {
            sx[tc][lp] = *(reinterpret_cast<const float2*>(x + (size_t) (T0 + tc) * (size_t) ldx) + p);
        }
    }
    __syncthreads();
    if (pair_base + sub_tid < n_pairs) {
        auto one = [&](int c, int k) {
            const float2 xin = sx[c][sub_tid];
            acc0[k] = __fmaf_rn(w00, xin.x, acc0[k]);
            acc0[k] = __fmaf_rn(w10, xin.y, acc0[k]);
            if constexpr (RPB >= 2) {
                acc1[k] = __fmaf_rn(w01, xin.x, acc1[k]);
                acc1[k] = __fmaf_rn(w11, xin.y, acc1[k]);
            }
        };
        if constexpr (T0 + 0 < NT && 0 < T_CHUNK) one(0, T0 + 0);
        if constexpr (T0 + 1 < NT && 1 < T_CHUNK) one(1, T0 + 1);
        if constexpr (T0 + 2 < NT && 2 < T_CHUNK) one(2, T0 + 2);
        if constexpr (T0 + 3 < NT && 3 < T_CHUNK) one(3, T0 + 3);
#if defined(__HIP_DEVICE_COMPILE__)
        if constexpr (T0 + 0 < NT && 0 < T_CHUNK) { asm volatile("" : "+v"(acc0[T0 + 0])); if constexpr (RPB >= 2) asm volatile("" : "+v"(acc1[T0 + 0])); }
        if constexpr (T0 + 1 < NT && 1 < T_CHUNK) { asm volatile("" : "+v"(acc0[T0 + 1])); if constexpr (RPB >= 2) asm volatile("" : "+v"(acc1[T0 + 1])); }
        if constexpr (T0 + 2 < NT && 2 < T_CHUNK) { asm volatile("" : "+v"(acc0[T0 + 2])); if constexpr (RPB >= 2) asm volatile("" : "+v"(acc1[T0 + 2])); }
        if constexpr (T0 + 3 < NT && 3 < T_CHUNK) { asm volatile("" : "+v"(acc0[T0 + 3])); if constexpr (RPB >= 2) asm volatile("" : "+v"(acc1[T0 + 3])); }
#endif
        if constexpr (T0 + 4 < NT && 4 < T_CHUNK) one(4, T0 + 4);
        if constexpr (T0 + 5 < NT && 5 < T_CHUNK) one(5, T0 + 5);
        if constexpr (T0 + 6 < NT && 6 < T_CHUNK) one(6, T0 + 6);
        if constexpr (T0 + 7 < NT && 7 < T_CHUNK) one(7, T0 + 7);
#if defined(__HIP_DEVICE_COMPILE__)
        if constexpr (T0 + 4 < NT && 4 < T_CHUNK) { asm volatile("" : "+v"(acc0[T0 + 4])); if constexpr (RPB >= 2) asm volatile("" : "+v"(acc1[T0 + 4])); }
        if constexpr (T0 + 5 < NT && 5 < T_CHUNK) { asm volatile("" : "+v"(acc0[T0 + 5])); if constexpr (RPB >= 2) asm volatile("" : "+v"(acc1[T0 + 5])); }
        if constexpr (T0 + 6 < NT && 6 < T_CHUNK) { asm volatile("" : "+v"(acc0[T0 + 6])); if constexpr (RPB >= 2) asm volatile("" : "+v"(acc1[T0 + 6])); }
        if constexpr (T0 + 7 < NT && 7 < T_CHUNK) { asm volatile("" : "+v"(acc0[T0 + 7])); if constexpr (RPB >= 2) asm volatile("" : "+v"(acc1[T0 + 7])); }
#endif
    }
    __syncthreads();
}

template <int NT, int RPB, bool AUX = false>
__global__ void __launch_bounds__(512, 2) bf16_f32_mmvf_grp_lds_r97_kernel(
    const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w, float* __restrict__ y, int64_t ldy,
    int n_in, int n_out, const uint16_t* __restrict__ w_aux = nullptr, float* __restrict__ y_aux = nullptr,
    int64_t ldy_aux = 0) {
    constexpr int T_CHUNK = (NT < 8) ? NT : 8;
    const int tid = (int) threadIdx.x;
    const int grp = tid >> 8;
    const int sub_tid = tid & 255;
    const int lane = sub_tid & 31;
    const int lwarp = sub_tid >> 5;
    const int row0 = (int) blockIdx.x * (2 * RPB) + grp * RPB;
    const int row1 = row0 + 1;
    const int n_pairs = n_in >> 1;
    const uint32_t* w2 = reinterpret_cast<const uint32_t*>(w);

    __shared__ union {
        float2 sx[T_CHUNK][256];
        float partials[2][RPB][NT][32];
    } sm;

    float acc0[NT];
    float acc1[RPB >= 2 ? NT : 1];
#pragma unroll
    for (int k = 0; k < NT; ++k) {
        acc0[k] = 0.0f;
        if constexpr (RPB >= 2) acc1[k] = 0.0f;
    }

#pragma unroll 1
    for (int pair_base = 0; pair_base < n_pairs; pair_base += 256) {
        const int pair = pair_base + sub_tid;
        float w00 = 0.0f, w10 = 0.0f, w01 = 0.0f, w11 = 0.0f;
        if (pair < n_pairs) {
            if (row0 < n_out) {
                const uint32_t pk = __ldg(w2 + (size_t) row0 * (size_t) n_pairs + pair);
                w00 = f32_from_bf16((uint16_t) pk);
                w10 = f32_from_bf16((uint16_t) (pk >> 16));
            }
            if constexpr (RPB >= 2) {
                if (row1 < n_out) {
                    const uint32_t pk = __ldg(w2 + (size_t) row1 * (size_t) n_pairs + pair);
                    w01 = f32_from_bf16((uint16_t) pk);
                    w11 = f32_from_bf16((uint16_t) (pk >> 16));
                }
            }
        }
        bf16_lds_r97_chunk<0, T_CHUNK, NT, RPB>(acc0, acc1, w00, w10, w01, w11, sm.sx, x, ldx, pair_base, n_pairs, tid, sub_tid);
        if constexpr (T_CHUNK < NT)
            bf16_lds_r97_chunk<T_CHUNK, T_CHUNK, NT, RPB>(acc0, acc1, w00, w10, w01, w11, sm.sx, x, ldx, pair_base, n_pairs, tid, sub_tid);
    }

    if (sub_tid < 32) {
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            sm.partials[grp][0][k][sub_tid] = 0.0f;
            if constexpr (RPB >= 2) sm.partials[grp][1][k][sub_tid] = 0.0f;
        }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < NT; ++k) {
        const float s0 = mmvf_warp_sum(acc0[k]);
        if (lane == 0) sm.partials[grp][0][k][lwarp] = s0;
        if constexpr (RPB >= 2) {
            const float s1 = mmvf_warp_sum(acc1[k]);
            if (lane == 0) sm.partials[grp][1][k][lwarp] = s1;
        }
    }
    __syncthreads();
    if (sub_tid < 32) {
        if (row0 < n_out) {
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                const float sum = mmvf_warp_sum(sm.partials[grp][0][k][sub_tid]);
                if (sub_tid == 0) y[(size_t) k * (size_t) ldy + row0] = sum;
            }
        }
        if constexpr (RPB >= 2) {
            if (row1 < n_out) {
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    const float sum = mmvf_warp_sum(sm.partials[grp][1][k][sub_tid]);
                    if (sub_tid == 0) y[(size_t) k * (size_t) ldy + row1] = sum;
                }
            }
        }
    }
    if constexpr (AUX) {
        if (blockIdx.x == 0) {
            __syncthreads();
            if (grp == 0) {
#pragma unroll
                for (int k = 0; k < NT; ++k) acc0[k] = 0.0f;
                const uint32_t* wa2 = reinterpret_cast<const uint32_t*>(w_aux);
                for (int pair = sub_tid; pair < n_pairs; pair += 256) {
                    const uint32_t pk = __ldg(wa2 + pair);
                    const float a0 = f32_from_bf16((uint16_t) pk);
                    const float a1 = f32_from_bf16((uint16_t) (pk >> 16));
#pragma unroll
                    for (int k = 0; k < NT; ++k) {
                        const float2 xin = *(reinterpret_cast<const float2*>(x + (size_t) k * (size_t) ldx) + pair);
                        acc0[k] = __fmaf_rn(a0, xin.x, acc0[k]);
                        acc0[k] = __fmaf_rn(a1, xin.y, acc0[k]);
                    }
                }
                if (sub_tid < 32) {
#pragma unroll
                    for (int k = 0; k < NT; ++k) sm.partials[0][0][k][sub_tid] = 0.0f;
                }
            }
            __syncthreads();
            if (grp == 0) {
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    const float s0 = mmvf_warp_sum(acc0[k]);
                    if (lane == 0) sm.partials[0][0][k][lwarp] = s0;
                }
            }
            __syncthreads();
            if (grp == 0 && sub_tid < 32) {
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    const float sum = mmvf_warp_sum(sm.partials[0][0][k][sub_tid]);
                    if (sub_tid == 0) y_aux[(size_t) k * (size_t) ldy_aux] = sum;
                }
            }
        }
    }
}

template <int RPB, bool AUX>
static void launch_bf16_grp_lds_r97(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                                    int n_in, int n_out, int n_tok, cudaStream_t st,
                                    const uint16_t* w_aux = nullptr, float* y_aux = nullptr, int64_t ldy_aux = 0) {
    const unsigned grid = (unsigned) ((n_out + 2 * RPB - 1) / (2 * RPB));
    switch (n_tok) {
        case 4:  bf16_f32_mmvf_grp_lds_r97_kernel<4,  RPB, AUX><<<grid, 512, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 5:  bf16_f32_mmvf_grp_lds_r97_kernel<5,  RPB, AUX><<<grid, 512, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 6:  bf16_f32_mmvf_grp_lds_r97_kernel<6,  RPB, AUX><<<grid, 512, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 7:  bf16_f32_mmvf_grp_lds_r97_kernel<7,  RPB, AUX><<<grid, 512, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 8:  bf16_f32_mmvf_grp_lds_r97_kernel<8,  RPB, AUX><<<grid, 512, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 9:  bf16_f32_mmvf_grp_lds_r97_kernel<9,  RPB, AUX><<<grid, 512, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 10: bf16_f32_mmvf_grp_lds_r97_kernel<10, RPB, AUX><<<grid, 512, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 11: bf16_f32_mmvf_grp_lds_r97_kernel<11, RPB, AUX><<<grid, 512, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 12: bf16_f32_mmvf_grp_lds_r97_kernel<12, RPB, AUX><<<grid, 512, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 13: bf16_f32_mmvf_grp_lds_r97_kernel<13, RPB, AUX><<<grid, 512, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 14: bf16_f32_mmvf_grp_lds_r97_kernel<14, RPB, AUX><<<grid, 512, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 15: bf16_f32_mmvf_grp_lds_r97_kernel<15, RPB, AUX><<<grid, 512, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 16: bf16_f32_mmvf_grp_lds_r97_kernel<16, RPB, AUX><<<grid, 512, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        default: break;
    }
}

template <int RPB, bool AUX>
static void launch_bf16_rows_r97(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                                 int n_in, int n_out, int n_tok, cudaStream_t st,
                                 const uint16_t* w_aux = nullptr, float* y_aux = nullptr, int64_t ldy_aux = 0) {
    const unsigned grid = (unsigned) ((n_out + RPB - 1) / RPB) + (AUX ? 1u : 0u);
    switch (n_tok) {
        case 4:  bf16_f32_mmvf_rows_r97_kernel<4,  RPB, AUX><<<grid, 256, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 5:  bf16_f32_mmvf_rows_r97_kernel<5,  RPB, AUX><<<grid, 256, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 6:  bf16_f32_mmvf_rows_r97_kernel<6,  RPB, AUX><<<grid, 256, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 7:  bf16_f32_mmvf_rows_r97_kernel<7,  RPB, AUX><<<grid, 256, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 8:  bf16_f32_mmvf_rows_r97_kernel<8,  RPB, AUX><<<grid, 256, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 9:  bf16_f32_mmvf_rows_r97_kernel<9,  RPB, AUX><<<grid, 256, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 10: bf16_f32_mmvf_rows_r97_kernel<10, RPB, AUX><<<grid, 256, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 11: bf16_f32_mmvf_rows_r97_kernel<11, RPB, AUX><<<grid, 256, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 12: bf16_f32_mmvf_rows_r97_kernel<12, RPB, AUX><<<grid, 256, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 13: bf16_f32_mmvf_rows_r97_kernel<13, RPB, AUX><<<grid, 256, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 14: bf16_f32_mmvf_rows_r97_kernel<14, RPB, AUX><<<grid, 256, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 15: bf16_f32_mmvf_rows_r97_kernel<15, RPB, AUX><<<grid, 256, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 16: bf16_f32_mmvf_rows_r97_kernel<16, RPB, AUX><<<grid, 256, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        default: break;
    }
}
#endif

// Opt-in STRATA_WIDE_LFUSE_16=1: 2D blockIdx.y 8-token-tiled router + shared-gate aux GEMV for n_tok = 9..kVerifyMaxT.
// Each CTA processes at most TILE_T (=8) tokens [t0, t0 + nt) with the exact same 8-row register footprint (STACK:0)
// and ascending-pair __fmaf_rn + warp/CTA mmvf_warp_sum order as bf16_f32_mmvf_multi_kernel (0-ULP bit-identical).
template <int BLOCK_SIZE, int TILE_T>
__global__ void __launch_bounds__(BLOCK_SIZE)
bf16_f32_mmvf_multi_aux_wide_cta_kernel(const float* x_, int64_t ldx, const uint16_t* __restrict__ w,
                                        float* y_, int64_t ldy, const uint16_t* __restrict__ w_aux,
                                        float* y_aux_, int64_t ldy_aux, int n_in, int n_out, int n_tok, int fast) {
    const float* STRATA_PDL_RESTRICT x = x_;
    float* STRATA_PDL_RESTRICT y = y_;
    float* STRATA_PDL_RESTRICT y_aux = y_aux_;
    const int t = threadIdx.x;
    const int t0 = (int) blockIdx.y * TILE_T;
    const int rem = n_tok - t0;
    if (rem <= 0) return;
    const int nt = rem < TILE_T ? rem : TILE_T;
    const bool is_aux = (int) blockIdx.x >= n_out;
    static_assert(BLOCK_SIZE >= 32 && BLOCK_SIZE % 32 == 0 && BLOCK_SIZE <= 1024,
                  "BLOCK_SIZE must be a warp multiple in [32, 1024]");
    const uint16_t* row = is_aux ? w_aux : (w + (size_t) blockIdx.x * (size_t) n_in);
    const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(row);
    constexpr int NWARPS = BLOCK_SIZE / 32;
    __shared__ float partials[TILE_T][NWARPS];
    float acc[TILE_T];
#pragma unroll
    for (int k = 0; k < TILE_T; ++k) acc[k] = 0.0f;
#ifdef STRATA_Q4_OPT
    if (BLOCK_SIZE == 256 && STRATA_MMVF_Q4W(fast) && n_in == 2048) {
        uint32_t wv[4];
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) wv[qq] = __ldg(weights2 + t + qq * BLOCK_SIZE);
        pdl_wait();
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) {
            const float w0 = f32_from_bf16((uint16_t) wv[qq]), w1 = f32_from_bf16((uint16_t) (wv[qq] >> 16));
#pragma unroll
            for (int k = 0; k < TILE_T; ++k) {
                if (k < nt) {
                    const float2 input = *(reinterpret_cast<const float2*>(x + (size_t) (t0 + k) * (size_t) ldx) + (t + qq * BLOCK_SIZE));
                    acc[k] = __fmaf_rn(w0, input.x, acc[k]);
                    acc[k] = __fmaf_rn(w1, input.y, acc[k]);
                }
            }
        }
    } else
#else
    (void) fast;
#endif
    {
        pdl_wait();
        for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
            const uint32_t weight = __ldg(weights2 + pair);
            const float w0 = f32_from_bf16((uint16_t) weight), w1 = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
            for (int k = 0; k < TILE_T; ++k) {
                if (k < nt) {
                    const float2 input = *(reinterpret_cast<const float2*>(x + (size_t) (t0 + k) * (size_t) ldx) + pair);
                    acc[k] = __fmaf_rn(w0, input.x, acc[k]);
                    acc[k] = __fmaf_rn(w1, input.y, acc[k]);
                }
            }
        }
    }
    pdl_trigger();
#pragma unroll
    for (int k = 0; k < TILE_T; ++k) {
        if (k < nt) {
            acc[k] = mmvf_warp_sum(acc[k]);
            if constexpr (BLOCK_SIZE > 32) {
                if ((t & 31) == 0) partials[k][t / 32] = acc[k];
            }
        }
    }
    if constexpr (BLOCK_SIZE > 32) {
        __syncthreads();
        if (t < 32) {
#pragma unroll
            for (int k = 0; k < TILE_T; ++k) {
                if (k < nt) acc[k] = mmvf_warp_sum(t < NWARPS ? partials[k][t] : 0.0f);
            }
        }
    }
    if (t == 0) {
#pragma unroll
        for (int k = 0; k < TILE_T; ++k) {
            if (k < nt) {
                if (is_aux) y_aux[(size_t) (t0 + k) * (size_t) ldy_aux] = acc[k];
                else y[(size_t) (t0 + k) * (size_t) ldy + blockIdx.x] = acc[k];
            }
        }
    }
}

static bool bf16_tc_enabled();

bool bf16_gemv_fp32_mmvf_multi_aux(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                                   int64_t n_in, int64_t n_out, int n_tok, const uint16_t* w_aux, float* y_aux,
                                   int64_t ldy_aux, void* stream) {
#ifdef STRATA_Q4_OPT
    if (strata::core::q4_opt_enabled() && n_tok == 1 && n_out >= 64 && n_in > 0 && (n_in & 1) == 0 && x != nullptr && w != nullptr &&
        y != nullptr && w_aux != nullptr && y_aux != nullptr && (reinterpret_cast<uintptr_t>(x) & 7u) == 0) {
        const cudaStream_t st = (cudaStream_t) stream;
        const int ni = (int) n_in, no = (int) n_out, f = mmvf_fast();
        const bool use_pdl = strata::nv8211_sm120_current();
        if (use_pdl) {
            switch (mmvf_block_size(n_in)) {
                case 32:  launch_pdl(bf16_f32_mmvf_aux1_kernel<32>,  dim3((unsigned)(no + 1)), dim3(32),  0, st, x, w, y, w_aux, y_aux, ni, no, f); break;
                case 64:  launch_pdl(bf16_f32_mmvf_aux1_kernel<64>,  dim3((unsigned)(no + 1)), dim3(64),  0, st, x, w, y, w_aux, y_aux, ni, no, f); break;
                case 96:  launch_pdl(bf16_f32_mmvf_aux1_kernel<96>,  dim3((unsigned)(no + 1)), dim3(96),  0, st, x, w, y, w_aux, y_aux, ni, no, f); break;
                case 128: launch_pdl(bf16_f32_mmvf_aux1_kernel<128>, dim3((unsigned)(no + 1)), dim3(128), 0, st, x, w, y, w_aux, y_aux, ni, no, f); break;
                case 160: launch_pdl(bf16_f32_mmvf_aux1_kernel<160>, dim3((unsigned)(no + 1)), dim3(160), 0, st, x, w, y, w_aux, y_aux, ni, no, f); break;
                case 192: launch_pdl(bf16_f32_mmvf_aux1_kernel<192>, dim3((unsigned)(no + 1)), dim3(192), 0, st, x, w, y, w_aux, y_aux, ni, no, f); break;
                case 224: launch_pdl(bf16_f32_mmvf_aux1_kernel<224>, dim3((unsigned)(no + 1)), dim3(224), 0, st, x, w, y, w_aux, y_aux, ni, no, f); break;
                default:  launch_pdl(bf16_f32_mmvf_aux1_kernel<256>, dim3((unsigned)(no + 1)), dim3(256), 0, st, x, w, y, w_aux, y_aux, ni, no, f); break;
            }
        } else {
            switch (mmvf_block_size(n_in)) {
                case 32:  bf16_f32_mmvf_aux1_kernel<32><<<(unsigned)(no + 1), 32, 0, st>>>(x, w, y, w_aux, y_aux, ni, no, f); break;
                case 64:  bf16_f32_mmvf_aux1_kernel<64><<<(unsigned)(no + 1), 64, 0, st>>>(x, w, y, w_aux, y_aux, ni, no, f); break;
                case 96:  bf16_f32_mmvf_aux1_kernel<96><<<(unsigned)(no + 1), 96, 0, st>>>(x, w, y, w_aux, y_aux, ni, no, f); break;
                case 128: bf16_f32_mmvf_aux1_kernel<128><<<(unsigned)(no + 1), 128, 0, st>>>(x, w, y, w_aux, y_aux, ni, no, f); break;
                case 160: bf16_f32_mmvf_aux1_kernel<160><<<(unsigned)(no + 1), 160, 0, st>>>(x, w, y, w_aux, y_aux, ni, no, f); break;
                case 192: bf16_f32_mmvf_aux1_kernel<192><<<(unsigned)(no + 1), 192, 0, st>>>(x, w, y, w_aux, y_aux, ni, no, f); break;
                case 224: bf16_f32_mmvf_aux1_kernel<224><<<(unsigned)(no + 1), 224, 0, st>>>(x, w, y, w_aux, y_aux, ni, no, f); break;
                default:  bf16_f32_mmvf_aux1_kernel<256><<<(unsigned)(no + 1), 256, 0, st>>>(x, w, y, w_aux, y_aux, ni, no, f); break;
            }
        }
        const cudaError_t result = cudaGetLastError();
        if (result != cudaSuccess)
            throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf_aux1 launch: ") + cudaGetErrorString(result));
        return true;
    }
#endif
    // Preserve the one-CTA-per-row auxiliary kernel when mode 2 is requested.
    const bool rows = mmvf_rows_mode() == 1;
#ifdef STRATA_Q4_OPT
    const int aux_max_t =
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
        strata::core::r9700_q4_active() ? 16 : 8;
#else
        8;
#endif
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (strata::core::r9700_q4_router_wmma() &&
        n_in == 2048 && n_out == 256 && n_tok >= strata::core::r9700_q4_dense_wmma_min_t() && n_tok <= 64 && (ldx & 3) == 0 &&
        x != nullptr && w != nullptr && y != nullptr && w_aux != nullptr && y_aux != nullptr &&
        (reinterpret_cast<uintptr_t>(x) & 15u) == 0 && (reinterpret_cast<uintptr_t>(w) & 15u) == 0) {
        if (n_tok <= 16) {
            bf16_router_wmma_r97_kernel<<<17u, 256u, 0, (cudaStream_t) stream>>>(
                x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, n_tok);
        } else if (n_tok <= 32) {
            bf16_router_wmma_mt_r97_kernel<2><<<17u, 256u, 0, (cudaStream_t) stream>>>(
                x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, n_tok);
        } else {
            for (int t0 = 0; t0 < n_tok; t0 += 16) {
                const int nt = (n_tok - t0 > 16) ? 16 : (n_tok - t0);
                bf16_router_wmma_r97_kernel<<<17u, 256u, 0, (cudaStream_t) stream>>>(
                    x + (size_t) t0 * ldx, ldx, w, y + (size_t) t0 * ldy, ldy, w_aux, y_aux + (size_t) t0 * ldy_aux, ldy_aux, nt);
            }
        }
        const cudaError_t result = cudaGetLastError();
        if (result != cudaSuccess)
            throw std::runtime_error(std::string("bf16_router_wmma_r97 launch: ") + cudaGetErrorString(result));
        return true;
    }
#endif
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (strata::core::r9700_q4_bf16_rows() && n_tok >= 4 && n_tok <= 32 && n_out >= 64 && n_in > 0 && (n_in & 1) == 0 &&
        (ldx & 1) == 0 && x != nullptr && w != nullptr && y != nullptr && w_aux != nullptr && y_aux != nullptr &&
        (reinterpret_cast<uintptr_t>(x) & 7u) == 0 && mmvf_block_size(n_in) == 256) {
        const cudaStream_t st = (cudaStream_t) stream;
        for (int t0 = 0; t0 < n_tok; t0 += 16) {
            const int nt = (n_tok - t0 > 16) ? 16 : (n_tok - t0);
            const float* xs = x + (size_t) t0 * ldx;
            float* ys = y + (size_t) t0 * ldy;
            float* yas = y_aux + (size_t) t0 * ldy_aux;
            if (nt >= 4 && strata::core::r9700_q4_bf16_lds()) {
                if (n_out >= 256)
                    launch_bf16_grp_lds_r97<2, true>(xs, ldx, w, ys, ldy, (int) n_in, (int) n_out, nt, st, w_aux, yas, ldy_aux);
                else
                    launch_bf16_grp_lds_r97<1, true>(xs, ldx, w, ys, ldy, (int) n_in, (int) n_out, nt, st, w_aux, yas, ldy_aux);
            } else if (nt >= 4 && n_out >= 128) {
                launch_bf16_rows_r97<4, true>(xs, ldx, w, ys, ldy, (int) n_in, (int) n_out, nt, st, w_aux, yas, ldy_aux);
            } else if (nt >= 4) {
                launch_bf16_rows_r97<2, true>(xs, ldx, w, ys, ldy, (int) n_in, (int) n_out, nt, st, w_aux, yas, ldy_aux);
            } else {
                const int f = mmvf_fast();
                switch (nt) {
                    case 1: bf16_f32_mmvf_aux1_kernel<256><<<(unsigned)(n_out + 1), 256, 0, st>>>(xs, w, ys, w_aux, yas, (int) n_in, (int) n_out, f); break;
                    case 2: bf16_f32_mmvf_multi_aux_cta_kernel<256, 2><<<(unsigned)(n_out + 1), 256, 0, st>>>(xs, ldx, w, ys, ldy, w_aux, yas, ldy_aux, (int) n_in, (int) n_out, f); break;
                    default: bf16_f32_mmvf_multi_aux_cta_kernel<256, 3><<<(unsigned)(n_out + 1), 256, 0, st>>>(xs, ldx, w, ys, ldy, w_aux, yas, ldy_aux, (int) n_in, (int) n_out, f); break;
                }
            }
        }
        const cudaError_t result = cudaGetLastError();
        if (result != cudaSuccess)
            throw std::runtime_error(std::string("bf16_rows_r97_aux launch: ") + cudaGetErrorString(result));
        return true;
    }
#endif
    if (strata::core::q4_opt_enabled() && !rows && n_tok >= 2 && n_tok <= aux_max_t && n_out >= 64 && n_in > 0 && (n_in & 1) == 0 && (ldx & 1) == 0 &&
        x != nullptr && w != nullptr && y != nullptr && w_aux != nullptr && y_aux != nullptr &&
        (reinterpret_cast<uintptr_t>(x) & 7u) == 0 && mmvf_block_size(n_in) == 256) {
        // the multi kernel's layout with n_out + 1 CTAs: block n_out computes w_aux -> y_aux
        const cudaStream_t st = (cudaStream_t) stream;
        const int ni = (int) n_in, no = (int) n_out, f = mmvf_fast();
        const bool use_pdl = strata::nv8211_sm120_current();
        if (use_pdl) {
            switch (n_tok) {
                case 2: launch_pdl(bf16_f32_mmvf_multi_aux_cta_kernel<256, 2>, dim3((unsigned)(no + 1)), dim3(256), 0, st, x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 3: launch_pdl(bf16_f32_mmvf_multi_aux_cta_kernel<256, 3>, dim3((unsigned)(no + 1)), dim3(256), 0, st, x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 4: launch_pdl(bf16_f32_mmvf_multi_aux_cta_kernel<256, 4>, dim3((unsigned)(no + 1)), dim3(256), 0, st, x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 5: launch_pdl(bf16_f32_mmvf_multi_aux_cta_kernel<256, 5>, dim3((unsigned)(no + 1)), dim3(256), 0, st, x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 6: launch_pdl(bf16_f32_mmvf_multi_aux_cta_kernel<256, 6>, dim3((unsigned)(no + 1)), dim3(256), 0, st, x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 7: launch_pdl(bf16_f32_mmvf_multi_aux_cta_kernel<256, 7>, dim3((unsigned)(no + 1)), dim3(256), 0, st, x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 8: launch_pdl(bf16_f32_mmvf_multi_aux_cta_kernel<256, 8>, dim3((unsigned)(no + 1)), dim3(256), 0, st, x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
            }
        } else {
            switch (n_tok) {
                case 2: bf16_f32_mmvf_multi_aux_cta_kernel<256, 2><<<(unsigned)(no + 1), 256, 0, st>>>(x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 3: bf16_f32_mmvf_multi_aux_cta_kernel<256, 3><<<(unsigned)(no + 1), 256, 0, st>>>(x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 4: bf16_f32_mmvf_multi_aux_cta_kernel<256, 4><<<(unsigned)(no + 1), 256, 0, st>>>(x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 5: bf16_f32_mmvf_multi_aux_cta_kernel<256, 5><<<(unsigned)(no + 1), 256, 0, st>>>(x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 6: bf16_f32_mmvf_multi_aux_cta_kernel<256, 6><<<(unsigned)(no + 1), 256, 0, st>>>(x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 7: bf16_f32_mmvf_multi_aux_cta_kernel<256, 7><<<(unsigned)(no + 1), 256, 0, st>>>(x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 8: bf16_f32_mmvf_multi_aux_cta_kernel<256, 8><<<(unsigned)(no + 1), 256, 0, st>>>(x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
                case 9: bf16_f32_mmvf_multi_aux_cta_kernel<256, 9> <<<(unsigned)(no + 1), 256, 0, st>>>(x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 10: bf16_f32_mmvf_multi_aux_cta_kernel<256, 10><<<(unsigned)(no + 1), 256, 0, st>>>(x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 11: bf16_f32_mmvf_multi_aux_cta_kernel<256, 11><<<(unsigned)(no + 1), 256, 0, st>>>(x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 12: bf16_f32_mmvf_multi_aux_cta_kernel<256, 12><<<(unsigned)(no + 1), 256, 0, st>>>(x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 13: bf16_f32_mmvf_multi_aux_cta_kernel<256, 13><<<(unsigned)(no + 1), 256, 0, st>>>(x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 14: bf16_f32_mmvf_multi_aux_cta_kernel<256, 14><<<(unsigned)(no + 1), 256, 0, st>>>(x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 15: bf16_f32_mmvf_multi_aux_cta_kernel<256, 15><<<(unsigned)(no + 1), 256, 0, st>>>(x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 16: bf16_f32_mmvf_multi_aux_cta_kernel<256, 16><<<(unsigned)(no + 1), 256, 0, st>>>(x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
#endif
            }
        }
        const cudaError_t result = cudaGetLastError();
        if (result != cudaSuccess)
            throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf_multi_aux_cta launch: ") + cudaGetErrorString(result));
        return true;
    }
#endif
#if STRATA_VERIFY_MAX_T > 8
    {
        const bool wide_on = strata::core::wide_lfuse_16_enabled();
        const bool tc_on = wide_on && bf16_tc_enabled();
        if (strata::core::wide_lfuse_16_aux_eligible(
                wide_on, !rows, !tc_on,
                n_tok, STRATA_VERIFY_MAX_T, n_out, n_in, ldx, mmvf_block_size(n_in)) &&
            x != nullptr && w != nullptr && y != nullptr && w_aux != nullptr && y_aux != nullptr &&
            (reinterpret_cast<uintptr_t>(x) & 7u) == 0 &&
            (reinterpret_cast<uintptr_t>(w) & 3u) == 0 &&
            (reinterpret_cast<uintptr_t>(w_aux) & 3u) == 0) {
            const cudaStream_t st = (cudaStream_t) stream;
            const int ni = (int) n_in, no = (int) n_out, f = mmvf_fast();
            const dim3 grid((unsigned) (no + 1), (unsigned) strata::core::wide_lfuse_16_token_tiles(n_tok));
            if (strata::nv8211_sm120_current()) {
                launch_pdl(bf16_f32_mmvf_multi_aux_wide_cta_kernel<256, 8>, grid, dim3(256), 0, st,
                           x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, n_tok, f);
            } else {
                bf16_f32_mmvf_multi_aux_wide_cta_kernel<256, 8><<<grid, 256, 0, st>>>(
                    x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, n_tok, f);
            }
            const cudaError_t result = cudaGetLastError();
            if (result != cudaSuccess)
                throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf_multi_aux_wide launch: ") + cudaGetErrorString(result));
            return true;
        }
        if (strata::core::wide_lfuse_16_tc_defer_eligible(
                wide_on, !rows, tc_on,
                n_tok, STRATA_VERIFY_MAX_T, n_out, n_in, ldx, ldy_aux) &&
            x != nullptr && w != nullptr && y != nullptr && w_aux != nullptr && y_aux != nullptr &&
            (reinterpret_cast<uintptr_t>(x) & 7u) == 0 &&
            (reinterpret_cast<uintptr_t>(w) & 3u) == 0 &&
            (reinterpret_cast<uintptr_t>(w_aux) & 3u) == 0) {
            // Default SM80+ STRATA_BF16_TC=1: keep exact stock TC router + stock scalar aux gate on L2-hot x,
            // returning true so shared_expert_multi skips launch_sigmoid_scale_rows and combine kind 3 folds it (0-ULP).
            bf16_gemv_fp32_mmvf_multi(x, ldx, w, y, ldy, n_in, n_out, n_tok, stream);
            bf16_gemv_fp32_mmvf_multi(x, ldx, w_aux, y_aux, ldy_aux, n_in, 1, n_tok, stream);
            return true;
        }
    }
#endif
    // exactly the conditions under which both calls would take the rows / multi kernels at the same block size
    if (!rows || n_out < 64 || n_tok < 2 || n_tok > 8 || n_in <= 0 || (n_in & 1) != 0 || (ldx & 1) != 0 || x == nullptr ||
        w == nullptr || y == nullptr || w_aux == nullptr || y_aux == nullptr || (reinterpret_cast<uintptr_t>(x) & 7u) != 0)
        return false;
    const cudaStream_t st = (cudaStream_t) stream;
    const int ni = (int) n_in, no = (int) n_out;
    switch (mmvf_block_size(n_in)) {
        case 32: launch_rows<32>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
        case 64: launch_rows<64>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
        case 96: launch_rows<96>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
        case 128: launch_rows<128>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
        case 160: launch_rows<160>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
        case 192: launch_rows<192>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
        case 224: launch_rows<224>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
        default: launch_rows<256>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
    }
    const cudaError_t result = cudaGetLastError();
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf_multi_aux launch: ") + cudaGetErrorString(result));
    return true;
}


#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define STRATA_BF16_TC_SM80 1
#else
#define STRATA_BF16_TC_SM80 0
#endif

__device__ __forceinline__ uint16_t f32_to_bf16_rn_tc(float v) {
#if STRATA_BF16_TC_SM80
    uint16_t out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(v));
    return out;
#else
    (void) v;
    return 0;
#endif
}

// SM80+ BF16 Tensor Core GEMM: Y[T, n_out] (stride ldy) = X_f32[T, n_in] (stride ldx) * W_bf16[n_out, n_in]^T
// 4 warps (128 threads), 16 output rows x (NTILES*8) tokens per CTA, K-split across 4 warps (K_CHUNK = 64).
template <int NTILES>
__global__ void __launch_bounds__(128) bf16_gemm_tc_kernel(
    const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w,
    float* __restrict__ y, int64_t ldy, int n_in, int n_out, int T) {
#if STRATA_BF16_TC_SM80
    constexpr int MAX_T = NTILES * 8;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;   // 0..3 -> k_sub = warp * 16 within 64-elem chunk
    const int lane = tid & 31;
    const int g = lane >> 2;     // 0..7
    const int tig = lane & 3;    // 0..3

    const int r_base = (int) blockIdx.x * 16;
    const int r0 = r_base + g;
    const int r1 = r_base + 8 + g;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    __shared__ alignas(16) uint16_t s_x[MAX_T][64];
    __shared__ float s_red[4][16][MAX_T];

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const uint16_t* wr0 = w + (size_t) (v0 ? r0 : 0) * (size_t) n_in;
    const uint16_t* wr1 = w + (size_t) (v1 ? r1 : 0) * (size_t) n_in;

    for (int k0 = 0; k0 < n_in; k0 += 64) {
        // Cooperatively load X[0..T-1][k0..k0+63] -> BF16 in s_x
        const int total_pairs = MAX_T * 32;
        for (int idx = tid; idx < total_pairs; idx += 128) {
            const int t_loc = idx >> 5;
            const int k_pair = (idx & 31) * 2;
            if (t_loc < T && k0 + k_pair < n_in) {
                const float2 xv = *reinterpret_cast<const float2*>(x + (size_t) t_loc * (size_t) ldx + k0 + k_pair);
                s_x[t_loc][k_pair] = f32_to_bf16_rn_tc(xv.x);
                s_x[t_loc][k_pair + 1] = f32_to_bf16_rn_tc(xv.y);
            } else {
                s_x[t_loc][k_pair] = 0;
                s_x[t_loc][k_pair + 1] = 0;
            }
        }
        __syncthreads();

        const int ks = k0 + warp * 16;
        if (ks < n_in) {
            // Load A fragment (16x16 BF16 weights): a0=(r0, ks+2*tig), a1=(r1, ks+2*tig), a2=(r0, ks+8+2*tig), a3=(r1, ks+8+2*tig)
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            if (v0) {
                a0 = *reinterpret_cast<const uint32_t*>(wr0 + ks + tig * 2);
                a2 = *reinterpret_cast<const uint32_t*>(wr0 + ks + 8 + tig * 2);
            }
            if (v1) {
                a1 = *reinterpret_cast<const uint32_t*>(wr1 + ks + tig * 2);
                a3 = *reinterpret_cast<const uint32_t*>(wr1 + ks + 8 + tig * 2);
            }
            const int xoff = warp * 16 + tig * 2;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tn = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_x[tn][xoff]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_x[tn][xoff + 8]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        __syncthreads();
    }

    // Store each warp's partial into s_red[warp][row][tok]
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig;
        s_red[warp][g][t0] = acc[nt][0];
        s_red[warp][g][t0 + 1] = acc[nt][1];
        s_red[warp][8 + g][t0] = acc[nt][2];
        s_red[warp][8 + g][t0 + 1] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < 16 * MAX_T; idx += 128) {
        const int r_loc = idx / MAX_T;
        const int t_loc = idx - r_loc * MAX_T;
        const int r_glob = r_base + r_loc;
        if (r_glob < n_out && t_loc < T) {
            const float sum = s_red[0][r_loc][t_loc] + s_red[1][r_loc][t_loc] +
                              s_red[2][r_loc][t_loc] + s_red[3][r_loc][t_loc];
            y[(size_t) t_loc * (size_t) ldy + (size_t) r_glob] = sum;
        }
    }
#else
    (void) x; (void) ldx; (void) w; (void) y; (void) ldy; (void) n_in; (void) n_out; (void) T;
#endif
}

__global__ void bf16_zero_rows_kernel(float* __restrict__ y, int64_t ldy, int n_out, int n_tok) {
    const int idx = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= n_tok * n_out) return;
    const int t = idx / n_out;
    const int c = idx - t * n_out;
    y[(size_t) t * (size_t) ldy + (size_t) c] = 0.0f;
}

template <int NTILES, int KS>
__global__ void __launch_bounds__(128) bf16_gemm_tc_ksplit_kernel(
    const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w,
    float* __restrict__ y, int64_t ldy, int n_in, int n_out, int T) {
#if STRATA_BF16_TC_SM80
    constexpr int MAX_T = NTILES * 8;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int r_base = (int) blockIdx.x * 16;
    const int ks = (int) blockIdx.y;
    const int t_base = (int) blockIdx.z * 32;
    const int t_rem = min(32, T - t_base);
    if (t_rem <= 0) return;

    const int chunks = n_in / 64;
    const int c_per = (chunks + KS - 1) / KS;
    const int k_start = ks * c_per * 64;
    const int k_end = min(n_in, (ks + 1) * c_per * 64);
    if (k_start >= k_end) return;

    const int r0 = r_base + g;
    const int r1 = r_base + 8 + g;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    __shared__ alignas(16) uint16_t s_x[MAX_T][64];
    __shared__ float s_red[4][16][MAX_T];

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const uint16_t* wr0 = w + (size_t) (v0 ? r0 : 0) * (size_t) n_in;
    const uint16_t* wr1 = w + (size_t) (v1 ? r1 : 0) * (size_t) n_in;

    for (int k0 = k_start; k0 < k_end; k0 += 64) {
        const int total_pairs = MAX_T * 32;
        for (int idx = tid; idx < total_pairs; idx += 128) {
            const int t_loc = idx >> 5;
            const int k_pair = (idx & 31) * 2;
            if (t_loc < t_rem && k0 + k_pair < n_in) {
                const float2 xv = *reinterpret_cast<const float2*>(x + (size_t) (t_base + t_loc) * (size_t) ldx + k0 + k_pair);
                s_x[t_loc][k_pair] = f32_to_bf16_rn_tc(xv.x);
                s_x[t_loc][k_pair + 1] = f32_to_bf16_rn_tc(xv.y);
            } else {
                s_x[t_loc][k_pair] = 0;
                s_x[t_loc][k_pair + 1] = 0;
            }
        }
        __syncthreads();

        const int ks_off = k0 + warp * 16;
        if (ks_off < k_end) {
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            if (v0) {
                a0 = *reinterpret_cast<const uint32_t*>(wr0 + ks_off + tig * 2);
                a2 = *reinterpret_cast<const uint32_t*>(wr0 + ks_off + 8 + tig * 2);
            }
            if (v1) {
                a1 = *reinterpret_cast<const uint32_t*>(wr1 + ks_off + tig * 2);
                a3 = *reinterpret_cast<const uint32_t*>(wr1 + ks_off + 8 + tig * 2);
            }
            const int xoff = warp * 16 + tig * 2;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tn = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_x[tn][xoff]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_x[tn][xoff + 8]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig;
        s_red[warp][g][t0] = acc[nt][0];
        s_red[warp][g][t0 + 1] = acc[nt][1];
        s_red[warp][8 + g][t0] = acc[nt][2];
        s_red[warp][8 + g][t0 + 1] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < 16 * MAX_T; idx += 128) {
        const int r_loc = idx / MAX_T;
        const int t_loc = idx - r_loc * MAX_T;
        const int r_glob = r_base + r_loc;
        if (r_glob < n_out && t_loc < t_rem) {
            const float sum = s_red[0][r_loc][t_loc] + s_red[1][r_loc][t_loc] +
                              s_red[2][r_loc][t_loc] + s_red[3][r_loc][t_loc];
            atomicAdd(&y[(size_t) (t_base + t_loc) * (size_t) ldy + (size_t) r_glob], sum);
        }
    }
#else
    (void) x; (void) ldx; (void) w; (void) y; (void) ldy; (void) n_in; (void) n_out; (void) T;
#endif
}

#if !defined(__HIPCC__) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000) && (STRATA_VERIFY_MAX_T >= 16)
// Blackwell sm_120 (sm_90+) K8-A DSM-Cluster Split-K BF16 Tensor Core GEMM (n_tok = 9..64, n_out <= 512):
// Splits n_in/64 K-chunks evenly across KS in {4, 8} cluster ranks (grid = (n_tiles * KS, ceil(T/32), 1),
// clusterDim = (KS, 1, 1)). Reduces 16*MAX_T partial outputs across peers in fixed deterministic order
// via mapa.shared::cluster + ld.shared::cluster with double cluster barrier (0 B static BSS, 0 reduce launch,
// 0 CUDA-Graph multi-stream collision, 12 KiB SMEM via s_x/s_part union).
template <int NTILES, int KS>
__global__ void __launch_bounds__(128) bf16_gemm_tc_dsm_ks_kernel(
    const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w,
    float* __restrict__ y, int64_t ldy, int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    static_assert(KS == 4 || KS == 8, "KS must be 4 or 8");
    constexpr int MAX_T = NTILES * 8;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int tile = (int) blockIdx.x / KS;
    const int ks_rank = (int) blockIdx.x - tile * KS;
    const int r_base = tile * 16;
    const int t_base = (int) blockIdx.y * 32;
    const int t_rem = min(32, T - t_base);
    if (t_rem <= 0) return;   // cluster-uniform: all KS ranks share blockIdx.y

    const int chunks = n_in >> 6;   // n_in / 64; caller enforces (chunks % KS) == 0 && chunks >= KS
    const int chunks_per_rank = chunks / KS;
    const int k_start = ks_rank * chunks_per_rank * 64;
    const int k_end = k_start + chunks_per_rank * 64;

    const int r0 = r_base + g;
    const int r1 = r_base + 8 + g;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    __shared__ union {
        alignas(16) uint16_t s_x[MAX_T][64];
        alignas(16) float s_part[16 * MAX_T];
    } u;
    __shared__ float s_red[4][16][MAX_T];

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const uint16_t* wr0 = w + (size_t) (v0 ? r0 : 0) * (size_t) n_in;
    const uint16_t* wr1 = w + (size_t) (v1 ? r1 : 0) * (size_t) n_in;
    const float* x_tile = x + (size_t) t_base * (size_t) ldx;

    for (int k0 = k_start; k0 < k_end; k0 += 64) {
        const int total_pairs = MAX_T * 32;
        for (int idx = tid; idx < total_pairs; idx += 128) {
            const int t_loc = idx >> 5;
            const int k_pair = (idx & 31) * 2;
            if (t_loc < t_rem) {
                const float2 xv = *reinterpret_cast<const float2*>(x_tile + (size_t) t_loc * (size_t) ldx + k0 + k_pair);
                u.s_x[t_loc][k_pair] = f32_to_bf16_rn_tc(xv.x);
                u.s_x[t_loc][k_pair + 1] = f32_to_bf16_rn_tc(xv.y);
            } else {
                u.s_x[t_loc][k_pair] = 0;
                u.s_x[t_loc][k_pair + 1] = 0;
            }
        }
        __syncthreads();

        const int ks = k0 + warp * 16;
        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        if (v0) {
            a0 = *reinterpret_cast<const uint32_t*>(wr0 + ks + tig * 2);
            a2 = *reinterpret_cast<const uint32_t*>(wr0 + ks + 8 + tig * 2);
        }
        if (v1) {
            a1 = *reinterpret_cast<const uint32_t*>(wr1 + ks + tig * 2);
            a3 = *reinterpret_cast<const uint32_t*>(wr1 + ks + 8 + tig * 2);
        }
        const int xoff = warp * 16 + tig * 2;
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int tn = nt * 8 + g;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&u.s_x[tn][xoff]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&u.s_x[tn][xoff + 8]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig;
        s_red[warp][g][t0] = acc[nt][0];
        s_red[warp][g][t0 + 1] = acc[nt][1];
        s_red[warp][8 + g][t0] = acc[nt][2];
        s_red[warp][8 + g][t0 + 1] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < 16 * MAX_T; idx += 128) {
        const int t_loc = idx >> 4;
        const int r_loc = idx & 15;
        u.s_part[idx] = (s_red[0][r_loc][t_loc] + s_red[1][r_loc][t_loc]) +
                        (s_red[2][r_loc][t_loc] + s_red[3][r_loc][t_loc]);
    }
    __syncthreads();

    asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");

    if (ks_rank == 0) {
        for (int idx = tid; idx < 16 * MAX_T; idx += 128) {
            const int t_loc = idx >> 4;
            const int r_loc = idx & 15;
            const int r_glob = r_base + r_loc;
            if (r_glob < n_out && t_loc < t_rem) {
                float p[KS];
                p[0] = u.s_part[idx];
                const uint32_t local_smem = (uint32_t) __cvta_generic_to_shared(&u.s_part[idx]);
#pragma unroll
                for (int peer = 1; peer < KS; ++peer) {
                    uint32_t rem_smem;
                    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(rem_smem) : "r"(local_smem), "r"(peer));
                    asm volatile("ld.shared::cluster.f32 %0, [%1];\n" : "=f"(p[peer]) : "r"(rem_smem));
                }
                float total;
                if constexpr (KS == 8) {
                    total = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
                } else {
                    total = (p[0] + p[1]) + (p[2] + p[3]);
                }
                y[(size_t) (t_base + t_loc) * (size_t) ldy + (size_t) r_glob] = total;
            }
        }
    }

    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
#else
    (void) x; (void) ldx; (void) w; (void) y; (void) ldy; (void) n_in; (void) n_out; (void) T;
    __trap();
#endif
}

static int bf16_tc_dsm_ks_mode() {
    if (const char* v = std::getenv("STRATA_BF16_TC_KS"); v != nullptr && v[0] != '\0') {
        const int n = std::atoi(v);
        if (n <= 0) return 0;
        if (n == 4) return 4;
        return 8;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return 0; }
    static std::atomic<int> is_5090[64];
    int s = is_5090[dev].load(std::memory_order_acquire);
    if (s == 0) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                        strata::sm120_default(maj, mnr) && !strata::qwen_defaults_026() && strata::nv8211_device(dev);   // desktop sm_120, a #8211 part: opt-in (strata/core/nv8211.hpp); Spark sm_121 excluded
        if (!ok) (void) cudaGetLastError();
        s = ok ? 1 : -1;
        is_5090[dev].store(s, std::memory_order_release);
    }
    return s > 0 ? 8 : 0;
}

template <int NTILES, int KS>
static bool bf16_tc_dsm_ks_launch(const float* x, int64_t ldx, const uint16_t* w,
                                  float* y, int64_t ldy, int n_in, int n_out, int n_tok, cudaStream_t st) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    static std::atomic<int> cap[64];
    int v = cap[dev].load(std::memory_order_acquire);
    if (v == 0) {
        cudaFuncAttributes fa{};
        cudaLaunchConfig_t probe{};
        cudaLaunchAttribute pattr{};
        pattr.id = cudaLaunchAttributeClusterDimension;
        pattr.val.clusterDim = {(unsigned) KS, 1u, 1u};
        probe.gridDim = dim3((unsigned) KS, 1u, 1u);
        probe.blockDim = dim3(128u, 1u, 1u);
        probe.dynamicSmemBytes = 0;
        probe.attrs = &pattr;
        probe.numAttrs = 1;
        int ma = 0, max_c = 0;
        const bool ok = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        strata::cc_major_of(ma) >= 9 &&
                        cudaFuncGetAttributes(&fa, bf16_gemm_tc_dsm_ks_kernel<NTILES, KS>) == cudaSuccess &&
                        fa.binaryVersion >= 90 && fa.ptxVersion >= 90 &&
                        cudaOccupancyMaxActiveClusters(&max_c, bf16_gemm_tc_dsm_ks_kernel<NTILES, KS>, &probe) == cudaSuccess &&
                        max_c >= 1;
        if (!ok) (void) cudaGetLastError();
        v = ok ? 1 : -1;
        cap[dev].store(v, std::memory_order_release);
    }
    if (v <= 0) return false;

    const unsigned g_tc = (unsigned) ((n_out + 15) / 16);
    const unsigned gz = (unsigned) ((n_tok + 31) / 32);
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(g_tc * (unsigned) KS, gz, 1u);
    cfg.blockDim = dim3(128u, 1u, 1u);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = st;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim = {(unsigned) KS, 1u, 1u};
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    const cudaError_t err = cudaLaunchKernelEx(&cfg, bf16_gemm_tc_dsm_ks_kernel<NTILES, KS>,
                                               x, ldx, w, y, ldy, n_in, n_out, n_tok);
    if (err != cudaSuccess) { (void) cudaGetLastError(); return false; }
    return true;
}

template <int KS>
static bool bf16_tc_dsm_ks_run(const float* x, int64_t ldx, const uint16_t* w,
                               float* y, int64_t ldy, int n_in, int n_out, int n_tok, cudaStream_t st) {
    if ((n_in % (64 * KS)) != 0) return false;
    if (n_tok <= 16) return bf16_tc_dsm_ks_launch<2, KS>(x, ldx, w, y, ldy, n_in, n_out, n_tok, st);
    if (n_tok <= 24) return bf16_tc_dsm_ks_launch<3, KS>(x, ldx, w, y, ldy, n_in, n_out, n_tok, st);
    return bf16_tc_dsm_ks_launch<4, KS>(x, ldx, w, y, ldy, n_in, n_out, n_tok, st);
}

static bool bf16_tc_dsm_ks_dispatch(int ks_req, const float* x, int64_t ldx, const uint16_t* w,
                                    float* y, int64_t ldy, int n_in, int n_out, int n_tok, cudaStream_t st) {
    if (ks_req <= 0 || n_out > 512 || n_in < 1024) return false;
    if (ks_req == 8 && bf16_tc_dsm_ks_run<8>(x, ldx, w, y, ldy, n_in, n_out, n_tok, st)) return true;
    return bf16_tc_dsm_ks_run<4>(x, ldx, w, y, ldy, n_in, n_out, n_tok, st);
}
#endif

static bool bf16_kqp_exact() {
#if defined(__HIPCC__)
    return false;
#else
    return strata::core::kqp_parallel_exact()
#if STRATA_NATIVE_BF16_HAS_KQP_CUDA
           || strata::core::kqp_cuda_active()
#endif
        ;
#endif
}

static bool bf16_tc_enabled() {
#if defined(__HIPCC__)
    return false;
#else
    static const int env = [] {
        const char* v = std::getenv("STRATA_BF16_TC");
        return (v != nullptr && v[0] != '\0') ? std::atoi(v) : -1;
    }();
    if (env == 0) return false;
    if (env < 0 && bf16_kqp_exact()) return false;
    static std::atomic<int> ok[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    int st = ok[dev].load(std::memory_order_relaxed);
    if (st == 0) {
        int ma = 0;
        cudaFuncAttributes fa{};
        const bool good = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          strata::cc_major_of(ma) >= 8 &&
                          cudaFuncGetAttributes(&fa, bf16_gemm_tc_kernel<2>) == cudaSuccess &&
                          fa.binaryVersion >= 80;
        if (!good) (void) cudaGetLastError();
        st = good ? 1 : -1;
        ok[dev].store(st, std::memory_order_relaxed);
    }
    return st > 0;
#endif
}

bool bf16_gemv_pair_r97(const float* x, int64_t ldx,
                        const uint16_t* w1, float* y1, int64_t ldy1, int64_t n_out1,
                        const uint16_t* w2, float* y2, int64_t ldy2, int64_t n_out2,
                        int64_t n_in, int n_tok, void* stream) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (!strata::core::r9700_q4_bf16_wmma()) return false;
    static const bool on = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_BF16_PAIR", true);
    if (!on) return false;
    if (n_tok < strata::core::r9700_q4_dense_wmma_min_t() || n_tok > 32) return false;
    if (n_in < 256 || (n_in % 256) != 0 || n_out1 < 16 || (n_out1 % 16) != 0 || n_out2 < 16 || (n_out2 % 16) != 0)
        return false;
    if ((ldx & 3) != 0 || (reinterpret_cast<uintptr_t>(x) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(w1) & 15u) != 0 || (reinterpret_cast<uintptr_t>(w2) & 15u) != 0)
        return false;
    const unsigned grid = (unsigned) ((n_out1 + n_out2) / 16);
    if (n_tok <= 16)
        bf16_gemm_wmma_mt_r97_kernel<1><<<grid, 256u, 0, (cudaStream_t) stream>>>(
            x, ldx, w1, y1, ldy1, (int) n_out1, w2, y2, ldy2, (int) n_in, n_tok);
    else
        bf16_gemm_wmma_mt_r97_kernel<2><<<grid, 256u, 0, (cudaStream_t) stream>>>(
            x, ldx, w1, y1, ldy1, (int) n_out1, w2, y2, ldy2, (int) n_in, n_tok);
    return cudaGetLastError() == cudaSuccess;
#else
    (void) x; (void) ldx; (void) w1; (void) y1; (void) ldy1; (void) n_out1;
    (void) w2; (void) y2; (void) ldy2; (void) n_out2; (void) n_in; (void) n_tok; (void) stream;
    return false;
#endif
}

void bf16_gemv_fp32_mmvf_multi(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                               int64_t n_in, int64_t n_out, int n_tok, void* stream) {
    if (n_tok == 1 && ldy >= n_out) { bf16_gemv_fp32_mmvf(x, w, y, n_in, n_out, stream); return; }
    if (n_tok < 1 || n_tok > STRATA_VERIFY_MAX_T || n_in <= 0 || (n_in & 1) != 0 || n_out <= 0 || (ldx & 1) != 0 ||
        x == nullptr || w == nullptr || y == nullptr || (reinterpret_cast<uintptr_t>(x) & 7u) != 0)
        throw std::invalid_argument("bf16_gemv_fp32_mmvf_multi: 1..8 rows (16 in a wide build), even n_in/ldx, aligned pointers");
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (strata::core::r9700_q4_bf16_wmma() &&
        n_tok >= strata::core::r9700_q4_dense_wmma_min_t() && n_tok <= 64 &&
        n_in >= 256 && (n_in % 256) == 0 && n_out >= 16 && (n_out % 16) == 0 && (ldx & 3) == 0 &&
        (reinterpret_cast<uintptr_t>(x) & 15u) == 0 && (reinterpret_cast<uintptr_t>(w) & 15u) == 0) {
        if (n_tok <= 16) {
            bf16_gemm_wmma_r97_kernel<<<(unsigned) (n_out / 16), 256u, 0, (cudaStream_t) stream>>>(
                x, ldx, w, y, ldy, (int) n_in, n_tok);
        } else if (n_tok <= 32) {
            bf16_gemm_wmma_mt_r97_kernel<2><<<(unsigned) (n_out / 16), 256u, 0, (cudaStream_t) stream>>>(
                x, ldx, w, y, ldy, (int) n_out, nullptr, nullptr, 0, (int) n_in, n_tok);
        } else {
            for (int t0 = 0; t0 < n_tok; t0 += 16) {
                const int nt = (n_tok - t0 > 16) ? 16 : (n_tok - t0);
                bf16_gemm_wmma_r97_kernel<<<(unsigned) (n_out / 16), 256u, 0, (cudaStream_t) stream>>>(
                    x + (size_t) t0 * ldx, ldx, w, y + (size_t) t0 * ldy, ldy, (int) n_in, nt);
            }
        }
        const cudaError_t result = cudaGetLastError();
        if (result != cudaSuccess)
            throw std::runtime_error(std::string("bf16_gemm_wmma_r97 launch: ") + cudaGetErrorString(result));
        return;
    }
    if (strata::core::r9700_q4_bf16_rows() && n_tok >= 4 && n_tok <= 16 && n_out >= 16 && mmvf_block_size(n_in) == 256) {
        const cudaStream_t st = (cudaStream_t) stream;
        if (strata::core::r9700_q4_bf16_lds() && n_out >= 128 && n_out <= 256) {
            if (n_out >= 256)
                launch_bf16_grp_lds_r97<2, false>(x, ldx, w, y, ldy, (int) n_in, (int) n_out, n_tok, st);
            else
                launch_bf16_grp_lds_r97<1, false>(x, ldx, w, y, ldy, (int) n_in, (int) n_out, n_tok, st);
        } else if (n_out >= 128) {
            launch_bf16_rows_r97<4, false>(x, ldx, w, y, ldy, (int) n_in, (int) n_out, n_tok, st);
        } else {
            launch_bf16_rows_r97<2, false>(x, ldx, w, y, ldy, (int) n_in, (int) n_out, n_tok, st);
        }
        const cudaError_t result = cudaGetLastError();
        if (result != cudaSuccess)
            throw std::runtime_error(std::string("bf16_rows_r97 launch: ") + cudaGetErrorString(result));
        return;
    }
#endif
#if STRATA_VERIFY_MAX_T > 16
    if (n_tok > 16 && n_in >= 256 && n_out >= 64) {
        static const bool router_wide = [] {
            const char* v = std::getenv("STRATA_ROUTER_WIDE");
            return v != nullptr && v[0] == '1' && v[1] == '\0';
        }();
        if (router_wide || bf16_kqp_exact()) {
            const cudaStream_t st = (cudaStream_t) stream;
            const dim3 grid((unsigned) n_out, (unsigned) ((n_tok + 15) / 16));
#define STRATA_ROUTER_WIDE_CASE(N) case N: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 16, false, true>, grid, dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, mmvf_fast()); break
            switch (mmvf_block_size(n_in)) {
                STRATA_ROUTER_WIDE_CASE(32); STRATA_ROUTER_WIDE_CASE(64); STRATA_ROUTER_WIDE_CASE(96);
                STRATA_ROUTER_WIDE_CASE(128); STRATA_ROUTER_WIDE_CASE(160); STRATA_ROUTER_WIDE_CASE(192);
                STRATA_ROUTER_WIDE_CASE(224); STRATA_ROUTER_WIDE_CASE(256);
            }
#undef STRATA_ROUTER_WIDE_CASE
            const cudaError_t result = cudaGetLastError();
            if (result != cudaSuccess)
                throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf_multi launch: ") + cudaGetErrorString(result));
            return;
        }
    }
#endif
    if (n_tok >= 9 && n_tok <= STRATA_VERIFY_MAX_T && n_in >= 64 && (n_in % 64) == 0 && (n_out % 16) == 0 && n_out >= 64 &&
        (reinterpret_cast<uintptr_t>(w) & 3u) == 0 && bf16_tc_enabled()) {
        const cudaStream_t st_tc = (cudaStream_t) stream;
        const unsigned g_tc = (unsigned) ((n_out + 15) / 16);
        bool dsm_ran = false;
#if !defined(__HIPCC__) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000) && (STRATA_VERIFY_MAX_T >= 16)
        const int dsm_ks = bf16_tc_dsm_ks_mode();
        if (dsm_ks > 0 && n_out <= 512 && n_in >= 1024) {
            if (n_tok <= 64) {
                dsm_ran = bf16_tc_dsm_ks_dispatch(dsm_ks, x, ldx, w, y, ldy, (int) n_in, (int) n_out, n_tok, st_tc);
            } else {
                bool ok_all = true;
                for (int t0 = 0; t0 < n_tok && ok_all; t0 += 64) {
                    const int nt = (n_tok - t0) < 64 ? (n_tok - t0) : 64;
                    ok_all = bf16_tc_dsm_ks_dispatch(dsm_ks, x + (size_t) t0 * (size_t) ldx, ldx, w,
                                                     y + (size_t) t0 * (size_t) ldy, ldy, (int) n_in, (int) n_out, nt, st_tc);
                }
                dsm_ran = ok_all;
            }
        }
#endif
        const bool tc_ks_legacy = !dsm_ran && [] {
            const char* v = std::getenv("STRATA_BF16_TC_KS");
            return v != nullptr && v[0] != '\0' && v[0] != '0';
        }();
        if (dsm_ran) {
            // handled by deterministic DSM-cluster split-K above
        } else if (tc_ks_legacy && n_out <= 512 && n_in >= 1024) {
            constexpr int KS = 4;
            const unsigned z_blocks = (unsigned) ((n_tok * (int) n_out + 255) / 256);
            bf16_zero_rows_kernel<<<z_blocks, 256, 0, st_tc>>>(y, ldy, (int) n_out, n_tok);
            const unsigned gz = (unsigned) ((n_tok + 31) / 32);
            const dim3 gk(g_tc, (unsigned) KS, gz);
            if (n_tok <= 16) bf16_gemm_tc_ksplit_kernel<2, KS><<<gk, 128, 0, st_tc>>>(x, ldx, w, y, ldy, (int) n_in, (int) n_out, n_tok);
            else if (n_tok <= 24) bf16_gemm_tc_ksplit_kernel<3, KS><<<gk, 128, 0, st_tc>>>(x, ldx, w, y, ldy, (int) n_in, (int) n_out, n_tok);
            else bf16_gemm_tc_ksplit_kernel<4, KS><<<gk, 128, 0, st_tc>>>(x, ldx, w, y, ldy, (int) n_in, (int) n_out, n_tok);
        } else {
            for (int t0 = 0; t0 < n_tok; t0 += 32) {
                const int nt = (n_tok - t0) < 32 ? (n_tok - t0) : 32;
                const float* xp = x + (size_t) t0 * (size_t) ldx;
                float* yp = y + (size_t) t0 * (size_t) ldy;
                if (nt <= 16) bf16_gemm_tc_kernel<2><<<g_tc, 128, 0, st_tc>>>(xp, ldx, w, yp, ldy, (int) n_in, (int) n_out, nt);
                else if (nt <= 24) bf16_gemm_tc_kernel<3><<<g_tc, 128, 0, st_tc>>>(xp, ldx, w, yp, ldy, (int) n_in, (int) n_out, nt);
                else bf16_gemm_tc_kernel<4><<<g_tc, 128, 0, st_tc>>>(xp, ldx, w, yp, ldy, (int) n_in, (int) n_out, nt);
            }
        }
        const cudaError_t e_tc = cudaGetLastError();
        if (e_tc != cudaSuccess)
            throw std::runtime_error(std::string("bf16_gemm_tc launch: ") + cudaGetErrorString(e_tc));
        return;
    }
    if (n_tok > 16 && n_tok <= STRATA_VERIFY_MAX_T) {
        for (int t0 = 0; t0 < n_tok; t0 += 16) {
            const int nt = (n_tok - t0) < 16 ? (n_tok - t0) : 16;
            bf16_gemv_fp32_mmvf_multi(x + (size_t) t0 * ldx, ldx, w, y + (size_t) t0 * ldy, ldy, n_in, n_out, nt, stream);
        }
        return;
    }
    const cudaStream_t st = (cudaStream_t) stream;
    const int mode = mmvf_rows_mode();
    const bool pair = mode == 2 && n_in == 2048 && n_out >= 128 && (n_out & 1) == 0 &&
                      n_tok >= 2 && n_tok <= 8 && ldx >= n_in && ldy >= n_out &&
                      (reinterpret_cast<uintptr_t>(w) & 3u) == 0;
    if (pair || (mode == 1 && n_out >= 64 && n_tok <= 8)) {
        const int ni = (int) n_in, no = (int) n_out;
#if defined(STRATA_Q4_LITE) && !defined(__HIPCC__)
        if (pair) {
#define STRATA_MMVF_PAIR(T) case T: bf16_mmvf_2048_pair_kernel<T><<<no / 2, 256, 0, st>>>(x, ldx, w, y, ldy); break
            switch (n_tok) {
                STRATA_MMVF_PAIR(2); STRATA_MMVF_PAIR(3); STRATA_MMVF_PAIR(4); STRATA_MMVF_PAIR(5);
                STRATA_MMVF_PAIR(6); STRATA_MMVF_PAIR(7); STRATA_MMVF_PAIR(8);
            }
#undef STRATA_MMVF_PAIR
        } else
#endif
        switch (mmvf_block_size(n_in)) {
            case 32: launch_rows<32>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
            case 64: launch_rows<64>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
            case 96: launch_rows<96>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
            case 128: launch_rows<128>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
            case 160: launch_rows<160>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
            case 192: launch_rows<192>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
            case 224: launch_rows<224>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
            default: launch_rows<256>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
        }
        const cudaError_t result = cudaGetLastError();
        if (result != cudaSuccess)
            throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf_multi launch: ") + cudaGetErrorString(result));
        return;
    }
    // 9..16 rows (wide builds only): one exact instantiation per row count, each row's dot independent of the others.  7 and 8
    // rows stay with the default case below, the instantiation they always had.
#if STRATA_VERIFY_MAX_T > 8
#define STRATA_MMVF_W(N, T) case T: launch_pdl(bf16_f32_mmvf_multi_kernel<N, T, true>, dim3((unsigned) n_out), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, mmvf_fast()); break;
#if STRATA_VERIFY_MAX_T > 12
#define STRATA_MMVF_W13(N) STRATA_MMVF_W(N, 13) STRATA_MMVF_W(N, 14) STRATA_MMVF_W(N, 15) STRATA_MMVF_W(N, 16)
#else
#define STRATA_MMVF_W13(N)
#endif
#define STRATA_MMVF_WIDE(N) \
        STRATA_MMVF_W(N, 9) STRATA_MMVF_W(N, 10) STRATA_MMVF_W(N, 11) STRATA_MMVF_W(N, 12) \
        STRATA_MMVF_W13(N)
#else
#define STRATA_MMVF_WIDE(N)
#endif
#define STRATA_MMVF_M(N) case N: \
    switch (n_tok) { \
        STRATA_MMVF_WIDE(N) \
        case 1: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 1, true>, dim3((unsigned) n_out), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, mmvf_fast()); break; \
        case 2: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 2, true>, dim3((unsigned) n_out), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, mmvf_fast()); break; \
        case 3: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 3, true>, dim3((unsigned) n_out), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, mmvf_fast()); break; \
        case 4: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 4, true>, dim3((unsigned) n_out), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, mmvf_fast()); break; \
        case 5: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 5, true>, dim3((unsigned) n_out), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, mmvf_fast()); break; \
        case 6: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 6, true>, dim3((unsigned) n_out), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, mmvf_fast()); break; \
        default: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 8, false>, dim3((unsigned) n_out), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, mmvf_fast()); break; \
    } break
    switch (mmvf_block_size(n_in)) {
        STRATA_MMVF_M(32); STRATA_MMVF_M(64); STRATA_MMVF_M(96); STRATA_MMVF_M(128);
        STRATA_MMVF_M(160); STRATA_MMVF_M(192); STRATA_MMVF_M(224); STRATA_MMVF_M(256);
    }
#undef STRATA_MMVF_M
#undef STRATA_MMVF_WIDE
#ifdef STRATA_MMVF_W
#undef STRATA_MMVF_W
#endif
    const cudaError_t result = cudaGetLastError();
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf_multi launch: ") + cudaGetErrorString(result));
}

void bf16_gemv_fp32_mmvf(const float* x, const uint16_t* w, float* y,
                         int64_t n_in, int64_t n_out, void* stream) {
    if (n_in <= 0 || (n_in & 1) != 0 || n_in > std::numeric_limits<int>::max() ||
        n_out <= 0 || n_out > std::numeric_limits<int>::max())
        throw std::invalid_argument("bf16_gemv_fp32_mmvf: require positive even n_in and positive n_out <= INT_MAX");
    if (x == nullptr || w == nullptr || y == nullptr ||
        (reinterpret_cast<uintptr_t>(x) & 7u) != 0 ||
        (reinterpret_cast<uintptr_t>(w) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(y) & 3u) != 0)
        throw std::invalid_argument("bf16_gemv_fp32_mmvf: null or misaligned pointer");
    const cudaStream_t st = (cudaStream_t) stream;
#define STRATA_MMVF_CASE(N) case N: \
    bf16_f32_mmvf_kernel<N><<<grid_pad(unsigned(n_out), N), N, 0, st>>>( \
        x, w, y, (int) n_in, mmvf_fast(), (int) n_out); break
#if defined(STRATA_Q4_LITE) && !defined(__HIPCC__)
    // The Qwen4 indexer's key and query projections share this single-token geometry.
    if (n_in == 2048 && (n_out == 128 || n_out == 512) && mmvf_rows_mode() == 2) {
        bf16_mmvf_2048_pair_kernel<1><<<unsigned(n_out / 2), 256, 0, st>>>(x, n_in, w, y, n_out);
    } else
#endif
    switch (mmvf_block_size(n_in)) {
        STRATA_MMVF_CASE(32);
        STRATA_MMVF_CASE(64);
        STRATA_MMVF_CASE(96);
        STRATA_MMVF_CASE(128);
        STRATA_MMVF_CASE(160);
        STRATA_MMVF_CASE(192);
        STRATA_MMVF_CASE(224);
        STRATA_MMVF_CASE(256);
    }
#undef STRATA_MMVF_CASE
    const cudaError_t result = cudaGetLastError();
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf launch: ") + cudaGetErrorString(result));
}



void bf16_gemv_fp32_mmvf_cols(const float* x, const uint16_t* w, float* y, int64_t n_in, int64_t n_out, int ncols,
                              void* stream) {
    // columns contiguous: the existing multi-row kernel (weight read once, each output bitwise its one-row call),
    // up to 8 rows per launch
    const int step = (STRATA_VERIFY_MAX_T >= 16 && strata::core::r9700_q4_bf16_cols16()) ? 16 : 8;
    for (int c0 = 0; c0 < ncols; c0 += step) {
        const int nc = ncols - c0 < step ? ncols - c0 : step;
        if (nc == 1) bf16_gemv_fp32_mmvf(x + (size_t) c0 * n_in, w, y + (size_t) c0 * n_out, n_in, n_out, stream);
        else bf16_gemv_fp32_mmvf_multi(x + (size_t) c0 * n_in, n_in, w, y + (size_t) c0 * n_out, n_out, n_in, n_out, nc,
                                       stream);
    }
}

}  // namespace strata::kernels
