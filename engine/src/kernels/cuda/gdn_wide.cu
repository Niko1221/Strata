// src/kernels/cuda/gdn_wide.cu - see include/strata/kernels/gdn_wide.hpp.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Three kernels for the linear attention layer of a one-conversation window, bit for bit the engine's token by token results.
//
// 1. q8w_kernel, Q8_0 matrix times up to 32 rows of x.  The engine's kernels for 9..32 rows give 8 or 16 matrix rows a block of their own, and each
//    block fetches all of x again: with 32 rows of x that is twice as much as its weights, and 768 blocks of a whole unit each run in five waves.  Here
//    about as many blocks as the card has units stay for the whole matrix (or for two or three matrices with the same x).  x is staged once per block
//    (n_in <= 2048); the weights stream through a ring in shared memory, two to seven phases ahead, the first ones before the wait for x.
//    The arithmetic: a row's result is made of 128 partial sums, one per 8 weights position in a stretch of 1024 (block b8 + 8 w, quarter q4), each
//    fma(d_w d_x, dot8, sum) along the row; then the four w in order, then the xor butterfly over 4 b8 + q4.  INT8 tensor cores give the dot8: K = 16
//    holds two quarters, the upper eight rows of the tile are the same matrix rows again with the other quarter, so nothing is loaded twice.  The
//    integer accumulator starts at the bit pattern of 1.5 2^23, so the result is a float after one subtraction, without a conversion.
//    A warp keeps the sums of one or two b8 over 8 rows x 8 or 16 tokens; the warps of a tile exchange them once per pass, each one finishing a
//    quarter of the results.
//    The first blocks of a launch can compute the layer's gates alpha / beta instead (their input is x too).
// 2. gdn_state_kernel, convolution + L2 norm, recurrence, output norm + q8_1 in one launch: 128 blocks, each 32 state columns of one head.  All tokens'
//    q / k / v and gates are in shared memory before the first step, so a step never waits for memory; the sum for token t + 1 runs along with the
//    update for token t (the same operations in the same order, one pass over the rows instead of two).  The output norm needs all four blocks of a
//    head: the last one to arrive does it.
// 3. gdn_norm_kernel, the output norm as a launch of its own, for when the gate product may come late.
//
// Arithmetic that must not depend on the file's compiler flags is written with explicit rounding.  The two places where the engine's own source leaves the
// contraction to the compiler (the first addition of the 4-tap convolution and the first step of the L2 norm's butterfly) are an argument here;
// gdn_wide_prepare finds the matching form by comparing with the engine's kernels on the card, and switches off whatever does not match.
#include "strata/kernels/gdn_wide.hpp"

#include "strata/core/dispatch_stats.hpp"
#include "strata/core/sm120_fill_stats.hpp"
#include "strata/kernels/gdn_pairing.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/verify_kernels.hpp"
#define STRATA_Q81_FASTMATH_DIV 1   // as verify_kernels.cu: the q8_1 image divides as the separate quantizer does
#include "strata/kernels/q8_1_finite.hpp"
#include "s26_tsum.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::kernels {

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && \
    !defined(SYCL_LANGUAGE_VERSION)

namespace {

constexpr int kS = 128, kHK = 16, kHV = 32, kN = 2048, kC = 8192, kVD = kS * kHV, kQK = kS * kHK;   // the layer this file is made for
constexpr int kMaxT = 32;

struct GatesArgs { const float* x; const uint16_t* wa; const uint16_t* wb; const float* dt; const float* ssm_a; float* gate; float* beta; };

struct Q8wArgs {
    const uint8_t *w0, *w1, *w2;
    float *y0, *y1, *y2;
    int n0, n1, n2;       // rows
    int e0, e1, tiles;    // tiles of matrix 0; of 0 and 1; of all
    const uint8_t* x;     // q8_1 rows, 36 bytes per 32 values
    GatesArgs g;
    int T, nb, ng, early; // rows of x; product blocks; gate blocks in front of them; trigger right after the wait
};

struct GdnQ81 { half2 ds; int8_t qs[32]; };
static_assert(sizeof(GdnQ81) == 36);

struct StateArgs {
    float* state; float* hist; const float* qkv; const float* conv_w; float* h;
    const float* gate; const float* beta; const float* z; const float* gamma; float* y; GdnQ81* xq;
    float eps;
    int T, cform, early, node;
};

// Arrival counters of gdn_state_kernel: per captured launch one per head (4 blocks) and one per q/k head (8 blocks, one-token windows).  They only count
// up; a launch adds 4 (8) to each, so they never need a reset.  A launch node never overlaps with itself, and every node has its own.
constexpr int kNodes = 4096;
__device__ int g_arrive[kNodes][kHV + kHK];

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#define STRATA_GW_BODY 1
#else
#define STRATA_GW_BODY 0
#endif

// ---- explicit arithmetic: native_mmvq.cu's (fast-math) operations, whatever this file is compiled with
constexpr int kMagic = 0x4B400000;   // 12582912.0f
__device__ __forceinline__ float fma_z(float a, float b, float c) { float r; asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c)); return r; }
__device__ __forceinline__ float add_z(float a, float b) { float r; asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float mul_z(float a, float b) { float r; asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float half_at(const uint8_t* p) { return __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(p))); }
__device__ __forceinline__ uint32_t word_at(const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); }

#if STRATA_GW_BODY
__device__ __forceinline__ void cp16(void* sm, const void* gm) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((uint32_t) __cvta_generic_to_shared(sm)), "l"(gm) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait_group() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
__device__ __forceinline__ void cp_wait_all() { asm volatile("cp.async.wait_all;" ::: "memory"); }
// d = kMagic + a b over K = 16: rows 0-7 of the tile are a0, rows 8-15 are a1
__device__ __forceinline__ void mma16(uint32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t b) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %7, %7, %7};"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a0), "r"(a1), "r"(b), "r"(kMagic));
}
#endif
// the thread's index, read anew: what is computed from it need not stay in registers across the main loop
__device__ __forceinline__ int tid_again() { int t; asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t)); return t; }
__device__ __forceinline__ int block_again() { int b; asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(b)); return b; }
__device__ __forceinline__ void after_wait(int early) {
    if (early) { __threadfence(); pdl_trigger(); }
}
__device__ __forceinline__ void at_end(int early) {
    if (!early) { __threadfence(); pdl_trigger(); }
}

// ============================================================ the gates alpha / beta ============================================================
// Block i: the 32 rows of alpha (i even) or beta (i odd) for the tokens 4 (i / 2) .. + 3; 512 threads, two rows a warp, 32 KB of shared memory.
// The sums are gdn_ab_body's: lane l takes elements 8 (l + 32 j) .. + 7 for j = 0..7 in order, then the xor butterfly.
// PART (inside q8d_kernel, blocks of 256 to 512 threads): the first 256 threads compute the 32 rows in two passes.
constexpr int kGatesSmem = 4 * 512 * 16;
template <bool PART = false>
__device__ __forceinline__ void gates_block(const GatesArgs& a, int i, float4* sx, int T, int early) {
#if STRATA_GW_BODY
    constexpr int GW = PART ? 8 : 16;   // warps that compute
    const int TH = PART ? (int) blockDim.x : 512;
    const int tid = threadIdx.x, lane = tid & 31, t0 = 4 * (i >> 1);
    const bool beta = (i & 1) != 0, mine = !PART || tid < GW * 32;
#pragma unroll 1
    for (int warp = tid >> 5, pass = 0; pass < 16 / GW; ++pass, warp += GW) {
    const uint4* const w4 = reinterpret_cast<const uint4*>((beta ? a.wb : a.wa) + (size_t) (warp * 2) * kN) + lane;   // a row: 256 uint4
    uint4 W[4][2];
    if (mine) {
#pragma unroll
        for (int j = 0; j < 4; ++j) { W[j][0] = __ldg(w4 + j * 32); W[j][1] = __ldg(w4 + 256 + j * 32); }
    }
    if (pass == 0) {
        pdl_wait();
        after_wait(early);
        for (int k = tid; k < 512; k += TH)
#pragma unroll
            for (int t = 0; t < 4; ++t)
                if (t0 + t < T) sx[t * 512 + (k & 1) * 256 + (k >> 1)] = *reinterpret_cast<const float4*>(a.x + (size_t) (t0 + t) * kN + k * 4);
        __syncthreads();
    }
    if (!mine) break;
    float acc[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint4 u0 = W[j & 3][0], u1 = W[j & 3][1];
        if (j < 4) { W[j][0] = __ldg(w4 + (j + 4) * 32); W[j][1] = __ldg(w4 + 256 + (j + 4) * 32); }
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const float4 xa = sx[t * 512 + j * 32 + lane], xb = sx[t * 512 + 256 + j * 32 + lane];
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const uint4 u = e ? u1 : u0;
                float s = acc[e * 4 + t];
                s = fmaf(__uint_as_float(u.x << 16), xa.x, s); s = fmaf(__uint_as_float(u.x & 0xffff0000u), xa.y, s);
                s = fmaf(__uint_as_float(u.y << 16), xa.z, s); s = fmaf(__uint_as_float(u.y & 0xffff0000u), xa.w, s);
                s = fmaf(__uint_as_float(u.z << 16), xb.x, s); s = fmaf(__uint_as_float(u.z & 0xffff0000u), xb.y, s);
                s = fmaf(__uint_as_float(u.w << 16), xb.z, s); s = fmaf(__uint_as_float(u.w & 0xffff0000u), xb.w, s);
                acc[e * 4 + t] = s;
            }
        }
    }
    const float v = s26ts::tsum<8>(acc, lane);
    const int k = s26ts::tsum_token<8>(lane), t = t0 + (k & 3), r = warp * 2 + (k >> 2);
    if (lane == s26ts::tsum_lane<8>(k) && t < T) {
        if (beta) {
            a.beta[t * kHV + r] = __fdiv_rn(1.0f, 1.0f + __expf(-v));
        } else {
            const float u = v + a.dt[r];
            const float sp = u > 20.0f ? u : log1pf(__expf(u));
            a.gate[t * kHV + r] = sp * a.ssm_a[r];
        }
    }
    }
    if (!PART) at_end(early);   // (else the block goes on)
#endif
}
__global__ void __launch_bounds__(512, 2) gdn_gates_kernel(const GatesArgs a, int T, int early) {
    extern __shared__ float4 gates_sm[];
    gates_block(a, (int) blockIdx.x, gates_sm, T, early);
}

// ================================================================ Q8_0 products ================================================================
// KC chunks of 256 weights a row; a warp: 8 rows x NT x 8 tokens x BW blocks (b8) of every chunk; TW token groups; RT row tiles a pass;
// SP chunks (same w, following each other in the sum) a phase; NS phases in the ring; XR scratch cells (one float4 of every lane) of its own, 0: the
// slot that was just read serves.
template <int KC_, int NT_, int TW_, int RT_, int BW_, int SP_, int NS_, int XR_>
struct Q8wCut {
    static constexpr int KC = KC_, NT = NT_, TW = TW_, RT = RT_, BW = BW_, SP = SP_, NS = NS_, XR = XR_;
    static constexpr int R = RT * 8, GW = 8 / BW, NW = RT * TW * GW, TH = NW * 32, TT = NT * TW * 8, TV = NT * 2;
    static constexpr int nW = KC < 4 ? KC : 4, nS = KC < 4 ? 1 : KC / 4, SUB = nS / SP, PH = nW * SUB;   // phases a pass
    static constexpr bool XP = KC <= 8;                                                                  // all of x stays in shared memory
    static constexpr int XS = XP ? KC * 288 + 16 : 304;                                                  // bytes from token to token: 8 tokens hit 8 bank groups
    static constexpr int WSLOT = SP * R * 272, SLOT = WSLOT + (XP ? 0 : SP * TT * 304), XB = XP ? TT * XS : 0;
    static constexpr int CELL = NW * 512, SMEM = XB + NS * SLOT + XR * CELL;
    static constexpr bool TWO = (XR > 0 ? XR : SLOT / CELL) >= 2;                                        // two cells: half as many rounds
    static constexpr int CW = (SP * R * 17 + TH - 1) / TH, CX = XP ? 1 : (SP * TT * 18 + TH - 1) / TH;   // cp.async a thread and phase
    static_assert(SUB >= 1 && SMEM <= 100352 && NS >= 2 && BW * NT == 2 && (XR > 0 || SLOT >= CELL));   // (16 sums a lane)
};

// MORE: as many registers as the compiler likes (about 110 instead of 64; STRATA_DENSE_WIDE_REGS=1, cards of 100 and more units)
template <class C, bool MORE>
__global__ void __launch_bounds__(C::TH, (MORE || C::TH >= 1024 ? 1 : 1024 / C::TH)) q8w_kernel(const Q8wArgs a) {
#if STRATA_GW_BODY
    extern __shared__ uint4 q8w_sm[];
    constexpr int KC = C::KC, NT = C::NT, BW = C::BW, SP = C::SP, NS = C::NS, R = C::R, GW = C::GW, TH = C::TH, TV = C::TV, SUB = C::SUB, PH = C::PH, XS = C::XS;
    constexpr bool XP = C::XP;
    const int early = a.early & 1, T = a.T;
    if constexpr (KC == 8 && TH == 512) {
        if ((int) blockIdx.x < a.ng) {
            gates_block(a.g, (int) blockIdx.x, reinterpret_cast<float4*>(q8w_sm), T, early);
            return;
        }
    }
    const int b = (int) blockIdx.x - a.ng;
    uint8_t* const sm = reinterpret_cast<uint8_t*>(q8w_sm);
    // A warp's part: quad = (row tile, token group); its place in the quad turns with the quad, so every issue unit gets every kind of place.
    struct Me {
        int lane, warp, g, tig, quad, rt, tb, place, k, bit;
        __device__ __forceinline__ explicit Me(int tid)
            : lane(tid & 31), warp(tid >> 5), g(lane >> 2), tig(lane & 3), quad(warp / GW), rt(quad % C::RT), tb(quad / C::RT * (NT * 8)), place((warp + quad) & (GW - 1)),
              k(BW == 2 ? place : place >> 1), bit(BW == 2 ? 0 : place & 1) {}
        __device__ __forceinline__ int warp_at(int p) const { return quad * GW + ((p - quad) & (GW - 1)); }
    };

    // ---- the ring
    const int F = b < a.tiles ? (a.tiles - b + a.nb - 1) / a.nb * PH : 0;   // phases of this block
    auto issue_w = [&](int f) {
        const int tile = b + f / PH * a.nb, ph = f % PH, c0 = ph / SUB + 4 * SP * (ph % SUB);
        const bool m1 = tile >= a.e0, m2 = tile >= a.e1;
        const uint8_t* const src = (m2 ? a.w2 : m1 ? a.w1 : a.w0) + (size_t) (tile - (m2 ? a.e1 : m1 ? a.e0 : 0)) * (R * KC * 272) + c0 * 272;
        const int dst = C::XB + f % NS * C::SLOT, me = tid_again();
#pragma unroll
        for (int q = 0; q < C::CW; ++q) {
            const int i = me + q * TH, c = i / (R * 17), j = i % (R * 17);
            if (i < SP * R * 17) cp16(sm + dst + i * 16, src + (j / 17) * (KC * 272) + c * 1088 + (j % 17) * 16);
        }
    };
    auto issue_x = [&](int f) {
        if constexpr (!XP) {
            const int ph = f % PH, c0 = ph / SUB + 4 * SP * (ph % SUB);
            const uint8_t* const src = a.x + c0 * 288;
            const int dst = C::XB + f % NS * C::SLOT + C::WSLOT, me = tid_again();
#pragma unroll
            for (int q = 0; q < C::CX; ++q) {
                const int i = me + q * TH, c = i / (C::TT * 18), j = i % (C::TT * 18), t = j / 18, u = j % 18;
                if (i < SP * C::TT * 18 && t < T) cp16(sm + dst + c * (C::TT * 304) + t * 304 + u * 16, src + t * (KC * 288) + c * 1152 + u * 16);
            }
        }
    };
    // weights do not change: the first phases are asked for before the wait
#pragma unroll
    for (int f = 0; f < NS; ++f) {
        if (f < F) issue_w(f);
        cp_commit();
    }
    pdl_wait();
    after_wait(early);
    if constexpr (XP) {
        for (int i = tid_again(); i < T * (KC * 18); i += TH)
            *reinterpret_cast<uint4*>(sm + i / (KC * 18) * XS + i % (KC * 18) * 16) = reinterpret_cast<const uint4*>(a.x)[i];
    } else {
#pragma unroll
        for (int f = 0; f < NS; ++f) {
            if (f < F) issue_x(f);
            cp_commit();
        }
    }

    // a lane's four places in a chunk: its row's block (the scale), its word of it, its token's word of x, its two tokens' scales
    const Me m(tid_again());
    const int b80 = (((m.k & 1) << 1) | (m.k >> 1)) + 4 * m.bit;   // the warp's (first) b8; the second is b80 + 4
    const bool odd = (b80 & 1) != 0, low = m.tig < 2;              // an odd block's weights start on a multiple of 4
    const int o_d = (m.rt * 8 + m.g) * 272 + b80 * 34, o_w = o_d + 4 * m.tig + (odd ? 2 : 0);
    const int o_x = b80 * 36 + (m.tb + m.g) * XS + 4 + 4 * m.tig, o_e = b80 * 36 + (m.tb + 2 * m.tig) * XS;
    float c[BW][4][TV], P[BW][4][TV];   // the sums over w so far; the partial sum along the row (carried from phase to phase only when SUB > 1)
#pragma unroll 1
    for (int f1 = 0; f1 < F; f1 += SUB) {   // one w of a pass
#pragma unroll
      for (int sub = 0; sub < SUB; ++sub) {
        const int f = f1 + sub;
        if (f == 0) {
            cp_wait_group<NS - 1>();
            __syncthreads();
        } else {
            cp_wait_group<NS - 2>();
            __syncthreads();   // phase f is here, and everybody has left phase f - 1
            if (f + NS - 1 < F) { issue_w(f + NS - 1); issue_x(f + NS - 1); }
            cp_commit();
        }
        const int w = f1 % PH / SUB, s0 = sub * SP;
        const int slot = C::XB + f % NS * C::SLOT, xs = XP ? (w + 4 * s0) * 288 : slot + C::WSLOT;
        constexpr int XC = XP ? 1152 : C::TT * 304;   // from chunk to chunk of the phase
#pragma unroll
        for (int bi = 0; bi < BW; ++bi) {
            const uint8_t* const pd = sm + slot + o_d + bi * 136;
            const uint8_t* const pe = sm + xs + o_e + bi * 144;
            float dd[SP][TV];
#pragma unroll
            for (int s = 0; s < SP; ++s) {
                const float dw = half_at(pd + s * (R * 272));
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    dd[s][2 * n] = mul_z(dw, half_at(pe + s * XC + n * (8 * XS)));
                    dd[s][2 * n + 1] = mul_z(dw, half_at(pe + s * XC + n * (8 * XS) + XS));
                }
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint8_t* const pw = sm + slot + o_w + bi * 136 + 16 * h;
                const uint8_t* const px = sm + xs + o_x + bi * 144 + 16 * h;
                uint32_t aw[SP];
#pragma unroll
                for (int s = 0; s < SP; ++s) {   // bytes 2 + 16 h + 4 tig .. + 3 of the block, by aligned words
                    uint32_t lo = word_at(pw + s * (R * 272));
                    if (!odd) lo = __funnelshift_r(lo, word_at(pw + s * (R * 272) + 4), 16);
                    aw[s] = lo;
                }
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    float q[4];
                    if (sub > 0) {
                        q[0] = P[bi][2 * h][2 * n]; q[1] = P[bi][2 * h][2 * n + 1]; q[2] = P[bi][2 * h + 1][2 * n]; q[3] = P[bi][2 * h + 1][2 * n + 1];
                    }
#pragma unroll
                    for (int s = 0; s < SP; ++s) {
                        uint32_t d[4];
                        mma16(d, low ? aw[s] : 0u, low ? 0u : aw[s], word_at(px + s * XC + n * (8 * XS)));
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float dot = add_z(__uint_as_float(d[i]), -12582912.0f);
                            const float before = s + sub > 0 ? q[i] : 0.0f;
                            q[i] = fma_z(dd[s][2 * n + (i & 1)], dot, before);
                        }
                    }
                    if (sub == SUB - 1) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            float& z = c[bi][2 * h + (i >> 1)][2 * n + (i & 1)];
                            z = w == 0 ? q[i] : add_z(z, q[i]);
                        }
                    } else {
                        P[bi][2 * h][2 * n] = q[0]; P[bi][2 * h][2 * n + 1] = q[1]; P[bi][2 * h + 1][2 * n] = q[2]; P[bi][2 * h + 1][2 * n + 1] = q[3];
                    }
                }
            }
        }
      }
        const int f = f1 + SUB - 1, slot = C::XB + f % NS * C::SLOT;
        if (f % PH != PH - 1) continue;

        // ---- the end of a pass: ((b0 + b4) + (b2 + b6)) + ((b1 + b5) + (b3 + b7)) for every quarter, then (q0 + q2) + (q1 + q3).
        // The slot that was just read is free until the next phase begins.
        const Me e(tid_again());
        const int lane = e.lane, warp = e.warp, place = e.place, k = e.k, bit = e.bit;
        float4* const buf = reinterpret_cast<float4*>(sm + (C::XR > 0 ? C::XB + NS * C::SLOT : slot));
        auto cell = [&](int x, int wp) -> float4& { return buf[(x * C::NW + wp) * 32 + lane]; };
        if (C::nW < 4) {
#pragma unroll
            for (int i = 0; i < BW * 4 * TV; ++i) { float& z = c[i / (4 * TV)][i / TV % 4][i % TV]; z = add_z(z, 0.0f); }
        }
        if (C::XR == 0) __syncthreads();   // everybody has read the slot
        float4 v[2];                       // the two results this lane still shares with the three other places, by quarter
        auto col = [&](int bi, int j) { return make_float4(c[bi][0][j], c[bi][1][j], c[bi][2][j], c[bi][3][j]); };
        auto plus = [](const float4& x, const float4& y) { return make_float4(add_z(x.x, y.x), add_z(x.y, y.y), add_z(x.z, y.z), add_z(x.w, y.w)); };
        if constexpr (BW == 2) {
            v[0] = plus(col(0, 0), col(1, 0));
            v[1] = plus(col(0, 1), col(1, 1));
        } else {   // b8 and b8 + 4 are neighbours: each goes on with half of the tokens
            const int other = e.warp_at(place ^ 1);
#pragma unroll
            for (int j = 0; j < 2; j += C::TWO ? 2 : 1) {
#pragma unroll
                for (int x = 0; x < (C::TWO ? 2 : 1); ++x) {
                    const float4 lo = col(0, j + x), hi = col(0, 2 + j + x);
                    cell(x, warp) = bit ? lo : hi;
                    v[j + x] = bit ? hi : lo;
                }
                __syncthreads();
#pragma unroll
                for (int x = 0; x < (C::TWO ? 2 : 1); ++x) v[j + x] = plus(v[j + x], cell(x, other));
                __syncthreads();
            }
        }
        // place k = 0, 1 finishes result k: own + the neighbour's, plus the sum of the two others
        auto v_at = [&](int idx) -> float4 { return idx ? v[1] : v[0]; };
        const float4 first = v_at(k < 2 ? (k ^ 1) : (k & 1)), second = v_at((k ^ 1) & 1);   // to k ^ 1 from places 0, 1; to k ^ 2 and to k ^ 3 from 2, 3
        cell(0, warp) = first;
        if (C::TWO && k >= 2) cell(1, warp) = second;
        __syncthreads();
        float4 s1{}, s2{};
        if (k < 2) {
            s1 = plus(v_at(k), cell(0, e.warp_at(BW == 2 ? k ^ 1 : 2 * (k ^ 1) + bit)));
            s2 = cell(0, e.warp_at(BW == 2 ? k ^ 2 : 2 * (k ^ 2) + bit));
        }
        if (!C::TWO) {
            __syncthreads();
            if (k >= 2) cell(0, warp) = second;
            __syncthreads();
        }
        if (k < 2) {
            const float4 r = plus(s1, plus(s2, cell(C::TWO ? 1 : 0, e.warp_at(BW == 2 ? k ^ 3 : 2 * (k ^ 3) + bit))));
            const int j = BW == 2 ? k : 2 * bit + k, t = e.tb + 8 * (j >> 1) + 2 * e.tig + (j & 1);
            const int tile = b + f / PH * a.nb;
            const bool m1 = tile >= a.e0, m2 = tile >= a.e1;
            const int row = (tile - (m2 ? a.e1 : m1 ? a.e0 : 0)) * R + e.rt * 8 + e.g;
            if (t < T) (m2 ? a.y2 : m1 ? a.y1 : a.y0)[(size_t) t * (m2 ? a.n2 : m1 ? a.n1 : a.n0) + row] = add_z(add_z(r.x, r.z), add_z(r.y, r.w));
        }
    }
    at_end(early);
#endif
}

//                    KC NT TW RT BW SP NS XR
using In8 = Q8wCut<    8, 1, 1, 4, 2, 2, 3, 2>;   // 2048 ->: 32 rows a pass, 87 KB
using In16 = Q8wCut<   8, 2, 1, 2, 1, 2, 4, 2>;   //          16 rows, 88 KB
using In32 = Q8wCut<   8, 2, 2, 1, 1, 2, 4, 1>;   //           8 rows, 100 KB
using Out8 = Q8wCut<  16, 1, 1, 2, 2, 2, 4, 2>;   // 4096 ->: 16 rows, x streams along, 62 KB
using Out16 = Q8wCut< 16, 2, 1, 2, 1, 1, 8, 2>;   //          90 KB
using Out32 = Q8wCut< 16, 2, 2, 2, 1, 1, 5, 1>;   //          87 KB
using Sh8 = Q8wCut<    2, 1, 1, 2, 2, 1, 4, 2>;   // 512 ->:  16 rows, 30 KB
using Sh16 = Q8wCut<   2, 2, 1, 2, 1, 1, 4, 2>;   //          43 KB
using Sh32 = Q8wCut<   2, 2, 2, 1, 1, 1, 4, 2>;   //           8 rows, 44 KB

// ================================================== Q8_0 products without tensor cores, for big cards ==================================================
// STRATA_DENSE_WIDE_FORM=1.  In traces of an RTX 5090 q8w_kernel takes about 20 clocks a unit for every tensor core instruction: with 8, 16 or 32 warps,
// with weights from memory or from the L2 cache, at 2048 and at 4096 wide.  So the number of these instructions sets the time, and it cannot go down: the sums
// have to stay sums of 8 products, which leaves half of every instruction unused.  dp4a has no such loss: 4 products a lane, all of them needed.
//
// Here a warp works alone: it loads RW whole matrix rows into registers and multiplies them with every row of x; a result is finished within the warp, by
// shuffles.  No barrier behind the staging of x.  The rows come from a counter: a block that starts late, because something else sat on its unit or
// because it computed the gates first, simply takes fewer.  128 registers, so only for cards on which a block has a unit to itself.
//// The arithmetic: lane = 8 w + j holds the blocks lane + 32 s (s = 0..NS-1), whose quarter m is the partial sum 4 lane + m = 32 w + l with l = 4 j + m.  First the
// four w are added in order: a lane computes its quarters in the order m = w ^ d, so that three xor shuffles bring all four w of quarter m = (lane >> 3) to
// it.  Then the butterfly over l: bits 4, 3, 2 are j (offsets 4, 2, 1), bits 1, 0 are m (offsets 16, 8).
constexpr int kQueues = 16384;
__device__ int g_queue[kQueues][2];   // rows handed out, per launch node and token group; the last warp to ask sets it back to 0

struct RawBlock { uint4 v[3]; };
struct WeightBlock { uint4 lo, hi; float d; };   // quarters w, w ^ 1 | w ^ 2, w ^ 3
__device__ __forceinline__ uint4 pick16(const uint4 a, const uint4 b, const uint32_t mis) {   // bytes mis .. mis + 15 of a, b; mis even, 0..14 (q8x_exact.cu)
    const bool by8 = (mis & 8u) != 0, by4 = (mis & 4u) != 0;
    const uint32_t t0 = by8 ? a.z : a.x, t1 = by8 ? a.w : a.y, t2 = by8 ? b.x : a.z, t3 = by8 ? b.y : a.w, t4 = by8 ? b.z : b.x, t5 = by8 ? b.w : b.y;
    const uint32_t s0 = by4 ? t1 : t0, s1 = by4 ? t2 : t1, s2 = by4 ? t3 : t2, s3 = by4 ? t4 : t3, s4 = by4 ? t5 : t4;
    const uint32_t sh = (mis & 2u) << 3;
    return make_uint4(__funnelshift_r(s0, s1, sh), __funnelshift_r(s1, s2, sh), __funnelshift_r(s2, s3, sh), __funnelshift_r(s3, s4, sh));
}
// the quarters 0..3 (two words each, lo | hi) in the order w, w ^ 1, w ^ 2, w ^ 3
__device__ __forceinline__ void turn(uint4& lo, uint4& hi, int w) {
    const bool a = (w & 2) != 0, b = (w & 1) != 0;
    const uint4 x = a ? hi : lo, y = a ? lo : hi;
    lo = make_uint4(b ? x.z : x.x, b ? x.w : x.y, b ? x.x : x.z, b ? x.y : x.w);
    hi = make_uint4(b ? y.z : y.x, b ? y.w : y.y, b ? y.x : y.z, b ? y.y : y.w);
}
__device__ __forceinline__ WeightBlock unpack(const RawBlock& r, int lane) {
    const uint32_t mis = 2u * ((uint32_t) lane & 7u), at = mis + 2u;   // the lane's block starts 2 (lane % 8) bytes behind a multiple of 16
    const uint4 v0 = r.v[0], v1 = r.v[1], v2 = r.v[2];
    WeightBlock k;
    const uint32_t c = (mis & 8u) ? ((mis & 4u) ? v0.w : v0.z) : ((mis & 4u) ? v0.y : v0.x);
    k.d = __half2float(__ushort_as_half((unsigned short) ((mis & 2u) ? c >> 16 : c & 0xffffu)));
    const bool whole = at == 16u;
    const uint4 l = pick16(v0, v1, at & 15u), h = pick16(v1, v2, at & 15u);
    k.lo = whole ? v1 : l;
    k.hi = whole ? v2 : h;
    turn(k.lo, k.hi, lane >> 3);
    return k;
}
__device__ __forceinline__ float dot8(uint32_t w0, uint32_t w1, uint32_t x0, uint32_t x1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return add_z(__int_as_float(__dp4a((int) w1, (int) x1, __dp4a((int) w0, (int) x0, kMagic))), -12582912.0f);
#else
    (void) w0; (void) w1; (void) x0; (void) x1;
    return 0.0f;
#endif
}

// RW matrix rows of 1024 NS weights a warp at once (a task), TB rows of x reduced together (RW TB = 8); a block has 8 to 16 warps, of which `active` work
template <int NS, int RW, int TB>
__global__ void __launch_bounds__(512, 1) q8d_kernel(const Q8wArgs a, int group_rows, int groups, int active, int node) {   // groups: 1 or 2 groups of group_rows rows of x; a block has one of them
#if STRATA_GW_BODY
    static_assert(RW * TB == 8 && RW >= 2 && kN % 1024 == 0);
    extern __shared__ uint4 q8d_sm[];
    // [row of x][s]: 32 lanes x (quarters lo, quarters hi), then 32 scales
    constexpr int RB = NS * 1088, XB = 1152;   // bytes a matrix row; bytes of x a (row, s)
    const int TH = blockDim.x;
    uint8_t* const sm = reinterpret_cast<uint8_t*>(q8d_sm);
    const int early = a.early & 1;
    // What follows from the thread's and the block's index is computed where it is needed, from an index the compiler does not know: kept across the main
    // loop these values cost more registers than there are.
    auto take = [&](int n) {   // the numbers of the next n tasks
        const int group = block_again() & (groups - 1);
        const int total = a.tiles + ((int) gridDim.x - group + groups - 1) / groups * active;   // every task once, and one empty answer for every working warp
        int* const queue = &g_queue[node][group];
        const int v = atomicAdd(queue, n);
        if (v + n == total) atomicExch(queue, 0);
        return v;
    };
    auto first_task = [&]() {   // one question a block: thousands of warps asking at the same time would wait for each other
        int* const place = reinterpret_cast<int*>(sm + group_rows * (NS * XB));
        if (threadIdx.x == 0) *place = take(active);
        __syncthreads();
        const int warp = threadIdx.x >> 5;
        return warp < active ? *place + warp : a.tiles;
    };
    RawBlock raw[RW][NS];
    auto fetch = [&](int task) {
        const int lane = tid_again() & 31;
        const bool m1 = task >= a.e0, m2 = task >= a.e1;
        const uint8_t* const p = (m2 ? a.w2 : m1 ? a.w1 : a.w0) + (size_t) (task - (m2 ? a.e1 : m1 ? a.e0 : 0)) * (RW * RB)
                                 + (34 * (lane & ~7) + 32 * (lane & 7));
#pragma unroll
        for (int r = 0; r < RW; ++r)
#pragma unroll
            for (int s = 0; s < NS; ++s)
#pragma unroll
                for (int i = 0; i < 3; ++i) raw[r][s].v[i] = __ldcs(reinterpret_cast<const uint4*>(p + r * RB + s * 1088) + i);
    };
    int task = 0;
    if ((int) blockIdx.x >= a.ng) {
        task = first_task();
        if (task < a.tiles) fetch(task);   // weights do not change: they may come before the wait
        pdl_wait();
        after_wait(early);
    } else {
        gates_block<true>(a.g, (int) blockIdx.x, reinterpret_cast<float4*>(q8d_sm), a.T, early);   // (waits itself)
        __syncthreads();
        task = first_task();
        if (task < a.tiles) fetch(task);
    }
    const int T = min(group_rows, a.T - ((int) blockIdx.x & (groups - 1)) * group_rows);

    // x: block k of a row belongs to lane k % 32, its quarters in that lane's order
    for (int k = threadIdx.x; k < T * NS * 32; k += TH) {
        const uint32_t* const p = reinterpret_cast<const uint32_t*>(a.x + (size_t) (((int) blockIdx.x & (groups - 1)) * group_rows) * (NS * 1152) + (size_t) k * 36);
        const uint32_t ds = p[0], a0 = p[1], a1 = p[2], a2 = p[3], a3 = p[4], b0 = p[5], b1 = p[6], b2 = p[7], b3 = p[8];
        uint4 lo = make_uint4(a0, a1, a2, a3), hi = make_uint4(b0, b1, b2, b3);
        turn(lo, hi, (k & 31) >> 3);
        uint8_t* const q = sm + (k >> 5) * XB;
        reinterpret_cast<uint4*>(q)[k & 31] = lo;
        reinterpret_cast<uint4*>(q + 512)[k & 31] = hi;
        reinterpret_cast<float*>(q + 1024)[k & 31] = __half2float(__ushort_as_half((unsigned short) (ds & 0xffffu)));
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const bool upper = (lane & 16) != 0, odd = (lane & 8) != 0;
    if (task < a.tiles) {
#pragma unroll 1
    for (;;) {
        WeightBlock wt[RW][NS];
        const int ln = tid_again() & 31;
#pragma unroll
        for (int r = 0; r < RW; ++r)
#pragma unroll
            for (int s = 0; s < NS; ++s) wt[r][s] = unpack(raw[r][s], ln);
        const int next = (tid_again() & 31) == 0 ? take(1) : 0;   // (on its way while this one is computed)
#pragma unroll 1
        for (int tt = 0; tt < T; tt += TB) {
            float v[8];
#pragma unroll
            for (int j = 0; j < TB; ++j) {
                const uint8_t* const xp = sm + min(tt + j, T - 1) * (NS * XB) + lane * 4;
                float q[RW][4];
#pragma unroll
                for (int s = 0; s < NS; ++s) {
                    const uint4 xl = *reinterpret_cast<const uint4*>(xp + s * XB + lane * 12), xh = *reinterpret_cast<const uint4*>(xp + s * XB + 512 + lane * 12);
                    const float dx = *reinterpret_cast<const float*>(xp + s * XB + 1024);
#pragma unroll
                    for (int r = 0; r < RW; ++r) {
                        const WeightBlock& k = wt[r][s];
                        const float dd = mul_z(k.d, dx);
                        q[r][0] = fma_z(dd, dot8(k.lo.x, k.lo.y, xl.x, xl.y), s ? q[r][0] : 0.0f);
                        q[r][1] = fma_z(dd, dot8(k.lo.z, k.lo.w, xl.z, xl.w), s ? q[r][1] : 0.0f);
                        q[r][2] = fma_z(dd, dot8(k.hi.x, k.hi.y, xh.x, xh.y), s ? q[r][2] : 0.0f);
                        q[r][3] = fma_z(dd, dot8(k.hi.z, k.hi.w, xh.z, xh.w), s ? q[r][3] : 0.0f);
                    }
                }
#pragma unroll
                for (int r = 0; r < RW; ++r) {
                    // quarter m = lane >> 3 of the four w, added in the order w = 0, 1, 2, 3: q[0] is this lane's own w, r_d comes from w ^ d
                    const float own = q[r][0];
                    const float r1 = __shfl_xor_sync(0xffffffffu, q[r][1], 8), r2 = __shfl_xor_sync(0xffffffffu, q[r][2], 16), r3 = __shfl_xor_sync(0xffffffffu, q[r][3], 24);
                    const float w01 = add_z(upper ? r2 : own, upper ? r3 : r1), u = upper ? own : r2, z = upper ? r1 : r3;
                    v[r * TB + j] = add_z(add_z(w01, odd ? z : u), odd ? u : z);
                }
            }
            // eight results at once: at the offsets 4, 2, 1 a lane goes on with half of them
#pragma unroll
            for (int h = 4; h > 0; h >>= 1) {
                const bool hi = (lane & h) != 0;
#pragma unroll
                for (int i = 0; i < h; ++i) {
                    const float r = __shfl_xor_sync(0xffffffffu, hi ? v[i] : v[i + h], h);
                    v[i] = add_z(hi ? v[i + h] : v[i], r);
                }
            }
            float y = v[0];
            y = add_z(y, __shfl_xor_sync(0xffffffffu, y, 16));
            y = add_z(y, __shfl_xor_sync(0xffffffffu, y, 8));
            const int me = tid_again() & 31, t = tt + me % TB;   // result me & 7: row me / TB of the task
            if (me < 8 && t < T) {
                const bool m1 = task >= a.e0, m2 = task >= a.e1;
                const int t0 = (block_again() & (groups - 1)) * group_rows;
                (m2 ? a.y2 : m1 ? a.y1 : a.y0)[(size_t) (t0 + t) * (m2 ? a.n2 : m1 ? a.n1 : a.n0) + (task - (m2 ? a.e1 : m1 ? a.e0 : 0)) * RW + me / TB] = y;
            }
        }
        task = __shfl_sync(0xffffffffu, next, 0);
        if (task >= a.tiles) break;   // (leave before the fetch: otherwise the old raw blocks stay in registers through the main loop)
        fetch(task);
    }
    }
    at_end(early);
#endif
}
// ================================================================= the state =================================================================
__device__ __forceinline__ float silu(float s) { return __fdiv_rn(s, 1.0f + __expf(-s)); }
// v0 w.x + v1 w.y + v2 w.z + v3 w.w; form bit 0: which of the first two products the compiler rounded in the engine's kernel
__device__ __forceinline__ float conv4(float v0, float v1, float v2, float v3, const float4& w, int form) {
    const bool f = (form & 1) != 0;
    const float r = __fmul_rn(f ? v0 : v1, f ? w.x : w.y);
    float s = fmaf(f ? v1 : v0, f ? w.y : w.x, r);
    s = fmaf(v2, w.z, s);
    return fmaf(v3, w.w, s);
}
// the first step of the butterfly over the squares, for a = the lower lane's value and b = the upper lane's; form bit 1: 0 = a a unrounded
__device__ __forceinline__ float lead(float a, float b, int form) {
    const float bb = __fmul_rn(b, b);
    return (form & 2) ? __fadd_rn(__fmul_rn(a, a), bb) : fmaf(a, a, bb);
}

// S26's store (verify_kernels.cu): the q8_1 image of a block of 32 columns, written by the warp that holds them
__device__ __forceinline__ void q8_1_store(GdnQ81* xq, size_t idx, float xi) {
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float d = q8_1_finite(q81_div(amax, 127.0f));
    xq[idx / 32].qs[idx % 32] = q8_1_quant(xi, d, amax);
    if (idx % 32 == 0) xq[idx / 32].ds = q8_1_ds(d, sum);
}

// y <- y rsqrt(mean(y^2) + eps) gamma sigmoid(z) for one head and the tokens [t0, t1): 128 threads, one column each; sm: (t1 - t0) KB.
// The sums over the 128 columns are those of gdn_step_norm_multi_kernel, every square and every sum rounded by itself.
template <int NB>
__device__ __forceinline__ void norm_head(const float* z, const float* gamma, float eps, float* y, GdnQ81* xq, int head, int t0, int t1, float4* sm,
                                          float (*psum)[4], float* sc) {
#if STRATA_GW_BODY
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, n = t1 - t0;
    for (int i = tid; i < n * 64; i += kS) {
        const int t = i >> 6, e = i & 31;
        cp16(sm + i, ((i & 32) ? z : y) + (size_t) (t0 + t) * kVD + head * kS + e * 4);
    }
    const float gam = gamma[tid];
    cp_wait_all();
    __syncthreads();
    const float* const s = reinterpret_cast<const float*>(sm);
    for (int tt = 0; tt < n; tt += NB) {
        float oc[NB], u[NB];
#pragma unroll
        for (int j = 0; j < NB; ++j) { oc[j] = s[min(tt + j, n - 1) * 256 + tid]; u[j] = __fmul_rn(oc[j], oc[j]); }
        const float r = s26ts::tsum<NB>(u, lane);
        const int jv = s26ts::tsum_token<NB>(lane);
        if (lane == s26ts::tsum_lane<NB>(jv)) psum[jv][warp] = r;
        __syncthreads();
        if (tid < NB) {
            const float ss = psum[tid][0] + psum[tid][1] + psum[tid][2] + psum[tid][3];
            sc[tid] = rsqrtf(ss / (float) kS + eps);
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < NB; ++j) {
            if (tt + j < n) {
                const float zz = s[(tt + j) * 256 + kS + tid];
                const float yv = oc[j] * sc[j] * gam * __fdiv_rn(1.0f, 1.0f + __expf(-zz));
                const size_t at = (size_t) (t0 + tt + j) * kVD + head * kS + tid;
                y[at] = yv;
                if (xq != nullptr) q8_1_store(xq, at, yv);
            }
        }
    }
#endif
}

// Shared memory for T tokens: q, k (T x 128 each), v and the unnormalized outputs of the block's 32 columns, exp(gate), beta.
// Behind them the convolution's weights (4 a channel) and history (3 a channel) of the q and the k row (128 channels each) and of the block's 32 v channels.
constexpr int kConvW = 288, kConvAll = kConvW + 288 * 3 / 4;   // float4
constexpr int state_smem(int T) { return T * (2 * 512 + 2 * 128 + 8) + kConvAll * 16 + 16; }

template <int TC, bool NORM, bool COMMIT, bool MORE>   // TC: tokens of the convolution at once; MORE as above
__global__ void __launch_bounds__(kS, (MORE ? 1 : 8)) gdn_state_kernel(const StateArgs a) {
#if STRATA_GW_BODY
    extern __shared__ float4 state_sm[];
    __shared__ float psum[8][4], sc[8];
    __shared__ int last;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, T = a.T, early = a.early & 1;
    const int head = blockIdx.x, cb = blockIdx.y, col0 = cb * 32, qh = STRATA_GDN_QH(head, kHK, kHV);
#if defined(STRATA_GDN_PAIR_GROUPED)
    const bool owner = head % (kHV / kHK) == 0;   // of the q/k rows the heads share
#else
    const bool owner = head < kHK;
#endif
    float4* const sq = state_sm;
    float4* const sk = sq + T * 32;
    float* const sv = reinterpret_cast<float*>(sk + T * 32);
    float* const so = sv + T * 32;
    float* const sg = so + T * 32;
    float* const sb = sg + T;

    // read before the wait: only the window's commit writes these, long before (and a one-token window at its own end)
    const int lc = lane & 7, rg = lane >> 3, mine = warp * 8 + lc;
    float* const base = a.state + ((size_t) (rg * 32) * kHV + head) * kS + col0 + mine;
    float s[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) s[r] = base[(size_t) r * (kHV * kS)];
    const int qc = qh * kS + tid, kc = kQK + qc;
    float4* const cw = state_sm + (T * (2 * 512 + 2 * 128 + 8) + 15) / 16;   // channels: q 0.., k 128.., v 256..
    float* const ch = reinterpret_cast<float*>(cw + kConvW);
    const int vc0 = 2 * kQK + head * kS + col0;
    for (int i = tid; i < kConvAll; i += kS) {
        const bool his = i >= kConvW;
        const int e = his ? i - kConvW : i, part = his ? e / 96 : e >> 7, at = his ? e % 96 : e & 127;   // part: q, k, v
        const int c0 = part == 2 ? vc0 : part * kQK + qh * kS;
        cp16(cw + i, his ? a.hist + (size_t) c0 * 3 + at * 4 : a.conv_w + (size_t) (c0 + at) * 4);
    }

    pdl_wait();
    after_wait(early);

    // ---- every token's inputs: raw q, k and v into shared memory (v where the outputs will be), and the gates
    for (int i = tid; i < T * 72; i += kS) {
        const int t = i / 72, e = i % 72;
        const float* const row = a.qkv + (size_t) t * kC;
        if (e < 64) cp16((e < 32 ? sq : sk) + t * 32 + (e & 31), row + (e < 32 ? 0 : kQK) + qh * kS + (e & 31) * 4);
        else cp16(so + t * 32 + (e - 64) * 4, row + vc0 + (e - 64) * 4);
    }
    if (tid < T) { sg[tid] = __expf(a.gate[tid * kHV + head]); sb[tid] = a.beta[tid * kHV + head]; }
    cp_wait_all();
    __syncthreads();

    // ---- v: convolution and SiLU, every fourth token a warp
    {
        const float4 w = cw[256 + lane];
        const float* const hv = ch + (256 + lane) * 3;
        auto tap = [&](int j) { return j < 3 ? hv[j] : so[(j - 3) * 32 + lane]; };   // of [hist(3) | x_0 ..]
        for (int t = warp; t < T; t += 4) {
            const float r = silu(conv4(tap(t), tap(t + 1), tap(t + 2), tap(t + 3), w, a.cform));
            sv[t * 32 + lane] = r;
            a.h[(size_t) t * kC + vc0 + lane] = r;
        }
        if constexpr (COMMIT) {   // one token
            if (warp == 0) {
                const float h1 = tap(1), h2 = tap(2), h3 = tap(3);
                float* const g = a.hist + (size_t) (vc0 + lane) * 3;
                g[0] = h1; g[1] = h2; g[2] = h3;
            }
        }
    }
    // ---- convolution, SiLU and L2 norm of the q and the k row, in place
    auto rows = [&](float4* sr, float (&hh)[3], int isk) {
        float* const row = reinterpret_cast<float*>(sr) + tid;
        const float4 w = cw[isk * kS + tid];
#pragma unroll
        for (int j = 0; j < 3; ++j) hh[j] = ch[(isk * kS + tid) * 3 + j];
        const bool hi = (lane & 16) != 0;
        for (int t0 = 0; t0 < T; t0 += TC) {
            float v[TC];
#pragma unroll
            for (int j = 0; j < TC; ++j) v[j] = row[min(t0 + j, T - 1) * kS];
            float nh[3];   // the last three of [hh | v]
#pragma unroll
            for (int j = 0; j < 3; ++j) nh[j] = j + TC >= 3 ? v[j + TC >= 3 ? j + TC - 3 : 0] : hh[j + TC < 3 ? j + TC : 0];
#pragma unroll
            for (int j = TC - 1; j >= 0; --j) {   // from the last to the first, in place
                const float v0 = j >= 3 ? v[j >= 3 ? j - 3 : 0] : hh[j < 3 ? j : 0], v1 = j >= 2 ? v[j >= 2 ? j - 2 : 0] : hh[j < 2 ? j + 1 : 0];
                const float v2 = j >= 1 ? v[j >= 1 ? j - 1 : 0] : hh[2];
                v[j] = silu(conv4(v0, v1, v2, v[j], w, a.cform));
            }
#pragma unroll
            for (int j = 0; j < 3; ++j) hh[j] = nh[j];            // the 32 squares of a warp: xor 16, 8, 4, 2, 1 as in gdn_conv_l2_body, several tokens at once (s26_tsum.cuh)
            constexpr int H = TC > 1 ? TC / 2 : 1;
            float u[H];
#pragma unroll
            for (int j = 0; j < H; ++j) {
                const float send = TC == 1 ? v[0] : hi ? v[j] : v[TC > 1 ? j + H : 0], keep = TC == 1 ? v[0] : hi ? v[TC > 1 ? j + H : 0] : v[j];
                const float r = __shfl_xor_sync(0xffffffffu, send, 16);
                u[j] = lead(hi ? r : keep, hi ? keep : r, a.cform);
            }
            const float sum = s26ts::tsum<H, 8>(u, lane);
            const int jv = s26ts::tsum_token<TC>(lane);
            if (lane == s26ts::tsum_lane<TC>(jv)) psum[jv][warp] = sum;
            __syncthreads();
            if (tid < TC) sc[tid] = rsqrtf(psum[tid][0] + psum[tid][1] + psum[tid][2] + psum[tid][3] + a.eps);
            __syncthreads();
#pragma unroll
            for (int j = 0; j < TC; ++j) {
                if (t0 + j < T) {
                    const float r = v[j] * sc[j];
                    row[(t0 + j) * kS] = r;
                    if (owner && warp == cb) a.h[(size_t) (t0 + j) * kC + (isk ? kc : qc)] = r;
                }
            }
        }
    };
    float hq[3], hk[3];   // (needed behind the convolution only by a window that keeps its token)
    rows(sq, hq, 0);
    rows(sk, hk, 1);
    __syncthreads();

    // ---- the recurrence: s <- g s + k (v - g s^T k) beta, o = s^T q.  A lane has one column and 32 of its 128 rows.
    const float4* const mk = sk + rg * 8;
    const float4* const mq = sq + rg * 8;
    float kv = 0.0f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float4 q = mk[r];
        kv = fmaf(s[4 * r], q.x, kv); kv = fmaf(s[4 * r + 1], q.y, kv); kv = fmaf(s[4 * r + 2], q.z, kv); kv = fmaf(s[4 * r + 3], q.w, kv);
    }
#pragma unroll 1
    for (int t = 0; t < T; ++t) {
        const float k0 = __shfl_sync(0xffffffffu, kv, lc), k1 = __shfl_sync(0xffffffffu, kv, lc + 8);
        const float k2 = __shfl_sync(0xffffffffu, kv, lc + 16), k3 = __shfl_sync(0xffffffffu, kv, lc + 24);
        const float kv_col = k0 + k1 + k2 + k3, gg = sg[t];
        const float delta = (sv[t * 32 + mine] - gg * kv_col) * sb[t];
        const int tn = min(t + 1, T - 1);   // (behind the last token the sum is not used)
        float o = 0.0f, kn = 0.0f;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float4 fk = mk[t * 32 + r], fq = mq[t * 32 + r], fn = mk[tn * 32 + r];
            const float p0 = fk.x * delta, p1 = fk.y * delta, p2 = fk.z * delta, p3 = fk.w * delta;
            s[4 * r] = fmaf(gg, s[4 * r], p0); s[4 * r + 1] = fmaf(gg, s[4 * r + 1], p1);
            s[4 * r + 2] = fmaf(gg, s[4 * r + 2], p2); s[4 * r + 3] = fmaf(gg, s[4 * r + 3], p3);
            o = fmaf(s[4 * r], fq.x, o); o = fmaf(s[4 * r + 1], fq.y, o); o = fmaf(s[4 * r + 2], fq.z, o); o = fmaf(s[4 * r + 3], fq.w, o);
            kn = fmaf(s[4 * r], fn.x, kn); kn = fmaf(s[4 * r + 1], fn.y, kn); kn = fmaf(s[4 * r + 2], fn.z, kn); kn = fmaf(s[4 * r + 3], fn.w, kn);
        }
        kv = kn;
        const float o0 = __shfl_sync(0xffffffffu, o, lc), o1 = __shfl_sync(0xffffffffu, o, lc + 8);
        const float o2 = __shfl_sync(0xffffffffu, o, lc + 16), o3 = __shfl_sync(0xffffffffu, o, lc + 24);
        if (rg == 0) so[t * 32 + mine] = (o0 + o1 + o2 + o3) * rsqrtf((float) kS);
    }
    if constexpr (COMMIT) {
#pragma unroll
        for (int r = 0; r < 32; ++r) base[(size_t) r * (kHV * kS)] = s[r];
    }
    __syncthreads();
    {
        const int me = tid_again(), l = me & 31;
        for (int t = me >> 5; t < T; t += 4) a.y[(size_t) t * kVD + head * kS + col0 + l] = so[t * 32 + l];
    }

    if constexpr (NORM || COMMIT) {
        __threadfence();
        __syncthreads();
    }
    if constexpr (COMMIT) {   // the q/k history belongs to the 8 blocks that read it: the last of them writes it (hq, hk: moved on by the token)
        if (tid == 0) last = (atomicAdd(&g_arrive[a.node][kHV + qh], 1) & 7) == 7;
        __syncthreads();
        if (last) {
#pragma unroll
            for (int j = 0; j < 3; ++j) { a.hist[qc * 3 + j] = hq[j]; a.hist[kc * 3 + j] = hk[j]; }
        }
        if constexpr (NORM) __syncthreads();
    }
    if constexpr (NORM) {   // the last of the head's four blocks sees all 128 columns
        if (tid == 0) last = (atomicAdd(&g_arrive[a.node][head], 1) & 3) == 3;
        __syncthreads();
        if (last) {
            __threadfence();
            norm_head<TC>(a.z, a.gamma, a.eps, a.y, a.xq, head, 0, T, state_sm, psum, sc);
        }
    }
    at_end(early);
#endif
}

// block (head, i): tokens 4 i .. + 3
__global__ void __launch_bounds__(kS, 8) gdn_norm_kernel(const StateArgs a) {
#if STRATA_GW_BODY
    extern __shared__ float4 norm_sm[];
    __shared__ float psum[4][4], sc[4];
    const int early = a.early & 1, t0 = blockIdx.y * 4;
    pdl_wait();
    after_wait(early);
    norm_head<4>(a.z, a.gamma, a.eps, a.y, a.xq, (int) blockIdx.x, t0, min(t0 + 4, a.T), norm_sm, psum, sc);
    at_end(early);
#endif
}

// ================================================================== host side ==================================================================
int env_int(const char* k, int d) { const char* v = std::getenv(k); return v != nullptr && v[0] != '\0' ? std::atoi(v) : d; }
struct Force { int dense = -1, min_t = -1, state = -1, gates = -1, early = -1, form = -1; } g_f;
// STRATA_DENSE_WIDE_FORM: 0 (default) tensor cores, 1 dp4a (q8d_kernel; 2048- and 4096-wide products on cards of 100 and more units)
int form_mode() { static const int e = env_int("STRATA_DENSE_WIDE_FORM", 0); return g_f.form >= 0 ? g_f.form : e; }
int dense_mode() { static const int e = env_int("STRATA_DENSE_WIDE", 0); return g_f.dense >= 0 ? g_f.dense : e; }
int dense_min_t() { static const int e = std::max(1, env_int("STRATA_DENSE_WIDE_MIN_T", 9)); return g_f.min_t >= 1 ? g_f.min_t : e; }
int dense_min_rows() { static const int e = env_int("STRATA_DENSE_WIDE_ROWS", 4096); return e; }   // of the 2048-wide products of one launch
int state_mode(int T) {
    static const int wide = env_int("STRATA_GDN_WIDE", 0), fuse = env_int("STRATA_GDN_FUSE", 0);
    return g_f.state >= 0 ? g_f.state : T > 8 ? wide : fuse;
}
// STRATA_DENSE_WIDE_REGS=1: the builds without the 64 register limit, on cards of 100 and more units (a block there has a unit to itself anyway)
bool more_registers(int units) { static const bool e = env_int("STRATA_DENSE_WIDE_REGS", 0) != 0; return e && units >= 100; }
int early_bits() { static const int e = env_int("STRATA_DENSE_EARLY", 0); return g_f.early >= 0 ? g_f.early : e; }
bool wanted() { return dense_mode() > 0 || state_mode(1) > 0 || state_mode(9) > 0; }

struct Device {
    bool tried = false, caps = false;
    int units = 0;
    bool in[3] = {}, out[3] = {}, sh[3] = {};   // per width (8, 16, 32 rows of x): compared and equal
    bool gates = false, state = false;
    int cform = 0;
};
Device g_dev[64];
std::mutex g_mu;
bool g_testing = false;   // inside gdn_wide_prepare: launch what is being compared
Device* this_device() {
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= 64) { (void) cudaGetLastError(); return nullptr; }
    return &g_dev[d];
}
int width(int T) { return T <= 8 ? 0 : T <= 16 ? 1 : 2; }
bool aligned16(const void* p) { return p != nullptr && (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0; }
void check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
bool plain_q8(const void* w, int n_in, int n_out) {   // GGUF blocks, not a matrix packed in place or registered with a packed copy
    const int8_t* qs = nullptr;
    const void* d = nullptr;
    int i = n_in, o = n_out;
    return aligned16(w) && !native_q8_0_is_inplace(w) && !native_q8_0_packed_lookup(w, &qs, &d, &i, &o);
}

template <class C>
void go(Q8wArgs a, int units, cudaStream_t s) {
    const int t0 = a.n0 / C::R, t1 = a.n1 / C::R, t2 = a.n2 / C::R;
    a.e0 = t0; a.e1 = t0 + t1; a.tiles = t0 + t1 + t2;
    // Every product block needs a unit of its own.  Beside the gate blocks if the card has room for that; else all units, and the last blocks come
    // when the gate blocks (about two passes long) are done.
    const int beside = std::max(1, units - a.ng), p1 = (a.tiles + beside - 1) / beside, p2 = (a.tiles + units - 1) / units + (a.ng > 0 ? 2 : 0);
    const int passes = p1 <= p2 ? p1 : (a.tiles + units - 1) / units;
    a.nb = (a.tiles + passes - 1) / passes;
    const dim3 grid((unsigned) (a.ng + a.nb));
    if (more_registers(units)) launch_pdl(q8w_kernel<C, true>, grid, dim3(C::TH), (size_t) C::SMEM, s, a);
    else launch_pdl(q8w_kernel<C, false>, grid, dim3(C::TH), (size_t) C::SMEM, s, a);
}

constexpr int kFormSmem = 32 * 2 * 1152 + 16;
std::atomic<int> g_next_queue{0};   // one for all: neighbours in a chain overlap and must not share a counter
template <int NS, int RW>
void go_plain(Q8wArgs a, int units, cudaStream_t s) {
    constexpr int TB = 8 / RW;
    a.e0 = a.n0 / RW; a.e1 = a.e0 + a.n1 / RW; a.tiles = a.e1 + a.n2 / RW;
    // A block has all of x as long as it fits: 32 rows of 2048, 16 of 4096.  Beyond that half of the blocks have the first half and the weights are read twice.
    const int groups = a.T * NS > 64 ? 2 : 1, rows = groups == 1 ? a.T : ((a.T + 1) / 2 + TB - 1) / TB * TB;
    // tasks a block, and as many warps that these come out as full rounds (one round up to 16)
    const int beside = std::max(1, units / groups), each = (a.tiles + beside - 1) / beside, rounds = (each + 15) / 16;
    const int warps = std::min(16, std::max(8, (each + rounds - 1) / rounds)), active = std::min(warps, each);
    const int smem = std::max(rows * NS * 1152 + 16, a.ng > 0 ? kGatesSmem : 0);
    launch_pdl(q8d_kernel<NS, RW, TB>, dim3((unsigned) units), dim3((unsigned) warps * 32), (size_t) smem, s, a, rows, groups, active, (int) ((unsigned) g_next_queue.fetch_add(1) % kQueues));
}
struct Mat { const void* w; float* y; int n; };
bool q8w(const void* x, int n_in, int T, const Mat (&m)[3], const GatesArgs* g, cudaStream_t s, bool dry = false) {
    const Device* const d = this_device();
    if (d == nullptr || !d->caps || s == nullptr || T < 1 || T > kMaxT || !aligned16(x) || !native_mmvq_multi_exact()) return false;
    const int wd = width(T), step = n_in == 2048 && wd == 0 ? 32 : 16;
    if (n_in != 2048 && n_in != 4096 && n_in != 512) return false;
    const bool ok = n_in == 2048 ? d->in[wd] : n_in == 4096 ? d->out[wd] : d->sh[wd];
    if (!ok && !g_testing) return false;
    if (g != nullptr && (n_in != 2048 || (!d->gates && !g_testing))) return false;
    for (const Mat& q : m) {
        if (q.n == 0) continue;
        if (q.n < 0 || q.n % step != 0 || q.y == nullptr || !plain_q8(q.w, n_in, q.n)) return false;
    }
    if (m[0].n == 0 || (m[1].n == 0 && m[2].n != 0)) return false;
    if (dry) return true;
    Q8wArgs a{};
    a.w0 = static_cast<const uint8_t*>(m[0].w); a.w1 = static_cast<const uint8_t*>(m[1].w); a.w2 = static_cast<const uint8_t*>(m[2].w);
    a.y0 = m[0].y; a.y1 = m[1].y; a.y2 = m[2].y;
    a.n0 = m[0].n; a.n1 = m[1].n; a.n2 = m[2].n;
    a.x = static_cast<const uint8_t*>(x);
    a.T = T; a.early = early_bits() & 1;
    if (g != nullptr) { a.g = *g; a.ng = 2 * ((T + 3) / 4); }
    const int u = d->units;
    const bool use_form1 = form_mode() == 1 && u >= 100 && (n_in == 2048 || n_in == 4096);
    if (use_form1 && n_in == 2048) go_plain<2, 4>(a, u, s);
    else if (use_form1 && n_in == 4096) go_plain<4, 2>(a, u, s);
    else if (n_in == 2048) { if (wd == 0) go<In8>(a, u, s); else if (wd == 1) go<In16>(a, u, s); else go<In32>(a, u, s); }
    else if (n_in == 4096) { if (wd == 0) go<Out8>(a, u, s); else if (wd == 1) go<Out16>(a, u, s); else go<Out32>(a, u, s); }
    else { if (wd == 0) go<Sh8>(a, u, s); else if (wd == 1) go<Sh16>(a, u, s); else go<Sh32>(a, u, s); }
    check_launch("q8w launch");
    if (!g_testing) {
        strata::core::sm120_fill::hit(strata::core::sm120_fill::kDenseWide);
        if (use_form1) strata::core::sm120_fill::hit(strata::core::sm120_fill::kDenseWideForm1);
    }
    strata::dispatch::kernel(strata::dispatch::kDense, 34, 8, n_in, a.n0 + a.n1 + a.n2, T);
    return true;
}

GatesArgs gates_of(const GdnWideLayer& l) { return {l.x, l.wa, l.wb, l.dt, l.ssm_a, l.gate, l.beta}; }
void launch_gates(const GdnWideLayer& l, cudaStream_t s) {
    launch_pdl(gdn_gates_kernel, dim3((unsigned) (2 * ((l.T + 3) / 4))), dim3(512), (size_t) kGatesSmem, s, gates_of(l), l.T, (early_bits() >> 3) & 1);
    check_launch("gdn_gates launch");
}

template <int TC, bool COMMIT>
void go_state(const StateArgs& a, bool norm, cudaStream_t s) {
    const Device* const d = this_device();
    const bool more = d != nullptr && more_registers(d->units);
    if (norm && more) launch_pdl(gdn_state_kernel<TC, true, COMMIT, true>, dim3(kHV, 4), dim3(kS), (size_t) state_smem(a.T), s, a);
    else if (norm) launch_pdl(gdn_state_kernel<TC, true, COMMIT, false>, dim3(kHV, 4), dim3(kS), (size_t) state_smem(a.T), s, a);
    else launch_pdl(gdn_state_kernel<(TC > 4 ? 4 : TC), false, COMMIT, false>, dim3(kHV, 4),   // (eight at once would spill a register here)
                    dim3(kS), (size_t) state_smem(a.T), s, a);
}
void launch_state(const GdnWideLayer& l, bool norm_inside, int cform, cudaEvent_t late_z, cudaStream_t s) {
    static std::atomic<int> next{0};
    StateArgs a{l.state, l.hist, l.qkv, l.conv_w, l.h, l.gate, l.beta, l.z, l.gamma, l.y, static_cast<GdnQ81*>(l.xq_out), l.eps, l.T, cform, (early_bits() >> 1) & 1,
                next.fetch_add(1) % kNodes};
    if (norm_inside && late_z != nullptr) (void) cudaStreamWaitEvent(s, late_z, 0);
    if (l.commit) go_state<1, true>(a, norm_inside, s);
    else if (l.T == 1) go_state<1, false>(a, norm_inside, s);
    else if (l.T == 2) go_state<2, false>(a, norm_inside, s);
    else if (l.T <= 4) go_state<4, false>(a, norm_inside, s);
    else go_state<8, false>(a, norm_inside, s);
    if (!norm_inside) {
        if (late_z != nullptr) (void) cudaStreamWaitEvent(s, late_z, 0);
        a.early = (early_bits() >> 2) & 1;
        launch_pdl(gdn_norm_kernel, dim3(kHV, (unsigned) ((l.T + 3) / 4)), dim3(kS), (size_t) 4096, s, a);
    }
    check_launch("gdn_state launch");
}

// ---- the comparison with the engine's kernels, once per card
struct Rng {
    uint32_t s = 12345;
    uint32_t next() { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
    float unit() { return (float) (next() >> 8) * (1.0f / 16777216.0f); }
    float normal() { float t = 0; for (int i = 0; i < 6; ++i) t += unit(); return (t - 3.0f) * 1.41f; }
};
struct Buf {
    void* p = nullptr;
    explicit Buf(size_t n) { if (cudaMalloc(&p, n) != cudaSuccess) { p = nullptr; (void) cudaGetLastError(); } }
    ~Buf() { if (p != nullptr) cudaFree(p); }
    Buf(const Buf&) = delete;
    template <class T> T* as() const { return static_cast<T*>(p); }
};
uint16_t half_bits(float f) { const __half h = __float2half(f); uint16_t u; std::memcpy(&u, &h, 2); return u; }
template <class T> std::vector<T> down(const T* p, size_t n) { std::vector<T> v(n); if (cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost) != cudaSuccess) v.clear(); return v; }
template <class T> bool up(T* p, const std::vector<T>& v) { return cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess; }
size_t differ(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return 1u << 30;
    size_t n = 0;
    for (size_t i = 0; i < a.size(); ++i) n += std::memcmp(&a[i], &b[i], 4) != 0;
    return n;
}

void compare_products(Device& d, cudaStream_t s, Rng& rng) {
    constexpr int kRows = 1536;   // several passes for the few blocks this makes
    const int ns[3] = {2048, 4096, 512};
    for (int c = 0; c < 3; ++c) {
        const int n_in = ns[c], nb = n_in / 32;
        std::vector<uint8_t> hw((size_t) kRows * nb * 34), hx((size_t) kMaxT * nb * 36);
        for (size_t i = 0; i < hw.size(); i += 34) {
            const uint16_t h = half_bits(0.0005f + 0.004f * rng.unit());
            std::memcpy(&hw[i], &h, 2);
            for (int j = 0; j < 32; ++j) hw[i + 2 + j] = i % (34 * 97) == 0 ? 0 : (uint8_t) (rng.next() >> 7);
        }
        for (size_t i = 0; i < hx.size(); i += 36) {
            const uint16_t h = half_bits(0.001f + 0.02f * rng.unit()), z = half_bits(0.5f);
            std::memcpy(&hx[i], &h, 2);
            std::memcpy(&hx[i + 2], &z, 2);
            for (int j = 0; j < 32; ++j) hx[i + 4 + j] = (uint8_t) (int8_t) ((int) ((rng.next() >> 9) % 255) - 127);
        }
        Buf w(hw.size()), x(hx.size()), y0((size_t) kRows * kMaxT * 4), y1((size_t) kRows * kMaxT * 4);
        if (w.p == nullptr || x.p == nullptr || y0.p == nullptr || y1.p == nullptr || !up(w.as<uint8_t>(), hw) || !up(x.as<uint8_t>(), hx) || cudaDeviceSynchronize() != cudaSuccess) continue;
        for (int t = 0; t < kMaxT; ++t) native_mmvq(8, w.p, x.as<uint8_t>() + (size_t) t * nb * 36, y0.as<float>() + (size_t) t * kRows, n_in, kRows, 1, s);
        if (cudaStreamSynchronize(s) != cudaSuccess) continue;
        const std::vector<float> want = down(y0.as<float>(), (size_t) kRows * kMaxT);
        for (int wd = 0; wd < 3; ++wd) {
            bool same = !want.empty();
            for (int T : {wd == 0 ? 3 : wd == 1 ? 12 : 24, wd == 0 ? 8 : wd == 1 ? 16 : 32}) {
                const Mat m[3] = {{w.p, y1.as<float>(), kRows}, {nullptr, nullptr, 0}, {nullptr, nullptr, 0}};
                (void) cudaMemsetAsync(y1.p, 0xff, (size_t) kRows * kMaxT * 4, s);
                if (!q8w(x.p, n_in, T, m, nullptr, s) || cudaStreamSynchronize(s) != cudaSuccess) { same = false; break; }
                std::vector<float> got = down(y1.as<float>(), (size_t) kRows * T);
                same = same && differ(got, std::vector<float>(want.begin(), want.begin() + (ptrdiff_t) kRows * T)) == 0;
            }
            (c == 0 ? d.in : c == 1 ? d.out : d.sh)[wd] = same;
        }
    }
}

void compare_state(Device& d, cudaStream_t s, Rng& rng) {
    const size_t nstate = (size_t) kS * kHV * kS, nhist = (size_t) kC * 3;
    auto fill = [&](size_t n, float scale) { std::vector<float> v(n); for (float& f : v) f = rng.normal() * scale; return v; };
    auto bf16 = [&](size_t n, float scale) { std::vector<uint16_t> v(n); for (uint16_t& u : v) { const float f = rng.normal() * scale; uint32_t b; std::memcpy(&b, &f, 4); u = (uint16_t) (b >> 16); } return v; };
    std::vector<float> ssm(kHV);
    for (float& f : ssm) f = -(0.05f + 1.5f * rng.unit());
    const std::vector<float> h_state = fill(nstate, 0.02f), h_hist = fill(nhist, 0.7f);
    constexpr size_t F = sizeof(float);
    Buf st0(nstate * F), st1(nstate * F), hi0(nhist * F), hi1(nhist * F), x(kMaxT * kN * F), qkv(kMaxT * kC * F), cw(kC * 4 * F), wa(kHV * kN * 2), wb(kHV * kN * 2), dt(kHV * F),
        sa(kHV * F), z(kMaxT * kVD * F), gam(kS * F), one(4);
    Buf h0(kMaxT * kC * F), h1(kMaxT * kC * F), g0(kMaxT * kHV * F), g1(kMaxT * kHV * F), b0(kMaxT * kHV * F), b1(kMaxT * kHV * F), y0(kMaxT * kVD * F), y1(kMaxT * kVD * F),
        q0(kMaxT * kVD / 32 * 36), q1(kMaxT * kVD / 32 * 36);
    for (const Buf* b : {&st0, &st1, &hi0, &hi1, &x, &qkv, &cw, &wa, &wb, &dt, &sa, &z, &gam, &one, &h0, &h1, &g0, &g1, &b0, &b1, &y0, &y1, &q0, &q1}) if (b->p == nullptr) return;
    if (!up(x.as<float>(), fill(kMaxT * kN, 0.5f)) || !up(qkv.as<float>(), fill(kMaxT * kC, 1.0f)) || !up(cw.as<float>(), fill(kC * 4, 0.4f)) ||
        !up(wa.as<uint16_t>(), bf16(kHV * kN, 0.03f)) || !up(wb.as<uint16_t>(), bf16(kHV * kN, 0.03f)) || !up(dt.as<float>(), fill(kHV, 0.8f)) || !up(sa.as<float>(), ssm) ||
        !up(z.as<float>(), fill(kMaxT * kVD, 1.0f)) || !up(gam.as<float>(), fill(kS, 0.5f)) || !up(one.as<int32_t>(), std::vector<int32_t>{1}))
        return;
    const float eps = 1e-6f;
    // the engine, token by token, each one kept
    if (!up(st0.as<float>(), h_state) || !up(hi0.as<float>(), h_hist) || cudaDeviceSynchronize() != cudaSuccess) return;
    std::vector<float> state_after_1, hist_after_1;
    for (int t = 0; t < kMaxT; ++t) {
        gdn_conv_l2_multi(hi0.as<float>(), qkv.as<float>() + (size_t) t * kC, cw.as<float>(), h0.as<float>() + (size_t) t * kC, kC, 2 * kHK, eps, 1, s, 0, true);
        gdn_ab_multi(x.as<float>() + (size_t) t * kN, wa.as<uint16_t>(), wb.as<uint16_t>(), dt.as<float>(), sa.as<float>(), g0.as<float>() + t * kHV, b0.as<float>() + t * kHV, kN, kHV, 1, s);
        gdn_step_norm_multi(st0.as<float>(), h0.as<float>() + (size_t) t * kC, kC, g0.as<float>() + t * kHV, b0.as<float>() + t * kHV, z.as<float>() + (size_t) t * kVD, gam.as<float>(),
                            eps, y0.as<float>() + (size_t) t * kVD, kHK, kHV, 1, one.as<int32_t>(), s, 0, q0.as<uint8_t>() + (size_t) t * (kVD / 32 * 36));
        if (t == 0) {
            if (cudaStreamSynchronize(s) != cudaSuccess) return;
            state_after_1 = down(st0.as<float>(), nstate);
            hist_after_1 = down(hi0.as<float>(), nhist);
        }
    }
    if (cudaStreamSynchronize(s) != cudaSuccess) return;
    const std::vector<float> wh = down(h0.as<float>(), kMaxT * kC), wg = down(g0.as<float>(), kMaxT * kHV), wbt = down(b0.as<float>(), kMaxT * kHV), wy = down(y0.as<float>(), kMaxT * kVD);
    const std::vector<uint8_t> wq = down(q0.as<uint8_t>(), kMaxT * kVD / 32 * 36);
    if (wh.empty() || wg.empty() || wbt.empty() || wy.empty() || wq.empty()) return;
    auto head_of = [](const std::vector<float>& v, size_t n) { return std::vector<float>(v.begin(), v.begin() + (ptrdiff_t) n); };

    GdnWideLayer l;
    l.x = x.as<float>(); l.qkv = qkv.as<float>(); l.z = z.as<float>(); l.wa = wa.as<uint16_t>(); l.wb = wb.as<uint16_t>(); l.dt = dt.as<float>(); l.ssm_a = sa.as<float>();
    l.state = st1.as<float>(); l.hist = hi1.as<float>(); l.conv_w = cw.as<float>(); l.h = h1.as<float>(); l.gamma = gam.as<float>(); l.y = y1.as<float>(); l.xq_out = q1.p;
    l.n_embd = kN; l.channels = kC; l.value_dim = kVD; l.h_k = kHK; l.h_v = kHV; l.eps = eps;
    // the gates
    d.gates = true;
    for (int T : {1, 6, 32}) {
        l.T = T; l.gate = g1.as<float>(); l.beta = b1.as<float>();
        launch_gates(l, s);
        d.gates = d.gates && cudaStreamSynchronize(s) == cudaSuccess && differ(down(g1.as<float>(), T * kHV), head_of(wg, T * kHV)) == 0 &&
                  differ(down(b1.as<float>(), T * kHV), head_of(wbt, T * kHV)) == 0;
    }
    // the state, from the engine's gates.  First the form of the convolution
    l.gate = g0.as<float>(); l.beta = b0.as<float>();
    auto run = [&](int T, bool commit, bool norm_inside, int form) {
        l.T = T; l.commit = commit;
        return up(st1.as<float>(), h_state) && up(hi1.as<float>(), h_hist) && cudaMemset(y1.p, 0xff, kMaxT * kVD * F) == cudaSuccess &&
               cudaDeviceSynchronize() == cudaSuccess &&   // (fills run on the default stream, which the kernels' stream does not wait for)
               (launch_state(l, norm_inside, form, nullptr, s), cudaStreamSynchronize(s) == cudaSuccess);
    };
    int form = -1;
    for (int f = 0; f < 4 && form < 0; ++f)
        if (run(4, false, true, f) && differ(down(h1.as<float>(), 4 * kC), head_of(wh, 4 * kC)) == 0) form = f;
    if (form < 0) return;
    d.cform = form;
    bool same = true;
    for (int T : {1, 2, 3, 4, 7, 12, 32})
        for (int norm_inside = 0; norm_inside < 2; ++norm_inside)
            for (int commit = 0; commit < (T == 1 ? 2 : 1); ++commit) {
                if (!run(T, commit != 0, norm_inside != 0, form)) { same = false; continue; }
                same = same && differ(down(h1.as<float>(), T * kC), head_of(wh, T * kC)) == 0 && differ(down(y1.as<float>(), T * kVD), head_of(wy, T * kVD)) == 0;
                const std::vector<uint8_t> gq = down(q1.as<uint8_t>(), (size_t) T * kVD / 32 * 36);
                for (size_t i = 0; i < gq.size(); ++i)
                    if (i % 36 != 2 && i % 36 != 3) same = same && gq[i] == wq[i];   // (all but the block's sum, which no Q8_0 product reads)
                same = same && !gq.empty() && differ(down(st1.as<float>(), nstate), commit ? state_after_1 : h_state) == 0 &&
                       differ(down(hi1.as<float>(), nhist), commit ? hist_after_1 : h_hist) == 0;
            }
    d.state = same;
}

bool set_state_smem() {   // (the kernels that run with up to 32 tokens: a little more than the 48 KB a kernel may take without asking)
    return cudaFuncSetAttribute(gdn_state_kernel<8, true, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, state_smem(kMaxT)) == cudaSuccess &&
           cudaFuncSetAttribute(gdn_state_kernel<8, true, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, state_smem(kMaxT)) == cudaSuccess &&
           cudaFuncSetAttribute(gdn_state_kernel<4, false, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, state_smem(kMaxT)) == cudaSuccess;
}
template <class C> bool set_smem() {
    return cudaFuncSetAttribute(q8w_kernel<C, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM) == cudaSuccess &&
           cudaFuncSetAttribute(q8w_kernel<C, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM) == cudaSuccess;
}

}  // namespace

void gdn_wide_force(int dense, int min_t, int state, int gates, int early) { g_f = {dense, min_t, state, gates, early, g_f.form}; }
void gdn_wide_force_form(int form) { g_f.form = form; }

void gdn_wide_prepare(void* stream) {
    if (!wanted()) return;
    std::lock_guard<std::mutex> lock(g_mu);
    Device* const d = this_device();
    if (d == nullptr || d->tried || stream == nullptr) return;
    d->tried = true;
    int dev = 0, block = 0;
    cudaFuncAttributes fa{};
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&d->units, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&block, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess || block < In32::SMEM ||
        cudaFuncGetAttributes(&fa, gdn_norm_kernel) != cudaSuccess || fa.binaryVersion < 80 || fa.ptxVersion < 80 || !set_smem<In8>() || !set_smem<In16>() || !set_smem<In32>() ||
        !set_smem<Out8>() || !set_smem<Out16>() || !set_smem<Out32>() || !set_smem<Sh8>() || !set_smem<Sh16>() || !set_smem<Sh32>() || !set_state_smem() ||
        cudaFuncSetAttribute(q8d_kernel<2, 4, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, kFormSmem) != cudaSuccess ||
        cudaFuncSetAttribute(q8d_kernel<4, 2, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, kFormSmem) != cudaSuccess) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "strata gdn_wide: off: not made for this card (compute capability 8.0 and %d bytes of shared memory a block)\n", In32::SMEM);
        return;
    }
    d->caps = true;
    if (env_int("STRATA_GDN_WIDE_CHECK", 1) == 0) {
        for (int i = 0; i < 3; ++i) d->in[i] = d->out[i] = d->sh[i] = true;
        d->gates = d->state = true;
        d->cform = env_int("STRATA_GDN_WIDE_FORM", 0);
        return;
    }
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    Rng rng;
    g_testing = true;
    try {
        compare_products(*d, s, rng);
        compare_state(*d, s, rng);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata gdn_wide: the comparison stopped: %s\n", e.what());
    }
    g_testing = false;
    (void) cudaGetLastError();
    auto w = [](const bool (&b)[3]) { return std::string(b[0] ? "1-8 " : "") + (b[1] ? "9-16 " : "") + (b[2] ? "17-32 " : "") + (b[0] || b[1] || b[2] ? "" : "none "); };
    std::fprintf(stderr, "strata gdn_wide: CUDA%d, %d units: equal to the engine's kernels token by token, bit for bit: products 2048-> %srows, 4096-> %srows, 512-> %srows; gates %s; state %s (form %d)%s\n",
                 dev, d->units, w(d->in).c_str(), w(d->out).c_str(), w(d->sh).c_str(), d->gates ? "yes" : "NO, off", d->state ? "yes" : "NO, off", d->cform,
                 form_mode() != 1 ? "" : d->units >= 100 ? "; 2048 and 4096 wide without tensor cores" : "; STRATA_DENSE_WIDE_FORM needs 100 units, ignored");
}

GdnWidePlan gdn_wide_plan(const GdnWideLayer& l) {
    GdnWidePlan p;
    const Device* const d = this_device();
    if (d == nullptr || !d->caps || l.T < 1 || l.T > kMaxT || l.n_embd != kN || l.channels != kC || l.value_dim != kVD || l.h_k != kHK || l.h_v != kHV) return p;
    if (l.commit && l.T != 1) return p;
    const bool gates_ok = d->gates && aligned16(l.x) && aligned16(l.wa) && aligned16(l.wb);
    if (dense_mode() > 0 && l.T >= dense_min_t()) {
        const Mat m[3] = {{l.w_qkv, l.qkv, kC}, {l.w_z, l.z, kVD}, {nullptr, nullptr, 0}};
        if (q8w(l.xq, kN, l.T, m, nullptr, reinterpret_cast<cudaStream_t>(1), true)) p.product = dense_mode() == 2 ? 2 : 1;
    }
    const int st = state_mode(l.T);
    if (st > 0 && d->state && aligned16(l.conv_w) && aligned16(l.hist) && aligned16(l.qkv) && aligned16(l.y) && aligned16(l.z)) p.state = st == 2 ? 2 : 1;
    const int want = g_f.gates >= 0 ? g_f.gates : -1;
    if (gates_ok && want != 0) p.gates = p.product != 0 || want > 0 || (p.state != 0 && (l.T > 8 || st == 3));
    return p;
}

void gdn_wide_products(const GdnWideLayer& l, bool with_z, bool gates, void* stream) {
    const Mat m[3] = {{l.w_qkv, l.qkv, kC}, {with_z ? l.w_z : nullptr, with_z ? l.z : nullptr, with_z ? kVD : 0}, {nullptr, nullptr, 0}};
    const GatesArgs g = gates_of(l);
    if (!q8w(l.xq, kN, l.T, m, gates ? &g : nullptr, static_cast<cudaStream_t>(stream))) throw std::runtime_error("gdn_wide_products: launched without a plan");
}
void gdn_wide_gates(const GdnWideLayer& l, void* stream) { launch_gates(l, static_cast<cudaStream_t>(stream)); }
void gdn_wide_state(const GdnWideLayer& l, int mode, cudaEvent_t late_z, void* stream) {
    const Device* const d = this_device();
    if (d == nullptr || mode < 1) throw std::runtime_error("gdn_wide_state: launched without a plan");
    launch_state(l, mode != 2, d->cform, late_z, static_cast<cudaStream_t>(stream));
    strata::core::sm120_fill::hit(strata::core::sm120_fill::kDenseWide);
    strata::dispatch::note(mode == 2 ? "gdn_wide: conv+step, norm" : "gdn_wide: conv+step+norm");
}

bool native_q8w_multi(const void* x, int n_in, int T, const void* w0, float* y0, int n0, const void* w1, float* y1, int n1, const void* w2, float* y2, int n2, void* stream) {
    if (g_testing || dense_mode() <= 0 || T < dense_min_t() || (n_in == 2048 && n0 + n1 + n2 < dense_min_rows())) return false;
    const Mat m[3] = {{w0, y0, n0}, {n1 > 0 ? w1 : nullptr, n1 > 0 ? y1 : nullptr, std::max(0, n1)}, {n2 > 0 ? w2 : nullptr, n2 > 0 ? y2 : nullptr, std::max(0, n2)}};
    return q8w(x, n_in, T, m, nullptr, static_cast<cudaStream_t>(stream));
}
bool native_q8w_launch(const void* w, const void* x, float* y, int n_in, int n_out, int T, void* stream) {
    if (n_out < 1024) return false;   // a few blocks: the engine's kernels
    return native_q8w_multi(x, n_in, T, w, y, n_out, nullptr, nullptr, 0, nullptr, nullptr, 0, stream);
}

#else   // no CUDA device code

void gdn_wide_force(int, int, int, int, int) {}
void gdn_wide_force_form(int) {}
void gdn_wide_prepare(void*) {}
GdnWidePlan gdn_wide_plan(const GdnWideLayer&) { return {}; }
void gdn_wide_products(const GdnWideLayer&, bool, bool, void*) {}
void gdn_wide_gates(const GdnWideLayer&, void*) {}
void gdn_wide_state(const GdnWideLayer&, int, cudaEvent_t, void*) {}
bool native_q8w_launch(const void*, const void*, float*, int, int, int, void*) { return false; }
bool native_q8w_multi(const void*, int, int, const void*, float*, int, const void*, float*, int, const void*, float*, int, void*) { return false; }

#endif

}  // namespace strata::kernels
