#pragma once
// Pascal GP100 (sm_60) HFMA2 FlashDecoding Split-K int8 KV decode attention.
// Opt-in via STRATA_ATTN_SM60_HFMA2=1 (CUDA only, G == 8, HD == 256, KV_Q8_GROUP == 64).
//
// Why this is ~2.0-3.9x faster on GP100 (sm_60):
//   - Q.K phase: half-warp (16 lanes x 16 dims = 1x LDG.128) per cell, 2 cells in flight
//     sharing sq_h2 loads across both cells, fast 5-inst PRMT+HADD2 int8->half2 dequant,
//     native 18.7 TFLOPS HFMA2 dot product, 7-shuffle half-warp reduce8_16.
//   - Online softmax + split-K (<= 128 splits): keeps partial scratch in GP100's 4 MB L2
//     instead of streaming 8.4 MB of 512-chunk partials through HBM2.
//   - P.V phase: 1 warp per cell (32 lanes x 8 dims = 1x LDG.64), 4-way unrolled loads,
//     pre-broadcast half2 probabilities (zero PRMTs in inner loop), HFMA2 tile accumulators
//     reduced into FP32 running out_acc per tile (zero FP16 overflow risk, zero reg spills).
//   - Merge pass: 8 blocks/head x 32 threads (128 blocks on 56 SMs, 128B coalesced) with
//     U=8 batched loads bounded by active splits n_act = min(n_splits, ceil(width/TILE_C)).

#if !defined(__HIPCC__)

#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "cuda_sm52_gaps.hpp"      // __hfma2 is not declared below sm_53 (GM204); no-op on sm_53+

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels::sm60_attn {

constexpr int kHD = 256;
constexpr int kG = 8;

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float wmax(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ void s8x4_to_h2(uint32_t u, __half2& lo, __half2& hi) {
    const uint32_t x = u ^ 0x80808080u;
    uint32_t a, b;
    asm("prmt.b32 %0, %1, %2, 0x5150;" : "=r"(a) : "r"(x), "r"(0x64006400u));
    asm("prmt.b32 %0, %1, %2, 0x5352;" : "=r"(b) : "r"(x), "r"(0x64006400u));
    const __half2 bias = __halves2half2(__ushort_as_half(0xE480), __ushort_as_half(0xE480)); // -1152.0
    lo = __hadd2(*reinterpret_cast<const __half2*>(&a), bias);
    hi = __hadd2(*reinterpret_cast<const __half2*>(&b), bias);
}

// 4 unsigned 4-bit nibbles in bytes [0..3] (values 0..15) -> two __half2 in [-8.0, +7.0] via 0x6400 | q - 1032.0h.
__device__ __forceinline__ void u4x4_to_h2(uint32_t nibs, __half2& lo, __half2& hi) {
    uint32_t a, b;
    asm("prmt.b32 %0, %1, %2, 0x5150;" : "=r"(a) : "r"(nibs), "r"(0x64006400u));
    asm("prmt.b32 %0, %1, %2, 0x5352;" : "=r"(b) : "r"(nibs), "r"(0x64006400u));
    const __half2 bias = __halves2half2(__ushort_as_half(0xE408), __ushort_as_half(0xE408)); // -1032.0h
    lo = __hadd2(*reinterpret_cast<const __half2*>(&a), bias);
    hi = __hadd2(*reinterpret_cast<const __half2*>(&b), bias);
}

// 8-head reduce-scatter across 16 lanes (half-warp, 7 shuffles).
// Output: lanes (2*h, 2*h+1) hold the full 16-lane sum for head h = lane16 >> 1.
__device__ __forceinline__ float reduce8_16(float p0, float p1, float p2, float p3,
                                            float p4, float p5, float p6, float p7, int lane16) {
    const bool b8 = (lane16 & 8) != 0;
    const float r0 = (b8 ? p4 : p0) + __shfl_xor_sync(0xffffffffu, b8 ? p0 : p4, 8);
    const float r1 = (b8 ? p5 : p1) + __shfl_xor_sync(0xffffffffu, b8 ? p1 : p5, 8);
    const float r2 = (b8 ? p6 : p2) + __shfl_xor_sync(0xffffffffu, b8 ? p2 : p6, 8);
    const float r3 = (b8 ? p7 : p3) + __shfl_xor_sync(0xffffffffu, b8 ? p3 : p7, 8);
    const bool b4 = (lane16 & 4) != 0;
    const float q0 = (b4 ? r2 : r0) + __shfl_xor_sync(0xffffffffu, b4 ? r0 : r2, 4);
    const float q1 = (b4 ? r3 : r1) + __shfl_xor_sync(0xffffffffu, b4 ? r1 : r3, 4);
    const bool b2 = (lane16 & 2) != 0;
    float s = (b2 ? q1 : q0) + __shfl_xor_sync(0xffffffffu, b2 ? q0 : q1, 2);
    s += __shfl_xor_sync(0xffffffffu, s, 1);
    return s;
}

template <int TILE_C, bool V_Q4 = false>
__global__ void __launch_bounds__(128, 6)
attn_split_q8_sm60_kernel(const float* __restrict__ q, QsaAttnPools p,
                          const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
                          int n_kv_heads, int page_size, float scale,
                          float* __restrict__ part_acc, float* __restrict__ part_m,
                          float* __restrict__ part_l, int n_splits, int cap,
                          long long scratch_stride) {
    static_assert(TILE_C == 64 || TILE_C == 128, "TILE_C must be 64 or 128");
    static_assert(KV_Q8_GROUP == 64, "sm60 HFMA2 attention requires KV_Q8_GROUP == 64");
    constexpr int W = 4;

    q        += (size_t) blockIdx.z * (size_t) (n_kv_heads * kG) * kHD;
    ids      += (size_t) blockIdx.z * (size_t) cap;
    step     += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m   += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l   += (size_t) blockIdx.z * (size_t) scratch_stride;

    const int n_ids = __ldg(step + kStepWidth);
    const int sp_idx = blockIdx.x;
    const int kvh = blockIdx.y;
    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int slot = kvh * n_splits + sp_idx;

    const int total_tiles = (n_ids > 0) ? ((n_ids + TILE_C - 1) / TILE_C) : 0;
    int tile_beg, tile_end;
    if (total_tiles <= n_splits) {
        tile_beg = sp_idx;
        tile_end = (sp_idx < total_tiles) ? (sp_idx + 1) : sp_idx;
    } else {
        tile_beg = (sp_idx * total_tiles) / n_splits;
        tile_end = ((sp_idx + 1) * total_tiles) / n_splits;
    }

    if (tile_beg >= tile_end) {
        if (t < kG) {
            part_m[slot * kG + t] = -FLT_MAX;
            part_l[slot * kG + t] = 0.0f;
        }
        return;
    }

    __shared__ __align__(16) __half2 sq_h2[kG][kHD / 2];   // 4096 B
    __shared__ __align__(16) union {
        float sp[kG][TILE_C];                               // 2048 B (64) or 4096 B (128)
        __half2 spt_dup[TILE_C][kG];                        // 2048 B (64) or 4096 B (128)
        __half2 s_red_h2[2][4][kHD / 2];                    // 4096 B (2 heads at once)
    } sm;
    __shared__ int srow[TILE_C];
    __shared__ float sq_fac[kG], s_mrun[kG], s_lrun[kG], s_alpha[kG];

    // Load Q into sq_h2 with per-head absmax normalization to [-16, +16] (immune to FP16 overflow/underflow)
    for (int h = warp; h < kG; h += W) {
        const float* qh = q + (size_t) (kvh * kG + h) * kHD;
        float qv[8];
        float amax = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v = qh[lane * 8 + j];
            qv[j] = v;
            amax = fmaxf(amax, fabsf(v));
        }
        amax = wmax(amax);
        const float fac = (amax > 1e-30f) ? (amax * (1.0f / 16.0f)) : 1.0f;
        const float inv = (amax > 1e-30f) ? (16.0f / amax) : 1.0f;
        if (lane == 0) {
            sq_fac[h] = fac * scale;
            s_mrun[h] = -FLT_MAX;
            s_lrun[h] = 0.0f;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sq_h2[h][lane * 4 + j] = __floats2half2_rn(qv[2 * j] * inv, qv[2 * j + 1] * inv);
        }
    }
    __syncthreads();

    float2 out_acc[kG];
#pragma unroll
    for (int h = 0; h < kG; ++h) out_acc[h] = make_float2(0.0f, 0.0f);

    const int hw_id  = t >> 4;
    const int lane16 = t & 15;
    const int k_grp  = lane16 >> 2;
    const int hd16   = lane16 >> 1;
    const int v_grp  = lane >> 3;

    const uint4* k16 = reinterpret_cast<const uint4*>(p.k_q);
    const uint2* v8  = reinterpret_cast<const uint2*>(p.v_q);
    const __half2 z2 = __float2half2_rn(0.0f);

    for (int tile = tile_beg; tile < tile_end; ++tile) {
        const int c0 = tile * TILE_C;
        const int n_here = min(TILE_C, n_ids - c0);

        if (t < TILE_C) {
            int r = -1;
            if (t < n_here) {
                const int cell = ids[c0 + t];
                const int page = p.page_table[cell / page_size];
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            srow[t] = r;
        }
        __syncthreads();

        // 1. Q.K score phase: 8 half-warps, 2 cells in flight per half-warp (LDG.128)
        for (int iter = 0; iter < TILE_C; iter += 16) {
            const int ca = iter + hw_id;
            const int cb = iter + 8 + hw_id;
            const int ra = (ca < n_here) ? srow[ca] : -1;
            const int rb = (cb < n_here) ? srow[cb] : -1;

            if (ra >= 0 && rb >= 0) {
                const uint4 ka = k16[(long long) ra * 16 + lane16];
                const uint4 kb = k16[(long long) rb * 16 + lane16];
                const float ksca = __half2float(__ushort_as_half(p.k_scale[(long long) ra * 4 + k_grp]));
                const float kscb = __half2float(__ushort_as_half(p.k_scale[(long long) rb * 4 + k_grp]));
                __half2 kha[8], khb[8];
                s8x4_to_h2(ka.x, kha[0], kha[1]); s8x4_to_h2(ka.y, kha[2], kha[3]);
                s8x4_to_h2(ka.z, kha[4], kha[5]); s8x4_to_h2(ka.w, kha[6], kha[7]);
                s8x4_to_h2(kb.x, khb[0], khb[1]); s8x4_to_h2(kb.y, khb[2], khb[3]);
                s8x4_to_h2(kb.z, khb[4], khb[5]); s8x4_to_h2(kb.w, khb[6], khb[7]);

                float pa[kG], pb[kG];
#pragma unroll
                for (int h = 0; h < kG; ++h) {
                    const uint4 qa = *reinterpret_cast<const uint4*>(&sq_h2[h][lane16 * 8]);
                    const uint4 qb = *reinterpret_cast<const uint4*>(&sq_h2[h][lane16 * 8 + 4]);
                    const __half2* q0 = reinterpret_cast<const __half2*>(&qa);
                    const __half2* q1 = reinterpret_cast<const __half2*>(&qb);
                    {
                        __half2 a0 = __hmul2(kha[0], q0[0]);
                        __half2 a1 = __hmul2(kha[1], q0[1]);
                        a0 = __hfma2(kha[2], q0[2], a0); a1 = __hfma2(kha[3], q0[3], a1);
                        a0 = __hfma2(kha[4], q1[0], a0); a1 = __hfma2(kha[5], q1[1], a1);
                        a0 = __hfma2(kha[6], q1[2], a0); a1 = __hfma2(kha[7], q1[3], a1);
                        const float2 f = __half22float2(__hadd2(a0, a1));
                        pa[h] = (f.x + f.y) * ksca;
                    }
                    {
                        __half2 b0 = __hmul2(khb[0], q0[0]);
                        __half2 b1 = __hmul2(khb[1], q0[1]);
                        b0 = __hfma2(khb[2], q0[2], b0); b1 = __hfma2(khb[3], q0[3], b1);
                        b0 = __hfma2(khb[4], q1[0], b0); b1 = __hfma2(khb[5], q1[1], b1);
                        b0 = __hfma2(khb[6], q1[2], b0); b1 = __hfma2(khb[7], q1[3], b1);
                        const float2 f = __half22float2(__hadd2(b0, b1));
                        pb[h] = (f.x + f.y) * kscb;
                    }
                }
                const float sa = reduce8_16(pa[0], pa[1], pa[2], pa[3], pa[4], pa[5], pa[6], pa[7], lane16);
                const float sb = reduce8_16(pb[0], pb[1], pb[2], pb[3], pb[4], pb[5], pb[6], pb[7], lane16);
                if ((lane16 & 1) == 0) {
                    const float fac = sq_fac[hd16];
                    sm.sp[hd16][ca] = sa * fac;
                    sm.sp[hd16][cb] = sb * fac;
                }
            } else {
                auto do_one = [&](int c, int r) {
                    if (r < 0) {
                        if (lane16 < kG) sm.sp[lane16][c] = -FLT_MAX;
                        return;
                    }
                    const uint4 k = k16[(long long) r * 16 + lane16];
                    const float ksc = __half2float(__ushort_as_half(p.k_scale[(long long) r * 4 + k_grp]));
                    __half2 kh[8];
                    s8x4_to_h2(k.x, kh[0], kh[1]); s8x4_to_h2(k.y, kh[2], kh[3]);
                    s8x4_to_h2(k.z, kh[4], kh[5]); s8x4_to_h2(k.w, kh[6], kh[7]);
                    float pp[kG];
#pragma unroll
                    for (int h = 0; h < kG; ++h) {
                        const uint4 qa = *reinterpret_cast<const uint4*>(&sq_h2[h][lane16 * 8]);
                        const uint4 qb = *reinterpret_cast<const uint4*>(&sq_h2[h][lane16 * 8 + 4]);
                        const __half2* q0 = reinterpret_cast<const __half2*>(&qa);
                        const __half2* q1 = reinterpret_cast<const __half2*>(&qb);
                        __half2 a0 = __hmul2(kh[0], q0[0]);
                        __half2 a1 = __hmul2(kh[1], q0[1]);
                        a0 = __hfma2(kh[2], q0[2], a0); a1 = __hfma2(kh[3], q0[3], a1);
                        a0 = __hfma2(kh[4], q1[0], a0); a1 = __hfma2(kh[5], q1[1], a1);
                        a0 = __hfma2(kh[6], q1[2], a0); a1 = __hfma2(kh[7], q1[3], a1);
                        const float2 f = __half22float2(__hadd2(a0, a1));
                        pp[h] = (f.x + f.y) * ksc;
                    }
                    const float s = reduce8_16(pp[0], pp[1], pp[2], pp[3], pp[4], pp[5], pp[6], pp[7], lane16);
                    if ((lane16 & 1) == 0) sm.sp[hd16][c] = s * sq_fac[hd16];
                };
                do_one(ca, ra);
                do_one(cb, rb);
            }
        }
        __syncthreads();

        // 2. Online softmax + pre-broadcast spt_dup
        if constexpr (TILE_C == 64) {
            float ea_r[2], eb_r[2];
            for (int k = 0; k < 2; ++k) {
                const int h = warp + W * k;
                const float a = sm.sp[h][lane];
                const float b = sm.sp[h][lane + 32];
                const float m_tile = wmax(fmaxf(a, b));
                const float m_old = s_mrun[h];
                const float m_new = fmaxf(m_old, m_tile);
                const float alpha = (m_old == -FLT_MAX || m_new == -FLT_MAX) ? 0.0f : __expf(m_old - m_new);
                const float ea = (lane < n_here && srow[lane] >= 0 && m_new > -FLT_MAX) ? __expf(a - m_new) : 0.0f;
                const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0 && m_new > -FLT_MAX) ? __expf(b - m_new) : 0.0f;
                ea_r[k] = ea; eb_r[k] = eb;
                const float l_tile = wsum(ea + eb);
                if (lane == 0) {
                    s_alpha[h] = alpha;
                    s_mrun[h] = m_new;
                    s_lrun[h] = s_lrun[h] * alpha + l_tile;
                }
            }
            __syncthreads();
            for (int k = 0; k < 2; ++k) {
                const int h = warp + W * k;
                sm.spt_dup[lane][h]      = __float2half2_rn(ea_r[k]);
                sm.spt_dup[lane + 32][h] = __float2half2_rn(eb_r[k]);
            }
            __syncthreads();
        } else {
            float e0_r[2], e1_r[2], e2_r[2], e3_r[2];
            for (int k = 0; k < 2; ++k) {
                const int h = warp + W * k;
                const float a0 = sm.sp[h][lane];
                const float a1 = sm.sp[h][lane + 32];
                const float a2 = sm.sp[h][lane + 64];
                const float a3 = sm.sp[h][lane + 96];
                const float m_tile = wmax(fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)));
                const float m_old = s_mrun[h];
                const float m_new = fmaxf(m_old, m_tile);
                const float alpha = (m_old == -FLT_MAX || m_new == -FLT_MAX) ? 0.0f : __expf(m_old - m_new);
                const float e0 = (lane < n_here && srow[lane] >= 0 && m_new > -FLT_MAX) ? __expf(a0 - m_new) : 0.0f;
                const float e1 = (lane + 32 < n_here && srow[lane + 32] >= 0 && m_new > -FLT_MAX) ? __expf(a1 - m_new) : 0.0f;
                const float e2 = (lane + 64 < n_here && srow[lane + 64] >= 0 && m_new > -FLT_MAX) ? __expf(a2 - m_new) : 0.0f;
                const float e3 = (lane + 96 < n_here && srow[lane + 96] >= 0 && m_new > -FLT_MAX) ? __expf(a3 - m_new) : 0.0f;
                e0_r[k] = e0; e1_r[k] = e1; e2_r[k] = e2; e3_r[k] = e3;
                const float l_tile = wsum((e0 + e1) + (e2 + e3));
                if (lane == 0) {
                    s_alpha[h] = alpha;
                    s_mrun[h] = m_new;
                    s_lrun[h] = s_lrun[h] * alpha + l_tile;
                }
            }
            __syncthreads();
            for (int k = 0; k < 2; ++k) {
                const int h = warp + W * k;
                sm.spt_dup[lane][h]      = __float2half2_rn(e0_r[k]);
                sm.spt_dup[lane + 32][h] = __float2half2_rn(e1_r[k]);
                sm.spt_dup[lane + 64][h] = __float2half2_rn(e2_r[k]);
                sm.spt_dup[lane + 96][h] = __float2half2_rn(e3_r[k]);
            }
            __syncthreads();
        }

        // 3. P.V: 4-way unrolled LDG.64 (1 warp per cell, 8 dims/lane)
        __half2 tacc[kG][4];
#pragma unroll
        for (int h = 0; h < kG; ++h) {
            tacc[h][0] = z2; tacc[h][1] = z2; tacc[h][2] = z2; tacc[h][3] = z2;
        }

        auto fold_v_h2 = [&](int c, __half2 vh0, __half2 vh1, __half2 vh2, __half2 vh3) {
            const uint4 p0 = *reinterpret_cast<const uint4*>(&sm.spt_dup[c][0]);
            const uint4 p1 = *reinterpret_cast<const uint4*>(&sm.spt_dup[c][4]);
            const __half2* ph0 = reinterpret_cast<const __half2*>(&p0);
            const __half2* ph1 = reinterpret_cast<const __half2*>(&p1);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const __half2 pa = ph0[j];
                tacc[j][0] = __hfma2(pa, vh0, tacc[j][0]);
                tacc[j][1] = __hfma2(pa, vh1, tacc[j][1]);
                tacc[j][2] = __hfma2(pa, vh2, tacc[j][2]);
                tacc[j][3] = __hfma2(pa, vh3, tacc[j][3]);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const __half2 pb = ph1[j];
                tacc[4 + j][0] = __hfma2(pb, vh0, tacc[4 + j][0]);
                tacc[4 + j][1] = __hfma2(pb, vh1, tacc[4 + j][1]);
                tacc[4 + j][2] = __hfma2(pb, vh2, tacc[4 + j][2]);
                tacc[4 + j][3] = __hfma2(pb, vh3, tacc[4 + j][3]);
            }
        };

        if constexpr (!V_Q4) {
            auto fold_v8 = [&](int c, uint2 vraw, uint16_t vsc_b) {
                __half2 vh0, vh1, vh2, vh3;
                s8x4_to_h2(vraw.x, vh0, vh1);
                s8x4_to_h2(vraw.y, vh2, vh3);
                const __half2 sc2 = __half2half2(__ushort_as_half(vsc_b));
                fold_v_h2(c, __hmul2(vh0, sc2), __hmul2(vh1, sc2), __hmul2(vh2, sc2), __hmul2(vh3, sc2));
            };

            int c = warp;
            for (; c + 12 < n_here; c += 16) {
                const int r0 = srow[c], r1 = srow[c + 4], r2 = srow[c + 8], r3 = srow[c + 12];
                if ((r0 | r1 | r2 | r3) >= 0) {
                    const uint2 vr0 = v8[(long long) r0 * 32 + lane];
                    const uint2 vr1 = v8[(long long) r1 * 32 + lane];
                    const uint2 vr2 = v8[(long long) r2 * 32 + lane];
                    const uint2 vr3 = v8[(long long) r3 * 32 + lane];
                    const uint16_t s0 = p.v_scale[(long long) r0 * 4 + v_grp];
                    const uint16_t s1 = p.v_scale[(long long) r1 * 4 + v_grp];
                    const uint16_t s2 = p.v_scale[(long long) r2 * 4 + v_grp];
                    const uint16_t s3 = p.v_scale[(long long) r3 * 4 + v_grp];
                    fold_v8(c,      vr0, s0);
                    fold_v8(c + 4,  vr1, s1);
                    fold_v8(c + 8,  vr2, s2);
                    fold_v8(c + 12, vr3, s3);
                } else {
                    if (r0 >= 0) fold_v8(c,      v8[(long long) r0 * 32 + lane], p.v_scale[(long long) r0 * 4 + v_grp]);
                    if (r1 >= 0) fold_v8(c + 4,  v8[(long long) r1 * 32 + lane], p.v_scale[(long long) r1 * 4 + v_grp]);
                    if (r2 >= 0) fold_v8(c + 8,  v8[(long long) r2 * 32 + lane], p.v_scale[(long long) r2 * 4 + v_grp]);
                    if (r3 >= 0) fold_v8(c + 12, v8[(long long) r3 * 32 + lane], p.v_scale[(long long) r3 * 4 + v_grp]);
                }
            }
            for (; c < n_here; c += 4) {
                const int r0 = srow[c];
                if (r0 >= 0) fold_v8(c, v8[(long long) r0 * 32 + lane], p.v_scale[(long long) r0 * 4 + v_grp]);
            }
        } else {
            // Hybrid K8V4: rotated q4_0 V (144 B/row = 8 x 18B block_q4_0). 2-byte aligned loads via uint16_t.
            constexpr int kQ4RowBytes = (kHD / QK4_0) * (int) sizeof(block_q4_0);
            const int b = lane >> 2;
            const int sub = lane & 3;
            const int qs_off = (sub & 1) ? 8 : 0;
            const int nib_sh = (sub >= 2) ? 4 : 0;
            auto fold_v4 = [&](int c, int r) {
                const uint8_t* blk_p = p.v_q4 + (long long) r * kQ4RowBytes + b * (int) sizeof(block_q4_0);
                const uint16_t* u16p = reinterpret_cast<const uint16_t*>(blk_p);
                const uint16_t d_bits = __ldg(u16p);
                const uint16_t* qp = reinterpret_cast<const uint16_t*>(blk_p + 2 + qs_off);
                const uint32_t w0 = (uint32_t) __ldg(qp)     | ((uint32_t) __ldg(qp + 1) << 16);
                const uint32_t w1 = (uint32_t) __ldg(qp + 2) | ((uint32_t) __ldg(qp + 3) << 16);
                const uint32_t n0 = (w0 >> nib_sh) & 0x0F0F0F0Fu;
                const uint32_t n1 = (w1 >> nib_sh) & 0x0F0F0F0Fu;
                __half2 vh0, vh1, vh2, vh3;
                u4x4_to_h2(n0, vh0, vh1);
                u4x4_to_h2(n1, vh2, vh3);
                const __half2 sc2 = __half2half2(__ushort_as_half(d_bits));
                fold_v_h2(c, __hmul2(vh0, sc2), __hmul2(vh1, sc2), __hmul2(vh2, sc2), __hmul2(vh3, sc2));
            };
            for (int c = warp; c < n_here; c += 4) {
                const int r0 = srow[c];
                if (r0 >= 0) fold_v4(c, r0);
            }
        }

        // Reduce 4 warps into FP32 out_acc[kG], 2 heads at a time
        __syncthreads();
#pragma unroll
        for (int h = 0; h < kG; h += 2) {
            sm.s_red_h2[0][warp][lane * 4 + 0] = tacc[h][0];
            sm.s_red_h2[0][warp][lane * 4 + 1] = tacc[h][1];
            sm.s_red_h2[0][warp][lane * 4 + 2] = tacc[h][2];
            sm.s_red_h2[0][warp][lane * 4 + 3] = tacc[h][3];
            sm.s_red_h2[1][warp][lane * 4 + 0] = tacc[h + 1][0];
            sm.s_red_h2[1][warp][lane * 4 + 1] = tacc[h + 1][1];
            sm.s_red_h2[1][warp][lane * 4 + 2] = tacc[h + 1][2];
            sm.s_red_h2[1][warp][lane * 4 + 3] = tacc[h + 1][3];
            __syncthreads();
            {
                const float2 f0 = __half22float2(sm.s_red_h2[0][0][t]);
                const float2 f1 = __half22float2(sm.s_red_h2[0][1][t]);
                const float2 f2 = __half22float2(sm.s_red_h2[0][2][t]);
                const float2 f3 = __half22float2(sm.s_red_h2[0][3][t]);
                const float al = s_alpha[h];
                out_acc[h].x = fmaf(out_acc[h].x, al, (f0.x + f1.x) + (f2.x + f3.x));
                out_acc[h].y = fmaf(out_acc[h].y, al, (f0.y + f1.y) + (f2.y + f3.y));
            }
            {
                const float2 f0 = __half22float2(sm.s_red_h2[1][0][t]);
                const float2 f1 = __half22float2(sm.s_red_h2[1][1][t]);
                const float2 f2 = __half22float2(sm.s_red_h2[1][2][t]);
                const float2 f3 = __half22float2(sm.s_red_h2[1][3][t]);
                const float al = s_alpha[h + 1];
                out_acc[h + 1].x = fmaf(out_acc[h + 1].x, al, (f0.x + f1.x) + (f2.x + f3.x));
                out_acc[h + 1].y = fmaf(out_acc[h + 1].y, al, (f0.y + f1.y) + (f2.y + f3.y));
            }
            __syncthreads();
        }
    }

    if (t < kG) {
        part_m[slot * kG + t] = s_mrun[t];
        part_l[slot * kG + t] = s_lrun[t];
    }
#pragma unroll
    for (int h = 0; h < kG; ++h) {
        *reinterpret_cast<float2*>(&part_acc[((size_t) slot * kG + h) * kHD + 2 * t]) = out_acc[h];
    }
}

template <int TILE_C>
__global__ void __launch_bounds__(32)
attn_merge_sm60_w32_kernel(const float* __restrict__ part_acc,
                           const float* __restrict__ part_m,
                           const float* __restrict__ part_l,
                           int n_splits, const int32_t* __restrict__ steps,
                           float* __restrict__ attn, long long scratch_stride, int n_head) {
    part_acc += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_m   += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_l   += (size_t) blockIdx.y * (size_t) scratch_stride;
    attn     += (size_t) blockIdx.y * (size_t) n_head * kHD;

    const int width = __ldg(steps + (size_t) blockIdx.y * kStepCount + kStepWidth);
    const int total_tiles = (width > 0) ? ((width + TILE_C - 1) / TILE_C) : 0;
    const int n_act = (total_tiles < n_splits) ? total_tiles : n_splits;

    const int h = blockIdx.x >> 3;
    const int d_blk = blockIdx.x & 7;
    const int d = d_blk * 32 + threadIdx.x;
    const int kvh = h / kG, hl = h % kG;

    const size_t base = (size_t) kvh * (size_t) n_splits * kG + (size_t) hl;
    const float* pm = part_m + base;
    const float* pl = part_l + base;
    const float* pa = part_acc + base * kHD + (size_t) d;

    float M = -FLT_MAX;
    for (int c = 0; c < n_act; ++c) M = fmaxf(M, pm[(size_t) c * kG]);

    constexpr int U = 8;
    float L = 0.0f, acc = 0.0f;
    int c = 0;
    for (; c + U <= n_act; c += U) {
        float mm[U], ll[U], aa[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            mm[u] = pm[(size_t) (c + u) * kG];
            ll[u] = pl[(size_t) (c + u) * kG];
            aa[u] = pa[(size_t) (c + u) * kG * kHD];
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const bool live = (mm[u] != -FLT_MAX);
            const float w = live ? __expf(mm[u] - M) : 0.0f;
            L = fmaf(ll[u], w, L);
            acc = fmaf(aa[u], w, acc);
        }
    }
    for (; c < n_act; ++c) {
        const float m = pm[(size_t) c * kG];
        if (m == -FLT_MAX) continue;
        const float w = __expf(m - M);
        L = fmaf(pl[(size_t) c * kG], w, L);
        acc = fmaf(pa[(size_t) c * kG * kHD], w, acc);
    }
    attn[(size_t) h * kHD + d] = L > 0.0f ? acc / L : 0.0f;
}

inline bool sm60_hfma2_attn_enabled() {
    static const bool env_on = [] {
        const char* v = std::getenv("STRATA_ATTN_SM60_HFMA2");
        return v != nullptr && v[0] == '1';
    }();
    if (!env_on) return false;
    static int ok_dev[64] = {}; // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return false;
    }
    if (ok_dev[dev] == 0) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        ok_dev[dev] = (ok && (maj > 6 || (maj == 6 && mnr == 0))) ? 2 : 1; // GP100 sm_60 (native HFMA2) or >= sm_70
        if (ok_dev[dev] == 2) {
            static bool printed = false;
            if (!printed) {
                printed = true;
                std::fprintf(stderr, "strata attn: Pascal GP100 HFMA2 FlashDecoding int8 active (STRATA_ATTN_SM60_HFMA2=1)\n");
            }
        }
    }
    return ok_dev[dev] == 2;
}

inline bool sm60_hfma2_hybrid_enabled() {
    static const bool env_on = [] {
        const char* v = std::getenv("STRATA_ATTN_SM60_HYBRID");
        return v != nullptr && v[0] == '1';
    }();
    return env_on && sm60_hfma2_attn_enabled();
}

inline void launch_sm60_hfma2_batch(const float* q, const QsaAttnPools& pools,
                                    const int32_t* ids, const int32_t* steps,
                                    int64_t cap, const QsaShapes& s, float* scratch,
                                    float* attn, int64_t n_q, cudaStream_t st, bool v_q4 = false) {
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    const float scale = 1.0f / sqrtf((float) kHD);
    const int n_chunks_64  = (int) ((cap + 63) / 64);
    const int n_chunks_128 = (int) ((cap + 127) / 128);

    // Choose optimal TILE_C and n_splits for GP100 (56 SMs):
    //   cap <= 4096, T <= 4: TILE_C=64,  nsp <= 33  (27.7 us T=1, 46.0 us T=4)
    //   cap <= 4096, T >= 5: TILE_C=128, nsp <= 16  (66.4 us T=7)
    //   cap >  4096        : TILE_C=128, nsp <= 128 (135.2 us T=1, 431.7 us T=4)
    const bool use_tc64 = (cap <= 4096 && n_q <= 4);
    const int n_splits = use_tc64
        ? (n_chunks_64 < 33 ? n_chunks_64 : 33)
        : (cap <= 4096 ? (n_chunks_128 < 16 ? n_chunks_128 : 16)
                       : (n_chunks_128 < 128 ? n_chunks_128 : 128));

    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_splits * (size_t) s.n_head * kHD;
    float* part_l = part_m + (size_t) n_splits * (size_t) s.n_head;
    const dim3 grid((unsigned) n_splits, (unsigned) s.n_head_kv, (unsigned) n_q);

    if (use_tc64) {
        if (v_q4)
            attn_split_q8_sm60_kernel<64, true><<<grid, 128, 0, st>>>(
                q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                part_acc, part_m, part_l, n_splits, (int) cap, stride);
        else
            attn_split_q8_sm60_kernel<64, false><<<grid, 128, 0, st>>>(
                q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                part_acc, part_m, part_l, n_splits, (int) cap, stride);
        attn_merge_sm60_w32_kernel<64><<<dim3((unsigned) s.n_head * 8u, (unsigned) n_q), 32, 0, st>>>(
            part_acc, part_m, part_l, n_splits, steps, attn, stride, (int) s.n_head);
    } else {
        if (v_q4)
            attn_split_q8_sm60_kernel<128, true><<<grid, 128, 0, st>>>(
                q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                part_acc, part_m, part_l, n_splits, (int) cap, stride);
        else
            attn_split_q8_sm60_kernel<128, false><<<grid, 128, 0, st>>>(
                q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                part_acc, part_m, part_l, n_splits, (int) cap, stride);
        attn_merge_sm60_w32_kernel<128><<<dim3((unsigned) s.n_head * 8u, (unsigned) n_q), 32, 0, st>>>(
            part_acc, part_m, part_l, n_splits, steps, attn, stride, (int) s.n_head);
    }
}

}  // namespace strata::kernels::sm60_attn

#endif  // !defined(__HIPCC__)
