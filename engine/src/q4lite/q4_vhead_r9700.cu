// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// src/q4lite/q4_vhead_r9700.cu - Lossless 2-Stage Cauchy-Schwarz Bit-Plane S8_K lm_head Verifie
// for Radeon AI PRO R9700 (gfx1201, RDNA4 Wave32 INT8 WMMA 16x16x16).
#include "q4_vhead_r9700.hpp"
#include "q4_r9700.hpp"
#include "q4_tier.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace strata::q4lite::gpu {

#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
namespace {

constexpr int kK = 2048;
constexpr int kNsb = 8;          // 2048 / 256
constexpr int kGroups = 32;      // 2048 / 64
constexpr int kSbBytes = 262;    // S8_K superblock bytes
constexpr int kMaxSurv = 65536;
constexpr int kStage2Blocks = 64;
constexpr int kHiRowPad = 136;   // 128B + 8B pad -> 8B aligned & 0 LDS bank conflicts
constexpr int kActRowPad = 264;  // 256B + 8B pad -> 8B aligned & 0 LDS bank conflicts

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
#define R9700_VH_HAS_WMMA 1
using vh_i8x8_t  = int __attribute__((ext_vector_type(2)));
using vh_i32x8_t = int __attribute__((ext_vector_type(8)));
__device__ __forceinline__ vh_i32x8_t vh_wmma_s8(vh_i8x8_t a, vh_i8x8_t b, vh_i32x8_t c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
}
#else
#define R9700_VH_HAS_WMMA 0
#endif

__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    const uint32_t u = __float_as_uint(f + 0.0f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float ordered_u32_to_float(uint32_t o) {
    const uint32_t u = (o & 0x80000000u) ? (o & 0x7FFFFFFFu) : ~o;
    return __uint_as_float(u);
}

__device__ __forceinline__ uint32_t vhead_u16_to_s8x4(uint16_t u16) {
    const uint32_t w = (u16 & 0x000Fu) | ((u16 & 0x00F0u) << 4) |
                       ((u16 & 0x0F00u) << 8) | ((u16 & 0xF000u) << 12);
    return (w + 0x78787878u) ^ 0x80808080u;  // (nibble - 8) in [-8..7]
}

__global__ void __launch_bounds__(256) k_r97_pack_s8k_bitplane(
    const uint8_t* __restrict__ wire_s8k, int V,
    uint8_t* __restrict__ hi_out, float* __restrict__ ep_out) {
    const int row = blockIdx.x;
    if (row >= V) return;
    const int sb = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int idx0 = g * 64 + (lane & 7) * 8;

    const uint8_t* sbp = wire_s8k + (static_cast<size_t>(row) * kNsb + sb) * kSbBytes;
    if (ep_out && (lane & 7) == 0) {
        const float Dh = __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(sbp)));
        ep_out[static_cast<size_t>(row) * kGroups + sb * 4 + g] = Dh * (static_cast<float>(sbp[2 + g]) / 255.0f);
    }

    const int8_t* qs = reinterpret_cast<const int8_t*>(sbp + 6 + idx0);
    uint8_t* dst = hi_out + static_cast<size_t>(row) * 1024 + sb * 128 + (idx0 >> 1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int h0 = (static_cast<int>(qs[2 * i + 0]) >> 4) + 8;
        const int h1 = (static_cast<int>(qs[2 * i + 1]) >> 4) + 8;
        dst[i] = static_cast<uint8_t>((h0 & 0x0F) | ((h1 & 0x0F) << 4));
    }
}

__global__ void __launch_bounds__(256) k_r97_pack_qp_bitplane(
    const int8_t* __restrict__ qp, int V, uint8_t* __restrict__ hi_out) {
    const int row = blockIdx.x;
    if (row >= V) return;
    const int sb = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int idx0 = g * 64 + (lane & 7) * 8;
    const int8_t* qs = qp + (static_cast<size_t>(row) * kNsb + sb) * 256 + idx0;
    uint8_t* dst = hi_out + static_cast<size_t>(row) * 1024 + sb * 128 + (idx0 >> 1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int h0 = (static_cast<int>(qs[2 * i + 0]) >> 4) + 8;
        const int h1 = (static_cast<int>(qs[2 * i + 1]) >> 4) + 8;
        dst[i] = static_cast<uint8_t>((h0 & 0x0F) | ((h1 & 0x0F) << 4));
    }
}

// Exact S8_K half-dot matching gemv_s8_split / gemv_s8f lane order and accumulation.
__device__ __forceinline__ float exact_s8_half_dot(
    const uint8_t* __restrict__ wire_s8k, const int8_t* __restrict__ qp, const float* __restrict__ ep,
    int row, const float* __restrict__ x_tok, int part, int lane) {
    const int g = lane >> 3;
    const int idx0 = g * 64 + (lane & 7) * 8;
    float acc = 0.0f;
    if (qp) {
        const int8_t* qr = qp + static_cast<size_t>(row) * kK;
        const float* er = ep + static_cast<size_t>(row) * kGroups;
#pragma unroll
        for (int sb = part; sb < kNsb; sb += 2) {
            const float eff = er[sb * 4 + g];
            const uint2 w = *reinterpret_cast<const uint2*>(qr + sb * 256 + idx0);
            const uint32_t ww[2] = {w.x, w.y};
            const float4* xp = reinterpret_cast<const float4*>(x_tok + sb * 256 + idx0);
            const float4 xa = xp[0], xb = xp[1];
            const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * xs[j];
            acc += eff * s;
        }
    } else {
        const uint8_t* wr = wire_s8k + static_cast<size_t>(row) * kNsb * kSbBytes;
#pragma unroll
        for (int sb = part; sb < kNsb; sb += 2) {
            const uint8_t* sbp = wr + static_cast<size_t>(sb) * kSbBytes;
            const float Dh = __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(sbp)));
            const float eff = Dh * (static_cast<float>(sbp[2 + g]) / 255.0f);
            const uintptr_t a = reinterpret_cast<uintptr_t>(sbp + 6 + idx0);
            const uint32_t* wp = reinterpret_cast<const uint32_t*>(a & ~static_cast<uintptr_t>(3));
            uint32_t ww[2];
            if (a & 2) {
                const uint32_t w0 = wp[0], w1 = wp[1], w2 = wp[2];
                ww[0] = (w0 >> 16) | (w1 << 16);
                ww[1] = (w1 >> 16) | (w2 << 16);
            } else {
                ww[0] = wp[0];
                ww[1] = wp[1];
            }
            const float4* xp = reinterpret_cast<const float4*>(x_tok + sb * 256 + idx0);
            const float4 xa = xp[0], xb = xp[1];
            const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * xs[j];
            acc += eff * s;
        }
    }
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
    return acc;
}

// Stage 0: Per-token 2-slice INT8 quant + exact Cauchy-Schwarz residual bounds P^+_g, P^-_g.
__global__ void __launch_bounds__(256) k_r97_bp_prep_tc(
    const float* __restrict__ x, int N, int V,
    int8_t* __restrict__ xq1, int8_t* __restrict__ xq2, float* __restrict__ xs,
    float* __restrict__ p_pos, float* __restrict__ p_neg,
    unsigned long long* __restrict__ seed_pack,
    unsigned int* __restrict__ max_lb,
    int* __restrict__ surv_cnt,
    unsigned int* __restrict__ part_ctr) {
    const int tok = blockIdx.x;
    if (tok >= N) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float* xt = x + static_cast<size_t>(tok) * kK;

    for (int g = warp; g < kGroups; g += 8) {
        const float2 v = *reinterpret_cast<const float2*>(xt + g * 64 + lane * 2);
        float am = fmaxf(fabsf(v.x), fabsf(v.y));
        float sp = (v.x > 0.0f ? v.x : 0.0f) + (v.y > 0.0f ? v.y : 0.0f);
        float sn = (v.x < 0.0f ? -v.x : 0.0f) + (v.y < 0.0f ? -v.y : 0.0f);
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {
            am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, o));
            sp += __shfl_xor_sync(0xFFFFFFFFu, sp, o);
            sn += __shfl_xor_sync(0xFFFFFFFFu, sn, o);
        }
        const float inv = am > 0.0f ? 127.0f / am : 0.0f;
        const float u0 = v.x * inv, u1 = v.y * inv;
        const float r0 = rintf(u0), r1 = rintf(u1);
        const float d0 = rintf((u0 - r0) * 254.0f), d1 = rintf((u1 - r1) * 254.0f);
        const uint32_t h1 = (static_cast<uint32_t>(static_cast<int>(r0)) & 0xFFu) |
                            ((static_cast<uint32_t>(static_cast<int>(r1)) & 0xFFu) << 8);
        const uint32_t h2 = (static_cast<uint32_t>(static_cast<int>(d0)) & 0xFFu) |
                            ((static_cast<uint32_t>(static_cast<int>(d1)) & 0xFFu) << 8);
        *reinterpret_cast<uint16_t*>(xq1 + static_cast<size_t>(tok) * kK + g * 64 + lane * 2) = static_cast<uint16_t>(h1);
        *reinterpret_cast<uint16_t*>(xq2 + static_cast<size_t>(tok) * kK + g * 64 + lane * 2) = static_cast<uint16_t>(h2);

        const float sc = am * (1.0f / (127.0f * 254.0f));
        const float xh0 = sc * fmaf(254.0f, r0, d0);
        const float xh1 = sc * fmaf(254.0f, r1, d1);
        float qerr = 128.0f * (fabsf(v.x - xh0) + fabsf(v.y - xh1));
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) qerr += __shfl_xor_sync(0xFFFFFFFFu, qerr, o);
        if (lane == 0) {
            const float margin = qerr + 1e-3f * am;
            xs[tok * kGroups + g]    = 16.0f * sc;
            p_pos[tok * kGroups + g] = 15.0f * sp + margin;
            p_neg[tok * kGroups + g] = 15.0f * sn + margin;
        }
    }
    if (threadIdx.x == 0) {
        seed_pack[tok] = (static_cast<unsigned long long>(float_to_ordered_u32(-3.0e38f)) << 32) |
                         static_cast<unsigned long long>(static_cast<uint32_t>(V - 1));
        max_lb[tok] = float_to_ordered_u32(-3.0e38f);
        surv_cnt[tok] = 0;
        part_ctr[tok] = 0u;
    }
}

// Stage 1: Single-pass gfx1201 Wave32 16x16x16 INT8 WMMA upper-plane scan for ALL nv in [1, 16]!
// Grid: ((V + 63) / 64), Block: 128 (4 waves x 16 rows). Reads only 242.5 MiB hi_nibbles + 31.8 MiB ep!
__global__ void __launch_bounds__(128) k_r97_bp_stage1_tc(
    const uint8_t* __restrict__ hi_nibbles,
    const float* __restrict__ ep,
    const int8_t* __restrict__ xq1,
    const int8_t* __restrict__ xq2,
    const float* __restrict__ xs,
    const float* __restrict__ p_pos,
    const float* __restrict__ p_neg,
    int V, int nv,
    float* __restrict__ ub_out,
    unsigned long long* __restrict__ seed_pack,
    unsigned int* __restrict__ max_lb) {
#if R9700_VH_HAS_WMMA
    __shared__ __align__(8) uint8_t s_hi[64][kHiRowPad];
    __shared__ float s_ep[64][4];
    __shared__ __align__(8) int8_t s_x1[16][kActRowPad];
    __shared__ __align__(8) int8_t s_x2[16][kActRowPad];
    __shared__ float s_xs[16][4];
    __shared__ float s_pp[16][4];
    __shared__ float s_pn[16][4];
    __shared__ float s_bu[4][2][16];
    __shared__ int   s_br[4][2][16];
    __shared__ float s_blb[4][2][16];

    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int row0 = static_cast<int>(blockIdx.x) * 64;
    const int lim  = min(64, V - row0);

    for (int i = tid; i < 16 * 32; i += 128) {
        const int xt = i >> 5;
        const int c8 = i & 31;
        if (xt >= nv) {
            *reinterpret_cast<uint2*>(&s_x1[xt][c8 * 8]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&s_x2[xt][c8 * 8]) = make_uint2(0u, 0u);
        }
    }

    float u[8]  = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float eh[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float el[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int sb = 0; sb < kNsb; ++sb) {
        // Coalesced 8B loads of hi_nibbles [lim x 128B] (16 uint2 per row)
        for (int i = tid; i < lim * 16; i += 128) {
            const int r = i >> 4;
            const int c8 = i & 15;
            *reinterpret_cast<uint2*>(&s_hi[r][c8 * 8]) =
                *reinterpret_cast<const uint2*>(hi_nibbles + static_cast<size_t>(row0 + r) * 1024 + sb * 128 + c8 * 8);
        }
        // Coalesced 8B loads of xq1/xq2 [nv x 256B]
        for (int i = tid; i < nv * 32; i += 128) {
            const int xt = i >> 5;
            const int c8 = i & 31;
            const size_t xo = static_cast<size_t>(xt) * kK + sb * 256 + c8 * 8;
            *reinterpret_cast<uint2*>(&s_x1[xt][c8 * 8]) = *reinterpret_cast<const uint2*>(xq1 + xo);
            *reinterpret_cast<uint2*>(&s_x2[xt][c8 * 8]) = *reinterpret_cast<const uint2*>(xq2 + xo);
        }
        if (tid < lim) {
            *reinterpret_cast<float4*>(&s_ep[tid][0]) =
                *reinterpret_cast<const float4*>(ep + static_cast<size_t>(row0 + tid) * kGroups + sb * 4);
        } else if (tid < 64) {
            *reinterpret_cast<float4*>(&s_ep[tid][0]) = make_float4(0.f, 0.f, 0.f, 0.f);
        }
        if (tid < 64) {
            const int xt = tid >> 2;
            const int g  = tid & 3;
            const int gi = sb * 4 + g;
            s_xs[xt][g] = (xt < nv) ? xs[xt * kGroups + gi] : 0.0f;
            s_pp[xt][g] = (xt < nv) ? p_pos[xt * kGroups + gi] : 0.0f;
            s_pn[xt][g] = (xt < nv) ? p_neg[xt * kGroups + gi] : 0.0f;
        }
        __syncthreads();

        const int wrow_base = wave * 16;
        const int a_row_l = wrow_base + l16;
        const uint8_t* pA = &s_hi[a_row_l < lim ? a_row_l : 0][0];

#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int goff = g * 64 + hi * 8;
            const int hoff = g * 32 + hi * 4;
            vh_i32x8_t d0 = {0, 0, 0, 0, 0, 0, 0, 0};
            vh_i32x8_t d1 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const uint32_t w0 = vhead_u16_to_s8x4(*reinterpret_cast<const uint16_t*>(pA + hoff + sub * 8));
                const uint32_t w1 = vhead_u16_to_s8x4(*reinterpret_cast<const uint16_t*>(pA + hoff + sub * 8 + 2));
                const vh_i8x8_t a = {static_cast<int>(w0), static_cast<int>(w1)};
                const int ko = goff + sub * 16;
                const int2 b1v = *reinterpret_cast<const int2*>(&s_x1[l16][ko]);
                const int2 b2v = *reinterpret_cast<const int2*>(&s_x2[l16][ko]);
                d0 = vh_wmma_s8(a, vh_i8x8_t{b1v.x, b1v.y}, d0);
                d1 = vh_wmma_s8(a, vh_i8x8_t{b2v.x, b2v.y}, d1);
            }
            const float c_xs = s_xs[l16][g];
            const float pp = s_pp[l16][g];
            const float pn = s_pn[l16][g];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float sc = s_ep[wrow_base + 8 * hi + k][g];
                const float f = fmaf(254.0f, static_cast<float>(d0[k]), static_cast<float>(d1[k]));
                u[k] = fmaf(sc * c_xs, f, u[k]);
                const float asc = fabsf(sc);
                const bool pos = (sc >= 0.0f);
                eh[k] = fmaf(asc, pos ? pp : pn, eh[k]);
                el[k] = fmaf(asc, pos ? pn : pp, el[k]);
            }
        }
        if (sb + 1 < kNsb) __syncthreads();
    }

    float best_u = -3.0e38f;
    int   best_r = V - 1;
    float best_lb = -3.0e38f;
    if (l16 < nv) {
        float* ub_row = ub_out + static_cast<size_t>(l16) * V;
        const int rbase = row0 + wave * 16 + 8 * hi;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int r = rbase + k;
            if (r < V) {
                const float uv = u[k];
                const float ubv = uv + eh[k];
                const float lbv = uv - el[k];
                ub_row[r] = ubv;
                if (uv > best_u || (uv == best_u && r < best_r)) {
                    best_u = uv;
                    best_r = r;
                }
                if (lbv > best_lb) best_lb = lbv;
            }
        }
    }
    s_bu[wave][hi][l16] = best_u;
    s_br[wave][hi][l16] = best_r;
    s_blb[wave][hi][l16] = best_lb;
    __syncthreads();

    if (tid < nv) {
        const int tok = tid;
        float bu = -3.0e38f;
        int br = V - 1;
        float blb = -3.0e38f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float uv = s_bu[w][h][tok];
                const int rv = s_br[w][h][tok];
                const float lv = s_blb[w][h][tok];
                if (uv > bu || (uv == bu && rv < br)) { bu = uv; br = rv; }
                if (lv > blb) blb = lv;
            }
        }
        const unsigned long long pack =
            (static_cast<unsigned long long>(float_to_ordered_u32(bu)) << 32) |
            static_cast<unsigned long long>(static_cast<uint32_t>((V - 1) - br));
        atomicMax(&seed_pack[tok], pack);
        atomicMax(&max_lb[tok], float_to_ordered_u32(blb));
    }
#else
    (void)hi_nibbles; (void)ep; (void)xq1; (void)xq2; (void)xs; (void)p_pos; (void)p_neg;
    (void)V; (void)nv; (void)ub_out; (void)seed_pack; (void)max_lb;
#endif
}

// Stage 1.5: Exact S8_K dot on Stage-1 seed winner to set certified threshold.
__global__ void __launch_bounds__(64) k_r97_bp_seed_exact(
    const uint8_t* __restrict__ wire_s8k, const int8_t* __restrict__ qp, const float* __restrict__ ep,
    const float* __restrict__ x, const unsigned long long* __restrict__ seed_pack,
    const unsigned int* __restrict__ max_lb, int N, int V, float* __restrict__ thresh) {
    __shared__ float s_part[2];
    const int tok = blockIdx.x;
    if (tok >= N) return;
    const int part = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = (V - 1) - static_cast<int>(static_cast<uint32_t>(seed_pack[tok] & 0xFFFFFFFFull));
    const float hacc = exact_s8_half_dot(wire_s8k, qp, ep, r, x + static_cast<size_t>(tok) * kK, part, lane);
    if (lane == 0) s_part[part] = hacc;
    __syncthreads();
    if (threadIdx.x == 0) {
        const float ex = s_part[0] + s_part[1];
        const float lb = ordered_u32_to_float(max_lb[tok]);
        const float best = fmaxf(ex, lb);
        const float guard = 1e-4f * fabsf(best) + 1e-4f;
        thresh[tok] = best - guard;
    }
}

// Stage 2a: Compact survivor rows with ub[t][r] >= thresh[t] into surv_idx[t][0..cnt-1].
__global__ void __launch_bounds__(256) k_r97_bp_filter(
    const float* __restrict__ ub, const float* __restrict__ thresh, int V,
    int* __restrict__ surv_idx, int* __restrict__ surv_cnt) {
    const int tok = blockIdx.y;
    const int r = blockIdx.x * 256 + threadIdx.x;
    const float th = thresh[tok];
    const bool keep = (r < V) && (ub[static_cast<size_t>(tok) * V + r] >= th);
    const unsigned int mask = static_cast<unsigned int>(__ballot_sync(0xFFFFFFFFu, keep));
    if (mask == 0u) return;
    const int lane = threadIdx.x & 31;
    const int n_warp = __popc(mask);
    int base = 0;
    if (lane == 0) base = atomicAdd(&surv_cnt[tok], n_warp);
    base = __shfl_sync(0xFFFFFFFFu, base, 0);
    if (keep) {
        const int off = __popc(mask & ((1u << lane) - 1u));
        const int pos = base + off;
        if (pos < kMaxSurv) surv_idx[static_cast<size_t>(tok) * kMaxSurv + pos] = r;
    }
}

// Stage 2b: Fixed-grid exact S8_K evaluation over survivors (constant grid -> HIP-Graph safe!).
__global__ void __launch_bounds__(128) k_r97_bp_stage2_exact(
    const uint8_t* __restrict__ wire_s8k, const int8_t* __restrict__ qp, const float* __restrict__ ep,
    const float* __restrict__ x, const int* __restrict__ surv_idx, const int* __restrict__ surv_cnt,
    const unsigned long long* __restrict__ seed_pack, int V,
    float* __restrict__ part_v, int* __restrict__ part_i, unsigned int* __restrict__ part_ctr,
    int* __restrict__ argmax_out) {
    const int tok = blockIdx.y;
    const int b = blockIdx.x;
    const int nb = gridDim.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int rslot = warp >> 1;
    const int part = warp & 1;

    const int raw_cnt = surv_cnt[tok];
    const bool overflow = (raw_cnt > kMaxSurv);
    const int total = overflow ? V : raw_cnt;
    const int* sidx = surv_idx + static_cast<size_t>(tok) * kMaxSurv;
    const float* x_tok = x + static_cast<size_t>(tok) * kK;

    __shared__ float s_part[2][2];
    __shared__ float s_bv[2];
    __shared__ int s_bi[2];
    __shared__ bool s_last;

    float best_v = -3.402823466e+38f;
    int best_i = 0;

    const int stride = nb * 2;
    for (int base = b * 2; base < total; base += stride) {
        const int idx = base + rslot;
        const bool active = (idx < total);
        const int r = active ? (overflow ? idx : sidx[idx]) : 0;
        if (active) {
            const float hacc = exact_s8_half_dot(wire_s8k, qp, ep, r, x_tok, part, lane);
            if (lane == 0) s_part[rslot][part] = hacc;
        }
        __syncthreads();
        if (active && part == 0 && lane == 0) {
            const float val = s_part[rslot][0] + s_part[rslot][1];
            if (val > best_v || (val == best_v && r < best_i)) {
                best_v = val;
                best_i = r;
            }
        }
        __syncthreads();
    }

    if (part == 0 && lane == 0) {
        s_bv[rslot] = best_v;
        s_bi[rslot] = best_i;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float bv = s_bv[0];
        int bi = s_bi[0];
        if (s_bv[1] > bv || (s_bv[1] == bv && s_bi[1] < bi)) {
            bv = s_bv[1];
            bi = s_bi[1];
        }
        part_v[tok * kStage2Blocks + b] = bv;
        part_i[tok * kStage2Blocks + b] = bi;
        __threadfence();
        s_last = (atomicAdd(&part_ctr[tok], 1u) == static_cast<unsigned int>(nb - 1));
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();

    if (threadIdx.x < 32) {
        float bv = -3.402823466e+38f;
        int bi = (V - 1) - static_cast<int>(static_cast<uint32_t>(seed_pack[tok] & 0xFFFFFFFFull));
        for (int k = threadIdx.x; k < nb; k += 32) {
            const float ov = static_cast<const volatile float*>(part_v)[tok * kStage2Blocks + k];
            const int oi = static_cast<const volatile int*>(part_i)[tok * kStage2Blocks + k];
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (threadIdx.x == 0) {
            argmax_out[tok] = bi;
            part_ctr[tok] = 0u;
        }
    }
}

// ---- Draft Head Top-16 reusing resident BwVheadBitplane (for HIP DFlash2, 0 MiB extra head VRAM!) ----
constexpr int kDraftScanBlocks = 128;

__global__ void __launch_bounds__(256) k_r97_bp_draft_quant(
    const float* __restrict__ x_rot, int ndraft,
    int8_t* __restrict__ xq1, float* __restrict__ xs) {
    const int tok = blockIdx.x;
    if (tok >= ndraft) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float* xt = x_rot + static_cast<size_t>(tok) * kK;
    for (int g = warp; g < kGroups; g += 8) {
        const float2 v = *reinterpret_cast<const float2*>(xt + g * 64 + lane * 2);
        float am = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, o));
        const float inv = am > 0.0f ? 127.0f / am : 0.0f;
        const float r0 = rintf(v.x * inv), r1 = rintf(v.y * inv);
        const uint32_t h1 = (static_cast<uint32_t>(static_cast<int>(r0)) & 0xFFu) |
                            ((static_cast<uint32_t>(static_cast<int>(r1)) & 0xFFu) << 8);
        *reinterpret_cast<uint16_t*>(xq1 + static_cast<size_t>(tok) * kK + g * 64 + lane * 2) = static_cast<uint16_t>(h1);
        if (lane == 0) xs[tok * kGroups + g] = 16.0f * (am * (1.0f / 127.0f));
    }
}

// Persistent 128-CTA 4-bit WMMA draft scan -> top-2 per CTA per token (256 candidates/tok) -> exact merge top-16
__global__ void __launch_bounds__(128) k_r97_bp_draft_scan_tc(
    const uint8_t* __restrict__ hi_nibbles, const float* __restrict__ ep,
    const int8_t* __restrict__ xq1, const float* __restrict__ xs,
    int V, int nv,
    float* __restrict__ cand_v, int* __restrict__ cand_i) {
#if R9700_VH_HAS_WMMA
    __shared__ __align__(8) uint8_t s_hi[64][kHiRowPad];
    __shared__ float s_ep[64][4];
    __shared__ __align__(8) int8_t s_x1[16][kActRowPad];
    __shared__ float s_xs[16][4];
    __shared__ float s_tv[4][2][16];
    __shared__ int   s_ti[4][2][16];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi  = lane >> 4;
    const int ntiles = (V + 63) / 64;

    float top_v[2] = {-3.0e38f, -3.0e38f};
    int   top_i[2] = {0, 0};

    for (int i = tid; i < 16 * 32; i += 128) {
        const int xt = i >> 5;
        const int c8 = i & 31;
        if (xt >= nv) *reinterpret_cast<uint2*>(&s_x1[xt][c8 * 8]) = make_uint2(0u, 0u);
    }

    for (int tile = static_cast<int>(blockIdx.x); tile < ntiles; tile += kDraftScanBlocks) {
        const int row0 = tile * 64;
        const int lim = min(64, V - row0);
        float u[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        for (int sb = 0; sb < kNsb; ++sb) {
            for (int i = tid; i < lim * 16; i += 128) {
                const int r = i >> 4;
                const int c8 = i & 15;
                *reinterpret_cast<uint2*>(&s_hi[r][c8 * 8]) =
                    *reinterpret_cast<const uint2*>(hi_nibbles + static_cast<size_t>(row0 + r) * 1024 + sb * 128 + c8 * 8);
            }
            for (int i = tid; i < nv * 32; i += 128) {
                const int xt = i >> 5;
                const int c8 = i & 31;
                *reinterpret_cast<uint2*>(&s_x1[xt][c8 * 8]) =
                    *reinterpret_cast<const uint2*>(xq1 + static_cast<size_t>(xt) * kK + sb * 256 + c8 * 8);
            }
            if (tid < lim) {
                *reinterpret_cast<float4*>(&s_ep[tid][0]) =
                    *reinterpret_cast<const float4*>(ep + static_cast<size_t>(row0 + tid) * kGroups + sb * 4);
            } else if (tid < 64) {
                *reinterpret_cast<float4*>(&s_ep[tid][0]) = make_float4(0.f, 0.f, 0.f, 0.f);
            }
            if (tid < 64) {
                const int xt = tid >> 2;
                const int g = tid & 3;
                s_xs[xt][g] = (xt < nv) ? xs[xt * kGroups + sb * 4 + g] : 0.0f;
            }
            __syncthreads();

            const int wrow_base = wave * 16;
            const int a_row_l = wrow_base + l16;
            const uint8_t* pA = &s_hi[a_row_l < lim ? a_row_l : 0][0];
#pragma unroll 1
            for (int g = 0; g < 4; ++g) {
                const int goff = g * 64 + hi * 8;
                const int hoff = g * 32 + hi * 4;
                vh_i32x8_t d0 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const uint32_t w0 = vhead_u16_to_s8x4(*reinterpret_cast<const uint16_t*>(pA + hoff + sub * 8));
                    const uint32_t w1 = vhead_u16_to_s8x4(*reinterpret_cast<const uint16_t*>(pA + hoff + sub * 8 + 2));
                    const int2 b1v = *reinterpret_cast<const int2*>(&s_x1[l16][goff + sub * 16]);
                    d0 = vh_wmma_s8(vh_i8x8_t{static_cast<int>(w0), static_cast<int>(w1)}, vh_i8x8_t{b1v.x, b1v.y}, d0);
                }
                const float c_xs = s_xs[l16][g];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    u[k] = fmaf(s_ep[wrow_base + 8 * hi + k][g] * c_xs, static_cast<float>(d0[k]), u[k]);
                }
            }
            __syncthreads();
        }
        if (l16 < nv) {
            const int rbase = row0 + wave * 16 + 8 * hi;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int r = rbase + k;
                if (r < V) {
                    const float uv = u[k];
                    if (uv > top_v[0]) {
                        top_v[1] = top_v[0]; top_i[1] = top_i[0];
                        top_v[0] = uv; top_i[0] = r;
                    } else if (uv > top_v[1]) {
                        top_v[1] = uv; top_i[1] = r;
                    }
                }
            }
        }
    }
    s_tv[wave][hi][l16] = top_v[0];
    s_ti[wave][hi][l16] = top_i[0];
    __syncthreads();
    if (tid < nv) {
        const int tok = tid;
        float b0 = -3.0e38f, b1 = -3.0e38f;
        int i0 = 0, i1 = 0;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float v = s_tv[w][h][tok];
                const int id = s_ti[w][h][tok];
                if (v > b0) { b1 = b0; i1 = i0; b0 = v; i0 = id; }
                else if (v > b1) { b1 = v; i1 = id; }
            }
        }
        const int base = tok * (kDraftScanBlocks * 2) + static_cast<int>(blockIdx.x) * 2;
        cand_v[base + 0] = b0; cand_i[base + 0] = i0;
        cand_v[base + 1] = b1; cand_i[base + 1] = i1;
    }
#else
    (void)hi_nibbles; (void)ep; (void)xq1; (void)xs; (void)V; (void)nv; (void)cand_v; (void)cand_i;
#endif
}

__global__ void __launch_bounds__(256) k_r97_bp_draft_merge_exact(
    const uint8_t* __restrict__ wire_s8k, const int8_t* __restrict__ qp, const float* __restrict__ ep,
    const float* __restrict__ x_rot, const float* __restrict__ cand_v, const int* __restrict__ cand_i,
    int nv, float* __restrict__ out_val, int32_t* __restrict__ out_tok) {
    const int tok = blockIdx.x;
    if (tok >= nv) return;
    const int tid = threadIdx.x;
    constexpr int kNC = kDraftScanBlocks * 2;  // 256
    __shared__ float s_v[kNC];
    __shared__ int   s_i[kNC];
    __shared__ int   s_top32[32];
    __shared__ float s_exv[32];

    s_v[tid] = cand_v[tok * kNC + tid];
    s_i[tid] = cand_i[tok * kNC + tid];
    __syncthreads();

    if (tid == 0) {
        for (int k = 0; k < 32; ++k) {
            int best = k;
            float bv = s_v[k];
            for (int j = k + 1; j < kNC; ++j) {
                if (s_v[j] > bv) { bv = s_v[j]; best = j; }
            }
            const float tv = s_v[k]; s_v[k] = s_v[best]; s_v[best] = tv;
            const int ti = s_i[k]; s_i[k] = s_i[best]; s_i[best] = ti;
            s_top32[k] = s_i[k];
        }
    }
    __syncthreads();

    // Re-score top-32 with exact S8_K dot (8 waves = 4 rows per wave, 2 warps per row)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rslot = warp >> 1;  // 0..3
    const int part  = warp & 1;   // 0..1
    __shared__ float s_p[4][2];
    const float* xt = x_rot + static_cast<size_t>(tok) * kK;
    for (int base = 0; base < 32; base += 4) {
        const int idx = base + rslot;
        const int r = s_top32[idx];
        const float hacc = exact_s8_half_dot(wire_s8k, qp, ep, r, xt, part, lane);
        if (lane == 0) s_p[rslot][part] = hacc;
        __syncthreads();
        if (part == 0 && lane == 0) s_exv[idx] = s_p[rslot][0] + s_p[rslot][1];
        __syncthreads();
    }

    if (tid == 0) {
        for (int k = 0; k < 16; ++k) {
            int best = k;
            float bv = s_exv[k];
            int bi = s_top32[k];
            for (int j = k + 1; j < 32; ++j) {
                if (s_exv[j] > bv || (s_exv[j] == bv && s_top32[j] < bi)) {
                    bv = s_exv[j]; bi = s_top32[j]; best = j;
                }
            }
            s_exv[best] = s_exv[k]; s_top32[best] = s_top32[k];
            out_val[tok * 16 + k] = bv;
            out_tok[tok * 16 + k] = bi;
        }
    }
}

}  // namespace
#endif  // STRATA_USE_HIP

bool r9700_vhead_build(BwVheadBitplane& bp, const uint8_t* wire_s8k, const int8_t* qp, const float* ep,
                       int V, int K, uint64_t keep_free, int device, std::string& err) {
#if !defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    (void)bp; (void)wire_s8k; (void)qp; (void)ep; (void)V; (void)K; (void)keep_free; (void)device; (void)err;
    return true;
#else
    r9700_vhead_release(bp);
    if (!r9700::vhead_on(device) || K != kK || V <= 0 || (!wire_s8k && !qp)) return true;

    const size_t hi_bytes = static_cast<size_t>(V) * 1024u;
    const bool need_ep = (ep == nullptr);
    const size_t ep_bytes = need_ep ? (static_cast<size_t>(V) * kGroups * sizeof(float)) : 0u;
    const size_t need = hi_bytes + ep_bytes;
    const uint64_t freeb = q4_free_device_bytes(device, nullptr);
    if (need + keep_free > freeb) {
        std::fprintf(stderr, "r9700 vhead bitplane: skipped (need %.1f MiB + %.1f MiB reserve > %.1f MiB free)\n",
                     need / 1048576.0, keep_free / 1048576.0, freeb / 1048576.0);
        return true;
    }

    int prev = 0;
    cudaGetDevice(&prev);
    cudaSetDevice(device);

    uint8_t* d_hi = nullptr;
    float* d_ep_owned = nullptr;
    cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&d_hi), hi_bytes);
    if (e == cudaSuccess && need_ep) e = cudaMalloc(reinterpret_cast<void**>(&d_ep_owned), ep_bytes);
    if (e != cudaSuccess) {
        if (d_hi) cudaFree(d_hi);
        if (d_ep_owned) cudaFree(d_ep_owned);
        (void)cudaGetLastError();
        cudaSetDevice(prev);
        return true;
    }

    if (qp && ep) {
        k_r97_pack_qp_bitplane<<<static_cast<unsigned>(V), 256>>>(qp, V, d_hi);
    } else {
        k_r97_pack_s8k_bitplane<<<static_cast<unsigned>(V), 256>>>(wire_s8k, V, d_hi, d_ep_owned);
    }
    e = cudaDeviceSynchronize();
    cudaSetDevice(prev);
    if (e != cudaSuccess) {
        cudaFree(d_hi);
        if (d_ep_owned) cudaFree(d_ep_owned);
        err = std::string("r9700_vhead_build: ") + cudaGetErrorString(e);
        return false;
    }

    bp.hi_nibbles = d_hi;
    bp.group_scales = d_ep_owned;
    bp.ep_view = ep ? ep : d_ep_owned;
    bp.borrowed_ep = !need_ep;
    bp.wire_s8k = wire_s8k;
    bp.qp_view = qp;
    bp.V = V;
    bp.K = K;
    bp.bytes = need;
    std::fprintf(stderr, "r9700 vhead bitplane: built %.1f MiB lossless 4-bit upper plane (V=%d, K=%d)\n",
                 need / 1048576.0, V, K);
    return true;
#endif
}

void r9700_vhead_release(BwVheadBitplane& bp) {
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    if (bp.hi_nibbles) cudaFree(bp.hi_nibbles);
    if (bp.group_scales && !bp.borrowed_ep) cudaFree(bp.group_scales);
#endif
    bp = BwVheadBitplane{};
}

bool r9700_vhead_scratch_alloc(BwVheadScratch& sc, int max_n, int V, std::string& err) {
#if !defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    (void)sc; (void)max_n; (void)V; (void)err;
    return true;
#else
    r9700_vhead_scratch_free(sc);
    if (max_n <= 0 || V <= 0) return true;
    const int mn = std::min(std::max(max_n, 16), 16);
    auto al = [](size_t n) { return (n + 255u) & ~size_t(255u); };
    const size_t b_ub   = al(static_cast<size_t>(mn) * V * sizeof(float));
    const size_t b_sidx = al(static_cast<size_t>(mn) * kMaxSurv * sizeof(int));
    const size_t b_scnt = al(static_cast<size_t>(mn) * sizeof(int));
    const size_t b_p    = al(static_cast<size_t>(mn) * kGroups * sizeof(float));
    const size_t b_seed = al(static_cast<size_t>(mn) * sizeof(unsigned long long));
    const size_t b_u32  = al(static_cast<size_t>(mn) * sizeof(unsigned int));
    const size_t b_thr  = al(static_cast<size_t>(mn) * sizeof(float));
    const size_t b_pv   = al(static_cast<size_t>(mn) * kStage2Blocks * sizeof(float));
    const size_t b_pi   = al(static_cast<size_t>(mn) * kStage2Blocks * sizeof(int));
    const size_t b_xq   = al(static_cast<size_t>(mn) * kK * sizeof(int8_t));
    const size_t total  = b_ub + b_sidx + b_scnt + 3 * b_p + b_seed + 2 * b_u32 + b_thr + b_pv + b_pi + 2 * b_xq;

    void* ptr = nullptr;
    const cudaError_t e = cudaMalloc(&ptr, total);
    if (e != cudaSuccess) {
        err = std::string("r9700_vhead_scratch_alloc: ") + cudaGetErrorString(e);
        return false;
    }
    uint8_t* p = static_cast<uint8_t*>(ptr);
    auto take = [&](size_t sz) { uint8_t* r = p; p += sz; return r; };
    sc.arena     = ptr;
    sc.ub        = reinterpret_cast<float*>(take(b_ub));
    sc.surv_idx  = reinterpret_cast<int*>(take(b_sidx));
    sc.surv_cnt  = reinterpret_cast<int*>(take(b_scnt));
    sc.p_pos     = reinterpret_cast<float*>(take(b_p));
    sc.p_neg     = reinterpret_cast<float*>(take(b_p));
    sc.tc_xs     = reinterpret_cast<float*>(take(b_p));
    sc.seed_pack = reinterpret_cast<unsigned long long*>(take(b_seed));
    sc.max_lb    = reinterpret_cast<unsigned int*>(take(b_u32));
    sc.part_ctr  = reinterpret_cast<unsigned int*>(take(b_u32));
    sc.thresh    = reinterpret_cast<float*>(take(b_thr));
    sc.part_v    = reinterpret_cast<float*>(take(b_pv));
    sc.part_i    = reinterpret_cast<int*>(take(b_pi));
    sc.tc_xq1    = reinterpret_cast<int8_t*>(take(b_xq));
    sc.tc_xq2    = reinterpret_cast<int8_t*>(take(b_xq));
    sc.max_n     = mn;
    sc.V         = V;
    return true;
#endif
}

void r9700_vhead_scratch_free(BwVheadScratch& sc) {
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    if (sc.arena) cudaFree(sc.arena);
#endif
    sc = BwVheadScratch{};
}

void r9700_vhead_argmax(const BwVheadBitplane& bp, BwVheadScratch& sc, const float* x, int N,
                        int* d_argmax, cudaStream_t s) {
#if !defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    (void)bp; (void)sc; (void)x; (void)N; (void)d_argmax; (void)s;
#else
    if (!bp.valid() || !sc.arena || N <= 0) return;
    for (int off = 0; off < N; off += sc.max_n) {
        const int nv = std::min(sc.max_n, N - off);
        const float* xo = x + static_cast<size_t>(off) * kK;
        int* ao = d_argmax + off;

        k_r97_bp_prep_tc<<<static_cast<unsigned>(nv), 256, 0, s>>>(
            xo, nv, bp.V, sc.tc_xq1, sc.tc_xq2, sc.tc_xs, sc.p_pos, sc.p_neg,
            sc.seed_pack, sc.max_lb, sc.surv_cnt, sc.part_ctr);
        k_r97_bp_stage1_tc<<<static_cast<unsigned>((bp.V + 63) / 64), 128, 0, s>>>(
            bp.hi_nibbles, bp.ep_view, sc.tc_xq1, sc.tc_xq2, sc.tc_xs, sc.p_pos, sc.p_neg,
            bp.V, nv, sc.ub, sc.seed_pack, sc.max_lb);
        k_r97_bp_seed_exact<<<static_cast<unsigned>(nv), 64, 0, s>>>(
            bp.wire_s8k, bp.qp_view, bp.ep_view, xo, sc.seed_pack, sc.max_lb, nv, bp.V, sc.thresh);
        k_r97_bp_filter<<<dim3(static_cast<unsigned>((bp.V + 255) / 256), static_cast<unsigned>(nv)), 256, 0, s>>>(
            sc.ub, sc.thresh, bp.V, sc.surv_idx, sc.surv_cnt);
        k_r97_bp_stage2_exact<<<dim3(kStage2Blocks, static_cast<unsigned>(nv)), 128, 0, s>>>(
            bp.wire_s8k, bp.qp_view, bp.ep_view, xo, sc.surv_idx, sc.surv_cnt, sc.seed_pack,
            bp.V, sc.part_v, sc.part_i, sc.part_ctr, ao);
    }
#endif
}

void r9700_vhead_draft_topk16(const BwVheadBitplane& bp, BwVheadScratch& sc, const float* x_rot, int ndraft,
                              float* out_val, int32_t* out_tok, cudaStream_t s) {
#if !defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    (void)bp; (void)sc; (void)x_rot; (void)ndraft; (void)out_val; (void)out_tok; (void)s;
#else
    if (!bp.valid() || !sc.arena || ndraft <= 0) return;
    for (int off = 0; off < ndraft; off += sc.max_n) {
        const int nv = std::min(sc.max_n, ndraft - off);
        const float* xo = x_rot + static_cast<size_t>(off) * kK;
        k_r97_bp_draft_quant<<<static_cast<unsigned>(nv), 256, 0, s>>>(xo, nv, sc.tc_xq1, sc.tc_xs);
        k_r97_bp_draft_scan_tc<<<kDraftScanBlocks, 128, 0, s>>>(
            bp.hi_nibbles, bp.ep_view, sc.tc_xq1, sc.tc_xs, bp.V, nv, sc.ub, sc.surv_idx);
        k_r97_bp_draft_merge_exact<<<static_cast<unsigned>(nv), 256, 0, s>>>(
            bp.wire_s8k, bp.qp_view, bp.ep_view, xo, sc.ub, sc.surv_idx, nv,
            out_val + static_cast<size_t>(off) * 16, out_tok + static_cast<size_t>(off) * 16);
    }
#endif
}

}  // namespace strata::q4lite::gpu
