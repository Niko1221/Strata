// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// src/q4lite/q4_verify_r9700.cu - Radeon AI PRO R9700 (gfx1201, RDNA4 Wave32 INT8 WMMA 16x16x16)
// N=2..16 dense trunk & physical expert-deduplicated routed MoE verify kernels.
#include "q4_verify_r9700.hpp"
#include "q4_r9700.hpp"
#include "q4_moe.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <type_traits>

namespace strata::q4lite::gpu {

#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
namespace {

constexpr int kVerMaxN   = 16;
constexpr int kVerMaxK   = 8192;
constexpr int kVerMaxP   = 128;      // N <= 16, top_k <= 8
constexpr int kVerMaxExp = 256;
constexpr int kVerMaxNz  = 8;
constexpr int kVerMaxRow = 8192;
constexpr int kActRowPad = 264;      // 256B + 8B pad -> 8B aligned (uint2) AND 0 LDS bank conflicts for 16 lanes!

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
#define R9700_HAS_WMMA_GFX12 1
using r97_i8x8_t  = int __attribute__((ext_vector_type(2)));
using r97_i32x8_t = int __attribute__((ext_vector_type(8)));
__device__ __forceinline__ r97_i32x8_t r97_wmma_s8(r97_i8x8_t a, r97_i8x8_t b, r97_i32x8_t c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
}
#else
#define R9700_HAS_WMMA_GFX12 0
#endif

struct R9700VerifyWs {
    bool inited = false;
    int device = -1;
    int8_t* x1 = nullptr;         // [16][8192]
    int8_t* x2 = nullptr;         // [16][8192]
    int8_t* x3 = nullptr;         // [16][8192]
    float*  xs = nullptr;         // [16][128]
    int8_t* mx1 = nullptr;        // [128][2048]
    int8_t* mx2 = nullptr;        // [128][2048]
    int8_t* mx3 = nullptr;        // [128][2048]
    float*  mxs = nullptr;        // [128][32]
    float*  part = nullptr;       // [8][16][8192]
    int*    perm = nullptr;       // [128]
    int*    tile_e = nullptr;     // [256]
    int*    exp_start = nullptr;  // [256]
    int*    exp_cnt = nullptr;    // [256]
    int*    ntiles = nullptr;     // [1]
    void*   arena = nullptr;
};

std::mutex g_r97_mu;
R9700VerifyWs g_r97_ws[64];

__device__ __forceinline__ float ver_div255(uint32_t u) {
    return static_cast<float>(u) * (1.0f / 255.0f);
}

__device__ __forceinline__ uint16_t ver_ld16_u(const uint8_t* p) {
    return *reinterpret_cast<const uint16_t*>(p);
}

__device__ __forceinline__ uint32_t ver_ld32_u2(const uint8_t* p) {
    const uint32_t lo = *reinterpret_cast<const uint16_t*>(p);
    const uint32_t hi = *reinterpret_cast<const uint16_t*>(p + 2);
    return lo | (hi << 16);
}

__host__ __device__ __forceinline__ constexpr int ver_sb_bytes(int C) {
    return C == 1 ? 58 : C == 2 ? 70 : C == 3 ? 102 : C == 4 ? 134 : C == 5 ? 166 : C == 6 ? 198 : C == 7 ? 70 : 262;
}

__device__ __forceinline__ uint32_t ver_swar_sub4(uint32_t x, uint32_t y) {
    return ((x | 0x80808080u) - (y & 0x7F7F7F7Fu)) ^ ((x ^ ~y) & 0x80808080u);
}

template <int C>
struct VerSbStage {
    static constexpr int kB        = ver_sb_bytes(C);
    static constexpr int kN16      = (kB + 15 + 15) / 16;
    static constexpr int kStride16 = kN16 | 1;
    static constexpr int kRowBytes = kStride16 * 16;
    static constexpr int kBytes    = 64 * kRowBytes;
};

template <int C>
__device__ __forceinline__ void ver_stage_sb(uint8_t* stage, const uint8_t* wbase,
                                             int row0, int rows, int nsb, int sb, int tid) {
    constexpr int kB   = VerSbStage<C>::kB;
    constexpr int kN16 = VerSbStage<C>::kN16;
    constexpr int kStr = VerSbStage<C>::kStride16;
    const int nr = min(64, rows - row0);
    for (int i = tid; i < nr * kN16; i += 128) {
        const int r = i / kN16;
        const int w = i - r * kN16;
        const uint64_t ua = reinterpret_cast<uint64_t>(
            wbase + static_cast<size_t>(row0 + r) * nsb * kB + static_cast<size_t>(sb) * kB);
        if (w * 16 < static_cast<int>(ua & 15u) + kB) {
            *reinterpret_cast<uint4*>(stage + (r * kStr + w) * 16) =
                *reinterpret_cast<const uint4*>(reinterpret_cast<const void*>((ua & ~15ull) + 16u * w));
        }
    }
}

template <int C>
__device__ __forceinline__ const uint8_t* ver_stage_row(const uint8_t* stage, const uint8_t* wbase,
                                                        int gr, int r_local, int nsb, int sb) {
    constexpr int kB = VerSbStage<C>::kB;
    const uint64_t ua = reinterpret_cast<uint64_t>(
        wbase + static_cast<size_t>(gr) * nsb * kB + static_cast<size_t>(sb) * kB);
    return stage + r_local * VerSbStage<C>::kRowBytes + static_cast<int>(ua & 15u);
}

template <int C>
__device__ __forceinline__ uint32_t ver_decode4(const uint8_t* pl, int idx, const uint32_t* s_tab) {
    if constexpr (C == 8) {
        (void)s_tab;
        return ver_ld32_u2(pl + idx);
    } else if constexpr (C == 1) {
        const int k0 = idx / 5;
        const int o  = idx - 5 * k0;
        const int b0 = pl[k0];
        const int b1 = pl[k0 + 1];
        const uint64_t u0 = static_cast<uint64_t>(s_tab[2 * b0]) | (static_cast<uint64_t>(s_tab[2 * b0 + 1]) << 32);
        const uint64_t u1 = static_cast<uint64_t>(s_tab[2 * b1]) | (static_cast<uint64_t>(s_tab[2 * b1 + 1]) << 32);
        return static_cast<uint32_t>((u0 | (u1 << 40)) >> (8 * o));
    } else if constexpr (C == 2) {
        (void)s_tab;
        const uint32_t c0 = pl[idx >> 2];
        const uint32_t w = (c0 & 3u) | (((c0 >> 2) & 3u) << 8) |
                           (((c0 >> 4) & 3u) << 16) | (((c0 >> 6) & 3u) << 24);
        return ((w << 1) + 0x7D7D7D7Du) ^ 0x80808080u;   // 2q - 3
    } else if constexpr (C == 3) {
        (void)s_tab;
        const uint32_t c0 = pl[idx >> 2];
        const uint32_t hb = (static_cast<uint32_t>(pl[64 + (idx >> 3)]) >> (idx & 7)) & 0x0Fu;
        uint32_t w = (c0 & 3u) | (((c0 >> 2) & 3u) << 8) |
                     (((c0 >> 4) & 3u) << 16) | (((c0 >> 6) & 3u) << 24);
        w |= ((hb & 1u) << 2) | (((hb >> 1) & 1u) << 10) |
             (((hb >> 2) & 1u) << 18) | (((hb >> 3) & 1u) << 26);
        return ((w << 1) + 0x79797979u) ^ 0x80808080u;   // 2q - 7
    } else if constexpr (C == 4) {
        (void)s_tab;
        const uint32_t u16 = ver_ld16_u(pl + (idx >> 1));
        const uint32_t w = (u16 & 0x000Fu) | ((u16 & 0x00F0u) << 4) |
                           ((u16 & 0x0F00u) << 8) | ((u16 & 0xF000u) << 12);
        return ((w << 1) + 0x71717171u) ^ 0x80808080u;   // 2q - 15 (branchless, exact!)
    } else if constexpr (C == 5) {
        (void)s_tab;
        const uint32_t u16 = ver_ld16_u(pl + (idx >> 1));
        const uint32_t hb  = (static_cast<uint32_t>(pl[128 + (idx >> 3)]) >> (idx & 7)) & 0x0Fu;
        const uint32_t q0 = (u16 & 0x0Fu) | ((hb & 1u) << 4);
        const uint32_t q1 = ((u16 >> 4) & 0x0Fu) | (((hb >> 1) & 1u) << 4);
        const uint32_t q2 = ((u16 >> 8) & 0x0Fu) | (((hb >> 2) & 1u) << 4);
        const uint32_t q3 = ((u16 >> 12) & 0x0Fu) | (((hb >> 3) & 1u) << 4);
        const uint32_t w = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        return ((w << 1) + 0x61616161u) ^ 0x80808080u;   // 2q - 31
    } else if constexpr (C == 7) {
        const uint32_t v   = ver_ld16_u(pl + 2 * (idx >> 3));
        const uint32_t ci  = v & 0xFFu;
        const uint32_t sg  = v >> 8;
        const int half4    = (idx >> 2) & 1;
        const uint32_t mag = s_tab[ci * 2 + half4];
        const uint32_t s4  = half4 ? ((sg >> 4) & 15u) : (sg & 15u);
        const uint32_t neg = ((s4 * 0x00204081u) & 0x01010101u) * 255u;
        return ver_swar_sub4(mag ^ neg, neg);
    } else {
        (void)s_tab;
        // C == 6 (S6_K): low 4 bits in pl[0..127], high 2 bits in pl[128..191]
        const uint32_t u16 = ver_ld16_u(pl + (idx >> 1));
        const uint32_t hb  = pl[128 + (idx >> 2)];
        const uint32_t q0 = (u16 & 0x0Fu) | ((hb & 3u) << 4);
        const uint32_t q1 = ((u16 >> 4) & 0x0Fu) | (((hb >> 2) & 3u) << 4);
        const uint32_t q2 = ((u16 >> 8) & 0x0Fu) | (((hb >> 4) & 3u) << 4);
        const uint32_t q3 = ((u16 >> 12) & 0x0Fu) | (((hb >> 6) & 3u) << 4);
        const uint32_t w = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        return ((w << 1) + 0x41414141u) ^ 0x80808080u;   // 2q - 63
    }
}

// Per-64-group multi-slice INT8 activation quantizer (1 wave32 per 64-group, 8 waves/CTA).
template <int NS>
__global__ void __launch_bounds__(256) k_r97_ver_split_act(
    const float* __restrict__ x, size_t n_groups,
    int8_t* __restrict__ q1, int8_t* __restrict__ q2, int8_t* __restrict__ q3,
    float* __restrict__ sc_out) {
    const size_t gi = static_cast<size_t>(blockIdx.x) * 8u + (threadIdx.x >> 5);
    if (gi >= n_groups) return;
    const int lane = threadIdx.x & 31;
    const float2 v = *reinterpret_cast<const float2*>(x + gi * 64 + lane * 2);
    float am = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
    const float inv = am > 0.0f ? 127.0f / am : 0.0f;
    const float u0 = v.x * inv, u1 = v.y * inv;
    const float r0 = rintf(u0), r1 = rintf(u1);
    const uint32_t h1 = (static_cast<uint32_t>(static_cast<int>(r0)) & 0xFFu) |
                        ((static_cast<uint32_t>(static_cast<int>(r1)) & 0xFFu) << 8);
    *reinterpret_cast<uint16_t*>(q1 + gi * 64 + lane * 2) = static_cast<uint16_t>(h1);
    if constexpr (NS >= 2) {
        const float e0 = (u0 - r0) * 254.0f, e1 = (u1 - r1) * 254.0f;
        const float d0 = rintf(e0), d1 = rintf(e1);
        const uint32_t h2 = (static_cast<uint32_t>(static_cast<int>(d0)) & 0xFFu) |
                            ((static_cast<uint32_t>(static_cast<int>(d1)) & 0xFFu) << 8);
        *reinterpret_cast<uint16_t*>(q2 + gi * 64 + lane * 2) = static_cast<uint16_t>(h2);
        if constexpr (NS >= 3) {
            const float t0 = rintf((e0 - d0) * 254.0f), t1 = rintf((e1 - d1) * 254.0f);
            const uint32_t h3 = (static_cast<uint32_t>(static_cast<int>(t0)) & 0xFFu) |
                                ((static_cast<uint32_t>(static_cast<int>(t1)) & 0xFFu) << 8);
            *reinterpret_cast<uint16_t*>(q3 + gi * 64 + lane * 2) = static_cast<uint16_t>(h3);
        }
    }
    if (lane == 0) {
        if constexpr (NS == 1) sc_out[gi] = am * (1.0f / 127.0f);
        else if constexpr (NS == 2) sc_out[gi] = am * (1.0f / (127.0f * 254.0f));
        else sc_out[gi] = am * (1.0f / (127.0f * 254.0f * 254.0f));
    }
}

// =====================================================================================================================
// 1. Dense Trunk N=2..16 Verify Kernel (Packed S8_K qp/ep) using gfx1201 Wave32 16x16x16 INT8 WMMA
//    4 waves/CTA = 64 rows x 16 tokens in ONE single WMMA tile per wave (zero N>8 half split!)
// =====================================================================================================================
template <int NS>
__global__ void __launch_bounds__(128) k_r97_ver_dense_qp(
    const int8_t* __restrict__ qp, const float* __restrict__ ep,
    int rows, int K, int N,
    const int8_t* __restrict__ x1, const int8_t* __restrict__ x2, const int8_t* __restrict__ x3,
    const float* __restrict__ xs,
    float* __restrict__ out, int out_stride, size_t zstride) {
#if R9700_HAS_WMMA_GFX12
    __shared__ __align__(8) int8_t s_w[64][kActRowPad];
    __shared__ float s_ep[64][4];
    __shared__ __align__(8) int8_t s_x1[16][kActRowPad];
    __shared__ __align__(8) int8_t s_x2[NS >= 2 ? 16 : 1][kActRowPad];
    __shared__ __align__(8) int8_t s_x3[NS >= 3 ? 16 : 1][kActRowPad];
    __shared__ float s_xs[16][4];

    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int row0 = static_cast<int>(blockIdx.x) * 64;
    const int nr   = min(64, rows - row0);
    const int nsb  = K >> 8;
    const int ngr  = K >> 6;
    const int per_sb = nsb / static_cast<int>(gridDim.z);
    const int sb0  = static_cast<int>(blockIdx.z) * per_sb;
    const int sb1  = sb0 + per_sb;

    for (int i = tid; i < 16 * 32; i += 128) {
        const int xt = i >> 5;
        const int c8 = i & 31;
        if (xt >= N) {
            *reinterpret_cast<uint2*>(&s_x1[xt][c8 * 8]) = make_uint2(0u, 0u);
            if constexpr (NS >= 2) *reinterpret_cast<uint2*>(&s_x2[xt][c8 * 8]) = make_uint2(0u, 0u);
            if constexpr (NS >= 3) *reinterpret_cast<uint2*>(&s_x3[xt][c8 * 8]) = make_uint2(0u, 0u);
        }
    }

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int sb = sb0; sb < sb1; ++sb) {
        for (int i = tid; i < nr * 32; i += 128) {
            const int r = i >> 5;
            const int c8 = i & 31;
            *reinterpret_cast<uint2*>(&s_w[r][c8 * 8]) =
                *reinterpret_cast<const uint2*>(qp + static_cast<size_t>(row0 + r) * K + static_cast<size_t>(sb) * 256 + c8 * 8);
        }
        for (int i = tid; i < N * 32; i += 128) {
            const int xt = i >> 5;
            const int c8 = i & 31;
            const size_t xo = static_cast<size_t>(xt) * K + static_cast<size_t>(sb) * 256 + c8 * 8;
            *reinterpret_cast<uint2*>(&s_x1[xt][c8 * 8]) = *reinterpret_cast<const uint2*>(x1 + xo);
            if constexpr (NS >= 2) *reinterpret_cast<uint2*>(&s_x2[xt][c8 * 8]) = *reinterpret_cast<const uint2*>(x2 + xo);
            if constexpr (NS >= 3) *reinterpret_cast<uint2*>(&s_x3[xt][c8 * 8]) = *reinterpret_cast<const uint2*>(x3 + xo);
        }
        if (tid < nr) {
            *reinterpret_cast<float4*>(&s_ep[tid][0]) =
                *reinterpret_cast<const float4*>(ep + static_cast<size_t>(row0 + tid) * ngr + sb * 4);
        } else if (tid < 64) {
            *reinterpret_cast<float4*>(&s_ep[tid][0]) = make_float4(0.f, 0.f, 0.f, 0.f);
        }
        if (tid < 64) {
            const int xt = tid >> 2;
            const int g  = tid & 3;
            s_xs[xt][g] = (xt < N) ? xs[static_cast<size_t>(xt) * ngr + sb * 4 + g] : 0.0f;
        }
        __syncthreads();

        const int wrow_base = wave * 16;
        const int a_row = wrow_base + l16;
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int goff = g * 64 + hi * 8;
            r97_i32x8_t d0 = {0, 0, 0, 0, 0, 0, 0, 0};
            r97_i32x8_t d1 = {0, 0, 0, 0, 0, 0, 0, 0};
            r97_i32x8_t d2 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int ko = goff + sub * 16;
                const int2 av = *reinterpret_cast<const int2*>(&s_w[a_row][ko]);
                const r97_i8x8_t a = {av.x, av.y};
                const int2 b1v = *reinterpret_cast<const int2*>(&s_x1[l16][ko]);
                d0 = r97_wmma_s8(a, r97_i8x8_t{b1v.x, b1v.y}, d0);
                if constexpr (NS >= 2) {
                    const int2 b2v = *reinterpret_cast<const int2*>(&s_x2[l16][ko]);
                    d1 = r97_wmma_s8(a, r97_i8x8_t{b2v.x, b2v.y}, d1);
                }
                if constexpr (NS >= 3) {
                    const int2 b3v = *reinterpret_cast<const int2*>(&s_x3[l16][ko]);
                    d2 = r97_wmma_s8(a, r97_i8x8_t{b3v.x, b3v.y}, d2);
                }
            }
            const float xd = s_xs[l16][g];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                float f = static_cast<float>(d0[k]);
                if constexpr (NS >= 2) f = fmaf(254.0f, f, static_cast<float>(d1[k]));
                if constexpr (NS >= 3) f = fmaf(254.0f, f, static_cast<float>(d2[k]));
                acc[k] = fmaf(s_ep[wrow_base + 8 * hi + k][g] * xd, f, acc[k]);
            }
        }
        if (sb + 1 < sb1) __syncthreads();
    }

    if (l16 < N) {
        float* dst = out + static_cast<size_t>(blockIdx.z) * zstride + static_cast<size_t>(l16) * out_stride;
        const int rbase = row0 + wave * 16 + 8 * hi;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int r = rbase + k;
            if (r < rows) dst[r] = acc[k];
        }
    }
#else
    (void)qp; (void)ep; (void)rows; (void)K; (void)N;
    (void)x1; (void)x2; (void)x3; (void)xs; (void)out; (void)out_stride; (void)zstride;
#endif
}

// =====================================================================================================================
// 2. Dense Trunk N=2..16 Verify Kernel (Wire S8_K / S6_K / S5_K / S4_K / S3_K)
// =====================================================================================================================
template <int C, int NS>
__global__ void __launch_bounds__(128) k_r97_ver_dense_wire(
    const uint8_t* __restrict__ W,
    int rows, int K, int N,
    const int8_t* __restrict__ x1, const int8_t* __restrict__ x2, const int8_t* __restrict__ x3,
    const float* __restrict__ xs,
    float* __restrict__ out, int out_stride, size_t zstride) {
#if R9700_HAS_WMMA_GFX12
    __shared__ __align__(16) uint8_t s_w[VerSbStage<C>::kBytes];
    __shared__ __align__(8) int8_t s_x1[16][kActRowPad];
    __shared__ __align__(8) int8_t s_x2[NS >= 2 ? 16 : 1][kActRowPad];
    __shared__ __align__(8) int8_t s_x3[NS >= 3 ? 16 : 1][kActRowPad];
    __shared__ float s_xs[16][4];
    __shared__ float s_ep[64][4];

    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int row0 = static_cast<int>(blockIdx.x) * 64;
    const int wrow_base = wave * 16;
    const int a_row_l = wrow_base + l16;
    const int a_row   = row0 + a_row_l;
    const bool okA    = (a_row < rows);
    const int grA     = okA ? a_row : row0;
    const int rlA     = okA ? a_row_l : 0;

    constexpr float kHalf = (C == 1 || C == 7 || C == 8) ? 1.0f : 0.5f;
    const int nsb = K >> 8;
    const int ngr = K >> 6;
    const int per_sb = nsb / static_cast<int>(gridDim.z);
    const int sb0 = static_cast<int>(blockIdx.z) * per_sb;
    const int sb1 = sb0 + per_sb;

    for (int i = tid; i < 16 * 32; i += 128) {
        const int xt = i >> 5;
        const int c8 = i & 31;
        if (xt >= N) {
            *reinterpret_cast<uint2*>(&s_x1[xt][c8 * 8]) = make_uint2(0u, 0u);
            if constexpr (NS >= 2) *reinterpret_cast<uint2*>(&s_x2[xt][c8 * 8]) = make_uint2(0u, 0u);
            if constexpr (NS >= 3) *reinterpret_cast<uint2*>(&s_x3[xt][c8 * 8]) = make_uint2(0u, 0u);
        }
    }

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int sb = sb0; sb < sb1; ++sb) {
        ver_stage_sb<C>(s_w, W, row0, rows, nsb, sb, tid);
        for (int i = tid; i < N * 32; i += 128) {
            const int xt = i >> 5;
            const int c8 = i & 31;
            const size_t xo = static_cast<size_t>(xt) * K + static_cast<size_t>(sb) * 256 + c8 * 8;
            *reinterpret_cast<uint2*>(&s_x1[xt][c8 * 8]) = *reinterpret_cast<const uint2*>(x1 + xo);
            if constexpr (NS >= 2) *reinterpret_cast<uint2*>(&s_x2[xt][c8 * 8]) = *reinterpret_cast<const uint2*>(x2 + xo);
            if constexpr (NS >= 3) *reinterpret_cast<uint2*>(&s_x3[xt][c8 * 8]) = *reinterpret_cast<const uint2*>(x3 + xo);
        }
        if (tid < 64) {
            const int xt = tid >> 2;
            const int g  = tid & 3;
            s_xs[xt][g] = (xt < N) ? xs[static_cast<size_t>(xt) * ngr + sb * 4 + g] : 0.0f;
        }
        __syncthreads();

        const uint8_t* blk = ver_stage_row<C>(s_w, W, grA, rlA, nsb, sb);
        const float Dh = okA ? (__half2float(__ushort_as_half(ver_ld16_u(blk))) * kHalf) : 0.0f;
        if (hi == 0) {
#pragma unroll
            for (int g = 0; g < 4; ++g) s_ep[a_row_l][g] = okA ? (Dh * ver_div255(blk[2 + g])) : 0.0f;
        }
        __syncwarp();
        const uint8_t* pl = blk + 6;

#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int goff = g * 64 + hi * 8;
            r97_i32x8_t d0 = {0, 0, 0, 0, 0, 0, 0, 0};
            r97_i32x8_t d1 = {0, 0, 0, 0, 0, 0, 0, 0};
            r97_i32x8_t d2 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int ko = goff + sub * 16;
                const uint32_t w0 = ver_decode4<C>(pl, ko, nullptr);
                const uint32_t w1 = ver_decode4<C>(pl, ko + 4, nullptr);
                const r97_i8x8_t a = {static_cast<int>(w0), static_cast<int>(w1)};
                const int2 b1v = *reinterpret_cast<const int2*>(&s_x1[l16][ko]);
                d0 = r97_wmma_s8(a, r97_i8x8_t{b1v.x, b1v.y}, d0);
                if constexpr (NS >= 2) {
                    const int2 b2v = *reinterpret_cast<const int2*>(&s_x2[l16][ko]);
                    d1 = r97_wmma_s8(a, r97_i8x8_t{b2v.x, b2v.y}, d1);
                }
                if constexpr (NS >= 3) {
                    const int2 b3v = *reinterpret_cast<const int2*>(&s_x3[l16][ko]);
                    d2 = r97_wmma_s8(a, r97_i8x8_t{b3v.x, b3v.y}, d2);
                }
            }
            const float xd = s_xs[l16][g];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                float f = static_cast<float>(d0[k]);
                if constexpr (NS >= 2) f = fmaf(254.0f, f, static_cast<float>(d1[k]));
                if constexpr (NS >= 3) f = fmaf(254.0f, f, static_cast<float>(d2[k]));
                acc[k] = fmaf(s_ep[wrow_base + 8 * hi + k][g] * xd, f, acc[k]);
            }
        }
        if (sb + 1 < sb1) __syncthreads();
    }

    if (l16 < N) {
        float* dst = out + static_cast<size_t>(blockIdx.z) * zstride + static_cast<size_t>(l16) * out_stride;
        const int rbase = row0 + wave * 16 + 8 * hi;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int r = rbase + k;
            if (r < rows) dst[r] = acc[k];
        }
    }
#else
    (void)W; (void)rows; (void)K; (void)N;
    (void)x1; (void)x2; (void)x3; (void)xs; (void)out; (void)out_stride; (void)zstride;
#endif
}

__global__ void __launch_bounds__(256) k_r97_ver_sum_z(
    const float* __restrict__ part, int nz, size_t zstride,
    int N, int rows, float* __restrict__ out, int out_stride) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(N) * rows) return;
    const size_t t = i / rows;
    const size_t r = i - t * rows;
    float a = part[i];
    for (int z = 1; z < nz; ++z) a += part[z * zstride + i];
    out[t * out_stride + r] = a;
}

// =====================================================================================================================
// 3. Expert-Deduplicated N=2..16 Routed MoE Verify Kernels (P <= 128 pairs -> distinct active experts)
// =====================================================================================================================
__global__ void __launch_bounds__(256) k_r97_ver_route(
    const int* __restrict__ idx, int P, int n_exp,
    int* __restrict__ perm, int* __restrict__ tile_e,
    int* __restrict__ exp_start, int* __restrict__ exp_cnt,
    int* __restrict__ ntiles) {
    __shared__ int cnt[kVerMaxExp];
    __shared__ int off[kVerMaxExp];
    const int tid = threadIdx.x;
    if (tid < n_exp) { cnt[tid] = 0; off[tid] = 0; }
    __syncthreads();
    if (tid < P) {
        const int e = idx[tid];
        if (e >= 0 && e < n_exp) atomicAdd(&cnt[e], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int s = 0, nt = 0;
        for (int e = 0; e < n_exp; ++e) {
            const int c = cnt[e];
            exp_start[e] = s;
            exp_cnt[e] = c;
            off[e] = s;
            if (c > 0) tile_e[nt++] = e;
            s += c;
        }
        *ntiles = nt;
    }
    __syncthreads();
    if (tid < P) {
        const int e = idx[tid];
        if (e >= 0 && e < n_exp) {
            const int pos = atomicAdd(&off[e], 1);
            perm[pos] = tid;
        }
    }
}

template <int C, bool DN, int NS>
__global__ void __launch_bounds__(128) k_r97_ver_moe(
    const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc,
    int layer_base, const uint8_t* const* __restrict__ slab_ptrs,
    const int* __restrict__ perm, const int* __restrict__ tile_e,
    const int* __restrict__ exp_start, const int* __restrict__ exp_cnt,
    const int* __restrict__ ntiles,
    int top_k, int rows, int K, int I_moe,
    const int8_t* __restrict__ x1, const int8_t* __restrict__ x2, const int8_t* __restrict__ x3,
    const float* __restrict__ xs, float* __restrict__ out,
    const uint32_t* __restrict__ e8p) {
#if R9700_HAS_WMMA_GFX12
    const int tile = static_cast<int>(blockIdx.y);
    if (tile >= ntiles[0]) return;
    const int e = tile_e[tile];
    const ExpertDesc d = desc[layer_base + e];
    if ((DN ? d.dn_code : d.gu_code) != C) return;
    const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + e] : (sec4 + d.off);
    if (!slab) return;

    __shared__ __align__(16) uint8_t s_w[VerSbStage<C>::kBytes];
    __shared__ __align__(8) int8_t  s_x1[16][kActRowPad];
    __shared__ __align__(8) int8_t  s_x2[NS >= 2 ? 16 : 1][kActRowPad];
    __shared__ __align__(8) int8_t  s_x3[NS >= 3 ? 16 : 1][kActRowPad];
    __shared__ uint32_t s_tab[(C == 1 || C == 7) ? 512 : 1];
    __shared__ float s_xs[16][4];
    __shared__ float s_ep[64][4];
    __shared__ int s_pair[16];
    __shared__ int s_xrow[16];

    const int tid   = threadIdx.x;
    const int wave  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int first = exp_start[e];
    const int nt    = min(16, exp_cnt[e]);
    if (nt <= 0) return;

    if constexpr (C == 7) {
        for (int i = tid; i < 512; i += 128) s_tab[i] = e8p[i];
    } else if constexpr (C == 1) {
        (void)e8p;
        for (int b = tid; b < 256; b += 128) {
            uint32_t lo = 0, hi_t = 0;
            if (b < 243) {
                int x = b;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    lo |= static_cast<uint32_t>((x % 3 - 1) & 0xFF) << (8 * j);
                    x /= 3;
                }
                hi_t = static_cast<uint32_t>((x % 3 - 1) & 0xFF);
            }
            s_tab[2 * b] = lo;
            s_tab[2 * b + 1] = hi_t;
        }
    } else {
        (void)e8p;
    }

    if (tid < 16) {
        if (tid < nt) {
            const int p = perm[first + tid];
            s_pair[tid] = p;
            s_xrow[tid] = DN ? p : (p / top_k);
        } else {
            s_pair[tid] = -1;
            s_xrow[tid] = -1;
        }
    }
    for (int i = tid; i < 16 * 32; i += 128) {
        const int xt = i >> 5;
        const int c8 = i & 31;
        if (xt >= nt) {
            *reinterpret_cast<uint2*>(&s_x1[xt][c8 * 8]) = make_uint2(0u, 0u);
            if constexpr (NS >= 2) *reinterpret_cast<uint2*>(&s_x2[xt][c8 * 8]) = make_uint2(0u, 0u);
            if constexpr (NS >= 3) *reinterpret_cast<uint2*>(&s_x3[xt][c8 * 8]) = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    const int row0 = static_cast<int>(blockIdx.x) * 64;
    const int wrow_base = wave * 16;
    const int a_row_l = wrow_base + l16;
    const int a_row   = row0 + a_row_l;
    const bool okA    = (a_row < rows);
    const int grA     = okA ? a_row : row0;
    const int rlA     = okA ? a_row_l : 0;

    constexpr float kHalf = (C == 1 || C == 7 || C == 8) ? 1.0f : 0.5f;
    const int nsb = K >> 8;
    const int ngr = K >> 6;
    const uint8_t* wbase = slab + (DN ? d.dn_off : static_cast<size_t>(2 * I_moe));

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int sb = 0; sb < nsb; ++sb) {
        ver_stage_sb<C>(s_w, wbase, row0, rows, nsb, sb, tid);
        for (int i = tid; i < nt * 32; i += 128) {
            const int xt = i >> 5;
            const int c8 = i & 31;
            const int xr = s_xrow[xt];
            const size_t xo = static_cast<size_t>(xr) * K + static_cast<size_t>(sb) * 256 + c8 * 8;
            *reinterpret_cast<uint2*>(&s_x1[xt][c8 * 8]) = *reinterpret_cast<const uint2*>(x1 + xo);
            if constexpr (NS >= 2) *reinterpret_cast<uint2*>(&s_x2[xt][c8 * 8]) = *reinterpret_cast<const uint2*>(x2 + xo);
            if constexpr (NS >= 3) *reinterpret_cast<uint2*>(&s_x3[xt][c8 * 8]) = *reinterpret_cast<const uint2*>(x3 + xo);
        }
        if (tid < 64) {
            const int xt = tid >> 2;
            const int g  = tid & 3;
            const int xr = (xt < nt) ? s_xrow[xt] : -1;
            s_xs[xt][g] = (xr >= 0) ? xs[static_cast<size_t>(xr) * ngr + sb * 4 + g] : 0.0f;
        }
        __syncthreads();

        const uint8_t* blk = ver_stage_row<C>(s_w, wbase, grA, rlA, nsb, sb);
        const float Dh = okA ? (__half2float(__ushort_as_half(ver_ld16_u(blk))) * kHalf) : 0.0f;
        if (hi == 0) {
#pragma unroll
            for (int g = 0; g < 4; ++g) s_ep[a_row_l][g] = okA ? (Dh * ver_div255(blk[2 + g])) : 0.0f;
        }
        __syncwarp();
        const uint8_t* pl = blk + 6;

#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int goff = g * 64 + hi * 8;
            r97_i32x8_t d0 = {0, 0, 0, 0, 0, 0, 0, 0};
            r97_i32x8_t d1 = {0, 0, 0, 0, 0, 0, 0, 0};
            r97_i32x8_t d2 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int ko = goff + sub * 16;
                const uint32_t w0 = ver_decode4<C>(pl, ko, s_tab);
                const uint32_t w1 = ver_decode4<C>(pl, ko + 4, s_tab);
                const r97_i8x8_t a = {static_cast<int>(w0), static_cast<int>(w1)};
                const int2 b1v = *reinterpret_cast<const int2*>(&s_x1[l16][ko]);
                d0 = r97_wmma_s8(a, r97_i8x8_t{b1v.x, b1v.y}, d0);
                if constexpr (NS >= 2) {
                    const int2 b2v = *reinterpret_cast<const int2*>(&s_x2[l16][ko]);
                    d1 = r97_wmma_s8(a, r97_i8x8_t{b2v.x, b2v.y}, d1);
                }
                if constexpr (NS >= 3) {
                    const int2 b3v = *reinterpret_cast<const int2*>(&s_x3[l16][ko]);
                    d2 = r97_wmma_s8(a, r97_i8x8_t{b3v.x, b3v.y}, d2);
                }
            }
            const float xd = s_xs[l16][g];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                float f = static_cast<float>(d0[k]);
                if constexpr (NS >= 2) f = fmaf(254.0f, f, static_cast<float>(d1[k]));
                if constexpr (NS >= 3) f = fmaf(254.0f, f, static_cast<float>(d2[k]));
                acc[k] = fmaf(s_ep[wrow_base + 8 * hi + k][g] * xd, f, acc[k]);
            }
        }
        if (sb + 1 < nsb) __syncthreads();
    }

    if (l16 < nt) {
        const int pair = s_pair[l16];
        float* dst = out + static_cast<size_t>(pair) * rows;
        const int rbase = row0 + wave * 16 + 8 * hi;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int r = rbase + k;
            if (r < rows) dst[r] = acc[k];
        }
    }
#else
    (void)sec4; (void)desc; (void)layer_base; (void)slab_ptrs; (void)perm; (void)tile_e;
    (void)exp_start; (void)exp_cnt; (void)ntiles; (void)top_k; (void)rows; (void)K;
    (void)I_moe; (void)x1; (void)x2; (void)x3; (void)xs; (void)out; (void)e8p;
#endif
}

template <int NS>
void launch_split_act(const float* x, size_t n_groups, int8_t* q1, int8_t* q2, int8_t* q3, float* xs, cudaStream_t s) {
    const unsigned blocks = static_cast<unsigned>((n_groups + 7u) / 8u);
    k_r97_ver_split_act<NS><<<blocks, 256, 0, s>>>(x, n_groups, q1, q2, q3, xs);
}

template <int NS>
void launch_dense_qp_ns(const int8_t* qp, const float* ep, int rows, int K, int N,
                        const R9700VerifyWs& ws, float* dst, int stride, size_t zstride, int nz, cudaStream_t s) {
    const dim3 grid(static_cast<unsigned>((rows + 63) / 64), 1u, static_cast<unsigned>(nz));
    k_r97_ver_dense_qp<NS><<<grid, 128, 0, s>>>(qp, ep, rows, K, N, ws.x1, ws.x2, ws.x3, ws.xs, dst, stride, zstride);
}

template <int C, int NS>
void launch_dense_wire_ns(const uint8_t* W, int rows, int K, int N,
                          const R9700VerifyWs& ws, float* dst, int stride, size_t zstride, int nz, cudaStream_t s) {
    const dim3 grid(static_cast<unsigned>((rows + 63) / 64), 1u, static_cast<unsigned>(nz));
    k_r97_ver_dense_wire<C, NS><<<grid, 128, 0, s>>>(W, rows, K, N, ws.x1, ws.x2, ws.x3, ws.xs, dst, stride, zstride);
}

template <bool DN, int NS>
void launch_moe_codes(unsigned code_mask, const R9700VerifyWs& ws, const uint8_t* sec4, const ExpertDesc* desc,
                      int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int rows, int K, int I_moe,
                      const int8_t* x1, const int8_t* x2, const int8_t* x3, const float* xs, float* out,
                      const uint32_t* e8p, cudaStream_t s) {
    const dim3 grid(static_cast<unsigned>((rows + 63) / 64), static_cast<unsigned>(P));
    if (code_mask & (1u << 1))
        k_r97_ver_moe<1, DN, NS><<<grid, 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, ws.perm, ws.tile_e,
                                                      ws.exp_start, ws.exp_cnt, ws.ntiles, top_k, rows, K, I_moe, x1, x2, x3, xs, out, e8p);
    if (code_mask & (1u << 2))
        k_r97_ver_moe<2, DN, NS><<<grid, 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, ws.perm, ws.tile_e,
                                                      ws.exp_start, ws.exp_cnt, ws.ntiles, top_k, rows, K, I_moe, x1, x2, x3, xs, out, e8p);
    if (code_mask & (1u << 3))
        k_r97_ver_moe<3, DN, NS><<<grid, 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, ws.perm, ws.tile_e,
                                                      ws.exp_start, ws.exp_cnt, ws.ntiles, top_k, rows, K, I_moe, x1, x2, x3, xs, out, e8p);
    if (code_mask & (1u << 4))
        k_r97_ver_moe<4, DN, NS><<<grid, 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, ws.perm, ws.tile_e,
                                                      ws.exp_start, ws.exp_cnt, ws.ntiles, top_k, rows, K, I_moe, x1, x2, x3, xs, out, e8p);
    if (code_mask & (1u << 5))
        k_r97_ver_moe<5, DN, NS><<<grid, 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, ws.perm, ws.tile_e,
                                                      ws.exp_start, ws.exp_cnt, ws.ntiles, top_k, rows, K, I_moe, x1, x2, x3, xs, out, e8p);
    if (code_mask & (1u << 6))
        k_r97_ver_moe<6, DN, NS><<<grid, 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, ws.perm, ws.tile_e,
                                                      ws.exp_start, ws.exp_cnt, ws.ntiles, top_k, rows, K, I_moe, x1, x2, x3, xs, out, e8p);
    if (code_mask & (1u << 7))
        k_r97_ver_moe<7, DN, NS><<<grid, 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, ws.perm, ws.tile_e,
                                                      ws.exp_start, ws.exp_cnt, ws.ntiles, top_k, rows, K, I_moe, x1, x2, x3, xs, out, e8p);
    if (code_mask & (1u << 8))
        k_r97_ver_moe<8, DN, NS><<<grid, 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, ws.perm, ws.tile_e,
                                                      ws.exp_start, ws.exp_cnt, ws.ntiles, top_k, rows, K, I_moe, x1, x2, x3, xs, out, e8p);
}

}  // namespace
#endif  // STRATA_USE_HIP

bool r9700_verify_init(int device) {
#if !defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    (void)device;
    return false;
#else
    if (device < 0 || device >= 64) return false;
    if (!r9700::win_tc_on(device)) return false;
    std::lock_guard<std::mutex> lk(g_r97_mu);
    R9700VerifyWs& ws = g_r97_ws[device];
    if (ws.inited) return true;
    int prev = 0;
    cudaGetDevice(&prev);
    cudaSetDevice(device);

    auto al = [](size_t n) { return (n + 255u) & ~size_t(255u); };
    const size_t b_x    = al(static_cast<size_t>(kVerMaxN) * kVerMaxK);
    const size_t b_xs   = al(static_cast<size_t>(kVerMaxN) * (kVerMaxK >> 6) * sizeof(float));
    const size_t b_mx   = al(static_cast<size_t>(kVerMaxP) * 2048u);
    const size_t b_mxs  = al(static_cast<size_t>(kVerMaxP) * 32u * sizeof(float));
    const size_t b_part = al(static_cast<size_t>(kVerMaxNz) * kVerMaxN * kVerMaxRow * sizeof(float));
    const size_t b_int  = al(1024u * sizeof(int));
    const size_t total  = 3 * b_x + b_xs + 3 * b_mx + b_mxs + b_part + b_int;

    void* ptr = nullptr;
    if (cudaMalloc(&ptr, total) != cudaSuccess) {
        (void)cudaGetLastError();
        cudaSetDevice(prev);
        return false;
    }
    uint8_t* p = static_cast<uint8_t*>(ptr);
    auto take = [&](size_t sz) { uint8_t* r = p; p += sz; return r; };
    ws.arena     = ptr;
    ws.x1        = reinterpret_cast<int8_t*>(take(b_x));
    ws.x2        = reinterpret_cast<int8_t*>(take(b_x));
    ws.x3        = reinterpret_cast<int8_t*>(take(b_x));
    ws.xs        = reinterpret_cast<float*>(take(b_xs));
    ws.mx1       = reinterpret_cast<int8_t*>(take(b_mx));
    ws.mx2       = reinterpret_cast<int8_t*>(take(b_mx));
    ws.mx3       = reinterpret_cast<int8_t*>(take(b_mx));
    ws.mxs       = reinterpret_cast<float*>(take(b_mxs));
    ws.part      = reinterpret_cast<float*>(take(b_part));
    int* ib      = reinterpret_cast<int*>(take(b_int));
    ws.perm      = ib;
    ws.tile_e    = ib + 128;
    ws.exp_start = ib + 384;
    ws.exp_cnt   = ib + 640;
    ws.ntiles    = ib + 896;
    ws.device    = device;
    ws.inited    = true;
    cudaSetDevice(prev);
    return true;
#endif
}

void r9700_verify_release() {
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    std::lock_guard<std::mutex> lk(g_r97_mu);
    for (int d = 0; d < 64; ++d) {
        if (g_r97_ws[d].arena) {
            cudaFree(g_r97_ws[d].arena);
            g_r97_ws[d] = R9700VerifyWs{};
        }
    }
#endif
}

bool r9700_verify_dense_prequant(const float* x, int N, int K, int device, cudaStream_t s) {
#if !defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    (void)x; (void)N; (void)K; (void)device; (void)s;
    return false;
#else
    if (device < 0 || device >= 64) return false;
    if (N < r9700::win_tc_min_n(device) || N > kVerMaxN || K <= 0 || K > kVerMaxK || (K & 255) != 0) return false;
    if (!r9700::win_tc_on(device)) return false;
    const R9700VerifyWs& ws = g_r97_ws[device];
    if (!ws.inited) return false;
    const size_t n_groups = static_cast<size_t>(N) * static_cast<size_t>(K >> 6);
    const int ns = r9700::win_ns(device);
    if (ns >= 3) launch_split_act<3>(x, n_groups, ws.x1, ws.x2, ws.x3, ws.xs, s);
    else if (ns == 2) launch_split_act<2>(x, n_groups, ws.x1, ws.x2, ws.x3, ws.xs, s);
    else launch_split_act<1>(x, n_groups, ws.x1, ws.x2, ws.x3, ws.xs, s);
    return true;
#endif
}

bool r9700_verify_dense_use_x(const uint8_t* W, int code, int rows, int K,
                              const int8_t* qp, const float* ep,
                              int N, float* out, int out_stride,
                              int device, cudaStream_t s) {
#if !defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    (void)W; (void)code; (void)rows; (void)K; (void)qp; (void)ep;
    (void)N; (void)out; (void)out_stride; (void)device; (void)s;
    return false;
#else
    if (device < 0 || device >= 64) return false;
    if (N < r9700::win_tc_min_n(device) || N > kVerMaxN || rows <= 0 || K <= 0 || K > kVerMaxK || (K & 255) != 0) return false;
    if (!r9700::win_tc_on(device)) return false;
    const bool use_qp = (code == 8 && qp && ep);
    const bool use_wire = (!use_qp && W && (code == 8 || code == 6 || code == 5 || code == 4 || code == 3));
    if (!use_qp && !use_wire) return false;
    const R9700VerifyWs& ws = g_r97_ws[device];
    if (!ws.inited) return false;

    const int nsb = K >> 8;
    const int rblks = (rows + 63) / 64;
    const size_t part_cap = static_cast<size_t>(kVerMaxNz) * kVerMaxN * kVerMaxRow;
    const size_t zstride = static_cast<size_t>(N) * static_cast<size_t>(rows);
    int nz = 1;
    if (rblks < 128 && zstride > 0) {
        int want = (128 + rblks - 1) / rblks;
        if (want > 16) want = 16;
        for (int z = want; z >= 2; --z) {
            if ((nsb % z) == 0 && static_cast<size_t>(z) * zstride <= part_cap) {
                nz = z;
                break;
            }
        }
    }

    float* dst = (nz > 1) ? ws.part : out;
    const int dst_stride = (nz > 1) ? rows : out_stride;
    const int ns = r9700::win_ns(device);

    if (use_qp) {
        if (ns >= 3) launch_dense_qp_ns<3>(qp, ep, rows, K, N, ws, dst, dst_stride, zstride, nz, s);
        else if (ns == 2) launch_dense_qp_ns<2>(qp, ep, rows, K, N, ws, dst, dst_stride, zstride, nz, s);
        else launch_dense_qp_ns<1>(qp, ep, rows, K, N, ws, dst, dst_stride, zstride, nz, s);
    } else {
        auto run_wire = [&](auto code_tag) {
            constexpr int CC = decltype(code_tag)::value;
            if (ns >= 3) launch_dense_wire_ns<CC, 3>(W, rows, K, N, ws, dst, dst_stride, zstride, nz, s);
            else if (ns == 2) launch_dense_wire_ns<CC, 2>(W, rows, K, N, ws, dst, dst_stride, zstride, nz, s);
            else launch_dense_wire_ns<CC, 1>(W, rows, K, N, ws, dst, dst_stride, zstride, nz, s);
        };
        if (code == 8) run_wire(std::integral_constant<int, 8>{});
        else if (code == 6) run_wire(std::integral_constant<int, 6>{});
        else if (code == 5) run_wire(std::integral_constant<int, 5>{});
        else if (code == 4) run_wire(std::integral_constant<int, 4>{});
        else if (code == 3) run_wire(std::integral_constant<int, 3>{});
        else return false;
    }

    if (nz > 1) {
        const size_t tot = static_cast<size_t>(N) * rows;
        k_r97_ver_sum_z<<<static_cast<unsigned>((tot + 255u) / 256u), 256, 0, s>>>(ws.part, nz, zstride, N, rows, out, out_stride);
    }
    return true;
#endif
}

bool r9700_verify_dense(const uint8_t* W, int code, int rows, int K,
                        const int8_t* qp, const float* ep,
                        const float* x, int N, float* out, int out_stride,
                        int device, cudaStream_t s) {
#if !defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    (void)W; (void)code; (void)rows; (void)K; (void)qp; (void)ep;
    (void)x; (void)N; (void)out; (void)out_stride; (void)device; (void)s;
    return false;
#else
    if (!r9700_verify_dense_prequant(x, N, K, device, s)) return false;
    return r9700_verify_dense_use_x(W, code, rows, K, qp, ep, N, out, out_stride, device, s);
#endif
}

bool r9700_verify_moe(const uint8_t* sec4, const ExpertDesc* desc, int layer_base,
                      const uint8_t* const* slab_ptrs, const int* d_idx,
                      int N, int top_k, int n_exp, int D, int I_moe,
                      unsigned gu_code_mask, const float* d_xr,
                      float* d_gu, float* d_act, float* d_ye,
                      int device, cudaStream_t s,
                      unsigned dn_code_mask) {
#if !defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    (void)sec4; (void)desc; (void)layer_base; (void)slab_ptrs; (void)d_idx;
    (void)N; (void)top_k; (void)n_exp; (void)D; (void)I_moe; (void)gu_code_mask;
    (void)d_xr; (void)d_gu; (void)d_act; (void)d_ye; (void)device; (void)s; (void)dn_code_mask;
    return false;
#else
    if (device < 0 || device >= 64) return false;
    const int P = N * top_k;
    if (N < r9700::win_tc_min_n(device) || N > kVerMaxN || P > kVerMaxP || n_exp > kVerMaxExp || D > 2048 || I_moe > 2048) return false;
    if ((D & 255) != 0 || (I_moe & 255) != 0) return false;
    const unsigned dn_mask = (dn_code_mask != 0u) ? dn_code_mask : gu_code_mask;
    constexpr unsigned kCompactLowBit = (1u << 1) | (1u << 2) | (1u << 7);
    if ((N < 4 || r9700::exact_mode(device)) && ((gu_code_mask | dn_mask) & kCompactLowBit) != 0u) return false;
    constexpr unsigned kSupported = (1u << 1) | (1u << 2) | (1u << 3) | (1u << 4) | (1u << 5) | (1u << 6) | (1u << 7) | (1u << 8);
    if (gu_code_mask == 0u || ((gu_code_mask | dn_mask) & ~kSupported) != 0u) return false;
    if (!r9700::win_tc_on(device)) return false;
    const R9700VerifyWs& ws = g_r97_ws[device];
    if (!ws.inited) return false;
    const uint32_t* e8p = ((gu_code_mask | dn_mask) & (1u << 7)) ? moe_e8p_table_dev(device) : nullptr;
    if (((gu_code_mask | dn_mask) & (1u << 7)) && !e8p) return false;

    const int ns = r9700::win_ns(device);
    k_r97_ver_route<<<1, 256, 0, s>>>(d_idx, P, n_exp, ws.perm, ws.tile_e, ws.exp_start, ws.exp_cnt, ws.ntiles);

    const size_t gu_groups = static_cast<size_t>(N) * static_cast<size_t>(D >> 6);
    if (ns >= 3) {
        launch_split_act<3>(d_xr, gu_groups, ws.mx1, ws.mx2, ws.mx3, ws.mxs, s);
        launch_moe_codes<false, 3>(gu_code_mask, ws, sec4, desc, layer_base, slab_ptrs, P, top_k, 2 * I_moe, D, I_moe,
                                   ws.mx1, ws.mx2, ws.mx3, ws.mxs, d_gu, e8p, s);
    } else if (ns == 2) {
        launch_split_act<2>(d_xr, gu_groups, ws.mx1, ws.mx2, ws.mx3, ws.mxs, s);
        launch_moe_codes<false, 2>(gu_code_mask, ws, sec4, desc, layer_base, slab_ptrs, P, top_k, 2 * I_moe, D, I_moe,
                                   ws.mx1, ws.mx2, ws.mx3, ws.mxs, d_gu, e8p, s);
    } else {
        launch_split_act<1>(d_xr, gu_groups, ws.mx1, ws.mx2, ws.mx3, ws.mxs, s);
        launch_moe_codes<false, 1>(gu_code_mask, ws, sec4, desc, layer_base, slab_ptrs, P, top_k, 2 * I_moe, D, I_moe,
                                   ws.mx1, ws.mx2, ws.mx3, ws.mxs, d_gu, e8p, s);
    }

    moe_act(sec4, desc, layer_base, d_idx, d_gu, N, top_k, I_moe, 0.0f, false, d_act, false, s, slab_ptrs);

    const size_t dn_groups = static_cast<size_t>(P) * static_cast<size_t>(I_moe >> 6);
    if (ns >= 3) {
        launch_split_act<3>(d_act, dn_groups, ws.mx1, ws.mx2, ws.mx3, ws.mxs, s);
        launch_moe_codes<true, 3>(dn_mask, ws, sec4, desc, layer_base, slab_ptrs, P, top_k, D, I_moe, I_moe,
                                  ws.mx1, ws.mx2, ws.mx3, ws.mxs, d_ye, e8p, s);
    } else if (ns == 2) {
        launch_split_act<2>(d_act, dn_groups, ws.mx1, ws.mx2, ws.mx3, ws.mxs, s);
        launch_moe_codes<true, 2>(dn_mask, ws, sec4, desc, layer_base, slab_ptrs, P, top_k, D, I_moe, I_moe,
                                  ws.mx1, ws.mx2, ws.mx3, ws.mxs, d_ye, e8p, s);
    } else {
        launch_split_act<1>(d_act, dn_groups, ws.mx1, ws.mx2, ws.mx3, ws.mxs, s);
        launch_moe_codes<true, 1>(dn_mask, ws, sec4, desc, layer_base, slab_ptrs, P, top_k, D, I_moe, I_moe,
                                  ws.mx1, ws.mx2, ws.mx3, ws.mxs, d_ye, e8p, s);
    }
    return true;
#endif
}

}  // namespace strata::q4lite::gpu
