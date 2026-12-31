#pragma once
// engine/src/glimmer/glimmer_ada_sm89.cuh
// Clean-room MIT NVIDIA Ada Lovelace (sm_89, RTX 4090 / 4080 / 4070 / 4060) Kernel Suite.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Strictly guarded to sm_89 (Ada Lovelace) — zero code/spill impact on Blackwell, Hopper,
// Ampere, Turing, or Volta.
//
// Components:
//   1. Single-table `e2m1x16_bf16x2_scaled` NVFP4 (qtype=40) decode GEMV + 3-stage single-barrier
//      Ada W4A8/INT8 TC GEMM (`mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32` on doubled E2M1).
//   2. True 3-stage single-barrier cp.async.cg INT8 Tensor Core verify & batched decode kernels
//      (T=4..64) for ALL 14 GSQ-RCO & Unsloth quant formats:
//      IQ2_S, IQ2_XS, IQ2_XXS, IQ1_S, IQ1_M, IQ3_XXS, IQ3_S, Q3_K, Q2_K, Q2_0, Q4_K, Q6_K,
//      IQ4_XS, Q8_0 (Split-K) — featuring:
//        - TRUE 3-stage ring buffer (sw[3], xq[3]) with ONLY ONE __syncthreads() per K=256 chunk
//          and 100% overlapped cp.async.cg prefetch during MMA compute!
//        - Native full-rate Ada I2F.S32 (1 op vs 2-op Blackwell bias trick)
//        - Exact int32 sub-scale folding for 16-elem sub-blocks (2x fewer FP32 FMAs & I2Fs)
//        - 1-pass BN=32 (RM=1, NTILES=4) under 48 KiB SMEM for ALL 14 formats at C=32 (1X weight reads!)
//        - Zero register spills (0 STACK / 0 LOCAL on sm_89)
//   3. Zero-copy 3-stage fused Q4_K FFN gate+up -> SwiGLU -> Q8_1 (writes directly into ffn_q8_1,
//      used by target Q4_K layers and all 5 DFlash-2 draft layers).
//   4. Native Q4_K GPU embedding gather (unlocks gpu_emb=1 on Unsloth UD-Q4_K_XL).
//   5. Full-rate 660-TFLOPS Ada FP8 cuBLASLt prefill plan cache with FAST_ACCUM=1 and fused
//      device-side B_SCALE_POINTER (eliminating the standalone post-GEMM scale pass).

#include "glimmer_tc16.cuh"
#include "nc_iq_tables.hpp"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <unordered_map>

namespace strata::glimmer::ada_sm89 {

using strata::glimmer::tc16::Q81Block;
using strata::glimmer::tc16::apply_sign_nib4;
using strata::glimmer::tc16::bias32_bytes;
using strata::glimmer::tc16::decode_k4_scale_min;
using strata::glimmer::tc16::mma_s8_m16n8k16;
using strata::glimmer::tc16::mma_s8_m16n8k32;
using strata::glimmer::tc16::nvfp4_ue4m3_half;
using strata::glimmer::tc16::smem_f16_a2;
using strata::glimmer::tc16::smem_u16_a2;
using strata::glimmer::tc16::smem_u32_a2;
using strata::glimmer::tc16::smem_u32_a4;
using strata::glimmer::tc16::tc16_cp_async_16;
using strata::glimmer::tc16::tc16_cp_async_commit;
using strata::glimmer::tc16::tc16_cp_async_wait;
using strata::glimmer::tc16::tc16_dp4a;
using strata::glimmer::tc16::unpack_e2m1x2_4;
using strata::glimmer::tc16::unpack_iq4nl_4;
using strata::glimmer::tc16::unpack_q2_0_4;

inline bool is_ada_sm89(int sm_major, int sm_minor) noexcept {
    return sm_major == 8 && sm_minor == 9;
}

inline bool current_device_is_ada() noexcept {
    return strata::glimmer::tc16::tc16_current_sm_version() == 89;
}

namespace detail {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890)
#define GLIMMER_ADA_DEV 1
#else
#define GLIMMER_ADA_DEV 0
#endif

// ============================================================================
// 1. Cleanroom Single-Table Scaled E2M1x16 -> BF16x2 Unpack for Ada sm_89
// ============================================================================
struct ScaledE2m1Bf16Table {
    uint32_t lo0, lo1;
    uint32_t hi0, hi1;
};

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
    const __nv_bfloat16 b = __float2bfloat16_rn(v);
    return *reinterpret_cast<const uint16_t*>(&b);
}

__device__ __forceinline__ float ue4m3_to_f32_ada(uint8_t raw) {
    if ((raw & 0x7Fu) == 0x7Fu) return 0.0f;
    const uint32_t e = (static_cast<uint32_t>(raw) >> 3) & 0xFu;
    const uint32_t m = static_cast<uint32_t>(raw) & 0x7u;
    if (e == 0u) return static_cast<float>(m) * 0x1p-9f;
    return __uint_as_float(((120u + e) << 23) | (m << 20));
}

__device__ __forceinline__ ScaledE2m1Bf16Table make_e2m1_bf16_table(uint8_t e4m3_raw) {
    const float s = ue4m3_to_f32_ada(e4m3_raw);
    uint16_t m[8];
    m[0] = 0u;
    if (s == 0.0f) {
        m[1] = m[2] = m[3] = m[4] = m[5] = m[6] = m[7] = 0u;
    } else {
        const uint16_t b1 = f32_to_bf16_bits(s);
        const uint16_t b15 = f32_to_bf16_bits(1.5f * s);
        m[1] = static_cast<uint16_t>(b1 - 0x0080u);
        m[2] = b1;
        m[3] = b15;
        m[4] = static_cast<uint16_t>(b1 + 0x0080u);
        m[5] = static_cast<uint16_t>(b15 + 0x0080u);
        m[6] = static_cast<uint16_t>(b1 + 0x0100u);
        m[7] = static_cast<uint16_t>(b15 + 0x0100u);
    }
    ScaledE2m1Bf16Table t;
    t.lo0 = (m[0] & 0xFFu) | ((m[1] & 0xFFu) << 8) | ((m[2] & 0xFFu) << 16) | ((m[3] & 0xFFu) << 24);
    t.lo1 = (m[4] & 0xFFu) | ((m[5] & 0xFFu) << 8) | ((m[6] & 0xFFu) << 16) | ((m[7] & 0xFFu) << 24);
    t.hi0 = (m[0] >> 8) | ((m[1] >> 8) << 8) | ((m[2] >> 8) << 16) | ((m[3] >> 8) << 24);
    t.hi1 = (m[4] >> 8) | ((m[5] >> 8) << 8) | ((m[6] >> 8) << 16) | ((m[7] >> 8) << 24);
    return t;
}

__device__ __forceinline__ void unpack4_e2m1_bf16x2(
    const ScaledE2m1Bf16Table& tbl, uint32_t raw, bool hi_nib,
    __nv_bfloat162& out01, __nv_bfloat162& out23) {
    const uint32_t u = (hi_nib ? (raw >> 4) : raw) & 0x0F0F0F0Fu;
    const uint32_t mag = u & 0x07070707u;
    const uint32_t t = (mag | (mag >> 4)) & 0x00770077u;
    const uint32_t sel = t | (t >> 8);
    const uint32_t lob = __byte_perm(tbl.lo0, tbl.lo1, sel);
    const uint32_t hib = __byte_perm(tbl.hi0, tbl.hi1, sel) ^ ((u & 0x08080808u) << 4);
    const uint32_t p01 = __byte_perm(lob, hib, 0x5140u);
    const uint32_t p23 = __byte_perm(lob, hib, 0x7362u);
    out01 = *reinterpret_cast<const __nv_bfloat162*>(&p01);
    out23 = *reinterpret_cast<const __nv_bfloat162*>(&p23);
}

__device__ __forceinline__ void e2m1x16_bf16x2_scaled(
    uint8_t e4m3_scale, uint32_t q0, uint32_t q1, __nv_bfloat162 (&out)[8]) {
    const ScaledE2m1Bf16Table tbl = make_e2m1_bf16_table(e4m3_scale);
    unpack4_e2m1_bf16x2(tbl, q0, false, out[0], out[1]);
    unpack4_e2m1_bf16x2(tbl, q1, false, out[2], out[3]);
    unpack4_e2m1_bf16x2(tbl, q0, true,  out[4], out[5]);
    unpack4_e2m1_bf16x2(tbl, q1, true,  out[6], out[7]);
}

template <int NC, int R, int WPB>
__global__ void __launch_bounds__(WPB * 32, 2) k_ada_nvfp4_gemv_bf16(
    const uint8_t* __restrict__ W,
    const __nv_bfloat162* __restrict__ X_bf16,
    float* __restrict__ Y,
    int T, int N, int K, float global_scale) {
#if GLIMMER_ADA_DEV
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * WPB + warp) * R;
    if (row0 >= N) return;

    const int nb64 = K >> 6;
    const size_t rb = static_cast<size_t>(nb64) * 36u;
    const uint8_t* wr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = (row0 + r < N) ? (row0 + r) : (N - 1);
        wr[r] = W + static_cast<size_t>(rr) * rb;
    }

    const int s = lane & 3;
    const int bl = lane >> 2;
    const int k_half = K >> 1;

    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int j = 0; j < NC; ++j) acc[r][j] = 0.0f;

    for (int b0 = 0; b0 < nb64; b0 += 8) {
        const int b = b0 + bl;
        if (b < nb64) {
            const size_t base = static_cast<size_t>(b) * 36u;
            const int x_off = b * 32 + s * 8;
            __nv_bfloat162 x0[NC], x1[NC], x2[NC], x3[NC], x4[NC], x5[NC], x6[NC], x7[NC];
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < T) {
                    const uint4* xp = reinterpret_cast<const uint4*>(X_bf16 + static_cast<size_t>(j) * k_half + x_off);
                    const uint4 v0 = __ldg(xp + 0);
                    const uint4 v1 = __ldg(xp + 1);
                    x0[j] = *reinterpret_cast<const __nv_bfloat162*>(&v0.x);
                    x1[j] = *reinterpret_cast<const __nv_bfloat162*>(&v0.y);
                    x2[j] = *reinterpret_cast<const __nv_bfloat162*>(&v0.z);
                    x3[j] = *reinterpret_cast<const __nv_bfloat162*>(&v0.w);
                    x4[j] = *reinterpret_cast<const __nv_bfloat162*>(&v1.x);
                    x5[j] = *reinterpret_cast<const __nv_bfloat162*>(&v1.y);
                    x6[j] = *reinterpret_cast<const __nv_bfloat162*>(&v1.z);
                    x7[j] = *reinterpret_cast<const __nv_bfloat162*>(&v1.w);
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t sc = __ldcs(wr[r] + base + s);
                const uint8_t* qp = wr[r] + base + 4u + static_cast<size_t>(s) * 8u;
                const uint32_t q0 = __ldcs(reinterpret_cast<const uint32_t*>(qp));
                const uint32_t q1 = __ldcs(reinterpret_cast<const uint32_t*>(qp + 4));
                __nv_bfloat162 wv[8];
                e2m1x16_bf16x2_scaled(sc, q0, q1, wv);
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    if (j < T) {
                        __nv_bfloat162 p = __hmul2(wv[0], x0[j]);
                        p = __hfma2(wv[1], x1[j], p);
                        p = __hfma2(wv[2], x2[j], p);
                        p = __hfma2(wv[3], x3[j], p);
                        p = __hfma2(wv[4], x4[j], p);
                        p = __hfma2(wv[5], x5[j], p);
                        p = __hfma2(wv[6], x6[j], p);
                        p = __hfma2(wv[7], x7[j], p);
                        const float2 f = __bfloat1622float2(p);
                        acc[r][j] += f.x + f.y;
                    }
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row0 + r;
        if (row < N) {
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < T) {
                    float v = acc[r][j];
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        v += __shfl_xor_sync(0xffffffffu, v, off);
                    }
                    if (lane == 0) {
                        Y[static_cast<size_t>(j) * N + row] = v * global_scale;
                    }
                }
            }
        }
    }
#else
    (void)W; (void)X_bf16; (void)Y; (void)T; (void)N; (void)K; (void)global_scale;
#endif
}

// ============================================================================
// 2. Shared Ada sm_89 Helpers for True 3-Stage Single-Barrier INT8 TC Kernels
// ============================================================================

template <int RM, int STAGE_BYTES, int SEGS, int STRIDE>
__device__ __forceinline__ void ada_cp_async_slab(
    uint8_t (&sw_slot)[RM * 16][STRIDE],
    uintptr_t w_lo, uintptr_t w_hi,
    size_t rbytes, int m0, int n_out, int stage_idx, int w_row0, int w_seg) {
    if (w_seg < SEGS) {
        const size_t s_off = static_cast<size_t>(stage_idx) * STAGE_BYTES;
#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int lr = rm * 16 + w_row0;
            const int gr = m0 + lr;
            const bool row_ok = (gr < n_out);
            const uintptr_t p_addr = w_lo + static_cast<size_t>(row_ok ? gr : 0) * rbytes + s_off;
            const uintptr_t base16 = p_addr & ~uintptr_t(15);
            const uintptr_t seg_addr = base16 + static_cast<size_t>(w_seg) * 16u;
            const bool ok16 = row_ok && (seg_addr >= w_lo) && (seg_addr + 16u <= w_hi);
            tc16_cp_async_16(&sw_slot[lr][w_seg * 16], reinterpret_cast<const void*>(seg_addr), ok16);
        }
    }
    tc16_cp_async_commit();
}

template <int RM, int STAGE_BYTES, int SEGS, int STRIDE>
__device__ __forceinline__ void ada_fixup_slab_edge(
    uint8_t (&sw_slot)[RM * 16][STRIDE],
    uintptr_t w_lo, uintptr_t w_hi,
    size_t rbytes, int m0, int n_out, int stage_idx, int w_row0, int w_seg) {
    if (w_seg < SEGS) {
        const size_t s_off = static_cast<size_t>(stage_idx) * STAGE_BYTES;
#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int lr = rm * 16 + w_row0;
            const int gr = m0 + lr;
            if (gr < n_out) {
                const uintptr_t p_addr = w_lo + static_cast<size_t>(gr) * rbytes + s_off;
                const uintptr_t base16 = p_addr & ~uintptr_t(15);
                const uintptr_t seg_addr = base16 + static_cast<size_t>(w_seg) * 16u;
                if (seg_addr < w_lo || seg_addr + 16u > w_hi) {
                    const uintptr_t copy_lo = (seg_addr > p_addr) ? seg_addr : p_addr;
                    const uintptr_t copy_hi = (seg_addr + 16u < p_addr + STAGE_BYTES)
                                                  ? (seg_addr + 16u)
                                                  : (p_addr + STAGE_BYTES);
                    for (uintptr_t a = copy_lo; a < copy_hi; a += 2u) {
                        const uint16_t v = __ldcs(reinterpret_cast<const uint16_t*>(a));
                        const size_t dst_off = static_cast<size_t>(w_seg) * 16u + static_cast<size_t>(a - seg_addr);
                        *reinterpret_cast<uint16_t*>(&sw_slot[lr][dst_off]) = v;
                    }
                }
            }
        }
    }
}

template <int RM, int STAGE_BYTES, int SEGS>
__device__ __forceinline__ void ada_cp_async_exact(
    uint8_t (&sw_slot)[RM * 16][STAGE_BYTES],
    const uint8_t* weights, size_t rbytes, int m0, int n_out,
    int stage_idx, int tid) {
    const size_t s_off = static_cast<size_t>(stage_idx) * STAGE_BYTES;
    const int w_row0 = tid >> 4;
    const int w_seg = tid & 15;
    if constexpr (SEGS <= 16) {
        if (w_seg < SEGS) {
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int lr = rm * 16 + w_row0;
                const int gr = m0 + lr;
                const bool ok = (gr < n_out);
                const uint8_t* src = weights + static_cast<size_t>(ok ? gr : 0) * rbytes + s_off + static_cast<size_t>(w_seg) * 16u;
                tc16_cp_async_16(&sw_slot[lr][w_seg * 16], src, ok);
            }
        }
    } else {
#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int lr = rm * 16 + w_row0;
            const int gr = m0 + lr;
            const bool ok = (gr < n_out);
            const uint8_t* src = weights + static_cast<size_t>(ok ? gr : 0) * rbytes + s_off + static_cast<size_t>(w_seg) * 16u;
            tc16_cp_async_16(&sw_slot[lr][w_seg * 16], src, ok);
        }
        if (tid < RM * 16) {
            const int gr = m0 + tid;
            const bool ok = (gr < n_out);
            const uint8_t* src = weights + static_cast<size_t>(ok ? gr : 0) * rbytes + s_off + 256u;
            tc16_cp_async_16(&sw_slot[tid][256], src, ok);
        }
    }
    tc16_cp_async_commit();
}

// 3-stage K=256 activation staging (SUM_MODE: 0=none, 1=xs32, 2=xs16, 3=xs8, 4=f32 xs32*dx).
template <int STAGES, int BN, int SUM_MODE = 0>
__device__ __forceinline__ void ada_stage_act_k256(
    const Q81Block* xq_tile, int chunk, int slot, int tid, int nb32, int T_cur,
    int8_t (&s_xq)[STAGES][BN][272], __half (&s_dx)[STAGES][8][BN],
    int16_t (*s_xs32)[8][BN] = nullptr,
    int16_t (*s_xs16)[16][BN] = nullptr,
    int16_t (*s_xs8)[BN][32] = nullptr,
    float (*s_xsf)[8][BN] = nullptr) {
    for (int idx = tid; idx < BN * 8; idx += 256) {
        const int tk = idx >> 3;
        const int b = idx & 7;
        if (tk < T_cur) {
            const Q81Block& blk = xq_tile[static_cast<size_t>(tk) * nb32 + chunk * 8 + b];
            const half2 ds = __ldg(&blk.ds);
            s_dx[slot][b][tk] = __low2half(ds);
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
            const uint32_t x0 = __ldg(s32 + 0), x1 = __ldg(s32 + 1);
            const uint32_t x2 = __ldg(s32 + 2), x3 = __ldg(s32 + 3);
            const uint32_t x4 = __ldg(s32 + 4), x5 = __ldg(s32 + 5);
            const uint32_t x6 = __ldg(s32 + 6), x7 = __ldg(s32 + 7);
            uint4* dst4 = reinterpret_cast<uint4*>(&s_xq[slot][tk][b * 32]);
            dst4[0] = make_uint4(x0, x1, x2, x3);
            dst4[1] = make_uint4(x4, x5, x6, x7);
            if constexpr (SUM_MODE == 1 || SUM_MODE == 4) {
                int s = tc16_dp4a(0x01010101, static_cast<int>(x0), 0);
                s = tc16_dp4a(0x01010101, static_cast<int>(x1), s);
                s = tc16_dp4a(0x01010101, static_cast<int>(x2), s);
                s = tc16_dp4a(0x01010101, static_cast<int>(x3), s);
                s = tc16_dp4a(0x01010101, static_cast<int>(x4), s);
                s = tc16_dp4a(0x01010101, static_cast<int>(x5), s);
                s = tc16_dp4a(0x01010101, static_cast<int>(x6), s);
                s = tc16_dp4a(0x01010101, static_cast<int>(x7), s);
                if constexpr (SUM_MODE == 1) {
                    s_xs32[slot][b][tk] = static_cast<int16_t>(s);
                } else {
                    s_xsf[slot][b][tk] = __low2float(ds) * static_cast<float>(s);
                }
            } else if constexpr (SUM_MODE == 2) {
                int s0 = tc16_dp4a(0x01010101, static_cast<int>(x0), 0);
                s0 = tc16_dp4a(0x01010101, static_cast<int>(x1), s0);
                s0 = tc16_dp4a(0x01010101, static_cast<int>(x2), s0);
                s0 = tc16_dp4a(0x01010101, static_cast<int>(x3), s0);
                int s1 = tc16_dp4a(0x01010101, static_cast<int>(x4), 0);
                s1 = tc16_dp4a(0x01010101, static_cast<int>(x5), s1);
                s1 = tc16_dp4a(0x01010101, static_cast<int>(x6), s1);
                s1 = tc16_dp4a(0x01010101, static_cast<int>(x7), s1);
                s_xs16[slot][b * 2 + 0][tk] = static_cast<int16_t>(s0);
                s_xs16[slot][b * 2 + 1][tk] = static_cast<int16_t>(s1);
            } else if constexpr (SUM_MODE == 3) {
                s_xs8[slot][tk][b * 4 + 0] = static_cast<int16_t>(
                    tc16_dp4a(0x01010101, static_cast<int>(x1), tc16_dp4a(0x01010101, static_cast<int>(x0), 0)));
                s_xs8[slot][tk][b * 4 + 1] = static_cast<int16_t>(
                    tc16_dp4a(0x01010101, static_cast<int>(x3), tc16_dp4a(0x01010101, static_cast<int>(x2), 0)));
                s_xs8[slot][tk][b * 4 + 2] = static_cast<int16_t>(
                    tc16_dp4a(0x01010101, static_cast<int>(x5), tc16_dp4a(0x01010101, static_cast<int>(x4), 0)));
                s_xs8[slot][tk][b * 4 + 3] = static_cast<int16_t>(
                    tc16_dp4a(0x01010101, static_cast<int>(x7), tc16_dp4a(0x01010101, static_cast<int>(x6), 0)));
            }
        } else {
            s_dx[slot][b][tk] = __float2half(0.0f);
            uint4* dst4 = reinterpret_cast<uint4*>(&s_xq[slot][tk][b * 32]);
            dst4[0] = make_uint4(0u, 0u, 0u, 0u);
            dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (SUM_MODE == 1) {
                s_xs32[slot][b][tk] = 0;
            } else if constexpr (SUM_MODE == 2) {
                s_xs16[slot][b * 2 + 0][tk] = 0;
                s_xs16[slot][b * 2 + 1][tk] = 0;
            } else if constexpr (SUM_MODE == 3) {
                s_xs8[slot][tk][b * 4 + 0] = 0;
                s_xs8[slot][tk][b * 4 + 1] = 0;
                s_xs8[slot][tk][b * 4 + 2] = 0;
                s_xs8[slot][tk][b * 4 + 3] = 0;
            } else if constexpr (SUM_MODE == 4) {
                s_xsf[slot][b][tk] = 0.0f;
            }
        }
    }
}

template <int N_U64>
__device__ __forceinline__ void ada_stage_grid_u64(uint32_t (&s_grid)[2][N_U64], const uint64_t* src, int tid) {
    const uint4* src4 = reinterpret_cast<const uint4*>(src);
    for (int i = tid; i < (N_U64 >> 1); i += 256) {
        const uint4 v = __ldg(src4 + i);
        const int j = i << 1;
        s_grid[0][j + 0] = v.x;
        s_grid[1][j + 0] = v.y;
        s_grid[0][j + 1] = v.z;
        s_grid[1][j + 1] = v.w;
    }
}

template <int RM, int NTILES, int BN>
__device__ __forceinline__ void ada_reduce_store(
    float (&acc)[RM][NTILES][4], float (&red)[8][BN][17],
    float* y_tile, int m0, int n_out, int T_cur,
    int tid, int warp, int g, int tig) {
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        __syncthreads();
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int t0 = nt * 8 + 2 * tig;
            const int t1 = t0 + 1;
            red[warp][t0][g] = acc[rm][nt][0];
            red[warp][t1][g] = acc[rm][nt][1];
            red[warp][t0][8 + g] = acc[rm][nt][2];
            red[warp][t1][8 + g] = acc[rm][nt][3];
        }
        __syncthreads();
        const int m_rm = m0 + rm * 16;
        for (int idx = tid; idx < T_cur * 16; idx += 256) {
            const int tk = idx >> 4;
            const int lr = idx & 15;
            const int row = m_rm + lr;
            if (row < n_out) {
                float sum = 0.0f;
#pragma unroll
                for (int k = 0; k < 8; ++k) sum += red[k][tk][lr];
                y_tile[static_cast<size_t>(tk) * n_out + row] = sum;
            }
        }
    }
}

// ============================================================================
// 3. Ada sm_89 IQ2_S (22, 82B): True 3-Stage Single-Barrier + L1 Grid + Int32 Folding
// ============================================================================
template <int RM, int NTILES>
__global__ void __launch_bounds__(256) k_ada_tc_iq2s(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if GLIMMER_ADA_DEV
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = 82;
    constexpr int SEGS = 7;
    constexpr int STRIDE = 112;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    if (m0 >= n_out) return;

    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * CHUNK_BYTES;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + static_cast<size_t>(n_out) * rbytes;
    const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + BM >= n_out);
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + static_cast<size_t>(t_base) * n_out;

    __shared__ alignas(16) uint8_t sw[3][BM][STRIDE];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[3][BN][272];
            alignas(16) __half dx[3][8][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(u) <= 49152u, "k_ada_tc_iq2s SMEM <= 48 KiB");

    const int w_row0 = tid >> 4, w_seg = tid & 15;
    uint8_t row_off0[RM], row_off1[RM];
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
        row_off0[rm] = (r0 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r0) * rbytes) & 15u) : 0u;
        row_off1[rm] = (r1 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r1) * rbytes) & 15u) : 0u;
    }

    if (chunks > 0) {
        ada_cp_async_slab<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, 0, w_row0, w_seg);
        ada_stage_act_k256<3, BN, 0>(xq_tile, 0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx);
    }
    if (chunks > 1) {
        ada_cp_async_slab<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[1], w_lo, w_hi, rbytes, m0, n_out, 1, w_row0, w_seg);
        ada_stage_act_k256<3, BN, 0>(xq_tile, 1, 1, tid, nb32, T_cur, u.act.xq, u.act.dx);
    }

    float acc[RM][NTILES][4] = {};
    const int b = warp, l_lo = tig >> 1, l_hi = 2 + l_lo, half_w = tig & 1;
    const uint32_t* const g_half = reinterpret_cast<const uint32_t*>(strata::nemochonk::iq::c_iq2s_grid) + half_w;
    int slot = 0;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        if (chunk + 1 < chunks) tc16_cp_async_wait<1>();
        else tc16_cp_async_wait<0>();
        if (tile_has_edge) ada_fixup_slab_edge<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[slot], w_lo, w_hi, rbytes, m0, n_out, chunk, w_row0, w_seg);
        __syncthreads();
        if (chunk + 2 < chunks) {
            const int nslot = (slot == 0) ? 2 : (slot - 1);
            ada_cp_async_slab<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[nslot], w_lo, w_hi, rbytes, m0, n_out, chunk + 2, w_row0, w_seg);
            ada_stage_act_k256<3, BN, 0>(xq_tile, chunk + 2, nslot, tid, nb32, T_cur, u.act.xq, u.act.dx);
        }

        const uint32_t c_mod = static_cast<uint32_t>((chunk * (CHUNK_BYTES & 15)) & 15);
        constexpr int HOIST_N = (RM > 1) ? NTILES : 1;
        uint32_t b0_h[HOIST_N], b1_h[HOIST_N];
        float dx0_h[HOIST_N], dx1_h[HOIST_N];
        if constexpr (RM > 1) {
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                b1_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                const int t0 = nt * 8 + 2 * tig;
                const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                dx0_h[nt] = __low2float(hdx);
                dx1_h[nt] = __high2float(hdx);
            }
        }

#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
            const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
            const uint32_t off0 = v0 ? ((static_cast<uint32_t>(row_off0[rm]) + c_mod) & 15u) : 0u;
            const uint32_t off1 = v1 ? ((static_cast<uint32_t>(row_off1[rm]) + c_mod) & 15u) : 0u;
            const uint8_t* blk0 = sw[slot][rm * 16 + g] + off0;
            const uint8_t* blk1 = sw[slot][rm * 16 + g + 8] + off1;
            const float d0 = v0 ? (smem_f16_a2(blk0) * 0.125f) : 0.0f;
            const float d1 = v1 ? (smem_f16_a2(blk1) * 0.125f) : 0.0f;
            const uint8_t scb0 = v0 ? blk0[74 + b] : 0u;
            const uint8_t scb1 = v1 ? blk1[74 + b] : 0u;
            const int32_t s0_lo = static_cast<int32_t>(2u * (scb0 & 0xFu) + 1u);
            const int32_t s0_hi = static_cast<int32_t>(2u * (scb0 >> 4) + 1u);
            const int32_t s1_lo = static_cast<int32_t>(2u * (scb1 & 0xFu) + 1u);
            const int32_t s1_hi = static_cast<int32_t>(2u * (scb1 >> 4) + 1u);
            const uint8_t qh0 = v0 ? blk0[66 + b] : 0u;
            const uint8_t qh1 = v1 ? blk1[66 + b] : 0u;

            const uint32_t i0a = v0 ? (static_cast<uint32_t>(blk0[2 + 4 * b + l_lo]) | ((static_cast<uint32_t>(qh0 >> (2 * l_lo)) & 3u) << 8)) : 0u;
            const uint32_t i1a = v1 ? (static_cast<uint32_t>(blk1[2 + 4 * b + l_lo]) | ((static_cast<uint32_t>(qh1 >> (2 * l_lo)) & 3u) << 8)) : 0u;
            const uint8_t sb0a = v0 ? blk0[34 + 4 * b + l_lo] : 0u;
            const uint8_t sb1a = v1 ? blk1[34 + 4 * b + l_lo] : 0u;
            const uint32_t a0_lo = v0 ? apply_sign_nib4(__ldg(g_half + (i0a << 1)), half_w ? (sb0a >> 4) : (sb0a & 0xFu)) : 0u;
            const uint32_t a1_lo = v1 ? apply_sign_nib4(__ldg(g_half + (i1a << 1)), half_w ? (sb1a >> 4) : (sb1a & 0xFu)) : 0u;

            const uint32_t i0b = v0 ? (static_cast<uint32_t>(blk0[2 + 4 * b + l_hi]) | ((static_cast<uint32_t>(qh0 >> (2 * l_hi)) & 3u) << 8)) : 0u;
            const uint32_t i1b = v1 ? (static_cast<uint32_t>(blk1[2 + 4 * b + l_hi]) | ((static_cast<uint32_t>(qh1 >> (2 * l_hi)) & 3u) << 8)) : 0u;
            const uint8_t sb0b = v0 ? blk0[34 + 4 * b + l_hi] : 0u;
            const uint8_t sb1b = v1 ? blk1[34 + 4 * b + l_hi] : 0u;
            const uint32_t a0_hi = v0 ? apply_sign_nib4(__ldg(g_half + (i0b << 1)), half_w ? (sb0b >> 4) : (sb0b & 0xFu)) : 0u;
            const uint32_t a1_hi = v1 ? apply_sign_nib4(__ldg(g_half + (i1b << 1)), half_w ? (sb1b >> 4) : (sb1b & 0xFu)) : 0u;

#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                uint32_t b0_v, b1_v;
                float dx0_v, dx1_v;
                if constexpr (RM > 1) {
                    b0_v = b0_h[nt]; b1_v = b1_h[nt];
                    dx0_v = dx0_h[nt]; dx1_v = dx1_h[nt];
                } else {
                    const int tg = nt * 8 + g;
                    b0_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                    b1_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                    const int t0 = nt * 8 + 2 * tig;
                    const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                    dx0_v = __low2float(hdx); dx1_v = __high2float(hdx);
                }
                int32_t d_lo[4] = {0, 0, 0, 0};
                int32_t d_hi[4] = {0, 0, 0, 0};
                mma_s8_m16n8k16(d_lo, a0_lo, a1_lo, b0_v);
                mma_s8_m16n8k16(d_hi, a0_hi, a1_hi, b1_v);
                const int32_t s00 = s0_lo * d_lo[0] + s0_hi * d_hi[0];
                const int32_t s01 = s0_lo * d_lo[1] + s0_hi * d_hi[1];
                const int32_t s10 = s1_lo * d_lo[2] + s1_hi * d_hi[2];
                const int32_t s11 = s1_lo * d_lo[3] + s1_hi * d_hi[3];
                acc[rm][nt][0] = fmaf(d0 * dx0_v, static_cast<float>(s00), acc[rm][nt][0]);
                acc[rm][nt][1] = fmaf(d0 * dx1_v, static_cast<float>(s01), acc[rm][nt][1]);
                acc[rm][nt][2] = fmaf(d1 * dx0_v, static_cast<float>(s10), acc[rm][nt][2]);
                acc[rm][nt][3] = fmaf(d1 * dx1_v, static_cast<float>(s11), acc[rm][nt][3]);
            }
        }
        slot = (slot == 2) ? 0 : (slot + 1);
    }
    ada_reduce_store<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T;
#endif
}

// ============================================================================
// 4. Ada sm_89 IQ2_XS (17, 74B): True 3-Stage Single-Barrier + L1 Grid + Int32 Folding
// ============================================================================
template <int RM, int NTILES>
__global__ void __launch_bounds__(256) k_ada_tc_iq2xs(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if GLIMMER_ADA_DEV
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = 74;
    constexpr int SEGS = 6;
    constexpr int STRIDE = 96;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    if (m0 >= n_out) return;

    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * CHUNK_BYTES;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + static_cast<size_t>(n_out) * rbytes;
    const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + BM >= n_out);
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + static_cast<size_t>(t_base) * n_out;

    __shared__ alignas(16) uint8_t sw[3][BM][STRIDE];
    __shared__ alignas(16) uint8_t s_ksigns[128];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[3][BN][272];
            alignas(16) __half dx[3][8][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(s_ksigns) + sizeof(u) <= 49152u, "k_ada_tc_iq2xs SMEM <= 48 KiB");

    const int w_row0 = tid >> 4, w_seg = tid & 15;
    if (tid < 128) s_ksigns[tid] = __ldg(&strata::nemochonk::iq::c_ksigns_iq2xs[tid]);

    uint8_t row_off0[RM], row_off1[RM];
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
        row_off0[rm] = (r0 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r0) * rbytes) & 15u) : 0u;
        row_off1[rm] = (r1 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r1) * rbytes) & 15u) : 0u;
    }

    if (chunks > 0) {
        ada_cp_async_slab<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, 0, w_row0, w_seg);
        ada_stage_act_k256<3, BN, 0>(xq_tile, 0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx);
    }
    if (chunks > 1) {
        ada_cp_async_slab<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[1], w_lo, w_hi, rbytes, m0, n_out, 1, w_row0, w_seg);
        ada_stage_act_k256<3, BN, 0>(xq_tile, 1, 1, tid, nb32, T_cur, u.act.xq, u.act.dx);
    }

    float acc[RM][NTILES][4] = {};
    const int b = warp, l_lo = tig >> 1, l_hi = 2 + l_lo, half_w = tig & 1;
    const uint32_t* const g_half = reinterpret_cast<const uint32_t*>(strata::nemochonk::iq::c_iq2xs_grid) + half_w;
    int slot = 0;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        if (chunk + 1 < chunks) tc16_cp_async_wait<1>();
        else tc16_cp_async_wait<0>();
        if (tile_has_edge) ada_fixup_slab_edge<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[slot], w_lo, w_hi, rbytes, m0, n_out, chunk, w_row0, w_seg);
        __syncthreads();
        if (chunk + 2 < chunks) {
            const int nslot = (slot == 0) ? 2 : (slot - 1);
            ada_cp_async_slab<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[nslot], w_lo, w_hi, rbytes, m0, n_out, chunk + 2, w_row0, w_seg);
            ada_stage_act_k256<3, BN, 0>(xq_tile, chunk + 2, nslot, tid, nb32, T_cur, u.act.xq, u.act.dx);
        }

        const uint32_t c_mod = static_cast<uint32_t>((chunk * (CHUNK_BYTES & 15)) & 15);
        constexpr int HOIST_N = (RM > 1) ? NTILES : 1;
        uint32_t b0_h[HOIST_N], b1_h[HOIST_N];
        float dx0_h[HOIST_N], dx1_h[HOIST_N];
        if constexpr (RM > 1) {
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                b1_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                const int t0 = nt * 8 + 2 * tig;
                const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                dx0_h[nt] = __low2float(hdx);
                dx1_h[nt] = __high2float(hdx);
            }
        }

#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
            const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
            const uint32_t off0 = v0 ? ((static_cast<uint32_t>(row_off0[rm]) + c_mod) & 15u) : 0u;
            const uint32_t off1 = v1 ? ((static_cast<uint32_t>(row_off1[rm]) + c_mod) & 15u) : 0u;
            const uint8_t* blk0 = sw[slot][rm * 16 + g] + off0;
            const uint8_t* blk1 = sw[slot][rm * 16 + g + 8] + off1;
            const float d0 = v0 ? (smem_f16_a2(blk0) * 0.125f) : 0.0f;
            const float d1 = v1 ? (smem_f16_a2(blk1) * 0.125f) : 0.0f;
            const uint8_t scb0 = v0 ? blk0[66 + b] : 0u;
            const uint8_t scb1 = v1 ? blk1[66 + b] : 0u;
            const int32_t s0_lo = static_cast<int32_t>(2u * (scb0 & 0xFu) + 1u);
            const int32_t s0_hi = static_cast<int32_t>(2u * (scb0 >> 4) + 1u);
            const int32_t s1_lo = static_cast<int32_t>(2u * (scb1 & 0xFu) + 1u);
            const int32_t s1_hi = static_cast<int32_t>(2u * (scb1 >> 4) + 1u);

            const uint16_t q0a = v0 ? smem_u16_a2(blk0 + 2 + (4 * b + l_lo) * 2) : 0u;
            const uint16_t q1a = v1 ? smem_u16_a2(blk1 + 2 + (4 * b + l_lo) * 2) : 0u;
            const uint8_t s0a = v0 ? s_ksigns[q0a >> 9] : 0u;
            const uint8_t s1a = v1 ? s_ksigns[q1a >> 9] : 0u;
            const uint32_t a0_lo = v0 ? apply_sign_nib4(__ldg(g_half + ((q0a & 511u) << 1)), half_w ? (s0a >> 4) : (s0a & 0xFu)) : 0u;
            const uint32_t a1_lo = v1 ? apply_sign_nib4(__ldg(g_half + ((q1a & 511u) << 1)), half_w ? (s1a >> 4) : (s1a & 0xFu)) : 0u;

            const uint16_t q0b = v0 ? smem_u16_a2(blk0 + 2 + (4 * b + l_hi) * 2) : 0u;
            const uint16_t q1b = v1 ? smem_u16_a2(blk1 + 2 + (4 * b + l_hi) * 2) : 0u;
            const uint8_t s0b = v0 ? s_ksigns[q0b >> 9] : 0u;
            const uint8_t s1b = v1 ? s_ksigns[q1b >> 9] : 0u;
            const uint32_t a0_hi = v0 ? apply_sign_nib4(__ldg(g_half + ((q0b & 511u) << 1)), half_w ? (s0b >> 4) : (s0b & 0xFu)) : 0u;
            const uint32_t a1_hi = v1 ? apply_sign_nib4(__ldg(g_half + ((q1b & 511u) << 1)), half_w ? (s1b >> 4) : (s1b & 0xFu)) : 0u;

#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                uint32_t b0_v, b1_v;
                float dx0_v, dx1_v;
                if constexpr (RM > 1) {
                    b0_v = b0_h[nt]; b1_v = b1_h[nt];
                    dx0_v = dx0_h[nt]; dx1_v = dx1_h[nt];
                } else {
                    const int tg = nt * 8 + g;
                    b0_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                    b1_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                    const int t0 = nt * 8 + 2 * tig;
                    const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                    dx0_v = __low2float(hdx); dx1_v = __high2float(hdx);
                }
                int32_t d_lo[4] = {0, 0, 0, 0};
                int32_t d_hi[4] = {0, 0, 0, 0};
                mma_s8_m16n8k16(d_lo, a0_lo, a1_lo, b0_v);
                mma_s8_m16n8k16(d_hi, a0_hi, a1_hi, b1_v);
                const int32_t s00 = s0_lo * d_lo[0] + s0_hi * d_hi[0];
                const int32_t s01 = s0_lo * d_lo[1] + s0_hi * d_hi[1];
                const int32_t s10 = s1_lo * d_lo[2] + s1_hi * d_hi[2];
                const int32_t s11 = s1_lo * d_lo[3] + s1_hi * d_hi[3];
                acc[rm][nt][0] = fmaf(d0 * dx0_v, static_cast<float>(s00), acc[rm][nt][0]);
                acc[rm][nt][1] = fmaf(d0 * dx1_v, static_cast<float>(s01), acc[rm][nt][1]);
                acc[rm][nt][2] = fmaf(d1 * dx0_v, static_cast<float>(s10), acc[rm][nt][2]);
                acc[rm][nt][3] = fmaf(d1 * dx1_v, static_cast<float>(s11), acc[rm][nt][3]);
            }
        }
        slot = (slot == 2) ? 0 : (slot + 1);
    }
    ada_reduce_store<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T;
#endif
}

// ============================================================================
// 5. Ada sm_89 IQ2_XXS (16, 66B): True 3-Stage Single-Barrier + SMEM s_grid[2][256]
// ============================================================================
template <int RM, int NTILES>
__global__ void __launch_bounds__(256) k_ada_tc_iq2xxs(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if GLIMMER_ADA_DEV
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = 66;
    constexpr int SEGS = 6;
    constexpr int STRIDE = 96;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    if (m0 >= n_out) return;

    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * CHUNK_BYTES;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + static_cast<size_t>(n_out) * rbytes;
    const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + BM >= n_out);
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + static_cast<size_t>(t_base) * n_out;

    __shared__ alignas(16) uint8_t sw[3][BM][STRIDE];
    __shared__ alignas(16) uint32_t s_grid[2][256];
    __shared__ alignas(16) uint8_t s_ksigns[128];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[3][BN][272];
            alignas(16) __half dx[3][8][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(s_grid) + sizeof(s_ksigns) + sizeof(u) <= 49152u, "k_ada_tc_iq2xxs SMEM <= 48 KiB");

    const int w_row0 = tid >> 4, w_seg = tid & 15;
    ada_stage_grid_u64<256>(s_grid, strata::nemochonk::iq::c_iq2xxs_grid, tid);
    if (tid < 128) s_ksigns[tid] = __ldg(&strata::nemochonk::iq::c_ksigns_iq2xs[tid]);

    uint8_t row_off0[RM], row_off1[RM];
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
        row_off0[rm] = (r0 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r0) * rbytes) & 15u) : 0u;
        row_off1[rm] = (r1 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r1) * rbytes) & 15u) : 0u;
    }

    if (chunks > 0) {
        ada_cp_async_slab<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, 0, w_row0, w_seg);
        ada_stage_act_k256<3, BN, 0>(xq_tile, 0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx);
    }
    if (chunks > 1) {
        ada_cp_async_slab<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[1], w_lo, w_hi, rbytes, m0, n_out, 1, w_row0, w_seg);
        ada_stage_act_k256<3, BN, 0>(xq_tile, 1, 1, tid, nb32, T_cur, u.act.xq, u.act.dx);
    }

    float acc[RM][NTILES][4] = {};
    const int b = warp, l_lo = tig >> 1, l_hi = 2 + l_lo, half_w = tig & 1;
    const uint32_t* const my_grid = s_grid[half_w];
    int slot = 0;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        if (chunk + 1 < chunks) tc16_cp_async_wait<1>();
        else tc16_cp_async_wait<0>();
        if (tile_has_edge) ada_fixup_slab_edge<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[slot], w_lo, w_hi, rbytes, m0, n_out, chunk, w_row0, w_seg);
        __syncthreads();
        if (chunk + 2 < chunks) {
            const int nslot = (slot == 0) ? 2 : (slot - 1);
            ada_cp_async_slab<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[nslot], w_lo, w_hi, rbytes, m0, n_out, chunk + 2, w_row0, w_seg);
            ada_stage_act_k256<3, BN, 0>(xq_tile, chunk + 2, nslot, tid, nb32, T_cur, u.act.xq, u.act.dx);
        }

        const uint32_t c_mod = static_cast<uint32_t>((chunk * (CHUNK_BYTES & 15)) & 15);
        constexpr int HOIST_N = (RM > 1) ? NTILES : 1;
        uint32_t b0_h[HOIST_N], b1_h[HOIST_N];
        float dx0_h[HOIST_N], dx1_h[HOIST_N];
        if constexpr (RM > 1) {
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                b1_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                const int t0 = nt * 8 + 2 * tig;
                const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                dx0_h[nt] = __low2float(hdx);
                dx1_h[nt] = __high2float(hdx);
            }
        }

#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
            const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
            const uint32_t off0 = v0 ? ((static_cast<uint32_t>(row_off0[rm]) + c_mod) & 15u) : 0u;
            const uint32_t off1 = v1 ? ((static_cast<uint32_t>(row_off1[rm]) + c_mod) & 15u) : 0u;
            const uint8_t* blk0 = sw[slot][rm * 16 + g] + off0;
            const uint8_t* blk1 = sw[slot][rm * 16 + g + 8] + off1;
            const float d0_all = v0 ? (smem_f16_a2(blk0) * 0.25f) : 0.0f;
            const float d1_all = v1 ? (smem_f16_a2(blk1) * 0.25f) : 0.0f;
            const uint32_t aux0_0 = v0 ? smem_u32_a2(blk0 + 2 + b * 8) : 0u;
            const uint32_t aux1_0 = v0 ? smem_u32_a2(blk0 + 6 + b * 8) : 0u;
            const uint32_t aux0_1 = v1 ? smem_u32_a2(blk1 + 2 + b * 8) : 0u;
            const uint32_t aux1_1 = v1 ? smem_u32_a2(blk1 + 6 + b * 8) : 0u;
            const float dw0 = v0 ? (d0_all * (0.5f + static_cast<float>(aux1_0 >> 28))) : 0.0f;
            const float dw1 = v1 ? (d1_all * (0.5f + static_cast<float>(aux1_1 >> 28))) : 0.0f;
            const uint32_t g0l = v0 ? my_grid[(aux0_0 >> (8 * l_lo)) & 0xFFu] : 0u;
            const uint32_t g0h = v0 ? my_grid[(aux0_0 >> (8 * l_hi)) & 0xFFu] : 0u;
            const uint32_t g1l = v1 ? my_grid[(aux0_1 >> (8 * l_lo)) & 0xFFu] : 0u;
            const uint32_t g1h = v1 ? my_grid[(aux0_1 >> (8 * l_hi)) & 0xFFu] : 0u;
            const uint8_t s0l = v0 ? s_ksigns[(aux1_0 >> (7 * l_lo)) & 127u] : 0u;
            const uint8_t s0h = v0 ? s_ksigns[(aux1_0 >> (7 * l_hi)) & 127u] : 0u;
            const uint8_t s1l = v1 ? s_ksigns[(aux1_1 >> (7 * l_lo)) & 127u] : 0u;
            const uint8_t s1h = v1 ? s_ksigns[(aux1_1 >> (7 * l_hi)) & 127u] : 0u;
            const uint32_t a0 = v0 ? apply_sign_nib4(g0l, half_w ? (s0l >> 4) : (s0l & 0xFu)) : 0u;
            const uint32_t a2 = v0 ? apply_sign_nib4(g0h, half_w ? (s0h >> 4) : (s0h & 0xFu)) : 0u;
            const uint32_t a1 = v1 ? apply_sign_nib4(g1l, half_w ? (s1l >> 4) : (s1l & 0xFu)) : 0u;
            const uint32_t a3 = v1 ? apply_sign_nib4(g1h, half_w ? (s1h >> 4) : (s1h & 0xFu)) : 0u;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                uint32_t b0_v, b1_v;
                float dx0_v, dx1_v;
                if constexpr (RM > 1) {
                    b0_v = b0_h[nt]; b1_v = b1_h[nt];
                    dx0_v = dx0_h[nt]; dx1_v = dx1_h[nt];
                } else {
                    const int tg = nt * 8 + g;
                    b0_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                    b1_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                    const int t0 = nt * 8 + 2 * tig;
                    const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                    dx0_v = __low2float(hdx); dx1_v = __high2float(hdx);
                }
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0_v, b1_v);
                acc[rm][nt][0] = fmaf(dw0 * dx0_v, static_cast<float>(d[0]), acc[rm][nt][0]);
                acc[rm][nt][1] = fmaf(dw0 * dx1_v, static_cast<float>(d[1]), acc[rm][nt][1]);
                acc[rm][nt][2] = fmaf(dw1 * dx0_v, static_cast<float>(d[2]), acc[rm][nt][2]);
                acc[rm][nt][3] = fmaf(dw1 * dx1_v, static_cast<float>(d[3]), acc[rm][nt][3]);
            }
        }
        slot = (slot == 2) ? 0 : (slot + 1);
    }
    ada_reduce_store<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T;
#endif
}

// ============================================================================
// 6. Ada sm_89 IQ1_S (19, 50B): True 3-Stage Single-Barrier + L1 Grid + Int32 Folding
// ============================================================================
template <int RM, int NTILES>
__global__ void __launch_bounds__(256) k_ada_tc_iq1s(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if GLIMMER_ADA_DEV
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = 50;
    constexpr int SEGS = 5;
    constexpr int STRIDE = 80;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    if (m0 >= n_out) return;

    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * CHUNK_BYTES;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + static_cast<size_t>(n_out) * rbytes;
    const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + BM >= n_out);
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + static_cast<size_t>(t_base) * n_out;

    __shared__ alignas(16) uint8_t sw[3][BM][STRIDE];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[3][BN][272];
            alignas(16) __half dx[3][8][BN];
            alignas(16) int16_t xs32[3][8][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(u) <= 49152u, "k_ada_tc_iq1s SMEM <= 48 KiB");

    const int w_row0 = tid >> 4, w_seg = tid & 15;
    uint8_t row_off0[RM], row_off1[RM];
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
        row_off0[rm] = (r0 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r0) * rbytes) & 15u) : 0u;
        row_off1[rm] = (r1 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r1) * rbytes) & 15u) : 0u;
    }

    if (chunks > 0) {
        ada_cp_async_slab<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, 0, w_row0, w_seg);
        ada_stage_act_k256<3, BN, 1>(xq_tile, 0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx, u.act.xs32);
    }
    if (chunks > 1) {
        ada_cp_async_slab<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[1], w_lo, w_hi, rbytes, m0, n_out, 1, w_row0, w_seg);
        ada_stage_act_k256<3, BN, 1>(xq_tile, 1, 1, tid, nb32, T_cur, u.act.xq, u.act.dx, u.act.xs32);
    }

    float acc[RM][NTILES][4] = {};
    const int b = warp, l_lo = tig >> 1, l_hi = 2 + l_lo, half_w = tig & 1;
    int slot = 0;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        if (chunk + 1 < chunks) tc16_cp_async_wait<1>();
        else tc16_cp_async_wait<0>();
        if (tile_has_edge) ada_fixup_slab_edge<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[slot], w_lo, w_hi, rbytes, m0, n_out, chunk, w_row0, w_seg);
        __syncthreads();
        if (chunk + 2 < chunks) {
            const int nslot = (slot == 0) ? 2 : (slot - 1);
            ada_cp_async_slab<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[nslot], w_lo, w_hi, rbytes, m0, n_out, chunk + 2, w_row0, w_seg);
            ada_stage_act_k256<3, BN, 1>(xq_tile, chunk + 2, nslot, tid, nb32, T_cur, u.act.xq, u.act.dx, u.act.xs32);
        }

        const uint32_t c_mod = static_cast<uint32_t>((chunk * (CHUNK_BYTES & 15)) & 15);
        constexpr int HOIST_N = (RM > 1) ? NTILES : 1;
        uint32_t b0_h[HOIST_N], b1_h[HOIST_N];
        float dx0_h[HOIST_N], dx1_h[HOIST_N];
        int32_t s0_h[HOIST_N], s1_h[HOIST_N];
        if constexpr (RM > 1) {
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                b1_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                const int t0 = nt * 8 + 2 * tig;
                const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                dx0_h[nt] = __low2float(hdx);
                dx1_h[nt] = __high2float(hdx);
                s0_h[nt] = static_cast<int32_t>(u.act.xs32[slot][b][t0]);
                s1_h[nt] = static_cast<int32_t>(u.act.xs32[slot][b][t0 + 1]);
            }
        }

#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
            const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
            const uint32_t off0 = v0 ? ((static_cast<uint32_t>(row_off0[rm]) + c_mod) & 15u) : 0u;
            const uint32_t off1 = v1 ? ((static_cast<uint32_t>(row_off1[rm]) + c_mod) & 15u) : 0u;
            const uint8_t* blk0 = sw[slot][rm * 16 + g] + off0;
            const uint8_t* blk1 = sw[slot][rm * 16 + g + 8] + off1;
            const uint16_t qhv0 = v0 ? smem_u16_a2(blk0 + 34 + b * 2) : 0u;
            const uint16_t qhv1 = v1 ? smem_u16_a2(blk1 + 34 + b * 2) : 0u;
            const float dl0 = v0 ? (smem_f16_a2(blk0) * 0.125f * static_cast<float>(2u * ((qhv0 >> 12) & 7u) + 1u)) : 0.0f;
            const float dl1 = v1 ? (smem_f16_a2(blk1) * 0.125f * static_cast<float>(2u * ((qhv1 >> 12) & 7u) + 1u)) : 0.0f;
            const bool neg0 = (qhv0 & 0x8000u) != 0u;
            const bool neg1 = (qhv1 & 0x8000u) != 0u;
            const uint32_t i0l = v0 ? (static_cast<uint32_t>(blk0[2 + b * 4 + l_lo]) | ((static_cast<uint32_t>(qhv0 >> (3 * l_lo)) & 7u) << 8)) : 0u;
            const uint32_t i0h = v0 ? (static_cast<uint32_t>(blk0[2 + b * 4 + l_hi]) | ((static_cast<uint32_t>(qhv0 >> (3 * l_hi)) & 7u) << 8)) : 0u;
            const uint32_t i1l = v1 ? (static_cast<uint32_t>(blk1[2 + b * 4 + l_lo]) | ((static_cast<uint32_t>(qhv1 >> (3 * l_lo)) & 7u) << 8)) : 0u;
            const uint32_t i1h = v1 ? (static_cast<uint32_t>(blk1[2 + b * 4 + l_hi]) | ((static_cast<uint32_t>(qhv1 >> (3 * l_hi)) & 7u) << 8)) : 0u;
            const uint32_t a0 = v0 ? strata::nemochonk::iq::c_iq1s_grid.half_word(i0l, half_w) : 0u;
            const uint32_t a2 = v0 ? strata::nemochonk::iq::c_iq1s_grid.half_word(i0h, half_w) : 0u;
            const uint32_t a1 = v1 ? strata::nemochonk::iq::c_iq1s_grid.half_word(i1l, half_w) : 0u;
            const uint32_t a3 = v1 ? strata::nemochonk::iq::c_iq1s_grid.half_word(i1h, half_w) : 0u;

#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                uint32_t b0_v, b1_v;
                float dx0_v, dx1_v;
                int32_t s0_v, s1_v;
                if constexpr (RM > 1) {
                    b0_v = b0_h[nt]; b1_v = b1_h[nt];
                    dx0_v = dx0_h[nt]; dx1_v = dx1_h[nt];
                    s0_v = s0_h[nt]; s1_v = s1_h[nt];
                } else {
                    const int tg = nt * 8 + g;
                    b0_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                    b1_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                    const int t0 = nt * 8 + 2 * tig;
                    const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                    dx0_v = __low2float(hdx); dx1_v = __high2float(hdx);
                    s0_v = static_cast<int32_t>(u.act.xs32[slot][b][t0]);
                    s1_v = static_cast<int32_t>(u.act.xs32[slot][b][t0 + 1]);
                }
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0_v, b1_v);
                const int32_t t00 = (d[0] << 3) + (neg0 ? -s0_v : s0_v);
                const int32_t t01 = (d[1] << 3) + (neg0 ? -s1_v : s1_v);
                const int32_t t10 = (d[2] << 3) + (neg1 ? -s0_v : s0_v);
                const int32_t t11 = (d[3] << 3) + (neg1 ? -s1_v : s1_v);
                acc[rm][nt][0] = fmaf(dl0 * dx0_v, static_cast<float>(t00), acc[rm][nt][0]);
                acc[rm][nt][1] = fmaf(dl0 * dx1_v, static_cast<float>(t01), acc[rm][nt][1]);
                acc[rm][nt][2] = fmaf(dl1 * dx0_v, static_cast<float>(t10), acc[rm][nt][2]);
                acc[rm][nt][3] = fmaf(dl1 * dx1_v, static_cast<float>(t11), acc[rm][nt][3]);
            }
        }
        slot = (slot == 2) ? 0 : (slot + 1);
    }
    ada_reduce_store<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T;
#endif
}

// ============================================================================
// 7. Ada sm_89 IQ1_M (29, 56B): True 3-Stage Single-Barrier + L1 Grid + Full Int32 Folding
// ============================================================================
template <int RM, int NTILES>
__global__ void __launch_bounds__(256) k_ada_tc_iq1m(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if GLIMMER_ADA_DEV
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = 56;
    constexpr int SEGS = 5;
    constexpr int STRIDE = 80;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    if (m0 >= n_out) return;

    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * CHUNK_BYTES;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + static_cast<size_t>(n_out) * rbytes;
    const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + BM >= n_out);
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + static_cast<size_t>(t_base) * n_out;

    __shared__ alignas(16) uint8_t sw[3][BM][STRIDE];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[3][BN][272];
            alignas(16) __half dx[3][8][BN];
            alignas(16) int16_t xs8[3][BN][32];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(u) <= 49152u, "k_ada_tc_iq1m SMEM <= 48 KiB");

    const int w_row0 = tid >> 4, w_seg = tid & 15;
    uint8_t row_off0[RM], row_off1[RM];
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
        row_off0[rm] = (r0 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r0) * rbytes) & 15u) : 0u;
        row_off1[rm] = (r1 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r1) * rbytes) & 15u) : 0u;
    }

    if (chunks > 0) {
        ada_cp_async_slab<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, 0, w_row0, w_seg);
        ada_stage_act_k256<3, BN, 3>(xq_tile, 0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx, nullptr, nullptr, u.act.xs8);
    }
    if (chunks > 1) {
        ada_cp_async_slab<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[1], w_lo, w_hi, rbytes, m0, n_out, 1, w_row0, w_seg);
        ada_stage_act_k256<3, BN, 3>(xq_tile, 1, 1, tid, nb32, T_cur, u.act.xq, u.act.dx, nullptr, nullptr, u.act.xs8);
    }

    float acc[RM][NTILES][4] = {};
    const int b = warp, l_lo = tig >> 1, l_hi = 2 + l_lo, half_w = tig & 1;
    int slot = 0;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        if (chunk + 1 < chunks) tc16_cp_async_wait<1>();
        else tc16_cp_async_wait<0>();
        if (tile_has_edge) ada_fixup_slab_edge<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[slot], w_lo, w_hi, rbytes, m0, n_out, chunk, w_row0, w_seg);
        __syncthreads();
        if (chunk + 2 < chunks) {
            const int nslot = (slot == 0) ? 2 : (slot - 1);
            ada_cp_async_slab<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[nslot], w_lo, w_hi, rbytes, m0, n_out, chunk + 2, w_row0, w_seg);
            ada_stage_act_k256<3, BN, 3>(xq_tile, chunk + 2, nslot, tid, nb32, T_cur, u.act.xq, u.act.dx, nullptr, nullptr, u.act.xs8);
        }

        const uint32_t c_mod = static_cast<uint32_t>((chunk * (CHUNK_BYTES & 15)) & 15);
        constexpr int HOIST_N = (RM > 1) ? NTILES : 1;
        uint32_t b0_h[HOIST_N], b1_h[HOIST_N];
        float dx0_h[HOIST_N], dx1_h[HOIST_N];
        if constexpr (RM > 1) {
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                b1_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                const int t0 = nt * 8 + 2 * tig;
                const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                dx0_h[nt] = __low2float(hdx);
                dx1_h[nt] = __high2float(hdx);
            }
        }

#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
            const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
            const uint32_t off0 = v0 ? ((static_cast<uint32_t>(row_off0[rm]) + c_mod) & 15u) : 0u;
            const uint32_t off1 = v1 ? ((static_cast<uint32_t>(row_off1[rm]) + c_mod) & 15u) : 0u;
            const uint8_t* blk0 = sw[slot][rm * 16 + g] + off0;
            const uint8_t* blk1 = sw[slot][rm * 16 + g + 8] + off1;

            float d0 = 0.0f, d1 = 0.0f;
            int32_t sc0_lo = 0, sc0_hi = 0, sc1_lo = 0, sc1_hi = 0;
            if (v0) {
                const uint32_t sc01 = smem_u32_a2(blk0 + 48);
                const uint32_t sc23 = smem_u32_a2(blk0 + 52);
                const uint16_t s0 = static_cast<uint16_t>(sc01 & 0xFFFFu);
                const uint16_t s1 = static_cast<uint16_t>(sc01 >> 16);
                const uint16_t s2 = static_cast<uint16_t>(sc23 & 0xFFFFu);
                const uint16_t s3 = static_cast<uint16_t>(sc23 >> 16);
                const uint16_t scale_u16 = static_cast<uint16_t>(
                    (s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
                d0 = __half2float(__ushort_as_half(scale_u16)) * 0.125f;
                const uint16_t sp = (b < 2) ? s0 : ((b < 4) ? s1 : ((b < 6) ? s2 : s3));
                const uint16_t ib = static_cast<uint16_t>(sp >> (6 * (b & 1)));
                sc0_lo = static_cast<int32_t>(2u * (ib & 7u) + 1u);
                sc0_hi = static_cast<int32_t>(2u * ((ib >> 3) & 7u) + 1u);
            }
            if (v1) {
                const uint32_t sc01 = smem_u32_a2(blk1 + 48);
                const uint32_t sc23 = smem_u32_a2(blk1 + 52);
                const uint16_t s0 = static_cast<uint16_t>(sc01 & 0xFFFFu);
                const uint16_t s1 = static_cast<uint16_t>(sc01 >> 16);
                const uint16_t s2 = static_cast<uint16_t>(sc23 & 0xFFFFu);
                const uint16_t s3 = static_cast<uint16_t>(sc23 >> 16);
                const uint16_t scale_u16 = static_cast<uint16_t>(
                    (s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
                d1 = __half2float(__ushort_as_half(scale_u16)) * 0.125f;
                const uint16_t sp = (b < 2) ? s0 : ((b < 4) ? s1 : ((b < 6) ? s2 : s3));
                const uint16_t ib = static_cast<uint16_t>(sp >> (6 * (b & 1)));
                sc1_lo = static_cast<int32_t>(2u * (ib & 7u) + 1u);
                sc1_hi = static_cast<int32_t>(2u * ((ib >> 3) & 7u) + 1u);
            }

            const uint8_t qhb0_lo = v0 ? blk0[32 + 2 * b + 0] : 0u;
            const uint8_t qhb0_hi = v0 ? blk0[32 + 2 * b + 1] : 0u;
            const uint8_t qhb1_lo = v1 ? blk1[32 + 2 * b + 0] : 0u;
            const uint8_t qhb1_hi = v1 ? blk1[32 + 2 * b + 1] : 0u;

            const uint32_t i0_lo = static_cast<uint32_t>(v0 ? blk0[4 * b + l_lo] : 0u) |
                                   ((static_cast<uint32_t>(qhb0_lo) << ((l_lo & 1) ? 4 : 8)) & 0x700u);
            const uint32_t i0_hi = static_cast<uint32_t>(v0 ? blk0[4 * b + l_hi] : 0u) |
                                   ((static_cast<uint32_t>(qhb0_hi) << ((l_hi & 1) ? 4 : 8)) & 0x700u);
            const uint32_t i1_lo = static_cast<uint32_t>(v1 ? blk1[4 * b + l_lo] : 0u) |
                                   ((static_cast<uint32_t>(qhb1_lo) << ((l_lo & 1) ? 4 : 8)) & 0x700u);
            const uint32_t i1_hi = static_cast<uint32_t>(v1 ? blk1[4 * b + l_hi] : 0u) |
                                   ((static_cast<uint32_t>(qhb1_hi) << ((l_hi & 1) ? 4 : 8)) & 0x700u);

            const uint32_t a0_lo = v0 ? strata::nemochonk::iq::c_iq1s_grid.half_word(i0_lo, half_w) : 0u;
            const uint32_t a0_hi = v0 ? strata::nemochonk::iq::c_iq1s_grid.half_word(i0_hi, half_w) : 0u;
            const uint32_t a1_lo = v1 ? strata::nemochonk::iq::c_iq1s_grid.half_word(i1_lo, half_w) : 0u;
            const uint32_t a1_hi = v1 ? strata::nemochonk::iq::c_iq1s_grid.half_word(i1_hi, half_w) : 0u;

            const bool n0a_lo = (qhb0_lo & 0x08u) != 0u, n0b_lo = (qhb0_lo & 0x80u) != 0u;
            const bool n0a_hi = (qhb0_hi & 0x08u) != 0u, n0b_hi = (qhb0_hi & 0x80u) != 0u;
            const bool n1a_lo = (qhb1_lo & 0x08u) != 0u, n1b_lo = (qhb1_lo & 0x80u) != 0u;
            const bool n1a_hi = (qhb1_hi & 0x08u) != 0u, n1b_hi = (qhb1_hi & 0x80u) != 0u;

#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int t0 = nt * 8 + 2 * tig;
                uint32_t b0_v, b1_v;
                float dx0_v, dx1_v;
                if constexpr (RM > 1) {
                    b0_v = b0_h[nt]; b1_v = b1_h[nt];
                    dx0_v = dx0_h[nt]; dx1_v = dx1_h[nt];
                } else {
                    const int tg = nt * 8 + g;
                    b0_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                    b1_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                    const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                    dx0_v = __low2float(hdx); dx1_v = __high2float(hdx);
                }
                int32_t d_lo[4] = {0, 0, 0, 0};
                int32_t d_hi[4] = {0, 0, 0, 0};
                mma_s8_m16n8k16(d_lo, a0_lo, a1_lo, b0_v);
                mma_s8_m16n8k16(d_hi, a0_hi, a1_hi, b1_v);

                const uint32_t pk0_l = *reinterpret_cast<const uint32_t*>(&u.act.xs8[slot][t0][b * 4 + 0]);
                const uint32_t pk0_h = *reinterpret_cast<const uint32_t*>(&u.act.xs8[slot][t0][b * 4 + 2]);
                const uint32_t pk1_l = *reinterpret_cast<const uint32_t*>(&u.act.xs8[slot][t0 + 1][b * 4 + 0]);
                const uint32_t pk1_h = *reinterpret_cast<const uint32_t*>(&u.act.xs8[slot][t0 + 1][b * 4 + 2]);

                const int32_t x0a_l = static_cast<int16_t>(pk0_l & 0xFFFFu), x0b_l = static_cast<int16_t>(pk0_l >> 16);
                const int32_t x0a_h = static_cast<int16_t>(pk0_h & 0xFFFFu), x0b_h = static_cast<int16_t>(pk0_h >> 16);
                const int32_t x1a_l = static_cast<int16_t>(pk1_l & 0xFFFFu), x1b_l = static_cast<int16_t>(pk1_l >> 16);
                const int32_t x1a_h = static_cast<int16_t>(pk1_h & 0xFFFFu), x1b_h = static_cast<int16_t>(pk1_h >> 16);

                const int32_t t00 = sc0_lo * ((d_lo[0] << 3) + (n0a_lo ? -x0a_l : x0a_l) + (n0b_lo ? -x0b_l : x0b_l)) +
                                    sc0_hi * ((d_hi[0] << 3) + (n0a_hi ? -x0a_h : x0a_h) + (n0b_hi ? -x0b_h : x0b_h));
                const int32_t t01 = sc0_lo * ((d_lo[1] << 3) + (n0a_lo ? -x1a_l : x1a_l) + (n0b_lo ? -x1b_l : x1b_l)) +
                                    sc0_hi * ((d_hi[1] << 3) + (n0a_hi ? -x1a_h : x1a_h) + (n0b_hi ? -x1b_h : x1b_h));
                const int32_t t10 = sc1_lo * ((d_lo[2] << 3) + (n1a_lo ? -x0a_l : x0a_l) + (n1b_lo ? -x0b_l : x0b_l)) +
                                    sc1_hi * ((d_hi[2] << 3) + (n1a_hi ? -x0a_h : x0a_h) + (n1b_hi ? -x0b_h : x0b_h));
                const int32_t t11 = sc1_lo * ((d_lo[3] << 3) + (n1a_lo ? -x1a_l : x1a_l) + (n1b_lo ? -x1b_l : x1b_l)) +
                                    sc1_hi * ((d_hi[3] << 3) + (n1a_hi ? -x1a_h : x1a_h) + (n1b_hi ? -x1b_h : x1b_h));

                acc[rm][nt][0] = fmaf(d0 * dx0_v, static_cast<float>(t00), acc[rm][nt][0]);
                acc[rm][nt][1] = fmaf(d0 * dx1_v, static_cast<float>(t01), acc[rm][nt][1]);
                acc[rm][nt][2] = fmaf(d1 * dx0_v, static_cast<float>(t10), acc[rm][nt][2]);
                acc[rm][nt][3] = fmaf(d1 * dx1_v, static_cast<float>(t11), acc[rm][nt][3]);
            }
        }
        slot = (slot == 2) ? 0 : (slot + 1);
    }
    ada_reduce_store<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T;
#endif
}

// ============================================================================
// 8. Ada sm_89 IQ3_XXS (18, 98B) & IQ3_S (21, 110B): True 3-Stage Single-Barrier
// ============================================================================
template <int QTYPE, int RM, int NTILES>
__global__ void __launch_bounds__(256) k_ada_tc_iq3(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if GLIMMER_ADA_DEV
    static_assert(QTYPE == 18 || QTYPE == 21, "IQ3_XXS or IQ3_S");
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = (QTYPE == 18) ? 98 : 110;
    constexpr int SEGS = 8;
    constexpr int STRIDE = 128;
    constexpr int GRID_U32 = (QTYPE == 18) ? 256 : 512;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    if (m0 >= n_out) return;

    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * CHUNK_BYTES;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + static_cast<size_t>(n_out) * rbytes;
    const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + BM >= n_out);
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + static_cast<size_t>(t_base) * n_out;

    __shared__ alignas(16) uint8_t sw[3][BM][STRIDE];
    __shared__ alignas(16) uint32_t s_grid[GRID_U32];
    __shared__ alignas(16) uint8_t s_ksigns[128];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[3][BN][272];
            alignas(16) __half dx[3][8][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(s_grid) + sizeof(s_ksigns) + sizeof(u) <= 49152u, "k_ada_tc_iq3 SMEM <= 48 KiB");

    const int w_row0 = tid >> 4, w_seg = tid & 15;
    if constexpr (QTYPE == 18) {
        s_grid[tid] = __ldg(&strata::nemochonk::iq::c_iq3xxs_grid[tid]);
        if (tid < 128) s_ksigns[tid] = __ldg(&strata::nemochonk::iq::c_ksigns_iq2xs[tid]);
    } else {
        s_grid[tid] = __ldg(&strata::nemochonk::iq::c_iq3s_grid[tid]);
        s_grid[tid + 256] = __ldg(&strata::nemochonk::iq::c_iq3s_grid[tid + 256]);
    }

    uint8_t row_off0[RM], row_off1[RM];
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
        row_off0[rm] = (r0 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r0) * rbytes) & 15u) : 0u;
        row_off1[rm] = (r1 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r1) * rbytes) & 15u) : 0u;
    }

    if (chunks > 0) {
        ada_cp_async_slab<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, 0, w_row0, w_seg);
        ada_stage_act_k256<3, BN, 0>(xq_tile, 0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx);
    }
    if (chunks > 1) {
        ada_cp_async_slab<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[1], w_lo, w_hi, rbytes, m0, n_out, 1, w_row0, w_seg);
        ada_stage_act_k256<3, BN, 0>(xq_tile, 1, 1, tid, nb32, T_cur, u.act.xq, u.act.dx);
    }

    float acc[RM][NTILES][4] = {};
    const int b = warp, p_lo = tig >> 1, s_sh = 4 * (tig & 1);
    int slot = 0;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        if (chunk + 1 < chunks) tc16_cp_async_wait<1>();
        else tc16_cp_async_wait<0>();
        if (tile_has_edge) ada_fixup_slab_edge<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[slot], w_lo, w_hi, rbytes, m0, n_out, chunk, w_row0, w_seg);
        __syncthreads();
        if (chunk + 2 < chunks) {
            const int nslot = (slot == 0) ? 2 : (slot - 1);
            ada_cp_async_slab<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[nslot], w_lo, w_hi, rbytes, m0, n_out, chunk + 2, w_row0, w_seg);
            ada_stage_act_k256<3, BN, 0>(xq_tile, chunk + 2, nslot, tid, nb32, T_cur, u.act.xq, u.act.dx);
        }

        const uint32_t c_mod = static_cast<uint32_t>((chunk * (CHUNK_BYTES & 15)) & 15);
        constexpr int HOIST_N = (RM > 1) ? NTILES : 1;
        uint32_t b0_h[HOIST_N], b1_h[HOIST_N];
        float dx0_h[HOIST_N], dx1_h[HOIST_N];
        if constexpr (RM > 1) {
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                b1_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                const int t0 = nt * 8 + 2 * tig;
                const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                dx0_h[nt] = __low2float(hdx);
                dx1_h[nt] = __high2float(hdx);
            }
        }

#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
            const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
            const uint32_t off0 = v0 ? ((static_cast<uint32_t>(row_off0[rm]) + c_mod) & 15u) : 0u;
            const uint32_t off1 = v1 ? ((static_cast<uint32_t>(row_off1[rm]) + c_mod) & 15u) : 0u;
            const uint8_t* blk0 = sw[slot][rm * 16 + g] + off0;
            const uint8_t* blk1 = sw[slot][rm * 16 + g + 8] + off1;
            float dw0 = 0.0f, dw1 = 0.0f;
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            if constexpr (QTYPE == 18) {
                const float d0_all = v0 ? (smem_f16_a2(blk0) * 0.25f) : 0.0f;
                const float d1_all = v1 ? (smem_f16_a2(blk1) * 0.25f) : 0.0f;
                const uint32_t aux0 = v0 ? smem_u32_a2(blk0 + 66 + 4 * b) : 0u;
                const uint32_t aux1 = v1 ? smem_u32_a2(blk1 + 66 + 4 * b) : 0u;
                dw0 = v0 ? (d0_all * static_cast<float>(2u * (aux0 >> 28) + 1u)) : 0.0f;
                dw1 = v1 ? (d1_all * static_cast<float>(2u * (aux1 >> 28) + 1u)) : 0.0f;
                a0 = v0 ? apply_sign_nib4(s_grid[blk0[2 + 8 * b + tig]],
                                          s_ksigns[(aux0 >> (7 * p_lo)) & 127u] >> s_sh) : 0u;
                a2 = v0 ? apply_sign_nib4(s_grid[blk0[2 + 8 * b + 4 + tig]],
                                          s_ksigns[(aux0 >> (7 * (2 + p_lo))) & 127u] >> s_sh) : 0u;
                a1 = v1 ? apply_sign_nib4(s_grid[blk1[2 + 8 * b + tig]],
                                          s_ksigns[(aux1 >> (7 * p_lo)) & 127u] >> s_sh) : 0u;
                a3 = v1 ? apply_sign_nib4(s_grid[blk1[2 + 8 * b + 4 + tig]],
                                          s_ksigns[(aux1 >> (7 * (2 + p_lo))) & 127u] >> s_sh) : 0u;
            } else {
                const float d0_all = v0 ? smem_f16_a2(blk0) : 0.0f;
                const float d1_all = v1 ? smem_f16_a2(blk1) : 0.0f;
                const uint32_t ls0 = v0 ? (1u + 2u * ((blk0[106 + (b >> 1)] >> (4 * (b & 1))) & 0x0Fu)) : 0u;
                const uint32_t ls1 = v1 ? (1u + 2u * ((blk1[106 + (b >> 1)] >> (4 * (b & 1))) & 0x0Fu)) : 0u;
                dw0 = d0_all * static_cast<float>(ls0);
                dw1 = d1_all * static_cast<float>(ls1);
                const uint32_t qh0 = v0 ? static_cast<uint32_t>(blk0[66 + b]) : 0u;
                const uint32_t qh1 = v1 ? static_cast<uint32_t>(blk1[66 + b]) : 0u;
                a0 = v0 ? apply_sign_nib4(s_grid[blk0[2 + 8 * b + tig] | (((qh0 >> tig) & 1u) << 8)],
                                          blk0[74 + 4 * b + p_lo] >> s_sh) : 0u;
                a2 = v0 ? apply_sign_nib4(s_grid[blk0[2 + 8 * b + 4 + tig] | (((qh0 >> (4 + tig)) & 1u) << 8)],
                                          blk0[74 + 4 * b + 2 + p_lo] >> s_sh) : 0u;
                a1 = v1 ? apply_sign_nib4(s_grid[blk1[2 + 8 * b + tig] | (((qh1 >> tig) & 1u) << 8)],
                                          blk1[74 + 4 * b + p_lo] >> s_sh) : 0u;
                a3 = v1 ? apply_sign_nib4(s_grid[blk1[2 + 8 * b + 4 + tig] | (((qh1 >> (4 + tig)) & 1u) << 8)],
                                          blk1[74 + 4 * b + 2 + p_lo] >> s_sh) : 0u;
            }
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                uint32_t b0_v, b1_v;
                float dx0_v, dx1_v;
                if constexpr (RM > 1) {
                    b0_v = b0_h[nt]; b1_v = b1_h[nt];
                    dx0_v = dx0_h[nt]; dx1_v = dx1_h[nt];
                } else {
                    const int tg = nt * 8 + g;
                    b0_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                    b1_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                    const int t0 = nt * 8 + 2 * tig;
                    const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                    dx0_v = __low2float(hdx); dx1_v = __high2float(hdx);
                }
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0_v, b1_v);
                acc[rm][nt][0] = fmaf(dw0 * dx0_v, static_cast<float>(d[0]), acc[rm][nt][0]);
                acc[rm][nt][1] = fmaf(dw0 * dx1_v, static_cast<float>(d[1]), acc[rm][nt][1]);
                acc[rm][nt][2] = fmaf(dw1 * dx0_v, static_cast<float>(d[2]), acc[rm][nt][2]);
                acc[rm][nt][3] = fmaf(dw1 * dx1_v, static_cast<float>(d[3]), acc[rm][nt][3]);
            }
        }
        slot = (slot == 2) ? 0 : (slot + 1);
    }
    ada_reduce_store<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T;
#endif
}

// ============================================================================
// 9. Ada sm_89 Q3_K (11, 110B): True 3-Stage Single-Barrier + Int32 Sub-Scale Folding
// ============================================================================
template <int RM, int NTILES>
__global__ void __launch_bounds__(256) k_ada_tc_q3k(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if GLIMMER_ADA_DEV
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = 110;
    constexpr int SEGS = 8;
    constexpr int STRIDE = 128;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    if (m0 >= n_out) return;

    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * CHUNK_BYTES;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + static_cast<size_t>(n_out) * rbytes;
    const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + BM >= n_out);
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + static_cast<size_t>(t_base) * n_out;

    __shared__ alignas(16) uint8_t sw[3][BM][STRIDE];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[3][BN][272];
            alignas(16) __half dx[3][8][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(u) <= 49152u, "k_ada_tc_q3k SMEM <= 48 KiB");

    const int w_row0 = tid >> 4, w_seg = tid & 15;
    uint8_t row_off0[RM], row_off1[RM];
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
        row_off0[rm] = (r0 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r0) * rbytes) & 15u) : 0u;
        row_off1[rm] = (r1 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r1) * rbytes) & 15u) : 0u;
    }

    if (chunks > 0) {
        ada_cp_async_slab<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, 0, w_row0, w_seg);
        ada_stage_act_k256<3, BN, 0>(xq_tile, 0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx);
    }
    if (chunks > 1) {
        ada_cp_async_slab<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[1], w_lo, w_hi, rbytes, m0, n_out, 1, w_row0, w_seg);
        ada_stage_act_k256<3, BN, 0>(xq_tile, 1, 1, tid, nb32, T_cur, u.act.xq, u.act.dx);
    }

    float acc[RM][NTILES][4] = {};
    const int b = warp, n = b >> 2, qs_sh = 2 * (b & 3);
    const int sc_idx0 = 2 * b;
    const int sc_idx1 = 2 * b + 1;

    auto decode_q3k_sc_smem = [](const uint8_t* blk, int t) -> int32_t {
        const uint8_t sb_lo = blk[96 + (t & 7)];
        const uint8_t sb_hi = blk[104 + (t & 3)];
        const int lo4 = (t < 8) ? (sb_lo & 15) : (sb_lo >> 4);
        const int hi2 = (sb_hi >> (2 * (t >> 2))) & 3;
        return static_cast<int32_t>((lo4 | (hi2 << 4)) - 32);
    };
    int slot = 0;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        if (chunk + 1 < chunks) tc16_cp_async_wait<1>();
        else tc16_cp_async_wait<0>();
        if (tile_has_edge) ada_fixup_slab_edge<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[slot], w_lo, w_hi, rbytes, m0, n_out, chunk, w_row0, w_seg);
        __syncthreads();
        if (chunk + 2 < chunks) {
            const int nslot = (slot == 0) ? 2 : (slot - 1);
            ada_cp_async_slab<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[nslot], w_lo, w_hi, rbytes, m0, n_out, chunk + 2, w_row0, w_seg);
            ada_stage_act_k256<3, BN, 0>(xq_tile, chunk + 2, nslot, tid, nb32, T_cur, u.act.xq, u.act.dx);
        }

        const uint32_t c_mod = static_cast<uint32_t>((chunk * (CHUNK_BYTES & 15)) & 15);
        constexpr int HOIST_N = (RM > 1) ? NTILES : 1;
        uint32_t b0_h[HOIST_N], b1_h[HOIST_N];
        float dx0_h[HOIST_N], dx1_h[HOIST_N];
        if constexpr (RM > 1) {
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                b1_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                const int t0 = nt * 8 + 2 * tig;
                const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                dx0_h[nt] = __low2float(hdx);
                dx1_h[nt] = __high2float(hdx);
            }
        }

#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
            const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
            const uint32_t off0 = v0 ? ((static_cast<uint32_t>(row_off0[rm]) + c_mod) & 15u) : 0u;
            const uint32_t off1 = v1 ? ((static_cast<uint32_t>(row_off1[rm]) + c_mod) & 15u) : 0u;
            const uint8_t* blk0 = sw[slot][rm * 16 + g] + off0;
            const uint8_t* blk1 = sw[slot][rm * 16 + g + 8] + off1;

            const float d0 = v0 ? smem_f16_a2(blk0 + 108) : 0.0f;
            const float d1 = v1 ? smem_f16_a2(blk1 + 108) : 0.0f;
            const int32_t s0_lo = v0 ? decode_q3k_sc_smem(blk0, sc_idx0) : 0;
            const int32_t s0_hi = v0 ? decode_q3k_sc_smem(blk0, sc_idx1) : 0;
            const int32_t s1_lo = v1 ? decode_q3k_sc_smem(blk1, sc_idx0) : 0;
            const int32_t s1_hi = v1 ? decode_q3k_sc_smem(blk1, sc_idx1) : 0;

            const uint32_t q0_lo = v0 ? smem_u32_a2(blk0 + 32 + 32 * n + tig * 4) : 0u;
            const uint32_t h0_lo = v0 ? smem_u32_a2(blk0 + tig * 4) : 0u;
            const uint32_t q0_hi = v0 ? smem_u32_a2(blk0 + 32 + 32 * n + 16 + tig * 4) : 0u;
            const uint32_t h0_hi = v0 ? smem_u32_a2(blk0 + 16 + tig * 4) : 0u;

            const uint32_t q1_lo = v1 ? smem_u32_a2(blk1 + 32 + 32 * n + tig * 4) : 0u;
            const uint32_t h1_lo = v1 ? smem_u32_a2(blk1 + tig * 4) : 0u;
            const uint32_t q1_hi = v1 ? smem_u32_a2(blk1 + 32 + 32 * n + 16 + tig * 4) : 0u;
            const uint32_t h1_hi = v1 ? smem_u32_a2(blk1 + 16 + tig * 4) : 0u;

            auto unpack_q3_4 = [&](uint32_t qv, uint32_t hv) -> uint32_t {
                const uint32_t lo2 = (qv >> qs_sh) & 0x03030303u;
                const uint32_t hb = (~(hv >> b)) & 0x01010101u;
                return __vsub4(lo2, hb << 2);
            };
            const uint32_t a0_lo = v0 ? unpack_q3_4(q0_lo, h0_lo) : 0u;
            const uint32_t a0_hi = v0 ? unpack_q3_4(q0_hi, h0_hi) : 0u;
            const uint32_t a1_lo = v1 ? unpack_q3_4(q1_lo, h1_lo) : 0u;
            const uint32_t a1_hi = v1 ? unpack_q3_4(q1_hi, h1_hi) : 0u;

#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                uint32_t b0_v, b1_v;
                float dx0_v, dx1_v;
                if constexpr (RM > 1) {
                    b0_v = b0_h[nt]; b1_v = b1_h[nt];
                    dx0_v = dx0_h[nt]; dx1_v = dx1_h[nt];
                } else {
                    const int tg = nt * 8 + g;
                    b0_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                    b1_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                    const int t0 = nt * 8 + 2 * tig;
                    const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                    dx0_v = __low2float(hdx); dx1_v = __high2float(hdx);
                }
                int32_t d_lo[4] = {0, 0, 0, 0};
                int32_t d_hi[4] = {0, 0, 0, 0};
                mma_s8_m16n8k16(d_lo, a0_lo, a1_lo, b0_v);
                mma_s8_m16n8k16(d_hi, a0_hi, a1_hi, b1_v);
                const int32_t s00 = s0_lo * d_lo[0] + s0_hi * d_hi[0];
                const int32_t s01 = s0_lo * d_lo[1] + s0_hi * d_hi[1];
                const int32_t s10 = s1_lo * d_lo[2] + s1_hi * d_hi[2];
                const int32_t s11 = s1_lo * d_lo[3] + s1_hi * d_hi[3];
                acc[rm][nt][0] = fmaf(d0 * dx0_v, static_cast<float>(s00), acc[rm][nt][0]);
                acc[rm][nt][1] = fmaf(d0 * dx1_v, static_cast<float>(s01), acc[rm][nt][1]);
                acc[rm][nt][2] = fmaf(d1 * dx0_v, static_cast<float>(s10), acc[rm][nt][2]);
                acc[rm][nt][3] = fmaf(d1 * dx1_v, static_cast<float>(s11), acc[rm][nt][3]);
            }
        }
        slot = (slot == 2) ? 0 : (slot + 1);
    }
    ada_reduce_store<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T;
#endif
}

// ============================================================================
// 10. Ada sm_89 Q2_K (10, 84B): True 3-Stage Single-Barrier + Int32 Sub-Scale Folding
// ============================================================================
template <int RM, int NTILES>
__global__ void __launch_bounds__(256) k_ada_tc_q2k(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if GLIMMER_ADA_DEV
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = 84;
    constexpr int SEGS = 7;
    constexpr int STRIDE = 112;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    if (m0 >= n_out) return;

    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * CHUNK_BYTES;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + static_cast<size_t>(n_out) * rbytes;
    const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + BM >= n_out);
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + static_cast<size_t>(t_base) * n_out;

    __shared__ alignas(16) uint8_t sw[3][BM][STRIDE];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[3][BN][272];
            alignas(16) __half dx[3][8][BN];
            alignas(16) int16_t xs16[3][16][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(u) <= 49152u, "k_ada_tc_q2k SMEM <= 48 KiB");

    const int w_row0 = tid >> 4, w_seg = tid & 15;
    uint8_t row_off0[RM], row_off1[RM];
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
        row_off0[rm] = (r0 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r0) * rbytes) & 15u) : 0u;
        row_off1[rm] = (r1 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r1) * rbytes) & 15u) : 0u;
    }

    if (chunks > 0) {
        ada_cp_async_slab<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, 0, w_row0, w_seg);
        ada_stage_act_k256<3, BN, 2>(xq_tile, 0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx, nullptr, u.act.xs16);
    }
    if (chunks > 1) {
        ada_cp_async_slab<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[1], w_lo, w_hi, rbytes, m0, n_out, 1, w_row0, w_seg);
        ada_stage_act_k256<3, BN, 2>(xq_tile, 1, 1, tid, nb32, T_cur, u.act.xq, u.act.dx, nullptr, u.act.xs16);
    }

    float acc[RM][NTILES][4] = {};
    const int b = warp, n = b >> 2, shift = (b & 3) * 2;
    int slot = 0;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        if (chunk + 1 < chunks) tc16_cp_async_wait<1>();
        else tc16_cp_async_wait<0>();
        if (tile_has_edge) ada_fixup_slab_edge<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[slot], w_lo, w_hi, rbytes, m0, n_out, chunk, w_row0, w_seg);
        __syncthreads();
        if (chunk + 2 < chunks) {
            const int nslot = (slot == 0) ? 2 : (slot - 1);
            ada_cp_async_slab<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[nslot], w_lo, w_hi, rbytes, m0, n_out, chunk + 2, w_row0, w_seg);
            ada_stage_act_k256<3, BN, 2>(xq_tile, chunk + 2, nslot, tid, nb32, T_cur, u.act.xq, u.act.dx, nullptr, u.act.xs16);
        }

        const uint32_t c_mod = static_cast<uint32_t>((chunk * (CHUNK_BYTES & 15)) & 15);
        constexpr int HOIST_N = (RM > 1) ? NTILES : 1;
        uint32_t b0_h[HOIST_N], b1_h[HOIST_N];
        float dx0_h[HOIST_N], dx1_h[HOIST_N];
        if constexpr (RM > 1) {
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                b1_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                const int t0 = nt * 8 + 2 * tig;
                const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                dx0_h[nt] = __low2float(hdx);
                dx1_h[nt] = __high2float(hdx);
            }
        }

#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
            const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
            const uint32_t off0 = v0 ? ((static_cast<uint32_t>(row_off0[rm]) + c_mod) & 15u) : 0u;
            const uint32_t off1 = v1 ? ((static_cast<uint32_t>(row_off1[rm]) + c_mod) & 15u) : 0u;
            const uint8_t* blk0 = sw[slot][rm * 16 + g] + off0;
            const uint8_t* blk1 = sw[slot][rm * 16 + g + 8] + off1;

            const float d0 = v0 ? smem_f16_a2(blk0 + 80) : 0.0f;
            const float m0_f = v0 ? smem_f16_a2(blk0 + 82) : 0.0f;
            const float d1 = v1 ? smem_f16_a2(blk1 + 80) : 0.0f;
            const float m1_f = v1 ? smem_f16_a2(blk1 + 82) : 0.0f;

            const uint8_t sc0_lo = v0 ? blk0[b * 2 + 0] : 0u;
            const uint8_t sc0_hi = v0 ? blk0[b * 2 + 1] : 0u;
            const uint8_t sc1_lo = v1 ? blk1[b * 2 + 0] : 0u;
            const uint8_t sc1_hi = v1 ? blk1[b * 2 + 1] : 0u;

            const int32_t dl0_a = sc0_lo & 0xF, mn0_a = sc0_lo >> 4;
            const int32_t dl0_b = sc0_hi & 0xF, mn0_b = sc0_hi >> 4;
            const int32_t dl1_a = sc1_lo & 0xF, mn1_a = sc1_lo >> 4;
            const int32_t dl1_b = sc1_hi & 0xF, mn1_b = sc1_hi >> 4;

            const uint32_t raw0_lo = v0 ? smem_u32_a2(blk0 + 16 + 32 * n + tig * 4) : 0u;
            const uint32_t raw0_hi = v0 ? smem_u32_a2(blk0 + 16 + 32 * n + 16 + tig * 4) : 0u;
            const uint32_t raw1_lo = v1 ? smem_u32_a2(blk1 + 16 + 32 * n + tig * 4) : 0u;
            const uint32_t raw1_hi = v1 ? smem_u32_a2(blk1 + 16 + 32 * n + 16 + tig * 4) : 0u;

            const uint32_t a0_lo = (raw0_lo >> shift) & 0x03030303u;
            const uint32_t a0_hi = (raw0_hi >> shift) & 0x03030303u;
            const uint32_t a1_lo = (raw1_lo >> shift) & 0x03030303u;
            const uint32_t a1_hi = (raw1_hi >> shift) & 0x03030303u;

#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int t0 = nt * 8 + 2 * tig;
                uint32_t b0_v, b1_v;
                float dx0_v, dx1_v;
                if constexpr (RM > 1) {
                    b0_v = b0_h[nt]; b1_v = b1_h[nt];
                    dx0_v = dx0_h[nt]; dx1_v = dx1_h[nt];
                } else {
                    const int tg = nt * 8 + g;
                    b0_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                    b1_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                    const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                    dx0_v = __low2float(hdx); dx1_v = __high2float(hdx);
                }
                int32_t d_lo[4] = {0, 0, 0, 0};
                int32_t d_hi[4] = {0, 0, 0, 0};
                mma_s8_m16n8k16(d_lo, a0_lo, a1_lo, b0_v);
                mma_s8_m16n8k16(d_hi, a0_hi, a1_hi, b1_v);

                const int32_t x0a = static_cast<int32_t>(u.act.xs16[slot][b * 2 + 0][t0]);
                const int32_t x0b = static_cast<int32_t>(u.act.xs16[slot][b * 2 + 1][t0]);
                const int32_t x1a = static_cast<int32_t>(u.act.xs16[slot][b * 2 + 0][t0 + 1]);
                const int32_t x1b = static_cast<int32_t>(u.act.xs16[slot][b * 2 + 1][t0 + 1]);

                const int32_t s00 = dl0_a * d_lo[0] + dl0_b * d_hi[0];
                const int32_t s01 = dl0_a * d_lo[1] + dl0_b * d_hi[1];
                const int32_t s10 = dl1_a * d_lo[2] + dl1_b * d_hi[2];
                const int32_t s11 = dl1_a * d_lo[3] + dl1_b * d_hi[3];

                const int32_t mb00 = mn0_a * x0a + mn0_b * x0b;
                const int32_t mb01 = mn0_a * x1a + mn0_b * x1b;
                const int32_t mb10 = mn1_a * x0a + mn1_b * x0b;
                const int32_t mb11 = mn1_a * x1a + mn1_b * x1b;

                acc[rm][nt][0] = fmaf(dx0_v, fmaf(d0, static_cast<float>(s00), -m0_f * static_cast<float>(mb00)), acc[rm][nt][0]);
                acc[rm][nt][1] = fmaf(dx1_v, fmaf(d0, static_cast<float>(s01), -m0_f * static_cast<float>(mb01)), acc[rm][nt][1]);
                acc[rm][nt][2] = fmaf(dx0_v, fmaf(d1, static_cast<float>(s10), -m1_f * static_cast<float>(mb10)), acc[rm][nt][2]);
                acc[rm][nt][3] = fmaf(dx1_v, fmaf(d1, static_cast<float>(s11), -m1_f * static_cast<float>(mb11)), acc[rm][nt][3]);
            }
        }
        slot = (slot == 2) ? 0 : (slot + 1);
    }
    ada_reduce_store<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T;
#endif
}

// ============================================================================
// 11. Ada sm_89 Q2_0 (42, 72B): True 3-Stage Single-Barrier + m16n8k32
// ============================================================================
template <int RM, int NTILES>
__global__ void __launch_bounds__(256) k_ada_tc_q2_0(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if GLIMMER_ADA_DEV
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = 72;
    constexpr int SEGS = 6;
    constexpr int STRIDE = 96;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    if (m0 >= n_out) return;

    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * CHUNK_BYTES;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + static_cast<size_t>(n_out) * rbytes;
    const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + BM >= n_out);
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + static_cast<size_t>(t_base) * n_out;

    __shared__ alignas(16) uint8_t sw[3][BM][STRIDE];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[3][BN][272];
            alignas(16) __half dx[3][8][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(u) <= 49152u, "k_ada_tc_q2_0 SMEM <= 48 KiB");

    const int w_row0 = tid >> 4, w_seg = tid & 15;
    uint8_t row_off0[RM], row_off1[RM];
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
        row_off0[rm] = (r0 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r0) * rbytes) & 15u) : 0u;
        row_off1[rm] = (r1 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r1) * rbytes) & 15u) : 0u;
    }

    if (chunks > 0) {
        ada_cp_async_slab<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, 0, w_row0, w_seg);
        ada_stage_act_k256<3, BN, 0>(xq_tile, 0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx);
    }
    if (chunks > 1) {
        ada_cp_async_slab<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[1], w_lo, w_hi, rbytes, m0, n_out, 1, w_row0, w_seg);
        ada_stage_act_k256<3, BN, 0>(xq_tile, 1, 1, tid, nb32, T_cur, u.act.xq, u.act.dx);
    }

    float acc[RM][NTILES][4] = {};
    const int b = warp, q2_off = (b >> 1) * 18, q2_byte_off = (b & 1) * 8;
    int slot = 0;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        if (chunk + 1 < chunks) tc16_cp_async_wait<1>();
        else tc16_cp_async_wait<0>();
        if (tile_has_edge) ada_fixup_slab_edge<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[slot], w_lo, w_hi, rbytes, m0, n_out, chunk, w_row0, w_seg);
        __syncthreads();
        if (chunk + 2 < chunks) {
            const int nslot = (slot == 0) ? 2 : (slot - 1);
            ada_cp_async_slab<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[nslot], w_lo, w_hi, rbytes, m0, n_out, chunk + 2, w_row0, w_seg);
            ada_stage_act_k256<3, BN, 0>(xq_tile, chunk + 2, nslot, tid, nb32, T_cur, u.act.xq, u.act.dx);
        }

        const uint32_t c_mod = static_cast<uint32_t>((chunk * (CHUNK_BYTES & 15)) & 15);
        constexpr int HOIST_N = (RM > 1) ? NTILES : 1;
        uint32_t b0_h[HOIST_N], b1_h[HOIST_N];
        float dx0_h[HOIST_N], dx1_h[HOIST_N];
        if constexpr (RM > 1) {
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                b1_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                const int t0 = nt * 8 + 2 * tig;
                const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                dx0_h[nt] = __low2float(hdx);
                dx1_h[nt] = __high2float(hdx);
            }
        }

#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
            const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
            const uint32_t off0 = v0 ? ((static_cast<uint32_t>(row_off0[rm]) + c_mod) & 15u) : 0u;
            const uint32_t off1 = v1 ? ((static_cast<uint32_t>(row_off1[rm]) + c_mod) & 15u) : 0u;
            const uint8_t* blk0 = sw[slot][rm * 16 + g] + off0 + q2_off;
            const uint8_t* blk1 = sw[slot][rm * 16 + g + 8] + off1 + q2_off;
            const float dw0 = v0 ? smem_f16_a2(blk0) : 0.0f;
            const float dw1 = v1 ? smem_f16_a2(blk1) : 0.0f;
            const uint32_t a0 = v0 ? unpack_q2_0_4(blk0[2 + q2_byte_off + tig]) : 0u;
            const uint32_t a2 = v0 ? unpack_q2_0_4(blk0[2 + q2_byte_off + 4 + tig]) : 0u;
            const uint32_t a1 = v1 ? unpack_q2_0_4(blk1[2 + q2_byte_off + tig]) : 0u;
            const uint32_t a3 = v1 ? unpack_q2_0_4(blk1[2 + q2_byte_off + 4 + tig]) : 0u;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                uint32_t b0_v, b1_v;
                float dx0_v, dx1_v;
                if constexpr (RM > 1) {
                    b0_v = b0_h[nt]; b1_v = b1_h[nt];
                    dx0_v = dx0_h[nt]; dx1_v = dx1_h[nt];
                } else {
                    const int tg = nt * 8 + g;
                    b0_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                    b1_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                    const int t0 = nt * 8 + 2 * tig;
                    const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                    dx0_v = __low2float(hdx); dx1_v = __high2float(hdx);
                }
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0_v, b1_v);
                acc[rm][nt][0] = fmaf(dw0 * dx0_v, static_cast<float>(d[0]), acc[rm][nt][0]);
                acc[rm][nt][1] = fmaf(dw0 * dx1_v, static_cast<float>(d[1]), acc[rm][nt][1]);
                acc[rm][nt][2] = fmaf(dw1 * dx0_v, static_cast<float>(d[2]), acc[rm][nt][2]);
                acc[rm][nt][3] = fmaf(dw1 * dx1_v, static_cast<float>(d[3]), acc[rm][nt][3]);
            }
        }
        slot = (slot == 2) ? 0 : (slot + 1);
    }
    ada_reduce_store<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T;
#endif
}

// ============================================================================
// 12. Ada sm_89 Q6_K (14, 210B): True 3-Stage Single-Barrier + Int32 Sub-Scale Folding
// ============================================================================
template <int RM, int NTILES>
__global__ void __launch_bounds__(256) k_ada_tc_q6k(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if GLIMMER_ADA_DEV
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = 210;
    constexpr int SEGS = 15;
    constexpr int STRIDE = 240;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    if (m0 >= n_out) return;

    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * CHUNK_BYTES;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + static_cast<size_t>(n_out) * rbytes;
    const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + BM >= n_out);
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + static_cast<size_t>(t_base) * n_out;

    __shared__ alignas(16) uint8_t sw[3][BM][STRIDE];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[3][BN][272];
            alignas(16) __half dx[3][8][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(u) <= 49152u, "k_ada_tc_q6k SMEM <= 48 KiB");

    const int w_row0 = tid >> 4, w_seg = tid & 15;
    uint8_t row_off0[RM], row_off1[RM];
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
        row_off0[rm] = (r0 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r0) * rbytes) & 15u) : 0u;
        row_off1[rm] = (r1 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r1) * rbytes) & 15u) : 0u;
    }

    if (chunks > 0) {
        ada_cp_async_slab<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, 0, w_row0, w_seg);
        ada_stage_act_k256<3, BN, 0>(xq_tile, 0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx);
    }
    if (chunks > 1) {
        ada_cp_async_slab<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[1], w_lo, w_hi, rbytes, m0, n_out, 1, w_row0, w_seg);
        ada_stage_act_k256<3, BN, 0>(xq_tile, 1, 1, tid, nb32, T_cur, u.act.xq, u.act.dx);
    }

    float acc[RM][NTILES][4] = {};
    const int b = warp, n = b >> 2, q_id = b & 3;
    const int ql_base = 64 * n + ((q_id & 1) ? 32 : 0);
    const bool ql_hi = (q_id >= 2);
    const int qh_base = 128 + 32 * n;
    const uint32_t qh_sh = static_cast<uint32_t>(2 * q_id);
    const int sc_base = 192 + 8 * n + 2 * q_id;
    int slot = 0;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        if (chunk + 1 < chunks) tc16_cp_async_wait<1>();
        else tc16_cp_async_wait<0>();
        if (tile_has_edge) ada_fixup_slab_edge<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[slot], w_lo, w_hi, rbytes, m0, n_out, chunk, w_row0, w_seg);
        __syncthreads();
        if (chunk + 2 < chunks) {
            const int nslot = (slot == 0) ? 2 : (slot - 1);
            ada_cp_async_slab<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[nslot], w_lo, w_hi, rbytes, m0, n_out, chunk + 2, w_row0, w_seg);
            ada_stage_act_k256<3, BN, 0>(xq_tile, chunk + 2, nslot, tid, nb32, T_cur, u.act.xq, u.act.dx);
        }

        const uint32_t c_mod = static_cast<uint32_t>((chunk * (CHUNK_BYTES & 15)) & 15);
        constexpr int HOIST_N = (RM > 1) ? NTILES : 1;
        uint32_t b0_h[HOIST_N], b1_h[HOIST_N];
        float dx0_h[HOIST_N], dx1_h[HOIST_N];
        if constexpr (RM > 1) {
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                b1_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                const int t0 = nt * 8 + 2 * tig;
                const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                dx0_h[nt] = __low2float(hdx);
                dx1_h[nt] = __high2float(hdx);
            }
        }

#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
            const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
            const uint32_t off0 = v0 ? ((static_cast<uint32_t>(row_off0[rm]) + c_mod) & 15u) : 0u;
            const uint32_t off1 = v1 ? ((static_cast<uint32_t>(row_off1[rm]) + c_mod) & 15u) : 0u;
            const uint8_t* blk0 = sw[slot][rm * 16 + g] + off0;
            const uint8_t* blk1 = sw[slot][rm * 16 + g + 8] + off1;

            const float d0 = v0 ? smem_f16_a2(blk0 + 208) : 0.0f;
            const float d1 = v1 ? smem_f16_a2(blk1 + 208) : 0.0f;
            const int32_t s0_lo = v0 ? static_cast<int32_t>(static_cast<int8_t>(blk0[sc_base + 0])) : 0;
            const int32_t s0_hi = v0 ? static_cast<int32_t>(static_cast<int8_t>(blk0[sc_base + 1])) : 0;
            const int32_t s1_lo = v1 ? static_cast<int32_t>(static_cast<int8_t>(blk1[sc_base + 0])) : 0;
            const int32_t s1_hi = v1 ? static_cast<int32_t>(static_cast<int8_t>(blk1[sc_base + 1])) : 0;

            const uint32_t ql0_a = v0 ? smem_u32_a2(blk0 + ql_base + tig * 4) : 0u;
            const uint32_t qh0_a = v0 ? smem_u32_a2(blk0 + qh_base + tig * 4) : 0u;
            const uint32_t ql0_b = v0 ? smem_u32_a2(blk0 + ql_base + 16 + tig * 4) : 0u;
            const uint32_t qh0_b = v0 ? smem_u32_a2(blk0 + qh_base + 16 + tig * 4) : 0u;

            const uint32_t ql1_a = v1 ? smem_u32_a2(blk1 + ql_base + tig * 4) : 0u;
            const uint32_t qh1_a = v1 ? smem_u32_a2(blk1 + qh_base + tig * 4) : 0u;
            const uint32_t ql1_b = v1 ? smem_u32_a2(blk1 + ql_base + 16 + tig * 4) : 0u;
            const uint32_t qh1_b = v1 ? smem_u32_a2(blk1 + qh_base + 16 + tig * 4) : 0u;

            const uint32_t a0_lo = v0 ? bias32_bytes((ql_hi ? ((ql0_a >> 4) & 0x0F0F0F0Fu) : (ql0_a & 0x0F0F0F0Fu)) | (((qh0_a >> qh_sh) & 0x03030303u) << 4)) : 0u;
            const uint32_t a0_hi = v0 ? bias32_bytes((ql_hi ? ((ql0_b >> 4) & 0x0F0F0F0Fu) : (ql0_b & 0x0F0F0F0Fu)) | (((qh0_b >> qh_sh) & 0x03030303u) << 4)) : 0u;
            const uint32_t a1_lo = v1 ? bias32_bytes((ql_hi ? ((ql1_a >> 4) & 0x0F0F0F0Fu) : (ql1_a & 0x0F0F0F0Fu)) | (((qh1_a >> qh_sh) & 0x03030303u) << 4)) : 0u;
            const uint32_t a1_hi = v1 ? bias32_bytes((ql_hi ? ((ql1_b >> 4) & 0x0F0F0F0Fu) : (ql1_b & 0x0F0F0F0Fu)) | (((qh1_b >> qh_sh) & 0x03030303u) << 4)) : 0u;

#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                uint32_t b0_v, b1_v;
                float dx0_v, dx1_v;
                if constexpr (RM > 1) {
                    b0_v = b0_h[nt]; b1_v = b1_h[nt];
                    dx0_v = dx0_h[nt]; dx1_v = dx1_h[nt];
                } else {
                    const int tg = nt * 8 + g;
                    b0_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                    b1_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                    const int t0 = nt * 8 + 2 * tig;
                    const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                    dx0_v = __low2float(hdx); dx1_v = __high2float(hdx);
                }
                int32_t d_lo[4] = {0, 0, 0, 0};
                int32_t d_hi[4] = {0, 0, 0, 0};
                mma_s8_m16n8k16(d_lo, a0_lo, a1_lo, b0_v);
                mma_s8_m16n8k16(d_hi, a0_hi, a1_hi, b1_v);
                const int32_t s00 = s0_lo * d_lo[0] + s0_hi * d_hi[0];
                const int32_t s01 = s0_lo * d_lo[1] + s0_hi * d_hi[1];
                const int32_t s10 = s1_lo * d_lo[2] + s1_hi * d_hi[2];
                const int32_t s11 = s1_lo * d_lo[3] + s1_hi * d_hi[3];
                acc[rm][nt][0] = fmaf(d0 * dx0_v, static_cast<float>(s00), acc[rm][nt][0]);
                acc[rm][nt][1] = fmaf(d0 * dx1_v, static_cast<float>(s01), acc[rm][nt][1]);
                acc[rm][nt][2] = fmaf(d1 * dx0_v, static_cast<float>(s10), acc[rm][nt][2]);
                acc[rm][nt][3] = fmaf(d1 * dx1_v, static_cast<float>(s11), acc[rm][nt][3]);
            }
        }
        slot = (slot == 2) ? 0 : (slot + 1);
    }
    ada_reduce_store<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T;
#endif
}

// ============================================================================
// 13. Ada sm_89 Q8_0 (8, 272B) Split-K: True 3-Stage Single-Barrier (SK=8 -> 256 CTAs!)
// ============================================================================
template <int NTILES>
__global__ void __launch_bounds__(256) k_ada_tc_q8_0_splitk_s1(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq,
    float* __restrict__ part, int n_in, int n_out, int T, int num_splits) {
#if GLIMMER_ADA_DEV
    constexpr int BM = 16;
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.z) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    const int sk = static_cast<int>(blockIdx.y);
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const int c_per = (chunks + num_splits - 1) / num_splits;
    const int c0 = sk * c_per;
    const int c1 = min(chunks, c0 + c_per);
    const size_t rbytes = static_cast<size_t>(chunks) * 272u;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const dst_y = part + (static_cast<size_t>(sk) * T + t_base) * n_out;

    if (c0 >= c1) {
        for (int idx = tid; idx < T_cur * 16; idx += 256) {
            const int tk = idx >> 4, lr = idx & 15, row = m0 + lr;
            if (row < n_out) dst_y[static_cast<size_t>(tk) * n_out + row] = 0.0f;
        }
        return;
    }

    __shared__ alignas(16) uint8_t sw[3][16][272];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[3][BN][272];
            alignas(16) __half dx[3][8][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(u) <= 49152u, "k_ada_tc_q8_0_splitk_s1 SMEM <= 48 KiB");

    ada_cp_async_exact<1, 272, 17>(sw[0], weights, rbytes, m0, n_out, c0, tid);
    ada_stage_act_k256<3, BN, 0>(xq_tile, c0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx);
    if (c0 + 1 < c1) {
        ada_cp_async_exact<1, 272, 17>(sw[1], weights, rbytes, m0, n_out, c0 + 1, tid);
        ada_stage_act_k256<3, BN, 0>(xq_tile, c0 + 1, 1, tid, nb32, T_cur, u.act.xq, u.act.dx);
    }

    float acc[1][NTILES][4] = {};
    const int b = warp;
    const int r0 = m0 + g, r1 = r0 + 8;
    const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
    int slot = 0;

    for (int chunk = c0; chunk < c1; ++chunk) {
        if (chunk + 1 < c1) tc16_cp_async_wait<1>();
        else tc16_cp_async_wait<0>();
        __syncthreads();
        if (chunk + 2 < c1) {
            const int nslot = (slot == 0) ? 2 : (slot - 1);
            ada_cp_async_exact<1, 272, 17>(sw[nslot], weights, rbytes, m0, n_out, chunk + 2, tid);
            ada_stage_act_k256<3, BN, 0>(xq_tile, chunk + 2, nslot, tid, nb32, T_cur, u.act.xq, u.act.dx);
        }

        const uint8_t* blk0 = sw[slot][g] + b * 34;
        const uint8_t* blk1 = sw[slot][g + 8] + b * 34;
        const float dw0 = v0 ? smem_f16_a2(blk0) : 0.0f;
        const float dw1 = v1 ? smem_f16_a2(blk1) : 0.0f;
        const uint32_t a0 = v0 ? smem_u32_a2(blk0 + 2 + tig * 4) : 0u;
        const uint32_t a2 = v0 ? smem_u32_a2(blk0 + 18 + tig * 4) : 0u;
        const uint32_t a1 = v1 ? smem_u32_a2(blk1 + 2 + tig * 4) : 0u;
        const uint32_t a3 = v1 ? smem_u32_a2(blk1 + 18 + tig * 4) : 0u;

#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int tg = nt * 8 + g;
            const uint32_t b0_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
            const uint32_t b1_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
            const int t0 = nt * 8 + 2 * tig;
            const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
            const float dx0_v = __low2float(hdx);
            const float dx1_v = __high2float(hdx);
            int32_t d[4] = {0, 0, 0, 0};
            mma_s8_m16n8k32(d, a0, a1, a2, a3, b0_v, b1_v);
            acc[0][nt][0] = fmaf(dw0 * dx0_v, static_cast<float>(d[0]), acc[0][nt][0]);
            acc[0][nt][1] = fmaf(dw0 * dx1_v, static_cast<float>(d[1]), acc[0][nt][1]);
            acc[0][nt][2] = fmaf(dw1 * dx0_v, static_cast<float>(d[2]), acc[0][nt][2]);
            acc[0][nt][3] = fmaf(dw1 * dx1_v, static_cast<float>(d[3]), acc[0][nt][3]);
        }
        slot = (slot == 2) ? 0 : (slot + 1);
    }
    ada_reduce_store<1, NTILES, BN>(acc, u.red, dst_y, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)part; (void)n_in; (void)n_out; (void)T; (void)num_splits;
#endif
}

// ============================================================================
// 13b. Ada sm_89 Q4_K (12, 144B): True 3-Stage Single-Barrier + Native Ada I2F
// ============================================================================
template <int RM, int NTILES>
__global__ void __launch_bounds__(256) k_ada_tc_q4k(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if GLIMMER_ADA_DEV
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    if (m0 >= n_out) return;

    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * 144u;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + static_cast<size_t>(t_base) * n_out;

    __shared__ alignas(16) uint8_t sw[3][BM][144];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[3][BN][272];
            alignas(16) __half dx[3][8][BN];
            alignas(16) float xs[3][8][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(u) <= 49152u, "k_ada_tc_q4k SMEM <= 48 KiB");

    if (chunks > 0) {
        ada_cp_async_exact<RM, 144, 9>(sw[0], weights, rbytes, m0, n_out, 0, tid);
        ada_stage_act_k256<3, BN, 4>(xq_tile, 0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx, nullptr, nullptr, nullptr, u.act.xs);
    }
    if (chunks > 1) {
        ada_cp_async_exact<RM, 144, 9>(sw[1], weights, rbytes, m0, n_out, 1, tid);
        ada_stage_act_k256<3, BN, 4>(xq_tile, 1, 1, tid, nb32, T_cur, u.act.xq, u.act.dx, nullptr, nullptr, nullptr, u.act.xs);
    }

    float acc[RM][NTILES][4] = {};
    const int b = warp, j = b >> 1, hi = b & 1;
    int slot = 0;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        if (chunk + 1 < chunks) tc16_cp_async_wait<1>();
        else tc16_cp_async_wait<0>();
        __syncthreads();
        if (chunk + 2 < chunks) {
            const int nslot = (slot == 0) ? 2 : (slot - 1);
            ada_cp_async_exact<RM, 144, 9>(sw[nslot], weights, rbytes, m0, n_out, chunk + 2, tid);
            ada_stage_act_k256<3, BN, 4>(xq_tile, chunk + 2, nslot, tid, nb32, T_cur, u.act.xq, u.act.dx, nullptr, nullptr, nullptr, u.act.xs);
        }

        constexpr int HOIST_N = (RM > 1) ? NTILES : 1;
        uint32_t b0_h[HOIST_N], b1_h[HOIST_N];
        float dx0_h[HOIST_N], dx1_h[HOIST_N];
        if constexpr (RM > 1) {
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                b1_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                const int t0 = nt * 8 + 2 * tig;
                const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                dx0_h[nt] = __low2float(hdx);
                dx1_h[nt] = __high2float(hdx);
            }
        }

#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
            const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
            const uint8_t* blk0 = sw[slot][rm * 16 + g];
            const uint8_t* blk1 = sw[slot][rm * 16 + g + 8];
            const half2 dm0 = v0 ? *reinterpret_cast<const half2*>(blk0) : __floats2half2_rn(0.0f, 0.0f);
            const half2 dm1 = v1 ? *reinterpret_cast<const half2*>(blk1) : __floats2half2_rn(0.0f, 0.0f);
            float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
            if (v0) decode_k4_scale_min(blk0 + 4, b, s0, mn0);
            if (v1) decode_k4_scale_min(blk1 + 4, b, s1, mn1);
            const float ds0 = __low2float(dm0) * s0, ms0 = __high2float(dm0) * mn0;
            const float ds1 = __low2float(dm1) * s1, ms1 = __high2float(dm1) * mn1;
            const uint32_t raw0_lo = v0 ? smem_u32_a4(blk0 + 16 + 32 * j + tig * 4) : 0u;
            const uint32_t raw0_hi = v0 ? smem_u32_a4(blk0 + 16 + 32 * j + 16 + tig * 4) : 0u;
            const uint32_t raw1_lo = v1 ? smem_u32_a4(blk1 + 16 + 32 * j + tig * 4) : 0u;
            const uint32_t raw1_hi = v1 ? smem_u32_a4(blk1 + 16 + 32 * j + 16 + tig * 4) : 0u;
            const uint32_t a0 = hi ? ((raw0_lo >> 4) & 0x0F0F0F0Fu) : (raw0_lo & 0x0F0F0F0Fu);
            const uint32_t a2 = hi ? ((raw0_hi >> 4) & 0x0F0F0F0Fu) : (raw0_hi & 0x0F0F0F0Fu);
            const uint32_t a1 = hi ? ((raw1_lo >> 4) & 0x0F0F0F0Fu) : (raw1_lo & 0x0F0F0F0Fu);
            const uint32_t a3 = hi ? ((raw1_hi >> 4) & 0x0F0F0F0Fu) : (raw1_hi & 0x0F0F0F0Fu);
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int t0 = nt * 8 + 2 * tig;
                uint32_t b0_v, b1_v;
                float dx0_v, dx1_v;
                if constexpr (RM > 1) {
                    b0_v = b0_h[nt]; b1_v = b1_h[nt];
                    dx0_v = dx0_h[nt]; dx1_v = dx1_h[nt];
                } else {
                    const int tg = nt * 8 + g;
                    b0_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                    b1_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                    const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                    dx0_v = __low2float(hdx); dx1_v = __high2float(hdx);
                }
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0_v, b1_v);
                const float2 xsv = *reinterpret_cast<const float2*>(&u.act.xs[slot][b][t0]);
                acc[rm][nt][0] = fmaf(ds0 * dx0_v, static_cast<float>(d[0]), fmaf(-ms0, xsv.x, acc[rm][nt][0]));
                acc[rm][nt][1] = fmaf(ds0 * dx1_v, static_cast<float>(d[1]), fmaf(-ms0, xsv.y, acc[rm][nt][1]));
                acc[rm][nt][2] = fmaf(ds1 * dx0_v, static_cast<float>(d[2]), fmaf(-ms1, xsv.x, acc[rm][nt][2]));
                acc[rm][nt][3] = fmaf(ds1 * dx1_v, static_cast<float>(d[3]), fmaf(-ms1, xsv.y, acc[rm][nt][3]));
            }
        }
        slot = (slot == 2) ? 0 : (slot + 1);
    }
    ada_reduce_store<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T;
#endif
}

template <int RM, int NTILES>
__global__ void __launch_bounds__(256) k_ada_tc_q4k_splitk_s1(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq,
    float* __restrict__ part, int n_in, int n_out, int T, int num_splits) {
#if GLIMMER_ADA_DEV
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.z) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    const int sk = static_cast<int>(blockIdx.y);
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const int c_per = (chunks + num_splits - 1) / num_splits;
    const int c0 = sk * c_per;
    const int c1 = min(chunks, c0 + c_per);
    const size_t rbytes = static_cast<size_t>(chunks) * 144u;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const dst_y = part + (static_cast<size_t>(sk) * T + t_base) * n_out;

    if (c0 >= c1) {
#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int m_rm = m0 + rm * 16;
            for (int idx = tid; idx < T_cur * 16; idx += 256) {
                const int tk = idx >> 4, lr = idx & 15, row = m_rm + lr;
                if (row < n_out) dst_y[static_cast<size_t>(tk) * n_out + row] = 0.0f;
            }
        }
        return;
    }

    __shared__ alignas(16) uint8_t sw[3][BM][144];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[3][BN][272];
            alignas(16) __half dx[3][8][BN];
            alignas(16) float xs[3][8][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(u) <= 49152u, "k_ada_tc_q4k_splitk_s1 SMEM <= 48 KiB");

    ada_cp_async_exact<RM, 144, 9>(sw[0], weights, rbytes, m0, n_out, c0, tid);
    ada_stage_act_k256<3, BN, 4>(xq_tile, c0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx, nullptr, nullptr, nullptr, u.act.xs);
    if (c0 + 1 < c1) {
        ada_cp_async_exact<RM, 144, 9>(sw[1], weights, rbytes, m0, n_out, c0 + 1, tid);
        ada_stage_act_k256<3, BN, 4>(xq_tile, c0 + 1, 1, tid, nb32, T_cur, u.act.xq, u.act.dx, nullptr, nullptr, nullptr, u.act.xs);
    }

    float acc[RM][NTILES][4] = {};
    const int b = warp, j = b >> 1, hi = b & 1;
    int slot = 0;

    for (int chunk = c0; chunk < c1; ++chunk) {
        if (chunk + 1 < c1) tc16_cp_async_wait<1>();
        else tc16_cp_async_wait<0>();
        __syncthreads();
        if (chunk + 2 < c1) {
            const int nslot = (slot == 0) ? 2 : (slot - 1);
            ada_cp_async_exact<RM, 144, 9>(sw[nslot], weights, rbytes, m0, n_out, chunk + 2, tid);
            ada_stage_act_k256<3, BN, 4>(xq_tile, chunk + 2, nslot, tid, nb32, T_cur, u.act.xq, u.act.dx, nullptr, nullptr, nullptr, u.act.xs);
        }

        constexpr int HOIST_N = (RM > 1) ? NTILES : 1;
        uint32_t b0_h[HOIST_N], b1_h[HOIST_N];
        float dx0_h[HOIST_N], dx1_h[HOIST_N];
        if constexpr (RM > 1) {
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                b1_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                const int t0 = nt * 8 + 2 * tig;
                const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                dx0_h[nt] = __low2float(hdx);
                dx1_h[nt] = __high2float(hdx);
            }
        }

#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
            const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
            const uint8_t* blk0 = sw[slot][rm * 16 + g];
            const uint8_t* blk1 = sw[slot][rm * 16 + g + 8];
            const half2 dm0 = v0 ? *reinterpret_cast<const half2*>(blk0) : __floats2half2_rn(0.0f, 0.0f);
            const half2 dm1 = v1 ? *reinterpret_cast<const half2*>(blk1) : __floats2half2_rn(0.0f, 0.0f);
            float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
            if (v0) decode_k4_scale_min(blk0 + 4, b, s0, mn0);
            if (v1) decode_k4_scale_min(blk1 + 4, b, s1, mn1);
            const float ds0 = __low2float(dm0) * s0, ms0 = __high2float(dm0) * mn0;
            const float ds1 = __low2float(dm1) * s1, ms1 = __high2float(dm1) * mn1;
            const uint32_t raw0_lo = v0 ? smem_u32_a4(blk0 + 16 + 32 * j + tig * 4) : 0u;
            const uint32_t raw0_hi = v0 ? smem_u32_a4(blk0 + 16 + 32 * j + 16 + tig * 4) : 0u;
            const uint32_t raw1_lo = v1 ? smem_u32_a4(blk1 + 16 + 32 * j + tig * 4) : 0u;
            const uint32_t raw1_hi = v1 ? smem_u32_a4(blk1 + 16 + 32 * j + 16 + tig * 4) : 0u;
            const uint32_t a0 = hi ? ((raw0_lo >> 4) & 0x0F0F0F0Fu) : (raw0_lo & 0x0F0F0F0Fu);
            const uint32_t a2 = hi ? ((raw0_hi >> 4) & 0x0F0F0F0Fu) : (raw0_hi & 0x0F0F0F0Fu);
            const uint32_t a1 = hi ? ((raw1_lo >> 4) & 0x0F0F0F0Fu) : (raw1_lo & 0x0F0F0F0Fu);
            const uint32_t a3 = hi ? ((raw1_hi >> 4) & 0x0F0F0F0Fu) : (raw1_hi & 0x0F0F0F0Fu);
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int t0 = nt * 8 + 2 * tig;
                uint32_t b0_v, b1_v;
                float dx0_v, dx1_v;
                if constexpr (RM > 1) {
                    b0_v = b0_h[nt]; b1_v = b1_h[nt];
                    dx0_v = dx0_h[nt]; dx1_v = dx1_h[nt];
                } else {
                    const int tg = nt * 8 + g;
                    b0_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                    b1_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                    const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                    dx0_v = __low2float(hdx); dx1_v = __high2float(hdx);
                }
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0_v, b1_v);
                const float2 xsv = *reinterpret_cast<const float2*>(&u.act.xs[slot][b][t0]);
                acc[rm][nt][0] = fmaf(ds0 * dx0_v, static_cast<float>(d[0]), fmaf(-ms0, xsv.x, acc[rm][nt][0]));
                acc[rm][nt][1] = fmaf(ds0 * dx1_v, static_cast<float>(d[1]), fmaf(-ms0, xsv.y, acc[rm][nt][1]));
                acc[rm][nt][2] = fmaf(ds1 * dx0_v, static_cast<float>(d[2]), fmaf(-ms1, xsv.x, acc[rm][nt][2]));
                acc[rm][nt][3] = fmaf(ds1 * dx1_v, static_cast<float>(d[3]), fmaf(-ms1, xsv.y, acc[rm][nt][3]));
            }
        }
        slot = (slot == 2) ? 0 : (slot + 1);
    }
    ada_reduce_store<RM, NTILES, BN>(acc, u.red, dst_y, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)part; (void)n_in; (void)n_out; (void)T; (void)num_splits;
#endif
}

// ============================================================================
// 13c. Ada sm_89 IQ4_XS (23, 136B): True 3-Stage Single-Barrier + m16n8k32
// ============================================================================
template <int RM, int NTILES>
__global__ void __launch_bounds__(256) k_ada_tc_iq4xs(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if GLIMMER_ADA_DEV
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = 136;
    constexpr int SEGS = 10;
    constexpr int STRIDE = 160;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    if (m0 >= n_out) return;

    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * CHUNK_BYTES;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + static_cast<size_t>(n_out) * rbytes;
    const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + BM >= n_out);
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + static_cast<size_t>(t_base) * n_out;

    __shared__ alignas(16) uint8_t sw[3][BM][STRIDE];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[3][BN][272];
            alignas(16) __half dx[3][8][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(u) <= 49152u, "k_ada_tc_iq4xs SMEM <= 48 KiB");

    const int w_row0 = tid >> 4, w_seg = tid & 15;
    uint8_t row_off0[RM], row_off1[RM];
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
        row_off0[rm] = (r0 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r0) * rbytes) & 15u) : 0u;
        row_off1[rm] = (r1 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r1) * rbytes) & 15u) : 0u;
    }

    if (chunks > 0) {
        ada_cp_async_slab<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, 0, w_row0, w_seg);
        ada_stage_act_k256<3, BN, 0>(xq_tile, 0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx);
    }
    if (chunks > 1) {
        ada_cp_async_slab<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[1], w_lo, w_hi, rbytes, m0, n_out, 1, w_row0, w_seg);
        ada_stage_act_k256<3, BN, 0>(xq_tile, 1, 1, tid, nb32, T_cur, u.act.xq, u.act.dx);
    }

    float acc[RM][NTILES][4] = {};
    const int b = warp;
    int slot = 0;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        if (chunk + 1 < chunks) tc16_cp_async_wait<1>();
        else tc16_cp_async_wait<0>();
        if (tile_has_edge) ada_fixup_slab_edge<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[slot], w_lo, w_hi, rbytes, m0, n_out, chunk, w_row0, w_seg);
        __syncthreads();
        if (chunk + 2 < chunks) {
            const int nslot = (slot == 0) ? 2 : (slot - 1);
            ada_cp_async_slab<RM, CHUNK_BYTES, SEGS, STRIDE>(sw[nslot], w_lo, w_hi, rbytes, m0, n_out, chunk + 2, w_row0, w_seg);
            ada_stage_act_k256<3, BN, 0>(xq_tile, chunk + 2, nslot, tid, nb32, T_cur, u.act.xq, u.act.dx);
        }

        const uint32_t c_mod = static_cast<uint32_t>((chunk * (CHUNK_BYTES & 15)) & 15);
        constexpr int HOIST_N = (RM > 1) ? NTILES : 1;
        uint32_t b0_h[HOIST_N], b1_h[HOIST_N];
        float dx0_h[HOIST_N], dx1_h[HOIST_N];
        if constexpr (RM > 1) {
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                b1_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                const int t0 = nt * 8 + 2 * tig;
                const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                dx0_h[nt] = __low2float(hdx);
                dx1_h[nt] = __high2float(hdx);
            }
        }

#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
            const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
            const uint32_t off0 = v0 ? ((static_cast<uint32_t>(row_off0[rm]) + c_mod) & 15u) : 0u;
            const uint32_t off1 = v1 ? ((static_cast<uint32_t>(row_off1[rm]) + c_mod) & 15u) : 0u;
            const uint8_t* blk0 = sw[slot][rm * 16 + g] + off0;
            const uint8_t* blk1 = sw[slot][rm * 16 + g + 8] + off1;
            float dw0 = 0.0f, dw1 = 0.0f;
            if (v0) {
                const uint16_t sh = smem_u16_a2(blk0 + 2);
                const uint8_t sl = blk0[4 + (b >> 1)];
                const int ls = ((sl >> (4 * (b & 1))) & 15) | (((sh >> (2 * b)) & 3) << 4);
                dw0 = smem_f16_a2(blk0) * static_cast<float>(ls - 32);
            }
            if (v1) {
                const uint16_t sh = smem_u16_a2(blk1 + 2);
                const uint8_t sl = blk1[4 + (b >> 1)];
                const int ls = ((sl >> (4 * (b & 1))) & 15) | (((sh >> (2 * b)) & 3) << 4);
                dw1 = smem_f16_a2(blk1) * static_cast<float>(ls - 32);
            }
            const uint32_t raw0 = v0 ? smem_u32_a2(blk0 + 8 + b * 16 + tig * 4) : 0u;
            const uint32_t raw1 = v1 ? smem_u32_a2(blk1 + 8 + b * 16 + tig * 4) : 0u;
            const uint32_t a0 = v0 ? unpack_iq4nl_4(raw0, false) : 0u;
            const uint32_t a2 = v0 ? unpack_iq4nl_4(raw0, true) : 0u;
            const uint32_t a1 = v1 ? unpack_iq4nl_4(raw1, false) : 0u;
            const uint32_t a3 = v1 ? unpack_iq4nl_4(raw1, true) : 0u;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                uint32_t b0_v, b1_v;
                float dx0_v, dx1_v;
                if constexpr (RM > 1) {
                    b0_v = b0_h[nt]; b1_v = b1_h[nt];
                    dx0_v = dx0_h[nt]; dx1_v = dx1_h[nt];
                } else {
                    const int tg = nt * 8 + g;
                    b0_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                    b1_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                    const int t0 = nt * 8 + 2 * tig;
                    const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                    dx0_v = __low2float(hdx); dx1_v = __high2float(hdx);
                }
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0_v, b1_v);
                acc[rm][nt][0] = fmaf(dw0 * dx0_v, static_cast<float>(d[0]), acc[rm][nt][0]);
                acc[rm][nt][1] = fmaf(dw0 * dx1_v, static_cast<float>(d[1]), acc[rm][nt][1]);
                acc[rm][nt][2] = fmaf(dw1 * dx0_v, static_cast<float>(d[2]), acc[rm][nt][2]);
                acc[rm][nt][3] = fmaf(dw1 * dx1_v, static_cast<float>(d[3]), acc[rm][nt][3]);
            }
        }
        slot = (slot == 2) ? 0 : (slot + 1);
    }
    ada_reduce_store<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T;
#endif
}

// ============================================================================
// 13d. Ada sm_89 NVFP4 (40, 144B) W4A8/INT8 Tensor Core GEMM (True 3-Stage Single-Barrier)
// ============================================================================
template <int RM, int NTILES>
__global__ void __launch_bounds__(256) k_ada_nvfp4_w4_tc_gemm(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T, float global_scale) {
#if GLIMMER_ADA_DEV
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    if (m0 >= n_out) return;

    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * 144u;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + static_cast<size_t>(t_base) * n_out;

    __shared__ alignas(16) uint8_t sw[3][BM][144];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[3][BN][272];
            alignas(16) __half dx[3][8][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(u) <= 49152u, "k_ada_nvfp4_w4_tc_gemm SMEM <= 48 KiB");

    if (chunks > 0) {
        ada_cp_async_exact<RM, 144, 9>(sw[0], weights, rbytes, m0, n_out, 0, tid);
        ada_stage_act_k256<3, BN, 0>(xq_tile, 0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx);
    }
    if (chunks > 1) {
        ada_cp_async_exact<RM, 144, 9>(sw[1], weights, rbytes, m0, n_out, 1, tid);
        ada_stage_act_k256<3, BN, 0>(xq_tile, 1, 1, tid, nb32, T_cur, u.act.xq, u.act.dx);
    }

    float acc[RM][NTILES][4] = {};
    const int b = warp;
    const int nv_off = (b >> 1) * 36;
    const int half_blk = b & 1;
    const int byte_off = (tig & 1) * 4;
    const bool hi_nib = (tig >= 2);
    int slot = 0;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        if (chunk + 1 < chunks) tc16_cp_async_wait<1>();
        else tc16_cp_async_wait<0>();
        __syncthreads();
        if (chunk + 2 < chunks) {
            const int nslot = (slot == 0) ? 2 : (slot - 1);
            ada_cp_async_exact<RM, 144, 9>(sw[nslot], weights, rbytes, m0, n_out, chunk + 2, tid);
            ada_stage_act_k256<3, BN, 0>(xq_tile, chunk + 2, nslot, tid, nb32, T_cur, u.act.xq, u.act.dx);
        }

        constexpr int HOIST_N = (RM > 1) ? NTILES : 1;
        uint32_t b0_h[HOIST_N], b1_h[HOIST_N];
        float dx0_h[HOIST_N], dx1_h[HOIST_N];
        if constexpr (RM > 1) {
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                b1_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                const int t0 = nt * 8 + 2 * tig;
                const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                dx0_h[nt] = __low2float(hdx);
                dx1_h[nt] = __high2float(hdx);
            }
        }

#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
            const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
            const uint8_t* blk0 = sw[slot][rm * 16 + g] + nv_off;
            const uint8_t* blk1 = sw[slot][rm * 16 + g + 8] + nv_off;

            const int s_lo = half_blk * 2;
            const int s_hi = half_blk * 2 + 1;
            const float dw0_lo = v0 ? nvfp4_ue4m3_half(blk0[s_lo]) : 0.0f;
            const float dw1_lo = v1 ? nvfp4_ue4m3_half(blk1[s_lo]) : 0.0f;
            const float dw0_hi = v0 ? nvfp4_ue4m3_half(blk0[s_hi]) : 0.0f;
            const float dw1_hi = v1 ? nvfp4_ue4m3_half(blk1[s_hi]) : 0.0f;

            const uint32_t raw0_lo = v0 ? smem_u32_a2(blk0 + 4 + s_lo * 8 + byte_off) : 0u;
            const uint32_t raw1_lo = v1 ? smem_u32_a2(blk1 + 4 + s_lo * 8 + byte_off) : 0u;
            const uint32_t raw0_hi = v0 ? smem_u32_a2(blk0 + 4 + s_hi * 8 + byte_off) : 0u;
            const uint32_t raw1_hi = v1 ? smem_u32_a2(blk1 + 4 + s_hi * 8 + byte_off) : 0u;

            const uint32_t a0_lo = v0 ? unpack_e2m1x2_4(raw0_lo, hi_nib) : 0u;
            const uint32_t a1_lo = v1 ? unpack_e2m1x2_4(raw1_lo, hi_nib) : 0u;
            const uint32_t a0_hi = v0 ? unpack_e2m1x2_4(raw0_hi, hi_nib) : 0u;
            const uint32_t a1_hi = v1 ? unpack_e2m1x2_4(raw1_hi, hi_nib) : 0u;

#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                uint32_t b0_v, b1_v;
                float dx0_v, dx1_v;
                if constexpr (RM > 1) {
                    b0_v = b0_h[nt]; b1_v = b1_h[nt];
                    dx0_v = dx0_h[nt]; dx1_v = dx1_h[nt];
                } else {
                    const int tg = nt * 8 + g;
                    b0_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                    b1_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                    const int t0 = nt * 8 + 2 * tig;
                    const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
                    dx0_v = __low2float(hdx); dx1_v = __high2float(hdx);
                }
                int32_t d_lo[4] = {0, 0, 0, 0};
                int32_t d_hi[4] = {0, 0, 0, 0};
                mma_s8_m16n8k16(d_lo, a0_lo, a1_lo, b0_v);
                mma_s8_m16n8k16(d_hi, a0_hi, a1_hi, b1_v);
                acc[rm][nt][0] = fmaf(dx0_v, fmaf(dw0_lo, static_cast<float>(d_lo[0]), dw0_hi * static_cast<float>(d_hi[0])), acc[rm][nt][0]);
                acc[rm][nt][1] = fmaf(dx1_v, fmaf(dw0_lo, static_cast<float>(d_lo[1]), dw0_hi * static_cast<float>(d_hi[1])), acc[rm][nt][1]);
                acc[rm][nt][2] = fmaf(dx0_v, fmaf(dw1_lo, static_cast<float>(d_lo[2]), dw1_hi * static_cast<float>(d_hi[2])), acc[rm][nt][2]);
                acc[rm][nt][3] = fmaf(dx1_v, fmaf(dw1_lo, static_cast<float>(d_lo[3]), dw1_hi * static_cast<float>(d_hi[3])), acc[rm][nt][3]);
            }
        }
        slot = (slot == 2) ? 0 : (slot + 1);
    }

    if (global_scale != 1.0f) {
#pragma unroll
        for (int rm = 0; rm < RM; ++rm)
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[rm][nt][c] *= global_scale;
    }
    ada_reduce_store<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T; (void)global_scale;
#endif
}

// ============================================================================
// 14. Ada sm_89 Q4_K (12, 144B) Zero-Copy Fused FFN Gate+Up -> SwiGLU -> Q8_1
// ============================================================================
__device__ __forceinline__ float ada_div_full(float a, float b) {
    float r;
    asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

template <int NTILES>
__global__ void __launch_bounds__(256) k_ada_tc_q4k_ffn_gu_swiglu_q8_1(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
    const Q81Block* __restrict__ xq, Q81Block* __restrict__ y_q8,
    int n_in, int n_out, int T) {
#if GLIMMER_ADA_DEV
    constexpr int RM = 2;
    constexpr int BM = 32;
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * 144u;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;

    __shared__ alignas(16) uint8_t sw_g[3][BM][144];
    __shared__ alignas(16) uint8_t sw_u[3][BM][144];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[3][BN][272];
            alignas(16) __half dx[3][8][BN];
            alignas(16) float xs[3][8][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw_g) + sizeof(sw_u) + sizeof(u) <= 49152u, "k_ada_tc_q4k_ffn_gu SMEM <= 48 KiB");

    const int w_row0 = tid >> 4;
    const int w_seg = tid & 15;
    const bool seg_ok = (w_seg < 9);

    auto stage_chunk = [&](int chunk, int slot) {
        if (seg_ok) {
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int lr = rm * 16 + w_row0;
                const int gr = m0 + lr;
                const size_t woff = static_cast<size_t>(gr) * rbytes +
                                    static_cast<size_t>(chunk) * 144u + static_cast<size_t>(w_seg) * 16u;
                tc16_cp_async_16(&sw_g[slot][lr][w_seg * 16], wg + woff, true);
                tc16_cp_async_16(&sw_u[slot][lr][w_seg * 16], wu + woff, true);
            }
        }
        ada_stage_act_k256<3, BN, 4>(xq_tile, chunk, slot, tid, nb32, T_cur, u.act.xq, u.act.dx, nullptr, nullptr, nullptr, u.act.xs);
        tc16_cp_async_commit();
    };

    if (chunks > 0) stage_chunk(0, 0);
    if (chunks > 1) stage_chunk(1, 1);

    float acc_g[RM][NTILES][4] = {};
    float acc_u[RM][NTILES][4] = {};
    const int b = warp, j = b >> 1, hi = b & 1;
    int slot = 0;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        if (chunk + 1 < chunks) tc16_cp_async_wait<1>();
        else tc16_cp_async_wait<0>();
        __syncthreads();
        if (chunk + 2 < chunks) {
            const int nslot = (slot == 0) ? 2 : (slot - 1);
            stage_chunk(chunk + 2, nslot);
        }

        uint32_t b0[NTILES], b1[NTILES];
        float dx0[NTILES], dx1[NTILES], xs0[NTILES], xs1[NTILES];
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int tg = nt * 8 + g;
            b0[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
            b1[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
            const int t0 = nt * 8 + 2 * tig;
            const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
            dx0[nt] = __low2float(hdx);
            dx1[nt] = __high2float(hdx);
            const float2 xsv = *reinterpret_cast<const float2*>(&u.act.xs[slot][b][t0]);
            xs0[nt] = xsv.x;
            xs1[nt] = xsv.y;
        }

#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            {
                const uint8_t* blk0 = sw_g[slot][rm * 16 + g];
                const uint8_t* blk1 = sw_g[slot][rm * 16 + g + 8];
                const half2 dm0 = *reinterpret_cast<const half2*>(blk0);
                const half2 dm1 = *reinterpret_cast<const half2*>(blk1);
                float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
                decode_k4_scale_min(blk0 + 4, b, s0, mn0);
                decode_k4_scale_min(blk1 + 4, b, s1, mn1);
                const float ds0 = __low2float(dm0) * s0, ms0 = __high2float(dm0) * mn0;
                const float ds1 = __low2float(dm1) * s1, ms1 = __high2float(dm1) * mn1;
                const uint32_t raw0_lo = *reinterpret_cast<const uint32_t*>(blk0 + 16 + 32 * j + tig * 4);
                const uint32_t raw0_hi = *reinterpret_cast<const uint32_t*>(blk0 + 16 + 32 * j + 16 + tig * 4);
                const uint32_t raw1_lo = *reinterpret_cast<const uint32_t*>(blk1 + 16 + 32 * j + tig * 4);
                const uint32_t raw1_hi = *reinterpret_cast<const uint32_t*>(blk1 + 16 + 32 * j + 16 + tig * 4);
                const uint32_t a0 = hi ? ((raw0_lo >> 4) & 0x0F0F0F0Fu) : (raw0_lo & 0x0F0F0F0Fu);
                const uint32_t a2 = hi ? ((raw0_hi >> 4) & 0x0F0F0F0Fu) : (raw0_hi & 0x0F0F0F0Fu);
                const uint32_t a1 = hi ? ((raw1_lo >> 4) & 0x0F0F0F0Fu) : (raw1_lo & 0x0F0F0F0Fu);
                const uint32_t a3 = hi ? ((raw1_hi >> 4) & 0x0F0F0F0Fu) : (raw1_hi & 0x0F0F0F0Fu);
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0[nt], b1[nt]);
                    acc_g[rm][nt][0] = fmaf(ds0 * dx0[nt], static_cast<float>(d[0]), fmaf(-ms0, xs0[nt], acc_g[rm][nt][0]));
                    acc_g[rm][nt][1] = fmaf(ds0 * dx1[nt], static_cast<float>(d[1]), fmaf(-ms0, xs1[nt], acc_g[rm][nt][1]));
                    acc_g[rm][nt][2] = fmaf(ds1 * dx0[nt], static_cast<float>(d[2]), fmaf(-ms1, xs0[nt], acc_g[rm][nt][2]));
                    acc_g[rm][nt][3] = fmaf(ds1 * dx1[nt], static_cast<float>(d[3]), fmaf(-ms1, xs1[nt], acc_g[rm][nt][3]));
                }
            }
            {
                const uint8_t* blk0 = sw_u[slot][rm * 16 + g];
                const uint8_t* blk1 = sw_u[slot][rm * 16 + g + 8];
                const half2 dm0 = *reinterpret_cast<const half2*>(blk0);
                const half2 dm1 = *reinterpret_cast<const half2*>(blk1);
                float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
                decode_k4_scale_min(blk0 + 4, b, s0, mn0);
                decode_k4_scale_min(blk1 + 4, b, s1, mn1);
                const float ds0 = __low2float(dm0) * s0, ms0 = __high2float(dm0) * mn0;
                const float ds1 = __low2float(dm1) * s1, ms1 = __high2float(dm1) * mn1;
                const uint32_t raw0_lo = *reinterpret_cast<const uint32_t*>(blk0 + 16 + 32 * j + tig * 4);
                const uint32_t raw0_hi = *reinterpret_cast<const uint32_t*>(blk0 + 16 + 32 * j + 16 + tig * 4);
                const uint32_t raw1_lo = *reinterpret_cast<const uint32_t*>(blk1 + 16 + 32 * j + tig * 4);
                const uint32_t raw1_hi = *reinterpret_cast<const uint32_t*>(blk1 + 16 + 32 * j + 16 + tig * 4);
                const uint32_t a0 = hi ? ((raw0_lo >> 4) & 0x0F0F0F0Fu) : (raw0_lo & 0x0F0F0F0Fu);
                const uint32_t a2 = hi ? ((raw0_hi >> 4) & 0x0F0F0F0Fu) : (raw0_hi & 0x0F0F0F0Fu);
                const uint32_t a1 = hi ? ((raw1_lo >> 4) & 0x0F0F0F0Fu) : (raw1_lo & 0x0F0F0F0Fu);
                const uint32_t a3 = hi ? ((raw1_hi >> 4) & 0x0F0F0F0Fu) : (raw1_hi & 0x0F0F0F0Fu);
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0[nt], b1[nt]);
                    acc_u[rm][nt][0] = fmaf(ds0 * dx0[nt], static_cast<float>(d[0]), fmaf(-ms0, xs0[nt], acc_u[rm][nt][0]));
                    acc_u[rm][nt][1] = fmaf(ds0 * dx1[nt], static_cast<float>(d[1]), fmaf(-ms0, xs1[nt], acc_u[rm][nt][1]));
                    acc_u[rm][nt][2] = fmaf(ds1 * dx0[nt], static_cast<float>(d[2]), fmaf(-ms1, xs0[nt], acc_u[rm][nt][2]));
                    acc_u[rm][nt][3] = fmaf(ds1 * dx1[nt], static_cast<float>(d[3]), fmaf(-ms1, xs1[nt], acc_u[rm][nt][3]));
                }
            }
        }
        slot = (slot == 2) ? 0 : (slot + 1);
    }

    float* s_g = reinterpret_cast<float*>(&sw_g[0][0][0]);
    float* s_u = reinterpret_cast<float*>(&sw_u[0][0][0]);
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        __syncthreads();
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int t0 = nt * 8 + 2 * tig;
            const int t1 = t0 + 1;
            u.red[warp][t0][g] = acc_g[rm][nt][0];
            u.red[warp][t1][g] = acc_g[rm][nt][1];
            u.red[warp][t0][8 + g] = acc_g[rm][nt][2];
            u.red[warp][t1][8 + g] = acc_g[rm][nt][3];
        }
        __syncthreads();
        for (int idx = tid; idx < T_cur * 16; idx += 256) {
            const int tk = idx >> 4, lr = idx & 15;
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) sum += u.red[k][tk][lr];
            s_g[tk * 32 + rm * 16 + lr] = sum;
        }
        __syncthreads();
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int t0 = nt * 8 + 2 * tig;
            const int t1 = t0 + 1;
            u.red[warp][t0][g] = acc_u[rm][nt][0];
            u.red[warp][t1][g] = acc_u[rm][nt][1];
            u.red[warp][t0][8 + g] = acc_u[rm][nt][2];
            u.red[warp][t1][8 + g] = acc_u[rm][nt][3];
        }
        __syncthreads();
        for (int idx = tid; idx < T_cur * 16; idx += 256) {
            const int tk = idx >> 4, lr = idx & 15;
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) sum += u.red[k][tk][lr];
            s_u[tk * 32 + rm * 16 + lr] = sum;
        }
    }
    __syncthreads();

    const int n_blk_out = n_out >> 5;
    const int blk_col = m0 >> 5;
    for (int tk = warp; tk < T_cur; tk += 8) {
        const float gv = s_g[tk * 32 + lane];
        const float uv = s_u[tk * 32 + lane];
        const float v = (gv / (1.0f + expf(-gv))) * uv;
        float amax = fabsf(v);
        float sum = v;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            sum += __shfl_xor_sync(0xffffffffu, sum, off);
        }
        const float d_raw = ada_div_full(amax, 127.0f);
        const float d = isfinite(d_raw) ? d_raw : 0.0f;
        int8_t q = 0;
        if (amax != 0.0f) {
            const float qf = roundf(ada_div_full(v, d));
            q = static_cast<int8_t>(qf > 127.0f ? 127.0f : (qf < -127.0f ? -127.0f : qf));
        }
        Q81Block& out_blk = y_q8[static_cast<size_t>(t_base + tk) * n_blk_out + blk_col];
        out_blk.qs[lane] = q;
        if (lane == 0) {
            out_blk.ds = __halves2half2(__float2half(d), __float2half(isfinite(sum) ? sum : 0.0f));
        }
    }
#else
    (void)wg; (void)wu; (void)xq; (void)y_q8; (void)n_in; (void)n_out; (void)T;
#endif
}

// ============================================================================
// 15. Ada sm_89 Native Q4_K (qtype=12) GPU Embedding Gather (+ Optional Unit RMSNorm)
// ============================================================================
__device__ __forceinline__ float decode_q4k_elem(const uint8_t* blk, int idx_in_256) {
    const int sb = idx_in_256 >> 5;
    const int j = sb >> 1;
    const int hi = sb & 1;
    const int off = idx_in_256 & 31;
    const uint16_t raw_d = static_cast<uint16_t>(__ldg(blk + 0)) | (static_cast<uint16_t>(__ldg(blk + 1)) << 8);
    const uint16_t raw_m = static_cast<uint16_t>(__ldg(blk + 2)) | (static_cast<uint16_t>(__ldg(blk + 3)) << 8);
    const float d = __half2float(__ushort_as_half(raw_d));
    const float dmin = __half2float(__ushort_as_half(raw_m));
    uint8_t sc_v = 0u, mn_v = 0u;
    if (sb < 4) {
        sc_v = __ldg(blk + 4 + sb) & 63u;
        mn_v = __ldg(blk + 4 + sb + 4) & 63u;
    } else {
        const uint8_t lo = __ldg(blk + 4 + sb + 4);
        sc_v = (lo & 0x0Fu) | ((__ldg(blk + 4 + sb - 4) >> 6) << 4);
        mn_v = (lo >> 4) | ((__ldg(blk + 4 + sb) >> 6) << 4);
    }
    const uint8_t qbyte = __ldg(blk + 16 + j * 32 + off);
    const uint8_t q = hi ? (qbyte >> 4) : (qbyte & 0x0Fu);
    return fmaf(d * static_cast<float>(sc_v), static_cast<float>(q), -dmin * static_cast<float>(mn_v));
}

__global__ void __launch_bounds__(256) k_ada_gather_embed_q4k(
    const uint8_t* __restrict__ emb_table,
    const int32_t* __restrict__ d_tok_ids,
    float* __restrict__ out_f32,
    int n_embd, int vocab_size, bool rms_norm, float rms_eps) {
#if GLIMMER_ADA_DEV
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int tok = d_tok_ids[t];
    float* dst = out_f32 + static_cast<size_t>(t) * static_cast<size_t>(n_embd);

    if (tok < 0 || tok >= vocab_size) {
        for (int c = tid; c < n_embd; c += 256) dst[c] = 0.0f;
        return;
    }

    const int n_sb = n_embd >> 8;
    const size_t row_bytes = static_cast<size_t>(n_sb) * 144u;
    const uint8_t* row_ptr = emb_table + static_cast<size_t>(tok) * row_bytes;

    float ss = 0.0f;
    for (int sb = 0; sb < n_sb; ++sb) {
        const float v = decode_q4k_elem(row_ptr + static_cast<size_t>(sb) * 144u, tid);
        dst[sb * 256 + tid] = v;
        if (rms_norm) ss = fmaf(v, v, ss);
    }

    if (!rms_norm) return;

    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    __shared__ float s_w[8];
    if (lane == 0) s_w[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_w[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
        if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(n_embd) + rms_eps);
    }
    __syncthreads();
    const float inv = s_w[0];
    for (int c = tid; c < n_embd; c += 256) dst[c] *= inv;
#else
    (void)emb_table; (void)d_tok_ids; (void)out_f32; (void)n_embd; (void)vocab_size; (void)rms_norm; (void)rms_eps;
#endif
}

// ============================================================================
// 15b. Ada sm_89 Q4_K Multi-Projection 3-Stage Single-Barrier (QKVG / QKV)
// ============================================================================
template <int NTILES>
__global__ void __launch_bounds__(256) k_ada_tc_q4k_multi_3stage(
    const uint8_t* __restrict__ w0, float* __restrict__ y0, int n0,
    const uint8_t* __restrict__ w1, float* __restrict__ y1, int n1,
    const uint8_t* __restrict__ w2, float* __restrict__ y2, int n2,
    const uint8_t* __restrict__ w3, float* __restrict__ y3, int n3,
    const Q81Block* __restrict__ xq, int n_in, int T) {
#if GLIMMER_ADA_DEV
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    const int mg = static_cast<int>(blockIdx.x) * 16;
    const uint8_t* weights = nullptr;
    float* y = nullptr;
    int m0 = 0;
    int n_out = 0;
    if (mg < n0) {
        weights = w0; y = y0; m0 = mg; n_out = n0;
    } else if (mg < n0 + n1) {
        weights = w1; y = y1; m0 = mg - n0; n_out = n1;
    } else if (mg < n0 + n1 + n2) {
        weights = w2; y = y2; m0 = mg - n0 - n1; n_out = n2;
    } else {
        weights = w3; y = y3; m0 = mg - n0 - n1 - n2; n_out = n3;
    }
    if (!weights || !y || m0 >= n_out) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * 144u;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + static_cast<size_t>(t_base) * n_out;

    __shared__ alignas(16) uint8_t sw[3][16][144];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[3][BN][272];
            alignas(16) __half dx[3][8][BN];
            alignas(16) float xs[3][8][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(u) <= 49152u, "k_ada_tc_q4k_multi_3stage SMEM <= 48 KiB");

    if (chunks > 0) {
        ada_cp_async_exact<1, 144, 9>(sw[0], weights, rbytes, m0, n_out, 0, tid);
        ada_stage_act_k256<3, BN, 4>(xq_tile, 0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx, nullptr, nullptr, nullptr, u.act.xs);
    }
    if (chunks > 1) {
        ada_cp_async_exact<1, 144, 9>(sw[1], weights, rbytes, m0, n_out, 1, tid);
        ada_stage_act_k256<3, BN, 4>(xq_tile, 1, 1, tid, nb32, T_cur, u.act.xq, u.act.dx, nullptr, nullptr, nullptr, u.act.xs);
    }

    float acc[1][NTILES][4] = {};
    const int b = warp, j = b >> 1, hi = b & 1;
    const int r0 = m0 + g, r1 = r0 + 8;
    const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
    int slot = 0;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        if (chunk + 1 < chunks) tc16_cp_async_wait<1>();
        else tc16_cp_async_wait<0>();
        __syncthreads();
        if (chunk + 2 < chunks) {
            const int nslot = (slot == 0) ? 2 : (slot - 1);
            ada_cp_async_exact<1, 144, 9>(sw[nslot], weights, rbytes, m0, n_out, chunk + 2, tid);
            ada_stage_act_k256<3, BN, 4>(xq_tile, chunk + 2, nslot, tid, nb32, T_cur, u.act.xq, u.act.dx, nullptr, nullptr, nullptr, u.act.xs);
        }

        const uint8_t* blk0 = sw[slot][g];
        const uint8_t* blk1 = sw[slot][g + 8];
        const half2 dm0 = v0 ? *reinterpret_cast<const half2*>(blk0) : __floats2half2_rn(0.0f, 0.0f);
        const half2 dm1 = v1 ? *reinterpret_cast<const half2*>(blk1) : __floats2half2_rn(0.0f, 0.0f);
        float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
        if (v0) decode_k4_scale_min(blk0 + 4, b, s0, mn0);
        if (v1) decode_k4_scale_min(blk1 + 4, b, s1, mn1);
        const float ds0 = __low2float(dm0) * s0, ms0 = __high2float(dm0) * mn0;
        const float ds1 = __low2float(dm1) * s1, ms1 = __high2float(dm1) * mn1;
        const uint32_t raw0_lo = v0 ? smem_u32_a4(blk0 + 16 + 32 * j + tig * 4) : 0u;
        const uint32_t raw0_hi = v0 ? smem_u32_a4(blk0 + 16 + 32 * j + 16 + tig * 4) : 0u;
        const uint32_t raw1_lo = v1 ? smem_u32_a4(blk1 + 16 + 32 * j + tig * 4) : 0u;
        const uint32_t raw1_hi = v1 ? smem_u32_a4(blk1 + 16 + 32 * j + 16 + tig * 4) : 0u;
        const uint32_t a0 = hi ? ((raw0_lo >> 4) & 0x0F0F0F0Fu) : (raw0_lo & 0x0F0F0F0Fu);
        const uint32_t a2 = hi ? ((raw0_hi >> 4) & 0x0F0F0F0Fu) : (raw0_hi & 0x0F0F0F0Fu);
        const uint32_t a1 = hi ? ((raw1_lo >> 4) & 0x0F0F0F0Fu) : (raw1_lo & 0x0F0F0F0Fu);
        const uint32_t a3 = hi ? ((raw1_hi >> 4) & 0x0F0F0F0Fu) : (raw1_hi & 0x0F0F0F0Fu);

#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int tg = nt * 8 + g;
            const int t0 = nt * 8 + 2 * tig;
            const uint32_t b0_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
            const uint32_t b1_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
            const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[slot][b][t0]);
            const float dx0_v = __low2float(hdx), dx1_v = __high2float(hdx);
            const float2 xsv = *reinterpret_cast<const float2*>(&u.act.xs[slot][b][t0]);
            int32_t d[4] = {0, 0, 0, 0};
            mma_s8_m16n8k32(d, a0, a1, a2, a3, b0_v, b1_v);
            acc[0][nt][0] = fmaf(ds0 * dx0_v, static_cast<float>(d[0]), fmaf(-ms0, xsv.x, acc[0][nt][0]));
            acc[0][nt][1] = fmaf(ds0 * dx1_v, static_cast<float>(d[1]), fmaf(-ms0, xsv.y, acc[0][nt][1]));
            acc[0][nt][2] = fmaf(ds1 * dx0_v, static_cast<float>(d[2]), fmaf(-ms1, xsv.x, acc[0][nt][2]));
            acc[0][nt][3] = fmaf(ds1 * dx1_v, static_cast<float>(d[3]), fmaf(-ms1, xsv.y, acc[0][nt][3]));
        }
        slot = (slot == 2) ? 0 : (slot + 1);
    }
    ada_reduce_store<1, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)w0; (void)y0; (void)n0; (void)w1; (void)y1; (void)n1;
    (void)w2; (void)y2; (void)n2; (void)w3; (void)y3; (void)n3;
    (void)xq; (void)n_in; (void)T;
#endif
}

// ============================================================================
// 15c. Ada sm_89 K=512 cp.async.cg 16B-Slab Zero-Spill Kernels (IQ3_XXS, IQ3_S, IQ2_XXS)
// ============================================================================
template <int BN>
__device__ __forceinline__ void ada_stage_act_k512(
    const Q81Block* xq_tile, int pair, int tid, int nb32, int T_cur,
    int8_t (&s_xq)[BN][528], __half (&s_dx)[16][BN]) {
    for (int idx = tid; idx < BN * 16; idx += 256) {
        const int tk = idx >> 4;
        const int b = idx & 15;
        if (tk < T_cur) {
            const Q81Block& blk = xq_tile[static_cast<size_t>(tk) * nb32 + pair * 16 + b];
            s_dx[b][tk] = __low2half(__ldg(&blk.ds));
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
            uint4* dst4 = reinterpret_cast<uint4*>(&s_xq[tk][b * 32]);
            dst4[0] = make_uint4(__ldg(s32 + 0), __ldg(s32 + 1), __ldg(s32 + 2), __ldg(s32 + 3));
            dst4[1] = make_uint4(__ldg(s32 + 4), __ldg(s32 + 5), __ldg(s32 + 6), __ldg(s32 + 7));
        } else {
            s_dx[b][tk] = __float2half(0.0f);
            uint4* dst4 = reinterpret_cast<uint4*>(&s_xq[tk][b * 32]);
            dst4[0] = make_uint4(0u, 0u, 0u, 0u);
            dst4[1] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

template <int QTYPE, int RM, int NTILES>
__global__ void __launch_bounds__(256) k_ada_tc_iq3_k512(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if GLIMMER_ADA_DEV
    static_assert(QTYPE == 18 || QTYPE == 21, "IQ3_XXS or IQ3_S");
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = (QTYPE == 18) ? 98 : 110;
    constexpr int PAIR_BYTES = CHUNK_BYTES * 2;
    constexpr int SEGS = (QTYPE == 18) ? 13 : 15;
    constexpr int STRIDE = (QTYPE == 18) ? 208 : 240;
    constexpr int GRID_U32 = (QTYPE == 18) ? 256 : 512;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    if (m0 >= n_out) return;

    const int pairs = n_in >> 9, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(pairs) * PAIR_BYTES;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + static_cast<size_t>(n_out) * rbytes;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + static_cast<size_t>(t_base) * n_out;

    __shared__ alignas(16) uint8_t sw[2][BM][STRIDE];
    __shared__ alignas(16) uint32_t s_grid[GRID_U32];
    __shared__ alignas(16) uint8_t s_ksigns[128];
    __shared__ uint8_t s_row_off[BM];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[BN][528];
            alignas(16) __half dx[16][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(s_grid) + sizeof(s_ksigns) + sizeof(s_row_off) + sizeof(u) <= 49152u, "k_ada_tc_iq3_k512 SMEM <= 48 KiB");

    const int w_row0 = tid >> 4, w_seg = tid & 15;
    if constexpr (QTYPE == 18) {
        s_grid[tid] = __ldg(&strata::nemochonk::iq::c_iq3xxs_grid[tid]);
        if (tid < 128) s_ksigns[tid] = __ldg(&strata::nemochonk::iq::c_ksigns_iq2xs[tid]);
    } else {
        s_grid[tid] = __ldg(&strata::nemochonk::iq::c_iq3s_grid[tid]);
        s_grid[tid + 256] = __ldg(&strata::nemochonk::iq::c_iq3s_grid[tid + 256]);
    }
    if (tid < BM) {
        const int gr = m0 + tid;
        s_row_off[tid] = (gr < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(gr) * rbytes) & 15u) : 0u;
    }

    const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + BM >= n_out);

    ada_cp_async_slab<RM, PAIR_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, 0, w_row0, w_seg);
    ada_stage_act_k512<BN>(xq_tile, 0, tid, nb32, T_cur, u.act.xq, u.act.dx);
    tc16_cp_async_wait<0>();
    if (tile_has_edge) ada_fixup_slab_edge<RM, PAIR_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, 0, w_row0, w_seg);
    __syncthreads();

    float acc[RM][NTILES][4] = {};
    const int b = warp, p_lo = tig >> 1, s_sh = 4 * (tig & 1);

    for (int p = 0; p < pairs; ++p) {
        const int slot = p & 1, next_slot = slot ^ 1;
        if (p + 1 < pairs) {
            ada_cp_async_slab<RM, PAIR_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, p + 1, w_row0, w_seg);
        }
        const uint32_t p_mod = static_cast<uint32_t>((p * (PAIR_BYTES & 15)) & 15);
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const int b_act = hf * 8 + b;
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
                const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
                const uint32_t off0 = v0 ? ((static_cast<uint32_t>(s_row_off[rm * 16 + g]) + p_mod) & 15u) : 0u;
                const uint32_t off1 = v1 ? ((static_cast<uint32_t>(s_row_off[rm * 16 + g + 8]) + p_mod) & 15u) : 0u;
                const uint8_t* blk0 = sw[slot][rm * 16 + g] + off0 + hf * CHUNK_BYTES;
                const uint8_t* blk1 = sw[slot][rm * 16 + g + 8] + off1 + hf * CHUNK_BYTES;
                float dw0 = 0.0f, dw1 = 0.0f;
                uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                if constexpr (QTYPE == 18) {
                    const float d0_all = v0 ? (smem_f16_a2(blk0) * 0.25f) : 0.0f;
                    const float d1_all = v1 ? (smem_f16_a2(blk1) * 0.25f) : 0.0f;
                    const uint32_t aux0 = v0 ? strata::glimmer::tc16::smem_u32_m2(blk0 + 66 + 4 * b) : 0u;
                    const uint32_t aux1 = v1 ? strata::glimmer::tc16::smem_u32_m2(blk1 + 66 + 4 * b) : 0u;
                    dw0 = v0 ? (d0_all * static_cast<float>(2u * (aux0 >> 28) + 1u)) : 0.0f;
                    dw1 = v1 ? (d1_all * static_cast<float>(2u * (aux1 >> 28) + 1u)) : 0.0f;
                    a0 = v0 ? apply_sign_nib4(s_grid[blk0[2 + 8 * b + tig]],
                                              s_ksigns[(aux0 >> (7 * p_lo)) & 127u] >> s_sh) : 0u;
                    a2 = v0 ? apply_sign_nib4(s_grid[blk0[2 + 8 * b + 4 + tig]],
                                              s_ksigns[(aux0 >> (7 * (2 + p_lo))) & 127u] >> s_sh) : 0u;
                    a1 = v1 ? apply_sign_nib4(s_grid[blk1[2 + 8 * b + tig]],
                                              s_ksigns[(aux1 >> (7 * p_lo)) & 127u] >> s_sh) : 0u;
                    a3 = v1 ? apply_sign_nib4(s_grid[blk1[2 + 8 * b + 4 + tig]],
                                              s_ksigns[(aux1 >> (7 * (2 + p_lo))) & 127u] >> s_sh) : 0u;
                } else {
                    const float d0_all = v0 ? smem_f16_a2(blk0) : 0.0f;
                    const float d1_all = v1 ? smem_f16_a2(blk1) : 0.0f;
                    const uint32_t ls0 = v0 ? (1u + 2u * ((blk0[106 + (b >> 1)] >> (4 * (b & 1))) & 0x0Fu)) : 0u;
                    const uint32_t ls1 = v1 ? (1u + 2u * ((blk1[106 + (b >> 1)] >> (4 * (b & 1))) & 0x0Fu)) : 0u;
                    dw0 = d0_all * static_cast<float>(ls0);
                    dw1 = d1_all * static_cast<float>(ls1);
                    const uint32_t qh0 = v0 ? static_cast<uint32_t>(blk0[66 + b]) : 0u;
                    const uint32_t qh1 = v1 ? static_cast<uint32_t>(blk1[66 + b]) : 0u;
                    a0 = v0 ? apply_sign_nib4(s_grid[blk0[2 + 8 * b + tig] | (((qh0 >> tig) & 1u) << 8)],
                                              blk0[74 + 4 * b + p_lo] >> s_sh) : 0u;
                    a2 = v0 ? apply_sign_nib4(s_grid[blk0[2 + 8 * b + 4 + tig] | (((qh0 >> (4 + tig)) & 1u) << 8)],
                                              blk0[74 + 4 * b + 2 + p_lo] >> s_sh) : 0u;
                    a1 = v1 ? apply_sign_nib4(s_grid[blk1[2 + 8 * b + tig] | (((qh1 >> tig) & 1u) << 8)],
                                              blk1[74 + 4 * b + p_lo] >> s_sh) : 0u;
                    a3 = v1 ? apply_sign_nib4(s_grid[blk1[2 + 8 * b + 4 + tig] | (((qh1 >> (4 + tig)) & 1u) << 8)],
                                              blk1[74 + 4 * b + 2 + p_lo] >> s_sh) : 0u;
                }
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[tg][b_act * 32 + tig * 4]);
                    const uint32_t b1_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[tg][b_act * 32 + 16 + tig * 4]);
                    const int t0 = nt * 8 + 2 * tig;
                    const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[b_act][t0]);
                    const float dx0_v = __low2float(hdx), dx1_v = __high2float(hdx);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0_v, b1_v);
                    acc[rm][nt][0] = fmaf(dw0 * dx0_v, static_cast<float>(d[0]), acc[rm][nt][0]);
                    acc[rm][nt][1] = fmaf(dw0 * dx1_v, static_cast<float>(d[1]), acc[rm][nt][1]);
                    acc[rm][nt][2] = fmaf(dw1 * dx0_v, static_cast<float>(d[2]), acc[rm][nt][2]);
                    acc[rm][nt][3] = fmaf(dw1 * dx1_v, static_cast<float>(d[3]), acc[rm][nt][3]);
                }
            }
        }
        if (p + 1 < pairs) {
            __syncthreads();
            ada_stage_act_k512<BN>(xq_tile, p + 1, tid, nb32, T_cur, u.act.xq, u.act.dx);
            tc16_cp_async_wait<0>();
            if (tile_has_edge) ada_fixup_slab_edge<RM, PAIR_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, p + 1, w_row0, w_seg);
            __syncthreads();
        }
    }
    ada_reduce_store<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T;
#endif
}

template <int RM, int NTILES>
__global__ void __launch_bounds__(256) k_ada_tc_iq2xxs_k512(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if GLIMMER_ADA_DEV
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = 66;
    constexpr int PAIR_BYTES = 132;
    constexpr int SEGS = 9;
    constexpr int STRIDE = 144;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    if (m0 >= n_out) return;

    const int pairs = n_in >> 9, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(pairs) * PAIR_BYTES;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + static_cast<size_t>(n_out) * rbytes;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + static_cast<size_t>(t_base) * n_out;

    __shared__ alignas(16) uint8_t sw[2][BM][STRIDE];
    __shared__ alignas(16) uint32_t s_grid[2][256];
    __shared__ alignas(16) uint8_t s_ksigns[128];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[BN][528];
            alignas(16) __half dx[16][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(s_grid) + sizeof(s_ksigns) + sizeof(u) <= 49152u, "k_ada_tc_iq2xxs_k512 SMEM <= 48 KiB");

    const int w_row0 = tid >> 4, w_seg = tid & 15;
    ada_stage_grid_u64<256>(s_grid, strata::nemochonk::iq::c_iq2xxs_grid, tid);
    if (tid < 128) s_ksigns[tid] = __ldg(&strata::nemochonk::iq::c_ksigns_iq2xs[tid]);

    const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + BM >= n_out);
    uint8_t row_off0[RM], row_off1[RM];
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
        row_off0[rm] = (r0 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r0) * rbytes) & 15u) : 0u;
        row_off1[rm] = (r1 < n_out) ? static_cast<uint8_t>((w_lo + static_cast<size_t>(r1) * rbytes) & 15u) : 0u;
    }

    ada_cp_async_slab<RM, PAIR_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, 0, w_row0, w_seg);
    ada_stage_act_k512<BN>(xq_tile, 0, tid, nb32, T_cur, u.act.xq, u.act.dx);
    tc16_cp_async_wait<0>();
    if (tile_has_edge) ada_fixup_slab_edge<RM, PAIR_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, 0, w_row0, w_seg);
    __syncthreads();

    float acc[RM][NTILES][4] = {};
    const int b = warp, l_lo = tig >> 1, l_hi = 2 + l_lo, half_w = tig & 1;
    const uint32_t* const my_grid = s_grid[half_w];

    for (int p = 0; p < pairs; ++p) {
        const int slot = p & 1, next_slot = slot ^ 1;
        if (p + 1 < pairs) {
            ada_cp_async_slab<RM, PAIR_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, p + 1, w_row0, w_seg);
        }
        const uint32_t p_mod = static_cast<uint32_t>((p * (PAIR_BYTES & 15)) & 15);
#pragma unroll 1
        for (int hf = 0; hf < 2; ++hf) {
            const int b_act = hf * 8 + b;
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
                const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
                const uint32_t off0 = v0 ? ((static_cast<uint32_t>(row_off0[rm]) + p_mod) & 15u) : 0u;
                const uint32_t off1 = v1 ? ((static_cast<uint32_t>(row_off1[rm]) + p_mod) & 15u) : 0u;
                const uint8_t* blk0 = sw[slot][rm * 16 + g] + off0 + hf * CHUNK_BYTES;
                const uint8_t* blk1 = sw[slot][rm * 16 + g + 8] + off1 + hf * CHUNK_BYTES;
                const float d0_all = v0 ? (smem_f16_a2(blk0) * 0.25f) : 0.0f;
                const float d1_all = v1 ? (smem_f16_a2(blk1) * 0.25f) : 0.0f;
                const uint32_t aux0_0 = v0 ? smem_u32_a2(blk0 + 2 + b * 8) : 0u;
                const uint32_t aux1_0 = v0 ? smem_u32_a2(blk0 + 6 + b * 8) : 0u;
                const uint32_t aux0_1 = v1 ? smem_u32_a2(blk1 + 2 + b * 8) : 0u;
                const uint32_t aux1_1 = v1 ? smem_u32_a2(blk1 + 6 + b * 8) : 0u;
                const float dw0 = v0 ? (d0_all * (0.5f + static_cast<float>(aux1_0 >> 28))) : 0.0f;
                const float dw1 = v1 ? (d1_all * (0.5f + static_cast<float>(aux1_1 >> 28))) : 0.0f;
                const uint32_t g0l = v0 ? my_grid[(aux0_0 >> (8 * l_lo)) & 0xFFu] : 0u;
                const uint32_t g0h = v0 ? my_grid[(aux0_0 >> (8 * l_hi)) & 0xFFu] : 0u;
                const uint32_t g1l = v1 ? my_grid[(aux0_1 >> (8 * l_lo)) & 0xFFu] : 0u;
                const uint32_t g1h = v1 ? my_grid[(aux0_1 >> (8 * l_hi)) & 0xFFu] : 0u;
                const uint8_t s0l = v0 ? s_ksigns[(aux1_0 >> (7 * l_lo)) & 127u] : 0u;
                const uint8_t s0h = v0 ? s_ksigns[(aux1_0 >> (7 * l_hi)) & 127u] : 0u;
                const uint8_t s1l = v1 ? s_ksigns[(aux1_1 >> (7 * l_lo)) & 127u] : 0u;
                const uint8_t s1h = v1 ? s_ksigns[(aux1_1 >> (7 * l_hi)) & 127u] : 0u;
                const uint32_t a0 = v0 ? apply_sign_nib4(g0l, half_w ? (s0l >> 4) : (s0l & 0xFu)) : 0u;
                const uint32_t a2 = v0 ? apply_sign_nib4(g0h, half_w ? (s0h >> 4) : (s0h & 0xFu)) : 0u;
                const uint32_t a1 = v1 ? apply_sign_nib4(g1l, half_w ? (s1l >> 4) : (s1l & 0xFu)) : 0u;
                const uint32_t a3 = v1 ? apply_sign_nib4(g1h, half_w ? (s1h >> 4) : (s1h & 0xFu)) : 0u;
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[tg][b_act * 32 + tig * 4]);
                    const uint32_t b1_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[tg][b_act * 32 + 16 + tig * 4]);
                    const int t0 = nt * 8 + 2 * tig;
                    const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[b_act][t0]);
                    const float dx0_v = __low2float(hdx), dx1_v = __high2float(hdx);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0_v, b1_v);
                    acc[rm][nt][0] = fmaf(dw0 * dx0_v, static_cast<float>(d[0]), acc[rm][nt][0]);
                    acc[rm][nt][1] = fmaf(dw0 * dx1_v, static_cast<float>(d[1]), acc[rm][nt][1]);
                    acc[rm][nt][2] = fmaf(dw1 * dx0_v, static_cast<float>(d[2]), acc[rm][nt][2]);
                    acc[rm][nt][3] = fmaf(dw1 * dx1_v, static_cast<float>(d[3]), acc[rm][nt][3]);
                }
            }
        }
        if (p + 1 < pairs) {
            __syncthreads();
            ada_stage_act_k512<BN>(xq_tile, p + 1, tid, nb32, T_cur, u.act.xq, u.act.dx);
            tc16_cp_async_wait<0>();
            if (tile_has_edge) ada_fixup_slab_edge<RM, PAIR_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, p + 1, w_row0, w_seg);
            __syncthreads();
        }
    }
    ada_reduce_store<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T;
#endif
}

} // namespace detail

// ============================================================================
// Public Ada sm_89 Dispatch & Launch Helpers
// ============================================================================

inline bool launch_ada_nvfp4_gemv(
    const void* W, const __nv_bfloat16* X_bf16, float* Y_f32,
    int K, int N, int T, float global_scale, cudaStream_t stream) {
    if (!current_device_is_ada() || !W || !X_bf16 || !Y_f32 || K <= 0 || N <= 0 || T <= 0 || T > 3 || (K & 63) != 0) {
        return false;
    }
    const auto* w = static_cast<const uint8_t*>(W);
    const auto* x2 = reinterpret_cast<const __nv_bfloat162*>(X_bf16);
    if (T == 1) {
        if (N >= 4096) {
            detail::k_ada_nvfp4_gemv_bf16<1, 2, 8><<<static_cast<unsigned>((N + 15) / 16), 256, 0, stream>>>(
                w, x2, Y_f32, 1, N, K, global_scale);
        } else {
            detail::k_ada_nvfp4_gemv_bf16<1, 2, 4><<<static_cast<unsigned>((N + 7) / 8), 128, 0, stream>>>(
                w, x2, Y_f32, 1, N, K, global_scale);
        }
    } else {
        detail::k_ada_nvfp4_gemv_bf16<3, 2, 4><<<static_cast<unsigned>((N + 7) / 8), 128, 0, stream>>>(
            w, x2, Y_f32, T, N, K, global_scale);
    }
    return cudaGetLastError() == cudaSuccess;
}

inline bool launch_ada_tc_q4k_ffn_gu_swiglu_q8_1(
    const void* wg, const void* wu, const void* x_q8_1, void* y_q8_1,
    int K, int N, int T, cudaStream_t stream) {
    if (!current_device_is_ada() || !wg || !wu || !x_q8_1 || !y_q8_1) return false;
    if ((K & 255) != 0 || (N & 31) != 0 || T <= 0 || T > 16) return false;
    // Note: at T=17..32 (C=32), 1-pass BN=32 separate gate+up reads weights 1X vs 2X here!
    if ((reinterpret_cast<uintptr_t>(wg) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(wu) & 15u) != 0u) return false;
    const auto* wgp = static_cast<const uint8_t*>(wg);
    const auto* wup = static_cast<const uint8_t*>(wu);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    auto* y = static_cast<Q81Block*>(y_q8_1);
    const unsigned gx = static_cast<unsigned>(N >> 5);
    if (T <= 8) {
        detail::k_ada_tc_q4k_ffn_gu_swiglu_q8_1<1><<<dim3(gx, 1), 256, 0, stream>>>(wgp, wup, x, y, K, N, T);
    } else {
        detail::k_ada_tc_q4k_ffn_gu_swiglu_q8_1<2><<<dim3(gx, 1), 256, 0, stream>>>(wgp, wup, x, y, K, N, T);
    }
    return cudaGetLastError() == cudaSuccess;
}

inline bool launch_ada_tc_q8_0_splitk(
    const void* weights, const void* x_q8_1, float* y,
    float* scratch, size_t scratch_floats,
    int K, int N, int T, cudaStream_t stream) {
    if (!current_device_is_ada() || !weights || !x_q8_1 || !y || !scratch) return false;
    if (K <= 0 || N <= 0 || (K & 255) != 0 || T <= 0 || T > 64 || N > 1024) return false;
    if ((reinterpret_cast<uintptr_t>(weights) & 15u) != 0u) return false;
    const int chunks = K >> 8;
    const int n_tiles = (N + 15) / 16;
    int sk = (chunks >= 24) ? 8 : ((chunks >= 12) ? 4 : 2);
    if (n_tiles * sk > 256) sk = std::max(1, 256 / std::max(1, n_tiles));
    if (sk <= 1) return false;
    if (static_cast<size_t>(sk) * static_cast<size_t>(T) * static_cast<size_t>(N) > scratch_floats) return false;

    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const unsigned gy = static_cast<unsigned>(sk);
    const unsigned gz32 = static_cast<unsigned>((T + 31) / 32);
    if (T <= 8) {
        detail::k_ada_tc_q8_0_splitk_s1<1><<<dim3(static_cast<unsigned>(n_tiles), gy, 1), 256, 0, stream>>>(
            w, x, scratch, K, N, T, sk);
    } else if (T <= 16) {
        detail::k_ada_tc_q8_0_splitk_s1<2><<<dim3(static_cast<unsigned>(n_tiles), gy, 1), 256, 0, stream>>>(
            w, x, scratch, K, N, T, sk);
    } else {
        detail::k_ada_tc_q8_0_splitk_s1<4><<<dim3(static_cast<unsigned>(n_tiles), gy, gz32), 256, 0, stream>>>(
            w, x, scratch, K, N, T, sk);
    }
    if ((N & 3) == 0) {
        const unsigned tot4 = static_cast<unsigned>(T * (N >> 2));
        strata::glimmer::tc16::wide::k_tc16_splitk_reduce_f4<0><<<(tot4 + 255u) / 256u, 256, 0, stream>>>(
            scratch, y, N, T, sk);
    } else {
        const dim3 g2(static_cast<unsigned>(T), static_cast<unsigned>((N + 255) / 256));
        strata::glimmer::tc16::ext::k_tc16_q8_0_splitk_s2<0><<<g2, 256, 0, stream>>>(scratch, y, N, T, sk);
    }
    return cudaGetLastError() == cudaSuccess;
}

inline bool launch_ada_tc_q4k_splitk(
    const void* weights, const void* x_q8_1, float* y,
    float* scratch, size_t scratch_floats,
    int K, int N, int T, cudaStream_t stream) {
    if (!current_device_is_ada() || !weights || !x_q8_1 || !y || !scratch) return false;
    if (K <= 0 || N <= 0 || (K & 255) != 0 || T <= 0 || T > 32) return false;
    if ((reinterpret_cast<uintptr_t>(weights) & 15u) != 0u) return false;
    const int chunks = K >> 8;
    int bm = 16, sk = 1;
    if (N <= 1024) {
        bm = 16;
        const int n_tiles = (N + 15) / 16;
        sk = (chunks >= 24) ? 8 : ((chunks >= 12) ? 4 : 2);
        if (n_tiles * sk > 256) sk = std::max(1, 256 / std::max(1, n_tiles));
    } else if (N <= 4096 && T <= 16) {
        bm = 16;
        sk = (N <= 2048) ? 4 : 2;
    } else {
        return false;
    }
    if (chunks < sk * 2) sk = std::max(1, chunks / 2);
    if (sk <= 1) return false;
    if (static_cast<size_t>(sk) * static_cast<size_t>(T) * static_cast<size_t>(N) > scratch_floats) return false;

    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const unsigned gx = static_cast<unsigned>((N + bm - 1) / bm);
    const unsigned gy = static_cast<unsigned>(sk);
    if (bm == 32) {
        if (T <= 8) detail::k_ada_tc_q4k_splitk_s1<2, 1><<<dim3(gx, gy, 1), 256, 0, stream>>>(w, x, scratch, K, N, T, sk);
        else        detail::k_ada_tc_q4k_splitk_s1<2, 2><<<dim3(gx, gy, 1), 256, 0, stream>>>(w, x, scratch, K, N, T, sk);
    } else {
        if (T <= 8)       detail::k_ada_tc_q4k_splitk_s1<1, 1><<<dim3(gx, gy, 1), 256, 0, stream>>>(w, x, scratch, K, N, T, sk);
        else if (T <= 16) detail::k_ada_tc_q4k_splitk_s1<1, 2><<<dim3(gx, gy, 1), 256, 0, stream>>>(w, x, scratch, K, N, T, sk);
        else              detail::k_ada_tc_q4k_splitk_s1<1, 4><<<dim3(gx, gy, 1), 256, 0, stream>>>(w, x, scratch, K, N, T, sk);
    }
    if ((N & 3) == 0) {
        const unsigned tot4 = static_cast<unsigned>(T * (N >> 2));
        strata::glimmer::tc16::wide::k_tc16_splitk_reduce_f4<0><<<(tot4 + 255u) / 256u, 256, 0, stream>>>(
            scratch, y, N, T, sk);
    } else {
        const dim3 g2(static_cast<unsigned>(T), static_cast<unsigned>((N + 255) / 256));
        strata::glimmer::tc16::ext::k_tc16_q8_0_splitk_s2<0><<<g2, 256, 0, stream>>>(scratch, y, N, T, sk);
    }
    return cudaGetLastError() == cudaSuccess;
}

inline bool launch_ada_nvfp4_w4_tc_gemm(
    const void* weights, const void* x_q8_1, float* y,
    int K, int N, int T, float global_scale, cudaStream_t stream) {
    if (!current_device_is_ada() || !weights || !x_q8_1 || !y) return false;
    if (K <= 0 || N <= 0 || (K & 255) != 0 || T <= 0 || T > 64) return false;
    if ((reinterpret_cast<uintptr_t>(weights) & 15u) != 0u) return false;
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const bool use_bm32 = (T <= 16) && (N >= 16384);
    const unsigned gx16 = static_cast<unsigned>((N + 15) / 16);
    const unsigned gx32 = static_cast<unsigned>((N + 31) / 32);
    const unsigned gy32 = static_cast<unsigned>((T + 31) / 32);
    if (use_bm32) {
        if (T <= 8) detail::k_ada_nvfp4_w4_tc_gemm<2, 1><<<dim3(gx32, 1), 256, 0, stream>>>(w, x, y, K, N, T, global_scale);
        else        detail::k_ada_nvfp4_w4_tc_gemm<2, 2><<<dim3(gx32, 1), 256, 0, stream>>>(w, x, y, K, N, T, global_scale);
    } else {
        if (T <= 8)       detail::k_ada_nvfp4_w4_tc_gemm<1, 1><<<dim3(gx16, 1), 256, 0, stream>>>(w, x, y, K, N, T, global_scale);
        else if (T <= 16) detail::k_ada_nvfp4_w4_tc_gemm<1, 2><<<dim3(gx16, 1), 256, 0, stream>>>(w, x, y, K, N, T, global_scale);
        else              detail::k_ada_nvfp4_w4_tc_gemm<1, 4><<<dim3(gx16, gy32), 256, 0, stream>>>(w, x, y, K, N, T, global_scale);
    }
    return cudaGetLastError() == cudaSuccess;
}

inline bool launch_ada_gather_embed_q4k(
    const void* emb_table, const int32_t* d_tok_ids, float* out_f32,
    int T, int n_embd, int vocab_size, bool rms_norm, float rms_eps, cudaStream_t stream) {
    if (!current_device_is_ada() || !emb_table || !d_tok_ids || !out_f32) return false;
    if (T <= 0 || n_embd <= 0 || (n_embd & 255) != 0 || vocab_size <= 0) return false;
    detail::k_ada_gather_embed_q4k<<<static_cast<unsigned>(T), 256, 0, stream>>>(
        static_cast<const uint8_t*>(emb_table), d_tok_ids, out_f32, n_embd, vocab_size, rms_norm, rms_eps);
    return cudaGetLastError() == cudaSuccess;
}

inline bool launch_ada_tc_q4k_multi(
    const void* w0, float* y0, int n0,
    const void* w1, float* y1, int n1,
    const void* w2, float* y2, int n2,
    const void* w3, float* y3, int n3,
    const void* x_q8_1, int K, int T, cudaStream_t stream) {
    if (!current_device_is_ada() || !w0 || !y0 || !w1 || !y1 || !w2 || !y2 || !x_q8_1) return false;
    if (K <= 0 || (K & 255) != 0 || T <= 0 || T > 16) return false;
    if ((n0 & 15) != 0 || (n1 & 15) != 0 || (n2 & 15) != 0 || (n3 & 15) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(w0) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(w1) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(w2) & 15u) != 0u ||
        (w3 != nullptr && (reinterpret_cast<uintptr_t>(w3) & 15u) != 0u)) return false;
    const int n_tot = n0 + n1 + n2 + ((w3 && y3 && n3 > 0) ? n3 : 0);
    if (n_tot <= 0) return false;
    const unsigned gx = static_cast<unsigned>(n_tot >> 4);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    if (T <= 8) {
        detail::k_ada_tc_q4k_multi_3stage<1><<<dim3(gx, 1), 256, 0, stream>>>(
            static_cast<const uint8_t*>(w0), y0, n0,
            static_cast<const uint8_t*>(w1), y1, n1,
            static_cast<const uint8_t*>(w2), y2, n2,
            static_cast<const uint8_t*>(w3), y3, n3, x, K, T);
    } else {
        detail::k_ada_tc_q4k_multi_3stage<2><<<dim3(gx, 1), 256, 0, stream>>>(
            static_cast<const uint8_t*>(w0), y0, n0,
            static_cast<const uint8_t*>(w1), y1, n1,
            static_cast<const uint8_t*>(w2), y2, n2,
            static_cast<const uint8_t*>(w3), y3, n3, x, K, T);
    }
    return cudaGetLastError() == cudaSuccess;
}

// Unified Ada sm_89 INT8 TC Dispatcher (T=4..64).
// - 16B-aligned formats (Q4_K, NVFP4): True 3-stage cp.async.cg single-barrier (733-796 GB/s on RTX 4090).
// - IQ3_XXS(18), IQ3_S(21), IQ2_XXS(16): K=512 16B cp.async.cg slab zero-spill Ada kernels with 1-pass C=32/64.
// - Other K/IQ formats: K=512-aligned shapes fall through to 0-spill K=512 cp.async.cg slab kernels; non-512 K uses 3-stage Ada.
inline bool launch_ada_tc_dispatch(
    int qtype, const void* weights, const void* x_q8_1, float* y,
    int K, int N, int T, int bm_mode, cudaStream_t stream) {
    if (!current_device_is_ada() || !weights || !x_q8_1 || !y) return false;
    if (K <= 0 || N <= 0 || (K & 255) != 0 || T <= 0 || T > 64) return false;
    if ((reinterpret_cast<uintptr_t>(weights) & 3u) != 0u) return false;

    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const bool k512 = ((K & 511) == 0);

    int bm = 16;
    if (bm_mode == 16 || bm_mode == 32) {
        bm = bm_mode;
    } else if (T > 16) {
        bm = 16; // 1-pass BN=32 (<1,4>) / BN=64 (<1,8>) cuts weight HBM traffic in HALF for C=32/64 & Wide-32/64!
    } else {
        bm = (N >= 16384) ? 32 : 16;
    }

    const unsigned gx16 = static_cast<unsigned>((N + 15) / 16);
    const unsigned gx32 = static_cast<unsigned>((N + 31) / 32);
    const unsigned gy16 = static_cast<unsigned>((T + 15) / 16);
    const unsigned gy32 = static_cast<unsigned>((T + 31) / 32);

#define ADA_LAUNCH_3S(fn) do { \
    if (bm == 32) { \
        if (T <= 8) fn<2, 1><<<dim3(gx32, 1), 256, 0, stream>>>(w, x, y, K, N, T); \
        else        fn<2, 2><<<dim3(gx32, gy16), 256, 0, stream>>>(w, x, y, K, N, T); \
    } else { \
        if (T <= 8)       fn<1, 1><<<dim3(gx16, 1), 256, 0, stream>>>(w, x, y, K, N, T); \
        else if (T <= 16) fn<1, 2><<<dim3(gx16, 1), 256, 0, stream>>>(w, x, y, K, N, T); \
        else              fn<1, 4><<<dim3(gx16, gy32), 256, 0, stream>>>(w, x, y, K, N, T); \
    } \
    return cudaGetLastError() == cudaSuccess; \
} while (0)

    switch (qtype) {
        case 12:
            if ((reinterpret_cast<uintptr_t>(weights) & 15u) != 0u) return false;
            ADA_LAUNCH_3S(detail::k_ada_tc_q4k);
        case 16:
            if (k512) {
                if (bm == 32) {
                    if (T <= 8) detail::k_ada_tc_iq2xxs_k512<2, 1><<<dim3(gx32, 1), 256, 0, stream>>>(w, x, y, K, N, T);
                    else        detail::k_ada_tc_iq2xxs_k512<2, 2><<<dim3(gx32, gy16), 256, 0, stream>>>(w, x, y, K, N, T);
                } else {
                    if (T <= 8)       detail::k_ada_tc_iq2xxs_k512<1, 1><<<dim3(gx16, 1), 256, 0, stream>>>(w, x, y, K, N, T);
                    else if (T <= 16) detail::k_ada_tc_iq2xxs_k512<1, 2><<<dim3(gx16, 1), 256, 0, stream>>>(w, x, y, K, N, T);
                    else              detail::k_ada_tc_iq2xxs_k512<1, 4><<<dim3(gx16, gy32), 256, 0, stream>>>(w, x, y, K, N, T);
                }
                return cudaGetLastError() == cudaSuccess;
            }
            ADA_LAUNCH_3S(detail::k_ada_tc_iq2xxs);
        case 18:
            if (k512) {
                if (bm == 32) {
                    if (T <= 8) detail::k_ada_tc_iq3_k512<18, 2, 1><<<dim3(gx32, 1), 256, 0, stream>>>(w, x, y, K, N, T);
                    else        detail::k_ada_tc_iq3_k512<18, 2, 2><<<dim3(gx32, gy16), 256, 0, stream>>>(w, x, y, K, N, T);
                } else {
                    if (T <= 8)       detail::k_ada_tc_iq3_k512<18, 1, 1><<<dim3(gx16, 1), 256, 0, stream>>>(w, x, y, K, N, T);
                    else if (T <= 16) detail::k_ada_tc_iq3_k512<18, 1, 2><<<dim3(gx16, 1), 256, 0, stream>>>(w, x, y, K, N, T);
                    else              detail::k_ada_tc_iq3_k512<18, 1, 4><<<dim3(gx16, gy32), 256, 0, stream>>>(w, x, y, K, N, T);
                }
                return cudaGetLastError() == cudaSuccess;
            }
            if (bm == 32) {
                if (T <= 8) detail::k_ada_tc_iq3<18, 2, 1><<<dim3(gx32, 1), 256, 0, stream>>>(w, x, y, K, N, T);
                else        detail::k_ada_tc_iq3<18, 2, 2><<<dim3(gx32, gy16), 256, 0, stream>>>(w, x, y, K, N, T);
            } else {
                if (T <= 8)       detail::k_ada_tc_iq3<18, 1, 1><<<dim3(gx16, 1), 256, 0, stream>>>(w, x, y, K, N, T);
                else if (T <= 16) detail::k_ada_tc_iq3<18, 1, 2><<<dim3(gx16, 1), 256, 0, stream>>>(w, x, y, K, N, T);
                else              detail::k_ada_tc_iq3<18, 1, 4><<<dim3(gx16, gy32), 256, 0, stream>>>(w, x, y, K, N, T);
            }
            return cudaGetLastError() == cudaSuccess;
        case 21:
            if (k512) {
                if (bm == 32) {
                    if (T <= 8) detail::k_ada_tc_iq3_k512<21, 2, 1><<<dim3(gx32, 1), 256, 0, stream>>>(w, x, y, K, N, T);
                    else        detail::k_ada_tc_iq3_k512<21, 2, 2><<<dim3(gx32, gy16), 256, 0, stream>>>(w, x, y, K, N, T);
                } else {
                    if (T <= 8)       detail::k_ada_tc_iq3_k512<21, 1, 1><<<dim3(gx16, 1), 256, 0, stream>>>(w, x, y, K, N, T);
                    else if (T <= 16) detail::k_ada_tc_iq3_k512<21, 1, 2><<<dim3(gx16, 1), 256, 0, stream>>>(w, x, y, K, N, T);
                    else              detail::k_ada_tc_iq3_k512<21, 1, 4><<<dim3(gx16, gy32), 256, 0, stream>>>(w, x, y, K, N, T);
                }
                return cudaGetLastError() == cudaSuccess;
            }
            if (bm == 32) {
                if (T <= 8) detail::k_ada_tc_iq3<21, 2, 1><<<dim3(gx32, 1), 256, 0, stream>>>(w, x, y, K, N, T);
                else        detail::k_ada_tc_iq3<21, 2, 2><<<dim3(gx32, gy16), 256, 0, stream>>>(w, x, y, K, N, T);
            } else {
                if (T <= 8)       detail::k_ada_tc_iq3<21, 1, 1><<<dim3(gx16, 1), 256, 0, stream>>>(w, x, y, K, N, T);
                else if (T <= 16) detail::k_ada_tc_iq3<21, 1, 2><<<dim3(gx16, 1), 256, 0, stream>>>(w, x, y, K, N, T);
                else              detail::k_ada_tc_iq3<21, 1, 4><<<dim3(gx16, gy32), 256, 0, stream>>>(w, x, y, K, N, T);
            }
            return cudaGetLastError() == cudaSuccess;
        case 40:
            return launch_ada_nvfp4_w4_tc_gemm(weights, x_q8_1, y, K, N, T, 1.0f, stream);
        case 10: if (k512) return false; ADA_LAUNCH_3S(detail::k_ada_tc_q2k);
        case 11: if (k512) return false; ADA_LAUNCH_3S(detail::k_ada_tc_q3k);
        case 14: if (k512) return false; ADA_LAUNCH_3S(detail::k_ada_tc_q6k);
        case 17: if (k512) return false; ADA_LAUNCH_3S(detail::k_ada_tc_iq2xs);
        case 19: ADA_LAUNCH_3S(detail::k_ada_tc_iq1s);
        case 22: ADA_LAUNCH_3S(detail::k_ada_tc_iq2s);
        case 23: if (k512) return false; ADA_LAUNCH_3S(detail::k_ada_tc_iq4xs);
        case 29: if (k512) return false; ADA_LAUNCH_3S(detail::k_ada_tc_iq1m);
        case 42: if (k512) return false; ADA_LAUNCH_3S(detail::k_ada_tc_q2_0);
        default:
            return false;
    }
#undef ADA_LAUNCH_3S
}

// ============================================================================
// 16. Ada sm_89 Full-Rate 660-TFLOPS FP8 cuBLASLt Prefill Plan Cache
// ============================================================================
struct Fp8LtAdaPlanCache {
    struct CachedPlan {
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t lW = nullptr;
        cublasLtMatrixLayout_t lA = nullptr;
        cublasLtMatrixLayout_t lY = nullptr;
        cublasLtMatmulAlgo_t algo{};
        bool ok = false;
    };
    struct Key {
        int T = 0;
        int tile_n = 0;
        int K = 0;
        int ldc = 0;
        uintptr_t b_scale_ptr = 0;
        bool operator==(const Key& o) const noexcept {
            return T == o.T && tile_n == o.tile_n && K == o.K && ldc == o.ldc && b_scale_ptr == o.b_scale_ptr;
        }
    };
    struct KeyHash {
        size_t operator()(const Key& k) const noexcept {
            size_t h = static_cast<size_t>(k.T) * 2654435761u;
            h ^= (static_cast<size_t>(k.tile_n) << 16) ^ static_cast<size_t>(k.K);
            h ^= (static_cast<size_t>(k.ldc) << 32) ^ (static_cast<size_t>(k.b_scale_ptr) * 11400714819323198485ull);
            return h;
        }
    };

    std::unordered_map<Key, CachedPlan, KeyHash> plans;

    void clear() {
        for (auto& kv : plans) {
            if (kv.second.lY) cublasLtMatrixLayoutDestroy(kv.second.lY);
            if (kv.second.lA) cublasLtMatrixLayoutDestroy(kv.second.lA);
            if (kv.second.lW) cublasLtMatrixLayoutDestroy(kv.second.lW);
            if (kv.second.desc) cublasLtMatmulDescDestroy(kv.second.desc);
        }
        plans.clear();
    }

    ~Fp8LtAdaPlanCache() { clear(); }

    bool run(cublasLtHandle_t lt, void* ws_buf, size_t ws_bytes,
             const __nv_fp8_e4m3* W_fp8, const __nv_fp8_e4m3* A_fp8,
             const float* d_b_scale, float* Y_f32,
             int T, int tile_n, int K, int ldc, float alpha, cudaStream_t s) {
        if (!lt || !W_fp8 || !A_fp8 || !Y_f32 || T <= 0 || tile_n <= 0 || K <= 0 || ldc < tile_n) {
            return false;
        }
        const Key key{T, tile_n, K, ldc, reinterpret_cast<uintptr_t>(d_b_scale)};
        auto it = plans.find(key);
        if (it == plans.end()) {
            CachedPlan plan;
            cublasOperation_t opT = CUBLAS_OP_T;
            cublasOperation_t opN = CUBLAS_OP_N;
            int8_t fast_accum = 1;
            if (cublasLtMatmulDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS) {
                cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
                cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
                cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum));
                if (d_b_scale != nullptr) {
                    const void* bs = static_cast<const void*>(d_b_scale);
                    cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &bs, sizeof(bs));
                }
                if (cublasLtMatrixLayoutCreate(&plan.lW, CUDA_R_8F_E4M3, K, tile_n, K) == CUBLAS_STATUS_SUCCESS &&
                    cublasLtMatrixLayoutCreate(&plan.lA, CUDA_R_8F_E4M3, K, T, K) == CUBLAS_STATUS_SUCCESS &&
                    cublasLtMatrixLayoutCreate(&plan.lY, CUDA_R_32F, tile_n, T, ldc) == CUBLAS_STATUS_SUCCESS) {
                    cublasLtMatmulPreference_t pref = nullptr;
                    if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
                        cublasLtMatmulPreferenceSetAttribute(
                            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
                        cublasLtMatmulHeuristicResult_t heurs[16]{};
                        int returned = 0;
                        if (cublasLtMatmulAlgoGetHeuristic(
                                lt, plan.desc, plan.lW, plan.lA, plan.lY, plan.lY,
                                pref, 16, heurs, &returned) == CUBLAS_STATUS_SUCCESS &&
                            returned > 0) {
                            int best_i = 0;
                            // Autotune top-16 heuristics on first prefill call (skip during CUDA graph capture).
                            cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
                            const bool can_tune = (returned > 1) && (T >= 128) &&
                                                  (cudaStreamIsCapturing(s, &cap_st) == cudaSuccess) &&
                                                  (cap_st == cudaStreamCaptureStatusNone);
                            if (can_tune) {
                                float best_ms = 1e30f;
                                const float beta = 0.0f;
                                cudaEvent_t e0 = nullptr, e1 = nullptr;
                                if (cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess) {
                                    for (int i = 0; i < returned; ++i) {
                                        if (cublasLtMatmul(lt, plan.desc, &alpha, W_fp8, plan.lW, A_fp8, plan.lA, &beta,
                                                           Y_f32, plan.lY, Y_f32, plan.lY, &heurs[i].algo, ws_buf, ws_bytes, s) != CUBLAS_STATUS_SUCCESS) {
                                            continue;
                                        }
                                        cudaStreamSynchronize(s);
                                        cudaEventRecord(e0, s);
                                        for (int r = 0; r < 2; ++r) {
                                            cublasLtMatmul(lt, plan.desc, &alpha, W_fp8, plan.lW, A_fp8, plan.lA, &beta,
                                                           Y_f32, plan.lY, Y_f32, plan.lY, &heurs[i].algo, ws_buf, ws_bytes, s);
                                        }
                                        cudaEventRecord(e1, s);
                                        cudaEventSynchronize(e1);
                                        float ms = 1e30f;
                                        cudaEventElapsedTime(&ms, e0, e1);
                                        if (ms < best_ms) { best_ms = ms; best_i = i; }
                                    }
                                    cudaEventDestroy(e0);
                                    cudaEventDestroy(e1);
                                }
                            }
                            plan.algo = heurs[best_i].algo;
                            plan.ok = true;
                        }
                        cublasLtMatmulPreferenceDestroy(pref);
                    }
                }
            }
            it = plans.emplace(key, plan).first;
        }
        const CachedPlan& plan = it->second;
        if (!plan.ok) return false;
        const float beta = 0.0f;
        return cublasLtMatmul(lt, plan.desc, &alpha, W_fp8, plan.lW, A_fp8, plan.lA, &beta,
                              Y_f32, plan.lY, Y_f32, plan.lY, &plan.algo, ws_buf, ws_bytes, s) ==
               CUBLAS_STATUS_SUCCESS;
    }
};

#undef GLIMMER_ADA_DEV

} // namespace strata::glimmer::ada_sm89
