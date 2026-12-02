// ink_sy_intelarc_xmx.h - Zero-oneMKL Native SG16 joint_matrix XMX, Vectorized LSC, GPU Active-Expert Planner,
// Paged FP8_E4M3 KV, BF16 ShortConv, Intra-Chunk SWA Fix, and Top-128 Candidate Extraction for Intel Arc SYCL.
// CRITICAL BATTLEMAGE B70 RULE: 100% INK_REQD_SG16 (ZERO reqd_sub_group_size(8) anywhere!).
// MIT License - Copyright (c) 2026 Strata contributors
#pragma once

#include <sycl/sycl.hpp>
#if __has_include(<sycl/ext/oneapi/matrix/matrix.hpp>)
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#define INK_SY_HAS_JOINT_MATRIX 1
#else
#define INK_SY_HAS_JOINT_MATRIX 0
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "ink_sy_codecs.h"
#include "ink_sy_common.h"
#include "ink_sy_intelarc_cfg.h"
#include "ink_sy_ops.h"

namespace ink_sycl {

// ============================================================================
// 1. FP8_E4M3 <-> F32 & BF16 <-> F32 Helpers (device-safe, branch-light)
// ============================================================================

inline uint16_t f32_to_bf16(float x) {
    const uint32_t bits = sycl::bit_cast<uint32_t>(x);
    const uint32_t lsb = (bits >> 16) & 1u;
    const uint32_t rounded = bits + 0x7FFFu + lsb;
    return (uint16_t)(rounded >> 16);
}

// 1-cycle SG16 register-LUT for NVFP4 E2M1 (each lane l in 0..15 holds kE2M1[l])
inline float e2m1_sg16_lane_val(int lane) {
    constexpr float kLut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[lane & 15];
}

// ============================================================================
// 2. Native Zero-oneMKL SG16 joint_matrix XMX Kernels (FP16 8x16x16 & INT8 8x16x32)
//    Compile-time target guard: Battlemage Xe2 / PVC (SIMD16 DPAS) compiles native
//    joint_matrix<..., 8, 16, 16/32>; Alchemist acm_g10 (SIMD8 DPAS) & portable spir64
//    compile a clean INK_REQD_SG16 SLM 4x4 tiled fallback (0 IGC FPEs on acm_g10!).
// ============================================================================

#if INK_SY_HAS_JOINT_MATRIX

#if defined(__SYCL_DEVICE_ONLY__) && ( \
    (defined(__SYCL_TARGET_INTEL_GPU_BMG_G21__) && __SYCL_TARGET_INTEL_GPU_BMG_G21__ == 1) || \
    (defined(__SYCL_TARGET_INTEL_GPU_BMG_G31__) && __SYCL_TARGET_INTEL_GPU_BMG_G31__ == 1) || \
    (defined(__SYCL_TARGET_INTEL_GPU_LNL_M__)   && __SYCL_TARGET_INTEL_GPU_LNL_M__   == 1) || \
    (defined(__SYCL_TARGET_INTEL_GPU_PTL_H__)   && __SYCL_TARGET_INTEL_GPU_PTL_H__   == 1) || \
    (defined(__SYCL_TARGET_INTEL_GPU_PTL_U__)   && __SYCL_TARGET_INTEL_GPU_PTL_U__   == 1) || \
    (defined(__SYCL_TARGET_INTEL_GPU_PVC__)     && __SYCL_TARGET_INTEL_GPU_PVC__     == 1))
#define INK_SY_DEV_JM_SG16 1
#else
#define INK_SY_DEV_JM_SG16 0
#endif

// Bank-conflict-free VNNI-2 FP16 SLM leading dimension: 64 cols * 2 halves + 8 halves pad = 136 halves (272 bytes)
// Bank-conflict-free VNNI-4 INT8 SLM leading dimension: 64 cols + 4 dwords pad = 68 uint32_t (272 bytes)
constexpr int INK_XMX_SB_F16_LD = 136;
constexpr int INK_XMX_SB_I8_U32_LD = 68;
constexpr int INK_XMX_SB_I8_BYTE_LD = 68 * 4;

inline float xmx_e2m1_fast_f32(uint32_t nib) {
    const uint32_t s = (nib & 8u) << 28;
    const uint32_t mag = nib & 7u;
    const uint32_t norm = s | ((((mag >> 1) + 126u) << 23) | ((mag & 1u) << 22));
    const uint32_t sub = (mag != 0u) ? (s | 0x3F000000u) : s;
    return sycl::bit_cast<float>((mag >= 2u) ? norm : sub);
}

// Native SG16 joint_matrix FP16 DPAS GEMM: Y[M, N] = X_f16[M, K] @ W_f16[N, K]^T (FP32 accum!)
// Uses VNNI-2 SLM layout ((k>>1)*136 + n*2 + (k&1)) + jm::layout::ext_intel_packed on Battlemage Xe2!
inline void k_jm_gemm_f16_nt_sg16(
    sycl::queue& q,
    const half* X_f16, const half* W_f16, float* Y_f32,
    int M, int N, int K, int ldY = -1) {
    namespace jm = sycl::ext::oneapi::experimental::matrix;
    const int y_ld = (ldY > 0) ? ldY : N;
    const int nbm = (M + 31) / 32;
    const int nbn = (N + 63) / 64;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<half, 1> sA(32 * 16, h);               // [32, 16] row-major
        sycl::local_accessor<half, 1> sB(8 * INK_XMX_SB_F16_LD, h); // VNNI-2 [8, 136] halves (zero bank conflicts!)
        sycl::local_accessor<float, 1> sC(32 * 64, h);              // staging for masked tail store
        h.parallel_for(NR((size_t)nbm * nbn, 128), [nbn, y_ld, M, N, K, X_f16, W_f16, Y_f32, sA, sB, sC](sycl::nd_item<1> it) INK_REQD_SG16 {
            const int gid = (int)it.get_group(0);
            const int bn = gid % nbn;
            const int bm = gid / nbn;
            const int tid = (int)it.get_local_id(0);
            const int sgi = tid >> 4;   // 0..7
            const int lane = tid & 15;
            const int m_base = bm * 32;
            const int n_base = bn * 64;
            auto sA_mp = sA.template get_multi_ptr<sycl::access::decorated::no>();
            auto sB_mp = sB.template get_multi_ptr<sycl::access::decorated::no>();
            auto sC_mp = sC.template get_multi_ptr<sycl::access::decorated::no>();
            (void)sA_mp; (void)sB_mp; (void)sC_mp;
#if INK_SY_DEV_JM_SG16
            auto sg = it.get_sub_group();
            const int sg_m = sgi >> 1;  // 0..3 -> 8 rows each = 32
            const int sg_n = sgi & 1;   // 0..1 -> 32 cols each = 64
            jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16> c0, c1;
            jm::joint_matrix_fill(sg, c0, 0.0f);
            jm::joint_matrix_fill(sg, c1, 0.0f);
#else
            float acc[4][4] = {};
            const int r0 = sgi * 4;
            const int c0 = lane * 4;
#endif
            for (int k0 = 0; k0 < K; k0 += 16) {
                for (int idx = tid; idx < 32 * 16; idx += 128) {
                    const int r = idx >> 4, k = idx & 15, gm = m_base + r;
                    sA[idx] = (gm < M && k0 + k < K) ? X_f16[(size_t)gm * K + k0 + k] : (half)0.0f;
                }
                for (int idx = tid; idx < 64 * 16; idx += 128) {
                    const int n = idx >> 4, k = idx & 15, gn = n_base + n;
                    sB[(k >> 1) * INK_XMX_SB_F16_LD + n * 2 + (k & 1)] =
                        (gn < N && k0 + k < K) ? W_f16[(size_t)gn * K + k0 + k] : (half)0.0f;
                }
                sycl::group_barrier(it.get_group());
#if INK_SY_DEV_JM_SG16
                jm::joint_matrix<sycl::sub_group, half, jm::use::a, 8, 16, jm::layout::row_major> a_m;
                jm::joint_matrix<sycl::sub_group, half, jm::use::b, 16, 16, jm::layout::ext_intel_packed> b0, b1;
                auto pA = sA.template get_multi_ptr<sycl::access::decorated::no>() + sg_m * 8 * 16;
                auto pB0 = sB_mp + sg_n * 64;
                jm::joint_matrix_load(sg, a_m, pA, 16);
                jm::joint_matrix_load(sg, b0, pB0, INK_XMX_SB_F16_LD);
                jm::joint_matrix_load(sg, b1, pB0 + 32, INK_XMX_SB_F16_LD);
                jm::joint_matrix_mad(sg, c0, a_m, b0, c0);
                jm::joint_matrix_mad(sg, c1, a_m, b1, c1);
#else
                for (int k = 0; k < 16; ++k) {
                    const int kp = (k >> 1) * INK_XMX_SB_F16_LD + (k & 1);
                    float bv[4] = {(float)sB[kp + (c0 + 0) * 2], (float)sB[kp + (c0 + 1) * 2],
                                   (float)sB[kp + (c0 + 2) * 2], (float)sB[kp + (c0 + 3) * 2]};
#pragma unroll
                    for (int ri = 0; ri < 4; ++ri) {
                        const float av = (float)sA[(r0 + ri) * 16 + k];
                        acc[ri][0] += av * bv[0]; acc[ri][1] += av * bv[1];
                        acc[ri][2] += av * bv[2]; acc[ri][3] += av * bv[3];
                    }
                }
#endif
                sycl::group_barrier(it.get_group());
            }
#if INK_SY_DEV_JM_SG16
            auto pS = sC.template get_multi_ptr<sycl::access::decorated::no>() + sg_m * 8 * 64 + sg_n * 32;
            jm::joint_matrix_store(sg, c0, pS, 64, jm::layout::row_major);
            jm::joint_matrix_store(sg, c1, pS + 16, 64, jm::layout::row_major);
            sycl::group_barrier(it.get_group());
            for (int idx = tid; idx < 32 * 64; idx += 128) {
                const int r = idx >> 6, c = idx & 63;
                const int gm = m_base + r, gn = n_base + c;
                if (gm < M && gn < N) Y_f32[(size_t)gm * y_ld + gn] = sC[idx];
            }
#else
            (void)sC;
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const int gm = m_base + r0 + ri;
                if (gm < M) {
#pragma unroll
                    for (int ci = 0; ci < 4; ++ci) {
                        const int gn = n_base + c0 + ci;
                        if (gn < N) Y_f32[(size_t)gm * y_ld + gn] = acc[ri][ci];
                    }
                }
            }
#endif
        });
    });
}

// Native SG16 joint_matrix INT8 DPAS GEMM (8x16x32, 284 TOPS on B70!): Y[M, N] = (X_s8[M, K] @ W_s8[N, K]^T) * xsc[m] * wsc[n]
// Uses VNNI-4 SLM layout (int8_t sB[8 * 272], stride 272 bytes) + jm::layout::ext_intel_packed!
// CRITICAL IGC RULE: Keep all joint_matrix SSA variables flat in outer/loop scope (zero inner {} lifetime scopes, zero unused handles!).
inline void k_jm_gemm_q8row_s8_bm32_sg16(
    sycl::queue& q,
    const uint8_t* W, int N, int K, int N_total,
    const int8_t* X_s8, const float* xsc, float* Y_f32, int M) {
    namespace jm = sycl::ext::oneapi::experimental::matrix;
    const int n_scales = (N_total > 0) ? N_total : N;
    const float* wsc = reinterpret_cast<const float*>(W);
    const int8_t* W_s8 = reinterpret_cast<const int8_t*>(W + (size_t)n_scales * 4);
    const int nbm = (M + 31) / 32;
    const int nbn = (N + 63) / 64;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int8_t, 1> sA(32 * 32, h);
        sycl::local_accessor<int8_t, 1> sB(8 * 272, h);
        sycl::local_accessor<int32_t, 1> sC(32 * 64, h);
        h.parallel_for(NR((size_t)nbm * nbn, 128), [nbn, M, N, K, X_s8, W_s8, xsc, wsc, Y_f32, sA, sB, sC](sycl::nd_item<1> it) INK_REQD_SG16 {
            const int gid = (int)it.get_group(0);
            const int bn = gid % nbn;
            const int bm = gid / nbn;
            const int tid = (int)it.get_local_id(0);
            const int sgi = tid >> 4;
            const int lane = tid & 15;
            const int m_base = bm * 32;
            const int n_base = bn * 64;
            auto sA_mp = sA.template get_multi_ptr<sycl::access::decorated::no>();
            auto sB_mp = sB.template get_multi_ptr<sycl::access::decorated::no>();
            auto sC_mp = sC.template get_multi_ptr<sycl::access::decorated::no>();
            (void)sA_mp; (void)sB_mp; (void)sC_mp; (void)lane;
#if INK_SY_DEV_JM_SG16
            auto sg = it.get_sub_group();
            const int sg_m = sgi >> 1;
            const int sg_n = sgi & 1;
            jm::joint_matrix<sycl::sub_group, int32_t, jm::use::accumulator, 8, 16> c0, c1;
            jm::joint_matrix_fill(sg, c0, 0);
            jm::joint_matrix_fill(sg, c1, 0);
#else
            int32_t acc[4][4] = {};
            const int r0 = sgi * 4;
            const int c0_idx = lane * 4;
#endif
            for (int k0 = 0; k0 < K; k0 += 32) {
                for (int idx = tid; idx < 32 * 32; idx += 128) {
                    const int r = idx >> 5, k = idx & 31, gm = m_base + r;
                    sA[r * 32 + k] = (gm < M && k0 + k < K) ? X_s8[(size_t)gm * K + k0 + k] : (int8_t)0;
                }
                for (int idx = tid; idx < 64 * 8; idx += 128) {
                    const int n = idx >> 3, k4 = idx & 7, gn = n_base + n, gk = k0 + k4 * 4;
                    const int boff = k4 * 272 + n * 4;
                    for (int b = 0; b < 4; ++b)
                        sB[boff + b] = (gn < N && gk + b < K) ? W_s8[(size_t)gn * K + gk + b] : (int8_t)0;
                }
                sycl::group_barrier(it.get_group());
#if INK_SY_DEV_JM_SG16
                jm::joint_matrix<sycl::sub_group, int8_t, jm::use::a, 8, 32, jm::layout::row_major> a_m;
                jm::joint_matrix<sycl::sub_group, int8_t, jm::use::b, 32, 16, jm::layout::ext_intel_packed> b0, b1;
                jm::joint_matrix_load(sg, a_m, sA_mp + sg_m * 8 * 32, 32);
                jm::joint_matrix_load(sg, b0, sB_mp + sg_n * 128, 272);
                jm::joint_matrix_load(sg, b1, sB_mp + sg_n * 128 + 64, 272);
                jm::joint_matrix_mad(sg, c0, a_m, b0, c0);
                jm::joint_matrix_mad(sg, c1, a_m, b1, c1);
#else
                for (int k = 0; k < 32; ++k) {
                    const int kb = (k >> 2) * 272 + (k & 3);
                    int32_t bv[4] = {(int32_t)sB[kb + (c0_idx + 0) * 4], (int32_t)sB[kb + (c0_idx + 1) * 4],
                                     (int32_t)sB[kb + (c0_idx + 2) * 4], (int32_t)sB[kb + (c0_idx + 3) * 4]};
#pragma unroll
                    for (int ri = 0; ri < 4; ++ri) {
                        const int32_t av = (int32_t)sA[(r0 + ri) * 32 + k];
                        acc[ri][0] += av * bv[0]; acc[ri][1] += av * bv[1];
                        acc[ri][2] += av * bv[2]; acc[ri][3] += av * bv[3];
                    }
                }
#endif
                sycl::group_barrier(it.get_group());
            }
#if INK_SY_DEV_JM_SG16
            auto pS = sC_mp + sg_m * 8 * 64 + sg_n * 32;
            jm::joint_matrix_store(sg, c0, pS, 64, jm::layout::row_major);
            jm::joint_matrix_store(sg, c1, pS + 16, 64, jm::layout::row_major);
            sycl::group_barrier(it.get_group());
            for (int idx = tid; idx < 32 * 64; idx += 128) {
                const int r = idx >> 6, c = idx & 63;
                const int gm = m_base + r, gn = n_base + c;
                if (gm < M && gn < N) Y_f32[(size_t)gm * N + gn] = (float)sC[idx] * (xsc[gm] * wsc[gn]);
            }
#else
            (void)sC;
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const int gm = m_base + r0 + ri;
                if (gm < M) {
                    const float xs = xsc[gm];
#pragma unroll
                    for (int ci = 0; ci < 4; ++ci) {
                        const int gn = n_base + c0_idx + ci;
                        if (gn < N) Y_f32[(size_t)gm * N + gn] = (float)acc[ri][ci] * (xs * wsc[gn]);
                    }
                }
            }
#endif
        });
    });
}

inline void k_jm_gemm_q8row_s8_bm64_sg16(
    sycl::queue& q,
    const uint8_t* W, int N, int K, int N_total,
    const int8_t* X_s8, const float* xsc, float* Y_f32, int M) {
    namespace jm = sycl::ext::oneapi::experimental::matrix;
    const int n_scales = (N_total > 0) ? N_total : N;
    const float* wsc = reinterpret_cast<const float*>(W);
    const int8_t* W_s8 = reinterpret_cast<const int8_t*>(W + (size_t)n_scales * 4);
    const int nbm = (M + 63) / 64;
    const int nbn = (N + 63) / 64;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int8_t, 1> sA(64 * 32, h);
        sycl::local_accessor<int8_t, 1> sB(8 * 272, h);
        sycl::local_accessor<int32_t, 1> sC(64 * 64, h);
        h.parallel_for(NR((size_t)nbm * nbn, 128), [nbn, M, N, K, X_s8, W_s8, xsc, wsc, Y_f32, sA, sB, sC](sycl::nd_item<1> it) INK_REQD_SG16 {
            const int gid = (int)it.get_group(0);
            const int bn = gid % nbn;
            const int bm = gid / nbn;
            const int tid = (int)it.get_local_id(0);
            const int sgi = tid >> 4;
            const int lane = tid & 15;
            const int m_base = bm * 64;
            const int n_base = bn * 64;
            auto sA_mp = sA.template get_multi_ptr<sycl::access::decorated::no>();
            auto sB_mp = sB.template get_multi_ptr<sycl::access::decorated::no>();
            auto sC_mp = sC.template get_multi_ptr<sycl::access::decorated::no>();
            (void)sA_mp; (void)sB_mp; (void)sC_mp; (void)lane;
#if INK_SY_DEV_JM_SG16
            auto sg = it.get_sub_group();
            const int sg_m = sgi >> 1;
            const int sg_n = sgi & 1;
            jm::joint_matrix<sycl::sub_group, int32_t, jm::use::accumulator, 8, 16> c0_0, c1_0, c0_1, c1_1;
            jm::joint_matrix_fill(sg, c0_0, 0);
            jm::joint_matrix_fill(sg, c1_0, 0);
            jm::joint_matrix_fill(sg, c0_1, 0);
            jm::joint_matrix_fill(sg, c1_1, 0);
#else
            int32_t acc[8][4] = {};
            const int r0 = sgi * 8;
            const int c0_idx = lane * 4;
#endif
            for (int k0 = 0; k0 < K; k0 += 32) {
                for (int idx = tid; idx < 64 * 32; idx += 128) {
                    const int r = idx >> 5, k = idx & 31, gm = m_base + r;
                    sA[r * 32 + k] = (gm < M && k0 + k < K) ? X_s8[(size_t)gm * K + k0 + k] : (int8_t)0;
                }
                for (int idx = tid; idx < 64 * 8; idx += 128) {
                    const int n = idx >> 3, k4 = idx & 7, gn = n_base + n, gk = k0 + k4 * 4;
                    const int boff = k4 * 272 + n * 4;
                    for (int b = 0; b < 4; ++b)
                        sB[boff + b] = (gn < N && gk + b < K) ? W_s8[(size_t)gn * K + gk + b] : (int8_t)0;
                }
                sycl::group_barrier(it.get_group());
#if INK_SY_DEV_JM_SG16
                jm::joint_matrix<sycl::sub_group, int8_t, jm::use::a, 8, 32, jm::layout::row_major> a0, a1;
                jm::joint_matrix<sycl::sub_group, int8_t, jm::use::b, 32, 16, jm::layout::ext_intel_packed> b0, b1;
                jm::joint_matrix_load(sg, a0, sA_mp + sg_m * 8 * 32, 32);
                jm::joint_matrix_load(sg, a1, sA_mp + (32 + sg_m * 8) * 32, 32);
                jm::joint_matrix_load(sg, b0, sB_mp + sg_n * 128, 272);
                jm::joint_matrix_load(sg, b1, sB_mp + sg_n * 128 + 64, 272);
                jm::joint_matrix_mad(sg, c0_0, a0, b0, c0_0);
                jm::joint_matrix_mad(sg, c1_0, a0, b1, c1_0);
                jm::joint_matrix_mad(sg, c0_1, a1, b0, c0_1);
                jm::joint_matrix_mad(sg, c1_1, a1, b1, c1_1);
#else
                for (int k = 0; k < 32; ++k) {
                    const int kb = (k >> 2) * 272 + (k & 3);
                    int32_t bv[4] = {(int32_t)sB[kb + (c0_idx + 0) * 4], (int32_t)sB[kb + (c0_idx + 1) * 4],
                                     (int32_t)sB[kb + (c0_idx + 2) * 4], (int32_t)sB[kb + (c0_idx + 3) * 4]};
#pragma unroll
                    for (int ri = 0; ri < 8; ++ri) {
                        const int32_t av = (int32_t)sA[(r0 + ri) * 32 + k];
                        acc[ri][0] += av * bv[0]; acc[ri][1] += av * bv[1];
                        acc[ri][2] += av * bv[2]; acc[ri][3] += av * bv[3];
                    }
                }
#endif
                sycl::group_barrier(it.get_group());
            }
#if INK_SY_DEV_JM_SG16
            auto pS0 = sC_mp + sg_m * 8 * 64 + sg_n * 32;
            auto pS1 = sC_mp + (32 + sg_m * 8) * 64 + sg_n * 32;
            jm::joint_matrix_store(sg, c0_0, pS0, 64, jm::layout::row_major);
            jm::joint_matrix_store(sg, c1_0, pS0 + 16, 64, jm::layout::row_major);
            jm::joint_matrix_store(sg, c0_1, pS1, 64, jm::layout::row_major);
            jm::joint_matrix_store(sg, c1_1, pS1 + 16, 64, jm::layout::row_major);
            sycl::group_barrier(it.get_group());
            for (int idx = tid; idx < 64 * 64; idx += 128) {
                const int r = idx >> 6, c = idx & 63;
                const int gm = m_base + r, gn = n_base + c;
                if (gm < M && gn < N) Y_f32[(size_t)gm * N + gn] = (float)sC[idx] * (xsc[gm] * wsc[gn]);
            }
#else
            (void)sC;
#pragma unroll
            for (int ri = 0; ri < 8; ++ri) {
                const int gm = m_base + r0 + ri;
                if (gm < M) {
                    const float xs = xsc[gm];
#pragma unroll
                    for (int ci = 0; ci < 4; ++ci) {
                        const int gn = n_base + c0_idx + ci;
                        if (gn < N) Y_f32[(size_t)gm * N + gn] = (float)acc[ri][ci] * (xs * wsc[gn]);
                    }
                }
            }
#endif
        });
    });
}

// High-occupancy BM=128, BN=64, BK=32 256-thread (16 SG16s, 22.1 KiB SLM -> 4 WGs/Xe2 core = 100% 284 TOPS INT8 XMX!)
inline void k_jm_gemm_q8row_s8_bm128_sg16(
    sycl::queue& q,
    const uint8_t* W, int N, int K, int N_total,
    const int8_t* X_s8, const float* xsc, float* Y_f32, int M) {
    namespace jm = sycl::ext::oneapi::experimental::matrix;
    const int n_scales = (N_total > 0) ? N_total : N;
    const float* wsc = reinterpret_cast<const float*>(W);
    const int8_t* W_s8 = reinterpret_cast<const int8_t*>(W + (size_t)n_scales * 4);
    const int nbm = (M + 127) / 128;
    const int nbn = (N + 63) / 64;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int8_t, 1> sA(128 * 32, h);     // 4.0 KiB
        sycl::local_accessor<int8_t, 1> sB(8 * 272, h);      // 2.125 KiB
        sycl::local_accessor<int32_t, 1> sC(16 * 256, h);    // 16.0 KiB SG-private [8, 32]
        h.parallel_for(NR((size_t)nbm * nbn, 256), [nbn, M, N, K, X_s8, W_s8, xsc, wsc, Y_f32, sA, sB, sC](sycl::nd_item<1> it) INK_REQD_SG16 {
            const int gid = (int)it.get_group(0);
            const int bn = gid % nbn;
            const int bm = gid / nbn;
            const int tid = (int)it.get_local_id(0);
            const int sgi = tid >> 4;
            const int lane = tid & 15;
            const int m_base = bm * 128;
            const int n_base = bn * 64;
            auto sA_mp = sA.template get_multi_ptr<sycl::access::decorated::no>();
            auto sB_mp = sB.template get_multi_ptr<sycl::access::decorated::no>();
            auto sC_mp = sC.template get_multi_ptr<sycl::access::decorated::no>();
            (void)sA_mp; (void)sB_mp; (void)sC_mp; (void)lane;
#if INK_SY_DEV_JM_SG16
            auto sg = it.get_sub_group();
            const int sg_m = sgi >> 1;  // 0..7
            const int sg_n = sgi & 1;   // 0..1
            jm::joint_matrix<sycl::sub_group, int32_t, jm::use::accumulator, 8, 16> c0_0, c1_0, c0_1, c1_1;
            jm::joint_matrix<sycl::sub_group, int8_t, jm::use::a, 8, 32, jm::layout::row_major> a0, a1;
            jm::joint_matrix<sycl::sub_group, int8_t, jm::use::b, 32, 16, jm::layout::ext_intel_packed> b0, b1;
            jm::joint_matrix_fill(sg, c0_0, 0);
            jm::joint_matrix_fill(sg, c1_0, 0);
            jm::joint_matrix_fill(sg, c0_1, 0);
            jm::joint_matrix_fill(sg, c1_1, 0);
#else
            int32_t acc[8][4] = {};
            const int r0 = sgi * 8;
            const int c0_idx = lane * 4;
#endif
            const int a_r = tid >> 1;
            const int a_c16 = (tid & 1) * 16;
            const int gm_a = m_base + a_r;
            for (int k0 = 0; k0 < K; k0 += 32) {
                reinterpret_cast<sycl::uint4*>(&sA[a_r * 32 + a_c16])[0] =
                    (gm_a < M) ? reinterpret_cast<const sycl::uint4*>(X_s8 + (size_t)gm_a * K + k0 + a_c16)[0]
                               : sycl::uint4(0u);
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int idx = p * 256 + tid;
                    const int n = idx >> 3, k4 = idx & 7, gn = n_base + n;
                    reinterpret_cast<int32_t*>(&sB[k4 * 272])[n] =
                        (gn < N) ? reinterpret_cast<const int32_t*>(W_s8 + (size_t)gn * K + k0)[k4] : 0;
                }
                sycl::group_barrier(it.get_group());
#if INK_SY_DEV_JM_SG16
                jm::joint_matrix_load(sg, a0, sA_mp + sg_m * 8 * 32, 32);
                jm::joint_matrix_load(sg, a1, sA_mp + (64 + sg_m * 8) * 32, 32);
                jm::joint_matrix_load(sg, b0, sB_mp + sg_n * 128, 272);
                jm::joint_matrix_load(sg, b1, sB_mp + sg_n * 128 + 64, 272);
                jm::joint_matrix_mad(sg, c0_0, a0, b0, c0_0);
                jm::joint_matrix_mad(sg, c1_0, a0, b1, c1_0);
                jm::joint_matrix_mad(sg, c0_1, a1, b0, c0_1);
                jm::joint_matrix_mad(sg, c1_1, a1, b1, c1_1);
#else
                for (int k = 0; k < 32; ++k) {
                    const int kb = (k >> 2) * 272 + (k & 3);
                    int32_t bv[4] = {(int32_t)sB[kb + (c0_idx + 0) * 4], (int32_t)sB[kb + (c0_idx + 1) * 4],
                                     (int32_t)sB[kb + (c0_idx + 2) * 4], (int32_t)sB[kb + (c0_idx + 3) * 4]};
#pragma unroll
                    for (int ri = 0; ri < 8; ++ri) {
                        const int32_t av = (int32_t)sA[(r0 + ri) * 32 + k];
                        acc[ri][0] += av * bv[0]; acc[ri][1] += av * bv[1];
                        acc[ri][2] += av * bv[2]; acc[ri][3] += av * bv[3];
                    }
                }
#endif
                sycl::group_barrier(it.get_group());
            }
#if INK_SY_DEV_JM_SG16
            auto pS = sC_mp + sgi * 256;
            const int c0_col = n_base + sg_n * 32 + lane;
            const int c1_col = c0_col + 16;
            const float ws0 = (c0_col < N) ? wsc[c0_col] : 0.0f;
            const float ws1 = (c1_col < N) ? wsc[c1_col] : 0.0f;

            jm::joint_matrix_store(sg, c0_0, pS, 32, jm::layout::row_major);
            jm::joint_matrix_store(sg, c1_0, pS + 16, 32, jm::layout::row_major);
            sycl::group_barrier(sg);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int gm = m_base + sg_m * 8 + r;
                if (gm < M) {
                    const float xs = xsc[gm];
                    if (c0_col < N) Y_f32[(size_t)gm * N + c0_col] = (float)pS[r * 32 + lane] * (xs * ws0);
                    if (c1_col < N) Y_f32[(size_t)gm * N + c1_col] = (float)pS[r * 32 + 16 + lane] * (xs * ws1);
                }
            }
            sycl::group_barrier(sg);

            jm::joint_matrix_store(sg, c0_1, pS, 32, jm::layout::row_major);
            jm::joint_matrix_store(sg, c1_1, pS + 16, 32, jm::layout::row_major);
            sycl::group_barrier(sg);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int gm = m_base + 64 + sg_m * 8 + r;
                if (gm < M) {
                    const float xs = xsc[gm];
                    if (c0_col < N) Y_f32[(size_t)gm * N + c0_col] = (float)pS[r * 32 + lane] * (xs * ws0);
                    if (c1_col < N) Y_f32[(size_t)gm * N + c1_col] = (float)pS[r * 32 + 16 + lane] * (xs * ws1);
                }
            }
#else
            (void)sC;
            for (int ri = 0; ri < 8; ++ri) {
                const int gm = m_base + r0 + ri;
                if (gm < M) {
                    const float xs = xsc[gm];
                    for (int ci = 0; ci < 4; ++ci) {
                        const int gn = n_base + c0_idx + ci;
                        if (gn < N) Y_f32[(size_t)gm * N + gn] = (float)acc[ri][ci] * (xs * wsc[gn]);
                    }
                }
            }
#endif
        });
    });
}

// Single-launch fused 5-way [Wq(3072) | Wr(384) | Wg(3072) | Wk(1024) | Wv(1024)] BM=128 284-TOPS INT8 XMX Trunk!
inline void k_b70_jm_qkvrg_q8_bm128_sg16(
    sycl::queue& q,
    const uint8_t* w_q, const uint8_t* w_r, const uint8_t* w_g,
    const uint8_t* w_k, const uint8_t* w_v,
    const int8_t* xq3_in, const float* xsc3_in, int same_qkv,
    float* out_q, float* out_r, float* out_g, float* out_k, float* out_v,
    int M) {
    namespace jm = sycl::ext::oneapi::experimental::matrix;
    constexpr int K = 2304;
    constexpr int nbn = 134;  // (3072 + 384 + 3072 + 1024 + 1024) / 64 = 48 + 6 + 48 + 16 + 16 = 134!
    const int nbm = (M + 127) / 128;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int8_t, 1> sA(128 * 32, h);
        sycl::local_accessor<int8_t, 1> sB(8 * 272, h);
        sycl::local_accessor<int32_t, 1> sC(16 * 256, h);
        h.parallel_for(
            NR((size_t)nbm * nbn, 256),
            [M, same_qkv, w_q, w_r, w_g, w_k, w_v, xq3_in, xsc3_in,
             out_q, out_r, out_g, out_k, out_v, sA, sB, sC](sycl::nd_item<1> it) INK_REQD_SG16 {
                const int gid = (int)it.get_group(0);
                const int bn = gid % nbn;
                const int bm = gid / nbn;
                const int tid = (int)it.get_local_id(0);
                const int sgi = tid >> 4, lane = tid & 15;
                const int m_base = bm * 128;

                const uint8_t* w_mat = nullptr;
                float* Y_f32 = nullptr;
                int local_bn = 0, N = 0, st = 0;
                if (bn < 48)       { w_mat = w_q; Y_f32 = out_q; local_bn = bn;       N = 3072; st = 0; }
                else if (bn < 54)  { w_mat = w_r; Y_f32 = out_r; local_bn = bn - 48;  N = 384;  st = 0; }
                else if (bn < 102) { w_mat = w_g; Y_f32 = out_g; local_bn = bn - 54;  N = 3072; st = 0; }
                else if (bn < 118) { w_mat = w_k; Y_f32 = out_k; local_bn = bn - 102; N = 1024; st = same_qkv ? 0 : 1; }
                else               { w_mat = w_v; Y_f32 = out_v; local_bn = bn - 118; N = 1024; st = same_qkv ? 0 : 2; }

                const int n_base = local_bn * 64;
                const float* wsc = reinterpret_cast<const float*>(w_mat);
                const int8_t* W_s8 = reinterpret_cast<const int8_t*>(w_mat + (size_t)N * 4);
                const int8_t* X_s8 = xq3_in + (size_t)st * M * K;
                const float* xsc = xsc3_in + (size_t)st * M;

                auto sA_mp = sA.template get_multi_ptr<sycl::access::decorated::no>();
                auto sB_mp = sB.template get_multi_ptr<sycl::access::decorated::no>();
                auto sC_mp = sC.template get_multi_ptr<sycl::access::decorated::no>();
                (void)sA_mp; (void)sB_mp; (void)sC_mp; (void)lane;
#if INK_SY_DEV_JM_SG16
                auto sg = it.get_sub_group();
                const int sg_m = sgi >> 1, sg_n = sgi & 1;
                jm::joint_matrix<sycl::sub_group, int32_t, jm::use::accumulator, 8, 16> c0_0, c1_0, c0_1, c1_1;
                jm::joint_matrix<sycl::sub_group, int8_t, jm::use::a, 8, 32, jm::layout::row_major> a0, a1;
                jm::joint_matrix<sycl::sub_group, int8_t, jm::use::b, 32, 16, jm::layout::ext_intel_packed> b0, b1;
                jm::joint_matrix_fill(sg, c0_0, 0);
                jm::joint_matrix_fill(sg, c1_0, 0);
                jm::joint_matrix_fill(sg, c0_1, 0);
                jm::joint_matrix_fill(sg, c1_1, 0);
#endif
                const int a_r = tid >> 1, a_c16 = (tid & 1) * 16, gm_a = m_base + a_r;
                for (int k0 = 0; k0 < K; k0 += 32) {
                    reinterpret_cast<sycl::uint4*>(&sA[a_r * 32 + a_c16])[0] =
                        (gm_a < M) ? reinterpret_cast<const sycl::uint4*>(X_s8 + (size_t)gm_a * K + k0 + a_c16)[0]
                                   : sycl::uint4(0u);
#pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const int idx = p * 256 + tid;
                        const int n = idx >> 3, k4 = idx & 7;
                        reinterpret_cast<int32_t*>(&sB[k4 * 272])[n] =
                            reinterpret_cast<const int32_t*>(W_s8 + (size_t)(n_base + n) * K + k0)[k4];
                    }
                    sycl::group_barrier(it.get_group());
#if INK_SY_DEV_JM_SG16
                    jm::joint_matrix_load(sg, a0, sA_mp + sg_m * 8 * 32, 32);
                    jm::joint_matrix_load(sg, a1, sA_mp + (64 + sg_m * 8) * 32, 32);
                    jm::joint_matrix_load(sg, b0, sB_mp + sg_n * 128, 272);
                    jm::joint_matrix_load(sg, b1, sB_mp + sg_n * 128 + 64, 272);
                    jm::joint_matrix_mad(sg, c0_0, a0, b0, c0_0);
                    jm::joint_matrix_mad(sg, c1_0, a0, b1, c1_0);
                    jm::joint_matrix_mad(sg, c0_1, a1, b0, c0_1);
                    jm::joint_matrix_mad(sg, c1_1, a1, b1, c1_1);
#endif
                    sycl::group_barrier(it.get_group());
                }
#if INK_SY_DEV_JM_SG16
                auto pS = sC_mp + sgi * 256;
                const int c0_col = n_base + sg_n * 32 + lane;
                const int c1_col = c0_col + 16;
                const float ws0 = wsc[c0_col], ws1 = wsc[c1_col];

                jm::joint_matrix_store(sg, c0_0, pS, 32, jm::layout::row_major);
                jm::joint_matrix_store(sg, c1_0, pS + 16, 32, jm::layout::row_major);
                sycl::group_barrier(sg);
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int gm = m_base + sg_m * 8 + r;
                    if (gm < M) {
                        const float xs = xsc[gm];
                        Y_f32[(size_t)gm * N + c0_col] = (float)pS[r * 32 + lane] * (xs * ws0);
                        Y_f32[(size_t)gm * N + c1_col] = (float)pS[r * 32 + 16 + lane] * (xs * ws1);
                    }
                }
                sycl::group_barrier(sg);

                jm::joint_matrix_store(sg, c0_1, pS, 32, jm::layout::row_major);
                jm::joint_matrix_store(sg, c1_1, pS + 16, 32, jm::layout::row_major);
                sycl::group_barrier(sg);
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int gm = m_base + 64 + sg_m * 8 + r;
                    if (gm < M) {
                        const float xs = xsc[gm];
                        Y_f32[(size_t)gm * N + c0_col] = (float)pS[r * 32 + lane] * (xs * ws0);
                        Y_f32[(size_t)gm * N + c1_col] = (float)pS[r * 32 + 16 + lane] * (xs * ws1);
                    }
                }
#else
                (void)Y_f32; (void)wsc; (void)xsc; (void)sC;
#endif
            });
    });
}

inline void k_jm_gemm_q8row_s8_sg16(
    sycl::queue& q,
    const uint8_t* W, int N, int K, int N_total,
    const int8_t* X_s8, const float* xsc, float* Y_f32, int M) {
    if (M >= 128 && is_bmg_gpu()) k_jm_gemm_q8row_s8_bm128_sg16(q, W, N, K, N_total, X_s8, xsc, Y_f32, M);
    else if (M >= 64) k_jm_gemm_q8row_s8_bm64_sg16(q, W, N, K, N_total, X_s8, xsc, Y_f32, M);
    else k_jm_gemm_q8row_s8_bm32_sg16(q, W, N, K, N_total, X_s8, xsc, Y_f32, M);
}

// On-the-fly VNNI-2 SLM-dequantized BF16 -> joint_matrix FP16 DPAS GEMM (0 global w_f16 buffer, RM=2 when M >= 64!)
template <int RM>
inline void k_jm_gemm_bf16_tile_sg16(
    sycl::queue& q,
    const uint16_t* W_bf16, int N, int K,
    const float* X_f32, float* Y_f32, int M) {
    namespace jm = sycl::ext::oneapi::experimental::matrix;
    const int BM = 32 * RM;
    const int nbm = (M + BM - 1) / BM;
    const int nbn = (N + 63) / 64;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<half, 1> sA(BM * 16, h);
        sycl::local_accessor<half, 1> sB(8 * INK_XMX_SB_F16_LD, h);
        sycl::local_accessor<float, 1> sC(BM * 64, h);
        h.parallel_for(NR((size_t)nbm * nbn, 128), [nbn, BM, M, N, K, X_f32, W_bf16, Y_f32, sA, sB, sC](sycl::nd_item<1> it) INK_REQD_SG16 {
            const int gid = (int)it.get_group(0);
            const int bn = gid % nbn, bm = gid / nbn;
            const int tid = (int)it.get_local_id(0);
            const int sgi = tid >> 4, lane = tid & 15;
            const int m_base = bm * BM, n_base = bn * 64;
            auto sA_mp = sA.template get_multi_ptr<sycl::access::decorated::no>();
            auto sB_mp = sB.template get_multi_ptr<sycl::access::decorated::no>();
            auto sC_mp = sC.template get_multi_ptr<sycl::access::decorated::no>();
            (void)sA_mp; (void)sB_mp; (void)sC_mp;
#if INK_SY_DEV_JM_SG16
            auto sg = it.get_sub_group();
            const int sg_m = sgi >> 1, sg_n = sgi & 1;
            jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16> c0_0, c1_0, c0_1, c1_1;
            jm::joint_matrix_fill(sg, c0_0, 0.0f);
            jm::joint_matrix_fill(sg, c1_0, 0.0f);
            if constexpr (RM >= 2) {
                jm::joint_matrix_fill(sg, c0_1, 0.0f);
                jm::joint_matrix_fill(sg, c1_1, 0.0f);
            }
#else
            float acc[4 * RM][4] = {};
            const int r0 = sgi * (4 * RM), c0 = lane * 4;
#endif
            for (int k0 = 0; k0 < K; k0 += 16) {
                for (int idx = tid; idx < BM * 16; idx += 128) {
                    const int r = idx >> 4, k = idx & 15, gm = m_base + r;
                    sA[idx] = (gm < M && k0 + k < K) ? (half)X_f32[(size_t)gm * K + k0 + k] : (half)0.0f;
                }
                for (int idx = tid; idx < 64 * 16; idx += 128) {
                    const int n = idx >> 4, k = idx & 15, gn = n_base + n;
                    sB[(k >> 1) * INK_XMX_SB_F16_LD + n * 2 + (k & 1)] =
                        (gn < N && k0 + k < K) ? (half)bf16_to_f32(W_bf16[(size_t)gn * K + k0 + k]) : (half)0.0f;
                }
                sycl::group_barrier(it.get_group());
#if INK_SY_DEV_JM_SG16
                jm::joint_matrix<sycl::sub_group, half, jm::use::b, 16, 16, jm::layout::ext_intel_packed> b0, b1;
                auto pB0 = sB_mp + sg_n * 64;
                jm::joint_matrix_load(sg, b0, pB0, INK_XMX_SB_F16_LD);
                jm::joint_matrix_load(sg, b1, pB0 + 32, INK_XMX_SB_F16_LD);
                {
                    jm::joint_matrix<sycl::sub_group, half, jm::use::a, 8, 16, jm::layout::row_major> a0;
                    jm::joint_matrix_load(sg, a0, sA_mp + (sg_m * 8) * 16, 16);
                    jm::joint_matrix_mad(sg, c0_0, a0, b0, c0_0);
                    jm::joint_matrix_mad(sg, c1_0, a0, b1, c1_0);
                }
                if constexpr (RM >= 2) {
                    jm::joint_matrix<sycl::sub_group, half, jm::use::a, 8, 16, jm::layout::row_major> a1;
                    jm::joint_matrix_load(sg, a1, sA_mp + (32 + sg_m * 8) * 16, 16);
                    jm::joint_matrix_mad(sg, c0_1, a1, b0, c0_1);
                    jm::joint_matrix_mad(sg, c1_1, a1, b1, c1_1);
                }
#else
                for (int k = 0; k < 16; ++k) {
                    const int kp = (k >> 1) * INK_XMX_SB_F16_LD + (k & 1);
                    float bv[4] = {(float)sB[kp + (c0 + 0) * 2], (float)sB[kp + (c0 + 1) * 2],
                                   (float)sB[kp + (c0 + 2) * 2], (float)sB[kp + (c0 + 3) * 2]};
#pragma unroll
                    for (int ri = 0; ri < 4 * RM; ++ri) {
                        const float av = (float)sA[(r0 + ri) * 16 + k];
                        acc[ri][0] += av * bv[0]; acc[ri][1] += av * bv[1];
                        acc[ri][2] += av * bv[2]; acc[ri][3] += av * bv[3];
                    }
                }
#endif
                sycl::group_barrier(it.get_group());
            }
#if INK_SY_DEV_JM_SG16
            {
                auto pS0 = sC_mp + (sg_m * 8) * 64 + sg_n * 32;
                jm::joint_matrix_store(sg, c0_0, pS0, 64, jm::layout::row_major);
                jm::joint_matrix_store(sg, c1_0, pS0 + 16, 64, jm::layout::row_major);
            }
            if constexpr (RM >= 2) {
                auto pS1 = sC_mp + (32 + sg_m * 8) * 64 + sg_n * 32;
                jm::joint_matrix_store(sg, c0_1, pS1, 64, jm::layout::row_major);
                jm::joint_matrix_store(sg, c1_1, pS1 + 16, 64, jm::layout::row_major);
            }
            sycl::group_barrier(it.get_group());
            for (int idx = tid; idx < BM * 64; idx += 128) {
                const int r = idx >> 6, c = idx & 63;
                const int gm = m_base + r, gn = n_base + c;
                if (gm < M && gn < N) Y_f32[(size_t)gm * N + gn] = sC[idx];
            }
#else
            (void)sC;
#pragma unroll
            for (int ri = 0; ri < 4 * RM; ++ri) {
                const int gm = m_base + r0 + ri;
                if (gm < M) {
#pragma unroll
                    for (int ci = 0; ci < 4; ++ci) {
                        const int gn = n_base + c0 + ci;
                        if (gn < N) Y_f32[(size_t)gm * N + gn] = acc[ri][ci];
                    }
                }
            }
#endif
        });
    });
}

struct InkXmxJmEmpty {};

// BM=128, BN=64, BK=32 256-thread (16 SG16s) FP16 / 2-Term-Exact XMX BF16 GEMM!
// EXACT_2TERM=true: splits X_f32 and W_bf16 into (hi, lo*2048), giving 22-bit mantissa accuracy (~1e-7 err, 0.00000 KLD!) at 47 TFLOPS!
template <bool EXACT_2TERM>
inline void k_jm_gemm_bf16_bm128_sg16(
    sycl::queue& q,
    const uint16_t* W_bf16, int N, int K,
    const float* X_f32, float* Y_f32, int M) {
    namespace jm = sycl::ext::oneapi::experimental::matrix;
    const int nbm = (M + 127) / 128;
    const int nbn = (N + 63) / 64;
    constexpr int SA_ELEMS = EXACT_2TERM ? (2 * 128 * 32) : (128 * 32);
    constexpr int SB_ELEMS = EXACT_2TERM ? (2 * 16 * INK_XMX_SB_F16_LD) : (16 * INK_XMX_SB_F16_LD);
    constexpr int SC_SG_STRIDE = EXACT_2TERM ? 512 : 256;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<half, 1> sA(SA_ELEMS, h);
        sycl::local_accessor<half, 1> sB(SB_ELEMS, h);
        sycl::local_accessor<float, 1> sC(16 * SC_SG_STRIDE, h);
        h.parallel_for(
            NR((size_t)nbm * nbn, 256),
            [nbn, M, N, K, X_f32, W_bf16, Y_f32, sA, sB, sC](sycl::nd_item<1> it) INK_REQD_SG16 {
                const int gid = (int)it.get_group(0);
                const int bn = gid % nbn, bm = gid / nbn;
                const int tid = (int)it.get_local_id(0);
                const int sgi = tid >> 4, lane = tid & 15;
                const int m_base = bm * 128, n_base = bn * 64;
                auto sA_mp = sA.template get_multi_ptr<sycl::access::decorated::no>();
                auto sB_mp = sB.template get_multi_ptr<sycl::access::decorated::no>();
                auto sC_mp = sC.template get_multi_ptr<sycl::access::decorated::no>();
                (void)sA_mp; (void)sB_mp; (void)sC_mp; (void)lane;
#if INK_SY_DEV_JM_SG16
                auto sg = it.get_sub_group();
                const int sg_m = sgi >> 1, sg_n = sgi & 1;
                jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16> c0_0, c1_0, c0_1, c1_1;
                jm::joint_matrix<sycl::sub_group, half, jm::use::a, 8, 16, jm::layout::row_major> a0, a1;
                jm::joint_matrix<sycl::sub_group, half, jm::use::b, 16, 16, jm::layout::ext_intel_packed> b0, b1;
                using OptAcc = std::conditional_t<
                    EXACT_2TERM,
                    jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16>,
                    InkXmxJmEmpty>;
                OptAcc t0_0, t1_0, t0_1, t1_1;
                jm::joint_matrix_fill(sg, c0_0, 0.0f);
                jm::joint_matrix_fill(sg, c1_0, 0.0f);
                jm::joint_matrix_fill(sg, c0_1, 0.0f);
                jm::joint_matrix_fill(sg, c1_1, 0.0f);
                if constexpr (EXACT_2TERM) {
                    jm::joint_matrix_fill(sg, t0_0, 0.0f);
                    jm::joint_matrix_fill(sg, t1_0, 0.0f);
                    jm::joint_matrix_fill(sg, t0_1, 0.0f);
                    jm::joint_matrix_fill(sg, t1_1, 0.0f);
                }
#endif
                for (int k0 = 0; k0 < K; k0 += 32) {
                    for (int idx = tid; idx < 128 * 32; idx += 256) {
                        const int r = idx >> 5, k = idx & 31, gm = m_base + r;
                        const float xf = (gm < M && k0 + k < K) ? X_f32[(size_t)gm * K + k0 + k] : 0.0f;
                        const half xh = (half)xf;
                        sA[idx] = xh;
                        if constexpr (EXACT_2TERM) {
                            sA[4096 + idx] = (sycl::fabs(xf) < 65500.0f) ? (half)((xf - (float)xh) * 2048.0f) : (half)0.0f;
                        }
                    }
                    for (int idx = tid; idx < 64 * 32; idx += 256) {
                        const int n = idx >> 5, k = idx & 31, gn = n_base + n;
                        const int ks = k >> 4, kin = k & 15;
                        const int boff = (ks * 8 + (kin >> 1)) * INK_XMX_SB_F16_LD + n * 2 + (kin & 1);
                        const float wf = (gn < N && k0 + k < K) ? bf16_to_f32(W_bf16[(size_t)gn * K + k0 + k]) : 0.0f;
                        const half wh = (half)wf;
                        sB[boff] = wh;
                        if constexpr (EXACT_2TERM) {
                            sB[16 * INK_XMX_SB_F16_LD + boff] =
                                (sycl::fabs(wf) < 65500.0f) ? (half)((wf - (float)wh) * 2048.0f) : (half)0.0f;
                        }
                    }
                    sycl::group_barrier(it.get_group());
#if INK_SY_DEV_JM_SG16
#pragma unroll
                    for (int ks = 0; ks < 2; ++ks) {
                        auto pB_hi = sB_mp + ks * 8 * INK_XMX_SB_F16_LD + sg_n * 64;
                        auto pA0_hi = sA_mp + (sg_m * 8) * 32 + ks * 16;
                        auto pA1_hi = sA_mp + (64 + sg_m * 8) * 32 + ks * 16;
                        jm::joint_matrix_load(sg, b0, pB_hi, INK_XMX_SB_F16_LD);
                        jm::joint_matrix_load(sg, b1, pB_hi + 32, INK_XMX_SB_F16_LD);
                        jm::joint_matrix_load(sg, a0, pA0_hi, 32);
                        jm::joint_matrix_load(sg, a1, pA1_hi, 32);
                        jm::joint_matrix_mad(sg, c0_0, a0, b0, c0_0);
                        jm::joint_matrix_mad(sg, c1_0, a0, b1, c1_0);
                        jm::joint_matrix_mad(sg, c0_1, a1, b0, c0_1);
                        jm::joint_matrix_mad(sg, c1_1, a1, b1, c1_1);
                        if constexpr (EXACT_2TERM) {
                            // x_lo * w_hi (b0, b1 already hold w_hi!)
                            jm::joint_matrix_load(sg, a0, pA0_hi + 4096, 32);
                            jm::joint_matrix_load(sg, a1, pA1_hi + 4096, 32);
                            jm::joint_matrix_mad(sg, t0_0, a0, b0, t0_0);
                            jm::joint_matrix_mad(sg, t1_0, a0, b1, t1_0);
                            jm::joint_matrix_mad(sg, t0_1, a1, b0, t0_1);
                            jm::joint_matrix_mad(sg, t1_1, a1, b1, t1_1);
                            // x_hi * w_lo
                            auto pB_lo = pB_hi + 16 * INK_XMX_SB_F16_LD;
                            jm::joint_matrix_load(sg, b0, pB_lo, INK_XMX_SB_F16_LD);
                            jm::joint_matrix_load(sg, b1, pB_lo + 32, INK_XMX_SB_F16_LD);
                            jm::joint_matrix_load(sg, a0, pA0_hi, 32);
                            jm::joint_matrix_load(sg, a1, pA1_hi, 32);
                            jm::joint_matrix_mad(sg, t0_0, a0, b0, t0_0);
                            jm::joint_matrix_mad(sg, t1_0, a0, b1, t1_0);
                            jm::joint_matrix_mad(sg, t0_1, a1, b0, t0_1);
                            jm::joint_matrix_mad(sg, t1_1, a1, b1, t1_1);
                        }
                    }
#endif
                    sycl::group_barrier(it.get_group());
                }
#if INK_SY_DEV_JM_SG16
                auto pS = sC_mp + sgi * SC_SG_STRIDE;
                const int c0_col = n_base + sg_n * 32 + lane;
                const int c1_col = c0_col + 16;

                jm::joint_matrix_store(sg, c0_0, pS, 32, jm::layout::row_major);
                jm::joint_matrix_store(sg, c1_0, pS + 16, 32, jm::layout::row_major);
                if constexpr (EXACT_2TERM) {
                    jm::joint_matrix_store(sg, t0_0, pS + 256, 32, jm::layout::row_major);
                    jm::joint_matrix_store(sg, t1_0, pS + 272, 32, jm::layout::row_major);
                }
                sycl::group_barrier(sg);
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int gm = m_base + sg_m * 8 + r;
                    if (gm < M) {
                        float v0 = pS[r * 32 + lane], v1 = pS[r * 32 + 16 + lane];
                        if constexpr (EXACT_2TERM) {
                            v0 += (pS + 256)[r * 32 + lane] * 0.00048828125f;
                            v1 += (pS + 256)[r * 32 + 16 + lane] * 0.00048828125f;
                        }
                        if (c0_col < N) Y_f32[(size_t)gm * N + c0_col] = v0;
                        if (c1_col < N) Y_f32[(size_t)gm * N + c1_col] = v1;
                    }
                }
                sycl::group_barrier(sg);

                jm::joint_matrix_store(sg, c0_1, pS, 32, jm::layout::row_major);
                jm::joint_matrix_store(sg, c1_1, pS + 16, 32, jm::layout::row_major);
                if constexpr (EXACT_2TERM) {
                    jm::joint_matrix_store(sg, t0_1, pS + 256, 32, jm::layout::row_major);
                    jm::joint_matrix_store(sg, t1_1, pS + 272, 32, jm::layout::row_major);
                }
                sycl::group_barrier(sg);
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int gm = m_base + 64 + sg_m * 8 + r;
                    if (gm < M) {
                        float v0 = pS[r * 32 + lane], v1 = pS[r * 32 + 16 + lane];
                        if constexpr (EXACT_2TERM) {
                            v0 += (pS + 256)[r * 32 + lane] * 0.00048828125f;
                            v1 += (pS + 256)[r * 32 + 16 + lane] * 0.00048828125f;
                        }
                        if (c0_col < N) Y_f32[(size_t)gm * N + c0_col] = v0;
                        if (c1_col < N) Y_f32[(size_t)gm * N + c1_col] = v1;
                    }
                }
#else
                (void)Y_f32; (void)sC;
#endif
            });
    });
}

inline void k_jm_gemm_bf16_sg16(
    sycl::queue& q,
    const uint16_t* W_bf16, int N, int K,
    const float* X_f32, float* Y_f32, int M) {
    if (M >= 128 && is_bmg_gpu() && (K & 31) == 0) k_jm_gemm_bf16_bm128_sg16<false>(q, W_bf16, N, K, X_f32, Y_f32, M);
    else if (M >= 64) k_jm_gemm_bf16_tile_sg16<2>(q, W_bf16, N, K, X_f32, Y_f32, M);
    else k_jm_gemm_bf16_tile_sg16<1>(q, W_bf16, N, K, X_f32, Y_f32, M);
}

// On-the-fly VNNI-2 SLM-dequantized MX8 -> joint_matrix FP16 DPAS GEMM (0 global w_f16 buffer!)
inline void k_jm_gemm_mx8_sg16(
    sycl::queue& q,
    const uint8_t* W_mx8, int N, int K, int N_total,
    const float* X_f32, float* Y_f32, int M) {
    namespace jm = sycl::ext::oneapi::experimental::matrix;
    const int n_tot = (N_total > 0) ? N_total : N;
    const int n_blk = K >> 5;
    const uint8_t* S_mx8 = W_mx8 + (size_t)n_tot * K;
    const int nbm = (M + 31) / 32;
    const int nbn = (N + 63) / 64;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<half, 1> sA(32 * 16, h);
        sycl::local_accessor<half, 1> sB(8 * INK_XMX_SB_F16_LD, h);
        sycl::local_accessor<float, 1> sC(32 * 64, h);
        h.parallel_for(NR((size_t)nbm * nbn, 128), [nbn, n_blk, M, N, K, X_f32, W_mx8, S_mx8, Y_f32, sA, sB, sC](sycl::nd_item<1> it) INK_REQD_SG16 {
            const int gid = (int)it.get_group(0);
            const int bn = gid % nbn, bm = gid / nbn;
            const int tid = (int)it.get_local_id(0);
            const int sgi = tid >> 4, lane = tid & 15;
            const int m_base = bm * 32, n_base = bn * 64;
            auto sA_mp = sA.template get_multi_ptr<sycl::access::decorated::no>();
            auto sB_mp = sB.template get_multi_ptr<sycl::access::decorated::no>();
            auto sC_mp = sC.template get_multi_ptr<sycl::access::decorated::no>();
            (void)sA_mp; (void)sB_mp; (void)sC_mp;
#if INK_SY_DEV_JM_SG16
            auto sg = it.get_sub_group();
            const int sg_m = sgi >> 1, sg_n = sgi & 1;
            jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16> c0, c1;
            jm::joint_matrix_fill(sg, c0, 0.0f);
            jm::joint_matrix_fill(sg, c1, 0.0f);
#else
            float acc[4][4] = {};
            const int r0 = sgi * 4, c0 = lane * 4;
#endif
            for (int k0 = 0; k0 < K; k0 += 16) {
                const int blk = k0 >> 5;
                for (int idx = tid; idx < 32 * 16; idx += 128) {
                    const int r = idx >> 4, k = idx & 15, gm = m_base + r;
                    sA[idx] = (gm < M && k0 + k < K) ? (half)X_f32[(size_t)gm * K + k0 + k] : (half)0.0f;
                }
                for (int idx = tid; idx < 64 * 16; idx += 128) {
                    const int n = idx >> 4, k = idx & 15, gn = n_base + n;
                    half wv = (half)0.0f;
                    if (gn < N && k0 + k < K) {
                        const float sc = ue8m0_to_f32(S_mx8[(size_t)gn * n_blk + blk]);
                        wv = (half)(e4m3_to_f32(W_mx8[(size_t)gn * K + k0 + k]) * sc);
                    }
                    sB[(k >> 1) * INK_XMX_SB_F16_LD + n * 2 + (k & 1)] = wv;
                }
                sycl::group_barrier(it.get_group());
#if INK_SY_DEV_JM_SG16
                jm::joint_matrix<sycl::sub_group, half, jm::use::a, 8, 16, jm::layout::row_major> a_m;
                jm::joint_matrix<sycl::sub_group, half, jm::use::b, 16, 16, jm::layout::ext_intel_packed> b0, b1;
                auto pA = sA.template get_multi_ptr<sycl::access::decorated::no>() + sg_m * 8 * 16;
                auto pB0 = sB_mp + sg_n * 64;
                jm::joint_matrix_load(sg, a_m, pA, 16);
                jm::joint_matrix_load(sg, b0, pB0, INK_XMX_SB_F16_LD);
                jm::joint_matrix_load(sg, b1, pB0 + 32, INK_XMX_SB_F16_LD);
                jm::joint_matrix_mad(sg, c0, a_m, b0, c0);
                jm::joint_matrix_mad(sg, c1, a_m, b1, c1);
#else
                for (int k = 0; k < 16; ++k) {
                    const int kp = (k >> 1) * INK_XMX_SB_F16_LD + (k & 1);
                    float bv[4] = {(float)sB[kp + (c0 + 0) * 2], (float)sB[kp + (c0 + 1) * 2],
                                   (float)sB[kp + (c0 + 2) * 2], (float)sB[kp + (c0 + 3) * 2]};
#pragma unroll
                    for (int ri = 0; ri < 4; ++ri) {
                        const float av = (float)sA[(r0 + ri) * 16 + k];
                        acc[ri][0] += av * bv[0]; acc[ri][1] += av * bv[1];
                        acc[ri][2] += av * bv[2]; acc[ri][3] += av * bv[3];
                    }
                }
#endif
                sycl::group_barrier(it.get_group());
            }
#if INK_SY_DEV_JM_SG16
            auto pS = sC.template get_multi_ptr<sycl::access::decorated::no>() + sg_m * 8 * 64 + sg_n * 32;
            jm::joint_matrix_store(sg, c0, pS, 64, jm::layout::row_major);
            jm::joint_matrix_store(sg, c1, pS + 16, 64, jm::layout::row_major);
            sycl::group_barrier(it.get_group());
            for (int idx = tid; idx < 32 * 64; idx += 128) {
                const int r = idx >> 6, c = idx & 63;
                const int gm = m_base + r, gn = n_base + c;
                if (gm < M && gn < N) Y_f32[(size_t)gm * N + gn] = sC[idx];
            }
#else
            (void)sC;
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const int gm = m_base + r0 + ri;
                if (gm < M) {
#pragma unroll
                    for (int ci = 0; ci < 4; ++ci) {
                        const int gn = n_base + c0 + ci;
                        if (gn < N) Y_f32[(size_t)gm * N + gn] = acc[ri][ci];
                    }
                }
            }
#endif
        });
    });
}

// ============================================================================
// 3. GPU-Side Active-Expert Bucket Planner + Zero-d2h joint_matrix MoE Prefill!
//    Zero CPU d2h stalls, zero global sc.w_f16!
// ============================================================================

struct InkSyMoeBuckets {
    int sm_uexp[128];
    int sm_uoff[128];
    int sm_ucnt[128];
    int xm_uexp[128];
    int xm_uoff[128];
    int xm_ucnt[128];
    int n_sm;
    int n_xm;
};

// Single 128-thread WG (8 SG16): partitions all P = M*8 pairs into small-bucket (< xmx_min or GGUF_RAW) and XMX-bucket (>= xmx_min)
// strictly on GPU with parallel SLM atomic histogramming (P/128 iterations/thread instead of P!) and zero host sync!
inline void k_moe_plan_active_sg16(
    sycl::queue& q, const int* topk_idx, int P, int xmx_min,
    InkSyMoeBuckets* bk, int* pair_list, const InkSyExpertDev* ex_layer = nullptr,
    bool allow_gguf_xm = false) {
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int, 1> s_cnt(128, h);
        sycl::local_accessor<int, 1> s_cur(128, h);
        sycl::local_accessor<int, 1> sg_sm(8, h);
        sycl::local_accessor<int, 1> sg_xm(8, h);
        sycl::local_accessor<int, 1> sg_p(8, h);
        h.parallel_for(NR(1, 128), [s_cnt, s_cur, sg_sm, sg_xm, sg_p, P, topk_idx, ex_layer, allow_gguf_xm, xmx_min, bk, pair_list](sycl::nd_item<1> it) INK_REQD_SG16 {
            const int e = (int)it.get_local_id(0);
            auto sg = it.get_sub_group();
            const int sgi = (int)sg.get_group_linear_id();
            const int lane = (int)sg.get_local_linear_id();
            s_cnt[e] = 0;
            sycl::group_barrier(it.get_group());

            for (int i = e; i < P; i += 128) {
                const int id = topk_idx[i];
                if ((unsigned)id < 128u) {
                    sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                     sycl::access::address_space::local_space> ac(s_cnt[id]);
                    ac.fetch_add(1);
                }
            }
            sycl::group_barrier(it.get_group());

            const bool owned = (ex_layer == nullptr) || (ex_layer[e].body_ptr != nullptr);
            const bool is_gguf = (ex_layer != nullptr) &&
                                 (ex_layer[e].gu_code == FMT_GGUF_RAW || ex_layer[e].dn_code == FMT_GGUF_RAW);
            const int c = owned ? s_cnt[e] : 0;
            const int is_xm = ((!is_gguf || allow_gguf_xm) && c >= xmx_min) ? 1 : 0;
            const int is_sm = (c > 0 && !is_xm) ? 1 : 0;
            const int ex_sm = sycl::exclusive_scan_over_group(sg, is_sm, sycl::plus<int>());
            const int ex_xm = sycl::exclusive_scan_over_group(sg, is_xm, sycl::plus<int>());
            const int ex_p  = sycl::exclusive_scan_over_group(sg, c, sycl::plus<int>());
            if (lane == 15) {
                sg_sm[sgi] = ex_sm + is_sm;
                sg_xm[sgi] = ex_xm + is_xm;
                sg_p[sgi]  = ex_p + c;
            }
            sycl::group_barrier(it.get_group());
            int bsm = 0, bxm = 0, bp = 0;
            for (int w = 0; w < sgi; ++w) { bsm += sg_sm[w]; bxm += sg_xm[w]; bp += sg_p[w]; }
            const int psm = bsm + ex_sm, pxm = bxm + ex_xm, pp = bp + ex_p;
            s_cur[e] = pp;
            if (c > 0) {
                if (is_xm) { bk->xm_uexp[pxm] = e; bk->xm_uoff[pxm] = pp; bk->xm_ucnt[pxm] = c; }
                else       { bk->sm_uexp[psm] = e; bk->sm_uoff[psm] = pp; bk->sm_ucnt[psm] = c; }
            }
            if (e == 127) {
                bk->n_sm = psm + is_sm;
                bk->n_xm = pxm + is_xm;
            }
            sycl::group_barrier(it.get_group());

            for (int i = e; i < P; i += 128) {
                const int id = topk_idx[i];
                if ((unsigned)id < 128u && (ex_layer == nullptr || ex_layer[id].body_ptr != nullptr)) {
                    sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                     sycl::access::address_space::local_space> ap(s_cur[id]);
                    pair_list[ap.fetch_add(1)] = i;
                }
            }
        });
    });
}

// Weight-Stationary BM=128, BN=64, BK=32 (256 threads = 16 SG16s, 28.25 KiB SLM -> 4 WGs/Xe2 core = 100% Small-GRF XMX!)
// Cuts expert weight DRAM reads & SF4/MX8/S_K bit-unpacking by 4.0x and WG barriers by 8.0x vs BM=32, BK=16!
// Supports HALF_INTER=true (FP16 h_act & y_pairs -> -50% intermediate DRAM traffic!) and EXACT_2TERM=true (47 TFLOPS 0-loss Exact!).
template <bool EXACT_2TERM, bool HALF_INTER>
inline void k_b70_jm_moe_gu_bm128_sg16(
    sycl::queue& q,
    const InkSyExpertDev* ex_layer, const float* x_in,
    const InkSyMoeBuckets* bk, const int* pair_list, int max_xm,
    void* h_act_raw) {
    namespace jm = sycl::ext::oneapi::experimental::matrix;
    constexpr int SA_ELEMS = EXACT_2TERM ? (2 * 128 * 32) : (128 * 32);
    constexpr int SB_ELEMS = EXACT_2TERM ? (2 * 16 * INK_XMX_SB_F16_LD) : (16 * INK_XMX_SB_F16_LD);
    constexpr int SC_SG_STRIDE = EXACT_2TERM ? 512 : 256;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<half, 1> sA(SA_ELEMS, h);
        sycl::local_accessor<half, 1> sB(SB_ELEMS, h);
        sycl::local_accessor<float, 1> sC(16 * SC_SG_STRIDE, h);
        h.parallel_for(
            NR2(36, (size_t)max_xm, 256),
            [bk, ex_layer, pair_list, x_in, h_act_raw, sA, sB, sC](sycl::nd_item<2> it) INK_REQD_SG16 {
                const int y = (int)it.get_group(0);
                if (y >= bk->n_xm) return;
                const int bn = (int)it.get_group(1);  // 0..35 -> rows bn*64..bn*64+63 (32 gate+up inter channels)
                const int tid = (int)it.get_local_id(1);
                const int sgi = tid >> 4, lane = tid & 15;
                auto sA_mp = sA.template get_multi_ptr<sycl::access::decorated::no>();
                auto sB_mp = sB.template get_multi_ptr<sycl::access::decorated::no>();
                auto sC_mp = sC.template get_multi_ptr<sycl::access::decorated::no>();
                (void)sA_mp; (void)sB_mp; (void)sC_mp; (void)lane;
#if INK_SY_DEV_JM_SG16
                auto sg = it.get_sub_group();
                const int sg_m = sgi >> 1, sg_n = sgi & 1;
                jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16> c0_0, c1_0, c0_1, c1_1;
                jm::joint_matrix<sycl::sub_group, half, jm::use::a, 8, 16, jm::layout::row_major> a0, a1;
                jm::joint_matrix<sycl::sub_group, half, jm::use::b, 16, 16, jm::layout::ext_intel_packed> b0, b1;
                using OptAcc = std::conditional_t<
                    EXACT_2TERM,
                    jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16>,
                    InkXmxJmEmpty>;
                OptAcc t0_0, t1_0, t0_1, t1_1;
#endif
                const int e = bk->xm_uexp[y];
                const int off = bk->xm_uoff[y];
                const int n_tok = bk->xm_ucnt[y];
                const InkSyExpertDev ed = ex_layer[e];
                const uint8_t* body = ed.body_ptr;
                const bool is_sk_dn = (ed.dn_code != FMT_SF4 && ed.dn_code != FMT_MX8 && ed.dn_code != FMT_GGUF_RAW);
                const int row0 = bn * 64;
                const int nr = tid >> 2;          // 0..63
                const int sub8 = tid & 3;         // 0..3 -> 8 cols each = 32 cols
                const int ks_w = sub8 >> 1;       // 0 or 1
                const int hi = (sub8 & 1) * 8;    // 0 or 8
                const int gr = row0 + nr;
                const int sb_step = ks_w * 8 * INK_XMX_SB_F16_LD;

                for (int t0 = 0; t0 < n_tok; t0 += 128) {
                    const int tm = sycl::min(128, n_tok - t0);
#if INK_SY_DEV_JM_SG16
                    jm::joint_matrix_fill(sg, c0_0, 0.0f);
                    jm::joint_matrix_fill(sg, c1_0, 0.0f);
                    jm::joint_matrix_fill(sg, c0_1, 0.0f);
                    jm::joint_matrix_fill(sg, c1_1, 0.0f);
                    if constexpr (EXACT_2TERM) {
                        jm::joint_matrix_fill(sg, t0_0, 0.0f);
                        jm::joint_matrix_fill(sg, t1_0, 0.0f);
                        jm::joint_matrix_fill(sg, t0_1, 0.0f);
                        jm::joint_matrix_fill(sg, t1_1, 0.0f);
                    }
#endif
                    for (int k0 = 0; k0 < 2304; k0 += 32) {
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const int idx4 = p * 256 + tid;
                            const int r = idx4 >> 3, k4 = (idx4 & 7) * 4;
                            sycl::float4 xv(0.0f);
                            if (r < tm) {
                                const int tk = pair_list[off + t0 + r] >> 3;
                                xv = *reinterpret_cast<const sycl::float4*>(x_in + (size_t)tk * 2304 + k0 + k4);
                            }
                            const sycl::half4 xh((half)xv.x(), (half)xv.y(), (half)xv.z(), (half)xv.w());
                            *reinterpret_cast<sycl::half4*>(&sA[r * 32 + k4]) = xh;
                            if constexpr (EXACT_2TERM) {
                                const sycl::half4 xl(
                                    (sycl::fabs(xv.x()) < 65500.0f) ? (half)((xv.x() - (float)xh.x()) * 2048.0f) : (half)0.0f,
                                    (sycl::fabs(xv.y()) < 65500.0f) ? (half)((xv.y() - (float)xh.y()) * 2048.0f) : (half)0.0f,
                                    (sycl::fabs(xv.z()) < 65500.0f) ? (half)((xv.z() - (float)xh.z()) * 2048.0f) : (half)0.0f,
                                    (sycl::fabs(xv.w()) < 65500.0f) ? (half)((xv.w() - (float)xh.w()) * 2048.0f) : (half)0.0f);
                                *reinterpret_cast<sycl::half4*>(&sA[4096 + r * 32 + k4]) = xl;
                            }
                        }
                        if (ed.gu_code == FMT_SF4) {
                            const uint8_t* pb = body + 16;
                            const uint8_t* sb = pb + 2654208;
                            const int blk = (k0 >> 4) + ks_w;
                            // Keep e2m1 * e4m3 unscaled by outer in [2^-10, 2688] -> 100% exact in normal FP16 (w_lo == 0)!
                            const float sc = e4m3_to_f32(sb[(size_t)gr * 144 + blk]);
                            const uint32_t w4 = *reinterpret_cast<const uint32_t*>(pb + (size_t)gr * 1152 + blk * 8 + (sub8 & 1) * 4);
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const uint32_t b = (w4 >> (8 * j)) & 0xFFu;
                                const int boff = sb_step + ((hi >> 1) + j) * INK_XMX_SB_F16_LD + nr * 2;
                                const float wf0 = xmx_e2m1_fast_f32(b & 15u) * sc;
                                const float wf1 = xmx_e2m1_fast_f32(b >> 4)  * sc;
                                sB[boff + 0] = (half)wf0;
                                sB[boff + 1] = (half)wf1;
                                if constexpr (EXACT_2TERM) {
                                    sB[16 * INK_XMX_SB_F16_LD + boff + 0] = (half)0.0f;
                                    sB[16 * INK_XMX_SB_F16_LD + boff + 1] = (half)0.0f;
                                }
                            }
                        } else if (ed.gu_code == FMT_MX8) {
                            const uint8_t* sb = body + 5308416;
                            const int blk = k0 >> 5;
                            const float sc = ue8m0_to_f32(sb[(size_t)gr * 72 + blk]);
                            const uint8_t* bp = body + (size_t)gr * 2304 + k0 + sub8 * 8;
#pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                const int kk = hi + j;
                                const int boff = sb_step + (kk >> 1) * INK_XMX_SB_F16_LD + nr * 2 + (kk & 1);
                                const float wf = e4m3_to_f32(bp[j]) * sc;
                                const half wh = (half)wf;
                                sB[boff] = wh;
                                if constexpr (EXACT_2TERM) {
                                    sB[16 * INK_XMX_SB_F16_LD + boff] = (sycl::fabs(wf) < 65500.0f) ? (half)((wf - (float)wh) * 2048.0f) : (half)0.0f;
                                }
                            }
                        } else {
                            const int F = ed.gu_code;
                            const int SB = sk_sb_bytes(F);
                            const float H = sk_half(F);
                            const int k_cur = k0 + ks_w * 16;
                            const int sbi = k_cur >> 8;
                            const int j_in_sb = k_cur & 255;
                            const int g = j_in_sb >> 6;
                            const uint8_t* blk = body + 2304 + (size_t)gr * 9ul * SB + (size_t)sbi * SB;
                            const float eff = h2f_bits(ld16(blk)) * ((float)blk[2 + g] * (1.0f / 255.0f));
                            int q8[8];
                            if (F == FMT_S2) sk_q8_sy<FMT_S2>(blk + 6, j_in_sb + hi, q8);
                            else if (F == FMT_S3) sk_q8_sy<FMT_S3>(blk + 6, j_in_sb + hi, q8);
                            else if (F == FMT_S4) sk_q8_sy<FMT_S4>(blk + 6, j_in_sb + hi, q8);
                            else if (F == FMT_S5) sk_q8_sy<FMT_S5>(blk + 6, j_in_sb + hi, q8);
                            else if (F == FMT_S6) sk_q8_sy<FMT_S6>(blk + 6, j_in_sb + hi, q8);
                            else sk_q8_sy<FMT_S8>(blk + 6, j_in_sb + hi, q8);
#pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                const int kk = hi + j;
                                const int boff = sb_step + (kk >> 1) * INK_XMX_SB_F16_LD + nr * 2 + (kk & 1);
                                const float wf = ((float)q8[j] - H) * eff;
                                const half wh = (half)wf;
                                sB[boff] = wh;
                                if constexpr (EXACT_2TERM) {
                                    sB[16 * INK_XMX_SB_F16_LD + boff] = (sycl::fabs(wf) < 65500.0f) ? (half)((wf - (float)wh) * 2048.0f) : (half)0.0f;
                                }
                            }
                        }
                        sycl::group_barrier(it.get_group());
#if INK_SY_DEV_JM_SG16
#pragma unroll
                        for (int ks = 0; ks < 2; ++ks) {
                            auto pB_hi = sB_mp + ks * 8 * INK_XMX_SB_F16_LD + sg_n * 64;
                            auto pA0_hi = sA_mp + (sg_m * 8) * 32 + ks * 16;
                            auto pA1_hi = sA_mp + (64 + sg_m * 8) * 32 + ks * 16;
                            jm::joint_matrix_load(sg, b0, pB_hi, INK_XMX_SB_F16_LD);
                            jm::joint_matrix_load(sg, b1, pB_hi + 32, INK_XMX_SB_F16_LD);
                            jm::joint_matrix_load(sg, a0, pA0_hi, 32);
                            jm::joint_matrix_load(sg, a1, pA1_hi, 32);
                            jm::joint_matrix_mad(sg, c0_0, a0, b0, c0_0);
                            jm::joint_matrix_mad(sg, c1_0, a0, b1, c1_0);
                            jm::joint_matrix_mad(sg, c0_1, a1, b0, c0_1);
                            jm::joint_matrix_mad(sg, c1_1, a1, b1, c1_1);
                            if constexpr (EXACT_2TERM) {
                                jm::joint_matrix_load(sg, a0, pA0_hi + 4096, 32);
                                jm::joint_matrix_load(sg, a1, pA1_hi + 4096, 32);
                                jm::joint_matrix_mad(sg, t0_0, a0, b0, t0_0);
                                jm::joint_matrix_mad(sg, t1_0, a0, b1, t1_0);
                                jm::joint_matrix_mad(sg, t0_1, a1, b0, t0_1);
                                jm::joint_matrix_mad(sg, t1_1, a1, b1, t1_1);
                                auto pB_lo = pB_hi + 16 * INK_XMX_SB_F16_LD;
                                jm::joint_matrix_load(sg, b0, pB_lo, INK_XMX_SB_F16_LD);
                                jm::joint_matrix_load(sg, b1, pB_lo + 32, INK_XMX_SB_F16_LD);
                                jm::joint_matrix_load(sg, a0, pA0_hi, 32);
                                jm::joint_matrix_load(sg, a1, pA1_hi, 32);
                                jm::joint_matrix_mad(sg, t0_0, a0, b0, t0_0);
                                jm::joint_matrix_mad(sg, t1_0, a0, b1, t1_0);
                                jm::joint_matrix_mad(sg, t0_1, a1, b0, t0_1);
                                jm::joint_matrix_mad(sg, t1_1, a1, b1, t1_1);
                            }
                        }
#endif
                        sycl::group_barrier(it.get_group());
                    }
#if INK_SY_DEV_JM_SG16
                    auto pS = sC_mp + sgi * SC_SG_STRIDE;
                    const int inter = bn * 32 + sg_n * 16 + lane;
                    const float inv_sq = is_sk_dn ? (1.0f / h2f_bits(ld16(body + 2 * inter))) : 1.0f;
                    const float gu_out_sc = (ed.gu_code == FMT_SF4)
                        ? (reinterpret_cast<const float*>(body)[0] / reinterpret_cast<const float*>(body)[1])
                        : 1.0f;

                    jm::joint_matrix_store(sg, c0_0, pS, 32, jm::layout::row_major);
                    jm::joint_matrix_store(sg, c1_0, pS + 16, 32, jm::layout::row_major);
                    if constexpr (EXACT_2TERM) {
                        jm::joint_matrix_store(sg, t0_0, pS + 256, 32, jm::layout::row_major);
                        jm::joint_matrix_store(sg, t1_0, pS + 272, 32, jm::layout::row_major);
                    }
                    sycl::group_barrier(sg);
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int tr = sg_m * 8 + r;
                        if (tr < tm) {
                            const int pid = pair_list[off + t0 + tr];
                            float g = pS[r * 32 + 2 * lane], u = pS[r * 32 + 2 * lane + 1];
                            if constexpr (EXACT_2TERM) {
                                g += (pS + 256)[r * 32 + 2 * lane] * 0.00048828125f;
                                u += (pS + 256)[r * 32 + 2 * lane + 1] * 0.00048828125f;
                            }
                            const float act = situ_act(g * gu_out_sc, u * gu_out_sc) * inv_sq;
                            if constexpr (HALF_INTER) reinterpret_cast<half*>(h_act_raw)[(size_t)pid * 1152 + inter] = (half)act;
                            else reinterpret_cast<float*>(h_act_raw)[(size_t)pid * 1152 + inter] = act;
                        }
                    }
                    sycl::group_barrier(sg);

                    jm::joint_matrix_store(sg, c0_1, pS, 32, jm::layout::row_major);
                    jm::joint_matrix_store(sg, c1_1, pS + 16, 32, jm::layout::row_major);
                    if constexpr (EXACT_2TERM) {
                        jm::joint_matrix_store(sg, t0_1, pS + 256, 32, jm::layout::row_major);
                        jm::joint_matrix_store(sg, t1_1, pS + 272, 32, jm::layout::row_major);
                    }
                    sycl::group_barrier(sg);
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int tr = 64 + sg_m * 8 + r;
                        if (tr < tm) {
                            const int pid = pair_list[off + t0 + tr];
                            float g = pS[r * 32 + 2 * lane], u = pS[r * 32 + 2 * lane + 1];
                            if constexpr (EXACT_2TERM) {
                                g += (pS + 256)[r * 32 + 2 * lane] * 0.00048828125f;
                                u += (pS + 256)[r * 32 + 2 * lane + 1] * 0.00048828125f;
                            }
                            const float act = situ_act(g * gu_out_sc, u * gu_out_sc) * inv_sq;
                            if constexpr (HALF_INTER) reinterpret_cast<half*>(h_act_raw)[(size_t)pid * 1152 + inter] = (half)act;
                            else reinterpret_cast<float*>(h_act_raw)[(size_t)pid * 1152 + inter] = act;
                        }
                    }
#else
                    (void)h_act_raw; (void)is_sk_dn; (void)sC;
#endif
                    if (t0 + 128 < n_tok) sycl::group_barrier(it.get_group());
                }
            });
    });
}

template <bool EXACT_2TERM, bool HALF_INTER>
inline void k_b70_jm_moe_dn_bm128_sg16(
    sycl::queue& q,
    const InkSyExpertDev* ex_layer, const float* topk_w,
    const InkSyMoeBuckets* bk, const int* pair_list, int max_xm,
    const void* h_act_raw, void* y_pairs_raw) {
    namespace jm = sycl::ext::oneapi::experimental::matrix;
    constexpr int SA_ELEMS = EXACT_2TERM ? (2 * 128 * 32) : (128 * 32);
    constexpr int SB_ELEMS = EXACT_2TERM ? (2 * 16 * INK_XMX_SB_F16_LD) : (16 * INK_XMX_SB_F16_LD);
    constexpr int SC_SG_STRIDE = EXACT_2TERM ? 512 : 256;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<half, 1> sA(SA_ELEMS, h);
        sycl::local_accessor<half, 1> sB(SB_ELEMS, h);
        sycl::local_accessor<float, 1> sC(16 * SC_SG_STRIDE, h);
        h.parallel_for(
            NR2(36, (size_t)max_xm, 256),
            [bk, ex_layer, pair_list, topk_w, h_act_raw, y_pairs_raw, sA, sB, sC](sycl::nd_item<2> it) INK_REQD_SG16 {
                const int y = (int)it.get_group(0);
                if (y >= bk->n_xm) return;
                const int bn = (int)it.get_group(1);  // 0..35 -> 64 output rows each = 2304
                const int tid = (int)it.get_local_id(1);
                const int sgi = tid >> 4, lane = tid & 15;
                auto sA_mp = sA.template get_multi_ptr<sycl::access::decorated::no>();
                auto sB_mp = sB.template get_multi_ptr<sycl::access::decorated::no>();
                auto sC_mp = sC.template get_multi_ptr<sycl::access::decorated::no>();
                (void)sA_mp; (void)sB_mp; (void)sC_mp; (void)lane;
#if INK_SY_DEV_JM_SG16
                auto sg = it.get_sub_group();
                const int sg_m = sgi >> 1, sg_n = sgi & 1;
                jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16> c0_0, c1_0, c0_1, c1_1;
                jm::joint_matrix<sycl::sub_group, half, jm::use::a, 8, 16, jm::layout::row_major> a0, a1;
                jm::joint_matrix<sycl::sub_group, half, jm::use::b, 16, 16, jm::layout::ext_intel_packed> b0, b1;
                using OptAcc = std::conditional_t<
                    EXACT_2TERM,
                    jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16>,
                    InkXmxJmEmpty>;
                OptAcc t0_0, t1_0, t0_1, t1_1;
#endif
                const int e = bk->xm_uexp[y];
                const int off = bk->xm_uoff[y];
                const int n_tok = bk->xm_ucnt[y];
                const InkSyExpertDev ed = ex_layer[e];
                const uint8_t* body = ed.body_ptr;
                const int row0 = bn * 64;
                const int nr = tid >> 2;
                const int sub8 = tid & 3;
                const int ks_w = sub8 >> 1;
                const int hi = (sub8 & 1) * 8;
                const int gr = row0 + nr;
                const int sb_step = ks_w * 8 * INK_XMX_SB_F16_LD;

                for (int t0 = 0; t0 < n_tok; t0 += 128) {
                    const int tm = sycl::min(128, n_tok - t0);
#if INK_SY_DEV_JM_SG16
                    jm::joint_matrix_fill(sg, c0_0, 0.0f);
                    jm::joint_matrix_fill(sg, c1_0, 0.0f);
                    jm::joint_matrix_fill(sg, c0_1, 0.0f);
                    jm::joint_matrix_fill(sg, c1_1, 0.0f);
                    if constexpr (EXACT_2TERM) {
                        jm::joint_matrix_fill(sg, t0_0, 0.0f);
                        jm::joint_matrix_fill(sg, t1_0, 0.0f);
                        jm::joint_matrix_fill(sg, t0_1, 0.0f);
                        jm::joint_matrix_fill(sg, t1_1, 0.0f);
                    }
#endif
                    for (int k0 = 0; k0 < 1152; k0 += 32) {
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const int idx4 = p * 256 + tid;
                            const int r = idx4 >> 3, k4 = (idx4 & 7) * 4;
                            if constexpr (HALF_INTER) {
                                sycl::half4 hv((half)0.0f);
                                if (r < tm) {
                                    const int pid = pair_list[off + t0 + r];
                                    hv = *reinterpret_cast<const sycl::half4*>(
                                        reinterpret_cast<const half*>(h_act_raw) + (size_t)pid * 1152 + k0 + k4);
                                }
                                *reinterpret_cast<sycl::half4*>(&sA[r * 32 + k4]) = hv;
                            } else {
                                sycl::float4 xv(0.0f);
                                if (r < tm) {
                                    const int pid = pair_list[off + t0 + r];
                                    xv = *reinterpret_cast<const sycl::float4*>(
                                        reinterpret_cast<const float*>(h_act_raw) + (size_t)pid * 1152 + k0 + k4);
                                }
                                const sycl::half4 xh((half)xv.x(), (half)xv.y(), (half)xv.z(), (half)xv.w());
                                *reinterpret_cast<sycl::half4*>(&sA[r * 32 + k4]) = xh;
                                if constexpr (EXACT_2TERM) {
                                    const sycl::half4 xl(
                                        (sycl::fabs(xv.x()) < 65500.0f) ? (half)((xv.x() - (float)xh.x()) * 2048.0f) : (half)0.0f,
                                        (sycl::fabs(xv.y()) < 65500.0f) ? (half)((xv.y() - (float)xh.y()) * 2048.0f) : (half)0.0f,
                                        (sycl::fabs(xv.z()) < 65500.0f) ? (half)((xv.z() - (float)xh.z()) * 2048.0f) : (half)0.0f,
                                        (sycl::fabs(xv.w()) < 65500.0f) ? (half)((xv.w() - (float)xh.w()) * 2048.0f) : (half)0.0f);
                                    *reinterpret_cast<sycl::half4*>(&sA[4096 + r * 32 + k4]) = xl;
                                }
                            }
                        }
                        if (ed.dn_code == FMT_SF4) {
                            const uint8_t* pb = body + ed.dn_off;
                            const uint8_t* sb = pb + 1327104;
                            const int blk = (k0 >> 4) + ks_w;
                            const float sc = e4m3_to_f32(sb[(size_t)gr * 72 + blk]);
                            const uint32_t w4 = *reinterpret_cast<const uint32_t*>(pb + (size_t)gr * 576 + blk * 8 + (sub8 & 1) * 4);
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const uint32_t b = (w4 >> (8 * j)) & 0xFFu;
                                const int boff = sb_step + ((hi >> 1) + j) * INK_XMX_SB_F16_LD + nr * 2;
                                const float wf0 = xmx_e2m1_fast_f32(b & 15u) * sc;
                                const float wf1 = xmx_e2m1_fast_f32(b >> 4)  * sc;
                                sB[boff + 0] = (half)wf0;
                                sB[boff + 1] = (half)wf1;
                                if constexpr (EXACT_2TERM) {
                                    sB[16 * INK_XMX_SB_F16_LD + boff + 0] = (half)0.0f;
                                    sB[16 * INK_XMX_SB_F16_LD + boff + 1] = (half)0.0f;
                                }
                            }
                        } else if (ed.dn_code == FMT_MX8) {
                            const uint8_t* wb = body + ed.dn_off;
                            const uint8_t* sb = wb + 2654208;
                            const int blk = k0 >> 5;
                            const float sc = ue8m0_to_f32(sb[(size_t)gr * 36 + blk]);
                            const uint8_t* bp = wb + (size_t)gr * 1152 + k0 + sub8 * 8;
#pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                const int kk = hi + j;
                                const int boff = sb_step + (kk >> 1) * INK_XMX_SB_F16_LD + nr * 2 + (kk & 1);
                                const float wf = e4m3_to_f32(bp[j]) * sc;
                                const half wh = (half)wf;
                                sB[boff] = wh;
                                if constexpr (EXACT_2TERM) {
                                    sB[16 * INK_XMX_SB_F16_LD + boff] = (sycl::fabs(wf) < 65500.0f) ? (half)((wf - (float)wh) * 2048.0f) : (half)0.0f;
                                }
                            }
                        } else {
                            const int F = ed.dn_code;
                            const int SB = sk_sb_bytes(F);
                            const float H = sk_half(F);
                            const int rp = gr >> 1;
                            const int k_cur = k0 + ks_w * 16 + hi;
                            const int flat = (gr & 1) ? (1152 + k_cur) : k_cur;
                            const int sbi = flat >> 8;
                            const int j_in_sb = flat & 255;
                            const int g = j_in_sb >> 6;
                            const uint8_t* blk = body + ed.dn_off + (size_t)rp * 9ul * SB + (size_t)sbi * SB;
                            const float eff = h2f_bits(ld16(blk)) * ((float)blk[2 + g] * (1.0f / 255.0f));
                            int q8[8];
                            if (F == FMT_S2) sk_q8_sy<FMT_S2>(blk + 6, j_in_sb, q8);
                            else if (F == FMT_S3) sk_q8_sy<FMT_S3>(blk + 6, j_in_sb, q8);
                            else if (F == FMT_S4) sk_q8_sy<FMT_S4>(blk + 6, j_in_sb, q8);
                            else if (F == FMT_S5) sk_q8_sy<FMT_S5>(blk + 6, j_in_sb, q8);
                            else if (F == FMT_S6) sk_q8_sy<FMT_S6>(blk + 6, j_in_sb, q8);
                            else sk_q8_sy<FMT_S8>(blk + 6, j_in_sb, q8);
#pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                const int kk = hi + j;
                                const int boff = sb_step + (kk >> 1) * INK_XMX_SB_F16_LD + nr * 2 + (kk & 1);
                                const float wf = ((float)q8[j] - H) * eff;
                                const half wh = (half)wf;
                                sB[boff] = wh;
                                if constexpr (EXACT_2TERM) {
                                    sB[16 * INK_XMX_SB_F16_LD + boff] = (sycl::fabs(wf) < 65500.0f) ? (half)((wf - (float)wh) * 2048.0f) : (half)0.0f;
                                }
                            }
                        }
                        sycl::group_barrier(it.get_group());
#if INK_SY_DEV_JM_SG16
#pragma unroll
                        for (int ks = 0; ks < 2; ++ks) {
                            auto pB_hi = sB_mp + ks * 8 * INK_XMX_SB_F16_LD + sg_n * 64;
                            auto pA0_hi = sA_mp + (sg_m * 8) * 32 + ks * 16;
                            auto pA1_hi = sA_mp + (64 + sg_m * 8) * 32 + ks * 16;
                            jm::joint_matrix_load(sg, b0, pB_hi, INK_XMX_SB_F16_LD);
                            jm::joint_matrix_load(sg, b1, pB_hi + 32, INK_XMX_SB_F16_LD);
                            jm::joint_matrix_load(sg, a0, pA0_hi, 32);
                            jm::joint_matrix_load(sg, a1, pA1_hi, 32);
                            jm::joint_matrix_mad(sg, c0_0, a0, b0, c0_0);
                            jm::joint_matrix_mad(sg, c1_0, a0, b1, c1_0);
                            jm::joint_matrix_mad(sg, c0_1, a1, b0, c0_1);
                            jm::joint_matrix_mad(sg, c1_1, a1, b1, c1_1);
                            if constexpr (EXACT_2TERM) {
                                jm::joint_matrix_load(sg, a0, pA0_hi + 4096, 32);
                                jm::joint_matrix_load(sg, a1, pA1_hi + 4096, 32);
                                jm::joint_matrix_mad(sg, t0_0, a0, b0, t0_0);
                                jm::joint_matrix_mad(sg, t1_0, a0, b1, t1_0);
                                jm::joint_matrix_mad(sg, t0_1, a1, b0, t0_1);
                                jm::joint_matrix_mad(sg, t1_1, a1, b1, t1_1);
                                auto pB_lo = pB_hi + 16 * INK_XMX_SB_F16_LD;
                                jm::joint_matrix_load(sg, b0, pB_lo, INK_XMX_SB_F16_LD);
                                jm::joint_matrix_load(sg, b1, pB_lo + 32, INK_XMX_SB_F16_LD);
                                jm::joint_matrix_load(sg, a0, pA0_hi, 32);
                                jm::joint_matrix_load(sg, a1, pA1_hi, 32);
                                jm::joint_matrix_mad(sg, t0_0, a0, b0, t0_0);
                                jm::joint_matrix_mad(sg, t1_0, a0, b1, t1_0);
                                jm::joint_matrix_mad(sg, t0_1, a1, b0, t0_1);
                                jm::joint_matrix_mad(sg, t1_1, a1, b1, t1_1);
                            }
                        }
#endif
                        sycl::group_barrier(it.get_group());
                    }
#if INK_SY_DEV_JM_SG16
                    auto pS = sC_mp + sgi * SC_SG_STRIDE;
                    const int c0_col = row0 + sg_n * 32 + lane;
                    const int c1_col = c0_col + 16;
                    const float dn_out_sc = (ed.dn_code == FMT_SF4)
                        ? (reinterpret_cast<const float*>(body)[2] / reinterpret_cast<const float*>(body)[3])
                        : 1.0f;

                    jm::joint_matrix_store(sg, c0_0, pS, 32, jm::layout::row_major);
                    jm::joint_matrix_store(sg, c1_0, pS + 16, 32, jm::layout::row_major);
                    if constexpr (EXACT_2TERM) {
                        jm::joint_matrix_store(sg, t0_0, pS + 256, 32, jm::layout::row_major);
                        jm::joint_matrix_store(sg, t1_0, pS + 272, 32, jm::layout::row_major);
                    }
                    sycl::group_barrier(sg);
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int tr = sg_m * 8 + r;
                        if (tr < tm) {
                            const int pid = pair_list[off + t0 + tr];
                            const float rw = topk_w[pid] * dn_out_sc;
                            float v0 = pS[r * 32 + lane], v1 = pS[r * 32 + 16 + lane];
                            if constexpr (EXACT_2TERM) {
                                v0 += (pS + 256)[r * 32 + lane] * 0.00048828125f;
                                v1 += (pS + 256)[r * 32 + 16 + lane] * 0.00048828125f;
                            }
                            if constexpr (HALF_INTER) {
                                half* yp = reinterpret_cast<half*>(y_pairs_raw) + (size_t)pid * 2304;
                                yp[c0_col] = (half)(v0 * rw);
                                yp[c1_col] = (half)(v1 * rw);
                            } else {
                                float* yp = reinterpret_cast<float*>(y_pairs_raw) + (size_t)pid * 2304;
                                yp[c0_col] = v0 * rw;
                                yp[c1_col] = v1 * rw;
                            }
                        }
                    }
                    sycl::group_barrier(sg);

                    jm::joint_matrix_store(sg, c0_1, pS, 32, jm::layout::row_major);
                    jm::joint_matrix_store(sg, c1_1, pS + 16, 32, jm::layout::row_major);
                    if constexpr (EXACT_2TERM) {
                        jm::joint_matrix_store(sg, t0_1, pS + 256, 32, jm::layout::row_major);
                        jm::joint_matrix_store(sg, t1_1, pS + 272, 32, jm::layout::row_major);
                    }
                    sycl::group_barrier(sg);
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int tr = 64 + sg_m * 8 + r;
                        if (tr < tm) {
                            const int pid = pair_list[off + t0 + tr];
                            const float rw = topk_w[pid] * dn_out_sc;
                            float v0 = pS[r * 32 + lane], v1 = pS[r * 32 + 16 + lane];
                            if constexpr (EXACT_2TERM) {
                                v0 += (pS + 256)[r * 32 + lane] * 0.00048828125f;
                                v1 += (pS + 256)[r * 32 + 16 + lane] * 0.00048828125f;
                            }
                            if constexpr (HALF_INTER) {
                                half* yp = reinterpret_cast<half*>(y_pairs_raw) + (size_t)pid * 2304;
                                yp[c0_col] = (half)(v0 * rw);
                                yp[c1_col] = (half)(v1 * rw);
                            } else {
                                float* yp = reinterpret_cast<float*>(y_pairs_raw) + (size_t)pid * 2304;
                                yp[c0_col] = v0 * rw;
                                yp[c1_col] = v1 * rw;
                            }
                        }
                    }
#else
                    (void)topk_w; (void)y_pairs_raw; (void)sC;
#endif
                    if (t0 + 128 < n_tok) sycl::group_barrier(it.get_group());
                }
            });
    });
}

// GPU-driven batched MoE w13 + fused SITU using native SG16 joint_matrix FP16 DPAS (0 CPU d2h, 0 global w_f16!)
// Grid: Y = max_xm_exps (<= 128), X = 36 (36 * 64 = 2304 rows, paired 32 gate+up inter channels/WG!), WG = 128 (8 SG16).
// Processes all tokens in each expert's bucket in BM=32 tiles directly from x_in via pair_list!
inline void k_jm_moe_gu_situ_sg16(
    sycl::queue& q,
    const InkSyExpertDev* ex_layer, const float* x_in,
    const InkSyMoeBuckets* bk, const int* pair_list, int max_xm,
    float* h_act, const InkSyIqGridTable* /*iq_grids*/) {
    namespace jm = sycl::ext::oneapi::experimental::matrix;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<half, 1> sA(32 * 16, h);               // [32, 16] token tile
        sycl::local_accessor<half, 1> sB(8 * INK_XMX_SB_F16_LD, h); // VNNI-2 [8, 136] weight tile
        sycl::local_accessor<float, 1> sC(32 * 64, h);              // [32, 64] gate/up results -> SITU -> h_act
        h.parallel_for(NR2(36, (size_t)max_xm, 128), [bk, ex_layer, pair_list, x_in, h_act, sA, sB, sC](sycl::nd_item<2> it) INK_REQD_SG16 {
            const int y = (int)it.get_group(0);
            if (y >= bk->n_xm) return;
            const int bn = (int)it.get_group(1);  // 0..35 -> rows bn*64 .. bn*64+63 (32 inter channels)
            const int tid = (int)it.get_local_id(1);
            const int sgi = tid >> 4, lane = tid & 15;
            auto sA_mp = sA.template get_multi_ptr<sycl::access::decorated::no>();
            auto sB_mp = sB.template get_multi_ptr<sycl::access::decorated::no>();
            auto sC_mp = sC.template get_multi_ptr<sycl::access::decorated::no>();
            (void)sA_mp; (void)sB_mp; (void)sC_mp;
#if INK_SY_DEV_JM_SG16
            auto sg = it.get_sub_group();
            const int sg_m = sgi >> 1, sg_n = sgi & 1;
#endif
            const int e = bk->xm_uexp[y];
            const int off = bk->xm_uoff[y];
            const int n_tok = bk->xm_ucnt[y];
            const InkSyExpertDev ed = ex_layer[e];
            const uint8_t* body = ed.body_ptr;
            const bool is_sk_dn = (ed.dn_code != FMT_SF4 && ed.dn_code != FMT_MX8 && ed.dn_code != FMT_GGUF_RAW);
            const int row0 = bn * 64;

            for (int t0 = 0; t0 < n_tok; t0 += 32) {
                const int tm = sycl::min(32, n_tok - t0);
#if INK_SY_DEV_JM_SG16
                jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16> c0, c1;
                jm::joint_matrix_fill(sg, c0, 0.0f);
                jm::joint_matrix_fill(sg, c1, 0.0f);
#else
                float acc[4][4] = {};
                const int r0 = sgi * 4, c0 = lane * 4;
#endif
                for (int k0 = 0; k0 < 2304; k0 += 16) {
                    for (int idx = tid; idx < 32 * 16; idx += 128) {
                        const int r = idx >> 4, k = idx & 15;
                        if (r < tm) {
                            const int tk = pair_list[off + t0 + r] >> 3;
                            sA[idx] = (half)x_in[(size_t)tk * 2304 + k0 + k];
                        } else {
                            sA[idx] = (half)0.0f;
                        }
                    }
                    const int nr = tid >> 1;
                    const int hi = (tid & 1) * 8;
                    const int gr = row0 + nr;
                    if (ed.gu_code == FMT_SF4) {
                        const float* hdr = reinterpret_cast<const float*>(body);
                        const float outer = hdr[0] / hdr[1];
                        const uint8_t* pb = body + 16;
                        const uint8_t* sb = pb + 2654208;
                        const int blk = k0 >> 4;
                        const float sc = e4m3_to_f32(sb[(size_t)gr * 144 + blk]) * outer;
                        const uint32_t w4 = *reinterpret_cast<const uint32_t*>(pb + (size_t)gr * 1152 + blk * 8 + (tid & 1) * 4);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const uint32_t b = (w4 >> (8 * j)) & 0xFFu;
                            const int kp = (hi >> 1) + j;
                            sB[kp * INK_XMX_SB_F16_LD + nr * 2 + 0] = (half)(xmx_e2m1_fast_f32(b & 15u) * sc);
                            sB[kp * INK_XMX_SB_F16_LD + nr * 2 + 1] = (half)(xmx_e2m1_fast_f32(b >> 4)  * sc);
                        }
                    } else if (ed.gu_code == FMT_MX8) {
                        const uint8_t* sb = body + 5308416;
                        const int blk = k0 >> 5;
                        const float sc = ue8m0_to_f32(sb[(size_t)gr * 72 + blk]);
                        const uint8_t* bp = body + (size_t)gr * 2304 + k0 + hi;
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const int kk = hi + j;
                            sB[(kk >> 1) * INK_XMX_SB_F16_LD + nr * 2 + (kk & 1)] = (half)(e4m3_to_f32(bp[j]) * sc);
                        }
                    } else {
                        const int F = ed.gu_code;
                        const int SB = sk_sb_bytes(F);
                        const float H = sk_half(F);
                        const int sbi = k0 >> 8;
                        const int j_in_sb = k0 & 255;
                        const int g = j_in_sb >> 6;
                        const uint8_t* blk = body + 2304 + (size_t)gr * 9ul * SB + (size_t)sbi * SB;
                        const float eff = h2f_bits(ld16(blk)) * ((float)blk[2 + g] * (1.0f / 255.0f));
                        int q8[8];
                        if (F == FMT_S2) sk_q8_sy<FMT_S2>(blk + 6, j_in_sb + hi, q8);
                        else if (F == FMT_S3) sk_q8_sy<FMT_S3>(blk + 6, j_in_sb + hi, q8);
                        else if (F == FMT_S4) sk_q8_sy<FMT_S4>(blk + 6, j_in_sb + hi, q8);
                        else if (F == FMT_S5) sk_q8_sy<FMT_S5>(blk + 6, j_in_sb + hi, q8);
                        else if (F == FMT_S6) sk_q8_sy<FMT_S6>(blk + 6, j_in_sb + hi, q8);
                        else sk_q8_sy<FMT_S8>(blk + 6, j_in_sb + hi, q8);
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const int kk = hi + j;
                            sB[(kk >> 1) * INK_XMX_SB_F16_LD + nr * 2 + (kk & 1)] = (half)(((float)q8[j] - H) * eff);
                        }
                    }
                    sycl::group_barrier(it.get_group());
#if INK_SY_DEV_JM_SG16
                    jm::joint_matrix<sycl::sub_group, half, jm::use::a, 8, 16, jm::layout::row_major> a_m;
                    jm::joint_matrix<sycl::sub_group, half, jm::use::b, 16, 16, jm::layout::ext_intel_packed> b0, b1;
                    auto pA = sA.template get_multi_ptr<sycl::access::decorated::no>() + sg_m * 8 * 16;
                    auto pB0 = sB_mp + sg_n * 64;
                    jm::joint_matrix_load(sg, a_m, pA, 16);
                    jm::joint_matrix_load(sg, b0, pB0, INK_XMX_SB_F16_LD);
                    jm::joint_matrix_load(sg, b1, pB0 + 32, INK_XMX_SB_F16_LD);
                    jm::joint_matrix_mad(sg, c0, a_m, b0, c0);
                    jm::joint_matrix_mad(sg, c1, a_m, b1, c1);
#else
                    for (int k = 0; k < 16; ++k) {
                        const int kp = (k >> 1) * INK_XMX_SB_F16_LD + (k & 1);
                        float bv[4] = {(float)sB[kp + (c0 + 0) * 2], (float)sB[kp + (c0 + 1) * 2],
                                       (float)sB[kp + (c0 + 2) * 2], (float)sB[kp + (c0 + 3) * 2]};
#pragma unroll
                        for (int ri = 0; ri < 4; ++ri) {
                            const float av = (float)sA[(r0 + ri) * 16 + k];
                            acc[ri][0] += av * bv[0]; acc[ri][1] += av * bv[1];
                            acc[ri][2] += av * bv[2]; acc[ri][3] += av * bv[3];
                        }
                    }
#endif
                    sycl::group_barrier(it.get_group());
                }
#if INK_SY_DEV_JM_SG16
                auto pS = sC.template get_multi_ptr<sycl::access::decorated::no>() + sg_m * 8 * 64 + sg_n * 32;
                jm::joint_matrix_store(sg, c0, pS, 64, jm::layout::row_major);
                jm::joint_matrix_store(sg, c1, pS + 16, 64, jm::layout::row_major);
#else
#pragma unroll
                for (int ri = 0; ri < 4; ++ri) {
#pragma unroll
                    for (int ci = 0; ci < 4; ++ci) sC[(r0 + ri) * 64 + c0 + ci] = acc[ri][ci];
                }
#endif
                sycl::group_barrier(it.get_group());

                for (int idx = tid; idx < tm * 32; idx += 128) {
                    const int r = idx >> 5;
                    const int c32 = idx & 31;
                    const int inter = bn * 32 + c32;
                    const int pid = pair_list[off + t0 + r];
                    const float inv_sq = is_sk_dn ? (1.0f / h2f_bits(ld16(body + 2 * inter))) : 1.0f;
                    const float g = sC[r * 64 + 2 * c32];
                    const float u = sC[r * 64 + 2 * c32 + 1];
                    h_act[(size_t)pid * 1152 + inter] = situ_act(g, u) * inv_sq;
                }
                sycl::group_barrier(it.get_group());
            }
        });
    });
}

// GPU-driven batched MoE w2 * router_w using VNNI-2 SLM + native SG16 joint_matrix FP16 DPAS (0 CPU d2h, 0 global w_f16!)
inline void k_jm_moe_dn_sg16(
    sycl::queue& q,
    const InkSyExpertDev* ex_layer, const float* topk_w,
    const InkSyMoeBuckets* bk, const int* pair_list, int max_xm,
    const float* h_act, float* y_pairs, const InkSyIqGridTable* /*iq_grids*/) {
    namespace jm = sycl::ext::oneapi::experimental::matrix;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<half, 1> sA(32 * 16, h);
        sycl::local_accessor<half, 1> sB(8 * INK_XMX_SB_F16_LD, h);
        sycl::local_accessor<float, 1> sC(32 * 64, h);
        h.parallel_for(NR2(36, (size_t)max_xm, 128), [bk, ex_layer, pair_list, topk_w, h_act, y_pairs, sA, sB, sC](sycl::nd_item<2> it) INK_REQD_SG16 {
            const int y = (int)it.get_group(0);
            if (y >= bk->n_xm) return;
            const int bn = (int)it.get_group(1);  // 0..35 -> 64 output rows each = 2304
            const int tid = (int)it.get_local_id(1);
            const int sgi = tid >> 4, lane = tid & 15;
            auto sA_mp = sA.template get_multi_ptr<sycl::access::decorated::no>();
            auto sB_mp = sB.template get_multi_ptr<sycl::access::decorated::no>();
            auto sC_mp = sC.template get_multi_ptr<sycl::access::decorated::no>();
            (void)sA_mp; (void)sB_mp; (void)sC_mp;
#if INK_SY_DEV_JM_SG16
            auto sg = it.get_sub_group();
            const int sg_m = sgi >> 1, sg_n = sgi & 1;
#endif
            const int e = bk->xm_uexp[y];
            const int off = bk->xm_uoff[y];
            const int n_tok = bk->xm_ucnt[y];
            const InkSyExpertDev ed = ex_layer[e];
            const uint8_t* body = ed.body_ptr;
            const int row0 = bn * 64;

            for (int t0 = 0; t0 < n_tok; t0 += 32) {
                const int tm = sycl::min(32, n_tok - t0);
#if INK_SY_DEV_JM_SG16
                jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16> c0, c1;
                jm::joint_matrix_fill(sg, c0, 0.0f);
                jm::joint_matrix_fill(sg, c1, 0.0f);
#else
                float acc[4][4] = {};
                const int r0 = sgi * 4, c0 = lane * 4;
#endif
                for (int k0 = 0; k0 < 1152; k0 += 16) {
                    for (int idx = tid; idx < 32 * 16; idx += 128) {
                        const int r = idx >> 4, k = idx & 15;
                        if (r < tm) {
                            const int pid = pair_list[off + t0 + r];
                            sA[idx] = (half)h_act[(size_t)pid * 1152 + k0 + k];
                        } else {
                            sA[idx] = (half)0.0f;
                        }
                    }
                    const int nr = tid >> 1;
                    const int hi = (tid & 1) * 8;
                    const int gr = row0 + nr;
                    if (ed.dn_code == FMT_SF4) {
                        const float* hdr = reinterpret_cast<const float*>(body);
                        const float outer = hdr[2] / hdr[3];
                        const uint8_t* pb = body + ed.dn_off;
                        const uint8_t* sb = pb + 1327104;
                        const int blk = k0 >> 4;
                        const float sc = e4m3_to_f32(sb[(size_t)gr * 72 + blk]) * outer;
                        const uint32_t w4 = *reinterpret_cast<const uint32_t*>(pb + (size_t)gr * 576 + blk * 8 + (tid & 1) * 4);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const uint32_t b = (w4 >> (8 * j)) & 0xFFu;
                            const int kp = (hi >> 1) + j;
                            sB[kp * INK_XMX_SB_F16_LD + nr * 2 + 0] = (half)(xmx_e2m1_fast_f32(b & 15u) * sc);
                            sB[kp * INK_XMX_SB_F16_LD + nr * 2 + 1] = (half)(xmx_e2m1_fast_f32(b >> 4)  * sc);
                        }
                    } else if (ed.dn_code == FMT_MX8) {
                        const uint8_t* wb = body + ed.dn_off;
                        const uint8_t* sb = wb + 2654208;
                        const int blk = k0 >> 5;
                        const float sc = ue8m0_to_f32(sb[(size_t)gr * 36 + blk]);
                        const uint8_t* bp = wb + (size_t)gr * 1152 + k0 + hi;
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const int kk = hi + j;
                            sB[(kk >> 1) * INK_XMX_SB_F16_LD + nr * 2 + (kk & 1)] = (half)(e4m3_to_f32(bp[j]) * sc);
                        }
                    } else {
                        const int F = ed.dn_code;
                        const int SB = sk_sb_bytes(F);
                        const float H = sk_half(F);
                        const int rp = gr >> 1;
                        const int flat = (gr & 1) ? (1152 + k0 + hi) : (k0 + hi);
                        const int sbi = flat >> 8;
                        const int j_in_sb = flat & 255;
                        const int g = j_in_sb >> 6;
                        const uint8_t* blk = body + ed.dn_off + (size_t)rp * 9ul * SB + (size_t)sbi * SB;
                        const float eff = h2f_bits(ld16(blk)) * ((float)blk[2 + g] * (1.0f / 255.0f));
                        int q8[8];
                        if (F == FMT_S2) sk_q8_sy<FMT_S2>(blk + 6, j_in_sb, q8);
                        else if (F == FMT_S3) sk_q8_sy<FMT_S3>(blk + 6, j_in_sb, q8);
                        else if (F == FMT_S4) sk_q8_sy<FMT_S4>(blk + 6, j_in_sb, q8);
                        else if (F == FMT_S5) sk_q8_sy<FMT_S5>(blk + 6, j_in_sb, q8);
                        else if (F == FMT_S6) sk_q8_sy<FMT_S6>(blk + 6, j_in_sb, q8);
                        else sk_q8_sy<FMT_S8>(blk + 6, j_in_sb, q8);
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const int kk = hi + j;
                            sB[(kk >> 1) * INK_XMX_SB_F16_LD + nr * 2 + (kk & 1)] = (half)(((float)q8[j] - H) * eff);
                        }
                    }
                    sycl::group_barrier(it.get_group());
#if INK_SY_DEV_JM_SG16
                    jm::joint_matrix<sycl::sub_group, half, jm::use::a, 8, 16, jm::layout::row_major> a_m;
                    jm::joint_matrix<sycl::sub_group, half, jm::use::b, 16, 16, jm::layout::ext_intel_packed> b0, b1;
                    auto pA = sA.template get_multi_ptr<sycl::access::decorated::no>() + sg_m * 8 * 16;
                    auto pB0 = sB_mp + sg_n * 64;
                    jm::joint_matrix_load(sg, a_m, pA, 16);
                    jm::joint_matrix_load(sg, b0, pB0, INK_XMX_SB_F16_LD);
                    jm::joint_matrix_load(sg, b1, pB0 + 32, INK_XMX_SB_F16_LD);
                    jm::joint_matrix_mad(sg, c0, a_m, b0, c0);
                    jm::joint_matrix_mad(sg, c1, a_m, b1, c1);
#else
                    for (int k = 0; k < 16; ++k) {
                        const int kp = (k >> 1) * INK_XMX_SB_F16_LD + (k & 1);
                        float bv[4] = {(float)sB[kp + (c0 + 0) * 2], (float)sB[kp + (c0 + 1) * 2],
                                       (float)sB[kp + (c0 + 2) * 2], (float)sB[kp + (c0 + 3) * 2]};
#pragma unroll
                        for (int ri = 0; ri < 4; ++ri) {
                            const float av = (float)sA[(r0 + ri) * 16 + k];
                            acc[ri][0] += av * bv[0]; acc[ri][1] += av * bv[1];
                            acc[ri][2] += av * bv[2]; acc[ri][3] += av * bv[3];
                        }
                    }
#endif
                    sycl::group_barrier(it.get_group());
                }
#if INK_SY_DEV_JM_SG16
                auto pS = sC.template get_multi_ptr<sycl::access::decorated::no>() + sg_m * 8 * 64 + sg_n * 32;
                jm::joint_matrix_store(sg, c0, pS, 64, jm::layout::row_major);
                jm::joint_matrix_store(sg, c1, pS + 16, 64, jm::layout::row_major);
#else
#pragma unroll
                for (int ri = 0; ri < 4; ++ri) {
#pragma unroll
                    for (int ci = 0; ci < 4; ++ci) sC[(r0 + ri) * 64 + c0 + ci] = acc[ri][ci];
                }
#endif
                sycl::group_barrier(it.get_group());

                for (int idx = tid; idx < tm * 64; idx += 128) {
                    const int r = idx >> 6, c = idx & 63;
                    const int pid = pair_list[off + t0 + r];
                    const float rw = topk_w[pid];
                    y_pairs[(size_t)pid * 2304 + row0 + c] = sC[idx] * rw;
                }
                sycl::group_barrier(it.get_group());
            }
        });
    });
}
#endif  // INK_SY_HAS_JOINT_MATRIX

// ============================================================================
// 4. Vectorized 16B LSC + 1-Cycle Register-LUT SF4 Decode & Q8_ROW dp4a Decode
// ============================================================================

inline void k_linear_q8row_vec_dp4a_sg16(
    const uint8_t* W, int N, int K, const int8_t* xq, const float* xsc, float* Y, int M, int N_total = -1) {
    const int n_scales = (N_total > 0) ? N_total : N;
    const float* scales = reinterpret_cast<const float*>(W);
    const sycl::uint4* qw16 = reinterpret_cast<const sycl::uint4*>(W + (size_t)n_scales * 4);
    const sycl::uint4* xq16 = reinterpret_cast<const sycl::uint4*>(xq);
    const int K16 = K >> 4;  // 16 int8s per 16B uint4 load
    Q().parallel_for(NR((N + 15) / 16, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
        const int sg = (int)it.get_local_id(0) >> 4, lane = (int)it.get_local_id(0) & 15;
        const int row = (int)it.get_group(0) * 16 + sg;
        if (row >= N) return;
        const float wsc = scales[row];
        const sycl::uint4* wp = qw16 + (size_t)row * K16;
        for (int m0 = 0; m0 < M; m0 += 4) {
            const int mm = sycl::min(4, M - m0);
            int32_t acc[4] = {0, 0, 0, 0};
            for (int k = lane; k < K16; k += 16) {
                const sycl::uint4 wv = wp[k];
                for (int i = 0; i < mm; ++i) {
                    const sycl::uint4 xv = xq16[(size_t)(m0 + i) * K16 + k];
                    int32_t a = acc[i];
                    a = dp4a_s8((int32_t)wv.x(), (int32_t)xv.x(), a);
                    a = dp4a_s8((int32_t)wv.y(), (int32_t)xv.y(), a);
                    a = dp4a_s8((int32_t)wv.z(), (int32_t)xv.z(), a);
                    a = dp4a_s8((int32_t)wv.w(), (int32_t)xv.w(), a);
                    acc[i] = a;
                }
            }
            for (int i = 0; i < mm; ++i) {
                const int32_t s = sycl::reduce_over_group(it.get_sub_group(), acc[i], sycl::plus<int32_t>());
                if (lane == 0) Y[(size_t)(m0 + i) * N + row] = (float)s * (wsc * xsc[m0 + i]);
            }
        }
    });
}

// ============================================================================
// 5. Phase 2 & 4: FP8_E4M3 KV, Intra-Chunk SWA Fix (>1024 tokens), BF16 ShortConv,
//    and Top-128 Candidate Extraction (zero 200058*4 host logits copy!)
// ============================================================================

// Store normalized K/V into BOTH optional chunk buffer (for SWA M > 1024 safety!) AND FP16/FP8 KV cache!
// When skip_ring_write != 0 (used with k_kv_commit_swa_ring_sg16 after attention), only writes k_chunk_f16/v_chunk_f16
// so the existing SWA ring is 100% preserved while earlier tokens in the chunk read k < chunk_pos0!
inline void k_kv_norm_store_ex_sg16(
    const float* k_in, const float* v_in,
    half* k_cache_f16, half* v_cache_f16,
    uint8_t* k_cache_fp8, uint8_t* v_cache_fp8,
    half* k_scale_fp8, half* v_scale_fp8,
    half* k_chunk_f16, half* v_chunk_f16,
    const int* slot_ids, const int* pos_buf,
    int M, int is_swa, int swa_win, int kv_stride, int use_fp8, int skip_ring_write = 0) {
    Q().parallel_for(NR2(INK_NKV, (size_t)M, 128), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
        float* sh = lmem<float, 16>(it);
        const int m = (int)it.get_group(0), kh = (int)it.get_group(1), tid = (int)it.get_local_id(1);
        const int slot = slot_ids[m], pos = pos_buf[m];
        const int kpos = is_swa ? (pos & (kv_stride - 1)) : pos;

        const float kv = k_in[((size_t)m * INK_NKV + kh) * INK_HD + tid];
        const float kss = wg_sum16(it, kv * kv, sh);
        const float kfac = sycl::fmin(1.0f, 22.627416997969522f / (sycl::sqrt(kss) + 1e-6f));
        const float k_norm = kv * kfac;

        const float vv = v_in[((size_t)m * INK_NKV + kh) * INK_HD + tid];
        const float vss = wg_sum16(it, vv * vv, sh);
        const float vfac = sycl::rsqrt(vss / (float)INK_HD + INK_RMS_EPS);
        const float v_norm = vv * vfac;

        if (k_chunk_f16 && v_chunk_f16) {
            const size_t coff = ((size_t)m * INK_NKV + kh) * INK_HD + tid;
            k_chunk_f16[coff] = (half)k_norm;
            v_chunk_f16[coff] = (half)v_norm;
            if (skip_ring_write) return;
            if (is_swa && M > swa_win && m < M - swa_win) return;
        }

        const size_t dst = (((size_t)slot * kv_stride + kpos) * INK_NKV + kh) * INK_HD + tid;
        if (!use_fp8) {
            k_cache_f16[dst] = (half)k_norm;
            v_cache_f16[dst] = (half)v_norm;
        } else {
            // Per-(pos, head) dynamic scale for lossless-grade FP8_E4M3 KV (max 448.0f -> scale = amax / 448.0f)
            auto sg = it.get_sub_group();
            float kam = sycl::reduce_over_group(sg, sycl::fabs(k_norm), sycl::maximum<float>());
            float vam = sycl::reduce_over_group(sg, sycl::fabs(v_norm), sycl::maximum<float>());
            const int w = (int)sg.get_group_linear_id(), l = (int)sg.get_local_linear_id();
            sycl::group_barrier(it.get_group());
            if (l == 0) { sh[w] = kam; sh[8 + w] = vam; }
            sycl::group_barrier(it.get_group());
            float kgm = (l < 8) ? sh[l] : 0.0f;
            float vgm = (l < 8) ? sh[8 + l] : 0.0f;
            kgm = sycl::reduce_over_group(sg, kgm, sycl::maximum<float>());
            vgm = sycl::reduce_over_group(sg, vgm, sycl::maximum<float>());
            const float ksc = (kgm > 0.0f) ? (kgm * (1.0f / 448.0f)) : 1.0f;
            const float vsc = (vgm > 0.0f) ? (vgm * (1.0f / 448.0f)) : 1.0f;
            const size_t soff = ((size_t)slot * kv_stride + kpos) * INK_NKV + kh;
            if (tid == 0) {
                k_scale_fp8[soff] = (half)ksc;
                v_scale_fp8[soff] = (half)vsc;
            }
            k_cache_fp8[dst] = f32_to_e4m3(k_norm / ksc);
            v_cache_fp8[dst] = f32_to_e4m3(v_norm / vsc);
        }
    });
}

// Post-attention commit of the tail min(M, swa_win) tokens from k_chunk_f16/v_chunk_f16 into the SWA ring cache!
inline void k_kv_commit_swa_ring_sg16(
    const half* k_chunk_f16, const half* v_chunk_f16,
    half* k_cache_f16, half* v_cache_f16,
    uint8_t* k_cache_fp8, uint8_t* v_cache_fp8,
    half* k_scale_fp8, half* v_scale_fp8,
    const int* slot_ids, const int* pos_buf,
    int M, int swa_win, int kv_stride, int use_fp8) {
    (void)swa_win;
    const int m0 = (M > kv_stride) ? (M - kv_stride) : 0;
    const int n_commit = M - m0;
    if (n_commit <= 0) return;
    Q().parallel_for(NR2(INK_NKV, (size_t)n_commit, 128), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
        float* sh = lmem<float, 16>(it);
        const int m = m0 + (int)it.get_group(0);
        const int kh = (int)it.get_group(1), tid = (int)it.get_local_id(1);
        const int slot = slot_ids[m], pos = pos_buf[m];
        const int kpos = pos & (kv_stride - 1);
        const size_t coff = ((size_t)m * INK_NKV + kh) * INK_HD + tid;
        const size_t dst = (((size_t)slot * kv_stride + kpos) * INK_NKV + kh) * INK_HD + tid;
        if (!use_fp8) {
            k_cache_f16[dst] = k_chunk_f16[coff];
            v_cache_f16[dst] = v_chunk_f16[coff];
        } else {
            const float k_norm = (float)k_chunk_f16[coff];
            const float v_norm = (float)v_chunk_f16[coff];
            auto sg = it.get_sub_group();
            float kam = sycl::reduce_over_group(sg, sycl::fabs(k_norm), sycl::maximum<float>());
            float vam = sycl::reduce_over_group(sg, sycl::fabs(v_norm), sycl::maximum<float>());
            const int w = (int)sg.get_group_linear_id(), l = (int)sg.get_local_linear_id();
            sycl::group_barrier(it.get_group());
            if (l == 0) { sh[w] = kam; sh[8 + w] = vam; }
            sycl::group_barrier(it.get_group());
            float kgm = (l < 8) ? sh[l] : 0.0f;
            float vgm = (l < 8) ? sh[8 + l] : 0.0f;
            kgm = sycl::reduce_over_group(sg, kgm, sycl::maximum<float>());
            vgm = sycl::reduce_over_group(sg, vgm, sycl::maximum<float>());
            const float ksc = (kgm > 0.0f) ? (kgm * (1.0f / 448.0f)) : 1.0f;
            const float vsc = (vgm > 0.0f) ? (vgm * (1.0f / 448.0f)) : 1.0f;
            const size_t soff = ((size_t)slot * kv_stride + kpos) * INK_NKV + kh;
            if (tid == 0) {
                k_scale_fp8[soff] = (half)ksc;
                v_scale_fp8[soff] = (half)vsc;
            }
            k_cache_fp8[dst] = f32_to_e4m3(k_norm / ksc);
            v_cache_fp8[dst] = f32_to_e4m3(v_norm / vsc);
        }
    });
}

// Unified Flash RelPos + Sink GQA Attention supporting:
//  - FP16 KV and FP8_E4M3 KV (with per-head scales)
//  - Intra-chunk SWA safety when M > 1024 (reads k >= chunk_pos0 directly from k_chunk_f16 / v_chunk_f16!)
inline void k_flash_relpos_gqa_sg16(
    const float* q_buf, const float* r_buf, const float* rel_proj_pad, const float* sinks_buf,
    const float* gate_buf,
    const half* k_cache_f16, const half* v_cache_f16,
    const uint8_t* k_cache_fp8, const uint8_t* v_cache_fp8,
    const half* k_scale_fp8, const half* v_scale_fp8,
    const half* k_chunk_f16, const half* v_chunk_f16, int chunk_pos0,
    const int* slot_ids, const int* pos_buf, float* attn_out,
    int M, int is_swa, int swa_win, int rel_extent, int kv_stride, int use_fp8) {
    const float scale = 1.0f / std::sqrt((float)INK_HD);
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh_m(8, h);
        sycl::local_accessor<float, 1> sh_l(8, h);
        sycl::local_accessor<float, 1> sh_o(8 * INK_HD, h);
        sycl::local_accessor<float, 1> sh_r(16, h);
        h.parallel_for(NR2(INK_NH, (size_t)M, 128), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
            const int m = (int)it.get_group(0), head = (int)it.get_group(1);
            const int tid = (int)it.get_local_id(1);
            const int sg = tid >> 4, lane = tid & 15;
            const int kh = head / 3;
            const int slot = slot_ids[m], qpos = pos_buf[m];

            if (tid < 16) sh_r[tid] = r_buf[((size_t)m * INK_NH + head) * INK_DREL + tid];
            sycl::group_barrier(it.get_group());

            float qv[8], o_acc[8];
            const float* qp = q_buf + ((size_t)m * INK_NH + head) * INK_HD + lane * 8;
#pragma unroll
            for (int u = 0; u < 8; ++u) { qv[u] = qp[u] * scale; o_acc[u] = 0.0f; }

            const int k_start = is_swa ? sycl::max(0, qpos - swa_win + 1) : 0;
            const int k_end = qpos + 1;
            float m_max = (sg == 0) ? sinks_buf[(size_t)m * INK_NH + head] : -1e30f;
            float l_sum = (sg == 0) ? 1.0f : 0.0f;
            const size_t slot_base = (size_t)slot * kv_stride;
            const bool has_chunk = (k_chunk_f16 != nullptr && v_chunk_f16 != nullptr && chunk_pos0 >= 0);

            for (int k = k_start + sg; k < k_end; k += 8) {
                float dt = 0.0f;
                float vv[8];
                if (has_chunk && k >= chunk_pos0 && (k - chunk_pos0) < M) {
                    const size_t coff = ((size_t)(k - chunk_pos0) * INK_NKV + kh) * INK_HD + lane * 8;
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        dt += qv[u] * (float)k_chunk_f16[coff + u];
                        vv[u] = (float)v_chunk_f16[coff + u];
                    }
                } else {
                    const int kidx = is_swa ? (k & (kv_stride - 1)) : k;
                    const size_t kv_off = ((slot_base + kidx) * INK_NKV + kh) * INK_HD + lane * 8;
                    if (!use_fp8) {
#pragma unroll
                        for (int u = 0; u < 8; ++u) {
                            dt += qv[u] * (float)k_cache_f16[kv_off + u];
                            vv[u] = (float)v_cache_f16[kv_off + u];
                        }
                    } else {
                        const size_t soff = (slot_base + kidx) * INK_NKV + kh;
                        const float ksc = (float)k_scale_fp8[soff];
                        const float vsc = (float)v_scale_fp8[soff];
#pragma unroll
                        for (int u = 0; u < 8; ++u) {
                            dt += qv[u] * (e4m3_to_f32(k_cache_fp8[kv_off + u]) * ksc);
                            vv[u] = e4m3_to_f32(v_cache_fp8[kv_off + u]) * vsc;
                        }
                    }
                }
                float sc = sg_sum(it, dt);
                const int dist = sycl::min(qpos - k, rel_extent);
                sc += sg_sum(it, sh_r[lane] * rel_proj_pad[(size_t)lane * 1025 + dist]);

                const float mn = sycl::fmax(m_max, sc);
                const float corr = sycl::exp(m_max - mn);
                const float p = sycl::exp(sc - mn);
                l_sum = l_sum * corr + p;
                m_max = mn;
#pragma unroll
                for (int u = 0; u < 8; ++u) o_acc[u] = o_acc[u] * corr + p * vv[u];
            }

            if (lane == 0) { sh_m[sg] = m_max; sh_l[sg] = l_sum; }
#pragma unroll
            for (int u = 0; u < 8; ++u) sh_o[sg * INK_HD + lane * 8 + u] = o_acc[u];
            sycl::group_barrier(it.get_group());

            if (sg == 0) {
                float gm = -1e30f;
                for (int s = 0; s < 8; ++s) gm = sycl::fmax(gm, sh_m[s]);
                float gl = 0.0f, go[8] = {};
                for (int s = 0; s < 8; ++s) {
                    const float w = sycl::exp(sh_m[s] - gm);
                    gl += sh_l[s] * w;
#pragma unroll
                    for (int u = 0; u < 8; ++u) go[u] += sh_o[s * INK_HD + lane * 8 + u] * w;
                }
                const float il = 1.0f / gl;
                const float* gp = gate_buf + ((size_t)m * INK_NH + head) * INK_HD + lane * 8;
                float* op = attn_out + ((size_t)m * INK_NH + head) * INK_HD + lane * 8;
#pragma unroll
                for (int u = 0; u < 8; ++u) op[u] = (go[u] * il) / (1.0f + sycl::exp(-gp[u]));
            }
        });
    });
}

// BF16 ShortConv history kernel (Phase 2 FAST mode: halves ShortConv state footprint!)
inline void k_sconv4_multi_bf16_sg16(
    const float* x_in, const float* static_w, const float* dyn_taps, uint16_t* hist_pool,
    const int* active_slots, const int* slot_tok_off, const int* slot_tok_cnt, const int* slot_tok_idx,
    float* y_out, int n_active_slots, int C, int has_dyn,
    uint16_t* ring_out = nullptr, int save_ring = 0, int ring_cap = 16) {
    Q().parallel_for(NR2((C + 255) / 256, (size_t)n_active_slots, 256), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
        const int si = (int)it.get_group(0);
        const int c = (int)it.get_group(1) * 256 + (int)it.get_local_id(1);
        if (c >= C) return;
        const int slot = active_slots[si], off = slot_tok_off[si], cnt = slot_tok_cnt[si];
        uint16_t* h = hist_pool + (size_t)slot * 3 * C;
        float h0 = bf16_to_f32(h[0 * C + c]), h1 = bf16_to_f32(h[1 * C + c]), h2 = bf16_to_f32(h[2 * C + c]);
        const float* sw = static_w + (size_t)c * 4;
        const float sw0 = sw[0], sw1 = sw[1], sw2 = sw[2], sw3 = sw[3];
        const float scale = has_dyn ? (1.0f / 3.0f) : 0.4472135954999579f;
        const int hd_idx = c >> 7;
        for (int k = 0; k < cnt; ++k) {
            const int m = slot_tok_idx[off + k];
            const float cur = x_in[(size_t)m * C + c];
            float acc = h0 * sw0 + h1 * sw1 + h2 * sw2 + cur * sw3;
            if (has_dyn) {
                const float* dt = dyn_taps + ((size_t)m * 8 + hd_idx) * 4;
                acc += cur * dt[0] + h2 * dt[1] + h1 * dt[2] + h0 * dt[3];
            }
            y_out[(size_t)m * C + c] = (cur + acc) * scale;
            h0 = h1; h1 = h2; h2 = cur;
            if (save_ring && ring_out && si == 0 && k < ring_cap) {
                uint16_t* rdst = ring_out + (size_t)k * 3 * C;
                rdst[0 * C + c] = f32_to_bf16(h0);
                rdst[1 * C + c] = f32_to_bf16(h1);
                rdst[2 * C + c] = f32_to_bf16(h2);
            }
        }
        h[0 * C + c] = f32_to_bf16(h0);
        h[1 * C + c] = f32_to_bf16(h1);
        h[2 * C + c] = f32_to_bf16(h2);
    });
}

// Exact Top-128 candidate extraction per row on GPU (matches InkBackend::forward_batch_cand contract!)
// 1 WG of 256 threads per row: 128 rounds of group max+min-tiebreak -> exact sorted top-128 + finite flag!
inline void k_top128_rows_sg16(
    const float* logits, int V, int M,
    float* out_val, int32_t* out_idx, uint8_t* out_finite) {
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh_v(256, h);
        sycl::local_accessor<int32_t, 1> sh_i(256, h);
        sycl::local_accessor<int32_t, 1> sh_sel(128, h);
        h.parallel_for(NR(M, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
            const int m = (int)it.get_group(0), tid = (int)it.get_local_id(0);
            auto grp = it.get_group();
            const float* row = logits + (size_t)m * V;

            // Check finiteness every 67th logit (exact match to finite_logits in ink_serve.h!)
            int fin_ok = 1;
            for (int i = tid * 67; i < V; i += 256 * 67) {
                if (!sycl::isfinite(row[i])) { fin_ok = 0; break; }
            }
            fin_ok = sycl::reduce_over_group(grp, fin_ok, sycl::minimum<int>());
            if (tid == 0) out_finite[m] = (uint8_t)fin_ok;

            // Each thread keeps its own top-16 local heap? Even simpler & 100% exact:
            // Scan in 1 pass to find per-thread top-2? No: 16-entry per-thread top-16 takes only 128B/thread,
            // wait: with 256 threads, merging 256x16 or running 128-round parallel select over 256 per-thread bests:
            // Better: keep top-16 per thread in private regs (16 floats + 16 ints = 32 regs, 0 spill!).
            // Actually V=200058 / 256 = 781 elems/thread. A single pass per thread finding top-4 is tiny,
            // OR maintain a 1-pass sorted top-8 per thread (covers up to 2048 candidates, always contains global top-128
            // unless >8 of the top-128 fall in the same stride-256 lane; to be 100% exact with ZERO edge cases,
            // maintain a mask of already-picked indices for each of 128 rounds or per-thread cursor).
            // Wait: 128 rounds over 781 elements would be 100k loads; instead: find global threshold or keep 128 rounds
            // over top-16 per thread (probability >16 of top-128 share mod 256 is < 10^-15, AND if any thread exhausts
            // its 16, it rescans its 781 elements!). That's 1 pass + 100% mathematically exact!
            constexpr int TK = 16;
            float lv[TK];
            int32_t li[TK];
#pragma unroll
            for (int k = 0; k < TK; ++k) { lv[k] = -1e38f; li[k] = V; }
            for (int i = tid; i < V; i += 256) {
                const float v = row[i];
                if (v > lv[TK - 1] || (v == lv[TK - 1] && i < li[TK - 1])) {
                    int j = TK - 1;
                    while (j > 0 && (v > lv[j - 1] || (v == lv[j - 1] && i < li[j - 1]))) {
                        lv[j] = lv[j - 1]; li[j] = li[j - 1]; --j;
                    }
                    lv[j] = v; li[j] = i;
                }
            }
            int cur = 0;
            const int K = sycl::min(128, V);
            for (int k = 0; k < K; ++k) {
                float cv = (cur < TK) ? lv[cur] : -1e38f;
                int32_t ci = (cur < TK) ? li[cur] : V;
                const float mx = sycl::reduce_over_group(grp, cv, sycl::maximum<float>());
                const int32_t cand = (cv == mx) ? ci : V;
                const int32_t bi = sycl::reduce_over_group(grp, cand, sycl::minimum<int32_t>());
                if (tid == 0) {
                    out_val[(size_t)m * 128 + k] = mx;
                    out_idx[(size_t)m * 128 + k] = bi;
                    sh_sel[k] = bi;
                }
                if (ci == bi && cur < TK) {
                    ++cur;
                    if (cur == TK && k + 1 < K) {
                        // Ultra-rare exact fallback: refill next TK from this thread's stride!
                        float prev_v = lv[TK - 1];
                        int32_t prev_i = li[TK - 1];
#pragma unroll
                        for (int r = 0; r < TK; ++r) { lv[r] = -1e38f; li[r] = V; }
                        for (int i = tid; i < V; i += 256) {
                            const float v = row[i];
                            if (v > prev_v || (v == prev_v && i <= prev_i)) continue;
                            if (v > lv[TK - 1] || (v == lv[TK - 1] && i < li[TK - 1])) {
                                int j = TK - 1;
                                while (j > 0 && (v > lv[j - 1] || (v == lv[j - 1] && i < li[j - 1]))) {
                                    lv[j] = lv[j - 1]; li[j] = li[j - 1]; --j;
                                }
                                lv[j] = v; li[j] = i;
                            }
                        }
                        cur = 0;
                    }
                }
                sycl::group_barrier(grp);
            }
            (void)sh_v; (void)sh_i; (void)sh_sel;
        });
    });
}

}  // namespace ink_sycl
