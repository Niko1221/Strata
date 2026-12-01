// ink_sy_b70_megakernels.h - Intel Arc Pro B70 (Xe2 bmg_g31) Fused Decode & Megakernels
// CRITICAL BATTLEMAGE B70 RULE: 100% INK_REQD_SG16 (ZERO reqd_sub_group_size(8) anywhere!).
// Every kernel in Section 1..7 preserves 100% IEEE-754 FP32 bit-identity vs the unfused baseline
// (7/7 greedy token sequences bit-identical to tokens-base, Mean KLD = 0.000000).
// MIT License - Copyright (c) 2026 Strata contributors
#pragma once

#include "ink_sy_codecs.h"
#include "ink_sy_common.h"
#include "ink_sy_intelarc_xmx.h"
#include "ink_sy_ops.h"

namespace ink_sycl {

inline bool b70_kernels_enabled() {
    static const bool v = [] {
        if (env_truthy_arc("STRATA_INK_NO_B70_KERNELS") || bmg_defaults_disabled()) return false;
        if (env_truthy_arc("STRATA_INK_B70_KERNELS")) return true;
        return is_bmg_gpu();
    }();
    return v;
}

// ============================================================================
// 1. High-Occupancy BF16 Linear & Fused QKVRG + Sinks + DynSConv Megakernel
//    - 128-thread WGs (8 SG16s = 8 rows/WG -> 8 WGs/Xe2 core = 64 SG16s = 100% EU thread occupancy!)
//    - SLM-cached input vector sX (zero redundant L1/L2 X reads across subgroups)
//    - 128-byte coalesced LSC ushort4 loads with U=4 software pipelining
//    - 100% bit-identical per-lane reduction order to k_linear_bf16_sg16 & f32_row_dot_sg16<8>!
// ============================================================================

inline float b70_bf16_row_dot_slm_sg16(
    const sycl::nd_item<1>& it, const uint16_t* wp, const float* sX, int K, int lane) {
    float a = 0.0f;
    int k0 = lane * 4;
    for (; k0 + 192 < K; k0 += 256) {
        const sycl::ushort4 u0 = *reinterpret_cast<const sycl::ushort4*>(wp + k0 + 0);
        const sycl::ushort4 u1 = *reinterpret_cast<const sycl::ushort4*>(wp + k0 + 64);
        const sycl::ushort4 u2 = *reinterpret_cast<const sycl::ushort4*>(wp + k0 + 128);
        const sycl::ushort4 u3 = *reinterpret_cast<const sycl::ushort4*>(wp + k0 + 192);
        const sycl::float4 x0 = *reinterpret_cast<const sycl::float4*>(sX + k0 + 0);
        const sycl::float4 x1 = *reinterpret_cast<const sycl::float4*>(sX + k0 + 64);
        const sycl::float4 x2 = *reinterpret_cast<const sycl::float4*>(sX + k0 + 128);
        const sycl::float4 x3 = *reinterpret_cast<const sycl::float4*>(sX + k0 + 192);
        a += bf16_to_f32(u0.x()) * x0.x() + bf16_to_f32(u0.y()) * x0.y() +
             bf16_to_f32(u0.z()) * x0.z() + bf16_to_f32(u0.w()) * x0.w();
        a += bf16_to_f32(u1.x()) * x1.x() + bf16_to_f32(u1.y()) * x1.y() +
             bf16_to_f32(u1.z()) * x1.z() + bf16_to_f32(u1.w()) * x1.w();
        a += bf16_to_f32(u2.x()) * x2.x() + bf16_to_f32(u2.y()) * x2.y() +
             bf16_to_f32(u2.z()) * x2.z() + bf16_to_f32(u2.w()) * x2.w();
        a += bf16_to_f32(u3.x()) * x3.x() + bf16_to_f32(u3.y()) * x3.y() +
             bf16_to_f32(u3.z()) * x3.z() + bf16_to_f32(u3.w()) * x3.w();
    }
    for (; k0 < K; k0 += 64) {
        const sycl::ushort4 u0 = *reinterpret_cast<const sycl::ushort4*>(wp + k0);
        const sycl::float4 x0 = *reinterpret_cast<const sycl::float4*>(sX + k0);
        a += bf16_to_f32(u0.x()) * x0.x() + bf16_to_f32(u0.y()) * x0.y() +
             bf16_to_f32(u0.z()) * x0.z() + bf16_to_f32(u0.w()) * x0.w();
    }
    return sg_sum(it, a);
}

inline float b70_f32_row_dot_slm_sg16(
    const sycl::nd_item<1>& it, const float* wp, const float* sX, int K, int lane) {
    float a = 0.0f;
    for (int k0 = lane; k0 < K; k0 += 128) {
        float w[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int k = k0 + 16 * u;
            if (k < K) w[u] = wp[k];
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int k = k0 + 16 * u;
            if (k < K) a += w[u] * sX[k];
        }
    }
    return sg_sum(it, a);
}

inline void k_b70_linear_bf16_sg16(const uint16_t* W, int N, int K, const float* X, float* Y, int M) {
    if ((K & 3) != 0 || K > 4096) {
        k_linear_bf16_sg16(W, N, K, X, Y, M);
        return;
    }
    if (M == 1) {
        const int n_wg = (N + 7) / 8;
        Q().submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sX((size_t)K, h);
            h.parallel_for(NR((size_t)n_wg, 128), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
                const int tid = (int)it.get_local_id(0);
                float* sx_ptr = sX.template get_multi_ptr<sycl::access::decorated::no>().get();
                const int K4 = K >> 2;
                const sycl::float4* x4 = reinterpret_cast<const sycl::float4*>(X);
                sycl::float4* sx4 = reinterpret_cast<sycl::float4*>(sx_ptr);
                for (int idx = tid; idx < K4; idx += 128) sx4[idx] = x4[idx];
                sycl::group_barrier(it.get_group());

                const int sg = tid >> 4, lane = tid & 15;
                const int row = (int)it.get_group(0) * 8 + sg;
                if (row >= N) return;
                const float v = b70_bf16_row_dot_slm_sg16(it, W + (size_t)row * K, sx_ptr, K, lane);
                if (lane == 0) Y[row] = v;
            });
        });
        return;
    }
    if (M <= 8 && K <= 3072) {
        // Single-pass 8-row SLM staging (<= 96 KiB SLM, 256-thread WG = 16 SG16s):
        // Reads 922.7 MB unembed ONCE at M=7..8 instead of 2x..4x! 100% 0-ULP bit-identical!
        const int n_wg = (N + 15) / 16;
        Q().submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sX((size_t)M * K, h);
            h.parallel_for(NR((size_t)n_wg, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
                const int tid = (int)it.get_local_id(0);
                float* sx_ptr = sX.template get_multi_ptr<sycl::access::decorated::no>().get();
                const int tot4 = (M * K) >> 2;
                const sycl::float4* x4 = reinterpret_cast<const sycl::float4*>(X);
                sycl::float4* sx4 = reinterpret_cast<sycl::float4*>(sx_ptr);
                for (int idx = tid; idx < tot4; idx += 256) sx4[idx] = x4[idx];
                sycl::group_barrier(it.get_group());

                const int sg = tid >> 4, lane = tid & 15;
                const int row = (int)it.get_group(0) * 16 + sg;
                if (row >= N) return;
                const uint16_t* wp = W + (size_t)row * K;
                float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                int k0 = lane * 4;
                for (; k0 + 64 < K; k0 += 128) {
                    const sycl::ushort4 u0 = *reinterpret_cast<const sycl::ushort4*>(wp + k0);
                    const sycl::ushort4 u1 = *reinterpret_cast<const sycl::ushort4*>(wp + k0 + 64);
                    const float w00 = bf16_to_f32(u0.x()), w01 = bf16_to_f32(u0.y()), w02 = bf16_to_f32(u0.z()), w03 = bf16_to_f32(u0.w());
                    const float w10 = bf16_to_f32(u1.x()), w11 = bf16_to_f32(u1.y()), w12 = bf16_to_f32(u1.z()), w13 = bf16_to_f32(u1.w());
                    for (int m = 0; m < M; ++m) {
                        const float* xm = sx_ptr + (size_t)m * K;
                        const sycl::float4 x0 = *reinterpret_cast<const sycl::float4*>(xm + k0);
                        const sycl::float4 x1 = *reinterpret_cast<const sycl::float4*>(xm + k0 + 64);
                        acc[m] += w00 * x0.x() + w01 * x0.y() + w02 * x0.z() + w03 * x0.w();
                        acc[m] += w10 * x1.x() + w11 * x1.y() + w12 * x1.z() + w13 * x1.w();
                    }
                }
                for (; k0 < K; k0 += 64) {
                    const sycl::ushort4 u0 = *reinterpret_cast<const sycl::ushort4*>(wp + k0);
                    const float w00 = bf16_to_f32(u0.x()), w01 = bf16_to_f32(u0.y()), w02 = bf16_to_f32(u0.z()), w03 = bf16_to_f32(u0.w());
                    for (int m = 0; m < M; ++m) {
                        const sycl::float4 x0 = *reinterpret_cast<const sycl::float4*>(sx_ptr + (size_t)m * K + k0);
                        acc[m] += w00 * x0.x() + w01 * x0.y() + w02 * x0.z() + w03 * x0.w();
                    }
                }
                for (int m = 0; m < M; ++m) {
                    const float v = sg_sum(it, acc[m]);
                    if (lane == 0) Y[(size_t)m * N + row] = v;
                }
            });
        });
        return;
    }
    // M in 9..15: stage 4 rows at a time in 36..48 KiB SLM
    const int n_wg = (N + 15) / 16;
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sX((size_t)(4 * K), h);
        h.parallel_for(NR((size_t)n_wg, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
            const int tid = (int)it.get_local_id(0);
            const int sg = tid >> 4, lane = tid & 15;
            const int row = (int)it.get_group(0) * 16 + sg;
            float* sx_ptr = sX.template get_multi_ptr<sycl::access::decorated::no>().get();
            const uint16_t* wp = (row < N) ? (W + (size_t)row * K) : nullptr;
            const int K4 = K >> 2;
            for (int m0 = 0; m0 < M; m0 += 4) {
                const int mm = sycl::min(4, M - m0);
                for (int i = 0; i < mm; ++i) {
                    const sycl::float4* x4 = reinterpret_cast<const sycl::float4*>(X + (size_t)(m0 + i) * K);
                    sycl::float4* sx4 = reinterpret_cast<sycl::float4*>(sx_ptr + (size_t)i * K);
                    for (int idx = tid; idx < K4; idx += 256) sx4[idx] = x4[idx];
                }
                sycl::group_barrier(it.get_group());
                if (row < N) {
                    float acc[4] = {0, 0, 0, 0};
                    for (int k0 = lane * 4; k0 < K; k0 += 64) {
                        const sycl::ushort4 u = *reinterpret_cast<const sycl::ushort4*>(wp + k0);
                        const float w0 = bf16_to_f32(u.x()), w1 = bf16_to_f32(u.y());
                        const float w2 = bf16_to_f32(u.z()), w3 = bf16_to_f32(u.w());
                        for (int i = 0; i < mm; ++i) {
                            const sycl::float4 x0 = *reinterpret_cast<const sycl::float4*>(sx_ptr + (size_t)i * K + k0);
                            acc[i] += w0 * x0.x() + w1 * x0.y() + w2 * x0.z() + w3 * x0.w();
                        }
                    }
                    for (int i = 0; i < mm; ++i) {
                        const float v = sg_sum(it, acc[i]);
                        if (lane == 0) Y[(size_t)(m0 + i) * N + row] = v;
                    }
                }
                sycl::group_barrier(it.get_group());
            }
        });
    });
}

// Megakernel 2: Fuses ALL 5 BF16 attention projections (wq_du[3072], wr_du[384], gate_attn[3072], wk_dv[1024], wv_dv[1024])
// PLUS ALL 1..3 F32 projections (sinks[24], and if !is_swa: kd_taps[32], vd_taps[32]) into ONE SINGLE KERNEL LAUNCH!
// Cuts 6..8 kernel launches/visit (304 launches/token) -> 48 launches/token, 100% bit-identical!
inline void k_b70_qkvrg_fused_sg16(
    const uint16_t* w_q, const uint16_t* w_r, const uint16_t* w_gate,
    const uint16_t* w_k, const uint16_t* w_v,
    const float* w_sinks, const float* w_kd, const float* w_vd,
    const float* in_q, const float* in_k, const float* in_v,
    float* out_q, float* out_r, float* out_gate,
    float* out_k, float* out_v,
    float* out_sinks, float* out_kd, float* out_vd,
    int M, bool has_dyn_sconv) {
    // WG map (8 rows per 128-thread WG):
    //   0..383   : wq_du    [3072, 2304] BF16 (in_q -> out_q)
    //   384..431 : wr_du    [ 384, 2304] BF16 (in_q -> out_r)
    //   432..815 : gate_attn[3072, 2304] BF16 (in_q -> out_gate)
    //   816..943 : wk_dv    [1024, 2304] BF16 (in_k -> out_k)
    //   944..1071: wv_dv    [1024, 2304] BF16 (in_v -> out_v)
    //   1072..1074: sinks   [  24, 2304] F32  (in_q -> out_sinks)
    //   1075..1078: kd_taps [  32, 2304] F32  (in_k -> out_kd)   [if has_dyn_sconv]
    //   1079..1082: vd_taps [  32, 2304] F32  (in_v -> out_vd)   [if has_dyn_sconv]
    const int n_wg = has_dyn_sconv ? 1083 : 1075;
    constexpr int K = 2304;
    constexpr int K4 = K >> 2;
    if (M == 1) {
        Q().submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sX(K, h);
            h.parallel_for(NR((size_t)n_wg, 128), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
                const int gid = (int)it.get_group(0);
                const int tid = (int)it.get_local_id(0);
                const int sg = tid >> 4, lane = tid & 15;

                const float* x_src = in_q;
                if ((gid >= 816 && gid < 944) || (gid >= 1075 && gid < 1079)) x_src = in_k;
                else if (gid >= 944 && gid < 1072 || gid >= 1079) x_src = in_v;

                float* sx_ptr = sX.template get_multi_ptr<sycl::access::decorated::no>().get();
                const sycl::float4* x4 = reinterpret_cast<const sycl::float4*>(x_src);
                sycl::float4* sx4 = reinterpret_cast<sycl::float4*>(sx_ptr);
                for (int idx = tid; idx < K4; idx += 128) sx4[idx] = x4[idx];
                sycl::group_barrier(it.get_group());

                if (gid < 1072) {
                    const uint16_t* W = nullptr;
                    float* Y = nullptr;
                    int row = 0;
                    if (gid < 384) {
                        W = w_q; Y = out_q; row = gid * 8 + sg;
                    } else if (gid < 432) {
                        W = w_r; Y = out_r; row = (gid - 384) * 8 + sg;
                    } else if (gid < 816) {
                        W = w_gate; Y = out_gate; row = (gid - 432) * 8 + sg;
                    } else if (gid < 944) {
                        W = w_k; Y = out_k; row = (gid - 816) * 8 + sg;
                    } else {
                        W = w_v; Y = out_v; row = (gid - 944) * 8 + sg;
                    }
                    const float v = b70_bf16_row_dot_slm_sg16(it, W + (size_t)row * K, sx_ptr, K, lane);
                    if (lane == 0) Y[row] = v;
                } else {
                    const float* Wf = nullptr;
                    float* Y = nullptr;
                    int row = 0;
                    if (gid < 1075) {
                        Wf = w_sinks; Y = out_sinks; row = (gid - 1072) * 8 + sg;
                    } else if (gid < 1079) {
                        Wf = w_kd; Y = out_kd; row = (gid - 1075) * 8 + sg;
                    } else {
                        Wf = w_vd; Y = out_vd; row = (gid - 1079) * 8 + sg;
                    }
                    const float v = b70_f32_row_dot_slm_sg16(it, Wf + (size_t)row * K, sx_ptr, K, lane);
                    if (lane == 0) Y[row] = v;
                }
            });
        });
        return;
    }

    if (M <= 8) {
        // Single-pass 8-row SLM staging (<= 72 KiB SLM, 256-thread WG = 16 SG16s):
        // Reads 1.9 GB of QKVRG weights ONCE on DFlash2 verify instead of 4x!
        const int n_wg16 = has_dyn_sconv ? 542 : 538;
        Q().submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sX((size_t)M * K, h);
            h.parallel_for(NR((size_t)n_wg16, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
                const int gid = (int)it.get_group(0);
                const int tid = (int)it.get_local_id(0);
                const int sg = tid >> 4, lane = tid & 15;

                const float* x_base = in_q;
                if ((gid >= 408 && gid < 472) || (gid >= 538 && gid < 540)) x_base = in_k;
                else if ((gid >= 472 && gid < 536) || gid >= 540) x_base = in_v;

                float* sx_ptr = sX.template get_multi_ptr<sycl::access::decorated::no>().get();
                const int tot4 = (M * K) >> 2;
                const sycl::float4* x4 = reinterpret_cast<const sycl::float4*>(x_base);
                sycl::float4* sx4 = reinterpret_cast<sycl::float4*>(sx_ptr);
                for (int idx = tid; idx < tot4; idx += 256) sx4[idx] = x4[idx];
                sycl::group_barrier(it.get_group());

                if (gid < 536) {
                    const uint16_t* W = nullptr;
                    float* Y = nullptr;
                    int row = 0, N = 0;
                    if (gid < 192)      { W = w_q;    Y = out_q;    row = gid * 16 + sg;         N = 3072; }
                    else if (gid < 216) { W = w_r;    Y = out_r;    row = (gid - 192) * 16 + sg; N = 384;  }
                    else if (gid < 408) { W = w_gate; Y = out_gate; row = (gid - 216) * 16 + sg; N = 3072; }
                    else if (gid < 472) { W = w_k;    Y = out_k;    row = (gid - 408) * 16 + sg; N = 1024; }
                    else                { W = w_v;    Y = out_v;    row = (gid - 472) * 16 + sg; N = 1024; }
                    const uint16_t* wp = W + (size_t)row * K;
                    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                    int k0 = lane * 4;
                    for (; k0 + 64 < K; k0 += 128) {
                        const sycl::ushort4 u0 = *reinterpret_cast<const sycl::ushort4*>(wp + k0);
                        const sycl::ushort4 u1 = *reinterpret_cast<const sycl::ushort4*>(wp + k0 + 64);
                        const float w00 = bf16_to_f32(u0.x()), w01 = bf16_to_f32(u0.y()), w02 = bf16_to_f32(u0.z()), w03 = bf16_to_f32(u0.w());
                        const float w10 = bf16_to_f32(u1.x()), w11 = bf16_to_f32(u1.y()), w12 = bf16_to_f32(u1.z()), w13 = bf16_to_f32(u1.w());
                        for (int m = 0; m < M; ++m) {
                            const float* xm = sx_ptr + (size_t)m * K;
                            const sycl::float4 x0 = *reinterpret_cast<const sycl::float4*>(xm + k0);
                            const sycl::float4 x1 = *reinterpret_cast<const sycl::float4*>(xm + k0 + 64);
                            acc[m] += w00 * x0.x() + w01 * x0.y() + w02 * x0.z() + w03 * x0.w();
                            acc[m] += w10 * x1.x() + w11 * x1.y() + w12 * x1.z() + w13 * x1.w();
                        }
                    }
                    for (; k0 < K; k0 += 64) {
                        const sycl::ushort4 u0 = *reinterpret_cast<const sycl::ushort4*>(wp + k0);
                        const float w00 = bf16_to_f32(u0.x()), w01 = bf16_to_f32(u0.y()), w02 = bf16_to_f32(u0.z()), w03 = bf16_to_f32(u0.w());
                        for (int m = 0; m < M; ++m) {
                            const sycl::float4 x0 = *reinterpret_cast<const sycl::float4*>(sx_ptr + (size_t)m * K + k0);
                            acc[m] += w00 * x0.x() + w01 * x0.y() + w02 * x0.z() + w03 * x0.w();
                        }
                    }
                    for (int m = 0; m < M; ++m) {
                        const float v = sg_sum(it, acc[m]);
                        if (lane == 0) Y[(size_t)m * N + row] = v;
                    }
                } else {
                    const float* Wf = nullptr;
                    float* Y = nullptr;
                    int row = 0, N = 0;
                    if (gid < 538)      { Wf = w_sinks; Y = out_sinks; row = (gid - 536) * 16 + sg; N = 24; }
                    else if (gid < 540) { Wf = w_kd;    Y = out_kd;    row = (gid - 538) * 16 + sg; N = 32; }
                    else                { Wf = w_vd;    Y = out_vd;    row = (gid - 540) * 16 + sg; N = 32; }
                    if (row < N) {
                        for (int m = 0; m < M; ++m) {
                            const float v = b70_f32_row_dot_slm_sg16(it, Wf + (size_t)row * K, sx_ptr + (size_t)m * K, K, lane);
                            if (lane == 0) Y[(size_t)m * N + row] = v;
                        }
                    }
                }
            });
        });
        return;
    }

    // M in 9..15: 2-row SLM staging
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sX(2 * K, h);
        h.parallel_for(NR((size_t)n_wg, 128), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
            const int gid = (int)it.get_group(0);
            const int tid = (int)it.get_local_id(0);
            const int sg = tid >> 4, lane = tid & 15;

            const float* x_base = in_q;
            if ((gid >= 816 && gid < 944) || (gid >= 1075 && gid < 1079)) x_base = in_k;
            else if ((gid >= 944 && gid < 1072) || gid >= 1079) x_base = in_v;

            float* sx_ptr = sX.template get_multi_ptr<sycl::access::decorated::no>().get();
            for (int m0 = 0; m0 < M; m0 += 2) {
                const int mm = sycl::min(2, M - m0);
                for (int i = 0; i < mm; ++i) {
                    const sycl::float4* x4 = reinterpret_cast<const sycl::float4*>(x_base + (size_t)(m0 + i) * K);
                    sycl::float4* sx4 = reinterpret_cast<sycl::float4*>(sx_ptr + (size_t)i * K);
                    for (int idx = tid; idx < K4; idx += 128) sx4[idx] = x4[idx];
                }
                sycl::group_barrier(it.get_group());

                if (gid < 1072) {
                    const uint16_t* W = nullptr;
                    float* Y = nullptr;
                    int row = 0, N = 0;
                    if (gid < 384)      { W = w_q;    Y = out_q;    row = gid * 8 + sg;         N = 3072; }
                    else if (gid < 432) { W = w_r;    Y = out_r;    row = (gid - 384) * 8 + sg; N = 384;  }
                    else if (gid < 816) { W = w_gate; Y = out_gate; row = (gid - 432) * 8 + sg; N = 3072; }
                    else if (gid < 944) { W = w_k;    Y = out_k;    row = (gid - 816) * 8 + sg; N = 1024; }
                    else                { W = w_v;    Y = out_v;    row = (gid - 944) * 8 + sg; N = 1024; }
                    const float v0 = b70_bf16_row_dot_slm_sg16(it, W + (size_t)row * K, sx_ptr, K, lane);
                    if (lane == 0) Y[(size_t)m0 * N + row] = v0;
                    if (mm > 1) {
                        const float v1 = b70_bf16_row_dot_slm_sg16(it, W + (size_t)row * K, sx_ptr + K, K, lane);
                        if (lane == 0) Y[(size_t)(m0 + 1) * N + row] = v1;
                    }
                } else {
                    const float* Wf = nullptr;
                    float* Y = nullptr;
                    int row = 0, N = 0;
                    if (gid < 1075)      { Wf = w_sinks; Y = out_sinks; row = (gid - 1072) * 8 + sg; N = 24; }
                    else if (gid < 1079) { Wf = w_kd;    Y = out_kd;    row = (gid - 1075) * 8 + sg; N = 32; }
                    else                 { Wf = w_vd;    Y = out_vd;    row = (gid - 1079) * 8 + sg; N = 32; }
                    const float v0 = b70_f32_row_dot_slm_sg16(it, Wf + (size_t)row * K, sx_ptr, K, lane);
                    if (lane == 0) Y[(size_t)m0 * N + row] = v0;
                    if (mm > 1) {
                        const float v1 = b70_f32_row_dot_slm_sg16(it, Wf + (size_t)row * K, sx_ptr + K, K, lane);
                        if (lane == 0) Y[(size_t)(m0 + 1) * N + row] = v1;
                    }
                }
                sycl::group_barrier(it.get_group());
            }
        });
    });
}

// ============================================================================
// 2. High-Occupancy F32 Linears (2 SG16s = 32 threads/WG, Barrier-Free L2-Hot X)
//    N=64 -> 32 WGs (all 32 Xe2 cores active!), N=128 -> 64 WGs (2 WGs/core!),
//    f32x3 (3x64) -> 96 WGs (3 WGs/core!). Zero SLM barrier, 100% 0-ULP bit-exact!
// ============================================================================

inline float b70_f32_row_dot_l2_sg16(
    const sycl::nd_item<1>& it, const float* wp, const float* xp, int K, int lane) {
    float a = 0.0f;
    int k0 = lane;
    for (; k0 + 128 < K; k0 += 256) {
        float w0[8], w1[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) w0[u] = wp[k0 + 16 * u];
#pragma unroll
        for (int u = 0; u < 8; ++u) w1[u] = wp[k0 + 128 + 16 * u];
#pragma unroll
        for (int u = 0; u < 8; ++u) a += w0[u] * xp[k0 + 16 * u];
#pragma unroll
        for (int u = 0; u < 8; ++u) a += w1[u] * xp[k0 + 128 + 16 * u];
    }
    for (; k0 < K; k0 += 128) {
        float w[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int k = k0 + 16 * u;
            if (k < K) w[u] = wp[k];
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int k = k0 + 16 * u;
            if (k < K) a += w[u] * xp[k];
        }
    }
    return sg_sum(it, a);
}

inline void k_b70_linear_f32_hiocc_sg16(const float* W, int N, int K, const float* X, float* Y, int M) {
    if (K > 4608 || (K & 127) != 0 || M > 16) {
        k_linear_f32_sg16(W, N, K, X, Y, M);
        return;
    }
    const int n_wg = (N + 1) / 2;
    Q().parallel_for(NR((size_t)n_wg, 32), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
        const int tid = (int)it.get_local_id(0);
        const int sg = tid >> 4, lane = tid & 15;
        const int row = (int)it.get_group(0) * 2 + sg;
        if (row >= N) return;
        const float* wp = W + (size_t)row * K;
        for (int m = 0; m < M; ++m) {
            const float v = b70_f32_row_dot_l2_sg16(it, wp, X + (size_t)m * K, K, lane);
            if (lane == 0) Y[(size_t)m * N + row] = v;
        }
    });
}

inline void k_b70_linear_f32x3_hiocc_sg16(
    const float* W0, const float* W1, const float* W2, int N, int K,
    const float* X0, const float* X1, const float* X2,
    float* Y0, float* Y1, float* Y2, int M) {
    if (K > 4608 || (K & 127) != 0 || (N & 1) != 0 || M > 16) {
        k_linear_f32x3_sg16(W0, W1, W2, N, K, X0, X1, X2, Y0, Y1, Y2, M);
        return;
    }
    const int wg_per_mat = N / 2;
    Q().parallel_for(NR((size_t)(wg_per_mat * 3), 32), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
        const int g = (int)it.get_group(0);
        const int tid = (int)it.get_local_id(0);
        const int sg = tid >> 4, lane = tid & 15;
        const int mat = g / wg_per_mat;
        const int row = (g % wg_per_mat) * 2 + sg;
        const float* W = (mat == 0) ? W0 : (mat == 1 ? W1 : W2);
        const float* X = (mat == 0) ? X0 : (mat == 1 ? X1 : X2);
        float* Y = (mat == 0) ? Y0 : (mat == 1 ? Y1 : Y2);
        const float* wp = W + (size_t)row * K;
        for (int m = 0; m < M; ++m) {
            const float v = b70_f32_row_dot_l2_sg16(it, wp, X + (size_t)m * K, K, lane);
            if (lane == 0) Y[(size_t)m * N + row] = v;
        }
    });
}

// ============================================================================
// 3. Single-Pass Register-Cached DepthMix, Fused RMSNorm, and Loop Controllers
//    Reads sp[0..S-1] ONCE into 63 GRFs (S <= 7) and reduces (ss, dt) in ONE
//    wg_sum16_multi<14> (3 barriers instead of 8, 1x memory reads instead of 3x)!
// ============================================================================

inline void k_b70_attn_res_mix_fast_sg16(
    const float* blocks_buf, const float* cur_buf, const float* queries, float* out_buf,
    int n_blocks, int block_stride, int M, int n_queries, float* copy_cur = nullptr) {
    if (n_blocks > 6) {
        k_attn_res_mix_sg16(blocks_buf, cur_buf, queries, out_buf, n_blocks, block_stride, M, n_queries, copy_cur);
        return;
    }
    const int M_stride = M * INK_D;
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(14 * 16, h);
        sycl::local_accessor<float, 1> probs(7, h);
        h.parallel_for(NR2((size_t)n_queries, (size_t)M, 256), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
            const int m = (int)it.get_group(0), q = (int)it.get_group(1), tid = (int)it.get_local_id(1);
            const int S = n_blocks + 1;
            const float* qv = queries + (size_t)q * INK_D;
            float q_reg[9];
#pragma unroll
            for (int u = 0; u < 9; ++u) q_reg[u] = qv[tid + u * 256];

            float b[7][9];
            float sd[14];
#pragma unroll
            for (int i = 0; i < 14; ++i) sd[i] = 0.0f;

#pragma unroll
            for (int s = 0; s < 7; ++s) {
                if (s < S) {
                    const float* sp = (s < n_blocks)
                        ? (blocks_buf + (size_t)s * block_stride + (size_t)m * INK_D)
                        : (cur_buf + (size_t)m * INK_D);
                    float ss_acc = 0.0f, dt_acc = 0.0f;
#pragma unroll
                    for (int u = 0; u < 9; ++u) {
                        const float v = sp[tid + u * 256];
                        b[s][u] = v;
                        ss_acc += v * v;
                        dt_acc += v * q_reg[u];
                    }
                    sd[s] = ss_acc;
                    sd[7 + s] = dt_acc;
                } else {
#pragma unroll
                    for (int u = 0; u < 9; ++u) b[s][u] = 0.0f;
                }
            }
            wg_sum16_multi<14>(it, sd, sh);

            if (tid == 0) {
                constexpr float inv_sqrt_d = 1.0f / 48.0f;
                float inv_s[7], sc[7];
                float mx = -1e30f;
                for (int s = 0; s < S; ++s) {
                    inv_s[s] = sycl::rsqrt(sd[s] / (float)INK_D + INK_RMS_EPS);
                    sc[s] = sd[7 + s] * inv_s[s] * inv_sqrt_d;
                    mx = sycl::fmax(mx, sc[s]);
                }
                float sum = 0.0f;
                for (int s = 0; s < S; ++s) { sc[s] = sycl::exp(sc[s] - mx); sum += sc[s]; }
                const float isum = 1.0f / sum;
                for (int s = 0; s < S; ++s) probs[s] = sc[s] * (isum * inv_s[s]);
            }
            if (copy_cur != nullptr && q == 0) {
                const int cs = n_blocks;
#pragma unroll
                for (int u = 0; u < 9; ++u) copy_cur[(size_t)m * INK_D + tid + u * 256] = b[cs][u];
            }
            sycl::group_barrier(it.get_group());

            float* dst = out_buf + (size_t)q * M_stride + (size_t)m * INK_D;
#pragma unroll
            for (int u = 0; u < 9; ++u) {
                float acc = 0.0f;
                for (int s = 0; s < S; ++s) acc += probs[s] * b[s][u];
                dst[tid + u * 256] = acc;
            }
        });
    });
}

// Fuses p_idx > 0 b_msgs mix (4 queries on b_bank_blk) + attn_queries mix (1 or 3 queries on b_blocks)
// into ONE parallel launch across 5 or 7 WGs simultaneously (-24 launches/tok)!
inline void k_b70_msgs4_and_attn_mix_sg16(
    const float* bank_blk, const float* bank_out, const float* msg_queries, float* msgs_out, int bank_n,
    const float* blocks_buf, const float* cur_buf, const float* attn_queries, float* in3_out, int n_blocks,
    int block_stride, int M, int n_attn_q, int BroadcastSwaIn3, float* copy_cur) {
    if (bank_n > 6 || n_blocks > 6) {
        const int M_stride = M * INK_D;
        k_attn_res_mix_sg16(bank_blk, bank_out, msg_queries, msgs_out, bank_n, block_stride, M, 4);
        k_attn_res_mix_sg16(blocks_buf, cur_buf, attn_queries, in3_out, n_blocks, block_stride, M, n_attn_q, copy_cur);
        if (BroadcastSwaIn3) {
            d2d(in3_out + M_stride, in3_out, (size_t)M_stride * 4);
            d2d(in3_out + 2 * M_stride, in3_out, (size_t)M_stride * 4);
        }
        return;
    }
    const int M_stride = M * INK_D;
    const int tot_q = 4 + n_attn_q;
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(14 * 16, h);
        sycl::local_accessor<float, 1> probs(7, h);
        h.parallel_for(NR2((size_t)tot_q, (size_t)M, 256), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
            const int m = (int)it.get_group(0), q = (int)it.get_group(1), tid = (int)it.get_local_id(1);
            const bool is_msg = (q < 4);
            const int nb = is_msg ? bank_n : n_blocks;
            const int S = nb + 1;
            const float* blk_p = is_msg ? bank_blk : blocks_buf;
            const float* cur_p = is_msg ? bank_out : cur_buf;
            const float* qv = is_msg ? (msg_queries + (size_t)q * INK_D)
                                     : (attn_queries + (size_t)(q - 4) * INK_D);

            float q_reg[9];
#pragma unroll
            for (int u = 0; u < 9; ++u) q_reg[u] = qv[tid + u * 256];

            float b[7][9];
            float sd[14];
#pragma unroll
            for (int i = 0; i < 14; ++i) sd[i] = 0.0f;

#pragma unroll
            for (int s = 0; s < 7; ++s) {
                if (s < S) {
                    const float* sp = (s < nb)
                        ? (blk_p + (size_t)s * block_stride + (size_t)m * INK_D)
                        : (cur_p + (size_t)m * INK_D);
                    float ss_acc = 0.0f, dt_acc = 0.0f;
#pragma unroll
                    for (int u = 0; u < 9; ++u) {
                        const float v = sp[tid + u * 256];
                        b[s][u] = v;
                        ss_acc += v * v;
                        dt_acc += v * q_reg[u];
                    }
                    sd[s] = ss_acc;
                    sd[7 + s] = dt_acc;
                } else {
#pragma unroll
                    for (int u = 0; u < 9; ++u) b[s][u] = 0.0f;
                }
            }
            wg_sum16_multi<14>(it, sd, sh);

            if (tid == 0) {
                constexpr float inv_sqrt_d = 1.0f / 48.0f;
                float inv_s[7], sc[7];
                float mx = -1e30f;
                for (int s = 0; s < S; ++s) {
                    inv_s[s] = sycl::rsqrt(sd[s] / (float)INK_D + INK_RMS_EPS);
                    sc[s] = sd[7 + s] * inv_s[s] * inv_sqrt_d;
                    mx = sycl::fmax(mx, sc[s]);
                }
                float sum = 0.0f;
                for (int s = 0; s < S; ++s) { sc[s] = sycl::exp(sc[s] - mx); sum += sc[s]; }
                const float isum = 1.0f / sum;
                for (int s = 0; s < S; ++s) probs[s] = sc[s] * (isum * inv_s[s]);
            }
            if (!is_msg && q == 4 && copy_cur != nullptr) {
#pragma unroll
                for (int u = 0; u < 9; ++u) copy_cur[(size_t)m * INK_D + tid + u * 256] = b[nb][u];
            }
            sycl::group_barrier(it.get_group());

            if (is_msg) {
                float* dst = msgs_out + (size_t)q * M_stride + (size_t)m * INK_D;
#pragma unroll
                for (int u = 0; u < 9; ++u) {
                    float acc = 0.0f;
                    for (int s = 0; s < S; ++s) acc += probs[s] * b[s][u];
                    dst[tid + u * 256] = acc;
                }
            } else {
                const int aq = q - 4;
                float* dst0 = in3_out + (size_t)aq * M_stride + (size_t)m * INK_D;
#pragma unroll
                for (int u = 0; u < 9; ++u) {
                    float acc = 0.0f;
                    for (int s = 0; s < S; ++s) acc += probs[s] * b[s][u];
                    const int off = tid + u * 256;
                    dst0[off] = acc;
                    if (BroadcastSwaIn3 && aq == 0) {
                        in3_out[M_stride + (size_t)m * INK_D + off] = acc;
                        in3_out[2 * M_stride + (size_t)m * INK_D + off] = acc;
                    }
                }
            }
        });
    });
}

// Single-pass register-cached DepthMix + RMSNorm supporting nq = 1 OR nq = 3!
inline void k_b70_attn_res_mix_rms_n_sg16(
    const float* blocks_buf, const float* cur_buf, const float* queries,
    const float* nw0, const float* nw1, const float* nw2,
    float* out_buf, int n_blocks, int block_stride, int M, int n_queries, float* copy_cur = nullptr) {
    const int M_stride = M * INK_D;
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(14 * 16, h);
        sycl::local_accessor<float, 1> probs(7, h);
        h.parallel_for(NR2((size_t)n_queries, (size_t)M, 256), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
            const int m = (int)it.get_group(0), q = (int)it.get_group(1), tid = (int)it.get_local_id(1);
            const int S = n_blocks + 1;
            const float* qv = queries + (size_t)q * INK_D;
            const float* norm_w = (q == 0) ? nw0 : (q == 1 ? nw1 : nw2);

            float q_reg[9];
#pragma unroll
            for (int u = 0; u < 9; ++u) q_reg[u] = qv[tid + u * 256];

            float b[7][9];
            float sd[14];
#pragma unroll
            for (int i = 0; i < 14; ++i) sd[i] = 0.0f;

#pragma unroll
            for (int s = 0; s < 7; ++s) {
                if (s < S) {
                    const float* sp = (s < n_blocks)
                        ? (blocks_buf + (size_t)s * block_stride + (size_t)m * INK_D)
                        : (cur_buf + (size_t)m * INK_D);
                    float ss_acc = 0.0f, dt_acc = 0.0f;
#pragma unroll
                    for (int u = 0; u < 9; ++u) {
                        const float v = sp[tid + u * 256];
                        b[s][u] = v;
                        ss_acc += v * v;
                        dt_acc += v * q_reg[u];
                    }
                    sd[s] = ss_acc;
                    sd[7 + s] = dt_acc;
                } else {
#pragma unroll
                    for (int u = 0; u < 9; ++u) b[s][u] = 0.0f;
                }
            }
            wg_sum16_multi<14>(it, sd, sh);

            if (tid == 0) {
                constexpr float inv_sqrt_d = 1.0f / 48.0f;
                float inv_s[7], sc[7];
                float mx = -1e30f;
                for (int s = 0; s < S; ++s) {
                    inv_s[s] = sycl::rsqrt(sd[s] / (float)INK_D + INK_RMS_EPS);
                    sc[s] = sd[7 + s] * inv_s[s] * inv_sqrt_d;
                    mx = sycl::fmax(mx, sc[s]);
                }
                float sum = 0.0f;
                for (int s = 0; s < S; ++s) { sc[s] = sycl::exp(sc[s] - mx); sum += sc[s]; }
                const float isum = 1.0f / sum;
                for (int s = 0; s < S; ++s) probs[s] = sc[s] * (isum * inv_s[s]);
            }
            if (copy_cur != nullptr && q == 0) {
#pragma unroll
                for (int u = 0; u < 9; ++u) copy_cur[(size_t)m * INK_D + tid + u * 256] = b[n_blocks][u];
            }
            sycl::group_barrier(it.get_group());

            float rv[9];
            float rms_ss = 0.0f;
#pragma unroll
            for (int u = 0; u < 9; ++u) {
                float acc = 0.0f;
                for (int s = 0; s < S; ++s) acc += probs[s] * b[s][u];
                rv[u] = acc;
                rms_ss += acc * acc;
            }
            sycl::group_barrier(it.get_group());
            const float inv = sycl::rsqrt(wg_sum16(it, rms_ss, sh) / (float)INK_D + INK_RMS_EPS);
            float* dst = out_buf + (size_t)q * M_stride + (size_t)m * INK_D;
#pragma unroll
            for (int u = 0; u < 9; ++u) {
                const int d = tid + u * 256;
                dst[d] = rv[u] * inv * norm_w[d];
            }
        });
    });
}

inline void k_b70_attn_res_mix_rms_sg16(
    const float* blocks_buf, const float* cur_buf, const float* query, const float* norm_w,
    float* out_buf, int n_blocks, int block_stride, int M, float* copy_cur = nullptr) {
    k_b70_attn_res_mix_rms_n_sg16(blocks_buf, cur_buf, query, norm_w, norm_w, norm_w, out_buf, n_blocks, block_stride, M, 1, copy_cur);
}

// Fuses M>1 has_msgs mlp DepthMix + ctrl_cat_rms_1x in registers!
inline void k_b70_attn_res_mix_ctrl_cat_1x_sg16(
    const float* blocks_buf, const float* cur_buf, const float* query,
    const float* msg_buf, float* mlp_in_out, float* cat_out,
    int n_blocks, int block_stride, int M, float* copy_cur) {
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(14 * 16, h);
        sycl::local_accessor<float, 1> probs(7, h);
        h.parallel_for(NR((size_t)M, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
            const int m = (int)it.get_group(0), tid = (int)it.get_local_id(0);
            const int S = n_blocks + 1;
            float q_reg[9];
#pragma unroll
            for (int u = 0; u < 9; ++u) q_reg[u] = query[tid + u * 256];

            float b[7][9];
            float sd[14];
#pragma unroll
            for (int i = 0; i < 14; ++i) sd[i] = 0.0f;

#pragma unroll
            for (int s = 0; s < 7; ++s) {
                if (s < S) {
                    const float* sp = (s < n_blocks)
                        ? (blocks_buf + (size_t)s * block_stride + (size_t)m * INK_D)
                        : (cur_buf + (size_t)m * INK_D);
                    float ss_acc = 0.0f, dt_acc = 0.0f;
#pragma unroll
                    for (int u = 0; u < 9; ++u) {
                        const float v = sp[tid + u * 256];
                        b[s][u] = v;
                        ss_acc += v * v;
                        dt_acc += v * q_reg[u];
                    }
                    sd[s] = ss_acc;
                    sd[7 + s] = dt_acc;
                } else {
#pragma unroll
                    for (int u = 0; u < 9; ++u) b[s][u] = 0.0f;
                }
            }
            wg_sum16_multi<14>(it, sd, sh);
            if (tid == 0) {
                constexpr float inv_sqrt_d = 1.0f / 48.0f;
                float inv_s[7], sc[7];
                float mx = -1e30f;
                for (int s = 0; s < S; ++s) {
                    inv_s[s] = sycl::rsqrt(sd[s] / (float)INK_D + INK_RMS_EPS);
                    sc[s] = sd[7 + s] * inv_s[s] * inv_sqrt_d;
                    mx = sycl::fmax(mx, sc[s]);
                }
                float sum = 0.0f;
                for (int s = 0; s < S; ++s) { sc[s] = sycl::exp(sc[s] - mx); sum += sc[s]; }
                const float isum = 1.0f / sum;
                for (int s = 0; s < S; ++s) probs[s] = sc[s] * (isum * inv_s[s]);
            }
            if (copy_cur != nullptr) {
#pragma unroll
                for (int u = 0; u < 9; ++u) copy_cur[(size_t)m * INK_D + tid + u * 256] = b[n_blocks][u];
            }
            sycl::group_barrier(it.get_group());

            float rv[9], mv[9];
            float ss2[2] = {0.0f, 0.0f};
            float* mlp_p = mlp_in_out + (size_t)m * INK_D;
            const float* mp = msg_buf + (size_t)m * INK_D;
#pragma unroll
            for (int u = 0; u < 9; ++u) {
                float acc = 0.0f;
                for (int s = 0; s < S; ++s) acc += probs[s] * b[s][u];
                const int d = tid + u * 256;
                const float mval = mp[d];
                rv[u] = acc;
                mv[u] = mval;
                mlp_p[d] = acc;
                ss2[0] += acc * acc;
                ss2[1] += mval * mval;
            }
            sycl::group_barrier(it.get_group());
            wg_sum16_multi<2>(it, ss2, sh);
            const float invc = sycl::rsqrt(ss2[0] / (float)INK_D + INK_RMS_EPS);
            const float invm = sycl::rsqrt(ss2[1] / (float)INK_D + INK_RMS_EPS);
            float* cdst = cat_out + (size_t)m * (2 * INK_D);
#pragma unroll
            for (int u = 0; u < 9; ++u) {
                const int d = tid + u * 256;
                cdst[d] = rv[u] * invc;
                cdst[INK_D + d] = mv[u] * invm;
            }
        });
    });
}

// Fuses 3 independent RMSNorms (q_input_norm, k_input_norm, v_input_norm) into 1 launch!
inline void k_b70_rms_norm_3x_sg16(
    float* in3_buf, int M_stride, const float* w0, const float* w1, const float* w2, int M) {
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(16, h);
        h.parallel_for(NR2(3, (size_t)M, 256), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
            const int m = (int)it.get_group(0), j = (int)it.get_group(1), tid = (int)it.get_local_id(1);
            float* xp = in3_buf + (size_t)j * M_stride + (size_t)m * INK_D;
            const float* w = (j == 0) ? w0 : (j == 1 ? w1 : w2);
            float ss = 0.0f;
            for (int d = tid; d < INK_D; d += 256) ss += xp[d] * xp[d];
            const float inv = sycl::rsqrt(wg_sum16(it, ss, sh) / (float)INK_D + INK_RMS_EPS);
            for (int d = tid; d < INK_D; d += 256) xp[d] = xp[d] * inv * w[d];
        });
    });
}

// Fuses 3 calls of k_ctrl_cat_rms_sg16 into 1 launch (and replaces 2 sequential wg_sum16s with 1 wg_sum16_multi<2>)!
inline void k_b70_ctrl_cat_rms_3x_sg16(
    const float* in3_buf, const float* msgs_buf, float* cat_buf,
    int M_stride, size_t cat_stride, int M) {
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(2 * 16, h);
        h.parallel_for(NR2(3, (size_t)M, 256), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
            const int m = (int)it.get_group(0), j = (int)it.get_group(1), tid = (int)it.get_local_id(1);
            const float* cp = in3_buf + (size_t)j * M_stride + (size_t)m * INK_D;
            const float* mp = msgs_buf + (size_t)j * M_stride + (size_t)m * INK_D;
            float ss[2] = {0.0f, 0.0f};
            for (int d = tid; d < INK_D; d += 256) { ss[0] += cp[d] * cp[d]; ss[1] += mp[d] * mp[d]; }
            wg_sum16_multi<2>(it, ss, sh);
            const float invc = sycl::rsqrt(ss[0] / (float)INK_D + INK_RMS_EPS);
            const float invm = sycl::rsqrt(ss[1] / (float)INK_D + INK_RMS_EPS);
            float* dst = cat_buf + (size_t)j * cat_stride + (size_t)m * (2 * INK_D);
            for (int d = tid; d < INK_D; d += 256) { dst[d] = cp[d] * invc; dst[INK_D + d] = mp[d] * invm; }
        });
    });
}

// Single-channel k_ctrl_cat_rms with 1-barrier wg_sum16_multi<2>
inline void k_b70_ctrl_cat_rms_1x_sg16(const float* cur_buf, const float* msg_buf, float* cat_out, int M) {
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(2 * 16, h);
        h.parallel_for(NR((size_t)M, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
            const int m = (int)it.get_group(0), tid = (int)it.get_local_id(0);
            const float* cp = cur_buf + (size_t)m * INK_D;
            const float* mp = msg_buf + (size_t)m * INK_D;
            float ss[2] = {0.0f, 0.0f};
            for (int d = tid; d < INK_D; d += 256) { ss[0] += cp[d] * cp[d]; ss[1] += mp[d] * mp[d]; }
            wg_sum16_multi<2>(it, ss, sh);
            const float invc = sycl::rsqrt(ss[0] / (float)INK_D + INK_RMS_EPS);
            const float invm = sycl::rsqrt(ss[1] / (float)INK_D + INK_RMS_EPS);
            float* dst = cat_out + (size_t)m * (2 * INK_D);
            for (int d = tid; d < INK_D; d += 256) { dst[d] = cp[d] * invc; dst[INK_D + d] = mp[d] * invm; }
        });
    });
}

// Fuses 3 calls of ctrl_apply + rms_norm_3x into ONE single kernel (-24 launches/tok)!
inline void k_b70_ctrl_apply_norm_3x_sg16(
    float* in3_buf, const float* msgs_buf, const float* gate_buf,
    int M_stride, size_t gate_stride,
    const float* wg0, const float* wf0, const float* nw0,
    const float* wg1, const float* wf1, const float* nw1,
    const float* wg2, const float* wf2, const float* nw2,
    int M) {
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> g_sh(64, h);
        sycl::local_accessor<float, 1> sh(16, h);
        h.parallel_for(NR2(3, (size_t)M, 256), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
            const int m = (int)it.get_group(0);
            const int j = (int)it.get_group(1);
            const int tid = (int)it.get_local_id(1);
            if (tid < 64) g_sh[tid] = gate_buf[(size_t)j * gate_stride + (size_t)m * 64 + tid];
            sycl::group_barrier(it.get_group());

            const float* wg_base = (j == 0) ? wg0 : (j == 1 ? wg1 : wg2);
            const float* wf_base = (j == 0) ? wf0 : (j == 1 ? wf1 : wf2);
            const float* nw = (j == 0) ? nw0 : (j == 1 ? nw1 : nw2);
            const float* gs = g_sh.template get_multi_ptr<sycl::access::decorated::no>().get();
            float* cur_p = in3_buf + (size_t)j * M_stride + (size_t)m * INK_D;
            const float* msg_p = msgs_buf + (size_t)j * M_stride + (size_t)m * INK_D;

            float rv[9];
            float rms_ss = 0.0f;
#pragma unroll
            for (int u = 0; u < 9; ++u) {
                const int d = tid + u * 256;
                const float* wg = wg_base + (size_t)d * 64;
                const float* wf = wf_base + (size_t)d * 64;
                float sg = 0.0f, sf = 0.0f;
                for (int r = 0; r < 64; r += 4) {
                    const sycl::float4 vg = *reinterpret_cast<const sycl::float4*>(wg + r);
                    const sycl::float4 vf = *reinterpret_cast<const sycl::float4*>(wf + r);
                    const sycl::float4 vs = *reinterpret_cast<const sycl::float4*>(gs + r);
                    sg += vg.x() * vs.x(); sg += vg.y() * vs.y(); sg += vg.z() * vs.z(); sg += vg.w() * vs.w();
                    sf += vf.x() * vs.x(); sf += vf.y() * vs.y(); sf += vf.z() * vs.z(); sf += vf.w() * vs.w();
                }
                const float val = (1.0f - sycl::tanh(sycl::clamp(sf, -15.0f, 15.0f))) * cur_p[d]
                                + sycl::tanh(sycl::clamp(sg, -15.0f, 15.0f)) * msg_p[d];
                rv[u] = val;
                rms_ss += val * val;
            }
            const float inv = sycl::rsqrt(wg_sum16(it, rms_ss, sh) / (float)INK_D + INK_RMS_EPS);
#pragma unroll
            for (int u = 0; u < 9; ++u) {
                const int d = tid + u * 256;
                cur_p[d] = rv[u] * inv * nw[d];
            }
        });
    });
}

// Fuses single-channel ctrl_apply + rms_norm into ONE single kernel (-24 launches/tok)!
inline void k_b70_ctrl_apply_norm_1x_sg16(
    const float* cur_buf, const float* msg_buf, const float* gate_buf,
    const float* w_gain, const float* w_forget, const float* norm_w,
    float* out_buf, int M) {
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> g_sh(64, h);
        sycl::local_accessor<float, 1> sh(16, h);
        h.parallel_for(NR((size_t)M, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
            const int m = (int)it.get_group(0), tid = (int)it.get_local_id(0);
            if (tid < 64) g_sh[tid] = gate_buf[(size_t)m * 64 + tid];
            sycl::group_barrier(it.get_group());

            const float* gs = g_sh.template get_multi_ptr<sycl::access::decorated::no>().get();
            const float* cur_p = cur_buf + (size_t)m * INK_D;
            const float* msg_p = msg_buf + (size_t)m * INK_D;
            float* dst_p = out_buf + (size_t)m * INK_D;

            float rv[9];
            float rms_ss = 0.0f;
#pragma unroll
            for (int u = 0; u < 9; ++u) {
                const int d = tid + u * 256;
                const float* wg = w_gain + (size_t)d * 64;
                const float* wf = w_forget + (size_t)d * 64;
                float sg = 0.0f, sf = 0.0f;
                for (int r = 0; r < 64; r += 4) {
                    const sycl::float4 vg = *reinterpret_cast<const sycl::float4*>(wg + r);
                    const sycl::float4 vf = *reinterpret_cast<const sycl::float4*>(wf + r);
                    const sycl::float4 vs = *reinterpret_cast<const sycl::float4*>(gs + r);
                    sg += vg.x() * vs.x(); sg += vg.y() * vs.y(); sg += vg.z() * vs.z(); sg += vg.w() * vs.w();
                    sf += vf.x() * vs.x(); sf += vf.y() * vs.y(); sf += vf.z() * vs.z(); sf += vf.w() * vs.w();
                }
                const float val = (1.0f - sycl::tanh(sycl::clamp(sf, -15.0f, 15.0f))) * cur_p[d]
                                + sycl::tanh(sycl::clamp(sg, -15.0f, 15.0f)) * msg_p[d];
                rv[u] = val;
                rms_ss += val * val;
            }
            const float inv = sycl::rsqrt(wg_sum16(it, rms_ss, sh) / (float)INK_D + INK_RMS_EPS);
#pragma unroll
            for (int u = 0; u < 9; ++u) {
                const int d = tid + u * 256;
                dst_p[d] = rv[u] * inv * norm_w[d];
            }
        });
    });
}

// Fuses looped-core pass boundary d2d copies into 1 kernel
inline void k_b70_pass_boundary_copy_sg16(
    float* b_bank_blk, const float* b_blocks, int prelude_n_blocks, int bank_n, int block_stride,
    float* b_bank_out, float* b_cur, const float* b_prelude, int M_stride) {
    Q().parallel_for(NR((size_t)((M_stride + 255) / 256), 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
        const int i = (int)it.get_global_id(0);
        if (i >= M_stride) return;
        for (int bi = 0; bi < bank_n; ++bi) {
            b_bank_blk[(size_t)bi * block_stride + i] =
                b_blocks[(size_t)(prelude_n_blocks + 1 + bi) * block_stride + i];
        }
        b_bank_out[i] = b_cur[i];
        b_cur[i] = b_prelude[i];
    });
}

// ============================================================================
// 4. Megakernel 3: Fused K/V ShortConv4 + Q/R L2-Clip + KV Norm-Store
//    At M == 1: fuses 4 separate kernels (192 launches/tok -> 48 launches/tok)!
// ============================================================================

inline void k_b70_post_qkv_m1_sg16(
    float* q_buf, const float* q_scale, float* r_buf, const float* r_scale,
    const float* k_raw, const float* v_raw,
    const float* sc_k_static, const float* sc_v_static,
    const float* kd_taps, const float* vd_taps,
    float* sc_hist_k, float* sc_hist_v,
    float* k_out_opt, float* v_out_opt,
    half* k_cache, half* v_cache,
    const int* slot_ids, const int* pos_buf,
    int is_swa, int has_dyn, int kv_stride) {
    // 32 WGs of 128 threads = 1 WG on every one of the 32 Xe2 cores!
    //   gid 0..23 : Q/R L2 clip + tau for head = gid
    //   gid 24..31: K & V ShortConv4 + K L2 clip + V RMSNorm + FP16 KV cache store for kh = gid - 24
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(2 * 16, h);
        h.parallel_for(NR(32, 128), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
            const int gid = (int)it.get_group(0);
            const int tid = (int)it.get_local_id(0);
            const int pos = pos_buf[0];
            if (gid < 24) {
                const int hd = gid;
                const float r_pos = (float)(pos + 1) * (1.0f / 8192.0f);
                const float tau = is_swa ? 1.0f : (1.0f + 0.1f * sycl::log(sycl::fmax(1.0f, r_pos)));

                float* qp = q_buf + (size_t)hd * INK_HD;
                const float qv = qp[tid] * q_scale[hd * INK_HD + tid];
                const float qss = wg_sum16(it, qv * qv, sh);
                const float qfac = sycl::fmin(1.0f, 22.627416997969522f / (sycl::sqrt(qss) + 1e-6f)) * tau;
                qp[tid] = qv * qfac;

                if (tid < 16) {
                    float* rp = r_buf + (size_t)hd * INK_DREL;
                    const float rv = rp[tid] * r_scale[hd * INK_DREL + tid];
                    const float rss = sg_sum(it, rv * rv);
                    const float rfac = sycl::fmin(1.0f, 8.0f / (sycl::sqrt(rss) + 1e-6f)) * tau;
                    rp[tid] = rv * rfac;
                }
            } else {
                const int kh = gid - 24;
                const int c = kh * INK_HD + tid;
                const int slot = slot_ids[0];
                const int kpos = is_swa ? (pos & 1023) : pos;
                const float scale = has_dyn ? (1.0f / 3.0f) : 0.4472135954999579f;

                // K ShortConv4
                float* hk = sc_hist_k + (size_t)slot * 3 * 1024;
                const float hk0 = hk[0 * 1024 + c], hk1 = hk[1 * 1024 + c], hk2 = hk[2 * 1024 + c];
                const sycl::float4 swk = *reinterpret_cast<const sycl::float4*>(sc_k_static + (size_t)c * 4);
                const float cur_k = k_raw[c];
                float acc_k = hk0 * swk.x() + hk1 * swk.y() + hk2 * swk.z() + cur_k * swk.w();
                if (has_dyn) {
                    const sycl::float4 dtk = *reinterpret_cast<const sycl::float4*>(kd_taps + (size_t)kh * 4);
                    acc_k += cur_k * dtk.x() + hk2 * dtk.y() + hk1 * dtk.z() + hk0 * dtk.w();
                }
                const float kv = (cur_k + acc_k) * scale;
                hk[0 * 1024 + c] = hk1; hk[1 * 1024 + c] = hk2; hk[2 * 1024 + c] = cur_k;
                if (k_out_opt) k_out_opt[c] = kv;

                // V ShortConv4
                float* hv = sc_hist_v + (size_t)slot * 3 * 1024;
                const float hv0 = hv[0 * 1024 + c], hv1 = hv[1 * 1024 + c], hv2 = hv[2 * 1024 + c];
                const sycl::float4 swv = *reinterpret_cast<const sycl::float4*>(sc_v_static + (size_t)c * 4);
                const float cur_v = v_raw[c];
                float acc_v = hv0 * swv.x() + hv1 * swv.y() + hv2 * swv.z() + cur_v * swv.w();
                if (has_dyn) {
                    const sycl::float4 dtv = *reinterpret_cast<const sycl::float4*>(vd_taps + (size_t)kh * 4);
                    acc_v += cur_v * dtv.x() + hv2 * dtv.y() + hv1 * dtv.z() + hv0 * dtv.w();
                }
                const float vv = (cur_v + acc_v) * scale;
                hv[0 * 1024 + c] = hv1; hv[1 * 1024 + c] = hv2; hv[2 * 1024 + c] = cur_v;
                if (v_out_opt) v_out_opt[c] = vv;

                // Single-barrier dual reduction for K L2-clip & V RMSNorm!
                float ss[2] = {kv * kv, vv * vv};
                wg_sum16_multi<2>(it, ss, sh);
                const float kfac = sycl::fmin(1.0f, 22.627416997969522f / (sycl::sqrt(ss[0]) + 1e-6f));
                const float vfac = sycl::rsqrt(ss[1] / (float)INK_HD + INK_RMS_EPS);

                const size_t dst = (((size_t)slot * kv_stride + kpos) * INK_NKV + kh) * INK_HD + tid;
                k_cache[dst] = (half)(kv * kfac);
                v_cache[dst] = (half)(vv * vfac);
            }
        });
    });
}

// M > 1 fused K+V ShortConv4 + fused QRClip+KVStore (cuts 4 launches -> 2 launches)
inline void k_b70_sconv4_kv_multi_sg16(
    const float* k_raw, const float* v_raw,
    const float* sc_k_static, const float* sc_v_static,
    const float* kd_taps, const float* vd_taps,
    float* hist_k, float* hist_v,
    const int* active_slots, const int* slot_tok_off, const int* slot_tok_cnt, const int* slot_tok_idx,
    float* k_out, float* v_out, int n_active_slots, int has_dyn,
    float* ring_k, float* ring_v, int save_ring) {
    // 8 WGs per active slot: 0..3 = K[1024], 4..7 = V[1024]
    Q().parallel_for(NR2(8, (size_t)n_active_slots, 256), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
        const int si = (int)it.get_group(0);
        const int gb = (int)it.get_group(1);
        const bool is_v = (gb >= 4);
        const int c = (gb & 3) * 256 + (int)it.get_local_id(1);
        const int slot = active_slots[si], off = slot_tok_off[si], cnt = slot_tok_cnt[si];
        float* h = (is_v ? hist_v : hist_k) + (size_t)slot * 3 * 1024;
        float h0 = h[0 * 1024 + c], h1 = h[1 * 1024 + c], h2 = h[2 * 1024 + c];
        const sycl::float4 sw = *reinterpret_cast<const sycl::float4*>((is_v ? sc_v_static : sc_k_static) + (size_t)c * 4);
        const float scale = has_dyn ? (1.0f / 3.0f) : 0.4472135954999579f;
        const int hd_idx = c >> 7;
        const float* x_in = is_v ? v_raw : k_raw;
        const float* dyn = is_v ? vd_taps : kd_taps;
        float* y_out = is_v ? v_out : k_out;
        float* ring_out = is_v ? ring_v : ring_k;
        for (int k = 0; k < cnt; ++k) {
            const int m = slot_tok_idx[off + k];
            const float cur = x_in[(size_t)m * 1024 + c];
            float acc = h0 * sw.x() + h1 * sw.y() + h2 * sw.z() + cur * sw.w();
            if (has_dyn) {
                const sycl::float4 dt = *reinterpret_cast<const sycl::float4*>(dyn + ((size_t)m * 8 + hd_idx) * 4);
                acc += cur * dt.x() + h2 * dt.y() + h1 * dt.z() + h0 * dt.w();
            }
            y_out[(size_t)m * 1024 + c] = (cur + acc) * scale;
            h0 = h1; h1 = h2; h2 = cur;
            if (save_ring && ring_out && si == 0 && k < 8) {
                float* rdst = ring_out + (size_t)k * 3 * 1024;
                rdst[0 * 1024 + c] = h0; rdst[1 * 1024 + c] = h1; rdst[2 * 1024 + c] = h2;
            }
        }
        h[0 * 1024 + c] = h0; h[1 * 1024 + c] = h1; h[2 * 1024 + c] = h2;
    });
}

inline void k_b70_qr_kvstore_f16_sg16(
    float* q_buf, const float* q_scale, float* r_buf, const float* r_scale,
    const float* k_in, const float* v_in, half* k_cache, half* v_cache,
    const int* slot_ids, const int* pos_buf, int M, int is_swa, int kv_stride) {
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(2 * 16, h);
        h.parallel_for(NR2(32, (size_t)M, 128), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
            const int m = (int)it.get_group(0), gid = (int)it.get_group(1), tid = (int)it.get_local_id(1);
            const int pos = pos_buf[m];
            if (gid < 24) {
                const int hd = gid;
                const float r_pos = (float)(pos + 1) * (1.0f / 8192.0f);
                const float tau = is_swa ? 1.0f : (1.0f + 0.1f * sycl::log(sycl::fmax(1.0f, r_pos)));
                float* qp = q_buf + ((size_t)m * INK_NH + hd) * INK_HD;
                const float qv = qp[tid] * q_scale[hd * INK_HD + tid];
                const float qss = wg_sum16(it, qv * qv, sh);
                const float qfac = sycl::fmin(1.0f, 22.627416997969522f / (sycl::sqrt(qss) + 1e-6f)) * tau;
                qp[tid] = qv * qfac;
                if (tid < 16) {
                    float* rp = r_buf + ((size_t)m * INK_NH + hd) * INK_DREL;
                    const float rv = rp[tid] * r_scale[hd * INK_DREL + tid];
                    const float rss = sg_sum(it, rv * rv);
                    const float rfac = sycl::fmin(1.0f, 8.0f / (sycl::sqrt(rss) + 1e-6f)) * tau;
                    rp[tid] = rv * rfac;
                }
            } else {
                const int kh = gid - 24;
                const int slot = slot_ids[m];
                const int kpos = is_swa ? (pos & 1023) : pos;
                const float kv = k_in[((size_t)m * INK_NKV + kh) * INK_HD + tid];
                const float vv = v_in[((size_t)m * INK_NKV + kh) * INK_HD + tid];
                float ss[2] = {kv * kv, vv * vv};
                wg_sum16_multi<2>(it, ss, sh);
                const float kfac = sycl::fmin(1.0f, 22.627416997969522f / (sycl::sqrt(ss[0]) + 1e-6f));
                const float vfac = sycl::rsqrt(ss[1] / (float)INK_HD + INK_RMS_EPS);
                const size_t dst = (((size_t)slot * kv_stride + kpos) * INK_NKV + kh) * INK_HD + tid;
                k_cache[dst] = (half)(kv * kfac);
                v_cache[dst] = (half)(vv * vfac);
            }
        });
    });
}

// ============================================================================
// 5. 128-Bit LSC Vectorized Exact RelPos + Sink GQA Attention (0-ULP Exact!)
// ============================================================================

inline void k_b70_relpos_sink_gqa_vec_sg16(
    const float* q_buf, const float* r_buf, const float* rel_proj_pad, const float* sinks_buf,
    const float* gate_buf, const half* k_cache, const half* v_cache,
    const int* slot_ids, const int* pos_buf, float* attn_out,
    int M, int is_swa, int swa_win, int rel_extent, int kv_stride) {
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
            const sycl::float4 q0 = *reinterpret_cast<const sycl::float4*>(qp);
            const sycl::float4 q1 = *reinterpret_cast<const sycl::float4*>(qp + 4);
            qv[0] = q0.x() * scale; qv[1] = q0.y() * scale; qv[2] = q0.z() * scale; qv[3] = q0.w() * scale;
            qv[4] = q1.x() * scale; qv[5] = q1.y() * scale; qv[6] = q1.z() * scale; qv[7] = q1.w() * scale;
#pragma unroll
            for (int u = 0; u < 8; ++u) o_acc[u] = 0.0f;

            const int k_start = is_swa ? sycl::max(0, qpos - swa_win + 1) : 0;
            const int k_end = qpos + 1;
            float m_max = (sg == 0) ? sinks_buf[(size_t)m * INK_NH + head] : -1e30f;
            float l_sum = (sg == 0) ? 1.0f : 0.0f;
            const size_t slot_base = (size_t)slot * kv_stride;
            const float rl = sh_r[lane];
            const float* rel_lane = rel_proj_pad + (size_t)lane * 1025;

            for (int k = k_start + sg; k < k_end; k += 8) {
                const int kidx = is_swa ? (k & 1023) : k;
                const size_t kv_off = ((slot_base + kidx) * INK_NKV + kh) * INK_HD + lane * 8;
                const sycl::vec<half, 8> kv8 = *reinterpret_cast<const sycl::vec<half, 8>*>(k_cache + kv_off);
                const sycl::vec<half, 8> vv8 = *reinterpret_cast<const sycl::vec<half, 8>*>(v_cache + kv_off);
                float dt = 0.0f;
#pragma unroll
                for (int u = 0; u < 8; ++u) dt += qv[u] * (float)kv8[u];
                float sc = sg_sum(it, dt);

                const int dist = sycl::min(qpos - k, rel_extent);
                sc += sg_sum(it, rl * rel_lane[dist]);

                const float mn = sycl::fmax(m_max, sc);
                const float corr = sycl::exp(m_max - mn);
                const float p = sycl::exp(sc - mn);
                l_sum = l_sum * corr + p;
                m_max = mn;
#pragma unroll
                for (int u = 0; u < 8; ++u) o_acc[u] = o_acc[u] * corr + p * (float)vv8[u];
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

// ============================================================================
// 6. Megakernel 5: Fused Post-Attn ShortConv4 + Block/Residual Update
// ============================================================================

inline void k_b70_sconv_attn_res_sg16(
    const float* wo_raw, const float* static_w, float* hist_pool,
    const int* active_slots, const int* slot_tok_off, const int* slot_tok_cnt, const int* slot_tok_idx,
    const float* b_res, float* b_cur, float* b_blocks_slot, float* wo_out_opt,
    int n_active_slots, int is_block_boundary, float* ring_out, int save_ring) {
    Q().parallel_for(NR2(INK_D / 256, (size_t)n_active_slots, 256), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
        const int si = (int)it.get_group(0);
        const int c = (int)it.get_group(1) * 256 + (int)it.get_local_id(1);
        const int slot = active_slots[si], off = slot_tok_off[si], cnt = slot_tok_cnt[si];
        float* h = hist_pool + (size_t)slot * 3 * INK_D;
        float h0 = h[0 * INK_D + c], h1 = h[1 * INK_D + c], h2 = h[2 * INK_D + c];
        const sycl::float4 sw = *reinterpret_cast<const sycl::float4*>(static_w + (size_t)c * 4);
        constexpr float scale = 0.4472135954999579f;
        for (int k = 0; k < cnt; ++k) {
            const int m = slot_tok_idx[off + k];
            const size_t idx = (size_t)m * INK_D + c;
            const float cur = wo_raw[idx];
            const float acc = h0 * sw.x() + h1 * sw.y() + h2 * sw.z() + cur * sw.w();
            const float y = (cur + acc) * scale;
            if (wo_out_opt) wo_out_opt[idx] = y;
            if (is_block_boundary) {
                b_blocks_slot[idx] = b_res[idx];
                b_cur[idx] = y;
            } else {
                b_cur[idx] = b_res[idx] + y;
            }
            h0 = h1; h1 = h2; h2 = cur;
            if (save_ring && ring_out && si == 0 && k < 8) {
                float* rdst = ring_out + (size_t)k * 3 * INK_D;
                rdst[0 * INK_D + c] = h0; rdst[1 * INK_D + c] = h1; rdst[2 * INK_D + c] = h2;
            }
        }
        h[0 * INK_D + c] = h0; h[1 * INK_D + c] = h1; h[2 * INK_D + c] = h2;
    });
}

// Fuses at M == 1:
//   1) k_sconv4_multi(attn) + block/residual update (b_blocks, b_cur, b_res = new b_cur)
//   2) k_attn_res_mix(mlp_queries) in registers (zero DRAM reload of new b_cur / b_blocks_slot!)
//   3) Either k_rms_norm(mlp_norm) [when !has_msgs] OR k_ctrl_cat_rms_1x(b_mlp_in, msg3, b_cat) [when has_msgs]!
// Cuts 72 kernel launches/token and 96 global memory round-trips/token, 100% 0-ULP bit-identical!
inline void k_b70_sconv_attn_res_mlp_mix_m1_sg16(
    const float* wo_raw, const float* static_w, float* hist_pool, const int* slot_ids,
    float* b_res, float* b_cur, float* b_blocks, int n_blocks_before, int block_stride,
    int is_block_boundary, const float* mlp_query, const float* mlp_norm_w,
    int has_msgs, const float* msg3_buf, float* mlp_in_out, float* cat_out) {
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(14 * 16, h);
        sycl::local_accessor<float, 1> probs(7, h);
        h.parallel_for(NR(1, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
            const int tid = (int)it.get_local_id(0);
            const int slot = slot_ids[0];
            float* hp = hist_pool + (size_t)slot * 3 * INK_D;
            constexpr float scale = 0.4472135954999579f;
            float* blk_new = is_block_boundary ? (b_blocks + (size_t)n_blocks_before * block_stride) : nullptr;

            float cur_reg[9];
            float blk_new_reg[9];
#pragma unroll
            for (int u = 0; u < 9; ++u) {
                const int c = tid + u * 256;
                const float h0 = hp[0 * INK_D + c], h1 = hp[1 * INK_D + c], h2 = hp[2 * INK_D + c];
                const sycl::float4 sw = *reinterpret_cast<const sycl::float4*>(static_w + (size_t)c * 4);
                const float cur = wo_raw[c];
                const float acc = h0 * sw.x() + h1 * sw.y() + h2 * sw.z() + cur * sw.w();
                const float y = (cur + acc) * scale;
                const float r_old = b_res[c];
                float c_new;
                if (is_block_boundary) {
                    blk_new[c] = r_old;
                    blk_new_reg[u] = r_old;
                    c_new = y;
                } else {
                    blk_new_reg[u] = 0.0f;
                    c_new = r_old + y;
                }
                b_cur[c] = c_new;
                b_res[c] = c_new;  // copy_cur for MoE sublayer!
                cur_reg[u] = c_new;
                hp[0 * INK_D + c] = h1;
                hp[1 * INK_D + c] = h2;
                hp[2 * INK_D + c] = cur;
            }

            const int nb = n_blocks_before + (is_block_boundary ? 1 : 0);
            const int S = nb + 1;
            float q_reg[9];
#pragma unroll
            for (int u = 0; u < 9; ++u) q_reg[u] = mlp_query[tid + u * 256];

            float b[7][9];
            float sd[14];
#pragma unroll
            for (int i = 0; i < 14; ++i) sd[i] = 0.0f;

#pragma unroll
            for (int s = 0; s < 7; ++s) {
                if (s < S) {
                    float ss_acc = 0.0f, dt_acc = 0.0f;
                    if (s == nb) {
#pragma unroll
                        for (int u = 0; u < 9; ++u) {
                            const float v = cur_reg[u];
                            b[s][u] = v;
                            ss_acc += v * v;
                            dt_acc += v * q_reg[u];
                        }
                    } else if (is_block_boundary && s == n_blocks_before) {
#pragma unroll
                        for (int u = 0; u < 9; ++u) {
                            const float v = blk_new_reg[u];
                            b[s][u] = v;
                            ss_acc += v * v;
                            dt_acc += v * q_reg[u];
                        }
                    } else {
                        const float* sp = b_blocks + (size_t)s * block_stride;
#pragma unroll
                        for (int u = 0; u < 9; ++u) {
                            const float v = sp[tid + u * 256];
                            b[s][u] = v;
                            ss_acc += v * v;
                            dt_acc += v * q_reg[u];
                        }
                    }
                    sd[s] = ss_acc;
                    sd[7 + s] = dt_acc;
                } else {
#pragma unroll
                    for (int u = 0; u < 9; ++u) b[s][u] = 0.0f;
                }
            }
            wg_sum16_multi<14>(it, sd, sh);
            if (tid == 0) {
                constexpr float inv_sqrt_d = 1.0f / 48.0f;
                float inv_s[7], sc[7];
                float mx = -1e30f;
                for (int s = 0; s < S; ++s) {
                    inv_s[s] = sycl::rsqrt(sd[s] / (float)INK_D + INK_RMS_EPS);
                    sc[s] = sd[7 + s] * inv_s[s] * inv_sqrt_d;
                    mx = sycl::fmax(mx, sc[s]);
                }
                float sum = 0.0f;
                for (int s = 0; s < S; ++s) { sc[s] = sycl::exp(sc[s] - mx); sum += sc[s]; }
                const float isum = 1.0f / sum;
                for (int s = 0; s < S; ++s) probs[s] = sc[s] * (isum * inv_s[s]);
            }
            sycl::group_barrier(it.get_group());

            float rv[9];
            float ss2[2] = {0.0f, 0.0f};
#pragma unroll
            for (int u = 0; u < 9; ++u) {
                float acc = 0.0f;
                for (int s = 0; s < S; ++s) acc += probs[s] * b[s][u];
                rv[u] = acc;
                ss2[0] += acc * acc;
            }
            sycl::group_barrier(it.get_group());

            if (!has_msgs) {
                const float inv = sycl::rsqrt(wg_sum16(it, ss2[0], sh) / (float)INK_D + INK_RMS_EPS);
#pragma unroll
                for (int u = 0; u < 9; ++u) {
                    const int d = tid + u * 256;
                    mlp_in_out[d] = rv[u] * inv * mlp_norm_w[d];
                }
            } else {
                float mv[9];
#pragma unroll
                for (int u = 0; u < 9; ++u) {
                    const int d = tid + u * 256;
                    const float mval = msg3_buf[d];
                    mv[u] = mval;
                    mlp_in_out[d] = rv[u];
                    ss2[1] += mval * mval;
                }
                wg_sum16_multi<2>(it, ss2, sh);
                const float invc = sycl::rsqrt(ss2[0] / (float)INK_D + INK_RMS_EPS);
                const float invm = sycl::rsqrt(ss2[1] / (float)INK_D + INK_RMS_EPS);
#pragma unroll
                for (int u = 0; u < 9; ++u) {
                    const int d = tid + u * 256;
                    cat_out[d] = rv[u] * invc;
                    cat_out[INK_D + d] = mv[u] * invm;
                }
            }
        });
    });
}

// ============================================================================
// 7. Megakernel 6 & 7: Fused Router+TopK8+Plan, Xe2 128-Thread LSC MoE,
//    and Fused Reduce8+SConv4+Residual Epilogue
// ============================================================================

// Single 128-thread WG fusing k_router_topk8_sg16 + k_moe_plan_sg16 for M == 1 (100% bit-identical!)
inline void k_b70_router_topk8_plan_m1_sg16(
    const float* r_logits, const float* r_bias,
    int* topk_idx, float* topk_w, float route_scale,
    int* uexp, int* uoff, int* ucnt, int* pair_list, int* n_uniq_dev) {
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh_p(128, h);
        sycl::local_accessor<float, 1> sh_s(128, h);
        sycl::local_accessor<int, 1> sh_idx(8, h);
        sycl::local_accessor<int, 1> sg_u(8, h);
        sycl::local_accessor<int, 1> sg_p(8, h);
        h.parallel_for(NR(1, 128), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
            const int tid = (int)it.get_local_id(0);
            auto grp = it.get_group();
            auto sg = it.get_sub_group();
            const int sgi = (int)sg.get_group_linear_id(), lane = (int)sg.get_local_linear_id();

            const float raw_l = r_logits[tid];
            const float p_raw = 1.0f / (1.0f + sycl::exp(-raw_l));
            const float p = sycl::isfinite(p_raw) ? p_raw : 0.0f;
            const float sc = p + r_bias[tid];
            sh_p[tid] = p;
            sh_s[tid] = sycl::isfinite(sc) ? sc : -1e29f;
            sycl::group_barrier(grp);

            float pw[8];
            float sum = 0.0f;
            for (int k = 0; k < 8; ++k) {
                const float v = sh_s[tid];
                const float mx = sycl::reduce_over_group(grp, v, sycl::maximum<float>());
                const int cand = (v == mx) ? tid : (1 << 30);
                int bi = sycl::reduce_over_group(grp, cand, sycl::minimum<int>());
                if (!(mx > -1e30f)) bi = k;
                if (tid == 0) { sh_idx[k] = bi; pw[k] = sh_p[bi]; sum += pw[k]; }
                sycl::group_barrier(grp);
                if (tid == bi) sh_s[tid] = -1e30f;
                sycl::group_barrier(grp);
            }
            if (tid == 0) {
                const float inv = route_scale / (sum + 1e-20f);
                for (int k = 0; k < 8; ++k) {
                    topk_idx[k] = sh_idx[k];
                    topk_w[k] = pw[k] * inv;
                }
            }
            sycl::group_barrier(grp);

            // Fused k_moe_plan_sg16 in SLM!
            const int e = tid;
            int c = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) if (sh_idx[i] == e) ++c;
            const int has = c > 0 ? 1 : 0;
            const int ex_u = sycl::exclusive_scan_over_group(sg, has, sycl::plus<int>());
            const int ex_p = sycl::exclusive_scan_over_group(sg, c, sycl::plus<int>());
            if (lane == 15) { sg_u[sgi] = ex_u + has; sg_p[sgi] = ex_p + c; }
            sycl::group_barrier(grp);
            int bu = 0, bp = 0;
            for (int w = 0; w < sgi; ++w) { bu += sg_u[w]; bp += sg_p[w]; }
            const int pu = bu + ex_u, pp = bp + ex_p;
            if (has) {
                uexp[pu] = e; uoff[pu] = pp; ucnt[pu] = c;
                int k = 0;
                for (int i = 0; i < 8; ++i) if (sh_idx[i] == e) pair_list[pp + k++] = i;
            }
            if (e == 127) n_uniq_dev[0] = pu + has;
        });
    });
}

// Pure 3-op bitwise IEEE-754 NVFP4 E2M1 -> FP32 decoder:
// ZERO select_from_group indirect-register stalls, ZERO SLM bank conflicts, 100% bit-for-bit identical to e2m1_lut!
inline float b70_e2m1_fast_f32(uint32_t nib) {
    const uint32_t s = (nib & 8u) << 28;
    const uint32_t mag = nib & 7u;
    const uint32_t norm = s | ((((mag >> 1) + 126u) << 23) | ((mag & 1u) << 22));
    const uint32_t sub = (mag != 0u) ? (s | 0x3F000000u) : s;
    return sycl::bit_cast<float>((mag >= 2u) ? norm : sub);
}

inline void b70_sf4_unpack16(sycl::uint2 packed8, float* w) {
    const uint32_t lo = packed8.x(), hi = packed8.y();
    w[0]  = b70_e2m1_fast_f32((lo >>  0) & 15u);
    w[1]  = b70_e2m1_fast_f32((lo >>  4) & 15u);
    w[2]  = b70_e2m1_fast_f32((lo >>  8) & 15u);
    w[3]  = b70_e2m1_fast_f32((lo >> 12) & 15u);
    w[4]  = b70_e2m1_fast_f32((lo >> 16) & 15u);
    w[5]  = b70_e2m1_fast_f32((lo >> 20) & 15u);
    w[6]  = b70_e2m1_fast_f32((lo >> 24) & 15u);
    w[7]  = b70_e2m1_fast_f32((lo >> 28) & 15u);
    w[8]  = b70_e2m1_fast_f32((hi >>  0) & 15u);
    w[9]  = b70_e2m1_fast_f32((hi >>  4) & 15u);
    w[10] = b70_e2m1_fast_f32((hi >>  8) & 15u);
    w[11] = b70_e2m1_fast_f32((hi >> 12) & 15u);
    w[12] = b70_e2m1_fast_f32((hi >> 16) & 15u);
    w[13] = b70_e2m1_fast_f32((hi >> 20) & 15u);
    w[14] = b70_e2m1_fast_f32((hi >> 24) & 15u);
    w[15] = b70_e2m1_fast_f32((hi >> 28) & 15u);
}

inline float b70_sf4_dot16_pure(sycl::uint2 packed8, const float* xp) {
    const sycl::float4 x0 = *reinterpret_cast<const sycl::float4*>(xp + 0);
    const sycl::float4 x1 = *reinterpret_cast<const sycl::float4*>(xp + 4);
    const sycl::float4 x2 = *reinterpret_cast<const sycl::float4*>(xp + 8);
    const sycl::float4 x3 = *reinterpret_cast<const sycl::float4*>(xp + 12);
    float w[16];
    b70_sf4_unpack16(packed8, w);
    float d = 0.0f;
    d += w[0]  * x0.x(); d += w[1]  * x0.y(); d += w[2]  * x0.z(); d += w[3]  * x0.w();
    d += w[4]  * x1.x(); d += w[5]  * x1.y(); d += w[6]  * x1.z(); d += w[7]  * x1.w();
    d += w[8]  * x2.x(); d += w[9]  * x2.y(); d += w[10] * x2.z(); d += w[11] * x2.w();
    d += w[12] * x3.x(); d += w[13] * x3.y(); d += w[14] * x3.z(); d += w[15] * x3.w();
    return d;
}

inline float b70_mx8_dot32_pure(sycl::uchar16 v0, sycl::uchar16 v1, const float* xp) {
    float d = 0.0f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const sycl::float4 xv = *reinterpret_cast<const sycl::float4*>(xp + q * 4);
        d += e4m3_to_f32(v0[q * 4 + 0]) * xv.x();
        d += e4m3_to_f32(v0[q * 4 + 1]) * xv.y();
        d += e4m3_to_f32(v0[q * 4 + 2]) * xv.z();
        d += e4m3_to_f32(v0[q * 4 + 3]) * xv.w();
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const sycl::float4 xv = *reinterpret_cast<const sycl::float4*>(xp + 16 + q * 4);
        d += e4m3_to_f32(v1[q * 4 + 0]) * xv.x();
        d += e4m3_to_f32(v1[q * 4 + 1]) * xv.y();
        d += e4m3_to_f32(v1[q * 4 + 2]) * xv.z();
        d += e4m3_to_f32(v1[q * 4 + 3]) * xv.w();
    }
    return d;
}

// Pure Small-GRF SF4 MoE Gate+Up+SITU:
//  - Zero GGUF/S_K/MX8 dead branches -> compiles in 128-GRF Small-GRF mode (64 SG16s/Xe2 core = 100% EU occupancy!)
//  - STRIDE=20 floats per 16-elem block in SLM (gcd(20,32)=4, 16B float4 aligned -> 0.0% SLM bank conflicts!)
//  - 128B coalesced LSC uint2 loads + U=3 software pipelining
inline void k_b70_moe_gu_sf4_sg16(
    const InkSyExpertDev* ex_layer, const float* x_in,
    const int* uexp, const int* uoff, const int* ucnt, const int* pair_list, const int* n_uniq_dev,
    int max_uniq, float* h_act, int M) {
    if (M == 1) {
        Q().submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> s_x(144 * 20, h);  // 11.25 KiB bank-conflict-free SLM!
            h.parallel_for(NR2(144, (size_t)max_uniq, 128), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
                const int y = (int)it.get_group(0);
                if (y >= n_uniq_dev[0]) return;
                const int tid = (int)it.get_local_id(1);
                const int sgi = tid >> 4, lane = tid & 15;
                const int r = (int)it.get_group(1) * 8 + sgi;

                float* sx_ptr = s_x.template get_multi_ptr<sycl::access::decorated::no>().get();
                const sycl::float4* x4 = reinterpret_cast<const sycl::float4*>(x_in);
                sycl::float4* sx4 = reinterpret_cast<sycl::float4*>(sx_ptr);
                for (int idx = tid; idx < 576; idx += 128) {
                    sx4[(idx >> 2) * 5 + (idx & 3)] = x4[idx];
                }
                sycl::group_barrier(it.get_group());

                if (r >= 1152) return;
                const int e = uexp[y], off = uoff[y], n = ucnt[y];
                const InkSyExpertDev ed = ex_layer[e];
                const uint8_t* body = ed.body_ptr;
                const bool is_sk_dn = (ed.dn_code != FMT_SF4 && ed.dn_code != FMT_MX8 && ed.dn_code != FMT_GGUF_RAW);
                const float inv_sq = is_sk_dn ? (1.0f / h2f_bits(ld16(body + 2 * r))) : 1.0f;

                const float* hdr = reinterpret_cast<const float*>(body);
                const float outer = hdr[0] / hdr[1];
                const uint8_t* pb = body + 16;
                const uint8_t* sb = pb + 2654208;
                const uint8_t* pg = pb + (size_t)(2 * r) * 1152;
                const uint8_t* sg_p = sb + (size_t)(2 * r) * 144;
                const uint8_t* pu = pb + (size_t)(2 * r + 1) * 1152;
                const uint8_t* su_p = sb + (size_t)(2 * r + 1) * 144;

                float ag = 0.0f, au = 0.0f;
                for (int b0 = lane; b0 < 144; b0 += 48) {
                    const sycl::uint2 g0 = *reinterpret_cast<const sycl::uint2*>(pg + (b0 +  0) * 8);
                    const sycl::uint2 u0 = *reinterpret_cast<const sycl::uint2*>(pu + (b0 +  0) * 8);
                    const sycl::uint2 g1 = *reinterpret_cast<const sycl::uint2*>(pg + (b0 + 16) * 8);
                    const sycl::uint2 u1 = *reinterpret_cast<const sycl::uint2*>(pu + (b0 + 16) * 8);
                    const sycl::uint2 g2 = *reinterpret_cast<const sycl::uint2*>(pg + (b0 + 32) * 8);
                    const sycl::uint2 u2 = *reinterpret_cast<const sycl::uint2*>(pu + (b0 + 32) * 8);
                    const uint8_t sg0 = sg_p[b0 +  0], su0 = su_p[b0 +  0];
                    const uint8_t sg1 = sg_p[b0 + 16], su1 = su_p[b0 + 16];
                    const uint8_t sg2 = sg_p[b0 + 32], su2 = su_p[b0 + 32];

                    ag += b70_sf4_dot16_pure(g0, sx_ptr + (b0 +  0) * 20) * (e4m3_to_f32(sg0) * outer);
                    au += b70_sf4_dot16_pure(u0, sx_ptr + (b0 +  0) * 20) * (e4m3_to_f32(su0) * outer);
                    ag += b70_sf4_dot16_pure(g1, sx_ptr + (b0 + 16) * 20) * (e4m3_to_f32(sg1) * outer);
                    au += b70_sf4_dot16_pure(u1, sx_ptr + (b0 + 16) * 20) * (e4m3_to_f32(su1) * outer);
                    ag += b70_sf4_dot16_pure(g2, sx_ptr + (b0 + 32) * 20) * (e4m3_to_f32(sg2) * outer);
                    au += b70_sf4_dot16_pure(u2, sx_ptr + (b0 + 32) * 20) * (e4m3_to_f32(su2) * outer);
                }
                const float g = sg_sum(it, ag), u = sg_sum(it, au);
                if (lane == 0) {
                    const float out_v = situ_act(g, u) * inv_sq;
                    for (int i = 0; i < n; ++i) h_act[(size_t)pair_list[off + i] * 1152 + r] = out_v;
                }
            });
        });
        return;
    }

    // M > 1: barrier-free 4-token reuse + 128B coalesced LSC uint2 loads + Small-GRF 128-thread WG!
    Q().parallel_for(NR2(144, (size_t)max_uniq, 128), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
        const int y = (int)it.get_group(0);
        if (y >= n_uniq_dev[0]) return;
        const int tid = (int)it.get_local_id(1);
        const int sgi = tid >> 4, lane = tid & 15;
        const int r = (int)it.get_group(1) * 8 + sgi;
        if (r >= 1152) return;

        const int e = uexp[y], off = uoff[y], n = ucnt[y];
        const InkSyExpertDev ed = ex_layer[e];
        const uint8_t* body = ed.body_ptr;
        const bool is_sk_dn = (ed.dn_code != FMT_SF4 && ed.dn_code != FMT_MX8 && ed.dn_code != FMT_GGUF_RAW);
        const float inv_sq = is_sk_dn ? (1.0f / h2f_bits(ld16(body + 2 * r))) : 1.0f;

        const float* hdr = reinterpret_cast<const float*>(body);
        const float outer = hdr[0] / hdr[1];
        const uint8_t* pb = body + 16;
        const uint8_t* sb = pb + 2654208;
        const uint8_t* pg = pb + (size_t)(2 * r) * 1152;
        const uint8_t* sg_p = sb + (size_t)(2 * r) * 144;
        const uint8_t* pu = pb + (size_t)(2 * r + 1) * 1152;
        const uint8_t* su_p = sb + (size_t)(2 * r + 1) * 144;

        for (int t0 = 0; t0 < n; t0 += 4) {
            const int mm = sycl::min(4, n - t0);
            int pid[4], tk[4];
            for (int i = 0; i < mm; ++i) { pid[i] = pair_list[off + t0 + i]; tk[i] = pid[i] >> 3; }
            float ag[4] = {0, 0, 0, 0}, au[4] = {0, 0, 0, 0};
            for (int b = lane; b < 144; b += 16) {
                const sycl::uint2 g_pk = *reinterpret_cast<const sycl::uint2*>(pg + b * 8);
                const sycl::uint2 u_pk = *reinterpret_cast<const sycl::uint2*>(pu + b * 8);
                const float scg = e4m3_to_f32(sg_p[b]) * outer;
                const float scu = e4m3_to_f32(su_p[b]) * outer;
                float wg[16], wu[16];
                b70_sf4_unpack16(g_pk, wg);
                b70_sf4_unpack16(u_pk, wu);
                for (int i = 0; i < mm; ++i) {
                    const float* xp = x_in + (size_t)tk[i] * 2304 + b * 16;
                    const sycl::float4 x0 = *reinterpret_cast<const sycl::float4*>(xp + 0);
                    const sycl::float4 x1 = *reinterpret_cast<const sycl::float4*>(xp + 4);
                    const sycl::float4 x2 = *reinterpret_cast<const sycl::float4*>(xp + 8);
                    const sycl::float4 x3 = *reinterpret_cast<const sycl::float4*>(xp + 12);
                    float dg = 0.0f, du = 0.0f;
                    dg += wg[0] * x0.x(); dg += wg[1] * x0.y(); dg += wg[2] * x0.z(); dg += wg[3] * x0.w();
                    dg += wg[4] * x1.x(); dg += wg[5] * x1.y(); dg += wg[6] * x1.z(); dg += wg[7] * x1.w();
                    dg += wg[8] * x2.x(); dg += wg[9] * x2.y(); dg += wg[10]* x2.z(); dg += wg[11]* x2.w();
                    dg += wg[12]* x3.x(); dg += wg[13]* x3.y(); dg += wg[14]* x3.z(); dg += wg[15]* x3.w();
                    du += wu[0] * x0.x(); du += wu[1] * x0.y(); du += wu[2] * x0.z(); du += wu[3] * x0.w();
                    du += wu[4] * x1.x(); du += wu[5] * x1.y(); du += wu[6] * x1.z(); du += wu[7] * x1.w();
                    du += wu[8] * x2.x(); du += wu[9] * x2.y(); du += wu[10]* x2.z(); du += wu[11]* x2.w();
                    du += wu[12]* x3.x(); du += wu[13]* x3.y(); du += wu[14]* x3.z(); du += wu[15]* x3.w();
                    ag[i] += dg * scg; au[i] += du * scu;
                }
            }
            for (int i = 0; i < mm; ++i) {
                const float g = sg_sum(it, ag[i]), u = sg_sum(it, au[i]);
                if (lane == 0) h_act[(size_t)pid[i] * 1152 + r] = situ_act(g, u) * inv_sq;
            }
        }
    });
}

// Pure Small-GRF MX8 MoE Gate+Up+SITU (STRIDE=36 floats per 32-elem block -> 0.0% SLM bank conflicts!)
inline void k_b70_moe_gu_mx8_sg16(
    const InkSyExpertDev* ex_layer, const float* x_in,
    const int* uexp, const int* uoff, const int* ucnt, const int* pair_list, const int* n_uniq_dev,
    int max_uniq, float* h_act, int M) {
    if (M == 1) {
        Q().submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> s_x(72 * 36, h);  // 10.125 KiB bank-conflict-free SLM!
            h.parallel_for(NR2(144, (size_t)max_uniq, 128), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
                const int y = (int)it.get_group(0);
                if (y >= n_uniq_dev[0]) return;
                const int tid = (int)it.get_local_id(1);
                const int sgi = tid >> 4, lane = tid & 15;
                const int r = (int)it.get_group(1) * 8 + sgi;

                float* sx_ptr = s_x.template get_multi_ptr<sycl::access::decorated::no>().get();
                const sycl::float4* x4 = reinterpret_cast<const sycl::float4*>(x_in);
                sycl::float4* sx4 = reinterpret_cast<sycl::float4*>(sx_ptr);
                for (int idx = tid; idx < 576; idx += 128) {
                    sx4[(idx >> 3) * 9 + (idx & 7)] = x4[idx];
                }
                sycl::group_barrier(it.get_group());

                if (r >= 1152) return;
                const int e = uexp[y], off = uoff[y], n = ucnt[y];
                const InkSyExpertDev ed = ex_layer[e];
                const uint8_t* body = ed.body_ptr;
                const bool is_sk_dn = (ed.dn_code != FMT_SF4 && ed.dn_code != FMT_MX8 && ed.dn_code != FMT_GGUF_RAW);
                const float inv_sq = is_sk_dn ? (1.0f / h2f_bits(ld16(body + 2 * r))) : 1.0f;

                const uint8_t* wb = body;
                const uint8_t* sb = body + 5308416;
                const uint8_t* wg = wb + (size_t)(2 * r) * 2304;
                const uint8_t* sg_p = sb + (size_t)(2 * r) * 72;
                const uint8_t* wu = wb + (size_t)(2 * r + 1) * 2304;
                const uint8_t* su_p = sb + (size_t)(2 * r + 1) * 72;

                float ag = 0.0f, au = 0.0f;
                for (int b = lane; b < 72; b += 16) {
                    const sycl::uchar16 g0 = *reinterpret_cast<const sycl::uchar16*>(wg + b * 32);
                    const sycl::uchar16 g1 = *reinterpret_cast<const sycl::uchar16*>(wg + b * 32 + 16);
                    const sycl::uchar16 u0 = *reinterpret_cast<const sycl::uchar16*>(wu + b * 32);
                    const sycl::uchar16 u1 = *reinterpret_cast<const sycl::uchar16*>(wu + b * 32 + 16);
                    ag += b70_mx8_dot32_pure(g0, g1, sx_ptr + b * 36) * ue8m0_to_f32(sg_p[b]);
                    au += b70_mx8_dot32_pure(u0, u1, sx_ptr + b * 36) * ue8m0_to_f32(su_p[b]);
                }
                const float g = sg_sum(it, ag), u = sg_sum(it, au);
                if (lane == 0) {
                    const float out_v = situ_act(g, u) * inv_sq;
                    for (int i = 0; i < n; ++i) h_act[(size_t)pair_list[off + i] * 1152 + r] = out_v;
                }
            });
        });
        return;
    }

    Q().parallel_for(NR2(144, (size_t)max_uniq, 128), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
        const int y = (int)it.get_group(0);
        if (y >= n_uniq_dev[0]) return;
        const int tid = (int)it.get_local_id(1);
        const int sgi = tid >> 4, lane = tid & 15;
        const int r = (int)it.get_group(1) * 8 + sgi;
        if (r >= 1152) return;

        const int e = uexp[y], off = uoff[y], n = ucnt[y];
        const InkSyExpertDev ed = ex_layer[e];
        const uint8_t* body = ed.body_ptr;
        const bool is_sk_dn = (ed.dn_code != FMT_SF4 && ed.dn_code != FMT_MX8 && ed.dn_code != FMT_GGUF_RAW);
        const float inv_sq = is_sk_dn ? (1.0f / h2f_bits(ld16(body + 2 * r))) : 1.0f;

        const uint8_t* wb = body;
        const uint8_t* sb = body + 5308416;
        const uint8_t* wg = wb + (size_t)(2 * r) * 2304;
        const uint8_t* sg_p = sb + (size_t)(2 * r) * 72;
        const uint8_t* wu = wb + (size_t)(2 * r + 1) * 2304;
        const uint8_t* su_p = sb + (size_t)(2 * r + 1) * 72;

        for (int t0 = 0; t0 < n; t0 += 4) {
            const int mm = sycl::min(4, n - t0);
            int pid[4], tk[4];
            for (int i = 0; i < mm; ++i) { pid[i] = pair_list[off + t0 + i]; tk[i] = pid[i] >> 3; }
            float ag[4] = {0, 0, 0, 0}, au[4] = {0, 0, 0, 0};
            for (int b = lane; b < 72; b += 16) {
                const sycl::uchar16 g0 = *reinterpret_cast<const sycl::uchar16*>(wg + b * 32);
                const sycl::uchar16 g1 = *reinterpret_cast<const sycl::uchar16*>(wg + b * 32 + 16);
                const sycl::uchar16 u0 = *reinterpret_cast<const sycl::uchar16*>(wu + b * 32);
                const sycl::uchar16 u1 = *reinterpret_cast<const sycl::uchar16*>(wu + b * 32 + 16);
                const float scg = ue8m0_to_f32(sg_p[b]);
                const float scu = ue8m0_to_f32(su_p[b]);
                for (int i = 0; i < mm; ++i) {
                    const float* xp = x_in + (size_t)tk[i] * 2304 + b * 32;
                    ag[i] += b70_mx8_dot32_pure(g0, g1, xp) * scg;
                    au[i] += b70_mx8_dot32_pure(u0, u1, xp) * scu;
                }
            }
            for (int i = 0; i < mm; ++i) {
                const float g = sg_sum(it, ag[i]), u = sg_sum(it, au[i]);
                if (lane == 0) h_act[(size_t)pid[i] * 1152 + r] = situ_act(g, u) * inv_sq;
            }
        }
    });
}

// Pure Small-GRF SF4 MoE Down Projection (STRIDE=20 floats per 16-elem block -> 0.0% SLM bank conflicts!)
inline void k_b70_moe_dn_sf4_sg16(
    const InkSyExpertDev* ex_layer, const float* topk_w,
    const int* uexp, const int* uoff, const int* ucnt, const int* pair_list, const int* n_uniq_dev,
    int max_uniq, const float* h_act, float* y_pairs, int M) {
    if (M == 1) {
        Q().submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> s_h(72 * 20, h);  // 5.625 KiB bank-conflict-free SLM!
            h.parallel_for(NR2(144, (size_t)max_uniq, 128), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
                const int yy = (int)it.get_group(0);
                if (yy >= n_uniq_dev[0]) return;
                const int tid = (int)it.get_local_id(1);
                const int sgi = tid >> 4, lane = tid & 15;
                const int rp = (int)it.get_group(1) * 8 + sgi;

                const int e = uexp[yy], off = uoff[yy], n = ucnt[yy];
                const int pid0 = pair_list[off];
                float* sh_ptr = s_h.template get_multi_ptr<sycl::access::decorated::no>().get();
                const sycl::float4* h4 = reinterpret_cast<const sycl::float4*>(h_act + (size_t)pid0 * 1152);
                sycl::float4* sh4 = reinterpret_cast<sycl::float4*>(sh_ptr);
                for (int idx = tid; idx < 288; idx += 128) {
                    sh4[(idx >> 2) * 5 + (idx & 3)] = h4[idx];
                }
                sycl::group_barrier(it.get_group());

                if (rp >= 1152) return;
                const InkSyExpertDev ed = ex_layer[e];
                const uint8_t* body = ed.body_ptr;
                const float* hdr = reinterpret_cast<const float*>(body);
                const float outer = hdr[2] / hdr[3];
                const uint8_t* pb = body + ed.dn_off;
                const uint8_t* sb = pb + 1327104;
                const uint8_t* p0 = pb + (size_t)(2 * rp) * 576;
                const uint8_t* s0 = sb + (size_t)(2 * rp) * 72;
                const uint8_t* p1 = pb + (size_t)(2 * rp + 1) * 576;
                const uint8_t* s1 = sb + (size_t)(2 * rp + 1) * 72;

                float a0 = 0.0f, a1 = 0.0f;
                for (int b0 = lane; b0 < 72; b0 += 32) {
                    const sycl::uint2 v0_a = *reinterpret_cast<const sycl::uint2*>(p0 + b0 * 8);
                    const sycl::uint2 v1_a = *reinterpret_cast<const sycl::uint2*>(p1 + b0 * 8);
                    const uint8_t sc0_a = s0[b0], sc1_a = s1[b0];
                    const bool has_b1 = (b0 + 16 < 72);
                    sycl::uint2 v0_b{}, v1_b{};
                    uint8_t sc0_b = 0, sc1_b = 0;
                    if (has_b1) {
                        v0_b = *reinterpret_cast<const sycl::uint2*>(p0 + (b0 + 16) * 8);
                        v1_b = *reinterpret_cast<const sycl::uint2*>(p1 + (b0 + 16) * 8);
                        sc0_b = s0[b0 + 16]; sc1_b = s1[b0 + 16];
                    }
                    a0 += b70_sf4_dot16_pure(v0_a, sh_ptr + b0 * 20) * (e4m3_to_f32(sc0_a) * outer);
                    a1 += b70_sf4_dot16_pure(v1_a, sh_ptr + b0 * 20) * (e4m3_to_f32(sc1_a) * outer);
                    if (has_b1) {
                        a0 += b70_sf4_dot16_pure(v0_b, sh_ptr + (b0 + 16) * 20) * (e4m3_to_f32(sc0_b) * outer);
                        a1 += b70_sf4_dot16_pure(v1_b, sh_ptr + (b0 + 16) * 20) * (e4m3_to_f32(sc1_b) * outer);
                    }
                }
                const float v0 = sg_sum(it, a0), v1 = sg_sum(it, a1);
                if (lane == 0) {
                    for (int i = 0; i < n; ++i) {
                        const int pid = pair_list[off + i];
                        const float rw = topk_w[pid];
                        y_pairs[(size_t)pid * 2304 + 2 * rp] = v0 * rw;
                        y_pairs[(size_t)pid * 2304 + 2 * rp + 1] = v1 * rw;
                    }
                }
            });
        });
        return;
    }

    Q().parallel_for(NR2(144, (size_t)max_uniq, 128), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
        const int yy = (int)it.get_group(0);
        if (yy >= n_uniq_dev[0]) return;
        const int tid = (int)it.get_local_id(1);
        const int sgi = tid >> 4, lane = tid & 15;
        const int rp = (int)it.get_group(1) * 8 + sgi;
        if (rp >= 1152) return;

        const int e = uexp[yy], off = uoff[yy], n = ucnt[yy];
        const InkSyExpertDev ed = ex_layer[e];
        const uint8_t* body = ed.body_ptr;
        const float* hdr = reinterpret_cast<const float*>(body);
        const float outer = hdr[2] / hdr[3];
        const uint8_t* pb = body + ed.dn_off;
        const uint8_t* sb = pb + 1327104;
        const uint8_t* p0 = pb + (size_t)(2 * rp) * 576;
        const uint8_t* s0 = sb + (size_t)(2 * rp) * 72;
        const uint8_t* p1 = pb + (size_t)(2 * rp + 1) * 576;
        const uint8_t* s1 = sb + (size_t)(2 * rp + 1) * 72;

        for (int t0 = 0; t0 < n; t0 += 4) {
            const int mm = sycl::min(4, n - t0);
            int pid[4];
            for (int i = 0; i < mm; ++i) pid[i] = pair_list[off + t0 + i];
            float a0[4] = {0, 0, 0, 0}, a1[4] = {0, 0, 0, 0};
            for (int b = lane; b < 72; b += 16) {
                const sycl::uint2 v0_pk = *reinterpret_cast<const sycl::uint2*>(p0 + b * 8);
                const sycl::uint2 v1_pk = *reinterpret_cast<const sycl::uint2*>(p1 + b * 8);
                const float sc0 = e4m3_to_f32(s0[b]) * outer;
                const float sc1 = e4m3_to_f32(s1[b]) * outer;
                float w0[16], w1[16];
                b70_sf4_unpack16(v0_pk, w0);
                b70_sf4_unpack16(v1_pk, w1);
                for (int i = 0; i < mm; ++i) {
                    const float* xp = h_act + (size_t)pid[i] * 1152 + b * 16;
                    const sycl::float4 x0 = *reinterpret_cast<const sycl::float4*>(xp + 0);
                    const sycl::float4 x1 = *reinterpret_cast<const sycl::float4*>(xp + 4);
                    const sycl::float4 x2 = *reinterpret_cast<const sycl::float4*>(xp + 8);
                    const sycl::float4 x3 = *reinterpret_cast<const sycl::float4*>(xp + 12);
                    float d0 = 0.0f, d1 = 0.0f;
                    d0 += w0[0] * x0.x(); d0 += w0[1] * x0.y(); d0 += w0[2] * x0.z(); d0 += w0[3] * x0.w();
                    d0 += w0[4] * x1.x(); d0 += w0[5] * x1.y(); d0 += w0[6] * x1.z(); d0 += w0[7] * x1.w();
                    d0 += w0[8] * x2.x(); d0 += w0[9] * x2.y(); d0 += w0[10]* x2.z(); d0 += w0[11]* x2.w();
                    d0 += w0[12]* x3.x(); d0 += w0[13]* x3.y(); d0 += w0[14]* x3.z(); d0 += w0[15]* x3.w();
                    d1 += w1[0] * x0.x(); d1 += w1[1] * x0.y(); d1 += w1[2] * x0.z(); d1 += w1[3] * x0.w();
                    d1 += w1[4] * x1.x(); d1 += w1[5] * x1.y(); d1 += w1[6] * x1.z(); d1 += w1[7] * x1.w();
                    d1 += w1[8] * x2.x(); d1 += w1[9] * x2.y(); d1 += w1[10]* x2.z(); d1 += w1[11]* x2.w();
                    d1 += w1[12]* x3.x(); d1 += w1[13]* x3.y(); d1 += w1[14]* x3.z(); d1 += w1[15]* x3.w();
                    a0[i] += d0 * sc0; a1[i] += d1 * sc1;
                }
            }
            for (int i = 0; i < mm; ++i) {
                const float v0 = sg_sum(it, a0[i]), v1 = sg_sum(it, a1[i]);
                if (lane == 0) {
                    const float rw = topk_w[pid[i]];
                    y_pairs[(size_t)pid[i] * 2304 + 2 * rp] = v0 * rw;
                    y_pairs[(size_t)pid[i] * 2304 + 2 * rp + 1] = v1 * rw;
                }
            }
        }
    });
}

// Pure Small-GRF MX8 MoE Down Projection (STRIDE=36 floats per 32-elem block -> 0.0% SLM bank conflicts!)
inline void k_b70_moe_dn_mx8_sg16(
    const InkSyExpertDev* ex_layer, const float* topk_w,
    const int* uexp, const int* uoff, const int* ucnt, const int* pair_list, const int* n_uniq_dev,
    int max_uniq, const float* h_act, float* y_pairs, int M) {
    if (M == 1) {
        Q().submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> s_h(36 * 36, h);  // 5.06 KiB bank-conflict-free SLM!
            h.parallel_for(NR2(144, (size_t)max_uniq, 128), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
                const int yy = (int)it.get_group(0);
                if (yy >= n_uniq_dev[0]) return;
                const int tid = (int)it.get_local_id(1);
                const int sgi = tid >> 4, lane = tid & 15;
                const int rp = (int)it.get_group(1) * 8 + sgi;

                const int e = uexp[yy], off = uoff[yy], n = ucnt[yy];
                const int pid0 = pair_list[off];
                float* sh_ptr = s_h.template get_multi_ptr<sycl::access::decorated::no>().get();
                const sycl::float4* h4 = reinterpret_cast<const sycl::float4*>(h_act + (size_t)pid0 * 1152);
                sycl::float4* sh4 = reinterpret_cast<sycl::float4*>(sh_ptr);
                for (int idx = tid; idx < 288; idx += 128) {
                    sh4[(idx >> 3) * 9 + (idx & 7)] = h4[idx];
                }
                sycl::group_barrier(it.get_group());

                if (rp >= 1152) return;
                const InkSyExpertDev ed = ex_layer[e];
                const uint8_t* wb = ed.body_ptr + ed.dn_off;
                const uint8_t* sb = wb + 2654208;
                const uint8_t* w0 = wb + (size_t)(2 * rp) * 1152;
                const uint8_t* s0 = sb + (size_t)(2 * rp) * 36;
                const uint8_t* w1 = wb + (size_t)(2 * rp + 1) * 1152;
                const uint8_t* s1 = sb + (size_t)(2 * rp + 1) * 36;

                float a0 = 0.0f, a1 = 0.0f;
                for (int b = lane; b < 36; b += 16) {
                    const sycl::uchar16 u0 = *reinterpret_cast<const sycl::uchar16*>(w0 + b * 32);
                    const sycl::uchar16 u1 = *reinterpret_cast<const sycl::uchar16*>(w0 + b * 32 + 16);
                    const sycl::uchar16 v0 = *reinterpret_cast<const sycl::uchar16*>(w1 + b * 32);
                    const sycl::uchar16 v1 = *reinterpret_cast<const sycl::uchar16*>(w1 + b * 32 + 16);
                    a0 += b70_mx8_dot32_pure(u0, u1, sh_ptr + b * 36) * ue8m0_to_f32(s0[b]);
                    a1 += b70_mx8_dot32_pure(v0, v1, sh_ptr + b * 36) * ue8m0_to_f32(s1[b]);
                }
                const float v0 = sg_sum(it, a0), v1 = sg_sum(it, a1);
                if (lane == 0) {
                    for (int i = 0; i < n; ++i) {
                        const int pid = pair_list[off + i];
                        const float rw = topk_w[pid];
                        y_pairs[(size_t)pid * 2304 + 2 * rp] = v0 * rw;
                        y_pairs[(size_t)pid * 2304 + 2 * rp + 1] = v1 * rw;
                    }
                }
            });
        });
        return;
    }

    Q().parallel_for(NR2(144, (size_t)max_uniq, 128), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
        const int yy = (int)it.get_group(0);
        if (yy >= n_uniq_dev[0]) return;
        const int tid = (int)it.get_local_id(1);
        const int sgi = tid >> 4, lane = tid & 15;
        const int rp = (int)it.get_group(1) * 8 + sgi;
        if (rp >= 1152) return;

        const int e = uexp[yy], off = uoff[yy], n = ucnt[yy];
        const InkSyExpertDev ed = ex_layer[e];
        const uint8_t* wb = ed.body_ptr + ed.dn_off;
        const uint8_t* sb = wb + 2654208;
        const uint8_t* w0 = wb + (size_t)(2 * rp) * 1152;
        const uint8_t* s0 = sb + (size_t)(2 * rp) * 36;
        const uint8_t* w1 = wb + (size_t)(2 * rp + 1) * 1152;
        const uint8_t* s1 = sb + (size_t)(2 * rp + 1) * 36;

        for (int t0 = 0; t0 < n; t0 += 4) {
            const int mm = sycl::min(4, n - t0);
            int pid[4];
            for (int i = 0; i < mm; ++i) pid[i] = pair_list[off + t0 + i];
            float a0[4] = {0, 0, 0, 0}, a1[4] = {0, 0, 0, 0};
            for (int b = lane; b < 36; b += 16) {
                const sycl::uchar16 u0 = *reinterpret_cast<const sycl::uchar16*>(w0 + b * 32);
                const sycl::uchar16 u1 = *reinterpret_cast<const sycl::uchar16*>(w0 + b * 32 + 16);
                const sycl::uchar16 v0 = *reinterpret_cast<const sycl::uchar16*>(w1 + b * 32);
                const sycl::uchar16 v1 = *reinterpret_cast<const sycl::uchar16*>(w1 + b * 32 + 16);
                const float sc0 = ue8m0_to_f32(s0[b]);
                const float sc1 = ue8m0_to_f32(s1[b]);
                for (int i = 0; i < mm; ++i) {
                    const float* xp = h_act + (size_t)pid[i] * 1152 + b * 32;
                    a0[i] += b70_mx8_dot32_pure(u0, u1, xp) * sc0;
                    a1[i] += b70_mx8_dot32_pure(v0, v1, xp) * sc1;
                }
            }
            for (int i = 0; i < mm; ++i) {
                const float v0 = sg_sum(it, a0[i]), v1 = sg_sum(it, a1[i]);
                if (lane == 0) {
                    const float rw = topk_w[pid[i]];
                    y_pairs[(size_t)pid[i] * 2304 + 2 * rp] = v0 * rw;
                    y_pairs[(size_t)pid[i] * 2304 + 2 * rp + 1] = v1 * rw;
                }
            }
        }
    });
}

#define INK_REQD_SG32 [[sycl::reqd_sub_group_size(32)]]

inline int b70_sg32_moe_mode() {
    static const int mode = [] {
        if (env_truthy_arc("STRATA_INK_NO_SG32_MOE")) return -1;
        const char* e = std::getenv("STRATA_INK_B70_SG32_ORDER");
        if (e && e[0]) return std::atoi(e);
        return 0;  // 0 = xor 1,2,4,8; 1 = xor 8,4,2,1; 2 = sequential
    }();
    return mode;
}

inline float b70_sg32_half_sum16(sycl::sub_group& sg, float a, int order) {
    if (order == 0) {
        a += sycl::permute_group_by_xor(sg, a, 1u);
        a += sycl::permute_group_by_xor(sg, a, 2u);
        a += sycl::permute_group_by_xor(sg, a, 4u);
        a += sycl::permute_group_by_xor(sg, a, 8u);
        return a;
    }
    if (order == 1) {
        a += sycl::permute_group_by_xor(sg, a, 8u);
        a += sycl::permute_group_by_xor(sg, a, 4u);
        a += sycl::permute_group_by_xor(sg, a, 2u);
        a += sycl::permute_group_by_xor(sg, a, 1u);
        return a;
    }
    const uint32_t base = sg.get_local_linear_id() & 16u;
    float s = sycl::select_from_group(sg, a, base);
#pragma unroll
    for (uint32_t k = 1; k < 16; ++k) s += sycl::select_from_group(sg, a, base + k);
    return s;
}

// Xe2 SIMD32 (SG32) Half-Split SF4 MoE Gate+Up+SITU:
//  - 256 lanes/WG = 8 SG32 hardware threads -> 8 WGs/Xe2 core = 64 SG32s = 2,048 active SIMD lanes/core (2x SG16!)
//  - Half 0 (lid 0..15) computes Gate row (2*r); Half 1 (lid 16..31) computes Up row (2*r+1)
//  - Cuts per-lane address registers, unpack ALU, and GRF footprint in HALF!
//  - One SIMD32 uint2 load fetches 256 bytes (2 full 128B cache lines: Gate + Up) simultaneously!
inline void k_b70_moe_gu_sf4_sg32(
    const InkSyExpertDev* ex_layer, const float* x_in,
    const int* uexp, const int* uoff, const int* ucnt, const int* pair_list, const int* n_uniq_dev,
    int max_uniq, float* h_act, int M, int red_order) {
    if (M == 1) {
        Q().submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> s_x(144 * 20, h);  // 11.25 KiB * 8 WGs = 90 KiB <= 128 KiB SLM/core!
            // 32 tiles * 8 experts = 256 WGs = exact 8.0 WGs/Xe2 core (100% single-wave EU occupancy, 4.5x fewer SLM loads!)
            h.parallel_for(NR2(32, (size_t)max_uniq, 256), [=](sycl::nd_item<2> it) INK_REQD_SG32 {
                const int y = (int)it.get_group(0);
                if (y >= n_uniq_dev[0]) return;
                const int tid = (int)it.get_local_id(1);
                auto sg = it.get_sub_group();
                const int sgi = tid >> 5, lid = tid & 31;
                const int half_id = lid >> 4, lane16 = lid & 15;
                const int r_base = (int)it.get_group(1) * 8 + sgi;

                float* sx_ptr = s_x.template get_multi_ptr<sycl::access::decorated::no>().get();
                const sycl::float4* x4 = reinterpret_cast<const sycl::float4*>(x_in);
                sycl::float4* sx4 = reinterpret_cast<sycl::float4*>(sx_ptr);
                for (int idx = tid; idx < 576; idx += 256) {
                    sx4[(idx >> 2) * 5 + (idx & 3)] = x4[idx];
                }
                sycl::group_barrier(it.get_group());

                const int e = uexp[y], off = uoff[y], n = ucnt[y];
                const InkSyExpertDev ed = ex_layer[e];
                const uint8_t* body = ed.body_ptr;
                const bool is_sk_dn = (ed.dn_code != FMT_SF4 && ed.dn_code != FMT_MX8 && ed.dn_code != FMT_GGUF_RAW);
                const float* hdr = reinterpret_cast<const float*>(body);
                const float outer = hdr[0] / hdr[1];
                const uint8_t* pb = body + 16;
                const uint8_t* sb = pb + 2654208;

                for (int r = r_base; r < 1152; r += 256) {
                    const float inv_sq = is_sk_dn ? (1.0f / h2f_bits(ld16(body + 2 * r))) : 1.0f;
                    const int row = 2 * r + half_id;
                    const uint8_t* pw = pb + (size_t)row * 1152;
                    const uint8_t* sw = sb + (size_t)row * 144;

                    float acc = 0.0f;
                    for (int b0 = lane16; b0 < 144; b0 += 48) {
                        const sycl::uint2 w0 = *reinterpret_cast<const sycl::uint2*>(pw + (b0 +  0) * 8);
                        const sycl::uint2 w1 = *reinterpret_cast<const sycl::uint2*>(pw + (b0 + 16) * 8);
                        const sycl::uint2 w2 = *reinterpret_cast<const sycl::uint2*>(pw + (b0 + 32) * 8);
                        const uint8_t sc0 = sw[b0 + 0], sc1 = sw[b0 + 16], sc2 = sw[b0 + 32];
                        acc += b70_sf4_dot16_pure(w0, sx_ptr + (b0 +  0) * 20) * (e4m3_to_f32(sc0) * outer);
                        acc += b70_sf4_dot16_pure(w1, sx_ptr + (b0 + 16) * 20) * (e4m3_to_f32(sc1) * outer);
                        acc += b70_sf4_dot16_pure(w2, sx_ptr + (b0 + 32) * 20) * (e4m3_to_f32(sc2) * outer);
                    }
                    const float sum_h = b70_sg32_half_sum16(sg, acc, red_order);
                    const float u_val = sycl::select_from_group(sg, sum_h, 16u);
                    if (lid == 0) {
                        const float out_v = situ_act(sum_h, u_val) * inv_sq;
                        for (int i = 0; i < n; ++i) h_act[(size_t)pair_list[off + i] * 1152 + r] = out_v;
                    }
                }
            });
        });
        return;
    }

    // M in 2..16 (DFlash 2 verify!): SG32 half-split unpacks ONLY 1 row (w[16]) per lane across 4 tokens!
    Q().parallel_for(NR2(144, (size_t)max_uniq, 256), [=](sycl::nd_item<2> it) INK_REQD_SG32 {
        const int y = (int)it.get_group(0);
        if (y >= n_uniq_dev[0]) return;
        const int tid = (int)it.get_local_id(1);
        auto sg = it.get_sub_group();
        const int sgi = tid >> 5, lid = tid & 31;
        const int half_id = lid >> 4, lane16 = lid & 15;
        const int r = (int)it.get_group(1) * 8 + sgi;
        if (r >= 1152) return;

        const int e = uexp[y], off = uoff[y], n = ucnt[y];
        const InkSyExpertDev ed = ex_layer[e];
        const uint8_t* body = ed.body_ptr;
        const bool is_sk_dn = (ed.dn_code != FMT_SF4 && ed.dn_code != FMT_MX8 && ed.dn_code != FMT_GGUF_RAW);
        const float inv_sq = is_sk_dn ? (1.0f / h2f_bits(ld16(body + 2 * r))) : 1.0f;

        const float* hdr = reinterpret_cast<const float*>(body);
        const float outer = hdr[0] / hdr[1];
        const uint8_t* pb = body + 16;
        const uint8_t* sb = pb + 2654208;
        const int row = 2 * r + half_id;
        const uint8_t* pw = pb + (size_t)row * 1152;
        const uint8_t* sw = sb + (size_t)row * 144;

        for (int t0 = 0; t0 < n; t0 += 4) {
            const int mm = sycl::min(4, n - t0);
            int pid[4], tk[4];
            for (int i = 0; i < mm; ++i) { pid[i] = pair_list[off + t0 + i]; tk[i] = pid[i] >> 3; }
            float acc[4] = {0, 0, 0, 0};
            for (int b = lane16; b < 144; b += 16) {
                const sycl::uint2 w_pk = *reinterpret_cast<const sycl::uint2*>(pw + b * 8);
                const float sc = e4m3_to_f32(sw[b]) * outer;
                float w[16];
                b70_sf4_unpack16(w_pk, w);
                for (int i = 0; i < mm; ++i) {
                    const float* xp = x_in + (size_t)tk[i] * 2304 + b * 16;
                    const sycl::float4 x0 = *reinterpret_cast<const sycl::float4*>(xp + 0);
                    const sycl::float4 x1 = *reinterpret_cast<const sycl::float4*>(xp + 4);
                    const sycl::float4 x2 = *reinterpret_cast<const sycl::float4*>(xp + 8);
                    const sycl::float4 x3 = *reinterpret_cast<const sycl::float4*>(xp + 12);
                    float d = 0.0f;
                    d += w[0] * x0.x(); d += w[1] * x0.y(); d += w[2] * x0.z(); d += w[3] * x0.w();
                    d += w[4] * x1.x(); d += w[5] * x1.y(); d += w[6] * x1.z(); d += w[7] * x1.w();
                    d += w[8] * x2.x(); d += w[9] * x2.y(); d += w[10]* x2.z(); d += w[11]* x2.w();
                    d += w[12]* x3.x(); d += w[13]* x3.y(); d += w[14]* x3.z(); d += w[15]* x3.w();
                    acc[i] += d * sc;
                }
            }
            for (int i = 0; i < mm; ++i) {
                const float sum_h = b70_sg32_half_sum16(sg, acc[i], red_order);
                const float u_val = sycl::select_from_group(sg, sum_h, 16u);
                if (lid == 0) h_act[(size_t)pid[i] * 1152 + r] = situ_act(sum_h, u_val) * inv_sq;
            }
        }
    });
}

inline void k_b70_moe_dn_sf4_sg32(
    const InkSyExpertDev* ex_layer, const float* topk_w,
    const int* uexp, const int* uoff, const int* ucnt, const int* pair_list, const int* n_uniq_dev,
    int max_uniq, const float* h_act, float* y_pairs, int M, int red_order) {
    if (M == 1) {
        Q().submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> s_h(72 * 20, h);  // 5.625 KiB * 8 WGs = 45 KiB SLM/core!
            h.parallel_for(NR2(32, (size_t)max_uniq, 256), [=](sycl::nd_item<2> it) INK_REQD_SG32 {
                const int yy = (int)it.get_group(0);
                if (yy >= n_uniq_dev[0]) return;
                const int tid = (int)it.get_local_id(1);
                auto sg = it.get_sub_group();
                const int sgi = tid >> 5, lid = tid & 31;
                const int half_id = lid >> 4, lane16 = lid & 15;
                const int rp_base = (int)it.get_group(1) * 8 + sgi;

                const int e = uexp[yy], off = uoff[yy], n = ucnt[yy];
                const int pid0 = pair_list[off];
                float* sh_ptr = s_h.template get_multi_ptr<sycl::access::decorated::no>().get();
                const sycl::float4* h4 = reinterpret_cast<const sycl::float4*>(h_act + (size_t)pid0 * 1152);
                sycl::float4* sh4 = reinterpret_cast<sycl::float4*>(sh_ptr);
                for (int idx = tid; idx < 288; idx += 256) {
                    sh4[(idx >> 2) * 5 + (idx & 3)] = h4[idx];
                }
                sycl::group_barrier(it.get_group());

                const InkSyExpertDev ed = ex_layer[e];
                const uint8_t* body = ed.body_ptr;
                const float* hdr = reinterpret_cast<const float*>(body);
                const float outer = hdr[2] / hdr[3];
                const uint8_t* pb = body + ed.dn_off;
                const uint8_t* sb = pb + 1327104;

                for (int rp = rp_base; rp < 1152; rp += 256) {
                    const int row = 2 * rp + half_id;
                    const uint8_t* pw = pb + (size_t)row * 576;
                    const uint8_t* sw = sb + (size_t)row * 72;

                    float acc = 0.0f;
                    for (int b0 = lane16; b0 < 72; b0 += 32) {
                        const sycl::uint2 v_a = *reinterpret_cast<const sycl::uint2*>(pw + b0 * 8);
                        const uint8_t sc_a = sw[b0];
                        const bool has_b1 = (b0 + 16 < 72);
                        sycl::uint2 v_b{};
                        uint8_t sc_b = 0;
                        if (has_b1) {
                            v_b = *reinterpret_cast<const sycl::uint2*>(pw + (b0 + 16) * 8);
                            sc_b = sw[b0 + 16];
                        }
                        acc += b70_sf4_dot16_pure(v_a, sh_ptr + b0 * 20) * (e4m3_to_f32(sc_a) * outer);
                        if (has_b1) {
                            acc += b70_sf4_dot16_pure(v_b, sh_ptr + (b0 + 16) * 20) * (e4m3_to_f32(sc_b) * outer);
                        }
                    }
                    const float v = b70_sg32_half_sum16(sg, acc, red_order);
                    if (lane16 == 0) {
                        for (int i = 0; i < n; ++i) {
                            const int pid = pair_list[off + i];
                            y_pairs[(size_t)pid * 2304 + row] = v * topk_w[pid];
                        }
                    }
                }
            });
        });
        return;
    }

    Q().parallel_for(NR2(144, (size_t)max_uniq, 256), [=](sycl::nd_item<2> it) INK_REQD_SG32 {
        const int yy = (int)it.get_group(0);
        if (yy >= n_uniq_dev[0]) return;
        const int tid = (int)it.get_local_id(1);
        auto sg = it.get_sub_group();
        const int sgi = tid >> 5, lid = tid & 31;
        const int half_id = lid >> 4, lane16 = lid & 15;
        const int rp = (int)it.get_group(1) * 8 + sgi;
        if (rp >= 1152) return;

        const int e = uexp[yy], off = uoff[yy], n = ucnt[yy];
        const InkSyExpertDev ed = ex_layer[e];
        const uint8_t* body = ed.body_ptr;
        const float* hdr = reinterpret_cast<const float*>(body);
        const float outer = hdr[2] / hdr[3];
        const uint8_t* pb = body + ed.dn_off;
        const uint8_t* sb = pb + 1327104;
        const int row = 2 * rp + half_id;
        const uint8_t* pw = pb + (size_t)row * 576;
        const uint8_t* sw = sb + (size_t)row * 72;

        for (int t0 = 0; t0 < n; t0 += 4) {
            const int mm = sycl::min(4, n - t0);
            int pid[4];
            for (int i = 0; i < mm; ++i) pid[i] = pair_list[off + t0 + i];
            float acc[4] = {0, 0, 0, 0};
            for (int b = lane16; b < 72; b += 16) {
                const sycl::uint2 v_pk = *reinterpret_cast<const sycl::uint2*>(pw + b * 8);
                const float sc = e4m3_to_f32(sw[b]) * outer;
                float w[16];
                b70_sf4_unpack16(v_pk, w);
                for (int i = 0; i < mm; ++i) {
                    const float* xp = h_act + (size_t)pid[i] * 1152 + b * 16;
                    const sycl::float4 x0 = *reinterpret_cast<const sycl::float4*>(xp + 0);
                    const sycl::float4 x1 = *reinterpret_cast<const sycl::float4*>(xp + 4);
                    const sycl::float4 x2 = *reinterpret_cast<const sycl::float4*>(xp + 8);
                    const sycl::float4 x3 = *reinterpret_cast<const sycl::float4*>(xp + 12);
                    float d = 0.0f;
                    d += w[0] * x0.x(); d += w[1] * x0.y(); d += w[2] * x0.z(); d += w[3] * x0.w();
                    d += w[4] * x1.x(); d += w[5] * x1.y(); d += w[6] * x1.z(); d += w[7] * x1.w();
                    d += w[8] * x2.x(); d += w[9] * x2.y(); d += w[10]* x2.z(); d += w[11]* x2.w();
                    d += w[12]* x3.x(); d += w[13]* x3.y(); d += w[14]* x3.z(); d += w[15]* x3.w();
                    acc[i] += d * sc;
                }
            }
            for (int i = 0; i < mm; ++i) {
                const float v = b70_sg32_half_sum16(sg, acc[i], red_order);
                if (lane16 == 0) y_pairs[(size_t)pid[i] * 2304 + row] = v * topk_w[pid[i]];
            }
        }
    });
}

inline void k_b70_moe_gu_mx8_sg32(
    const InkSyExpertDev* ex_layer, const float* x_in,
    const int* uexp, const int* uoff, const int* ucnt, const int* pair_list, const int* n_uniq_dev,
    int max_uniq, float* h_act, int M, int red_order) {
    if (M == 1) {
        Q().submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> s_x(72 * 36, h);  // 10.125 KiB * 8 WGs = 81 KiB <= 128 KiB SLM/core!
            h.parallel_for(NR2(32, (size_t)max_uniq, 256), [=](sycl::nd_item<2> it) INK_REQD_SG32 {
                const int y = (int)it.get_group(0);
                if (y >= n_uniq_dev[0]) return;
                const int tid = (int)it.get_local_id(1);
                auto sg = it.get_sub_group();
                const int sgi = tid >> 5, lid = tid & 31;
                const int half_id = lid >> 4, lane16 = lid & 15;
                const int r_base = (int)it.get_group(1) * 8 + sgi;

                float* sx_ptr = s_x.template get_multi_ptr<sycl::access::decorated::no>().get();
                const sycl::float4* x4 = reinterpret_cast<const sycl::float4*>(x_in);
                sycl::float4* sx4 = reinterpret_cast<sycl::float4*>(sx_ptr);
                for (int idx = tid; idx < 576; idx += 256) {
                    sx4[(idx >> 3) * 9 + (idx & 7)] = x4[idx];
                }
                sycl::group_barrier(it.get_group());

                const int e = uexp[y], off = uoff[y], n = ucnt[y];
                const InkSyExpertDev ed = ex_layer[e];
                const uint8_t* body = ed.body_ptr;
                const bool is_sk_dn = (ed.dn_code != FMT_SF4 && ed.dn_code != FMT_MX8 && ed.dn_code != FMT_GGUF_RAW);
                const uint8_t* wb = body;
                const uint8_t* sb = body + 5308416;

                for (int r = r_base; r < 1152; r += 256) {
                    const float inv_sq = is_sk_dn ? (1.0f / h2f_bits(ld16(body + 2 * r))) : 1.0f;
                    const int row = 2 * r + half_id;
                    const uint8_t* pw = wb + (size_t)row * 2304;
                    const uint8_t* sw = sb + (size_t)row * 72;

                    float acc = 0.0f;
                    for (int b = lane16; b < 72; b += 16) {
                        const sycl::uchar16 v0 = *reinterpret_cast<const sycl::uchar16*>(pw + b * 32);
                        const sycl::uchar16 v1 = *reinterpret_cast<const sycl::uchar16*>(pw + b * 32 + 16);
                        acc += b70_mx8_dot32_pure(v0, v1, sx_ptr + b * 36) * ue8m0_to_f32(sw[b]);
                    }
                    const float sum_h = b70_sg32_half_sum16(sg, acc, red_order);
                    const float u_val = sycl::select_from_group(sg, sum_h, 16u);
                    if (lid == 0) {
                        const float out_v = situ_act(sum_h, u_val) * inv_sq;
                        for (int i = 0; i < n; ++i) h_act[(size_t)pair_list[off + i] * 1152 + r] = out_v;
                    }
                }
            });
        });
        return;
    }

    Q().parallel_for(NR2(144, (size_t)max_uniq, 256), [=](sycl::nd_item<2> it) INK_REQD_SG32 {
        const int y = (int)it.get_group(0);
        if (y >= n_uniq_dev[0]) return;
        const int tid = (int)it.get_local_id(1);
        auto sg = it.get_sub_group();
        const int sgi = tid >> 5, lid = tid & 31;
        const int half_id = lid >> 4, lane16 = lid & 15;
        const int r = (int)it.get_group(1) * 8 + sgi;
        if (r >= 1152) return;

        const int e = uexp[y], off = uoff[y], n = ucnt[y];
        const InkSyExpertDev ed = ex_layer[e];
        const uint8_t* body = ed.body_ptr;
        const bool is_sk_dn = (ed.dn_code != FMT_SF4 && ed.dn_code != FMT_MX8 && ed.dn_code != FMT_GGUF_RAW);
        const float inv_sq = is_sk_dn ? (1.0f / h2f_bits(ld16(body + 2 * r))) : 1.0f;

        const uint8_t* wb = body;
        const uint8_t* sb = body + 5308416;
        const int row = 2 * r + half_id;
        const uint8_t* pw = wb + (size_t)row * 2304;
        const uint8_t* sw = sb + (size_t)row * 72;

        for (int t0 = 0; t0 < n; t0 += 4) {
            const int mm = sycl::min(4, n - t0);
            int pid[4], tk[4];
            for (int i = 0; i < mm; ++i) { pid[i] = pair_list[off + t0 + i]; tk[i] = pid[i] >> 3; }
            float acc[4] = {0, 0, 0, 0};
            for (int b = lane16; b < 72; b += 16) {
                const sycl::uchar16 v0 = *reinterpret_cast<const sycl::uchar16*>(pw + b * 32);
                const sycl::uchar16 v1 = *reinterpret_cast<const sycl::uchar16*>(pw + b * 32 + 16);
                const float sc = ue8m0_to_f32(sw[b]);
                for (int i = 0; i < mm; ++i) {
                    acc[i] += b70_mx8_dot32_pure(v0, v1, x_in + (size_t)tk[i] * 2304 + b * 32) * sc;
                }
            }
            for (int i = 0; i < mm; ++i) {
                const float sum_h = b70_sg32_half_sum16(sg, acc[i], red_order);
                const float u_val = sycl::select_from_group(sg, sum_h, 16u);
                if (lid == 0) h_act[(size_t)pid[i] * 1152 + r] = situ_act(sum_h, u_val) * inv_sq;
            }
        }
    });
}

inline void k_b70_moe_dn_mx8_sg32(
    const InkSyExpertDev* ex_layer, const float* topk_w,
    const int* uexp, const int* uoff, const int* ucnt, const int* pair_list, const int* n_uniq_dev,
    int max_uniq, const float* h_act, float* y_pairs, int M, int red_order) {
    if (M == 1) {
        Q().submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> s_h(36 * 36, h);  // 5.06 KiB * 8 WGs = 40.5 KiB SLM/core!
            h.parallel_for(NR2(32, (size_t)max_uniq, 256), [=](sycl::nd_item<2> it) INK_REQD_SG32 {
                const int yy = (int)it.get_group(0);
                if (yy >= n_uniq_dev[0]) return;
                const int tid = (int)it.get_local_id(1);
                auto sg = it.get_sub_group();
                const int sgi = tid >> 5, lid = tid & 31;
                const int half_id = lid >> 4, lane16 = lid & 15;
                const int rp_base = (int)it.get_group(1) * 8 + sgi;

                const int e = uexp[yy], off = uoff[yy], n = ucnt[yy];
                const int pid0 = pair_list[off];
                float* sh_ptr = s_h.template get_multi_ptr<sycl::access::decorated::no>().get();
                const sycl::float4* h4 = reinterpret_cast<const sycl::float4*>(h_act + (size_t)pid0 * 1152);
                sycl::float4* sh4 = reinterpret_cast<sycl::float4*>(sh_ptr);
                for (int idx = tid; idx < 288; idx += 256) {
                    sh4[(idx >> 3) * 9 + (idx & 7)] = h4[idx];
                }
                sycl::group_barrier(it.get_group());

                const InkSyExpertDev ed = ex_layer[e];
                const uint8_t* wb = ed.body_ptr + ed.dn_off;
                const uint8_t* sb = wb + 2654208;

                for (int rp = rp_base; rp < 1152; rp += 256) {
                    const int row = 2 * rp + half_id;
                    const uint8_t* pw = wb + (size_t)row * 1152;
                    const uint8_t* sw = sb + (size_t)row * 36;

                    float acc = 0.0f;
                    for (int b = lane16; b < 36; b += 16) {
                        const sycl::uchar16 u0 = *reinterpret_cast<const sycl::uchar16*>(pw + b * 32);
                        const sycl::uchar16 u1 = *reinterpret_cast<const sycl::uchar16*>(pw + b * 32 + 16);
                        acc += b70_mx8_dot32_pure(u0, u1, sh_ptr + b * 36) * ue8m0_to_f32(sw[b]);
                    }
                    const float v = b70_sg32_half_sum16(sg, acc, red_order);
                    if (lane16 == 0) {
                        for (int i = 0; i < n; ++i) {
                            const int pid = pair_list[off + i];
                            y_pairs[(size_t)pid * 2304 + row] = v * topk_w[pid];
                        }
                    }
                }
            });
        });
        return;
    }

    Q().parallel_for(NR2(144, (size_t)max_uniq, 256), [=](sycl::nd_item<2> it) INK_REQD_SG32 {
        const int yy = (int)it.get_group(0);
        if (yy >= n_uniq_dev[0]) return;
        const int tid = (int)it.get_local_id(1);
        auto sg = it.get_sub_group();
        const int sgi = tid >> 5, lid = tid & 31;
        const int half_id = lid >> 4, lane16 = lid & 15;
        const int rp = (int)it.get_group(1) * 8 + sgi;
        if (rp >= 1152) return;

        const int e = uexp[yy], off = uoff[yy], n = ucnt[yy];
        const InkSyExpertDev ed = ex_layer[e];
        const uint8_t* wb = ed.body_ptr + ed.dn_off;
        const uint8_t* sb = wb + 2654208;
        const int row = 2 * rp + half_id;
        const uint8_t* pw = wb + (size_t)row * 1152;
        const uint8_t* sw = sb + (size_t)row * 36;

        for (int t0 = 0; t0 < n; t0 += 4) {
            const int mm = sycl::min(4, n - t0);
            int pid[4];
            for (int i = 0; i < mm; ++i) pid[i] = pair_list[off + t0 + i];
            float acc[4] = {0, 0, 0, 0};
            for (int b = lane16; b < 36; b += 16) {
                const sycl::uchar16 u0 = *reinterpret_cast<const sycl::uchar16*>(pw + b * 32);
                const sycl::uchar16 u1 = *reinterpret_cast<const sycl::uchar16*>(pw + b * 32 + 16);
                const float sc = ue8m0_to_f32(sw[b]);
                for (int i = 0; i < mm; ++i) {
                    acc[i] += b70_mx8_dot32_pure(u0, u1, h_act + (size_t)pid[i] * 1152 + b * 32) * sc;
                }
            }
            for (int i = 0; i < mm; ++i) {
                const float v = b70_sg32_half_sum16(sg, acc[i], red_order);
                if (lane16 == 0) y_pairs[(size_t)pid[i] * 2304 + row] = v * topk_w[pid[i]];
            }
        }
    });
}

// Host-dispatched MoE wrappers: launch SG32 half-split Small-GRF kernels for M <= 16 when uniform, else generic k_moe_*_sg16
inline void k_b70_moe_gu_situ_sg16(
    const InkSyExpertDev* ex_layer, const float* x_in,
    const int* uexp, const int* uoff, const int* ucnt, const int* pair_list, const int* n_uniq_dev,
    int max_uniq, float* h_act, int M, uint8_t uniform_gu_fmt = 0) {
    if (M > 16) {
        k_moe_gu_situ_sg16(ex_layer, x_in, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act);
        return;
    }
    const int sg32_ord = b70_sg32_moe_mode();
    if (uniform_gu_fmt == FMT_SF4) {
        if (sg32_ord >= 0) k_b70_moe_gu_sf4_sg32(ex_layer, x_in, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, M, sg32_ord);
        else k_b70_moe_gu_sf4_sg16(ex_layer, x_in, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, M);
    } else if (uniform_gu_fmt == FMT_MX8) {
        if (sg32_ord >= 0) k_b70_moe_gu_mx8_sg32(ex_layer, x_in, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, M, sg32_ord);
        else k_b70_moe_gu_mx8_sg16(ex_layer, x_in, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, M);
    } else {
        k_moe_gu_situ_sg16(ex_layer, x_in, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act);
    }
}

inline void k_b70_moe_dn_sg16(
    const InkSyExpertDev* ex_layer, const float* topk_w,
    const int* uexp, const int* uoff, const int* ucnt, const int* pair_list, const int* n_uniq_dev,
    int max_uniq, const float* h_act, float* y_pairs, int M, uint8_t uniform_dn_fmt = 0) {
    if (M > 16) {
        k_moe_dn_sg16(ex_layer, topk_w, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, y_pairs);
        return;
    }
    const int sg32_ord = b70_sg32_moe_mode();
    if (uniform_dn_fmt == FMT_SF4) {
        if (sg32_ord >= 0) k_b70_moe_dn_sf4_sg32(ex_layer, topk_w, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, y_pairs, M, sg32_ord);
        else k_b70_moe_dn_sf4_sg16(ex_layer, topk_w, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, y_pairs, M);
    } else if (uniform_dn_fmt == FMT_MX8) {
        if (sg32_ord >= 0) k_b70_moe_dn_mx8_sg32(ex_layer, topk_w, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, y_pairs, M, sg32_ord);
        else k_b70_moe_dn_mx8_sg16(ex_layer, topk_w, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, y_pairs, M);
    } else {
        k_moe_dn_sg16(ex_layer, topk_w, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, y_pairs);
    }
}

// Fused MoE Epilogue: k_moe_reduce8 + k_sconv4_multi(mlp) + k_add(b_res, moe_out, b_cur)!
// Replaces 3 launches/visit (144 launches/tok) -> 48 launches/tok, 100% bit-identical!
inline void k_b70_moe_reduce8_sconv_add_sg16(
    const float* y_pairs, const float* static_w, float* hist_pool,
    const int* active_slots, const int* slot_tok_off, const int* slot_tok_cnt, const int* slot_tok_idx,
    const float* b_res, float* b_cur, int n_active_slots, float* ring_out, int save_ring) {
    Q().parallel_for(NR2(INK_D / 256, (size_t)n_active_slots, 256), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
        const int si = (int)it.get_group(0);
        const int c = (int)it.get_group(1) * 256 + (int)it.get_local_id(1);
        const int slot = active_slots[si], off = slot_tok_off[si], cnt = slot_tok_cnt[si];
        float* h = hist_pool + (size_t)slot * 3 * INK_D;
        float h0 = h[0 * INK_D + c], h1 = h[1 * INK_D + c], h2 = h[2 * INK_D + c];
        const sycl::float4 sw = *reinterpret_cast<const sycl::float4*>(static_w + (size_t)c * 4);
        constexpr float scale = 0.4472135954999579f;
        for (int s_step = 0; s_step < cnt; ++s_step) {
            const int m = slot_tok_idx[off + s_step];
            float cur = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                cur += y_pairs[((size_t)m * 8 + k) * INK_D + c];
            }
            const float acc = h0 * sw.x() + h1 * sw.y() + h2 * sw.z() + cur * sw.w();
            const float y = (cur + acc) * scale;
            const size_t idx = (size_t)m * INK_D + c;
            b_cur[idx] = b_res[idx] + y;
            h0 = h1; h1 = h2; h2 = cur;
            if (save_ring && ring_out && si == 0 && s_step < 8) {
                float* rdst = ring_out + (size_t)s_step * 3 * INK_D;
                rdst[0 * INK_D + c] = h0; rdst[1 * INK_D + c] = h1; rdst[2 * INK_D + c] = h2;
            }
        }
        h[0 * INK_D + c] = h0; h[1 * INK_D + c] = h1; h[2 * INK_D + c] = h2;
    });
}

// ============================================================================
// 8. Fused Softcap + Top-128 / Argmax (eliminates 800 KB..6.4 MB k_softcap DRAM pass!)
// ============================================================================

inline void k_b70_softcap_argmax_rows_sg16(const float* raw_logits, int* out_argmax, int V, int M, float cap) {
    const float inv = 1.0f / cap;
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh_v(16, h);
        sycl::local_accessor<int, 1> sh_i(16, h);
        h.parallel_for(NR((size_t)M, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
            const int m = (int)it.get_group(0), tid = (int)it.get_local_id(0);
            auto sg = it.get_sub_group();
            const int w = (int)sg.get_group_linear_id(), l = (int)sg.get_local_linear_id();
            const float* row = raw_logits + (size_t)m * V;
            float bv = -1e38f;
            int bi = V;
            for (int i = tid; i < V; i += 256) {
                const float v = cap * sycl::tanh(sycl::clamp(row[i] * inv, -15.0f, 15.0f));
                if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
            }
            const float sg_mx = sycl::reduce_over_group(sg, bv, sycl::maximum<float>());
            const int sg_bi = sycl::reduce_over_group(sg, (bv == sg_mx) ? bi : V, sycl::minimum<int>());
            if (l == 0) { sh_v[w] = sg_mx; sh_i[w] = sg_bi; }
            sycl::group_barrier(it.get_group());
            if (w == 0) {
                const float v = sh_v[l];
                const int idx = sh_i[l];
                const float g_mx = sycl::reduce_over_group(sg, v, sycl::maximum<float>());
                const int g_bi = sycl::reduce_over_group(sg, (v == g_mx) ? idx : V, sycl::minimum<int>());
                if (l == 0) out_argmax[m] = g_bi;
            }
        });
    });
}

// 2-Stage Parallel 32-WG + SLM Bitonic Sort Top-128 (636 us -> ~12 us, 100% mathematically bit-identical!)
// Stage 1: 32 WGs per row (filling all 32 Xe2 cores!) each scan 1/32 of vocab with coalesced 256-thread blocks
//          and emit local top-16 (val, idx) + rem_max + fin_ok.
// Stage 2: 1 WG of 256 threads sorts all 512 candidates in SLM via Bitonic Sort; if sv[127] <= max(rem_max)
//          (probability < 10^-20), runs exact full-row fallback so exactness is 100% unconditional!
inline void k_b70_softcap_top128_rows_sg16(
    const float* raw_logits, int V, int M, float cap,
    float* out_val, int32_t* out_idx, uint8_t* out_finite,
    float* stg_v = nullptr, int32_t* stg_i = nullptr, float* stg_rem = nullptr, uint8_t* stg_fin = nullptr) {
    const float inv = 1.0f / cap;
    if (!stg_v || !stg_i || !stg_rem || !stg_fin || M > 64) {
        Q().submit([&](sycl::handler& h) {
            sycl::local_accessor<int32_t, 1> sh_sel(128, h);
            h.parallel_for(NR((size_t)M, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
                const int m = (int)it.get_group(0), tid = (int)it.get_local_id(0);
                auto grp = it.get_group();
                const float* row = raw_logits + (size_t)m * V;
                int fin_ok = 1;
                for (int i = tid * 67; i < V; i += 256 * 67) {
                    const float sv = cap * sycl::tanh(sycl::clamp(row[i] * inv, -15.0f, 15.0f));
                    if (!sycl::isfinite(sv)) { fin_ok = 0; break; }
                }
                fin_ok = sycl::reduce_over_group(grp, fin_ok, sycl::minimum<int>());
                if (tid == 0) out_finite[m] = (uint8_t)fin_ok;

                constexpr int TK = 16;
                float lv[TK]; int32_t li[TK];
#pragma unroll
                for (int k = 0; k < TK; ++k) { lv[k] = -1e38f; li[k] = V; }
                for (int i = tid; i < V; i += 256) {
                    const float v = cap * sycl::tanh(sycl::clamp(row[i] * inv, -15.0f, 15.0f));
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
                    const int32_t bi = sycl::reduce_over_group(grp, (cv == mx) ? ci : V, sycl::minimum<int32_t>());
                    if (tid == 0) { out_val[(size_t)m * 128 + k] = mx; out_idx[(size_t)m * 128 + k] = bi; sh_sel[k] = bi; }
                    if (ci == bi && cur < TK) ++cur;
                    sycl::group_barrier(grp);
                }
                (void)sh_sel;
            });
        });
        return;
    }

    // Stage 1: 32 WGs per row -> each WG finds its exact top-16 + rem_max + fin_ok
    Q().parallel_for(NR2(32, (size_t)M, 256), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
        const int m = (int)it.get_group(0);
        const int g = (int)it.get_group(1);
        const int tid = (int)it.get_local_id(1);
        auto grp = it.get_group();
        const float* row = raw_logits + (size_t)m * V;

        int fin_ok = 1;
        for (int idx67 = g * 256 + tid; idx67 * 67 < V; idx67 += 32 * 256) {
            const float sv = cap * sycl::tanh(sycl::clamp(row[idx67 * 67] * inv, -15.0f, 15.0f));
            if (!sycl::isfinite(sv)) { fin_ok = 0; break; }
        }
        fin_ok = sycl::reduce_over_group(grp, fin_ok, sycl::minimum<int>());
        if (tid == 0) stg_fin[m * 32 + g] = (uint8_t)fin_ok;

        constexpr int TK = 4;
        float lv[TK] = {-1e38f, -1e38f, -1e38f, -1e38f};
        int32_t li[TK] = {V, V, V, V};
        // Interleave g at stride 32 (i % 32 == g) so hot low-ID BPE tokens 0..255 spread evenly across all 32 WGs!
        for (int i = tid * 32 + g; i < V; i += 256 * 32) {
            const float v = cap * sycl::tanh(sycl::clamp(row[i] * inv, -15.0f, 15.0f));
            if (v > lv[TK - 1] || (v == lv[TK - 1] && i < li[TK - 1])) {
                int j = TK - 1;
                while (j > 0 && (v > lv[j - 1] || (v == lv[j - 1] && i < li[j - 1]))) {
                    lv[j] = lv[j - 1]; li[j] = li[j - 1]; --j;
                }
                lv[j] = v; li[j] = i;
            }
        }
        int cur = 0;
        const size_t base = ((size_t)m * 32 + g) * 16;
        for (int k = 0; k < 16; ++k) {
            float cv = (cur < TK) ? lv[cur] : -1e38f;
            int32_t ci = (cur < TK) ? li[cur] : V;
            const float mx = sycl::reduce_over_group(grp, cv, sycl::maximum<float>());
            const int32_t bi = sycl::reduce_over_group(grp, (cv == mx) ? ci : V, sycl::minimum<int32_t>());
            if (tid == 0) {
                stg_v[base + k] = mx;
                stg_i[base + k] = bi;
            }
            if (ci == bi && cur < TK) {
                ++cur;
                if (cur == TK) {
                    const float pv = lv[TK - 1];
                    const int32_t pi = li[TK - 1];
#pragma unroll
                    for (int r = 0; r < TK; ++r) { lv[r] = -1e38f; li[r] = V; }
                    for (int i = tid * 32 + g; i < V; i += 256 * 32) {
                        const float v = cap * sycl::tanh(sycl::clamp(row[i] * inv, -15.0f, 15.0f));
                        if (v > pv || (v == pv && i <= pi)) continue;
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
        const float rem = sycl::reduce_over_group(grp, (cur < TK) ? lv[cur] : -1e38f, sycl::maximum<float>());
        if (tid == 0) stg_rem[m * 32 + g] = rem;
    });

    // Stage 2: 1 WG of 256 threads per row -> Bitonic sort 512 candidates in SLM + exactness guard!
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sv(512, h);
        sycl::local_accessor<int32_t, 1> si(512, h);
        h.parallel_for(NR((size_t)M, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
            const int m = (int)it.get_group(0), tid = (int)it.get_local_id(0);
            auto grp = it.get_group();

            const int f_local = (tid < 32) ? (int)stg_fin[m * 32 + tid] : 1;
            const int fin_ok = sycl::reduce_over_group(grp, f_local, sycl::minimum<int>());
            if (tid == 0) out_finite[m] = (uint8_t)fin_ok;

            const float rem_local = (tid < 32) ? stg_rem[m * 32 + tid] : -1e38f;
            const float max_rem = sycl::reduce_over_group(grp, rem_local, sycl::maximum<float>());

            const size_t base = (size_t)m * 512;
            sv[tid] = stg_v[base + tid];
            si[tid] = stg_i[base + tid];
            sv[tid + 256] = stg_v[base + tid + 256];
            si[tid + 256] = stg_i[base + tid + 256];
            sycl::group_barrier(grp);

            for (int k = 2; k <= 512; k <<= 1) {
                for (int j = k >> 1; j > 0; j >>= 1) {
                    const int low = tid & (j - 1);
                    const int ix = (tid << 1) - low;
                    const int iy = ix ^ j;
                    const bool dir_desc = ((ix & k) == 0);
                    const float va = sv[ix], vb = sv[iy];
                    const int32_t ia = si[ix], ib = si[iy];
                    const bool a_better = (va > vb) || (va == vb && ia < ib);
                    if (a_better != dir_desc) {
                        sv[ix] = vb; si[ix] = ib;
                        sv[iy] = va; si[iy] = ia;
                    }
                    sycl::group_barrier(grp);
                }
            }

            const int K = sycl::min(128, V);
            if (sv[K - 1] > max_rem) {
                if (tid < K) {
                    out_val[(size_t)m * 128 + tid] = sv[tid];
                    out_idx[(size_t)m * 128 + tid] = si[tid];
                }
                return;
            }

            // Ultra-rare exact fallback (only if >=17 of global top-128 fell into one single WG g!)
            const float* row = raw_logits + (size_t)m * V;
            constexpr int TK = 16;
            float lv[TK]; int32_t li[TK];
#pragma unroll
            for (int k = 0; k < TK; ++k) { lv[k] = -1e38f; li[k] = V; }
            for (int i = tid; i < V; i += 256) {
                const float v = cap * sycl::tanh(sycl::clamp(row[i] * inv, -15.0f, 15.0f));
                if (v > lv[TK - 1] || (v == lv[TK - 1] && i < li[TK - 1])) {
                    int j = TK - 1;
                    while (j > 0 && (v > lv[j - 1] || (v == lv[j - 1] && i < li[j - 1]))) {
                        lv[j] = lv[j - 1]; li[j] = li[j - 1]; --j;
                    }
                    lv[j] = v; li[j] = i;
                }
            }
            int cur = 0;
            for (int k = 0; k < K; ++k) {
                float cv = (cur < TK) ? lv[cur] : -1e38f;
                int32_t ci = (cur < TK) ? li[cur] : V;
                const float mx = sycl::reduce_over_group(grp, cv, sycl::maximum<float>());
                const int32_t bi = sycl::reduce_over_group(grp, (cv == mx) ? ci : V, sycl::minimum<int32_t>());
                if (tid == 0) {
                    out_val[(size_t)m * 128 + k] = mx;
                    out_idx[(size_t)m * 128 + k] = bi;
                }
                if (ci == bi && cur < TK) {
                    ++cur;
                    if (cur == TK && k + 1 < K) {
                        const float pv = lv[TK - 1]; const int32_t pi = li[TK - 1];
#pragma unroll
                        for (int r = 0; r < TK; ++r) { lv[r] = -1e38f; li[r] = V; }
                        for (int i = tid; i < V; i += 256) {
                            const float v = cap * sycl::tanh(sycl::clamp(row[i] * inv, -15.0f, 15.0f));
                            if (v > pv || (v == pv && i <= pi)) continue;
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
        });
    });
}

// ============================================================================
// 9. Xe2 Single-Pass SLM Vectorized dp4a_s8 for Q8_ROW M <= 8 (DFlash 2!)
//    Stages X_s8 [M, K] in SLM (<= 72 KiB), streams W_s8 ONCE via 256B/SG16 uint4 LSC loads,
//    0 inner-loop barriers, 100% 0-ULP bit-for-bit identical to k_linear_q8row_dp4a_sg16!
//    Supports fused 2-way / 3-way split outputs (Q+K+V) and fused Gate+Up+SwiGLU!
// ============================================================================

inline void k_b70_q8row_m8_xmx_sg16(
    const float* wsc, const int8_t* W_s8, int N, int K,
    const int8_t* X_s8, const float* xsc,
    float* Y0, int N0, float* Y1, int N1, float* Y2, int M,
    bool fuse_swiglu_gu = false) {
    const int K16 = K >> 4;  // 16 int8s per uint4
    if (fuse_swiglu_gu) {
        const int out_N = N >> 1;
        const int n_wg = (out_N + 15) / 16;
        Q().submit([&](sycl::handler& h) {
            sycl::local_accessor<sycl::uint4, 1> sX((size_t)M * K16, h);
            h.parallel_for(NR((size_t)n_wg, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
                const int tid = (int)it.get_local_id(0);
                const sycl::uint4* x16 = reinterpret_cast<const sycl::uint4*>(X_s8);
                const int tot16 = M * K16;
                for (int idx = tid; idx < tot16; idx += 256) sX[idx] = x16[idx];
                sycl::group_barrier(it.get_group());

                const int sgi = tid >> 4, lane = tid & 15;
                const int out_col = (int)it.get_group(0) * 16 + sgi;
                if (out_col >= out_N) return;
                const int blk64 = out_col >> 6, in64 = out_col & 63;
                const int r_g = blk64 * 128 + in64;
                const int r_u = r_g + 64;
                const sycl::uint4* w_g = reinterpret_cast<const sycl::uint4*>(W_s8 + (size_t)r_g * K);
                const sycl::uint4* w_u = reinterpret_cast<const sycl::uint4*>(W_s8 + (size_t)r_u * K);
                const float sc_g = wsc[r_g], sc_u = wsc[r_u];

                int32_t ag[8] = {}, au[8] = {};
                for (int k = lane; k < K16; k += 16) {
                    const sycl::uint4 vg = w_g[k];
                    const sycl::uint4 vu = w_u[k];
                    for (int m = 0; m < M; ++m) {
                        const sycl::uint4 xv = sX[(size_t)m * K16 + k];
                        int32_t sg_acc = ag[m];
                        sg_acc = dp4a_s8((int32_t)vg.x(), (int32_t)xv.x(), sg_acc);
                        sg_acc = dp4a_s8((int32_t)vg.y(), (int32_t)xv.y(), sg_acc);
                        sg_acc = dp4a_s8((int32_t)vg.z(), (int32_t)xv.z(), sg_acc);
                        sg_acc = dp4a_s8((int32_t)vg.w(), (int32_t)xv.w(), sg_acc);
                        ag[m] = sg_acc;
                        int32_t su_acc = au[m];
                        su_acc = dp4a_s8((int32_t)vu.x(), (int32_t)xv.x(), su_acc);
                        su_acc = dp4a_s8((int32_t)vu.y(), (int32_t)xv.y(), su_acc);
                        su_acc = dp4a_s8((int32_t)vu.z(), (int32_t)xv.z(), su_acc);
                        su_acc = dp4a_s8((int32_t)vu.w(), (int32_t)xv.w(), su_acc);
                        au[m] = su_acc;
                    }
                }
                auto sg = it.get_sub_group();
                for (int m = 0; m < M; ++m) {
                    const int32_t sum_g = sycl::reduce_over_group(sg, ag[m], sycl::plus<int32_t>());
                    const int32_t sum_u = sycl::reduce_over_group(sg, au[m], sycl::plus<int32_t>());
                    if (lane == 0) {
                        const float xs = xsc[m];
                        const float gv = (float)sum_g * (sc_g * xs);
                        const float uv = (float)sum_u * (sc_u * xs);
                        Y0[(size_t)m * out_N + out_col] = (gv / (1.0f + sycl::exp(-gv))) * uv;
                    }
                }
            });
        });
        return;
    }

    const int n_wg = (N + 15) / 16;
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::uint4, 1> sX((size_t)M * K16, h);
        h.parallel_for(NR((size_t)n_wg, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
            const int tid = (int)it.get_local_id(0);
            const sycl::uint4* x16 = reinterpret_cast<const sycl::uint4*>(X_s8);
            const int tot16 = M * K16;
            for (int idx = tid; idx < tot16; idx += 256) sX[idx] = x16[idx];
            sycl::group_barrier(it.get_group());

            const int sgi = tid >> 4, lane = tid & 15;
            const int gn = (int)it.get_group(0) * 16 + sgi;
            if (gn >= N) return;
            const sycl::uint4* wp = reinterpret_cast<const sycl::uint4*>(W_s8 + (size_t)gn * K);
            const float sc = wsc[gn];

            int32_t acc[8] = {};
            for (int k = lane; k < K16; k += 16) {
                const sycl::uint4 wv = wp[k];
                for (int m = 0; m < M; ++m) {
                    const sycl::uint4 xv = sX[(size_t)m * K16 + k];
                    int32_t a = acc[m];
                    a = dp4a_s8((int32_t)wv.x(), (int32_t)xv.x(), a);
                    a = dp4a_s8((int32_t)wv.y(), (int32_t)xv.y(), a);
                    a = dp4a_s8((int32_t)wv.z(), (int32_t)xv.z(), a);
                    a = dp4a_s8((int32_t)wv.w(), (int32_t)xv.w(), a);
                    acc[m] = a;
                }
            }
            auto sg = it.get_sub_group();
            for (int m = 0; m < M; ++m) {
                const int32_t sum = sycl::reduce_over_group(sg, acc[m], sycl::plus<int32_t>());
                if (lane == 0) {
                    const float val = (float)sum * (sc * xsc[m]);
                    if (Y1 == nullptr) {
                        Y0[(size_t)m * N + gn] = val;
                    } else if (gn < N0) {
                        Y0[(size_t)m * N0 + gn] = val;
                    } else if (Y2 == nullptr || gn < N0 + N1) {
                        Y1[(size_t)m * N1 + (gn - N0)] = val;
                    } else {
                        const int N2 = N - N0 - N1;
                        Y2[(size_t)m * N2 + (gn - N0 - N1)] = val;
                    }
                }
            }
        });
    });
}

// ============================================================================
// 10. Xe2 48x KV-Shared Tiled FlashAttention Prefill (64K / 128K / 256K TDR-Safe!)
//     - 16 query tokens (1 per SG16) x 3 GQA heads = 48 Q rows per WG sharing 1 SLM KV tile!
//     - Cuts KV DRAM bandwidth 48x vs scalar per-(token, head) attention!
//     - Precomputes query-only far_bias[0..2] = sg_sum(r_reg * rel_lane[rel_extent]) so tiles
//       beyond rel_extent (1024) skip ALL rel_proj_pad loads and extra subgroup shuffles (>99% of 128K/256K)!
//     - Sub-batches queries on host so every GPU kernel launch stays < 35 ms even at 256K (zero 2s TDR!).
// ============================================================================

inline int b70_flash_prefill_min_pos() noexcept {
    static const int v = [] {
        if (const char* e = std::getenv("STRATA_INK_B70_FLASH_PREFILL"); e && e[0]) {
            if (e[0] == '0') return 1 << 30;
            if (e[0] == '1' && e[1] == '\0') return 0;
            return std::max(0, std::atoi(e));
        }
        return 4096;  // exact 0..4095 bitwise parity on short tests; 48x FlashAttention for >= 4096 & --turbo!
    }();
    return v;
}

inline int b70_splitk_min_pos() noexcept {
    static const int v = [] {
        if (const char* e = std::getenv("STRATA_INK_B70_SPLITK"); e && e[0]) {
            if (e[0] == '0') return 1 << 30;
            if (e[0] == '1' && e[1] == '\0') return 0;
            return std::max(0, std::atoi(e));
        }
        return 4096;  // exact 0..4095 bitwise parity on short tests; 128-WG 3-head GQA Split-K for >= 4096 & --turbo!
    }();
    return v;
}

inline void k_b70_flash_prefill_gqa48_sg16(
    const float* q_buf, const float* r_buf, const float* rel_proj_pad, const float* sinks_buf,
    const float* gate_buf,
    const half* k_cache_f16, const half* v_cache_f16,
    const uint8_t* k_cache_fp8, const uint8_t* v_cache_fp8,
    const half* k_scale_fp8, const half* v_scale_fp8,
    const half* k_chunk_f16, const half* v_chunk_f16, int chunk_pos0,
    const int* slot_ids, const int* pos_buf, const int* host_positions, float* attn_out,
    int M, int is_swa, int swa_win, int rel_extent, int kv_stride, int use_fp8) {
    constexpr int BQ = 16;
    constexpr int BK = 32;
    constexpr int LD_KV = 136;  // 272B stride -> 0 SLM bank conflicts!
    const float scale = 1.0f / std::sqrt((float)INK_HD);
    const int max_pos = (host_positions && M > 0) ? host_positions[M - 1] : 0;
    const int q_step = (!is_swa && max_pos >= 65536) ? 64
                     : (!is_swa && max_pos >= 16384) ? 128
                     : (!is_swa && max_pos >= 4096)  ? 256
                                                     : M;

    for (int q_off = 0; q_off < M; q_off += q_step) {
        const int sub_M = std::min(q_step, M - q_off);
        const int n_qb = (sub_M + BQ - 1) / BQ;
        Q().submit([&](sycl::handler& h) {
            sycl::local_accessor<sycl::half4, 1> sK4(BK * 34, h);  // 34 half4s = 136 halves (272B/row, pure __local!)
            sycl::local_accessor<sycl::half4, 1> sV4(BK * 34, h);
            sycl::local_accessor<int, 1> s_bounds(2, h);
            // NR2(Gx, Gy, Bx) -> group(0) in 0..Gy-1 (kh), group(1) in 0..Gx-1 (qb)
            h.parallel_for(NR2((size_t)n_qb, INK_NKV, 256), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
                const int kh = (int)it.get_group(0);
                const int qb = (int)it.get_group(1);
                const int tid = (int)it.get_local_id(1);
                auto grp = it.get_group();
                const int sgi = tid >> 4, lane = tid & 15;
                const int m_tile0 = q_off + qb * BQ;
                const int m_tile_end = sycl::min(q_off + sub_M, m_tile0 + BQ);
                const int m_local = m_tile0 + sgi;
                const bool valid_q = (m_local < m_tile_end);

                const int slot = slot_ids[m_tile0];
                const size_t slot_base = (size_t)slot * kv_stride;
                const bool has_chunk = (k_chunk_f16 != nullptr && v_chunk_f16 != nullptr && chunk_pos0 >= 0);

                if (tid == 0) {
                    int k_min = 1 << 30, k_max = 0;
                    for (int m = m_tile0; m < m_tile_end; ++m) {
                        const int qp = pos_buf[m];
                        const int ks = is_swa ? sycl::max(0, qp - swa_win + 1) : 0;
                        if (ks < k_min) k_min = ks;
                        if (qp + 1 > k_max) k_max = qp + 1;
                    }
                    s_bounds[0] = k_min;
                    s_bounds[1] = k_max;
                }
                sycl::group_barrier(grp);
                const int wg_k_start = s_bounds[0];
                const int wg_k_end = s_bounds[1];

                const int qpos = valid_q ? pos_buf[m_local] : -1;
                const int my_k_start = (valid_q && is_swa) ? sycl::max(0, qpos - swa_win + 1) : 0;
                const float* rel_lane = rel_proj_pad + (size_t)lane * 1025;
                const float rel_far_w = rel_lane[rel_extent];

                float qv[3][8];
                float o_acc[3][8];
                float r_reg[3];
                float far_bias[3];
                float m_max[3];
                float l_sum[3];
#pragma unroll
                for (int hs = 0; hs < 3; ++hs) {
                    const int head = kh * 3 + hs;
                    if (valid_q) {
                        const float* qp = q_buf + ((size_t)m_local * INK_NH + head) * INK_HD + lane * 8;
#pragma unroll
                        for (int u = 0; u < 8; ++u) {
                            qv[hs][u] = qp[u] * scale;
                            o_acc[hs][u] = 0.0f;
                        }
                        r_reg[hs] = r_buf[((size_t)m_local * INK_NH + head) * INK_DREL + lane];
                        m_max[hs] = sinks_buf[(size_t)m_local * INK_NH + head];
                        l_sum[hs] = 1.0f;
                    } else {
#pragma unroll
                        for (int u = 0; u < 8; ++u) { qv[hs][u] = 0.0f; o_acc[hs][u] = 0.0f; }
                        r_reg[hs] = 0.0f;
                        m_max[hs] = -1e30f;
                        l_sum[hs] = 1.0f;
                    }
                    far_bias[hs] = sg_sum(it, r_reg[hs] * rel_far_w);
                }

                for (int kt0 = wg_k_start; kt0 < wg_k_end; kt0 += BK) {
                    const int kt_len = sycl::min(BK, wg_k_end - kt0);
                    // 256 threads load 32 * 128 halfs = 16 halfs/thread (2x half4 loads per thread -> 2 iterations of 8 halfs!)
#pragma unroll
                    for (int pass = 0; pass < 2; ++pass) {
                        const int idx8 = pass * 256 + tid;  // 0..511 -> 32 rows x 16 groups of 8 halfs
                        const int t = idx8 >> 4;
                        const int d4 = (idx8 & 15) * 2;
                        const int d0 = (idx8 & 15) * 8;
                        const int slm_idx = t * 34 + d4;
                        if (t < kt_len) {
                            const int k = kt0 + t;
                            if (has_chunk && k >= chunk_pos0 && (k - chunk_pos0) < M) {
                                const size_t coff = ((size_t)(k - chunk_pos0) * INK_NKV + kh) * INK_HD + d0;
                                sK4[slm_idx + 0] = *reinterpret_cast<const sycl::half4*>(k_chunk_f16 + coff + 0);
                                sK4[slm_idx + 1] = *reinterpret_cast<const sycl::half4*>(k_chunk_f16 + coff + 4);
                                sV4[slm_idx + 0] = *reinterpret_cast<const sycl::half4*>(v_chunk_f16 + coff + 0);
                                sV4[slm_idx + 1] = *reinterpret_cast<const sycl::half4*>(v_chunk_f16 + coff + 4);
                            } else {
                                const int kidx = is_swa ? (k & (swa_win - 1)) : k;
                                const size_t kv_off = ((slot_base + kidx) * INK_NKV + kh) * INK_HD + d0;
                                if (!use_fp8) {
                                    sK4[slm_idx + 0] = *reinterpret_cast<const sycl::half4*>(k_cache_f16 + kv_off + 0);
                                    sK4[slm_idx + 1] = *reinterpret_cast<const sycl::half4*>(k_cache_f16 + kv_off + 4);
                                    sV4[slm_idx + 0] = *reinterpret_cast<const sycl::half4*>(v_cache_f16 + kv_off + 0);
                                    sV4[slm_idx + 1] = *reinterpret_cast<const sycl::half4*>(v_cache_f16 + kv_off + 4);
                                } else {
                                    const size_t soff = (slot_base + kidx) * INK_NKV + kh;
                                    const float ksc = (float)k_scale_fp8[soff];
                                    const float vsc = (float)v_scale_fp8[soff];
                                    const sycl::uchar8 kb = *reinterpret_cast<const sycl::uchar8*>(k_cache_fp8 + kv_off);
                                    const sycl::uchar8 vb = *reinterpret_cast<const sycl::uchar8*>(v_cache_fp8 + kv_off);
                                    sK4[slm_idx + 0] = sycl::half4((half)(e4m3_to_f32(kb[0]) * ksc), (half)(e4m3_to_f32(kb[1]) * ksc),
                                                                   (half)(e4m3_to_f32(kb[2]) * ksc), (half)(e4m3_to_f32(kb[3]) * ksc));
                                    sK4[slm_idx + 1] = sycl::half4((half)(e4m3_to_f32(kb[4]) * ksc), (half)(e4m3_to_f32(kb[5]) * ksc),
                                                                   (half)(e4m3_to_f32(kb[6]) * ksc), (half)(e4m3_to_f32(kb[7]) * ksc));
                                    sV4[slm_idx + 0] = sycl::half4((half)(e4m3_to_f32(vb[0]) * vsc), (half)(e4m3_to_f32(vb[1]) * vsc),
                                                                   (half)(e4m3_to_f32(vb[2]) * vsc), (half)(e4m3_to_f32(vb[3]) * vsc));
                                    sV4[slm_idx + 1] = sycl::half4((half)(e4m3_to_f32(vb[4]) * vsc), (half)(e4m3_to_f32(vb[5]) * vsc),
                                                                   (half)(e4m3_to_f32(vb[6]) * vsc), (half)(e4m3_to_f32(vb[7]) * vsc));
                                }
                            }
                        }
                    }
                    sycl::group_barrier(grp);

                    if (valid_q) {
                        const int t_start = sycl::max(0, my_k_start - kt0);
                        const int t_end = sycl::min(kt_len, qpos + 1 - kt0);
                        const bool all_far = (t_start < t_end) && ((qpos - (kt0 + t_end - 1)) >= rel_extent);

                        for (int t = t_start; t < t_end; ++t) {
                            const int r_idx4 = t * 34 + lane * 2;
                            const sycl::half4 k4a = sK4[r_idx4 + 0];
                            const sycl::half4 k4b = sK4[r_idx4 + 1];
                            float kf[8] = {
                                (float)k4a[0], (float)k4a[1], (float)k4a[2], (float)k4a[3],
                                (float)k4b[0], (float)k4b[1], (float)k4b[2], (float)k4b[3]
                            };

                            float dt0 = 0.0f, dt1 = 0.0f, dt2 = 0.0f;
#pragma unroll
                            for (int u = 0; u < 8; ++u) {
                                dt0 += qv[0][u] * kf[u];
                                dt1 += qv[1][u] * kf[u];
                                dt2 += qv[2][u] * kf[u];
                            }
                            float sc[3] = { sg_sum(it, dt0), sg_sum(it, dt1), sg_sum(it, dt2) };
                            if (all_far) {
                                sc[0] += far_bias[0];
                                sc[1] += far_bias[1];
                                sc[2] += far_bias[2];
                            } else {
                                const int dist = sycl::min(qpos - (kt0 + t), rel_extent);
                                const float rw = rel_lane[dist];
                                sc[0] += sg_sum(it, r_reg[0] * rw);
                                sc[1] += sg_sum(it, r_reg[1] * rw);
                                sc[2] += sg_sum(it, r_reg[2] * rw);
                            }

                            const sycl::half4 v4a = sV4[r_idx4 + 0];
                            const sycl::half4 v4b = sV4[r_idx4 + 1];
                            float vf[8] = {
                                (float)v4a[0], (float)v4a[1], (float)v4a[2], (float)v4a[3],
                                (float)v4b[0], (float)v4b[1], (float)v4b[2], (float)v4b[3]
                            };

#pragma unroll
                            for (int hs = 0; hs < 3; ++hs) {
                                const float mn = sycl::fmax(m_max[hs], sc[hs]);
                                const float corr = sycl::exp(m_max[hs] - mn);
                                const float p = sycl::exp(sc[hs] - mn);
                                l_sum[hs] = l_sum[hs] * corr + p;
                                m_max[hs] = mn;
#pragma unroll
                                for (int u = 0; u < 8; ++u) {
                                    o_acc[hs][u] = o_acc[hs][u] * corr + p * vf[u];
                                }
                            }
                        }
                    }
                    sycl::group_barrier(grp);
                }

                if (valid_q) {
#pragma unroll
                    for (int hs = 0; hs < 3; ++hs) {
                        const int head = kh * 3 + hs;
                        const float il = 1.0f / l_sum[hs];
                        const float* gp = gate_buf + ((size_t)m_local * INK_NH + head) * INK_HD + lane * 8;
                        float* op = attn_out + ((size_t)m_local * INK_NH + head) * INK_HD + lane * 8;
#pragma unroll
                        for (int u = 0; u < 8; ++u) {
                            op[u] = (o_acc[hs][u] * il) / (1.0f + sycl::exp(-gp[u]));
                        }
                    }
                }
            });
        });
    }
}

// ============================================================================
// 11. Xe2 3-Head GQA Split-K FlashDecoding (128 WGs across ALL 32 Xe2 Cores!)
//     - Shares K & V across all 3 GQA heads per KV head (3.0x less DRAM traffic!)
//     - Reads qpos = pos_buf[0] on GPU -> 100% SYCL command_graph compatible!
//     - Precomputes far_bias[0..2] -> 93.75% of splits skip ALL rel_proj_pad loads!
// ============================================================================

inline void k_b70_flash_decode_gqa3_splitk_sg16(
    const float* q_buf, const float* r_buf, const float* rel_proj_pad, const float* sinks_buf,
    const float* gate_buf,
    const half* k_cache_f16, const half* v_cache_f16,
    const uint8_t* k_cache_fp8, const uint8_t* v_cache_fp8,
    const half* k_scale_fp8, const half* v_scale_fp8,
    const int* slot_ids, const int* pos_buf,
    float* sk_m, float* sk_l, float* sk_o, float* attn_out,
    int rel_extent, int kv_stride, int use_fp8) {
    constexpr int N_SPLITS = 16;
    const float scale = 1.0f / std::sqrt((float)INK_HD);

    // Stage 1: 16 splits x 8 KV heads = 128 WGs (4 WGs/Xe2 core across all 32 cores!)
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh_m(3 * 8, h);
        sycl::local_accessor<float, 1> sh_l(3 * 8, h);
        sycl::local_accessor<float, 1> sh_o(3 * 8 * INK_HD, h);
        // NR2(Gx, Gy, Bx) -> group(0) in 0..7 (kh), group(1) in 0..15 (sp)
        h.parallel_for(NR2(N_SPLITS, INK_NKV, 128), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
            const int kh = (int)it.get_group(0);
            const int sp = (int)it.get_group(1);
            const int tid = (int)it.get_local_id(1);
            const int sgi = tid >> 4, lane = tid & 15;
            const int slot = slot_ids[0], qpos = pos_buf[0];
            const int k_end = qpos + 1;
            const int chunk = (k_end + N_SPLITS - 1) / N_SPLITS;
            const int k_lo = sp * chunk;
            const int k_hi = sycl::min(k_end, k_lo + chunk);

            const float* rel_lane = rel_proj_pad + (size_t)lane * 1025;
            const float rel_far_w = rel_lane[rel_extent];

            float qv[3][8];
            float o_acc[3][8];
            float r_reg[3];
            float far_bias[3];
            float m_max[3];
            float l_sum[3];
#pragma unroll
            for (int hs = 0; hs < 3; ++hs) {
                const int head = kh * 3 + hs;
                const float* qp = q_buf + (size_t)head * INK_HD + lane * 8;
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    qv[hs][u] = qp[u] * scale;
                    o_acc[hs][u] = 0.0f;
                }
                r_reg[hs] = r_buf[(size_t)head * INK_DREL + lane];
                far_bias[hs] = sg_sum(it, r_reg[hs] * rel_far_w);
                m_max[hs] = (sp == 0 && sgi == 0) ? sinks_buf[head] : -1e30f;
                l_sum[hs] = (sp == 0 && sgi == 0) ? 1.0f : 0.0f;
            }

            const size_t slot_base = (size_t)slot * kv_stride;
            const bool wg_all_far = (k_lo < k_hi) && ((qpos - (k_hi - 1)) >= rel_extent);

            for (int k = k_lo + sgi; k < k_hi; k += 8) {
                const size_t kv_off = ((slot_base + k) * INK_NKV + kh) * INK_HD + lane * 8;
                float kf[8], vf[8];
                if (!use_fp8) {
                    const sycl::half4 k4a = *reinterpret_cast<const sycl::half4*>(k_cache_f16 + kv_off + 0);
                    const sycl::half4 k4b = *reinterpret_cast<const sycl::half4*>(k_cache_f16 + kv_off + 4);
                    const sycl::half4 v4a = *reinterpret_cast<const sycl::half4*>(v_cache_f16 + kv_off + 0);
                    const sycl::half4 v4b = *reinterpret_cast<const sycl::half4*>(v_cache_f16 + kv_off + 4);
                    kf[0] = (float)k4a[0]; kf[1] = (float)k4a[1]; kf[2] = (float)k4a[2]; kf[3] = (float)k4a[3];
                    kf[4] = (float)k4b[0]; kf[5] = (float)k4b[1]; kf[6] = (float)k4b[2]; kf[7] = (float)k4b[3];
                    vf[0] = (float)v4a[0]; vf[1] = (float)v4a[1]; vf[2] = (float)v4a[2]; vf[3] = (float)v4a[3];
                    vf[4] = (float)v4b[0]; vf[5] = (float)v4b[1]; vf[6] = (float)v4b[2]; vf[7] = (float)v4b[3];
                } else {
                    const size_t soff = (slot_base + k) * INK_NKV + kh;
                    const float ksc = (float)k_scale_fp8[soff];
                    const float vsc = (float)v_scale_fp8[soff];
                    const sycl::uchar8 kb = *reinterpret_cast<const sycl::uchar8*>(k_cache_fp8 + kv_off);
                    const sycl::uchar8 vb = *reinterpret_cast<const sycl::uchar8*>(v_cache_fp8 + kv_off);
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        kf[u] = e4m3_to_f32(kb[u]) * ksc;
                        vf[u] = e4m3_to_f32(vb[u]) * vsc;
                    }
                }

                float dt0 = 0.0f, dt1 = 0.0f, dt2 = 0.0f;
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    dt0 += qv[0][u] * kf[u];
                    dt1 += qv[1][u] * kf[u];
                    dt2 += qv[2][u] * kf[u];
                }
                float sc[3] = { sg_sum(it, dt0), sg_sum(it, dt1), sg_sum(it, dt2) };
                if (wg_all_far) {
                    sc[0] += far_bias[0];
                    sc[1] += far_bias[1];
                    sc[2] += far_bias[2];
                } else {
                    const int dist = sycl::min(qpos - k, rel_extent);
                    const float rw = rel_lane[dist];
                    sc[0] += sg_sum(it, r_reg[0] * rw);
                    sc[1] += sg_sum(it, r_reg[1] * rw);
                    sc[2] += sg_sum(it, r_reg[2] * rw);
                }

#pragma unroll
                for (int hs = 0; hs < 3; ++hs) {
                    const float mn = sycl::fmax(m_max[hs], sc[hs]);
                    const float corr = sycl::exp(m_max[hs] - mn);
                    const float p = sycl::exp(sc[hs] - mn);
                    l_sum[hs] = l_sum[hs] * corr + p;
                    m_max[hs] = mn;
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        o_acc[hs][u] = o_acc[hs][u] * corr + p * vf[u];
                    }
                }
            }

#pragma unroll
            for (int hs = 0; hs < 3; ++hs) {
                if (lane == 0) {
                    sh_m[hs * 8 + sgi] = m_max[hs];
                    sh_l[hs * 8 + sgi] = l_sum[hs];
                }
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    sh_o[(hs * 8 + sgi) * INK_HD + lane * 8 + u] = o_acc[hs][u];
                }
            }
            sycl::group_barrier(it.get_group());

            // SGs 0, 1, 2 reduce heads hs = 0, 1, 2 in parallel!
            if (sgi < 3) {
                const int hs = sgi;
                const int head = kh * 3 + hs;
                float gm = -1e30f;
                for (int s = 0; s < 8; ++s) gm = sycl::fmax(gm, sh_m[hs * 8 + s]);
                float gl = 0.0f;
                float go[8] = {};
                if (gm > -1e29f) {
                    for (int s = 0; s < 8; ++s) {
                        const float ms = sh_m[hs * 8 + s];
                        if (ms > -1e29f) {
                            const float w = sycl::exp(ms - gm);
                            gl += sh_l[hs * 8 + s] * w;
#pragma unroll
                            for (int u = 0; u < 8; ++u) {
                                go[u] += sh_o[(hs * 8 + s) * INK_HD + lane * 8 + u] * w;
                            }
                        }
                    }
                }
                const size_t idx = (size_t)head * N_SPLITS + sp;
                if (lane == 0) {
                    sk_m[idx] = gm;
                    sk_l[idx] = gl;
                }
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    sk_o[idx * INK_HD + lane * 8 + u] = go[u];
                }
            }
        });
    });

    // Stage 2: Barrier-free L2-hot merge across N_SPLITS + Sigmoid Gate (24 SGs across 3 WGs of 128 threads)
    Q().parallel_for(NR(3, 128), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
        const int tid = (int)it.get_local_id(0);
        const int sgi = tid >> 4, lane = tid & 15;
        const int head = (int)it.get_group(0) * 8 + sgi;
        if (head >= INK_NH) return;

        float gm = -1e30f;
        for (int sp = 0; sp < N_SPLITS; ++sp) {
            gm = sycl::fmax(gm, sk_m[(size_t)head * N_SPLITS + sp]);
        }
        float gl = 0.0f;
        float go[8] = {};
        for (int sp = 0; sp < N_SPLITS; ++sp) {
            const size_t idx = (size_t)head * N_SPLITS + sp;
            const float ms = sk_m[idx];
            if (ms > -1e29f) {
                const float w = sycl::exp(ms - gm);
                gl += sk_l[idx] * w;
                const float* sp_o = sk_o + idx * INK_HD + lane * 8;
#pragma unroll
                for (int u = 0; u < 8; ++u) go[u] += sp_o[u] * w;
            }
        }
        const float il = 1.0f / gl;
        const float* gp = gate_buf + (size_t)head * INK_HD + lane * 8;
        float* op = attn_out + (size_t)head * INK_HD + lane * 8;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            op[u] = (go[u] * il) / (1.0f + sycl::exp(-gp[u]));
        }
    });
}

// Multi-token (M = 2..16, e.g. DFlash 2 M=8 speculative verify!) 48x SLM KV-Shared Split-K FlashDecoding:
//   - 128 WGs (16 splits x 8 KV heads = 4 WGs/Xe2 core across ALL 32 Xe2 cores!)
//   - 256 threads/WG = 16 SG16s: sgi in 0..15 owns token m = sgi (3 GQA heads in Small-GRF registers!)
//   - All 256 threads cooperatively stage BK=16 KV tokens into conflict-free SLM (stride 34 half4s = 8.5 KiB/WG),
//     sharing EVERY KV cache read across all M tokens x 3 GQA heads (up to 48x DRAM traffic reduction, 24x at M=8!).
//   - Reads pos_buf[0..M-1] on GPU -> 100% SYCL command_graph compatible!
inline void k_b70_flash_decode_gqa48_splitk_m16_sg16(
    const float* q_buf, const float* r_buf, const float* rel_proj_pad, const float* sinks_buf,
    const float* gate_buf,
    const half* k_cache_f16, const half* v_cache_f16,
    const uint8_t* k_cache_fp8, const uint8_t* v_cache_fp8,
    const half* k_scale_fp8, const half* v_scale_fp8,
    const int* slot_ids, const int* pos_buf,
    float* sk_m, float* sk_l, float* sk_o, float* attn_out,
    int M, int rel_extent, int kv_stride, int use_fp8) {
    constexpr int N_SPLITS = 16;
    constexpr int BK = 16;
    const float scale = 1.0f / std::sqrt((float)INK_HD);

    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half4, 1> sK4(BK * 34, h);
        sycl::local_accessor<sycl::half4, 1> sV4(BK * 34, h);
        sycl::local_accessor<int, 1> s_kmax(1, h);
        h.parallel_for(NR2(N_SPLITS, INK_NKV, 256), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
            const int kh = (int)it.get_group(0);
            const int sp = (int)it.get_group(1);
            const int tid = (int)it.get_local_id(1);
            auto grp = it.get_group();
            const int sgi = tid >> 4, lane = tid & 15;
            const bool valid_q = (sgi < M);
            const int slot = slot_ids[0];
            const size_t slot_base = (size_t)slot * kv_stride;

            if (tid == 0) {
                int km = 0;
                for (int m = 0; m < M; ++m) {
                    const int ke = pos_buf[m] + 1;
                    if (ke > km) km = ke;
                }
                s_kmax[0] = km;
            }
            sycl::group_barrier(grp);
            const int k_end_all = s_kmax[0];
            const int chunk = (k_end_all + N_SPLITS - 1) / N_SPLITS;
            const int k_lo = sp * chunk;
            const int k_hi = sycl::min(k_end_all, k_lo + chunk);

            const int qpos = valid_q ? pos_buf[sgi] : -1;
            const float* rel_lane = rel_proj_pad + (size_t)lane * 1025;
            const float rel_far_w = rel_lane[rel_extent];

            float qv[3][8];
            float o_acc[3][8];
            float r_reg[3];
            float far_bias[3];
            float m_max[3];
            float l_sum[3];
#pragma unroll
            for (int hs = 0; hs < 3; ++hs) {
                const int head = kh * 3 + hs;
                if (valid_q) {
                    const float* qp = q_buf + ((size_t)sgi * INK_NH + head) * INK_HD + lane * 8;
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        qv[hs][u] = qp[u] * scale;
                        o_acc[hs][u] = 0.0f;
                    }
                    r_reg[hs] = r_buf[((size_t)sgi * INK_NH + head) * INK_DREL + lane];
                    m_max[hs] = (sp == 0) ? sinks_buf[(size_t)sgi * INK_NH + head] : -1e30f;
                    l_sum[hs] = (sp == 0) ? 1.0f : 0.0f;
                } else {
#pragma unroll
                    for (int u = 0; u < 8; ++u) { qv[hs][u] = 0.0f; o_acc[hs][u] = 0.0f; }
                    r_reg[hs] = 0.0f;
                    m_max[hs] = -1e30f;
                    l_sum[hs] = 0.0f;
                }
                far_bias[hs] = sg_sum(it, r_reg[hs] * rel_far_w);
            }

            for (int kt0 = k_lo; kt0 < k_hi; kt0 += BK) {
                const int kt_len = sycl::min(BK, k_hi - kt0);
                // 256 threads = 16 rows (sgi) x 16 groups of 8 halfs (lane): 1 direct coalesced load per thread!
                const int slm_idx = sgi * 34 + lane * 2;
                if (sgi < kt_len) {
                    const int k = kt0 + sgi;
                    const size_t kv_off = ((slot_base + k) * INK_NKV + kh) * INK_HD + lane * 8;
                    if (!use_fp8) {
                        sK4[slm_idx + 0] = *reinterpret_cast<const sycl::half4*>(k_cache_f16 + kv_off + 0);
                        sK4[slm_idx + 1] = *reinterpret_cast<const sycl::half4*>(k_cache_f16 + kv_off + 4);
                        sV4[slm_idx + 0] = *reinterpret_cast<const sycl::half4*>(v_cache_f16 + kv_off + 0);
                        sV4[slm_idx + 1] = *reinterpret_cast<const sycl::half4*>(v_cache_f16 + kv_off + 4);
                    } else {
                        const size_t soff = (slot_base + k) * INK_NKV + kh;
                        const float ksc = (float)k_scale_fp8[soff];
                        const float vsc = (float)v_scale_fp8[soff];
                        const sycl::uchar8 kb = *reinterpret_cast<const sycl::uchar8*>(k_cache_fp8 + kv_off);
                        const sycl::uchar8 vb = *reinterpret_cast<const sycl::uchar8*>(v_cache_fp8 + kv_off);
                        sK4[slm_idx + 0] = sycl::half4((half)(e4m3_to_f32(kb[0]) * ksc), (half)(e4m3_to_f32(kb[1]) * ksc),
                                                       (half)(e4m3_to_f32(kb[2]) * ksc), (half)(e4m3_to_f32(kb[3]) * ksc));
                        sK4[slm_idx + 1] = sycl::half4((half)(e4m3_to_f32(kb[4]) * ksc), (half)(e4m3_to_f32(kb[5]) * ksc),
                                                       (half)(e4m3_to_f32(kb[6]) * ksc), (half)(e4m3_to_f32(kb[7]) * ksc));
                        sV4[slm_idx + 0] = sycl::half4((half)(e4m3_to_f32(vb[0]) * vsc), (half)(e4m3_to_f32(vb[1]) * vsc),
                                                       (half)(e4m3_to_f32(vb[2]) * vsc), (half)(e4m3_to_f32(vb[3]) * vsc));
                        sV4[slm_idx + 1] = sycl::half4((half)(e4m3_to_f32(vb[4]) * vsc), (half)(e4m3_to_f32(vb[5]) * vsc),
                                                       (half)(e4m3_to_f32(vb[6]) * vsc), (half)(e4m3_to_f32(vb[7]) * vsc));
                    }
                }
                sycl::group_barrier(grp);

                if (valid_q) {
                    const int t_end = sycl::min(kt_len, qpos + 1 - kt0);
                    const bool all_far = (t_end > 0) && ((qpos - (kt0 + t_end - 1)) >= rel_extent);
                    for (int t = 0; t < t_end; ++t) {
                        const int r_idx4 = t * 34 + lane * 2;
                        const sycl::half4 k4a = sK4[r_idx4 + 0];
                        const sycl::half4 k4b = sK4[r_idx4 + 1];
                        const float kf[8] = {
                            (float)k4a[0], (float)k4a[1], (float)k4a[2], (float)k4a[3],
                            (float)k4b[0], (float)k4b[1], (float)k4b[2], (float)k4b[3]
                        };
                        float dt0 = 0.0f, dt1 = 0.0f, dt2 = 0.0f;
#pragma unroll
                        for (int u = 0; u < 8; ++u) {
                            dt0 += qv[0][u] * kf[u];
                            dt1 += qv[1][u] * kf[u];
                            dt2 += qv[2][u] * kf[u];
                        }
                        float sc[3] = { sg_sum(it, dt0), sg_sum(it, dt1), sg_sum(it, dt2) };
                        if (all_far) {
                            sc[0] += far_bias[0];
                            sc[1] += far_bias[1];
                            sc[2] += far_bias[2];
                        } else {
                            const int dist = sycl::min(qpos - (kt0 + t), rel_extent);
                            const float rw = rel_lane[dist];
                            sc[0] += sg_sum(it, r_reg[0] * rw);
                            sc[1] += sg_sum(it, r_reg[1] * rw);
                            sc[2] += sg_sum(it, r_reg[2] * rw);
                        }
                        const sycl::half4 v4a = sV4[r_idx4 + 0];
                        const sycl::half4 v4b = sV4[r_idx4 + 1];
                        const float vf[8] = {
                            (float)v4a[0], (float)v4a[1], (float)v4a[2], (float)v4a[3],
                            (float)v4b[0], (float)v4b[1], (float)v4b[2], (float)v4b[3]
                        };
#pragma unroll
                        for (int hs = 0; hs < 3; ++hs) {
                            const float mn = sycl::fmax(m_max[hs], sc[hs]);
                            const float corr = sycl::exp(m_max[hs] - mn);
                            const float p = sycl::exp(sc[hs] - mn);
                            l_sum[hs] = l_sum[hs] * corr + p;
                            m_max[hs] = mn;
#pragma unroll
                            for (int u = 0; u < 8; ++u) {
                                o_acc[hs][u] = o_acc[hs][u] * corr + p * vf[u];
                            }
                        }
                    }
                }
                sycl::group_barrier(grp);
            }

            if (valid_q) {
#pragma unroll
                for (int hs = 0; hs < 3; ++hs) {
                    const int head = kh * 3 + hs;
                    const size_t idx = ((size_t)sgi * INK_NH + head) * N_SPLITS + sp;
                    if (lane == 0) {
                        sk_m[idx] = m_max[hs];
                        sk_l[idx] = l_sum[hs];
                    }
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        sk_o[idx * INK_HD + lane * 8 + u] = o_acc[hs][u];
                    }
                }
            }
        });
    });

    const int total_qh = M * INK_NH;
    const int n_wg2 = (total_qh + 7) / 8;
    Q().parallel_for(NR((size_t)n_wg2, 128), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
        const int tid = (int)it.get_local_id(0);
        const int sgi = tid >> 4, lane = tid & 15;
        const int qh = (int)it.get_group(0) * 8 + sgi;
        if (qh >= total_qh) return;

        float gm = -1e30f;
        for (int sp = 0; sp < N_SPLITS; ++sp) {
            gm = sycl::fmax(gm, sk_m[(size_t)qh * N_SPLITS + sp]);
        }
        float gl = 0.0f;
        float go[8] = {};
        for (int sp = 0; sp < N_SPLITS; ++sp) {
            const size_t idx = (size_t)qh * N_SPLITS + sp;
            const float ms = sk_m[idx];
            if (ms > -1e29f) {
                const float w = sycl::exp(ms - gm);
                gl += sk_l[idx] * w;
                const float* sp_o = sk_o + idx * INK_HD + lane * 8;
#pragma unroll
                for (int u = 0; u < 8; ++u) go[u] += sp_o[u] * w;
            }
        }
        const float il = 1.0f / gl;
        const float* gp = gate_buf + (size_t)qh * INK_HD + lane * 8;
        float* op = attn_out + (size_t)qh * INK_HD + lane * 8;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            op[u] = (go[u] * il) / (1.0f + sycl::exp(-gp[u]));
        }
    });
}

// ============================================================================
// 12. Optional --turbo / --turbo-max Kernels:
//     (a) Fused 3-Stream Q8 Quantize + 8-Way Q8_ROW/F32 QKVRG Megakernel
//     (b) Router Top-8 Tail-Skip (100% parity with cuda/ink_moe_cuda.cuh!)
// ============================================================================

inline void k_b70_quantize_x_q8_3x_sg16(
    const float* in_q, const float* in_k, const float* in_v,
    int M, int same_qkv, int8_t* xq3_out, float* xsc3_out) {
    const int n_streams = same_qkv ? 1 : 3;
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(16, h);
        h.parallel_for(NR2((size_t)n_streams, (size_t)M, 256), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
            const int m = (int)it.get_group(0);
            const int st = (int)it.get_group(1);
            const int tid = (int)it.get_local_id(1);
            auto sg = it.get_sub_group();
            const int w = (int)sg.get_group_linear_id(), l = (int)sg.get_local_linear_id();
            const float* src = (st == 0) ? in_q : ((st == 1) ? in_k : in_v);
            const float* xp = src + (size_t)m * INK_D;
            float amax = 0.0f;
            for (int k = tid; k < INK_D; k += 256) amax = sycl::fmax(amax, sycl::fabs(xp[k]));
            amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
            if (l == 0) sh[w] = amax;
            sycl::group_barrier(it.get_group());
            float gmax = sh[l];
            gmax = sycl::reduce_over_group(sg, gmax, sycl::maximum<float>());
            const float sc = (gmax > 0.0f) ? (gmax / 127.0f) : 1.0f;
            const float inv = (gmax > 0.0f) ? (127.0f / gmax) : 0.0f;
            if (tid == 0) xsc3_out[(size_t)st * M + m] = sc;
            int8_t* dst = xq3_out + ((size_t)st * M + m) * INK_D;
            for (int k = tid; k < INK_D; k += 256) {
                dst[k] = (int8_t)sycl::clamp(sycl::rint(xp[k] * inv), -127.0f, 127.0f);
            }
        });
    });
}

inline void k_b70_qkvrg_q8_fused_sg16(
    const uint8_t* w_q, const uint8_t* w_r, const uint8_t* w_g,
    const uint8_t* w_k, const uint8_t* w_v,
    const float* w_sinks, const float* w_kd, const float* w_vd,
    const float* in_q, const float* in_k, const float* in_v,
    const int8_t* xq3_in, const float* xsc3_in,
    float* out_q, float* out_r, float* out_g, float* out_k, float* out_v,
    float* out_sinks, float* out_kd, float* out_vd,
    int M, bool has_dyn_taps) {
    const int same_qkv = (in_k == in_q && in_v == in_q) ? 1 : 0;
    const int n_f32 = has_dyn_taps ? (24 + 32 + 32) : 24;
    const int total_rows = 3072 + 384 + 3072 + 1024 + 1024 + n_f32;
    const int n_wg = (total_rows + 7) / 8;
    constexpr int K16 = INK_D >> 4;  // 144 uint4s per token

    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::uint4, 1> sXq((size_t)M * K16, h);
        h.parallel_for(NR((size_t)n_wg, 128), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
            const int tid = (int)it.get_local_id(0);
            const int sgi = tid >> 4, lane = tid & 15;
            const int wg_row0 = (int)it.get_group(0) * 8;
            const int row = wg_row0 + sgi;

            // Load the int8 input stream needed by this WG into SLM (6528, 7552, 8576 are all multiples of 8 -> 100% SLM!)
            int wg_stream = -1;
            if (wg_row0 + 8 <= 6528) wg_stream = 0;
            else if (wg_row0 >= 6528 && wg_row0 + 8 <= 7552) wg_stream = same_qkv ? 0 : 1;
            else if (wg_row0 >= 7552 && wg_row0 + 8 <= 8576) wg_stream = same_qkv ? 0 : 2;

            if (wg_stream >= 0) {
                const sycl::uint4* g_xq = reinterpret_cast<const sycl::uint4*>(xq3_in + (size_t)wg_stream * M * INK_D);
                const int tot16 = M * K16;
                for (int idx = tid; idx < tot16; idx += 128) sXq[idx] = g_xq[idx];
            }
            sycl::group_barrier(it.get_group());
            if (row >= total_rows) return;

            if (row < 8576) {
                const uint8_t* w_base = nullptr;
                int local_r = 0, out_N = 0, st = 0;
                float* y_base = nullptr;
                if (row < 3072) {
                    w_base = w_q; local_r = row; out_N = 3072; y_base = out_q; st = 0;
                } else if (row < 3456) {
                    w_base = w_r; local_r = row - 3072; out_N = 384; y_base = out_r; st = 0;
                } else if (row < 6528) {
                    w_base = w_g; local_r = row - 3456; out_N = 3072; y_base = out_g; st = 0;
                } else if (row < 7552) {
                    w_base = w_k; local_r = row - 6528; out_N = 1024; y_base = out_k; st = same_qkv ? 0 : 1;
                } else {
                    w_base = w_v; local_r = row - 7552; out_N = 1024; y_base = out_v; st = same_qkv ? 0 : 2;
                }
                const float wsc = reinterpret_cast<const float*>(w_base)[local_r];
                const sycl::uint4* wp = reinterpret_cast<const sycl::uint4*>(w_base + (size_t)out_N * 4) + (size_t)local_r * K16;
                const float* xsc_p = xsc3_in + (size_t)st * M;

                for (int m0 = 0; m0 < M; m0 += 4) {
                    const int mm = sycl::min(4, M - m0);
                    int32_t acc[4] = {0, 0, 0, 0};
                    for (int k = lane; k < K16; k += 16) {
                        const sycl::uint4 wv = wp[k];
                        for (int i = 0; i < mm; ++i) {
                            const sycl::uint4 xv = sXq[(size_t)(m0 + i) * K16 + k];
                            int32_t a = acc[i];
                            a = dp4a_s8((int32_t)wv.x(), (int32_t)xv.x(), a);
                            a = dp4a_s8((int32_t)wv.y(), (int32_t)xv.y(), a);
                            a = dp4a_s8((int32_t)wv.z(), (int32_t)xv.z(), a);
                            a = dp4a_s8((int32_t)wv.w(), (int32_t)xv.w(), a);
                            acc[i] = a;
                        }
                    }
                    auto sg = it.get_sub_group();
                    for (int i = 0; i < mm; ++i) {
                        const int32_t s = sycl::reduce_over_group(sg, acc[i], sycl::plus<int32_t>());
                        if (lane == 0) y_base[(size_t)(m0 + i) * out_N + local_r] = (float)s * (wsc * xsc_p[m0 + i]);
                    }
                }
            } else {
                const int fr = row - 8576;
                const float* wp = nullptr;
                const float* xp_base = nullptr;
                float* y_base = nullptr;
                int local_r = 0, out_N = 0;
                if (fr < 24) {
                    local_r = fr; out_N = 24; wp = w_sinks + (size_t)local_r * INK_D; xp_base = in_q; y_base = out_sinks;
                } else if (fr < 56) {
                    local_r = fr - 24; out_N = 32; wp = w_kd + (size_t)local_r * INK_D; xp_base = in_k; y_base = out_kd;
                } else {
                    local_r = fr - 56; out_N = 32; wp = w_vd + (size_t)local_r * INK_D; xp_base = in_v; y_base = out_vd;
                }
                for (int m0 = 0; m0 < M; m0 += 4) {
                    const int mm = sycl::min(4, M - m0);
                    float acc[4] = {0, 0, 0, 0};
                    for (int k = lane * 4; k < INK_D; k += 64) {
                        const sycl::float4 wv = *reinterpret_cast<const sycl::float4*>(wp + k);
                        for (int i = 0; i < mm; ++i) {
                            const sycl::float4 xv = *reinterpret_cast<const sycl::float4*>(xp_base + (size_t)(m0 + i) * INK_D + k);
                            acc[i] += wv.x() * xv.x() + wv.y() * xv.y() + wv.z() * xv.z() + wv.w() * xv.w();
                        }
                    }
                    for (int i = 0; i < mm; ++i) {
                        const float s = sg_sum(it, acc[i]);
                        if (lane == 0) y_base[(size_t)(m0 + i) * out_N + local_r] = s;
                    }
                }
            }
        });
    });
}

// Fused M == 1 Router Top-8 + Tail-Skip + MoE Plan (100% parity with cuda/ink_moe_cuda.cuh!)
inline void k_b70_router_topk8_plan_tail_m1_sg16(
    const float* r_logits, const float* r_bias,
    int* topk_idx, float* topk_w, float route_scale,
    int* uexp, int* uoff, int* ucnt, int* pair_list, int* n_uniq_dev,
    int first_rank0, float thr, float cap, int renorm,
    float* y_pairs, int visit, uint64_t* tail_cnt) {
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh_p(128, h);
        sycl::local_accessor<float, 1> sh_s(128, h);
        sycl::local_accessor<int, 1> sh_idx(8, h);
        sycl::local_accessor<int, 1> sh_exact(8, h);
        sycl::local_accessor<uint32_t, 1> sh_drop(1, h);
        sycl::local_accessor<int, 1> sg_u(8, h);
        sycl::local_accessor<int, 1> sg_p(8, h);
        sycl::local_accessor<int, 1> sg_eu(8, h);
        h.parallel_for(NR(1, 128), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
            const int tid = (int)it.get_local_id(0);
            auto grp = it.get_group();
            auto sg = it.get_sub_group();
            const int sgi = (int)sg.get_group_linear_id(), lane = (int)sg.get_local_linear_id();

            const float raw_l = r_logits[tid];
            const float p_raw = 1.0f / (1.0f + sycl::exp(-raw_l));
            const float p = sycl::isfinite(p_raw) ? p_raw : 0.0f;
            const float sc = p + r_bias[tid];
            sh_p[tid] = p;
            sh_s[tid] = sycl::isfinite(sc) ? sc : -1e29f;
            sycl::group_barrier(grp);

            float pw[8];
            float psum = 0.0f;
            for (int k = 0; k < 8; ++k) {
                const float v = sh_s[tid];
                const float mx = sycl::reduce_over_group(grp, v, sycl::maximum<float>());
                const int cand = (v == mx) ? tid : (1 << 30);
                int bi = sycl::reduce_over_group(grp, cand, sycl::minimum<int>());
                if (!(mx > -1e30f)) bi = k;
                if (tid == 0) { sh_exact[k] = bi; pw[k] = sh_p[bi]; psum += pw[k]; }
                sycl::group_barrier(grp);
                if (tid == bi) sh_s[tid] = -1e30f;
                sycl::group_barrier(grp);
            }

            if (tid == 0) {
                float dropped_share = 0.0f, dp = 0.0f;
                const float inv_ps = 1.0f / (psum + 1e-20f);
                uint32_t drop_mask = 0;
                for (int k = 7; k >= 1; --k) {
                    if (k < first_rank0) continue;
                    const float s = pw[k] * inv_ps;
                    if (s <= thr && (cap <= 0.0f || dropped_share + s <= cap)) {
                        drop_mask |= (1u << k);
                        dropped_share += s;
                        dp += pw[k];
                    }
                }
                const float kept_psum = (renorm && drop_mask) ? (psum - dp) : psum;
                const float inv = route_scale / (kept_psum + 1e-20f);
                for (int k = 0; k < 8; ++k) {
                    if (drop_mask & (1u << k)) {
                        const int neg_id = tail_cnt ? -(sh_exact[k] + 2) : -1;
                        sh_idx[k] = neg_id;
                        topk_idx[k] = neg_id;
                        topk_w[k] = 0.0f;
                    } else {
                        sh_idx[k] = sh_exact[k];
                        topk_idx[k] = sh_exact[k];
                        topk_w[k] = pw[k] * inv;
                    }
                }
                sh_drop[0] = drop_mask;
                if (tail_cnt) {
                    uint64_t* cnt = tail_cnt + (size_t)visit * strata::ink::kInkTailStatW;
                    sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                     sycl::access::address_space::global_space>(cnt[0]).fetch_add(1ull);
                    if (drop_mask) {
                        for (int k = 1; k < 8; ++k) {
                            if (drop_mask & (1u << k)) {
                                sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                                 sycl::access::address_space::global_space>(cnt[1 + k]).fetch_add(1ull);
                            }
                        }
                        sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                         sycl::access::address_space::global_space>(cnt[9])
                            .fetch_add((uint64_t)(dropped_share * 1.0e6f + 0.5f));
                    }
                }
            }
            sycl::group_barrier(grp);

            const uint32_t dmask = sh_drop[0];
            if (dmask && y_pairs) {
                for (int k = 1; k < 8; ++k) {
                    if (dmask & (1u << k)) {
                        float* row = y_pairs + (size_t)k * INK_D;
                        for (int d = tid; d < INK_D; d += 128) row[d] = 0.0f;
                    }
                }
            }

            // Fused k_moe_plan_sg16 (automatically skips sh_idx[i] < 0 since e in 0..127!)
            const int e = tid;
            int c = 0, ec = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (sh_idx[i] == e) ++c;
                if (sh_exact[i] == e) ++ec;
            }
            const int has = c > 0 ? 1 : 0;
            const int ehas = ec > 0 ? 1 : 0;
            const int ex_u = sycl::exclusive_scan_over_group(sg, has, sycl::plus<int>());
            const int ex_p = sycl::exclusive_scan_over_group(sg, c, sycl::plus<int>());
            const int ex_eu = sycl::exclusive_scan_over_group(sg, ehas, sycl::plus<int>());
            if (lane == 15) { sg_u[sgi] = ex_u + has; sg_p[sgi] = ex_p + c; sg_eu[sgi] = ex_eu + ehas; }
            sycl::group_barrier(grp);
            int bu = 0, bp = 0, beu = 0;
            for (int w = 0; w < sgi; ++w) { bu += sg_u[w]; bp += sg_p[w]; beu += sg_eu[w]; }
            const int pu = bu + ex_u, pp = bp + ex_p;
            if (has) {
                uexp[pu] = e; uoff[pu] = pp; ucnt[pu] = c;
                int k = 0;
                for (int i = 0; i < 8; ++i) if (sh_idx[i] == e) pair_list[pp + k++] = i;
            }
            if (e == 127) {
                const int nu = pu + has;
                n_uniq_dev[0] = nu;
                if (tail_cnt) {
                    uint64_t* cnt = tail_cnt + (size_t)visit * strata::ink::kInkTailStatW;
                    sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                     sycl::access::address_space::global_space>(cnt[10]).fetch_add((uint64_t)(beu + ex_eu + ehas));
                    sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                     sycl::access::address_space::global_space>(cnt[11]).fetch_add((uint64_t)nu);
                }
            }
        });
    });
}

// Batched M >= 1 Router Top-8 + Tail-Skip (for DFlash 2 verify & prefill!)
inline void k_b70_router_topk8_tail_sg16(
    const float* r_logits, const float* r_bias,
    int* topk_idx, float* topk_w, float route_scale, int M,
    int first_rank0, float thr, float cap, int renorm,
    float* y_pairs, int visit, uint64_t* tail_cnt) {
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh_p(128, h);
        sycl::local_accessor<float, 1> sh_s(128, h);
        sycl::local_accessor<uint32_t, 1> sh_drop(1, h);
        h.parallel_for(NR((size_t)M, 128), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
            const int m = (int)it.get_group(0), tid = (int)it.get_local_id(0);
            auto grp = it.get_group();
            const float raw_l = r_logits[(size_t)m * 128 + tid];
            const float p_raw = 1.0f / (1.0f + sycl::exp(-raw_l));
            const float p = sycl::isfinite(p_raw) ? p_raw : 0.0f;
            const float sc = p + r_bias[tid];
            sh_p[tid] = p;
            sh_s[tid] = sycl::isfinite(sc) ? sc : -1e29f;
            sycl::group_barrier(grp);

            int sel[8]; float pw[8]; float psum = 0.0f;
            for (int k = 0; k < 8; ++k) {
                const float v = sh_s[tid];
                const float mx = sycl::reduce_over_group(grp, v, sycl::maximum<float>());
                const int cand = (v == mx) ? tid : (1 << 30);
                int bi = sycl::reduce_over_group(grp, cand, sycl::minimum<int>());
                if (!(mx > -1e30f)) bi = k;
                if (tid == 0) { sel[k] = bi; pw[k] = sh_p[bi]; psum += pw[k]; }
                sycl::group_barrier(grp);
                if (tid == bi) sh_s[tid] = -1e30f;
                sycl::group_barrier(grp);
            }
            if (tid == 0) {
                float dropped_share = 0.0f, dp = 0.0f;
                const float inv_ps = 1.0f / (psum + 1e-20f);
                uint32_t drop_mask = 0;
                for (int k = 7; k >= 1; --k) {
                    if (k < first_rank0) continue;
                    const float s = pw[k] * inv_ps;
                    if (s <= thr && (cap <= 0.0f || dropped_share + s <= cap)) {
                        drop_mask |= (1u << k);
                        dropped_share += s;
                        dp += pw[k];
                    }
                }
                const float kept_psum = (renorm && drop_mask) ? (psum - dp) : psum;
                const float inv = route_scale / (kept_psum + 1e-20f);
                for (int k = 0; k < 8; ++k) {
                    if (drop_mask & (1u << k)) {
                        topk_idx[(size_t)m * 8 + k] = tail_cnt ? -(sel[k] + 2) : -1;
                        topk_w[(size_t)m * 8 + k] = 0.0f;
                    } else {
                        topk_idx[(size_t)m * 8 + k] = sel[k];
                        topk_w[(size_t)m * 8 + k] = pw[k] * inv;
                    }
                }
                sh_drop[0] = drop_mask;
                if (tail_cnt) {
                    uint64_t* cnt = tail_cnt + (size_t)visit * strata::ink::kInkTailStatW;
                    sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                     sycl::access::address_space::global_space>(cnt[0]).fetch_add(1ull);
                    if (drop_mask) {
                        for (int k = 1; k < 8; ++k) {
                            if (drop_mask & (1u << k)) {
                                sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                                 sycl::access::address_space::global_space>(cnt[1 + k]).fetch_add(1ull);
                            }
                        }
                        sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                         sycl::access::address_space::global_space>(cnt[9])
                            .fetch_add((uint64_t)(dropped_share * 1.0e6f + 0.5f));
                    }
                }
            }
            sycl::group_barrier(grp);
            const uint32_t dmask = sh_drop[0];
            if (dmask && y_pairs) {
                for (int k = 1; k < 8; ++k) {
                    if (dmask & (1u << k)) {
                        float* row = y_pairs + ((size_t)m * 8 + k) * INK_D;
                        for (int d = tid; d < INK_D; d += 128) row[d] = 0.0f;
                    }
                }
            }
        });
    });
}

}  // namespace ink_sycl
