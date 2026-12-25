// ncx_gdp_prefill.cuh - Cleanroom Milestone 3 GDP Prefill:
//   1. In-place tiled conv1d + SiLU reading/writing strided d_gdp_fused[T, 18528] (eliminates nc_split_6_bf16 and d_gdp_q/k/v/qc/kc/vc!).
//   2. Gram-coupled warp-specialized gdp_scan_prompt (B=8 token chunk, 24 Householder steps, zero cuBLAS SGEMM, zero WY workspace).
//   3. Strided gated o-norm reading Gate directly from d_gdp_fused + 16896.
// Portable across CUDA (sm_70..sm_120) and HIP (RDNA2..RDNA4).
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once
#if !defined(STRATA_USE_HIP)
#include <cuda_fp16.h>
#endif

#if !defined(STRATA_USE_HIP)
#include <type_traits>
#endif

#include "ncx_gdp_halo_plan.hpp"

namespace ncx {
namespace gdppp {

template <int HEADS>
struct GdpLayout {
    static constexpr int DQ = HEADS * 128;
    static constexpr int DK = HEADS * 384;
    static constexpr int DV = HEADS * 192;
    static constexpr int DG = HEADS * 64;
    static constexpr int DD = HEADS;
    static constexpr int DB = HEADS * 3;
    static constexpr int Q_OFF = 0;
    static constexpr int K_OFF = DQ;
    static constexpr int V_OFF = DQ + DK;
    static constexpr int G_OFF = DQ + DK + DV;
    static constexpr int D_OFF = DQ + DK + DV + DG;
    static constexpr int B_OFF = DQ + DK + DV + DG + DD;
    static constexpr int QKV_C = DQ + DK + DV;
    static constexpr int FUSED_STRIDE = DQ + DK + DV + DG + DD + DB;
};

#define GDP_USE_LAYOUT(HEADS)                                                                    \
    using L_ = GdpLayout<HEADS>;                                                                 \
    constexpr int Q_OFF = L_::Q_OFF; (void)Q_OFF;                                                \
    constexpr int K_OFF = L_::K_OFF; (void)K_OFF;                                                \
    constexpr int V_OFF = L_::V_OFF; (void)V_OFF;                                                \
    constexpr int G_OFF = L_::G_OFF; (void)G_OFF;                                                \
    constexpr int D_OFF = L_::D_OFF; (void)D_OFF;                                                \
    constexpr int B_OFF = L_::B_OFF; (void)B_OFF;                                                \
    constexpr int QKV_C = L_::QKV_C; (void)QKV_C;                                                \
    constexpr int FUSED_STRIDE = L_::FUSED_STRIDE; (void)FUSED_STRIDE

constexpr int FUSED_STRIDE = 18528;  // DQ(3072) + DK(9216) + DV(4608) + DG(1536) + DD(24) + DB(72)
constexpr int Q_OFF = 0;
constexpr int K_OFF = 3072;
constexpr int V_OFF = 12288;
constexpr int G_OFF = 16896;
constexpr int D_OFF = 18432;
constexpr int B_OFF = 18456;
constexpr int QKV_C = 16896;         // 3072 + 9216 + 4608
constexpr int CONV_BT = 256;
static_assert(QKV_C == kGdpQkvC, "kGdpQkvC in ncx_gdp_halo_plan.hpp must match QKV_C");
static_assert(CONV_BT == kGdpConvBt, "kGdpConvBt in ncx_gdp_halo_plan.hpp must match CONV_BT");

__device__ __forceinline__ float bf2f_u(const __nv_bfloat16& x) { return __bfloat162float(x); }
__device__ __forceinline__ __nv_bfloat16 f2bf_u(float x) { return __float2bfloat16_rn(x); }
__device__ __forceinline__ float4 ld_bf16x4(const __nv_bfloat16* p) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xFFFF0000u),
                       __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xFFFF0000u));
}
__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float softplus_f(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

__device__ __forceinline__ float wsum32(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Phase 1 of in-place tiled conv1d: snapshot tile boundary halos [n_tiles, 3, QKV_C] and update live q/k/v_conv state.
template <int HEADS = 24>
__global__ void __launch_bounds__(256) k_gdp_save_halos(
    const __nv_bfloat16* __restrict__ fused, int T, int n_tiles,
    __nv_bfloat16* __restrict__ q_conv, __nv_bfloat16* __restrict__ k_conv, __nv_bfloat16* __restrict__ v_conv,
    __nv_bfloat16* __restrict__ halo) {
    GDP_USE_LAYOUT(HEADS);
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= QKV_C) return;
    __nv_bfloat16* st;
    if (c < K_OFF) st = q_conv + (size_t)c * 3;
    else if (c < V_OFF) st = k_conv + (size_t)(c - K_OFF) * 3;
    else st = v_conv + (size_t)(c - V_OFF) * 3;

    const __nv_bfloat16 s0 = st[0], s1 = st[1], s2 = st[2];
    halo[(size_t)0 * QKV_C + c] = s0;
    halo[(size_t)1 * QKV_C + c] = s1;
    halo[(size_t)2 * QKV_C + c] = s2;

    for (int tb = 1; tb < n_tiles; ++tb) {
        const int base = tb * CONV_BT;
        halo[((size_t)tb * 3 + 0) * QKV_C + c] = fused[(size_t)(base - 3) * FUSED_STRIDE + c];
        halo[((size_t)tb * 3 + 1) * QKV_C + c] = fused[(size_t)(base - 2) * FUSED_STRIDE + c];
        halo[((size_t)tb * 3 + 2) * QKV_C + c] = fused[(size_t)(base - 1) * FUSED_STRIDE + c];
    }

    if (T >= 3) {
        st[0] = fused[(size_t)(T - 3) * FUSED_STRIDE + c];
        st[1] = fused[(size_t)(T - 2) * FUSED_STRIDE + c];
        st[2] = fused[(size_t)(T - 1) * FUSED_STRIDE + c];
    } else if (T == 2) {
        st[0] = s2;
        st[1] = fused[(size_t)0 * FUSED_STRIDE + c];
        st[2] = fused[(size_t)1 * FUSED_STRIDE + c];
    } else if (T == 1) {
        st[0] = s1;
        st[1] = s2;
        st[2] = fused[(size_t)0 * FUSED_STRIDE + c];
    }
}

// Phase 2 of in-place tiled conv1d: grid(QKV_C / 128, n_tiles), 128 threads/block.
// Coalesced 256-byte row reads & in-place writes directly on d_gdp_fused[T, FUSED_STRIDE].
template <int HEADS = 24>
__global__ void __launch_bounds__(128) k_gdp_conv1d_silu_tiled_inplace(
    __nv_bfloat16* __restrict__ fused, const __nv_bfloat16* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ halo, int T) {
    GDP_USE_LAYOUT(HEADS);
    const int c = blockIdx.x * 128 + threadIdx.x;
    if (c >= QKV_C) return;
    const int tb = blockIdx.y;
    const int t0 = tb * CONV_BT;
    const int t1 = min(T, t0 + CONV_BT);

    const float4 wv = ld_bf16x4(conv_w + (size_t)c * 4);
    float s0 = bf2f_u(halo[((size_t)tb * 3 + 0) * QKV_C + c]);
    float s1 = bf2f_u(halo[((size_t)tb * 3 + 1) * QKV_C + c]);
    float s2 = bf2f_u(halo[((size_t)tb * 3 + 2) * QKV_C + c]);

    for (int t = t0; t < t1; ++t) {
        __nv_bfloat16* p = fused + (size_t)t * FUSED_STRIDE + c;
        const float x = bf2f_u(*p);
        const float y = fmaf(s0, wv.x, fmaf(s1, wv.y, fmaf(s2, wv.z, x * wv.w)));
        *p = f2bf_u(silu_f(y));
        s0 = s1;
        s1 = s2;
        s2 = x;
    }
}

// Gram-coupled warp-specialized GDP prompt scan (B = 8 tokens -> M = 24 Householder-3 steps).
// Reads Q, K, V, Decay, Beta directly from strided d_gdp_fused[T, 18528]; writes out[T, 24, 64] BF16 and updates ssm[24, 64, 128].
// Grid: dim3(24, 8) = 192 blocks, 128 threads (4 warps x 2 dv rows = 8 dv rows/block). ~22.5 KiB SMEM -> 4 CTAs/SM.
template <int HEADS = 24>
__global__ void __launch_bounds__(128, 4) k_gdp_scan_prompt(
    const __nv_bfloat16* __restrict__ fused,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state, __nv_bfloat16* __restrict__ out,
    int T, int H, float decay_lower_bound) {
    GDP_USE_LAYOUT(HEADS);
    const int h = blockIdx.x;
    const int dv0 = blockIdx.y * 8;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) float sK[24][128];
    __shared__ __align__(16) float sQ[8][128];
    __shared__ float sG[24][25];
    __shared__ float sAQ[8][25];
    __shared__ float sV[24][8];
    __shared__ float sSK[8][24];
    __shared__ float sSQ[8][8];
    __shared__ float sU[8][24];
    __shared__ float s_beta[24];
    __shared__ float s_gp[8];
    __shared__ float s_ge[8];
    __shared__ float s_gr[8][8];

    float4* head_state4 = reinterpret_cast<float4*>(ssm_state + (size_t)h * 64 * 128);
    float4 s0 = head_state4[(size_t)(dv0 + wid * 2) * 32 + lane];
    float4 s1 = head_state4[(size_t)(dv0 + wid * 2 + 1) * 32 + lane];

    const float neg_exp_a = -expf(A_log[h]);
    const float bias_h = dt_bias[h];
    const float q_scale = rsqrtf(128.0f);

    for (int t0 = 0; t0 < T; t0 += 8) {
        const int tc = min(8, T - t0);
        const int mc = tc * 3;

        // 1. Load & L2-normalize K[0..mc-1], Q[0..tc-1], V[0..mc-1][0..7], beta[0..mc-1], g[0..tc-1]
        for (int idx = wid; idx < 32; idx += 4) {
            if (idx < 24) {
                if (idx < mc) {
                    const int tl = idx / 3;
                    const int u = idx - tl * 3;
                    const __nv_bfloat16* row = fused + (size_t)(t0 + tl) * FUSED_STRIDE;
                    const float4 kv = ld_bf16x4(row + K_OFF + (h * 3 + u) * 128 + lane * 4);
                    const float ksq = wsum32(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
                    const float kinv = rsqrtf(ksq + 1e-6f);
                    *reinterpret_cast<float4*>(&sK[idx][lane * 4]) = make_float4(kv.x * kinv, kv.y * kinv, kv.z * kinv, kv.w * kinv);
                    if (lane < 8) {
                        sV[idx][lane] = bf2f_u(row[V_OFF + (h * 3 + u) * 64 + dv0 + lane]);
                    }
                    if (lane == 0) {
                        s_beta[idx] = sigmoid_f(bf2f_u(row[B_OFF + h * 3 + u]));
                    }
                }
            } else {
                const int ql = idx - 24;
                if (ql < tc) {
                    const __nv_bfloat16* row = fused + (size_t)(t0 + ql) * FUSED_STRIDE;
                    const float4 qv = ld_bf16x4(row + Q_OFF + h * 128 + lane * 4);
                    const float qsq = wsum32(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
                    const float qinv = rsqrtf(qsq + 1e-6f) * q_scale;
                    *reinterpret_cast<float4*>(&sQ[ql][lane * 4]) = make_float4(qv.x * qinv, qv.y * qinv, qv.z * qinv, qv.w * qinv);
                }
            }
        }
        if (tid < 8) {
            float g_val = 1.0f;
            if (tid < tc) {
                const float d_in = bf2f_u(fused[(size_t)(t0 + tid) * FUSED_STRIDE + D_OFF + h]) + bias_h;
                g_val = expf(fmaxf(neg_exp_a * softplus_f(d_in), decay_lower_bound));
            }
            s_gp[tid] = g_val;
        }
        __syncthreads();

        if (tid < 8) {
            float f = 1.0f;
            for (int b = tid; b >= 0; --b) {
                s_gr[tid][b] = f;
                f *= s_gp[b];
            }
            s_ge[tid] = f;
        }
        __syncthreads();
        if (tid < 8) {
            const float gp_t = s_ge[tid];
            s_gp[tid] = gp_t;
            s_ge[tid] = (tid < tc) ? s_gr[tc - 1][tid] : 1.0f;
        }
        __syncthreads();

        // 2a. State projections S_0 @ K[0..mc-1] and S_0 @ Q[0..tc-1]
        for (int i = 0; i < mc; ++i) {
            const float4 k4 = *reinterpret_cast<const float4*>(&sK[i][lane * 4]);
            const float d0 = wsum32(s0.x * k4.x + s0.y * k4.y + s0.z * k4.z + s0.w * k4.w);
            const float d1 = wsum32(s1.x * k4.x + s1.y * k4.y + s1.z * k4.z + s1.w * k4.w);
            if (lane == 0) {
                sSK[wid * 2 + 0][i] = d0;
                sSK[wid * 2 + 1][i] = d1;
            }
        }
        for (int q = 0; q < tc; ++q) {
            const float4 q4 = *reinterpret_cast<const float4*>(&sQ[q][lane * 4]);
            const float d0 = wsum32(s0.x * q4.x + s0.y * q4.y + s0.z * q4.z + s0.w * q4.w);
            const float d1 = wsum32(s1.x * q4.x + s1.y * q4.y + s1.z * q4.z + s1.w * q4.w);
            if (lane == 0) {
                sSQ[wid * 2 + 0][q] = d0;
                sSQ[wid * 2 + 1][q] = d1;
            }
        }

        // 2b. Key-Key strictly lower-triangular Gram sG[i][j] (j < i) and Query-Key causal Gram sAQ[q][j] (j < 3*(q+1))
        for (int i = 1; i < mc; ++i) {
            const float4 ki = *reinterpret_cast<const float4*>(&sK[i][lane * 4]);
            const int ti = i / 3;
            for (int j = wid; j < i; j += 4) {
                const float4 kj = *reinterpret_cast<const float4*>(&sK[j][lane * 4]);
                const float dot = wsum32(ki.x * kj.x + ki.y * kj.y + ki.z * kj.z + ki.w * kj.w);
                if (lane == 0) sG[i][j] = dot * s_gr[ti][j / 3];
            }
        }
        for (int q = 0; q < tc; ++q) {
            const float4 qq = *reinterpret_cast<const float4*>(&sQ[q][lane * 4]);
            const int jend = 3 * (q + 1);
            for (int j = wid; j < jend; j += 4) {
                const float4 kj = *reinterpret_cast<const float4*>(&sK[j][lane * 4]);
                const float dot = wsum32(qq.x * kj.x + qq.y * kj.y + qq.z * kj.z + qq.w * kj.w);
                if (lane == 0) sAQ[q][j] = dot * s_gr[q][j / 3];
            }
        }
        __syncthreads();

        // 3. Scalar triangular solve (8 dv rows in parallel across lanes 0..7 of warp 0)
        if (tid < 8) {
            const int r = tid;
            for (int i = 0; i < mc; ++i) {
                float acc = s_gp[i / 3] * sSK[r][i];
                for (int j = 0; j < i; ++j) acc = fmaf(sG[i][j], sU[r][j], acc);
                sU[r][i] = s_beta[i] * (sV[i][r] - acc);
            }
            for (int q = 0; q < tc; ++q) {
                float o = s_gp[q] * sSQ[r][q];
                const int jend = 3 * (q + 1);
                for (int j = 0; j < jend; ++j) o = fmaf(sAQ[q][j], sU[r][j], o);
                out[((size_t)(t0 + q) * H + h) * 64 + dv0 + r] = f2bf_u(o);
            }
            for (int i = 0; i < mc; ++i) sU[r][i] *= s_ge[i / 3];
        }
        __syncthreads();

        // 4. Batched rank-24 state update (pure register FMA)
        const float g_tot = s_gp[tc - 1];
        s0.x *= g_tot; s0.y *= g_tot; s0.z *= g_tot; s0.w *= g_tot;
        s1.x *= g_tot; s1.y *= g_tot; s1.z *= g_tot; s1.w *= g_tot;
        for (int i = 0; i < mc; ++i) {
            const float4 k4 = *reinterpret_cast<const float4*>(&sK[i][lane * 4]);
            const float w0 = sU[wid * 2 + 0][i];
            const float w1 = sU[wid * 2 + 1][i];
            s0.x = fmaf(w0, k4.x, s0.x); s0.y = fmaf(w0, k4.y, s0.y); s0.z = fmaf(w0, k4.z, s0.z); s0.w = fmaf(w0, k4.w, s0.w);
            s1.x = fmaf(w1, k4.x, s1.x); s1.y = fmaf(w1, k4.y, s1.y); s1.z = fmaf(w1, k4.z, s1.z); s1.w = fmaf(w1, k4.w, s1.w);
        }
        __syncthreads();
    }

    head_state4[(size_t)(dv0 + wid * 2) * 32 + lane] = s0;
    head_state4[(size_t)(dv0 + wid * 2 + 1) * 32 + lane] = s1;
}

#if !defined(STRATA_USE_HIP)
__device__ __forceinline__ float dot4f(const float4& a, const float4& b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }

// 32 butterfly sums at once: lane l ends with the sum over the warp of v[l] (the pairing of wsum32), 31 shuffles instead of 160
template <int S>
__device__ __forceinline__ void wsum32_t_stage(float (&v)[32], int lane) {
    const bool up = (lane & S) != 0;
    #pragma unroll
    for (int i = 0; i < S; ++i) {
        const float send = up ? v[i] : v[i + S];
        const float keep = up ? v[i + S] : v[i];
        v[i] = keep + __shfl_xor_sync(0xffffffffu, send, S);
    }
}
__device__ __forceinline__ float wsum32_t(float (&v)[32], int lane) {
    wsum32_t_stage<16>(v, lane);
    wsum32_t_stage<8>(v, lane);
    wsum32_t_stage<4>(v, lane);
    wsum32_t_stage<2>(v, lane);
    wsum32_t_stage<1>(v, lane);
    return v[0];
}

// The per-step decay products of k_gdp_scan_prompt (s_gr 8x8 | s_gp 8 | s_ge 8 per 8-token step and head), computed ahead by the same operations.
constexpr int GATE_REC = 80;
__global__ void __launch_bounds__(32) k_gdp_gates_v70(const __nv_bfloat16* __restrict__ fused, const float* __restrict__ A_log, const float* __restrict__ dt_bias,
                                                      float* __restrict__ gates, int T, int H, float decay_lower_bound) {
    const int step = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    const int t0 = step * 8;
    const int tc = min(8, T - t0);
    __shared__ float s_gp[8], s_ge[8], s_gr[8][8];
    if (tid < 8) {
        const float neg_exp_a = -expf(A_log[h]);
        const float bias_h = dt_bias[h];
        float g_val = 1.0f;
        if (tid < tc) {
            const float d_in = bf2f_u(fused[(size_t)(t0 + tid) * FUSED_STRIDE + D_OFF + h]) + bias_h;
            g_val = expf(fmaxf(neg_exp_a * softplus_f(d_in), decay_lower_bound));
        }
        s_gp[tid] = g_val;
        for (int b = 0; b < 8; ++b) s_gr[tid][b] = 0.0f;
    }
    __syncwarp();
    if (tid < 8) {
        float f = 1.0f;
        for (int b = tid; b >= 0; --b) {
            s_gr[tid][b] = f;
            f *= s_gp[b];
        }
        s_ge[tid] = f;
    }
    __syncwarp();
    float* rec = gates + ((size_t)step * H + h) * GATE_REC;
    if (tid < 8) {
        rec[64 + tid] = s_ge[tid];
        rec[72 + tid] = (tid < tc) ? s_gr[tc - 1][tid] : 1.0f;
    }
    for (int i = tid; i < 64; i += 32) rec[i] = s_gr[i >> 3][i & 7];
}

// k_gdp_scan_prompt for sm_70: two blocks of 32 dv rows per head (one row per warp); each warp turns its state projections and one Gram row
// into a single 32-way transposed reduction; the triangular solve runs column-parallel across lanes; the inputs of step t+8 are loaded while
// step t computes.
__global__ void __launch_bounds__(1024, 1) k_gdp_scan_prompt_v70(
    const __nv_bfloat16* __restrict__ fused, const float* __restrict__ gates,
    float* __restrict__ ssm_state, __nv_bfloat16* __restrict__ out,
    int T, int H) {
    const int h = blockIdx.x;
    const int dv0 = blockIdx.y * 32;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) float sX[32][128];
    __shared__ float sG[24][25];
    __shared__ float sAQ[8][25];
    __shared__ float sV[24][32];
    __shared__ float sSK[32][24];
    __shared__ float sSQ[32][8];
    __shared__ float sU[32][24];
    __shared__ float s_beta[24];
    __shared__ float s_gp[8];
    __shared__ float s_ge[8];
    __shared__ float s_gr[8][8];

    float4* head_state4 = reinterpret_cast<float4*>(ssm_state + (size_t)h * 64 * 128);
    float4 s = head_state4[(size_t)(dv0 + wid) * 32 + lane];

    const float q_scale = rsqrtf(128.0f);
    const bool isk = wid < 24;
    const int tl = isk ? wid / 3 : wid - 24;
    const int u = isk ? wid - tl * 3 : 0;
    const size_t xoff = isk ? (size_t)(K_OFF + (h * 3 + u) * 128 + lane * 4) : (size_t)(Q_OFF + h * 128 + lane * 4);

    float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
    __nv_bfloat16 vraw = __float2bfloat16(0.f), braw = __float2bfloat16(0.f);
    float grec = 0.f;
    auto fetch = [&](int t0) {
        const int tc = min(8, T - t0);
        xv = make_float4(0.f, 0.f, 0.f, 0.f);
        if (tl < tc) {
            const __nv_bfloat16* row = fused + (size_t)(t0 + tl) * FUSED_STRIDE;
            xv = ld_bf16x4(row + xoff);
            if (isk) {
                vraw = row[V_OFF + (h * 3 + u) * 64 + dv0 + lane];
                if (lane == 0) braw = row[B_OFF + h * 3 + u];
            }
        }
        if (tid < GATE_REC) grec = gates[((size_t)(t0 >> 3) * H + h) * GATE_REC + tid];
    };
    fetch(0);

    for (int t0 = 0; t0 < T; t0 += 8) {
        const int tc = min(8, T - t0);
        const int mc = tc * 3;
        {
            const bool valid = tl < tc;
            const float ss = wsum32(dot4f(xv, xv));
            float sc = 0.f;
            if (valid) sc = isk ? rsqrtf(ss + 1e-6f) : rsqrtf(ss + 1e-6f) * q_scale;
            *reinterpret_cast<float4*>(&sX[wid][lane * 4]) = make_float4(xv.x * sc, xv.y * sc, xv.z * sc, xv.w * sc);
            if (isk && valid) {
                sV[wid][lane] = bf2f_u(vraw);
                if (lane == 0) s_beta[wid] = sigmoid_f(bf2f_u(braw));
            }
            if (tid < 64) s_gr[tid >> 3][tid & 7] = grec;
            else if (tid < 72) s_gp[tid - 64] = grec;
            else if (tid < GATE_REC) s_ge[tid - 72] = grec;
        }
        __syncthreads();
        if (t0 + 8 < T) fetch(t0 + 8);

        {
            float p[32];
            #pragma unroll
            for (int j = 0; j < 32; ++j) p[j] = dot4f(s, *reinterpret_cast<const float4*>(&sX[j][lane * 4]));
            const float d = wsum32_t(p, lane);
            if (lane < mc) sSK[wid][lane] = d;
            else if (lane >= 24 && lane - 24 < tc) sSQ[wid][lane - 24] = d;
        }
        {
            const bool rowk = wid < 24;
            const int q = wid - 24;
            if (rowk ? (wid >= 1 && wid < mc) : (q < tc)) {
                const float4 xi = *reinterpret_cast<const float4*>(&sX[wid][lane * 4]);
                float p[32];
                #pragma unroll
                for (int j = 0; j < 32; ++j) p[j] = dot4f(xi, *reinterpret_cast<const float4*>(&sX[j][lane * 4]));
                const float d = wsum32_t(p, lane);
                if (rowk) {
                    if (lane < wid) sG[wid][lane] = d * s_gr[wid / 3][lane / 3];
                } else if (lane < 3 * (q + 1)) {
                    sAQ[q][lane] = d * s_gr[q][lane / 3];
                }
            }
        }
        __syncthreads();

        {
            const int r = wid;
            const bool act = lane < mc;
            float acc = 0.f, bl = 0.f, vl = 0.f;
            if (act) {
                acc = s_gp[lane / 3] * sSK[r][lane];
                bl = s_beta[lane];
                vl = sV[lane][r];
            }
            #pragma unroll
            for (int j = 0; j < 24; ++j) {
                if (j >= mc) break;
                float uj = 0.f;
                if (lane == j) uj = bl * (vl - acc);
                uj = __shfl_sync(0xffffffffu, uj, j);
                if (lane == j) sU[r][j] = uj;
                if (lane > j && act) acc = fmaf(sG[lane][j], uj, acc);
            }
        }
        __syncthreads();

        if (tid < 256) {
            const int q = tid >> 5, r = tid & 31;
            if (q < tc) {
                float o = s_gp[q] * sSQ[r][q];
                const int jend = 3 * (q + 1);
                for (int j = 0; j < jend; ++j) o = fmaf(sAQ[q][j], sU[r][j], o);
                out[((size_t)(t0 + q) * H + h) * 64 + dv0 + r] = f2bf_u(o);
            }
        }
        const float g_tot = s_gp[tc - 1];
        s.x *= g_tot; s.y *= g_tot; s.z *= g_tot; s.w *= g_tot;
        for (int i = 0; i < mc; ++i) {
            const float4 k4 = *reinterpret_cast<const float4*>(&sX[i][lane * 4]);
            const float w0 = sU[wid][i] * s_ge[i / 3];
            s.x = fmaf(w0, k4.x, s.x); s.y = fmaf(w0, k4.y, s.y); s.z = fmaf(w0, k4.z, s.z); s.w = fmaf(w0, k4.w, s.w);
        }
        __syncthreads();
    }

    head_state4[(size_t)(dv0 + wid) * 32 + lane] = s;
}
#endif  // !STRATA_USE_HIP

#if !defined(STRATA_USE_HIP)
__device__ __forceinline__ uint32_t f32_to_tf32(float f) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(f));
    return r;
#else
    return __float_as_uint(f);
#endif
}

__device__ __forceinline__ void mma_m16n8k8_tf32(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d; (void)a; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void mma_m16n8k16_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d; (void)a; (void)b0; (void)b1;
#endif
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
using Wy16 = __nv_bfloat16;
__device__ __forceinline__ Wy16 f2wy(float x) { return f2bf_u(x); }
__device__ __forceinline__ float wy2f(Wy16 x) { return bf2f_u(x); }
__device__ __forceinline__ uint16_t wy_bits(Wy16 x) { return __bfloat16_as_ushort(x); }
#else
using Wy16 = __half;
__device__ __forceinline__ Wy16 f2wy(float x) { return __float2half_rn(fminf(fmaxf(x, -65504.0f), 65504.0f)); }
__device__ __forceinline__ float wy2f(Wy16 x) { return __half2float(x); }
__device__ __forceinline__ uint16_t wy_bits(Wy16 x) { return __half_as_ushort(x); }
#endif

__device__ __forceinline__ void mma_m16n8k16_wy(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    mma_m16n8k16_bf16(d, a, b0, b1);
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    // Turing sm_75: 2x m16n8k8.f16 has identical fragment layout (k=0..7 via a[0..1],b0; k=8..15 via a[2..3],b1)
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[2]), "r"(a[3]), "r"(b1));
#else
    (void)d; (void)a; (void)b0; (void)b1;
#endif
}

// Per-(chunk, head) workspace layout for C=16 (M=48) 2-stage TC Chunkwise WY GDP scan (all 16-byte aligned).
constexpr size_t WY_W_OFF     = 0;                       // [48, 128] bf16 = 12288 B
constexpr size_t WY_KEND_OFF  = WY_W_OFF + 12288;        // [48, 128] bf16 = 12288 B
constexpr size_t WY_QEFF_OFF  = WY_KEND_OFF + 12288;     // [16, 128] bf16 = 4096 B
constexpr size_t WY_U0_OFF    = WY_QEFF_OFF + 4096;      // [48,  64] bf16 = 6144 B
constexpr size_t WY_O0_OFF    = WY_U0_OFF + 6144;        // [16,  64] bf16 = 2048 B
constexpr size_t WY_GTOT_OFF  = WY_O0_OFF + 2048;        // [1] f32 (16 B padded)
constexpr size_t WY_CHUNK_BYTES = WY_GTOT_OFF + 16;      // 36880 B

// Stage 1: Parallel chunkwise WY preparation (C = 16 tokens, M = 48 HH steps, grid(sub_chunks, H), 128 threads/block).
// All chunks run 100% in parallel with BF16 TC Gram + FP32 parallel forward-substitution (zero cuBLAS!).
template <int HEADS = 24>
__global__ void __launch_bounds__(128, 2) k_gdp_wy_prep_c16(
    const __nv_bfloat16* __restrict__ fused,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    uint8_t* __restrict__ ws_base,
    int t_base, int T, int H, float decay_lower_bound) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    GDP_USE_LAYOUT(HEADS);
    const int ch = blockIdx.x;
    const int h = blockIdx.y;
    const int t0 = t_base + ch * 16;
    const int tc = min(16, T - t0);
    if (tc <= 0) return;
    const int mc = tc * 3;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int r = lane >> 2;
    const int c = lane & 3;

    uint8_t* cws = ws_base + ((size_t)ch * H + h) * WY_CHUNK_BYTES;
    Wy16* ws_W    = reinterpret_cast<Wy16*>(cws + WY_W_OFF);
    Wy16* ws_Kend = reinterpret_cast<Wy16*>(cws + WY_KEND_OFF);
    Wy16* ws_Qeff = reinterpret_cast<Wy16*>(cws + WY_QEFF_OFF);
    Wy16* ws_U0   = reinterpret_cast<Wy16*>(cws + WY_U0_OFF);
    Wy16* ws_O0   = reinterpret_cast<Wy16*>(cws + WY_O0_OFF);
    float* ws_gtot         = reinterpret_cast<float*>(cws + WY_GTOT_OFF);

    __shared__ float sG[64][49];
    __shared__ union {
        Wy16 sKQ[64][136];
        float sW[48][129];
    } sh;
    __shared__ Wy16 sQ_save[16][128];
    __shared__ float s_beta[48];
    __shared__ float s_kinv[48];
    __shared__ float s_gp[16];
    __shared__ float s_ge[16];
    __shared__ float s_gr[16][16];

    const float neg_exp_a = -expf(A_log[h]);
    const float bias_h = dt_bias[h];
    const float q_scale = rsqrtf(128.0f);

    // 1a. Cumulative intra-chunk decays
    if (tid < 16) {
        float g_val = 1.0f;
        if (tid < tc) {
            const float d_in = bf2f_u(fused[(size_t)(t0 + tid) * FUSED_STRIDE + D_OFF + h]) + bias_h;
            g_val = expf(fmaxf(neg_exp_a * softplus_f(d_in), decay_lower_bound));
        }
        s_gp[tid] = g_val;
    }
    __syncthreads();
    if (tid < 16) {
        float f = 1.0f;
        for (int b = tid; b >= 0; --b) {
            s_gr[tid][b] = f;
            f *= s_gp[b];
        }
        s_ge[tid] = f;
    }
    __syncthreads();
    if (tid < 16) {
        const float gp_t = s_ge[tid];
        s_gp[tid] = gp_t;
        s_ge[tid] = (tid < tc) ? s_gr[tc - 1][tid] : 1.0f;
    }
    __syncthreads();

    // 1b. Load & L2-normalize K[0..mc-1] + Q[0..tc-1]; write K_end directly to workspace
    for (int idx = wid; idx < 64; idx += 4) {
        if (idx < 48) {
            if (idx < mc) {
                const int tl = idx / 3;
                const int u = idx - tl * 3;
                const __nv_bfloat16* row = fused + (size_t)(t0 + tl) * FUSED_STRIDE;
                const float4 kv = ld_bf16x4(row + K_OFF + (h * 3 + u) * 128 + lane * 4);
                const float kinv = rsqrtf(wsum32(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w) + 1e-6f);
                const float kx = kv.x * kinv, ky = kv.y * kinv, kz = kv.z * kinv, kw = kv.w * kinv;
                sh.sKQ[idx][lane * 4 + 0] = f2wy(kx);
                sh.sKQ[idx][lane * 4 + 1] = f2wy(ky);
                sh.sKQ[idx][lane * 4 + 2] = f2wy(kz);
                sh.sKQ[idx][lane * 4 + 3] = f2wy(kw);
                const float ge = s_ge[tl];
                ws_Kend[idx * 128 + lane * 4 + 0] = f2wy(kx * ge);
                ws_Kend[idx * 128 + lane * 4 + 1] = f2wy(ky * ge);
                ws_Kend[idx * 128 + lane * 4 + 2] = f2wy(kz * ge);
                ws_Kend[idx * 128 + lane * 4 + 3] = f2wy(kw * ge);
                if (lane == 0) {
                    s_kinv[idx] = kinv;
                    s_beta[idx] = sigmoid_f(bf2f_u(row[B_OFF + h * 3 + u]));
                }
            } else {
                *reinterpret_cast<uint2*>(&sh.sKQ[idx][lane * 4]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&ws_Kend[idx * 128 + lane * 4]) = make_uint2(0u, 0u);
                if (lane == 0) { s_kinv[idx] = 0.f; s_beta[idx] = 0.f; }
            }
        } else {
            const int ql = idx - 48;
            if (ql < tc) {
                const __nv_bfloat16* row = fused + (size_t)(t0 + ql) * FUSED_STRIDE;
                const float4 qv = ld_bf16x4(row + Q_OFF + h * 128 + lane * 4);
                const float qinv = rsqrtf(wsum32(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w) + 1e-6f) * q_scale;
                const Wy16 b0 = f2wy(qv.x * qinv), b1 = f2wy(qv.y * qinv);
                const Wy16 b2 = f2wy(qv.z * qinv), b3 = f2wy(qv.w * qinv);
                sh.sKQ[idx][lane * 4 + 0] = b0; sh.sKQ[idx][lane * 4 + 1] = b1;
                sh.sKQ[idx][lane * 4 + 2] = b2; sh.sKQ[idx][lane * 4 + 3] = b3;
                sQ_save[ql][lane * 4 + 0] = b0; sQ_save[ql][lane * 4 + 1] = b1;
                sQ_save[ql][lane * 4 + 2] = b2; sQ_save[ql][lane * 4 + 3] = b3;
            } else {
                *reinterpret_cast<uint2*>(&sh.sKQ[idx][lane * 4]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&sQ_save[ql][lane * 4]) = make_uint2(0u, 0u);
            }
        }
    }
    __syncthreads();

    // 2. Tensor Core Gram: 18 non-upper-triangular 16x8 tiles of KQ[64,128] @ K^T[128,48]
    static constexpr uint8_t kTiles[18][2] = {
        {0,0}, {0,1},
        {1,0}, {1,1}, {1,2}, {1,3},
        {2,0}, {2,1}, {2,2}, {2,3}, {2,4}, {2,5},
        {3,0}, {3,1}, {3,2}, {3,3}, {3,4}, {3,5}
    };
    for (int ti = wid; ti < 18; ti += 4) {
        const int m0 = (int)kTiles[ti][0] * 16;
        const int n0 = (int)kTiles[ti][1] * 8;
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&sh.sKQ[m0 + r + 0][k0 + 2 * c]);
            a[1] = *reinterpret_cast<const uint32_t*>(&sh.sKQ[m0 + r + 8][k0 + 2 * c]);
            a[2] = *reinterpret_cast<const uint32_t*>(&sh.sKQ[m0 + r + 0][k0 + 2 * c + 8]);
            a[3] = *reinterpret_cast<const uint32_t*>(&sh.sKQ[m0 + r + 8][k0 + 2 * c + 8]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh.sKQ[n0 + r][k0 + 2 * c]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh.sKQ[n0 + r][k0 + 2 * c + 8]);
            mma_m16n8k16_wy(acc, a, b0, b1);
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int row = m0 + r + (p >> 1) * 8;
            const int col = n0 + 2 * c + (p & 1);
            float val = 0.f;
            if (row < 48) {
                if (col < row) val = s_beta[row] * s_gr[row / 3][col / 3] * acc[p];
            } else {
                const int q = row - 48;
                if (col < 3 * (q + 1)) val = s_gr[q][col / 3] * acc[p];
            }
            sG[row][col] = val;
        }
    }
    __syncthreads();

    // 3. Parallel FP32 forward-sub for U_0[48,64] + intra-chunk output O_0[16,64] (64 threads in parallel)
    if (tid < 64) {
        const int dv = tid;
        for (int i = 0; i < mc; ++i) {
            const int tl = i / 3;
            const int u = i - tl * 3;
            float v = s_beta[i] * bf2f_u(fused[(size_t)(t0 + tl) * FUSED_STRIDE + V_OFF + (h * 3 + u) * 64 + dv]);
            for (int j = 0; j < i; ++j) v = fmaf(-sG[i][j], sh.sW[j][dv], v);
            sh.sW[i][dv] = v;
            ws_U0[i * 64 + dv] = f2wy(v);
        }
        for (int i = mc; i < 48; ++i) ws_U0[i * 64 + dv] = f2wy(0.f);
        for (int q = 0; q < tc; ++q) {
            float o = 0.f;
            const int jend = 3 * (q + 1);
            for (int j = 0; j < jend; ++j) o = fmaf(sG[48 + q][j], sh.sW[j][dv], o);
            ws_O0[q * 64 + dv] = f2wy(o);
        }
    }
    __syncthreads();

    // 4. Parallel FP32 forward-sub for W[48,128] + effective query Q_eff[16,128] (ALL 128 threads in parallel)
    {
        const int dk = tid;
        for (int i = 0; i < mc; ++i) {
            const int tl = i / 3;
            const int u = i - tl * 3;
            const float kn = bf2f_u(fused[(size_t)(t0 + tl) * FUSED_STRIDE + K_OFF + (h * 3 + u) * 128 + dk]) * s_kinv[i];
            float w = s_beta[i] * s_gp[tl] * kn;
            for (int j = 0; j < i; ++j) w = fmaf(-sG[i][j], sh.sW[j][dk], w);
            sh.sW[i][dk] = w;
            ws_W[i * 128 + dk] = f2wy(w);
        }
        for (int i = mc; i < 48; ++i) ws_W[i * 128 + dk] = f2wy(0.f);
        for (int q = 0; q < tc; ++q) {
            float qe = s_gp[q] * wy2f(sQ_save[q][dk]);
            const int jend = 3 * (q + 1);
            for (int j = 0; j < jend; ++j) qe = fmaf(-sG[48 + q][j], sh.sW[j][dk], qe);
            ws_Qeff[q * 128 + dk] = f2wy(qe);
        }
        for (int q = tc; q < 16; ++q) ws_Qeff[q * 128 + dk] = f2wy(0.f);
    }
    if (tid == 0) *ws_gtot = s_gp[tc - 1];
#else
    (void)fused; (void)A_log; (void)dt_bias; (void)ws_base; (void)t_base; (void)T; (void)H; (void)decay_lower_bound;
#endif
}

// Stage 2: Ultra-fast Tensor-Core chunkwise state scan (C = 16 tokens/step, grid(H, 8) = 192 blocks x 128 threads).
__global__ void __launch_bounds__(128, 4) k_gdp_wy_scan_c16(
    const uint8_t* __restrict__ ws_base,
    float* __restrict__ ssm_state,
    __nv_bfloat16* __restrict__ out,
    int t_base, int T, int sub_chunks, int H) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    const int h = blockIdx.x;
    const int dv0 = blockIdx.y * 8;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int r = lane >> 2;
    const int c = lane & 3;

    __shared__ __align__(16) Wy16 sMat[64][136];  // W[48,128] + Q_eff[16,128], then K_end[48,128] (17.4 KiB)
    __shared__ __align__(16) Wy16 sS[8][136];     // FP16/BF16 mirror of S[dv0..dv0+7][0..127] (2.1 KiB)
    __shared__ __align__(16) Wy16 sU[8][56];      // U[8,48] padded to 56 (0.9 KiB)

    float* head_state = ssm_state + (size_t)h * 64 * 128;
    float st_acc[2][4];
    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int dk0 = wid * 32 + t * 16 + r;
        const int dk1 = dk0 + 8;
        const int dvc0 = 2 * c, dvc1 = dvc0 + 1;
        st_acc[t][0] = head_state[(size_t)(dv0 + dvc0) * 128 + dk0];
        st_acc[t][1] = head_state[(size_t)(dv0 + dvc1) * 128 + dk0];
        st_acc[t][2] = head_state[(size_t)(dv0 + dvc0) * 128 + dk1];
        st_acc[t][3] = head_state[(size_t)(dv0 + dvc1) * 128 + dk1];
        sS[dvc0][dk0] = f2wy(st_acc[t][0]);
        sS[dvc1][dk0] = f2wy(st_acc[t][1]);
        sS[dvc0][dk1] = f2wy(st_acc[t][2]);
        sS[dvc1][dk1] = f2wy(st_acc[t][3]);
    }
    __syncthreads();

    for (int ch = 0; ch < sub_chunks; ++ch) {
        const int t0 = t_base + ch * 16;
        const int tc = min(16, T - t0);
        const int mc = tc * 3;
        const uint8_t* cws = ws_base + ((size_t)ch * H + h) * WY_CHUNK_BYTES;
        const Wy16* ws_W    = reinterpret_cast<const Wy16*>(cws + WY_W_OFF);
        const Wy16* ws_Kend = reinterpret_cast<const Wy16*>(cws + WY_KEND_OFF);
        const Wy16* ws_Qeff = reinterpret_cast<const Wy16*>(cws + WY_QEFF_OFF);
        const Wy16* ws_U0   = reinterpret_cast<const Wy16*>(cws + WY_U0_OFF);
        const Wy16* ws_O0   = reinterpret_cast<const Wy16*>(cws + WY_O0_OFF);
        const float g_tot   = *reinterpret_cast<const float*>(cws + WY_GTOT_OFF);

        // 1. Coalesced copy of W[48,128] + Q_eff[16,128] -> sMat[0..63]
        for (int row = wid; row < 64; row += 4) {
            const Wy16* src = (row < 48) ? (ws_W + row * 128 + lane * 4) : (ws_Qeff + (row - 48) * 128 + lane * 4);
            *reinterpret_cast<uint2*>(&sMat[row][lane * 4]) = *reinterpret_cast<const uint2*>(src);
        }
        __syncthreads();

        // 2. 4-warp symmetric projection: Warps 0..2 compute W @ S^T, Warp 3 computes Q_eff @ S^T
        const int m0 = wid * 16;
        float d0[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&sMat[m0 + r + 0][k0 + 2 * c]);
            a[1] = *reinterpret_cast<const uint32_t*>(&sMat[m0 + r + 8][k0 + 2 * c]);
            a[2] = *reinterpret_cast<const uint32_t*>(&sMat[m0 + r + 0][k0 + 2 * c + 8]);
            a[3] = *reinterpret_cast<const uint32_t*>(&sMat[m0 + r + 8][k0 + 2 * c + 8]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sS[r][k0 + 2 * c]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sS[r][k0 + 2 * c + 8]);
            mma_m16n8k16_wy(d0, a, b0, b1);
        }

        if (wid == 3) {
            const int dvc0 = 2 * c, dvc1 = dvc0 + 1;
            if (r < tc) {
                const size_t ob = ((size_t)(t0 + r) * H + h) * 64 + dv0;
                out[ob + dvc0] = f2bf_u(wy2f(ws_O0[r * 64 + dv0 + dvc0]) + d0[0]);
                out[ob + dvc1] = f2bf_u(wy2f(ws_O0[r * 64 + dv0 + dvc1]) + d0[1]);
            }
            if (r + 8 < tc) {
                const size_t ob = ((size_t)(t0 + r + 8) * H + h) * 64 + dv0;
                out[ob + dvc0] = f2bf_u(wy2f(ws_O0[(r + 8) * 64 + dv0 + dvc0]) + d0[2]);
                out[ob + dvc1] = f2bf_u(wy2f(ws_O0[(r + 8) * 64 + dv0 + dvc1]) + d0[3]);
            }
        } else {
            const int i0 = m0 + r, i1 = i0 + 8;
            const int dvc0 = 2 * c, dvc1 = dvc0 + 1;
            sU[dvc0][i0] = (i0 < mc) ? f2wy(wy2f(ws_U0[i0 * 64 + dv0 + dvc0]) - d0[0]) : f2wy(0.f);
            sU[dvc1][i0] = (i0 < mc) ? f2wy(wy2f(ws_U0[i0 * 64 + dv0 + dvc1]) - d0[1]) : f2wy(0.f);
            sU[dvc0][i1] = (i1 < mc) ? f2wy(wy2f(ws_U0[i1 * 64 + dv0 + dvc0]) - d0[2]) : f2wy(0.f);
            sU[dvc1][i1] = (i1 < mc) ? f2wy(wy2f(ws_U0[i1 * 64 + dv0 + dvc1]) - d0[3]) : f2wy(0.f);
        }
        __syncthreads();

        // 3. Copy K_end[48,128] -> sMat[0..47]
        for (int row = wid; row < 48; row += 4) {
            *reinterpret_cast<uint2*>(&sMat[row][lane * 4]) = *reinterpret_cast<const uint2*>(ws_Kend + row * 128 + lane * 4);
        }
        __syncthreads();

        // 4. Rank-48 state update: S^T = g_tot * S^T + K_end^T @ U^T
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            st_acc[t][0] *= g_tot; st_acc[t][1] *= g_tot;
            st_acc[t][2] *= g_tot; st_acc[t][3] *= g_tot;
        }
        #pragma unroll
        for (int k0 = 0; k0 < 48; k0 += 16) {
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sU[r][k0 + 2 * c]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sU[r][k0 + 2 * c + 8]);
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int dk0 = wid * 32 + t * 16 + r;
                const int dk1 = dk0 + 8;
                uint32_t a[4];
                a[0] = (uint32_t)wy_bits(sMat[k0 + 2 * c + 0][dk0]) |
                       ((uint32_t)wy_bits(sMat[k0 + 2 * c + 1][dk0]) << 16);
                a[1] = (uint32_t)wy_bits(sMat[k0 + 2 * c + 0][dk1]) |
                       ((uint32_t)wy_bits(sMat[k0 + 2 * c + 1][dk1]) << 16);
                a[2] = (uint32_t)wy_bits(sMat[k0 + 2 * c + 8][dk0]) |
                       ((uint32_t)wy_bits(sMat[k0 + 2 * c + 9][dk0]) << 16);
                a[3] = (uint32_t)wy_bits(sMat[k0 + 2 * c + 8][dk1]) |
                       ((uint32_t)wy_bits(sMat[k0 + 2 * c + 9][dk1]) << 16);
                mma_m16n8k16_wy(st_acc[t], a, b0, b1);
            }
        }
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int dk0 = wid * 32 + t * 16 + r;
            const int dk1 = dk0 + 8;
            const int dvc0 = 2 * c, dvc1 = dvc0 + 1;
            sS[dvc0][dk0] = f2wy(st_acc[t][0]);
            sS[dvc1][dk0] = f2wy(st_acc[t][1]);
            sS[dvc0][dk1] = f2wy(st_acc[t][2]);
            sS[dvc1][dk1] = f2wy(st_acc[t][3]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int dk0 = wid * 32 + t * 16 + r;
        const int dk1 = dk0 + 8;
        const int dvc0 = 2 * c, dvc1 = dvc0 + 1;
        head_state[(size_t)(dv0 + dvc0) * 128 + dk0] = st_acc[t][0];
        head_state[(size_t)(dv0 + dvc1) * 128 + dk0] = st_acc[t][1];
        head_state[(size_t)(dv0 + dvc0) * 128 + dk1] = st_acc[t][2];
        head_state[(size_t)(dv0 + dvc1) * 128 + dk1] = st_acc[t][3];
    }
#else
    (void)ws_base; (void)ssm_state; (void)out; (void)t_base; (void)T; (void)sub_chunks; (void)H;
#endif
}

#if !defined(STRATA_USE_HIP)
// Stage 1 with a right-looking solve. The left-looking loops of k_gdp_wy_prep_c16 wait for a shared-memory load and an FMA per (i, j) step, one after the other, with
// 8 warps per SM. Here every unknown of a column lives in a register and row j is subtracted from all later rows at once: for each row the subtractions still run in
// ascending j with the same operands, so the results are bit-identical, and nothing waits. The forward-substituted rows need no shared memory (4 blocks per SM).
template <int HEADS = 24>
__global__ void __launch_bounds__(128, 4) k_gdp_wy_prep_rl(
    const __nv_bfloat16* __restrict__ fused,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    uint8_t* __restrict__ ws_base,
    int t_base, int T, int H, float decay_lower_bound) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    GDP_USE_LAYOUT(HEADS);
    const int ch = blockIdx.x;
    const int h = blockIdx.y;
    const int t0 = t_base + ch * 16;
    const int tc = min(16, T - t0);
    if (tc <= 0) return;
    const int mc = tc * 3;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int r = lane >> 2;
    const int c = lane & 3;

    uint8_t* cws = ws_base + ((size_t)ch * H + h) * WY_CHUNK_BYTES;
    __nv_bfloat16* ws_W    = reinterpret_cast<__nv_bfloat16*>(cws + WY_W_OFF);
    __nv_bfloat16* ws_Kend = reinterpret_cast<__nv_bfloat16*>(cws + WY_KEND_OFF);
    __nv_bfloat16* ws_Qeff = reinterpret_cast<__nv_bfloat16*>(cws + WY_QEFF_OFF);
    __nv_bfloat16* ws_U0   = reinterpret_cast<__nv_bfloat16*>(cws + WY_U0_OFF);
    __nv_bfloat16* ws_O0   = reinterpret_cast<__nv_bfloat16*>(cws + WY_O0_OFF);
    float* ws_gtot         = reinterpret_cast<float*>(cws + WY_GTOT_OFF);

    __shared__ __align__(16) float sG[48][68];  // [col j][row i]: a column's multipliers are adjacent
    __shared__ __align__(16) __nv_bfloat16 sKQ[64][136];
    __shared__ float s_beta[48];
    __shared__ float s_kinv[48];
    __shared__ float s_gp[16];
    __shared__ float s_ge[16];
    __shared__ float s_gr[16][16];

    const float neg_exp_a = -expf(A_log[h]);
    const float bias_h = dt_bias[h];
    const float q_scale = rsqrtf(128.0f);

    // 1a. Cumulative intra-chunk decays
    if (tid < 16) {
        float g_val = 1.0f;
        if (tid < tc) {
            const float d_in = bf2f_u(fused[(size_t)(t0 + tid) * FUSED_STRIDE + D_OFF + h]) + bias_h;
            g_val = expf(fmaxf(neg_exp_a * softplus_f(d_in), decay_lower_bound));
        }
        s_gp[tid] = g_val;
    }
    __syncthreads();
    if (tid < 16) {
        float f = 1.0f;
        for (int b = tid; b >= 0; --b) {
            s_gr[tid][b] = f;
            f *= s_gp[b];
        }
        s_ge[tid] = f;
    }
    __syncthreads();
    if (tid < 16) {
        const float gp_t = s_ge[tid];
        s_gp[tid] = gp_t;
        s_ge[tid] = (tid < tc) ? s_gr[tc - 1][tid] : 1.0f;
    }
    __syncthreads();

    // 1b. Load & L2-normalize K[0..mc-1] + Q[0..tc-1]; write K_end directly to workspace
    for (int idx = wid; idx < 64; idx += 4) {
        if (idx < 48) {
            if (idx < mc) {
                const int tl = idx / 3;
                const int u = idx - tl * 3;
                const __nv_bfloat16* row = fused + (size_t)(t0 + tl) * FUSED_STRIDE;
                const float4 kv = ld_bf16x4(row + K_OFF + (h * 3 + u) * 128 + lane * 4);
                const float kinv = rsqrtf(wsum32(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w) + 1e-6f);
                const float kx = kv.x * kinv, ky = kv.y * kinv, kz = kv.z * kinv, kw = kv.w * kinv;
                sKQ[idx][lane * 4 + 0] = f2bf_u(kx);
                sKQ[idx][lane * 4 + 1] = f2bf_u(ky);
                sKQ[idx][lane * 4 + 2] = f2bf_u(kz);
                sKQ[idx][lane * 4 + 3] = f2bf_u(kw);
                const float ge = s_ge[tl];
                ws_Kend[idx * 128 + lane * 4 + 0] = f2bf_u(kx * ge);
                ws_Kend[idx * 128 + lane * 4 + 1] = f2bf_u(ky * ge);
                ws_Kend[idx * 128 + lane * 4 + 2] = f2bf_u(kz * ge);
                ws_Kend[idx * 128 + lane * 4 + 3] = f2bf_u(kw * ge);
                if (lane == 0) {
                    s_kinv[idx] = kinv;
                    s_beta[idx] = sigmoid_f(bf2f_u(row[B_OFF + h * 3 + u]));
                }
            } else {
                *reinterpret_cast<uint2*>(&sKQ[idx][lane * 4]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&ws_Kend[idx * 128 + lane * 4]) = make_uint2(0u, 0u);
                if (lane == 0) { s_kinv[idx] = 0.f; s_beta[idx] = 0.f; }
            }
        } else {
            const int ql = idx - 48;
            if (ql < tc) {
                const __nv_bfloat16* row = fused + (size_t)(t0 + ql) * FUSED_STRIDE;
                const float4 qv = ld_bf16x4(row + Q_OFF + h * 128 + lane * 4);
                const float qinv = rsqrtf(wsum32(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w) + 1e-6f) * q_scale;
                const __nv_bfloat16 b0 = f2bf_u(qv.x * qinv), b1 = f2bf_u(qv.y * qinv);
                const __nv_bfloat16 b2 = f2bf_u(qv.z * qinv), b3 = f2bf_u(qv.w * qinv);
                sKQ[idx][lane * 4 + 0] = b0; sKQ[idx][lane * 4 + 1] = b1;
                sKQ[idx][lane * 4 + 2] = b2; sKQ[idx][lane * 4 + 3] = b3;
            } else {
                *reinterpret_cast<uint2*>(&sKQ[idx][lane * 4]) = make_uint2(0u, 0u);
            }
        }
    }
    __syncthreads();

    // 2. BF16 Tensor Core Gram: 18 non-upper-triangular 16x8 tiles of KQ[64,128] @ K^T[128,48]
    static constexpr uint8_t kTiles[18][2] = {
        {0,0}, {0,1},
        {1,0}, {1,1}, {1,2}, {1,3},
        {2,0}, {2,1}, {2,2}, {2,3}, {2,4}, {2,5},
        {3,0}, {3,1}, {3,2}, {3,3}, {3,4}, {3,5}
    };
    for (int ti = wid; ti < 18; ti += 4) {
        const int m0 = (int)kTiles[ti][0] * 16;
        const int n0 = (int)kTiles[ti][1] * 8;
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&sKQ[m0 + r + 0][k0 + 2 * c]);
            a[1] = *reinterpret_cast<const uint32_t*>(&sKQ[m0 + r + 8][k0 + 2 * c]);
            a[2] = *reinterpret_cast<const uint32_t*>(&sKQ[m0 + r + 0][k0 + 2 * c + 8]);
            a[3] = *reinterpret_cast<const uint32_t*>(&sKQ[m0 + r + 8][k0 + 2 * c + 8]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sKQ[n0 + r][k0 + 2 * c]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sKQ[n0 + r][k0 + 2 * c + 8]);
            mma_m16n8k16_bf16(acc, a, b0, b1);
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int row = m0 + r + (p >> 1) * 8;
            const int col = n0 + 2 * c + (p & 1);
            float val = 0.f;
            if (row < 48) {
                if (col < row) val = s_beta[row] * s_gr[row / 3][col / 3] * acc[p];
            } else {
                const int q = row - 48;
                if (col < 3 * (q + 1)) val = s_gr[q][col / 3] * acc[p];
            }
            sG[col][row] = val;
        }
    }
    __syncthreads();

    // 3 + 4. Right-looking solve of [48 unknowns | 16 output rows] for one column per thread: pass 1 = U_0 / O_0 (64 columns), pass 0 = W / Q_eff (128 columns)
    auto solve = [&](auto pass_c) {
        constexpr int pass = decltype(pass_c)::value;
        float v[64];
        #pragma unroll
        for (int i = 0; i < 48; ++i) {
            const int tl = i / 3, u = i - tl * 3;
            v[i] = 0.f;
            if (i < mc) {
                const __nv_bfloat16* row = fused + (size_t)(t0 + tl) * FUSED_STRIDE;
                if (pass == 0) v[i] = s_beta[i] * s_gp[tl] * (bf2f_u(row[K_OFF + (h * 3 + u) * 128 + tid]) * s_kinv[i]);
                else v[i] = s_beta[i] * bf2f_u(row[V_OFF + (h * 3 + u) * 64 + tid]);
            }
        }
        #pragma unroll
        for (int q = 0; q < 16; ++q) v[48 + q] = pass == 0 ? s_gp[q] * bf2f_u(sKQ[48 + q][tid]) : 0.f;
        constexpr float sg = pass == 0 ? -1.f : 1.f;  // Q_eff subtracts, O_0 adds
        #pragma unroll
        for (int j = 0; j < 48; ++j) {
            asm volatile("" ::: "memory");  // keeps the multiplier loads at their step (hoisted out of the pass loop they would all be spilled)
            const float wj = v[j], wq = sg * wj;
            #pragma unroll
            for (int i = j + 1; i < 64; ++i) {
                if (i < 48) v[i] = fmaf(-sG[j][i], wj, v[i]);
                else if (j < 3 * (i - 48 + 1)) v[i] = fmaf(sG[j][i], wq, v[i]);
            }
        }
        __nv_bfloat16* o1 = pass == 0 ? ws_W + tid : ws_U0 + tid;
        __nv_bfloat16* o2 = pass == 0 ? ws_Qeff + tid : ws_O0 + tid;
        const int st = pass == 0 ? 128 : 64;
        #pragma unroll
        for (int i = 0; i < 48; ++i) o1[i * st] = f2bf_u(v[i]);
        #pragma unroll
        for (int q = 0; q < 16; ++q) o2[q * st] = f2bf_u(v[48 + q]);
    };
    if (tid < 64) solve(std::integral_constant<int, 1>{});
    __syncthreads();
    solve(std::integral_constant<int, 0>{});
    if (tid == 0) *ws_gtot = s_gp[tc - 1];
#else
    (void)fused; (void)A_log; (void)dt_bias; (void)ws_base; (void)t_base; (void)T; (void)H; (void)decay_lower_bound;
#endif
}

// Stage 2 for ND x 8 value columns per block (grid(H, 8 / ND)). Every block of a head reads the whole workspace of a chunk (28 KiB), so with 8 columns per block the
// scan was bound by L2 bandwidth, not by the MMAs; wider blocks read it 8 / ND times. Same MMAs per element in the same order as k_gdp_wy_scan_c16: bit-identical.
template <int ND>
__global__ void __launch_bounds__(128) k_gdp_wy_scan_nd(
    const uint8_t* __restrict__ ws_base, float* __restrict__ ssm_state, __nv_bfloat16* __restrict__ out, int t_base, int T, int sub_chunks, int H) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int h = blockIdx.x, dv0 = blockIdx.y * 8 * ND;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, r = lane >> 2, c = lane & 3;
    __shared__ __align__(16) __nv_bfloat16 sMat[64][136];     // W[48,128] + Q_eff[16,128]
    __shared__ __align__(16) __nv_bfloat16 sK[48][136];       // K_end[48,128]
    __shared__ __align__(16) __nv_bfloat16 sS[8 * ND][136];   // BF16 mirror of S[dv0..][0..127]
    __shared__ __align__(16) __nv_bfloat16 sU[8 * ND][56];    // U[.., 48]
    float* head_state = ssm_state + (size_t)h * 64 * 128 + (size_t)dv0 * 128;
    const int dvc = 2 * c;
    float acc[ND][2][4];
    auto mirror = [&]() {
        #pragma unroll
        for (int n = 0; n < ND; ++n)
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int dk0 = wid * 32 + t * 16 + r, dk1 = dk0 + 8;
                sS[n * 8 + dvc][dk0] = f2bf_u(acc[n][t][0]);
                sS[n * 8 + dvc + 1][dk0] = f2bf_u(acc[n][t][1]);
                sS[n * 8 + dvc][dk1] = f2bf_u(acc[n][t][2]);
                sS[n * 8 + dvc + 1][dk1] = f2bf_u(acc[n][t][3]);
            }
    };
    #pragma unroll
    for (int n = 0; n < ND; ++n)
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int dk0 = wid * 32 + t * 16 + r, dk1 = dk0 + 8;
            const float *p0 = head_state + (size_t)(n * 8 + dvc) * 128, *p1 = p0 + 128;
            acc[n][t][0] = p0[dk0]; acc[n][t][1] = p1[dk0]; acc[n][t][2] = p0[dk1]; acc[n][t][3] = p1[dk1];
        }
    mirror();

    #pragma unroll 1
    for (int ch = 0; ch < sub_chunks; ++ch) {
        const int t0 = t_base + ch * 16, tc = min(16, T - t0), mc = tc * 3;
        const uint8_t* cws = ws_base + ((size_t)ch * H + h) * WY_CHUNK_BYTES;
        const __nv_bfloat16* ws_W    = reinterpret_cast<const __nv_bfloat16*>(cws + WY_W_OFF);
        const __nv_bfloat16* ws_Kend = reinterpret_cast<const __nv_bfloat16*>(cws + WY_KEND_OFF);
        const __nv_bfloat16* ws_Qeff = reinterpret_cast<const __nv_bfloat16*>(cws + WY_QEFF_OFF);
        const __nv_bfloat16* ws_U0   = reinterpret_cast<const __nv_bfloat16*>(cws + WY_U0_OFF);
        const __nv_bfloat16* ws_O0   = reinterpret_cast<const __nv_bfloat16*>(cws + WY_O0_OFF);
        const float g_tot            = *reinterpret_cast<const float*>(cws + WY_GTOT_OFF);
        #pragma unroll
        for (int q = 0; q < 16; ++q)
            *reinterpret_cast<uint2*>(&sMat[wid + q * 4][lane * 4]) = *reinterpret_cast<const uint2*>((q < 12 ? ws_W + (wid + q * 4) * 128 : ws_Qeff + (wid + (q - 12) * 4) * 128) + lane * 4);
        #pragma unroll
        for (int q = 0; q < 12; ++q) *reinterpret_cast<uint2*>(&sK[wid + q * 4][lane * 4]) = *reinterpret_cast<const uint2*>(ws_Kend + (wid + q * 4) * 128 + lane * 4);
        const __nv_bfloat16* p0 = (wid == 3 ? ws_O0 : ws_U0 + wid * 16 * 64) + dv0 + dvc;
        uint32_t u0[ND][2];
        #pragma unroll
        for (int n = 0; n < ND; ++n) {
            u0[n][0] = *reinterpret_cast<const uint32_t*>(p0 + r * 64 + n * 8);
            u0[n][1] = *reinterpret_cast<const uint32_t*>(p0 + (r + 8) * 64 + n * 8);
        }
        __syncthreads();

        // projection: warps 0..2 W @ S^T, warp 3 Q_eff @ S^T
        const int m0 = wid * 16;
        float d[ND][4];
        #pragma unroll
        for (int n = 0; n < ND; ++n) { d[n][0] = 0.f; d[n][1] = 0.f; d[n][2] = 0.f; d[n][3] = 0.f; }
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&sMat[m0 + r + 0][k0 + dvc]);
            a[1] = *reinterpret_cast<const uint32_t*>(&sMat[m0 + r + 8][k0 + dvc]);
            a[2] = *reinterpret_cast<const uint32_t*>(&sMat[m0 + r + 0][k0 + dvc + 8]);
            a[3] = *reinterpret_cast<const uint32_t*>(&sMat[m0 + r + 8][k0 + dvc + 8]);
            #pragma unroll
            for (int n = 0; n < ND; ++n) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sS[n * 8 + r][k0 + dvc]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sS[n * 8 + r][k0 + dvc + 8]);
                mma_m16n8k16_bf16(d[n], a, b0, b1);
            }
        }
        #pragma unroll
        for (int n = 0; n < ND; ++n) {
            const float g00 = __uint_as_float(u0[n][0] << 16), g01 = __uint_as_float(u0[n][0] & 0xFFFF0000u);
            const float g10 = __uint_as_float(u0[n][1] << 16), g11 = __uint_as_float(u0[n][1] & 0xFFFF0000u);
            if (wid == 3) {
                __nv_bfloat16* o = out + ((size_t)(t0 + r) * H + h) * 64 + dv0 + n * 8 + dvc;
                if (r < tc) { o[0] = f2bf_u(g00 + d[n][0]); o[1] = f2bf_u(g01 + d[n][1]); }
                o += (size_t)8 * H * 64;
                if (r + 8 < tc) { o[0] = f2bf_u(g10 + d[n][2]); o[1] = f2bf_u(g11 + d[n][3]); }
            } else {
                const int i0 = m0 + r, i1 = i0 + 8;
                sU[n * 8 + dvc][i0]     = f2bf_u(i0 < mc ? g00 - d[n][0] : 0.f);
                sU[n * 8 + dvc + 1][i0] = f2bf_u(i0 < mc ? g01 - d[n][1] : 0.f);
                sU[n * 8 + dvc][i1]     = f2bf_u(i1 < mc ? g10 - d[n][2] : 0.f);
                sU[n * 8 + dvc + 1][i1] = f2bf_u(i1 < mc ? g11 - d[n][3] : 0.f);
            }
        }
        __syncthreads();

        // state update S^T = g_tot * S^T + K_end^T @ U^T
        #pragma unroll
        for (int n = 0; n < ND; ++n)
            #pragma unroll
            for (int t = 0; t < 2; ++t) { acc[n][t][0] *= g_tot; acc[n][t][1] *= g_tot; acc[n][t][2] *= g_tot; acc[n][t][3] *= g_tot; }
        #pragma unroll
        for (int k0 = 0; k0 < 48; k0 += 16) {
            uint32_t a[2][4];
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int dk0 = wid * 32 + t * 16 + r, dk1 = dk0 + 8;
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int kr = k0 + dvc + 8 * p;
                    a[t][2 * p]     = (uint32_t)__bfloat16_as_ushort(sK[kr][dk0]) | ((uint32_t)__bfloat16_as_ushort(sK[kr + 1][dk0]) << 16);
                    a[t][2 * p + 1] = (uint32_t)__bfloat16_as_ushort(sK[kr][dk1]) | ((uint32_t)__bfloat16_as_ushort(sK[kr + 1][dk1]) << 16);
                }
            }
            #pragma unroll
            for (int n = 0; n < ND; ++n) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sU[n * 8 + r][k0 + dvc]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sU[n * 8 + r][k0 + dvc + 8]);
                #pragma unroll
                for (int t = 0; t < 2; ++t) mma_m16n8k16_bf16(acc[n][t], a[t], b0, b1);
            }
        }
        mirror();
        __syncthreads();
    }
    #pragma unroll
    for (int n = 0; n < ND; ++n)
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int dk0 = wid * 32 + t * 16 + r, dk1 = dk0 + 8;
            float *p0 = head_state + (size_t)(n * 8 + dvc) * 128, *p1 = p0 + 128;
            p0[dk0] = acc[n][t][0]; p1[dk0] = acc[n][t][1]; p0[dk1] = acc[n][t][2]; p1[dk1] = acc[n][t][3];
        }
#endif
}
#endif  // !STRATA_USE_HIP

// TF32 Tensor-Core Gram-coupled warp-specialized GDP prompt scan (sm_80+).
// Packs K[24,128] + Q[8,128] into sKQ[32,132]; computes SK, SQ, G, AQ in ONE fused 32-MMA/warp loop,
// solves 24-step scalar triangular system, and updates S^T[128,8] in MMA accumulator registers (6 MMAs/warp).
// Grid: dim3(H, 8) = 192 blocks x 128 threads, ~28 KiB SMEM -> 3 CTAs/SM.
template <int HEADS = 24>
__global__ void __launch_bounds__(128, 3) k_gdp_scan_tc(
    const __nv_bfloat16* __restrict__ fused,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state, __nv_bfloat16* __restrict__ out,
    int T, int H, float decay_lower_bound) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    GDP_USE_LAYOUT(HEADS);
    const int h = blockIdx.x;
    const int dv0 = blockIdx.y * 8;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int r = lane >> 2;
    const int c = lane & 3;

    __shared__ __align__(16) uint32_t sKQ[32][132];
    __shared__ __align__(16) uint32_t sS[8][132];
    __shared__ float sG[32][25];
    __shared__ float sSKQ[32][9];
    __shared__ float sU[8][25];
    __shared__ uint32_t sU_tf[8][25];
    __shared__ float sV[24][8];
    __shared__ float s_beta[24];
    __shared__ float s_gp[8];
    __shared__ float s_ge[8];
    __shared__ float s_gr[8][8];

    float* head_state = ssm_state + (size_t)h * 64 * 128;
    float st_acc[2][4];
    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int dk0 = wid * 32 + t * 16 + r;
        const int dk1 = dk0 + 8;
        const int dvc0 = 2 * c;
        const int dvc1 = dvc0 + 1;
        st_acc[t][0] = head_state[(size_t)(dv0 + dvc0) * 128 + dk0];
        st_acc[t][1] = head_state[(size_t)(dv0 + dvc1) * 128 + dk0];
        st_acc[t][2] = head_state[(size_t)(dv0 + dvc0) * 128 + dk1];
        st_acc[t][3] = head_state[(size_t)(dv0 + dvc1) * 128 + dk1];
        sS[dvc0][dk0] = f32_to_tf32(st_acc[t][0]);
        sS[dvc1][dk0] = f32_to_tf32(st_acc[t][1]);
        sS[dvc0][dk1] = f32_to_tf32(st_acc[t][2]);
        sS[dvc1][dk1] = f32_to_tf32(st_acc[t][3]);
    }

    const float neg_exp_a = -expf(A_log[h]);
    const float bias_h = dt_bias[h];
    const float q_scale = rsqrtf(128.0f);

    for (int t0 = 0; t0 < T; t0 += 8) {
        const int tc = min(8, T - t0);
        const int mc = tc * 3;

        // 1. Load & L2-normalize K[0..mc-1] -> sKQ[0..23], Q[0..tc-1] -> sKQ[24..31] (pre-rounded to TF32!)
        for (int idx = wid; idx < 32; idx += 4) {
            if (idx < 24) {
                if (idx < mc) {
                    const int tl = idx / 3;
                    const int u = idx - tl * 3;
                    const __nv_bfloat16* row = fused + (size_t)(t0 + tl) * FUSED_STRIDE;
                    const float4 kv = ld_bf16x4(row + K_OFF + (h * 3 + u) * 128 + lane * 4);
                    const float kinv = rsqrtf(wsum32(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w) + 1e-6f);
                    *reinterpret_cast<uint4*>(&sKQ[idx][lane * 4]) = make_uint4(
                        f32_to_tf32(kv.x * kinv), f32_to_tf32(kv.y * kinv),
                        f32_to_tf32(kv.z * kinv), f32_to_tf32(kv.w * kinv));
                    if (lane < 8) sV[idx][lane] = bf2f_u(row[V_OFF + (h * 3 + u) * 64 + dv0 + lane]);
                    if (lane == 0) s_beta[idx] = sigmoid_f(bf2f_u(row[B_OFF + h * 3 + u]));
                } else {
                    *reinterpret_cast<uint4*>(&sKQ[idx][lane * 4]) = make_uint4(0u, 0u, 0u, 0u);
                }
            } else {
                const int ql = idx - 24;
                if (ql < tc) {
                    const __nv_bfloat16* row = fused + (size_t)(t0 + ql) * FUSED_STRIDE;
                    const float4 qv = ld_bf16x4(row + Q_OFF + h * 128 + lane * 4);
                    const float qinv = rsqrtf(wsum32(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w) + 1e-6f) * q_scale;
                    *reinterpret_cast<uint4*>(&sKQ[idx][lane * 4]) = make_uint4(
                        f32_to_tf32(qv.x * qinv), f32_to_tf32(qv.y * qinv),
                        f32_to_tf32(qv.z * qinv), f32_to_tf32(qv.w * qinv));
                } else {
                    *reinterpret_cast<uint4*>(&sKQ[idx][lane * 4]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        if (tid < 8) {
            float g_val = 1.0f;
            if (tid < tc) {
                const float d_in = bf2f_u(fused[(size_t)(t0 + tid) * FUSED_STRIDE + D_OFF + h]) + bias_h;
                g_val = expf(fmaxf(neg_exp_a * softplus_f(d_in), decay_lower_bound));
            }
            s_gp[tid] = g_val;
        }
        __syncthreads();

        if (tid < 8) {
            float f = 1.0f;
            for (int b = tid; b >= 0; --b) {
                s_gr[tid][b] = f;
                f *= s_gp[b];
            }
            s_ge[tid] = f;
        }
        __syncthreads();
        if (tid < 8) {
            const float gp_t = s_ge[tid];
            s_gp[tid] = gp_t;
            s_ge[tid] = (tid < tc) ? s_gr[tc - 1][tid] : 1.0f;
        }
        __syncthreads();

        // 2. Fused TF32 Tensor Core projection + Gram:
        //    Warp 0: SKQ[0..15] & G[0..15, 0..7]
        //    Warp 1: SKQ[16..31] & G[16..31, 16..23]
        //    Warp 2: G[16..31, 0..7] & G[16..31, 8..15]
        //    Warp 3: G[0..15, 8..15]
        const int m_tile = (wid == 0 || wid == 3) ? 0 : 1;
        const int m0 = m_tile * 16;
        float d0[4] = {0.f, 0.f, 0.f, 0.f};
        float d1[4] = {0.f, 0.f, 0.f, 0.f};
        const int n0_base = (wid == 0 || wid == 1) ? -1 : ((wid == 2) ? 0 : 8);
        const int n1_base = (wid == 0) ? 0 : ((wid == 1) ? 16 : ((wid == 2) ? 8 : -2));

        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 8) {
            uint32_t a[4];
            a[0] = sKQ[m0 + r + 0][k0 + c + 0];
            a[1] = sKQ[m0 + r + 8][k0 + c + 0];
            a[2] = sKQ[m0 + r + 0][k0 + c + 4];
            a[3] = sKQ[m0 + r + 8][k0 + c + 4];

            if (n0_base < 0) {
                const uint32_t b0 = sS[r][k0 + c + 0];
                const uint32_t b1 = sS[r][k0 + c + 4];
                mma_m16n8k8_tf32(d0, a, b0, b1);
            } else {
                const uint32_t b0 = sKQ[n0_base + r][k0 + c + 0];
                const uint32_t b1 = sKQ[n0_base + r][k0 + c + 4];
                mma_m16n8k8_tf32(d0, a, b0, b1);
            }

            if (n1_base >= 0) {
                const uint32_t b0 = sKQ[n1_base + r][k0 + c + 0];
                const uint32_t b1 = sKQ[n1_base + r][k0 + c + 4];
                mma_m16n8k8_tf32(d1, a, b0, b1);
            }
        }

        auto store_gram_tile = [&](int row_base, int col_base, const float (&v)[4]) {
            const int r0 = row_base + r, r1 = r0 + 8;
            const int c0 = col_base + 2 * c, c1 = c0 + 1;
            const int t_r0 = (r0 < 24) ? (r0 / 3) : (r0 - 24);
            const int t_r1 = (r1 < 24) ? (r1 / 3) : (r1 - 24);
            const int t_c0 = c0 / 3, t_c1 = c1 / 3;
            sG[r0][c0] = (t_c0 <= t_r0) ? (v[0] * s_gr[t_r0][t_c0]) : 0.f;
            sG[r0][c1] = (t_c1 <= t_r0) ? (v[1] * s_gr[t_r0][t_c1]) : 0.f;
            sG[r1][c0] = (t_c0 <= t_r1) ? (v[2] * s_gr[t_r1][t_c0]) : 0.f;
            sG[r1][c1] = (t_c1 <= t_r1) ? (v[3] * s_gr[t_r1][t_c1]) : 0.f;
        };

        if (n0_base < 0) {
            sSKQ[m0 + r + 0][2 * c + 0] = d0[0];
            sSKQ[m0 + r + 0][2 * c + 1] = d0[1];
            sSKQ[m0 + r + 8][2 * c + 0] = d0[2];
            sSKQ[m0 + r + 8][2 * c + 1] = d0[3];
        } else {
            store_gram_tile(m0, n0_base, d0);
        }
        if (n1_base >= 0) {
            store_gram_tile(m0, n1_base, d1);
        }
        __syncthreads();

        // 3. Scalar triangular solve (8 dv rows in parallel)
        if (tid < 8) {
            const int rr = tid;
            for (int i = 0; i < mc; ++i) {
                float acc = s_gp[i / 3] * sSKQ[i][rr];
                for (int j = 0; j < i; ++j) acc = fmaf(sG[i][j], sU[rr][j], acc);
                sU[rr][i] = s_beta[i] * (sV[i][rr] - acc);
            }
            for (int q = 0; q < tc; ++q) {
                float o = s_gp[q] * sSKQ[24 + q][rr];
                const int jend = 3 * (q + 1);
                for (int j = 0; j < jend; ++j) o = fmaf(sG[24 + q][j], sU[rr][j], o);
                out[((size_t)(t0 + q) * H + h) * 64 + dv0 + rr] = f2bf_u(o);
            }
            for (int i = 0; i < mc; ++i) sU_tf[rr][i] = f32_to_tf32(sU[rr][i] * s_ge[i / 3]);
            for (int i = mc; i < 24; ++i) sU_tf[rr][i] = 0u;
        }
        __syncthreads();

        // 4. Batched rank-24 TF32 Tensor Core state update directly in MMA registers (6 MMAs/warp)
        const float g_tot = s_gp[tc - 1];
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            st_acc[t][0] *= g_tot; st_acc[t][1] *= g_tot;
            st_acc[t][2] *= g_tot; st_acc[t][3] *= g_tot;
        }
        #pragma unroll
        for (int k0 = 0; k0 < 24; k0 += 8) {
            const uint32_t b0 = sU_tf[r][k0 + c + 0];
            const uint32_t b1 = sU_tf[r][k0 + c + 4];
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int dk0 = wid * 32 + t * 16 + r;
                const int dk1 = dk0 + 8;
                uint32_t a[4];
                a[0] = sKQ[k0 + c + 0][dk0];
                a[1] = sKQ[k0 + c + 0][dk1];
                a[2] = sKQ[k0 + c + 4][dk0];
                a[3] = sKQ[k0 + c + 4][dk1];
                mma_m16n8k8_tf32(st_acc[t], a, b0, b1);
            }
        }
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int dk0 = wid * 32 + t * 16 + r;
            const int dk1 = dk0 + 8;
            const int dvc0 = 2 * c;
            const int dvc1 = dvc0 + 1;
            sS[dvc0][dk0] = f32_to_tf32(st_acc[t][0]);
            sS[dvc1][dk0] = f32_to_tf32(st_acc[t][1]);
            sS[dvc0][dk1] = f32_to_tf32(st_acc[t][2]);
            sS[dvc1][dk1] = f32_to_tf32(st_acc[t][3]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int dk0 = wid * 32 + t * 16 + r;
        const int dk1 = dk0 + 8;
        const int dvc0 = 2 * c;
        const int dvc1 = dvc0 + 1;
        head_state[(size_t)(dv0 + dvc0) * 128 + dk0] = st_acc[t][0];
        head_state[(size_t)(dv0 + dvc1) * 128 + dk0] = st_acc[t][1];
        head_state[(size_t)(dv0 + dvc0) * 128 + dk1] = st_acc[t][2];
        head_state[(size_t)(dv0 + dvc1) * 128 + dk1] = st_acc[t][3];
    }
#else
    (void)fused; (void)A_log; (void)dt_bias; (void)ssm_state; (void)out; (void)T; (void)H; (void)decay_lower_bound;
#endif
}
#endif  // !STRATA_USE_HIP

// Direct zero-sync strided GDP scan: grid(H, 32) = 768 blocks x 32 threads (1 warp = 2 dv rows, 0 SMEM, 0 __syncthreads()).
// Reads Q, K, V, Decay, Beta directly from strided d_gdp_fused[T, 18528].
template <int HEADS = 24>
__global__ void __launch_bounds__(32, 16) k_gdp_scan_strided(
    const __nv_bfloat16* __restrict__ fused,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state, __nv_bfloat16* __restrict__ out,
    int T, int H, float decay_lower_bound) {
    GDP_USE_LAYOUT(HEADS);
    const int h = blockIdx.x;
    const int dv0 = blockIdx.y * 2;
    const int lane = threadIdx.x;

    float4* head_state4 = reinterpret_cast<float4*>(ssm_state + (size_t)h * 64 * 128);
    float4 s0 = head_state4[(size_t)dv0 * 32 + lane];
    float4 s1 = head_state4[(size_t)(dv0 + 1) * 32 + lane];

    const float neg_exp_a = -expf(A_log[h]);
    const float bias_h = dt_bias[h];
    const float q_scale = rsqrtf(128.0f);

    for (int t = 0; t < T; ++t) {
        const __nv_bfloat16* row = fused + (size_t)t * FUSED_STRIDE;
        const float d_in = bf2f_u(row[D_OFF + h]) + bias_h;
        const float decay_f = expf(fmaxf(neg_exp_a * softplus_f(d_in), decay_lower_bound));
        s0.x *= decay_f; s0.y *= decay_f; s0.z *= decay_f; s0.w *= decay_f;
        s1.x *= decay_f; s1.y *= decay_f; s1.z *= decay_f; s1.w *= decay_f;

        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const float4 kv = ld_bf16x4(row + K_OFF + (h * 3 + u) * 128 + lane * 4);
            const float kinv = rsqrtf(wsum32(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w) + 1e-6f);
            const float kx = kv.x * kinv, ky = kv.y * kinv, kz = kv.z * kinv, kw = kv.w * kinv;

            const float kv0 = wsum32(s0.x * kx + s0.y * ky + s0.z * kz + s0.w * kw);
            const float kv1 = wsum32(s1.x * kx + s1.y * ky + s1.z * kz + s1.w * kw);
            const float beta_f = sigmoid_f(bf2f_u(row[B_OFF + h * 3 + u]));
            const float v0 = bf2f_u(row[V_OFF + (h * 3 + u) * 64 + dv0]);
            const float v1 = bf2f_u(row[V_OFF + (h * 3 + u) * 64 + dv0 + 1]);
            const float d0 = (v0 - kv0) * beta_f;
            const float d1 = (v1 - kv1) * beta_f;

            s0.x = fmaf(d0, kx, s0.x); s0.y = fmaf(d0, ky, s0.y); s0.z = fmaf(d0, kz, s0.z); s0.w = fmaf(d0, kw, s0.w);
            s1.x = fmaf(d1, kx, s1.x); s1.y = fmaf(d1, ky, s1.y); s1.z = fmaf(d1, kz, s1.z); s1.w = fmaf(d1, kw, s1.w);
        }

        const float4 qv = ld_bf16x4(row + Q_OFF + h * 128 + lane * 4);
        const float qinv = rsqrtf(wsum32(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w) + 1e-6f) * q_scale;
        const float qx = qv.x * qinv, qy = qv.y * qinv, qz = qv.z * qinv, qw = qv.w * qinv;

        const float o0 = wsum32(s0.x * qx + s0.y * qy + s0.z * qz + s0.w * qw);
        const float o1 = wsum32(s1.x * qx + s1.y * qy + s1.z * qz + s1.w * qw);
        if (lane == 0) {
            __nv_bfloat16* op = out + ((size_t)t * H + h) * 64 + dv0;
            op[0] = f2bf_u(o0);
            op[1] = f2bf_u(o1);
        }
    }

    head_state4[(size_t)dv0 * 32 + lane] = s0;
    head_state4[(size_t)(dv0 + 1) * 32 + lane] = s1;
}

// Zero-barrier, zero-SMEM 4-warp/block gated RMSNorm reading gate directly from d_gdp_fused[t, G_OFF + h*64 + d].
// Matches nc_gdp_o_norm_gated bit-for-bit: g = x * silu(gate), out = g * rsqrt(mean(g^2) + eps) * w.
template <int HEADS = 24>
__global__ void __launch_bounds__(128) k_gdp_onorm_gated_strided(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ fused,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int total_heads, int H, float eps) {
    GDP_USE_LAYOUT(HEADS);
    const int th = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (th >= total_heads) return;
    const int t = th / H;
    const int h = th - t * H;
    const int lane = threadIdx.x & 31;
    const int d0 = lane * 2;
    const size_t x_off = (size_t)th * 64 + d0;
    const size_t g_off = (size_t)t * FUSED_STRIDE + G_OFF + h * 64 + d0;
    const size_t w_off = (size_t)h * 64 + d0;

    const float x0 = bf2f_u(x[x_off]), x1 = bf2f_u(x[x_off + 1]);
    const float z0 = bf2f_u(fused[g_off]), z1 = bf2f_u(fused[g_off + 1]);
    const float w0 = bf2f_u(w[w_off]), w1 = bf2f_u(w[w_off + 1]);
    const float g0 = x0 * silu_f(z0);
    const float g1 = x1 * silu_f(z1);
    const float inv_rms = rsqrtf(wsum32(g0 * g0 + g1 * g1) * (1.0f / 64.0f) + eps);
    out[x_off] = f2bf_u(g0 * inv_rms * w0);
    out[x_off + 1] = f2bf_u(g1 * inv_rms * w1);
}

#if defined(STRATA_USE_HIP)
#include "ncx_hip_gdp_scan.cuh"
#include "ncx_hip_gdp_wmma.cuh"
#endif

static thread_local __nv_bfloat16* g_gdp_halo[16] = {};
static thread_local size_t g_gdp_halo_cap[16] = {};
// Dedicated fixed 1-tile halo buffer for T <= CONV_BT (includes all graph-captured T <= graph_max_t).
// Pre-allocated eagerly outside graph capture and never freed/reallocated so captured seg_graphs cannot
// fail with cudaErrorStreamCaptureUnsupported (#11047) or hit a stale pointer when a later T > 4096 grows g_gdp_halo.
static thread_local __nv_bfloat16* g_gdp_halo_small[16] = {};

static bool reserve_gdp_halo(int T) {
    int dev = 0;
    cudaGetDevice(&dev);
    dev &= 15;
    if (!g_gdp_halo_small[dev]) {
        if (cudaMalloc(&g_gdp_halo_small[dev], gdp_halo_small_elems() * sizeof(__nv_bfloat16)) != cudaSuccess) {
            g_gdp_halo_small[dev] = nullptr;
            return false;
        }
    }
    const size_t need_elems = gdp_halo_need_elems(T);
    if (need_elems <= g_gdp_halo_cap[dev]) return true;
    if (g_gdp_halo[dev]) {
        cudaFree(g_gdp_halo[dev]);
        g_gdp_halo[dev] = nullptr;
        g_gdp_halo_cap[dev] = 0;
    }
    const size_t cap = gdp_halo_target_cap(T);
    if (cudaMalloc(&g_gdp_halo[dev], cap * sizeof(__nv_bfloat16)) != cudaSuccess) {
        g_gdp_halo[dev] = nullptr;
        return false;
    }
    g_gdp_halo_cap[dev] = cap;
    return true;
}

template <int HEADS>
static void launch_gdp_prefill_fused_t(__nv_bfloat16* d_fused, __nv_bfloat16* q_conv, __nv_bfloat16* k_conv, __nv_bfloat16* v_conv,
                                       const __nv_bfloat16* conv_w, const float* A_log, const float* dt_bias,
                                       float* ssm, const __nv_bfloat16* o_norm_w, __nv_bfloat16* d_o, __nv_bfloat16* d_onorm,
                                       void* wy_ws, size_t wy_ws_bytes,
                                       int T, int H, float decay_lower_bound, float eps, cudaStream_t st) {
    constexpr int QKV_C_L = GdpLayout<HEADS>::QKV_C;
    int dev = 0;
    cudaGetDevice(&dev);
    dev &= 15;
    const int n_tiles = gdp_halo_tiles(T);
    __nv_bfloat16* halo = nullptr;
    if (gdp_halo_use_small(T)) {
        if (!g_gdp_halo_small[dev] && !reserve_gdp_halo(T)) {
            std::fprintf(stderr, "ncx: gdp halo alloc failed\n");
            std::abort();
        }
        halo = g_gdp_halo_small[dev];
    } else {
        if (!reserve_gdp_halo(T)) {
            std::fprintf(stderr, "ncx: gdp halo alloc failed\n");
            std::abort();
        }
        halo = g_gdp_halo[dev];
    }
    k_gdp_save_halos<HEADS><<<(QKV_C_L + 255) / 256, 256, 0, st>>>(d_fused, T, n_tiles, q_conv, k_conv, v_conv, halo);
    k_gdp_conv1d_silu_tiled_inplace<HEADS><<<dim3((QKV_C_L + 127) / 128, n_tiles), 128, 0, st>>>(d_fused, conv_w, halo, T);
    if (g_probe) g_probe("g_conv");
    static const char* scan_env = std::getenv("NCX_GDP_SCAN");
    static const int scan_mode = scan_env ? std::atoi(scan_env) : 0;
#if !defined(STRATA_USE_HIP)
    static int s_sm_major[16] = {}, s_sm_minor[16] = {};
    static bool s_wy_carve[16] = {};
    if (s_sm_major[dev] == 0) {
        int maj = 0;
        cudaDeviceGetAttribute(&s_sm_minor[dev], cudaDevAttrComputeCapabilityMinor, dev);
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
        s_sm_major[dev] = maj;
    }
    const int sm_ver = s_sm_major[dev] * 10 + s_sm_minor[dev];
    // the right-looking pair is the default where it was measured (sm_86); NCX_GDP_SCAN=4 selects it on any sm_80+ card, 5 the older pair
    const bool wy_rl = (sm_ver >= 80) && (scan_mode == 4 || (scan_mode == 0 && s_sm_major[dev] == 8 && s_sm_minor[dev] == 6));
    const size_t per_ch_all_h = (size_t)H * WY_CHUNK_BYTES;
    const int max_sub_ch = (wy_ws && per_ch_all_h > 0) ? (int)(wy_ws_bytes / per_ch_all_h) : 0;
    if ((scan_mode == 0 || scan_mode >= 4) && sm_ver >= 75 && T >= 32 && max_sub_ch >= 4) {
        if (!s_wy_carve[dev] && sm_ver == 75) {
            s_wy_carve[dev] = true;
            cudaFuncSetAttribute(k_gdp_wy_prep_c16<HEADS>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(k_gdp_wy_scan_c16, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        }
        const int n_chunks = (T + 15) / 16;
        for (int ch0 = 0; ch0 < n_chunks; ch0 += max_sub_ch) {
            const int sc = std::min(max_sub_ch, n_chunks - ch0);
            const int t_base = ch0 * 16;
            if (wy_rl) {
                k_gdp_wy_prep_rl<HEADS><<<dim3(sc, H), 128, 0, st>>>(d_fused, A_log, dt_bias, reinterpret_cast<uint8_t*>(wy_ws), t_base, T, H, decay_lower_bound);
                k_gdp_wy_scan_nd<4><<<dim3(H, 2), 128, 0, st>>>(reinterpret_cast<const uint8_t*>(wy_ws), ssm, d_o, t_base, T, sc, H);
                continue;
            }
            k_gdp_wy_prep_c16<HEADS><<<dim3(sc, H), 128, 0, st>>>(d_fused, A_log, dt_bias, reinterpret_cast<uint8_t*>(wy_ws), t_base, T, H, decay_lower_bound);
            k_gdp_wy_scan_c16<<<dim3(H, 8), 128, 0, st>>>(reinterpret_cast<const uint8_t*>(wy_ws), ssm, d_o, t_base, T, sc, H);
        }
    } else if ((scan_mode == 0 || scan_mode >= 3) && sm_ver >= 80) {
        k_gdp_scan_tc<HEADS><<<dim3(H, 8), 128, 0, st>>>(d_fused, A_log, dt_bias, ssm, d_o, T, H, decay_lower_bound);
    } else if (scan_mode == 0 && sm_ver == 70 && HEADS == 24 && (!std::getenv("NCX_GDP_V70") || std::atoi(std::getenv("NCX_GDP_V70")) != 0)) {
        static float* s_gates[16] = {};
        static size_t s_gates_cap[16] = {};
        const int nsteps = (T + 7) / 8;
        const size_t need_g = (size_t)nsteps * H * GATE_REC;
        if (need_g > s_gates_cap[dev]) {
            if (s_gates[dev]) cudaFree(s_gates[dev]);
            const size_t cap = std::max(need_g, (size_t)512 * H * GATE_REC);
            if (cudaMalloc(&s_gates[dev], cap * sizeof(float)) != cudaSuccess) {
                std::fprintf(stderr, "ncx: gdp gate buffer alloc failed\n");
                std::abort();
            }
            s_gates_cap[dev] = cap;
        }
        k_gdp_gates_v70<<<dim3(nsteps, H), 32, 0, st>>>(d_fused, A_log, dt_bias, s_gates[dev], T, H, decay_lower_bound);
        k_gdp_scan_prompt_v70<<<dim3(H, 2), 1024, 0, st>>>(d_fused, s_gates[dev], ssm, d_o, T, H);
    } else
#else
    (void)wy_ws; (void)wy_ws_bytes;
    static const bool scan_wave_off = scan_env && (scan_mode == 0 || scan_mode == 2);
    if constexpr (HEADS == 24) {
        if (scan_mode == 0 && !scan_wave_off && launch_gdp_wy_gfx12(d_fused, A_log, dt_bias, ssm, d_o, T, H, decay_lower_bound, st)) {
            // RDNA4 (gfx1200/1201): native BF16 WMMA chunk-16 WY scan (NCX_GDP_SCAN=3 selects upstream wave scan)
            if (g_probe) g_probe("g_scan");
            const int total_heads = T * H;
            k_gdp_onorm_gated_strided<HEADS><<<(total_heads + 3) / 4, 128, 0, st>>>(d_o, d_fused, o_norm_w, d_onorm, total_heads, H, eps);
            return;
        } else if (!scan_wave_off && scan_mode != 1 && hip_grouped_arch_gen() >= 10) {
            k_gdp_scan_wave<<<dim3(H, 8), 128, 0, st>>>(d_fused, A_log, dt_bias, ssm, d_o, T, H, decay_lower_bound);
            if (g_probe) g_probe("g_scan");
            const int total_heads = T * H;
            k_gdp_onorm_gated_strided<HEADS><<<(total_heads + 3) / 4, 128, 0, st>>>(d_o, d_fused, o_norm_w, d_onorm, total_heads, H, eps);
            return;
        }
    }
#endif
    if (scan_mode == 1) {
        k_gdp_scan_strided<HEADS><<<dim3(H, 32), 32, 0, st>>>(d_fused, A_log, dt_bias, ssm, d_o, T, H, decay_lower_bound);
    } else {
        k_gdp_scan_prompt<HEADS><<<dim3(H, 8), 128, 0, st>>>(d_fused, A_log, dt_bias, ssm, d_o, T, H, decay_lower_bound);
    }
    if (g_probe) g_probe("g_scan");
    const int total_heads = T * H;
    k_gdp_onorm_gated_strided<HEADS><<<(total_heads + 3) / 4, 128, 0, st>>>(d_o, d_fused, o_norm_w, d_onorm, total_heads, H, eps);
}

static void launch_gdp_prefill_fused_impl(__nv_bfloat16* d_fused, __nv_bfloat16* q_conv, __nv_bfloat16* k_conv, __nv_bfloat16* v_conv,
                                          const __nv_bfloat16* conv_w, const float* A_log, const float* dt_bias,
                                          float* ssm, const __nv_bfloat16* o_norm_w, __nv_bfloat16* d_o, __nv_bfloat16* d_onorm,
                                          void* wy_ws, size_t wy_ws_bytes,
                                          int T, int H, float decay_lower_bound, float eps, cudaStream_t st) {
    if (H == 12) {
        launch_gdp_prefill_fused_t<12>(d_fused, q_conv, k_conv, v_conv, conv_w, A_log, dt_bias,
                                       ssm, o_norm_w, d_o, d_onorm, wy_ws, wy_ws_bytes, T, H, decay_lower_bound, eps, st);
    } else {
        launch_gdp_prefill_fused_t<24>(d_fused, q_conv, k_conv, v_conv, conv_w, A_log, dt_bias,
                                       ssm, o_norm_w, d_o, d_onorm, wy_ws, wy_ws_bytes, T, H, decay_lower_bound, eps, st);
    }
}

// Fast-math helpers matching nemochonk_core's --use_fast_math PTX for bit-exact verify/commit parity with T=1 decode.
__device__ __forceinline__ float fm_expf(float x) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__)
    return __expf(x);
#else
    return expf(x);
#endif
}
__device__ __forceinline__ float fm_divf(float a, float b) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__)
    return __fdividef(a, b);
#else
    return a / b;
#endif
}
__device__ __forceinline__ float fm_rsqrtf(float x) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__)
    float r;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
#else
    return rsqrtf(x);
#endif
}
__device__ __forceinline__ float fm_silu(float x) { return fm_divf(x, 1.0f + fm_expf(-x)); }
__device__ __forceinline__ float fm_sigmoid(float x) { return fm_divf(1.0f, 1.0f + fm_expf(-x)); }
__device__ __forceinline__ float fm_softplus(float x) { return (x <= 20.0f) ? log1pf(fm_expf(x)) : x; }

// ---- Milestone 4: Zero-history speculative verify (read-only) + single-launch multi-layer commit ----
// Saves ~208 MiB VRAM by eliminating ssm_hist and q/k/v_hist snapshots; bit-identical to sequential T=1 decode.
template <int HEADS = 24>
__global__ void __launch_bounds__(128, 4) k_gdp_verify_ro(
    ncx::GdpCommitDesc desc, __nv_bfloat16* __restrict__ out,
    int T, int H, float decay_lower_bound) {
    GDP_USE_LAYOUT(HEADS);
    const int h = blockIdx.x;
    const int by = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int dv0 = by * 8 + wid * 2;

    __shared__ __align__(16) __nv_bfloat16 s_q[128];
    __shared__ __align__(16) __nv_bfloat16 s_k[384];
    __shared__ __align__(16) __nv_bfloat16 s_v[192];

    const int qc = h * 128 + tid;
    const float4 qw = ld_bf16x4(desc.conv_w + (size_t)qc * 4);
    const __nv_bfloat16* qst = desc.q_conv + (size_t)qc * 3;
    float qs0 = bf2f_u(qst[0]), qs1 = bf2f_u(qst[1]), qs2 = bf2f_u(qst[2]);

    float4 kw[3];
    float ks0[3], ks1[3], ks2[3];
    #pragma unroll
    for (int u = 0; u < 3; ++u) {
        const int kc = (h * 3 + u) * 128 + tid;
        kw[u] = ld_bf16x4(desc.conv_w + (size_t)(K_OFF + kc) * 4);
        const __nv_bfloat16* kst = desc.k_conv + (size_t)kc * 3;
        ks0[u] = bf2f_u(kst[0]); ks1[u] = bf2f_u(kst[1]); ks2[u] = bf2f_u(kst[2]);
    }

    float4 vw[3];
    float vs0[3], vs1[3], vs2[3];
    if (tid < 64) {
        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const int vc = (h * 3 + u) * 64 + tid;
            vw[u] = ld_bf16x4(desc.conv_w + (size_t)(V_OFF + vc) * 4);
            const __nv_bfloat16* vst = desc.v_conv + (size_t)vc * 3;
            vs0[u] = bf2f_u(vst[0]); vs1[u] = bf2f_u(vst[1]); vs2[u] = bf2f_u(vst[2]);
        }
    }

    const float4* head_state4 = reinterpret_cast<const float4*>(desc.ssm + (size_t)h * 64 * 128);
    float4 s0 = head_state4[(size_t)dv0 * 32 + lane];
    float4 s1 = head_state4[(size_t)(dv0 + 1) * 32 + lane];

    const float neg_exp_a = -fm_expf(desc.A_log[h]);
    const float bias_h = desc.dt_bias[h];
    const float q_scale = fm_rsqrtf(128.0f);

    for (int t = 0; t < T; ++t) {
        const __nv_bfloat16* row = desc.ver_fused + (size_t)t * FUSED_STRIDE;

        const float qx = bf2f_u(row[Q_OFF + qc]);
        const float qy = fmaf(qs0, qw.x, fmaf(qs1, qw.y, fmaf(qs2, qw.z, qx * qw.w)));
        s_q[tid] = f2bf_u(fm_silu(qy));
        qs0 = qs1; qs1 = qs2; qs2 = qx;

        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const int kc = (h * 3 + u) * 128 + tid;
            const float kx = bf2f_u(row[K_OFF + kc]);
            const float ky = fmaf(ks0[u], kw[u].x, fmaf(ks1[u], kw[u].y, fmaf(ks2[u], kw[u].z, kx * kw[u].w)));
            s_k[u * 128 + tid] = f2bf_u(fm_silu(ky));
            ks0[u] = ks1[u]; ks1[u] = ks2[u]; ks2[u] = kx;
        }
        if (tid < 64) {
            #pragma unroll
            for (int u = 0; u < 3; ++u) {
                const int vc = (h * 3 + u) * 64 + tid;
                const float vx = bf2f_u(row[V_OFF + vc]);
                const float vy = fmaf(vs0[u], vw[u].x, fmaf(vs1[u], vw[u].y, fmaf(vs2[u], vw[u].z, vx * vw[u].w)));
                s_v[u * 64 + tid] = f2bf_u(fm_silu(vy));
                vs0[u] = vs1[u]; vs1[u] = vs2[u]; vs2[u] = vx;
            }
        }
        __syncthreads();

        const float d_in = bf2f_u(row[D_OFF + h]) + bias_h;
        const float decay_f = fm_expf(fmaxf(neg_exp_a * fm_softplus(d_in), decay_lower_bound));
        s0.x *= decay_f; s0.y *= decay_f; s0.z *= decay_f; s0.w *= decay_f;
        s1.x *= decay_f; s1.y *= decay_f; s1.z *= decay_f; s1.w *= decay_f;

        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const float4 kv = ld_bf16x4(s_k + u * 128 + lane * 4);
            const float kinv = fm_rsqrtf(wsum32(fmaf(kv.w, kv.w, fmaf(kv.z, kv.z, fmaf(kv.y, kv.y, kv.x * kv.x)))) + 1e-6f);
            const float kx = kv.x * kinv, ky = kv.y * kinv, kz = kv.z * kinv, kw_ = kv.w * kinv;

            const float kv0 = wsum32(fmaf(s0.w, kw_, fmaf(s0.z, kz, fmaf(s0.y, ky, s0.x * kx))));
            const float kv1 = wsum32(fmaf(s1.w, kw_, fmaf(s1.z, kz, fmaf(s1.y, ky, s1.x * kx))));
            const float beta_f = fm_sigmoid(bf2f_u(row[B_OFF + h * 3 + u]));
            const float v0 = bf2f_u(s_v[u * 64 + dv0]);
            const float v1 = bf2f_u(s_v[u * 64 + dv0 + 1]);
            const float d0 = (v0 - kv0) * beta_f;
            const float d1 = (v1 - kv1) * beta_f;

            s0.x = fmaf(d0, kx, s0.x); s0.y = fmaf(d0, ky, s0.y); s0.z = fmaf(d0, kz, s0.z); s0.w = fmaf(d0, kw_, s0.w);
            s1.x = fmaf(d1, kx, s1.x); s1.y = fmaf(d1, ky, s1.y); s1.z = fmaf(d1, kz, s1.z); s1.w = fmaf(d1, kw_, s1.w);
        }

        const float4 qv = ld_bf16x4(s_q + lane * 4);
        const float qinv = fm_rsqrtf(wsum32(fmaf(qv.w, qv.w, fmaf(qv.z, qv.z, fmaf(qv.y, qv.y, qv.x * qv.x)))) + 1e-6f) * q_scale;
        const float qx_ = qv.x * qinv, qy_ = qv.y * qinv, qz_ = qv.z * qinv, qw_ = qv.w * qinv;
        const float o0 = wsum32(fmaf(s0.w, qw_, fmaf(s0.z, qz_, fmaf(s0.y, qy_, s0.x * qx_))));
        const float o1 = wsum32(fmaf(s1.w, qw_, fmaf(s1.z, qz_, fmaf(s1.y, qy_, s1.x * qx_))));
        if (lane == 0) {
            __nv_bfloat16* op = out + ((size_t)t * H + h) * 64 + dv0;
            op[0] = f2bf_u(o0);
            op[1] = f2bf_u(o1);
        }
        __syncthreads();
    }
}

// Single-launch race-free multi-layer commit: 1 CTA (256 threads = 8 warps) owns 1 entire (layer, head).
// Each warp owns 8 dv rows (64 rows total), and the same CTA updates q/k/v_conv in-place with zero cross-CTA races.
template <int HEADS = 24>
__global__ void __launch_bounds__(256, 2) k_gdp_commit(
    const ncx::GdpCommitDesc* __restrict__ descs, int n_commit, int H, float decay_lower_bound) {
    GDP_USE_LAYOUT(HEADS);
    const int li = blockIdx.x / H;
    const int h = blockIdx.x - li * H;
    const ncx::GdpCommitDesc desc = descs[li];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int dv0 = wid * 8;

    __shared__ __align__(16) __nv_bfloat16 s_k[384];
    __shared__ __align__(16) __nv_bfloat16 s_v[192];

    __nv_bfloat16 qs0{}, qs1{}, qs2{};
    float4 kw[3];
    float ks0[3], ks1[3], ks2[3];
    if (tid < 128) {
        const int qc = h * 128 + tid;
        const __nv_bfloat16* qst = desc.q_conv + (size_t)qc * 3;
        qs0 = qst[0]; qs1 = qst[1]; qs2 = qst[2];
        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const int kc = (h * 3 + u) * 128 + tid;
            kw[u] = ld_bf16x4(desc.conv_w + (size_t)(K_OFF + kc) * 4);
            const __nv_bfloat16* kst = desc.k_conv + (size_t)kc * 3;
            ks0[u] = bf2f_u(kst[0]); ks1[u] = bf2f_u(kst[1]); ks2[u] = bf2f_u(kst[2]);
        }
    }

    float4 vw[3];
    float vs0[3], vs1[3], vs2[3];
    if (tid < 64) {
        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const int vc = (h * 3 + u) * 64 + tid;
            vw[u] = ld_bf16x4(desc.conv_w + (size_t)(V_OFF + vc) * 4);
            const __nv_bfloat16* vst = desc.v_conv + (size_t)vc * 3;
            vs0[u] = bf2f_u(vst[0]); vs1[u] = bf2f_u(vst[1]); vs2[u] = bf2f_u(vst[2]);
        }
    }

    float4* head_state4 = reinterpret_cast<float4*>(desc.ssm + (size_t)h * 64 * 128);
    float4 s[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) s[r] = head_state4[(size_t)(dv0 + r) * 32 + lane];

    const float neg_exp_a = -fm_expf(desc.A_log[h]);
    const float bias_h = desc.dt_bias[h];

    for (int t = 0; t < n_commit; ++t) {
        const __nv_bfloat16* row = desc.ver_fused + (size_t)t * FUSED_STRIDE;

        if (tid < 128) {
            const int qc = h * 128 + tid;
            qs0 = qs1; qs1 = qs2; qs2 = row[Q_OFF + qc];
            #pragma unroll
            for (int u = 0; u < 3; ++u) {
                const int kc = (h * 3 + u) * 128 + tid;
                const float kx = bf2f_u(row[K_OFF + kc]);
                const float ky = fmaf(ks0[u], kw[u].x, fmaf(ks1[u], kw[u].y, fmaf(ks2[u], kw[u].z, kx * kw[u].w)));
                s_k[u * 128 + tid] = f2bf_u(fm_silu(ky));
                ks0[u] = ks1[u]; ks1[u] = ks2[u]; ks2[u] = kx;
            }
        }
        if (tid < 64) {
            #pragma unroll
            for (int u = 0; u < 3; ++u) {
                const int vc = (h * 3 + u) * 64 + tid;
                const float vx = bf2f_u(row[V_OFF + vc]);
                const float vy = fmaf(vs0[u], vw[u].x, fmaf(vs1[u], vw[u].y, fmaf(vs2[u], vw[u].z, vx * vw[u].w)));
                s_v[u * 64 + tid] = f2bf_u(fm_silu(vy));
                vs0[u] = vs1[u]; vs1[u] = vs2[u]; vs2[u] = vx;
            }
        }
        __syncthreads();

        const float d_in = bf2f_u(row[D_OFF + h]) + bias_h;
        const float decay_f = fm_expf(fmaxf(neg_exp_a * fm_softplus(d_in), decay_lower_bound));
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            s[r].x *= decay_f; s[r].y *= decay_f; s[r].z *= decay_f; s[r].w *= decay_f;
        }

        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const float4 kv = ld_bf16x4(s_k + u * 128 + lane * 4);
            const float kinv = fm_rsqrtf(wsum32(fmaf(kv.w, kv.w, fmaf(kv.z, kv.z, fmaf(kv.y, kv.y, kv.x * kv.x)))) + 1e-6f);
            const float kx = kv.x * kinv, ky = kv.y * kinv, kz = kv.z * kinv, kw_ = kv.w * kinv;
            const float beta_f = fm_sigmoid(bf2f_u(row[B_OFF + h * 3 + u]));
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float kv_r = wsum32(fmaf(s[r].w, kw_, fmaf(s[r].z, kz, fmaf(s[r].y, ky, s[r].x * kx))));
                const float v_r = bf2f_u(s_v[u * 64 + dv0 + r]);
                const float d_r = (v_r - kv_r) * beta_f;
                s[r].x = fmaf(d_r, kx, s[r].x);
                s[r].y = fmaf(d_r, ky, s[r].y);
                s[r].z = fmaf(d_r, kz, s[r].z);
                s[r].w = fmaf(d_r, kw_, s[r].w);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) head_state4[(size_t)(dv0 + r) * 32 + lane] = s[r];

    if (tid < 128) {
        const int qc = h * 128 + tid;
        __nv_bfloat16* qst = desc.q_conv + (size_t)qc * 3;
        qst[0] = qs0; qst[1] = qs1; qst[2] = qs2;
        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const int kc = (h * 3 + u) * 128 + tid;
            __nv_bfloat16* kst = desc.k_conv + (size_t)kc * 3;
            kst[0] = f2bf_u(ks0[u]); kst[1] = f2bf_u(ks1[u]); kst[2] = f2bf_u(ks2[u]);
        }
    }
    if (tid < 64) {
        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const int vc = (h * 3 + u) * 64 + tid;
            __nv_bfloat16* vst = desc.v_conv + (size_t)vc * 3;
            vst[0] = f2bf_u(vs0[u]); vst[1] = f2bf_u(vs1[u]); vst[2] = f2bf_u(vs2[u]);
        }
    }
}

// Exact 64-thread (2-warp) gated RMSNorm matching k_gdp_t1_fused / k_gdp_o_norm_gated bit-for-bit (same s_w[0] + s_w[1] reduction order).
template <int HEADS = 24>
__global__ void __launch_bounds__(64, 8) k_gdp_onorm_gated_strided_exact(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ fused,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int H, float eps,
    int8_t* __restrict__ xq_out, float* __restrict__ xsc_out) {
    GDP_USE_LAYOUT(HEADS);
    const int th = blockIdx.x;
    const int t = th / H;
    const int h = th - t * H;
    const int tid = threadIdx.x;  // 0..63
    __shared__ float s_w[2];
    const size_t x_off = (size_t)th * 64 + tid;
    const float xv = bf2f_u(x[x_off]);
    const float zv = bf2f_u(fused[(size_t)t * FUSED_STRIDE + G_OFF + h * 64 + tid]);
    const float g = xv * fm_silu(zv);
    const float sq = wsum32(g * g);
    if ((tid & 31) == 0) s_w[tid >> 5] = sq;
    __syncthreads();
    const float inv_rms = fm_rsqrtf(fmaf(s_w[0] + s_w[1], 1.0f / 64.0f, eps));
    const float wv = bf2f_u(w[(size_t)h * 64 + tid]);
    const __nv_bfloat16 bf = f2bf_u(g * inv_rms * wv);
    out[x_off] = bf;
    if (xq_out && xsc_out) {
        const float fv = bf2f_u(bf);
        float m = fabsf(fv);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        const float sc = (m > 0.0f) ? (m * (1.0f / 127.0f)) : 0.0f;
        const float inv = (m > 0.0f) ? (127.0f / m) : 0.0f;
        const int q = max(-127, min(127, __float2int_rn(fv * inv)));
        xq_out[x_off] = static_cast<int8_t>(q);
        if ((tid & 31) == 0) xsc_out[(size_t)th * 2 + (tid >> 5)] = sc;
    }
}

static void launch_gdp_verify_ro_impl(const ncx::GdpCommitDesc& desc, const __nv_bfloat16* o_norm_w,
                                      __nv_bfloat16* d_o, __nv_bfloat16* d_onorm,
                                      int T, int H, float decay_lower_bound, float eps, cudaStream_t st,
                                      int8_t* xq_out = nullptr, float* xsc_out = nullptr) {
    if (H == 12) {
        k_gdp_verify_ro<12><<<dim3(H, 8), 128, 0, st>>>(desc, d_o, T, H, decay_lower_bound);
        k_gdp_onorm_gated_strided_exact<12><<<T * H, 64, 0, st>>>(d_o, desc.ver_fused, o_norm_w, d_onorm, H, eps, xq_out, xsc_out);
    } else {
        k_gdp_verify_ro<24><<<dim3(H, 8), 128, 0, st>>>(desc, d_o, T, H, decay_lower_bound);
        k_gdp_onorm_gated_strided_exact<24><<<T * H, 64, 0, st>>>(d_o, desc.ver_fused, o_norm_w, d_onorm, H, eps, xq_out, xsc_out);
    }
}

static void launch_gdp_commit_impl(const ncx::GdpCommitDesc* d_descs, int n_layers, int n_commit,
                                   int H, float decay_lower_bound, cudaStream_t st) {
    if (n_layers <= 0 || n_commit <= 0) return;
    if (H == 12) {
        k_gdp_commit<12><<<n_layers * H, 256, 0, st>>>(d_descs, n_commit, H, decay_lower_bound);
    } else {
        k_gdp_commit<24><<<n_layers * H, 256, 0, st>>>(d_descs, n_commit, H, decay_lower_bound);
    }
}
#undef GDP_USE_LAYOUT

// ---- Hybrid tree speculative verify (0-ULP heavy-child-last 2-slot DFS, STACK:0 LOCAL:0) ----
// Total static SMEM: s_q(256B) + s_k(768B) + s_v(384B) + s_ssm_stack[2][128][8](8192B) = 9.6 KiB.
// Zero conv-state stacking: reads parent/grandparent/great-grandparent directly from desc.ver_fused or pre-tree conv state.
__global__ void __launch_bounds__(128, 4) k_gdp_verify_tree_ro(
    ncx::GdpCommitDesc desc,
    const ncx::spectree::GdpTreeSchedule* __restrict__ d_sched,
    __nv_bfloat16* __restrict__ out,
    int H, float decay_lower_bound) {
    const int h = blockIdx.x;
    const int by = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int dv0 = by * 8 + wid * 2;

    __shared__ __align__(16) __nv_bfloat16 s_q[128];
    __shared__ __align__(16) __nv_bfloat16 s_k[384];
    __shared__ __align__(16) __nv_bfloat16 s_v[192];
    __shared__ __align__(16) float s_ssm_stack[ncx::spectree::MAX_DFS_STACK][128][8];

    const int qc = h * 128 + tid;
    const float4 qw = ld_bf16x4(desc.conv_w + (size_t)qc * 4);
    const __nv_bfloat16* qst = desc.q_conv + (size_t)qc * 3;
    const float q_pre0 = bf2f_u(qst[0]), q_pre1 = bf2f_u(qst[1]), q_pre2 = bf2f_u(qst[2]);

    float4 kw[3];
    float k_pre0[3], k_pre1[3], k_pre2[3];
    #pragma unroll
    for (int u = 0; u < 3; ++u) {
        const int kc = (h * 3 + u) * 128 + tid;
        kw[u] = ld_bf16x4(desc.conv_w + (size_t)(K_OFF + kc) * 4);
        const __nv_bfloat16* kst = desc.k_conv + (size_t)kc * 3;
        k_pre0[u] = bf2f_u(kst[0]); k_pre1[u] = bf2f_u(kst[1]); k_pre2[u] = bf2f_u(kst[2]);
    }

    float4 vw[3];
    float v_pre0[3], v_pre1[3], v_pre2[3];
    if (tid < 64) {
        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const int vc = (h * 3 + u) * 64 + tid;
            vw[u] = ld_bf16x4(desc.conv_w + (size_t)(V_OFF + vc) * 4);
            const __nv_bfloat16* vst = desc.v_conv + (size_t)vc * 3;
            v_pre0[u] = bf2f_u(vst[0]); v_pre1[u] = bf2f_u(vst[1]); v_pre2[u] = bf2f_u(vst[2]);
        }
    }

    const float4* head_state4 = reinterpret_cast<const float4*>(desc.ssm + (size_t)h * 64 * 128);
    float4 s0 = head_state4[(size_t)dv0 * 32 + lane];
    float4 s1 = head_state4[(size_t)(dv0 + 1) * 32 + lane];

    const float neg_exp_a = -fm_expf(desc.A_log[h]);
    const float bias_h = desc.dt_bias[h];
    const float q_scale = fm_rsqrtf(128.0f);
    const int T = d_sched->T;

    for (int st_i = 0; st_i < T; ++st_i) {
        const ncx::spectree::GdpTreeStep step = d_sched->steps[st_i];
        const int node = (int)step.node;
        const int p1 = (int)step.p1;
        const int p2 = (int)step.p2;
        const int p3 = (int)step.p3;

        if (step.load_slot >= 0) {
            const float* src = &s_ssm_stack[(int)step.load_slot][tid][0];
            s0.x = src[0]; s0.y = src[1]; s0.z = src[2]; s0.w = src[3];
            s1.x = src[4]; s1.y = src[5]; s1.z = src[6]; s1.w = src[7];
        }

        const __nv_bfloat16* row = desc.ver_fused + (size_t)node * FUSED_STRIDE;
        const __nv_bfloat16* r1 = (p1 >= 0) ? (desc.ver_fused + (size_t)p1 * FUSED_STRIDE) : nullptr;
        const __nv_bfloat16* r2 = (p2 >= 0) ? (desc.ver_fused + (size_t)p2 * FUSED_STRIDE) : nullptr;
        const __nv_bfloat16* r3 = (p3 >= 0) ? (desc.ver_fused + (size_t)p3 * FUSED_STRIDE) : nullptr;

        // Exact depth-matched 4-tap conv1d inputs (bit-identical to sequential shift register!)
        const float qx = bf2f_u(row[Q_OFF + qc]);
        const float c_q0 = (p3 >= 0) ? bf2f_u(r3[Q_OFF + qc]) : ((p2 >= 0) ? q_pre2 : ((p1 >= 0) ? q_pre1 : q_pre0));
        const float c_q1 = (p2 >= 0) ? bf2f_u(r2[Q_OFF + qc]) : ((p1 >= 0) ? q_pre2 : q_pre1);
        const float c_q2 = (p1 >= 0) ? bf2f_u(r1[Q_OFF + qc]) : q_pre2;
        const float qy = fmaf(c_q0, qw.x, fmaf(c_q1, qw.y, fmaf(c_q2, qw.z, qx * qw.w)));
        s_q[tid] = f2bf_u(fm_silu(qy));

        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const int kc = (h * 3 + u) * 128 + tid;
            const float kx = bf2f_u(row[K_OFF + kc]);
            const float c_k0 = (p3 >= 0) ? bf2f_u(r3[K_OFF + kc]) : ((p2 >= 0) ? k_pre2[u] : ((p1 >= 0) ? k_pre1[u] : k_pre0[u]));
            const float c_k1 = (p2 >= 0) ? bf2f_u(r2[K_OFF + kc]) : ((p1 >= 0) ? k_pre2[u] : k_pre1[u]);
            const float c_k2 = (p1 >= 0) ? bf2f_u(r1[K_OFF + kc]) : k_pre2[u];
            const float ky = fmaf(c_k0, kw[u].x, fmaf(c_k1, kw[u].y, fmaf(c_k2, kw[u].z, kx * kw[u].w)));
            s_k[u * 128 + tid] = f2bf_u(fm_silu(ky));
        }
        if (tid < 64) {
            #pragma unroll
            for (int u = 0; u < 3; ++u) {
                const int vc = (h * 3 + u) * 64 + tid;
                const float vx = bf2f_u(row[V_OFF + vc]);
                const float c_v0 = (p3 >= 0) ? bf2f_u(r3[V_OFF + vc]) : ((p2 >= 0) ? v_pre2[u] : ((p1 >= 0) ? v_pre1[u] : v_pre0[u]));
                const float c_v1 = (p2 >= 0) ? bf2f_u(r2[V_OFF + vc]) : ((p1 >= 0) ? v_pre2[u] : v_pre1[u]);
                const float c_v2 = (p1 >= 0) ? bf2f_u(r1[V_OFF + vc]) : v_pre2[u];
                const float vy = fmaf(c_v0, vw[u].x, fmaf(c_v1, vw[u].y, fmaf(c_v2, vw[u].z, vx * vw[u].w)));
                s_v[u * 64 + tid] = f2bf_u(fm_silu(vy));
            }
        }
        __syncthreads();

        const float d_in = bf2f_u(row[D_OFF + h]) + bias_h;
        const float decay_f = fm_expf(fmaxf(neg_exp_a * fm_softplus(d_in), decay_lower_bound));
        s0.x *= decay_f; s0.y *= decay_f; s0.z *= decay_f; s0.w *= decay_f;
        s1.x *= decay_f; s1.y *= decay_f; s1.z *= decay_f; s1.w *= decay_f;

        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const float4 kv = ld_bf16x4(s_k + u * 128 + lane * 4);
            const float kinv = fm_rsqrtf(wsum32(fmaf(kv.w, kv.w, fmaf(kv.z, kv.z, fmaf(kv.y, kv.y, kv.x * kv.x)))) + 1e-6f);
            const float kx = kv.x * kinv, ky = kv.y * kinv, kz = kv.z * kinv, kw_ = kv.w * kinv;

            const float kv0 = wsum32(fmaf(s0.w, kw_, fmaf(s0.z, kz, fmaf(s0.y, ky, s0.x * kx))));
            const float kv1 = wsum32(fmaf(s1.w, kw_, fmaf(s1.z, kz, fmaf(s1.y, ky, s1.x * kx))));
            const float beta_f = fm_sigmoid(bf2f_u(row[B_OFF + h * 3 + u]));
            const float v0 = bf2f_u(s_v[u * 64 + dv0]);
            const float v1 = bf2f_u(s_v[u * 64 + dv0 + 1]);
            const float d0 = (v0 - kv0) * beta_f;
            const float d1 = (v1 - kv1) * beta_f;

            s0.x = fmaf(d0, kx, s0.x); s0.y = fmaf(d0, ky, s0.y); s0.z = fmaf(d0, kz, s0.z); s0.w = fmaf(d0, kw_, s0.w);
            s1.x = fmaf(d1, kx, s1.x); s1.y = fmaf(d1, ky, s1.y); s1.z = fmaf(d1, kz, s1.z); s1.w = fmaf(d1, kw_, s1.w);
        }

        const float4 qv = ld_bf16x4(s_q + lane * 4);
        const float qinv = fm_rsqrtf(wsum32(fmaf(qv.w, qv.w, fmaf(qv.z, qv.z, fmaf(qv.y, qv.y, qv.x * qv.x)))) + 1e-6f) * q_scale;
        const float qx_ = qv.x * qinv, qy_ = qv.y * qinv, qz_ = qv.z * qinv, qw_ = qv.w * qinv;
        const float o0 = wsum32(fmaf(s0.w, qw_, fmaf(s0.z, qz_, fmaf(s0.y, qy_, s0.x * qx_))));
        const float o1 = wsum32(fmaf(s1.w, qw_, fmaf(s1.z, qz_, fmaf(s1.y, qy_, s1.x * qx_))));
        if (lane == 0) {
            __nv_bfloat16* op = out + ((size_t)node * H + h) * 64 + dv0;
            op[0] = f2bf_u(o0);
            op[1] = f2bf_u(o1);
        }

        if (step.save_slot >= 0) {
            float* dst = &s_ssm_stack[(int)step.save_slot][tid][0];
            dst[0] = s0.x; dst[1] = s0.y; dst[2] = s0.z; dst[3] = s0.w;
            dst[4] = s1.x; dst[5] = s1.y; dst[6] = s1.z; dst[7] = s1.w;
        }
        __syncthreads();
    }
}

// Single-launch race-free multi-layer tree commit: replays ver_fused[path.idx[0..n_commit-1]] into live GDP state (STACK:0 LOCAL:0).
__global__ void __launch_bounds__(256, 2) k_gdp_commit_tree(
    const ncx::GdpCommitDesc* __restrict__ descs,
    int n_commit, uint64_t idx_packed, int H, float decay_lower_bound) {
    const int li = blockIdx.x / H;
    const int h = blockIdx.x - li * H;
    const ncx::GdpCommitDesc desc = descs[li];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int dv0 = wid * 8;

    __shared__ __align__(16) __nv_bfloat16 s_k[384];
    __shared__ __align__(16) __nv_bfloat16 s_v[192];

    __nv_bfloat16 qs0{}, qs1{}, qs2{};
    float4 kw[3];
    float ks0[3], ks1[3], ks2[3];
    if (tid < 128) {
        const int qc = h * 128 + tid;
        const __nv_bfloat16* qst = desc.q_conv + (size_t)qc * 3;
        qs0 = qst[0]; qs1 = qst[1]; qs2 = qst[2];
        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const int kc = (h * 3 + u) * 128 + tid;
            kw[u] = ld_bf16x4(desc.conv_w + (size_t)(K_OFF + kc) * 4);
            const __nv_bfloat16* kst = desc.k_conv + (size_t)kc * 3;
            ks0[u] = bf2f_u(kst[0]); ks1[u] = bf2f_u(kst[1]); ks2[u] = bf2f_u(kst[2]);
        }
    }

    float4 vw[3];
    float vs0[3], vs1[3], vs2[3];
    if (tid < 64) {
        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const int vc = (h * 3 + u) * 64 + tid;
            vw[u] = ld_bf16x4(desc.conv_w + (size_t)(V_OFF + vc) * 4);
            const __nv_bfloat16* vst = desc.v_conv + (size_t)vc * 3;
            vs0[u] = bf2f_u(vst[0]); vs1[u] = bf2f_u(vst[1]); vs2[u] = bf2f_u(vst[2]);
        }
    }

    float4* head_state4 = reinterpret_cast<float4*>(desc.ssm + (size_t)h * 64 * 128);
    float4 s[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) s[r] = head_state4[(size_t)(dv0 + r) * 32 + lane];

    const float neg_exp_a = -fm_expf(desc.A_log[h]);
    const float bias_h = desc.dt_bias[h];

    for (int step = 0; step < n_commit; ++step) {
        const int row_idx = (int)((idx_packed >> (step << 3)) & 0xFFu);
        const __nv_bfloat16* row = desc.ver_fused + (size_t)row_idx * FUSED_STRIDE;

        if (tid < 128) {
            const int qc = h * 128 + tid;
            qs0 = qs1; qs1 = qs2; qs2 = row[Q_OFF + qc];
            #pragma unroll
            for (int u = 0; u < 3; ++u) {
                const int kc = (h * 3 + u) * 128 + tid;
                const float kx = bf2f_u(row[K_OFF + kc]);
                const float ky = fmaf(ks0[u], kw[u].x, fmaf(ks1[u], kw[u].y, fmaf(ks2[u], kw[u].z, kx * kw[u].w)));
                s_k[u * 128 + tid] = f2bf_u(fm_silu(ky));
                ks0[u] = ks1[u]; ks1[u] = ks2[u]; ks2[u] = kx;
            }
        }
        if (tid < 64) {
            #pragma unroll
            for (int u = 0; u < 3; ++u) {
                const int vc = (h * 3 + u) * 64 + tid;
                const float vx = bf2f_u(row[V_OFF + vc]);
                const float vy = fmaf(vs0[u], vw[u].x, fmaf(vs1[u], vw[u].y, fmaf(vs2[u], vw[u].z, vx * vw[u].w)));
                s_v[u * 64 + tid] = f2bf_u(fm_silu(vy));
                vs0[u] = vs1[u]; vs1[u] = vs2[u]; vs2[u] = vx;
            }
        }
        __syncthreads();

        const float d_in = bf2f_u(row[D_OFF + h]) + bias_h;
        const float decay_f = fm_expf(fmaxf(neg_exp_a * fm_softplus(d_in), decay_lower_bound));
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            s[r].x *= decay_f; s[r].y *= decay_f; s[r].z *= decay_f; s[r].w *= decay_f;
        }

        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const float4 kv = ld_bf16x4(s_k + u * 128 + lane * 4);
            const float kinv = fm_rsqrtf(wsum32(fmaf(kv.w, kv.w, fmaf(kv.z, kv.z, fmaf(kv.y, kv.y, kv.x * kv.x)))) + 1e-6f);
            const float kx = kv.x * kinv, ky = kv.y * kinv, kz = kv.z * kinv, kw_ = kv.w * kinv;
            const float beta_f = fm_sigmoid(bf2f_u(row[B_OFF + h * 3 + u]));
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float kv_r = wsum32(fmaf(s[r].w, kw_, fmaf(s[r].z, kz, fmaf(s[r].y, ky, s[r].x * kx))));
                const float v_r = bf2f_u(s_v[u * 64 + dv0 + r]);
                const float d_r = (v_r - kv_r) * beta_f;
                s[r].x = fmaf(d_r, kx, s[r].x);
                s[r].y = fmaf(d_r, ky, s[r].y);
                s[r].z = fmaf(d_r, kz, s[r].z);
                s[r].w = fmaf(d_r, kw_, s[r].w);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) head_state4[(size_t)(dv0 + r) * 32 + lane] = s[r];

    if (tid < 128) {
        const int qc = h * 128 + tid;
        __nv_bfloat16* qst = desc.q_conv + (size_t)qc * 3;
        qst[0] = qs0; qst[1] = qs1; qst[2] = qs2;
        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const int kc = (h * 3 + u) * 128 + tid;
            __nv_bfloat16* kst = desc.k_conv + (size_t)kc * 3;
            kst[0] = f2bf_u(ks0[u]); kst[1] = f2bf_u(ks1[u]); kst[2] = f2bf_u(ks2[u]);
        }
    }
    if (tid < 64) {
        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const int vc = (h * 3 + u) * 64 + tid;
            __nv_bfloat16* vst = desc.v_conv + (size_t)vc * 3;
            vst[0] = f2bf_u(vs0[u]); vst[1] = f2bf_u(vs1[u]); vst[2] = f2bf_u(vs2[u]);
        }
    }
}

static void launch_gdp_verify_tree_ro_impl(const ncx::GdpCommitDesc& desc,
                                           const ncx::spectree::GdpTreeSchedule* d_sched,
                                           const __nv_bfloat16* o_norm_w, __nv_bfloat16* d_o, __nv_bfloat16* d_onorm,
                                           int T, int H, float decay_lower_bound, float eps, cudaStream_t st,
                                           int8_t* xq_out = nullptr, float* xsc_out = nullptr) {
    k_gdp_verify_tree_ro<<<dim3(H, 8), 128, 0, st>>>(desc, d_sched, d_o, H, decay_lower_bound);
    k_gdp_onorm_gated_strided_exact<24><<<T * H, 64, 0, st>>>(d_o, desc.ver_fused, o_norm_w, d_onorm, H, eps, xq_out, xsc_out);
}

static void launch_gdp_commit_tree_impl(const ncx::GdpCommitDesc* d_descs, int n_layers,
                                        const ncx::spectree::GdpTreePath& path,
                                        int H, float decay_lower_bound, cudaStream_t st) {
    if (n_layers <= 0 || path.n_commit <= 0) return;
    k_gdp_commit_tree<<<n_layers * H, 256, 0, st>>>(d_descs, path.n_commit, path.idx_packed, H, decay_lower_bound);
}

}  // namespace gdppp
}  // namespace ncx
