// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Strata Contributors
//
// engine/src/ergo/cuda/ergo_cuda_kernels.cuh - CUDA kernels for Amazon-FMR/Ergo (sm_75..sm_120).
// Covers RMSNorm (eps=1e-12), per-head QK RMSNorm + SWA RoPE / Global NoPE, FP8/FP16 hybrid KV,
// GQA decode attention, folded residual gate, ReLU^2, sigmoid top-k router, BF16 GEMV, and
// register-level OCP MXFP4 (E2M1 + UE8M0) GEMV.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace strata::ergo::cuda {

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v) {
    __shared__ float smem[32];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    const int nwarps = (blockDim.x + 31) >> 5;
    v = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) v = warp_reduce_sum(v);
    return v;
}

__device__ __forceinline__ float d_e2m1(uint8_t nibble) {
    // 0..7 magnitudes: 0, 0.5, 1, 1.5, 2, 3, 4, 6; bit 3 is sign
    static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float m = kMag[nibble & 7U];
    return (nibble & 8U) ? -m : m;
}

__device__ __forceinline__ float d_ue8m0(uint8_t e) {
    if (e == 255) return 0.0f;
    if (e == 0)   return 5.877471754111438e-39f;
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

// 1. RMSNorm: y = x * rsqrt(mean(x^2) + eps) * w
__global__ void k_rmsnorm_f32(const float* __restrict__ x,
                              const float* __restrict__ w,
                              float* __restrict__ y,
                              int n, float eps) {
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = x[i];
        ss += v * v;
    }
    ss = block_reduce_sum(ss);
    __shared__ float s_inv;
    if (threadIdx.x == 0) {
        s_inv = rsqrtf(ss / static_cast<float>(n) + eps);
    }
    __syncthreads();
    const float inv = s_inv;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        y[i] = x[i] * inv * w[i];
    }
}

// 2. Per-head Q/K RMSNorm + optional NeoX RoPE (applied ONLY on SWA layers; Global layers are NoPE).
// Grid: (n_heads), Block: 128 (or head_dim <= 256).
__global__ void k_head_rmsnorm_rope_f32(float* __restrict__ vec,
                                        const float* __restrict__ norm_w,
                                        int head_dim, int pos, float rope_theta,
                                        float eps, int apply_rope) {
    const int h = blockIdx.x;
    float* vh = vec + static_cast<size_t>(h) * head_dim;

    float ss = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        const float v = vh[d];
        ss += v * v;
    }
    ss = block_reduce_sum(ss);
    __shared__ float s_inv;
    if (threadIdx.x == 0) s_inv = rsqrtf(ss / static_cast<float>(head_dim) + eps);
    __syncthreads();

    const float inv = s_inv;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        vh[d] = vh[d] * inv * norm_w[d];
    }
    if (!apply_rope) return;
    __syncthreads();

    const int half = head_dim / 2;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        const float freq = powf(rope_theta, -static_cast<float>(2 * i) / static_cast<float>(head_dim));
        const float ang = static_cast<float>(pos) * freq;
        float s, c;
        sincosf(ang, &s, &c);
        const float x0 = vh[i];
        const float x1 = vh[i + half];
        vh[i]        = x0 * c - x1 * s;
        vh[i + half] = x0 * s + x1 * c;
    }
}

// 3a. Write K, V to FP16 cache slot.
__global__ void k_kv_write_fp16(const float* __restrict__ k_in,
                                const float* __restrict__ v_in,
                                __half* __restrict__ k_cache_slot,
                                __half* __restrict__ v_cache_slot,
                                int kv_dim) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < kv_dim) {
        k_cache_slot[i] = __float2half(k_in[i]);
        v_cache_slot[i] = __float2half(v_in[i]);
    }
}

// 3b. Write K, V to FP8 E4M3 cache slot with per-KV-head dynamic scale.
// Grid: (n_kv_heads), Block: 128.
__global__ void k_kv_write_fp8(const float* __restrict__ k_in,
                               const float* __restrict__ v_in,
                               uint8_t* __restrict__ k_cache_slot,
                               uint8_t* __restrict__ v_cache_slot,
                               float* __restrict__ k_scale_slot,
                               float* __restrict__ v_scale_slot,
                               int head_dim) {
    const int h = blockIdx.x;
    const float* kh = k_in + h * head_dim;
    const float* vh = v_in + h * head_dim;

    float kmax = 0.0f, vmax = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        kmax = fmaxf(kmax, fabsf(kh[d]));
        vmax = fmaxf(vmax, fabsf(vh[d]));
    }
    // Warp/block max via shared mem
    __shared__ float sk[128], sv[128];
    sk[threadIdx.x] = kmax;
    sv[threadIdx.x] = vmax;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sk[threadIdx.x] = fmaxf(sk[threadIdx.x], sk[threadIdx.x + s]);
            sv[threadIdx.x] = fmaxf(sv[threadIdx.x], sv[threadIdx.x + s]);
        }
        __syncthreads();
    }
    const float ks = fmaxf(sk[0] / 448.0f, 1e-8f);
    const float vs = fmaxf(sv[0] / 448.0f, 1e-8f);
    if (threadIdx.x == 0) {
        k_scale_slot[h] = ks;
        v_scale_slot[h] = vs;
    }
    uint8_t* kdst = k_cache_slot + h * head_dim;
    uint8_t* vdst = v_cache_slot + h * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        kdst[d] = __nv_cvt_float_to_fp8(kh[d] / ks, __NV_SATFINITE, __NV_E4M3);
        vdst[d] = __nv_cvt_float_to_fp8(vh[d] / vs, __NV_SATFINITE, __NV_E4M3);
    }
}

// 4. GQA Decode Attention (1 block per Q head, online softmax in FP32, supports FP8 E4M3 or FP16 KV).
// Supports both SWA ring buffer (is_swa=1) and Global NoPE linear cache (is_swa=0).
__global__ void k_gqa_attn_decode_f32(const float* __restrict__ q,
                                      const void* __restrict__ k_cache,
                                      const void* __restrict__ v_cache,
                                      const float* __restrict__ k_scales,
                                      const float* __restrict__ v_scales,
                                      float* __restrict__ out,
                                      int n_kv_heads, int kv_groups, int head_dim,
                                      int start_pos, int n_ctx, int kv_cap,
                                      int is_swa, int is_fp8) {
    const int h = blockIdx.x;
    const int kvh = h / kv_groups;
    const int kv_dim = n_kv_heads * head_dim;
    const float scale = rsqrtf(static_cast<float>(head_dim));
    const float* qh = q + h * head_dim;

    // Each thread handles 1 or more dimensions of head_dim (blockDim.x == 128 == head_dim).
    const int d = threadIdx.x;
    const float qd = (d < head_dim) ? qh[d] : 0.0f;

    float m_i = -1e30f;
    float l_i = 0.0f;
    float acc = 0.0f;

    for (int t = 0; t < n_ctx; ++t) {
        const int p_abs = start_pos + t;
        const int slot = is_swa ? (p_abs % kv_cap) : p_abs;
        float kd = 0.0f, vd = 0.0f;
        if (d < head_dim) {
            const size_t idx = static_cast<size_t>(slot) * kv_dim + static_cast<size_t>(kvh) * head_dim + d;
            if (is_fp8) {
                const uint8_t* kc = static_cast<const uint8_t*>(k_cache);
                const uint8_t* vc = static_cast<const uint8_t*>(v_cache);
                const float ks = k_scales[static_cast<size_t>(slot) * n_kv_heads + kvh];
                const float vs = v_scales[static_cast<size_t>(slot) * n_kv_heads + kvh];
                kd = __half2float(__nv_cvt_fp8_to_halfraw(kc[idx], __NV_E4M3)) * ks;
                vd = __half2float(__nv_cvt_fp8_to_halfraw(vc[idx], __NV_E4M3)) * vs;
            } else {
                const __half* kc = static_cast<const __half*>(k_cache);
                const __half* vc = static_cast<const __half*>(v_cache);
                kd = __half2float(kc[idx]);
                vd = __half2float(vc[idx]);
            }
        }
        float dot = block_reduce_sum(qd * kd);
        __shared__ float s_dot;
        if (threadIdx.x == 0) s_dot = dot * scale;
        __syncthreads();
        const float sc = s_dot;

        const float m_new = fmaxf(m_i, sc);
        const float alpha = expf(m_i - m_new);
        const float beta  = expf(sc - m_new);
        acc = acc * alpha + beta * vd;
        l_i = l_i * alpha + beta;
        m_i = m_new;
    }

    if (d < head_dim) {
        out[h * head_dim + d] = (l_i > 0.0f) ? (acc / l_i) : 0.0f;
    }
}

// 5. Folded Post-Norm + Residual Gate:
//    out = RMSNorm(branch) * folded_post_norm + resid_scale * residual
__global__ void k_post_norm_resid_gate_f32(const float* __restrict__ branch,
                                           const float* __restrict__ folded_post_norm,
                                           const float* __restrict__ residual,
                                           const float* __restrict__ resid_scale,
                                           float* __restrict__ out,
                                           int n, float eps) {
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = branch[i];
        ss += v * v;
    }
    ss = block_reduce_sum(ss);
    __shared__ float s_inv;
    if (threadIdx.x == 0) s_inv = rsqrtf(ss / static_cast<float>(n) + eps);
    __syncthreads();
    const float inv = s_inv;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        out[i] = branch[i] * inv * folded_post_norm[i] + residual[i] * resid_scale[i];
    }
}

// 6. In-place ReLU^2 activation
__global__ void k_relu2_inplace_f32(float* __restrict__ x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = x[i] > 0.0f ? x[i] : 0.0f;
        x[i] = v * v;
    }
}

// 7. Per-expert (or shared expert) output RMSNorm + weighted accumulate:
//    acc[i] += weight * (RMSNorm(src, eps)[i] * norm_scale[i])
__global__ void k_expert_norm_accum_f32(const float* __restrict__ src,
                                        const float* __restrict__ norm_scale,
                                        float* __restrict__ acc,
                                        int n, float eps, float weight, int use_norm) {
    float inv = 1.0f;
    if (use_norm) {
        float ss = 0.0f;
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const float v = src[i];
            ss += v * v;
        }
        ss = block_reduce_sum(ss);
        __shared__ float s_inv;
        if (threadIdx.x == 0) s_inv = rsqrtf(ss / static_cast<float>(n) + eps);
        __syncthreads();
        inv = s_inv;
    }
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float val = use_norm ? (src[i] * inv * norm_scale[i]) : src[i];
        acc[i] += weight * val;
    }
}

// 8. Warp-reduced BF16 GEMV: y[rows] = W_bf16[rows, cols] * x[cols] (optional accumulate)
// Grid: ((rows + 3) / 4), Block: 128 (4 warps per block, 1 row per warp).
__global__ void k_bf16_gemv_f32(const uint16_t* __restrict__ w,
                                const float* __restrict__ x,
                                float* __restrict__ y,
                                int rows, int cols, int accum) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_in_blk;
    if (row >= rows) return;

    const __nv_bfloat16* wr = reinterpret_cast<const __nv_bfloat16*>(w) + static_cast<size_t>(row) * cols;
    float sum = 0.0f;
    int c = lane * 2;
    for (; c + 1 < cols; c += 64) {
        const __nv_bfloat162 wb = *reinterpret_cast<const __nv_bfloat162*>(wr + c);
        const float2 wf = __bfloat1622float2(wb);
        const float2 xf = *reinterpret_cast<const float2*>(x + c);
        sum += wf.x * xf.x + wf.y * xf.y;
    }
    for (int r = lane; r < cols; r += 32) {
        if (r >= (cols & ~1)) {
            sum += __bfloat162float(wr[r]) * x[r];
        }
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        if (accum) y[row] += sum;
        else       y[row]  = sum;
    }
}

// 9. Warp-reduced OCP MXFP4 (E2M1 + UE8M0 block-32) GEMV:
//    packed: [rows, cols/2] U8, scales: [rows, cols/32] U8, x: [cols] F32 -> y[rows] F32
// Grid: ((rows + 3) / 4), Block: 128 (4 warps per block, 1 row per warp).
__global__ void k_mxfp4_gemv_f32(const uint8_t* __restrict__ packed,
                                 const uint8_t* __restrict__ scales,
                                 const float* __restrict__ x,
                                 float* __restrict__ y,
                                 int rows, int cols) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_in_blk;
    if (row >= rows) return;

    const int n_blocks = cols >> 5;  // cols / 32
    const uint8_t* p_row = packed + static_cast<size_t>(row) * (cols >> 1);
    const uint8_t* s_row = scales + static_cast<size_t>(row) * n_blocks;

    float sum = 0.0f;
    for (int b = lane; b < n_blocks; b += 32) {
        const float sc = d_ue8m0(s_row[b]);
        const uint8_t* pb = p_row + (b << 4);
        const float* xb = x + (b << 5);
        float bsum = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint8_t byte = pb[i];
            bsum += d_e2m1(byte & 0x0FU) * xb[2 * i]
                  + d_e2m1((byte >> 4) & 0x0FU) * xb[2 * i + 1];
        }
        sum += sc * bsum;
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) y[row] = sum;
}

}  // namespace strata::ergo::cuda
