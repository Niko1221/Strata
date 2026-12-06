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

// 4b. Two-pass GQA decode attention for long contexts. The single-kernel version above does one block
// reduction and one barrier per context token, so its time grows with a large constant per token.
// Pass 1: scores[h, t] = <q_h, k_t> / sqrt(head_dim). One thread per (token, Q head).
// Grid: (ceil(n_ctx / blockDim.x), n_heads). `scores` holds n_heads * n_ctx floats.
__global__ void k_gqa_attn_scores_f32(const float* __restrict__ q,
                                      const void* __restrict__ k_cache,
                                      const float* __restrict__ k_scales,
                                      float* __restrict__ scores,
                                      int n_kv_heads, int kv_groups, int head_dim,
                                      int start_pos, int n_ctx, int kv_cap,
                                      int is_swa, int is_fp8) {
    __shared__ float s_q[256];
    __shared__ float s_fp8[256];
    const int h = blockIdx.y;
    const int kvh = h / kv_groups;
    const int kv_dim = n_kv_heads * head_dim;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) s_q[i] = q[h * head_dim + i];
    if (is_fp8) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) {
            s_fp8[i] = __half2float(__nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(i), __NV_E4M3));
        }
    }
    __syncthreads();

    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_ctx) return;
    const int p_abs = start_pos + t;
    const int slot = is_swa ? (p_abs % kv_cap) : p_abs;
    const size_t base = static_cast<size_t>(slot) * kv_dim + static_cast<size_t>(kvh) * head_dim;
    float dot = 0.0f;
    if (is_fp8) {
        const uint8_t* kc = static_cast<const uint8_t*>(k_cache) + base;
        for (int d = 0; d < head_dim; ++d) dot += s_q[d] * s_fp8[kc[d]];
        dot *= k_scales[static_cast<size_t>(slot) * n_kv_heads + kvh];
    } else {
        const __half* kc = static_cast<const __half*>(k_cache) + base;
        for (int d = 0; d < head_dim; ++d) dot += s_q[d] * __half2float(kc[d]);
    }
    scores[static_cast<size_t>(h) * n_ctx + t] = dot * rsqrtf(static_cast<float>(head_dim));
}

// Pass 2: maxv[h] = max_t scores[h, t]. Grid: (n_heads).
__global__ void k_gqa_attn_max_f32(const float* __restrict__ scores, float* __restrict__ maxv, int n_ctx) {
    __shared__ float s_red[32];
    const int h = blockIdx.x;
    const float* sc = scores + static_cast<size_t>(h) * n_ctx;
    float m = -1e30f;
    for (int t = threadIdx.x; t < n_ctx; t += blockDim.x) m = fmaxf(m, sc[t]);
    for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_down_sync(0xFFFFFFFFu, m, off));
    if ((threadIdx.x & 31) == 0) s_red[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x == 0) {
        float mm = -1e30f;
        const int nwarps = (blockDim.x + 31) >> 5;
        for (int w = 0; w < nwarps; ++w) mm = fmaxf(mm, s_red[w]);
        maxv[h] = mm;
    }
}

// Pass 3: partial softmax sums over one chunk of tokens. Grid: (n_chunks, n_heads), one thread per output
// dimension (blockDim.x >= head_dim). part_acc: [n_heads, n_chunks, head_dim], part_l: [n_heads, n_chunks].
__global__ void k_gqa_attn_mix_part_f32(const float* __restrict__ scores,
                                        const float* __restrict__ maxv,
                                        const void* __restrict__ v_cache,
                                        const float* __restrict__ v_scales,
                                        float* __restrict__ part_acc,
                                        float* __restrict__ part_l,
                                        int n_kv_heads, int kv_groups, int head_dim,
                                        int start_pos, int n_ctx, int kv_cap,
                                        int is_swa, int is_fp8, int chunk, int n_chunks) {
    __shared__ float s_fp8[256];
    const int ch = blockIdx.x;
    const int h = blockIdx.y;
    const int kvh = h / kv_groups;
    const int kv_dim = n_kv_heads * head_dim;
    const float* sc = scores + static_cast<size_t>(h) * n_ctx;
    if (is_fp8) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) {
            s_fp8[i] = __half2float(__nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(i), __NV_E4M3));
        }
        __syncthreads();
    }
    const int d = threadIdx.x;
    if (d >= head_dim) return;
    const float mx = maxv[h];
    const int t0 = ch * chunk;
    const int t1 = min(n_ctx, t0 + chunk);
    float l = 0.0f;
    float acc = 0.0f;
    for (int t = t0; t < t1; ++t) {
        const int p_abs = start_pos + t;
        const int slot = is_swa ? (p_abs % kv_cap) : p_abs;
        const size_t idx = static_cast<size_t>(slot) * kv_dim + static_cast<size_t>(kvh) * head_dim + d;
        const float w = expf(sc[t] - mx);
        float vd;
        if (is_fp8) {
            vd = s_fp8[static_cast<const uint8_t*>(v_cache)[idx]] * v_scales[static_cast<size_t>(slot) * n_kv_heads + kvh];
        } else {
            vd = __half2float(static_cast<const __half*>(v_cache)[idx]);
        }
        acc += w * vd;
        l += w;
    }
    part_acc[(static_cast<size_t>(h) * n_chunks + ch) * head_dim + d] = acc;
    if (d == 0) part_l[static_cast<size_t>(h) * n_chunks + ch] = l;
}

// Pass 4: add the chunks in order and normalise. Grid: (n_heads), blockDim.x >= head_dim.
__global__ void k_gqa_attn_reduce_f32(const float* __restrict__ part_acc,
                                      const float* __restrict__ part_l,
                                      float* __restrict__ out,
                                      int head_dim, int n_chunks) {
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    if (d >= head_dim) return;
    float acc = 0.0f;
    float l = 0.0f;
    for (int ch = 0; ch < n_chunks; ++ch) {
        acc += part_acc[(static_cast<size_t>(h) * n_chunks + ch) * head_dim + d];
        l   += part_l[static_cast<size_t>(h) * n_chunks + ch];
    }
    out[h * head_dim + d] = (l > 0.0f) ? (acc / l) : 0.0f;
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

// 8b. Warp-reduced int8 GEMV with one scale per row: y[rows] = scale[row] * (W_i8[rows, cols] * x[cols]).
// Used for trunk matrices that were quantised to 8 bits at load time (--trunk-dtype int8).
// Grid: ((rows + 3) / 4), Block: 128 (4 warps per block, 1 row per warp).
__global__ void k_i8_gemv_f32(const int8_t* __restrict__ w,
                              const float* __restrict__ scale,
                              const float* __restrict__ x,
                              float* __restrict__ y,
                              int rows, int cols, int accum) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_in_blk;
    if (row >= rows) return;

    const int8_t* wr = w + static_cast<size_t>(row) * cols;
    float sum = 0.0f;
    if ((cols & 3) == 0) {
        // Rows start on a 4-byte boundary: 4 weights per load.
        for (int c = lane * 4; c + 3 < cols; c += 128) {
            const uint32_t v = *reinterpret_cast<const uint32_t*>(wr + c);
            const float4 xf = *reinterpret_cast<const float4*>(x + c);
            sum += static_cast<float>(static_cast<int8_t>(v & 0xFFu)) * xf.x
                 + static_cast<float>(static_cast<int8_t>((v >> 8) & 0xFFu)) * xf.y
                 + static_cast<float>(static_cast<int8_t>((v >> 16) & 0xFFu)) * xf.z
                 + static_cast<float>(static_cast<int8_t>(v >> 24)) * xf.w;
        }
    } else {
        for (int c = lane; c < cols; c += 32) sum += static_cast<float>(wr[c]) * x[c];
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        const float r = sum * scale[row];
        if (accum) y[row] += r;
        else       y[row]  = r;
    }
}

// E2M1 nibble -> twice its value (so that it is a small integer): 0,1,2,3,4,6,8,12 with bit 3 as the sign.
// The table sits in one register constant, so decoding needs no memory load.
__device__ __forceinline__ float d_e2m1_x2(uint32_t nibble) {
    const int mag = static_cast<int>((0xC8643210u >> ((nibble & 7u) << 2)) & 15u);
    return static_cast<float>((nibble & 8u) ? -mag : mag);
}

// 9. Warp-reduced OCP MXFP4 (E2M1 + UE8M0 block-32) GEMV:
//    packed: [rows, cols/2] U8, scales: [rows, cols/32] U8, x: [cols] F32 -> y[rows] F32
// Grid: ((rows + 3) / 4), Block: 128 (4 warps per block, 1 row per warp).
// One lane takes one 32-column block per step: two 8-byte loads for the 32 nibbles and eight 16-byte
// loads for x. `packed` must be 8-byte aligned, `x` 16-byte aligned, and cols a multiple of 32.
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
        const float sc = 0.5f * d_ue8m0(s_row[b]);
        const uint64_t* pw = reinterpret_cast<const uint64_t*>(p_row + (b << 4));
        const float4* xb = reinterpret_cast<const float4*>(x + (b << 5));
        float bsum = 0.0f;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint64_t w = pw[h];  // nibble j of the little-endian word is column 16*h + j
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t n = static_cast<uint32_t>(w >> (16 * q)) & 0xFFFFu;
                const float4 xv = xb[h * 4 + q];
                bsum += d_e2m1_x2(n & 15u) * xv.x + d_e2m1_x2((n >> 4) & 15u) * xv.y;
                bsum += d_e2m1_x2((n >> 8) & 15u) * xv.z + d_e2m1_x2(n >> 12) * xv.w;
            }
        }
        sum += sc * bsum;
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) y[row] = sum;
}

}  // namespace strata::ergo::cuda
