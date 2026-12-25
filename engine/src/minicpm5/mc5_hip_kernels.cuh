// mc5_hip_kernels.cuh — Batched prefill, M=1..8 multi-row verify, FlashAttention,
// RDNA4 WMMA grouped MoE, LoRA, and DSpark HIP kernels for strata-minicpm5.
// Included by mc5_hip.cu inside #ifdef MC5_ENABLE_HIP.
#pragma once

#include "strata/kernels/hip_unsloth_wmma.hpp"

namespace strata::mc5 {

namespace hip_k {

using namespace strata::kernels::hip_unsloth;

// ============================================================================
// Device helpers shared across batched / M8 / DSpark kernels
// ============================================================================

__device__ __forceinline__ float d_wsum32(float v) {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__) || \
    defined(__gfx1200__) || defined(__gfx1201__)
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
    return v;
#else
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor(v, offset, 32);
    }
    return v;
#endif
}

__device__ __forceinline__ uint16_t d_ld_u16(const uint8_t* p) {
    uint16_t v;
    __builtin_memcpy(&v, p, 2);
    return v;
}

__device__ __forceinline__ uint32_t d_ld_u32_a2(const uint8_t* p) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    uint32_t v;
    __builtin_memcpy(&v, p, 4);
    return v;
#else
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    return static_cast<uint32_t>(__ldg(h)) | (static_cast<uint32_t>(__ldg(h + 1)) << 16);
#endif
}

__device__ __forceinline__ float d_ld_f16_f32(const uint8_t* p) {
    __half h;
    __builtin_memcpy(&h, p, 2);
    return __half2float(h);
}

__device__ __forceinline__ float2 d_ld_f16x2_f32(const uint8_t* p) {
    __half2 h;
    __builtin_memcpy(&h, p, 4);
    return __half22float2(h);
}

__device__ __forceinline__ float d_bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ int d_sub32_bytes(uint32_t x) {
    return static_cast<int>((x + 0x60606060u) ^ 0x80808080u);
}

__device__ __forceinline__ float d_dot_i8x4_f4(int qv, const float4& xv) {
    float s = static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>(qv))) * xv.x;
    s = fmaf(static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>(qv >> 8))), xv.y, s);
    s = fmaf(static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>(qv >> 16))), xv.z, s);
    s = fmaf(static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>(qv >> 24))), xv.w, s);
    return s;
}

__device__ __forceinline__ size_t d_row_bytes(uint32_t type, size_t n_cols) {
    switch (type) {
        case GGML_F32: return n_cols * 4;
        case GGML_F16: return n_cols * 2;
        case GGML_BF16: return n_cols * 2;
        case GGML_Q8_0: return (n_cols / 32) * 34;
        case GGML_Q4_K: return (n_cols / 256) * 144;
        case GGML_Q6_K: return (n_cols / 256) * 210;
        default: return 0;
    }
}

// ============================================================================
// Fast Dequantization to FP16 Scratch for hipblasGemmEx Prefill
// ============================================================================

__global__ void __launch_bounds__(256) f32_to_f16_kernel(
    const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
    const size_t i4 = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    if (i4 + 3 < n) {
        const float4 v = *reinterpret_cast<const float4*>(src + i4);
        const __half2 h0 = __floats2half2_rn(v.x, v.y);
        const __half2 h1 = __floats2half2_rn(v.z, v.w);
        uint2 out;
        __builtin_memcpy(&out.x, &h0, 4);
        __builtin_memcpy(&out.y, &h1, 4);
        *reinterpret_cast<uint2*>(dst + i4) = out;
    } else {
        for (size_t i = i4; i < n; ++i) dst[i] = __float2half(src[i]);
    }
}

__global__ void __launch_bounds__(256) f32_to_bf16_kernel(
    const float* __restrict__ src, uint16_t* __restrict__ dst, size_t n) {
    const size_t i4 = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    auto f2bf = [](float f) -> uint16_t {
        uint32_t u = __float_as_uint(f);
        u += 0x7FFFu + ((u >> 16) & 1u);
        return static_cast<uint16_t>(u >> 16);
    };
    if (i4 + 3 < n) {
        const float4 v = *reinterpret_cast<const float4*>(src + i4);
        const uint32_t p0 = static_cast<uint32_t>(f2bf(v.x)) | (static_cast<uint32_t>(f2bf(v.y)) << 16);
        const uint32_t p1 = static_cast<uint32_t>(f2bf(v.z)) | (static_cast<uint32_t>(f2bf(v.w)) << 16);
        *reinterpret_cast<uint2*>(dst + i4) = make_uint2(p0, p1);
    } else {
        for (size_t i = i4; i < n; ++i) dst[i] = f2bf(src[i]);
    }
}

__global__ void __launch_bounds__(256) dequant_f32_to_f16_kernel(
    const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

__global__ void __launch_bounds__(256) dequant_bf16_to_f16_kernel(
    const uint16_t* __restrict__ src, __half* __restrict__ dst, size_t n) {
    const size_t i4 = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    if (i4 + 3 < n) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(src + i4);
        const uint32_t vx = d_ld_u32_a2(p);
        const uint32_t vy = d_ld_u32_a2(p + 4);
        const __half2 h0 = __floats2half2_rn(d_bf16_to_f32(static_cast<uint16_t>(vx & 0xFFFFu)),
                                             d_bf16_to_f32(static_cast<uint16_t>(vx >> 16)));
        const __half2 h1 = __floats2half2_rn(d_bf16_to_f32(static_cast<uint16_t>(vy & 0xFFFFu)),
                                             d_bf16_to_f32(static_cast<uint16_t>(vy >> 16)));
        uint2 out;
        __builtin_memcpy(&out.x, &h0, 4);
        __builtin_memcpy(&out.y, &h1, 4);
        *reinterpret_cast<uint2*>(dst + i4) = out;
    } else {
        for (size_t i = i4; i < n; ++i) dst[i] = __float2half(d_bf16_to_f32(src[i]));
    }
}

// 1 thread per 8 elements (4 threads per 32-element Q8_0 block)
__global__ void __launch_bounds__(256) dequant_q8_0_to_f16_kernel(
    const uint8_t* __restrict__ src, __half* __restrict__ dst, size_t total_blocks) {
    const size_t gtid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t b = gtid >> 2;
    if (b >= total_blocks) return;
    const size_t q_off = (gtid & 3u) * 8u;
    const uint8_t* blk = src + b * 34u;
    const float d = d_ld_f16_f32(blk);
    const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2 + q_off);
    __half out[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = __float2half(d * static_cast<float>(qs[i]));
    *reinterpret_cast<uint4*>(dst + b * 32u + q_off) = *reinterpret_cast<const uint4*>(out);
}

// 1 warp (32 threads) per 256-element Q4_K superblock, 8 elements per thread
__global__ void __launch_bounds__(256) dequant_q4_k_to_f16_kernel(
    const uint8_t* __restrict__ src, __half* __restrict__ dst, size_t total_sb) {
    const size_t gtid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t sb = gtid >> 5;
    if (sb >= total_sb) return;
    const uint32_t lane = static_cast<uint32_t>(gtid & 31u);
    const uint32_t sub = lane >> 2;           // 0..7
    const uint32_t l_base = (lane & 3u) * 8u; // 0, 8, 16, 24

    const uint8_t* blk = src + sb * 144u;
    const float2 dm = d_ld_f16x2_f32(blk);
    const uint8_t* scales = blk + 4;
    uint8_t sc = 0, mv = 0;
    if (sub < 4u) {
        sc = scales[sub] & 63u;
        mv = scales[sub + 4u] & 63u;
    } else {
        sc = (scales[sub + 4u] & 0x0Fu) | ((scales[sub - 4u] >> 6) << 4);
        mv = (scales[sub + 4u] >> 4) | ((scales[sub] >> 6) << 4);
    }
    const float ds = dm.x * static_cast<float>(sc);
    const float dmin_s = dm.y * static_cast<float>(mv);
    const uint8_t* qp = blk + 16 + (sub >> 1) * 32u + l_base;
    const bool hi = (sub & 1u) != 0;

    __half out[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint8_t qv = hi ? (qp[i] >> 4) : (qp[i] & 0x0Fu);
        out[i] = __float2half(fmaf(ds, static_cast<float>(qv), -dmin_s));
    }
    *reinterpret_cast<uint4*>(dst + sb * 256u + sub * 32u + l_base) = *reinterpret_cast<const uint4*>(out);
}

// 1 warp (32 threads) per 256-element Q6_K superblock, 8 elements per thread
__global__ void __launch_bounds__(256) dequant_q6_k_to_f16_kernel(
    const uint8_t* __restrict__ src, __half* __restrict__ dst, size_t total_sb) {
    const size_t gtid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t sb = gtid >> 5;
    if (sb >= total_sb) return;
    const uint32_t lane = static_cast<uint32_t>(gtid & 31u);
    const uint32_t n = (lane >> 4) * 128u;    // 0 or 128
    const uint32_t qtr = (lane >> 2) & 3u;    // 0, 1, 2, 3
    const uint32_t l0 = (lane & 3u) * 8u;     // 0, 8, 16, 24

    const uint8_t* blk = src + sb * 210u;
    const float d = d_ld_f16_f32(blk + 208);
    const uint8_t* ql_n = blk + (n >> 1);
    const uint8_t* qh_n = blk + 128 + (n >> 2);
    const int8_t* sc_base = reinterpret_cast<const int8_t*>(blk + 192 + (n >> 4));

    const uint32_t is_off = (l0 >> 4) + (qtr << 1);
    const float ds = d * static_cast<float>(sc_base[is_off]);
    const uint32_t ql_off = ((qtr & 1u) ? 32u : 0u) + l0;
    const bool hi_ql = (qtr >= 2u);
    const uint32_t qh_shift = qtr * 2u;

    __half out[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint8_t qlv = hi_ql ? (ql_n[ql_off + i] >> 4) : (ql_n[ql_off + i] & 0x0Fu);
        const uint8_t qhv = (qh_n[l0 + i] >> qh_shift) & 3u;
        const int q = static_cast<int>(qlv | (qhv << 4)) - 32;
        out[i] = __float2half(ds * static_cast<float>(q));
    }
    *reinterpret_cast<uint4*>(dst + sb * 256u + n + qtr * 32u + l0) = *reinterpret_cast<const uint4*>(out);
}

// ============================================================================
// Batched Norms, RoPE+KV Store, FlashAttention, and Router Kernels
// ============================================================================

__global__ void __launch_bounds__(256) rms_norm_batch_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    int n, float eps,
    float* __restrict__ out) {
    const int m = static_cast<int>(blockIdx.x);
    const float* xm = x + static_cast<size_t>(m) * n;
    float* om = out + static_cast<size_t>(m) * n;

    __shared__ float shared[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float ss = 0.0f;

    if ((n & 3) == 0 && ((reinterpret_cast<uintptr_t>(xm) | reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(om)) & 15u) == 0) {
        const int n4 = n >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xm);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* o4 = reinterpret_cast<float4*>(om);
        for (int i = tid; i < n4; i += 256) {
            const float4 v = x4[i];
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        }
        ss = d_wsum32(ss);
        if (lane == 0) shared[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? shared[lane] : 0.0f;
            tot = d_wsum32(tot);
            if (lane == 0) shared[0] = rsqrtf(tot / static_cast<float>(n) + eps);
        }
        __syncthreads();
        const float inv = shared[0];
        for (int i = tid; i < n4; i += 256) {
            const float4 v = x4[i];
            const float4 wt = __ldg(w4 + i);
            o4[i] = make_float4(v.x * inv * wt.x, v.y * inv * wt.y, v.z * inv * wt.z, v.w * inv * wt.w);
        }
        return;
    }

    for (int i = tid; i < n; i += 256) ss += xm[i] * xm[i];
    ss = d_wsum32(ss);
    if (lane == 0) shared[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? shared[lane] : 0.0f;
        tot = d_wsum32(tot);
        if (lane == 0) shared[0] = rsqrtf(tot / static_cast<float>(n) + eps);
    }
    __syncthreads();
    const float inv = shared[0];
    for (int i = tid; i < n; i += 256) om[i] = xm[i] * inv * w[i];
}

__global__ void __launch_bounds__(256) residual_rmsnorm_batch_kernel(
    float* __restrict__ x,
    const float* __restrict__ branch,
    const float* __restrict__ w,
    int n, float eps,
    float* __restrict__ out) {
    const int m = static_cast<int>(blockIdx.x);
    float* xm = x + static_cast<size_t>(m) * n;
    const float* bm = branch + static_cast<size_t>(m) * n;
    float* om = out + static_cast<size_t>(m) * n;

    __shared__ float shared[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float ss = 0.0f;

    if ((n & 3) == 0 && ((reinterpret_cast<uintptr_t>(xm) | reinterpret_cast<uintptr_t>(bm) |
                          reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(om)) & 15u) == 0) {
        const int n4 = n >> 2;
        float4* x4 = reinterpret_cast<float4*>(xm);
        const float4* b4 = reinterpret_cast<const float4*>(bm);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* o4 = reinterpret_cast<float4*>(om);
        for (int i = tid; i < n4; i += 256) {
            const float4 xv = x4[i];
            const float4 bv = b4[i];
            const float4 u = make_float4(xv.x + bv.x, xv.y + bv.y, xv.z + bv.z, xv.w + bv.w);
            x4[i] = u;
            ss = fmaf(u.x, u.x, fmaf(u.y, u.y, fmaf(u.z, u.z, fmaf(u.w, u.w, ss))));
        }
        ss = d_wsum32(ss);
        if (lane == 0) shared[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? shared[lane] : 0.0f;
            tot = d_wsum32(tot);
            if (lane == 0) shared[0] = rsqrtf(tot / static_cast<float>(n) + eps);
        }
        __syncthreads();
        const float inv = shared[0];
        for (int i = tid; i < n4; i += 256) {
            const float4 u = x4[i];
            const float4 wt = __ldg(w4 + i);
            o4[i] = make_float4(u.x * inv * wt.x, u.y * inv * wt.y, u.z * inv * wt.z, u.w * inv * wt.w);
        }
        return;
    }

    for (int i = tid; i < n; i += 256) {
        const float u = xm[i] + bm[i];
        xm[i] = u;
        ss += u * u;
    }
    ss = d_wsum32(ss);
    if (lane == 0) shared[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? shared[lane] : 0.0f;
        tot = d_wsum32(tot);
        if (lane == 0) shared[0] = rsqrtf(tot / static_cast<float>(n) + eps);
    }
    __syncthreads();
    const float inv = shared[0];
    for (int i = tid; i < n; i += 256) om[i] = xm[i] * inv * w[i];
}

// Per-head RMSNorm (used by DSpark q_norm / k_norm): grid=(n_heads, M), block=128
__global__ void __launch_bounds__(128) head_rms_norm_batch_kernel(
    float* __restrict__ vec,
    const float* __restrict__ w,
    int n_heads, int head_dim, float eps) {
    const int h = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    float* vh = vec + (static_cast<size_t>(m) * n_heads + h) * head_dim;

    __shared__ float shared[4];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float ss = 0.0f;
    for (int i = tid; i < head_dim; i += 128) ss += vh[i] * vh[i];
    ss = d_wsum32(ss);
    if (lane == 0) shared[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 4) ? shared[lane] : 0.0f;
        tot = d_wsum32(tot);
        if (lane == 0) shared[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();
    const float inv = shared[0];
    for (int i = tid; i < head_dim; i += 128) vh[i] = vh[i] * inv * w[i];
}

// Batched Q+K RoPE + FP16 KV cache store: grid=(H + HKV, M)
__global__ void __launch_bounds__(128) rope_qk_fp16_kv_batch_kernel(
    float* __restrict__ q,
    const float* __restrict__ k_tmp,
    const float* __restrict__ v_tmp,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    const float* __restrict__ inv_freq,
    int n_head, int n_head_kv, int head_dim, int n_rot, int start_pos) {
    const int h = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    const int pos = start_pos + m;
    const int half = n_rot >> 1;
    const size_t q_stride = static_cast<size_t>(n_head) * head_dim;
    const size_t kv_stride = static_cast<size_t>(n_head_kv) * head_dim;

    if (h < n_head) {
        float* qh = q + static_cast<size_t>(m) * q_stride + static_cast<size_t>(h) * head_dim;
        for (int i = threadIdx.x; i < half; i += blockDim.x) {
            float s, c;
            __sincosf(static_cast<float>(pos) * inv_freq[i], &s, &c);
            const float v0 = qh[i];
            const float v1 = qh[i + half];
            qh[i] = v0 * c - v1 * s;
            qh[i + half] = v0 * s + v1 * c;
        }
    } else {
        const int kvh = h - n_head;
        if (kvh >= n_head_kv) return;
        const float* kt = k_tmp + static_cast<size_t>(m) * kv_stride + static_cast<size_t>(kvh) * head_dim;
        const float* vt = v_tmp + static_cast<size_t>(m) * kv_stride + static_cast<size_t>(kvh) * head_dim;
        __half* kd = k_cache + static_cast<size_t>(pos) * kv_stride + static_cast<size_t>(kvh) * head_dim;
        __half* vd = v_cache + static_cast<size_t>(pos) * kv_stride + static_cast<size_t>(kvh) * head_dim;
        for (int i = threadIdx.x; i < half; i += blockDim.x) {
            float s, c;
            __sincosf(static_cast<float>(pos) * inv_freq[i], &s, &c);
            const float v0 = kt[i];
            const float v1 = kt[i + half];
            kd[i] = __float2half(v0 * c - v1 * s);
            kd[i + half] = __float2half(v0 * s + v1 * c);
        }
        for (int i = n_rot + threadIdx.x; i < head_dim; i += blockDim.x) {
            kd[i] = __float2half(kt[i]);
        }
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
            vd[i] = __float2half(vt[i]);
        }
    }
}

// 1 Wave32 warp per (head, token): exact causal GQA + sigmoid attention gate (used for M=1..8 or HD>128).
// When gate == nullptr, skips attention gating (used by DSpark).
// When causal == false, attends up to kv_end_exclusive - 1 (used by DSpark bidirectional block).
__global__ void __launch_bounds__(32) gqa_attn_fp16_warp_batch_kernel(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const float* __restrict__ gate,
    int n_head, int n_head_kv, int head_dim, int start_pos, int kv_total_len, bool causal, float scale,
    float* __restrict__ out) {
    const int h = static_cast<int>(blockIdx.x);
    const int m_tok = static_cast<int>(blockIdx.y);
    if (h >= n_head) return;
    const int lane = threadIdx.x;
    const int kvh = h / (n_head / n_head_kv);
    const size_t q_stride = static_cast<size_t>(n_head) * head_dim;
    const size_t kv_stride = static_cast<size_t>(n_head_kv) * head_dim;
    const float* qh = q + static_cast<size_t>(m_tok) * q_stride + static_cast<size_t>(h) * head_dim;
    const float* gh = gate ? (gate + static_cast<size_t>(m_tok) * q_stride + static_cast<size_t>(h) * head_dim) : nullptr;
    float* oh = out + static_cast<size_t>(m_tok) * q_stride + static_cast<size_t>(h) * head_dim;

    float qreg[8], acc[8];
    const int n_chunks = (head_dim + 31) >> 5;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int d = lane + c * 32;
        qreg[c] = (c < n_chunks && d < head_dim) ? qh[d] : 0.0f;
        acc[c] = 0.0f;
    }

    const int max_t = causal ? (start_pos + m_tok) : (kv_total_len - 1);
    float m_val = -1e30f;
    float l_val = 0.0f;
    const __half* k_base = k_cache + static_cast<size_t>(kvh) * head_dim;
    const __half* v_base = v_cache + static_cast<size_t>(kvh) * head_dim;

    for (int t = 0; t <= max_t; ++t) {
        const __half* kt = k_base + static_cast<size_t>(t) * kv_stride;
        float dot = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c < n_chunks) {
                const int d = lane + c * 32;
                if (d < head_dim) dot = fmaf(qreg[c], __half2float(kt[d]), dot);
            }
        }
        const float s = d_wsum32(dot) * scale;
        const float m_new = fmaxf(m_val, s);
        const float alpha = (t == 0) ? 0.0f : expf(m_val - m_new);
        const float p = expf(s - m_new);
        l_val = l_val * alpha + p;
        m_val = m_new;

        const __half* vt = v_base + static_cast<size_t>(t) * kv_stride;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c < n_chunks) {
                const int d = lane + c * 32;
                if (d < head_dim) acc[c] = fmaf(p, __half2float(vt[d]), acc[c] * alpha);
            }
        }
    }

    const float inv_l = l_val > 0.0f ? (1.0f / l_val) : 0.0f;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        if (c < n_chunks) {
            const int d = lane + c * 32;
            if (d < head_dim) {
                float v = acc[c] * inv_l;
                if (gh) v *= (1.0f / (1.0f + expf(-gh[d])));
                oh[d] = v;
            }
        }
    }
}

// Split-K FlashDecoding for M=1..8 (single-token decode, verify, and DSpark):
// Grid: (n_head, M, n_split), Block: 32 (1 Wave32 warp per (head, token, kv_split))
__global__ void __launch_bounds__(32) gqa_attn_split_k_kernel(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    int n_head, int n_head_kv, int head_dim, int start_pos, int kv_total_len,
    bool causal, int n_split, float scale,
    float* __restrict__ split_ml,
    float* __restrict__ split_o) {
    const int h = static_cast<int>(blockIdx.x);
    const int m_tok = static_cast<int>(blockIdx.y);
    const int sp = static_cast<int>(blockIdx.z);
    if (h >= n_head || sp >= n_split) return;
    const int lane = threadIdx.x;
    const int kvh = h / (n_head / n_head_kv);
    const size_t q_stride = static_cast<size_t>(n_head) * head_dim;
    const size_t kv_stride = static_cast<size_t>(n_head_kv) * head_dim;
    const float* qh = q + static_cast<size_t>(m_tok) * q_stride + static_cast<size_t>(h) * head_dim;

    const int max_t = causal ? (start_pos + m_tok) : (kv_total_len - 1);
    const int total_len = max_t + 1;
    const int chunk = (total_len + n_split - 1) / n_split;
    const int t_begin = sp * chunk;
    const int t_end = min(total_len, t_begin + chunk);

    const size_t out_idx = (static_cast<size_t>(m_tok) * n_head + h) * n_split + sp;
    if (t_begin >= t_end) {
        if (lane == 0) {
            split_ml[out_idx * 2 + 0] = -1e30f;
            split_ml[out_idx * 2 + 1] = 0.0f;
        }
        return;
    }

    const __half* k_base = k_cache + static_cast<size_t>(kvh) * head_dim;
    const __half* v_base = v_cache + static_cast<size_t>(kvh) * head_dim;
    constexpr float kLog2e = 1.4426950408889634f;

    if (head_dim == 128) {
        const float4 qreg = *reinterpret_cast<const float4*>(qh + lane * 4);
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float m_val = -1e30f;
        float l_val = 0.0f;
        for (int t = t_begin; t < t_end; ++t) {
            const uint2 ku = *reinterpret_cast<const uint2*>(k_base + static_cast<size_t>(t) * kv_stride + lane * 4);
            __half2 kh0, kh1;
            __builtin_memcpy(&kh0, &ku.x, 4);
            __builtin_memcpy(&kh1, &ku.y, 4);
            const float2 kf0 = __half22float2(kh0);
            const float2 kf1 = __half22float2(kh1);
            const float dot = fmaf(qreg.x, kf0.x, fmaf(qreg.y, kf0.y, fmaf(qreg.z, kf1.x, qreg.w * kf1.y)));
            const float s = d_wsum32(dot) * scale;
            const float m_new = fmaxf(m_val, s);
            const float alpha = (t == t_begin) ? 0.0f : exp2f((m_val - m_new) * kLog2e);
            const float p = exp2f((s - m_new) * kLog2e);
            l_val = l_val * alpha + p;
            m_val = m_new;

            const uint2 vu = *reinterpret_cast<const uint2*>(v_base + static_cast<size_t>(t) * kv_stride + lane * 4);
            __half2 vh0, vh1;
            __builtin_memcpy(&vh0, &vu.x, 4);
            __builtin_memcpy(&vh1, &vu.y, 4);
            const float2 vf0 = __half22float2(vh0);
            const float2 vf1 = __half22float2(vh1);
            acc.x = fmaf(p, vf0.x, acc.x * alpha);
            acc.y = fmaf(p, vf0.y, acc.y * alpha);
            acc.z = fmaf(p, vf1.x, acc.z * alpha);
            acc.w = fmaf(p, vf1.y, acc.w * alpha);
        }
        *reinterpret_cast<float4*>(split_o + out_idx * 128 + lane * 4) = acc;
        if (lane == 0) {
            split_ml[out_idx * 2 + 0] = m_val;
            split_ml[out_idx * 2 + 1] = l_val;
        }
        return;
    }

    float qreg[8], acc[8];
    const int n_chunks = (head_dim + 31) >> 5;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int d = lane + c * 32;
        qreg[c] = (c < n_chunks && d < head_dim) ? qh[d] : 0.0f;
        acc[c] = 0.0f;
    }
    float m_val = -1e30f;
    float l_val = 0.0f;
    for (int t = t_begin; t < t_end; ++t) {
        const __half* kt = k_base + static_cast<size_t>(t) * kv_stride;
        float dot = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c < n_chunks) {
                const int d = lane + c * 32;
                if (d < head_dim) dot = fmaf(qreg[c], __half2float(kt[d]), dot);
            }
        }
        const float s = d_wsum32(dot) * scale;
        const float m_new = fmaxf(m_val, s);
        const float alpha = (t == t_begin) ? 0.0f : exp2f((m_val - m_new) * kLog2e);
        const float p = exp2f((s - m_new) * kLog2e);
        l_val = l_val * alpha + p;
        m_val = m_new;
        const __half* vt = v_base + static_cast<size_t>(t) * kv_stride;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c < n_chunks) {
                const int d = lane + c * 32;
                if (d < head_dim) acc[c] = fmaf(p, __half2float(vt[d]), acc[c] * alpha);
            }
        }
    }
    float* out_o = split_o + out_idx * head_dim;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        if (c < n_chunks) {
            const int d = lane + c * 32;
            if (d < head_dim) out_o[d] = acc[c];
        }
    }
    if (lane == 0) {
        split_ml[out_idx * 2 + 0] = m_val;
        split_ml[out_idx * 2 + 1] = l_val;
    }
}

__global__ void __launch_bounds__(32) gqa_attn_split_reduce_kernel(
    const float* __restrict__ split_ml,
    const float* __restrict__ split_o,
    const float* __restrict__ gate,
    int n_head, int head_dim, int n_split,
    float* __restrict__ out) {
    const int h = static_cast<int>(blockIdx.x);
    const int m_tok = static_cast<int>(blockIdx.y);
    if (h >= n_head) return;
    const int lane = threadIdx.x;
    const size_t q_stride = static_cast<size_t>(n_head) * head_dim;
    const float* gh = gate ? (gate + static_cast<size_t>(m_tok) * q_stride + static_cast<size_t>(h) * head_dim) : nullptr;
    float* oh = out + static_cast<size_t>(m_tok) * q_stride + static_cast<size_t>(h) * head_dim;
    const size_t base_idx = (static_cast<size_t>(m_tok) * n_head + h) * n_split;
    constexpr float kLog2e = 1.4426950408889634f;

    if (head_dim == 128) {
        float m_tot = -1e30f;
        float l_tot = 0.0f;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int sp = 0; sp < n_split; ++sp) {
            const size_t idx = base_idx + sp;
            const float l_sp = split_ml[idx * 2 + 1];
            if (l_sp <= 0.0f) continue;
            const float m_sp = split_ml[idx * 2 + 0];
            const float4 o_sp = *reinterpret_cast<const float4*>(split_o + idx * 128 + lane * 4);
            const float m_new = fmaxf(m_tot, m_sp);
            const float a = (l_tot > 0.0f) ? exp2f((m_tot - m_new) * kLog2e) : 0.0f;
            const float b = exp2f((m_sp - m_new) * kLog2e);
            acc.x = fmaf(b, o_sp.x, acc.x * a);
            acc.y = fmaf(b, o_sp.y, acc.y * a);
            acc.z = fmaf(b, o_sp.z, acc.z * a);
            acc.w = fmaf(b, o_sp.w, acc.w * a);
            l_tot = l_tot * a + l_sp * b;
            m_tot = m_new;
        }
        const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        acc.x *= inv_l; acc.y *= inv_l; acc.z *= inv_l; acc.w *= inv_l;
        if (gh) {
            const float4 g4 = *reinterpret_cast<const float4*>(gh + lane * 4);
            acc.x *= 1.0f / (1.0f + expf(-g4.x));
            acc.y *= 1.0f / (1.0f + expf(-g4.y));
            acc.z *= 1.0f / (1.0f + expf(-g4.z));
            acc.w *= 1.0f / (1.0f + expf(-g4.w));
        }
        *reinterpret_cast<float4*>(oh + lane * 4) = acc;
        return;
    }

    float acc[8];
    const int n_chunks = (head_dim + 31) >> 5;
    #pragma unroll
    for (int c = 0; c < 8; ++c) acc[c] = 0.0f;
    float m_tot = -1e30f;
    float l_tot = 0.0f;
    for (int sp = 0; sp < n_split; ++sp) {
        const size_t idx = base_idx + sp;
        const float l_sp = split_ml[idx * 2 + 1];
        if (l_sp <= 0.0f) continue;
        const float m_sp = split_ml[idx * 2 + 0];
        const float m_new = fmaxf(m_tot, m_sp);
        const float a = (l_tot > 0.0f) ? exp2f((m_tot - m_new) * kLog2e) : 0.0f;
        const float b = exp2f((m_sp - m_new) * kLog2e);
        const float* o_sp = split_o + idx * head_dim;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c < n_chunks) {
                const int d = lane + c * 32;
                if (d < head_dim) acc[c] = fmaf(b, o_sp[d], acc[c] * a);
            }
        }
        l_tot = l_tot * a + l_sp * b;
        m_tot = m_new;
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        if (c < n_chunks) {
            const int d = lane + c * 32;
            if (d < head_dim) {
                float v = acc[c] * inv_l;
                if (gh) v *= (1.0f / (1.0f + expf(-gh[d])));
                oh[d] = v;
            }
        }
    }
}

// RDNA3/RDNA4 Wave32 FP16 WMMA FlashAttention-2 causal GQA for M > 8 and HD == 128:
// Grid: (n_head, ceil(M / 64)), Block: 128 threads (4 warps x 16 query tokens/warp = 64 tokens/block), Bn = 32 KV tile.
__global__ void __launch_bounds__(128) gqa_gated_flash_prefill_wmma128_kernel(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const float* __restrict__ gate,
    int n_head, int n_head_kv, int M, int start_pos, float scale,
    float* __restrict__ out) {
#if STRATA_HIP_UNSLOTH_HAS_WMMA
    const int h = static_cast<int>(blockIdx.x);
    const int m0 = static_cast<int>(blockIdx.y) * 64;
    if (h >= n_head || m0 >= M) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;   // 0..31
    const int l16  = lane & 15;  // 0..15
    const int hi   = lane >> 4;  // 0..1
    const int k_off = wmma_k_offset(hi);
    const int kvh  = h / (n_head / n_head_kv);
    const size_t q_stride  = static_cast<size_t>(n_head) * 128u;
    const size_t kv_stride = static_cast<size_t>(n_head_kv) * 128u;
    constexpr float kLog2e = 1.4426950408889634f;

    __shared__ __align__(16) __half k_lds[32][136];
    __shared__ __align__(16) __half v_lds[128][36];
    __shared__ __align__(16) __half p_lds[4][16][36];

    // Load Q[16][128] for this warp directly into WMMA A-fragments in registers.
    WmmaWave32<_Float16>::frag_t q_frag[8];
    const int q_tok_a = m0 + warp * 16 + l16;
    if (q_tok_a < M) {
        const float* qr = q + static_cast<size_t>(q_tok_a) * q_stride + static_cast<size_t>(h) * 128u;
        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            const int d0 = kd * 16 + k_off;
            #pragma unroll
            for (int j = 0; j < WmmaWave32<_Float16>::kFragElems; ++j) {
                q_frag[kd][j] = static_cast<_Float16>(qr[d0 + j]);
            }
        }
    } else {
        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) q_frag[kd] = WmmaWave32<_Float16>::zero_frag();
    }

    f32x8_t o_acc[8];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) o_acc[dt] = {0, 0, 0, 0, 0, 0, 0, 0};

    float m_val[8];
    float l_val[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        m_val[i] = -1e30f;
        l_val[i] = 0.0f;
    }

    const int m_max_tok = min(M - 1, m0 + 63);
    const int max_kv_pos = start_pos + m_max_tok;
    const int warp_max_qpos = start_pos + min(M - 1, m0 + warp * 16 + 15);
    const int warp_min_qpos = start_pos + m0 + warp * 16;

    const __half* k_base = k_cache + static_cast<size_t>(kvh) * 128u;
    const __half* v_base = v_cache + static_cast<size_t>(kvh) * 128u;

    const int ld_row = tid >> 2;        // 0..31
    const int ld_col = (tid & 3) * 32;  // 0, 32, 64, 96

    for (int t0 = 0; t0 <= max_kv_pos; t0 += 32) {
        const int t_ld = t0 + ld_row;
        if (t_ld <= max_kv_pos) {
            const __half* kg = k_base + static_cast<size_t>(t_ld) * kv_stride + ld_col;
            const __half* vg = v_base + static_cast<size_t>(t_ld) * kv_stride + ld_col;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                *reinterpret_cast<uint4*>(&k_lds[ld_row][ld_col + u * 8]) =
                    *reinterpret_cast<const uint4*>(kg + u * 8);
                const uint4 vu = *reinterpret_cast<const uint4*>(vg + u * 8);
                __half vh[8];
                __builtin_memcpy(vh, &vu, 16);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    v_lds[ld_col + u * 8 + j][ld_row] = vh[j];
                }
            }
        } else {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                *reinterpret_cast<uint4*>(&k_lds[ld_row][ld_col + u * 8]) = make_uint4(0u, 0u, 0u, 0u);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    v_lds[ld_col + u * 8 + j][ld_row] = __float2half(0.0f);
                }
            }
        }
        hip_lds_barrier();

        if (t0 <= warp_max_qpos) {
            f32x8_t s0 = {0, 0, 0, 0, 0, 0, 0, 0};
            f32x8_t s1 = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int kd = 0; kd < 8; ++kd) {
                const auto k0 = WmmaWave32<_Float16>::load_frag(
                    reinterpret_cast<const _Float16*>(&k_lds[l16][kd * 16 + k_off]));
                const auto k1 = WmmaWave32<_Float16>::load_frag(
                    reinterpret_cast<const _Float16*>(&k_lds[16 + l16][kd * 16 + k_off]));
                s0 = WmmaWave32<_Float16>::mma(q_frag[kd], k0, s0);
                s1 = WmmaWave32<_Float16>::mma(q_frag[kd], k1, s1);
            }

            const bool full_unmasked = (t0 + 31 <= warp_min_qpos) && (m0 + warp * 16 + 15 < M);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r_loc = wmma_d_row(i, hi);
                float v0, v1;
                if (full_unmasked) {
                    v0 = s0[i] * scale;
                    v1 = s1[i] * scale;
                } else {
                    const int q_tok = m0 + warp * 16 + r_loc;
                    const int q_pos = start_pos + q_tok;
                    v0 = (q_tok < M && (t0 + l16) <= q_pos) ? (s0[i] * scale) : -1e30f;
                    v1 = (q_tok < M && (t0 + 16 + l16) <= q_pos) ? (s1[i] * scale) : -1e30f;
                }
                float rmax = fmaxf(v0, v1);
                rmax = fmaxf(rmax, __shfl_xor(rmax, 8, 16));
                rmax = fmaxf(rmax, __shfl_xor(rmax, 4, 16));
                rmax = fmaxf(rmax, __shfl_xor(rmax, 2, 16));
                rmax = fmaxf(rmax, __shfl_xor(rmax, 1, 16));

                const float m_new = fmaxf(m_val[i], rmax);
                const float alpha = (m_val[i] > -1e29f) ? exp2f((m_val[i] - m_new) * kLog2e) : 0.0f;
                const float p0 = (v0 > -1e29f) ? exp2f((v0 - m_new) * kLog2e) : 0.0f;
                const float p1 = (v1 > -1e29f) ? exp2f((v1 - m_new) * kLog2e) : 0.0f;

                float psum = p0 + p1;
                psum += __shfl_xor(psum, 8, 16);
                psum += __shfl_xor(psum, 4, 16);
                psum += __shfl_xor(psum, 2, 16);
                psum += __shfl_xor(psum, 1, 16);

                l_val[i] = l_val[i] * alpha + psum;
                m_val[i] = m_new;
                p_lds[warp][r_loc][l16]      = __float2half(p0);
                p_lds[warp][r_loc][16 + l16] = __float2half(p1);
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) o_acc[dt][i] *= alpha;
            }
#if STRATA_HIP_UNSLOTH_WMMA_GFX12
            asm volatile("s_wait_dscnt 0x0" ::: "memory");
#else
            __threadfence_block();
#endif
            const auto pf0 = WmmaWave32<_Float16>::load_frag(
                reinterpret_cast<const _Float16*>(&p_lds[warp][l16][k_off]));
            const auto pf1 = WmmaWave32<_Float16>::load_frag(
                reinterpret_cast<const _Float16*>(&p_lds[warp][l16][16 + k_off]));
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const auto vf0 = WmmaWave32<_Float16>::load_frag(
                    reinterpret_cast<const _Float16*>(&v_lds[dt * 16 + l16][k_off]));
                const auto vf1 = WmmaWave32<_Float16>::load_frag(
                    reinterpret_cast<const _Float16*>(&v_lds[dt * 16 + l16][16 + k_off]));
                o_acc[dt] = WmmaWave32<_Float16>::mma(pf0, vf0, o_acc[dt]);
                o_acc[dt] = WmmaWave32<_Float16>::mma(pf1, vf1, o_acc[dt]);
            }
        }
        hip_lds_barrier();
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r_loc = wmma_d_row(i, hi);
        const int q_tok = m0 + warp * 16 + r_loc;
        if (q_tok < M) {
            const float inv_l = (l_val[i] > 0.0f) ? (1.0f / l_val[i]) : 0.0f;
            const float* gh = gate + static_cast<size_t>(q_tok) * q_stride + static_cast<size_t>(h) * 128u;
            float* oh       = out  + static_cast<size_t>(q_tok) * q_stride + static_cast<size_t>(h) * 128u;
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const int d = dt * 16 + l16;
                oh[d] = (o_acc[dt][i] * inv_l) * (1.0f / (1.0f + expf(-gh[d])));
            }
        }
    }
#else
    (void)q; (void)k_cache; (void)v_cache; (void)gate;
    (void)n_head; (void)n_head_kv; (void)M; (void)start_pos; (void)scale; (void)out;
#endif
}

// Fast LDS-tiled FlashAttention causal GQA for M > 8 and HD <= 128:
// Grid: (n_head, ceil(M / 16)), Block: 128 threads (4 warps x 4 tokens/warp = 16 tokens/block), Bc = 32 KV tile.
__global__ void __launch_bounds__(128) gqa_gated_flash_prefill_kernel(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const float* __restrict__ gate,
    int n_head, int n_head_kv, int head_dim, int M, int start_pos, float scale,
    float* __restrict__ out) {
    const int h = static_cast<int>(blockIdx.x);
    const int m0 = static_cast<int>(blockIdx.y) * 16;
    if (h >= n_head || m0 >= M) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;  // 0..3
    const int lane = tid & 31;  // 0..31
    const int kvh = h / (n_head / n_head_kv);
    const size_t q_stride = static_cast<size_t>(n_head) * head_dim;
    const size_t kv_stride = static_cast<size_t>(n_head_kv) * head_dim;
    constexpr float kLog2e = 1.4426950408889634f;

    __shared__ __align__(16) __half k_lds[32][128 + 8];
    __shared__ __align__(16) __half v_lds[32][128 + 8];

    const int m_max_tok = min(M - 1, m0 + 15);
    const int max_kv_pos = start_pos + m_max_tok;
    const __half* k_base = k_cache + static_cast<size_t>(kvh) * head_dim;
    const __half* v_base = v_cache + static_cast<size_t>(kvh) * head_dim;

    // 128 threads load 32 rows x head_dim (4 threads/row x 32 elems/thread)
    const int ld_row = tid >> 2;         // 0..31
    const int ld_col = (tid & 3) * 32;   // 0, 32, 64, 96

    if (head_dim == 128) {
        float4 qreg[4];
        float4 acc[4];
        float m_val[4];
        float l_val[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int tok = m0 + warp * 4 + k;
            m_val[k] = -1e30f;
            l_val[k] = 0.0f;
            acc[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            qreg[k] = (tok < M)
                ? *reinterpret_cast<const float4*>(q + static_cast<size_t>(tok) * q_stride + static_cast<size_t>(h) * 128 + lane * 4)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }

        for (int t0 = 0; t0 <= max_kv_pos; t0 += 32) {
            const int t_ld = t0 + ld_row;
            if (t_ld <= max_kv_pos) {
                const __half* kg = k_base + static_cast<size_t>(t_ld) * kv_stride + ld_col;
                const __half* vg = v_base + static_cast<size_t>(t_ld) * kv_stride + ld_col;
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    *reinterpret_cast<uint4*>(&k_lds[ld_row][ld_col + u * 8]) = *reinterpret_cast<const uint4*>(kg + u * 8);
                    *reinterpret_cast<uint4*>(&v_lds[ld_row][ld_col + u * 8]) = *reinterpret_cast<const uint4*>(vg + u * 8);
                }
            }
            __syncthreads();

            const int t_lim = min(32, max_kv_pos - t0 + 1);
            for (int ti = 0; ti < t_lim; ++ti) {
                const int t_abs = t0 + ti;
                const uint2 ku = *reinterpret_cast<const uint2*>(&k_lds[ti][lane * 4]);
                const uint2 vu = *reinterpret_cast<const uint2*>(&v_lds[ti][lane * 4]);
                __half2 kh0, kh1, vh0, vh1;
                __builtin_memcpy(&kh0, &ku.x, 4);
                __builtin_memcpy(&kh1, &ku.y, 4);
                __builtin_memcpy(&vh0, &vu.x, 4);
                __builtin_memcpy(&vh1, &vu.y, 4);
                const float2 kf0 = __half22float2(kh0);
                const float2 kf1 = __half22float2(kh1);
                const float2 vf0 = __half22float2(vh0);
                const float2 vf1 = __half22float2(vh1);

                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int tok = m0 + warp * 4 + k;
                    const int q_pos = start_pos + tok;
                    if (tok < M && t_abs <= q_pos) {
                        const float dot = fmaf(qreg[k].x, kf0.x, fmaf(qreg[k].y, kf0.y, fmaf(qreg[k].z, kf1.x, qreg[k].w * kf1.y)));
                        const float s = d_wsum32(dot) * scale;
                        const float m_new = fmaxf(m_val[k], s);
                        const float alpha = (t_abs == 0) ? 0.0f : exp2f((m_val[k] - m_new) * kLog2e);
                        const float p = exp2f((s - m_new) * kLog2e);
                        l_val[k] = l_val[k] * alpha + p;
                        m_val[k] = m_new;
                        acc[k].x = fmaf(p, vf0.x, acc[k].x * alpha);
                        acc[k].y = fmaf(p, vf0.y, acc[k].y * alpha);
                        acc[k].z = fmaf(p, vf1.x, acc[k].z * alpha);
                        acc[k].w = fmaf(p, vf1.y, acc[k].w * alpha);
                    }
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int tok = m0 + warp * 4 + k;
            if (tok < M) {
                const float inv_l = l_val[k] > 0.0f ? (1.0f / l_val[k]) : 0.0f;
                const float4 g4 = *reinterpret_cast<const float4*>(gate + static_cast<size_t>(tok) * q_stride + static_cast<size_t>(h) * 128 + lane * 4);
                float4 o4;
                o4.x = (acc[k].x * inv_l) * (1.0f / (1.0f + expf(-g4.x)));
                o4.y = (acc[k].y * inv_l) * (1.0f / (1.0f + expf(-g4.y)));
                o4.z = (acc[k].z * inv_l) * (1.0f / (1.0f + expf(-g4.z)));
                o4.w = (acc[k].w * inv_l) * (1.0f / (1.0f + expf(-g4.w)));
                *reinterpret_cast<float4*>(out + static_cast<size_t>(tok) * q_stride + static_cast<size_t>(h) * 128 + lane * 4) = o4;
            }
        }
        return;
    }

    // General HD < 128 path
    float qreg[4][4];
    float acc[4][4];
    float m_val[4];
    float l_val[4];
    const int n_chunks = (head_dim + 31) >> 5;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int tok = m0 + warp * 4 + k;
        m_val[k] = -1e30f;
        l_val[k] = 0.0f;
        const float* qh = (tok < M) ? (q + static_cast<size_t>(tok) * q_stride + static_cast<size_t>(h) * head_dim) : nullptr;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int d = lane + c * 32;
            qreg[k][c] = (qh && c < n_chunks && d < head_dim) ? qh[d] : 0.0f;
            acc[k][c] = 0.0f;
        }
    }

    for (int t0 = 0; t0 <= max_kv_pos; t0 += 32) {
        const int t_ld = t0 + ld_row;
        if (t_ld <= max_kv_pos) {
            const __half* kg = k_base + static_cast<size_t>(t_ld) * kv_stride;
            const __half* vg = v_base + static_cast<size_t>(t_ld) * kv_stride;
            for (int i = 0; i < 32; ++i) {
                const int d = ld_col + i;
                if (d < head_dim) {
                    k_lds[ld_row][d] = kg[d];
                    v_lds[ld_row][d] = vg[d];
                }
            }
        }
        __syncthreads();

        const int t_lim = min(32, max_kv_pos - t0 + 1);
        for (int ti = 0; ti < t_lim; ++ti) {
            const int t_abs = t0 + ti;
            float k_val[4], v_val[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int d = lane + c * 32;
                k_val[c] = (c < n_chunks && d < head_dim) ? __half2float(k_lds[ti][d]) : 0.0f;
                v_val[c] = (c < n_chunks && d < head_dim) ? __half2float(v_lds[ti][d]) : 0.0f;
            }
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int tok = m0 + warp * 4 + k;
                const int q_pos = start_pos + tok;
                if (tok < M && t_abs <= q_pos) {
                    float dot = 0.0f;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) dot = fmaf(qreg[k][c], k_val[c], dot);
                    const float s = d_wsum32(dot) * scale;
                    const float m_new = fmaxf(m_val[k], s);
                    const float alpha = (t_abs == 0) ? 0.0f : exp2f((m_val[k] - m_new) * kLog2e);
                    const float p = exp2f((s - m_new) * kLog2e);
                    l_val[k] = l_val[k] * alpha + p;
                    m_val[k] = m_new;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) acc[k][c] = fmaf(p, v_val[c], acc[k][c] * alpha);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int tok = m0 + warp * 4 + k;
        if (tok < M) {
            const float inv_l = l_val[k] > 0.0f ? (1.0f / l_val[k]) : 0.0f;
            const float* gh = gate + static_cast<size_t>(tok) * q_stride + static_cast<size_t>(h) * head_dim;
            float* oh = out + static_cast<size_t>(tok) * q_stride + static_cast<size_t>(h) * head_dim;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c < n_chunks) {
                    const int d = lane + c * 32;
                    if (d < head_dim) oh[d] = (acc[k][c] * inv_l) * (1.0f / (1.0f + expf(-gh[d])));
                }
            }
        }
    }
}

__global__ void __launch_bounds__(32) minicpm5_router_topk_batch_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int n_expert, int top_k,
    float scale, bool normalize,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_w) {
    const int m = static_cast<int>(blockIdx.x);
    const int lane = threadIdx.x & 31;
    const float* lm = logits + static_cast<size_t>(m) * n_expert;
    int32_t* im = out_ids + static_cast<size_t>(m) * top_k;
    float* wm = out_w + static_cast<size_t>(m) * top_k;

    __shared__ float s_p[1024];
    __shared__ float s_sel[1024];

    for (int e = lane; e < n_expert; e += 32) {
        const float p = 1.0f / (1.0f + expf(-lm[e]));
        s_p[e] = p;
        s_sel[e] = p + (bias ? bias[e] : 0.0f);
    }
    __syncthreads();

    for (int r = 0; r < top_k; ++r) {
        float best_s = -1e38f;
        int best_e = n_expert;
        for (int e = lane; e < n_expert; e += 32) {
            const float sc = s_sel[e];
            if (sc > best_s || (sc == best_s && e < best_e)) {
                best_s = sc;
                best_e = e;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float os = __shfl_xor(best_s, off, 32);
            const int oe = __shfl_xor(best_e, off, 32);
            if (os > best_s || (os == best_s && oe < best_e)) {
                best_s = os;
                best_e = oe;
            }
        }
        if (lane == 0) {
            im[r] = best_e;
            s_sel[best_e] = -1e38f;
        }
        __syncthreads();
    }

    if (lane == 0) {
        float sum = 0.0f;
        for (int r = 0; r < top_k; ++r) {
            const float v = s_p[im[r]];
            wm[r] = v;
            sum += v;
        }
        if (normalize) {
            const float denom = fmaxf(sum, 6.103515625e-5f);
            for (int r = 0; r < top_k; ++r) wm[r] /= denom;
        }
        if (scale != 0.0f && scale != 1.0f) {
            for (int r = 0; r < top_k; ++r) wm[r] *= scale;
        }
    }
}

__global__ void __launch_bounds__(256) copy_tap_batch_kernel(
    const float* __restrict__ x_batch,
    float* __restrict__ taps_out,
    int M, int N, int n_taps, int tap_slot) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const float* src = x_batch + static_cast<size_t>(m) * N;
    float* dst = taps_out + (static_cast<size_t>(m) * n_taps + tap_slot) * N;
    for (int i = threadIdx.x; i < N; i += 256) dst[i] = src[i];
}

// ============================================================================
// M = 1..8 Fused Multi-Row Quantized GEMM & Grouped MoE Verify Kernels
// ============================================================================

template <uint32_t QT, int M_MAX>
__device__ __forceinline__ void warp_dot_m_qt(
    const uint8_t* __restrict__ wr, int n_cols,
    const float* __restrict__ X, int X_stride, int M,
    int lane, float (&acc)[M_MAX]) {
    if constexpr (QT == GGML_Q4_K) {
        const int nsb = n_cols >> 8;
        const int sbl = lane >> 3;
        const int hf  = (lane >> 2) & 1;
        const int g   = lane & 3;
        const uint32_t sh = static_cast<uint32_t>(g & 1) * 16u;
        const bool hi = (g >= 2);
        const int x_off = (g << 4) + (hf << 2);

        for (int sb0 = 0; sb0 < nsb; sb0 += 4) {
            const int sb = sb0 + sbl;
            if (sb < nsb) {
                const uint8_t* p = wr + static_cast<size_t>(144u) * sb;
                const uint4 hdr = *reinterpret_cast<const uint4*>(p);
                const uint4 qv  = *reinterpret_cast<const uint4*>(p + 16 + 32 * g + 16 * hf);
                const float2 dm = d_ld_f16x2_f32(p);
                const uint32_t a0 = hdr.y >> sh, a1 = hdr.z >> sh, a2 = hdr.w >> sh;
                const uint32_t scp = hi ? ((a2 & 0x0F0Fu) | (((a0 >> 6) & 0x0303u) << 4)) : (a0 & 0x3F3Fu);
                const uint32_t mnp = hi ? (((a2 >> 4) & 0x0F0Fu) | (((a1 >> 6) & 0x0303u) << 4)) : (a1 & 0x3F3Fu);
                const float dsc0 = dm.x * static_cast<float>(scp & 0xFFu);
                const float dsc1 = dm.x * static_cast<float>((scp >> 8) & 0xFFu);
                const float mm0  = dm.y * static_cast<float>(mnp & 0xFFu);
                const float mm1  = dm.y * static_cast<float>((mnp >> 8) & 0xFFu);

                // Pre-decode nibbles once in registers, then dot across all M activation vectors!
                const float q0x = static_cast<float>(qv.x & 0x0Fu), q0y = static_cast<float>((qv.x >> 8) & 0x0Fu),
                            q0z = static_cast<float>((qv.x >> 16) & 0x0Fu), q0w = static_cast<float>((qv.x >> 24) & 0x0Fu);
                const float q1x = static_cast<float>((qv.x >> 4) & 0x0Fu), q1y = static_cast<float>((qv.x >> 12) & 0x0Fu),
                            q1z = static_cast<float>((qv.x >> 20) & 0x0Fu), q1w = static_cast<float>((qv.x >> 28) & 0x0Fu);
                const float q2x = static_cast<float>(qv.y & 0x0Fu), q2y = static_cast<float>((qv.y >> 8) & 0x0Fu),
                            q2z = static_cast<float>((qv.y >> 16) & 0x0Fu), q2w = static_cast<float>((qv.y >> 24) & 0x0Fu);
                const float q3x = static_cast<float>((qv.y >> 4) & 0x0Fu), q3y = static_cast<float>((qv.y >> 12) & 0x0Fu),
                            q3z = static_cast<float>((qv.y >> 20) & 0x0Fu), q3w = static_cast<float>((qv.y >> 28) & 0x0Fu);
                const float q4x = static_cast<float>(qv.z & 0x0Fu), q4y = static_cast<float>((qv.z >> 8) & 0x0Fu),
                            q4z = static_cast<float>((qv.z >> 16) & 0x0Fu), q4w = static_cast<float>((qv.z >> 24) & 0x0Fu);
                const float q5x = static_cast<float>((qv.z >> 4) & 0x0Fu), q5y = static_cast<float>((qv.z >> 12) & 0x0Fu),
                            q5z = static_cast<float>((qv.z >> 20) & 0x0Fu), q5w = static_cast<float>((qv.z >> 28) & 0x0Fu);
                const float q6x = static_cast<float>(qv.w & 0x0Fu), q6y = static_cast<float>((qv.w >> 8) & 0x0Fu),
                            q6z = static_cast<float>((qv.w >> 16) & 0x0Fu), q6w = static_cast<float>((qv.w >> 24) & 0x0Fu);
                const float q7x = static_cast<float>((qv.w >> 4) & 0x0Fu), q7y = static_cast<float>((qv.w >> 12) & 0x0Fu),
                            q7z = static_cast<float>((qv.w >> 20) & 0x0Fu), q7w = static_cast<float>((qv.w >> 28) & 0x0Fu);

                const int xb0 = (sb << 6) + x_off;
                const int xb1 = xb0 + 8;
                #pragma unroll
                for (int m = 0; m < M_MAX; ++m) {
                    if (m < M) {
                        const float4* x4 = reinterpret_cast<const float4*>(X + static_cast<size_t>(m) * X_stride);
                        const float4 x00 = __ldg(x4 + xb0 + 0), x01 = __ldg(x4 + xb0 + 1);
                        const float4 x02 = __ldg(x4 + xb0 + 2), x03 = __ldg(x4 + xb0 + 3);
                        const float4 x10 = __ldg(x4 + xb1 + 0), x11 = __ldg(x4 + xb1 + 1);
                        const float4 x12 = __ldg(x4 + xb1 + 2), x13 = __ldg(x4 + xb1 + 3);
                        const float sx0 = ((x00.x + x00.y) + (x00.z + x00.w)) + ((x01.x + x01.y) + (x01.z + x01.w)) +
                                          ((x02.x + x02.y) + (x02.z + x02.w)) + ((x03.x + x03.y) + (x03.z + x03.w));
                        const float sx1 = ((x10.x + x10.y) + (x10.z + x10.w)) + ((x11.x + x11.y) + (x11.z + x11.w)) +
                                          ((x12.x + x12.y) + (x12.z + x12.w)) + ((x13.x + x13.y) + (x13.z + x13.w));
                        float s0 = q0x * x00.x + q0y * x00.y + q0z * x00.z + q0w * x00.w;
                        s0 = fmaf(q2x, x01.x, fmaf(q2y, x01.y, fmaf(q2z, x01.z, fmaf(q2w, x01.w, s0))));
                        s0 = fmaf(q4x, x02.x, fmaf(q4y, x02.y, fmaf(q4z, x02.z, fmaf(q4w, x02.w, s0))));
                        s0 = fmaf(q6x, x03.x, fmaf(q6y, x03.y, fmaf(q6z, x03.z, fmaf(q6w, x03.w, s0))));
                        float s1 = q1x * x10.x + q1y * x10.y + q1z * x10.z + q1w * x10.w;
                        s1 = fmaf(q3x, x11.x, fmaf(q3y, x11.y, fmaf(q3z, x11.z, fmaf(q3w, x11.w, s1))));
                        s1 = fmaf(q5x, x12.x, fmaf(q5y, x12.y, fmaf(q5z, x12.z, fmaf(q5w, x12.w, s1))));
                        s1 = fmaf(q7x, x13.x, fmaf(q7y, x13.y, fmaf(q7z, x13.z, fmaf(q7w, x13.w, s1))));
                        acc[m] = fmaf(dsc0, s0, fmaf(-mm0, sx0, acc[m]));
                        acc[m] = fmaf(dsc1, s1, fmaf(-mm1, sx1, acc[m]));
                    }
                }
            }
        }
    } else if constexpr (QT == GGML_Q6_K) {
        const int nsb = n_cols >> 8;
        const int h   = lane >> 4;
        const int u   = lane & 15;
        const int n   = u >> 3;
        const int up  = u & 7;
        const int sub = up >> 2;
        for (int sb0 = 0; sb0 < nsb; sb0 += 2) {
            const int sb = sb0 + h;
            if (sb < nsb) {
                const uint8_t* p = wr + static_cast<size_t>(210u) * sb;
                const uint32_t qla = d_ld_u32_a2(p + 64 * n + 4 * up);
                const uint32_t qlb = d_ld_u32_a2(p + 64 * n + 32 + 4 * up);
                const uint32_t qh  = d_ld_u32_a2(p + 128 + 32 * n + 4 * up);
                const float d = d_ld_f16_f32(p + 208);

                const int qv0 = d_sub32_bytes((qla & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4));
                const int qv1 = d_sub32_bytes((qlb & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4));
                const int qv2 = d_sub32_bytes(((qla >> 4) & 0x0F0F0F0Fu) | (((qh >> 4) & 0x03030303u) << 4));
                const int qv3 = d_sub32_bytes(((qlb >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4));

                const uint8_t* scp = p + 192 + 8 * n + sub;
                const float ds0 = d * static_cast<float>(static_cast<int8_t>(scp[0]));
                const float ds1 = d * static_cast<float>(static_cast<int8_t>(scp[2]));
                const float ds2 = d * static_cast<float>(static_cast<int8_t>(scp[4]));
                const float ds3 = d * static_cast<float>(static_cast<int8_t>(scp[6]));
                const int xb = (sb << 6) + (n << 5) + up;

                auto dec_w4 = [](int qv, float ds) -> float4 {
                    return make_float4(
                        ds * static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>(qv))),
                        ds * static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>(qv >> 8))),
                        ds * static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>(qv >> 16))),
                        ds * static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>(qv >> 24))));
                };
                const float4 wf0 = dec_w4(qv0, ds0);
                const float4 wf1 = dec_w4(qv1, ds1);
                const float4 wf2 = dec_w4(qv2, ds2);
                const float4 wf3 = dec_w4(qv3, ds3);

                #pragma unroll
                for (int m = 0; m < M_MAX; ++m) {
                    if (m < M) {
                        const float4* x4 = reinterpret_cast<const float4*>(X + static_cast<size_t>(m) * X_stride);
                        const float4 x0 = __ldg(x4 + xb + 0);
                        const float4 x1 = __ldg(x4 + xb + 8);
                        const float4 x2 = __ldg(x4 + xb + 16);
                        const float4 x3 = __ldg(x4 + xb + 24);
                        float bsum = fmaf(wf0.x, x0.x, fmaf(wf0.y, x0.y, fmaf(wf0.z, x0.z, wf0.w * x0.w)));
                        bsum = fmaf(wf1.x, x1.x, fmaf(wf1.y, x1.y, fmaf(wf1.z, x1.z, fmaf(wf1.w, x1.w, bsum))));
                        bsum = fmaf(wf2.x, x2.x, fmaf(wf2.y, x2.y, fmaf(wf2.z, x2.z, fmaf(wf2.w, x2.w, bsum))));
                        bsum = fmaf(wf3.x, x3.x, fmaf(wf3.y, x3.y, fmaf(wf3.z, x3.z, fmaf(wf3.w, x3.w, bsum))));
                        acc[m] += bsum;
                    }
                }
            }
        }
    } else if constexpr (QT == GGML_Q8_0) {
        const int nb = n_cols >> 5;
        const int bl = lane >> 1;
        const int hf = lane & 1;
        for (int b0 = 0; b0 < nb; b0 += 16) {
            const int b = b0 + bl;
            if (b < nb) {
                const uint8_t* p = wr + static_cast<size_t>(34u) * b;
                const float d = d_ld_f16_f32(p);
                const uint8_t* q = p + 2 + 16 * hf;
                const uint32_t w0 = d_ld_u32_a2(q + 0);
                const uint32_t w1 = d_ld_u32_a2(q + 4);
                const uint32_t w2 = d_ld_u32_a2(q + 8);
                const uint32_t w3 = d_ld_u32_a2(q + 12);
                auto dec_i8x4 = [](uint32_t qv, float ds) -> float4 {
                    return make_float4(
                        ds * static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>(qv))),
                        ds * static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>(qv >> 8))),
                        ds * static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>(qv >> 16))),
                        ds * static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>(qv >> 24))));
                };
                const float4 wf0 = dec_i8x4(w0, d);
                const float4 wf1 = dec_i8x4(w1, d);
                const float4 wf2 = dec_i8x4(w2, d);
                const float4 wf3 = dec_i8x4(w3, d);
                const int x4_base = (b << 3) + (hf << 2);
                #pragma unroll
                for (int m = 0; m < M_MAX; ++m) {
                    if (m < M) {
                        const float4* x4 = reinterpret_cast<const float4*>(X + static_cast<size_t>(m) * X_stride);
                        const float4 x0 = __ldg(x4 + x4_base + 0);
                        const float4 x1 = __ldg(x4 + x4_base + 1);
                        const float4 x2 = __ldg(x4 + x4_base + 2);
                        const float4 x3 = __ldg(x4 + x4_base + 3);
                        float bsum = fmaf(wf0.x, x0.x, fmaf(wf0.y, x0.y, fmaf(wf0.z, x0.z, wf0.w * x0.w)));
                        bsum = fmaf(wf1.x, x1.x, fmaf(wf1.y, x1.y, fmaf(wf1.z, x1.z, fmaf(wf1.w, x1.w, bsum))));
                        bsum = fmaf(wf2.x, x2.x, fmaf(wf2.y, x2.y, fmaf(wf2.z, x2.z, fmaf(wf2.w, x2.w, bsum))));
                        bsum = fmaf(wf3.x, x3.x, fmaf(wf3.y, x3.y, fmaf(wf3.z, x3.z, fmaf(wf3.w, x3.w, bsum))));
                        acc[m] += bsum;
                    }
                }
            }
        }
    } else if constexpr (QT == GGML_F16) {
        const int n4 = n_cols >> 2;
        for (int i4 = lane; i4 < n4; i4 += 32) {
            const uint8_t* p = wr + static_cast<size_t>(i4) * 8;
            const float2 w0 = d_ld_f16x2_f32(p);
            const float2 w1 = d_ld_f16x2_f32(p + 4);
            #pragma unroll
            for (int m = 0; m < M_MAX; ++m) {
                if (m < M) {
                    const float4 xv = __ldg(reinterpret_cast<const float4*>(X + static_cast<size_t>(m) * X_stride) + i4);
                    acc[m] = fmaf(w0.x, xv.x, fmaf(w0.y, xv.y, fmaf(w1.x, xv.z, fmaf(w1.y, xv.w, acc[m]))));
                }
            }
        }
        for (int i = (n4 << 2) + lane; i < n_cols; i += 32) {
            const float wv = d_ld_f16_f32(wr + static_cast<size_t>(i) * 2);
            #pragma unroll
            for (int m = 0; m < M_MAX; ++m) {
                if (m < M) acc[m] = fmaf(wv, __ldg(X + static_cast<size_t>(m) * X_stride + i), acc[m]);
            }
        }
    } else if constexpr (QT == GGML_BF16) {
        const int n4 = n_cols >> 2;
        for (int i4 = lane; i4 < n4; i4 += 32) {
            const uint8_t* p = wr + static_cast<size_t>(i4) * 8;
            const uint32_t u0 = d_ld_u32_a2(p);
            const uint32_t u1 = d_ld_u32_a2(p + 4);
            const float w0 = d_bf16_to_f32(static_cast<uint16_t>(u0 & 0xFFFFu));
            const float w1 = d_bf16_to_f32(static_cast<uint16_t>(u0 >> 16));
            const float w2 = d_bf16_to_f32(static_cast<uint16_t>(u1 & 0xFFFFu));
            const float w3 = d_bf16_to_f32(static_cast<uint16_t>(u1 >> 16));
            #pragma unroll
            for (int m = 0; m < M_MAX; ++m) {
                if (m < M) {
                    const float4 xv = __ldg(reinterpret_cast<const float4*>(X + static_cast<size_t>(m) * X_stride) + i4);
                    acc[m] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[m]))));
                }
            }
        }
        for (int i = (n4 << 2) + lane; i < n_cols; i += 32) {
            const float wv = d_bf16_to_f32(d_ld_u16(wr + static_cast<size_t>(i) * 2));
            #pragma unroll
            for (int m = 0; m < M_MAX; ++m) {
                if (m < M) acc[m] = fmaf(wv, __ldg(X + static_cast<size_t>(m) * X_stride + i), acc[m]);
            }
        }
    } else { // GGML_F32
        const int n4 = n_cols >> 2;
        for (int i4 = lane; i4 < n4; i4 += 32) {
            const float4 wv = *reinterpret_cast<const float4*>(wr + static_cast<size_t>(i4) * 16);
            #pragma unroll
            for (int m = 0; m < M_MAX; ++m) {
                if (m < M) {
                    const float4 xv = __ldg(reinterpret_cast<const float4*>(X + static_cast<size_t>(m) * X_stride) + i4);
                    acc[m] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[m]))));
                }
            }
        }
        for (int i = (n4 << 2) + lane; i < n_cols; i += 32) {
            const float wv = reinterpret_cast<const float*>(wr)[i];
            #pragma unroll
            for (int m = 0; m < M_MAX; ++m) {
                if (m < M) acc[m] = fmaf(wv, __ldg(X + static_cast<size_t>(m) * X_stride + i), acc[m]);
            }
        }
    }
}

// Zero-LDS M <= 8 multi-row dot helper for one 256-col tile (32 lanes/superblock, 100% active lanes even for nsb=3)
template <uint32_t QT>
__device__ __forceinline__ void warp_dot_tile256_ldg(
    const uint8_t* __restrict__ wr, int sb, int M, int lane,
    const float* const* __restrict__ x_ptrs, float* __restrict__ acc) {
    if constexpr (QT == GGML_Q4_K) {
        const uint8_t* p = wr + static_cast<size_t>(144u) * sb;
        const int c = lane >> 3;         // 0..3 (pair of 32-elem subblocks)
        const int u = lane & 7;          // 0..7 (4 bytes = 4 low + 4 high nibbles)
        const uint4 hdr = *reinterpret_cast<const uint4*>(p);
        const uint32_t w = d_ld_u32_a2(p + 16 + 32 * c + 4 * u);
        const float2 dm = d_ld_f16x2_f32(p);
        const uint32_t sh = static_cast<uint32_t>(c & 1) * 16u;
        const bool hi = (c >= 2);
        const uint32_t a0 = hdr.y >> sh, a1 = hdr.z >> sh, a2 = hdr.w >> sh;
        const uint32_t scp = hi ? ((a2 & 0x0F0Fu) | (((a0 >> 6) & 0x0303u) << 4)) : (a0 & 0x3F3Fu);
        const uint32_t mnp = hi ? (((a2 >> 4) & 0x0F0Fu) | (((a1 >> 6) & 0x0303u) << 4)) : (a1 & 0x3F3Fu);
        const float dsc0 = dm.x * static_cast<float>(scp & 0xFFu);
        const float dsc1 = dm.x * static_cast<float>((scp >> 8) & 0xFFu);
        const float mm0  = dm.y * static_cast<float>(mnp & 0xFFu);
        const float mm1  = dm.y * static_cast<float>((mnp >> 8) & 0xFFu);
        const float q0x = static_cast<float>(w & 0x0Fu), q0y = static_cast<float>((w >> 8) & 0x0Fu),
                    q0z = static_cast<float>((w >> 16) & 0x0Fu), q0w = static_cast<float>((w >> 24) & 0x0Fu);
        const float q1x = static_cast<float>((w >> 4) & 0x0Fu), q1y = static_cast<float>((w >> 12) & 0x0Fu),
                    q1z = static_cast<float>((w >> 20) & 0x0Fu), q1w = static_cast<float>((w >> 28) & 0x0Fu);
        const int xb0 = (sb << 6) + (c << 4) + u;
        const int xb1 = xb0 + 8;
        for (int m = 0; m < M; ++m) {
            const float4* x4 = reinterpret_cast<const float4*>(x_ptrs[m]);
            const float4 x0 = __ldg(x4 + xb0);
            const float4 x1 = __ldg(x4 + xb1);
            const float sx0 = (x0.x + x0.y) + (x0.z + x0.w);
            const float sx1 = (x1.x + x1.y) + (x1.z + x1.w);
            const float s0 = fmaf(q0x, x0.x, fmaf(q0y, x0.y, fmaf(q0z, x0.z, q0w * x0.w)));
            const float s1 = fmaf(q1x, x1.x, fmaf(q1y, x1.y, fmaf(q1z, x1.z, q1w * x1.w)));
            acc[m] = fmaf(dsc0, s0, fmaf(-mm0, sx0, acc[m]));
            acc[m] = fmaf(dsc1, s1, fmaf(-mm1, sx1, acc[m]));
        }
    } else if constexpr (QT == GGML_Q6_K) {
        const uint8_t* p = wr + static_cast<size_t>(210u) * sb;
        const int n    = lane >> 4;          // 0 or 1
        const int q_hi = (lane >> 3) & 1;    // 0 or 1
        const int u    = lane & 7;           // 0..7 (4 elems)
        const uint32_t ql = d_ld_u32_a2(p + 64 * n + 32 * q_hi + 4 * u);
        const uint32_t qh = d_ld_u32_a2(p + 128 + 32 * n + 4 * u);
        const float d = d_ld_f16_f32(p + 208);
        const uint32_t qh_lo = (qh >> (2 * q_hi)) & 0x03030303u;
        const uint32_t qh_hi = (qh >> (4 + 2 * q_hi)) & 0x03030303u;
        const int qv0 = d_sub32_bytes((ql & 0x0F0F0F0Fu) | (qh_lo << 4));
        const int qv1 = d_sub32_bytes(((ql >> 4) & 0x0F0F0F0Fu) | (qh_hi << 4));
        const uint8_t* scp = p + 192 + 8 * n + 2 * q_hi + (u >> 2);
        const float ds0 = d * static_cast<float>(static_cast<int8_t>(scp[0]));
        const float ds1 = d * static_cast<float>(static_cast<int8_t>(scp[4]));
        const int xb0 = (sb << 6) + (n << 5) + (q_hi << 3) + u;
        const int xb1 = xb0 + 16;
        auto dec_w4 = [](int qv, float ds) -> float4 {
            return make_float4(
                ds * static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>(qv))),
                ds * static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>(qv >> 8))),
                ds * static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>(qv >> 16))),
                ds * static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>(qv >> 24))));
        };
        const float4 wf0 = dec_w4(qv0, ds0);
        const float4 wf1 = dec_w4(qv1, ds1);
        for (int m = 0; m < M; ++m) {
            const float4* x4 = reinterpret_cast<const float4*>(x_ptrs[m]);
            const float4 x0 = __ldg(x4 + xb0);
            const float4 x1 = __ldg(x4 + xb1);
            float bsum = fmaf(wf0.x, x0.x, fmaf(wf0.y, x0.y, fmaf(wf0.z, x0.z, wf0.w * x0.w)));
            bsum = fmaf(wf1.x, x1.x, fmaf(wf1.y, x1.y, fmaf(wf1.z, x1.z, fmaf(wf1.w, x1.w, bsum))));
            acc[m] += bsum;
        }
    }
}

template <uint32_t QT, int WPB = 4, int M_CAP = 8>
__global__ void __launch_bounds__(WPB * 32) matvec_m8_kernel(
    const uint8_t* __restrict__ w, int n_rows, int n_cols,
    const float* __restrict__ X, int M, float* __restrict__ Y) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = static_cast<int>(blockIdx.x) * WPB + warp_id;
    if (row >= n_rows) return;
    const uint8_t* wr = w + static_cast<size_t>(row) * d_row_bytes(QT, static_cast<size_t>(n_cols));
    float acc[M_CAP];
    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) acc[m] = 0.0f;
    warp_dot_m_qt<QT, M_CAP>(wr, n_cols, X, n_cols, M, lane, acc);
    for (int m = 0; m < M; ++m) {
        const float s = d_wsum32(acc[m]);
        if (lane == 0) Y[static_cast<size_t>(m) * n_rows + row] = s;
    }
}

// Fused Q+K+V+Gate multi-row (M <= 8) projection: 1 launch instead of 4.
template <uint32_t QT, int WPB = 4, int M_CAP = 8>
__global__ void __launch_bounds__(WPB * 32) matvec_qkvg_m8_kernel(
    const uint8_t* __restrict__ wq,
    const uint8_t* __restrict__ wk,
    const uint8_t* __restrict__ wv,
    const uint8_t* __restrict__ wg,
    int qdim, int kvdim, int n_cols,
    const float* __restrict__ X, int M,
    float* __restrict__ yq,
    float* __restrict__ yk,
    float* __restrict__ yv,
    float* __restrict__ yg) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int g_row   = static_cast<int>(blockIdx.x) * WPB + warp_id;
    const int total   = (wg ? 2 * qdim : qdim) + 2 * kvdim;
    if (g_row >= total) return;

    const uint8_t* w_base = nullptr;
    float* y_base = nullptr;
    int row = 0, out_dim = 0;
    if (g_row < qdim) {
        w_base = wq; y_base = yq; row = g_row; out_dim = qdim;
    } else if (g_row < qdim + kvdim) {
        w_base = wk; y_base = yk; row = g_row - qdim; out_dim = kvdim;
    } else if (g_row < qdim + 2 * kvdim) {
        w_base = wv; y_base = yv; row = g_row - qdim - kvdim; out_dim = kvdim;
    } else {
        w_base = wg; y_base = yg; row = g_row - qdim - 2 * kvdim; out_dim = qdim;
    }

    const uint8_t* wr = w_base + static_cast<size_t>(row) * d_row_bytes(QT, static_cast<size_t>(n_cols));
    float acc[M_CAP];
    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) acc[m] = 0.0f;
    warp_dot_m_qt<QT, M_CAP>(wr, n_cols, X, n_cols, M, lane, acc);
    for (int m = 0; m < M; ++m) {
        const float s = d_wsum32(acc[m]);
        if (lane == 0) y_base[static_cast<size_t>(m) * out_dim + row] = s;
    }
}

// Fused Gate+Up+SwiGLU multi-row (M <= 8) projection: 1 launch instead of 3.
template <uint32_t QT, int WPB = 4, int M_CAP = 8>
__global__ void __launch_bounds__(WPB * 32) matvec_swiglu_m8_kernel(
    const uint8_t* __restrict__ wg,
    const uint8_t* __restrict__ wu,
    int n_ff, int n_cols,
    const float* __restrict__ X, int M,
    float* __restrict__ Y) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = static_cast<int>(blockIdx.x) * WPB + warp_id;
    if (row >= n_ff) return;
    const size_t rb = d_row_bytes(QT, static_cast<size_t>(n_cols));
    const uint8_t* wrg = wg + static_cast<size_t>(row) * rb;
    const uint8_t* wru = wu + static_cast<size_t>(row) * rb;
    float acc_g[M_CAP], acc_u[M_CAP];
    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }
    warp_dot_m_qt<QT, M_CAP>(wrg, n_cols, X, n_cols, M, lane, acc_g);
    warp_dot_m_qt<QT, M_CAP>(wru, n_cols, X, n_cols, M, lane, acc_u);
    for (int m = 0; m < M; ++m) {
        const float g = d_wsum32(acc_g[m]);
        const float u = d_wsum32(acc_u[m]);
        if (lane == 0) Y[static_cast<size_t>(m) * n_ff + row] = (g / (1.0f + expf(-g))) * u;
    }
}

// Parallel M <= 8 active-token grouping by expert (1 block of 256 threads, supports top_k up to 32 / total <= 256)
__global__ void __launch_bounds__(256) moe_group_m8_kernel(
    const int32_t* __restrict__ top_ids,
    const uint8_t* const* __restrict__ exp_gate_ptrs,
    int M, int top_k, int n_expert,
    int32_t* __restrict__ uniq_exp,
    int32_t* __restrict__ uniq_cnt,
    int32_t* __restrict__ uniq_toks,
    int32_t* __restrict__ uniq_slots,
    int32_t* __restrict__ n_uniq_out) {
    __shared__ int32_t s_e2u[1024];
    __shared__ int32_t s_ucnt[256];
    __shared__ int32_t s_n_uniq;
    const int tid = threadIdx.x;
    const int total = M * top_k;  // <= 128 for M <= 8, top_k <= 16

    for (int e = tid; e < n_expert; e += 256) s_e2u[e] = -1;
    s_ucnt[tid] = 0;
    if (tid == 0) s_n_uniq = 0;
    __syncthreads();

    // Parallel unique-expert claim
    for (int p = tid; p < total; p += 256) {
        const int e = top_ids[p];
        if (e >= 0 && e < n_expert && exp_gate_ptrs[e] != nullptr) {
            if (atomicCAS(&s_e2u[e], -1, -2) == -1) {
                const int u = atomicAdd(&s_n_uniq, 1);
                uniq_exp[u] = e;
                s_e2u[e] = u;
            }
        }
    }
    __syncthreads();

    // Parallel fill of uniq_toks / uniq_slots
    for (int p = tid; p < total; p += 256) {
        const int e = top_ids[p];
        if (e >= 0 && e < n_expert) {
            const int u = s_e2u[e];
            if (u >= 0) {
                const int k = atomicAdd(&s_ucnt[u], 1);
                if (k < 8) {
                    uniq_toks[u * 8 + k] = p / top_k;
                    uniq_slots[u * 8 + k] = p;
                }
            }
        }
    }
    __syncthreads();

    const int nu = s_n_uniq;
    for (int u = tid; u < nu; u += 256) {
        uniq_cnt[u] = min(s_ucnt[u], 8);
    }
    if (tid == 0) {
        *n_uniq_out = nu;
    }
}

template <uint32_t QT, int WPB = 4>
__global__ void __launch_bounds__(WPB * 32) moe_gate_up_swiglu_m8_kernel(
    const uint8_t* const* __restrict__ exp_gate_ptrs,
    const uint8_t* const* __restrict__ exp_up_ptrs,
    const int32_t* __restrict__ uniq_exp,
    const int32_t* __restrict__ uniq_cnt,
    const int32_t* __restrict__ uniq_toks,
    const int32_t* __restrict__ uniq_slots,
    const int32_t* __restrict__ n_uniq_ptr,
    int n_ff, int n_embd,
    const float* __restrict__ X_batch,
    float* __restrict__ moe_mid) {
    const int u = static_cast<int>(blockIdx.y);
    if (u >= *n_uniq_ptr) return;
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = static_cast<int>(blockIdx.x) * WPB + warp_id;
    if (row >= n_ff) return;

    const int e   = uniq_exp[u];
    const int cnt = uniq_cnt[u];
    const size_t rb = d_row_bytes(QT, static_cast<size_t>(n_embd));
    const uint8_t* wg = exp_gate_ptrs[e] + static_cast<size_t>(row) * rb;
    const uint8_t* wu = exp_up_ptrs[e] + static_cast<size_t>(row) * rb;

    // Fast register-lean path for cnt == 1 (~75% of unique experts in M=2..8 with 160 experts!)
    if (cnt == 1) {
        const int tok  = uniq_toks[u * 8];
        const int slot = uniq_slots[u * 8];
        const float* xk = X_batch + static_cast<size_t>(tok) * n_embd;
        float ag[1] = {0.0f}, au[1] = {0.0f};
        warp_dot_m_qt<QT, 1>(wg, n_embd, xk, n_embd, 1, lane, ag);
        warp_dot_m_qt<QT, 1>(wu, n_embd, xk, n_embd, 1, lane, au);
        const float g = d_wsum32(ag[0]);
        const float u_val = d_wsum32(au[0]);
        if (lane == 0) {
            moe_mid[static_cast<size_t>(slot) * n_ff + row] = (g / (1.0f + expf(-g))) * u_val;
        }
        return;
    }

    __shared__ int s_tok[8];
    __shared__ int s_slot[8];
    if (tid < cnt) {
        s_tok[tid] = uniq_toks[u * 8 + tid];
        s_slot[tid] = uniq_slots[u * 8 + tid];
    }
    __syncthreads();

    if constexpr (QT == GGML_Q4_K || QT == GGML_Q6_K) {
        if ((n_embd & 255) == 0) {
            const float* x_ptrs[8];
            for (int k = 0; k < cnt; ++k) x_ptrs[k] = X_batch + static_cast<size_t>(s_tok[k]) * n_embd;
            const int nsb = n_embd >> 8;
            if (cnt <= 4) {
                float acc_g[4] = {0, 0, 0, 0}, acc_u[4] = {0, 0, 0, 0};
                for (int sb = 0; sb < nsb; ++sb) {
                    warp_dot_tile256_ldg<QT>(wg, sb, cnt, lane, x_ptrs, acc_g);
                    warp_dot_tile256_ldg<QT>(wu, sb, cnt, lane, x_ptrs, acc_u);
                }
                for (int k = 0; k < cnt; ++k) {
                    const float g = d_wsum32(acc_g[k]);
                    const float u_val = d_wsum32(acc_u[k]);
                    if (lane == 0) {
                        moe_mid[static_cast<size_t>(s_slot[k]) * n_ff + row] = (g / (1.0f + expf(-g))) * u_val;
                    }
                }
            } else {
                float acc_g[8] = {0, 0, 0, 0, 0, 0, 0, 0}, acc_u[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                for (int sb = 0; sb < nsb; ++sb) {
                    warp_dot_tile256_ldg<QT>(wg, sb, cnt, lane, x_ptrs, acc_g);
                    warp_dot_tile256_ldg<QT>(wu, sb, cnt, lane, x_ptrs, acc_u);
                }
                for (int k = 0; k < cnt; ++k) {
                    const float g = d_wsum32(acc_g[k]);
                    const float u_val = d_wsum32(acc_u[k]);
                    if (lane == 0) {
                        moe_mid[static_cast<size_t>(s_slot[k]) * n_ff + row] = (g / (1.0f + expf(-g))) * u_val;
                    }
                }
            }
            return;
        }
    }

    for (int k = 0; k < cnt; ++k) {
        float ag[1] = {0.0f}, au[1] = {0.0f};
        const float* xk = X_batch + static_cast<size_t>(s_tok[k]) * n_embd;
        warp_dot_m_qt<QT, 1>(wg, n_embd, xk, n_embd, 1, lane, ag);
        warp_dot_m_qt<QT, 1>(wu, n_embd, xk, n_embd, 1, lane, au);
        const float g = d_wsum32(ag[0]);
        const float u_val = d_wsum32(au[0]);
        if (lane == 0) {
            moe_mid[static_cast<size_t>(s_slot[k]) * n_ff + row] = (g / (1.0f + expf(-g))) * u_val;
        }
    }
}

template <uint32_t QT, int WPB = 4>
__global__ void __launch_bounds__(WPB * 32) moe_down_m8_kernel(
    const uint8_t* const* __restrict__ exp_down_ptrs,
    const int32_t* __restrict__ uniq_exp,
    const int32_t* __restrict__ uniq_cnt,
    const int32_t* __restrict__ uniq_slots,
    const int32_t* __restrict__ n_uniq_ptr,
    int n_embd, int n_ff,
    const float* __restrict__ moe_mid,
    float* __restrict__ moe_parts) {
    const int u = static_cast<int>(blockIdx.y);
    if (u >= *n_uniq_ptr) return;
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = static_cast<int>(blockIdx.x) * WPB + warp_id;
    if (row >= n_embd) return;

    const int e   = uniq_exp[u];
    const int cnt = uniq_cnt[u];
    const size_t rb = d_row_bytes(QT, static_cast<size_t>(n_ff));
    const uint8_t* wd = exp_down_ptrs[e] + static_cast<size_t>(row) * rb;

    if (cnt == 1) {
        const int slot = uniq_slots[u * 8];
        const float* xk = moe_mid + static_cast<size_t>(slot) * n_ff;
        float a[1] = {0.0f};
        warp_dot_m_qt<QT, 1>(wd, n_ff, xk, n_ff, 1, lane, a);
        const float s = d_wsum32(a[0]);
        if (lane == 0) moe_parts[static_cast<size_t>(slot) * n_embd + row] = s;
        return;
    }

    __shared__ int s_slot[8];
    if (tid < cnt) s_slot[tid] = uniq_slots[u * 8 + tid];
    __syncthreads();

    if constexpr (QT == GGML_Q4_K || QT == GGML_Q6_K) {
        if ((n_ff & 255) == 0) {
            const float* x_ptrs[8];
            for (int k = 0; k < cnt; ++k) x_ptrs[k] = moe_mid + static_cast<size_t>(s_slot[k]) * n_ff;
            const int nsb = n_ff >> 8;
            if (cnt <= 4) {
                float acc[4] = {0, 0, 0, 0};
                for (int sb = 0; sb < nsb; ++sb) {
                    warp_dot_tile256_ldg<QT>(wd, sb, cnt, lane, x_ptrs, acc);
                }
                for (int k = 0; k < cnt; ++k) {
                    const float s = d_wsum32(acc[k]);
                    if (lane == 0) moe_parts[static_cast<size_t>(s_slot[k]) * n_embd + row] = s;
                }
            } else {
                float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                for (int sb = 0; sb < nsb; ++sb) {
                    warp_dot_tile256_ldg<QT>(wd, sb, cnt, lane, x_ptrs, acc);
                }
                for (int k = 0; k < cnt; ++k) {
                    const float s = d_wsum32(acc[k]);
                    if (lane == 0) moe_parts[static_cast<size_t>(s_slot[k]) * n_embd + row] = s;
                }
            }
            return;
        }
    }

    for (int k = 0; k < cnt; ++k) {
        float a[1] = {0.0f};
        const float* xk = moe_mid + static_cast<size_t>(s_slot[k]) * n_ff;
        warp_dot_m_qt<QT, 1>(wd, n_ff, xk, n_ff, 1, lane, a);
        const float s = d_wsum32(a[0]);
        if (lane == 0) moe_parts[static_cast<size_t>(s_slot[k]) * n_embd + row] = s;
    }
}

template <bool CHECK_HYBRID>
__global__ void __launch_bounds__(256) moe_combine_add_batch_kernel(
    float* __restrict__ d_x_batch,
    const float* __restrict__ moe_parts,
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ top_w,
    const uint8_t* const* __restrict__ exp_down_ptrs,
    const float* __restrict__ shared_out,
    const float* __restrict__ cold_out,
    int M, int n_embd, int top_k) {
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M) return;
    if ((n_embd & 3) == 0) {
        const int i4 = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
        const int n4 = n_embd >> 2;
        if (i4 >= n4) return;
        const size_t x_off4 = static_cast<size_t>(m) * n4 + i4;
        float4 sum = reinterpret_cast<const float4*>(d_x_batch)[x_off4];
        const int slot0 = m * top_k;
        for (int r = 0; r < top_k; ++r) {
            const int slot = slot0 + r;
            if constexpr (CHECK_HYBRID) {
                if (exp_down_ptrs[top_ids[slot]] == nullptr) continue;
            }
            const float w = top_w[slot];
            const float4 p = reinterpret_cast<const float4*>(moe_parts)[static_cast<size_t>(slot) * n4 + i4];
            sum.x = fmaf(w, p.x, sum.x);
            sum.y = fmaf(w, p.y, sum.y);
            sum.z = fmaf(w, p.z, sum.z);
            sum.w = fmaf(w, p.w, sum.w);
        }
        if (cold_out) {
            const float4 c = reinterpret_cast<const float4*>(cold_out)[x_off4];
            sum.x += c.x; sum.y += c.y; sum.z += c.z; sum.w += c.w;
        }
        if (shared_out) {
            const float4 sh = reinterpret_cast<const float4*>(shared_out)[x_off4];
            sum.x += sh.x; sum.y += sh.y; sum.z += sh.z; sum.w += sh.w;
        }
        reinterpret_cast<float4*>(d_x_batch)[x_off4] = sum;
        return;
    }
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    const size_t x_off = static_cast<size_t>(m) * n_embd + i;
    float sum = d_x_batch[x_off];
    const int slot0 = m * top_k;
    for (int r = 0; r < top_k; ++r) {
        const int slot = slot0 + r;
        if constexpr (CHECK_HYBRID) {
            if (exp_down_ptrs[top_ids[slot]] == nullptr) continue;
        }
        sum = fmaf(top_w[slot], moe_parts[static_cast<size_t>(slot) * n_embd + i], sum);
    }
    if (cold_out) sum += cold_out[x_off];
    if (shared_out) sum += shared_out[x_off];
    d_x_batch[x_off] = sum;
}

// ============================================================================
// Grouped MoE Batched Prefill (M > 8): Token Grouping + RDNA4 WMMA (32x32x32)
// ============================================================================

struct MoeWorkTile {
    uint16_t exp;
    uint16_t m0;
};

__global__ void __launch_bounds__(256) moe_group_prefill_kernel(
    const int32_t* __restrict__ top_ids,
    const uint8_t* const* __restrict__ exp_gate_ptrs,
    int M, int top_k, int n_expert,
    int32_t* __restrict__ exp_count,
    int32_t* __restrict__ exp_offset,
    int32_t* __restrict__ sorted_tok,
    int32_t* __restrict__ sorted_slot,
    MoeWorkTile* __restrict__ work_tiles,
    int32_t* __restrict__ n_work_tiles) {
    __shared__ int32_t s_cnt[1024];
    __shared__ int32_t s_off[1024];
    const int tid = threadIdx.x;
    for (int e = tid; e < n_expert; e += 256) {
        s_cnt[e] = 0;
        s_off[e] = 0;
    }
    __syncthreads();

    const int P = M * top_k;
    for (int p = tid; p < P; p += 256) {
        const int e = top_ids[p];
        if (e >= 0 && e < n_expert) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        int n_tiles = 0;
        for (int e = 0; e < n_expert; ++e) {
            const int c = s_cnt[e];
            s_off[e] = acc;
            exp_count[e] = c;
            exp_offset[e] = acc;
            if (c > 0 && exp_gate_ptrs[e] != nullptr) {
                for (int m0 = 0; m0 < c; m0 += 32) {
                    work_tiles[n_tiles++] = {static_cast<uint16_t>(e), static_cast<uint16_t>(m0)};
                }
            }
            acc += c;
            s_cnt[e] = 0;  // reuse s_cnt as atomic cursor
        }
        exp_offset[n_expert] = acc;
        *n_work_tiles = n_tiles;
    }
    __syncthreads();

    for (int p = tid; p < P; p += 256) {
        const int e = top_ids[p];
        if (e >= 0 && e < n_expert) {
            const int pos = s_off[e] + atomicAdd(&s_cnt[e], 1);
            sorted_tok[pos] = p / top_k;
            sorted_slot[pos] = p;
        }
    }
}

__global__ void __launch_bounds__(256) gather_f32_to_f16_rows_kernel(
    const float* __restrict__ src,
    const int32_t* __restrict__ row_idx,
    int P, int width,
    __half* __restrict__ dst) {
    const int p = static_cast<int>(blockIdx.x);
    if (p >= P) return;
    const float* sr = src + static_cast<size_t>(row_idx[p]) * width;
    __half* dr = dst + static_cast<size_t>(p) * width;
    const int w4 = width >> 2;
    for (int i4 = threadIdx.x; i4 < w4; i4 += 256) {
        const float4 v = reinterpret_cast<const float4*>(sr)[i4];
        const __half2 h0 = __floats2half2_rn(v.x, v.y);
        const __half2 h1 = __floats2half2_rn(v.z, v.w);
        uint2 u;
        __builtin_memcpy(&u.x, &h0, 4);
        __builtin_memcpy(&u.y, &h1, 4);
        reinterpret_cast<uint2*>(dr)[i4] = u;
    }
}

// Dequantize 64 rows x 64 cols of quantized weight W into LDS tile w_lds[64][72] (256 threads: 4 threads/row, 16 elems/thread).
// Paired 64-col tiling reads Q4_K qs bytes ONCE for both sub0 and sub1, cutting superblock header decodes by 2x.
template <uint32_t QT>
__device__ __forceinline__ void dequant_64x64_to_lds(
    const uint8_t* __restrict__ W, size_t rb, int n_rows, int n_cols,
    int row0, int k0, int tid, __half (&lds)[64][72]) {
    const int r_loc = tid >> 2;          // 0..63
    const int u     = tid & 3;           // 0..3
    const int r     = row0 + r_loc;
    if (r >= n_rows) {
        const int col0 = u * 16;
        *reinterpret_cast<uint4*>(&lds[r_loc][col0])     = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&lds[r_loc][col0 + 8]) = make_uint4(0u, 0u, 0u, 0u);
        return;
    }
    const uint8_t* pr = W + static_cast<size_t>(r) * rb;
    if constexpr (QT == GGML_Q4_K) {
        const int sb   = k0 >> 8;
        const int pair = (k0 & 255) >> 6;  // 0..3
        const uint8_t* blk = pr + static_cast<size_t>(sb) * 144u;
        const float2 dm = d_ld_f16x2_f32(blk);
        const uint8_t* scales = blk + 4;
        const int sub0 = pair * 2;
        const int sub1 = sub0 + 1;
        uint8_t sc0, mv0, sc1, mv1;
        if (pair < 2) {
            sc0 = scales[sub0] & 63u;     mv0 = scales[sub0 + 4] & 63u;
            sc1 = scales[sub1] & 63u;     mv1 = scales[sub1 + 4] & 63u;
        } else {
            sc0 = (scales[sub0 + 4] & 0x0Fu) | ((scales[sub0 - 4] >> 6) << 4);
            mv0 = (scales[sub0 + 4] >> 4)    | ((scales[sub0] >> 6) << 4);
            sc1 = (scales[sub1 + 4] & 0x0Fu) | ((scales[sub1 - 4] >> 6) << 4);
            mv1 = (scales[sub1 + 4] >> 4)    | ((scales[sub1] >> 6) << 4);
        }
        const float ds0 = dm.x * static_cast<float>(sc0), dm0 = dm.y * static_cast<float>(mv0);
        const float ds1 = dm.x * static_cast<float>(sc1), dm1 = dm.y * static_cast<float>(mv1);
        const uint32_t q0 = d_ld_u32_a2(blk + 16 + pair * 32 + u * 8);
        const uint32_t q1 = d_ld_u32_a2(blk + 16 + pair * 32 + u * 8 + 4);
        __half2 h0[4], h1[4];
        auto dec4 = [](uint32_t q, float ds, float dmin, __half2* out_lo, float ds_hi, float dm_hi, __half2* out_hi) {
            out_lo[0] = __floats2half2_rn(fmaf(ds, static_cast<float>(q & 0x0Fu), -dmin),
                                          fmaf(ds, static_cast<float>((q >> 8) & 0x0Fu), -dmin));
            out_lo[1] = __floats2half2_rn(fmaf(ds, static_cast<float>((q >> 16) & 0x0Fu), -dmin),
                                          fmaf(ds, static_cast<float>((q >> 24) & 0x0Fu), -dmin));
            out_hi[0] = __floats2half2_rn(fmaf(ds_hi, static_cast<float>((q >> 4) & 0x0Fu), -dm_hi),
                                          fmaf(ds_hi, static_cast<float>((q >> 12) & 0x0Fu), -dm_hi));
            out_hi[1] = __floats2half2_rn(fmaf(ds_hi, static_cast<float>((q >> 20) & 0x0Fu), -dm_hi),
                                          fmaf(ds_hi, static_cast<float>((q >> 28) & 0x0Fu), -dm_hi));
        };
        dec4(q0, ds0, dm0, &h0[0], ds1, dm1, &h1[0]);
        dec4(q1, ds0, dm0, &h0[2], ds1, dm1, &h1[2]);
        *reinterpret_cast<uint4*>(&lds[r_loc][u * 8])      = *reinterpret_cast<const uint4*>(h0);
        *reinterpret_cast<uint4*>(&lds[r_loc][32 + u * 8]) = *reinterpret_cast<const uint4*>(h1);
        return;
    } else if constexpr (QT == GGML_Q6_K) {
        const int sb = k0 >> 8;
        const int sub_base = (k0 & 255) >> 5;  // 0, 2, 4, 6
        const uint8_t* blk = pr + static_cast<size_t>(sb) * 210u;
        const float d = d_ld_f16_f32(blk + 208);
        const int n_half = sub_base >> 2;      // 0 or 1
        const int hi_ql  = (sub_base >> 1) & 1; // 0 or 1
        const uint8_t* ql_n = blk + 64 * n_half;
        const uint8_t* qh_n = blk + 128 + 32 * n_half;
        const int8_t* sc_base = reinterpret_cast<const int8_t*>(blk + 192 + 8 * n_half + 4 * hi_ql);
        const int k_grp = u * 8;               // 0, 8, 16, 24
        const int is_off = (u >> 1);           // 0 or 1
        const float ds0 = d * static_cast<float>(sc_base[is_off + 0]);
        const float ds1 = d * static_cast<float>(sc_base[is_off + 2]);
        const int qh_sh0 = hi_ql ? 4 : 0;
        const int qh_sh1 = hi_ql ? 6 : 2;
        __half h0[8], h1[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint8_t qv0 = hi_ql ? (ql_n[k_grp + i] >> 4) : (ql_n[k_grp + i] & 0x0Fu);
            const uint8_t qv1 = hi_ql ? (ql_n[32 + k_grp + i] >> 4) : (ql_n[32 + k_grp + i] & 0x0Fu);
            const uint8_t qhbyte = qh_n[k_grp + i];
            const int q_a = static_cast<int>(qv0 | (((qhbyte >> qh_sh0) & 3u) << 4)) - 32;
            const int q_b = static_cast<int>(qv1 | (((qhbyte >> qh_sh1) & 3u) << 4)) - 32;
            h0[i] = __float2half(ds0 * static_cast<float>(q_a));
            h1[i] = __float2half(ds1 * static_cast<float>(q_b));
        }
        *reinterpret_cast<uint4*>(&lds[r_loc][k_grp])      = *reinterpret_cast<const uint4*>(h0);
        *reinterpret_cast<uint4*>(&lds[r_loc][32 + k_grp]) = *reinterpret_cast<const uint4*>(h1);
        return;
    } else if constexpr (QT == GGML_Q8_0) {
        const int b = (k0 >> 5) + (u >> 1);
        const int off = (u & 1) * 16;
        const uint8_t* blk = pr + static_cast<size_t>(b) * 34u;
        const float d = d_ld_f16_f32(blk);
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2 + off);
        __half h[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) h[i] = __float2half(d * static_cast<float>(qs[i]));
        *reinterpret_cast<uint4*>(&lds[r_loc][u * 16])     = *reinterpret_cast<const uint4*>(&h[0]);
        *reinterpret_cast<uint4*>(&lds[r_loc][u * 16 + 8]) = *reinterpret_cast<const uint4*>(&h[8]);
        return;
    } else {
        const int col0 = u * 16;
        if constexpr (QT == GGML_F16) {
            if (k0 + col0 + 15 < n_cols) {
                *reinterpret_cast<uint4*>(&lds[r_loc][col0])     = *reinterpret_cast<const uint4*>(pr + static_cast<size_t>(k0 + col0) * 2);
                *reinterpret_cast<uint4*>(&lds[r_loc][col0 + 8]) = *reinterpret_cast<const uint4*>(pr + static_cast<size_t>(k0 + col0 + 8) * 2);
                return;
            }
        }
        __half h[16];
        for (int i = 0; i < 16; ++i) {
            const int k = k0 + col0 + i;
            if (k >= n_cols) { h[i] = __float2half(0.0f); continue; }
            if constexpr (QT == GGML_F16) h[i] = *reinterpret_cast<const __half*>(pr + static_cast<size_t>(k) * 2);
            else if constexpr (QT == GGML_BF16) h[i] = __float2half(d_bf16_to_f32(d_ld_u16(pr + static_cast<size_t>(k) * 2)));
            else h[i] = __float2half(reinterpret_cast<const float*>(pr)[k]);
        }
        *reinterpret_cast<uint4*>(&lds[r_loc][col0])     = *reinterpret_cast<const uint4*>(&h[0]);
        *reinterpret_cast<uint4*>(&lds[r_loc][col0 + 8]) = *reinterpret_cast<const uint4*>(&h[8]);
    }
}

// Grouped MoE Gate+Up+SwiGLU using Wave32 WMMA (MT=32, NT=64, KT=64, 8 warps = 256 threads)
// Grid: (n_work_tiles_upper, ceil(n_ff / 64))
template <uint32_t QT>
__global__ void __launch_bounds__(256) moe_grouped_gate_up_swiglu_wmma_kernel(
    const uint8_t* const* __restrict__ exp_gate_ptrs,
    const uint8_t* const* __restrict__ exp_up_ptrs,
    const int32_t* __restrict__ exp_count,
    const int32_t* __restrict__ exp_offset,
    const MoeWorkTile* __restrict__ work_tiles,
    const int32_t* __restrict__ n_work_tiles,
    const __half* __restrict__ X_grouped_f16,
    int n_ff, int n_embd,
    __half* __restrict__ moe_mid_f16) {
    const int tile_idx = static_cast<int>(blockIdx.x);
    if (tile_idx >= *n_work_tiles) return;

    const MoeWorkTile wt = work_tiles[tile_idx];
    const int e = static_cast<int>(wt.exp);
    const int m0 = static_cast<int>(wt.m0);
    const int n0 = static_cast<int>(blockIdx.y) * 64;
    if (n0 >= n_ff) return;

    const int cnt = exp_count[e];
    const int off = exp_offset[e];
    const uint8_t* wg = exp_gate_ptrs[e];
    const uint8_t* wu = exp_up_ptrs[e];
    const size_t rb = d_row_bytes(QT, static_cast<size_t>(n_embd));

    __shared__ __align__(16) __half x_lds[32][72];
    __shared__ __align__(16) __half wg_lds[64][72];
    __shared__ __align__(16) __half wu_lds[64][72];

    const int tid = threadIdx.x;
    const int r_loc = tid >> 3;         // 0..31
    const int k_grp = (tid & 7) * 8;    // 0, 8, ..., 56

#if STRATA_HIP_UNSLOTH_HAS_WMMA
    const int warp = tid >> 5;          // 0..7
    const int lane = tid & 31;
    const int wm = warp >> 2;           // 0 or 1 (32 M)
    const int wn = warp & 3;            // 0..3 (64 N)
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int k_off_wmma = wmma_k_offset(hi);

    f32x8_t acc_g = {0, 0, 0, 0, 0, 0, 0, 0};
    f32x8_t acc_u = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int k0 = 0; k0 < n_embd; k0 += 64) {
        if (m0 + r_loc < cnt && k0 + k_grp + 7 < n_embd) {
            *reinterpret_cast<uint4*>(&x_lds[r_loc][k_grp]) =
                *reinterpret_cast<const uint4*>(X_grouped_f16 + static_cast<size_t>(off + m0 + r_loc) * n_embd + k0 + k_grp);
        } else {
            *reinterpret_cast<uint4*>(&x_lds[r_loc][k_grp]) = make_uint4(0u, 0u, 0u, 0u);
        }
        dequant_64x64_to_lds<QT>(wg, rb, n_ff, n_embd, n0, k0, tid, wg_lds);
        dequant_64x64_to_lds<QT>(wu, rb, n_ff, n_embd, n0, k0, tid, wu_lds);
        hip_lds_barrier();

        #pragma unroll
        for (int k16 = 0; k16 < 64; k16 += 16) {
            const auto af  = WmmaWave32<_Float16>::load_frag(reinterpret_cast<const _Float16*>(&x_lds[wm * 16 + l16][k16 + k_off_wmma]));
            const auto bgf = WmmaWave32<_Float16>::load_frag(reinterpret_cast<const _Float16*>(&wg_lds[wn * 16 + l16][k16 + k_off_wmma]));
            const auto buf = WmmaWave32<_Float16>::load_frag(reinterpret_cast<const _Float16*>(&wu_lds[wn * 16 + l16][k16 + k_off_wmma]));
            acc_g = WmmaWave32<_Float16>::mma(af, bgf, acc_g);
            acc_u = WmmaWave32<_Float16>::mma(af, buf, acc_u);
        }
        hip_lds_barrier();
    }

    const int out_n = n0 + wn * 16 + l16;
    if (out_n < n_ff) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int out_m = m0 + wm * 16 + wmma_d_row(i, hi);
            if (out_m < cnt) {
                const float g = acc_g[i];
                const float u = acc_u[i];
                moe_mid_f16[static_cast<size_t>(off + out_m) * n_ff + out_n] =
                    __float2half((g / (1.0f + expf(-g))) * u);
            }
        }
    }
#else
    __shared__ __align__(16) float out_g_lds[32][64];
    __shared__ __align__(16) float out_u_lds[32][64];
    for (int i = tid; i < 32 * 64; i += 256) {
        out_g_lds[i >> 6][i & 63] = 0.0f;
        out_u_lds[i >> 6][i & 63] = 0.0f;
    }
    __syncthreads();
    for (int k0 = 0; k0 < n_embd; k0 += 64) {
        if (m0 + r_loc < cnt && k0 + k_grp + 7 < n_embd) {
            *reinterpret_cast<uint4*>(&x_lds[r_loc][k_grp]) =
                *reinterpret_cast<const uint4*>(X_grouped_f16 + static_cast<size_t>(off + m0 + r_loc) * n_embd + k0 + k_grp);
        } else {
            *reinterpret_cast<uint4*>(&x_lds[r_loc][k_grp]) = make_uint4(0u, 0u, 0u, 0u);
        }
        dequant_64x64_to_lds<QT>(wg, rb, n_ff, n_embd, n0, k0, tid, wg_lds);
        dequant_64x64_to_lds<QT>(wu, rb, n_ff, n_embd, n0, k0, tid, wu_lds);
        __syncthreads();
        for (int idx = tid; idx < 32 * 64; idx += 256) {
            const int mr = idx >> 6, nr = idx & 63;
            float sg = 0.0f, su = 0.0f;
            for (int kk = 0; kk < 64; ++kk) {
                const float xv = __half2float(x_lds[mr][kk]);
                sg = fmaf(xv, __half2float(wg_lds[nr][kk]), sg);
                su = fmaf(xv, __half2float(wu_lds[nr][kk]), su);
            }
            out_g_lds[mr][nr] += sg;
            out_u_lds[mr][nr] += su;
        }
        __syncthreads();
    }
    for (int idx = tid; idx < 32 * 64; idx += 256) {
        const int mr = idx >> 6, nr = idx & 63;
        if (m0 + mr < cnt && n0 + nr < n_ff) {
            const float g = out_g_lds[mr][nr], u = out_u_lds[mr][nr];
            moe_mid_f16[static_cast<size_t>(off + m0 + mr) * n_ff + (n0 + nr)] =
                __float2half((g / (1.0f + expf(-g))) * u);
        }
    }
#endif
}

template <uint32_t QT>
__global__ void __launch_bounds__(256) moe_grouped_down_wmma_kernel(
    const uint8_t* const* __restrict__ exp_down_ptrs,
    const int32_t* __restrict__ exp_count,
    const int32_t* __restrict__ exp_offset,
    const MoeWorkTile* __restrict__ work_tiles,
    const int32_t* __restrict__ n_work_tiles,
    const int32_t* __restrict__ sorted_slot,
    const __half* __restrict__ moe_mid_f16,
    int n_embd, int n_ff,
    float* __restrict__ moe_parts) {
    const int tile_idx = static_cast<int>(blockIdx.x);
    if (tile_idx >= *n_work_tiles) return;

    const MoeWorkTile wt = work_tiles[tile_idx];
    const int e = static_cast<int>(wt.exp);
    const int m0 = static_cast<int>(wt.m0);
    const int n0 = static_cast<int>(blockIdx.y) * 64;
    if (n0 >= n_embd) return;

    const int cnt = exp_count[e];
    const int off = exp_offset[e];
    const uint8_t* wd = exp_down_ptrs[e];
    if (!wd) return;
    const size_t rb = d_row_bytes(QT, static_cast<size_t>(n_ff));

    __shared__ __align__(16) __half x_lds[32][72];
    __shared__ __align__(16) __half wd_lds[64][72];
    __shared__ int32_t s_slot[32];

    const int tid = threadIdx.x;
    if (tid < 32 && m0 + tid < cnt) {
        s_slot[tid] = sorted_slot[off + m0 + tid];
    }
    const int r_loc = tid >> 3;
    const int k_grp = (tid & 7) * 8;

#if STRATA_HIP_UNSLOTH_HAS_WMMA
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 2;
    const int wn = warp & 3;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int k_off_wmma = wmma_k_offset(hi);

    f32x8_t acc = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int k0 = 0; k0 < n_ff; k0 += 64) {
        if (m0 + r_loc < cnt && k0 + k_grp + 7 < n_ff) {
            *reinterpret_cast<uint4*>(&x_lds[r_loc][k_grp]) =
                *reinterpret_cast<const uint4*>(moe_mid_f16 + static_cast<size_t>(off + m0 + r_loc) * n_ff + k0 + k_grp);
        } else {
            *reinterpret_cast<uint4*>(&x_lds[r_loc][k_grp]) = make_uint4(0u, 0u, 0u, 0u);
        }
        dequant_64x64_to_lds<QT>(wd, rb, n_embd, n_ff, n0, k0, tid, wd_lds);
        hip_lds_barrier();

        #pragma unroll
        for (int k16 = 0; k16 < 64; k16 += 16) {
            const auto af = WmmaWave32<_Float16>::load_frag(reinterpret_cast<const _Float16*>(&x_lds[wm * 16 + l16][k16 + k_off_wmma]));
            const auto bf = WmmaWave32<_Float16>::load_frag(reinterpret_cast<const _Float16*>(&wd_lds[wn * 16 + l16][k16 + k_off_wmma]));
            acc = WmmaWave32<_Float16>::mma(af, bf, acc);
        }
        hip_lds_barrier();
    }

    const int out_n = n0 + wn * 16 + l16;
    if (out_n < n_embd) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m_loc = wm * 16 + wmma_d_row(i, hi);
            if (m0 + m_loc < cnt) {
                moe_parts[static_cast<size_t>(s_slot[m_loc]) * n_embd + out_n] = acc[i];
            }
        }
    }
#else
    __shared__ __align__(16) float out_lds[32][64];
    for (int i = tid; i < 32 * 64; i += 256) out_lds[i >> 6][i & 63] = 0.0f;
    __syncthreads();
    for (int k0 = 0; k0 < n_ff; k0 += 64) {
        if (m0 + r_loc < cnt && k0 + k_grp + 7 < n_ff) {
            *reinterpret_cast<uint4*>(&x_lds[r_loc][k_grp]) =
                *reinterpret_cast<const uint4*>(moe_mid_f16 + static_cast<size_t>(off + m0 + r_loc) * n_ff + k0 + k_grp);
        } else {
            *reinterpret_cast<uint4*>(&x_lds[r_loc][k_grp]) = make_uint4(0u, 0u, 0u, 0u);
        }
        dequant_64x64_to_lds<QT>(wd, rb, n_embd, n_ff, n0, k0, tid, wd_lds);
        __syncthreads();
        for (int idx = tid; idx < 32 * 64; idx += 256) {
            const int mr = idx >> 6, nr = idx & 63;
            float s = 0.0f;
            for (int kk = 0; kk < 64; ++kk) s = fmaf(__half2float(x_lds[mr][kk]), __half2float(wd_lds[nr][kk]), s);
            out_lds[mr][nr] += s;
        }
        __syncthreads();
    }
    for (int idx = tid; idx < 32 * 64; idx += 256) {
        const int mr = idx >> 6, nr = idx & 63;
        if (m0 + mr < cnt && n0 + nr < n_embd) {
            moe_parts[static_cast<size_t>(s_slot[mr]) * n_embd + (n0 + nr)] = out_lds[mr][nr];
        }
    }
#endif
}

// Scatter grouped expert outputs back to [M, top_k, n_embd] slot layout for deterministic combine
__global__ void __launch_bounds__(256) moe_unsort_parts_kernel(
    const float* __restrict__ moe_out_grouped,
    const int32_t* __restrict__ sorted_slot,
    const int32_t* __restrict__ top_ids,
    const uint8_t* const* __restrict__ exp_down_ptrs,
    int P, int n_embd,
    float* __restrict__ moe_parts) {
    const int p = static_cast<int>(blockIdx.x);
    if (p >= P) return;
    const int slot = sorted_slot[p];
    const int e = top_ids[slot];
    if (exp_down_ptrs[e] == nullptr) return;
    const float* src = moe_out_grouped + static_cast<size_t>(p) * n_embd;
    float* dst = moe_parts + static_cast<size_t>(slot) * n_embd;
    const int n4 = n_embd >> 2;
    for (int i4 = threadIdx.x; i4 < n4; i4 += 256) {
        reinterpret_cast<float4*>(dst)[i4] = reinterpret_cast<const float4*>(src)[i4];
    }
    for (int i = (n4 << 2) + threadIdx.x; i < n_embd; i += 256) dst[i] = src[i];
}

// ============================================================================
// LoRA & DSpark Helper Kernels
// ============================================================================

// Compute h[m, k] = scale * dot(A[k, :], x[m, :]) for m=0..M-1, k=0..rank-1 (grid=(rank, M))
__global__ void __launch_bounds__(256) lora_a_proj_kernel(
    const float* __restrict__ A,
    const float* __restrict__ x,
    int rank, int in_dim, float scale,
    float* __restrict__ h_out) {
    const int k = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (k >= rank) return;
    const float* ar = A + static_cast<size_t>(k) * in_dim;
    const float* xm = x + static_cast<size_t>(m) * in_dim;
    __shared__ float shared[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    float acc = 0.0f;
    const int n4 = in_dim >> 2;
    for (int i4 = tid; i4 < n4; i4 += 256) {
        const float4 a4 = reinterpret_cast<const float4*>(ar)[i4];
        const float4 x4 = reinterpret_cast<const float4*>(xm)[i4];
        acc = fmaf(a4.x, x4.x, fmaf(a4.y, x4.y, fmaf(a4.z, x4.z, fmaf(a4.w, x4.w, acc))));
    }
    for (int i = (n4 << 2) + tid; i < in_dim; i += 256) acc = fmaf(ar[i], xm[i], acc);
    acc = d_wsum32(acc);
    if (lane == 0) shared[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? shared[lane] : 0.0f;
        tot = d_wsum32(tot);
        if (lane == 0) h_out[static_cast<size_t>(m) * rank + k] = tot * scale;
    }
}

// Add y[m, o] += dot(B[o, :], h[m, :]) for m=0..M-1, o=0..out_dim-1 (grid=(ceil(out_dim/256), M))
__global__ void __launch_bounds__(256) lora_b_add_kernel(
    const float* __restrict__ B,
    const float* __restrict__ h,
    int out_dim, int rank,
    float* __restrict__ y) {
    const int o = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    const int m = static_cast<int>(blockIdx.y);
    if (o >= out_dim) return;
    const float* br = B + static_cast<size_t>(o) * rank;
    const float* hm = h + static_cast<size_t>(m) * rank;
    float s = 0.0f;
    for (int k = 0; k < rank; ++k) s = fmaf(br[k], hm[k], s);
    y[static_cast<size_t>(m) * out_dim + o] += s;
}

// DSpark Markov row lookup + optional confidence projection + argmax(base_logits + markov_bias)
__global__ void __launch_bounds__(256) lookup_bf16_f32_row_kernel(
    const uint8_t* __restrict__ mat, int row, int n_cols, float* __restrict__ dst) {
    const uint8_t* pr = mat + static_cast<size_t>(row) * d_row_bytes(GGML_BF16, static_cast<size_t>(n_cols));
    for (int i = threadIdx.x; i < n_cols; i += 256) {
        dst[i] = d_bf16_to_f32(d_ld_u16(pr + static_cast<size_t>(i) * 2));
    }
}

__global__ void __launch_bounds__(256) dspark_conf_kernel(
    const float* __restrict__ state_row,
    const float* __restrict__ markov_emb,
    const float* __restrict__ conf_w,
    float conf_b, int n_embd, int markov_rank,
    float* __restrict__ conf_out) {
    __shared__ float shared[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    float acc = 0.0f;
    for (int i = tid; i < n_embd; i += 256) acc = fmaf(state_row[i], conf_w[i], acc);
    for (int i = tid; i < markov_rank; i += 256) acc = fmaf(markov_emb[i], conf_w[n_embd + i], acc);
    acc = d_wsum32(acc);
    if (lane == 0) shared[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? shared[lane] : 0.0f;
        tot = d_wsum32(tot);
        if (lane == 0) {
            const float z = tot + conf_b;
            *conf_out = 1.0f / (1.0f + expf(-z));
        }
    }
}

__global__ void __launch_bounds__(256) argmax_add_two_stage1_kernel(
    const float* __restrict__ base_logits,
    const float* __restrict__ bias_logits,
    int n_vocab,
    float* __restrict__ part_val,
    int32_t* __restrict__ part_idx) {
    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];
    const int tid = threadIdx.x;
    const int gid = static_cast<int>(blockIdx.x) * 256 + tid;
    const int stride = static_cast<int>(gridDim.x) * 256;
    float best_v = -1e38f;
    int32_t best_i = 0;
    for (int i = gid; i < n_vocab; i += stride) {
        const float v = base_logits[i] + (bias_logits ? bias_logits[i] : 0.0f);
        if (v > best_v) { best_v = v; best_i = i; }
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            const float ov = s_val[tid + s];
            const int32_t oi = s_idx[tid + s];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        part_val[blockIdx.x] = s_val[0];
        part_idx[blockIdx.x] = s_idx[0];
    }
}

__global__ void __launch_bounds__(128) argmax_add_two_stage2_kernel(
    const float* __restrict__ part_val,
    const int32_t* __restrict__ part_idx,
    int n_parts,
    int32_t* __restrict__ out_tok) {
    __shared__ float s_val[128];
    __shared__ int32_t s_idx[128];
    const int tid = threadIdx.x;
    float best_v = -1e38f;
    int32_t best_i = 0;
    if (tid < n_parts) {
        best_v = part_val[tid];
        best_i = part_idx[tid];
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) {
            const float ov = s_val[tid + s];
            const int32_t oi = s_idx[tid + s];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) *out_tok = s_idx[0];
}

__global__ void __launch_bounds__(256) attn_gate_mul_batch_kernel(
    float* __restrict__ attn_out, const float* __restrict__ gate, int total) {
    const int i = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    if (i < total) attn_out[i] *= (1.0f / (1.0f + expf(-gate[i])));
}

__global__ void __launch_bounds__(256) add_vecs_kernel(
    float* __restrict__ dst, const float* __restrict__ src, int total) {
    const int i = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    if (i < total) dst[i] += src[i];
}

}  // namespace hip_k

}  // namespace strata::mc5
