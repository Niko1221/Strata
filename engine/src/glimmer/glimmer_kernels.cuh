#pragma once
// engine/src/glimmer/glimmer_kernels.cuh - CUDA kernels for Muse-Glimmer 1.5 GGUF + DFlash-2

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include "glimmer_pdl.cuh"
#include "glimmer_tree.hpp"

namespace strata::glimmer::kernels {

// KV cache storage format identifier shared by fused writers and paged/split attention kernels.
enum class KvCacheFmt : int {
    Fp16  = 0,
    Q8_0  = 1,
    Q5_0  = 2,
    Q4_0  = 3,
    Q4_1  = 4,
    NvFp4 = 5,
};

// Pre-SM80 safe BF16 <-> FP32 bit-shift shims (works cleanly on SM70/SM75 as well as SM80+).
__host__ __device__ __forceinline__ float glimmer_bf16_to_f32(__nv_bfloat16 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __bfloat162float(v);
#else
    uint16_t raw;
    memcpy(&raw, &v, sizeof(raw));
    const uint32_t bits = static_cast<uint32_t>(raw) << 16;
#if defined(__CUDA_ARCH__)
    return __uint_as_float(bits);
#else
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
#endif
#endif
}

__host__ __device__ __forceinline__ __nv_bfloat16 glimmer_f32_to_bf16(float f) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __float2bfloat16_rn(f);
#else
#if defined(__CUDA_ARCH__)
    const uint32_t bits = __float_as_uint(f);
#else
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
#endif
    uint16_t raw;
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) {
        raw = static_cast<uint16_t>((bits >> 16) | 0x0040u);
    } else {
        const uint32_t rounding_bias = 0x00007FFFu + ((bits >> 16) & 1u);
        raw = static_cast<uint16_t>((bits + rounding_bias) >> 16);
    }
    __nv_bfloat16 out;
    memcpy(&out, &raw, sizeof(out));
    return out;
#endif
}

__global__ void k_rmsnorm(const float* __restrict__ x, const float* __restrict__ w,
                          float* __restrict__ y, int n_embd, float eps) {
    const int row = blockIdx.x;
    const float* xr = x + static_cast<size_t>(row) * n_embd;
    float* yr = y + static_cast<size_t>(row) * n_embd;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        const float v = xr[i];
        sum += v * v;
    }
    __shared__ float warp_sum[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int d = 16; d > 0; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
    if (lane == 0) warp_sum[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        const int nw = (blockDim.x + 31) >> 5;
        float tot = (lane < nw) ? warp_sum[lane] : 0.0f;
        for (int d = 16; d > 0; d >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, d);
        __syncwarp();
        if (lane == 0) warp_sum[0] = rsqrtf(tot / static_cast<float>(n_embd) + eps);
    }
    __syncthreads();
    const float inv = warp_sum[0];
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        yr[i] = xr[i] * inv * w[i];
    }
}

__global__ void k_residual_rmsnorm(float* __restrict__ res, const float* __restrict__ branch,
                                   const float* __restrict__ post_w, const float* __restrict__ next_w,
                                   float* __restrict__ out_norm, int n_embd,
                                   float post_eps, float pre_eps) {
    const int row = blockIdx.x;
    float* rr = res + static_cast<size_t>(row) * n_embd;
    const float* br = branch + static_cast<size_t>(row) * n_embd;
    float* yr = out_norm + static_cast<size_t>(row) * n_embd;

    __shared__ float warp_sum_b[32];
    __shared__ float warp_sum_r[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nw = (blockDim.x + 31) >> 5;

    // 1. RMSNorm(branch, post_eps) * post_w + res -> res
    float bsum = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        const float v = br[i];
        bsum += v * v;
    }
    for (int d = 16; d > 0; d >>= 1) bsum += __shfl_xor_sync(0xffffffffu, bsum, d);
    if (lane == 0) warp_sum_b[warp] = bsum;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < nw) ? warp_sum_b[lane] : 0.0f;
        for (int d = 16; d > 0; d >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, d);
        __syncwarp();
        if (lane == 0) warp_sum_b[0] = rsqrtf(tot / static_cast<float>(n_embd) + post_eps);
    }
    __syncthreads();
    const float binv = warp_sum_b[0];

    float rsum = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        const float updated = rr[i] + br[i] * binv * post_w[i];
        rr[i] = updated;
        rsum += updated * updated;
    }
    for (int d = 16; d > 0; d >>= 1) rsum += __shfl_xor_sync(0xffffffffu, rsum, d);
    if (lane == 0) warp_sum_r[warp] = rsum;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < nw) ? warp_sum_r[lane] : 0.0f;
        for (int d = 16; d > 0; d >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, d);
        __syncwarp();
        if (lane == 0) warp_sum_r[0] = rsqrtf(tot / static_cast<float>(n_embd) + pre_eps);
    }
    __syncthreads();
    const float rinv = warp_sum_r[0];

    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        yr[i] = rr[i] * rinv * next_w[i];
    }
}

template <int kBlock, int kMaxV4>
__global__ void __launch_bounds__(kBlock) k_rmsnorm_vec(
    const float* x, const float* __restrict__ w,
    float* y, int n_embd, float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int kWarps = kBlock >> 5;
    const int n4 = n_embd >> 2;
    const float4* xr4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(row) * n_embd);
    const float4* wr4 = reinterpret_cast<const float4*>(w);
    float4* yr4 = reinterpret_cast<float4*>(y + static_cast<size_t>(row) * n_embd);

    float4 xreg[kMaxV4];
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < kMaxV4; ++k) {
        const int idx = tid + k * kBlock;
        if (idx < n4) {
            const float4 v = xr4[idx];
            xreg[k] = v;
            sum = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum))));
        }
    }
    __shared__ float warp_sum[32];
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
    if (lane == 0) warp_sum[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < kWarps) ? warp_sum[lane] : 0.0f;
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, d);
        __syncwarp();
        if (lane == 0) warp_sum[0] = rsqrtf(tot / static_cast<float>(n_embd) + eps);
    }
    __syncthreads();
    const float inv = warp_sum[0];
#pragma unroll
    for (int k = 0; k < kMaxV4; ++k) {
        const int idx = tid + k * kBlock;
        if (idx < n4) {
            const float4 wv = __ldg(wr4 + idx);
            const float4 v = xreg[k];
            float4 outv;
            outv.x = v.x * inv * wv.x;
            outv.y = v.y * inv * wv.y;
            outv.z = v.z * inv * wv.z;
            outv.w = v.w * inv * wv.w;
            yr4[idx] = outv;
        }
    }
}

template <int kBlock, int kMaxV4>
__global__ void __launch_bounds__(kBlock) k_residual_rmsnorm_vec(
    float* __restrict__ res, const float* __restrict__ branch,
    const float* __restrict__ post_w, const float* __restrict__ next_w,
    float* __restrict__ out_norm, int n_embd,
    float post_eps, float pre_eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int kWarps = kBlock >> 5;
    const int n4 = n_embd >> 2;
    float4* rr4 = reinterpret_cast<float4*>(res + static_cast<size_t>(row) * n_embd);
    const float4* br4 = reinterpret_cast<const float4*>(branch + static_cast<size_t>(row) * n_embd);
    const float4* pw4 = reinterpret_cast<const float4*>(post_w);
    const float4* nw4 = reinterpret_cast<const float4*>(next_w);
    float4* yr4 = reinterpret_cast<float4*>(out_norm + static_cast<size_t>(row) * n_embd);

    __shared__ float warp_sum_b[32];
    __shared__ float warp_sum_r[32];
    float4 reg[kMaxV4];

    // 1. Load branch once (LDG.128) + RMSNorm sum (post_eps = 1e-8f)
    float bsum = 0.0f;
#pragma unroll
    for (int k = 0; k < kMaxV4; ++k) {
        const int idx = tid + k * kBlock;
        if (idx < n4) {
            const float4 v = br4[idx];
            reg[k] = v;
            bsum = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, bsum))));
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) bsum += __shfl_xor_sync(0xffffffffu, bsum, d);
    if (lane == 0) warp_sum_b[warp] = bsum;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < kWarps) ? warp_sum_b[lane] : 0.0f;
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, d);
        __syncwarp();
        if (lane == 0) warp_sum_b[0] = rsqrtf(tot / static_cast<float>(n_embd) + post_eps);
    }
    __syncthreads();
    const float binv = warp_sum_b[0];

    // 2. Load res + post_w once (LDG.128), store updated res (STG.128), keep updated res in reg[k]
    float rsum = 0.0f;
#pragma unroll
    for (int k = 0; k < kMaxV4; ++k) {
        const int idx = tid + k * kBlock;
        if (idx < n4) {
            const float4 r = rr4[idx];
            const float4 pw = __ldg(pw4 + idx);
            const float4 b = reg[k];
            float4 u;
            u.x = r.x + b.x * binv * pw.x;
            u.y = r.y + b.y * binv * pw.y;
            u.z = r.z + b.z * binv * pw.z;
            u.w = r.w + b.w * binv * pw.w;
            rr4[idx] = u;
            reg[k] = u;
            rsum = fmaf(u.x, u.x, fmaf(u.y, u.y, fmaf(u.z, u.z, fmaf(u.w, u.w, rsum))));
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) rsum += __shfl_xor_sync(0xffffffffu, rsum, d);
    if (lane == 0) warp_sum_r[warp] = rsum;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < kWarps) ? warp_sum_r[lane] : 0.0f;
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, d);
        __syncwarp();
        if (lane == 0) warp_sum_r[0] = rsqrtf(tot / static_cast<float>(n_embd) + pre_eps);
    }
    __syncthreads();
    const float rinv = warp_sum_r[0];

    // 3. Emit out_norm directly from cached reg[k] (zero re-read of res)
#pragma unroll
    for (int k = 0; k < kMaxV4; ++k) {
        const int idx = tid + k * kBlock;
        if (idx < n4) {
            const float4 nw = __ldg(nw4 + idx);
            const float4 u = reg[k];
            float4 y;
            y.x = u.x * rinv * nw.x;
            y.y = u.y * rinv * nw.y;
            y.z = u.z * rinv * nw.z;
            y.w = u.w * rinv * nw.w;
            yr4[idx] = y;
        }
    }
}

inline void launch_rmsnorm(const float* x, const float* w, float* y, int T, int n_embd, float eps, cudaStream_t s) {
    const uintptr_t align = reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(y);
    if ((n_embd & 3) == 0 && (align & 15u) == 0 && (n_embd >> 2) <= 2048) {
        if (T <= 32) {
            k_rmsnorm_vec<1024, 2><<<T, 1024, 0, s>>>(x, w, y, n_embd, eps);
        } else {
            k_rmsnorm_vec<512, 4><<<T, 512, 0, s>>>(x, w, y, n_embd, eps);
        }
        return;
    }
    k_rmsnorm<<<T, 256, 0, s>>>(x, w, y, n_embd, eps);
}

// Explicit two-eps launcher: post_eps (1e-8f) for post_attention_layernorm / post_feedforward_layernorm,
// pre_eps (1e-5f) for input_layernorm / pre_feedforward_layernorm / output_norm.
inline void launch_residual_rmsnorm(float* res, const float* branch, const float* post_w, const float* next_w,
                                    float* out_norm, int T, int n_embd,
                                    float post_eps, float pre_eps, cudaStream_t s) {
    const uintptr_t align = reinterpret_cast<uintptr_t>(res) | reinterpret_cast<uintptr_t>(branch) |
                            reinterpret_cast<uintptr_t>(post_w) | reinterpret_cast<uintptr_t>(next_w) |
                            reinterpret_cast<uintptr_t>(out_norm);
    if ((n_embd & 3) == 0 && (align & 15u) == 0 && (n_embd >> 2) <= 2048) {
        if (T <= 32) {
            k_residual_rmsnorm_vec<1024, 2><<<T, 1024, 0, s>>>(
                res, branch, post_w, next_w, out_norm, n_embd, post_eps, pre_eps);
        } else {
            k_residual_rmsnorm_vec<512, 4><<<T, 512, 0, s>>>(
                res, branch, post_w, next_w, out_norm, n_embd, post_eps, pre_eps);
        }
        return;
    }
    k_residual_rmsnorm<<<T, 256, 0, s>>>(
        res, branch, post_w, next_w, out_norm, n_embd, post_eps, pre_eps);
}

// Single-eps convenience overload: defaults post_eps = 1e-8f, pre_eps = eps.
inline void launch_residual_rmsnorm(float* res, const float* branch, const float* post_w, const float* next_w,
                                    float* out_norm, int T, int n_embd, float eps, cudaStream_t s) {
    launch_residual_rmsnorm(res, branch, post_w, next_w, out_norm, T, n_embd, 1e-8f, eps, s);
}

// Portable cache-streaming (evict-first in L1/L2) global load helpers so long-context KV scans
// do not thrash L2 weight/activation caches. Uses scalar/uint2/uint32_t intrinsics for full
// CUDA 11/12/13 & SM70-SM121 overload portability.
__device__ __forceinline__ uint8_t glimmer_ldcs_u8(const uint8_t* p) {
    return __ldcs(p);
}

__device__ __forceinline__ uint16_t glimmer_ldcs_u16(const uint16_t* p) {
    return __ldcs(p);
}

__device__ __forceinline__ uint32_t glimmer_ldcs_u32(const uint32_t* p) {
    return __ldcs(p);
}

__device__ __forceinline__ uint2 glimmer_ldcs_u2(const uint2* p) {
    return __ldcs(p);
}

__device__ __forceinline__ __half glimmer_ldcs_half(const __half* p) {
    return __ushort_as_half(__ldcs(reinterpret_cast<const uint16_t*>(p)));
}

__device__ __forceinline__ __half2 glimmer_ldcs_half2(const __half2* p) {
    const uint32_t u = __ldcs(reinterpret_cast<const uint32_t*>(p));
    __half2 h;
    memcpy(&h, &u, sizeof(h));
    return h;
}

__device__ __forceinline__ char4 glimmer_ldcs_char4(const int8_t* p) {
    const uint32_t u = __ldcs(reinterpret_cast<const uint32_t*>(p));
    char4 c;
    memcpy(&c, &u, sizeof(c));
    return c;
}

// Single-launch Q8_1 quantizer for arbitrary T (eliminates 2x8 split at T=16, cutting ~209 graph nodes/round).
// Matches native_quantize_q8_1_kernel (with div.full.f32 matching fast-math division) bit-for-bit.
struct __align__(4) Q81BlockRaw {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81BlockRaw) == 36, "Q81BlockRaw must be 36 bytes");

__device__ __forceinline__ float q81_finite_clamp(float v) {
    return fabsf(v) > 65504.0f ? copysignf(65504.0f, v) : v;
}

__device__ __forceinline__ float q81_div_full(float a, float b) {
    float r;
    asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ void q81_quant_warp_write(
    float v, int lane, Q81BlockRaw* dst_blk) {
    float amax = fabsf(v);
    float sum = v;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        sum += __shfl_xor_sync(0xffffffffu, sum, off);
    }
    float d = 0.0f;
    float inv_d = 0.0f;
    if (lane == 0) {
        d = q81_finite_clamp(q81_div_full(amax, 127.0f));
        inv_d = (amax != 0.0f && d != 0.0f) ? q81_div_full(1.0f, d) : 0.0f;
    }
    inv_d = __shfl_sync(0xffffffffu, inv_d, 0);
    int8_t q = 0;
    if (amax != 0.0f) {
        const float qf = roundf(v * inv_d);
        q = static_cast<int8_t>(qf > 127.0f ? 127.0f : (qf < -127.0f ? -127.0f : qf));
    }
    dst_blk->qs[lane] = q;
    if (lane == 0) {
        dst_blk->ds = __halves2half2(__float2half(d), __float2half(q81_finite_clamp(sum)));
    }
}

// 8-lane sub-warp Q8_1 quantizer for float4-vectorized norm kernels (4 floats/lane = 32 elems/sub-warp).
// Writes 1 coalesced aligned uint32_t per lane (qs is at offset +4 in 4B-aligned 36B Q81BlockRaw).
__device__ __forceinline__ void q81_quant_subwarp4_write(
    float4 v, int lane, Q81BlockRaw* dst_blk) {
    const int sublane = lane & 7;
    const int src_lane = lane & ~7;
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    float sum = (v.x + v.y) + (v.z + v.w);
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        sum += __shfl_xor_sync(0xffffffffu, sum, off);
    }
    float d = 0.0f;
    float inv_d = 0.0f;
    if (sublane == 0) {
        d = q81_finite_clamp(q81_div_full(amax, 127.0f));
        inv_d = (amax != 0.0f && d != 0.0f) ? q81_div_full(1.0f, d) : 0.0f;
    }
    inv_d = __shfl_sync(0xffffffffu, inv_d, src_lane);
    uint32_t packed = 0u;
    if (amax != 0.0f) {
        const float q0 = roundf(v.x * inv_d);
        const float q1 = roundf(v.y * inv_d);
        const float q2 = roundf(v.z * inv_d);
        const float q3 = roundf(v.w * inv_d);
        const int8_t b0 = static_cast<int8_t>(q0 > 127.0f ? 127.0f : (q0 < -127.0f ? -127.0f : q0));
        const int8_t b1 = static_cast<int8_t>(q1 > 127.0f ? 127.0f : (q1 < -127.0f ? -127.0f : q1));
        const int8_t b2 = static_cast<int8_t>(q2 > 127.0f ? 127.0f : (q2 < -127.0f ? -127.0f : q2));
        const int8_t b3 = static_cast<int8_t>(q3 > 127.0f ? 127.0f : (q3 < -127.0f ? -127.0f : q3));
        packed = static_cast<uint32_t>(static_cast<uint8_t>(b0)) |
                 (static_cast<uint32_t>(static_cast<uint8_t>(b1)) << 8) |
                 (static_cast<uint32_t>(static_cast<uint8_t>(b2)) << 16) |
                 (static_cast<uint32_t>(static_cast<uint8_t>(b3)) << 24);
    }
    reinterpret_cast<uint32_t*>(dst_blk->qs)[sublane] = packed;
    if (sublane == 0) {
        dst_blk->ds = __halves2half2(__float2half(d), __float2half(q81_finite_clamp(sum)));
    }
}

__global__ void __launch_bounds__(256) k_quantize_q8_1(
    const float* GLIMMER_PDL_RESTRICT x, Q81BlockRaw* GLIMMER_PDL_RESTRICT y, int n_total) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if ((i & ~31) >= n_total) return;
    pdl::wait();
    pdl::trigger();
    const float xi = (i < n_total) ? pdl::ld_act(x + i) : 0.0f;
    q81_quant_warp_write(xi, i & 31, y + (i >> 5));
}

// Fused attn_out * sigmoid(gate) + Q8_1 quantization (1 warp = 32 contiguous elements).
__global__ void __launch_bounds__(256) k_attn_gate_quant_q8_1(
    const float* GLIMMER_PDL_RESTRICT attn_out, const float* GLIMMER_PDL_RESTRICT gate,
    Q81BlockRaw* GLIMMER_PDL_RESTRICT y_q8, int n_total) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if ((i & ~31) >= n_total) return;
    pdl::wait();
    pdl::trigger();
    float v = 0.0f;
    if (i < n_total) {
        const float g = pdl::ld_act(gate + i);
        v = pdl::ld_act(attn_out + i) * (1.0f / (1.0f + expf(-g)));
    }
    q81_quant_warp_write(v, i & 31, y_q8 + (i >> 5));
}

// Fused SwiGLU + Q8_1 quantization (1 warp = 32 contiguous elements).
__global__ void __launch_bounds__(256) k_swiglu_quant_q8_1(
    float* GLIMMER_PDL_RESTRICT gate_io, const float* GLIMMER_PDL_RESTRICT up,
    Q81BlockRaw* GLIMMER_PDL_RESTRICT y_q8, int n_total, bool write_f32) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if ((i & ~31) >= n_total) return;
    pdl::wait();
    pdl::trigger();
    float v = 0.0f;
    if (i < n_total) {
        const float g = pdl::ld_act(gate_io + i);
        v = (g / (1.0f + expf(-g))) * pdl::ld_act(up + i);
        if (write_f32) gate_io[i] = v;
    }
    q81_quant_warp_write(v, i & 31, y_q8 + (i >> 5));
}

// Vectorized 4-float/thread (128 elems/warp = 4 Q81BlockRaw/warp) PDL-enabled attn_gate -> Q8_1.
__global__ void __launch_bounds__(256) k_attn_gate_quant_q8_1_vec4(
    const float* GLIMMER_PDL_RESTRICT attn_out, const float* GLIMMER_PDL_RESTRICT gate,
    Q81BlockRaw* GLIMMER_PDL_RESTRICT y_q8, int n_total) {
    const int idx4 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int n4 = n_total >> 2;
    if (idx4 >= n4) return;
    pdl::wait();
    pdl::trigger();
    const float4 a4 = pdl::ld_act(reinterpret_cast<const float4*>(attn_out) + idx4);
    const float4 g4 = pdl::ld_act(reinterpret_cast<const float4*>(gate) + idx4);
    float4 v4;
    v4.x = a4.x * (1.0f / (1.0f + expf(-g4.x)));
    v4.y = a4.y * (1.0f / (1.0f + expf(-g4.y)));
    v4.z = a4.z * (1.0f / (1.0f + expf(-g4.z)));
    v4.w = a4.w * (1.0f / (1.0f + expf(-g4.w)));
    q81_quant_subwarp4_write(v4, static_cast<int>(threadIdx.x) & 31, y_q8 + (idx4 >> 3));
}

inline void launch_quantize_q8_1(
    const float* x, Q81BlockRaw* y, int n_total, cudaStream_t s) {
    if (n_total <= 0) return;
    pdl::launch(k_quantize_q8_1, dim3(static_cast<unsigned>((n_total + 255) / 256)),
                dim3(256), 0, s, x, y, n_total);
}

inline void launch_attn_gate_quant_q8_1(
    const float* attn_out, const float* gate, Q81BlockRaw* y_q8, int n_total, cudaStream_t s) {
    if (n_total <= 0) return;
    if ((n_total & 127) == 0 &&
        ((reinterpret_cast<uintptr_t>(attn_out) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(gate) & 15u) == 0u)) {
        const int n4 = n_total >> 2;
        pdl::launch(k_attn_gate_quant_q8_1_vec4, dim3(static_cast<unsigned>((n4 + 255) / 256)),
                    dim3(256), 0, s, attn_out, gate, y_q8, n_total);
    } else {
        pdl::launch(k_attn_gate_quant_q8_1, dim3(static_cast<unsigned>((n_total + 255) / 256)),
                    dim3(256), 0, s, attn_out, gate, y_q8, n_total);
    }
}

inline void launch_swiglu_quant_q8_1(
    float* gate_io, const float* up, Q81BlockRaw* y_q8, int n_total, bool write_f32, cudaStream_t s) {
    if (n_total <= 0) return;
    pdl::launch(k_swiglu_quant_q8_1, dim3(static_cast<unsigned>((n_total + 255) / 256)),
                dim3(256), 0, s, gate_io, up, y_q8, n_total, write_f32);
}

static __device__ const float c_rope_inv_freq_500k[64] = {
    0x1.0000000000000p+0f, 0x1.a115820000000p-1f, 0x1.53c38a0000000p-1f, 0x1.14c7080000000p-1f,
    0x1.c2ef760000000p-2f, 0x1.6f56fa0000000p-2f, 0x1.2b3dc60000000p-2f, 0x1.e788c20000000p-3f,
    0x1.8d275e0000000p-3f, 0x1.4387400000000p-3f, 0x1.078d3e0000000p-3f, 0x1.ad63380000000p-4f,
    0x1.5dc95a0000000p-4f, 0x1.1cf1300000000p-4f, 0x1.d03cd00000000p-5f, 0x1.7a2d080000000p-5f,
    0x1.3411900000000p-5f, 0x1.f5ea7e0000000p-6f, 0x1.98de920000000p-6f, 0x1.4d12740000000p-6f,
    0x1.0f53860000000p-6f, 0x1.ba0dd80000000p-7f, 0x1.681ad80000000p-7f, 0x1.2558fe0000000p-7f,
    0x1.ddee9c0000000p-8f, 0x1.8554ea0000000p-8f, 0x1.3d28040000000p-8f, 0x1.025c6a0000000p-8f,
    0x1.a4ee400000000p-9f, 0x1.56e5ba0000000p-9f, 0x1.1754820000000p-9f, 0x1.c718200000000p-10f,
    0x1.72ba440000000p-10f, 0x1.2e00480000000p-10f, 0x1.ec07d40000000p-11f, 0x1.90d10c0000000p-11f,
    0x1.46831a0000000p-11f, 0x1.09fb7e0000000p-11f, 0x1.b159020000000p-12f, 0x1.6103320000000p-12f,
    0x1.1f91f00000000p-12f, 0x1.d484e00000000p-13f, 0x1.7da9e80000000p-13f, 0x1.36e8ea0000000p-13f,
    0x1.fa8b840000000p-14f, 0x1.9ca3ea0000000p-14f, 0x1.5024d60000000p-14f, 0x1.11d4200000000p-14f,
    0x1.be21880000000p-15f, 0x1.6b6d0e0000000p-15f, 0x1.280d960000000p-15f, 0x1.e257020000000p-16f,
    0x1.88ec220000000p-16f, 0x1.4014d20000000p-16f, 0x1.04be680000000p-16f, 0x1.a8d0100000000p-17f,
    0x1.5a0f4e0000000p-17f, 0x1.19e8020000000p-17f, 0x1.cb4a9a0000000p-18f, 0x1.76258e0000000p-18f,
    0x1.30c94e0000000p-18f, 0x1.f091840000000p-19f, 0x1.9483600000000p-19f, 0x1.4985fe0000000p-19f,
};

__device__ __forceinline__ float rope_inv_freq(int tid, int head_dim, float rope_base) {
    if (rope_base == 500000.0f && head_dim == 128) {
        return __ldg(&c_rope_inv_freq_500k[tid]);
    }
    return 1.0f / powf(rope_base, static_cast<float>(2 * tid) / static_cast<float>(head_dim));
}

__device__ __forceinline__ void rope_sincos(int abs_pos, float freq, float& sn, float& cs) {
    constexpr double kTwoPi    = 6.283185307179586476925286766559;
    constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
    const double ang = static_cast<double>(abs_pos) * static_cast<double>(freq);
    const double k   = rint(ang * kInvTwoPi);
    const float red  = static_cast<float>(fma(-k, kTwoPi, ang));
    __sincosf(red, &sn, &cs);
}

// Compact modulo SWA ring addressing: fast bitmask path for power-of-two ring_cap,
// exact unsigned modulo for compact non-power-of-two rings (e.g., 2304 target / 2064 draft),
// and linear addressing when ring_cap <= 0.
__host__ __device__ __forceinline__ int sw_pow2_mask(int ring_cap) {
    if (ring_cap <= 0) return -1;
    return ((ring_cap & (ring_cap - 1)) == 0) ? (ring_cap - 1) : 0;
}

__host__ __device__ __forceinline__ int sw_slot_fast(int abs_pos, int ring_cap, int sw_mask) {
    if (ring_cap <= 0) return abs_pos;
    if (sw_mask > 0) return abs_pos & sw_mask;
    if (ring_cap == 1) return 0;
    return (abs_pos >= 0)
        ? static_cast<int>(static_cast<uint32_t>(abs_pos) % static_cast<uint32_t>(ring_cap))
        : ((abs_pos % ring_cap) + ring_cap) % ring_cap;
}

__device__ __forceinline__ float attn_exp2(float x, bool fast_ex2) {
#if defined(__CUDA_ARCH__)
    if (fast_ex2) {
        float r;
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
        return r;
    }
#else
    (void)fast_ex2;
#endif
    return exp2f(x);
}

__global__ void k_set_int(int* dst, int val) { *dst = val; }

// Per-head RMSNorm on Q and K + interleaved (NORM) RoPE on sliding layers, plus append K/V to FP16 cache.
// Grid: (n_head + n_kv, T), Block: 64 threads (each thread handles 2 elements: pair (2*tid, 2*tid+1) for head_dim=128)
__global__ void k_qk_norm_rope_kv(float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                                  const float* __restrict__ q_norm, const float* __restrict__ k_norm,
                                  __half* __restrict__ cache_k, __half* __restrict__ cache_v,
                                  const int* __restrict__ d_pos, int max_seq, int n_head, int n_kv, int head_dim,
                                  float eps, float rope_base, bool use_rope, int sw_win,
                                  bool interleaved_rope = true, int hm_cap = 0,
                                  const int32_t* __restrict__ d_tree_depth = nullptr) {
    const int pos0 = *d_pos;
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x; // 0..63 for head_dim=128
    const bool is_q = (q != nullptr && h < n_head);
    const int kv_h = (q != nullptr) ? (h - n_head) : h;
    const int half_d = head_dim >> 1;
    const int i0 = interleaved_rope ? (2 * tid) : tid;
    const int i1 = interleaved_rope ? (2 * tid + 1) : (tid + half_d);

    float x0, x1;
    if (is_q) {
        float* qr = q + (static_cast<size_t>(row) * n_head + h) * head_dim;
        x0 = qr[i0];
        x1 = qr[i1];
    } else {
        const float* kr = k + (static_cast<size_t>(row) * n_kv + kv_h) * head_dim;
        x0 = kr[i0];
        x1 = kr[i1];
    }

    float sq = x0 * x0 + x1 * x1;
    __shared__ float warp_sq[2];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d);
    if (lane == 0) warp_sq[warp] = sq;
    __syncthreads();
    if (tid == 0) warp_sq[0] = rsqrtf((warp_sq[0] + warp_sq[1]) / static_cast<float>(head_dim) + eps);
    __syncthreads();
    const float inv = warp_sq[0];

    const float* nw = is_q ? q_norm : k_norm;
    x0 = x0 * inv * nw[i0];
    x1 = x1 * inv * nw[i1];

    if (use_rope) {
        const float freq = rope_inv_freq(tid, head_dim, rope_base);
        float sn, cs;
        const int rope_pos = d_tree_depth ? (pos0 + d_tree_depth[row]) : (pos0 + row);
        rope_sincos(rope_pos, freq, sn, cs);
        const float rx0 = x0 * cs - x1 * sn;
        const float rx1 = x0 * sn + x1 * cs;
        x0 = rx0;
        x1 = rx1;
    }

    if (is_q) {
        float* qr = q + (static_cast<size_t>(row) * n_head + h) * head_dim;
        qr[i0] = x0;
        qr[i1] = x1;
    } else {
        const int abs_pos = pos0 + row;
        const int slot = sw_slot_fast(abs_pos, sw_win, sw_pow2_mask(sw_win));
        const size_t dst_off = (hm_cap > 0)
            ? (static_cast<size_t>(kv_h) * static_cast<size_t>(hm_cap) + static_cast<size_t>(slot)) * head_dim
            : (static_cast<size_t>(slot) * n_kv + kv_h) * head_dim;
        cache_k[dst_off + i0] = __float2half_rn(x0);
        cache_k[dst_off + i1] = __float2half_rn(x1);
        const float* vr = v + (static_cast<size_t>(row) * n_kv + kv_h) * head_dim;
        cache_v[dst_off + i0] = __float2half_rn(vr[i0]);
        cache_v[dst_off + i1] = __float2half_rn(vr[i1]);
    }
}

// Causal (or non-causal) GQA attention: 1 warp (32 threads) per (head, row), 4 dims per thread (head_dim=128)
// Grid: (n_head, T), Block: 32
__global__ void k_gqa_attention(const float* __restrict__ q,
                                const __half* __restrict__ cache_k, const __half* __restrict__ cache_v,
                                float* __restrict__ out,
                                const int* __restrict__ d_pos, int n_head, int n_kv, int head_dim,
                                int sw_win, int kv_cap, bool causal, float scale) {
    const int pos0 = *d_pos;
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    const int lane = threadIdx.x; // 0..31
    const int kv_h = h / (n_head / n_kv);

    const float* qr = q + (static_cast<size_t>(row) * n_head + h) * head_dim;
    const float q0 = qr[lane];
    const float q1 = qr[lane + 32];
    const float q2 = qr[lane + 64];
    const float q3 = qr[lane + 96];

    const int q_pos = pos0 + row;
    const int k_end = causal ? (q_pos + 1) : pos0; // for non-causal draft, pos0 holds total ctx+block len
    const int k_beg = (sw_win > 0 && k_end > sw_win) ? (k_end - sw_win) : 0;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const int kv_mask = sw_pow2_mask(kv_cap);
    for (int t = k_beg; t < k_end; ++t) {
        const int slot = sw_slot_fast(t, kv_cap, kv_mask);
        const size_t kv_off = (static_cast<size_t>(slot) * n_kv + kv_h) * head_dim;
        const float k0 = __half2float(cache_k[kv_off + lane]);
        const float k1 = __half2float(cache_k[kv_off + lane + 32]);
        const float k2 = __half2float(cache_k[kv_off + lane + 64]);
        const float k3 = __half2float(cache_k[kv_off + lane + 96]);

        float dot = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3;
        for (int d = 16; d > 0; d >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, d);
        const float s = dot * scale;

        const float m_new = fmaxf(m_max, s);
        const float alpha = expf(m_max - m_new);
        const float p = expf(s - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;

        const float v0 = __half2float(cache_v[kv_off + lane]);
        const float v1 = __half2float(cache_v[kv_off + lane + 32]);
        const float v2 = __half2float(cache_v[kv_off + lane + 64]);
        const float v3 = __half2float(cache_v[kv_off + lane + 96]);

        o0 = o0 * alpha + p * v0;
        o1 = o1 * alpha + p * v1;
        o2 = o2 * alpha + p * v2;
        o3 = o3 * alpha + p * v3;
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float* orow = out + (static_cast<size_t>(row) * n_head + h) * head_dim;
    orow[lane]      = o0 * inv_l;
    orow[lane + 32] = o1 * inv_l;
    orow[lane + 64] = o2 * inv_l;
    orow[lane + 96] = o3 * inv_l;
}

// Warp-parallel FP16 GQA attention (8 warps / 256 threads + vectorized half2 loads).
// Replaces the 1-warp serial k_gqa_attention for decode/verify T<=16 and draft attention.
// Grid: (n_head, T), Block: 256. head_dim=128 (32 lanes x 4 values = 2 half2 per lane).
__global__ void __launch_bounds__(256) k_gqa_attention_fp16_w(
    const float* __restrict__ q,
    const __half* __restrict__ cache_k, const __half* __restrict__ cache_v,
    float* __restrict__ out,
    const int* __restrict__ d_pos, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, bool causal, float scale,
    const int* __restrict__ d_min_pos = nullptr,
    const uint16_t* __restrict__ d_tree_mask = nullptr,
    const int32_t* __restrict__ d_tree_depth = nullptr) {
    constexpr int kWarps = 8, kWidth = 128;
    const int pos0 = *d_pos;
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    const int kv_h = h / (n_head / n_kv);
    const int logical_end = d_tree_depth ? (pos0 + d_tree_depth[row] + 1) : (pos0 + row + 1);
    const int end_p = causal ? (d_tree_mask ? (pos0 + row + 1) : logical_end) : pos0;
    int p0 = (sw_win > 0 && logical_end > sw_win) ? (logical_end - sw_win) : 0;
    if (!causal) p0 = (sw_win > 0 && end_p > sw_win) ? (end_p - sw_win) : 0;
    if (!causal && d_min_pos != nullptr) {
        const int mp = min(*d_min_pos, max(0, end_p - 1));
        if (mp > p0) p0 = mp;
    }
    const uint16_t tmask = d_tree_mask ? d_tree_mask[row] : 0u;
    const int n_pos = end_p - p0;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const float* qr = q + (static_cast<size_t>(row) * n_head + h) * head_dim + 4 * lane;
    const float q0 = qr[0], q1 = qr[1], q2 = qr[2], q3 = qr[3];

    const int kv_mask = sw_pow2_mask(kv_cap);
    float l = 0.0f, m = -INFINITY, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int p = warp; p < n_pos; p += kWarps) {
        const int abs_k = p0 + p;
        if (d_tree_mask != nullptr && abs_k >= pos0) {
            const int rel_k = abs_k - pos0;
            if (rel_k >= 16 || (((tmask >> rel_k) & 1u) == 0u)) continue;
        }
        const int slot = sw_slot_fast(abs_k, kv_cap, kv_mask);
        const size_t kv_off = (static_cast<size_t>(slot) * n_kv + kv_h) * head_dim + 4 * lane;
        const __half2 kh0 = *reinterpret_cast<const __half2*>(cache_k + kv_off);
        const __half2 kh1 = *reinterpret_cast<const __half2*>(cache_k + kv_off + 2);
        const float2 kf0 = __half22float2(kh0);
        const float2 kf1 = __half22float2(kh1);
        float dot = q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        const float s = dot * scale;
        const float nm = fmaxf(m, s), corr = expf(m - nm), e = expf(s - nm);
        l = l * corr + e;
        m = nm;

        const __half2 vh0 = *reinterpret_cast<const __half2*>(cache_v + kv_off);
        const __half2 vh1 = *reinterpret_cast<const __half2*>(cache_v + kv_off + 2);
        const float2 vf0 = __half22float2(vh0);
        const float2 vf1 = __half22float2(vh1);
        a0 = a0 * corr + e * vf0.x;
        a1 = a1 * corr + e * vf0.y;
        a2 = a2 * corr + e * vf1.x;
        a3 = a3 * corr + e * vf1.y;
    }

    __shared__ float sh[kWarps][kWidth], sm[kWarps], sl[kWarps], sw[kWarps];
    sh[warp][4 * lane + 0] = a0;
    sh[warp][4 * lane + 1] = a1;
    sh[warp][4 * lane + 2] = a2;
    sh[warp][4 * lane + 3] = a3;
    if (lane == 0) {
        sm[warp] = m;
        sl[warp] = l;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = sm[0], denom = 0.0f;
        #pragma unroll
        for (int w = 1; w < kWarps; ++w) mx = fmaxf(mx, sm[w]);
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            sw[w] = (sm[w] > -INFINITY) ? expf(sm[w] - mx) : 0.0f;
            denom += sl[w] * sw[w];
        }
        sl[0] = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    }
    __syncthreads();
    if (threadIdx.x < kWidth) {
        const int d = threadIdx.x;
        float v = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) v += sh[w][d] * sw[w];
        out[(static_cast<size_t>(row) * n_head + h) * head_dim + d] = v * sl[0];
    }
}

// GQA-tiled causal FlashAttention prefill for head_dim=128, n_head=32, n_kv=2 (group=16).
// Grid: ((T + 3) / 4, 2 * n_kv), Block: 256 (8 warps).
// Stages 32 KV tokens into shared memory once and reuses across 4 rows x 8 heads = 32 Q vectors.
__global__ void __launch_bounds__(256, 1) k_gqa_flash_prefill(
    const float* __restrict__ q,
    const __half* __restrict__ cache_k, const __half* __restrict__ cache_v,
    float* __restrict__ out,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, float scale) {
    const int pos0 = *d_pos;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int row_base = static_cast<int>(blockIdx.x) * 4;
    const int kv_half = static_cast<int>(blockIdx.y);
    const int kv_h = kv_half >> 1;
    const int h_half = (kv_half & 1) * 8;
    const int group = n_head / n_kv; // 16
    const int h_base = kv_h * group + h_half;

    const int w_row = warp >> 1;
    const int row = row_base + w_row;
    const int h_sub = (warp & 1) * 4;
    const bool row_ok = (row < T);

    // Stage Q in SMEM (16 KiB, disjoint per-thread lanes) to free 16 live registers.
    __shared__ float s_q[4][8][128];
    float o0[4] = {0.f, 0.f, 0.f, 0.f};
    float o1[4] = {0.f, 0.f, 0.f, 0.f};
    float o2[4] = {0.f, 0.f, 0.f, 0.f};
    float o3[4] = {0.f, 0.f, 0.f, 0.f};
    float m_max[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float l_sum[4] = {0.f, 0.f, 0.f, 0.f};

    if (row_ok) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float* qr = q + (static_cast<size_t>(row) * n_head + (h_base + h_sub + j)) * head_dim;
            s_q[w_row][h_sub + j][lane]      = qr[lane];
            s_q[w_row][h_sub + j][lane + 32] = qr[lane + 32];
            s_q[w_row][h_sub + j][lane + 64] = qr[lane + 64];
            s_q[w_row][h_sub + j][lane + 96] = qr[lane + 96];
        }
    }

    const int q_pos = pos0 + row;
    const int my_k_end = q_pos + 1;
    const int my_k_beg = (sw_win > 0 && my_k_end > sw_win) ? (my_k_end - sw_win) : 0;

    const int tile_k_end = pos0 + min(T - 1, row_base + 3) + 1;
    const int min_q_pos = pos0 + row_base + 1;
    const int tile_k_beg = (sw_win > 0 && min_q_pos > sw_win) ? (min_q_pos - sw_win) : 0;

    __shared__ __half s_k[32][128];
    __shared__ __half s_v[32][128];

    const int kv_mask = sw_pow2_mask(kv_cap);
#pragma unroll 1
    for (int kt0 = tile_k_beg; kt0 < tile_k_end; kt0 += 32) {
        const int kt_len = min(32, tile_k_end - kt0);
        for (int idx = tid; idx < kt_len * 32; idx += 256) {
            const int lt = idx >> 5;
            const int lc = idx & 31;
            const int t_abs = kt0 + lt;
            const int slot = sw_slot_fast(t_abs, kv_cap, kv_mask);
            const size_t kv_off = (static_cast<size_t>(slot) * n_kv + kv_h) * head_dim + lc * 4;
            *reinterpret_cast<uint2*>(&s_k[lt][lc * 4]) = *reinterpret_cast<const uint2*>(cache_k + kv_off);
            *reinterpret_cast<uint2*>(&s_v[lt][lc * 4]) = *reinterpret_cast<const uint2*>(cache_v + kv_off);
        }
        __syncthreads();

        if (row_ok) {
#pragma unroll 1
            for (int lt = 0; lt < kt_len; ++lt) {
                const int t_abs = kt0 + lt;
                if (t_abs < my_k_beg || t_abs >= my_k_end) continue;
                const float k0 = __half2float(s_k[lt][lane]);
                const float k1 = __half2float(s_k[lt][lane + 32]);
                const float k2 = __half2float(s_k[lt][lane + 64]);
                const float k3 = __half2float(s_k[lt][lane + 96]);
                const float v0 = __half2float(s_v[lt][lane]);
                const float v1 = __half2float(s_v[lt][lane + 32]);
                const float v2 = __half2float(s_v[lt][lane + 64]);
                const float v3 = __half2float(s_v[lt][lane + 96]);

#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float q0 = s_q[w_row][h_sub + j][lane];
                    const float q1 = s_q[w_row][h_sub + j][lane + 32];
                    const float q2 = s_q[w_row][h_sub + j][lane + 64];
                    const float q3 = s_q[w_row][h_sub + j][lane + 96];
                    float dot = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3;
#pragma unroll
                    for (int d = 16; d > 0; d >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, d);
                    const float s = dot * scale;
                    const float m_new = fmaxf(m_max[j], s);
                    const float alpha = expf(m_max[j] - m_new);
                    const float p = expf(s - m_new);
                    l_sum[j] = l_sum[j] * alpha + p;
                    m_max[j] = m_new;
                    o0[j] = o0[j] * alpha + p * v0;
                    o1[j] = o1[j] * alpha + p * v1;
                    o2[j] = o2[j] * alpha + p * v2;
                    o3[j] = o3[j] * alpha + p * v3;
                }
            }
        }
        __syncthreads();
    }

    if (row_ok) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float inv_l = (l_sum[j] > 0.0f) ? (1.0f / l_sum[j]) : 0.0f;
            float* out_r = out + (static_cast<size_t>(row) * n_head + (h_base + h_sub + j)) * head_dim;
            out_r[lane]      = o0[j] * inv_l;
            out_r[lane + 32] = o1[j] * inv_l;
            out_r[lane + 64] = o2[j] * inv_l;
            out_r[lane + 96] = o3[j] * inv_l;
        }
    }
}

__device__ __forceinline__ void mma_f16_m16n8k16(
    float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]));
#else
    d[0] = d[1] = d[2] = d[3] = 0.0f;
#endif
}

__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
    __half2 h2 = __floats2half2_rn(a, b);
    uint32_t u;
    memcpy(&u, &h2, sizeof(u));
    return u;
}

__device__ __forceinline__ uint32_t pack_h2_raw(__half a, __half b) {
    __half2 h2 = __halves2half2(a, b);
    uint32_t u;
    memcpy(&u, &h2, sizeof(u));
    return u;
}

// ---- Q8 KV cache (--kv q8): int8 values with one fp16 scale per 32 elements.
// Cell layout: q[n_kv * head_dim] followed by half scales[n_kv * head_dim / 32].
// 272 bytes/token at n_kv=2, head_dim=128 (vs 512 bytes for FP16).
__host__ __device__ __forceinline__ int kv8_stride(int n_kv, int head_dim) {
    return n_kv * head_dim + (n_kv * head_dim / 32) * 2;
}

__device__ __forceinline__ float lane_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return __shfl_sync(0xffffffffu, v, 0);
}

// Per-head RMSNorm on Q and K + interleaved/split RoPE on sliding layers, plus append K/V to Q8 cache.
// Grid: ((q ? n_head : 0) + n_kv, T), Block: 64 threads (pair (i0, i1) for head_dim=128).
__global__ void k_qk_norm_rope_kv8(
    float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ q_norm, const float* __restrict__ k_norm,
    int8_t* __restrict__ cache_k8, int8_t* __restrict__ cache_v8,
    const int* __restrict__ d_pos, int n_head, int n_kv, int head_dim,
    float eps, float rope_base, bool use_rope, int sw_win,
    bool interleaved_rope = true,
    const int32_t* __restrict__ d_tree_depth = nullptr) {
    const int pos0 = *d_pos;
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x; // 0..63 for head_dim=128
    const bool is_q = (q != nullptr && h < n_head);
    const int kv_h = (q != nullptr) ? (h - n_head) : h;
    const int half_d = head_dim >> 1;
    const int i0 = interleaved_rope ? (2 * tid) : tid;
    const int i1 = interleaved_rope ? (2 * tid + 1) : (tid + half_d);

    float x0, x1;
    if (is_q) {
        float* qr = q + (static_cast<size_t>(row) * n_head + h) * head_dim;
        x0 = qr[i0];
        x1 = qr[i1];
    } else {
        const float* kr = k + (static_cast<size_t>(row) * n_kv + kv_h) * head_dim;
        x0 = kr[i0];
        x1 = kr[i1];
    }

    float sq = x0 * x0 + x1 * x1;
    __shared__ float warp_sq[2];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d);
    if (lane == 0) warp_sq[warp] = sq;
    __syncthreads();
    if (tid == 0) warp_sq[0] = rsqrtf((warp_sq[0] + warp_sq[1]) / static_cast<float>(head_dim) + eps);
    __syncthreads();
    const float inv = warp_sq[0];

    const float* nw = is_q ? q_norm : k_norm;
    x0 = x0 * inv * nw[i0];
    x1 = x1 * inv * nw[i1];

    if (use_rope) {
        const float freq = rope_inv_freq(tid, head_dim, rope_base);
        float sn, cs;
        const int rope_pos = d_tree_depth ? (pos0 + d_tree_depth[row]) : (pos0 + row);
        rope_sincos(rope_pos, freq, sn, cs);
        const float rx0 = x0 * cs - x1 * sn;
        const float rx1 = x0 * sn + x1 * cs;
        x0 = rx0;
        x1 = rx1;
    }

    if (is_q) {
        float* qr = q + (static_cast<size_t>(row) * n_head + h) * head_dim;
        qr[i0] = x0;
        qr[i1] = x1;
    } else {
        // Store quantized K/V into Q8 cell (32-element groups -> 16 threads per group).
        // Compute max abs over each 32-element group using shared memory for both interleaved and split layouts.
        __shared__ float s_kbuf[128];
        __shared__ float s_vbuf[128];
        const float* vr = v + (static_cast<size_t>(row) * n_kv + kv_h) * head_dim;
        s_kbuf[i0] = x0;
        s_kbuf[i1] = x1;
        s_vbuf[i0] = vr[i0];
        s_vbuf[i1] = vr[i1];
        __syncthreads();

        const int abs_pos = pos0 + row;
        const int slot = sw_slot_fast(abs_pos, sw_win, sw_pow2_mask(sw_win));
        const int nv = n_kv * head_dim;
        const int stride = kv8_stride(n_kv, head_dim);
        int8_t* kcell = cache_k8 + static_cast<size_t>(slot) * stride;
        int8_t* vcell = cache_v8 + static_cast<size_t>(slot) * stride;
        const int base = kv_h * head_dim;
        // 64 threads handle 4 groups of 32 elements: 16 threads/group * 2 elements/thread = 32 elements/group.
        const int grp = tid >> 4;        // 0..3 within head_dim=128
        const int gl = tid & 15;         // 0..15
        const int k0 = grp * 32 + gl * 2;
        const int k1 = k0 + 1;
        const float kx0 = s_kbuf[k0], kx1 = s_kbuf[k1];
        const float vx0 = s_vbuf[k0], vx1 = s_vbuf[k1];
        float ak = fmaxf(fabsf(kx0), fabsf(kx1));
        float av = fmaxf(fabsf(vx0), fabsf(vx1));
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            ak = fmaxf(ak, __shfl_xor_sync(0xffffffffu, ak, o));
            av = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, o));
        }
        const float dk = fmaxf(ak, 1e-8f) / 127.0f;
        const float dv = fmaxf(av, 1e-8f) / 127.0f;
        const float idk = 1.0f / dk;
        const float idv = 1.0f / dv;
        kcell[base + k0] = static_cast<int8_t>(lrintf(kx0 * idk));
        kcell[base + k1] = static_cast<int8_t>(lrintf(kx1 * idk));
        vcell[base + k0] = static_cast<int8_t>(lrintf(vx0 * idv));
        vcell[base + k1] = static_cast<int8_t>(lrintf(vx1 * idv));
        if (gl == 0) {
            const int g_abs = (base >> 5) + grp;
            reinterpret_cast<__half*>(kcell + nv)[g_abs] = __float2half_rn(dk);
            reinterpret_cast<__half*>(vcell + nv)[g_abs] = __float2half_rn(dv);
        }
    }
}

// Warp-parallel Q8 GQA attention (ported from muse_impl.cuh k_attn8_w).
// Grid: (n_head, T), Block: 256 (8 warps). head_dim=128 (32 lanes x 4 values).
// Applies per-32 Q8 scale BEFORE cross-lane reduction. Outputs raw attn_out (gated later by k_attn_gate).
__global__ void k_gqa_attention_q8_w(
    const float* __restrict__ q,
    const int8_t* __restrict__ cache_k8, const int8_t* __restrict__ cache_v8,
    float* __restrict__ out,
    const int* __restrict__ d_pos, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, bool causal, float scale) {
    constexpr int kWarps = 8, kWidth = 128;
    const int pos0 = *d_pos;
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    const int kvh = h / (n_head / n_kv);
    const int nv = n_kv * head_dim;
    const int stride = kv8_stride(n_kv, head_dim);
    const int pos = pos0 + row;
    const int end_p = causal ? (pos + 1) : pos0;
    const int p0 = (sw_win > 0 && end_p > sw_win) ? (end_p - sw_win) : 0;
    const int n_pos = end_p - p0;
    const size_t qoff = (static_cast<size_t>(row) * n_head + h) * head_dim;
    const float* qh = q + qoff;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    float qv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) qv[j] = qh[4 * lane + j];

    float l = 0.0f, m = -INFINITY, a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int g = (kvh * head_dim + 4 * lane) >> 5;
    const int kv_mask = sw_pow2_mask(kv_cap);
    for (int p = warp; p < n_pos; p += kWarps) {
        const int c = sw_slot_fast(p0 + p, kv_cap, kv_mask);
        const int8_t* kcell = cache_k8 + static_cast<size_t>(c) * stride;
        const int8_t* kp = kcell + kvh * head_dim;
        const char4 kq = *reinterpret_cast<const char4*>(kp + 4 * lane);
        const float d = qv[0] * static_cast<float>(kq.x) + qv[1] * static_cast<float>(kq.y) +
                        qv[2] * static_cast<float>(kq.z) + qv[3] * static_cast<float>(kq.w);
        const float ks = __half2float(reinterpret_cast<const __half*>(kcell + nv)[g]);
        const float s = lane_sum(d * ks) * scale;
        const float nm = fmaxf(m, s), corr = expf(m - nm), e = expf(s - nm);
        l = l * corr + e;
        m = nm;
        const int8_t* vcell = cache_v8 + static_cast<size_t>(c) * stride;
        const int8_t* vp = vcell + kvh * head_dim;
        const float vs = __half2float(reinterpret_cast<const __half*>(vcell + nv)[g]);
        const float ev = e * vs;
        const char4 vq = *reinterpret_cast<const char4*>(vp + 4 * lane);
        a[0] = a[0] * corr + ev * static_cast<float>(vq.x);
        a[1] = a[1] * corr + ev * static_cast<float>(vq.y);
        a[2] = a[2] * corr + ev * static_cast<float>(vq.z);
        a[3] = a[3] * corr + ev * static_cast<float>(vq.w);
    }

    __shared__ float sh[kWarps][kWidth], sm[kWarps], sl[kWarps], sw[kWarps];
#pragma unroll
    for (int j = 0; j < 4; ++j) sh[warp][4 * lane + j] = a[j];
    if (lane == 0) {
        sm[warp] = m;
        sl[warp] = l;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = sm[0], denom = 0.0f;
#pragma unroll
        for (int w = 1; w < kWarps; ++w) mx = fmaxf(mx, sm[w]);
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            sw[w] = (sm[w] > -INFINITY) ? expf(sm[w] - mx) : 0.0f;
            denom += sl[w] * sw[w];
        }
        sl[0] = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    }
    __syncthreads();
    if (threadIdx.x < kWidth) {
        const int d = threadIdx.x;
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) v += sh[w][d] * sw[w];
        out[qoff + d] = v * sl[0];
    }
}

// Split-KV + GQA-16 Q8_0 attention (Stage 1).
// Grid:  (n_kv, (T + kRowTile - 1) / kRowTile, num_splits)   Block: 256 (8 warps)
// kRowTile=2 halves per-thread register footprint (125 -> <=64 regs -> 67% SM120 occupancy).
// Default FAST_EX2=false keeps exact IEEE exp2f; FAST_EX2=true is opt-in reduced precision (GLIMMER_FAST_EXP2=1).
template <int kRowTile = 2, bool FAST_EX2 = false>
__global__ void __launch_bounds__(256, 2) k_gqa_attention_q8_split_s1(
    const float* __restrict__ q,
    const int8_t* __restrict__ cache_k8, const int8_t* __restrict__ cache_v8,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, bool causal, float scale, int num_splits,
    int split_stride = 0) {
    constexpr int kWarps = 8, kWidth = 128, kHeadsPerWarp = 2, kTileP = 16;
    constexpr float kLog2e = 1.4426950408889634074f;
    constexpr float kLn2   = 0.6931471805599453094f;
    const int sp_stride = (split_stride > 0) ? split_stride : num_splits;
    const float scale2 = scale * kLog2e;
    const int pos0 = *d_pos;
    const int kvh  = blockIdx.x;
    const int row0 = blockIdx.y * kRowTile;
    const int sp   = blockIdx.z;
    const int tile_r = min(kRowTile, T - row0);
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kv_mask = sw_pow2_mask(kv_cap);

    const int nv = n_kv * head_dim; // 256
    const int stride = kv8_stride(n_kv, head_dim); // 272 (16-B aligned)
    const int min_end_p = causal ? (pos0 + row0 + 1) : pos0;
    const int max_end_p = causal ? (pos0 + row0 + tile_r) : pos0;
    const int min_p0 = (sw_win > 0 && min_end_p > sw_win) ? (min_end_p - sw_win) : 0;
    const int n_pos_tile = max(0, max_end_p - min_p0);
    const int chunk_sz = (n_pos_tile + num_splits - 1) / num_splits;
    const int sp_start = sp * chunk_sz;
    const int sp_end   = min(sp_start + chunk_sz, n_pos_tile);

    // Empty split fast-exit (CUDA Graph safe): publish -INF / 0 for Stage 2.
    if (sp_start >= sp_end) {
        if (lane == 0) {
#pragma unroll
            for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
                const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
#pragma unroll
                for (int r = 0; r < kRowTile; ++r) {
                    if (r < tile_r) {
                        const size_t ml_off = (static_cast<size_t>(row0 + r) * n_head + h) * sp_stride + sp;
                        part_m[ml_off] = -INFINITY;
                        part_l[ml_off] = 0.0f;
                    }
                }
            }
        }
        return;
    }

    float qv[kHeadsPerWarp][kRowTile][4];
    float acc[kHeadsPerWarp][kRowTile][4];
    float m[kHeadsPerWarp][kRowTile];
    float ls[kHeadsPerWarp][kRowTile];
#pragma unroll
    for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
        const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
#pragma unroll
        for (int r = 0; r < kRowTile; ++r) {
            m[hq][r] = -INFINITY;
            ls[hq][r] = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                qv[hq][r][j] = (r < tile_r)
                    ? (q[(static_cast<size_t>(row0 + r) * n_head + h) * kWidth + 4 * lane + j] * scale2)
                    : 0.0f;
                acc[hq][r][j] = 0.0f;
            }
        }
    }

    // 16 KiB total SMEM (no bank conflicts on float4 loads across lanes).
    __shared__ __align__(16) float s_k[kTileP][kWidth];
    __shared__ __align__(16) float s_v[kTileP][kWidth];

    const int ld_warp = tid >> 5;
    const int ld_lane = tid & 31;
    const int ld_grp  = (kvh * kWidth + 4 * ld_lane) >> 5;
    const int k_base  = kvh * kWidth + 4 * ld_lane;

    for (int p_base = sp_start; p_base < sp_end; p_base += kTileP) {
        const int tile_n = min(kTileP, sp_end - p_base);
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int tp = sub * kWarps + ld_warp;
            if (tp < tile_n) {
                const int abs_k = min_p0 + p_base + tp;
                const int c = sw_slot_fast(abs_k, kv_cap, kv_mask);
                const int8_t* kcell = cache_k8 + static_cast<size_t>(c) * stride;
                const int8_t* vcell = cache_v8 + static_cast<size_t>(c) * stride;
                const char4 kq = glimmer_ldcs_char4(kcell + k_base);
                const char4 vq = glimmer_ldcs_char4(vcell + k_base);
                const float ks = __half2float(glimmer_ldcs_half(reinterpret_cast<const __half*>(kcell + nv) + ld_grp));
                const float vs = __half2float(glimmer_ldcs_half(reinterpret_cast<const __half*>(vcell + nv) + ld_grp));
                float4 kf, vf;
                kf.x = static_cast<float>(kq.x) * ks; kf.y = static_cast<float>(kq.y) * ks;
                kf.z = static_cast<float>(kq.z) * ks; kf.w = static_cast<float>(kq.w) * ks;
                vf.x = static_cast<float>(vq.x) * vs; vf.y = static_cast<float>(vq.y) * vs;
                vf.z = static_cast<float>(vq.z) * vs; vf.w = static_cast<float>(vq.w) * vs;
                *reinterpret_cast<float4*>(&s_k[tp][4 * ld_lane]) = kf;
                *reinterpret_cast<float4*>(&s_v[tp][4 * ld_lane]) = vf;
            }
        }
        __syncthreads();

        for (int tp = 0; tp < tile_n; ++tp) {
            const int abs_k = min_p0 + p_base + tp;
            const float4 kf = *reinterpret_cast<const float4*>(&s_k[tp][4 * lane]);
            const float4 vf = *reinterpret_cast<const float4*>(&s_v[tp][4 * lane]);
#pragma unroll
            for (int r = 0; r < kRowTile; ++r) {
                const int end_p_r = causal ? (pos0 + row0 + r + 1) : pos0;
                const int p0_r = (sw_win > 0 && end_p_r > sw_win) ? (end_p_r - sw_win) : 0;
                if (r >= tile_r || abs_k < p0_r || abs_k >= end_p_r) continue;
#pragma unroll
                for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
                    const float d = fmaf(qv[hq][r][0], kf.x,
                                    fmaf(qv[hq][r][1], kf.y,
                                    fmaf(qv[hq][r][2], kf.z, qv[hq][r][3] * kf.w)));
                    const float s = lane_sum(d);
                    const float cur_m = m[hq][r];
                    if (s > cur_m) {
                        const float corr = (cur_m > -INFINITY) ? attn_exp2(cur_m - s, FAST_EX2) : 0.0f;
                        ls[hq][r] = ls[hq][r] * corr + 1.0f;
                        m[hq][r]  = s;
                        acc[hq][r][0] = fmaf(acc[hq][r][0], corr, vf.x);
                        acc[hq][r][1] = fmaf(acc[hq][r][1], corr, vf.y);
                        acc[hq][r][2] = fmaf(acc[hq][r][2], corr, vf.z);
                        acc[hq][r][3] = fmaf(acc[hq][r][3], corr, vf.w);
                    } else {
                        const float e = attn_exp2(s - cur_m, FAST_EX2);
                        ls[hq][r] += e;
                        acc[hq][r][0] = fmaf(e, vf.x, acc[hq][r][0]);
                        acc[hq][r][1] = fmaf(e, vf.y, acc[hq][r][1]);
                        acc[hq][r][2] = fmaf(e, vf.z, acc[hq][r][2]);
                        acc[hq][r][3] = fmaf(e, vf.w, acc[hq][r][3]);
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
        const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
#pragma unroll
        for (int r = 0; r < kRowTile; ++r) {
            if (r >= tile_r) continue;
            const size_t ml_off = (static_cast<size_t>(row0 + r) * n_head + h) * sp_stride + sp;
            if (lane == 0) {
                part_m[ml_off] = (m[hq][r] > -INFINITY) ? (m[hq][r] * kLn2) : -INFINITY;
                part_l[ml_off] = ls[hq][r];
            }
            float4 ov = {acc[hq][r][0], acc[hq][r][1], acc[hq][r][2], acc[hq][r][3]};
            *reinterpret_cast<float4*>(part_o + ml_off * kWidth + 4 * lane) = ov;
        }
    }
}

// 16-key warp-parallel Split-KV tile step shared by Q8_0 and FP16 split_s1_rs kernels:
//   Phase A: 4-key streaming butterfly reduce-scatter (~33% fewer SHFLs, 1 float4 live at a time)
//   Phase B: 16-key warp-parallel online softmax (16x fewer exp2f calls, <=1 rescale per 16 keys)
//   Phase C: weighted V accumulation across active keys in the 16-key tile.
template <bool FAST_EX2, typename LoadKFn, typename LoadVFn>
__device__ __forceinline__ void gqa_rs_tile16(
    const float (&qv)[2][2][4], float (&acc)[2][2][4],
    float (&m)[2][2], float (&ls)[2][2],
    int sub_n, int abs_base, int tile_r, int lane,
    int p0_0, int end_p0, int p0_1, int end_p1,
    LoadKFn ld_k, LoadVFn ld_v) {
    float sp_reg[2][2] = {{-INFINITY, -INFINITY}, {-INFINITY, -INFINITY}};
#pragma unroll 1
    for (int g4 = 0; g4 < 4; ++g4) {
        const int tp0 = g4 * 4;
        if (tp0 >= sub_n) break;
        const bool hi16 = (lane & 16) != 0;
        const bool hi8  = (lane & 8) != 0;
        const int tp_g = tp0 + (lane >> 3);
        const int abs_k_g = abs_base + tp_g;
        const bool ok0 = (tp_g < sub_n) && (abs_k_g >= p0_0) && (abs_k_g < end_p0);
        const bool ok1 = (tile_r > 1) && (tp_g < sub_n) && (abs_k_g >= p0_1) && (abs_k_g < end_p1);

        float s0[2][2];
        {
            const float4 kf = ld_k(tp0);
#pragma unroll
            for (int r = 0; r < 2; ++r)
#pragma unroll
                for (int hq = 0; hq < 2; ++hq)
                    s0[hq][r] = fmaf(qv[hq][r][0], kf.x, fmaf(qv[hq][r][1], kf.y, fmaf(qv[hq][r][2], kf.z, qv[hq][r][3] * kf.w)));
        }
        {
            const float4 kf = (tp0 + 2 < sub_n) ? ld_k(tp0 + 2) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int r = 0; r < 2; ++r)
#pragma unroll
                for (int hq = 0; hq < 2; ++hq) {
                    const float d2 = fmaf(qv[hq][r][0], kf.x, fmaf(qv[hq][r][1], kf.y, fmaf(qv[hq][r][2], kf.z, qv[hq][r][3] * kf.w)));
                    const float d0 = s0[hq][r];
                    s0[hq][r] = (hi16 ? d2 : d0) + __shfl_xor_sync(0xffffffffu, hi16 ? d0 : d2, 16);
                }
        }
        float s1[2][2];
        {
            const float4 kf = (tp0 + 1 < sub_n) ? ld_k(tp0 + 1) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int r = 0; r < 2; ++r)
#pragma unroll
                for (int hq = 0; hq < 2; ++hq)
                    s1[hq][r] = fmaf(qv[hq][r][0], kf.x, fmaf(qv[hq][r][1], kf.y, fmaf(qv[hq][r][2], kf.z, qv[hq][r][3] * kf.w)));
        }
        {
            const float4 kf = (tp0 + 3 < sub_n) ? ld_k(tp0 + 3) : make_float4(0.f, 0.f, 0.f, 0.f);
            const int src_lane = (lane & 3) * 8;
            const bool take_g4 = ((lane >> 2) == g4);
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                if (r >= tile_r) break;
                const bool ok_g = (r == 0) ? ok0 : ok1;
#pragma unroll
                for (int hq = 0; hq < 2; ++hq) {
                    const float d3 = fmaf(qv[hq][r][0], kf.x, fmaf(qv[hq][r][1], kf.y, fmaf(qv[hq][r][2], kf.z, qv[hq][r][3] * kf.w)));
                    const float d1 = s1[hq][r];
                    const float p1 = (hi16 ? d3 : d1) + __shfl_xor_sync(0xffffffffu, hi16 ? d1 : d3, 16);
                    const float p0 = s0[hq][r];
                    float v = (hi8 ? p1 : p0) + __shfl_xor_sync(0xffffffffu, hi8 ? p0 : p1, 8);
                    v += __shfl_xor_sync(0xffffffffu, v, 4);
                    v += __shfl_xor_sync(0xffffffffu, v, 2);
                    v += __shfl_xor_sync(0xffffffffu, v, 1);
                    const float s_tp = __shfl_sync(0xffffffffu, ok_g ? v : -INFINITY, src_lane);
                    if (take_g4) sp_reg[hq][r] = s_tp;
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < 2; ++r) {
        if (r >= tile_r) {
            sp_reg[0][r] = 0.0f;
            sp_reg[1][r] = 0.0f;
            continue;
        }
#pragma unroll
        for (int hq = 0; hq < 2; ++hq) {
            const float s_val = sp_reg[hq][r];
            float tm = s_val;
            tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, 8));
            tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, 4));
            tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, 2));
            tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, 1));
            tm = __shfl_sync(0xffffffffu, tm, 0);
            if (tm > -INFINITY) {
                const float cur_m = m[hq][r];
                const float new_m = fmaxf(cur_m, tm);
                if (new_m > cur_m) {
                    const float corr = (cur_m > -INFINITY) ? attn_exp2(cur_m - new_m, FAST_EX2) : 0.0f;
                    ls[hq][r] *= corr;
                    acc[hq][r][0] *= corr; acc[hq][r][1] *= corr;
                    acc[hq][r][2] *= corr; acc[hq][r][3] *= corr;
                    m[hq][r] = new_m;
                }
                const float p = (s_val > -INFINITY) ? attn_exp2(s_val - new_m, FAST_EX2) : 0.0f;
                sp_reg[hq][r] = p;
                float tl = p;
                tl += __shfl_xor_sync(0xffffffffu, tl, 8);
                tl += __shfl_xor_sync(0xffffffffu, tl, 4);
                tl += __shfl_xor_sync(0xffffffffu, tl, 2);
                tl += __shfl_xor_sync(0xffffffffu, tl, 1);
                ls[hq][r] += __shfl_sync(0xffffffffu, tl, 0);
            } else {
                sp_reg[hq][r] = 0.0f;
            }
        }
    }

#pragma unroll 1
    for (int tp = 0; tp < sub_n; ++tp) {
        const float p00 = __shfl_sync(0xffffffffu, sp_reg[0][0], tp);
        const float p10 = __shfl_sync(0xffffffffu, sp_reg[1][0], tp);
        const float p01 = (tile_r > 1) ? __shfl_sync(0xffffffffu, sp_reg[0][1], tp) : 0.0f;
        const float p11 = (tile_r > 1) ? __shfl_sync(0xffffffffu, sp_reg[1][1], tp) : 0.0f;
        if ((p00 + p10 + p01 + p11) == 0.0f) continue;
        const float4 vf = ld_v(tp);
        acc[0][0][0] = fmaf(p00, vf.x, acc[0][0][0]); acc[0][0][1] = fmaf(p00, vf.y, acc[0][0][1]);
        acc[0][0][2] = fmaf(p00, vf.z, acc[0][0][2]); acc[0][0][3] = fmaf(p00, vf.w, acc[0][0][3]);
        acc[1][0][0] = fmaf(p10, vf.x, acc[1][0][0]); acc[1][0][1] = fmaf(p10, vf.y, acc[1][0][1]);
        acc[1][0][2] = fmaf(p10, vf.z, acc[1][0][2]); acc[1][0][3] = fmaf(p10, vf.w, acc[1][0][3]);
        if (tile_r > 1) {
            acc[0][1][0] = fmaf(p01, vf.x, acc[0][1][0]); acc[0][1][1] = fmaf(p01, vf.y, acc[0][1][1]);
            acc[0][1][2] = fmaf(p01, vf.z, acc[0][1][2]); acc[0][1][3] = fmaf(p01, vf.w, acc[0][1][3]);
            acc[1][1][0] = fmaf(p11, vf.x, acc[1][1][0]); acc[1][1][1] = fmaf(p11, vf.y, acc[1][1][1]);
            acc[1][1][2] = fmaf(p11, vf.z, acc[1][1][2]); acc[1][1][3] = fmaf(p11, vf.w, acc[1][1][3]);
        }
    }
}

// Opt-in 8-warp (256-thread, kRowTile=2, kHeadsPerWarp=2) Split-KV Q8_0 attention (Stage 1)
// using 4-key butterfly reduce-scatter (~33% fewer SHFLs) and 16-key warp-parallel online softmax
// (16x fewer exp2f calls, <=1 rescale per 16 keys, zero per-key branches).
// Enabled via GLIMMER_KV_SPLIT_RS=1; reuses k_gqa_attention_q8_split_s2 / launch_gqa_split_reduce unchanged.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1200)
#define GLIMMER_GQA_SPLIT_RS_LB __launch_bounds__(256, 3)
#else
#define GLIMMER_GQA_SPLIT_RS_LB __launch_bounds__(256)
#endif
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ <= 610)
#define GLIMMER_GQA_SPLIT_FP16_RS_LB __launch_bounds__(256, 3)
#else
#define GLIMMER_GQA_SPLIT_FP16_RS_LB GLIMMER_GQA_SPLIT_LB
#endif

template <bool FAST_EX2 = false>
__global__ void GLIMMER_GQA_SPLIT_RS_LB k_gqa_attention_q8_split_s1_rs(
    const float* __restrict__ q,
    const int8_t* __restrict__ cache_k8, const int8_t* __restrict__ cache_v8,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, bool causal, float scale, int num_splits,
    int split_stride = 0) {
    constexpr int kWarps = 8, kWidth = 128, kHeadsPerWarp = 2, kRowTile = 2, kTileP = 16;
    constexpr float kLog2e = 1.4426950408889634074f;
    constexpr float kLn2   = 0.6931471805599453094f;
    const int sp_stride = (split_stride > 0) ? split_stride : num_splits;
    const float scale2 = scale * kLog2e;
    const int pos0 = *d_pos;
    const int kvh  = blockIdx.x;
    const int row0 = blockIdx.y * kRowTile;
    const int sp   = blockIdx.z;
    const int tile_r = min(kRowTile, T - row0);
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kv_mask = sw_pow2_mask(kv_cap);

    const int nv = n_kv * head_dim;
    const int stride = kv8_stride(n_kv, head_dim);
    const int min_end_p = causal ? (pos0 + row0 + 1) : pos0;
    const int max_end_p = causal ? (pos0 + row0 + tile_r) : pos0;
    const int min_p0 = (sw_win > 0 && min_end_p > sw_win) ? (min_end_p - sw_win) : 0;
    const int n_pos_tile = max(0, max_end_p - min_p0);
    const int chunk_sz = (n_pos_tile + num_splits - 1) / num_splits;
    const int sp_start = sp * chunk_sz;
    const int sp_end   = min(sp_start + chunk_sz, n_pos_tile);

    if (sp_start >= sp_end) {
        if (lane == 0) {
#pragma unroll
            for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
                const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
#pragma unroll
                for (int r = 0; r < kRowTile; ++r) {
                    if (r < tile_r) {
                        const size_t ml_off = (static_cast<size_t>(row0 + r) * n_head + h) * sp_stride + sp;
                        part_m[ml_off] = -INFINITY;
                        part_l[ml_off] = 0.0f;
                    }
                }
            }
        }
        return;
    }

    float qv[kHeadsPerWarp][kRowTile][4];
    float acc[kHeadsPerWarp][kRowTile][4];
    float m[kHeadsPerWarp][kRowTile];
    float ls[kHeadsPerWarp][kRowTile];
#pragma unroll
    for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
        const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
#pragma unroll
        for (int r = 0; r < kRowTile; ++r) {
            m[hq][r] = -INFINITY;
            ls[hq][r] = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                qv[hq][r][j] = (r < tile_r)
                    ? (q[(static_cast<size_t>(row0 + r) * n_head + h) * kWidth + 4 * lane + j] * scale2)
                    : 0.0f;
                acc[hq][r][j] = 0.0f;
            }
        }
    }

    __shared__ __align__(16) float s_k[kTileP][kWidth];
    __shared__ __align__(16) float s_v[kTileP][kWidth];

    const int ld_grp = (kvh * kWidth + 4 * lane) >> 5;
    const int k_base = kvh * kWidth + 4 * lane;
    const int end_p0 = causal ? (pos0 + row0 + 1) : pos0;
    const int p0_0 = (sw_win > 0 && end_p0 > sw_win) ? (end_p0 - sw_win) : 0;
    const int end_p1 = causal ? (pos0 + row0 + 2) : pos0;
    const int p0_1 = (sw_win > 0 && end_p1 > sw_win) ? (end_p1 - sw_win) : 0;

    for (int p_base = sp_start; p_base < sp_end; p_base += kTileP) {
        const int tile_n = min(kTileP, sp_end - p_base);
#pragma unroll 1
        for (int sub = 0; sub < 2; ++sub) {
            const int tp = sub * kWarps + warp;
            if (tp < tile_n) {
                const int abs_k = min_p0 + p_base + tp;
                const int c = sw_slot_fast(abs_k, kv_cap, kv_mask);
                const int8_t* kcell = cache_k8 + static_cast<size_t>(c) * stride;
                const int8_t* vcell = cache_v8 + static_cast<size_t>(c) * stride;
                const char4 kq = glimmer_ldcs_char4(kcell + k_base);
                const float ks = __half2float(glimmer_ldcs_half(reinterpret_cast<const __half*>(kcell + nv) + ld_grp));
                *reinterpret_cast<float4*>(&s_k[tp][4 * lane]) = make_float4(
                    static_cast<float>(kq.x) * ks, static_cast<float>(kq.y) * ks,
                    static_cast<float>(kq.z) * ks, static_cast<float>(kq.w) * ks);
                const char4 vq = glimmer_ldcs_char4(vcell + k_base);
                const float vs = __half2float(glimmer_ldcs_half(reinterpret_cast<const __half*>(vcell + nv) + ld_grp));
                *reinterpret_cast<float4*>(&s_v[tp][4 * lane]) = make_float4(
                    static_cast<float>(vq.x) * vs, static_cast<float>(vq.y) * vs,
                    static_cast<float>(vq.z) * vs, static_cast<float>(vq.w) * vs);
            }
        }
        __syncthreads();

        gqa_rs_tile16<FAST_EX2>(
            qv, acc, m, ls, tile_n, min_p0 + p_base, tile_r, lane, p0_0, end_p0, p0_1, end_p1,
            [&](int tp) -> float4 { return *reinterpret_cast<const float4*>(&s_k[tp][4 * lane]); },
            [&](int tp) -> float4 { return *reinterpret_cast<const float4*>(&s_v[tp][4 * lane]); });
        __syncthreads();
    }

#pragma unroll
    for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
        const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
#pragma unroll
        for (int r = 0; r < kRowTile; ++r) {
            if (r >= tile_r) continue;
            const size_t ml_off = (static_cast<size_t>(row0 + r) * n_head + h) * sp_stride + sp;
            if (lane == 0) {
                part_m[ml_off] = (m[hq][r] > -INFINITY) ? (m[hq][r] * kLn2) : -INFINITY;
                part_l[ml_off] = ls[hq][r];
            }
            float4 ov = {acc[hq][r][0], acc[hq][r][1], acc[hq][r][2], acc[hq][r][3]};
            *reinterpret_cast<float4*>(part_o + ml_off * kWidth + 4 * lane) = ov;
        }
    }
}

// Split-KV online-softmax merge (Stage 2).
// Grid: (n_head, T)   Block: 128 (1 thread per output dim d). Supports num_splits <= 64.
__global__ void __launch_bounds__(128) k_gqa_attention_q8_split_s2(
    const float* __restrict__ part_o, const float* __restrict__ part_m,
    const float* __restrict__ part_l, float* __restrict__ out,
    int n_head, int head_dim, int num_splits) {
    const int h   = blockIdx.x;
    const int row = blockIdx.y;
    const int d   = threadIdx.x;
    const size_t base = (static_cast<size_t>(row) * n_head + h) * num_splits;

    __shared__ float sm[64], sl[64], sw[64], inv_denom;
    if (d < num_splits) {
        sm[d] = part_m[base + d];
        sl[d] = part_l[base + d];
    }
    __syncthreads();
    if (d == 0) {
        float mx = -INFINITY;
        for (int s = 0; s < num_splits; ++s) mx = fmaxf(mx, sm[s]);
        float denom = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            const float ws = (mx > -INFINITY && sm[s] > -INFINITY) ? expf(sm[s] - mx) : 0.0f;
            sw[s] = ws;
            denom += sl[s] * ws;
        }
        inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    }
    __syncthreads();
    float v = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        if (sw[s] != 0.0f) v += part_o[(base + s) * head_dim + d] * sw[s];
    }
    out[(static_cast<size_t>(row) * n_head + h) * head_dim + d] = v * inv_denom;
}

// Extended 64-way FP32 natural-log Split-KV reducer with separate n_gpu_splits (<= 63 or <= 64),
// split_stride (e.g. 64), and optional external partial (m_ext, l_ext, u_ext) for Host-RAM
// prefix attention or 3-tier SSD range folding. Safely skips empty sides (-inf, 0, 0).
// Grid: (n_head, T)   Block: 128 (head_dim == 128).
__global__ void __launch_bounds__(128) k_gqa_split_reduce(
    const float* __restrict__ part_o, // [T, n_head, split_stride, head_dim]
    const float* __restrict__ part_m, // [T, n_head, split_stride]
    const float* __restrict__ part_l, // [T, n_head, split_stride]
    float* __restrict__ out,          // [T, n_head, head_dim]
    int n_head, int head_dim,
    int n_gpu_splits, int split_stride,
    const float* __restrict__ ext_o,  // [T, n_head, head_dim] or nullptr (u_ext)
    const float* __restrict__ ext_m,  // [T, n_head] or nullptr (m_ext, natural log)
    const float* __restrict__ ext_l)  // [T, n_head] or nullptr (l_ext)
{
    const int h   = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int d   = static_cast<int>(threadIdx.x);
    const int n_sp = min(n_gpu_splits, 64);
    const size_t rh = static_cast<size_t>(row) * n_head + h;
    const size_t base = rh * static_cast<size_t>(split_stride);
    const bool has_ext = (ext_o != nullptr && ext_m != nullptr && ext_l != nullptr);

    __shared__ float sm[64], sl[64], sw[64], s_wext, s_inv_denom;
    if (d < n_sp) {
        sm[d] = part_m[base + d];
        sl[d] = part_l[base + d];
    }
    __syncthreads();

    if (d == 0) {
        float mx = -INFINITY;
        for (int s = 0; s < n_sp; ++s) {
            const float ms = sm[s];
            const float ls = sl[s];
            if (ms > -INFINITY && !isnan(ms) && ls > 0.0f) {
                mx = fmaxf(mx, ms);
            }
        }
        float me = -INFINITY;
        float le = 0.0f;
        bool ext_valid = false;
        if (has_ext) {
            me = ext_m[rh];
            le = ext_l[rh];
            if (me > -INFINITY && !isnan(me) && le > 0.0f) {
                ext_valid = true;
                mx = fmaxf(mx, me);
            }
        }
        float denom = 0.0f;
        for (int s = 0; s < n_sp; ++s) {
            const float ms = sm[s];
            const float ls = sl[s];
            const float ws = (mx > -INFINITY && ms > -INFINITY && !isnan(ms) && ls > 0.0f)
                ? expf(ms - mx) : 0.0f;
            sw[s] = ws;
            denom = fmaf(ls, ws, denom);
        }
        const float w_ext = (ext_valid && mx > -INFINITY) ? expf(me - mx) : 0.0f;
        s_wext = w_ext;
        denom = fmaf(le, w_ext, denom);
        s_inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    }
    __syncthreads();

    if (d < head_dim) {
        float v = 0.0f;
        for (int s = 0; s < n_sp; ++s) {
            const float ws = sw[s];
            if (ws != 0.0f) {
                v = fmaf(part_o[(base + s) * head_dim + d], ws, v);
            }
        }
        const float w_ext = s_wext;
        if (w_ext != 0.0f) {
            v = fmaf(ext_o[rh * head_dim + d], w_ext, v);
        }
        out[rh * head_dim + d] = v * s_inv_denom;
    }
}

inline void launch_gqa_split_reduce(
    const float* part_o, const float* part_m, const float* part_l,
    float* out, int T, int n_head, int head_dim,
    int n_gpu_splits, int split_stride, cudaStream_t stream,
    const float* ext_o = nullptr, const float* ext_m = nullptr, const float* ext_l = nullptr) {
    if (T <= 0 || n_head <= 0 || head_dim <= 0) return;
    const int sp_stride = (split_stride > 0) ? split_stride : n_gpu_splits;
    k_gqa_split_reduce<<<dim3(static_cast<unsigned>(n_head), static_cast<unsigned>(T)), 128, 0, stream>>>(
        part_o, part_m, part_l, out, n_head, head_dim,
        n_gpu_splits, sp_stride, ext_o, ext_m, ext_l);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1200)
#define GLIMMER_GQA_SPLIT_LB __launch_bounds__(256, 2)
#else
#define GLIMMER_GQA_SPLIT_LB __launch_bounds__(256)
#endif

// Split-KV + GQA-16 FP16 attention (Stage 1). Reuses k_gqa_attention_q8_split_s2.
// Uses FP16 SMEM staging (kTileP=32), kRowTile=2 (<=64 regs -> 67% SM120 occupancy, 512 CTAs),
// base-2 exp2f (default IEEE exact; opt-in FAST_EX2=true via GLIMMER_FAST_EXP2=1), and lazy rescaling.
template <int kRowTile = 2, bool FAST_EX2 = false>
__global__ void GLIMMER_GQA_SPLIT_LB k_gqa_attention_fp16_split_s1(
    const float* __restrict__ q,
    const __half* __restrict__ cache_k, const __half* __restrict__ cache_v,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, bool causal, float scale, int num_splits,
    int split_stride = 0,
    const uint16_t* __restrict__ d_tree_mask = nullptr,
    const int32_t* __restrict__ d_tree_depth = nullptr) {
    constexpr int kWarps = 8, kWidth = 128, kHeadsPerWarp = 2, kTileP = 32;
    constexpr float kLog2e = 1.4426950408889634074f;
    constexpr float kLn2   = 0.6931471805599453094f;
    const int sp_stride = (split_stride > 0) ? split_stride : num_splits;
    const float scale2 = scale * kLog2e;
    const int pos0 = *d_pos;
    const int kvh  = blockIdx.x;
    const int row0 = blockIdx.y * kRowTile;
    const int sp   = blockIdx.z;
    const int tile_r = min(kRowTile, T - row0);
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kv_mask = sw_pow2_mask(kv_cap);

    const int min_end_p = causal ? (d_tree_mask ? (pos0 + 1) : (pos0 + row0 + 1)) : pos0;
    const int max_end_p = causal ? (pos0 + row0 + tile_r) : pos0;
    const int min_p0 = (sw_win > 0 && min_end_p > sw_win) ? (min_end_p - sw_win) : 0;
    const int n_pos_tile = max(0, max_end_p - min_p0);
    const int chunk_sz = (n_pos_tile + num_splits - 1) / num_splits;
    const int sp_start = sp * chunk_sz;
    const int sp_end   = min(sp_start + chunk_sz, n_pos_tile);

    if (sp_start >= sp_end) {
        if (lane == 0) {
#pragma unroll
            for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
                const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
#pragma unroll
                for (int r = 0; r < kRowTile; ++r) {
                    if (r < tile_r) {
                        const size_t ml_off = (static_cast<size_t>(row0 + r) * n_head + h) * sp_stride + sp;
                        part_m[ml_off] = -INFINITY;
                        part_l[ml_off] = 0.0f;
                    }
                }
            }
        }
        return;
    }

    float qv[kHeadsPerWarp][kRowTile][4];
    float acc[kHeadsPerWarp][kRowTile][4];
    float m[kHeadsPerWarp][kRowTile];
    float ls[kHeadsPerWarp][kRowTile];
#pragma unroll
    for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
        const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
#pragma unroll
        for (int r = 0; r < kRowTile; ++r) {
            m[hq][r] = -INFINITY;
            ls[hq][r] = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                qv[hq][r][j] = (r < tile_r)
                    ? (q[(static_cast<size_t>(row0 + r) * n_head + h) * kWidth + 4 * lane + j] * scale2)
                    : 0.0f;
                acc[hq][r][j] = 0.0f;
            }
        }
    }

    __shared__ __align__(16) __half s_k[kTileP][kWidth];
    __shared__ __align__(16) __half s_v[kTileP][kWidth];

    for (int p_base = sp_start; p_base < sp_end; p_base += kTileP) {
        const int tile_n = min(kTileP, sp_end - p_base);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#pragma unroll
#else
#pragma unroll 1
#endif
        for (int sub = 0; sub < 4; ++sub) {
            const int tp = sub * kWarps + warp;
            if (tp < tile_n) {
                const int abs_k = min_p0 + p_base + tp;
                const int c = sw_slot_fast(abs_k, kv_cap, kv_mask);
                const size_t off = (static_cast<size_t>(c) * n_kv + kvh) * kWidth + 4 * lane;
                *reinterpret_cast<uint2*>(&s_k[tp][4 * lane]) = glimmer_ldcs_u2(reinterpret_cast<const uint2*>(cache_k + off));
                *reinterpret_cast<uint2*>(&s_v[tp][4 * lane]) = glimmer_ldcs_u2(reinterpret_cast<const uint2*>(cache_v + off));
            }
        }
        __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1200)
#pragma unroll 1
#endif
        for (int tp = 0; tp < tile_n; ++tp) {
            const int abs_k = min_p0 + p_base + tp;
            const uint2 ku = *reinterpret_cast<const uint2*>(&s_k[tp][4 * lane]);
            const uint2 vu = *reinterpret_cast<const uint2*>(&s_v[tp][4 * lane]);
            const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&ku.x));
            const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&ku.y));
            const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vu.x));
            const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vu.y));
#pragma unroll
            for (int r = 0; r < kRowTile; ++r) {
                if (r >= tile_r) continue;
                const int end_p_r = causal ? (pos0 + row0 + r + 1) : pos0;
                const int log_end_r = (causal && d_tree_depth) ? (pos0 + d_tree_depth[row0 + r] + 1) : end_p_r;
                const int p0_r = (sw_win > 0 && log_end_r > sw_win) ? (log_end_r - sw_win) : 0;
                if (abs_k < p0_r || abs_k >= end_p_r) continue;
                if (d_tree_mask != nullptr && abs_k >= pos0) {
                    const int rel_k = abs_k - pos0;
                    if (rel_k >= 16 || (((d_tree_mask[row0 + r] >> rel_k) & 1u) == 0u)) continue;
                }
#pragma unroll
                for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
                    const float d = fmaf(qv[hq][r][0], kf0.x,
                                    fmaf(qv[hq][r][1], kf0.y,
                                    fmaf(qv[hq][r][2], kf1.x, qv[hq][r][3] * kf1.y)));
                    const float s = lane_sum(d);
                    const float cur_m = m[hq][r];
                    if (s > cur_m) {
                        const float corr = (cur_m > -INFINITY) ? attn_exp2(cur_m - s, FAST_EX2) : 0.0f;
                        ls[hq][r] = ls[hq][r] * corr + 1.0f;
                        m[hq][r]  = s;
                        acc[hq][r][0] = fmaf(acc[hq][r][0], corr, vf0.x);
                        acc[hq][r][1] = fmaf(acc[hq][r][1], corr, vf0.y);
                        acc[hq][r][2] = fmaf(acc[hq][r][2], corr, vf1.x);
                        acc[hq][r][3] = fmaf(acc[hq][r][3], corr, vf1.y);
                    } else {
                        const float e = attn_exp2(s - cur_m, FAST_EX2);
                        ls[hq][r] += e;
                        acc[hq][r][0] = fmaf(e, vf0.x, acc[hq][r][0]);
                        acc[hq][r][1] = fmaf(e, vf0.y, acc[hq][r][1]);
                        acc[hq][r][2] = fmaf(e, vf1.x, acc[hq][r][2]);
                        acc[hq][r][3] = fmaf(e, vf1.y, acc[hq][r][3]);
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
        const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
#pragma unroll
        for (int r = 0; r < kRowTile; ++r) {
            if (r >= tile_r) continue;
            const size_t ml_off = (static_cast<size_t>(row0 + r) * n_head + h) * sp_stride + sp;
            if (lane == 0) {
                part_m[ml_off] = (m[hq][r] > -INFINITY) ? (m[hq][r] * kLn2) : -INFINITY;
                part_l[ml_off] = ls[hq][r];
            }
            float4 ov = {acc[hq][r][0], acc[hq][r][1], acc[hq][r][2], acc[hq][r][3]};
            *reinterpret_cast<float4*>(part_o + ml_off * kWidth + 4 * lane) = ov;
        }
    }
}

// Opt-in 8-warp (256-thread, kRowTile=2, kHeadsPerWarp=2) Split-KV FP16 attention (Stage 1)
// using 4-key butterfly reduce-scatter and 16-key warp-parallel online softmax (two 16-key sub-tiles per 32-key SMEM tile).
template <bool FAST_EX2 = false>
__global__ void GLIMMER_GQA_SPLIT_FP16_RS_LB k_gqa_attention_fp16_split_s1_rs(
    const float* __restrict__ q,
    const __half* __restrict__ cache_k, const __half* __restrict__ cache_v,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, bool causal, float scale, int num_splits,
    int split_stride = 0) {
    constexpr int kWarps = 8, kWidth = 128, kHeadsPerWarp = 2, kRowTile = 2, kTileP = 32;
    constexpr float kLog2e = 1.4426950408889634074f;
    constexpr float kLn2   = 0.6931471805599453094f;
    const int sp_stride = (split_stride > 0) ? split_stride : num_splits;
    const float scale2 = scale * kLog2e;
    const int pos0 = *d_pos;
    const int kvh  = blockIdx.x;
    const int row0 = blockIdx.y * kRowTile;
    const int sp   = blockIdx.z;
    const int tile_r = min(kRowTile, T - row0);
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kv_mask = sw_pow2_mask(kv_cap);

    const int min_end_p = causal ? (pos0 + row0 + 1) : pos0;
    const int max_end_p = causal ? (pos0 + row0 + tile_r) : pos0;
    const int min_p0 = (sw_win > 0 && min_end_p > sw_win) ? (min_end_p - sw_win) : 0;
    const int n_pos_tile = max(0, max_end_p - min_p0);
    const int chunk_sz = (n_pos_tile + num_splits - 1) / num_splits;
    const int sp_start = sp * chunk_sz;
    const int sp_end   = min(sp_start + chunk_sz, n_pos_tile);

    if (sp_start >= sp_end) {
        if (lane == 0) {
#pragma unroll
            for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
                const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
#pragma unroll
                for (int r = 0; r < kRowTile; ++r) {
                    if (r < tile_r) {
                        const size_t ml_off = (static_cast<size_t>(row0 + r) * n_head + h) * sp_stride + sp;
                        part_m[ml_off] = -INFINITY;
                        part_l[ml_off] = 0.0f;
                    }
                }
            }
        }
        return;
    }

    float qv[kHeadsPerWarp][kRowTile][4];
    float acc[kHeadsPerWarp][kRowTile][4];
    float m[kHeadsPerWarp][kRowTile];
    float ls[kHeadsPerWarp][kRowTile];
#pragma unroll
    for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
        const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
#pragma unroll
        for (int r = 0; r < kRowTile; ++r) {
            m[hq][r] = -INFINITY;
            ls[hq][r] = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                qv[hq][r][j] = (r < tile_r)
                    ? (q[(static_cast<size_t>(row0 + r) * n_head + h) * kWidth + 4 * lane + j] * scale2)
                    : 0.0f;
                acc[hq][r][j] = 0.0f;
            }
        }
    }

    __shared__ __align__(16) __half s_k[kTileP][kWidth];
    __shared__ __align__(16) __half s_v[kTileP][kWidth];

    const int end_p0 = causal ? (pos0 + row0 + 1) : pos0;
    const int p0_0 = (sw_win > 0 && end_p0 > sw_win) ? (end_p0 - sw_win) : 0;
    const int end_p1 = causal ? (pos0 + row0 + 2) : pos0;
    const int p0_1 = (sw_win > 0 && end_p1 > sw_win) ? (end_p1 - sw_win) : 0;

    for (int p_base = sp_start; p_base < sp_end; p_base += kTileP) {
        const int tile_n = min(kTileP, sp_end - p_base);
#pragma unroll 1
        for (int sub = 0; sub < 4; ++sub) {
            const int tp = sub * kWarps + warp;
            if (tp < tile_n) {
                const int abs_k = min_p0 + p_base + tp;
                const int c = sw_slot_fast(abs_k, kv_cap, kv_mask);
                const size_t off = (static_cast<size_t>(c) * n_kv + kvh) * kWidth + 4 * lane;
                *reinterpret_cast<uint2*>(&s_k[tp][4 * lane]) = glimmer_ldcs_u2(reinterpret_cast<const uint2*>(cache_k + off));
                *reinterpret_cast<uint2*>(&s_v[tp][4 * lane]) = glimmer_ldcs_u2(reinterpret_cast<const uint2*>(cache_v + off));
            }
        }
        __syncthreads();

#pragma unroll 1
        for (int half_t = 0; half_t < 2; ++half_t) {
            const int t_off = half_t * 16;
            if (t_off >= tile_n) break;
            const int sub_n = min(16, tile_n - t_off);

            auto ld_half4 = [&](const __half (&buf)[kTileP][kWidth], int tp) -> float4 {
                const uint2 u = *reinterpret_cast<const uint2*>(&buf[t_off + tp][4 * lane]);
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
                return make_float4(f0.x, f0.y, f1.x, f1.y);
            };
            gqa_rs_tile16<FAST_EX2>(
                qv, acc, m, ls, sub_n, min_p0 + p_base + t_off, tile_r, lane, p0_0, end_p0, p0_1, end_p1,
                [&](int tp) -> float4 { return ld_half4(s_k, tp); },
                [&](int tp) -> float4 { return ld_half4(s_v, tp); });
        }
        __syncthreads();
    }

#pragma unroll
    for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
        const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
#pragma unroll
        for (int r = 0; r < kRowTile; ++r) {
            if (r >= tile_r) continue;
            const size_t ml_off = (static_cast<size_t>(row0 + r) * n_head + h) * sp_stride + sp;
            if (lane == 0) {
                part_m[ml_off] = (m[hq][r] > -INFINITY) ? (m[hq][r] * kLn2) : -INFINITY;
                part_l[ml_off] = ls[hq][r];
            }
            float4 ov = {acc[hq][r][0], acc[hq][r][1], acc[hq][r][2], acc[hq][r][3]};
            *reinterpret_cast<float4*>(part_o + ml_off * kWidth + 4 * lane) = ov;
        }
    }
}

// Split-KV + GQA-4 non-causal FP16 attention (Stage 1) for DFlash-2 drafter (n_head=32, n_kv=8, head_dim=128).
// Grid: (n_kv=8, (M+1)/2=8, num_splits=8) = 512 CTAs, Block: 256 (8 warps = 4 heads x 2 rows = 1 vector/warp).
// Reuses k_gqa_attention_q8_split_s2 / launch_gqa_split_reduce and w.kv_part_o/m/l with zero extra VRAM.
template <bool FAST_EX2 = false>
__global__ void __launch_bounds__(256) k_gqa4_attention_fp16_split_s1(
    const float* __restrict__ q,
    const __half* __restrict__ cache_k, const __half* __restrict__ cache_v,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    const int* __restrict__ d_kv_len, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, float scale, int num_splits,
    int split_stride = 0, const int* __restrict__ d_min_pos = nullptr) {
    constexpr int kWarps = 8, kWidth = 128, kRowTile = 2, kTileP = 32;
    constexpr float kLog2e = 1.4426950408889634074f;
    constexpr float kLn2   = 0.6931471805599453094f;
    const int sp_stride = (split_stride > 0) ? split_stride : num_splits;
    const float scale2 = scale * kLog2e;
    const int end_p = *d_kv_len;
    const int kvh   = blockIdx.x;
    const int row0  = blockIdx.y * kRowTile;
    const int sp    = blockIdx.z;
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int hq    = warp & 3;  // 0..3 within GQA-4 group
    const int r     = warp >> 2; // 0..1 row
    const int row   = row0 + r;
    const int h     = kvh * 4 + hq;
    const bool row_ok = (row < T);
    const int kv_mask = sw_pow2_mask(kv_cap);

    int p0 = (sw_win > 0 && end_p > sw_win) ? (end_p - sw_win) : 0;
    if (d_min_pos != nullptr) {
        const int mp = min(*d_min_pos, max(0, end_p - 1));
        if (mp > p0) p0 = mp;
    }
    const int n_pos = max(0, end_p - p0);
    const int chunk_sz = (n_pos + num_splits - 1) / num_splits;
    const int sp_start = sp * chunk_sz;
    const int sp_end   = min(sp_start + chunk_sz, n_pos);

    if (sp_start >= sp_end) {
        if (lane == 0 && row_ok) {
            const size_t ml_off = (static_cast<size_t>(row) * n_head + h) * sp_stride + sp;
            part_m[ml_off] = -INFINITY;
            part_l[ml_off] = 0.0f;
        }
        return;
    }

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (row_ok) {
        const float* qp = q + (static_cast<size_t>(row) * n_head + h) * kWidth + 4 * lane;
        const float4 qf = *reinterpret_cast<const float4*>(qp);
        q0 = qf.x * scale2; q1 = qf.y * scale2; q2 = qf.z * scale2; q3 = qf.w * scale2;
    }
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float cur_m = -INFINITY;
    float cur_l = 0.0f;

    __shared__ __align__(16) __half s_k[kTileP][kWidth];
    __shared__ __align__(16) __half s_v[kTileP][kWidth];

    for (int p_base = sp_start; p_base < sp_end; p_base += kTileP) {
        const int tile_n = min(kTileP, sp_end - p_base);
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int tp = sub * kWarps + warp;
            if (tp < tile_n) {
                const int abs_k = p0 + p_base + tp;
                const int c = sw_slot_fast(abs_k, kv_cap, kv_mask);
                const size_t off = (static_cast<size_t>(c) * n_kv + kvh) * kWidth + 4 * lane;
                *reinterpret_cast<uint2*>(&s_k[tp][4 * lane]) = glimmer_ldcs_u2(reinterpret_cast<const uint2*>(cache_k + off));
                *reinterpret_cast<uint2*>(&s_v[tp][4 * lane]) = glimmer_ldcs_u2(reinterpret_cast<const uint2*>(cache_v + off));
            }
        }
        __syncthreads();

        if (row_ok) {
            for (int tp = 0; tp < tile_n; ++tp) {
                const uint2 ku = *reinterpret_cast<const uint2*>(&s_k[tp][4 * lane]);
                const uint2 vu = *reinterpret_cast<const uint2*>(&s_v[tp][4 * lane]);
                const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&ku.x));
                const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&ku.y));
                const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vu.x));
                const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vu.y));
                const float d = fmaf(q0, kf0.x, fmaf(q1, kf0.y, fmaf(q2, kf1.x, q3 * kf1.y)));
                const float s = lane_sum(d);
                if (s > cur_m) {
                    const float corr = (cur_m > -INFINITY) ? attn_exp2(cur_m - s, FAST_EX2) : 0.0f;
                    cur_l = cur_l * corr + 1.0f;
                    cur_m = s;
                    a0 = fmaf(a0, corr, vf0.x);
                    a1 = fmaf(a1, corr, vf0.y);
                    a2 = fmaf(a2, corr, vf1.x);
                    a3 = fmaf(a3, corr, vf1.y);
                } else {
                    const float e = attn_exp2(s - cur_m, FAST_EX2);
                    cur_l += e;
                    a0 = fmaf(e, vf0.x, a0);
                    a1 = fmaf(e, vf0.y, a1);
                    a2 = fmaf(e, vf1.x, a2);
                    a3 = fmaf(e, vf1.y, a3);
                }
            }
        }
        __syncthreads();
    }

    if (row_ok) {
        const size_t ml_off = (static_cast<size_t>(row) * n_head + h) * sp_stride + sp;
        if (lane == 0) {
            part_m[ml_off] = (cur_m > -INFINITY) ? (cur_m * kLn2) : -INFINITY;
            part_l[ml_off] = cur_l;
        }
        *reinterpret_cast<float4*>(part_o + ml_off * kWidth + 4 * lane) = make_float4(a0, a1, a2, a3);
    }
}

// Forward declarations for block-32 Q5_0/Q4_0 helpers defined below.
__host__ __device__ __forceinline__ int kvq_stride(int n_kv, int head_dim, bool is_q5);
__device__ __forceinline__ float kvq_ld_elem(const uint8_t* blk, int j, bool is_q5);
__device__ __forceinline__ float kvq_ld_elem_cs(const uint8_t* blk, int j, bool is_q5);

// Split-KV + GQA-16 Q5_0 / Q4_0 attention (Stage 1). Reuses k_gqa_attention_q8_split_s2 / launch_gqa_split_reduce.
template <bool IS_Q5, int kRowTile = 2, bool FAST_EX2 = false>
__global__ void GLIMMER_GQA_SPLIT_LB k_gqa_attention_kvq_split_s1(
    const float* __restrict__ q,
    const uint8_t* __restrict__ cache_k, const uint8_t* __restrict__ cache_v,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, bool causal, float scale, int num_splits,
    int split_stride = 0) {
    constexpr int kWarps = 8, kWidth = 128, kHeadsPerWarp = 2, kTileP = 16;
    constexpr int BLK_BYTES = IS_Q5 ? 22 : 18;
    constexpr float kLog2e = 1.4426950408889634074f;
    constexpr float kLn2   = 0.6931471805599453094f;
    const int sp_stride = (split_stride > 0) ? split_stride : num_splits;
    const float scale2 = scale * kLog2e;
    const int pos0 = *d_pos;
    const int kvh  = blockIdx.x;
    const int row0 = blockIdx.y * kRowTile;
    const int sp   = blockIdx.z;
    const int tile_r = min(kRowTile, T - row0);
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kv_mask = sw_pow2_mask(kv_cap);

    const int stride = kvq_stride(n_kv, head_dim, IS_Q5);
    const int blk_base = kvh * (head_dim >> 5);
    const int min_end_p = causal ? (pos0 + row0 + 1) : pos0;
    const int max_end_p = causal ? (pos0 + row0 + tile_r) : pos0;
    const int min_p0 = (sw_win > 0 && min_end_p > sw_win) ? (min_end_p - sw_win) : 0;
    const int n_pos_tile = max(0, max_end_p - min_p0);
    const int chunk_sz = (n_pos_tile + num_splits - 1) / num_splits;
    const int sp_start = sp * chunk_sz;
    const int sp_end   = min(sp_start + chunk_sz, n_pos_tile);

    if (sp_start >= sp_end) {
        if (lane == 0) {
#pragma unroll
            for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
                const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
#pragma unroll
                for (int r = 0; r < kRowTile; ++r) {
                    if (r < tile_r) {
                        const size_t ml_off = (static_cast<size_t>(row0 + r) * n_head + h) * sp_stride + sp;
                        part_m[ml_off] = -INFINITY;
                        part_l[ml_off] = 0.0f;
                    }
                }
            }
        }
        return;
    }

    float qv[kHeadsPerWarp][kRowTile][4];
    float acc[kHeadsPerWarp][kRowTile][4];
    float m[kHeadsPerWarp][kRowTile];
    float ls[kHeadsPerWarp][kRowTile];
#pragma unroll
    for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
        const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
#pragma unroll
        for (int r = 0; r < kRowTile; ++r) {
            m[hq][r] = -INFINITY;
            ls[hq][r] = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                qv[hq][r][j] = (r < tile_r)
                    ? (q[(static_cast<size_t>(row0 + r) * n_head + h) * kWidth + 4 * lane + j] * scale2)
                    : 0.0f;
                acc[hq][r][j] = 0.0f;
            }
        }
    }

    __shared__ __align__(16) float s_k[kTileP][kWidth];
    __shared__ __align__(16) float s_v[kTileP][kWidth];
    const int grp = (4 * lane) >> 5;
    const int elem0 = (4 * lane) & 31;

    for (int p_base = sp_start; p_base < sp_end; p_base += kTileP) {
        const int tile_n = min(kTileP, sp_end - p_base);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1200)
#pragma unroll 1
#endif
        for (int sub = 0; sub < 2; ++sub) {
            const int tp = sub * kWarps + warp;
            if (tp < tile_n) {
                const int abs_k = min_p0 + p_base + tp;
                const int c = sw_slot_fast(abs_k, kv_cap, kv_mask);
                const uint8_t* kblk = cache_k + static_cast<size_t>(c) * stride + (blk_base + grp) * BLK_BYTES;
                const uint8_t* vblk = cache_v + static_cast<size_t>(c) * stride + (blk_base + grp) * BLK_BYTES;
                float4 kf, vf;
                kf.x = kvq_ld_elem_cs(kblk, elem0 + 0, IS_Q5); kf.y = kvq_ld_elem_cs(kblk, elem0 + 1, IS_Q5);
                kf.z = kvq_ld_elem_cs(kblk, elem0 + 2, IS_Q5); kf.w = kvq_ld_elem_cs(kblk, elem0 + 3, IS_Q5);
                vf.x = kvq_ld_elem_cs(vblk, elem0 + 0, IS_Q5); vf.y = kvq_ld_elem_cs(vblk, elem0 + 1, IS_Q5);
                vf.z = kvq_ld_elem_cs(vblk, elem0 + 2, IS_Q5); vf.w = kvq_ld_elem_cs(vblk, elem0 + 3, IS_Q5);
                *reinterpret_cast<float4*>(&s_k[tp][4 * lane]) = kf;
                *reinterpret_cast<float4*>(&s_v[tp][4 * lane]) = vf;
            }
        }
        __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1200)
#pragma unroll 1
#endif
        for (int tp = 0; tp < tile_n; ++tp) {
            const int abs_k = min_p0 + p_base + tp;
            const float4 kf = *reinterpret_cast<const float4*>(&s_k[tp][4 * lane]);
            const float4 vf = *reinterpret_cast<const float4*>(&s_v[tp][4 * lane]);
#pragma unroll
            for (int r = 0; r < kRowTile; ++r) {
                const int end_p_r = causal ? (pos0 + row0 + r + 1) : pos0;
                const int p0_r = (sw_win > 0 && end_p_r > sw_win) ? (end_p_r - sw_win) : 0;
                if (r >= tile_r || abs_k < p0_r || abs_k >= end_p_r) continue;
#pragma unroll
                for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
                    const float d = fmaf(qv[hq][r][0], kf.x, fmaf(qv[hq][r][1], kf.y, fmaf(qv[hq][r][2], kf.z, qv[hq][r][3] * kf.w)));
                    const float s = lane_sum(d);
                    const float cur_m = m[hq][r];
                    if (s > cur_m) {
                        const float corr = (cur_m > -INFINITY) ? attn_exp2(cur_m - s, FAST_EX2) : 0.0f;
                        ls[hq][r] = ls[hq][r] * corr + 1.0f;
                        m[hq][r]  = s;
                        acc[hq][r][0] = fmaf(acc[hq][r][0], corr, vf.x);
                        acc[hq][r][1] = fmaf(acc[hq][r][1], corr, vf.y);
                        acc[hq][r][2] = fmaf(acc[hq][r][2], corr, vf.z);
                        acc[hq][r][3] = fmaf(acc[hq][r][3], corr, vf.w);
                    } else {
                        const float e = attn_exp2(s - cur_m, FAST_EX2);
                        ls[hq][r] += e;
                        acc[hq][r][0] = fmaf(e, vf.x, acc[hq][r][0]);
                        acc[hq][r][1] = fmaf(e, vf.y, acc[hq][r][1]);
                        acc[hq][r][2] = fmaf(e, vf.z, acc[hq][r][2]);
                        acc[hq][r][3] = fmaf(e, vf.w, acc[hq][r][3]);
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
        const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
#pragma unroll
        for (int r = 0; r < kRowTile; ++r) {
            if (r >= tile_r) continue;
            const size_t ml_off = (static_cast<size_t>(row0 + r) * n_head + h) * sp_stride + sp;
            if (lane == 0) {
                part_m[ml_off] = (m[hq][r] > -INFINITY) ? (m[hq][r] * kLn2) : -INFINITY;
                part_l[ml_off] = ls[hq][r];
            }
            float4 ov = {acc[hq][r][0], acc[hq][r][1], acc[hq][r][2], acc[hq][r][3]};
            *reinterpret_cast<float4*>(part_o + ml_off * kWidth + 4 * lane) = ov;
        }
    }
}

// FP32 online-softmax tiled GQA prefill for Q8_0 KV cache (pre-Ampere fallback; no TC).
// Grid: ((T + 3) / 4, 2 * n_kv), Block: 256 (8 warps). Matches k_gqa_flash_prefill tiling.
__global__ void __launch_bounds__(256) k_gqa_flash_prefill_q8(
    const float* __restrict__ q,
    const int8_t* __restrict__ cache_k, const int8_t* __restrict__ cache_v,
    float* __restrict__ out,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, float scale) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
    const int pos0 = *d_pos;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int row_base = static_cast<int>(blockIdx.x) * 4;
    const int kv_half = static_cast<int>(blockIdx.y);
    const int kv_h = kv_half >> 1;
    const int h_half = (kv_half & 1) * 8;
    const int group = n_head / n_kv;
    const int h_base = kv_h * group + h_half;

    const int row = row_base + (warp >> 1);
    const int h_sub = (warp & 1) * 4;
    const bool row_ok = (row < T);

    const int nv = n_kv * head_dim;
    const int stride = kv8_stride(n_kv, head_dim);

    float q0[4], q1[4], q2[4], q3[4];
    float o0[4] = {0.f, 0.f, 0.f, 0.f};
    float o1[4] = {0.f, 0.f, 0.f, 0.f};
    float o2[4] = {0.f, 0.f, 0.f, 0.f};
    float o3[4] = {0.f, 0.f, 0.f, 0.f};
    float m_max[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float l_sum[4] = {0.f, 0.f, 0.f, 0.f};

    if (row_ok) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float* qr = q + (static_cast<size_t>(row) * n_head + (h_base + h_sub + j)) * head_dim;
            q0[j] = qr[lane];
            q1[j] = qr[lane + 32];
            q2[j] = qr[lane + 64];
            q3[j] = qr[lane + 96];
        }
    }

    const int q_pos = pos0 + row;
    const int my_k_end = q_pos + 1;
    const int my_k_beg = (sw_win > 0 && my_k_end > sw_win) ? (my_k_end - sw_win) : 0;

    const int tile_k_end = pos0 + min(T - 1, row_base + 3) + 1;
    const int min_q_pos = pos0 + row_base + 1;
    const int tile_k_beg = (sw_win > 0 && min_q_pos > sw_win) ? (min_q_pos - sw_win) : 0;

    __shared__ float s_k[32][128];
    __shared__ float s_v[32][128];

    const int kv_mask = sw_pow2_mask(kv_cap);
    for (int kt0 = tile_k_beg; kt0 < tile_k_end; kt0 += 32) {
        const int kt_len = min(32, tile_k_end - kt0);
        for (int idx = tid; idx < kt_len * 32; idx += 256) {
            const int lt = idx >> 5;
            const int lc = idx & 31;
            const int t_abs = kt0 + lt;
            const int slot = sw_slot_fast(t_abs, kv_cap, kv_mask);
            const int8_t* kcell = cache_k + static_cast<size_t>(slot) * stride;
            const int8_t* vcell = cache_v + static_cast<size_t>(slot) * stride;
            const int elem0 = kv_h * head_dim + lc * 4;
            const int grp = elem0 >> 5;
            const float ks = __half2float(reinterpret_cast<const __half*>(kcell + nv)[grp]);
            const float vs = __half2float(reinterpret_cast<const __half*>(vcell + nv)[grp]);
            const char4 kv4 = *reinterpret_cast<const char4*>(kcell + elem0);
            const char4 vv4 = *reinterpret_cast<const char4*>(vcell + elem0);
            s_k[lt][lc * 4 + 0] = static_cast<float>(kv4.x) * ks;
            s_k[lt][lc * 4 + 1] = static_cast<float>(kv4.y) * ks;
            s_k[lt][lc * 4 + 2] = static_cast<float>(kv4.z) * ks;
            s_k[lt][lc * 4 + 3] = static_cast<float>(kv4.w) * ks;
            s_v[lt][lc * 4 + 0] = static_cast<float>(vv4.x) * vs;
            s_v[lt][lc * 4 + 1] = static_cast<float>(vv4.y) * vs;
            s_v[lt][lc * 4 + 2] = static_cast<float>(vv4.z) * vs;
            s_v[lt][lc * 4 + 3] = static_cast<float>(vv4.w) * vs;
        }
        __syncthreads();

        if (row_ok) {
            for (int lt = 0; lt < kt_len; ++lt) {
                const int t_abs = kt0 + lt;
                if (t_abs < my_k_beg || t_abs >= my_k_end) continue;
                const float k0 = s_k[lt][lane];
                const float k1 = s_k[lt][lane + 32];
                const float k2 = s_k[lt][lane + 64];
                const float k3 = s_k[lt][lane + 96];
                const float v0 = s_v[lt][lane];
                const float v1 = s_v[lt][lane + 32];
                const float v2 = s_v[lt][lane + 64];
                const float v3 = s_v[lt][lane + 96];

#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float dot = q0[j] * k0 + q1[j] * k1 + q2[j] * k2 + q3[j] * k3;
                    for (int d = 16; d > 0; d >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, d);
                    const float s = dot * scale;
                    const float m_new = fmaxf(m_max[j], s);
                    const float alpha = expf(m_max[j] - m_new);
                    const float p = expf(s - m_new);
                    l_sum[j] = l_sum[j] * alpha + p;
                    m_max[j] = m_new;
                    o0[j] = o0[j] * alpha + p * v0;
                    o1[j] = o1[j] * alpha + p * v1;
                    o2[j] = o2[j] * alpha + p * v2;
                    o3[j] = o3[j] * alpha + p * v3;
                }
            }
        }
        __syncthreads();
    }

    if (row_ok) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float inv_l = (l_sum[j] > 0.0f) ? (1.0f / l_sum[j]) : 0.0f;
            float* out_r = out + (static_cast<size_t>(row) * n_head + (h_base + h_sub + j)) * head_dim;
            out_r[lane]      = o0[j] * inv_l;
            out_r[lane + 32] = o1[j] * inv_l;
            out_r[lane + 64] = o2[j] * inv_l;
            out_r[lane + 96] = o3[j] * inv_l;
        }
    }
#else
    (void)q; (void)cache_k; (void)cache_v; (void)out; (void)d_pos;
    (void)T; (void)n_head; (void)n_kv; (void)head_dim; (void)sw_win; (void)kv_cap; (void)scale;
#endif
}

// FP32 online-softmax tiled GQA prefill for Q5_0/Q4_0 KV cache (pre-Ampere fallback; no TC).
template <bool IS_Q5>
__global__ void __launch_bounds__(256) k_gqa_flash_prefill_kvq(
    const float* __restrict__ q,
    const uint8_t* __restrict__ cache_k, const uint8_t* __restrict__ cache_v,
    float* __restrict__ out,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, float scale) {
    constexpr int BLK_BYTES = IS_Q5 ? 22 : 18;
    const int pos0 = *d_pos;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int row_base = static_cast<int>(blockIdx.x) * 4;
    const int kv_half = static_cast<int>(blockIdx.y);
    const int kv_h = kv_half >> 1;
    const int h_half = (kv_half & 1) * 8;
    const int group = n_head / n_kv;
    const int h_base = kv_h * group + h_half;

    const int row = row_base + (warp >> 1);
    const int h_sub = (warp & 1) * 4;
    const bool row_ok = (row < T);

    const int stride = kvq_stride(n_kv, head_dim, IS_Q5);
    const int b_base = kv_h * (head_dim >> 5);

    float q0[4], q1[4], q2[4], q3[4];
    float o0[4] = {0.f, 0.f, 0.f, 0.f};
    float o1[4] = {0.f, 0.f, 0.f, 0.f};
    float o2[4] = {0.f, 0.f, 0.f, 0.f};
    float o3[4] = {0.f, 0.f, 0.f, 0.f};
    float m_max[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float l_sum[4] = {0.f, 0.f, 0.f, 0.f};

    if (row_ok) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float* qr = q + (static_cast<size_t>(row) * n_head + (h_base + h_sub + j)) * head_dim;
            q0[j] = qr[lane];
            q1[j] = qr[lane + 32];
            q2[j] = qr[lane + 64];
            q3[j] = qr[lane + 96];
        }
    }

    const int q_pos = pos0 + row;
    const int my_k_end = q_pos + 1;
    const int my_k_beg = (sw_win > 0 && my_k_end > sw_win) ? (my_k_end - sw_win) : 0;

    const int tile_k_end = pos0 + min(T - 1, row_base + 3) + 1;
    const int min_q_pos = pos0 + row_base + 1;
    const int tile_k_beg = (sw_win > 0 && min_q_pos > sw_win) ? (min_q_pos - sw_win) : 0;

    __shared__ float s_k[32][128];
    __shared__ float s_v[32][128];

    const int kv_mask = sw_pow2_mask(kv_cap);
    for (int kt0 = tile_k_beg; kt0 < tile_k_end; kt0 += 32) {
        const int kt_len = min(32, tile_k_end - kt0);
        for (int idx = tid; idx < kt_len * 32; idx += 256) {
            const int lt = idx >> 5;
            const int lc = idx & 31;
            const int t_abs = kt0 + lt;
            const int slot = sw_slot_fast(t_abs, kv_cap, kv_mask);
            const uint8_t* kcell = cache_k + static_cast<size_t>(slot) * stride;
            const uint8_t* vcell = cache_v + static_cast<size_t>(slot) * stride;
            const int d0 = lc * 4;
            const int blk = b_base + (d0 >> 5);
            const int jj0 = d0 & 31;
            const uint8_t* kblk = kcell + blk * BLK_BYTES;
            const uint8_t* vblk = vcell + blk * BLK_BYTES;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                s_k[lt][d0 + j] = kvq_ld_elem(kblk, jj0 + j, IS_Q5);
                s_v[lt][d0 + j] = kvq_ld_elem(vblk, jj0 + j, IS_Q5);
            }
        }
        __syncthreads();

        if (row_ok) {
            for (int lt = 0; lt < kt_len; ++lt) {
                const int t_abs = kt0 + lt;
                if (t_abs < my_k_beg || t_abs >= my_k_end) continue;
                const float k0 = s_k[lt][lane];
                const float k1 = s_k[lt][lane + 32];
                const float k2 = s_k[lt][lane + 64];
                const float k3 = s_k[lt][lane + 96];
                const float v0 = s_v[lt][lane];
                const float v1 = s_v[lt][lane + 32];
                const float v2 = s_v[lt][lane + 64];
                const float v3 = s_v[lt][lane + 96];

#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float dot = q0[j] * k0 + q1[j] * k1 + q2[j] * k2 + q3[j] * k3;
                    for (int d = 16; d > 0; d >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, d);
                    const float s = dot * scale;
                    const float m_new = fmaxf(m_max[j], s);
                    const float alpha = expf(m_max[j] - m_new);
                    const float p = expf(s - m_new);
                    l_sum[j] = l_sum[j] * alpha + p;
                    m_max[j] = m_new;
                    o0[j] = o0[j] * alpha + p * v0;
                    o1[j] = o1[j] * alpha + p * v1;
                    o2[j] = o2[j] * alpha + p * v2;
                    o3[j] = o3[j] * alpha + p * v3;
                }
            }
        }
        __syncthreads();
    }

    if (row_ok) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float inv_l = (l_sum[j] > 0.0f) ? (1.0f / l_sum[j]) : 0.0f;
            float* out_r = out + (static_cast<size_t>(row) * n_head + (h_base + h_sub + j)) * head_dim;
            out_r[lane]      = o0[j] * inv_l;
            out_r[lane + 32] = o1[j] * inv_l;
            out_r[lane + 64] = o2[j] * inv_l;
            out_r[lane + 96] = o3[j] * inv_l;
        }
    }
}


// Tensor Core (mma.m16n8k16) GQA-16:1 FlashAttention-2 prefill for head_dim=128, n_head=32, n_kv=2.
// Q8 variant loads int8 KV + fp16 per-32 scale and dequantizes into SMEM halfs.
__global__ void __launch_bounds__(128) k_gqa_flash_tc_prefill_q8(
    const float* __restrict__ q,
    const int8_t* __restrict__ cache_k8, const int8_t* __restrict__ cache_v8,
    float* __restrict__ out,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, float scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int pos0 = *d_pos;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int row_base = static_cast<int>(blockIdx.x) * 4;
    const int row = row_base + warp;
    const int kv_h = static_cast<int>(blockIdx.y);
    const int h_base = kv_h * 16;
    const bool row_ok = (row < T);
    const int nv = n_kv * head_dim;
    const int stride = kv8_stride(n_kv, head_dim);

    uint32_t qa[8][4] = {};
    if (row_ok) {
        const float* q0_ptr = q + (static_cast<size_t>(row) * n_head + (h_base + g)) * head_dim;
        const float* q1_ptr = q + (static_cast<size_t>(row) * n_head + (h_base + g + 8)) * head_dim;
#pragma unroll
        for (int kc = 0; kc < 8; ++kc) {
            const int d0 = kc * 16 + tig * 2;
            const int d1 = d0 + 8;
            qa[kc][0] = pack_h2(q0_ptr[d0], q0_ptr[d0 + 1]);
            qa[kc][1] = pack_h2(q1_ptr[d0], q1_ptr[d0 + 1]);
            qa[kc][2] = pack_h2(q0_ptr[d1], q0_ptr[d1 + 1]);
            qa[kc][3] = pack_h2(q1_ptr[d1], q1_ptr[d1 + 1]);
        }
    }

    float o_acc[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;
    }
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f, l1 = 0.0f;

    const int q_pos = pos0 + row;
    const int my_k_end = q_pos + 1;
    const int my_k_beg = (sw_win > 0 && my_k_end > sw_win) ? (my_k_end - sw_win) : 0;

    const int tile_k_end = pos0 + min(T - 1, row_base + 3) + 1;
    const int min_q_pos = pos0 + row_base + 1;
    const int tile_k_beg = (sw_win > 0 && min_q_pos > sw_win) ? (min_q_pos - sw_win) : 0;

    __shared__ __half s_k[32][136];
    __shared__ __half s_v[32][136];

    const int kv_mask = sw_pow2_mask(kv_cap);
    for (int kt0 = tile_k_beg; kt0 < tile_k_end; kt0 += 32) {
        const int kt_len = min(32, tile_k_end - kt0);
        for (int idx = tid; idx < kt_len * 16; idx += 128) {
            const int lt = idx >> 4;
            const int lc = idx & 15;
            const int t_abs = kt0 + lt;
            const int slot = sw_slot_fast(t_abs, kv_cap, kv_mask);
            const int8_t* kcell = cache_k8 + static_cast<size_t>(slot) * stride;
            const int8_t* vcell = cache_v8 + static_cast<size_t>(slot) * stride;
            const int elem0 = kv_h * head_dim + lc * 8;
            const int grp = elem0 >> 5;
            const float ks = __half2float(reinterpret_cast<const __half*>(kcell + nv)[grp]);
            const float vs = __half2float(reinterpret_cast<const __half*>(vcell + nv)[grp]);
            const int8_t* kp = kcell + elem0;
            const int8_t* vp = vcell + elem0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                s_k[lt][lc * 8 + j] = __float2half_rn(static_cast<float>(kp[j]) * ks);
                s_v[lt][lc * 8 + j] = __float2half_rn(static_cast<float>(vp[j]) * vs);
            }
        }
        __syncthreads();

        if (row_ok) {
            float s_tile[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_tile[nt][0] = s_tile[nt][1] = s_tile[nt][2] = s_tile[nt][3] = 0.0f;
                const int kt_tok = nt * 8 + g;
                const bool kt_valid = (kt_tok < kt_len);
#pragma unroll
                for (int kc = 0; kc < 8; ++kc) {
                    const int d0 = kc * 16 + tig * 2;
                    const int d1 = d0 + 8;
                    const uint32_t b0 = kt_valid ? *reinterpret_cast<const uint32_t*>(&s_k[kt_tok][d0]) : 0u;
                    const uint32_t b1 = kt_valid ? *reinterpret_cast<const uint32_t*>(&s_k[kt_tok][d1]) : 0u;
                    mma_f16_m16n8k16(s_tile[nt], qa[kc][0], qa[kc][1], qa[kc][2], qa[kc][3], b0, b1);
                }
            }

            float tile_m0 = -1e30f, tile_m1 = -1e30f;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int t0_abs = kt0 + nt * 8 + tig * 2;
                const int t1_abs = t0_abs + 1;
                const bool ok0 = (nt * 8 + tig * 2 < kt_len) && (t0_abs >= my_k_beg) && (t0_abs < my_k_end);
                const bool ok1 = (nt * 8 + tig * 2 + 1 < kt_len) && (t1_abs >= my_k_beg) && (t1_abs < my_k_end);
                s_tile[nt][0] = ok0 ? (s_tile[nt][0] * scale) : -1e30f;
                s_tile[nt][1] = ok1 ? (s_tile[nt][1] * scale) : -1e30f;
                s_tile[nt][2] = ok0 ? (s_tile[nt][2] * scale) : -1e30f;
                s_tile[nt][3] = ok1 ? (s_tile[nt][3] * scale) : -1e30f;
                tile_m0 = fmaxf(tile_m0, fmaxf(s_tile[nt][0], s_tile[nt][1]));
                tile_m1 = fmaxf(tile_m1, fmaxf(s_tile[nt][2], s_tile[nt][3]));
            }
            tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffu, tile_m0, 1));
            tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffu, tile_m0, 2));
            tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffu, tile_m1, 1));
            tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffu, tile_m1, 2));

            const float m0_new = fmaxf(m0, tile_m0);
            const float m1_new = fmaxf(m1, tile_m1);
            const float alpha0 = (m0_new > -1e20f) ? expf(m0 - m0_new) : 0.0f;
            const float alpha1 = (m1_new > -1e20f) ? expf(m1 - m1_new) : 0.0f;

            float tile_l0 = 0.0f, tile_l1 = 0.0f;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_tile[nt][0] = (s_tile[nt][0] > -1e20f) ? expf(s_tile[nt][0] - m0_new) : 0.0f;
                s_tile[nt][1] = (s_tile[nt][1] > -1e20f) ? expf(s_tile[nt][1] - m0_new) : 0.0f;
                s_tile[nt][2] = (s_tile[nt][2] > -1e20f) ? expf(s_tile[nt][2] - m1_new) : 0.0f;
                s_tile[nt][3] = (s_tile[nt][3] > -1e20f) ? expf(s_tile[nt][3] - m1_new) : 0.0f;
                tile_l0 += s_tile[nt][0] + s_tile[nt][1];
                tile_l1 += s_tile[nt][2] + s_tile[nt][3];
            }
            tile_l0 += __shfl_xor_sync(0xffffffffu, tile_l0, 1);
            tile_l0 += __shfl_xor_sync(0xffffffffu, tile_l0, 2);
            tile_l1 += __shfl_xor_sync(0xffffffffu, tile_l1, 1);
            tile_l1 += __shfl_xor_sync(0xffffffffu, tile_l1, 2);

            l0 = l0 * alpha0 + tile_l0;
            l1 = l1 * alpha1 + tile_l1;
            m0 = m0_new;
            m1 = m1_new;

#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o_acc[dt][0] *= alpha0;
                o_acc[dt][1] *= alpha0;
                o_acc[dt][2] *= alpha1;
                o_acc[dt][3] *= alpha1;
            }

#pragma unroll
            for (int kc = 0; kc < 2; ++kc) {
                const int k_base = kc * 16;
                if (k_base >= kt_len) break;
                const uint32_t pa0 = pack_h2(s_tile[kc * 2 + 0][0], s_tile[kc * 2 + 0][1]);
                const uint32_t pa1 = pack_h2(s_tile[kc * 2 + 0][2], s_tile[kc * 2 + 0][3]);
                const uint32_t pa2 = pack_h2(s_tile[kc * 2 + 1][0], s_tile[kc * 2 + 1][1]);
                const uint32_t pa3 = pack_h2(s_tile[kc * 2 + 1][2], s_tile[kc * 2 + 1][3]);
                const int kv0 = k_base + tig * 2;
                const int kv1 = kv0 + 8;
                const bool ok_kv0 = (kv0 + 1 < kt_len);
                const bool ok_kv0_single = (kv0 < kt_len);
                const bool ok_kv1 = (kv1 + 1 < kt_len);
                const bool ok_kv1_single = (kv1 < kt_len);
                const __half zero_h = __float2half(0.0f);
#pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    const int d_col = dt * 8 + g;
                    const uint32_t b0 = ok_kv0 ? pack_h2_raw(s_v[kv0][d_col], s_v[kv0 + 1][d_col])
                                               : (ok_kv0_single ? pack_h2_raw(s_v[kv0][d_col], zero_h) : 0u);
                    const uint32_t b1 = ok_kv1 ? pack_h2_raw(s_v[kv1][d_col], s_v[kv1 + 1][d_col])
                                               : (ok_kv1_single ? pack_h2_raw(s_v[kv1][d_col], zero_h) : 0u);
                    mma_f16_m16n8k16(o_acc[dt], pa0, pa1, pa2, pa3, b0, b1);
                }
            }
        }
        __syncthreads();
    }

    if (row_ok) {
        const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        float* out0 = out + (static_cast<size_t>(row) * n_head + (h_base + g)) * head_dim;
        float* out1 = out + (static_cast<size_t>(row) * n_head + (h_base + g + 8)) * head_dim;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int d_col = dt * 8 + tig * 2;
            out0[d_col]     = o_acc[dt][0] * inv0;
            out0[d_col + 1] = o_acc[dt][1] * inv0;
            out1[d_col]     = o_acc[dt][2] * inv1;
            out1[d_col + 1] = o_acc[dt][3] * inv1;
        }
    }
#else
    (void)q; (void)cache_k8; (void)cache_v8; (void)out; (void)d_pos;
    (void)T; (void)n_head; (void)n_kv; (void)head_dim; (void)sw_win; (void)kv_cap; (void)scale;
#endif
}

// ---- Block-32 Q5_0 (22 B/blk, 176 B/tok) & Q4_0 (18 B/blk, 144 B/tok) KV cache (native block-32 layout).
__host__ __device__ __forceinline__ int kvq_stride(int n_kv, int head_dim, bool is_q5) {
    return (n_kv * head_dim / 32) * (is_q5 ? 22 : 18);
}

__device__ __forceinline__ float kvq_ld_elem(const uint8_t* blk, int j, bool is_q5) {
    const float d = __half2float(__ushort_as_half(
        static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8)));
    if (is_q5) {
        const uint32_t qh = static_cast<uint32_t>(blk[2]) |
                            (static_cast<uint32_t>(blk[3]) << 8) |
                            (static_cast<uint32_t>(blk[4]) << 16) |
                            (static_cast<uint32_t>(blk[5]) << 24);
        const uint8_t qb = blk[6 + (j & 15)];
        const int nib = (j < 16) ? (qb & 0xF) : (qb >> 4);
        const int hi = static_cast<int>((qh >> j) & 1u) << 4;
        return static_cast<float>((nib | hi) - 16) * d;
    } else {
        const uint8_t qb = blk[2 + (j & 15)];
        const int nib = (j < 16) ? (qb & 0xF) : (qb >> 4);
        return static_cast<float>(nib - 8) * d;
    }
}

__device__ __forceinline__ float kvq_ld_elem_cs(const uint8_t* blk, int j, bool is_q5) {
    const float d = __half2float(__ushort_as_half(
        static_cast<uint16_t>(glimmer_ldcs_u8(blk + 0)) |
        (static_cast<uint16_t>(glimmer_ldcs_u8(blk + 1)) << 8)));
    if (is_q5) {
        const uint32_t qh = static_cast<uint32_t>(glimmer_ldcs_u8(blk + 2)) |
                            (static_cast<uint32_t>(glimmer_ldcs_u8(blk + 3)) << 8) |
                            (static_cast<uint32_t>(glimmer_ldcs_u8(blk + 4)) << 16) |
                            (static_cast<uint32_t>(glimmer_ldcs_u8(blk + 5)) << 24);
        const uint8_t qb = glimmer_ldcs_u8(blk + 6 + (j & 15));
        const int nib = (j < 16) ? (qb & 0xF) : (qb >> 4);
        const int hi = static_cast<int>((qh >> j) & 1u) << 4;
        return static_cast<float>((nib | hi) - 16) * d;
    } else {
        const uint8_t qb = glimmer_ldcs_u8(blk + 2 + (j & 15));
        const int nib = (j < 16) ? (qb & 0xF) : (qb >> 4);
        return static_cast<float>(nib - 8) * d;
    }
}

template <bool IS_Q5>
__global__ void k_qk_norm_rope_kvq(
    float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ q_norm, const float* __restrict__ k_norm,
    uint8_t* __restrict__ cache_k, uint8_t* __restrict__ cache_v,
    const int* __restrict__ d_pos, int n_head, int n_kv, int head_dim,
    float eps, float rope_base, bool use_rope, int sw_win,
    bool interleaved_rope = true,
    const int32_t* __restrict__ d_tree_depth = nullptr) {
    const int pos0 = *d_pos;
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x; // 0..63 for head_dim=128
    const bool is_q = (q != nullptr && h < n_head);
    const int kv_h = (q != nullptr) ? (h - n_head) : h;
    const int half_d = head_dim >> 1;
    const int i0 = interleaved_rope ? (2 * tid) : tid;
    const int i1 = interleaved_rope ? (2 * tid + 1) : (tid + half_d);

    float x0, x1;
    if (is_q) {
        float* qr = q + (static_cast<size_t>(row) * n_head + h) * head_dim;
        x0 = qr[i0]; x1 = qr[i1];
    } else {
        const float* kr = k + (static_cast<size_t>(row) * n_kv + kv_h) * head_dim;
        x0 = kr[i0]; x1 = kr[i1];
    }

    float sq = x0 * x0 + x1 * x1;
    __shared__ float warp_sq[2];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d);
    if (lane == 0) warp_sq[warp] = sq;
    __syncthreads();
    if (tid == 0) warp_sq[0] = rsqrtf((warp_sq[0] + warp_sq[1]) / static_cast<float>(head_dim) + eps);
    __syncthreads();
    const float inv = warp_sq[0];

    const float* nw = is_q ? q_norm : k_norm;
    x0 = x0 * inv * nw[i0];
    x1 = x1 * inv * nw[i1];

    if (use_rope) {
        const float freq = rope_inv_freq(tid, head_dim, rope_base);
        float sn, cs;
        const int rope_pos = d_tree_depth ? (pos0 + d_tree_depth[row]) : (pos0 + row);
        rope_sincos(rope_pos, freq, sn, cs);
        const float rx0 = x0 * cs - x1 * sn;
        const float rx1 = x0 * sn + x1 * cs;
        x0 = rx0; x1 = rx1;
    }

    if (is_q) {
        float* qr = q + (static_cast<size_t>(row) * n_head + h) * head_dim;
        qr[i0] = x0; qr[i1] = x1;
    } else {
        __shared__ float s_kbuf[128];
        __shared__ float s_vbuf[128];
        const float* vr = v + (static_cast<size_t>(row) * n_kv + kv_h) * head_dim;
        s_kbuf[i0] = x0; s_kbuf[i1] = x1;
        s_vbuf[i0] = vr[i0]; s_vbuf[i1] = vr[i1];
        __syncthreads();

        const int abs_pos = pos0 + row;
        const int slot = sw_slot_fast(abs_pos, sw_win, sw_pow2_mask(sw_win));
        constexpr int BLK_BYTES = IS_Q5 ? 22 : 18;
        const int stride = kvq_stride(n_kv, head_dim, IS_Q5);
        const int b_base = kv_h * (head_dim >> 5);
        uint8_t* kcell = cache_k + static_cast<size_t>(slot) * stride;
        uint8_t* vcell = cache_v + static_cast<size_t>(slot) * stride;

        // 2 warps (64 threads) encode 4 blocks of 32 elements (2 blocks per warp, sequential)
        for (int pass = 0; pass < 2; ++pass) {
            const int grp = warp * 2 + pass; // 0..3 within head_dim=128
            const int j = lane;              // 0..31
            auto quant_blk = [&](const float* sbuf, uint8_t* cell) {
                const float xf = sbuf[grp * 32 + j];
                float vmax = xf;
                int vidx = j;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float o = __shfl_xor_sync(0xffffffffu, vmax, off);
                    const int oi = __shfl_xor_sync(0xffffffffu, vidx, off);
                    if (IS_Q5) {
                        if (fabsf(o) > fabsf(vmax) || (fabsf(o) == fabsf(vmax) && oi < vidx)) { vmax = o; vidx = oi; }
                    } else {
                        if (fabsf(o) > fabsf(vmax) || (fabsf(o) == fabsf(vmax) && o > vmax)) { vmax = o; vidx = oi; }
                    }
                }
                const float d = IS_Q5 ? (vmax / -16.0f) : (vmax * -0.125f);
                const float id = (d != 0.0f) ? __frcp_rn(d) : 0.0f;
                int xi;
                if (IS_Q5) {
                    xi = min(31, max(0, static_cast<int>(__fadd_rn(__fmul_rn(xf, id), 16.5f))));
                } else {
                    xi = min(15, max(0, __float2int_rn(xf * id + 8.0f)));
                }
                const int xi_hi = __shfl_down_sync(0xffffffffu, xi, 16);
                uint8_t* dst = cell + (b_base + grp) * BLK_BYTES;
                if (j == 0) {
                    const uint16_t dh = __half_as_ushort(__float2half_rn(d));
                    dst[0] = static_cast<uint8_t>(dh & 0xFFu);
                    dst[1] = static_cast<uint8_t>(dh >> 8);
                }
                if (IS_Q5) {
                    uint32_t qh = (static_cast<uint32_t>(xi >> 4) & 1u) << j;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) qh |= __shfl_xor_sync(0xffffffffu, qh, off);
                    if (j < 4) dst[2 + j] = static_cast<uint8_t>(qh >> (8 * j));
                    if (j < 16) dst[6 + j] = static_cast<uint8_t>((xi & 0xF) | ((xi_hi & 0xF) << 4));
                } else {
                    if (j < 16) dst[2 + j] = static_cast<uint8_t>((xi & 0xF) | ((xi_hi & 0xF) << 4));
                }
            };
            quant_blk(s_kbuf, kcell);
            quant_blk(s_vbuf, vcell);
        }
    }
}

template <bool IS_Q5>
__global__ void k_gqa_attention_kvq_w(
    const float* __restrict__ q,
    const uint8_t* __restrict__ cache_k, const uint8_t* __restrict__ cache_v,
    float* __restrict__ out,
    const int* __restrict__ d_pos, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, bool causal, float scale) {
    constexpr int kWarps = 8, kWidth = 128;
    constexpr int BLK_BYTES = IS_Q5 ? 22 : 18;
    const int pos0 = *d_pos;
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    const int kvh = h / (n_head / n_kv);
    const int stride = kvq_stride(n_kv, head_dim, IS_Q5);
    const int b_base = kvh * (head_dim >> 5);
    const int pos = pos0 + row;
    const int end_p = causal ? (pos + 1) : pos0;
    const int p0 = (sw_win > 0 && end_p > sw_win) ? (end_p - sw_win) : 0;
    const int n_pos = end_p - p0;
    const size_t qoff = (static_cast<size_t>(row) * n_head + h) * head_dim;
    const float* qh = q + qoff;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    float qv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) qv[j] = qh[4 * lane + j];

    float l = 0.0f, m = -INFINITY, a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int blk_idx = b_base + ((4 * lane) >> 5);
    const int j0 = (4 * lane) & 31;
    const int kv_mask = sw_pow2_mask(kv_cap);
    for (int p = warp; p < n_pos; p += kWarps) {
        const int c = sw_slot_fast(p0 + p, kv_cap, kv_mask);
        const uint8_t* kblk = cache_k + static_cast<size_t>(c) * stride + blk_idx * BLK_BYTES;
        float d = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) d += qv[j] * kvq_ld_elem(kblk, j0 + j, IS_Q5);
        const float s = lane_sum(d) * scale;
        const float nm = fmaxf(m, s), corr = expf(m - nm), e = expf(s - nm);
        l = l * corr + e;
        m = nm;
        const uint8_t* vblk = cache_v + static_cast<size_t>(c) * stride + blk_idx * BLK_BYTES;
#pragma unroll
        for (int j = 0; j < 4; ++j) a[j] = a[j] * corr + e * kvq_ld_elem(vblk, j0 + j, IS_Q5);
    }

    __shared__ float sh[kWarps][kWidth], sm[kWarps], sl[kWarps], sw[kWarps];
#pragma unroll
    for (int j = 0; j < 4; ++j) sh[warp][4 * lane + j] = a[j];
    if (lane == 0) { sm[warp] = m; sl[warp] = l; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = sm[0], denom = 0.0f;
#pragma unroll
        for (int w = 1; w < kWarps; ++w) mx = fmaxf(mx, sm[w]);
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            sw[w] = (sm[w] > -INFINITY) ? expf(sm[w] - mx) : 0.0f;
            denom += sl[w] * sw[w];
        }
        sl[0] = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    }
    __syncthreads();
    if (threadIdx.x < kWidth) {
        const int d = threadIdx.x;
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) v += sh[w][d] * sw[w];
        out[qoff + d] = v * sl[0];
    }
}

template <bool IS_Q5>
__global__ void __launch_bounds__(128) k_gqa_flash_tc_prefill_kvq(
    const float* __restrict__ q,
    const uint8_t* __restrict__ cache_k, const uint8_t* __restrict__ cache_v,
    float* __restrict__ out,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, float scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BLK_BYTES = IS_Q5 ? 22 : 18;
    const int pos0 = *d_pos;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int row_base = static_cast<int>(blockIdx.x) * 4;
    const int row = row_base + warp;
    const int kv_h = static_cast<int>(blockIdx.y);
    const int h_base = kv_h * 16;
    const bool row_ok = (row < T);
    const int stride = kvq_stride(n_kv, head_dim, IS_Q5);
    const int b_base = kv_h * (head_dim >> 5);

    uint32_t qa[8][4] = {};
    if (row_ok) {
        const float* q0_ptr = q + (static_cast<size_t>(row) * n_head + (h_base + g)) * head_dim;
        const float* q1_ptr = q + (static_cast<size_t>(row) * n_head + (h_base + g + 8)) * head_dim;
#pragma unroll
        for (int kc = 0; kc < 8; ++kc) {
            const int d0 = kc * 16 + tig * 2;
            const int d1 = d0 + 8;
            qa[kc][0] = pack_h2(q0_ptr[d0], q0_ptr[d0 + 1]);
            qa[kc][1] = pack_h2(q1_ptr[d0], q1_ptr[d0 + 1]);
            qa[kc][2] = pack_h2(q0_ptr[d1], q0_ptr[d1 + 1]);
            qa[kc][3] = pack_h2(q1_ptr[d1], q1_ptr[d1 + 1]);
        }
    }

    float o_acc[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;
    }
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f, l1 = 0.0f;

    const int q_pos = pos0 + row;
    const int my_k_end = q_pos + 1;
    const int my_k_beg = (sw_win > 0 && my_k_end > sw_win) ? (my_k_end - sw_win) : 0;

    const int tile_k_end = pos0 + min(T - 1, row_base + 3) + 1;
    const int min_q_pos = pos0 + row_base + 1;
    const int tile_k_beg = (sw_win > 0 && min_q_pos > sw_win) ? (min_q_pos - sw_win) : 0;

    __shared__ __half s_k[32][136];
    __shared__ __half s_v[32][136];

    const int kv_mask = sw_pow2_mask(kv_cap);
    for (int kt0 = tile_k_beg; kt0 < tile_k_end; kt0 += 32) {
        const int kt_len = min(32, tile_k_end - kt0);
        for (int idx = tid; idx < kt_len * 16; idx += 128) {
            const int lt = idx >> 4;
            const int lc = idx & 15;
            const int t_abs = kt0 + lt;
            const int slot = sw_slot_fast(t_abs, kv_cap, kv_mask);
            const int elem0 = lc * 8;
            const int blk_idx = b_base + (elem0 >> 5);
            const int j0 = elem0 & 31;
            const uint8_t* kblk = cache_k + static_cast<size_t>(slot) * stride + blk_idx * BLK_BYTES;
            const uint8_t* vblk = cache_v + static_cast<size_t>(slot) * stride + blk_idx * BLK_BYTES;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                s_k[lt][elem0 + j] = __float2half_rn(kvq_ld_elem(kblk, j0 + j, IS_Q5));
                s_v[lt][elem0 + j] = __float2half_rn(kvq_ld_elem(vblk, j0 + j, IS_Q5));
            }
        }
        __syncthreads();

        if (row_ok) {
            float s_tile[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_tile[nt][0] = s_tile[nt][1] = s_tile[nt][2] = s_tile[nt][3] = 0.0f;
                const int kt_tok = nt * 8 + g;
                const bool kt_valid = (kt_tok < kt_len);
#pragma unroll
                for (int kc = 0; kc < 8; ++kc) {
                    const int d0 = kc * 16 + tig * 2;
                    const int d1 = d0 + 8;
                    const uint32_t b0 = kt_valid ? *reinterpret_cast<const uint32_t*>(&s_k[kt_tok][d0]) : 0u;
                    const uint32_t b1 = kt_valid ? *reinterpret_cast<const uint32_t*>(&s_k[kt_tok][d1]) : 0u;
                    mma_f16_m16n8k16(s_tile[nt], qa[kc][0], qa[kc][1], qa[kc][2], qa[kc][3], b0, b1);
                }
            }

            float tile_m0 = -1e30f, tile_m1 = -1e30f;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int t0_abs = kt0 + nt * 8 + tig * 2;
                const int t1_abs = t0_abs + 1;
                const bool ok0 = (nt * 8 + tig * 2 < kt_len) && (t0_abs >= my_k_beg) && (t0_abs < my_k_end);
                const bool ok1 = (nt * 8 + tig * 2 + 1 < kt_len) && (t1_abs >= my_k_beg) && (t1_abs < my_k_end);
                s_tile[nt][0] = ok0 ? (s_tile[nt][0] * scale) : -1e30f;
                s_tile[nt][1] = ok1 ? (s_tile[nt][1] * scale) : -1e30f;
                s_tile[nt][2] = ok0 ? (s_tile[nt][2] * scale) : -1e30f;
                s_tile[nt][3] = ok1 ? (s_tile[nt][3] * scale) : -1e30f;
                tile_m0 = fmaxf(tile_m0, fmaxf(s_tile[nt][0], s_tile[nt][1]));
                tile_m1 = fmaxf(tile_m1, fmaxf(s_tile[nt][2], s_tile[nt][3]));
            }
            tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffu, tile_m0, 1));
            tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffu, tile_m0, 2));
            tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffu, tile_m1, 1));
            tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffu, tile_m1, 2));

            const float m0_new = fmaxf(m0, tile_m0);
            const float m1_new = fmaxf(m1, tile_m1);
            const float alpha0 = (m0_new > -1e20f) ? expf(m0 - m0_new) : 0.0f;
            const float alpha1 = (m1_new > -1e20f) ? expf(m1 - m1_new) : 0.0f;

            float tile_l0 = 0.0f, tile_l1 = 0.0f;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_tile[nt][0] = (s_tile[nt][0] > -1e20f) ? expf(s_tile[nt][0] - m0_new) : 0.0f;
                s_tile[nt][1] = (s_tile[nt][1] > -1e20f) ? expf(s_tile[nt][1] - m0_new) : 0.0f;
                s_tile[nt][2] = (s_tile[nt][2] > -1e20f) ? expf(s_tile[nt][2] - m1_new) : 0.0f;
                s_tile[nt][3] = (s_tile[nt][3] > -1e20f) ? expf(s_tile[nt][3] - m1_new) : 0.0f;
                tile_l0 += s_tile[nt][0] + s_tile[nt][1];
                tile_l1 += s_tile[nt][2] + s_tile[nt][3];
            }
            tile_l0 += __shfl_xor_sync(0xffffffffu, tile_l0, 1);
            tile_l0 += __shfl_xor_sync(0xffffffffu, tile_l0, 2);
            tile_l1 += __shfl_xor_sync(0xffffffffu, tile_l1, 1);
            tile_l1 += __shfl_xor_sync(0xffffffffu, tile_l1, 2);

            l0 = l0 * alpha0 + tile_l0;
            l1 = l1 * alpha1 + tile_l1;
            m0 = m0_new;
            m1 = m1_new;

#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o_acc[dt][0] *= alpha0;
                o_acc[dt][1] *= alpha0;
                o_acc[dt][2] *= alpha1;
                o_acc[dt][3] *= alpha1;
            }

#pragma unroll
            for (int kc = 0; kc < 2; ++kc) {
                const int k_base = kc * 16;
                if (k_base >= kt_len) break;
                const uint32_t pa0 = pack_h2(s_tile[kc * 2 + 0][0], s_tile[kc * 2 + 0][1]);
                const uint32_t pa1 = pack_h2(s_tile[kc * 2 + 0][2], s_tile[kc * 2 + 0][3]);
                const uint32_t pa2 = pack_h2(s_tile[kc * 2 + 1][0], s_tile[kc * 2 + 1][1]);
                const uint32_t pa3 = pack_h2(s_tile[kc * 2 + 1][2], s_tile[kc * 2 + 1][3]);
                const int kv0 = k_base + tig * 2;
                const int kv1 = kv0 + 8;
                const bool ok_kv0 = (kv0 + 1 < kt_len);
                const bool ok_kv0_single = (kv0 < kt_len);
                const bool ok_kv1 = (kv1 + 1 < kt_len);
                const bool ok_kv1_single = (kv1 < kt_len);
                const __half zero_h = __float2half(0.0f);
#pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    const int d_col = dt * 8 + g;
                    const uint32_t b0 = ok_kv0 ? pack_h2_raw(s_v[kv0][d_col], s_v[kv0 + 1][d_col])
                                               : (ok_kv0_single ? pack_h2_raw(s_v[kv0][d_col], zero_h) : 0u);
                    const uint32_t b1 = ok_kv1 ? pack_h2_raw(s_v[kv1][d_col], s_v[kv1 + 1][d_col])
                                               : (ok_kv1_single ? pack_h2_raw(s_v[kv1][d_col], zero_h) : 0u);
                    mma_f16_m16n8k16(o_acc[dt], pa0, pa1, pa2, pa3, b0, b1);
                }
            }
        }
        __syncthreads();
    }

    if (row_ok) {
        const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        float* out0 = out + (static_cast<size_t>(row) * n_head + (h_base + g)) * head_dim;
        float* out1 = out + (static_cast<size_t>(row) * n_head + (h_base + g + 8)) * head_dim;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int d_col = dt * 8 + tig * 2;
            out0[d_col]     = o_acc[dt][0] * inv0;
            out0[d_col + 1] = o_acc[dt][1] * inv0;
            out1[d_col]     = o_acc[dt][2] * inv1;
            out1[d_col + 1] = o_acc[dt][3] * inv1;
        }
    }
#else
    (void)q; (void)cache_k; (void)cache_v; (void)out; (void)d_pos;
    (void)T; (void)n_head; (void)n_kv; (void)head_dim; (void)sw_win; (void)kv_cap; (void)scale;
#endif
}

// ---- Meta QAD-Native Q4_1 Global KV Cache (group size 32, 20 B/blk, 160 B/tok for K or V) ----
// Layout per 32 elements: half d (scale), half m (min), uint8_t qs[16] (lo nibble 0..15, hi nibble 16..31).
// Dequant: val = d * nibble + m.
struct __align__(4) KvQ41Block {
    __half2 dm;      // .x = d (scale), .y = m (min)
    uint32_t qs[4];  // 16 bytes packed nibbles
};
static_assert(sizeof(KvQ41Block) == 20, "KvQ41Block must be 20 bytes");

__host__ __device__ __forceinline__ int kv_q4_1_stride(int n_kv, int head_dim) {
    return (n_kv * head_dim / 32) * 20;
}

// Fast 4-element Q4_1 dequantizer (elem0 must be a multiple of 4 in 0..28).
__device__ __forceinline__ float4 kv_q4_1_ld4(const uint8_t* blk, int elem0) {
    const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(blk));
    const int w_idx = (elem0 & 15) >> 2;
    const uint32_t qword = reinterpret_cast<const uint32_t*>(blk + 4)[w_idx];
    const uint32_t q = (elem0 >= 16) ? (qword >> 4) : qword;
    return make_float4(
        fmaf(static_cast<float>((q      ) & 0xFu), dm.x, dm.y),
        fmaf(static_cast<float>((q >>  8) & 0xFu), dm.x, dm.y),
        fmaf(static_cast<float>((q >> 16) & 0xFu), dm.x, dm.y),
        fmaf(static_cast<float>((q >> 24) & 0xFu), dm.x, dm.y));
}

// Cache-streaming 4-element Q4_1 dequantizer (evict-first in L1/L2).
__device__ __forceinline__ float4 kv_q4_1_ld4_cs(const uint8_t* blk, int elem0) {
    const float2 dm = __half22float2(glimmer_ldcs_half2(reinterpret_cast<const __half2*>(blk)));
    const int w_idx = (elem0 & 15) >> 2;
    const uint32_t qword = glimmer_ldcs_u32(reinterpret_cast<const uint32_t*>(blk + 4) + w_idx);
    const uint32_t q = (elem0 >= 16) ? (qword >> 4) : qword;
    return make_float4(
        fmaf(static_cast<float>((q      ) & 0xFu), dm.x, dm.y),
        fmaf(static_cast<float>((q >>  8) & 0xFu), dm.x, dm.y),
        fmaf(static_cast<float>((q >> 16) & 0xFu), dm.x, dm.y),
        fmaf(static_cast<float>((q >> 24) & 0xFu), dm.x, dm.y));
}

// ---- Meta QAD-Native Blackwell NVFP4 Global KV Cache (1x16 blocks, NO global tensor scale) ----
// Layout per 16 elements (9 B/blk, 72 B/128-dim head, 144 B/tok for K or V):
//   byte 0: uint8_t e4m3_scale (positive OCP FP8 E4M3FN, 0x00..0x7E -> [0, 448], no Inf/NaN emitted)
//   bytes 1..8: uint8_t e2m1_nibbles[8] (contiguous pairs: lo=elem 2*b, hi=elem 2*b+1)
// Exact IEEE E2M1 table: {0, 0.5, 1, 1.5, 2, 3, 4, 6} with sign bit (bit 3).
__host__ __device__ __forceinline__ int kv_nvfp4_stride(int n_kv, int head_dim) {
    return (n_kv * head_dim / 16) * 9;
}

__host__ __device__ __forceinline__ float nvfp4_e4m3_to_f32(uint8_t raw) {
    const uint32_t u = static_cast<uint32_t>(raw & 0x7Fu);
    const uint32_t exp = (u >> 3) & 0xFu;
    const uint32_t man = u & 0x7u;
    if (exp == 0u) {
        return static_cast<float>(man) * (1.0f / 512.0f);
    }
    const uint32_t fbits = ((exp + 120u) << 23) | (man << 20);
#if defined(__CUDA_ARCH__)
    return __uint_as_float(fbits);
#else
    float f;
    memcpy(&f, &fbits, sizeof(f));
    return f;
#endif
}

__device__ __forceinline__ uint8_t nvfp4_f32_to_e4m3(float v) {
    if (!(v > 0.0f)) return 0u;
    if (v >= 448.0f) return 0x7Eu;
    if (v < 0.015625f) {
        const int q = __float2int_rn(v * 512.0f);
        return static_cast<uint8_t>(min(8, max(0, q)));
    }
    const uint32_t bits = __float_as_uint(v);
    const int f_exp = static_cast<int>((bits >> 23) & 0xFFu);
    const uint32_t f_man = bits & 0x7FFFFFu;
    int e = f_exp - 120;
    uint32_t m_top = f_man >> 20;
    const uint32_t rem = f_man & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (m_top & 1u))) {
        ++m_top;
        if (m_top == 8u) {
            m_top = 0u;
            ++e;
        }
    }
    const uint32_t raw = (static_cast<uint32_t>(e) << 3) | m_top;
    return static_cast<uint8_t>(raw > 0x7Eu ? 0x7Eu : raw);
}

__host__ __device__ __forceinline__ float nvfp4_e2m1_to_f32(uint32_t nib) {
    // 2 * {0, 0.5, 1, 1.5, 2, 3, 4, 6} = {0, 1, 2, 3, 4, 6, 8, 12} packed in 0xC8643210u.
    const uint32_t mag2 = (0xC8643210u >> ((nib & 7u) << 2)) & 0xFu;
    const float v = static_cast<float>(mag2) * 0.5f;
    return (nib & 8u) ? -v : v;
}

__device__ __forceinline__ float nvfp4_e2m1_deq(uint32_t nib, float half_scale) {
    const uint32_t mag2 = (0xC8643210u >> ((nib & 7u) << 2)) & 0xFu;
    const float v = static_cast<float>(mag2) * half_scale;
    return (nib & 8u) ? -v : v;
}

// Round-to-nearest-even FP32 -> FP4 E2M1 nibble (exact match to Blackwell cvt.rn.satfinite.e2m1).
__host__ __device__ __forceinline__ uint8_t nvfp4_f32_to_e2m1(float x) {
    const uint8_t sign = (x < 0.0f) ? 8u : 0u;
    const float ax = fabsf(x);
    uint8_t mag;
    if (ax <= 0.25f)      mag = 0u;
    else if (ax < 0.75f)  mag = 1u;
    else if (ax <= 1.25f) mag = 2u;
    else if (ax < 1.75f)  mag = 3u;
    else if (ax <= 2.50f) mag = 4u;
    else if (ax < 3.50f)  mag = 5u;
    else if (ax <= 5.00f) mag = 6u;
    else                  mag = 7u;
    return sign | mag;
}

// Fast 4-element NVFP4 dequantizer (elem0 must be a multiple of 4 in {0, 4, 8, 12}).
__device__ __forceinline__ float4 kv_nvfp4_ld4(const uint8_t* blk, int elem0) {
    const float half_s = 0.5f * nvfp4_e4m3_to_f32(blk[0]);
    const uint8_t b0 = blk[1 + (elem0 >> 1)];
    const uint8_t b1 = blk[2 + (elem0 >> 1)];
    return make_float4(
        nvfp4_e2m1_deq(b0 & 0xFu, half_s),
        nvfp4_e2m1_deq(b0 >> 4,   half_s),
        nvfp4_e2m1_deq(b1 & 0xFu, half_s),
        nvfp4_e2m1_deq(b1 >> 4,   half_s));
}

// Cache-streaming 4-element NVFP4 dequantizer (evict-first in L1/L2, 1-byte alignment safe).
__device__ __forceinline__ float4 kv_nvfp4_ld4_cs(const uint8_t* blk, int elem0) {
    const float half_s = 0.5f * nvfp4_e4m3_to_f32(glimmer_ldcs_u8(blk));
    const uint8_t b0 = glimmer_ldcs_u8(blk + 1 + (elem0 >> 1));
    const uint8_t b1 = glimmer_ldcs_u8(blk + 2 + (elem0 >> 1));
    return make_float4(
        nvfp4_e2m1_deq(b0 & 0xFu, half_s),
        nvfp4_e2m1_deq(b0 >> 4,   half_s),
        nvfp4_e2m1_deq(b1 & 0xFu, half_s),
        nvfp4_e2m1_deq(b1 >> 4,   half_s));
}

// Per-head QK-norm + conditional RoPE + Q4_1 KV cache writer.
// Grid: ((q ? n_head : 0) + n_kv, T), Block: 64 threads (head_dim=128).
__global__ void __launch_bounds__(64) k_qk_norm_rope_kv_q4_1(
    float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ q_norm, const float* __restrict__ k_norm,
    uint8_t* __restrict__ cache_k, uint8_t* __restrict__ cache_v,
    const int* __restrict__ d_pos, int n_head, int n_kv, int head_dim,
    float eps, float rope_base, bool use_rope, int sw_win,
    bool interleaved_rope = true,
    const int32_t* __restrict__ d_tree_depth = nullptr) {
    const int pos0 = *d_pos;
    const int h = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const bool is_q = (q != nullptr && h < n_head);
    const int kv_h = (q != nullptr) ? (h - n_head) : h;
    const int half_d = head_dim >> 1;
    const int i0 = interleaved_rope ? (2 * tid) : tid;
    const int i1 = interleaved_rope ? (2 * tid + 1) : (tid + half_d);

    float x0, x1;
    if (is_q) {
        float* qr = q + (static_cast<size_t>(row) * n_head + h) * head_dim;
        x0 = qr[i0]; x1 = qr[i1];
    } else {
        const float* kr = k + (static_cast<size_t>(row) * n_kv + kv_h) * head_dim;
        x0 = kr[i0]; x1 = kr[i1];
    }

    float sq = x0 * x0 + x1 * x1;
    __shared__ float warp_sq[2];
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d);
    if (lane == 0) warp_sq[warp] = sq;
    __syncthreads();
    if (tid == 0) warp_sq[0] = rsqrtf((warp_sq[0] + warp_sq[1]) / static_cast<float>(head_dim) + eps);
    __syncthreads();
    const float inv = warp_sq[0];

    const float* nw = is_q ? q_norm : k_norm;
    x0 = x0 * inv * nw[i0];
    x1 = x1 * inv * nw[i1];

    if (use_rope) {
        const float freq = rope_inv_freq(tid, head_dim, rope_base);
        float sn, cs;
        const int rope_pos = d_tree_depth ? (pos0 + d_tree_depth[row]) : (pos0 + row);
        rope_sincos(rope_pos, freq, sn, cs);
        const float rx0 = x0 * cs - x1 * sn;
        const float rx1 = x0 * sn + x1 * cs;
        x0 = rx0; x1 = rx1;
    }

    if (is_q) {
        float* qr = q + (static_cast<size_t>(row) * n_head + h) * head_dim;
        qr[i0] = x0; qr[i1] = x1;
    } else {
        __shared__ float s_kbuf[128];
        __shared__ float s_vbuf[128];
        const float* vr = v + (static_cast<size_t>(row) * n_kv + kv_h) * head_dim;
        s_kbuf[i0] = x0; s_kbuf[i1] = x1;
        s_vbuf[i0] = vr[i0]; s_vbuf[i1] = vr[i1];
        __syncthreads();

        const int abs_pos = pos0 + row;
        const int slot = sw_slot_fast(abs_pos, sw_win, sw_pow2_mask(sw_win));
        const int stride = kv_q4_1_stride(n_kv, head_dim);
        const int b_base = kv_h * (head_dim >> 5);
        uint8_t* kcell = cache_k + static_cast<size_t>(slot) * stride;
        uint8_t* vcell = cache_v + static_cast<size_t>(slot) * stride;

#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int grp = warp * 2 + pass; // 0..3 within head_dim=128
            const int j = lane;              // 0..31
            auto quant_q4_1_blk = [&](const float* sbuf, uint8_t* cell) {
                const float xf = sbuf[grp * 32 + j];
                float vmin = xf;
                float vmax = xf;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    vmin = fminf(vmin, __shfl_xor_sync(0xffffffffu, vmin, off));
                    vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, off));
                }
                const __half m_h = __float2half_rn(q81_finite_clamp(vmin));
                const float m_f = __half2float(m_h);
                const float range = fmaxf(0.0f, vmax - m_f);
                const __half d_h = __float2half_rn(q81_finite_clamp(range * (1.0f / 15.0f)));
                const float d_f = __half2float(d_h);
                const float id = (d_f > 0.0f) ? (1.0f / d_f) : 0.0f;
                const int xi = (d_f > 0.0f) ? min(15, max(0, __float2int_rn((xf - m_f) * id))) : 0;
                const int xi_hi = __shfl_down_sync(0xffffffffu, xi, 16);
                uint8_t* dst = cell + (b_base + grp) * 20;
                if (j == 0) {
                    *reinterpret_cast<__half2*>(dst) = __halves2half2(d_h, m_h);
                }
                if (j < 16) {
                    dst[4 + j] = static_cast<uint8_t>((xi & 0xF) | ((xi_hi & 0xF) << 4));
                }
            };
            quant_q4_1_blk(s_kbuf, kcell);
            quant_q4_1_blk(s_vbuf, vcell);
        }
    }
}

// Per-head QK-norm + conditional RoPE + NVFP4 (1x16 E4M3FN + E2M1) KV cache writer.
// Grid: ((q ? n_head : 0) + n_kv, T), Block: 64 threads (head_dim=128).
__global__ void __launch_bounds__(64) k_qk_norm_rope_kv_nvfp4(
    float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ q_norm, const float* __restrict__ k_norm,
    uint8_t* __restrict__ cache_k, uint8_t* __restrict__ cache_v,
    const int* __restrict__ d_pos, int n_head, int n_kv, int head_dim,
    float eps, float rope_base, bool use_rope, int sw_win,
    bool interleaved_rope = true,
    const int32_t* __restrict__ d_tree_depth = nullptr) {
    const int pos0 = *d_pos;
    const int h = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const bool is_q = (q != nullptr && h < n_head);
    const int kv_h = (q != nullptr) ? (h - n_head) : h;
    const int half_d = head_dim >> 1;
    const int i0 = interleaved_rope ? (2 * tid) : tid;
    const int i1 = interleaved_rope ? (2 * tid + 1) : (tid + half_d);

    float x0, x1;
    if (is_q) {
        float* qr = q + (static_cast<size_t>(row) * n_head + h) * head_dim;
        x0 = qr[i0]; x1 = qr[i1];
    } else {
        const float* kr = k + (static_cast<size_t>(row) * n_kv + kv_h) * head_dim;
        x0 = kr[i0]; x1 = kr[i1];
    }

    float sq = x0 * x0 + x1 * x1;
    __shared__ float warp_sq[2];
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d);
    if (lane == 0) warp_sq[warp] = sq;
    __syncthreads();
    if (tid == 0) warp_sq[0] = rsqrtf((warp_sq[0] + warp_sq[1]) / static_cast<float>(head_dim) + eps);
    __syncthreads();
    const float inv = warp_sq[0];

    const float* nw = is_q ? q_norm : k_norm;
    x0 = x0 * inv * nw[i0];
    x1 = x1 * inv * nw[i1];

    if (use_rope) {
        const float freq = rope_inv_freq(tid, head_dim, rope_base);
        float sn, cs;
        const int rope_pos = d_tree_depth ? (pos0 + d_tree_depth[row]) : (pos0 + row);
        rope_sincos(rope_pos, freq, sn, cs);
        const float rx0 = x0 * cs - x1 * sn;
        const float rx1 = x0 * sn + x1 * cs;
        x0 = rx0; x1 = rx1;
    }

    if (is_q) {
        float* qr = q + (static_cast<size_t>(row) * n_head + h) * head_dim;
        qr[i0] = x0; qr[i1] = x1;
    } else {
        __shared__ float s_kbuf[128];
        __shared__ float s_vbuf[128];
        const float* vr = v + (static_cast<size_t>(row) * n_kv + kv_h) * head_dim;
        s_kbuf[i0] = x0; s_kbuf[i1] = x1;
        s_vbuf[i0] = vr[i0]; s_vbuf[i1] = vr[i1];
        __syncthreads();

        const int abs_pos = pos0 + row;
        const int slot = sw_slot_fast(abs_pos, sw_win, sw_pow2_mask(sw_win));
        const int stride = kv_nvfp4_stride(n_kv, head_dim);
        const int b_base = kv_h * (head_dim >> 4);
        uint8_t* kcell = cache_k + static_cast<size_t>(slot) * stride;
        uint8_t* vcell = cache_v + static_cast<size_t>(slot) * stride;

        // 64 threads = 4 half-warps of 16 threads -> 8 blocks of 16 elements in 2 passes.
        const int hw = tid >> 4; // 0..3
        const int gl = tid & 15; // 0..15
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int grp = hw * 2 + pass; // 0..7 within head_dim=128
            auto quant_nvfp4_blk = [&](const float* sbuf, uint8_t* cell) {
                const float xf = sbuf[grp * 16 + gl];
                float amax = fabsf(xf);
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                }
                uint8_t s_raw = nvfp4_f32_to_e4m3(amax * (1.0f / 6.0f));
                if (amax > 0.0f && s_raw == 0u) s_raw = 1u;
                const float sf = nvfp4_e4m3_to_f32(s_raw);
                const float inv_s = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
                const uint32_t nib = (sf > 0.0f) ? static_cast<uint32_t>(nvfp4_f32_to_e2m1(xf * inv_s)) : 0u;
                const uint32_t nib_hi = __shfl_down_sync(0xffffffffu, nib, 1);
                uint8_t* dst = cell + (b_base + grp) * 9;
                if (gl == 0) dst[0] = s_raw;
                if ((gl & 1) == 0) {
                    dst[1 + (gl >> 1)] = static_cast<uint8_t>((nib & 0xFu) | ((nib_hi & 0xFu) << 4));
                }
            };
            quant_nvfp4_blk(s_kbuf, kcell);
            quant_nvfp4_blk(s_vbuf, vcell);
        }
    }
}

// Warp-parallel Q4_1 GQA attention fallback. Grid: (n_head, T), Block: 256.
__global__ void __launch_bounds__(256) k_gqa_attention_q4_1_w(
    const float* __restrict__ q,
    const uint8_t* __restrict__ cache_k, const uint8_t* __restrict__ cache_v,
    float* __restrict__ out,
    const int* __restrict__ d_pos, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, bool causal, float scale) {
    constexpr int kWarps = 8, kWidth = 128;
    const int pos0 = *d_pos;
    const int h = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int kvh = h / (n_head / n_kv);
    const int stride = kv_q4_1_stride(n_kv, head_dim);
    const int b_base = kvh * (head_dim >> 5);
    const int pos = pos0 + row;
    const int end_p = causal ? (pos + 1) : pos0;
    const int p0 = (sw_win > 0 && end_p > sw_win) ? (end_p - sw_win) : 0;
    const int n_pos = end_p - p0;
    const size_t qoff = (static_cast<size_t>(row) * n_head + h) * head_dim;
    const float* qh = q + qoff;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;

    const float4 qv = *reinterpret_cast<const float4*>(qh + 4 * lane);
    float l = 0.0f, m = -INFINITY, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const int blk_idx = b_base + ((4 * lane) >> 5);
    const int j0 = (4 * lane) & 31;
    const int kv_mask = sw_pow2_mask(kv_cap);
    for (int p = warp; p < n_pos; p += kWarps) {
        const int c = sw_slot_fast(p0 + p, kv_cap, kv_mask);
        const uint8_t* kblk = cache_k + static_cast<size_t>(c) * stride + blk_idx * 20;
        const float4 kf = kv_q4_1_ld4(kblk, j0);
        const float d = fmaf(qv.x, kf.x, fmaf(qv.y, kf.y, fmaf(qv.z, kf.z, qv.w * kf.w)));
        const float s = lane_sum(d) * scale;
        const float nm = fmaxf(m, s), corr = expf(m - nm), e = expf(s - nm);
        l = l * corr + e;
        m = nm;
        const uint8_t* vblk = cache_v + static_cast<size_t>(c) * stride + blk_idx * 20;
        const float4 vf = kv_q4_1_ld4(vblk, j0);
        a0 = fmaf(a0, corr, e * vf.x);
        a1 = fmaf(a1, corr, e * vf.y);
        a2 = fmaf(a2, corr, e * vf.z);
        a3 = fmaf(a3, corr, e * vf.w);
    }

    __shared__ float sh[kWarps][kWidth], sm[kWarps], sl[kWarps], sw[kWarps];
    sh[warp][4 * lane + 0] = a0;
    sh[warp][4 * lane + 1] = a1;
    sh[warp][4 * lane + 2] = a2;
    sh[warp][4 * lane + 3] = a3;
    if (lane == 0) { sm[warp] = m; sl[warp] = l; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = sm[0], denom = 0.0f;
#pragma unroll
        for (int w = 1; w < kWarps; ++w) mx = fmaxf(mx, sm[w]);
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            sw[w] = (sm[w] > -INFINITY) ? expf(sm[w] - mx) : 0.0f;
            denom += sl[w] * sw[w];
        }
        sl[0] = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    }
    __syncthreads();
    if (threadIdx.x < kWidth) {
        const int d = static_cast<int>(threadIdx.x);
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) v += sh[w][d] * sw[w];
        out[qoff + d] = v * sl[0];
    }
}

// Warp-parallel NVFP4 GQA attention fallback. Grid: (n_head, T), Block: 256.
__global__ void __launch_bounds__(256) k_gqa_attention_nvfp4_w(
    const float* __restrict__ q,
    const uint8_t* __restrict__ cache_k, const uint8_t* __restrict__ cache_v,
    float* __restrict__ out,
    const int* __restrict__ d_pos, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, bool causal, float scale) {
    constexpr int kWarps = 8, kWidth = 128;
    const int pos0 = *d_pos;
    const int h = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int kvh = h / (n_head / n_kv);
    const int stride = kv_nvfp4_stride(n_kv, head_dim);
    const int b_base = kvh * (head_dim >> 4);
    const int pos = pos0 + row;
    const int end_p = causal ? (pos + 1) : pos0;
    const int p0 = (sw_win > 0 && end_p > sw_win) ? (end_p - sw_win) : 0;
    const int n_pos = end_p - p0;
    const size_t qoff = (static_cast<size_t>(row) * n_head + h) * head_dim;
    const float* qh = q + qoff;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;

    const float4 qv = *reinterpret_cast<const float4*>(qh + 4 * lane);
    float l = 0.0f, m = -INFINITY, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const int blk_idx = b_base + ((4 * lane) >> 4);
    const int j0 = (4 * lane) & 15;
    const int kv_mask = sw_pow2_mask(kv_cap);
    for (int p = warp; p < n_pos; p += kWarps) {
        const int c = sw_slot_fast(p0 + p, kv_cap, kv_mask);
        const uint8_t* kblk = cache_k + static_cast<size_t>(c) * stride + blk_idx * 9;
        const float4 kf = kv_nvfp4_ld4(kblk, j0);
        const float d = fmaf(qv.x, kf.x, fmaf(qv.y, kf.y, fmaf(qv.z, kf.z, qv.w * kf.w)));
        const float s = lane_sum(d) * scale;
        const float nm = fmaxf(m, s), corr = expf(m - nm), e = expf(s - nm);
        l = l * corr + e;
        m = nm;
        const uint8_t* vblk = cache_v + static_cast<size_t>(c) * stride + blk_idx * 9;
        const float4 vf = kv_nvfp4_ld4(vblk, j0);
        a0 = fmaf(a0, corr, e * vf.x);
        a1 = fmaf(a1, corr, e * vf.y);
        a2 = fmaf(a2, corr, e * vf.z);
        a3 = fmaf(a3, corr, e * vf.w);
    }

    __shared__ float sh[kWarps][kWidth], sm[kWarps], sl[kWarps], sw[kWarps];
    sh[warp][4 * lane + 0] = a0;
    sh[warp][4 * lane + 1] = a1;
    sh[warp][4 * lane + 2] = a2;
    sh[warp][4 * lane + 3] = a3;
    if (lane == 0) { sm[warp] = m; sl[warp] = l; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = sm[0], denom = 0.0f;
#pragma unroll
        for (int w = 1; w < kWarps; ++w) mx = fmaxf(mx, sm[w]);
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            sw[w] = (sm[w] > -INFINITY) ? expf(sm[w] - mx) : 0.0f;
            denom += sl[w] * sw[w];
        }
        sl[0] = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    }
    __syncthreads();
    if (threadIdx.x < kWidth) {
        const int d = static_cast<int>(threadIdx.x);
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) v += sh[w][d] * sw[w];
        out[qoff + d] = v * sl[0];
    }
}

// Split-KV + GQA-16 Q4_1 decode/verify attention (Stage 1, T=1..16).
// Loads each packed Q4_1 tile ONCE into SMEM and reuses across all 16 query heads per KV head.
// Grid: (n_kv, (T + kRowTile - 1) / kRowTile, num_splits), Block: 256.
template <int kRowTile = 2, bool FAST_EX2 = false>
__global__ void GLIMMER_GQA_SPLIT_LB k_gqa_attention_q4_1_split_s1(
    const float* __restrict__ q,
    const uint8_t* __restrict__ cache_k, const uint8_t* __restrict__ cache_v,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, bool causal, float scale, int num_splits,
    int split_stride = 0) {
    constexpr int kWarps = 8, kWidth = 128, kHeadsPerWarp = 2, kTileP = 16;
    constexpr float kLog2e = 1.4426950408889634074f;
    constexpr float kLn2   = 0.6931471805599453094f;
    const int sp_stride = (split_stride > 0) ? split_stride : num_splits;
    const float scale2 = scale * kLog2e;
    const int pos0 = *d_pos;
    const int kvh  = static_cast<int>(blockIdx.x);
    const int row0 = static_cast<int>(blockIdx.y) * kRowTile;
    const int sp   = static_cast<int>(blockIdx.z);
    const int tile_r = min(kRowTile, T - row0);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kv_mask = sw_pow2_mask(kv_cap);

    const int stride = kv_q4_1_stride(n_kv, head_dim);
    const int blk_base = kvh * (head_dim >> 5);
    const int min_end_p = causal ? (pos0 + row0 + 1) : pos0;
    const int max_end_p = causal ? (pos0 + row0 + tile_r) : pos0;
    const int min_p0 = (sw_win > 0 && min_end_p > sw_win) ? (min_end_p - sw_win) : 0;
    const int n_pos_tile = max(0, max_end_p - min_p0);
    const int chunk_sz = (n_pos_tile + num_splits - 1) / num_splits;
    const int sp_start = sp * chunk_sz;
    const int sp_end   = min(sp_start + chunk_sz, n_pos_tile);

    if (sp_start >= sp_end) {
        if (lane == 0) {
#pragma unroll
            for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
                const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
#pragma unroll
                for (int r = 0; r < kRowTile; ++r) {
                    if (r < tile_r) {
                        const size_t ml_off = (static_cast<size_t>(row0 + r) * n_head + h) * sp_stride + sp;
                        part_m[ml_off] = -INFINITY;
                        part_l[ml_off] = 0.0f;
                    }
                }
            }
        }
        return;
    }

    float qv[kHeadsPerWarp][kRowTile][4];
    float acc[kHeadsPerWarp][kRowTile][4];
    float m[kHeadsPerWarp][kRowTile];
    float ls[kHeadsPerWarp][kRowTile];
#pragma unroll
    for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
        const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
#pragma unroll
        for (int r = 0; r < kRowTile; ++r) {
            m[hq][r] = -INFINITY;
            ls[hq][r] = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                qv[hq][r][j] = (r < tile_r)
                    ? (q[(static_cast<size_t>(row0 + r) * n_head + h) * kWidth + 4 * lane + j] * scale2)
                    : 0.0f;
                acc[hq][r][j] = 0.0f;
            }
        }
    }

    __shared__ __align__(16) float s_k[kTileP][kWidth];
    __shared__ __align__(16) float s_v[kTileP][kWidth];
    const int grp = (4 * lane) >> 5;
    const int elem0 = (4 * lane) & 31;

    for (int p_base = sp_start; p_base < sp_end; p_base += kTileP) {
        const int tile_n = min(kTileP, sp_end - p_base);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#pragma unroll
#else
#pragma unroll 1
#endif
        for (int sub = 0; sub < 2; ++sub) {
            const int tp = sub * kWarps + warp;
            if (tp < tile_n) {
                const int abs_k = min_p0 + p_base + tp;
                const int c = sw_slot_fast(abs_k, kv_cap, kv_mask);
                const uint8_t* kblk = cache_k + static_cast<size_t>(c) * stride + (blk_base + grp) * 20;
                const uint8_t* vblk = cache_v + static_cast<size_t>(c) * stride + (blk_base + grp) * 20;
                *reinterpret_cast<float4*>(&s_k[tp][4 * lane]) = kv_q4_1_ld4_cs(kblk, elem0);
                *reinterpret_cast<float4*>(&s_v[tp][4 * lane]) = kv_q4_1_ld4_cs(vblk, elem0);
            }
        }
        __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1200)
#pragma unroll 1
#endif
        for (int tp = 0; tp < tile_n; ++tp) {
            const int abs_k = min_p0 + p_base + tp;
            const float4 kf = *reinterpret_cast<const float4*>(&s_k[tp][4 * lane]);
            const float4 vf = *reinterpret_cast<const float4*>(&s_v[tp][4 * lane]);
#pragma unroll
            for (int r = 0; r < kRowTile; ++r) {
                const int end_p_r = causal ? (pos0 + row0 + r + 1) : pos0;
                const int p0_r = (sw_win > 0 && end_p_r > sw_win) ? (end_p_r - sw_win) : 0;
                if (r >= tile_r || abs_k < p0_r || abs_k >= end_p_r) continue;
#pragma unroll
                for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
                    const float d = fmaf(qv[hq][r][0], kf.x,
                                    fmaf(qv[hq][r][1], kf.y,
                                    fmaf(qv[hq][r][2], kf.z, qv[hq][r][3] * kf.w)));
                    const float s = lane_sum(d);
                    const float cur_m = m[hq][r];
                    if (s > cur_m) {
                        const float corr = (cur_m > -INFINITY) ? attn_exp2(cur_m - s, FAST_EX2) : 0.0f;
                        ls[hq][r] = ls[hq][r] * corr + 1.0f;
                        m[hq][r]  = s;
                        acc[hq][r][0] = fmaf(acc[hq][r][0], corr, vf.x);
                        acc[hq][r][1] = fmaf(acc[hq][r][1], corr, vf.y);
                        acc[hq][r][2] = fmaf(acc[hq][r][2], corr, vf.z);
                        acc[hq][r][3] = fmaf(acc[hq][r][3], corr, vf.w);
                    } else {
                        const float e = attn_exp2(s - cur_m, FAST_EX2);
                        ls[hq][r] += e;
                        acc[hq][r][0] = fmaf(e, vf.x, acc[hq][r][0]);
                        acc[hq][r][1] = fmaf(e, vf.y, acc[hq][r][1]);
                        acc[hq][r][2] = fmaf(e, vf.z, acc[hq][r][2]);
                        acc[hq][r][3] = fmaf(e, vf.w, acc[hq][r][3]);
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
        const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
#pragma unroll
        for (int r = 0; r < kRowTile; ++r) {
            if (r >= tile_r) continue;
            const size_t ml_off = (static_cast<size_t>(row0 + r) * n_head + h) * sp_stride + sp;
            if (lane == 0) {
                part_m[ml_off] = (m[hq][r] > -INFINITY) ? (m[hq][r] * kLn2) : -INFINITY;
                part_l[ml_off] = ls[hq][r];
            }
            float4 ov = {acc[hq][r][0], acc[hq][r][1], acc[hq][r][2], acc[hq][r][3]};
            *reinterpret_cast<float4*>(part_o + ml_off * kWidth + 4 * lane) = ov;
        }
    }
}

// Split-KV + GQA-16 NVFP4 decode/verify attention (Stage 1, T=1..16).
// Loads each packed NVFP4 tile ONCE into SMEM and reuses across all 16 query heads per KV head.
// Grid: (n_kv, (T + kRowTile - 1) / kRowTile, num_splits), Block: 256.
template <int kRowTile = 2, bool FAST_EX2 = false>
__global__ void GLIMMER_GQA_SPLIT_LB k_gqa_attention_nvfp4_split_s1(
    const float* __restrict__ q,
    const uint8_t* __restrict__ cache_k, const uint8_t* __restrict__ cache_v,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, bool causal, float scale, int num_splits,
    int split_stride = 0) {
    constexpr int kWarps = 8, kWidth = 128, kHeadsPerWarp = 2, kTileP = 16;
    constexpr float kLog2e = 1.4426950408889634074f;
    constexpr float kLn2   = 0.6931471805599453094f;
    const int sp_stride = (split_stride > 0) ? split_stride : num_splits;
    const float scale2 = scale * kLog2e;
    const int pos0 = *d_pos;
    const int kvh  = static_cast<int>(blockIdx.x);
    const int row0 = static_cast<int>(blockIdx.y) * kRowTile;
    const int sp   = static_cast<int>(blockIdx.z);
    const int tile_r = min(kRowTile, T - row0);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kv_mask = sw_pow2_mask(kv_cap);

    const int stride = kv_nvfp4_stride(n_kv, head_dim);
    const int blk_base = kvh * (head_dim >> 4);
    const int min_end_p = causal ? (pos0 + row0 + 1) : pos0;
    const int max_end_p = causal ? (pos0 + row0 + tile_r) : pos0;
    const int min_p0 = (sw_win > 0 && min_end_p > sw_win) ? (min_end_p - sw_win) : 0;
    const int n_pos_tile = max(0, max_end_p - min_p0);
    const int chunk_sz = (n_pos_tile + num_splits - 1) / num_splits;
    const int sp_start = sp * chunk_sz;
    const int sp_end   = min(sp_start + chunk_sz, n_pos_tile);

    if (sp_start >= sp_end) {
        if (lane == 0) {
#pragma unroll
            for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
                const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
#pragma unroll
                for (int r = 0; r < kRowTile; ++r) {
                    if (r < tile_r) {
                        const size_t ml_off = (static_cast<size_t>(row0 + r) * n_head + h) * sp_stride + sp;
                        part_m[ml_off] = -INFINITY;
                        part_l[ml_off] = 0.0f;
                    }
                }
            }
        }
        return;
    }

    float qv[kHeadsPerWarp][kRowTile][4];
    float acc[kHeadsPerWarp][kRowTile][4];
    float m[kHeadsPerWarp][kRowTile];
    float ls[kHeadsPerWarp][kRowTile];
#pragma unroll
    for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
        const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
#pragma unroll
        for (int r = 0; r < kRowTile; ++r) {
            m[hq][r] = -INFINITY;
            ls[hq][r] = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                qv[hq][r][j] = (r < tile_r)
                    ? (q[(static_cast<size_t>(row0 + r) * n_head + h) * kWidth + 4 * lane + j] * scale2)
                    : 0.0f;
                acc[hq][r][j] = 0.0f;
            }
        }
    }

    __shared__ __align__(16) float s_k[kTileP][kWidth];
    __shared__ __align__(16) float s_v[kTileP][kWidth];
    const int grp = (4 * lane) >> 4;
    const int elem0 = (4 * lane) & 15;

    for (int p_base = sp_start; p_base < sp_end; p_base += kTileP) {
        const int tile_n = min(kTileP, sp_end - p_base);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#pragma unroll
#else
#pragma unroll 1
#endif
        for (int sub = 0; sub < 2; ++sub) {
            const int tp = sub * kWarps + warp;
            if (tp < tile_n) {
                const int abs_k = min_p0 + p_base + tp;
                const int c = sw_slot_fast(abs_k, kv_cap, kv_mask);
                const uint8_t* kblk = cache_k + static_cast<size_t>(c) * stride + (blk_base + grp) * 9;
                const uint8_t* vblk = cache_v + static_cast<size_t>(c) * stride + (blk_base + grp) * 9;
                *reinterpret_cast<float4*>(&s_k[tp][4 * lane]) = kv_nvfp4_ld4_cs(kblk, elem0);
                *reinterpret_cast<float4*>(&s_v[tp][4 * lane]) = kv_nvfp4_ld4_cs(vblk, elem0);
            }
        }
        __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1200)
#pragma unroll 1
#endif
        for (int tp = 0; tp < tile_n; ++tp) {
            const int abs_k = min_p0 + p_base + tp;
            const float4 kf = *reinterpret_cast<const float4*>(&s_k[tp][4 * lane]);
            const float4 vf = *reinterpret_cast<const float4*>(&s_v[tp][4 * lane]);
#pragma unroll
            for (int r = 0; r < kRowTile; ++r) {
                const int end_p_r = causal ? (pos0 + row0 + r + 1) : pos0;
                const int p0_r = (sw_win > 0 && end_p_r > sw_win) ? (end_p_r - sw_win) : 0;
                if (r >= tile_r || abs_k < p0_r || abs_k >= end_p_r) continue;
#pragma unroll
                for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
                    const float d = fmaf(qv[hq][r][0], kf.x,
                                    fmaf(qv[hq][r][1], kf.y,
                                    fmaf(qv[hq][r][2], kf.z, qv[hq][r][3] * kf.w)));
                    const float s = lane_sum(d);
                    const float cur_m = m[hq][r];
                    if (s > cur_m) {
                        const float corr = (cur_m > -INFINITY) ? attn_exp2(cur_m - s, FAST_EX2) : 0.0f;
                        ls[hq][r] = ls[hq][r] * corr + 1.0f;
                        m[hq][r]  = s;
                        acc[hq][r][0] = fmaf(acc[hq][r][0], corr, vf.x);
                        acc[hq][r][1] = fmaf(acc[hq][r][1], corr, vf.y);
                        acc[hq][r][2] = fmaf(acc[hq][r][2], corr, vf.z);
                        acc[hq][r][3] = fmaf(acc[hq][r][3], corr, vf.w);
                    } else {
                        const float e = attn_exp2(s - cur_m, FAST_EX2);
                        ls[hq][r] += e;
                        acc[hq][r][0] = fmaf(e, vf.x, acc[hq][r][0]);
                        acc[hq][r][1] = fmaf(e, vf.y, acc[hq][r][1]);
                        acc[hq][r][2] = fmaf(e, vf.z, acc[hq][r][2]);
                        acc[hq][r][3] = fmaf(e, vf.w, acc[hq][r][3]);
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
        const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
#pragma unroll
        for (int r = 0; r < kRowTile; ++r) {
            if (r >= tile_r) continue;
            const size_t ml_off = (static_cast<size_t>(row0 + r) * n_head + h) * sp_stride + sp;
            if (lane == 0) {
                part_m[ml_off] = (m[hq][r] > -INFINITY) ? (m[hq][r] * kLn2) : -INFINITY;
                part_l[ml_off] = ls[hq][r];
            }
            float4 ov = {acc[hq][r][0], acc[hq][r][1], acc[hq][r][2], acc[hq][r][3]};
            *reinterpret_cast<float4*>(part_o + ml_off * kWidth + 4 * lane) = ov;
        }
    }
}

// Tensor Core (mma.m16n8k16, SM80+) FlashAttention-2 prefill for Q4_1 (IS_NVFP4=false) and NVFP4 (IS_NVFP4=true).
// Grid: ((T + 3) / 4, n_kv), Block: 128 (4 warps).
template <bool IS_NVFP4>
__global__ void __launch_bounds__(128) k_gqa_flash_tc_prefill_qad(
    const float* __restrict__ q,
    const uint8_t* __restrict__ cache_k, const uint8_t* __restrict__ cache_v,
    float* __restrict__ out,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, float scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int pos0 = *d_pos;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int row_base = static_cast<int>(blockIdx.x) * 4;
    const int row = row_base + warp;
    const int kv_h = static_cast<int>(blockIdx.y);
    const int h_base = kv_h * 16;
    const bool row_ok = (row < T);
    const int stride = IS_NVFP4 ? kv_nvfp4_stride(n_kv, head_dim) : kv_q4_1_stride(n_kv, head_dim);
    const int b_base = IS_NVFP4 ? (kv_h * (head_dim >> 4)) : (kv_h * (head_dim >> 5));

    uint32_t qa[8][4] = {};
    if (row_ok) {
        const float* q0_ptr = q + (static_cast<size_t>(row) * n_head + (h_base + g)) * head_dim;
        const float* q1_ptr = q + (static_cast<size_t>(row) * n_head + (h_base + g + 8)) * head_dim;
#pragma unroll
        for (int kc = 0; kc < 8; ++kc) {
            const int d0 = kc * 16 + tig * 2;
            const int d1 = d0 + 8;
            qa[kc][0] = pack_h2(q0_ptr[d0], q0_ptr[d0 + 1]);
            qa[kc][1] = pack_h2(q1_ptr[d0], q1_ptr[d0 + 1]);
            qa[kc][2] = pack_h2(q0_ptr[d1], q0_ptr[d1 + 1]);
            qa[kc][3] = pack_h2(q1_ptr[d1], q1_ptr[d1 + 1]);
        }
    }

    float o_acc[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;
    }
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f, l1 = 0.0f;

    const int q_pos = pos0 + row;
    const int my_k_end = q_pos + 1;
    const int my_k_beg = (sw_win > 0 && my_k_end > sw_win) ? (my_k_end - sw_win) : 0;

    const int tile_k_end = pos0 + min(T - 1, row_base + 3) + 1;
    const int min_q_pos = pos0 + row_base + 1;
    const int tile_k_beg = (sw_win > 0 && min_q_pos > sw_win) ? (min_q_pos - sw_win) : 0;

    __shared__ __half s_k[32][136];
    __shared__ __half s_v[32][136];

    const int kv_mask = sw_pow2_mask(kv_cap);
    for (int kt0 = tile_k_beg; kt0 < tile_k_end; kt0 += 32) {
        const int kt_len = min(32, tile_k_end - kt0);
        for (int idx = tid; idx < kt_len * 16; idx += 128) {
            const int lt = idx >> 4;
            const int lc = idx & 15;
            const int t_abs = kt0 + lt;
            const int slot = sw_slot_fast(t_abs, kv_cap, kv_mask);
            const int elem0 = lc * 8;
            float4 kf0, kf1, vf0, vf1;
            if constexpr (IS_NVFP4) {
                const int blk_idx = b_base + (elem0 >> 4);
                const int j0 = elem0 & 15;
                const uint8_t* kblk = cache_k + static_cast<size_t>(slot) * stride + blk_idx * 9;
                const uint8_t* vblk = cache_v + static_cast<size_t>(slot) * stride + blk_idx * 9;
                kf0 = kv_nvfp4_ld4(kblk, j0);
                kf1 = kv_nvfp4_ld4(kblk, j0 + 4);
                vf0 = kv_nvfp4_ld4(vblk, j0);
                vf1 = kv_nvfp4_ld4(vblk, j0 + 4);
            } else {
                const int blk_idx = b_base + (elem0 >> 5);
                const int j0 = elem0 & 31;
                const uint8_t* kblk = cache_k + static_cast<size_t>(slot) * stride + blk_idx * 20;
                const uint8_t* vblk = cache_v + static_cast<size_t>(slot) * stride + blk_idx * 20;
                kf0 = kv_q4_1_ld4(kblk, j0);
                kf1 = kv_q4_1_ld4(kblk, j0 + 4);
                vf0 = kv_q4_1_ld4(vblk, j0);
                vf1 = kv_q4_1_ld4(vblk, j0 + 4);
            }
            *reinterpret_cast<__half2*>(&s_k[lt][elem0 + 0]) = __floats2half2_rn(kf0.x, kf0.y);
            *reinterpret_cast<__half2*>(&s_k[lt][elem0 + 2]) = __floats2half2_rn(kf0.z, kf0.w);
            *reinterpret_cast<__half2*>(&s_k[lt][elem0 + 4]) = __floats2half2_rn(kf1.x, kf1.y);
            *reinterpret_cast<__half2*>(&s_k[lt][elem0 + 6]) = __floats2half2_rn(kf1.z, kf1.w);
            *reinterpret_cast<__half2*>(&s_v[lt][elem0 + 0]) = __floats2half2_rn(vf0.x, vf0.y);
            *reinterpret_cast<__half2*>(&s_v[lt][elem0 + 2]) = __floats2half2_rn(vf0.z, vf0.w);
            *reinterpret_cast<__half2*>(&s_v[lt][elem0 + 4]) = __floats2half2_rn(vf1.x, vf1.y);
            *reinterpret_cast<__half2*>(&s_v[lt][elem0 + 6]) = __floats2half2_rn(vf1.z, vf1.w);
        }
        __syncthreads();

        if (row_ok) {
            float s_tile[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_tile[nt][0] = s_tile[nt][1] = s_tile[nt][2] = s_tile[nt][3] = 0.0f;
                const int kt_tok = nt * 8 + g;
                const bool kt_valid = (kt_tok < kt_len);
#pragma unroll
                for (int kc = 0; kc < 8; ++kc) {
                    const int d0 = kc * 16 + tig * 2;
                    const int d1 = d0 + 8;
                    const uint32_t b0 = kt_valid ? *reinterpret_cast<const uint32_t*>(&s_k[kt_tok][d0]) : 0u;
                    const uint32_t b1 = kt_valid ? *reinterpret_cast<const uint32_t*>(&s_k[kt_tok][d1]) : 0u;
                    mma_f16_m16n8k16(s_tile[nt], qa[kc][0], qa[kc][1], qa[kc][2], qa[kc][3], b0, b1);
                }
            }

            float tile_m0 = -1e30f, tile_m1 = -1e30f;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int t0_abs = kt0 + nt * 8 + tig * 2;
                const int t1_abs = t0_abs + 1;
                const bool ok0 = (nt * 8 + tig * 2 < kt_len) && (t0_abs >= my_k_beg) && (t0_abs < my_k_end);
                const bool ok1 = (nt * 8 + tig * 2 + 1 < kt_len) && (t1_abs >= my_k_beg) && (t1_abs < my_k_end);
                s_tile[nt][0] = ok0 ? (s_tile[nt][0] * scale) : -1e30f;
                s_tile[nt][1] = ok1 ? (s_tile[nt][1] * scale) : -1e30f;
                s_tile[nt][2] = ok0 ? (s_tile[nt][2] * scale) : -1e30f;
                s_tile[nt][3] = ok1 ? (s_tile[nt][3] * scale) : -1e30f;
                tile_m0 = fmaxf(tile_m0, fmaxf(s_tile[nt][0], s_tile[nt][1]));
                tile_m1 = fmaxf(tile_m1, fmaxf(s_tile[nt][2], s_tile[nt][3]));
            }
            tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffu, tile_m0, 1));
            tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffu, tile_m0, 2));
            tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffu, tile_m1, 1));
            tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffu, tile_m1, 2));

            const float m0_new = fmaxf(m0, tile_m0);
            const float m1_new = fmaxf(m1, tile_m1);
            const float alpha0 = (m0_new > -1e20f) ? expf(m0 - m0_new) : 0.0f;
            const float alpha1 = (m1_new > -1e20f) ? expf(m1 - m1_new) : 0.0f;

            float tile_l0 = 0.0f, tile_l1 = 0.0f;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_tile[nt][0] = (s_tile[nt][0] > -1e20f) ? expf(s_tile[nt][0] - m0_new) : 0.0f;
                s_tile[nt][1] = (s_tile[nt][1] > -1e20f) ? expf(s_tile[nt][1] - m0_new) : 0.0f;
                s_tile[nt][2] = (s_tile[nt][2] > -1e20f) ? expf(s_tile[nt][2] - m1_new) : 0.0f;
                s_tile[nt][3] = (s_tile[nt][3] > -1e20f) ? expf(s_tile[nt][3] - m1_new) : 0.0f;
                tile_l0 += s_tile[nt][0] + s_tile[nt][1];
                tile_l1 += s_tile[nt][2] + s_tile[nt][3];
            }
            tile_l0 += __shfl_xor_sync(0xffffffffu, tile_l0, 1);
            tile_l0 += __shfl_xor_sync(0xffffffffu, tile_l0, 2);
            tile_l1 += __shfl_xor_sync(0xffffffffu, tile_l1, 1);
            tile_l1 += __shfl_xor_sync(0xffffffffu, tile_l1, 2);

            l0 = l0 * alpha0 + tile_l0;
            l1 = l1 * alpha1 + tile_l1;
            m0 = m0_new;
            m1 = m1_new;

#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o_acc[dt][0] *= alpha0;
                o_acc[dt][1] *= alpha0;
                o_acc[dt][2] *= alpha1;
                o_acc[dt][3] *= alpha1;
            }

#pragma unroll
            for (int kc = 0; kc < 2; ++kc) {
                const int k_base = kc * 16;
                if (k_base < kt_len) {
                    const uint32_t pa0 = pack_h2(s_tile[kc * 2 + 0][0], s_tile[kc * 2 + 0][1]);
                    const uint32_t pa1 = pack_h2(s_tile[kc * 2 + 0][2], s_tile[kc * 2 + 0][3]);
                    const uint32_t pa2 = pack_h2(s_tile[kc * 2 + 1][0], s_tile[kc * 2 + 1][1]);
                    const uint32_t pa3 = pack_h2(s_tile[kc * 2 + 1][2], s_tile[kc * 2 + 1][3]);
                    const int kv0 = k_base + tig * 2;
                    const int kv1 = kv0 + 8;
                    const bool ok_kv0 = (kv0 + 1 < kt_len);
                    const bool ok_kv0_single = (kv0 < kt_len);
                    const bool ok_kv1 = (kv1 + 1 < kt_len);
                    const bool ok_kv1_single = (kv1 < kt_len);
                    const __half zero_h = __float2half(0.0f);
#pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                        const int d_col = dt * 8 + g;
                        const uint32_t b0 = ok_kv0 ? pack_h2_raw(s_v[kv0][d_col], s_v[kv0 + 1][d_col])
                                                   : (ok_kv0_single ? pack_h2_raw(s_v[kv0][d_col], zero_h) : 0u);
                        const uint32_t b1 = ok_kv1 ? pack_h2_raw(s_v[kv1][d_col], s_v[kv1 + 1][d_col])
                                                   : (ok_kv1_single ? pack_h2_raw(s_v[kv1][d_col], zero_h) : 0u);
                        mma_f16_m16n8k16(o_acc[dt], pa0, pa1, pa2, pa3, b0, b1);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row_ok) {
        const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        float* out0 = out + (static_cast<size_t>(row) * n_head + (h_base + g)) * head_dim;
        float* out1 = out + (static_cast<size_t>(row) * n_head + (h_base + g + 8)) * head_dim;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int d_col = dt * 8 + tig * 2;
            out0[d_col]     = o_acc[dt][0] * inv0;
            out0[d_col + 1] = o_acc[dt][1] * inv0;
            out1[d_col]     = o_acc[dt][2] * inv1;
            out1[d_col + 1] = o_acc[dt][3] * inv1;
        }
    }
#else
    (void)q; (void)cache_k; (void)cache_v; (void)out; (void)d_pos;
    (void)T; (void)n_head; (void)n_kv; (void)head_dim; (void)sw_win; (void)kv_cap; (void)scale;
#endif
}

// Non-TC FlashAttention prefill for Q4_1 / NVFP4 (SM70/SM75 compatible).
// Grid: ((T + 3) / 4, 2 * n_kv), Block: 256 (8 warps).
template <bool IS_NVFP4>
__global__ void __launch_bounds__(256, 1) k_gqa_flash_prefill_qad(
    const float* __restrict__ q,
    const uint8_t* __restrict__ cache_k, const uint8_t* __restrict__ cache_v,
    float* __restrict__ out,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, float scale) {
    const int pos0 = *d_pos;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int row_base = static_cast<int>(blockIdx.x) * 4;
    const int kv_half = static_cast<int>(blockIdx.y);
    const int kv_h = kv_half >> 1;
    const int h_half = (kv_half & 1) * 8;
    const int group = n_head / n_kv;
    const int h_base = kv_h * group + h_half;

    const int w_row = warp >> 1;
    const int row = row_base + w_row;
    const int h_sub = (warp & 1) * 4;
    const bool row_ok = (row < T);
    const int stride = IS_NVFP4 ? kv_nvfp4_stride(n_kv, head_dim) : kv_q4_1_stride(n_kv, head_dim);
    const int b_base = IS_NVFP4 ? (kv_h * (head_dim >> 4)) : (kv_h * (head_dim >> 5));

    // Stage Q in SMEM (16 KiB, disjoint per-thread lanes) to free 16 live registers.
    __shared__ float s_q[4][8][128];
    float o0[4] = {0.f, 0.f, 0.f, 0.f};
    float o1[4] = {0.f, 0.f, 0.f, 0.f};
    float o2[4] = {0.f, 0.f, 0.f, 0.f};
    float o3[4] = {0.f, 0.f, 0.f, 0.f};
    float m_max[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float l_sum[4] = {0.f, 0.f, 0.f, 0.f};

    if (row_ok) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float* qr = q + (static_cast<size_t>(row) * n_head + (h_base + h_sub + j)) * head_dim;
            s_q[w_row][h_sub + j][lane]      = qr[lane];
            s_q[w_row][h_sub + j][lane + 32] = qr[lane + 32];
            s_q[w_row][h_sub + j][lane + 64] = qr[lane + 64];
            s_q[w_row][h_sub + j][lane + 96] = qr[lane + 96];
        }
    }

    const int q_pos = pos0 + row;
    const int my_k_end = q_pos + 1;
    const int my_k_beg = (sw_win > 0 && my_k_end > sw_win) ? (my_k_end - sw_win) : 0;

    const int tile_k_end = pos0 + min(T - 1, row_base + 3) + 1;
    const int min_q_pos = pos0 + row_base + 1;
    const int tile_k_beg = (sw_win > 0 && min_q_pos > sw_win) ? (min_q_pos - sw_win) : 0;

    __shared__ __half s_k[32][128];
    __shared__ __half s_v[32][128];

    const int kv_mask = sw_pow2_mask(kv_cap);
#pragma unroll 1
    for (int kt0 = tile_k_beg; kt0 < tile_k_end; kt0 += 32) {
        const int kt_len = min(32, tile_k_end - kt0);
        for (int idx = tid; idx < kt_len * 32; idx += 256) {
            const int lt = idx >> 5;
            const int lc = idx & 31;
            const int t_abs = kt0 + lt;
            const int slot = sw_slot_fast(t_abs, kv_cap, kv_mask);
            const int elem0 = lc * 4;
            float4 kf, vf;
            if constexpr (IS_NVFP4) {
                const int blk_idx = b_base + (elem0 >> 4);
                const int j0 = elem0 & 15;
                kf = kv_nvfp4_ld4(cache_k + static_cast<size_t>(slot) * stride + blk_idx * 9, j0);
                vf = kv_nvfp4_ld4(cache_v + static_cast<size_t>(slot) * stride + blk_idx * 9, j0);
            } else {
                const int blk_idx = b_base + (elem0 >> 5);
                const int j0 = elem0 & 31;
                kf = kv_q4_1_ld4(cache_k + static_cast<size_t>(slot) * stride + blk_idx * 20, j0);
                vf = kv_q4_1_ld4(cache_v + static_cast<size_t>(slot) * stride + blk_idx * 20, j0);
            }
            *reinterpret_cast<__half2*>(&s_k[lt][elem0 + 0]) = __floats2half2_rn(kf.x, kf.y);
            *reinterpret_cast<__half2*>(&s_k[lt][elem0 + 2]) = __floats2half2_rn(kf.z, kf.w);
            *reinterpret_cast<__half2*>(&s_v[lt][elem0 + 0]) = __floats2half2_rn(vf.x, vf.y);
            *reinterpret_cast<__half2*>(&s_v[lt][elem0 + 2]) = __floats2half2_rn(vf.z, vf.w);
        }
        __syncthreads();

        if (row_ok) {
#pragma unroll 1
            for (int lt = 0; lt < kt_len; ++lt) {
                const int t_abs = kt0 + lt;
                if (t_abs < my_k_beg || t_abs >= my_k_end) continue;
                const float k0 = __half2float(s_k[lt][lane]);
                const float k1 = __half2float(s_k[lt][lane + 32]);
                const float k2 = __half2float(s_k[lt][lane + 64]);
                const float k3 = __half2float(s_k[lt][lane + 96]);
                const float v0 = __half2float(s_v[lt][lane]);
                const float v1 = __half2float(s_v[lt][lane + 32]);
                const float v2 = __half2float(s_v[lt][lane + 64]);
                const float v3 = __half2float(s_v[lt][lane + 96]);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float q0 = s_q[w_row][h_sub + j][lane];
                    const float q1 = s_q[w_row][h_sub + j][lane + 32];
                    const float q2 = s_q[w_row][h_sub + j][lane + 64];
                    const float q3 = s_q[w_row][h_sub + j][lane + 96];
                    float dot = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3;
#pragma unroll
                    for (int d = 16; d > 0; d >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, d);
                    const float s = dot * scale;
                    const float m_new = fmaxf(m_max[j], s);
                    const float alpha = expf(m_max[j] - m_new);
                    const float p = expf(s - m_new);
                    l_sum[j] = l_sum[j] * alpha + p;
                    m_max[j] = m_new;
                    o0[j] = fmaf(o0[j], alpha, p * v0);
                    o1[j] = fmaf(o1[j], alpha, p * v1);
                    o2[j] = fmaf(o2[j], alpha, p * v2);
                    o3[j] = fmaf(o3[j], alpha, p * v3);
                }
            }
        }
        __syncthreads();
    }

    if (row_ok) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float inv_l = (l_sum[j] > 0.0f) ? (1.0f / l_sum[j]) : 0.0f;
            float* out_r = out + (static_cast<size_t>(row) * n_head + (h_base + h_sub + j)) * head_dim;
            out_r[lane]      = o0[j] * inv_l;
            out_r[lane + 32] = o1[j] * inv_l;
            out_r[lane + 64] = o2[j] * inv_l;
            out_r[lane + 96] = o3[j] * inv_l;
        }
    }
}

inline void launch_gqa_flash_prefill_q4_1(
    const float* q, const uint8_t* cache_k, const uint8_t* cache_v, float* out,
    const int* d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, float scale, int sm_major, cudaStream_t stream) {
    if (sm_major >= 8 && n_head == 32 && n_kv == 2 && head_dim == 128) {
        k_gqa_flash_tc_prefill_qad<false><<<dim3(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(n_kv)), 128, 0, stream>>>(
            q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, head_dim, sw_win, kv_cap, scale);
    } else if (n_head == 32 && n_kv == 2 && head_dim == 128) {
        k_gqa_flash_prefill_qad<false><<<dim3(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(2 * n_kv)), 256, 0, stream>>>(
            q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, head_dim, sw_win, kv_cap, scale);
    } else {
        k_gqa_attention_q4_1_w<<<dim3(static_cast<unsigned>(n_head), static_cast<unsigned>(T)), 256, 0, stream>>>(
            q, cache_k, cache_v, out, d_pos, n_head, n_kv, head_dim, sw_win, kv_cap, true, scale);
    }
}

inline void launch_gqa_flash_prefill_nvfp4(
    const float* q, const uint8_t* cache_k, const uint8_t* cache_v, float* out,
    const int* d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, float scale, int sm_major, cudaStream_t stream) {
    if (sm_major >= 8 && n_head == 32 && n_kv == 2 && head_dim == 128) {
        k_gqa_flash_tc_prefill_qad<true><<<dim3(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(n_kv)), 128, 0, stream>>>(
            q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, head_dim, sw_win, kv_cap, scale);
    } else if (n_head == 32 && n_kv == 2 && head_dim == 128) {
        k_gqa_flash_prefill_qad<true><<<dim3(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(2 * n_kv)), 256, 0, stream>>>(
            q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, head_dim, sw_win, kv_cap, scale);
    } else {
        k_gqa_attention_nvfp4_w<<<dim3(static_cast<unsigned>(n_head), static_cast<unsigned>(T)), 256, 0, stream>>>(
            q, cache_k, cache_v, out, d_pos, n_head, n_kv, head_dim, sw_win, kv_cap, true, scale);
    }
}

// Tensor Core (mma.m16n8k16) GQA-16:1 FlashAttention-2 prefill for head_dim=128, n_head=32, n_kv=2.
// Each warp handles 1 query token across all 16 query heads (M=16) simultaneously, keeping Q and P in registers.
// Grid: ((T + 3) / 4, n_kv), Block: 128 (4 warps).
__global__ void __launch_bounds__(128) k_gqa_flash_tc_prefill(
    const float* __restrict__ q,
    const __half* __restrict__ cache_k, const __half* __restrict__ cache_v,
    float* __restrict__ out,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, float scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int pos0 = *d_pos;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;   // 0..7
    const int tig = lane & 3;  // 0..3

    const int row_base = static_cast<int>(blockIdx.x) * 4;
    const int kv_h = static_cast<int>(blockIdx.y);
    const int h_base = kv_h * 16;
    const int row = row_base + warp;
    const bool row_ok = (row < T);

    // Load Q[16 heads, 128 dims] into packed half2 registers: 8 K-chunks of 16, 4 regs/chunk
    uint32_t qa[8][4] = {};
    if (row_ok) {
        const float* q0_ptr = q + (static_cast<size_t>(row) * n_head + (h_base + g)) * head_dim;
        const float* q1_ptr = q + (static_cast<size_t>(row) * n_head + (h_base + g + 8)) * head_dim;
#pragma unroll
        for (int kc = 0; kc < 8; ++kc) {
            const int d0 = kc * 16 + tig * 2;
            const int d1 = d0 + 8;
            qa[kc][0] = pack_h2(q0_ptr[d0], q0_ptr[d0 + 1]);
            qa[kc][1] = pack_h2(q1_ptr[d0], q1_ptr[d0 + 1]);
            qa[kc][2] = pack_h2(q0_ptr[d1], q0_ptr[d1 + 1]);
            qa[kc][3] = pack_h2(q1_ptr[d1], q1_ptr[d1 + 1]);
        }
    }

    float o_acc[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;
    }
    float m0 = -1e30f, m1 = -1e30f; // m0 for head g, m1 for head g+8
    float l0 = 0.0f, l1 = 0.0f;

    const int q_pos = pos0 + row;
    const int my_k_end = q_pos + 1;
    const int my_k_beg = (sw_win > 0 && my_k_end > sw_win) ? (my_k_end - sw_win) : 0;

    const int tile_k_end = pos0 + min(T - 1, row_base + 3) + 1;
    const int min_q_pos = pos0 + row_base + 1;
    const int tile_k_beg = (sw_win > 0 && min_q_pos > sw_win) ? (min_q_pos - sw_win) : 0;

    __shared__ __half s_k[32][136];
    __shared__ __half s_v[32][136];

    const int kv_mask = sw_pow2_mask(kv_cap);
    for (int kt0 = tile_k_beg; kt0 < tile_k_end; kt0 += 32) {
        const int kt_len = min(32, tile_k_end - kt0);
        for (int idx = tid; idx < kt_len * 16; idx += 128) {
            const int lt = idx >> 4;   // 0..31
            const int lc = idx & 15;   // 0..15 -> 8 halfs each = 128
            const int t_abs = kt0 + lt;
            const int slot = sw_slot_fast(t_abs, kv_cap, kv_mask);
            const size_t kv_off = (static_cast<size_t>(slot) * n_kv + kv_h) * head_dim + lc * 8;
            *reinterpret_cast<uint4*>(&s_k[lt][lc * 8]) = *reinterpret_cast<const uint4*>(cache_k + kv_off);
            *reinterpret_cast<uint4*>(&s_v[lt][lc * 8]) = *reinterpret_cast<const uint4*>(cache_v + kv_off);
        }
        __syncthreads();

        if (row_ok) {
            // Compute S = Q * K^T for up to 32 KV tokens (4 N-tiles of 8)
            float s_tile[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_tile[nt][0] = s_tile[nt][1] = s_tile[nt][2] = s_tile[nt][3] = 0.0f;
                const int kt_tok = nt * 8 + g;
                const bool kt_valid = (kt_tok < kt_len);
#pragma unroll
                for (int kc = 0; kc < 8; ++kc) {
                    const int d0 = kc * 16 + tig * 2;
                    const int d1 = d0 + 8;
                    const uint32_t b0 = kt_valid ? *reinterpret_cast<const uint32_t*>(&s_k[kt_tok][d0]) : 0u;
                    const uint32_t b1 = kt_valid ? *reinterpret_cast<const uint32_t*>(&s_k[kt_tok][d1]) : 0u;
                    mma_f16_m16n8k16(s_tile[nt], qa[kc][0], qa[kc][1], qa[kc][2], qa[kc][3], b0, b1);
                }
            }

            // Apply scale + causal/sliding mask and find row-wise max across all 32 tokens
            float tile_m0 = -1e30f, tile_m1 = -1e30f;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int t0_abs = kt0 + nt * 8 + tig * 2;
                const int t1_abs = t0_abs + 1;
                const bool ok0 = (nt * 8 + tig * 2 < kt_len) && (t0_abs >= my_k_beg) && (t0_abs < my_k_end);
                const bool ok1 = (nt * 8 + tig * 2 + 1 < kt_len) && (t1_abs >= my_k_beg) && (t1_abs < my_k_end);
                s_tile[nt][0] = ok0 ? (s_tile[nt][0] * scale) : -1e30f;
                s_tile[nt][1] = ok1 ? (s_tile[nt][1] * scale) : -1e30f;
                s_tile[nt][2] = ok0 ? (s_tile[nt][2] * scale) : -1e30f;
                s_tile[nt][3] = ok1 ? (s_tile[nt][3] * scale) : -1e30f;
                tile_m0 = fmaxf(tile_m0, fmaxf(s_tile[nt][0], s_tile[nt][1]));
                tile_m1 = fmaxf(tile_m1, fmaxf(s_tile[nt][2], s_tile[nt][3]));
            }
            tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffu, tile_m0, 1));
            tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffu, tile_m0, 2));
            tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffu, tile_m1, 1));
            tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffu, tile_m1, 2));

            const float m0_new = fmaxf(m0, tile_m0);
            const float m1_new = fmaxf(m1, tile_m1);
            const float alpha0 = (m0_new > -1e20f) ? expf(m0 - m0_new) : 0.0f;
            const float alpha1 = (m1_new > -1e20f) ? expf(m1 - m1_new) : 0.0f;

            float tile_l0 = 0.0f, tile_l1 = 0.0f;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_tile[nt][0] = (s_tile[nt][0] > -1e20f) ? expf(s_tile[nt][0] - m0_new) : 0.0f;
                s_tile[nt][1] = (s_tile[nt][1] > -1e20f) ? expf(s_tile[nt][1] - m0_new) : 0.0f;
                s_tile[nt][2] = (s_tile[nt][2] > -1e20f) ? expf(s_tile[nt][2] - m1_new) : 0.0f;
                s_tile[nt][3] = (s_tile[nt][3] > -1e20f) ? expf(s_tile[nt][3] - m1_new) : 0.0f;
                tile_l0 += s_tile[nt][0] + s_tile[nt][1];
                tile_l1 += s_tile[nt][2] + s_tile[nt][3];
            }
            tile_l0 += __shfl_xor_sync(0xffffffffu, tile_l0, 1);
            tile_l0 += __shfl_xor_sync(0xffffffffu, tile_l0, 2);
            tile_l1 += __shfl_xor_sync(0xffffffffu, tile_l1, 1);
            tile_l1 += __shfl_xor_sync(0xffffffffu, tile_l1, 2);

            l0 = l0 * alpha0 + tile_l0;
            l1 = l1 * alpha1 + tile_l1;
            m0 = m0_new;
            m1 = m1_new;

            // Rescale O accumulators
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o_acc[dt][0] *= alpha0;
                o_acc[dt][1] *= alpha0;
                o_acc[dt][2] *= alpha1;
                o_acc[dt][3] *= alpha1;
            }

            // Compute O += P * V for 2 K-chunks of 16 KV tokens (kt=0..15, kt=16..31)
#pragma unroll
            for (int kc = 0; kc < 2; ++kc) {
                const int k_base = kc * 16;
                if (k_base >= kt_len) break;
                const uint32_t pa0 = pack_h2(s_tile[kc * 2 + 0][0], s_tile[kc * 2 + 0][1]);
                const uint32_t pa1 = pack_h2(s_tile[kc * 2 + 0][2], s_tile[kc * 2 + 0][3]);
                const uint32_t pa2 = pack_h2(s_tile[kc * 2 + 1][0], s_tile[kc * 2 + 1][1]);
                const uint32_t pa3 = pack_h2(s_tile[kc * 2 + 1][2], s_tile[kc * 2 + 1][3]);
                const int kv0 = k_base + tig * 2;
                const int kv1 = kv0 + 8;
                const bool ok_kv0 = (kv0 + 1 < kt_len);
                const bool ok_kv0_single = (kv0 < kt_len);
                const bool ok_kv1 = (kv1 + 1 < kt_len);
                const bool ok_kv1_single = (kv1 < kt_len);
                const __half zero_h = __float2half(0.0f);
#pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    const int d_col = dt * 8 + g;
                    const uint32_t b0 = ok_kv0 ? pack_h2_raw(s_v[kv0][d_col], s_v[kv0 + 1][d_col])
                                               : (ok_kv0_single ? pack_h2_raw(s_v[kv0][d_col], zero_h) : 0u);
                    const uint32_t b1 = ok_kv1 ? pack_h2_raw(s_v[kv1][d_col], s_v[kv1 + 1][d_col])
                                               : (ok_kv1_single ? pack_h2_raw(s_v[kv1][d_col], zero_h) : 0u);
                    mma_f16_m16n8k16(o_acc[dt], pa0, pa1, pa2, pa3, b0, b1);
                }
            }
        }
        __syncthreads();
    }

    if (row_ok) {
        const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        float* out0 = out + (static_cast<size_t>(row) * n_head + (h_base + g)) * head_dim;
        float* out1 = out + (static_cast<size_t>(row) * n_head + (h_base + g + 8)) * head_dim;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int d_col = dt * 8 + tig * 2;
            out0[d_col]     = o_acc[dt][0] * inv0;
            out0[d_col + 1] = o_acc[dt][1] * inv0;
            out1[d_col]     = o_acc[dt][2] * inv1;
            out1[d_col + 1] = o_acc[dt][3] * inv1;
        }
    }
#else
    (void)q; (void)cache_k; (void)cache_v; (void)out; (void)d_pos;
    (void)T; (void)n_head; (void)n_kv; (void)head_dim; (void)sw_win; (void)kv_cap; (void)scale;
#endif
}

__global__ void k_attn_gate(float* __restrict__ attn_out, const float* __restrict__ gate, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        const float g = gate[i];
        attn_out[i] *= 1.0f / (1.0f + expf(-g));
    }
}

__global__ void k_swiglu(const float* __restrict__ gate, const float* __restrict__ up,
                         float* __restrict__ out, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        const float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

__global__ void k_swiglu_inplace(float* __restrict__ gate_io, const float* __restrict__ up, int total) {
    const int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int n4 = total >> 2;
    if (idx4 < n4) {
        float4 g = reinterpret_cast<const float4*>(gate_io)[idx4];
        const float4 u = reinterpret_cast<const float4*>(up)[idx4];
        g.x = (g.x / (1.0f + expf(-g.x))) * u.x;
        g.y = (g.y / (1.0f + expf(-g.y))) * u.y;
        g.z = (g.z / (1.0f + expf(-g.z))) * u.z;
        g.w = (g.w / (1.0f + expf(-g.w))) * u.w;
        reinterpret_cast<float4*>(gate_io)[idx4] = g;
    } else if (idx4 == n4) {
        for (int i = n4 << 2; i < total; ++i) {
            const float g = gate_io[i];
            gate_io[i] = (g / (1.0f + expf(-g))) * up[i];
        }
    }
}

__global__ void k_fill_mask_rows(float* __restrict__ df_x, const float* __restrict__ mask_emb, int M, int H) {
    const int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int h4 = H >> 2;
    if (idx4 < h4) {
        const float4 mv = __ldg(reinterpret_cast<const float4*>(mask_emb) + idx4);
        for (int r = 1; r < M; ++r) {
            reinterpret_cast<float4*>(df_x + static_cast<size_t>(r) * H)[idx4] = mv;
        }
    }
}

__global__ void k_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) dst[i] = __float2half_rn(src[i]);
}

__global__ void k_f32_to_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) dst[i] = glimmer_f32_to_bf16(src[i]);
}

__global__ void k_softcap_scale(float* __restrict__ logits, int total, float scale, float softcap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        float v = logits[i] * scale;
        if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
        logits[i] = v;
    }
}

// Greedy argmax over vocab for T rows. Grid: (T), Block: 256
__global__ void k_argmax(const float* __restrict__ logits, int32_t* __restrict__ out_ids, int vocab) {
    const int row = blockIdx.x;
    const float* lr = logits + static_cast<size_t>(row) * vocab;
    float best_v = -INFINITY;
    int best_i = 0x7fffffff;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        const float v = lr[i];
        if (!isnan(v) && (v > best_v || (v == best_v && i < best_i))) {
            best_v = v;
            best_i = i;
        }
    }
    __shared__ float s_val[8];
    __shared__ int s_idx[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int d = 16; d > 0; d >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, d);
        const int oi = __shfl_xor_sync(0xffffffffu, best_i, d);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) { s_val[warp] = best_v; s_idx[warp] = best_i; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float fv = s_val[0];
        int fi = s_idx[0];
        for (int w = 1; w < 8; ++w) {
            if (s_val[w] > fv || (s_val[w] == fv && s_idx[w] < fi)) {
                fv = s_val[w];
                fi = s_idx[w];
            }
        }
        out_ids[row] = (fi >= 0 && fi < vocab) ? fi : 0;
    }
}

__global__ void k_dflash_conv(const float* __restrict__ x, const float* __restrict__ delta,
                              const float* __restrict__ base, float* __restrict__ y,
                              int rows, int H, int side) {
    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    if (b >= rows || c >= H) return;
    const size_t i = static_cast<size_t>(b) * H + c;
    const float* d = delta + static_cast<size_t>(b) * 1664 + side * 832 + (c >> 4);
    const float* bk = base + side * 2 * H + c;
    const float a = (bk[0] + d[0]) * x[i];
    const float p = (b == 0) ? 0.0f : ((bk[H] + d[416]) * x[i - H]);
    y[i] = a + p;
}

// Parallel GPU temperature sampling per row (eliminates 13 MB D2H copy + CPU sort in DFlash-2 verify).
// Grid: (count), Block: 256
__global__ void k_sample_logits(const float* __restrict__ logits, int32_t* __restrict__ out_ids,
                                int vocab, float inv_temp, float min_p, uint64_t seed) {
    const int row = blockIdx.x;
    const float* lr = logits + static_cast<size_t>(row) * vocab;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float s_buf[8];

    // 1) Exact row max
    float mx = -1e30f;
    for (int i = tid; i < vocab; i += blockDim.x) mx = fmaxf(mx, lr[i]);
    for (int d = 16; d > 0; d >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
    if (lane == 0) s_buf[warp] = mx;
    __syncthreads();
    if (tid == 0) {
        float fm = s_buf[0];
        for (int w = 1; w < 8; ++w) fm = fmaxf(fm, s_buf[w]);
        s_buf[0] = fm;
    }
    __syncthreads();
    const float row_max = s_buf[0];
    __syncthreads();
    const float min_logit = (min_p > 0.0f) ? (row_max + logf(min_p) / inv_temp) : -1e30f;

    // 2) Exact sum of exp((v - max) * inv_temp)
    float sum = 0.0f;
    for (int i = tid; i < vocab; i += blockDim.x) {
        const float v = lr[i];
        if (v >= min_logit) sum += expf((v - row_max) * inv_temp);
    }
    for (int d = 16; d > 0; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
    if (lane == 0) s_buf[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        float fs = 0.0f;
        for (int w = 0; w < 8; ++w) fs += s_buf[w];
        s_buf[0] = fs;
    }
    __syncthreads();
    const float total_sum = s_buf[0];

    // 3) Deterministic SplitMix64 uniform draw in [0, total_sum)
    if (tid == 0) {
        uint64_t z = seed + static_cast<uint64_t>(row) * 0x9e3779b97f4a7c15ULL;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        z = z ^ (z >> 31);
        const float u = static_cast<float>(z >> 40) * (1.0f / 16777216.0f);
        s_buf[1] = u * total_sum;
        s_buf[2] = 0.0f; // running prefix
    }
    __syncthreads();
    const float target = s_buf[1];

    // 4) Block-level chunked CDF scan (256 elements per step)
    __shared__ float s_chunk[256];
    __shared__ int s_done;
    __shared__ int s_last_pos;
    if (tid == 0) {
        s_done = 0;
        s_last_pos = -1;
    }
    __syncthreads();

    for (int base = 0; base < vocab; base += 256) {
        const int i = base + tid;
        float w = 0.0f;
        if (i < vocab) {
            const float v = lr[i];
            if (v >= min_logit) w = expf((v - row_max) * inv_temp);
        }
        s_chunk[tid] = w;
        __syncthreads();
        if (tid == 0) {
            float acc = s_buf[2];
            for (int k = 0; k < 256; ++k) {
                const int idx = base + k;
                if (idx >= vocab) break;
                const float wk = s_chunk[k];
                if (wk > 0.0f) {
                    s_last_pos = idx;
                    acc += wk;
                    if (acc > target) {
                        out_ids[row] = idx;
                        s_done = 1;
                        break;
                    }
                }
            }
            s_buf[2] = acc;
        }
        __syncthreads();
        if (s_done) return;
    }
    if (tid == 0) out_ids[row] = (s_last_pos >= 0) ? s_last_pos : 0;
}

__global__ void k_add(float* __restrict__ x, const float* __restrict__ y, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) x[i] += y[i];
}

struct DraftCand {
    float score;
    int32_t id;
};

// 2-stage vectorized exact argmax over vocab for T rows.
// Stage 1: Grid (splits, T), Block 256 (float4 LDG.128 across 256..320 CTAs).
// Stage 2: Grid (T), Block 32 (single-warp exact reduction, bitwise identical tie-breaking).
__global__ void __launch_bounds__(256) k_argmax_s1(
    const float* __restrict__ logits, DraftCand* __restrict__ part, int vocab, int splits) {
    const int sp = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const float* lr = logits + static_cast<size_t>(row) * vocab;

    const int v4 = vocab >> 2;
    const int c4 = (v4 + splits - 1) / splits;
    const int s4 = sp * c4;
    const int e4 = min(v4, s4 + c4);

    float best_v = -INFINITY;
    int best_i = 0x7fffffff;
    const float4* lr4 = reinterpret_cast<const float4*>(lr);
    for (int i4 = s4 + tid; i4 < e4; i4 += 256) {
        const float4 v = __ldg(lr4 + i4);
        const int base = i4 << 2;
        if (!isnan(v.x) && (v.x > best_v || (v.x == best_v && base < best_i))) { best_v = v.x; best_i = base; }
        if (!isnan(v.y) && (v.y > best_v || (v.y == best_v && base + 1 < best_i))) { best_v = v.y; best_i = base + 1; }
        if (!isnan(v.z) && (v.z > best_v || (v.z == best_v && base + 2 < best_i))) { best_v = v.z; best_i = base + 2; }
        if (!isnan(v.w) && (v.w > best_v || (v.w == best_v && base + 3 < best_i))) { best_v = v.w; best_i = base + 3; }
    }
    if (sp == splits - 1) {
        for (int i = (v4 << 2) + tid; i < vocab; i += 256) {
            const float v = lr[i];
            if (!isnan(v) && (v > best_v || (v == best_v && i < best_i))) { best_v = v; best_i = i; }
        }
    }

    __shared__ float s_val[8];
    __shared__ int s_idx[8];
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, d);
        const int oi = __shfl_xor_sync(0xffffffffu, best_i, d);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { s_val[warp] = best_v; s_idx[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float fv = (lane < 8) ? s_val[lane] : -INFINITY;
        int fi = (lane < 8) ? s_idx[lane] : 0x7fffffff;
#pragma unroll
        for (int d = 4; d > 0; d >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, fv, d);
            const int oi = __shfl_xor_sync(0xffffffffu, fi, d);
            if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
        }
        if (lane == 0) {
            part[row * splits + sp] = {fv, fi};
        }
    }
}

__global__ void __launch_bounds__(32) k_argmax_s2(
    const DraftCand* __restrict__ part, int32_t* __restrict__ out_ids, int splits, int vocab) {
    const int row = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    float fv = (lane < splits) ? part[row * splits + lane].score : -INFINITY;
    int fi = (lane < splits) ? part[row * splits + lane].id : 0x7fffffff;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, fv, d);
        const int oi = __shfl_xor_sync(0xffffffffu, fi, d);
        if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
    }
    if (lane == 0) out_ids[row] = (fi >= 0 && fi < vocab) ? fi : 0;
}

// 2-stage vectorized exact Top-16 over vocab for 15 draft rows.
// Stage 1: Grid (16, 15) = 240 CTAs, Block 256. float4 LDG.128 + ballot-gated warp Top-16.
// Stage 2: Grid (15), Block 32. 16-way parallel warp merge of 16 sorted lists -> exact global Top-16.
// Validity is tracked via per-split candidate counts (part_cnt) so empty/all-NaN slots use {-INFINITY, 0}
// and never emit invalid sentinel token IDs.
__global__ void __launch_bounds__(256) k_topk16_s1(
    const float* __restrict__ logits, DraftCand* __restrict__ part,
    uint8_t* __restrict__ part_cnt, int vocab, int splits) {
    const int sp = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const float* lr = logits + static_cast<size_t>(row) * vocab;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ DraftCand w_cand[8][16];
    __shared__ uint8_t w_cnt[8];
    if (lane < 16) w_cand[warp][lane] = {-INFINITY, 0};
    if (lane == 0) w_cnt[warp] = 0;
    __syncwarp();

    auto insert_cand = [&](float cv, int ci, float& thresh, int& last_id, uint8_t& cnt) {
        if (isnan(cv)) return;
        const bool enters = (cnt < 16) || (cv > thresh) || (cv == thresh && ci < last_id);
        if (enters) {
            if (lane == 0) {
                DraftCand* wc = w_cand[warp];
                const int cur_n = static_cast<int>(w_cnt[warp]);
                int pos = cur_n;
                if (cur_n < 16) {
                    w_cnt[warp] = static_cast<uint8_t>(cur_n + 1);
                } else {
                    pos = 16;
                }
                while (pos > 0 && (cv > wc[pos - 1].score || (cv == wc[pos - 1].score && ci < wc[pos - 1].id))) {
                    if (pos < 16) wc[pos] = wc[pos - 1];
                    --pos;
                }
                if (pos < 16) wc[pos] = {cv, ci};
            }
            __syncwarp();
            cnt = static_cast<uint8_t>(__shfl_sync(0xffffffffu, static_cast<int>(w_cnt[warp]), 0));
            if (cnt == 16) {
                thresh = __shfl_sync(0xffffffffu, w_cand[warp][15].score, 0);
                last_id = __shfl_sync(0xffffffffu, w_cand[warp][15].id, 0);
            }
        }
    };

    const int v4 = vocab >> 2;
    const int c4 = (v4 + splits - 1) / splits;
    const int s4 = sp * c4;
    const int e4 = min(v4, s4 + c4);
    const float4* lr4 = reinterpret_cast<const float4*>(lr);

    uint8_t cnt = 0;
    float thresh = -INFINITY;
    int last_id = 0;
    for (int base4 = s4; base4 < e4; base4 += 256) {
        const int i4 = base4 + tid;
        float4 v = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        if (i4 < e4) v = __ldg(lr4 + i4);
        const bool not_full = (cnt < 16);
        const int id0 = i4 << 2;
        const bool ok0 = !isnan(v.x) && (not_full || v.x > thresh || (v.x == thresh && id0 < last_id));
        const bool ok1 = !isnan(v.y) && (not_full || v.y > thresh || (v.y == thresh && (id0 + 1) < last_id));
        const bool ok2 = !isnan(v.z) && (not_full || v.z > thresh || (v.z == thresh && (id0 + 2) < last_id));
        const bool ok3 = !isnan(v.w) && (not_full || v.w > thresh || (v.w == thresh && (id0 + 3) < last_id));
        unsigned int mask = __ballot_sync(0xffffffffu, (i4 < e4) && (ok0 || ok1 || ok2 || ok3));
        while (mask) {
            const int src = __ffs(mask) - 1;
            mask &= mask - 1u;
            const int ci0 = (base4 + warp * 32 + src) << 2;
#pragma unroll 1
            for (int j = 0; j < 4; ++j) {
                const float lane_v = (j == 0) ? v.x : ((j == 1) ? v.y : ((j == 2) ? v.z : v.w));
                const float cv = __shfl_sync(0xffffffffu, lane_v, src);
                insert_cand(cv, ci0 + j, thresh, last_id, cnt);
            }
        }
    }
    if (sp == splits - 1 && (vocab & 3) != 0) {
        const int i = (v4 << 2) + tid;
        const float v = (i < vocab) ? lr[i] : -INFINITY;
        const bool not_full = (cnt < 16);
        unsigned int mask = __ballot_sync(
            0xffffffffu, (i < vocab) && !isnan(v) && (not_full || v > thresh || (v == thresh && i < last_id)));
        while (mask) {
            const int src = __ffs(mask) - 1;
            mask &= mask - 1u;
            const float cv = __shfl_sync(0xffffffffu, v, src);
            const int ci = (v4 << 2) + warp * 32 + src;
            insert_cand(cv, ci, thresh, last_id, cnt);
        }
    }
    __syncthreads();

    // 8-lane parallel warp merge of 8 sorted top-16 lists into part[(row * splits + sp) * 16 + 0..15]
    if (warp == 0) {
        const int my_cnt = (lane < 8) ? static_cast<int>(w_cnt[lane]) : 0;
        int ptr = 0;
        bool cur_valid = (lane < 8) && (ptr < my_cnt);
        DraftCand cur = cur_valid ? w_cand[lane][0] : DraftCand{-INFINITY, 0};
        DraftCand* dst = part + (row * splits + sp) * 16;
        uint8_t merged_cnt = 0;
#pragma unroll 1
        for (int k = 0; k < 16; ++k) {
            int bval = cur_valid ? 1 : 0;
            float bv = cur.score;
            int bi = cur.id;
            int bw = lane;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const int oval = __shfl_xor_sync(0xffffffffu, bval, off);
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                const int ow = __shfl_xor_sync(0xffffffffu, bw, off);
                if (oval && (!bval || ov > bv || (ov == bv && oi < bi))) {
                    bval = oval; bv = ov; bi = oi; bw = ow;
                }
            }
            if (lane == 0) {
                if (bval) {
                    dst[k] = {bv, bi};
                    ++merged_cnt;
                } else {
                    dst[k] = {-INFINITY, 0};
                }
            }
            if (bval && cur_valid && lane == bw) {
                ++ptr;
                cur_valid = (ptr < my_cnt);
                cur = cur_valid ? w_cand[lane][ptr] : DraftCand{-INFINITY, 0};
            }
        }
        if (lane == 0) part_cnt[row * splits + sp] = merged_cnt;
    }
}

__global__ void __launch_bounds__(32) k_topk16_s2(
    const DraftCand* __restrict__ part, const uint8_t* __restrict__ part_cnt,
    DraftCand* __restrict__ out, int splits, int vocab, uint8_t* __restrict__ out_cnt = nullptr,
    const float* __restrict__ part_lse_m = nullptr,
    const float* __restrict__ part_lse_s = nullptr,
    float* __restrict__ out_row_alpha = nullptr) {
    const int row = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    const DraftCand* my_list = (lane < splits) ? (part + (row * splits + lane) * 16) : nullptr;
    const int my_cnt = (lane < splits) ? static_cast<int>(part_cnt[row * splits + lane]) : 0;
    int ptr = 0;
    bool cur_valid = (my_list != nullptr) && (ptr < my_cnt);
    DraftCand cur = cur_valid ? my_list[0] : DraftCand{-INFINITY, 0};
    uint8_t valid_n = 0;
#pragma unroll 1
    for (int k = 0; k < 16; ++k) {
        int bval = cur_valid ? 1 : 0;
        float bv = cur.score;
        int bi = cur.id;
        int bs = lane;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const int oval = __shfl_xor_sync(0xffffffffu, bval, off);
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            const int os = __shfl_xor_sync(0xffffffffu, bs, off);
            if (oval && (!bval || ov > bv || (ov == bv && oi < bi))) {
                bval = oval; bv = ov; bi = oi; bs = os;
            }
        }
        if (lane == 0) {
            const bool valid = (bval != 0 && bi >= 0 && bi < vocab && !isnan(bv));
            out[row * 16 + k] = valid ? DraftCand{bv, bi} : DraftCand{-INFINITY, 0};
            if (valid) ++valid_n;
        }
        if (bval && cur_valid && lane == bs) {
            ++ptr;
            cur_valid = (ptr < my_cnt);
            cur = cur_valid ? my_list[ptr] : DraftCand{-INFINITY, 0};
        }
    }
    if (lane == 0 && out_cnt) out_cnt[row] = valid_n;
    if (part_lse_m != nullptr && part_lse_s != nullptr && out_row_alpha != nullptr) {
        __syncwarp();
        const int vn = __shfl_sync(0xffffffffu, static_cast<int>(valid_n), 0);
        const float m_v = (lane < splits) ? part_lse_m[row * splits + lane] : -INFINITY;
        const float s_v = (lane < splits) ? part_lse_s[row * splits + lane] : 0.0f;
        float g_max = m_v;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            g_max = fmaxf(g_max, __shfl_xor_sync(0xffffffffu, g_max, off));
        }
        float g_sum = (isfinite(m_v) && isfinite(g_max)) ? (s_v * expf(m_v - g_max)) : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            g_sum += __shfl_xor_sync(0xffffffffu, g_sum, off);
        }
        const float t_max = (vn > 0) ? out[row * 16].score : -INFINITY;
        float t_sum = 0.0f;
        if (lane < vn) {
            const float sc = out[row * 16 + lane].score;
            if (isfinite(sc) && isfinite(t_max)) t_sum = expf(sc - t_max);
        }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            t_sum += __shfl_xor_sync(0xffffffffu, t_sum, off);
        }
        if (lane == 0) {
            const float logz_full = (isfinite(g_max) && g_sum > 0.0f) ? (g_max + logf(g_sum)) : -INFINITY;
            const float logz_top = (vn > 0 && isfinite(t_max) && t_sum > 0.0f) ? (t_max + logf(t_sum)) : -INFINITY;
            out_row_alpha[row] = (vn > 0 && isfinite(logz_full) && isfinite(logz_top))
                                     ? fmaxf(1e-4f, fminf(1.0f, expf(logz_top - logz_full)))
                                     : 1.0f;
        }
    }
}

// Single-pass exact Top-16 per row over vocab for 15 draft rows (rows 0..14 of logits[15, vocab]).
// Uses warp-ballot threshold gating: 99.98%+ of logits skip insertion, collapsing 16 scans into 1.
// Grid: (15), Block: 256
__global__ void k_topk16(const float* __restrict__ logits, DraftCand* __restrict__ out,
                         int vocab, uint8_t* __restrict__ out_cnt = nullptr) {
    const int row = blockIdx.x;
    const float* lr = logits + static_cast<size_t>(row) * vocab;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ DraftCand w_cand[8][16];
    __shared__ uint8_t w_cnt[8];
    if (lane < 16) w_cand[warp][lane] = {-INFINITY, 0};
    if (lane == 0) w_cnt[warp] = 0;
    __syncwarp();

    uint8_t cnt = 0;
    float thresh = -INFINITY;
    int last_id = 0;
    for (int base = 0; base < vocab; base += blockDim.x) {
        const int i = base + tid;
        const float v = (i < vocab) ? lr[i] : -INFINITY;
        const bool not_full = (cnt < 16);
        const bool hit = (i < vocab) && !isnan(v) && (not_full || v > thresh || (v == thresh && i < last_id));
        unsigned int mask = __ballot_sync(0xffffffffu, hit);
        if (mask) {
            // Drain all lanes above current warp threshold in deterministic lane order
            while (mask) {
                const int src = __ffs(mask) - 1;
                mask &= mask - 1u;
                const float cv = __shfl_sync(0xffffffffu, v, src);
                const int ci = base + warp * 32 + src;
                if ((cnt < 16 || cv > thresh || (cv == thresh && ci < last_id)) && lane == 0) {
                    DraftCand* wc = w_cand[warp];
                    const int cur_n = static_cast<int>(w_cnt[warp]);
                    int pos = cur_n;
                    if (cur_n < 16) {
                        w_cnt[warp] = static_cast<uint8_t>(cur_n + 1);
                    } else {
                        pos = 16;
                    }
                    while (pos > 0 && (cv > wc[pos - 1].score || (cv == wc[pos - 1].score && ci < wc[pos - 1].id))) {
                        if (pos < 16) wc[pos] = wc[pos - 1];
                        --pos;
                    }
                    if (pos < 16) wc[pos] = {cv, ci};
                }
                __syncwarp();
                cnt = static_cast<uint8_t>(__shfl_sync(0xffffffffu, static_cast<int>(w_cnt[warp]), 0));
                if (cnt == 16) {
                    thresh = __shfl_sync(0xffffffffu, w_cand[warp][15].score, 0);
                    last_id = __shfl_sync(0xffffffffu, w_cand[warp][15].id, 0);
                }
            }
        }
    }
    __syncthreads();

    // 8-lane parallel warp merge of 8 sorted top-16 lists into out[row * 16 + 0..15] (zero local memory).
    if (warp == 0) {
        const int my_cnt = (lane < 8) ? static_cast<int>(w_cnt[lane]) : 0;
        int ptr = 0;
        bool cur_valid = (lane < 8) && (ptr < my_cnt);
        DraftCand cur = cur_valid ? w_cand[lane][0] : DraftCand{-INFINITY, 0};
        uint8_t valid_n = 0;
#pragma unroll 1
        for (int k = 0; k < 16; ++k) {
            int bval = cur_valid ? 1 : 0;
            float bv = cur.score;
            int bi = cur.id;
            int bw = lane;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const int oval = __shfl_xor_sync(0xffffffffu, bval, off);
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                const int ow = __shfl_xor_sync(0xffffffffu, bw, off);
                if (oval && (!bval || ov > bv || (ov == bv && oi < bi))) {
                    bval = oval; bv = ov; bi = oi; bw = ow;
                }
            }
            if (lane == 0) {
                const bool valid = (bval != 0 && bi >= 0 && bi < vocab && !isnan(bv));
                out[row * 16 + k] = valid ? DraftCand{bv, bi} : DraftCand{-INFINITY, 0};
                if (valid) ++valid_n;
            }
            if (bval && cur_valid && lane == bw) {
                ++ptr;
                cur_valid = (ptr < my_cnt);
                cur = cur_valid ? w_cand[lane][ptr] : DraftCand{-INFINITY, 0};
            }
        }
        if (lane == 0 && out_cnt) out_cnt[row] = valid_n;
    }
}

// Bilinear selector scoring: Grid: (32, 15), Block: 256 (8 warps per block, 256 pairs per row)
__global__ void k_dflash_pairs(const __nv_bfloat16* __restrict__ pred_cb,
                               const __nv_bfloat16* __restrict__ succ_cb,
                               const DraftCand* __restrict__ cand,
                               const float* __restrict__ gate,
                               float* __restrict__ scores,
                               int anchor_id, int rank) {
    const int row = blockIdx.y;
    const int j = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int pred_id = row ? cand[(row - 1) * 16 + (j >> 4)].id : anchor_id;
    const DraftCand succ = cand[row * 16 + (j & 15)];

    float v = 0.0f;
    for (int k = lane; k < rank; k += 32) {
        const float a = glimmer_bf16_to_f32(pred_cb[static_cast<size_t>(pred_id) * rank + k]) * gate[row * rank + k];
        v = fmaf(a, glimmer_bf16_to_f32(succ_cb[static_cast<size_t>(succ.id) * rank + k]), v);
    }
    for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
    if (lane == 0) scores[row * 256 + j] = succ.score + v;
}

// Parallel 16-lane argmax across each of the 15 draft rows (launch with <<<1, 32>>>).
__global__ void k_dflash_choose(const DraftCand* __restrict__ cand, const float* __restrict__ scores,
                                int32_t* __restrict__ out_ids, int anchor_id) {
    const int lane = threadIdx.x & 31;
    int last = 0;
    if (lane == 0) out_ids[0] = anchor_id;
    for (int r = 0; r < 15; ++r) {
        const float* a = scores + 256 * r + 16 * last;
        const DraftCand* c = cand + 16 * r;
        float bv = (lane < 16) ? a[lane] : -1e30f;
        int bi = (lane < 16) ? lane : 0;
        int bid = (lane < 16) ? c[lane].id : 0x7fffffff;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            const int oid = __shfl_xor_sync(0xffffffffu, bid, off);
            if (ov > bv || (ov == bv && oid < bid)) {
                bv = ov; bi = oi; bid = oid;
            }
        }
        if (lane == 0) out_ids[r + 1] = bid;
        last = __shfl_sync(0xffffffffu, bi, 0);
    }
}

// Inline Philox-4x32-10 PRNG (zero extra headers).
__device__ __forceinline__ uint4 philox4x32_10(uint4 ctr, uint2 key) {
    constexpr uint32_t M0 = 0xD2511F53u, M1 = 0xCD9E8D57u;
    constexpr uint32_t W0 = 0x9E3779B9u, W1 = 0xBB67AE85u;
#pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint32_t hi0 = __umulhi(M0, ctr.x), lo0 = M0 * ctr.x;
        const uint32_t hi1 = __umulhi(M1, ctr.z), lo1 = M1 * ctr.z;
        ctr = make_uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
        key.x += W0; key.y += W1;
    }
    return ctr;
}

__device__ __forceinline__ float u01_from_u32(uint32_t x) {
    return static_cast<float>(x >> 8) * (1.0f / 16777216.0f); // [0, 1)
}

// Parallel 32-lane insertion into a warp-owned sorted descending Top-K array (K <= 64).
__device__ __forceinline__ void warp_insert_top64(
    DraftCand* arr, int K, float cv, int cid, float& thresh, int& last_id) {
    const int lane = threadIdx.x & 31;
    if (cv < thresh || (cv == thresh && cid >= last_id)) return;

    const DraftCand a0 = arr[lane];
    const DraftCand a1 = arr[lane + 32];
    const bool bef0 = (lane < K) && (a0.score > cv || (a0.score == cv && a0.id < cid));
    const bool bef1 = (lane + 32 < K) && (a1.score > cv || (a1.score == cv && a1.id < cid));
    const int pos = __popc(__ballot_sync(0xffffffffu, bef0)) +
                    __popc(__ballot_sync(0xffffffffu, bef1));
    if (pos >= K) return;

    const float prev0_s  = __shfl_up_sync(0xffffffffu, a0.score, 1);
    const int   prev0_i  = __shfl_up_sync(0xffffffffu, a0.id, 1);
    const float prev1_s  = __shfl_up_sync(0xffffffffu, a1.score, 1);
    const int   prev1_i  = __shfl_up_sync(0xffffffffu, a1.id, 1);
    const float bridge_s = __shfl_sync(0xffffffffu, a0.score, 31);
    const int   bridge_i = __shfl_sync(0xffffffffu, a0.id, 31);

    __syncwarp();
    if (lane == pos) {
        arr[lane] = DraftCand{cv, cid};
    } else if (lane > pos && lane < K) {
        arr[lane] = DraftCand{prev0_s, prev0_i};
    }
    const int idx1 = lane + 32;
    if (idx1 == pos) {
        arr[idx1] = DraftCand{cv, cid};
    } else if (idx1 > pos && idx1 < K) {
        arr[idx1] = (lane == 0) ? DraftCand{bridge_s, bridge_i} : DraftCand{prev1_s, prev1_i};
    }
    __syncwarp();

    const DraftCand tail = arr[K - 1];
    thresh = tail.score;
    last_id = tail.id;
}

// Single-pass vectorized Top-K extraction (1 <= K <= 64) into s_wtop[0][0..K-1].
// Replaces ~50 full-vocab binary-search HBM scans with 1 coalesced LDG.128 scan.
__device__ __forceinline__ void block_extract_top64(
    const float* __restrict__ lr, int vocab, int K, DraftCand s_wtop[8][64]) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    s_wtop[warp][lane] = DraftCand{-INFINITY, 0x7fffffff};
    s_wtop[warp][lane + 32] = DraftCand{-INFINITY, 0x7fffffff};
    __syncwarp();

    float thresh = -INFINITY;
    int last_id = 0x7fffffff;

    auto feed_val = [&](float v, int idx) {
        const bool hit = (idx < vocab) && !isnan(v) && ((v > thresh) || (v == thresh && idx < last_id));
        uint32_t mask = __ballot_sync(0xffffffffu, hit);
        while (mask) {
            const int src = __ffs(mask) - 1;
            mask &= (mask - 1u);
            const float cv = __shfl_sync(0xffffffffu, v, src);
            const int cid = __shfl_sync(0xffffffffu, idx, src);
            warp_insert_top64(s_wtop[warp], K, cv, cid, thresh, last_id);
        }
    };

    const bool aligned4 = ((vocab & 3) == 0) && ((reinterpret_cast<uintptr_t>(lr) & 15u) == 0);
    if (aligned4) {
        const int n4 = vocab >> 2;
        const float4* lr4 = reinterpret_cast<const float4*>(lr);
        for (int base = 0; base < n4; base += 256) {
            const int i4 = base + tid;
            const float4 v4 = (i4 < n4)
                ? __ldg(lr4 + i4)
                : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            const int id0 = i4 << 2;
            feed_val(v4.x, id0);
            feed_val(v4.y, id0 + 1);
            feed_val(v4.z, id0 + 2);
            feed_val(v4.w, id0 + 3);
        }
    } else {
        for (int base = 0; base < vocab; base += 256) {
            const int i = base + tid;
            const float v = (i < vocab) ? __ldg(lr + i) : -INFINITY;
            feed_val(v, i);
        }
    }
    __syncthreads();

    if (warp == 0) {
#pragma unroll 1
        for (int w = 1; w < 8; ++w) {
#pragma unroll 1
            for (int j = 0; j < K; ++j) {
                const DraftCand c = s_wtop[w][j];
                if (c.score < thresh || (c.score == thresh && c.id >= last_id)) break;
                warp_insert_top64(s_wtop[0], K, c.score, c.id, thresh, last_id);
            }
        }
    }
    __syncthreads();
}

// Order-preserving IEEE-754 float <-> uint32_t mapping for exact finite/infinite bisection.
__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    if (f == 0.0f) f = 0.0f; // canonicalize -0.0f -> +0.0f
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ float ordered_u32_to_float(uint32_t o) {
    const uint32_t u = (o & 0x80000000u) ? (o ^ 0x80000000u) : ~o;
    return __uint_as_float(u);
}

// Positive-infinity-safe unnormalized softmax weights:
// if row_max is +inf, assign weight 1 to +inf logits and 0 elsewhere (avoiding +inf - +inf = NaN).
__device__ __forceinline__ float safe_logit_weight_f(float v, float row_max, float inv_temp) {
    if (isnan(v)) return 0.0f;
    if (isinf(row_max) && row_max > 0.0f) {
        return (isinf(v) && v > 0.0f) ? 1.0f : 0.0f;
    }
    return expf((v - row_max) * inv_temp);
}

__device__ __forceinline__ double safe_logit_weight_d(float v, float row_max, double inv_td) {
    if (isnan(v)) return 0.0;
    if (isinf(row_max) && row_max > 0.0f) {
        return (isinf(v) && v > 0.0f) ? 1.0 : 0.0;
    }
    return exp((static_cast<double>(v) - static_cast<double>(row_max)) * inv_td);
}

// Exact 256-bit fixed-point accumulator (LSB = 2^-149) for float weights in [0, 1].
// Strictly commutative and associative across serial Top-64 and parallel fallback reductions.
// Uses 4 scalar limbs (w0..w3) with fully unrolled register ops -> 0 bytes local/stack spill.
struct ExactWeightSum {
    uint64_t w0, w1, w2, w3;
};

__device__ __forceinline__ ExactWeightSum exact_weight_zero() {
    return ExactWeightSum{0ULL, 0ULL, 0ULL, 0ULL};
}

__device__ __forceinline__ bool exact_weight_nonzero(const ExactWeightSum& a) {
    return (a.w0 | a.w1 | a.w2 | a.w3) != 0ULL;
}

__device__ __forceinline__ void exact_weight_add_acc(ExactWeightSum& dst, const ExactWeightSum& src) {
    const uint64_t s0 = dst.w0 + src.w0;
    const uint64_t c0 = (s0 < dst.w0) ? 1ULL : 0ULL;
    dst.w0 = s0;

    const uint64_t t1 = dst.w1 + src.w1;
    const uint64_t c1a = (t1 < dst.w1) ? 1ULL : 0ULL;
    const uint64_t s1 = t1 + c0;
    const uint64_t c1b = (s1 < t1) ? 1ULL : 0ULL;
    dst.w1 = s1;
    const uint64_t c1 = c1a + c1b;

    const uint64_t t2 = dst.w2 + src.w2;
    const uint64_t c2a = (t2 < dst.w2) ? 1ULL : 0ULL;
    const uint64_t s2 = t2 + c1;
    const uint64_t c2b = (s2 < t2) ? 1ULL : 0ULL;
    dst.w2 = s2;
    const uint64_t c2 = c2a + c2b;

    dst.w3 = dst.w3 + src.w3 + c2;
}

__device__ __forceinline__ void exact_weight_add_f(ExactWeightSum& dst, float val) {
    if (!(val > 0.0f)) return;
    if (val >= 1.0f) {
        // 1.0f = 2^149 * 2^-149 -> limb 2, bit 21 (149 = 2 * 64 + 21).
        const uint64_t s2 = dst.w2 + (1ULL << 21);
        const uint64_t c2 = (s2 < dst.w2) ? 1ULL : 0ULL;
        dst.w2 = s2;
        dst.w3 += c2;
        return;
    }
    const uint32_t bits = __float_as_uint(val);
    const int exp = static_cast<int>((bits >> 23) & 0xFFu);
    const uint32_t mant = bits & 0x7FFFFFu;
    const uint64_t sig = (exp == 0) ? static_cast<uint64_t>(mant) : static_cast<uint64_t>(0x800000u | mant);
    const int bit = (exp == 0) ? 0 : (exp - 1);
    const int idx = bit >> 6; // strictly 0 or 1 for 0 < val < 1.0f
    const int sh = bit & 63;
    const uint64_t lo = sig << sh;
    const uint64_t hi = (sh > 40) ? (sig >> (64 - sh)) : 0ULL;

    const uint64_t a0 = (idx == 0) ? lo : 0ULL;
    const uint64_t a1 = (idx == 1) ? lo : ((idx == 0) ? hi : 0ULL);
    const uint64_t a2 = (idx == 2) ? lo : ((idx == 1) ? hi : 0ULL);
    const uint64_t a3 = (idx == 3) ? lo : ((idx == 2) ? hi : 0ULL);

    const uint64_t s0 = dst.w0 + a0;
    const uint64_t c0 = (s0 < dst.w0) ? 1ULL : 0ULL;
    dst.w0 = s0;

    const uint64_t t1 = dst.w1 + a1;
    const uint64_t c1a = (t1 < dst.w1) ? 1ULL : 0ULL;
    const uint64_t s1 = t1 + c0;
    const uint64_t c1b = (s1 < t1) ? 1ULL : 0ULL;
    dst.w1 = s1;
    const uint64_t c1 = c1a + c1b;

    const uint64_t t2 = dst.w2 + a2;
    const uint64_t c2a = (t2 < dst.w2) ? 1ULL : 0ULL;
    const uint64_t s2 = t2 + c1;
    const uint64_t c2b = (s2 < t2) ? 1ULL : 0ULL;
    dst.w2 = s2;
    const uint64_t c2 = c2a + c2b;

    dst.w3 = dst.w3 + a3 + c2;
}

__device__ __forceinline__ bool exact_weight_ge_top_p(
    const ExactWeightSum& cum, const ExactWeightSum& z, float top_p) {
    const float tp = fmaxf(1e-6f, top_p);
    if (tp >= 1.0f) {
        if (cum.w3 != z.w3) return cum.w3 > z.w3;
        if (cum.w2 != z.w2) return cum.w2 > z.w2;
        if (cum.w1 != z.w1) return cum.w1 > z.w1;
        return cum.w0 >= z.w0;
    }
    const uint32_t bits = __float_as_uint(tp);
    const int exp = static_cast<int>((bits >> 23) & 0xFFu); // [107, 126] since 1e-6f <= tp < 1.0f
    const uint64_t tp_sig = static_cast<uint64_t>(0x800000u | (bits & 0x7FFFFFu));
    const int lsh = 150 - exp; // [24, 43]: no shift-by-64 UB
    const int rsh = 64 - lsh;

    const uint64_t l0 = cum.w0 << lsh;
    const uint64_t l1 = (cum.w1 << lsh) | (cum.w0 >> rsh);
    const uint64_t l2 = (cum.w2 << lsh) | (cum.w1 >> rsh);
    const uint64_t l3 = (cum.w3 << lsh) | (cum.w2 >> rsh);
    const uint64_t l4 = cum.w3 >> rsh;

    const uint64_t r0 = z.w0 * tp_sig;
    uint64_t rcarry = __umul64hi(z.w0, tp_sig);

    const uint64_t p1 = z.w1 * tp_sig;
    const uint64_t h1 = __umul64hi(z.w1, tp_sig);
    const uint64_t r1 = p1 + rcarry;
    rcarry = h1 + ((r1 < p1) ? 1ULL : 0ULL);

    const uint64_t p2 = z.w2 * tp_sig;
    const uint64_t h2 = __umul64hi(z.w2, tp_sig);
    const uint64_t r2 = p2 + rcarry;
    rcarry = h2 + ((r2 < p2) ? 1ULL : 0ULL);

    const uint64_t p3 = z.w3 * tp_sig;
    const uint64_t h3 = __umul64hi(z.w3, tp_sig);
    const uint64_t r3 = p3 + rcarry;
    const uint64_t r4 = h3 + ((r3 < p3) ? 1ULL : 0ULL);

    if (l4 != r4) return l4 > r4;
    if (l3 != r3) return l3 > r3;
    if (l2 != r2) return l2 > r2;
    if (l1 != r1) return l1 > r1;
    return l0 >= r0;
}

__device__ __forceinline__ double exact_weight_to_double(const ExactWeightSum& a) {
    return static_cast<double>(a.w3) * 0x1p43 +
           static_cast<double>(a.w2) * 0x1p-21 +
           static_cast<double>(a.w1) * 0x1p-85 +
           static_cast<double>(a.w0) * 0x1p-149;
}

// Exact GPU top_k/top_p/min_p + Leviathan speculative verify kernel (eliminates 12.9 MB D2H copy).
// Global deterministic tie-breaking policy across both Top-64 and fallback paths:
//   - Ranks tokens strictly by (logit desc, token_id asc).
//   - Strict acceptance test (p_x > 0 && u_acc * q_x < p_x) prevents accepting zero-probability tokens.
//   - Residual CDF scan always traverses retained candidates in ascending token-ID order.
// Grid: (count), Block: 256, Dynamic SMEM: 0.
__global__ void k_verify_leviathan(
    const float* __restrict__ logits,       // [count, vocab]
    const int32_t* __restrict__ draft_ids,  // [count]
    const DraftCand* __restrict__ cand_ids, // [15, 16] or nullptr
    const float* __restrict__ cand_q,       // [15, 16] or nullptr
    int32_t* __restrict__ out_ids,          // [count]
    int32_t* __restrict__ out_accept,       // [count]
    int vocab, float inv_temp, int top_k, float top_p, float min_p,
    uint64_t seed, uint32_t step_idx) {
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float* lr = logits + static_cast<size_t>(row) * vocab;
    __shared__ float s_buf[8];
    __shared__ float s_res;
    __shared__ int s_ires;
    __shared__ double s_dbuf[8];
    __shared__ double s_dres;
    __shared__ ExactWeightSum s_ewbuf[8];
    __shared__ ExactWeightSum s_ewres;
    __shared__ double s_acc;
    __shared__ int s_ihit[8];
    __shared__ int s_ipos[8];
    __shared__ int32_t s_hit_id;
    __shared__ int32_t s_last_pos;
    __shared__ int32_t s_q_id[16];
    __shared__ float s_q_val[16];
    __shared__ DraftCand s_wtop[8][64];
    __shared__ float s_prob[64];

    const bool has_draft = (draft_ids != nullptr && cand_ids != nullptr &&
                            cand_q != nullptr && row < static_cast<int>(gridDim.x) - 1);
    if (tid < 16) {
        s_q_id[tid]  = has_draft ? cand_ids[row * 16 + tid].id : -1;
        s_q_val[tid] = has_draft ? cand_q[row * 16 + tid]      : 0.0f;
    }

    auto lookup_q = [&](int32_t tok) {
        if (!has_draft) return 0.0f;
        for (int j = 0; j < 16; ++j) if (s_q_id[j] == tok) return s_q_val[j];
        return 0.0f;
    };

    if (top_k > 0 && top_k <= 64 && top_k < vocab) {
        block_extract_top64(lr, vocab, top_k, s_wtop);
        if (tid == 0) {
            const float row_max = s_wtop[0][0].score;
            if (isnan(row_max) || row_max <= -INFINITY) {
                if (out_accept) out_accept[row] = 0;
                out_ids[row] = 0;
                return;
            }
            const float min_cut = (min_p > 0.0f) ? (row_max + logf(min_p) / inv_temp) : -INFINITY;
            int n_keep = 0;
            ExactWeightSum z = exact_weight_zero();
#pragma unroll 1
            for (int j = 0; j < top_k; ++j) {
                const DraftCand c = s_wtop[0][j];
                if (c.id < 0 || c.id >= vocab || isnan(c.score)) break;
                if (j > 0 && c.score < min_cut) break;
                const float pw = safe_logit_weight_f(c.score, row_max, inv_temp);
                s_prob[j] = pw;
                exact_weight_add_f(z, pw);
                ++n_keep;
            }
            if (top_p < 1.0f && exact_weight_nonzero(z) && n_keep > 1) {
                ExactWeightSum cum = exact_weight_zero();
                int keep_p = 0;
#pragma unroll 1
                for (int j = 0; j < n_keep; ++j) {
                    exact_weight_add_f(cum, s_prob[j]);
                    keep_p = j + 1;
                    if (exact_weight_ge_top_p(cum, z, top_p)) break;
                }
                n_keep = keep_p;
                z = exact_weight_zero();
#pragma unroll 1
                for (int j = 0; j < n_keep; ++j) exact_weight_add_f(z, s_prob[j]);
            }
            const double z_d = exact_weight_to_double(z);
            const double inv_z = (z_d > 0.0) ? (1.0 / z_d) : 0.0;

            const uint4 r4 = philox4x32_10(
                make_uint4(static_cast<uint32_t>(row), step_idx, 0u, 0u),
                make_uint2(static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32)));
            const float u_acc = u01_from_u32(r4.x);
            const float u_res = u01_from_u32(r4.y);

            const int32_t x = has_draft ? draft_ids[row + 1] : -1;
            const float q_x = has_draft ? lookup_q(x) : 0.0f;
            float p_x = 0.0f;
            if (has_draft && x >= 0 && x < vocab) {
#pragma unroll 1
                for (int j = 0; j < n_keep; ++j) {
                    if (s_wtop[0][j].id == x) { p_x = static_cast<float>(static_cast<double>(s_prob[j]) * inv_z); break; }
                }
            }
            const bool accepted = (has_draft && q_x > 0.0f && p_x > 0.0f && u_acc * q_x < p_x);
            if (out_accept) out_accept[row] = accepted ? 1 : 0;
            if (accepted) {
                out_ids[row] = x;
            } else {
                // Sort retained <=64 candidates by ascending token ID so residual CDF matches token-ID scan order.
#pragma unroll 1
                for (int a = 1; a < n_keep; ++a) {
                    const DraftCand kc = s_wtop[0][a];
                    const float kp = s_prob[a];
                    int b = a - 1;
                    while (b >= 0 && s_wtop[0][b].id > kc.id) {
                        s_wtop[0][b + 1] = s_wtop[0][b];
                        s_prob[b + 1] = s_prob[b];
                        --b;
                    }
                    s_wtop[0][b + 1] = kc;
                    s_prob[b + 1] = kp;
                }
                double z_res = 0.0;
                double z_tgt = 0.0;
#pragma unroll 1
                for (int j = 0; j < n_keep; ++j) {
                    const double pv = static_cast<double>(s_prob[j]) * inv_z;
                    z_tgt += pv;
                    z_res += has_draft ? fmax(0.0, pv - static_cast<double>(lookup_q(s_wtop[0][j].id))) : pv;
                }
                const bool use_res = (has_draft && z_res > 1e-12);
                const double target = static_cast<double>(u_res) * (use_res ? z_res : z_tgt);
                double acc = 0.0;
                int32_t chosen = -1;
#pragma unroll 1
                for (int j = 0; j < n_keep; ++j) {
                    const double pv = static_cast<double>(s_prob[j]) * inv_z;
                    const double w = use_res ? fmax(0.0, pv - static_cast<double>(lookup_q(s_wtop[0][j].id))) : pv;
                    if (w > 0.0) {
                        chosen = s_wtop[0][j].id;
                        acc += w;
                        if (acc > target) break;
                    }
                }
                out_ids[row] = (chosen >= 0) ? chosen : 0;
            }
        }
        return;
    }

    float mx = -INFINITY;
    float mn = INFINITY;
    for (int i = tid; i < vocab; i += blockDim.x) {
        const float v = lr[i];
        if (!isnan(v)) {
            mx = fmaxf(mx, v);
            mn = fminf(mn, v);
        }
    }
    for (int d = 16; d > 0; d >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
        mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, d));
    }
    if (lane == 0) s_buf[warp] = mx;
    __syncthreads();
    if (tid == 0) {
        float fm = s_buf[0];
        for (int w = 1; w < 8; ++w) fm = fmaxf(fm, s_buf[w]);
        s_res = fm;
    }
    __syncthreads();
    const float row_max = s_res;
    if (lane == 0) s_buf[warp] = mn;
    __syncthreads();
    if (tid == 0) {
        float fn = s_buf[0];
        for (int w = 1; w < 8; ++w) fn = fminf(fn, s_buf[w]);
        s_res = fn;
    }
    __syncthreads();
    const float row_min = s_res;
    if (row_max <= -INFINITY) {
        if (tid == 0) {
            if (out_accept) out_accept[row] = 0;
            out_ids[row] = 0;
        }
        return;
    }
    const float min_cut = (min_p > 0.0f) ? (row_max + logf(min_p) / inv_temp) : row_min;
    float cutoff = fmaxf(min_cut, row_min);

    auto reduce_sum_d = [&](double val) {
        for (int d = 16; d > 0; d >>= 1) val += __shfl_xor_sync(0xffffffffu, val, d);
        if (lane == 0) s_dbuf[warp] = val;
        __syncthreads();
        if (tid == 0) {
            double t = 0.0;
            for (int w = 0; w < 8; ++w) t += s_dbuf[w];
            s_dres = t;
        }
        __syncthreads();
        const double out_v = s_dres;
        __syncthreads();
        return out_v;
    };

    auto reduce_int_sum = [&](int cnt) {
        for (int d = 16; d > 0; d >>= 1) cnt += __shfl_xor_sync(0xffffffffu, cnt, d);
        if (lane == 0) s_buf[warp] = static_cast<float>(cnt);
        __syncthreads();
        if (tid == 0) {
            int t = 0;
            for (int w = 0; w < 8; ++w) t += static_cast<int>(s_buf[w]);
            s_ires = t;
        }
        __syncthreads();
        const int out_v = s_ires;
        __syncthreads();
        return out_v;
    };

    auto count_above = [&](float c, bool strict_gt) {
        int cnt = 0;
        for (int i = tid; i < vocab; i += blockDim.x) {
            const float v = lr[i];
            cnt += (!isnan(v) && (strict_gt ? (v > c) : (v >= c)));
        }
        return reduce_int_sum(cnt);
    };

    // Global tie-breaking: token i is retained iff (v > cutoff) || (v == cutoff && i < k_eq_id_lim).
    int k_eq_id_lim = vocab;
    if (top_k > 0 && top_k < vocab && count_above(cutoff, false) > top_k) {
        uint32_t lo_u = float_to_ordered_u32(cutoff);
        uint32_t hi_u = float_to_ordered_u32(row_max);
        while (lo_u < hi_u) {
            const uint32_t diff = hi_u - lo_u;
            const uint32_t mid_u = lo_u + (diff >> 1) + (diff & 1u);
            const float mid = ordered_u32_to_float(mid_u);
            if (count_above(mid, false) >= top_k) lo_u = mid_u; else hi_u = mid_u - 1u;
        }
        cutoff = ordered_u32_to_float(lo_u);
        const int n_gt = count_above(cutoff, true);
        const int n_ge = count_above(cutoff, false);
        const int need_eq = max(0, top_k - n_gt);
        if (n_ge > top_k) {
            int id_lo = 0, id_hi = vocab;
            while (id_lo < id_hi) {
                const int id_mid = id_lo + ((id_hi - id_lo) >> 1);
                int ceq = 0;
                for (int i = tid; i < id_mid; i += blockDim.x) {
                    const float v = lr[i];
                    ceq += (!isnan(v) && v == cutoff);
                }
                if (reduce_int_sum(ceq) >= need_eq) id_hi = id_mid; else id_lo = id_mid + 1;
            }
            k_eq_id_lim = id_hi;
        }
    }

    auto is_kept = [&](int i, float v, float c, int eq_lim) {
        return !isnan(v) && ((v > c) || (v == c && i < eq_lim));
    };

    auto reduce_sum_exact = [&](ExactWeightSum val) {
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            ExactWeightSum other;
            other.w0 = static_cast<uint64_t>(__shfl_xor_sync(0xffffffffu, static_cast<unsigned long long>(val.w0), d));
            other.w1 = static_cast<uint64_t>(__shfl_xor_sync(0xffffffffu, static_cast<unsigned long long>(val.w1), d));
            other.w2 = static_cast<uint64_t>(__shfl_xor_sync(0xffffffffu, static_cast<unsigned long long>(val.w2), d));
            other.w3 = static_cast<uint64_t>(__shfl_xor_sync(0xffffffffu, static_cast<unsigned long long>(val.w3), d));
            exact_weight_add_acc(val, other);
        }
        if (lane == 0) s_ewbuf[warp] = val;
        __syncthreads();
        if (tid == 0) {
            ExactWeightSum t = exact_weight_zero();
            for (int w = 0; w < 8; ++w) exact_weight_add_acc(t, s_ewbuf[w]);
            s_ewres = t;
        }
        __syncthreads();
        const ExactWeightSum out_v = s_ewres;
        __syncthreads();
        return out_v;
    };

    auto sum_filtered = [&](float c, int eq_lim) {
        ExactWeightSum s = exact_weight_zero();
        for (int i = tid; i < vocab; i += blockDim.x) {
            const float v = lr[i];
            if (is_kept(i, v, c, eq_lim)) exact_weight_add_f(s, safe_logit_weight_f(v, row_max, inv_temp));
        }
        return reduce_sum_exact(s);
    };
    ExactWeightSum z = sum_filtered(cutoff, k_eq_id_lim);
    if (top_p < 1.0f && exact_weight_nonzero(z)) {
        const float base_cut = cutoff;
        const int base_lim = k_eq_id_lim;
        uint32_t lo_u = float_to_ordered_u32(cutoff);
        uint32_t hi_u = float_to_ordered_u32(row_max);
        while (lo_u < hi_u) {
            const uint32_t diff = hi_u - lo_u;
            const uint32_t mid_u = lo_u + (diff >> 1) + (diff & 1u);
            const float mid = ordered_u32_to_float(mid_u);
            const int mid_lim = (mid > base_cut) ? vocab : base_lim;
            if (exact_weight_ge_top_p(sum_filtered(mid, mid_lim), z, top_p)) lo_u = mid_u; else hi_u = mid_u - 1u;
        }
        const float new_cut = ordered_u32_to_float(lo_u);
        const int max_eq_lim = (new_cut > base_cut) ? vocab : base_lim;
        ExactWeightSum s_gt_local = exact_weight_zero();
        for (int i = tid; i < vocab; i += blockDim.x) {
            const float v = lr[i];
            if (!isnan(v) && v > new_cut) exact_weight_add_f(s_gt_local, safe_logit_weight_f(v, row_max, inv_temp));
        }
        const ExactWeightSum s_gt = reduce_sum_exact(s_gt_local);
        int id_lo = 0, id_hi = max_eq_lim;
        while (id_lo < id_hi) {
            const int id_mid = id_lo + ((id_hi - id_lo) >> 1);
            ExactWeightSum s_eq_local = exact_weight_zero();
            for (int i = tid; i < id_mid; i += blockDim.x) {
                const float v = lr[i];
                if (!isnan(v) && v == new_cut) exact_weight_add_f(s_eq_local, safe_logit_weight_f(v, row_max, inv_temp));
            }
            ExactWeightSum s_tot = s_gt;
            exact_weight_add_acc(s_tot, reduce_sum_exact(s_eq_local));
            if (exact_weight_ge_top_p(s_tot, z, top_p)) id_hi = id_mid; else id_lo = id_mid + 1;
        }
        cutoff = new_cut;
        k_eq_id_lim = id_hi;
        z = sum_filtered(cutoff, k_eq_id_lim);
    }
    const double z_d = exact_weight_to_double(z);
    const double inv_z = (z_d > 0.0) ? (1.0 / z_d) : 0.0;

    const uint4 r4 = philox4x32_10(
        make_uint4(static_cast<uint32_t>(row), step_idx, 0u, 0u),
        make_uint2(static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32)));
    const float u_acc = u01_from_u32(r4.x);
    const float u_res = u01_from_u32(r4.y);

    const int32_t x = has_draft ? draft_ids[row + 1] : -1;
    const float q_x = has_draft ? lookup_q(x) : 0.0f;
    const float p_x = (has_draft && x >= 0 && x < vocab && is_kept(x, lr[x], cutoff, k_eq_id_lim))
        ? static_cast<float>(static_cast<double>(safe_logit_weight_f(lr[x], row_max, inv_temp)) * inv_z) : 0.0f;
    const bool accepted = (has_draft && q_x > 0.0f && p_x > 0.0f && u_acc * q_x < p_x);
    if (tid == 0 && out_accept) out_accept[row] = accepted ? 1 : 0;
    if (accepted) { if (tid == 0) out_ids[row] = x; return; }

    auto token_p = [&](int i) {
        const float v = lr[i];
        return is_kept(i, v, cutoff, k_eq_id_lim) ? (static_cast<double>(safe_logit_weight_f(v, row_max, inv_temp)) * inv_z) : 0.0;
    };
    double res_local = 0.0;
    double tgt_local = 0.0;
    for (int i = tid; i < vocab; i += blockDim.x) {
        const double pv = token_p(i);
        tgt_local += pv;
        res_local += has_draft ? fmax(0.0, pv - static_cast<double>(lookup_q(i))) : pv;
    }
    const double z_res_d = reduce_sum_d(res_local);
    const double z_tgt_d = reduce_sum_d(tgt_local);
    const bool use_res = (has_draft && z_res_d > 1e-12);
    const double target = static_cast<double>(u_res) * (use_res ? z_res_d : z_tgt_d);

    if (tid == 0) {
        s_acc = 0.0;
        s_hit_id = vocab;
        s_last_pos = -1;
    }
    __syncthreads();
    for (int base = 0; base < vocab; base += 256) {
        const int i = base + tid;
        double w = 0.0;
        if (i < vocab) {
            const double pv = token_p(i);
            w = use_res ? fmax(0.0, pv - static_cast<double>(lookup_q(i))) : pv;
        }
        double wp = w;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const double n = __shfl_up_sync(0xffffffffu, wp, off);
            if (lane >= off) wp += n;
        }
        if (lane == 31) s_dbuf[warp] = wp;
        __syncthreads();
        if (warp == 0) {
            double ws = (lane < 8) ? s_dbuf[lane] : 0.0;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const double n = __shfl_up_sync(0xffffffffu, ws, off);
                if (lane >= off) ws += n;
            }
            __syncwarp();
            if (lane < 8) s_dbuf[lane] = ws;
        }
        __syncthreads();
        const double tile_sum = s_dbuf[7];
        const double prev_acc = s_acc;
        const double my_inc = prev_acc + ((warp > 0) ? s_dbuf[warp - 1] : 0.0) + wp;

        int hit_i = (i < vocab && w > 0.0 && my_inc > target) ? i : vocab;
        int pos_i = (i < vocab && w > 0.0) ? i : -1;
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            hit_i = min(hit_i, __shfl_xor_sync(0xffffffffu, hit_i, d));
            pos_i = max(pos_i, __shfl_xor_sync(0xffffffffu, pos_i, d));
        }
        if (lane == 0) {
            s_ihit[warp] = hit_i;
            s_ipos[warp] = pos_i;
        }
        __syncthreads();
        if (tid == 0) {
            int tile_hit = vocab;
            int tile_pos = -1;
            for (int ww = 0; ww < 8; ++ww) {
                if (s_ihit[ww] < tile_hit) tile_hit = s_ihit[ww];
                if (s_ipos[ww] > tile_pos) tile_pos = s_ipos[ww];
            }
            if (tile_pos >= 0) s_last_pos = tile_pos;
            if (tile_hit < vocab) {
                s_hit_id = tile_hit;
                out_ids[row] = tile_hit;
            }
            s_acc = prev_acc + tile_sum;
        }
        __syncthreads();
        if (s_hit_id < vocab) return;
    }
    if (tid == 0) {
        if (s_last_pos >= 0) {
            out_ids[row] = s_last_pos;
        } else {
            out_ids[row] = (has_draft && s_q_id[0] >= 0 && s_q_id[0] < vocab) ? s_q_id[0] : 0;
        }
    }
}

// Opt-in Zero-Entropy Speculation (Exponential-Race, arXiv:2612.25280 Eq. 2-3) verify kernel.
// Draws argmax_j log(U(seed, abs_pos, j)) / p_j exactly under filtered top_k/top_p/min_p/T
// with unified (logit desc, token_id asc) global tie-breaking across Top-64 and fallback paths.
// Uses SplitMix64 matching glimmer_suffix.hpp::exp_race_u so target marginal is preserved exactly.
// Grid: (count), Block: 256, Dynamic SMEM: 0.
__device__ __forceinline__ double ze_exp_race_u(uint64_t seed, uint64_t abs_pos, uint32_t token_id) {
    uint64_t z = seed + abs_pos * 0x9e3779b97f4a7c15ULL +
                 static_cast<uint64_t>(token_id) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= (z >> 31);
    const uint64_t mant = (z >> 11) | 1ULL;
    return static_cast<double>(mant) * (1.0 / static_cast<double>(1ULL << 53));
}

__global__ void k_verify_exp_race(
    const float* __restrict__ logits,       // [count, vocab]
    const int32_t* __restrict__ draft_ids,  // [count] or nullptr
    int32_t* __restrict__ out_ids,          // [count]
    int32_t* __restrict__ out_accept,       // [count] or nullptr
    int vocab, float inv_temp, int top_k, float top_p, float min_p,
    uint64_t seed, uint64_t pos0,
    const int32_t* __restrict__ d_tree_depth = nullptr) {
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float* lr = logits + static_cast<size_t>(row) * vocab;
    const bool has_draft = (draft_ids != nullptr && row < static_cast<int>(gridDim.x) - 1);
    __shared__ float s_buf[8];
    __shared__ float s_res;
    __shared__ int s_ires;
    __shared__ ExactWeightSum s_ewbuf[8];
    __shared__ ExactWeightSum s_ewres;
    __shared__ double s_best_sc[8];
    __shared__ int32_t s_best_id[8];
    __shared__ int s_best_val[8];
    __shared__ DraftCand s_wtop[8][64];
    __shared__ float s_prob[64];
    __shared__ int s_nkeep;

    if (top_k > 0 && top_k <= 64 && top_k < vocab) {
        block_extract_top64(lr, vocab, top_k, s_wtop);
        if (tid == 0) {
            const float row_max = s_wtop[0][0].score;
            if (isnan(row_max) || row_max <= -INFINITY) {
                s_nkeep = 0;
                s_res = -INFINITY;
            } else {
                const float min_cut = (min_p > 0.0f) ? (row_max + logf(min_p) / inv_temp) : -INFINITY;
                int n_keep = 0;
                ExactWeightSum z = exact_weight_zero();
#pragma unroll 1
                for (int j = 0; j < top_k; ++j) {
                    const DraftCand c = s_wtop[0][j];
                    if (c.id < 0 || c.id >= vocab || isnan(c.score)) break;
                    if (j > 0 && c.score < min_cut) break;
                    const float pw = safe_logit_weight_f(c.score, row_max, inv_temp);
                    s_prob[j] = pw;
                    exact_weight_add_f(z, pw);
                    ++n_keep;
                }
                if (top_p < 1.0f && exact_weight_nonzero(z) && n_keep > 1) {
                    ExactWeightSum cum = exact_weight_zero();
                    int keep_p = 0;
#pragma unroll 1
                    for (int j = 0; j < n_keep; ++j) {
                        exact_weight_add_f(cum, s_prob[j]);
                        keep_p = j + 1;
                        if (exact_weight_ge_top_p(cum, z, top_p)) break;
                    }
                    n_keep = keep_p;
                }
                s_nkeep = n_keep;
                s_res = row_max;
            }
        }
        __syncthreads();

        const int n_keep = s_nkeep;
        if (n_keep <= 0) {
            if (tid == 0) {
                out_ids[row] = 0;
                if (out_accept) out_accept[row] = (has_draft && draft_ids[row + 1] == 0) ? 1 : 0;
            }
            return;
        }
        const uint64_t abs_pos = pos0 + static_cast<uint64_t>(d_tree_depth ? d_tree_depth[row] : row);
        const double inv_td = static_cast<double>(inv_temp);
        int bval = 0;
        double best_sc = -INFINITY;
        int32_t best_id = s_wtop[0][0].id;
        if (tid < n_keep) {
            const DraftCand c = s_wtop[0][tid];
            const double p_unnorm = safe_logit_weight_d(c.score, s_res, inv_td);
            if (p_unnorm > 0.0) {
                const double u = ze_exp_race_u(seed, abs_pos, static_cast<uint32_t>(c.id));
                bval = 1;
                best_sc = log(u) / p_unnorm;
                best_id = c.id;
            }
        }
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            const int o_val = __shfl_xor_sync(0xffffffffu, bval, d);
            const double o_sc = __shfl_xor_sync(0xffffffffu, best_sc, d);
            const int32_t o_id = __shfl_xor_sync(0xffffffffu, best_id, d);
            if (o_val && (!bval || o_sc > best_sc || (o_sc == best_sc && o_id < best_id))) {
                bval = o_val;
                best_sc = o_sc;
                best_id = o_id;
            }
        }
        if (lane == 0 && warp < 2) {
            s_best_val[warp] = bval;
            s_best_sc[warp] = best_sc;
            s_best_id[warp] = best_id;
        }
        __syncthreads();
        if (tid == 0) {
            int g_val = s_best_val[0];
            double g_sc = s_best_sc[0];
            int32_t g_id = g_val ? s_best_id[0] : s_wtop[0][0].id;
            if (n_keep > 32 && s_best_val[1] &&
                (!g_val || s_best_sc[1] > g_sc || (s_best_sc[1] == g_sc && s_best_id[1] < g_id))) {
                g_val = s_best_val[1];
                g_sc = s_best_sc[1];
                g_id = s_best_id[1];
            }
            out_ids[row] = g_id;
            if (out_accept) {
                out_accept[row] = (has_draft && g_id == draft_ids[row + 1]) ? 1 : 0;
            }
        }
        return;
    }

    float mx = -INFINITY;
    float mn = INFINITY;
    for (int i = tid; i < vocab; i += blockDim.x) {
        const float v = lr[i];
        if (!isnan(v)) {
            mx = fmaxf(mx, v);
            mn = fminf(mn, v);
        }
    }
    for (int d = 16; d > 0; d >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
        mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, d));
    }
    if (lane == 0) s_buf[warp] = mx;
    __syncthreads();
    if (tid == 0) {
        float fm = s_buf[0];
        for (int w = 1; w < 8; ++w) fm = fmaxf(fm, s_buf[w]);
        s_res = fm;
    }
    __syncthreads();
    const float row_max = s_res;
    if (lane == 0) s_buf[warp] = mn;
    __syncthreads();
    if (tid == 0) {
        float fn = s_buf[0];
        for (int w = 1; w < 8; ++w) fn = fminf(fn, s_buf[w]);
        s_res = fn;
    }
    __syncthreads();
    const float row_min = s_res;
    if (row_max <= -INFINITY) {
        if (tid == 0) {
            out_ids[row] = 0;
            if (out_accept) out_accept[row] = (has_draft && draft_ids[row + 1] == 0) ? 1 : 0;
        }
        return;
    }
    const float min_cut = (min_p > 0.0f) ? (row_max + logf(min_p) / inv_temp) : row_min;
    float cutoff = fmaxf(min_cut, row_min);

    auto reduce_sum_exact = [&](ExactWeightSum val) {
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            ExactWeightSum other;
            other.w0 = static_cast<uint64_t>(__shfl_xor_sync(0xffffffffu, static_cast<unsigned long long>(val.w0), d));
            other.w1 = static_cast<uint64_t>(__shfl_xor_sync(0xffffffffu, static_cast<unsigned long long>(val.w1), d));
            other.w2 = static_cast<uint64_t>(__shfl_xor_sync(0xffffffffu, static_cast<unsigned long long>(val.w2), d));
            other.w3 = static_cast<uint64_t>(__shfl_xor_sync(0xffffffffu, static_cast<unsigned long long>(val.w3), d));
            exact_weight_add_acc(val, other);
        }
        if (lane == 0) s_ewbuf[warp] = val;
        __syncthreads();
        if (tid == 0) {
            ExactWeightSum t = exact_weight_zero();
            for (int w = 0; w < 8; ++w) exact_weight_add_acc(t, s_ewbuf[w]);
            s_ewres = t;
        }
        __syncthreads();
        const ExactWeightSum out_v = s_ewres;
        __syncthreads();
        return out_v;
    };

    auto reduce_int_sum = [&](int cnt) {
        for (int d = 16; d > 0; d >>= 1) cnt += __shfl_xor_sync(0xffffffffu, cnt, d);
        if (lane == 0) s_buf[warp] = static_cast<float>(cnt);
        __syncthreads();
        if (tid == 0) {
            int t = 0;
            for (int w = 0; w < 8; ++w) t += static_cast<int>(s_buf[w]);
            s_ires = t;
        }
        __syncthreads();
        const int out_v = s_ires;
        __syncthreads();
        return out_v;
    };

    auto count_above = [&](float c, bool strict_gt) {
        int cnt = 0;
        for (int i = tid; i < vocab; i += blockDim.x) {
            const float v = lr[i];
            cnt += (!isnan(v) && (strict_gt ? (v > c) : (v >= c)));
        }
        return reduce_int_sum(cnt);
    };

    int k_eq_id_lim = vocab;
    if (top_k > 0 && top_k < vocab && count_above(cutoff, false) > top_k) {
        uint32_t lo_u = float_to_ordered_u32(cutoff);
        uint32_t hi_u = float_to_ordered_u32(row_max);
        while (lo_u < hi_u) {
            const uint32_t diff = hi_u - lo_u;
            const uint32_t mid_u = lo_u + (diff >> 1) + (diff & 1u);
            const float mid = ordered_u32_to_float(mid_u);
            if (count_above(mid, false) >= top_k) lo_u = mid_u; else hi_u = mid_u - 1u;
        }
        cutoff = ordered_u32_to_float(lo_u);
        const int n_gt = count_above(cutoff, true);
        const int n_ge = count_above(cutoff, false);
        const int need_eq = max(0, top_k - n_gt);
        if (n_ge > top_k) {
            int id_lo = 0, id_hi = vocab;
            while (id_lo < id_hi) {
                const int id_mid = id_lo + ((id_hi - id_lo) >> 1);
                int ceq = 0;
                for (int i = tid; i < id_mid; i += blockDim.x) {
                    const float v = lr[i];
                    ceq += (!isnan(v) && v == cutoff);
                }
                if (reduce_int_sum(ceq) >= need_eq) id_hi = id_mid; else id_lo = id_mid + 1;
            }
            k_eq_id_lim = id_hi;
        }
    }

    auto is_kept = [&](int i, float v, float c, int eq_lim) {
        return !isnan(v) && ((v > c) || (v == c && i < eq_lim));
    };

    auto sum_filtered = [&](float c, int eq_lim) {
        ExactWeightSum s = exact_weight_zero();
        for (int i = tid; i < vocab; i += blockDim.x) {
            const float v = lr[i];
            if (is_kept(i, v, c, eq_lim)) exact_weight_add_f(s, safe_logit_weight_f(v, row_max, inv_temp));
        }
        return reduce_sum_exact(s);
    };
    if (top_p < 1.0f) {
        const ExactWeightSum z = sum_filtered(cutoff, k_eq_id_lim);
        if (exact_weight_nonzero(z)) {
            const float base_cut = cutoff;
            const int base_lim = k_eq_id_lim;
            uint32_t lo_u = float_to_ordered_u32(cutoff);
            uint32_t hi_u = float_to_ordered_u32(row_max);
            while (lo_u < hi_u) {
                const uint32_t diff = hi_u - lo_u;
                const uint32_t mid_u = lo_u + (diff >> 1) + (diff & 1u);
                const float mid = ordered_u32_to_float(mid_u);
                const int mid_lim = (mid > base_cut) ? vocab : base_lim;
                if (exact_weight_ge_top_p(sum_filtered(mid, mid_lim), z, top_p)) lo_u = mid_u; else hi_u = mid_u - 1u;
            }
            const float new_cut = ordered_u32_to_float(lo_u);
            const int max_eq_lim = (new_cut > base_cut) ? vocab : base_lim;
            ExactWeightSum s_gt_local = exact_weight_zero();
            for (int i = tid; i < vocab; i += blockDim.x) {
                const float v = lr[i];
                if (!isnan(v) && v > new_cut) exact_weight_add_f(s_gt_local, safe_logit_weight_f(v, row_max, inv_temp));
            }
            const ExactWeightSum s_gt = reduce_sum_exact(s_gt_local);
            int id_lo = 0, id_hi = max_eq_lim;
            while (id_lo < id_hi) {
                const int id_mid = id_lo + ((id_hi - id_lo) >> 1);
                ExactWeightSum s_eq_local = exact_weight_zero();
                for (int i = tid; i < id_mid; i += blockDim.x) {
                    const float v = lr[i];
                    if (!isnan(v) && v == new_cut) exact_weight_add_f(s_eq_local, safe_logit_weight_f(v, row_max, inv_temp));
                }
                ExactWeightSum s_tot = s_gt;
                exact_weight_add_acc(s_tot, reduce_sum_exact(s_eq_local));
                if (exact_weight_ge_top_p(s_tot, z, top_p)) id_hi = id_mid; else id_lo = id_mid + 1;
            }
            cutoff = new_cut;
            k_eq_id_lim = id_hi;
        }
    }

    const uint64_t abs_pos = pos0 + static_cast<uint64_t>(d_tree_depth ? d_tree_depth[row] : row);
    const double inv_td = static_cast<double>(inv_temp);
    int bval = 0;
    double best_sc = -INFINITY;
    int32_t best_id = 0;
    for (int i = tid; i < vocab; i += blockDim.x) {
        const float v = lr[i];
        if (!is_kept(i, v, cutoff, k_eq_id_lim)) continue;
        const double p_unnorm = safe_logit_weight_d(v, row_max, inv_td);
        if (p_unnorm <= 0.0) continue;
        const double u = ze_exp_race_u(seed, abs_pos, static_cast<uint32_t>(i));
        const double sc = log(u) / p_unnorm;
        if (!bval || sc > best_sc || (sc == best_sc && i < best_id)) {
            bval = 1;
            best_sc = sc;
            best_id = i;
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        const int o_val = __shfl_xor_sync(0xffffffffu, bval, d);
        const double o_sc = __shfl_xor_sync(0xffffffffu, best_sc, d);
        const int32_t o_id = __shfl_xor_sync(0xffffffffu, best_id, d);
        if (o_val && (!bval || o_sc > best_sc || (o_sc == best_sc && o_id < best_id))) {
            bval = o_val;
            best_sc = o_sc;
            best_id = o_id;
        }
    }
    if (lane == 0) {
        s_best_val[warp] = bval;
        s_best_sc[warp] = best_sc;
        s_best_id[warp] = best_id;
    }
    __syncthreads();
    if (tid == 0) {
        int g_val = s_best_val[0];
        double g_sc = s_best_sc[0];
        int32_t g_id = g_val ? s_best_id[0] : 0;
        for (int w = 1; w < 8; ++w) {
            if (s_best_val[w] &&
                (!g_val || s_best_sc[w] > g_sc || (s_best_sc[w] == g_sc && s_best_id[w] < g_id))) {
                g_val = s_best_val[w];
                g_sc = s_best_sc[w];
                g_id = s_best_id[w];
            }
        }
        out_ids[row] = g_id;
        if (out_accept) {
            out_accept[row] = (has_draft && g_id == draft_ids[row + 1]) ? 1 : 0;
        }
    }
}

// Single-launch 15-position fused selector (replaces k_dflash_pairs + k_dflash_choose).
// Launch: <<<1, 512, 0, w.stream>>> (16 warps, 1 warp per candidate c=0..15).
// Reads anchor from device pointer d_anchor so it stays inside CUDA Graph graph_draft.
// Emits exact one-hot proposal distribution matching deterministic argmax selection.
// Double-buffered 1-barrier selector chain with vectorized uint2 BF16 loads and cached candidates.
__global__ void k_dflash_selector_chain15(
    const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb,
    const DraftCand* GLIMMER_PDL_RESTRICT cand,
    const float* __restrict__ gate,
    int32_t* GLIMMER_PDL_RESTRICT out_ids,
    float* GLIMMER_PDL_RESTRICT out_cand_q,
    const int32_t* GLIMMER_PDL_RESTRICT d_anchor,
    int rank, int vocab,
    const uint8_t* GLIMMER_PDL_RESTRICT cand_cnt = nullptr) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    __shared__ float s_scores[2][16];
    __shared__ int32_t s_cand_id[2][16];
    __shared__ uint8_t s_cand_real[2][16];

    pdl::wait();
    pdl::trigger();

    const bool vec4_ok = ((rank & 3) == 0) &&
                         ((reinterpret_cast<uintptr_t>(pred_cb) & 7u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(succ_cb) & 7u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(gate) & 15u) == 0u);
    const int rank4 = rank >> 2;

    int32_t pred_id = pdl::ld_act(d_anchor);
    if (pred_id < 0 || pred_id >= vocab) pred_id = 0;
    if (warp == 0 && lane == 0) out_ids[0] = pred_id;

    for (int r = 0; r < 15; ++r) {
        const int buf = r & 1;
        const int row_cnt = cand_cnt ? static_cast<int>(pdl::ld_act(cand_cnt + r)) : 16;
        const DraftCand* cp = cand + r * 16 + warp;
        const DraftCand succ{pdl::ld_act(&cp->score), pdl::ld_act(&cp->id)};
        const bool real_cand = (warp < row_cnt && succ.id >= 0 && succ.id < vocab && !isnan(succ.score));
        float v = 0.0f;
        if (real_cand) {
            const __nv_bfloat16* p_row = pred_cb + static_cast<size_t>(pred_id) * rank;
            const __nv_bfloat16* s_row = succ_cb + static_cast<size_t>(succ.id) * rank;
            const float* g_row = gate + static_cast<size_t>(r) * rank;
            if (vec4_ok) {
                const uint2* p4 = reinterpret_cast<const uint2*>(p_row);
                const uint2* s4 = reinterpret_cast<const uint2*>(s_row);
                const float4* g4 = reinterpret_cast<const float4*>(g_row);
                for (int k4 = lane; k4 < rank4; k4 += 32) {
                    const uint2 pv = __ldg(p4 + k4);
                    const uint2 sv = __ldg(s4 + k4);
                    const float4 gv = __ldg(g4 + k4);
                    const float px0 = __uint_as_float((pv.x & 0xFFFFu) << 16);
                    const float px1 = __uint_as_float(pv.x & 0xFFFF0000u);
                    const float px2 = __uint_as_float((pv.y & 0xFFFFu) << 16);
                    const float px3 = __uint_as_float(pv.y & 0xFFFF0000u);
                    const float sx0 = __uint_as_float((sv.x & 0xFFFFu) << 16);
                    const float sx1 = __uint_as_float(sv.x & 0xFFFF0000u);
                    const float sx2 = __uint_as_float((sv.y & 0xFFFFu) << 16);
                    const float sx3 = __uint_as_float(sv.y & 0xFFFF0000u);
                    v = fmaf(px0 * gv.x, sx0, v);
                    v = fmaf(px1 * gv.y, sx1, v);
                    v = fmaf(px2 * gv.z, sx2, v);
                    v = fmaf(px3 * gv.w, sx3, v);
                }
            } else {
                for (int k = lane; k < rank; k += 32) {
                    const float a = glimmer_bf16_to_f32(__ldg(p_row + k)) * __ldg(g_row + k);
                    v = fmaf(a, glimmer_bf16_to_f32(__ldg(s_row + k)), v);
                }
            }
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
        }
        if (lane == 0) {
            s_scores[buf][warp] = real_cand ? (succ.score + v) : -INFINITY;
            s_cand_id[buf][warp] = real_cand ? succ.id : 0;
            s_cand_real[buf][warp] = real_cand ? 1u : 0u;
        }
        // Single barrier per step (double-buffered slot buf = r & 1 is race-free across all 16 warps).
        __syncthreads();

        // All 16 warps independently reduce s_scores[buf][0..15] in registers (eliminates 2nd barrier!).
        const bool l_real = (lane < 16) && (s_cand_real[buf][lane] != 0u);
        const float l_score = (lane < 16) ? s_scores[buf][lane] : -INFINITY;
        const int l_id = (lane < 16) ? s_cand_id[buf][lane] : 0;
        int bval = (l_real && !isnan(l_score)) ? 1 : 0;
        float bv = bval ? l_score : -INFINITY;
        int bi = bval ? lane : 0;
        int bid = bval ? l_id : 0;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            const int oval = __shfl_xor_sync(0xffffffffu, bval, off);
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            const int oid = __shfl_xor_sync(0xffffffffu, bid, off);
            if (oval && (!bval || ov > bv || (ov == bv && oid < bid))) {
                bval = oval; bv = ov; bi = oi; bid = oid;
            }
        }
        const int win_valid = __shfl_sync(0xffffffffu, bval, 0);
        int final_lane = __shfl_sync(0xffffffffu, bi, 0);
        int final_id = __shfl_sync(0xffffffffu, bid, 0);
        bool has_q = (win_valid != 0);
        const uint32_t real_mask = __ballot_sync(0xffffffffu, l_real);
        if (!win_valid) {
            if (real_mask != 0u) {
                final_lane = __ffs(static_cast<int>(real_mask)) - 1;
                final_id = __shfl_sync(0xffffffffu, l_id, final_lane);
                has_q = true;
            } else {
                final_lane = -1;
                final_id = 0;
                has_q = false;
            }
        }
        const int safe_win_id = (has_q && final_id >= 0 && final_id < vocab) ? final_id : 0;
        if (warp == 0) {
            if (out_cand_q && lane < 16) {
                // Exact one-hot proposal distribution matching deterministic argmax selection.
                out_cand_q[r * 16 + lane] = (has_q && lane == final_lane) ? 1.0f : 0.0f;
            }
            if (lane == 0) out_ids[r + 1] = safe_win_id;
        }
        pred_id = safe_win_id;
    }
}

inline void launch_dflash_selector_chain15(
    const __nv_bfloat16* pred_cb,
    const __nv_bfloat16* succ_cb,
    const DraftCand* cand,
    const float* gate,
    int32_t* out_ids,
    float* out_cand_q,
    const int32_t* d_anchor,
    int rank, int vocab,
    const uint8_t* cand_cnt,
    cudaStream_t stream) {
    pdl::launch(k_dflash_selector_chain15, dim3(1), dim3(512), 0, stream,
                pred_cb, succ_cb, cand, gate, out_ids, out_cand_q, d_anchor, rank, vocab, cand_cnt);
}

__device__ __forceinline__ float dflash_row_alpha_scale(
    const float* __restrict__ row_alpha, int r, float logz_power) {
    if (!row_alpha || logz_power <= 0.0f) return 1.0f;
    const float a = fmaxf(1e-4f, fminf(1.0f, pdl::ld_act(row_alpha + r)));
    const float lp = fminf(2.0f, logz_power);
    if (lp == 1.0f) return a;
    if (lp == 0.5f) return sqrtf(a);
    return powf(a, lp);
}

// Device helper: build full 15x16 bilinear transition probability lattice inside shared memory (~19 KiB).
// Caller: 1 CTA of 512 threads (16 warps).
__device__ __forceinline__ void dflash_build_prob_lattice_smem(
    const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb,
    const DraftCand* __restrict__ cand,
    const float* __restrict__ gate,
    const uint8_t* __restrict__ cand_cnt,
    int32_t anchor_id,
    int rank, int vocab, float inv_tau,
    float beta0, float beta_deep,
    int32_t (&s_id)[15][16],
    float (&s_unary)[15][16],
    uint8_t (&s_real)[15][16],
    float (&s_p0)[16],
    float (&s_prob)[14][16][16],
    float (&s_sc)[16][16],
    float (&s_gate)[256],
    const float* __restrict__ row_alpha = nullptr,
    float tau_ramp = 0.0f,
    float logz_power = 0.0f) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float base_tau = (tau_ramp > 0.0f) ? (1.0f / inv_tau) : 1.0f;

    // 1. Load all 15x16 candidates into shared memory.
    for (int idx = static_cast<int>(threadIdx.x); idx < 15 * 16; idx += 512) {
        const int r = idx >> 4;
        const int c = idx & 15;
        const int row_cnt = cand_cnt ? static_cast<int>(pdl::ld_act(cand_cnt + r)) : 16;
        const DraftCand cd{pdl::ld_act(&cand[idx].score), pdl::ld_act(&cand[idx].id)};
        const bool ok = (c < row_cnt && cd.id >= 0 && cd.id < vocab && !isnan(cd.score));
        s_id[r][c] = ok ? cd.id : 0;
        s_unary[r][c] = ok ? cd.score : -INFINITY;
        s_real[r][c] = ok ? 1u : 0u;
    }
    __syncthreads();

    auto warp_softmax16 = [&](float row_inv_tau, float alpha_scale, float score_c, bool ok_c, float* out_row) {
        float z = ok_c ? (score_c * row_inv_tau) : -INFINITY;
        int valid = (ok_c && isfinite(score_c)) ? 1 : 0;
        if (!valid) z = -INFINITY;
        float mx = z;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, mx, off);
            const int ovalid = __shfl_xor_sync(0xffffffffu, valid, off);
            if (ovalid && (!valid || ov > mx)) { mx = ov; valid = 1; }
        }
        const int any_v = __shfl_sync(0xffffffffu, valid, 0);
        const float rmx = __shfl_sync(0xffffffffu, mx, 0);
        float e = (any_v && ok_c && isfinite(score_c)) ? expf(score_c * row_inv_tau - rmx) : 0.0f;
        float sum = (lane < 16) ? e : 0.0f;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
        const float rsum = __shfl_sync(0xffffffffu, sum, 0);
        if (lane < 16) {
            out_row[lane] = ((rsum > 0.0f) ? (e / rsum) : 0.0f) * alpha_scale;
        }
    };

    // 2. Row 0: score (anchor_id -> cand[0][warp]).
    {
        const bool ok_w = (s_real[0][warp] != 0u);
        float v = 0.0f;
        if (ok_w) {
            const __nv_bfloat16* p_row = pred_cb + static_cast<size_t>(anchor_id) * rank;
            const __nv_bfloat16* s_row = succ_cb + static_cast<size_t>(s_id[0][warp]) * rank;
            for (int k = lane; k < rank; k += 32) {
                const float a = glimmer_bf16_to_f32(__ldg(p_row + k)) * __ldg(gate + k);
                v = fmaf(a, glimmer_bf16_to_f32(__ldg(s_row + k)), v);
            }
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
        }
        if (lane == 0) {
            s_sc[0][warp] = ok_w ? (s_unary[0][warp] + beta0 * v) : -INFINITY;
        }
        __syncthreads();
        if (warp == 0) {
            const float sc = (lane < 16) ? s_sc[0][lane] : -INFINITY;
            const bool ok = (lane < 16) && (s_real[0][lane] != 0u);
            const float a0 = dflash_row_alpha_scale(row_alpha, 0, logz_power);
            warp_softmax16(inv_tau, a0, sc, ok, s_p0);
        }
        __syncthreads();
    }

    // 3. Rows 1..14: preload succ[c] * gate[r] in registers (fast path when rank <= 256).
    for (int r = 1; r < 15; ++r) {
        const float* g_row = gate + static_cast<size_t>(r) * rank;
        const bool ok_c = (s_real[r][warp] != 0u);
        if (rank <= 256) {
            if (static_cast<int>(threadIdx.x) < rank) {
                s_gate[threadIdx.x] = __ldg(g_row + threadIdx.x);
            }
            __syncthreads();

            float sw_reg[8];
            const __nv_bfloat16* s_row = succ_cb + static_cast<size_t>(s_id[r][warp]) * rank;
            if (ok_c) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int k = lane + i * 32;
                    sw_reg[i] = (k < rank) ? (glimmer_bf16_to_f32(__ldg(s_row + k)) * s_gate[k]) : 0.0f;
                }
            }
            for (int p = 0; p < 16; ++p) {
                const bool ok_p = (s_real[r - 1][p] != 0u);
                float v = 0.0f;
                if (ok_p && ok_c) {
                    const __nv_bfloat16* p_row = pred_cb + static_cast<size_t>(s_id[r - 1][p]) * rank;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int k = lane + i * 32;
                        if (k < rank) v = fmaf(glimmer_bf16_to_f32(__ldg(p_row + k)), sw_reg[i], v);
                    }
#pragma unroll
                    for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
                }
                if (lane == 0) {
                    s_sc[p][warp] = (ok_p && ok_c) ? (s_unary[r][warp] + beta_deep * v) : -INFINITY;
                }
            }
        } else {
            for (int p = 0; p < 16; ++p) {
                const bool ok_p = (s_real[r - 1][p] != 0u);
                float v = 0.0f;
                if (ok_p && ok_c) {
                    const __nv_bfloat16* p_row = pred_cb + static_cast<size_t>(s_id[r - 1][p]) * rank;
                    const __nv_bfloat16* s_row = succ_cb + static_cast<size_t>(s_id[r][warp]) * rank;
                    for (int k = lane; k < rank; k += 32) {
                        const float a = glimmer_bf16_to_f32(__ldg(p_row + k)) * __ldg(g_row + k);
                        v = fmaf(a, glimmer_bf16_to_f32(__ldg(s_row + k)), v);
                    }
#pragma unroll
                    for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
                }
                if (lane == 0) {
                    s_sc[p][warp] = (ok_p && ok_c) ? (s_unary[r][warp] + beta_deep * v) : -INFINITY;
                }
            }
        }
        __syncthreads();
        // Each warp `p` normalizes row `p` across candidates `c = 0..15`.
        const float sc = (lane < 16) ? s_sc[warp][lane] : -INFINITY;
        const bool ok_lane = (lane < 16) && (s_real[r - 1][warp] != 0u) && (s_real[r][lane] != 0u);
        const float row_inv_tau = (tau_ramp > 0.0f)
                                      ? (1.0f / fmaxf(0.1f, fminf(10.0f, base_tau + tau_ramp * static_cast<float>(r))))
                                      : inv_tau;
        const float ar = dflash_row_alpha_scale(row_alpha, r, logz_power);
        warp_softmax16(row_inv_tau, ar, sc, ok_lane, s_prob[r - 1][warp]);
        __syncthreads();
    }
}

// Expected-Acceptance Bellman DP (or log-prob Viterbi) 15-position selector.
// Launch: <<<1, 512, 0, stream>>>. Fully CUDA Graph and cond_loop safe.
template <bool VITERBI_LOG>
__global__ void __launch_bounds__(512, 1) k_dflash_selector_bellman15(
    const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb,
    const DraftCand* GLIMMER_PDL_RESTRICT cand,
    const float* __restrict__ gate,
    int32_t* GLIMMER_PDL_RESTRICT out_ids,
    float* GLIMMER_PDL_RESTRICT out_cand_q,
    float* GLIMMER_PDL_RESTRICT out_surv,
    const int32_t* GLIMMER_PDL_RESTRICT d_anchor,
    int rank, int vocab, float inv_tau,
    float beta0, float beta_deep,
    const uint8_t* GLIMMER_PDL_RESTRICT cand_cnt = nullptr) {
    __shared__ int32_t s_id[15][16];
    __shared__ float s_unary[15][16];
    __shared__ uint8_t s_real[15][16];
    __shared__ float s_p0[16];
    __shared__ float s_prob[14][16][16];
    __shared__ float s_sc[16][16];
    __shared__ float s_gate[256];
    __shared__ float s_V[2][16];
    __shared__ int8_t s_arg[15][16];

    pdl::wait();
    pdl::trigger();

    int32_t anchor_id = pdl::ld_act(d_anchor);
    if (anchor_id < 0 || anchor_id >= vocab) anchor_id = 0;

    dflash_build_prob_lattice_smem(
        pred_cb, succ_cb, cand, gate, cand_cnt, anchor_id, rank, vocab, inv_tau,
        beta0, beta_deep,
        s_id, s_unary, s_real, s_p0, s_prob, s_sc, s_gate);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (warp == 0 && lane < 16) s_V[0][lane] = 0.0f;
    __syncthreads();

    int cur_buf = 0;
    for (int r = 14; r >= 1; --r) {
        const int nxt_buf = cur_buf ^ 1;
        const bool ok_c = (lane < 16) && (s_real[r][lane] != 0u);
        const float pr = ok_c ? s_prob[r - 1][warp][lane] : 0.0f;
        const float v_next = ok_c ? s_V[cur_buf][lane] : 0.0f;
        float val = -INFINITY;
        if (ok_c && s_real[r - 1][warp] != 0u) {
            val = VITERBI_LOG ? (logf(fmaxf(pr, 1e-30f)) + v_next)
                              : (pr * (1.0f + v_next));
        }
        int bval = (ok_c && s_real[r - 1][warp] != 0u && !isnan(val)) ? 1 : 0;
        float bv = bval ? val : -INFINITY;
        int bi = bval ? lane : -1;
        int32_t bid = bval ? s_id[r][lane] : 0;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            const int oval = __shfl_xor_sync(0xffffffffu, bval, off);
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            const int32_t oid = __shfl_xor_sync(0xffffffffu, bid, off);
            if (oval && (!bval || ov > bv || (ov == bv && oid < bid))) {
                bval = oval; bv = ov; bi = oi; bid = oid;
            }
        }
        if (lane == 0) {
            s_V[nxt_buf][warp] = bval ? bv : 0.0f;
            s_arg[r][warp] = bval ? static_cast<int8_t>(bi) : static_cast<int8_t>(-1);
        }
        __syncthreads();
        cur_buf = nxt_buf;
    }

    // Row 0 argmax + forward trace on warp 0.
    if (warp == 0) {
        const bool ok_c = (lane < 16) && (s_real[0][lane] != 0u);
        const float pr = ok_c ? s_p0[lane] : 0.0f;
        const float val = ok_c ? (VITERBI_LOG ? (logf(fmaxf(pr, 1e-30f)) + s_V[cur_buf][lane])
                                              : (pr * (1.0f + s_V[cur_buf][lane])))
                               : -INFINITY;
        int bval = (ok_c && !isnan(val)) ? 1 : 0;
        float bv = bval ? val : -INFINITY;
        int bi = bval ? lane : -1;
        int32_t bid = bval ? s_id[0][lane] : 0;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            const int oval = __shfl_xor_sync(0xffffffffu, bval, off);
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            const int32_t oid = __shfl_xor_sync(0xffffffffu, bid, off);
            if (oval && (!bval || ov > bv || (ov == bv && oid < bid))) {
                bval = oval; bv = ov; bi = oi; bid = oid;
            }
        }
        const int c0 = __shfl_sync(0xffffffffu, bval ? bi : -1, 0);
        if (lane == 0) {
            out_ids[0] = anchor_id;
            if (out_surv) out_surv[0] = 1.0f;
        }
        int prev_c = c0;
        float cum_p = 1.0f;
        for (int r = 0; r < 15; ++r) {
            const int chosen = (r == 0) ? c0 : ((prev_c >= 0) ? static_cast<int>(s_arg[r][prev_c]) : -1);
            const bool ok = (chosen >= 0 && s_real[r][chosen] != 0u);
            const int32_t tok = ok ? s_id[r][chosen] : 0;
            if (out_cand_q && lane < 16) {
                out_cand_q[r * 16 + lane] = (ok && lane == chosen) ? 1.0f : 0.0f;
            }
            if (lane == 0) {
                out_ids[r + 1] = tok;
                if (ok) cum_p *= (r == 0) ? s_p0[chosen] : s_prob[r - 1][prev_c][chosen];
                else cum_p = 0.0f;
                if (out_surv) out_surv[r + 1] = cum_p;
            }
            prev_c = ok ? chosen : -1;
        }
    }
}

inline void launch_dflash_selector_bellman15(
    const __nv_bfloat16* pred_cb,
    const __nv_bfloat16* succ_cb,
    const DraftCand* cand,
    const float* gate,
    int32_t* out_ids,
    float* out_cand_q,
    float* out_surv,
    const int32_t* d_anchor,
    int rank, int vocab, float tau, bool viterbi_log,
    const uint8_t* cand_cnt,
    cudaStream_t stream,
    float beta0 = 1.0f, float beta_deep = 1.0f) {
    const float clamped = (tau < 0.1f) ? 0.1f : ((tau > 10.0f) ? 10.0f : tau);
    const float inv_tau = 1.0f / clamped;
    const float b0 = (beta0 < 0.0f) ? 0.0f : ((beta0 > 2.0f) ? 2.0f : beta0);
    const float bd = (beta_deep < 0.0f) ? 0.0f : ((beta_deep > 2.0f) ? 2.0f : beta_deep);
    if (viterbi_log) {
        pdl::launch(k_dflash_selector_bellman15<true>, dim3(1), dim3(512), 0, stream,
                    pred_cb, succ_cb, cand, gate, out_ids, out_cand_q, out_surv,
                    d_anchor, rank, vocab, inv_tau, b0, bd, cand_cnt);
    } else {
        pdl::launch(k_dflash_selector_bellman15<false>, dim3(1), dim3(512), 0, stream,
                    pred_cb, succ_cb, cand, gate, out_ids, out_cand_q, out_surv,
                    d_anchor, rank, vocab, inv_tau, b0, bd, cand_cnt);
    }
}

// Probability-optimal best-first 16-node draft tree selector.
// Launch: <<<1, 512, 0, stream>>>. Every prefix 0..W-1 is optimal for maximizing E[accepted].
__global__ void __launch_bounds__(512, 1) k_dflash_tree_select16(
    const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb,
    const DraftCand* GLIMMER_PDL_RESTRICT cand,
    const float* __restrict__ gate,
    int32_t* GLIMMER_PDL_RESTRICT out_ids,
    int32_t* GLIMMER_PDL_RESTRICT out_parent,
    int32_t* GLIMMER_PDL_RESTRICT out_depth,
    uint16_t* GLIMMER_PDL_RESTRICT out_mask,
    float* GLIMMER_PDL_RESTRICT out_prob,
    const int32_t* GLIMMER_PDL_RESTRICT d_anchor,
    int rank, int vocab, float inv_tau,
    float beta0, float beta_deep, float gamma,
    const uint8_t* GLIMMER_PDL_RESTRICT cand_cnt = nullptr,
    const float* GLIMMER_PDL_RESTRICT row_alpha = nullptr,
    float tau_ramp = 0.0f, float logz_power = 0.0f) {
    __shared__ int32_t s_id[15][16];
    __shared__ float s_unary[15][16];
    __shared__ uint8_t s_real[15][16];
    __shared__ float s_p0[16];
    __shared__ float s_prob[14][16][16];
    __shared__ float s_sc[16][16];
    __shared__ float s_gate[256];

    __shared__ int32_t t_tok[16];
    __shared__ int32_t t_par[16];
    __shared__ int32_t t_dep[16];
    __shared__ uint16_t t_mask[16];
    __shared__ float t_prob[16];
    __shared__ int8_t t_cidx[16];
    __shared__ uint16_t t_exp[16];

    __shared__ float s_best_sc[16];
    __shared__ int8_t s_best_c[16];
    __shared__ int32_t s_best_id[16];

    pdl::wait();
    pdl::trigger();

    int32_t anchor_id = pdl::ld_act(d_anchor);
    if (anchor_id < 0 || anchor_id >= vocab) anchor_id = 0;

    dflash_build_prob_lattice_smem(
        pred_cb, succ_cb, cand, gate, cand_cnt, anchor_id, rank, vocab, inv_tau,
        beta0, beta_deep,
        s_id, s_unary, s_real, s_p0, s_prob, s_sc, s_gate,
        row_alpha, tau_ramp, logz_power);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (warp == 0 && lane == 0) {
        t_tok[0] = anchor_id;
        t_par[0] = -1;
        t_dep[0] = 0;
        t_mask[0] = 1u;
        t_prob[0] = 1.0f;
        t_cidx[0] = -1;
        t_exp[0] = 0u;
    }
    if (warp == 0 && lane >= 1 && lane < 16) {
        t_tok[lane] = 0;
        t_par[lane] = -2; // sentinel: never falsely matches in verify_tree_greedy
        t_dep[lane] = 1;
        t_mask[lane] = static_cast<uint16_t>(1u | (uint16_t(1u) << lane));
        t_prob[lane] = 0.0f;
        t_cidx[lane] = -1;
        t_exp[lane] = 0u;
    }
    __syncthreads();

    for (int step = 1; step < 16; ++step) {
        // Warp `u` evaluates unexpanded children `c = 0..15` of existing tree node `u`.
        bool has_best = false;
        float best_sc = -1.0f;
        int best_c = -1;
        int32_t best_id = 0;
        if (warp < step && t_par[warp] != -2) {
            const int d = t_dep[warp];
            if (d < 15 && lane < 16) {
                const bool ok = (((t_exp[warp] >> lane) & 1u) == 0u) && (s_real[d][lane] != 0u);
                if (ok) {
                    const float tr = ((d == 0) ? s_p0[lane] : s_prob[d - 1][static_cast<int>(t_cidx[warp])][lane]) * gamma;
                    has_best = true;
                    best_sc = t_prob[warp] * tr;
                    best_c = lane;
                    best_id = s_id[d][lane];
                }
            }
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                const int oh = __shfl_xor_sync(0xffffffffu, has_best ? 1 : 0, off);
                const float os = __shfl_xor_sync(0xffffffffu, best_sc, off);
                const int oc = __shfl_xor_sync(0xffffffffu, best_c, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, best_id, off);
                if (oh && (!has_best || os > best_sc || (os == best_sc && oi < best_id))) {
                    has_best = true; best_sc = os; best_c = oc; best_id = oi;
                }
            }
        }
        if (lane == 0) {
            s_best_sc[warp] = has_best ? best_sc : -1.0f;
            s_best_c[warp] = has_best ? static_cast<int8_t>(best_c) : static_cast<int8_t>(-1);
            s_best_id[warp] = has_best ? best_id : 0;
        }
        __syncthreads();

        if (warp == 0) {
            const bool v = (lane < step) && (s_best_c[lane] >= 0);
            float sc = v ? s_best_sc[lane] : -1.0f;
            int bu = v ? lane : -1;
            int32_t bi = v ? s_best_id[lane] : 0;
            int hv = v ? 1 : 0;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                const int oh = __shfl_xor_sync(0xffffffffu, hv, off);
                const float os = __shfl_xor_sync(0xffffffffu, sc, off);
                const int ou = __shfl_xor_sync(0xffffffffu, bu, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                // Tie-break: higher score, lower parent idx u, lower token ID.
                if (oh && (!hv || os > sc || (os == sc && (ou < bu || (ou == bu && oi < bi))))) {
                    hv = 1; sc = os; bu = ou; bi = oi;
                }
            }
            if (lane == 0 && hv) {
                const int bc = static_cast<int>(s_best_c[bu]);
                const int d = t_dep[bu];
                t_tok[step] = bi;
                t_par[step] = bu;
                t_dep[step] = d + 1;
                t_mask[step] = static_cast<uint16_t>(t_mask[bu] | (uint16_t(1u) << step));
                t_prob[step] = sc;
                t_cidx[step] = static_cast<int8_t>(bc);
                t_exp[bu] = static_cast<uint16_t>(t_exp[bu] | (uint16_t(1u) << bc));
                t_exp[step] = 0u;
            }
        }
        __syncthreads();
    }

    if (warp == 0 && lane < 16) {
        out_ids[lane] = t_tok[lane];
        out_parent[lane] = t_par[lane];
        out_depth[lane] = t_dep[lane];
        out_mask[lane] = t_mask[lane];
        out_prob[lane] = t_prob[lane];
    }
}

// Fast 15-CTA vectorized probability lattice builder (1 CTA per draft row r=0..14).
// Uses 128-bit uint4 BF16 codebook loads when rank==256 and pointers are 16-byte aligned.
// Output layout: row 0 -> out_prob_lattice[0..15]; row r>=1 -> out_prob_lattice[(r*16 + p)*16 + c].
__global__ void __launch_bounds__(512, 1) k_dflash_build_prob_lattice(
    const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb,
    const DraftCand* GLIMMER_PDL_RESTRICT cand,
    const float* __restrict__ gate,
    const uint8_t* GLIMMER_PDL_RESTRICT cand_cnt,
    const int32_t* GLIMMER_PDL_RESTRICT d_anchor,
    int rank, int vocab, float base_tau,
    float beta0, float beta_deep,
    float* GLIMMER_PDL_RESTRICT out_prob_lattice,
    const float* GLIMMER_PDL_RESTRICT row_alpha = nullptr,
    float tau_ramp = 0.0f, float logz_power = 0.0f) {
    __align__(16) __shared__ __nv_bfloat16 s_pred[16][256];
    __align__(16) __shared__ __nv_bfloat16 s_succ[16][256];
    __shared__ float s_gate[256];
    __shared__ float s_sc[16][16];
    __shared__ int32_t s_id_cur[16];
    __shared__ int32_t s_id_prev[16];
    __shared__ float s_unary_cur[16];
    __shared__ uint8_t s_real_cur[16];
    __shared__ uint8_t s_real_prev[16];

    pdl::wait();
    pdl::trigger();

    const int r = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int32_t anchor_id = pdl::ld_act(d_anchor);
    if (anchor_id < 0 || anchor_id >= vocab) anchor_id = 0;

    if (tid < 16) {
        const int c = tid;
        const int cnt_r = cand_cnt ? static_cast<int>(pdl::ld_act(cand_cnt + r)) : 16;
        const DraftCand cd{pdl::ld_act(&cand[r * 16 + c].score), pdl::ld_act(&cand[r * 16 + c].id)};
        const bool ok = (c < cnt_r && cd.id >= 0 && cd.id < vocab && !isnan(cd.score));
        s_id_cur[c] = ok ? cd.id : 0;
        s_unary_cur[c] = ok ? cd.score : -INFINITY;
        s_real_cur[c] = ok ? 1u : 0u;
    } else if (r >= 1 && tid < 32) {
        const int p = tid - 16;
        const int cnt_p = cand_cnt ? static_cast<int>(pdl::ld_act(cand_cnt + (r - 1))) : 16;
        const DraftCand cd{pdl::ld_act(&cand[(r - 1) * 16 + p].score), pdl::ld_act(&cand[(r - 1) * 16 + p].id)};
        const bool ok = (p < cnt_p && cd.id >= 0 && cd.id < vocab && !isnan(cd.score));
        s_id_prev[p] = ok ? cd.id : 0;
        s_real_prev[p] = ok ? 1u : 0u;
    }
    __syncthreads();

    const float row_tau = fmaxf(0.1f, fminf(10.0f, base_tau + tau_ramp * static_cast<float>(r)));
    const float row_inv_tau = 1.0f / row_tau;
    const float alpha_scale = dflash_row_alpha_scale(row_alpha, r, logz_power);

    auto warp_softmax16_write = [&](float score_c, bool ok_c, float* out_row) {
        float z = ok_c ? (score_c * row_inv_tau) : -INFINITY;
        int valid = (ok_c && isfinite(score_c)) ? 1 : 0;
        if (!valid) z = -INFINITY;
        float mx = z;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, mx, off);
            const int ovalid = __shfl_xor_sync(0xffffffffu, valid, off);
            if (ovalid && (!valid || ov > mx)) { mx = ov; valid = 1; }
        }
        const int any_v = __shfl_sync(0xffffffffu, valid, 0);
        const float rmx = __shfl_sync(0xffffffffu, mx, 0);
        float e = (any_v && ok_c && isfinite(score_c)) ? expf(score_c * row_inv_tau - rmx) : 0.0f;
        float sum = (lane < 16) ? e : 0.0f;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
        const float rsum = __shfl_sync(0xffffffffu, sum, 0);
        if (lane < 16) {
            out_row[lane] = ((rsum > 0.0f) ? (e / rsum) : 0.0f) * alpha_scale;
        }
    };

    const float* g_row = gate + static_cast<size_t>(r) * rank;
    const bool vec256 = (rank == 256) &&
                        ((reinterpret_cast<uintptr_t>(pred_cb) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(succ_cb) & 15u) == 0u);

    if (rank <= 256) {
        if (tid < rank) s_gate[tid] = __ldg(g_row + tid);
        if (r == 0) {
            if (warp == 0) {
                const __nv_bfloat16* p_row = pred_cb + static_cast<size_t>(anchor_id) * rank;
                if (vec256) {
                    reinterpret_cast<uint4*>(s_pred[0])[lane] = __ldg(reinterpret_cast<const uint4*>(p_row) + lane);
                } else {
                    for (int k = lane; k < rank; k += 32) s_pred[0][k] = __ldg(p_row + k);
                }
            }
            if (s_real_cur[warp] != 0u) {
                const __nv_bfloat16* s_row = succ_cb + static_cast<size_t>(s_id_cur[warp]) * rank;
                if (vec256) {
                    reinterpret_cast<uint4*>(s_succ[warp])[lane] = __ldg(reinterpret_cast<const uint4*>(s_row) + lane);
                } else {
                    for (int k = lane; k < rank; k += 32) s_succ[warp][k] = __ldg(s_row + k);
                }
            }
            __syncthreads();
            const bool ok_w = (s_real_cur[warp] != 0u);
            float v = 0.0f;
            if (ok_w) {
                for (int k = lane; k < rank; k += 32) {
                    const float a = glimmer_bf16_to_f32(s_pred[0][k]) * s_gate[k];
                    v = fmaf(a, glimmer_bf16_to_f32(s_succ[warp][k]), v);
                }
#pragma unroll
                for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
            }
            if (lane == 0) {
                s_sc[0][warp] = ok_w ? (s_unary_cur[warp] + beta0 * v) : -INFINITY;
            }
            __syncthreads();
            if (warp == 0) {
                const float sc = (lane < 16) ? s_sc[0][lane] : -INFINITY;
                const bool ok = (lane < 16) && (s_real_cur[lane] != 0u);
                warp_softmax16_write(sc, ok, out_prob_lattice);
            }
        } else {
            if (s_real_prev[warp] != 0u) {
                const __nv_bfloat16* p_row = pred_cb + static_cast<size_t>(s_id_prev[warp]) * rank;
                if (vec256) {
                    reinterpret_cast<uint4*>(s_pred[warp])[lane] = __ldg(reinterpret_cast<const uint4*>(p_row) + lane);
                } else {
                    for (int k = lane; k < rank; k += 32) s_pred[warp][k] = __ldg(p_row + k);
                }
            }
            if (s_real_cur[warp] != 0u) {
                const __nv_bfloat16* s_row = succ_cb + static_cast<size_t>(s_id_cur[warp]) * rank;
                if (vec256) {
                    reinterpret_cast<uint4*>(s_succ[warp])[lane] = __ldg(reinterpret_cast<const uint4*>(s_row) + lane);
                } else {
                    for (int k = lane; k < rank; k += 32) s_succ[warp][k] = __ldg(s_row + k);
                }
            }
            __syncthreads();
            const bool ok_c = (s_real_cur[warp] != 0u);
            float sw_reg[8];
            if (ok_c) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int k = lane + i * 32;
                    sw_reg[i] = (k < rank) ? (glimmer_bf16_to_f32(s_succ[warp][k]) * s_gate[k]) : 0.0f;
                }
            }
            for (int p = 0; p < 16; ++p) {
                const bool ok_p = (s_real_prev[p] != 0u);
                float v = 0.0f;
                if (ok_p && ok_c) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int k = lane + i * 32;
                        if (k < rank) v = fmaf(glimmer_bf16_to_f32(s_pred[p][k]), sw_reg[i], v);
                    }
#pragma unroll
                    for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
                }
                if (lane == 0) {
                    s_sc[p][warp] = (ok_p && ok_c) ? (s_unary_cur[warp] + beta_deep * v) : -INFINITY;
                }
            }
            __syncthreads();
            const float sc = (lane < 16) ? s_sc[warp][lane] : -INFINITY;
            const bool ok_lane = (lane < 16) && (s_real_prev[warp] != 0u) && (s_real_cur[lane] != 0u);
            warp_softmax16_write(sc, ok_lane, out_prob_lattice + (r * 16 + warp) * 16);
        }
    } else {
        if (r == 0) {
            const bool ok_w = (s_real_cur[warp] != 0u);
            float v = 0.0f;
            if (ok_w) {
                const __nv_bfloat16* p_row = pred_cb + static_cast<size_t>(anchor_id) * rank;
                const __nv_bfloat16* s_row = succ_cb + static_cast<size_t>(s_id_cur[warp]) * rank;
                for (int k = lane; k < rank; k += 32) {
                    const float a = glimmer_bf16_to_f32(__ldg(p_row + k)) * __ldg(g_row + k);
                    v = fmaf(a, glimmer_bf16_to_f32(__ldg(s_row + k)), v);
                }
#pragma unroll
                for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
            }
            if (lane == 0) {
                s_sc[0][warp] = ok_w ? (s_unary_cur[warp] + beta0 * v) : -INFINITY;
            }
            __syncthreads();
            if (warp == 0) {
                const float sc = (lane < 16) ? s_sc[0][lane] : -INFINITY;
                const bool ok = (lane < 16) && (s_real_cur[lane] != 0u);
                warp_softmax16_write(sc, ok, out_prob_lattice);
            }
        } else {
            const bool ok_c = (s_real_cur[warp] != 0u);
            for (int p = 0; p < 16; ++p) {
                const bool ok_p = (s_real_prev[p] != 0u);
                float v = 0.0f;
                if (ok_p && ok_c) {
                    const __nv_bfloat16* p_row = pred_cb + static_cast<size_t>(s_id_prev[p]) * rank;
                    const __nv_bfloat16* s_row = succ_cb + static_cast<size_t>(s_id_cur[warp]) * rank;
                    for (int k = lane; k < rank; k += 32) {
                        const float a = glimmer_bf16_to_f32(__ldg(p_row + k)) * __ldg(g_row + k);
                        v = fmaf(a, glimmer_bf16_to_f32(__ldg(s_row + k)), v);
                    }
#pragma unroll
                    for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
                }
                if (lane == 0) {
                    s_sc[p][warp] = (ok_p && ok_c) ? (s_unary_cur[warp] + beta_deep * v) : -INFINITY;
                }
            }
            __syncthreads();
            const float sc = (lane < 16) ? s_sc[warp][lane] : -INFINITY;
            const bool ok_lane = (lane < 16) && (s_real_prev[warp] != 0u) && (s_real_cur[lane] != 0u);
            warp_softmax16_write(sc, ok_lane, out_prob_lattice + (r * 16 + warp) * 16);
        }
    }
}

// Fast 1-CTA best-first 16-node tree builder consuming precomputed prob_lattice.
__global__ void __launch_bounds__(512, 1) k_dflash_tree_select16_from_lattice(
    const DraftCand* GLIMMER_PDL_RESTRICT cand,
    const uint8_t* GLIMMER_PDL_RESTRICT cand_cnt,
    const float* GLIMMER_PDL_RESTRICT prob_lattice,
    int32_t* GLIMMER_PDL_RESTRICT out_ids,
    int32_t* GLIMMER_PDL_RESTRICT out_parent,
    int32_t* GLIMMER_PDL_RESTRICT out_depth,
    uint16_t* GLIMMER_PDL_RESTRICT out_mask,
    float* GLIMMER_PDL_RESTRICT out_prob,
    const int32_t* GLIMMER_PDL_RESTRICT d_anchor,
    int vocab, float gamma) {
    __shared__ int32_t s_id[15][16];
    __shared__ uint8_t s_real[15][16];
    __shared__ float s_p0[16];
    __shared__ float s_prob[14][16][16];

    __shared__ int32_t t_tok[16];
    __shared__ int32_t t_par[16];
    __shared__ int32_t t_dep[16];
    __shared__ uint16_t t_mask[16];
    __shared__ float t_prob[16];
    __shared__ int8_t t_cidx[16];
    __shared__ uint16_t t_exp[16];

    __shared__ float s_best_sc[16];
    __shared__ int8_t s_best_c[16];
    __shared__ int32_t s_best_id[16];

    pdl::wait();
    pdl::trigger();

    int32_t anchor_id = pdl::ld_act(d_anchor);
    if (anchor_id < 0 || anchor_id >= vocab) anchor_id = 0;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int idx = tid; idx < 15 * 16; idx += 512) {
        const int r = idx >> 4;
        const int c = idx & 15;
        const int row_cnt = cand_cnt ? static_cast<int>(pdl::ld_act(cand_cnt + r)) : 16;
        const DraftCand cd{pdl::ld_act(&cand[idx].score), pdl::ld_act(&cand[idx].id)};
        const bool ok = (c < row_cnt && cd.id >= 0 && cd.id < vocab && !isnan(cd.score));
        s_id[r][c] = ok ? cd.id : 0;
        s_real[r][c] = ok ? 1u : 0u;
    }
    if (tid < 16) s_p0[tid] = pdl::ld_act(prob_lattice + tid);
    for (int idx = tid; idx < 14 * 16 * 16; idx += 512) {
        const int r = idx >> 8;
        const int rem = idx & 255;
        s_prob[r][rem >> 4][rem & 15] = pdl::ld_act(prob_lattice + 256 + idx);
    }
    if (warp == 0 && lane == 0) {
        t_tok[0] = anchor_id;
        t_par[0] = -1;
        t_dep[0] = 0;
        t_mask[0] = 1u;
        t_prob[0] = 1.0f;
        t_cidx[0] = -1;
        t_exp[0] = 0u;
    }
    if (warp == 0 && lane >= 1 && lane < 16) {
        t_tok[lane] = 0;
        t_par[lane] = -2;
        t_dep[lane] = 1;
        t_mask[lane] = static_cast<uint16_t>(1u | (uint16_t(1u) << lane));
        t_prob[lane] = 0.0f;
        t_cidx[lane] = -1;
        t_exp[lane] = 0u;
    }
    __syncthreads();

    for (int step = 1; step < 16; ++step) {
        bool has_best = false;
        float best_sc = -1.0f;
        int best_c = -1;
        int32_t best_id = 0;
        if (warp < step && t_par[warp] != -2) {
            const int d = t_dep[warp];
            if (d < 15 && lane < 16) {
                const bool ok = (((t_exp[warp] >> lane) & 1u) == 0u) && (s_real[d][lane] != 0u);
                if (ok) {
                    const float tr = ((d == 0) ? s_p0[lane] : s_prob[d - 1][static_cast<int>(t_cidx[warp])][lane]) * gamma;
                    has_best = true;
                    best_sc = t_prob[warp] * tr;
                    best_c = lane;
                    best_id = s_id[d][lane];
                }
            }
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                const int oh = __shfl_xor_sync(0xffffffffu, has_best ? 1 : 0, off);
                const float os = __shfl_xor_sync(0xffffffffu, best_sc, off);
                const int oc = __shfl_xor_sync(0xffffffffu, best_c, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, best_id, off);
                if (oh && (!has_best || os > best_sc || (os == best_sc && oi < best_id))) {
                    has_best = true; best_sc = os; best_c = oc; best_id = oi;
                }
            }
        }
        if (lane == 0) {
            s_best_sc[warp] = has_best ? best_sc : -1.0f;
            s_best_c[warp] = has_best ? static_cast<int8_t>(best_c) : static_cast<int8_t>(-1);
            s_best_id[warp] = has_best ? best_id : 0;
        }
        __syncthreads();

        if (warp == 0) {
            const bool v = (lane < step) && (s_best_c[lane] >= 0);
            float sc = v ? s_best_sc[lane] : -1.0f;
            int bu = v ? lane : -1;
            int32_t bi = v ? s_best_id[lane] : 0;
            int hv = v ? 1 : 0;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                const int oh = __shfl_xor_sync(0xffffffffu, hv, off);
                const float os = __shfl_xor_sync(0xffffffffu, sc, off);
                const int ou = __shfl_xor_sync(0xffffffffu, bu, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (oh && (!hv || os > sc || (os == sc && (ou < bu || (ou == bu && oi < bi))))) {
                    hv = 1; sc = os; bu = ou; bi = oi;
                }
            }
            if (lane == 0 && hv) {
                const int bc = static_cast<int>(s_best_c[bu]);
                const int d = t_dep[bu];
                t_tok[step] = bi;
                t_par[step] = bu;
                t_dep[step] = d + 1;
                t_mask[step] = static_cast<uint16_t>(t_mask[bu] | (uint16_t(1u) << step));
                t_prob[step] = sc;
                t_cidx[step] = static_cast<int8_t>(bc);
                t_exp[bu] = static_cast<uint16_t>(t_exp[bu] | (uint16_t(1u) << bc));
                t_exp[step] = 0u;
            }
        }
        __syncthreads();
    }

    if (warp == 0 && lane < 16) {
        out_ids[lane] = t_tok[lane];
        out_parent[lane] = t_par[lane];
        out_depth[lane] = t_dep[lane];
        out_mask[lane] = t_mask[lane];
        out_prob[lane] = t_prob[lane];
    }
}

inline void launch_dflash_tree_select16(
    const __nv_bfloat16* pred_cb,
    const __nv_bfloat16* succ_cb,
    const DraftCand* cand,
    const float* gate,
    int32_t* out_ids,
    int32_t* out_parent,
    int32_t* out_depth,
    uint16_t* out_mask,
    float* out_prob,
    const int32_t* d_anchor,
    int rank, int vocab, float tau,
    const uint8_t* cand_cnt,
    cudaStream_t stream,
    float beta0 = 1.0f, float beta_deep = 1.0f, float gamma = 1.0f,
    float* prob_lattice = nullptr,
    const float* row_alpha = nullptr,
    float tau_ramp = 0.0f,
    float logz_power = 0.0f) {
    const float clamped = (tau < 0.1f) ? 0.1f : ((tau > 10.0f) ? 10.0f : tau);
    const float inv_tau = 1.0f / clamped;
    const float b0 = (beta0 < 0.0f) ? 0.0f : ((beta0 > 2.0f) ? 2.0f : beta0);
    const float bd = (beta_deep < 0.0f) ? 0.0f : ((beta_deep > 2.0f) ? 2.0f : beta_deep);
    const float gc = (gamma < 0.1f) ? 0.1f : ((gamma > 1.0f) ? 1.0f : gamma);
    const float tr = (tau_ramp < 0.0f) ? 0.0f : ((tau_ramp > 1.0f) ? 1.0f : tau_ramp);
    const float lp = (logz_power < 0.0f) ? 0.0f : ((logz_power > 2.0f) ? 2.0f : logz_power);
    if (prob_lattice != nullptr) {
        pdl::launch(k_dflash_build_prob_lattice, dim3(15), dim3(512), 0, stream,
                    pred_cb, succ_cb, cand, gate, cand_cnt, d_anchor, rank, vocab, clamped,
                    b0, bd, prob_lattice, row_alpha, tr, lp);
        pdl::launch(k_dflash_tree_select16_from_lattice, dim3(1), dim3(512), 0, stream,
                    cand, cand_cnt, prob_lattice, out_ids, out_parent, out_depth, out_mask, out_prob,
                    d_anchor, vocab, gc);
    } else {
        pdl::launch(k_dflash_tree_select16, dim3(1), dim3(512), 0, stream,
                    pred_cb, succ_cb, cand, gate, out_ids, out_parent, out_depth, out_mask, out_prob,
                    d_anchor, rank, vocab, inv_tau, b0, bd, gc, cand_cnt, row_alpha, tr, lp);
    }
}

// Single-launch hazard-free winning-path KV compaction across ALL layers and ANY KV format (FP16/Q8/Q5/Q4/NVFP4).
// Grid: (n_layers), Block: 256. Each thread stages uint32_t words in registers before writing.
__global__ void __launch_bounds__(256) k_compact_tree_kv_bytes(
    void* const* __restrict__ k_ptrs,
    void* const* __restrict__ v_ptrs,
    const int32_t* __restrict__ kv_caps,
    const int32_t* __restrict__ row_bytes,
    int pos0,
    TreeCompactIndices idx) {
    const int l = static_cast<int>(blockIdx.x);
    const int n_words = row_bytes[l] >> 2;
    const int cap = kv_caps[l];
    const int mask = sw_pow2_mask(cap);
    uint32_t* k_base = static_cast<uint32_t*>(k_ptrs[l]);
    uint32_t* v_base = static_cast<uint32_t*>(v_ptrs[l]);
    const int cn = idx.commit_n;
    if (cn <= 1) return;

    for (int base = 0; base < n_words; base += 256) {
        const int col = base + static_cast<int>(threadIdx.x);
        uint32_t tmp_k[16];
        uint32_t tmp_v[16];
        if (col < n_words) {
            for (int i = 1; i < cn; ++i) {
                const int src_slot = sw_slot_fast(pos0 + static_cast<int>(idx.src[i]), cap, mask);
                tmp_k[i] = k_base[static_cast<size_t>(src_slot) * n_words + col];
                tmp_v[i] = v_base[static_cast<size_t>(src_slot) * n_words + col];
            }
        }
        __syncthreads();
        if (col < n_words) {
            for (int i = 1; i < cn; ++i) {
                const int dst_slot = sw_slot_fast(pos0 + i, cap, mask);
                k_base[static_cast<size_t>(dst_slot) * n_words + col] = tmp_k[i];
                v_base[static_cast<size_t>(dst_slot) * n_words + col] = tmp_v[i];
            }
        }
        __syncthreads();
    }
}

// Single-launch hazard-free winning-path tap compaction.
// Grid: ((5 * H + 255) / 256), Block: 256.
__global__ void __launch_bounds__(256) k_compact_tree_taps(
    float* __restrict__ taps,
    int stride_floats,
    TreeCompactIndices idx) {
    const int col = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int cn = idx.commit_n;
    if (cn <= 1 || col >= stride_floats) return;
    float tmp[16];
    for (int i = 1; i < cn; ++i) {
        tmp[i] = taps[static_cast<size_t>(idx.src[i]) * stride_floats + col];
    }
    for (int i = 1; i < cn; ++i) {
        taps[static_cast<size_t>(i) * stride_floats + col] = tmp[i];
    }
}

// Device-pointer variants of winning-path compaction for CUDA 13 cond_loop While graphs.
__global__ void __launch_bounds__(256) k_compact_tree_kv_bytes_dev(
    void* const* __restrict__ k_ptrs,
    void* const* __restrict__ v_ptrs,
    const int32_t* __restrict__ kv_caps,
    const int32_t* __restrict__ row_bytes,
    const int32_t* __restrict__ d_pos0,
    const TreeCompactIndices* __restrict__ d_idx) {
    const TreeCompactIndices idx = *d_idx;
    if (idx.commit_n <= 1 || idx.is_identity()) return;
    const int pos0 = *d_pos0;
    const int l = static_cast<int>(blockIdx.x);
    const int n_words = row_bytes[l] >> 2;
    const int cap = kv_caps[l];
    const int mask = sw_pow2_mask(cap);
    uint32_t* k_base = static_cast<uint32_t*>(k_ptrs[l]);
    uint32_t* v_base = static_cast<uint32_t*>(v_ptrs[l]);
    const int cn = idx.commit_n;

    for (int base = 0; base < n_words; base += 256) {
        const int col = base + static_cast<int>(threadIdx.x);
        uint32_t tmp_k[16];
        uint32_t tmp_v[16];
        if (col < n_words) {
            for (int i = 1; i < cn; ++i) {
                const int src_slot = sw_slot_fast(pos0 + static_cast<int>(idx.src[i]), cap, mask);
                tmp_k[i] = k_base[static_cast<size_t>(src_slot) * n_words + col];
                tmp_v[i] = v_base[static_cast<size_t>(src_slot) * n_words + col];
            }
        }
        __syncthreads();
        if (col < n_words) {
            for (int i = 1; i < cn; ++i) {
                const int dst_slot = sw_slot_fast(pos0 + i, cap, mask);
                k_base[static_cast<size_t>(dst_slot) * n_words + col] = tmp_k[i];
                v_base[static_cast<size_t>(dst_slot) * n_words + col] = tmp_v[i];
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) k_compact_tree_taps_dev(
    float* __restrict__ taps,
    int stride_floats,
    const TreeCompactIndices* __restrict__ d_idx) {
    const TreeCompactIndices idx = *d_idx;
    if (idx.commit_n <= 1 || idx.is_identity()) return;
    const int col = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int cn = idx.commit_n;
    if (col >= stride_floats) return;
    float tmp[16];
    for (int i = 1; i < cn; ++i) {
        tmp[i] = taps[static_cast<size_t>(idx.src[i]) * stride_floats + col];
    }
    for (int i = 1; i < cn; ++i) {
        taps[static_cast<size_t>(i) * stride_floats + col] = tmp[i];
    }
}

// Double-buffered cp.async + Q_TILE=8 FlashAttention-2 prefill (FP16 KV).
__device__ __forceinline__ void cp_async_cg_16b(void* smem_ptr, const void* gmem_ptr, bool pred) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const uint32_t src_bytes = pred ? 16u : 0u;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(saddr), "l"(gmem_ptr), "r"(src_bytes) : "memory");
#else
    (void)smem_ptr; (void)gmem_ptr; (void)pred;
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__global__ void __launch_bounds__(256, 1) k_gqa_flash_tc_prefill_q8t_async(
    const float* __restrict__ q,
    const __half* __restrict__ cache_k, const __half* __restrict__ cache_v,
    float* __restrict__ out,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, float scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int Q_TILE = 8;
    constexpr int K_TILE = 32;
    constexpr int D_PAD  = 136;

    const int pos0 = *d_pos;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tig  = lane & 3;

    const int row_base = static_cast<int>(blockIdx.x) * Q_TILE;
    const int kv_h     = static_cast<int>(blockIdx.y);
    const int h_base   = kv_h * 16;
    const int row      = row_base + warp;
    const bool row_ok  = (row < T);

    uint32_t qa[8][4] = {};
    if (row_ok) {
        const float* q0_ptr = q + (static_cast<size_t>(row) * n_head + (h_base + g)) * head_dim;
        const float* q1_ptr = q + (static_cast<size_t>(row) * n_head + (h_base + g + 8)) * head_dim;
#pragma unroll
        for (int kc = 0; kc < 8; ++kc) {
            const int d0 = kc * 16 + tig * 2;
            const int d1 = d0 + 8;
            qa[kc][0] = pack_h2(q0_ptr[d0], q0_ptr[d0 + 1]);
            qa[kc][1] = pack_h2(q1_ptr[d0], q1_ptr[d0 + 1]);
            qa[kc][2] = pack_h2(q0_ptr[d1], q0_ptr[d1 + 1]);
            qa[kc][3] = pack_h2(q1_ptr[d1], q1_ptr[d1 + 1]);
        }
    }

    float o_acc[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;
    }
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f, l1 = 0.0f;

    const int q_pos    = pos0 + row;
    const int my_k_end = q_pos + 1;
    const int my_k_beg = (sw_win > 0 && my_k_end > sw_win) ? (my_k_end - sw_win) : 0;

    const int tile_k_end = pos0 + min(T - 1, row_base + (Q_TILE - 1)) + 1;
    const int min_q_pos  = pos0 + row_base + 1;
    const int tile_k_beg = (sw_win > 0 && min_q_pos > sw_win) ? (min_q_pos - sw_win) : 0;
    const int num_tiles  = (tile_k_end > tile_k_beg) ? ((tile_k_end - tile_k_beg + K_TILE - 1) / K_TILE) : 0;

    __shared__ __align__(16) __half s_k[2][K_TILE][D_PAD];
    __shared__ __align__(16) __half s_v[2][K_TILE][D_PAD];

    auto issue_kv_tile = [&](int stage, int kt0, int kt_len) {
        const int kv_mask = sw_pow2_mask(kv_cap);
#pragma unroll 1
        for (int idx = tid; idx < K_TILE * 16; idx += 256) {
            const int lt    = idx >> 4;
            const int lc    = idx & 15;
            const bool pred = (lt < kt_len);
            const int t_abs = kt0 + lt;
            const int slot  = sw_slot_fast(t_abs, kv_cap, kv_mask);
            const size_t kv_off = pred
                ? ((static_cast<size_t>(slot) * n_kv + kv_h) * head_dim + lc * 8)
                : 0u;
            cp_async_cg_16b(&s_k[stage][lt][lc * 8], cache_k + kv_off, pred);
            cp_async_cg_16b(&s_v[stage][lt][lc * 8], cache_v + kv_off, pred);
        }
        cp_async_commit();
    };

    if (num_tiles > 0) {
        issue_kv_tile(0, tile_k_beg, min(K_TILE, tile_k_end - tile_k_beg));
    }

    for (int t = 0; t < num_tiles; ++t) {
        const int cur    = t & 1;
        const int nxt    = cur ^ 1;
        const int kt0    = tile_k_beg + t * K_TILE;
        const int kt_len = min(K_TILE, tile_k_end - kt0);

        const bool has_nxt = (t + 1 < num_tiles);
        if (has_nxt) {
            const int kt0_nxt = kt0 + K_TILE;
            issue_kv_tile(nxt, kt0_nxt, min(K_TILE, tile_k_end - kt0_nxt));
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();

        if (row_ok) {
            float s_tile[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_tile[nt][0] = s_tile[nt][1] = s_tile[nt][2] = s_tile[nt][3] = 0.0f;
                const int kt_tok = nt * 8 + g;
                const bool kt_valid = (kt_tok < kt_len);
#pragma unroll
                for (int kc = 0; kc < 8; ++kc) {
                    const int d0 = kc * 16 + tig * 2;
                    const int d1 = d0 + 8;
                    const uint32_t b0 = kt_valid ? *reinterpret_cast<const uint32_t*>(&s_k[cur][kt_tok][d0]) : 0u;
                    const uint32_t b1 = kt_valid ? *reinterpret_cast<const uint32_t*>(&s_k[cur][kt_tok][d1]) : 0u;
                    mma_f16_m16n8k16(s_tile[nt], qa[kc][0], qa[kc][1], qa[kc][2], qa[kc][3], b0, b1);
                }
            }

            float tile_m0 = -1e30f, tile_m1 = -1e30f;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int t0_abs = kt0 + nt * 8 + tig * 2;
                const int t1_abs = t0_abs + 1;
                const bool ok0 = (nt * 8 + tig * 2 < kt_len) && (t0_abs >= my_k_beg) && (t0_abs < my_k_end);
                const bool ok1 = (nt * 8 + tig * 2 + 1 < kt_len) && (t1_abs >= my_k_beg) && (t1_abs < my_k_end);
                s_tile[nt][0] = ok0 ? (s_tile[nt][0] * scale) : -1e30f;
                s_tile[nt][1] = ok1 ? (s_tile[nt][1] * scale) : -1e30f;
                s_tile[nt][2] = ok0 ? (s_tile[nt][2] * scale) : -1e30f;
                s_tile[nt][3] = ok1 ? (s_tile[nt][3] * scale) : -1e30f;
                tile_m0 = fmaxf(tile_m0, fmaxf(s_tile[nt][0], s_tile[nt][1]));
                tile_m1 = fmaxf(tile_m1, fmaxf(s_tile[nt][2], s_tile[nt][3]));
            }
            tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffu, tile_m0, 1));
            tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffu, tile_m0, 2));
            tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffu, tile_m1, 1));
            tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffu, tile_m1, 2));

            const float m0_new = fmaxf(m0, tile_m0);
            const float m1_new = fmaxf(m1, tile_m1);
            const float alpha0 = (m0_new > -1e20f) ? expf(m0 - m0_new) : 0.0f;
            const float alpha1 = (m1_new > -1e20f) ? expf(m1 - m1_new) : 0.0f;

            float tile_l0 = 0.0f, tile_l1 = 0.0f;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_tile[nt][0] = (s_tile[nt][0] > -1e20f) ? expf(s_tile[nt][0] - m0_new) : 0.0f;
                s_tile[nt][1] = (s_tile[nt][1] > -1e20f) ? expf(s_tile[nt][1] - m0_new) : 0.0f;
                s_tile[nt][2] = (s_tile[nt][2] > -1e20f) ? expf(s_tile[nt][2] - m1_new) : 0.0f;
                s_tile[nt][3] = (s_tile[nt][3] > -1e20f) ? expf(s_tile[nt][3] - m1_new) : 0.0f;
                tile_l0 += s_tile[nt][0] + s_tile[nt][1];
                tile_l1 += s_tile[nt][2] + s_tile[nt][3];
            }
            tile_l0 += __shfl_xor_sync(0xffffffffu, tile_l0, 1);
            tile_l0 += __shfl_xor_sync(0xffffffffu, tile_l0, 2);
            tile_l1 += __shfl_xor_sync(0xffffffffu, tile_l1, 1);
            tile_l1 += __shfl_xor_sync(0xffffffffu, tile_l1, 2);

            l0 = l0 * alpha0 + tile_l0;
            l1 = l1 * alpha1 + tile_l1;
            m0 = m0_new;
            m1 = m1_new;

#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o_acc[dt][0] *= alpha0;
                o_acc[dt][1] *= alpha0;
                o_acc[dt][2] *= alpha1;
                o_acc[dt][3] *= alpha1;
            }

#pragma unroll
            for (int kc = 0; kc < 2; ++kc) {
                const int k_base = kc * 16;
                if (k_base >= kt_len) break;
                const uint32_t pa0 = pack_h2(s_tile[kc * 2 + 0][0], s_tile[kc * 2 + 0][1]);
                const uint32_t pa1 = pack_h2(s_tile[kc * 2 + 0][2], s_tile[kc * 2 + 0][3]);
                const uint32_t pa2 = pack_h2(s_tile[kc * 2 + 1][0], s_tile[kc * 2 + 1][1]);
                const uint32_t pa3 = pack_h2(s_tile[kc * 2 + 1][2], s_tile[kc * 2 + 1][3]);
                const int kv0 = k_base + tig * 2;
                const int kv1 = kv0 + 8;
                const bool ok_kv0 = (kv0 + 1 < kt_len);
                const bool ok_kv0_single = (kv0 < kt_len);
                const bool ok_kv1 = (kv1 + 1 < kt_len);
                const bool ok_kv1_single = (kv1 < kt_len);
                const __half zero_h = __float2half(0.0f);
#pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    const int d_col = dt * 8 + g;
                    const uint32_t b0 = ok_kv0
                        ? pack_h2_raw(s_v[cur][kv0][d_col], s_v[cur][kv0 + 1][d_col])
                        : (ok_kv0_single ? pack_h2_raw(s_v[cur][kv0][d_col], zero_h) : 0u);
                    const uint32_t b1 = ok_kv1
                        ? pack_h2_raw(s_v[cur][kv1][d_col], s_v[cur][kv1 + 1][d_col])
                        : (ok_kv1_single ? pack_h2_raw(s_v[cur][kv1][d_col], zero_h) : 0u);
                    mma_f16_m16n8k16(o_acc[dt], pa0, pa1, pa2, pa3, b0, b1);
                }
            }
        }
        __syncthreads();
    }

    if (row_ok) {
        const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        float* out0 = out + (static_cast<size_t>(row) * n_head + (h_base + g)) * head_dim;
        float* out1 = out + (static_cast<size_t>(row) * n_head + (h_base + g + 8)) * head_dim;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int d_col = dt * 8 + tig * 2;
            out0[d_col]     = o_acc[dt][0] * inv0;
            out0[d_col + 1] = o_acc[dt][1] * inv0;
            out1[d_col]     = o_acc[dt][2] * inv1;
            out1[d_col + 1] = o_acc[dt][3] * inv1;
        }
    }
#else
    (void)q; (void)cache_k; (void)cache_v; (void)out; (void)d_pos;
    (void)T; (void)n_head; (void)n_kv; (void)head_dim; (void)sw_win; (void)kv_cap; (void)scale;
#endif
}

// Opt-in cp.async prefill for block-32 Q5_0 (176 B/tok = 11*16) and Q4_0 (144 B/tok = 9*16) KV caches.
// Full-cell 16-B staging avoids 8-B misalignment on kv_h=1 (88 B for Q5_0, 72 B for Q4_0).
// Static SMEM/CTA: 39.0 KiB (Q5_0) / 35.0 KiB (Q4_0) -> fits default 48 KiB limit (2 CTAs/SM).
// Uses sw_pow2_mask/sw_slot_fast to support linear, power-of-2, and compact non-power-of-2 SWA rings.
template <bool IS_Q5>
__global__ void __launch_bounds__(256, 2) k_gqa_flash_tc_prefill_kvq_q8t_async(
    const float* __restrict__ q,
    const uint8_t* __restrict__ cache_k, const uint8_t* __restrict__ cache_v,
    float* __restrict__ out,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, float scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int Q_TILE     = 8;
    constexpr int K_TILE     = 32;
    constexpr int D_PAD      = 136;
    constexpr int BLK_BYTES  = IS_Q5 ? 22 : 18;
    constexpr int HEAD_BYTES = 4 * BLK_BYTES;           // 88 (Q5_0) or 72 (Q4_0)
    constexpr int CELL_BYTES = 2 * HEAD_BYTES;          // 176 (11*16) or 144 (9*16)
    constexpr int N16        = CELL_BYTES / 16;         // 11 (Q5_0) or 9 (Q4_0)

    const int pos0 = *d_pos;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tig  = lane & 3;

    const int row_base = static_cast<int>(blockIdx.x) * Q_TILE;
    const int kv_h     = static_cast<int>(blockIdx.y);
    const int h_base   = kv_h * 16;
    const int row      = row_base + warp;
    const bool row_ok  = (row < T);
    const int kv_mask  = sw_pow2_mask(kv_cap);

    uint32_t qa[8][4] = {};
    if (row_ok) {
        const float* q0_ptr = q + (static_cast<size_t>(row) * n_head + (h_base + g)) * head_dim;
        const float* q1_ptr = q + (static_cast<size_t>(row) * n_head + (h_base + g + 8)) * head_dim;
#pragma unroll
        for (int kc = 0; kc < 8; ++kc) {
            const int d0 = kc * 16 + tig * 2;
            const int d1 = d0 + 8;
            qa[kc][0] = pack_h2(q0_ptr[d0], q0_ptr[d0 + 1]);
            qa[kc][1] = pack_h2(q1_ptr[d0], q1_ptr[d0 + 1]);
            qa[kc][2] = pack_h2(q0_ptr[d1], q0_ptr[d1 + 1]);
            qa[kc][3] = pack_h2(q1_ptr[d1], q1_ptr[d1 + 1]);
        }
    }

    float o_acc[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;
    }
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f;

    const int q_pos      = pos0 + row;
    const int my_k_end   = q_pos + 1;
    const int my_k_beg   = (sw_win > 0 && my_k_end > sw_win) ? (my_k_end - sw_win) : 0;
    const int tile_k_end = pos0 + min(T - 1, row_base + (Q_TILE - 1)) + 1;
    const int min_q_pos  = pos0 + row_base + 1;
    const int tile_k_beg = (sw_win > 0 && min_q_pos > sw_win) ? (min_q_pos - sw_win) : 0;
    const int num_tiles  = (tile_k_end > tile_k_beg) ? ((tile_k_end - tile_k_beg + K_TILE - 1) / K_TILE) : 0;

    __shared__ __align__(16) uint8_t s_k_raw[2][K_TILE][CELL_BYTES];
    __shared__ __align__(16) uint8_t s_v_raw[2][K_TILE][CELL_BYTES];
    __shared__ __align__(16) __half  s_k[K_TILE][D_PAD];
    __shared__ __align__(16) __half  s_v[K_TILE][D_PAD];

    auto issue_kvq_raw = [&](int stage, int kt0, int kt_len) {
#pragma unroll
        for (int idx = tid; idx < K_TILE * N16; idx += 256) {
            const int lt  = idx / N16;
            const int c16 = idx - lt * N16;
            const bool pred = (lt < kt_len);
            const int slot = sw_slot_fast(kt0 + lt, kv_cap, kv_mask);
            const size_t off = pred ? (static_cast<size_t>(slot) * CELL_BYTES + static_cast<size_t>(c16 * 16)) : 0u;
            cp_async_cg_16b(&s_k_raw[stage][lt][c16 * 16], cache_k + off, pred);
            cp_async_cg_16b(&s_v_raw[stage][lt][c16 * 16], cache_v + off, pred);
        }
        cp_async_commit();
    };

    if (num_tiles > 0) {
        issue_kvq_raw(0, tile_k_beg, min(K_TILE, tile_k_end - tile_k_beg));
    }

    for (int t = 0; t < num_tiles; ++t) {
        const int cur    = t & 1;
        const int nxt    = cur ^ 1;
        const int kt0    = tile_k_beg + t * K_TILE;
        const int kt_len = min(K_TILE, tile_k_end - kt0);
        const bool has_nxt = (t + 1 < num_tiles);
        if (has_nxt) {
            const int kt0_nxt = kt0 + K_TILE;
            issue_kvq_raw(nxt, kt0_nxt, min(K_TILE, tile_k_end - kt0_nxt));
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();

        // Cooperative pre-dequant: 256 threads = 32 tokens x 4 blocks x 2 halves (16 elems/thread).
        {
            const int lt      = tid >> 3;        // 0..31
            const int blk     = (tid >> 1) & 3;  // 0..3
            const int hi_half = tid & 1;         // 0: elems 0..15 (low nib), 1: elems 16..31 (high nib)
            if (lt < kt_len) {
                const int blk_off = kv_h * HEAD_BYTES + blk * BLK_BYTES;
                const uint8_t* kb = &s_k_raw[cur][lt][blk_off];
                const uint8_t* vb = &s_v_raw[cur][lt][blk_off];
                const uint16_t kdu = static_cast<uint16_t>(kb[0]) | (static_cast<uint16_t>(kb[1]) << 8);
                const uint16_t vdu = static_cast<uint16_t>(vb[0]) | (static_cast<uint16_t>(vb[1]) << 8);
                const float kd = __half2float(__ushort_as_half(kdu));
                const float vd = __half2float(__ushort_as_half(vdu));
                uint32_t kqh = 0u, vqh = 0u;
                int qs_off = 2;
                if constexpr (IS_Q5) {
                    kqh = static_cast<uint32_t>(kb[2]) | (static_cast<uint32_t>(kb[3]) << 8) |
                          (static_cast<uint32_t>(kb[4]) << 16) | (static_cast<uint32_t>(kb[5]) << 24);
                    vqh = static_cast<uint32_t>(vb[2]) | (static_cast<uint32_t>(vb[3]) << 8) |
                          (static_cast<uint32_t>(vb[4]) << 16) | (static_cast<uint32_t>(vb[5]) << 24);
                    qs_off = 6;
                }
                const int d_out = blk * 32 + hi_half * 16;
                const int bit_shift = hi_half * 16;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const uint8_t kbyte = kb[qs_off + j];
                    const uint8_t vbyte = vb[qs_off + j];
                    const int knib = hi_half ? (kbyte >> 4) : (kbyte & 0x0F);
                    const int vnib = hi_half ? (vbyte >> 4) : (vbyte & 0x0F);
                    float kv, vv;
                    if constexpr (IS_Q5) {
                        const int khb = static_cast<int>((kqh >> (bit_shift + j)) & 1u) << 4;
                        const int vhb = static_cast<int>((vqh >> (bit_shift + j)) & 1u) << 4;
                        kv = static_cast<float>((knib | khb) - 16) * kd;
                        vv = static_cast<float>((vnib | vhb) - 16) * vd;
                    } else {
                        kv = static_cast<float>(knib - 8) * kd;
                        vv = static_cast<float>(vnib - 8) * vd;
                    }
                    kv = fminf(fmaxf(kv, -65504.0f), 65504.0f);
                    vv = fminf(fmaxf(vv, -65504.0f), 65504.0f);
                    s_k[lt][d_out + j] = __float2half_rn(kv);
                    s_v[lt][d_out + j] = __float2half_rn(vv);
                }
            }
        }
        __syncthreads();

        if (row_ok) {
            float s_tile[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_tile[nt][0] = s_tile[nt][1] = s_tile[nt][2] = s_tile[nt][3] = 0.0f;
                const int kt_tok = nt * 8 + g;
                const bool kt_valid = (kt_tok < kt_len);
#pragma unroll
                for (int kc = 0; kc < 8; ++kc) {
                    const int d0 = kc * 16 + tig * 2;
                    const int d1 = d0 + 8;
                    const uint32_t b0 = kt_valid ? *reinterpret_cast<const uint32_t*>(&s_k[kt_tok][d0]) : 0u;
                    const uint32_t b1 = kt_valid ? *reinterpret_cast<const uint32_t*>(&s_k[kt_tok][d1]) : 0u;
                    mma_f16_m16n8k16(s_tile[nt], qa[kc][0], qa[kc][1], qa[kc][2], qa[kc][3], b0, b1);
                }
            }
            float tile_m0 = -1e30f, tile_m1 = -1e30f;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int t0_abs = kt0 + nt * 8 + tig * 2;
                const int t1_abs = t0_abs + 1;
                const bool ok0 = (nt * 8 + tig * 2 < kt_len) && (t0_abs >= my_k_beg) && (t0_abs < my_k_end);
                const bool ok1 = (nt * 8 + tig * 2 + 1 < kt_len) && (t1_abs >= my_k_beg) && (t1_abs < my_k_end);
                s_tile[nt][0] = ok0 ? (s_tile[nt][0] * scale) : -1e30f;
                s_tile[nt][1] = ok1 ? (s_tile[nt][1] * scale) : -1e30f;
                s_tile[nt][2] = ok0 ? (s_tile[nt][2] * scale) : -1e30f;
                s_tile[nt][3] = ok1 ? (s_tile[nt][3] * scale) : -1e30f;
                tile_m0 = fmaxf(tile_m0, fmaxf(s_tile[nt][0], s_tile[nt][1]));
                tile_m1 = fmaxf(tile_m1, fmaxf(s_tile[nt][2], s_tile[nt][3]));
            }
            tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffu, tile_m0, 1));
            tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffu, tile_m0, 2));
            tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffu, tile_m1, 1));
            tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffu, tile_m1, 2));
            const float m0_new = fmaxf(m0, tile_m0);
            const float m1_new = fmaxf(m1, tile_m1);
            const float alpha0 = (m0_new > -1e20f) ? expf(m0 - m0_new) : 0.0f;
            const float alpha1 = (m1_new > -1e20f) ? expf(m1 - m1_new) : 0.0f;
            float tile_l0 = 0.0f, tile_l1 = 0.0f;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_tile[nt][0] = (s_tile[nt][0] > -1e20f) ? expf(s_tile[nt][0] - m0_new) : 0.0f;
                s_tile[nt][1] = (s_tile[nt][1] > -1e20f) ? expf(s_tile[nt][1] - m0_new) : 0.0f;
                s_tile[nt][2] = (s_tile[nt][2] > -1e20f) ? expf(s_tile[nt][2] - m1_new) : 0.0f;
                s_tile[nt][3] = (s_tile[nt][3] > -1e20f) ? expf(s_tile[nt][3] - m1_new) : 0.0f;
                tile_l0 += s_tile[nt][0] + s_tile[nt][1];
                tile_l1 += s_tile[nt][2] + s_tile[nt][3];
            }
            tile_l0 += __shfl_xor_sync(0xffffffffu, tile_l0, 1);
            tile_l0 += __shfl_xor_sync(0xffffffffu, tile_l0, 2);
            tile_l1 += __shfl_xor_sync(0xffffffffu, tile_l1, 1);
            tile_l1 += __shfl_xor_sync(0xffffffffu, tile_l1, 2);
            l0 = l0 * alpha0 + tile_l0; l1 = l1 * alpha1 + tile_l1;
            m0 = m0_new; m1 = m1_new;
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o_acc[dt][0] *= alpha0; o_acc[dt][1] *= alpha0;
                o_acc[dt][2] *= alpha1; o_acc[dt][3] *= alpha1;
            }
#pragma unroll
            for (int kc = 0; kc < 2; ++kc) {
                const int k_base = kc * 16;
                if (k_base >= kt_len) break;
                const uint32_t pa0 = pack_h2(s_tile[kc * 2 + 0][0], s_tile[kc * 2 + 0][1]);
                const uint32_t pa1 = pack_h2(s_tile[kc * 2 + 0][2], s_tile[kc * 2 + 0][3]);
                const uint32_t pa2 = pack_h2(s_tile[kc * 2 + 1][0], s_tile[kc * 2 + 1][1]);
                const uint32_t pa3 = pack_h2(s_tile[kc * 2 + 1][2], s_tile[kc * 2 + 1][3]);
                const int kv0 = k_base + tig * 2;
                const int kv1 = kv0 + 8;
                const bool ok_kv0 = (kv0 + 1 < kt_len), ok_kv0_s = (kv0 < kt_len);
                const bool ok_kv1 = (kv1 + 1 < kt_len), ok_kv1_s = (kv1 < kt_len);
                const __half zero_h = __float2half(0.0f);
#pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    const int d_col = dt * 8 + g;
                    const uint32_t b0 = ok_kv0 ? pack_h2_raw(s_v[kv0][d_col], s_v[kv0 + 1][d_col])
                                               : (ok_kv0_s ? pack_h2_raw(s_v[kv0][d_col], zero_h) : 0u);
                    const uint32_t b1 = ok_kv1 ? pack_h2_raw(s_v[kv1][d_col], s_v[kv1 + 1][d_col])
                                               : (ok_kv1_s ? pack_h2_raw(s_v[kv1][d_col], zero_h) : 0u);
                    mma_f16_m16n8k16(o_acc[dt], pa0, pa1, pa2, pa3, b0, b1);
                }
            }
        }
        __syncthreads();
    }

    if (row_ok) {
        const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        float* out0 = out + (static_cast<size_t>(row) * n_head + (h_base + g)) * head_dim;
        float* out1 = out + (static_cast<size_t>(row) * n_head + (h_base + g + 8)) * head_dim;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int d_col = dt * 8 + tig * 2;
            out0[d_col]     = o_acc[dt][0] * inv0;
            out0[d_col + 1] = o_acc[dt][1] * inv0;
            out1[d_col]     = o_acc[dt][2] * inv1;
            out1[d_col + 1] = o_acc[dt][3] * inv1;
        }
    }
#else
    (void)q; (void)cache_k; (void)cache_v; (void)out; (void)d_pos;
    (void)T; (void)n_head; (void)n_kv; (void)head_dim; (void)sw_win; (void)kv_cap; (void)scale;
#endif
}

// Opt-in Tensor Core Split-KV GQA-16 verify attention (Stage 1) for block-32 Q5_0 (176 B/tok = 11*16)
// and Q4_0 (144 B/tok = 9*16) KV caches (n_kv=2, head_dim=128).
// Double-buffered 16-B cp.async full-cell staging + cooperative 256-thread pre-dequant to FP16 SMEM.
// Static SMEM/CTA: 39.0 KiB (Q5_0) / 35.0 KiB (Q4_0) -> fits default 48 KiB.
// Output layout matches k_gqa_split_reduce, k_gqa_attention_q8_split_s2, and k_gqa_attention_split_s2_gate_q8_1.
// Uses sw_pow2_mask/sw_slot_fast to support linear, power-of-2, and compact non-power-of-2 SWA rings.
template <bool IS_Q5, int Q_TILE = 8, bool FAST_EX2 = false>
__global__ void __launch_bounds__(256) k_gqa_attention_kvq_tc_split_s1(
    const float* __restrict__ q,
    const uint8_t* __restrict__ cache_k, const uint8_t* __restrict__ cache_v,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, bool causal, float scale, int num_splits) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    static_assert(Q_TILE == 8, "Only Q_TILE=8 is instantiated");
    constexpr int K_TILE     = 32;
    constexpr int D_PAD      = 136;
    constexpr int BLK_BYTES  = IS_Q5 ? 22 : 18;
    constexpr int HEAD_BYTES = 4 * BLK_BYTES;           // 88 (Q5_0) or 72 (Q4_0)
    constexpr int CELL_BYTES = 2 * HEAD_BYTES;          // 176 (11*16) or 144 (9*16)
    constexpr int N16        = CELL_BYTES / 16;         // 11 (Q5_0) or 9 (Q4_0)
    constexpr float kLog2e   = 1.4426950408889634074f;
    constexpr float kLn2     = 0.6931471805599453094f;
    const float scale2 = scale * kLog2e;

    const int pos0   = *d_pos;
    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int g      = lane >> 2;
    const int tig    = lane & 3;
    const int kv_h   = static_cast<int>(blockIdx.x);
    const int row0   = static_cast<int>(blockIdx.y) * Q_TILE;
    const int sp     = static_cast<int>(blockIdx.z);
    const int h_base = kv_h * 16;
    const int row    = row0 + warp;
    const bool row_ok = (row < T);
    const int tile_r = min(Q_TILE, T - row0);
    const int kv_mask = sw_pow2_mask(kv_cap);

    const int min_end_p  = causal ? (pos0 + row0 + 1) : pos0;
    const int max_end_p  = causal ? (pos0 + row0 + tile_r) : pos0;
    const int min_p0     = (sw_win > 0 && min_end_p > sw_win) ? (min_end_p - sw_win) : 0;
    const int n_pos_tile = max(0, max_end_p - min_p0);
    const int chunk_sz   = (n_pos_tile + num_splits - 1) / num_splits;
    const int sp_start   = sp * chunk_sz;
    const int sp_end     = min(sp_start + chunk_sz, n_pos_tile);

    if (sp_start >= sp_end) {
        if (row_ok && tig == 0) {
            const size_t ml0 = (static_cast<size_t>(row) * n_head + (h_base + g)) * num_splits + sp;
            const size_t ml1 = (static_cast<size_t>(row) * n_head + (h_base + g + 8)) * num_splits + sp;
            part_m[ml0] = -INFINITY; part_l[ml0] = 0.0f;
            part_m[ml1] = -INFINITY; part_l[ml1] = 0.0f;
        }
        return;
    }

    uint32_t qa[8][4] = {};
    if (row_ok) {
        const float* q0_ptr = q + (static_cast<size_t>(row) * n_head + (h_base + g)) * head_dim;
        const float* q1_ptr = q + (static_cast<size_t>(row) * n_head + (h_base + g + 8)) * head_dim;
#pragma unroll
        for (int kc = 0; kc < 8; ++kc) {
            const int d0 = kc * 16 + tig * 2;
            const int d1 = d0 + 8;
            qa[kc][0] = pack_h2(q0_ptr[d0], q0_ptr[d0 + 1]);
            qa[kc][1] = pack_h2(q1_ptr[d0], q1_ptr[d0 + 1]);
            qa[kc][2] = pack_h2(q0_ptr[d1], q0_ptr[d1 + 1]);
            qa[kc][3] = pack_h2(q1_ptr[d1], q1_ptr[d1 + 1]);
        }
    }

    float o_acc[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;
    }
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;

    const int my_k_end = causal ? (pos0 + row + 1) : pos0;
    const int my_k_beg = (sw_win > 0 && my_k_end > sw_win) ? (my_k_end - sw_win) : 0;
    const int sp_k_beg = min_p0 + sp_start;
    const int sp_k_end = min_p0 + sp_end;
    const int num_tiles = (sp_k_end - sp_k_beg + K_TILE - 1) / K_TILE;

    __shared__ __align__(16) uint8_t s_k_raw[2][K_TILE][CELL_BYTES];
    __shared__ __align__(16) uint8_t s_v_raw[2][K_TILE][CELL_BYTES];
    __shared__ __align__(16) __half  s_k[K_TILE][D_PAD];
    __shared__ __align__(16) __half  s_v[K_TILE][D_PAD];

    auto issue_kvq_raw = [&](int stage, int kt0, int kt_len) {
#pragma unroll
        for (int idx = tid; idx < K_TILE * N16; idx += 256) {
            const int lt  = idx / N16;
            const int c16 = idx - lt * N16;
            const bool pred = (lt < kt_len);
            const int slot = sw_slot_fast(kt0 + lt, kv_cap, kv_mask);
            const size_t off = pred ? (static_cast<size_t>(slot) * CELL_BYTES + static_cast<size_t>(c16 * 16)) : 0u;
            cp_async_cg_16b(&s_k_raw[stage][lt][c16 * 16], cache_k + off, pred);
            cp_async_cg_16b(&s_v_raw[stage][lt][c16 * 16], cache_v + off, pred);
        }
        cp_async_commit();
    };

    issue_kvq_raw(0, sp_k_beg, min(K_TILE, sp_k_end - sp_k_beg));

    for (int t = 0; t < num_tiles; ++t) {
        const int cur = t & 1;
        const int nxt = cur ^ 1;
        const int kt0 = sp_k_beg + t * K_TILE;
        const int kt_len = min(K_TILE, sp_k_end - kt0);
        if (t + 1 < num_tiles) {
            const int kt0_nxt = kt0 + K_TILE;
            issue_kvq_raw(nxt, kt0_nxt, min(K_TILE, sp_k_end - kt0_nxt));
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();

        // Cooperative pre-dequant: 256 threads = 32 tokens x 4 blocks x 2 halves (16 elems/thread).
        {
            const int lt      = tid >> 3;        // 0..31
            const int blk     = (tid >> 1) & 3;  // 0..3
            const int hi_half = tid & 1;         // 0: elems 0..15 (low nib), 1: elems 16..31 (high nib)
            if (lt < kt_len) {
                const int blk_off = kv_h * HEAD_BYTES + blk * BLK_BYTES;
                const uint8_t* kb = &s_k_raw[cur][lt][blk_off];
                const uint8_t* vb = &s_v_raw[cur][lt][blk_off];
                const uint16_t kdu = static_cast<uint16_t>(kb[0]) | (static_cast<uint16_t>(kb[1]) << 8);
                const uint16_t vdu = static_cast<uint16_t>(vb[0]) | (static_cast<uint16_t>(vb[1]) << 8);
                const float kd = __half2float(__ushort_as_half(kdu));
                const float vd = __half2float(__ushort_as_half(vdu));
                uint32_t kqh = 0u, vqh = 0u;
                int qs_off = 2;
                if constexpr (IS_Q5) {
                    kqh = static_cast<uint32_t>(kb[2]) | (static_cast<uint32_t>(kb[3]) << 8) |
                          (static_cast<uint32_t>(kb[4]) << 16) | (static_cast<uint32_t>(kb[5]) << 24);
                    vqh = static_cast<uint32_t>(vb[2]) | (static_cast<uint32_t>(vb[3]) << 8) |
                          (static_cast<uint32_t>(vb[4]) << 16) | (static_cast<uint32_t>(vb[5]) << 24);
                    qs_off = 6;
                }
                const int d_out = blk * 32 + hi_half * 16;
                const int bit_shift = hi_half * 16;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const uint8_t kbyte = kb[qs_off + j];
                    const uint8_t vbyte = vb[qs_off + j];
                    const int knib = hi_half ? (kbyte >> 4) : (kbyte & 0x0F);
                    const int vnib = hi_half ? (vbyte >> 4) : (vbyte & 0x0F);
                    float kv, vv;
                    if constexpr (IS_Q5) {
                        const int khb = static_cast<int>((kqh >> (bit_shift + j)) & 1u) << 4;
                        const int vhb = static_cast<int>((vqh >> (bit_shift + j)) & 1u) << 4;
                        kv = static_cast<float>((knib | khb) - 16) * kd;
                        vv = static_cast<float>((vnib | vhb) - 16) * vd;
                    } else {
                        kv = static_cast<float>(knib - 8) * kd;
                        vv = static_cast<float>(vnib - 8) * vd;
                    }
                    kv = fminf(fmaxf(kv, -65504.0f), 65504.0f);
                    vv = fminf(fmaxf(vv, -65504.0f), 65504.0f);
                    s_k[lt][d_out + j] = __float2half_rn(kv);
                    s_v[lt][d_out + j] = __float2half_rn(vv);
                }
            }
        }
        __syncthreads();

        if (row_ok && kt0 < my_k_end && (kt0 + kt_len) > my_k_beg) {
            float s_tile[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_tile[nt][0] = s_tile[nt][1] = s_tile[nt][2] = s_tile[nt][3] = 0.0f;
                const int kt_tok = nt * 8 + g;
                const bool kt_valid = (kt_tok < kt_len);
#pragma unroll
                for (int kc = 0; kc < 8; ++kc) {
                    const int d0 = kc * 16 + tig * 2;
                    const int d1 = d0 + 8;
                    const uint32_t b0 = kt_valid ? *reinterpret_cast<const uint32_t*>(&s_k[kt_tok][d0]) : 0u;
                    const uint32_t b1 = kt_valid ? *reinterpret_cast<const uint32_t*>(&s_k[kt_tok][d1]) : 0u;
                    mma_f16_m16n8k16(s_tile[nt], qa[kc][0], qa[kc][1], qa[kc][2], qa[kc][3], b0, b1);
                }
            }

            float tile_m0 = -INFINITY, tile_m1 = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int c0 = nt * 8 + tig * 2;
                const int t0_abs = kt0 + c0;
                const int t1_abs = t0_abs + 1;
                const bool ok0 = (c0 < kt_len) && (t0_abs >= my_k_beg) && (t0_abs < my_k_end);
                const bool ok1 = (c0 + 1 < kt_len) && (t1_abs >= my_k_beg) && (t1_abs < my_k_end);
                s_tile[nt][0] = ok0 ? (s_tile[nt][0] * scale2) : -INFINITY;
                s_tile[nt][1] = ok1 ? (s_tile[nt][1] * scale2) : -INFINITY;
                s_tile[nt][2] = ok0 ? (s_tile[nt][2] * scale2) : -INFINITY;
                s_tile[nt][3] = ok1 ? (s_tile[nt][3] * scale2) : -INFINITY;
                tile_m0 = fmaxf(tile_m0, fmaxf(s_tile[nt][0], s_tile[nt][1]));
                tile_m1 = fmaxf(tile_m1, fmaxf(s_tile[nt][2], s_tile[nt][3]));
            }
            tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffu, tile_m0, 1));
            tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffu, tile_m0, 2));
            tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffu, tile_m1, 1));
            tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffu, tile_m1, 2));

            const float m0_new = fmaxf(m0, tile_m0);
            const float m1_new = fmaxf(m1, tile_m1);
            const float alpha0 = (m0 > -INFINITY && m0_new > -INFINITY) ? attn_exp2(m0 - m0_new, FAST_EX2) : 0.0f;
            const float alpha1 = (m1 > -INFINITY && m1_new > -INFINITY) ? attn_exp2(m1 - m1_new, FAST_EX2) : 0.0f;

            float tile_l0 = 0.0f, tile_l1 = 0.0f;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_tile[nt][0] = (s_tile[nt][0] > -INFINITY) ? attn_exp2(s_tile[nt][0] - m0_new, FAST_EX2) : 0.0f;
                s_tile[nt][1] = (s_tile[nt][1] > -INFINITY) ? attn_exp2(s_tile[nt][1] - m0_new, FAST_EX2) : 0.0f;
                s_tile[nt][2] = (s_tile[nt][2] > -INFINITY) ? attn_exp2(s_tile[nt][2] - m1_new, FAST_EX2) : 0.0f;
                s_tile[nt][3] = (s_tile[nt][3] > -INFINITY) ? attn_exp2(s_tile[nt][3] - m1_new, FAST_EX2) : 0.0f;
                tile_l0 += s_tile[nt][0] + s_tile[nt][1];
                tile_l1 += s_tile[nt][2] + s_tile[nt][3];
            }
            tile_l0 += __shfl_xor_sync(0xffffffffu, tile_l0, 1);
            tile_l0 += __shfl_xor_sync(0xffffffffu, tile_l0, 2);
            tile_l1 += __shfl_xor_sync(0xffffffffu, tile_l1, 1);
            tile_l1 += __shfl_xor_sync(0xffffffffu, tile_l1, 2);

            l0 = l0 * alpha0 + tile_l0;
            l1 = l1 * alpha1 + tile_l1;
            m0 = m0_new;
            m1 = m1_new;

#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o_acc[dt][0] *= alpha0; o_acc[dt][1] *= alpha0;
                o_acc[dt][2] *= alpha1; o_acc[dt][3] *= alpha1;
            }
#pragma unroll
            for (int kc = 0; kc < 2; ++kc) {
                const int k_base = kc * 16;
                if (k_base >= kt_len) break;
                const uint32_t pa0 = pack_h2(s_tile[kc * 2 + 0][0], s_tile[kc * 2 + 0][1]);
                const uint32_t pa1 = pack_h2(s_tile[kc * 2 + 0][2], s_tile[kc * 2 + 0][3]);
                const uint32_t pa2 = pack_h2(s_tile[kc * 2 + 1][0], s_tile[kc * 2 + 1][1]);
                const uint32_t pa3 = pack_h2(s_tile[kc * 2 + 1][2], s_tile[kc * 2 + 1][3]);
                const int kv0 = k_base + tig * 2;
                const int kv1 = kv0 + 8;
                const bool ok_kv0 = (kv0 + 1 < kt_len), ok_kv0_s = (kv0 < kt_len);
                const bool ok_kv1 = (kv1 + 1 < kt_len), ok_kv1_s = (kv1 < kt_len);
                const __half zero_h = __float2half(0.0f);
#pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    const int d_col = dt * 8 + g;
                    const uint32_t b0 = ok_kv0 ? pack_h2_raw(s_v[kv0][d_col], s_v[kv0 + 1][d_col])
                                               : (ok_kv0_s ? pack_h2_raw(s_v[kv0][d_col], zero_h) : 0u);
                    const uint32_t b1 = ok_kv1 ? pack_h2_raw(s_v[kv1][d_col], s_v[kv1 + 1][d_col])
                                               : (ok_kv1_s ? pack_h2_raw(s_v[kv1][d_col], zero_h) : 0u);
                    mma_f16_m16n8k16(o_acc[dt], pa0, pa1, pa2, pa3, b0, b1);
                }
            }
        }
        __syncthreads();
    }

    if (row_ok) {
        const size_t ml0 = (static_cast<size_t>(row) * n_head + (h_base + g)) * num_splits + sp;
        const size_t ml1 = (static_cast<size_t>(row) * n_head + (h_base + g + 8)) * num_splits + sp;
        if (tig == 0) {
            part_m[ml0] = (m0 > -INFINITY) ? (m0 * kLn2) : -INFINITY;
            part_l[ml0] = l0;
            part_m[ml1] = (m1 > -INFINITY) ? (m1 * kLn2) : -INFINITY;
            part_l[ml1] = l1;
        }
        float* o0 = part_o + ml0 * 128;
        float* o1 = part_o + ml1 * 128;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int d_col = dt * 8 + tig * 2;
            *reinterpret_cast<float2*>(o0 + d_col) = make_float2(o_acc[dt][0], o_acc[dt][1]);
            *reinterpret_cast<float2*>(o1 + d_col) = make_float2(o_acc[dt][2], o_acc[dt][3]);
        }
    }
#else
    (void)q; (void)cache_k; (void)cache_v; (void)part_o; (void)part_m; (void)part_l;
    (void)d_pos; (void)T; (void)n_head; (void)n_kv; (void)head_dim; (void)sw_win;
    (void)kv_cap; (void)causal; (void)scale; (void)num_splits;
#endif
}

// ---- Asymmetric Peer Direct Hardware Signaling (ISO from RubenTorney/Strata#2) ----
__global__ void k_peer_copy_and_signal(const float* __restrict__ src,
                                       float* __restrict__ dst_mapped,
                                       int n_floats,
                                       int* __restrict__ d_blocks_finished,
                                       uint32_t* __restrict__ d_flag_dev,
                                       uint32_t val) {
    const int n4 = n_floats >> 2;
    const float4* src4 = reinterpret_cast<const float4*>(src);
    float4* dst4 = reinterpret_cast<float4*>(dst_mapped);
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int i = tid; i < n4; i += stride) {
        dst4[i] = src4[i];
    }
    for (int i = (n4 << 2) + tid; i < n_floats; i += stride) {
        dst_mapped[i] = src[i];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        const int prev = atomicAdd(d_blocks_finished, 1);
        if (prev == static_cast<int>(gridDim.x) - 1) {
            *d_blocks_finished = 0;
            __threadfence_system();
            *d_flag_dev = val;
            __threadfence_system();
        }
    }
}

__global__ void k_wait_flag_ge(const volatile uint32_t* d_flag_dev, uint32_t want_val) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        while (*d_flag_dev < want_val) {
            // Hardware PCIe spin-poll until peer finishes copy + threadfence_system
        }
        __threadfence_system();
    }
}

// Sparse repeat / frequency / presence penalty update matching strata::qwen35::apply_penalties.
// Each (row, tok_id) pair in a single launch must be unique.
__global__ void k_apply_penalties_sparse(float* __restrict__ logits, int vocab,
                                         const int32_t* __restrict__ rows,
                                         const int32_t* __restrict__ tok_ids,
                                         const int32_t* __restrict__ counts,
                                         int n_entries,
                                         float repeat, float freq, float present) {
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    if (idx >= n_entries) return;
    const int id = tok_ids[idx];
    const int c = counts[idx];
    if (id < 0 || id >= vocab || c <= 0) return;
    const int row = rows[idx];
    float& v = logits[static_cast<size_t>(row) * vocab + id];
    if (repeat != 1.0f) v = (v > 0.0f) ? (v / repeat) : (v * repeat);
    v -= static_cast<float>(c) * freq + present;
}

// Opt-in batched per-row sparse penalty update: eliminates inter-row host syncs while keeping
// the exact same arithmetic per (row, tok_id, count) entry as k_apply_penalties_sparse.
__global__ void k_apply_penalties_sparse_per_row(float* __restrict__ logits, int vocab,
                                                 const int32_t* __restrict__ rows,
                                                 const int32_t* __restrict__ tok_ids,
                                                 const int32_t* __restrict__ counts,
                                                 int n_entries,
                                                 const float* __restrict__ row_repeat,
                                                 const float* __restrict__ row_freq,
                                                 const float* __restrict__ row_present) {
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    if (idx >= n_entries) return;
    const int id = tok_ids[idx];
    const int c = counts[idx];
    if (id < 0 || id >= vocab || c <= 0) return;
    const int row = rows[idx];
    const float repeat = row_repeat[row];
    const float freq = row_freq[row];
    const float present = row_present[row];
    float& v = logits[static_cast<size_t>(row) * vocab + id];
    if (repeat != 1.0f) v = (v > 0.0f) ? (v / repeat) : (v * repeat);
    v -= static_cast<float>(c) * freq + present;
}

// ============================================================================
// Speed-Up Fused Kernels (Stacked-KV Writer, Fused Logits Epilogue,
// Fused DFlash-2 Pre-Layer, Batched Paged-KV GQA-16 Decode C1..C64)
// ============================================================================

// 1. Fused QK-Norm + Local-Only RoPE + KV Cache Writer from Stacked [T, 2*n_kv*head_dim] K+V Output.
// Reads Q [T, n_head*head_dim] (in-place, nullable) and stacked KV [T, 2*n_kv*head_dim]
// (K = [0 .. n_kv*head_dim-1], V = [n_kv*head_dim .. 2*n_kv*head_dim-1]), applies q_norm + k_norm +
// conditional interleaved/split RoPE (is_local), and writes directly into FP16 / Q8_0 / Q5_0 / Q4_0 / Q4_1 / NVFP4.
// Supports both single-request linear/compact-ring (PAGED=false) and batched paged/per-slot-ring (PAGED=true).
// Grid: ((q ? n_head : 0) + n_kv, T), Block: 64 threads (head_dim=128).
template <KvCacheFmt FMT, bool PAGED>
__global__ void __launch_bounds__(64) k_qk_norm_rope_kv_stacked(
    float* __restrict__ q,
    const float* __restrict__ kv_stacked,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    void* __restrict__ cache_k,
    void* __restrict__ cache_v,
    const int* __restrict__ d_pos,            // single-request pos0 (when PAGED=false)
    const int* __restrict__ d_slot_ids,       // [B] slot IDs (when PAGED=true)
    const int* __restrict__ d_slot_pos,       // [B] absolute positions (when PAGED=true)
    const int* __restrict__ d_page_tables,    // [max_slots, max_pages_per_slot] (when PAGED=true && ring_cap<=0)
    int max_pages_per_slot,
    int page_size,
    int n_head, int n_kv, int head_dim,
    float eps, float rope_base, bool is_local, int ring_cap,
    bool interleaved_rope = true, int hm_cap = 0,
    const int32_t* __restrict__ d_tree_depth = nullptr) {
    const int h = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const bool is_q = (q != nullptr && h < n_head);
    const int kv_h = (q != nullptr) ? (h - n_head) : h;

    int abs_pos = 0;
    int slot_id = 0;
    if constexpr (PAGED) {
        slot_id = d_slot_ids[row];
        abs_pos = d_slot_pos[row];
        if (slot_id < 0 || abs_pos < 0) return;
    } else {
        abs_pos = (*d_pos) + row;
    }

    const int half_d = head_dim >> 1;
    const int i0 = interleaved_rope ? (2 * tid) : tid;
    const int i1 = interleaved_rope ? (2 * tid + 1) : (tid + half_d);
    const size_t kv_row_stride = static_cast<size_t>(2 * n_kv) * head_dim;

    float x0, x1;
    if (is_q) {
        float* qr = q + (static_cast<size_t>(row) * n_head + h) * head_dim;
        x0 = qr[i0];
        x1 = qr[i1];
    } else {
        const float* kr = kv_stacked + static_cast<size_t>(row) * kv_row_stride + static_cast<size_t>(kv_h) * head_dim;
        x0 = kr[i0];
        x1 = kr[i1];
    }

    float sq = x0 * x0 + x1 * x1;
    __shared__ float warp_sq[2];
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d);
    if (lane == 0) warp_sq[warp] = sq;
    __syncthreads();
    if (tid == 0) warp_sq[0] = rsqrtf((warp_sq[0] + warp_sq[1]) / static_cast<float>(head_dim) + eps);
    __syncthreads();
    const float inv = warp_sq[0];

    const float* nw = is_q ? q_norm : k_norm;
    x0 = x0 * inv * nw[i0];
    x1 = x1 * inv * nw[i1];

    if (is_local) {
        const float freq = rope_inv_freq(tid, head_dim, rope_base);
        float sn, cs;
        const int rope_pos = (!PAGED && d_tree_depth) ? ((*d_pos) + d_tree_depth[row]) : abs_pos;
        rope_sincos(rope_pos, freq, sn, cs);
        const float rx0 = x0 * cs - x1 * sn;
        const float rx1 = x0 * sn + x1 * cs;
        x0 = rx0;
        x1 = rx1;
    }

    if (is_q) {
        float* qr = q + (static_cast<size_t>(row) * n_head + h) * head_dim;
        qr[i0] = x0;
        qr[i1] = x1;
        return;
    }

    size_t phys_slot = 0;
    if constexpr (PAGED) {
        if (ring_cap > 0) {
            const int rslot = sw_slot_fast(abs_pos, ring_cap, sw_pow2_mask(ring_cap));
            phys_slot = static_cast<size_t>(slot_id) * static_cast<size_t>(ring_cap) + static_cast<size_t>(rslot);
        } else {
            const int page_idx = (page_size == 64) ? (abs_pos >> 6) : (abs_pos / page_size);
            const int page_off = (page_size == 64) ? (abs_pos & 63) : (abs_pos - page_idx * page_size);
            const int phys_page = d_page_tables[static_cast<size_t>(slot_id) * max_pages_per_slot + page_idx];
            if (phys_page < 0) return;
            phys_slot = static_cast<size_t>(phys_page) * static_cast<size_t>(page_size) + static_cast<size_t>(page_off);
        }
    } else {
        phys_slot = static_cast<size_t>(sw_slot_fast(abs_pos, ring_cap, sw_pow2_mask(ring_cap)));
    }

    const float* vr = kv_stacked + static_cast<size_t>(row) * kv_row_stride +
                      static_cast<size_t>(n_kv + kv_h) * head_dim;

    if constexpr (FMT == KvCacheFmt::Fp16) {
        __half* ck = static_cast<__half*>(cache_k);
        __half* cv = static_cast<__half*>(cache_v);
        const size_t dst_off = (!PAGED && hm_cap > 0)
            ? (static_cast<size_t>(kv_h) * static_cast<size_t>(hm_cap) + phys_slot) * head_dim
            : (phys_slot * static_cast<size_t>(n_kv) + static_cast<size_t>(kv_h)) * head_dim;
        ck[dst_off + i0] = __float2half_rn(x0);
        ck[dst_off + i1] = __float2half_rn(x1);
        cv[dst_off + i0] = __float2half_rn(vr[i0]);
        cv[dst_off + i1] = __float2half_rn(vr[i1]);
    } else {
        __shared__ float s_kbuf[128];
        __shared__ float s_vbuf[128];
        s_kbuf[i0] = x0; s_kbuf[i1] = x1;
        s_vbuf[i0] = vr[i0]; s_vbuf[i1] = vr[i1];
        __syncthreads();

        if constexpr (FMT == KvCacheFmt::Q8_0) {
            const int nv = n_kv * head_dim;
            const int stride = kv8_stride(n_kv, head_dim);
            int8_t* kcell = static_cast<int8_t*>(cache_k) + phys_slot * stride;
            int8_t* vcell = static_cast<int8_t*>(cache_v) + phys_slot * stride;
            const int base = kv_h * head_dim;
            const int grp = tid >> 4;
            const int gl = tid & 15;
            const int k0 = grp * 32 + gl * 2;
            const int k1 = k0 + 1;
            const float kx0 = s_kbuf[k0], kx1 = s_kbuf[k1];
            const float vx0 = s_vbuf[k0], vx1 = s_vbuf[k1];
            float ak = fmaxf(fabsf(kx0), fabsf(kx1));
            float av = fmaxf(fabsf(vx0), fabsf(vx1));
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                ak = fmaxf(ak, __shfl_xor_sync(0xffffffffu, ak, o));
                av = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, o));
            }
            const float dk = fmaxf(ak, 1e-8f) / 127.0f;
            const float dv = fmaxf(av, 1e-8f) / 127.0f;
            const float idk = 1.0f / dk;
            const float idv = 1.0f / dv;
            kcell[base + k0] = static_cast<int8_t>(lrintf(kx0 * idk));
            kcell[base + k1] = static_cast<int8_t>(lrintf(kx1 * idk));
            vcell[base + k0] = static_cast<int8_t>(lrintf(vx0 * idv));
            vcell[base + k1] = static_cast<int8_t>(lrintf(vx1 * idv));
            if (gl == 0) {
                const int g_abs = (base >> 5) + grp;
                reinterpret_cast<__half*>(kcell + nv)[g_abs] = __float2half_rn(dk);
                reinterpret_cast<__half*>(vcell + nv)[g_abs] = __float2half_rn(dv);
            }
        } else if constexpr (FMT == KvCacheFmt::Q4_1) {
            const int stride = kv_q4_1_stride(n_kv, head_dim);
            const int b_base = kv_h * (head_dim >> 5);
            uint8_t* kcell = static_cast<uint8_t*>(cache_k) + phys_slot * stride;
            uint8_t* vcell = static_cast<uint8_t*>(cache_v) + phys_slot * stride;
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int grp = warp * 2 + pass;
                const int j = lane;
                auto q41_blk = [&](const float* sbuf, uint8_t* cell) {
                    const float xf = sbuf[grp * 32 + j];
                    float vmin = xf, vmax = xf;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        vmin = fminf(vmin, __shfl_xor_sync(0xffffffffu, vmin, off));
                        vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, off));
                    }
                    const __half m_h = __float2half_rn(q81_finite_clamp(vmin));
                    const float m_f = __half2float(m_h);
                    const float range = fmaxf(0.0f, vmax - m_f);
                    const __half d_h = __float2half_rn(q81_finite_clamp(range * (1.0f / 15.0f)));
                    const float d_f = __half2float(d_h);
                    const float id = (d_f > 0.0f) ? (1.0f / d_f) : 0.0f;
                    const int xi = (d_f > 0.0f) ? min(15, max(0, __float2int_rn((xf - m_f) * id))) : 0;
                    const int xi_hi = __shfl_down_sync(0xffffffffu, xi, 16);
                    uint8_t* dst = cell + (b_base + grp) * 20;
                    if (j == 0) *reinterpret_cast<__half2*>(dst) = __halves2half2(d_h, m_h);
                    if (j < 16) dst[4 + j] = static_cast<uint8_t>((xi & 0xF) | ((xi_hi & 0xF) << 4));
                };
                q41_blk(s_kbuf, kcell);
                q41_blk(s_vbuf, vcell);
            }
        } else if constexpr (FMT == KvCacheFmt::NvFp4) {
            const int stride = kv_nvfp4_stride(n_kv, head_dim);
            const int b_base = kv_h * (head_dim >> 4);
            uint8_t* kcell = static_cast<uint8_t*>(cache_k) + phys_slot * stride;
            uint8_t* vcell = static_cast<uint8_t*>(cache_v) + phys_slot * stride;
            const int hw = tid >> 4;
            const int gl = tid & 15;
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int grp = hw * 2 + pass;
                auto fp4_blk = [&](const float* sbuf, uint8_t* cell) {
                    const float xf = sbuf[grp * 16 + gl];
                    float amax = fabsf(xf);
#pragma unroll
                    for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                    uint8_t s_raw = nvfp4_f32_to_e4m3(amax * (1.0f / 6.0f));
                    if (amax > 0.0f && s_raw == 0u) s_raw = 1u;
                    const float sf = nvfp4_e4m3_to_f32(s_raw);
                    const float inv_s = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
                    const uint32_t nib = (sf > 0.0f) ? static_cast<uint32_t>(nvfp4_f32_to_e2m1(xf * inv_s)) : 0u;
                    const uint32_t nib_hi = __shfl_down_sync(0xffffffffu, nib, 1);
                    uint8_t* dst = cell + (b_base + grp) * 9;
                    if (gl == 0) dst[0] = s_raw;
                    if ((gl & 1) == 0) dst[1 + (gl >> 1)] = static_cast<uint8_t>((nib & 0xFu) | ((nib_hi & 0xFu) << 4));
                };
                fp4_blk(s_kbuf, kcell);
                fp4_blk(s_vbuf, vcell);
            }
        } else {
            constexpr bool IS_Q5 = (FMT == KvCacheFmt::Q5_0);
            constexpr int BLK_BYTES = IS_Q5 ? 22 : 18;
            const int stride = kvq_stride(n_kv, head_dim, IS_Q5);
            const int b_base = kv_h * (head_dim >> 5);
            uint8_t* kcell = static_cast<uint8_t*>(cache_k) + phys_slot * stride;
            uint8_t* vcell = static_cast<uint8_t*>(cache_v) + phys_slot * stride;
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int grp = warp * 2 + pass;
                const int j = lane;
                auto kvq_blk = [&](const float* sbuf, uint8_t* cell) {
                    const float xf = sbuf[grp * 32 + j];
                    float vmax = xf;
                    int vidx = j;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        const float o = __shfl_xor_sync(0xffffffffu, vmax, off);
                        const int oi = __shfl_xor_sync(0xffffffffu, vidx, off);
                        if constexpr (IS_Q5) {
                            if (fabsf(o) > fabsf(vmax) || (fabsf(o) == fabsf(vmax) && oi < vidx)) { vmax = o; vidx = oi; }
                        } else {
                            if (fabsf(o) > fabsf(vmax) || (fabsf(o) == fabsf(vmax) && o > vmax)) { vmax = o; vidx = oi; }
                        }
                    }
                    const float d = IS_Q5 ? (vmax / -16.0f) : (vmax * -0.125f);
                    const float id = (d != 0.0f) ? __frcp_rn(d) : 0.0f;
                    const int xi = IS_Q5
                        ? min(31, max(0, static_cast<int>(__fadd_rn(__fmul_rn(xf, id), 16.5f))))
                        : min(15, max(0, __float2int_rn(xf * id + 8.0f)));
                    const int xi_hi = __shfl_down_sync(0xffffffffu, xi, 16);
                    uint8_t* dst = cell + (b_base + grp) * BLK_BYTES;
                    if (j == 0) {
                        const uint16_t dh = __half_as_ushort(__float2half_rn(d));
                        dst[0] = static_cast<uint8_t>(dh & 0xFFu);
                        dst[1] = static_cast<uint8_t>(dh >> 8);
                    }
                    if constexpr (IS_Q5) {
                        uint32_t qh = (static_cast<uint32_t>(xi >> 4) & 1u) << j;
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1) qh |= __shfl_xor_sync(0xffffffffu, qh, off);
                        if (j < 4) dst[2 + j] = static_cast<uint8_t>(qh >> (8 * j));
                        if (j < 16) dst[6 + j] = static_cast<uint8_t>((xi & 0xF) | ((xi_hi & 0xF) << 4));
                    } else {
                        if (j < 16) dst[2 + j] = static_cast<uint8_t>((xi & 0xF) | ((xi_hi & 0xF) << 4));
                    }
                };
                kvq_blk(s_kbuf, kcell);
                kvq_blk(s_vbuf, vcell);
            }
        }
    }
}

inline void launch_qk_norm_rope_kv_stacked(
    KvCacheFmt fmt,
    float* q, const float* kv_stacked,
    const float* q_norm, const float* k_norm,
    void* cache_k, void* cache_v,
    const int* d_pos, int T, int n_head, int n_kv, int head_dim,
    float eps, float rope_base, bool is_local, int ring_cap,
    cudaStream_t stream, bool interleaved_rope = true, int hm_cap = 0,
    const int32_t* d_tree_depth = nullptr) {
    const dim3 grid(static_cast<unsigned>((q ? n_head : 0) + n_kv), static_cast<unsigned>(T));
    const unsigned blk = static_cast<unsigned>(head_dim >> 1);
    switch (fmt) {
        case KvCacheFmt::Fp16:
            k_qk_norm_rope_kv_stacked<KvCacheFmt::Fp16, false><<<grid, blk, 0, stream>>>(
                q, kv_stacked, q_norm, k_norm, cache_k, cache_v, d_pos, nullptr, nullptr, nullptr, 0, 64,
                n_head, n_kv, head_dim, eps, rope_base, is_local, ring_cap, interleaved_rope, hm_cap, d_tree_depth);
            break;
        case KvCacheFmt::Q8_0:
            k_qk_norm_rope_kv_stacked<KvCacheFmt::Q8_0, false><<<grid, blk, 0, stream>>>(
                q, kv_stacked, q_norm, k_norm, cache_k, cache_v, d_pos, nullptr, nullptr, nullptr, 0, 64,
                n_head, n_kv, head_dim, eps, rope_base, is_local, ring_cap, interleaved_rope, 0, d_tree_depth);
            break;
        case KvCacheFmt::Q5_0:
            k_qk_norm_rope_kv_stacked<KvCacheFmt::Q5_0, false><<<grid, blk, 0, stream>>>(
                q, kv_stacked, q_norm, k_norm, cache_k, cache_v, d_pos, nullptr, nullptr, nullptr, 0, 64,
                n_head, n_kv, head_dim, eps, rope_base, is_local, ring_cap, interleaved_rope, 0, d_tree_depth);
            break;
        case KvCacheFmt::Q4_0:
            k_qk_norm_rope_kv_stacked<KvCacheFmt::Q4_0, false><<<grid, blk, 0, stream>>>(
                q, kv_stacked, q_norm, k_norm, cache_k, cache_v, d_pos, nullptr, nullptr, nullptr, 0, 64,
                n_head, n_kv, head_dim, eps, rope_base, is_local, ring_cap, interleaved_rope, 0, d_tree_depth);
            break;
        case KvCacheFmt::Q4_1:
            k_qk_norm_rope_kv_stacked<KvCacheFmt::Q4_1, false><<<grid, blk, 0, stream>>>(
                q, kv_stacked, q_norm, k_norm, cache_k, cache_v, d_pos, nullptr, nullptr, nullptr, 0, 64,
                n_head, n_kv, head_dim, eps, rope_base, is_local, ring_cap, interleaved_rope, 0, d_tree_depth);
            break;
        case KvCacheFmt::NvFp4:
            k_qk_norm_rope_kv_stacked<KvCacheFmt::NvFp4, false><<<grid, blk, 0, stream>>>(
                q, kv_stacked, q_norm, k_norm, cache_k, cache_v, d_pos, nullptr, nullptr, nullptr, 0, 64,
                n_head, n_kv, head_dim, eps, rope_base, is_local, ring_cap, interleaved_rope, 0, d_tree_depth);
            break;
    }
}

inline void launch_qk_norm_rope_kv_stacked_paged(
    KvCacheFmt fmt,
    float* q, const float* kv_stacked,
    const float* q_norm, const float* k_norm,
    void* cache_k, void* cache_v,
    const int* d_slot_ids, const int* d_slot_pos,
    const int* d_page_tables, int max_pages_per_slot, int page_size,
    int B, int n_head, int n_kv, int head_dim,
    float eps, float rope_base, bool is_local, int swa_cap,
    cudaStream_t stream, bool interleaved_rope = true) {
    const dim3 grid(static_cast<unsigned>((q ? n_head : 0) + n_kv), static_cast<unsigned>(B));
    const unsigned blk = static_cast<unsigned>(head_dim >> 1);
    switch (fmt) {
        case KvCacheFmt::Fp16:
            k_qk_norm_rope_kv_stacked<KvCacheFmt::Fp16, true><<<grid, blk, 0, stream>>>(
                q, kv_stacked, q_norm, k_norm, cache_k, cache_v, nullptr, d_slot_ids, d_slot_pos,
                d_page_tables, max_pages_per_slot, page_size,
                n_head, n_kv, head_dim, eps, rope_base, is_local, swa_cap, interleaved_rope);
            break;
        case KvCacheFmt::Q8_0:
            k_qk_norm_rope_kv_stacked<KvCacheFmt::Q8_0, true><<<grid, blk, 0, stream>>>(
                q, kv_stacked, q_norm, k_norm, cache_k, cache_v, nullptr, d_slot_ids, d_slot_pos,
                d_page_tables, max_pages_per_slot, page_size,
                n_head, n_kv, head_dim, eps, rope_base, is_local, swa_cap, interleaved_rope);
            break;
        case KvCacheFmt::Q5_0:
            k_qk_norm_rope_kv_stacked<KvCacheFmt::Q5_0, true><<<grid, blk, 0, stream>>>(
                q, kv_stacked, q_norm, k_norm, cache_k, cache_v, nullptr, d_slot_ids, d_slot_pos,
                d_page_tables, max_pages_per_slot, page_size,
                n_head, n_kv, head_dim, eps, rope_base, is_local, swa_cap, interleaved_rope);
            break;
        case KvCacheFmt::Q4_0:
            k_qk_norm_rope_kv_stacked<KvCacheFmt::Q4_0, true><<<grid, blk, 0, stream>>>(
                q, kv_stacked, q_norm, k_norm, cache_k, cache_v, nullptr, d_slot_ids, d_slot_pos,
                d_page_tables, max_pages_per_slot, page_size,
                n_head, n_kv, head_dim, eps, rope_base, is_local, swa_cap, interleaved_rope);
            break;
        case KvCacheFmt::Q4_1:
            k_qk_norm_rope_kv_stacked<KvCacheFmt::Q4_1, true><<<grid, blk, 0, stream>>>(
                q, kv_stacked, q_norm, k_norm, cache_k, cache_v, nullptr, d_slot_ids, d_slot_pos,
                d_page_tables, max_pages_per_slot, page_size,
                n_head, n_kv, head_dim, eps, rope_base, is_local, swa_cap, interleaved_rope);
            break;
        case KvCacheFmt::NvFp4:
            k_qk_norm_rope_kv_stacked<KvCacheFmt::NvFp4, true><<<grid, blk, 0, stream>>>(
                q, kv_stacked, q_norm, k_norm, cache_k, cache_v, nullptr, d_slot_ids, d_slot_pos,
                d_page_tables, max_pages_per_slot, page_size,
                n_head, n_kv, head_dim, eps, rope_base, is_local, swa_cap, interleaved_rope);
            break;
    }
}

// 2. Fused Logits Epilogue (output_multiplier + softcap(20.0) + argmax / topk16).
// Eliminates the redundant 202,048 x 4 B HBM read+write round-trip of k_softcap_scale.
__device__ __forceinline__ float glimmer_logit_epilogue(float v, float scale, float softcap) {
    v *= scale;
    if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
    return v;
}

__global__ void __launch_bounds__(256) k_logits_epilogue_argmax_s1(
    const float* __restrict__ logits, DraftCand* __restrict__ part,
    int vocab, int splits, float scale, float softcap) {
    const int sp = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const float* lr = logits + static_cast<size_t>(row) * vocab;

    const int v4 = vocab >> 2;
    const int c4 = (v4 + splits - 1) / splits;
    const int s4 = sp * c4;
    const int e4 = min(v4, s4 + c4);

    float best_v = -INFINITY;
    int best_i = 0x7fffffff;
    const float4* lr4 = reinterpret_cast<const float4*>(lr);
    for (int i4 = s4 + tid; i4 < e4; i4 += 256) {
        const float4 raw = __ldg(lr4 + i4);
        const float vx = glimmer_logit_epilogue(raw.x, scale, softcap);
        const float vy = glimmer_logit_epilogue(raw.y, scale, softcap);
        const float vz = glimmer_logit_epilogue(raw.z, scale, softcap);
        const float vw = glimmer_logit_epilogue(raw.w, scale, softcap);
        const int base = i4 << 2;
        if (!isnan(vx) && (vx > best_v || (vx == best_v && base < best_i))) { best_v = vx; best_i = base; }
        if (!isnan(vy) && (vy > best_v || (vy == best_v && base + 1 < best_i))) { best_v = vy; best_i = base + 1; }
        if (!isnan(vz) && (vz > best_v || (vz == best_v && base + 2 < best_i))) { best_v = vz; best_i = base + 2; }
        if (!isnan(vw) && (vw > best_v || (vw == best_v && base + 3 < best_i))) { best_v = vw; best_i = base + 3; }
    }
    if (sp == splits - 1) {
        for (int i = (v4 << 2) + tid; i < vocab; i += 256) {
            const float v = glimmer_logit_epilogue(lr[i], scale, softcap);
            if (!isnan(v) && (v > best_v || (v == best_v && i < best_i))) { best_v = v; best_i = i; }
        }
    }

    __shared__ float s_val[8];
    __shared__ int s_idx[8];
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, d);
        const int oi = __shfl_xor_sync(0xffffffffu, best_i, d);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { s_val[warp] = best_v; s_idx[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float fv = (lane < 8) ? s_val[lane] : -INFINITY;
        int fi = (lane < 8) ? s_idx[lane] : 0x7fffffff;
#pragma unroll
        for (int d = 4; d > 0; d >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, fv, d);
            const int oi = __shfl_xor_sync(0xffffffffu, fi, d);
            if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
        }
        if (lane == 0) part[row * splits + sp] = {fv, fi};
    }
}

__global__ void __launch_bounds__(256) k_logits_epilogue_argmax(
    const float* __restrict__ logits, int32_t* __restrict__ out_ids,
    int vocab, float scale, float softcap) {
    const int row = static_cast<int>(blockIdx.x);
    const float* lr = logits + static_cast<size_t>(row) * vocab;
    float best_v = -INFINITY;
    int best_i = 0x7fffffff;
    for (int i = static_cast<int>(threadIdx.x); i < vocab; i += 256) {
        const float v = glimmer_logit_epilogue(lr[i], scale, softcap);
        if (!isnan(v) && (v > best_v || (v == best_v && i < best_i))) { best_v = v; best_i = i; }
    }
    __shared__ float s_val[8];
    __shared__ int s_idx[8];
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, d);
        const int oi = __shfl_xor_sync(0xffffffffu, best_i, d);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { s_val[warp] = best_v; s_idx[warp] = best_i; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float fv = s_val[0];
        int fi = s_idx[0];
        for (int w = 1; w < 8; ++w) {
            if (s_val[w] > fv || (s_val[w] == fv && s_idx[w] < fi)) { fv = s_val[w]; fi = s_idx[w]; }
        }
        out_ids[row] = (fi >= 0 && fi < vocab) ? fi : 0;
    }
}

inline void launch_logits_epilogue_argmax(
    const float* raw_logits, DraftCand* part_scratch, int32_t* out_ids,
    int T, int vocab, float logit_scale, float logit_softcap, cudaStream_t stream) {
    if ((vocab & 3) == 0 && part_scratch != nullptr) {
        const int splits = (T <= 4) ? 32 : 20;
        k_logits_epilogue_argmax_s1<<<dim3(static_cast<unsigned>(splits), static_cast<unsigned>(T)), 256, 0, stream>>>(
            raw_logits, part_scratch, vocab, splits, logit_scale, logit_softcap);
        k_argmax_s2<<<static_cast<unsigned>(T), 32, 0, stream>>>(
            part_scratch, out_ids, splits, vocab);
    } else {
        k_logits_epilogue_argmax<<<static_cast<unsigned>(T), 256, 0, stream>>>(
            raw_logits, out_ids, vocab, logit_scale, logit_softcap);
    }
}

__global__ void __launch_bounds__(256) k_logits_epilogue_topk16_s1(
    const float* __restrict__ logits, DraftCand* __restrict__ part,
    uint8_t* __restrict__ part_cnt, int vocab, int splits,
    float scale, float softcap,
    float* __restrict__ part_lse_m = nullptr,
    float* __restrict__ part_lse_s = nullptr) {
    const int sp = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const float* lr = logits + static_cast<size_t>(row) * vocab;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const bool track_lse = (part_lse_m != nullptr && part_lse_s != nullptr);

    __shared__ DraftCand w_cand[8][16];
    __shared__ uint8_t w_cnt[8];
    __shared__ float s_lse_m[8];
    __shared__ float s_lse_s[8];
    if (lane < 16) w_cand[warp][lane] = {-INFINITY, 0};
    if (lane == 0) w_cnt[warp] = 0;
    __syncwarp();

    float t_max = -INFINITY;
    float t_sum = 0.0f;
    auto lse_acc = [&](float val) {
        if (!isfinite(val)) return;
        if (val > t_max) {
            t_sum = (t_max > -INFINITY) ? (t_sum * expf(t_max - val) + 1.0f) : 1.0f;
            t_max = val;
        } else {
            t_sum += expf(val - t_max);
        }
    };

    auto insert_cand = [&](float cv, int ci, float& thresh, int& last_id, uint8_t& cnt) {
        if (isnan(cv)) return;
        const bool enters = (cnt < 16) || (cv > thresh) || (cv == thresh && ci < last_id);
        if (enters) {
            if (lane == 0) {
                DraftCand* wc = w_cand[warp];
                const int cur_n = static_cast<int>(w_cnt[warp]);
                int pos = cur_n;
                if (cur_n < 16) {
                    w_cnt[warp] = static_cast<uint8_t>(cur_n + 1);
                } else {
                    pos = 16;
                }
                while (pos > 0 && (cv > wc[pos - 1].score || (cv == wc[pos - 1].score && ci < wc[pos - 1].id))) {
                    if (pos < 16) wc[pos] = wc[pos - 1];
                    --pos;
                }
                if (pos < 16) wc[pos] = {cv, ci};
            }
            __syncwarp();
            cnt = static_cast<uint8_t>(__shfl_sync(0xffffffffu, static_cast<int>(w_cnt[warp]), 0));
            if (cnt == 16) {
                thresh = __shfl_sync(0xffffffffu, w_cand[warp][15].score, 0);
                last_id = __shfl_sync(0xffffffffu, w_cand[warp][15].id, 0);
            }
        }
    };

    const int v4 = vocab >> 2;
    const int c4 = (v4 + splits - 1) / splits;
    const int s4 = sp * c4;
    const int e4 = min(v4, s4 + c4);
    const float4* lr4 = reinterpret_cast<const float4*>(lr);

    uint8_t cnt = 0;
    float thresh = -INFINITY;
    int last_id = 0;
    for (int base4 = s4; base4 < e4; base4 += 256) {
        const int i4 = base4 + tid;
        float4 v = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        if (i4 < e4) {
            const float4 raw = __ldg(lr4 + i4);
            v.x = glimmer_logit_epilogue(raw.x, scale, softcap);
            v.y = glimmer_logit_epilogue(raw.y, scale, softcap);
            v.z = glimmer_logit_epilogue(raw.z, scale, softcap);
            v.w = glimmer_logit_epilogue(raw.w, scale, softcap);
            if (track_lse) {
                lse_acc(v.x);
                lse_acc(v.y);
                lse_acc(v.z);
                lse_acc(v.w);
            }
        }
        const bool not_full = (cnt < 16);
        const int id0 = i4 << 2;
        const bool ok0 = !isnan(v.x) && (not_full || v.x > thresh || (v.x == thresh && id0 < last_id));
        const bool ok1 = !isnan(v.y) && (not_full || v.y > thresh || (v.y == thresh && (id0 + 1) < last_id));
        const bool ok2 = !isnan(v.z) && (not_full || v.z > thresh || (v.z == thresh && (id0 + 2) < last_id));
        const bool ok3 = !isnan(v.w) && (not_full || v.w > thresh || (v.w == thresh && (id0 + 3) < last_id));
        unsigned int mask = __ballot_sync(0xffffffffu, (i4 < e4) && (ok0 || ok1 || ok2 || ok3));
        while (mask) {
            const int src = __ffs(mask) - 1;
            mask &= mask - 1u;
            const int ci0 = (base4 + warp * 32 + src) << 2;
#pragma unroll 1
            for (int j = 0; j < 4; ++j) {
                const float lane_v = (j == 0) ? v.x : ((j == 1) ? v.y : ((j == 2) ? v.z : v.w));
                const float cv = __shfl_sync(0xffffffffu, lane_v, src);
                insert_cand(cv, ci0 + j, thresh, last_id, cnt);
            }
        }
    }
    if (sp == splits - 1 && (vocab & 3) != 0) {
        const int i = (v4 << 2) + tid;
        const float v = (i < vocab) ? glimmer_logit_epilogue(lr[i], scale, softcap) : -INFINITY;
        if (track_lse && i < vocab) lse_acc(v);
        const bool not_full = (cnt < 16);
        unsigned int mask = __ballot_sync(
            0xffffffffu, (i < vocab) && !isnan(v) && (not_full || v > thresh || (v == thresh && i < last_id)));
        while (mask) {
            const int src = __ffs(mask) - 1;
            mask &= mask - 1u;
            const float cv = __shfl_sync(0xffffffffu, v, src);
            const int ci = (v4 << 2) + warp * 32 + src;
            insert_cand(cv, ci, thresh, last_id, cnt);
        }
    }
    if (track_lse) {
        float w_max = t_max;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            w_max = fmaxf(w_max, __shfl_xor_sync(0xffffffffu, w_max, off));
        }
        float w_sum = (isfinite(t_max) && isfinite(w_max)) ? (t_sum * expf(t_max - w_max)) : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            w_sum += __shfl_xor_sync(0xffffffffu, w_sum, off);
        }
        if (lane == 0) {
            s_lse_m[warp] = w_max;
            s_lse_s[warp] = w_sum;
        }
    }
    __syncthreads();

    if (warp == 0) {
        const int my_cnt = (lane < 8) ? static_cast<int>(w_cnt[lane]) : 0;
        int ptr = 0;
        bool cur_valid = (lane < 8) && (ptr < my_cnt);
        DraftCand cur = cur_valid ? w_cand[lane][0] : DraftCand{-INFINITY, 0};
        DraftCand* dst = part + (row * splits + sp) * 16;
        uint8_t merged_cnt = 0;
#pragma unroll 1
        for (int k = 0; k < 16; ++k) {
            int bval = cur_valid ? 1 : 0;
            float bv = cur.score;
            int bi = cur.id;
            int bw = lane;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const int oval = __shfl_xor_sync(0xffffffffu, bval, off);
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                const int ow = __shfl_xor_sync(0xffffffffu, bw, off);
                if (oval && (!bval || ov > bv || (ov == bv && oi < bi))) {
                    bval = oval; bv = ov; bi = oi; bw = ow;
                }
            }
            if (lane == 0) {
                if (bval) { dst[k] = {bv, bi}; ++merged_cnt; }
                else { dst[k] = {-INFINITY, 0}; }
            }
            if (bval && cur_valid && lane == bw) {
                ++ptr;
                cur_valid = (ptr < my_cnt);
                cur = cur_valid ? w_cand[lane][ptr] : DraftCand{-INFINITY, 0};
            }
        }
        if (lane == 0) part_cnt[row * splits + sp] = merged_cnt;
        if (track_lse) {
            const float m_v = (lane < 8) ? s_lse_m[lane] : -INFINITY;
            const float s_v = (lane < 8) ? s_lse_s[lane] : 0.0f;
            float b_max = m_v;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                b_max = fmaxf(b_max, __shfl_xor_sync(0xffffffffu, b_max, off));
            }
            float b_sum = (isfinite(m_v) && isfinite(b_max)) ? (s_v * expf(m_v - b_max)) : 0.0f;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                b_sum += __shfl_xor_sync(0xffffffffu, b_sum, off);
            }
            if (lane == 0) {
                part_lse_m[row * splits + sp] = b_max;
                part_lse_s[row * splits + sp] = b_sum;
            }
        }
    }
}

__global__ void __launch_bounds__(256) k_logits_epilogue_topk16(
    const float* __restrict__ logits, DraftCand* __restrict__ out,
    int vocab, float scale, float softcap, uint8_t* __restrict__ out_cnt = nullptr,
    float* __restrict__ out_row_alpha = nullptr) {
    const int row = static_cast<int>(blockIdx.x);
    const float* lr = logits + static_cast<size_t>(row) * vocab;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const bool track_lse = (out_row_alpha != nullptr);

    __shared__ DraftCand w_cand[8][16];
    __shared__ uint8_t w_cnt[8];
    __shared__ float s_lse_m[8];
    __shared__ float s_lse_s[8];
    if (lane < 16) w_cand[warp][lane] = {-INFINITY, 0};
    if (lane == 0) w_cnt[warp] = 0;
    __syncwarp();

    float t_max = -INFINITY;
    float t_sum = 0.0f;
    uint8_t cnt = 0;
    float thresh = -INFINITY;
    int last_id = 0;
    for (int base = 0; base < vocab; base += 256) {
        const int i = base + tid;
        const float v = (i < vocab) ? glimmer_logit_epilogue(lr[i], scale, softcap) : -INFINITY;
        if (track_lse && i < vocab && isfinite(v)) {
            if (v > t_max) {
                t_sum = (t_max > -INFINITY) ? (t_sum * expf(t_max - v) + 1.0f) : 1.0f;
                t_max = v;
            } else {
                t_sum += expf(v - t_max);
            }
        }
        const bool not_full = (cnt < 16);
        const bool hit = (i < vocab) && !isnan(v) && (not_full || v > thresh || (v == thresh && i < last_id));
        unsigned int mask = __ballot_sync(0xffffffffu, hit);
        while (mask) {
            const int src = __ffs(mask) - 1;
            mask &= mask - 1u;
            const float cv = __shfl_sync(0xffffffffu, v, src);
            const int ci = base + warp * 32 + src;
            if ((cnt < 16 || cv > thresh || (cv == thresh && ci < last_id)) && lane == 0) {
                DraftCand* wc = w_cand[warp];
                const int cur_n = static_cast<int>(w_cnt[warp]);
                int pos = cur_n;
                if (cur_n < 16) w_cnt[warp] = static_cast<uint8_t>(cur_n + 1);
                else pos = 16;
                while (pos > 0 && (cv > wc[pos - 1].score || (cv == wc[pos - 1].score && ci < wc[pos - 1].id))) {
                    if (pos < 16) wc[pos] = wc[pos - 1];
                    --pos;
                }
                if (pos < 16) wc[pos] = {cv, ci};
            }
            __syncwarp();
            cnt = static_cast<uint8_t>(__shfl_sync(0xffffffffu, static_cast<int>(w_cnt[warp]), 0));
            if (cnt == 16) {
                thresh = __shfl_sync(0xffffffffu, w_cand[warp][15].score, 0);
                last_id = __shfl_sync(0xffffffffu, w_cand[warp][15].id, 0);
            }
        }
    }
    if (track_lse) {
        float w_max = t_max;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            w_max = fmaxf(w_max, __shfl_xor_sync(0xffffffffu, w_max, off));
        }
        float w_sum = (isfinite(t_max) && isfinite(w_max)) ? (t_sum * expf(t_max - w_max)) : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            w_sum += __shfl_xor_sync(0xffffffffu, w_sum, off);
        }
        if (lane == 0) {
            s_lse_m[warp] = w_max;
            s_lse_s[warp] = w_sum;
        }
    }
    __syncthreads();

    if (warp == 0) {
        const int my_cnt = (lane < 8) ? static_cast<int>(w_cnt[lane]) : 0;
        int ptr = 0;
        bool cur_valid = (lane < 8) && (ptr < my_cnt);
        DraftCand cur = cur_valid ? w_cand[lane][0] : DraftCand{-INFINITY, 0};
        uint8_t valid_n = 0;
#pragma unroll 1
        for (int k = 0; k < 16; ++k) {
            int bval = cur_valid ? 1 : 0;
            float bv = cur.score;
            int bi = cur.id;
            int bw = lane;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const int oval = __shfl_xor_sync(0xffffffffu, bval, off);
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                const int ow = __shfl_xor_sync(0xffffffffu, bw, off);
                if (oval && (!bval || ov > bv || (ov == bv && oi < bi))) {
                    bval = oval; bv = ov; bi = oi; bw = ow;
                }
            }
            if (lane == 0) {
                const bool valid = (bval != 0 && bi >= 0 && bi < vocab && !isnan(bv));
                out[row * 16 + k] = valid ? DraftCand{bv, bi} : DraftCand{-INFINITY, 0};
                if (valid) ++valid_n;
            }
            if (bval && cur_valid && lane == bw) {
                ++ptr;
                cur_valid = (ptr < my_cnt);
                cur = cur_valid ? w_cand[lane][ptr] : DraftCand{-INFINITY, 0};
            }
        }
        if (lane == 0 && out_cnt) out_cnt[row] = valid_n;
        if (track_lse) {
            __syncwarp();
            const int vn = __shfl_sync(0xffffffffu, static_cast<int>(valid_n), 0);
            const float m_v = (lane < 8) ? s_lse_m[lane] : -INFINITY;
            const float s_v = (lane < 8) ? s_lse_s[lane] : 0.0f;
            float g_max = m_v;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                g_max = fmaxf(g_max, __shfl_xor_sync(0xffffffffu, g_max, off));
            }
            float g_sum = (isfinite(m_v) && isfinite(g_max)) ? (s_v * expf(m_v - g_max)) : 0.0f;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                g_sum += __shfl_xor_sync(0xffffffffu, g_sum, off);
            }
            const float top_max = (vn > 0) ? out[row * 16].score : -INFINITY;
            float top_sum = 0.0f;
            if (lane < vn) {
                const float sc = out[row * 16 + lane].score;
                if (isfinite(sc) && isfinite(top_max)) top_sum = expf(sc - top_max);
            }
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                top_sum += __shfl_xor_sync(0xffffffffu, top_sum, off);
            }
            if (lane == 0) {
                const float logz_full = (isfinite(g_max) && g_sum > 0.0f) ? (g_max + logf(g_sum)) : -INFINITY;
                const float logz_top = (vn > 0 && isfinite(top_max) && top_sum > 0.0f) ? (top_max + logf(top_sum)) : -INFINITY;
                out_row_alpha[row] = (vn > 0 && isfinite(logz_full) && isfinite(logz_top))
                                         ? fmaxf(1e-4f, fminf(1.0f, expf(logz_top - logz_full)))
                                         : 1.0f;
            }
        }
    }
}

inline void launch_logits_epilogue_topk16(
    const float* raw_logits, DraftCand* part_scratch, uint8_t* part_cnt_scratch,
    DraftCand* out_cands, uint8_t* out_cnt,
    int T, int vocab, float logit_scale, float logit_softcap, cudaStream_t stream,
    float* part_lse_m = nullptr, float* part_lse_s = nullptr, float* out_row_alpha = nullptr) {
    if ((vocab & 3) == 0 && part_scratch != nullptr && part_cnt_scratch != nullptr) {
        constexpr int kSplits = 16;
        k_logits_epilogue_topk16_s1<<<dim3(kSplits, static_cast<unsigned>(T)), 256, 0, stream>>>(
            raw_logits, part_scratch, part_cnt_scratch, vocab, kSplits, logit_scale, logit_softcap,
            part_lse_m, part_lse_s);
        k_topk16_s2<<<static_cast<unsigned>(T), 32, 0, stream>>>(
            part_scratch, part_cnt_scratch, out_cands, kSplits, vocab, out_cnt,
            part_lse_m, part_lse_s, out_row_alpha);
    } else {
        k_logits_epilogue_topk16<<<static_cast<unsigned>(T), 256, 0, stream>>>(
            raw_logits, out_cands, vocab, logit_scale, logit_softcap, out_cnt, out_row_alpha);
    }
}

// 3. Fused DFlash-2 Pre-Layer Kernel (2-step grouped conv + residual add + RMSNorm + Q8_1 quantization).
// Grid: (rows), Block: 512 (16 warps, 1 warp = 32 contiguous channels = 1 Q8_1 block).
// Updates res_io[0..rows-1] in-place with conv(branch, delta, base, side); then for rows b >= norm_row_start,
// emits RMSNorm(res_io[b], norm_w, eps) into out_norm[b - norm_row_start] (if non-null) and Q8_1 into
// out_q8_1[b - norm_row_start] (if non-null and H % 32 == 0).
__global__ void __launch_bounds__(512) k_dflash_conv_add_rmsnorm_q8_1(
    float* __restrict__ res_io,             // [rows, H] updated in-place
    const float* __restrict__ branch,       // [rows, H] read-only conv input
    const float* __restrict__ delta,        // [rows, 1664]
    const float* __restrict__ base,         // [4, H]
    const float* __restrict__ norm_w,       // [H] or nullptr (if null, skips norm & Q8_1)
    float* __restrict__ out_norm,           // [rows - norm_row_start, H] or nullptr
    Q81BlockRaw* __restrict__ out_q8_1,     // [rows - norm_row_start, H / 32] or nullptr
    int rows, int H, int side, float eps,
    int norm_row_start = 0) {
    constexpr int kWarps = 16;
    const int b = static_cast<int>(blockIdx.x);
    if (b >= rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t row_off = static_cast<size_t>(b) * H;
    const float* delta_b = delta + static_cast<size_t>(b) * 1664 + side * 832;
    const float* bk_cur = base + side * 2 * H;
    const float* bk_prev = bk_cur + H;

    __shared__ float s_u[8192]; // 32 KiB SMEM covers H=6656 (up to 8192) with zero re-reads
    __shared__ float warp_sum[kWarps];

    const bool use_smem = (H <= 8192);
    const bool do_norm = (norm_w != nullptr && b >= norm_row_start);
    const int n_blks = H >> 5;

    float sq_sum = 0.0f;
    for (int blk = warp; blk < n_blks; blk += kWarps) {
        const int c = (blk << 5) + lane;
        const int g = c >> 4;
        const float a = (__ldg(bk_cur + c) + __ldg(delta_b + g)) * branch[row_off + c];
        const float p = (b == 0) ? 0.0f : ((__ldg(bk_prev + c) + __ldg(delta_b + 416 + g)) * branch[row_off - H + c]);
        const float u = res_io[row_off + c] + (a + p);
        res_io[row_off + c] = u;
        if (do_norm) {
            if (use_smem) s_u[c] = u;
            sq_sum = fmaf(u, u, sq_sum);
        }
    }
    // Tail elements if H is not divisible by 32
    for (int c = (n_blks << 5) + tid; c < H; c += 512) {
        const int g = c >> 4;
        const float a = (__ldg(bk_cur + c) + __ldg(delta_b + g)) * branch[row_off + c];
        const float p = (b == 0) ? 0.0f : ((__ldg(bk_prev + c) + __ldg(delta_b + 416 + g)) * branch[row_off - H + c]);
        const float u = res_io[row_off + c] + (a + p);
        res_io[row_off + c] = u;
        if (do_norm) {
            if (use_smem) s_u[c] = u;
            sq_sum = fmaf(u, u, sq_sum);
        }
    }
    if (!do_norm) return;

#pragma unroll
    for (int d = 16; d > 0; d >>= 1) sq_sum += __shfl_xor_sync(0xffffffffu, sq_sum, d);
    if (lane == 0) warp_sum[warp] = sq_sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < kWarps) ? warp_sum[lane] : 0.0f;
#pragma unroll
        for (int d = 8; d > 0; d >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, d);
        __syncwarp();
        if (lane == 0) warp_sum[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float inv = warp_sum[0];

    const int out_b = b - norm_row_start;
    const size_t out_row_off = static_cast<size_t>(out_b) * H;
    const bool emit_q8 = (out_q8_1 != nullptr && (H & 31) == 0);

    for (int blk = warp; blk < n_blks; blk += kWarps) {
        const int c = (blk << 5) + lane;
        const float u = use_smem ? s_u[c] : res_io[row_off + c];
        const float v = u * inv * __ldg(norm_w + c);
        if (out_norm != nullptr) out_norm[out_row_off + c] = v;
        if (emit_q8) {
            float amax = fabsf(v);
            float sum = v;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                sum += __shfl_xor_sync(0xffffffffu, sum, off);
            }
            const float d = q81_finite_clamp(q81_div_full(amax, 127.0f));
            int8_t q = 0;
            if (amax != 0.0f) {
                const float qf = roundf(q81_div_full(v, d));
                q = static_cast<int8_t>(qf > 127.0f ? 127.0f : (qf < -127.0f ? -127.0f : qf));
            }
            const size_t q_blk = static_cast<size_t>(out_b) * n_blks + blk;
            out_q8_1[q_blk].qs[lane] = q;
            if (lane == 0) {
                out_q8_1[q_blk].ds = __halves2half2(__float2half(d), __float2half(q81_finite_clamp(sum)));
            }
        }
    }
    if (out_norm != nullptr) {
        for (int c = (n_blks << 5) + tid; c < H; c += 512) {
            const float u = use_smem ? s_u[c] : res_io[row_off + c];
            out_norm[out_row_off + c] = u * inv * __ldg(norm_w + c);
        }
    }
}

inline void launch_dflash_conv_add_rmsnorm_q8_1(
    float* res_io, const float* branch, const float* delta, const float* base,
    const float* norm_w, float* out_norm, Q81BlockRaw* out_q8_1,
    int rows, int H, int side, float eps, cudaStream_t stream,
    int norm_row_start = 0) {
    if (rows <= 0 || H <= 0) return;
    k_dflash_conv_add_rmsnorm_q8_1<<<static_cast<unsigned>(rows), 512, 0, stream>>>(
        res_io, branch, delta, base, norm_w, out_norm, out_q8_1,
        rows, H, side, eps, norm_row_start);
}

// Companion fused pre-QKV / pre-FFN conv(side=0) + Q8_1 quantization (eliminates separate k_quantize_q8_1).
// Grid: (rows), Block: 512 (H must be divisible by 32 for out_q8_1).
__global__ void __launch_bounds__(512) k_dflash_conv_q8_1(
    const float* __restrict__ x,
    const float* __restrict__ delta,
    const float* __restrict__ base,
    float* __restrict__ out_f32,          // [rows, H] or nullptr
    Q81BlockRaw* __restrict__ out_q8_1,   // [rows, H / 32] or nullptr
    int rows, int H, int side) {
    constexpr int kWarps = 16;
    const int b = static_cast<int>(blockIdx.x);
    if (b >= rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t row_off = static_cast<size_t>(b) * H;
    const float* delta_b = delta + static_cast<size_t>(b) * 1664 + side * 832;
    const float* bk_cur = base + side * 2 * H;
    const float* bk_prev = bk_cur + H;
    const int n_blks = H >> 5;
    const bool emit_q8 = (out_q8_1 != nullptr && (H & 31) == 0);

    for (int blk = warp; blk < n_blks; blk += kWarps) {
        const int c = (blk << 5) + lane;
        const int g = c >> 4;
        const float a = (__ldg(bk_cur + c) + __ldg(delta_b + g)) * x[row_off + c];
        const float p = (b == 0) ? 0.0f : ((__ldg(bk_prev + c) + __ldg(delta_b + 416 + g)) * x[row_off - H + c]);
        const float v = a + p;
        if (out_f32 != nullptr) out_f32[row_off + c] = v;
        if (emit_q8) {
            float amax = fabsf(v);
            float sum = v;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                sum += __shfl_xor_sync(0xffffffffu, sum, off);
            }
            const float d = q81_finite_clamp(q81_div_full(amax, 127.0f));
            int8_t q = 0;
            if (amax != 0.0f) {
                const float qf = roundf(q81_div_full(v, d));
                q = static_cast<int8_t>(qf > 127.0f ? 127.0f : (qf < -127.0f ? -127.0f : qf));
            }
            const size_t q_blk = static_cast<size_t>(b) * n_blks + blk;
            out_q8_1[q_blk].qs[lane] = q;
            if (lane == 0) {
                out_q8_1[q_blk].ds = __halves2half2(__float2half(d), __float2half(q81_finite_clamp(sum)));
            }
        }
    }
}

inline void launch_dflash_conv_q8_1(
    const float* x, const float* delta, const float* base,
    float* out_f32, Q81BlockRaw* out_q8_1,
    int rows, int H, int side, cudaStream_t stream) {
    if (rows <= 0 || H <= 0) return;
    k_dflash_conv_q8_1<<<static_cast<unsigned>(rows), 512, 0, stream>>>(
        x, delta, base, out_f32, out_q8_1, rows, H, side);
}

// 4. Batched Paged-KV GQA-16 Decode Attention (C1..C64) in ONE graph-capturable launch.
// Reads static device arrays d_slot_ids[B], d_slot_pos[B], and d_page_tables[slot][page_idx]
// (global paged layers, page_size=64, FP16/Q8_0/Q4_1/NVFP4/Q5_0/Q4_0) or per-slot SWA rings
// (slot * swa_cap + (pos % swa_cap) for local layers), plus fused attn_gate sigmoid multiplication.
template <KvCacheFmt FMT>
__device__ __forceinline__ void kv_load_vec4(
    const void* __restrict__ cache_k, const void* __restrict__ cache_v,
    size_t phys_tok, int kvh, int n_kv, int head_dim, int lane,
    float4& out_k, float4& out_v) {
    if constexpr (FMT == KvCacheFmt::Fp16) {
        const __half* ck = static_cast<const __half*>(cache_k);
        const __half* cv = static_cast<const __half*>(cache_v);
        const size_t off = (phys_tok * static_cast<size_t>(n_kv) + static_cast<size_t>(kvh)) * head_dim + 4 * lane;
        const uint2 ku = glimmer_ldcs_u2(reinterpret_cast<const uint2*>(ck + off));
        const uint2 vu = glimmer_ldcs_u2(reinterpret_cast<const uint2*>(cv + off));
        const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&ku.x));
        const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&ku.y));
        const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vu.x));
        const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vu.y));
        out_k = make_float4(kf0.x, kf0.y, kf1.x, kf1.y);
        out_v = make_float4(vf0.x, vf0.y, vf1.x, vf1.y);
    } else if constexpr (FMT == KvCacheFmt::Q8_0) {
        const int nv = n_kv * head_dim;
        const int stride = kv8_stride(n_kv, head_dim);
        const int k_base = kvh * head_dim + 4 * lane;
        const int grp = k_base >> 5;
        const int8_t* kcell = static_cast<const int8_t*>(cache_k) + phys_tok * stride;
        const int8_t* vcell = static_cast<const int8_t*>(cache_v) + phys_tok * stride;
        const char4 kq = glimmer_ldcs_char4(kcell + k_base);
        const char4 vq = glimmer_ldcs_char4(vcell + k_base);
        const float ks = __half2float(glimmer_ldcs_half(reinterpret_cast<const __half*>(kcell + nv) + grp));
        const float vs = __half2float(glimmer_ldcs_half(reinterpret_cast<const __half*>(vcell + nv) + grp));
        out_k = make_float4(kq.x * ks, kq.y * ks, kq.z * ks, kq.w * ks);
        out_v = make_float4(vq.x * vs, vq.y * vs, vq.z * vs, vq.w * vs);
    } else if constexpr (FMT == KvCacheFmt::Q4_1) {
        const int stride = kv_q4_1_stride(n_kv, head_dim);
        const int blk_idx = kvh * (head_dim >> 5) + ((4 * lane) >> 5);
        const int elem0 = (4 * lane) & 31;
        const uint8_t* kblk = static_cast<const uint8_t*>(cache_k) + phys_tok * stride + blk_idx * 20;
        const uint8_t* vblk = static_cast<const uint8_t*>(cache_v) + phys_tok * stride + blk_idx * 20;
        out_k = kv_q4_1_ld4_cs(kblk, elem0);
        out_v = kv_q4_1_ld4_cs(vblk, elem0);
    } else if constexpr (FMT == KvCacheFmt::NvFp4) {
        const int stride = kv_nvfp4_stride(n_kv, head_dim);
        const int blk_idx = kvh * (head_dim >> 4) + ((4 * lane) >> 4);
        const int elem0 = (4 * lane) & 15;
        const uint8_t* kblk = static_cast<const uint8_t*>(cache_k) + phys_tok * stride + blk_idx * 9;
        const uint8_t* vblk = static_cast<const uint8_t*>(cache_v) + phys_tok * stride + blk_idx * 9;
        out_k = kv_nvfp4_ld4_cs(kblk, elem0);
        out_v = kv_nvfp4_ld4_cs(vblk, elem0);
    } else {
        constexpr bool IS_Q5 = (FMT == KvCacheFmt::Q5_0);
        constexpr int BLK_BYTES = IS_Q5 ? 22 : 18;
        const int stride = kvq_stride(n_kv, head_dim, IS_Q5);
        const int blk_idx = kvh * (head_dim >> 5) + ((4 * lane) >> 5);
        const int elem0 = (4 * lane) & 31;
        const uint8_t* kblk = static_cast<const uint8_t*>(cache_k) + phys_tok * stride + blk_idx * BLK_BYTES;
        const uint8_t* vblk = static_cast<const uint8_t*>(cache_v) + phys_tok * stride + blk_idx * BLK_BYTES;
        out_k = make_float4(
            kvq_ld_elem_cs(kblk, elem0 + 0, IS_Q5), kvq_ld_elem_cs(kblk, elem0 + 1, IS_Q5),
            kvq_ld_elem_cs(kblk, elem0 + 2, IS_Q5), kvq_ld_elem_cs(kblk, elem0 + 3, IS_Q5));
        out_v = make_float4(
            kvq_ld_elem_cs(vblk, elem0 + 0, IS_Q5), kvq_ld_elem_cs(vblk, elem0 + 1, IS_Q5),
            kvq_ld_elem_cs(vblk, elem0 + 2, IS_Q5), kvq_ld_elem_cs(vblk, elem0 + 3, IS_Q5));
    }
}

// GQA-16 SMEM-tiled batched paged decode (n_head / n_kv == 16, head_dim == 128).
// Loads each KV tile ONCE into SMEM and reuses across all 16 query heads of (kvh, b).
// Grid: (n_kv, B), Block: 256 (8 warps, 2 query heads/warp).
template <KvCacheFmt FMT, bool IS_SWA, bool FAST_EX2 = false>
__global__ void GLIMMER_GQA_SPLIT_LB k_gqa16_paged_batched_decode(
    const float* __restrict__ q,
    const void* __restrict__ cache_k,
    const void* __restrict__ cache_v,
    const float* __restrict__ attn_gate,
    float* __restrict__ out,
    const int* __restrict__ d_slot_ids,
    const int* __restrict__ d_slot_pos,
    const int* __restrict__ d_page_tables,
    int max_pages_per_slot,
    int page_size,
    int n_head, int n_kv, int head_dim,
    int sw_win, int swa_cap, float scale) {
    constexpr int kWarps = 8, kWidth = 128, kHeadsPerWarp = 2, kTileP = 16;
    constexpr float kLog2e = 1.4426950408889634074f;
    const int kvh  = static_cast<int>(blockIdx.x);
    const int b    = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int slot = d_slot_ids[b];
    const int q_pos = d_slot_pos[b];
    if (slot < 0 || q_pos < 0) {
#pragma unroll
        for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
            const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
            const size_t out_off = (static_cast<size_t>(b) * n_head + h) * kWidth + 4 * lane;
            *reinterpret_cast<float4*>(out + out_off) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        return;
    }

    const int end_p = q_pos + 1;
    const int p0 = (sw_win > 0 && end_p > sw_win) ? (end_p - sw_win) : 0;
    const int n_pos = max(0, end_p - p0);
    const float scale2 = scale * kLog2e;
    const int sw_mask = IS_SWA ? sw_pow2_mask(swa_cap) : -1;

    float qv[kHeadsPerWarp][4];
    float acc[kHeadsPerWarp][4];
    float m[kHeadsPerWarp];
    float ls[kHeadsPerWarp];
#pragma unroll
    for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
        const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
        const float4 q4 = *reinterpret_cast<const float4*>(
            q + (static_cast<size_t>(b) * n_head + h) * kWidth + 4 * lane);
        qv[hq][0] = q4.x * scale2;
        qv[hq][1] = q4.y * scale2;
        qv[hq][2] = q4.z * scale2;
        qv[hq][3] = q4.w * scale2;
        acc[hq][0] = acc[hq][1] = acc[hq][2] = acc[hq][3] = 0.0f;
        m[hq] = -INFINITY;
        ls[hq] = 0.0f;
    }

    __shared__ __align__(16) float s_k[kTileP][kWidth];
    __shared__ __align__(16) float s_v[kTileP][kWidth];
    __shared__ uint8_t s_valid[kTileP];

    const int* slot_pt = IS_SWA ? nullptr : (d_page_tables + static_cast<size_t>(slot) * max_pages_per_slot);

    for (int p_base = 0; p_base < n_pos; p_base += kTileP) {
        const int tile_n = min(kTileP, n_pos - p_base);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#pragma unroll
#else
#pragma unroll 1
#endif
        for (int sub = 0; sub < 2; ++sub) {
            const int tp = sub * kWarps + warp;
            if (tp < tile_n) {
                const int abs_k = p0 + p_base + tp;
                bool ok = true;
                size_t phys_tok = 0;
                if constexpr (IS_SWA) {
                    const int rslot = sw_slot_fast(abs_k, swa_cap, sw_mask);
                    phys_tok = static_cast<size_t>(slot) * static_cast<size_t>(swa_cap) + static_cast<size_t>(rslot);
                } else {
                    const int p_idx = (page_size == 64) ? (abs_k >> 6) : (abs_k / page_size);
                    const int p_off = (page_size == 64) ? (abs_k & 63) : (abs_k - p_idx * page_size);
                    const int phys_page = slot_pt[p_idx];
                    if (phys_page < 0) {
                        ok = false;
                    } else {
                        phys_tok = static_cast<size_t>(phys_page) * static_cast<size_t>(page_size) +
                                   static_cast<size_t>(p_off);
                    }
                }
                if (lane == 0) s_valid[tp] = ok ? 1u : 0u;
                if (ok) {
                    float4 kf, vf;
                    kv_load_vec4<FMT>(cache_k, cache_v, phys_tok, kvh, n_kv, head_dim, lane, kf, vf);
                    *reinterpret_cast<float4*>(&s_k[tp][4 * lane]) = kf;
                    *reinterpret_cast<float4*>(&s_v[tp][4 * lane]) = vf;
                }
            }
        }
        __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1200)
#pragma unroll 1
#endif
        for (int tp = 0; tp < tile_n; ++tp) {
            if (!s_valid[tp]) continue;
            const float4 kf = *reinterpret_cast<const float4*>(&s_k[tp][4 * lane]);
            const float4 vf = *reinterpret_cast<const float4*>(&s_v[tp][4 * lane]);
#pragma unroll
            for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
                const float d = fmaf(qv[hq][0], kf.x,
                                fmaf(qv[hq][1], kf.y,
                                fmaf(qv[hq][2], kf.z, qv[hq][3] * kf.w)));
                const float s = lane_sum(d);
                const float cur_m = m[hq];
                if (s > cur_m) {
                    const float corr = (cur_m > -INFINITY) ? attn_exp2(cur_m - s, FAST_EX2) : 0.0f;
                    ls[hq] = ls[hq] * corr + 1.0f;
                    m[hq]  = s;
                    acc[hq][0] = fmaf(acc[hq][0], corr, vf.x);
                    acc[hq][1] = fmaf(acc[hq][1], corr, vf.y);
                    acc[hq][2] = fmaf(acc[hq][2], corr, vf.z);
                    acc[hq][3] = fmaf(acc[hq][3], corr, vf.w);
                } else {
                    const float e = attn_exp2(s - cur_m, FAST_EX2);
                    ls[hq] += e;
                    acc[hq][0] = fmaf(e, vf.x, acc[hq][0]);
                    acc[hq][1] = fmaf(e, vf.y, acc[hq][1]);
                    acc[hq][2] = fmaf(e, vf.z, acc[hq][2]);
                    acc[hq][3] = fmaf(e, vf.w, acc[hq][3]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
        const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
        const size_t out_off = (static_cast<size_t>(b) * n_head + h) * kWidth + 4 * lane;
        const float inv_l = (ls[hq] > 0.0f) ? (1.0f / ls[hq]) : 0.0f;
        float4 ov = make_float4(acc[hq][0] * inv_l, acc[hq][1] * inv_l,
                                acc[hq][2] * inv_l, acc[hq][3] * inv_l);
        if (attn_gate != nullptr) {
            const float4 gv = *reinterpret_cast<const float4*>(attn_gate + out_off);
            ov.x *= 1.0f / (1.0f + expf(-gv.x));
            ov.y *= 1.0f / (1.0f + expf(-gv.y));
            ov.z *= 1.0f / (1.0f + expf(-gv.z));
            ov.w *= 1.0f / (1.0f + expf(-gv.w));
        }
        *reinterpret_cast<float4*>(out + out_off) = ov;
    }
}
#undef GLIMMER_GQA_SPLIT_LB

// General warp-parallel batched paged decode fallback (for any n_head / n_kv ratio, head_dim == 128).
// Grid: (n_head, B), Block: 256 (8 warps).
template <KvCacheFmt FMT, bool IS_SWA>
__global__ void __launch_bounds__(256, 2) k_gqa_paged_batched_decode_w(
    const float* __restrict__ q,
    const void* __restrict__ cache_k,
    const void* __restrict__ cache_v,
    const float* __restrict__ attn_gate,
    float* __restrict__ out,
    const int* __restrict__ d_slot_ids,
    const int* __restrict__ d_slot_pos,
    const int* __restrict__ d_page_tables,
    int max_pages_per_slot,
    int page_size,
    int n_head, int n_kv, int head_dim,
    int sw_win, int swa_cap, float scale) {
    constexpr int kWarps = 8, kWidth = 128;
    const int h = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t qoff = (static_cast<size_t>(b) * n_head + h) * kWidth;

    const int slot = d_slot_ids[b];
    const int q_pos = d_slot_pos[b];
    if (slot < 0 || q_pos < 0) {
        if (tid < kWidth) out[qoff + tid] = 0.0f;
        return;
    }

    const int kvh = h / (n_head / n_kv);
    const int end_p = q_pos + 1;
    const int p0 = (sw_win > 0 && end_p > sw_win) ? (end_p - sw_win) : 0;
    const int n_pos = max(0, end_p - p0);
    const int sw_mask = IS_SWA ? sw_pow2_mask(swa_cap) : -1;
    const int* slot_pt = IS_SWA ? nullptr : (d_page_tables + static_cast<size_t>(slot) * max_pages_per_slot);

    const float4 qv = *reinterpret_cast<const float4*>(q + qoff + 4 * lane);
    float l = 0.0f, m = -INFINITY, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int p = warp; p < n_pos; p += kWarps) {
        const int abs_k = p0 + p;
        size_t phys_tok = 0;
        if constexpr (IS_SWA) {
            const int rslot = sw_slot_fast(abs_k, swa_cap, sw_mask);
            phys_tok = static_cast<size_t>(slot) * static_cast<size_t>(swa_cap) + static_cast<size_t>(rslot);
        } else {
            const int p_idx = (page_size == 64) ? (abs_k >> 6) : (abs_k / page_size);
            const int p_off = (page_size == 64) ? (abs_k & 63) : (abs_k - p_idx * page_size);
            const int phys_page = slot_pt[p_idx];
            if (phys_page < 0) continue;
            phys_tok = static_cast<size_t>(phys_page) * static_cast<size_t>(page_size) + static_cast<size_t>(p_off);
        }
        float4 kf, vf;
        kv_load_vec4<FMT>(cache_k, cache_v, phys_tok, kvh, n_kv, head_dim, lane, kf, vf);
        const float d = fmaf(qv.x, kf.x, fmaf(qv.y, kf.y, fmaf(qv.z, kf.z, qv.w * kf.w)));
        const float s = lane_sum(d) * scale;
        const float nm = fmaxf(m, s), corr = expf(m - nm), e = expf(s - nm);
        l = l * corr + e;
        m = nm;
        a0 = fmaf(a0, corr, e * vf.x);
        a1 = fmaf(a1, corr, e * vf.y);
        a2 = fmaf(a2, corr, e * vf.z);
        a3 = fmaf(a3, corr, e * vf.w);
    }

    __shared__ float sh[kWarps][kWidth], sm[kWarps], sl[kWarps], sw[kWarps];
    sh[warp][4 * lane + 0] = a0;
    sh[warp][4 * lane + 1] = a1;
    sh[warp][4 * lane + 2] = a2;
    sh[warp][4 * lane + 3] = a3;
    if (lane == 0) { sm[warp] = m; sl[warp] = l; }
    __syncthreads();
    if (tid == 0) {
        float mx = sm[0], denom = 0.0f;
#pragma unroll
        for (int w = 1; w < kWarps; ++w) mx = fmaxf(mx, sm[w]);
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            sw[w] = (sm[w] > -INFINITY) ? expf(sm[w] - mx) : 0.0f;
            denom += sl[w] * sw[w];
        }
        sl[0] = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    }
    __syncthreads();
    if (tid < kWidth) {
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) v += sh[w][tid] * sw[w];
        float res = v * sl[0];
        if (attn_gate != nullptr) {
            const float g = attn_gate[qoff + tid];
            res *= 1.0f / (1.0f + expf(-g));
        }
        out[qoff + tid] = res;
    }
}

namespace detail {
template <KvCacheFmt FMT, bool IS_SWA>
inline void dispatch_paged_batched_decode_impl(
    const float* q, const void* cache_k, const void* cache_v,
    const float* attn_gate, float* out,
    const int* d_slot_ids, const int* d_slot_pos,
    const int* d_page_tables, int max_pages_per_slot, int page_size,
    int B, int n_head, int n_kv, int head_dim,
    int sw_win, int swa_cap, float scale, bool fast_ex2, cudaStream_t stream) {
    if (n_kv > 0 && (n_head / n_kv) == 16 && head_dim == 128) {
        const dim3 grid(static_cast<unsigned>(n_kv), static_cast<unsigned>(B));
        if (fast_ex2) {
            k_gqa16_paged_batched_decode<FMT, IS_SWA, true><<<grid, 256, 0, stream>>>(
                q, cache_k, cache_v, attn_gate, out, d_slot_ids, d_slot_pos,
                d_page_tables, max_pages_per_slot, page_size,
                n_head, n_kv, head_dim, sw_win, swa_cap, scale);
        } else {
            k_gqa16_paged_batched_decode<FMT, IS_SWA, false><<<grid, 256, 0, stream>>>(
                q, cache_k, cache_v, attn_gate, out, d_slot_ids, d_slot_pos,
                d_page_tables, max_pages_per_slot, page_size,
                n_head, n_kv, head_dim, sw_win, swa_cap, scale);
        }
    } else {
        const dim3 grid(static_cast<unsigned>(n_head), static_cast<unsigned>(B));
        k_gqa_paged_batched_decode_w<FMT, IS_SWA><<<grid, 256, 0, stream>>>(
            q, cache_k, cache_v, attn_gate, out, d_slot_ids, d_slot_pos,
            d_page_tables, max_pages_per_slot, page_size,
            n_head, n_kv, head_dim, sw_win, swa_cap, scale);
    }
}
} // namespace detail

inline void launch_gqa_paged_batched_decode(
    KvCacheFmt fmt,
    const float* q,
    const void* cache_k,
    const void* cache_v,
    const float* attn_gate,
    float* out,
    const int* d_slot_ids,
    const int* d_slot_pos,
    const int* d_page_tables,
    int max_pages_per_slot,
    int page_size,
    int B, int n_head, int n_kv, int head_dim,
    int sw_win, int swa_cap, float scale,
    bool fast_ex2,
    cudaStream_t stream) {
    if (B <= 0 || n_head <= 0 || n_kv <= 0) return;
    if (swa_cap > 0) {
        switch (fmt) {
            case KvCacheFmt::Fp16:
                detail::dispatch_paged_batched_decode_impl<KvCacheFmt::Fp16, true>(
                    q, cache_k, cache_v, attn_gate, out, d_slot_ids, d_slot_pos,
                    d_page_tables, max_pages_per_slot, page_size,
                    B, n_head, n_kv, head_dim, sw_win, swa_cap, scale, fast_ex2, stream);
                break;
            case KvCacheFmt::Q8_0:
                detail::dispatch_paged_batched_decode_impl<KvCacheFmt::Q8_0, true>(
                    q, cache_k, cache_v, attn_gate, out, d_slot_ids, d_slot_pos,
                    d_page_tables, max_pages_per_slot, page_size,
                    B, n_head, n_kv, head_dim, sw_win, swa_cap, scale, fast_ex2, stream);
                break;
            case KvCacheFmt::Q5_0:
                detail::dispatch_paged_batched_decode_impl<KvCacheFmt::Q5_0, true>(
                    q, cache_k, cache_v, attn_gate, out, d_slot_ids, d_slot_pos,
                    d_page_tables, max_pages_per_slot, page_size,
                    B, n_head, n_kv, head_dim, sw_win, swa_cap, scale, fast_ex2, stream);
                break;
            case KvCacheFmt::Q4_0:
                detail::dispatch_paged_batched_decode_impl<KvCacheFmt::Q4_0, true>(
                    q, cache_k, cache_v, attn_gate, out, d_slot_ids, d_slot_pos,
                    d_page_tables, max_pages_per_slot, page_size,
                    B, n_head, n_kv, head_dim, sw_win, swa_cap, scale, fast_ex2, stream);
                break;
            case KvCacheFmt::Q4_1:
                detail::dispatch_paged_batched_decode_impl<KvCacheFmt::Q4_1, true>(
                    q, cache_k, cache_v, attn_gate, out, d_slot_ids, d_slot_pos,
                    d_page_tables, max_pages_per_slot, page_size,
                    B, n_head, n_kv, head_dim, sw_win, swa_cap, scale, fast_ex2, stream);
                break;
            case KvCacheFmt::NvFp4:
                detail::dispatch_paged_batched_decode_impl<KvCacheFmt::NvFp4, true>(
                    q, cache_k, cache_v, attn_gate, out, d_slot_ids, d_slot_pos,
                    d_page_tables, max_pages_per_slot, page_size,
                    B, n_head, n_kv, head_dim, sw_win, swa_cap, scale, fast_ex2, stream);
                break;
        }
    } else {
        switch (fmt) {
            case KvCacheFmt::Fp16:
                detail::dispatch_paged_batched_decode_impl<KvCacheFmt::Fp16, false>(
                    q, cache_k, cache_v, attn_gate, out, d_slot_ids, d_slot_pos,
                    d_page_tables, max_pages_per_slot, page_size,
                    B, n_head, n_kv, head_dim, sw_win, swa_cap, scale, fast_ex2, stream);
                break;
            case KvCacheFmt::Q8_0:
                detail::dispatch_paged_batched_decode_impl<KvCacheFmt::Q8_0, false>(
                    q, cache_k, cache_v, attn_gate, out, d_slot_ids, d_slot_pos,
                    d_page_tables, max_pages_per_slot, page_size,
                    B, n_head, n_kv, head_dim, sw_win, swa_cap, scale, fast_ex2, stream);
                break;
            case KvCacheFmt::Q5_0:
                detail::dispatch_paged_batched_decode_impl<KvCacheFmt::Q5_0, false>(
                    q, cache_k, cache_v, attn_gate, out, d_slot_ids, d_slot_pos,
                    d_page_tables, max_pages_per_slot, page_size,
                    B, n_head, n_kv, head_dim, sw_win, swa_cap, scale, fast_ex2, stream);
                break;
            case KvCacheFmt::Q4_0:
                detail::dispatch_paged_batched_decode_impl<KvCacheFmt::Q4_0, false>(
                    q, cache_k, cache_v, attn_gate, out, d_slot_ids, d_slot_pos,
                    d_page_tables, max_pages_per_slot, page_size,
                    B, n_head, n_kv, head_dim, sw_win, swa_cap, scale, fast_ex2, stream);
                break;
            case KvCacheFmt::Q4_1:
                detail::dispatch_paged_batched_decode_impl<KvCacheFmt::Q4_1, false>(
                    q, cache_k, cache_v, attn_gate, out, d_slot_ids, d_slot_pos,
                    d_page_tables, max_pages_per_slot, page_size,
                    B, n_head, n_kv, head_dim, sw_win, swa_cap, scale, fast_ex2, stream);
                break;
            case KvCacheFmt::NvFp4:
                detail::dispatch_paged_batched_decode_impl<KvCacheFmt::NvFp4, false>(
                    q, cache_k, cache_v, attn_gate, out, d_slot_ids, d_slot_pos,
                    d_page_tables, max_pages_per_slot, page_size,
                    B, n_head, n_kv, head_dim, sw_win, swa_cap, scale, fast_ex2, stream);
                break;
        }
    }
}

// ============================================================================
// Wave-3A Optimization Kernels:
//   A) Fused RMSNorm -> Q8_1 and Residual + RMSNorm(post) + RMSNorm(pre) -> Q8_1
//   B) GPU Batched Embedding Gather (BF16 / Q8_0 / F16 / F32, GPU or host-mapped)
// ============================================================================

// Register-only float4-vectorized RMSNorm -> Q8_1 (1024 threads, 0 SMEM for x, 8-lane sub-warp quant, PDL).
// Requires (n_embd & 127) == 0, n_embd <= kBlock * kMaxV4 * 4, and 16B-aligned float pointers.
template <int kBlock, int kMaxV4>
__global__ void __launch_bounds__(kBlock) k_rmsnorm_q8_1_vec4(
    const float* GLIMMER_PDL_RESTRICT x,
    const float* __restrict__ w,
    float* GLIMMER_PDL_RESTRICT out_norm,
    Q81BlockRaw* GLIMMER_PDL_RESTRICT out_q8_1,
    int n_embd,
    float eps) {
    constexpr int kWarps = kBlock >> 5;
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n4 = n_embd >> 2;
    const int n_blks = n_embd >> 5;
    const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(n_embd);
    const float4* xr4 = reinterpret_cast<const float4*>(x + row_off);
    const float4* wr4 = reinterpret_cast<const float4*>(w);
    float4* yr4 = (out_norm != nullptr) ? reinterpret_cast<float4*>(out_norm + row_off) : nullptr;
    Q81BlockRaw* q_row = (out_q8_1 != nullptr) ? (out_q8_1 + static_cast<size_t>(row) * static_cast<size_t>(n_blks)) : nullptr;

    __shared__ float warp_sum[kWarps];
    float4 xreg[kMaxV4];

    pdl::wait();
    pdl::trigger();

    float sq_sum = 0.0f;
#pragma unroll
    for (int k = 0; k < kMaxV4; ++k) {
        const int idx = tid + k * kBlock;
        if (idx < n4) {
            const float4 v = pdl::ld_act(xr4 + idx);
            xreg[k] = v;
            sq_sum = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq_sum))));
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) sq_sum += __shfl_xor_sync(0xffffffffu, sq_sum, d);
    if (lane == 0) warp_sum[warp] = sq_sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < kWarps) ? warp_sum[lane] : 0.0f;
#pragma unroll
        for (int d = (kWarps >> 1); d > 0; d >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, d);
        __syncwarp();
        if (lane == 0) warp_sum[0] = rsqrtf(tot / static_cast<float>(n_embd) + eps);
    }
    __syncthreads();
    const float inv = warp_sum[0];

#pragma unroll
    for (int k = 0; k < kMaxV4; ++k) {
        const int idx = tid + k * kBlock;
        if (idx < n4) {
            const float4 wv = __ldg(wr4 + idx);
            const float4 u = xreg[k];
            const float4 v = make_float4(u.x * inv * wv.x, u.y * inv * wv.y,
                                         u.z * inv * wv.z, u.w * inv * wv.w);
            if (yr4 != nullptr) yr4[idx] = v;
            if (q_row != nullptr) q81_quant_subwarp4_write(v, lane, q_row + (idx >> 3));
        }
    }
}

// Register-only float4-vectorized Post-Branch RMSNorm + Residual Add + Pre-Next RMSNorm -> Q8_1 (PDL).
// Zero 32 KiB SMEM staging for n_embd <= 8192, 1024 threads (2 float4/thread on n_embd=6656), 8-lane sub-warp quant.
template <int kBlock, int kMaxV4>
__global__ void __launch_bounds__(kBlock) k_residual_rmsnorm_q8_1_vec4(
    float* GLIMMER_PDL_RESTRICT res,
    const float* GLIMMER_PDL_RESTRICT branch,
    const float* __restrict__ post_w,
    const float* __restrict__ next_w,
    float* GLIMMER_PDL_RESTRICT out_norm,
    Q81BlockRaw* GLIMMER_PDL_RESTRICT out_q8_1,
    int n_embd,
    float post_eps,
    float pre_eps) {
    constexpr int kWarps = kBlock >> 5;
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n4 = n_embd >> 2;
    const int n_blks = n_embd >> 5;
    const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(n_embd);
    float4* rr4 = reinterpret_cast<float4*>(res + row_off);
    const float4* br4 = reinterpret_cast<const float4*>(branch + row_off);
    const float4* pw4 = reinterpret_cast<const float4*>(post_w);
    const float4* nw4 = reinterpret_cast<const float4*>(next_w);
    float4* yr4 = (out_norm != nullptr) ? reinterpret_cast<float4*>(out_norm + row_off) : nullptr;
    Q81BlockRaw* q_row = (out_q8_1 != nullptr) ? (out_q8_1 + static_cast<size_t>(row) * static_cast<size_t>(n_blks)) : nullptr;

    __shared__ float warp_sum_b[kWarps];
    __shared__ float warp_sum_r[kWarps];
    float4 reg[kMaxV4];

    pdl::wait();
    pdl::trigger();

    // 1. Load branch once (LDG.128) + RMSNorm sum (post_eps)
    float bsum = 0.0f;
#pragma unroll
    for (int k = 0; k < kMaxV4; ++k) {
        const int idx = tid + k * kBlock;
        if (idx < n4) {
            const float4 b = pdl::ld_act(br4 + idx);
            reg[k] = b;
            bsum = fmaf(b.x, b.x, fmaf(b.y, b.y, fmaf(b.z, b.z, fmaf(b.w, b.w, bsum))));
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) bsum += __shfl_xor_sync(0xffffffffu, bsum, d);
    if (lane == 0) warp_sum_b[warp] = bsum;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < kWarps) ? warp_sum_b[lane] : 0.0f;
#pragma unroll
        for (int d = (kWarps >> 1); d > 0; d >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, d);
        __syncwarp();
        if (lane == 0) warp_sum_b[0] = rsqrtf(tot / static_cast<float>(n_embd) + post_eps);
    }
    __syncthreads();
    const float binv = warp_sum_b[0];

    // 2. Update res in-place (LDG.128 + STG.128), keep updated u in reg[k], accumulate rsum (pre_eps)
    float rsum = 0.0f;
#pragma unroll
    for (int k = 0; k < kMaxV4; ++k) {
        const int idx = tid + k * kBlock;
        if (idx < n4) {
            const float4 r = pdl::ld_act(rr4 + idx);
            const float4 pw = __ldg(pw4 + idx);
            const float4 b = reg[k];
            const float4 u = make_float4(fmaf(b.x * binv, pw.x, r.x),
                                         fmaf(b.y * binv, pw.y, r.y),
                                         fmaf(b.z * binv, pw.z, r.z),
                                         fmaf(b.w * binv, pw.w, r.w));
            rr4[idx] = u;
            reg[k] = u;
            rsum = fmaf(u.x, u.x, fmaf(u.y, u.y, fmaf(u.z, u.z, fmaf(u.w, u.w, rsum))));
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) rsum += __shfl_xor_sync(0xffffffffu, rsum, d);
    if (lane == 0) warp_sum_r[warp] = rsum;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < kWarps) ? warp_sum_r[lane] : 0.0f;
#pragma unroll
        for (int d = (kWarps >> 1); d > 0; d >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, d);
        __syncwarp();
        if (lane == 0) warp_sum_r[0] = rsqrtf(tot / static_cast<float>(n_embd) + pre_eps);
    }
    __syncthreads();
    const float rinv = warp_sum_r[0];

    // 3. Emit optional out_norm (STG.128) + 8-lane sub-warp Q8_1 quant (1 div/block + STG.U32)
#pragma unroll
    for (int k = 0; k < kMaxV4; ++k) {
        const int idx = tid + k * kBlock;
        if (idx < n4) {
            const float4 nw = __ldg(nw4 + idx);
            const float4 u = reg[k];
            const float4 v = make_float4(u.x * rinv * nw.x, u.y * rinv * nw.y,
                                         u.z * rinv * nw.z, u.w * rinv * nw.w);
            if (yr4 != nullptr) yr4[idx] = v;
            if (q_row != nullptr) q81_quant_subwarp4_write(v, lane, q_row + (idx >> 3));
        }
    }
}

// Fused RMSNorm + optional FP32 out_norm + direct warp-shuffle Q8_1 output (1 warp = 32 elements = 1 block).
// Grid: (T), Block: 512 (16 warps). Uses 32 KiB static SMEM for n_embd <= 8192 (zero re-reads of x).
__global__ void __launch_bounds__(512) k_rmsnorm_q8_1(
    const float* GLIMMER_PDL_RESTRICT x,
    const float* __restrict__ w,
    float* GLIMMER_PDL_RESTRICT out_norm,
    Q81BlockRaw* GLIMMER_PDL_RESTRICT out_q8_1,
    int n_embd,
    float eps) {
    constexpr int kBlock = 512;
    constexpr int kWarps = 16;
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(n_embd);
    const float* xr = x + row_off;

    __shared__ float s_u[8192];
    __shared__ float warp_sum[kWarps];

    pdl::wait();
    pdl::trigger();

    const bool use_smem = (n_embd <= 8192);
    const int n_blks = n_embd >> 5;

    float sq_sum = 0.0f;
    for (int blk = warp; blk < n_blks; blk += kWarps) {
        const int c = (blk << 5) + lane;
        const float v = pdl::ld_act(xr + c);
        if (use_smem) s_u[c] = v;
        sq_sum = fmaf(v, v, sq_sum);
    }
    for (int c = (n_blks << 5) + tid; c < n_embd; c += kBlock) {
        const float v = pdl::ld_act(xr + c);
        if (use_smem) s_u[c] = v;
        sq_sum = fmaf(v, v, sq_sum);
    }

#pragma unroll
    for (int d = 16; d > 0; d >>= 1) sq_sum += __shfl_xor_sync(0xffffffffu, sq_sum, d);
    if (lane == 0) warp_sum[warp] = sq_sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < kWarps) ? warp_sum[lane] : 0.0f;
#pragma unroll
        for (int d = 8; d > 0; d >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, d);
        __syncwarp();
        if (lane == 0) warp_sum[0] = rsqrtf(tot / static_cast<float>(n_embd) + eps);
    }
    __syncthreads();
    const float inv = warp_sum[0];

    const bool emit_q8 = (out_q8_1 != nullptr && (n_embd & 31) == 0);
    for (int blk = warp; blk < n_blks; blk += kWarps) {
        const int c = (blk << 5) + lane;
        const float u = use_smem ? s_u[c] : pdl::ld_act(xr + c);
        const float v = u * inv * __ldg(w + c);
        if (out_norm != nullptr) out_norm[row_off + c] = v;
        if (emit_q8) {
            const size_t q_blk = static_cast<size_t>(row) * static_cast<size_t>(n_blks) + static_cast<size_t>(blk);
            q81_quant_warp_write(v, lane, out_q8_1 + q_blk);
        }
    }
    if (out_norm != nullptr) {
        for (int c = (n_blks << 5) + tid; c < n_embd; c += kBlock) {
            const float u = use_smem ? s_u[c] : pdl::ld_act(xr + c);
            out_norm[row_off + c] = u * inv * __ldg(w + c);
        }
    }
}

// Fused Post-Branch RMSNorm(post_eps) + Residual Add + Pre-Next RMSNorm(pre_eps) + direct Q8_1 quantizer.
// Eliminates separate k_quantize_q8_1 launches across all 52 layers (104 launches/token).
// Grid: (T), Block: 512 (16 warps, 1 warp = 32 elements = 1 Q81BlockRaw).
// Reuses a single 32 KiB SMEM buffer for branch -> updated res (1 global read of branch, 1 read+write of res).
__global__ void __launch_bounds__(512) k_residual_rmsnorm_q8_1(
    float* GLIMMER_PDL_RESTRICT res,
    const float* GLIMMER_PDL_RESTRICT branch,
    const float* __restrict__ post_w,
    const float* __restrict__ next_w,
    float* GLIMMER_PDL_RESTRICT out_norm,
    Q81BlockRaw* GLIMMER_PDL_RESTRICT out_q8_1,
    int n_embd,
    float post_eps,
    float pre_eps) {
    constexpr int kBlock = 512;
    constexpr int kWarps = 16;
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(n_embd);
    float* rr = res + row_off;
    const float* br = branch + row_off;

    __shared__ float s_u[8192];
    __shared__ float warp_sum_b[kWarps];
    __shared__ float warp_sum_r[kWarps];

    pdl::wait();
    pdl::trigger();

    const bool use_smem = (n_embd <= 8192);
    const int n_blks = n_embd >> 5;

    // 1. Load branch once + RMSNorm sum (post_eps = 1e-8f)
    float bsum = 0.0f;
    for (int blk = warp; blk < n_blks; blk += kWarps) {
        const int c = (blk << 5) + lane;
        const float b = pdl::ld_act(br + c);
        if (use_smem) s_u[c] = b;
        bsum = fmaf(b, b, bsum);
    }
    for (int c = (n_blks << 5) + tid; c < n_embd; c += kBlock) {
        const float b = pdl::ld_act(br + c);
        if (use_smem) s_u[c] = b;
        bsum = fmaf(b, b, bsum);
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) bsum += __shfl_xor_sync(0xffffffffu, bsum, d);
    if (lane == 0) warp_sum_b[warp] = bsum;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < kWarps) ? warp_sum_b[lane] : 0.0f;
#pragma unroll
        for (int d = 8; d > 0; d >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, d);
        __syncwarp();
        if (lane == 0) warp_sum_b[0] = rsqrtf(tot / static_cast<float>(n_embd) + post_eps);
    }
    __syncthreads();
    const float binv = warp_sum_b[0];

    // 2. Update res in-place (res += branch * binv * post_w), overwrite s_u with u, accumulate rsum (pre_eps = 1e-5f)
    float rsum = 0.0f;
    for (int blk = warp; blk < n_blks; blk += kWarps) {
        const int c = (blk << 5) + lane;
        const float b = use_smem ? s_u[c] : pdl::ld_act(br + c);
        const float u = pdl::ld_act(rr + c) + b * binv * __ldg(post_w + c);
        rr[c] = u;
        if (use_smem) s_u[c] = u;
        rsum = fmaf(u, u, rsum);
    }
    for (int c = (n_blks << 5) + tid; c < n_embd; c += kBlock) {
        const float b = use_smem ? s_u[c] : pdl::ld_act(br + c);
        const float u = pdl::ld_act(rr + c) + b * binv * __ldg(post_w + c);
        rr[c] = u;
        if (use_smem) s_u[c] = u;
        rsum = fmaf(u, u, rsum);
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) rsum += __shfl_xor_sync(0xffffffffu, rsum, d);
    if (lane == 0) warp_sum_r[warp] = rsum;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < kWarps) ? warp_sum_r[lane] : 0.0f;
#pragma unroll
        for (int d = 8; d > 0; d >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, d);
        __syncwarp();
        if (lane == 0) warp_sum_r[0] = rsqrtf(tot / static_cast<float>(n_embd) + pre_eps);
    }
    __syncthreads();
    const float rinv = warp_sum_r[0];

    // 3. Emit optional out_norm + direct Q8_1 quantized blocks (1 div/warp)
    const bool emit_q8 = (out_q8_1 != nullptr && (n_embd & 31) == 0);
    for (int blk = warp; blk < n_blks; blk += kWarps) {
        const int c = (blk << 5) + lane;
        const float u = use_smem ? s_u[c] : pdl::ld_act(rr + c);
        const float v = u * rinv * __ldg(next_w + c);
        if (out_norm != nullptr) out_norm[row_off + c] = v;
        if (emit_q8) {
            const size_t q_blk = static_cast<size_t>(row) * static_cast<size_t>(n_blks) + static_cast<size_t>(blk);
            q81_quant_warp_write(v, lane, out_q8_1 + q_blk);
        }
    }
    if (out_norm != nullptr) {
        for (int c = (n_blks << 5) + tid; c < n_embd; c += kBlock) {
            const float u = use_smem ? s_u[c] : pdl::ld_act(rr + c);
            out_norm[row_off + c] = u * rinv * __ldg(next_w + c);
        }
    }
}

inline void launch_rmsnorm_q8_1(
    const float* x, const float* w,
    float* out_norm, Q81BlockRaw* out_q8_1,
    int T, int n_embd, float eps, cudaStream_t s) {
    if (T <= 0 || n_embd <= 0) return;
    const bool a16 = ((n_embd & 127) == 0) &&
                     ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
                     ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u) &&
                     (out_norm == nullptr || ((reinterpret_cast<uintptr_t>(out_norm) & 15u) == 0u));
    if (a16 && n_embd <= 8192) {
        pdl::launch(k_rmsnorm_q8_1_vec4<1024, 2>, dim3(static_cast<unsigned>(T)),
                    dim3(1024), 0, s, x, w, out_norm, out_q8_1, n_embd, eps);
        return;
    }
    pdl::launch(k_rmsnorm_q8_1, dim3(static_cast<unsigned>(T)),
                dim3(512), 0, s, x, w, out_norm, out_q8_1, n_embd, eps);
}

inline void launch_residual_rmsnorm_q8_1(
    float* res, const float* branch,
    const float* post_w, const float* next_w,
    float* out_norm, Q81BlockRaw* out_q8_1,
    int T, int n_embd, float post_eps, float pre_eps, cudaStream_t s) {
    if (T <= 0 || n_embd <= 0) return;
    const bool a16 = ((n_embd & 127) == 0) &&
                     ((reinterpret_cast<uintptr_t>(res) & 15u) == 0u) &&
                     ((reinterpret_cast<uintptr_t>(branch) & 15u) == 0u) &&
                     ((reinterpret_cast<uintptr_t>(post_w) & 15u) == 0u) &&
                     ((reinterpret_cast<uintptr_t>(next_w) & 15u) == 0u) &&
                     (out_norm == nullptr || ((reinterpret_cast<uintptr_t>(out_norm) & 15u) == 0u));
    if (a16 && n_embd <= 8192) {
        pdl::launch(k_residual_rmsnorm_q8_1_vec4<1024, 2>, dim3(static_cast<unsigned>(T)),
                    dim3(1024), 0, s, res, branch, post_w, next_w, out_norm, out_q8_1, n_embd, post_eps, pre_eps);
        return;
    }
    pdl::launch(k_residual_rmsnorm_q8_1, dim3(static_cast<unsigned>(T)),
                dim3(512), 0, s, res, branch, post_w, next_w, out_norm, out_q8_1, n_embd, post_eps, pre_eps);
}

inline void launch_residual_rmsnorm_q8_1(
    float* res, const float* branch,
    const float* post_w, const float* next_w,
    float* out_norm, Q81BlockRaw* out_q8_1,
    int T, int n_embd, float eps, cudaStream_t s) {
    launch_residual_rmsnorm_q8_1(
        res, branch, post_w, next_w, out_norm, out_q8_1, T, n_embd, 1e-8f, eps, s);
}

// Fixed 512-thread block reduction shared by the opt-in control-vector residual kernel.
__device__ __forceinline__ float glimmer_cvec_block_sum(float v, float* warp_sums, int lane, int warp) {
    constexpr int kWarps = 16;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
    if (lane == 0) warp_sums[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < kWarps) ? warp_sums[lane] : 0.0f;
#pragma unroll
        for (int d = 8; d > 0; d >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, d);
        __syncwarp();
        if (lane == 0) warp_sums[0] = tot;
    }
    __syncthreads();
    return warp_sums[0];
}

// Opt-in control-vector residual path: post-branch RMSNorm + residual add + per-layer projection/add
// + next RMSNorm (+ optional direct Q8_1 output).  Default launch path above is untouched.
// project: res <- res - s_l (res . dir_l) dir_l  (dir_l unit, s_l its norm)
// add:     res <- res + dir_l                     (dir_l already scaled by the file scale)
__global__ void __launch_bounds__(512) k_residual_cvec_rmsnorm_q8_1(
    float* GLIMMER_PDL_RESTRICT res,
    const float* GLIMMER_PDL_RESTRICT branch,
    const float* __restrict__ post_w,
    const float* __restrict__ next_w,
    float* GLIMMER_PDL_RESTRICT out_norm,
    Q81BlockRaw* GLIMMER_PDL_RESTRICT out_q8_1,
    int n_embd, float post_eps, float pre_eps,
    const float* __restrict__ cvec_dir, float cvec_s_l, int cvec_project) {
    constexpr int kWarps = 16;
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_blks = n_embd >> 5;
    const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(n_embd);
    const bool use_smem = (n_embd <= 8192);

    __shared__ float s_u[8192];
    __shared__ float warp_b[kWarps];
    __shared__ float warp_d[kWarps];
    __shared__ float warp_r[kWarps];

    pdl::wait();
    pdl::trigger();

    // 1. Branch RMSNorm (post_eps) into s_u.
    float bsum = 0.0f;
    for (int blk = warp; blk < n_blks; blk += kWarps) {
        const int c = (blk << 5) + lane;
        const float b = pdl::ld_act(branch + row_off + c);
        if (use_smem) s_u[c] = b;
        bsum = fmaf(b, b, bsum);
    }
    const float binv = rsqrtf(glimmer_cvec_block_sum(bsum, warp_b, lane, warp) /
                              static_cast<float>(n_embd) + post_eps);

    // 2. Residual add into res; keep updated residual in s_u; accumulate dot with dir_l for projection.
    float dot = 0.0f;
    for (int blk = warp; blk < n_blks; blk += kWarps) {
        const int c = (blk << 5) + lane;
        const float b = use_smem ? s_u[c] : pdl::ld_act(branch + row_off + c);
        const float u = pdl::ld_act(res + row_off + c) + b * binv * __ldg(post_w + c);
        res[row_off + c] = u;
        if (use_smem) s_u[c] = u;
        if (cvec_project) dot = fmaf(u, __ldg(cvec_dir + c), dot);
    }
    const float proj = cvec_project
                           ? glimmer_cvec_block_sum(dot, warp_d, lane, warp) * cvec_s_l
                           : 0.0f;

    // 3. Apply the control vector in place on res and accumulate the next RMSNorm sum.
    float rsum = 0.0f;
    for (int blk = warp; blk < n_blks; blk += kWarps) {
        const int c = (blk << 5) + lane;
        float u = use_smem ? s_u[c] : pdl::ld_act(res + row_off + c);
        if (cvec_project) u = fmaf(-proj, __ldg(cvec_dir + c), u);
        else u = u + __ldg(cvec_dir + c);
        res[row_off + c] = u;
        if (use_smem) s_u[c] = u;
        rsum = fmaf(u, u, rsum);
    }
    const float rinv = rsqrtf(glimmer_cvec_block_sum(rsum, warp_r, lane, warp) /
                              static_cast<float>(n_embd) + pre_eps);

    // 4. Emit optional out_norm and direct Q8_1 blocks.
    const bool emit_q8 = (out_q8_1 != nullptr && (n_embd & 31) == 0);
    for (int blk = warp; blk < n_blks; blk += kWarps) {
        const int c = (blk << 5) + lane;
        const float u = use_smem ? s_u[c] : pdl::ld_act(res + row_off + c);
        const float v = u * rinv * __ldg(next_w + c);
        if (out_norm != nullptr) out_norm[row_off + c] = v;
        if (emit_q8) {
            const size_t q_blk = static_cast<size_t>(row) * static_cast<size_t>(n_blks) +
                                 static_cast<size_t>(blk);
            q81_quant_warp_write(v, lane, out_q8_1 + q_blk);
        }
    }
}

inline void launch_residual_cvec_rmsnorm(
    float* res, const float* branch,
    const float* post_w, const float* next_w,
    float* out_norm, Q81BlockRaw* out_q8_1,
    int T, int n_embd, float post_eps, float pre_eps,
    const float* cvec_dir, float cvec_s_l, int cvec_project, cudaStream_t s) {
    if (T <= 0 || n_embd <= 0) return;
    pdl::launch(k_residual_cvec_rmsnorm_q8_1, dim3(static_cast<unsigned>(T)),
                dim3(512), 0, s, res, branch, post_w, next_w, out_norm, out_q8_1,
                n_embd, post_eps, pre_eps, cvec_dir, cvec_s_l, cvec_project);
}

// GPU Batched Embedding Gather (supports GPU-resident or cudaHostRegisterMapped pinned-host table).
// Supported GGUF qtypes: F32(0), F16(1), Q8_0(8), BF16(30).
// Out-of-range / negative token IDs (e.g. padding slots in C64 buckets) safely emit zero rows.
__global__ void __launch_bounds__(256) k_gather_embed_f32_bf16(
    const uint16_t* __restrict__ emb_table,
    const int32_t* __restrict__ d_tok_ids,
    float* __restrict__ out_f32,
    int n_embd,
    int vocab_size) {
    const int row = static_cast<int>(blockIdx.x);
    const int col_base = static_cast<int>(blockIdx.y) * 256;
    const int tid = static_cast<int>(threadIdx.x);
    const int tok = d_tok_ids[row];
    float* dst_row = out_f32 + static_cast<size_t>(row) * static_cast<size_t>(n_embd);

    const bool valid = (tok >= 0 && tok < vocab_size);
    const bool vec_ok = ((n_embd & 3) == 0) &&
                        ((reinterpret_cast<uintptr_t>(emb_table) & 7u) == 0) &&
                        ((reinterpret_cast<uintptr_t>(out_f32) & 15u) == 0);
    if (vec_ok) {
        const int col4 = static_cast<int>(blockIdx.y) * 256 + tid;
        const int n4 = n_embd >> 2;
        if (col4 >= n4) return;
        if (!valid) {
            reinterpret_cast<float4*>(dst_row)[col4] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            return;
        }
        const uint2* src4 = reinterpret_cast<const uint2*>(
            emb_table + static_cast<size_t>(tok) * static_cast<size_t>(n_embd));
        const uint2 u = src4[col4];
        const float4 out4 = make_float4(
            __uint_as_float((u.x & 0xFFFFu) << 16),
            __uint_as_float(u.x & 0xFFFF0000u),
            __uint_as_float((u.y & 0xFFFFu) << 16),
            __uint_as_float(u.y & 0xFFFF0000u));
        reinterpret_cast<float4*>(dst_row)[col4] = out4;
        return;
    }

    const int col = col_base + tid;
    if (col >= n_embd) return;
    if (!valid) {
        dst_row[col] = 0.0f;
        return;
    }
    const uint16_t raw = emb_table[static_cast<size_t>(tok) * static_cast<size_t>(n_embd) + static_cast<size_t>(col)];
    dst_row[col] = __uint_as_float(static_cast<uint32_t>(raw) << 16);
}

__global__ void __launch_bounds__(256) k_gather_embed_f32_f16(
    const __half* __restrict__ emb_table,
    const int32_t* __restrict__ d_tok_ids,
    float* __restrict__ out_f32,
    int n_embd,
    int vocab_size) {
    const int row = static_cast<int>(blockIdx.x);
    const int col_base = static_cast<int>(blockIdx.y) * 256;
    const int tid = static_cast<int>(threadIdx.x);
    const int tok = d_tok_ids[row];
    float* dst_row = out_f32 + static_cast<size_t>(row) * static_cast<size_t>(n_embd);

    const bool valid = (tok >= 0 && tok < vocab_size);
    const bool vec_ok = ((n_embd & 3) == 0) &&
                        ((reinterpret_cast<uintptr_t>(emb_table) & 7u) == 0) &&
                        ((reinterpret_cast<uintptr_t>(out_f32) & 15u) == 0);
    if (vec_ok) {
        const int col4 = static_cast<int>(blockIdx.y) * 256 + tid;
        const int n4 = n_embd >> 2;
        if (col4 >= n4) return;
        if (!valid) {
            reinterpret_cast<float4*>(dst_row)[col4] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            return;
        }
        const uint2* src4 = reinterpret_cast<const uint2*>(
            emb_table + static_cast<size_t>(tok) * static_cast<size_t>(n_embd));
        const uint2 u = src4[col4];
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
        reinterpret_cast<float4*>(dst_row)[col4] = make_float4(f0.x, f0.y, f1.x, f1.y);
        return;
    }

    const int col = col_base + tid;
    if (col >= n_embd) return;
    if (!valid) {
        dst_row[col] = 0.0f;
        return;
    }
    dst_row[col] = __half2float(emb_table[static_cast<size_t>(tok) * static_cast<size_t>(n_embd) + static_cast<size_t>(col)]);
}

__global__ void __launch_bounds__(256) k_gather_embed_f32_f32(
    const float* __restrict__ emb_table,
    const int32_t* __restrict__ d_tok_ids,
    float* __restrict__ out_f32,
    int n_embd,
    int vocab_size) {
    const int row = static_cast<int>(blockIdx.x);
    const int col_base = static_cast<int>(blockIdx.y) * 256;
    const int tid = static_cast<int>(threadIdx.x);
    const int tok = d_tok_ids[row];
    float* dst_row = out_f32 + static_cast<size_t>(row) * static_cast<size_t>(n_embd);

    const bool valid = (tok >= 0 && tok < vocab_size);
    const bool vec_ok = ((n_embd & 3) == 0) &&
                        ((reinterpret_cast<uintptr_t>(emb_table) & 15u) == 0) &&
                        ((reinterpret_cast<uintptr_t>(out_f32) & 15u) == 0);
    if (vec_ok) {
        const int col4 = static_cast<int>(blockIdx.y) * 256 + tid;
        const int n4 = n_embd >> 2;
        if (col4 >= n4) return;
        if (!valid) {
            reinterpret_cast<float4*>(dst_row)[col4] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            return;
        }
        const float4* src4 = reinterpret_cast<const float4*>(
            emb_table + static_cast<size_t>(tok) * static_cast<size_t>(n_embd));
        reinterpret_cast<float4*>(dst_row)[col4] = src4[col4];
        return;
    }

    const int col = col_base + tid;
    if (col >= n_embd) return;
    dst_row[col] = valid ? emb_table[static_cast<size_t>(tok) * static_cast<size_t>(n_embd) + static_cast<size_t>(col)] : 0.0f;
}

// Q8_0 (34 bytes per 32 elements: 2-byte FP16 scale d + 32 int8 quants).
// 1 warp (32 lanes) = 1 Q8_0 block -> fully coalesced 32-B read + 128-B store, zero misalignment traps.
__global__ void __launch_bounds__(256) k_gather_embed_f32_q8_0(
    const uint8_t* __restrict__ emb_table,
    const int32_t* __restrict__ d_tok_ids,
    float* __restrict__ out_f32,
    int n_embd,
    int vocab_size) {
    const int row = static_cast<int>(blockIdx.x);
    const int blk = static_cast<int>(blockIdx.y) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int n_blks = n_embd >> 5;
    if (blk >= n_blks) return;

    const int tok = d_tok_ids[row];
    float* dst = out_f32 + static_cast<size_t>(row) * static_cast<size_t>(n_embd) + static_cast<size_t>(blk << 5);
    if (tok < 0 || tok >= vocab_size) {
        dst[lane] = 0.0f;
        return;
    }

    const size_t row_bytes = static_cast<size_t>(n_blks) * 34u;
    const uint8_t* blk_ptr = emb_table + static_cast<size_t>(tok) * row_bytes + static_cast<size_t>(blk) * 34u;
    float d = 0.0f;
    if (lane == 0) {
        const uint16_t raw_d = static_cast<uint16_t>(blk_ptr[0]) |
                               (static_cast<uint16_t>(blk_ptr[1]) << 8);
        d = __half2float(__ushort_as_half(raw_d));
    }
    d = __shfl_sync(0xffffffffu, d, 0);
    const int8_t q = static_cast<int8_t>(blk_ptr[2 + lane]);
    dst[lane] = static_cast<float>(q) * d;
}

// Fused 1-CTA-per-row gather + weight-less unit RMSNorm (matches glimmer_model.hpp:838-843).
// Caches dequantized row in 32 KiB static SMEM for n_embd <= 8192 so pinned-host-mapped
// embedding tables are NEVER read twice over PCIe. 0 stack / 0 local spills.
__global__ void __launch_bounds__(512) k_gather_embed_unit_rmsnorm_f32(
    const void* __restrict__ emb_table,
    int emb_qtype,
    const int32_t* __restrict__ d_tok_ids,
    float* __restrict__ out_f32,
    int n_embd,
    int vocab_size,
    float rms_eps) {
    constexpr int kBlock = 512;
    constexpr int kWarps = 16;
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tok = d_tok_ids[row];
    float* dst_row = out_f32 + static_cast<size_t>(row) * static_cast<size_t>(n_embd);

    if (tok < 0 || tok >= vocab_size) {
        for (int c = tid; c < n_embd; c += kBlock) dst_row[c] = 0.0f;
        return;
    }

    __shared__ float s_x[8192];
    __shared__ float warp_sum[kWarps];
    const bool use_smem = (n_embd <= 8192);

    float sq_sum = 0.0f;
    if (emb_qtype == 8) { // Q8_0 (34 bytes per 32-element block, 1 warp = 1 block coalesced)
        const int n_blks = n_embd >> 5;
        const size_t row_bytes = static_cast<size_t>(n_blks) * 34u;
        const uint8_t* row_ptr = static_cast<const uint8_t*>(emb_table) +
                                 static_cast<size_t>(tok) * row_bytes;
        for (int blk = warp; blk < n_blks; blk += kWarps) {
            const uint8_t* blk_ptr = row_ptr + static_cast<size_t>(blk) * 34u;
            float d = 0.0f;
            if (lane == 0) {
                const uint16_t raw_d = static_cast<uint16_t>(blk_ptr[0]) |
                                       (static_cast<uint16_t>(blk_ptr[1]) << 8);
                d = __half2float(__ushort_as_half(raw_d));
            }
            d = __shfl_sync(0xffffffffu, d, 0);
            const int8_t q = static_cast<int8_t>(blk_ptr[2 + lane]);
            const float v = static_cast<float>(q) * d;
            const int c = (blk << 5) + lane;
            if (use_smem) s_x[c] = v;
            else dst_row[c] = v;
            sq_sum = fmaf(v, v, sq_sum);
        }
    } else if (emb_qtype == 30) { // BF16
        const uint16_t* row_ptr = static_cast<const uint16_t*>(emb_table) +
                                  static_cast<size_t>(tok) * static_cast<size_t>(n_embd);
        for (int c = tid; c < n_embd; c += kBlock) {
            const float v = __uint_as_float(static_cast<uint32_t>(row_ptr[c]) << 16);
            if (use_smem) s_x[c] = v;
            else dst_row[c] = v;
            sq_sum = fmaf(v, v, sq_sum);
        }
    } else if (emb_qtype == 1) { // F16
        const __half* row_ptr = static_cast<const __half*>(emb_table) +
                                static_cast<size_t>(tok) * static_cast<size_t>(n_embd);
        for (int c = tid; c < n_embd; c += kBlock) {
            const float v = __half2float(row_ptr[c]);
            if (use_smem) s_x[c] = v;
            else dst_row[c] = v;
            sq_sum = fmaf(v, v, sq_sum);
        }
    } else if (emb_qtype == 0) { // F32
        const float* row_ptr = static_cast<const float*>(emb_table) +
                               static_cast<size_t>(tok) * static_cast<size_t>(n_embd);
        for (int c = tid; c < n_embd; c += kBlock) {
            const float v = row_ptr[c];
            if (use_smem) s_x[c] = v;
            else dst_row[c] = v;
            sq_sum = fmaf(v, v, sq_sum);
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq_sum += __shfl_xor_sync(0xffffffffu, sq_sum, off);
    if (lane == 0) warp_sum[warp] = sq_sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < kWarps) ? warp_sum[lane] : 0.0f;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
        __syncwarp();
        if (lane == 0) warp_sum[0] = rsqrtf(tot / static_cast<float>(n_embd) + rms_eps);
    }
    __syncthreads();
    const float inv = warp_sum[0];

    for (int c = tid; c < n_embd; c += kBlock) {
        const float v = use_smem ? s_x[c] : dst_row[c];
        dst_row[c] = v * inv;
    }
}

inline void launch_gather_embed_f32(
    const void* emb_table,
    int emb_qtype,
    const int32_t* d_tok_ids,
    float* out_f32,
    int T,
    int n_embd,
    int vocab_size,
    cudaStream_t stream,
    bool rms_norm = false,
    float rms_eps = 1e-5f) {
    if (T <= 0 || n_embd <= 0 || vocab_size <= 0 ||
        emb_table == nullptr || d_tok_ids == nullptr || out_f32 == nullptr) {
        return;
    }
    if (emb_qtype != 0 && emb_qtype != 1 && emb_qtype != 8 && emb_qtype != 30) {
        return;
    }
    if (emb_qtype == 8 && (n_embd < 32 || (n_embd & 31) != 0)) {
        return;
    }
    if (rms_norm) {
        k_gather_embed_unit_rmsnorm_f32<<<static_cast<unsigned>(T), 512, 0, stream>>>(
            emb_table, emb_qtype, d_tok_ids, out_f32, n_embd, vocab_size, rms_eps);
        return;
    }
    if (emb_qtype == 8) { // Q8_0 (32-elem blocks)
        const int n_blks = n_embd >> 5;
        const dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>((n_blks + 7) / 8));
        k_gather_embed_f32_q8_0<<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(emb_table), d_tok_ids, out_f32, n_embd, vocab_size);
        return;
    }
    const bool vec_align =
        ((n_embd & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(out_f32) & 15u) == 0) &&
        ((emb_qtype == 0) ? ((reinterpret_cast<uintptr_t>(emb_table) & 15u) == 0)
                          : ((reinterpret_cast<uintptr_t>(emb_table) & 7u) == 0));
    const unsigned gy = vec_align
        ? static_cast<unsigned>(((n_embd >> 2) + 255) / 256)
        : static_cast<unsigned>((n_embd + 255) / 256);
    const dim3 grid(static_cast<unsigned>(T), gy);
    if (emb_qtype == 30) { // BF16
        k_gather_embed_f32_bf16<<<grid, 256, 0, stream>>>(
            static_cast<const uint16_t*>(emb_table), d_tok_ids, out_f32, n_embd, vocab_size);
    } else if (emb_qtype == 1) { // F16
        k_gather_embed_f32_f16<<<grid, 256, 0, stream>>>(
            static_cast<const __half*>(emb_table), d_tok_ids, out_f32, n_embd, vocab_size);
    } else if (emb_qtype == 0) { // F32
        k_gather_embed_f32_f32<<<grid, 256, 0, stream>>>(
            static_cast<const float*>(emb_table), d_tok_ids, out_f32, n_embd, vocab_size);
    }
}

// Fast 1-CTA 1-token GPU embedding gather (no unit-RMSNorm, for DFlash-2 anchor_id).
// Supports F32(0), F16(1), Q8_0(8), BF16(30) with PDL overlap and vectorized loads.
__global__ void __launch_bounds__(512) k_gather_embed_one_f32(
    const void* __restrict__ emb_table,
    int emb_qtype,
    const int32_t* GLIMMER_PDL_RESTRICT d_tok_id,
    float* GLIMMER_PDL_RESTRICT out_f32,
    int n_embd,
    int vocab_size) {
    constexpr int kBlock = 512;
    const int tid = static_cast<int>(threadIdx.x);
    pdl::wait();
    pdl::trigger();

    const int tok = pdl::ld_act(d_tok_id);
    if (tok < 0 || tok >= vocab_size) {
        if (((n_embd & 3) == 0) && ((reinterpret_cast<uintptr_t>(out_f32) & 15u) == 0u)) {
            const int n4 = n_embd >> 2;
            float4* d4 = reinterpret_cast<float4*>(out_f32);
            for (int c = tid; c < n4; c += kBlock) d4[c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        } else {
            for (int c = tid; c < n_embd; c += kBlock) out_f32[c] = 0.0f;
        }
        return;
    }

    const bool out_a16 = ((n_embd & 3) == 0) && ((reinterpret_cast<uintptr_t>(out_f32) & 15u) == 0u);
    if (emb_qtype == 30) { // BF16
        const uint16_t* src = static_cast<const uint16_t*>(emb_table) +
                              static_cast<size_t>(tok) * static_cast<size_t>(n_embd);
        if (out_a16 && ((reinterpret_cast<uintptr_t>(src) & 7u) == 0u)) {
            const int n4 = n_embd >> 2;
            const uint2* s4 = reinterpret_cast<const uint2*>(src);
            float4* d4 = reinterpret_cast<float4*>(out_f32);
            for (int c = tid; c < n4; c += kBlock) {
                const uint2 u = __ldg(s4 + c);
                d4[c] = make_float4(__uint_as_float((u.x & 0xFFFFu) << 16),
                                    __uint_as_float(u.x & 0xFFFF0000u),
                                    __uint_as_float((u.y & 0xFFFFu) << 16),
                                    __uint_as_float(u.y & 0xFFFF0000u));
            }
        } else {
            for (int c = tid; c < n_embd; c += kBlock) {
                out_f32[c] = __uint_as_float(static_cast<uint32_t>(__ldg(src + c)) << 16);
            }
        }
    } else if (emb_qtype == 1) { // F16
        const __half* src = static_cast<const __half*>(emb_table) +
                            static_cast<size_t>(tok) * static_cast<size_t>(n_embd);
        if (out_a16 && ((reinterpret_cast<uintptr_t>(src) & 7u) == 0u)) {
            const int n4 = n_embd >> 2;
            const uint2* s4 = reinterpret_cast<const uint2*>(src);
            float4* d4 = reinterpret_cast<float4*>(out_f32);
            for (int c = tid; c < n4; c += kBlock) {
                const uint2 u = __ldg(s4 + c);
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
                d4[c] = make_float4(f0.x, f0.y, f1.x, f1.y);
            }
        } else {
            for (int c = tid; c < n_embd; c += kBlock) {
                out_f32[c] = __half2float(__ldg(src + c));
            }
        }
    } else if (emb_qtype == 0) { // F32
        const float* src = static_cast<const float*>(emb_table) +
                           static_cast<size_t>(tok) * static_cast<size_t>(n_embd);
        if (out_a16 && ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u)) {
            const int n4 = n_embd >> 2;
            const float4* s4 = reinterpret_cast<const float4*>(src);
            float4* d4 = reinterpret_cast<float4*>(out_f32);
            for (int c = tid; c < n4; c += kBlock) d4[c] = __ldg(s4 + c);
        } else {
            for (int c = tid; c < n_embd; c += kBlock) out_f32[c] = __ldg(src + c);
        }
    } else if (emb_qtype == 8) { // Q8_0 (34B / 32 elems, 1 warp = 1 block coalesced)
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int n_blks = n_embd >> 5;
        const size_t row_bytes = static_cast<size_t>(n_blks) * 34u;
        const uint8_t* row_ptr = static_cast<const uint8_t*>(emb_table) +
                                 static_cast<size_t>(tok) * row_bytes;
        for (int blk = warp; blk < n_blks; blk += (kBlock >> 5)) {
            const uint8_t* bp = row_ptr + static_cast<size_t>(blk) * 34u;
            float d = 0.0f;
            if (lane == 0) {
                const uint16_t raw_d = static_cast<uint16_t>(__ldg(bp + 0)) |
                                       (static_cast<uint16_t>(__ldg(bp + 1)) << 8);
                d = __half2float(__ushort_as_half(raw_d));
            }
            d = __shfl_sync(0xffffffffu, d, 0);
            out_f32[(blk << 5) + lane] = static_cast<float>(static_cast<int8_t>(__ldg(bp + 2 + lane))) * d;
        }
    }
}

inline void launch_gather_embed_one_f32(
    const void* emb_table,
    int emb_qtype,
    const int32_t* d_tok_id,
    float* out_f32,
    int n_embd,
    int vocab_size,
    cudaStream_t stream) {
    if (n_embd <= 0 || vocab_size <= 0 ||
        emb_table == nullptr || d_tok_id == nullptr || out_f32 == nullptr) {
        return;
    }
    if (emb_qtype != 0 && emb_qtype != 1 && emb_qtype != 8 && emb_qtype != 30) {
        return;
    }
    if (emb_qtype == 8 && (n_embd < 32 || (n_embd & 31) != 0)) {
        return;
    }
    pdl::launch(k_gather_embed_one_f32, dim3(1), dim3(512), 0, stream,
                emb_table, emb_qtype, d_tok_id, out_f32, n_embd, vocab_size);
}

} // namespace strata::glimmer::kernels
