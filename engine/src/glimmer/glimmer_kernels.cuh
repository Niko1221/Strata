#pragma once
// engine/src/glimmer/glimmer_kernels.cuh - CUDA kernels for Muse-Glimmer 1.5 GGUF + DFlash-2

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace strata::glimmer::kernels {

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
                                   float* __restrict__ out_norm, int n_embd, float eps) {
    const int row = blockIdx.x;
    float* rr = res + static_cast<size_t>(row) * n_embd;
    const float* br = branch + static_cast<size_t>(row) * n_embd;
    float* yr = out_norm + static_cast<size_t>(row) * n_embd;

    __shared__ float warp_sum_b[32];
    __shared__ float warp_sum_r[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nw = (blockDim.x + 31) >> 5;

    // 1. RMSNorm(branch) * post_w + res -> res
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
        if (lane == 0) warp_sum_b[0] = rsqrtf(tot / static_cast<float>(n_embd) + eps);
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
        if (lane == 0) warp_sum_r[0] = rsqrtf(tot / static_cast<float>(n_embd) + eps);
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
    float* __restrict__ out_norm, int n_embd, float eps) {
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

    // 1. Load branch once (LDG.128) + RMSNorm sum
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
        if (lane == 0) warp_sum_b[0] = rsqrtf(tot / static_cast<float>(n_embd) + eps);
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
        if (lane == 0) warp_sum_r[0] = rsqrtf(tot / static_cast<float>(n_embd) + eps);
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

inline void launch_residual_rmsnorm(float* res, const float* branch, const float* post_w, const float* next_w,
                                    float* out_norm, int T, int n_embd, float eps, cudaStream_t s) {
    const uintptr_t align = reinterpret_cast<uintptr_t>(res) | reinterpret_cast<uintptr_t>(branch) |
                            reinterpret_cast<uintptr_t>(post_w) | reinterpret_cast<uintptr_t>(next_w) |
                            reinterpret_cast<uintptr_t>(out_norm);
    if ((n_embd & 3) == 0 && (align & 15u) == 0 && (n_embd >> 2) <= 2048) {
        if (T <= 32) {
            k_residual_rmsnorm_vec<1024, 2><<<T, 1024, 0, s>>>(res, branch, post_w, next_w, out_norm, n_embd, eps);
        } else {
            k_residual_rmsnorm_vec<512, 4><<<T, 512, 0, s>>>(res, branch, post_w, next_w, out_norm, n_embd, eps);
        }
        return;
    }
    k_residual_rmsnorm<<<T, 256, 0, s>>>(res, branch, post_w, next_w, out_norm, n_embd, eps);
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

__global__ void __launch_bounds__(256) k_quantize_q8_1(
    const float* __restrict__ x, Q81BlockRaw* __restrict__ y, int n_total) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const bool valid = (i < n_total);
    const float xi = valid ? x[i] : 0.0f;
    float amax = fabsf(xi);
    float sum = xi;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        sum += __shfl_xor_sync(0xffffffffu, sum, off);
    }
    if (!valid) return;
    const float d = q81_finite_clamp(q81_div_full(amax, 127.0f));
    int8_t q = 0;
    if (amax != 0.0f) {
        const float qf = roundf(q81_div_full(xi, d));
        q = static_cast<int8_t>(qf > 127.0f ? 127.0f : (qf < -127.0f ? -127.0f : qf));
    }
    const int blk = i >> 5;
    const int lane = i & 31;
    y[blk].qs[lane] = q;
    if (lane == 0) {
        y[blk].ds = __halves2half2(__float2half(d), __float2half(q81_finite_clamp(sum)));
    }
}

// Fused attn_gate * silu(gate) + Q8_1 quantization (1 warp = 32 contiguous elements).
__global__ void __launch_bounds__(256) k_attn_gate_quant_q8_1(
    const float* __restrict__ attn_out, const float* __restrict__ gate,
    Q81BlockRaw* __restrict__ y_q8, int n_total) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const bool valid = (i < n_total);
    const float g = valid ? gate[i] : 0.0f;
    const float v = valid ? (attn_out[i] * (1.0f / (1.0f + expf(-g)))) : 0.0f;
    float amax = fabsf(v);
    float sum = v;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        sum += __shfl_xor_sync(0xffffffffu, sum, off);
    }
    if (!valid) return;
    const float d = q81_finite_clamp(q81_div_full(amax, 127.0f));
    int8_t q = 0;
    if (amax != 0.0f) {
        const float qf = roundf(q81_div_full(v, d));
        q = static_cast<int8_t>(qf > 127.0f ? 127.0f : (qf < -127.0f ? -127.0f : qf));
    }
    const int blk = i >> 5;
    const int lane = i & 31;
    y_q8[blk].qs[lane] = q;
    if (lane == 0) {
        y_q8[blk].ds = __halves2half2(__float2half(d), __float2half(q81_finite_clamp(sum)));
    }
}

// Fused SwiGLU + Q8_1 quantization (1 warp = 32 contiguous elements).
__global__ void __launch_bounds__(256) k_swiglu_quant_q8_1(
    float* __restrict__ gate_io, const float* __restrict__ up,
    Q81BlockRaw* __restrict__ y_q8, int n_total, bool write_f32) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const bool valid = (i < n_total);
    const float g = valid ? gate_io[i] : 0.0f;
    const float v = valid ? ((g / (1.0f + expf(-g))) * up[i]) : 0.0f;
    if (valid && write_f32) gate_io[i] = v;
    float amax = fabsf(v);
    float sum = v;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        sum += __shfl_xor_sync(0xffffffffu, sum, off);
    }
    if (!valid) return;
    const float d = q81_finite_clamp(q81_div_full(amax, 127.0f));
    int8_t q = 0;
    if (amax != 0.0f) {
        const float qf = roundf(q81_div_full(v, d));
        q = static_cast<int8_t>(qf > 127.0f ? 127.0f : (qf < -127.0f ? -127.0f : qf));
    }
    const int blk = i >> 5;
    const int lane = i & 31;
    y_q8[blk].qs[lane] = q;
    if (lane == 0) {
        y_q8[blk].ds = __halves2half2(__float2half(d), __float2half(q81_finite_clamp(sum)));
    }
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

__device__ __forceinline__ int sw_pow2_mask(int sw_win) {
    if (sw_win <= 0) return -1;
    return ((sw_win & (sw_win - 1)) == 0) ? (sw_win - 1) : 0;
}

__device__ __forceinline__ int sw_slot_fast(int abs_pos, int sw_win, int sw_mask) {
    if (sw_mask) return abs_pos & sw_mask;
    if (sw_win == 2560) {
        return (abs_pos & 511) | (static_cast<int>(static_cast<uint32_t>(abs_pos >> 9) % 5u) << 9);
    }
    if (sw_win == 3072) {
        return (abs_pos & 1023) | (static_cast<int>(static_cast<uint32_t>(abs_pos >> 10) % 3u) << 10);
    }
    if (sw_win == 2304) {
        return (abs_pos & 255) | (static_cast<int>(static_cast<uint32_t>(abs_pos >> 8) % 9u) << 8);
    }
    return abs_pos % sw_win;
}

__device__ __forceinline__ int sw_slot_add(int base_slot, int off, int kv_cap, int kv_mask) {
    if (kv_mask) return (base_slot + off) & kv_mask;
    const int s = base_slot + off;
    return (s >= kv_cap) ? (s - kv_cap) : s;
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
                                  bool interleaved_rope = true,
                                  const int* __restrict__ tree_pos_off = nullptr) {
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
        const float pos = static_cast<float>(pos0 + (tree_pos_off ? tree_pos_off[row] : row));
        const float freq = rope_inv_freq(tid, head_dim, rope_base);
        const float angle = pos * freq;
        float sn, cs;
        sincosf(angle, &sn, &cs);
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
        const size_t dst_off = (static_cast<size_t>(slot) * n_kv + kv_h) * head_dim;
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
    int sw_win, int kv_cap, bool causal, float scale) {
    constexpr int kWarps = 8, kWidth = 128;
    const int pos0 = *d_pos;
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    const int kv_h = h / (n_head / n_kv);
    const int q_pos = pos0 + row;
    const int end_p = causal ? (q_pos + 1) : pos0;
    const int p0 = (sw_win > 0 && end_p > sw_win) ? (end_p - sw_win) : 0;
    const int n_pos = end_p - p0;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const float* qr = q + (static_cast<size_t>(row) * n_head + h) * head_dim + 4 * lane;
    const float q0 = qr[0], q1 = qr[1], q2 = qr[2], q3 = qr[3];

    const int kv_mask = sw_pow2_mask(kv_cap);
    float l = 0.0f, m = -INFINITY, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int p = warp; p < n_pos; p += kWarps) {
        const int slot = sw_slot_fast(p0 + p, kv_cap, kv_mask);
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
__global__ void __launch_bounds__(256) k_gqa_flash_prefill(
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

    const int row = row_base + (warp >> 1);
    const int h_sub = (warp & 1) * 4;
    const bool row_ok = (row < T);

    float q0[4], q1[4], q2[4], q3[4];
    float o0[4] = {0.f, 0.f, 0.f, 0.f};
    float o1[4] = {0.f, 0.f, 0.f, 0.f};
    float o2[4] = {0.f, 0.f, 0.f, 0.f};
    float o3[4] = {0.f, 0.f, 0.f, 0.f};
    float m_max[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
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

    __shared__ __half s_k[32][128];
    __shared__ __half s_v[32][128];

    const int kv_mask = sw_pow2_mask(kv_cap);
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
    bool interleaved_rope = true) {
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
        const float pos = static_cast<float>(pos0 + row);
        const float freq = rope_inv_freq(tid, head_dim, rope_base);
        const float angle = pos * freq;
        float sn, cs;
        sincosf(angle, &sn, &cs);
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
__global__ void __launch_bounds__(256) k_gqa_attention_q8_split_s1(
    const float* __restrict__ q,
    const int8_t* __restrict__ cache_k8, const int8_t* __restrict__ cache_v8,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, bool causal, float scale, int num_splits,
    const int* __restrict__ tree_pos_off = nullptr,
    const uint16_t* __restrict__ tree_mask = nullptr) {
    constexpr int kWarps = 8, kWidth = 128, kHeadsPerWarp = 2, kTileP = 16;
    constexpr float kLog2e = 1.4426950408889634074f;
    constexpr float kLn2   = 0.6931471805599453094f;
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
    int min_end_p = causal ? (pos0 + row0 + 1) : pos0;
    if (causal && tree_pos_off != nullptr && tile_r > 0) {
        int min_d = tree_pos_off[row0];
        for (int r = 1; r < kRowTile; ++r) {
            if (r < tile_r) min_d = min(min_d, tree_pos_off[row0 + r]);
        }
        min_end_p = pos0 + min_d + 1;
    }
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
                        const size_t ml_off = (static_cast<size_t>(row0 + r) * n_head + h) * num_splits + sp;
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
                const char4 kq = *reinterpret_cast<const char4*>(kcell + k_base);
                const char4 vq = *reinterpret_cast<const char4*>(vcell + k_base);
                const float ks = __half2float(reinterpret_cast<const __half*>(kcell + nv)[ld_grp]);
                const float vs = __half2float(reinterpret_cast<const __half*>(vcell + nv)[ld_grp]);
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
                if (r >= tile_r) continue;
                const int rr = row0 + r;
                const int depth_r = tree_pos_off ? tree_pos_off[rr] : rr;
                const int end_p_r = causal ? (pos0 + rr + 1) : pos0;
                const int win_end_r = causal ? (pos0 + depth_r + 1) : pos0;
                const int p0_r = (sw_win > 0 && win_end_r > sw_win) ? (win_end_r - sw_win) : 0;
                const uint16_t tmask = tree_mask ? tree_mask[rr] : 0xFFFFu;
                const bool allow = (!tree_mask || abs_k < pos0) ? true
                                 : (((tmask >> (abs_k - pos0)) & 1u) != 0u);
                if (!allow || abs_k < p0_r || abs_k >= end_p_r) continue;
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
            const size_t ml_off = (static_cast<size_t>(row0 + r) * n_head + h) * num_splits + sp;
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
__global__ void k_gqa_attention_q8_split_s2(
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

// Fused Split-KV Stage 2 + attn_gate (sigmoid) + Q8_1 quantization.
// Grid: (n_head, T)   Block: 128 (4 warps x 32 lanes = 4 contiguous Q8_1 blocks per head row).
// Requires head_dim == 128 and num_splits <= 64.
__global__ void __launch_bounds__(128) k_gqa_attention_split_s2_gate_q8_1(
    const float* __restrict__ part_o, const float* __restrict__ part_m,
    const float* __restrict__ part_l, const float* __restrict__ gate,
    Q81BlockRaw* __restrict__ y_q8, int n_head, int num_splits) {
    constexpr int kHeadDim = 128;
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
        if (sw[s] != 0.0f) v += part_o[(base + s) * kHeadDim + d] * sw[s];
    }
    const size_t i = (static_cast<size_t>(row) * n_head + h) * kHeadDim + d;
    const float g = gate[i];
    v = (v * inv_denom) * (1.0f / (1.0f + expf(-g)));
    float amax = fabsf(v);
    float sum = v;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        sum += __shfl_xor_sync(0xffffffffu, sum, off);
    }
    const float dq = q81_finite_clamp(q81_div_full(amax, 127.0f));
    int8_t q = 0;
    if (amax != 0.0f) {
        const float qf = roundf(q81_div_full(v, dq));
        q = static_cast<int8_t>(qf > 127.0f ? 127.0f : (qf < -127.0f ? -127.0f : qf));
    }
    const size_t blk = i >> 5;
    const int lane = d & 31;
    y_q8[blk].qs[lane] = q;
    if (lane == 0) {
        y_q8[blk].ds = __halves2half2(__float2half(dq), __float2half(q81_finite_clamp(sum)));
    }
}

// Split-KV + GQA-16 FP16 attention (Stage 1). Reuses k_gqa_attention_q8_split_s2.
// Uses FP16 SMEM staging (kTileP=32), kRowTile=2 (<=64 regs -> 67% SM120 occupancy, 512 CTAs),
// base-2 exp2f (default IEEE exact; opt-in FAST_EX2=true via GLIMMER_FAST_EXP2=1), and lazy rescaling.
template <int kRowTile = 2, bool FAST_EX2 = false>
__global__ void __launch_bounds__(256) k_gqa_attention_fp16_split_s1(
    const float* __restrict__ q,
    const __half* __restrict__ cache_k, const __half* __restrict__ cache_v,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, bool causal, float scale, int num_splits,
    const int* __restrict__ tree_pos_off = nullptr,
    const uint16_t* __restrict__ tree_mask = nullptr) {
    constexpr int kWarps = 8, kWidth = 128, kHeadsPerWarp = 2, kTileP = 32;
    constexpr float kLog2e = 1.4426950408889634074f;
    constexpr float kLn2   = 0.6931471805599453094f;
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

    int min_end_p = causal ? (pos0 + row0 + 1) : pos0;
    if (causal && tree_pos_off != nullptr && tile_r > 0) {
        int min_d = tree_pos_off[row0];
        for (int r = 1; r < kRowTile; ++r) {
            if (r < tile_r) min_d = min(min_d, tree_pos_off[row0 + r]);
        }
        min_end_p = pos0 + min_d + 1;
    }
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
                        const size_t ml_off = (static_cast<size_t>(row0 + r) * n_head + h) * num_splits + sp;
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
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int tp = sub * kWarps + warp;
            if (tp < tile_n) {
                const int abs_k = min_p0 + p_base + tp;
                const int c = sw_slot_fast(abs_k, kv_cap, kv_mask);
                const size_t off = (static_cast<size_t>(c) * n_kv + kvh) * kWidth + 4 * lane;
                *reinterpret_cast<uint2*>(&s_k[tp][4 * lane]) = __ldg(reinterpret_cast<const uint2*>(cache_k + off));
                *reinterpret_cast<uint2*>(&s_v[tp][4 * lane]) = __ldg(reinterpret_cast<const uint2*>(cache_v + off));
            }
        }
        __syncthreads();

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
                const int rr = row0 + r;
                const int depth_r = tree_pos_off ? tree_pos_off[rr] : rr;
                const int end_p_r = causal ? (pos0 + rr + 1) : pos0;
                const int win_end_r = causal ? (pos0 + depth_r + 1) : pos0;
                const int p0_r = (sw_win > 0 && win_end_r > sw_win) ? (win_end_r - sw_win) : 0;
                const uint16_t tmask = tree_mask ? tree_mask[rr] : 0xFFFFu;
                const bool allow = (!tree_mask || abs_k < pos0) ? true
                                 : (((tmask >> (abs_k - pos0)) & 1u) != 0u);
                if (!allow || abs_k < p0_r || abs_k >= end_p_r) continue;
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
            const size_t ml_off = (static_cast<size_t>(row0 + r) * n_head + h) * num_splits + sp;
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
// Reuses k_gqa_attention_q8_split_s2 and w.kv_part_o/m/l with zero extra VRAM.
template <bool FAST_EX2 = false>
__global__ void __launch_bounds__(256) k_gqa4_attention_fp16_split_s1(
    const float* __restrict__ q,
    const __half* __restrict__ cache_k, const __half* __restrict__ cache_v,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    const int* __restrict__ d_kv_len, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, float scale, int num_splits) {
    constexpr int kWarps = 8, kWidth = 128, kRowTile = 2, kTileP = 32;
    constexpr float kLog2e = 1.4426950408889634074f;
    constexpr float kLn2   = 0.6931471805599453094f;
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

    const int p0 = (sw_win > 0 && end_p > sw_win) ? (end_p - sw_win) : 0;
    const int n_pos = max(0, end_p - p0);
    const int chunk_sz = (n_pos + num_splits - 1) / num_splits;
    const int sp_start = sp * chunk_sz;
    const int sp_end   = min(sp_start + chunk_sz, n_pos);

    if (sp_start >= sp_end) {
        if (lane == 0 && row_ok) {
            const size_t ml_off = (static_cast<size_t>(row) * n_head + h) * num_splits + sp;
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
                *reinterpret_cast<uint2*>(&s_k[tp][4 * lane]) = __ldg(reinterpret_cast<const uint2*>(cache_k + off));
                *reinterpret_cast<uint2*>(&s_v[tp][4 * lane]) = __ldg(reinterpret_cast<const uint2*>(cache_v + off));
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
        const size_t ml_off = (static_cast<size_t>(row) * n_head + h) * num_splits + sp;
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

// Split-KV + GQA-16 Q5_0 / Q4_0 attention (Stage 1). Reuses k_gqa_attention_q8_split_s2.
template <bool IS_Q5, int kRowTile = 2, bool FAST_EX2 = false>
__global__ void __launch_bounds__(256, 3) k_gqa_attention_kvq_split_s1(
    const float* __restrict__ q,
    const uint8_t* __restrict__ cache_k, const uint8_t* __restrict__ cache_v,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, bool causal, float scale, int num_splits,
    const int* __restrict__ tree_pos_off = nullptr,
    const uint16_t* __restrict__ tree_mask = nullptr) {
    constexpr int kWarps = 8, kWidth = 128, kHeadsPerWarp = 2, kTileP = 16;
    constexpr int BLK_BYTES = IS_Q5 ? 22 : 18;
    constexpr float kLog2e = 1.4426950408889634074f;
    constexpr float kLn2   = 0.6931471805599453094f;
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
    int min_end_p = causal ? (pos0 + row0 + 1) : pos0;
    if (causal && tree_pos_off != nullptr && tile_r > 0) {
        int min_d = tree_pos_off[row0];
        for (int r = 1; r < kRowTile; ++r) {
            if (r < tile_r) min_d = min(min_d, tree_pos_off[row0 + r]);
        }
        min_end_p = pos0 + min_d + 1;
    }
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
                        const size_t ml_off = (static_cast<size_t>(row0 + r) * n_head + h) * num_splits + sp;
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
        for (int sub = 0; sub < 2; ++sub) {
            const int tp = sub * kWarps + warp;
            if (tp < tile_n) {
                const int abs_k = min_p0 + p_base + tp;
                const int c = sw_slot_fast(abs_k, kv_cap, kv_mask);
                const uint8_t* kblk = cache_k + static_cast<size_t>(c) * stride + (blk_base + grp) * BLK_BYTES;
                const uint8_t* vblk = cache_v + static_cast<size_t>(c) * stride + (blk_base + grp) * BLK_BYTES;
                float4 kf, vf;
                kf.x = kvq_ld_elem(kblk, elem0 + 0, IS_Q5); kf.y = kvq_ld_elem(kblk, elem0 + 1, IS_Q5);
                kf.z = kvq_ld_elem(kblk, elem0 + 2, IS_Q5); kf.w = kvq_ld_elem(kblk, elem0 + 3, IS_Q5);
                vf.x = kvq_ld_elem(vblk, elem0 + 0, IS_Q5); vf.y = kvq_ld_elem(vblk, elem0 + 1, IS_Q5);
                vf.z = kvq_ld_elem(vblk, elem0 + 2, IS_Q5); vf.w = kvq_ld_elem(vblk, elem0 + 3, IS_Q5);
                *reinterpret_cast<float4*>(&s_k[tp][4 * lane]) = kf;
                *reinterpret_cast<float4*>(&s_v[tp][4 * lane]) = vf;
            }
        }
        __syncthreads();

        for (int tp = 0; tp < tile_n; ++tp) {
            const int abs_k = min_p0 + p_base + tp;
            const float4 kf = *reinterpret_cast<const float4*>(&s_k[tp][4 * lane]);
            const float4 vf = *reinterpret_cast<const float4*>(&s_v[tp][4 * lane]);
#pragma unroll
            for (int r = 0; r < kRowTile; ++r) {
                if (r >= tile_r) continue;
                const int rr = row0 + r;
                const int depth_r = tree_pos_off ? tree_pos_off[rr] : rr;
                const int end_p_r = causal ? (pos0 + rr + 1) : pos0;
                const int win_end_r = causal ? (pos0 + depth_r + 1) : pos0;
                const int p0_r = (sw_win > 0 && win_end_r > sw_win) ? (win_end_r - sw_win) : 0;
                const uint16_t tmask = tree_mask ? tree_mask[rr] : 0xFFFFu;
                const bool allow = (!tree_mask || abs_k < pos0) ? true
                                 : (((tmask >> (abs_k - pos0)) & 1u) != 0u);
                if (!allow || abs_k < p0_r || abs_k >= end_p_r) continue;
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
            const size_t ml_off = (static_cast<size_t>(row0 + r) * n_head + h) * num_splits + sp;
            if (lane == 0) {
                part_m[ml_off] = (m[hq][r] > -INFINITY) ? (m[hq][r] * kLn2) : -INFINITY;
                part_l[ml_off] = ls[hq][r];
            }
            float4 ov = {acc[hq][r][0], acc[hq][r][1], acc[hq][r][2], acc[hq][r][3]};
            *reinterpret_cast<float4*>(part_o + ml_off * kWidth + 4 * lane) = ov;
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

// ---- Block-32 Q5_0 (22 B/blk, 176 B/tok) & Q4_0 (18 B/blk, 144 B/tok) KV cache (ISO nemochonk/ggml).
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

template <bool IS_Q5>
__global__ void k_qk_norm_rope_kvq(
    float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ q_norm, const float* __restrict__ k_norm,
    uint8_t* __restrict__ cache_k, uint8_t* __restrict__ cache_v,
    const int* __restrict__ d_pos, int n_head, int n_kv, int head_dim,
    float eps, float rope_base, bool use_rope, int sw_win,
    bool interleaved_rope = true) {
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
        const float pos = static_cast<float>(pos0 + row);
        const float freq = rope_inv_freq(tid, head_dim, rope_base);
        const float angle = pos * freq;
        float sn, cs;
        sincosf(angle, &sn, &cs);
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

// FP32 online-softmax tiled GQA prefill for Q8_0 KV cache (pre-Ampere fallback; no TC).
// Grid: ((T + 3) / 4, 2 * n_kv), Block: 256 (8 warps). Matches k_gqa_flash_prefill tiling.
__global__ void __launch_bounds__(256) k_gqa_flash_prefill_q8(
    const float* __restrict__ q,
    const int8_t* __restrict__ cache_k, const int8_t* __restrict__ cache_v,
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
    if (i < total) dst[i] = __float2bfloat16_rn(src[i]);
}

__global__ void k_bf16_to_f32(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) dst[i] = __bfloat162float(src[i]);
}

__global__ void k_f32_to_bf16_strided(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst,
                                      int rows, int cols, size_t dst_stride) {
    const int row = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows && col < cols) {
        dst[static_cast<size_t>(row) * dst_stride + col] =
            __float2bfloat16_rn(src[static_cast<size_t>(row) * cols + col]);
    }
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

    float best_v = -INFINITY;
    int best_i = 0x7fffffff;
    const bool aligned4 = ((vocab & 3) == 0) && ((reinterpret_cast<uintptr_t>(lr) & 15u) == 0);
    if (aligned4) {
        const int v4 = vocab >> 2;
        const int c4 = (v4 + splits - 1) / splits;
        const int s4 = sp * c4;
        const int e4 = min(v4, s4 + c4);
        const float4* lr4 = reinterpret_cast<const float4*>(lr);
        for (int i4 = s4 + tid; i4 < e4; i4 += 256) {
            const float4 v = __ldg(lr4 + i4);
            const int base = i4 << 2;
            if (!isnan(v.x) && (v.x > best_v || (v.x == best_v && base < best_i))) { best_v = v.x; best_i = base; }
            if (!isnan(v.y) && (v.y > best_v || (v.y == best_v && base + 1 < best_i))) { best_v = v.y; best_i = base + 1; }
            if (!isnan(v.z) && (v.z > best_v || (v.z == best_v && base + 2 < best_i))) { best_v = v.z; best_i = base + 2; }
            if (!isnan(v.w) && (v.w > best_v || (v.w == best_v && base + 3 < best_i))) { best_v = v.w; best_i = base + 3; }
        }
    } else {
        const int c = (vocab + splits - 1) / splits;
        const int s = sp * c;
        const int e = min(vocab, s + c);
        for (int i = s + tid; i < e; i += 256) {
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

    const bool aligned4 = ((vocab & 3) == 0) && ((reinterpret_cast<uintptr_t>(lr) & 15u) == 0);
    uint8_t cnt = 0;
    float thresh = -INFINITY;
    int last_id = 0;
    if (aligned4) {
        const int v4 = vocab >> 2;
        const int c4 = (v4 + splits - 1) / splits;
        const int s4 = sp * c4;
        const int e4 = min(v4, s4 + c4);
        const float4* lr4 = reinterpret_cast<const float4*>(lr);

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
    } else {
        const int c = (vocab + splits - 1) / splits;
        const int s = sp * c;
        const int e = min(vocab, s + c);
        for (int base = s; base < e; base += 256) {
            const int i = base + tid;
            const float v = (i < e) ? lr[i] : -INFINITY;
            const bool not_full = (cnt < 16);
            unsigned int mask = __ballot_sync(
                0xffffffffu, (i < e) && !isnan(v) && (not_full || v > thresh || (v == thresh && i < last_id)));
            while (mask) {
                const int src = __ffs(mask) - 1;
                mask &= mask - 1u;
                const float cv = __shfl_sync(0xffffffffu, v, src);
                const int ci = base + warp * 32 + src;
                insert_cand(cv, ci, thresh, last_id, cnt);
            }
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
    DraftCand* __restrict__ out, int splits, int vocab, uint8_t* __restrict__ out_cnt = nullptr) {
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

    // Merge 8 warp-local sorted top-16 lists (128 candidates) into final top-16 using warp 0
    if (warp == 0) {
        int ptr[8];
        if (lane == 0) {
            uint8_t valid_n = 0;
            for (int w = 0; w < 8; ++w) ptr[w] = 0;
            for (int k = 0; k < 16; ++k) {
                int bw = -1;
                DraftCand best = {-INFINITY, 0};
                for (int w = 0; w < 8; ++w) {
                    if (ptr[w] >= static_cast<int>(w_cnt[w])) continue;
                    const DraftCand c = w_cand[w][ptr[w]];
                    if (bw < 0 || c.score > best.score || (c.score == best.score && c.id < best.id)) {
                        best = c;
                        bw = w;
                    }
                }
                const bool valid = (bw >= 0 && best.id >= 0 && best.id < vocab && !isnan(best.score));
                out[row * 16 + k] = valid ? best : DraftCand{-INFINITY, 0};
                if (valid) ++valid_n;
                if (bw >= 0) ++ptr[bw];
            }
            if (out_cnt) out_cnt[row] = valid_n;
        }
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
        const float a = __bfloat162float(pred_cb[static_cast<size_t>(pred_id) * rank + k]) * gate[row * rank + k];
        v += a * __bfloat162float(succ_cb[static_cast<size_t>(succ.id) * rank + k]);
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
struct ExactWeightSum {
    uint64_t w[4];
};

__device__ __forceinline__ ExactWeightSum exact_weight_zero() {
    return ExactWeightSum{{0ULL, 0ULL, 0ULL, 0ULL}};
}

__device__ __forceinline__ bool exact_weight_nonzero(const ExactWeightSum& a) {
    return (a.w[0] | a.w[1] | a.w[2] | a.w[3]) != 0ULL;
}

__device__ __forceinline__ void exact_weight_add_acc(ExactWeightSum& dst, const ExactWeightSum& src) {
    uint64_t c = 0ULL;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint64_t s0 = dst.w[k] + src.w[k];
        const uint64_t c0 = (s0 < dst.w[k]) ? 1ULL : 0ULL;
        const uint64_t s1 = s0 + c;
        const uint64_t c1 = (s1 < s0) ? 1ULL : 0ULL;
        dst.w[k] = s1;
        c = c0 + c1;
    }
}

__device__ __forceinline__ void exact_weight_add_f(ExactWeightSum& dst, float val) {
    if (!(val > 0.0f)) return;
    if (val >= 1.0f) {
        // 1.0f = 2^149 * 2^-149 -> limb 2, bit 21 (149 = 2 * 64 + 21).
        uint64_t carry = (1ULL << 21);
        for (int k = 2; k < 4 && carry; ++k) {
            const uint64_t s = dst.w[k] + carry;
            carry = (s < dst.w[k]) ? 1ULL : 0ULL;
            dst.w[k] = s;
        }
        return;
    }
    const uint32_t bits = __float_as_uint(val);
    const int exp = static_cast<int>((bits >> 23) & 0xFFu);
    const uint32_t mant = bits & 0x7FFFFFu;
    const uint64_t sig = (exp == 0) ? static_cast<uint64_t>(mant) : static_cast<uint64_t>(0x800000u | mant);
    const int bit = (exp == 0) ? 0 : (exp - 1);
    const int idx = bit >> 6;
    const int sh = bit & 63;
    const uint64_t lo = sig << sh;
    const uint64_t hi = (sh > 40) ? (sig >> (64 - sh)) : 0ULL;
    const uint64_t s0 = dst.w[idx] + lo;
    uint64_t carry = hi + ((s0 < dst.w[idx]) ? 1ULL : 0ULL);
    dst.w[idx] = s0;
    for (int k = idx + 1; k < 4 && carry; ++k) {
        const uint64_t s = dst.w[k] + carry;
        carry = (s < dst.w[k]) ? 1ULL : 0ULL;
        dst.w[k] = s;
    }
}

__device__ __forceinline__ bool exact_weight_ge_top_p(
    const ExactWeightSum& cum, const ExactWeightSum& z, float top_p) {
    const float tp = fmaxf(1e-6f, top_p);
    if (tp >= 1.0f) {
        for (int k = 3; k >= 0; --k) {
            if (cum.w[k] != z.w[k]) return cum.w[k] > z.w[k];
        }
        return true;
    }
    const uint32_t bits = __float_as_uint(tp);
    const int exp = static_cast<int>((bits >> 23) & 0xFFu); // [107, 126] since 1e-6f <= tp < 1.0f
    const uint64_t tp_sig = static_cast<uint64_t>(0x800000u | (bits & 0x7FFFFFu));
    const int lsh = 150 - exp; // [24, 43]: no shift-by-64 UB
    uint64_t lhs[5];
    uint64_t lcarry = 0ULL;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        lhs[k] = (cum.w[k] << lsh) | lcarry;
        lcarry = cum.w[k] >> (64 - lsh);
    }
    lhs[4] = lcarry;

    uint64_t rhs[5];
    uint64_t rcarry = 0ULL;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint64_t lo = z.w[k] * tp_sig;
        const uint64_t hi = __umul64hi(z.w[k], tp_sig);
        const uint64_t s0 = lo + rcarry;
        rhs[k] = s0;
        rcarry = hi + ((s0 < lo) ? 1ULL : 0ULL);
    }
    rhs[4] = rcarry;

    for (int k = 4; k >= 0; --k) {
        if (lhs[k] != rhs[k]) return lhs[k] > rhs[k];
    }
    return true;
}

__device__ __forceinline__ double exact_weight_to_double(const ExactWeightSum& a) {
    return static_cast<double>(a.w[3]) * 0x1p43 +
           static_cast<double>(a.w[2]) * 0x1p-21 +
           static_cast<double>(a.w[1]) * 0x1p-85 +
           static_cast<double>(a.w[0]) * 0x1p-149;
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
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                other.w[k] = static_cast<uint64_t>(__shfl_xor_sync(0xffffffffu, static_cast<unsigned long long>(val.w[k]), d));
            }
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
    const int* __restrict__ tree_pos_off = nullptr) {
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
        const uint64_t abs_pos = pos0 + static_cast<uint64_t>(tree_pos_off ? tree_pos_off[row] : row);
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
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                other.w[k] = static_cast<uint64_t>(__shfl_xor_sync(0xffffffffu, static_cast<unsigned long long>(val.w[k]), d));
            }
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

    const uint64_t abs_pos = pos0 + static_cast<uint64_t>(tree_pos_off ? tree_pos_off[row] : row);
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
__global__ void k_dflash_selector_chain15(
    const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb,
    const DraftCand* __restrict__ cand,
    const float* __restrict__ gate,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_cand_q,
    const int32_t* __restrict__ d_anchor,
    int rank, int vocab,
    const uint8_t* __restrict__ cand_cnt = nullptr) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    __shared__ float s_scores[16];
    __shared__ int32_t s_next_id;

    int32_t pred_id = *d_anchor;
    if (pred_id < 0 || pred_id >= vocab) pred_id = 0;
    if (warp == 0 && lane == 0) out_ids[0] = pred_id;
    for (int r = 0; r < 15; ++r) {
        const int row_cnt = cand_cnt ? static_cast<int>(cand_cnt[r]) : 16;
        const DraftCand succ = cand[r * 16 + warp];
        const bool succ_ok = (warp < row_cnt && succ.id >= 0 && succ.id < vocab && !isnan(succ.score));
        float v = 0.0f;
        if (succ_ok) {
            for (int k = lane; k < rank; k += 32) {
                const float a = __bfloat162float(pred_cb[static_cast<size_t>(pred_id) * rank + k]) * gate[r * rank + k];
                v += a * __bfloat162float(succ_cb[static_cast<size_t>(succ.id) * rank + k]);
            }
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
        }
        if (lane == 0) s_scores[warp] = succ_ok ? (succ.score + v) : -INFINITY;
        __syncthreads();

        if (warp == 0) {
            const DraftCand lc = (lane < 16) ? cand[r * 16 + lane] : DraftCand{-INFINITY, 0};
            const bool real_cand = (lane < row_cnt && lane < 16 && lc.id >= 0 && lc.id < vocab && !isnan(lc.score));
            int bval = (real_cand && !isnan(s_scores[lane])) ? 1 : 0;
            float bv = bval ? s_scores[lane] : -INFINITY;
            int bi = bval ? lane : 0;
            int bid = bval ? lc.id : 0;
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
            const uint32_t real_mask = __ballot_sync(0xffffffffu, real_cand);
            if (!win_valid) {
                if (real_mask != 0u) {
                    final_lane = __ffs(static_cast<int>(real_mask)) - 1;
                    final_id = __shfl_sync(0xffffffffu, lc.id, final_lane);
                    has_q = true;
                } else {
                    final_lane = -1;
                    final_id = 0;
                    has_q = false;
                }
            }
            const int safe_win_id = (has_q && final_id >= 0 && final_id < vocab) ? final_id : 0;
            if (out_cand_q && lane < 16) {
                // Exact one-hot proposal distribution matching deterministic argmax selection.
                out_cand_q[r * 16 + lane] = (has_q && lane == final_lane) ? 1.0f : 0.0f;
            }
            if (lane == 0) { out_ids[r + 1] = safe_win_id; s_next_id = safe_win_id; }
        }
        __syncthreads();
        pred_id = s_next_id;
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

__global__ void __launch_bounds__(256, 2) k_gqa_flash_tc_prefill_q8t_async(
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
        // Wrap-safe equality wait (single-buffer reuse is serialized by ev_peer_done).
        while (*d_flag_dev != want_val) {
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

// Batched per-row sparse penalty update: eliminates inter-row host syncs while keeping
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

// ---- Multi-slot Continuous-Batching KV & Attention Kernels (--batch N) ----
// Each row r in [0..B-1] reads its own position d_slot_pos[r] and KV slab base d_slot_base[r].
// Matches single-sequence k_qk_norm_rope_kv* and k_gqa_attention_*_w bit-for-bit.

__global__ void k_qk_norm_rope_kv_batch(
    float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ q_norm, const float* __restrict__ k_norm,
    __half* __restrict__ cache_k, __half* __restrict__ cache_v,
    const int* __restrict__ d_slot_pos, const size_t* __restrict__ d_slot_base,
    int n_head, int n_kv, int head_dim, float eps, float rope_base,
    bool use_rope, int kv_cap) {
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const bool is_q = (q != nullptr && h < n_head);
    const int kv_h = (q != nullptr) ? (h - n_head) : h;
    const int i0 = 2 * tid;
    const int i1 = 2 * tid + 1;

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
    const int lane = tid & 31, warp = tid >> 5;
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
        const float angle = static_cast<float>(d_slot_pos[row]) * rope_inv_freq(tid, head_dim, rope_base);
        float sn, cs;
        sincosf(angle, &sn, &cs);
        const float rx0 = x0 * cs - x1 * sn;
        const float rx1 = x0 * sn + x1 * cs;
        x0 = rx0; x1 = rx1;
    }

    if (is_q) {
        float* qr = q + (static_cast<size_t>(row) * n_head + h) * head_dim;
        qr[i0] = x0; qr[i1] = x1;
    } else {
        const int abs_pos = d_slot_pos[row];
        const size_t slot = d_slot_base[row] + static_cast<size_t>(sw_slot_fast(abs_pos, kv_cap, sw_pow2_mask(kv_cap)));
        const float* vr = v + (static_cast<size_t>(row) * n_kv + kv_h) * head_dim;
        const size_t off = (slot * n_kv + kv_h) * head_dim;
        cache_k[off + i0] = __float2half_rn(x0);
        cache_k[off + i1] = __float2half_rn(x1);
        cache_v[off + i0] = __float2half_rn(vr[i0]);
        cache_v[off + i1] = __float2half_rn(vr[i1]);
    }
}

__global__ void k_qk_norm_rope_kv8_batch(
    float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ q_norm, const float* __restrict__ k_norm,
    int8_t* __restrict__ cache_k8, int8_t* __restrict__ cache_v8,
    const int* __restrict__ d_slot_pos, const size_t* __restrict__ d_slot_base,
    int n_head, int n_kv, int head_dim, float eps, float rope_base,
    bool use_rope, int kv_cap) {
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const bool is_q = (q != nullptr && h < n_head);
    const int kv_h = (q != nullptr) ? (h - n_head) : h;
    const int i0 = 2 * tid;
    const int i1 = 2 * tid + 1;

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
    const int lane = tid & 31, warp = tid >> 5;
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
        const float angle = static_cast<float>(d_slot_pos[row]) * rope_inv_freq(tid, head_dim, rope_base);
        float sn, cs;
        sincosf(angle, &sn, &cs);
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

        const int abs_pos = d_slot_pos[row];
        const size_t slot = d_slot_base[row] + static_cast<size_t>(sw_slot_fast(abs_pos, kv_cap, sw_pow2_mask(kv_cap)));
        const int nv = n_kv * head_dim;
        const int stride = kv8_stride(n_kv, head_dim);
        int8_t* kcell = cache_k8 + slot * stride;
        int8_t* vcell = cache_v8 + slot * stride;
        const int base = kv_h * head_dim;
        const int grp = tid >> 4, gl = tid & 15;
        const int k0 = grp * 32 + gl * 2, k1 = k0 + 1;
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
        const float idk = 1.0f / dk, idv = 1.0f / dv;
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

__global__ void k_gqa_attention_fp16_batch_w(
    const float* __restrict__ q,
    const __half* __restrict__ cache_k, const __half* __restrict__ cache_v,
    float* __restrict__ out,
    const int* __restrict__ d_slot_pos, const size_t* __restrict__ d_slot_base,
    int n_head, int n_kv, int head_dim, int sw_win, int kv_cap, float scale) {
    constexpr int kWarps = 8, kWidth = 128;
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    const int kvh = h / (n_head / n_kv);
    const int end_p = d_slot_pos[row] + 1;
    const int p0 = (sw_win > 0 && end_p > sw_win) ? (end_p - sw_win) : 0;
    const size_t base = d_slot_base[row];
    const int kv_mask = sw_pow2_mask(kv_cap);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* qrow = q + (static_cast<size_t>(row) * n_head + h) * kWidth;
    const float4 qv = *reinterpret_cast<const float4*>(qrow + 4 * lane);

    float m = -INFINITY, ls = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int p = p0 + warp; p < end_p; p += kWarps) {
        const size_t slot = base + static_cast<size_t>(sw_slot_fast(p, kv_cap, kv_mask));
        const size_t off = (slot * n_kv + kvh) * kWidth + 4 * lane;
        const __half2* kh2 = reinterpret_cast<const __half2*>(cache_k + off);
        const __half2* vh2 = reinterpret_cast<const __half2*>(cache_v + off);
        const float2 kf0 = __half22float2(kh2[0]), kf1 = __half22float2(kh2[1]);
        const float2 vf0 = __half22float2(vh2[0]), vf1 = __half22float2(vh2[1]);
        const float d = qv.x * kf0.x + qv.y * kf0.y + qv.z * kf1.x + qv.w * kf1.y;
        const float s = lane_sum(d) * scale;
        const float nm = fmaxf(m, s);
        const float corr = (m > -INFINITY) ? expf(m - nm) : 0.0f;
        const float e = expf(s - nm);
        ls = ls * corr + e;
        m = nm;
        o0 = o0 * corr + e * vf0.x;
        o1 = o1 * corr + e * vf0.y;
        o2 = o2 * corr + e * vf1.x;
        o3 = o3 * corr + e * vf1.y;
    }

    __shared__ float sm[kWarps], sl[kWarps], so[kWarps][kWidth];
    if (lane == 0) { sm[warp] = m; sl[warp] = ls; }
    *reinterpret_cast<float4*>(&so[warp][4 * lane]) = make_float4(o0, o1, o2, o3);
    __syncthreads();

    if (tid < kWidth) {
        float mx = -INFINITY;
        for (int w = 0; w < kWarps; ++w) mx = fmaxf(mx, sm[w]);
        float denom = 0.0f, acc = 0.0f;
        for (int w = 0; w < kWarps; ++w) {
            if (sm[w] > -INFINITY) {
                const float ws = expf(sm[w] - mx);
                denom += sl[w] * ws;
                acc += so[w][tid] * ws;
            }
        }
        out[(static_cast<size_t>(row) * n_head + h) * kWidth + tid] = (denom > 0.0f) ? (acc / denom) : 0.0f;
    }
}

__global__ void k_gqa_attention_q8_batch_w(
    const float* __restrict__ q,
    const int8_t* __restrict__ cache_k8, const int8_t* __restrict__ cache_v8,
    float* __restrict__ out,
    const int* __restrict__ d_slot_pos, const size_t* __restrict__ d_slot_base,
    int n_head, int n_kv, int head_dim, int sw_win, int kv_cap, float scale) {
    constexpr int kWarps = 8, kWidth = 128;
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    const int kvh = h / (n_head / n_kv);
    const int nv = n_kv * head_dim;
    const int stride = kv8_stride(n_kv, head_dim);
    const int end_p = d_slot_pos[row] + 1;
    const int p0 = (sw_win > 0 && end_p > sw_win) ? (end_p - sw_win) : 0;
    const size_t base = d_slot_base[row];
    const int kv_mask = sw_pow2_mask(kv_cap);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k_base = kvh * kWidth + 4 * lane;
    const int grp = k_base >> 5;
    const float* qrow = q + (static_cast<size_t>(row) * n_head + h) * kWidth;
    const float4 qv = *reinterpret_cast<const float4*>(qrow + 4 * lane);

    float m = -INFINITY, ls = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int p = p0 + warp; p < end_p; p += kWarps) {
        const size_t slot = base + static_cast<size_t>(sw_slot_fast(p, kv_cap, kv_mask));
        const int8_t* kcell = cache_k8 + slot * stride;
        const int8_t* vcell = cache_v8 + slot * stride;
        const char4 kq = *reinterpret_cast<const char4*>(kcell + k_base);
        const char4 vq = *reinterpret_cast<const char4*>(vcell + k_base);
        const float ks = __half2float(reinterpret_cast<const __half*>(kcell + nv)[grp]);
        const float vs = __half2float(reinterpret_cast<const __half*>(vcell + nv)[grp]);
        const float d = ks * (qv.x * static_cast<float>(kq.x) + qv.y * static_cast<float>(kq.y) +
                              qv.z * static_cast<float>(kq.z) + qv.w * static_cast<float>(kq.w));
        const float s = lane_sum(d) * scale;
        const float nm = fmaxf(m, s);
        const float corr = (m > -INFINITY) ? expf(m - nm) : 0.0f;
        const float e = expf(s - nm);
        ls = ls * corr + e;
        m = nm;
        o0 = o0 * corr + e * (vs * static_cast<float>(vq.x));
        o1 = o1 * corr + e * (vs * static_cast<float>(vq.y));
        o2 = o2 * corr + e * (vs * static_cast<float>(vq.z));
        o3 = o3 * corr + e * (vs * static_cast<float>(vq.w));
    }

    __shared__ float sm[kWarps], sl[kWarps], so[kWarps][kWidth];
    if (lane == 0) { sm[warp] = m; sl[warp] = ls; }
    *reinterpret_cast<float4*>(&so[warp][4 * lane]) = make_float4(o0, o1, o2, o3);
    __syncthreads();

    if (tid < kWidth) {
        float mx = -INFINITY;
        for (int w = 0; w < kWarps; ++w) mx = fmaxf(mx, sm[w]);
        float denom = 0.0f, acc = 0.0f;
        for (int w = 0; w < kWarps; ++w) {
            if (sm[w] > -INFINITY) {
                const float ws = expf(sm[w] - mx);
                denom += sl[w] * ws;
                acc += so[w][tid] * ws;
            }
        }
        out[(static_cast<size_t>(row) * n_head + h) * kWidth + tid] = (denom > 0.0f) ? (acc / denom) : 0.0f;
    }
}

// Split-KV + GQA-16 batched FP16 attention (Stage 1). Reuses k_gqa_attention_q8_split_s2.
// Grid: (n_kv, B, num_splits)   Block: 256 (8 warps, kHeadsPerWarp=2 covers all 16 heads/kv).
template <bool FAST_EX2 = false>
__global__ void __launch_bounds__(256) k_gqa_attention_fp16_batch_split_s1(
    const float* __restrict__ q,
    const __half* __restrict__ cache_k, const __half* __restrict__ cache_v,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    const int* __restrict__ d_slot_pos, const size_t* __restrict__ d_slot_base,
    int n_head, int n_kv, int head_dim, int sw_win, int kv_cap, float scale, int num_splits) {
    constexpr int kWarps = 8, kWidth = 128, kHeadsPerWarp = 2, kTileP = 32;
    constexpr float kLog2e = 1.4426950408889634074f;
    constexpr float kLn2   = 0.6931471805599453094f;
    const float scale2 = scale * kLog2e;
    const int kvh  = blockIdx.x;
    const int row  = blockIdx.y;
    const int sp   = blockIdx.z;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kv_mask = sw_pow2_mask(kv_cap);
    const size_t base = d_slot_base[row];

    const int end_p = d_slot_pos[row] + 1;
    const int p0 = (sw_win > 0 && end_p > sw_win) ? (end_p - sw_win) : 0;
    const int n_pos = max(0, end_p - p0);
    const int chunk_sz = (n_pos + num_splits - 1) / num_splits;
    const int sp_start = sp * chunk_sz;
    const int sp_end   = min(sp_start + chunk_sz, n_pos);

    if (sp_start >= sp_end) {
        if (lane == 0) {
#pragma unroll
            for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
                const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
                const size_t ml_off = (static_cast<size_t>(row) * n_head + h) * num_splits + sp;
                part_m[ml_off] = -INFINITY;
                part_l[ml_off] = 0.0f;
            }
        }
        return;
    }

    float qv[kHeadsPerWarp][4];
    float acc[kHeadsPerWarp][4];
    float m[kHeadsPerWarp];
    float ls[kHeadsPerWarp];
#pragma unroll
    for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
        const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
        m[hq] = -INFINITY;
        ls[hq] = 0.0f;
        const float* qrow = q + (static_cast<size_t>(row) * n_head + h) * kWidth + 4 * lane;
        const float4 ql = *reinterpret_cast<const float4*>(qrow);
        qv[hq][0] = ql.x * scale2; qv[hq][1] = ql.y * scale2;
        qv[hq][2] = ql.z * scale2; qv[hq][3] = ql.w * scale2;
        acc[hq][0] = 0.0f; acc[hq][1] = 0.0f; acc[hq][2] = 0.0f; acc[hq][3] = 0.0f;
    }

    __shared__ __align__(16) __half s_k[kTileP][kWidth];
    __shared__ __align__(16) __half s_v[kTileP][kWidth];

    for (int p_base = sp_start; p_base < sp_end; p_base += kTileP) {
        const int tile_n = min(kTileP, sp_end - p_base);
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int tp = sub * kWarps + warp;
            if (tp < tile_n) {
                const int abs_k = p0 + p_base + tp;
                const size_t slot = base + static_cast<size_t>(sw_slot_fast(abs_k, kv_cap, kv_mask));
                const size_t off = (slot * n_kv + kvh) * kWidth + 4 * lane;
                *reinterpret_cast<uint2*>(&s_k[tp][4 * lane]) = __ldg(reinterpret_cast<const uint2*>(cache_k + off));
                *reinterpret_cast<uint2*>(&s_v[tp][4 * lane]) = __ldg(reinterpret_cast<const uint2*>(cache_v + off));
            }
        }
        __syncthreads();

        for (int tp = 0; tp < tile_n; ++tp) {
            const uint2 ku = *reinterpret_cast<const uint2*>(&s_k[tp][4 * lane]);
            const uint2 vu = *reinterpret_cast<const uint2*>(&s_v[tp][4 * lane]);
            const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&ku.x));
            const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&ku.y));
            const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vu.x));
            const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vu.y));
#pragma unroll
            for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
                const float d = fmaf(qv[hq][0], kf0.x,
                                fmaf(qv[hq][1], kf0.y,
                                fmaf(qv[hq][2], kf1.x, qv[hq][3] * kf1.y)));
                const float s = lane_sum(d);
                const float cur_m = m[hq];
                if (s > cur_m) {
                    const float corr = (cur_m > -INFINITY) ? attn_exp2(cur_m - s, FAST_EX2) : 0.0f;
                    ls[hq] = ls[hq] * corr + 1.0f;
                    m[hq]  = s;
                    acc[hq][0] = fmaf(acc[hq][0], corr, vf0.x);
                    acc[hq][1] = fmaf(acc[hq][1], corr, vf0.y);
                    acc[hq][2] = fmaf(acc[hq][2], corr, vf1.x);
                    acc[hq][3] = fmaf(acc[hq][3], corr, vf1.y);
                } else {
                    const float e = attn_exp2(s - cur_m, FAST_EX2);
                    ls[hq] += e;
                    acc[hq][0] = fmaf(e, vf0.x, acc[hq][0]);
                    acc[hq][1] = fmaf(e, vf0.y, acc[hq][1]);
                    acc[hq][2] = fmaf(e, vf1.x, acc[hq][2]);
                    acc[hq][3] = fmaf(e, vf1.y, acc[hq][3]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
        const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
        const size_t ml_off = (static_cast<size_t>(row) * n_head + h) * num_splits + sp;
        if (lane == 0) {
            part_m[ml_off] = (m[hq] > -INFINITY) ? (m[hq] * kLn2) : -INFINITY;
            part_l[ml_off] = ls[hq];
        }
        *reinterpret_cast<float4*>(part_o + ml_off * kWidth + 4 * lane) =
            make_float4(acc[hq][0], acc[hq][1], acc[hq][2], acc[hq][3]);
    }
}

// Split-KV + GQA-16 batched Q8_0 attention (Stage 1). Reuses k_gqa_attention_q8_split_s2.
// Grid: (n_kv, B, num_splits)   Block: 256 (8 warps, kHeadsPerWarp=2 covers all 16 heads/kv).
template <bool FAST_EX2 = false>
__global__ void __launch_bounds__(256) k_gqa_attention_q8_batch_split_s1(
    const float* __restrict__ q,
    const int8_t* __restrict__ cache_k8, const int8_t* __restrict__ cache_v8,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    const int* __restrict__ d_slot_pos, const size_t* __restrict__ d_slot_base,
    int n_head, int n_kv, int head_dim, int sw_win, int kv_cap, float scale, int num_splits) {
    constexpr int kWarps = 8, kWidth = 128, kHeadsPerWarp = 2, kTileP = 16;
    constexpr float kLog2e = 1.4426950408889634074f;
    constexpr float kLn2   = 0.6931471805599453094f;
    const float scale2 = scale * kLog2e;
    const int kvh  = blockIdx.x;
    const int row  = blockIdx.y;
    const int sp   = blockIdx.z;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kv_mask = sw_pow2_mask(kv_cap);
    const size_t base = d_slot_base[row];
    const int nv = n_kv * head_dim;
    const int stride = kv8_stride(n_kv, head_dim);

    const int end_p = d_slot_pos[row] + 1;
    const int p0 = (sw_win > 0 && end_p > sw_win) ? (end_p - sw_win) : 0;
    const int n_pos = max(0, end_p - p0);
    const int chunk_sz = (n_pos + num_splits - 1) / num_splits;
    const int sp_start = sp * chunk_sz;
    const int sp_end   = min(sp_start + chunk_sz, n_pos);

    if (sp_start >= sp_end) {
        if (lane == 0) {
#pragma unroll
            for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
                const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
                const size_t ml_off = (static_cast<size_t>(row) * n_head + h) * num_splits + sp;
                part_m[ml_off] = -INFINITY;
                part_l[ml_off] = 0.0f;
            }
        }
        return;
    }

    float qv[kHeadsPerWarp][4];
    float acc[kHeadsPerWarp][4];
    float m[kHeadsPerWarp];
    float ls[kHeadsPerWarp];
#pragma unroll
    for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
        const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
        m[hq] = -INFINITY;
        ls[hq] = 0.0f;
        const float* qrow = q + (static_cast<size_t>(row) * n_head + h) * kWidth + 4 * lane;
        const float4 ql = *reinterpret_cast<const float4*>(qrow);
        qv[hq][0] = ql.x * scale2; qv[hq][1] = ql.y * scale2;
        qv[hq][2] = ql.z * scale2; qv[hq][3] = ql.w * scale2;
        acc[hq][0] = 0.0f; acc[hq][1] = 0.0f; acc[hq][2] = 0.0f; acc[hq][3] = 0.0f;
    }

    __shared__ __align__(16) float s_k[kTileP][kWidth];
    __shared__ __align__(16) float s_v[kTileP][kWidth];

    const int k_base = kvh * kWidth + 4 * lane;
    const int grp = k_base >> 5;

    for (int p_base = sp_start; p_base < sp_end; p_base += kTileP) {
        const int tile_n = min(kTileP, sp_end - p_base);
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int tp = sub * kWarps + warp;
            if (tp < tile_n) {
                const int abs_k = p0 + p_base + tp;
                const size_t slot = base + static_cast<size_t>(sw_slot_fast(abs_k, kv_cap, kv_mask));
                const int8_t* kcell = cache_k8 + slot * stride;
                const int8_t* vcell = cache_v8 + slot * stride;
                const char4 kq = *reinterpret_cast<const char4*>(kcell + k_base);
                const char4 vq = *reinterpret_cast<const char4*>(vcell + k_base);
                const float ks = __half2float(reinterpret_cast<const __half*>(kcell + nv)[grp]);
                const float vs = __half2float(reinterpret_cast<const __half*>(vcell + nv)[grp]);
                *reinterpret_cast<float4*>(&s_k[tp][4 * lane]) = make_float4(
                    static_cast<float>(kq.x) * ks, static_cast<float>(kq.y) * ks,
                    static_cast<float>(kq.z) * ks, static_cast<float>(kq.w) * ks);
                *reinterpret_cast<float4*>(&s_v[tp][4 * lane]) = make_float4(
                    static_cast<float>(vq.x) * vs, static_cast<float>(vq.y) * vs,
                    static_cast<float>(vq.z) * vs, static_cast<float>(vq.w) * vs);
            }
        }
        __syncthreads();

        for (int tp = 0; tp < tile_n; ++tp) {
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
        const size_t ml_off = (static_cast<size_t>(row) * n_head + h) * num_splits + sp;
        if (lane == 0) {
            part_m[ml_off] = (m[hq] > -INFINITY) ? (m[hq] * kLn2) : -INFINITY;
            part_l[ml_off] = ls[hq];
        }
        *reinterpret_cast<float4*>(part_o + ml_off * kWidth + 4 * lane) =
            make_float4(acc[hq][0], acc[hq][1], acc[hq][2], acc[hq][3]);
    }
}

// Double-buffered raw Q8_0 cp.async staging (18 KiB) + single cooperative int8 -> __half
// pre-dequant into padded s_k[32][136] / s_v[32][136] (17 KiB) = 35 KiB static SMEM (2 CTAs/SM).
// Assumes n_kv=2, head_dim=128 (kv8_stride = 272 B, 16-B aligned).
__global__ void __launch_bounds__(256, 2) k_gqa_flash_tc_prefill_q8_q8t_async(
    const float* __restrict__ q,
    const int8_t* __restrict__ cache_k8, const int8_t* __restrict__ cache_v8,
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
    const int nv       = n_kv * head_dim;            // 256 (16-B aligned)
    const int stride   = kv8_stride(n_kv, head_dim); // 272 (16-B aligned)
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

    __shared__ __align__(16) int8_t s_kq_raw[2][K_TILE][128];
    __shared__ __align__(16) int8_t s_vq_raw[2][K_TILE][128];
    __shared__ __align__(16) __half s_ks_raw[2][K_TILE][8];
    __shared__ __align__(16) __half s_vs_raw[2][K_TILE][8];
    __shared__ __align__(16) __half s_k[K_TILE][D_PAD];
    __shared__ __align__(16) __half s_v[K_TILE][D_PAD];

    auto issue_kv8_raw = [&](int stage, int kt0, int kt_len) {
        const int lt = tid >> 3;
        const int c16 = tid & 7;
        const bool pred = (lt < kt_len);
        const int slot = sw_slot_fast(kt0 + lt, kv_cap, kv_mask);
        const size_t base_off = pred ? static_cast<size_t>(slot) * stride : 0u;
        const size_t q_off = base_off + (pred ? static_cast<size_t>(kv_h * 128 + c16 * 16) : 0u);
        cp_async_cg_16b(&s_kq_raw[stage][lt][c16 * 16], cache_k8 + q_off, pred);
        cp_async_cg_16b(&s_vq_raw[stage][lt][c16 * 16], cache_v8 + q_off, pred);
        if (c16 == 0) {
            const size_t s_off = base_off + (pred ? static_cast<size_t>(nv) : 0u);
            cp_async_cg_16b(&s_ks_raw[stage][lt][0], cache_k8 + s_off, pred);
            cp_async_cg_16b(&s_vs_raw[stage][lt][0], cache_v8 + s_off, pred);
        }
        cp_async_commit();
    };

    if (num_tiles > 0) {
        issue_kv8_raw(0, tile_k_beg, min(K_TILE, tile_k_end - tile_k_beg));
    }

    for (int t = 0; t < num_tiles; ++t) {
        const int cur    = t & 1;
        const int nxt    = cur ^ 1;
        const int kt0    = tile_k_beg + t * K_TILE;
        const int kt_len = min(K_TILE, tile_k_end - kt0);
        const bool has_nxt = (t + 1 < num_tiles);
        if (has_nxt) {
            const int kt0_nxt = kt0 + K_TILE;
            issue_kv8_raw(nxt, kt0_nxt, min(K_TILE, tile_k_end - kt0_nxt));
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();

        const int s_base = kv_h * 4;
#pragma unroll
        for (int idx = tid; idx < K_TILE * 16; idx += 256) {
            const int lt = idx >> 4;
            const int lc = idx & 15;
            if (lt < kt_len) {
                const int grp = lc >> 2;
                const float ks = __half2float(s_ks_raw[cur][lt][s_base + grp]);
                const float vs = __half2float(s_vs_raw[cur][lt][s_base + grp]);
                const int8_t* kp = &s_kq_raw[cur][lt][lc * 8];
                const int8_t* vp = &s_vq_raw[cur][lt][lc * 8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float kvf = fminf(fmaxf(static_cast<float>(kp[j]) * ks, -65504.0f), 65504.0f);
                    const float vvf = fminf(fmaxf(static_cast<float>(vp[j]) * vs, -65504.0f), 65504.0f);
                    s_k[lt][lc * 8 + j] = __float2half_rn(kvf);
                    s_v[lt][lc * 8 + j] = __float2half_rn(vvf);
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
    (void)q; (void)cache_k8; (void)cache_v8; (void)out; (void)d_pos;
    (void)T; (void)n_head; (void)n_kv; (void)head_dim; (void)sw_win; (void)kv_cap; (void)scale;
#endif
}

// Block-32 Q5_0 (176 B/tok = 11*16) & Q4_0 (144 B/tok = 9*16) prefill Q_TILE=8 + cp.async.
// Full-cell 16-B staging avoids 8-B misalignment on kv_h=1 (88 B for Q5_0, 72 B for Q4_0).
// Static SMEM/CTA: 39 KiB (Q5_0) / 35 KiB (Q4_0) -> fits default 48 KiB limit (2 CTAs/SM).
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

// In-place KV compaction for accepted DFlash-2 tree path (safe because path_nodes[i] >= i).
// Grid: (n_kv), Block: 128 (head_dim=128)
__global__ void k_compact_tree_kv_fp16(
    __half* __restrict__ cache_k, __half* __restrict__ cache_v,
    const int32_t* __restrict__ path_nodes, int base_pos, int path_len,
    int n_kv, int head_dim, int kv_cap) {
    const int kvh = blockIdx.x, d = threadIdx.x;
    const int kv_mask = sw_pow2_mask(kv_cap);
    for (int i = 1; i < path_len; ++i) {
        const int src_idx = path_nodes[i];
        if (src_idx == i) continue;
        const int s_slot = sw_slot_fast(base_pos + src_idx, kv_cap, kv_mask);
        const int d_slot = sw_slot_fast(base_pos + i, kv_cap, kv_mask);
        const size_t s_off = (static_cast<size_t>(s_slot) * n_kv + kvh) * head_dim + d;
        const size_t d_off = (static_cast<size_t>(d_slot) * n_kv + kvh) * head_dim + d;
        cache_k[d_off] = cache_k[s_off];
        cache_v[d_off] = cache_v[s_off];
    }
}

// In-place DFlash-2 taps compaction float[16, 5*H] before ingest_draft_taps().
// Grid: ((5 * H) / 4 + 255) / 256, Block: 256
__global__ void k_compact_tree_taps_f32(
    float* __restrict__ taps, const int32_t* __restrict__ path_nodes,
    int H, int path_len) {
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    const int row_u4 = (5 * H) >> 2;
    if (v >= row_u4) return;
    for (int i = 1; i < path_len; ++i) {
        const int src_idx = path_nodes[i];
        if (src_idx == i) continue;
        const float4* src = reinterpret_cast<const float4*>(taps + static_cast<size_t>(src_idx) * 5 * H);
        float4* dst = reinterpret_cast<float4*>(taps + static_cast<size_t>(i) * 5 * H);
        dst[v] = src[v];
    }
}

// In-place DFlash-2 taps compaction __nv_bfloat16[16, 5*H] before ingest_draft_taps().
// Grid: ((5 * H) / 8 + 255) / 256, Block: 256
__global__ void k_compact_tree_taps_bf16(
    __nv_bfloat16* __restrict__ taps, const int32_t* __restrict__ path_nodes,
    int H, int path_len) {
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    const int row_elems = 5 * H;
    const bool aligned = ((row_elems & 7) == 0) && ((reinterpret_cast<uintptr_t>(taps) & 15u) == 0);
    if (aligned) {
        const int row_u4 = row_elems >> 3;
        if (v >= row_u4) return;
        for (int i = 1; i < path_len; ++i) {
            const int src_idx = path_nodes[i];
            if (src_idx == i) continue;
            const uint4* src = reinterpret_cast<const uint4*>(taps + static_cast<size_t>(src_idx) * row_elems);
            uint4* dst = reinterpret_cast<uint4*>(taps + static_cast<size_t>(i) * row_elems);
            dst[v] = src[v];
        }
    } else {
        for (int idx = v; idx < row_elems; idx += static_cast<int>(gridDim.x * blockDim.x)) {
            for (int i = 1; i < path_len; ++i) {
                const int src_idx = path_nodes[i];
                if (src_idx == i) continue;
                taps[static_cast<size_t>(i) * row_elems + idx] =
                    taps[static_cast<size_t>(src_idx) * row_elems + idx];
            }
        }
    }
}

// Tensor Core Split-KV GQA-16 verify attention (Stage 1) for FP16 KV cache.
// Grid:  (n_kv=2, (T + 7) / 8, num_splits)   Block: 256 (8 warps, 1 token row x 16 Q heads per warp).
// Shares each cp.async double-buffered KV tile across 8 tokens (4x less KV traffic vs kRowTile=2 scalar).
// Output layout matches k_gqa_attention_q8_split_s2 (part_m in natural log base, unnormalized part_o).
// Note: converts Q and softmax probabilities to FP16 for MMA m16n8k16 (FP32 accumulators), matching prefill.
template <int Q_TILE = 8, bool FAST_EX2 = false>
__global__ void __launch_bounds__(256) k_gqa_attention_fp16_tc_split_s1(
    const float* __restrict__ q,
    const __half* __restrict__ cache_k, const __half* __restrict__ cache_v,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, bool causal, float scale, int num_splits) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    static_assert(Q_TILE == 8, "Only Q_TILE=8 is instantiated");
    constexpr int K_TILE = 32;
    constexpr int D_PAD  = 136;
    constexpr int kThreads = 256;
    constexpr float kLog2e = 1.4426950408889634074f;
    constexpr float kLn2   = 0.6931471805599453094f;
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

    // Empty split fast-exit (CUDA Graph safe).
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

    __shared__ __align__(16) __half s_k[2][K_TILE][D_PAD];
    __shared__ __align__(16) __half s_v[2][K_TILE][D_PAD];

    auto issue_kv_tile = [&](int stage, int kt0, int kt_len) {
#pragma unroll
        for (int idx = tid; idx < K_TILE * 16; idx += kThreads) {
            const int lt = idx >> 4;
            const int lc = idx & 15;
            const bool pred = (lt < kt_len);
            const int slot = sw_slot_fast(kt0 + lt, kv_cap, kv_mask);
            const size_t kv_off = pred
                ? ((static_cast<size_t>(slot) * n_kv + kv_h) * head_dim + lc * 8)
                : 0u;
            cp_async_cg_16b(&s_k[stage][lt][lc * 8], cache_k + kv_off, pred);
            cp_async_cg_16b(&s_v[stage][lt][lc * 8], cache_v + kv_off, pred);
        }
        cp_async_commit();
    };

    issue_kv_tile(0, sp_k_beg, min(K_TILE, sp_k_end - sp_k_beg));

    for (int t = 0; t < num_tiles; ++t) {
        const int cur = t & 1;
        const int nxt = cur ^ 1;
        const int kt0 = sp_k_beg + t * K_TILE;
        const int kt_len = min(K_TILE, sp_k_end - kt0);
        if (t + 1 < num_tiles) {
            const int kt0_nxt = kt0 + K_TILE;
            issue_kv_tile(nxt, kt0_nxt, min(K_TILE, sp_k_end - kt0_nxt));
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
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
                    const uint32_t b0 = kt_valid ? *reinterpret_cast<const uint32_t*>(&s_k[cur][kt_tok][d0]) : 0u;
                    const uint32_t b1 = kt_valid ? *reinterpret_cast<const uint32_t*>(&s_k[cur][kt_tok][d1]) : 0u;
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
                    const uint32_t b0 = ok_kv0 ? pack_h2_raw(s_v[cur][kv0][d_col], s_v[cur][kv0 + 1][d_col])
                                               : (ok_kv0_s ? pack_h2_raw(s_v[cur][kv0][d_col], zero_h) : 0u);
                    const uint32_t b1 = ok_kv1 ? pack_h2_raw(s_v[cur][kv1][d_col], s_v[cur][kv1 + 1][d_col])
                                               : (ok_kv1_s ? pack_h2_raw(s_v[cur][kv1][d_col], zero_h) : 0u);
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

// Tensor Core Split-KV GQA-16 verify attention (Stage 1) for Q8_0 KV cache (n_kv=2, head_dim=128).
// Double-buffered cp.async raw Q8_0 staging + vectorized dequant to FP16 SMEM shared across Q_TILE tokens.
// Output layout matches k_gqa_attention_q8_split_s2 (part_m in natural log base, unnormalized part_o).
// Note: converts Q, dequantized K/V, and softmax probabilities to FP16 for MMA m16n8k16 (FP32 accumulators).
template <int Q_TILE = 8, bool FAST_EX2 = false>
__global__ void __launch_bounds__(256) k_gqa_attention_q8_tc_split_s1(
    const float* __restrict__ q,
    const int8_t* __restrict__ cache_k8, const int8_t* __restrict__ cache_v8,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, bool causal, float scale, int num_splits) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    static_assert(Q_TILE == 8, "Only Q_TILE=8 is instantiated");
    constexpr int K_TILE = 32;
    constexpr int D_PAD  = 136;
    constexpr int kThreads = 256;
    constexpr float kLog2e = 1.4426950408889634074f;
    constexpr float kLn2   = 0.6931471805599453094f;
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
    const int nv     = n_kv * head_dim;            // 256 (16-B aligned)
    const int stride = kv8_stride(n_kv, head_dim); // 272 (16-B aligned)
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

    __shared__ __align__(16) int8_t s_kq_raw[2][K_TILE][128];
    __shared__ __align__(16) int8_t s_vq_raw[2][K_TILE][128];
    __shared__ __align__(16) __half s_ks_raw[2][K_TILE][8];
    __shared__ __align__(16) __half s_vs_raw[2][K_TILE][8];
    __shared__ __align__(16) __half s_k[K_TILE][D_PAD];
    __shared__ __align__(16) __half s_v[K_TILE][D_PAD];

    auto issue_kv8_raw = [&](int stage, int kt0, int kt_len) {
        const int lt = tid >> 3;
        const int c16 = tid & 7;
        const bool pred = (lt < kt_len);
        const int slot = sw_slot_fast(kt0 + lt, kv_cap, kv_mask);
        const size_t base_off = pred ? static_cast<size_t>(slot) * stride : 0u;
        const size_t q_off = base_off + (pred ? static_cast<size_t>(kv_h * 128 + c16 * 16) : 0u);
        cp_async_cg_16b(&s_kq_raw[stage][lt][c16 * 16], cache_k8 + q_off, pred);
        cp_async_cg_16b(&s_vq_raw[stage][lt][c16 * 16], cache_v8 + q_off, pred);
        if (c16 == 0) {
            const size_t s_off = base_off + (pred ? static_cast<size_t>(nv) : 0u);
            cp_async_cg_16b(&s_ks_raw[stage][lt][0], cache_k8 + s_off, pred);
            cp_async_cg_16b(&s_vs_raw[stage][lt][0], cache_v8 + s_off, pred);
        }
        cp_async_commit();
    };

    issue_kv8_raw(0, sp_k_beg, min(K_TILE, sp_k_end - sp_k_beg));

    const int s_base = kv_h * 4;
    for (int t = 0; t < num_tiles; ++t) {
        const int cur = t & 1;
        const int nxt = cur ^ 1;
        const int kt0 = sp_k_beg + t * K_TILE;
        const int kt_len = min(K_TILE, sp_k_end - kt0);
        if (t + 1 < num_tiles) {
            const int kt0_nxt = kt0 + K_TILE;
            issue_kv8_raw(nxt, kt0_nxt, min(K_TILE, sp_k_end - kt0_nxt));
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();

#pragma unroll
        for (int idx = tid; idx < K_TILE * 16; idx += kThreads) {
            const int lt = idx >> 4;
            const int lc = idx & 15;
            if (lt < kt_len) {
                const int grp = lc >> 2;
                const float ks = __half2float(s_ks_raw[cur][lt][s_base + grp]);
                const float vs = __half2float(s_vs_raw[cur][lt][s_base + grp]);
                const uint2 kq = *reinterpret_cast<const uint2*>(&s_kq_raw[cur][lt][lc * 8]);
                const uint2 vq = *reinterpret_cast<const uint2*>(&s_vq_raw[cur][lt][lc * 8]);
                const int8_t* kp = reinterpret_cast<const int8_t*>(&kq);
                const int8_t* vp = reinterpret_cast<const int8_t*>(&vq);
                alignas(16) __half2 kh[4], vh[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float k0 = fminf(fmaxf(static_cast<float>(kp[j * 2]) * ks, -65504.0f), 65504.0f);
                    const float k1 = fminf(fmaxf(static_cast<float>(kp[j * 2 + 1]) * ks, -65504.0f), 65504.0f);
                    const float v0 = fminf(fmaxf(static_cast<float>(vp[j * 2]) * vs, -65504.0f), 65504.0f);
                    const float v1 = fminf(fmaxf(static_cast<float>(vp[j * 2 + 1]) * vs, -65504.0f), 65504.0f);
                    kh[j] = __halves2half2(__float2half_rn(k0), __float2half_rn(k1));
                    vh[j] = __halves2half2(__float2half_rn(v0), __float2half_rn(v1));
                }
                *reinterpret_cast<uint4*>(&s_k[lt][lc * 8]) = *reinterpret_cast<const uint4*>(kh);
                *reinterpret_cast<uint4*>(&s_v[lt][lc * 8]) = *reinterpret_cast<const uint4*>(vh);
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
    (void)q; (void)cache_k8; (void)cache_v8; (void)part_o; (void)part_m; (void)part_l;
    (void)d_pos; (void)T; (void)n_head; (void)n_kv; (void)head_dim; (void)sw_win;
    (void)kv_cap; (void)causal; (void)scale; (void)num_splits;
#endif
}

// Tensor Core Split-KV GQA-16 verify attention (Stage 1) for block-32 Q5_0 (176 B/tok = 11*16)
// and Q4_0 (144 B/tok = 9*16) KV caches (n_kv=2, head_dim=128).
// Double-buffered 16-B cp.async full-cell staging + cooperative 256-thread pre-dequant to FP16 SMEM.
// Static SMEM/CTA: 39.0 KiB (Q5_0) / 35.0 KiB (Q4_0) -> fits default 48 KiB (matches q8_tc_split_s1 launch bounds for 0 spills).
// Output layout matches k_gqa_attention_q8_split_s2 and k_gqa_attention_split_s2_gate_q8_1.
// Note: converts Q, dequantized K/V, and softmax probabilities to FP16 for MMA m16n8k16 (FP32 accumulators).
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

} // namespace strata::glimmer::kernels
