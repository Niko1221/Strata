// src/q4lite/q4_sealkv_bw.cu - Blackwell SealKV (Seal4 / Seal2) Block-16 GPU Codec & Fused Attention.
#include "q4_sealkv_bw.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

#if !defined(STRATA_USE_HIP)
#include <cuda_fp16.h>
#else
#include <hip/hip_fp16.h>
#endif

namespace strata::q4lite {
namespace {

constexpr int kStepPos   = 0;
constexpr int kStepNKv   = 1;
constexpr int kStepWidth = 3;

__device__ __constant__ float c_lloyd2[4] = {-1.5104f, -0.4528f, 0.4528f, 1.5104f};
__device__ __constant__ float c_lloyd4[16] = {
    -2.7326f, -2.0690f, -1.6180f, -1.2562f, -0.9423f, -0.6568f, -0.3880f, -0.1284f,
     0.1284f,  0.3880f,  0.6568f,  0.9423f,  1.2562f,  1.6180f,  2.0690f,  2.7326f
};
// Midpoints between consecutive Lloyd-Max centroids for branchless/binary-search nearest-centroid quantization
__device__ __constant__ float c_mid2[3] = {-0.9816f, 0.0f, 0.9816f};
__device__ __constant__ float c_mid4[15] = {
    -2.4008f, -1.8435f, -1.4371f, -1.09925f, -0.79955f, -0.5224f, -0.2582f,
     0.0f,
     0.2582f,  0.5224f,  0.79955f,  1.09925f,  1.4371f,  1.8435f,  2.4008f
};

__device__ __forceinline__ float seal_sign(int d) {
    return (((static_cast<uint32_t>(d) * 0x9E3779B1u) >> 7) & 1u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ uint16_t f32_to_f16_bits(float x) {
    return __half_as_ushort(__float2half_rn(x));
}
__device__ __forceinline__ float f16_bits_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

// Warp-register normalized FWHT-128: 32 lanes, lane l holds elements 4*l + {0,1,2,3}. Exact involution (H = H^T = H^-1).
__device__ __forceinline__ void warp_fwht128(float v[4], int lane) {
    { const float a = v[0], b = v[1]; v[0] = a + b; v[1] = a - b; }
    { const float a = v[2], b = v[3]; v[2] = a + b; v[3] = a - b; }
    { const float a = v[0], b = v[2]; v[0] = a + b; v[2] = a - b; }
    { const float a = v[1], b = v[3]; v[1] = a + b; v[3] = a - b; }
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float o = __shfl_xor_sync(0xffffffffu, v[k], mask);
            v[k] = hi ? (o - v[k]) : (v[k] + o);
        }
    }
    constexpr float kNorm = 0.08838834764831845f;  // 1 / sqrt(128)
#pragma unroll
    for (int k = 0; k < 4; ++k) v[k] *= kNorm;
}

__device__ __forceinline__ uint32_t quant_lloyd2(float z) {
    uint32_t c = 0;
    c += (z >= c_mid2[0]);
    c += (z >= c_mid2[1]);
    c += (z >= c_mid2[2]);
    return c;
}

__device__ __forceinline__ uint32_t quant_lloyd4(float z) {
    // 4-step binary search over 15 sorted midpoints (exact nearest Lloyd-Max centroid)
    int lo = 0;
    if (z >= c_mid4[lo + 7]) lo += 8;
    if (z >= c_mid4[lo + 3]) lo += 4;
    if (z >= c_mid4[lo + 1]) lo += 2;
    if (z >= c_mid4[lo])     lo += 1;
    return static_cast<uint32_t>(lo);
}

__global__ void k_seal_reset(int32_t* sealed_until) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *sealed_until = kSealSinkToks;
}

// Write sink [0..127] and/or ring [max(pos0, end-256)..end) for host-known prefill range [pos0, pos0+N)
__global__ void k_seal_write_sink_host(uint16_t* __restrict__ k_sink, uint16_t* __restrict__ v_sink,
                                       const float* __restrict__ k, const float* __restrict__ v,
                                       int N, int pos0, int nkv, int hd) {
    const int n_sink = min(N, kSealSinkToks - pos0);
    if (n_sink <= 0) return;
    const size_t total = static_cast<size_t>(n_sink) * nkv * hd;
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const size_t w = static_cast<size_t>(nkv) * hd;
    const size_t t = i / w;
    const size_t r = i - t * w;
    const size_t dst = static_cast<size_t>(pos0 + static_cast<int>(t)) * w + r;
    k_sink[dst] = f32_to_f16_bits(k[i]);
    v_sink[dst] = f32_to_f16_bits(v[i]);
}

__global__ void k_seal_write_ring_host(uint16_t* __restrict__ k_ring, uint16_t* __restrict__ v_ring,
                                       const float* __restrict__ k, const float* __restrict__ v,
                                       int N, int pos0, int start_t, int nkv, int hd) {
    const int cnt = N - start_t;
    if (cnt <= 0) return;
    const size_t w = static_cast<size_t>(nkv) * hd;
    const size_t total = static_cast<size_t>(cnt) * w;
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const size_t dt = i / w;
    const size_t r = i - dt * w;
    const int t = start_t + static_cast<int>(dt);
    const int c = pos0 + t;
    const size_t dst = static_cast<size_t>(c & (kSealRingToks - 1)) * w + r;
    const size_t src = static_cast<size_t>(t) * w + r;
    k_ring[dst] = f32_to_f16_bits(k[src]);
    v_ring[dst] = f32_to_f16_bits(v[src]);
}

// Seal a contiguous range of 16-token blocks [blk_begin, blk_end) during host prefill.
// Grid: (blk_end - blk_begin, nkv * nhalf * 2) where blockIdx.y encodes (is_v, kvh, hf).
// Block: 512 threads (16 warps = 16 tokens in the block).
template <int BITS>
__global__ void __launch_bounds__(512)
k_seal_encode_host(uint8_t* __restrict__ k_seal, uint8_t* __restrict__ v_seal,
                   const uint16_t* __restrict__ k_ring, const uint16_t* __restrict__ v_ring,
                   const float* __restrict__ k_in, const float* __restrict__ v_in,
                   int blk_begin, int pos0, int N, int nkv, int hd) {
    const int nhalf = hd / 128;
    const int blk = blk_begin + static_cast<int>(blockIdx.x);
    const int y = static_cast<int>(blockIdx.y);
    const int is_v = y / (nkv * nhalf);
    const int rem  = y - is_v * (nkv * nhalf);
    const int kvh  = rem / nhalf;
    const int hf   = rem - kvh * nhalf;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;   // token sub-index 0..15
    const int lane = tid & 31;   // 4 dims: 4*lane + 0..3
    const int c    = blk * kSealBlockToks + warp;
    const size_t w = static_cast<size_t>(nkv) * hd;

    float v[4];
    const float* in_ptr = is_v ? v_in : k_in;
    const uint16_t* ring_ptr = is_v ? v_ring : k_ring;
    if (c >= pos0 && c < pos0 + N) {
        const float* src = in_ptr + static_cast<size_t>(c - pos0) * w + kvh * hd + hf * 128 + lane * 4;
        const float4 f4 = *reinterpret_cast<const float4*>(src);
        v[0] = f4.x; v[1] = f4.y; v[2] = f4.z; v[3] = f4.w;
    } else {
        const uint16_t* src = ring_ptr + static_cast<size_t>(c & (kSealRingToks - 1)) * w + kvh * hd + hf * 128 + lane * 4;
        v[0] = f16_bits_to_f32(src[0]);
        v[1] = f16_bits_to_f32(src[1]);
        v[2] = f16_bits_to_f32(src[2]);
        v[3] = f16_bits_to_f32(src[3]);
    }

#pragma unroll
    for (int k = 0; k < 4; ++k) v[k] *= seal_sign(lane * 4 + k);
    warp_fwht128(v, lane);

    __shared__ float sm_rot[16][128];
    __shared__ float sm_mu[128];
    __shared__ float sm_max[4];
    __shared__ float sm_mean_scale;

    sm_rot[warp][lane * 4 + 0] = v[0];
    sm_rot[warp][lane * 4 + 1] = v[1];
    sm_rot[warp][lane * 4 + 2] = v[2];
    sm_rot[warp][lane * 4 + 3] = v[3];
    __syncthreads();

    // First 128 threads compute per-channel mean across the 16 tokens
    float mu_d = 0.0f;
    if (tid < 128) {
#pragma unroll
        for (int t = 0; t < 16; ++t) mu_d += sm_rot[t][tid];
        mu_d *= (1.0f / 16.0f);
        sm_mu[tid] = mu_d;
        float am = fabsf(mu_d);
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
        if ((tid & 31) == 0) sm_max[tid >> 5] = am;
    }
    __syncthreads();

    using BlkT = typename std::conditional<BITS == 2, SealBlock2, SealBlock4>::type;
    BlkT* dst_blk = reinterpret_cast<BlkT*>(is_v ? v_seal : k_seal) + (static_cast<size_t>(blk) * nkv + kvh) * nhalf + hf;

    if (tid == 0) {
        const float max_abs = fmaxf(fmaxf(sm_max[0], sm_max[1]), fmaxf(sm_max[2], sm_max[3]));
        const float ms = (max_abs > 0.0f) ? (max_abs / 7.5f) : 0.0f;
        const uint16_t ms_h = f32_to_f16_bits(ms);
        dst_blk->mean_scale_f16 = ms_h;
        dst_blk->pad0 = 0;
        sm_mean_scale = f16_bits_to_f32(ms_h);  // decode using the exact stored FP16 mean_scale!
    }
    __syncthreads();

    if (tid < 64) {
        const float ms = sm_mean_scale;
        const float inv_ms = (ms > 0.0f) ? (1.0f / ms) : 0.0f;
        const int q0 = max(0, min(15, static_cast<int>(rintf(sm_mu[tid * 2 + 0] * inv_ms + 7.5f))));
        const int q1 = max(0, min(15, static_cast<int>(rintf(sm_mu[tid * 2 + 1] * inv_ms + 7.5f))));
        dst_blk->mean_q4[tid] = static_cast<uint8_t>(q0 | (q1 << 4));
        sm_mu[tid * 2 + 0] = (static_cast<float>(q0) - 7.5f) * ms;
        sm_mu[tid * 2 + 1] = (static_cast<float>(q1) - 7.5f) * ms;
    }
    __syncthreads();

    // Warp `warp` quantizes token `warp`'s residual using the reconstructed mu_hat
    float res[4];
    float var = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        res[k] = v[k] - sm_mu[lane * 4 + k];
        var += res[k] * res[k];
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) var += __shfl_xor_sync(0xffffffffu, var, off);
    const float std_v = sqrtf(var * (1.0f / 128.0f));
    const uint16_t std_h = f32_to_f16_bits(std_v);
    if (lane == 0) dst_blk->tok_std_f16[warp] = std_h;
    const float std_q = f16_bits_to_f32(std_h);
    const float inv_std = (std_q > 1e-12f) ? (1.0f / std_q) : 0.0f;

    if constexpr (BITS == 4) {
        const uint32_t q0 = quant_lloyd4(res[0] * inv_std);
        const uint32_t q1 = quant_lloyd4(res[1] * inv_std);
        const uint32_t q2 = quant_lloyd4(res[2] * inv_std);
        const uint32_t q3 = quant_lloyd4(res[3] * inv_std);
        dst_blk->codes[warp * 64 + lane * 2 + 0] = static_cast<uint8_t>(q0 | (q1 << 4));
        dst_blk->codes[warp * 64 + lane * 2 + 1] = static_cast<uint8_t>(q2 | (q3 << 4));
    } else {
        const uint32_t q0 = quant_lloyd2(res[0] * inv_std);
        const uint32_t q1 = quant_lloyd2(res[1] * inv_std);
        const uint32_t q2 = quant_lloyd2(res[2] * inv_std);
        const uint32_t q3 = quant_lloyd2(res[3] * inv_std);
        dst_blk->codes[warp * 32 + lane] = static_cast<uint8_t>(q0 | (q1 << 2) | (q2 << 4) | (q3 << 6));
    }
}

__global__ void k_seal_advance_until(int32_t* sealed_until, int target) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        if (target > *sealed_until) *sealed_until = target;
    }
}

// Graph-capturable device-position append for n <= 16 tokens (writes sink if < 128 and always writes ring)
__global__ void k_seal_append_dev_write(uint16_t* __restrict__ k_sink, uint16_t* __restrict__ v_sink,
                                        uint16_t* __restrict__ k_ring, uint16_t* __restrict__ v_ring,
                                        const float* __restrict__ k, const float* __restrict__ v,
                                        int n, const int32_t* __restrict__ steps, int step_stride, int nkv, int hd) {
    const size_t w = static_cast<size_t>(nkv) * hd;
    const size_t total = static_cast<size_t>(n) * w;
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int t = static_cast<int>(i / w);
    const size_t r = i - static_cast<size_t>(t) * w;
    const int c = steps[t * step_stride + kStepPos];
    if (c < 0) return;
    const uint16_t kh = f32_to_f16_bits(k[i]);
    const uint16_t vh = f32_to_f16_bits(v[i]);
    if (c < kSealSinkToks) {
        k_sink[static_cast<size_t>(c) * w + r] = kh;
        v_sink[static_cast<size_t>(c) * w + r] = vh;
    }
    const size_t ridx = static_cast<size_t>(c & (kSealRingToks - 1)) * w + r;
    k_ring[ridx] = kh;
    v_ring[ridx] = vh;
}

// Graph-capturable seal step after device-position append: checks if (end - 32) & ~15 > *sealed_until,
// seals at most 2 blocks (for n <= 16, at most 1 block crosses a 16-token boundary, 2 for safety) from ring!
// Grid: (2, nkv * nhalf * 2), Block: 512 threads.
template <int BITS>
__global__ void __launch_bounds__(512)
k_seal_encode_dev_step(uint8_t* __restrict__ k_seal, uint8_t* __restrict__ v_seal,
                       const uint16_t* __restrict__ k_ring, const uint16_t* __restrict__ v_ring,
                       const int32_t* __restrict__ sealed_until,
                       const int32_t* __restrict__ steps, int step_stride, int n, int nkv, int hd) {
    const int end_pos = steps[(n - 1) * step_stride + kStepPos] + 1;
    const int target = max(kSealSinkToks, (end_pos - kSealLagToks) & ~(kSealBlockToks - 1));
    const int cur = *sealed_until;
    const int blk = (cur >> 4) + static_cast<int>(blockIdx.x);
    if ((blk + 1) * kSealBlockToks > target) return;

    const int nhalf = hd / 128;
    const int y = static_cast<int>(blockIdx.y);
    const int is_v = y / (nkv * nhalf);
    const int rem  = y - is_v * (nkv * nhalf);
    const int kvh  = rem / nhalf;
    const int hf   = rem - kvh * nhalf;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c    = blk * kSealBlockToks + warp;
    const size_t w = static_cast<size_t>(nkv) * hd;

    const uint16_t* ring_ptr = is_v ? v_ring : k_ring;
    const uint16_t* src = ring_ptr + static_cast<size_t>(c & (kSealRingToks - 1)) * w + kvh * hd + hf * 128 + lane * 4;
    float v[4];
    v[0] = f16_bits_to_f32(src[0]);
    v[1] = f16_bits_to_f32(src[1]);
    v[2] = f16_bits_to_f32(src[2]);
    v[3] = f16_bits_to_f32(src[3]);
#pragma unroll
    for (int k = 0; k < 4; ++k) v[k] *= seal_sign(lane * 4 + k);
    warp_fwht128(v, lane);

    __shared__ float sm_rot[16][128];
    __shared__ float sm_mu[128];
    __shared__ float sm_max[4];
    __shared__ float sm_mean_scale;

    sm_rot[warp][lane * 4 + 0] = v[0];
    sm_rot[warp][lane * 4 + 1] = v[1];
    sm_rot[warp][lane * 4 + 2] = v[2];
    sm_rot[warp][lane * 4 + 3] = v[3];
    __syncthreads();

    if (tid < 128) {
        float mu_d = 0.0f;
#pragma unroll
        for (int t = 0; t < 16; ++t) mu_d += sm_rot[t][tid];
        mu_d *= (1.0f / 16.0f);
        sm_mu[tid] = mu_d;
        float am = fabsf(mu_d);
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
        if ((tid & 31) == 0) sm_max[tid >> 5] = am;
    }
    __syncthreads();

    using BlkT = typename std::conditional<BITS == 2, SealBlock2, SealBlock4>::type;
    BlkT* dst_blk = reinterpret_cast<BlkT*>(is_v ? v_seal : k_seal) + (static_cast<size_t>(blk) * nkv + kvh) * nhalf + hf;

    if (tid == 0) {
        const float max_abs = fmaxf(fmaxf(sm_max[0], sm_max[1]), fmaxf(sm_max[2], sm_max[3]));
        const float ms = (max_abs > 0.0f) ? (max_abs / 7.5f) : 0.0f;
        const uint16_t ms_h = f32_to_f16_bits(ms);
        dst_blk->mean_scale_f16 = ms_h;
        dst_blk->pad0 = 0;
        sm_mean_scale = f16_bits_to_f32(ms_h);
    }
    __syncthreads();

    if (tid < 64) {
        const float ms = sm_mean_scale;
        const float inv_ms = (ms > 0.0f) ? (1.0f / ms) : 0.0f;
        const int q0 = max(0, min(15, static_cast<int>(rintf(sm_mu[tid * 2 + 0] * inv_ms + 7.5f))));
        const int q1 = max(0, min(15, static_cast<int>(rintf(sm_mu[tid * 2 + 1] * inv_ms + 7.5f))));
        dst_blk->mean_q4[tid] = static_cast<uint8_t>(q0 | (q1 << 4));
        sm_mu[tid * 2 + 0] = (static_cast<float>(q0) - 7.5f) * ms;
        sm_mu[tid * 2 + 1] = (static_cast<float>(q1) - 7.5f) * ms;
    }
    __syncthreads();

    float res[4];
    float var = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        res[k] = v[k] - sm_mu[lane * 4 + k];
        var += res[k] * res[k];
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) var += __shfl_xor_sync(0xffffffffu, var, off);
    const float std_v = sqrtf(var * (1.0f / 128.0f));
    const uint16_t std_h = f32_to_f16_bits(std_v);
    if (lane == 0) dst_blk->tok_std_f16[warp] = std_h;
    const float std_q = f16_bits_to_f32(std_h);
    const float inv_std = (std_q > 1e-12f) ? (1.0f / std_q) : 0.0f;

    if constexpr (BITS == 4) {
        const uint32_t q0 = quant_lloyd4(res[0] * inv_std);
        const uint32_t q1 = quant_lloyd4(res[1] * inv_std);
        const uint32_t q2 = quant_lloyd4(res[2] * inv_std);
        const uint32_t q3 = quant_lloyd4(res[3] * inv_std);
        dst_blk->codes[warp * 64 + lane * 2 + 0] = static_cast<uint8_t>(q0 | (q1 << 4));
        dst_blk->codes[warp * 64 + lane * 2 + 1] = static_cast<uint8_t>(q2 | (q3 << 4));
    } else {
        const uint32_t q0 = quant_lloyd2(res[0] * inv_std);
        const uint32_t q1 = quant_lloyd2(res[1] * inv_std);
        const uint32_t q2 = quant_lloyd2(res[2] * inv_std);
        const uint32_t q3 = quant_lloyd2(res[3] * inv_std);
        dst_blk->codes[warp * 32 + lane] = static_cast<uint8_t>(q0 | (q1 << 2) | (q2 << 4) | (q3 << 6));
    }
}

__global__ void k_seal_advance_dev(int32_t* sealed_until, const int32_t* steps, int step_stride, int n) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const int end_pos = steps[(n - 1) * step_stride + kStepPos] + 1;
        const int target = max(kSealSinkToks, (end_pos - kSealLagToks) & ~(kSealBlockToks - 1));
        const int cur = *sealed_until;
        const int next = min(target, cur + 2 * kSealBlockToks);
        if (next > cur) *sealed_until = next;
    }
}

// Reconstruct 4 rotated dims for lane `lane` of token `sub` (0..15) from a SealBlock<BITS>
template <int BITS>
__device__ __forceinline__ void decode_seal_lane4(const void* blk_ptr, int sub, int lane, float out[4]) {
    using BlkT = typename std::conditional<BITS == 2, SealBlock2, SealBlock4>::type;
    const BlkT* blk = reinterpret_cast<const BlkT*>(blk_ptr);
    const float ms = f16_bits_to_f32(blk->mean_scale_f16);
    const float st = f16_bits_to_f32(blk->tok_std_f16[sub]);
    const uint8_t m01 = blk->mean_q4[lane * 2 + 0];
    const uint8_t m23 = blk->mean_q4[lane * 2 + 1];
    const float mu0 = (static_cast<float>(m01 & 0x0Fu) - 7.5f) * ms;
    const float mu1 = (static_cast<float>(m01 >> 4) - 7.5f) * ms;
    const float mu2 = (static_cast<float>(m23 & 0x0Fu) - 7.5f) * ms;
    const float mu3 = (static_cast<float>(m23 >> 4) - 7.5f) * ms;
    if constexpr (BITS == 4) {
        const uint8_t b01 = blk->codes[sub * 64 + lane * 2 + 0];
        const uint8_t b23 = blk->codes[sub * 64 + lane * 2 + 1];
        out[0] = fmaf(st, c_lloyd4[b01 & 0x0Fu], mu0);
        out[1] = fmaf(st, c_lloyd4[b01 >> 4],    mu1);
        out[2] = fmaf(st, c_lloyd4[b23 & 0x0Fu], mu2);
        out[3] = fmaf(st, c_lloyd4[b23 >> 4],    mu3);
    } else {
        const uint8_t b = blk->codes[sub * 32 + lane];
        out[0] = fmaf(st, c_lloyd2[(b >> 0) & 3u], mu0);
        out[1] = fmaf(st, c_lloyd2[(b >> 2) & 3u], mu1);
        out[2] = fmaf(st, c_lloyd2[(b >> 4) & 3u], mu2);
        out[3] = fmaf(st, c_lloyd2[(b >> 6) & 3u], mu3);
    }
}

// Fused SealKV QSA Attention Kernel for hd == 256 (2 x 128-dim halves).
// Grid: (nh * n_splits, N). Block: 128 threads (4 warps cooperatively split the selected tokens).
// If n_splits == 1: writes final out[t * nh * 256 + h * 256 + d] directly!
// If n_splits > 1: writes (m, l, acc[256]) into scratch[((t * nh + h) * n_splits + s) * 258] for k_seal_attn_merge!
template <int BITS, bool SPLIT>
__global__ void __launch_bounds__(128)
k_seal_attn_256(const uint8_t* __restrict__ k_seal, const uint8_t* __restrict__ v_seal,
                const uint16_t* __restrict__ k_sink, const uint16_t* __restrict__ v_sink,
                const uint16_t* __restrict__ k_ring, const uint16_t* __restrict__ v_ring,
                const int32_t* __restrict__ sealed_until,
                const float* __restrict__ q_all, const int32_t* __restrict__ sel_ids,
                const int32_t* __restrict__ steps, int step_stride, int cap,
                int nh, int nkv, int n_splits, float* __restrict__ scratch, float* __restrict__ out) {
    constexpr int HD = 256;
    const int t = static_cast<int>(blockIdx.y);
    const int hs = static_cast<int>(blockIdx.x);
    const int h = SPLIT ? (hs / n_splits) : hs;
    const int sp = SPLIT ? (hs - h * n_splits) : 0;
    const int kvh = h / (nh / nkv);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int n_kv  = steps[t * step_stride + kStepNKv];
    const int width = steps[t * step_stride + kStepWidth];
    const int su    = *sealed_until;
    const int32_t* ids = sel_ids + static_cast<size_t>(t) * cap;

    // Load unrotated q[2][4] and compute rotated qr[2][4] = H * D * q ONCE per warp
    const float* q_ptr = q_all + (static_cast<size_t>(t) * nh + h) * HD;
    float q[2][4], qr[2][4];
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
        const float4 f4 = *reinterpret_cast<const float4*>(q_ptr + hf * 128 + lane * 4);
        q[hf][0] = f4.x; q[hf][1] = f4.y; q[hf][2] = f4.z; q[hf][3] = f4.w;
#pragma unroll
        for (int k = 0; k < 4; ++k) qr[hf][k] = q[hf][k] * seal_sign(lane * 4 + k);
        warp_fwht128(qr[hf], lane);
    }

    float acc_u[2][4] = {};
    float acc_s[2][4] = {};
    float m = -1e30f;
    float l = 0.0f;

    constexpr float kScale = 0.0625f;  // 1 / sqrt(256)
    const size_t kv_stride = static_cast<size_t>(nkv) * HD;
    constexpr size_t kBlkBytes = (BITS == 2) ? sizeof(SealBlock2) : sizeof(SealBlock4);

    // Divide [0, width) across (n_splits * 4) warps
    const int total_warps = n_splits * 4;
    const int global_warp = sp * 4 + warp;

    for (int idx = global_warp; idx < width; idx += total_warps) {
        const int c = ids[idx];
        if (c < 0 || c >= n_kv) continue;

        float dot = 0.0f;
        const bool is_sink = (c < kSealSinkToks);
        const bool is_sealed = (!is_sink && c < su);

        if (is_sealed) {
            const size_t blk_base = (static_cast<size_t>(c >> 4) * nkv + kvh) * 2;
            const int sub = c & 15;
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                float kr[4];
                decode_seal_lane4<BITS>(k_seal + (blk_base + hf) * kBlkBytes, sub, lane, kr);
                dot += qr[hf][0] * kr[0] + qr[hf][1] * kr[1] + qr[hf][2] * kr[2] + qr[hf][3] * kr[3];
            }
        } else {
            const uint16_t* ksrc = (is_sink ? k_sink : k_ring) +
                                   static_cast<size_t>(is_sink ? c : (c & (kSealRingToks - 1))) * kv_stride + kvh * HD;
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                const uint16_t* p = ksrc + hf * 128 + lane * 4;
                dot += q[hf][0] * f16_bits_to_f32(p[0]) + q[hf][1] * f16_bits_to_f32(p[1]) +
                       q[hf][2] * f16_bits_to_f32(p[2]) + q[hf][3] * f16_bits_to_f32(p[3]);
            }
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        dot *= kScale;

        const float m_new = fmaxf(m, dot);
        const float alpha = (l > 0.0f) ? __expf(m - m_new) : 0.0f;
        const float p = __expf(dot - m_new);
        l = l * alpha + p;
        m = m_new;

#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                acc_u[hf][k] *= alpha;
                acc_s[hf][k] *= alpha;
            }
        }

        if (is_sealed) {
            const size_t blk_base = (static_cast<size_t>(c >> 4) * nkv + kvh) * 2;
            const int sub = c & 15;
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                float vr[4];
                decode_seal_lane4<BITS>(v_seal + (blk_base + hf) * kBlkBytes, sub, lane, vr);
#pragma unroll
                for (int k = 0; k < 4; ++k) acc_s[hf][k] = fmaf(p, vr[k], acc_s[hf][k]);
            }
        } else {
            const uint16_t* vsrc = (is_sink ? v_sink : v_ring) +
                                   static_cast<size_t>(is_sink ? c : (c & (kSealRingToks - 1))) * kv_stride + kvh * HD;
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                const uint16_t* vp = vsrc + hf * 128 + lane * 4;
#pragma unroll
                for (int k = 0; k < 4; ++k) acc_u[hf][k] = fmaf(p, f16_bits_to_f32(vp[k]), acc_u[hf][k]);
            }
        }
    }

    // Unrotate accumulated sealed value sum ONCE per warp and combine with unsealed sum
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
        warp_fwht128(acc_s[hf], lane);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            acc_u[hf][k] += acc_s[hf][k] * seal_sign(lane * 4 + k);
        }
    }

    // Reduce across the 4 warps in this CTA via shared memory
    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_acc[4][HD];

    if (lane == 0) {
        sm_m[warp] = m;
        sm_l[warp] = l;
    }
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            sm_acc[warp][hf * 128 + lane * 4 + k] = acc_u[hf][k];
        }
    }
    __syncthreads();

    // 128 threads merge 256 dims (2 dims per thread)
    const float m0 = sm_m[0], m1 = sm_m[1], m2 = sm_m[2], m3 = sm_m[3];
    const float l0 = sm_l[0], l1 = sm_l[1], l2 = sm_l[2], l3 = sm_l[3];
    const float gm = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
    const float w0 = (l0 > 0.0f) ? __expf(m0 - gm) : 0.0f;
    const float w1 = (l1 > 0.0f) ? __expf(m1 - gm) : 0.0f;
    const float w2 = (l2 > 0.0f) ? __expf(m2 - gm) : 0.0f;
    const float w3 = (l3 > 0.0f) ? __expf(m3 - gm) : 0.0f;
    const float gl = l0 * w0 + l1 * w1 + l2 * w2 + l3 * w3;

    if constexpr (!SPLIT) {
        const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        float* o = out + (static_cast<size_t>(t) * nh + h) * HD;
        for (int d = tid; d < HD; d += 128) {
            const float val = sm_acc[0][d] * w0 + sm_acc[1][d] * w1 + sm_acc[2][d] * w2 + sm_acc[3][d] * w3;
            o[d] = val * inv_l;
        }
    } else {
        float* dst = scratch + ((static_cast<size_t>(t) * nh + h) * n_splits + sp) * (HD + 2);
        if (tid == 0) {
            dst[0] = gm;
            dst[1] = gl;
        }
        for (int d = tid; d < HD; d += 128) {
            dst[2 + d] = sm_acc[0][d] * w0 + sm_acc[1][d] * w1 + sm_acc[2][d] * w2 + sm_acc[3][d] * w3;
        }
    }
}

__global__ void __launch_bounds__(256)
k_seal_attn_merge_256(const float* __restrict__ scratch, int nh, int n_splits, float* __restrict__ out) {
    constexpr int HD = 256;
    const int t = static_cast<int>(blockIdx.y);
    const int h = static_cast<int>(blockIdx.x);
    const int d = threadIdx.x;

    const float* base = scratch + (static_cast<size_t>(t) * nh + h) * n_splits * (HD + 2);
    float gm = -1e30f;
    for (int s = 0; s < n_splits; ++s) {
        const float ls = base[s * (HD + 2) + 1];
        if (ls > 0.0f) gm = fmaxf(gm, base[s * (HD + 2) + 0]);
    }
    float gl = 0.0f;
    float sum = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float ms = base[s * (HD + 2) + 0];
        const float ls = base[s * (HD + 2) + 1];
        if (ls > 0.0f) {
            const float ws = __expf(ms - gm);
            gl += ls * ws;
            sum = fmaf(base[s * (HD + 2) + 2 + d], ws, sum);
        }
    }
    out[(static_cast<size_t>(t) * nh + h) * HD + d] = (gl > 0.0f) ? (sum / gl) : 0.0f;
}

}  // namespace

void sealkv_assign_aux(SealKvState& out, uint8_t* k_pool, uint8_t* v_pool, void* aux_base, int nkv, int hd, int bits) {
    out.k_seal = k_pool;
    out.v_seal = v_pool;
    out.bits = (bits == 2) ? 2 : 4;
    auto al16 = [](size_t x) { return (x + 15) & ~size_t(15); };
    const size_t sink_one = al16(static_cast<size_t>(kSealSinkToks) * nkv * hd * 2);
    const size_t ring_one = al16(static_cast<size_t>(kSealRingToks) * nkv * hd * 2);
    uint8_t* p = reinterpret_cast<uint8_t*>(aux_base);
    out.k_sink = reinterpret_cast<uint16_t*>(p); p += sink_one;
    out.v_sink = reinterpret_cast<uint16_t*>(p); p += sink_one;
    out.k_ring = reinterpret_cast<uint16_t*>(p); p += ring_one;
    out.v_ring = reinterpret_cast<uint16_t*>(p); p += ring_one;
    out.sealed_until = reinterpret_cast<int32_t*>(p);
}

void sealkv_reset(const SealKvState& st, cudaStream_t stream) {
    if (st.sealed_until) k_seal_reset<<<1, 1, 0, stream>>>(st.sealed_until);
}

void sealkv_append_host(const SealKvState& st, const float* k, const float* v, int N, int pos0, int nkv, int hd, cudaStream_t stream) {
    if (N <= 0 || !st.k_seal || !st.v_seal) return;
    const size_t w = static_cast<size_t>(nkv) * hd;
    // 1. Sink [0..127]
    if (pos0 < kSealSinkToks) {
        const int n_sink = std::min(N, kSealSinkToks - pos0);
        const size_t total = static_cast<size_t>(n_sink) * w;
        k_seal_write_sink_host<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(st.k_sink, st.v_sink, k, v, N, pos0, nkv, hd);
    }
    // 2. Seal complete 16-token blocks up to (end - 32) & ~15 BEFORE overwriting ring with the new tail!
    const int end = pos0 + N;
    const int target = std::max(kSealSinkToks, (end - kSealLagToks) & ~(kSealBlockToks - 1));
    const int prev_safe = std::max(kSealSinkToks, (pos0 - kSealLagToks - kSealBlockToks) & ~(kSealBlockToks - 1));
    const int blk_begin = prev_safe >> 4;
    const int blk_end   = target >> 4;
    if (blk_end > blk_begin) {
        const dim3 grid(static_cast<unsigned>(blk_end - blk_begin), static_cast<unsigned>(nkv * (hd / 128) * 2));
        if (st.bits == 2) {
            k_seal_encode_host<2><<<grid, 512, 0, stream>>>(st.k_seal, st.v_seal, st.k_ring, st.v_ring, k, v, blk_begin, pos0, N, nkv, hd);
        } else {
            k_seal_encode_host<4><<<grid, 512, 0, stream>>>(st.k_seal, st.v_seal, st.k_ring, st.v_ring, k, v, blk_begin, pos0, N, nkv, hd);
        }
        k_seal_advance_until<<<1, 1, 0, stream>>>(st.sealed_until, target);
    }
    // 3. Populate recent ring with the tail [max(0, N - 256)..N)
    const int start_t = std::max(0, N - kSealRingToks);
    const size_t ring_total = static_cast<size_t>(N - start_t) * w;
    k_seal_write_ring_host<<<static_cast<unsigned>((ring_total + 255) / 256), 256, 0, stream>>>(
        st.k_ring, st.v_ring, k, v, N, pos0, start_t, nkv, hd);
}

void sealkv_append_dev(const SealKvState& st, const float* k, const float* v, int n, const int32_t* steps, int step_stride,
                       int nkv, int hd, cudaStream_t stream) {
    if (n <= 0 || !st.k_seal || !st.v_seal) return;
    const size_t total = static_cast<size_t>(n) * nkv * hd;
    k_seal_append_dev_write<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
        st.k_sink, st.v_sink, st.k_ring, st.v_ring, k, v, n, steps, step_stride, nkv, hd);
    const dim3 grid(2u, static_cast<unsigned>(nkv * (hd / 128) * 2));
    if (st.bits == 2) {
        k_seal_encode_dev_step<2><<<grid, 512, 0, stream>>>(st.k_seal, st.v_seal, st.k_ring, st.v_ring, st.sealed_until, steps, step_stride, n, nkv, hd);
    } else {
        k_seal_encode_dev_step<4><<<grid, 512, 0, stream>>>(st.k_seal, st.v_seal, st.k_ring, st.v_ring, st.sealed_until, steps, step_stride, n, nkv, hd);
    }
    k_seal_advance_dev<<<1, 1, 0, stream>>>(st.sealed_until, steps, step_stride, n);
}

void sealkv_attention(const SealKvState& st, const float* q, const int32_t* sel_ids, const int32_t* steps, int step_stride,
                      int cap, int N, int nh, int nkv, int hd, float* attn_scratch, float* out, cudaStream_t stream) {
    if (N <= 0 || hd != 256) return;
    // Use split-K for small N (decode / small speculative windows) to saturate Blackwell SMs
    const int n_splits = (N == 1) ? 8 : (N <= 4 ? 4 : 1);
    if (n_splits > 1 && attn_scratch) {
        const dim3 grid(static_cast<unsigned>(nh * n_splits), static_cast<unsigned>(N));
        if (st.bits == 2) {
            k_seal_attn_256<2, true><<<grid, 128, 0, stream>>>(
                st.k_seal, st.v_seal, st.k_sink, st.v_sink, st.k_ring, st.v_ring, st.sealed_until,
                q, sel_ids, steps, step_stride, cap, nh, nkv, n_splits, attn_scratch, out);
        } else {
            k_seal_attn_256<4, true><<<grid, 128, 0, stream>>>(
                st.k_seal, st.v_seal, st.k_sink, st.v_sink, st.k_ring, st.v_ring, st.sealed_until,
                q, sel_ids, steps, step_stride, cap, nh, nkv, n_splits, attn_scratch, out);
        }
        k_seal_attn_merge_256<<<dim3(static_cast<unsigned>(nh), static_cast<unsigned>(N)), 256, 0, stream>>>(
            attn_scratch, nh, n_splits, out);
    } else {
        const dim3 grid(static_cast<unsigned>(nh), static_cast<unsigned>(N));
        if (st.bits == 2) {
            k_seal_attn_256<2, false><<<grid, 128, 0, stream>>>(
                st.k_seal, st.v_seal, st.k_sink, st.v_sink, st.k_ring, st.v_ring, st.sealed_until,
                q, sel_ids, steps, step_stride, cap, nh, nkv, 1, nullptr, out);
        } else {
            k_seal_attn_256<4, false><<<grid, 128, 0, stream>>>(
                st.k_seal, st.v_seal, st.k_sink, st.v_sink, st.k_ring, st.v_ring, st.sealed_until,
                q, sel_ids, steps, step_stride, cap, nh, nkv, 1, nullptr, out);
        }
    }
}

}  // namespace strata::q4lite
