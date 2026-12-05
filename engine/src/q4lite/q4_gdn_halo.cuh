// src/q4lite/q4_gdn_halo.cuh - STRATA_HALO_Q4 (Strix Halo gfx1151):
//   1. Single-stream hipGraph-capturable batched GDN decode kernels for B = 1..64 slots:
//        - k_halo_gdn_gates_conv_batch: computes gate/beta + conv1d + SiLU + L2-norm + hist shift for all B slots in 1 launch.
//        - k_halo_gdn_step_norm_batch<false> (FP32 state, EXACT & FAST): bit-identical to fused_gdn_step_norm, 1 launch for all B slots.
//        - k_halo_gdn_step_norm_batch<true>  (BF16 state, FAST only): 30 MiB/slot (2x smaller state & 2x less DRAM R+W at C32/C64),
//          1 launch for all B slots (collapses 192 multi-stream launches + 7-thread OS barrier into 2 single-stream launches!).
//   2. Fast coalesced BF16 <-> FP32 state conversion kernels for prefill/verify interop with gdn_wmma_scan.
//
// Included by q4_gdn.cu only. Never executed when STRATA_HALO_Q4 is off.
#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace strata::q4lite::halo_gdn {

inline constexpr int kS = 128;
inline constexpr int kRG = 4;
inline constexpr int kRPG = kS / kRG;   // 32 rows per thread
inline constexpr int kMaxBatch = 64;

struct BatchPtrs {
    void* state[kMaxBatch];   // float* (FP32) or uint16_t* (BF16) per row
    float* hist[kMaxBatch];   // [conv_dim][3] per row
};

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float f) {
    uint32_t bits = __float_as_uint(f);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    bits += 0x7FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>(bits >> 16);
}

__device__ __forceinline__ float bf16_to_f32_fast(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__global__ void __launch_bounds__(256) k_halo_gdn_bf16_to_f32(const uint16_t* __restrict__ src, float* __restrict__ dst, size_t n) {
    const size_t i = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < n) {
        const uint2 v = *reinterpret_cast<const uint2*>(src + i);
        float4 o;
        o.x = __uint_as_float((v.x & 0xFFFFu) << 16);
        o.y = __uint_as_float(v.x & 0xFFFF0000u);
        o.z = __uint_as_float((v.y & 0xFFFFu) << 16);
        o.w = __uint_as_float(v.y & 0xFFFF0000u);
        *reinterpret_cast<float4*>(dst + i) = o;
    } else {
        for (size_t k = i; k < n && k < i + 4; ++k) dst[k] = bf16_to_f32_fast(src[k]);
    }
}

__global__ void __launch_bounds__(256) k_halo_gdn_f32_to_bf16(const float* __restrict__ src, uint16_t* __restrict__ dst, size_t n) {
    const size_t i = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < n) {
        const float4 v = *reinterpret_cast<const float4*>(src + i);
        const uint32_t a = static_cast<uint32_t>(f32_to_bf16_rn(v.x)) | (static_cast<uint32_t>(f32_to_bf16_rn(v.y)) << 16);
        const uint32_t b = static_cast<uint32_t>(f32_to_bf16_rn(v.z)) | (static_cast<uint32_t>(f32_to_bf16_rn(v.w)) << 16);
        *reinterpret_cast<uint2*>(dst + i) = make_uint2(a, b);
    } else {
        for (size_t k = i; k < n && k < i + 4; ++k) dst[k] = f32_to_bf16_rn(src[k]);
    }
}

// Single-launch batched gates + conv1d + SiLU + L2-norm + in-place hist update for B slots
// Grid: dim3(C / 128, B), Block: 128 threads
__global__ void __launch_bounds__(kS) k_halo_gdn_gates_conv_batch(BatchPtrs ptrs,
                                                                  const float* __restrict__ qkv,
                                                                  const float* __restrict__ conv_w,
                                                                  const float* __restrict__ a_in,
                                                                  const float* __restrict__ b_in,
                                                                  const float* __restrict__ dt_bias,
                                                                  const float* __restrict__ ssm_a,
                                                                  float* __restrict__ h_out,
                                                                  float* __restrict__ gate_out,
                                                                  float* __restrict__ beta_out,
                                                                  int C, int qk_heads, int hv, float eps) {
    __shared__ float part[kS / 32];
    const int hb = static_cast<int>(blockIdx.x);   // 0 .. C/128 - 1
    const int r = static_cast<int>(blockIdx.y);    // 0 .. B - 1
    const int tid = threadIdx.x;                   // 0 .. 127
    if (hb == 0 && tid < hv) {
        const size_t gi = static_cast<size_t>(r) * hv + tid;
        const float v = a_in[gi] + dt_bias[tid];
        const float sp = v > 20.0f ? v : log1pf(expf(v));
        gate_out[gi] = sp * ssm_a[tid];
        beta_out[gi] = 1.0f / (1.0f + expf(-b_in[gi]));
    }
    const int c = hb * kS + tid;
    float* hist = ptrs.hist[r];
    const float v0 = hist[static_cast<size_t>(c) * 3];
    const float v1 = hist[static_cast<size_t>(c) * 3 + 1];
    const float v2 = hist[static_cast<size_t>(c) * 3 + 2];
    const float x = qkv[static_cast<size_t>(r) * C + c];
    const float sum = v0 * conv_w[static_cast<size_t>(c) * 4] +
                      v1 * conv_w[static_cast<size_t>(c) * 4 + 1] +
                      v2 * conv_w[static_cast<size_t>(c) * 4 + 2] +
                      x  * conv_w[static_cast<size_t>(c) * 4 + 3];
    hist[static_cast<size_t>(c) * 3] = v1;
    hist[static_cast<size_t>(c) * 3 + 1] = v2;
    hist[static_cast<size_t>(c) * 3 + 2] = x;
    float y = sum / (1.0f + __expf(-sum));
    if (hb < qk_heads) {
        float sq = y * y;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if ((tid & 31) == 0) part[tid >> 5] = sq;
        __syncthreads();
        const float ss = part[0] + part[1] + part[2] + part[3];
        y *= rsqrtf(ss + eps);
    }
    h_out[static_cast<size_t>(r) * C + c] = y;
}

// Single-launch batched GDN step + gated RMSNorm for B slots (BF16=false: exact bit-identical FP32; BF16=true: 2x less DRAM R+W)
// Grid: dim3(hv, B), Block: dim3(128, 4) = 512 threads (exact same reduction tree as fused_gdn_step_norm!)
template <bool BF16>
__global__ void __launch_bounds__(kS * kRG) k_halo_gdn_step_norm_batch(BatchPtrs ptrs,
                                                                       const float* __restrict__ h_in,
                                                                       const float* __restrict__ gate,
                                                                       const float* __restrict__ beta,
                                                                       const float* __restrict__ z_in,
                                                                       const float* __restrict__ gamma,
                                                                       float eps,
                                                                       float* __restrict__ y_out,
                                                                       int C, int h_k, int h_v) {
    __shared__ float sk[kS], sq[kS];
    __shared__ float red_kv[kRG][kS];
    __shared__ float red_o[kRG][kS];
    __shared__ float wsum[kS * kRG / 32];

    const int head = static_cast<int>(blockIdx.x);   // 0..hv-1
    const int row = static_cast<int>(blockIdx.y);    // 0..B-1
    const int col = threadIdx.x;                     // 0..127
    const int rg = threadIdx.y;                      // 0..3
    const int tid = rg * kS + col;
    // Qwen4 grouped head pairing (STRATA_GDN_PAIR_GROUPED=1): qh = head / (h_v / h_k)
    const int qh = head / (h_v / h_k);

    const float* hrow = h_in + static_cast<size_t>(row) * C;
    const float* q = hrow;
    const float* k = hrow + static_cast<size_t>(h_k) * kS;
    const float* v = hrow + static_cast<size_t>(2 * h_k) * kS;
    const float* z = z_in + static_cast<size_t>(row) * (static_cast<size_t>(h_v) * kS);
    float* y = y_out + static_cast<size_t>(row) * (static_cast<size_t>(h_v) * kS);

    if (tid < kS) {
        sk[tid] = k[qh * kS + tid];
        sq[tid] = q[qh * kS + tid];
    }

    float s[kRPG];
    const size_t row_stride = static_cast<size_t>(h_v) * kS;
    const size_t off0 = (static_cast<size_t>(rg * kRPG) * h_v + head) * kS + col;
    if constexpr (BF16) {
        uint16_t* base = static_cast<uint16_t*>(ptrs.state[row]) + off0;
#pragma unroll
        for (int r = 0; r < kRPG; ++r) s[r] = bf16_to_f32_fast(base[r * row_stride]);
    } else {
        float* base = static_cast<float*>(ptrs.state[row]) + off0;
#pragma unroll
        for (int r = 0; r < kRPG; ++r) s[r] = base[r * row_stride];
    }
    __syncthreads();

    const float g = __expf(gate[static_cast<size_t>(row) * h_v + head]);
    float kv = 0.0f;
#pragma unroll
    for (int r = 0; r < kRPG; ++r) kv = fmaf(s[r], sk[rg * kRPG + r], kv);
    red_kv[rg][col] = kv;
    __syncthreads();

    const float kv_col = red_kv[0][col] + red_kv[1][col] + red_kv[2][col] + red_kv[3][col];
    const float delta = (v[head * kS + col] - g * kv_col) * beta[static_cast<size_t>(row) * h_v + head];
    float o = 0.0f;
    if constexpr (BF16) {
        uint16_t* base = static_cast<uint16_t*>(ptrs.state[row]) + off0;
#pragma unroll
        for (int r = 0; r < kRPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * kRPG + r] * delta);
            o = fmaf(s[r], sq[rg * kRPG + r], o);
            base[r * row_stride] = f32_to_bf16_rn(s[r]);
        }
    } else {
        float* base = static_cast<float*>(ptrs.state[row]) + off0;
#pragma unroll
        for (int r = 0; r < kRPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * kRPG + r] * delta);
            o = fmaf(s[r], sq[rg * kRPG + r], o);
            base[r * row_stride] = s[r];
        }
    }
    red_o[rg][col] = o;
    __syncthreads();

    float oc = 0.0f, sq_part = 0.0f;
    if (rg == 0) {
        oc = (red_o[0][col] + red_o[1][col] + red_o[2][col] + red_o[3][col]) * rsqrtf(static_cast<float>(kS));
        sq_part = oc * oc;
    }
#pragma unroll
    for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
    if ((tid & 31) == 0) wsum[tid >> 5] = sq_part;
    __syncthreads();
    if (rg == 0) {
        const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        const float scale = rsqrtf(ss / static_cast<float>(kS) + eps);
        const float zz = z[head * kS + col];
        y[head * kS + col] = oc * scale * gamma[col] * (1.0f / (1.0f + __expf(-zz)));
    }
}

}  // namespace strata::q4lite::halo_gdn
