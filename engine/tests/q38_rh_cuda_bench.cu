// engine/tests/q38_rh_cuda_bench.cu
//
// Real CUDA microbenchmark & numerical parity harness for RH-Inspired
// ShinkaEvolve + llama.cpp-style (__dp4a / BlockQ8_1 / Stream-K / __shfl_xor_sync)
// Qwen3.8-27B (Q38) kernels on RTX 5060 Ti (SM 12.0) and RTX 3080 (SM 8.6).
//
// Shapes match Qwen3.8-27B (qwen35 dense 64-layer, including Offrail-27B-12G PTQ1_0):
//   - PQ2_0  (type 142) Decode GEMV: N = 5120, ROWS = 17408 (Baseline vs Phase 1 vs Phase 2 __dp4a+Stream-K)
//   - PTQ1_0 (type 143) Decode GEMV: N = 5120, ROWS = 17408 (Scalar ref parity + Baseline vs Phase 2 __dp4a+Stream-K)
//   - Fused Add+RMS+Q8_1:            N = 5120 (hidden residual + RMSNorm + Q8_1 quant)
//   - GQA Decode Attention:          q_heads = 24, kv_heads = 4 (6:1 GQA), D = 256, ctx = 2048
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "strata/math/q38_rh_opt.hpp"

#define CK(call)                                                                                 \
    do {                                                                                         \
        cudaError_t _e = (call);                                                                 \
        if (_e != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                   \
                         cudaGetErrorString(_e));                                                \
            std::exit(2);                                                                        \
        }                                                                                        \
    } while (0)

struct alignas(8) BlockQ8_1 {
    float d;
    float s;
    int32_t qs[8];
};

__device__ __forceinline__ float h16(const uint8_t* p) {
    return __half2float(__ushort_as_half(uint16_t(p[0]) | (uint16_t(p[1]) << 8)));
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) v += __shfl_down_sync(0xffffffffu, v, d);
    return v;
}

__device__ __forceinline__ float warp_sum_xor(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ int ptq1_0_trit(uint8_t bv, uint8_t pow3) {
    return int((unsigned(uint8_t(bv * pow3)) * 3u) >> 8) - 1;
}

__device__ __forceinline__ int32_t unpack_pq2_0_trits4(uint8_t qb) {
    const int32_t t0 = int(qb & 3u) - 1;
    const int32_t t1 = int((qb >> 2) & 3u) - 1;
    const int32_t t2 = int((qb >> 4) & 3u) - 1;
    const int32_t t3 = int((qb >> 6) & 3u) - 1;
    return (t0 & 0xFF) | ((t1 & 0xFF) << 8) | ((t2 & 0xFF) << 16) | ((t3 & 0xFF) << 24);
}

__device__ __forceinline__ int32_t unpack_ptq1_0_trits4(const uint8_t* blk, int lane) {
    constexpr uint8_t kPow3[5] = {1u, 3u, 9u, 27u, 81u};
    int32_t t0, t1, t2, t3;
    if (lane < 20) {
        const uint8_t p3 = kPow3[lane >> 2];
        const int m = (lane & 3) * 4;
        t0 = ptq1_0_trit(__ldg(blk + m + 0), p3);
        t1 = ptq1_0_trit(__ldg(blk + m + 1), p3);
        t2 = ptq1_0_trit(__ldg(blk + m + 2), p3);
        t3 = ptq1_0_trit(__ldg(blk + m + 3), p3);
    } else if (lane < 30) {
        const int jl = lane - 20;
        const uint8_t p3 = kPow3[jl >> 1];
        const int m = 16 + (jl & 1) * 4;
        t0 = ptq1_0_trit(__ldg(blk + m + 0), p3);
        t1 = ptq1_0_trit(__ldg(blk + m + 1), p3);
        t2 = ptq1_0_trit(__ldg(blk + m + 2), p3);
        t3 = ptq1_0_trit(__ldg(blk + m + 3), p3);
    } else if (lane == 30) {
        const uint8_t b0 = __ldg(blk + 24), b1 = __ldg(blk + 25);
        t0 = ptq1_0_trit(b0, 1u); t1 = ptq1_0_trit(b1, 1u);
        t2 = ptq1_0_trit(b0, 3u); t3 = ptq1_0_trit(b1, 3u);
    } else {
        const uint8_t b0 = __ldg(blk + 24), b1 = __ldg(blk + 25);
        t0 = ptq1_0_trit(b0, 9u);  t1 = ptq1_0_trit(b1, 9u);
        t2 = ptq1_0_trit(b0, 27u); t3 = ptq1_0_trit(b1, 27u);
    }
    return (t0 & 0xFF) | ((t1 & 0xFF) << 8) | ((t2 & 0xFF) << 16) | ((t3 & 0xFF) << 24);
}

// ============================================================================
// 1. PQ2_0 & PTQ1_0 Decode GEMV: Baseline vs Phase 1 vs Phase 2 (__dp4a + Stream-K)
// ============================================================================

__global__ void __launch_bounds__(128)
mv_pq2_0_baseline(const uint8_t* __restrict__ w, const float* __restrict__ x,
                  float* __restrict__ y, int n, int rows, size_t stride) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp) * 2;
    if (row0 >= rows) return;
    const bool has1 = (row0 + 1) < rows;
    const uint8_t* wp0 = w + size_t(row0) * stride;
    const uint8_t* wp1 = has1 ? (wp0 + stride) : wp0;
    const int nb = n / 128;
    float s0 = 0.f, s1 = 0.f;
    for (int b = 0; b < nb; ++b) {
        const float4 xv = __ldg(reinterpret_cast<const float4*>(x + b * 128 + lane * 4));
        const uint8_t* blk0 = wp0 + size_t(b) * 34;
        const float d0 = h16(blk0);
        const uint8_t qb0 = __ldg(blk0 + 2 + lane);
        const float a0 = fmaf(float(int(qb0 & 3) - 1), xv.x,
                         fmaf(float(int((qb0 >> 2) & 3) - 1), xv.y,
                         fmaf(float(int((qb0 >> 4) & 3) - 1), xv.z,
                              float(int((qb0 >> 6) & 3) - 1) * xv.w)));
        s0 = fmaf(d0, a0, s0);
        if (has1) {
            const uint8_t* blk1 = wp1 + size_t(b) * 34;
            const float d1 = h16(blk1);
            const uint8_t qb1 = __ldg(blk1 + 2 + lane);
            const float a1 = fmaf(float(int(qb1 & 3) - 1), xv.x,
                             fmaf(float(int((qb1 >> 2) & 3) - 1), xv.y,
                             fmaf(float(int((qb1 >> 4) & 3) - 1), xv.z,
                                  float(int((qb1 >> 6) & 3) - 1) * xv.w)));
            s1 = fmaf(d1, a1, s1);
        }
    }
    s0 = warp_sum(s0);
    if (!lane) y[row0] = s0;
    if (has1) {
        s1 = warp_sum(s1);
        if (!lane) y[row0 + 1] = s1;
    }
}

__global__ void __launch_bounds__(128)
mv_ptq1_0_baseline(const uint8_t* __restrict__ w, const float* __restrict__ x,
                   float* __restrict__ y, int n, int rows, size_t stride) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp) * 2;
    if (row0 >= rows) return;
    const bool has1 = (row0 + 1) < rows;
    const uint8_t* wp0 = w + size_t(row0) * stride;
    const uint8_t* wp1 = has1 ? (wp0 + stride) : wp0;
    const int nb = n / 128;
    float s0 = 0.f, s1 = 0.f;
    for (int b = 0; b < nb; ++b) {
        const float4 xv = __ldg(reinterpret_cast<const float4*>(x + b * 128 + lane * 4));
        const uint8_t* blk0 = wp0 + size_t(b) * 28;
        const int32_t w0 = unpack_ptq1_0_trits4(blk0, lane);
        const float a0 = fmaf(float(int8_t(w0 & 0xFF)), xv.x,
                         fmaf(float(int8_t((w0 >> 8) & 0xFF)), xv.y,
                         fmaf(float(int8_t((w0 >> 16) & 0xFF)), xv.z,
                              float(int8_t((w0 >> 24) & 0xFF)) * xv.w)));
        s0 = fmaf(h16(blk0 + 26), a0, s0);
        if (has1) {
            const uint8_t* blk1 = wp1 + size_t(b) * 28;
            const int32_t w1 = unpack_ptq1_0_trits4(blk1, lane);
            const float a1 = fmaf(float(int8_t(w1 & 0xFF)), xv.x,
                             fmaf(float(int8_t((w1 >> 8) & 0xFF)), xv.y,
                             fmaf(float(int8_t((w1 >> 16) & 0xFF)), xv.z,
                                  float(int8_t((w1 >> 24) & 0xFF)) * xv.w)));
            s1 = fmaf(h16(blk1 + 26), a1, s1);
        }
    }
    s0 = warp_sum(s0); if (!lane) y[row0] = s0;
    if (has1) { s1 = warp_sum(s1); if (!lane) y[row0 + 1] = s1; }
}

// Phase 1: Shared-X Multi-Row FP32 PQ2_0 GEMV
template <int ROWS_PER_WARP, int WARPS, int USE_SMEM>
__global__ void __launch_bounds__(WARPS * 32)
mv_pq2_0_rh_opt(const uint8_t* __restrict__ w, const float* __restrict__ x,
                float* __restrict__ y, int n, int rows, size_t stride) {
    extern __shared__ float sx[];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_base = (blockIdx.x * WARPS + warp) * ROWS_PER_WARP;

    if constexpr (USE_SMEM == 1) {
        const int n4 = n >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        float4* sx4 = reinterpret_cast<float4*>(sx);
        for (int i = tid; i < n4; i += WARPS * 32) sx4[i] = __ldg(x4 + i);
        __syncthreads();
    }
    if (row_base >= rows) return;

    const uint8_t* wp[ROWS_PER_WARP];
    float acc[ROWS_PER_WARP];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const int rr = row_base + r;
        wp[r] = (rr < rows) ? (w + size_t(rr) * stride) : w;
        acc[r] = 0.0f;
    }

    const int nb = n / 128;
    const float4* x_src4 = reinterpret_cast<const float4*>(USE_SMEM ? sx : x);
    for (int b = 0; b < nb; ++b) {
        const float4 xv = USE_SMEM ? x_src4[b * 32 + lane] : __ldg(x_src4 + b * 32 + lane);
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            const uint8_t* blk = wp[r] + size_t(b) * 34;
            const float d = h16(blk);
            const uint8_t qb = __ldg(blk + 2 + lane);
            const float a = fmaf(float(int(qb & 3) - 1), xv.x,
                            fmaf(float(int((qb >> 2) & 3) - 1), xv.y,
                            fmaf(float(int((qb >> 4) & 3) - 1), xv.z,
                                 float(int((qb >> 6) & 3) - 1) * xv.w)));
            acc[r] = fmaf(d, a, acc[r]);
        }
    }
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const float s = warp_sum_xor(acc[r]);
        const int rr = row_base + r;
        if (!lane && rr < rows) y[rr] = s;
    }
}

// Phase 2: llama.cpp-style __dp4a + BlockQ8_1 + Stream-K SM-wave-balanced ternary GEMV
template <bool IS_PTQ1, int ROWS_PER_WARP, int WARPS>
__global__ void __launch_bounds__(WARPS * 32)
mv_ternary_dp4a_rh_opt(const uint8_t* __restrict__ w, const BlockQ8_1* __restrict__ x_q8,
                       float* __restrict__ y, int n, int rows, size_t stride) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sub_q8 = lane >> 3;
    const int g = lane & 7;
    const int nb = n / 128;
    constexpr size_t kBlkBytes = IS_PTQ1 ? 28u : 34u;
    const int rpb = WARPS * ROWS_PER_WARP;
    const int total_tiles = (rows + rpb - 1) / rpb;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int row_base = (tile * WARPS + warp) * ROWS_PER_WARP;
        if (row_base >= rows) continue;
        const uint8_t* wp[ROWS_PER_WARP];
        float acc[ROWS_PER_WARP];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            const int rr = row_base + r;
            wp[r] = (rr < rows) ? (w + size_t(rr) * stride) : w;
            acc[r] = 0.0f;
        }
        for (int b = 0; b < nb; ++b) {
            const BlockQ8_1& xb = x_q8[b * 4 + sub_q8];
            const int32_t x4 = __ldg(&xb.qs[g]);
            const float xd = __ldg(&xb.d);
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                const uint8_t* blk = wp[r] + size_t(b) * kBlkBytes;
                const int32_t w4 = IS_PTQ1 ? unpack_ptq1_0_trits4(blk, lane)
                                           : unpack_pq2_0_trits4(__ldg(blk + 2 + lane));
                const float wd = IS_PTQ1 ? h16(blk + 26) : h16(blk);
                const int32_t dp = __dp4a(w4, x4, 0);
                acc[r] = fmaf(wd * xd, float(dp), acc[r]);
            }
        }
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            const float s = warp_sum_xor(acc[r]);
            const int rr = row_base + r;
            if (lane == 0 && rr < rows) y[rr] = s;
        }
    }
}

// ============================================================================
// 2. Fused Residual-Add + RMSNorm + Q8_1 Quantize (1 kernel vs 2 kernels)
// ============================================================================

__device__ __forceinline__ void quantize_warp_q8_1(float xv, BlockQ8_1* dst, int lane) {
    float amax = fabsf(xv);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = __float2int_rn(xv * inv_d);
    int qsum = q;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
    const int b1 = __shfl_down_sync(0xffffffffu, q, 1) & 0xFF;
    const int b2 = __shfl_down_sync(0xffffffffu, q, 2) & 0xFF;
    const int b3 = __shfl_down_sync(0xffffffffu, q, 3) & 0xFF;
    if ((lane & 3) == 0) {
        dst->qs[lane >> 2] = (q & 0xFF) | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    if (lane == 0) {
        dst->d = d;
        dst->s = d * float(qsum);
    }
}

__global__ void __launch_bounds__(256)
quantize_q8_1_bench(const float* __restrict__ x, BlockQ8_1* __restrict__ y, int n) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, blk = blockIdx.x * 8 + warp;
    if (blk * 32 >= n) return;
    quantize_warp_q8_1(__ldg(x + blk * 32 + lane), y + blk, lane);
}

__global__ void add_baseline(float* x, const float* y, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) x[i] += y[i];
}

__global__ void __launch_bounds__(256)
rms_quantize_q8_1_baseline(const float* x, const float* w, float* out_f32,
                           BlockQ8_1* out_q8, int n, float eps) {
    __shared__ float sums[8];
    float v = 0.0f;
    for (int i = threadIdx.x; i < n; i += 256) { const float xi = x[i]; v += xi * xi; }
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) sums[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) s += sums[i];
    const float r = rsqrtf(s / float(n) + eps);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = n >> 5;
    for (int blk = warp; blk < nb; blk += 8) {
        const int idx = blk * 32 + lane;
        const float yv = x[idx] * r * w[idx];
        out_f32[idx] = yv;
        quantize_warp_q8_1(yv, out_q8 + blk, lane);
    }
}

template <int BLOCK_SIZE, int USE_VEC4>
__global__ void __launch_bounds__(BLOCK_SIZE)
fused_add_rms_q8_1_rh_opt(float* __restrict__ x, const float* __restrict__ y,
                          const float* __restrict__ w, float* __restrict__ out_f32,
                          BlockQ8_1* __restrict__ out_q8, int n, float eps) {
    constexpr int WARPS = BLOCK_SIZE / 32;
    extern __shared__ float sx[];
    __shared__ float sums[WARPS];

    float v = 0.0f;
    if constexpr (USE_VEC4 == 1) {
        const int n4 = n >> 2;
        float4* x4 = reinterpret_cast<float4*>(x);
        const float4* y4 = reinterpret_cast<const float4*>(y);
        float4* sx4 = reinterpret_cast<float4*>(sx);
        for (int i = threadIdx.x; i < n4; i += BLOCK_SIZE) {
            float4 xv = x4[i];
            const float4 yv = __ldg(y4 + i);
            xv.x += yv.x; xv.y += yv.y; xv.z += yv.z; xv.w += yv.w;
            x4[i] = xv;
            sx4[i] = xv;
            v = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, v))));
        }
    } else {
        for (int i = threadIdx.x; i < n; i += BLOCK_SIZE) {
            const float xv = x[i] + __ldg(y + i);
            x[i] = xv;
            sx[i] = xv;
            v = fmaf(xv, xv, v);
        }
    }
    v = warp_sum_xor(v);
    if ((threadIdx.x & 31) == 0) sums[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0.0f;
    #pragma unroll
    for (int i = 0; i < WARPS; ++i) s += sums[i];
    const float r = rsqrtf(s / float(n) + eps);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = n >> 5;
    for (int blk = warp; blk < nb; blk += WARPS) {
        const int idx = blk * 32 + lane;
        const float yv = sx[idx] * r * __ldg(w + idx);
        out_f32[idx] = yv;
        quantize_warp_q8_1(yv, out_q8 + blk, lane);
    }
}

// ============================================================================
// 3. GQA Decode Attention (24 Q heads, 4 KV heads, D=256)
// ============================================================================

__global__ void attend_gqa_baseline(const float* __restrict__ q, const half* __restrict__ kc,
                                    const half* __restrict__ vc, const float* __restrict__ gate,
                                    float* __restrict__ out, int pos, int ctx, int q_heads,
                                    int heads_per_kv) {
    __shared__ float warp_sum_s[6][8], s_val[6];
    const int kh = blockIdx.x, i = threadIdx.x, lane = i & 31, warp = i >> 5;
    const int H = heads_per_kv;
    float qv[6], mx[6], sm[6], acc[6];
    for (int h = 0; h < H; ++h) {
        const size_t off = size_t(kh * H + h) * 256 + i;
        qv[h] = q[off]; mx[h] = -INFINITY; sm[h] = 0.f; acc[h] = 0.f;
    }
    for (int p = 0; p <= pos; ++p) {
        const float kv = __half2float(kc[(size_t(kh) * ctx + p) * 256 + i]);
        const float vv = __half2float(vc[(size_t(kh) * ctx + p) * 256 + i]);
        for (int h = 0; h < H; ++h) {
            float a = qv[h] * kv;
            for (int d = 16; d; d >>= 1) a += __shfl_down_sync(0xffffffffu, a, d);
            if (!lane) warp_sum_s[h][warp] = a;
        }
        __syncthreads();
        for (int h = 0; h < H; ++h) {
            if (!warp) {
                float a = 0.f;
                for (int w = 0; w < 8; ++w) a += warp_sum_s[h][w];
                s_val[h] = a / 16.f;
            }
            __syncthreads();
            float m_new = fmaxf(mx[h], s_val[h]);
            float alpha = expf(mx[h] - m_new), pw = expf(s_val[h] - m_new);
            mx[h] = m_new; sm[h] = sm[h] * alpha + pw;
            acc[h] = fmaf(pw, vv, acc[h] * alpha);
            __syncthreads();
        }
    }
    for (int h = 0; h < H; ++h) {
        const size_t off = size_t(kh * H + h) * 256 + i;
        out[off] = (acc[h] / sm[h]) / (1.f + expf(-gate[off]));
    }
}

template <int USE_EXP2>
__global__ void __launch_bounds__(256)
attend_gqa_split_rh_opt(const float* __restrict__ q, const half* __restrict__ kc,
                        const half* __restrict__ vc, float* __restrict__ part_acc,
                        float* __restrict__ part_ml, int pos, int ctx, int n_splits) {
    constexpr int H = 6;
    __shared__ float warp_sum_s[H][8], s_val[H];
    const int kh = blockIdx.x, sp = blockIdx.y;
    const int i = threadIdx.x, lane = i & 31, warp = i >> 5;
    const int total = pos + 1;
    const int chunk = (total + n_splits - 1) / n_splits;
    const int p0 = sp * chunk;
    const int p1 = min(total, p0 + chunk);

    float qv[H], mx[H], sm[H], acc[H];
    #pragma unroll
    for (int h = 0; h < H; ++h) {
        qv[h] = __ldg(q + size_t(kh * H + h) * 256 + i);
        mx[h] = -INFINITY; sm[h] = 0.f; acc[h] = 0.f;
    }
    const half* k_base = kc + size_t(kh) * ctx * 256;
    const half* v_base = vc + size_t(kh) * ctx * 256;
    constexpr float kScaleL2 = 1.4426950408889634f / 16.f;

    for (int p = p0; p < p1; ++p) {
        const float kv = __half2float(__ldg(k_base + size_t(p) * 256 + i));
        const float vv = __half2float(__ldg(v_base + size_t(p) * 256 + i));
        #pragma unroll
        for (int h = 0; h < H; ++h) {
            float a = warp_sum_xor(qv[h] * kv);
            if (!lane) warp_sum_s[h][warp] = a;
        }
        __syncthreads();
        if (!warp) {
            #pragma unroll
            for (int h = 0; h < H; ++h) {
                float a = 0.f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) a += warp_sum_s[h][w];
                s_val[h] = USE_EXP2 ? (a * kScaleL2) : (a * (1.f / 16.f));
            }
        }
        __syncthreads();
        #pragma unroll
        for (int h = 0; h < H; ++h) {
            const float sv = s_val[h];
            if constexpr (USE_EXP2 == 1) {
                if (sv > mx[h]) {
                    const float alpha = (sm[h] > 0.f) ? exp2f(mx[h] - sv) : 0.f;
                    mx[h] = sv; sm[h] = fmaf(sm[h], alpha, 1.f);
                    acc[h] = fmaf(acc[h], alpha, vv);
                } else {
                    const float pw = exp2f(sv - mx[h]);
                    sm[h] += pw; acc[h] = fmaf(pw, vv, acc[h]);
                }
            } else {
                const float m_new = fmaxf(mx[h], sv);
                const float alpha = (sm[h] > 0.f) ? expf(mx[h] - m_new) : 0.f;
                const float pw = expf(sv - m_new);
                mx[h] = m_new; sm[h] = fmaf(sm[h], alpha, pw);
                acc[h] = fmaf(pw, vv, acc[h] * alpha);
            }
        }
    }
    #pragma unroll
    for (int h = 0; h < H; ++h) {
        const int qh = kh * H + h;
        const size_t slot = size_t(qh) * n_splits + sp;
        part_acc[slot * 256 + i] = acc[h];
        if (i == 0) { part_ml[slot * 2 + 0] = mx[h]; part_ml[slot * 2 + 1] = sm[h]; }
    }
}

template <int USE_EXP2>
__global__ void __launch_bounds__(256)
attend_gqa_merge_rh_opt(const float* __restrict__ part_acc, const float* __restrict__ part_ml,
                        const float* __restrict__ gate, float* __restrict__ out, int n_splits) {
    const int qh = blockIdx.x, i = threadIdx.x;
    float mx = -INFINITY;
    for (int sp = 0; sp < n_splits; ++sp) {
        const float m = part_ml[(size_t(qh) * n_splits + sp) * 2 + 0];
        if (m > mx) mx = m;
    }
    float sm = 0.f, acc = 0.f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const size_t slot = size_t(qh) * n_splits + sp;
        const float m = part_ml[slot * 2 + 0], l = part_ml[slot * 2 + 1];
        if (l > 0.f) {
            const float w = USE_EXP2 ? exp2f(m - mx) : expf(m - mx);
            sm = fmaf(w, l, sm);
            acc = fmaf(w, part_acc[slot * 256 + i], acc);
        }
    }
    const size_t off = size_t(qh) * 256 + i;
    out[off] = (acc / sm) / (1.f + __expf(-gate[off]));
}

// Host scalar reference for PTQ1_0 single-row parity check
static float host_ptq1_0_elem(const uint8_t* p, int i) {
    p += size_t(i / 128) * 28;
    i %= 128;
    static constexpr uint8_t kPow3[5] = {1u, 3u, 9u, 27u, 81u};
    uint8_t bv = 0; int n = 0;
    if (i < 80) { bv = p[i & 15]; n = i >> 4; }
    else if (i < 120) { const int j = i - 80; bv = p[16 + (j & 7)]; n = j >> 3; }
    else { const int j = i - 120; bv = p[24 + (j & 1)]; n = j >> 1; }
    const int trit = int((unsigned(uint8_t(bv * kPow3[n])) * 3u) >> 8) - 1;
    const uint16_t u = uint16_t(p[26]) | (uint16_t(p[27]) << 8);
    return __half2float(__ushort_as_half(u)) * float(trit);
}

template <typename Fn>
static double time_us(Fn&& fn, int warmup, int iters, cudaStream_t s) {
    for (int i = 0; i < warmup; ++i) fn();
    CK(cudaStreamSynchronize(s));
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    std::vector<float> samples;
    samples.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        CK(cudaEventRecord(a, s));
        fn();
        CK(cudaEventRecord(b, s));
        CK(cudaEventSynchronize(b));
        float ms = 0.f;
        CK(cudaEventElapsedTime(&ms, a, b));
        samples.push_back(ms * 1000.0f);
    }
    CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
    std::sort(samples.begin(), samples.end());
    return static_cast<double>(samples[samples.size() / 2]);
}

int main(int argc, char** argv) {
    int device = 0, iters = 25, ctx_len = 2048;
    int pq2_rows = 4, pq2_warps = 4, pq2_smem = 1;
    int stream_k_waves = 4;
    int rms_bs = 256, rms_vec4 = 1;
    int attn_splits = 4, attn_exp2 = 1;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next_int = [&]() { return (i + 1 < argc) ? std::atoi(argv[++i]) : 0; };
        if (arg == "--device") device = next_int();
        else if (arg == "--iters") iters = next_int();
        else if (arg == "--pq2-rows") pq2_rows = next_int();
        else if (arg == "--pq2-warps") pq2_warps = next_int();
        else if (arg == "--pq2-smem") pq2_smem = next_int();
        else if (arg == "--stream-k-waves") stream_k_waves = next_int();
        else if (arg == "--rms-bs") rms_bs = next_int();
        else if (arg == "--rms-vec4") rms_vec4 = next_int();
        else if (arg == "--attn-splits") attn_splits = next_int();
        else if (arg == "--attn-exp2") attn_exp2 = next_int();
        else if (arg == "--ctx") ctx_len = next_int();
    }

    CK(cudaSetDevice(device));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, device));
    cudaStream_t stream;
    CK(cudaStreamCreate(&stream));

    const int N = 5120, ROWS = 17408;
    const size_t STRIDE_PQ2 = size_t(N / 128) * 34;
    const size_t STRIDE_PTQ1 = size_t(N / 128) * 28;
    std::vector<uint8_t> h_wpq2(size_t(ROWS) * STRIDE_PQ2);
    std::vector<uint8_t> h_wptq1(size_t(ROWS) * STRIDE_PTQ1);
    std::vector<float> h_x(N);
    for (int i = 0; i < N; ++i) h_x[i] = 0.05f * std::sin(float(i) * 0.13f);

    for (int r = 0; r < ROWS; ++r) {
        for (int b = 0; b < N / 128; ++b) {
            half d = __float2half(0.02f + 0.01f * float((r + b) & 7));
            uint16_t u = __half_as_ushort(d);
            uint8_t* p2 = h_wpq2.data() + size_t(r) * STRIDE_PQ2 + size_t(b) * 34;
            p2[0] = uint8_t(u & 0xFF); p2[1] = uint8_t(u >> 8);
            for (int k = 0; k < 32; ++k) {
                uint8_t c0 = uint8_t((r + b + k) % 3), c1 = uint8_t((r + b + k + 1) % 3);
                uint8_t c2 = uint8_t((r + b + k + 2) % 3), c3 = uint8_t((r + k) % 3);
                p2[2 + k] = uint8_t(c0 | (c1 << 2) | (c2 << 4) | (c3 << 6));
            }
            uint8_t* p1 = h_wptq1.data() + size_t(r) * STRIDE_PTQ1 + size_t(b) * 28;
            for (int k = 0; k < 26; ++k) p1[k] = uint8_t((r * 13 + b * 7 + k * 29) & 0xFF);
            p1[26] = uint8_t(u & 0xFF); p1[27] = uint8_t(u >> 8);
        }
    }

    uint8_t *d_wpq2 = nullptr, *d_wptq1 = nullptr;
    float *d_x = nullptr, *d_y0 = nullptr, *d_y1 = nullptr, *d_y2 = nullptr, *d_ptq0 = nullptr, *d_ptq2 = nullptr;
    BlockQ8_1* d_xq8 = nullptr;
    CK(cudaMalloc(&d_wpq2, h_wpq2.size()));
    CK(cudaMalloc(&d_wptq1, h_wptq1.size()));
    CK(cudaMalloc(&d_x, size_t(N) * 4));
    CK(cudaMalloc(&d_xq8, size_t(N / 32) * sizeof(BlockQ8_1)));
    CK(cudaMalloc(&d_y0, size_t(ROWS) * 4));
    CK(cudaMalloc(&d_y1, size_t(ROWS) * 4));
    CK(cudaMalloc(&d_y2, size_t(ROWS) * 4));
    CK(cudaMalloc(&d_ptq0, size_t(ROWS) * 4));
    CK(cudaMalloc(&d_ptq2, size_t(ROWS) * 4));
    CK(cudaMemcpy(d_wpq2, h_wpq2.data(), h_wpq2.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wptq1, h_wptq1.data(), h_wptq1.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_x, h_x.data(), size_t(N) * 4, cudaMemcpyHostToDevice));
    quantize_q8_1_bench<<<((N / 32) + 7) / 8, 256, 0, stream>>>(d_x, d_xq8, N);
    CK(cudaStreamSynchronize(stream));

    auto run_pq2_base = [&]() {
        mv_pq2_0_baseline<<<(ROWS + 7) / 8, 128, 0, stream>>>(d_wpq2, d_x, d_y0, N, ROWS, STRIDE_PQ2);
    };
    auto run_pq2_p1 = [&]() {
        const size_t smem = pq2_smem ? size_t(N) * 4 : 0;
        const int rpb = pq2_warps * pq2_rows;
        const int blocks = (ROWS + rpb - 1) / rpb;
        if (pq2_rows == 2 && pq2_warps == 4 && pq2_smem == 0) mv_pq2_0_rh_opt<2, 4, 0><<<blocks, 128, smem, stream>>>(d_wpq2, d_x, d_y1, N, ROWS, STRIDE_PQ2);
        else if (pq2_rows == 2 && pq2_warps == 4 && pq2_smem == 1) mv_pq2_0_rh_opt<2, 4, 1><<<blocks, 128, smem, stream>>>(d_wpq2, d_x, d_y1, N, ROWS, STRIDE_PQ2);
        else if (pq2_rows == 4 && pq2_warps == 4 && pq2_smem == 0) mv_pq2_0_rh_opt<4, 4, 0><<<blocks, 128, smem, stream>>>(d_wpq2, d_x, d_y1, N, ROWS, STRIDE_PQ2);
        else if (pq2_rows == 4 && pq2_warps == 4 && pq2_smem == 1) mv_pq2_0_rh_opt<4, 4, 1><<<blocks, 128, smem, stream>>>(d_wpq2, d_x, d_y1, N, ROWS, STRIDE_PQ2);
        else if (pq2_rows == 4 && pq2_warps == 8 && pq2_smem == 0) mv_pq2_0_rh_opt<4, 8, 0><<<blocks, 256, smem, stream>>>(d_wpq2, d_x, d_y1, N, ROWS, STRIDE_PQ2);
        else mv_pq2_0_rh_opt<4, 8, 1><<<blocks, 256, smem, stream>>>(d_wpq2, d_x, d_y1, N, ROWS, STRIDE_PQ2);
    };
    auto launch_dp4a = [&](bool is_ptq1, const uint8_t* w, float* y, size_t stride) {
        const int rpb = pq2_warps * pq2_rows;
        const int total_tiles = (ROWS + rpb - 1) / rpb;
        const int grid = (stream_k_waves > 0) ? std::min(total_tiles, prop.multiProcessorCount * stream_k_waves) : total_tiles;
        if (is_ptq1) {
            if (pq2_rows == 2 && pq2_warps == 4) mv_ternary_dp4a_rh_opt<true, 2, 4><<<grid, 128, 0, stream>>>(w, d_xq8, y, N, ROWS, stride);
            else if (pq2_rows == 4 && pq2_warps == 4) mv_ternary_dp4a_rh_opt<true, 4, 4><<<grid, 128, 0, stream>>>(w, d_xq8, y, N, ROWS, stride);
            else if (pq2_rows == 2 && pq2_warps == 8) mv_ternary_dp4a_rh_opt<true, 2, 8><<<grid, 256, 0, stream>>>(w, d_xq8, y, N, ROWS, stride);
            else mv_ternary_dp4a_rh_opt<true, 4, 8><<<grid, 256, 0, stream>>>(w, d_xq8, y, N, ROWS, stride);
        } else {
            if (pq2_rows == 2 && pq2_warps == 4) mv_ternary_dp4a_rh_opt<false, 2, 4><<<grid, 128, 0, stream>>>(w, d_xq8, y, N, ROWS, stride);
            else if (pq2_rows == 4 && pq2_warps == 4) mv_ternary_dp4a_rh_opt<false, 4, 4><<<grid, 128, 0, stream>>>(w, d_xq8, y, N, ROWS, stride);
            else if (pq2_rows == 2 && pq2_warps == 8) mv_ternary_dp4a_rh_opt<false, 2, 8><<<grid, 256, 0, stream>>>(w, d_xq8, y, N, ROWS, stride);
            else mv_ternary_dp4a_rh_opt<false, 4, 8><<<grid, 256, 0, stream>>>(w, d_xq8, y, N, ROWS, stride);
        }
    };
    auto run_pq2_p2 = [&]() { launch_dp4a(false, d_wpq2, d_y2, STRIDE_PQ2); };
    auto run_ptq1_base = [&]() {
        mv_ptq1_0_baseline<<<(ROWS + 7) / 8, 128, 0, stream>>>(d_wptq1, d_x, d_ptq0, N, ROWS, STRIDE_PTQ1);
    };
    auto run_ptq1_p2 = [&]() { launch_dp4a(true, d_wptq1, d_ptq2, STRIDE_PTQ1); };

    const double pq2_base_us = time_us(run_pq2_base, 5, iters, stream);
    const double pq2_p1_us   = time_us(run_pq2_p1, 5, iters, stream);
    const double pq2_p2_us   = time_us(run_pq2_p2, 5, iters, stream);
    const double ptq1_base_us = time_us(run_ptq1_base, 5, iters, stream);
    const double ptq1_p2_us   = time_us(run_ptq1_p2, 5, iters, stream);

    std::vector<float> hy0(ROWS), hy1(ROWS), hy2(ROWS), hp0(ROWS), hp2(ROWS);
    CK(cudaMemcpy(hy0.data(), d_y0, size_t(ROWS) * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hy1.data(), d_y1, size_t(ROWS) * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hy2.data(), d_y2, size_t(ROWS) * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hp0.data(), d_ptq0, size_t(ROWS) * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hp2.data(), d_ptq2, size_t(ROWS) * 4, cudaMemcpyDeviceToHost));

    float pq2_err = 0.f, pq2_dp4a_err = 0.f, ptq1_scalar_err = 0.f, ptq1_dp4a_err = 0.f;
    for (int i = 0; i < ROWS; ++i) {
        pq2_err = std::max(pq2_err, std::fabs(hy0[i] - hy1[i]));
        pq2_dp4a_err = std::max(pq2_dp4a_err, std::fabs(hy0[i] - hy2[i]));
        ptq1_dp4a_err = std::max(ptq1_dp4a_err, std::fabs(hp0[i] - hp2[i]));
    }
    // Host scalar reference parity check for first 64 rows of PTQ1_0
    for (int r = 0; r < 64; ++r) {
        double acc = 0.0;
        const uint8_t* rp = h_wptq1.data() + size_t(r) * STRIDE_PTQ1;
        for (int i = 0; i < N; ++i) acc += double(host_ptq1_0_elem(rp, i)) * double(h_x[i]);
        ptq1_scalar_err = std::max(ptq1_scalar_err, std::fabs(float(acc) - hp0[r]));
    }

    // ---- 2. Fused Add + RMSNorm + Q8_1 ----
    float *d_rx0 = nullptr, *d_rx1 = nullptr, *d_ry = nullptr, *d_rw = nullptr, *d_rf0 = nullptr, *d_rf1 = nullptr;
    BlockQ8_1 *d_rq0 = nullptr, *d_rq1 = nullptr;
    std::vector<float> h_ry(N), h_rw(N);
    for (int i = 0; i < N; ++i) { h_ry[i] = 0.03f * std::cos(float(i) * 0.07f); h_rw[i] = 1.0f + 0.01f * float(i & 15); }
    CK(cudaMalloc(&d_rx0, size_t(N) * 4)); CK(cudaMalloc(&d_rx1, size_t(N) * 4));
    CK(cudaMalloc(&d_ry, size_t(N) * 4));  CK(cudaMalloc(&d_rw, size_t(N) * 4));
    CK(cudaMalloc(&d_rf0, size_t(N) * 4)); CK(cudaMalloc(&d_rf1, size_t(N) * 4));
    CK(cudaMalloc(&d_rq0, size_t(N / 32) * sizeof(BlockQ8_1)));
    CK(cudaMalloc(&d_rq1, size_t(N / 32) * sizeof(BlockQ8_1)));
    CK(cudaMemcpy(d_ry, h_ry.data(), size_t(N) * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_rw, h_rw.data(), size_t(N) * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_rx0, h_x.data(), size_t(N) * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_rx1, h_x.data(), size_t(N) * 4, cudaMemcpyHostToDevice));
    add_baseline<<<(N + 255) / 256, 256, 0, stream>>>(d_rx0, d_ry, N);
    rms_quantize_q8_1_baseline<<<1, 256, 0, stream>>>(d_rx0, d_rw, d_rf0, d_rq0, N, 1e-6f);
    auto run_rms_opt = [&]() {
        if (rms_bs == 128) fused_add_rms_q8_1_rh_opt<128, 1><<<1, 128, size_t(N) * 4, stream>>>(d_rx1, d_ry, d_rw, d_rf1, d_rq1, N, 1e-6f);
        else if (rms_bs == 512) fused_add_rms_q8_1_rh_opt<512, 1><<<1, 512, size_t(N) * 4, stream>>>(d_rx1, d_ry, d_rw, d_rf1, d_rq1, N, 1e-6f);
        else if (rms_vec4 == 0) fused_add_rms_q8_1_rh_opt<256, 0><<<1, 256, size_t(N) * 4, stream>>>(d_rx1, d_ry, d_rw, d_rf1, d_rq1, N, 1e-6f);
        else fused_add_rms_q8_1_rh_opt<256, 1><<<1, 256, size_t(N) * 4, stream>>>(d_rx1, d_ry, d_rw, d_rf1, d_rq1, N, 1e-6f);
    };
    run_rms_opt();
    CK(cudaStreamSynchronize(stream));
    std::vector<float> hrf0(N), hrf1(N);
    CK(cudaMemcpy(hrf0.data(), d_rf0, size_t(N) * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hrf1.data(), d_rf1, size_t(N) * 4, cudaMemcpyDeviceToHost));
    float rms_err = 0.f;
    for (int i = 0; i < N; ++i) rms_err = std::max(rms_err, std::fabs(hrf0[i] - hrf1[i]));

    auto run_rms_base = [&]() {
        add_baseline<<<(N + 255) / 256, 256, 0, stream>>>(d_rx0, d_ry, N);
        rms_quantize_q8_1_baseline<<<1, 256, 0, stream>>>(d_rx0, d_rw, d_rf0, d_rq0, N, 1e-6f);
    };
    const double rms_base_us = time_us(run_rms_base, 10, iters * 4, stream);
    const double rms_opt_us  = time_us(run_rms_opt, 10, iters * 4, stream);

    // ---- 3. GQA Decode Attention ----
    const int QH = 24, KVH = 4, D = 256, POS = ctx_len - 1;
    std::vector<float> h_q(QH * D), h_g(QH * D);
    std::vector<half> h_kc(size_t(KVH) * ctx_len * D), h_vc(size_t(KVH) * ctx_len * D);
    for (int i = 0; i < QH * D; ++i) { h_q[i] = 0.1f * std::sin(float(i) * 0.05f); h_g[i] = 0.2f * std::cos(float(i) * 0.03f); }
    for (size_t i = 0; i < h_kc.size(); ++i) {
        h_kc[i] = __float2half(0.1f * std::sin(float(i % 1024) * 0.07f));
        h_vc[i] = __float2half(0.1f * std::cos(float(i % 1024) * 0.09f));
    }
    float *d_q = nullptr, *d_g = nullptr, *d_ao0 = nullptr, *d_ao1 = nullptr, *d_pa = nullptr, *d_pml = nullptr;
    half *d_kc = nullptr, *d_vc = nullptr;
    CK(cudaMalloc(&d_q, h_q.size() * 4)); CK(cudaMalloc(&d_g, h_g.size() * 4));
    CK(cudaMalloc(&d_ao0, h_q.size() * 4)); CK(cudaMalloc(&d_ao1, h_q.size() * 4));
    CK(cudaMalloc(&d_kc, h_kc.size() * sizeof(half))); CK(cudaMalloc(&d_vc, h_vc.size() * sizeof(half)));
    CK(cudaMalloc(&d_pa, size_t(QH) * attn_splits * D * 4)); CK(cudaMalloc(&d_pml, size_t(QH) * attn_splits * 2 * 4));
    CK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_g, h_g.data(), h_g.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_kc, h_kc.data(), h_kc.size() * sizeof(half), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_vc, h_vc.data(), h_vc.size() * sizeof(half), cudaMemcpyHostToDevice));

    auto run_attn_base = [&]() { attend_gqa_baseline<<<KVH, 256, 0, stream>>>(d_q, d_kc, d_vc, d_g, d_ao0, POS, ctx_len, QH, 6); };
    auto run_attn_opt = [&]() {
        dim3 grid(KVH, attn_splits);
        if (attn_exp2) {
            attend_gqa_split_rh_opt<1><<<grid, 256, 0, stream>>>(d_q, d_kc, d_vc, d_pa, d_pml, POS, ctx_len, attn_splits);
            attend_gqa_merge_rh_opt<1><<<QH, 256, 0, stream>>>(d_pa, d_pml, d_g, d_ao1, attn_splits);
        } else {
            attend_gqa_split_rh_opt<0><<<grid, 256, 0, stream>>>(d_q, d_kc, d_vc, d_pa, d_pml, POS, ctx_len, attn_splits);
            attend_gqa_merge_rh_opt<0><<<QH, 256, 0, stream>>>(d_pa, d_pml, d_g, d_ao1, attn_splits);
        }
    };
    const double attn_base_us = time_us(run_attn_base, 5, iters, stream);
    const double attn_opt_us  = time_us(run_attn_opt, 5, iters, stream);
    std::vector<float> hao0(QH * D), hao1(QH * D);
    CK(cudaMemcpy(hao0.data(), d_ao0, hao0.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hao1.data(), d_ao1, hao1.size() * 4, cudaMemcpyDeviceToHost));
    float attn_err = 0.f;
    for (size_t i = 0; i < hao0.size(); ++i) attn_err = std::max(attn_err, std::fabs(hao0[i] - hao1[i]));

    const double base_layer_us = 3.0 * pq2_base_us + 2.0 * rms_base_us + 0.25 * attn_base_us;
    const double p1_layer_us   = 3.0 * pq2_p1_us   + 2.0 * rms_opt_us  + 0.25 * attn_opt_us;
    const double p2_layer_us   = 3.0 * pq2_p2_us   + 2.0 * rms_opt_us  + 0.25 * attn_opt_us;
    const double best_layer_us = std::min(p1_layer_us, p2_layer_us);

    std::printf(
        "{\"device\":%d,\"name\":\"%s\",\"sm\":\"%d.%d\",\"sms\":%d,"
        "\"pq2_base_us\":%.3f,\"pq2_p1_us\":%.3f,\"pq2_p2_dp4a_us\":%.3f,"
        "\"pq2_speedup\":%.4f,\"pq2_p2_speedup\":%.4f,\"pq2_err\":%.3e,\"pq2_dp4a_err\":%.3e,"
        "\"ptq1_base_us\":%.3f,\"ptq1_p2_dp4a_us\":%.3f,\"ptq1_p2_speedup\":%.4f,"
        "\"ptq1_scalar_err\":%.3e,\"ptq1_dp4a_err\":%.3e,"
        "\"rms_base_us\":%.3f,\"rms_opt_us\":%.3f,\"rms_speedup\":%.4f,\"rms_err\":%.3e,"
        "\"attn_base_us\":%.3f,\"attn_opt_us\":%.3f,\"attn_speedup\":%.4f,\"attn_err\":%.3e,"
        "\"layer_base_us\":%.3f,\"layer_p1_us\":%.3f,\"layer_p2_us\":%.3f,"
        "\"layer_p1_speedup\":%.4f,\"layer_p2_speedup\":%.4f,\"layer_speedup\":%.4f}\n",
        device, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
        pq2_base_us, pq2_p1_us, pq2_p2_us,
        pq2_base_us / std::max(pq2_p1_us, 1e-6), pq2_base_us / std::max(pq2_p2_us, 1e-6), pq2_err, pq2_dp4a_err,
        ptq1_base_us, ptq1_p2_us, ptq1_base_us / std::max(ptq1_p2_us, 1e-6),
        ptq1_scalar_err, ptq1_dp4a_err,
        rms_base_us, rms_opt_us, rms_base_us / std::max(rms_opt_us, 1e-6), rms_err,
        attn_base_us, attn_opt_us, attn_base_us / std::max(attn_opt_us, 1e-6), attn_err,
        base_layer_us, p1_layer_us, p2_layer_us,
        base_layer_us / std::max(p1_layer_us, 1e-6), base_layer_us / std::max(p2_layer_us, 1e-6),
        base_layer_us / std::max(best_layer_us, 1e-6));

    cudaFree(d_wpq2); cudaFree(d_wptq1); cudaFree(d_x); cudaFree(d_xq8);
    cudaFree(d_y0); cudaFree(d_y1); cudaFree(d_y2); cudaFree(d_ptq0); cudaFree(d_ptq2);
    cudaFree(d_rx0); cudaFree(d_rx1); cudaFree(d_ry); cudaFree(d_rw);
    cudaFree(d_rf0); cudaFree(d_rf1); cudaFree(d_rq0); cudaFree(d_rq1);
    cudaFree(d_q); cudaFree(d_g); cudaFree(d_ao0); cudaFree(d_ao1);
    cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_pa); cudaFree(d_pml);
    cudaStreamDestroy(stream);
    return (pq2_err < 1e-3f && ptq1_scalar_err < 1e-4f && pq2_dp4a_err < 5e-2f && ptq1_dp4a_err < 5e-2f && rms_err < 1e-4f && attn_err < 1e-4f) ? 0 : 1;
}
