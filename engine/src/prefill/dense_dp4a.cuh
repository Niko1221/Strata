// src/prefill/dense_dp4a.cuh - Tiled 64x64x32 __dp4a dense prefill GEMM for non-TC CUDA GPUs (sm_61 / TU116 / TU117).
#pragma once

#if !defined(__HIPCC__)
#include "strata/prefill/dense_dp4a_rule.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::prefill::dense_dp4a {

__global__ void __launch_bounds__(256) quantize_f16_to_q8_dense_kernel(
    const uint16_t* __restrict__ X_f16,
    int8_t*         __restrict__ X_q8,
    float*          __restrict__ X_sc,
    float*          __restrict__ X_sum,
    int64_t total_blocks
) {
    const int64_t blk = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (blk >= total_blocks) return;
    const int lane = threadIdx.x & 31;
    const uint16_t h_raw = X_f16[blk * 32 + lane];
    const float v = __half2float(*reinterpret_cast<const __half*>(&h_raw));
    float amax = fabsf(v);
    float sum_v = v;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax  = fmaxf(amax,  __shfl_xor_sync(0xffffffffu, amax,  off));
        sum_v += __shfl_xor_sync(0xffffffffu, sum_v, off);
    }
    const float sc  = amax > 0.0f ? (amax / 127.0f) : 0.0f;
    const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv);
    q = max(-127, min(127, q));
    X_q8[blk * 32 + lane] = (int8_t)q;
    if (lane == 0) {
        X_sc[blk] = sc;
        X_sum[blk] = sum_v;
    }
}

__device__ __forceinline__ int32_t dp4a_s8(int32_t a, int32_t b, int32_t c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    const int8_t* pa = reinterpret_cast<const int8_t*>(&a);
    const int8_t* pb = reinterpret_cast<const int8_t*>(&b);
    return c + int32_t(pa[0]) * int32_t(pb[0]) + int32_t(pa[1]) * int32_t(pb[1])
             + int32_t(pa[2]) * int32_t(pb[2]) + int32_t(pa[3]) * int32_t(pb[3]);
#endif
}

__device__ __forceinline__ void get_scale_min_k4_dev(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 15) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

template <int GTYPE>
__global__ void __launch_bounds__(256) dense_kquant_dp4a_prefill_kernel(
    const uint8_t* __restrict__ W_blocks,
    const int8_t*  __restrict__ X_q8,
    const float*   __restrict__ X_sc,
    const float*   __restrict__ X_sum,
    float*         __restrict__ Y,
    int64_t T, int64_t N, int64_t K, int64_t ldy, float beta
) {
    const int64_t bn = (int64_t)blockIdx.x * 64;
    const int64_t bm = (int64_t)blockIdx.y * 64;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * 16 + tx;

    const int64_t n_sub = K >> 5;
    const size_t w_row_bytes =
        (GTYPE == 8)  ? (size_t)n_sub * 34u :
        (GTYPE == 12) ? (size_t)(K >> 8) * 144u :
        (GTYPE == 13) ? (size_t)(K >> 8) * 176u :
                        (size_t)(K >> 8) * 210u;

    __shared__ int32_t sX[64][9];
    __shared__ int32_t sW[64][9];
    __shared__ float   sXs[64];
    __shared__ float   sXsum[64];
    __shared__ float   sWs[64];
    __shared__ float   sWm[64];

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[i][j] = 0.0f;

    const int r_load = tid >> 2;
    const int c_load = (tid & 3) << 1;
    const int64_t m_row = bm + r_load;
    const int64_t n_row = bn + r_load;

    for (int64_t sub = 0; sub < n_sub; ++sub) {
        if (m_row < T) {
            const int32_t* xptr = reinterpret_cast<const int32_t*>(X_q8 + (size_t)m_row * (size_t)K + (size_t)(sub << 5));
            sX[r_load][c_load]     = xptr[c_load];
            sX[r_load][c_load + 1] = xptr[c_load + 1];
            if (c_load == 0) {
                sXs[r_load] = X_sc[(size_t)m_row * (size_t)n_sub + (size_t)sub];
                if (GTYPE == 12 || GTYPE == 13)
                    sXsum[r_load] = X_sum[(size_t)m_row * (size_t)n_sub + (size_t)sub];
            }
        } else {
            sX[r_load][c_load]     = 0;
            sX[r_load][c_load + 1] = 0;
            if (c_load == 0) { sXs[r_load] = 0.0f; sXsum[r_load] = 0.0f; }
        }

        if (n_row < N) {
            if constexpr (GTYPE == 8) {
                const uint8_t* blk = W_blocks + (size_t)n_row * w_row_bytes + (size_t)sub * 34u;
                if (c_load == 0) {
                    uint16_t d_raw = *reinterpret_cast<const uint16_t*>(blk);
                    sWs[r_load] = __half2float(*reinterpret_cast<const __half*>(&d_raw));
                }
                const uint16_t* q16 = reinterpret_cast<const uint16_t*>(blk + 2 + c_load * 4);
                sW[r_load][c_load]     = (int32_t)((uint32_t)q16[0] | ((uint32_t)q16[1] << 16));
                sW[r_load][c_load + 1] = (int32_t)((uint32_t)q16[2] | ((uint32_t)q16[3] << 16));
            } else if constexpr (GTYPE == 12 || GTYPE == 13) {
                const int64_t sb = sub >> 3;
                const int ib = (int)(sub & 7);
                const int g = ib >> 1;
                const int is_hi = ib & 1;
                const uint8_t* blk = W_blocks + (size_t)n_row * w_row_bytes + (size_t)sb * (GTYPE == 12 ? 144u : 176u);
                if (c_load == 0) {
                    uint16_t d_raw  = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
                    uint16_t dm_raw = (uint16_t)blk[2] | ((uint16_t)blk[3] << 8);
                    int sc = 0, mn = 0;
                    get_scale_min_k4_dev(ib, blk + 4, sc, mn);
                    sWs[r_load] = __half2float(*reinterpret_cast<const __half*>(&d_raw))  * (float)sc;
                    sWm[r_load] = __half2float(*reinterpret_cast<const __half*>(&dm_raw)) * (float)mn;
                }
                const uint8_t* qs = blk + (GTYPE == 12 ? 16 : 48) + g * 32 + c_load * 4;
                const uint8_t* qh = blk + 16 + c_load * 4;
                uint32_t v0 = 0, v1 = 0;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    uint32_t b0 = is_hi ? (qs[k] >> 4) : (qs[k] & 15u);
                    uint32_t b1 = is_hi ? (qs[k + 4] >> 4) : (qs[k + 4] & 15u);
                    if constexpr (GTYPE == 13) {
                        b0 |= (((uint32_t)qh[k]     >> ib) & 1u) << 4;
                        b1 |= (((uint32_t)qh[k + 4] >> ib) & 1u) << 4;
                    }
                    v0 |= (b0 << (8 * k));
                    v1 |= (b1 << (8 * k));
                }
                sW[r_load][c_load]     = (int32_t)v0;
                sW[r_load][c_load + 1] = (int32_t)v1;
            } else if constexpr (GTYPE == 14) {
                const int64_t sb = sub >> 3;
                const int ib = (int)(sub & 7);
                const int n_half = ib >> 2;
                const int q_part = ib & 3;
                const uint8_t* blk = W_blocks + (size_t)n_row * w_row_bytes + (size_t)sb * 210u;
                if (c_load == 0) {
                    uint16_t d_raw = (uint16_t)blk[208] | ((uint16_t)blk[209] << 8);
                    float d = __half2float(*reinterpret_cast<const __half*>(&d_raw));
                    const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
                    int s_idx = 8 * n_half + 2 * q_part;
                    sWs[r_load] = d * (float)sc[s_idx];
                    sWm[r_load] = d * (float)sc[s_idx + 1];
                }
                const uint8_t* ql = blk + 64 * n_half + ((q_part & 1) ? 32 : 0) + c_load * 4;
                const uint8_t* qh = blk + 128 + 32 * n_half + c_load * 4;
                const int hi_nibble = (q_part >= 2) ? 4 : 0;
                const int qh_shift = 2 * q_part;
                uint32_t v0 = 0, v1 = 0;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int8_t w0 = (int8_t)((((ql[k]     >> hi_nibble) & 15) | (((qh[k]     >> qh_shift) & 3) << 4)) - 32);
                    int8_t w1 = (int8_t)((((ql[k + 4] >> hi_nibble) & 15) | (((qh[k + 4] >> qh_shift) & 3) << 4)) - 32);
                    v0 |= ((uint32_t)(uint8_t)w0) << (8 * k);
                    v1 |= ((uint32_t)(uint8_t)w1) << (8 * k);
                }
                sW[r_load][c_load]     = (int32_t)v0;
                sW[r_load][c_load + 1] = (int32_t)v1;
            }
        } else {
            sW[r_load][c_load]     = 0;
            sW[r_load][c_load + 1] = 0;
            if (c_load == 0) { sWs[r_load] = 0.0f; sWm[r_load] = 0.0f; }
        }
        __syncthreads();

        if constexpr (GTYPE == 14) {
            int32_t iacc0[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
            int32_t iacc1[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
            #pragma unroll
            for (int k4 = 0; k4 < 4; ++k4) {
                int32_t a0 = sX[ty * 4 + 0][k4], a1 = sX[ty * 4 + 1][k4], a2 = sX[ty * 4 + 2][k4], a3 = sX[ty * 4 + 3][k4];
                int32_t b0 = sW[tx * 4 + 0][k4], b1 = sW[tx * 4 + 1][k4], b2 = sW[tx * 4 + 2][k4], b3 = sW[tx * 4 + 3][k4];
                iacc0[0][0] = dp4a_s8(a0, b0, iacc0[0][0]); iacc0[0][1] = dp4a_s8(a0, b1, iacc0[0][1]); iacc0[0][2] = dp4a_s8(a0, b2, iacc0[0][2]); iacc0[0][3] = dp4a_s8(a0, b3, iacc0[0][3]);
                iacc0[1][0] = dp4a_s8(a1, b0, iacc0[1][0]); iacc0[1][1] = dp4a_s8(a1, b1, iacc0[1][1]); iacc0[1][2] = dp4a_s8(a1, b2, iacc0[1][2]); iacc0[1][3] = dp4a_s8(a1, b3, iacc0[1][3]);
                iacc0[2][0] = dp4a_s8(a2, b0, iacc0[2][0]); iacc0[2][1] = dp4a_s8(a2, b1, iacc0[2][1]); iacc0[2][2] = dp4a_s8(a2, b2, iacc0[2][2]); iacc0[2][3] = dp4a_s8(a2, b3, iacc0[2][3]);
                iacc0[3][0] = dp4a_s8(a3, b0, iacc0[3][0]); iacc0[3][1] = dp4a_s8(a3, b1, iacc0[3][1]); iacc0[3][2] = dp4a_s8(a3, b2, iacc0[3][2]); iacc0[3][3] = dp4a_s8(a3, b3, iacc0[3][3]);
            }
            #pragma unroll
            for (int k4 = 4; k4 < 8; ++k4) {
                int32_t a0 = sX[ty * 4 + 0][k4], a1 = sX[ty * 4 + 1][k4], a2 = sX[ty * 4 + 2][k4], a3 = sX[ty * 4 + 3][k4];
                int32_t b0 = sW[tx * 4 + 0][k4], b1 = sW[tx * 4 + 1][k4], b2 = sW[tx * 4 + 2][k4], b3 = sW[tx * 4 + 3][k4];
                iacc1[0][0] = dp4a_s8(a0, b0, iacc1[0][0]); iacc1[0][1] = dp4a_s8(a0, b1, iacc1[0][1]); iacc1[0][2] = dp4a_s8(a0, b2, iacc1[0][2]); iacc1[0][3] = dp4a_s8(a0, b3, iacc1[0][3]);
                iacc1[1][0] = dp4a_s8(a1, b0, iacc1[1][0]); iacc1[1][1] = dp4a_s8(a1, b1, iacc1[1][1]); iacc1[1][2] = dp4a_s8(a1, b2, iacc1[1][2]); iacc1[1][3] = dp4a_s8(a1, b3, iacc1[1][3]);
                iacc1[2][0] = dp4a_s8(a2, b0, iacc1[2][0]); iacc1[2][1] = dp4a_s8(a2, b1, iacc1[2][1]); iacc1[2][2] = dp4a_s8(a2, b2, iacc1[2][2]); iacc1[2][3] = dp4a_s8(a2, b3, iacc1[2][3]);
                iacc1[3][0] = dp4a_s8(a3, b0, iacc1[3][0]); iacc1[3][1] = dp4a_s8(a3, b1, iacc1[3][1]); iacc1[3][2] = dp4a_s8(a3, b2, iacc1[3][2]); iacc1[3][3] = dp4a_s8(a3, b3, iacc1[3][3]);
            }
            const float xs0 = sXs[ty * 4 + 0], xs1 = sXs[ty * 4 + 1], xs2 = sXs[ty * 4 + 2], xs3 = sXs[ty * 4 + 3];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float ws0 = sWs[tx * 4 + j];
                const float ws1 = sWm[tx * 4 + j];
                acc[0][j] += xs0 * ((float)iacc0[0][j] * ws0 + (float)iacc1[0][j] * ws1);
                acc[1][j] += xs1 * ((float)iacc0[1][j] * ws0 + (float)iacc1[1][j] * ws1);
                acc[2][j] += xs2 * ((float)iacc0[2][j] * ws0 + (float)iacc1[2][j] * ws1);
                acc[3][j] += xs3 * ((float)iacc0[3][j] * ws0 + (float)iacc1[3][j] * ws1);
            }
        } else {
            int32_t iacc[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
            #pragma unroll
            for (int k4 = 0; k4 < 8; ++k4) {
                int32_t a0 = sX[ty * 4 + 0][k4], a1 = sX[ty * 4 + 1][k4], a2 = sX[ty * 4 + 2][k4], a3 = sX[ty * 4 + 3][k4];
                int32_t b0 = sW[tx * 4 + 0][k4], b1 = sW[tx * 4 + 1][k4], b2 = sW[tx * 4 + 2][k4], b3 = sW[tx * 4 + 3][k4];
                iacc[0][0] = dp4a_s8(a0, b0, iacc[0][0]); iacc[0][1] = dp4a_s8(a0, b1, iacc[0][1]); iacc[0][2] = dp4a_s8(a0, b2, iacc[0][2]); iacc[0][3] = dp4a_s8(a0, b3, iacc[0][3]);
                iacc[1][0] = dp4a_s8(a1, b0, iacc[1][0]); iacc[1][1] = dp4a_s8(a1, b1, iacc[1][1]); iacc[1][2] = dp4a_s8(a1, b2, iacc[1][2]); iacc[1][3] = dp4a_s8(a1, b3, iacc[1][3]);
                iacc[2][0] = dp4a_s8(a2, b0, iacc[2][0]); iacc[2][1] = dp4a_s8(a2, b1, iacc[2][1]); iacc[2][2] = dp4a_s8(a2, b2, iacc[2][2]); iacc[2][3] = dp4a_s8(a2, b3, iacc[2][3]);
                iacc[3][0] = dp4a_s8(a3, b0, iacc[3][0]); iacc[3][1] = dp4a_s8(a3, b1, iacc[3][1]); iacc[3][2] = dp4a_s8(a3, b2, iacc[3][2]); iacc[3][3] = dp4a_s8(a3, b3, iacc[3][3]);
            }
            const float xs0 = sXs[ty * 4 + 0], xs1 = sXs[ty * 4 + 1], xs2 = sXs[ty * 4 + 2], xs3 = sXs[ty * 4 + 3];
            const float xm0 = (GTYPE == 12 || GTYPE == 13) ? sXsum[ty * 4 + 0] : 0.0f;
            const float xm1 = (GTYPE == 12 || GTYPE == 13) ? sXsum[ty * 4 + 1] : 0.0f;
            const float xm2 = (GTYPE == 12 || GTYPE == 13) ? sXsum[ty * 4 + 2] : 0.0f;
            const float xm3 = (GTYPE == 12 || GTYPE == 13) ? sXsum[ty * 4 + 3] : 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float ws = sWs[tx * 4 + j];
                const float wm = (GTYPE == 12 || GTYPE == 13) ? sWm[tx * 4 + j] : 0.0f;
                acc[0][j] += (float)iacc[0][j] * (xs0 * ws) - xm0 * wm;
                acc[1][j] += (float)iacc[1][j] * (xs1 * ws) - xm1 * wm;
                acc[2][j] += (float)iacc[2][j] * (xs2 * ws) - xm2 * wm;
                acc[3][j] += (float)iacc[3][j] * (xs3 * ws) - xm3 * wm;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int64_t m = bm + ty * 4 + i;
        if (m >= T) continue;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int64_t n = bn + tx * 4 + j;
            if (n >= N) continue;
            const size_t idx = (size_t)m * (size_t)ldy + (size_t)n;
            if (beta == 0.0f) Y[idx] = acc[i][j];
            else Y[idx] = acc[i][j] + beta * Y[idx];
        }
    }
}

// Per-device cached enable check (safe on multi-GPU systems mixing TC and non-TC cards)
inline bool active_on_current_device() {
    static int per_dev[16] = {0}; // 0 = unknown, 1 = on, -1 = off
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    if (per_dev[dev] != 0) return per_dev[dev] == 1;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        per_dev[dev] = -1;
        return false;
    }
    const int env = parse_env(std::getenv("STRATA_PREFILL_DENSE_DP4A"));
    const bool on = enabled(env, prop.major, prop.minor, prop.name);
    per_dev[dev] = on ? 1 : -1;
    if (on) {
        std::fprintf(stderr,
            "strata prefill: dense dp4a ON for CUDA%d (%s, sm_%d%d); STRATA_PREFILL_DENSE_DP4A=0 turns it off\n",
            dev, prop.name, prop.major, prop.minor);
    }
    return on;
}

inline bool try_run(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y,
                    int64_t T, int64_t N, int64_t K, int64_t ldy, float beta, int64_t ldx,
                    void* scratch, int64_t scratch_elems, void* stream) {
    if (!active_on_current_device() || !shape_ok(ggml_type, T, N, K, ldx)) return false;
    const size_t q8_bytes    = (((size_t)T * (size_t)K) + 255u) & ~size_t(255u);
    const size_t sc_bytes    = (((size_t)T * (size_t)(K / 32) * sizeof(float)) + 255u) & ~size_t(255u);
    const size_t sum_bytes   = sc_bytes;
    const size_t avail_bytes = (size_t)scratch_elems * 2u;
    if (q8_bytes + sc_bytes + sum_bytes > avail_bytes) return false;

    auto* base  = reinterpret_cast<uint8_t*>(scratch);
    auto* x_q8  = reinterpret_cast<int8_t*>(base);
    auto* x_sc  = reinterpret_cast<float*>(base + q8_bytes);
    auto* x_sum = reinterpret_cast<float*>(base + q8_bytes + sc_bytes);
    const int64_t total_blocks = T * (K / 32);
    const unsigned q_grid = (unsigned)((total_blocks + 7) / 8);
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    quantize_f16_to_q8_dense_kernel<<<q_grid, 256, 0, cs>>>(X, x_q8, x_sc, x_sum, total_blocks);

    const int64_t out_ldy = ldy > 0 ? ldy : N;
    const dim3 grid((unsigned)((N + 63) / 64), (unsigned)((T + 63) / 64));
    const dim3 block(16, 16);
    const auto* wb = reinterpret_cast<const uint8_t*>(W_blocks);
    if (ggml_type == 8)       dense_kquant_dp4a_prefill_kernel<8> <<<grid, block, 0, cs>>>(wb, x_q8, x_sc, x_sum, Y, T, N, K, out_ldy, beta);
    else if (ggml_type == 12) dense_kquant_dp4a_prefill_kernel<12><<<grid, block, 0, cs>>>(wb, x_q8, x_sc, x_sum, Y, T, N, K, out_ldy, beta);
    else if (ggml_type == 13) dense_kquant_dp4a_prefill_kernel<13><<<grid, block, 0, cs>>>(wb, x_q8, x_sc, x_sum, Y, T, N, K, out_ldy, beta);
    else                      dense_kquant_dp4a_prefill_kernel<14><<<grid, block, 0, cs>>>(wb, x_q8, x_sc, x_sum, Y, T, N, K, out_ldy, beta);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::prefill::dense_dp4a
#endif
