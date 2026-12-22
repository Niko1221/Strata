// src/kernels/cuda/q8_sm60.cuh - Pascal GP100 (sm_60) packed Q8_0 decode GEMV (STRATA_Q8_INPLACE=1 / STRATA_Q8_SM60=1).
//
// Combines STRATA_Q8_PACKED / STRATA_Q8_INPLACE's 16-byte aligned weight plane (2x LDG.128 per 32-element Q8_0 block,
// zero funnel-shifts, +0 MiB VRAM when in-place) with pre-staged XOR-swizzled s16x2 activations in shared memory and
// full-rate Pascal 16-bit XMAD (mad.wide.s16). Unpacks each weight byte once and amortizes across all NCOLS tokens;
// integer dots are bit-exact vs reference.
#pragma once

#include <cuda_fp16.h>
#include <cstdint>
#include <cstdlib>
#include "strata/core/emulate.hpp"

namespace q8sm60 {

constexpr int THREADS = 256;
constexpr std::size_t MAX_SMEM = 48 * 1024;   // Pascal workgroup shared memory limit
constexpr int MAX_COLS = 8;                   // columns per launch (9..16 run in passes)

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
}

__device__ __forceinline__ int xmad2(uint32_t a, uint32_t b, int c) {
    int r;
    asm("{\n\t"
        ".reg .s16 a0, a1, b0, b1;\n\t"
        "mov.b32 {a0, a1}, %1;\n\t"
        "mov.b32 {b0, b1}, %2;\n\t"
        "mad.wide.s16 %0, a0, b0, %3;\n\t"
        "mad.wide.s16 %0, a1, b1, %0;\n\t"
        "}"
        : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

__device__ __forceinline__ int xmad4(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint4 xv, int c) {
    c = xmad2(w0, xv.x, c);
    c = xmad2(w1, xv.y, c);
    c = xmad2(w2, xv.z, c);
    c = xmad2(w3, xv.w, c);
    return c;
}

__device__ __forceinline__ uint32_t s8_even_to_s16x2(uint32_t v) { return prmt(v, 0u, 0xA280u); }
__device__ __forceinline__ uint32_t s8_odd_to_s16x2(uint32_t v)  { return prmt(v, 0u, 0xB391u); }

__device__ __forceinline__ void q8_u32_to_h2(uint32_t q4, __half2& h01, __half2& h23) {
    const uint32_t u4 = q4 ^ 0x80808080u;
    const uint32_t b01 = prmt(u4, 0x64006400u, 0x5150u);
    const uint32_t b23 = prmt(u4, 0x64006400u, 0x5352u);
    const uint32_t c1152_u = 0x64806480u;
    const __half2 c1152 = *reinterpret_cast<const __half2*>(&c1152_u);
    h01 = __hsub2(*reinterpret_cast<const __half2*>(&b01), c1152);
    h23 = __hsub2(*reinterpret_cast<const __half2*>(&b23), c1152);
}

__device__ __forceinline__ void x_u32_to_h2_div128(uint32_t q4, __half2& h01, __half2& h23) {
    const uint32_t u4 = q4 ^ 0x80808080u;
    const uint32_t b01 = prmt(u4, 0x48004800u, 0x5150u);
    const uint32_t b23 = prmt(u4, 0x48004800u, 0x5352u);
    const uint32_t c9_u = 0x48804880u;
    const __half2 c9 = *reinterpret_cast<const __half2*>(&c9_u);
    h01 = __hsub2(*reinterpret_cast<const __half2*>(&b01), c9);
    h23 = __hsub2(*reinterpret_cast<const __half2*>(&b23), c9);
}

inline int hfma2_mode() {
    static const int mode = [] {
        if (const char* e = std::getenv("STRATA_Q8_SM60_HFMA2"); e != nullptr && e[0] != '\0')
            return e[0] != '0' ? 2 : 0;
        if (const char* e = std::getenv("STRATA_GEMV_SM60_HFMA2"); e != nullptr && e[0] != '\0')
            return std::atoi(e);
        int dev = 0, maj = 0, mnr = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess)
            return (maj == 6 && mnr == 0) ? 2 : 0;
        return 0;
    }();
    return mode;   // 0 = stock XMAD, 1 = HFMA2 for NCOLS >= 4, 2 = HFMA2 for all NCOLS (default on sm_60)
}

// Zero-padding XOR-swizzled uint4 slot index for 32-elem block lb and chunk i (0..3) -> 0 bank conflicts on uint4 LDS!
__device__ __forceinline__ int swz_u4(int lb, int i) {
    return lb * 4 + (i ^ ((lb >> 1) & 3));
}

inline int tile_b_for(int nb, int ncols, int tpr) {
    // Per 32-elem block per col: 64 B (s16x2) + 4 B (float sd) = 68 B.
    // Keep single-tile <= 28 KB (>= 2 CTAs/SM on GP100's 64 KB smem); tile larger K (e.g. 4096 @ T>=4) to <= 20 KB (3 CTAs/SM).
    const std::size_t full_bytes = std::size_t(ncols) * std::size_t(nb) * 68u;
    if (full_bytes <= 32768u) return nb;
    const int max_b = int(20480u / (68u * std::size_t(ncols)));
    int tb = (max_b / tpr) * tpr;
    if (tb < tpr) tb = tpr;
    return tb < nb ? tb : nb;
}

inline std::size_t smem_bytes_tiled(int ncols, int tile_b) {
    return std::size_t(ncols) * std::size_t(tile_b) * (64u + sizeof(float));
}

// Eligibility check used by native_q8_0_inplace_eligible (always true for n_in % 32 == 0 since we tile K).
inline std::size_t smem_bytes(int ncols, int n_in) {
    const int nb = n_in / 32;
    const int tpr = (n_in >= 4096) ? 32 : (n_in >= 1024 ? 16 : 8);
    return smem_bytes_tiled(ncols, tile_b_for(nb, ncols, tpr));
}

inline std::size_t device_max_smem() {
    static std::size_t cache[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return MAX_SMEM;
    }
    if (cache[dev] == 0) {
        int optin = 0;
        if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
            optin > int(MAX_SMEM)) {
            cache[dev] = std::size_t(optin);
        } else {
            cudaGetLastError();
            cache[dev] = MAX_SMEM;
        }
    }
    return cache[dev];
}

template<int NCOLS, int TPR>
__launch_bounds__(THREADS, 2)
__global__ void kernel(const int8_t* __restrict__ qs, const half* __restrict__ dpl, const Q81Block* __restrict__ x,
                       float* __restrict__ y, int n_in, int n_out, int tile_b) {
    extern __shared__ int4 q8sm60_smem[];
    uint4* sx_u4 = reinterpret_cast<uint4*>(q8sm60_smem);
    const int nb = n_in / 32;
    const std::size_t col_u4 = std::size_t(tile_b) * 4u;
    float* sd = reinterpret_cast<float*>(sx_u4 + std::size_t(NCOLS) * col_u4);

    constexpr int RPB = THREADS / TPR;
    const int lane = int(threadIdx.x) % TPR;
    const int rloc = int(threadIdx.x) / TPR;
    const int groups = (n_out + RPB - 1) / RPB;

    auto stage_tile = [&](int b0, int cur_b) {
        for (int idx = int(threadIdx.x); idx < NCOLS * cur_b; idx += THREADS) {
            const int j = idx / cur_b, lb = idx % cur_b;
            const Q81Block* xb = x + std::size_t(j) * nb + (b0 + lb);
            const uint32_t* src = reinterpret_cast<const uint32_t*>(xb->qs);
            uint4* col_dst = sx_u4 + std::size_t(j) * col_u4;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t v0 = src[2 * i], v1 = src[2 * i + 1];
                col_dst[swz_u4(lb, i)] = make_uint4(s8_even_to_s16x2(v0), s8_odd_to_s16x2(v0),
                                                    s8_even_to_s16x2(v1), s8_odd_to_s16x2(v1));
            }
            sd[j * tile_b + lb] = __low2float(xb->ds);
        }
        __syncthreads();
    };

    const bool single_tile = (nb <= tile_b);
    if (single_tile) stage_tile(0, nb);

    for (int g = int(blockIdx.x); g < groups; g += int(gridDim.x)) {
        const int row = g * RPB + rloc;
        float acc[NCOLS];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) acc[j] = 0.0f;

        for (int b0 = 0; b0 < nb; b0 += tile_b) {
            const int cur_b = (b0 + tile_b < nb) ? tile_b : (nb - b0);
            if (!single_tile) stage_tile(b0, cur_b);

            if (row < n_out) {
                const uint4* w4 = reinterpret_cast<const uint4*>(qs + std::size_t(row) * n_in) + std::size_t(b0) * 2u;
                const half* dr = dpl + std::size_t(row) * nb + b0;
                for (int lb = lane; lb < cur_b; lb += TPR) {
                    const uint4 a = __ldg(w4 + 2 * lb);
                    const uint4 b = __ldg(w4 + 2 * lb + 1);
                    const float dw = __half2float(__ldg(dr + lb));
                    int s[NCOLS];
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j) s[j] = 0;

                    {
                        const uint32_t w0 = s8_even_to_s16x2(a.x), w1 = s8_odd_to_s16x2(a.x);
                        const uint32_t w2 = s8_even_to_s16x2(a.y), w3 = s8_odd_to_s16x2(a.y);
                        const int u0 = swz_u4(lb, 0);
#pragma unroll
                        for (int j = 0; j < NCOLS; ++j)
                            s[j] = xmad4(w0, w1, w2, w3, sx_u4[std::size_t(j) * col_u4 + u0], s[j]);
                    }
                    {
                        const uint32_t w0 = s8_even_to_s16x2(a.z), w1 = s8_odd_to_s16x2(a.z);
                        const uint32_t w2 = s8_even_to_s16x2(a.w), w3 = s8_odd_to_s16x2(a.w);
                        const int u1 = swz_u4(lb, 1);
#pragma unroll
                        for (int j = 0; j < NCOLS; ++j)
                            s[j] = xmad4(w0, w1, w2, w3, sx_u4[std::size_t(j) * col_u4 + u1], s[j]);
                    }
                    {
                        const uint32_t w0 = s8_even_to_s16x2(b.x), w1 = s8_odd_to_s16x2(b.x);
                        const uint32_t w2 = s8_even_to_s16x2(b.y), w3 = s8_odd_to_s16x2(b.y);
                        const int u2 = swz_u4(lb, 2);
#pragma unroll
                        for (int j = 0; j < NCOLS; ++j)
                            s[j] = xmad4(w0, w1, w2, w3, sx_u4[std::size_t(j) * col_u4 + u2], s[j]);
                    }
                    {
                        const uint32_t w0 = s8_even_to_s16x2(b.z), w1 = s8_odd_to_s16x2(b.z);
                        const uint32_t w2 = s8_even_to_s16x2(b.w), w3 = s8_odd_to_s16x2(b.w);
                        const int u3 = swz_u4(lb, 3);
#pragma unroll
                        for (int j = 0; j < NCOLS; ++j)
                            s[j] = xmad4(w0, w1, w2, w3, sx_u4[std::size_t(j) * col_u4 + u3], s[j]);
                    }
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j)
                        acc[j] = fmaf(dw * sd[j * tile_b + lb], float(s[j]), acc[j]);
                }
            }
            if (!single_tile) __syncthreads();
        }
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            float v = acc[j];
#pragma unroll
            for (int o = TPR / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, TPR);
            if (lane == 0 && row < n_out) y[std::size_t(j) * n_out + row] = v;
        }
    }
}

// GP100 HFMA2 variant (STRATA_Q8_SM60_HFMA2, auto-enabled on sm_60): stages activations as 1/128-scaled __half2
// via PRMT+HSUB2 and uses 2x-rate FP16 HFMA2 dual-accumulator inner dot.
template<int NCOLS, int TPR>
__launch_bounds__(THREADS, 4)
__global__ void kernel_hfma2(const int8_t* __restrict__ qs, const half* __restrict__ dpl, const Q81Block* __restrict__ x,
                             float* __restrict__ y, int n_in, int n_out, int tile_b) {
    extern __shared__ int4 q8sm60_smem[];
    uint4* sx_u4 = reinterpret_cast<uint4*>(q8sm60_smem);
    const int nb = n_in / 32;
    const std::size_t col_u4 = std::size_t(tile_b) * 4u;
    float* sd = reinterpret_cast<float*>(sx_u4 + std::size_t(NCOLS) * col_u4);

    constexpr int RPB = THREADS / TPR;
    const int lane = int(threadIdx.x) % TPR;
    const int rloc = int(threadIdx.x) / TPR;
    const int groups = (n_out + RPB - 1) / RPB;

    auto stage_tile = [&](int b0, int cur_b) {
        for (int idx = int(threadIdx.x); idx < NCOLS * cur_b; idx += THREADS) {
            const int j = idx / cur_b, lb = idx % cur_b;
            const Q81Block* xb = x + std::size_t(j) * nb + (b0 + lb);
            const uint32_t* src = reinterpret_cast<const uint32_t*>(xb->qs);
            uint4* col_dst = sx_u4 + std::size_t(j) * col_u4;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t v0 = src[2 * i], v1 = src[2 * i + 1];
                __half2 h0, h1, h2, h3;
                x_u32_to_h2_div128(v0, h0, h1);
                x_u32_to_h2_div128(v1, h2, h3);
                col_dst[swz_u4(lb, i)] = make_uint4(
                    *reinterpret_cast<const uint32_t*>(&h0),
                    *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2),
                    *reinterpret_cast<const uint32_t*>(&h3));
            }
            sd[j * tile_b + lb] = 128.0f * __low2float(xb->ds);
        }
        __syncthreads();
    };

    const bool single_tile = (nb <= tile_b);
    if (single_tile) stage_tile(0, nb);

    for (int g = int(blockIdx.x); g < groups; g += int(gridDim.x)) {
        const int row = g * RPB + rloc;
        float acc[NCOLS];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) acc[j] = 0.0f;

        for (int b0 = 0; b0 < nb; b0 += tile_b) {
            const int cur_b = (b0 + tile_b < nb) ? tile_b : (nb - b0);
            if (!single_tile) stage_tile(b0, cur_b);

            if (row < n_out) {
                const uint4* w4 = reinterpret_cast<const uint4*>(qs + std::size_t(row) * n_in) + std::size_t(b0) * 2u;
                const half* dr = dpl + std::size_t(row) * nb + b0;
                for (int lb = lane; lb < cur_b; lb += TPR) {
                    const uint4 a = __ldg(w4 + 2 * lb);
                    const uint4 b = __ldg(w4 + 2 * lb + 1);
                    const float dw = __half2float(__ldg(dr + lb));
                    __half2 p0[NCOLS], p1[NCOLS];

                    {
                        __half2 w0, w1, w2, w3;
                        q8_u32_to_h2(a.x, w0, w1);
                        q8_u32_to_h2(a.y, w2, w3);
                        const int u0 = swz_u4(lb, 0);
#pragma unroll
                        for (int j = 0; j < NCOLS; ++j) {
                            const uint4 xv = sx_u4[std::size_t(j) * col_u4 + u0];
                            __half2 s = __hmul2(w0, *reinterpret_cast<const __half2*>(&xv.x));
                            s = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv.y), s);
                            s = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv.z), s);
                            p0[j] = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv.w), s);
                        }
                    }
                    {
                        __half2 w0, w1, w2, w3;
                        q8_u32_to_h2(a.z, w0, w1);
                        q8_u32_to_h2(a.w, w2, w3);
                        const int u1 = swz_u4(lb, 1);
#pragma unroll
                        for (int j = 0; j < NCOLS; ++j) {
                            const uint4 xv = sx_u4[std::size_t(j) * col_u4 + u1];
                            __half2 s = __hfma2(w0, *reinterpret_cast<const __half2*>(&xv.x), p0[j]);
                            s = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv.y), s);
                            s = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv.z), s);
                            p0[j] = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv.w), s);
                        }
                    }
                    {
                        __half2 w0, w1, w2, w3;
                        q8_u32_to_h2(b.x, w0, w1);
                        q8_u32_to_h2(b.y, w2, w3);
                        const int u2 = swz_u4(lb, 2);
#pragma unroll
                        for (int j = 0; j < NCOLS; ++j) {
                            const uint4 xv = sx_u4[std::size_t(j) * col_u4 + u2];
                            __half2 s = __hmul2(w0, *reinterpret_cast<const __half2*>(&xv.x));
                            s = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv.y), s);
                            s = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv.z), s);
                            p1[j] = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv.w), s);
                        }
                    }
                    {
                        __half2 w0, w1, w2, w3;
                        q8_u32_to_h2(b.z, w0, w1);
                        q8_u32_to_h2(b.w, w2, w3);
                        const int u3 = swz_u4(lb, 3);
#pragma unroll
                        for (int j = 0; j < NCOLS; ++j) {
                            const uint4 xv = sx_u4[std::size_t(j) * col_u4 + u3];
                            __half2 s = __hfma2(w0, *reinterpret_cast<const __half2*>(&xv.x), p1[j]);
                            s = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv.y), s);
                            s = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv.z), s);
                            p1[j] = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv.w), s);
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j) {
                        const float2 pf = __half22float2(__hadd2(p0[j], p1[j]));
                        acc[j] = fmaf(dw * sd[j * tile_b + lb], pf.x + pf.y, acc[j]);
                    }
                }
            }
            if (!single_tile) __syncthreads();
        }
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            float v = acc[j];
#pragma unroll
            for (int o = TPR / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, TPR);
            if (lane == 0 && row < n_out) y[std::size_t(j) * n_out + row] = v;
        }
    }
}

inline int blocks_per_sm() {
    static const int env = [] {
        const char* e = std::getenv("STRATA_Q8_SM60_BPS");
        return e ? std::atoi(e) : 0;
    }();
    if (env > 0) return env;
    return 8;
}

inline int sm_count() {
    static int cache[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return 56;
    }
    if (cache[dev] == 0) {
        int n = 0;
        if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && n > 0) {
            cache[dev] = n;
        } else {
            cudaGetLastError();
            cache[dev] = 56;
        }
    }
    return cache[dev];
}

template<int NCOLS, int TPR>
bool launch_one(const int8_t* qs, const half* d, const Q81Block* x, float* y, int n_in, int n_out, cudaStream_t s) {
    const int nb = n_in / 32;
    const int tb = tile_b_for(nb, NCOLS, TPR);
    const std::size_t smem = smem_bytes_tiled(NCOLS, tb);
    if (smem > MAX_SMEM) return false;
    constexpr int RPB = THREADS / TPR;
    const int groups = (n_out + RPB - 1) / RPB;
    const int grid = (nb <= tb) ? (std::min)(groups, sm_count() * blocks_per_sm()) : groups;
    const int hm = hfma2_mode();
    if (hm >= 2 || (hm == 1 && NCOLS >= 4)) {
        kernel_hfma2<NCOLS, TPR><<<unsigned(grid), THREADS, smem, s>>>(qs, d, x, y, n_in, n_out, tb);
    } else {
        kernel<NCOLS, TPR><<<unsigned(grid), THREADS, smem, s>>>(qs, d, x, y, n_in, n_out, tb);
    }
    return true;
}

template<int NCOLS>
bool launch_cols(const int8_t* qs, const half* d, const Q81Block* x, float* y, int n_in, int n_out, cudaStream_t s) {
    if (n_out <= 1024) return launch_one<NCOLS, 32>(qs, d, x, y, n_in, n_out, s);
    else if (n_in >= 1024) return launch_one<NCOLS, 16>(qs, d, x, y, n_in, n_out, s);
    else return launch_one<NCOLS, 8>(qs, d, x, y, n_in, n_out, s);
}

inline bool launch(const int8_t* qs, const half* d, const Q81Block* x, float* y, int n_in, int n_out, int ncols,
                   cudaStream_t s) {
    if (n_in % 32 != 0 || n_in < 128 || ncols < 1 || ncols > MAX_COLS) return false;
    switch (ncols) {
        case 1: return launch_cols<1>(qs, d, x, y, n_in, n_out, s);
        case 2: return launch_cols<2>(qs, d, x, y, n_in, n_out, s);
        case 3: return launch_cols<3>(qs, d, x, y, n_in, n_out, s);
        case 4: return launch_cols<4>(qs, d, x, y, n_in, n_out, s);
        case 5: return launch_cols<5>(qs, d, x, y, n_in, n_out, s);
        case 6: return launch_cols<6>(qs, d, x, y, n_in, n_out, s);
        case 7: return launch_cols<7>(qs, d, x, y, n_in, n_out, s);
        default: return launch_cols<8>(qs, d, x, y, n_in, n_out, s);
    }
}

// GGUF Q8_0 blocks (34 bytes, 2-byte aligned) -> the packed planes, on the device (the head's 0.6 GiB stays off the host)
__global__ void pack_kernel(const Q80Block* __restrict__ blocks, int8_t* __restrict__ qs, half* __restrict__ d,
                            std::size_t count) {
    const std::size_t b = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= count) return;
    const Q80Block& src = blocks[b];
    const uint16_t* in = reinterpret_cast<const uint16_t*>(src.qs);
    uint16_t* out = reinterpret_cast<uint16_t*>(qs + b * 32);
#pragma unroll
    for (int i = 0; i < 16; ++i) out[i] = in[i];
    d[b] = src.d;
}

} // namespace q8sm60
