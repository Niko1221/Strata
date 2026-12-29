// Cleanroom ARCH-5 Dense Packed Decode Layouts + Fused Hyper-Connections v2 + Fast GPU RepackR4Block.
// See `dense_packed_hc_v2.cuh` for public API, contracts, and telemetry.
//
// Strictly 0 B register spills across sm_86, sm_89, and sm_120.
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.

#include "own/dense_packed_hc_v2.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>

#include "own/act_quant.cuh"
#include "strata/hy4flash_gguf/own_decode.hpp"

namespace strata::hy4_flash::own {
namespace {

namespace iqtab_r4 {
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"
}  // namespace iqtab_r4

std::atomic<std::uint64_t> g_q8_packed_calls{0};
std::atomic<std::uint64_t> g_q6_packed_calls{0};
std::atomic<std::uint64_t> g_q4_packed_calls{0};
std::atomic<std::uint64_t> g_hc_pre_v2_calls{0};
std::atomic<std::uint64_t> g_hc_post_v2_calls{0};
std::atomic<std::uint64_t> g_hc_transition_v2_calls{0};
std::atomic<std::uint64_t> g_r4_repack_blocks{0};
std::atomic<std::uint64_t> g_r4_mmvq_calls{0};

__device__ __forceinline__ int dp4a_v2(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    int r = c;
    r += ((a << 24) >> 24) * ((b << 24) >> 24);
    r += ((a << 16) >> 24) * ((b << 16) >> 24);
    r += ((a << 8) >> 24) * ((b << 8) >> 24);
    r += (a >> 24) * (b >> 24);
    return r;
#endif
}

__device__ __forceinline__ float butterfly_sum(float v) {
    v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16));
    v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
    v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
    v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return v;
}

__device__ __forceinline__ uint16_t rd_u16(const uint8_t* p) {
    return static_cast<uint16_t>(__ldg(p)) | (static_cast<uint16_t>(__ldg(p + 1)) << 8);
}

__device__ __forceinline__ uint32_t rd_u32(const uint8_t* p) {
    return static_cast<uint32_t>(rd_u16(p)) | (static_cast<uint32_t>(rd_u16(p + 2)) << 16);
}

__device__ __forceinline__ float h16_to_f32(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ int bias32_s8(unsigned x) {
    const unsigned mk = (~x) & 0x20202020u;
    return static_cast<int>((x & 0x1F1F1F1Fu) | (mk * 7u));
}

// ===============================================================================================================
// 1A. DenseQ8Packed: GPU Packer + 128-bit LDG.128 Multi-Column GEMV (0-ULP bit-exact with decode_mv.cu!)
// ===============================================================================================================
__global__ void __launch_bounds__(256) k_pack_q8_0_tiles(
    const uint8_t* __restrict__ raw, DenseQ8Block256* __restrict__ dst, int64_t total_blocks) {
    const int64_t b = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (b >= total_blocks) return;
    const int64_t tile = b >> 3;
    const int sub = static_cast<int>(b & 7);
    const uint8_t* src = raw + b * 34;
    dst[tile].scales[sub] = rd_u16(src);
    uint32_t* d32 = reinterpret_cast<uint32_t*>(dst[tile].qs + sub * 32);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        d32[i] = rd_u32(src + 2 + i * 4);
    }
}

template <int NC, int R>
__global__ void __launch_bounds__(128, 4) k_mmvq_q8_tiles(
    const DenseQ8Block256* __restrict__ w_tiles,
    const char* __restrict__ x_q8, float* __restrict__ y,
    int n_in, int n_out, int ncols, std::size_t x_row_bytes) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int nchunk = (ncols + NC - 1) / NC;
    const int chunk = static_cast<int>(blockIdx.x) % nchunk;
    const int rblk = static_cast<int>(blockIdx.x) / nchunk;
    const int row0 = (rblk * 4 + warp) * R;
    if (row0 >= n_out) return;

    const int c0 = chunk * NC;
    const int nc = min(NC, ncols - c0);
    const char* xb = x_q8 + static_cast<std::size_t>(c0) * x_row_bytes;
    const int nb = n_in >> 5;
    const int n_tiles = n_in >> 8;
    const int part = lane & 1;
    const int bl = lane >> 1;      // 0..15 (blocks across 2 adjacent 272 B tiles!)
    const int t_off = bl >> 3;     // 0 or 1
    const int sub = bl & 7;        // 0..7 inside tile

    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int j = 0; j < NC; ++j) acc[r][j] = 0.0f;

    if constexpr (NC <= 2) {
#pragma unroll 1
        for (int b0 = 0; b0 < nb; b0 += 16) {
            const int b = b0 + bl;
            if (b < nb) {
                const int ti = (b0 >> 3) + t_off;
                int4 av[NC];
                float da[NC];
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    if (j < nc) {
                        const char* xc = xb + static_cast<std::size_t>(j) * x_row_bytes;
                        av[j] = __ldg(reinterpret_cast<const int4*>(xc + static_cast<std::size_t>(b) * 32u + part * 16));
                        da[j] = __ldg(reinterpret_cast<const float*>(xc + n_in) + b);
                    }
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const std::size_t rr = static_cast<std::size_t>(min(row0 + r, n_out - 1));
                    const DenseQ8Block256* blk = w_tiles + rr * static_cast<std::size_t>(n_tiles) + ti;
                    const int4 wv = __ldg(reinterpret_cast<const int4*>(blk->qs + sub * 32 + part * 16));
                    const float ws = h16_to_f32(__ldg(&blk->scales[sub]));
#pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        if (j < nc) {
                            int sum = dp4a_v2(wv.x, av[j].x, 0);
                            sum = dp4a_v2(wv.y, av[j].y, sum);
                            sum = dp4a_v2(wv.z, av[j].z, sum);
                            sum = dp4a_v2(wv.w, av[j].w, sum);
                            acc[r][j] = __fmaf_rn(static_cast<float>(sum), __fmul_rn(ws, da[j]), acc[r][j]);
                        }
                    }
                }
            }
        }
    } else {
#pragma unroll 1
        for (int b0 = 0; b0 < nb; b0 += 16) {
            const int b = b0 + bl;
            if (b < nb) {
                const int ti = (b0 >> 3) + t_off;
                const std::size_t q_col = static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(part * 16);
                int4 wv[R];
                float ws[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const std::size_t rr = static_cast<std::size_t>(min(row0 + r, n_out - 1));
                    const DenseQ8Block256* blk = w_tiles + rr * static_cast<std::size_t>(n_tiles) + ti;
                    wv[r] = __ldg(reinterpret_cast<const int4*>(blk->qs + sub * 32 + part * 16));
                    ws[r] = h16_to_f32(__ldg(&blk->scales[sub]));
                }
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    if (j < nc) {
                        const char* xc = xb + static_cast<std::size_t>(j) * x_row_bytes;
                        const int4 av = __ldg(reinterpret_cast<const int4*>(xc + q_col));
                        const float da = __ldg(reinterpret_cast<const float*>(xc + n_in) + b);
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            int sum = dp4a_v2(wv[r].x, av.x, 0);
                            sum = dp4a_v2(wv[r].y, av.y, sum);
                            sum = dp4a_v2(wv[r].z, av.z, sum);
                            sum = dp4a_v2(wv[r].w, av.w, sum);
                            acc[r][j] = __fmaf_rn(static_cast<float>(sum), __fmul_rn(ws[r], da), acc[r][j]);
                        }
                    }
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const float v = butterfly_sum(acc[r][j]);
            if (lane == 0 && j < nc && row0 + r < n_out) {
                y[static_cast<std::size_t>(c0 + j) * static_cast<std::size_t>(n_out) + (row0 + r)] = v;
            }
        }
    }
}

__global__ void __launch_bounds__(256) k_pack_q8_0(
    const uint8_t* __restrict__ raw, int8_t* __restrict__ qs_out, __half* __restrict__ sc_out,
    int64_t total_blocks) {
    const int64_t b = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (b >= total_blocks) return;
    const uint8_t* src = raw + b * 34;
    sc_out[b] = __ushort_as_half(rd_u16(src));
    int8_t* dst = qs_out + b * 32;
    // Copy 32 int8 bytes cleanly as 8 aligned uint32 stores (source is 2-byte aligned).
    uint32_t* d32 = reinterpret_cast<uint32_t*>(dst);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        d32[i] = rd_u32(src + 2 + i * 4);
    }
}

template <int NC, int R>
__global__ void __launch_bounds__(128, 4) k_mmvq_q8_packed(
    const int8_t* __restrict__ w_qs, const __half* __restrict__ w_sc,
    const char* __restrict__ x_q8, float* __restrict__ y,
    int n_in, int n_out, int ncols, std::size_t x_row_bytes) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int nchunk = (ncols + NC - 1) / NC;
    const int chunk = static_cast<int>(blockIdx.x) % nchunk;
    const int rblk = static_cast<int>(blockIdx.x) / nchunk;
    const int row0 = (rblk * 4 + warp) * R;
    if (row0 >= n_out) return;

    const int c0 = chunk * NC;
    const int nc = min(NC, ncols - c0);
    const char* xb = x_q8 + static_cast<std::size_t>(c0) * x_row_bytes;
    const int nb = n_in >> 5;
    const int part = lane & 1;
    const int bl = lane >> 1;

    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int j = 0; j < NC; ++j) acc[r][j] = 0.0f;

    if constexpr (NC <= 2) {
        // Ultra-low-register (~32 regs -> 100% SM occupancy!) pure 128-bit LDG.128 loop.
        // Zero pointer arrays, zero software-pipeline bloat, zero funnelshifts!
#pragma unroll 1
        for (int b0 = 0; b0 < nb; b0 += 16) {
            const int b = b0 + bl;
            if (b < nb) {
                int4 av[NC];
                float da[NC];
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    if (j < nc) {
                        const char* xc = xb + static_cast<std::size_t>(j) * x_row_bytes;
                        av[j] = __ldg(reinterpret_cast<const int4*>(xc + static_cast<std::size_t>(b) * 32u + part * 16));
                        da[j] = __ldg(reinterpret_cast<const float*>(xc + n_in) + b);
                    }
                }
                const std::size_t q_col = static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(part * 16);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const std::size_t rr = static_cast<std::size_t>(min(row0 + r, n_out - 1));
                    const int4 wv = __ldg(reinterpret_cast<const int4*>(w_qs + rr * static_cast<std::size_t>(n_in) + q_col));
                    const float ws = __half2float(__ldg(w_sc + rr * static_cast<std::size_t>(nb) + b));
#pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        if (j < nc) {
                            int sum = dp4a_v2(wv.x, av[j].x, 0);
                            sum = dp4a_v2(wv.y, av[j].y, sum);
                            sum = dp4a_v2(wv.z, av[j].z, sum);
                            sum = dp4a_v2(wv.w, av[j].w, sum);
                            acc[r][j] = __fmaf_rn(static_cast<float>(sum), __fmul_rn(ws, da[j]), acc[r][j]);
                        }
                    }
                }
            }
        }
    } else {
        // Multi-column NC=4..8: load R weight vectors ONCE per block, stream activation columns (0 B spills!).
#pragma unroll 1
        for (int b0 = 0; b0 < nb; b0 += 16) {
            const int b = b0 + bl;
            if (b < nb) {
                int4 wv[R];
                float ws[R];
                const std::size_t q_col = static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(part * 16);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const std::size_t rr = static_cast<std::size_t>(min(row0 + r, n_out - 1));
                    wv[r] = __ldg(reinterpret_cast<const int4*>(w_qs + rr * static_cast<std::size_t>(n_in) + q_col));
                    ws[r] = __half2float(__ldg(w_sc + rr * static_cast<std::size_t>(nb) + b));
                }
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    if (j < nc) {
                        const char* xc = xb + static_cast<std::size_t>(j) * x_row_bytes;
                        const int4 av = __ldg(reinterpret_cast<const int4*>(xc + q_col));
                        const float da = __ldg(reinterpret_cast<const float*>(xc + n_in) + b);
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            int sum = dp4a_v2(wv[r].x, av.x, 0);
                            sum = dp4a_v2(wv[r].y, av.y, sum);
                            sum = dp4a_v2(wv[r].z, av.z, sum);
                            sum = dp4a_v2(wv[r].w, av.w, sum);
                            acc[r][j] = __fmaf_rn(static_cast<float>(sum), __fmul_rn(ws[r], da), acc[r][j]);
                        }
                    }
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const float v = butterfly_sum(acc[r][j]);
            if (lane == 0 && j < nc && row0 + r < n_out) {
                y[static_cast<std::size_t>(c0 + j) * static_cast<std::size_t>(n_out) + (row0 + r)] = v;
            }
        }
    }
}

// ===============================================================================================================
// 1B. DenseQ6Packed: GPU Packer + Aligned Planar GEMV (0-ULP bit-exact with decode_mv.cu!)
// ===============================================================================================================
__global__ void __launch_bounds__(256) k_pack_q6_k(
    const uint8_t* __restrict__ raw, uint8_t* __restrict__ ql_out, uint8_t* __restrict__ qh_out,
    int8_t* __restrict__ sc_out, __half* __restrict__ d_out, int64_t total_sb) {
    const int64_t sb = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (sb >= total_sb) return;
    const uint8_t* src = raw + sb * 210;
    uint32_t* d_ql = reinterpret_cast<uint32_t*>(ql_out + sb * 128);
#pragma unroll
    for (int i = 0; i < 32; ++i) d_ql[i] = rd_u32(src + i * 4);
    uint32_t* d_qh = reinterpret_cast<uint32_t*>(qh_out + sb * 64);
#pragma unroll
    for (int i = 0; i < 16; ++i) d_qh[i] = rd_u32(src + 128 + i * 4);
    uint32_t* d_sc = reinterpret_cast<uint32_t*>(sc_out + sb * 16);
#pragma unroll
    for (int i = 0; i < 4; ++i) d_sc[i] = rd_u32(src + 192 + i * 4);
    d_out[sb] = __ushort_as_half(rd_u16(src + 208));
}

template <int NC, int R>
__global__ void __launch_bounds__(128, 3) k_mmvq_q6_packed(
    const uint8_t* __restrict__ w_ql, const uint8_t* __restrict__ w_qh,
    const int8_t* __restrict__ w_sc, const __half* __restrict__ w_d,
    const char* __restrict__ x_q8, float* __restrict__ y,
    int n_in, int n_out, int ncols, std::size_t x_row_bytes) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int nchunk = (ncols + NC - 1) / NC;
    const int chunk = static_cast<int>(blockIdx.x) % nchunk;
    const int rblk = static_cast<int>(blockIdx.x) / nchunk;
    const int row0 = (rblk * 4 + warp) * R;
    if (row0 >= n_out) return;

    const int c0 = chunk * NC;
    const int nc = min(NC, ncols - c0);
    const char* xb = x_q8 + static_cast<std::size_t>(c0) * x_row_bytes;
    const int nsb = n_in >> 8;

    const int h = lane >> 4;
    const int u = lane & 15;
    const int n = u >> 3;
    const int up = u & 7;
    const int sub = up >> 2;

    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int j = 0; j < NC; ++j) acc[r][j] = 0.0f;

#pragma unroll 1
    for (int it = 0; 2 * it < nsb; ++it) {
        const int sb = 2 * it + h;
        if (sb < nsb) {
            const std::size_t blk = 8 * static_cast<std::size_t>(sb) + 4 * n;
            // Stream activation first, then 1 row at a time (0 B spills even for NC=8!).
            int aq[NC][4];
            float4 da[NC];
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const char* xc = xb + static_cast<std::size_t>(j) * x_row_bytes;
                    da[j] = __ldg(reinterpret_cast<const float4*>(xc + n_in + 4 * blk));
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        aq[j][k] = __ldg(reinterpret_cast<const int*>(xc + 32 * (blk + k) + 4 * up));
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int rr = min(row0 + r, n_out - 1);
                const std::size_t gsb = static_cast<std::size_t>(rr) * static_cast<std::size_t>(nsb) + sb;
                const uint8_t* pql = w_ql + gsb * 128u;
                const uint8_t* pqh = w_qh + gsb * 64u;
                const int8_t* psc = w_sc + gsb * 16u + 8 * n + sub;
                // All 3 loads are naturally 4-byte aligned (ZERO ld_u16 + shift + OR!).
                const uint32_t qla = __ldg(reinterpret_cast<const uint32_t*>(pql + 64 * n + 4 * up));
                const uint32_t qlb = __ldg(reinterpret_cast<const uint32_t*>(pql + 64 * n + 32 + 4 * up));
                const uint32_t qh  = __ldg(reinterpret_cast<const uint32_t*>(pqh + 32 * n + 4 * up));
                const float d = __half2float(__ldg(w_d + gsb));
                const int q0 = bias32_s8((qla & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4));
                const int q1 = bias32_s8((qlb & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4));
                const int q2 = bias32_s8(((qla >> 4) & 0x0F0F0F0Fu) | (((qh >> 4) & 0x03030303u) << 4));
                const int q3 = bias32_s8(((qlb >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4));
                const int s0 = static_cast<int>(__ldg(psc + 0));
                const int s1 = static_cast<int>(__ldg(psc + 2));
                const int s2 = static_cast<int>(__ldg(psc + 4));
                const int s3 = static_cast<int>(__ldg(psc + 6));
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    if (j < nc) {
                        float a = acc[r][j];
                        a = __fmaf_rn(static_cast<float>(s0 * dp4a_v2(q0, aq[j][0], 0)), __fmul_rn(d, da[j].x), a);
                        a = __fmaf_rn(static_cast<float>(s1 * dp4a_v2(q1, aq[j][1], 0)), __fmul_rn(d, da[j].y), a);
                        a = __fmaf_rn(static_cast<float>(s2 * dp4a_v2(q2, aq[j][2], 0)), __fmul_rn(d, da[j].z), a);
                        a = __fmaf_rn(static_cast<float>(s3 * dp4a_v2(q3, aq[j][3], 0)), __fmul_rn(d, da[j].w), a);
                        acc[r][j] = a;
                    }
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const float v = butterfly_sum(acc[r][j]);
            if (lane == 0 && j < nc && row0 + r < n_out) {
                y[static_cast<std::size_t>(c0 + j) * static_cast<std::size_t>(n_out) + (row0 + r)] = v;
            }
        }
    }
}

// ===============================================================================================================
// 1C. DenseQ4Packed: GPU Packer (pre-unpacks 12B scales -> 16B sc/m) + LDG.128 GEMV (0-ULP bit-exact!)
// ===============================================================================================================
__global__ void __launch_bounds__(256) k_pack_q4_k(
    const uint8_t* __restrict__ raw, uint8_t* __restrict__ qs_out, uint8_t* __restrict__ scm_out,
    __half2* __restrict__ dm_out, int64_t total_sb) {
    const int64_t sb = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (sb >= total_sb) return;
    const uint8_t* src = raw + sb * 144;
    const uint32_t dm_bits = rd_u32(src);
    dm_out[sb] = *reinterpret_cast<const __half2*>(&dm_bits);
    const uint8_t* sc = src + 4;
    uint8_t* dst_sc = scm_out + sb * 16;
    uint8_t* dst_m  = dst_sc + 8;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        dst_sc[j] = sc[j] & 63u;
        dst_m[j]  = sc[j + 4] & 63u;
    }
#pragma unroll
    for (int j = 4; j < 8; ++j) {
        dst_sc[j] = static_cast<uint8_t>((sc[j + 4] & 0x0Fu) | ((sc[j - 4] >> 6) << 4));
        dst_m[j]  = static_cast<uint8_t>((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4));
    }
    const uint4* sq = reinterpret_cast<const uint4*>(src + 16);
    uint4* dq = reinterpret_cast<uint4*>(qs_out + sb * 128);
#pragma unroll
    for (int i = 0; i < 8; ++i) dq[i] = __ldg(sq + i);
}

template <int NC, int R>
__global__ void __launch_bounds__(128, 4) k_mmvq_q4_packed(
    const uint8_t* __restrict__ w_qs, const uint8_t* __restrict__ w_scm, const __half2* __restrict__ w_dm,
    const char* __restrict__ x_q8, float* __restrict__ y,
    int n_in, int n_out, int ncols, std::size_t x_row_bytes, std::size_t dsz) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int nchunk = (ncols + NC - 1) / NC;
    const int chunk = static_cast<int>(blockIdx.x) % nchunk;
    const int rblk = static_cast<int>(blockIdx.x) / nchunk;
    const int row0 = (rblk * 4 + warp) * R;
    if (row0 >= n_out) return;

    const int c0 = chunk * NC;
    const int nc = min(NC, ncols - c0);
    const char* xb = x_q8 + static_cast<std::size_t>(c0) * x_row_bytes;
    const int nsb = n_in >> 8;

    const int sbl = lane >> 3;
    const int hf = (lane >> 2) & 1;
    const int g = lane & 3;

    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int j = 0; j < NC; ++j) acc[r][j] = 0.0f;

#pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += 4) {
        const int sb = sb0 + sbl;
        if (sb < nsb) {
            const std::size_t blk = 8 * static_cast<std::size_t>(sb) + 2 * g;
            float dsc0[R], dsc1[R], mm0[R], mm1[R];
            uint4 qv[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int rr = min(row0 + r, n_out - 1);
                const std::size_t gsb = static_cast<std::size_t>(rr) * static_cast<std::size_t>(nsb) + sb;
                const float2 dmf = __half22float2(__ldg(w_dm + gsb));
                const uint16_t sc2 = __ldg(reinterpret_cast<const uint16_t*>(w_scm + gsb * 16u + 2 * g));
                const uint16_t m2  = __ldg(reinterpret_cast<const uint16_t*>(w_scm + gsb * 16u + 8 + 2 * g));
                dsc0[r] = __fmul_rn(dmf.x, static_cast<float>(sc2 & 0xFFu));
                dsc1[r] = __fmul_rn(dmf.x, static_cast<float>(sc2 >> 8));
                mm0[r]  = (hf == 0) ? __fmul_rn(dmf.y, static_cast<float>(m2 & 0xFFu)) : 0.0f;
                mm1[r]  = (hf == 0) ? __fmul_rn(dmf.y, static_cast<float>(m2 >> 8)) : 0.0f;
                qv[r]   = __ldg(reinterpret_cast<const uint4*>(w_qs + gsb * 128u + 32 * g + 16 * hf));
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const char* xc = xb + static_cast<std::size_t>(j) * x_row_bytes;
                    const float2 ds = __ldg(reinterpret_cast<const float2*>(xc + n_in + 4 * blk));
                    const float2 ss = __ldg(reinterpret_cast<const float2*>(xc + n_in + dsz + 4 * blk));
                    const int4 qa = __ldg(reinterpret_cast<const int4*>(xc + 32 * blk + 16 * hf));
                    const int4 qb = __ldg(reinterpret_cast<const int4*>(xc + 32 * blk + 32 + 16 * hf));
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int i0 = dp4a_v2(static_cast<int>(qv[r].x & 0x0F0F0F0Fu), qa.x, 0);
                        i0 = dp4a_v2(static_cast<int>(qv[r].y & 0x0F0F0F0Fu), qa.y, i0);
                        i0 = dp4a_v2(static_cast<int>(qv[r].z & 0x0F0F0F0Fu), qa.z, i0);
                        i0 = dp4a_v2(static_cast<int>(qv[r].w & 0x0F0F0F0Fu), qa.w, i0);
                        int i1 = dp4a_v2(static_cast<int>((qv[r].x >> 4) & 0x0F0F0F0Fu), qb.x, 0);
                        i1 = dp4a_v2(static_cast<int>((qv[r].y >> 4) & 0x0F0F0F0Fu), qb.y, i1);
                        i1 = dp4a_v2(static_cast<int>((qv[r].z >> 4) & 0x0F0F0F0Fu), qb.z, i1);
                        i1 = dp4a_v2(static_cast<int>((qv[r].w >> 4) & 0x0F0F0F0Fu), qb.w, i1);
                        float a = acc[r][j];
                        a = __fmaf_rn(static_cast<float>(i0), __fmul_rn(dsc0[r], ds.x), a);
                        a = __fmaf_rn(-mm0[r], ss.x, a);
                        a = __fmaf_rn(static_cast<float>(i1), __fmul_rn(dsc1[r], ds.y), a);
                        a = __fmaf_rn(-mm1[r], ss.y, a);
                        acc[r][j] = a;
                    }
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const float v = butterfly_sum(acc[r][j]);
            if (lane == 0 && j < nc && row0 + r < n_out) {
                y[static_cast<std::size_t>(c0 + j) * static_cast<std::size_t>(n_out) + (row0 + r)] = v;
            }
        }
    }
}

// ===============================================================================================================
// 2. Fused Hyper-Connections (`hc_mult=4`) Pre-Norm & Post-Add v2 (F32 + BF16 `fn`, Decode + Prefill + BF16 State)
// ===============================================================================================================
constexpr int kHcV2Splits = 32;

template <bool BF16_FN>
__global__ void __launch_bounds__(128, 6) k_hc_pre_partial_v2(
    const float* __restrict__ x, const void* __restrict__ fn_ptr, float* __restrict__ partials,
    int hc_width, int n_out) {
    const int bid = static_cast<int>(blockIdx.x);
    const int tok = static_cast<int>(blockIdx.y);
    x += static_cast<std::int64_t>(tok) * hc_width;
    partials += static_cast<std::int64_t>(tok) * kHcV2Splits * 9;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int n4 = hc_width >> 2;
    const int per_blk = (n4 + kHcV2Splits - 1) / kHcV2Splits;
    const int i0 = bid * per_blk;
    const int i1 = min(n4, i0 + per_blk);

    const float4* x4 = reinterpret_cast<const float4*>(x);
    float ssq = 0.0f;
    float dot[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int i = i0 + tid; i < i1; i += 128) {
        const float4 xv = __ldg(x4 + i);
        ssq = __fmaf_rn(xv.x, xv.x, ssq);
        ssq = __fmaf_rn(xv.y, xv.y, ssq);
        ssq = __fmaf_rn(xv.z, xv.z, ssq);
        ssq = __fmaf_rn(xv.w, xv.w, ssq);
#pragma unroll
        for (int o = 0; o < 8; ++o) {
            if (o < n_out) {
                float4 wv;
                if constexpr (BF16_FN) {
                    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(
                        static_cast<const uint16_t*>(fn_ptr) + static_cast<std::int64_t>(o) * hc_width) + i);
                    wv.x = __uint_as_float(raw.x << 16);
                    wv.y = __uint_as_float(raw.x & 0xFFFF0000u);
                    wv.z = __uint_as_float(raw.y << 16);
                    wv.w = __uint_as_float(raw.y & 0xFFFF0000u);
                } else {
                    wv = __ldg(reinterpret_cast<const float4*>(
                        static_cast<const float*>(fn_ptr) + static_cast<std::int64_t>(o) * hc_width) + i);
                }
                dot[o] = __fmaf_rn(wv.x, xv.x, dot[o]);
                dot[o] = __fmaf_rn(wv.y, xv.y, dot[o]);
                dot[o] = __fmaf_rn(wv.z, xv.z, dot[o]);
                dot[o] = __fmaf_rn(wv.w, xv.w, dot[o]);
            }
        }
    }

    __shared__ float sw[4][9];
    ssq = butterfly_sum(ssq);
#pragma unroll
    for (int o = 0; o < 8; ++o) dot[o] = butterfly_sum(dot[o]);
    if (lane == 0) {
        sw[wid][8] = ssq;
#pragma unroll
        for (int o = 0; o < 8; ++o) sw[wid][o] = dot[o];
    }
    __syncthreads();
    if (tid < 9) {
        partials[bid * 9 + tid] = sw[0][tid] + sw[1][tid] + sw[2][tid] + sw[3][tid];
    }
}

__global__ void __launch_bounds__(512) k_hc_pre_finish_norm_q8_v2(
    const float* __restrict__ x, const float* __restrict__ partials,
    const float* __restrict__ scale, const float* __restrict__ base,
    const float* __restrict__ norm_w,
    float* __restrict__ mixes_out, float* __restrict__ post_out,
    float* __restrict__ reduced_out, char* __restrict__ q8_out,
    int hidden, int n_out, float rms_eps, float hc_eps, float magnitude,
    std::size_t row_bytes, std::size_t dsz) {
    __shared__ float s_mx[9];
    __shared__ float s_pre[4];
    __shared__ float s_wsum[16];
    __shared__ float s_red[4096];  // 16 KiB SMEM -> 0 B stack frame for hidden <= 4096!
    const int tok = static_cast<int>(blockIdx.x);
    x += static_cast<std::int64_t>(tok) * hidden * 4;
    partials += static_cast<std::int64_t>(tok) * kHcV2Splits * 9;
    if (mixes_out) mixes_out += static_cast<std::int64_t>(tok) * n_out;
    if (post_out) post_out += static_cast<std::int64_t>(tok) * 4;
    reduced_out += static_cast<std::int64_t>(tok) * hidden;
    if (q8_out) q8_out += static_cast<std::size_t>(tok) * row_bytes;

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;

    if (wid < 9) {
        float v = __ldg(partials + lane * 9 + wid);
        v = butterfly_sum(v);
        if (lane == 0) s_mx[wid] = v;
    }
    __syncthreads();

    if (tid < 4) {
        const float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(s_mx[8], static_cast<float>(hidden * 4)), rms_eps)));
        const float mpre = __fmul_rn(s_mx[tid], inv);
        if (mixes_out) mixes_out[tid] = mpre;
        const float p = __fadd_rn(__fmul_rn(mpre, __ldg(scale + 0)), __ldg(base + tid));
        s_pre[tid] = __fdividef(1.f, 1.f + __expf(-p)) + hc_eps;
        if (post_out && n_out >= 8) {
            const float mpost = __fmul_rn(s_mx[4 + tid], inv);
            if (mixes_out) mixes_out[4 + tid] = mpost;
            const float q = __fadd_rn(__fmul_rn(mpost, __ldg(scale + 1)), __ldg(base + 4 + tid));
            post_out[tid] = __fdividef(1.f, 1.f + __expf(-q)) * magnitude + hc_eps;
        }
    }
    __syncthreads();

    const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    const int nblk = hidden >> 5;
    float acc = 0.0f;
    for (int b = wid; b < nblk; b += 16) {
        const int c = (b << 5) + lane;
        const float v = __fmaf_rn(__ldg(x + c), p0,
                        __fmaf_rn(__ldg(x + hidden + c), p1,
                        __fmaf_rn(__ldg(x + 2 * hidden + c), p2,
                        __fmul_rn(__ldg(x + 3 * hidden + c), p3))));
        if (hidden <= 4096) s_red[c] = v;
        acc = __fmaf_rn(v, v, acc);
    }
    acc = butterfly_sum(acc);
    if (lane == 0) s_wsum[wid] = acc;
    __syncthreads();

    float tot = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) tot = __fadd_rn(tot, s_wsum[i]);
    const float inv2 = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(tot, static_cast<float>(hidden)), rms_eps)));

    for (int b = wid; b < nblk; b += 16) {
        const int c = (b << 5) + lane;
        const float raw_v = (hidden <= 4096) ? s_red[c] :
            __fmaf_rn(__ldg(x + c), p0,
            __fmaf_rn(__ldg(x + hidden + c), p1,
            __fmaf_rn(__ldg(x + 2 * hidden + c), p2,
            __fmul_rn(__ldg(x + 3 * hidden + c), p3))));
        float v = __fmul_rn(raw_v, inv2);
        if (norm_w) v = __fmul_rn(v, __ldg(norm_w + c));
        reduced_out[c] = v;
        if (q8_out) {
            float amax = fabsf(v);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
            const bool live = amax >= kActFlush;
            const float id = live ? __fdiv_rn(127.0f, amax) : 0.0f;
            float rf = round_half_away_dev(__fmul_rn(v, id));
            rf = fminf(127.0f, fmaxf(-127.0f, rf));
            const int qi = static_cast<int>(rf);
            int sum_q = qi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, o);
            q8_out[c] = static_cast<char>(qi);
            if (lane == 0) {
                const float d = live ? __fdiv_rn(amax, 127.0f) : 0.0f;
                reinterpret_cast<float*>(q8_out + hidden)[b] = d;
                reinterpret_cast<float*>(q8_out + hidden + dsz)[b] = __fmul_rn(d, static_cast<float>(sum_q));
            }
        }
    }
}

__global__ void __launch_bounds__(512) k_hc_reduce_norm_prefill_v2(
    const float* __restrict__ x, const float* __restrict__ mixes,
    const float* __restrict__ scale, const float* __restrict__ base,
    const float* __restrict__ norm_w,
    float* __restrict__ post_out, float* __restrict__ reduced_out, char* __restrict__ q8_out,
    int hidden, int n_out, float rms_eps, float hc_eps, float magnitude,
    std::size_t row_bytes, std::size_t dsz) {
    __shared__ float s_pre[4];
    __shared__ float s_wsum[16];
    __shared__ float s_red[4096];  // 16 KiB SMEM -> 0 B stack frame!
    const int tok = static_cast<int>(blockIdx.x);
    x += static_cast<std::int64_t>(tok) * hidden * 4;
    mixes += static_cast<std::int64_t>(tok) * n_out;
    if (post_out) post_out += static_cast<std::int64_t>(tok) * 4;
    reduced_out += static_cast<std::int64_t>(tok) * hidden;
    if (q8_out) q8_out += static_cast<std::size_t>(tok) * row_bytes;

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;

    if (tid < 4) {
        const float p = __fadd_rn(__fmul_rn(__ldg(mixes + tid), __ldg(scale + 0)), __ldg(base + tid));
        s_pre[tid] = __fdividef(1.f, 1.f + __expf(-p)) + hc_eps;
        if (post_out && n_out >= 8) {
            const float q = __fadd_rn(__fmul_rn(__ldg(mixes + 4 + tid), __ldg(scale + 1)), __ldg(base + 4 + tid));
            post_out[tid] = __fdividef(1.f, 1.f + __expf(-q)) * magnitude + hc_eps;
        }
    }
    __syncthreads();

    const float pr[4] = {s_pre[0], s_pre[1], s_pre[2], s_pre[3]};
    const int nblk = hidden >> 5;
    float acc = 0.0f;
    for (int b = wid; b < nblk; b += 16) {
        const int c = (b << 5) + lane;
        float v = 0.0f;
#pragma unroll
        for (int ih = 0; ih < 4; ++ih) v += __ldg(x + static_cast<std::int64_t>(ih) * hidden + c) * pr[ih];
        if (hidden <= 4096) s_red[c] = v;
        acc = __fmaf_rn(v, v, acc);
    }
    acc = butterfly_sum(acc);
    if (lane == 0) s_wsum[wid] = acc;
    __syncthreads();

    float tot = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) tot = __fadd_rn(tot, s_wsum[i]);
    const float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(tot, static_cast<float>(hidden)), rms_eps)));

    for (int b = wid; b < nblk; b += 16) {
        const int c = (b << 5) + lane;
        float raw_v;
        if (hidden <= 4096) {
            raw_v = s_red[c];
        } else {
            raw_v = 0.0f;
#pragma unroll
            for (int ih = 0; ih < 4; ++ih) raw_v += __ldg(x + static_cast<std::int64_t>(ih) * hidden + c) * pr[ih];
        }
        float v = __fmul_rn(raw_v, inv);
        if (norm_w) v = __fmul_rn(v, __ldg(norm_w + c));
        reduced_out[c] = v;
        if (q8_out) {
            float amax = fabsf(v);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
            const bool live = amax >= kActFlush;
            const float id = live ? __fdiv_rn(127.0f, amax) : 0.0f;
            float rf = round_half_away_dev(__fmul_rn(v, id));
            rf = fminf(127.0f, fmaxf(-127.0f, rf));
            const int qi = static_cast<int>(rf);
            int sum_q = qi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, o);
            q8_out[c] = static_cast<char>(qi);
            if (lane == 0) {
                const float d = live ? __fdiv_rn(amax, 127.0f) : 0.0f;
                reinterpret_cast<float*>(q8_out + hidden)[b] = d;
                reinterpret_cast<float*>(q8_out + hidden + dsz)[b] = __fmul_rn(d, static_cast<float>(sum_q));
            }
        }
    }
}

__device__ __forceinline__ uint16_t hc_f32_to_bf16_rn(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __bfloat16_as_ushort(__float2bfloat16_rn(v));
#else
    const uint32_t u = __float_as_uint(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
#endif
}

template <bool BF16_STATE>
__global__ void __launch_bounds__(256, 2) k_hc_post_rms_v2(
    const float* __restrict__ y, const float* __restrict__ norm_w,
    const void* __restrict__ residual_ptr, const float* __restrict__ post,
    void* __restrict__ out_ptr, int hidden, float eps) {
    __shared__ float s_wsum[8];
    const int tok = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int h4 = hidden >> 2;

    const float4* y4 = reinterpret_cast<const float4*>(y + static_cast<std::int64_t>(tok) * hidden);
    const float4* w4 = norm_w ? reinterpret_cast<const float4*>(norm_w) : nullptr;
    float acc = 0.0f;
    for (int i = tid; i < h4; i += 256) {
        const float4 v = __ldg(y4 + i);
        acc = __fmaf_rn(v.x, v.x, acc);
        acc = __fmaf_rn(v.y, v.y, acc);
        acc = __fmaf_rn(v.z, v.z, acc);
        acc = __fmaf_rn(v.w, v.w, acc);
    }
    acc = butterfly_sum(acc);
    if (lane == 0) s_wsum[wid] = acc;
    __syncthreads();

    float tot = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot = __fadd_rn(tot, s_wsum[i]);
    const float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(tot, static_cast<float>(hidden)), eps)));

    const float4 pv = __ldg(reinterpret_cast<const float4*>(post + static_cast<std::int64_t>(tok) * 4));

    if constexpr (!BF16_STATE) {
        const float4* res_base = reinterpret_cast<const float4*>(
            static_cast<const float*>(residual_ptr) + static_cast<std::int64_t>(tok) * 4 * hidden);
        float4* out_base = reinterpret_cast<float4*>(
            static_cast<float*>(out_ptr) + static_cast<std::int64_t>(tok) * 4 * hidden);
        auto emit_h = [&](int ih, float p, int i, const float4& v) {
            const float4 r4 = __ldg(res_base + ih * h4 + i);
            out_base[ih * h4 + i] = make_float4(
                __fmaf_rn(v.x, p, r4.x),
                __fmaf_rn(v.y, p, r4.y),
                __fmaf_rn(v.z, p, r4.z),
                __fmaf_rn(v.w, p, r4.w));
        };
        for (int i = tid; i < h4; i += 256) {
            float4 v = __ldg(y4 + i);
            v.x = __fmul_rn(v.x, inv); v.y = __fmul_rn(v.y, inv);
            v.z = __fmul_rn(v.z, inv); v.w = __fmul_rn(v.w, inv);
            if (w4) {
                const float4 nw = __ldg(w4 + i);
                v.x = __fmul_rn(v.x, nw.x); v.y = __fmul_rn(v.y, nw.y);
                v.z = __fmul_rn(v.z, nw.z); v.w = __fmul_rn(v.w, nw.w);
            }
            emit_h(0, pv.x, i, v);
            emit_h(1, pv.y, i, v);
            emit_h(2, pv.z, i, v);
            emit_h(3, pv.w, i, v);
        }
    } else {
        const uint2* res_base = reinterpret_cast<const uint2*>(
            static_cast<const uint16_t*>(residual_ptr) + static_cast<std::int64_t>(tok) * 4 * hidden);
        uint2* out_base = reinterpret_cast<uint2*>(
            static_cast<uint16_t*>(out_ptr) + static_cast<std::int64_t>(tok) * 4 * hidden);
        auto emit_hb = [&](int ih, float p, int i, const float4& v) {
            const uint2 r2 = __ldg(res_base + ih * h4 + i);
            const float o0 = __fmaf_rn(v.x, p, __uint_as_float(r2.x << 16));
            const float o1 = __fmaf_rn(v.y, p, __uint_as_float(r2.x & 0xFFFF0000u));
            const float o2 = __fmaf_rn(v.z, p, __uint_as_float(r2.y << 16));
            const float o3 = __fmaf_rn(v.w, p, __uint_as_float(r2.y & 0xFFFF0000u));
            const uint32_t b01 = static_cast<uint32_t>(hc_f32_to_bf16_rn(o0)) |
                                 (static_cast<uint32_t>(hc_f32_to_bf16_rn(o1)) << 16);
            const uint32_t b23 = static_cast<uint32_t>(hc_f32_to_bf16_rn(o2)) |
                                 (static_cast<uint32_t>(hc_f32_to_bf16_rn(o3)) << 16);
            out_base[ih * h4 + i] = make_uint2(b01, b23);
        };
        for (int i = tid; i < h4; i += 256) {
            float4 v = __ldg(y4 + i);
            v.x = __fmul_rn(v.x, inv); v.y = __fmul_rn(v.y, inv);
            v.z = __fmul_rn(v.z, inv); v.w = __fmul_rn(v.w, inv);
            if (w4) {
                const float4 nw = __ldg(w4 + i);
                v.x = __fmul_rn(v.x, nw.x); v.y = __fmul_rn(v.y, nw.y);
                v.z = __fmul_rn(v.z, nw.z); v.w = __fmul_rn(v.w, nw.w);
            }
            emit_hb(0, pv.x, i, v);
            emit_hb(1, pv.y, i, v);
            emit_hb(2, pv.z, i, v);
            emit_hb(3, pv.w, i, v);
        }
    }
}

__global__ void __launch_bounds__(256) k_f32_to_bf16(const float* __restrict__ src, uint16_t* __restrict__ dst,
                                                     std::size_t n4) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= n4) return;
    const float4 v = __ldg(reinterpret_cast<const float4*>(src) + i);
    const uint32_t b01 = static_cast<uint32_t>(hc_f32_to_bf16_rn(v.x)) |
                         (static_cast<uint32_t>(hc_f32_to_bf16_rn(v.y)) << 16);
    const uint32_t b23 = static_cast<uint32_t>(hc_f32_to_bf16_rn(v.z)) |
                         (static_cast<uint32_t>(hc_f32_to_bf16_rn(v.w)) << 16);
    reinterpret_cast<uint2*>(dst)[i] = make_uint2(b01, b23);
}

__global__ void __launch_bounds__(256) k_bf16_to_f32(const uint16_t* __restrict__ src, float* __restrict__ dst,
                                                     std::size_t n4) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= n4) return;
    const uint2 b = __ldg(reinterpret_cast<const uint2*>(src) + i);
    reinterpret_cast<float4*>(dst)[i] = make_float4(
        __uint_as_float(b.x << 16),
        __uint_as_float(b.x & 0xFFFF0000u),
        __uint_as_float(b.y << 16),
        __uint_as_float(b.y & 0xFFFF0000u));
}

// ===============================================================================================================
// 2B. W2-4: Single-CTA 512-Thread `k_hc_transition_512` Register Fusion (Attention->FFN transition)
//     Keeps all 4 residual streams hot in registers across `hc_post_rms` -> `hc_ffn_fn` -> `hc_pre_reduce`
//     -> `ffn_norm` -> Rule-E Q8_1 quant! Uses sm_80+ hardware `redux.sync.add` for int sum_q!
// ===============================================================================================================
__device__ __forceinline__ int warp_sum_s32(int v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __reduce_add_sync(0xFFFFFFFFu, v);
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
#endif
}

template <bool BF16_FN>
__global__ void __launch_bounds__(512, 2) k_hc_transition_512(
    const float* __restrict__ y_attn, const float* __restrict__ pan_w,
    const float* __restrict__ res_in, const float* __restrict__ post_attn,
    const void* __restrict__ ffn_fn, const float* __restrict__ ffn_scale,
    const float* __restrict__ ffn_base, const float* __restrict__ ffn_norm_w,
    float* __restrict__ next_out, float* __restrict__ mixes_out,
    float* __restrict__ ffn_post_out, float* __restrict__ ffn_red_out,
    char* __restrict__ ffn_q8_out,
    int hidden, int n_out, float rms_eps, float hc_eps, float magnitude,
    std::size_t row_bytes, std::size_t dsz) {
    constexpr int kMaxS = 8;  // supports hidden <= 4096 (512 threads * 8 = 4096; 6 for 3072)
    __shared__ float s_wsum[16];
    __shared__ float s_dot[16][9];
    __shared__ float s_pre[4];

    const int tok = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int nblk = hidden >> 5;          // 96 for hidden=3072
    const int hc_width = hidden * 4;

    y_attn += static_cast<std::int64_t>(tok) * hidden;
    res_in += static_cast<std::int64_t>(tok) * hc_width;
    post_attn += static_cast<std::int64_t>(tok) * 4;
    next_out += static_cast<std::int64_t>(tok) * hc_width;
    if (mixes_out) mixes_out += static_cast<std::int64_t>(tok) * n_out;
    if (ffn_post_out) ffn_post_out += static_cast<std::int64_t>(tok) * 4;
    ffn_red_out += static_cast<std::int64_t>(tok) * hidden;
    if (ffn_q8_out) ffn_q8_out += static_cast<std::size_t>(tok) * row_bytes;

    // ---- Phase 1: RMS norm of y_attn (warp-coalesced over 32-elem Q8 blocks!) ----
    float yv[kMaxS];
    float ssq_y = 0.0f;
#pragma unroll
    for (int s = 0; s < kMaxS; ++s) {
        const int b = wid + s * 16;
        if (b < nblk) {
            const int c = (b << 5) + lane;
            const float v = __ldg(y_attn + c);
            yv[s] = v;
            ssq_y = __fmaf_rn(v, v, ssq_y);
        } else {
            yv[s] = 0.0f;
        }
    }
    ssq_y = butterfly_sum(ssq_y);
    if (lane == 0) s_wsum[wid] = ssq_y;
    __syncthreads();
    float tot_y = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) tot_y = __fadd_rn(tot_y, s_wsum[i]);
    const float inv_y = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(tot_y, static_cast<float>(hidden)), rms_eps)));

    // ---- Phase 2: Update all 4 residual streams in registers, write next_out ONCE, and project ffn_hc_fn! ----
    const float4 pa = __ldg(reinterpret_cast<const float4*>(post_attn));
    float r0[kMaxS], r1[kMaxS], r2[kMaxS], r3[kMaxS];
    float ssq_x = 0.0f;
    float dot[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    auto rd_fn = [&](int o, int col) -> float {
        const std::int64_t idx = static_cast<std::int64_t>(o) * hc_width + col;
        if constexpr (BF16_FN) {
            return __uint_as_float(static_cast<uint32_t>(__ldg(static_cast<const uint16_t*>(ffn_fn) + idx)) << 16);
        } else {
            return __ldg(static_cast<const float*>(ffn_fn) + idx);
        }
    };

#pragma unroll 1
    for (int s = 0; s < kMaxS; ++s) {
        const int b = wid + s * 16;
        if (b < nblk) {
            const int c = (b << 5) + lane;
            float yn = __fmul_rn(yv[s], inv_y);
            if (pan_w) yn = __fmul_rn(yn, __ldg(pan_w + c));
            const float v0 = __fmaf_rn(yn, pa.x, __ldg(res_in + c));
            const float v1 = __fmaf_rn(yn, pa.y, __ldg(res_in + hidden + c));
            const float v2 = __fmaf_rn(yn, pa.z, __ldg(res_in + 2 * hidden + c));
            const float v3 = __fmaf_rn(yn, pa.w, __ldg(res_in + 3 * hidden + c));
            r0[s] = v0; r1[s] = v1; r2[s] = v2; r3[s] = v3;
            next_out[c] = v0;
            next_out[hidden + c] = v1;
            next_out[2 * hidden + c] = v2;
            next_out[3 * hidden + c] = v3;
            ssq_x = __fmaf_rn(v0, v0, __fmaf_rn(v1, v1, __fmaf_rn(v2, v2, __fmaf_rn(v3, v3, ssq_x))));
#pragma unroll
            for (int o = 0; o < 8; ++o) {
                if (o < n_out) {
                    float d_acc = dot[o];
                    d_acc = __fmaf_rn(rd_fn(o, c), v0, d_acc);
                    d_acc = __fmaf_rn(rd_fn(o, hidden + c), v1, d_acc);
                    d_acc = __fmaf_rn(rd_fn(o, 2 * hidden + c), v2, d_acc);
                    d_acc = __fmaf_rn(rd_fn(o, 3 * hidden + c), v3, d_acc);
                    dot[o] = d_acc;
                }
            }
        }
    }

    ssq_x = butterfly_sum(ssq_x);
#pragma unroll
    for (int o = 0; o < 8; ++o) dot[o] = butterfly_sum(dot[o]);
    if (lane == 0) {
        s_dot[wid][8] = ssq_x;
#pragma unroll
        for (int o = 0; o < 8; ++o) s_dot[wid][o] = dot[o];
    }
    __syncthreads();

    if (tid < 4) {
        float tot_x = 0.0f, d_pre = 0.0f, d_post = 0.0f;
#pragma unroll
        for (int w = 0; w < 16; ++w) {
            tot_x = __fadd_rn(tot_x, s_dot[w][8]);
            d_pre = __fadd_rn(d_pre, s_dot[w][tid]);
            if (n_out >= 8) d_post = __fadd_rn(d_post, s_dot[w][4 + tid]);
        }
        const float inv_x = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(tot_x, static_cast<float>(hc_width)), rms_eps)));
        const float mpre = __fmul_rn(d_pre, inv_x);
        if (mixes_out) mixes_out[tid] = mpre;
        const float p = __fadd_rn(__fmul_rn(mpre, __ldg(ffn_scale + 0)), __ldg(ffn_base + tid));
        s_pre[tid] = __fdividef(1.f, 1.f + __expf(-p)) + hc_eps;
        if (ffn_post_out && n_out >= 8) {
            const float mpost = __fmul_rn(d_post, inv_x);
            if (mixes_out) mixes_out[4 + tid] = mpost;
            const float q = __fadd_rn(__fmul_rn(mpost, __ldg(ffn_scale + 1)), __ldg(ffn_base + 4 + tid));
            ffn_post_out[tid] = __fdividef(1.f, 1.f + __expf(-q)) * magnitude + hc_eps;
        }
    }
    __syncthreads();

    // ---- Phase 3: Reduce 4 register-resident streams -> FFN RMS norm -> Rule-E Q8_1 quant (0 HBM reload!) ----
    const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    float red[kMaxS];
    float ssq_r = 0.0f;
#pragma unroll
    for (int s = 0; s < kMaxS; ++s) {
        const int b = wid + s * 16;
        if (b < nblk) {
            const float rv = __fmaf_rn(r0[s], p0, __fmaf_rn(r1[s], p1, __fmaf_rn(r2[s], p2, __fmul_rn(r3[s], p3))));
            red[s] = rv;
            ssq_r = __fmaf_rn(rv, rv, ssq_r);
        } else {
            red[s] = 0.0f;
        }
    }
    ssq_r = butterfly_sum(ssq_r);
    if (lane == 0) s_wsum[wid] = ssq_r;
    __syncthreads();

    float tot_r = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) tot_r = __fadd_rn(tot_r, s_wsum[i]);
    const float inv_r = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(tot_r, static_cast<float>(hidden)), rms_eps)));

#pragma unroll
    for (int s = 0; s < kMaxS; ++s) {
        const int b = wid + s * 16;
        if (b < nblk) {
            const int c = (b << 5) + lane;
            float v = __fmul_rn(red[s], inv_r);
            if (ffn_norm_w) v = __fmul_rn(v, __ldg(ffn_norm_w + c));
            ffn_red_out[c] = v;
            if (ffn_q8_out) {
                float amax = fabsf(v);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
                const bool live = amax >= kActFlush;
                const float id = live ? __fdiv_rn(127.0f, amax) : 0.0f;
                float rf = round_half_away_dev(__fmul_rn(v, id));
                rf = fminf(127.0f, fmaxf(-127.0f, rf));
                const int qi = static_cast<int>(rf);
                const int sum_q = warp_sum_s32(qi);
                ffn_q8_out[c] = static_cast<char>(qi);
                if (lane == 0) {
                    const float d = live ? __fdiv_rn(amax, 127.0f) : 0.0f;
                    reinterpret_cast<float*>(ffn_q8_out + hidden)[b] = d;
                    reinterpret_cast<float*>(ffn_q8_out + hidden + dsz)[b] = __fmul_rn(d, static_cast<float>(sum_q));
                }
            }
        }
    }
}

// ===============================================================================================================
// 3. Optional Fast GPU-Only RepackR4Block (alignas(16), 144 B/256) + Zero-LUT __byte_perm Decode GEMV
// ===============================================================================================================
__device__ __forceinline__ uint32_t r4_enc_iq2(uint8_t mag, bool neg) {
    // mag in {8, 25, 43} -> (mag >> 4) in {0, 1, 2} -> 0..5 for {-43, -25, -8, +8, +25, +43}
    const uint32_t m = static_cast<uint32_t>(mag >> 4);
    return neg ? (2u - m) : (3u + m);
}

__device__ __forceinline__ void r4_pack_sub32(uint32_t* dst32, const uint8_t q[32]) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t lo =
            (static_cast<uint32_t>(q[j * 4 + 0]) & 0xFu) |
            ((static_cast<uint32_t>(q[j * 4 + 1]) & 0xFu) << 4) |
            ((static_cast<uint32_t>(q[j * 4 + 2]) & 0xFu) << 8) |
            ((static_cast<uint32_t>(q[j * 4 + 3]) & 0xFu) << 12);
        const uint32_t hi =
            (static_cast<uint32_t>(q[16 + j * 4 + 0]) & 0xFu) |
            ((static_cast<uint32_t>(q[16 + j * 4 + 1]) & 0xFu) << 4) |
            ((static_cast<uint32_t>(q[16 + j * 4 + 2]) & 0xFu) << 8) |
            ((static_cast<uint32_t>(q[16 + j * 4 + 3]) & 0xFu) << 12);
        dst32[j] = lo | (hi << 16);
    }
}

template <int SRC_TYPE>
__global__ void __launch_bounds__(256) k_repack_iq_to_r4_v2(
    const uint8_t* __restrict__ src, RepackR4Block* __restrict__ dst, int64_t total_blocks) {
    const int64_t sub_idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    const int64_t b_idx = sub_idx >> 3;
    if (b_idx >= total_blocks) return;
    const int ib = static_cast<int>(sub_idx & 7);

    RepackR4Block& out = dst[b_idx];
    uint8_t q[32];

    if constexpr (SRC_TYPE == kTypeIQ2_XXS) {
        const uint8_t* blk = src + b_idx * 66;
        const float d = h16_to_f32(rd_u16(blk));
        const uint8_t* gidx = blk + 2 + ib * 8;
        const uint32_t aux = rd_u32(gidx + 4);
        if (ib == 0) { out.d_super = d * 0.125f; out.reserved = 0u; }
        out.sc[ib] = static_cast<uint8_t>(1u + 2u * (aux >> 28));
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint64_t gval = __ldg(&iqtab_r4::iq2xxs_grid[__ldg(gidx + l)]);
            const uint8_t sb = __ldg(&iqtab_r4::ksigns_iq2xs[(aux >> (7 * l)) & 127u]);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint8_t mag = static_cast<uint8_t>((gval >> (8 * j)) & 0xFFu);
                q[l * 8 + j] = static_cast<uint8_t>(r4_enc_iq2(mag, (sb & (1u << j)) != 0u));
            }
        }
    } else if constexpr (SRC_TYPE == kTypeIQ2_XS) {
        const uint8_t* blk = src + b_idx * 74;
        const float d = h16_to_f32(rd_u16(blk));
        const uint8_t* qs = blk + 2 + ib * 8;
        if (ib == 0) { out.d_super = d * 0.125f; out.reserved = 0u; }
        out.sc[ib] = __ldg(blk + 66 + ib);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint16_t qw = rd_u16(qs + l * 2);
            const uint64_t gval = __ldg(&iqtab_r4::iq2xs_grid[qw & 511u]);
            const uint8_t sb = __ldg(&iqtab_r4::ksigns_iq2xs[qw >> 9]);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint8_t mag = static_cast<uint8_t>((gval >> (8 * j)) & 0xFFu);
                q[l * 8 + j] = static_cast<uint8_t>(r4_enc_iq2(mag, (sb & (1u << j)) != 0u));
            }
        }
    } else if constexpr (SRC_TYPE == kTypeIQ2_S) {
        const uint8_t* blk = src + b_idx * 82;
        const float d = h16_to_f32(rd_u16(blk));
        const uint8_t* qs = blk + 2 + ib * 4;
        const uint8_t* sgn = blk + 34 + ib * 4;
        const uint8_t qhb = __ldg(blk + 66 + ib);
        if (ib == 0) { out.d_super = d * 0.125f; out.reserved = 0u; }
        out.sc[ib] = __ldg(blk + 74 + ib);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = static_cast<uint32_t>(__ldg(qs + l)) | ((static_cast<uint32_t>(qhb) << (8 - 2 * l)) & 0x300u);
            const uint64_t gval = __ldg(&iqtab_r4::iq2s_grid[idx]);
            const uint8_t sb = __ldg(sgn + l);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint8_t mag = static_cast<uint8_t>((gval >> (8 * j)) & 0xFFu);
                q[l * 8 + j] = static_cast<uint8_t>(r4_enc_iq2(mag, (sb & (1u << j)) != 0u));
            }
        }
    } else if constexpr (SRC_TYPE == kTypeIQ3_XXS) {
        const uint8_t* blk = src + b_idx * 98;
        const float d = h16_to_f32(rd_u16(blk));
        const uint8_t* qs = blk + 2 + ib * 8;
        const uint32_t aux = rd_u32(blk + 66 + ib * 4);
        if (ib == 0) { out.d_super = d * 0.5f; out.reserved = 0u; }
        out.sc[ib] = static_cast<uint8_t>(1u + 2u * (aux >> 28));
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint8_t sb = __ldg(&iqtab_r4::ksigns_iq2xs[(aux >> (7 * l)) & 127u]);
            const uint32_t g0 = __ldg(&iqtab_r4::iq3xxs_grid[__ldg(qs + l * 2 + 0)]);
            const uint32_t g1 = __ldg(&iqtab_r4::iq3xxs_grid[__ldg(qs + l * 2 + 1)]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint8_t v0 = static_cast<uint8_t>((g0 >> (8 * j)) & 0xFFu);
                const uint8_t v1 = static_cast<uint8_t>((g1 >> (8 * j)) & 0xFFu);
                q[l * 8 + j]     = static_cast<uint8_t>((v0 >> 3) | ((sb & (1u << j)) ? 8u : 0u));
                q[l * 8 + j + 4] = static_cast<uint8_t>((v1 >> 3) | ((sb & (1u << (j + 4))) ? 8u : 0u));
            }
        }
    } else if constexpr (SRC_TYPE == kTypeIQ3_S) {
        const uint8_t* blk = src + b_idx * 110;
        const float d = h16_to_f32(rd_u16(blk));
        const uint8_t* qs = blk + 2 + ib * 8;
        const uint8_t hb = __ldg(blk + 66 + ib);
        const uint8_t* sgn = blk + 74 + ib * 4;
        const uint8_t scb = __ldg(blk + 106 + (ib >> 1));
        const uint8_t sc4 = (ib & 1) ? (scb >> 4) : (scb & 0x0Fu);
        if (ib == 0) { out.d_super = d; out.reserved = 0u; }
        out.sc[ib] = static_cast<uint8_t>(1u + 2u * sc4);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t i0 = static_cast<uint32_t>(__ldg(qs + l * 2 + 0)) | ((static_cast<uint32_t>(hb) << (8 - 2 * l)) & 256u);
            const uint32_t i1 = static_cast<uint32_t>(__ldg(qs + l * 2 + 1)) | ((static_cast<uint32_t>(hb) << (7 - 2 * l)) & 256u);
            const uint32_t g0 = __ldg(&iqtab_r4::iq3s_grid[i0]);
            const uint32_t g1 = __ldg(&iqtab_r4::iq3s_grid[i1]);
            const uint8_t sb = __ldg(sgn + l);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint8_t v0 = static_cast<uint8_t>((g0 >> (8 * j)) & 0xFFu);
                const uint8_t v1 = static_cast<uint8_t>((g1 >> (8 * j)) & 0xFFu);
                q[l * 8 + j]     = static_cast<uint8_t>(((v0 - 1u) >> 1) | ((sb & (1u << j)) ? 8u : 0u));
                q[l * 8 + j + 4] = static_cast<uint8_t>(((v1 - 1u) >> 1) | ((sb & (1u << (j + 4))) ? 8u : 0u));
            }
        }
    }

    r4_pack_sub32(reinterpret_cast<uint32_t*>(out.qs + ib * 16), q);
}

template <R4Mode MODE>
__device__ __forceinline__ int r4_decode_nib4(uint32_t nib4) {
    if constexpr (MODE == kR4Iq2_32 || MODE == kR4Iq2_16) {
        // 1-cycle zero-LUT decode of 4 signed IQ2 values: {-43, -25, -8, +8, +25, +43}.
        return static_cast<int>(__byte_perm(0x08F8E7D5u, 0x00002B19u, nib4));
    } else if constexpr (MODE == kR4Iq3Xxs32) {
        const uint32_t idx = nib4 & 0x7777u;
        const uint32_t pos = __byte_perm(0x0E0A0602u, 0x1F1A1612u, idx);
        const uint32_t neg = __byte_perm(0xF2F6FAFEu, 0xE1E6EAEEu, idx);
        const uint32_t msk = __byte_perm(0x00000000u, 0xFFFFFFFFu, (nib4 >> 1) & 0x4444u);
        return static_cast<int>((pos & ~msk) | (neg & msk));
    } else {
        // kR4Iq3S32: +/-{1, 3, 5, 7, 9, 11, 13, 15}
        const uint32_t idx = nib4 & 0x7777u;
        const uint32_t pos = __byte_perm(0x07050301u, 0x0F0D0B09u, idx);
        const uint32_t neg = __byte_perm(0xF9FBFDFFu, 0xF1F3F5F7u, idx);
        const uint32_t msk = __byte_perm(0x00000000u, 0xFFFFFFFFu, (nib4 >> 1) & 0x4444u);
        return static_cast<int>((pos & ~msk) | (neg & msk));
    }
}

template <R4Mode MODE, int NC, int R>
__global__ void __launch_bounds__(128, 4) k_mmvq_r4_v2(
    const RepackR4Block* __restrict__ w_r4, const char* __restrict__ x_q8, float* __restrict__ y,
    int n_in, int n_out, int ncols, std::size_t x_row_bytes) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int nchunk = (ncols + NC - 1) / NC;
    const int chunk = static_cast<int>(blockIdx.x) % nchunk;
    const int rblk = static_cast<int>(blockIdx.x) / nchunk;
    const int row0 = (rblk * 4 + warp) * R;
    if (row0 >= n_out) return;

    const int c0 = chunk * NC;
    const int nc = min(NC, ncols - c0);
    const char* xb = x_q8 + static_cast<std::size_t>(c0) * x_row_bytes;
    const int nsb = n_in >> 8;

    // 8 lanes per superblock (ib = 0..7) x 4 superblocks per warp iteration!
    const int ib = lane & 7;
    const int sb_off = lane >> 3;

    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int j = 0; j < NC; ++j) acc[r][j] = 0.0f;

#pragma unroll 1
    for (int sb = sb_off; sb < nsb; sb += 4) {
        const std::size_t blk_i = static_cast<std::size_t>(8 * sb + ib);
        const std::size_t q_off = blk_i * 32u;
        const std::size_t d_off = static_cast<std::size_t>(n_in) + blk_i * 4u;

        if constexpr (NC <= 2) {
            // For NC=1..2 preload activation (9..18 regs), stream R=4 rows -> max reuse, ~48 regs!
            int4 xa0[NC], xa1[NC];
            float da[NC];
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const char* xc = xb + static_cast<std::size_t>(j) * x_row_bytes;
                    xa0[j] = __ldg(reinterpret_cast<const int4*>(xc + q_off));
                    xa1[j] = __ldg(reinterpret_cast<const int4*>(xc + q_off + 16));
                    da[j]  = __ldg(reinterpret_cast<const float*>(xc + d_off));
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int rr = min(row0 + r, n_out - 1);
                const RepackR4Block* blk = w_r4 + static_cast<std::size_t>(rr) * static_cast<std::size_t>(nsb) + sb;
                const float d_sup = __ldg(&blk->d_super);
                const uint8_t scb = __ldg(&blk->sc[ib]);
                const uint4 q4 = __ldg(reinterpret_cast<const uint4*>(blk->qs + ib * 16));
                const int w0 = r4_decode_nib4<MODE>(q4.x & 0xFFFFu);
                const int w1 = r4_decode_nib4<MODE>(q4.y & 0xFFFFu);
                const int w2 = r4_decode_nib4<MODE>(q4.z & 0xFFFFu);
                const int w3 = r4_decode_nib4<MODE>(q4.w & 0xFFFFu);
                const int w4 = r4_decode_nib4<MODE>(q4.x >> 16);
                const int w5 = r4_decode_nib4<MODE>(q4.y >> 16);
                const int w6 = r4_decode_nib4<MODE>(q4.z >> 16);
                const int w7 = r4_decode_nib4<MODE>(q4.w >> 16);
                if constexpr (MODE == kR4Iq2_16) {
                    const float db0 = __fmul_rn(d_sup, static_cast<float>(1 + 2 * static_cast<int>(scb & 0x0Fu)));
                    const float db1 = __fmul_rn(d_sup, static_cast<float>(1 + 2 * static_cast<int>(scb >> 4)));
#pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        if (j < nc) {
                            int s0 = dp4a_v2(w0, xa0[j].x, 0);
                            s0 = dp4a_v2(w1, xa0[j].y, s0);
                            s0 = dp4a_v2(w2, xa0[j].z, s0);
                            s0 = dp4a_v2(w3, xa0[j].w, s0);
                            int s1 = dp4a_v2(w4, xa1[j].x, 0);
                            s1 = dp4a_v2(w5, xa1[j].y, s1);
                            s1 = dp4a_v2(w6, xa1[j].z, s1);
                            s1 = dp4a_v2(w7, xa1[j].w, s1);
                            acc[r][j] = __fmaf_rn(static_cast<float>(s0), __fmul_rn(db0, da[j]), acc[r][j]);
                            acc[r][j] = __fmaf_rn(static_cast<float>(s1), __fmul_rn(db1, da[j]), acc[r][j]);
                        }
                    }
                } else {
                    const float db = __fmul_rn(d_sup, static_cast<float>(static_cast<int>(scb)));
#pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        if (j < nc) {
                            int s0 = dp4a_v2(w0, xa0[j].x, 0);
                            s0 = dp4a_v2(w1, xa0[j].y, s0);
                            s0 = dp4a_v2(w2, xa0[j].z, s0);
                            s0 = dp4a_v2(w3, xa0[j].w, s0);
                            s0 = dp4a_v2(w4, xa1[j].x, s0);
                            s0 = dp4a_v2(w5, xa1[j].y, s0);
                            s0 = dp4a_v2(w6, xa1[j].z, s0);
                            s0 = dp4a_v2(w7, xa1[j].w, s0);
                            acc[r][j] = __fmaf_rn(static_cast<float>(s0), __fmul_rn(db, da[j]), acc[r][j]);
                        }
                    }
                }
            }
        } else {
            // For NC=4..8: decode 1 row's 8 weight words ONCE, stream activation columns from L1 (saves 56 regs -> 0 B spills!).
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int rr = min(row0 + r, n_out - 1);
                const RepackR4Block* blk = w_r4 + static_cast<std::size_t>(rr) * static_cast<std::size_t>(nsb) + sb;
                const float d_sup = __ldg(&blk->d_super);
                const uint8_t scb = __ldg(&blk->sc[ib]);
                const uint4 q4 = __ldg(reinterpret_cast<const uint4*>(blk->qs + ib * 16));
                const int w0 = r4_decode_nib4<MODE>(q4.x & 0xFFFFu);
                const int w1 = r4_decode_nib4<MODE>(q4.y & 0xFFFFu);
                const int w2 = r4_decode_nib4<MODE>(q4.z & 0xFFFFu);
                const int w3 = r4_decode_nib4<MODE>(q4.w & 0xFFFFu);
                const int w4 = r4_decode_nib4<MODE>(q4.x >> 16);
                const int w5 = r4_decode_nib4<MODE>(q4.y >> 16);
                const int w6 = r4_decode_nib4<MODE>(q4.z >> 16);
                const int w7 = r4_decode_nib4<MODE>(q4.w >> 16);
                if constexpr (MODE == kR4Iq2_16) {
                    const float db0 = __fmul_rn(d_sup, static_cast<float>(1 + 2 * static_cast<int>(scb & 0x0Fu)));
                    const float db1 = __fmul_rn(d_sup, static_cast<float>(1 + 2 * static_cast<int>(scb >> 4)));
#pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        if (j < nc) {
                            const char* xc = xb + static_cast<std::size_t>(j) * x_row_bytes;
                            const int4 xa0 = __ldg(reinterpret_cast<const int4*>(xc + q_off));
                            const int4 xa1 = __ldg(reinterpret_cast<const int4*>(xc + q_off + 16));
                            const float da = __ldg(reinterpret_cast<const float*>(xc + d_off));
                            int s0 = dp4a_v2(w0, xa0.x, 0);
                            s0 = dp4a_v2(w1, xa0.y, s0);
                            s0 = dp4a_v2(w2, xa0.z, s0);
                            s0 = dp4a_v2(w3, xa0.w, s0);
                            int s1 = dp4a_v2(w4, xa1.x, 0);
                            s1 = dp4a_v2(w5, xa1.y, s1);
                            s1 = dp4a_v2(w6, xa1.z, s1);
                            s1 = dp4a_v2(w7, xa1.w, s1);
                            acc[r][j] = __fmaf_rn(static_cast<float>(s0), __fmul_rn(db0, da), acc[r][j]);
                            acc[r][j] = __fmaf_rn(static_cast<float>(s1), __fmul_rn(db1, da), acc[r][j]);
                        }
                    }
                } else {
                    const float db = __fmul_rn(d_sup, static_cast<float>(static_cast<int>(scb)));
#pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        if (j < nc) {
                            const char* xc = xb + static_cast<std::size_t>(j) * x_row_bytes;
                            const int4 xa0 = __ldg(reinterpret_cast<const int4*>(xc + q_off));
                            const int4 xa1 = __ldg(reinterpret_cast<const int4*>(xc + q_off + 16));
                            const float da = __ldg(reinterpret_cast<const float*>(xc + d_off));
                            int s0 = dp4a_v2(w0, xa0.x, 0);
                            s0 = dp4a_v2(w1, xa0.y, s0);
                            s0 = dp4a_v2(w2, xa0.z, s0);
                            s0 = dp4a_v2(w3, xa0.w, s0);
                            s0 = dp4a_v2(w4, xa1.x, s0);
                            s0 = dp4a_v2(w5, xa1.y, s0);
                            s0 = dp4a_v2(w6, xa1.z, s0);
                            s0 = dp4a_v2(w7, xa1.w, s0);
                            acc[r][j] = __fmaf_rn(static_cast<float>(s0), __fmul_rn(db, da), acc[r][j]);
                        }
                    }
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const float v = butterfly_sum(acc[r][j]);
            if (lane == 0 && j < nc && row0 + r < n_out) {
                y[static_cast<std::size_t>(c0 + j) * static_cast<std::size_t>(n_out) + (row0 + r)] = v;
            }
        }
    }
}

template <R4Mode MODE>
void launch_r4_nc(const RepackR4Block* w_r4, const char* x_q8, float* y,
                  int n_in, int n_out, int ncols, std::size_t row_b, cudaStream_t st) {
    auto go = [&](auto nc_tag, auto r_tag) {
        constexpr int NC = decltype(nc_tag)::value;
        constexpr int R = decltype(r_tag)::value;
        const int nchunk = (ncols + NC - 1) / NC;
        const unsigned grid = static_cast<unsigned>(((n_out + 4 * R - 1) / (4 * R)) * nchunk);
        k_mmvq_r4_v2<MODE, NC, R><<<grid, 128, 0, st>>>(w_r4, x_q8, y, n_in, n_out, ncols, row_b);
    };
    if (ncols == 1)      go(std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{});
    else if (ncols <= 2) go(std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{});
    else if (ncols <= 4) go(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
    else                 go(std::integral_constant<int, 8>{}, std::integral_constant<int, 1>{});
}

}  // namespace

// ===============================================================================================================
// Public API Implementations
// ===============================================================================================================

bool dense_pack_q8_0_gpu(const void* raw_q8_0, const DenseQ8Packed& dst, void* stream) {
    if (!raw_q8_0 || !stream || dst.n_in <= 0 || (dst.n_in & 31) != 0 || dst.n_out <= 0) return false;
    const int64_t total_blocks = static_cast<int64_t>(dst.n_out) * static_cast<int64_t>(dst.n_in / 32);
    const unsigned grid = static_cast<unsigned>((total_blocks + 255) / 256);
    if (dst.tiles != nullptr && (dst.n_in & 255) == 0) {
        k_pack_q8_0_tiles<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
            static_cast<const uint8_t*>(raw_q8_0), dst.tiles, total_blocks);
    } else if (dst.qs != nullptr && dst.scales_f16 != nullptr) {
        k_pack_q8_0<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
            static_cast<const uint8_t*>(raw_q8_0), dst.qs, static_cast<__half*>(dst.scales_f16), total_blocks);
    } else {
        return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

bool dense_pack_q6_k_gpu(const void* raw_q6_k, const DenseQ6Packed& dst, void* stream) {
    if (!raw_q6_k || !dst.ql || !dst.qh || !dst.scales || !dst.d_f16 || !stream ||
        dst.n_in <= 0 || (dst.n_in & 255) != 0 || dst.n_out <= 0)
        return false;
    const int64_t total_sb = static_cast<int64_t>(dst.n_out) * static_cast<int64_t>(dst.n_in / 256);
    const unsigned grid = static_cast<unsigned>((total_sb + 255) / 256);
    k_pack_q6_k<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(raw_q6_k), dst.ql, dst.qh, dst.scales,
        static_cast<__half*>(dst.d_f16), total_sb);
    return cudaGetLastError() == cudaSuccess;
}

bool dense_pack_q4_k_gpu(const void* raw_q4_k, const DenseQ4Packed& dst, void* stream) {
    if (!raw_q4_k || !dst.qs || !dst.sc_m || !dst.dm_f16x2 || !stream ||
        dst.n_in <= 0 || (dst.n_in & 255) != 0 || dst.n_out <= 0)
        return false;
    const int64_t total_sb = static_cast<int64_t>(dst.n_out) * static_cast<int64_t>(dst.n_in / 256);
    const unsigned grid = static_cast<unsigned>((total_sb + 255) / 256);
    k_pack_q4_k<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(raw_q4_k), dst.qs, dst.sc_m,
        static_cast<__half2*>(dst.dm_f16x2), total_sb);
    return cudaGetLastError() == cudaSuccess;
}

bool dense_mmvq_q8_packed(const DenseQ8Packed& w, const void* x_q8, float* y, int ncols, void* stream) {
    if (!x_q8 || !y || !stream || w.n_in <= 0 || (w.n_in & 31) != 0 || w.n_out <= 0 || ncols < 1)
        return false;
    const std::size_t rb = act_row_size(w.n_in);
    const auto st = static_cast<cudaStream_t>(stream);
    const auto* x = static_cast<const char*>(x_q8);
    if (w.tiles != nullptr && (w.n_in & 255) == 0) {
        if (ncols == 1) {
            const unsigned grid = static_cast<unsigned>((w.n_out + 15) / 16);
            k_mmvq_q8_tiles<1, 4><<<grid, 128, 0, st>>>(w.tiles, x, y, w.n_in, w.n_out, ncols, rb);
        } else if (ncols <= 2) {
            const unsigned grid = static_cast<unsigned>(((w.n_out + 15) / 16) * ((ncols + 1) / 2));
            k_mmvq_q8_tiles<2, 4><<<grid, 128, 0, st>>>(w.tiles, x, y, w.n_in, w.n_out, ncols, rb);
        } else if (ncols <= 4) {
            const unsigned grid = static_cast<unsigned>(((w.n_out + 7) / 8) * ((ncols + 3) / 4));
            k_mmvq_q8_tiles<4, 2><<<grid, 128, 0, st>>>(w.tiles, x, y, w.n_in, w.n_out, ncols, rb);
        } else {
            const unsigned grid = static_cast<unsigned>(((w.n_out + 7) / 8) * ((ncols + 7) / 8));
            k_mmvq_q8_tiles<8, 2><<<grid, 128, 0, st>>>(w.tiles, x, y, w.n_in, w.n_out, ncols, rb);
        }
    } else if (w.qs != nullptr && w.scales_f16 != nullptr) {
        const auto* sc = static_cast<const __half*>(w.scales_f16);
        if (ncols == 1) {
            const unsigned grid = static_cast<unsigned>((w.n_out + 15) / 16);
            k_mmvq_q8_packed<1, 4><<<grid, 128, 0, st>>>(w.qs, sc, x, y, w.n_in, w.n_out, ncols, rb);
        } else if (ncols <= 2) {
            const unsigned grid = static_cast<unsigned>(((w.n_out + 15) / 16) * ((ncols + 1) / 2));
            k_mmvq_q8_packed<2, 4><<<grid, 128, 0, st>>>(w.qs, sc, x, y, w.n_in, w.n_out, ncols, rb);
        } else if (ncols <= 4) {
            const unsigned grid = static_cast<unsigned>(((w.n_out + 7) / 8) * ((ncols + 3) / 4));
            k_mmvq_q8_packed<4, 2><<<grid, 128, 0, st>>>(w.qs, sc, x, y, w.n_in, w.n_out, ncols, rb);
        } else {
            const unsigned grid = static_cast<unsigned>(((w.n_out + 7) / 8) * ((ncols + 7) / 8));
            k_mmvq_q8_packed<8, 2><<<grid, 128, 0, st>>>(w.qs, sc, x, y, w.n_in, w.n_out, ncols, rb);
        }
    } else {
        return false;
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    g_q8_packed_calls.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool dense_mmvq_q6_packed(const DenseQ6Packed& w, const void* x_q8, float* y, int ncols, void* stream) {
    if (!w.ql || !w.qh || !w.scales || !w.d_f16 || !x_q8 || !y || !stream ||
        w.n_in <= 0 || (w.n_in & 255) != 0 || w.n_out <= 0 || ncols < 1)
        return false;
    const std::size_t rb = act_row_size(w.n_in);
    const auto st = static_cast<cudaStream_t>(stream);
    const auto* d = static_cast<const __half*>(w.d_f16);
    const auto* x = static_cast<const char*>(x_q8);
    if (ncols == 1) {
        const unsigned grid = static_cast<unsigned>((w.n_out + 15) / 16);
        k_mmvq_q6_packed<1, 4><<<grid, 128, 0, st>>>(w.ql, w.qh, w.scales, d, x, y, w.n_in, w.n_out, ncols, rb);
    } else if (ncols <= 2) {
        const unsigned grid = static_cast<unsigned>(((w.n_out + 15) / 16) * ((ncols + 1) / 2));
        k_mmvq_q6_packed<2, 4><<<grid, 128, 0, st>>>(w.ql, w.qh, w.scales, d, x, y, w.n_in, w.n_out, ncols, rb);
    } else if (ncols <= 4) {
        const unsigned grid = static_cast<unsigned>(((w.n_out + 7) / 8) * ((ncols + 3) / 4));
        k_mmvq_q6_packed<4, 2><<<grid, 128, 0, st>>>(w.ql, w.qh, w.scales, d, x, y, w.n_in, w.n_out, ncols, rb);
    } else {
        const unsigned grid = static_cast<unsigned>(((w.n_out + 7) / 8) * ((ncols + 7) / 8));
        k_mmvq_q6_packed<8, 2><<<grid, 128, 0, st>>>(w.ql, w.qh, w.scales, d, x, y, w.n_in, w.n_out, ncols, rb);
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    g_q6_packed_calls.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool dense_mmvq_q4_packed(const DenseQ4Packed& w, const void* x_q8, float* y, int ncols, void* stream) {
    if (!w.qs || !w.sc_m || !w.dm_f16x2 || !x_q8 || !y || !stream ||
        w.n_in <= 0 || (w.n_in & 255) != 0 || w.n_out <= 0 || ncols < 1)
        return false;
    const std::size_t rb = act_row_size(w.n_in);
    const std::size_t dsz = row_dsz(w.n_in);
    const auto st = static_cast<cudaStream_t>(stream);
    const auto* dm = static_cast<const __half2*>(w.dm_f16x2);
    const auto* x = static_cast<const char*>(x_q8);
    if (ncols == 1) {
        const unsigned grid = static_cast<unsigned>((w.n_out + 15) / 16);
        k_mmvq_q4_packed<1, 4><<<grid, 128, 0, st>>>(w.qs, w.sc_m, dm, x, y, w.n_in, w.n_out, ncols, rb, dsz);
    } else if (ncols <= 2) {
        const unsigned grid = static_cast<unsigned>(((w.n_out + 15) / 16) * ((ncols + 1) / 2));
        k_mmvq_q4_packed<2, 4><<<grid, 128, 0, st>>>(w.qs, w.sc_m, dm, x, y, w.n_in, w.n_out, ncols, rb, dsz);
    } else if (ncols <= 4) {
        const unsigned grid = static_cast<unsigned>(((w.n_out + 7) / 8) * ((ncols + 3) / 4));
        k_mmvq_q4_packed<4, 2><<<grid, 128, 0, st>>>(w.qs, w.sc_m, dm, x, y, w.n_in, w.n_out, ncols, rb, dsz);
    } else {
        const unsigned grid = static_cast<unsigned>(((w.n_out + 7) / 8) * ((ncols + 7) / 8));
        k_mmvq_q4_packed<8, 2><<<grid, 128, 0, st>>>(w.qs, w.sc_m, dm, x, y, w.n_in, w.n_out, ncols, rb, dsz);
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    g_q4_packed_calls.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool hc_pre_norm_q8_v2(const float* x, const void* fn, int fn_type,
                       const float* scale, const float* base, const float* norm_w,
                       int hidden, int n_tok, int n_out, float rms_eps, float hc_eps, float magnitude,
                       void* scratch, float* mixes_out, float* post_out, float* reduced_out,
                       void* q8_out, void* stream) {
    if (!x || !fn || !scale || !base || !scratch || !reduced_out || !stream) return false;
    if ((fn_type != kTypeF32 && fn_type != kTypeBF16) || n_tok < 1 || n_tok > 16 ||
        (n_out != 4 && n_out != 8) || hidden <= 0 || (hidden & 31) != 0 || hidden > 4096)
        return false;
    const int hc_width = hidden * 4;
    const auto st = static_cast<cudaStream_t>(stream);
    float* partials = static_cast<float*>(scratch);
    if (fn_type == kTypeBF16) {
        k_hc_pre_partial_v2<true><<<dim3(kHcV2Splits, static_cast<unsigned>(n_tok)), 128, 0, st>>>(
            x, fn, partials, hc_width, n_out);
    } else {
        k_hc_pre_partial_v2<false><<<dim3(kHcV2Splits, static_cast<unsigned>(n_tok)), 128, 0, st>>>(
            x, fn, partials, hc_width, n_out);
    }
    k_hc_pre_finish_norm_q8_v2<<<static_cast<unsigned>(n_tok), 512, 0, st>>>(
        x, partials, scale, base, norm_w, mixes_out, post_out, reduced_out, static_cast<char*>(q8_out),
        hidden, n_out, rms_eps, hc_eps, magnitude, act_row_size(hidden), row_dsz(hidden));
    if (cudaGetLastError() != cudaSuccess) return false;
    g_hc_pre_v2_calls.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool hc_reduce_norm_prefill_v2(const float* x, const float* mixes, const float* scale, const float* base,
                               const float* norm_w, int hidden, int n_tok, int n_out,
                               float rms_eps, float hc_eps, float magnitude,
                               float* post_out, float* reduced_out, void* q8_out_opt, void* stream) {
    if (!x || !mixes || !scale || !base || !reduced_out || !stream) return false;
    if (n_tok < 1 || hidden <= 0 || (hidden & 31) != 0 || hidden > 4096) return false;
    k_hc_reduce_norm_prefill_v2<<<static_cast<unsigned>(n_tok), 512, 0, static_cast<cudaStream_t>(stream)>>>(
        x, mixes, scale, base, norm_w, post_out, reduced_out, static_cast<char*>(q8_out_opt),
        hidden, n_out, rms_eps, hc_eps, magnitude, act_row_size(hidden), row_dsz(hidden));
    if (cudaGetLastError() != cudaSuccess) return false;
    g_hc_pre_v2_calls.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool hc_post_rms_v2(const float* y, const float* norm_w, const float* residual, const float* post,
                    int hidden, int n_tok, float rms_eps, float* out, void* stream) {
    if (!y || !residual || !post || !out || !stream || n_tok < 1 || hidden <= 0 || (hidden & 3) != 0) return false;
    k_hc_post_rms_v2<false><<<static_cast<unsigned>(n_tok), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        y, norm_w, residual, post, out, hidden, rms_eps);
    if (cudaGetLastError() != cudaSuccess) return false;
    g_hc_post_v2_calls.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool hc_post_rms_bf16_v2(const float* y, const float* norm_w, const std::uint16_t* residual_bf16,
                         const float* post, int hidden, int n_tok, float rms_eps,
                         std::uint16_t* out_bf16, void* stream) {
    if (!y || !residual_bf16 || !post || !out_bf16 || !stream || n_tok < 1 || hidden <= 0 || (hidden & 3) != 0)
        return false;
    k_hc_post_rms_v2<true><<<static_cast<unsigned>(n_tok), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        y, norm_w, residual_bf16, post, out_bf16, hidden, rms_eps);
    if (cudaGetLastError() != cudaSuccess) return false;
    g_hc_post_v2_calls.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool hc_state_f32_to_bf16(const float* src_f32, std::uint16_t* dst_bf16, std::size_t n_elems, void* stream) {
    if (!src_f32 || !dst_bf16 || !stream || (n_elems & 3u) != 0u) return false;
    if (n_elems == 0) return true;
    const std::size_t n4 = n_elems >> 2;
    const unsigned grid = static_cast<unsigned>((n4 + 255u) / 256u);
    k_f32_to_bf16<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(src_f32, dst_bf16, n4);
    return cudaGetLastError() == cudaSuccess;
}

bool hc_state_bf16_to_f32(const std::uint16_t* src_bf16, float* dst_f32, std::size_t n_elems, void* stream) {
    if (!src_bf16 || !dst_f32 || !stream || (n_elems & 3u) != 0u) return false;
    if (n_elems == 0) return true;
    const std::size_t n4 = n_elems >> 2;
    const unsigned grid = static_cast<unsigned>((n4 + 255u) / 256u);
    k_bf16_to_f32<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(src_bf16, dst_f32, n4);
    return cudaGetLastError() == cudaSuccess;
}

bool hc_transition_fused_v2(const float* y_attn, const float* post_attn_norm_w,
                            const float* residual_in, const float* post_attn_gates,
                            const void* ffn_hc_fn, int ffn_hc_fn_type,
                            const float* ffn_hc_scale, const float* ffn_hc_base,
                            const float* ffn_norm_w,
                            int hidden, int n_tok, int n_out,
                            float rms_eps, float hc_eps, float magnitude,
                            float* next_state_out, float* ffn_mixes_out,
                            float* ffn_post_out, float* ffn_reduced_out,
                            void* ffn_q8_out, void* stream) {
    if (!y_attn || !residual_in || !post_attn_gates || !ffn_hc_fn || !ffn_hc_scale ||
        !ffn_hc_base || !next_state_out || !ffn_reduced_out || !stream) return false;
    if ((ffn_hc_fn_type != kTypeF32 && ffn_hc_fn_type != kTypeBF16) ||
        n_tok < 1 || n_tok > 16 || (n_out != 4 && n_out != 8) ||
        hidden <= 0 || (hidden & 31) != 0 || hidden > 4096) return false;
    const auto st = static_cast<cudaStream_t>(stream);
    const std::size_t rb = act_row_size(hidden);
    const std::size_t dsz = row_dsz(hidden);
    if (ffn_hc_fn_type == kTypeBF16) {
        k_hc_transition_512<true><<<static_cast<unsigned>(n_tok), 512, 0, st>>>(
            y_attn, post_attn_norm_w, residual_in, post_attn_gates,
            ffn_hc_fn, ffn_hc_scale, ffn_hc_base, ffn_norm_w,
            next_state_out, ffn_mixes_out, ffn_post_out, ffn_reduced_out,
            static_cast<char*>(ffn_q8_out), hidden, n_out, rms_eps, hc_eps, magnitude, rb, dsz);
    } else {
        k_hc_transition_512<false><<<static_cast<unsigned>(n_tok), 512, 0, st>>>(
            y_attn, post_attn_norm_w, residual_in, post_attn_gates,
            ffn_hc_fn, ffn_hc_scale, ffn_hc_base, ffn_norm_w,
            next_state_out, ffn_mixes_out, ffn_post_out, ffn_reduced_out,
            static_cast<char*>(ffn_q8_out), hidden, n_out, rms_eps, hc_eps, magnitude, rb, dsz);
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    g_hc_transition_v2_calls.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool repack_iq_to_r4_v2(int src_gguf_type, const void* src_raw, RepackR4Block* dst_r4,
                        std::int64_t total_blocks, void* stream) {
    if (!src_raw || !dst_r4 || !stream || total_blocks <= 0) return false;
    const unsigned grid = static_cast<unsigned>((total_blocks * 8 + 255) / 256);
    const auto st = static_cast<cudaStream_t>(stream);
    const auto* src = static_cast<const uint8_t*>(src_raw);
    switch (src_gguf_type) {
        case kTypeIQ2_XXS: k_repack_iq_to_r4_v2<kTypeIQ2_XXS><<<grid, 256, 0, st>>>(src, dst_r4, total_blocks); break;
        case kTypeIQ2_XS:  k_repack_iq_to_r4_v2<kTypeIQ2_XS><<<grid, 256, 0, st>>>(src, dst_r4, total_blocks); break;
        case kTypeIQ2_S:   k_repack_iq_to_r4_v2<kTypeIQ2_S><<<grid, 256, 0, st>>>(src, dst_r4, total_blocks); break;
        case kTypeIQ3_XXS: k_repack_iq_to_r4_v2<kTypeIQ3_XXS><<<grid, 256, 0, st>>>(src, dst_r4, total_blocks); break;
        case kTypeIQ3_S:   k_repack_iq_to_r4_v2<kTypeIQ3_S><<<grid, 256, 0, st>>>(src, dst_r4, total_blocks); break;
        default: return false;
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    g_r4_repack_blocks.fetch_add(static_cast<uint64_t>(total_blocks), std::memory_order_relaxed);
    return true;
}

bool mmvq_r4_v2(R4Mode mode, const RepackR4Block* w_r4, const void* x_q8, float* y,
                int n_in, int n_out, int ncols, void* stream) {
    if (!w_r4 || !x_q8 || !y || !stream || n_in <= 0 || (n_in & 255) != 0 || n_out <= 0 || ncols < 1) return false;
    const std::size_t rb = act_row_size(n_in);
    const auto st = static_cast<cudaStream_t>(stream);
    const auto* x = static_cast<const char*>(x_q8);
    switch (mode) {
        case kR4Iq2_32:   launch_r4_nc<kR4Iq2_32>(w_r4, x, y, n_in, n_out, ncols, rb, st); break;
        case kR4Iq2_16:   launch_r4_nc<kR4Iq2_16>(w_r4, x, y, n_in, n_out, ncols, rb, st); break;
        case kR4Iq3Xxs32: launch_r4_nc<kR4Iq3Xxs32>(w_r4, x, y, n_in, n_out, ncols, rb, st); break;
        case kR4Iq3S32:   launch_r4_nc<kR4Iq3S32>(w_r4, x, y, n_in, n_out, ncols, rb, st); break;
        default: return false;
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    g_r4_mmvq_calls.fetch_add(1, std::memory_order_relaxed);
    return true;
}

DensePackedHcV2Stats dense_packed_hc_v2_stats() noexcept {
    return DensePackedHcV2Stats{
        g_q8_packed_calls.load(std::memory_order_relaxed),
        g_q6_packed_calls.load(std::memory_order_relaxed),
        g_q4_packed_calls.load(std::memory_order_relaxed),
        g_hc_pre_v2_calls.load(std::memory_order_relaxed),
        g_hc_post_v2_calls.load(std::memory_order_relaxed),
        g_hc_transition_v2_calls.load(std::memory_order_relaxed),
        g_r4_repack_blocks.load(std::memory_order_relaxed),
        g_r4_mmvq_calls.load(std::memory_order_relaxed),
    };
}

void dense_packed_hc_v2_stats_reset() noexcept {
    g_q8_packed_calls.store(0, std::memory_order_relaxed);
    g_q6_packed_calls.store(0, std::memory_order_relaxed);
    g_q4_packed_calls.store(0, std::memory_order_relaxed);
    g_hc_pre_v2_calls.store(0, std::memory_order_relaxed);
    g_hc_post_v2_calls.store(0, std::memory_order_relaxed);
    g_hc_transition_v2_calls.store(0, std::memory_order_relaxed);
    g_r4_repack_blocks.store(0, std::memory_order_relaxed);
    g_r4_mmvq_calls.store(0, std::memory_order_relaxed);
}

}  // namespace strata::hy4_flash::own
