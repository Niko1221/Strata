// moe_tc_kq_w64.cuh - Spec K7-2: Blackwell sm_120 (sm_80+) O(1) tile-split Swap-AB INT8 Tensor Core
// grouped MoE for K-quant experts (Q4_K=12, Q5_K=13, Q6_K=14) at wide verify / batch windows (T=16..64).
//
// Design:
//   1. `moe_tc_kq_build_tiles_kernel`: 1-CTA deterministic prefix sum over active groups [0..n_groups),
//      splitting each group into BN=16 token tiles into scratch-resident `tile_desc[]` (and optional
//      compact `cold_grp_idx[]` for hot/cold modes; 0 extra VRAM, 0 global atomics, 100% CUDA-Graph safe).
//   2. `moe_tc_kq_gu_kernel<TG>`: 128-thread (4-warp) persistent Swap-AB INT8 TC kernel computing
//      32 gate + 32 up rows x <=16 tokens per tile (mma.m16n8k32 for Q4_K/Q5_K, m16n8k16 for Q6_K),
//      using 128-bit L2-coherent cp.async.cg weight staging (double-buffered for Q4_K/Q5_K),
//      0-bank-conflict XOR-swizzled s_xq4 + half2 s_dx, skipping the 2nd N-tile when r_cnt <= 8,
//      followed by union-shared SMEM SwiGLU + Q8_1 quantization written directly to `hq`.
//   3. `moe_tc_kq_down_kernel<TD>`: 128-thread (4-warp) persistent Swap-AB INT8 TC kernel computing
//      64 output rows x <=16 tokens per tile with 128-bit cp.async.cg staging (aligned 224 B slabs
//      for Q6_K with exact blob-edge fixup), XOR-swizzled s_xq4 + half2 s_dx, and coalesced float4
//      union-SMEM epilogue (lock-free, 0 atomicAdd, <=19 KiB SMEM, 0-ULP bitwise exact to base spec).
#pragma once

#if defined(STRATA_Q4_OPT) && STRATA_EXP_LAYOUTS && !defined(__HIPCC__) && (STRATA_VERIFY_MAX_T > 8)

#include "strata/core/sm120_series.hpp"
#include "strata/core/nv8211.hpp"

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr int kW64TcBN = 16;
constexpr int kW64TcQ4K = 12;
constexpr int kW64TcQ5K = 13;
constexpr int kW64TcQ6K = 14;

__device__ __forceinline__ float w64_tc_smem_fp16_b2(const uint8_t* p) {
    const uint16_t bits = *reinterpret_cast<const uint16_t*>(p);
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ uint32_t w64_tc_smem_ld32_b2(const uint8_t* p) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t) p16[0] | ((uint32_t) p16[1] << 16);
}

__device__ __forceinline__ void w64_tc_decode_k4_sc(const uint8_t* scales, int sb, float& sc, float& mn) {
    uint8_t s, m;
    if (sb < 4) {
        s = scales[sb] & 63u;
        m = scales[sb + 4] & 63u;
    } else {
        s = (scales[sb + 4] & 0x0Fu) | ((scales[sb - 4] >> 6) << 4);
        m = (scales[sb + 4] >> 4) | ((scales[sb] >> 6) << 4);
    }
    sc = (float) s;
    mn = (float) m;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void w64_tc_mma_m16n8k32(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void w64_tc_mma_m16n8k16(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
}
#endif

template <int GTYPE>
__device__ __forceinline__ constexpr int w64_tc_sb_bytes() {
    if constexpr (GTYPE == kW64TcQ4K) return 144;
    else if constexpr (GTYPE == kW64TcQ5K) return 176;
    else return 210;
}

template <int GTYPE>
__device__ __forceinline__ constexpr int w64_tc_sb_stride() {
    if constexpr (GTYPE == kW64TcQ4K) return 144;
    else if constexpr (GTYPE == kW64TcQ5K) return 176;
    else return 224;   // 14 x 16 B aligned cp.async.cg slab covering any 2-byte-aligned 210 B Q6_K superblock
}

// Stage 0: 1-CTA O(1) deterministic tile & compact cold-group descriptor builder (0 atomics, 0 extra VRAM).
// Packing per uint32_t tile_desc:
//   bits [0..4]   : r_cnt   (1..16)
//   bits [5..16]  : r_start (0..4095)
//   bits [17..28] : g       (0..4095)
// When `total_ncold_` and `cold_grp_idx_` are non-null (hot/cold modes), also emits compact cold group
// indices [0..total_ncold_[0]) for groups with 0 < cnt < min_cnt.
__global__ void __launch_bounds__(512) moe_tc_kq_build_tiles_kernel(
    const int32_t* grp_start_,
    const int32_t* n_groups_,
    int32_t* total_ntiles_,
    uint32_t* tile_desc_,
    int32_t* total_ncold_,
    int32_t* cold_grp_idx_,
    int max_groups,
    int max_tiles,
    int min_cnt) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    pdl_wait();
    pdl_trigger();   // wait before trigger (REVIEW-NV S4)
    const int32_t* STRATA_PDL_RESTRICT grp_start = grp_start_;
    const int32_t* STRATA_PDL_RESTRICT n_groups = n_groups_;
    int32_t* STRATA_PDL_RESTRICT total_ntiles = total_ntiles_;
    uint32_t* STRATA_PDL_RESTRICT tile_desc = tile_desc_;
    int32_t* STRATA_PDL_RESTRICT total_ncold = total_ncold_;
    int32_t* STRATA_PDL_RESTRICT cold_grp_idx = cold_grp_idx_;

    __shared__ int32_t s_warp_sum[16];
    __shared__ int32_t s_cold_sum[16];
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int ng = n_groups[0];
    if (ng < 0) ng = 0;
    if (ng > max_groups) ng = max_groups;
    if (ng > 512) ng = 512;

    int r0 = 0, cnt = 0, nt = 0, is_cold = 0;
    if (tid < ng) {
        r0 = grp_start[tid];
        const int r1 = grp_start[tid + 1];
        cnt = (r1 > r0) ? (r1 - r0) : 0;
        if (cnt >= min_cnt) {
            nt = (cnt + kW64TcBN - 1) / kW64TcBN;
        } else if (cnt > 0) {
            is_cold = 1;
        }
    }

    int val = nt;
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const int y = __shfl_up_sync(0xFFFFFFFFu, val, s);
        if (lane >= s) val += y;
    }
    if (lane == 31) s_warp_sum[warp] = val;

    int cval = is_cold;
    if (cold_grp_idx != nullptr) {
#pragma unroll
        for (int s = 1; s < 32; s <<= 1) {
            const int y = __shfl_up_sync(0xFFFFFFFFu, cval, s);
            if (lane >= s) cval += y;
        }
        if (lane == 31) s_cold_sum[warp] = cval;
    }
    __syncthreads();

    if (warp == 0) {
        int wv = (lane < 16) ? s_warp_sum[lane] : 0;
#pragma unroll
        for (int s = 1; s < 16; s <<= 1) {
            const int y = __shfl_up_sync(0xFFFFFFFFu, wv, s);
            if (lane >= s) wv += y;
        }
        if (lane < 16) s_warp_sum[lane] = wv;

        if (cold_grp_idx != nullptr) {
            int cw = (lane < 16) ? s_cold_sum[lane] : 0;
#pragma unroll
            for (int s = 1; s < 16; s <<= 1) {
                const int y = __shfl_up_sync(0xFFFFFFFFu, cw, s);
                if (lane >= s) cw += y;
            }
            if (lane < 16) s_cold_sum[lane] = cw;
        }
    }
    __syncthreads();

    const int base = (warp > 0) ? s_warp_sum[warp - 1] : 0;
    const int excl = base + val - nt;
    if (tid == 511) {
        const int tot = base + val;
        total_ntiles[0] = (tot < max_tiles) ? tot : max_tiles;
        if (total_ncold != nullptr) {
            const int cbase = (warp > 0) ? s_cold_sum[warp - 1] : 0;
            total_ncold[0] = (cold_grp_idx != nullptr) ? (cbase + cval) : 0;
        }
    }
    if (tid < ng) {
        for (int lt = 0; lt < nt; ++lt) {
            const int dst_t = excl + lt;
            if (dst_t < max_tiles) {
                const int rs = r0 + lt * kW64TcBN;
                const int rc = min(kW64TcBN, cnt - lt * kW64TcBN);
                tile_desc[dst_t] = ((uint32_t) tid << 17) | ((uint32_t) rs << 5) | (uint32_t) rc;
            }
        }
        if (cold_grp_idx != nullptr && is_cold != 0) {
            const int cbase = (warp > 0) ? s_cold_sum[warp - 1] : 0;
            const int dst_c = cbase + cval - 1;
            if (dst_c < max_groups) cold_grp_idx[dst_c] = tid;
        }
    }
#else
    (void) grp_start_; (void) n_groups_; (void) total_ntiles_; (void) tile_desc_;
    (void) total_ncold_; (void) cold_grp_idx_; (void) max_groups; (void) max_tiles; (void) min_cnt;
    __trap();
#endif
}

// Per-warp Swap-AB INT8 TC accumulate for 1 K-quant super-block (256 K-elements) across 16 rows x <=16 tokens.
// Uses 0-bank-conflict XOR-swizzled s_xq32 + transposed half2 s_dx[8][16] + transposed float2 s_xs[8*16].
// Exact 0-ULP FMA accumulation order vs base Swap-AB INT8 TC spec.
template <int GTYPE>
__device__ __forceinline__ void w64_tc_mma_sb(
    const uint8_t* blk0, const uint8_t* blk1,
    const uint32_t* s_xq32, const __half (*s_dx)[kW64TcBN], const float* s_xs,
    int g, int tig, int r_cnt,
    float (&acc)[2][4]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const bool has_nt1 = (r_cnt > 8);
    if constexpr (GTYPE == kW64TcQ4K) {
        const half2 dm0 = *reinterpret_cast<const half2*>(blk0);
        const half2 dm1 = *reinterpret_cast<const half2*>(blk1);
        const float d0_all = __low2float(dm0), m0_all = __high2float(dm0);
        const float d1_all = __low2float(dm1), m1_all = __high2float(dm1);
        const uint8_t* sc0_p = blk0 + 4;
        const uint8_t* sc1_p = blk1 + 4;
        const uint8_t* qs0_p = blk0 + 16;
        const uint8_t* qs1_p = blk1 + 16;
#pragma unroll 1
        for (int j = 0; j < 4; ++j) {
            const uint32_t raw0_lo = *reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + tig * 4);
            const uint32_t raw0_hi = *reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + 16 + tig * 4);
            const uint32_t raw1_lo = *reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + tig * 4);
            const uint32_t raw1_hi = *reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + 16 + tig * 4);
#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                const int b = 2 * j + hi;
                float s0, mn0, s1, mn1;
                w64_tc_decode_k4_sc(sc0_p, b, s0, mn0);
                w64_tc_decode_k4_sc(sc1_p, b, s1, mn1);
                const float ds0 = d0_all * s0, ms0 = m0_all * mn0;
                const float ds1 = d1_all * s1, ms1 = m1_all * mn1;

                const uint32_t a0 = (hi == 0) ? (raw0_lo & 0x0F0F0F0Fu) : ((raw0_lo >> 4) & 0x0F0F0F0Fu);
                const uint32_t a2 = (hi == 0) ? (raw0_hi & 0x0F0F0F0Fu) : ((raw0_hi >> 4) & 0x0F0F0F0Fu);
                const uint32_t a1 = (hi == 0) ? (raw1_lo & 0x0F0F0F0Fu) : ((raw1_lo >> 4) & 0x0F0F0F0Fu);
                const uint32_t a3 = (hi == 0) ? (raw1_hi & 0x0F0F0F0Fu) : ((raw1_hi >> 4) & 0x0F0F0F0Fu);
                const int bs = b ^ g;

                {
                    const uint32_t b0 = s_xq32[(g * 16 + bs) * 4 + tig];
                    const uint32_t b1 = s_xq32[(g * 16 + 8 + bs) * 4 + tig];
                    int32_t d[4] = {0, 0, 0, 0};
                    w64_tc_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = 2 * tig;
                    const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
                    const float2 xs01 = *reinterpret_cast<const float2*>(&s_xs[b * kW64TcBN + t0]);
                    acc[0][0] = fmaf(ds0 * dx01.x, (float) d[0], fmaf(-ms0, xs01.x, acc[0][0]));
                    acc[0][1] = fmaf(ds0 * dx01.y, (float) d[1], fmaf(-ms0, xs01.y, acc[0][1]));
                    acc[0][2] = fmaf(ds1 * dx01.x, (float) d[2], fmaf(-ms1, xs01.x, acc[0][2]));
                    acc[0][3] = fmaf(ds1 * dx01.y, (float) d[3], fmaf(-ms1, xs01.y, acc[0][3]));
                }
                if (has_nt1) {
                    const int tg = 8 + g;
                    const uint32_t b0 = s_xq32[(tg * 16 + bs) * 4 + tig];
                    const uint32_t b1 = s_xq32[(tg * 16 + 8 + bs) * 4 + tig];
                    int32_t d[4] = {0, 0, 0, 0};
                    w64_tc_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = 8 + 2 * tig;
                    const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
                    const float2 xs01 = *reinterpret_cast<const float2*>(&s_xs[b * kW64TcBN + t0]);
                    acc[1][0] = fmaf(ds0 * dx01.x, (float) d[0], fmaf(-ms0, xs01.x, acc[1][0]));
                    acc[1][1] = fmaf(ds0 * dx01.y, (float) d[1], fmaf(-ms0, xs01.y, acc[1][1]));
                    acc[1][2] = fmaf(ds1 * dx01.x, (float) d[2], fmaf(-ms1, xs01.x, acc[1][2]));
                    acc[1][3] = fmaf(ds1 * dx01.y, (float) d[3], fmaf(-ms1, xs01.y, acc[1][3]));
                }
            }
        }
    } else if constexpr (GTYPE == kW64TcQ5K) {
        const half2 dm0 = *reinterpret_cast<const half2*>(blk0);
        const half2 dm1 = *reinterpret_cast<const half2*>(blk1);
        const float d0_all = __low2float(dm0), m0_all = __high2float(dm0);
        const float d1_all = __low2float(dm1), m1_all = __high2float(dm1);
        const uint8_t* sc0_p = blk0 + 4;
        const uint8_t* sc1_p = blk1 + 4;
        const uint32_t qh0_lo = *reinterpret_cast<const uint32_t*>(blk0 + 16 + tig * 4);
        const uint32_t qh0_hi = *reinterpret_cast<const uint32_t*>(blk0 + 32 + tig * 4);
        const uint32_t qh1_lo = *reinterpret_cast<const uint32_t*>(blk1 + 16 + tig * 4);
        const uint32_t qh1_hi = *reinterpret_cast<const uint32_t*>(blk1 + 32 + tig * 4);
        const uint8_t* qs0_p = blk0 + 48;
        const uint8_t* qs1_p = blk1 + 48;
#pragma unroll 1
        for (int j = 0; j < 4; ++j) {
            const uint32_t raw0_lo = *reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + tig * 4);
            const uint32_t raw0_hi = *reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + 16 + tig * 4);
            const uint32_t raw1_lo = *reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + tig * 4);
            const uint32_t raw1_hi = *reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + 16 + tig * 4);
#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                const int b = 2 * j + hi;
                float s0, mn0, s1, mn1;
                w64_tc_decode_k4_sc(sc0_p, b, s0, mn0);
                w64_tc_decode_k4_sc(sc1_p, b, s1, mn1);
                const float ds0 = d0_all * s0, ms0 = m0_all * mn0;
                const float ds1 = d1_all * s1, ms1 = m1_all * mn1;

                const uint32_t q4_0l = (hi == 0) ? (raw0_lo & 0x0F0F0F0Fu) : ((raw0_lo >> 4) & 0x0F0F0F0Fu);
                const uint32_t q4_0h = (hi == 0) ? (raw0_hi & 0x0F0F0F0Fu) : ((raw0_hi >> 4) & 0x0F0F0F0Fu);
                const uint32_t q4_1l = (hi == 0) ? (raw1_lo & 0x0F0F0F0Fu) : ((raw1_lo >> 4) & 0x0F0F0F0Fu);
                const uint32_t q4_1h = (hi == 0) ? (raw1_hi & 0x0F0F0F0Fu) : ((raw1_hi >> 4) & 0x0F0F0F0Fu);

                const uint32_t a0 = q4_0l | (((qh0_lo >> b) & 0x01010101u) << 4);
                const uint32_t a2 = q4_0h | (((qh0_hi >> b) & 0x01010101u) << 4);
                const uint32_t a1 = q4_1l | (((qh1_lo >> b) & 0x01010101u) << 4);
                const uint32_t a3 = q4_1h | (((qh1_hi >> b) & 0x01010101u) << 4);
                const int bs = b ^ g;

                {
                    const uint32_t b0 = s_xq32[(g * 16 + bs) * 4 + tig];
                    const uint32_t b1 = s_xq32[(g * 16 + 8 + bs) * 4 + tig];
                    int32_t d[4] = {0, 0, 0, 0};
                    w64_tc_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = 2 * tig;
                    const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
                    const float2 xs01 = *reinterpret_cast<const float2*>(&s_xs[b * kW64TcBN + t0]);
                    acc[0][0] = fmaf(ds0 * dx01.x, (float) d[0], fmaf(-ms0, xs01.x, acc[0][0]));
                    acc[0][1] = fmaf(ds0 * dx01.y, (float) d[1], fmaf(-ms0, xs01.y, acc[0][1]));
                    acc[0][2] = fmaf(ds1 * dx01.x, (float) d[2], fmaf(-ms1, xs01.x, acc[0][2]));
                    acc[0][3] = fmaf(ds1 * dx01.y, (float) d[3], fmaf(-ms1, xs01.y, acc[0][3]));
                }
                if (has_nt1) {
                    const int tg = 8 + g;
                    const uint32_t b0 = s_xq32[(tg * 16 + bs) * 4 + tig];
                    const uint32_t b1 = s_xq32[(tg * 16 + 8 + bs) * 4 + tig];
                    int32_t d[4] = {0, 0, 0, 0};
                    w64_tc_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = 8 + 2 * tig;
                    const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
                    const float2 xs01 = *reinterpret_cast<const float2*>(&s_xs[b * kW64TcBN + t0]);
                    acc[1][0] = fmaf(ds0 * dx01.x, (float) d[0], fmaf(-ms0, xs01.x, acc[1][0]));
                    acc[1][1] = fmaf(ds0 * dx01.y, (float) d[1], fmaf(-ms0, xs01.y, acc[1][1]));
                    acc[1][2] = fmaf(ds1 * dx01.x, (float) d[2], fmaf(-ms1, xs01.x, acc[1][2]));
                    acc[1][3] = fmaf(ds1 * dx01.y, (float) d[3], fmaf(-ms1, xs01.y, acc[1][3]));
                }
            }
        }
    } else if constexpr (GTYPE == kW64TcQ6K) {
        const float d0_all = w64_tc_smem_fp16_b2(blk0 + 208);
        const float d1_all = w64_tc_smem_fp16_b2(blk1 + 208);
        const int8_t* sc0_p = reinterpret_cast<const int8_t*>(blk0 + 192);
        const int8_t* sc1_p = reinterpret_cast<const int8_t*>(blk1 + 192);
#pragma unroll 1
        for (int n = 0; n < 2; ++n) {
#pragma unroll 1
            for (int half16 = 0; half16 < 2; ++half16) {
                const int l0 = half16 * 16;
                const uint32_t qh0 = w64_tc_smem_ld32_b2(blk0 + 128 + 32 * n + l0 + tig * 4);
                const uint32_t qh1 = w64_tc_smem_ld32_b2(blk1 + 128 + 32 * n + l0 + tig * 4);
                const uint32_t ql0_a = w64_tc_smem_ld32_b2(blk0 + 64 * n + l0 + tig * 4);
                const uint32_t ql0_b = w64_tc_smem_ld32_b2(blk0 + 64 * n + 32 + l0 + tig * 4);
                const uint32_t ql1_a = w64_tc_smem_ld32_b2(blk1 + 64 * n + l0 + tig * 4);
                const uint32_t ql1_b = w64_tc_smem_ld32_b2(blk1 + 64 * n + 32 + l0 + tig * 4);
#pragma unroll
                for (int qid = 0; qid < 4; ++qid) {
                    const int b32 = 4 * n + qid;
                    const int sub = 2 * b32 + half16;
                    const float dw0 = d0_all * (float) sc0_p[sub];
                    const float dw1 = d1_all * (float) sc1_p[sub];

                    const uint32_t src0 = (qid & 1) ? ql0_b : ql0_a;
                    const uint32_t src1 = (qid & 1) ? ql1_b : ql1_a;
                    const uint32_t lo0 = (qid < 2) ? (src0 & 0x0F0F0F0Fu) : ((src0 >> 4) & 0x0F0F0F0Fu);
                    const uint32_t lo1 = (qid < 2) ? (src1 & 0x0F0F0F0Fu) : ((src1 >> 4) & 0x0F0F0F0Fu);
                    const uint32_t a0 = __vsub4(lo0 | (((qh0 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);
                    const uint32_t a1 = __vsub4(lo1 | (((qh1 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);
                    const int col = (half16 << 3) | (b32 ^ g);

                    {
                        const uint32_t b0 = s_xq32[(g * 16 + col) * 4 + tig];
                        int32_t d[4] = {0, 0, 0, 0};
                        w64_tc_mma_m16n8k16(d, a0, a1, b0);
                        const int t0 = 2 * tig;
                        const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b32][t0]));
                        acc[0][0] = fmaf(dw0 * dx01.x, (float) d[0], acc[0][0]);
                        acc[0][1] = fmaf(dw0 * dx01.y, (float) d[1], acc[0][1]);
                        acc[0][2] = fmaf(dw1 * dx01.x, (float) d[2], acc[0][2]);
                        acc[0][3] = fmaf(dw1 * dx01.y, (float) d[3], acc[0][3]);
                    }
                    if (has_nt1) {
                        const int tg = 8 + g;
                        const uint32_t b0 = s_xq32[(tg * 16 + col) * 4 + tig];
                        int32_t d[4] = {0, 0, 0, 0};
                        w64_tc_mma_m16n8k16(d, a0, a1, b0);
                        const int t0 = 8 + 2 * tig;
                        const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b32][t0]));
                        acc[1][0] = fmaf(dw0 * dx01.x, (float) d[0], acc[1][0]);
                        acc[1][1] = fmaf(dw0 * dx01.y, (float) d[1], acc[1][1]);
                        acc[1][2] = fmaf(dw1 * dx01.x, (float) d[2], acc[1][2]);
                        acc[1][3] = fmaf(dw1 * dx01.y, (float) d[3], acc[1][3]);
                    }
                }
            }
        }
    }
#else
    (void) blk0; (void) blk1; (void) s_xq32; (void) s_dx; (void) s_xs;
    (void) g; (void) tig; (void) r_cnt; (void) acc;
#endif
}

// 128-bit L2-coherent cp.async.cg weight stager for 64 rows (32 rows each from base0/base1 when split, or 64 from base0)
// x 1 K-quant super-block into SMEM `s_w[64][SB_STRIDE]`.
template <int GTYPE, bool SPLIT_HALF>
__device__ __forceinline__ void w64_tc_cpasync_w64(
    uint8_t* s_w, const uint8_t* w_base0, const uint8_t* w_base1, size_t row_bytes, int kb, int tid,
    uintptr_t blob_lo, uintptr_t blob_hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int SB_B = w64_tc_sb_bytes<GTYPE>();
    constexpr int SB_S = w64_tc_sb_stride<GTYPE>();
    constexpr int SEGS = SB_S / 16;   // 9 (Q4_K), 11 (Q5_K), 14 (Q6_K)
    const size_t k_off = (size_t) kb * (size_t) SB_B;
    const int hw = tid >> 4;          // 0..7
    const int hl = tid & 15;          // 0..15
    if (hl < SEGS) {
        const uint8_t* base = (!SPLIT_HALF || hw < 4) ? w_base0 : w_base1;
        const int r0 = (!SPLIT_HALF || hw < 4) ? (hw * 8) : ((hw - 4) * 8);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int sr = hw * 8 + i;
            const uintptr_t raw = reinterpret_cast<uintptr_t>(base) + (size_t) (r0 + i) * row_bytes + k_off;
            if constexpr (GTYPE == kW64TcQ6K) {
                const uintptr_t safe16 = (blob_lo + 15u) & ~uintptr_t(15);
                const uintptr_t base16 = raw & ~uintptr_t(15);
                const uintptr_t addr = base16 + (size_t) hl * 16u;
                const bool full16 = (addr >= blob_lo) && (addr + 16u <= blob_hi);
                const uintptr_t src = full16 ? addr : safe16;
                const int z = full16 ? 16 : 0;
                const unsigned sm = (unsigned) __cvta_generic_to_shared(s_w + (size_t) sr * SB_S + (size_t) hl * 16u);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(sm), "l"(src), "r"(z) : "memory");
            } else {
                const uintptr_t addr = raw + (size_t) hl * 16u;
                const unsigned sm = (unsigned) __cvta_generic_to_shared(s_w + (size_t) sr * SB_S + (size_t) hl * 16u);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sm), "l"(addr) : "memory");
            }
        }
    }
#else
    (void) s_w; (void) w_base0; (void) w_base1; (void) row_bytes; (void) kb; (void) tid;
    (void) blob_lo; (void) blob_hi;
#endif
}

template <bool SPLIT_HALF>
__device__ __forceinline__ void w64_tc_edge_fixup_q6k(
    uint8_t* s_w, const uint8_t* w_base0, const uint8_t* w_base1, size_t row_bytes, int kb, int tid,
    uintptr_t blob_lo, uintptr_t blob_hi) {
    constexpr int SB_S = w64_tc_sb_stride<kW64TcQ6K>();
    const size_t k_off = (size_t) kb * 210u;
    const int hw = tid >> 4;
    const int hl = tid & 15;
    if (hl < 14) {
        const uint8_t* base = (!SPLIT_HALF || hw < 4) ? w_base0 : w_base1;
        const int r0 = (!SPLIT_HALF || hw < 4) ? (hw * 8) : ((hw - 4) * 8);
#pragma unroll 1
        for (int i = 0; i < 8; ++i) {
            const int sr = hw * 8 + i;
            const uintptr_t raw = reinterpret_cast<uintptr_t>(base) + (size_t) (r0 + i) * row_bytes + k_off;
            const uintptr_t base16 = raw & ~uintptr_t(15);
            const uintptr_t addr = base16 + (size_t) hl * 16u;
            if ((addr < blob_lo) || (addr + 16u > blob_hi)) {
                const uintptr_t lo = addr > raw ? addr : raw;
                const uintptr_t hi = (addr + 16u) < (raw + 210u) ? (addr + 16u) : (raw + 210u);
                uint8_t* dst = s_w + (size_t) sr * SB_S;
                for (uintptr_t p = lo; p < hi; ++p) {
                    dst[(int) (p - base16)] = *reinterpret_cast<const uint8_t*>(p);
                }
            }
        }
    }
}

// Stage 1: Fused GU + SwiGLU + Q8_1 quantization (32 gate + 32 up rows x <=16 tokens per tile, 128 threads/CTA).
// Double-buffers weights via cp.async.cg for Q4_K/Q5_K (23.4/27.5 KiB SMEM); single-buffers Q6_K (18.8 KiB SMEM).
template <int TG>
__global__ void __launch_bounds__(128, (TG == kW64TcQ6K) ? 4 : 3) moe_tc_kq_gu_kernel(
    const unsigned long long* grp_ptr_,
    const int32_t* ent_tok_,
    const int32_t* total_ntiles_,
    const uint32_t* tile_desc_,
    const block_q8_1* X_,
    NativeExpertLayout L,
    block_q8_1* hq_) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    pdl_wait();
    pdl_trigger();   // wait before trigger (REVIEW-NV S4)
    const unsigned long long* STRATA_PDL_RESTRICT grp_ptr = grp_ptr_;
    const int32_t* STRATA_PDL_RESTRICT ent_tok = ent_tok_;
    const int32_t* STRATA_PDL_RESTRICT total_ntiles_p = total_ntiles_;
    const uint32_t* STRATA_PDL_RESTRICT tile_desc = tile_desc_;
    const block_q8_1* STRATA_PDL_RESTRICT X = X_;
    block_q8_1* STRATA_PDL_RESTRICT hq = hq_;

    constexpr int SB_B = w64_tc_sb_bytes<TG>();
    constexpr int SB_S = w64_tc_sb_stride<TG>();
    constexpr int WBUFS = (TG == kW64TcQ6K) ? 1 : 2;
    constexpr bool kNeedXs = (TG == kW64TcQ4K || TG == kW64TcQ5K);

    __shared__ union {
        alignas(16) uint8_t sw[WBUFS][64 * SB_S];
        struct {
            float gate[kW64TcBN][32];
            float up[kW64TcBN][32];
        } epi;
    } u;
    __shared__ alignas(16) uint4 s_xq4[kW64TcBN * 16];
    __shared__ alignas(16) __half s_dx[8][kW64TcBN];
    __shared__ alignas(16) float s_xs[kNeedXs ? (8 * kW64TcBN) : 1];
    __shared__ int32_t s_tok[kW64TcBN];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;   // 0..1: gate [0..31], 2..3: up [0..31]
    const int lane = tid & 31;
    const int g = lane >> 2;     // 0..7
    const int tig = lane & 3;    // 0..3

    const int ntot = total_ntiles_p[0];
    const int m_tile = (int) blockIdx.x;
    const int m_tiles = (int) (L.n_ff >> 5);   // n_ff / 32
    const int n_sb = (int) (L.n_embd >> 8);    // n_embd / 256
    const int nb_x = (int) (L.n_embd >> 5);    // n_embd / 32
    const size_t row_bytes = (size_t) n_sb * (size_t) SB_B;
    const uint32_t* const s_xq32 = reinterpret_cast<const uint32_t*>(s_xq4);

    for (int ntile = (int) blockIdx.y; ntile < ntot; ntile += (int) gridDim.y) {
        const uint32_t desc = tile_desc[ntile];
        const int r_cnt = (int) (desc & 0x1Fu);
        const int r_start = (int) ((desc >> 5) & 0xFFFu);
        const int grp = (int) ((desc >> 17) & 0xFFFu);

        if (tid < kW64TcBN) {
            s_tok[tid] = (tid < r_cnt) ? ent_tok[r_start + tid] : -1;
        }
        __syncthreads();

        const uint8_t* const blob = reinterpret_cast<const uint8_t*>((uintptr_t) grp_ptr[grp]);
        const uintptr_t blob_lo = reinterpret_cast<uintptr_t>(blob);
        const uintptr_t blob_hi = blob_lo + L.bytes;
        const int m0 = m_tile * 32;
        const uint8_t* const w_gate = blob + (size_t) m0 * row_bytes;
        const uint8_t* const w_up = blob + L.up_off + (size_t) m0 * row_bytes;

        if constexpr (WBUFS == 2) {
            w64_tc_cpasync_w64<TG, true>(u.sw[0], w_gate, w_up, row_bytes, 0, tid, blob_lo, blob_hi);
            asm volatile("cp.async.commit_group;" ::: "memory");
        }

        const uint8_t* const w_my = (warp < 2) ? w_gate : w_up;
        const int my_r0 = (warp & 1) * 16 + g;
        const int my_r1 = my_r0 + 8;
        const int off0_base = (TG == kW64TcQ6K) ? (int) (reinterpret_cast<uintptr_t>(w_my + (size_t) my_r0 * row_bytes) & 15u) : 0;
        const int off1_base = (TG == kW64TcQ6K) ? (int) (reinterpret_cast<uintptr_t>(w_my + (size_t) my_r1 * row_bytes) & 15u) : 0;
        [[maybe_unused]] const bool tile_has_edge = (TG == kW64TcQ6K) &&
                                   ((reinterpret_cast<uintptr_t>(w_gate) < blob_lo + 16u) ||
                                    (reinterpret_cast<uintptr_t>(w_up) < blob_lo + 16u) ||
                                    (reinterpret_cast<uintptr_t>(w_gate) + (size_t) 32 * row_bytes + 16u > blob_hi) ||
                                    (reinterpret_cast<uintptr_t>(w_up) + (size_t) 32 * row_bytes + 16u > blob_hi));

        float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

        for (int kb = 0; kb < n_sb; ++kb) {
            const int cur = (WBUFS == 2) ? (kb & 1) : 0;
            if constexpr (WBUFS == 1) {
                w64_tc_cpasync_w64<TG, true>(u.sw[0], w_gate, w_up, row_bytes, kb, tid, blob_lo, blob_hi);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }

            // Load <=16 tokens x 8 Q8_1 blocks into XOR-swizzled s_xq4 + half2 s_dx + s_xs (1 thread = 1 Q8_1 block!)
            const int tk = tid >> 3;    // 0..15
            const int b8 = tid & 7;     // 0..7
            const int bs = b8 ^ (tk & 7);
            const int tok = s_tok[tk];
            if (tok >= 0) {
                const block_q8_1* xb = X + (size_t) tok * (size_t) nb_x + kb * 8 + b8;
                const __half dh = __low2half(xb->ds);
                s_dx[b8][tk] = dh;
                const uint32_t* src_q = reinterpret_cast<const uint32_t*>(xb->qs);
                const uint32_t w0 = src_q[0], w1 = src_q[1], w2 = src_q[2], w3 = src_q[3];
                const uint32_t w4 = src_q[4], w5 = src_q[5], w6 = src_q[6], w7 = src_q[7];
                s_xq4[tk * 16 + bs] = make_uint4(w0, w1, w2, w3);
                s_xq4[tk * 16 + 8 + bs] = make_uint4(w4, w5, w6, w7);
                if constexpr (kNeedXs) {
                    int qsum = __dp4a(0x01010101, (int) w0, 0);
                    qsum = __dp4a(0x01010101, (int) w1, qsum);
                    qsum = __dp4a(0x01010101, (int) w2, qsum);
                    qsum = __dp4a(0x01010101, (int) w3, qsum);
                    qsum = __dp4a(0x01010101, (int) w4, qsum);
                    qsum = __dp4a(0x01010101, (int) w5, qsum);
                    qsum = __dp4a(0x01010101, (int) w6, qsum);
                    qsum = __dp4a(0x01010101, (int) w7, qsum);
                    s_xs[b8 * kW64TcBN + tk] = __half2float(dh) * (float) qsum;
                }
            } else {
                s_dx[b8][tk] = __ushort_as_half(0u);
                if constexpr (kNeedXs) s_xs[b8 * kW64TcBN + tk] = 0.0f;
                s_xq4[tk * 16 + bs] = make_uint4(0u, 0u, 0u, 0u);
                s_xq4[tk * 16 + 8 + bs] = make_uint4(0u, 0u, 0u, 0u);
            }

            asm volatile("cp.async.wait_group 0;" ::: "memory");
            if constexpr (TG == kW64TcQ6K) {
                if (__builtin_expect(tile_has_edge && (kb == 0 || kb == n_sb - 1), 0)) {
                    w64_tc_edge_fixup_q6k<true>(u.sw[cur], w_gate, w_up, row_bytes, kb, tid, blob_lo, blob_hi);
                }
            }
            __syncthreads();

            if constexpr (WBUFS == 2) {
                if (kb + 1 < n_sb) {
                    w64_tc_cpasync_w64<TG, true>(u.sw[cur ^ 1], w_gate, w_up, row_bytes, kb + 1, tid, blob_lo, blob_hi);
                    asm volatile("cp.async.commit_group;" ::: "memory");
                }
            }

            const int wr0 = warp * 16 + g;
            const int wr1 = wr0 + 8;
            const int o0 = (TG == kW64TcQ6K) ? ((off0_base + (kb << 1)) & 15) : 0;
            const int o1 = (TG == kW64TcQ6K) ? ((off1_base + (kb << 1)) & 15) : 0;
            w64_tc_mma_sb<TG>(u.sw[cur] + (size_t) wr0 * SB_S + o0, u.sw[cur] + (size_t) wr1 * SB_S + o1,
                              s_xq32, s_dx, s_xs, g, tig, r_cnt, acc);
            __syncthreads();
        }

        // Write 32 gate + 32 up rows into union-shared u.epi (u.sw is dead after K loop)
        const bool is_up = (warp >= 2);
        const int lr0 = (warp & 1) * 16 + g;
        const int lr1 = lr0 + 8;
        const int t0 = 2 * tig, t1 = t0 + 1;
        float (*dst_mat)[32] = is_up ? u.epi.up : u.epi.gate;
        if (t0 < r_cnt) { dst_mat[t0][lr0] = acc[0][0]; dst_mat[t0][lr1] = acc[0][2]; }
        if (t1 < r_cnt) { dst_mat[t1][lr0] = acc[0][1]; dst_mat[t1][lr1] = acc[0][3]; }
        if (r_cnt > 8) {
            if (8 + t0 < r_cnt) { dst_mat[8 + t0][lr0] = acc[1][0]; dst_mat[8 + t0][lr1] = acc[1][2]; }
            if (8 + t1 < r_cnt) { dst_mat[8 + t1][lr0] = acc[1][1]; dst_mat[8 + t1][lr1] = acc[1][3]; }
        }
        __syncthreads();

        // Fused SwiGLU + Q8_1 quantization via shared q8_1_store (#606 finite guard, exact ds.y = sum(hv)):
        // 1 warp = 32 lanes = 1 exact block_q8_1!
        for (int t = warp; t < r_cnt; t += 4) {
            const float gg = u.epi.gate[t][lane];
            const float uu = u.epi.up[t][lane];
            const float hv = __fmul_rn(gg / (1.0f + __expf(-gg)), uu);
            const long long q_idx = ((long long) (r_start + t) * (long long) m_tiles + (long long) m_tile) * 32LL + (long long) lane;
            q8_1_store(hv, hq, q_idx);
        }
        __syncthreads();
    }
#else
    (void) grp_ptr_; (void) ent_tok_; (void) total_ntiles_; (void) tile_desc_;
    (void) X_; (void) L; (void) hq_;
    __trap();
#endif
}

// Stage 2: Lock-free Swap-AB INT8 TC Down projection (64 output rows x <=16 tokens per tile, 128 threads/CTA).
template <int TD>
__global__ void __launch_bounds__(128, 4) moe_tc_kq_down_kernel(
    const unsigned long long* grp_ptr_,
    const int32_t* ent_dst_,
    const int32_t* total_ntiles_,
    const uint32_t* tile_desc_,
    const block_q8_1* hq_,
    NativeExpertLayout L,
    float* out_) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    pdl_wait();
    pdl_trigger();   // wait before trigger (REVIEW-NV S4)
    const unsigned long long* STRATA_PDL_RESTRICT grp_ptr = grp_ptr_;
    const int32_t* STRATA_PDL_RESTRICT ent_dst = ent_dst_;
    const int32_t* STRATA_PDL_RESTRICT total_ntiles_p = total_ntiles_;
    const uint32_t* STRATA_PDL_RESTRICT tile_desc = tile_desc_;
    const block_q8_1* STRATA_PDL_RESTRICT hq = hq_;
    float* STRATA_PDL_RESTRICT out = out_;

    constexpr int SB_B = w64_tc_sb_bytes<TD>();
    constexpr int SB_S = w64_tc_sb_stride<TD>();
    constexpr bool kNeedXs = (TD == kW64TcQ4K || TD == kW64TcQ5K);

    __shared__ union {
        alignas(16) uint8_t sw[64 * SB_S];
        alignas(16) float sout[kW64TcBN][64];
    } u;
    __shared__ alignas(16) uint4 s_xq4[kW64TcBN * 16];
    __shared__ alignas(16) __half s_dx[8][kW64TcBN];
    __shared__ alignas(16) float s_xs[kNeedXs ? (8 * kW64TcBN) : 1];
    __shared__ int32_t s_dst[kW64TcBN];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;   // 0..3 -> 64 rows
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int ntot = total_ntiles_p[0];
    const int m_tile = (int) blockIdx.x;
    const int n_sb = (int) (L.n_ff >> 8);        // n_ff / 256
    const int nb_h = (int) (L.n_ff >> 5);        // n_ff / 32
    const size_t row_bytes = (size_t) n_sb * (size_t) SB_B;
    const uint32_t* const s_xq32 = reinterpret_cast<const uint32_t*>(s_xq4);

    for (int ntile = (int) blockIdx.y; ntile < ntot; ntile += (int) gridDim.y) {
        const uint32_t desc = tile_desc[ntile];
        const int r_cnt = (int) (desc & 0x1Fu);
        const int r_start = (int) ((desc >> 5) & 0xFFFu);
        const int grp = (int) ((desc >> 17) & 0xFFFu);

        if (tid < kW64TcBN) {
            s_dst[tid] = (tid < r_cnt) ? ent_dst[r_start + tid] : -1;
        }
        __syncthreads();

        const uint8_t* const blob = reinterpret_cast<const uint8_t*>((uintptr_t) grp_ptr[grp]);
        const uintptr_t blob_lo = reinterpret_cast<uintptr_t>(blob);
        const uintptr_t blob_hi = blob_lo + L.bytes;
        const int m0 = m_tile * 64;
        const uint8_t* const w_down = blob + L.down_off + (size_t) m0 * row_bytes;
        const int wr0 = warp * 16 + g;
        const int wr1 = wr0 + 8;
        const int off0_base = (TD == kW64TcQ6K) ? (int) (reinterpret_cast<uintptr_t>(w_down + (size_t) wr0 * row_bytes) & 15u) : 0;
        const int off1_base = (TD == kW64TcQ6K) ? (int) (reinterpret_cast<uintptr_t>(w_down + (size_t) wr1 * row_bytes) & 15u) : 0;
        [[maybe_unused]] const bool tile_has_edge = (TD == kW64TcQ6K) &&
                                   ((reinterpret_cast<uintptr_t>(w_down) < blob_lo + 16u) ||
                                    (reinterpret_cast<uintptr_t>(w_down) + (size_t) 64 * row_bytes + 16u > blob_hi));

        float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

        for (int kb = 0; kb < n_sb; ++kb) {
            w64_tc_cpasync_w64<TD, false>(u.sw, w_down, nullptr, row_bytes, kb, tid, blob_lo, blob_hi);
            asm volatile("cp.async.commit_group;" ::: "memory");

            const int tk = tid >> 3;
            const int b8 = tid & 7;
            const int bs = b8 ^ (tk & 7);
            if (tk < r_cnt) {
                const block_q8_1* hb = hq + (size_t) (r_start + tk) * (size_t) nb_h + kb * 8 + b8;
                const __half dh = __low2half(hb->ds);
                s_dx[b8][tk] = dh;
                const uint32_t* src_q = reinterpret_cast<const uint32_t*>(hb->qs);
                const uint32_t w0 = src_q[0], w1 = src_q[1], w2 = src_q[2], w3 = src_q[3];
                const uint32_t w4 = src_q[4], w5 = src_q[5], w6 = src_q[6], w7 = src_q[7];
                s_xq4[tk * 16 + bs] = make_uint4(w0, w1, w2, w3);
                s_xq4[tk * 16 + 8 + bs] = make_uint4(w4, w5, w6, w7);
                if constexpr (kNeedXs) {
                    int qsum = __dp4a(0x01010101, (int) w0, 0);
                    qsum = __dp4a(0x01010101, (int) w1, qsum);
                    qsum = __dp4a(0x01010101, (int) w2, qsum);
                    qsum = __dp4a(0x01010101, (int) w3, qsum);
                    qsum = __dp4a(0x01010101, (int) w4, qsum);
                    qsum = __dp4a(0x01010101, (int) w5, qsum);
                    qsum = __dp4a(0x01010101, (int) w6, qsum);
                    qsum = __dp4a(0x01010101, (int) w7, qsum);
                    s_xs[b8 * kW64TcBN + tk] = __half2float(dh) * (float) qsum;
                }
            } else {
                s_dx[b8][tk] = __ushort_as_half(0u);
                if constexpr (kNeedXs) s_xs[b8 * kW64TcBN + tk] = 0.0f;
                s_xq4[tk * 16 + bs] = make_uint4(0u, 0u, 0u, 0u);
                s_xq4[tk * 16 + 8 + bs] = make_uint4(0u, 0u, 0u, 0u);
            }

            asm volatile("cp.async.wait_group 0;" ::: "memory");
            if constexpr (TD == kW64TcQ6K) {
                if (__builtin_expect(tile_has_edge && (kb == 0 || kb == n_sb - 1), 0)) {
                    w64_tc_edge_fixup_q6k<false>(u.sw, w_down, nullptr, row_bytes, kb, tid, blob_lo, blob_hi);
                }
            }
            __syncthreads();

            const int o0 = (TD == kW64TcQ6K) ? ((off0_base + (kb << 1)) & 15) : 0;
            const int o1 = (TD == kW64TcQ6K) ? ((off1_base + (kb << 1)) & 15) : 0;
            w64_tc_mma_sb<TD>(u.sw + (size_t) wr0 * SB_S + o0, u.sw + (size_t) wr1 * SB_S + o1,
                              s_xq32, s_dx, s_xs, g, tig, r_cnt, acc);
            __syncthreads();
        }

        // Union-shared coalesced float4 epilogue (lock-free, 0 atomicAdd)
        const int t0 = 2 * tig, t1 = t0 + 1;
        if (t0 < r_cnt) { u.sout[t0][wr0] = acc[0][0]; u.sout[t0][wr1] = acc[0][2]; }
        if (t1 < r_cnt) { u.sout[t1][wr0] = acc[0][1]; u.sout[t1][wr1] = acc[0][3]; }
        if (r_cnt > 8) {
            if (8 + t0 < r_cnt) { u.sout[8 + t0][wr0] = acc[1][0]; u.sout[8 + t0][wr1] = acc[1][2]; }
            if (8 + t1 < r_cnt) { u.sout[8 + t1][wr0] = acc[1][1]; u.sout[8 + t1][wr1] = acc[1][3]; }
        }
        __syncthreads();

        // 16 float4s per row (64 floats), 128 threads write 8 rows per pass
        const int total_f4 = r_cnt * 16;
        for (int idx = tid; idx < total_f4; idx += 128) {
            const int r = idx >> 4;
            const int c = (idx & 15) << 2;
            const int dst_row = s_dst[r];
            if (dst_row >= 0) {
                *reinterpret_cast<float4*>(out + (size_t) dst_row * (size_t) L.n_embd + m0 + c) =
                    *reinterpret_cast<const float4*>(&u.sout[r][c]);
            }
        }
        __syncthreads();
    }
#else
    (void) grp_ptr_; (void) ent_dst_; (void) total_ntiles_; (void) tile_desc_;
    (void) hq_; (void) L; (void) out_;
    __trap();
#endif
}

static bool moe_w64_tc_type_ok(int t) noexcept {
    return t == kW64TcQ4K || t == kW64TcQ5K
#ifdef STRATA_Q6K_EXPERTS
           || t == kW64TcQ6K
#endif
        ;
}

static int moe_w64_tc_mode(int& sm_cnt_out, bool exp_mode_default_ok) {
    const char* e = std::getenv("STRATA_MOE_W64_TC");
    int want = -1;
    if (e != nullptr && e[0] != 0) {
        want = std::atoi(e);
        if (want <= 0) return 0;
    } else if (!exp_mode_default_ok) {
        return 0;   // Non-default explicit STRATA_EXP_MODE (!= 8) disables auto-dispatch
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return 0; }
    static std::atomic<int> cap[64];   // 0=unknown, -1=unsupported, 1=sm80+ opt-in, 2=desktop sm_120 default ON
    static std::atomic<int> sm_cache[64];
    int c = cap[dev].load(std::memory_order_acquire);
    if (c == 0) {
        int maj = 0, mnr = 0, sms = 0;
        cudaFuncAttributes fa0{}, fa1{};
        const bool ok_bin = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
                            strata::cc_major_of(maj) >= 8 && sms > 0 &&
                            cudaFuncGetAttributes(&fa0, moe_tc_kq_gu_kernel<kW64TcQ4K>) == cudaSuccess &&
                            fa0.binaryVersion >= 80 && fa0.ptxVersion >= 80 &&
                            cudaFuncGetAttributes(&fa1, moe_tc_kq_down_kernel<kW64TcQ4K>) == cudaSuccess &&
                            fa1.binaryVersion >= 80 && fa1.ptxVersion >= 80;
        if (!ok_bin) {
            (void) cudaGetLastError();
            c = -1;
        } else {
            sm_cache[dev].store(sms, std::memory_order_relaxed);
            c = (strata::sm120_default(maj, mnr) && !strata::qwen_defaults_026() && strata::nv8211_device(dev)) ? 2 : 1;
        }
        cap[dev].store(c, std::memory_order_release);
    }
    if (c <= 0) return 0;
    sm_cnt_out = sm_cache[dev].load(std::memory_order_relaxed);
    if (sm_cnt_out <= 0) sm_cnt_out = 1;
    if (want > 0) return want;
#ifdef STRATA_RTX30_CUDA
    // Default mode 1 on desktop sm_120 (#8211 opt-in) or sm_86 under STRATA_RTX30_Q4=1 fast mode
    // (measured -17.1% at T=64 on RTX 3090 vs base, rel_rms <= 1e-4; never enabled in _EXACT=1):
    // 1-launch All-TC (cp.async.cg + swizzled SMEM + persistent grid).
    if (c == 2) return 1;
    if (c == 1 && strata::core::rtx30_q4_fast(dev) &&
        strata::core::rtx30_q4_feature_fast("STRATA_RTX30_Q4_MOE_W64_TC", true)) {
        return 1;
    }
    return 0;
#else  // not STRATA_RTX30_CUDA: the base text
    // Default mode 1 on desktop sm_120 (#8211 opt-in): 1-launch All-TC (cp.async.cg + swizzled SMEM + persistent grid),
    // eliminating all cold DP4A launches and 8,192-16,384 mostly-empty cold CTAs at T>=32!
    return c == 2 ? 1 : 0;
#endif  // STRATA_RTX30_CUDA
}

// Returns:
//   0 = skipped (caller runs standard mode-8 for all experts)
//   1 = ALL experts GU+Down complete in TC (caller returns immediately)
//   2 = ALL experts GU complete in TC, Down delegated to mode-8 (mode=3/4 Q6_K Down)
//   3 = HOT experts (cnt > 8) GU+Down complete in TC; caller runs compact cold-only (cnt <= 8) mode-8 GU+Down (mode=5/6/7)
//   4 = HOT experts (cnt > 8) GU complete in TC; caller runs compact cold-only mode-8 GU + full mode-8 Q6_K Down (mode=7 Q6_K)
static int launch_moe_w64_tc_kq(
    const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
    const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok,
    int64_t cap_groups, int64_t cap_entries, const block_q8_1* X, void* scratch, float* out,
    bool hot_cold_ok, cudaStream_t s,
    const int32_t** cold_count_out = nullptr, const int32_t** cold_idx_out = nullptr) {
    if (cap_entries < 256 || cap_entries > 4096 || cap_groups <= 0 || cap_groups > 512) return 0;
    if (L.had_block != 0 || L.tail_off != 0 || (L.n_embd % 256) != 0 || (L.n_ff % 256) != 0) return 0;
    if ((L.up_off & 15u) != 0 || (L.down_off & 15u) != 0) return 0;
    if (!moe_w64_tc_type_ok(L.gu_type) || !moe_w64_tc_type_ok(L.d_type)) return 0;
    int sm_cnt = 1;
    // STRATA_SM120_PERF=1 sets STRATA_EXP_MODE=8 at startup; allow default auto-dispatch when exp_mode() == 8!
    const int mode = moe_w64_tc_mode(sm_cnt, exp_mode() == 8);
    (void) sm_cnt;
    if (mode <= 0) return 0;
    // mode=1/2: 1-launch All-TC (cp.async.cg + swizzled SMEM + persistent grid) at T>=32/48;
    // mode=3/4: all-TC GU + hybQ6 Down at T>=32/48;
    // mode=5/6: Hot/Cold cnt>8 disjoint split (hot TC + compact cold-group descriptor DP4A) at T>=32/48;
    // mode=7:   Hot/Cold cnt>8 disjoint split at T>=32 with hybQ6 (Q6_K Down stays full mode-8).
    const bool hot_only = (mode >= 5);
    if (hot_only && !hot_cold_ok) return 0;
    const int min_ent = (mode == 2 || mode == 4 || mode == 6) ? 384 : 256;
    if (cap_entries < min_ent) return 0;

    const size_t f = (size_t) cap_entries * (size_t) L.n_ff * sizeof(float);
    const size_t fa = (f + 255u) & ~(size_t) 255u;
    // For hot_only (cnt >= 9, BN = 16): ceil(cnt / 16) <= cnt / 8 for every integer cnt >= 9.
    const int min_cnt = hot_only ? 9 : 1;
    const int max_tiles = hot_only ? (int) ((cap_entries + 7) / 8) : (int) cap_entries;
    const size_t desc_bytes = ((size_t) max_tiles * sizeof(uint32_t) + 15u) & ~(size_t) 15u;
    const size_t cold_bytes = hot_only ? ((size_t) cap_groups * sizeof(int32_t)) : 0u;
    if (16u + desc_bytes + cold_bytes > 3u * fa) return 0;

    int32_t* total_ntiles = reinterpret_cast<int32_t*>(scratch);
    int32_t* total_ncold = hot_only ? (total_ntiles + 1) : nullptr;
    uint32_t* tile_desc = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(scratch) + 16u);
    int32_t* cold_grp_idx = hot_only ? reinterpret_cast<int32_t*>(static_cast<uint8_t*>(scratch) + 16u + desc_bytes) : nullptr;
    block_q8_1* hq = reinterpret_cast<block_q8_1*>(static_cast<uint8_t*>(scratch) + 3u * fa);

    if (cold_count_out != nullptr) *cold_count_out = total_ncold;
    if (cold_idx_out != nullptr) *cold_idx_out = cold_grp_idx;

    // CUDA-Graph-safe compact persistent grid.y (bounded <= 256 for All-TC, <= 64 for Hot-Only):
    // handles any total_ntiles up to max_tiles via grid-strided loop while slashing empty CTAs!
    const int grid_y = hot_only ? (max_tiles < 64 ? max_tiles : 64)
                                : (max_tiles < 256 ? max_tiles : 256);
    const dim3 grid_gu((unsigned) (L.n_ff >> 5), (unsigned) grid_y);
    const dim3 grid_dn((unsigned) (L.n_embd >> 6), (unsigned) grid_y);

    launch_pdl(moe_tc_kq_build_tiles_kernel, dim3(1), dim3(512), 0, s,
               grp_start, n_groups, total_ntiles, tile_desc, total_ncold, cold_grp_idx,
               (int) cap_groups, max_tiles, min_cnt);

    switch (L.gu_type) {
        case kW64TcQ4K:
            launch_pdl(moe_tc_kq_gu_kernel<kW64TcQ4K>, grid_gu, dim3(128), 0, s,
                       grp_ptr, ent_tok, total_ntiles, tile_desc, X, L, hq);
            break;
        case kW64TcQ5K:
            launch_pdl(moe_tc_kq_gu_kernel<kW64TcQ5K>, grid_gu, dim3(128), 0, s,
                       grp_ptr, ent_tok, total_ntiles, tile_desc, X, L, hq);
            break;
#ifdef STRATA_Q6K_EXPERTS
        case kW64TcQ6K:
            launch_pdl(moe_tc_kq_gu_kernel<kW64TcQ6K>, grid_gu, dim3(128), 0, s,
                       grp_ptr, ent_tok, total_ntiles, tile_desc, X, L, hq);
            break;
#endif
        default: return 0;
    }

    if ((mode == 3 || mode == 4 || mode == 7) && L.d_type == kW64TcQ6K) return hot_only ? 4 : 2;

    switch (L.d_type) {
        case kW64TcQ4K:
            launch_pdl(moe_tc_kq_down_kernel<kW64TcQ4K>, grid_dn, dim3(128), 0, s,
                       grp_ptr, ent_dst, total_ntiles, tile_desc, hq, L, out);
            break;
        case kW64TcQ5K:
            launch_pdl(moe_tc_kq_down_kernel<kW64TcQ5K>, grid_dn, dim3(128), 0, s,
                       grp_ptr, ent_dst, total_ntiles, tile_desc, hq, L, out);
            break;
#ifdef STRATA_Q6K_EXPERTS
        case kW64TcQ6K:
            launch_pdl(moe_tc_kq_down_kernel<kW64TcQ6K>, grid_dn, dim3(128), 0, s,
                       grp_ptr, ent_dst, total_ntiles, tile_desc, hq, L, out);
            break;
#endif
        default: return 0;
    }
    return hot_only ? 3 : 1;
}

}  // namespace
#endif
